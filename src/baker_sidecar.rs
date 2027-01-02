//! Phase 3C —— 非阻塞 `rart-baker` 侧车（后台子进程 + `--progress-jsonl` 实时进度 + 取消 +
//! `.sabundle` 热重载 + A/B 烘焙快照对比）。
//!
//! # 工程约束
//! - 烘焙永远在工作线程内进行：UI 线程只做 `mpsc` 轮询，**绝不阻塞帧循环**；
//! - 取消通过 `Arc<AtomicBool>` + `child.kill()` 实现，取消后不产生半成品快照；
//! - 完成的 `.sabundle` 在工作线程内 `Bundle::read` + `RoomAcousticsCache::new` 双重校验，
//!   再把 `Arc<Bundle>` 交给主线程经 `AudioBridge` 等功率交叉淡变热替换（零爆音）。
//!
//! # `rart-baker` CLI 契约（与 Workstream 3B 对齐）
//! ```text
//! rart-baker build <room.obj> [--materials <materials.csv>] -o <out.sabundle>
//!             --preset fast|full --progress-jsonl
//!             [--extra-elements <acoustic_elements.json>] [--face-materials <face_materials.json>]
//! ```
//! `--progress-jsonl` 时 **stdout** 每行一个 JSON 事件；`rart-core` 的 ART 内核仍会向 stdout
//! 打印中文诊断行，因此解析器**只接受以 `{"stage":` 开头的行**（其余行记入日志）：
//! ```json
//! {"stage":"load_mesh","pct":5.0,"elapsed_ms":12,"detail":"Loaded 5136 tris"}
//! {"stage":"done","pct":100.0,"elapsed_ms":1680,"bundle_path":"...","band_hz":[6],
//!  "t20_s":[6],"t30_s":[6],"d50":[6],"escaped_rays":0,"art_escaped_rays":4596,
//!  "total_rays":123456,"preset":"fast","num_triangles":5136,"num_patches":8}
//! ```
//!
//! ⚠️ `escaped_rays` 才是几何泄漏探针（零表示本次未检出逃逸）；`art_escaped_rays` 是积分未命中计数，**绝不能**用来驱动 HUD 泄漏指示灯。

use std::collections::{HashSet, VecDeque};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use bevy::prelude::*;
use serde::{Deserialize, Serialize};

use crate::face_select::BAND_HZ;
use crate::audio::{HotReloadPrepared, prepare_hot_reload};

/// 烘焙质量预设。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum BakePreset {
    /// 快速 ART 预览（低光线预算，秒级迭代）。
    #[default]
    Fast,
    /// 完整 ART + MoD-ART（可叠加 `--fem`）。
    Full,
}

impl BakePreset {
    pub const ALL: [Self; 2] = [Self::Fast, Self::Full];

    pub fn cli(self) -> &'static str {
        match self {
            Self::Fast => "fast",
            Self::Full => "full",
        }
    }

    pub fn label(self, is_zh: bool) -> &'static str {
        match (self, is_zh) {
            (Self::Fast, true) => "快速预览 (fast)",
            (Self::Fast, false) => "Fast Preview (fast)",
            (Self::Full, true) => "完整烘焙 (full)",
            (Self::Full, false) => "Full Bake (full)",
        }
    }
}

/// 烘焙进度（HUD 进度条 / 阶段文字）。
#[derive(Debug, Clone, Default, PartialEq)]
pub struct BakeProgress {
    pub stage: String,
    pub pct: f32,
    pub elapsed_ms: u64,
    pub detail: String,
}

impl BakeProgress {
    pub fn label(&self, is_zh: bool) -> String {
        let stage = match (self.stage.as_str(), is_zh) {
            ("load_mesh", true) => "读取网格",
            ("load_mesh", false) => "Load mesh",
            ("art_rays", true) => "ART 光线追踪",
            ("art_rays", false) => "ART rays",
            ("edc_fit", true) => "EDC 拟合",
            ("edc_fit", false) => "EDC fit",
            ("write_bundle", true) => "写出 .sabundle",
            ("write_bundle", false) => "Write bundle",
            ("done", true) => "完成",
            ("done", false) => "Done",
            (other, _) if !other.is_empty() => other,
            (_, true) => "准备",
            (_, false) => "Preparing",
        };
        format!("{stage} {:.0}%", self.pct)
    }
}

/// 烘焙完成结果（含热重载载荷）。
pub struct BakeCompletion {
    pub bundle_path: PathBuf,
    /// `.sabundle` 内容指纹（`manifest.json` + `patches.bin` 的 FNV-1a64，L1）。
    ///
    /// 只有内容指纹才能证明 A→B→A 真的回到了同一份产物；单看路径名会被"同名不同内容"骗过。
    pub bundle_fnv1a64: Option<String>,
    /// 6 段频带中心频率（baker `band_hz`；缺省回退 [`BAND_HZ`]）。
    pub band_hz: [f64; 6],
    pub t20_s: [f64; 6],
    /// 6 段 T30（baker done 事件 `t30_s`；缺省/`null` 记为 `NaN`）。
    pub t30_s: [f64; 6],
    pub d50: [f64; 6],
    /// 几何泄漏探针（零表示本次未检出逃逸）。
    pub escaped_rays: u64,
    /// ART 内核掠射伪影计数（`art_escaped_rays`，仅作诊断，不驱动泄漏判定）。
    pub art_escaped_rays: u64,
    pub geometry_evidence: Option<serde_json::Value>,
    pub t60_gate_ok: Option<bool>,
    pub worst_t60_err_pct: Option<f64>,
    pub elapsed_ms: u64,
    pub preset: BakePreset,
    /// 工作线程已校验并加载的产物（`None` = 加载失败，保留错误信息）。
    prepared: Option<HotReloadPrepared>,
    pub tri_count: usize,
    pub num_patches: usize,
    pub total_rays: u64,
    pub room_cache_ok: bool,
}

impl std::fmt::Debug for BakeCompletion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BakeCompletion")
            .field("bundle_path", &self.bundle_path)
            .field("bundle_fnv1a64", &self.bundle_fnv1a64)
            .field("t20_s", &self.t20_s)
            .field("escaped_rays", &self.escaped_rays)
            .field("tri_count", &self.tri_count)
            .field("num_patches", &self.num_patches)
            .field("room_cache_ok", &self.room_cache_ok)
            .finish()
    }
}

/// 工作线程 → 主线程事件。
#[derive(Debug)]
pub enum BakerEvent {
    Progress(BakeProgress),
    Completed(Box<BakeCompletion>),
    Log(String),
    Failed(String),
    Cancelled,
}

/// 一次烘焙请求（对应一条 `rart-baker` 命令行）。
#[derive(Debug, Clone, PartialEq)]
pub struct BakerRequest {
    pub mesh_obj: PathBuf,
    pub out_bundle: PathBuf,
    /// raves 材料表 CSV（可选：`--materials`）。
    pub materials_csv: Option<PathBuf>,
    pub extra_elements: Option<PathBuf>,
    pub face_materials: Option<PathBuf>,
    pub preset: BakePreset,
    pub fem: bool,
}

impl BakerRequest {
    pub fn new(mesh_obj: impl Into<PathBuf>, out_bundle: impl Into<PathBuf>) -> Self {
        Self {
            mesh_obj: mesh_obj.into(),
            out_bundle: out_bundle.into(),
            materials_csv: None,
            extra_elements: None,
            face_materials: None,
            preset: BakePreset::Fast,
            fem: false,
        }
    }

    /// 转成 `rart-baker` 命令行参数（`build` 子命令；`-o` 为输出 `.sabundle`）。
    pub fn to_args(&self) -> Vec<String> {
        let mut args = vec![
            "build".to_string(),
            self.mesh_obj.to_string_lossy().into_owned(),
        ];
        if let Some(p) = &self.materials_csv {
            args.push("--materials".into());
            args.push(p.to_string_lossy().into_owned());
        }
        args.push("-o".into());
        args.push(self.out_bundle.to_string_lossy().into_owned());
        args.extend([
            "--preset".to_string(),
            self.preset.cli().to_string(),
            "--progress-jsonl".to_string(),
        ]);
        if let Some(p) = &self.extra_elements {
            args.push("--extra-elements".into());
            args.push(p.to_string_lossy().into_owned());
        }
        if let Some(p) = &self.face_materials {
            args.push("--face-materials".into());
            args.push(p.to_string_lossy().into_owned());
        }
        if self.fem {
            args.push("--fem".into());
        }
        args
    }

    /// 可读命令行（HUD 显示 / 日志）。
    pub fn command_line(&self, bin: &Path) -> String {
        let mut s = bin.to_string_lossy().into_owned();
        for a in self.to_args() {
            s.push(' ');
            if a.contains(' ') {
                s.push('"');
                s.push_str(&a);
                s.push('"');
            } else {
                s.push_str(&a);
            }
        }
        s
    }
}

/// A/B 烘焙快照（6 段 T20 / D50 对比）。
#[derive(Debug, Clone)]
pub struct BakeSnapshot {
    pub label: String,
    pub preset: BakePreset,
    pub bundle_path: PathBuf,
    /// `.sabundle` 内容指纹（L1）：A→B→A 时该值必须完全一致。
    pub bundle_fnv1a64: Option<String>,
    pub band_hz: [f64; 6],
    pub t20_s: [f64; 6],
    /// 6 段 T30（`NaN` = 该频段不可测）。
    pub t30_s: [f64; 6],
    pub d50: [f64; 6],
    pub escaped_rays: u64,
    /// ART 内核掠射伪影计数（诊断用；几何泄漏看 `escaped_rays`）。
    pub art_escaped_rays: u64,
    pub geometry_evidence: Option<serde_json::Value>,
    pub t60_gate_ok: Option<bool>,
    pub worst_t60_err_pct: Option<f64>,
    pub elapsed_ms: u64,
    pub tri_count: usize,
    pub num_patches: usize,
    pub created_at: Instant,
    pub hot_reload_applied: bool,
}

impl BakeSnapshot {
    pub fn from_completion(label: impl Into<String>, c: &BakeCompletion) -> Self {
        Self {
            label: label.into(),
            preset: c.preset,
            bundle_path: c.bundle_path.clone(),
            bundle_fnv1a64: c.bundle_fnv1a64.clone(),
            band_hz: c.band_hz,
            t20_s: c.t20_s,
            t30_s: c.t30_s,
            d50: c.d50,
            escaped_rays: c.escaped_rays,
            art_escaped_rays: c.art_escaped_rays,
            geometry_evidence: c.geometry_evidence.clone(),
            t60_gate_ok: c.t60_gate_ok,
            worst_t60_err_pct: c.worst_t60_err_pct,
            elapsed_ms: c.elapsed_ms,
            tri_count: c.tri_count,
            num_patches: c.num_patches,
            created_at: Instant::now(),
            hot_reload_applied: false,
        }
    }

    /// 单行摘要（HUD）。
    pub fn summary(&self, is_zh: bool) -> String {
        let t20_1k = self.t20_s[3];
        let t20_txt = if t20_1k.is_finite() {
            format!("{t20_1k:.2}s @1k")
        } else {
            "T20 n/a".to_string()
        };
        // L1：把产物内容指纹的短形式带在 HUD 摘要里——A→B→A 是否真的回到同一份产物，
        // 一眼就能比对（路径名相同不代表内容相同）。
        let fingerprint = self
            .bundle_fnv1a64
            .as_deref()
            .map(|hex| format!(" · #{}", &hex[..hex.len().min(8)]))
            .unwrap_or_default();
        if is_zh {
            format!(
                "{} · {} · {} · 逃逸光线 {}{fingerprint}",
                self.label,
                self.preset.cli(),
                t20_txt,
                self.escaped_rays
            )
        } else {
            format!(
                "{} · {} · {} · escaped {}{fingerprint}",
                self.label,
                self.preset.cli(),
                t20_txt,
                self.escaped_rays
            )
        }
    }
}

/// 单频段 A/B 差值（B − A）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BandDelta {
    pub band_hz: f64,
    pub a: f64,
    pub b: f64,
    pub delta: f64,
}

impl BandDelta {
    /// 该频段两端都有有效测量值。
    #[inline]
    pub fn is_finite(&self) -> bool {
        self.a.is_finite() && self.b.is_finite() && self.delta.is_finite()
    }

    /// HUD 显示串（不可测频段显示 `—`）。
    pub fn delta_label(&self) -> String {
        if self.is_finite() {
            format!("{:+.2}", self.delta)
        } else {
            "—".to_string()
        }
    }
}

/// A/B 快照对比（6 段 T20 与 D50）。
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AbComparison {
    pub t20: Vec<BandDelta>,
    pub d50: Vec<BandDelta>,
}

impl AbComparison {
    /// 中高频（500 Hz–4 kHz）平均 T20 变化量（dB 无关，单位 s；负值 = 变得更安静）。
    pub fn mid_high_t20_delta(&self) -> f64 {
        let picked: Vec<f64> = self
            .t20
            .iter()
            .filter(|d| d.band_hz >= 500.0 && d.delta.is_finite())
            .map(|d| d.delta)
            .collect();
        if picked.is_empty() {
            0.0
        } else {
            picked.iter().sum::<f64>() / picked.len() as f64
        }
    }
}

/// 对比两个快照（任一缺失返回 `None`）。
pub fn compare_snapshots(a: &BakeSnapshot, b: &BakeSnapshot) -> AbComparison {
    AbComparison {
        t20: (0..6)
            .map(|i| BandDelta {
                band_hz: if a.band_hz[i].is_finite() && a.band_hz[i] > 0.0 {
                    a.band_hz[i]
                } else {
                    BAND_HZ[i]
                },
                a: a.t20_s[i],
                b: b.t20_s[i],
                delta: b.t20_s[i] - a.t20_s[i],
            })
            .collect(),
        d50: (0..6)
            .map(|i| BandDelta {
                band_hz: if a.band_hz[i].is_finite() && a.band_hz[i] > 0.0 {
                    a.band_hz[i]
                } else {
                    BAND_HZ[i]
                },
                a: a.d50[i],
                b: b.d50[i],
                delta: b.d50[i] - a.d50[i],
            })
            .collect(),
    }
}

/// 解析一行 `--progress-jsonl` 输出。**只接受以 `{"stage":` 开头的行**（3B 契约），
/// `rart-core` ART 内核的中文诊断行会被忽略。
pub fn parse_progress_line(line: &str) -> Option<BakerEvent> {
    let trimmed = line.trim();
    if !trimmed.starts_with("{\"stage\":") {
        return None;
    }
    let v: serde_json::Value = serde_json::from_str(trimmed).ok()?;
    let stage = v.get("stage")?.as_str()?.to_string();
    let pct = v.get("pct").and_then(|p| p.as_f64()).unwrap_or(0.0) as f32;
    let elapsed_ms = v.get("elapsed_ms").and_then(|p| p.as_u64()).unwrap_or(0);
    let detail = v
        .get("detail")
        .and_then(|d| d.as_str())
        .unwrap_or("")
        .to_string();
    if stage == "done" || stage == "error" {
        // 3B 契约：错误事件形如 `{"stage":"error","error":"...","detail":null}` ——
        // 消息在 `error` 字段里（`detail` 为 null），因此必须优先读 `error`。
        let err_text = v
            .get("error")
            .and_then(|e| e.as_str())
            .or_else(|| v.get("detail").and_then(|d| d.as_str()))
            .unwrap_or("")
            .to_string();
        let bundle_path = v
            .get("bundle_path")
            .and_then(|p| p.as_str())
            .map(PathBuf::from)
            .unwrap_or_default();
        let band_hz = {
            let mut bands = read_bands(&v, "band_hz");
            for (i, b) in bands.iter_mut().enumerate() {
                if !b.is_finite() || *b <= 0.0 {
                    *b = BAND_HZ[i];
                }
            }
            bands
        };
        let t20_s = read_bands(&v, "t20_s");
        let t30_s = read_bands(&v, "t30_s");
        let d50 = read_bands(&v, "d50");
        let escaped_rays = v
            .get("escaped_rays")
            .and_then(|x| x.as_u64())
            .unwrap_or(0);
        let art_escaped_rays = v
            .get("art_escaped_rays")
            .and_then(|x| x.as_u64())
            .unwrap_or(0);
        let total_rays = v.get("total_rays").and_then(|x| x.as_u64()).unwrap_or(0);
        let num_patches = v
            .get("num_patches")
            .and_then(|x| x.as_u64())
            .unwrap_or(0) as usize;
        let num_triangles = v
            .get("num_triangles")
            .and_then(|x| x.as_u64())
            .unwrap_or(0) as usize;
        let preset = v
            .get("preset")
            .and_then(|p| p.as_str())
            .map(|p| if p.eq_ignore_ascii_case("full") { BakePreset::Full } else { BakePreset::Fast })
            .unwrap_or(BakePreset::Fast);
        if stage == "error" {
            return Some(BakerEvent::Failed(if err_text.is_empty() {
                "rart-baker 报告未知错误".to_string()
            } else {
                err_text
            }));
        }
        return Some(BakerEvent::Completed(Box::new(BakeCompletion {
            bundle_path,
            bundle_fnv1a64: None,
            band_hz,
            t20_s,
            t30_s,
            d50,
            escaped_rays,
            art_escaped_rays,
            geometry_evidence: v.get("geometry_evidence").cloned(),
            t60_gate_ok: v.get("t60_gate_ok").and_then(|v| v.as_bool()),
            worst_t60_err_pct: v.get("worst_t60_err_pct").and_then(|v| v.as_f64()),
            elapsed_ms,
            preset,
            prepared: None,
            tri_count: num_triangles,
            num_patches,
            total_rays,
            room_cache_ok: false,
        })));
    }
    Some(BakerEvent::Progress(BakeProgress {
        stage,
        pct: pct.clamp(0.0, 100.0),
        elapsed_ms,
        detail,
    }))
}

/// 读取 6 段频带数组；`null` / 缺失 / 非数值一律记为 `NaN`（baker 用 `null` 表示该频段不可测）。
fn read_bands(v: &serde_json::Value, key: &str) -> [f64; 6] {
    let mut out = [f64::NAN; 6];
    if let Some(arr) = v.get(key).and_then(|x| x.as_array()) {
        for (i, item) in arr.iter().take(6).enumerate() {
            out[i] = item.as_f64().unwrap_or(f64::NAN);
        }
    }
    out
}

/// 自动发现 `rart-baker` 可执行文件：`RART_BAKER` 环境变量 → 同目录 → `PATH` →
/// `../rart-baker/target/{release,debug}`。
pub fn discover_baker_binary() -> Option<PathBuf> {
    let exe_name = if cfg!(windows) {
        "rart-baker.exe"
    } else {
        "rart-baker"
    };
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(raw) = std::env::var("RART_BAKER") {
        let p = PathBuf::from(raw);
        if p.is_file() {
            candidates.push(p);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join(exe_name));
        }
    }
    for dir in std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()) {
        candidates.push(dir.join(exe_name));
    }
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from(".."));
    for profile in ["release", "debug"] {
        candidates.push(
            repo_root
                .join("rart-baker")
                .join("target")
                .join(profile)
                .join(exe_name),
        );
        candidates.push(
            repo_root
                .join("target")
                .join(profile)
                .join(exe_name),
        );
    }
    candidates.into_iter().find(|p| p.is_file())
}

/// Renderer 内的 A/B 声学包切换目标。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RendererBundleSwitch {
    /// M3：按稳定产物路径切换到本会话烘焙快照 `.sabundle`（避免快照环淘汰导致下标偏移错载）。
    SnapshotPath(PathBuf),
    /// 切回启动时加载的原始 `RoomPack` `.sabundle`。
    StartupRoom,
    /// 从磁盘烘焙产物目录异步加载已烘焙的 `.sabundle`。
    DiskBundle(PathBuf, String),
}

/// 磁盘扫描发现的已烘焙 `.sabundle` 轻量元数据（绝不加载重型 IR/patches）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiskBakedBundleEntry {
    pub path: PathBuf,
    pub canonical_path: Option<PathBuf>,
    pub name: String,
    pub room_name: Option<String>,
    pub num_triangles: Option<usize>,
    pub modified_unix_s: u64,
}

impl DiskBakedBundleEntry {
    pub fn display_name(&self) -> &str {
        self.room_name
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(&self.name)
    }
}

/// 磁盘烘焙产物扫描上限（避免大型目录遍历卡顿）。
pub const MAX_SCANNED_DISK_BUNDLES: usize = 128;

pub fn has_sabundle_ext(path: &Path) -> bool {
    path.extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("sabundle"))
}

fn is_valid_bundle_dir(dir: &Path) -> bool {
    dir.join("manifest.json").is_file() && dir.join("patches.bin").is_file()
}

fn file_mtime_unix_s(path: &Path) -> u64 {
    std::fs::metadata(path)
        .ok()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn read_disk_bundle_metadata(dir: &Path) -> DiskBakedBundleEntry {
    let name = dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("bundle")
        .to_string();
    let manifest_path = dir.join("manifest.json");
    let patches_path = dir.join("patches.bin");
    let modified_unix_s = file_mtime_unix_s(&manifest_path)
        .max(file_mtime_unix_s(&patches_path))
        .max(file_mtime_unix_s(dir));

    let mut room_name = None;
    let mut num_triangles = None;
    // 仅轻读 <= 2 MB 的 manifest.json（绝不加载 IR / patches.bin）
    if std::fs::metadata(&manifest_path)
        .map(|m| m.len() <= 2 * 1024 * 1024)
        .unwrap_or(false)
    {
        if let Ok(txt) = std::fs::read_to_string(&manifest_path) {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) {
                room_name = v
                    .get("room_name")
                    .and_then(|x| x.as_str())
                    .or_else(|| v.get("name").and_then(|x| x.as_str()))
                    .or_else(|| {
                        v.get("room")
                            .and_then(|r| r.get("name"))
                            .and_then(|x| x.as_str())
                    })
                    .or_else(|| v.get("id").and_then(|x| x.as_str()))
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty());
                num_triangles = v
                    .get("num_triangles")
                    .and_then(|x| x.as_u64())
                    .or_else(|| {
                        v.get("geometry")
                            .and_then(|g| g.get("num_triangles"))
                            .and_then(|x| x.as_u64())
                    })
                    .or_else(|| {
                        v.get("topology")
                            .and_then(|t| t.get("num_triangles"))
                            .and_then(|x| x.as_u64())
                    })
                    .map(|n| n as usize);
            }
        }
    }

    DiskBakedBundleEntry {
        path: dir.to_path_buf(),
        canonical_path: std::fs::canonicalize(dir).ok(),
        name,
        room_name,
        num_triangles,
        modified_unix_s,
    }
}

/// 智能扫描 Baker 烘焙产物目录（绝不加载重型 IR/patches）：
/// - 自动剥离粘贴路径首尾引号与空白；
/// - 若目标目录本身即有效 `.sabundle`（含 `manifest.json` 与 `patches.bin`），直接返回该单条目；
/// - 否则遍历深度 `<= 2` 的子目录（跳过 `.git` 等隐藏目录，**绝不跟随目录符号链接**，要求子目录具有 `.sabundle`
///   扩展名且含 `manifest.json` + `patches.bin`，按规范路径去重，上限 128 项）；
/// - 缺失目录不崩溃，返回空列表；非目录路径返回明确错误；
/// - 按 `modified_unix_s` 降序、再按名称升序排序。
pub fn scan_baker_artifacts_dir(raw_dir: &Path) -> Result<Vec<DiskBakedBundleEntry>, String> {
    let clean = crate::import::sanitize_path_input(&raw_dir.to_string_lossy());
    if clean.is_empty() {
        return Ok(Vec::new());
    }
    let dir = PathBuf::from(&clean);
    if !dir.exists() {
        return Ok(Vec::new());
    }
    if !dir.is_dir() {
        return Err(format!("烘焙产物路径不是目录: {}", dir.display()));
    }
    if is_valid_bundle_dir(&dir) {
        return Ok(vec![read_disk_bundle_metadata(&dir)]);
    }

    let mut found: Vec<DiskBakedBundleEntry> = Vec::new();
    let mut seen_canon: HashSet<PathBuf> = HashSet::new();
    let mut stack: Vec<(PathBuf, usize)> = vec![(dir, 0)];
    while let Some((cur, depth)) = stack.pop() {
        if found.len() >= MAX_SCANNED_DISK_BUNDLES {
            break;
        }
        let Ok(rd) = std::fs::read_dir(&cur) else {
            continue;
        };
        let mut subdirs: Vec<PathBuf> = rd
            .filter_map(|e| e.ok())
            .filter(|entry| {
                // M4：严格用 `file_type()`（不跟随 symlink），彻底阻止目录符号链接穿越与环路
                let Ok(ft) = entry.file_type() else {
                    return false;
                };
                if !ft.is_dir() || ft.is_symlink() {
                    return false;
                }
                !entry
                    .file_name()
                    .to_str()
                    .map(|n| n.starts_with('.'))
                    .unwrap_or(false)
            })
            .map(|entry| entry.path())
            .collect();
        subdirs.sort();

        for sub in subdirs {
            if found.len() >= MAX_SCANNED_DISK_BUNDLES {
                break;
            }
            if has_sabundle_ext(&sub) && is_valid_bundle_dir(&sub) {
                let entry = read_disk_bundle_metadata(&sub);
                let dedup_key = entry
                    .canonical_path
                    .clone()
                    .unwrap_or_else(|| entry.path.clone());
                if seen_canon.insert(dedup_key) {
                    found.push(entry);
                }
            } else if depth + 1 < 2 && !has_sabundle_ext(&sub) {
                stack.push((sub, depth + 1));
            }
        }
    }

    found.sort_by(|a, b| {
        b.modified_unix_s
            .cmp(&a.modified_unix_s)
            .then_with(|| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase()))
            .then_with(|| a.path.cmp(&b.path))
    });
    Ok(found)
}

/// 后台线程异步加载磁盘 `.sabundle` 的结果消息。
struct DiskBundleLoadResult {
    request_id: u64,
    bundle_path: PathBuf,
    label: String,
    result: Result<HotReloadPrepared, String>,
}

/// M7：单个持久化后台磁盘 `.sabundle` 加载工作线程的待执行任务（连点自动合并为最新一条）。
struct DiskBundleLoadJob {
    request_id: u64,
    bundle_path: PathBuf,
    label: String,
}

#[derive(Default)]
struct DiskBundleLoadSlot {
    pending: Option<DiskBundleLoadJob>,
    closed: bool,
}

/// M7：有界并发磁盘产物加载器（整个 `BakerSidecar` 生命周期内最多 1 条加载线程）。
struct DiskBundleLoadWorker {
    slot: Arc<(Mutex<DiskBundleLoadSlot>, Condvar)>,
    rx: Receiver<DiskBundleLoadResult>,
}

impl DiskBundleLoadWorker {
    fn spawn() -> Result<Self, String> {
        let slot = Arc::new((Mutex::new(DiskBundleLoadSlot::default()), Condvar::new()));
        let slot_bg = Arc::clone(&slot);
        let (tx, rx) = mpsc::channel::<DiskBundleLoadResult>();
        std::thread::Builder::new()
            .name("rart-disk-bundle-load".into())
            .spawn(move || loop {
                let job = {
                    let (lock, cvar) = &*slot_bg;
                    let Ok(mut guard) = lock.lock() else {
                        return;
                    };
                    while guard.pending.is_none() && !guard.closed {
                        match cvar.wait(guard) {
                            Ok(g) => guard = g,
                            Err(_) => return,
                        }
                    }
                    if let Some(j) = guard.pending.take() {
                        j
                    } else if guard.closed {
                        return;
                    } else {
                        continue;
                    }
                };
                let res = rart_core::bundle::Bundle::read(&job.bundle_path)
                    .map_err(|e| format!("读取产物 {} 失败: {e}", job.bundle_path.display()))
                    .and_then(|b| prepare_hot_reload(Arc::new(b)))
                    .and_then(|p| {
                        if p.room_cache_ok {
                            Ok(p)
                        } else {
                            Err("RoomAcousticsCache 构建失败，已拒绝加载".into())
                        }
                    });
                if tx
                    .send(DiskBundleLoadResult {
                        request_id: job.request_id,
                        bundle_path: job.bundle_path,
                        label: job.label,
                        result: res,
                    })
                    .is_err()
                {
                    return;
                }
            })
            .map_err(|e| format!("无法启动后台产物加载线程: {e}"))?;
        Ok(Self { slot, rx })
    }

    fn submit(&self, job: DiskBundleLoadJob) {
        let (lock, cvar) = &*self.slot;
        if let Ok(mut guard) = lock.lock() {
            guard.pending = Some(job);
            cvar.notify_one();
        }
    }

    fn close(&self) {
        let (lock, cvar) = &*self.slot;
        if let Ok(mut guard) = lock.lock() {
            guard.pending = None;
            guard.closed = true;
            cvar.notify_one();
        }
    }
}

impl Drop for DiskBundleLoadWorker {
    fn drop(&mut self) {
        self.close();
    }
}

/// 已在后台完成校验与预热、等待 Renderer 主线程应用的磁盘 `.sabundle`。
pub struct ReadyDiskBundle {
    pub bundle_path: PathBuf,
    pub label: String,
    pub prepared: HotReloadPrepared,
}

/// 后台烘焙侧车状态（Bevy 资源）。
#[derive(Resource)]
pub struct BakerSidecar {
    pub binary: Option<PathBuf>,
    pub preset: BakePreset,
    pub fem: bool,
    pub progress: BakeProgress,
    pub running: bool,
    pub log: Vec<String>,
    pub error: Option<String>,
    pub status: Option<String>,
    pub snapshots: Vec<BakeSnapshot>,
    /// A/B 对比选中的左右快照。
    pub compare_a: Option<usize>,
    pub compare_b: Option<usize>,
    /// Baker 烘焙输出目录（`.sabundle` 与中间 OBJ 落盘处；M5：绝不会指向某个 `.sabundle` 内部）。
    pub out_dir: String,
    /// Renderer 扫描的烘焙产物目录（正常父目录时与 `out_dir` 保持同步；直接选择单个 `.sabundle` 时与 `out_dir` 解耦）。
    pub artifacts_dir: String,
    /// 磁盘烘焙产物目录扫描到的有效 `.sabundle` 列表（按修改时间降序）。
    pub disk_bundles: Vec<DiskBakedBundleEntry>,
    pub disk_scan_status: Option<String>,
    pub disk_scan_error: Option<String>,
    pub disk_scan_dir_missing: bool,
    /// 当前在 Renderer 中加载的磁盘 `.sabundle` 路径（用于 UI 高亮）。
    pub active_disk_bundle_path: Option<PathBuf>,
    /// 异步磁盘 `.sabundle` 加载状态（单调 request_id 防快速点击竞态 + 单工作线程有界并发）。
    disk_load_request_id: u64,
    pub disk_loading_label: Option<String>,
    disk_load_worker: Mutex<Option<DiskBundleLoadWorker>>,
    pending_ready_disk_bundle: Option<ReadyDiskBundle>,
    /// 中间 OBJ 路径（房间网格导出）。
    pub mesh_obj_path: String,
    /// raves 材料表 CSV（可选 `--materials`）。
    pub materials_csv_path: String,
    /// 构件 / 面材质 JSON 路径。
    pub extra_elements_path: String,
    pub face_materials_path: String,
    /// 工作线程回传、等待主线程热重载的产物（**队列**：新完成的产物不得覆盖尚未取走的一份）。
    pending: VecDeque<PendingHotBundle>,
    #[allow(dead_code)]
    staged: Option<(PathBuf, [f64; 6], usize)>,
    bake_serial: u64,
    pub hot_reload_count: u64,
    /// A/B 试听：当前在 Renderer 中试听的快照下标（`None` = 原始启动房间包或纯磁盘产物）。
    pub active_audition: Option<usize>,
    /// M3：在 Baker 点击「进入 Renderer 试听」时指定的待提升快照稳定路径，由 `OnEnter(AppMode::Renderer)` 消费。
    pub pending_open_in_renderer: Option<PathBuf>,
    /// 在 Renderer 顶部 A/B 试听栏触发的即时声学+3D 房间切换请求，由 `renderer_ab_audition_system` 消费。
    pub pending_renderer_switch: Option<RendererBundleSwitch>,
    /// 正在加载试听快照的下标（工作线程内 `Bundle::read`，主线程零阻塞）。
    audition_target: Option<PathBuf>,
    audition_rx: Mutex<Option<Receiver<Result<HotReloadPrepared, String>>>>,
    rx: Mutex<Option<Receiver<BakerEvent>>>,
    cancel: Option<Arc<AtomicBool>>,
    join: Option<std::thread::JoinHandle<()>>,
}

impl Default for BakerSidecar {
    fn default() -> Self {
        Self {
            binary: discover_baker_binary(),
            preset: BakePreset::Fast,
            fem: false,
            progress: BakeProgress {
                stage: String::new(),
                pct: 0.0,
                elapsed_ms: 0,
                detail: String::new(),
            },
            running: false,
            log: Vec::new(),
            error: None,
            status: None,
            snapshots: Vec::new(),
            compare_a: None,
            compare_b: None,
            out_dir: "rart_bake_out".into(),
            artifacts_dir: "rart_bake_out".into(),
            disk_bundles: Vec::new(),
            disk_scan_status: None,
            disk_scan_error: None,
            disk_scan_dir_missing: false,
            active_disk_bundle_path: None,
            disk_load_request_id: 0,
            disk_loading_label: None,
            disk_load_worker: Mutex::new(None),
            pending_ready_disk_bundle: None,
            mesh_obj_path: "rart_bake_out/room.obj".into(),
            materials_csv_path: String::new(),
            extra_elements_path: "rart_bake_out/acoustic_elements.json".into(),
            face_materials_path: "rart_bake_out/face_materials.json".into(),
            pending: VecDeque::new(),
            staged: None,
            bake_serial: 0,
            hot_reload_count: 0,
            active_audition: None,
            pending_open_in_renderer: None,
            pending_renderer_switch: None,
            audition_target: None,
            audition_rx: Mutex::new(None),
            rx: Mutex::new(None),
            cancel: None,
            join: None,
        }
    }
}

/// 待应用的已完成产物（按完成顺序排队，**绝不静默覆盖**尚未取走的一份）。
struct PendingHotBundle {
    bundle_path: PathBuf,
    prepared: HotReloadPrepared,
    /// 质量门禁未通过（`t60_gate_ok == Some(false)`）：只能由用户显式试听才会换包。
    requires_explicit_audition: bool,
}

/// 待应用产物队列上限（与 A/B 快照同量级）；超限淘汰最旧的**一份**并留痕，不静默丢。
const MAX_PENDING_HOT_BUNDLES: usize = 8;
/// A/B 快照上限；被淘汰快照未应用的准备产物随之淘汰（磁盘产物保留，可再次试听）。
const MAX_BAKE_SNAPSHOTS: usize = 4;
/// 侧车日志环上限。
const MAX_LOG_LINES: usize = 200;
/// 子进程退出/被 kill 后，等待管道读取线程结束的上限。
const PIPE_THREAD_JOIN_TIMEOUT: Duration = Duration::from_secs(5);

/// 质量门禁判定 → 是否必须由用户显式试听才允许换包。
///
/// 只有**明确未通过**（`Some(false)`）才拦下自动换包；`None` 表示"质量未知"（旧 baker 的
/// done 事件没有该字段），保持既有兼容行为，不据此阻塞。
fn requires_explicit_audition(t60_gate_ok: Option<bool>) -> bool {
    t60_gate_ok == Some(false)
}

/// 限时等待管道读取线程回传的结果：**绝不 `join()`** 一个可能被残留句柄（孙进程继承 stdout）
/// 卡死的线程，否则工作线程与 25 ms 取消轮询都会被一起拖住。
fn recv_pipe_result(
    rx: &mpsc::Receiver<Result<Box<BakeCompletion>, String>>,
    timeout: Duration,
) -> Result<Result<Box<BakeCompletion>, String>, String> {
    match rx.recv_timeout(timeout) {
        Ok(result) => Ok(result),
        Err(mpsc::RecvTimeoutError::Timeout) => Err(format!(
            "Baker 进度管道未在 {} s 内关闭（可能有残留进程持有 stdout），已放弃等待",
            timeout.as_secs()
        )),
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            Err("Baker 进度线程异常退出（未回传结果）".to_string())
        }
    }
}

/// 限时等待一个排空线程的"已完成"信号；`false` = 超时仍未结束（放弃 join，避免拖住工作线程）。
fn wait_thread_done(rx: &mpsc::Receiver<()>, timeout: Duration) -> bool {
    match rx.recv_timeout(timeout) {
        Ok(()) | Err(mpsc::RecvTimeoutError::Disconnected) => true,
        Err(mpsc::RecvTimeoutError::Timeout) => false,
    }
}

/// `.sabundle` 目录的内容指纹（`manifest.json` + `patches.bin` 的 FNV-1a64）。
///
/// L1：A→B→A 的"身份"必须由内容决定，路径名只能说明位置。两份文件之间补一个分隔字节，
/// 避免不同文件边界拼出同一段字节流。
fn bundle_content_fnv1a64(dir: &Path) -> Option<String> {
    let mut bytes = Vec::new();
    for name in ["manifest.json", "patches.bin"] {
        let part = std::fs::read(dir.join(name)).ok()?;
        bytes.extend_from_slice(&part);
        bytes.push(0);
    }
    Some(rart_core::bundle::fnv1a64_hex(&bytes))
}

/// L4：失败 / 取消的烘焙不得留下空 `.sabundle` 目录。
///
/// 该目录由 [`BakerSidecar::start`] 用 `create_dir` 独占创建（此前不存在），因此
/// **没有 `manifest.json`** 就说明它只是一个没写完的空壳；有 manifest 的产物一律保留
/// （可能仍可用于诊断或试听）。
fn remove_reserved_bundle_if_empty(dir: &Path) {
    if dir.join("manifest.json").exists() {
        return;
    }
    if dir.is_dir() {
        let _ = std::fs::remove_dir_all(dir);
    }
}

// Keep ownership of the child outside the blocking pipe reader. ART can be
// silent for minutes. Cancellation must also work if stdout has already closed.
fn supervise(
    child: &mut std::process::Child,
    cancel: &AtomicBool,
    tx: &mpsc::Sender<BakerEvent>,
    preset: BakePreset,
    started: Instant,
    expected: &Path,
) -> Result<Box<BakeCompletion>, String> {
    let Some(stdout) = child.stdout.take() else {
        let _ = child.kill();
        let _ = child.wait();
        return Err("rart-baker stdout 不可读".into());
    };
    let progress = tx.clone();
    // 读取线程把**结果**经通道回传；supervise 用 `recv_timeout` 限时等待，不 join 线程。
    let (reader_tx, reader_rx) = mpsc::channel::<Result<Box<BakeCompletion>, String>>();
    let reader = std::thread::spawn(move || {
        let mut done: Option<Box<BakeCompletion>> = None;
        let mut last_pct = 0.0_f32;
        let mut failure: Option<String> = None;
        for line in BufReader::new(stdout).lines() {
            let line = match line {
                Ok(line) => line,
                Err(e) => {
                    let _ = reader_tx.send(Err(format!("读取 Baker 进度失败: {e}")));
                    return;
                }
            };
            match parse_progress_line(&line) {
                Some(BakerEvent::Progress(mut p)) => {
                    last_pct = p.pct.max(last_pct);
                    p.pct = last_pct;
                    let _ = progress.send(BakerEvent::Progress(p));
                }
                Some(BakerEvent::Completed(c)) => {
                    if done.replace(c).is_some() {
                        failure = Some("重复的 Baker done 事件".into());
                    }
                }
                Some(BakerEvent::Failed(e)) => failure = Some(e),
                _ if !line.trim().is_empty() => {
                    let _ = progress.send(BakerEvent::Log(line));
                }
                _ => {}
            }
        }
        let result = match failure {
            Some(e) => Err(e),
            None => done.ok_or_else(|| "缺少本次烘焙的 done 事件".to_string()),
        };
        let _ = reader_tx.send(result);
    });
    let status = loop {
        if cancel.load(Ordering::Acquire) {
            let _ = child.kill();
            break child.wait();
        }
        match child.try_wait() {
            Ok(Some(s)) => break Ok(s),
            Ok(None) => std::thread::sleep(std::time::Duration::from_millis(25)),
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                break Err(e);
            }
        }
    };
    if cancel.load(Ordering::Acquire) {
        // 取消路径不等管道：子进程刚被 kill，stdout 关闭可能滞后于我们的返回。
        drop(reader_rx);
        drop(reader);
        return Err("烘焙已取消".into());
    }
    let result = match recv_pipe_result(&reader_rx, PIPE_THREAD_JOIN_TIMEOUT) {
        Ok(result) => result,
        Err(e) => {
            // 读取线程仍被残留句柄卡住：放弃等待并明确报错，不让它拖住工作线程。
            drop(reader);
            return Err(e);
        }
    };
    // 结果已到手，线程只是收尾：丢弃句柄（detach），避免残留管道句柄再拖 5 s。
    drop(reader);
    let status = status.map_err(|e| format!("等待 Baker 失败: {e}"))?;
    if !status.success() {
        return Err(format!("Baker {status}: {}", result.err().unwrap_or_default()));
    }
    let mut c = result?;
    if c.bundle_path != expected || c.preset != preset {
        return Err(format!("Baker 返回的产物路径或预设不符: {}", c.bundle_path.display()));
    }
    let bundle = rart_core::bundle::Bundle::read(expected)
        .map_err(|e| format!("读取产物 {} 失败: {e}", expected.display()))?;
    // L1：记下产物内容指纹，供 A/B 快照判定"是否真的回到同一份产物"。
    c.bundle_fnv1a64 = bundle_content_fnv1a64(expected);
    if c.tri_count != bundle.geometry.num_triangles() || c.num_patches != bundle.geometry.num_patches() {
        return Err("Baker 完成事件与产物几何不符".into());
    }
    c.elapsed_ms = c.elapsed_ms.max(started.elapsed().as_millis() as u64);
    let prepared = prepare_hot_reload(Arc::new(bundle))?;
    if !prepared.room_cache_ok { return Err("声学缓存无效".into()); }
    c.room_cache_ok = true;
    c.prepared = Some(prepared);
    Ok(c)
}

impl Drop for BakerSidecar {
    fn drop(&mut self) {
        if let Some(cancel) = &self.cancel { cancel.store(true, Ordering::Release); }
    }
}

impl BakerSidecar {
    /// 是否正在烘焙。
    pub fn is_running(&self) -> bool {
        self.running
    }

    /// 可供 HUD 显示的命令行。
    ///
    /// L5：`out_bundle` 用**稳定占位路径**而不是 [`Self::out_bundle_path`]——真正的输出名
    /// 在 `start()` 里独占创建，且第一候选已存在时会追加 pid+纳秒时间戳；预览若直接复用
    /// 就会每帧渲染出一个新命令行（HUD 抖动，看起来像"正在重试"）。
    pub fn command_line_preview(&self) -> String {
        let bin = self
            .binary
            .clone()
            .unwrap_or_else(|| PathBuf::from("rart-baker"));
        let mut req = self.request_from_fields();
        req.out_bundle = self.preview_out_bundle_path();
        req.command_line(&bin)
    }

    /// M5：安全解析 Baker 实际输出目录——若 `out_dir` 本身指向一个 `.sabundle` 目录，
    /// 防御性回退到其父目录，绝不把新烘焙产物嵌套写入既有 `.sabundle` 内部。
    fn effective_baker_out_dir(&self) -> PathBuf {
        let clean = crate::import::sanitize_path_input(&self.out_dir);
        let dir = if clean.is_empty() {
            PathBuf::from("rart_bake_out")
        } else {
            PathBuf::from(&clean)
        };
        if has_sabundle_ext(&dir) || is_valid_bundle_dir(&dir) {
            dir.parent()
                .filter(|p| !p.as_os_str().is_empty())
                .map(Path::to_path_buf)
                .unwrap_or_else(|| PathBuf::from("rart_bake_out"))
        } else {
            dir
        }
    }

    /// HUD 命令行预览用的稳定占位输出路径（`<out_dir>/bake_<preset>_<run>.sabundle`）。
    fn preview_out_bundle_path(&self) -> PathBuf {
        self.effective_baker_out_dir()
            .join(format!("bake_{}_<run>.sabundle", self.preset.cli()))
    }

    /// The two suggested export paths are optional until exported. User-specified
    /// paths are always passed through and checked before spawning the worker.
    pub fn request_from_fields(&self) -> BakerRequest {
        let optional = |value: &str, suggested: &str| {
            let path = PathBuf::from(value.trim());
            if value.trim().is_empty() || (path == Path::new(suggested) && !path.exists()) {
                None
            } else {
                Some(path)
            }
        };
        let mut req = BakerRequest::new(self.mesh_obj_path.trim(), self.out_bundle_path());
        req.preset = self.preset;
        req.fem = self.fem;
        req.materials_csv = optional(&self.materials_csv_path, "");
        req.extra_elements = optional(&self.extra_elements_path, "rart_bake_out/acoustic_elements.json");
        req.face_materials = optional(&self.face_materials_path, "rart_bake_out/face_materials.json");
        req
    }

    /// 本次烘焙将写出的 `.sabundle` 路径（`start()` 与命令预览共用，避免两处不一致；M5 防嵌套入已有 `.sabundle`）。
    pub fn out_bundle_path(&self) -> PathBuf {
        let dir = self.effective_baker_out_dir();
        let stem = format!("bake_{}", self.preset.cli());
        let first = dir.join(format!("{stem}.sabundle"));
        if std::fs::symlink_metadata(&first).is_err() { return first; }
        // Never reuse a snapshot, including after a process restart.
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_nanos();
        dir.join(format!("{stem}_{}_{stamp}.sabundle", std::process::id()))
    }

    /// 试听某个 A/B 快照：工作线程内读取并校验 `.sabundle`，成功后走与烘焙完成相同的热重载通道。
    ///
    /// 幂等：若该产物已在待应用队列里（典型场景是质量门禁未通过、正等用户显式试听），
    /// 直接把它提升为"显式试听"，不重读磁盘、不覆盖其它排队项。
    #[allow(dead_code)]
    pub fn request_audition(&mut self, snapshot_index: usize) -> Result<(), String> {
        let Some(snap) = self.snapshots.get(snapshot_index) else {
            return Err(format!("快照 #{snapshot_index} 不存在"));
        };
        let path = snap.bundle_path.clone();
        if !path.exists() {
            let msg = format!("快照产物不存在: {}", path.display());
            self.error = Some(msg.clone());
            return Err(msg);
        }
        if self.audition_target.is_some() {
            return Err("正在读取试听快照，请稍后再试".into());
        }
        // 已排队（且已校验）的产物：直接改为显式试听，交给统一的热重载通道。
        if let Some(entry) = self.pending.iter_mut().find(|p| p.bundle_path == path) {
            entry.requires_explicit_audition = false;
            self.status = Some(format!("试听快照 #{snapshot_index} 已准备，等待音频会话切换"));
            return Ok(());
        }
        let (tx, rx) = mpsc::channel();
        self.audition_target = Some(path.clone());
        std::thread::spawn(move || {
            let result = rart_core::bundle::Bundle::read(&path)
                .map_err(|e| format!("读取试听产物 {} 失败: {e}", path.display()))
                .and_then(|b| prepare_hot_reload(Arc::new(b)));
            let _ = tx.send(result);
        });
        if let Ok(mut slot) = self.audition_rx.lock() {
            *slot = Some(rx);
        }
        self.status = Some(format!("正在加载试听快照 #{snapshot_index}…"));
        Ok(())
    }

    /// 一键在 A / B 之间切换试听（真实切换房间声学，而非仅换曲线）。
    #[allow(dead_code)]
    pub fn switch_ab_audio(&mut self) -> Result<(), String> {
        if self.snapshots.is_empty() {
            return Err("暂无烘焙快照可切换".into());
        }
        let a = self.compare_a;
        let b = self.compare_b;
        let target = match (a, b) {
            (Some(ia), Some(ib)) if self.active_audition == Some(ib) => ia,
            (Some(_ia), Some(ib)) => ib,
            (_, Some(ib)) => ib,
            (Some(ia), None) => ia,
            (None, None) => self.snapshots.len() - 1,
        };
        self.request_audition(target)
    }

    /// 启动后台烘焙（幂等：已在运行时直接返回错误）。
    pub fn start(&mut self, request: BakerRequest) -> Result<(), String> {
        if self.running {
            return Err("烘焙已在进行中".into());
        }
        let Some(bin) = self.binary.clone() else {
            let msg = "未找到 rart-baker 可执行文件（请设置 RART_BAKER 或先构建 rart-baker）";
            self.error = Some(msg.into());
            return Err(msg.into());
        };
        if !request.mesh_obj.is_file() {
            let msg = format!("待烘焙网格不存在: {}", request.mesh_obj.display());
            self.error = Some(msg.clone());
            return Err(msg);
        }
        for path in [&request.materials_csv, &request.extra_elements, &request.face_materials]
            .into_iter().flatten()
        {
            if !path.is_file() {
                return Err(format!("指定的烘焙输入不存在: {}", path.display()));
            }
        }
        if let Some(parent) = request.out_bundle.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).map_err(|e| format!("创建烘焙目录失败: {e}"))?;
        }
        // Atomic reservation prevents concurrent launches from sharing an output.
        std::fs::create_dir(&request.out_bundle)
            .map_err(|e| format!("无法独占新烘焙目录 {}: {e}", request.out_bundle.display()))?;
        let (tx, rx) = mpsc::channel::<BakerEvent>();
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_worker = Arc::clone(&cancel);
        let preset = request.preset;
        let out_bundle = request.out_bundle.clone();
        let bin_worker = bin.clone();
        let started = Instant::now();

        let handle = std::thread::spawn(move || {
            let mut cmd = Command::new(&bin_worker);
            cmd.args(request.to_args())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .stdin(Stdio::null());
            #[cfg(windows)]
            {
                use std::os::windows::process::CommandExt;
                // CREATE_NO_WINDOW：避免弹出控制台窗口打断 AR 全屏
                cmd.creation_flags(0x0800_0000);
            }
            let mut child = match cmd.spawn() {
                Ok(c) => c,
                Err(e) => {
                    let _ = tx.send(BakerEvent::Failed(format!(
                        "启动 rart-baker 失败（{}）: {e}",
                        bin_worker.display()
                    )));
                    return;
                }
            };
            // ⚠️ stderr 必须并发排空：rart-baker 的人类可读报表写在 stderr，
            // 一旦超过管道缓冲（~64 KB）而我们只在子进程退出后才 wait()，双方就会互相等待死锁。
            let stderr_drain = child.stderr.take().map(|stderr| {
                let tx_err = tx.clone();
                let (done_tx, done_rx) = mpsc::channel::<()>();
                let handle = std::thread::spawn(move || {
                    let reader = BufReader::new(stderr);
                    for line in reader.lines().map_while(Result::ok) {
                        if line.trim().is_empty() {
                            continue;
                        }
                        // 送进主线程日志环（有界，poll() 内部限长）
                        let _ = tx_err.send(BakerEvent::Log(line));
                    }
                    let _ = done_tx.send(());
                });
                (handle, done_rx)
            });
            let result = supervise(&mut child, &cancel_worker, &tx, preset, started, &out_bundle);
            if let Some((handle, done_rx)) = stderr_drain {
                // 限时等待：stderr 句柄若被残留进程继承，join() 会无限阻塞并拖住工作线程。
                if !wait_thread_done(&done_rx, PIPE_THREAD_JOIN_TIMEOUT) {
                    let _ = tx.send(BakerEvent::Log(format!(
                        "stderr 排空线程未在 {} s 内退出（可能有残留进程持有 stderr），已放弃等待",
                        PIPE_THREAD_JOIN_TIMEOUT.as_secs()
                    )));
                }
                drop(handle);
            }
            let event = if cancel_worker.load(Ordering::Acquire) {
                BakerEvent::Cancelled
            } else {
                match result {
                    Ok(completion) => BakerEvent::Completed(completion),
                    Err(msg) => BakerEvent::Failed(msg),
                }
            };
            // L4：失败 / 取消不得把本次独占创建的空 `.sabundle` 目录留在磁盘上。
            let succeeded = matches!(event, BakerEvent::Completed(_));
            let _ = tx.send(event);
            if !succeeded {
                remove_reserved_bundle_if_empty(&out_bundle);
            }
        });
        self.error = None;
        self.progress = BakeProgress {
            stage: "spawn".into(),
            pct: 0.0,
            elapsed_ms: 0,
            detail: format!("已启动 {}", bin.display()),
        };
        self.running = true;
        self.cancel = Some(cancel);
        self.join = Some(handle);
        if let Ok(mut slot) = self.rx.lock() {
            *slot = Some(rx);
        }
        Ok(())
    }

    /// 请求取消（软取消：置位后工作线程 kill 子进程）。
    pub fn cancel(&mut self) {
        if let Some(c) = &self.cancel {
            c.store(true, Ordering::Relaxed);
        }
        self.status = Some("正在取消烘焙…".into());
    }

    /// 主线程每帧轮询：更新进度、快照与待热重载产物（**不阻塞**）。
    pub fn poll(&mut self) {
        self.poll_audition();
        let events: Vec<BakerEvent> = {
            let Ok(slot) = self.rx.lock() else {
                return;
            };
            let Some(rx) = slot.as_ref() else {
                return;
            };
            let mut out = Vec::new();
            loop {
                match rx.try_recv() {
                    Ok(ev) => out.push(ev),
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => {
                        if self.running && !out.iter().any(|e| matches!(e,
                            BakerEvent::Completed(_) | BakerEvent::Failed(_) | BakerEvent::Cancelled)) {
                            out.push(BakerEvent::Failed("烘焙工作线程意外退出".into()));
                        }
                        break;
                    }
                }
                if out.len() >= 256 {
                    break;
                }
            }
            out
        };
        let mut finished = false;
        for ev in events {
            match ev {
                BakerEvent::Progress(p) => {
                    self.progress = p;
                }
                BakerEvent::Completed(c) => {
                    finished = true;
                    self.bake_serial += 1;
                    let label = format!("{} {}", c.preset.cli(), self.bake_serial);
                    let snap = BakeSnapshot::from_completion(label, &c);
                    // 04：质量门禁结果必须随快照保留（`Some(false)` = 未通过，`None` = 未知）。
                    let quality_failed = requires_explicit_audition(c.t60_gate_ok);
                    let quality_note = match (c.t60_gate_ok, c.worst_t60_err_pct) {
                        (Some(false), Some(d)) if d.is_finite() => {
                            format!(" · 质量告警 {d:.2}%（需显式试听才会换包）")
                        }
                        (Some(false), _) => " · 质量告警（需显式试听才会换包）".to_string(),
                        (None, _) => " · 质量未知".to_string(),
                        (Some(true), _) => String::new(),
                    };
                    self.error = None;
                    self.snapshots.push(snap);
                    if self.snapshots.len() > MAX_BAKE_SNAPSHOTS {
                        self.snapshots.remove(0);
                        self.active_audition = self.active_audition.and_then(|i| i.checked_sub(1));
                    }
                    // 默认对比最近两次烘焙（A/B）
                    let n = self.snapshots.len();
                    if n >= 2 {
                        self.compare_a = Some(n - 2);
                        self.compare_b = Some(n - 1);
                    } else if n == 1 {
                        self.compare_a = Some(0);
                        self.compare_b = None;
                    }
                    if let Some(prepared) = c.prepared {
                        // 06/04：质量门禁未通过的产物**不得**自动换包，只入队等用户显式试听；
                        // 无头路径经 `take_pending_hot_bundle()` 仍取到准备结果（只证明 prepared）。
                        self.queue_pending(c.bundle_path.clone(), prepared, quality_failed);
                    }
                    // 被淘汰快照的未应用产物一并淘汰（磁盘产物保留，可再次显式试听）。
                    self.prune_pending_to_snapshots();
                    self.status = Some(format!(
                        "烘焙完成: {} tris · {} patches · {} rays · {} ms{}",
                        c.tri_count, c.num_patches, c.total_rays, c.elapsed_ms, quality_note
                    ));
                    self.progress = BakeProgress {
                        stage: "done".into(),
                        pct: 100.0,
                        elapsed_ms: c.elapsed_ms,
                        detail: format!("{} tris", c.tri_count),
                    };
                    // 烘焙成功后自动刷新共享产物目录，确保 Renderer 与 Baker 列表即时同步
                    self.rescan_artifacts_dir();
                }
                BakerEvent::Log(line) => {
                    self.push_sidecar_log(line);
                }
                BakerEvent::Failed(e) => {
                    finished = true;
                    self.error = Some(e);
                    self.status = None;
                }
                BakerEvent::Cancelled => {
                    finished = true;
                    self.status = Some("烘焙已取消".into());
                    self.progress.pct = 0.0;
                    self.progress.stage = "cancelled".into();
                }
            }
        }
        if finished {
            self.running = false;
            self.join.take();
            self.cancel = None;
            if let Ok(mut slot) = self.rx.lock() {
                *slot = None;
            }
        }
    }

    /// 轮询试听加载结果（成功 → 交给统一的热重载通道）。
    fn poll_audition(&mut self) {
        let event = {
            let Ok(slot) = self.audition_rx.lock() else {
                return;
            };
            let Some(rx) = slot.as_ref() else {
                return;
            };
            match rx.try_recv() {
                Ok(res) => Some(res),
                Err(mpsc::TryRecvError::Empty) => None,
                Err(mpsc::TryRecvError::Disconnected) => Some(Err("试听加载线程异常退出".into())),
            }
        };
        let Some(res) = event else {
            return;
        };
        if let Ok(mut slot) = self.audition_rx.lock() { *slot = None; }
        let Some(path) = self.audition_target.take() else { return };
        match res {
            Ok(prepared) if self.snapshots.iter().any(|s| s.bundle_path == path) => {
                // 试听是用户显式动作：即使该产物质量门禁未通过，也允许换包。
                self.queue_pending(path, prepared, false);
                self.error = None;
                self.status = Some("试听准备完成，等待切换".into());
            }
            Ok(_) => self.error = Some("试听快照已移出列表".into()),
            Err(e) => {
                self.error = Some(e);
                self.status = None;
            }
        }
    }

    /// 追加一条侧车自己的日志（与 baker stdout/stderr 共用同一个有界日志环）。
    fn push_sidecar_log(&mut self, line: String) {
        self.log.push(line);
        while self.log.len() > MAX_LOG_LINES {
            self.log.remove(0);
        }
    }

    /// 排队一份待应用产物。**绝不静默覆盖**先前未被取走的产物；超限时淘汰最旧的一份并留痕。
    fn queue_pending(
        &mut self,
        bundle_path: PathBuf,
        prepared: HotReloadPrepared,
        requires_explicit_audition: bool,
    ) {
        self.pending.push_back(PendingHotBundle {
            bundle_path,
            prepared,
            requires_explicit_audition,
        });
        while self.pending.len() > MAX_PENDING_HOT_BUNDLES {
            if let Some(dropped) = self.pending.pop_front() {
                let note = format!(
                    "待应用产物积压超过 {} 份，已淘汰较早的一份 {}（磁盘产物保留，可重新试听）",
                    MAX_PENDING_HOT_BUNDLES,
                    dropped.bundle_path.display()
                );
                self.push_sidecar_log(note.clone());
                self.status = Some(note);
            }
        }
    }

    /// 淘汰已不在快照列表里的待应用产物（磁盘产物不受影响，仍可再次显式试听）。
    fn prune_pending_to_snapshots(&mut self) {
        let snapshots = &self.snapshots;
        self.pending
            .retain(|p| snapshots.iter().any(|s| s.bundle_path == p.bundle_path));
    }

    /// 当前待应用产物份数（HUD/回归用）。
    pub fn pending_hot_bundle_count(&self) -> usize {
        self.pending.len()
    }

    /// 取走最早的一份待热重载产物（**拉取式**：无头/闭环调用方自行决定是否只记录 prepared）。
    ///
    /// 质量门禁未通过的产物也会被交付——无头路径仍需拿到准备结果，由调用方区分
    /// "prepared" 与"已应用"。
    pub fn take_pending_hot_bundle(&mut self) -> Option<HotReloadPrepared> {
        self.pending.pop_front().map(|p| p.prepared)
    }

    /// M3：按规范路径（或精确路径）在本会话快照列表中查找对应下标，免疫快照环淘汰造成的下标漂移。
    pub fn find_snapshot_index_by_path(&self, path: &Path) -> Option<usize> {
        let target_canon = std::fs::canonicalize(path).ok();
        self.snapshots.iter().position(|s| {
            target_canon
                .as_ref()
                .zip(std::fs::canonicalize(&s.bundle_path).ok().as_ref())
                .map(|(a, b)| a == b)
                .unwrap_or_else(|| s.bundle_path == path)
        })
    }

    /// 计算 Renderer 中下一次「切换 A/B」应切到的快照下标。
    pub fn next_ab_snapshot_index(&self) -> Option<usize> {
        if self.snapshots.is_empty() {
            return None;
        }
        match (self.compare_a, self.compare_b) {
            (Some(ia), Some(ib)) if self.active_audition == Some(ib) => Some(ia),
            (Some(_ia), Some(ib)) => Some(ib),
            (_, Some(ib)) => Some(ib),
            (Some(ia), None) => Some(ia),
            (None, None) => Some(self.snapshots.len() - 1),
        }
    }

    /// M3：计算 Renderer 中下一次「切换 A/B」应切到的快照稳定路径。
    pub fn next_ab_snapshot_path(&self) -> Option<PathBuf> {
        self.next_ab_snapshot_index()
            .and_then(|i| self.snapshots.get(i))
            .map(|s| s.bundle_path.clone())
    }

    /// GUI 自动换包：只取质量门禁**未拦下**的产物；需显式试听的留在队列里等用户操作。
    #[allow(dead_code)]
    fn take_auto_pending_hot_bundle(&mut self) -> Option<(PathBuf, HotReloadPrepared)> {
        let idx = self.pending.iter().position(|p| !p.requires_explicit_audition)?;
        self.pending.remove(idx).map(|p| (p.bundle_path, p.prepared))
    }

    /// 处理一条换包回执（06 / 失败清除 active）：**成功才**把快照标为已应用；
    /// 失败（已回滚或已显式静音降级）必须清除 active 声明，不得继续声称某个快照在试听。
    ///
    /// 返回需要写入 HUD 的 `(t60_s, tri_count)`；失败或缺少 staged 记录时不更新界面。
    #[allow(dead_code)]
    fn handle_reload_receipt(
        &mut self,
        staged: Option<(PathBuf, [f64; 6], usize)>,
        result: Result<bool, String>,
    ) -> Option<([f64; 6], usize)> {
        match result {
            Ok(applied) => {
                let (path, bands, triangles) = staged?;
                if applied {
                    self.hot_reload_count += 1;
                    let idx = self.snapshots.iter().position(|s| s.bundle_path == path);
                    self.active_audition = idx;
                    if let Some(i) = idx {
                        self.snapshots[i].hot_reload_applied = true;
                    }
                    self.status = Some(if idx.is_some() {
                        "音频会话已切换".into()
                    } else {
                        "音频会话已切换（该产物已不在快照列表）".into()
                    });
                } else {
                    // 无音频设备：只更新房间模型，不得声称已试听。
                    self.active_audition = None;
                    self.status = Some("仅房间模型已更新，未启用音频".into());
                }
                Some((bands, triangles))
            }
            Err(e) => {
                // 失败清除 active：换包未应用，音频会话可能已回滚或已显式静音降级。
                self.active_audition = None;
                self.error = Some(format!("切换失败: {e}"));
                self.status = None;
                None
            }
        }
    }

    /// 设置 Renderer 扫描的烘焙产物目录并立即重新扫描：
    /// - 若选择的是单个 `.sabundle` 目录（M5），`artifacts_dir` 保留该单包路径，而 Baker 的 `out_dir` 自动指向其父目录
    ///   （绝不把后续烘焙写进既有 `.sabundle` 内部）；
    /// - 若选择的是普通父目录，保持 `out_dir` 与 `artifacts_dir` 同步。
    pub fn set_artifacts_dir(&mut self, dir: impl Into<String>) {
        let clean = crate::import::sanitize_path_input(&dir.into());
        self.artifacts_dir = clean.clone();
        let p = PathBuf::from(&clean);
        if has_sabundle_ext(&p) || is_valid_bundle_dir(&p) {
            let parent = p
                .parent()
                .filter(|d| !d.as_os_str().is_empty())
                .map(|d| d.to_string_lossy().into_owned())
                .unwrap_or_else(|| "rart_bake_out".into());
            self.out_dir = parent;
        } else {
            self.out_dir = clean;
        }
        self.rescan_artifacts_dir();
    }

    /// 设置 Baker 输出目录（M5：若用户误选了 `.sabundle` 目录，自动回退到其父目录；并同步更新 `artifacts_dir` 扫描）。
    pub fn set_baker_out_dir(&mut self, dir: impl Into<String>) {
        let clean = crate::import::sanitize_path_input(&dir.into());
        let p = PathBuf::from(&clean);
        if has_sabundle_ext(&p) || is_valid_bundle_dir(&p) {
            let parent = p
                .parent()
                .filter(|d| !d.as_os_str().is_empty())
                .map(|d| d.to_string_lossy().into_owned())
                .unwrap_or_else(|| "rart_bake_out".into());
            self.out_dir = parent;
            self.artifacts_dir = clean;
        } else {
            self.out_dir = clean.clone();
            self.artifacts_dir = clean;
        }
        self.rescan_artifacts_dir();
    }

    /// 重新扫描当前 `artifacts_dir` 下的有效 `.sabundle` 产物（轻量只读 `manifest.json`，零卡顿）。
    pub fn rescan_artifacts_dir(&mut self) {
        let clean = crate::import::sanitize_path_input(&self.artifacts_dir);
        self.artifacts_dir = clean.clone();
        if clean.is_empty() {
            self.disk_bundles.clear();
            self.disk_scan_dir_missing = true;
            self.disk_scan_error = None;
            self.disk_scan_status = Some("未设置烘焙产物目录 / Artifacts dir not set".into());
            return;
        }
        let dir = PathBuf::from(&clean);
        if !dir.exists() {
            self.disk_bundles.clear();
            self.disk_scan_dir_missing = true;
            self.disk_scan_error = None;
            self.disk_scan_status = Some(format!(
                "目录尚不存在（首次烘焙后自动创建） / Dir not found yet: {clean}"
            ));
            return;
        }
        self.disk_scan_dir_missing = false;
        match scan_baker_artifacts_dir(&dir) {
            Ok(entries) => {
                let n = entries.len();
                self.disk_bundles = entries;
                self.disk_scan_error = None;
                self.disk_scan_status = Some(if n == 0 {
                    format!("目录中未发现 .sabundle / No .sabundle found in {clean}")
                } else {
                    format!("{n} baked bundle(s) found")
                });
            }
            Err(e) => {
                self.disk_bundles.clear();
                self.disk_scan_error = Some(e);
                self.disk_scan_status = None;
            }
        }
    }

    /// M7：在单条持久化后台工作线程上异步读取并校验磁盘 `.sabundle`（最新槽位覆盖合并，连点零线程风暴）。
    pub fn request_load_disk_bundle(&mut self, bundle_path: PathBuf, label: String) {
        self.disk_load_request_id = self.disk_load_request_id.wrapping_add(1);
        let req_id = self.disk_load_request_id;
        self.pending_ready_disk_bundle = None;
        self.disk_loading_label = Some(label.clone());
        self.error = None;

        let submit_res = match self.disk_load_worker.lock() {
            Ok(mut guard) => {
                if guard.is_none() {
                    match DiskBundleLoadWorker::spawn() {
                        Ok(w) => {
                            *guard = Some(w);
                            Ok(())
                        }
                        Err(e) => Err(e),
                    }
                } else {
                    Ok(())
                }
                .map(|()| {
                    if let Some(w) = guard.as_ref() {
                        w.submit(DiskBundleLoadJob {
                            request_id: req_id,
                            bundle_path,
                            label,
                        });
                    }
                })
            }
            Err(_) => Err("后台产物加载工作线程锁已损坏".into()),
        };
        if let Err(e) = submit_res {
            self.disk_loading_label = None;
            self.error = Some(e);
        }
    }

    /// 取消或丢弃任何进行中/待应用的磁盘 `.sabundle` 加载（进入 Baker 时调用，杜绝污染挂起态）。
    pub fn cancel_pending_disk_load(&mut self) {
        self.disk_load_request_id = self.disk_load_request_id.wrapping_add(1);
        self.disk_loading_label = None;
        self.pending_ready_disk_bundle = None;
        if let Ok(guard) = self.disk_load_worker.lock() {
            if let Some(w) = guard.as_ref() {
                if let Ok(mut s) = w.slot.0.lock() {
                    s.pending = None;
                }
            }
        }
    }

    /// 非阻塞轮询后台磁盘 `.sabundle` 加载结果。
    ///
    /// **模式隔离硬约束**：仅当 `in_renderer == true` 时才会暂存就绪产物供 Renderer 应用；
    /// 若加载期间用户已切到 `AppMode::Baker`，则直接干净丢弃，绝不触发音频或修改挂起会话！
    pub fn poll_disk_bundle_load(&mut self, in_renderer: bool) {
        let mut drained: Vec<DiskBundleLoadResult> = Vec::new();
        let mut disconnected = false;
        {
            let Ok(mut guard) = self.disk_load_worker.lock() else {
                return;
            };
            let Some(worker) = guard.as_ref() else {
                return;
            };
            loop {
                match worker.rx.try_recv() {
                    Ok(msg) => drained.push(msg),
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => {
                        disconnected = true;
                        break;
                    }
                }
            }
            if disconnected {
                *guard = None;
            }
        }

        if disconnected && drained.is_empty() && self.disk_loading_label.is_some() {
            self.disk_loading_label = None;
            if in_renderer {
                self.error = Some("后台加载线程异常退出".into());
            }
            return;
        }

        // 只消费与最新 `disk_load_request_id` 匹配的结果，自动忽略过期连点
        let Some(msg) = drained
            .into_iter()
            .rev()
            .find(|m| m.request_id == self.disk_load_request_id)
        else {
            return;
        };

        self.disk_loading_label = None;
        if !in_renderer {
            // 用户已切入 Baker 离线模式：干净丢弃，绝不唤醒或触碰音频会话
            self.pending_ready_disk_bundle = None;
            return;
        }
        match msg.result {
            Ok(prepared) => {
                self.pending_ready_disk_bundle = Some(ReadyDiskBundle {
                    bundle_path: msg.bundle_path,
                    label: msg.label,
                    prepared,
                });
                self.error = None;
            }
            Err(e) => {
                self.pending_ready_disk_bundle = None;
                self.error = Some(e);
            }
        }
    }

    /// 取走已在后台完成校验与预热的磁盘 `.sabundle`（由 Renderer 的 `renderer_ab_audition_system` 消费）。
    pub fn take_ready_disk_bundle(&mut self) -> Option<ReadyDiskBundle> {
        self.pending_ready_disk_bundle.take()
    }

    /// A/B 对比（返回 `None` 表示快照不足）。
    pub fn comparison(&self) -> Option<AbComparison> {
        let a = self.compare_a.and_then(|i| self.snapshots.get(i))?;
        let b = self.compare_b.and_then(|i| self.snapshots.get(i))?;
        Some(compare_snapshots(a, b))
    }
}

/// 侧车主线程轮询系统（无条件运行）：
/// - 拉取后台 `rart-baker` 进度、日志并保存已完成 `BakeSnapshot`（绝不自动启动音频）；
/// - 轮询后台磁盘 `.sabundle` 异步加载（仅在 `AppMode::Renderer` 下交付就绪产物，Baker 下干净丢弃）。
pub fn baker_sidecar_system(
    mode: Res<State<crate::ui::AppMode>>,
    mut sidecar: ResMut<BakerSidecar>,
) {
    sidecar.poll();
    sidecar.poll_disk_bundle_load(*mode.get() == crate::ui::AppMode::Renderer);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn explicit_missing_material_is_not_silently_ignored() {
        let mut sidecar = BakerSidecar::default();
        sidecar.materials_csv_path = "missing-material.csv".into();
        assert_eq!(sidecar.request_from_fields().materials_csv, Some(PathBuf::from("missing-material.csv")));
    }

    #[test]
    fn silent_baker_fixture() {
        if std::env::var_os("RART_TEST_SILENT_BAKER").is_some() {
            std::thread::sleep(std::time::Duration::from_secs(8));
        }
    }

    #[test]
    fn cancellation_does_not_wait_for_a_progress_line() {
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "baker_sidecar::tests::silent_baker_fixture"])
            .env("RART_TEST_SILENT_BAKER", "1")
            .stdout(Stdio::piped()).spawn().unwrap();
        let cancel = Arc::new(AtomicBool::new(false));
        let flag = cancel.clone();
        let trigger = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(150));
            flag.store(true, Ordering::Release);
        });
        let start = Instant::now();
        let result = supervise(&mut child, &cancel, &mpsc::channel().0,
            BakePreset::Fast, start, Path::new("unused"));
        trigger.join().unwrap();
        assert_eq!(result.unwrap_err(), "烘焙已取消");
        assert!(start.elapsed().as_secs() < 4);
        assert!(child.try_wait().unwrap().is_some());
    }

    // ───────── M6：Item-05 拒收回归（mock 子进程，不依赖真实 rart-baker） ─────────

    /// 独立的临时目录（每个用例一份，结尾清掉）。
    fn sidecar_test_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "rart_ar_sidecar_{}_{}",
            std::process::id(),
            tag
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// 起一个"假 baker"子进程：把 `jsonl` 写进 `dir/progress.jsonl`，由系统 shell
    /// 原样输出后按 `exit_code` 退出。
    ///
    /// Windows 走 `cmd /C "type progress.jsonl & exit /b N"`，Unix 走
    /// `sh -c "cat progress.jsonl; exit N"`——与 `cancellation_does_not_wait_for_a_progress_line`
    /// 的静默子进程同一思路（绝不依赖真实 `rart-baker` 可执行文件）。
    fn spawn_mock_baker_child(dir: &Path, jsonl: &str, exit_code: i32) -> std::process::Child {
        std::fs::write(dir.join("progress.jsonl"), format!("{jsonl}\n")).unwrap();
        #[cfg(windows)]
        let script = format!("type progress.jsonl & exit /b {exit_code}");
        #[cfg(not(windows))]
        let script = format!("cat progress.jsonl; exit {exit_code}");
        #[cfg(windows)]
        let mut cmd = Command::new("cmd");
        #[cfg(not(windows))]
        let mut cmd = Command::new("sh");
        #[cfg(windows)]
        cmd.args(["/C", script.as_str()]);
        #[cfg(not(windows))]
        cmd.args(["-c", script.as_str()]);
        cmd.current_dir(dir)
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .stdin(Stdio::null())
            .spawn()
            .expect("启动 mock baker 子进程失败")
    }

    fn supervise_mock(
        child: &mut std::process::Child,
        expected: &Path,
    ) -> Result<Box<BakeCompletion>, String> {
        let cancel = Arc::new(AtomicBool::new(false));
        supervise(
            child,
            &cancel,
            &mpsc::channel().0,
            BakePreset::Fast,
            Instant::now(),
            expected,
        )
    }

    /// Item-05 (a)：退出码 0 但**没有 `done` 事件** → 必须拒收。
    ///
    /// 即使目标 `.sabundle` 目录已经存在（甚至看起来有 manifest/patches），
    /// 也不能凭"磁盘上有个东西"认定烘焙成功。
    #[test]
    fn supervise_rejects_zero_exit_child_without_done_event() {
        let dir = sidecar_test_dir("no_done");
        let expected = dir.join("out.sabundle");
        std::fs::create_dir_all(&expected).unwrap();
        std::fs::write(expected.join("manifest.json"), b"{}").unwrap();
        std::fs::write(expected.join("patches.bin"), b"\0\0\0\0").unwrap();

        let mut child = spawn_mock_baker_child(&dir, "", 0);
        let err = supervise_mock(&mut child, &expected)
            .expect_err("退出码 0 但没有 done 事件必须被拒收");
        assert!(
            err.contains("done"),
            "必须说明缺少 done 事件: {err}"
        );
        assert!(
            child.try_wait().unwrap().is_some(),
            "子进程应已结束"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Item-05 (b)：先发 `done` 事件，再以退出码 1 结束 → 必须拒收（不得当作成功）。
    #[test]
    fn supervise_rejects_nonzero_exit_after_done_event() {
        let dir = sidecar_test_dir("exit1_after_done");
        let expected = dir.join("out.sabundle");
        std::fs::create_dir_all(&expected).unwrap();
        let done = format!(
            r#"{{"stage":"done","pct":100.0,"elapsed_ms":10,"bundle_path":"{}","t20_s":[1.0,1.0,1.0,1.0,1.0,1.0],"d50":[0.5,0.5,0.5,0.5,0.5,0.5],"escaped_rays":0,"preset":"fast","num_triangles":3,"num_patches":1}}"#,
            expected.to_string_lossy().replace('\\', "/")
        );
        let mut child = spawn_mock_baker_child(&dir, &done, 1);
        let err = supervise_mock(&mut child, &expected)
            .expect_err("done 事件后以非零码退出必须被拒收");
        assert!(
            err.contains("Baker"),
            "错误必须指出是 baker 的退出状态: {err}"
        );
        assert!(
            !err.contains("缺少本次烘焙的 done 事件"),
            "本用例的 done 事件是完整的，失败原因必须是退出码: {err}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Item-05 (c)：`done` 事件的 `bundle_path` 与实际请求不符 → 必须拒收。
    #[test]
    fn supervise_rejects_done_event_with_mismatched_bundle_path() {
        let dir = sidecar_test_dir("mismatched_bundle");
        let expected = dir.join("wanted.sabundle");
        std::fs::create_dir_all(&expected).unwrap();
        let other = dir.join("other.sabundle");
        let done = format!(
            r#"{{"stage":"done","pct":100.0,"elapsed_ms":10,"bundle_path":"{}","t20_s":[1.0,1.0,1.0,1.0,1.0,1.0],"d50":[0.5,0.5,0.5,0.5,0.5,0.5],"escaped_rays":0,"preset":"fast","num_triangles":3,"num_patches":1}}"#,
            other.to_string_lossy().replace('\\', "/")
        );
        let mut child = spawn_mock_baker_child(&dir, &done, 0);
        let err = supervise_mock(&mut child, &expected)
            .expect_err("bundle_path 不匹配必须被拒收");
        assert!(
            err.contains("产物路径或预设不符"),
            "必须明确指出路径不符: {err}"
        );
        assert!(
            err.contains("other.sabundle"),
            "错误必须带上 baker 实际返回的路径: {err}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parse_progress_line_accepts_jsonl_and_rejects_noise() {
        let p = parse_progress_line(
            r#"{"stage":"art_rays","pct":45.0,"elapsed_ms":840,"detail":"Traced 100000 rays"}"#,
        );
        match p {
            Some(BakerEvent::Progress(p)) => {
                assert_eq!(p.stage, "art_rays");
                assert!((p.pct - 45.0).abs() < 1e-6);
                assert_eq!(p.elapsed_ms, 840);
                assert!(p.detail.contains("100000"));
                assert!(p.label(true).contains("ART"));
                assert!(p.label(false).contains("ART"));
            }
            other => panic!("应解析为进度事件: {other:?}"),
        }
        // 非 JSON 噪声 → None
        assert!(parse_progress_line("tracing 100%...").is_none());
        assert!(parse_progress_line("").is_none());
        assert!(parse_progress_line("{\"pct\":1}").is_none());
        // rart-core ART 内核输出到 stdout 的中文诊断行必须被忽略（3B 契约：前缀过滤）
        assert!(parse_progress_line("⚠️ 镜面子核有 12 列整列为零，已回退一阶近似").is_none());
        assert!(parse_progress_line("  构建 BVH: 5136 tris").is_none());
        // 前缀不完整的 JSON 也被拒绝
        assert!(parse_progress_line("{\"pct\":45.0,\"stage\":\"art_rays\"}").is_none());
        // done 事件
        let done = parse_progress_line(
            r#"{"stage":"done","pct":100.0,"elapsed_ms":1680,"bundle_path":"out/a.sabundle","band_hz":[125,250,500,1000,2000,4000],"t20_s":[1.2,1.1,1.0,0.9,0.8,0.7],"t30_s":[1.4,1.3,1.2,1.1,1.0,0.9],"d50":[0.5,0.6,0.7,0.8,0.9,0.95],"escaped_rays":0,"art_escaped_rays":4596,"total_rays":123456,"preset":"full","num_triangles":5136,"num_patches":8}"#,
        );
        match done {
            Some(BakerEvent::Completed(c)) => {
                assert_eq!(c.bundle_path, PathBuf::from("out/a.sabundle"));
                assert!((c.t20_s[3] - 0.9).abs() < 1e-9);
                assert!((c.t30_s[3] - 1.1).abs() < 1e-9, "done 事件的 t30_s 应被保留");
                assert_eq!(c.escaped_rays, 0);
                assert_eq!(c.art_escaped_rays, 4596, "done 事件的 art_escaped_rays 应被保留");
                assert_eq!(c.num_patches, 8);
                assert_eq!(c.total_rays, 123456);
                assert_eq!(c.preset, BakePreset::Full);
                assert_eq!(c.band_hz[3], 1000.0);
                assert_eq!(c.tri_count, 5136);
            }
            other => panic!("应解析为完成事件: {other:?}"),
        }
        // null 频段 = 不可测 → NaN（HUD 显示「—」，A/B 求差跳过）
        match parse_progress_line(
            r#"{"stage":"done","pct":100.0,"bundle_path":"out/b.sabundle","t20_s":[1.0,null,0.8,null,0.6,0.5],"d50":[0.4,0.5,null,0.7,0.8,0.9],"escaped_rays":0}"#,
        ) {
            Some(BakerEvent::Completed(c)) => {
                assert!(c.t20_s[0].is_finite());
                assert!(c.t20_s[1].is_nan(), "null 频段应记为 NaN");
                assert!(c.t30_s.iter().all(|v| v.is_nan()), "缺失 t30_s 应回退 NaN");
                assert!(c.d50[2].is_nan());
                assert_eq!(c.band_hz, BAND_HZ, "缺失 band_hz 应回退内置 6 段");
            }
            other => panic!("应解析为完成事件: {other:?}"),
        }
        // error 事件：3B 真实格式是 `"error": "..."` 且 `"detail": null`（Interop H2）
        match parse_progress_line(
            r#"{"stage":"error","pct":20.0,"error":"BVH build failed: 12 non-manifold edges","detail":null}"#,
        ) {
            Some(BakerEvent::Failed(e)) => {
                assert!(e.contains("BVH"), "错误消息应来自 error 字段: {e}");
                assert!(e.contains("non-manifold"));
                assert!(!e.contains("null"), "不得把 JSON null 当成错误文本: {e}");
            }
            other => panic!("应解析为失败事件: {other:?}"),
        }
        // 兼容旧格式：只有 detail 时仍能取到消息
        match parse_progress_line(r#"{"stage":"error","detail":"legacy failure"}"#) {
            Some(BakerEvent::Failed(e)) => assert_eq!(e, "legacy failure"),
            other => panic!("应解析为失败事件: {other:?}"),
        }
        // 两字段都缺失 → 兜底文案而非空串
        match parse_progress_line(r#"{"stage":"error"}"#) {
            Some(BakerEvent::Failed(e)) => assert!(!e.is_empty()),
            other => panic!("应解析为失败事件: {other:?}"),
        }
        // 进度阶段名的中英标签
        let mut prog = BakeProgress::default();
        prog.stage = "write_bundle".into();
        prog.pct = 98.0;
        assert!(prog.label(true).contains("98"));
        assert!(prog.label(false).contains("98"));
        prog.stage.clear();
        assert!(prog.label(true).contains("准备"));
        assert!(prog.label(false).contains("Preparing"));
    }

    #[test]
    fn bake_request_emits_documented_cli_flags() {
        let mut req = BakerRequest::new("room.obj", "out/fast.sabundle");
        req.preset = BakePreset::Full;
        req.materials_csv = Some(PathBuf::from("materials.csv"));
        req.extra_elements = Some(PathBuf::from("el.json"));
        req.face_materials = Some(PathBuf::from("fm.json"));
        req.fem = true;
        let args = req.to_args();
        // 3B 契约：`rart-baker build <mesh> [--materials csv] -o <out>` 子命令形式
        assert_eq!(args[0], "build");
        assert_eq!(args[1], "room.obj");
        assert!(args.contains(&"--materials".to_string()));
        assert!(args.contains(&"materials.csv".to_string()));
        assert!(args.contains(&"-o".to_string()));
        assert!(args.contains(&"out/fast.sabundle".to_string()));
        assert!(!args.contains(&"--mesh".to_string()), "不应再使用旧的 --mesh 形式");
        assert!(args.contains(&"--preset".to_string()));
        assert!(args.contains(&"full".to_string()));
        assert!(args.contains(&"--progress-jsonl".to_string()));
        assert!(args.contains(&"--extra-elements".to_string()));
        assert!(args.contains(&"el.json".to_string()));
        assert!(args.contains(&"--face-materials".to_string()));
        assert!(args.contains(&"--fem".to_string()));
        let line = req.command_line(Path::new("rart-baker"));
        assert!(line.starts_with("rart-baker build room.obj"), "{line}");
        assert!(line.contains("--preset full"));
        assert!(line.contains("-o out/fast.sabundle"));
        // fast 预设
        let mut fast = BakerRequest::new("a.obj", "b");
        fast.preset = BakePreset::Fast;
        assert!(fast.to_args().contains(&"fast".to_string()));
        assert!(!fast.to_args().contains(&"--materials".to_string()));
        assert!(BakePreset::Fast.label(true).contains("快速"));
        assert!(BakePreset::Full.label(false).contains("Full"));
    }

    #[test]
    fn ab_snapshot_comparison_reports_mid_high_t20_drop() {
        let a = BakeSnapshot {
            label: "A bare".into(),
            preset: BakePreset::Fast,
            bundle_path: PathBuf::from("a.sabundle"),
            bundle_fnv1a64: None,
            band_hz: BAND_HZ,
            t20_s: [1.60, 1.55, 1.50, 1.45, 1.40, 1.30],
            t30_s: [1.60, 1.55, 1.50, 1.45, 1.40, 1.30],
            d50: [0.30, 0.32, 0.34, 0.36, 0.38, 0.40],
            escaped_rays: 0,
            art_escaped_rays: 4596,
            geometry_evidence: None,
            t60_gate_ok: None,
            worst_t60_err_pct: None,
            elapsed_ms: 900,
            tri_count: 5000,
            num_patches: 6,
            created_at: Instant::now(),
            hot_reload_applied: true,
        };
        let b = BakeSnapshot {
            label: "B treated".into(),
            preset: BakePreset::Fast,
            bundle_path: PathBuf::from("b.sabundle"),
            bundle_fnv1a64: None,
            band_hz: BAND_HZ,
            t20_s: [1.30, 1.10, 0.90, 0.75, 0.65, 0.55],
            t30_s: [1.30, 1.10, 0.90, 0.75, 0.65, 0.55],
            d50: [0.35, 0.45, 0.60, 0.72, 0.80, 0.86],
            escaped_rays: 0,
            art_escaped_rays: 4596,
            geometry_evidence: None,
            t60_gate_ok: None,
            worst_t60_err_pct: None,
            elapsed_ms: 950,
            tri_count: 5008,
            num_patches: 14,
            created_at: Instant::now(),
            hot_reload_applied: true,
        };
        let cmp = compare_snapshots(&a, &b);
        assert_eq!(cmp.t20.len(), 6);
        assert_eq!(cmp.d50.len(), 6);
        assert!((cmp.t20[3].delta - (0.75 - 1.45)).abs() < 1e-9);
        assert!((cmp.t20[0].band_hz - 125.0).abs() < 1e-9);
        // 中高频（>= 500 Hz）T20 平均应显著下降
        assert!(cmp.mid_high_t20_delta() < -0.5, "{}", cmp.mid_high_t20_delta());
        // D50 上升（扩散/清晰度提升）
        assert!(cmp.d50[3].delta > 0.3);
        assert!(a.summary(true).contains("A bare"));
        assert!(b.summary(false).contains("B treated"));
        assert!(a.summary(false).contains("escaped"));
        // 不可测频段（NaN）在 HUD 上显示「—」且不参与中高频均值
        let mut nan = a.clone();
        nan.t20_s[3] = f64::NAN;
        let cmp2 = compare_snapshots(&nan, &b);
        assert_eq!(cmp2.t20[3].delta_label(), "—");
        assert!(!cmp2.t20[3].is_finite());
        assert!(cmp2.t20[4].is_finite());
        assert!(nan.summary(true).contains("T20 n/a"));
    }

    #[test]
    fn sidecar_reports_missing_binary_and_polls_empty_channel_safely() {
        let mut sidecar = BakerSidecar::default();
        sidecar.binary = None;
        let err = sidecar.start(BakerRequest::new("nope.obj", "out"));
        assert!(err.is_err());
        assert!(sidecar.error.as_deref().unwrap_or("").contains("rart-baker"));
        assert!(!sidecar.is_running());

        // 空通道轮询不应 panic / 不应改变运行态
        sidecar.binary = Some(PathBuf::from("rart-baker"));
        sidecar.poll();
        assert!(!sidecar.is_running());
        assert!(sidecar.take_pending_hot_bundle().is_none());
        assert!(sidecar.comparison().is_none());

        // 模拟事件流：进度 + 失败（不启动真实进程）
        let (tx, rx) = mpsc::channel();
        if let Ok(mut slot) = sidecar.rx.lock() {
            *slot = Some(rx);
        }
        sidecar.running = true;
        tx.send(BakerEvent::Progress(BakeProgress {
            stage: "art_rays".into(),
            pct: 45.0,
            elapsed_ms: 840,
            detail: "Traced 100000 rays".into(),
        }))
        .unwrap();
        sidecar.poll();
        assert!((sidecar.progress.pct - 45.0).abs() < 1e-6);
        assert_eq!(sidecar.progress.stage, "art_rays");
        tx.send(BakerEvent::Failed("BVH 构建失败".into())).unwrap();
        sidecar.poll();
        assert!(!sidecar.running);
        assert!(sidecar.error.as_deref().unwrap_or("").contains("BVH"));
        assert!(sidecar.snapshots.is_empty());
        // 命令预览
        assert!(sidecar.command_line_preview().contains("--progress-jsonl"));
    }

    #[test]
    fn discover_baker_binary_never_panics() {
        // 不保证存在，只要求不 panic 且返回可用路径时该路径确实存在
        if let Some(p) = discover_baker_binary() {
            assert!(p.is_file());
        }
    }

    // ───────── 回归：pending 不覆盖 / 质量门禁 / 失败清除 active / 管道线程限时 ─────────

    /// 回归用房间产物（跨仓参考产物，只读；缺失时相关用例跳过）。
    fn fixture_bundle_path() -> Option<PathBuf> {
        let p = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../rs-review/implementation/reference/sr/room.sabundle");
        p.is_dir().then_some(p)
    }

    /// 队列/回执用例只关心排队与状态，不做声学缓存构建，因此如实标记 `room_cache_ok = false`。
    fn fixture_prepared(path: &Path) -> Option<HotReloadPrepared> {
        let bundle = rart_core::bundle::Bundle::read(path).ok()?;
        Some(HotReloadPrepared {
            tri_count: bundle.geometry.num_triangles(),
            t60_s: [0.0; 6],
            room_cache_ok: false,
            bundle: Arc::new(bundle),
        })
    }

    fn fixture_snapshot(path: &Path) -> BakeSnapshot {
        BakeSnapshot {
            label: "fixture".into(),
            preset: BakePreset::Fast,
            bundle_path: path.to_path_buf(),
            bundle_fnv1a64: None,
            band_hz: BAND_HZ,
            t20_s: [1.0; 6],
            t30_s: [1.0; 6],
            d50: [0.5; 6],
            escaped_rays: 0,
            art_escaped_rays: 0,
            geometry_evidence: None,
            t60_gate_ok: Some(false),
            worst_t60_err_pct: Some(30.48),
            elapsed_ms: 1,
            tri_count: 36,
            num_patches: 12,
            created_at: Instant::now(),
            hot_reload_applied: false,
        }
    }

    fn fixture_completion(
        path: &Path,
        prepared: HotReloadPrepared,
        gate: Option<bool>,
        worst_pct: Option<f64>,
    ) -> BakeCompletion {
        BakeCompletion {
            bundle_path: path.to_path_buf(),
            bundle_fnv1a64: None,
            band_hz: BAND_HZ,
            t20_s: [1.0; 6],
            t30_s: [1.0; 6],
            d50: [0.5; 6],
            escaped_rays: 0,
            art_escaped_rays: 12,
            geometry_evidence: None,
            t60_gate_ok: gate,
            worst_t60_err_pct: worst_pct,
            elapsed_ms: 42,
            preset: BakePreset::Fast,
            prepared: Some(prepared),
            tri_count: 36,
            num_patches: 12,
            total_rays: 1024,
            // 队列用例不构建声学缓存：如实标记为未校验
            room_cache_ok: false,
        }
    }

    #[test]
    fn quality_gate_maps_three_states() {
        // 只有明确未通过才拦自动换包；未知（旧 baker 无该字段）保持兼容，不据此阻塞
        assert!(!requires_explicit_audition(Some(true)));
        assert!(requires_explicit_audition(Some(false)));
        assert!(!requires_explicit_audition(None));
    }

    #[test]
    fn quality_failed_completion_is_not_auto_applied_but_headless_can_take_prepared() {
        let Some(path) = fixture_bundle_path() else { return };
        let Some(prepared) = fixture_prepared(&path) else { return };
        let mut sidecar = BakerSidecar::default();
        let (tx, rx) = mpsc::channel();
        if let Ok(mut slot) = sidecar.rx.lock() {
            *slot = Some(rx);
        }
        sidecar.running = true;
        tx.send(BakerEvent::Completed(Box::new(fixture_completion(
            &path,
            prepared,
            Some(false),
            Some(30.48),
        ))))
        .unwrap();
        sidecar.poll();

        // 04：质量告警必须随快照保留，并在状态里可见
        assert_eq!(sidecar.snapshots.len(), 1);
        assert_eq!(sidecar.snapshots[0].t60_gate_ok, Some(false));
        let worst = sidecar.snapshots[0].worst_t60_err_pct.unwrap_or(f64::NAN);
        assert!((worst - 30.48).abs() < 1e-9, "worst_t60_err_pct 应被保留: {worst}");
        assert!(sidecar.status.as_deref().unwrap_or("").contains("质量告警"));
        assert!(sidecar.status.as_deref().unwrap_or("").contains("显式试听"));
        // 04/06：质量未通过不得自动换包，产物只排队等用户显式试听
        assert_eq!(sidecar.pending_hot_bundle_count(), 1);
        assert!(sidecar.take_auto_pending_hot_bundle().is_none(), "质量未通过不得自动换包");
        assert_eq!(sidecar.pending_hot_bundle_count(), 1, "队列里的一份不得被取空");
        // 无头路径仍拿到准备结果（只证明 prepared，不证明已应用）
        assert!(sidecar.take_pending_hot_bundle().is_some(), "无头仍应取到准备结果");
        assert_eq!(sidecar.pending_hot_bundle_count(), 0);
        // 回执前不得标记已应用
        assert!(!sidecar.snapshots[0].hot_reload_applied);
        assert_eq!(sidecar.hot_reload_count, 0);
    }

    #[test]
    fn quality_passed_and_unknown_completions_remain_auto_applicable() {
        let Some(path) = fixture_bundle_path() else { return };
        let cases: [(Option<bool>, Option<f64>); 2] = [(Some(true), None), (None, None)];
        for (gate, worst) in cases {
            let Some(prepared) = fixture_prepared(&path) else { return };
            let mut sidecar = BakerSidecar::default();
            let (tx, rx) = mpsc::channel();
            if let Ok(mut slot) = sidecar.rx.lock() {
                *slot = Some(rx);
            }
            sidecar.running = true;
            tx.send(BakerEvent::Completed(Box::new(fixture_completion(
                &path, prepared, gate, worst,
            ))))
            .unwrap();
            sidecar.poll();
            assert!(
                sidecar.take_auto_pending_hot_bundle().is_some(),
                "gate={gate:?} 的产物应可自动换包（未知不阻塞，保持兼容）"
            );
        }
    }

    #[test]
    fn completed_bake_never_overwrites_an_unconsumed_pending_bundle() {
        let Some(path) = fixture_bundle_path() else { return };
        let (Some(first), Some(second)) = (fixture_prepared(&path), fixture_prepared(&path)) else {
            return;
        };
        let mut sidecar = BakerSidecar::default();
        sidecar.queue_pending(PathBuf::from("a.sabundle"), first, false);
        // 第二次完成不得覆盖第一次尚未取走的结果
        sidecar.queue_pending(PathBuf::from("b.sabundle"), second, false);
        assert_eq!(sidecar.pending_hot_bundle_count(), 2);
        let taken_a = sidecar.take_auto_pending_hot_bundle().expect("第一份应可应用");
        assert_eq!(taken_a.0, PathBuf::from("a.sabundle"), "应按完成顺序取用");
        let taken_b = sidecar.take_auto_pending_hot_bundle().expect("第二份应可应用");
        assert_eq!(taken_b.0, PathBuf::from("b.sabundle"));
        assert!(sidecar.take_auto_pending_hot_bundle().is_none());
    }

    #[test]
    fn pending_queue_overflow_drops_the_oldest_and_leaves_a_trace() {
        let Some(path) = fixture_bundle_path() else { return };
        let Some(base) = fixture_prepared(&path) else { return };
        let mut sidecar = BakerSidecar::default();
        for i in 0..(MAX_PENDING_HOT_BUNDLES + 1) {
            let prepared = HotReloadPrepared {
                bundle: base.bundle.clone(),
                tri_count: base.tri_count,
                t60_s: base.t60_s,
                room_cache_ok: base.room_cache_ok,
            };
            sidecar.queue_pending(PathBuf::from(format!("p{i}.sabundle")), prepared, false);
        }
        assert_eq!(sidecar.pending_hot_bundle_count(), MAX_PENDING_HOT_BUNDLES);
        assert!(
            sidecar.log.iter().any(|l| l.contains("淘汰")),
            "超限淘汰必须留痕，不得静默丢弃: {:?}",
            sidecar.log
        );
        // 最新完成的一份仍在队列里
        let mut paths = Vec::new();
        while let Some((p, _)) = sidecar.take_auto_pending_hot_bundle() {
            paths.push(p);
        }
        assert_eq!(
            paths.last().map(|p| p.to_string_lossy().into_owned()),
            Some(format!("p{}.sabundle", MAX_PENDING_HOT_BUNDLES))
        );
    }

    #[test]
    fn explicit_audition_promotes_queued_quality_failed_bundle() {
        let Some(path) = fixture_bundle_path() else { return };
        let Some(prepared) = fixture_prepared(&path) else { return };
        let mut sidecar = BakerSidecar::default();
        sidecar.snapshots.push(fixture_snapshot(&path));
        sidecar.queue_pending(path.clone(), prepared, true);
        assert!(sidecar.take_auto_pending_hot_bundle().is_none());

        sidecar.request_audition(0).expect("显式试听应被接受");
        assert!(
            sidecar.audition_target.is_none(),
            "已准备好的产物不应再起新的读取线程"
        );
        assert_eq!(sidecar.pending_hot_bundle_count(), 1, "不得重复入队");
        let (promoted, _) = sidecar
            .take_auto_pending_hot_bundle()
            .expect("显式试听后允许换包");
        assert_eq!(promoted, path);
    }

    #[test]
    fn pending_of_evicted_snapshot_is_pruned() {
        let Some(path) = fixture_bundle_path() else { return };
        let Some(prepared) = fixture_prepared(&path) else { return };
        let mut sidecar = BakerSidecar::default();
        sidecar.snapshots.push(fixture_snapshot(Path::new("kept.sabundle")));
        sidecar.queue_pending(PathBuf::from("gone.sabundle"), prepared, true);
        sidecar.prune_pending_to_snapshots();
        assert_eq!(sidecar.pending_hot_bundle_count(), 0);
        assert_eq!(sidecar.snapshots.len(), 1, "淘汰只影响内存队列，不动快照与磁盘产物");
    }

    #[test]
    fn failed_swap_clears_active_audition_claim() {
        let mut sidecar = BakerSidecar::default();
        sidecar.snapshots.push(fixture_snapshot(Path::new("x.sabundle")));
        sidecar.active_audition = Some(0);
        let hud = sidecar.handle_reload_receipt(
            Some((PathBuf::from("x.sabundle"), [0.5; 6], 36)),
            Err("恢复原音频会话亦失败，已显式静音降级".into()),
        );
        assert!(hud.is_none(), "失败不得用未应用的产物更新 HUD");
        assert_eq!(sidecar.active_audition, None, "失败必须清除 active 声明");
        assert!(sidecar.error.as_deref().unwrap_or("").contains("切换失败"));
        assert!(!sidecar.snapshots[0].hot_reload_applied);
        assert_eq!(sidecar.hot_reload_count, 0);
    }

    #[test]
    fn snapshot_is_marked_applied_only_after_a_successful_receipt() {
        let mut sidecar = BakerSidecar::default();
        sidecar.snapshots.push(fixture_snapshot(Path::new("x.sabundle")));
        // 仅提交（staged）不算应用
        assert!(!sidecar.snapshots[0].hot_reload_applied);
        assert_eq!(sidecar.hot_reload_count, 0);
        let hud = sidecar.handle_reload_receipt(
            Some((PathBuf::from("x.sabundle"), [0.7; 6], 36)),
            Ok(true),
        );
        assert_eq!(hud.expect("成功回执应更新 HUD").1, 36);
        assert_eq!(sidecar.active_audition, Some(0));
        assert!(sidecar.snapshots[0].hot_reload_applied);
        assert_eq!(sidecar.hot_reload_count, 1);
        assert_eq!(sidecar.status.as_deref(), Some("音频会话已切换"));

        // 无音频设备（Ok(false)）：只更新模型，不得声称已试听
        let mut muted = BakerSidecar::default();
        muted.snapshots.push(fixture_snapshot(Path::new("y.sabundle")));
        muted.active_audition = Some(0);
        let hud = muted.handle_reload_receipt(
            Some((PathBuf::from("y.sabundle"), [0.7; 6], 36)),
            Ok(false),
        );
        assert!(hud.is_some());
        assert_eq!(muted.active_audition, None);
        assert!(!muted.snapshots[0].hot_reload_applied);
        assert_eq!(muted.status.as_deref(), Some("仅房间模型已更新，未启用音频"));
    }

    #[test]
    fn pipe_thread_exit_wait_is_bounded() {
        // 读取线程仍被残留句柄卡住（发送端存活且无结果）：必须限时返回，不得无限等待
        let (sender, rx) = mpsc::channel::<Result<Box<BakeCompletion>, String>>();
        let started = Instant::now();
        let err = recv_pipe_result(&rx, Duration::from_millis(120)).unwrap_err();
        assert!(err.contains("未在"), "{err}");
        assert!(
            started.elapsed() < Duration::from_secs(3),
            "限时等待不得拖住工作线程: {:?}",
            started.elapsed()
        );
        // 发送端已释放且未回传结果 → 视为线程异常退出，同样不阻塞
        drop(sender);
        let err = recv_pipe_result(&rx, Duration::from_millis(50)).unwrap_err();
        assert!(err.contains("异常退出"), "{err}");
    }

    #[test]
    fn stderr_drain_wait_is_bounded() {
        let (tx, rx) = mpsc::channel::<()>();
        assert!(
            !wait_thread_done(&rx, Duration::from_millis(80)),
            "线程未结束时应返回 false"
        );
        drop(tx);
        assert!(wait_thread_done(&rx, Duration::from_millis(80)));
    }

    #[test]
    fn scan_baker_artifacts_dir_handles_parent_direct_and_missing_dirs() {
        let root = sidecar_test_dir("scan_artifacts");

        // 1. 有效产物 A（depth 1）+ 有效产物 B（depth 2）+ 无效子目录（缺 patches.bin）+ 隐藏目录 .git
        let valid_a = root.join("hall_a.sabundle");
        std::fs::create_dir_all(&valid_a).unwrap();
        std::fs::write(
            valid_a.join("manifest.json"),
            r#"{"room_name":"Concert Hall A","num_triangles":1234}"#,
        )
        .unwrap();
        std::fs::write(valid_a.join("patches.bin"), b"BIN").unwrap();

        let nested_parent = root.join("project_b");
        let valid_b = nested_parent.join("studio_b.sabundle");
        std::fs::create_dir_all(&valid_b).unwrap();
        std::fs::write(
            valid_b.join("manifest.json"),
            r#"{"name":"Studio B","geometry":{"num_triangles":567}}"#,
        )
        .unwrap();
        std::fs::write(valid_b.join("patches.bin"), b"BIN").unwrap();

        let invalid = root.join("incomplete.sabundle");
        std::fs::create_dir_all(&invalid).unwrap();
        std::fs::write(invalid.join("manifest.json"), r#"{"name":"Broken"}"#).unwrap();

        let hidden = root.join(".git").join("fake.sabundle");
        std::fs::create_dir_all(&hidden).unwrap();
        std::fs::write(hidden.join("manifest.json"), r#"{"name":"Hidden"}"#).unwrap();
        std::fs::write(hidden.join("patches.bin"), b"BIN").unwrap();

        // 父目录扫描：应精确找到 2 个有效产物，忽略不完整目录与隐藏目录（支持带引号输入）
        let quoted_root = PathBuf::from(format!("\"{}\"", root.display()));
        let entries = scan_baker_artifacts_dir(&quoted_root).expect("父目录扫描应成功");
        assert_eq!(entries.len(), 2, "应只发现 2 个有效 .sabundle: {entries:?}");
        let names: Vec<&str> = entries.iter().map(|e| e.display_name()).collect();
        assert!(names.contains(&"Concert Hall A"), "{names:?}");
        assert!(names.contains(&"Studio B"), "{names:?}");
        let a_entry = entries.iter().find(|e| e.name == "hall_a.sabundle").unwrap();
        assert_eq!(a_entry.num_triangles, Some(1234));
        let b_entry = entries.iter().find(|e| e.name == "studio_b.sabundle").unwrap();
        assert_eq!(b_entry.num_triangles, Some(567));

        // 2. 直接选择某个 .sabundle 目录：智能返回该单个条目
        let direct = scan_baker_artifacts_dir(&valid_a).expect("直接选择 .sabundle 应成功");
        assert_eq!(direct.len(), 1);
        assert_eq!(direct[0].display_name(), "Concert Hall A");
        assert_eq!(direct[0].num_triangles, Some(1234));

        // 3. 缺失目录：不崩溃，返回空列表；BakerSidecar::rescan_artifacts_dir 给出明确提示
        let missing = root.join("does_not_exist_yet");
        let empty = scan_baker_artifacts_dir(&missing).expect("缺失目录不得报错崩溃");
        assert!(empty.is_empty());
        let mut sidecar = BakerSidecar::default();
        sidecar.set_artifacts_dir(missing.to_string_lossy());
        assert!(sidecar.disk_bundles.is_empty());
        assert!(sidecar.disk_scan_dir_missing);
        assert!(sidecar.disk_scan_status.is_some());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn disk_bundle_load_completed_in_baker_is_discarded_without_mutating_state() {
        let Some(path) = fixture_bundle_path() else { return };
        let Some(prepared) = fixture_prepared(&path) else { return };
        let mut sidecar = BakerSidecar::default();
        sidecar.disk_load_request_id = 7;
        sidecar.disk_loading_label = Some("room.sabundle".into());
        let (tx, rx) = mpsc::channel();
        let dummy_slot = Arc::new((Mutex::new(DiskBundleLoadSlot::default()), Condvar::new()));
        if let Ok(mut guard) = sidecar.disk_load_worker.lock() {
            *guard = Some(DiskBundleLoadWorker {
                slot: dummy_slot,
                rx,
            });
        }
        tx.send(DiskBundleLoadResult {
            request_id: 7,
            bundle_path: path.clone(),
            label: "room.sabundle".into(),
            result: Ok(prepared),
        })
        .unwrap();

        // 在 Baker 模式（in_renderer = false）下完成加载：必须干净丢弃，不留下 pending_ready_disk_bundle
        sidecar.poll_disk_bundle_load(false);
        assert!(sidecar.disk_loading_label.is_none());
        assert!(
            sidecar.take_ready_disk_bundle().is_none(),
            "Baker 模式下完成的磁盘产物加载绝不得进入待应用队列"
        );
    }

    /// [M3] `RendererBundleSwitch::SnapshotPath` 使用稳定产物路径，在快照环淘汰旧下标时
    /// 绝不因为下标左移而错载成另一份快照。
    #[test]
    fn m3_snapshot_path_switch_survives_ring_eviction_without_wrong_index() {
        let mut sidecar = BakerSidecar::default();
        for i in 0..4 {
            sidecar
                .snapshots
                .push(fixture_snapshot(Path::new(&format!("snap_{i}.sabundle"))));
        }
        // 在下标 2 排队切换 snap_2.sabundle
        let queued = RendererBundleSwitch::SnapshotPath(PathBuf::from("snap_2.sabundle"));
        sidecar.pending_renderer_switch = Some(queued);

        // 模拟又有 2 份新烘焙完成，触发 MAX_BAKE_SNAPSHOTS=4 环形淘汰（snap_0、snap_1 出队，snap_2 左移至下标 0）
        for i in 4..6 {
            sidecar
                .snapshots
                .push(fixture_snapshot(Path::new(&format!("snap_{i}.sabundle"))));
            if sidecar.snapshots.len() > MAX_BAKE_SNAPSHOTS {
                sidecar.snapshots.remove(0);
            }
        }
        assert_eq!(sidecar.snapshots.len(), MAX_BAKE_SNAPSHOTS);
        assert_eq!(sidecar.snapshots[2].bundle_path, PathBuf::from("snap_4.sabundle"));

        // 消费排队请求：必须解析回 snap_2.sabundle（新下标 0），绝不会错载下标 2 的 snap_4.sabundle
        match sidecar.pending_renderer_switch.take().unwrap() {
            RendererBundleSwitch::SnapshotPath(p) => {
                assert_eq!(p, PathBuf::from("snap_2.sabundle"));
                assert_eq!(
                    sidecar.find_snapshot_index_by_path(&p),
                    Some(0),
                    "淘汰后 snap_2 应精确解析到新下标 0 而非旧下标 2"
                );
            }
            other => panic!("unexpected switch variant: {other:?}"),
        }

        // 若 snap_2 也进一步被淘汰出环，按路径查找返回 None 而路径本身依然明确无歧义
        sidecar
            .snapshots
            .push(fixture_snapshot(Path::new("snap_6.sabundle")));
        sidecar.snapshots.remove(0);
        assert_eq!(
            sidecar.find_snapshot_index_by_path(Path::new("snap_2.sabundle")),
            None
        );
    }

    /// [M4 + M5] 直接选择 `.sabundle` 时绝不把 Baker `out_dir` 设入 `.sabundle` 内部；
    /// 且 `scan_baker_artifacts_dir` 忽略非 `.sabundle` 子目录与目录符号链接。
    #[test]
    fn m4_m5_direct_sabundle_decouples_out_dir_and_scanner_ignores_non_sabundle_and_symlinks() {
        let root = sidecar_test_dir("m4_m5_artifacts");

        let valid = root.join("hall.sabundle");
        std::fs::create_dir_all(&valid).unwrap();
        std::fs::write(valid.join("manifest.json"), r#"{"room_name":"Hall"}"#).unwrap();
        std::fs::write(valid.join("patches.bin"), b"BIN").unwrap();

        // 非 `.sabundle` 扩展名的子目录即便同时含 manifest.json 与 patches.bin 也必须被 M4 忽略
        let non_ext = root.join("plain_folder_not_bundle");
        std::fs::create_dir_all(&non_ext).unwrap();
        std::fs::write(non_ext.join("manifest.json"), r#"{"room_name":"Imposter"}"#).unwrap();
        std::fs::write(non_ext.join("patches.bin"), b"BIN").unwrap();

        // 尽力创建一个目录符号链接（若当前 Windows 权限允许）：扫描器绝不跟随或重复计入
        let symlink_path = root.join("linked_hall.sabundle");
        #[cfg(unix)]
        let _ = std::os::unix::fs::symlink(&valid, &symlink_path);
        #[cfg(windows)]
        let _ = std::os::windows::fs::symlink_dir(&valid, &symlink_path);

        // M4 验证：仅返回唯一真实的 `hall.sabundle`
        let scanned = scan_baker_artifacts_dir(&root).expect("扫描父目录应成功");
        assert_eq!(
            scanned.len(),
            1,
            "必须忽略非 .sabundle 子目录与符号链接，只发现 1 个真实产物: {scanned:?}"
        );
        assert_eq!(scanned[0].name, "hall.sabundle");

        // M5 验证 1：直接选择 `hall.sabundle` 作为 artifacts_dir 时，out_dir 自动回退到其父目录
        let mut sidecar = BakerSidecar::default();
        sidecar.set_artifacts_dir(valid.to_string_lossy());
        assert_eq!(PathBuf::from(&sidecar.artifacts_dir), valid);
        assert_eq!(
            PathBuf::from(&sidecar.out_dir),
            root,
            "直接选择 .sabundle 时 Baker out_dir 必须指向父目录而非 .sabundle 内部"
        );
        assert_eq!(sidecar.disk_bundles.len(), 1);
        let out_path = sidecar.out_bundle_path();
        assert_eq!(
            out_path.parent(),
            Some(root.as_path()),
            "新烘焙输出路径绝不能嵌套进已有 .sabundle: {}",
            out_path.display()
        );

        // M5 验证 2：即便强行把 out_dir 写成一个 `.sabundle`，out_bundle_path() 仍防御性写到其父目录
        sidecar.out_dir = valid.to_string_lossy().into_owned();
        let defensive_out = sidecar.out_bundle_path();
        assert_eq!(
            defensive_out.parent(),
            Some(root.as_path()),
            "out_bundle_path 防御校验必须阻止把新产物写进 .sabundle 内部: {}",
            defensive_out.display()
        );

        let _ = std::fs::remove_dir_all(&root);
    }
}
