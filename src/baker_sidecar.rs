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

use std::collections::VecDeque;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};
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
    /// 输出目录（`.sabundle` 与中间 OBJ 落盘处）。
    pub out_dir: String,
    /// 中间 OBJ 路径（房间网格导出）。
    pub mesh_obj_path: String,
    /// raves 材料表 CSV（可选 `--materials`）。
    pub materials_csv_path: String,
    /// 构件 / 面材质 JSON 路径。
    pub extra_elements_path: String,
    pub face_materials_path: String,
    /// 工作线程回传、等待主线程热重载的产物（**队列**：新完成的产物不得覆盖尚未取走的一份）。
    pending: VecDeque<PendingHotBundle>,
    staged: Option<(PathBuf, [f64; 6], usize)>,
    bake_serial: u64,
    pub hot_reload_count: u64,
    /// A/B 试听：当前正在试听的快照下标（用于「切换 A/B 音频」按钮）。
    pub active_audition: Option<usize>,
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
            mesh_obj_path: "rart_bake_out/room.obj".into(),
            materials_csv_path: String::new(),
            extra_elements_path: "rart_bake_out/acoustic_elements.json".into(),
            face_materials_path: "rart_bake_out/face_materials.json".into(),
            pending: VecDeque::new(),
            staged: None,
            bake_serial: 0,
            hot_reload_count: 0,
            active_audition: None,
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

    /// HUD 命令行预览用的稳定占位输出路径（`<out_dir>/bake_<preset>_<run>.sabundle`）。
    fn preview_out_bundle_path(&self) -> PathBuf {
        Path::new(self.out_dir.trim())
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

    /// 本次烘焙将写出的 `.sabundle` 路径（`start()` 与命令预览共用，避免两处不一致）。
    pub fn out_bundle_path(&self) -> PathBuf {
        let dir = Path::new(self.out_dir.trim());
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

    /// GUI 自动换包：只取质量门禁**未拦下**的产物；需显式试听的留在队列里等用户操作。
    fn take_auto_pending_hot_bundle(&mut self) -> Option<(PathBuf, HotReloadPrepared)> {
        let idx = self.pending.iter().position(|p| !p.requires_explicit_audition)?;
        self.pending.remove(idx).map(|p| (p.bundle_path, p.prepared))
    }

    /// 处理一条换包回执（06 / 失败清除 active）：**成功才**把快照标为已应用；
    /// 失败（已回滚或已显式静音降级）必须清除 active 声明，不得继续声称某个快照在试听。
    ///
    /// 返回需要写入 HUD 的 `(t60_s, tri_count)`；失败或缺少 staged 记录时不更新界面。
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

    /// A/B 对比（返回 `None` 表示快照不足）。
    pub fn comparison(&self) -> Option<AbComparison> {
        let a = self.compare_a.and_then(|i| self.snapshots.get(i))?;
        let b = self.compare_b.and_then(|i| self.snapshots.get(i))?;
        Some(compare_snapshots(a, b))
    }
}

/// 侧车主线程轮询系统：拉取进度 → 取走新产物 → 预处理 → 提交 `AudioBridge` 热重载。
pub fn baker_sidecar_system(
    mut sidecar: ResMut<BakerSidecar>,
    mut hud: ResMut<crate::ui::HudState>,
    mut audio: bevy::ecs::system::NonSendMut<crate::audio::AudioBridge>,
) {
    sidecar.poll();
    if let Some(result) = audio.take_reload_result() {
        let staged = sidecar.staged.take();
        if let Some((bands, triangles)) = sidecar.handle_reload_receipt(staged, result) {
            hud.t60_summary = bands;
            hud.room_triangles = triangles;
        }
    }
    if !audio.hot_reload_active() && sidecar.staged.is_none() {
        // 只自动应用质量门禁未拦下的产物；需显式试听的留在队列里等用户点「试听」。
        if let Some((path, prepared)) = sidecar.take_auto_pending_hot_bundle() {
            let staged = (path, prepared.t60_s, prepared.tri_count);
            match audio.stage_hot_reload(prepared) {
                Ok(()) => {
                    sidecar.staged = Some(staged);
                    sidecar.status = Some("等待音频会话切换".into());
                }
                Err(e) => {
                    // 拒绝换包：本次产物未进入音频路径，界面不得显示为已应用。
                    sidecar.active_audition = None;
                    sidecar.error = Some(format!("热重载被拒绝: {e}"));
                }
            }
        }
    }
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
}
