//! Phase 3 —— rart-ar 无头闭环入口（`--closed-loop <DIR>`）。
//!
//! 目标：无需 GUI / CUA 即可复现「真实资产导入 → L1 批量面材质画师 → 导出 OBJ / 面材质 / 构件 →
//! `rart-baker` 侧车烘焙 → 热重载预处理」全链路，并把每一步可核对的数字写入
//! `<DIR>/closed_loop_report.json`。
//!
//! 全部复用真实运行路径（不是旁路实现）：
//! - 导出：`import::write_obj_file`（与 UI「导出房间 OBJ」相同的规范面顺序）、
//!   `acoustic_elements::write_face_materials_json`、`AcousticElementState::export_json`；
//! - 画师：`FacePainterState::select_group` + `brush_material = FaceMaterial::from_preset(preset)` +
//!   `assign_to_selection()`（与 UI L1 批量赋值完全相同的槽位/覆写语义）；
//! - 烘焙：`BakerSidecar::default()` → `BakerRequest` → `start()` / `poll()`（后台线程 + JSONL 进度）；
//! - 热重载：`sidecar.take_pending_hot_bundle()`（与
//!   `baker_sidecar_system` 相同的预处理校验）。
//!
//! # 顺序约定
//! 启动流程先应用 `--project` 的逐面材质覆写与声学构件；`--paint-map` 在**其后**应用，因此显式
//! 映射覆盖工程覆写（同一三角形以 map 为准）。报告同时给出 `prior_overrides`（map 之前）与
//! `overrides`（最终，含工程覆写 + map）。
//!
//! # 退出码
//! - `0`：成功（`--export-only` 导出完成；或烘焙快照产出、侧车无错误、热重载预处理成功）；
//! - `1`：导出 / 烘焙 / 热重载失败或超时；
//! - `2`：前置条件不满足（缺 `--import`、导入失败、画师网格为空、`--paint-map` 无效）。

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use crate::acoustic_elements::AcousticElementState;
use crate::baker_sidecar::{BakePreset, BakeSnapshot, BakerRequest, BakerSidecar};
use crate::face_select::{
    AcousticPreset, FaceMaterial, FaceMaterialOverride, FacePainterState,
};
use crate::import::{write_obj_file, ImportedModel};

/// 报告 schema 标识。
pub const REPORT_SCHEMA: &str = "rart-ar.closed_loop.v1";
/// 报告文件名（位于 `--closed-loop <DIR>` 下）。
pub const REPORT_FILE_NAME: &str = "closed_loop_report.json";
/// 导出的房间 OBJ 文件名。
pub const OBJ_FILE_NAME: &str = "room.obj";
/// 导出的面材质覆写 JSON 文件名。
pub const FACE_MATERIALS_FILE_NAME: &str = "face_materials.json";
/// 导出的声学构件 JSON 文件名（仅在存在构件时产出）。
pub const ELEMENTS_FILE_NAME: &str = "acoustic_elements.json";
/// 烘焙等待上限（30 分钟）。
pub const BAKE_TIMEOUT: Duration = Duration::from_secs(30 * 60);

// ───────────────────────────── --paint-map ─────────────────────────────

/// `--paint-map` 解析结果：精确 L1 分组名 → 预设，外加可选 `"*"` 默认预设。
#[derive(Debug, Clone, PartialEq)]
pub struct PaintPlan {
    pub assignments: BTreeMap<String, AcousticPreset>,
    pub default: Option<AcousticPreset>,
    /// 解析来源：`inline` 或 JSON 文件路径（仅用于报告/日志）。
    pub source: String,
}

impl PaintPlan {
    /// 分组命中的预设：精确分组名优先，其次 `"*"` 默认；都没有则 `None`（保持未赋值）。
    pub fn preset_for(&self, group_name: &str) -> Option<AcousticPreset> {
        self.assignments
            .get(group_name)
            .copied()
            .or(self.default)
    }
}

/// 全部合法 `AcousticPreset` id（错误提示 / 报告用）。
pub fn preset_ids() -> Vec<&'static str> {
    AcousticPreset::ALL.iter().map(|p| p.id()).collect()
}

/// 解析 `--paint-map <JSON>`：既接受内联 JSON 对象（以 `{` 开头），也接受 JSON 文件路径。
///
/// 对象键 = 精确 L1 分组名（`painter.groups[i].name`），或 `"*"` 表示默认预设；值 = 预设名，
/// 经既有 `AcousticPreset::from_name` 解析（如 `"Drywall"` / `"Wood Slats"` / `"Glass"`…）。
pub fn parse_paint_map(raw: &str) -> Result<PaintPlan, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("--paint-map 为空：需要 JSON 对象（或 JSON 文件路径）".into());
    }
    let (text, source) = if trimmed.starts_with('{') {
        (trimmed.to_string(), "inline".to_string())
    } else {
        let path = Path::new(trimmed);
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("读取 --paint-map 文件 {} 失败: {e}", path.display()))?;
        (text, path.to_string_lossy().into_owned())
    };
    let value: Value =
        serde_json::from_str(&text).map_err(|e| format!("解析 --paint-map JSON 失败: {e}"))?;
    let obj = value.as_object().ok_or_else(|| {
        "--paint-map 必须是 JSON 对象：{\"<L1 分组名>\": \"<AcousticPreset id>\", \"*\": \"<默认预设>\"}"
            .to_string()
    })?;
    let mut assignments: BTreeMap<String, AcousticPreset> = BTreeMap::new();
    let mut default: Option<AcousticPreset> = None;
    for (group, preset_value) in obj {
        let preset_str = preset_value.as_str().ok_or_else(|| {
            format!("--paint-map 分组 `{group}` 的预设必须是字符串（收到 {preset_value}）")
        })?;
        let preset = AcousticPreset::from_name(preset_str).ok_or_else(|| {
            format!(
                "--paint-map 分组 `{group}` 的预设 `{preset_str}` 不是已知 AcousticPreset（可选：{}）",
                preset_ids().join(" | ")
            )
        })?;
        if group == "*" {
            default = Some(preset);
        } else {
            assignments.insert(group.clone(), preset);
        }
    }
    Ok(PaintPlan {
        assignments,
        default,
        source,
    })
}

/// `--paint-map` 实际赋值结果（由 [`apply_paint_plan`] 返回，用于报告与日志）。
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PaintOutcome {
    /// 经 `assign_to_selection()` 赋值的面数（= 命中分组的三角形总数）。
    pub painted_faces: usize,
    /// 命中的分组数。
    pub painted_groups: usize,
    /// 未命中且无 `"*"` 默认的分组名（保持未赋值 / 工程覆写原值）。
    pub unmapped_groups: Vec<String>,
    /// map 中未匹配到任何 L1 分组的键（拼写错误提示；`"*"` 不计入）。
    pub unused_map_keys: Vec<String>,
    /// 本次 map 赋值的逐预设面数（preset id → faces）。
    pub by_preset: BTreeMap<String, usize>,
    /// 本次 map 赋值覆盖的分组面积合计（m²）。
    pub painted_area_m2: f64,
    /// 画师网格总面数 / 总分组合计面积（m²）。
    pub total_faces: usize,
    pub total_area_m2: f64,
}

/// 按计划走真实 L1 批量赋值路径：对每个分组 `select_group(idx)` → 设置 `brush_material` →
/// `assign_to_selection()`。未映射且无 `"*"` 的分组保持未赋值（记入 `unmapped_groups`）。
pub fn apply_paint_plan(painter: &mut FacePainterState, plan: &PaintPlan) -> PaintOutcome {
    let mut out = PaintOutcome {
        total_faces: painter.triangles.len(),
        total_area_m2: painter.groups.iter().map(|g| g.area_m2).sum(),
        ..Default::default()
    };
    let mut matched_keys: BTreeSet<String> = BTreeSet::new();
    for idx in 0..painter.groups.len() {
        let group_name = painter.groups[idx].name.clone();
        let Some(preset) = plan.preset_for(&group_name) else {
            out.unmapped_groups.push(group_name);
            continue;
        };
        if plan.assignments.contains_key(&group_name) {
            matched_keys.insert(group_name);
        }
        painter.active_preset = preset;
        painter.brush_material = FaceMaterial::from_preset(preset);
        let selected = painter.select_group(idx);
        let assigned = painter.assign_to_selection();
        debug_assert_eq!(selected, assigned, "L1 分组选区面数应等于赋值面数");
        out.painted_faces += assigned;
        out.painted_groups += 1;
        out.painted_area_m2 += painter.groups[idx].area_m2;
        *out.by_preset
            .entry(preset.id().to_string())
            .or_insert(0) += assigned;
    }
    out.unused_map_keys = plan
        .assignments
        .keys()
        .filter(|k| !matched_keys.contains(*k))
        .cloned()
        .collect();
    // 与 UI 行为一致：赋值完成后不保留选区。
    painter.selection.clear();
    out
}

// ───────────────────────────── 导出 ─────────────────────────────

/// 闭环导出的文件清单与大小（字节）。
#[derive(Debug, Clone)]
pub struct ExportedInputs {
    pub mesh_obj: PathBuf,
    pub face_materials: PathBuf,
    pub elements: Option<PathBuf>,
    pub mesh_obj_bytes: u64,
    pub face_materials_bytes: u64,
    pub elements_bytes: Option<u64>,
    /// 无构件但目录里残留旧 `acoustic_elements.json` 时被清除（避免误传给 baker）。
    pub removed_stale_elements: bool,
    /// `face_materials.json` 中的覆写组数 / 覆盖面数。
    pub override_count: usize,
    pub override_faces: usize,
}

/// 把画师网格与覆写、声学构件导出到 `dir`：
/// - `room.obj`：`write_obj_file(dir/room.obj, "rart_room", painter.vertices, painter.triangles, groups)`；
/// - `face_materials.json`：`write_face_materials_json(&painter.overrides(), dir/face_materials.json)`；
/// - `acoustic_elements.json`：仅当 `elements.elements` 非空时 `export_json`；否则不产出（并清理残留旧文件），
///   使烘焙请求不带 `--extra-elements`。
pub fn export_inputs(
    dir: &Path,
    painter: &FacePainterState,
    elements: &AcousticElementState,
) -> Result<ExportedInputs, String> {
    std::fs::create_dir_all(dir)
        .map_err(|e| format!("创建闭环目录 {} 失败: {e}", dir.display()))?;
    let mesh_obj = dir.join(OBJ_FILE_NAME);
    let face_materials = dir.join(FACE_MATERIALS_FILE_NAME);
    let elements_path = dir.join(ELEMENTS_FILE_NAME);

    let groups: Vec<(String, Vec<u32>)> = painter
        .groups
        .iter()
        .map(|g| (g.name.clone(), g.triangles.clone()))
        .collect();
    write_obj_file(
        &mesh_obj,
        "rart_room",
        &painter.vertices,
        &painter.triangles,
        &groups,
    )?;

    let overrides = painter.overrides();
    crate::import::write_bound_face_materials(painter, &face_materials)?;

    // M3-ar：`acoustic_elements.json` 与 `face_materials.json` 一样绑定同一份 OBJ 的指纹，
    // 让 baker / 审计能校验构件配的是哪一个网格（而不是磁盘上的旧 OBJ）。
    let obj_fnv1a64 = crate::import::canonical_obj_hash(painter);
    let mut removed_stale_elements = false;
    let elements_out = if !elements.elements.is_empty() {
        elements.export_json_with_fingerprint(&elements_path, Some(&obj_fnv1a64))?;
        Some(elements_path.clone())
    } else {
        if elements_path.exists() {
            std::fs::remove_file(&elements_path)
                .map_err(|e| format!("清除残留 {} 失败: {e}", elements_path.display()))?;
            removed_stale_elements = true;
        }
        None
    };

    let size = |p: &Path| std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
    Ok(ExportedInputs {
        mesh_obj_bytes: size(&mesh_obj),
        face_materials_bytes: size(&face_materials),
        elements_bytes: elements_out.as_ref().map(|p| size(p)),
        mesh_obj,
        face_materials,
        elements: elements_out,
        removed_stale_elements,
        override_count: overrides.len(),
        override_faces: overrides.iter().map(|o| o.triangles.len()).sum(),
    })
}

// ───────────────────────────── 报告辅助 ─────────────────────────────

/// 把 argv 拼成可复制的命令行（含空白的参数用双引号包裹）。
pub fn format_command_line<I, S>(args: I) -> String
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    args.into_iter()
        .map(|a| {
            let s = a.as_ref();
            if s.is_empty() || s.chars().any(char::is_whitespace) {
                format!("\"{}\"", s.replace('"', "\\\""))
            } else {
                s.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// 6 段频带 → JSON 数组；非有限值（`NaN` = 不可测）写成 `null`。
fn bands_json(v: [f64; 6]) -> Value {
    Value::Array(
        v.iter()
            .map(|x| {
                if x.is_finite() {
                    json!(*x)
                } else {
                    Value::Null
                }
            })
            .collect(),
    )
}

/// 6 段频带的单行可读格式（`n/a` 表示不可测）。
fn fmt_bands(v: &[f64; 6]) -> String {
    format!(
        "[{}]",
        v.iter()
            .map(|x| {
                if x.is_finite() {
                    format!("{x:.3}")
                } else {
                    "n/a".to_string()
                }
            })
            .collect::<Vec<_>>()
            .join(", ")
    )
}

/// 覆写列表摘要：`{count, total_faces, by_preset: {preset: faces}}`。
fn overrides_summary(overrides: &[FaceMaterialOverride]) -> Value {
    let mut by_preset: BTreeMap<String, usize> = BTreeMap::new();
    let mut total_faces = 0usize;
    for (o, key) in overrides.iter().zip(crate::acoustic_elements::unique_material_keys(overrides)) {
        let n = o.triangles.len();
        total_faces += n;
        *by_preset.entry(key).or_insert(0) += n;
    }
    json!({
        "count": overrides.len(),
        "total_faces": total_faces,
        "by_preset": by_preset,
    })
}

/// 烘焙快照 → 报告条目（含 T20/T30/D50、泄漏探针、ART 伪影计数与产物路径）。
fn snapshot_json(s: &BakeSnapshot) -> Value {
    json!({
        "label": s.label,
        "preset": s.preset.cli(),
        "band_hz": bands_json(s.band_hz),
        "t20_s": bands_json(s.t20_s),
        "t30_s": bands_json(s.t30_s),
        "d50": bands_json(s.d50),
        "escaped_rays": s.escaped_rays,
        "geometry_evidence": s.geometry_evidence,
        "art_escaped_rays": s.art_escaped_rays,
        "t60_gate_ok": s.t60_gate_ok,
        "worst_t60_err_pct": s.worst_t60_err_pct,
        "elapsed_ms": s.elapsed_ms,
        "tri_count": s.tri_count,
        "num_patches": s.num_patches,
        "bundle_path": s.bundle_path.to_string_lossy(),
        "hot_reload_applied": s.hot_reload_applied,
    })
}

/// 侧车日志尾部（最多 20 行）。
fn log_tail(log: &[String]) -> Vec<String> {
    let skip = log.len().saturating_sub(20);
    log[skip..].to_vec()
}

/// 写出 `<dir>/closed_loop_report.json`（pretty JSON）。
fn write_report(dir: &Path, report: &Value) -> Result<PathBuf, String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("创建闭环目录 {} 失败: {e}", dir.display()))?;
    let path = dir.join(REPORT_FILE_NAME);
    let text = serde_json::to_string_pretty(report)
        .map_err(|e| format!("序列化闭环报告失败: {e}"))?;
    std::fs::write(&path, text).map_err(|e| format!("写出 {} 失败: {e}", path.display()))?;
    Ok(path)
}

/// 收尾：写入 `ok` / `exit_code`，落盘报告并返回退出码（报告写失败时至少返回非 0）。
fn finish(dir: &Path, mut report: Value, code: i32) -> i32 {
    report["ok"] = json!(code == 0);
    report["exit_code"] = json!(code);
    let stage = report["stage"].as_str().unwrap_or("").to_string();
    match write_report(dir, &report) {
        Ok(p) => {
            println!("[closed-loop] report: {}", p.display());
            println!(
                "[closed-loop] done: ok={} exit_code={} stage={}",
                code == 0,
                code,
                stage
            );
            code
        }
        Err(e) => {
            eprintln!("[closed-loop] ERROR 写出闭环报告失败: {e}");
            if code == 0 {
                1
            } else {
                code
            }
        }
    }
}

// ───────────────────────────── 无头闭环主流程 ─────────────────────────────

/// 无头闭环请求（由 `main()` 在启动资源就绪后构造）。
pub struct ClosedLoopRequest<'a> {
    /// 输出目录（`--closed-loop <DIR>`）。
    pub dir: &'a Path,
    /// 完整命令行（写入报告 `command_line`）。
    pub command_line: &'a str,
    /// 仅导出 + 报告（`--export-only`）。
    pub export_only: bool,
    /// 烘焙预设（`--bake-preset fast|full`）。
    pub bake_preset: BakePreset,
    /// `--paint-map` 原始参数（内联 JSON 或文件路径）。
    pub paint_map: Option<&'a str>,
    /// 命令行是否给出 `--import`。
    pub import_requested: bool,
    /// 已成功导入的模型（`RoomImportState.imported`）。
    pub imported: Option<&'a ImportedModel>,
}

/// 执行无头闭环：校验 → 画师批量赋值 → 导出 →（可选）烘焙 → 热重载预处理 → 写报告。
/// 返回进程退出码（见模块文档）。
pub fn run_closed_loop(
    req: &ClosedLoopRequest<'_>,
    painter: &mut FacePainterState,
    elements: &AcousticElementState,
) -> i32 {
    let dir = req.dir;
    let t_start = Instant::now();
    println!("[closed-loop] dir: {}", dir.display());
    println!("[closed-loop] command: {}", req.command_line);
    if let Err(e) = std::fs::create_dir_all(dir) {
        eprintln!("[closed-loop] ERROR 创建目录 {} 失败: {e}", dir.display());
        return 2;
    }

    // ── 1. 前置条件：必须有成功导入的模型 + 非空画师网格 ──
    let precheck: Result<(), String> = if !req.import_requested {
        Err("缺少 --import <model.obj|glb|gltf>：无头闭环必须从导入模型开始".into())
    } else if req.imported.is_none() {
        Err("--import 指定的模型未成功导入（见上方 [rart-ar] 错误日志），无头闭环中止".into())
    } else if painter.triangles.is_empty() || painter.vertices.is_empty() {
        Err("画师网格为空（painter.triangles 为空），无可导出内容".into())
    } else {
        Ok(())
    };
    if let Err(msg) = precheck {
        eprintln!("[closed-loop] ERROR {msg}");
        let report = json!({
            "schema": REPORT_SCHEMA,
            "ok": false,
            "exit_code": 2,
            "stage": "precondition_failed",
            "error": msg,
            "command_line": req.command_line,
            "closed_loop_dir": dir.to_string_lossy(),
            "import_requested": req.import_requested,
            "import_loaded": req.imported.is_some(),
            "triangles": painter.triangles.len(),
            "vertices": painter.vertices.len(),
            "groups": painter.groups.len(),
        });
        match write_report(dir, &report) {
            Ok(p) => println!("[closed-loop] report: {}", p.display()),
            Err(e) => eprintln!("[closed-loop] ERROR 写出闭环报告失败: {e}"),
        }
        return 2;
    }
    let model = req.imported.expect("precheck 已保证 imported Some");
    let import_summary = json!({
        "path": model.path.to_string_lossy(),
        "name": model.name,
        "format": model.format.label(),
        "triangles": model.triangles.len(),
        "vertices": model.positions.len(),
        "groups": model.groups.len(),
        "materials": model.materials.len(),
        "textures": model.textures.len(),
        "embedded_textures": model.embedded_textures.len(),
        "preflight": {
            "bbox_min": model.preflight.bbox_min,
            "bbox_max": model.preflight.bbox_max,
            "extents_m": model.preflight.extents_m,
            "surface_area_m2": model.preflight.surface_area_m2,
            "signed_volume_m3": model.preflight.signed_volume_m3,
            "is_watertight": model.preflight.is_watertight,
            "open_boundary_edges": model.preflight.open_boundary_edges.len(),
            "non_manifold_edges": model.preflight.non_manifold_edges.len(),
            "degenerate_triangles": model.preflight.degenerate_triangles.len(),
        },
    });
    println!(
        "[closed-loop] import: {} · {} · {} tris / {} verts · {} groups · {} materials · {} embedded textures",
        model.name,
        model.format.label(),
        painter.triangles.len(),
        painter.vertices.len(),
        painter.groups.len(),
        model.materials.len(),
        model.embedded_textures.len()
    );

    // ── 2. 画师：先记录工程覆写（启动流程已应用），再应用 --paint-map（显式映射覆盖工程覆写）──
    let prior_overrides = painter.overrides();
    let prior_summary = overrides_summary(&prior_overrides);
    let mut paint_report = json!({"applied": false});
    let mut painted_faces = 0usize;
    let mut painted_coverage = 0.0f64;
    let mut painted_area_m2 = 0.0f64;
    if let Some(raw) = req.paint_map {
        match parse_paint_map(raw) {
            Ok(plan) => {
                let outcome = apply_paint_plan(painter, &plan);
                painted_faces = outcome.painted_faces;
                painted_coverage = if outcome.total_faces > 0 {
                    outcome.painted_faces as f64 / outcome.total_faces as f64
                } else {
                    0.0
                };
                painted_area_m2 = outcome.painted_area_m2;
                println!(
                    "[closed-loop] paint-map ({}): mapped {}/{} groups · painted {}/{} faces ({:.1}%) · {:.2} m² · default={} · unmapped={} · unused keys={:?}",
                    plan.source,
                    outcome.painted_groups,
                    painter.groups.len(),
                    outcome.painted_faces,
                    outcome.total_faces,
                    painted_coverage * 100.0,
                    outcome.painted_area_m2,
                    plan.default.map(|p| p.id()).unwrap_or("none"),
                    outcome.unmapped_groups.len(),
                    outcome.unused_map_keys
                );
                if !outcome.unmapped_groups.is_empty() {
                    let preview: Vec<&str> = outcome
                        .unmapped_groups
                        .iter()
                        .take(12)
                        .map(|s| s.as_str())
                        .collect();
                    println!(
                        "[closed-loop] paint-map: unmapped groups ({}) stay unassigned: {}{}",
                        outcome.unmapped_groups.len(),
                        preview.join(", "),
                        if outcome.unmapped_groups.len() > 12 { " …" } else { "" }
                    );
                }
                paint_report = json!({
                    "applied": true,
                    "source": plan.source,
                    "map": plan.assignments.iter().map(|(k, v)| (k.clone(), json!(v.id()))).collect::<serde_json::Map<String, Value>>(),
                    "default_preset": plan.default.map(|p| p.id()),
                    "mapped_groups": outcome.painted_groups,
                    "painted_faces": outcome.painted_faces,
                    "painted_area_m2": outcome.painted_area_m2,
                    "by_preset": outcome.by_preset,
                    "unmapped_groups": outcome.unmapped_groups,
                    "unused_map_keys": outcome.unused_map_keys,
                });
            }
            Err(e) => {
                eprintln!("[closed-loop] ERROR {e}");
                let report = json!({
                    "schema": REPORT_SCHEMA,
                    "ok": false,
                    "exit_code": 2,
                    "stage": "paint_map_invalid",
                    "error": e,
                    "command_line": req.command_line,
                    "closed_loop_dir": dir.to_string_lossy(),
                    "import": import_summary,
                });
                return finish(dir, report, 2);
            }
        }
    }

    // ── 3. 导出 room.obj / face_materials.json /（有构件时）acoustic_elements.json ──
    // Reserve the first export at the legacy path. Never overwrite an earlier job.
    let reserve = || -> std::io::Result<std::path::PathBuf> {
        std::fs::create_dir_all(dir)?;
        if ![OBJ_FILE_NAME, FACE_MATERIALS_FILE_NAME, ELEMENTS_FILE_NAME]
            .iter().any(|name| dir.join(name).exists())
        {
            match std::fs::File::create_new(dir.join(".inputs-reserved")) {
                Ok(_) => return Ok(dir.to_path_buf()),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => (),
                Err(e) => return Err(e),
            }
        }
        for i in 1u64.. {
            let path = dir.join(format!("inputs-{i}"));
            match std::fs::create_dir(&path) {
                Ok(()) => return Ok(path),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        }
        unreachable!()
    };
    let exported = match reserve().map_err(|e| e.to_string())
        .and_then(|path| export_inputs(&path, painter, elements)) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("[closed-loop] ERROR 导出失败: {e}");
            let report = json!({
                "schema": REPORT_SCHEMA,
                "ok": false,
                "exit_code": 1,
                "stage": "export_failed",
                "error": e,
                "command_line": req.command_line,
                "closed_loop_dir": dir.to_string_lossy(),
                "import": import_summary,
            });
            return finish(dir, report, 1);
        }
    };
    let final_overrides = painter.overrides();
    let overrides_report = overrides_summary(&final_overrides);
    let total_area_m2: f64 = painter.groups.iter().map(|g| g.area_m2).sum();
    println!(
        "[closed-loop] export: {} ({} B, {} tris / {} verts / {} groups) · {} ({} B, {} override groups / {} faces) · {}",
        exported.mesh_obj.display(),
        exported.mesh_obj_bytes,
        painter.triangles.len(),
        painter.vertices.len(),
        painter.groups.len(),
        exported.face_materials.display(),
        exported.face_materials_bytes,
        exported.override_count,
        exported.override_faces,
        match &exported.elements {
            Some(p) => format!(
                "{} ({} B, {} elements)",
                p.display(),
                exported.elements_bytes.unwrap_or(0),
                elements.elements.len()
            ),
            None => format!(
                "acoustic_elements.json omitted (0 elements{})",
                if exported.removed_stale_elements {
                    ", stale file removed"
                } else {
                    ""
                }
            ),
        }
    );

    let mut report = json!({
        "schema": REPORT_SCHEMA,
        "ok": false,
        "exit_code": Value::Null,
        "stage": "started",
        "command_line": req.command_line,
        "closed_loop_dir": dir.to_string_lossy(),
        "export_only": req.export_only,
        "import": import_summary,
        "mesh_obj": exported.mesh_obj.to_string_lossy(),
        "face_materials": exported.face_materials.to_string_lossy(),
        "elements_path": exported.elements.as_ref().map(|p| p.to_string_lossy().into_owned()),
        "files": {
            "room.obj": exported.mesh_obj_bytes,
            "face_materials.json": exported.face_materials_bytes,
            "acoustic_elements.json": exported.elements_bytes,
        },
        "triangles": painter.triangles.len(),
        "vertices": painter.vertices.len(),
        "groups": painter.groups.len(),
        "painted_faces": painted_faces,
        "painted_coverage": painted_coverage,
        "painted_area_m2": painted_area_m2,
        "total_area_m2": total_area_m2,
        "paint": paint_report,
        "prior_overrides": prior_summary,
        "overrides": overrides_report,
        "elements": elements.elements.len(),
        "preset": req.bake_preset.cli(),
        "baker_binary": Value::Null,
        "baker_request": Value::Null,
        "baker_out_bundle": Value::Null,
        "sidecar": Value::Null,
        "snapshots": [],
        "hot_reload_prepared": Value::Null,
        "bake": {
            "requested": !req.export_only,
            "timed_out": false,
            "elapsed_ms": 0,
            "stale_bundle_removed": false,
        },
        "elapsed_ms_total": 0,
    });

    // ── 3b. --export-only：只导出 + 写报告，不烘焙 ──
    if req.export_only {
        report["stage"] = json!("export_only");
        report["elapsed_ms_total"] = json!(t_start.elapsed().as_millis() as u64);
        return finish(dir, report, 0);
    }

    // ── 4. 烘焙：BakerSidecar 真实后台线程 + JSONL 进度轮询 ──
    let mut sidecar = BakerSidecar::default();
    let dir_str = dir.to_string_lossy().into_owned();
    let mesh_obj = exported.mesh_obj.clone();
    let face_materials = exported.face_materials.clone();
    let elements_path = exported.elements.clone().unwrap_or_default();
    sidecar.out_dir = dir_str;
    sidecar.mesh_obj_path = mesh_obj.to_string_lossy().into_owned();
    sidecar.extra_elements_path = elements_path.to_string_lossy().into_owned();
    sidecar.face_materials_path = face_materials.to_string_lossy().into_owned();
    sidecar.preset = req.bake_preset;
    let baker_binary = sidecar.binary.clone();
    let out_bundle = sidecar.out_bundle_path();

    report["baker_binary"] = json!(baker_binary
        .as_ref()
        .map(|p| p.to_string_lossy().into_owned()));
    report["baker_out_bundle"] = json!(out_bundle.to_string_lossy());
    report["bake"]["stale_bundle_removed"] = json!(false);
    // start() atomically reserves a fresh output. Never remove prior snapshots.
    let mut baker_req = BakerRequest::new(&mesh_obj, &out_bundle);
    baker_req.preset = req.bake_preset;
    baker_req.extra_elements = exported.elements.clone();
    baker_req.face_materials = Some(face_materials.clone());
    let request_args = baker_req.to_args();
    let request_line = baker_binary
        .as_ref()
        .map(|b| baker_req.command_line(b))
        .unwrap_or_else(|| baker_req.command_line(Path::new("rart-baker")));
    report["baker_request"] = json!({"args": request_args, "command_line": request_line});
    println!(
        "[closed-loop] baker: {} · preset={} · out_bundle={}",
        baker_binary
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|| "<not found>".into()),
        req.bake_preset.cli(),
        out_bundle.display()
    );
    println!("[closed-loop] baker cmd: {}", request_line);

    let t_bake = Instant::now();
    if let Err(e) = sidecar.start(baker_req) {
        eprintln!("[closed-loop] ERROR 启动烘焙失败: {e}");
        report["stage"] = json!("bake_start_failed");
        report["error"] = json!(e);
        report["bake"]["elapsed_ms"] = json!(t_bake.elapsed().as_millis() as u64);
        report["elapsed_ms_total"] = json!(t_start.elapsed().as_millis() as u64);
        report["sidecar"] = json!({
            "status": sidecar.status.clone(),
            "error": sidecar.error.clone(),
            "log_tail": log_tail(&sidecar.log),
            "log_lines": sidecar.log.len(),
        });
        return finish(dir, report, 1);
    }

    // 轮询：每 100 ms poll 一次；stage 或整数百分比变化时打印进度；30 分钟超时。
    let mut last_stage = String::new();
    let mut last_pct_key: i32 = -1;
    let mut timed_out = false;
    loop {
        std::thread::sleep(Duration::from_millis(100));
        sidecar.poll();
        let p = &sidecar.progress;
        let pct_key = p.pct.round() as i32;
        if p.stage != last_stage || pct_key != last_pct_key {
            println!(
                "[closed-loop] bake progress: {} {:.0}% · {} ms · {}",
                if p.stage.is_empty() {
                    "…"
                } else {
                    p.stage.as_str()
                },
                p.pct,
                p.elapsed_ms,
                p.detail
            );
            last_stage = p.stage.clone();
            last_pct_key = pct_key;
        }
        if !sidecar.is_running() {
            break;
        }
        if t_bake.elapsed() > BAKE_TIMEOUT {
            timed_out = true;
            eprintln!(
                "[closed-loop] ERROR 烘焙超时（>{:.0} s），请求取消",
                BAKE_TIMEOUT.as_secs_f64()
            );
            sidecar.cancel();
            let grace = Instant::now();
            while sidecar.is_running() && grace.elapsed() < Duration::from_secs(10) {
                std::thread::sleep(Duration::from_millis(100));
                sidecar.poll();
            }
            break;
        }
    }
    let bake_elapsed_ms = t_bake.elapsed().as_millis() as u64;
    report["bake"]["elapsed_ms"] = json!(bake_elapsed_ms);
    report["bake"]["timed_out"] = json!(timed_out);

    // 收集快照 + 侧车状态 / 日志尾部。
    let snapshots_json: Vec<Value> = sidecar.snapshots.iter().map(snapshot_json).collect();
    report["snapshots"] = json!(snapshots_json);
    report["sidecar"] = json!({
        "status": sidecar.status.clone(),
        "error": sidecar.error.clone(),
        "progress": {
            "stage": sidecar.progress.stage.clone(),
            "pct": sidecar.progress.pct,
            "elapsed_ms": sidecar.progress.elapsed_ms,
            "detail": sidecar.progress.detail.clone(),
        },
        "log_tail": log_tail(&sidecar.log),
        "log_lines": sidecar.log.len(),
        "pending_before_prepare_report": sidecar.pending_hot_bundle_count(),
        "hot_reload_count": sidecar.hot_reload_count,
    });
    if let Some(snap) = sidecar.snapshots.last() {
        println!(
            "[closed-loop] snapshot: label={} preset={} t20_s={} t30_s={} d50={} escaped_rays={} art_escaped_rays={} elapsed_ms={} tri_count={} num_patches={} bundle_path={}",
            snap.label,
            snap.preset.cli(),
            fmt_bands(&snap.t20_s),
            fmt_bands(&snap.t30_s),
            fmt_bands(&snap.d50),
            snap.escaped_rays,
            snap.art_escaped_rays,
            snap.elapsed_ms,
            snap.tri_count,
            snap.num_patches,
            snap.bundle_path.display()
        );
    }

    if timed_out || sidecar.error.is_some() || sidecar.snapshots.is_empty() {
        let err_msg = if timed_out {
            format!("烘焙超时（>{:.0} s）", BAKE_TIMEOUT.as_secs_f64())
        } else {
            sidecar
                .error
                .clone()
                .unwrap_or_else(|| "rart-baker 未产出任何烘焙快照".to_string())
        };
        eprintln!("[closed-loop] ERROR 烘焙失败: {err_msg}");
        report["stage"] = json!(if timed_out {
            "bake_timeout"
        } else {
            "bake_failed"
        });
        report["error"] = json!(err_msg);
        report["elapsed_ms_total"] = json!(t_start.elapsed().as_millis() as u64);
        return finish(dir, report, 1);
    }

    // ── 5. 热重载预处理（与 baker_sidecar_system 相同：工作线程预处理后取回）──
    let (hot_ok, hot_json, hot_exit) = match sidecar.take_pending_hot_bundle() {
        Some(prepared) => (
            prepared.room_cache_ok,
            json!({
                "ok": prepared.room_cache_ok,
                "tri_count": prepared.tri_count,
                "t60_s": bands_json(prepared.t60_s),
                "room_cache_ok": prepared.room_cache_ok,
            }),
            if prepared.room_cache_ok { 0 } else { 1 },
        ),
        None => {
            let e = "sidecar 未提供待热重载产物（pending_hot_bundle 为空）".to_string();
            eprintln!("[closed-loop] ERROR {e}");
            (false, json!({"ok": false, "error": e}), 1)
        }
    };
    report["hot_reload_prepared"] = hot_json;
    // The headless path never submits an audio session swap.
    report["sidecar"]["hot_reload_count"] = json!(0);
    if let Some(last) = report["snapshots"].as_array_mut().and_then(|v| v.last_mut()) {
        last["hot_reload_applied"] = json!(false);
        last["hot_reload_prepared"] = json!(hot_ok);
    }
    report["stage"] = json!(if hot_ok {
        "bake_complete"
    } else {
        "hot_reload_failed"
    });
    report["elapsed_ms_total"] = json!(t_start.elapsed().as_millis() as u64);
    finish(dir, report, hot_exit)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::face_select::FaceGroupStat;

    fn test_dir(tag: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("rart_ar_closed_loop_{}_{}", std::process::id(), tag));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// 合成画师状态：4 个三角形 / 2 个 L1 分组（Walls: 0,1；Floor: 2,3）。
    fn synthetic_painter() -> FacePainterState {
        let vertices = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let triangles = vec![[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]];
        let mats = vec![Some(0), Some(0), Some(1), Some(1)];
        let mut p = FacePainterState::default();
        p.load_mesh(vertices, triangles, &mats, None);
        p.set_groups(vec![
            FaceGroupStat {
                name: "Walls".into(),
                triangles: vec![0, 1],
                area_m2: 1.0,
            },
            FaceGroupStat {
                name: "Floor".into(),
                triangles: vec![2, 3],
                area_m2: 0.5,
            },
        ]);
        p
    }

    /// 与 `synthetic_painter` 同几何的合成 `ImportedModel`（用于驱动 `run_closed_loop` 的导出/烘焙路径）。
    fn synthetic_model() -> ImportedModel {
        use crate::import::{
            analyze_mesh_preflight, ImportGroup, ImportMaterial, ImportTransform, ModelFormat,
            SourceUpAxis, UnitScale,
        };
        let vertices = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let tris_usize = vec![[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]];
        let tris: Vec<[u32; 3]> = tris_usize
            .iter()
            .map(|t| [t[0] as u32, t[1] as u32, t[2] as u32])
            .collect();
        let groups = vec![
            ImportGroup {
                name: "Walls".into(),
                material: Some(0),
                triangles: vec![0, 1],
            },
            ImportGroup {
                name: "Floor".into(),
                material: Some(1),
                triangles: vec![2, 3],
            },
        ];
        ImportedModel {
            path: PathBuf::from("synthetic.obj"),
            format: ModelFormat::Obj,
            name: "synthetic".into(),
            positions: vertices.clone(),
            triangles: tris.clone(),
            groups,
            materials: vec![ImportMaterial::new("Wood"), ImportMaterial::new("Glass")],
            textures: Vec::new(),
            embedded_textures: Vec::new(),
            preflight: analyze_mesh_preflight(&vertices, &tris_usize),
            warnings: Vec::new(),
            transform: ImportTransform::new(UnitScale::Metre, SourceUpAxis::ZUp),
        }
    }

    #[test]
    fn parse_paint_map_accepts_inline_file_default_and_rejects_bad_input() {
        // 内联 JSON：精确分组 + "*" 默认。
        let plan = parse_paint_map(r#"{"Walls":"Concrete","Floor":"Wood Slats","*":"Carpet"}"#)
            .expect("内联 JSON 应解析成功");
        assert_eq!(plan.source, "inline");
        assert_eq!(plan.default, Some(AcousticPreset::Carpet));
        assert_eq!(plan.assignments.get("Walls"), Some(&AcousticPreset::Concrete));
        assert_eq!(plan.assignments.get("Floor"), Some(&AcousticPreset::WoodSlats));
        assert_eq!(plan.preset_for("Walls"), Some(AcousticPreset::Concrete));
        assert_eq!(plan.preset_for("Unknown"), Some(AcousticPreset::Carpet));

        // 无 "*"：未映射分组返回 None（保持未赋值）。
        let plan2 = parse_paint_map(r#"{"Floor":"Glass"}"#).unwrap();
        assert_eq!(plan2.default, None);
        assert_eq!(plan2.preset_for("Floor"), Some(AcousticPreset::Glass));
        assert_eq!(plan2.preset_for("Walls"), None);

        // 仅 "*"：全部走默认。
        let plan3 = parse_paint_map(r#"{"*":"Mineral Wool Absorber"}"#).unwrap();
        assert!(plan3.assignments.is_empty());
        assert_eq!(plan3.default, Some(AcousticPreset::MineralWool));

        // 文件路径形式。
        let dir = test_dir("paint_map_file");
        let map_path = dir.join("map.json");
        std::fs::write(&map_path, r#"{"Walls":"Diffuser","*":"Drywall"}"#).unwrap();
        let plan4 = parse_paint_map(map_path.to_string_lossy().as_ref()).expect("JSON 文件应解析成功");
        assert_eq!(plan4.source, map_path.to_string_lossy());
        assert_eq!(plan4.assignments.get("Walls"), Some(&AcousticPreset::Diffuser));
        assert_eq!(plan4.default, Some(AcousticPreset::Drywall));
        let _ = std::fs::remove_dir_all(&dir);

        // 错误路径。
        assert!(parse_paint_map("   ").is_err(), "空参数");
        assert!(parse_paint_map("[1,2,3]").is_err(), "非对象");
        assert!(parse_paint_map(r#"{"Walls":"Unobtainium"}"#).is_err(), "未知预设");
        let err = parse_paint_map(r#"{"Walls":"Unobtainium"}"#).unwrap_err();
        assert!(err.contains("Unobtainium") && err.contains("Drywall"), "{err}");
        assert!(parse_paint_map(r#"{"Walls":123}"#).is_err(), "非字符串预设");
        assert!(parse_paint_map("{not json").is_err(), "非法 JSON");
        assert!(parse_paint_map("definitely_missing_file.json").is_err(), "不存在的文件");
    }

    #[test]
    fn apply_paint_plan_uses_real_l1_batch_assign_path() {
        // 精确映射 + "*" 默认：4 面全部经 select_group → brush_material → assign_to_selection 赋值。
        let plan = parse_paint_map(r#"{"Walls":"Concrete","*":"Carpet"}"#).unwrap();
        let mut painter = synthetic_painter();
        let outcome = apply_paint_plan(&mut painter, &plan);
        assert_eq!(outcome.total_faces, 4);
        assert_eq!(outcome.painted_faces, 4);
        assert_eq!(outcome.painted_groups, 2);
        assert!(outcome.unmapped_groups.is_empty());
        assert!(outcome.unused_map_keys.is_empty());
        assert!((outcome.painted_area_m2 - 1.5).abs() < 1e-9);
        assert_eq!(outcome.by_preset.get("Concrete"), Some(&2));
        assert_eq!(outcome.by_preset.get("Carpet"), Some(&2));
        assert!(painter.selection.is_empty(), "赋值后不保留选区");
        let ov = painter.overrides();
        assert_eq!(ov.len(), 2);
        let concrete = ov.iter().find(|o| o.material.name == "Concrete").unwrap();
        assert_eq!(concrete.triangles, vec![0, 1]);
        let carpet = ov.iter().find(|o| o.material.name == "Carpet").unwrap();
        assert_eq!(carpet.triangles, vec![2, 3]);

        // 无 "*"：未映射分组保持未赋值，并记入 unmapped_groups；未匹配的 map 键记入 unused_map_keys。
        let plan2 = parse_paint_map(r#"{"Floor":"Glass","Nope":"Diffuser"}"#).unwrap();
        let mut painter2 = synthetic_painter();
        let outcome2 = apply_paint_plan(&mut painter2, &plan2);
        assert_eq!(outcome2.painted_faces, 2);
        assert_eq!(outcome2.painted_groups, 1);
        assert_eq!(outcome2.unmapped_groups, vec!["Walls".to_string()]);
        assert_eq!(outcome2.unused_map_keys, vec!["Nope".to_string()]);
        let ov2 = painter2.overrides();
        assert_eq!(ov2.len(), 1);
        assert_eq!(ov2[0].material.name, "Glass");
        assert_eq!(ov2[0].triangles, vec![2, 3]);
        assert!(painter2.slots[0].is_none() && painter2.slots[1].is_none(), "未映射的 Walls 面保持未赋值");
        assert!(painter2.slots[2].is_some() && painter2.slots[3].is_some());
        assert_eq!(outcome2.painted_area_m2, 0.5);
    }

    #[test]
    fn export_inputs_writes_canonical_obj_face_materials_and_optional_elements() {
        let dir = test_dir("export");
        let mut painter = synthetic_painter();
        let plan = parse_paint_map(r#"{"Walls":"Concrete","*":"Carpet"}"#).unwrap();
        let _ = apply_paint_plan(&mut painter, &plan);
        let mut elements = AcousticElementState::default();
        // 目录里预置残留的 acoustic_elements.json：无构件导出时必须清除，避免误传给 baker。
        std::fs::write(dir.join(ELEMENTS_FILE_NAME), "{\"stale\":true}").unwrap();
        let exported = export_inputs(&dir, &painter, &elements).unwrap();
        assert!(exported.mesh_obj.is_file());
        assert!(exported.face_materials.is_file());
        assert!(exported.elements.is_none());
        assert!(exported.removed_stale_elements);
        assert!(!dir.join(ELEMENTS_FILE_NAME).exists(), "无构件时不得残留 acoustic_elements.json");
        assert_eq!(exported.override_count, 2);
        assert_eq!(exported.override_faces, 4);

        // room.obj：4 个规范顺序面 + 2 个分组切换 + 2 个 usemtl。
        let obj = std::fs::read_to_string(&exported.mesh_obj).unwrap();
        let faces: Vec<&str> = obj.lines().filter(|l| l.starts_with("f ")).collect();
        assert_eq!(faces, vec!["f 1 2 3", "f 1 2 4", "f 1 3 4", "f 2 3 4"]);
        let groups: Vec<&str> = obj.lines().filter(|l| l.starts_with("g ")).collect();
        assert_eq!(groups, vec!["g Walls", "g Floor"]);
        assert_eq!(obj.lines().filter(|l| l.starts_with("usemtl ")).count(), 2);
        assert_eq!(obj.lines().filter(|l| l.starts_with("v ")).count(), 4);

        // face_materials.json：覆写组覆盖全部 4 个面（Walls→Concrete 2 面，Floor→Carpet 2 面）。
        let fm: Value =
            serde_json::from_str(&std::fs::read_to_string(&exported.face_materials).unwrap()).unwrap();
        let ovs = fm["overrides"].as_array().unwrap();
        assert_eq!(ovs.len(), 2);
        let covered: usize = ovs.iter().map(|o| o["triangles"].as_array().unwrap().len()).sum();
        assert_eq!(covered, 4, "face_materials.json 必须覆盖全部已画三角形");
        assert!(fm["materials"]["Concrete"]["alpha"].is_array());
        assert!(fm["materials"]["Carpet"]["scatter"].is_array());

        // 有构件时：导出 acoustic_elements.json，且报告路径/大小可用。
        elements.elements.push(crate::acoustic_elements::AcousticElement::absorber(
            crate::acoustic_elements::MountMode::WallFlush,
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ));
        let exported2 = export_inputs(&dir, &painter, &elements).unwrap();
        let el_path = exported2.elements.clone().expect("有构件时应导出 acoustic_elements.json");
        assert!(el_path.is_file());
        assert!(exported2.elements_bytes.unwrap_or(0) > 0);
        assert!(!exported2.removed_stale_elements);
        let el: Value = serde_json::from_str(&std::fs::read_to_string(&el_path).unwrap()).unwrap();
        assert_eq!(el["elements"].as_array().unwrap().len(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn closed_loop_precondition_failures_exit_2_and_write_report() {
        let dir = test_dir("precheck");
        let mut painter = synthetic_painter();
        let elements = AcousticElementState::default();
        let cmd = "rart-ar --closed-loop <dir>";

        // 1) 未给 --import → exit 2 + precondition_failed 报告。
        let req = ClosedLoopRequest {
            dir: &dir,
            command_line: cmd,
            export_only: true,
            bake_preset: BakePreset::Fast,
            paint_map: None,
            import_requested: false,
            imported: None,
        };
        let code = run_closed_loop(&req, &mut painter, &elements);
        assert_eq!(code, 2);
        let rep: Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join(REPORT_FILE_NAME)).unwrap()).unwrap();
        assert_eq!(rep["schema"], REPORT_SCHEMA);
        assert_eq!(rep["ok"], false);
        assert_eq!(rep["exit_code"], 2);
        assert_eq!(rep["stage"], "precondition_failed");
        assert_eq!(rep["import_requested"], false);
        assert!(!dir.join(OBJ_FILE_NAME).exists(), "前置条件失败不应导出 OBJ");

        // 2) 给了 --import 但导入失败（imported None）→ exit 2。
        let req2 = ClosedLoopRequest {
            dir: &dir,
            command_line: cmd,
            export_only: true,
            bake_preset: BakePreset::Fast,
            paint_map: None,
            import_requested: true,
            imported: None,
        };
        assert_eq!(run_closed_loop(&req2, &mut painter, &elements), 2);
        let rep2: Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join(REPORT_FILE_NAME)).unwrap()).unwrap();
        assert_eq!(rep2["stage"], "precondition_failed");
        assert_eq!(rep2["import_requested"], true);
        assert_eq!(rep2["import_loaded"], false);

        // 3) 无效 --paint-map → exit 2 + paint_map_invalid 报告。
        let req3 = ClosedLoopRequest {
            dir: &dir,
            command_line: cmd,
            export_only: true,
            bake_preset: BakePreset::Fast,
            paint_map: Some(r#"{"Walls":"NotAPreset"}"#),
            import_requested: false,
            imported: None,
        };
        assert_eq!(run_closed_loop(&req3, &mut painter, &elements), 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn format_command_line_quotes_whitespace_arguments() {
        let line = format_command_line([
            "rart-ar",
            "--import",
            r"E:\rooms\my room\model.glb",
            "--paint-map",
            r#"{"Walls":"Glass"}"#,
            "--export-only",
        ]);
        assert_eq!(
            line,
            r#"rart-ar --import "E:\rooms\my room\model.glb" --paint-map {"Walls":"Glass"} --export-only"#
        );
    }

    /// 端到端（无烘焙）：带构件的 export-only 闭环 → 导出 3 个文件 + 报告字段完整 + 退出码 0。
    #[test]
    fn run_closed_loop_export_only_writes_report_with_paint_and_elements() {
        use crate::acoustic_elements::{AcousticElement, MountMode};
        let dir = test_dir("export_only_run");
        let mut painter = synthetic_painter();
        let mut elements = AcousticElementState::default();
        elements.elements.push(AcousticElement::absorber(
            MountMode::WallFlush,
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ));
        let model = synthetic_model();
        let req = ClosedLoopRequest {
            dir: &dir,
            command_line: "rart-ar --closed-loop test --export-only",
            export_only: true,
            bake_preset: BakePreset::Fast,
            paint_map: Some(r#"{"Walls":"Concrete","*":"Carpet"}"#),
            import_requested: true,
            imported: Some(&model),
        };
        let code = run_closed_loop(&req, &mut painter, &elements);
        assert_eq!(code, 0);
        let rep: Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join(REPORT_FILE_NAME)).unwrap())
                .unwrap();
        assert_eq!(rep["schema"], REPORT_SCHEMA);
        assert_eq!(rep["ok"], true);
        assert_eq!(rep["exit_code"], 0);
        assert_eq!(rep["stage"], "export_only");
        assert_eq!(rep["export_only"], true);
        assert_eq!(rep["triangles"], 4);
        assert_eq!(rep["vertices"], 4);
        assert_eq!(rep["groups"], 2);
        assert_eq!(rep["painted_faces"], 4);
        assert!((rep["painted_coverage"].as_f64().unwrap() - 1.0).abs() < 1e-9);
        assert_eq!(rep["overrides"]["count"], 2);
        assert_eq!(rep["overrides"]["total_faces"], 4);
        assert_eq!(rep["overrides"]["by_preset"]["Concrete"], 2);
        assert_eq!(rep["overrides"]["by_preset"]["Carpet"], 2);
        assert_eq!(rep["paint"]["applied"], true);
        assert_eq!(rep["paint"]["default_preset"], "Carpet");
        assert_eq!(rep["paint"]["by_preset"]["Concrete"], 2);
        assert_eq!(rep["elements"], 1);
        assert_eq!(rep["preset"], "fast");
        assert_eq!(rep["import"]["name"], "synthetic");
        assert_eq!(rep["import"]["triangles"], 4);
        assert!(rep["mesh_obj"].as_str().unwrap().ends_with("room.obj"));
        assert!(rep["face_materials"].as_str().unwrap().ends_with("face_materials.json"));
        assert!(rep["elements_path"].as_str().unwrap().ends_with("acoustic_elements.json"));
        assert!(rep["files"]["room.obj"].as_u64().unwrap() > 0);
        assert!(rep["files"]["face_materials.json"].as_u64().unwrap() > 0);
        assert!(rep["files"]["acoustic_elements.json"].as_u64().unwrap() > 0);
        assert_eq!(rep["bake"]["requested"], false);
        assert_eq!(rep["snapshots"].as_array().unwrap().len(), 0);
        assert_eq!(rep["hot_reload_prepared"], Value::Null);
        assert!(dir.join(OBJ_FILE_NAME).is_file());
        assert!(dir.join(FACE_MATERIALS_FILE_NAME).is_file());
        assert!(dir.join(ELEMENTS_FILE_NAME).is_file());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// 回归（P0 OBJ 分组）：仅有 `usemtl`、没有 `g`/`o` 的 OBJ → 导入后 L1 分组 = 材质块，
    /// `--paint-map` 可按材质名精确命中并只画对应块；导出 room.obj 保留各材质块。
    #[test]
    fn paint_map_targets_usemtl_only_obj_material_groups() {
        use crate::import::{import_model, ImportTransform, SourceUpAxis, UnitScale};
        let dir = test_dir("usemtl_obj");
        let obj_path = dir.join("only_usemtl.obj");
        let verts = "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\n";
        std::fs::write(
            &obj_path,
            format!(
                "{verts}usemtl MattePaint\nf 1 2 3\nf 1 2 4\nusemtl Floor\nf 1 3 4\nusemtl Walls\nf 1 2 3\nf 1 3 4\nf 1 2 4\nusemtl WindowSeal\nf 1 3 4\nf 1 2 3\n"
            ),
        )
        .unwrap();
        let model = import_model(
            &obj_path,
            ImportTransform::new(UnitScale::Metre, SourceUpAxis::ZUp),
        )
        .unwrap();
        assert_eq!(model.triangles.len(), 8);
        assert_eq!(model.groups.len(), 4, "4 个 usemtl 块 → 4 个 L1 分组: {:?}", model.groups);
        let names: Vec<&str> = model.groups.iter().map(|g| g.name.as_str()).collect();
        assert_eq!(names, vec!["MattePaint", "Floor", "Walls", "WindowSeal"]);
        assert_eq!(
            model.groups.iter().map(|g| g.triangles.len()).collect::<Vec<_>>(),
            vec![2, 1, 3, 2]
        );
        assert_eq!(
            model.tri_material_ids(),
            vec![Some(0), Some(0), Some(1), Some(2), Some(2), Some(2), Some(3), Some(3)]
        );

        // 与 CLI 启动路径一致：load_mesh + set_groups(model.face_group_stats())。
        let mut painter = FacePainterState::default();
        painter.load_mesh(
            model.positions.clone(),
            model.triangles_usize(),
            &model.tri_material_ids(),
            Some(model.preflight.clone()),
        );
        painter.set_groups(model.face_group_stats());
        assert_eq!(painter.groups.iter().map(|g| g.name.as_str()).collect::<Vec<_>>(), names);

        let plan = parse_paint_map(r#"{"Floor":"Carpet","Walls":"Drywall"}"#).unwrap();
        let outcome = apply_paint_plan(&mut painter, &plan);
        assert_eq!(outcome.painted_faces, 4, "Floor(1) + Walls(3)");
        assert_eq!(outcome.painted_groups, 2);
        assert_eq!(
            outcome.unmapped_groups,
            vec!["MattePaint".to_string(), "WindowSeal".to_string()]
        );
        assert_eq!(outcome.by_preset.get("Carpet"), Some(&1));
        assert_eq!(outcome.by_preset.get("Drywall"), Some(&3));

        let out_dir = dir.join("out");
        let elements = AcousticElementState::default();
        let exported = export_inputs(&out_dir, &painter, &elements).unwrap();
        let obj = std::fs::read_to_string(&exported.mesh_obj).unwrap();
        let g_lines: Vec<&str> = obj.lines().filter(|l| l.starts_with("g ")).collect();
        assert_eq!(
            g_lines,
            vec!["g MattePaint", "g Floor", "g Walls", "g WindowSeal"],
            "导出的 room.obj 必须保留 4 个材质块名"
        );
        let usemtl: Vec<&str> = obj.lines().filter(|l| l.starts_with("usemtl ")).collect();
        assert_eq!(usemtl.len(), 4);
        assert!(
            usemtl[1].contains("Floor") && usemtl[2].contains("Walls"),
            "usemtl 令牌应可追溯到材质名: {usemtl:?}"
        );
        let fm: Value =
            serde_json::from_str(&std::fs::read_to_string(&exported.face_materials).unwrap())
                .unwrap();
        let covered: usize = fm["overrides"]
            .as_array()
            .unwrap()
            .iter()
            .map(|o| o["triangles"].as_array().unwrap().len())
            .sum();
        assert_eq!(covered, 4, "face_materials 只覆盖被 map 命中的 4 个面");
        assert_eq!(exported.override_faces, 4);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Previously the CLI tried to delete a locked snapshot. Reuse must now
    /// be impossible even when the original is writable.
    #[test]
    fn existing_snapshot_is_never_reused_or_removed() {
        let dir = test_dir("preserve_snapshot");
        let mut sidecar = BakerSidecar::default();
        sidecar.out_dir = dir.to_string_lossy().into_owned();
        sidecar.preset = BakePreset::Fast;
        let old = sidecar.out_bundle_path();
        std::fs::create_dir_all(&old).unwrap();
        std::fs::write(old.join("marker"), b"previous").unwrap();
        let new = sidecar.out_bundle_path();
        assert_ne!(old, new);
        assert_eq!(new.parent(), Some(dir.as_path()));
        assert_eq!(std::fs::read(old.join("marker")).unwrap(), b"previous");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
