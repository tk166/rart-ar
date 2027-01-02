//! `rart_project.json` v1 项目工程文件持久化（Phase 2B 基础 + Phase 3C 声学改造强类型字段）。
//!
//! # Phase 3C 向后兼容策略
//! Phase 2 的 `face_material_overrides` / `acoustic_elements` 是 `Vec<serde_json::Value>` 占位
//! （实际只会写出 `[]`）。Phase 3C 把它们升级为强类型 `Vec<FaceMaterialOverride>` /
//! `Vec<AcousticElement>`，但仍以**容错反序列化**读取：任何无法解析成强类型的历史占位项
//! 都会被跳过而不是让整个工程文件加载失败 —— 保证 Phase 2 工程文件 100% 可以直接打开，
//! 同时对新字段做完整往返（round-trip）保存。

use std::path::Path;

use rart_spatial::MAX_LIVE_SOURCES;
use serde::{Deserialize, Deserializer, Serialize};

use crate::audio::{AudioInputSource, HeadTrackerMode, LineArrayDspParams};
use crate::acoustic_elements::AcousticElement;
use crate::face_select::FaceMaterialOverride;
use crate::rigs::SpeakerRigNode;
use crate::room_pack::SeatSpec;
use crate::speakers::{GrilleStyle, SpeakerLayoutMode};

pub const PROJECT_SCHEMA_VERSION: u32 = 1;

/// 声学构件可实施尺寸上限（与 [`crate::acoustic_elements::AcousticElement::clamp_params`] 一致）。
const ELEMENT_MAX_WIDTH_M: f64 = 6.0;
const ELEMENT_MIN_WIDTH_M: f64 = 0.10;
const ELEMENT_MAX_HEIGHT_M: f64 = 4.0;
const ELEMENT_MIN_HEIGHT_M: f64 = 0.10;
const ELEMENT_MAX_THICKNESS_M: f64 = 0.60;
const ELEMENT_MIN_THICKNESS_ABSORBER_M: f64 = 0.02;
const ELEMENT_MIN_THICKNESS_BAFFLE_M: f64 = 0.05;
/// 浮点比较容差（夹紧边界上的值不算「会被改写」）。
const ELEMENT_RANGE_EPS: f64 = 1e-9;

/// `value` 是否落在 `lo..=hi` 之外（含容差）。落在范围外即意味着装载时 `clamp_params`
/// 会把它改成别的值 —— 装载前必须报错，不能静默改。
fn outside_implementable_range(value: f64, lo: f64, hi: f64) -> bool {
    !(lo - ELEMENT_RANGE_EPS..=hi + ELEMENT_RANGE_EPS).contains(&value)
}

/// 工程装载预检摘要（[`RartProject::preflight_against_room`] 的返回值）。
///
/// GUI 与启动流程可用它显示「将恢复多少组面材质 / 多少个构件」，不参与任何判定。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProjectPreflightSummary {
    /// 工程里的逐面材质覆写组数。
    pub face_override_groups: usize,
    /// 将被覆写的三角形数（各组之和）。
    pub face_overrides_painted: usize,
    /// 不同材质值（同名异值分别计数）的数量，上限 256。
    pub distinct_face_materials: usize,
    /// 工程里的声学构件数。
    pub acoustic_elements: usize,
    /// 其中启用（`enabled`）的构件数。
    pub enabled_acoustic_elements: usize,
}

/// 声学构件完整校验：几何 / 安装方式 / 材料必须是**可按原值装载**的。
///
/// [`crate::acoustic_elements::apply_elements`] 装载时会对每个构件调用 `clamp_params()`，
/// 因此这里必须拒绝任何会被它静默改写的字段（尺寸越界、挡板带空气层、类型与安装方式不匹配、
/// 非法材料、重复 id）——否则用户看到的是「工程加载成功」，实际构件已被悄悄改成别的形状。
fn validate_acoustic_elements(elements: &[AcousticElement]) -> Result<(), String> {
    let mut ids: Vec<&str> = Vec::with_capacity(elements.len());
    for (i, el) in elements.iter().enumerate() {
        if el.id.trim().is_empty() {
            return Err(format!("工程文件声学构件[{i}] 的 id 为空"));
        }
        if ids.contains(&el.id.as_str()) {
            return Err(format!("工程文件声学构件[{i}] ({}) 的 id 重复", el.id));
        }
        ids.push(el.id.as_str());
        if !el.center.iter().all(|v| v.is_finite())
            || !el.normal.iter().all(|v| v.is_finite())
            || !el.up_hint.iter().all(|v| v.is_finite())
            || !el.width_m.is_finite()
            || !el.height_m.is_finite()
            || !el.thickness_m.is_finite()
            || !el.air_gap_m.is_finite()
            || !el.yaw_deg.is_finite()
        {
            return Err(format!(
                "工程文件声学构件[{i}] ({}) 包含非有限数值（NaN/Inf）",
                el.id
            ));
        }
        let n_len =
            (el.normal[0] * el.normal[0] + el.normal[1] * el.normal[1] + el.normal[2] * el.normal[2])
                .sqrt();
        if n_len < 1e-6 {
            return Err(format!(
                "工程文件声学构件[{i}] ({}) 法向为零向量",
                el.id
            ));
        }
        // 尺寸必须在可实施范围内：装载时 `clamp_params` 会夹紧，越界即为静默改几何
        if outside_implementable_range(el.width_m, ELEMENT_MIN_WIDTH_M, ELEMENT_MAX_WIDTH_M) {
            return Err(format!(
                "工程文件声学构件[{i}] ({}) 宽度 {:.3} m 超出可实施范围 {:.2}..={:.2} m",
                el.id, el.width_m, ELEMENT_MIN_WIDTH_M, ELEMENT_MAX_WIDTH_M
            ));
        }
        if outside_implementable_range(el.height_m, ELEMENT_MIN_HEIGHT_M, ELEMENT_MAX_HEIGHT_M) {
            return Err(format!(
                "工程文件声学构件[{i}] ({}) 高度 {:.3} m 超出可实施范围 {:.2}..={:.2} m",
                el.id, el.height_m, ELEMENT_MIN_HEIGHT_M, ELEMENT_MAX_HEIGHT_M
            ));
        }
        let t_lo = match el.kind {
            crate::acoustic_elements::ElementKind::AbsorberBlock => {
                ELEMENT_MIN_THICKNESS_ABSORBER_M
            }
            crate::acoustic_elements::ElementKind::AcousticBaffle => {
                ELEMENT_MIN_THICKNESS_BAFFLE_M
            }
        };
        if outside_implementable_range(el.thickness_m, t_lo, ELEMENT_MAX_THICKNESS_M) {
            return Err(format!(
                "工程文件声学构件[{i}] ({}) 厚度 {:.3} m 超出可实施范围 {:.2}..={:.2} m",
                el.id, el.thickness_m, t_lo, ELEMENT_MAX_THICKNESS_M
            ));
        }
        if outside_implementable_range(el.air_gap_m, 0.0, crate::acoustic_elements::MAX_AIR_GAP_M) {
            return Err(format!(
                "工程文件声学构件[{i}] ({}) 空气层 {:.3} m 超出 0..={:.2} m",
                el.id,
                el.air_gap_m,
                crate::acoustic_elements::MAX_AIR_GAP_M
            ));
        }
        if el.kind == crate::acoustic_elements::ElementKind::AcousticBaffle
            && el.air_gap_m.abs() > ELEMENT_RANGE_EPS
        {
            return Err(format!(
                "工程文件声学构件[{i}] ({}) 是声学挡板，但空气层为 {:.3} m（挡板不贴墙，装载时会被强制改为 0）",
                el.id, el.air_gap_m
            ));
        }
        // 安装方式必须与类型匹配：`clamp_params` 会静默换成该类型的默认安装方式
        if !el.kind.allowed_mounts().contains(&el.mount) {
            return Err(format!(
                "工程文件声学构件[{i}] ({}) 的安装方式 {:?} 不适用于类型 {}（装载时会被改写为 {:?}）",
                el.id,
                el.mount,
                el.kind.id(),
                el.kind.allowed_mounts()[0]
            ));
        }
        for (tag, m) in [("前", &el.front), ("背", &el.back), ("侧", &el.side)] {
            if !m.is_valid() {
                return Err(format!(
                    "工程文件声学构件[{i}] ({}) 的{tag}面材料 `{}` 非法（名称不能为空，6 段 α/s 必须在 0..=1 且有限）",
                    el.id, m.name
                ));
            }
        }
    }
    Ok(())
}

fn default_schema_version() -> u32 {
    PROJECT_SCHEMA_VERSION
}

fn default_unit_scale() -> f64 {
    1.0
}

/// 容错读取：把 JSON 数组里每一项逐个尝试反序列化为 `T`，无法识别的历史占位项直接跳过。
///
/// Phase 2 写出的 `[]` → 得到空 `Vec`；Phase 3 写出的强类型数组 → 完整还原；
/// 混入未知结构（例如未来更高版本的新字段）→ 保留可识别部分，不抛错。
fn deserialize_vec_lenient<'de, D, T>(deserializer: D) -> Result<Vec<T>, D::Error>
where
    D: Deserializer<'de>,
    T: serde::de::DeserializeOwned,
{
    let raw = Vec::<serde_json::Value>::deserialize(deserializer)?;
    Ok(raw
        .into_iter()
        .filter_map(|v| serde_json::from_value::<T>(v).ok())
        .collect())
}

/// 统计某个 JSON 数组字段里**无法反序列化**（因此会被 [`deserialize_vec_lenient`] 跳过）的条目数。
///
/// 字段缺失 / 不是数组时返回 0（结构本身错乱由正常反序列化报错）。
fn count_skipped_entries<T: serde::de::DeserializeOwned>(
    raw: &serde_json::Value,
    key: &str,
) -> usize {
    let Some(arr) = raw.get(key).and_then(|v| v.as_array()) else {
        return 0;
    };
    arr.iter()
        .filter(|item| serde_json::from_value::<T>((*item).clone()).is_err())
        .count()
}

/// M2-project：把 `deserialize_vec_lenient` 静默跳过的条目数如实转成用户可见告警。
///
/// 容错加载本身是向后兼容所需（Phase 2 占位项 / 更高版本新字段），但"静默丢弃"
/// 会让用户以为工程完整加载——面材质覆写和声学构件都会直接影响声学结果。
fn collect_load_warnings(raw: &serde_json::Value) -> Vec<String> {
    let mut out = Vec::new();
    let skipped_overrides = count_skipped_entries::<FaceMaterialOverride>(
        raw,
        "face_material_overrides",
    );
    if skipped_overrides > 0 {
        out.push(format!(
            "工程文件有 {skipped_overrides} 条面材质覆写无法解析，已跳过（其余照常加载）/ \
             {skipped_overrides} face_material_overrides entr{} skipped as malformed",
            if skipped_overrides == 1 { "y was" } else { "ies were" }
        ));
    }
    let skipped_elements = count_skipped_entries::<AcousticElement>(raw, "acoustic_elements");
    if skipped_elements > 0 {
        out.push(format!(
            "工程文件有 {skipped_elements} 个声学构件无法解析，已跳过（其余照常加载）/ \
             {skipped_elements} acoustic_elements entr{} skipped as malformed",
            if skipped_elements == 1 { "y was" } else { "ies were" }
        ));
    }
    out
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ProjectRoomRef {
    #[serde(default)]
    pub room_pack_path: Option<String>,
    pub bundle_path: String,
    pub room_id: String,
    #[serde(default = "default_unit_scale")]
    pub unit_scale: f64,
    #[serde(default)]
    pub y_up_to_z_up: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ProjectAudioRouting {
    pub input_source: AudioInputSource,
    #[serde(default)]
    pub selected_input_device: Option<String>,
    #[serde(default)]
    pub requested_input_channels: Option<usize>,
    pub master_gain_db: f32,
    #[serde(default)]
    pub channel_routes: Vec<Option<u8>>,
}

impl ProjectAudioRouting {
    pub fn routes_array(&self) -> [Option<u8>; MAX_LIVE_SOURCES] {
        std::array::from_fn(|i| {
            self.channel_routes
                .get(i)
                .copied()
                .unwrap_or(Some(i as u8))
                .filter(|&c| (c as usize) < MAX_LIVE_SOURCES)
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ProjectTrackerConfig {
    pub mode: HeadTrackerMode,
    pub serial_port: String,
    pub opentrack_bind_addr: String,
}

/// RART AR 项目工程文件（`rart_project.json` v1）。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RartProject {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    pub room: ProjectRoomRef,
    pub layout_mode: SpeakerLayoutMode,
    pub active_speaker_key: String,
    pub grille_style: GrilleStyle,
    pub stereo_spacing_m: f32,
    pub toe_in_deg: f32,
    pub line_array_dsp: LineArrayDspParams,
    pub speaker_rigs: Vec<SpeakerRigNode>,
    pub custom_rigs_active: bool,
    #[serde(default)]
    pub seats: Vec<SeatSpec>,
    pub audio_routing: ProjectAudioRouting,
    pub tracker: ProjectTrackerConfig,
    /// Phase 3C：逐三角形 6 段声学材质覆写（L1–L5 面材质画师结果）。
    #[serde(default, deserialize_with = "deserialize_vec_lenient")]
    pub face_material_overrides: Vec<FaceMaterialOverride>,
    /// Phase 3C：参数化声学构件（吸声体 / 声学挡板）。
    #[serde(default, deserialize_with = "deserialize_vec_lenient")]
    pub acoustic_elements: Vec<AcousticElement>,
    /// M2-project：本次加载中被 `deserialize_vec_lenient` 跳过的畸形条目告警（不写入文件）。
    ///
    /// 仅由 [`RartProject::load_from_file`] 填充；HUD 必须把它显示出来，避免"静默丢弃"。
    #[serde(skip)]
    pub load_warnings: Vec<String>,
}

impl RartProject {
    pub fn save_to_file(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("创建工程目录 {} 失败: {e}", parent.display()))?;
            }
        }
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| format!("序列化 rart_project.json 失败: {e}"))?;
        std::fs::write(path, json)
            .map_err(|e| format!("写入工程文件 {} 失败: {e}", path.display()))
    }

    pub fn load_from_file(path: &Path) -> Result<Self, String> {
        let txt = std::fs::read_to_string(path)
            .map_err(|e| format!("读取工程文件 {} 失败: {e}", path.display()))?;
        // 先保留原始 JSON：`deserialize_vec_lenient` 会容错跳过畸形条目，
        // 只有对照原始数组才能统计出"到底丢了什么"（M2-project）。
        let raw: serde_json::Value = serde_json::from_str(&txt)
            .map_err(|e| format!("解析工程文件 {} 失败: {e}", path.display()))?;
        let mut proj: Self = serde_json::from_value(raw.clone())
            .map_err(|e| format!("解析工程文件 {} 失败: {e}", path.display()))?;
        proj.validate()?;
        proj.load_warnings = collect_load_warnings(&raw);
        Ok(proj)
    }

    /// 校验工程文件版本、扬声器数量上限与所有浮点字段的有限性。
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != PROJECT_SCHEMA_VERSION {
            return Err(format!(
                "不支持的工程文件版本 schema_version={}（当前支持 v{}）",
                self.schema_version, PROJECT_SCHEMA_VERSION
            ));
        }
        if self.speaker_rigs.len() > MAX_LIVE_SOURCES {
            return Err(format!(
                "工程文件扬声器数量 ({}) 超出实时引擎上限 ({MAX_LIVE_SOURCES})",
                self.speaker_rigs.len()
            ));
        }
        if self.custom_rigs_active && self.speaker_rigs.is_empty() {
            return Err(
                "工程文件无效：custom_rigs_active=true 时 speaker_rigs 不能为空".into(),
            );
        }
        if !self.room.unit_scale.is_finite() || self.room.unit_scale <= 0.0 {
            return Err("工程文件无效：room.unit_scale 必须为正有限数值".into());
        }
        if !self.stereo_spacing_m.is_finite()
            || !self.toe_in_deg.is_finite()
            || !self.audio_routing.master_gain_db.is_finite()
            || !self.line_array_dsp.crossover_hz.is_finite()
            || !self.line_array_dsp.sub_trim_db.is_finite()
            || !self.line_array_dsp.hf_air_db.is_finite()
            || !self.line_array_dsp.trim_height_m.is_finite()
        {
            return Err("工程文件包含非有限数值（NaN/Inf）".into());
        }
        for (i, seat) in self.seats.iter().enumerate() {
            if !seat.pos_rart.iter().all(|v| v.is_finite()) || !seat.facing_yaw_deg.is_finite() {
                return Err(format!("工程文件座位[{i}] ({}) 包含非有限坐标或朝向", seat.id));
            }
        }
        for (i, rig) in self.speaker_rigs.iter().enumerate() {
            if !rig.gain_db.is_finite() {
                return Err(format!("工程文件扬声器[{i}] ({}) 增益为非有限值", rig.id));
            }
            let mount_ok = match &rig.mount {
                crate::rigs::MountAssembly::FloorStand {
                    anchor_rart,
                    stand_height_m,
                    yaw_deg,
                    tilt_deg,
                    base_radius_m,
                } => {
                    anchor_rart.iter().all(|v| v.is_finite())
                        && stand_height_m.is_finite()
                        && yaw_deg.is_finite()
                        && tilt_deg.is_finite()
                        && base_radius_m.is_finite()
                }
                crate::rigs::MountAssembly::WallBracket {
                    anchor_rart,
                    wall_normal_rart,
                    arm_length_m,
                    pan_deg,
                    tilt_deg,
                } => {
                    anchor_rart.iter().all(|v| v.is_finite())
                        && wall_normal_rart.iter().all(|v| v.is_finite())
                        && arm_length_m.is_finite()
                        && pan_deg.is_finite()
                        && tilt_deg.is_finite()
                }
                crate::rigs::MountAssembly::CeilingRig {
                    ceiling_anchor_rart,
                    drop_length_m,
                    yaw_deg,
                    tilt_deg,
                    ..
                } => {
                    ceiling_anchor_rart.iter().all(|v| v.is_finite())
                        && drop_length_m.is_finite()
                        && yaw_deg.is_finite()
                        && tilt_deg.is_finite()
                }
                crate::rigs::MountAssembly::FreeMount {
                    acoustic_pos_rart,
                    yaw_deg,
                    pitch_deg,
                    roll_deg,
                } => {
                    acoustic_pos_rart.iter().all(|v| v.is_finite())
                        && yaw_deg.is_finite()
                        && pitch_deg.is_finite()
                        && roll_deg.is_finite()
                }
            };
            if !mount_ok {
                return Err(format!(
                    "工程文件扬声器[{i}] ({}) 支架参数包含非有限数值（NaN/Inf）",
                    rig.id
                ));
            }
        }
        // Phase 3C：声学构件（与 `apply_elements` 前的装载校验同一套实现，
        // 覆盖尺寸/安装方式/空气层/材料，避免装载时被 `clamp_params` 静默改写）
        validate_acoustic_elements(&self.acoustic_elements)?;
        // Phase 3C：逐面材质覆写（与装载/导出同一套实现）。
        // 此处还不知道房间三角形数，索引越界由 `preflight_against_room` 判定。
        crate::face_select::validate_face_overrides(&self.face_material_overrides, usize::MAX)?;
        Ok(())
    }

    /// **变更前整体校验**：本工程的逐面材质覆写 + 声学构件能否按原值装载到
    /// `triangle_count` 个三角形的当前网格上。
    ///
    /// 只读：不修改工程，也不修改调用方的画师 / 构件 / 音频状态。
    /// GUI 与启动流程必须在改动**任何**状态之前调用它（`ui.rs` 加载工程、
    /// `main.rs` 启动装载），失败时什么都不要应用；否则会出现
    /// 「音频与构件已改、面材质被丢弃却显示加载成功」的半应用状态。
    ///
    /// `triangle_count` 取当前编辑网格的面数（`FacePainterState::tri_count()`）；
    /// 无头闭环里就是 `--import` 成功后的导入模型面数，没有导入时是房间 bundle 的面数。
    pub fn preflight_against_room(
        &self,
        triangle_count: usize,
    ) -> Result<ProjectPreflightSummary, String> {
        let painted = crate::face_select::validate_face_overrides(
            &self.face_material_overrides,
            triangle_count,
        )?;
        validate_acoustic_elements(&self.acoustic_elements)?;
        let mut distinct: Vec<crate::face_select::FaceMaterial> = Vec::new();
        for o in &self.face_material_overrides {
            let m = o.material.clamped();
            if !distinct.contains(&m) {
                distinct.push(m);
            }
        }
        Ok(ProjectPreflightSummary {
            face_override_groups: self.face_material_overrides.len(),
            face_overrides_painted: painted,
            distinct_face_materials: distinct.len(),
            acoustic_elements: self.acoustic_elements.len(),
            enabled_acoustic_elements: self
                .acoustic_elements
                .iter()
                .filter(|e| e.enabled)
                .count(),
        })
    }

    /// [`Self::preflight_against_room`] 的便捷版：只关心能否装载。
    #[allow(dead_code)] // GUI（`ui.rs` 加载工程）与外部工具的先验入口；启动流程用带摘要的版本
    pub fn validate_against_room(&self, triangle_count: usize) -> Result<(), String> {
        self.preflight_against_room(triangle_count).map(|_| ())
    }
}

/// 测试用最小工程（`speaker_rigs` 为空），以 JSON 基线构造，
/// 避免在测试里手写全部必填字段；主流程测试（`main.rs`）也复用它。
#[cfg(test)]
pub(crate) fn test_project(
    face_material_overrides: Vec<FaceMaterialOverride>,
    acoustic_elements: Vec<AcousticElement>,
) -> RartProject {
    const BASE: &str = r#"{
        "schema_version": 1,
        "room": { "bundle_path": "rooms/test.sabundle", "room_id": "test_room" },
        "layout_mode": "StereoPair",
        "active_speaker_key": "omni",
        "grille_style": "Exposed",
        "stereo_spacing_m": 2.5,
        "toe_in_deg": 6.0,
        "line_array_dsp": {
            "sub_mode": "Cardioid",
            "crossover_hz": 80.0,
            "sub_trim_db": 2.0,
            "hf_air_db": 1.5,
            "trim_height_m": 3.25
        },
        "speaker_rigs": [],
        "custom_rigs_active": false,
        "audio_routing": { "input_source": "LocalTrack", "master_gain_db": -1.0 },
        "tracker": {
            "mode": "ExternalMouse",
            "serial_port": "auto",
            "opentrack_bind_addr": "127.0.0.1:4242"
        }
    }"#;
    let mut proj: RartProject =
        serde_json::from_str(BASE).expect("测试工程基线 JSON 必须能解析为 v1 工程");
    proj.face_material_overrides = face_material_overrides;
    proj.acoustic_elements = acoustic_elements;
    proj
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::acoustic_elements::{ElementKind, MountMode};
    use crate::face_select::{
        AcousticPreset, FaceMaterial, FaceMaterialOverride,
    };

    fn override_of(triangles: Vec<u32>, preset: AcousticPreset) -> FaceMaterialOverride {
        FaceMaterialOverride {
            triangles,
            material: FaceMaterial::from_preset(preset),
        }
    }

    fn wall_absorber(id: &str) -> AcousticElement {
        let mut el =
            AcousticElement::absorber(MountMode::WallFlush, [1.0, 2.0, 1.2], [0.0, -1.0, 0.0]);
        el.id = id.into();
        el.clamp_params();
        el
    }

    fn floor_baffle(id: &str) -> AcousticElement {
        let mut el =
            AcousticElement::baffle(MountMode::FloorStanding, [0.0, 0.0, 1.2], [0.0, 0.0, -1.0]);
        el.id = id.into();
        el.clamp_params();
        el
    }

    /// 应用内保存的工程（应用构造的合法值）必须能通过更严格的装载校验，
    /// 并且 `preflight_against_room` 的计数与工程内容一致。
    #[test]
    fn preflight_accepts_app_produced_project_and_counts_entries() {
        let proj = test_project(
            vec![
                override_of(vec![0, 1, 2], AcousticPreset::Carpet),
                override_of(vec![5], AcousticPreset::MineralWool),
            ],
            vec![wall_absorber("el_001"), floor_baffle("el_002")],
        );
        let summary = proj
            .preflight_against_room(16)
            .expect("合法工程必须通过装载前校验");
        assert_eq!(summary.face_override_groups, 2);
        assert_eq!(summary.face_overrides_painted, 4);
        assert_eq!(summary.distinct_face_materials, 2);
        assert_eq!(summary.acoustic_elements, 2);
        assert_eq!(summary.enabled_acoustic_elements, 2);
        proj.validate_against_room(16).expect("便捷版同结论");

        // Phase 2 工程（两个扩展字段为空）天然兼容：0 组覆写 / 0 构件也必须通过
        let phase2 = test_project(Vec::new(), Vec::new());
        let s2 = phase2.preflight_against_room(0).expect("Phase 2 工程必须通过");
        assert_eq!(s2.face_override_groups, 0);
        assert_eq!(s2.acoustic_elements, 0);
        assert_eq!(phase2.validate(), Ok(()), "空扩展字段仍满足文件级校验");
    }

    /// 面材质覆写：越界索引 / 重复赋值 / 系数越界必须报错（装载前就拦住）。
    #[test]
    fn preflight_rejects_stale_face_material_overrides() {
        // 网格只有 8 个面，索引 9 越界（保存后房间网格变小的典型情形）
        let stale = test_project(vec![override_of(vec![0, 9], AcousticPreset::Carpet)], Vec::new());
        let err = stale
            .preflight_against_room(8)
            .expect_err("越界面索引必须被拒绝");
        assert!(err.contains("超出当前网格范围"), "{err}");
        // 同一套数据在更大的网格上合法 —— 证明判定确实基于当前网格面数
        stale
            .preflight_against_room(10)
            .expect("网格足够大时同一覆写应合法");

        // 同一面出现在两条覆写里
        let dup = test_project(
            vec![
                override_of(vec![1, 2], AcousticPreset::Carpet),
                override_of(vec![2, 3], AcousticPreset::Glass),
            ],
            Vec::new(),
        );
        let err = dup.preflight_against_room(8).expect_err("重复赋值必须被拒绝");
        assert!(err.contains("重复"), "{err}");

        // 空三角形列表
        let empty = test_project(vec![override_of(Vec::new(), AcousticPreset::Carpet)], Vec::new());
        assert!(empty.preflight_against_room(8).is_err());

        // 系数越界（0..=1 之外）：文件级校验也不放过
        let mut bad = test_project(vec![override_of(vec![0], AcousticPreset::Carpet)], Vec::new());
        bad.face_material_overrides[0].material.alpha[0] = 1.5;
        assert!(bad.validate().is_err(), "越界系数必须被文件级校验拒绝");
        assert!(bad.preflight_against_room(8).is_err());

        // 名称为空
        let mut nameless =
            test_project(vec![override_of(vec![0], AcousticPreset::Carpet)], Vec::new());
        nameless.face_material_overrides[0].material.name = "  ".into();
        assert!(nameless.preflight_against_room(8).is_err());
    }

    /// 声学构件：所有会被 `clamp_params` 静默改写的字段都必须在装载前报错，
    /// 而不是「装载成功但形状/材料被改掉」。
    #[test]
    fn preflight_rejects_elements_that_would_be_silently_clamped() {
        // 尺寸越界
        let mut wide = wall_absorber("el_001");
        wide.width_m = 100.0;
        let err = test_project(Vec::new(), vec![wide])
            .preflight_against_room(8)
            .expect_err("宽度越界必须被拒绝");
        assert!(err.contains("宽度"), "{err}");

        let mut thin = wall_absorber("el_001");
        thin.thickness_m = 5.0;
        assert!(test_project(Vec::new(), vec![thin])
            .preflight_against_room(8)
            .is_err());
        let mut tiny = wall_absorber("el_001");
        tiny.thickness_m = 0.001; // 低于吸声体 0.02 m 下限
        assert!(test_project(Vec::new(), vec![tiny])
            .preflight_against_room(8)
            .is_err());

        // 挡板带空气层：装载时会被强制改为 0
        let mut baffle = floor_baffle("el_002");
        baffle.air_gap_m = 0.08;
        let err = test_project(Vec::new(), vec![baffle])
            .preflight_against_room(8)
            .expect_err("挡板空气层必须为 0");
        assert!(err.contains("空气层"), "{err}");

        // 安装方式与类型不匹配（吸声体用落地支架）
        let mut wrong_mount = wall_absorber("el_003");
        wrong_mount.kind = ElementKind::AbsorberBlock;
        wrong_mount.mount = MountMode::FloorStanding;
        let err = test_project(Vec::new(), vec![wrong_mount])
            .preflight_against_room(8)
            .expect_err("安装方式不匹配必须被拒绝");
        assert!(err.contains("安装方式"), "{err}");

        // 材料越界 / 名称为空
        let mut hot = wall_absorber("el_004");
        hot.front.alpha[2] = 2.0;
        assert!(test_project(Vec::new(), vec![hot])
            .preflight_against_room(8)
            .is_err());
        let mut nameless = wall_absorber("el_005");
        nameless.side.name = String::new();
        assert!(test_project(Vec::new(), vec![nameless])
            .preflight_against_room(8)
            .is_err());

        // 零法向 / 非有限数值 / 重复 id / 空 id
        let mut zero_normal = wall_absorber("el_006");
        zero_normal.normal = [0.0, 0.0, 0.0];
        assert!(test_project(Vec::new(), vec![zero_normal])
            .preflight_against_room(8)
            .is_err());
        let mut nan_gap = wall_absorber("el_007");
        nan_gap.air_gap_m = f64::NAN;
        assert!(test_project(Vec::new(), vec![nan_gap])
            .preflight_against_room(8)
            .is_err());
        assert!(test_project(
            Vec::new(),
            vec![wall_absorber("el_008"), wall_absorber("el_008")]
        )
        .preflight_against_room(8)
        .is_err());
        assert!(test_project(Vec::new(), vec![wall_absorber("")])
            .preflight_against_room(8)
            .is_err());
    }

    /// 校验只读：失败后工程本身与上一次成功结果都不被改动。
    #[test]
    fn preflight_is_read_only() {
        let mut proj = test_project(vec![override_of(vec![0, 1], AcousticPreset::Carpet)], Vec::new());
        proj.face_material_overrides[0].triangles.push(99);
        let snapshot = proj.clone();
        assert!(proj.preflight_against_room(8).is_err());
        assert_eq!(proj, snapshot, "校验失败不得改动工程");
        // 网格足够大时同一工程合法，校验成功同样不改动工程
        let snapshot2 = proj.clone();
        proj.preflight_against_room(100)
            .expect("索引 99 在 100 面网格上应合法");
        assert_eq!(proj, snapshot2, "校验成功不得改动工程");
    }

    /// M2-project：`deserialize_vec_lenient` 跳过的畸形条目必须**照样加载其余部分**
    /// （向后兼容），同时把丢弃情况写进 `load_warnings`，让 HUD 能显示出来。
    #[test]
    fn malformed_entries_load_leniently_but_are_reported_as_warnings() {
        let dir = std::env::temp_dir().join(format!(
            "rart_ar_project_warn_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let good = test_project(
            vec![override_of(vec![0, 1], AcousticPreset::Carpet)],
            vec![wall_absorber("el_keep")],
        );
        let mut raw = serde_json::to_value(&good).unwrap();
        // 1 条畸形面材质覆写 + 1 条畸形声学构件（都缺必需字段）
        raw["face_material_overrides"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({ "triangles": "not-an-array" }));
        raw["acoustic_elements"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({ "kind": "not_a_kind" }));
        let path = dir.join("rart_project.json");
        std::fs::write(&path, serde_json::to_string_pretty(&raw).unwrap()).unwrap();

        let loaded = RartProject::load_from_file(&path).expect("畸形条目必须容错跳过而不是报错");
        // 向后兼容：合法条目仍完整加载
        assert_eq!(loaded.face_material_overrides.len(), 1, "合法覆写必须保留");
        assert_eq!(loaded.face_material_overrides[0].triangles, vec![0, 1]);
        assert_eq!(loaded.acoustic_elements.len(), 1, "合法构件必须保留");
        assert_eq!(loaded.acoustic_elements[0].id, "el_keep");
        // M2-project：丢弃必须被显式记录（HUD 显示）
        assert_eq!(loaded.load_warnings.len(), 2, "{:?}", loaded.load_warnings);
        let joined = loaded.load_warnings.join(" | ");
        assert!(
            joined.contains("face_material_overrides") || joined.contains("面材质覆写"),
            "必须指出面材质覆写被跳过: {joined}"
        );
        assert!(
            joined.contains("acoustic_elements") || joined.contains("声学构件"),
            "必须指出声学构件被跳过: {joined}"
        );

        // 干净工程不得产生任何噪音告警
        let clean_path = dir.join("clean.json");
        good.save_to_file(&clean_path).unwrap();
        let clean = RartProject::load_from_file(&clean_path).unwrap();
        assert!(
            clean.load_warnings.is_empty(),
            "无畸形条目时不得产生告警: {:?}",
            clean.load_warnings
        );
        assert_eq!(clean.face_material_overrides.len(), 1);
        assert_eq!(clean.acoustic_elements.len(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
