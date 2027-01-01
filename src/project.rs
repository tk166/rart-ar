//! `rart_project.json` v1 项目工程文件持久化（Phase 2B，向后兼容 Phase 3 声学改造扩展字段）。

use std::path::Path;

use rart_spatial::MAX_LIVE_SOURCES;
use serde::{Deserialize, Serialize};

use crate::audio::{AudioInputSource, HeadTrackerMode, LineArrayDspParams};
use crate::rigs::SpeakerRigNode;
use crate::room_pack::SeatSpec;
use crate::speakers::{GrilleStyle, SpeakerLayoutMode};

pub const PROJECT_SCHEMA_VERSION: u32 = 1;

fn default_schema_version() -> u32 {
    PROJECT_SCHEMA_VERSION
}

fn default_unit_scale() -> f64 {
    1.0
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
    /// Phase 3 前向兼容：房间表面材质覆写列表。
    #[serde(default)]
    pub face_material_overrides: Vec<serde_json::Value>,
    /// Phase 3 前向兼容：自定义声学构件（吸音板/低频陷阱/扩散体）。
    #[serde(default)]
    pub acoustic_elements: Vec<serde_json::Value>,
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
        let proj: Self = serde_json::from_str(&txt)
            .map_err(|e| format!("解析工程文件 {} 失败: {e}", path.display()))?;
        proj.validate()?;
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
        Ok(())
    }
}
