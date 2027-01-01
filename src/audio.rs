//! Bevy ↔ `rart-spatial::SpatialSession` 实时空间音频桥接层（`PLAN25 Phase 1–2`）。
//!
//! - 支持常规立体声双音箱摆位（Omni / JBL L100 Classic MKII / JBL 4367）与
//!   完整专业舞台线阵列+超低音响组（JBL VTX A8×6 吊挂弯曲线阵 + VTX B18×2 落地标准/心形超低，
//!   4 路并发声源 + 逐路零分配 Biquad IIR LR4 有源分频 / PEQ / 声程时间对齐延迟）；
//! - 音频回调运行在独立 CoreAudio / WASAPI / ALSA 实时线程（严格零分配、零锁）；
//! - 每帧将 Bevy 相机四元数与听者位置零锁写入音频线程，漫游位移与音箱/DSP 切换均做无咔哒平滑热切换。

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use bevy::prelude::*;
use bevy_egui::EguiContexts;
use rart_core::bundle::Bundle;
use rart_core::hrtf::Map;
use rart_core::render::directivity::Directivity;
use rart_spatial::{
    list_input_devices, list_serial_ports, BackendConfig, CrossoverFilter, InputDeviceInfo,
    LiveInputStats, PeqBand, PeqKind, PoseDriver, RealtimeConfig, Scene, SceneUpdateRequest,
    Source, SourceDspSpec, SpatialSession, SpatialSessionConfig, TrackAudio, TrackerConfig,
    TrackerSnapshot, MAX_LIVE_SOURCES,
};

use crate::player::PlayerState;
use crate::project::{
    ProjectAudioRouting, ProjectRoomRef, ProjectTrackerConfig, RartProject,
    PROJECT_SCHEMA_VERSION,
};
use crate::rigs::{
    aim_rig_at_target, evaluate_rig_kinematics, generate_template_rigs, EvaluatedRig,
    MountAssembly, SpeakerRigNode, ITU_916_RIG_CHANNELS,
};
use crate::room_pack::{
    bundle_bbox_rart, floor_z_below, sources_centroid_rart, LoadedRoom, RoomPack, SeatSpec,
};
use crate::speakers::{
    GrilleStyle, SpeakerLayoutMode, SpeakerPlacement, SpeakerRole, SpeakerVisualKind,
    SubCardioidMode,
};

/// 可选实测音箱指向性条目（来自 `assets/speakers/` 自动发现或 `room_pack.json` / `--speaker`）。
#[derive(Clone)]
pub struct SpeakerEntry {
    pub label_en: String,
    pub label_zh: String,
    pub canonical_key: Option<PathBuf>,
    pub directivity: Directivity,
    pub di_db: [f64; 6],
    pub visual_kind: SpeakerVisualKind,
    /// 若音箱目录内存在 `model.glb`，优先加载外部高精度 3D 模型。
    pub model_glb: Option<PathBuf>,
    /// 线阵列+超低组合系统的配套超低指向气球（标准双正向 B18 / 心形 B18 Cardioid）。
    pub sub_std_directivity: Option<Directivity>,
    pub sub_cardioid_directivity: Option<Directivity>,
}

impl SpeakerEntry {
    pub fn is_line_array_rig(&self) -> bool {
        self.sub_std_directivity.is_some()
    }

    pub fn display_label(&self, is_zh: bool) -> &str {
        if is_zh {
            &self.label_zh
        } else {
            &self.label_en
        }
    }
}

/// 多源头追驱动模式。
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum HeadTrackerMode {
    ExternalMouse,
    Rp2040Serial,
    OpenTrackUdp,
    JsonlBridge,
}

impl HeadTrackerMode {
    pub fn label(self, is_zh: bool) -> &'static str {
        match (self, is_zh) {
            (Self::ExternalMouse, false) => "Mouse/Keys",
            (Self::Rp2040Serial, false) => "RP2040 IMU",
            (Self::OpenTrackUdp, false) => "OpenTrack UDP",
            (Self::JsonlBridge, false) => "JSONL/AirPods",
            (Self::ExternalMouse, true) => "鼠标/键盘",
            (Self::Rp2040Serial, true) => "RP2040 串口 IMU",
            (Self::OpenTrackUdp, true) => "OpenTrack UDP",
            (Self::JsonlBridge, true) => "JSONL/AirPods",
        }
    }
}

/// 音频信号源选择（本地干声曲目 vs 实时虚拟声卡多声道输入）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum AudioInputSource {
    LocalTrack,
    LiveVirtualAudio,
}

impl AudioInputSource {
    pub fn label(self, is_zh: bool) -> &'static str {
        match (self, is_zh) {
            (Self::LocalTrack, false) => "Local Track",
            (Self::LiveVirtualAudio, false) => "Live Virtual Audio",
            (Self::LocalTrack, true) => "本地音轨",
            (Self::LiveVirtualAudio, true) => "实时虚拟音频输入",
        }
    }
}

/// 可热切换的免版权无损测试干声曲目（原生支持多声道 `.flac` 与 `.wav`，最高 12 声道）。
#[derive(Clone)]
pub struct TrackEntry {
    pub label_en: String,
    pub label_zh: String,
    pub canonical_key: Option<PathBuf>,
    /// 原始解码的全部离散声道（1..=12 ch），供 5.1 / 7.1.4 多声道文件直接逐声道送入对应扬声器。
    pub channels: Vec<TrackAudio>,
    pub stereo: [TrackAudio; 2],
    pub mono: TrackAudio,
}

impl TrackEntry {
    pub fn display_label(&self, is_zh: bool) -> &str {
        if is_zh {
            &self.label_zh
        } else {
            &self.label_en
        }
    }
}

/// 舞台专业线阵列默认摆位与吊装高度范围（当前默认高度 3.25 m 即为最低吊装高度）。
pub const LINE_ARRAY_DEFAULT_SPACING_M: f32 = 13.5;
pub const LINE_ARRAY_DEFAULT_TOE_IN_DEG: f32 = 6.0;
pub const LINE_ARRAY_MIN_TRIM_HEIGHT_M: f32 = 3.25;
pub const LINE_ARRAY_MAX_TRIM_HEIGHT_M: f32 = 7.00;

/// 线阵列实时 DSP 与吊装控制台参数（LR4 分频点、超低增益、高频空气感 PEQ、心形超低模式、吊装高度）。
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct LineArrayDspParams {
    pub sub_mode: SubCardioidMode,
    pub crossover_hz: f32,
    pub sub_trim_db: f32,
    pub hf_air_db: f32,
    /// 线阵声学中心距舞台地板的吊装高度（米，最低 `3.25 m`）。
    pub trim_height_m: f32,
}

impl Default for LineArrayDspParams {
    fn default() -> Self {
        Self {
            sub_mode: SubCardioidMode::Cardioid,
            crossover_hz: 80.0,
            sub_trim_db: 2.0,
            hf_air_db: 1.5,
            trim_height_m: LINE_ARRAY_MIN_TRIM_HEIGHT_M,
        }
    }
}

/// 从系统输入设备列表中自动优先预选虚拟声卡设备（VB-Cable / BlackHole / PipeWire），
/// 避免默认选中摄像头或内置麦克风造成意外回授/杂音。
pub fn pick_preferred_virtual_input_device(devices: &[InputDeviceInfo]) -> Option<String> {
    devices
        .iter()
        .find(|d| {
            let low = d.name.to_ascii_lowercase();
            low.contains("cable output")
                || low.contains("blackhole")
                || low.contains("pipewire")
        })
        .map(|d| d.name.clone())
}

/// CLI `--tracker` 启动规格（供 `main.rs` 启动时自动连接头追）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StartupTrackerSpec {
    Rp2040 { port: String },
    OpenTrack { bind_addr: String },
    Jsonl,
}

/// Bevy 侧实时空间音频桥接对象（持有 `!Send` 的 `cpal::Stream`，以 `NonSend` 方式驻留在主线程）。
pub struct AudioBridge {
    pub session: Option<SpatialSession>,
    pub init_error: Option<String>,
    pub scene: Scene,
    pub master_gain_db: f32,
    pub playing: bool,
    pub audio_label: String,
    pub track_catalog: Vec<TrackEntry>,
    pub active_track_idx: usize,
    pub speaker_catalog: Vec<SpeakerEntry>,
    pub active_speaker_idx: usize,
    pub layout_mode: SpeakerLayoutMode,
    pub stereo_spacing_m: f32,
    pub toe_in_deg: f32,
    pub grille_style: GrilleStyle,
    pub sub_cardioid_mode: SubCardioidMode,
    pub crossover_hz: f32,
    pub sub_trim_db: f32,
    pub hf_air_db: f32,
    pub array_trim_height_m: f32,
    pub last_sub_delay_ms: f64,
    pub placements: Vec<SpeakerPlacement>,
    /// Phase 2B 参数化扬声器装配列表（单源驱动声学、3D 建模与支架硬件）。
    pub rigs: Vec<SpeakerRigNode>,
    /// 是否已由装配编辑器自定义修改过扬声器装配（true 时以 `rigs` 为绝对真源）。
    pub custom_rigs_active: bool,
    pub visual_revision: u64,
    // ── 多源头追管理状态 ──
    pub tracker_mode: HeadTrackerMode,
    pub tracker_ui_mode: HeadTrackerMode,
    pub available_serial_ports: Vec<String>,
    pub selected_serial_port: String,
    pub opentrack_bind_addr: String,
    pub tracker_status: Option<String>,
    pub tracker_error: Option<String>,
    pub tracker_connected_at: Option<Instant>,
    pub last_tracker_ref_yaw_deg: f64,
    // ── 实时虚拟音频输入与通道路由矩阵状态 ──
    pub input_source: AudioInputSource,
    pub available_input_devices: Vec<InputDeviceInfo>,
    pub selected_input_device: Option<String>,
    pub requested_input_channels: Option<usize>,
    pub live_input_active: bool,
    pub live_input_device_label: Option<String>,
    pub live_input_error: Option<String>,
    pub channel_routes: [Option<u8>; MAX_LIVE_SOURCES],
    /// 常规音箱（L100 / 4367 / Omni）与舞台线阵组各自独立的箱距与内拗角记忆。
    small_speaker_geometry: (f32, f32),
    line_array_geometry: (f32, f32),
    bundle: Arc<Bundle>,
    fallback_floor_z: f64,
    stage_anchor_rart: [f64; 3],
    stage_fwd_rart: [f64; 2],
    mp1_target_rart: [f64; 3],
    mp1_floor_z_rart: f64,
    eye_height_seated_m: f64,
    base_gain_db: f64,
    base_tracks_channels: Vec<TrackAudio>,
    base_tracks_stereo: [TrackAudio; 2],
    base_track_mono: TrackAudio,
    source_directivities: Vec<(Directivity, [f64; 3])>,
    source_dsp: Vec<SourceDspSpec>,
    last_committed_listener: [f64; 3],
    last_move_at: Instant,
    pending_move: bool,
    last_logged_xruns: u64,
    last_perf_log_at: Instant,
}

/// 主输出增益安全范围（与 HUD 推子一致，上限 +20 dB 配合软限幅/过载指示）。
pub const MASTER_GAIN_MIN_DB: f32 = -36.0;
pub const MASTER_GAIN_MAX_DB: f32 = 20.0;

#[inline]
pub fn clamp_master_gain_db(gain_db: f32) -> f32 {
    if gain_db.is_finite() {
        gain_db.clamp(MASTER_GAIN_MIN_DB, MASTER_GAIN_MAX_DB)
    } else {
        -1.0
    }
}

impl AudioBridge {
    /// 启动实时空间音频会话（找不到 WAV 时自动合成内置立体声测试和弦，保证零依赖即开即响）。
    pub fn start(
        room: &LoadedRoom,
        hrtf_path: Option<&Path>,
        audio_override: Option<&Path>,
        speaker_override: Option<&Path>,
        device_name: Option<String>,
        gain_db: f32,
        no_audio: bool,
    ) -> Self {
        let gain_db = clamp_master_gain_db(gain_db);
        let initial_listener = room.pack.initial_scene().listener;
        let (lo, _) = bundle_bbox_rart(&room.bundle);
        let fallback_floor_z = lo[2];

        let (speaker_catalog, active_speaker_idx) = build_speaker_catalog(room, speaker_override);

        let (stage_anchor_rart, stage_fwd_rart, layout_mode, small_spacing_m, small_toe_in_deg, base_gain_db) =
            derive_stage_config(room, fallback_floor_z);
        let small_speaker_geometry = (small_spacing_m, small_toe_in_deg);
        let line_array_geometry = (LINE_ARRAY_DEFAULT_SPACING_M, LINE_ARRAY_DEFAULT_TOE_IN_DEG);
        let mp1_floor_z_rart = room
            .pack
            .seats
            .first()
            .map(|s| s.pos_rart[2])
            .unwrap_or(fallback_floor_z);
        let mp1_target_rart = room
            .pack
            .seats
            .first()
            .map(|s| [s.pos_rart[0], s.pos_rart[1], s.pos_rart[2] + room.pack.eye_height_seated_m])
            .unwrap_or(initial_listener);

        let (track_catalog, active_track_idx) = build_track_catalog(room, audio_override);
        let active_track = &track_catalog[active_track_idx];
        let base_tracks_channels = active_track.channels.clone();
        let base_tracks_stereo = active_track.stereo.clone();
        let base_track_mono = active_track.mono.clone();
        let audio_label = active_track.label_en.clone();

        let dsp_params = LineArrayDspParams::default();
        let active_spk = &speaker_catalog[active_speaker_idx];
        let (stereo_spacing_m, toe_in_deg) = if active_spk.is_line_array_rig() {
            line_array_geometry
        } else {
            small_speaker_geometry
        };
        let stage = compute_stage_placements(
            &room.bundle,
            fallback_floor_z,
            stage_anchor_rart,
            stage_fwd_rart,
            mp1_target_rart,
            layout_mode,
            stereo_spacing_m,
            toe_in_deg,
            base_gain_db,
            active_spk,
            dsp_params,
        );
        let scene = Scene {
            listener: initial_listener,
            sources: stage.sources,
        };
        let active_tracks = build_tracks_for_stage(
            layout_mode,
            active_spk.is_line_array_rig(),
            &base_tracks_channels,
            &base_tracks_stereo,
            &base_track_mono,
        );

        let init_ref_yaw = room
            .pack
            .seats
            .first()
            .map(|s| s.facing_yaw_deg)
            .unwrap_or(room.pack.default_spawn.yaw_deg);
        // 始终枚举可用串口（即便 --no-audio 亦保留，便于头追调试），但默认首选 "auto" 自动探测 RP2040
        let available_serial_ports = list_serial_ports();
        let selected_serial_port = "auto".to_string();
        let available_input_devices = if no_audio {
            Vec::new()
        } else {
            list_input_devices()
        };
        let selected_input_device = pick_preferred_virtual_input_device(&available_input_devices);
        let channel_routes: [Option<u8>; MAX_LIVE_SOURCES] =
            std::array::from_fn(|i| Some(i as u8));

        let initial_rigs = generate_template_rigs(
            &room.bundle,
            fallback_floor_z,
            stage_anchor_rart,
            stage_fwd_rart,
            mp1_target_rart,
            layout_mode,
            stereo_spacing_m,
            toe_in_deg,
            base_gain_db + active_spk.visual_kind.relative_preamp_db(),
            active_spk.visual_kind,
            Some(speaker_entry_key(active_spk)),
        );
        let mut bridge = Self {
            session: None,
            init_error: None,
            scene,
            master_gain_db: gain_db,
            playing: false,
            audio_label,
            track_catalog,
            active_track_idx,
            speaker_catalog,
            active_speaker_idx,
            layout_mode,
            stereo_spacing_m,
            toe_in_deg,
            grille_style: GrilleStyle::Exposed,
            sub_cardioid_mode: dsp_params.sub_mode,
            crossover_hz: dsp_params.crossover_hz,
            sub_trim_db: dsp_params.sub_trim_db,
            hf_air_db: dsp_params.hf_air_db,
            array_trim_height_m: dsp_params.trim_height_m,
            last_sub_delay_ms: stage.sub_delay_ms,
            placements: stage.placements,
            rigs: initial_rigs,
            custom_rigs_active: false,
            visual_revision: 1,
            tracker_mode: HeadTrackerMode::ExternalMouse,
            tracker_ui_mode: HeadTrackerMode::ExternalMouse,
            available_serial_ports,
            selected_serial_port,
            opentrack_bind_addr: "127.0.0.1:4242".into(),
            tracker_status: None,
            tracker_error: None,
            tracker_connected_at: None,
            last_tracker_ref_yaw_deg: init_ref_yaw,
            input_source: AudioInputSource::LocalTrack,
            available_input_devices,
            selected_input_device,
            requested_input_channels: None,
            live_input_active: false,
            live_input_device_label: None,
            live_input_error: None,
            channel_routes,
            small_speaker_geometry,
            line_array_geometry,
            bundle: Arc::clone(&room.bundle),
            fallback_floor_z,
            stage_anchor_rart,
            stage_fwd_rart,
            mp1_target_rart,
            mp1_floor_z_rart,
            eye_height_seated_m: room.pack.eye_height_seated_m,
            base_gain_db,
            base_tracks_channels,
            base_tracks_stereo,
            base_track_mono,
            source_directivities: stage.directivities,
            source_dsp: stage.source_dsp,
            last_committed_listener: initial_listener,
            last_move_at: Instant::now(),
            pending_move: false,
            last_logged_xruns: 0,
            last_perf_log_at: Instant::now(),
        };

        if no_audio {
            bridge.init_error = Some("Audio disabled via --no-audio".into());
            bridge.audio_label = "Muted (--no-audio)".into();
            return bridge;
        }

        match start_session_inner(
            room,
            &bridge.scene,
            &bridge.source_directivities,
            &bridge.source_dsp,
            active_tracks,
            hrtf_path,
            device_name,
            gain_db,
        ) {
            Ok(session) => {
                bridge.session = Some(session);
                bridge.playing = true;
            }
            Err(e) => {
                eprintln!("[rart-ar audio] 实时音频初始化失败（已降级为纯视觉模式）: {e}");
                bridge.init_error = Some(e);
                bridge.audio_label = "Unavailable".into();
            }
        }
        bridge
    }

    pub fn set_playing(&mut self, playing: bool) {
        self.playing = playing;
        if let Some(s) = &self.session {
            s.set_playing(playing);
        }
    }

    pub fn set_master_gain_db(&mut self, gain_db: f32) {
        let clamped = clamp_master_gain_db(gain_db);
        self.master_gain_db = clamped;
        if let Some(s) = &self.session {
            s.set_master_gain_db(clamped);
        }
    }

    pub fn active_speaker(&self) -> Option<&SpeakerEntry> {
        self.speaker_catalog.get(self.active_speaker_idx)
    }

    /// 实时无缝热切换试听干声曲目（弦乐四重奏 HF ↔ 流行摇滚律动 LF 或多声道干声）。
    pub fn select_track(&mut self, idx: usize) {
        if idx >= self.track_catalog.len() || idx == self.active_track_idx {
            return;
        }
        self.active_track_idx = idx;
        let entry = &self.track_catalog[idx];
        self.base_tracks_channels = entry.channels.clone();
        self.base_tracks_stereo = entry.stereo.clone();
        self.base_track_mono = entry.mono.clone();
        self.audio_label = entry.label_en.clone();
        let is_line_array = self
            .active_speaker()
            .map(|s| s.is_line_array_rig())
            .unwrap_or(false);
        if let Some(s) = &self.session {
            let active_tracks = build_tracks_for_stage(
                self.layout_mode,
                is_line_array,
                &self.base_tracks_channels,
                &self.base_tracks_stereo,
                &self.base_track_mono,
            );
            let _ = s.request_tracks_update(active_tracks);
        }
    }

    /// 当前是否有硬件 / UDP / JSONL 外部头追已挂载到会话（可能处于等待/断流或正常跟踪态）。
    pub fn is_hardware_tracker_active(&self) -> bool {
        self.tracker_mode != HeadTrackerMode::ExternalMouse
            && self
                .session
                .as_ref()
                .and_then(|s| s.tracker_handle())
                .is_some()
    }

    /// 判断头追快照是否处于正常实时跟踪态（非等待首帧超时、非断流/失效冻结）。
    pub fn is_snapshot_live(snap: &TrackerSnapshot, connected_elapsed: Option<Duration>) -> bool {
        let mode_lc = snap.mode.to_ascii_lowercase();
        let reason_lc = snap
            .degrade_reason
            .as_deref()
            .unwrap_or("")
            .to_ascii_lowercase();

        if snap.poses_emitted == 0 {
            let waiting_too_long = connected_elapsed
                .map(|d| d >= Duration::from_millis(1500))
                .unwrap_or(true);
            if waiting_too_long || mode_lc == "static" {
                return false;
            }
        }

        if mode_lc == "frozen" || mode_lc == "static" {
            if reason_lc.contains("stale")
                || reason_lc.contains("timeout")
                || reason_lc.contains("disconnect")
                || reason_lc.contains("no pose")
                || reason_lc.is_empty()
            {
                return false;
            }
        }
        true
    }

    /// 当前硬件 / UDP / JSONL 头追是否正在实时输出新鲜位姿（断流或超时等待时返回 `false`，自动回退鼠标控制）。
    pub fn is_hardware_tracker_live(&self) -> bool {
        if !self.is_hardware_tracker_active() {
            return false;
        }
        let Some(snap) = self.tracker_snapshot() else {
            return false;
        };
        Self::is_snapshot_live(&snap, self.tracker_connected_at.map(|t| t.elapsed()))
    }

    /// 刷新系统可用串口设备列表（供 RP2040 IMU 下拉选择，默认保持 `"auto"` 自动探测）。
    pub fn refresh_serial_ports(&mut self) {
        self.available_serial_ports = list_serial_ports();
        if self.selected_serial_port.trim().is_empty()
            || (self.selected_serial_port != "auto"
                && !self
                    .available_serial_ports
                    .contains(&self.selected_serial_port))
        {
            self.selected_serial_port = "auto".to_string();
        }
    }

    /// 运行期热切换头追驱动源（不中断音频输出流；失败时统一回退至 `ExternalMouse` 并清除旧状态）。
    pub fn connect_tracker(&mut self, mode: HeadTrackerMode, reference_yaw_deg: f64) {
        self.tracker_ui_mode = mode;
        self.tracker_error = None;

        let driver = match mode {
            HeadTrackerMode::ExternalMouse => PoseDriver::External,
            HeadTrackerMode::Rp2040Serial => {
                let port = if self.selected_serial_port.trim().is_empty() {
                    "auto".to_string()
                } else {
                    self.selected_serial_port.trim().to_string()
                };
                let mut tcfg = TrackerConfig::default();
                tcfg.backend = BackendConfig::Rp2040Serial { port };
                tcfg.reference_yaw_deg = reference_yaw_deg;
                tcfg.recenter_on_start = true;
                PoseDriver::Tracker(tcfg)
            }
            HeadTrackerMode::OpenTrackUdp => {
                let bind_addr = if self.opentrack_bind_addr.trim().is_empty() {
                    "127.0.0.1:4242".to_string()
                } else {
                    self.opentrack_bind_addr.trim().to_string()
                };
                let mut tcfg = TrackerConfig::default();
                tcfg.reference_yaw_deg = reference_yaw_deg;
                tcfg.recenter_on_start = true;
                PoseDriver::OpenTrackUdp {
                    bind_addr,
                    config: Some(tcfg),
                }
            }
            HeadTrackerMode::JsonlBridge => {
                let mut tcfg = TrackerConfig::default();
                tcfg.backend = BackendConfig::JsonlStdin;
                tcfg.reference_yaw_deg = reference_yaw_deg;
                tcfg.recenter_on_start = true;
                PoseDriver::Tracker(tcfg)
            }
        };

        let Some(session) = self.session.as_mut() else {
            self.tracker_mode = HeadTrackerMode::ExternalMouse;
            self.tracker_status = None;
            self.tracker_connected_at = None;
            self.tracker_error = Some("Audio session unavailable".into());
            return;
        };

        match session.switch_pose_driver(driver) {
            Ok(()) => {
                self.tracker_mode = mode;
                self.last_tracker_ref_yaw_deg = reference_yaw_deg;
                self.tracker_connected_at = if mode == HeadTrackerMode::ExternalMouse {
                    None
                } else {
                    Some(Instant::now())
                };
                self.tracker_status = match mode {
                    HeadTrackerMode::ExternalMouse => None,
                    HeadTrackerMode::Rp2040Serial => {
                        Some(format!("RP2040 ({})", self.selected_serial_port))
                    }
                    HeadTrackerMode::OpenTrackUdp => {
                        Some(format!("OpenTrack UDP ({})", self.opentrack_bind_addr))
                    }
                    HeadTrackerMode::JsonlBridge => Some("JSONL / AirPods Bridge".into()),
                };
                self.tracker_error = None;
            }
            Err(e) => {
                // 连接失败时确保会话与本地状态同步回退到 ExternalMouse，避免 HUD 显示过期的绿色已连接状态
                if self.tracker_mode != HeadTrackerMode::ExternalMouse {
                    let _ = session.switch_pose_driver(PoseDriver::External);
                }
                self.tracker_mode = HeadTrackerMode::ExternalMouse;
                self.tracker_status = None;
                self.tracker_connected_at = None;
                self.tracker_error = Some(e);
            }
        }
    }

    pub fn tracker_snapshot(&self) -> Option<TrackerSnapshot> {
        self.session
            .as_ref()
            .and_then(|s| s.tracker_handle())
            .map(|h| h.snapshot())
    }

    pub fn recenter_tracker(&self) {
        if let Some(h) = self.session.as_ref().and_then(|s| s.tracker_handle()) {
            let _ = h.recenter();
        }
    }

    pub fn set_tracker_reference_yaw_deg(&self, yaw_deg: f64) {
        if let Some(h) = self.session.as_ref().and_then(|s| s.tracker_handle()) {
            let _ = h.set_reference_yaw_deg(yaw_deg);
        }
    }

    pub fn start_tracker_bias_calibration(&self, duration_s: f64, calibrate_mount_tilt: bool) {
        if let Some(h) = self.session.as_ref().and_then(|s| s.tracker_handle()) {
            let _ = h.start_bias_calibration(duration_s, calibrate_mount_tilt);
        }
    }

    pub fn start_tracker_pitch_axis_calibration(&self) {
        if let Some(h) = self.session.as_ref().and_then(|s| s.tracker_handle()) {
            let _ = h.start_pitch_axis_calibration();
        }
    }

    pub fn finish_tracker_pitch_axis_calibration(&self) {
        if let Some(h) = self.session.as_ref().and_then(|s| s.tracker_handle()) {
            let _ = h.finish_pitch_axis_calibration();
        }
    }

    pub fn cancel_tracker_pitch_axis_calibration(&self) {
        if let Some(h) = self.session.as_ref().and_then(|s| s.tracker_handle()) {
            let _ = h.cancel_pitch_axis_calibration();
        }
    }

    /// 刷新系统可用音频输入设备列表（支持 VB-Cable / BlackHole / PipeWire 等虚拟声卡，未选时优先预选虚拟声卡）。
    pub fn refresh_input_devices(&mut self) {
        self.available_input_devices = list_input_devices();
        if self.selected_input_device.is_none() {
            self.selected_input_device =
                pick_preferred_virtual_input_device(&self.available_input_devices);
        }
    }

    /// 启动期应用 CLI `--live-input <SUBSTR>`：自动切入实时虚拟音频输入并连接匹配设备。
    pub fn apply_startup_live_input(&mut self, device_substr: &str) {
        let sub_lc = device_substr.to_ascii_lowercase();
        let matched = self
            .available_input_devices
            .iter()
            .find(|d| d.name.to_ascii_lowercase().contains(&sub_lc))
            .map(|d| d.name.clone())
            .unwrap_or_else(|| device_substr.to_string());
        self.selected_input_device = Some(matched);
        self.input_source = AudioInputSource::LiveVirtualAudio;
        self.start_live_input();
        if let Some(ref err) = self.live_input_error {
            eprintln!("[rart-ar audio] --live-input '{device_substr}' 启动失败: {err}");
        } else if let Some(ref lbl) = self.live_input_device_label {
            eprintln!("[rart-ar audio] --live-input 已启动: {lbl}");
        }
    }

    /// 启动期应用 CLI `--tracker <SPEC>`：自动连接 RP2040 / OpenTrack UDP / JSONL 头追。
    pub fn apply_startup_tracker(&mut self, spec: &StartupTrackerSpec, reference_yaw_deg: f64) {
        let mode = match spec {
            StartupTrackerSpec::Rp2040 { port } => {
                self.selected_serial_port = port.clone();
                HeadTrackerMode::Rp2040Serial
            }
            StartupTrackerSpec::OpenTrack { bind_addr } => {
                self.opentrack_bind_addr = bind_addr.clone();
                HeadTrackerMode::OpenTrackUdp
            }
            StartupTrackerSpec::Jsonl => HeadTrackerMode::JsonlBridge,
        };
        self.connect_tracker(mode, reference_yaw_deg);
        if let Some(ref err) = self.tracker_error {
            eprintln!("[rart-ar tracker] --tracker 连接失败: {err}");
        } else if let Some(ref st) = self.tracker_status {
            eprintln!("[rart-ar tracker] --tracker 已连接: {st}");
        }
    }

    /// 切换音频输入源（切回 `LocalTrack` 时自动停止实时捕获，无缝回归本地曲目，并清除过期错误提示）。
    pub fn set_input_source(&mut self, src: AudioInputSource) {
        if self.input_source == src {
            return;
        }
        self.input_source = src;
        self.live_input_error = None;
        if src == AudioInputSource::LocalTrack && self.live_input_active {
            self.stop_live_input();
        } else if src == AudioInputSource::LiveVirtualAudio && self.available_input_devices.is_empty() {
            self.refresh_input_devices();
        }
    }

    /// 启动选定输入设备的实时多声道捕获并应用当前通道路由矩阵。
    pub fn start_live_input(&mut self) {
        self.live_input_error = None;
        let dev = self.selected_input_device.clone();
        let req_ch = self.requested_input_channels;
        let routes = self.channel_routes;
        let Some(session) = self.session.as_mut() else {
            self.live_input_error = Some("Audio session unavailable".into());
            return;
        };
        match session.start_live_input(dev.as_deref(), req_ch) {
            Ok(info) => {
                for (si, &r) in routes.iter().enumerate() {
                    session.set_channel_route(si, r);
                }
                self.live_input_active = true;
                self.input_source = AudioInputSource::LiveVirtualAudio;
                self.live_input_device_label = Some(format!(
                    "{} ({:.0} Hz, max {} ch)",
                    info.name, info.default_fs, info.max_channels
                ));
                self.live_input_error = None;
            }
            Err(e) => {
                self.live_input_active = false;
                self.live_input_error = Some(e);
            }
        }
    }

    /// 停止实时音频捕获输入（不中断主输出流）。
    pub fn stop_live_input(&mut self) {
        if let Some(session) = self.session.as_mut() {
            session.stop_live_input();
        }
        self.live_input_active = false;
        self.live_input_error = None;
    }

    pub fn live_input_stats(&self) -> Option<Arc<LiveInputStats>> {
        self.session.as_ref().and_then(|s| s.live_input_stats())
    }

    /// 设置第 `src_idx` 个房间扬声器绑定的实时输入通道（`None` 为静音）。
    pub fn set_channel_route(&mut self, src_idx: usize, input_ch: Option<u8>) {
        if src_idx >= MAX_LIVE_SOURCES {
            return;
        }
        let sanitized = input_ch.filter(|&c| (c as usize) < MAX_LIVE_SOURCES);
        self.channel_routes[src_idx] = sanitized;
        if let Some(rig) = self.rigs.get_mut(src_idx) {
            rig.channel_route = sanitized;
        }
        if let Some(session) = &self.session {
            session.set_channel_route(src_idx, sanitized);
        }
    }

    /// 查询第 `src_idx` 个房间扬声器当前的实时输入通道路由。
    pub fn channel_route(&self, src_idx: usize) -> Option<u8> {
        if src_idx >= MAX_LIVE_SOURCES {
            return None;
        }
        if let Some(session) = &self.session {
            session.channel_route(src_idx)
        } else {
            self.channel_routes[src_idx]
        }
    }

    /// 重置所有声道为 1:1 恒等映射（Ch 1 → Src 0, Ch 2 → Src 1, ...）。
    pub fn reset_channel_routes_identity(&mut self) {
        for si in 0..MAX_LIVE_SOURCES {
            self.set_channel_route(si, Some(si as u8));
        }
    }

    /// 实时切换音箱实测指向性与舞台 3D 建模（全向球 ↔ JBL L100 ↔ JBL 4367 ↔ VTX A8+B18 线阵组）。
    /// 在小箱子与舞台线阵组之间切换时，自动应用各自独立的默认/已调箱距与内拗角。
    pub fn select_speaker(&mut self, idx: usize) {
        if idx >= self.speaker_catalog.len() || idx == self.active_speaker_idx {
            return;
        }
        let was_line_array = self
            .speaker_catalog
            .get(self.active_speaker_idx)
            .map(|s| s.is_line_array_rig())
            .unwrap_or(false);
        let will_be_line_array = self.speaker_catalog[idx].is_line_array_rig();
        if was_line_array {
            self.line_array_geometry = (self.stereo_spacing_m, self.toe_in_deg);
        } else {
            self.small_speaker_geometry = (self.stereo_spacing_m, self.toe_in_deg);
        }
        self.active_speaker_idx = idx;
        if was_line_array != will_be_line_array {
            let (sp, ti) = if will_be_line_array {
                self.line_array_geometry
            } else {
                self.small_speaker_geometry
            };
            self.stereo_spacing_m = sp;
            self.toe_in_deg = ti;
        }
        self.rebuild_stage_sources(0.100, was_line_array != will_be_line_array);
    }

    /// 切换舞台/房间布局（立体声 2.0 / 单声道 1.0 / 5.1 环绕 / 7.1.4 / 9.1.6 全景声）。
    pub fn set_layout_mode(&mut self, mode: SpeakerLayoutMode) {
        if self.layout_mode == mode && !self.custom_rigs_active {
            return;
        }
        self.layout_mode = mode;
        self.custom_rigs_active = false;
        self.rebuild_stage_sources(0.100, true);
    }

    pub fn mp1_target_rart(&self) -> [f64; 3] {
        self.mp1_target_rart
    }

    pub fn mp1_floor_z_rart(&self) -> f64 {
        self.mp1_floor_z_rart
    }

    pub fn stage_anchor_rart(&self) -> [f64; 3] {
        self.stage_anchor_rart
    }

    pub fn stage_fwd_rart(&self) -> [f64; 2] {
        self.stage_fwd_rart
    }

    /// 判断当前是否应由参数化 `rigs` 管线渲染 3D 箱体与支架硬件（非自定义线阵模式保留 J 型吊挂线阵外观）。
    pub fn is_parametric_rigs_mode(&self) -> bool {
        if self.rigs.is_empty() {
            return false;
        }
        if self.custom_rigs_active || self.layout_mode.is_surround() {
            return true;
        }
        !self
            .active_speaker()
            .map(|s| s.is_line_array_rig())
            .unwrap_or(false)
    }

    /// 返回全部参数化装配节点的实时运动学求值结果。
    pub fn evaluated_rigs(&self) -> Vec<EvaluatedRig> {
        self.rigs.iter().map(evaluate_rig_kinematics).collect()
    }

    /// 仅同步视觉 `placements` 并递增 `visual_revision`（拖拽期 60–120 fps 零音频抖动刷新）。
    pub fn sync_rigs_visual_only(&mut self) {
        self.placements = self
            .rigs
            .iter()
            .map(|r| {
                let ev = evaluate_rig_kinematics(r);
                SpeakerPlacement {
                    id: ev.id,
                    role: ev.role,
                    floor_pos_rart: ev.floor_pos_rart,
                    acoustic_pos_rart: ev.acoustic_pos_rart,
                    aim_rart: ev.aim_rart,
                }
            })
            .collect();
        self.visual_revision = self.visual_revision.wrapping_add(1);
    }

    /// 将权威 `self.rigs` 同步至 `placements`、`Scene.sources`、指向性、逐路 DSP 与音频引擎。
    pub fn sync_rigs_to_audio(&mut self, crossfade_s: f64) {
        if self.rigs.is_empty() {
            return;
        }
        let prev_n_src = self.scene.sources.len();
        let active_spk = self.active_speaker().cloned();
        let default_dir = active_spk
            .as_ref()
            .map(|s| s.directivity.clone())
            .unwrap_or_else(Directivity::omni);
        let default_lfe_dir = active_spk
            .as_ref()
            .and_then(|s| s.sub_std_directivity.clone())
            .unwrap_or_else(Directivity::omni);
        let lfe_dsp = SourceDspSpec {
            crossover: CrossoverFilter::Lr4LowPass(120.0),
            peq: Vec::new(),
            gain_db: 0.0,
            delay_ms: 0.0,
            invert_polarity: false,
        };

        let mut placements = Vec::with_capacity(self.rigs.len());
        let mut sources = Vec::with_capacity(self.rigs.len());
        let mut directivities = Vec::with_capacity(self.rigs.len());
        let mut source_dsp = Vec::with_capacity(self.rigs.len());

        for (i, rig) in self.rigs.iter().enumerate() {
            let ev = evaluate_rig_kinematics(rig);
            let rig_spk = rig
                .speaker_key
                .as_deref()
                .and_then(|k| self.find_speaker_by_key(k))
                .and_then(|idx| self.speaker_catalog.get(idx));

            let (spk_dir, dsp) = if rig.role == SpeakerRole::CompactSubwoofer {
                let d = rig_spk
                    .and_then(|s| s.sub_std_directivity.clone())
                    .unwrap_or_else(|| default_lfe_dir.clone());
                (d, lfe_dsp.clone())
            } else {
                let d = rig_spk
                    .map(|s| s.directivity.clone())
                    .unwrap_or_else(|| default_dir.clone());
                (d, SourceDspSpec::bypass())
            };

            placements.push(SpeakerPlacement {
                id: ev.id.clone(),
                role: ev.role,
                floor_pos_rart: ev.floor_pos_rart,
                acoustic_pos_rart: ev.acoustic_pos_rart,
                aim_rart: ev.aim_rart,
            });
            sources.push(Source {
                name: ev.id,
                pos: ev.acoustic_pos_rart,
                gain_db: rig.gain_db,
            });
            directivities.push((spk_dir, ev.aim_rart));
            source_dsp.push(dsp);

            if i < MAX_LIVE_SOURCES {
                let route = rig.channel_route.filter(|&c| (c as usize) < MAX_LIVE_SOURCES);
                self.channel_routes[i] = route;
                if let Some(session) = &self.session {
                    session.set_channel_route(i, route);
                }
            }
        }

        let new_n_src = sources.len();
        self.placements = placements;
        self.scene.sources = sources;
        self.source_directivities = directivities;
        self.source_dsp = source_dsp;
        self.last_sub_delay_ms = 0.0;
        self.visual_revision = self.visual_revision.wrapping_add(1);

        if let Some(s) = &self.session {
            let tracks = if new_n_src != prev_n_src || self.custom_rigs_active {
                Some(build_tracks_for_rig_count(
                    new_n_src,
                    self.layout_mode,
                    self.custom_rigs_active,
                    &self.base_tracks_channels,
                    &self.base_tracks_stereo,
                    &self.base_track_mono,
                ))
            } else {
                None
            };
            let _ = s.request_full_update(SceneUpdateRequest {
                scene: Some(self.scene.clone()),
                directivities: Some(self.source_directivities.clone()),
                source_dsp: Some(self.source_dsp.clone()),
                tracks,
                crossfade_s,
            });
        }
    }

    /// 重置为当前布局模板（丢弃自定义修改并重新生成标准参数化装配）。
    pub fn reset_rigs_to_template(&mut self) {
        self.custom_rigs_active = false;
        self.rebuild_stage_sources(0.100, true);
    }

    /// 新增一只自定义扬声器（全频监听或超低音），自动分配最低未占用路由通道并立即刷新声学。
    #[allow(dead_code)]
    pub fn add_rig(&mut self, mount: MountAssembly, role: SpeakerRole) -> Option<usize> {
        let idx = self.add_rig_uncommitted(mount, role)?;
        self.sync_rigs_to_audio(0.080);
        Some(idx)
    }

    /// 新增一只自定义扬声器但延迟触发音频重建（供调用方先执行房间表面约束后再单次提交 `sync_rigs_to_audio`）。
    pub fn add_rig_uncommitted(&mut self, mount: MountAssembly, role: SpeakerRole) -> Option<usize> {
        if self.rigs.len() >= MAX_LIVE_SOURCES {
            return None;
        }
        let active_spk = self.active_speaker();
        let raw_kind = active_spk
            .map(|s| s.visual_kind)
            .unwrap_or(SpeakerVisualKind::GenericMonitor);
        let visual_kind = if raw_kind == SpeakerVisualKind::JblVtxA8B18LineArray {
            SpeakerVisualKind::GenericMonitor
        } else {
            raw_kind
        };
        let speaker_key = active_spk.map(speaker_entry_key);
        let gain_db = self.base_gain_db + visual_kind.relative_preamp_db();

        let prefix = match role {
            SpeakerRole::CompactSubwoofer => "SUB",
            SpeakerRole::HeightMonitor => "TOP",
            _ => "MON",
        };
        let mut seq = self.rigs.len() + 1;
        let id = loop {
            let cand = format!("{prefix}_{seq}");
            if !self.rigs.iter().any(|r| r.id == cand) {
                break cand;
            }
            seq += 1;
        };

        // 选取 0..MAX_LIVE_SOURCES 中最低未占用输入通道，避免删后新增产生重复通道映射
        let mut used = [false; MAX_LIVE_SOURCES];
        for r in &self.rigs {
            if let Some(ch) = r.channel_route {
                if (ch as usize) < MAX_LIVE_SOURCES {
                    used[ch as usize] = true;
                }
            }
        }
        let next_route = (0..MAX_LIVE_SOURCES)
            .find(|&c| !used[c])
            .map(|c| c as u8);

        let idx = self.rigs.len();
        let mut rig = SpeakerRigNode {
            id: id.clone(),
            label: id,
            role,
            visual_kind,
            speaker_key,
            gain_db,
            channel_route: next_route,
            mirror_pair_id: None,
            mount,
        };
        aim_rig_at_target(&mut rig, self.mp1_target_rart);
        if role == SpeakerRole::CompactSubwoofer {
            if let MountAssembly::FreeMount { pitch_deg, .. } = &mut rig.mount {
                *pitch_deg = 0.0;
            }
        }
        self.rigs.push(rig);
        self.custom_rigs_active = true;
        Some(idx)
    }

    /// 删除指定索引的扬声器（至少保留 1 只声源），并自动清理已失效的镜像配对引用。
    pub fn remove_rig(&mut self, idx: usize) -> bool {
        if self.rigs.len() <= 1 || idx >= self.rigs.len() {
            return false;
        }
        let removed_id = self.rigs.remove(idx).id;
        for r in &mut self.rigs {
            if r.mirror_pair_id.as_deref() == Some(removed_id.as_str()) {
                r.mirror_pair_id = None;
            }
        }
        self.custom_rigs_active = true;
        self.sync_rigs_to_audio(0.080);
        true
    }

    /// 将所有扬声器声学轴一键对准皇帝位 MP1 坐姿耳高（遵守各类支架物理限位）。
    pub fn aim_all_rigs_at_mp1(&mut self) {
        let target = self.mp1_target_rart;
        for rig in &mut self.rigs {
            aim_rig_at_target(rig, target);
            if rig.role == SpeakerRole::CompactSubwoofer {
                if let MountAssembly::FreeMount { pitch_deg, .. } = &mut rig.mount {
                    *pitch_deg = 0.0;
                }
            }
        }
        self.custom_rigs_active = true;
        self.sync_rigs_to_audio(0.080);
    }

    /// 导出完整的 `rart_project.json` v1 工程快照。
    pub fn export_project(&self, room: &LoadedRoom, seats: &[SeatSpec]) -> RartProject {
        let active_key = self
            .active_speaker()
            .map(speaker_entry_key)
            .unwrap_or_else(|| "omni".into());
        let room_pack_path = {
            let p = room.base_dir.join("room_pack.json");
            p.exists().then(|| p.to_string_lossy().into_owned())
        };
        RartProject {
            schema_version: PROJECT_SCHEMA_VERSION,
            room: ProjectRoomRef {
                room_pack_path,
                bundle_path: room.bundle_path.to_string_lossy().into_owned(),
                room_id: room.pack.id.clone(),
                unit_scale: 1.0,
                y_up_to_z_up: false,
            },
            layout_mode: self.layout_mode,
            active_speaker_key: active_key,
            grille_style: self.grille_style,
            stereo_spacing_m: self.stereo_spacing_m,
            toe_in_deg: self.toe_in_deg,
            line_array_dsp: LineArrayDspParams {
                sub_mode: self.sub_cardioid_mode,
                crossover_hz: self.crossover_hz,
                sub_trim_db: self.sub_trim_db,
                hf_air_db: self.hf_air_db,
                trim_height_m: self.array_trim_height_m,
            },
            speaker_rigs: self.rigs.clone(),
            custom_rigs_active: self.custom_rigs_active,
            seats: seats.to_vec(),
            audio_routing: ProjectAudioRouting {
                input_source: self.input_source,
                selected_input_device: self.selected_input_device.clone(),
                requested_input_channels: self.requested_input_channels,
                master_gain_db: self.master_gain_db,
                channel_routes: self.channel_routes.to_vec(),
            },
            tracker: ProjectTrackerConfig {
                mode: self.tracker_mode,
                serial_port: self.selected_serial_port.clone(),
                opentrack_bind_addr: self.opentrack_bind_addr.clone(),
            },
            face_material_overrides: Vec::new(),
            acoustic_elements: Vec::new(),
        }
    }

    /// 加载并应用 `RartProject` 快照（完整恢复全部参数化装配、音箱选型、DSP、座位、输入源与路由矩阵）。
    pub fn apply_project(&mut self, proj: &RartProject, seats: &mut Vec<SeatSpec>) {
        if !proj.seats.is_empty() {
            *seats = proj.seats.clone();
            if let Some(s0) = seats.first() {
                self.mp1_floor_z_rart = s0.pos_rart[2];
                self.mp1_target_rart = [
                    s0.pos_rart[0],
                    s0.pos_rart[1],
                    s0.pos_rart[2] + self.eye_height_seated_m,
                ];
            }
        }
        if let Some(spk_idx) = self.find_speaker_by_key(&proj.active_speaker_key) {
            self.active_speaker_idx = spk_idx;
        }
        self.layout_mode = proj.layout_mode;
        self.grille_style = proj.grille_style;
        self.stereo_spacing_m = proj.stereo_spacing_m.clamp(1.5, 15.0);
        self.toe_in_deg = proj.toe_in_deg.clamp(0.0, 45.0);
        self.sub_cardioid_mode = proj.line_array_dsp.sub_mode;
        self.crossover_hz = proj.line_array_dsp.crossover_hz.clamp(55.0, 140.0);
        self.sub_trim_db = proj.line_array_dsp.sub_trim_db.clamp(-9.0, 12.0);
        self.hf_air_db = proj.line_array_dsp.hf_air_db.clamp(-6.0, 6.0);
        self.array_trim_height_m = proj
            .line_array_dsp
            .trim_height_m
            .clamp(LINE_ARRAY_MIN_TRIM_HEIGHT_M, LINE_ARRAY_MAX_TRIM_HEIGHT_M);
        self.set_master_gain_db(proj.audio_routing.master_gain_db);
        self.set_input_source(proj.audio_routing.input_source);
        self.selected_input_device = proj.audio_routing.selected_input_device.clone();
        self.requested_input_channels = proj.audio_routing.requested_input_channels;

        let routes = proj.audio_routing.routes_array();
        self.channel_routes = routes;
        self.selected_serial_port = proj.tracker.serial_port.clone();
        self.opentrack_bind_addr = proj.tracker.opentrack_bind_addr.clone();
        self.tracker_ui_mode = proj.tracker.mode;

        self.rigs = proj.speaker_rigs.clone();
        for (i, rig) in self.rigs.iter_mut().enumerate() {
            if i < MAX_LIVE_SOURCES {
                let rig_route = rig.channel_route.filter(|&c| (c as usize) < MAX_LIVE_SOURCES);
                rig.channel_route = rig_route.or(routes[i]);
                self.channel_routes[i] = rig.channel_route;
            }
        }
        self.custom_rigs_active = proj.custom_rigs_active;

        if self.custom_rigs_active && !self.rigs.is_empty() {
            self.sync_rigs_to_audio(0.080);
        } else {
            self.rebuild_stage_sources(0.080, true);
        }
    }

    pub fn find_speaker_by_key(&self, key: &str) -> Option<usize> {
        let key_lc = key.trim().to_ascii_lowercase();
        if key_lc.is_empty() {
            return None;
        }
        self.speaker_catalog.iter().position(|e| {
            speaker_entry_key(e).eq_ignore_ascii_case(&key_lc)
                || e.label_en.eq_ignore_ascii_case(&key_lc)
        })
    }

    /// 实时调节立体声箱距（米）与 Toe-in 内拗角（度），声学发射轴与 3D 音箱建模严格同步。
    pub fn set_stereo_geometry(&mut self, spacing_m: f32, toe_in_deg: f32) {
        let sp = spacing_m.clamp(1.5, 15.0);
        let ti = toe_in_deg.clamp(0.0, 45.0);
        if (sp - self.stereo_spacing_m).abs() < 1e-3 && (ti - self.toe_in_deg).abs() < 1e-2 {
            return;
        }
        self.stereo_spacing_m = sp;
        self.toe_in_deg = ti;
        if self.active_speaker().map(|s| s.is_line_array_rig()).unwrap_or(false) {
            self.line_array_geometry = (sp, ti);
        } else {
            self.small_speaker_geometry = (sp, ti);
        }
        self.rebuild_stage_sources(0.080, false);
    }

    /// 根据当前箱距，一键计算并对齐使两只音箱主轴精确指向目标听音位（如皇帝位 MP1）。
    pub fn aim_stereo_at_point(&mut self, target_rart: [f64; 3]) {
        let dx = target_rart[0] - self.stage_anchor_rart[0];
        let dy = target_rart[1] - self.stage_anchor_rart[1];
        let forward_dist = (dx * self.stage_fwd_rart[0] + dy * self.stage_fwd_rart[1]).max(1.0);
        let half_sp = self.stereo_spacing_m as f64 * 0.5;
        let ideal_toe_deg = half_sp.atan2(forward_dist).to_degrees().clamp(0.0, 45.0) as f32;
        self.set_stereo_geometry(self.stereo_spacing_m, ideal_toe_deg);
    }

    /// 切换 JBL L100 Classic 经典 Quadrex 网罩样式（纯视觉，零音频重建）。
    pub fn set_grille_style(&mut self, style: GrilleStyle) {
        if self.grille_style == style {
            return;
        }
        self.grille_style = style;
        self.visual_revision = self.visual_revision.wrapping_add(1);
    }

    /// 实时调节线阵列+超低系统的有源分频点、超低增益、高频空气感 PEQ、心形超低模式与吊装高度。
    pub fn set_line_array_dsp(
        &mut self,
        sub_mode: SubCardioidMode,
        crossover_hz: f32,
        sub_trim_db: f32,
        hf_air_db: f32,
        trim_height_m: f32,
    ) {
        let xover = crossover_hz.clamp(55.0, 140.0);
        let trim = sub_trim_db.clamp(-9.0, 12.0);
        let air = hf_air_db.clamp(-6.0, 6.0);
        let height = trim_height_m.clamp(LINE_ARRAY_MIN_TRIM_HEIGHT_M, LINE_ARRAY_MAX_TRIM_HEIGHT_M);
        let changed = self.sub_cardioid_mode != sub_mode
            || (self.crossover_hz - xover).abs() > 0.2
            || (self.sub_trim_db - trim).abs() > 0.05
            || (self.hf_air_db - air).abs() > 0.05
            || (self.array_trim_height_m - height).abs() > 0.01;
        if !changed {
            return;
        }
        self.sub_cardioid_mode = sub_mode;
        self.crossover_hz = xover;
        self.sub_trim_db = trim;
        self.hf_air_db = air;
        self.array_trim_height_m = height;
        self.rebuild_stage_sources(0.080, false);
    }

    fn rebuild_stage_sources(&mut self, crossfade_s: f64, force_tracks: bool) {
        let active_spk = match self.speaker_catalog.get(self.active_speaker_idx) {
            Some(s) => s.clone(),
            None => return,
        };
        let prev_n_src = self.scene.sources.len();
        let dsp_params = LineArrayDspParams {
            sub_mode: self.sub_cardioid_mode,
            crossover_hz: self.crossover_hz,
            sub_trim_db: self.sub_trim_db,
            hf_air_db: self.hf_air_db,
            trim_height_m: self.array_trim_height_m,
        };

        // 若当前为环绕/全景声模板（5.1 / 7.1.4 / 9.1.6），统一经参数化 rigs 单源求值生成声源与支架；
        // 若为 2.0 / 1.0，则同时同步刷新 `self.rigs` 以保持装配编辑器与模板一致。
        let generated_rigs = generate_template_rigs(
            &self.bundle,
            self.fallback_floor_z,
            self.stage_anchor_rart,
            self.stage_fwd_rart,
            self.mp1_target_rart,
            self.layout_mode,
            self.stereo_spacing_m,
            self.toe_in_deg,
            self.base_gain_db + active_spk.visual_kind.relative_preamp_db(),
            active_spk.visual_kind,
            Some(speaker_entry_key(&active_spk)),
        );
        self.rigs = generated_rigs;

        if self.layout_mode.is_surround() {
            self.sync_rigs_to_audio(crossfade_s);
            return;
        }

        let stage = compute_stage_placements(
            &self.bundle,
            self.fallback_floor_z,
            self.stage_anchor_rart,
            self.stage_fwd_rart,
            self.mp1_target_rart,
            self.layout_mode,
            self.stereo_spacing_m,
            self.toe_in_deg,
            self.base_gain_db,
            &active_spk,
            dsp_params,
        );
        let new_n_src = stage.sources.len();
        self.placements = stage.placements;
        self.scene.sources = stage.sources;
        self.source_directivities = stage.directivities;
        self.source_dsp = stage.source_dsp;
        self.last_sub_delay_ms = stage.sub_delay_ms;
        self.visual_revision = self.visual_revision.wrapping_add(1);

        if let Some(s) = &self.session {
            let tracks = if force_tracks || new_n_src != prev_n_src {
                Some(build_tracks_for_stage(
                    self.layout_mode,
                    active_spk.is_line_array_rig(),
                    &self.base_tracks_channels,
                    &self.base_tracks_stereo,
                    &self.base_track_mono,
                ))
            } else {
                None
            };
            let _ = s.request_full_update(SceneUpdateRequest {
                scene: Some(self.scene.clone()),
                directivities: Some(self.source_directivities.clone()),
                source_dsp: Some(self.source_dsp.clone()),
                tracks,
                crossfade_s,
            });
        }
    }

    pub fn force_scene_refresh(&mut self, listener_rart: [f64; 3], crossfade_s: f64) {
        self.scene.listener = listener_rart;
        self.last_committed_listener = listener_rart;
        self.pending_move = false;
        self.last_move_at = Instant::now();
        if let Some(s) = &self.session {
            let _ = s.request_full_update(SceneUpdateRequest {
                scene: Some(self.scene.clone()),
                directivities: Some(self.source_directivities.clone()),
                source_dsp: Some(self.source_dsp.clone()),
                tracks: None,
                crossfade_s,
            });
        }
    }
}

/// 根据当前布局模板与输入音轨声道数构造逐扬声器单声道干声列表：
/// - 若音轨本身为多声道（如 6ch 5.1 / 8ch 7.1 / 12ch 7.1.4 WAV/FLAC），直接按声道序 1:1 送入对应扬声器；
/// - 若音轨为 2ch 立体声且当前处于 5.1 / 7.1.4 布局，仅馈送 `FL ← L`、`FR ← R`，
///   `C / LFE / 环绕 / 高度` 保持静音，以确保与 2.0 立体声模式严格的响度与结像一致（不产生 +4.5 dB 叠加跳变）。
pub fn build_tracks_for_stage(
    layout_mode: SpeakerLayoutMode,
    is_line_array: bool,
    channels: &[TrackAudio],
    stereo: &[TrackAudio; 2],
    mono: &TrackAudio,
) -> Vec<TrackAudio> {
    match layout_mode {
        SpeakerLayoutMode::StereoPair => {
            if is_line_array {
                // 线阵列组：Array L/R 与 Sub L/R 各自承接对应左/右立体声干声，再由前端 LR4 分频器分离高低频
                vec![
                    stereo[0].clone(),
                    stereo[1].clone(),
                    stereo[0].clone(),
                    stereo[1].clone(),
                ]
            } else {
                vec![stereo[0].clone(), stereo[1].clone()]
            }
        }
        SpeakerLayoutMode::MonoCenter => {
            if is_line_array {
                vec![mono.clone(), mono.clone()]
            } else {
                vec![mono.clone()]
            }
        }
        SpeakerLayoutMode::Surround51
        | SpeakerLayoutMode::Atmos714
        | SpeakerLayoutMode::Atmos916 => {
            let n_target = match layout_mode {
                SpeakerLayoutMode::Surround51 => 6,
                SpeakerLayoutMode::Atmos714 => 12,
                SpeakerLayoutMode::Atmos916 => 16,
                _ => unreachable!(),
            };
            let fs = stereo[0].fs.max(mono.fs).max(48_000.0);
            if channels.len() >= n_target {
                channels[..n_target].to_vec()
            } else if channels.len() > 2 {
                let mut out = channels.to_vec();
                out.resize_with(n_target, || TrackAudio::silence(fs));
                out
            } else {
                let mut out = Vec::with_capacity(n_target);
                out.push(stereo[0].clone()); // FL
                out.push(stereo[1].clone()); // FR
                while out.len() < n_target {
                    out.push(TrackAudio::silence(fs));
                }
                out
            }
        }
    }
}

/// 为任意数量（`1..=MAX_LIVE_SOURCES`）的自定义扬声器装配生成音轨列表，确保新增音箱绝不静音。
pub fn build_tracks_for_rig_count(
    n_target: usize,
    layout_mode: SpeakerLayoutMode,
    custom_rigs_active: bool,
    channels: &[TrackAudio],
    stereo: &[TrackAudio; 2],
    mono: &TrackAudio,
) -> Vec<TrackAudio> {
    if n_target == 0 {
        return Vec::new();
    }
    if !custom_rigs_active {
        return build_tracks_for_stage(layout_mode, false, channels, stereo, mono);
    }
    if channels.len() >= n_target {
        return channels[..n_target].to_vec();
    }
    let mut out = Vec::with_capacity(n_target);
    for i in 0..n_target {
        if i < channels.len() {
            out.push(channels[i].clone());
        } else if n_target == 1 {
            out.push(mono.clone());
        } else if i == 0 {
            out.push(stereo[0].clone());
        } else if i == 1 {
            out.push(stereo[1].clone());
        } else {
            out.push(mono.clone());
        }
    }
    out
}

/// 返回音箱目录条目的规范化标识键（供 `rart_project.json` 持久化与恢复）。
pub fn speaker_entry_key(entry: &SpeakerEntry) -> String {
    if let Some(ref p) = entry.canonical_key {
        if let Some(stem) = p
            .file_stem()
            .or_else(|| p.file_name())
            .and_then(|s| s.to_str())
        {
            return stem.to_string();
        }
    }
    if entry.visual_kind == SpeakerVisualKind::OmniSphere {
        "omni".into()
    } else {
        entry.label_en.clone()
    }
}

/// 根据房间 `default_sources` 与实测舞台地板几何推导舞台中心、前向主轴、默认布局、箱距与 Toe-in。
fn derive_stage_config(
    room: &LoadedRoom,
    fallback_floor_z: f64,
) -> ([f64; 3], [f64; 2], SpeakerLayoutMode, f32, f32, f64) {
    let srcs = &room.pack.default_sources;
    let centroid = sources_centroid_rart(srcs).unwrap_or([0.0, 0.0, fallback_floor_z + 1.0]);
    let base_gain_db = srcs.first().map(|s| s.gain_db).unwrap_or(0.0);

    let spawn = room.pack.default_spawn.pos_rart;
    let fx = spawn[0] - centroid[0];
    let fy = spawn[1] - centroid[1];
    let flen = fx.hypot(fy);
    let stage_fwd = if flen > 1e-4 {
        [fx / flen, fy / flen]
    } else {
        [1.0, 0.0]
    };

    if srcs.len() >= 2 {
        let p0 = srcs[0].pos_rart;
        let p1 = srcs[1].pos_rart;
        let spacing = (p1[0] - p0[0])
            .hypot(p1[1] - p0[1])
            .clamp(1.5, 14.0) as f32;
        let aim0 = srcs[0].aim_rart;
        let alen = aim0[0].hypot(aim0[1]);
        let toe_deg = if alen > 1e-6 {
            let dot = ((aim0[0] * stage_fwd[0] + aim0[1] * stage_fwd[1]) / alen).clamp(-1.0, 1.0);
            dot.acos().to_degrees().clamp(0.0, 45.0) as f32
        } else {
            24.0
        };
        (
            centroid,
            stage_fwd,
            SpeakerLayoutMode::StereoPair,
            spacing,
            toe_deg,
            base_gain_db,
        )
    } else {
        (
            centroid,
            stage_fwd,
            SpeakerLayoutMode::MonoCenter,
            9.8,
            30.0,
            base_gain_db,
        )
    }
}

pub struct ComputedStage {
    pub placements: Vec<SpeakerPlacement>,
    pub sources: Vec<Source>,
    pub directivities: Vec<(Directivity, [f64; 3])>,
    pub source_dsp: Vec<SourceDspSpec>,
    pub sub_delay_ms: f64,
}

#[inline]
fn clamp_axis(v: f64, lo: f64, hi: f64) -> f64 {
    if lo <= hi {
        v.clamp(lo, hi)
    } else {
        0.5 * (lo + hi)
    }
}

/// 5.1 / 7.1.4 ITU 环绕声道定义：`[通道名, 方位角 deg (负=左/正=右), 仰角 deg, 是否 LFE, 是否高度声道]`。
const ITU_51_CHANNELS: &[(&str, f64, f64, bool, bool)] = &[
    ("FL", -30.0, 0.0, false, false),
    ("FR", 30.0, 0.0, false, false),
    ("C", 0.0, 0.0, false, false),
    ("LFE", 14.0, 0.0, true, false),
    ("LS", -110.0, 0.0, false, false),
    ("RS", 110.0, 0.0, false, false),
];

const ITU_714_CHANNELS: &[(&str, f64, f64, bool, bool)] = &[
    ("FL", -30.0, 0.0, false, false),
    ("FR", 30.0, 0.0, false, false),
    ("C", 0.0, 0.0, false, false),
    ("LFE", 14.0, 0.0, true, false),
    ("LS", -90.0, 0.0, false, false),
    ("RS", 90.0, 0.0, false, false),
    ("LRS", -140.0, 0.0, false, false),
    ("RRS", 140.0, 0.0, false, false),
    ("TFL", -35.0, 42.0, false, true),
    ("TFR", 35.0, 42.0, false, true),
    ("TRL", -135.0, 42.0, false, true),
    ("TRR", 135.0, 42.0, false, true),
];

/// 根据当前布局、箱距、Toe-in 内拗角与音箱型号，计算每个舞台/房间声源的精确落地位置、声学中心、发射主轴与前端 DSP 链。
#[allow(clippy::too_many_arguments)]
pub fn compute_stage_placements(
    bundle: &Bundle,
    fallback_floor_z: f64,
    stage_anchor_rart: [f64; 3],
    stage_fwd_rart: [f64; 2],
    mp1_target_rart: [f64; 3],
    layout_mode: SpeakerLayoutMode,
    stereo_spacing_m: f32,
    toe_in_deg: f32,
    base_gain_db: f64,
    active_spk: &SpeakerEntry,
    dsp_params: LineArrayDspParams,
) -> ComputedStage {
    let ac_h = active_spk.visual_kind.acoustic_height_m();
    let effective_gain_db = base_gain_db + active_spk.visual_kind.relative_preamp_db();
    let [fx, fy] = stage_fwd_rart;
    let left_dir = [fy, -fx];
    let right_dir = [-fy, fx];

    let mut placements = Vec::new();
    let mut sources = Vec::new();
    let mut directivities = Vec::new();
    let mut source_dsp = Vec::new();
    let mut sub_delay_ms = 0.0f64;

    if layout_mode.is_surround() {
        let specs: Vec<(&str, f64, f64, bool, bool)> = match layout_mode {
            SpeakerLayoutMode::Surround51 => ITU_51_CHANNELS.to_vec(),
            SpeakerLayoutMode::Atmos714 => ITU_714_CHANNELS.to_vec(),
            SpeakerLayoutMode::Atmos916 => ITU_916_RIG_CHANNELS
                .iter()
                .map(|&(id, az, el, lfe, h, _)| (id, az, el, lfe, h))
                .collect(),
            _ => unreachable!(),
        };
        let (lo, hi) = bundle_bbox_rart(bundle);
        // 听者正前方（朝向舞台）为 -stage_fwd；右手 Z-up 下听者右侧 = [l_fwd_y, -l_fwd_x]
        let l_fwd = [-fx, -fy];
        let l_right = [l_fwd[1], -l_fwd[0]];
        let radius = 4.0f64;
        // 5.1 / 7.1.4 环绕地面声道统一采用耳高/支架高度；若当前选定为吊挂线阵组则回退至标准监听高度
        let floor_ac_h = if active_spk.is_line_array_rig() {
            SpeakerVisualKind::GenericMonitor.acoustic_height_m()
        } else {
            ac_h
        };
        let lfe_dir = active_spk
            .sub_std_directivity
            .clone()
            .unwrap_or_else(Directivity::omni);
        let lfe_dsp = SourceDspSpec {
            crossover: CrossoverFilter::Lr4LowPass(120.0),
            peq: Vec::new(),
            gain_db: 0.0,
            delay_ms: 0.0,
            invert_polarity: false,
        };

        for &(ch_id, az_deg, el_deg, is_lfe, is_height) in &specs {
            let az = az_deg.to_radians();
            let el = el_deg.to_radians();
            let r_h = radius * el.cos();
            let dir_x = l_fwd[0] * az.cos() + l_right[0] * az.sin();
            let dir_y = l_fwd[1] * az.cos() + l_right[1] * az.sin();
            let x = clamp_axis(mp1_target_rart[0] + dir_x * r_h, lo[0] + 0.4, hi[0] - 0.4);
            let y = clamp_axis(mp1_target_rart[1] + dir_y * r_h, lo[1] + 0.4, hi[1] - 0.4);

            let (floor_pos, ac_pos, role, spk_dir, dsp) = if is_height {
                let raw_z = mp1_target_rart[2] + radius * el.sin();
                let ac_z = clamp_axis(raw_z, lo[2] + 0.4, hi[2] - 0.35);
                let p = [x, y, ac_z];
                (
                    p,
                    p,
                    SpeakerRole::HeightMonitor,
                    active_spk.directivity.clone(),
                    SourceDspSpec::bypass(),
                )
            } else {
                let fz = floor_z_below(bundle, x, y, mp1_target_rart[2] + 2.5)
                    .unwrap_or(fallback_floor_z)
                    .max(lo[2]);
                if is_lfe {
                    // 对齐 `spawn_compact_sub_children` 箱体几何中心高度（0.276 m）
                    let ac_z = clamp_axis(fz + 0.28, lo[2] + 0.4, hi[2] - 0.35);
                    (
                        [x, y, fz],
                        [x, y, ac_z],
                        SpeakerRole::CompactSubwoofer,
                        lfe_dir.clone(),
                        lfe_dsp.clone(),
                    )
                } else {
                    let ac_z = clamp_axis(fz + floor_ac_h, lo[2] + 0.4, hi[2] - 0.35);
                    (
                        [x, y, fz],
                        [x, y, ac_z],
                        SpeakerRole::FullRange,
                        active_spk.directivity.clone(),
                        SourceDspSpec::bypass(),
                    )
                }
            };

            let dx = mp1_target_rart[0] - ac_pos[0];
            let dy = mp1_target_rart[1] - ac_pos[1];
            let dz = mp1_target_rart[2] - ac_pos[2];
            let dlen = (dx * dx + dy * dy + dz * dz).sqrt();
            let aim3 = if dlen > 1e-9 {
                [dx / dlen, dy / dlen, dz / dlen]
            } else {
                [fx, fy, 0.0]
            };

            placements.push(SpeakerPlacement {
                id: ch_id.to_string(),
                role,
                floor_pos_rart: floor_pos,
                acoustic_pos_rart: ac_pos,
                aim_rart: aim3,
            });
            sources.push(Source {
                name: ch_id.to_string(),
                pos: ac_pos,
                gain_db: effective_gain_db,
            });
            directivities.push((spk_dir, aim3));
            source_dsp.push(dsp);
        }

        return ComputedStage {
            placements,
            sources,
            directivities,
            source_dsp,
            sub_delay_ms: 0.0,
        };
    }

    // 构造基础舞台位置列表（单声道 1 处，立体声左/右 2 处）
    let sites: Vec<(&str, f64, f64, [f64; 2])> = match layout_mode {
        SpeakerLayoutMode::MonoCenter => {
            vec![("center", stage_anchor_rart[0], stage_anchor_rart[1], [fx, fy])]
        }
        SpeakerLayoutMode::StereoPair => {
            let half = stereo_spacing_m as f64 * 0.5;
            let toe = (toe_in_deg as f64).to_radians();
            let (ct, st) = (toe.cos(), toe.sin());
            let lx = stage_anchor_rart[0] + left_dir[0] * half;
            let ly = stage_anchor_rart[1] + left_dir[1] * half;
            let aim_l = [fx * ct + right_dir[0] * st, fy * ct + right_dir[1] * st];
            let rx = stage_anchor_rart[0] + right_dir[0] * half;
            let ry = stage_anchor_rart[1] + right_dir[1] * half;
            let aim_r = [fx * ct + left_dir[0] * st, fy * ct + left_dir[1] * st];
            vec![("left", lx, ly, aim_l), ("right", rx, ry, aim_r)]
        }
        SpeakerLayoutMode::Surround51
        | SpeakerLayoutMode::Atmos714
        | SpeakerLayoutMode::Atmos916 => unreachable!(),
    };

    if active_spk.is_line_array_rig() {
        // ── 完整舞台线阵组：上方吊挂 6×VTX A8 弯曲线阵（LR4 HPF + 高频空气感 PEQ）
        //    + 下方舞台落地 2×VTX B18 超低堆叠（LR4 LPF + 自动声程时间对齐延迟）
        let sub_dir = match dsp_params.sub_mode {
            SubCardioidMode::Cardioid => active_spk
                .sub_cardioid_directivity
                .as_ref()
                .or(active_spk.sub_std_directivity.as_ref())
                .unwrap_or(&active_spk.directivity),
            SubCardioidMode::Standard => active_spk
                .sub_std_directivity
                .as_ref()
                .unwrap_or(&active_spk.directivity),
        };
        let xover_hz = dsp_params.crossover_hz as f64;
        let top_dsp = SourceDspSpec {
            crossover: CrossoverFilter::Lr4HighPass(xover_hz),
            peq: if dsp_params.hf_air_db.abs() > 0.05 {
                vec![PeqBand {
                    kind: PeqKind::HighShelf,
                    freq_hz: 4000.0,
                    q: 0.707,
                    gain_db: dsp_params.hf_air_db as f64,
                }]
            } else {
                Vec::new()
            },
            gain_db: 0.0,
            delay_ms: 0.0,
            invert_polarity: false,
        };
        // 1) 上方吊挂线阵（按实时吊装高度定位，俯角 -11° 将主瓣精确束射至观众席）
        let array_ac_h = (dsp_params.trim_height_m as f64)
            .clamp(LINE_ARRAY_MIN_TRIM_HEIGHT_M as f64, LINE_ARRAY_MAX_TRIM_HEIGHT_M as f64);
        let array_pitch_rad = (-11.0f64).to_radians();
        let (cp, sp) = (array_pitch_rad.cos(), array_pitch_rad.sin());
        let mut floor_zs = Vec::with_capacity(sites.len());
        let mut array_positions = Vec::with_capacity(sites.len());

        for &(tag, x, y, aim2) in &sites {
            let fz = floor_z_below(bundle, x, y, stage_anchor_rart[2] + 1.5)
                .unwrap_or(fallback_floor_z);
            floor_zs.push(fz);
            let ac_pos = [x, y, fz + array_ac_h];
            array_positions.push(ac_pos);
            let aim3 = [aim2[0] * cp, aim2[1] * cp, sp];
            let id = format!("array_{tag}");
            placements.push(SpeakerPlacement {
                id: id.clone(),
                role: SpeakerRole::LineArrayTop,
                floor_pos_rart: [x, y, fz],
                acoustic_pos_rart: ac_pos,
                aim_rart: aim3,
            });
            sources.push(Source {
                name: id,
                pos: ac_pos,
                gain_db: effective_gain_db,
            });
            directivities.push((active_spk.directivity.clone(), aim3));
            source_dsp.push(top_dsp.clone());
        }

        // 2) 舞台落地超低（紧贴线阵正下方，按至皇帝位 MP1 的声程差自动施加毫秒级相位对齐延迟）
        for (i, &(tag, x, y, aim2)) in sites.iter().enumerate() {
            let fz = floor_zs[i];
            let sub_pos = [x, y, fz + 0.56];
            let d_arr = dist3(array_positions[i], mp1_target_rart);
            let d_sub = dist3(sub_pos, mp1_target_rart);
            let delay_ms = ((d_arr - d_sub) / 343.0 * 1000.0).clamp(0.0, 20.0);
            if i == 0 {
                sub_delay_ms = delay_ms;
            }
            let aim3 = [aim2[0], aim2[1], 0.0];
            let id = format!("sub_{tag}");
            placements.push(SpeakerPlacement {
                id: id.clone(),
                role: SpeakerRole::SubwooferStack,
                floor_pos_rart: [x, y, fz],
                acoustic_pos_rart: sub_pos,
                aim_rart: aim3,
            });
            sources.push(Source {
                name: id,
                pos: sub_pos,
                gain_db: effective_gain_db,
            });
            directivities.push((sub_dir.clone(), aim3));
            source_dsp.push(SourceDspSpec {
                crossover: CrossoverFilter::Lr4LowPass(xover_hz),
                peq: Vec::new(),
                gain_db: dsp_params.sub_trim_db as f64,
                delay_ms,
                invert_polarity: false,
            });
        }
    } else {
        for &(tag, x, y, aim2) in &sites {
            let fz = floor_z_below(bundle, x, y, stage_anchor_rart[2] + 1.5)
                .unwrap_or(fallback_floor_z);
            let ac_pos = [x, y, fz + ac_h];
            let aim3 = [aim2[0], aim2[1], 0.0];
            let id = format!("stage_{tag}");
            placements.push(SpeakerPlacement {
                id: id.clone(),
                role: SpeakerRole::FullRange,
                floor_pos_rart: [x, y, fz],
                acoustic_pos_rart: ac_pos,
                aim_rart: aim3,
            });
            sources.push(Source {
                name: id,
                pos: ac_pos,
                gain_db: effective_gain_db,
            });
            directivities.push((active_spk.directivity.clone(), aim3));
            source_dsp.push(SourceDspSpec::bypass());
        }
    }

    ComputedStage {
        placements,
        sources,
        directivities,
        source_dsp,
        sub_delay_ms,
    }
}

fn format_speaker_labels(raw_name: &str) -> (String, String) {
    match raw_name.to_ascii_lowercase().as_str() {
        "jbl_l100_classic_mkii" => (
            "JBL L100 Classic MKII".into(),
            "JBL L100 Classic MKII".into(),
        ),
        "jbl_4367" => ("JBL 4367 (15\"+D2)".into(), "JBL 4367 (15\"+D2)".into()),
        "jbl_vtx_a8_b18_array" => (
            "JBL VTX A8×6 + B18×2 Array".into(),
            "JBL VTX A8×6 + B18×2 线阵".into(),
        ),
        _ => {
            let nice = raw_name
                .replace(['_', '-'], " ")
                .split_whitespace()
                .map(|w| {
                    let mut ch = w.chars();
                    match ch.next() {
                        Some(c) => c.to_uppercase().collect::<String>() + ch.as_str(),
                        None => String::new(),
                    }
                })
                .collect::<Vec<_>>()
                .join(" ");
            (nice.clone(), nice)
        }
    }
}

fn canonical_opt(p: &Path) -> Option<PathBuf> {
    std::fs::canonicalize(p).ok()
}

fn find_optional_glb(path: &Path) -> Option<PathBuf> {
    let dir = if path.is_dir() {
        path
    } else {
        path.parent()?
    };
    let candidate = dir.join("model.glb");
    if candidate.exists() {
        Some(candidate)
    } else {
        None
    }
}

fn load_optional_sub_directivities(path: &Path) -> (Option<Directivity>, Option<Directivity>) {
    if !path.is_dir() {
        return (None, None);
    }
    let std_p = path.join("sub_standard.json");
    let card_p = path.join("sub_cardioid.json");
    let std_d = std_p.exists().then(|| Directivity::from_path(&std_p).ok()).flatten();
    let card_d = card_p.exists().then(|| Directivity::from_path(&card_p).ok()).flatten();
    (std_d, card_d)
}

fn load_speaker_entry_from_path(path: &Path) -> Result<SpeakerEntry, String> {
    let dir = if path.is_dir() && path.join("directivity.json").exists() {
        Directivity::from_path(&path.join("directivity.json"))?
    } else {
        Directivity::from_path(path)?
    };
    let stem = path
        .file_stem()
        .or_else(|| path.file_name())
        .and_then(|s| s.to_str())
        .unwrap_or(&dir.source);
    let (sub_std, sub_card) = load_optional_sub_directivities(path);
    let di_db = dir.directivity_index_db();
    let (label_en, label_zh) = format_speaker_labels(stem);
    Ok(SpeakerEntry {
        label_en,
        label_zh,
        canonical_key: canonical_opt(path),
        visual_kind: SpeakerVisualKind::from_name_hint(stem),
        model_glb: find_optional_glb(path),
        sub_std_directivity: sub_std,
        sub_cardioid_directivity: sub_card,
        directivity: dir,
        di_db,
    })
}

fn resolve_directivity_spec(room: &LoadedRoom, raw: &str) -> Result<SpeakerEntry, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("omni") {
        let omni = Directivity::omni();
        return Ok(SpeakerEntry {
            label_en: "Omni (Sphere Q=1)".into(),
            label_zh: "Omni (全向球 Q=1)".into(),
            canonical_key: None,
            di_db: omni.directivity_index_db(),
            directivity: omni,
            visual_kind: SpeakerVisualKind::OmniSphere,
            model_glb: None,
            sub_std_directivity: None,
            sub_cardioid_directivity: None,
        });
    }
    let rel_room = RoomPack::resolve_path(&room.base_dir, trimmed);
    let manifest_speakers = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("assets/speakers")
        .join(trimmed);
    let cwd_path = PathBuf::from(trimmed);
    let chosen = [rel_room, manifest_speakers, cwd_path]
        .into_iter()
        .find(|p| p.exists())
        .ok_or_else(|| format!("未找到音箱指向性文件/目录: {trimmed}"))?;
    load_speaker_entry_from_path(&chosen)
}

fn discover_speaker_dir(dir_path: &Path, catalog: &mut Vec<SpeakerEntry>) {
    let Ok(rd) = std::fs::read_dir(dir_path) else {
        return;
    };
    let mut entries: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|x| x.path())).collect();
    entries.sort();
    for path in entries {
        let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if fname.starts_with('.')
            || fname.eq_ignore_ascii_case("README.md")
            || fname.eq_ignore_ascii_case("README.txt")
        {
            continue;
        }
        let canon = canonical_opt(&path);
        if canon.is_some() && catalog.iter().any(|e| e.canonical_key == canon) {
            continue;
        }
        match load_speaker_entry_from_path(&path) {
            Ok(entry) => catalog.push(entry),
            Err(e) => {
                eprintln!("[rart-ar speakers] 跳过 {}: {e}", path.display());
            }
        }
    }
}

fn build_speaker_catalog(
    room: &LoadedRoom,
    speaker_override: Option<&Path>,
) -> (Vec<SpeakerEntry>, usize) {
    let omni = Directivity::omni();
    let mut catalog = vec![SpeakerEntry {
        label_en: "Omni (Sphere Q=1)".into(),
        label_zh: "Omni (全向球 Q=1)".into(),
        canonical_key: None,
        di_db: omni.directivity_index_db(),
        directivity: omni,
        visual_kind: SpeakerVisualKind::OmniSphere,
        model_glb: None,
        sub_std_directivity: None,
        sub_cardioid_directivity: None,
    }];

    let cwd_speakers = PathBuf::from("assets/speakers");
    let manifest_speakers = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("assets/speakers");
    discover_speaker_dir(&cwd_speakers, &mut catalog);
    discover_speaker_dir(&manifest_speakers, &mut catalog);

    let spec = if let Some(p) = speaker_override {
        p.to_string_lossy().into_owned()
    } else {
        room.pack
            .default_sources
            .first()
            .map(|s| s.directivity.clone())
            .unwrap_or_else(|| "omni".into())
    };

    let active_idx = match resolve_directivity_spec(room, &spec) {
        Ok(entry) => {
            if let Some(ref c) = entry.canonical_key {
                if let Some(pos) = catalog.iter().position(|e| e.canonical_key.as_ref() == Some(c)) {
                    pos
                } else {
                    let pos = catalog.len();
                    catalog.push(entry);
                    pos
                }
            } else {
                0
            }
        }
        Err(e) => {
            eprintln!("[rart-ar speakers] 默认指向性 `{spec}` 加载失败（回退 omni）: {e}");
            0
        }
    };

    (catalog, active_idx)
}

#[allow(clippy::too_many_arguments)]
fn start_session_inner(
    room: &LoadedRoom,
    scene: &Scene,
    source_directivities: &[(Directivity, [f64; 3])],
    source_dsp: &[SourceDspSpec],
    tracks: Vec<TrackAudio>,
    hrtf_path: Option<&Path>,
    device_name: Option<String>,
    gain_db: f32,
) -> Result<SpatialSession, String> {
    let hrtf_file = resolve_hrtf_path(hrtf_path)?;
    let hrtf_bytes = std::fs::read(&hrtf_file)
        .map_err(|e| format!("读取 HRTF 文件 {} 失败: {e}", hrtf_file.display()))?;
    let hrtf = Arc::new(
        Map::parse(&hrtf_bytes)
            .map_err(|e| format!("解析 HRTF 文件 {} 失败: {e}", hrtf_file.display()))?,
    );

    let init_yaw_deg = room
        .pack
        .seats
        .first()
        .map(|s| s.facing_yaw_deg)
        .unwrap_or(room.pack.default_spawn.yaw_deg);
    let init_q = rart_core::pose::math::Quat::from_ypr_deg(init_yaw_deg, 0.0, 0.0);
    let gain_lin = 10.0f32.powf(clamp_master_gain_db(gain_db) / 20.0);

    let session = SpatialSession::start(SpatialSessionConfig {
        device_name,
        bundle: Arc::clone(&room.bundle),
        hrtf,
        initial_scene: scene.clone(),
        source_directivities: source_directivities.to_vec(),
        source_dsp: source_dsp.to_vec(),
        tracks,
        block: 128,
        realtime: RealtimeConfig {
            pose_buffer_us: 3000,
            max_turn_dps: 800.0,
            initial_pose: init_q,
            gain: gain_lin,
            looping: true,
            tail_drain_s: 2.0,
        },
        driver: PoseDriver::External,
    })?;
    session.set_external_pose(init_q);
    session.set_listener_position(scene.listener);
    Ok(session)
}

fn resolve_hrtf_path(explicit: Option<&Path>) -> Result<PathBuf, String> {
    if let Some(p) = explicit {
        if p.exists() {
            return Ok(p.to_path_buf());
        }
        return Err(format!("指定的 HRTF 文件不存在: {}", p.display()));
    }
    let candidates = [
        PathBuf::from("assets/sadie2_d1_az30_el15.sahrf"),
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../rart-showcase/web/assets/sadie2_d1_az30_el15.sahrf"),
    ];
    for c in candidates {
        if c.exists() {
            return Ok(c);
        }
    }
    Err("未找到默认 HRTF 文件，请通过 --hrtf <file.sahrf> 指定".into())
}

fn format_track_labels(path: &Path) -> (String, String) {
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("audio");
    let low = stem.to_ascii_lowercase();
    if low.contains("string_quartet") || low.contains("beethoven") {
        (
            "String Quartet · Beethoven Op.18 No.6 (HF)".into(),
            "弦乐四重奏 · 贝多芬 Op.18 No.6 (高频)".into(),
        )
    } else if low.contains("protofunk") || low.contains("pop_rock") {
        (
            "Pop-Rock Groove · Protofunk (LF)".into(),
            "流行摇滚律动 · Protofunk (低频)".into(),
        )
    } else {
        let fname = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(stem)
            .to_string();
        (fname.clone(), fname)
    }
}

/// 原生加载 `.flac`（`claxon` 无损解码，支持 1..=12 ch）或 `.wav`（支持多声道）干声文件。
pub fn load_track_entry_from_path(path: &Path) -> Result<TrackEntry, String> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let (label_en, label_zh) = format_track_labels(path);

    let (fs, channels, stereo, mono) = if ext == "flac" {
        let mut reader = claxon::FlacReader::open(path)
            .map_err(|e| format!("打开 FLAC {} 失败: {e}", path.display()))?;
        let info = reader.streaminfo();
        let fs = info.sample_rate as f64;
        let ch = info.channels as usize;
        if ch == 0 {
            return Err(format!("FLAC {} 声道数为 0", path.display()));
        }
        let keep_ch = ch.min(MAX_LIVE_SOURCES);
        let bits = info.bits_per_sample.clamp(8, 32);
        let scale = 1.0f32 / ((1u64 << (bits - 1)) as f32);
        let est_frames = info.samples.unwrap_or(0) as usize;
        let mut ch_pcm: Vec<Vec<f32>> = (0..keep_ch)
            .map(|_| Vec::with_capacity(est_frames))
            .collect();
        let mut mono_pcm = Vec::with_capacity(est_frames);
        let mut frame_buf = Vec::with_capacity(ch);

        for sample_res in reader.samples() {
            let s = sample_res.map_err(|e| format!("解码 FLAC {} 失败: {e}", path.display()))?;
            frame_buf.push((s as f32) * scale);
            if frame_buf.len() == ch {
                for c in 0..keep_ch {
                    ch_pcm[c].push(frame_buf[c]);
                }
                if ch >= 2 {
                    mono_pcm.push(0.5 * (frame_buf[0] + frame_buf[1]));
                } else {
                    mono_pcm.push(frame_buf[0]);
                }
                frame_buf.clear();
            }
        }
        let tracks_all: Vec<TrackAudio> = ch_pcm
            .into_iter()
            .map(|v| TrackAudio::new(v, fs))
            .collect();
        let stereo = if tracks_all.len() >= 2 {
            [tracks_all[0].clone(), tracks_all[1].clone()]
        } else {
            let d = std::f32::consts::FRAC_1_SQRT_2;
            let dual: Vec<f32> = mono_pcm.iter().map(|&v| v * d).collect();
            [TrackAudio::new(dual.clone(), fs), TrackAudio::new(dual, fs)]
        };
        (fs, tracks_all, stereo, TrackAudio::new(mono_pcm, fs))
    } else {
        let bytes = std::fs::read(path)
            .map_err(|e| format!("读取干声 WAV {} 失败: {e}", path.display()))?;
        let wav = rart_spatial::wav::read_wav(&bytes)
            .map_err(|e| format!("解析干声 WAV {} 失败: {e}", path.display()))?;
        let fs = wav.fs;
        let mono_pcm = wav.mono();
        let tracks_all: Vec<TrackAudio> = wav
            .channels
            .iter()
            .take(MAX_LIVE_SOURCES)
            .map(|v| TrackAudio::new(v.clone(), fs))
            .collect();
        let stereo = if tracks_all.len() >= 2 {
            [tracks_all[0].clone(), tracks_all[1].clone()]
        } else {
            let scale = std::f32::consts::FRAC_1_SQRT_2;
            let dual: Vec<f32> = mono_pcm.iter().map(|&v| v * scale).collect();
            [TrackAudio::new(dual.clone(), fs), TrackAudio::new(dual, fs)]
        };
        (fs, tracks_all, stereo, TrackAudio::new(mono_pcm, fs))
    };

    if fs <= 0.0 || mono.samples.is_empty() {
        return Err(format!("干声文件 {} 无有效音频样本", path.display()));
    }

    Ok(TrackEntry {
        label_en,
        label_zh,
        canonical_key: canonical_opt(path),
        channels,
        stereo,
        mono,
    })
}

fn discover_audio_dir(dir_path: &Path, catalog: &mut Vec<TrackEntry>) {
    let Ok(rd) = std::fs::read_dir(dir_path) else {
        return;
    };
    let mut paths: Vec<PathBuf> = rd
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| {
            p.is_file()
                && matches!(
                    p.extension()
                        .and_then(|s| s.to_str())
                        .map(|s| s.to_ascii_lowercase())
                        .as_deref(),
                    Some("flac" | "wav")
                )
        })
        .collect();
    // 优先将弦乐四重奏排在首位，流行摇滚排在次位，其余按文件名排序
    paths.sort_by_key(|p| {
        let name = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let rank = if name.contains("string_quartet") || name.contains("beethoven") {
            0
        } else if name.contains("pop_rock") || name.contains("protofunk") {
            1
        } else {
            2
        };
        (rank, name)
    });

    for path in paths {
        let canon = canonical_opt(&path);
        if canon.is_some() && catalog.iter().any(|t| t.canonical_key == canon) {
            continue;
        }
        match load_track_entry_from_path(&path) {
            Ok(entry) => catalog.push(entry),
            Err(e) => eprintln!("[rart-ar audio] 跳过曲目 {}: {e}", path.display()),
        }
    }
}

fn build_track_catalog(
    room: &LoadedRoom,
    audio_override: Option<&Path>,
) -> (Vec<TrackEntry>, usize) {
    let mut catalog = Vec::new();
    discover_audio_dir(Path::new("assets/audio"), &mut catalog);
    discover_audio_dir(
        &PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("assets/audio"),
        &mut catalog,
    );

    let preferred_path = audio_override.map(Path::to_path_buf).or_else(|| {
        room.pack
            .default_sources
            .first()
            .and_then(|s| s.audio_file.as_deref())
            .map(|rel| RoomPack::resolve_path(&room.base_dir, rel))
            .filter(|p| p.exists())
    });

    let active_idx = if let Some(ref p) = preferred_path {
        let canon = canonical_opt(p);
        if let Some(pos) = canon
            .as_ref()
            .and_then(|c| catalog.iter().position(|t| t.canonical_key.as_ref() == Some(c)))
        {
            pos
        } else {
            match load_track_entry_from_path(p) {
                Ok(entry) => {
                    let pos = catalog.len();
                    catalog.push(entry);
                    pos
                }
                Err(e) => {
                    eprintln!("[rart-ar audio] 加载指定干声 {} 失败: {e}", p.display());
                    0
                }
            }
        }
    } else {
        0
    };

    if catalog.is_empty() {
        let fs = 48_000.0;
        let (l, r, m) = synth_test_stereo_arpeggio(fs, 4.0);
        let stereo = [TrackAudio::new(l, fs), TrackAudio::new(r, fs)];
        catalog.push(TrackEntry {
            label_en: "Built-in Stereo Test Pluck (48 kHz)".into(),
            label_zh: "内置立体声测试拨弦 (48 kHz)".into(),
            canonical_key: None,
            channels: vec![stereo[0].clone(), stereo[1].clone()],
            stereo,
            mono: TrackAudio::new(m, fs),
        });
        return (catalog, 0);
    }

    let idx = active_idx.min(catalog.len() - 1);
    (catalog, idx)
}

fn synth_test_stereo_arpeggio(fs: f64, dur_s: f64) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let n = (fs * dur_s).round() as usize;
    let mut left = vec![0.0f32; n];
    let mut right = vec![0.0f32; n];
    let mut mono = vec![0.0f32; n];
    let notes = [
        (261.63f64, 0.80f32, 0.35f32),
        (329.63, 0.35, 0.80),
        (392.00, 0.72, 0.50),
        (523.25, 0.50, 0.72),
        (392.00, 0.75, 0.45),
        (329.63, 0.45, 0.75),
        (293.66, 0.82, 0.38),
        (392.00, 0.62, 0.62),
    ];
    let step_s = dur_s / notes.len() as f64;
    for (idx, &(f0, gl, gr)) in notes.iter().enumerate() {
        let start = (idx as f64 * step_s * fs) as usize;
        let len = (0.45 * fs) as usize;
        for k in 0..len {
            let pos = start + k;
            if pos >= n {
                break;
            }
            let t = k as f64 / fs;
            let env = (t / 0.006).min(1.0) * (-t / 0.14).exp();
            let s = (2.0 * std::f64::consts::PI * f0 * t).sin()
                + 0.45 * (2.0 * std::f64::consts::PI * 2.0 * f0 * t).sin()
                + 0.20 * (2.0 * std::f64::consts::PI * 3.0 * f0 * t).sin();
            let val = (0.22 * env * s) as f32;
            left[pos] += val * gl;
            right[pos] += val * gr;
            mono[pos] += val * 0.5 * (gl + gr);
        }
    }
    (left, right, mono)
}

/// 三段式连续漫游音频同步（`PLAN25 Phase 1.5`）。
pub fn sync_audio_system(
    keys: Res<ButtonInput<KeyCode>>,
    mut contexts: EguiContexts,
    player: Res<PlayerState>,
    mut audio: NonSendMut<AudioBridge>,
) {
    let egui_wants_kb = contexts
        .ctx_mut()
        .map(|c| c.egui_wants_keyboard_input())
        .unwrap_or(false);
    if !egui_wants_kb && keys.just_pressed(KeyCode::Space) {
        let next = !audio.playing;
        audio.set_playing(next);
    }

    let hw_tracker_active = audio.is_hardware_tracker_active();
    let hw_tracker_live = audio.is_hardware_tracker_live();
    let base_yaw_deg = player.yaw_rad.to_degrees() as f64;
    let mut new_ref_yaw: Option<f64> = None;

    let xrun_log: Option<(u64, String)> = if let Some(session) = &audio.session {
        if hw_tracker_active && (base_yaw_deg - audio.last_tracker_ref_yaw_deg).abs() > 0.05 {
            if let Some(h) = session.tracker_handle() {
                let _ = h.set_reference_yaw_deg(base_yaw_deg);
            }
            new_ref_yaw = Some(base_yaw_deg);
        }
        if !hw_tracker_live {
            // 鼠标模式或头追等待/断流回退期：由当前相机姿态驱动外部位姿，绝不锁死画面或视角
            session.set_external_pose(player.head_quat_rart);
        }
        session.set_listener_position(player.eye_pos_rart);

        // 实时虚拟音频输入 VU 峰值平滑缓释
        if let Some(in_st) = session.live_input_stats() {
            if in_st.is_active() {
                in_st.decay_channel_peaks(0.92);
            }
        }

        // 非实时主线程周期遥测：一旦发生 Xrun 立即打印详细定位日志，避免在音频线程做任何 I/O
        let st = session.stats();
        let xruns = st.xruns.load(std::sync::atomic::Ordering::Relaxed);
        if xruns > audio.last_logged_xruns
            && audio.last_perf_log_at.elapsed() >= Duration::from_millis(500)
        {
            let delta = xruns - audio.last_logged_xruns;
            let msg = format!(
                "[rart-ar RT XRUN +{delta} total={xruns}] dev={:.0}Hz dsp={:.0}Hz src={} | cb avg={}µs last={}µs max={}µs budget={}µs ({:.1}% CPU) | rebuild={:.2}ms swaps={}",
                session.device_fs(),
                session.engine_fs(),
                audio.scene.sources.len(),
                st.avg_callback_us(),
                st.last_callback_us.load(std::sync::atomic::Ordering::Relaxed),
                st.max_callback_us.load(std::sync::atomic::Ordering::Relaxed),
                st.last_budget_us.load(std::sync::atomic::Ordering::Relaxed),
                st.avg_cpu_load_pct(),
                session.last_rebuild_ms(),
                st.swaps_completed.load(std::sync::atomic::Ordering::Relaxed),
            );
            Some((xruns, msg))
        } else {
            None
        }
    } else {
        None
    };
    if let Some(ry) = new_ref_yaw {
        audio.last_tracker_ref_yaw_deg = ry;
    }
    if let Some((xruns, msg)) = xrun_log {
        audio.last_logged_xruns = xruns;
        audio.last_perf_log_at = Instant::now();
        eprintln!("{msg}");
    }

    if player.seat_just_changed {
        audio.force_scene_refresh(player.eye_pos_rart, 0.100);
        return;
    }

    let d = dist3(player.eye_pos_rart, audio.last_committed_listener);
    if d > 0.18 {
        if !audio.pending_move {
            audio.pending_move = true;
            if audio.last_move_at.elapsed() >= Duration::from_millis(80) {
                audio.force_scene_refresh(player.eye_pos_rart, 0.120);
            }
        } else if audio.last_move_at.elapsed() >= Duration::from_millis(80) {
            audio.force_scene_refresh(player.eye_pos_rart, 0.120);
        }
    } else {
        audio.pending_move = false;
    }
}

fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cr4_stage_stereo_placement_keeps_exact_spacing_and_aims_at_mp1() {
        let pack_path =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("rooms/cr4_auditorium/room_pack.json");
        let Ok(room) = LoadedRoom::load_pack(&pack_path) else {
            return;
        };
        let (lo, _) = bundle_bbox_rart(&room.bundle);
        let (anchor, fwd, mode, spacing, toe_deg, gain_db) = derive_stage_config(&room, lo[2]);
        assert_eq!(mode, SpeakerLayoutMode::StereoPair);
        assert!(
            (fwd[0].hypot(fwd[1]) - 1.0).abs() < 1e-9,
            "stage_fwd 必须是单位向量，实测 {fwd:?}"
        );
        assert!(
            (spacing - 9.8).abs() < 0.05,
            "CR4 默认箱距应为 ~9.8 m (0.7× 主舞台宽)，实测 {spacing:.3} m"
        );

        let spk = SpeakerEntry {
            label_en: "JBL L100 Classic MKII".into(),
            label_zh: "JBL L100 Classic MKII".into(),
            canonical_key: None,
            directivity: Directivity::omni(),
            di_db: [0.0; 6],
            visual_kind: SpeakerVisualKind::JblL100ClassicMkii,
            model_glb: None,
            sub_std_directivity: None,
            sub_cardioid_directivity: None,
        };
        let stage = compute_stage_placements(
            &room.bundle,
            lo[2],
            anchor,
            fwd,
            [8.5, 0.0, 1.011],
            mode,
            spacing,
            toe_deg,
            gain_db,
            &spk,
            LineArrayDspParams::default(),
        );
        assert_eq!(stage.placements.len(), 2);
        let actual_spacing = (stage.placements[1].floor_pos_rart[0] - stage.placements[0].floor_pos_rart[0])
            .hypot(stage.placements[1].floor_pos_rart[1] - stage.placements[0].floor_pos_rart[1]);
        assert!(
            (actual_spacing - 9.8).abs() < 0.05,
            "左右音箱实际间距必须精确等于 9.8 m，实测 {actual_spacing:.3} m"
        );
        for (i, pl) in stage.placements.iter().enumerate() {
            assert!(
                pl.floor_pos_rart[2].abs() < 0.03,
                "第 {i} 只音箱应稳稳落在 z≈0 舞台平面上，实测 z={:.3}",
                pl.floor_pos_rart[2]
            );
            let a = stage.directivities[i].1;
            assert!((a[0].hypot(a[1]) - 1.0).abs() < 1e-6);
            let t = (8.5 - pl.floor_pos_rart[0]) / a[0];
            let y_at_mp1 = pl.floor_pos_rart[1] + t * a[1];
            assert!(
                y_at_mp1.abs() < 0.05,
                "第 {i} 只音箱主轴在 MP1 (x=8.5) 处偏移过大: y={y_at_mp1:+.3} m"
            );
        }
    }

    #[test]
    fn vtx_a8_b18_line_array_builds_4_sources_with_lr4_crossover_and_sub_delay() {
        let pack_path =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("rooms/cr4_auditorium/room_pack.json");
        let vtx_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("assets/speakers/jbl_vtx_a8_b18_array");
        let Ok(room) = LoadedRoom::load_pack(&pack_path) else {
            return;
        };
        let spk = load_speaker_entry_from_path(&vtx_dir).expect("加载 VTX A8+B18 线阵资产");
        assert!(spk.is_line_array_rig(), "VTX A8+B18 应识别为线阵+超低组合系统");
        assert!(spk.di_db[3] > 11.0 && spk.di_db[5] > 14.0, "6×A8 线阵 DI 应 >11 dB: {:?}", spk.di_db);

        let (lo, _) = bundle_bbox_rart(&room.bundle);
        let (anchor, fwd, mode, spacing, toe_deg, gain_db) = derive_stage_config(&room, lo[2]);
        let stage = compute_stage_placements(
            &room.bundle,
            lo[2],
            anchor,
            fwd,
            [8.5, 0.0, 1.011],
            mode,
            spacing,
            toe_deg,
            gain_db,
            &spk,
            LineArrayDspParams::default(),
        );
        assert_eq!(stage.sources.len(), 4, "立体声线阵+超低应生成 4 路声源 (Array L/R + Sub L/R)");
        assert_eq!(stage.placements[0].role, SpeakerRole::LineArrayTop);
        assert_eq!(stage.placements[2].role, SpeakerRole::SubwooferStack);
        assert!(matches!(stage.source_dsp[0].crossover, CrossoverFilter::Lr4HighPass(_)));
        assert!(matches!(stage.source_dsp[2].crossover, CrossoverFilter::Lr4LowPass(_)));
        assert!(
            stage.sub_delay_ms > 0.3 && stage.sub_delay_ms < 2.0,
            "吊挂线阵与落地超低在 MP1 的声程对齐延迟应在 0.3..2.0 ms，实测 {:.3} ms",
            stage.sub_delay_ms
        );

        // 验证 CR4 默认启动即选中舞台线阵组，且线阵默认 13.5m / 6° / 最低吊装高度 3.25m；
        // 切换小箱子自动回到 9.8m / 30°，升高吊装高度同步抬升声学中心与超低延迟。
        let mut bridge = AudioBridge::start(&room, None, None, None, None, -6.0, true);
        assert!(
            bridge.active_speaker().unwrap().is_line_array_rig(),
            "CR4 默认应启用舞台线阵列音响组"
        );
        assert!((bridge.stereo_spacing_m - 13.5).abs() < 1e-3);
        assert!((bridge.toe_in_deg - 6.0).abs() < 1e-2);
        assert!((bridge.array_trim_height_m - LINE_ARRAY_MIN_TRIM_HEIGHT_M).abs() < 1e-3);
        let delay_low = bridge.last_sub_delay_ms;
        let z_low = bridge.placements[0].acoustic_pos_rart[2];
        assert!(
            bridge.placements[0].floor_pos_rart[2].abs() < 0.05,
            "13.5m 线阵底座仍应稳落舞台平面 z≈0，实测 {:.3}",
            bridge.placements[0].floor_pos_rart[2]
        );

        bridge.set_line_array_dsp(
            bridge.sub_cardioid_mode,
            bridge.crossover_hz,
            bridge.sub_trim_db,
            bridge.hf_air_db,
            6.0,
        );
        assert!((bridge.array_trim_height_m - 6.0).abs() < 1e-3);
        let z_high = bridge.placements[0].acoustic_pos_rart[2];
        assert!(
            (z_high - z_low - (6.0 - LINE_ARRAY_MIN_TRIM_HEIGHT_M) as f64).abs() < 0.02,
            "吊装高度升高 2.75 m 时线阵声学中心应同步抬升: {z_low:.3} -> {z_high:.3}"
        );
        assert!(
            bridge.last_sub_delay_ms > delay_low + 1.5,
            "升高吊装高度后超低时间对齐延迟应显著增加: {delay_low:.2} ms -> {:.2} ms",
            bridge.last_sub_delay_ms
        );

        // 切到小箱子（非线阵）自动切回小箱子默认 9.8 m / 30°
        let small_idx = bridge
            .speaker_catalog
            .iter()
            .position(|s| !s.is_line_array_rig() && s.visual_kind == SpeakerVisualKind::JblL100ClassicMkii)
            .expect("目录应含 JBL L100");
        let array_idx = bridge.active_speaker_idx;
        bridge.select_speaker(small_idx);
        assert!((bridge.stereo_spacing_m - 9.8).abs() < 0.05);
        assert!((bridge.toe_in_deg - 30.0).abs() < 0.2);

        // 切回舞台线阵组自动恢复 13.5 m / 6°
        bridge.select_speaker(array_idx);
        assert!((bridge.stereo_spacing_m - 13.5).abs() < 1e-3);
        assert!((bridge.toe_in_deg - 6.0).abs() < 1e-2);
    }

    #[test]
    fn bundled_royalty_free_flac_tracks_decode_and_switch() {
        let audio_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("assets/audio");
        let sq = audio_dir.join("string_quartet_beethoven_op18_no6.flac");
        let pr = audio_dir.join("pop_rock_protofunk.flac");
        let t1 = load_track_entry_from_path(&sq).expect("应能原生解码弦乐四重奏 FLAC");
        let t2 = load_track_entry_from_path(&pr).expect("应能原生解码流行摇滚 FLAC");
        assert!((t1.mono.fs - 48_000.0).abs() < 1.0);
        assert!((t2.mono.fs - 48_000.0).abs() < 1.0);
        assert!(t1.stereo[0].samples.len() > 48_000 * 60);
        assert!(t2.stereo[0].samples.len() > 48_000 * 60);
        let peak1 = t1.mono.samples.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
        let peak2 = t2.mono.samples.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
        assert!(peak1 > 0.1 && peak1 <= 1.05, "弦乐峰值异常: {peak1}");
        assert!(peak2 > 0.1 && peak2 <= 1.05, "摇滚峰值异常: {peak2}");
    }

    #[test]
    fn speaker_preamp_attenuation_matches_real_power_hierarchy() {
        let g_vtx = SpeakerVisualKind::JblVtxA8B18LineArray.relative_preamp_db();
        let g_4367 = SpeakerVisualKind::Jbl4367.relative_preamp_db();
        let g_l100 = SpeakerVisualKind::JblL100ClassicMkii.relative_preamp_db();
        let g_omni = SpeakerVisualKind::OmniSphere.relative_preamp_db();

        assert!((g_vtx - 0.0).abs() < 1e-9, "舞台线阵列应为 0 dB 参考基准");
        assert!(g_vtx > g_4367 && g_4367 > g_l100, "前级电平必须满足 VTX > 4367 > L100");
        assert!(g_vtx > g_omni, "全向测量球应相对线阵衰减");
        // JBL 4367 (94 dB/W · 300 W ≈ 118.8 dB) vs L100 (90 dB/W · 200 W ≈ 113.0 dB) 差约 5.8 dB
        assert!(
            ((g_4367 - g_l100) - 6.0).abs() < 0.5,
            "4367 与 L100 的前级差应贴近实测灵敏度+功率差 (~6 dB)，实测 {:.1} dB",
            g_4367 - g_l100
        );

        let pack_path =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("rooms/cr4_auditorium/room_pack.json");
        if let Ok(room) = LoadedRoom::load_pack(&pack_path) {
            let mut bridge = AudioBridge::start(&room, None, None, None, None, -6.0, true);
            assert!((bridge.scene.sources[0].gain_db - g_vtx).abs() < 1e-6);

            let idx_4367 = bridge
                .speaker_catalog
                .iter()
                .position(|s| s.visual_kind == SpeakerVisualKind::Jbl4367)
                .expect("目录应含 JBL 4367");
            let idx_l100 = bridge
                .speaker_catalog
                .iter()
                .position(|s| s.visual_kind == SpeakerVisualKind::JblL100ClassicMkii)
                .expect("目录应含 JBL L100");

            bridge.select_speaker(idx_4367);
            assert!((bridge.scene.sources[0].gain_db - g_4367).abs() < 1e-6);
            bridge.select_speaker(idx_l100);
            assert!((bridge.scene.sources[0].gain_db - g_l100).abs() < 1e-6);
        }
    }

    #[test]
    fn surround51_and_atmos714_placements_stay_inside_cr4_bbox_aim_at_mp1_and_assign_lfe_lpf() {
        let pack_path =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("rooms/cr4_auditorium/room_pack.json");
        let room = LoadedRoom::load_pack(&pack_path).expect("加载 CR4 room_pack.json 失败");
        let (lo, hi) = bundle_bbox_rart(&room.bundle);
        let (anchor, fwd, _, spacing, toe_deg, gain_db) = derive_stage_config(&room, lo[2]);
        let mp1 = [8.5, 0.0, -0.139 + room.pack.eye_height_seated_m];
        let spk = SpeakerEntry {
            label_en: "JBL L100 Classic MKII".into(),
            label_zh: "JBL L100 Classic MKII".into(),
            canonical_key: None,
            directivity: Directivity::omni(),
            di_db: [0.0; 6],
            visual_kind: SpeakerVisualKind::JblL100ClassicMkii,
            model_glb: None,
            sub_std_directivity: None,
            sub_cardioid_directivity: None,
        };

        for (mode, expected_ids) in [
            (
                SpeakerLayoutMode::Surround51,
                vec!["FL", "FR", "C", "LFE", "LS", "RS"],
            ),
            (
                SpeakerLayoutMode::Atmos714,
                vec![
                    "FL", "FR", "C", "LFE", "LS", "RS", "LRS", "RRS", "TFL", "TFR", "TRL", "TRR",
                ],
            ),
        ] {
            let stage = compute_stage_placements(
                &room.bundle,
                lo[2],
                anchor,
                fwd,
                mp1,
                mode,
                spacing,
                toe_deg,
                gain_db,
                &spk,
                LineArrayDspParams::default(),
            );
            assert_eq!(stage.placements.len(), expected_ids.len());
            assert_eq!(stage.sources.len(), expected_ids.len());
            assert_eq!(stage.directivities.len(), expected_ids.len());
            assert_eq!(stage.source_dsp.len(), expected_ids.len());

            for (i, &want_id) in expected_ids.iter().enumerate() {
                let pl = &stage.placements[i];
                assert_eq!(pl.id, want_id);
                let p = pl.acoustic_pos_rart;
                assert!(
                    p[0] >= lo[0] + 0.4 - 1e-6 && p[0] <= hi[0] - 0.4 + 1e-6,
                    "{want_id}: x={:.3} 超出房间 bbox [{:.3}, {:.3}]",
                    p[0],
                    lo[0] + 0.4,
                    hi[0] - 0.4
                );
                assert!(
                    p[1] >= lo[1] + 0.4 - 1e-6 && p[1] <= hi[1] - 0.4 + 1e-6,
                    "{want_id}: y={:.3} 超出房间 bbox [{:.3}, {:.3}]",
                    p[1],
                    lo[1] + 0.4,
                    hi[1] - 0.4
                );
                assert!(
                    p[2] >= lo[2] + 0.4 - 1e-6 && p[2] <= hi[2] - 0.35 + 1e-6,
                    "{want_id}: z={:.3} 超出房间 bbox [{:.3}, {:.3}]",
                    p[2],
                    lo[2] + 0.4,
                    hi[2] - 0.35
                );

                // 验证发射主轴为单位向量且精确指向 MP1
                let a = pl.aim_rart;
                let alen = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
                assert!(
                    (alen - 1.0).abs() < 1e-6,
                    "{want_id}: aim_rart 必须是单位向量，实测模长 {alen:.6}"
                );
                let to_mp1 = [mp1[0] - p[0], mp1[1] - p[1], mp1[2] - p[2]];
                let dlen = (to_mp1[0] * to_mp1[0] + to_mp1[1] * to_mp1[1] + to_mp1[2] * to_mp1[2])
                    .sqrt();
                let dot = (a[0] * to_mp1[0] + a[1] * to_mp1[1] + a[2] * to_mp1[2]) / dlen;
                assert!(
                    dot > 0.99999,
                    "{want_id}: aim_rart 未对准 MP1，dot={dot:.6}"
                );

                if want_id == "LFE" {
                    assert_eq!(pl.role, SpeakerRole::CompactSubwoofer);
                    assert!(
                        matches!(
                            stage.source_dsp[i].crossover,
                            CrossoverFilter::Lr4LowPass(hz) if (hz - 120.0).abs() < 1e-6
                        ),
                        "LFE 必须分配 120 Hz LR4 低通 DSP，实测 {:?}",
                        stage.source_dsp[i].crossover
                    );
                } else {
                    assert!(
                        matches!(stage.source_dsp[i].crossover, CrossoverFilter::None),
                        "{want_id} 应保持全频直通，实测 {:?}",
                        stage.source_dsp[i].crossover
                    );
                    if want_id.starts_with('T') {
                        assert_eq!(pl.role, SpeakerRole::HeightMonitor);
                        assert!(
                            p[2] > mp1[2] + 1.5,
                            "高度声道 {want_id} 应明显高于 MP1 坐姿耳高: z={:.2} vs mp1_z={:.2}",
                            p[2],
                            mp1[2]
                        );
                    } else {
                        assert_eq!(pl.role, SpeakerRole::FullRange);
                    }
                }
            }

            // 验证左右声道极性（CR4 面对舞台时左侧为 RART -Y，右侧为 RART +Y）
            assert!(stage.placements[0].acoustic_pos_rart[1] < -1.0, "FL 应在听者左侧");
            assert!(stage.placements[1].acoustic_pos_rart[1] > 1.0, "FR 应在听者右侧");
        }
    }

    #[test]
    fn channel_routing_state_and_multichannel_track_extraction() {
        let fs = 48_000.0;
        let left = TrackAudio::new(vec![0.8, -0.4, 0.2, 0.0], fs);
        let right = TrackAudio::new(vec![0.2, 0.6, -0.2, 0.4], fs);
        let mono = TrackAudio::new(vec![0.5, 0.1, 0.0, 0.2], fs);
        let stereo = [left.clone(), right.clone()];

        // 1) 2ch 立体声干声映射到 5.1 (6ch)：FL=L, FR=R, C/LFE/LS/RS=静音（保持与 2.0 严格响度与结像一致）
        let t51 = build_tracks_for_stage(
            SpeakerLayoutMode::Surround51,
            false,
            &stereo,
            &stereo,
            &mono,
        );
        assert_eq!(t51.len(), 6);
        assert_eq!(t51[0].samples, left.samples);
        assert_eq!(t51[1].samples, right.samples);
        for s in &t51[2..] {
            assert!(s.samples.is_empty());
        }

        // 2) 2ch 立体声干声映射到 7.1.4 (12ch)：FL=L, FR=R, 其余 10 路静音
        let t714_from_2ch = build_tracks_for_stage(
            SpeakerLayoutMode::Atmos714,
            false,
            &stereo,
            &stereo,
            &mono,
        );
        assert_eq!(t714_from_2ch.len(), 12);
        assert_eq!(t714_from_2ch[0].samples, left.samples);
        assert_eq!(t714_from_2ch[1].samples, right.samples);
        for s in &t714_from_2ch[2..] {
            assert!(s.samples.is_empty());
        }

        // 3) 6ch / 12ch 多声道干声直接 1:1 透传
        let ch6: Vec<TrackAudio> = (0..6)
            .map(|i| TrackAudio::new(vec![(i as f32 + 1.0) * 0.1; 4], fs))
            .collect();
        let mapped_6_to_51 = build_tracks_for_stage(
            SpeakerLayoutMode::Surround51,
            false,
            &ch6,
            &stereo,
            &mono,
        );
        assert_eq!(mapped_6_to_51.len(), 6);
        for i in 0..6 {
            assert!((mapped_6_to_51[i].samples[0] - (i as f32 + 1.0) * 0.1).abs() < 1e-6);
        }

        let ch12: Vec<TrackAudio> = (0..12)
            .map(|i| TrackAudio::new(vec![(i as f32 + 1.0) * 0.05; 4], fs))
            .collect();
        let mapped_12_to_714 = build_tracks_for_stage(
            SpeakerLayoutMode::Atmos714,
            false,
            &ch12,
            &stereo,
            &mono,
        );
        assert_eq!(mapped_12_to_714.len(), 12);
        for i in 0..12 {
            assert!((mapped_12_to_714[i].samples[0] - (i as f32 + 1.0) * 0.05).abs() < 1e-6);
        }

        // 4) AudioBridge 通道路由矩阵状态管理、布局切换、错误清理与头追在线状态判定
        let pack_path =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("rooms/cr4_auditorium/room_pack.json");
        let room = LoadedRoom::load_pack(&pack_path).expect("加载 CR4 room_pack.json 失败");
        let mut bridge = AudioBridge::start(&room, None, None, None, None, -6.0, true);
        assert_eq!(bridge.channel_route(0), Some(0));
        assert_eq!(bridge.channel_route(5), Some(5));
        bridge.set_channel_route(0, Some(3));
        bridge.set_channel_route(1, None);
        assert_eq!(bridge.channel_route(0), Some(3));
        assert_eq!(bridge.channel_route(1), None);
        bridge.reset_channel_routes_identity();
        assert_eq!(bridge.channel_route(0), Some(0));
        assert_eq!(bridge.channel_route(1), Some(1));

        bridge.set_layout_mode(SpeakerLayoutMode::Atmos714);
        assert_eq!(bridge.placements.len(), 12);
        assert_eq!(bridge.scene.sources.len(), 12);

        // H1: 连接失败时回退至 ExternalMouse 且清空 tracker_status
        bridge.tracker_status = Some("RP2040 (COM3)".into());
        bridge.connect_tracker(HeadTrackerMode::Rp2040Serial, 180.0);
        assert_eq!(bridge.tracker_mode, HeadTrackerMode::ExternalMouse);
        assert!(bridge.tracker_status.is_none());
        assert!(bridge.tracker_error.is_some());

        // M5: 切换输入源或停止实时输入时清除过期 live_input_error
        bridge.live_input_error = Some("stale error".into());
        bridge.set_input_source(AudioInputSource::LiveVirtualAudio);
        assert!(bridge.live_input_error.is_none());
        bridge.live_input_error = Some("another error".into());
        bridge.stop_live_input();
        assert!(bridge.live_input_error.is_none());

        // H2: 断流/等待首帧的快照不应判定为 live，正常 TRACKING 才判定为 live
        let mut snap = TrackerSnapshot::default();
        assert!(!AudioBridge::is_snapshot_live(&snap, Some(Duration::from_secs(2))));
        snap.mode = "TRACKING".into();
        snap.degrade_reason = None;
        snap.poses_emitted = 10;
        assert!(AudioBridge::is_snapshot_live(&snap, Some(Duration::from_secs(2))));
        snap.mode = "FROZEN".into();
        snap.degrade_reason = Some("stale_timeout".into());
        assert!(!AudioBridge::is_snapshot_live(&snap, Some(Duration::from_secs(2))));

        // 智能硬件默认：串口始终默认 "auto"，输入设备优先预选 VB-Cable / BlackHole / PipeWire
        assert_eq!(bridge.selected_serial_port, "auto");
        let mock_devs = vec![
            InputDeviceInfo {
                name: "1080P USB Camera-Audio".into(),
                max_channels: 2,
                default_fs: 48_000.0,
                is_default: true,
            },
            InputDeviceInfo {
                name: "CABLE Output (VB-Audio Virtual Cable)".into(),
                max_channels: 8,
                default_fs: 48_000.0,
                is_default: false,
            },
        ];
        assert_eq!(
            pick_preferred_virtual_input_device(&mock_devs).as_deref(),
            Some("CABLE Output (VB-Audio Virtual Cable)")
        );
    }

    /// Phase 2 Gate 3: 9.1.6（16 路混合支架 FloorStand/WallBracket/CeilingRig/FreeMount + 镜像 + 瞄准 MP1）
    /// 保存至 `rart_project.json` 后重新加载重建，断言全部 16 路 `Scene.sources`、`directivities`、`source_dsp` 与 `placements` 逐位一致！
    #[test]
    fn project_save_load_916_mixed_mounts_is_bit_exact() {
        let pack_path =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("rooms/cr4_auditorium/room_pack.json");
        let room = LoadedRoom::load_pack(&pack_path).expect("加载 CR4 room_pack.json 失败");

        let mut bridge = AudioBridge::start(&room, None, None, None, None, -3.5, true);
        let l100_idx = bridge
            .speaker_catalog
            .iter()
            .position(|s| s.visual_kind == SpeakerVisualKind::JblL100ClassicMkii)
            .expect("目录应含 JBL L100");
        bridge.select_speaker(l100_idx);
        bridge.set_layout_mode(SpeakerLayoutMode::Atmos916);
        assert_eq!(bridge.rigs.len(), 16, "9.1.6 模板必须生成 16 只扬声器");
        assert_eq!(bridge.scene.sources.len(), 16);

        // 构造全部 4 种支架混合场景：
        // - FloorStand (FL/FR/C/LW/RW/LRS/RRS)
        // - WallBracket (LS 改壁挂并镜像到 RS)
        // - CeilingRig (TFL/TFR/TML/TMR/TRL/TRR)
        // - FreeMount (LFE)
        let ls_idx = bridge.rigs.iter().position(|r| r.id == "LS").unwrap();
        let rs_idx = bridge.rigs.iter().position(|r| r.id == "RS").unwrap();
        bridge.rigs[ls_idx].mount = MountAssembly::WallBracket {
            anchor_rart: [8.5, -6.5, 2.2],
            wall_normal_rart: [0.0, 1.0, 0.0],
            arm_length_m: 0.42,
            pan_deg: 18.0,
            tilt_deg: -16.0,
        };
        bridge.rigs[ls_idx].gain_db = -2.25;
        let ls_clone = bridge.rigs[ls_idx].clone();
        let anchor = bridge.stage_anchor_rart();
        let fwd = bridge.stage_fwd_rart();
        crate::rigs::mirror_rig_across_stage(&ls_clone, &mut bridge.rigs[rs_idx], anchor, fwd);

        // 自定义调整高度通道吊装长度 + 一键瞄准 MP1
        let tfl_idx = bridge.rigs.iter().position(|r| r.id == "TFL").unwrap();
        if let MountAssembly::CeilingRig { drop_length_m, .. } = &mut bridge.rigs[tfl_idx].mount {
            *drop_length_m = 1.65;
        }
        bridge.aim_all_rigs_at_mp1();

        // 确认 4 类支架齐全
        assert!(bridge
            .rigs
            .iter()
            .any(|r| matches!(r.mount, MountAssembly::FloorStand { .. })));
        assert!(bridge
            .rigs
            .iter()
            .any(|r| matches!(r.mount, MountAssembly::WallBracket { .. })));
        assert!(bridge
            .rigs
            .iter()
            .any(|r| matches!(r.mount, MountAssembly::CeilingRig { .. })));
        assert!(bridge
            .rigs
            .iter()
            .any(|r| matches!(r.mount, MountAssembly::FreeMount { .. })));

        // 保存至临时 rart_project.json
        let tmp_path = std::env::temp_dir().join("rart_ar_phase2b_gate3_916.json");
        let exported = bridge.export_project(&room, &room.pack.seats);
        exported
            .save_to_file(&tmp_path)
            .expect("保存 rart_project.json 失败");

        // 全新 AudioBridge 重新加载并重建
        let loaded_proj =
            RartProject::load_from_file(&tmp_path).expect("加载 rart_project.json 失败");
        let _ = std::fs::remove_file(&tmp_path);
        assert_eq!(loaded_proj, exported, "RartProject JSON 往返必须完全一致");

        let mut bridge2 = AudioBridge::start(&room, None, None, None, None, -1.0, true);
        let mut seats2 = room.pack.seats.clone();
        bridge2.apply_project(&loaded_proj, &mut seats2);

        // 断言 16 路 Scene.sources、directivities、source_dsp 与 placements 全部逐位一致（Bit-Exact）！
        assert_eq!(bridge2.scene.sources.len(), 16);
        assert_eq!(bridge2.source_directivities.len(), 16);
        assert_eq!(bridge2.source_dsp.len(), 16);
        assert_eq!(bridge2.placements.len(), 16);

        for i in 0..16 {
            let s1 = &bridge.scene.sources[i];
            let s2 = &bridge2.scene.sources[i];
            assert_eq!(s1.name, s2.name);
            assert_eq!(s1.gain_db.to_bits(), s2.gain_db.to_bits(), "source[{i}].gain_db mismatch");
            for k in 0..3 {
                assert_eq!(
                    s1.pos[k].to_bits(),
                    s2.pos[k].to_bits(),
                    "source[{i}].pos[{k}] not bit-exact"
                );
            }

            let (d1, a1) = &bridge.source_directivities[i];
            let (d2, a2) = &bridge2.source_directivities[i];
            assert_eq!(d1.source, d2.source);
            assert_eq!(d1.directivity_index_db(), d2.directivity_index_db());
            for k in 0..3 {
                assert_eq!(
                    a1[k].to_bits(),
                    a2[k].to_bits(),
                    "directivity[{i}].aim[{k}] not bit-exact"
                );
            }

            let dsp1 = &bridge.source_dsp[i];
            let dsp2 = &bridge2.source_dsp[i];
            assert_eq!(format!("{dsp1:?}"), format!("{dsp2:?}"), "source_dsp[{i}] mismatch");

            let p1 = &bridge.placements[i];
            let p2 = &bridge2.placements[i];
            assert_eq!(p1.id, p2.id);
            assert_eq!(p1.role, p2.role);
            for k in 0..3 {
                assert_eq!(p1.floor_pos_rart[k].to_bits(), p2.floor_pos_rart[k].to_bits());
                assert_eq!(
                    p1.acoustic_pos_rart[k].to_bits(),
                    p2.acoustic_pos_rart[k].to_bits()
                );
                assert_eq!(p1.aim_rart[k].to_bits(), p2.aim_rart[k].to_bits());
            }
        }
    }

    #[test]
    fn rig_channel_routes_stay_consistent_across_delete_add_and_sync() {
        let pack_path =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("rooms/cr4_auditorium/room_pack.json");
        let room = LoadedRoom::load_pack(&pack_path).expect("加载 CR4 room_pack.json 失败");
        let mut bridge = AudioBridge::start(&room, None, None, None, None, -3.0, true);
        bridge.set_layout_mode(SpeakerLayoutMode::Surround51);
        assert_eq!(bridge.rigs.len(), 6);

        // 删除索引 2（C，原路由 Ch2）后再新增 1 只音箱，应自动复用最低空闲通道 Some(2)，绝不重复！
        assert!(bridge.remove_rig(2));
        let added_idx = bridge
            .add_rig(
                MountAssembly::FloorStand {
                    anchor_rart: [4.0, 0.0, 0.0],
                    stand_height_m: 0.85,
                    yaw_deg: 0.0,
                    tilt_deg: 0.0,
                    base_radius_m: 0.24,
                },
                SpeakerRole::FullRange,
            )
            .expect("新增音箱应成功");
        assert_eq!(
            bridge.rigs[added_idx].channel_route,
            Some(2),
            "删后新增应分配最低未使用通道 Some(2)"
        );
        let mut seen = std::collections::HashSet::new();
        for rig in &bridge.rigs {
            let ch = rig.channel_route.expect("6 只音箱均应有有效通道");
            assert!(seen.insert(ch), "检测到重复 channel_route: {ch}");
        }

        // 通过路由矩阵修改后，再次触发 sync_rigs_to_audio 不得覆盖路由！
        bridge.set_channel_route(0, Some(7));
        bridge.set_channel_route(1, None);
        bridge.sync_rigs_to_audio(0.050);
        assert_eq!(bridge.channel_route(0), Some(7));
        assert_eq!(bridge.rigs[0].channel_route, Some(7));
        assert_eq!(bridge.channel_route(1), None);
        assert_eq!(bridge.rigs[1].channel_route, None);

        // 重置 1:1 映射后，再次 sync_rigs_to_audio 仍保持 1:1
        bridge.reset_channel_routes_identity();
        bridge.sync_rigs_to_audio(0.050);
        for (i, rig) in bridge.rigs.iter().enumerate() {
            assert_eq!(rig.channel_route, Some(i as u8));
            assert_eq!(bridge.channel_route(i), Some(i as u8));
        }
    }

    #[test]
    fn apply_project_restores_mp1_target_and_input_source_and_validation_rejects_invalid() {
        let pack_path =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("rooms/cr4_auditorium/room_pack.json");
        let room = LoadedRoom::load_pack(&pack_path).expect("加载 CR4 room_pack.json 失败");
        let mut bridge = AudioBridge::start(&room, None, None, None, None, -2.0, true);
        bridge.set_layout_mode(SpeakerLayoutMode::Surround51);

        let mut custom_seats = room.pack.seats.clone();
        custom_seats[0].pos_rart = [10.2, 1.5, 0.25];
        let mut proj = bridge.export_project(&room, &custom_seats);
        proj.audio_routing.input_source = AudioInputSource::LiveVirtualAudio;
        proj.audio_routing.selected_input_device = Some("VirtualBus 16ch".into());

        let mut bridge2 = AudioBridge::start(&room, None, None, None, None, -1.0, true);
        let mut seats2 = room.pack.seats.clone();
        bridge2.apply_project(&proj, &mut seats2);

        assert!((bridge2.mp1_floor_z_rart() - 0.25).abs() < 1e-12);
        let want_mp1 = [10.2, 1.5, 0.25 + room.pack.eye_height_seated_m];
        for k in 0..3 {
            assert!(
                (bridge2.mp1_target_rart()[k] - want_mp1[k]).abs() < 1e-12,
                "mp1_target_rart[{k}] 未随座位同步更新: got={} want={}",
                bridge2.mp1_target_rart()[k],
                want_mp1[k]
            );
        }
        assert_eq!(bridge2.input_source, AudioInputSource::LiveVirtualAudio);
        assert_eq!(
            bridge2.selected_input_device.as_deref(),
            Some("VirtualBus 16ch")
        );

        // 校验 load_from_file 拒绝 > MAX_LIVE_SOURCES (25 只扬声器)
        let mut too_many = proj.clone();
        while too_many.speaker_rigs.len() <= MAX_LIVE_SOURCES {
            let mut extra = proj.speaker_rigs[0].clone();
            extra.id = format!("EXTRA_{}", too_many.speaker_rigs.len());
            too_many.speaker_rigs.push(extra);
        }
        let tmp_bad = std::env::temp_dir().join("rart_ar_phase2b_too_many_rigs.json");
        too_many.save_to_file(&tmp_bad).expect("写出非法测试工程");
        let load_res = RartProject::load_from_file(&tmp_bad);
        let _ = std::fs::remove_file(&tmp_bad);
        assert!(
            load_res.is_err(),
            "超过 MAX_LIVE_SOURCES (24) 的工程文件必须被拒绝"
        );

        // 校验 custom_rigs_active=true 且 speaker_rigs 为空时被拒绝
        let mut empty_custom = proj.clone();
        empty_custom.custom_rigs_active = true;
        empty_custom.speaker_rigs.clear();
        assert!(empty_custom.validate().is_err());

        // 校验非有限浮点（NaN / Inf）被拒绝
        let mut nan_proj = proj.clone();
        nan_proj.speaker_rigs[0].gain_db = f64::NAN;
        assert!(nan_proj.validate().is_err());
    }
}
