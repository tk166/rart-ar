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
use rart_core::bundle::Bundle;
use rart_core::hrtf::Map;
use rart_core::render::directivity::Directivity;
use rart_spatial::{
    CrossoverFilter, PeqBand, PeqKind, PoseDriver, RealtimeConfig, Scene, SceneUpdateRequest,
    Source, SourceDspSpec, SpatialSession, SpatialSessionConfig, TrackAudio,
};

use crate::player::PlayerState;
use crate::room_pack::{bundle_bbox_rart, floor_z_below, sources_centroid_rart, LoadedRoom, RoomPack};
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

/// 可热切换的免版权无损测试干声曲目（原生支持 `.flac` 与 `.wav`）。
#[derive(Clone)]
pub struct TrackEntry {
    pub label_en: String,
    pub label_zh: String,
    pub canonical_key: Option<PathBuf>,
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
#[derive(Debug, Clone, Copy)]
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
    pub visual_revision: u64,
    /// 常规音箱（L100 / 4367 / Omni）与舞台线阵组各自独立的箱距与内拗角记忆。
    small_speaker_geometry: (f32, f32),
    line_array_geometry: (f32, f32),
    bundle: Arc<Bundle>,
    fallback_floor_z: f64,
    stage_anchor_rart: [f64; 3],
    stage_fwd_rart: [f64; 2],
    mp1_target_rart: [f64; 3],
    base_gain_db: f64,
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
        let mp1_target_rart = room
            .pack
            .seats
            .first()
            .map(|s| [s.pos_rart[0], s.pos_rart[1], s.pos_rart[2] + room.pack.eye_height_seated_m])
            .unwrap_or(initial_listener);

        let (track_catalog, active_track_idx) = build_track_catalog(room, audio_override);
        let active_track = &track_catalog[active_track_idx];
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
            &base_tracks_stereo,
            &base_track_mono,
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
            visual_revision: 1,
            small_speaker_geometry,
            line_array_geometry,
            bundle: Arc::clone(&room.bundle),
            fallback_floor_z,
            stage_anchor_rart,
            stage_fwd_rart,
            mp1_target_rart,
            base_gain_db,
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

    /// 实时无缝热切换试听干声曲目（弦乐四重奏 HF ↔ 流行摇滚律动 LF）。
    pub fn select_track(&mut self, idx: usize) {
        if idx >= self.track_catalog.len() || idx == self.active_track_idx {
            return;
        }
        self.active_track_idx = idx;
        let entry = &self.track_catalog[idx];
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
                &self.base_tracks_stereo,
                &self.base_track_mono,
            );
            let _ = s.request_tracks_update(active_tracks);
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
        self.rebuild_stage_sources(0.100);
    }

    /// 切换舞台布局（立体声双箱 / 双串线阵 ↔ 单声道中置）。
    pub fn set_layout_mode(&mut self, mode: SpeakerLayoutMode) {
        if self.layout_mode == mode {
            return;
        }
        self.layout_mode = mode;
        self.rebuild_stage_sources(0.100);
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
        self.rebuild_stage_sources(0.080);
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
        self.rebuild_stage_sources(0.080);
    }

    fn rebuild_stage_sources(&mut self, crossfade_s: f64) {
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
            let tracks = if new_n_src != prev_n_src {
                Some(build_tracks_for_stage(
                    self.layout_mode,
                    active_spk.is_line_array_rig(),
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

fn build_tracks_for_stage(
    layout_mode: SpeakerLayoutMode,
    is_line_array: bool,
    stereo: &[TrackAudio; 2],
    mono: &TrackAudio,
) -> Vec<TrackAudio> {
    match (layout_mode, is_line_array) {
        (SpeakerLayoutMode::StereoPair, false) => vec![stereo[0].clone(), stereo[1].clone()],
        (SpeakerLayoutMode::MonoCenter, false) => vec![mono.clone()],
        // 线阵列组：Array L/R 与 Sub L/R 各自承接对应左/右立体声干声，再由前端 LR4 分频器分离高低频
        (SpeakerLayoutMode::StereoPair, true) => vec![
            stereo[0].clone(),
            stereo[1].clone(),
            stereo[0].clone(),
            stereo[1].clone(),
        ],
        (SpeakerLayoutMode::MonoCenter, true) => vec![mono.clone(), mono.clone()],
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

/// 根据当前布局、箱距、Toe-in 内拗角与音箱型号，计算每个舞台声源的精确落地位置、声学中心、发射主轴与前端 DSP 链。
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

/// 原生加载 `.flac`（`claxon` 无损解码）或 `.wav` 立体声/单声道干声文件。
pub fn load_track_entry_from_path(path: &Path) -> Result<TrackEntry, String> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let (label_en, label_zh) = format_track_labels(path);

    let (fs, stereo, mono) = if ext == "flac" {
        let mut reader = claxon::FlacReader::open(path)
            .map_err(|e| format!("打开 FLAC {} 失败: {e}", path.display()))?;
        let info = reader.streaminfo();
        let fs = info.sample_rate as f64;
        let ch = info.channels as usize;
        if ch == 0 {
            return Err(format!("FLAC {} 声道数为 0", path.display()));
        }
        let bits = info.bits_per_sample.clamp(8, 32);
        let scale = 1.0f32 / ((1u64 << (bits - 1)) as f32);
        let est_frames = info.samples.unwrap_or(0) as usize;
        let mut left = Vec::with_capacity(est_frames);
        let mut right = Vec::with_capacity(est_frames);
        let mut mono_pcm = Vec::with_capacity(est_frames);
        let mut frame_buf = Vec::with_capacity(ch);

        for sample_res in reader.samples() {
            let s = sample_res.map_err(|e| format!("解码 FLAC {} 失败: {e}", path.display()))?;
            frame_buf.push((s as f32) * scale);
            if frame_buf.len() == ch {
                if ch >= 2 {
                    let l = frame_buf[0];
                    let r = frame_buf[1];
                    left.push(l);
                    right.push(r);
                    mono_pcm.push(0.5 * (l + r));
                } else {
                    let m = frame_buf[0];
                    let d = m * std::f32::consts::FRAC_1_SQRT_2;
                    left.push(d);
                    right.push(d);
                    mono_pcm.push(m);
                }
                frame_buf.clear();
            }
        }
        (
            fs,
            [TrackAudio::new(left, fs), TrackAudio::new(right, fs)],
            TrackAudio::new(mono_pcm, fs),
        )
    } else {
        let bytes = std::fs::read(path)
            .map_err(|e| format!("读取干声 WAV {} 失败: {e}", path.display()))?;
        let wav = rart_spatial::wav::read_wav(&bytes)
            .map_err(|e| format!("解析干声 WAV {} 失败: {e}", path.display()))?;
        let fs = wav.fs;
        let mono_pcm = wav.mono();
        if wav.n_ch() >= 2 {
            let left = wav.channels[0].clone();
            let right = wav.channels[1].clone();
            (
                fs,
                [TrackAudio::new(left, fs), TrackAudio::new(right, fs)],
                TrackAudio::new(mono_pcm, fs),
            )
        } else {
            let scale = std::f32::consts::FRAC_1_SQRT_2;
            let dual: Vec<f32> = mono_pcm.iter().map(|&v| v * scale).collect();
            (
                fs,
                [TrackAudio::new(dual.clone(), fs), TrackAudio::new(dual, fs)],
                TrackAudio::new(mono_pcm, fs),
            )
        }
    };

    if fs <= 0.0 || mono.samples.is_empty() {
        return Err(format!("干声文件 {} 无有效音频样本", path.display()));
    }

    Ok(TrackEntry {
        label_en,
        label_zh,
        canonical_key: canonical_opt(path),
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
        catalog.push(TrackEntry {
            label_en: "Built-in Stereo Test Pluck (48 kHz)".into(),
            label_zh: "内置立体声测试拨弦 (48 kHz)".into(),
            canonical_key: None,
            stereo: [TrackAudio::new(l, fs), TrackAudio::new(r, fs)],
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
    player: Res<PlayerState>,
    mut audio: NonSendMut<AudioBridge>,
) {
    if keys.just_pressed(KeyCode::Space) {
        let next = !audio.playing;
        audio.set_playing(next);
    }

    let xrun_log: Option<(u64, String)> = if let Some(session) = &audio.session {
        session.set_external_pose(player.head_quat_rart);
        session.set_listener_position(player.eye_pos_rart);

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
}
