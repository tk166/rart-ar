//! Bevy ↔ `rart-spatial::SpatialSession` 实时空间音频桥接层（`PLAN25 Phase 1–2`）。
//!
//! - 支持常规立体声双音箱摆位（Omni / JBL L100 Classic MKII / JBL 4367）与
//!   完整专业舞台线阵列+超低音响组（JBL VTX A8×6 吊挂弯曲线阵 + VTX B18×2 落地标准/心形超低，
//!   4 路并发声源 + 逐路零分配 Biquad IIR LR4 有源分频 / PEQ / 声程时间对齐延迟）；
//! - 音频回调运行在独立 CoreAudio / WASAPI / ALSA 实时线程（严格零分配、零锁）；
//! - 每帧将 Bevy 相机四元数与听者位置零锁写入音频线程，漫游位移与音箱/DSP 切换均做无咔哒平滑热切换。

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use bevy::prelude::*;
use bevy_egui::EguiContexts;
use rart_core::bundle::Bundle;
use rart_core::hrtf::Map;
use rart_core::render::directivity::Directivity;
use rart_spatial::realtime::cpal_out::{list_output_devices, OutputDeviceInfo};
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

/// 媒体资源目录单次扫描曲目上限（轻量仅枚举路径，绝不解码，避免超大本地目录卡顿）。
pub const MAX_MEDIA_DIR_TRACKS: usize = 500;
/// 已解码曲目 LRU 缓存上限（限制常驻内存，超限时把最旧非活动曲目卸载回 `Unloaded(path)`）。
pub const MAX_DECODED_TRACK_CACHE: usize = 3;

/// 解码后的多声道干声数据。
#[derive(Clone)]
pub struct DecodedTrackAudio {
    /// 原始解码的全部离散声道（1..=16 ch），供 5.1 / 7.1.4 / 9.1.6 多声道文件直接逐声道送入对应扬声器。
    pub channels: Vec<TrackAudio>,
    pub stereo: [TrackAudio; 2],
    pub mono: TrackAudio,
}

/// 曲目数据状态：支持按需异步延迟解码，避免扫描大型媒体库时卡死 UI 或耗尽内存。
#[derive(Clone)]
pub enum TrackAudioData {
    Unloaded(PathBuf),
    Loaded(DecodedTrackAudio),
}

/// 可热切换的免版权无损测试干声曲目（原生支持多声道 `.flac` 与 `.wav`，按需延迟解码）。
#[derive(Clone)]
pub struct TrackEntry {
    pub label_en: String,
    pub label_zh: String,
    pub path: Option<PathBuf>,
    pub canonical_key: Option<PathBuf>,
    pub data: TrackAudioData,
}

impl TrackEntry {
    pub fn display_label(&self, is_zh: bool) -> &str {
        if is_zh {
            &self.label_zh
        } else {
            &self.label_en
        }
    }

    /// 构造未解码的惰性条目（仅提取文件名标签与路径，**零音频解码**）。
    pub fn unloaded_from_path(path: PathBuf) -> Self {
        let (label_en, label_zh) = format_track_labels(&path);
        let canonical_key = canonical_opt(&path);
        Self {
            label_en,
            label_zh,
            path: Some(path.clone()),
            canonical_key,
            data: TrackAudioData::Unloaded(path),
        }
    }

    /// 构造内置合成立体声测试和弦条目（始终已解码，用于空目录或解码失败兜底）。
    pub fn builtin_test_chord() -> Self {
        let fs = 48_000.0;
        let (l, r, m) = synth_test_stereo_arpeggio(fs, 4.0);
        let stereo = [TrackAudio::new(l, fs), TrackAudio::new(r, fs)];
        Self {
            label_en: "Built-in Stereo Test Pluck (48 kHz)".into(),
            label_zh: "内置立体声测试拨弦 (48 kHz)".into(),
            path: None,
            canonical_key: None,
            data: TrackAudioData::Loaded(DecodedTrackAudio {
                channels: vec![stereo[0].clone(), stereo[1].clone()],
                stereo,
                mono: TrackAudio::new(m, fs),
            }),
        }
    }

    #[inline]
    pub fn is_loaded(&self) -> bool {
        matches!(self.data, TrackAudioData::Loaded(_))
    }

    #[inline]
    pub fn loaded(&self) -> Option<&DecodedTrackAudio> {
        match &self.data {
            TrackAudioData::Loaded(d) => Some(d),
            TrackAudioData::Unloaded(_) => None,
        }
    }
}

/// 后台曲目异步解码回传消息（单调 `request_id` 防止快速连点竞态）。
struct TrackDecodeResult {
    request_id: u64,
    catalog_idx: usize,
    path: PathBuf,
    result: Result<DecodedTrackAudio, String>,
}

/// 单个持久化后台音频解码工作线程的待执行任务（连点自动合并为最新一条）。
struct TrackDecodeJob {
    request_id: u64,
    catalog_idx: usize,
    path: PathBuf,
}

#[derive(Default)]
struct TrackDecodeSlot {
    pending: Option<TrackDecodeJob>,
    closed: bool,
}

/// 有界并发音频解码工作器：整个 `AudioBridge` 生命周期内最多仅存 1 条后台解码线程。
struct TrackDecodeWorker {
    slot: Arc<(Mutex<TrackDecodeSlot>, Condvar)>,
    rx: Receiver<TrackDecodeResult>,
}

impl TrackDecodeWorker {
    fn spawn() -> Result<Self, String> {
        let slot = Arc::new((Mutex::new(TrackDecodeSlot::default()), Condvar::new()));
        let slot_bg = Arc::clone(&slot);
        let (tx, rx) = mpsc::channel::<TrackDecodeResult>();
        std::thread::Builder::new()
            .name("rart-track-decode".into())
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
                let result = decode_track_from_path(&job.path);
                if tx
                    .send(TrackDecodeResult {
                        request_id: job.request_id,
                        catalog_idx: job.catalog_idx,
                        path: job.path,
                        result,
                    })
                    .is_err()
                {
                    return;
                }
            })
            .map_err(|e| format!("无法启动后台音频解码线程: {e}"))?;
        Ok(Self { slot, rx })
    }

    fn submit(&self, job: TrackDecodeJob) {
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

impl Drop for TrackDecodeWorker {
    fn drop(&mut self) {
        self.close();
    }
}

/// 离开原始启动房间（如 CR4）进入自定义烘焙房前保存的扬声器装配快照，返回原始房间时无损恢复。
#[derive(Clone)]
struct StartupRoomRigsSnapshot {
    rigs: Vec<SpeakerRigNode>,
    custom_rigs_active: bool,
    channel_routes: [Option<u8>; MAX_LIVE_SOURCES],
    last_sub_delay_ms: f64,
    stereo_spacing_m: f32,
    toe_in_deg: f32,
    layout_mode: SpeakerLayoutMode,
}

/// 在 Baker 未烘焙导入模型中临时适配音箱预览前保存的 Renderer 完整扬声器状态，
/// 未烘焙直接返回 Renderer 时无损恢复，绝不污染原确认房间的音箱布局。
#[derive(Clone)]
struct BakerPreviewRigsSnapshot {
    rigs: Vec<SpeakerRigNode>,
    custom_rigs_active: bool,
    channel_routes: [Option<u8>; MAX_LIVE_SOURCES],
    last_sub_delay_ms: f64,
    stereo_spacing_m: f32,
    toe_in_deg: f32,
    layout_mode: SpeakerLayoutMode,
    stage_anchor_rart: [f64; 3],
    mp1_target_rart: [f64; 3],
    mp1_floor_z_rart: f64,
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

/// 进入 Baker 离线构建模式前捕获的实时音频状态快照（供返回 Renderer 时无损恢复）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SuspendedAudioSnapshot {
    pub was_playing: bool,
    pub was_live_input_active: bool,
    pub tracker_mode: Option<HeadTrackerMode>,
}

/// Bevy 侧实时空间音频桥接对象（持有 `!Send` 的 `cpal::Stream`，以 `NonSend` 方式驻留在主线程）。
pub struct AudioBridge {
    pub session: Option<SpatialSession>,
    pub init_error: Option<String>,
    /// 启动参数 `--no-audio`（true 时永不尝试打开设备，`retry_audio_session` 直接拒绝）。
    pub no_audio: bool,
    /// 当前是否处于 Baker 离线构建模式硬挂起态（与降级恢复快照 `suspended_for_baker` 严格解耦）。
    pub suspended_in_baker_mode: bool,
    /// 进入 Baker 前（或降级重连前）捕获的实时音频恢复意图快照（`resume_from_baker` 失败时保留）。
    pub suspended_for_baker: Option<SuspendedAudioSnapshot>,
    /// 当前确认用于 Renderer 的 `.sabundle` 路径。
    pub active_bundle_path: PathBuf,
    /// 启动时加载的原始 `RoomPack` `.sabundle` 路径。
    pub startup_bundle_path: PathBuf,
    /// 当前确认用于 Renderer 的产物是否为原始启动 `RoomPack`（用于决定是否显示原始座位地标）。
    pub is_startup_bundle: bool,
    pub scene: Scene,
    pub master_gain_db: f32,
    pub playing: bool,
    pub audio_label: String,
    pub track_catalog: Vec<TrackEntry>,
    /// 当前**真正正在播放**的曲目在 `track_catalog` 中的索引（`None` 表示正在播放上一目录或内置曲目，绝不高亮未解码/损坏项）。
    pub active_track_idx: Option<usize>,
    /// 正在后台异步解码的目标曲目索引（与 `active_track_idx` 严格分离）。
    pub pending_track_idx: Option<usize>,
    /// 显式媒体资源目录（来自 `--media-dir` 或实际解析到的默认 `assets/audio` 路径）。
    pub media_dir: String,
    pub media_dir_status: Option<String>,
    pub media_dir_error: Option<String>,
    /// 当前正在后台解码的曲目名（供 HUD 展示非阻塞加载状态）。
    pub track_loading_label: Option<String>,
    track_decode_request_id: u64,
    track_decode_worker: Mutex<Option<TrackDecodeWorker>>,
    decoded_cache_order: VecDeque<usize>,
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
    /// Phase 3C：启动时的 HRTF 路径 / 输出设备（`.sabundle` 热重载重建会话时原样复用）。
    hrtf_path: Option<PathBuf>,
    device_name: Option<String>,
    /// 可用音频输出设备清单（供 Renderer 输出设备下拉框展示与切换）。
    pub available_output_devices: Vec<OutputDeviceInfo>,
    /// 输出设备枚举或切换失败时的错误提示（非致命，失败时自动回滚到先前设备或降级）。
    pub output_device_error: Option<String>,
    /// 房间声学产物代数：每完成一次 `.sabundle` 热重载 +1。
    pub bundle_generation: u64,
    /// 进行中的 `.sabundle` 热重载计划（增益斜坡淡出 → 换包 → 淡入）。
    pub hot_reload: Option<HotReloadPlan>,
    /// 换包回执队列：每次 `Swap` 恰好入队一条（`Ok(true)` 会话已切换 / `Ok(false)` 无设备仅更新模型 /
    /// `Err` 换包失败），由 `take_reload_result` 按产生顺序取走。
    reload_results: VecDeque<Result<bool, String>>,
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
    startup_bundle: Arc<Bundle>,
    fallback_floor_z: f64,
    stage_anchor_rart: [f64; 3],
    stage_fwd_rart: [f64; 2],
    mp1_target_rart: [f64; 3],
    mp1_floor_z_rart: f64,
    startup_stage_anchor_rart: [f64; 3],
    startup_mp1_target_rart: [f64; 3],
    startup_mp1_floor_z_rart: f64,
    startup_stereo_spacing_m: f32,
    startup_toe_in_deg: f32,
    startup_rigs_snapshot: Option<StartupRoomRigsSnapshot>,
    baker_preview_saved_rigs: Option<BakerPreviewRigsSnapshot>,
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

/// `.sabundle` 热重载时每帧主增益斜坡步长（dB / 帧；60 fps 下约 6 帧 ≈ 100 ms 淡出+淡入）。
pub const HOT_RELOAD_FADE_STEP_DB: f32 = 3.0;

/// 未被取走的换包回执上限（每次换包恰好一条；正常情况下一帧内即被取走，
/// 超限时只丢弃最旧的、已过时的回执，避免无界增长）。
pub const MAX_PENDING_RELOAD_RESULTS: usize = 16;

/// 已校验、可直接热替换的房间声学产物（在**工作线程**内构建，主线程只做指针交换）。
pub struct HotReloadPrepared {
    pub bundle: Arc<Bundle>,
    pub tri_count: usize,
    /// 6 段 T20（由产物反演，用于 HUD 立即显示）。
    pub t60_s: [f64; 6],
    /// `RoomAcousticsCache` 是否构建成功（失败则拒绝热替换）。
    pub room_cache_ok: bool,
}

impl std::fmt::Debug for HotReloadPrepared {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HotReloadPrepared")
            .field("tri_count", &self.tri_count)
            .field("t60_s", &self.t60_s)
            .field("room_cache_ok", &self.room_cache_ok)
            .finish()
    }
}

/// 热重载相位。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub enum HotReloadPhase {
    /// 主增益逐帧下探到静音下限。
    FadeOut,
    /// 交换 `Arc<Bundle>` 并重建音频会话。
    Swap,
    /// 主增益回升到原值。
    FadeIn,
}

/// `.sabundle` 热重载计划（等功率增益斜坡，零爆音）。
#[derive(Debug)]
pub struct HotReloadPlan {
    pub prepared: HotReloadPrepared,
    pub phase: HotReloadPhase,
    pub restore_db: f32,
    pub fade_db: f32,
}

/// 在工作线程内校验并预处理烘焙产物：读取已完成、构建 `RoomAcousticsCache` 成功后才允许热替换。
pub fn prepare_hot_reload(bundle: Arc<Bundle>) -> Result<HotReloadPrepared, String> {
    let tri_count = bundle.geometry.num_triangles();
    if tri_count == 0 {
        return Err("烘焙产物几何为空（0 三角形）".into());
    }
    let room_cache_ok = rart_spatial::RoomAcousticsCache::new(&bundle).is_ok();
    let (t60_s, _, _) = rart_spatial::align_band_t60(&bundle, rart_core::Convention::default());
    Ok(HotReloadPrepared {
        bundle,
        tri_count,
        t60_s,
        room_cache_ok,
    })
}

#[inline]
pub fn clamp_master_gain_db(gain_db: f32) -> f32 {
    if gain_db.is_finite() {
        gain_db.clamp(MASTER_GAIN_MIN_DB, MASTER_GAIN_MAX_DB)
    } else {
        -1.0
    }
}

/// 换包前的事务快照：换包失败时回滚到上一代产物，避免出现"新模型 + 旧/死会话"的混合状态。
struct SwapSnapshot {
    bundle: Arc<Bundle>,
    generation: u64,
    visual_revision: u64,
    fallback_floor_z: f64,
}

/// 换包失败后的回执与降级判定（纯函数，无音频设备亦可回归）。
///
/// 返回 `(receipt, degraded)`：恢复旧会话成功 → `Err(已回滚)` 且不降级；恢复失败 →
/// `Err(已显式静音降级)` 且 `degraded = true`。两条路径**都不会**返回成功。
fn failed_swap_receipt(cause: &str, recovered: Result<(), String>) -> (Result<bool, String>, bool) {
    match recovered {
        Ok(()) => (
            Err(format!(
                "{cause}；已回滚到上一代产物并恢复原音频会话（本次换包未应用，继续试听上一代）"
            )),
            false,
        ),
        Err(e) => (
            Err(format!(
                "{cause}；恢复原音频会话亦失败（{e}），已显式静音降级（本次换包未应用）"
            )),
            true,
        ),
    }
}

/// 换包前的产物几何体检：空几何或含非有限顶点一律拒绝（坏产物不得进入渲染/试听路径）。
fn bundle_geometry_is_valid(bundle: &Bundle) -> bool {
    !bundle.geometry.vertices.is_empty()
        && bundle.geometry.num_triangles() > 0
        && bundle.geometry.vertices.iter().all(|v| v.is_finite())
}

impl AudioBridge {
    /// 启动实时空间音频会话（找不到 WAV 时自动合成内置立体声测试和弦，保证零依赖即开即响）。
    #[allow(dead_code)]
    pub fn start(
        room: &LoadedRoom,
        hrtf_path: Option<&Path>,
        audio_override: Option<&Path>,
        speaker_override: Option<&Path>,
        device_name: Option<String>,
        gain_db: f32,
        no_audio: bool,
    ) -> Self {
        Self::start_for_mode(
            room,
            hrtf_path,
            audio_override,
            speaker_override,
            device_name,
            gain_db,
            no_audio,
            false,
        )
    }

    /// 按初始应用模式启动音频桥接：当 `start_in_baker == true`（例如 `--import` 直接进入 Baker）时，
    /// 不在启动期打开任何 `cpal` 音频设备或启动音频线程，直到用户进入 `AppMode::Renderer` 后再按需启动。
    #[allow(clippy::too_many_arguments)]
    pub fn start_for_mode(
        room: &LoadedRoom,
        hrtf_path: Option<&Path>,
        audio_override: Option<&Path>,
        speaker_override: Option<&Path>,
        device_name: Option<String>,
        gain_db: f32,
        no_audio: bool,
        start_in_baker: bool,
    ) -> Self {
        Self::start_for_mode_with_media(
            room,
            hrtf_path,
            None,
            audio_override,
            speaker_override,
            device_name,
            gain_db,
            no_audio,
            start_in_baker,
        )
    }

    /// 完整启动入口（支持显式 `--media-dir` 媒体资源目录 + `--audio` 单文件覆盖 + Baker 离线启动）。
    #[allow(clippy::too_many_arguments)]
    pub fn start_for_mode_with_media(
        room: &LoadedRoom,
        hrtf_path: Option<&Path>,
        media_dir_override: Option<&Path>,
        audio_override: Option<&Path>,
        speaker_override: Option<&Path>,
        device_name: Option<String>,
        gain_db: f32,
        no_audio: bool,
        start_in_baker: bool,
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

        let (
            track_catalog,
            active_track_idx,
            media_dir,
            media_dir_status,
            media_dir_error,
            active_decoded,
        ) = build_track_catalog_with_media_dir(room, media_dir_override, audio_override);
        let active_track = &track_catalog[active_track_idx];
        let base_tracks_channels = active_decoded.channels.clone();
        let base_tracks_stereo = active_decoded.stereo.clone();
        let base_track_mono = active_decoded.mono.clone();
        let audio_label = active_track.label_en.clone();
        let mut decoded_cache_order = VecDeque::new();
        if track_catalog[active_track_idx].is_loaded() {
            decoded_cache_order.push_back(active_track_idx);
        }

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
            no_audio,
            suspended_in_baker_mode: start_in_baker,
            suspended_for_baker: None,
            active_bundle_path: room.bundle_path.clone(),
            startup_bundle_path: room.bundle_path.clone(),
            is_startup_bundle: true,
            scene,
            master_gain_db: gain_db,
            playing: false,
            audio_label,
            track_catalog,
            active_track_idx: Some(active_track_idx),
            pending_track_idx: None,
            media_dir,
            media_dir_status,
            media_dir_error,
            track_loading_label: None,
            track_decode_request_id: 0,
            track_decode_worker: Mutex::new(None),
            decoded_cache_order,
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
            hrtf_path: hrtf_path.map(Path::to_path_buf),
            device_name: device_name.clone(),
            available_output_devices: Vec::new(),
            output_device_error: None,
            bundle_generation: 1,
            hot_reload: None,
            reload_results: VecDeque::new(),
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
            startup_bundle: Arc::clone(&room.bundle),
            fallback_floor_z,
            stage_anchor_rart,
            stage_fwd_rart,
            mp1_target_rart,
            mp1_floor_z_rart,
            startup_stage_anchor_rart: stage_anchor_rart,
            startup_mp1_target_rart: mp1_target_rart,
            startup_mp1_floor_z_rart: mp1_floor_z_rart,
            startup_stereo_spacing_m: stereo_spacing_m,
            startup_toe_in_deg: toe_in_deg,
            startup_rigs_snapshot: None,
            baker_preview_saved_rigs: None,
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
            if start_in_baker {
                bridge.suspended_for_baker = Some(SuspendedAudioSnapshot {
                    was_playing: false,
                    was_live_input_active: false,
                    tracker_mode: None,
                });
            }
            return bridge;
        }

        // 启动时枚举一次可用输出设备（仅元数据查询，不打开音频流；失败时安全记录错误）
        bridge.refresh_output_devices();

        if start_in_baker {
            // 直接进入 Baker 离线构建模式：零设备打开、零音频线程、零 CPU，
            // 直到进入 Renderer 时由 `resume_from_baker()` 按需创建实时会话。
            bridge.suspended_for_baker = Some(SuspendedAudioSnapshot {
                was_playing: true,
                was_live_input_active: false,
                tracker_mode: None,
            });
            eprintln!(
                "[rart-ar audio] Started in Baker offline mode — real-time SpatialSession deferred until entering Renderer"
            );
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

    /// 当前实时音频引擎是否已为 Baker 离线构建模式硬挂起（与 Renderer 降级重试态严格区分）。
    #[inline]
    pub fn is_audio_suspended(&self) -> bool {
        self.suspended_in_baker_mode
    }

    /// 当前是否有活跃运行中的 `SpatialSession`。
    #[inline]
    pub fn is_audio_active(&self) -> bool {
        self.session.is_some()
    }

    /// 当前实时会话**实际打开**的输出设备名称（会话活跃时返回真实底层设备名，绝不伪装）。
    #[inline]
    pub fn active_output_device_name(&self) -> Option<&str> {
        self.session.as_ref().map(|s| s.device_name())
    }

    /// 刷新系统可用音频输出设备列表（失败时保留已有列表并记录 `output_device_error`，绝不 panic）。
    pub fn refresh_output_devices(&mut self) {
        match list_output_devices() {
            Ok(list) => {
                self.available_output_devices = list;
                self.output_device_error = None;
            }
            Err(e) => {
                self.output_device_error = Some(e);
            }
        }
    }

    /// 当前用户选择的目标输出设备偏好（`None` 表示操作系统默认设备）。
    #[inline]
    pub fn selected_output_device_preference(&self) -> Option<&str> {
        self.device_name.as_deref()
    }

    /// 切换音频输出设备（`None` = 系统默认；`Some(name)` = 指定输出设备）。
    ///
    /// - `--no-audio` 或真正处于 Baker 离线模式（`suspended_in_baker_mode == true`）下：仅更新设备偏好并清空错误，绝不启动音频会话；
    /// - Renderer 降级态且保留有 `suspended_for_baker` 恢复意图时：立即设置新设备并调用 `resume_from_baker()` 尝试一键恢复，无需再点 Retry；
    /// - Renderer 运行态下：若偏好未变且会话健康则直接返回；若 `restart_session` 在释放旧流之前就失败（例如 HRTF 读取失败），
    ///   完好保留当前正在工作的会话；若在释放旧流后失败，尝试回滚原设备，双失败进入降级态时保留恢复意图快照。
    pub fn select_output_device(&mut self, device_name: Option<String>) -> Result<(), String> {
        let normalized = device_name
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());

        if self.no_audio || self.suspended_in_baker_mode {
            self.device_name = normalized;
            self.output_device_error = None;
            return Ok(());
        }

        if self.device_name == normalized && self.session.is_some() {
            self.output_device_error = None;
            return Ok(());
        }

        // M2：处于 Renderer 降级态（`suspended_in_baker_mode == false`）但保留了恢复快照时，
        // 选择新输出设备直接尝试 `resume_from_baker()` 恢复原播放/输入/头追意图。
        if self.session.is_none() && self.suspended_for_baker.is_some() {
            let prev_device_pref = self.device_name.clone();
            self.device_name = normalized;
            self.output_device_error = None;
            return match self.resume_from_baker() {
                Ok(()) => {
                    self.output_device_error = None;
                    Ok(())
                }
                Err(e) => {
                    let err_msg = format!("切换输出设备失败 / Output device switch failed: {e}");
                    self.device_name = prev_device_pref;
                    self.output_device_error = Some(err_msg.clone());
                    Err(err_msg)
                }
            };
        }

        // 若正处于热重载淡变中，先干净恢复用户目标增益，避免重启后增益卡在静音下限
        if let Some(plan) = self.hot_reload.take() {
            self.master_gain_db = plan.restore_db;
        }

        let prev_had_session = self.session.is_some();
        let prev_device_pref = self.device_name.clone();
        let prev_playing = self.playing;
        let prev_gain = self.master_gain_db;
        let prev_live_input = self.live_input_active;
        let prev_tracker = self.live_tracker_mode().or_else(|| {
            if !prev_had_session && self.tracker_ui_mode != HeadTrackerMode::ExternalMouse {
                Some(self.tracker_ui_mode)
            } else {
                None
            }
        });

        self.device_name = normalized;
        self.output_device_error = None;
        let tracks = self.active_tracks_for_session();
        match self.restart_session(tracks, prev_tracker) {
            Ok(()) => {
                self.master_gain_db = prev_gain;
                if let Some(s) = &self.session {
                    s.set_master_gain_db(prev_gain);
                }
                self.init_error = None;
                self.output_device_error = None;
                eprintln!(
                    "[rart-ar audio] Switched output device to {:?}",
                    self.session
                        .as_ref()
                        .map(|s| s.device_name().to_string())
                        .or_else(|| self.device_name.clone())
                );
                Ok(())
            }
            Err(e) => {
                let err_msg = format!("切换输出设备失败 / Output device switch failed: {e}");
                self.device_name = prev_device_pref;
                self.playing = prev_playing;
                self.live_input_active = prev_live_input;
                self.master_gain_db = prev_gain;

                // M1：若 `restart_session` 在释放旧会话前就失败（如 HRTF 读取/解析失败），
                // 旧会话仍然完好运行——直接恢复偏好并报错，绝不破坏当前工作中的会话！
                if self.session.is_some() {
                    if let Some(s) = &self.session {
                        s.set_master_gain_db(prev_gain);
                    }
                    self.output_device_error = Some(err_msg.clone());
                    return Err(err_msg);
                }

                if prev_had_session {
                    let rec_tracks = self.active_tracks_for_session();
                    match self.restart_session(rec_tracks, prev_tracker) {
                        Ok(()) => {
                            if let Some(s) = &self.session {
                                s.set_master_gain_db(prev_gain);
                            }
                            self.init_error = None;
                        }
                        Err(re) => {
                            // 双失败进入降级态：保留恢复意图快照，供后续重连/切换设备完整还原
                            self.suspended_in_baker_mode = false;
                            self.suspended_for_baker = Some(SuspendedAudioSnapshot {
                                was_playing: prev_playing,
                                was_live_input_active: prev_live_input,
                                tracker_mode: prev_tracker,
                            });
                            self.playing = false;
                            self.live_input_active = false;
                            self.enter_degraded_audio(format!(
                                "{err_msg}（回滚原设备失败 / Rollback failed: {re}）"
                            ));
                        }
                    }
                } else {
                    self.playing = false;
                    self.live_input_active = false;
                    self.enter_degraded_audio(err_msg.clone());
                }
                self.output_device_error = Some(err_msg.clone());
                Err(err_msg)
            }
        }
    }

    /// 进入 Baker 离线构建模式：捕获播放 / 实时输入 / 硬件头追快照后彻底释放 `SpatialSession`，
    /// 物理关闭 `cpal` 输出/输入流、`SceneRebuildWorker` 与头追线程（0 dB 静音、0% CPU、0 句柄）。
    pub fn suspend_for_baker(&mut self) {
        // 幂等保护：已在 Baker 挂起态且会话为空时不覆盖原始快照
        if self.suspended_in_baker_mode && self.suspended_for_baker.is_some() && self.session.is_none() {
            self.live_input_active = false;
            self.playing = false;
            return;
        }
        // 若此前在 Renderer 降级态已保留了一份恢复意图快照且会话为空，进入 Baker 时保留该原始意图不覆写
        if !self.suspended_in_baker_mode && self.session.is_none() && self.suspended_for_baker.is_some() {
            self.suspended_in_baker_mode = true;
            self.live_input_active = false;
            self.playing = false;
            self.pending_move = false;
            return;
        }

        // 1. 必须在 drop session 之前捕获真实运行态
        let was_playing = self.playing;
        let was_live_input_active = self.live_input_active;
        let tracker_mode = self.live_tracker_mode().or_else(|| {
            if self.session.is_none() && self.tracker_mode != HeadTrackerMode::ExternalMouse {
                Some(self.tracker_mode)
            } else {
                None
            }
        });

        // 2. 干净取消任何进行中的热重载淡变（恢复用户目标增益，避免留在静音下限）
        if let Some(plan) = self.hot_reload.take() {
            self.master_gain_db = plan.restore_db;
        }

        // 3. 物理释放整个 SpatialSession（关闭 cpal 输出流、实时输入流、重建线程与头追线程）
        let old_session = self.session.take();
        drop(old_session);

        self.live_input_active = false;
        self.playing = false;
        self.pending_move = false;
        self.tracker_mode = HeadTrackerMode::ExternalMouse;
        self.tracker_status = None;
        self.tracker_connected_at = None;
        self.suspended_in_baker_mode = true;
        self.suspended_for_baker = Some(SuspendedAudioSnapshot {
            was_playing,
            was_live_input_active,
            tracker_mode,
        });
        eprintln!(
            "[rart-ar audio] Suspended for Baker offline mode (was_playing={was_playing}, was_live_input={was_live_input_active}, tracker={tracker_mode:?})"
        );
    }

    /// 返回 Renderer 实时试听模式：按当前确认的 `.sabundle` 重建 `SpatialSession`，
    /// 恢复 `master_gain_db`、`rigs`/`placements`/`scene`、`playing`、`channel_routes`、
    /// `live_input` 与硬件头追（设备拔出时干净降级为鼠标模式）。
    ///
    /// 进入时立即清除 `suspended_in_baker_mode = false`；若重启失败，**保留** `suspended_for_baker`
    /// 恢复意图，供用户点击「重试音频」或直接切换新输出设备时完整恢复原状态。
    pub fn resume_from_baker(&mut self) -> Result<(), String> {
        self.suspended_in_baker_mode = false;
        let snap = self.suspended_for_baker;
        if snap.is_none() && self.session.is_some() {
            return Ok(());
        }
        let (was_playing, was_live_input, tracker_mode) = match snap {
            Some(s) => (s.was_playing, s.was_live_input_active, s.tracker_mode),
            None => (!self.no_audio, false, None),
        };
        if self.no_audio {
            self.suspended_for_baker = None;
            self.session = None;
            self.playing = false;
            self.live_input_active = false;
            self.tracker_mode = HeadTrackerMode::ExternalMouse;
            self.tracker_status = None;
            self.tracker_connected_at = None;
            return Ok(());
        }

        self.playing = was_playing;
        self.live_input_active = was_live_input;
        let tracks = self.active_tracks_for_session();
        match self.restart_session(tracks, tracker_mode) {
            Ok(()) => {
                self.suspended_for_baker = None;
                if let Some(s) = &self.session {
                    s.set_master_gain_db(self.master_gain_db);
                }
                self.init_error = None;
                eprintln!(
                    "[rart-ar audio] Resumed real-time SpatialSession for Renderer (playing={}, gain={:.1} dB, live_input={}, tracker={:?})",
                    self.playing, self.master_gain_db, self.live_input_active, self.tracker_mode
                );
                Ok(())
            }
            Err(e) => {
                // 恢复失败：保留原始快照以便「重试音频」或选择新输出设备时仍能恢复 playing / live_input / tracker_mode
                self.suspended_for_baker = snap;
                self.playing = false;
                self.live_input_active = false;
                let cause = format!("恢复实时音频会话失败 / Resume audio failed: {e}");
                self.enter_degraded_audio(cause.clone());
                Err(cause)
            }
        }
    }

    /// 计算当前扬声器 `placements` 的声学中心质心（用于 Renderer 舞台方位/距离与归零朝向）。
    pub fn placements_centroid_rart(&self) -> Option<[f64; 3]> {
        if self.placements.is_empty() {
            return None;
        }
        let n = self.placements.len() as f64;
        let mut sum = [0.0; 3];
        for p in &self.placements {
            sum[0] += p.acoustic_pos_rart[0];
            sum[1] += p.acoustic_pos_rart[1];
            sum[2] += p.acoustic_pos_rart[2];
        }
        Some([sum[0] / n, sum[1] / n, sum[2] / n])
    }

    /// 判断三维点是否严格落在包围盒 `[lo, hi]` 内（含极小容差）。
    fn point_inside_bbox(p: [f64; 3], lo: [f64; 3], hi: [f64; 3]) -> bool {
        const EPS: f64 = 1e-6;
        p[0] >= lo[0] - EPS
            && p[0] <= hi[0] + EPS
            && p[1] >= lo[1] - EPS
            && p[1] <= hi[1] + EPS
            && p[2] >= lo[2] - EPS
            && p[2] <= hi[2] + EPS
    }

    /// 当前活动房间的立体声箱距合法区间 `(min_m, max_m)`：
    /// - 启动房间（如 CR4 大礼堂）沿用 `(1.5, 15.0)`；
    /// - 自定义烘焙房按舞台横向净宽裁剪为 `max = (room_width - 0.5).clamp(0.6, 15.0)`、`min = 0.4.min(max)`，
    ///   防止滑块把音箱推到 2 m 小房墙外。
    pub fn active_room_spacing_bounds_m(&self) -> (f32, f32) {
        if self.is_startup_bundle {
            return (1.5, 15.0);
        }
        let (lo, hi) = bundle_bbox_rart(&self.bundle);
        let ext_x = (hi[0] - lo[0]).abs();
        let ext_y = (hi[1] - lo[1]).abs();
        let right = [-self.stage_fwd_rart[1], self.stage_fwd_rart[0]];
        let room_width = (ext_x * right[0].abs() + ext_y * right[1].abs()).max(0.2);
        let max_sp = ((room_width - 0.5) as f32).clamp(0.6, 15.0);
        let min_sp = 0.4_f32.min(max_sp);
        (min_sp, max_sp)
    }

    /// 计算房间包围盒内部安全留边 `(pad_x, pad_y, pad_z)`，确保音箱与墙面/顶棚保持最小内缩余量。
    fn bbox_interior_padding(lo: [f64; 3], hi: [f64; 3]) -> [f64; 3] {
        let ext_x = (hi[0] - lo[0]).abs().max(0.2);
        let ext_y = (hi[1] - lo[1]).abs().max(0.2);
        let ext_z = (hi[2] - lo[2]).abs().max(0.2);
        [
            0.35_f64.min(ext_x * 0.20),
            0.35_f64.min(ext_y * 0.20),
            0.35_f64.min(ext_z * 0.20),
        ]
    }

    /// 判断点是否严格落在 `[lo + margin, hi - margin]` 内部。
    fn point_inside_bbox_with_margin(p: [f64; 3], lo: [f64; 3], hi: [f64; 3], margin: [f64; 3]) -> bool {
        p[0] >= lo[0] + margin[0]
            && p[0] <= hi[0] - margin[0]
            && p[1] >= lo[1] + margin[1]
            && p[1] <= hi[1] - margin[1]
            && p[2] >= lo[2] + margin[2]
            && p[2] <= hi[2] - margin[2]
    }

    /// 将单只参数化装配严格钳位在房间包围盒 `[lo + pad, hi - pad]` 内部并重新朝向目标点。
    fn clamp_rig_inside_bbox(
        rig: &mut SpeakerRigNode,
        lo: [f64; 3],
        hi: [f64; 3],
        target: [f64; 3],
    ) {
        let pad = Self::bbox_interior_padding(lo, hi);
        let ext_z = (hi[2] - lo[2]).abs().max(0.2);
        let clamp_p = |p: [f64; 3]| -> [f64; 3] {
            [
                clamp_axis(p[0], lo[0] + pad[0], hi[0] - pad[0]),
                clamp_axis(p[1], lo[1] + pad[1], hi[1] - pad[1]),
                clamp_axis(p[2], lo[2] + pad[2], hi[2] - pad[2]),
            ]
        };

        match &mut rig.mount {
            MountAssembly::FloorStand {
                anchor_rart,
                stand_height_m,
                ..
            } => {
                anchor_rart[0] = clamp_axis(anchor_rart[0], lo[0] + pad[0], hi[0] - pad[0]);
                anchor_rart[1] = clamp_axis(anchor_rart[1], lo[1] + pad[1], hi[1] - pad[1]);
                anchor_rart[2] = clamp_axis(lo[2], lo[2], hi[2] - pad[2]);
                let max_stand = ((hi[2] - lo[2]) - 0.55).max(0.30) as f32;
                *stand_height_m = stand_height_m.clamp(0.30, max_stand.max(0.30));
            }
            MountAssembly::WallBracket { anchor_rart, .. } => {
                *anchor_rart = clamp_p(*anchor_rart);
            }
            MountAssembly::CeilingRig {
                ceiling_anchor_rart,
                drop_length_m,
                ..
            } => {
                ceiling_anchor_rart[0] =
                    clamp_axis(ceiling_anchor_rart[0], lo[0] + pad[0], hi[0] - pad[0]);
                ceiling_anchor_rart[1] =
                    clamp_axis(ceiling_anchor_rart[1], lo[1] + pad[1], hi[1] - pad[1]);
                ceiling_anchor_rart[2] = clamp_axis(hi[2] - 0.05, lo[2] + pad[2], hi[2]);
                *drop_length_m = drop_length_m.clamp(0.15, ((ext_z * 0.45) as f32).max(0.15));
            }
            MountAssembly::FreeMount {
                acoustic_pos_rart, ..
            } => {
                *acoustic_pos_rart = clamp_p(*acoustic_pos_rart);
            }
        }
        aim_rig_at_target(rig, target);
        // 终验：若经运动学求值后声学中心或底座仍越界，退化为严格钳位在包围盒内的 FreeMount
        let ev = evaluate_rig_kinematics(rig);
        if !Self::point_inside_bbox(ev.acoustic_pos_rart, lo, hi)
            || !Self::point_inside_bbox(ev.floor_pos_rart, lo, hi)
        {
            let clamped = clamp_p(ev.acoustic_pos_rart);
            rig.mount = MountAssembly::FreeMount {
                acoustic_pos_rart: clamped,
                yaw_deg: 0.0,
                pitch_deg: 0.0,
                roll_deg: 0.0,
            };
            aim_rig_at_target(rig, target);
        }
    }

    /// 按当前 `self.bundle` 的真实几何包围盒重适配舞台锚点、MP1 目标与扬声器装配：
    /// - 切回启动 `RoomPack` 时优先无损还原离开前保存的自定义装配/通道路由/子低延迟快照；
    /// - 切入自定义烘焙房时，若已有自定义装配且全部严格落在目标房间包围盒内（带安全余量），
    ///   直接保留用户自定义装配而不盲目覆盖；否则按新房间尺寸重新生成并严格钳位在包围盒内。
    fn refit_speakers_for_current_bundle(&mut self, is_startup: bool, prev_is_startup: bool) {
        if is_startup {
            self.stage_anchor_rart = self.startup_stage_anchor_rart;
            self.mp1_target_rart = self.startup_mp1_target_rart;
            self.mp1_floor_z_rart = self.startup_mp1_floor_z_rart;
            if prev_is_startup {
                // H1：`startup → startup` 原地重载时保留用户已编辑的自定义装配、通道路由与子低延迟，
                // 绝不因 `startup_rigs_snapshot` 为空而误重置回默认模板！
                let saved_routes = self.channel_routes;
                let saved_sub_delay = self.last_sub_delay_ms;
                if self.custom_rigs_active && !self.rigs.is_empty() {
                    self.sync_rigs_to_audio_internal(false, 0.080);
                    self.channel_routes = saved_routes;
                    self.last_sub_delay_ms = saved_sub_delay;
                } else {
                    self.rebuild_stage_sources_internal(false, 0.080, true);
                    self.channel_routes = saved_routes;
                }
                return;
            }
            if let Some(snap) = self.startup_rigs_snapshot.take() {
                self.stereo_spacing_m = snap.stereo_spacing_m;
                self.toe_in_deg = snap.toe_in_deg;
                self.layout_mode = snap.layout_mode;
                self.rigs = snap.rigs;
                self.custom_rigs_active = snap.custom_rigs_active;
                self.channel_routes = snap.channel_routes;
                if self.custom_rigs_active && !self.rigs.is_empty() {
                    self.sync_rigs_to_audio_internal(false, 0.080);
                    self.channel_routes = snap.channel_routes;
                    self.last_sub_delay_ms = snap.last_sub_delay_ms;
                } else {
                    self.rebuild_stage_sources_internal(false, 0.080, true);
                    self.channel_routes = snap.channel_routes;
                }
            } else {
                self.stereo_spacing_m = self.startup_stereo_spacing_m;
                self.toe_in_deg = self.startup_toe_in_deg;
                self.custom_rigs_active = false;
                self.rebuild_stage_sources_internal(false, 0.080, true);
            }
            return;
        }

        let (lo, hi) = bundle_bbox_rart(&self.bundle);
        let ext_x = (hi[0] - lo[0]).abs().max(0.2);
        let ext_y = (hi[1] - lo[1]).abs().max(0.2);
        let ext_z = (hi[2] - lo[2]).abs().max(0.2);
        let cx = 0.5 * (lo[0] + hi[0]);
        let cy = 0.5 * (lo[1] + hi[1]);
        let pad = Self::bbox_interior_padding(lo, hi);

        // 1. 重算 MP1 听音位与舞台锚点（严格落在 [lo + pad, hi - pad] 内）
        let safe_eye_h = (ext_z - 0.35)
            .min(self.eye_height_seated_m)
            .max((ext_z * 0.45).min(0.65));
        let mp1_z = clamp_axis(lo[2] + safe_eye_h, lo[2] + 0.05, hi[2] - 0.05);
        self.mp1_floor_z_rart = lo[2];
        self.mp1_target_rart = [cx, cy, mp1_z];

        let shift = 2.5_f64.min(0.35 * ext_x);
        let sx = clamp_axis(
            cx - self.stage_fwd_rart[0] * shift,
            lo[0] + pad[0],
            hi[0] - pad[0],
        );
        let sy = clamp_axis(
            cy - self.stage_fwd_rart[1] * shift,
            lo[1] + pad[1],
            hi[1] - pad[1],
        );
        self.stage_anchor_rart = [sx, sy, lo[2]];

        // H1：若用户处于自定义装配模式且全部现存装配已经严格位于新房间包围盒内（带内缩余量），
        // 直接保留用户的自定义装配，绝不因为 `prev_is_startup` 而盲目覆写！
        let fit_margin = [
            pad[0].min(0.05),
            pad[1].min(0.05),
            pad[2].min(0.05),
        ];
        if self.custom_rigs_active && !self.rigs.is_empty() {
            let all_custom_fit = self.rigs.iter().all(|r| {
                let ev = evaluate_rig_kinematics(r);
                Self::point_inside_bbox_with_margin(ev.acoustic_pos_rart, lo, hi, fit_margin)
                    && Self::point_inside_bbox(ev.floor_pos_rart, lo, hi)
            });
            if all_custom_fit {
                self.sync_rigs_to_audio_internal(false, 0.080);
                return;
            }
        }

        // 2. 若任一现存扬声器落在自定义房包围盒外，或刚从启动房切换过来（非适配自定义装配），则按新房间尺寸重新拟合装配
        let any_outside = self.placements.is_empty()
            || self.rigs.is_empty()
            || self.placements.iter().any(|p| {
                !Self::point_inside_bbox(p.acoustic_pos_rart, lo, hi)
                    || !Self::point_inside_bbox(p.floor_pos_rart, lo, hi)
            })
            || self
                .scene
                .sources
                .iter()
                .any(|s| !Self::point_inside_bbox(s.pos, lo, hi));
        if !(any_outside || prev_is_startup) {
            return;
        }

        let active_spk = self.active_speaker().cloned();
        let raw_kind = active_spk
            .as_ref()
            .map(|s| s.visual_kind)
            .unwrap_or(SpeakerVisualKind::GenericMonitor);
        // 矮房（< 4 m）自动把大型舞台吊挂线阵替换为标准监听箱体，避免 3.25 m 线阵穿出天花板
        let visual_kind = if raw_kind == SpeakerVisualKind::JblVtxA8B18LineArray && ext_z < 4.0 {
            SpeakerVisualKind::GenericMonitor
        } else {
            raw_kind
        };
        let spk_key = active_spk.as_ref().map(speaker_entry_key);
        let (min_sp, max_sp) = self.active_room_spacing_bounds_m();
        let fit_spacing = ((ext_x.min(ext_y) * 0.55) as f32).clamp(min_sp, max_sp);
        let fit_toe = self.toe_in_deg.clamp(5.0, 35.0);
        let mut fitted_rigs = generate_template_rigs(
            &self.bundle,
            self.fallback_floor_z,
            self.stage_anchor_rart,
            self.stage_fwd_rart,
            self.mp1_target_rart,
            self.layout_mode,
            fit_spacing,
            fit_toe,
            self.base_gain_db + visual_kind.relative_preamp_db(),
            visual_kind,
            spk_key,
        );

        for rig in &mut fitted_rigs {
            Self::clamp_rig_inside_bbox(rig, lo, hi, self.mp1_target_rart);
        }

        self.stereo_spacing_m = fit_spacing;
        self.rigs = fitted_rigs;
        self.custom_rigs_active = true;
        self.sync_rigs_to_audio_internal(false, 0.080);
    }

    /// 在 Baker 导入模型内显式初始化/适配扬声器预览布局：
    /// 先备份当前 Renderer 确认房间的全部音箱与舞台锚点，再按导入模型真实包围盒 `[lo, hi]`
    /// 生成并严格钳位扬声器装配（音频挂起态绝不触发会话重启）。
    pub fn preview_fit_rigs_for_imported_bbox(&mut self, lo: [f64; 3], hi: [f64; 3]) {
        if self.baker_preview_saved_rigs.is_none() {
            self.baker_preview_saved_rigs = Some(BakerPreviewRigsSnapshot {
                rigs: self.rigs.clone(),
                custom_rigs_active: self.custom_rigs_active,
                channel_routes: self.channel_routes,
                last_sub_delay_ms: self.last_sub_delay_ms,
                stereo_spacing_m: self.stereo_spacing_m,
                toe_in_deg: self.toe_in_deg,
                layout_mode: self.layout_mode,
                stage_anchor_rart: self.stage_anchor_rart,
                mp1_target_rart: self.mp1_target_rart,
                mp1_floor_z_rart: self.mp1_floor_z_rart,
            });
        }

        let ext_x = (hi[0] - lo[0]).abs().max(0.2);
        let ext_y = (hi[1] - lo[1]).abs().max(0.2);
        let ext_z = (hi[2] - lo[2]).abs().max(0.2);
        let cx = 0.5 * (lo[0] + hi[0]);
        let cy = 0.5 * (lo[1] + hi[1]);
        let pad = Self::bbox_interior_padding(lo, hi);

        let safe_eye_h = (ext_z - 0.35)
            .min(self.eye_height_seated_m)
            .max((ext_z * 0.45).min(0.65));
        let mp1_z = clamp_axis(lo[2] + safe_eye_h, lo[2] + 0.05, hi[2] - 0.05);
        self.mp1_floor_z_rart = lo[2];
        self.mp1_target_rart = [cx, cy, mp1_z];

        let shift = 2.5_f64.min(0.35 * ext_x);
        let sx = clamp_axis(
            cx - self.stage_fwd_rart[0] * shift,
            lo[0] + pad[0],
            hi[0] - pad[0],
        );
        let sy = clamp_axis(
            cy - self.stage_fwd_rart[1] * shift,
            lo[1] + pad[1],
            hi[1] - pad[1],
        );
        self.stage_anchor_rart = [sx, sy, lo[2]];

        let active_spk = self.active_speaker().cloned();
        let raw_kind = active_spk
            .as_ref()
            .map(|s| s.visual_kind)
            .unwrap_or(SpeakerVisualKind::GenericMonitor);
        let visual_kind = if raw_kind == SpeakerVisualKind::JblVtxA8B18LineArray && ext_z < 4.0 {
            SpeakerVisualKind::GenericMonitor
        } else {
            raw_kind
        };
        let spk_key = active_spk.as_ref().map(speaker_entry_key);
        let max_sp = ((ext_x.min(ext_y) - 0.5) as f32).clamp(0.6, 15.0);
        let min_sp = 0.4_f32.min(max_sp);
        let fit_spacing = ((ext_x.min(ext_y) * 0.55) as f32).clamp(min_sp, max_sp);
        let fit_toe = self.toe_in_deg.clamp(5.0, 35.0);

        let mut fitted_rigs = generate_template_rigs(
            &self.bundle,
            lo[2],
            self.stage_anchor_rart,
            self.stage_fwd_rart,
            self.mp1_target_rart,
            self.layout_mode,
            fit_spacing,
            fit_toe,
            self.base_gain_db + visual_kind.relative_preamp_db(),
            visual_kind,
            spk_key,
        );
        for rig in &mut fitted_rigs {
            Self::clamp_rig_inside_bbox(rig, lo, hi, self.mp1_target_rart);
        }

        self.stereo_spacing_m = fit_spacing;
        self.rigs = fitted_rigs;
        self.custom_rigs_active = true;
        self.sync_rigs_to_audio_internal(false, 0.080);
    }

    /// 未烘焙返回 Renderer 时恢复 Baker 预览前备份的确认房间扬声器状态。
    pub fn restore_rigs_after_baker_preview(&mut self) {
        let Some(snap) = self.baker_preview_saved_rigs.take() else {
            return;
        };
        self.stage_anchor_rart = snap.stage_anchor_rart;
        self.mp1_target_rart = snap.mp1_target_rart;
        self.mp1_floor_z_rart = snap.mp1_floor_z_rart;
        self.stereo_spacing_m = snap.stereo_spacing_m;
        self.toe_in_deg = snap.toe_in_deg;
        self.layout_mode = snap.layout_mode;
        self.rigs = snap.rigs;
        self.custom_rigs_active = snap.custom_rigs_active;
        self.channel_routes = snap.channel_routes;
        if self.custom_rigs_active && !self.rigs.is_empty() {
            self.sync_rigs_to_audio_internal(false, 0.080);
            self.channel_routes = snap.channel_routes;
            self.last_sub_delay_ms = snap.last_sub_delay_ms;
        } else {
            self.rebuild_stage_sources_internal(false, 0.080, true);
            self.channel_routes = snap.channel_routes;
        }
    }

    /// 显式晋升了新的烘焙产物时丢弃旧 Baker 预览备份。
    pub fn discard_baker_preview_saved_rigs(&mut self) {
        self.baker_preview_saved_rigs = None;
    }

    /// 将一份已烘焙并校验通过的 `.sabundle` 提升为 Renderer 当前确认声学场景。
    ///
    /// - 用于在 Baker 中点击「进入 Renderer 试听 / Open in Renderer」，或在 Renderer 内切换 A/B 快照；
    /// - 若当前处于 Baker 挂起态：只原子更新 `bundle` / `active_bundle_path` / `bundle_generation` /
    ///   `fallback_floor_z` 与扬声器适配，随后由 `OnEnter(AppMode::Renderer)` 中的 `resume_from_baker()` 一次性开启会话；
    /// - 若当前已在 Renderer 运行：立即原子切换 `SpatialSession` 并恢复主增益（失败则回滚到上一代产物）。
    pub fn load_confirmed_bundle_for_renderer(
        &mut self,
        bundle_path: &Path,
    ) -> Result<([f64; 6], usize), String> {
        let bundle = Bundle::read(bundle_path)
            .map_err(|e| format!("读取确认产物 {} 失败: {e}", bundle_path.display()))?;
        if !bundle_geometry_is_valid(&bundle) {
            return Err(format!(
                "产物 {} 几何非法（空几何或含非有限顶点）",
                bundle_path.display()
            ));
        }
        let prepared = prepare_hot_reload(Arc::new(bundle))?;
        if !prepared.room_cache_ok {
            return Err("RoomAcousticsCache 构建失败，拒绝加载到 Renderer".into());
        }
        let is_startup = bundle_path == self.startup_bundle_path;
        self.apply_confirmed_bundle_inner(
            prepared,
            bundle_path.to_path_buf(),
            is_startup,
        )
    }

    /// 将已在后台完成校验与 `RoomAcousticsCache` 预热的 `.sabundle` 提升为 Renderer 当前确认声学场景
    /// （供 Renderer 异步磁盘产物加载系统直接调用，主线程零磁盘 I/O）。
    pub fn apply_prepared_bundle_for_renderer(
        &mut self,
        prepared: HotReloadPrepared,
        bundle_path: PathBuf,
    ) -> Result<([f64; 6], usize), String> {
        if !bundle_geometry_is_valid(&prepared.bundle) {
            return Err(format!(
                "产物 {} 几何非法（空几何或含非有限顶点）",
                bundle_path.display()
            ));
        }
        if !prepared.room_cache_ok {
            return Err("RoomAcousticsCache 构建失败，拒绝加载到 Renderer".into());
        }
        let is_startup = canonical_opt(&bundle_path)
            .zip(canonical_opt(&self.startup_bundle_path))
            .map(|(a, b)| a == b)
            .unwrap_or_else(|| bundle_path == self.startup_bundle_path);
        self.apply_confirmed_bundle_inner(prepared, bundle_path, is_startup)
    }

    /// 在 Renderer 中切回启动时加载的原始 `RoomPack` `.sabundle`（例如从自定义烘焙房回到 CR4 礼堂）。
    pub fn restore_startup_bundle_for_renderer(&mut self) -> Result<([f64; 6], usize), String> {
        let prepared = prepare_hot_reload(Arc::clone(&self.startup_bundle))?;
        if !prepared.room_cache_ok {
            return Err("原始房间 RoomAcousticsCache 构建失败".into());
        }
        let path = self.startup_bundle_path.clone();
        self.apply_confirmed_bundle_inner(prepared, path, true)
    }

    fn apply_confirmed_bundle_inner(
        &mut self,
        prepared: HotReloadPrepared,
        bundle_path: PathBuf,
        is_startup: bool,
    ) -> Result<([f64; 6], usize), String> {
        if let Some(plan) = self.hot_reload.take() {
            self.master_gain_db = plan.restore_db;
        }
        let prev_bundle = Arc::clone(&self.bundle);
        let prev_path = self.active_bundle_path.clone();
        let prev_is_startup = self.is_startup_bundle;
        let prev_gen = self.bundle_generation;
        let prev_vis = self.visual_revision;
        let prev_floor = self.fallback_floor_z;
        let prev_stage_anchor = self.stage_anchor_rart;
        let prev_mp1_target = self.mp1_target_rart;
        let prev_mp1_floor = self.mp1_floor_z_rart;
        let prev_spacing = self.stereo_spacing_m;
        let prev_toe = self.toe_in_deg;
        let prev_layout_mode = self.layout_mode;
        let prev_custom_rigs = self.custom_rigs_active;
        let prev_rigs = self.rigs.clone();
        let prev_placements = self.placements.clone();
        let prev_scene = self.scene.clone();
        let prev_dirs = self.source_directivities.clone();
        let prev_dsp = self.source_dsp.clone();
        let prev_channel_routes = self.channel_routes;
        let prev_last_sub_delay_ms = self.last_sub_delay_ms;
        let prev_startup_rigs_snapshot = self.startup_rigs_snapshot.clone();
        let prev_tracker = self.live_tracker_mode();

        // H1：离开原始启动房（如 CR4）前保存其当前装配、通道路由与子低对齐延迟，返回时无损恢复
        if prev_is_startup && !is_startup {
            self.startup_rigs_snapshot = Some(StartupRoomRigsSnapshot {
                rigs: self.rigs.clone(),
                custom_rigs_active: self.custom_rigs_active,
                channel_routes: self.channel_routes,
                last_sub_delay_ms: self.last_sub_delay_ms,
                stereo_spacing_m: self.stereo_spacing_m,
                toe_in_deg: self.toe_in_deg,
                layout_mode: self.layout_mode,
            });
        }

        self.bundle = Arc::clone(&prepared.bundle);
        self.active_bundle_path = bundle_path;
        self.is_startup_bundle = is_startup;
        self.bundle_generation = self.bundle_generation.wrapping_add(1).max(2);
        self.visual_revision = self.visual_revision.wrapping_add(1);
        let (lo, _) = bundle_bbox_rart(&self.bundle);
        self.fallback_floor_z = lo[2];

        // 按新房间包围盒重适配舞台锚点、MP1 与扬声器装配（避免旧房间坐标悬在新房间外部）
        self.refit_speakers_for_current_bundle(is_startup, prev_is_startup);

        // 仅在非 Baker 挂起态且允许音频时立即重建会话；若仍在挂起态则留给 resume_from_baker 一次启动
        if !self.is_audio_suspended() && !self.no_audio {
            let tracks = self.active_tracks_for_session();
            if let Err(e) = self.restart_session(tracks, prev_tracker) {
                self.bundle = prev_bundle;
                self.active_bundle_path = prev_path;
                self.is_startup_bundle = prev_is_startup;
                self.bundle_generation = prev_gen;
                self.visual_revision = prev_vis;
                self.fallback_floor_z = prev_floor;
                self.stage_anchor_rart = prev_stage_anchor;
                self.mp1_target_rart = prev_mp1_target;
                self.mp1_floor_z_rart = prev_mp1_floor;
                self.stereo_spacing_m = prev_spacing;
                self.toe_in_deg = prev_toe;
                self.layout_mode = prev_layout_mode;
                self.custom_rigs_active = prev_custom_rigs;
                self.rigs = prev_rigs;
                self.placements = prev_placements;
                self.scene = prev_scene;
                self.source_directivities = prev_dirs;
                self.source_dsp = prev_dsp;
                self.channel_routes = prev_channel_routes;
                self.last_sub_delay_ms = prev_last_sub_delay_ms;
                self.startup_rigs_snapshot = prev_startup_rigs_snapshot;
                let rec_tracks = self.active_tracks_for_session();
                match self.restart_session(rec_tracks, prev_tracker) {
                    Ok(()) => {
                        if let Some(s) = &self.session {
                            s.set_master_gain_db(self.master_gain_db);
                        }
                    }
                    Err(_) => {
                        self.enter_degraded_audio(format!("切换 Renderer 产物失败: {e}"));
                    }
                }
                return Err(format!("切换 Renderer 产物失败: {e}"));
            }
            if let Some(s) = &self.session {
                s.set_master_gain_db(self.master_gain_db);
            }
            self.init_error = None;
        }
        Ok((prepared.t60_s, prepared.tri_count))
    }

    pub fn set_playing(&mut self, playing: bool) {
        self.playing = playing;
        if !self.is_audio_suspended() {
            if let Some(s) = &self.session {
                s.set_playing(playing);
            }
        }
    }

    pub fn set_master_gain_db(&mut self, gain_db: f32) {
        let clamped = clamp_master_gain_db(gain_db);
        self.master_gain_db = clamped;
        // 09：换包淡变期间会话增益由状态机独占——只更新淡变目标，避免中途直写造成增益跳变。
        if let Some(plan) = self.hot_reload.as_mut() {
            plan.restore_db = clamped;
            return;
        }
        if !self.is_audio_suspended() {
            if let Some(s) = &self.session {
                s.set_master_gain_db(clamped);
            }
        }
    }

    // ───────────── Phase 3C：`.sabundle` 热重载（零爆音等功率增益斜坡） ─────────────

    /// 当前房间声学产物（只读）。
    pub fn bundle(&self) -> &Arc<Bundle> {
        &self.bundle
    }

    /// 是否正处于热重载过程中。
    pub fn hot_reload_active(&self) -> bool {
        self.hot_reload.is_some()
    }

    /// 提交一份已校验的烘焙产物：立即开始增益淡出，随后在 `tick_hot_reload` 中换包并淡入。
    ///
    /// 06：本方法只把产物置为 **staged** 并立即返回，**不代表已应用**；真正的应用/失败结果由
    /// `take_reload_result` 在换包（Swap）后给出，调用方不得在拿到回执前把试听标为成功。
    ///
    /// 09：已存在进行中的热重载计划时**明确拒绝重入**（不覆盖、不排队），调用方应等
    /// `hot_reload_active()` 归零后再提交。
    #[allow(dead_code)]
    pub fn stage_hot_reload(&mut self, prepared: HotReloadPrepared) -> Result<(), String> {
        if let Some(plan) = self.hot_reload.as_ref() {
            return Err(format!(
                "已有进行中的 `.sabundle` 热重载计划（相位 {:?}），已拒绝重入；请等待当前换包完成后再提交",
                plan.phase
            ));
        }
        if !prepared.room_cache_ok {
            return Err("RoomAcousticsCache 构建失败，已拒绝热替换（保持当前声学产物）".into());
        }
        let restore_db = self.master_gain_db;
        self.hot_reload = Some(HotReloadPlan {
            prepared,
            phase: HotReloadPhase::FadeOut,
            restore_db,
            fade_db: restore_db,
        });
        Ok(())
    }

    /// 每帧推进热重载状态机（由 `sync_audio_system` 调用）。
    ///
    /// 返回 `true` **仅**表示本帧换包成功、产物已进入渲染路径（有会话则为音频会话切换，
    /// 无设备则为仅更新模型）；换包失败时返回 `false`，不得据此显示"已应用"。
    pub fn tick_hot_reload(&mut self) -> bool {
        let Some(plan) = self.hot_reload.as_mut() else {
            return false;
        };
        match plan.phase {
            HotReloadPhase::FadeOut => {
                plan.fade_db = (plan.fade_db - HOT_RELOAD_FADE_STEP_DB).max(MASTER_GAIN_MIN_DB);
                let g = plan.fade_db;
                if let Some(s) = &self.session {
                    s.set_master_gain_db(g);
                }
                if plan.fade_db <= MASTER_GAIN_MIN_DB + 1e-3 {
                    plan.phase = HotReloadPhase::Swap;
                }
                false
            }
            HotReloadPhase::Swap => {
                // 交换产物 + 重建会话（此时主增益已在静音下限，切换不产生爆音）
                let Some(plan) = self.hot_reload.take() else {
                    return false;
                };
                let HotReloadPlan {
                    prepared,
                    restore_db,
                    ..
                } = plan;
                let outcome = self.apply_hot_bundle(&prepared);
                // 06：每次 Swap 恰好一条回执——失败也必须留痕，绝不静默成功
                self.push_reload_result(outcome.clone());
                if let Some(s) = &self.session {
                    s.set_master_gain_db(MASTER_GAIN_MIN_DB);
                }
                // 无论成败都用淡入把增益平滑拉回目标值（失败时模型已回滚/已降级，避免增益跳变）
                self.hot_reload = Some(HotReloadPlan {
                    prepared,
                    phase: HotReloadPhase::FadeIn,
                    restore_db,
                    fade_db: MASTER_GAIN_MIN_DB,
                });
                outcome.is_ok()
            }
            HotReloadPhase::FadeIn => {
                plan.fade_db = (plan.fade_db + HOT_RELOAD_FADE_STEP_DB).min(plan.restore_db);
                let g = plan.fade_db;
                if let Some(s) = &self.session {
                    s.set_master_gain_db(g);
                }
                if plan.fade_db >= plan.restore_db - 1e-3 {
                    self.master_gain_db = plan.restore_db;
                    self.hot_reload = None;
                }
                false
            }
        }
    }

    /// 取走一条换包回执，按产生顺序返回：
    ///
    /// - `Ok(true)`：换包成功且**音频会话已切换到新产物**；
    ///   （提交的产物与当前 `Arc` 相同时无需重开设备，会话本就在渲染该产物，同样算切换成功）
    /// - `Ok(false)`：**无音频设备**（`--no-audio` 或初始化失败），仅更新了模型，不得视作音频已应用；
    /// - `Err(msg)`：换包失败，已回滚到上一代产物并恢复原会话，或已**显式静音降级**；必然不是成功。
    ///
    /// 每次 `Swap` 恰好产生一条；`stage_hot_reload` 的同步拒绝（重入 / 缓存失败）不产生回执，
    /// 直接以 `Err` 返回给提交方。无人取走时只保留最近 `MAX_PENDING_RELOAD_RESULTS` 条。
    #[allow(dead_code)]
    pub fn take_reload_result(&mut self) -> Option<Result<bool, String>> {
        self.reload_results.pop_front()
    }

    /// 换包回执入队（内部：每次 Swap 一条）。
    fn push_reload_result(&mut self, result: Result<bool, String>) {
        if self.reload_results.len() >= MAX_PENDING_RELOAD_RESULTS {
            // 无人取走时只保留最近若干条（旧回执已过时），避免无界增长
            self.reload_results.pop_front();
        }
        self.reload_results.push_back(result);
    }

    /// 换包前事务快照（失败时按此回滚）。
    fn swap_snapshot(&self) -> SwapSnapshot {
        SwapSnapshot {
            bundle: Arc::clone(&self.bundle),
            generation: self.bundle_generation,
            visual_revision: self.visual_revision,
            fallback_floor_z: self.fallback_floor_z,
        }
    }

    fn restore_swap_snapshot(&mut self, snapshot: SwapSnapshot) {
        self.bundle = snapshot.bundle;
        self.bundle_generation = snapshot.generation;
        self.visual_revision = snapshot.visual_revision;
        self.fallback_floor_z = snapshot.fallback_floor_z;
    }

    /// 当前布局与自定义装配下应由会话渲染的音轨（换包重建、曲目热切换与失败回滚共用）。
    fn active_tracks_for_session(&self) -> Vec<TrackAudio> {
        if self.custom_rigs_active && !self.rigs.is_empty() {
            return build_tracks_for_rig_count(
                self.rigs.len(),
                self.layout_mode,
                true,
                &self.base_tracks_channels,
                &self.base_tracks_stereo,
                &self.base_track_mono,
            );
        }
        let is_line_array = self
            .active_speaker()
            .map(|s| s.is_line_array_rig())
            .unwrap_or(false);
        build_tracks_for_stage(
            self.layout_mode,
            is_line_array,
            &self.base_tracks_channels,
            &self.base_tracks_stereo,
            &self.base_track_mono,
        )
    }

    /// 当前会话上真实挂载的硬件头追模式（`None` = 鼠标 / 无会话）。
    ///
    /// **必须在丢失 `session` 之前调用**：`is_hardware_tracker_active()` 依赖会话内的
    /// tracker 句柄，一旦 `self.session = None` 就再也无法反查（H1 根因）。
    fn live_tracker_mode(&self) -> Option<HeadTrackerMode> {
        if self.is_hardware_tracker_active() {
            Some(self.tracker_mode)
        } else {
            None
        }
    }

    /// 显式静音降级：丢弃会话、记录原因，并**清空一切"已连接"头追状态**。
    ///
    /// HUD 只能看到 `tracker_status` / `tracker_connected_at`，降级后若不清空就会渲染
    /// 一个早已失效的绿色"已连接"徽标。用户的头追意图保留在 `tracker_ui_mode` 里，
    /// 供 [`Self::retry_audio_session`] 重连时复用。
    fn enter_degraded_audio(&mut self, cause: String) {
        self.session = None;
        self.init_error = Some(cause.clone());
        self.tracker_mode = HeadTrackerMode::ExternalMouse;
        self.tracker_status = None;
        self.tracker_connected_at = None;
        self.tracker_error = Some(format!(
            "音频会话不可用 / Audio session unavailable: {cause}"
        ));
        eprintln!("[rart-ar audio] {cause} → 已显式静音降级（本次换包不计为已应用）");
    }

    /// 换包失败收尾：回滚模型 → 尝试恢复旧音频会话；恢复不成则**显式静音降级**。
    /// 任何情况下都返回 `Err`（失败的换包绝不报告为成功）。
    ///
    /// `desired_tracker` 是换包前捕获的硬件头追模式：回滚路径同样要 reconnect
    /// RP2040 / OpenTrack / JSONL，否则一次次失败的换包就会静默把头追降级成鼠标。
    fn finalize_failed_swap(
        &mut self,
        snapshot: SwapSnapshot,
        cause: String,
        desired_tracker: Option<HeadTrackerMode>,
    ) -> Result<bool, String> {
        self.restore_swap_snapshot(snapshot);
        let tracks = self.active_tracks_for_session();
        let recovered = self.restart_session(tracks, desired_tracker);
        let (receipt, degraded) = failed_swap_receipt(&cause, recovered);
        if degraded {
            self.enter_degraded_audio(cause);
        } else {
            self.init_error = None;
            eprintln!("[rart-ar audio] {cause}；已回滚到上一代产物并恢复原音频会话");
        }
        receipt
    }

    /// 实际换包：替换 `Arc<Bundle>`、推进代数并按当前状态重建音频会话（保持音轨/DSP/路由）。
    ///
    /// 返回 `Ok(true)` 音频会话已重建并渲染新产物；`Ok(false)` 无音频设备、仅更新模型；
    /// `Err` 换包失败（已回滚模型并尝试恢复旧会话，恢复不成则显式静音降级），不得当作已应用。
    fn apply_hot_bundle(&mut self, prepared: &HotReloadPrepared) -> Result<bool, String> {
        if !bundle_geometry_is_valid(&prepared.bundle) {
            return Err(format!(
                "新烘焙产物几何非法（空几何或含非有限顶点，{} 三角形），已拒绝换包（保持当前声学产物）",
                prepared.bundle.geometry.num_triangles()
            ));
        }
        let new_bundle = Arc::clone(&prepared.bundle);
        if Arc::ptr_eq(&new_bundle, &self.bundle) {
            // 同一产物：会话（若有）已在渲染该产物，无需重开设备
            self.bundle_generation += 1;
            return Ok(self.session.is_some());
        }
        // H1：换包 / 回滚都会丢弃旧会话，头追模式必须在此之前捕获，
        // 否则 `is_hardware_tracker_active()` 在回滚时已经看不到任何句柄。
        let prev_tracker = self.live_tracker_mode();
        let snapshot = self.swap_snapshot();
        self.bundle = new_bundle;
        self.bundle_generation += 1;
        self.visual_revision += 1;
        // 新产物可能改变房间尺度 → 更新兜底地面高度
        let (lo, _hi) = bundle_bbox_rart(&self.bundle);
        self.fallback_floor_z = lo[2];
        if self.session.is_none() {
            if self.no_audio {
                // `--no-audio`：仅更新模型，回执 Ok(false)，不得宣称音频已切换
                return Ok(false);
            }
            if self.init_error.is_some() {
                // M4：上一次换包/启动已降级（设备暂时不可用）。此处**先尝试重新拉起会话**
                // 而不是永久返回 `Ok(false)`，让热重载顺带把音频救回来。
                let active_tracks = self.active_tracks_for_session();
                return match self.restart_session(active_tracks, prev_tracker) {
                    Ok(()) => {
                        self.init_error = None;
                        Ok(true)
                    }
                    Err(e) => {
                        // 仍然失败：回滚模型并进入显式静音降级（不留过期"已连接"状态）
                        self.restore_swap_snapshot(snapshot);
                        let cause =
                            format!("`.sabundle` 换包后在降级态重建音频会话仍然失败: {e}");
                        self.enter_degraded_audio(cause.clone());
                        Err(cause)
                    }
                };
            }
            return Ok(false);
        }
        let active_tracks = self.active_tracks_for_session();
        match self.restart_session(active_tracks, prev_tracker) {
            Ok(()) => {
                self.init_error = None;
                Ok(true)
            }
            Err(e) => self.finalize_failed_swap(
                snapshot,
                format!("`.sabundle` 换包失败（重建音频会话）: {e}"),
                prev_tracker,
            ),
        }
    }

    /// 用当前 `bundle` / 场景 / DSP / 音轨重建音频会话（热重载专用）。
    ///
    /// # 顺序与状态恢复（Phase 3C H4 / M1 / M2 / M5）
    /// 1. **先** `self.session = None` 丢弃旧流（独占模式 / ASIO 设备不允许同一时刻两次打开，
    ///    后开必失败），再 `SpatialSession::start(...)` 打开新流；
    /// 2. 恢复 `playing` 播放态与硬件头追连接（RP2040 / OpenTrack / JSONL）；
    /// 3. 头追重连失败时清空 `tracker_status` / `tracker_connected_at` 并回退 `ExternalMouse`，
    ///    避免 HUD 显示过期的"已连接"绿灯。
    ///
    /// `desired_tracker`：调用方在**丢弃旧会话前**捕获的硬件头追模式（H1）。回滚路径上
    /// `self.session` 已经是 `None`，无法再从会话反查，必须由调用方显式传入，否则
    /// RP2040 / OpenTrack / JSONL 永远不会被重连；`None` 时回退为读取当前会话。
    fn restart_session(
        &mut self,
        tracks: Vec<TrackAudio>,
        desired_tracker: Option<HeadTrackerMode>,
    ) -> Result<(), String> {
        // `--no-audio` 是硬约束：任何重建路径（热重载 / 回滚 / 手动重连）都不得偷偷开设备。
        if self.no_audio {
            return Err("音频已被 --no-audio 禁用 / Audio disabled via --no-audio".into());
        }
        let hrtf_file = resolve_hrtf_path(self.hrtf_path.as_deref())?;
        let hrtf_bytes = std::fs::read(&hrtf_file)
            .map_err(|e| format!("读取 HRTF 文件 {} 失败: {e}", hrtf_file.display()))?;
        let hrtf = Arc::new(
            Map::parse(&hrtf_bytes)
                .map_err(|e| format!("解析 HRTF 文件 {} 失败: {e}", hrtf_file.display()))?,
        );
        // —— 重建前快照：播放态 + 硬件头追模式（必须在丢弃旧 session 之前读取）——
        let was_playing = self.playing;
        let was_live_input = self.live_input_active;
        // 显式传入的模式优先（回滚路径），否则在丢弃会话前反查当前硬件头追。
        let tracker_mode = desired_tracker.or_else(|| self.live_tracker_mode());
        let init_q = rart_core::pose::math::Quat::from_ypr_deg(self.last_tracker_ref_yaw_deg, 0.0, 0.0);
        let gain_lin = 10.0f32.powf(MASTER_GAIN_MIN_DB / 20.0);
        // ⚠️ 先释放旧流：独占模式（WASAPI/ASIO/CoreAudio）下同时打开会直接失败
        let old_session = self.session.take();
        drop(old_session);
        let session = SpatialSession::start(SpatialSessionConfig {
            device_name: self.device_name.clone(),
            bundle: Arc::clone(&self.bundle),
            hrtf,
            initial_scene: self.scene.clone(),
            source_directivities: self.source_directivities.clone(),
            source_dsp: self.source_dsp.clone(),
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
        session.set_listener_position(self.scene.listener);
        // 恢复播放态（否则热重载后音乐会静默停止）
        session.set_playing(was_playing);
        self.playing = was_playing;
        // 恢复通道路由与实时输入（若此前已挂载）
        for (i, r) in self.channel_routes.iter().enumerate() {
            session.set_channel_route(i, *r);
        }
        self.session = Some(session);
        // 恢复硬件头追（先清陈旧错误，重连失败则保留新的 tracker_error 供 HUD 展示）
        self.tracker_status = None;
        self.tracker_connected_at = None;
        self.tracker_error = None;
        if let Some(mode) = tracker_mode {
            let ref_yaw = self.last_tracker_ref_yaw_deg;
            self.connect_tracker(mode, ref_yaw);
            if self.tracker_error.is_some() {
                eprintln!(
                    "[rart-ar audio] 热重载后头追重连失败（已回退鼠标模式）: {}",
                    self.tracker_error.clone().unwrap_or_default()
                );
                self.tracker_status = None;
                self.tracker_connected_at = None;
            }
        }
        if was_live_input {
            let dev = self.selected_input_device.clone();
            let req_ch = self.requested_input_channels;
            let routes = self.channel_routes;
            if let Some(s) = self.session.as_mut() {
                match s.start_live_input(dev.as_deref(), req_ch) {
                    Ok(info) => {
                        for (si, &r) in routes.iter().enumerate() {
                            s.set_channel_route(si, r);
                        }
                        self.live_input_active = true;
                        self.live_input_device_label = Some(format!(
                            "{} ({:.0} Hz, max {} ch)",
                            info.name, info.default_fs, info.max_channels
                        ));
                    }
                    Err(e) => {
                        self.live_input_active = false;
                        self.live_input_error = Some(e);
                    }
                }
            }
        }
        Ok(())
    }

    /// 手动重连音频会话（M4：初始化失败 / 换包降级后由 HUD 的「重连音频 / Retry Audio」调用）。
    ///
    /// - 若存在未消费的 `suspended_for_baker` 快照（此前 `resume_from_baker()` 失败），直接委托给
    ///   [`Self::resume_from_baker`] 以完整恢复原 `playing` / `live_input_active` / `tracker_mode`；
    /// - 用**当前** `bundle` 重新打开设备并按 `tracker_ui_mode` 恢复硬件头追，绝不覆写重连过程中
    ///   `connect_tracker` 产生的新 `tracker_error`；
    /// - 失败时进入显式静音降级并把原因回给调用方。
    pub fn retry_audio_session(&mut self) -> Result<(), String> {
        if self.no_audio {
            return Err("音频已被 --no-audio 禁用 / Audio disabled via --no-audio".into());
        }
        if self.suspended_for_baker.is_some() {
            return self.resume_from_baker();
        }
        let tracks = self.active_tracks_for_session();
        // 用户意图存在 `tracker_ui_mode` 中（降级时只清 `tracker_mode`），重连时据此恢复。
        let desired = if self.tracker_ui_mode != HeadTrackerMode::ExternalMouse {
            Some(self.tracker_ui_mode)
        } else {
            None
        };
        self.tracker_error = None;
        match self.restart_session(tracks, desired) {
            Ok(()) => {
                if let Some(s) = &self.session {
                    s.set_master_gain_db(self.master_gain_db);
                }
                self.init_error = None;
                eprintln!("[rart-ar audio] 音频会话已重新连接");
                Ok(())
            }
            Err(e) => {
                let cause = format!("重连音频会话失败 / Retry audio failed: {e}");
                self.enter_degraded_audio(cause.clone());
                Err(cause)
            }
        }
    }

    pub fn active_speaker(&self) -> Option<&SpeakerEntry> {
        self.speaker_catalog.get(self.active_speaker_idx)
    }

    /// 实时无缝热切换试听干声曲目（已缓存条目立即切换；未解码条目经单条持久化后台线程异步解码，绝不阻塞 UI）。
    pub fn select_track(&mut self, idx: usize) {
        if idx >= self.track_catalog.len() {
            return;
        }
        if self.active_track_idx == Some(idx)
            && self.track_catalog[idx].is_loaded()
            && self.track_loading_label.is_none()
        {
            return;
        }
        if let Some(decoded) = self.track_catalog[idx].loaded().cloned() {
            // 取消任何过期的后台解码请求
            self.track_decode_request_id = self.track_decode_request_id.wrapping_add(1);
            self.pending_track_idx = None;
            self.track_loading_label = None;
            self.commit_loaded_track(idx, decoded, !self.is_audio_suspended());
        } else {
            self.request_select_track_async(idx);
        }
    }

    /// 触发指定曲目的后台异步解码（M7：单条持久化工作线程 + 最新槽位覆盖合并，连点零线程风暴）。
    pub fn request_select_track_async(&mut self, idx: usize) {
        let Some(entry) = self.track_catalog.get(idx) else {
            return;
        };
        let path = match &entry.data {
            TrackAudioData::Unloaded(p) => p.clone(),
            TrackAudioData::Loaded(d) => {
                let d_clone = d.clone();
                self.commit_loaded_track(idx, d_clone, !self.is_audio_suspended());
                return;
            }
        };
        let label = entry.label_en.clone();
        self.track_decode_request_id = self.track_decode_request_id.wrapping_add(1);
        let req_id = self.track_decode_request_id;
        self.pending_track_idx = Some(idx);
        self.track_loading_label = Some(label);
        self.media_dir_error = None;

        let submit_res = match self.track_decode_worker.lock() {
            Ok(mut guard) => {
                if guard.is_none() {
                    match TrackDecodeWorker::spawn() {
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
                        w.submit(TrackDecodeJob {
                            request_id: req_id,
                            catalog_idx: idx,
                            path,
                        });
                    }
                })
            }
            Err(_) => Err("音频解码工作线程锁已损坏".into()),
        };
        if let Err(e) = submit_res {
            self.pending_track_idx = None;
            self.track_loading_label = None;
            self.media_dir_error = Some(e);
        }
    }

    /// 非阻塞轮询后台曲目解码结果。
    ///
    /// - `in_renderer == true` 且音频未挂起：热替换实时会话音轨（保留播放/暂停态与当前扬声器布局）；
    /// - `in_renderer == false`（Baker 离线模式）：静默更新目录缓存与选中曲目，**绝不启动或触碰音频会话**；
    /// - 解码失败（损坏/不支持的文件）：保持当前播放与 `active_track_idx` 零变动，并显示非致命 `media_dir_error`。
    pub fn poll_track_decode(&mut self, in_renderer: bool) {
        let mut drained: Vec<TrackDecodeResult> = Vec::new();
        let mut disconnected = false;
        {
            let Ok(mut guard) = self.track_decode_worker.lock() else {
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

        if disconnected && drained.is_empty() && self.track_loading_label.is_some() {
            self.pending_track_idx = None;
            self.track_loading_label = None;
            self.media_dir_error = Some("音频解码线程异常退出".into());
            return;
        }

        // 只处理与最新 `track_decode_request_id` 匹配的结果，自动丢弃快速连点产生的过期条目
        let Some(msg) = drained
            .into_iter()
            .rev()
            .find(|m| m.request_id == self.track_decode_request_id)
        else {
            return;
        };

        self.pending_track_idx = None;
        self.track_loading_label = None;
        match msg.result {
            Ok(decoded) => {
                let path_matches = self
                    .track_catalog
                    .get(msg.catalog_idx)
                    .and_then(|e| e.path.as_ref())
                    .map(|p| p == &msg.path)
                    .unwrap_or(false);
                if !path_matches {
                    return;
                }
                self.track_catalog[msg.catalog_idx].data = TrackAudioData::Loaded(decoded.clone());
                self.media_dir_error = None;
                self.commit_loaded_track(
                    msg.catalog_idx,
                    decoded,
                    in_renderer && !self.is_audio_suspended(),
                );
            }
            Err(e) => {
                // M6：损坏文件绝不修改 `active_track_idx`，保持当前真实播放曲目与非致命错误提示
                self.media_dir_error = Some(e);
            }
        }
    }

    fn commit_loaded_track(
        &mut self,
        idx: usize,
        decoded: DecodedTrackAudio,
        push_to_live_session: bool,
    ) {
        self.active_track_idx = Some(idx);
        self.pending_track_idx = None;
        self.base_tracks_channels = decoded.channels;
        self.base_tracks_stereo = decoded.stereo;
        self.base_track_mono = decoded.mono;
        self.audio_label = self.track_catalog[idx].label_en.clone();
        self.touch_decoded_cache(idx);

        if push_to_live_session && !self.is_audio_suspended() {
            if self.session.is_some() {
                let active_tracks = self.active_tracks_for_session();
                if let Some(s) = &self.session {
                    let _ = s.request_tracks_update(active_tracks);
                }
            }
        }
    }

    fn touch_decoded_cache(&mut self, idx: usize) {
        self.decoded_cache_order.retain(|&i| i != idx);
        self.decoded_cache_order.push_back(idx);
        while self.decoded_cache_order.len() > MAX_DECODED_TRACK_CACHE {
            let Some(evict_idx) = self.decoded_cache_order.pop_front() else {
                break;
            };
            if self.active_track_idx == Some(evict_idx) {
                self.decoded_cache_order.push_back(evict_idx);
                break;
            }
            if let Some(entry) = self.track_catalog.get_mut(evict_idx) {
                if let Some(path) = entry.path.clone() {
                    entry.data = TrackAudioData::Unloaded(path);
                }
            }
        }
    }

    /// 重新扫描显式媒体资源目录（纯路径枚举，零阻塞；M6：绝不在第 0 首解码完成前将其标为活动曲目，
    /// 空目录或缺失目录平滑回退到内置测试和弦）。
    pub fn rescan_media_dir(&mut self, dir_override: Option<&str>) {
        if let Some(raw) = dir_override {
            self.media_dir = crate::import::sanitize_path_input(raw);
        } else {
            self.media_dir = crate::import::sanitize_path_input(&self.media_dir);
        }
        // 失效任何在途旧曲目解码
        self.track_decode_request_id = self.track_decode_request_id.wrapping_add(1);
        self.pending_track_idx = None;
        self.track_loading_label = None;

        let clean = self.media_dir.clone();
        if clean.is_empty() {
            self.fallback_to_builtin_chord(
                "未指定媒体资源目录，已回退内置测试和弦 / Media dir empty, using built-in test chord"
                    .into(),
            );
            return;
        }
        match scan_media_dir(Path::new(&clean)) {
            Ok(entries) if !entries.is_empty() => {
                let n = entries.len();
                self.track_catalog = entries;
                // M6：在第 0 首实际解码成功前保持 `active_track_idx = None`，
                // 避免新目录首文件损坏或尚未解码时被误高亮为「正在播放」
                self.active_track_idx = None;
                self.decoded_cache_order.clear();
                self.media_dir_error = None;
                self.media_dir_status = Some(format!("{n} files"));
                // 异步解码新目录第 0 首（当前播放不受阻塞）
                self.request_select_track_async(0);
            }
            Ok(_) => {
                self.fallback_to_builtin_chord(format!(
                    "目录中未找到 .flac / .wav 文件，已回退内置测试和弦 / No .flac/.wav in {clean}"
                ));
            }
            Err(e) => {
                self.fallback_to_builtin_chord(format!(
                    "{e}（已回退内置测试和弦 / fallback to built-in test chord）"
                ));
            }
        }
    }

    fn fallback_to_builtin_chord(&mut self, warning: String) {
        let builtin = TrackEntry::builtin_test_chord();
        let decoded = builtin
            .loaded()
            .cloned()
            .expect("built-in chord is always loaded");
        self.track_catalog = vec![builtin];
        self.decoded_cache_order.clear();
        self.media_dir_status = Some("0 files (built-in chord)".into());
        self.media_dir_error = Some(warning);
        self.commit_loaded_track(0, decoded, !self.is_audio_suspended());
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
        if let Some(snap) = self.suspended_for_baker.as_mut() {
            // 启动直接进入 Baker：仅记录意图，待进入 Renderer 时由 resume_from_baker 启动捕获
            snap.was_live_input_active = true;
            return;
        }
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
        if let Some(snap) = self.suspended_for_baker.as_mut() {
            // 启动直接进入 Baker：仅记录意图，待进入 Renderer 时由 resume_from_baker 连接头追
            self.tracker_ui_mode = mode;
            self.last_tracker_ref_yaw_deg = reference_yaw_deg;
            snap.tracker_mode = Some(mode);
            return;
        }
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
        if !self.is_audio_suspended() {
            if let Some(session) = &self.session {
                session.set_channel_route(src_idx, sanitized);
            }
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
        self.sync_rigs_to_audio_internal(true, crossfade_s);
    }

    fn sync_rigs_to_audio_internal(&mut self, push_to_session: bool, crossfade_s: f64) {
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
                if push_to_session && !self.is_audio_suspended() {
                    if let Some(session) = &self.session {
                        session.set_channel_route(i, route);
                    }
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

        if push_to_session && !self.is_audio_suspended() {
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

    /// 导出完整的 `rart_project.json` v1 工程快照（无 Phase 3C 声学改造数据）。
    #[allow(dead_code)] // Phase 2 兼容入口：外部工具与单测使用；UI 走 export_project_with_phase3
    pub fn export_project(&self, room: &LoadedRoom, seats: &[SeatSpec]) -> RartProject {
        self.export_project_with_phase3(room, seats, &[], &[])
    }

    /// 导出完整的 `rart_project.json` v1 工程快照（含 Phase 3C 逐面材质覆写与声学构件）。
    pub fn export_project_with_phase3(
        &self,
        room: &LoadedRoom,
        seats: &[SeatSpec],
        face_material_overrides: &[crate::face_select::FaceMaterialOverride],
        acoustic_elements: &[crate::acoustic_elements::AcousticElement],
    ) -> RartProject {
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
            face_material_overrides: face_material_overrides.to_vec(),
            acoustic_elements: acoustic_elements.to_vec(),
            // 新导出的工程没有"被跳过的条目"，告警只由 `load_from_file` 填充。
            load_warnings: Vec::new(),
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

    /// 实时调节立体声箱距（米）与 Toe-in 内拗角（度），声学发射轴与 3D 音箱建模严格同步，
    /// 并按当前房间可用宽度自动钳位箱距（H2：绝不把音箱推出小房间包围盒）。
    pub fn set_stereo_geometry(&mut self, spacing_m: f32, toe_in_deg: f32) {
        let (min_sp, max_sp) = self.active_room_spacing_bounds_m();
        let sp = spacing_m.clamp(min_sp, max_sp);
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

    /// 便捷入口：单独调整立体声箱距（自动钳位到当前活动房间的可用宽度并刷新声学与 3D 装配）。
    #[allow(dead_code)]
    pub fn set_stereo_spacing_m(&mut self, spacing_m: f32) {
        self.set_stereo_geometry(spacing_m, self.toe_in_deg);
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
        self.rebuild_stage_sources_internal(true, crossfade_s, force_tracks);
    }

    fn rebuild_stage_sources_internal(
        &mut self,
        push_to_session: bool,
        crossfade_s: f64,
        force_tracks: bool,
    ) {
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

        // H2：非启动自定义房间下按房间净宽自动钳位箱距，确保后续模板与放置严格留在包围盒内
        let (min_sp, max_sp) = self.active_room_spacing_bounds_m();
        if !self.is_startup_bundle {
            self.stereo_spacing_m = self.stereo_spacing_m.clamp(min_sp, max_sp);
        }

        // 若当前为环绕/全景声模板（5.1 / 7.1.4 / 9.1.6），统一经参数化 rigs 单源求值生成声源与支架；
        // 若为 2.0 / 1.0，则同时同步刷新 `self.rigs` 以保持装配编辑器与模板一致。
        let mut generated_rigs = generate_template_rigs(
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
        if !self.is_startup_bundle {
            let (lo, hi) = bundle_bbox_rart(&self.bundle);
            for rig in &mut generated_rigs {
                Self::clamp_rig_inside_bbox(rig, lo, hi, self.mp1_target_rart);
            }
        }
        self.rigs = generated_rigs;

        if self.layout_mode.is_surround() {
            self.sync_rigs_to_audio_internal(push_to_session, crossfade_s);
            return;
        }

        let mut stage = compute_stage_placements(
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
        if !self.is_startup_bundle {
            let (lo, hi) = bundle_bbox_rart(&self.bundle);
            let pad = Self::bbox_interior_padding(lo, hi);
            let clamp_in = |p: [f64; 3]| -> [f64; 3] {
                [
                    clamp_axis(p[0], lo[0] + pad[0], hi[0] - pad[0]),
                    clamp_axis(p[1], lo[1] + pad[1], hi[1] - pad[1]),
                    clamp_axis(p[2], lo[2] + pad[2], hi[2] - pad[2]),
                ]
            };
            for (i, pl) in stage.placements.iter_mut().enumerate() {
                pl.acoustic_pos_rart = clamp_in(pl.acoustic_pos_rart);
                pl.floor_pos_rart = [
                    clamp_axis(pl.floor_pos_rart[0], lo[0] + pad[0], hi[0] - pad[0]),
                    clamp_axis(pl.floor_pos_rart[1], lo[1] + pad[1], hi[1] - pad[1]),
                    clamp_axis(pl.floor_pos_rart[2], lo[2], hi[2] - pad[2]),
                ];
                if let Some(src) = stage.sources.get_mut(i) {
                    src.pos = pl.acoustic_pos_rart;
                }
            }
        }
        let new_n_src = stage.sources.len();
        self.placements = stage.placements;
        self.scene.sources = stage.sources;
        self.source_directivities = stage.directivities;
        self.source_dsp = stage.source_dsp;
        self.last_sub_delay_ms = stage.sub_delay_ms;
        self.visual_revision = self.visual_revision.wrapping_add(1);

        if push_to_session && !self.is_audio_suspended() {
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
    }

    pub fn force_scene_refresh(&mut self, listener_rart: [f64; 3], crossfade_s: f64) {
        self.scene.listener = listener_rart;
        self.last_committed_listener = listener_rart;
        self.pending_move = false;
        self.last_move_at = Instant::now();
        if !self.is_audio_suspended() {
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

/// 原生解码 `.flac`（`claxon` 无损解码，支持 1..=16 ch）或 `.wav`（支持多声道）干声文件。
pub fn decode_track_from_path(path: &Path) -> Result<DecodedTrackAudio, String> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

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

    Ok(DecodedTrackAudio {
        channels,
        stereo,
        mono,
    })
}

/// 同步加载单首 `.flac` / `.wav` 干声文件（用于单测与外部同步加载工具）。
#[allow(dead_code)]
pub fn load_track_entry_from_path(path: &Path) -> Result<TrackEntry, String> {
    let (label_en, label_zh) = format_track_labels(path);
    let decoded = decode_track_from_path(path)?;
    Ok(TrackEntry {
        label_en,
        label_zh,
        path: Some(path.to_path_buf()),
        canonical_key: canonical_opt(path),
        data: TrackAudioData::Loaded(decoded),
    })
}

/// 轻量扫描媒体资源目录：仅枚举顶层 `.flac` / `.wav` 文件路径（忽略大小写、内置曲目优先、上限 500 首），
/// **绝不执行任何音频解码**！
pub fn scan_media_dir(raw_dir: &Path) -> Result<Vec<TrackEntry>, String> {
    let clean = crate::import::sanitize_path_input(&raw_dir.to_string_lossy());
    if clean.is_empty() {
        return Err("媒体资源目录为空".into());
    }
    let dir_path = PathBuf::from(&clean);
    if !dir_path.exists() {
        return Err(format!("媒体资源目录不存在: {}", dir_path.display()));
    }
    if !dir_path.is_dir() {
        return Err(format!("媒体资源路径不是目录: {}", dir_path.display()));
    }
    let rd = std::fs::read_dir(&dir_path)
        .map_err(|e| format!("读取媒体资源目录 {} 失败: {e}", dir_path.display()))?;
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

    let mut catalog: Vec<TrackEntry> = Vec::new();
    for path in paths {
        if catalog.len() >= MAX_MEDIA_DIR_TRACKS {
            break;
        }
        let canon = canonical_opt(&path);
        if canon.is_some() && catalog.iter().any(|t| t.canonical_key == canon) {
            continue;
        }
        catalog.push(TrackEntry::unloaded_from_path(path));
    }
    Ok(catalog)
}

fn resolve_default_media_dir() -> PathBuf {
    let cwd = PathBuf::from("assets/audio");
    if cwd.is_dir() {
        return cwd;
    }
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("assets/audio");
    if manifest.is_dir() {
        return manifest;
    }
    cwd
}

fn build_track_catalog_with_media_dir(
    room: &LoadedRoom,
    media_dir_override: Option<&Path>,
    audio_override: Option<&Path>,
) -> (
    Vec<TrackEntry>,
    usize,
    String,
    Option<String>,
    Option<String>,
    DecodedTrackAudio,
) {
    let resolved_dir = match media_dir_override {
        Some(p) => PathBuf::from(crate::import::sanitize_path_input(&p.to_string_lossy())),
        None => resolve_default_media_dir(),
    };
    let media_dir_str = resolved_dir.to_string_lossy().into_owned();
    let mut media_dir_status: Option<String> = None;
    let mut media_dir_error: Option<String> = None;

    let mut catalog = match scan_media_dir(&resolved_dir) {
        Ok(entries) => {
            if entries.is_empty() {
                media_dir_status = Some("0 files".into());
                if media_dir_override.is_some() {
                    media_dir_error = Some(format!(
                        "媒体目录中未找到 .flac / .wav 文件: {}",
                        resolved_dir.display()
                    ));
                }
            } else {
                media_dir_status = Some(format!("{} files", entries.len()));
            }
            entries
        }
        Err(e) => {
            if media_dir_override.is_some() {
                media_dir_error = Some(e);
            }
            Vec::new()
        }
    };

    let preferred_path = audio_override.map(Path::to_path_buf).or_else(|| {
        // 用户显式指定 `--media-dir` 时，以该目录曲目为唯一真源（不再自动追加 room_pack 默认音频）
        if media_dir_override.is_some() {
            return None;
        }
        room.pack
            .default_sources
            .first()
            .and_then(|s| s.audio_file.as_deref())
            .map(|rel| RoomPack::resolve_path(&room.base_dir, rel))
            .filter(|p| p.exists())
    });

    let mut active_idx = if let Some(ref p) = preferred_path {
        let canon = canonical_opt(p);
        if let Some(pos) = canon
            .as_ref()
            .and_then(|c| catalog.iter().position(|t| t.canonical_key.as_ref() == Some(c)))
        {
            pos
        } else {
            let pos = catalog.len();
            catalog.push(TrackEntry::unloaded_from_path(p.clone()));
            pos
        }
    } else {
        0
    };

    if catalog.is_empty() {
        let builtin = TrackEntry::builtin_test_chord();
        let decoded = builtin
            .loaded()
            .cloned()
            .expect("built-in chord is always loaded");
        catalog.push(builtin);
        return (
            catalog,
            0,
            media_dir_str,
            Some("0 files (built-in chord)".into()),
            media_dir_error,
            decoded,
        );
    }

    active_idx = active_idx.min(catalog.len() - 1);
    // 启动期**仅解码当前活动的那 1 首**（其余保持 Unloaded，按需异步解码）
    let mut active_decoded: Option<DecodedTrackAudio> = None;
    let try_order: Vec<usize> = std::iter::once(active_idx)
        .chain((0..catalog.len()).filter(|&i| i != active_idx))
        .collect();
    for idx in try_order {
        let maybe_path = match &catalog[idx].data {
            TrackAudioData::Unloaded(p) => Some(p.clone()),
            TrackAudioData::Loaded(d) => {
                active_idx = idx;
                active_decoded = Some(d.clone());
                break;
            }
        };
        if let Some(p) = maybe_path {
            match decode_track_from_path(&p) {
                Ok(decoded) => {
                    catalog[idx].data = TrackAudioData::Loaded(decoded.clone());
                    active_idx = idx;
                    active_decoded = Some(decoded);
                    break;
                }
                Err(e) => {
                    eprintln!("[rart-ar audio] 解码初始干声 {} 失败: {e}", p.display());
                    media_dir_error = Some(e);
                }
            }
        }
    }

    if let Some(decoded) = active_decoded {
        (
            catalog,
            active_idx,
            media_dir_str,
            media_dir_status,
            media_dir_error,
            decoded,
        )
    } else {
        let builtin = TrackEntry::builtin_test_chord();
        let decoded = builtin
            .loaded()
            .cloned()
            .expect("built-in chord is always loaded");
        let idx = catalog.len();
        catalog.push(builtin);
        (
            catalog,
            idx,
            media_dir_str,
            media_dir_status,
            media_dir_error,
            decoded,
        )
    }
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

/// 轻量后台音频曲目解码轮询系统（无条件运行）：
/// 仅收割后台曲目解码结果；在 `AppMode::Baker` 期间绝不唤醒或触碰 `SpatialSession`。
pub fn poll_audio_background_system(
    mode: Res<State<crate::ui::AppMode>>,
    mut audio: NonSendMut<AudioBridge>,
) {
    audio.poll_track_decode(*mode.get() == crate::ui::AppMode::Renderer);
}

/// 三段式连续漫游音频同步（`PLAN25 Phase 1.5`）。
pub fn sync_audio_system(
    keys: Res<ButtonInput<KeyCode>>,
    mut contexts: EguiContexts,
    player: Res<PlayerState>,
    mut audio: NonSendMut<AudioBridge>,
) {
    // Phase 3C：`.sabundle` 热重载状态机（增益斜坡淡出 → 换包 → 淡入），零爆音
    // 返回 true 仅代表换包成功（回执由 `take_reload_result` 交给调用方判定应用/降级）
    if audio.hot_reload_active() && audio.tick_hot_reload() {
        eprintln!(
            "[rart-ar audio] `.sabundle` 换包完成：代数 {} · {} 三角形",
            audio.bundle_generation,
            audio.bundle().geometry.num_triangles()
        );
    }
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
        let d1 = t1.loaded().expect("t1 应已解码");
        let d2 = t2.loaded().expect("t2 应已解码");
        assert!((d1.mono.fs - 48_000.0).abs() < 1.0);
        assert!((d2.mono.fs - 48_000.0).abs() < 1.0);
        assert!(d1.stereo[0].samples.len() > 48_000 * 60);
        assert!(d2.stereo[0].samples.len() > 48_000 * 60);
        let peak1 = d1.mono.samples.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
        let peak2 = d2.mono.samples.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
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

    // ───────────── Phase 3C Gate 3：工程文件向后兼容 / 往返 / 热重载 ─────────────

    fn cr4_room() -> LoadedRoom {
        let pack_path =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("rooms/cr4_auditorium/room_pack.json");
        LoadedRoom::load_pack(&pack_path).expect("加载 CR4 room_pack.json 失败")
    }

    fn sample_phase3_elements() -> Vec<crate::acoustic_elements::AcousticElement> {
        use crate::acoustic_elements::{AcousticElement, AbGroup, MountMode};
        let mut a =
            AcousticElement::absorber(MountMode::WallFlush, [2.0, -3.0, 1.6], [0.0, 1.0, 0.0]);
        a.id = "el_001".into();
        a.ab_group = AbGroup::B;
        a.width_m = 1.5;
        a.height_m = 0.65;
        a.thickness_m = 0.09;
        a.air_gap_m = 0.06;
        let mut b =
            AcousticElement::baffle(MountMode::CeilingSuspended, [0.0, 0.0, 3.2], [0.0, 0.0, -1.0]);
        b.id = "el_002".into();
        b.ab_group = AbGroup::Both;
        b.clamp_params();
        vec![a, b]
    }

    fn sample_phase3_overrides() -> Vec<crate::face_select::FaceMaterialOverride> {
        use crate::face_select::{AcousticPreset, FaceMaterial, FaceMaterialOverride};
        vec![
            FaceMaterialOverride {
                triangles: vec![0, 1, 2, 3],
                material: FaceMaterial::from_preset(AcousticPreset::Carpet),
            },
            FaceMaterialOverride {
                triangles: vec![10, 11, 12],
                material: FaceMaterial::from_preset(AcousticPreset::MineralWool),
            },
        ]
    }

    #[test]
    fn gate3_phase2_project_json_loads_and_phase3_fields_roundtrip() {
        let room = cr4_room();
        let bridge = AudioBridge::start(&room, None, None, None, None, -1.0, true);
        let base = bridge.export_project(&room, &room.pack.seats);

        // ── 1) Phase 2 工程文件（两个扩展字段为 `[]`）必须能直接加载 ──
        let mut phase2 = serde_json::to_value(&base).expect("序列化 Phase 2 工程");
        phase2["face_material_overrides"] = serde_json::json!([]);
        phase2["acoustic_elements"] = serde_json::json!([]);
        let dir = std::env::temp_dir().join("rart_ar_p3c_project");
        std::fs::create_dir_all(&dir).unwrap();
        let p2_path = dir.join("phase2_rart_project.json");
        std::fs::write(&p2_path, serde_json::to_string_pretty(&phase2).unwrap()).unwrap();
        let loaded2 = RartProject::load_from_file(&p2_path).expect("Phase 2 工程必须可加载");
        assert!(loaded2.face_material_overrides.is_empty());
        assert!(loaded2.acoustic_elements.is_empty());
        assert_eq!(loaded2.schema_version, PROJECT_SCHEMA_VERSION);

        // ── 2) 历史上未知的占位项必须被**跳过**而不是让整个工程加载失败 ──
        let mut legacy = serde_json::to_value(&base).unwrap();
        legacy["face_material_overrides"] =
            serde_json::json!([{"legacy_placeholder": true}, 17, "bogus"]);
        legacy["acoustic_elements"] = serde_json::json!([{"type": "future_widget"}]);
        let legacy_path = dir.join("legacy_placeholder_project.json");
        std::fs::write(&legacy_path, serde_json::to_string_pretty(&legacy).unwrap()).unwrap();
        let loaded_legacy =
            RartProject::load_from_file(&legacy_path).expect("未知占位项必须被容错跳过");
        assert!(loaded_legacy.face_material_overrides.is_empty());
        assert!(loaded_legacy.acoustic_elements.is_empty());

        // ── 3) Phase 3 强类型字段完整往返 ──
        let proj3 = bridge.export_project_with_phase3(
            &room,
            &room.pack.seats,
            &sample_phase3_overrides(),
            &sample_phase3_elements(),
        );
        let p3_path = dir.join("phase3_rart_project.json");
        proj3.save_to_file(&p3_path).expect("保存 Phase 3 工程");
        let loaded3 = RartProject::load_from_file(&p3_path).expect("加载 Phase 3 工程");
        assert_eq!(loaded3, proj3, "Phase 3 工程 JSON 往返必须完全一致");
        assert_eq!(loaded3.face_material_overrides.len(), 2);
        assert_eq!(loaded3.acoustic_elements.len(), 2);
        assert_eq!(loaded3.face_material_overrides[0].triangles.len(), 4);
        assert_eq!(loaded3.acoustic_elements[0].id, "el_001");
        assert_eq!(
            loaded3.acoustic_elements[1].mount,
            crate::acoustic_elements::MountMode::CeilingSuspended
        );
        // 每个构件的导出行必须水密（Phase 3 Gate 3）
        for el in &loaded3.acoustic_elements {
            let rep = el.preflight();
            assert!(rep.is_watertight, "构件 {} 不水密: {rep:?}", el.id);
            assert!(rep.open_boundary_edges.is_empty());
            assert!(rep.non_manifold_edges.is_empty());
            assert!(rep.degenerate_triangles.is_empty());
            assert!(
                (el.wall_clearance_m() - (el.air_gap_m + 0.002)).abs() < 1e-12,
                "2 mm 背衬间隙必须保持"
            );
        }

        // ── 4) 校验器拒绝非法构件（NaN 空气层 / 零法向 / 超范围空气层） ──
        let mut bad_gap = proj3.clone();
        bad_gap.acoustic_elements[0].air_gap_m = 0.95;
        assert!(bad_gap.validate().is_err(), "空气层超出 0..=0.30 应被拒绝");
        let mut nan_gap = proj3.clone();
        nan_gap.acoustic_elements[0].air_gap_m = f64::NAN;
        assert!(nan_gap.validate().is_err());
        let mut zero_normal = proj3.clone();
        zero_normal.acoustic_elements[0].normal = [0.0, 0.0, 0.0];
        assert!(zero_normal.validate().is_err());
        let mut bad_alpha = proj3.clone();
        bad_alpha.acoustic_elements[1].front.alpha[2] = f32::NAN;
        assert!(bad_alpha.validate().is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn gate3_sabundle_hot_reload_swaps_bundle_and_scene_without_panics() {
        let room = cr4_room();
        let mut bridge = AudioBridge::start(&room, None, None, None, None, -1.0, true);
        // `--no-audio` 下没有会话，但热重载状态机与产物交换必须照常工作（不 panic）
        assert!(bridge.session.is_none());
        let gen0 = bridge.bundle_generation;
        let tri_want = room.bundle.geometry.num_triangles();
        let sources_before = bridge.scene.sources.len();

        let prepared = prepare_hot_reload(Arc::clone(&room.bundle)).expect("烘焙产物预处理");
        assert_eq!(prepared.tri_count, tri_want);
        assert!(prepared.room_cache_ok, "RoomAcousticsCache 必须构建成功");
        assert!(prepared.t60_s.iter().all(|v| v.is_finite()));

        bridge.stage_hot_reload(prepared).expect("提交热重载");
        assert!(bridge.hot_reload_active());

        // 逐帧推进：FadeOut（≥1 帧）→ Swap → FadeIn
        let mut swapped = false;
        let mut frames = 0;
        while bridge.hot_reload_active() && frames < 64 {
            if bridge.tick_hot_reload() {
                swapped = true;
            }
            frames += 1;
        }
        assert!(swapped, "热重载必须经过换包相位");
        assert!(!bridge.hot_reload_active(), "热重载必须在有限帧内结束");
        assert!(frames <= 64, "热重载帧数异常: {frames}");
        assert_eq!(bridge.bundle_generation, gen0 + 1);
        assert_eq!(bridge.bundle().geometry.num_triangles(), tri_want);
        assert_eq!(
            bridge.scene.sources.len(),
            sources_before,
            "声源摆位必须原样保留"
        );
        assert!((bridge.master_gain_db - (-1.0)).abs() < 1e-6, "淡入后增益必须恢复");

        // 同一 Arc 的第二次热重载（快路径）也不应 panic
        let prepared2 = prepare_hot_reload(Arc::clone(&room.bundle)).unwrap();
        bridge.stage_hot_reload(prepared2).unwrap();
        for _ in 0..64 {
            if !bridge.hot_reload_active() {
                break;
            }
            bridge.tick_hot_reload();
        }
        assert!(!bridge.hot_reload_active());
        assert_eq!(bridge.bundle_generation, gen0 + 2);

        // 拒绝 `room_cache_ok == false` 的产物
        let bad = HotReloadPrepared {
            bundle: Arc::clone(&room.bundle),
            tri_count: 1,
            t60_s: [0.0; 6],
            room_cache_ok: false,
        };
        assert!(bridge.stage_hot_reload(bad).is_err());
        assert!(!bridge.hot_reload_active());

        // 空几何必须被 prepare_hot_reload 拒绝
        let mut empty = (*room.bundle).clone();
        empty.geometry.triangles.clear();
        empty.geometry.normals.clear();
        empty.geometry.material_ids.clear();
        assert!(prepare_hot_reload(Arc::new(empty)).is_err());
    }

    // ───────────── 06 / 09：换包状态机回执与重入回归（无音频设备可跑） ─────────────

    /// 推进状态机直到本次热重载结束，返回 (换包成功帧数, 总帧数)。
    fn tick_until_idle(bridge: &mut AudioBridge) -> (usize, usize) {
        let mut ok_frames = 0usize;
        let mut frames = 0usize;
        while bridge.hot_reload_active() && frames < 256 {
            if bridge.tick_hot_reload() {
                ok_frames += 1;
            }
            frames += 1;
        }
        (ok_frames, frames)
    }

    #[test]
    fn hot_reload_rejects_reentrant_stage_until_previous_finishes() {
        let room = cr4_room();
        let mut bridge = AudioBridge::start(&room, None, None, None, None, -1.0, true);
        let gen0 = bridge.bundle_generation;

        let p1 = prepare_hot_reload(Arc::clone(&room.bundle)).expect("预处理");
        bridge.stage_hot_reload(p1).expect("首次提交应成功");
        assert!(bridge.hot_reload_active());
        // 换包前不得出现任何“已应用”回执
        assert!(
            bridge.take_reload_result().is_none(),
            "提交（staged）本身不得产生回执"
        );

        // 09：已有计划时再次提交必须被明确拒绝，且不得覆盖原计划 / 产生额外回执
        let p2 = prepare_hot_reload(Arc::clone(&room.bundle)).expect("预处理");
        let err = bridge.stage_hot_reload(p2).expect_err("重入必须被拒绝");
        assert!(err.contains("拒绝重入"), "拒绝信息必须指明重入: {err}");
        assert!(bridge.hot_reload_active(), "拒绝后原计划必须保留");
        assert!(
            bridge.take_reload_result().is_none(),
            "同步拒绝不得产生换包回执"
        );

        let (ok_frames, frames) = tick_until_idle(&mut bridge);
        assert_eq!(ok_frames, 1, "一次计划只允许一次换包（帧数 {frames}）");
        assert_eq!(bridge.bundle_generation, gen0 + 1, "被拒绝的提交不得额外推进代数");
        match bridge.take_reload_result() {
            // --no-audio：无设备，仅更新模型
            Some(Ok(false)) => {}
            other => panic!("无音频设备时必须回执 Ok(false)，实际 {other:?}"),
        }
        assert!(bridge.take_reload_result().is_none(), "回执条数必须恰好一条");
    }

    #[test]
    fn hot_reload_emits_exactly_one_receipt_per_swap() {
        let room = cr4_room();
        let mut bridge = AudioBridge::start(&room, None, None, None, None, -2.0, true);
        let gen0 = bridge.bundle_generation;
        for cycle in 1..=3u64 {
            let prepared = prepare_hot_reload(Arc::clone(&room.bundle)).expect("预处理");
            bridge.stage_hot_reload(prepared).expect("提交");
            assert!(bridge.take_reload_result().is_none(), "第 {cycle} 次：换包前不得有回执");
            let (ok_frames, _) = tick_until_idle(&mut bridge);
            assert_eq!(ok_frames, 1, "第 {cycle} 次换包成功帧数异常");
            match bridge.take_reload_result() {
                Some(Ok(false)) => {}
                other => panic!(
                    "第 {cycle} 次无设备时只能回执 Ok(false)（仅更新模型），实际 {other:?}"
                ),
            }
            assert!(
                bridge.take_reload_result().is_none(),
                "第 {cycle} 次回执条数必须恰好一条"
            );
            assert_eq!(bridge.bundle_generation, gen0 + cycle, "连续换包代数必须逐次 +1");
            assert!(
                (bridge.master_gain_db - (-2.0)).abs() < 1e-6,
                "第 {cycle} 次淡入后主增益必须恢复"
            );
        }
    }

    #[test]
    fn hot_reload_invalid_bundle_reports_err_and_keeps_previous_artifact() {
        let room = cr4_room();
        let mut bridge = AudioBridge::start(&room, None, None, None, None, -1.5, true);
        let gen0 = bridge.bundle_generation;

        // 坏产物：顶点含 NaN（prepare 阶段的空几何校验拦不到，必须由换包相位兜住）
        let mut broken = (*room.bundle).clone();
        broken.geometry.vertices[0] = f32::NAN;
        let bad = HotReloadPrepared {
            bundle: Arc::new(broken),
            tri_count: room.bundle.geometry.num_triangles(),
            t60_s: [0.0; 6],
            room_cache_ok: true,
        };
        bridge.stage_hot_reload(bad).expect("提交（几何体检在换包相位）");

        let (ok_frames, frames) = tick_until_idle(&mut bridge);
        assert_eq!(
            ok_frames, 0,
            "换包失败不得返回成功（帧数 {frames}）"
        );
        assert!(!bridge.hot_reload_active(), "失败后本次计划必须结束");
        assert!(
            Arc::ptr_eq(bridge.bundle(), &room.bundle),
            "失败必须保留上一代产物"
        );
        assert_eq!(bridge.bundle_generation, gen0, "失败不得推进产物代数");
        assert!(
            (bridge.master_gain_db - (-1.5)).abs() < 1e-6,
            "失败后主增益必须回到提交前的目标值"
        );
        match bridge.take_reload_result() {
            Some(Err(msg)) => assert!(msg.contains("几何非法"), "失败回执必须说明原因: {msg}"),
            other => panic!("坏产物必须回执 Err，实际 {other:?}"),
        }
        assert!(bridge.take_reload_result().is_none(), "失败也只允许一条回执");
    }

    #[test]
    fn hot_reload_master_gain_change_during_fade_retargets_restore() {
        let room = cr4_room();
        let mut bridge = AudioBridge::start(&room, None, None, None, None, -1.0, true);
        let prepared = prepare_hot_reload(Arc::clone(&room.bundle)).unwrap();
        bridge.stage_hot_reload(prepared).unwrap();
        // 淡出途中
        assert!(!bridge.tick_hot_reload());
        // 09：淡变期间调整主推子只改淡变目标，不得直写会话造成增益跳变
        bridge.set_master_gain_db(-12.0);
        assert!((bridge.master_gain_db - (-12.0)).abs() < 1e-6);
        {
            let plan = bridge.hot_reload.as_ref().expect("计划仍在进行");
            assert!(
                (plan.restore_db - (-12.0)).abs() < 1e-6,
                "淡变目标必须跟随推子: {}",
                plan.restore_db
            );
            assert!(
                plan.fade_db <= -1.0 + 1e-6,
                "调整推子不得打断当前淡出进度: {}",
                plan.fade_db
            );
        }
        let (ok_frames, _) = tick_until_idle(&mut bridge);
        assert_eq!(ok_frames, 1);
        assert!(!bridge.hot_reload_active());
        assert!(
            (bridge.master_gain_db - (-12.0)).abs() < 1e-6,
            "淡入必须落在新的推子值而不是旧值"
        );
        match bridge.take_reload_result() {
            Some(Ok(false)) => {}
            other => panic!("无设备应回执 Ok(false)，实际 {other:?}"),
        }
    }

    #[test]
    fn hot_reload_failed_swap_rolls_back_model_and_never_reports_success() {
        let room = cr4_room();
        let mut bridge = AudioBridge::start(&room, None, None, None, None, -1.0, true);
        let gen0 = bridge.bundle_generation;
        let rev0 = bridge.visual_revision;
        let floor0 = bridge.fallback_floor_z;

        // 模拟“模型已提交、随后会话重建失败”需要回滚的状态
        let snapshot = bridge.swap_snapshot();
        let mut other = (*room.bundle).clone();
        other.geometry.vertices[0] += 0.25;
        bridge.bundle = Arc::new(other);
        bridge.bundle_generation = gen0 + 1;
        bridge.visual_revision = rev0 + 1;
        bridge.fallback_floor_z = floor0 + 1.0;

        bridge.restore_swap_snapshot(snapshot);
        assert!(Arc::ptr_eq(bridge.bundle(), &room.bundle), "回滚必须恢复上一代产物");
        assert_eq!(bridge.bundle_generation, gen0, "回滚必须恢复产物代数");
        assert_eq!(bridge.visual_revision, rev0, "回滚必须恢复视觉版本");
        assert!(
            (bridge.fallback_floor_z - floor0).abs() < 1e-12,
            "回滚必须恢复兜底地面高度"
        );

        // 恢复旧会话成功 → 仍然是 Err（不得显示为已应用），且不降级
        let (restored, degraded) = failed_swap_receipt("换包失败", Ok(()));
        match restored {
            Err(msg) => assert!(msg.contains("已回滚"), "回执必须说明已回滚: {msg}"),
            Ok(_) => panic!("换包失败绝不能回执成功"),
        }
        assert!(!degraded, "恢复旧会话成功不得标记静音降级");

        // 恢复旧会话也失败 → Err + 显式静音降级
        let (degraded_receipt, degraded) =
            failed_swap_receipt("换包失败", Err("设备不可用".into()));
        match degraded_receipt {
            Err(msg) => {
                assert!(msg.contains("静音降级"), "降级回执必须显式说明: {msg}");
                assert!(msg.contains("设备不可用"), "降级回执必须带上恢复失败原因: {msg}");
            }
            Ok(_) => panic!("会话恢复失败绝不能回执成功"),
        }
        assert!(degraded, "会话恢复失败必须标记显式静音降级");
    }

    /// H1 + M4：换包 / 回滚必须保留硬件头追模式；回滚也失败（降级）时必须清空过期的
    /// `tracker_status` / `tracker_connected_at`，避免 HUD 渲染一个早已失效的绿色"已连接"徽标。
    #[test]
    fn failed_swap_rollback_preserves_tracker_mode_and_clears_stale_badge() {
        let room = cr4_room();
        // `no_audio = true`：无法开设备 → restart_session 必然失败 → 稳定走降级分支
        let mut bridge = AudioBridge::start(&room, None, None, None, None, -1.0, true);
        assert!(bridge.no_audio);
        assert!(bridge.session.is_none());

        // 模拟"换包前硬件头追（RP2040）确实挂在会话上"的 HUD 状态
        bridge.tracker_mode = HeadTrackerMode::Rp2040Serial;
        bridge.tracker_ui_mode = HeadTrackerMode::Rp2040Serial;
        bridge.tracker_status = Some("RP2040 (COM3)".into());
        bridge.tracker_connected_at = Some(Instant::now());
        bridge.tracker_error = None;

        // H1：回滚计划必须携带换包前捕获的硬件头追模式
        let rollback_plan = Some(HeadTrackerMode::Rp2040Serial);
        assert_eq!(
            rollback_plan.or_else(|| bridge.live_tracker_mode()),
            Some(HeadTrackerMode::Rp2040Serial),
            "回滚必须沿用换包前捕获的硬件头追模式，而不是因为 session 已丢而退化成鼠标"
        );
        // 会话里没有 tracker 句柄时 live_tracker_mode() 为 None —— 这正是必须显式传参的原因
        assert!(bridge.live_tracker_mode().is_none());

        // 回滚也失败 → 显式静音降级
        let snapshot = bridge.swap_snapshot();
        let receipt = bridge.finalize_failed_swap(snapshot, "换包失败（测试）".into(), rollback_plan);
        match receipt {
            Err(msg) => {
                assert!(msg.contains("静音降级"), "降级回执必须显式说明: {msg}");
                assert!(msg.contains("换包失败（测试）"), "降级回执必须带原因: {msg}");
            }
            Ok(_) => panic!("回滚失败绝不能回执成功"),
        }
        assert!(bridge.session.is_none(), "降级后必须没有会话");
        assert!(bridge.init_error.is_some(), "降级后必须记录初始化错误");
        // M4/H1：HUD 不得看到过期的"已连接"状态
        assert!(
            bridge.tracker_status.is_none(),
            "降级后必须清空 tracker_status（否则 HUD 显示过期绿灯）"
        );
        assert!(
            bridge.tracker_connected_at.is_none(),
            "降级后必须清空 tracker_connected_at"
        );
        assert!(
            bridge.tracker_error.is_some(),
            "降级后必须给出 tracker_error 说明"
        );
        assert_eq!(
            bridge.tracker_mode,
            HeadTrackerMode::ExternalMouse,
            "降级后会话内模式必须回退鼠标"
        );
        assert_eq!(
            bridge.tracker_ui_mode,
            HeadTrackerMode::Rp2040Serial,
            "用户头追意图必须保留在 tracker_ui_mode，供 retry_audio_session 复用"
        );
        assert!(
            !bridge.is_hardware_tracker_active(),
            "降级后不得再报告硬件头追在线"
        );

        // M4：`--no-audio` 下重连必须明确拒绝，不得伪装成功
        assert!(bridge.retry_audio_session().is_err());
    }

    /// P0 事实隔离单测：`suspend_for_baker()` 必须丢弃会话、清空实时输入/头追运行态、
    /// 取消进行中的热重载淡变、完整保留恢复快照，且 `resume_from_baker()` 干净恢复不泄漏标志。
    #[test]
    fn suspend_for_baker_drops_session_and_preserves_state_for_resume() {
        let room = cr4_room();
        let mut bridge = AudioBridge::start(&room, None, None, None, None, -3.5, true);
        assert!(!bridge.is_audio_suspended());

        // 模拟运行中的 Renderer 状态：正在播放 + 实时虚拟输入开启 + RP2040 头追 + 进行中的热重载淡出
        bridge.playing = true;
        bridge.live_input_active = true;
        bridge.tracker_mode = HeadTrackerMode::Rp2040Serial;
        bridge.tracker_ui_mode = HeadTrackerMode::Rp2040Serial;
        bridge.tracker_status = Some("RP2040 (COM4)".into());
        bridge.tracker_connected_at = Some(Instant::now());
        let prepared = prepare_hot_reload(Arc::clone(&room.bundle)).expect("预处理");
        bridge.stage_hot_reload(prepared).expect("提交热重载");
        assert!(bridge.hot_reload_active());
        // 推进一帧淡出，确保 suspend_for_baker 能干净取消淡变并恢复 master_gain_db
        bridge.tick_hot_reload();

        bridge.suspend_for_baker();

        assert!(bridge.is_audio_suspended(), "进入 Baker 后必须处于硬挂起态");
        assert!(bridge.session.is_none(), "进入 Baker 后必须释放 SpatialSession");
        assert!(!bridge.live_input_active, "进入 Baker 后必须关闭 live_input_active");
        assert!(!bridge.playing, "进入 Baker 后 playing 必须为 false");
        assert!(!bridge.hot_reload_active(), "进行中的热重载淡变必须被干净取消");
        assert!(
            (bridge.master_gain_db - (-3.5)).abs() < 1e-6,
            "取消淡变后 master_gain_db 必须回到目标值，实际 {}",
            bridge.master_gain_db
        );
        assert_eq!(bridge.tracker_mode, HeadTrackerMode::ExternalMouse);
        assert!(bridge.tracker_status.is_none());
        assert!(bridge.tracker_connected_at.is_none());

        let snap = bridge
            .suspended_for_baker
            .expect("必须保存 SuspendedAudioSnapshot");
        assert!(snap.was_playing, "必须保留 was_playing");
        assert!(snap.was_live_input_active, "必须保留 was_live_input_active");
        assert_eq!(
            snap.tracker_mode,
            Some(HeadTrackerMode::Rp2040Serial),
            "必须保留 tracker_mode"
        );

        // 幂等性校验：重复调用 suspend_for_baker 不得把已捕获快照覆写成 false/None
        bridge.suspend_for_baker();
        assert_eq!(bridge.suspended_for_baker, Some(snap));

        // 挂起期间修改布局/音箱参数仅更新视觉修订号，不崩溃、不打开会话
        let vis0 = bridge.visual_revision;
        bridge.set_layout_mode(SpeakerLayoutMode::MonoCenter);
        assert!(bridge.visual_revision > vis0);
        assert!(bridge.session.is_none());
        assert!(bridge.is_audio_suspended());

        // resume_from_baker 必须消耗快照且在 --no-audio 下不泄漏过期的播放/输入/头追状态
        bridge
            .resume_from_baker()
            .expect("--no-audio 下 resume_from_baker 应干净返回 Ok");
        assert!(!bridge.is_audio_suspended(), "恢复后挂起快照必须被消费");
        assert!(bridge.session.is_none());
        assert!(!bridge.playing, "--no-audio 下不得泄漏 playing=true");
        assert!(!bridge.live_input_active, "--no-audio 下不得泄漏 live_input_active=true");
        assert!(bridge.tracker_status.is_none());

        // 直接以 Baker 模式启动（例如 --import）：启动期永不打开会话，处于挂起态
        let baker_boot =
            AudioBridge::start_for_mode(&room, None, None, None, None, -1.0, false, true);
        assert!(baker_boot.session.is_none(), "Baker 启动期不得打开 SpatialSession");
        assert!(baker_boot.is_audio_suspended(), "Baker 启动期应直接处于挂起态");
        assert!(!baker_boot.playing);
        assert_eq!(
            baker_boot.suspended_for_baker,
            Some(SuspendedAudioSnapshot {
                was_playing: true,
                was_live_input_active: false,
                tracker_mode: None,
            })
        );

        // load_confirmed_bundle_for_renderer 在挂起态加载确认产物：不抢跑开设备，更新代数与 T60
        let mut baker_boot = baker_boot;
        let gen_before = baker_boot.bundle_generation;
        let (t60, tris) = baker_boot
            .load_confirmed_bundle_for_renderer(&room.bundle_path)
            .expect("加载确认 .sabundle 应成功");
        assert!(baker_boot.session.is_none(), "挂起态下加载产物不得提前开启音频流");
        assert!(baker_boot.bundle_generation > gen_before);
        assert_eq!(tris, room.bundle.geometry.num_triangles());
        assert!(t60.iter().all(|v| v.is_finite()));
    }

    /// [HIGH #2] 提升一个 `2×2×2 m` 的自定义烘焙产物时，必须把所有扬声器 `placements`
    /// 与 `scene.sources` 重适配到 `[-1, 1] × [-1, 1] × [0, 2]` 内部；切回启动 CR4 时恢复原锚点。
    #[test]
    fn promoting_small_baked_bundle_refits_all_speakers_inside_new_bbox() {
        let room = cr4_room();
        let mut bridge =
            AudioBridge::start_for_mode(&room, None, None, None, None, -1.0, true, false);
        let cr4_anchor = bridge.stage_anchor_rart;
        let cr4_mp1 = bridge.mp1_target_rart;
        let lo = [-1.0, -1.0, 0.0];
        let hi = [1.0, 1.0, 2.0];
        assert!(
            bridge
                .placements
                .iter()
                .any(|p| !AudioBridge::point_inside_bbox(p.acoustic_pos_rart, lo, hi)),
            "CR4 初始扬声器应位于大礼堂坐标（超出 2×2×2 m 盒子）"
        );

        // 构造一个 2×2×2 m 的有效闭合盒子 .sabundle（基于 CR4 产物克隆拓扑/核并替换为 2×2×2 m 顶点）
        let mut small = (*room.bundle).clone();
        small.geometry.vertices = vec![
            -1.0, -1.0, 0.0,
             1.0, -1.0, 0.0,
             1.0,  1.0, 0.0,
            -1.0,  1.0, 0.0,
            -1.0, -1.0, 2.0,
             1.0, -1.0, 2.0,
             1.0,  1.0, 2.0,
            -1.0,  1.0, 2.0,
        ];
        small.geometry.triangles = vec![
            0, 2, 1, 0, 3, 2, // bottom
            4, 5, 6, 4, 6, 7, // top
            0, 1, 5, 0, 5, 4, // front
            3, 7, 6, 3, 6, 2, // back
            0, 4, 7, 0, 7, 3, // left
            1, 2, 6, 1, 6, 5, // right
        ];
        small.geometry.normals = vec![
             0.0,  0.0, -1.0,  0.0,  0.0, -1.0,
             0.0,  0.0,  1.0,  0.0,  0.0,  1.0,
             0.0, -1.0,  0.0,  0.0, -1.0,  0.0,
             0.0,  1.0,  0.0,  0.0,  1.0,  0.0,
            -1.0,  0.0,  0.0, -1.0,  0.0,  0.0,
             1.0,  0.0,  0.0,  1.0,  0.0,  0.0,
        ];
        small.geometry.material_ids = vec![0; 12];
        small.topology.volume_m3 = 8.0;
        small.topology.surface_m2 = 24.0;

        let prepared = HotReloadPrepared {
            bundle: Arc::new(small),
            tri_count: 12,
            t60_s: [0.45; 6],
            room_cache_ok: true,
        };
        let (t60, tris) = bridge
            .apply_confirmed_bundle_inner(prepared, PathBuf::from("small_2x2x2.sabundle"), false)
            .expect("提升 2×2×2 m 烘焙产物应成功");
        assert_eq!(tris, 12);
        assert!(t60.iter().all(|v| v.is_finite()));
        assert!(!bridge.is_startup_bundle);
        assert!(!bridge.placements.is_empty());
        assert!(!bridge.scene.sources.is_empty());

        let lo = [-1.0, -1.0, 0.0];
        let hi = [1.0, 1.0, 2.0];
        for (i, pl) in bridge.placements.iter().enumerate() {
            assert!(
                AudioBridge::point_inside_bbox(pl.acoustic_pos_rart, lo, hi),
                "placement[{i}] acoustic_pos {:?} 必须严格落在 2×2×2 m 包围盒内",
                pl.acoustic_pos_rart
            );
            assert!(
                AudioBridge::point_inside_bbox(pl.floor_pos_rart, lo, hi),
                "placement[{i}] floor_pos {:?} 必须严格落在 2×2×2 m 包围盒内",
                pl.floor_pos_rart
            );
        }
        for (i, src) in bridge.scene.sources.iter().enumerate() {
            assert!(
                AudioBridge::point_inside_bbox(src.pos, lo, hi),
                "scene.sources[{i}] pos {:?} 必须严格落在 2×2×2 m 包围盒内",
                src.pos
            );
        }
        let centroid = bridge
            .placements_centroid_rart()
            .expect("placements 质心必须存在");
        assert!(
            AudioBridge::point_inside_bbox(centroid, lo, hi),
            "HUD 舞台方位质心 {:?} 必须在 2×2×2 m 盒子内",
            centroid
        );

        // 切回启动 CR4：锚点、MP1 与启动标识必须完整还原
        bridge
            .restore_startup_bundle_for_renderer()
            .expect("切回启动 CR4 应成功");
        assert!(bridge.is_startup_bundle);
        assert_eq!(bridge.stage_anchor_rart, cr4_anchor);
        assert_eq!(bridge.mp1_target_rart, cr4_mp1);
    }

    /// [MEDIUM #6] 失败的 `resume_from_baker()` 必须保留 `suspended_for_baker` 意图供
    /// `retry_audio_session()` 重用；且重连中头追连接失败的新 `tracker_error` 不得被清空。
    #[test]
    fn failed_resume_preserves_suspended_intent_and_tracker_error() {
        let room = cr4_room();
        // start_in_baker=true, no_audio=false：启动期不打开设备，使用不存在的 HRTF 确定性触发失败
        let mut bridge =
            AudioBridge::start_for_mode(&room, None, None, None, None, -2.0, false, true);
        bridge.hrtf_path = Some(PathBuf::from("__nonexistent_rart_test_hrtf__.sahrf"));
        let expected_snap = SuspendedAudioSnapshot {
            was_playing: true,
            was_live_input_active: true,
            tracker_mode: Some(HeadTrackerMode::Rp2040Serial),
        };
        bridge.suspended_for_baker = Some(expected_snap);
        bridge.tracker_ui_mode = HeadTrackerMode::Rp2040Serial;

        // 1. resume_from_baker 失败后不得丢弃恢复意图
        let err1 = bridge
            .resume_from_baker()
            .expect_err("缺失 HRTF 时 resume_from_baker 必须返回 Err");
        assert!(err1.contains("HRTF") || err1.contains("失败"), "{err1}");
        assert_eq!(
            bridge.suspended_for_baker,
            Some(expected_snap),
            "resume_from_baker 失败后必须完整保留 suspended_for_baker 快照"
        );
        assert!(bridge.session.is_none());
        assert!(!bridge.playing);
        assert!(!bridge.live_input_active);

        // 2. retry_audio_session 必须委托到 resume_from_baker 并在再次失败后仍保留原快照
        let err2 = bridge
            .retry_audio_session()
            .expect_err("缺失 HRTF 时 retry_audio_session 必须返回 Err");
        assert!(err2.contains("HRTF") || err2.contains("失败"), "{err2}");
        assert_eq!(
            bridge.suspended_for_baker,
            Some(expected_snap),
            "retry_audio_session 失败后必须继续保留 suspended_for_baker 快照"
        );
        assert!(
            bridge.tracker_error.is_some(),
            "降级后必须保留 tracker_error 说明，供 HUD 展示"
        );

        // 3. 头追连接失败时 tracker_error 必须写入且保持可见
        bridge.selected_serial_port = "__NO_SUCH_PORT_999__".into();
        bridge.connect_tracker(HeadTrackerMode::Rp2040Serial, 0.0);
        assert!(
            bridge.tracker_error.is_some(),
            "connect_tracker 失败必须设置 tracker_error"
        );
        assert_eq!(bridge.tracker_mode, HeadTrackerMode::ExternalMouse);
    }

    /// 写入一份最小合法的 16-bit PCM 立体声 WAV 文件（用于单测，零外部依赖）。
    fn write_test_pcm_wav(path: &Path, sample_rate: u32, frames: usize) {
        let channels: u16 = 2;
        let bits_per_sample: u16 = 16;
        let block_align = channels * (bits_per_sample / 8);
        let byte_rate = sample_rate * block_align as u32;
        let data_size = (frames as u32) * block_align as u32;
        let riff_size = 36 + data_size;
        let mut buf = Vec::with_capacity((44 + data_size) as usize);
        buf.extend_from_slice(b"RIFF");
        buf.extend_from_slice(&riff_size.to_le_bytes());
        buf.extend_from_slice(b"WAVE");
        buf.extend_from_slice(b"fmt ");
        buf.extend_from_slice(&16u32.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
        buf.extend_from_slice(&channels.to_le_bytes());
        buf.extend_from_slice(&sample_rate.to_le_bytes());
        buf.extend_from_slice(&byte_rate.to_le_bytes());
        buf.extend_from_slice(&block_align.to_le_bytes());
        buf.extend_from_slice(&bits_per_sample.to_le_bytes());
        buf.extend_from_slice(b"data");
        buf.extend_from_slice(&data_size.to_le_bytes());
        for i in 0..frames {
            let t = i as f32 / sample_rate as f32;
            let l = ((2.0 * std::f32::consts::PI * 440.0 * t).sin() * 12000.0) as i16;
            let r = ((2.0 * std::f32::consts::PI * 554.37 * t).sin() * 12000.0) as i16;
            buf.extend_from_slice(&l.to_le_bytes());
            buf.extend_from_slice(&r.to_le_bytes());
        }
        std::fs::write(path, buf).unwrap();
    }

    /// 媒体目录惰性扫描 + 异步按需解码 + 损坏 WAV 容错 + 空目录回退 + Baker 模式隔离守卫。
    #[test]
    fn media_dir_lazy_scan_async_decode_corrupt_error_and_baker_isolation() {
        let dir = std::env::temp_dir().join(format!(
            "rart_ar_media_dir_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let good_wav = dir.join("alpha_tone.wav");
        let good_wav_2 = dir.join("beta_tone.WAV");
        let corrupt_wav = dir.join("corrupt_bad.wav");
        let readme_txt = dir.join("notes.txt");
        write_test_pcm_wav(&good_wav, 48_000, 4800);
        write_test_pcm_wav(&good_wav_2, 48_000, 2400);
        std::fs::write(&corrupt_wav, b"NOT_A_VALID_WAV_HEADER").unwrap();
        std::fs::write(&readme_txt, b"ignore me").unwrap();

        // 1. 轻量扫描：枚举 .wav/.WAV，忽略 .txt，且**零提前解码**（全部处于 Unloaded）
        let quoted = PathBuf::from(format!("\"{}\"", dir.display()));
        let scanned = scan_media_dir(&quoted).expect("扫描媒体目录应成功");
        assert_eq!(scanned.len(), 3, "应枚举 3 个音频文件并忽略 .txt: {}", scanned.len());
        assert!(
            scanned.iter().all(|e| !e.is_loaded()),
            "目录扫描绝不能提前解码任何曲目"
        );

        // 2. 在 AudioBridge 上按需异步解码 + 损坏 WAV 容错不打断当前活动曲目
        let room = cr4_room();
        let mut bridge = AudioBridge::start_for_mode_with_media(
            &room,
            None,
            Some(&dir),
            None,
            None,
            None,
            -1.0,
            true,
            false,
        );
        assert_eq!(bridge.track_catalog.len(), 3);
        assert!(bridge.track_catalog[0].is_loaded(), "启动时应只解码首条活动曲目");
        assert!(!bridge.track_catalog[1].is_loaded(), "其余曲目必须保持惰性 Unloaded");
        assert!(!bridge.track_catalog[2].is_loaded());

        // 切到第 1 首（beta_tone.WAV）：异步解码完成并更新活动曲目
        bridge.select_track(1);
        assert!(bridge.track_loading_label.is_some());
        for _ in 0..200 {
            bridge.poll_track_decode(true);
            if bridge.track_loading_label.is_none() {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(bridge.track_loading_label.is_none());
        assert_eq!(bridge.active_track_idx, Some(1));
        assert!(bridge.track_catalog[1].is_loaded());
        assert!(bridge.media_dir_error.is_none());

        // 切到损坏 WAV（索引 2）：保留当前第 1 首活动曲目且给出非致命 media_dir_error
        bridge.select_track(2);
        for _ in 0..200 {
            bridge.poll_track_decode(true);
            if bridge.track_loading_label.is_none() {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(bridge.active_track_idx, Some(1), "损坏文件解码失败不得打断当前曲目");
        assert!(bridge.media_dir_error.is_some(), "损坏文件必须展示清晰错误");

        // 3. 模式隔离守卫：在 Baker 挂起态完成异步解码时，静默更新缓存，绝不恢复/启动音频会话
        let mut baker_bridge = AudioBridge::start_for_mode_with_media(
            &room,
            None,
            Some(&dir),
            None,
            None,
            None,
            -1.0,
            false,
            true,
        );
        assert!(baker_bridge.is_audio_suspended());
        assert!(baker_bridge.session.is_none());
        baker_bridge.select_track(1);
        for _ in 0..200 {
            baker_bridge.poll_track_decode(false);
            if baker_bridge.track_loading_label.is_none() {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(baker_bridge.active_track_idx, Some(1), "Baker 下仍应记录目标曲目供返回 Renderer 使用");
        assert!(baker_bridge.session.is_none(), "Baker 下完成曲目解码绝不能打开 SpatialSession");
        assert!(baker_bridge.is_audio_suspended(), "Baker 下必须继续保持硬挂起态");

        // 4. 空目录回退到内置合成立体声测试和弦（绝不空目录 panic）
        let empty_dir = dir.join("empty_sub");
        std::fs::create_dir_all(&empty_dir).unwrap();
        bridge.rescan_media_dir(Some(&empty_dir.to_string_lossy()));
        assert_eq!(bridge.track_catalog.len(), 1);
        assert!(bridge.track_catalog[0].is_loaded());
        assert!(bridge.track_catalog[0].label_en.contains("Built-in"));
        assert!(bridge.media_dir_error.is_some());

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// 输出设备切换在 Baker 硬挂起态与 `--no-audio` 下仅更新偏好，绝不偷偷打开音频流。
    #[test]
    fn output_device_selector_respects_baker_suspension_and_no_audio() {
        let room = cr4_room();

        // 1. Baker 离线挂起态
        let mut baker_bridge = AudioBridge::start_for_mode(
            &room,
            None,
            None,
            None,
            None,
            -1.0,
            false,
            true,
        );
        assert!(baker_bridge.is_audio_suspended());
        assert!(baker_bridge.session.is_none());
        assert_eq!(baker_bridge.selected_output_device_preference(), None);

        baker_bridge
            .select_output_device(Some("KM_HA04_Pro".into()))
            .expect("Baker 挂起态切换偏好应返回 Ok");
        assert_eq!(
            baker_bridge.selected_output_device_preference(),
            Some("KM_HA04_Pro")
        );
        assert!(baker_bridge.output_device_error.is_none());
        assert!(baker_bridge.session.is_none(), "Baker 下绝不能启动实时音频会话");
        assert!(baker_bridge.is_audio_suspended());

        // 空白字符串或 None 应归一为系统默认
        baker_bridge
            .select_output_device(Some("   ".into()))
            .expect("空白设备名应归一为系统默认");
        assert_eq!(baker_bridge.selected_output_device_preference(), None);
        assert!(baker_bridge.session.is_none());

        // 2. `--no-audio` 模式
        let mut muted_bridge = AudioBridge::start_for_mode(
            &room,
            None,
            None,
            None,
            None,
            -1.0,
            true,
            false,
        );
        assert!(muted_bridge.no_audio);
        assert!(muted_bridge.session.is_none());
        muted_bridge
            .select_output_device(Some("USB Reference DAC".into()))
            .expect("--no-audio 下更新设备偏好应返回 Ok");
        assert_eq!(
            muted_bridge.selected_output_device_preference(),
            Some("USB Reference DAC")
        );
        assert!(muted_bridge.output_device_error.is_none());
        assert!(muted_bridge.session.is_none());
    }

    /// 切换到不存在的输出设备失败时，必须回滚原设备偏好、记录 `output_device_error` 且不 panic。
    #[test]
    fn output_device_switch_failure_rolls_back_and_records_error() {
        let room = cr4_room();
        let mut bridge = AudioBridge::start_for_mode(
            &room,
            None,
            None,
            None,
            Some("Prev_Working_DAC".into()),
            -1.0,
            false,
            true,
        );
        // 模拟已在 Renderer 运行态但请求切换到拔出/不存在的 DAC
        bridge.suspended_in_baker_mode = false;
        bridge.suspended_for_baker = None;
        let err = bridge
            .select_output_device(Some("__rart_ar_nonexistent_dac_99999__".into()))
            .expect_err("不存在的输出设备必须返回 Err");
        assert!(
            err.contains("Output device switch failed") || err.contains("切换输出设备失败"),
            "错误信息应包含清晰切换失败说明: {err}"
        );
        assert_eq!(
            bridge.selected_output_device_preference(),
            Some("Prev_Working_DAC"),
            "切换失败后必须把偏好回滚为先前的设备"
        );
        assert!(
            bridge.output_device_error.is_some(),
            "切换失败后必须记录 output_device_error 供 HUD 展示"
        );
    }

    fn make_2x2x2_prepared(room: &LoadedRoom) -> HotReloadPrepared {
        let mut small = (*room.bundle).clone();
        small.geometry.vertices = vec![
            -1.0, -1.0, 0.0,
             1.0, -1.0, 0.0,
             1.0,  1.0, 0.0,
            -1.0,  1.0, 0.0,
            -1.0, -1.0, 2.0,
             1.0, -1.0, 2.0,
             1.0,  1.0, 2.0,
            -1.0,  1.0, 2.0,
        ];
        small.geometry.triangles = vec![
            0, 2, 1, 0, 3, 2,
            4, 5, 6, 4, 6, 7,
            0, 1, 5, 0, 5, 4,
            3, 7, 6, 3, 6, 2,
            0, 4, 7, 0, 7, 3,
            1, 2, 6, 1, 6, 5,
        ];
        small.geometry.normals = vec![
             0.0,  0.0, -1.0,  0.0,  0.0, -1.0,
             0.0,  0.0,  1.0,  0.0,  0.0,  1.0,
             0.0, -1.0,  0.0,  0.0, -1.0,  0.0,
             0.0,  1.0,  0.0,  0.0,  1.0,  0.0,
            -1.0,  0.0,  0.0, -1.0,  0.0,  0.0,
             1.0,  0.0,  0.0,  1.0,  0.0,  0.0,
        ];
        small.geometry.material_ids = vec![0; 12];
        small.topology.volume_m3 = 8.0;
        small.topology.surface_m2 = 24.0;
        HotReloadPrepared {
            bundle: Arc::new(small),
            tri_count: 12,
            t60_s: [0.45; 6],
            room_cache_ok: true,
        }
    }

    /// [H1] 切离 CR4 再切回时必须完整恢复用户的自定义 CR4 rigs / channel_routes / last_sub_delay_ms；
    /// 切入自定义房间时若用户自定义 rigs 已完整落在新房间内则不得盲目覆写；
    /// 且 `apply_confirmed_bundle_inner` 失败回滚必须一并还原 `channel_routes` 与 `last_sub_delay_ms`。
    #[test]
    fn h1_custom_rigs_preserved_across_ab_switch_and_rollback_restores_routes_and_sub_delay() {
        let room = cr4_room();
        let mut bridge =
            AudioBridge::start_for_mode(&room, None, None, None, None, -1.0, true, false);

        // 1. 在 CR4 原始房添加自定义装配 + 自定义通道路由 + 自定义 sub delay
        let custom_idx = bridge
            .add_rig(
                MountAssembly::FreeMount {
                    acoustic_pos_rart: [0.2, 0.3, 1.2],
                    yaw_deg: 0.0,
                    pitch_deg: 0.0,
                    roll_deg: 0.0,
                },
                SpeakerRole::CompactSubwoofer,
            )
            .expect("新增自定义装配应成功");
        let custom_id = bridge.rigs[custom_idx].id.clone();
        bridge.channel_routes[0] = Some(5);
        bridge.last_sub_delay_ms = 4.25;
        let orig_rig_count = bridge.rigs.len();
        assert!(bridge.custom_rigs_active);

        // 2. 切入 2×2×2 m 烘焙房（CR4 的旧 rigs 越界会被重适配到 2×2×2 m 内）
        let small_prep = make_2x2x2_prepared(&room);
        bridge
            .apply_confirmed_bundle_inner(small_prep, PathBuf::from("small_h1.sabundle"), false)
            .expect("切入 2×2×2 m 房间应成功");
        assert!(!bridge.is_startup_bundle);

        // 3. 切回 CR4 启动房：必须无损还原自定义装配、custom_rigs_active、channel_routes 与 last_sub_delay_ms
        bridge
            .restore_startup_bundle_for_renderer()
            .expect("切回 CR4 启动房应成功");
        assert!(bridge.is_startup_bundle);
        assert!(bridge.custom_rigs_active, "返回 CR4 必须保留 custom_rigs_active");
        assert_eq!(bridge.rigs.len(), orig_rig_count, "返回 CR4 必须恢复自定义装配数量");
        assert!(
            bridge.rigs.iter().any(|r| r.id == custom_id),
            "返回 CR4 必须恢复用户自定义的 {custom_id}"
        );
        assert_eq!(bridge.channel_routes[0], Some(5), "返回 CR4 必须恢复 channel_routes");
        assert!(
            (bridge.last_sub_delay_ms - 4.25).abs() < 1e-6,
            "返回 CR4 必须恢复 last_sub_delay_ms"
        );

        // 4. 若自定义 rigs 本身已经全部严格落在目标自定义房包围盒内，切入时不盲目覆写
        let mut fit_bridge =
            AudioBridge::start_for_mode(&room, None, None, None, None, -1.0, true, false);
        fit_bridge.rigs = vec![SpeakerRigNode {
            id: "IN_BOX_CUSTOM".into(),
            label: "In-Box Custom".into(),
            role: SpeakerRole::FullRange,
            visual_kind: SpeakerVisualKind::GenericMonitor,
            speaker_key: None,
            gain_db: -6.0,
            channel_route: Some(3),
            mirror_pair_id: None,
            mount: MountAssembly::FreeMount {
                acoustic_pos_rart: [0.0, 0.0, 1.0],
                yaw_deg: 0.0,
                pitch_deg: 0.0,
                roll_deg: 0.0,
            },
        }];
        fit_bridge.custom_rigs_active = true;
        fit_bridge.sync_rigs_to_audio(0.080);
        fit_bridge
            .apply_confirmed_bundle_inner(
                make_2x2x2_prepared(&room),
                PathBuf::from("small_keep_custom.sabundle"),
                false,
            )
            .expect("切入 2×2×2 m 房间应成功");
        assert_eq!(fit_bridge.rigs.len(), 1);
        assert_eq!(
            fit_bridge.rigs[0].id, "IN_BOX_CUSTOM",
            "已完全落在新房间包围盒内的自定义装配绝不能被盲目覆写"
        );

        // 5. 失败回滚：模拟 Renderer 活跃态下因 HRTF 缺失导致换包失败，必须回滚 channel_routes 与 last_sub_delay_ms
        let mut rb_bridge =
            AudioBridge::start_for_mode(&room, None, None, None, None, -1.0, false, true);
        rb_bridge.suspended_in_baker_mode = false;
        rb_bridge.suspended_for_baker = None;
        rb_bridge.hrtf_path = Some(PathBuf::from("__missing_hrtf_h1_rollback__.sahrf"));
        rb_bridge.channel_routes[0] = Some(7);
        rb_bridge.last_sub_delay_ms = 6.75;
        let err = rb_bridge
            .apply_confirmed_bundle_inner(
                make_2x2x2_prepared(&room),
                PathBuf::from("small_fail.sabundle"),
                false,
            )
            .expect_err("缺失 HRTF 时换包应失败并触发回滚");
        assert!(err.contains("失败"), "{err}");
        assert!(rb_bridge.is_startup_bundle, "失败回滚必须恢复原 startup 标记");
        assert_eq!(
            rb_bridge.channel_routes[0],
            Some(7),
            "失败回滚必须恢复 channel_routes"
        );
        assert!(
            (rb_bridge.last_sub_delay_ms - 6.75).abs() < 1e-6,
            "失败回滚必须恢复 last_sub_delay_ms"
        );
    }

    /// [H2] 在 `2×2×2 m` 自定义房间中调大 `set_stereo_spacing_m(10.0)` 或切换 `Surround51` 布局，
    /// 所有 `placements`、`scene.sources` 与 `rigs` 都必须严格落在 `[-1, 1] × [-1, 1] × [0, 2]` 内。
    #[test]
    fn h2_small_room_speaker_edits_clamp_all_placements_and_rigs_inside_bbox() {
        let room = cr4_room();
        let mut bridge =
            AudioBridge::start_for_mode(&room, None, None, None, None, -1.0, true, false);
        bridge
            .apply_confirmed_bundle_inner(
                make_2x2x2_prepared(&room),
                PathBuf::from("small_h2.sabundle"),
                false,
            )
            .expect("提升 2×2×2 m 房间应成功");

        let lo = [-1.0, -1.0, 0.0];
        let hi = [1.0, 1.0, 2.0];
        let (min_sp, max_sp) = bridge.active_room_spacing_bounds_m();
        assert!(min_sp <= 0.4 + 1e-6 && max_sp <= 1.5 + 1e-6, "2 m 房箱距上限应受房间净宽约束: ({min_sp}, {max_sp})");

        // 1. 拉满箱距 10 m
        bridge.set_stereo_spacing_m(10.0);
        assert!(
            bridge.stereo_spacing_m <= max_sp + 1e-4,
            "stereo_spacing_m 必须被钳位到房间可用宽度内: {}",
            bridge.stereo_spacing_m
        );
        for pl in &bridge.placements {
            assert!(
                AudioBridge::point_inside_bbox(pl.acoustic_pos_rart, lo, hi)
                    && AudioBridge::point_inside_bbox(pl.floor_pos_rart, lo, hi),
                "Stereo 10m 钳位后 placement {} 越界: ac={:?}, fl={:?}",
                pl.id,
                pl.acoustic_pos_rart,
                pl.floor_pos_rart
            );
        }
        for src in &bridge.scene.sources {
            assert!(
                AudioBridge::point_inside_bbox(src.pos, lo, hi),
                "Stereo 10m 钳位后 source {} 越界: {:?}",
                src.name,
                src.pos
            );
        }

        // 2. 切换 5.1 环绕布局（6 声道）
        bridge.set_layout_mode(SpeakerLayoutMode::Surround51);
        assert_eq!(bridge.placements.len(), 6);
        assert_eq!(bridge.scene.sources.len(), 6);
        assert_eq!(bridge.rigs.len(), 6);
        for pl in &bridge.placements {
            assert!(
                AudioBridge::point_inside_bbox(pl.acoustic_pos_rart, lo, hi)
                    && AudioBridge::point_inside_bbox(pl.floor_pos_rart, lo, hi),
                "Surround51 placement {} 越界: ac={:?}, fl={:?}",
                pl.id,
                pl.acoustic_pos_rart,
                pl.floor_pos_rart
            );
        }
        for src in &bridge.scene.sources {
            assert!(
                AudioBridge::point_inside_bbox(src.pos, lo, hi),
                "Surround51 source {} 越界: {:?}",
                src.name,
                src.pos
            );
        }
        for rig in &bridge.rigs {
            let ev = evaluate_rig_kinematics(rig);
            assert!(
                AudioBridge::point_inside_bbox(ev.acoustic_pos_rart, lo, hi)
                    && AudioBridge::point_inside_bbox(ev.floor_pos_rart, lo, hi),
                "Surround51 rig {} 越界: ac={:?}, fl={:?}",
                rig.id,
                ev.acoustic_pos_rart,
                ev.floor_pos_rart
            );
        }
    }

    /// [M1 + M2] Renderer 降级态（`suspended_in_baker_mode == false` 但保留 `suspended_for_baker` 恢复意图）下，
    /// 选择新输出设备必须立即触发重连尝试（绝不静默 defer），失败时回滚偏好、记录错误并保留原恢复意图。
    #[test]
    fn m1_m2_degraded_renderer_device_switch_attempts_resume_and_preserves_intent() {
        let room = cr4_room();
        let mut bridge = AudioBridge::start_for_mode(
            &room,
            None,
            None,
            None,
            Some("Old_Unplugged_DAC".into()),
            -2.0,
            false,
            true,
        );
        bridge.hrtf_path = Some(PathBuf::from("__missing_hrtf_m1_m2__.sahrf"));
        let expected_snap = SuspendedAudioSnapshot {
            was_playing: true,
            was_live_input_active: true,
            tracker_mode: Some(HeadTrackerMode::OpenTrackUdp),
        };
        bridge.suspended_for_baker = Some(expected_snap);
        assert!(bridge.suspended_in_baker_mode);

        // 1. 尝试进入 Renderer 失败：退出 Baker 挂起态（`suspended_in_baker_mode == false`），但保留 `suspended_for_baker`
        assert!(bridge.resume_from_baker().is_err());
        assert!(
            !bridge.suspended_in_baker_mode,
            "resume_from_baker 失败后已进入 Renderer 降级态，suspended_in_baker_mode 必须为 false"
        );
        assert!(!bridge.is_audio_suspended());
        assert_eq!(bridge.suspended_for_baker, Some(expected_snap));

        // 2. 在降级态切换新输出设备：绝不当作 Baker 态静默返回 Ok，必须立刻触发 resume_from_baker 重连尝试
        let err = bridge
            .select_output_device(Some("New_USB_DAC".into()))
            .expect_err("降级态选设备必须立即触发重连尝试并在 HRTF 缺失时返回 Err");
        assert!(
            err.contains("Output device switch failed") || err.contains("切换输出设备失败"),
            "{err}"
        );
        assert_eq!(
            bridge.selected_output_device_preference(),
            Some("Old_Unplugged_DAC"),
            "重连失败后必须回滚设备偏好"
        );
        assert!(bridge.output_device_error.is_some());
        assert_eq!(
            bridge.suspended_for_baker,
            Some(expected_snap),
            "重连失败后必须完整保留原恢复意图快照供下次选择好设备时还原"
        );
    }

    /// [M6] `rescan_media_dir` 遇到损坏的首个 `.wav` 时，绝不得将该损坏文件标为 `active_track_idx`，
    /// 同时保留当前真实播放曲目标签与非致命错误提示，后续切到有效曲目才更新 `active_track_idx`。
    #[test]
    fn m6_rescan_media_dir_with_corrupt_first_wav_never_marks_corrupt_track_active() {
        let base = std::env::temp_dir().join(format!(
            "rart_ar_m6_media_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        let good_dir = base.join("good_initial");
        let mixed_dir = base.join("mixed_corrupt_first");
        std::fs::create_dir_all(&good_dir).unwrap();
        std::fs::create_dir_all(&mixed_dir).unwrap();

        write_test_pcm_wav(&good_dir.join("initial_valid.wav"), 48_000, 2400);
        std::fs::write(mixed_dir.join("00_corrupt.wav"), b"BAD_WAV_DATA").unwrap();
        write_test_pcm_wav(&mixed_dir.join("01_valid.wav"), 48_000, 2400);

        let room = cr4_room();
        let mut bridge = AudioBridge::start_for_mode_with_media(
            &room,
            None,
            Some(&good_dir),
            None,
            None,
            None,
            -1.0,
            true,
            false,
        );
        assert_eq!(bridge.active_track_idx, Some(0));
        let initial_label = bridge.audio_label.clone();

        // 切到以损坏文件打头的新目录：解码完成前 active_track_idx 必须为 None（绝不预标 0）
        bridge.rescan_media_dir(Some(&mixed_dir.to_string_lossy()));
        assert_eq!(
            bridge.active_track_idx, None,
            "新目录首曲未解码成功前不得误标为 active"
        );
        assert_eq!(bridge.pending_track_idx, Some(0));

        // 轮询直到异步解码返回错误：active_track_idx 必须保持 None，播放标签保持旧曲目
        for _ in 0..200 {
            bridge.poll_track_decode(true);
            if bridge.track_loading_label.is_none() {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(
            bridge.active_track_idx, None,
            "首曲损坏解码失败后绝不能高亮损坏曲目为 active"
        );
        assert_eq!(bridge.pending_track_idx, None);
        assert!(bridge.media_dir_error.is_some());
        assert_eq!(
            bridge.audio_label, initial_label,
            "损坏文件失败时 audio_label 必须仍反映当前真实播放曲目"
        );

        // 点击第 1 首有效 WAV：解码成功后 active_track_idx 精确变为 Some(1) 且清空错误
        bridge.select_track(1);
        for _ in 0..200 {
            bridge.poll_track_decode(true);
            if bridge.track_loading_label.is_none() {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(bridge.active_track_idx, Some(1));
        assert!(bridge.media_dir_error.is_none());

        let _ = std::fs::remove_dir_all(&base);
    }

    /// [H1 边界回归] `startup → startup` 重载（例如经磁盘产物列表重新加载当前启动 CR4 `.sabundle` 或再次调用
    /// `restore_startup_bundle_for_renderer`）必须完整保留用户自定义装配、`custom_rigs_active == true`、
    /// `channel_routes` 与 `last_sub_delay_ms`，绝不回退为默认模板。
    #[test]
    fn h1_startup_to_startup_reload_preserves_custom_rigs() {
        let room = cr4_room();
        let mut bridge =
            AudioBridge::start_for_mode(&room, None, None, None, None, -1.0, true, false);
        assert!(bridge.is_startup_bundle);

        // 自定义编辑启动房间的装配、通道路由与子低延迟
        let added_idx = bridge
            .add_rig(
                MountAssembly::FreeMount {
                    acoustic_pos_rart: [0.5, -0.4, 1.35],
                    yaw_deg: 0.0,
                    pitch_deg: 0.0,
                    roll_deg: 0.0,
                },
                SpeakerRole::CompactSubwoofer,
            )
            .expect("新增自定义装配应成功");
        let added_id = bridge.rigs[added_idx].id.clone();
        let expected_rig_count = bridge.rigs.len();
        bridge.channel_routes[0] = Some(6);
        bridge.last_sub_delay_ms = 3.75;
        assert!(bridge.custom_rigs_active);

        // 1. 通过磁盘路径原地重载启动 CR4 .sabundle（startup → startup）
        let prepared = prepare_hot_reload(Arc::clone(&room.bundle)).unwrap();
        bridge
            .apply_prepared_bundle_for_renderer(prepared, room.bundle_path.clone())
            .expect("startup → startup 磁盘重载应成功");
        assert!(bridge.is_startup_bundle);
        assert!(
            bridge.custom_rigs_active,
            "startup → startup 重载必须保持 custom_rigs_active == true"
        );
        assert_eq!(bridge.rigs.len(), expected_rig_count);
        assert!(
            bridge.rigs.iter().any(|r| r.id == added_id),
            "startup → startup 重载必须保留自定义装配 {added_id}"
        );
        assert_eq!(bridge.channel_routes[0], Some(6));
        assert!((bridge.last_sub_delay_ms - 3.75).abs() < 1e-6);

        // 2. 再次调用 restore_startup_bundle_for_renderer（startup → startup）同样无损保留
        bridge
            .restore_startup_bundle_for_renderer()
            .expect("重复 restore_startup_bundle_for_renderer 应成功");
        assert!(bridge.custom_rigs_active);
        assert_eq!(bridge.rigs.len(), expected_rig_count);
        assert!(bridge.rigs.iter().any(|r| r.id == added_id));
        assert_eq!(bridge.channel_routes[0], Some(6));
        assert!((bridge.last_sub_delay_ms - 3.75).abs() < 1e-6);
    }

    #[test]
    fn baker_preview_fit_rigs_isolates_imported_bbox_and_restores_renderer_rigs() {
        let room = cr4_room();
        let mut bridge =
            AudioBridge::start_for_mode(&room, None, None, None, None, -6.0, true, true);
        let orig_anchor = bridge.stage_anchor_rart;
        let orig_mp1 = bridge.mp1_target_rart;
        let orig_rigs_len = bridge.rigs.len();
        let orig_custom = bridge.custom_rigs_active;

        let lo = [0.0, 0.0, 0.0];
        let hi = [2.0, 2.0, 2.0];
        bridge.preview_fit_rigs_for_imported_bbox(lo, hi);

        assert!(!bridge.rigs.is_empty());
        for rig in &bridge.rigs {
            let ev = evaluate_rig_kinematics(rig);
            assert!(
                AudioBridge::point_inside_bbox(ev.acoustic_pos_rart, lo, hi),
                "Baker 预览适配的音箱声学中心 {:?} 必须严格落在导入模型包围盒内",
                ev.acoustic_pos_rart
            );
        }

        // 未烘焙返回 Renderer 时完整恢复原 CR4 锚点与装配
        bridge.restore_rigs_after_baker_preview();
        assert_eq!(bridge.stage_anchor_rart, orig_anchor);
        assert_eq!(bridge.mp1_target_rart, orig_mp1);
        assert_eq!(bridge.rigs.len(), orig_rigs_len);
        assert_eq!(bridge.custom_rigs_active, orig_custom);
    }
}
