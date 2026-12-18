//! Bevy ↔ `rart-spatial::SpatialSession` 实时空间音频桥接层（`PLAN25 Phase 1`）。
//!
//! - 音频回调运行在独立 CoreAudio / WASAPI / ALSA 实时线程（严格零分配、零锁）；
//! - 每帧将 Bevy 相机四元数写入 `SpatialSession::set_external_pose` 实时驱动双耳 HRTF；
//! - 当玩家落座或漫游位移超过 `0.25 m`（且防抖 150 ms）时，异步调用
//!   `SpatialSession::request_scene_update` 触发后台重算与 30 ms 等功率无咔哒热切换。

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use bevy::prelude::*;
use rart_core::hrtf::Map;
use rart_spatial::{
    PoseDriver, RealtimeConfig, Scene, SpatialSession, SpatialSessionConfig, TrackAudio,
};

use crate::player::PlayerState;
use crate::room_pack::LoadedRoom;

/// Bevy 侧实时空间音频桥接对象（持有 `!Send` 的 `cpal::Stream`，以 `NonSend` 方式驻留在主线程）。
pub struct AudioBridge {
    pub session: Option<SpatialSession>,
    pub init_error: Option<String>,
    pub scene: Scene,
    pub master_gain_db: f32,
    pub playing: bool,
    pub audio_label: String,
    last_committed_listener: [f64; 3],
    last_move_at: Instant,
    pending_move: bool,
}

impl AudioBridge {
    /// 启动实时空间音频会话（找不到 WAV 时自动合成内置测试弦乐拨弦和弦，保证零依赖即开即响）。
    pub fn start(
        room: &LoadedRoom,
        hrtf_path: Option<&Path>,
        audio_override: Option<&Path>,
        device_name: Option<String>,
        gain_db: f32,
        no_audio: bool,
    ) -> Self {
        let scene = room.pack.initial_scene();
        let last_committed_listener = scene.listener;
        if no_audio {
            return Self {
                session: None,
                init_error: Some("已通过 --no-audio 禁用音频输出".into()),
                scene,
                master_gain_db: gain_db,
                playing: false,
                audio_label: "Muted (--no-audio)".into(),
                last_committed_listener,
                last_move_at: Instant::now(),
                pending_move: false,
            };
        }

        match start_session_inner(room, &scene, hrtf_path, audio_override, device_name, gain_db) {
            Ok((session, audio_label)) => Self {
                session: Some(session),
                init_error: None,
                scene,
                master_gain_db: gain_db,
                playing: true,
                audio_label,
                last_committed_listener,
                last_move_at: Instant::now(),
                pending_move: false,
            },
            Err(e) => {
                eprintln!("[rart-ar audio] 实时音频初始化失败（已降级为纯视觉模式）: {e}");
                Self {
                    session: None,
                    init_error: Some(e),
                    scene,
                    master_gain_db: gain_db,
                    playing: false,
                    audio_label: "Unavailable".into(),
                    last_committed_listener,
                    last_move_at: Instant::now(),
                    pending_move: false,
                }
            }
        }
    }

    pub fn set_playing(&mut self, playing: bool) {
        self.playing = playing;
        if let Some(s) = &self.session {
            s.set_playing(playing);
        }
    }

    pub fn set_master_gain_db(&mut self, gain_db: f32) {
        self.master_gain_db = gain_db;
        if let Some(s) = &self.session {
            s.set_master_gain_db(gain_db);
        }
    }

    pub fn force_scene_refresh(&mut self, listener_rart: [f64; 3], crossfade_s: f64) {
        self.scene.listener = listener_rart;
        self.last_committed_listener = listener_rart;
        self.pending_move = false;
        self.last_move_at = Instant::now();
        if let Some(s) = &self.session {
            let _ = s.request_scene_update_with_crossfade(self.scene.clone(), None, crossfade_s);
        }
    }
}

fn start_session_inner(
    room: &LoadedRoom,
    scene: &Scene,
    hrtf_path: Option<&Path>,
    audio_override: Option<&Path>,
    device_name: Option<String>,
    gain_db: f32,
) -> Result<(SpatialSession, String), String> {
    let hrtf_file = resolve_hrtf_path(hrtf_path)?;
    let hrtf_bytes = std::fs::read(&hrtf_file)
        .map_err(|e| format!("读取 HRTF 文件 {} 失败: {e}", hrtf_file.display()))?;
    let hrtf = Arc::new(
        Map::parse(&hrtf_bytes)
            .map_err(|e| format!("解析 HRTF 文件 {} 失败: {e}", hrtf_file.display()))?,
    );

    let (track, label) = load_primary_track(room, audio_override)?;
    let init_q = rart_core::pose::math::Quat::from_ypr_deg(room.pack.default_spawn.yaw_deg, 0.0, 0.0);
    let gain_lin = 10.0f32.powf(gain_db / 20.0);

    let session = SpatialSession::start(SpatialSessionConfig {
        device_name,
        bundle: Arc::clone(&room.bundle),
        hrtf,
        initial_scene: scene.clone(),
        source_directivities: Vec::new(),
        tracks: vec![track],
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
    Ok((session, label))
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
            .join("../261211-rart-spatial/tests/assets/sadie2_d1_az30_el15.sahrf"),
    ];
    for c in candidates {
        if c.exists() {
            return Ok(c);
        }
    }
    Err("未找到默认 HRTF 文件，请通过 --hrtf <file.sahrf> 指定".into())
}

fn load_primary_track(
    room: &LoadedRoom,
    audio_override: Option<&Path>,
) -> Result<(TrackAudio, String), String> {
    let candidate = audio_override.map(Path::to_path_buf).or_else(|| {
        room.pack
            .default_sources
            .first()
            .and_then(|s| s.audio_file.as_deref())
            .map(|rel| crate::room_pack::RoomPack::resolve_path(&room.base_dir, rel))
            .filter(|p| p.exists())
    });

    if let Some(wav_path) = candidate {
        let bytes = std::fs::read(&wav_path)
            .map_err(|e| format!("读取干声 WAV {} 失败: {e}", wav_path.display()))?;
        let wav = rart_spatial::wav::read_wav(&bytes)
            .map_err(|e| format!("解析干声 WAV {} 失败: {e}", wav_path.display()))?;
        let mono = wav.mono();
        let fs = wav.fs;
        let label = wav_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("audio.wav")
            .to_string();
        return Ok((TrackAudio::new(mono, fs), label));
    }

    // 兜底：4 秒内置柔和拨弦测试音，无外部 WAV 也能直观试听房间混响与方位感
    let fs = 48_000.0;
    let samples = synth_test_arpeggio(fs, 4.0);
    Ok((TrackAudio::new(samples, fs), "Built-in Test Pluck (48 kHz)".into()))
}

fn synth_test_arpeggio(fs: f64, dur_s: f64) -> Vec<f32> {
    let n = (fs * dur_s).round() as usize;
    let mut out = vec![0.0f32; n];
    let notes = [261.63f64, 329.63, 392.00, 523.25, 392.00, 329.63, 293.66, 392.00];
    let step_s = dur_s / notes.len() as f64;
    for (idx, &f0) in notes.iter().enumerate() {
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
            out[pos] += (0.22 * env * s) as f32;
        }
    }
    out
}

/// 三段式连续漫游音频同步（`PLAN25 Phase 1.5`）：
/// - Layer 1（每帧）：零锁写入相机四元数与精确听者坐标，音频线程每 2.67 ms 连续平滑直达声；
/// - Layer 2（常驻）：共享 FDN 延迟线与混响尾在热切换间无缝移交、永不抽空；
/// - Layer 3（滑窗 0.18 m / 80 ms 或按 `F` 落座）：后台快速重算早期反射与模态并执行 120 ms 预热长淡化。
pub fn sync_audio_system(
    keys: Res<ButtonInput<KeyCode>>,
    player: Res<PlayerState>,
    mut audio: NonSendMut<AudioBridge>,
) {
    if keys.just_pressed(KeyCode::Space) {
        let next = !audio.playing;
        audio.set_playing(next);
    }

    if let Some(session) = &audio.session {
        session.set_external_pose(player.head_quat_rart);
        session.set_listener_position(player.eye_pos_rart);
    }

    if player.seat_just_changed {
        audio.force_scene_refresh(player.eye_pos_rart, 0.100);
        return;
    }

    let d = dist3(player.eye_pos_rart, audio.last_committed_listener);
    if d > 0.18 {
        if !audio.pending_move {
            audio.pending_move = true;
            // 距上次提交已满 80 ms 则立即刷新，实现边走边丝滑跟进早反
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
