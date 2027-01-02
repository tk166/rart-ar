//! `bevy_egui` 极简 HUD 控制台与座位交互提示（`PLAN25 Phase 1`）。

use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::Arc;

use avian3d::prelude::*;
use bevy::prelude::*;
use bevy_egui::{egui, EguiContexts};
use rart_spatial::{CalibrationStatus, PitchAxisCalibrationStatus, MAX_LIVE_SOURCES};

use crate::audio::{AudioBridge, AudioInputSource, HeadTrackerMode};
use crate::acoustic_elements::{
    AbGroup, AcousticElementState, ElementKind,
};
use crate::baker_sidecar::{BakePreset, BakerSidecar};
use crate::constraints::{constrain_rig_to_room, GameLayer};
use crate::coords::bevy_to_rart_vec3;
use crate::editor::{mirror_selected_partner, AssemblyEditorState, EditorGizmoMode};
use crate::face_select::{
    AcousticPreset, FaceGroupStat, FaceMaterial, FacePainterState, FaceSelectTool,
    SurfaceNormalClass, BAND_HZ,
};
use crate::import::{write_obj_file, PreflightOverlay, RoomImportState, UnitScale, SourceUpAxis};
use crate::player::PlayerState;
use crate::project::RartProject;
use crate::rigs::{
    cabinet_extents_m, evaluate_rig_kinematics, min_wall_arm_length, yaw_tilt_deg_from_aim_rart,
    MountAssembly, CEILING_DROP_MAX_M, CEILING_DROP_MIN_M, CEILING_TILT_MAX_DEG,
    CEILING_TILT_MIN_DEG, FLOOR_STAND_BASE_RADIUS_MAX_M, FLOOR_STAND_BASE_RADIUS_MIN_M,
    FLOOR_STAND_HEIGHT_MAX_M, FLOOR_STAND_HEIGHT_MIN_M, FLOOR_STAND_TILT_MAX_DEG,
    FLOOR_STAND_TILT_MIN_DEG, WALL_ARM_MAX_M, WALL_PAN_MAX_DEG, WALL_PAN_MIN_DEG,
    WALL_TILT_MAX_DEG, WALL_TILT_MIN_DEG,
};
use crate::speakers::SpeakerRole;
use crate::stereo::{QualityPreset, StereoConfig, StereoMode};
use crate::StartupRoom;

/// 跨平台系统 CJK 字体候选路径（免仓库内嵌大字体文件，按优先级回退）。
const SYSTEM_CJK_FONT_CANDIDATES: &[&str] = &[
    // 项目本地可选覆盖
    "assets/cjk.ttf",
    "assets/cjk.otf",
    // macOS 原生中文字体
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/STHeiti Light.ttc",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    // Windows 原生中文字体
    "C:\\Windows\\Fonts\\msyh.ttc",
    "C:\\Windows\\Fonts\\simhei.ttf",
    "C:\\Windows\\Fonts\\simsun.ttc",
    // Linux 常见 Noto / 文泉驿 CJK 字体
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansSC-Regular.otf",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
];

fn load_system_cjk_font_bytes() -> Option<(&'static str, Vec<u8>)> {
    for &path in SYSTEM_CJK_FONT_CANDIDATES {
        if Path::new(path).exists() {
            if let Ok(bytes) = std::fs::read(path) {
                if !bytes.is_empty() {
                    return Some((path, bytes));
                }
            }
        }
    }
    None
}

fn install_cjk_fonts(ctx: &egui::Context) {
    let Some((path, bytes)) = load_system_cjk_font_bytes() else {
        eprintln!("[rart-ar ui] 未找到系统 CJK 字体，中文可能显示为方块");
        return;
    };
    let mut fonts = egui::FontDefinitions::default();
    fonts.font_data.insert(
        "system_cjk".to_owned(),
        Arc::new(egui::FontData::from_owned(bytes)),
    );
    // 作为回退字体追加到 Proportional 和 Monospace（拉丁字符继续保持默认清晰度，中文无缝回退到系统 CJK）
    if let Some(fam) = fonts.families.get_mut(&egui::FontFamily::Proportional) {
        fam.push("system_cjk".to_owned());
    }
    if let Some(fam) = fonts.families.get_mut(&egui::FontFamily::Monospace) {
        fam.push("system_cjk".to_owned());
    }
    ctx.set_fonts(fonts);
    eprintln!("[rart-ar ui] 已加载中文字体: {path}");
}

/// HUD 界面语言（默认全英文，可在面板顶部一键切换中/英文）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum UiLang {
    #[default]
    En,
    Zh,
}

impl UiLang {
    #[inline]
    pub fn is_zh(self) -> bool {
        matches!(self, Self::Zh)
    }
}

#[derive(Resource)]
pub struct HudState {
    pub visible: bool,
    pub show_wireframe: bool,
    pub lang: UiLang,
    pub room_title_en: String,
    pub room_title_zh: String,
    pub room_volume_m3: f64,
    pub room_triangles: usize,
    pub t60_summary: [f64; 6],
    /// 点击 "Reset Peak" 时记录的过载/限幅样本基线，用于 HUD 增量展示。
    pub clipped_baseline: u64,
}

impl HudState {
    pub fn room_title(&self) -> &str {
        if self.lang.is_zh() {
            &self.room_title_zh
        } else {
            &self.room_title_en
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn hud_ui_system(
    mut font_ready: Local<bool>,
    keys: Res<ButtonInput<KeyCode>>,
    mut contexts: EguiContexts,
    room: Res<StartupRoom>,
    mut hud: ResMut<HudState>,
    mut player: ResMut<PlayerState>,
    mut stereo: ResMut<StereoConfig>,
    mut editor: ResMut<AssemblyEditorState>,
    spatial_query: SpatialQuery,
    mut audio: NonSendMut<AudioBridge>,
    mut import_state: ResMut<RoomImportState>,
    mut preflight: ResMut<PreflightOverlay>,
    mut painter: ResMut<FacePainterState>,
    mut elements: ResMut<AcousticElementState>,
    mut baker: ResMut<BakerSidecar>,
) {
    let Ok(ctx) = contexts.ctx_mut() else {
        return;
    };
    if !ctx.egui_wants_keyboard_input() && keys.just_pressed(KeyCode::KeyH) {
        hud.visible = !hud.visible;
    }
    if !*font_ready {
        install_cjk_fonts(ctx);
        *font_ready = true;
    }

    let is_zh = hud.lang.is_zh();

    // 底部居中座位交互提示条（即使隐藏侧栏也始终可见）
    let prompt = if let Some(idx) = player.seated_idx {
        let lbl = player
            .pack
            .seats
            .get(idx)
            .map(|s| s.display_label(is_zh))
            .unwrap_or(if is_zh { "座位" } else { "Seat" });
        if is_zh {
            Some(format!("已落座: {lbl}   |   [F] / [WASD] 起身"))
        } else {
            Some(format!("Seated: {lbl}   |   [F] / [WASD] Stand up"))
        }
    } else if let Some((idx, dist)) = player.nearest_seat {
        let lbl = player
            .pack
            .seats
            .get(idx)
            .map(|s| s.display_label(is_zh))
            .unwrap_or(if is_zh { "座位" } else { "Seat" });
        if is_zh {
            Some(format!("[F] 落座 · {lbl} ({dist:.1} m)"))
        } else {
            Some(format!("[F] Sit down · {lbl} ({dist:.1} m)"))
        }
    } else {
        None
    };

    if let Some(msg) = prompt {
        if stereo.mode.is_sbs() {
            // SBS 3D 模式下在左右半屏中心对称渲染座位提示条，双目自动融合为单像零重影
            let rect = ctx.content_rect();
            let half_w = rect.width() * 0.5;
            let y = rect.bottom() - 56.0;
            for (tag, cx) in [("seat_prompt_l", half_w * 0.5), ("seat_prompt_r", half_w * 1.5)] {
                egui::Area::new(egui::Id::new(tag))
                    .pivot(egui::Align2::CENTER_CENTER)
                    .fixed_pos([cx, y])
                    .show(ctx, |ui| {
                        draw_seat_prompt_pill(ui, &msg);
                    });
            }
        } else {
            egui::Area::new(egui::Id::new("seat_prompt"))
                .anchor(egui::Align2::CENTER_BOTTOM, [0.0, -28.0])
                .show(ctx, |ui| {
                    draw_seat_prompt_pill(ui, &msg);
                });
        }
    }

    if !hud.visible {
        return;
    }

    let max_hud_h = (ctx.content_rect().height() - 28.0).max(240.0);
    egui::Window::new("RART AR")
        .default_pos([14.0, 14.0])
        .default_width(348.0)
        .max_height(max_hud_h)
        .vscroll(true)
        .resizable(true)
        .show(ctx, |ui| {
            // 顶部栏：房间标题 + 右侧 EN / 中文 语言切换按钮
            ui.horizontal(|ui| {
                ui.heading(hud.room_title());
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.selectable_label(hud.lang == UiLang::Zh, "中文").clicked() {
                        hud.lang = UiLang::Zh;
                    }
                    if ui.selectable_label(hud.lang == UiLang::En, "EN").clicked() {
                        hud.lang = UiLang::En;
                    }
                });
            });
            let is_zh = hud.lang.is_zh();
            if is_zh {
                ui.label(format!(
                    "容积: {:.0} m³  |  网格: {} 面",
                    hud.room_volume_m3, hud.room_triangles
                ));
            } else {
                ui.label(format!(
                    "Volume: {:.0} m³  |  Mesh: {} tris",
                    hud.room_volume_m3, hud.room_triangles
                ));
            }
            ui.label(format!(
                "T60 (125–4k): {:.2} / {:.2} / {:.2} / {:.2} / {:.2} / {:.2} s",
                hud.t60_summary[0],
                hud.t60_summary[1],
                hud.t60_summary[2],
                hud.t60_summary[3],
                hud.t60_summary[4],
                hud.t60_summary[5],
            ));
            ui.separator();

            // 听者位置与姿态
            let (y, p, r) = player.head_quat_rart.to_ypr_deg();
            if is_zh {
                ui.label(format!(
                    "听者位置 (RART m): [{:.2}, {:.2}, {:.2}]",
                    player.eye_pos_rart[0], player.eye_pos_rart[1], player.eye_pos_rart[2]
                ));
                ui.label(format!(
                    "头部姿态: 偏航 {:+.1}°  俯仰 {:+.1}°  横滚 {:+.1}°",
                    y, p, r
                ));
            } else {
                ui.label(format!(
                    "Listener (RART m): [{:.2}, {:.2}, {:.2}]",
                    player.eye_pos_rart[0], player.eye_pos_rart[1], player.eye_pos_rart[2]
                ));
                ui.label(format!(
                    "Head YPR: yaw {:+.1}°  pitch {:+.1}°  roll {:+.1}°",
                    y, p, r
                ));
            }
            if let Some(target_pos) = crate::room_pack::sources_centroid_rart(&player.pack.default_sources) {
                let q_audio = audio
                    .session
                    .as_ref()
                    .map(|s| s.latest_pose().q)
                    .unwrap_or(player.head_quat_rart);
                let dx = target_pos[0] - player.eye_pos_rart[0];
                let dy = target_pos[1] - player.eye_pos_rart[1];
                let dz = target_pos[2] - player.eye_pos_rart[2];
                let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                if dist > 1e-6 {
                    let w_dir = [dx / dist, dy / dist, dz / dist];
                    let d_head = q_audio.rotate_inv(w_dir);
                    let az = d_head[1].atan2(d_head[0]).to_degrees();
                    let el = d_head[2].clamp(-1.0, 1.0).asin().to_degrees();
                    let fb = if d_head[0] >= 0.15 {
                        if is_zh { "前" } else { "Front" }
                    } else if d_head[0] <= -0.15 {
                        if is_zh { "后" } else { "Back" }
                    } else if is_zh {
                        "侧"
                    } else {
                        "Side"
                    };
                    let lr = if d_head[1] >= 0.15 {
                        if is_zh { "左" } else { "L" }
                    } else if d_head[1] <= -0.15 {
                        if is_zh { "右" } else { "R" }
                    } else if is_zh {
                        "中"
                    } else {
                        "C"
                    };
                    let stage_lbl = if is_zh { "舞台方位" } else { "Stage (Head)" };
                    ui.label(format!(
                        "{stage_lbl}: az {:+.1}° el {:+.1}° [{fb}·{lr}] ({dist:.1} m)",
                        az, el
                    ));
                }
            }

            // 快捷座位切换
            if !player.pack.seats.is_empty() {
                ui.add_space(4.0);
                ui.label(
                    egui::RichText::new(if is_zh {
                        "听音座位（点击或按 F 落座）:"
                    } else {
                        "Seats (click or press F):"
                    })
                    .strong(),
                );
                let mut clicked_cmd: Option<Option<usize>> = None;
                ui.horizontal_wrapped(|ui| {
                    for (idx, seat) in player.pack.seats.iter().enumerate() {
                        let active = player.seated_idx == Some(idx);
                        if ui.selectable_label(active, seat.display_label(is_zh)).clicked() {
                            clicked_cmd = Some(Some(idx));
                        }
                    }
                    if player.seated_idx.is_some()
                        && ui
                            .button(if is_zh { "起身" } else { "Stand up" })
                            .clicked()
                    {
                        clicked_cmd = Some(None);
                    }
                });
                if let Some(cmd) = clicked_cmd {
                    player.pending_seat_cmd = Some(cmd);
                }
            }

            ui.separator();
            ui.label(
                egui::RichText::new(if is_zh {
                    "实时空间音频"
                } else {
                    "Real-Time Spatial Audio"
                })
                .strong(),
            );
            if let Some(err) = audio.init_error.clone() {
                ui.colored_label(egui::Color32::from_rgb(248, 113, 113), err);
                // M4：初始化失败 / 换包降级后允许手动重连（`--no-audio` 除外）
                if audio.session.is_none() && !audio.no_audio {
                    ui.horizontal(|ui| {
                        if ui
                            .button(if is_zh { "重连音频" } else { "Retry Audio" })
                            .clicked()
                        {
                            // 失败原因会写进 `init_error` 并在下一帧显示
                            let _ = audio.retry_audio_session();
                        }
                        ui.label(
                            egui::RichText::new(if is_zh {
                                "（设备恢复后可不重启重连）"
                            } else {
                                "(reconnect without restarting)"
                            })
                            .small()
                            .weak(),
                        );
                    });
                }
            } else if audio.session.is_some() {
                let (
                    dev_name,
                    dev_fs,
                    eng_fs,
                    dev_ch,
                    peak_dbfs,
                    rms_l_dbfs,
                    rms_r_dbfs,
                    ild_db,
                    audio_yaw_deg,
                    avg_cb_us,
                    max_cb_us,
                    budget_us,
                    cpu_pct,
                    xruns,
                    clipped_total,
                    swaps,
                    rebuild_ms,
                    rebuild_err,
                ) = {
                    let s = audio.session.as_ref().unwrap();
                    let st = s.stats();
                    (
                        s.device_name().to_string(),
                        s.device_fs(),
                        s.engine_fs(),
                        s.channels(),
                        st.peak_dbfs(),
                        st.rms_l_dbfs(),
                        st.rms_r_dbfs(),
                        st.ild_l_minus_r_db(),
                        st.active_yaw_deg(),
                        st.avg_callback_us(),
                        st.max_callback_us.load(Ordering::Relaxed),
                        st.last_budget_us.load(Ordering::Relaxed),
                        st.avg_cpu_load_pct(),
                        st.xruns.load(Ordering::Relaxed),
                        st.clipped_samples.load(Ordering::Relaxed),
                        st.swaps_completed.load(Ordering::Relaxed),
                        s.last_rebuild_ms(),
                        s.last_rebuild_error(),
                    )
                };
                let dev_prefix = if is_zh { "设备" } else { "Device" };
                if (dev_fs - eng_fs).abs() > 1.0 {
                    ui.label(format!(
                        "{dev_prefix}: {} ({:.0} Hz ← DSP {:.0} Hz, {} ch)",
                        dev_name, dev_fs, eng_fs, dev_ch
                    ));
                } else {
                    ui.label(format!(
                        "{dev_prefix}: {} ({:.0} Hz, {} ch)",
                        dev_name, dev_fs, dev_ch
                    ));
                }

                // 输入源切换：本地干声曲目 vs 实时虚拟声卡多声道输入
                ui.add_space(2.0);
                let mut next_input_src = audio.input_source;
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new(if is_zh { "音频输入源:" } else { "Input Source:" })
                            .small()
                            .strong(),
                    );
                    for src in [AudioInputSource::LocalTrack, AudioInputSource::LiveVirtualAudio] {
                        if ui
                            .selectable_label(next_input_src == src, src.label(is_zh))
                            .clicked()
                        {
                            next_input_src = src;
                        }
                    }
                });
                if next_input_src != audio.input_source {
                    audio.set_input_source(next_input_src);
                }

                if audio.input_source == AudioInputSource::LocalTrack {
                    // 无损试听干声曲目实时热切换（弦乐四重奏 HF ↔ 流行摇滚 LF）
                    if !audio.track_catalog.is_empty() {
                        ui.label(
                            egui::RichText::new(if is_zh {
                                "试听曲目 (无损 FLAC/WAV):"
                            } else {
                                "Source Track (Lossless FLAC/WAV):"
                            })
                            .small()
                            .strong(),
                        );
                        let mut picked_track: Option<usize> = None;
                        ui.horizontal_wrapped(|ui| {
                            for (idx, tr) in audio.track_catalog.iter().enumerate() {
                                let active = idx == audio.active_track_idx;
                                if ui.selectable_label(active, tr.display_label(is_zh)).clicked() {
                                    picked_track = Some(idx);
                                }
                            }
                        });
                        if let Some(idx) = picked_track {
                            audio.select_track(idx);
                        }
                    } else {
                        ui.label(format!(
                            "{}: {}",
                            if is_zh { "曲目" } else { "Track" },
                            audio.audio_label
                        ));
                    }
                } else {
                    draw_live_virtual_audio_ui(ui, &mut audio, is_zh);
                }

                ui.horizontal(|ui| {
                    let btn_label = match (audio.playing, is_zh) {
                        (true, true) => "暂停 (Space)",
                        (false, true) => "播放 (Space)",
                        (true, false) => "Pause (Space)",
                        (false, false) => "Play (Space)",
                    };
                    if ui.button(btn_label).clicked() {
                        let next = !audio.playing;
                        audio.set_playing(next);
                    }
                    if ui
                        .button(if is_zh { "朝向舞台 (R)" } else { "Recenter (R)" })
                        .clicked()
                    {
                        if let Some(target) =
                            crate::room_pack::sources_centroid_rart(&player.pack.default_sources)
                        {
                            let yaw = crate::coords::rart_facing_yaw_deg(
                                player.eye_pos_rart,
                                target,
                            );
                            player.yaw_rad = yaw.to_radians() as f32;
                            player.pitch_rad = 0.0;
                            if audio.is_hardware_tracker_active() {
                                audio.set_tracker_reference_yaw_deg(yaw);
                                audio.recenter_tracker();
                            }
                        } else if audio.is_hardware_tracker_active() {
                            audio.recenter_tracker();
                        }
                    }
                    if ui
                        .button(if is_zh { "重置峰值" } else { "Reset Peak" })
                        .clicked()
                    {
                        if let Some(s) = &audio.session {
                            s.stats().reset_perf_peaks();
                            hud.clipped_baseline = clipped_total;
                        }
                    }
                });
                ui.horizontal(|ui| {
                    ui.label(if is_zh { "声道自检:" } else { "Channel Check:" });
                    if ui.button("Ping L (Ch0)").clicked() {
                        if let Some(s) = &audio.session {
                            s.trigger_channel_ping(false);
                        }
                    }
                    if ui.button("Ping R (Ch1)").clicked() {
                        if let Some(s) = &audio.session {
                            s.trigger_channel_ping(true);
                        }
                    }
                });

                let mut gain = audio.master_gain_db;
                if ui
                    .add(
                        egui::Slider::new(&mut gain, -36.0..=20.0)
                            .text(if is_zh { "主增益 (dB)" } else { "Gain (dB)" }),
                    )
                    .changed()
                {
                    audio.set_master_gain_db(gain);
                }

                let perf_color = if xruns > 0 {
                    egui::Color32::from_rgb(248, 113, 113)
                } else if cpu_pct > 55.0 {
                    egui::Color32::from_rgb(251, 191, 36)
                } else {
                    egui::Color32::from_rgb(134, 239, 172)
                };
                ui.colored_label(
                    perf_color,
                    format!(
                        "RT CPU: {:.1}% | CB avg/max: {}/{} µs (budget {} µs) | Xruns: {}",
                        cpu_pct, avg_cb_us, max_cb_us, budget_us, xruns
                    ),
                );
                let ild_side = if ild_db > 0.8 {
                    "← L"
                } else if ild_db < -0.8 {
                    "→ R"
                } else {
                    "· C"
                };
                ui.label(format!(
                    "RT Yaw: {:+.1}° | Out L/R: {:.1}/{:.1} dBFS (ILD {:+.1} dB {})",
                    audio_yaw_deg, rms_l_dbfs, rms_r_dbfs, ild_db, ild_side
                ));
                let clipped_since_reset = clipped_total.saturating_sub(hud.clipped_baseline);
                let clip_tag = if clipped_since_reset > 0 {
                    format!(
                        " [{} {}]",
                        if is_zh { "限幅/过载" } else { "CLIP/LIM" },
                        clipped_since_reset
                    )
                } else {
                    String::new()
                };
                let peak_text = format!(
                    "Peak: {:.1} dBFS{}  |  Rebuild: {:.1} ms  |  Swaps: {}",
                    peak_dbfs, clip_tag, rebuild_ms, swaps,
                );
                if clipped_since_reset > 0 || peak_dbfs >= -0.1 {
                    ui.colored_label(egui::Color32::from_rgb(248, 113, 113), peak_text);
                } else if peak_dbfs >= -1.0 {
                    ui.colored_label(egui::Color32::from_rgb(251, 191, 36), peak_text);
                } else {
                    ui.label(peak_text);
                }
                if let Some(err) = rebuild_err {
                    ui.colored_label(egui::Color32::from_rgb(251, 191, 36), err);
                }
            }

            if !audio.speaker_catalog.is_empty() {
                ui.add_space(4.0);
                ui.label(
                    egui::RichText::new(if is_zh {
                        "音箱建模与实测指向性:"
                    } else {
                        "Speakers & Measured Directivity:"
                    })
                    .strong(),
                );
                let mut picked_speaker: Option<usize> = None;
                ui.horizontal_wrapped(|ui| {
                    for (idx, spk) in audio.speaker_catalog.iter().enumerate() {
                        let active = idx == audio.active_speaker_idx;
                        if ui.selectable_label(active, spk.display_label(is_zh)).clicked() {
                            picked_speaker = Some(idx);
                        }
                    }
                });
                if let Some(idx) = picked_speaker {
                    audio.select_speaker(idx);
                }
                if let Some(spk) = audio.active_speaker() {
                    let di = spk.di_db;
                    let is_l100 = spk.visual_kind
                        == crate::speakers::SpeakerVisualKind::JblL100ClassicMkii
                        && spk.model_glb.is_none();
                    let is_line_array = spk.is_line_array_rig();
                    ui.label(
                        egui::RichText::new(format!(
                            "DI (125–4k): {:.1} / {:.1} / {:.1} / {:.1} / {:.1} / {:.1} dB",
                            di[0], di[1], di[2], di[3], di[4], di[5],
                        ))
                        .small()
                        .color(egui::Color32::from_rgb(160, 210, 255)),
                    );
                    let preamp_db = spk.visual_kind.relative_preamp_db();
                    let spec_txt = spk.visual_kind.power_spec_summary(is_zh);
                    ui.label(
                        egui::RichText::new(format!(
                            "{}: {:+.1} dB  ({})",
                            if is_zh { "功率前级" } else { "Power Preamp" },
                            preamp_db,
                            spec_txt,
                        ))
                        .small()
                        .color(egui::Color32::from_rgb(251, 191, 36)),
                    );
                    if is_l100 {
                        let mut next_grille = audio.grille_style;
                        ui.horizontal_wrapped(|ui| {
                            for g in [
                                crate::speakers::GrilleStyle::Exposed,
                                crate::speakers::GrilleStyle::OrangeQuadrex,
                                crate::speakers::GrilleStyle::BlackQuadrex,
                            ] {
                                if ui.selectable_label(next_grille == g, g.label(is_zh)).clicked() {
                                    next_grille = g;
                                }
                            }
                        });
                        if next_grille != audio.grille_style {
                            audio.set_grille_style(next_grille);
                        }
                    }
                    if is_line_array && !audio.layout_mode.is_surround() {
                        ui.add_space(3.0);
                        ui.label(
                            egui::RichText::new(if is_zh {
                                format!(
                                    "线阵分频与 PEQ DSP（超低声程对齐延迟 {:.2} ms）:",
                                    audio.last_sub_delay_ms
                                )
                            } else {
                                format!(
                                    "Line Array Crossover & PEQ (Sub Align Delay {:.2} ms):",
                                    audio.last_sub_delay_ms
                                )
                            })
                            .small()
                            .strong()
                            .color(egui::Color32::from_rgb(134, 239, 172)),
                        );
                        let mut sub_mode = audio.sub_cardioid_mode;
                        let mut xover = audio.crossover_hz;
                        let mut sub_trim = audio.sub_trim_db;
                        let mut hf_air = audio.hf_air_db;
                        let mut trim_h = audio.array_trim_height_m;
                        ui.horizontal_wrapped(|ui| {
                            for m in [
                                crate::speakers::SubCardioidMode::Cardioid,
                                crate::speakers::SubCardioidMode::Standard,
                            ] {
                                if ui.selectable_label(sub_mode == m, m.label(is_zh)).clicked() {
                                    sub_mode = m;
                                }
                            }
                        });
                        let c0 = ui
                            .add(
                                egui::Slider::new(
                                    &mut trim_h,
                                    crate::audio::LINE_ARRAY_MIN_TRIM_HEIGHT_M
                                        ..=crate::audio::LINE_ARRAY_MAX_TRIM_HEIGHT_M,
                                )
                                .text(if is_zh {
                                    "吊装高度 Trim (m)"
                                } else {
                                    "Trim Height (m)"
                                }),
                            )
                            .changed();
                        let c1 = ui
                            .add(egui::Slider::new(&mut xover, 60.0..=120.0).text(if is_zh {
                                "LR4 分频 (Hz)"
                            } else {
                                "LR4 Crossover (Hz)"
                            }))
                            .changed();
                        let c2 = ui
                            .add(egui::Slider::new(&mut sub_trim, -6.0..=9.0).text(if is_zh {
                                "超低增益 Sub (dB)"
                            } else {
                                "Sub Trim (dB)"
                            }))
                            .changed();
                        let c3 = ui
                            .add(egui::Slider::new(&mut hf_air, -4.0..=6.0).text(if is_zh {
                                "高频空气 PEQ (dB)"
                            } else {
                                "HF Air PEQ (dB)"
                            }))
                            .changed();
                        if sub_mode != audio.sub_cardioid_mode || c0 || c1 || c2 || c3 {
                            audio.set_line_array_dsp(sub_mode, xover, sub_trim, hf_air, trim_h);
                        }
                    }
                }

                let mut next_layout = audio.layout_mode;
                ui.horizontal_wrapped(|ui| {
                    for m in [
                        crate::speakers::SpeakerLayoutMode::StereoPair,
                        crate::speakers::SpeakerLayoutMode::MonoCenter,
                        crate::speakers::SpeakerLayoutMode::Surround51,
                        crate::speakers::SpeakerLayoutMode::Atmos714,
                        crate::speakers::SpeakerLayoutMode::Atmos916,
                    ] {
                        if ui
                            .selectable_label(next_layout == m, m.label(is_zh))
                            .clicked()
                        {
                            next_layout = m;
                        }
                    }
                });
                if next_layout != audio.layout_mode {
                    audio.set_layout_mode(next_layout);
                }
                if audio.layout_mode.is_surround() {
                    let info_txt = match (audio.layout_mode, is_zh) {
                        (crate::speakers::SpeakerLayoutMode::Surround51, true) => {
                            "ITU 5.1 (6声道: FL/FR/C/LFE 120Hz LPF/LS/RS，环绕皇帝位 MP1)"
                        }
                        (crate::speakers::SpeakerLayoutMode::Surround51, false) => {
                            "ITU 5.1 (6ch: FL/FR/C/LFE 120Hz LPF/LS/RS around MP1)"
                        }
                        (crate::speakers::SpeakerLayoutMode::Atmos714, true) => {
                            "Atmos 7.1.4 (12声道: 7地面 + LFE 120Hz LPF + 4高度，共享 FOA 加速)"
                        }
                        (crate::speakers::SpeakerLayoutMode::Atmos714, false) => {
                            "Atmos 7.1.4 (12ch: 7 bed + LFE 120Hz LPF + 4 height, shared FOA)"
                        }
                        (crate::speakers::SpeakerLayoutMode::Atmos916, true) => {
                            "Atmos 9.1.6 (16声道: 9地面 + LFE 120Hz LPF + 6高度，共享 FOA 加速)"
                        }
                        _ => "Atmos 9.1.6 (16ch: 9 bed + LFE 120Hz LPF + 6 height, shared FOA)",
                    };
                    ui.label(
                        egui::RichText::new(info_txt)
                            .small()
                            .color(egui::Color32::from_rgb(134, 239, 172)),
                    );
                }

                if audio.layout_mode == crate::speakers::SpeakerLayoutMode::StereoPair {
                    let mut sp = audio.stereo_spacing_m;
                    let mut ti = audio.toe_in_deg;
                    let ch_sp = ui
                        .add(egui::Slider::new(&mut sp, 1.8..=15.0).text(if is_zh {
                            "箱距 Spacing (m)"
                        } else {
                            "Spacing (m)"
                        }))
                        .changed();
                    let ch_ti = ui
                        .add(egui::Slider::new(&mut ti, 0.0..=45.0).text(if is_zh {
                            "内拗角 Toe-in (°)"
                        } else {
                            "Toe-in (°)"
                        }))
                        .changed();
                    if ch_sp || ch_ti {
                        audio.set_stereo_geometry(sp, ti);
                    }
                    if ui
                        .small_button(if is_zh {
                            "自动内拗对准皇帝位 (Auto Toe-in → MP1)"
                        } else {
                            "Auto Toe-in → Sweet Spot (MP1)"
                        })
                        .clicked()
                    {
                        let target = audio.mp1_target_rart();
                        audio.aim_stereo_at_point(target);
                    }
                }
            }

            ui.separator();
            draw_assembly_editor_ui(
                ui,
                &mut editor,
                &mut audio,
                &mut player,
                &room.0,
                &spatial_query,
                &mut painter,
                &mut elements,
                is_zh,
            );

            ui.separator();
            draw_head_tracking_ui(ui, &mut audio, &player, is_zh);

            // ── Phase 3C：房间导入与预检 / 面材质画师 / 声学构件 / 烘焙与 A/B 对比 ──
            ui.separator();
            draw_room_import_ui(
                ui,
                &mut import_state,
                &mut preflight,
                &mut painter,
                is_zh,
            );
            ui.separator();
            draw_face_painter_ui(ui, &mut painter, is_zh);
            ui.separator();
            draw_acoustic_elements_ui(ui, &mut elements, is_zh);
            ui.separator();
            draw_baker_ui(ui, &mut baker, &painter, &elements, is_zh);

            ui.separator();
            ui.label(
                egui::RichText::new(if is_zh {
                    "AR 立体显示与画质 (F10 / F11)"
                } else {
                    "AR Stereo Display & Quality (F10 / F11)"
                })
                .strong(),
            );
            ui.horizontal_wrapped(|ui| {
                for mode in [StereoMode::Mono, StereoMode::SbsFull, StereoMode::SbsHalf] {
                    if ui
                        .selectable_label(stereo.mode == mode, mode.label())
                        .clicked()
                    {
                        stereo.mode = mode;
                    }
                }
            });
            ui.horizontal(|ui| {
                let fs_label = match (stereo.fullscreen, is_zh) {
                    (true, true) => "退出全屏 (F11)",
                    (false, true) => "无边框全屏 (F11)",
                    (true, false) => "Exit Fullscreen (F11)",
                    (false, false) => "Borderless Fullscreen (F11)",
                };
                if ui.button(fs_label).clicked() {
                    stereo.fullscreen = !stereo.fullscreen;
                }
            });
            if stereo.mode.is_sbs() {
                ui.add(egui::Slider::new(&mut stereo.ipd_mm, 55.0..=72.0).text(if is_zh {
                    "瞳距 IPD (mm)"
                } else {
                    "IPD (mm)"
                }));
                ui.add(
                    egui::Slider::new(&mut stereo.focus_dist_m, 1.0..=12.0).text(if is_zh {
                        "汇聚距离 (m)"
                    } else {
                        "Convergence (m)"
                    }),
                );
            }
            ui.add(
                egui::Slider::new(&mut stereo.fov_deg, 45.0..=95.0).text(if is_zh {
                    "垂直 FOV (°)"
                } else {
                    "Vertical FOV (°)"
                }),
            );
            ui.horizontal_wrapped(|ui| {
                ui.label(if is_zh { "画质:" } else { "Quality:" });
                for q in [QualityPreset::Low, QualityPreset::Balanced, QualityPreset::High] {
                    if ui.selectable_label(stereo.quality == q, q.label(is_zh)).clicked() {
                        stereo.quality = q;
                    }
                }
            });

            ui.separator();
            ui.checkbox(
                &mut hud.show_wireframe,
                if is_zh {
                    "显示声源与座位辅助线"
                } else {
                    "Show Source & Seat Gizmos"
                },
            );
            ui.small(if is_zh {
                "WASD: 漫游 · Shift: 微调 · 拖拽/方向键: 环视 · F: 落座 · F10: SBS 3D · F11: 全屏 · H: HUD"
            } else {
                "WASD: Walk · Shift: Precision · Drag/Arrows: Look · F: Sit · F10: SBS 3D · F11: Fullscreen · H: HUD"
            });
        });
}

fn os_virtual_audio_hint(is_zh: bool) -> &'static str {
    #[cfg(target_os = "windows")]
    {
        if is_zh {
            "提示: Windows 可安装 VB-Cable / Hi-Fi Cable 将任意播放器音频路由至此处。"
        } else {
            "Tip (Windows): Route apps via VB-Cable / Hi-Fi Cable virtual device."
        }
    }
    #[cfg(target_os = "macos")]
    {
        if is_zh {
            "提示: macOS 可安装 BlackHole 2ch / 16ch 虚拟声卡路由多声道音频。"
        } else {
            "Tip (macOS): Route multi-channel audio via BlackHole 2ch / 16ch."
        }
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        if is_zh {
            "提示: Linux 可通过 PipeWire 虚拟 Sink 将系统音频路由至此处。"
        } else {
            "Tip (Linux): Route app audio via PipeWire virtual sink."
        }
    }
}

fn draw_vu_meter_bar(ui: &mut egui::Ui, peak_dbfs: f32, muted: bool, is_zh: bool) {
    let desired = egui::vec2(86.0, 12.0);
    let (rect, resp) = ui.allocate_exact_size(desired, egui::Sense::hover());
    let painter = ui.painter();
    painter.rect_filled(rect, 3.0, egui::Color32::from_rgb(22, 26, 34));
    painter.rect_stroke(
        rect,
        3.0,
        egui::Stroke::new(1.0, egui::Color32::from_rgb(52, 60, 74)),
        egui::StrokeKind::Inside,
    );
    if !muted && peak_dbfs > -60.0 {
        let frac = ((peak_dbfs + 60.0) / 60.0).clamp(0.0, 1.0);
        let fill_w = (rect.width() - 2.0) * frac;
        let fill_rect = egui::Rect::from_min_size(
            egui::pos2(rect.left() + 1.0, rect.top() + 1.0),
            egui::vec2(fill_w.max(0.0), (rect.height() - 2.0).max(1.0)),
        );
        let color = if peak_dbfs > -3.0 {
            egui::Color32::from_rgb(248, 113, 113)
        } else if peak_dbfs > -12.0 {
            egui::Color32::from_rgb(251, 191, 36)
        } else {
            egui::Color32::from_rgb(74, 222, 128)
        };
        painter.rect_filled(fill_rect, 2.0, color);
    }
    let tip = if muted {
        if is_zh { "已静音" } else { "Muted" }.to_string()
    } else if peak_dbfs <= -119.0 {
        "-∞ dBFS".to_string()
    } else {
        format!("{peak_dbfs:.1} dBFS")
    };
    resp.on_hover_text(tip);
}

fn draw_live_virtual_audio_ui(ui: &mut egui::Ui, audio: &mut AudioBridge, is_zh: bool) {
    ui.add_space(2.0);
    // 1. 输入设备下拉框 + 刷新按钮
    let current_dev_label = match &audio.selected_input_device {
        Some(name) => name.clone(),
        None => {
            if is_zh {
                "(系统默认输入设备)".into()
            } else {
                "(System Default Input)".into()
            }
        }
    };
    ui.horizontal(|ui| {
        egui::ComboBox::from_id_salt("live_input_device_combo")
            .selected_text(current_dev_label)
            .width(210.0)
            .show_ui(ui, |ui| {
                let def_lbl = if is_zh {
                    "(系统默认输入设备)"
                } else {
                    "(System Default Input)"
                };
                if ui
                    .selectable_label(audio.selected_input_device.is_none(), def_lbl)
                    .clicked()
                {
                    audio.selected_input_device = None;
                }
                for dev in &audio.available_input_devices {
                    let selected = audio.selected_input_device.as_deref() == Some(dev.name.as_str());
                    let tag = if dev.is_default { " ★" } else { "" };
                    let text = format!("{} ({}ch){}", dev.name, dev.max_channels, tag);
                    if ui.selectable_label(selected, text).clicked() {
                        audio.selected_input_device = Some(dev.name.clone());
                    }
                }
            });
        if ui
            .small_button(if is_zh { "刷新" } else { "Refresh" })
            .clicked()
        {
            audio.refresh_input_devices();
        }
    });

    // 2. 通道数选择 + 启动/停止按钮
    ui.horizontal_wrapped(|ui| {
        ui.label(egui::RichText::new(if is_zh { "通道:" } else { "Ch:" }).small());
        for opt in [None, Some(2usize), Some(6), Some(8), Some(12), Some(16)] {
            let lbl = match opt {
                None => if is_zh { "自动" } else { "Auto" }.to_string(),
                Some(n) => format!("{n}"),
            };
            if ui
                .selectable_label(audio.requested_input_channels == opt, lbl)
                .clicked()
            {
                audio.requested_input_channels = opt;
            }
        }
    });

    ui.horizontal(|ui| {
        if audio.live_input_active {
            if ui
                .button(if is_zh {
                    "■ 停止实时输入"
                } else {
                    "■ Stop Live Input"
                })
                .clicked()
            {
                audio.stop_live_input();
            }
        } else if ui
            .button(if is_zh {
                "▶ 启动实时输入"
            } else {
                "▶ Start Live Input"
            })
            .clicked()
        {
            audio.start_live_input();
        }
        if let Some(ref lbl) = audio.live_input_device_label {
            if audio.live_input_active {
                ui.label(
                    egui::RichText::new(lbl)
                        .small()
                        .color(egui::Color32::from_rgb(134, 239, 172)),
                );
            }
        }
    });

    ui.label(
        egui::RichText::new(os_virtual_audio_hint(is_zh))
            .small()
            .color(egui::Color32::from_rgb(156, 163, 175)),
    );

    if let Some(ref err) = audio.live_input_error {
        ui.colored_label(egui::Color32::from_rgb(248, 113, 113), err);
    }

    // 3. 实时 ASRC 健康遥测
    let live_stats = audio.live_input_stats();
    let mut active_in_ch = 0usize;
    if let Some(ref st) = live_stats {
        if st.is_active() {
            let in_fs = st.input_fs_hz.load(Ordering::Relaxed);
            let in_ch = st.input_channels.load(Ordering::Relaxed) as usize;
            active_in_ch = in_ch;
            let fill_pct = st.fill_permille.load(Ordering::Relaxed) as f32 * 0.1;
            let ppm = st.asrc_drift_ppm.load(Ordering::Relaxed);
            let u = st.underruns.load(Ordering::Relaxed);
            let o = st.overruns.load(Ordering::Relaxed);
            let col = if u > 0 || o > 0 {
                egui::Color32::from_rgb(248, 113, 113)
            } else if !(10.0..=85.0).contains(&fill_pct) {
                egui::Color32::from_rgb(251, 191, 36)
            } else {
                egui::Color32::from_rgb(134, 239, 172)
            };
            let asrc_line = if is_zh {
                format!(
                    "输入: {} Hz · {} 声道 | 水位: {:.1}% | ASRC: {:+} ppm | 欠/溢: {}/{}",
                    in_fs, in_ch, fill_pct, ppm, u, o
                )
            } else {
                format!(
                    "Input: {} Hz · {} ch | Fill: {:.1}% | ASRC: {:+} ppm | U/O: {}/{}",
                    in_fs, in_ch, fill_pct, ppm, u, o
                )
            };
            ui.colored_label(col, asrc_line);
        }
    }

    // 4. 可折叠通道路由矩阵 + 逐通道实时 VU 电平条
    egui::CollapsingHeader::new(if is_zh {
        "输入通道路由矩阵 (Channel Routing)"
    } else {
        "Channel Routing Matrix"
    })
    .id_salt("channel_routing_matrix_hdr")
    .default_open(true)
    .show(ui, |ui| {
        ui.horizontal(|ui| {
            if ui
                .small_button(if is_zh { "恢复 1:1 映射" } else { "Reset 1:1" })
                .clicked()
            {
                audio.reset_channel_routes_identity();
            }
        });
        let n_in_opts = active_in_ch
            .max(audio.requested_input_channels.unwrap_or(0))
            .max(audio.placements.len())
            .clamp(2, MAX_LIVE_SOURCES);
        let spk_ids: Vec<String> = audio.placements.iter().map(|p| p.id.clone()).collect();
        let mut route_changes: Vec<(usize, Option<u8>)> = Vec::new();

        egui::Grid::new("channel_routing_grid")
            .striped(true)
            .spacing([8.0, 4.0])
            .show(ui, |ui| {
                ui.strong(if is_zh { "扬声器" } else { "Speaker" });
                ui.strong(if is_zh { "输入通道" } else { "Input Ch" });
                ui.strong(if is_zh { "电平 (VU)" } else { "Level (VU)" });
                ui.end_row();

                for (src_idx, spk_id) in spk_ids.iter().enumerate() {
                    let cur = audio.channel_route(src_idx);
                    ui.label(spk_id);

                    let cur_txt = match cur {
                        Some(ch) => format!("Ch {}", ch + 1),
                        None => if is_zh { "静音" } else { "Mute" }.to_string(),
                    };
                    egui::ComboBox::from_id_salt(("route_ch_sel", src_idx))
                        .selected_text(cur_txt)
                        .width(74.0)
                        .show_ui(ui, |ui| {
                            let mute_lbl = if is_zh { "静音" } else { "Mute" };
                            if ui.selectable_label(cur.is_none(), mute_lbl).clicked() {
                                route_changes.push((src_idx, None));
                            }
                            for c in 0..n_in_opts {
                                let ch_u8 = c as u8;
                                if ui
                                    .selectable_label(cur == Some(ch_u8), format!("Ch {}", c + 1))
                                    .clicked()
                                {
                                    route_changes.push((src_idx, Some(ch_u8)));
                                }
                            }
                        });

                    let peak_db = cur
                        .and_then(|ch| {
                            live_stats
                                .as_ref()
                                .filter(|st| st.is_active())
                                .map(|st| st.channel_peak_dbfs(ch as usize))
                        })
                        .unwrap_or(-120.0);
                    draw_vu_meter_bar(ui, peak_db, cur.is_none(), is_zh);
                    ui.end_row();
                }
            });

        for (si, r) in route_changes {
            audio.set_channel_route(si, r);
        }
    });
}

fn draw_head_tracking_ui(
    ui: &mut egui::Ui,
    audio: &mut AudioBridge,
    player: &PlayerState,
    is_zh: bool,
) {
    let hdr_title = if is_zh {
        "头部追踪 (Head Tracking)"
    } else {
        "Head Tracking"
    };
    egui::CollapsingHeader::new(egui::RichText::new(hdr_title).strong())
        .id_salt("head_tracking_section")
        .default_open(false)
        .show(ui, |ui| {
            let base_yaw = player.yaw_rad.to_degrees() as f64;
            let mut picked_mode: Option<HeadTrackerMode> = None;
            ui.horizontal_wrapped(|ui| {
                for m in [
                    HeadTrackerMode::ExternalMouse,
                    HeadTrackerMode::Rp2040Serial,
                    HeadTrackerMode::OpenTrackUdp,
                    HeadTrackerMode::JsonlBridge,
                ] {
                    let active = audio.tracker_ui_mode == m;
                    if ui.selectable_label(active, m.label(is_zh)).clicked() {
                        picked_mode = Some(m);
                    }
                }
            });
            if let Some(m) = picked_mode {
                audio.tracker_ui_mode = m;
                if m == HeadTrackerMode::ExternalMouse
                    && audio.tracker_mode != HeadTrackerMode::ExternalMouse
                {
                    audio.connect_tracker(HeadTrackerMode::ExternalMouse, base_yaw);
                } else if m == HeadTrackerMode::Rp2040Serial
                    && audio.available_serial_ports.is_empty()
                {
                    audio.refresh_serial_ports();
                }
            }

            match audio.tracker_ui_mode {
                HeadTrackerMode::ExternalMouse => {
                    ui.label(
                        egui::RichText::new(if is_zh {
                            "当前使用鼠标拖拽与方向键控制视角及双耳 HRTF。"
                        } else {
                            "Using mouse drag & arrow keys for camera and binaural HRTF."
                        })
                        .small()
                        .color(egui::Color32::from_rgb(156, 163, 175)),
                    );
                }
                HeadTrackerMode::Rp2040Serial => {
                    let auto_lbl = if is_zh { "自动 (auto)" } else { "auto" };
                    let sel_txt = if audio.selected_serial_port.is_empty()
                        || audio.selected_serial_port == "auto"
                    {
                        auto_lbl.to_string()
                    } else {
                        audio.selected_serial_port.clone()
                    };
                    ui.horizontal(|ui| {
                        egui::ComboBox::from_id_salt("rp2040_port_combo")
                            .selected_text(sel_txt)
                            .width(155.0)
                            .show_ui(ui, |ui| {
                                if ui
                                    .selectable_label(audio.selected_serial_port == "auto", auto_lbl)
                                    .clicked()
                                {
                                    audio.selected_serial_port = "auto".into();
                                }
                                for port in &audio.available_serial_ports {
                                    if ui
                                        .selectable_label(
                                            audio.selected_serial_port == *port,
                                            port,
                                        )
                                        .clicked()
                                    {
                                        audio.selected_serial_port = port.clone();
                                    }
                                }
                            });
                        if ui
                            .small_button(if is_zh { "刷新" } else { "Refresh" })
                            .clicked()
                        {
                            audio.refresh_serial_ports();
                        }
                        if ui
                            .button(if is_zh { "连接" } else { "Connect" })
                            .clicked()
                        {
                            audio.connect_tracker(HeadTrackerMode::Rp2040Serial, base_yaw);
                        }
                    });
                }
                HeadTrackerMode::OpenTrackUdp => {
                    ui.horizontal(|ui| {
                        ui.label(if is_zh { "监听地址:" } else { "Bind:" });
                        ui.add(
                            egui::TextEdit::singleline(&mut audio.opentrack_bind_addr)
                                .desired_width(145.0),
                        );
                        if ui
                            .button(if is_zh { "连接" } else { "Connect" })
                            .clicked()
                        {
                            audio.connect_tracker(HeadTrackerMode::OpenTrackUdp, base_yaw);
                        }
                    });
                    ui.label(
                        egui::RichText::new("AITrack / SmoothTrack / TrackIR / UDP 4242")
                            .small()
                            .color(egui::Color32::from_rgb(156, 163, 175)),
                    );
                }
                HeadTrackerMode::JsonlBridge => {
                    ui.horizontal(|ui| {
                        if ui
                            .button(if is_zh { "连接 JSONL 管道" } else { "Connect JSONL" })
                            .clicked()
                        {
                            audio.connect_tracker(HeadTrackerMode::JsonlBridge, base_yaw);
                        }
                    });
                    ui.label(
                        egui::RichText::new(if is_zh {
                            "标准输入 JSONL 桥接（适配 mousepods / AirPods Pro CoreMotion）。"
                        } else {
                            "stdin JSONL pose bridge (mousepods / AirPods Pro CoreMotion)."
                        })
                        .small()
                        .color(egui::Color32::from_rgb(156, 163, 175)),
                    );
                }
            }

            if audio.tracker_ui_mode != audio.tracker_mode
                && audio.tracker_ui_mode != HeadTrackerMode::ExternalMouse
            {
                ui.label(
                    egui::RichText::new(if is_zh {
                        "（尚未连接 — 请点击上方“连接”按钮）"
                    } else {
                        "(Not connected yet — click Connect)"
                    })
                    .small()
                    .color(egui::Color32::from_rgb(251, 191, 36)),
                );
            }

            if let Some(ref st) = audio.tracker_status {
                if audio.tracker_mode != HeadTrackerMode::ExternalMouse {
                    ui.label(
                        egui::RichText::new(format!(
                            "{}: {}",
                            if is_zh { "当前驱动" } else { "Active" },
                            st
                        ))
                        .small()
                        .color(egui::Color32::from_rgb(134, 239, 172)),
                    );
                }
            }
            if let Some(ref err) = audio.tracker_error {
                ui.colored_label(egui::Color32::from_rgb(248, 113, 113), err);
            }

            if audio.is_hardware_tracker_active() {
                let hw_live = audio.is_hardware_tracker_live();
                if hw_live {
                    ui.label(
                        egui::RichText::new(if is_zh {
                            "头追已激活：拖拽/方向键旋转基础朝向，按 R 键归零"
                        } else {
                            "Tracker active: drag/arrows rotate base heading, R recenters"
                        })
                        .small()
                        .color(egui::Color32::from_rgb(134, 239, 172)),
                    );
                } else {
                    ui.colored_label(
                        egui::Color32::from_rgb(251, 191, 36),
                        if is_zh {
                            "头追等待/断流中（已自动回退鼠标控制）"
                        } else {
                            "Tracker waiting/stale (mouse fallback)"
                        },
                    );
                }

                if let Some(snap) = audio.tracker_snapshot() {
                    ui.add_space(2.0);
                    let stats_line = if is_zh {
                        format!(
                            "模式: {} | {:.0} Hz | 样本: {} (位姿: {})",
                            snap.mode,
                            snap.telemetry.sample_rate_hz,
                            snap.telemetry.samples,
                            snap.poses_emitted
                        )
                    } else {
                        format!(
                            "Mode: {} | {:.0} Hz | Samples: {} (Poses: {})",
                            snap.mode,
                            snap.telemetry.sample_rate_hz,
                            snap.telemetry.samples,
                            snap.poses_emitted
                        )
                    };
                    ui.label(stats_line);
                    if let Some(ref reason) = snap.degrade_reason {
                        ui.label(
                            egui::RichText::new(format!(
                                "{}: {}",
                                if is_zh { "状态提示" } else { "Status" },
                                reason
                            ))
                            .small()
                            .color(egui::Color32::from_rgb(251, 191, 36)),
                        );
                    }

                    // 静止零偏标定状态
                    match &snap.calibration_status {
                        CalibrationStatus::Idle => {}
                        CalibrationStatus::Collecting { progress, samples } => {
                            let txt = if is_zh {
                                format!(
                                    "静止零偏标定中，请保持不动: {:.0}% ({} 帧)",
                                    progress * 100.0,
                                    samples
                                )
                            } else {
                                format!(
                                    "Stationary bias calib (hold still): {:.0}% ({} frames)",
                                    progress * 100.0,
                                    samples
                                )
                            };
                            ui.colored_label(egui::Color32::from_rgb(251, 191, 36), txt);
                        }
                        CalibrationStatus::Completed {
                            gyro_rms_dps,
                            accel_norm_g,
                            ..
                        } => {
                            ui.colored_label(
                                egui::Color32::from_rgb(134, 239, 172),
                                format!(
                                    "{} (RMS {:.2} dps, |a|={:.2}g)",
                                    if is_zh { "零偏标定完成" } else { "Bias calib OK" },
                                    gyro_rms_dps,
                                    accel_norm_g
                                ),
                            );
                        }
                        CalibrationStatus::Rejected { reason } => {
                            ui.colored_label(egui::Color32::from_rgb(248, 113, 113), reason);
                        }
                    }

                    // 点头安装轴系标定状态
                    let pitch_collecting = matches!(
                        snap.pitch_axis_status,
                        PitchAxisCalibrationStatus::Collecting { .. }
                    );
                    match &snap.pitch_axis_status {
                        PitchAxisCalibrationStatus::Idle => {}
                        PitchAxisCalibrationStatus::Collecting {
                            progress_deg,
                            samples,
                        } => {
                            let txt = if is_zh {
                                format!(
                                    "点头轴系标定中（请先向前低头 30° 再抬头）: {:.1}° ({} 帧)",
                                    progress_deg, samples
                                )
                            } else {
                                format!(
                                    "Pitch-axis calib (nod down ~30° then up): {:.1}° ({} frames)",
                                    progress_deg, samples
                                )
                            };
                            ui.colored_label(egui::Color32::from_rgb(251, 191, 36), txt);
                        }
                        PitchAxisCalibrationStatus::Completed(res) => {
                            let txt = if is_zh {
                                format!(
                                    "安装轴系标定完成 ({:.1}°, 平面度 {:.0}%)",
                                    res.excursion_deg,
                                    res.planarity * 100.0
                                )
                            } else {
                                format!(
                                    "Mount pitch-axis calib OK ({:.1}°, planarity {:.0}%)",
                                    res.excursion_deg,
                                    res.planarity * 100.0
                                )
                            };
                            ui.colored_label(egui::Color32::from_rgb(134, 239, 172), txt);
                        }
                        PitchAxisCalibrationStatus::Rejected { reason } => {
                            ui.colored_label(egui::Color32::from_rgb(248, 113, 113), reason);
                        }
                    }

                    ui.horizontal_wrapped(|ui| {
                        if ui
                            .small_button(if is_zh { "归零 (R)" } else { "Recenter (R)" })
                            .clicked()
                        {
                            audio.recenter_tracker();
                        }
                        if ui
                            .small_button(if is_zh {
                                "静止零偏标定 (2s)"
                            } else {
                                "Stationary Bias Calib (2s)"
                            })
                            .clicked()
                        {
                            audio.start_tracker_bias_calibration(2.0, true);
                        }
                        if pitch_collecting {
                            if ui
                                .small_button(if is_zh {
                                    "完成点头标定"
                                } else {
                                    "Finish Pitch-Axis"
                                })
                                .clicked()
                            {
                                audio.finish_tracker_pitch_axis_calibration();
                            }
                            if ui
                                .small_button(if is_zh { "取消" } else { "Cancel" })
                                .clicked()
                            {
                                audio.cancel_tracker_pitch_axis_calibration();
                            }
                        } else if ui
                            .small_button(if is_zh {
                                "点头安装轴标定"
                            } else {
                                "Pitch-Axis Mount Calib"
                            })
                            .clicked()
                        {
                            audio.start_tracker_pitch_axis_calibration();
                        }
                    });
                }
            }
        });
}

fn draw_assembly_editor_ui(
    ui: &mut egui::Ui,
    editor: &mut AssemblyEditorState,
    audio: &mut AudioBridge,
    player: &mut PlayerState,
    room: &crate::room_pack::LoadedRoom,
    spatial_query: &SpatialQuery,
    painter: &mut FacePainterState,
    elements: &mut AcousticElementState,
    is_zh: bool,
) {
    let hdr_title = if is_zh {
        "扬声器装配与支架编辑 (Assembly Mode)"
    } else {
        "Assembly & Rig Editor (Phase 2)"
    };
    egui::CollapsingHeader::new(egui::RichText::new(hdr_title).strong())
        .id_salt("assembly_rig_editor_section")
        .default_open(editor.enabled)
        .show(ui, |ui| {
            // 1. 装配模式总开关
            let was_enabled = editor.enabled;
            let toggle_txt = if is_zh {
                "启用装配编辑模式 (LMB 拾取/拖拽 · RMB 环视)"
            } else {
                "Assembly Mode (LMB: Pick/Gizmo · RMB: Look)"
            };
            ui.checkbox(&mut editor.enabled, toggle_txt);
            if editor.enabled && !was_enabled && editor.selected_rig_idx.is_none() && !audio.rigs.is_empty() {
                editor.selected_rig_idx = Some(0);
            }
            if !editor.enabled {
                editor.surface_snap_armed = false;
            }

            if editor.enabled {
                // 2. Gizmo 模式 + 吸附 + 镜像开关
                ui.horizontal_wrapped(|ui| {
                    for mode in [EditorGizmoMode::Translate, EditorGizmoMode::Rotate] {
                        if ui
                            .selectable_label(editor.gizmo_mode == mode, mode.label(is_zh))
                            .clicked()
                        {
                            editor.gizmo_mode = mode;
                        }
                    }
                });
                ui.horizontal_wrapped(|ui| {
                    ui.checkbox(
                        &mut editor.snapping,
                        if is_zh { "步进吸附 (5cm / 5°)" } else { "Snap (5cm / 5°)" },
                    );
                    ui.checkbox(
                        &mut editor.mirror_edit,
                        if is_zh { "左右镜像联动 (Mirror L/R)" } else { "Mirror L/R" },
                    );
                });

                // 3. 快捷操作栏
                let can_add_rig = audio.rigs.len() < MAX_LIVE_SOURCES;
                let cap_tip = if is_zh {
                    format!("已达实时声源上限（{MAX_LIVE_SOURCES} 只）")
                } else {
                    format!("Max live sources reached ({MAX_LIVE_SOURCES})")
                };
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .small_button(if is_zh { "全部瞄准 MP1" } else { "Aim All → MP1" })
                        .clicked()
                    {
                        audio.aim_all_rigs_at_mp1();
                    }
                    let add_mon_clicked = ui
                        .add_enabled_ui(can_add_rig, |ui| {
                            ui.small_button(if is_zh { "+ 添加监听" } else { "+ Add Monitor" })
                        })
                        .inner
                        .on_disabled_hover_text(&cap_tip)
                        .clicked();
                    if add_mon_clicked {
                        let mp1 = audio.mp1_target_rart();
                        let fwd = audio.stage_fwd_rart();
                        let anchor = [
                            mp1[0] - fwd[0] * 2.5,
                            mp1[1] - fwd[1] * 2.5,
                            audio.mp1_floor_z_rart(),
                        ];
                        let mount = MountAssembly::FloorStand {
                            anchor_rart: anchor,
                            stand_height_m: 0.85,
                            yaw_deg: 0.0,
                            tilt_deg: 0.0,
                            base_radius_m: 0.24,
                        };
                        if let Some(new_idx) =
                            audio.add_rig_uncommitted(mount, SpeakerRole::FullRange)
                        {
                            constrain_rig_to_room(&mut audio.rigs[new_idx], None, spatial_query);
                            audio.sync_rigs_to_audio(0.080);
                            editor.selected_rig_idx = Some(new_idx);
                        }
                    }
                    let add_sub_clicked = ui
                        .add_enabled_ui(can_add_rig, |ui| {
                            ui.small_button(if is_zh { "+ 添加超低" } else { "+ Add Sub" })
                        })
                        .inner
                        .on_disabled_hover_text(&cap_tip)
                        .clicked();
                    if add_sub_clicked {
                        let mp1 = audio.mp1_target_rart();
                        let fwd = audio.stage_fwd_rart();
                        let ac_pos = [
                            mp1[0] - fwd[0] * 3.0,
                            mp1[1] - fwd[1] * 3.0 + 1.0,
                            audio.mp1_floor_z_rart() + 0.28,
                        ];
                        let mount = MountAssembly::FreeMount {
                            acoustic_pos_rart: ac_pos,
                            yaw_deg: 0.0,
                            pitch_deg: 0.0,
                            roll_deg: 0.0,
                        };
                        if let Some(new_idx) =
                            audio.add_rig_uncommitted(mount, SpeakerRole::CompactSubwoofer)
                        {
                            constrain_rig_to_room(&mut audio.rigs[new_idx], None, spatial_query);
                            audio.sync_rigs_to_audio(0.080);
                            editor.selected_rig_idx = Some(new_idx);
                        }
                    }
                    if ui
                        .small_button(if is_zh { "恢复模板" } else { "Reset Template" })
                        .clicked()
                    {
                        audio.reset_rigs_to_template();
                        if !audio.rigs.is_empty() {
                            editor.selected_rig_idx = Some(0);
                        }
                    }
                });

                if let Some(sel) = editor.selected_rig_idx {
                    if sel < audio.rigs.len() {
                        ui.horizontal_wrapped(|ui| {
                            let snap_lbl = if editor.surface_snap_armed {
                                if is_zh {
                                    "● 吸附武装中（点击墙/地/顶）"
                                } else {
                                    "● Armed: Click Wall/Floor/Ceiling"
                                }
                            } else if is_zh {
                                "吸附到房间表面"
                            } else {
                                "Snap Selected to Surface"
                            };
                            let btn = if editor.surface_snap_armed {
                                egui::Button::new(
                                    egui::RichText::new(snap_lbl)
                                        .color(egui::Color32::from_rgb(251, 191, 36)),
                                )
                            } else {
                                egui::Button::new(snap_lbl)
                            };
                            if ui.add(btn).clicked() {
                                editor.surface_snap_armed = !editor.surface_snap_armed;
                            }
                            if audio.rigs.len() > 1
                                && ui
                                    .small_button(if is_zh { "删除选中" } else { "Delete Selected" })
                                    .clicked()
                            {
                                if audio.remove_rig(sel) {
                                    editor.selected_rig_idx = if audio.rigs.is_empty() {
                                        None
                                    } else {
                                        Some(sel.min(audio.rigs.len() - 1))
                                    };
                                }
                            }
                        });
                    }
                }

                // 4. 扬声器列表选择器
                if !audio.rigs.is_empty() {
                    ui.add_space(2.0);
                    ui.label(
                        egui::RichText::new(if is_zh {
                            format!("扬声器节点 ({}):", audio.rigs.len())
                        } else {
                            format!("Speaker Rigs ({}):", audio.rigs.len())
                        })
                        .small()
                        .strong(),
                    );
                    ui.horizontal_wrapped(|ui| {
                        for (idx, rig) in audio.rigs.iter().enumerate() {
                            let tag = match rig.mount {
                                MountAssembly::FloorStand { .. } => "F",
                                MountAssembly::WallBracket { .. } => "W",
                                MountAssembly::CeilingRig { .. } => "C",
                                MountAssembly::FreeMount { .. } => "6D",
                            };
                            let ch_str = match rig.channel_route {
                                Some(c) => format!("Ch{}", c + 1),
                                None => "M".into(),
                            };
                            let chip = format!("{} [{}·{}]", rig.id, tag, ch_str);
                            if ui
                                .selectable_label(editor.selected_rig_idx == Some(idx), chip)
                                .clicked()
                            {
                                editor.selected_rig_idx = Some(idx);
                            }
                        }
                    });
                }

                // 5. 选中扬声器参数检查器
                if let Some(sel) = editor.selected_rig_idx {
                    if sel < audio.rigs.len() {
                        ui.add_space(4.0);
                        ui.separator();
                        let rig_id = audio.rigs[sel].id.clone();
                        let cur_tag = audio.rigs[sel].mount.kind_tag();
                        let cur_mount_lbl = audio.rigs[sel].mount.kind_label(is_zh);
                        ui.label(
                            egui::RichText::new(format!(
                                "{}: {rig_id} ({cur_mount_lbl})",
                                if is_zh { "当前选中" } else { "Inspector" }
                            ))
                            .strong()
                            .color(egui::Color32::from_rgb(251, 191, 36)),
                        );

                        // 支架类型切换（切换时自动基于 SpatialQuery 吸附到地板/最近墙面/天花）
                        let mut desired_mount_kind: Option<&'static str> = None;
                        ui.horizontal_wrapped(|ui| {
                            for (tag, en, zh) in [
                                ("FloorStand", "Floor Stand", "落地架"),
                                ("WallBracket", "Wall Bracket", "壁挂架"),
                                ("CeilingRig", "Ceiling Rig", "天花吊"),
                                ("FreeMount", "Free Mount", "自由"),
                            ] {
                                let lbl = if is_zh { zh } else { en };
                                if ui.selectable_label(cur_tag == tag, lbl).clicked() && cur_tag != tag {
                                    desired_mount_kind = Some(tag);
                                }
                            }
                        });

                        let mut modified = false;
                        if let Some(new_kind) = desired_mount_kind {
                            let prev_ev = evaluate_rig_kinematics(&audio.rigs[sel]);
                            let ac_bevy = prev_ev.cabinet_transform_bevy.translation;
                            let (yaw, tilt) = yaw_tilt_deg_from_aim_rart(prev_ev.aim_rart);
                            let extents =
                                cabinet_extents_m(audio.rigs[sel].visual_kind, audio.rigs[sel].role);
                            let filter = SpatialQueryFilter::from_mask(GameLayer::RoomShell);

                            audio.rigs[sel].mount = match new_kind {
                                "FloorStand" => {
                                    let anchor_bevy = spatial_query
                                        .cast_ray(ac_bevy + Vec3::Y * 0.5, Dir3::NEG_Y, 15.0, false, &filter)
                                        .map(|h| ac_bevy + Vec3::Y * (0.5 - h.distance))
                                        .unwrap_or(prev_ev.anchor_bevy);
                                    MountAssembly::FloorStand {
                                        anchor_rart: bevy_to_rart_vec3(anchor_bevy),
                                        stand_height_m: 0.85,
                                        yaw_deg: yaw as f32,
                                        tilt_deg: (tilt as f32)
                                            .clamp(FLOOR_STAND_TILT_MIN_DEG, FLOOR_STAND_TILT_MAX_DEG),
                                        base_radius_m: 0.24,
                                    }
                                }
                                "WallBracket" => {
                                    // 探测 8 个水平方向找到最近墙面自动贴合
                                    let mut best_wall: Option<(f32, Vec3, Vec3)> = None;
                                    for k in 0..8 {
                                        let a = (k as f32) * std::f32::consts::FRAC_PI_4;
                                        let dv = Vec3::new(a.cos(), 0.0, a.sin());
                                        if let Ok(d) = Dir3::new(dv) {
                                            if let Some(h) =
                                                spatial_query.cast_ray(ac_bevy, d, 25.0, false, &filter)
                                            {
                                                if h.normal.y.abs() < 0.72
                                                    && best_wall.map_or(true, |(bd, _, _)| h.distance < bd)
                                                {
                                                    let mut hn = h.normal.normalize_or(-dv);
                                                    if hn.dot(dv) > 0.0 {
                                                        hn = -hn;
                                                    }
                                                    best_wall =
                                                        Some((h.distance, ac_bevy + dv * h.distance, hn));
                                                }
                                            }
                                        }
                                    }
                                    let (wpos, wn) = best_wall
                                        .map(|(_, p, n)| (p, n))
                                        .unwrap_or((ac_bevy, Vec3::NEG_Z));
                                    let min_arm = min_wall_arm_length(extents, 0.0, -10.0);
                                    MountAssembly::WallBracket {
                                        anchor_rart: bevy_to_rart_vec3(wpos),
                                        wall_normal_rart: bevy_to_rart_vec3(wn),
                                        arm_length_m: (min_arm + 0.04).min(WALL_ARM_MAX_M),
                                        pan_deg: 0.0,
                                        tilt_deg: -10.0,
                                    }
                                }
                                "CeilingRig" => {
                                    let c_bevy = spatial_query
                                        .cast_ray(ac_bevy, Dir3::Y, 20.0, false, &filter)
                                        .map(|h| ac_bevy + Vec3::Y * h.distance)
                                        .unwrap_or(ac_bevy + Vec3::Y * 2.0);
                                    let drop = (c_bevy.y - ac_bevy.y - extents[1] * 0.5)
                                        .clamp(CEILING_DROP_MIN_M, CEILING_DROP_MAX_M);
                                    MountAssembly::CeilingRig {
                                        ceiling_anchor_rart: bevy_to_rart_vec3(c_bevy),
                                        drop_length_m: drop,
                                        yaw_deg: yaw as f32,
                                        tilt_deg: (tilt as f32)
                                            .clamp(CEILING_TILT_MIN_DEG, CEILING_TILT_MAX_DEG),
                                        dual_wire: true,
                                    }
                                }
                                _ => MountAssembly::FreeMount {
                                    acoustic_pos_rart: prev_ev.acoustic_pos_rart,
                                    yaw_deg: yaw as f32,
                                    pitch_deg: (tilt as f32).clamp(-85.0, 85.0),
                                    roll_deg: 0.0,
                                },
                            };
                            modified = true;
                        }

                        // 按当前安装件显示精确参数滑块
                        let extents =
                            cabinet_extents_m(audio.rigs[sel].visual_kind, audio.rigs[sel].role);
                        let prev_ac_bevy = evaluate_rig_kinematics(&audio.rigs[sel])
                            .cabinet_transform_bevy
                            .translation;

                        match &mut audio.rigs[sel].mount {
                            MountAssembly::FloorStand {
                                stand_height_m,
                                yaw_deg,
                                tilt_deg,
                                base_radius_m,
                                ..
                            } => {
                                modified |= ui
                                    .add(
                                        egui::Slider::new(
                                            stand_height_m,
                                            FLOOR_STAND_HEIGHT_MIN_M..=FLOOR_STAND_HEIGHT_MAX_M,
                                        )
                                        .text(if is_zh { "支架高度 (m)" } else { "Stand Height (m)" }),
                                    )
                                    .changed();
                                modified |= ui
                                    .add(
                                        egui::Slider::new(yaw_deg, -180.0..=180.0)
                                            .text(if is_zh { "偏航 Yaw (°)" } else { "Yaw (°)" }),
                                    )
                                    .changed();
                                modified |= ui
                                    .add(
                                        egui::Slider::new(
                                            tilt_deg,
                                            FLOOR_STAND_TILT_MIN_DEG..=FLOOR_STAND_TILT_MAX_DEG,
                                        )
                                        .text(if is_zh { "俯仰 Tilt (°)" } else { "Tilt (°)" }),
                                    )
                                    .changed();
                                modified |= ui
                                    .add(
                                        egui::Slider::new(
                                            base_radius_m,
                                            FLOOR_STAND_BASE_RADIUS_MIN_M
                                                ..=FLOOR_STAND_BASE_RADIUS_MAX_M,
                                        )
                                        .text(if is_zh { "底座半径 (m)" } else { "Base Radius (m)" }),
                                    )
                                    .changed();
                            }
                            MountAssembly::WallBracket {
                                arm_length_m,
                                pan_deg,
                                tilt_deg,
                                ..
                            } => {
                                modified |= ui
                                    .add(
                                        egui::Slider::new(
                                            pan_deg,
                                            WALL_PAN_MIN_DEG..=WALL_PAN_MAX_DEG,
                                        )
                                        .text(if is_zh { "水平偏转 Pan (°)" } else { "Pan (°)" }),
                                    )
                                    .changed();
                                modified |= ui
                                    .add(
                                        egui::Slider::new(
                                            tilt_deg,
                                            WALL_TILT_MIN_DEG..=WALL_TILT_MAX_DEG,
                                        )
                                        .text(if is_zh { "俯仰 Tilt (°)" } else { "Tilt (°)" }),
                                    )
                                    .changed();
                                let min_arm = min_wall_arm_length(extents, *pan_deg, *tilt_deg);
                                if *arm_length_m < min_arm {
                                    *arm_length_m = min_arm;
                                }
                                modified |= ui
                                    .add(
                                        egui::Slider::new(arm_length_m, min_arm..=WALL_ARM_MAX_M)
                                            .text(if is_zh { "悬臂长度 (m)" } else { "Arm Length (m)" }),
                                    )
                                    .changed();
                            }
                            MountAssembly::CeilingRig {
                                drop_length_m,
                                yaw_deg,
                                tilt_deg,
                                dual_wire,
                                ..
                            } => {
                                modified |= ui
                                    .add(
                                        egui::Slider::new(
                                            drop_length_m,
                                            CEILING_DROP_MIN_M..=CEILING_DROP_MAX_M,
                                        )
                                        .text(if is_zh { "吊杆/钢索长 (m)" } else { "Drop Length (m)" }),
                                    )
                                    .changed();
                                modified |= ui
                                    .add(
                                        egui::Slider::new(yaw_deg, -180.0..=180.0)
                                            .text(if is_zh { "偏航 Yaw (°)" } else { "Yaw (°)" }),
                                    )
                                    .changed();
                                modified |= ui
                                    .add(
                                        egui::Slider::new(
                                            tilt_deg,
                                            CEILING_TILT_MIN_DEG..=CEILING_TILT_MAX_DEG,
                                        )
                                        .text(if is_zh { "俯仰 Tilt (°)" } else { "Tilt (°)" }),
                                    )
                                    .changed();
                                modified |= ui
                                    .checkbox(
                                        dual_wire,
                                        if is_zh { "双钢索防旋转吊装" } else { "Dual Steel Wire" },
                                    )
                                    .changed();
                            }
                            MountAssembly::FreeMount {
                                acoustic_pos_rart,
                                yaw_deg,
                                pitch_deg,
                                roll_deg,
                            } => {
                                ui.horizontal(|ui| {
                                    ui.label("RART XYZ:");
                                    for axis in 0..3 {
                                        modified |= ui
                                            .add(
                                                egui::DragValue::new(&mut acoustic_pos_rart[axis])
                                                    .speed(0.02)
                                                    .max_decimals(2),
                                            )
                                            .changed();
                                    }
                                });
                                modified |= ui
                                    .add(
                                        egui::Slider::new(yaw_deg, -180.0..=180.0)
                                            .text(if is_zh { "偏航 Yaw (°)" } else { "Yaw (°)" }),
                                    )
                                    .changed();
                                modified |= ui
                                    .add(
                                        egui::Slider::new(pitch_deg, -85.0..=85.0)
                                            .text(if is_zh { "俯仰 Pitch (°)" } else { "Pitch (°)" }),
                                    )
                                    .changed();
                                modified |= ui
                                    .add(
                                        egui::Slider::new(roll_deg, -180.0..=180.0)
                                            .text(if is_zh { "横滚 Roll (°)" } else { "Roll (°)" }),
                                    )
                                    .changed();
                            }
                        }

                        // 增益与角色调节
                        let mut gain_f32 = audio.rigs[sel].gain_db as f32;
                        if ui
                            .add(
                                egui::Slider::new(&mut gain_f32, -24.0..=12.0)
                                    .text(if is_zh { "声源增益 (dB)" } else { "Rig Gain (dB)" }),
                            )
                            .changed()
                        {
                            audio.rigs[sel].gain_db = gain_f32 as f64;
                            modified = true;
                        }
                        let mut role = audio.rigs[sel].role;
                        ui.horizontal_wrapped(|ui| {
                            ui.label(if is_zh { "角色:" } else { "Role:" });
                            for (r, en, zh) in [
                                (SpeakerRole::FullRange, "FullRange", "全频"),
                                (SpeakerRole::CompactSubwoofer, "Sub (120Hz)", "超低"),
                                (SpeakerRole::HeightMonitor, "Height", "高度"),
                            ] {
                                if ui.selectable_label(role == r, if is_zh { zh } else { en }).clicked() {
                                    role = r;
                                }
                            }
                        });
                        if role != audio.rigs[sel].role {
                            audio.rigs[sel].role = role;
                            modified = true;
                        }

                        if modified {
                            constrain_rig_to_room(
                                &mut audio.rigs[sel],
                                Some(prev_ac_bevy),
                                spatial_query,
                            );
                            if editor.mirror_edit {
                                mirror_selected_partner(audio, sel, spatial_query);
                            }
                            audio.custom_rigs_active = true;
                            audio.sync_rigs_to_audio(0.060);
                        }
                    }
                }
            }

            // 6. rart_project.json 工程文件保存 / 加载
            ui.add_space(4.0);
            ui.separator();
            ui.label(
                egui::RichText::new(if is_zh {
                    "工程文件 (rart_project.json):"
                } else {
                    "Project File (rart_project.json):"
                })
                .small()
                .strong(),
            );
            ui.horizontal(|ui| {
                ui.add(
                    egui::TextEdit::singleline(&mut editor.project_path).desired_width(185.0),
                );
                if ui.button(if is_zh { "保存" } else { "Save" }).clicked() {
                    let path = Path::new(editor.project_path.trim());
                    // Phase 3C：逐面材质覆写 + 参数化声学构件一并写入 v1 工程文件
                    let proj = audio.export_project_with_phase3(
                        room,
                        &player.pack.seats,
                        &painter.overrides(),
                        &elements.elements,
                    );
                    match proj.save_to_file(path) {
                        Ok(()) => {
                            editor.project_status = Some(format!(
                                "{} ({})",
                                if is_zh { "已保存工程" } else { "Saved project" },
                                path.display()
                            ));
                            editor.project_error = None;
                            editor.project_warnings.clear();
                        }
                        Err(e) => {
                            editor.project_error = Some(e);
                            editor.project_status = None;
                            editor.project_warnings.clear();
                        }
                    }
                }
                if ui.button(if is_zh { "加载" } else { "Load" }).clicked() {
                    let path = Path::new(editor.project_path.trim());
                    match RartProject::load_from_file(path).and_then(|proj| {
                        crate::apply_project_materials_and_elements(&proj, painter, elements)?;
                        Ok(proj)
                    }) {
                        Ok(proj) => {
                            audio.apply_project(&proj, &mut player.pack.seats);
                            editor.selected_rig_idx = if audio.rigs.is_empty() {
                                None
                            } else {
                                Some(0)
                            };
                            editor.project_status = Some(format!(
                                "{} ({} rigs)",
                                if is_zh { "已加载工程" } else { "Loaded project" },
                                audio.rigs.len()
                            ));
                            editor.project_error = None;
                            // M2-project：容错加载跳过的畸形条目必须显式告知用户
                            editor.project_warnings = proj.load_warnings.clone();
                        }
                        Err(e) => {
                            editor.project_error = Some(e);
                            editor.project_status = None;
                            editor.project_warnings.clear();
                        }
                    }
                }
            });
            if let Some(ref st) = editor.project_status {
                ui.colored_label(egui::Color32::from_rgb(134, 239, 172), st);
            }
            for warning in &editor.project_warnings {
                ui.colored_label(
                    egui::Color32::from_rgb(251, 191, 36),
                    format!("⚠ {warning}"),
                );
            }
            if let Some(ref err) = editor.project_error {
                ui.colored_label(egui::Color32::from_rgb(248, 113, 113), err);
            }
        });
}

/// Phase 3C ①：房间导入（OBJ/MTL · glTF/GLB）、单位/轴向重标定、贴图校验与预检叠加。
fn draw_room_import_ui(
    ui: &mut egui::Ui,
    import: &mut RoomImportState,
    overlay: &mut PreflightOverlay,
    painter: &mut FacePainterState,
    is_zh: bool,
) {
    let title = if is_zh {
        "① 房间导入与预检 (OBJ / glTF)"
    } else {
        "① Room Import & Preflight (OBJ / glTF)"
    };
    egui::CollapsingHeader::new(egui::RichText::new(title).strong())
        .default_open(false)
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.add(
                    egui::TextEdit::singleline(&mut import.path_input)
                        .desired_width(196.0)
                        .hint_text("rooms/my_room.obj | .glb | .gltf"),
                );
                if ui.button(if is_zh { "导入" } else { "Import" }).clicked() {
                    let result = import.import(overlay);
                    if result.is_ok() {
                        if let Some(model) = import.imported.as_ref() {
                            let stats = model.group_stats();
                            let groups: Vec<FaceGroupStat> = model
                                .groups
                                .iter()
                                .enumerate()
                                .map(|(i, g)| FaceGroupStat {
                                    name: g.name.clone(),
                                    triangles: g.triangles.clone(),
                                    area_m2: stats.get(i).map(|s| s.2).unwrap_or(0.0),
                                })
                                .collect();
                            painter.load_mesh(
                                model.positions.clone(),
                                model.triangles_usize(),
                                &model.tri_material_ids(),
                                Some(model.preflight.clone()),
                            );
                            painter.set_groups(groups);
                        }
                    }
                }
            });
            // 单位一键重标定（mm / cm / m）
            ui.horizontal_wrapped(|ui| {
                ui.label(if is_zh { "单位:" } else { "Units:" });
                for u in UnitScale::ALL {
                    if ui
                        .selectable_label(import.unit_scale == u, u.token())
                        .on_hover_text(u.label(is_zh))
                        .clicked()
                    {
                        import.unit_scale = u;
                        import.retransform(overlay);
                    }
                }
            });
            // Y-up ↔ Z-up 实时切换
            ui.horizontal_wrapped(|ui| {
                ui.label(if is_zh { "轴向:" } else { "Up axis:" });
                for a in SourceUpAxis::ALL {
                    if ui
                        .selectable_label(import.source_up == a, a.label(is_zh))
                        .clicked()
                    {
                        import.source_up = a;
                        import.retransform(overlay);
                    }
                }
            });
            // 双网格配对（视觉 GLB + 声学 OBJ）
            ui.checkbox(
                &mut import.dual_mesh,
                if is_zh {
                    "双网格配对（视觉 glb + 声学 obj）"
                } else {
                    "Dual mesh (visual glb + acoustic obj)"
                },
            );
            if import.dual_mesh {
                ui.horizontal(|ui| {
                    ui.label("GLB");
                    ui.add(
                        egui::TextEdit::singleline(&mut import.visual_glb_input)
                            .desired_width(180.0),
                    );
                });
                ui.horizontal(|ui| {
                    ui.label("OBJ");
                    ui.add(
                        egui::TextEdit::singleline(&mut import.acoustic_obj_input)
                            .desired_width(180.0),
                    );
                });
            }
            if let Some(err) = import.error.clone() {
                ui.colored_label(egui::Color32::from_rgb(248, 113, 113), err);
            }
            if let Some(status) = import.status.clone() {
                ui.label(egui::RichText::new(status).small());
            }
            if let Some(model) = import.imported.as_ref() {
                let rep = &model.preflight;
                ui.label(
                    egui::RichText::new(format!(
                        "{} · {} tris · {} mats",
                        model
                            .path
                            .file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or("model"),
                        model.triangle_count(),
                        model.materials.len()
                    ))
                    .small(),
                );
                ui.label(
                    egui::RichText::new(rep.summary(is_zh)).small().color(
                        if rep.is_watertight {
                            egui::Color32::from_rgb(134, 239, 172)
                        } else {
                            egui::Color32::from_rgb(252, 211, 77)
                        },
                    ),
                );
                ui.label(
                    egui::RichText::new(format!(
                        "bbox [{:.2}, {:.2}, {:.2}] → [{:.2}, {:.2}, {:.2}] m",
                        rep.bbox_min[0],
                        rep.bbox_min[1],
                        rep.bbox_min[2],
                        rep.bbox_max[0],
                        rep.bbox_max[1],
                        rep.bbox_max[2]
                    ))
                    .small(),
                );
                if let Some(w) = &rep.scale_warning {
                    ui.colored_label(egui::Color32::from_rgb(252, 211, 77), w);
                }
                // 贴图校验结果
                if !model.textures.is_empty() {
                    egui::CollapsingHeader::new(
                        egui::RichText::new(format!(
                            "{} ({})",
                            if is_zh { "PBR 贴图校验" } else { "PBR textures" },
                            model.textures.len()
                        ))
                        .small(),
                    )
                    .id_salt(("p3c_textures", model.name.clone()))
                    .show(ui, |ui| {
                        for t in model.textures.iter().take(24) {
                            let color = if t.decoded {
                                egui::Color32::from_rgb(134, 239, 172)
                            } else {
                                egui::Color32::from_rgb(252, 211, 77)
                            };
                            ui.colored_label(
                                color,
                                egui::RichText::new(format!(
                                    "{} · {}",
                                    t.reference,
                                    t.status_label(is_zh)
                                ))
                                .small(),
                            );
                        }
                    });
                }
                // 材质清单（贴图缺失时展示程序化声学回退色）
                if !model.materials.is_empty() {
                    ui.label(
                        egui::RichText::new(if is_zh {
                            "材质（■ = 渲染回退色）"
                        } else {
                            "Materials (■ = render fallback)"
                        })
                        .small()
                        .strong(),
                    );
                    for m in model.materials.iter().take(10) {
                        let tex_ok = m
                            .base_color_texture
                            .as_ref()
                            .map(|t| {
                                model
                                    .textures
                                    .iter()
                                    .any(|r| &r.reference == t && r.decoded)
                            })
                            .unwrap_or(false);
                        let c = m.render_color(tex_ok);
                        let color = egui::Color32::from_rgb(
                            (c[0].clamp(0.0, 1.0) * 255.0) as u8,
                            (c[1].clamp(0.0, 1.0) * 255.0) as u8,
                            (c[2].clamp(0.0, 1.0) * 255.0) as u8,
                        );
                        ui.colored_label(
                            color,
                            egui::RichText::new(format!("■ {}", m.name)).small(),
                        );
                    }
                }
            }
            // 预检叠加开关
            ui.horizontal_wrapped(|ui| {
                ui.checkbox(
                    &mut overlay.visible,
                    if is_zh { "3D 预检叠加" } else { "3D overlay" },
                );
                ui.checkbox(
                    &mut overlay.show_open_edges,
                    if is_zh { "红色泄漏缝" } else { "Red leaks" },
                );
                ui.checkbox(
                    &mut overlay.show_non_manifold,
                    if is_zh { "黄色非流形" } else { "Yellow non-manifold" },
                );
                ui.checkbox(
                    &mut overlay.show_degenerate,
                    if is_zh { "退化面" } else { "Degenerate" },
                );
            });
            if let Some(rep) = overlay.report.as_ref() {
                ui.label(
                    egui::RichText::new(format!(
                        "{} open · {} non-manifold · {} degenerate",
                        rep.open_boundary_edges.len(),
                        rep.non_manifold_edges.len(),
                        rep.degenerate_triangles.len()
                    ))
                    .small(),
                );
            }
        });
}

/// Phase 3C ②：五层面选择漏斗 + 6 段材质预设库 + 声学伪彩 QC + 撤销/重做。
fn draw_face_painter_ui(ui: &mut egui::Ui, painter: &mut FacePainterState, is_zh: bool) {
    let title = if is_zh {
        "② 面材质画师（5 层选择漏斗）"
    } else {
        "② Face Material Painter (5-layer funnel)"
    };
    egui::CollapsingHeader::new(egui::RichText::new(title).strong())
        .default_open(false)
        .show(ui, |ui| {
            ui.checkbox(
                &mut painter.enabled,
                if is_zh {
                    "启用选择（捕获鼠标，避免转向冲突）"
                } else {
                    "Enable selection (captures pointer)"
                },
            );
            if painter.enabled {
                ui.label(
                    egui::RichText::new(if is_zh {
                        "L 连通分量 · C 圆形笔刷（滚轮半径）· B 框选 · Shift 累加 · Ctrl+Z/Y 撤销重做 · Esc 清空"
                    } else {
                        "L component · C brush (wheel radius) · B marquee · Shift add · Ctrl+Z/Y undo/redo · Esc clear"
                    })
                    .small()
                    .color(egui::Color32::from_rgb(147, 197, 253)),
                );
            }
            // 工具
            ui.horizontal_wrapped(|ui| {
                for tool in [
                    FaceSelectTool::CoplanarFlood,
                    FaceSelectTool::Component,
                    FaceSelectTool::CircleBrush,
                    FaceSelectTool::Marquee,
                ] {
                    if ui
                        .selectable_label(painter.tool == tool, tool.label(is_zh))
                        .clicked()
                    {
                        painter.tool = tool;
                    }
                }
            });
            // L2 参数
            ui.add(
                egui::Slider::new(&mut painter.dihedral_deg, 2.0..=35.0)
                    .text(if is_zh { "L2 二面角阈值 (°)" } else { "L2 dihedral (°)" }),
            )
            .on_hover_text(if is_zh {
                "共面洪泛沿共享边扩展的最大二面角（默认 10°）"
            } else {
                "Max dihedral angle for coplanar flood (default 10°)"
            });
            ui.checkbox(
                &mut painter.same_material_only,
                if is_zh {
                    "L2 限制同一视觉材质"
                } else {
                    "L2 same visual material only"
                },
            );
            // L4 参数
            ui.add(
                egui::Slider::new(&mut painter.brush_radius_px, 6.0..=420.0)
                    .text(if is_zh { "L4 笔刷半径 (px)" } else { "L4 brush radius (px)" }),
            );
            ui.checkbox(
                &mut painter.front_occlusion,
                if is_zh {
                    "L4 前向遮挡剔除（仅可见面）"
                } else {
                    "L4 front-occlusion only"
                },
            );
            // L1 材质/分组列表
            ui.label(
                egui::RichText::new(if is_zh {
                    "L1 材质 / 分组（点击整组选中）"
                } else {
                    "L1 Materials / Groups (click to select)"
                })
                .strong()
                .small(),
            );
            egui::ScrollArea::vertical()
                .id_salt("p3c_face_groups")
                .max_height(110.0)
                .show(ui, |ui| {
                    if painter.groups.is_empty() {
                        ui.label(
                            egui::RichText::new(if is_zh {
                                "(无分组信息)"
                            } else {
                                "(no group info)"
                            })
                            .small(),
                        );
                    }
                    for idx in 0..painter.groups.len() {
                        let (name, n, area) = {
                            let g = &painter.groups[idx];
                            (g.name.clone(), g.triangles.len(), g.area_m2)
                        };
                        if ui
                            .small_button(format!("{name} · {n} tris · {area:.2} m²"))
                            .clicked()
                        {
                            painter.select_group(idx);
                        }
                    }
                });
            // 6 段材料预设库
            ui.label(
                egui::RichText::new(if is_zh {
                    "6 段声学材料预设"
                } else {
                    "6-band acoustic presets"
                })
                .strong()
                .small(),
            );
            ui.horizontal_wrapped(|ui| {
                for preset in AcousticPreset::ALL {
                    let m = FaceMaterial::from_preset(preset);
                    let label = format!("{} α₁ₖ {:.2}", preset.label(is_zh), m.alpha_1k());
                    if ui
                        .selectable_label(painter.brush_material.name == m.name, label)
                        .clicked()
                    {
                        painter.active_preset = preset;
                        painter.brush_material = m;
                    }
                }
            });
            // 6 段细调滑块
            egui::CollapsingHeader::new(
                egui::RichText::new(if is_zh {
                    "6 段 α / s 细调"
                } else {
                    "6-band α / s fine-tune"
                })
                .small(),
            )
            .id_salt("p3c_fine_tune")
            .show(ui, |ui| {
                for i in 0..6 {
                    ui.add(
                        egui::Slider::new(&mut painter.brush_material.alpha[i], 0.0..=1.0)
                            .text(format!("{} Hz α", BAND_HZ[i] as u32)),
                    );
                }
                for i in 0..6 {
                    ui.add(
                        egui::Slider::new(&mut painter.brush_material.scattering[i], 0.0..=1.0)
                            .text(format!("{} Hz s", BAND_HZ[i] as u32)),
                    );
                }
                if ui.button(if is_zh { "重置为预设值" } else { "Reset to preset" }).clicked() {
                    painter.brush_material =
                        FaceMaterial::from_preset(painter.active_preset);
                }
            });
            ui.horizontal(|ui| {
                if ui
                    .button(if is_zh { "赋给选区" } else { "Assign to selection" })
                    .clicked()
                {
                    painter.assign_to_selection();
                }
                if ui.button("Undo ⟲").clicked() {
                    painter.undo();
                }
                if ui.button("Redo ⟳").clicked() {
                    painter.redo();
                }
            });
            // L5 智能筛选
            ui.label(
                egui::RichText::new(if is_zh {
                    "L5 智能筛选"
                } else {
                    "L5 Smart filters"
                })
                .strong()
                .small(),
            );
            ui.horizontal_wrapped(|ui| {
                if ui
                    .button(if is_zh { "未分配" } else { "Unassigned" })
                    .clicked()
                {
                    painter.select_unassigned();
                }
                for class in SurfaceNormalClass::ALL {
                    if ui.button(class.label(is_zh)).clicked() {
                        painter.select_class(class);
                    }
                }
                if ui
                    .button(if is_zh {
                        "微小面继承邻居"
                    } else {
                        "Inherit tiny faces"
                    })
                    .clicked()
                {
                    painter.inherit_tiny();
                }
            });
            ui.add(
                egui::Slider::new(&mut painter.tiny_area_m2, 0.0005..=0.5)
                    .logarithmic(true)
                    .text(if is_zh { "微小面阈值 (m²)" } else { "Tiny-face threshold (m²)" }),
            );
            ui.checkbox(
                &mut painter.qc_view,
                if is_zh {
                    "声学伪彩 QC 视图（1 kHz α 蓝→橙 · 洋红=未分配）"
                } else {
                    "Acoustic false-colour QC (1 kHz α blue→orange · magenta=unassigned)"
                },
            );
            if let Some(status) = painter.status.clone() {
                ui.label(egui::RichText::new(status).small());
            }
            ui.label(
                egui::RichText::new(format!(
                    "{}: {} · {:.2} m² · {:.3} ms · {}",
                    if is_zh { "选区" } else { "Selection" },
                    painter.selection.len(),
                    painter.selection_area_m2(),
                    painter.last_op_ms,
                    painter.topology.summary(is_zh)
                ))
                .small()
                .color(egui::Color32::from_rgb(147, 197, 253)),
            );
            // 选区赋值后的 6 段等效吸声量（赛宾 m²）
            let sab = painter
                .brush_material
                .absorption_sabins(painter.selection_area_m2());
            ui.label(
                egui::RichText::new(format!(
                    "Σα·S = {:.2} / {:.2} / {:.2} / {:.2} / {:.2} / {:.2} m²",
                    sab[0], sab[1], sab[2], sab[3], sab[4], sab[5]
                ))
                .small()
                .color(egui::Color32::from_rgb(134, 239, 172)),
            );
            // 已保存的逐面材质覆写统计
            let ov = painter.overrides();
            let ov_area: f64 = ov.iter().map(|o| o.area_m2(&painter.topology)).sum();
            ui.label(
                egui::RichText::new(format!(
                    "{}: {} / {:.2} m²",
                    if is_zh {
                        "已赋材质面"
                    } else {
                        "Painted faces"
                    },
                    ov.iter().map(|o| o.triangles.len()).sum::<usize>(),
                    ov_area
                ))
                .small(),
            );
        });
}

/// Phase 3C ③：参数化声学构件（吸声体 / 挡板）放置、编辑与 JSON 导出。
fn draw_acoustic_elements_ui(
    ui: &mut egui::Ui,
    elements: &mut AcousticElementState,
    is_zh: bool,
) {
    let title = if is_zh {
        "③ 声学构件（吸声体 / 挡板）"
    } else {
        "③ Acoustic Elements (Absorber / Baffle)"
    };
    egui::CollapsingHeader::new(egui::RichText::new(title).strong())
        .default_open(false)
        .show(ui, |ui| {
            // 类型
            ui.horizontal_wrapped(|ui| {
                let before = elements.spawn_kind;
                for kind in ElementKind::ALL {
                    ui.selectable_value(&mut elements.spawn_kind, kind, kind.label(is_zh));
                }
                if elements.spawn_kind != before {
                    elements.spawn_mount = elements.spawn_kind.allowed_mounts()[0];
                }
            });
            // 安装方式（随类型约束）
            ui.horizontal_wrapped(|ui| {
                for mount in elements.spawn_kind.allowed_mounts().iter().copied() {
                    ui.selectable_value(&mut elements.spawn_mount, mount, mount.label(is_zh));
                }
            });
            // 材质预设
            ui.horizontal_wrapped(|ui| {
                ui.label(if is_zh { "材料:" } else { "Material:" });
                for preset in AcousticPreset::ALL {
                    ui.selectable_value(
                        &mut elements.spawn_preset,
                        preset,
                        preset.label(is_zh),
                    );
                }
            });
            if ui
                .button(if elements.armed {
                    if is_zh { "取消放置" } else { "Cancel placement" }
                } else if is_zh {
                    "放置（点击房间表面）"
                } else {
                    "Place (click room surface)"
                })
                .clicked()
            {
                elements.armed = !elements.armed;
                elements.error = None;
            }
            ui.checkbox(
                &mut elements.show_wires,
                if is_zh { "显示吊挂钢丝" } else { "Show suspension wires" },
            );
            // 已有构件列表
            egui::ScrollArea::vertical()
                .id_salt("p3c_elements")
                .max_height(110.0)
                .show(ui, |ui| {
                    for idx in 0..elements.elements.len() {
                        let label = {
                            let el = &elements.elements[idx];
                            format!(
                                "{} · {} / {} · {:.2}×{:.2}×{:.2} m · {}",
                                el.id,
                                el.kind.label(is_zh),
                                el.mount.id(),
                                el.width_m,
                                el.height_m,
                                el.thickness_m,
                                el.ab_group.id()
                            )
                        };
                        if ui
                            .selectable_label(elements.selected == Some(idx), label)
                            .clicked()
                        {
                            elements.selected = Some(idx);
                            // M10：选中态会改变 3D 高亮材质 → 必须重建可视化
                            elements.revision += 1;
                        }
                    }
                });
            // 选中构件参数编辑
            if let Some(idx) = elements.selected {
                if idx < elements.elements.len() {
                    let el = &mut elements.elements[idx];
                    let change = ui
                        .add(egui::Slider::new(&mut el.width_m, 0.10..=6.0).text("W (m)"))
                        .changed()
                        | ui.add(egui::Slider::new(&mut el.height_m, 0.10..=4.0).text("H (m)"))
                            .changed()
                        | ui.add(
                            egui::Slider::new(&mut el.thickness_m, 0.02..=0.60).text("T (m)"),
                        )
                        .changed()
                        | ui.add(
                            egui::Slider::new(&mut el.air_gap_m, 0.0..=0.30)
                                .text(if is_zh { "空气层 (m)" } else { "Air gap (m)" }),
                        )
                        .changed();
                    if change {
                        el.clamp_params();
                        elements.revision += 1;
                    }
                    ui.horizontal_wrapped(|ui| {
                        if ui
                            .checkbox(&mut el.enabled, if is_zh { "启用" } else { "Enabled" })
                            .changed()
                        {
                            // M10：启用态改变可视材质（淡出/实心）→ 重建
                            elements.revision += 1;
                        }
                        for g in AbGroup::ALL {
                            if ui
                                .selectable_value(&mut el.ab_group, g, g.label(is_zh))
                                .changed()
                            {
                                // M10：A/B 分组只是标签，但仍刷新以保持状态文字即时一致
                                elements.revision += 1;
                            }
                        }
                    });
                    // 水密性与 2 mm 背衬间隙自检（导出 baker 前的最后一道关）
                    let rep = el.preflight();
                    let gap = el.wall_clearance_m();
                    let mats = el.face_materials();
                    ui.label(
                        egui::RichText::new(format!(
                            "front/back/side = {} / {} / {}",
                            mats[0].1.name, mats[1].1.name, mats[2].1.name
                        ))
                        .small(),
                    );
                    let ok_color = if rep.is_watertight {
                        egui::Color32::from_rgb(134, 239, 172)
                    } else {
                        egui::Color32::from_rgb(248, 113, 113)
                    };
                    ui.colored_label(
                        ok_color,
                        egui::RichText::new(format!(
                            "{}: {} · {} tri · gap {:.1} mm · open {} / non-manifold {} / degenerate {}",
                            if is_zh { "水密自检" } else { "Watertight" },
                            if rep.is_watertight {
                                if is_zh { "通过" } else { "PASS" }
                            } else if is_zh {
                                "失败"
                            } else {
                                "FAIL"
                            },
                            rep.num_triangles,
                            gap * 1000.0,
                            rep.open_boundary_edges.len(),
                            rep.non_manifold_edges.len(),
                            rep.degenerate_triangles.len()
                        ))
                        .small(),
                    );
                    if let Some(err) = elements.error.clone() {
                        ui.colored_label(egui::Color32::from_rgb(248, 113, 113), err);
                    }
                }
            }
            ui.horizontal(|ui| {
                if ui.button(if is_zh { "复制" } else { "Duplicate" }).clicked() {
                    elements.duplicate_selected();
                }
                if ui.button(if is_zh { "删除" } else { "Delete" }).clicked() {
                    elements.remove_selected();
                }
            });
            if let Some(status) = elements.status.clone() {
                ui.label(egui::RichText::new(status).small());
            }
            ui.label(
                egui::RichText::new(elements.summary(is_zh))
                    .small()
                    .color(egui::Color32::from_rgb(147, 197, 253)),
            );
            ui.label(
                egui::RichText::new(format!(
                    "A: {} · B: {} · A+B: {}",
                    elements.active_elements(AbGroup::A).len(),
                    elements.active_elements(AbGroup::B).len(),
                    elements.active_elements(AbGroup::Both).len()
                ))
                .small(),
            );
            let abs = elements.total_absorption_by_band();
            ui.label(
                egui::RichText::new(format!(
                    "Σ α·S (m²): {:.2} / {:.2} / {:.2} / {:.2} / {:.2} / {:.2}",
                    abs[0], abs[1], abs[2], abs[3], abs[4], abs[5]
                ))
                .small(),
            );
        });
}

/// Phase 3C ④：`rart-baker` 侧车烘焙、实时进度、取消、A/B 快照对比与热重载。
fn draw_baker_ui(
    ui: &mut egui::Ui,
    baker: &mut BakerSidecar,
    painter: &FacePainterState,
    elements: &AcousticElementState,
    is_zh: bool,
) {
    let title = if is_zh {
        "④ 烘焙与 A/B 对比（rart-baker）"
    } else {
        "④ Bake & A/B Compare (rart-baker)"
    };
    egui::CollapsingHeader::new(egui::RichText::new(title).strong())
        .default_open(false)
        .show(ui, |ui| {
            match baker.binary.clone() {
                Some(p) => {
                    ui.label(
                        egui::RichText::new(format!("rart-baker: {}", p.display())).small(),
                    );
                }
                None => {
                    ui.colored_label(
                        egui::Color32::from_rgb(252, 211, 77),
                        if is_zh {
                            "未找到 rart-baker（设置 RART_BAKER 或先构建 rart-baker）"
                        } else {
                            "rart-baker not found (set RART_BAKER or build rart-baker)"
                        },
                    );
                }
            }
            ui.horizontal_wrapped(|ui| {
                for p in BakePreset::ALL {
                    ui.selectable_value(&mut baker.preset, p, p.label(is_zh));
                }
                ui.checkbox(&mut baker.fem, "--fem");
            });
            ui.horizontal(|ui| {
                ui.label(if is_zh { "输出目录" } else { "Out dir" });
                ui.add(egui::TextEdit::singleline(&mut baker.out_dir).desired_width(150.0));
            });
            let mode_id = ui.make_persistent_id("bake_from_editor");
            let mut from_editor = ui.data_mut(|d| *d.get_temp_mut_or_insert_with(mode_id, || true));
            if ui.checkbox(&mut from_editor, if is_zh {
                "烘焙当前编辑内容（自动导出独立副本，取消勾选使用下方文件）"
            } else {
                "Bake a fresh editor snapshot (uncheck to use files below)"
            }).changed() {
                ui.data_mut(|d| d.insert_temp(mode_id, from_editor));
            }
            ui.horizontal(|ui| {
                ui.label(if is_zh { "房间 OBJ" } else { "Room OBJ" });
                ui.add(egui::TextEdit::singleline(&mut baker.mesh_obj_path).desired_width(150.0));
            });
            ui.horizontal(|ui| {
                ui.label(if is_zh { "材料 CSV" } else { "Materials CSV" });
                ui.add(
                    egui::TextEdit::singleline(&mut baker.materials_csv_path).desired_width(150.0),
                );
            });
            ui.horizontal(|ui| {
                ui.label(if is_zh { "构件 JSON" } else { "Elements" });
                ui.add(
                    egui::TextEdit::singleline(&mut baker.extra_elements_path).desired_width(150.0),
                );
            });
            ui.horizontal(|ui| {
                ui.label(if is_zh { "面材质 JSON" } else { "Face mats" });
                ui.add(
                    egui::TextEdit::singleline(&mut baker.face_materials_path).desired_width(150.0),
                );
            });
            ui.horizontal_wrapped(|ui| {
                if ui
                    .button(if is_zh { "导出房间 OBJ" } else { "Export room OBJ" })
                    .clicked()
                {
                    let groups: Vec<(String, Vec<u32>)> = painter
                        .groups
                        .iter()
                        .map(|g| (g.name.clone(), g.triangles.clone()))
                        .collect();
                    let path = std::path::Path::new(baker.mesh_obj_path.trim());
                    match write_obj_file(
                        path,
                        "rart_room",
                        &painter.vertices,
                        &painter.triangles,
                        &groups,
                    ) {
                        Ok(()) => {
                            baker.status = Some(format!(
                                "{}: {} ({} tris)",
                                if is_zh { "已导出 OBJ" } else { "Exported OBJ" },
                                path.display(),
                                painter.triangles.len()
                            ));
                            baker.error = None;
                        }
                        Err(e) => baker.error = Some(e),
                    }
                }
                if ui
                    .button(if is_zh { "导出构件" } else { "Export elements" })
                    .clicked()
                {
                    let path = std::path::Path::new(baker.extra_elements_path.trim());
                    // M3-ar：与 face_materials.json 一致，绑定当前 OBJ 的内容指纹
                    let obj_hash = crate::import::canonical_obj_hash(painter);
                    match elements.export_json_with_fingerprint(path, Some(&obj_hash)) {
                        Ok(()) => {
                            baker.status = Some(format!(
                                "{}: {} ({} 个构件)",
                                if is_zh { "已导出构件" } else { "Exported elements" },
                                path.display(),
                                elements.elements.len()
                            ));
                            baker.error = None;
                        }
                        Err(e) => baker.error = Some(e),
                    }
                }
                if ui
                    .button(if is_zh { "导出面材质" } else { "Export face mats" })
                    .clicked()
                {
                    let path = std::path::Path::new(baker.face_materials_path.trim());
                    match crate::import::write_bound_face_materials(&painter, path) {
                        Ok(()) => {
                            baker.status = Some(format!(
                                "{}: {} ({} 组)",
                                if is_zh { "已导出面材质" } else { "Exported face materials" },
                                path.display(),
                                painter.overrides().len()
                            ));
                            baker.error = None;
                        }
                        Err(e) => baker.error = Some(e),
                    }
                }
            });
            ui.horizontal(|ui| {
                if !baker.is_running() {
                    if ui
                        .button(if is_zh { "开始烘焙" } else { "Start bake" })
                        .clicked()
                    {
                        let mut req = baker.request_from_fields();
                        let result = (|| -> Result<(), String> {
                            let inputs = req.out_bundle.with_extension("inputs");
                            if let Some(parent) = inputs.parent().filter(|p| !p.as_os_str().is_empty()) {
                                std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                            }
                            // Reserve a new input directory even if an earlier export failed.
                            let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
                                .unwrap_or_default().as_nanos();
                            let inputs = inputs.with_extension(format!("{stamp}.inputs"));
                            std::fs::create_dir(&inputs).map_err(|e| e.to_string())?;
                            let copy = |src: &std::path::Path, name: &str| {
                                let target = inputs.join(name);
                                std::fs::copy(src, &target).map_err(|e| format!("{}: {e}", src.display()))?;
                                Ok::<_, String>(target)
                            };
                            if from_editor {
                                let files = crate::closed_loop::export_inputs(&inputs, painter, elements)?;
                                req.mesh_obj = files.mesh_obj;
                                req.extra_elements = files.elements;
                                req.face_materials = Some(files.face_materials);
                            } else {
                                req.mesh_obj = copy(&req.mesh_obj, "room.obj")?;
                                req.extra_elements = req.extra_elements.as_deref().map(|p| copy(p, "acoustic_elements.json")).transpose()?;
                                req.face_materials = req.face_materials.as_deref().map(|p| copy(p, "face_materials.json")).transpose()?;
                            }
                            req.materials_csv = req.materials_csv.as_deref().map(|p| copy(p, "materials.csv")).transpose()?;
                            baker.start(req)
                        })();
                        if let Err(e) = result { baker.error = Some(e); }
                    }
                } else if ui
                    .button(if is_zh { "取消烘焙" } else { "Cancel bake" })
                    .clicked()
                {
                    baker.cancel();
                }
            });
            ui.add(
                egui::ProgressBar::new((baker.progress.pct / 100.0).clamp(0.0, 1.0))
                    .text(baker.progress.label(is_zh)),
            );
            if !baker.progress.detail.is_empty() {
                ui.label(egui::RichText::new(&baker.progress.detail).small());
            }
            if let Some(err) = baker.error.clone() {
                ui.colored_label(egui::Color32::from_rgb(248, 113, 113), err);
            }
            if let Some(status) = baker.status.clone() {
                ui.label(egui::RichText::new(status).small());
            }
            // A/B 快照与 6 段对比表
            if !baker.snapshots.is_empty() {
                let mut pending_select: Option<usize> = None;
                let mut pending_audition: Option<usize> = None;
                ui.label(
                    egui::RichText::new(if is_zh {
                        "烘焙快照（A/B）"
                    } else {
                        "Bake snapshots (A/B)"
                    })
                    .strong()
                    .small(),
                );
                egui::ScrollArea::vertical()
                    .id_salt("p3c_snapshots")
                    .max_height(110.0)
                    .show(ui, |ui| {
                        // 交互结果延迟到循环外执行（避免与 `baker.snapshots` 的借用冲突）
                        for (i, snap) in baker.snapshots.iter().enumerate() {
                            ui.horizontal(|ui| {
                                let active = baker.active_audition == Some(i);
                                let head = if active {
                                    if is_zh { "▶ " } else { "▶ " }
                                } else {
                                    ""
                                };
                                if ui
                                    .selectable_label(
                                        baker.compare_b == Some(i),
                                        format!(
                                            "{head}{} [{}] · {} tris · {} patches · {} ms · {} s ago",
                                            snap.summary(is_zh),
                                            i,
                                            snap.tri_count,
                                            snap.num_patches,
                                            snap.elapsed_ms,
                                            snap.created_at.elapsed().as_secs()
                                        ),
                                    )
                                    .on_hover_text(snap.bundle_path.display().to_string())
                                    .clicked()
                                {
                                    pending_select = Some(i);
                                }
                                if let Some(g) = &snap.geometry_evidence {
                                    let label = if is_zh { "几何探针" } else { "Geometry probe" };
                                    ui.label(format!("{label} · {} · {:.1}% · {}",
                                        g["verdict"].as_str().unwrap_or("?"),
                                        g["coverage_pct"].as_f64().unwrap_or_default(),
                                        snap.escaped_rays))
                                        .on_hover_text(g.to_string());
                                }
                                if snap.t60_gate_ok != Some(true) {
                                    let msg = match snap.t60_gate_ok {
                                        Some(false) => if is_zh { "质量告警" } else { "Quality warning" },
                                        _ => if is_zh { "质量未知" } else { "Quality unknown" },
                                    };
                                    let deviation = snap.worst_t60_err_pct
                                        .map(|v| format!(" {v:.2}%")).unwrap_or_default();
                                    ui.colored_label(egui::Color32::YELLOW, format!("{msg}{deviation}"));
                                }
                                // 真实切换房间声学（而非仅比较曲线）
                                if ui
                                    .small_button(if is_zh { "试听" } else { "Audition" })
                                    .on_hover_text(if is_zh {
                                        "把该快照的 .sabundle 热加载进实时音频（淡出、换包、淡入）"
                                    } else {
                                        "Hot-load this snapshot's .sabundle into live audio"
                                    })
                                    .clicked()
                                {
                                    pending_audition = Some(i);
                                }
                            });
                        }
                    });
                if let Some(i) = pending_select {
                    baker.compare_a = baker.compare_b;
                    baker.compare_b = Some(i);
                }
                if let Some(i) = pending_audition {
                    if let Err(e) = baker.request_audition(i) {
                        baker.error = Some(e);
                    }
                }
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .button(if is_zh {
                            "切换 A/B 试听"
                        } else {
                            "Switch A/B Audio"
                        })
                        .clicked()
                    {
                        if let Err(e) = baker.switch_ab_audio() {
                            baker.error = Some(e);
                        }
                    }
                    ui.label(
                        egui::RichText::new(match baker.active_audition {
                            Some(i) => format!(
                                "{}: #{}",
                                if is_zh { "当前试听" } else { "Auditioning" },
                                i
                            ),
                            None => if is_zh {
                                "当前试听: 未加载快照".to_string()
                            } else {
                                "Auditioning: none".to_string()
                            },
                        })
                        .small(),
                    );
                });
                if let Some(cmp) = baker.comparison() {
                    egui::Grid::new("p3c_ab_grid")
                        .num_columns(4)
                        .striped(true)
                        .show(ui, |ui| {
                            ui.label(if is_zh { "频段" } else { "Band" });
                            ui.label("T20 A (s)");
                            ui.label("T20 B (s)");
                            ui.label("Δ (B−A)");
                            ui.end_row();
                            for d in &cmp.t20 {
                                ui.label(format!("{} Hz", d.band_hz as u32));
                                let fmt = |v: f64| {
                                    if v.is_finite() {
                                        format!("{v:.2}")
                                    } else {
                                        "—".to_string()
                                    }
                                };
                                ui.label(fmt(d.a));
                                ui.label(fmt(d.b));
                                let color = if !d.is_finite() {
                                    egui::Color32::GRAY
                                } else if d.delta < -0.01 {
                                    egui::Color32::from_rgb(134, 239, 172)
                                } else if d.delta > 0.01 {
                                    egui::Color32::from_rgb(248, 113, 113)
                                } else {
                                    egui::Color32::GRAY
                                };
                                ui.colored_label(color, d.delta_label());
                                ui.end_row();
                            }
                            ui.label(if is_zh { "中高频均值" } else { "Mid/high avg" });
                            ui.label("");
                            ui.label("");
                            let mh = cmp.mid_high_t20_delta();
                            ui.label(if mh.is_finite() {
                                format!("{mh:+.2}")
                            } else {
                                "—".to_string()
                            });
                            ui.end_row();
                        });
                }
            }
            ui.label(
                egui::RichText::new(if from_editor { "rart-baker build <editor snapshot>".to_string() } else { baker.command_line_preview() })
                    .small()
                    .color(egui::Color32::from_rgb(147, 197, 253)),
            );
        });
}

fn draw_seat_prompt_pill(ui: &mut egui::Ui, msg: &str) {
    egui::Frame::new()
        .fill(egui::Color32::from_rgba_unmultiplied(14, 20, 30, 220))
        .stroke(egui::Stroke::new(
            1.0,
            egui::Color32::from_rgb(56, 189, 248),
        ))
        .corner_radius(10.0)
        .inner_margin(egui::Margin::symmetric(18, 9))
        .show(ui, |ui| {
            ui.label(
                egui::RichText::new(msg)
                    .size(15.0)
                    .strong()
                    .color(egui::Color32::from_rgb(230, 238, 248)),
            );
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cjk_font_loads_and_resolves_chinese_glyphs_on_macos() {
        if cfg!(target_os = "macos") {
            let (path, bytes) =
                load_system_cjk_font_bytes().expect("macOS 应能自动定位系统 CJK 字体");
            let ctx = egui::Context::default();
            install_cjk_fonts(&ctx);
            let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
                let galley = ui.painter().layout_no_wrap(
                    "中央皇帝位".into(),
                    egui::FontId::proportional(15.0),
                    egui::Color32::WHITE,
                );
                assert!(
                    galley.size().x > 50.0,
                    "加载字体 {path} ({} bytes) 后 5 个汉字宽度应 > 50px，实际 {:?}",
                    bytes.len(),
                    galley.size()
                );
                // 确认无缺失字形（所有 5 个汉字均有真实像素级字形宽度）
                let row = &galley.rows[0];
                assert_eq!(row.glyphs.len(), 5);
                for g in &row.glyphs {
                    assert!(
                        g.uv_rect.size.x > 0.0 && g.uv_rect.size.y > 0.0,
                        "字符 '{}' 缺少有效字形",
                        g.chr
                    );
                }
            });
            out.textures_delta.clear();
        }
    }

    #[test]
    fn default_ui_lang_is_english_and_labels_stay_pure_english() {
        assert_eq!(UiLang::default(), UiLang::En);
        assert!(!UiLang::default().is_zh());
        let is_zh = false;
        let samples = [
            crate::speakers::SubCardioidMode::Cardioid.label(is_zh),
            crate::speakers::SubCardioidMode::Standard.label(is_zh),
            crate::speakers::GrilleStyle::Exposed.label(is_zh),
            crate::speakers::SpeakerLayoutMode::StereoPair.label(is_zh),
            crate::speakers::SpeakerLayoutMode::Surround51.label(is_zh),
            crate::speakers::SpeakerLayoutMode::Atmos714.label(is_zh),
            crate::speakers::SpeakerLayoutMode::Atmos916.label(is_zh),
            crate::editor::EditorGizmoMode::Translate.label(is_zh),
            crate::editor::EditorGizmoMode::Rotate.label(is_zh),
            crate::audio::HeadTrackerMode::ExternalMouse.label(is_zh),
            crate::audio::HeadTrackerMode::Rp2040Serial.label(is_zh),
            crate::audio::HeadTrackerMode::OpenTrackUdp.label(is_zh),
            crate::audio::HeadTrackerMode::JsonlBridge.label(is_zh),
            crate::audio::AudioInputSource::LocalTrack.label(is_zh),
            crate::audio::AudioInputSource::LiveVirtualAudio.label(is_zh),
            crate::stereo::QualityPreset::Balanced.label(is_zh),
        ];
        for s in samples {
            assert!(
                s.chars().all(|c| (c as u32) < 0x4E00),
                "默认英文模式不应含中文字符: {s}"
            );
        }
    }
}
