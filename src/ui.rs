//! `bevy_egui` 极简 HUD 控制台与座位交互提示（`PLAN25 Phase 1`）。

use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::Arc;

use bevy::prelude::*;
use bevy_egui::{egui, EguiContexts};

use crate::audio::AudioBridge;
use crate::player::PlayerState;
use crate::stereo::{QualityPreset, StereoConfig, StereoMode};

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

pub fn hud_ui_system(
    mut font_ready: Local<bool>,
    keys: Res<ButtonInput<KeyCode>>,
    mut contexts: EguiContexts,
    mut hud: ResMut<HudState>,
    mut player: ResMut<PlayerState>,
    mut stereo: ResMut<StereoConfig>,
    mut audio: NonSendMut<AudioBridge>,
) {
    if keys.just_pressed(KeyCode::KeyH) {
        hud.visible = !hud.visible;
    }

    let Ok(ctx) = contexts.ctx_mut() else {
        return;
    };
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

                // 无损试听干声曲目实时热切换（弦乐四重奏 HF ↔ 流行摇滚 LF）
                if !audio.track_catalog.is_empty() {
                    ui.label(
                        egui::RichText::new(if is_zh {
                            "试听曲目 (无损 FLAC):"
                        } else {
                            "Source Track (Lossless FLAC):"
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
                    if is_line_array {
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
                        let target = player
                            .pack
                            .seats
                            .first()
                            .map(|s| s.pos_rart)
                            .unwrap_or(player.pack.default_spawn.pos_rart);
                        audio.aim_stereo_at_point(target);
                    }
                }
            }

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
