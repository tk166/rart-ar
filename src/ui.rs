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

#[derive(Resource)]
pub struct HudState {
    pub visible: bool,
    pub show_wireframe: bool,
    pub room_title: String,
    pub room_volume_m3: f64,
    pub room_triangles: usize,
    pub t60_summary: [f64; 6],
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

    // 底部居中座位交互提示条（即使隐藏侧栏也始终可见）
    let prompt = if let Some(idx) = player.seated_idx {
        let lbl = player
            .pack
            .seats
            .get(idx)
            .map(|s| s.label.as_str())
            .unwrap_or("Seat");
        Some(format!("Seated: {lbl}   |   [F] / [WASD] Stand up"))
    } else if let Some((idx, dist)) = player.nearest_seat {
        let lbl = player
            .pack
            .seats
            .get(idx)
            .map(|s| s.label.as_str())
            .unwrap_or("Seat");
        Some(format!("[F] Sit down · {lbl} ({dist:.1} m)"))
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

    egui::Window::new("RART AR · Phase 2")
        .default_pos([14.0, 14.0])
        .default_width(325.0)
        .resizable(true)
        .show(ctx, |ui| {
            ui.heading(&hud.room_title);
            ui.label(format!(
                "Volume: {:.0} m³  |  Mesh: {} tris",
                hud.room_volume_m3, hud.room_triangles
            ));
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
            ui.label(format!(
                "Listener (RART m): [{:.2}, {:.2}, {:.2}]",
                player.eye_pos_rart[0], player.eye_pos_rart[1], player.eye_pos_rart[2]
            ));
            ui.label(format!(
                "Head YPR: yaw {:+.1}°  pitch {:+.1}°  roll {:+.1}°",
                y, p, r
            ));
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
                        "前 Front"
                    } else if d_head[0] <= -0.15 {
                        "后 Back"
                    } else {
                        "侧 Side"
                    };
                    let lr = if d_head[1] >= 0.15 {
                        "左 L"
                    } else if d_head[1] <= -0.15 {
                        "右 R"
                    } else {
                        "中 C"
                    };
                    ui.label(format!(
                        "Stage (Head): az {:+.1}° el {:+.1}° [{fb}·{lr}] ({dist:.1} m)",
                        az, el
                    ));
                }
            }

            // 快捷座位切换
            if !player.pack.seats.is_empty() {
                ui.add_space(4.0);
                ui.label(egui::RichText::new("Seats (click or press F):").strong());
                let mut clicked_cmd: Option<Option<usize>> = None;
                ui.horizontal_wrapped(|ui| {
                    for (idx, seat) in player.pack.seats.iter().enumerate() {
                        let active = player.seated_idx == Some(idx);
                        if ui.selectable_label(active, &seat.label).clicked() {
                            clicked_cmd = Some(Some(idx));
                        }
                    }
                    if player.seated_idx.is_some() && ui.button("Stand up").clicked() {
                        clicked_cmd = Some(None);
                    }
                });
                if let Some(cmd) = clicked_cmd {
                    player.pending_seat_cmd = Some(cmd);
                }
            }

            ui.separator();
            ui.label(egui::RichText::new("Real-Time Spatial Audio").strong());
            if let Some(err) = audio.init_error.clone() {
                ui.colored_label(egui::Color32::from_rgb(248, 113, 113), err);
            } else if audio.session.is_some() {
                let (
                    dev_name,
                    dev_fs,
                    eng_fs,
                    dev_ch,
                    peak_dbfs,
                    avg_cb_us,
                    max_cb_us,
                    budget_us,
                    cpu_pct,
                    xruns,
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
                        st.avg_callback_us(),
                        st.max_callback_us.load(Ordering::Relaxed),
                        st.last_budget_us.load(Ordering::Relaxed),
                        st.avg_cpu_load_pct(),
                        st.xruns.load(Ordering::Relaxed),
                        st.swaps_completed.load(Ordering::Relaxed),
                        s.last_rebuild_ms(),
                        s.last_rebuild_error(),
                    )
                };
                if (dev_fs - eng_fs).abs() > 1.0 {
                    ui.label(format!(
                        "Device: {} ({:.0} Hz ← DSP {:.0} Hz, {} ch)",
                        dev_name, dev_fs, eng_fs, dev_ch
                    ));
                } else {
                    ui.label(format!("Device: {} ({:.0} Hz, {} ch)", dev_name, dev_fs, dev_ch));
                }
                ui.label(format!("Track: {}", audio.audio_label));

                ui.horizontal(|ui| {
                    let btn_label = if audio.playing { "Pause (Space)" } else { "Play (Space)" };
                    if ui.button(btn_label).clicked() {
                        let next = !audio.playing;
                        audio.set_playing(next);
                    }
                    if ui.button("Recenter (R)").clicked() {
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
                    if ui.button("Reset Peak").clicked() {
                        if let Some(s) = &audio.session {
                            s.stats().reset_perf_peaks();
                        }
                    }
                });

                let mut gain = audio.master_gain_db;
                if ui
                    .add(egui::Slider::new(&mut gain, -36.0..=6.0).text("Gain (dB)"))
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
                ui.label(format!(
                    "Peak: {:.1} dBFS  |  Rebuild: {:.1} ms  |  Swaps: {}",
                    peak_dbfs, rebuild_ms, swaps,
                ));
                if let Some(err) = rebuild_err {
                    ui.colored_label(egui::Color32::from_rgb(251, 191, 36), err);
                }
            }

            if !audio.speaker_catalog.is_empty() {
                ui.add_space(4.0);
                ui.label(
                    egui::RichText::new("Speakers & Directivity (实测音箱建模 + 指向性):").strong(),
                );
                let mut picked_speaker: Option<usize> = None;
                ui.horizontal_wrapped(|ui| {
                    for (idx, spk) in audio.speaker_catalog.iter().enumerate() {
                        let active = idx == audio.active_speaker_idx;
                        if ui.selectable_label(active, &spk.label).clicked() {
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
                    if is_l100 {
                        let mut next_grille = audio.grille_style;
                        ui.horizontal_wrapped(|ui| {
                            for g in [
                                crate::speakers::GrilleStyle::Exposed,
                                crate::speakers::GrilleStyle::OrangeQuadrex,
                                crate::speakers::GrilleStyle::BlackQuadrex,
                            ] {
                                if ui.selectable_label(next_grille == g, g.label()).clicked() {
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
                            egui::RichText::new(format!(
                                "线阵分频 & PEQ DSP（超低声程对齐延迟 {:.2} ms）:",
                                audio.last_sub_delay_ms
                            ))
                            .small()
                            .strong()
                            .color(egui::Color32::from_rgb(134, 239, 172)),
                        );
                        let mut sub_mode = audio.sub_cardioid_mode;
                        let mut xover = audio.crossover_hz;
                        let mut sub_trim = audio.sub_trim_db;
                        let mut hf_air = audio.hf_air_db;
                        ui.horizontal_wrapped(|ui| {
                            for m in [
                                crate::speakers::SubCardioidMode::Cardioid,
                                crate::speakers::SubCardioidMode::Standard,
                            ] {
                                if ui.selectable_label(sub_mode == m, m.label()).clicked() {
                                    sub_mode = m;
                                }
                            }
                        });
                        let c1 = ui
                            .add(egui::Slider::new(&mut xover, 60.0..=120.0).text("LR4 分频 (Hz)"))
                            .changed();
                        let c2 = ui
                            .add(egui::Slider::new(&mut sub_trim, -6.0..=9.0).text("超低 Sub (dB)"))
                            .changed();
                        let c3 = ui
                            .add(
                                egui::Slider::new(&mut hf_air, -4.0..=6.0)
                                    .text("高频空气 PEQ (dB)"),
                            )
                            .changed();
                        if sub_mode != audio.sub_cardioid_mode || c1 || c2 || c3 {
                            audio.set_line_array_dsp(sub_mode, xover, sub_trim, hf_air);
                        }
                    }
                }

                let mut next_layout = audio.layout_mode;
                ui.horizontal_wrapped(|ui| {
                    for m in [
                        crate::speakers::SpeakerLayoutMode::StereoPair,
                        crate::speakers::SpeakerLayoutMode::MonoCenter,
                    ] {
                        if ui.selectable_label(next_layout == m, m.label()).clicked() {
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
                        .add(egui::Slider::new(&mut sp, 1.8..=13.5).text("箱距 Spacing (m)"))
                        .changed();
                    let ch_ti = ui
                        .add(egui::Slider::new(&mut ti, 0.0..=45.0).text("内拗 Toe-in (°)"))
                        .changed();
                    if ch_sp || ch_ti {
                        audio.set_stereo_geometry(sp, ti);
                    }
                    if ui.small_button("正对皇帝位 (Auto Toe-in → MP1)").clicked() {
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
            ui.label(egui::RichText::new("AR 立体显示 & 画质 (F10 / F11)").strong());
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
                let fs_label = if stereo.fullscreen {
                    "退出全屏 (F11)"
                } else {
                    "无边框全屏 (F11)"
                };
                if ui.button(fs_label).clicked() {
                    stereo.fullscreen = !stereo.fullscreen;
                }
            });
            if stereo.mode.is_sbs() {
                ui.add(egui::Slider::new(&mut stereo.ipd_mm, 55.0..=72.0).text("瞳距 IPD (mm)"));
                ui.add(
                    egui::Slider::new(&mut stereo.focus_dist_m, 1.0..=12.0).text("汇聚距离 (m)"),
                );
            }
            ui.add(egui::Slider::new(&mut stereo.fov_deg, 45.0..=95.0).text("垂直 FOV (°)"));
            ui.horizontal_wrapped(|ui| {
                ui.label("画质:");
                for q in [QualityPreset::Low, QualityPreset::Balanced, QualityPreset::High] {
                    if ui.selectable_label(stereo.quality == q, q.label()).clicked() {
                        stereo.quality = q;
                    }
                }
            });

            ui.separator();
            ui.checkbox(&mut hud.show_wireframe, "Show Source & Seat Gizmos");
            ui.small(
                "WASD: 漫游 · Shift: 微调 · 方向键/右键: 环视 · F: 落座 · F10: SBS 3D · F11: 全屏 · H: HUD",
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
}
