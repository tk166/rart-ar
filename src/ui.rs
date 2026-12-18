//! `bevy_egui` 极简 HUD 控制台与座位交互提示（`PLAN25 Phase 1`）。

use std::sync::atomic::Ordering;

use bevy::prelude::*;
use bevy_egui::{egui, EguiContexts};

use crate::audio::AudioBridge;
use crate::player::PlayerState;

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
    keys: Res<ButtonInput<KeyCode>>,
    mut contexts: EguiContexts,
    mut hud: ResMut<HudState>,
    mut player: ResMut<PlayerState>,
    mut audio: NonSendMut<AudioBridge>,
) {
    if keys.just_pressed(KeyCode::KeyH) {
        hud.visible = !hud.visible;
    }

    let Ok(ctx) = contexts.ctx_mut() else {
        return;
    };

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
        egui::Area::new(egui::Id::new("seat_prompt"))
            .anchor(egui::Align2::CENTER_BOTTOM, [0.0, -28.0])
            .show(ctx, |ui| {
                egui::Frame::new()
                    .fill(egui::Color32::from_rgba_unmultiplied(14, 20, 30, 220))
                    .stroke(egui::Stroke::new(1.0, egui::Color32::from_rgb(56, 189, 248)))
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
            });
    }

    if !hud.visible {
        return;
    }

    egui::Window::new("RART AR · Phase 1")
        .default_pos([14.0, 14.0])
        .default_width(310.0)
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
                let (dev_name, dev_fs, dev_ch, peak_dbfs, max_cb_us, swaps, rebuild_err) = {
                    let s = audio.session.as_ref().unwrap();
                    let st = s.stats();
                    (
                        s.device_name().to_string(),
                        s.device_fs(),
                        s.channels(),
                        st.peak_dbfs(),
                        st.max_callback_us.load(Ordering::Relaxed),
                        st.swaps_completed.load(Ordering::Relaxed),
                        s.last_rebuild_error(),
                    )
                };
                ui.label(format!("Device: {} ({:.0} Hz, {} ch)", dev_name, dev_fs, dev_ch));
                ui.label(format!("Track: {}", audio.audio_label));

                ui.horizontal(|ui| {
                    let btn_label = if audio.playing { "Pause (Space)" } else { "Play (Space)" };
                    if ui.button(btn_label).clicked() {
                        let next = !audio.playing;
                        audio.set_playing(next);
                    }
                    if ui.button("Recenter (R)").clicked() {
                        if let Some(src) = player.pack.default_sources.first() {
                            let yaw = crate::coords::rart_facing_yaw_deg(
                                player.eye_pos_rart,
                                src.pos_rart,
                            );
                            player.yaw_rad = yaw.to_radians() as f32;
                            player.pitch_rad = 0.0;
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

                ui.label(format!(
                    "Peak: {:.1} dBFS  |  Max CB: {} µs  |  Swaps: {}",
                    peak_dbfs, max_cb_us, swaps,
                ));
                if let Some(err) = rebuild_err {
                    ui.colored_label(egui::Color32::from_rgb(251, 191, 36), err);
                }
            }

            ui.separator();
            ui.checkbox(&mut hud.show_wireframe, "Show Source & Seat Gizmos");
            ui.small("WASD: Walk · Shift: Slow · Right-Drag: Look · F: Sit/Stand · H: Hide HUD");
        });
}
