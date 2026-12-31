//! 第一人称 `Avian3D` 胶囊体漫游控制器与座位交互系统（`PLAN25 §5.3`）。
//!
//! - `W / A / S / D`：按当前水平朝向移动（`Shift` 慢速微调），通过 `Avian3D` 胶囊体防穿墙；
//! - 鼠标左键/右键拖拽：自由环视（同步驱动相机与 `rart-spatial` 双耳 HRTF，HUD 上按下不穿透）；
//! - `F` 键：靠近任意 `SeatSpec` 座位时 0.35 s 平滑落座（眼高 1.65 m → 1.15 m、锁定重力、面向舞台），
//!   再按 `F` 或移动 `WASD` 平滑起身；
//! - `R` 键：快速归零朝向主声源方向。

use std::sync::Arc;

use avian3d::prelude::*;
use bevy::camera::{CameraOutputMode, Exposure};
use bevy::core_pipeline::tonemapping::{DebandDither, Tonemapping};
use bevy::input::mouse::AccumulatedMouseMotion;
use bevy::prelude::*;
use bevy_egui::EguiContexts;
use rart_core::bundle::Bundle;
use rart_core::pose::math::Quat as RartQuat;

use crate::coords::{
    bevy_quat_from_rart_yaw_deg, bevy_to_rart_quat, bevy_to_rart_vec3, rart_facing_yaw_deg,
    rart_to_bevy_vec3,
};
use crate::lighting::interior_fog;
use crate::room_pack::{FloorWalkGrid, RoomPack};
use crate::stereo::{
    LeftEyeCamera, MonoCamera, OffAxisProjection, RightEyeCamera, Scene3dCamera, StereoConfig,
};

/// 胶囊体物理参数（站立总高 `1.09 + 2 × 0.28 = 1.65 m`）。
pub const CAPSULE_RADIUS: f32 = 0.28;
pub const CAPSULE_LENGTH: f32 = 1.09;
pub const CAPSULE_HALF_HEIGHT: f32 = CAPSULE_LENGTH * 0.5 + CAPSULE_RADIUS; // 0.825 m

#[derive(Component)]
pub struct PlayerBody;

#[derive(Component)]
pub struct PlayerCamera;

#[derive(Component)]
pub struct SeatVisual;

#[derive(Debug, Clone)]
pub struct SeatTransition {
    pub start_pos: Vec3,
    pub target_pos: Vec3,
    pub start_eye_local_y: f32,
    pub target_eye_local_y: f32,
    pub start_yaw: f32,
    pub target_yaw: f32,
    pub elapsed: f32,
    pub duration: f32,
}

/// 玩家实时状态（供 `audio.rs` 和 `ui.rs` 共享只读/控制）。
#[derive(Resource)]
pub struct PlayerState {
    /// 水平朝向角（弧度，绕 Bevy `+Y` 左转 = RART `+yaw`）。
    pub yaw_rad: f32,
    /// 俯仰角（弧度，Bevy `+X` 向上为正；RART `+pitch` 向下为正）。
    pub pitch_rad: f32,
    pub eye_standing_m: f32,
    pub eye_seated_m: f32,
    pub current_eye_height_m: f32,
    /// 当前是否落座于某个 `RoomPack.seats[idx]`。
    pub seated_idx: Option<usize>,
    /// 靠近且可按 `F` 落座的最近座位 `(idx, 水平距离 m)`。
    pub nearest_seat: Option<(usize, f32)>,
    /// 正在执行的 0.35 s 落座/起身插值。
    pub transition: Option<SeatTransition>,
    /// 待从 UI 触发的落座/起身指令（`Some(Some(i))` = 坐到座位 i，`Some(None)` = 起身）。
    pub pending_seat_cmd: Option<Option<usize>>,
    /// 当前听者眼睛在 RART 世界系下的坐标（米）。
    pub eye_pos_rart: [f64; 3],
    /// 当前头部/相机在 RART 世界系下的姿态四元数（Z-up）。
    pub head_quat_rart: RartQuat,
    /// 房间包元数据（用于座位与初始出生点查询）。
    pub pack: RoomPack,
    /// 预构建的 2D 台阶/障碍空间索引（用于侧楼梯/看台 O(1) 抬升及薄墙/净空校验）。
    floor_grid: Option<FloorWalkGrid>,
    /// 锁存“本次鼠标拖拽是否从 3D 视口内发起”，避免点击/拖拽 HUD 非控件区域穿透旋转镜头。
    pub look_drag_active: bool,
    /// 标记是否刚完成一次落座/起身（提示音频层立即触发声学更新）。
    pub seat_just_changed: bool,
}

impl PlayerState {
    pub fn from_pack(pack: RoomPack) -> Self {
        let eye_standing_m = pack.eye_height_standing_m as f32;
        let eye_seated_m = pack.eye_height_seated_m as f32;
        // 与 rart-showcase 一致：若房间配置了听音座位，默认落座于皇帝位 (MP1)，按 WASD 或 F 立即起身漫游
        let (seated_idx, init_floor, init_yaw_deg, init_eye_h) = if let Some(s0) = pack.seats.first() {
            (Some(0), s0.pos_rart, s0.facing_yaw_deg, eye_seated_m)
        } else {
            (None, pack.default_spawn.pos_rart, pack.default_spawn.yaw_deg, eye_standing_m)
        };
        let yaw_rad = init_yaw_deg.to_radians() as f32;
        let eye_pos_rart = [
            init_floor[0],
            init_floor[1],
            init_floor[2] + init_eye_h as f64,
        ];
        let head_quat_rart = RartQuat::from_ypr_deg(init_yaw_deg, 0.0, 0.0);
        Self {
            yaw_rad,
            pitch_rad: 0.0,
            eye_standing_m,
            eye_seated_m,
            current_eye_height_m: init_eye_h,
            seated_idx,
            nearest_seat: None,
            transition: None,
            pending_seat_cmd: None,
            eye_pos_rart,
            head_quat_rart,
            pack,
            floor_grid: None,
            look_drag_active: false,
            seat_just_changed: false,
        }
    }

    pub fn with_bundle(mut self, bundle: Arc<Bundle>) -> Self {
        self.floor_grid = Some(FloorWalkGrid::build(&bundle));
        self
    }

    /// 玩家脚底坐标 → `PlayerBody` 刚体中心在 Bevy 坐标系下的位置。
    pub fn body_pos_for_floor_rart(pos_rart: [f64; 3]) -> Vec3 {
        let floor_bevy = rart_to_bevy_vec3(pos_rart);
        floor_bevy + Vec3::Y * (CAPSULE_HALF_HEIGHT + 0.02)
    }

    /// 站立/坐姿眼高对应的相机相对 `PlayerBody` 的本地 Y 偏移。
    pub fn local_eye_y(&self, eye_height_m: f32) -> f32 {
        eye_height_m - CAPSULE_HALF_HEIGHT
    }
}

/// 生成玩家胶囊体、头部节点与 Mono / SBS 3D 双目相机树。
pub fn spawn_player(commands: &mut Commands, state: &PlayerState, stereo: &StereoConfig) {
    let (init_floor, init_yaw_deg, init_eye_h, init_rb) = if let Some(idx) = state.seated_idx {
        if let Some(s) = state.pack.seats.get(idx) {
            (s.pos_rart, s.facing_yaw_deg, state.eye_seated_m, RigidBody::Kinematic)
        } else {
            (state.pack.default_spawn.pos_rart, state.pack.default_spawn.yaw_deg, state.eye_standing_m, RigidBody::Dynamic)
        }
    } else {
        (state.pack.default_spawn.pos_rart, state.pack.default_spawn.yaw_deg, state.eye_standing_m, RigidBody::Dynamic)
    };
    let body_pos = PlayerState::body_pos_for_floor_rart(init_floor);
    let cam_rot = bevy_quat_from_rart_yaw_deg(init_yaw_deg);
    let cam_local_y = state.local_eye_y(init_eye_h);
    let is_sbs = stereo.mode.is_sbs();
    let half_ipd = (stereo.ipd_mm * 0.001) * 0.5;
    let msaa = stereo.quality.msaa();
    let fog = interior_fog(&state.pack);
    // 室内音乐厅物理曝光（EV100=7.5，避免 Bevy 默认 BLENDER EV9.7 将室内压暗 2+ 档）
    let indoor_exposure = Exposure { ev100: 7.5 };

    commands
        .spawn((
            Name::new("PlayerBody"),
            PlayerBody,
            Transform::from_translation(body_pos),
            Visibility::default(),
            init_rb,
            Collider::capsule(CAPSULE_RADIUS, CAPSULE_LENGTH),
            LockedAxes::ROTATION_LOCKED,
            LinearDamping(10.0),
            Friction::new(0.0),
            Restitution::new(0.0),
        ))
        .with_children(|parent| {
            // 头部旋转锚点：Mono 与左右眼双目相机同挂于此，严格同步旋转与落座眼高插值
            parent
                .spawn((
                    Name::new("PlayerHead"),
                    PlayerCamera,
                    Transform::from_xyz(0.0, cam_local_y, 0.0).with_rotation(cam_rot),
                    Visibility::default(),
                ))
                .with_children(|head| {
                    // 1. 单屏 2D 相机
                    head.spawn((
                        Name::new("MonoCamera"),
                        MonoCamera,
                        Scene3dCamera,
                        Camera3d::default(),
                        Camera {
                            order: 0,
                            is_active: !is_sbs,
                            ..default()
                        },
                        Projection::Perspective(PerspectiveProjection {
                            fov: stereo.fov_deg.to_radians(),
                            near: 0.05,
                            far: 200.0,
                            ..default()
                        }),
                        indoor_exposure,
                        Tonemapping::AcesFitted,
                        DebandDither::Enabled,
                        fog.clone(),
                        msaa,
                    ));

                    // 2. SBS 3D 左眼相机（左半视口 + 全帧清屏）
                    head.spawn((
                        Name::new("LeftEyeCamera"),
                        LeftEyeCamera,
                        Scene3dCamera,
                        Camera3d::default(),
                        Camera {
                            order: 0,
                            is_active: is_sbs,
                            output_mode: CameraOutputMode::Write {
                                blend_state: None,
                                clear_color: ClearColorConfig::Default,
                            },
                            clear_color: ClearColorConfig::Default,
                            ..default()
                        },
                        Projection::custom(OffAxisProjection::new(
                            -half_ipd,
                            stereo.fov_deg,
                            stereo.focus_dist_m,
                            1.0,
                        )),
                        Transform::from_xyz(-half_ipd, 0.0, 0.0),
                        indoor_exposure,
                        Tonemapping::AcesFitted,
                        DebandDither::Enabled,
                        fog.clone(),
                        msaa,
                    ));

                    // 3. SBS 3D 右眼相机（右半视口：自身离屏缓冲正常清屏，向交换链输出时不清屏避免抹掉左眼画面）
                    head.spawn((
                        Name::new("RightEyeCamera"),
                        RightEyeCamera,
                        Scene3dCamera,
                        Camera3d::default(),
                        Camera {
                            order: 1,
                            is_active: is_sbs,
                            output_mode: CameraOutputMode::Write {
                                blend_state: None,
                                clear_color: ClearColorConfig::None,
                            },
                            clear_color: ClearColorConfig::Default,
                            ..default()
                        },
                        Projection::custom(OffAxisProjection::new(
                            half_ipd,
                            stereo.fov_deg,
                            stereo.focus_dist_m,
                            1.0,
                        )),
                        Transform::from_xyz(half_ipd, 0.0, 0.0),
                        indoor_exposure,
                        Tonemapping::AcesFitted,
                        DebandDither::Enabled,
                        fog,
                        msaa,
                    ));
                });
        });
}

/// 在场景中生成精制听音席位地标（拉丝黄铜外环 + 柔光定位盘）。
pub fn spawn_seat_markers(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
    pack: &RoomPack,
) {
    let pad_mesh = meshes.add(Cylinder::new(0.28, 0.028));
    let ring_mesh = meshes.add(Torus::new(0.32, 0.022));
    let pad_mat = materials.add(StandardMaterial {
        base_color: Color::srgba(0.14, 0.70, 0.84, 0.90),
        emissive: LinearRgba::rgb(0.06, 0.34, 0.44),
        perceptual_roughness: 0.35,
        metallic: 0.25,
        ..default()
    });
    let rim_mat = materials.add(StandardMaterial {
        base_color: Color::srgb(0.84, 0.66, 0.36),
        metallic: 0.82,
        perceptual_roughness: 0.28,
        ..default()
    });
    for seat in &pack.seats {
        let floor = rart_to_bevy_vec3(seat.pos_rart);
        commands.spawn((
            Name::new(format!("Seat_{}", seat.id)),
            SeatVisual,
            Mesh3d(pad_mesh.clone()),
            MeshMaterial3d(pad_mat.clone()),
            Transform::from_translation(floor + Vec3::Y * 0.02),
        ));
        commands.spawn((
            Name::new(format!("SeatRim_{}", seat.id)),
            Mesh3d(ring_mesh.clone()),
            MeshMaterial3d(rim_mat.clone()),
            Transform::from_translation(floor + Vec3::Y * 0.028),
        ));
    }
}

/// 鼠标左/右键拖拽环视 + 方向键调整偏航/俯仰（`Left/Right` 调 Yaw，`Up/Down` 调 Pitch）+ `R` 键归零。
pub fn player_look_system(
    time: Res<Time>,
    mouse_btn: Res<ButtonInput<MouseButton>>,
    mouse_motion: Res<AccumulatedMouseMotion>,
    keys: Res<ButtonInput<KeyCode>>,
    mut contexts: EguiContexts,
    mut state: ResMut<PlayerState>,
    mut q_cam: Query<&mut Transform, With<PlayerCamera>>,
) {
    let (egui_over_or_wants_ptr, egui_using_ptr, egui_wants_kb) = contexts
        .ctx_mut()
        .map(|c| {
            (
                c.is_pointer_over_egui() || c.egui_wants_pointer_input(),
                c.egui_is_using_pointer(),
                c.egui_wants_keyboard_input(),
            )
        })
        .unwrap_or((false, false, false));

    let any_look_pressed =
        mouse_btn.pressed(MouseButton::Left) || mouse_btn.pressed(MouseButton::Right);
    let any_look_just_pressed =
        mouse_btn.just_pressed(MouseButton::Left) || mouse_btn.just_pressed(MouseButton::Right);

    // 仅当按下瞬时指针不在 HUD/egui 区域内时才开启本次视角拖拽，防止点击/拖过 HUD 空白区穿透旋转 3D 镜头
    if any_look_just_pressed && !egui_over_or_wants_ptr {
        state.look_drag_active = true;
    }
    if !any_look_pressed || egui_using_ptr {
        state.look_drag_active = false;
    }

    if state.look_drag_active {
        let delta = mouse_motion.delta;
        if delta.length_squared() > 0.0 {
            let sens = 0.0036;
            state.yaw_rad -= delta.x * sens;
            state.pitch_rad = (state.pitch_rad - delta.y * sens).clamp(-1.45, 1.45);
        }
    }

    if !egui_wants_kb {
        let dt = time.delta_secs();
        let slow = keys.pressed(KeyCode::ShiftLeft) || keys.pressed(KeyCode::ShiftRight);
        let yaw_speed = if slow { 0.55 } else { 1.65 }; // rad/s (~95 deg/s)
        let pitch_speed = if slow { 0.45 } else { 1.25 }; // rad/s (~72 deg/s)
        if keys.pressed(KeyCode::ArrowLeft) {
            state.yaw_rad += yaw_speed * dt;
        }
        if keys.pressed(KeyCode::ArrowRight) {
            state.yaw_rad -= yaw_speed * dt;
        }
        if keys.pressed(KeyCode::ArrowUp) {
            state.pitch_rad = (state.pitch_rad + pitch_speed * dt).clamp(-1.45, 1.45);
        }
        if keys.pressed(KeyCode::ArrowDown) {
            state.pitch_rad = (state.pitch_rad - pitch_speed * dt).clamp(-1.45, 1.45);
        }

        if keys.just_pressed(KeyCode::KeyR) {
            if let Some(target) = crate::room_pack::sources_centroid_rart(&state.pack.default_sources) {
                let yaw = rart_facing_yaw_deg(state.eye_pos_rart, target);
                state.yaw_rad = yaw.to_radians() as f32;
                state.pitch_rad = 0.0;
            }
        }
    }

    if let Ok(mut cam_tf) = q_cam.single_mut() {
        let q = Quat::from_rotation_y(state.yaw_rad) * Quat::from_rotation_x(state.pitch_rad);
        cam_tf.rotation = q;
        state.head_quat_rart = bevy_to_rart_quat(q);
    }
}

/// 检测最近座位、处理 `F` 键 / UI 触发的平滑落座与起身、以及 `WASD` 胶囊体移动。
pub fn player_move_and_seat_system(
    mut commands: Commands,
    time: Res<Time>,
    keys: Res<ButtonInput<KeyCode>>,
    mut contexts: EguiContexts,
    mut state: ResMut<PlayerState>,
    mut q_body: Query<(Entity, &mut Transform, &mut LinearVelocity), With<PlayerBody>>,
    mut q_cam: Query<&mut Transform, (With<PlayerCamera>, Without<PlayerBody>)>,
) {
    let Ok((body_entity, mut body_tf, mut linvel)) = q_body.single_mut() else {
        return;
    };
    let Ok(mut cam_tf) = q_cam.single_mut() else {
        return;
    };

    let egui_kb = contexts
        .ctx_mut()
        .map(|c| c.egui_wants_keyboard_input())
        .unwrap_or(false);

    // 1. 计算距最近座位的水平距离
    let mut best_seat: Option<(usize, f32)> = None;
    for (idx, seat) in state.pack.seats.iter().enumerate() {
        let seat_bevy = rart_to_bevy_vec3(seat.pos_rart);
        let horiz = Vec2::new(body_tf.translation.x - seat_bevy.x, body_tf.translation.z - seat_bevy.z).length();
        if horiz <= 2.4 && best_seat.map_or(true, |(_, d)| horiz < d) {
            best_seat = Some((idx, horiz));
        }
    }
    state.nearest_seat = best_seat;
    state.seat_just_changed = false;

    // 2. 处理座位切换请求（按 F 或 UI 点击）
    let mut seat_action: Option<Option<usize>> = state.pending_seat_cmd.take();
    if seat_action.is_none() && !egui_kb && keys.just_pressed(KeyCode::KeyF) {
        if state.seated_idx.is_some() {
            seat_action = Some(None); // 起身
        } else if let Some((idx, _)) = state.nearest_seat {
            seat_action = Some(Some(idx)); // 落座
        }
    }

    // 若已落座时用户按了 WASD，自动起身恢复漫游
    let wasd_pressed = !egui_kb
        && (keys.pressed(KeyCode::KeyW)
            || keys.pressed(KeyCode::KeyS)
            || keys.pressed(KeyCode::KeyA)
            || keys.pressed(KeyCode::KeyD));
    if seat_action.is_none() && state.seated_idx.is_some() && state.transition.is_none() && wasd_pressed {
        seat_action = Some(None);
    }

    if let Some(target) = seat_action {
        match target {
            Some(idx) => {
                if let Some(seat) = state.pack.seats.get(idx) {
                    let target_pos = PlayerState::body_pos_for_floor_rart(seat.pos_rart);
                    let target_eye_y = state.local_eye_y(state.eye_seated_m);
                    let target_yaw = seat.facing_yaw_deg.to_radians() as f32;
                    commands.entity(body_entity).insert(RigidBody::Kinematic);
                    linvel.0 = Vec3::ZERO;
                    state.seated_idx = Some(idx);
                    state.transition = Some(SeatTransition {
                        start_pos: body_tf.translation,
                        target_pos,
                        start_eye_local_y: cam_tf.translation.y,
                        target_eye_local_y: target_eye_y,
                        start_yaw: state.yaw_rad,
                        target_yaw,
                        elapsed: 0.0,
                        duration: 0.35,
                    });
                    state.seat_just_changed = true;
                }
            }
            None => {
                let target_eye_y = state.local_eye_y(state.eye_standing_m);
                commands.entity(body_entity).insert(RigidBody::Dynamic);
                linvel.0 = Vec3::ZERO;
                state.seated_idx = None;
                state.transition = Some(SeatTransition {
                    start_pos: body_tf.translation,
                    target_pos: body_tf.translation + Vec3::Y * 0.05,
                    start_eye_local_y: cam_tf.translation.y,
                    target_eye_local_y: target_eye_y,
                    start_yaw: state.yaw_rad,
                    target_yaw: state.yaw_rad,
                    elapsed: 0.0,
                    duration: 0.25,
                });
                state.seat_just_changed = true;
            }
        }
    }

    // 3. 推进平滑落座/起身插值
    if let Some(mut tr) = state.transition.take() {
        tr.elapsed += time.delta_secs();
        let u = (tr.elapsed / tr.duration.max(0.01)).clamp(0.0, 1.0);
        // Smoothstep 缓动
        let s = u * u * (3.0 - 2.0 * u);
        body_tf.translation = tr.start_pos.lerp(tr.target_pos, s);
        cam_tf.translation.y = tr.start_eye_local_y + (tr.target_eye_local_y - tr.start_eye_local_y) * s;
        // 仅在落座时平滑转向舞台
        if state.seated_idx.is_some() {
            let diff = wrap_pi(tr.target_yaw - tr.start_yaw);
            state.yaw_rad = tr.start_yaw + diff * s;
        }
        state.current_eye_height_m = cam_tf.translation.y + CAPSULE_HALF_HEIGHT;
        if u < 1.0 {
            state.transition = Some(tr);
        }
    } else if state.seated_idx.is_none() && !egui_kb {
        // 4. 自由漫游 WASD 水平速度控制（保留物理引擎重力分量 y）
        let mut dir = Vec3::ZERO;
        let forward = Quat::from_rotation_y(state.yaw_rad) * Vec3::NEG_Z;
        let right = Quat::from_rotation_y(state.yaw_rad) * Vec3::X;
        if keys.pressed(KeyCode::KeyW) {
            dir += forward;
        }
        if keys.pressed(KeyCode::KeyS) {
            dir -= forward;
        }
        if keys.pressed(KeyCode::KeyD) {
            dir += right;
        }
        if keys.pressed(KeyCode::KeyA) {
            dir -= right;
        }
        let speed = if keys.pressed(KeyCode::ShiftLeft) || keys.pressed(KeyCode::ShiftRight) {
            1.15
        } else {
            3.2
        };
        if dir.length_squared() > 1e-6 {
            let dir_n = dir.normalize();
            let v = dir_n * speed;
            linvel.x = v.x;
            linvel.z = v.z;

            // 平滑台阶爬升辅助（使用预构建 FloorWalkGrid O(1) 查询，并校验薄墙阻挡与上方站立净空）
            if let Some(grid) = state.floor_grid.as_ref() {
                let foot_bevy = body_tf.translation - Vec3::Y * CAPSULE_HALF_HEIGHT;
                let foot_rart = bevy_to_rart_vec3(foot_bevy);
                let ahead_bevy = foot_bevy + dir_n * 0.38;
                let ahead_rart = bevy_to_rart_vec3(ahead_bevy);
                if let Some(ahead_z) = grid.floor_z_below(ahead_rart[0], ahead_rart[1], foot_rart[2] + 0.45) {
                    let step_up = (ahead_z - foot_rart[2]) as f32;
                    let required_headroom = (CAPSULE_HALF_HEIGHT * 2.0 + 0.05) as f64;
                    if step_up > 0.03
                        && step_up <= 0.42
                        && grid.has_headroom(ahead_rart[0], ahead_rart[1], ahead_z, required_headroom)
                        && !grid.has_vertical_blocker(
                            [foot_rart[0], foot_rart[1]],
                            [ahead_rart[0], ahead_rart[1]],
                            ahead_z + 0.08,
                            ahead_z + required_headroom,
                        )
                    {
                        let target_body_y = ahead_z as f32 + CAPSULE_HALF_HEIGHT + 0.03;
                        let blend = (time.delta_secs() * 14.0).min(1.0);
                        body_tf.translation.y += (target_body_y - body_tf.translation.y) * blend;
                        if linvel.y < 0.0 {
                            linvel.y = 0.0;
                        }
                    }
                }
            }
        } else {
            linvel.x *= 0.75;
            linvel.z *= 0.75;
        }
    }

    // 5. 同步当前眼睛世界坐标到 RART Z-up 供音频与 UI 使用
    let eye_bevy = body_tf.translation + Vec3::Y * cam_tf.translation.y;
    state.eye_pos_rart = bevy_to_rart_vec3(eye_bevy);
}

fn wrap_pi(mut a: f32) -> f32 {
    while a > std::f32::consts::PI {
        a -= std::f32::consts::TAU;
    }
    while a < -std::f32::consts::PI {
        a += std::f32::consts::TAU;
    }
    a
}
