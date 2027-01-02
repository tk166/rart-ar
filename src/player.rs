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

use crate::audio::AudioBridge;
use crate::constraints::GameLayer;
use crate::coords::{
    bevy_quat_from_rart_yaw_deg, bevy_to_rart_quat, bevy_to_rart_vec3, rart_facing_yaw_deg,
    rart_to_bevy_quat, rart_to_bevy_vec3,
};
use crate::editor::{is_pointer_over_hud_layer, AssemblyEditorState};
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

/// 标记所有听音席位 3D 地标实体（发光定位盘 + 黄铜外环），用于按 `AppMode` 与当前房间统一显隐。
#[derive(Component)]
pub struct SeatMarker;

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
    /// 上一帧是否由实时在线硬件/UDP 头追驱动相机（用于无缝切回鼠标模式与视线对齐漫游）。
    pub was_hw_tracker_live: bool,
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
            was_hw_tracker_live: false,
            seat_just_changed: false,
        }
    }

    pub fn with_bundle(mut self, bundle: Arc<Bundle>) -> Self {
        self.floor_grid = Some(FloorWalkGrid::build(&bundle));
        self
    }

    /// 用已确认的 `.sabundle` 重建 `floor_grid`（返回 Renderer 或切换烘焙快照后调用）。
    pub fn set_floor_grid_from_bundle(&mut self, bundle: &Bundle) {
        self.floor_grid = Some(FloorWalkGrid::build(bundle));
    }

    /// 玩家脚底坐标 → `PlayerBody` 刚体中心在 Bevy 坐标系下的位置。
    pub fn body_pos_for_floor_rart(pos_rart: [f64; 3]) -> Vec3 {
        let floor_bevy = rart_to_bevy_vec3(pos_rart);
        floor_bevy + Vec3::Y * (CAPSULE_HALF_HEIGHT + 0.02)
    }

    /// 站立/坐姿眼高对应的相机相对 `PlayerBody` 的本地 Y 偏移。
    pub fn local_eye_y(&self, eye_height_m: f32) -> f32 {
        Self::local_eye_y_for(eye_height_m)
    }

    /// 眼高 → 相机相对 `PlayerBody` 的本地 Y 偏移。
    ///
    /// 与 [`Self::local_eye_y`] **同一公式**，但可静态调用 —— 导入新房间时需要在
    /// 不持有 `PlayerState` 不可变借用的前提下改写相机本地 Y（矮房夹紧眼高必须同时
    /// 作用到 `PlayerCamera`，否则胶囊降了、相机没降，画面仍穿进天花板）。
    #[inline]
    pub fn local_eye_y_for(eye_height_m: f32) -> f32 {
        eye_height_m - CAPSULE_HALF_HEIGHT
    }

    /// 用新的房间三角网格重建 `floor_grid`（导入新房间 / `.sabundle` 热重载后调用）。
    ///
    /// `vertices` 为 **Bevy** 空间展平的 `[x, y, z]`，`triangles` 为 `u32` 展平三角形索引。
    pub fn rebuild_floor_grid(&mut self, vertices: &[f32], triangles: &[u32]) {
        if vertices.len() >= 9 && triangles.len() >= 3 {
            self.floor_grid = Some(FloorWalkGrid::from_raw_mesh(vertices, triangles));
        } else {
            self.floor_grid = None;
        }
    }
}

/// 生成玩家胶囊体、头部节点与 Mono / SBS 3D 双目相机树。
pub fn spawn_player(commands: &mut Commands, state: &PlayerState, stereo: &StereoConfig) {
    spawn_player_with_placement(commands, state, stereo, None);
}

/// 生成玩家胶囊体与相机树；当 `override_placement` 为 `Some` 时（例如 `--import` 启动直接进 Baker），
/// 直接以 `RigidBody::Dynamic` 出生在导入房间的安全落点并应用低顶棚眼高夹紧。
pub fn spawn_player_with_placement(
    commands: &mut Commands,
    state: &PlayerState,
    stereo: &StereoConfig,
    override_placement: Option<crate::import::SafePlayerPlacement>,
) {
    let (init_floor, init_yaw_deg, init_eye_h, init_rb) = if let Some(place) = override_placement {
        (
            place.floor_rart,
            state.yaw_rad.to_degrees() as f64,
            place.eye_height_m,
            RigidBody::Dynamic,
        )
    } else if let Some(idx) = state.seated_idx {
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
            CollisionLayers::new(GameLayer::PlayerBody, GameLayer::RoomShell),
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
#[allow(dead_code)]
pub fn spawn_seat_markers(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
    pack: &RoomPack,
) {
    spawn_seat_markers_with_visibility(commands, meshes, materials, pack, true);
}

/// 生成听音席位地标并按初始模式指定可见性（Baker 启动直接隐藏，避免首帧闪烁）。
pub fn spawn_seat_markers_with_visibility(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
    pack: &RoomPack,
    initial_visible: bool,
) {
    let vis = if initial_visible {
        Visibility::Inherited
    } else {
        Visibility::Hidden
    };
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
            SeatMarker,
            Mesh3d(pad_mesh.clone()),
            MeshMaterial3d(pad_mat.clone()),
            Transform::from_translation(floor + Vec3::Y * 0.02),
            vis,
        ));
        commands.spawn((
            Name::new(format!("SeatRim_{}", seat.id)),
            SeatMarker,
            Mesh3d(ring_mesh.clone()),
            MeshMaterial3d(rim_mat.clone()),
            Transform::from_translation(floor + Vec3::Y * 0.028),
            vis,
        ));
    }
}

/// 将基础朝向（座位/漫游偏航与俯仰，RART Z-up 度数）与头追相对姿态四元数（RART Z-up）复合，
/// 返回严格对齐的 `(Bevy 相机四元数, RART 世界系头部四元数)`：`q_world = q_base * q_tracker_rel`。
pub fn compose_base_and_tracker_pose(
    base_yaw_deg: f64,
    base_pitch_deg: f64,
    tracker_rel_rart: RartQuat,
) -> (Quat, RartQuat) {
    let q_base = RartQuat::from_ypr_deg(base_yaw_deg, base_pitch_deg, 0.0);
    let q_world = q_base.mul(tracker_rel_rart.normalize()).normalize();
    (rart_to_bevy_quat(q_world), q_world)
}

/// 从 Bevy 相机四元数提取 `(yaw_rad, pitch_rad)`（YXZ 内旋分解，用于头追切回鼠标模式零跳变衔接）。
pub fn extract_yaw_pitch_from_bevy_quat(q: Quat) -> (f32, f32) {
    let (yaw, pitch, _) = q.normalize().to_euler(EulerRot::YXZ);
    (yaw, pitch.clamp(-1.45, 1.45))
}

/// 根据当前相机旋转在 XZ 水平面投影构造视线对齐的 `(forward, right)` 单位基向量（用于头追状态下 WASD 顺视线漫游）。
pub fn horizontal_walk_basis_from_camera(cam_rot: Quat, fallback_yaw_rad: f32) -> (Vec3, Vec3) {
    let f_raw = cam_rot * Vec3::NEG_Z;
    let f_xz = Vec3::new(f_raw.x, 0.0, f_raw.z);
    let forward = if f_xz.length_squared() > 1e-6 {
        f_xz.normalize()
    } else {
        Quat::from_rotation_y(fallback_yaw_rad) * Vec3::NEG_Z
    };
    let right = forward.cross(Vec3::Y).normalize_or(Vec3::X);
    (forward, right)
}

/// 鼠标左/右键拖拽环视 + 方向键调整偏航/俯仰（`Left/Right` 调 Yaw，`Up/Down` 调 Pitch）+ `R` 键归零；
/// 当外置 IMU / OpenTrack UDP / JSONL 头追在线输出新鲜位姿时，直接从 `SpatialSession` 读取最新头姿驱动 3D 相机；
/// 若头追断流或等待超时则自动回退鼠标控制绝不锁死画面；切回鼠标模式时自动继承当前相机 `(yaw, pitch)` 实现零跳变。
#[allow(clippy::too_many_arguments)]
pub fn player_look_system(
    time: Res<Time>,
    mode: Res<State<crate::ui::AppMode>>,
    mouse_btn: Res<ButtonInput<MouseButton>>,
    mouse_motion: Res<AccumulatedMouseMotion>,
    keys: Res<ButtonInput<KeyCode>>,
    mut contexts: EguiContexts,
    mut state: ResMut<PlayerState>,
    editor: Res<AssemblyEditorState>,
    painter: Res<crate::face_select::FacePainterState>,
    elements: Res<crate::acoustic_elements::AcousticElementState>,
    audio: NonSend<AudioBridge>,
    mut q_cam: Query<&mut Transform, With<PlayerCamera>>,
) {
    let (egui_over_or_wants_ptr, egui_using_ptr, egui_wants_kb, pointer_over_hud) = contexts
        .ctx_mut()
        .map(|c| {
            (
                c.is_pointer_over_egui() || c.egui_wants_pointer_input(),
                c.egui_is_using_pointer(),
                c.egui_wants_keyboard_input(),
                is_pointer_over_hud_layer(c),
            )
        })
        .unwrap_or((false, false, false, false));

    // Baker 离线构建模式下绝不允许硬件头追接管相机视角；仅 Renderer 允许实时硬件头追。
    let in_renderer = *mode.get() == crate::ui::AppMode::Renderer;
    let hw_active = in_renderer && audio.is_hardware_tracker_active();
    let hw_live = in_renderer && audio.is_hardware_tracker_live();

    // 若刚从在线头追切换回鼠标模式（或头追断流回退），立即继承当前相机 (yaw, pitch) 避免视角突跳
    if state.was_hw_tracker_live && !hw_live {
        if let Ok(cam_tf) = q_cam.single() {
            let (y, p) = extract_yaw_pitch_from_bevy_quat(cam_tf.rotation);
            state.yaw_rad = y;
            state.pitch_rad = p;
        }
    }
    state.was_hw_tracker_live = hw_live;

    if editor.enabled || painter.enabled || elements.armed {
        // 装配模式 / 面材质画师模式 / 声学构件放置武装态：左键留给 3D Gizmo、拾取、面选择与构件放置，
        // 仅右键在 3D 视口内拖拽旋转镜头 —— 保证「放置构件」的点击绝不会顺带甩动相机
        let rmb_pressed = mouse_btn.pressed(MouseButton::Right);
        let rmb_just_pressed = mouse_btn.just_pressed(MouseButton::Right);
        if rmb_just_pressed && !pointer_over_hud && !editor.gizmo_pointer_captured {
            state.look_drag_active = true;
        }
        if !rmb_pressed || editor.gizmo_dragging {
            state.look_drag_active = false;
        }
    } else {
        let any_look_pressed =
            mouse_btn.pressed(MouseButton::Left) || mouse_btn.pressed(MouseButton::Right);
        let any_look_just_pressed =
            mouse_btn.just_pressed(MouseButton::Left) || mouse_btn.just_pressed(MouseButton::Right);

        // 听音模式：左/右键均可环视，但仅当按下瞬时指针不在 HUD/egui 区域内时开启
        if any_look_just_pressed && !egui_over_or_wants_ptr {
            state.look_drag_active = true;
        }
        if !any_look_pressed || egui_using_ptr {
            state.look_drag_active = false;
        }
    }

    if state.look_drag_active {
        let delta = mouse_motion.delta;
        if delta.length_squared() > 0.0 {
            let sens = 0.0036;
            state.yaw_rad -= delta.x * sens;
            if !hw_live {
                state.pitch_rad = (state.pitch_rad - delta.y * sens).clamp(-1.45, 1.45);
            }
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
        if !hw_live {
            if keys.pressed(KeyCode::ArrowUp) {
                state.pitch_rad = (state.pitch_rad + pitch_speed * dt).clamp(-1.45, 1.45);
            }
            if keys.pressed(KeyCode::ArrowDown) {
                state.pitch_rad = (state.pitch_rad - pitch_speed * dt).clamp(-1.45, 1.45);
            }
        }

        if keys.just_pressed(KeyCode::KeyR) {
            if let Some(target) = audio
                .placements_centroid_rart()
                .or_else(|| crate::room_pack::sources_centroid_rart(&state.pack.default_sources))
            {
                let yaw = rart_facing_yaw_deg(state.eye_pos_rart, target);
                state.yaw_rad = yaw.to_radians() as f32;
                state.pitch_rad = 0.0;
            }
            if hw_active {
                audio.set_tracker_reference_yaw_deg(state.yaw_rad.to_degrees() as f64);
                audio.recenter_tracker();
            }
        }
    }

    if let Ok(mut cam_tf) = q_cam.single_mut() {
        if hw_live {
            if let Some(session) = audio.session.as_ref() {
                // `TrackerProcessor` 已将 `reference_yaw_deg`（与 `state.yaw_rad` 同步）叠加到输出世界四元数，
                // 与音频回调线程消费的完全同一份 `AtomicPose` 严格一致。
                let q_world = session.latest_pose().q.normalize();
                let (cam_q, rart_q) = compose_base_and_tracker_pose(0.0, 0.0, q_world);
                cam_tf.rotation = cam_q;
                state.head_quat_rart = rart_q;
                return;
            }
        }
        let q = Quat::from_rotation_y(state.yaw_rad) * Quat::from_rotation_x(state.pitch_rad);
        cam_tf.rotation = q;
        state.head_quat_rart = bevy_to_rart_quat(q);
    }
}

/// 检测最近座位、处理 `F` 键 / UI 触发的平滑落座与起身、以及 `WASD` 胶囊体移动。
///
/// - **`AppMode::Baker`**：纯自由漫游（`RigidBody::Dynamic`），屏蔽一切幽灵 CR4 座位吸附与 `F` 落座；
/// - **`AppMode::Renderer`**：完整听音室漫游与座位交互（仅在原始 `RoomPack` 下启用座位）。
#[allow(clippy::too_many_arguments)]
pub fn player_move_and_seat_system(
    mut commands: Commands,
    time: Res<Time>,
    mode: Res<State<crate::ui::AppMode>>,
    active_world: Option<Res<crate::ActiveWorldKind>>,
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

    let in_baker = *mode.get() == crate::ui::AppMode::Baker;
    let seats_enabled = !in_baker
        && active_world
            .as_ref()
            .map(|w| w.is_startup_room_pack)
            .unwrap_or(true);

    // Baker 模式或自定义烘焙房：强制自由漫游，绝不允许 F 键或 UI 落座到幽灵 CR4 座位
    if !seats_enabled {
        state.nearest_seat = None;
        state.pending_seat_cmd = None;
        state.seat_just_changed = false;
        if state.seated_idx.is_some() || state.transition.is_some() {
            state.seated_idx = None;
            state.transition = None;
            commands.entity(body_entity).insert(RigidBody::Dynamic);
        }
    } else {
        // 1. 计算距最近座位的水平距离
        let mut best_seat: Option<(usize, f32)> = None;
        for (idx, seat) in state.pack.seats.iter().enumerate() {
            let seat_bevy = rart_to_bevy_vec3(seat.pos_rart);
            let horiz = Vec2::new(
                body_tf.translation.x - seat_bevy.x,
                body_tf.translation.z - seat_bevy.z,
            )
            .length();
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
        if seat_action.is_none()
            && state.seated_idx.is_some()
            && state.transition.is_none()
            && wasd_pressed
        {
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
        // 4. 自由漫游 WASD 水平速度控制（头追在线时按当前视线 XZ 方向前进，保留物理引擎重力分量 y）
        let mut dir = Vec3::ZERO;
        let (forward, right) = if state.was_hw_tracker_live {
            horizontal_walk_basis_from_camera(cam_tf.rotation, state.yaw_rad)
        } else {
            (
                Quat::from_rotation_y(state.yaw_rad) * Vec3::NEG_Z,
                Quat::from_rotation_y(state.yaw_rad) * Vec3::X,
            )
        };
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn head_tracker_base_and_relative_pose_composition_preserves_alignment() {
        // 1) 座位朝向 180°（面向 CR4 舞台 -X），头追相对零位 → 相机应面向 Bevy +Z
        let (cam_q0, rart_q0) = compose_base_and_tracker_pose(180.0, 0.0, RartQuat::IDENTITY);
        let fwd_bevy0 = (cam_q0 * Vec3::NEG_Z).normalize();
        assert!(
            (fwd_bevy0 - Vec3::Z).length() < 1e-5,
            "180° 基础偏航 + 零相对姿态应面向 Bevy +Z，实测 {fwd_bevy0:?}"
        );
        let (y0, p0, r0) = rart_q0.to_ypr_deg();
        assert!((y0.abs() - 180.0).abs() < 1e-4 && p0.abs() < 1e-4 && r0.abs() < 1e-4);

        // 2) 基础偏航 180° + 相对左转 +30° → 世界偏航 210° (-150°)，且相机视线转向左侧
        let q_rel_left = RartQuat::from_ypr_deg(30.0, 0.0, 0.0);
        let (cam_ql, rart_ql) = compose_base_and_tracker_pose(180.0, 0.0, q_rel_left);
        let expected_q = RartQuat::from_ypr_deg(210.0, 0.0, 0.0);
        let dot = (rart_ql.w * expected_q.w
            + rart_ql.x * expected_q.x
            + rart_ql.y * expected_q.y
            + rart_ql.z * expected_q.z)
            .abs();
        assert!(dot > 0.999999, "180° + 30° 复合姿态误差过大: dot={dot}");
        assert!((bevy_to_rart_quat(cam_ql).w.abs() - rart_ql.w.abs()).abs() < 1e-5);

        // 3) 相对低头 +20° → Bevy 相机视线向下 (-Y)
        let q_rel_nod = RartQuat::from_ypr_deg(0.0, 20.0, 0.0);
        let (cam_nod, _) = compose_base_and_tracker_pose(180.0, 0.0, q_rel_nod);
        let fwd_nod = (cam_nod * Vec3::NEG_Z).normalize();
        assert!(
            fwd_nod.y < -0.33 && fwd_nod.y > -0.35,
            "低头 +20° 相机视线应朝下 (-Y)，实测 {fwd_nod:?}"
        );

        // 4) 任意三轴复合往返严格同态
        let q_rel_3d = RartQuat::from_ypr_deg(25.0, -12.0, 8.0);
        let (cam_3d, rart_3d) = compose_base_and_tracker_pose(151.0, 0.0, q_rel_3d);
        let back = bevy_to_rart_quat(cam_3d);
        let dot3 =
            (rart_3d.w * back.w + rart_3d.x * back.x + rart_3d.y * back.y + rart_3d.z * back.z)
                .abs();
        assert!(dot3 > 0.99999, "三轴复合四元数 Bevy↔RART 往返不一致: dot={dot3}");

        // 5) 切回鼠标模式提取 (yaw, pitch) 零跳变 + 视线对齐 WASD 水平基向量校验
        let q_cam = Quat::from_rotation_y(0.75) * Quat::from_rotation_x(-0.22);
        let (ey, ep) = extract_yaw_pitch_from_bevy_quat(q_cam);
        assert!((ey - 0.75).abs() < 1e-5 && (ep - (-0.22)).abs() < 1e-5);
        let (fwd, rgt) = horizontal_walk_basis_from_camera(q_cam, 0.0);
        assert!(fwd.y.abs() < 1e-6 && rgt.y.abs() < 1e-6);
        assert!((fwd.dot(rgt)).abs() < 1e-5);
        let expected_fwd = (Quat::from_rotation_y(0.75) * Vec3::NEG_Z).normalize();
        assert!((fwd - expected_fwd).length() < 1e-5);
    }
}
