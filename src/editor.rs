//! Phase 2B 装配编辑模式：3D `transform-gizmo-egui` 交互、解析 Ray-OBB 拾取、表面吸附与 ITU 角度参考弧。

use std::time::{Duration, Instant};

use avian3d::prelude::*;
use bevy::prelude::*;
use bevy::window::PrimaryWindow;
use bevy_egui::{egui, EguiContexts};
use transform_gizmo_egui::{
    Gizmo as TgGizmo, GizmoConfig as TgGizmoConfig, GizmoExt, GizmoMode, GizmoOrientation,
    GizmoResult, GizmoVisuals,
};

use crate::audio::AudioBridge;
use crate::constraints::{constrain_rig_to_room, snap_rig_to_ray_hit, GameLayer};
use crate::coords::rart_to_bevy_vec3;
use crate::rigs::{
    apply_local_rotation_to_rig, apply_world_translation_to_rig, evaluate_rig_kinematics,
    mirror_rig_across_stage, MountAssembly,
};
use crate::stereo::Scene3dCamera;

/// 3D Gizmo 操作模式（平移 / 旋转）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EditorGizmoMode {
    #[default]
    Translate,
    Rotate,
}

impl EditorGizmoMode {
    pub fn label(self, is_zh: bool) -> &'static str {
        match (self, is_zh) {
            (Self::Translate, false) => "Translate · World XYZ (G/1)",
            (Self::Rotate, false) => "Rotate · Local Cabinet (T/2)",
            (Self::Translate, true) => "平移 · 大地坐标系 (G/1)",
            (Self::Rotate, true) => "旋转 · 箱体自身坐标系 (T/2)",
        }
    }
}

/// 箱体自身局部旋转轴标识。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LocalRotAxis {
    X, // 局部俯仰（红环）
    Y, // 局部偏航（绿环）
    Z, // 局部滚转（蓝环，仅 FreeMount 启用）
}

impl LocalRotAxis {
    #[inline]
    pub fn local_vec(self) -> Vec3 {
        match self {
            Self::X => Vec3::X,
            Self::Y => Vec3::Y,
            Self::Z => Vec3::Z,
        }
    }

    #[inline]
    pub fn base_rgb(self) -> (u8, u8, u8) {
        match self {
            Self::X => (239, 68, 68),  // Red X
            Self::Y => (34, 197, 94),  // Green Y
            Self::Z => (59, 130, 246), // Blue Z
        }
    }

    #[inline]
    pub fn short_label(self) -> &'static str {
        match self {
            Self::X => "Pitch X",
            Self::Y => "Yaw Y",
            Self::Z => "Roll Z",
        }
    }
}

/// 自研屏幕空间折线拾取 + 3D 切线投影旋转拖拽状态。
#[derive(Debug, Clone, Copy)]
pub struct LocalRotDragState {
    pub rig_idx: usize,
    pub axis: LocalRotAxis,
    pub grab_screen_pos: Vec2,
    pub last_cursor_pos: Vec2,
    pub tangent_2d: Vec2,
    pub px_per_rad: f32,
    pub raw_total_rad: f32,
    pub applied_total_rad: f32,
}

/// 装配编辑模式全局状态资源（默认关闭，保持听音模式零侵入）。
#[derive(Resource)]
pub struct AssemblyEditorState {
    pub enabled: bool,
    pub selected_rig_idx: Option<usize>,
    pub gizmo_mode: EditorGizmoMode,
    pub snapping: bool,
    pub mirror_edit: bool,
    pub surface_snap_armed: bool,
    pub gizmo_pointer_captured: bool,
    pub gizmo_dragging: bool,
    pub drag_start_acoustic_bevy: Option<Vec3>,
    pub rot_drag: Option<LocalRotDragState>,
    pub pending_audio_rebuild: bool,
    pub last_drag_rebuild_at: Option<Instant>,
    pub project_path: String,
    pub project_status: Option<String>,
    pub project_error: Option<String>,
    /// M2-project：加载工程时被容错加载器跳过的畸形条目告警（HUD 必须显示，不得静默丢弃）。
    pub project_warnings: Vec<String>,
    /// Baker 导入模型对应的扬声器装配就绪版本号：仅当显式为当前 `BakerImported(rev)` 适配过音箱时
    /// 才显示音箱视觉与装配 Gizmo，杜绝未烘焙导入模型继承 Renderer（如 CR4）的悬空音箱。
    pub baker_rigs_ready_for_rev: Option<u64>,
    pub gizmo: TgGizmo,
}

impl AssemblyEditorState {
    /// 判断当前 3D 场景是否允许显示/交互与 `AudioBridge` 关联的音箱道具及装配 Gizmo。
    #[inline]
    pub fn speakers_allowed_in_world(&self, world: Option<&crate::ActiveWorldKind>) -> bool {
        match world.map(|w| w.source) {
            None | Some(crate::ActiveSceneSource::RendererBundle(_)) => true,
            Some(crate::ActiveSceneSource::BakerEmpty) => false,
            Some(crate::ActiveSceneSource::BakerImported(rev)) => {
                self.baker_rigs_ready_for_rev == Some(rev)
            }
        }
    }
}

impl Default for AssemblyEditorState {
    fn default() -> Self {
        Self {
            enabled: false,
            selected_rig_idx: None,
            gizmo_mode: EditorGizmoMode::Translate,
            snapping: false,
            mirror_edit: true,
            surface_snap_armed: false,
            gizmo_pointer_captured: false,
            gizmo_dragging: false,
            drag_start_acoustic_bevy: None,
            rot_drag: None,
            pending_audio_rebuild: false,
            last_drag_rebuild_at: None,
            project_path: "rart_project.json".into(),
            project_status: None,
            project_error: None,
            project_warnings: Vec::new(),
            baker_rigs_ready_for_rev: None,
            gizmo: TgGizmo::default(),
        }
    }
}

/// 将 Bevy 列主序 `Mat4` 严格转置为 `transform-gizmo` 所需的行主序 `mint::RowMatrix4<f64>`。
#[inline]
pub fn bevy_mat4_to_mint_row_f64(m: Mat4) -> mint::RowMatrix4<f64> {
    let mt = m.transpose().to_cols_array_2d();
    mint::RowMatrix4::from([
        [mt[0][0] as f64, mt[0][1] as f64, mt[0][2] as f64, mt[0][3] as f64],
        [mt[1][0] as f64, mt[1][1] as f64, mt[1][2] as f64, mt[1][3] as f64],
        [mt[2][0] as f64, mt[2][1] as f64, mt[2][2] as f64, mt[2][3] as f64],
        [mt[3][0] as f64, mt[3][1] as f64, mt[3][2] as f64, mt[3][3] as f64],
    ])
}

/// 判断光标是否正悬停在常规 HUD 窗口/浮层之上（忽略置于 `Order::Background` 的全屏 3D Gizmo 透明区域）。
pub fn is_pointer_over_hud_layer(ctx: &egui::Context) -> bool {
    if ctx.egui_is_using_pointer() {
        // 若正在拖拽非背景层的 egui 控件（如 HUD 滑块/窗口），判定为 HUD 占用
        if let Some(pos) = ctx.pointer_latest_pos() {
            if let Some(layer) = ctx.layer_id_at(pos) {
                return layer.order > egui::Order::Background;
            }
        }
    }
    ctx.pointer_hover_pos()
        .and_then(|pos| ctx.layer_id_at(pos))
        .is_some_and(|layer| layer.order > egui::Order::Background)
}

fn camera_egui_viewport(cam: &Camera, ctx: &egui::Context) -> egui::Rect {
    if let Some(vp) = &cam.viewport {
        let ppp = ctx.pixels_per_point().max(0.01);
        let min = egui::pos2(
            vp.physical_position.x as f32 / ppp,
            vp.physical_position.y as f32 / ppp,
        );
        let size = egui::vec2(
            vp.physical_size.x as f32 / ppp,
            vp.physical_size.y as f32 / ppp,
        );
        egui::Rect::from_min_size(min, size)
    } else {
        ctx.content_rect()
    }
}

/// 解析 Ray-OBB 相交测试（Bevy 世界空间，返回最近正向命中距离 `t`）。
pub fn ray_intersect_obb(
    ray_origin: Vec3,
    ray_dir: Vec3,
    obb_center: Vec3,
    obb_rot: Quat,
    half_extents: Vec3,
) -> Option<f32> {
    let inv_rot = obb_rot.inverse();
    let o = inv_rot * (ray_origin - obb_center);
    let d = inv_rot * ray_dir;
    let h = half_extents + Vec3::splat(0.04); // 轻微放宽 4 cm 方便点击小型高空音箱

    let mut tmin = 0.0f32;
    let mut tmax = f32::INFINITY;

    for axis in 0..3 {
        let oa = o[axis];
        let da = d[axis];
        let ha = h[axis];
        if da.abs() < 1e-7 {
            if oa < -ha || oa > ha {
                return None;
            }
        } else {
            let inv_d = 1.0 / da;
            let mut t1 = (-ha - oa) * inv_d;
            let mut t2 = (ha - oa) * inv_d;
            if t1 > t2 {
                std::mem::swap(&mut t1, &mut t2);
            }
            tmin = tmin.max(t1);
            tmax = tmax.min(t2);
            if tmin > tmax {
                return None;
            }
        }
    }

    if tmax >= 0.0 {
        Some(tmin.max(0.0))
    } else {
        None
    }
}

/// 2D 点到线段的最短像素距离及参数 `t ∈ [0, 1]`（用于边缘视角旋转环的屏幕空间稳健拾取）。
#[inline]
pub fn point_to_segment_dist_2d(p: Vec2, a: Vec2, b: Vec2) -> (f32, f32) {
    let ab = b - a;
    let len_sq = ab.length_squared();
    if len_sq < 1e-8 {
        return ((p - a).length(), 0.0);
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    let closest = a + ab * t;
    ((p - closest).length(), t)
}

/// 在抓取点 `hit_point_world` 处计算右手法则正旋转切线在屏幕上的单位方向 `tangent_2d` 与角灵敏度 `px_per_rad`。
///
/// 若抓取点正好处于侧视圆环的轮廓尖端（切线近乎直指/背离相机导致投影缩水），自动回退到圆环最靠相机一侧的前沿点切线，
/// 从数学上彻底消除极角跳变、方向反转与近心暴走。
pub fn compute_ring_tangent_drag_params<F>(
    project: F,
    center: Vec3,
    axis_world: Vec3,
    radius: f32,
    hit_point_world: Vec3,
    cam_pos: Vec3,
) -> Option<(Vec2, f32)>
where
    F: Fn(Vec3) -> Option<Vec2>,
{
    let axis = axis_world.normalize_or_zero();
    if axis.length_squared() < 0.5 || radius <= 1e-4 {
        return None;
    }

    let eval_at_point = |pt: Vec3| -> Option<(Vec2, f32)> {
        let radial = pt - center;
        let tangent_3d = axis.cross(radial).normalize_or_zero();
        if tangent_3d.length_squared() < 0.5 {
            return None;
        }
        let eps = (radius * 0.05).max(0.01);
        let s0 = project(pt)?;
        let s1 = project(pt + tangent_3d * eps)?;
        let ds = s1 - s0;
        let px_per_m = ds.length() / eps;
        let px_per_rad = px_per_m * radius;
        if px_per_rad < 1e-3 || !px_per_rad.is_finite() {
            return None;
        }
        Some((ds.normalize(), px_per_rad))
    };

    // 1. 优先用抓取点真实切线；仅当落在侧视轮廓尖端（投影缩水 < 28 px/rad）时切换前沿点切线
    if let Some((t2d, ppr)) = eval_at_point(hit_point_world) {
        if ppr >= 28.0 {
            return Some((t2d, ppr.clamp(95.0, 340.0)));
        }
    }

    // 2. 前沿点回退：将相机方向投影到旋转环平面内，取最靠近相机的一点（其切线严格垂直于视线，投影最大且方向最直观）
    let to_cam = cam_pos - center;
    let in_plane = to_cam - axis * to_cam.dot(axis);
    let front_dir = if in_plane.length_squared() > 1e-6 {
        in_plane.normalize()
    } else {
        axis.any_orthonormal_vector()
    };
    let front_pt = center + front_dir * radius;
    let (t2d, ppr) = eval_at_point(front_pt)?;
    Some((t2d, ppr.clamp(95.0, 340.0)))
}

/// 在 `EguiPrimaryContextPass` 中绘制并交互 3D Gizmo：
/// - 平移模式：使用 `transform-gizmo-egui` 大地坐标系 XYZ（三轴 + 三平面）；
/// - 旋转模式：使用自研屏幕空间折线拾取 + 3D 切线投影箱体局部旋转环（解决边缘视角难选与极角反转/暴走问题）。
#[allow(clippy::too_many_arguments)]
pub fn assembly_gizmo_ui_system(
    mut contexts: EguiContexts,
    active_world: Option<Res<crate::ActiveWorldKind>>,
    mut editor: ResMut<AssemblyEditorState>,
    mut audio: NonSendMut<AudioBridge>,
    spatial_query: SpatialQuery,
    q_cams: Query<(&Camera, &GlobalTransform), With<Scene3dCamera>>,
) {
    if !editor.enabled || !editor.speakers_allowed_in_world(active_world.as_deref()) {
        editor.gizmo_pointer_captured = false;
        editor.gizmo_dragging = false;
        editor.drag_start_acoustic_bevy = None;
        editor.rot_drag = None;
        return;
    }

    let Ok(ctx) = contexts.ctx_mut() else {
        return;
    };

    // 校验当前选中索引有效性
    if let Some(idx) = editor.selected_rig_idx {
        if idx >= audio.rigs.len() {
            editor.selected_rig_idx = if audio.rigs.is_empty() { None } else { Some(0) };
        }
    }
    let Some(sel_idx) = editor.selected_rig_idx else {
        editor.gizmo_pointer_captured = false;
        editor.gizmo_dragging = false;
        editor.rot_drag = None;
        return;
    };

    // 选出活动 3D 相机（Mono 为唯一相机；SBS 双目模式优先选中光标所在的左/右半屏相机）
    let cursor_pos = ctx.pointer_hover_pos();
    let mut active_cam: Option<(&Camera, &GlobalTransform, egui::Rect)> = None;
    for (cam, gtf) in &q_cams {
        if !cam.is_active {
            continue;
        }
        let vp = camera_egui_viewport(cam, ctx);
        if cursor_pos.is_some_and(|p| vp.contains(p)) {
            active_cam = Some((cam, gtf, vp));
            break;
        }
        if active_cam.is_none() {
            active_cam = Some((cam, gtf, vp));
        }
    }
    let Some((cam, cam_gtf, vp)) = active_cam else {
        editor.gizmo_pointer_captured = false;
        editor.rot_drag = None;
        return;
    };
    if !vp.is_finite() || vp.width() < 8.0 || vp.height() < 8.0 {
        editor.gizmo_pointer_captured = false;
        editor.rot_drag = None;
        return;
    }

    if editor.gizmo_mode == EditorGizmoMode::Rotate {
        interact_local_rotation_gizmo(ctx, &mut editor, &mut audio, &spatial_query, cam, cam_gtf, vp, sel_idx);
        return;
    }

    // 切回平移模式时清空旋转拖拽态
    editor.rot_drag = None;

    let view_mat = bevy_mat4_to_mint_row_f64(cam_gtf.to_matrix().inverse());
    let proj_mat = bevy_mat4_to_mint_row_f64(cam.clip_from_view());

    // 平移严格绑定大地坐标系（世界 XYZ 三轴 + 三平面，不含屏幕平面 TranslateView）
    let modes = GizmoMode::TranslateX
        | GizmoMode::TranslateY
        | GizmoMode::TranslateZ
        | GizmoMode::TranslateXY
        | GizmoMode::TranslateXZ
        | GizmoMode::TranslateYZ;
    let mut visuals = GizmoVisuals::default();
    visuals.stroke_width = 4.2;

    let snapping = editor.snapping;
    editor.gizmo.update_config(TgGizmoConfig {
        view_matrix: view_mat,
        projection_matrix: proj_mat,
        viewport: vp,
        modes,
        orientation: GizmoOrientation::Global,
        snapping,
        snap_distance: 0.05,
        snap_angle: 5.0f32.to_radians(),
        visuals,
        pixels_per_point: ctx.pixels_per_point(),
        ..Default::default()
    });

    let prev_eval = evaluate_rig_kinematics(&audio.rigs[sel_idx]);
    // Gizmo 支点放在箱体几何中心（obb_center_bevy）
    let prev_center = prev_eval.obb_center_bevy;
    let prev_rot = prev_eval.obb_rotation_bevy;
    let target = transform_gizmo_egui::math::Transform::from_scale_rotation_translation(
        mint::Vector3 {
            x: 1.0,
            y: 1.0,
            z: 1.0,
        },
        mint::Quaternion {
            v: mint::Vector3 {
                x: prev_rot.x as f64,
                y: prev_rot.y as f64,
                z: prev_rot.z as f64,
            },
            s: prev_rot.w as f64,
        },
        mint::Vector3 {
            x: prev_center.x as f64,
            y: prev_center.y as f64,
            z: prev_center.z as f64,
        },
    );

    let mut gizmo_result = None;
    egui::Area::new(egui::Id::new("assembly_gizmo_overlay"))
        .order(egui::Order::Background)
        .fixed_pos(vp.min)
        .show(ctx, |ui| {
            ui.set_clip_rect(vp);
            gizmo_result = editor.gizmo.interact(ui, &[target]);
        });

    let hud_over = is_pointer_over_hud_layer(ctx);
    let focused = editor.gizmo.is_focused() && !hud_over;

    if let Some((res, new_transforms)) = gizmo_result {
        if !editor.gizmo_dragging {
            editor.gizmo_dragging = true;
            editor.drag_start_acoustic_bevy = Some(prev_eval.cabinet_transform_bevy.translation);
        }
        editor.gizmo_pointer_captured = true;

        if let Some(nt) = new_transforms.first() {
            let prev_ac = Some(prev_eval.cabinet_transform_bevy.translation);
            if matches!(res, GizmoResult::Translation { .. }) {
                let new_obb_center_bevy = Vec3::new(
                    nt.translation.x as f32,
                    nt.translation.y as f32,
                    nt.translation.z as f32,
                );
                apply_world_translation_to_rig(&mut audio.rigs[sel_idx], new_obb_center_bevy);
                constrain_rig_to_room(&mut audio.rigs[sel_idx], prev_ac, &spatial_query);

                if editor.mirror_edit {
                    mirror_selected_partner(&mut audio, sel_idx, &spatial_query);
                }

                audio.custom_rigs_active = true;
                audio.sync_rigs_visual_only();
                editor.pending_audio_rebuild = true;

                // 拖拽期 80 ms 防抖刷新声学，确保视觉 60–120 fps 且音频零卡顿
                let due = editor
                    .last_drag_rebuild_at
                    .map_or(true, |t| t.elapsed() >= Duration::from_millis(80));
                if due {
                    audio.sync_rigs_to_audio(0.060);
                    editor.last_drag_rebuild_at = Some(Instant::now());
                    editor.pending_audio_rebuild = false;
                }
            }
        }
    } else {
        // 拖拽松手瞬间立刻强制重建一次最终精确声学状态
        if editor.gizmo_dragging {
            editor.gizmo_dragging = false;
            editor.drag_start_acoustic_bevy = None;
            if editor.pending_audio_rebuild {
                audio.sync_rigs_to_audio(0.080);
                editor.pending_audio_rebuild = false;
                editor.last_drag_rebuild_at = Some(Instant::now());
            }
        }
        editor.gizmo_pointer_captured = focused;
    }
}

/// 箱体自身局部旋转 Gizmo（屏幕空间 2D 折线 13 px 拾取 + 3D 右手法则切线投影拖拽）。
#[allow(clippy::too_many_arguments)]
fn interact_local_rotation_gizmo(
    ctx: &egui::Context,
    editor: &mut AssemblyEditorState,
    audio: &mut AudioBridge,
    spatial_query: &SpatialQuery,
    cam: &Camera,
    cam_gtf: &GlobalTransform,
    vp: egui::Rect,
    sel_idx: usize,
) {
    let prev_eval = evaluate_rig_kinematics(&audio.rigs[sel_idx]);
    let center = prev_eval.obb_center_bevy;
    let rot = prev_eval.obb_rotation_bevy;
    let cam_pos = cam_gtf.translation();
    let cam_dist = (center - cam_pos).length().max(0.5);
    let cab_diag = prev_eval.obb_half_extents_bevy.length();
    let radius = (cam_dist * 0.145).clamp(cab_diag + 0.14, (cab_diag + 1.35).max(1.2));

    let is_free_mount = matches!(audio.rigs[sel_idx].mount, MountAssembly::FreeMount { .. });
    let active_axes: &[LocalRotAxis] = if is_free_mount {
        &[LocalRotAxis::X, LocalRotAxis::Y, LocalRotAxis::Z]
    } else {
        &[LocalRotAxis::X, LocalRotAxis::Y]
    };

    let ax_x = (rot * Vec3::X).normalize();
    let ax_y = (rot * Vec3::Y).normalize();
    let ax_z = (rot * Vec3::Z).normalize();

    let project = |p: Vec3| -> Option<Vec2> {
        let s = cam.world_to_viewport(cam_gtf, p).ok()?;
        if s.is_finite() { Some(s) } else { None }
    };

    let hud_over = is_pointer_over_hud_layer(ctx);
    let pointer_pos = ctx
        .input(|i| i.pointer.latest_pos())
        .map(|p| Vec2::new(p.x, p.y));
    let lmb_pressed = ctx.input(|i| i.pointer.button_pressed(egui::PointerButton::Primary));
    let lmb_down = ctx.input(|i| i.pointer.button_down(egui::PointerButton::Primary));

    // 若切换了选中箱体或松开了左键，则结束当前旋转拖拽
    if let Some(drag) = editor.rot_drag {
        if drag.rig_idx != sel_idx || !lmb_down {
            editor.rot_drag = None;
            if editor.gizmo_dragging {
                editor.gizmo_dragging = false;
                editor.drag_start_acoustic_bevy = None;
                if editor.pending_audio_rebuild {
                    audio.sync_rigs_to_audio(0.080);
                    editor.pending_audio_rebuild = false;
                    editor.last_drag_rebuild_at = Some(Instant::now());
                }
            }
        }
    }

    const SEGMENTS: usize = 64;
    const PICK_RADIUS_PX: f32 = 13.0;

    // 1. 采样各轴圆环 3D 点与 2D 屏幕投影，并执行屏幕空间折线拾取
    struct RingSample {
        axis: LocalRotAxis,
        axis_world: Vec3,
        pts_3d: [Vec3; SEGMENTS],
        pts_2d: [Option<Vec2>; SEGMENTS],
    }

    let mut rings: Vec<RingSample> = Vec::with_capacity(active_axes.len());
    for &axis in active_axes {
        let (axis_world, u_vec, v_vec) = match axis {
            LocalRotAxis::X => (ax_x, ax_y, ax_z),
            LocalRotAxis::Y => (ax_y, ax_z, ax_x),
            LocalRotAxis::Z => (ax_z, ax_x, ax_y),
        };
        let mut pts_3d = [Vec3::ZERO; SEGMENTS];
        let mut pts_2d = [None; SEGMENTS];
        for i in 0..SEGMENTS {
            let theta = (i as f32 / SEGMENTS as f32) * std::f32::consts::TAU;
            let p = center + (u_vec * theta.cos() + v_vec * theta.sin()) * radius;
            pts_3d[i] = p;
            pts_2d[i] = project(p);
        }
        rings.push(RingSample {
            axis,
            axis_world,
            pts_3d,
            pts_2d,
        });
    }

    // 拾取最接近光标的环（优先朝向相机的前半圆）
    let mut best_hit: Option<(LocalRotAxis, Vec3, Vec3, Vec2, f32)> = None;
    if editor.rot_drag.is_none() && !hud_over {
        if let Some(cur) = pointer_pos {
            if vp.contains(egui::pos2(cur.x, cur.y)) {
                let to_cam_dir = (cam_pos - center).normalize_or(Vec3::Z);
                for ring in &rings {
                    for i in 0..SEGMENTS {
                        let j = (i + 1) % SEGMENTS;
                        let (Some(a2), Some(b2)) = (ring.pts_2d[i], ring.pts_2d[j]) else {
                            continue;
                        };
                        let (dist_px, t) = point_to_segment_dist_2d(cur, a2, b2);
                        if dist_px > PICK_RADIUS_PX {
                            continue;
                        }
                        let hit_3d = ring.pts_3d[i].lerp(ring.pts_3d[j], t);
                        let is_front = (hit_3d - center).dot(to_cam_dir) >= -0.05 * radius;
                        // 前半圆加 4.5 px 优先级，避免侧视交叉时误抓背面环
                        let score = dist_px + if is_front { 0.0 } else { 4.5 };
                        let hit_2d = a2.lerp(b2, t);
                        let better = best_hit.map_or(true, |b| score < b.4);
                        if better {
                            best_hit = Some((ring.axis, ring.axis_world, hit_3d, hit_2d, score));
                        }
                    }
                }
            }
        }
    }

    // 2. 启动拖拽（左键按下且命中某条局部旋转环）
    if editor.rot_drag.is_none() && lmb_pressed && !hud_over {
        if let (Some((axis, axis_world, hit_3d, hit_2d, _)), Some(cur)) = (best_hit, pointer_pos) {
            if let Some((tangent_2d, px_per_rad)) =
                compute_ring_tangent_drag_params(project, center, axis_world, radius, hit_3d, cam_pos)
            {
                editor.rot_drag = Some(LocalRotDragState {
                    rig_idx: sel_idx,
                    axis,
                    grab_screen_pos: hit_2d,
                    last_cursor_pos: cur,
                    tangent_2d,
                    px_per_rad,
                    raw_total_rad: 0.0,
                    applied_total_rad: 0.0,
                });
                editor.gizmo_dragging = true;
                editor.gizmo_pointer_captured = true;
                editor.drag_start_acoustic_bevy = Some(prev_eval.cabinet_transform_bevy.translation);
            }
        }
    }

    // 3. 持续拖拽：沿屏幕切线方向投影增量，彻底杜绝极角反转与近心暴走
    if let (Some(mut drag), Some(cur)) = (editor.rot_drag, pointer_pos) {
        editor.gizmo_pointer_captured = true;
        editor.gizmo_dragging = true;

        let mouse_delta = cur - drag.last_cursor_pos;
        drag.last_cursor_pos = cur;

        let proj_px = mouse_delta.dot(drag.tangent_2d);
        if proj_px.abs() > 1e-4 {
            let delta_rad_raw = proj_px / drag.px_per_rad;
            drag.raw_total_rad += delta_rad_raw;

            let target_total_rad = if editor.snapping {
                let step = 5.0f32.to_radians();
                (drag.raw_total_rad / step).round() * step
            } else {
                drag.raw_total_rad
            };

            let step_rad = target_total_rad - drag.applied_total_rad;
            if step_rad.abs() > 1e-5 {
                drag.applied_total_rad = target_total_rad;

                let local_axis = drag.axis.local_vec();
                let new_rot_bevy = (rot * Quat::from_axis_angle(local_axis, step_rad)).normalize();
                let prev_ac = Some(prev_eval.cabinet_transform_bevy.translation);

                apply_local_rotation_to_rig(
                    &mut audio.rigs[sel_idx],
                    local_axis,
                    step_rad,
                    new_rot_bevy,
                );
                constrain_rig_to_room(&mut audio.rigs[sel_idx], prev_ac, spatial_query);

                if editor.mirror_edit {
                    mirror_selected_partner(audio, sel_idx, spatial_query);
                }

                audio.custom_rigs_active = true;
                audio.sync_rigs_visual_only();
                editor.pending_audio_rebuild = true;

                let due = editor
                    .last_drag_rebuild_at
                    .map_or(true, |t| t.elapsed() >= Duration::from_millis(80));
                if due {
                    audio.sync_rigs_to_audio(0.060);
                    editor.last_drag_rebuild_at = Some(Instant::now());
                    editor.pending_audio_rebuild = false;
                }
            }
        }
        editor.rot_drag = Some(drag);
    } else {
        editor.gizmo_pointer_captured = best_hit.is_some();
    }

    // 4. 在背景透明层绘制箱体局部旋转环、悬停高亮与拖拽切线引导
    let active_or_hover_axis = editor
        .rot_drag
        .map(|d| d.axis)
        .or_else(|| best_hit.map(|h| h.0));
    let to_cam_dir = (cam_pos - center).normalize_or(Vec3::Z);

    egui::Area::new(egui::Id::new("assembly_gizmo_overlay"))
        .order(egui::Order::Background)
        .fixed_pos(vp.min)
        .interactable(false)
        .show(ctx, |ui| {
            let painter = ui.painter().with_clip_rect(vp);

            for ring in &rings {
                // 拖拽某轴时适度弱化其他轴，聚焦当前旋转平面
                let is_active = editor.rot_drag.is_some_and(|d| d.axis == ring.axis);
                let is_focused = active_or_hover_axis == Some(ring.axis);
                let dim_other = editor.rot_drag.is_some() && !is_active;
                let (r, g, b) = ring.axis.base_rgb();

                let front_alpha = if is_active || is_focused {
                    255
                } else if dim_other {
                    65
                } else {
                    215
                };
                let back_alpha = if is_active || is_focused {
                    120
                } else if dim_other {
                    30
                } else {
                    70
                };
                let front_w = if is_active {
                    5.2
                } else if is_focused {
                    4.4
                } else {
                    2.8
                };
                let back_w = if is_focused { 2.4 } else { 1.6 };

                let front_col = if is_active || is_focused {
                    egui::Color32::from_rgba_unmultiplied(
                        r.saturating_add(45),
                        g.saturating_add(45),
                        b.saturating_add(45),
                        front_alpha,
                    )
                } else {
                    egui::Color32::from_rgba_unmultiplied(r, g, b, front_alpha)
                };
                let back_col = egui::Color32::from_rgba_unmultiplied(r, g, b, back_alpha);

                for i in 0..SEGMENTS {
                    let j = (i + 1) % SEGMENTS;
                    let (Some(a2), Some(b2)) = (ring.pts_2d[i], ring.pts_2d[j]) else {
                        continue;
                    };
                    let mid_3d = ring.pts_3d[i].midpoint(ring.pts_3d[j]);
                    let is_front = (mid_3d - center).dot(to_cam_dir) >= -0.05 * radius;
                    let stroke = if is_front {
                        egui::Stroke::new(front_w, front_col)
                    } else {
                        egui::Stroke::new(back_w, back_col)
                    };
                    painter.line_segment([egui::pos2(a2.x, a2.y), egui::pos2(b2.x, b2.y)], stroke);
                }
            }

            // 悬停提示标签
            if editor.rot_drag.is_none() {
                if let Some((axis, _, _, hit_2d, _)) = best_hit {
                    let (r, g, b) = axis.base_rgb();
                    let p = egui::pos2(hit_2d.x, hit_2d.y);
                    painter.circle_filled(p, 5.0, egui::Color32::from_rgb(r, g, b));
                    painter.text(
                        p + egui::vec2(10.0, -10.0),
                        egui::Align2::LEFT_BOTTOM,
                        axis.short_label(),
                        egui::FontId::proportional(13.0),
                        egui::Color32::from_rgb(245, 248, 255),
                    );
                }
            }

            // 拖拽切线方向引导箭头 + 实时累计角度读数
            if let Some(drag) = editor.rot_drag {
                let (r, g, b) = drag.axis.base_rgb();
                let col = egui::Color32::from_rgb(
                    r.saturating_add(45),
                    g.saturating_add(45),
                    b.saturating_add(45),
                );
                let gpos = egui::pos2(drag.grab_screen_pos.x, drag.grab_screen_pos.y);
                let tvec = egui::vec2(drag.tangent_2d.x, drag.tangent_2d.y);
                let p_neg = gpos - tvec * 54.0;
                let p_pos = gpos + tvec * 54.0;
                painter.line_segment([p_neg, p_pos], egui::Stroke::new(2.2, col));
                painter.circle_filled(gpos, 5.5, col);

                // 正向箭头尖（指示 +角度 拖拽方向）
                let perp = egui::vec2(-tvec.y, tvec.x);
                painter.line_segment(
                    [p_pos, p_pos - tvec * 10.0 + perp * 5.0],
                    egui::Stroke::new(2.2, col),
                );
                painter.line_segment(
                    [p_pos, p_pos - tvec * 10.0 - perp * 5.0],
                    egui::Stroke::new(2.2, col),
                );

                let deg_txt = format!(
                    "{}: {:+.1}°",
                    drag.axis.short_label(),
                    drag.applied_total_rad.to_degrees()
                );
                let badge_pos = egui::pos2(drag.last_cursor_pos.x + 14.0, drag.last_cursor_pos.y - 16.0);
                let galley = painter.layout_no_wrap(
                    deg_txt,
                    egui::FontId::monospace(13.0),
                    egui::Color32::from_rgb(245, 248, 255),
                );
                let bg_rect = egui::Rect::from_min_size(badge_pos, galley.size()).expand2(egui::vec2(6.0, 3.0));
                painter.rect_filled(bg_rect, 4.0, egui::Color32::from_rgba_unmultiplied(15, 20, 30, 220));
                painter.rect_stroke(bg_rect, 4.0, egui::Stroke::new(1.0, col), egui::StrokeKind::Inside);
                painter.galley(badge_pos, galley, egui::Color32::WHITE);
            }
        });
}

/// 若当前选中的扬声器配置了 `mirror_pair_id`，实时将其位姿镜像到配对声道并施加房间零穿模约束。
pub fn mirror_selected_partner(
    audio: &mut AudioBridge,
    src_idx: usize,
    spatial_query: &SpatialQuery,
) {
    let Some(pair_id) = audio
        .rigs
        .get(src_idx)
        .and_then(|r| r.mirror_pair_id.clone())
    else {
        return;
    };
    let Some(dst_idx) = audio.rigs.iter().position(|r| r.id == pair_id) else {
        return;
    };
    if dst_idx == src_idx {
        return;
    }
    let src_clone = audio.rigs[src_idx].clone();
    let stage_anchor = audio.stage_anchor_rart();
    let stage_fwd = audio.stage_fwd_rart();
    let prev_dst = evaluate_rig_kinematics(&audio.rigs[dst_idx])
        .cabinet_transform_bevy
        .translation;
    mirror_rig_across_stage(&src_clone, &mut audio.rigs[dst_idx], stage_anchor, stage_fwd);
    constrain_rig_to_room(&mut audio.rigs[dst_idx], Some(prev_dst), spatial_query);
}

/// 装配模式 3D 拾取与表面吸附系统：
/// - 快捷键 `G / 1` 切平移，`T / 2` 切旋转，`Esc` 取消表面吸附武装；
/// - 鼠标左键点击 3D 视口：若处于表面吸附模式则向 `RoomShell` 射出射线将选中音箱吸附到墙/地/顶，
///   否则用解析 Ray-OBB 拾取最近音箱！
#[allow(clippy::too_many_arguments)]
pub fn assembly_picking_system(
    keys: Res<ButtonInput<KeyCode>>,
    mouse_btn: Res<ButtonInput<MouseButton>>,
    mut contexts: EguiContexts,
    active_world: Option<Res<crate::ActiveWorldKind>>,
    mut editor: ResMut<AssemblyEditorState>,
    mut audio: NonSendMut<AudioBridge>,
    spatial_query: SpatialQuery,
    q_win: Query<&Window, With<PrimaryWindow>>,
    q_cams: Query<(&Camera, &GlobalTransform), With<Scene3dCamera>>,
) {
    if !editor.enabled || !editor.speakers_allowed_in_world(active_world.as_deref()) {
        return;
    }

    let (hud_over, egui_wants_kb) = contexts
        .ctx_mut()
        .map(|ctx| {
            (
                ctx.is_pointer_over_egui()
                    || ctx.egui_wants_pointer_input()
                    || is_pointer_over_hud_layer(ctx),
                ctx.egui_wants_keyboard_input(),
            )
        })
        .unwrap_or((false, false));

    if !egui_wants_kb {
        if keys.just_pressed(KeyCode::KeyG) || keys.just_pressed(KeyCode::Digit1) {
            editor.gizmo_mode = EditorGizmoMode::Translate;
        }
        if keys.just_pressed(KeyCode::KeyT) || keys.just_pressed(KeyCode::Digit2) {
            editor.gizmo_mode = EditorGizmoMode::Rotate;
        }
        if keys.just_pressed(KeyCode::Escape) && editor.surface_snap_armed {
            editor.surface_snap_armed = false;
        }
    }

    if !mouse_btn.just_pressed(MouseButton::Left) || hud_over || editor.gizmo_pointer_captured {
        return;
    }

    let Ok(window) = q_win.single() else {
        return;
    };
    let Some(cursor_pos) = window.cursor_position() else {
        return;
    };

    // 从命中的活动 3D 相机生成世界射线
    let scale = window.scale_factor().max(0.01);
    let mut ray_opt = None;
    for (cam, gtf) in &q_cams {
        if !cam.is_active {
            continue;
        }
        let in_vp = if let Some(vp) = &cam.viewport {
            let min = Vec2::new(
                vp.physical_position.x as f32 / scale,
                vp.physical_position.y as f32 / scale,
            );
            let max = min
                + Vec2::new(
                    vp.physical_size.x as f32 / scale,
                    vp.physical_size.y as f32 / scale,
                );
            cursor_pos.x >= min.x
                && cursor_pos.x <= max.x
                && cursor_pos.y >= min.y
                && cursor_pos.y <= max.y
        } else {
            true
        };
        if in_vp {
            if let Ok(r) = cam.viewport_to_world(gtf, cursor_pos) {
                ray_opt = Some(r);
                break;
            }
        }
    }
    let Some(ray) = ray_opt else {
        return;
    };

    // 模式 A：表面吸附武装态 —— 射线命中房间墙/地/顶并自动适配支架类型
    if editor.surface_snap_armed {
        if let Some(sel_idx) = editor.selected_rig_idx {
            if sel_idx < audio.rigs.len() {
                let filter = SpatialQueryFilter::from_mask(GameLayer::RoomShell);
                if let Some(hit) =
                    spatial_query.cast_ray(ray.origin, ray.direction, 80.0, false, &filter)
                {
                    let hit_pos = ray.origin + *ray.direction * hit.distance;
                    let mut hit_n = hit.normal.normalize_or(-*ray.direction);
                    if hit_n.dot(*ray.direction) > 0.0 {
                        hit_n = -hit_n;
                    }
                    snap_rig_to_ray_hit(&mut audio.rigs[sel_idx], hit_pos, hit_n, &spatial_query);
                    if editor.mirror_edit {
                        mirror_selected_partner(&mut audio, sel_idx, &spatial_query);
                    }
                    audio.custom_rigs_active = true;
                    audio.sync_rigs_to_audio(0.080);
                    editor.surface_snap_armed = false;
                }
            }
        }
        return;
    }

    // 模式 B：解析 Ray-OBB 拾取最近扬声器
    let mut best: Option<(usize, f32)> = None;
    for (idx, rig) in audio.rigs.iter().enumerate() {
        let ev = evaluate_rig_kinematics(rig);
        if let Some(t) = ray_intersect_obb(
            ray.origin,
            *ray.direction,
            ev.obb_center_bevy,
            ev.obb_rotation_bevy,
            ev.obb_half_extents_bevy,
        ) {
            if best.map_or(true, |(_, bt)| t < bt) {
                best = Some((idx, t));
            }
        }
    }
    if let Some((idx, _)) = best {
        editor.selected_rig_idx = Some(idx);
    }
}

/// 装配模式辅助线渲染：围绕 MP1 的 ITU 角度参考圆弧（`2 m / 4 m` + `0°, ±30°, ±60°, ±90°, ±110°, ±140°` 刻度）
/// 以及选中扬声器的 OBB 线框、声学轴箭头与支架锚线。
pub fn draw_assembly_gizmos_system(
    mut gizmos: Gizmos,
    editor: Res<AssemblyEditorState>,
    active_world: Option<Res<crate::ActiveWorldKind>>,
    audio: NonSend<AudioBridge>,
) {
    if !editor.enabled || !editor.speakers_allowed_in_world(active_world.as_deref()) {
        return;
    }

    // 1. 围绕 MP1 地面投影绘制 ITU 标准角度参考弧
    let mp1 = audio.mp1_target_rart();
    let mp1_floor_z = audio.mp1_floor_z_rart();
    let center_bevy = rart_to_bevy_vec3([mp1[0], mp1[1], mp1_floor_z]) + Vec3::Y * 0.04;
    let stage_fwd = audio.stage_fwd_rart();
    // 听者正前方向 = -stage_fwd
    let l_fwd = [-stage_fwd[0], -stage_fwd[1]];
    let l_right = [l_fwd[1], -l_fwd[0]];

    let arc_rot = Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
    gizmos.circle(
        Isometry3d::new(center_bevy, arc_rot),
        2.0,
        Color::srgba(0.22, 0.78, 0.96, 0.45),
    );
    gizmos.circle(
        Isometry3d::new(center_bevy, arc_rot),
        4.0,
        Color::srgba(0.22, 0.78, 0.96, 0.65),
    );

    let itu_angles_deg: &[f64] = &[
        0.0, -30.0, 30.0, -60.0, 60.0, -90.0, 90.0, -110.0, 110.0, -140.0, 140.0,
    ];
    for &deg in itu_angles_deg {
        let rad = deg.to_radians();
        let dx = l_fwd[0] * rad.cos() + l_right[0] * rad.sin();
        let dy = l_fwd[1] * rad.cos() + l_right[1] * rad.sin();
        let dir_bevy = rart_to_bevy_vec3([dx, dy, 0.0]).normalize_or(Vec3::Z);
        let tick_col = if deg.abs() < 1e-3 {
            Color::srgba(0.98, 0.80, 0.22, 0.85)
        } else {
            Color::srgba(0.22, 0.78, 0.96, 0.55)
        };
        gizmos.line(center_bevy + dir_bevy * 1.75, center_bevy + dir_bevy * 4.35, tick_col);
    }

    // 2. 高亮选中扬声器的 OBB 包围盒、发射轴箭头与支架锚点连线
    if let Some(sel_idx) = editor.selected_rig_idx {
        if let Some(rig) = audio.rigs.get(sel_idx) {
            let ev = evaluate_rig_kinematics(rig);
            draw_obb_wireframe(
                &mut gizmos,
                ev.obb_center_bevy,
                ev.obb_rotation_bevy,
                ev.obb_half_extents_bevy + Vec3::splat(0.015),
                Color::srgb(0.99, 0.78, 0.16),
            );
            let ac_bevy = ev.cabinet_transform_bevy.translation;
            let fwd_bevy = ev.cabinet_transform_bevy.forward().as_vec3();
            gizmos.arrow(
                ac_bevy,
                ac_bevy + fwd_bevy * 2.8,
                Color::srgb(0.18, 0.95, 1.0),
            );
            gizmos.line(
                ev.anchor_bevy,
                ev.pivot_bevy,
                Color::srgb(0.42, 0.96, 0.58),
            );
            gizmos.line(
                ev.pivot_bevy,
                ev.obb_center_bevy,
                Color::srgba(0.42, 0.96, 0.58, 0.7),
            );
        }
    }
}

fn draw_obb_wireframe(
    gizmos: &mut Gizmos,
    center: Vec3,
    rot: Quat,
    half: Vec3,
    color: Color,
) {
    let corners = [
        Vec3::new(-half.x, -half.y, -half.z),
        Vec3::new(half.x, -half.y, -half.z),
        Vec3::new(half.x, half.y, -half.z),
        Vec3::new(-half.x, half.y, -half.z),
        Vec3::new(-half.x, -half.y, half.z),
        Vec3::new(half.x, -half.y, half.z),
        Vec3::new(half.x, half.y, half.z),
        Vec3::new(-half.x, half.y, half.z),
    ]
    .map(|c| center + rot * c);

    const EDGES: [(usize, usize); 12] = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ];
    for (a, b) in EDGES {
        gizmos.line(corners[a], corners[b], color);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 简易针孔相机投影（相机在 `cam_pos` 朝向 `target`，`+Y` 向上，1280×720），用于离屏单测切线方向与灵敏度。
    fn simple_project(cam_pos: Vec3, target: Vec3, p: Vec3) -> Option<Vec2> {
        let fwd = (target - cam_pos).normalize();
        let right = fwd.cross(Vec3::Y).normalize();
        let up = right.cross(fwd).normalize();
        let rel = p - cam_pos;
        let z = rel.dot(fwd);
        if z <= 0.05 {
            return None;
        }
        let x = rel.dot(right) / z;
        let y = rel.dot(up) / z;
        let f = 600.0;
        Some(Vec2::new(640.0 + x * f, 360.0 - y * f))
    }

    #[test]
    fn edge_on_yaw_ring_tangent_tracks_mouse_horizontally_without_sign_flip_or_blowup() {
        let center = Vec3::new(0.0, 1.0, 0.0);
        let cam_pos = Vec3::new(0.0, 1.0, 3.0); // 完全平视水平偏航环（环压成水平直线！）
        let axis_y = Vec3::Y;
        let radius = 0.6;
        let proj = |p| simple_project(cam_pos, center, p);

        // 1. 抓在环正前方 (0, 1, +0.6)：右手法则绕 +Y 正转时，前沿点向屏幕右侧 (+X) 移动
        let front_hit = center + Vec3::new(0.0, 0.0, radius);
        let (t2d_front, ppr_front) =
            compute_ring_tangent_drag_params(proj, center, axis_y, radius, front_hit, cam_pos)
                .expect("front hit tangent");
        assert!(t2d_front.x > 0.99, "dragging right must increase +yaw: {t2d_front:?}");
        assert!(t2d_front.y.abs() < 0.05);
        assert!((95.0..=340.0).contains(&ppr_front), "sensitivity bounded: {ppr_front}");

        // 2. 抓在侧视轮廓最右尖端 (+0.6, 1, 0)：切线原本直指相机，回退前沿点后依然稳定向右且不暴走！
        let tip_hit = center + Vec3::new(radius, 0.0, 0.0);
        let (t2d_tip, ppr_tip) =
            compute_ring_tangent_drag_params(proj, center, axis_y, radius, tip_hit, cam_pos)
                .expect("silhouette tip fallback");
        assert!(t2d_tip.x > 0.99, "silhouette tip fallback must keep intuitive right=+yaw: {t2d_tip:?}");
        assert!((95.0..=340.0).contains(&ppr_tip));

        // 3. 俯仰红环 X（相机在正前方看箱体，抓环正前方 (0, 1, +0.6)）：
        // 绕 +X 正转（抬头）时，箱体前侧 (-Z) 向上、后侧 (+Z) 向下 → (+Z) 点在屏幕中向下 (+y_screen)
        let (t2d_pitch, ppr_pitch) =
            compute_ring_tangent_drag_params(proj, center, Vec3::X, radius, front_hit, cam_pos)
                .expect("pitch tangent");
        assert!(t2d_pitch.y > 0.99, "dragging front(+Z) down tilts -Z up (+tilt): {t2d_pitch:?}");
        assert!((95.0..=340.0).contains(&ppr_pitch));
    }

    #[test]
    fn screen_space_segment_distance_hits_edge_on_ring_cleanly() {
        let (d, t) = point_to_segment_dist_2d(
            Vec2::new(640.0, 366.0),
            Vec2::new(500.0, 360.0),
            Vec2::new(780.0, 360.0),
        );
        assert!((d - 6.0).abs() < 1e-4);
        assert!((t - 0.5).abs() < 1e-4);
    }
}
