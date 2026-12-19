//! 单窗 AR 眼镜 SBS 3D 立体渲染与 Off-Axis 非对称视锥投影（`PLAN25 Phase 2`）。
//!
//! - 面向 XREAL / Rokid / 雷鸟等 USB-C AR 眼镜单窗输出（无需双屏）：
//!   - `Mono`：常规单屏 / AR 2D 视图；
//!   - `SbsFull`：单窗全幅左右 3D（如 `3840×1080`，每眼自然 `16:9`）；
//!   - `SbsHalf`：单窗半幅左右 3D（如 `1920×1080` 眼镜横向 2× 拉伸，内部自动 2× 纵横比补偿防压扁）；
//! - 严格采用 **Off-Axis 非对称视锥投影**（Reverse-Z 无穷远平面）：
//!   左右眼光轴严格平行，在汇聚平面 `focus_dist_m` 处严格零视差、零垂直视差，彻底杜绝内八字眩晕。

use bevy::camera::{CameraProjection, SubCameraView, Viewport};
use bevy::math::Vec3A;
use bevy::prelude::*;
use bevy::window::{MonitorSelection, PrimaryWindow, WindowMode};

/// 单窗显示模式。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StereoMode {
    Mono,
    SbsFull,
    SbsHalf,
}

impl StereoMode {
    pub fn is_sbs(self) -> bool {
        !matches!(self, Self::Mono)
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Mono => "Mono (2D)",
            Self::SbsFull => "SBS 3D Full (3840×1080)",
            Self::SbsHalf => "SBS 3D Half (1920×1080)",
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::Mono => Self::SbsFull,
            Self::SbsFull => Self::SbsHalf,
            Self::SbsHalf => Self::Mono,
        }
    }
}

/// 渲染画质预设（实时切换 MSAA 与阴影）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QualityPreset {
    Low,
    Balanced,
    High,
}

impl QualityPreset {
    pub fn label(self, is_zh: bool) -> &'static str {
        match (self, is_zh) {
            (Self::Low, false) => "Low (High FPS)",
            (Self::Balanced, false) => "Balanced",
            (Self::High, false) => "High (Detail)",
            (Self::Low, true) => "Low (高帧率)",
            (Self::Balanced, true) => "Balanced (均衡)",
            (Self::High, true) => "High (精细)",
        }
    }

    pub fn msaa(self) -> Msaa {
        match self {
            Self::Low => Msaa::Off,
            Self::Balanced => Msaa::Sample2,
            Self::High => Msaa::Sample4,
        }
    }

    pub fn stage_shadows(self) -> bool {
        !matches!(self, Self::Low)
    }

    pub fn key_dir_shadows(self) -> bool {
        matches!(self, Self::High)
    }
}

/// 单窗 SBS 3D 光学参数与画质全局状态。
#[derive(Resource, Debug, Clone)]
pub struct StereoConfig {
    pub mode: StereoMode,
    /// 双眼瞳距（毫米，典型 `55–72 mm`，默认 `63 mm`）。
    pub ipd_mm: f32,
    /// 零视差汇聚距离（米，典型 `1.0–12.0 m`，默认 `3.5 m`）。
    pub focus_dist_m: f32,
    /// 垂直视场角（度，默认 `68°`）。
    pub fov_deg: f32,
    /// 画质档位。
    pub quality: QualityPreset,
    /// 是否无边框全屏（`F11` 切换）。
    pub fullscreen: bool,
    /// 可选目标显示器索引（`--monitor <idx>`，便于 AR 眼镜副屏直出全屏；默认 `None` 跟随当前屏）。
    pub monitor_index: Option<usize>,
    /// 内部脏标记：减少每帧不必要的组件写入。
    last_window_px: UVec2,
    last_applied_mode: Option<StereoMode>,
    last_applied_quality: Option<QualityPreset>,
}

impl Default for StereoConfig {
    fn default() -> Self {
        Self {
            mode: StereoMode::Mono,
            ipd_mm: 63.0,
            focus_dist_m: 3.5,
            fov_deg: 68.0,
            quality: QualityPreset::Balanced,
            fullscreen: false,
            monitor_index: None,
            last_window_px: UVec2::ZERO,
            last_applied_mode: None,
            last_applied_quality: None,
        }
    }
}

#[derive(Component)]
pub struct MonoCamera;

#[derive(Component)]
pub struct LeftEyeCamera;

#[derive(Component)]
pub struct RightEyeCamera;

/// 标记所有 3D 渲染相机（用于统一应用 `Msaa` 画质档位）。
#[derive(Component)]
pub struct Scene3dCamera;

/// Off-Axis 非对称视锥投影（Bevy 0.20 Reverse-Z 无穷远平面约定：`z_near → 1.0`, `z_∞ → 0.0`）。
#[derive(Debug, Clone)]
pub struct OffAxisProjection {
    pub fov_rad: f32,
    /// 当前视口物理纵横比（`viewport_w / viewport_h`）。
    pub aspect_ratio: f32,
    /// 有效纵横比倍率：`SbsFull = 1.0`；`SbsHalf = 2.0`（补偿眼镜 2× 横向拉伸）。
    pub aspect_scale: f32,
    pub near: f32,
    pub far: f32,
    /// 眼相对头中心 X 偏移（米：左眼 `-ipd/2`，右眼 `+ipd/2`）。
    pub eye_offset_x: f32,
    /// 汇聚距离（米，正值）。
    pub focus_dist: f32,
}

impl OffAxisProjection {
    pub fn new(eye_offset_x: f32, fov_deg: f32, focus_dist: f32, aspect_scale: f32) -> Self {
        Self {
            fov_rad: fov_deg.clamp(30.0, 120.0).to_radians(),
            aspect_ratio: 16.0 / 9.0,
            aspect_scale: aspect_scale.max(0.5),
            near: 0.05,
            far: 200.0,
            eye_offset_x,
            focus_dist: focus_dist.max(0.5),
        }
    }

    /// 返回近平面边界 `(left, right, bottom, top)`。
    pub fn frustum_bounds_at_near(&self) -> (f32, f32, f32, f32) {
        let top = self.near * (0.5 * self.fov_rad).tan();
        let bottom = -top;
        let eff_aspect = (self.aspect_ratio * self.aspect_scale).max(0.2);
        let half_w = top * eff_aspect;
        // 严格 Off-Axis 汇聚平移：头系 `(0, 0, -focus_dist)` 在左右眼中均精确投影到 NDC x = 0
        let shift = -self.eye_offset_x * (self.near / self.focus_dist.max(0.5));
        (-half_w + shift, half_w + shift, bottom, top)
    }

    fn matrix_from_bounds(left: f32, right: f32, bottom: f32, top: f32, near: f32) -> Mat4 {
        let x = (2.0 * near) / (right - left);
        let y = (2.0 * near) / (top - bottom);
        let a = (right + left) / (right - left);
        let b = (top + bottom) / (top - bottom);
        Mat4::from_cols(
            Vec4::new(x, 0.0, 0.0, 0.0),
            Vec4::new(0.0, y, 0.0, 0.0),
            Vec4::new(a, b, 0.0, -1.0),
            Vec4::new(0.0, 0.0, near, 0.0),
        )
    }
}

impl CameraProjection for OffAxisProjection {
    fn get_clip_from_view(&self) -> Mat4 {
        let (left, right, bottom, top) = self.frustum_bounds_at_near();
        Self::matrix_from_bounds(left, right, bottom, top, self.near)
    }

    fn get_clip_from_view_for_sub(&self, sub_view: &SubCameraView) -> Mat4 {
        let full_w = sub_view.full_size.x.max(1) as f32;
        let full_h = sub_view.full_size.y.max(1) as f32;
        let sub_w = sub_view.size.x.max(1) as f32;
        let sub_h = sub_view.size.y.max(1) as f32;
        let off_x = sub_view.offset.x;
        let off_y = full_h - (sub_view.offset.y + sub_h);

        let (left, right, bottom, top) = self.frustum_bounds_at_near();
        let w = right - left;
        let h = top - bottom;
        let l2 = left + (w * off_x) / full_w;
        let r2 = left + (w * (off_x + sub_w)) / full_w;
        let b2 = bottom + (h * off_y) / full_h;
        let t2 = bottom + (h * (off_y + sub_h)) / full_h;
        Self::matrix_from_bounds(l2, r2, b2, t2, self.near)
    }

    fn update(&mut self, width: f32, height: f32) {
        if width > 0.0 && height > 0.0 {
            self.aspect_ratio = width / height;
        }
    }

    fn far(&self) -> f32 {
        self.far
    }

    fn get_frustum_corners(&self, z_near: f32, z_far: f32) -> [Vec3A; 8] {
        let (l, r, b, t) = self.frustum_bounds_at_near();
        let sn = z_near.abs() / self.near.max(1e-5);
        let sf = z_far.abs() / self.near.max(1e-5);
        [
            Vec3A::new(r * sn, b * sn, z_near),
            Vec3A::new(r * sn, t * sn, z_near),
            Vec3A::new(l * sn, t * sn, z_near),
            Vec3A::new(l * sn, b * sn, z_near),
            Vec3A::new(r * sf, b * sf, z_far),
            Vec3A::new(r * sf, t * sf, z_far),
            Vec3A::new(l * sf, t * sf, z_far),
            Vec3A::new(l * sf, b * sf, z_far),
        ]
    }
}

/// 快捷键（`F10` 切换 Mono/SBS，`F11` 切换无边框全屏）与双目相机视口/投影/画质同步系统。
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn sync_stereo_and_quality_system(
    mut commands: Commands,
    keys: Res<ButtonInput<KeyCode>>,
    mut stereo: ResMut<StereoConfig>,
    mut q_window: Query<&mut Window, With<PrimaryWindow>>,
    mut q_mono: Query<
        (&mut Camera, &mut Projection),
        (With<MonoCamera>, Without<LeftEyeCamera>, Without<RightEyeCamera>),
    >,
    mut q_left: Query<
        (&mut Camera, &mut Transform, &mut Projection),
        (With<LeftEyeCamera>, Without<MonoCamera>, Without<RightEyeCamera>),
    >,
    mut q_right: Query<
        (&mut Camera, &mut Transform, &mut Projection),
        (With<RightEyeCamera>, Without<MonoCamera>, Without<LeftEyeCamera>),
    >,
    q_all_3d: Query<Entity, With<Scene3dCamera>>,
) {
    if keys.just_pressed(KeyCode::F10) {
        stereo.mode = stereo.mode.next();
    }
    if keys.just_pressed(KeyCode::F11) {
        stereo.fullscreen = !stereo.fullscreen;
    }

    let Ok(mut window) = q_window.single_mut() else {
        return;
    };
    let target_win_mode = if stereo.fullscreen {
        let mon = match stereo.monitor_index {
            Some(idx) => MonitorSelection::Index(idx),
            None => MonitorSelection::Current,
        };
        WindowMode::BorderlessFullscreen(mon)
    } else {
        WindowMode::Windowed
    };
    if window.mode != target_win_mode {
        window.mode = target_win_mode;
    }

    let phys_size = UVec2::new(window.physical_width(), window.physical_height());
    if phys_size.x < 4 || phys_size.y < 4 {
        return;
    }

    let is_sbs = stereo.mode.is_sbs();
    let half_w = phys_size.x / 2;
    let half_ipd_m = (stereo.ipd_mm * 0.001) * 0.5;
    let aspect_scale = match stereo.mode {
        StereoMode::SbsHalf => 2.0,
        _ => 1.0,
    };

    // 1. 同步 Mono 相机
    if let Ok((mut cam, mut proj)) = q_mono.single_mut() {
        cam.is_active = !is_sbs;
        cam.viewport = None;
        if let Projection::Perspective(ref mut p) = *proj {
            let fov_rad = stereo.fov_deg.clamp(30.0, 120.0).to_radians();
            if (p.fov - fov_rad).abs() > 1e-4 {
                p.fov = fov_rad;
            }
        }
    }

    // 2. 同步 LeftEye 相机（左半屏 `0..half_w`，负责全帧清屏）
    if let Ok((mut cam, mut tf, mut proj)) = q_left.single_mut() {
        cam.is_active = is_sbs;
        if is_sbs {
            cam.viewport = Some(Viewport {
                physical_position: UVec2::ZERO,
                physical_size: UVec2::new(half_w, phys_size.y),
                ..default()
            });
            tf.translation = Vec3::new(-half_ipd_m, 0.0, 0.0);
            let mut oa = OffAxisProjection::new(
                -half_ipd_m,
                stereo.fov_deg,
                stereo.focus_dist_m,
                aspect_scale,
            );
            oa.update(half_w as f32, phys_size.y as f32);
            *proj = Projection::custom(oa);
        }
    }

    // 3. 同步 RightEye 相机（右半屏 `half_w..phys_size.x`，不重复清屏避免抹掉左眼画面）
    if let Ok((mut cam, mut tf, mut proj)) = q_right.single_mut() {
        cam.is_active = is_sbs;
        if is_sbs {
            cam.viewport = Some(Viewport {
                physical_position: UVec2::new(half_w, 0),
                physical_size: UVec2::new(phys_size.x - half_w, phys_size.y),
                ..default()
            });
            tf.translation = Vec3::new(half_ipd_m, 0.0, 0.0);
            let mut oa = OffAxisProjection::new(
                half_ipd_m,
                stereo.fov_deg,
                stereo.focus_dist_m,
                aspect_scale,
            );
            oa.update((phys_size.x - half_w) as f32, phys_size.y as f32);
            *proj = Projection::custom(oa);
        }
    }

    // 4. 画质档位变化时统一刷新 3D 相机 MSAA
    if stereo.last_applied_quality != Some(stereo.quality) {
        let msaa = stereo.quality.msaa();
        for e in &q_all_3d {
            commands.entity(e).insert(msaa);
        }
        stereo.last_applied_quality = Some(stereo.quality);
    }

    stereo.last_window_px = phys_size;
    stereo.last_applied_mode = Some(stereo.mode);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn project_point(mat: Mat4, p_view: Vec3) -> Vec3 {
        let clip = mat * Vec4::new(p_view.x, p_view.y, p_view.z, 1.0);
        Vec3::new(clip.x / clip.w, clip.y / clip.w, clip.z / clip.w)
    }

    #[test]
    fn off_axis_frustum_has_zero_disparity_at_focus_and_zero_vertical_disparity() {
        let ipd = 0.063f32;
        let focus = 3.5f32;
        let mut left = OffAxisProjection::new(-ipd * 0.5, 68.0, focus, 1.0);
        let mut right = OffAxisProjection::new(ipd * 0.5, 68.0, focus, 1.0);
        left.update(1920.0, 1080.0);
        right.update(1920.0, 1080.0);

        let ml = left.get_clip_from_view();
        let mr = right.get_clip_from_view();

        // 1. 汇聚平面中心点 (0, 0, -focus) 在左右眼视图系下分别是 (+ipd/2, 0, -focus) 与 (-ipd/2, 0, -focus)
        let pl_focus = project_point(ml, Vec3::new(ipd * 0.5, 0.4, -focus));
        let pr_focus = project_point(mr, Vec3::new(-ipd * 0.5, 0.4, -focus));
        assert!(
            pl_focus.x.abs() < 1e-5 && pr_focus.x.abs() < 1e-5,
            "汇聚平面应严格零水平视差：L={:.6}, R={:.6}",
            pl_focus.x,
            pr_focus.x
        );
        assert!(
            (pl_focus.y - pr_focus.y).abs() < 1e-6,
            "Off-Axis 投影必须严格零垂直视差：L_y={}, R_y={}",
            pl_focus.y,
            pr_focus.y
        );

        // 2. 近处物体 (z = -focus/2) 呈对称交叉视差（左眼偏右 x>0，右眼偏左 x<0）
        let pl_near = project_point(ml, Vec3::new(ipd * 0.5, -0.3, -focus * 0.5));
        let pr_near = project_point(mr, Vec3::new(-ipd * 0.5, -0.3, -focus * 0.5));
        assert!(pl_near.x > 0.005 && pr_near.x < -0.005);
        assert!((pl_near.x + pr_near.x).abs() < 1e-5);
        assert!((pl_near.y - pr_near.y).abs() < 1e-6);

        // 3. 远处物体 (z = -focus*2) 呈对称非交叉视差（左眼偏左 x<0，右眼偏右 x>0）
        let pl_far = project_point(ml, Vec3::new(ipd * 0.5, 0.2, -focus * 2.0));
        let pr_far = project_point(mr, Vec3::new(-ipd * 0.5, 0.2, -focus * 2.0));
        assert!(pl_far.x < -0.002 && pr_far.x > 0.002);
        assert!((pl_far.x + pr_far.x).abs() < 1e-5);
        assert!((pl_far.y - pr_far.y).abs() < 1e-6);

        // 4. Reverse-Z 深度约定：near → 1.0，无穷远 → 0.0
        let at_near = project_point(ml, Vec3::new(0.0, 0.0, -left.near));
        assert!((at_near.z - 1.0).abs() < 1e-5, "near 应映射到 Reverse-Z = 1.0，实得 {}", at_near.z);
        let at_very_far = project_point(ml, Vec3::new(0.0, 0.0, -1000.0));
        assert!(at_very_far.z >= 0.0 && at_very_far.z < 1e-3);
    }
}
