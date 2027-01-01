//! 参数化扬声器安装硬件与单源运动学链（Phase 2B）。
//!
//! - 全部 4 类物理安装方式（`FloorStand` / `WallBracket` / `CeilingRig` / `FreeMount`）均经由
//!   单一真源求值器 `evaluate_rig_kinematics` 输出 `f64` 声学中心、发射轴 `aim_rart` 及 Bevy 3D `Transform`；
//! - 保证视觉前面板 (`cabinet_transform_bevy.forward()`) 与声学发射轴 `aim_rart` 严格对齐（误差 `< 1e-5`）；
//! - 提供 `2.0 / 1.0 / 5.1 / 7.1.4 / 9.1.6` 参数化模板生成器、镜像编辑与一键瞄准 MP1 辅助函数。

use bevy::prelude::{Quat, Transform, Vec3};
use rart_core::bundle::Bundle;
use serde::{Deserialize, Serialize};

use crate::coords::{bevy_to_rart_vec3, rart_to_bevy_vec3};
use crate::room_pack::{bundle_bbox_rart, floor_z_below, FloorWalkGrid};
use crate::speakers::{SpeakerLayoutMode, SpeakerRole, SpeakerVisualKind};

// ── 物理限位常量 ──
pub const FLOOR_STAND_HEIGHT_MIN_M: f32 = 0.30;
pub const FLOOR_STAND_HEIGHT_MAX_M: f32 = 2.40;
pub const FLOOR_STAND_TILT_MIN_DEG: f32 = -25.0;
pub const FLOOR_STAND_TILT_MAX_DEG: f32 = 25.0;
pub const FLOOR_STAND_BASE_RADIUS_MIN_M: f32 = 0.14;
pub const FLOOR_STAND_BASE_RADIUS_MAX_M: f32 = 0.45;

pub const WALL_ARM_MIN_M: f32 = 0.08;
pub const WALL_ARM_MAX_M: f32 = 0.85;
pub const WALL_PAN_MIN_DEG: f32 = -80.0;
pub const WALL_PAN_MAX_DEG: f32 = 80.0;
pub const WALL_TILT_MIN_DEG: f32 = -45.0;
pub const WALL_TILT_MAX_DEG: f32 = 20.0;
pub const WALL_CLEARANCE_M: f32 = 0.025;

pub const CEILING_DROP_MIN_M: f32 = 0.15;
pub const CEILING_DROP_MAX_M: f32 = 8.0;
pub const CEILING_TILT_MIN_DEG: f32 = -65.0;
pub const CEILING_TILT_MAX_DEG: f32 = 15.0;
pub const CEILING_CLEARANCE_M: f32 = 0.025;

/// 参数化安装硬件类型（支持落地架 / 壁挂支架 / 天花吊挂 / 自由六自由度摆位）。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum MountAssembly {
    FloorStand {
        anchor_rart: [f64; 3],
        stand_height_m: f32,
        yaw_deg: f32,
        tilt_deg: f32,
        base_radius_m: f32,
    },
    WallBracket {
        anchor_rart: [f64; 3],
        wall_normal_rart: [f64; 3],
        arm_length_m: f32,
        pan_deg: f32,
        tilt_deg: f32,
    },
    CeilingRig {
        ceiling_anchor_rart: [f64; 3],
        drop_length_m: f32,
        yaw_deg: f32,
        tilt_deg: f32,
        dual_wire: bool,
    },
    FreeMount {
        acoustic_pos_rart: [f64; 3],
        yaw_deg: f32,
        pitch_deg: f32,
        roll_deg: f32,
    },
}

impl MountAssembly {
    pub fn kind_tag(&self) -> &'static str {
        match self {
            Self::FloorStand { .. } => "FloorStand",
            Self::WallBracket { .. } => "WallBracket",
            Self::CeilingRig { .. } => "CeilingRig",
            Self::FreeMount { .. } => "FreeMount",
        }
    }

    pub fn kind_label(&self, is_zh: bool) -> &'static str {
        match (self, is_zh) {
            (Self::FloorStand { .. }, false) => "Floor Stand",
            (Self::WallBracket { .. }, false) => "Wall Bracket",
            (Self::CeilingRig { .. }, false) => "Ceiling Rig",
            (Self::FreeMount { .. }, false) => "Free Mount",
            (Self::FloorStand { .. }, true) => "落地支架",
            (Self::WallBracket { .. }, true) => "壁挂支架",
            (Self::CeilingRig { .. }, true) => "天花吊挂",
            (Self::FreeMount { .. }, true) => "自由摆位",
        }
    }

    /// 施加当前安装件的物理几何限位（包含壁挂动态最小臂长防穿墙）。
    pub fn clamp_to_limits(&mut self, extents: [f32; 3]) {
        match self {
            Self::FloorStand {
                stand_height_m,
                yaw_deg,
                tilt_deg,
                base_radius_m,
                ..
            } => {
                *stand_height_m =
                    stand_height_m.clamp(FLOOR_STAND_HEIGHT_MIN_M, FLOOR_STAND_HEIGHT_MAX_M);
                *yaw_deg = wrap_deg_180(*yaw_deg);
                *tilt_deg = tilt_deg.clamp(FLOOR_STAND_TILT_MIN_DEG, FLOOR_STAND_TILT_MAX_DEG);
                *base_radius_m = base_radius_m.clamp(
                    FLOOR_STAND_BASE_RADIUS_MIN_M,
                    FLOOR_STAND_BASE_RADIUS_MAX_M,
                );
            }
            Self::WallBracket {
                wall_normal_rart,
                arm_length_m,
                pan_deg,
                tilt_deg,
                ..
            } => {
                *wall_normal_rart = normalize_rart_vec3(*wall_normal_rart, [1.0, 0.0, 0.0]);
                *pan_deg = pan_deg.clamp(WALL_PAN_MIN_DEG, WALL_PAN_MAX_DEG);
                *tilt_deg = tilt_deg.clamp(WALL_TILT_MIN_DEG, WALL_TILT_MAX_DEG);
                let min_arm = min_wall_arm_length(extents, *pan_deg, *tilt_deg);
                *arm_length_m = arm_length_m.clamp(min_arm, WALL_ARM_MAX_M);
            }
            Self::CeilingRig {
                drop_length_m,
                yaw_deg,
                tilt_deg,
                ..
            } => {
                *drop_length_m = drop_length_m.clamp(CEILING_DROP_MIN_M, CEILING_DROP_MAX_M);
                *yaw_deg = wrap_deg_180(*yaw_deg);
                *tilt_deg = tilt_deg.clamp(CEILING_TILT_MIN_DEG, CEILING_TILT_MAX_DEG);
            }
            Self::FreeMount {
                yaw_deg,
                pitch_deg,
                roll_deg,
                ..
            } => {
                *yaw_deg = wrap_deg_180(*yaw_deg);
                *pitch_deg = pitch_deg.clamp(-85.0, 85.0);
                *roll_deg = wrap_deg_180(*roll_deg);
            }
        }
    }
}

/// 单个可序列化扬声器装配节点（声学 + 3D 视觉 + 支架硬件的唯一权威模型）。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SpeakerRigNode {
    pub id: String,
    pub label: String,
    pub role: SpeakerRole,
    pub visual_kind: SpeakerVisualKind,
    #[serde(default)]
    pub speaker_key: Option<String>,
    pub gain_db: f64,
    #[serde(default)]
    pub channel_route: Option<u8>,
    #[serde(default)]
    pub mirror_pair_id: Option<String>,
    pub mount: MountAssembly,
}

/// 运动学求值结果（同时驱动 `rart-spatial::Scene` 声学与 `speakers.rs` 3D 渲染与碰撞盒）。
#[derive(Debug, Clone)]
pub struct EvaluatedRig {
    pub id: String,
    pub label: String,
    pub role: SpeakerRole,
    pub visual_kind: SpeakerVisualKind,
    /// 声学发射中心（RART Z-up，米）。
    pub acoustic_pos_rart: [f64; 3],
    /// 声学主轴单位向量（RART Z-up）。
    pub aim_rart: [f64; 3],
    /// 参考接地/支撑点（RART Z-up，米）。
    pub floor_pos_rart: [f64; 3],
    /// 位于声学中心的完整 3D Bevy 变换（局部 `-Z` 严格对齐 `aim_rart`，误差 `< 1e-5`）。
    pub cabinet_transform_bevy: Transform,
    /// 箱体几何中心（Bevy Y-up，供 OBB 碰撞、零穿模校验与 3D 拾取使用）。
    pub obb_center_bevy: Vec3,
    /// 箱体半尺寸 `[w/2, h/2, d/2]`（Bevy 局部系）。
    pub obb_half_extents_bevy: Vec3,
    /// 箱体完整 3D 旋转（与 `cabinet_transform_bevy.rotation` 相同）。
    pub obb_rotation_bevy: Quat,
    /// 从声学中心指向箱体几何中心的局部偏移（Bevy 局部系）。
    pub acoustic_to_cabinet_local: Vec3,
    /// 支架固定锚点（地板底座中心 / 墙面法兰中心 / 天花吊点，Bevy Y-up）。
    pub anchor_bevy: Vec3,
    /// 支架与箱体衔接支点（托盘/球头/吊轭位置，Bevy Y-up）。
    pub pivot_bevy: Vec3,
    /// 壁挂墙面法线（Bevy Y-up，指向室内）。
    pub wall_normal_bevy: Option<Vec3>,
    /// 落地架底座半径（米）。
    pub base_radius_m: f32,
    /// 天花吊挂是否使用双钢索。
    pub dual_wire: bool,
}

/// 返回与 `speakers.rs` 1:1 物理尺寸一致的箱体完整尺寸 `[width, height, depth]`（米）。
pub fn cabinet_extents_m(kind: SpeakerVisualKind, role: SpeakerRole) -> [f32; 3] {
    match role {
        SpeakerRole::CompactSubwoofer => [0.48, 0.52, 0.52],
        SpeakerRole::HeightMonitor => [0.24, 0.34, 0.24],
        SpeakerRole::SubwooferStack => [0.734, 1.128, 0.758],
        SpeakerRole::LineArrayTop => [0.762, 1.40, 0.52],
        SpeakerRole::FullRange => match kind {
            SpeakerVisualKind::OmniSphere => [0.48, 0.48, 0.48],
            SpeakerVisualKind::JblL100ClassicMkii => [0.3896, 0.6365, 0.3715],
            SpeakerVisualKind::Jbl4367 => [0.560, 0.941, 0.425],
            SpeakerVisualKind::JblVtxA8B18LineArray | SpeakerVisualKind::GenericMonitor => {
                [0.30, 0.50, 0.32]
            }
        },
    }
}

/// 返回从**声学发射中心**指向**箱体几何中心**的局部坐标偏移（Bevy 局部系：`+Y` 向上，`-Z` 向前）。
///
/// 例如 JBL 4367 的 HDI 号角/分频声学中心高于箱体几何中心 `0.22 m`，因此箱体几何中心位于声学中心下方 `-0.22 m`。
pub fn acoustic_to_cabinet_center_offset_local(
    kind: SpeakerVisualKind,
    role: SpeakerRole,
) -> Vec3 {
    match role {
        SpeakerRole::CompactSubwoofer
        | SpeakerRole::HeightMonitor
        | SpeakerRole::SubwooferStack
        | SpeakerRole::LineArrayTop => Vec3::ZERO,
        SpeakerRole::FullRange => match kind {
            SpeakerVisualKind::OmniSphere => Vec3::ZERO,
            SpeakerVisualKind::JblL100ClassicMkii => Vec3::new(0.0, -0.12, 0.0),
            SpeakerVisualKind::Jbl4367 => Vec3::new(0.0, -0.22, 0.0),
            SpeakerVisualKind::JblVtxA8B18LineArray | SpeakerVisualKind::GenericMonitor => {
                Vec3::new(0.0, -0.11, 0.0)
            }
        },
    }
}

/// 计算壁挂支架在指定水平偏转 `pan_deg` 与俯仰 `tilt_deg` 下的最小安全臂长（米），
/// 从几何解析上确保箱体 8 个角点永远不会穿透 `anchor_rart` 所在的墙平面！
pub fn min_wall_arm_length(extents: [f32; 3], pan_deg: f32, tilt_deg: f32) -> f32 {
    let hx = extents[0] * 0.5;
    let hy = extents[1] * 0.5;
    let hz = extents[2] * 0.5;
    let p = pan_deg.clamp(WALL_PAN_MIN_DEG, WALL_PAN_MAX_DEG).to_radians();
    let t = tilt_deg
        .clamp(WALL_TILT_MIN_DEG, WALL_TILT_MAX_DEG)
        .to_radians();
    let half_proj = hx * p.sin().abs()
        + hy * (p.cos() * t.sin()).abs()
        + hz * (p.cos() * t.cos()).abs();
    (half_proj + WALL_CLEARANCE_M).clamp(WALL_ARM_MIN_M, WALL_ARM_MAX_M)
}

/// 精确计算任意 3D 旋转箱体沿给定单位法线方向 `normal_bevy` 的半投影厚度。
#[inline]
pub fn obb_half_projection_along(rot: Quat, half_extents: Vec3, normal_bevy: Vec3) -> f32 {
    let n = normal_bevy.normalize_or(Vec3::Y);
    let ax = rot * Vec3::X;
    let ay = rot * Vec3::Y;
    let az = rot * Vec3::Z;
    half_extents.x * ax.dot(n).abs()
        + half_extents.y * ay.dot(n).abs()
        + half_extents.z * az.dot(n).abs()
}

/// 将任意角度归一化至 `(-180.0, 180.0]`。
#[inline]
pub fn wrap_deg_180(mut deg: f32) -> f32 {
    if !deg.is_finite() {
        return 0.0;
    }
    deg = deg.rem_euclid(360.0);
    if deg > 180.0 {
        deg -= 360.0;
    }
    deg
}

#[inline]
pub fn wrap_deg_180_f64(mut deg: f64) -> f64 {
    if !deg.is_finite() {
        return 0.0;
    }
    deg = deg.rem_euclid(360.0);
    if deg > 180.0 {
        deg -= 360.0;
    }
    deg
}

#[inline]
fn normalize_rart_vec3(v: [f64; 3], fallback: [f64; 3]) -> [f64; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len > 1e-9 && len.is_finite() {
        [v[0] / len, v[1] / len, v[2] / len]
    } else {
        fallback
    }
}

/// 由 RART 偏航 `yaw_deg`（绕 `+Z` 左转为正）、仰角 `tilt_deg`（抬头 `+Z` 为正）和横滚 `roll_deg`（绕前轴右倾为正）
/// 构造精确匹配的 `(aim_rart, rot_bevy)`，严格保证 `bevy_to_rart_vec3(rot_bevy * Vec3::NEG_Z) == aim_rart`（`< 1e-6`）。
#[inline]
pub fn aim_and_rot_from_yaw_tilt_roll(
    yaw_deg: f64,
    tilt_deg: f64,
    roll_deg: f64,
) -> ([f64; 3], Quat) {
    let y = yaw_deg.to_radians();
    let t = tilt_deg.to_radians();
    let r = roll_deg.to_radians();
    let aim_rart = [y.cos() * t.cos(), y.sin() * t.cos(), t.sin()];
    // Bevy 局部 `-Z` 为前，绕 +Y 转 yaw，再绕局部 +X 转 +tilt 使 -Z 抬头，最后绕局部 +Z 转 -roll（对应 RART 绕 +X 右倾）
    let rot_bevy = (Quat::from_rotation_y(y as f32)
        * Quat::from_rotation_x(t as f32)
        * Quat::from_rotation_z(-r as f32))
    .normalize();
    (aim_rart, rot_bevy)
}

/// 从 RART 单位方向提取 `(yaw_deg, tilt_deg)`（与 `aim_and_rot_from_yaw_tilt_roll` 严格互逆）。
#[inline]
pub fn yaw_tilt_deg_from_aim_rart(aim_rart: [f64; 3]) -> (f64, f64) {
    let a = normalize_rart_vec3(aim_rart, [1.0, 0.0, 0.0]);
    let tilt_deg = a[2].clamp(-1.0, 1.0).asin().to_degrees();
    let horiz = a[0].hypot(a[1]);
    let yaw_deg = if horiz > 1e-9 {
        a[1].atan2(a[0]).to_degrees()
    } else {
        0.0
    };
    (wrap_deg_180_f64(yaw_deg), tilt_deg)
}

/// 单源运动学求值器：由 `SpeakerRigNode` 唯一确定声学坐标、发射主轴、3D 视觉变换与支架锚点。
pub fn evaluate_rig_kinematics(rig: &SpeakerRigNode) -> EvaluatedRig {
    let extents = cabinet_extents_m(rig.visual_kind, rig.role);
    let half_extents = Vec3::from_array(extents) * 0.5;
    let ac_to_cab_local = acoustic_to_cabinet_center_offset_local(rig.visual_kind, rig.role);

    match &rig.mount {
        MountAssembly::FloorStand {
            anchor_rart,
            stand_height_m,
            yaw_deg,
            tilt_deg,
            base_radius_m,
        } => {
            let stand_h = stand_height_m.clamp(FLOOR_STAND_HEIGHT_MIN_M, FLOOR_STAND_HEIGHT_MAX_M);
            let yaw = wrap_deg_180(*yaw_deg) as f64;
            let tilt = tilt_deg.clamp(FLOOR_STAND_TILT_MIN_DEG, FLOOR_STAND_TILT_MAX_DEG) as f64;
            let base_r = base_radius_m.clamp(
                FLOOR_STAND_BASE_RADIUS_MIN_M,
                FLOOR_STAND_BASE_RADIUS_MAX_M,
            );
            let (aim_rart, rot_bevy) = aim_and_rot_from_yaw_tilt_roll(yaw, tilt, 0.0);

            let half_vert = obb_half_projection_along(rot_bevy, half_extents, Vec3::Y);
            let anchor_bevy = rart_to_bevy_vec3(*anchor_rart);
            let pivot_bevy = anchor_bevy + Vec3::Y * stand_h;
            let obb_center_bevy = pivot_bevy + Vec3::Y * (half_vert + 0.015);
            let ac_to_cab_world = rot_bevy * ac_to_cab_local;
            let acoustic_bevy = obb_center_bevy - ac_to_cab_world;
            let acoustic_pos_rart = bevy_to_rart_vec3(acoustic_bevy);

            EvaluatedRig {
                id: rig.id.clone(),
                label: rig.label.clone(),
                role: rig.role,
                visual_kind: rig.visual_kind,
                acoustic_pos_rart,
                aim_rart,
                floor_pos_rart: *anchor_rart,
                cabinet_transform_bevy: Transform::from_translation(acoustic_bevy)
                    .with_rotation(rot_bevy),
                obb_center_bevy,
                obb_half_extents_bevy: half_extents,
                obb_rotation_bevy: rot_bevy,
                acoustic_to_cabinet_local: ac_to_cab_local,
                anchor_bevy,
                pivot_bevy,
                wall_normal_bevy: None,
                base_radius_m: base_r,
                dual_wire: false,
            }
        }
        MountAssembly::WallBracket {
            anchor_rart,
            wall_normal_rart,
            arm_length_m,
            pan_deg,
            tilt_deg,
        } => {
            let n_rart = normalize_rart_vec3(*wall_normal_rart, [1.0, 0.0, 0.0]);
            let n_bevy = rart_to_bevy_vec3(n_rart).normalize_or(Vec3::NEG_Z);
            let pan = pan_deg.clamp(WALL_PAN_MIN_DEG, WALL_PAN_MAX_DEG);
            let tilt = tilt_deg.clamp(WALL_TILT_MIN_DEG, WALL_TILT_MAX_DEG);

            let base_yaw_deg = if n_rart[0].hypot(n_rart[1]) > 1e-6 {
                n_rart[1].atan2(n_rart[0]).to_degrees()
            } else {
                0.0
            };
            let total_yaw_deg = wrap_deg_180_f64(base_yaw_deg + pan as f64);
            let (aim_rart, rot_bevy) = aim_and_rot_from_yaw_tilt_roll(total_yaw_deg, tilt as f64, 0.0);

            // 动态防穿墙最小臂长：同时满足解析公式与真实斜墙法向投影
            let exact_min_arm =
                (obb_half_projection_along(rot_bevy, half_extents, n_bevy) + WALL_CLEARANCE_M)
                    .max(min_wall_arm_length(extents, pan, tilt))
                    .clamp(WALL_ARM_MIN_M, WALL_ARM_MAX_M);
            let arm = arm_length_m.clamp(exact_min_arm, WALL_ARM_MAX_M);

            let anchor_bevy = rart_to_bevy_vec3(*anchor_rart);
            let pivot_bevy = anchor_bevy + n_bevy * arm;
            let obb_center_bevy = pivot_bevy;
            let acoustic_bevy = obb_center_bevy - rot_bevy * ac_to_cab_local;
            let acoustic_pos_rart = bevy_to_rart_vec3(acoustic_bevy);

            EvaluatedRig {
                id: rig.id.clone(),
                label: rig.label.clone(),
                role: rig.role,
                visual_kind: rig.visual_kind,
                acoustic_pos_rart,
                aim_rart,
                floor_pos_rart: *anchor_rart,
                cabinet_transform_bevy: Transform::from_translation(acoustic_bevy)
                    .with_rotation(rot_bevy),
                obb_center_bevy,
                obb_half_extents_bevy: half_extents,
                obb_rotation_bevy: rot_bevy,
                acoustic_to_cabinet_local: ac_to_cab_local,
                anchor_bevy,
                pivot_bevy,
                wall_normal_bevy: Some(n_bevy),
                base_radius_m: 0.0,
                dual_wire: false,
            }
        }
        MountAssembly::CeilingRig {
            ceiling_anchor_rart,
            drop_length_m,
            yaw_deg,
            tilt_deg,
            dual_wire,
        } => {
            let drop = drop_length_m.clamp(CEILING_DROP_MIN_M, CEILING_DROP_MAX_M);
            let yaw = wrap_deg_180(*yaw_deg) as f64;
            let tilt = tilt_deg.clamp(CEILING_TILT_MIN_DEG, CEILING_TILT_MAX_DEG) as f64;
            let (aim_rart, rot_bevy) = aim_and_rot_from_yaw_tilt_roll(yaw, tilt, 0.0);

            let half_vert = obb_half_projection_along(rot_bevy, half_extents, Vec3::Y);
            let anchor_bevy = rart_to_bevy_vec3(*ceiling_anchor_rart);
            let pivot_bevy = anchor_bevy - Vec3::Y * drop;
            let obb_center_bevy = pivot_bevy - Vec3::Y * (half_vert + CEILING_CLEARANCE_M);
            let acoustic_bevy = obb_center_bevy - rot_bevy * ac_to_cab_local;
            let acoustic_pos_rart = bevy_to_rart_vec3(acoustic_bevy);
            let floor_pos_rart = [
                ceiling_anchor_rart[0],
                ceiling_anchor_rart[1],
                (obb_center_bevy.y - half_vert) as f64,
            ];

            EvaluatedRig {
                id: rig.id.clone(),
                label: rig.label.clone(),
                role: rig.role,
                visual_kind: rig.visual_kind,
                acoustic_pos_rart,
                aim_rart,
                floor_pos_rart,
                cabinet_transform_bevy: Transform::from_translation(acoustic_bevy)
                    .with_rotation(rot_bevy),
                obb_center_bevy,
                obb_half_extents_bevy: half_extents,
                obb_rotation_bevy: rot_bevy,
                acoustic_to_cabinet_local: ac_to_cab_local,
                anchor_bevy,
                pivot_bevy,
                wall_normal_bevy: None,
                base_radius_m: 0.0,
                dual_wire: *dual_wire,
            }
        }
        MountAssembly::FreeMount {
            acoustic_pos_rart,
            yaw_deg,
            pitch_deg,
            roll_deg,
        } => {
            let yaw = wrap_deg_180(*yaw_deg) as f64;
            let pitch = pitch_deg.clamp(-85.0, 85.0) as f64;
            let roll = wrap_deg_180(*roll_deg) as f64;
            let (aim_rart, rot_bevy) = aim_and_rot_from_yaw_tilt_roll(yaw, pitch, roll);

            let acoustic_bevy = rart_to_bevy_vec3(*acoustic_pos_rart);
            let obb_center_bevy = acoustic_bevy + rot_bevy * ac_to_cab_local;
            let half_vert = obb_half_projection_along(rot_bevy, half_extents, Vec3::Y);
            let floor_pos_rart = [
                acoustic_pos_rart[0],
                acoustic_pos_rart[1],
                (obb_center_bevy.y - half_vert) as f64,
            ];

            EvaluatedRig {
                id: rig.id.clone(),
                label: rig.label.clone(),
                role: rig.role,
                visual_kind: rig.visual_kind,
                acoustic_pos_rart: *acoustic_pos_rart,
                aim_rart,
                floor_pos_rart,
                cabinet_transform_bevy: Transform::from_translation(acoustic_bevy)
                    .with_rotation(rot_bevy),
                obb_center_bevy,
                obb_half_extents_bevy: half_extents,
                obb_rotation_bevy: rot_bevy,
                acoustic_to_cabinet_local: ac_to_cab_local,
                anchor_bevy: rart_to_bevy_vec3(floor_pos_rart),
                pivot_bevy: obb_center_bevy,
                wall_normal_bevy: None,
                base_radius_m: 0.0,
                dual_wire: false,
            }
        }
    }
}

/// 纯世界坐标平移逆运动学：仅移动箱体几何中心 `new_obb_center_bevy`（大地坐标系 XYZ），
/// 严格锁定所有姿态角（`yaw/pan/tilt/pitch/roll`）不变。
pub fn apply_world_translation_to_rig(rig: &mut SpeakerRigNode, new_obb_center_bevy: Vec3) {
    let extents = cabinet_extents_m(rig.visual_kind, rig.role);
    let half_extents = Vec3::from_array(extents) * 0.5;
    let ac_to_cab_local = acoustic_to_cabinet_center_offset_local(rig.visual_kind, rig.role);
    let new_obb_rart = bevy_to_rart_vec3(new_obb_center_bevy);

    match &mut rig.mount {
        MountAssembly::FloorStand {
            anchor_rart,
            stand_height_m,
            yaw_deg,
            tilt_deg,
            ..
        } => {
            let (_, rot_bevy) =
                aim_and_rot_from_yaw_tilt_roll(*yaw_deg as f64, *tilt_deg as f64, 0.0);
            let half_vert = obb_half_projection_along(rot_bevy, half_extents, Vec3::Y);
            anchor_rart[0] = new_obb_rart[0];
            anchor_rart[1] = new_obb_rart[1];
            let desired_stand_h = (new_obb_rart[2] - anchor_rart[2]) as f32 - half_vert - 0.015;
            *stand_height_m =
                desired_stand_h.clamp(FLOOR_STAND_HEIGHT_MIN_M, FLOOR_STAND_HEIGHT_MAX_M);
        }
        MountAssembly::WallBracket {
            anchor_rart,
            wall_normal_rart,
            arm_length_m,
            pan_deg,
            tilt_deg,
        } => {
            let n_rart = normalize_rart_vec3(*wall_normal_rart, [1.0, 0.0, 0.0]);
            let delta = [
                new_obb_rart[0] - anchor_rart[0],
                new_obb_rart[1] - anchor_rart[1],
                new_obb_rart[2] - anchor_rart[2],
            ];
            let proj_n = delta[0] * n_rart[0] + delta[1] * n_rart[1] + delta[2] * n_rart[2];
            let min_arm = min_wall_arm_length(extents, *pan_deg, *tilt_deg);
            *arm_length_m = (proj_n as f32).clamp(min_arm, WALL_ARM_MAX_M);
            anchor_rart[0] += delta[0] - proj_n * n_rart[0];
            anchor_rart[1] += delta[1] - proj_n * n_rart[1];
            anchor_rart[2] += delta[2] - proj_n * n_rart[2];
        }
        MountAssembly::CeilingRig {
            ceiling_anchor_rart,
            drop_length_m,
            yaw_deg,
            tilt_deg,
            ..
        } => {
            let (_, rot_bevy) =
                aim_and_rot_from_yaw_tilt_roll(*yaw_deg as f64, *tilt_deg as f64, 0.0);
            let half_vert = obb_half_projection_along(rot_bevy, half_extents, Vec3::Y);
            ceiling_anchor_rart[0] = new_obb_rart[0];
            ceiling_anchor_rart[1] = new_obb_rart[1];
            let desired_drop =
                (ceiling_anchor_rart[2] - new_obb_rart[2]) as f32 - half_vert - CEILING_CLEARANCE_M;
            *drop_length_m = desired_drop.clamp(CEILING_DROP_MIN_M, CEILING_DROP_MAX_M);
        }
        MountAssembly::FreeMount {
            acoustic_pos_rart,
            yaw_deg,
            pitch_deg,
            roll_deg,
        } => {
            let (_, rot_bevy) = aim_and_rot_from_yaw_tilt_roll(
                *yaw_deg as f64,
                *pitch_deg as f64,
                *roll_deg as f64,
            );
            let new_ac_bevy = new_obb_center_bevy - rot_bevy * ac_to_cab_local;
            *acoustic_pos_rart = bevy_to_rart_vec3(new_ac_bevy);
        }
    }
    rig.mount.clamp_to_limits(extents);
}

/// 纯箱体自身局部坐标系旋转：仅更新姿态角，严格锁定落地/墙面/吊装锚点与高度不漂移。
/// - 2-DOF 支架（`FloorStand`/`WallBracket`/`CeilingRig`）：红环（局部 X）纯改俯仰 `tilt_deg`，
///   绿环（局部 Y）纯改水平偏航 `yaw_deg`/`pan_deg`，避免交叉耦合或锚点滑移；
/// - 3-DOF `FreeMount`：直接采用局部旋转四元数 `new_rot_bevy` 提取 `(yaw, pitch, roll)`。
pub fn apply_local_rotation_to_rig(
    rig: &mut SpeakerRigNode,
    local_axis: Vec3,
    delta_rad: f32,
    new_rot_bevy: Quat,
) {
    let extents = cabinet_extents_m(rig.visual_kind, rig.role);
    let delta_deg = delta_rad.to_degrees();

    match &mut rig.mount {
        MountAssembly::FloorStand {
            yaw_deg, tilt_deg, ..
        } => {
            if local_axis.x.abs() >= local_axis.y.abs() && local_axis.x.abs() > 0.5 {
                let d = delta_deg * local_axis.x.signum();
                *tilt_deg = (*tilt_deg + d).clamp(FLOOR_STAND_TILT_MIN_DEG, FLOOR_STAND_TILT_MAX_DEG);
            } else if local_axis.y.abs() > 0.5 {
                let d = delta_deg * local_axis.y.signum();
                *yaw_deg = wrap_deg_180(*yaw_deg + d);
            }
        }
        MountAssembly::WallBracket {
            pan_deg, tilt_deg, ..
        } => {
            if local_axis.x.abs() >= local_axis.y.abs() && local_axis.x.abs() > 0.5 {
                let d = delta_deg * local_axis.x.signum();
                *tilt_deg = (*tilt_deg + d).clamp(WALL_TILT_MIN_DEG, WALL_TILT_MAX_DEG);
            } else if local_axis.y.abs() > 0.5 {
                let d = delta_deg * local_axis.y.signum();
                *pan_deg = (*pan_deg + d).clamp(WALL_PAN_MIN_DEG, WALL_PAN_MAX_DEG);
            }
        }
        MountAssembly::CeilingRig {
            yaw_deg, tilt_deg, ..
        } => {
            if local_axis.x.abs() >= local_axis.y.abs() && local_axis.x.abs() > 0.5 {
                let d = delta_deg * local_axis.x.signum();
                *tilt_deg = (*tilt_deg + d).clamp(CEILING_TILT_MIN_DEG, CEILING_TILT_MAX_DEG);
            } else if local_axis.y.abs() > 0.5 {
                let d = delta_deg * local_axis.y.signum();
                *yaw_deg = wrap_deg_180(*yaw_deg + d);
            }
        }
        MountAssembly::FreeMount {
            yaw_deg,
            pitch_deg,
            roll_deg,
            ..
        } => {
            let new_aim_rart = bevy_to_rart_vec3(new_rot_bevy * Vec3::NEG_Z);
            let (new_yaw, new_tilt) = yaw_tilt_deg_from_aim_rart(new_aim_rart);
            let (_, _, z_rot) = new_rot_bevy.to_euler(bevy::math::EulerRot::YXZ);
            *yaw_deg = wrap_deg_180(new_yaw as f32);
            *pitch_deg = (new_tilt as f32).clamp(-85.0, 85.0);
            *roll_deg = wrap_deg_180(-z_rot.to_degrees());
        }
    }
    rig.mount.clamp_to_limits(extents);
}

/// 逆运动学辅助：将 3D Gizmo 拖拽后的世界位姿（声学中心 + 发射轴 + 可选横滚角）干净映射回支架参数并限位。
#[allow(dead_code)]
pub fn apply_world_transform_to_rig(
    rig: &mut SpeakerRigNode,
    new_acoustic_pos_rart: [f64; 3],
    new_aim_rart: [f64; 3],
    new_roll_deg: Option<f32>,
) {
    let extents = cabinet_extents_m(rig.visual_kind, rig.role);
    let half_extents = Vec3::from_array(extents) * 0.5;
    let ac_to_cab_local = acoustic_to_cabinet_center_offset_local(rig.visual_kind, rig.role);
    let (new_yaw, new_tilt) = yaw_tilt_deg_from_aim_rart(new_aim_rart);
    let new_ac_bevy = rart_to_bevy_vec3(new_acoustic_pos_rart);

    match &mut rig.mount {
        MountAssembly::FloorStand {
            anchor_rart,
            stand_height_m,
            yaw_deg,
            tilt_deg,
            ..
        } => {
            *yaw_deg = wrap_deg_180(new_yaw as f32);
            *tilt_deg = (new_tilt as f32).clamp(FLOOR_STAND_TILT_MIN_DEG, FLOOR_STAND_TILT_MAX_DEG);
            let (_, rot_bevy) =
                aim_and_rot_from_yaw_tilt_roll(*yaw_deg as f64, *tilt_deg as f64, 0.0);
            let obb_center_bevy = new_ac_bevy + rot_bevy * ac_to_cab_local;
            let half_vert = obb_half_projection_along(rot_bevy, half_extents, Vec3::Y);
            let new_obb_rart = bevy_to_rart_vec3(obb_center_bevy);
            anchor_rart[0] = new_obb_rart[0];
            anchor_rart[1] = new_obb_rart[1];
            let desired_stand_h = (new_obb_rart[2] - anchor_rart[2]) as f32 - half_vert - 0.015;
            *stand_height_m =
                desired_stand_h.clamp(FLOOR_STAND_HEIGHT_MIN_M, FLOOR_STAND_HEIGHT_MAX_M);
        }
        MountAssembly::WallBracket {
            anchor_rart,
            wall_normal_rart,
            arm_length_m,
            pan_deg,
            tilt_deg,
        } => {
            let n_rart = normalize_rart_vec3(*wall_normal_rart, [1.0, 0.0, 0.0]);
            let base_yaw_deg = if n_rart[0].hypot(n_rart[1]) > 1e-6 {
                n_rart[1].atan2(n_rart[0]).to_degrees()
            } else {
                0.0
            };
            let rel_pan = wrap_deg_180_f64(new_yaw - base_yaw_deg) as f32;
            *pan_deg = rel_pan.clamp(WALL_PAN_MIN_DEG, WALL_PAN_MAX_DEG);
            *tilt_deg = (new_tilt as f32).clamp(WALL_TILT_MIN_DEG, WALL_TILT_MAX_DEG);
            let (_, rot_bevy) = aim_and_rot_from_yaw_tilt_roll(
                wrap_deg_180_f64(base_yaw_deg + *pan_deg as f64),
                *tilt_deg as f64,
                0.0,
            );
            let obb_center_bevy = new_ac_bevy + rot_bevy * ac_to_cab_local;
            let obb_rart = bevy_to_rart_vec3(obb_center_bevy);
            // 将位移分解为沿墙面法线（臂长）与沿墙面切向（滑动法兰锚点）
            let delta = [
                obb_rart[0] - anchor_rart[0],
                obb_rart[1] - anchor_rart[1],
                obb_rart[2] - anchor_rart[2],
            ];
            let proj_n = delta[0] * n_rart[0] + delta[1] * n_rart[1] + delta[2] * n_rart[2];
            let min_arm = min_wall_arm_length(extents, *pan_deg, *tilt_deg);
            *arm_length_m = (proj_n as f32).clamp(min_arm, WALL_ARM_MAX_M);
            // 沿墙切向更新 anchor_rart
            anchor_rart[0] += delta[0] - proj_n * n_rart[0];
            anchor_rart[1] += delta[1] - proj_n * n_rart[1];
            anchor_rart[2] += delta[2] - proj_n * n_rart[2];
        }
        MountAssembly::CeilingRig {
            ceiling_anchor_rart,
            drop_length_m,
            yaw_deg,
            tilt_deg,
            ..
        } => {
            *yaw_deg = wrap_deg_180(new_yaw as f32);
            *tilt_deg = (new_tilt as f32).clamp(CEILING_TILT_MIN_DEG, CEILING_TILT_MAX_DEG);
            let (_, rot_bevy) =
                aim_and_rot_from_yaw_tilt_roll(*yaw_deg as f64, *tilt_deg as f64, 0.0);
            let obb_center_bevy = new_ac_bevy + rot_bevy * ac_to_cab_local;
            let half_vert = obb_half_projection_along(rot_bevy, half_extents, Vec3::Y);
            let obb_rart = bevy_to_rart_vec3(obb_center_bevy);
            ceiling_anchor_rart[0] = obb_rart[0];
            ceiling_anchor_rart[1] = obb_rart[1];
            let desired_drop =
                (ceiling_anchor_rart[2] - obb_rart[2]) as f32 - half_vert - CEILING_CLEARANCE_M;
            *drop_length_m = desired_drop.clamp(CEILING_DROP_MIN_M, CEILING_DROP_MAX_M);
        }
        MountAssembly::FreeMount {
            acoustic_pos_rart,
            yaw_deg,
            pitch_deg,
            roll_deg,
        } => {
            *acoustic_pos_rart = new_acoustic_pos_rart;
            *yaw_deg = wrap_deg_180(new_yaw as f32);
            *pitch_deg = (new_tilt as f32).clamp(-85.0, 85.0);
            if let Some(r) = new_roll_deg {
                *roll_deg = wrap_deg_180(r);
            }
        }
    }
    rig.mount.clamp_to_limits(extents);
}

/// 精确计算偏航/俯仰，将扬声器声学中心瞄准目标点 `target_rart`（如 MP1 坐姿耳高），严格遵守支架限位。
pub fn aim_rig_at_target(rig: &mut SpeakerRigNode, target_rart: [f64; 3]) {
    let extents = cabinet_extents_m(rig.visual_kind, rig.role);
    // 迭代两次以消除旋转导致声学中心相对箱体中心微小位移的残差
    for _ in 0..2 {
        let eval = evaluate_rig_kinematics(rig);
        let dx = target_rart[0] - eval.acoustic_pos_rart[0];
        let dy = target_rart[1] - eval.acoustic_pos_rart[1];
        let dz = target_rart[2] - eval.acoustic_pos_rart[2];
        let len = (dx * dx + dy * dy + dz * dz).sqrt();
        if len < 1e-6 {
            return;
        }
        let aim = [dx / len, dy / len, dz / len];
        let (yaw, tilt) = yaw_tilt_deg_from_aim_rart(aim);
        match &mut rig.mount {
            MountAssembly::FloorStand {
                yaw_deg, tilt_deg, ..
            } => {
                *yaw_deg = wrap_deg_180(yaw as f32);
                *tilt_deg = (tilt as f32).clamp(FLOOR_STAND_TILT_MIN_DEG, FLOOR_STAND_TILT_MAX_DEG);
            }
            MountAssembly::WallBracket {
                wall_normal_rart,
                pan_deg,
                tilt_deg,
                arm_length_m,
                ..
            } => {
                let n = normalize_rart_vec3(*wall_normal_rart, [1.0, 0.0, 0.0]);
                let base_yaw = if n[0].hypot(n[1]) > 1e-6 {
                    n[1].atan2(n[0]).to_degrees()
                } else {
                    0.0
                };
                *pan_deg = wrap_deg_180_f64(yaw - base_yaw).clamp(
                    WALL_PAN_MIN_DEG as f64,
                    WALL_PAN_MAX_DEG as f64,
                ) as f32;
                *tilt_deg = (tilt as f32).clamp(WALL_TILT_MIN_DEG, WALL_TILT_MAX_DEG);
                let min_arm = min_wall_arm_length(extents, *pan_deg, *tilt_deg);
                if *arm_length_m < min_arm {
                    *arm_length_m = min_arm;
                }
            }
            MountAssembly::CeilingRig {
                yaw_deg, tilt_deg, ..
            } => {
                *yaw_deg = wrap_deg_180(yaw as f32);
                *tilt_deg = (tilt as f32).clamp(CEILING_TILT_MIN_DEG, CEILING_TILT_MAX_DEG);
            }
            MountAssembly::FreeMount {
                yaw_deg, pitch_deg, ..
            } => {
                *yaw_deg = wrap_deg_180(yaw as f32);
                *pitch_deg = (tilt as f32).clamp(-85.0, 85.0);
            }
        }
        rig.mount.clamp_to_limits(extents);
    }
}

/// 沿过 `stage_anchor` 且平行于 `stage_fwd` 的竖直对称面，将 `src` 的安装位姿对称镜像到 `dst`。
pub fn mirror_rig_across_stage(
    src: &SpeakerRigNode,
    dst: &mut SpeakerRigNode,
    stage_anchor: [f64; 3],
    stage_fwd: [f64; 2],
) {
    let flen = stage_fwd[0].hypot(stage_fwd[1]);
    let f = if flen > 1e-9 {
        [stage_fwd[0] / flen, stage_fwd[1] / flen]
    } else {
        [1.0, 0.0]
    };
    let n_sym = [-f[1], f[0]];
    let alpha_deg = f[1].atan2(f[0]).to_degrees();

    let reflect_pt = |p: [f64; 3]| -> [f64; 3] {
        let dx = p[0] - stage_anchor[0];
        let dy = p[1] - stage_anchor[1];
        let s = dx * n_sym[0] + dy * n_sym[1];
        [p[0] - 2.0 * s * n_sym[0], p[1] - 2.0 * s * n_sym[1], p[2]]
    };
    let reflect_vec = |v: [f64; 3]| -> [f64; 3] {
        let s = v[0] * n_sym[0] + v[1] * n_sym[1];
        [v[0] - 2.0 * s * n_sym[0], v[1] - 2.0 * s * n_sym[1], v[2]]
    };
    let reflect_yaw = |yaw_deg: f32| -> f32 {
        wrap_deg_180_f64(2.0 * alpha_deg - yaw_deg as f64) as f32
    };

    dst.mount = match &src.mount {
        MountAssembly::FloorStand {
            anchor_rart,
            stand_height_m,
            yaw_deg,
            tilt_deg,
            base_radius_m,
        } => MountAssembly::FloorStand {
            anchor_rart: reflect_pt(*anchor_rart),
            stand_height_m: *stand_height_m,
            yaw_deg: reflect_yaw(*yaw_deg),
            tilt_deg: *tilt_deg,
            base_radius_m: *base_radius_m,
        },
        MountAssembly::WallBracket {
            anchor_rart,
            wall_normal_rart,
            arm_length_m,
            pan_deg,
            tilt_deg,
        } => MountAssembly::WallBracket {
            anchor_rart: reflect_pt(*anchor_rart),
            wall_normal_rart: normalize_rart_vec3(reflect_vec(*wall_normal_rart), [1.0, 0.0, 0.0]),
            arm_length_m: *arm_length_m,
            pan_deg: -(*pan_deg),
            tilt_deg: *tilt_deg,
        },
        MountAssembly::CeilingRig {
            ceiling_anchor_rart,
            drop_length_m,
            yaw_deg,
            tilt_deg,
            dual_wire,
        } => MountAssembly::CeilingRig {
            ceiling_anchor_rart: reflect_pt(*ceiling_anchor_rart),
            drop_length_m: *drop_length_m,
            yaw_deg: reflect_yaw(*yaw_deg),
            tilt_deg: *tilt_deg,
            dual_wire: *dual_wire,
        },
        MountAssembly::FreeMount {
            acoustic_pos_rart,
            yaw_deg,
            pitch_deg,
            roll_deg,
        } => MountAssembly::FreeMount {
            acoustic_pos_rart: reflect_pt(*acoustic_pos_rart),
            yaw_deg: reflect_yaw(*yaw_deg),
            pitch_deg: *pitch_deg,
            roll_deg: -(*roll_deg),
        },
    };
    let extents = cabinet_extents_m(dst.visual_kind, dst.role);
    dst.mount.clamp_to_limits(extents);
}

#[inline]
fn clamp_axis(v: f64, lo: f64, hi: f64) -> f64 {
    if lo <= hi {
        v.clamp(lo, hi)
    } else {
        0.5 * (lo + hi)
    }
}

/// ITU 环绕声道表：`[id, az_deg (-左/+右), el_deg, is_lfe, is_height, mirror_pair]`。
pub type ItuChannelSpec = (&'static str, f64, f64, bool, bool, Option<&'static str>);

pub const ITU_51_RIG_CHANNELS: &[ItuChannelSpec] = &[
    ("FL", -30.0, 0.0, false, false, Some("FR")),
    ("FR", 30.0, 0.0, false, false, Some("FL")),
    ("C", 0.0, 0.0, false, false, None),
    ("LFE", 14.0, 0.0, true, false, None),
    ("LS", -110.0, 0.0, false, false, Some("RS")),
    ("RS", 110.0, 0.0, false, false, Some("LS")),
];

pub const ITU_714_RIG_CHANNELS: &[ItuChannelSpec] = &[
    ("FL", -30.0, 0.0, false, false, Some("FR")),
    ("FR", 30.0, 0.0, false, false, Some("FL")),
    ("C", 0.0, 0.0, false, false, None),
    ("LFE", 14.0, 0.0, true, false, None),
    ("LS", -90.0, 0.0, false, false, Some("RS")),
    ("RS", 90.0, 0.0, false, false, Some("LS")),
    ("LRS", -140.0, 0.0, false, false, Some("RRS")),
    ("RRS", 140.0, 0.0, false, false, Some("LRS")),
    ("TFL", -35.0, 42.0, false, true, Some("TFR")),
    ("TFR", 35.0, 42.0, false, true, Some("TFL")),
    ("TRL", -135.0, 42.0, false, true, Some("TRR")),
    ("TRR", 135.0, 42.0, false, true, Some("TRL")),
];

pub const ITU_916_RIG_CHANNELS: &[ItuChannelSpec] = &[
    ("FL", -30.0, 0.0, false, false, Some("FR")),
    ("FR", 30.0, 0.0, false, false, Some("FL")),
    ("C", 0.0, 0.0, false, false, None),
    ("LFE", 14.0, 0.0, true, false, None),
    ("LW", -60.0, 0.0, false, false, Some("RW")),
    ("RW", 60.0, 0.0, false, false, Some("LW")),
    ("LS", -90.0, 0.0, false, false, Some("RS")),
    ("RS", 90.0, 0.0, false, false, Some("LS")),
    ("LRS", -140.0, 0.0, false, false, Some("RRS")),
    ("RRS", 140.0, 0.0, false, false, Some("LRS")),
    ("TFL", -35.0, 42.0, false, true, Some("TFR")),
    ("TFR", 35.0, 42.0, false, true, Some("TFL")),
    ("TML", -90.0, 45.0, false, true, Some("TMR")),
    ("TMR", 90.0, 45.0, false, true, Some("TML")),
    ("TRL", -135.0, 42.0, false, true, Some("TRR")),
    ("TRR", 135.0, 42.0, false, true, Some("TRL")),
];

/// 按选定布局模板（`2.0 / 1.0 / 5.1 / 7.1.4 / 9.1.6`）生成标准参数化 `SpeakerRigNode` 列表，
/// 预关联 `mirror_pair_id` 与 1:1 `channel_route`，并精确贴合房间地板与顶棚高度。
#[allow(clippy::too_many_arguments)]
pub fn generate_template_rigs(
    bundle: &Bundle,
    fallback_floor_z: f64,
    stage_anchor_rart: [f64; 3],
    stage_fwd_rart: [f64; 2],
    mp1_target_rart: [f64; 3],
    layout_mode: SpeakerLayoutMode,
    stereo_spacing_m: f32,
    toe_in_deg: f32,
    effective_gain_db: f64,
    visual_kind: SpeakerVisualKind,
    speaker_key: Option<String>,
) -> Vec<SpeakerRigNode> {
    let (lo, hi) = bundle_bbox_rart(bundle);
    let [fx, fy] = stage_fwd_rart;
    let left_dir = [fy, -fx];
    let right_dir = [-fy, fx];
    let effective_kind = if layout_mode.is_surround()
        && visual_kind == SpeakerVisualKind::JblVtxA8B18LineArray
    {
        SpeakerVisualKind::GenericMonitor
    } else {
        visual_kind
    };

    if layout_mode.is_surround() {
        let specs = match layout_mode {
            SpeakerLayoutMode::Surround51 => ITU_51_RIG_CHANNELS,
            SpeakerLayoutMode::Atmos714 => ITU_714_RIG_CHANNELS,
            SpeakerLayoutMode::Atmos916 => ITU_916_RIG_CHANNELS,
            _ => unreachable!(),
        };
        let grid = FloorWalkGrid::build(bundle);
        let l_fwd = [-fx, -fy];
        let l_right = [l_fwd[1], -l_fwd[0]];
        let radius = 4.0f64;

        let full_ext = cabinet_extents_m(effective_kind, SpeakerRole::FullRange);
        let full_ac_off =
            acoustic_to_cabinet_center_offset_local(effective_kind, SpeakerRole::FullRange);
        // 让全频箱体声学中心默认接近听者耳高 / 经典支架高度
        let target_ac_h = effective_kind.acoustic_height_m() as f32;
        let default_stand_h = (target_ac_h + full_ac_off.y - full_ext[1] * 0.5 - 0.015)
            .clamp(FLOOR_STAND_HEIGHT_MIN_M, FLOOR_STAND_HEIGHT_MAX_M);

        let height_ext = cabinet_extents_m(effective_kind, SpeakerRole::HeightMonitor);
        let sub_ext = cabinet_extents_m(effective_kind, SpeakerRole::CompactSubwoofer);

        let mut rigs = Vec::with_capacity(specs.len());
        for (i, &(ch_id, az_deg, el_deg, is_lfe, is_height, mirror_id)) in specs.iter().enumerate()
        {
            let az = az_deg.to_radians();
            let el = el_deg.to_radians();
            let r_h = radius * el.cos();
            let dir_x = l_fwd[0] * az.cos() + l_right[0] * az.sin();
            let dir_y = l_fwd[1] * az.cos() + l_right[1] * az.sin();
            let x = clamp_axis(mp1_target_rart[0] + dir_x * r_h, lo[0] + 0.5, hi[0] - 0.5);
            let y = clamp_axis(mp1_target_rart[1] + dir_y * r_h, lo[1] + 0.5, hi[1] - 0.5);
            let fz = grid
                .floor_z_below(x, y, mp1_target_rart[2] + 2.5)
                .or_else(|| floor_z_below(bundle, x, y, mp1_target_rart[2] + 2.5))
                .unwrap_or(fallback_floor_z)
                .max(lo[2]);

            let (role, mount) = if is_height {
                let ceil_z = grid
                    .ceiling_z_above(x, y, fz + 1.5)
                    .unwrap_or(hi[2])
                    .min(hi[2]);
                let desired_ac_z =
                    clamp_axis(mp1_target_rart[2] + radius * el.sin(), fz + 1.8, ceil_z - 0.45);
                let drop = ((ceil_z - desired_ac_z) as f32 - height_ext[1] * 0.5 - CEILING_CLEARANCE_M)
                    .clamp(CEILING_DROP_MIN_M, CEILING_DROP_MAX_M);
                (
                    SpeakerRole::HeightMonitor,
                    MountAssembly::CeilingRig {
                        ceiling_anchor_rart: [x, y, ceil_z],
                        drop_length_m: drop,
                        yaw_deg: 0.0,
                        tilt_deg: -35.0,
                        dual_wire: true,
                    },
                )
            } else if is_lfe {
                let ac_z = clamp_axis(
                    fz + sub_ext[1] as f64 * 0.5 + 0.02,
                    lo[2] + 0.30,
                    hi[2] - 0.40,
                );
                (
                    SpeakerRole::CompactSubwoofer,
                    MountAssembly::FreeMount {
                        acoustic_pos_rart: [x, y, ac_z],
                        yaw_deg: 0.0,
                        pitch_deg: 0.0,
                        roll_deg: 0.0,
                    },
                )
            } else {
                (
                    SpeakerRole::FullRange,
                    MountAssembly::FloorStand {
                        anchor_rart: [x, y, fz],
                        stand_height_m: default_stand_h,
                        yaw_deg: 0.0,
                        tilt_deg: 0.0,
                        base_radius_m: 0.24,
                    },
                )
            };

            let mut node = SpeakerRigNode {
                id: ch_id.to_string(),
                label: ch_id.to_string(),
                role,
                visual_kind: effective_kind,
                speaker_key: speaker_key.clone(),
                gain_db: effective_gain_db,
                channel_route: Some(i as u8),
                mirror_pair_id: mirror_id.map(str::to_string),
                mount,
            };
            aim_rig_at_target(&mut node, mp1_target_rart);
            if role == SpeakerRole::CompactSubwoofer {
                // 超低音保持水平落地姿态
                if let MountAssembly::FreeMount { pitch_deg, .. } = &mut node.mount {
                    *pitch_deg = 0.0;
                }
            }
            rigs.push(node);
        }
        return rigs;
    }

    // 立体声 2.0 / 单声道 1.0
    let full_ext = cabinet_extents_m(effective_kind, SpeakerRole::FullRange);
    let full_ac_off =
        acoustic_to_cabinet_center_offset_local(effective_kind, SpeakerRole::FullRange);
    let target_ac_h = effective_kind.acoustic_height_m() as f32;
    let default_stand_h = (target_ac_h + full_ac_off.y - full_ext[1] * 0.5 - 0.015)
        .clamp(FLOOR_STAND_HEIGHT_MIN_M, FLOOR_STAND_HEIGHT_MAX_M);

    let sites: Vec<(&str, &str, f64, f64, [f64; 2], Option<&str>)> = match layout_mode {
        SpeakerLayoutMode::MonoCenter => vec![(
            "stage_center",
            "Center (C)",
            stage_anchor_rart[0],
            stage_anchor_rart[1],
            [fx, fy],
            None,
        )],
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
            vec![
                ("stage_left", "Stage Left (L)", lx, ly, aim_l, Some("stage_right")),
                ("stage_right", "Stage Right (R)", rx, ry, aim_r, Some("stage_left")),
            ]
        }
        _ => unreachable!(),
    };

    sites
        .into_iter()
        .enumerate()
        .map(|(i, (id, lbl, x, y, aim2, mirror))| {
            let fz = floor_z_below(bundle, x, y, stage_anchor_rart[2] + 1.5)
                .unwrap_or(fallback_floor_z);
            let (yaw, _) = yaw_tilt_deg_from_aim_rart([aim2[0], aim2[1], 0.0]);
            let mut node = SpeakerRigNode {
                id: id.to_string(),
                label: lbl.to_string(),
                role: SpeakerRole::FullRange,
                visual_kind: effective_kind,
                speaker_key: speaker_key.clone(),
                gain_db: effective_gain_db,
                channel_route: Some(i as u8),
                mirror_pair_id: mirror.map(str::to_string),
                mount: MountAssembly::FloorStand {
                    anchor_rart: [x, y, fz],
                    stand_height_m: default_stand_h,
                    yaw_deg: yaw as f32,
                    tilt_deg: 0.0,
                    base_radius_m: 0.26,
                },
            };
            node.mount.clamp_to_limits(full_ext);
            node
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Phase 2 Gate 2: 全 4 类安装件在任意有效偏航/偏转/俯仰/横滚角下，
    /// Bevy 视觉前轴 (`cabinet_transform_bevy.forward()`) 与声学发射轴 `aim_rart` 严格一致 (`< 1e-5`)，
    /// 且声学中心 RART↔Bevy 往返误差 `< 1e-5`。
    #[test]
    fn visual_vs_acoustic_axis_and_center_gate_all_four_mounts() {
        let test_cases: Vec<SpeakerRigNode> = vec![
            SpeakerRigNode {
                id: "floor_test".into(),
                label: "FloorStand".into(),
                role: SpeakerRole::FullRange,
                visual_kind: SpeakerVisualKind::JblL100ClassicMkii,
                speaker_key: None,
                gain_db: 0.0,
                channel_route: Some(0),
                mirror_pair_id: None,
                mount: MountAssembly::FloorStand {
                    anchor_rart: [2.0, -3.5, 0.0],
                    stand_height_m: 0.95,
                    yaw_deg: 37.5,
                    tilt_deg: -14.2,
                    base_radius_m: 0.26,
                },
            },
            SpeakerRigNode {
                id: "wall_test".into(),
                label: "WallBracket".into(),
                role: SpeakerRole::FullRange,
                visual_kind: SpeakerVisualKind::GenericMonitor,
                speaker_key: None,
                gain_db: 0.0,
                channel_route: Some(1),
                mirror_pair_id: None,
                mount: MountAssembly::WallBracket {
                    anchor_rart: [5.0, -7.2, 2.4],
                    wall_normal_rart: [0.15, 0.988686, 0.0],
                    arm_length_m: 0.35,
                    pan_deg: -58.0,
                    tilt_deg: -28.5,
                },
            },
            SpeakerRigNode {
                id: "ceiling_test".into(),
                label: "CeilingRig".into(),
                role: SpeakerRole::HeightMonitor,
                visual_kind: SpeakerVisualKind::GenericMonitor,
                speaker_key: None,
                gain_db: 0.0,
                channel_route: Some(2),
                mirror_pair_id: None,
                mount: MountAssembly::CeilingRig {
                    ceiling_anchor_rart: [6.2, 2.8, 7.5],
                    drop_length_m: 1.85,
                    yaw_deg: -142.3,
                    tilt_deg: -47.0,
                    dual_wire: true,
                },
            },
            SpeakerRigNode {
                id: "free_test".into(),
                label: "FreeMount".into(),
                role: SpeakerRole::FullRange,
                visual_kind: SpeakerVisualKind::Jbl4367,
                speaker_key: None,
                gain_db: 0.0,
                channel_route: Some(3),
                mirror_pair_id: None,
                mount: MountAssembly::FreeMount {
                    acoustic_pos_rart: [3.4, 1.9, 1.85],
                    yaw_deg: 118.4,
                    pitch_deg: 19.6,
                    roll_deg: -23.5,
                },
            },
        ];

        for rig in &test_cases {
            let eval = evaluate_rig_kinematics(rig);
            let fwd_rart = bevy_to_rart_vec3(eval.cabinet_transform_bevy.forward().as_vec3());
            let axis_err = ((fwd_rart[0] - eval.aim_rart[0]).powi(2)
                + (fwd_rart[1] - eval.aim_rart[1]).powi(2)
                + (fwd_rart[2] - eval.aim_rart[2]).powi(2))
            .sqrt();
            assert!(
                axis_err < 1e-5,
                "Mount {} visual-vs-acoustic axis mismatch: err={axis_err:.2e}, fwd={fwd_rart:?}, aim={:?}",
                rig.id,
                eval.aim_rart
            );

            let ac_back = bevy_to_rart_vec3(eval.cabinet_transform_bevy.translation);
            let pos_err = ((ac_back[0] - eval.acoustic_pos_rart[0]).powi(2)
                + (ac_back[1] - eval.acoustic_pos_rart[1]).powi(2)
                + (ac_back[2] - eval.acoustic_pos_rart[2]).powi(2))
            .sqrt();
            assert!(
                pos_err < 1e-5,
                "Mount {} acoustic center roundtrip error: err={pos_err:.2e}",
                rig.id
            );
        }
    }

    #[test]
    fn mirror_and_aim_at_target_preserve_symmetry_and_alignment() {
        let mut left = SpeakerRigNode {
            id: "FL".into(),
            label: "FL".into(),
            role: SpeakerRole::FullRange,
            visual_kind: SpeakerVisualKind::GenericMonitor,
            speaker_key: None,
            gain_db: 0.0,
            channel_route: Some(0),
            mirror_pair_id: Some("FR".into()),
            mount: MountAssembly::WallBracket {
                anchor_rart: [4.0, -5.0, 2.2],
                wall_normal_rart: [0.0, 1.0, 0.0],
                arm_length_m: 0.42,
                pan_deg: 25.0,
                tilt_deg: -18.0,
            },
        };
        let mut right = left.clone();
        right.id = "FR".into();
        right.mirror_pair_id = Some("FL".into());

        mirror_rig_across_stage(&left, &mut right, [0.0, 0.0, 0.0], [1.0, 0.0]);
        if let MountAssembly::WallBracket {
            anchor_rart,
            wall_normal_rart,
            arm_length_m,
            pan_deg,
            tilt_deg,
        } = &right.mount
        {
            assert!((anchor_rart[0] - 4.0).abs() < 1e-6);
            assert!((anchor_rart[1] - 5.0).abs() < 1e-6);
            assert!((anchor_rart[2] - 2.2).abs() < 1e-6);
            assert!((wall_normal_rart[1] - (-1.0)).abs() < 1e-6);
            assert!((*arm_length_m - 0.42).abs() < 1e-5);
            assert!((*pan_deg - (-25.0)).abs() < 1e-4);
            assert!((*tilt_deg - (-18.0)).abs() < 1e-4);
        } else {
            panic!("Expected mirrored WallBracket");
        }

        // Aim at MP1 and verify dot product == 1.0
        let mp1 = [8.5, 0.0, 1.011];
        aim_rig_at_target(&mut left, mp1);
        let eval = evaluate_rig_kinematics(&left);
        let to_mp1 = normalize_rart_vec3(
            [
                mp1[0] - eval.acoustic_pos_rart[0],
                mp1[1] - eval.acoustic_pos_rart[1],
                mp1[2] - eval.acoustic_pos_rart[2],
            ],
            [1.0, 0.0, 0.0],
        );
        let dot = eval.aim_rart[0] * to_mp1[0]
            + eval.aim_rart[1] * to_mp1[1]
            + eval.aim_rart[2] * to_mp1[2];
        assert!(dot > 0.99999, "aim_rig_at_target should align aim to MP1: dot={dot}");
    }

    #[test]
    fn separate_world_translation_and_local_rotation_preserve_invariants() {
        let mut floor_rig = SpeakerRigNode {
            id: "FL".into(),
            label: "FL".into(),
            role: SpeakerRole::FullRange,
            visual_kind: SpeakerVisualKind::Jbl4367,
            speaker_key: None,
            gain_db: 0.0,
            channel_route: Some(0),
            mirror_pair_id: None,
            mount: MountAssembly::FloorStand {
                anchor_rart: [3.0, -2.0, 0.0],
                stand_height_m: 0.90,
                yaw_deg: 25.0,
                tilt_deg: -10.0,
                base_radius_m: 0.24,
            },
        };

        // 1. 世界坐标系平移：移动箱体中心，严格保持姿态角不变
        let before = evaluate_rig_kinematics(&floor_rig);
        let target_obb = before.obb_center_bevy + Vec3::new(0.5, 0.25, -0.4);
        apply_world_translation_to_rig(&mut floor_rig, target_obb);
        let after_t = evaluate_rig_kinematics(&floor_rig);
        assert!((after_t.obb_center_bevy - target_obb).length() < 1e-4);
        if let MountAssembly::FloorStand {
            yaw_deg, tilt_deg, ..
        } = floor_rig.mount
        {
            assert!((yaw_deg - 25.0).abs() < 1e-5);
            assert!((tilt_deg - (-10.0)).abs() < 1e-5);
        }

        // 2. 箱体局部旋转：绕局部 X 改俯仰、绕局部 Y 改偏航，严格保持落地锚点与立柱高度不漂移
        let (orig_anchor, orig_h) = match floor_rig.mount {
            MountAssembly::FloorStand {
                anchor_rart,
                stand_height_m,
                ..
            } => (anchor_rart, stand_height_m),
            _ => unreachable!(),
        };
        apply_local_rotation_to_rig(&mut floor_rig, Vec3::X, 12.0f32.to_radians(), Quat::IDENTITY);
        apply_local_rotation_to_rig(&mut floor_rig, Vec3::Y, -15.0f32.to_radians(), Quat::IDENTITY);
        if let MountAssembly::FloorStand {
            anchor_rart,
            stand_height_m,
            yaw_deg,
            tilt_deg,
            ..
        } = floor_rig.mount
        {
            assert_eq!(anchor_rart, orig_anchor, "rotation must not slide stand anchor");
            assert!((stand_height_m - orig_h).abs() < 1e-6, "rotation must not pump stand height");
            assert!((tilt_deg - 2.0).abs() < 1e-4);
            assert!((yaw_deg - 10.0).abs() < 1e-4);
        }
    }
}
