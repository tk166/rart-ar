//! 扬声器装配表面吸附与零穿模物理约束求解器（`avian3d::SpatialQuery` + 纯 Rust SAT 验证器）。
//!
//! - 定义物理碰撞分层 `GameLayer { RoomShell, PlayerBody, SpeakerProxy }`，
//!   使所有房间几何射线/扫掠仅查询 `RoomShell`，永不撞击玩家胶囊体或虚拟音箱代理；
//! - 统一约束算法同时支持运行时 `avian3d::SpatialQuery` 与无头纯 Rust 三角网格查询（用于真实 CR4 零穿模单测）。

use avian3d::prelude::*;
use bevy::prelude::*;

use crate::coords::{bevy_to_rart_vec3, rart_to_bevy_vec3};
use crate::rigs::{
    cabinet_extents_m, evaluate_rig_kinematics, min_wall_arm_length, obb_half_projection_along,
    yaw_tilt_deg_from_aim_rart, MountAssembly, SpeakerRigNode, CEILING_CLEARANCE_M,
    CEILING_DROP_MAX_M, CEILING_DROP_MIN_M, FLOOR_STAND_HEIGHT_MIN_M, WALL_ARM_MAX_M,
};
use crate::speakers::SpeakerRole;

/// `Avian3D` 物理碰撞层：严格隔离房间壳体、玩家胶囊体与扬声器代理。
#[derive(PhysicsLayer, Default, Clone, Copy, Debug)]
pub enum GameLayer {
    #[default]
    RoomShell,
    PlayerBody,
    #[allow(dead_code)]
    SpeakerProxy,
}

/// 房间壳体表面查询抽象（运行时由 `avian3d::SpatialQuery` 实现，单测由纯 Rust 网格实现）。
pub trait RoomSurfaceQuery {
    /// 发射射线并返回最近命中 `(distance, outward_normal)`（法线满足 `normal · dir <= 0`）。
    fn cast_ray(&self, origin: Vec3, dir: Dir3, max_dist: f32) -> Option<(f32, Vec3)>;

    /// 精确判定 OBB 是否与房间壳体三角网格相交。
    fn obb_intersects(&self, center: Vec3, rot: Quat, half_extents: Vec3) -> bool;

    /// 沿方向扫掠 OBB，返回最近接触距离 `(toi, normal)`（预留 `target_dist` 安全余量）。
    fn sweep_obb(
        &self,
        half_extents: Vec3,
        origin: Vec3,
        rot: Quat,
        dir: Dir3,
        max_dist: f32,
        target_dist: f32,
    ) -> Option<(f32, Vec3)>;
}

/// 运行时 `avian3d::SpatialQuery` 适配器（严格过滤 `GameLayer::RoomShell`）。
pub struct AvianRoomQuery<'a, 'w, 's>(pub &'a SpatialQuery<'w, 's>);

impl RoomSurfaceQuery for AvianRoomQuery<'_, '_, '_> {
    fn cast_ray(&self, origin: Vec3, dir: Dir3, max_dist: f32) -> Option<(f32, Vec3)> {
        let filter = SpatialQueryFilter::from_mask(GameLayer::RoomShell);
        let hit = self.0.cast_ray(origin, dir, max_dist, false, &filter)?;
        let mut n = hit.normal.normalize_or(-*dir);
        if n.dot(*dir) > 0.0 {
            n = -n;
        }
        Some((hit.distance, n))
    }

    fn obb_intersects(&self, center: Vec3, rot: Quat, half_extents: Vec3) -> bool {
        let filter = SpatialQueryFilter::from_mask(GameLayer::RoomShell);
        let shape = Collider::cuboid(
            half_extents.x * 2.0,
            half_extents.y * 2.0,
            half_extents.z * 2.0,
        );
        !self
            .0
            .shape_intersections(&shape, center, rot, &filter)
            .is_empty()
    }

    fn sweep_obb(
        &self,
        half_extents: Vec3,
        origin: Vec3,
        rot: Quat,
        dir: Dir3,
        max_dist: f32,
        target_dist: f32,
    ) -> Option<(f32, Vec3)> {
        let filter = SpatialQueryFilter::from_mask(GameLayer::RoomShell);
        let shape = Collider::cuboid(
            half_extents.x * 2.0,
            half_extents.y * 2.0,
            half_extents.z * 2.0,
        );
        let cfg = ShapeCastConfig {
            max_distance: max_dist,
            target_distance: target_dist,
            compute_contact_on_penetration: true,
            ignore_origin_penetration: false,
        };
        let hit = self
            .0
            .cast_shape(&shape, origin, rot, dir, &cfg, &filter)?;
        let mut n = hit.normal1.normalize_or(-*dir);
        if n.dot(*dir) > 0.0 {
            n = -n;
        }
        Some((hit.distance, n))
    }
}

/// 纯 Rust 房间三角网格查询器（用于无 GPU / 无头单元测试，与 `collision_trimesh` 共享同一 Bevy 网格）。
#[allow(dead_code)]
pub struct PureMeshQuery<'a> {
    pub verts: &'a [Vec3],
    pub indices: &'a [[u32; 3]],
}

impl RoomSurfaceQuery for PureMeshQuery<'_> {
    fn cast_ray(&self, origin: Vec3, dir: Dir3, max_dist: f32) -> Option<(f32, Vec3)> {
        ray_cast_mesh(origin, *dir, max_dist, self.verts, self.indices)
    }

    fn obb_intersects(&self, center: Vec3, rot: Quat, half_extents: Vec3) -> bool {
        obb_penetrates_mesh(center, rot, half_extents, self.verts, self.indices)
    }

    fn sweep_obb(
        &self,
        half_extents: Vec3,
        origin: Vec3,
        rot: Quat,
        dir: Dir3,
        max_dist: f32,
        target_dist: f32,
    ) -> Option<(f32, Vec3)> {
        let inflated = half_extents + Vec3::splat(target_dist.max(0.0));
        if obb_penetrates_mesh(origin, rot, inflated, self.verts, self.indices) {
            return Some((0.0, -*dir));
        }
        let steps = ((max_dist / 0.04).ceil() as usize).clamp(4, 256);
        let step_d = max_dist / steps as f32;
        let mut prev_t = 0.0f32;
        for s in 1..=steps {
            let t = s as f32 * step_d;
            let p = origin + *dir * t;
            if obb_penetrates_mesh(p, rot, inflated, self.verts, self.indices) {
                // 二分细化接触距离
                let mut lo = prev_t;
                let mut hi = t;
                for _ in 0..8 {
                    let mid = 0.5 * (lo + hi);
                    if obb_penetrates_mesh(
                        origin + *dir * mid,
                        rot,
                        inflated,
                        self.verts,
                        self.indices,
                    ) {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
                let n = ray_cast_mesh(origin, *dir, max_dist + 1.0, self.verts, self.indices)
                    .map(|(_, hn)| hn)
                    .unwrap_or(-*dir);
                return Some((lo, n));
            }
            prev_t = t;
        }
        None
    }
}

/// 纯 Rust Möller–Trumbore 双面射线-三角网格求交（返回法线保证满足 `normal · dir <= 0`）。
#[allow(dead_code)]
pub fn ray_cast_mesh(
    origin: Vec3,
    dir: Vec3,
    max_dist: f32,
    verts: &[Vec3],
    indices: &[[u32; 3]],
) -> Option<(f32, Vec3)> {
    let d = dir.normalize_or_zero();
    if d.length_squared() < 1e-8 {
        return None;
    }
    let mut best_t = max_dist;
    let mut best_n = Vec3::Y;
    let mut hit = false;

    for &[i0, i1, i2] in indices {
        let (a, b, c) = (
            verts[i0 as usize],
            verts[i1 as usize],
            verts[i2 as usize],
        );
        let e1 = b - a;
        let e2 = c - a;
        let pvec = d.cross(e2);
        let det = e1.dot(pvec);
        if det.abs() < 1e-9 {
            continue;
        }
        let inv_det = 1.0 / det;
        let tvec = origin - a;
        let u = tvec.dot(pvec) * inv_det;
        if !(-1e-6..=1.0 + 1e-6).contains(&u) {
            continue;
        }
        let qvec = tvec.cross(e1);
        let v = d.dot(qvec) * inv_det;
        if v < -1e-6 || u + v > 1.0 + 1e-6 {
            continue;
        }
        let t = e2.dot(qvec) * inv_det;
        if t >= 1e-5 && t < best_t {
            let mut n = e1.cross(e2).normalize_or_zero();
            if n.length_squared() < 1e-8 {
                continue;
            }
            if n.dot(d) > 0.0 {
                n = -n;
            }
            best_t = t;
            best_n = n;
            hit = true;
        }
    }

    hit.then_some((best_t, best_n))
}

/// 纯 Rust 分离轴定理（SAT）精确检测 3D 有向包围盒（OBB）是否穿透三角网格。
///
/// 将每个候选三角形变换至 OBB 局部坐标系后，检验 3 个箱体轴、1 个三角形面法线与 9 个边叉积轴（共 13 条分离轴）。
#[allow(dead_code)]
pub fn obb_penetrates_mesh(
    center: Vec3,
    rot: Quat,
    half_extents: Vec3,
    verts: &[Vec3],
    indices: &[[u32; 3]],
) -> bool {
    let inv_rot = rot.inverse();
    // 快速世界 AABB 粗剔除
    let wx = obb_half_projection_along(rot, half_extents, Vec3::X);
    let wy = obb_half_projection_along(rot, half_extents, Vec3::Y);
    let wz = obb_half_projection_along(rot, half_extents, Vec3::Z);
    let box_min = center - Vec3::new(wx, wy, wz);
    let box_max = center + Vec3::new(wx, wy, wz);

    for &[i0, i1, i2] in indices {
        let a = verts[i0 as usize];
        let b = verts[i1 as usize];
        let c = verts[i2 as usize];

        let tmin = a.min(b).min(c);
        let tmax = a.max(b).max(c);
        if tmax.x < box_min.x
            || tmin.x > box_max.x
            || tmax.y < box_min.y
            || tmin.y > box_max.y
            || tmax.z < box_min.z
            || tmin.z > box_max.z
        {
            continue;
        }

        let v0 = inv_rot * (a - center);
        let v1 = inv_rot * (b - center);
        let v2 = inv_rot * (c - center);

        if tri_intersects_local_aabb(v0, v1, v2, half_extents) {
            return true;
        }
    }
    false
}

/// Akenine-Möller 13 轴 SAT：判断局部空间三角形 `(v0, v1, v2)` 是否与居中 AABB `[-h, +h]` 相交。
#[allow(dead_code)]
#[inline]
fn tri_intersects_local_aabb(v0: Vec3, v1: Vec3, v2: Vec3, h: Vec3) -> bool {
    // 1. 3 条箱体轴 (X, Y, Z)
    let lo = v0.min(v1).min(v2);
    let hi = v0.max(v1).max(v2);
    if lo.x > h.x || hi.x < -h.x || lo.y > h.y || hi.y < -h.y || lo.z > h.z || hi.z < -h.z {
        return false;
    }

    let e0 = v1 - v0;
    let e1 = v2 - v1;
    let e2 = v0 - v2;

    // 2. 9 条边叉积分离轴 (e_i × {X, Y, Z})
    let edges = [e0, e1, e2];
    for e in edges {
        // axis = X × e = (0, -e.z, e.y)
        let ax0 = Vec3::new(0.0, -e.z, e.y);
        if axis_separates(ax0, v0, v1, v2, h) {
            return false;
        }
        // axis = Y × e = (e.z, 0, -e.x)
        let ax1 = Vec3::new(e.z, 0.0, -e.x);
        if axis_separates(ax1, v0, v1, v2, h) {
            return false;
        }
        // axis = Z × e = (-e.y, e.x, 0)
        let ax2 = Vec3::new(-e.y, e.x, 0.0);
        if axis_separates(ax2, v0, v1, v2, h) {
            return false;
        }
    }

    // 3. 三角形自身法线轴
    let n = e0.cross(e1);
    if n.length_squared() > 1e-12 {
        let r = h.x * n.x.abs() + h.y * n.y.abs() + h.z * n.z.abs();
        let d = n.dot(v0);
        if d.abs() > r {
            return false;
        }
    }

    true
}

#[allow(dead_code)]
#[inline]
fn axis_separates(axis: Vec3, v0: Vec3, v1: Vec3, v2: Vec3, h: Vec3) -> bool {
    if axis.length_squared() < 1e-12 {
        return false;
    }
    let p0 = v0.dot(axis);
    let p1 = v1.dot(axis);
    let p2 = v2.dot(axis);
    let r = h.x * axis.x.abs() + h.y * axis.y.abs() + h.z * axis.z.abs();
    p0.min(p1).min(p2) > r || p0.max(p1).max(p2) < -r
}

/// 运行时主入口：使用 `avian3d::SpatialQuery` 对扬声器装配体施加贴合与零穿模约束。
pub fn constrain_rig_to_room(
    rig: &mut SpeakerRigNode,
    prev_acoustic_bevy: Option<Vec3>,
    spatial_query: &SpatialQuery,
) {
    let q = AvianRoomQuery(spatial_query);
    constrain_rig_with_query(rig, prev_acoustic_bevy, &q);
}

/// 无头纯 Rust 入口：针对原始三角网格施加与运行时完全一致的贴合与零穿模约束。
#[allow(dead_code)]
pub fn constrain_rig_to_mesh(
    rig: &mut SpeakerRigNode,
    prev_acoustic_bevy: Option<Vec3>,
    verts: &[Vec3],
    indices: &[[u32; 3]],
) {
    let q = PureMeshQuery { verts, indices };
    constrain_rig_with_query(rig, prev_acoustic_bevy, &q);
}

/// 运行时点击表面吸附：按命中面法线自动切换为落地架 / 天花吊挂 / 壁挂支架，并施加零穿模约束。
pub fn snap_rig_to_ray_hit(
    rig: &mut SpeakerRigNode,
    hit_pos_bevy: Vec3,
    hit_normal_bevy: Vec3,
    spatial_query: &SpatialQuery,
) {
    let q = AvianRoomQuery(spatial_query);
    snap_rig_to_ray_hit_with_query(rig, hit_pos_bevy, hit_normal_bevy, &q);
}

/// 无头纯 Rust 版本表面吸附（供真实 CR4 零穿模门禁测试使用）。
#[allow(dead_code)]
pub fn snap_rig_to_ray_hit_mesh(
    rig: &mut SpeakerRigNode,
    hit_pos_bevy: Vec3,
    hit_normal_bevy: Vec3,
    verts: &[Vec3],
    indices: &[[u32; 3]],
) {
    let q = PureMeshQuery { verts, indices };
    snap_rig_to_ray_hit_with_query(rig, hit_pos_bevy, hit_normal_bevy, &q);
}

fn snap_rig_to_ray_hit_with_query<Q: RoomSurfaceQuery>(
    rig: &mut SpeakerRigNode,
    hit_pos_bevy: Vec3,
    hit_normal_bevy: Vec3,
    query: &Q,
) {
    let n = hit_normal_bevy.normalize_or(Vec3::Y);
    let extents = cabinet_extents_m(rig.visual_kind, rig.role);
    let prev_eval = evaluate_rig_kinematics(rig);
    let (prev_yaw, _) = yaw_tilt_deg_from_aim_rart(prev_eval.aim_rart);

    if n.y > 0.7 {
        // 地板吸附
        if rig.role == SpeakerRole::CompactSubwoofer {
            let ac_pos = hit_pos_bevy + Vec3::Y * (extents[1] * 0.5 + 0.02);
            rig.mount = MountAssembly::FreeMount {
                acoustic_pos_rart: bevy_to_rart_vec3(ac_pos),
                yaw_deg: prev_yaw as f32,
                pitch_deg: 0.0,
                roll_deg: 0.0,
            };
        } else {
            let stand_h = match rig.mount {
                MountAssembly::FloorStand { stand_height_m, .. } => stand_height_m,
                _ => 0.85,
            };
            rig.mount = MountAssembly::FloorStand {
                anchor_rart: bevy_to_rart_vec3(hit_pos_bevy),
                stand_height_m: stand_h,
                yaw_deg: prev_yaw as f32,
                tilt_deg: 0.0,
                base_radius_m: 0.24,
            };
        }
    } else if n.y < -0.7 {
        // 天花板吸附
        let drop_l = match rig.mount {
            MountAssembly::CeilingRig { drop_length_m, .. } => drop_length_m,
            _ => 0.75,
        };
        rig.mount = MountAssembly::CeilingRig {
            ceiling_anchor_rart: bevy_to_rart_vec3(hit_pos_bevy),
            drop_length_m: drop_l,
            yaw_deg: prev_yaw as f32,
            tilt_deg: -25.0,
            dual_wire: true,
        };
    } else {
        // 墙面吸附
        let tilt = -10.0;
        let min_arm = min_wall_arm_length(extents, 0.0, tilt);
        rig.mount = MountAssembly::WallBracket {
            anchor_rart: bevy_to_rart_vec3(hit_pos_bevy),
            wall_normal_rart: bevy_to_rart_vec3(n),
            arm_length_m: (min_arm + 0.04).min(WALL_ARM_MAX_M),
            pan_deg: 0.0,
            tilt_deg: tilt,
        };
    }

    rig.mount.clamp_to_limits(extents);
    constrain_rig_with_query(rig, None, query);
}

fn constrain_rig_with_query<Q: RoomSurfaceQuery>(
    rig: &mut SpeakerRigNode,
    prev_acoustic_bevy: Option<Vec3>,
    query: &Q,
) {
    let extents = cabinet_extents_m(rig.visual_kind, rig.role);
    rig.mount.clamp_to_limits(extents);

    match rig.mount.clone() {
        MountAssembly::FloorStand { .. } => constrain_floor_stand(rig, query),
        MountAssembly::WallBracket { .. } => constrain_wall_bracket(rig, query),
        MountAssembly::CeilingRig { .. } => constrain_ceiling_rig(rig, query),
        MountAssembly::FreeMount { .. } => constrain_free_mount(rig, prev_acoustic_bevy, query),
    }
}

fn snap_floor_y<Q: RoomSurfaceQuery>(anchor_bevy: Vec3, query: &Q) -> Option<f32> {
    // 先从锚点上方 1.5 m 向下射，避免穿透台阶或落在地板下方；若未命中再从更高处尝试
    for lift in [1.5f32, 0.35, 3.5] {
        let origin = anchor_bevy + Vec3::Y * lift;
        if let Some((dist, normal)) = query.cast_ray(origin, Dir3::NEG_Y, 16.0) {
            if normal.y > 0.35 {
                return Some(origin.y - dist);
            }
        }
    }
    None
}

fn constrain_floor_stand<Q: RoomSurfaceQuery>(rig: &mut SpeakerRigNode, query: &Q) {
    let extents = cabinet_extents_m(rig.visual_kind, rig.role);
    let eval0 = evaluate_rig_kinematics(rig);
    let rotated_full_vert = obb_half_projection_along(
        eval0.obb_rotation_bevy,
        eval0.obb_half_extents_bevy,
        Vec3::Y,
    ) * 2.0;

    // 1. 吸附底座到地面 + 校验天花净空（使用俯仰旋转后的真实竖直包围高度，防止斜角顶穿低矮吊顶）
    if let MountAssembly::FloorStand {
        anchor_rart,
        stand_height_m,
        ..
    } = &mut rig.mount
    {
        let mut anchor_bevy = rart_to_bevy_vec3(*anchor_rart);
        if let Some(fy) = snap_floor_y(anchor_bevy, query) {
            anchor_bevy.y = fy;
            *anchor_rart = bevy_to_rart_vec3(anchor_bevy);
        }
        if let Some((ceil_dist, _)) =
            query.cast_ray(anchor_bevy + Vec3::Y * 0.15, Dir3::Y, 12.0)
        {
            let ceil_h = ceil_dist + 0.15;
            let max_stand = (ceil_h - rotated_full_vert - 0.12).max(FLOOR_STAND_HEIGHT_MIN_M);
            *stand_height_m = stand_height_m.min(max_stand);
        }
    }
    rig.mount.clamp_to_limits(extents);

    // 2. 若箱体 OBB 与侧墙/台阶相交，沿水平法线推离房间壳体并重新贴地
    for _ in 0..8 {
        let eval = evaluate_rig_kinematics(rig);
        if !query.obb_intersects(
            eval.obb_center_bevy,
            eval.obb_rotation_bevy,
            eval.obb_half_extents_bevy,
        ) {
            break;
        }
        let push = compute_horizontal_wall_push(
            eval.obb_center_bevy,
            eval.obb_rotation_bevy,
            eval.obb_half_extents_bevy,
            query,
        );
        if push.length_squared() < 1e-6 {
            break;
        }
        if let MountAssembly::FloorStand { anchor_rart, .. } = &mut rig.mount {
            let mut anchor_bevy = rart_to_bevy_vec3(*anchor_rart) + push;
            if let Some(fy) = snap_floor_y(anchor_bevy, query) {
                anchor_bevy.y = fy;
            }
            *anchor_rart = bevy_to_rart_vec3(anchor_bevy);
        }
    }
}

fn constrain_wall_bracket<Q: RoomSurfaceQuery>(rig: &mut SpeakerRigNode, query: &Q) {
    let extents = cabinet_extents_m(rig.visual_kind, rig.role);

    // 1. 沿 -wall_normal 射线将法兰精准贴合至墙面并刷新墙面法线
    if let MountAssembly::WallBracket {
        anchor_rart,
        wall_normal_rart,
        arm_length_m,
        pan_deg,
        tilt_deg,
    } = &mut rig.mount
    {
        let mut anchor_bevy = rart_to_bevy_vec3(*anchor_rart);
        let mut n_bevy = rart_to_bevy_vec3(*wall_normal_rart).normalize_or(Vec3::NEG_Z);
        let probe_origin = anchor_bevy + n_bevy * 0.45;
        if let Ok(neg_n) = Dir3::new(-n_bevy) {
            if let Some((dist, hit_n)) = query.cast_ray(probe_origin, neg_n, 3.0) {
                if hit_n.y.abs() < 0.72 {
                    anchor_bevy = probe_origin + *neg_n * dist;
                    n_bevy = hit_n.normalize_or(n_bevy);
                    *anchor_rart = bevy_to_rart_vec3(anchor_bevy);
                    *wall_normal_rart = bevy_to_rart_vec3(n_bevy);
                }
            }
        }
        let min_arm = min_wall_arm_length(extents, *pan_deg, *tilt_deg);
        *arm_length_m = arm_length_m.clamp(min_arm, WALL_ARM_MAX_M);
    }
    rig.mount.clamp_to_limits(extents);

    // 2. 零穿模校验：优先尝试伸长悬臂（在上限 0.85 m 内），若仍撞击邻墙/地面/顶棚则沿墙切面滑动法兰
    for _ in 0..8 {
        let eval = evaluate_rig_kinematics(rig);
        if !query.obb_intersects(
            eval.obb_center_bevy,
            eval.obb_rotation_bevy,
            eval.obb_half_extents_bevy,
        ) {
            break;
        }

        // 先尝试稍微增加臂长
        let mut cleared_by_arm = false;
        if let MountAssembly::WallBracket { arm_length_m, .. } = rig.mount {
            let orig_arm = arm_length_m;
            let mut try_arm = orig_arm + 0.04;
            while try_arm <= WALL_ARM_MAX_M + 1e-4 {
                if let MountAssembly::WallBracket { arm_length_m, .. } = &mut rig.mount {
                    *arm_length_m = try_arm.min(WALL_ARM_MAX_M);
                }
                let ev2 = evaluate_rig_kinematics(rig);
                if !query.obb_intersects(
                    ev2.obb_center_bevy,
                    ev2.obb_rotation_bevy,
                    ev2.obb_half_extents_bevy,
                ) {
                    cleared_by_arm = true;
                    break;
                }
                try_arm += 0.04;
            }
            if !cleared_by_arm {
                if let MountAssembly::WallBracket { arm_length_m, .. } = &mut rig.mount {
                    *arm_length_m = orig_arm;
                }
            }
        }
        if cleared_by_arm {
            break;
        }

        // 否则沿墙切面推离周边障碍（顶棚、地板、转角侧墙）
        let push = compute_3d_push(
            eval.obb_center_bevy,
            eval.obb_rotation_bevy,
            eval.obb_half_extents_bevy,
            query,
        );
        if push.length_squared() < 1e-6 {
            break;
        }
        if let MountAssembly::WallBracket {
            anchor_rart,
            wall_normal_rart,
            ..
        } = &mut rig.mount
        {
            let n_bevy = rart_to_bevy_vec3(*wall_normal_rart).normalize_or(Vec3::NEG_Z);
            // 仅保留墙面切向位移，保持法兰紧贴墙体
            let tangential = push - n_bevy * push.dot(n_bevy);
            let mut anchor_bevy = rart_to_bevy_vec3(*anchor_rart) + tangential;
            let probe = anchor_bevy + n_bevy * 0.45;
            if let Ok(neg_n) = Dir3::new(-n_bevy) {
                if let Some((dist, hit_n)) = query.cast_ray(probe, neg_n, 2.5) {
                    if hit_n.y.abs() < 0.72 {
                        anchor_bevy = probe + *neg_n * dist;
                        *wall_normal_rart = bevy_to_rart_vec3(hit_n.normalize_or(n_bevy));
                    }
                }
            }
            *anchor_rart = bevy_to_rart_vec3(anchor_bevy);
        }
    }
}

fn constrain_ceiling_rig<Q: RoomSurfaceQuery>(rig: &mut SpeakerRigNode, query: &Q) {
    let extents = cabinet_extents_m(rig.visual_kind, rig.role);

    // 1. +Y 射线吸附至天花板，-Y 射线检测地面净空并限制 drop_length_m
    let eval0 = evaluate_rig_kinematics(rig);
    let half_vert = obb_half_projection_along(
        eval0.obb_rotation_bevy,
        eval0.obb_half_extents_bevy,
        Vec3::Y,
    );

    if let MountAssembly::CeilingRig {
        ceiling_anchor_rart,
        drop_length_m,
        ..
    } = &mut rig.mount
    {
        let mut anchor_bevy = rart_to_bevy_vec3(*ceiling_anchor_rart);
        // 从锚点下方 0.45 m（或箱体中心高度）向上寻找顶棚
        let probe_y = (anchor_bevy.y - 0.45).min(eval0.obb_center_bevy.y);
        let probe = Vec3::new(anchor_bevy.x, probe_y, anchor_bevy.z);
        if let Some((dist, hit_n)) = query.cast_ray(probe, Dir3::Y, 16.0) {
            if hit_n.y < -0.25 {
                anchor_bevy.y = probe.y + dist;
                *ceiling_anchor_rart = bevy_to_rart_vec3(anchor_bevy);
            }
        }

        // 查找正下方地板高度，确保箱体底面距地板至少 0.04 m
        let mut max_drop = CEILING_DROP_MAX_M;
        if let Some((floor_dist, _)) =
            query.cast_ray(anchor_bevy - Vec3::Y * 0.08, Dir3::NEG_Y, 24.0)
        {
            let room_h = floor_dist + 0.08;
            max_drop = (room_h - 2.0 * half_vert - CEILING_CLEARANCE_M - 0.04)
                .clamp(CEILING_DROP_MIN_M, CEILING_DROP_MAX_M);
        }
        *drop_length_m = drop_length_m.clamp(CEILING_DROP_MIN_M, max_drop);
    }
    rig.mount.clamp_to_limits(extents);

    // 2. 零穿模校验：处理折面/斜顶或贴近侧墙的情况
    for _ in 0..8 {
        let eval = evaluate_rig_kinematics(rig);
        if !query.obb_intersects(
            eval.obb_center_bevy,
            eval.obb_rotation_bevy,
            eval.obb_half_extents_bevy,
        ) {
            break;
        }

        // 优先尝试略微放长吊绳以避开斜顶折面
        let mut cleared_by_drop = false;
        if let MountAssembly::CeilingRig {
            ceiling_anchor_rart,
            drop_length_m,
            ..
        } = rig.mount
        {
            let anchor_bevy = rart_to_bevy_vec3(ceiling_anchor_rart);
            let max_drop = query
                .cast_ray(anchor_bevy - Vec3::Y * 0.08, Dir3::NEG_Y, 24.0)
                .map(|(d, _)| {
                    (d + 0.08 - 2.0 * half_vert - CEILING_CLEARANCE_M - 0.04)
                        .clamp(CEILING_DROP_MIN_M, CEILING_DROP_MAX_M)
                })
                .unwrap_or(CEILING_DROP_MAX_M);
            let orig = drop_length_m;
            let mut try_d = orig + 0.06;
            while try_d <= max_drop + 1e-4 {
                if let MountAssembly::CeilingRig { drop_length_m, .. } = &mut rig.mount {
                    *drop_length_m = try_d.min(max_drop);
                }
                let ev2 = evaluate_rig_kinematics(rig);
                if !query.obb_intersects(
                    ev2.obb_center_bevy,
                    ev2.obb_rotation_bevy,
                    ev2.obb_half_extents_bevy,
                ) {
                    cleared_by_drop = true;
                    break;
                }
                try_d += 0.06;
            }
            if !cleared_by_drop {
                if let MountAssembly::CeilingRig { drop_length_m, .. } = &mut rig.mount {
                    *drop_length_m = orig;
                }
            }
        }
        if cleared_by_drop {
            break;
        }

        // 否则水平推离侧墙并重新吸附顶棚
        let push = compute_horizontal_wall_push(
            eval.obb_center_bevy,
            eval.obb_rotation_bevy,
            eval.obb_half_extents_bevy,
            query,
        );
        if push.length_squared() < 1e-6 {
            break;
        }
        if let MountAssembly::CeilingRig {
            ceiling_anchor_rart,
            ..
        } = &mut rig.mount
        {
            let mut anchor_bevy = rart_to_bevy_vec3(*ceiling_anchor_rart) + push;
            let probe = anchor_bevy - Vec3::Y * 0.6;
            if let Some((dist, hit_n)) = query.cast_ray(probe, Dir3::Y, 16.0) {
                if hit_n.y < -0.25 {
                    anchor_bevy.y = probe.y + dist;
                }
            }
            *ceiling_anchor_rart = bevy_to_rart_vec3(anchor_bevy);
        }
    }
}

fn constrain_free_mount<Q: RoomSurfaceQuery>(
    rig: &mut SpeakerRigNode,
    prev_acoustic_bevy: Option<Vec3>,
    query: &Q,
) {
    let eval = evaluate_rig_kinematics(rig);
    let rot = eval.obb_rotation_bevy;
    let half = eval.obb_half_extents_bevy;
    let ac_to_cab_world = rot * eval.acoustic_to_cabinet_local;

    // 1. 若有上一帧有效位置，用 OBB 扫掠阻止穿墙/穿地/穿顶
    if let Some(prev_ac) = prev_acoustic_bevy {
        let prev_obb = prev_ac + ac_to_cab_world;
        let delta = eval.obb_center_bevy - prev_obb;
        let dist = delta.length();
        if dist > 1e-4 {
            if let Ok(dir) = Dir3::new(delta / dist) {
                if let Some((toi, _)) = query.sweep_obb(half, prev_obb, rot, dir, dist, 0.015) {
                    let safe_obb = prev_obb + *dir * (toi - 0.005).max(0.0);
                    let safe_ac = safe_obb - ac_to_cab_world;
                    if let MountAssembly::FreeMount {
                        acoustic_pos_rart, ..
                    } = &mut rig.mount
                    {
                        *acoustic_pos_rart = bevy_to_rart_vec3(safe_ac);
                    }
                }
            }
        }
    }

    // 2. 重叠推离兜底（防止初始放置或旋转导致角点触壁）
    for _ in 0..8 {
        let ev = evaluate_rig_kinematics(rig);
        if !query.obb_intersects(ev.obb_center_bevy, ev.obb_rotation_bevy, half) {
            break;
        }
        let push = compute_3d_push(ev.obb_center_bevy, ev.obb_rotation_bevy, half, query);
        if push.length_squared() < 1e-6 {
            break;
        }
        if let MountAssembly::FreeMount {
            acoustic_pos_rart, ..
        } = &mut rig.mount
        {
            let ac_bevy = rart_to_bevy_vec3(*acoustic_pos_rart) + push;
            *acoustic_pos_rart = bevy_to_rart_vec3(ac_bevy);
        }
    }
}

/// 沿 8 个水平方向及箱体 8 个角点探测近墙/斜坡并合成水平推离向量。
fn compute_horizontal_wall_push<Q: RoomSurfaceQuery>(
    center: Vec3,
    rot: Quat,
    half: Vec3,
    query: &Q,
) -> Vec3 {
    let mut total_push = Vec3::ZERO;
    let margin = 0.025f32;
    for k in 0..8 {
        let ang = (k as f32) * std::f32::consts::FRAC_PI_4;
        let dir_v = Vec3::new(ang.cos(), 0.0, ang.sin());
        let Ok(dir) = Dir3::new(dir_v) else {
            continue;
        };
        let req = obb_half_projection_along(rot, half, dir_v) + margin;
        if let Some((dist, normal)) = query.cast_ray(center, dir, req + 0.05) {
            if dist < req {
                let pen = req - dist;
                let horiz_n = Vec3::new(normal.x, 0.0, normal.z).normalize_or(-dir_v);
                total_push += horiz_n * pen;
            }
        }
    }
    // 额外从箱体中心向 8 个角点发射射线，精准捕获侵入箱体角部的斜墙/立柱边棱
    for sx in [-1.0f32, 1.0] {
        for sy in [-1.0f32, 1.0] {
            for sz in [-1.0f32, 1.0] {
                let corner_off = rot * Vec3::new(sx * half.x, sy * half.y, sz * half.z);
                let len = corner_off.length();
                if len < 1e-5 {
                    continue;
                }
                let dir_v = corner_off / len;
                let Ok(dir) = Dir3::new(dir_v) else {
                    continue;
                };
                if let Some((dist, normal)) = query.cast_ray(center, dir, len + margin) {
                    if dist < len + margin {
                        let pen = (len + margin - dist) * dir_v.dot(-normal).max(0.25);
                        let horiz_n = Vec3::new(normal.x, 0.0, normal.z);
                        if horiz_n.length_squared() > 0.04 {
                            total_push += horiz_n.normalize() * (pen + 0.008);
                        }
                    }
                }
            }
        }
    }
    if total_push.length() > 0.6 {
        total_push = total_push.normalize() * 0.6;
    }
    total_push
}

/// 沿 6 坐标轴 + 6 箱体面心 + 8 箱体角点探测房间壳体（含斜顶/斜坡/转角）并合成最优推离向量。
fn compute_3d_push<Q: RoomSurfaceQuery>(
    center: Vec3,
    rot: Quat,
    half: Vec3,
    query: &Q,
) -> Vec3 {
    let margin = 0.025f32;
    let mut best_pen = 0.0f32;
    let mut best_push = Vec3::ZERO;

    // 1. 从中心向 8 个 OBB 角点与 6 个 OBB 面心发射精确射线（直接捕获斜墙/斜顶对角点的侵入）
    let mut local_targets = Vec::with_capacity(14);
    for sx in [-1.0f32, 1.0] {
        for sy in [-1.0f32, 1.0] {
            for sz in [-1.0f32, 1.0] {
                local_targets.push(Vec3::new(sx * half.x, sy * half.y, sz * half.z));
            }
        }
    }
    local_targets.extend_from_slice(&[
        Vec3::new(half.x, 0.0, 0.0),
        Vec3::new(-half.x, 0.0, 0.0),
        Vec3::new(0.0, half.y, 0.0),
        Vec3::new(0.0, -half.y, 0.0),
        Vec3::new(0.0, 0.0, half.z),
        Vec3::new(0.0, 0.0, -half.z),
    ]);

    for local_pt in local_targets {
        let world_off = rot * local_pt;
        let len = world_off.length();
        if len < 1e-5 {
            continue;
        }
        let dir_v = world_off / len;
        let Ok(dir) = Dir3::new(dir_v) else {
            continue;
        };
        let req = len + margin;
        if let Some((dist, normal)) = query.cast_ray(center, dir, req + 0.02) {
            if dist < req {
                let n = normal.normalize_or(-dir_v);
                let pen = (req - dist) * dir_v.dot(-n).max(0.25);
                if pen > best_pen {
                    best_pen = pen;
                    best_push = n * (pen + 0.012);
                }
            }
        }
    }

    // 2. 补充世界 6 轴探测作为兜底
    for dir_v in [
        Vec3::X,
        Vec3::NEG_X,
        Vec3::Y,
        Vec3::NEG_Y,
        Vec3::Z,
        Vec3::NEG_Z,
    ] {
        let Ok(dir) = Dir3::new(dir_v) else {
            continue;
        };
        let req = obb_half_projection_along(rot, half, dir_v) + margin;
        if let Some((dist, normal)) = query.cast_ray(center, dir, req + 0.05) {
            if dist < req {
                let pen = req - dist;
                if pen > best_pen {
                    best_pen = pen;
                    best_push = normal.normalize_or(-dir_v) * (pen + 0.010);
                }
            }
        }
    }
    best_push
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::room_pack::{collision_trimesh, LoadedRoom};
    use crate::speakers::SpeakerVisualKind;
    use std::path::PathBuf;

    /// Phase 2 Gate 1: 在真实 `cr4_v2.sabundle` 礼堂网格上吸附与约束全部 4 种支架
    /// （含壁挂极端 `pan=±80°, tilt=-45°` 角度、天花吊挂与自由摆位），断言 `obb_penetrates_mesh == false`！
    #[test]
    fn zero_penetration_gate_all_four_mounts_inside_real_cr4_mesh() {
        let pack_path =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("rooms/cr4_auditorium/room_pack.json");
        let room = LoadedRoom::load_pack(&pack_path).expect("加载 CR4 room_pack.json 失败");
        let (verts, indices) = collision_trimesh(&room.bundle);
        assert!(!verts.is_empty() && !indices.is_empty());

        let interior_origin = rart_to_bevy_vec3([5.0, 0.0, 2.2]);

        // 1) FloorStand：向下射向 CR4 地板并吸附，再验证旋转倾斜后仍零穿模
        let (f_dist, f_norm) = ray_cast_mesh(interior_origin, Vec3::NEG_Y, 20.0, &verts, &indices)
            .expect("CR4 内部向下射线应命中地板");
        let f_hit = interior_origin + Vec3::NEG_Y * f_dist;
        let mut floor_rig = SpeakerRigNode {
            id: "test_floor".into(),
            label: "Floor".into(),
            role: SpeakerRole::FullRange,
            visual_kind: SpeakerVisualKind::Jbl4367,
            speaker_key: None,
            gain_db: 0.0,
            channel_route: Some(0),
            mirror_pair_id: None,
            mount: MountAssembly::FloorStand {
                anchor_rart: [0.0; 3],
                stand_height_m: 0.65,
                yaw_deg: 25.0,
                tilt_deg: -18.0,
                base_radius_m: 0.28,
            },
        };
        snap_rig_to_ray_hit_mesh(&mut floor_rig, f_hit, f_norm, &verts, &indices);
        let ev_floor = evaluate_rig_kinematics(&floor_rig);
        assert!(
            !obb_penetrates_mesh(
                ev_floor.obb_center_bevy,
                ev_floor.obb_rotation_bevy,
                ev_floor.obb_half_extents_bevy,
                &verts,
                &indices
            ),
            "FloorStand 不得穿透 CR4 网格！center={:?}",
            ev_floor.obb_center_bevy
        );

        // 2) WallBracket：向 CR4 左侧墙 (+X in Bevy = -Y in RART) 发射射线吸附，并在极端 pan/tilt 下验证零穿模！
        let (w_dist, w_norm) = ray_cast_mesh(interior_origin, Vec3::X, 25.0, &verts, &indices)
            .expect("CR4 内部水平射线应命中侧墙");
        let w_hit = interior_origin + Vec3::X * w_dist;
        let mut wall_rig = SpeakerRigNode {
            id: "test_wall".into(),
            label: "Wall".into(),
            role: SpeakerRole::FullRange,
            visual_kind: SpeakerVisualKind::JblL100ClassicMkii,
            speaker_key: None,
            gain_db: 0.0,
            channel_route: Some(1),
            mirror_pair_id: None,
            mount: MountAssembly::FreeMount {
                acoustic_pos_rart: [5.0, 0.0, 2.2],
                yaw_deg: 0.0,
                pitch_deg: 0.0,
                roll_deg: 0.0,
            },
        };
        snap_rig_to_ray_hit_mesh(&mut wall_rig, w_hit, w_norm, &verts, &indices);
        assert!(matches!(wall_rig.mount, MountAssembly::WallBracket { .. }));

        for (pan, tilt) in [
            (0.0f32, 0.0f32),
            (80.0, -45.0),
            (-80.0, -45.0),
            (75.0, 20.0),
            (-60.0, -30.0),
        ] {
            if let MountAssembly::WallBracket {
                pan_deg,
                tilt_deg,
                arm_length_m,
                ..
            } = &mut wall_rig.mount
            {
                *pan_deg = pan;
                *tilt_deg = tilt;
                *arm_length_m = 0.08; // 故意压至最小，校验动态臂长与约束求解自动防穿墙
            }
            constrain_rig_to_mesh(&mut wall_rig, None, &verts, &indices);
            let ev_wall = evaluate_rig_kinematics(&wall_rig);
            if obb_penetrates_mesh(
                ev_wall.obb_center_bevy,
                ev_wall.obb_rotation_bevy,
                ev_wall.obb_half_extents_bevy,
                &verts,
                &indices,
            ) {
                let inv_rot = ev_wall.obb_rotation_bevy.inverse();
                let mut hits_dbg = Vec::new();
                for &[i0, i1, i2] in &indices {
                    let (a, b, c) = (verts[i0 as usize], verts[i1 as usize], verts[i2 as usize]);
                    let v0 = inv_rot * (a - ev_wall.obb_center_bevy);
                    let v1 = inv_rot * (b - ev_wall.obb_center_bevy);
                    let v2 = inv_rot * (c - ev_wall.obb_center_bevy);
                    if tri_intersects_local_aabb(v0, v1, v2, ev_wall.obb_half_extents_bevy) {
                        let n = (b - a).cross(c - a).normalize_or_zero();
                        hits_dbg.push((bevy_to_rart_vec3(a), bevy_to_rart_vec3(b), bevy_to_rart_vec3(c), bevy_to_rart_vec3(n)));
                    }
                }
                panic!(
                    "WallBracket (pan={pan}, tilt={tilt}) 穿透 CR4 墙体！mount={:?}, obb_center_rart={:?}, hits={:?}",
                    wall_rig.mount,
                    bevy_to_rart_vec3(ev_wall.obb_center_bevy),
                    hits_dbg
                );
            }
        }

        // 3) CeilingRig：向上射向 CR4 天花板并吸附，验证极端俯角 -65° 零穿模
        let (c_dist, c_norm) = ray_cast_mesh(interior_origin, Vec3::Y, 20.0, &verts, &indices)
            .expect("CR4 内部向上射线应命中天花板");
        let c_hit = interior_origin + Vec3::Y * c_dist;
        let mut ceil_rig = SpeakerRigNode {
            id: "test_ceil".into(),
            label: "Ceiling".into(),
            role: SpeakerRole::HeightMonitor,
            visual_kind: SpeakerVisualKind::GenericMonitor,
            speaker_key: None,
            gain_db: 0.0,
            channel_route: Some(2),
            mirror_pair_id: None,
            mount: MountAssembly::CeilingRig {
                ceiling_anchor_rart: [5.0, 0.0, 7.0],
                drop_length_m: 0.15,
                yaw_deg: 135.0,
                tilt_deg: -65.0,
                dual_wire: true,
            },
        };
        snap_rig_to_ray_hit_mesh(&mut ceil_rig, c_hit, c_norm, &verts, &indices);
        assert!(matches!(ceil_rig.mount, MountAssembly::CeilingRig { .. }));
        if let MountAssembly::CeilingRig {
            drop_length_m,
            tilt_deg,
            ..
        } = &mut ceil_rig.mount
        {
            *drop_length_m = 0.15;
            *tilt_deg = -65.0;
        }
        constrain_rig_to_mesh(&mut ceil_rig, None, &verts, &indices);
        let ev_ceil = evaluate_rig_kinematics(&ceil_rig);
        assert!(
            !obb_penetrates_mesh(
                ev_ceil.obb_center_bevy,
                ev_ceil.obb_rotation_bevy,
                ev_ceil.obb_half_extents_bevy,
                &verts,
                &indices
            ),
            "CeilingRig 不得穿透 CR4 顶棚！mount={:?}",
            ceil_rig.mount
        );

        // 4) FreeMount：从室内拖拽强行试图穿过右侧墙，扫掠+推离必须停在墙内侧且零穿模
        let prev_ac = interior_origin;
        let attempted_through_wall = interior_origin + Vec3::X * (w_dist + 2.0);
        let mut free_rig = SpeakerRigNode {
            id: "test_free".into(),
            label: "Free".into(),
            role: SpeakerRole::FullRange,
            visual_kind: SpeakerVisualKind::GenericMonitor,
            speaker_key: None,
            gain_db: 0.0,
            channel_route: Some(3),
            mirror_pair_id: None,
            mount: MountAssembly::FreeMount {
                acoustic_pos_rart: bevy_to_rart_vec3(attempted_through_wall),
                yaw_deg: -45.0,
                pitch_deg: 15.0,
                roll_deg: 12.0,
            },
        };
        constrain_rig_to_mesh(&mut free_rig, Some(prev_ac), &verts, &indices);
        let ev_free = evaluate_rig_kinematics(&free_rig);
        assert!(
            ev_free.obb_center_bevy.x < w_hit.x,
            "FreeMount 扫掠应被侧墙阻挡在室内侧: x={:.3} vs wall_x={:.3}",
            ev_free.obb_center_bevy.x,
            w_hit.x
        );
        assert!(
            !obb_penetrates_mesh(
                ev_free.obb_center_bevy,
                ev_free.obb_rotation_bevy,
                ev_free.obb_half_extents_bevy,
                &verts,
                &indices
            ),
            "FreeMount 不得穿透 CR4 墙体！center={:?}",
            ev_free.obb_center_bevy
        );
    }
}
