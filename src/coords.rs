//! RART 右手 Z-up 世界/头体系 ↔ Bevy / glTF 右手 Y-up 世界/相机系 严格刚体坐标变换。
//!
//! # 坐标系约定（`PLAN25 §4.4`）
//! - **RART**（右手 Z-up）：`+X` 前、`+Y` 左、`+Z` 上；
//!   `+yaw` 绕 `+Z` 左转、`+pitch` 绕 `+Y` 低头、`+roll` 绕 `+X` 右倾。
//! - **Bevy / glTF**（右手 Y-up）：`+X` 右、`+Y` 上、`-Z` 前（默认相机看向 `-Z`）。
//!
//! # 纯旋转基变换矩阵（$\det(M) = +1$，零镜像翻转）
//! ```text
//! p_bevy = (-y_rart,  z_rart, -x_rart)
//! p_rart = (-z_bevy, -x_bevy,  y_bevy)
//! ```
//! 因 $M \in SO(3)$ 为严格右手正交旋转，单位四元数的虚部矢量与 3D 向量按同一矩阵变换：
//! ```text
//! q_bevy = (w, M * v_rart) = Quat::from_xyzw(-v_y, v_z, -v_x, w)
//! ```

use bevy::math::{Quat as BevyQuat, Vec3 as BevyVec3};
use rart_core::pose::math::Quat as RartQuat;

/// 将 RART 坐标/向量 `[x_front, y_left, z_up]` 变换至 Bevy 坐标 `Vec3(x_right, y_up, z_back)`。
#[inline]
pub fn rart_to_bevy_vec3(p: [f64; 3]) -> BevyVec3 {
    BevyVec3::new(-p[1] as f32, p[2] as f32, -p[0] as f32)
}

/// 将 RART `f32` 坐标/向量变换至 Bevy `Vec3`。
#[inline]
pub fn rart_to_bevy_vec3_f32(p: [f32; 3]) -> BevyVec3 {
    BevyVec3::new(-p[1], p[2], -p[0])
}

/// 将 Bevy 坐标/向量 `Vec3(x_right, y_up, z_back)` 变换回 RART `[x_front, y_left, z_up]`。
#[inline]
pub fn bevy_to_rart_vec3(v: BevyVec3) -> [f64; 3] {
    [-v.z as f64, -v.x as f64, v.y as f64]
}

/// 将 RART 姿态四元数（世界/头体系，右手 Z-up）刚体共轭变换至 Bevy 相机/节点四元数（右手 Y-up）。
/// （Phase 2 将用于 IMU 头追姿态直接驱动 Bevy 相机。）
#[allow(dead_code)]
#[inline]
pub fn rart_to_bevy_quat(q: RartQuat) -> BevyQuat {
    let qn = q.normalize();
    BevyQuat::from_xyzw(-qn.y as f32, qn.z as f32, -qn.x as f32, qn.w as f32).normalize()
}

/// 将 Bevy 相机/节点四元数（右手 Y-up）变换回 RART 姿态四元数（右手 Z-up）。
#[inline]
pub fn bevy_to_rart_quat(q: BevyQuat) -> RartQuat {
    let qn = q.normalize();
    RartQuat {
        w: qn.w as f64,
        x: -qn.z as f64,
        y: -qn.x as f64,
        z: qn.y as f64,
    }
    .normalize()
}

/// 由 RART 水平偏航角（度，绕 `+Z` 左转；`0°` 朝 `+X`，`90°` 朝 `+Y`，`180°` 朝 `-X`）构造 Bevy 朝向四元数。
#[inline]
pub fn bevy_quat_from_rart_yaw_deg(yaw_deg: f64) -> BevyQuat {
    BevyQuat::from_rotation_y(yaw_deg.to_radians() as f32)
}

/// 从 RART 听者指向声源的方向角（度，绕 `+Z`，用于落座/自动对准舞台）。
pub fn rart_facing_yaw_deg(from_rart: [f64; 3], to_rart: [f64; 3]) -> f64 {
    let dx = to_rart[0] - from_rart[0];
    let dy = to_rart[1] - from_rart[1];
    if dx * dx + dy * dy < 1e-12 {
        0.0
    } else {
        dy.atan2(dx).to_degrees()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_vec3(a: BevyVec3, b: BevyVec3, eps: f32) {
        assert!(
            (a - b).length() < eps,
            "Vec3 不一致: got={a:?}, expected={b:?}, diff={}",
            (a - b).length()
        );
    }

    #[test]
    fn basis_axes_and_roundtrip_are_exact() {
        // RART +X (前) → Bevy -Z
        approx_vec3(rart_to_bevy_vec3([1.0, 0.0, 0.0]), BevyVec3::NEG_Z, 1e-6);
        // RART +Y (左) → Bevy -X
        approx_vec3(rart_to_bevy_vec3([0.0, 1.0, 0.0]), BevyVec3::NEG_X, 1e-6);
        // RART +Z (上) → Bevy +Y
        approx_vec3(rart_to_bevy_vec3([0.0, 0.0, 1.0]), BevyVec3::Y, 1e-6);

        let p = [8.5, -2.3, 1.65];
        let back = bevy_to_rart_vec3(rart_to_bevy_vec3(p));
        for i in 0..3 {
            assert!((back[i] - p[i]).abs() < 1e-5);
        }
    }

    #[test]
    fn yaw_pitch_roll_directions_match_head_camera_semantics() {
        // 1) 向左转头 +30°（RART +yaw 绕 +Z）：相机视线从 -Z 转向左侧 (-X)
        let q_yaw = rart_to_bevy_quat(RartQuat::from_ypr_deg(30.0, 0.0, 0.0));
        let fwd_yaw = q_yaw * BevyVec3::NEG_Z;
        assert!(fwd_yaw.x < -0.49 && fwd_yaw.x > -0.51, "左转应看向 -X: {fwd_yaw:?}");
        assert!(fwd_yaw.y.abs() < 1e-5);

        // 2) 低头 +20°（RART +pitch 绕 +Y）：相机视线从 -Z 向下 (-Y)
        let q_pitch = rart_to_bevy_quat(RartQuat::from_ypr_deg(0.0, 20.0, 0.0));
        let fwd_pitch = q_pitch * BevyVec3::NEG_Z;
        assert!(fwd_pitch.y < -0.33 && fwd_pitch.y > -0.35, "低头应看向 -Y: {fwd_pitch:?}");
        assert!(fwd_pitch.x.abs() < 1e-5);

        // 3) 向右歪头 +15°（RART +roll 绕 +X）：相机头顶从 +Y 偏向右 (+X)
        let q_roll = rart_to_bevy_quat(RartQuat::from_ypr_deg(0.0, 0.0, 15.0));
        let up_roll = q_roll * BevyVec3::Y;
        assert!(up_roll.x > 0.25 && up_roll.x < 0.27, "右倾头顶应偏向 +X: {up_roll:?}");
    }

    #[test]
    fn quaternion_conjugation_is_group_homomorphism_and_vector_equivariant() {
        let q1 = RartQuat::from_ypr_deg(42.0, -17.0, 9.0);
        let q2 = RartQuat::from_ypr_deg(-65.0, 23.0, -14.0);
        let prod_direct = rart_to_bevy_quat(q1.mul(q2));
        let prod_mapped = (rart_to_bevy_quat(q1) * rart_to_bevy_quat(q2)).normalize();
        assert!(
            prod_direct.dot(prod_mapped).abs() > 0.999999,
            "四元数乘法同态不成立: {prod_direct:?} vs {prod_mapped:?}"
        );

        // 旋转等变性：M(q * v) == M(q) * M(v)
        let v_rart = [1.3, -2.7, 0.8];
        let lhs = rart_to_bevy_vec3(q1.rotate(v_rart));
        let rhs = rart_to_bevy_quat(q1) * rart_to_bevy_vec3(v_rart);
        approx_vec3(lhs, rhs, 1e-5);

        // 往返精度
        let q1_back = bevy_to_rart_quat(rart_to_bevy_quat(q1));
        let dot = (q1.w * q1_back.w + q1.x * q1_back.x + q1.y * q1_back.y + q1.z * q1_back.z).abs();
        assert!(dot > 0.999999, "四元数往返误差过大: dot={dot}");
    }
}
