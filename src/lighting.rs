//! 建筑室内分层光照样板、舞台声源道具与画质阴影同步（`PLAN25 Phase 2`）。

use bevy::prelude::*;
use serde::{Deserialize, Serialize};

use crate::coords::rart_to_bevy_vec3;
use crate::room_pack::RoomPack;
use crate::stereo::StereoConfig;

/// `room_pack.json` 可选室内照明配置（缺省使用 `concert_hall` 暖调音乐厅样板）。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LightingSpec {
    #[serde(default = "default_preset")]
    pub preset: String,
    #[serde(default = "default_ambient")]
    pub ambient_brightness: f32,
    #[serde(default = "default_true")]
    pub fog_enabled: bool,
    #[serde(default = "default_exposure_scale")]
    pub light_intensity_scale: f32,
}

fn default_preset() -> String {
    "concert_hall".into()
}
fn default_ambient() -> f32 {
    240.0
}
fn default_true() -> bool {
    true
}
fn default_exposure_scale() -> f32 {
    1.0
}

impl Default for LightingSpec {
    fn default() -> Self {
        Self {
            preset: default_preset(),
            ambient_brightness: default_ambient(),
            fog_enabled: true,
            light_intensity_scale: 1.0,
        }
    }
}

/// 标记随画质预设开关阴影的舞台主聚光灯（Balanced/High 均开阴影）。
#[derive(Component)]
pub struct StageSpotLight;

/// 标记随画质预设（High）开关阴影的舞台副聚光灯。
#[derive(Component)]
pub struct StageSpotSecondaryLight;

/// 仅当房间包明确为 `cr4_auditorium` 且几何包围盒与 CR4 世界坐标系匹配时启用专属精调布光，
/// 避免将 CR4 固定世界坐标灯光错误套用到其他大尺度 `.sabundle` 房间。
fn is_cr4_bespoke_layout(pack: &RoomPack, lo_rart: [f64; 3], hi_rart: [f64; 3]) -> bool {
    let len_x = (hi_rart[0] - lo_rart[0]).abs();
    let span_y = (hi_rart[1] - lo_rart[1]).abs();
    pack.id.eq_ignore_ascii_case("cr4_auditorium")
        && len_x > 20.0
        && span_y > 14.0
        && hi_rart[2] > 10.5
        && lo_rart[0] < -4.0
        && hi_rart[0] > 10.0
        && lo_rart[1] < -6.0
        && hi_rart[1] > 6.0
}

/// 按房间包围盒与主声源位置生成分层音乐厅/室内建筑灯光（对齐 `rart-showcase` 暖金建筑布光，适配室内 `Exposure { ev100: 7.5 }`）。
pub fn spawn_room_lighting(
    commands: &mut Commands,
    pack: &RoomPack,
    lo_rart: [f64; 3],
    hi_rart: [f64; 3],
    stereo: &StereoConfig,
) {
    let spec = &pack.lighting;
    let scale = spec.light_intensity_scale.clamp(0.2, 4.0);
    let is_studio = spec.preset.eq_ignore_ascii_case("studio");

    let center_rart = [
        0.5 * (lo_rart[0] + hi_rart[0]),
        0.5 * (lo_rart[1] + hi_rart[1]),
        0.5 * (lo_rart[2] + hi_rart[2]),
    ];
    let center_bevy = rart_to_bevy_vec3(center_rart);
    let len_x = (hi_rart[0] - lo_rart[0]).abs().max(4.0);
    let span_y = (hi_rart[1] - lo_rart[1]).abs().max(4.0);
    let ceiling_y = hi_rart[2] as f32;
    let floor_y = lo_rart[2] as f32;
    let light_y = (ceiling_y - 1.1).max(floor_y + 2.6);

    // 1. 柔和暖白室内环境底光（类似 Three.js HemisphereLight 托起暗部细节，无死黑）
    let ambient_color = if is_studio {
        Color::srgb(0.90, 0.93, 0.98)
    } else {
        Color::srgb(1.0, 0.945, 0.863)
    };
    commands.insert_resource(GlobalAmbientLight {
        color: ambient_color,
        brightness: (spec.ambient_brightness * 0.62) * scale,
        ..default()
    });

    // 2. 柔和大尺度建筑顶补方向光（不投射阴影，避免封闭礼堂屋顶在 High 画质下将厅内整片遮黑）
    commands.spawn((
        Name::new("ArchitecturalFillLight"),
        DirectionalLight {
            illuminance: (if is_studio { 420.0 } else { 320.0 }) * scale,
            shadow_maps_enabled: false,
            color: Color::srgb(1.0, 0.94, 0.85),
            ..default()
        },
        Transform::from_xyz(center_bevy.x + 6.0, ceiling_y + 8.0, center_bevy.z - 4.0)
            .looking_at(center_bevy, Vec3::Y),
    ));

    // 3. 舞台左右对称双聚光主灯（CR4 使用与 showcase 对齐的精调灯位；其他任意房间按包围盒与声源自适应）
    let is_cr4_layout = is_cr4_bespoke_layout(pack, lo_rart, hi_rart);
    if is_cr4_layout {
        let spot_l_pos = Vec3::new(5.0, 10.5, -4.5);
        let spot_l_tgt = Vec3::new(3.5, 0.8, 0.2);
        commands.spawn((
            Name::new("StageKeySpotLight_L"),
            StageSpotLight,
            SpotLight {
                color: Color::srgb(1.0, 0.906, 0.761),
                intensity: 3_200_000.0 * scale,
                range: 38.0,
                radius: 0.40,
                inner_angle: 0.42,
                outer_angle: 0.96,
                shadow_maps_enabled: stereo.quality.stage_shadows(),
                ..default()
            },
            Transform::from_translation(spot_l_pos).looking_at(spot_l_tgt, Vec3::Y),
        ));

        let spot_r_pos = Vec3::new(-5.0, 10.5, -4.5);
        let spot_r_tgt = Vec3::new(-3.5, 0.8, 0.2);
        commands.spawn((
            Name::new("StageKeySpotLight_R"),
            StageSpotSecondaryLight,
            SpotLight {
                color: Color::srgb(1.0, 0.906, 0.761),
                intensity: 3_200_000.0 * scale,
                range: 38.0,
                radius: 0.40,
                inner_angle: 0.42,
                outer_angle: 0.96,
                shadow_maps_enabled: stereo.quality.key_dir_shadows(),
                ..default()
            },
            Transform::from_translation(spot_r_pos).looking_at(spot_r_tgt, Vec3::Y),
        ));

        // 4. 礼堂内部暖白吊顶主灯 + 左右侧墙标识精准洗墙灯 + 舞台后墙暖补光（完全对齐 showcase 布局）
        let pts: [(&str, Vec3, Color, f32, f32); 5] = [
            (
                "CeilingLight_Front",
                Vec3::new(0.0, 9.8, -5.0),
                Color::srgb(1.0, 0.941, 0.847),
                850_000.0 * scale,
                34.0,
            ),
            (
                "CeilingLight_Rear",
                Vec3::new(0.0, 10.2, -13.0),
                Color::srgb(1.0, 0.914, 0.800),
                800_000.0 * scale,
                36.0,
            ),
            (
                "LeftMuralWallWash",
                Vec3::new(9.5, 8.6, -4.2),
                Color::srgb(1.0, 0.933, 0.839),
                640_000.0 * scale,
                24.0,
            ),
            (
                "RightMuralWallWash",
                Vec3::new(-9.5, 8.6, -4.2),
                Color::srgb(1.0, 0.933, 0.839),
                640_000.0 * scale,
                24.0,
            ),
            (
                "StageRearWarmFill",
                Vec3::new(0.0, 6.5, 3.5),
                Color::srgb(1.0, 0.894, 0.741),
                680_000.0 * scale,
                24.0,
            ),
        ];
        for (name, pos, color, intensity, range) in pts {
            commands.spawn((
                Name::new(name),
                PointLight {
                    intensity,
                    range,
                    radius: 0.45,
                    color,
                    shadow_maps_enabled: false,
                    ..default()
                },
                Transform::from_translation(pos),
            ));
        }
    } else {
        // 通用任意 `.sabundle` 房间自适应布光（所有灯位严格约束在房间包围盒内部，适配任意原点与层高）
        let spot_y = (ceiling_y - 0.8).clamp(floor_y + 1.8, (ceiling_y - 0.35).max(floor_y + 1.8));
        if let Some(src0) = pack.default_sources.first() {
            let src_rart = src0.pos_rart;
            // 向房间几何中心方向偏移一点作为聚光灯悬吊点，确保位于厅内
            let dx = center_rart[0] - src_rart[0];
            let dy = center_rart[1] - src_rart[1];
            let d = (dx * dx + dy * dy).sqrt();
            let step = (0.18 * len_x).clamp(1.2, 3.2).min(d * 0.5);
            let (sx, sy) = if d > 1e-4 {
                (src_rart[0] + dx / d * step, src_rart[1] + dy / d * step)
            } else {
                (src_rart[0], src_rart[1])
            };
            let spot_pos = rart_to_bevy_vec3([
                sx.clamp(lo_rart[0] + 0.5, hi_rart[0] - 0.5),
                sy.clamp(lo_rart[1] + 0.5, hi_rart[1] - 0.5),
                spot_y as f64,
            ]);
            let src_bevy = rart_to_bevy_vec3(src_rart);
            commands.spawn((
                Name::new("StageKeySpotLight"),
                StageSpotLight,
                SpotLight {
                    color: Color::srgb(1.0, 0.91, 0.76),
                    intensity: 2_600_000.0 * scale,
                    range: (len_x.max(span_y) as f32 * 1.4).clamp(18.0, 48.0),
                    radius: 0.35,
                    inner_angle: 0.36,
                    outer_angle: 0.85,
                    shadow_maps_enabled: stereo.quality.stage_shadows(),
                    ..default()
                },
                Transform::from_translation(spot_pos).looking_at(src_bevy, Vec3::Y),
            ));
        }
        let xs = [
            lo_rart[0] + 0.25 * len_x,
            lo_rart[0] + 0.55 * len_x,
            lo_rart[0] + 0.80 * len_x,
        ];
        let range = (len_x.max(span_y) as f32 * 1.35).clamp(18.0, 46.0);
        for (i, rx) in xs.iter().enumerate() {
            let p = rart_to_bevy_vec3([*rx, center_rart[1], light_y as f64]);
            commands.spawn((
                Name::new(format!("CeilingCanopyLight_{i}")),
                PointLight {
                    intensity: 750_000.0 * scale,
                    range,
                    radius: 0.45,
                    color: Color::srgb(1.0, 0.93, 0.82),
                    shadow_maps_enabled: false,
                    ..default()
                },
                Transform::from_translation(p),
            ));
        }
    }
}

/// 构造轻量指数空气透视雾（严格对齐 showcase `FogExp2(0x12100f, 0.0085)`，保留 30 m 纵深而不发灰发暗）。
pub fn interior_fog(pack: &RoomPack) -> DistanceFog {
    if !pack.lighting.fog_enabled {
        return DistanceFog {
            color: Color::NONE,
            falloff: FogFalloff::Linear {
                start: 1000.0,
                end: 2000.0,
            },
            ..default()
        };
    }
    DistanceFog {
        color: Color::srgba(0.071, 0.063, 0.059, 1.0),
        falloff: FogFalloff::Exponential { density: 0.0085 },
        ..default()
    }
}

/// 随画质预设动态开关舞台主/副聚光灯实时阴影。
pub fn sync_quality_lights_system(
    stereo: Res<StereoConfig>,
    mut q_spot: Query<&mut SpotLight, (With<StageSpotLight>, Without<StageSpotSecondaryLight>)>,
    mut q_spot2: Query<&mut SpotLight, (With<StageSpotSecondaryLight>, Without<StageSpotLight>)>,
) {
    if !stereo.is_changed() {
        return;
    }
    let spot_sh = stereo.quality.stage_shadows();
    for mut l in &mut q_spot {
        l.shadow_maps_enabled = spot_sh;
    }
    let spot2_sh = stereo.quality.key_dir_shadows();
    for mut l in &mut q_spot2 {
        l.shadow_maps_enabled = spot2_sh;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn bespoke_cr4_lighting_requires_cr4_id_and_matching_bounds() {
        let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("rooms/cr4_auditorium/room_pack.json");
        let cr4_pack = RoomPack::from_json_file(&p).expect("load CR4 pack");
        assert!(is_cr4_bespoke_layout(
            &cr4_pack,
            [-7.5, -10.5, 0.0],
            [20.5, 10.5, 12.2]
        ));

        // 同样大尺度但非 CR4 的其他礼堂不得命中 CR4 硬编码世界坐标
        let mut other_pack = cr4_pack.clone();
        other_pack.id = "custom_concert_hall".into();
        assert!(!is_cr4_bespoke_layout(
            &other_pack,
            [0.0, 0.0, 0.0],
            [28.0, 20.0, 12.0]
        ));

        // 层高不足 10.5 m 时也不得使用 CR4 固定灯位
        assert!(!is_cr4_bespoke_layout(
            &cr4_pack,
            [-7.5, -10.5, 0.0],
            [20.5, 10.5, 8.0]
        ));
    }
}
