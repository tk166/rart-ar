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

/// 标记随画质预设开关阴影的舞台主聚光灯。
#[derive(Component)]
pub struct StageSpotLight;

/// 标记随画质预设（High）开关阴影的天窗方向主光。
#[derive(Component)]
pub struct KeyDirectionalLight;

/// 按房间包围盒与主声源位置生成分层音乐厅/室内建筑灯光。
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
    let light_y = (ceiling_y - 1.2).max(floor_y + 2.6);

    // 1. 柔和暖灰环境底光（避免阴影死黑，同时保留充足立体明暗对比）
    let ambient_color = if is_studio {
        Color::srgb(0.84, 0.88, 0.95)
    } else {
        Color::srgb(0.95, 0.89, 0.82)
    };
    commands.insert_resource(GlobalAmbientLight {
        color: ambient_color,
        brightness: spec.ambient_brightness * scale,
        ..default()
    });

    // 2. 侧上方斜射建筑主方向光（拉出竖向木格栅与砖墙的法线凹凸质感）
    commands.spawn((
        Name::new("KeyDirectionalLight"),
        KeyDirectionalLight,
        DirectionalLight {
            illuminance: (if is_studio { 3200.0 } else { 2600.0 }) * scale,
            shadow_maps_enabled: stereo.quality.key_dir_shadows(),
            color: Color::srgb(1.0, 0.94, 0.86),
            ..default()
        },
        Transform::from_xyz(center_bevy.x + 8.0, ceiling_y + 10.0, center_bevy.z + 6.0)
            .looking_at(center_bevy, Vec3::Y),
    ));

    // 3. 舞台焦点暖色聚光灯（打亮主声源与实木舞台，形成音乐厅核心视觉锚点）
    if let Some(src0) = pack.default_sources.first() {
        let src_bevy = rart_to_bevy_vec3(src0.pos_rart);
        let spot_pos = Vec3::new(
            src_bevy.x,
            (ceiling_y - 1.0).max(src_bevy.y + 3.2),
            src_bevy.z - 2.6,
        );
        commands.spawn((
            Name::new("StageKeySpotLight"),
            StageSpotLight,
            SpotLight {
                color: Color::srgb(1.0, 0.90, 0.74),
                intensity: 14_000_000.0 * scale,
                range: 36.0,
                radius: 0.35,
                inner_angle: 0.32,
                outer_angle: 0.72,
                shadow_maps_enabled: stereo.quality.stage_shadows(),
                ..default()
            },
            Transform::from_translation(spot_pos).looking_at(src_bevy, Vec3::Y),
        ));
    }

    // 4. 吊顶建筑暖白灯阵（沿大厅纵轴均匀布设 3 盏顶灯 + 2 盏侧墙暖调洗墙灯）
    let xs = [
        lo_rart[0] + 0.24 * len_x,
        lo_rart[0] + 0.52 * len_x,
        lo_rart[0] + 0.78 * len_x,
    ];
    for (i, rx) in xs.iter().enumerate() {
        let p = rart_to_bevy_vec3([*rx, center_rart[1], light_y as f64]);
        let intensity = if i == 0 {
            3_600_000.0 * scale
        } else {
            2_400_000.0 * scale
        };
        commands.spawn((
            Name::new(format!("CeilingCanopyLight_{i}")),
            PointLight {
                intensity,
                range: 42.0,
                radius: 0.45,
                color: Color::srgb(1.0, 0.92, 0.80),
                shadow_maps_enabled: false,
                ..default()
            },
            Transform::from_translation(p),
        ));
    }

    // 左右侧墙暖色洗墙灯（突出侧墙木饰面与砖墙的立体纵深，SBS 3D 下极富层次）
    let wall_y_off = (span_y * 0.36).min(10.0);
    let wall_z = (floor_y + 4.2).min(light_y - 0.5) as f64;
    for (side_name, sy) in [("LeftWallWash", wall_y_off), ("RightWallWash", -wall_y_off)] {
        let p = rart_to_bevy_vec3([center_rart[0], center_rart[1] + sy, wall_z]);
        commands.spawn((
            Name::new(side_name),
            PointLight {
                intensity: 1_500_000.0 * scale,
                range: 28.0,
                radius: 0.35,
                color: Color::srgb(1.0, 0.84, 0.66),
                shadow_maps_enabled: false,
                ..default()
            },
            Transform::from_translation(p),
        ));
    }
}

/// 构造室内柔和空气透视雾组件（增强大礼堂 30 m 纵深立体感）。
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
        color: Color::srgba(0.09, 0.08, 0.08, 0.72),
        falloff: FogFalloff::Linear {
            start: 10.0,
            end: 58.0,
        },
        ..default()
    }
}

/// 随画质预设动态开关舞台与主方向光实时阴影。
pub fn sync_quality_lights_system(
    stereo: Res<StereoConfig>,
    mut q_spot: Query<&mut SpotLight, With<StageSpotLight>>,
    mut q_dir: Query<&mut DirectionalLight, With<KeyDirectionalLight>>,
) {
    if !stereo.is_changed() {
        return;
    }
    let spot_sh = stereo.quality.stage_shadows();
    for mut l in &mut q_spot {
        l.shadow_maps_enabled = spot_sh;
    }
    let dir_sh = stereo.quality.key_dir_shadows();
    for mut l in &mut q_dir {
        l.shadow_maps_enabled = dir_sh;
    }
}
