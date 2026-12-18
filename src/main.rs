//! `rart-ar` — 基于 Bevy 0.20 + Avian3D + `rart-spatial` 的跨平台 3D 空间音频漫游与 AR 客户端。

mod audio;
mod coords;
mod player;
mod room_pack;
mod ui;

use std::path::PathBuf;

use avian3d::prelude::*;
use bevy::asset::RenderAssetUsages;
use bevy::mesh::{Indices, PrimitiveTopology};
use bevy::prelude::*;
use bevy_egui::{EguiPlugin, EguiPrimaryContextPass};

use crate::audio::{sync_audio_system, AudioBridge};
use crate::coords::rart_to_bevy_vec3;
use crate::player::{
    player_look_system, player_move_and_seat_system, spawn_player, spawn_seat_markers, PlayerState,
};
use crate::room_pack::{
    acoustic_meshes_by_material, bundle_bbox_rart, collision_trimesh, LoadedRoom,
};
use crate::ui::{hud_ui_system, HudState};

struct CliArgs {
    room: Option<PathBuf>,
    bundle: Option<PathBuf>,
    scene: Option<PathBuf>,
    hrtf: Option<PathBuf>,
    audio: Option<PathBuf>,
    device: Option<String>,
    gain_db: f32,
    no_audio: bool,
}

impl Default for CliArgs {
    fn default() -> Self {
        Self {
            room: None,
            bundle: None,
            scene: None,
            hrtf: None,
            audio: None,
            device: None,
            gain_db: -6.0,
            no_audio: false,
        }
    }
}

fn parse_cli_args() -> Result<CliArgs, String> {
    let mut args = CliArgs::default();
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                println!(
                    "rart-ar —— RART 3D Spatial Audio Listening Room (Bevy 0.20)\n\n\
                     Usage:\n\
                       rart-ar [--room <room_pack.json> | --bundle <x.sabundle> [--scene <scene.json>]]\n\
                               [--hrtf <x.sahrf>] [--audio <dry.wav>] [--device <name>]\n\
                               [--gain-db -6.0] [--no-audio]\n"
                );
                std::process::exit(0);
            }
            "--room" => args.room = Some(PathBuf::from(it.next().ok_or("--room 缺少路径参数")?)),
            "--bundle" => {
                args.bundle = Some(PathBuf::from(it.next().ok_or("--bundle 缺少路径参数")?))
            }
            "--scene" => {
                args.scene = Some(PathBuf::from(it.next().ok_or("--scene 缺少路径参数")?))
            }
            "--hrtf" => args.hrtf = Some(PathBuf::from(it.next().ok_or("--hrtf 缺少路径参数")?)),
            "--audio" => {
                args.audio = Some(PathBuf::from(it.next().ok_or("--audio 缺少路径参数")?))
            }
            "--device" => args.device = Some(it.next().ok_or("--device 缺少设备名称")?),
            "--gain-db" => {
                let v = it.next().ok_or("--gain-db 缺少数值")?;
                args.gain_db = v.parse().map_err(|_| format!("无效 --gain-db: {v}"))?;
            }
            "--no-audio" => args.no_audio = true,
            other => return Err(format!("未知参数: {other}（使用 --help 查看用法）")),
        }
    }
    Ok(args)
}

#[derive(Resource)]
struct StartupRoom(LoadedRoom);

fn main() {
    let cli = match parse_cli_args() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("参数错误: {e}");
            std::process::exit(2);
        }
    };

    let loaded_room = if let Some(bp) = &cli.bundle {
        LoadedRoom::from_standalone_bundle(bp, cli.scene.as_deref())
    } else {
        let pack_path = cli.room.clone().unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("rooms/cr4_auditorium/room_pack.json")
        });
        LoadedRoom::load_pack(&pack_path)
    };
    let loaded_room = match loaded_room {
        Ok(r) => r,
        Err(e) => {
            eprintln!("加载房间失败: {e}");
            std::process::exit(1);
        }
    };
    eprintln!(
        "[rart-ar] Loaded room '{}' ({} tris) from {}",
        loaded_room.pack.id,
        loaded_room.bundle.geometry.num_triangles(),
        loaded_room.bundle_path.display()
    );

    let audio_bridge = AudioBridge::start(
        &loaded_room,
        cli.hrtf.as_deref(),
        cli.audio.as_deref(),
        cli.device.clone(),
        cli.gain_db,
        cli.no_audio,
    );

    let (t60_summary, _, _) =
        rart_spatial::align_band_t60(&loaded_room.bundle, rart_core::Convention::default());
    let hud_state = HudState {
        visible: true,
        show_wireframe: true,
        room_title: format!("{} · {}", loaded_room.pack.name.zh, loaded_room.pack.name.en),
        room_volume_m3: loaded_room.bundle.topology.volume_m3,
        room_triangles: loaded_room.bundle.geometry.num_triangles(),
        t60_summary,
    };
    let player_state = PlayerState::from_pack(loaded_room.pack.clone());

    App::new()
        .insert_resource(ClearColor(Color::srgb(0.05, 0.07, 0.10)))
        .insert_resource(StartupRoom(loaded_room))
        .insert_resource(player_state)
        .insert_non_send(audio_bridge)
        .insert_resource(hud_state)
        .add_plugins(DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "RART AR — 3D Spatial Audio Listening Room".into(),
                resolution: (1280u32, 800u32).into(),
                ..default()
            }),
            ..default()
        }))
        .add_plugins(PhysicsPlugins::default())
        .add_plugins(EguiPlugin::default())
        .add_systems(Startup, setup_scene_system)
        .add_systems(
            Update,
            (
                player_look_system,
                player_move_and_seat_system.after(player_look_system),
                sync_audio_system.after(player_move_and_seat_system),
                draw_gizmos_system.after(player_move_and_seat_system),
            ),
        )
        .add_systems(EguiPrimaryContextPass, hud_ui_system)
        .run();
}

fn setup_scene_system(
    mut commands: Commands,
    room: Res<StartupRoom>,
    player: Res<PlayerState>,
    asset_server: Res<AssetServer>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let loaded = &room.0;
    let (lo, hi) = bundle_bbox_rart(&loaded.bundle);
    let center_bevy = rart_to_bevy_vec3([
        0.5 * (lo[0] + hi[0]),
        0.5 * (lo[1] + hi[1]),
        0.5 * (lo[2] + hi[2]),
    ]);
    let ceiling_y = hi[2] as f32;

    // 1. 若房间包带有 Blender visual.glb，则加载高精 PBR 模型；否则按声学材质程序化构建高辨识度室内建筑网格
    if let Some(glb_path) = &loaded.visual_glb_path {
        let scene_handle: Handle<WorldAsset> =
            asset_server.load(format!("{}#Scene0", glb_path.display()));
        commands.spawn((
            Name::new("RoomVisualGlb"),
            WorldAssetRoot(scene_handle),
            Transform::from_translation(rart_to_bevy_vec3(loaded.pack.visual_to_acoustic_offset_m))
                .with_rotation(Quat::from_rotation_y(
                    loaded.pack.visual_yaw_offset_deg.to_radians() as f32,
                )),
        ));
    } else {
        for part in acoustic_meshes_by_material(&loaded.bundle) {
            let mut mesh = Mesh::new(
                PrimitiveTopology::TriangleList,
                RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
            );
            mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, part.positions);
            mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, part.normals);
            mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, part.uvs);
            mesh.insert_indices(Indices::U32(part.indices));

            let alpha = part.rgba[3];
            let mat = materials.add(StandardMaterial {
                base_color: Color::srgba(part.rgba[0], part.rgba[1], part.rgba[2], alpha),
                perceptual_roughness: part.roughness,
                metallic: 0.04,
                double_sided: true,
                cull_mode: None,
                alpha_mode: if alpha < 0.99 {
                    AlphaMode::Blend
                } else {
                    AlphaMode::Opaque
                },
                ..default()
            });
            commands.spawn((
                Name::new(format!("AcousticMat_{}", part.material_name)),
                Mesh3d(meshes.add(mesh)),
                MeshMaterial3d(mat),
            ));
        }
    }

    // 2. Avian3D 静态三角网格碰撞体（直接复用声学网格防穿墙，同时铺一层兜底隐形地面防止网格开放边掉落）
    let (col_verts, col_indices) = collision_trimesh(&loaded.bundle);
    if !col_indices.is_empty() {
        commands.spawn((
            Name::new("RoomCollider"),
            RigidBody::Static,
            Collider::trimesh(col_verts, col_indices),
            Transform::default(),
        ));
    }
    let floor_y = lo[2] as f32 - 0.15;
    commands.spawn((
        Name::new("SafetyFloor"),
        RigidBody::Static,
        Collider::cuboid(200.0, 0.2, 200.0),
        Transform::from_xyz(center_bevy.x, floor_y, center_bevy.z),
    ));

    // 3. 室内柔和照明（主顶灯 + 舞台/厅内补光 + 环境光）
    commands.insert_resource(GlobalAmbientLight {
        color: Color::srgb(0.86, 0.89, 0.96),
        brightness: 320.0,
        ..default()
    });
    commands.spawn((
        DirectionalLight {
            illuminance: 4200.0,
            shadow_maps_enabled: false,
            color: Color::srgb(1.0, 0.96, 0.90),
            ..default()
        },
        Transform::from_xyz(center_bevy.x + 6.0, ceiling_y + 8.0, center_bevy.z + 4.0)
            .looking_at(center_bevy, Vec3::Y),
    ));
    commands.spawn((
        PointLight {
            intensity: 1_800_000.0,
            range: 45.0,
            color: Color::srgb(1.0, 0.93, 0.82),
            shadow_maps_enabled: false,
            ..default()
        },
        Transform::from_xyz(center_bevy.x, (ceiling_y - 0.8).max(2.4), center_bevy.z),
    ));

    // 4. 声源可视化发光球体与支架
    let src_mesh = meshes.add(Sphere::new(0.24));
    let src_mat = materials.add(StandardMaterial {
        base_color: Color::srgb(0.95, 0.35, 0.25),
        emissive: LinearRgba::rgb(2.2, 0.55, 0.25),
        perceptual_roughness: 0.25,
        ..default()
    });
    for src in &loaded.pack.default_sources {
        let p = rart_to_bevy_vec3(src.pos_rart);
        commands.spawn((
            Name::new(format!("Source_{}", src.id)),
            Mesh3d(src_mesh.clone()),
            MeshMaterial3d(src_mat.clone()),
            Transform::from_translation(p),
        ));
    }

    // 5. 座位标记与玩家胶囊体相机
    spawn_seat_markers(&mut commands, &mut meshes, &mut materials, &loaded.pack);
    spawn_player(&mut commands, &player);
}

fn draw_gizmos_system(
    mut gizmos: Gizmos,
    hud: Res<HudState>,
    player: Res<PlayerState>,
) {
    if !hud.show_wireframe {
        return;
    }
    let eye_bevy = rart_to_bevy_vec3(player.eye_pos_rart);
    for src in &player.pack.default_sources {
        let p = rart_to_bevy_vec3(src.pos_rart);
        gizmos.line(
            eye_bevy - Vec3::Y * 0.25,
            p,
            Color::srgba(0.98, 0.65, 0.25, 0.45),
        );
    }
    for (idx, seat) in player.pack.seats.iter().enumerate() {
        let p = rart_to_bevy_vec3(seat.pos_rart) + Vec3::Y * 0.06;
        let col = if player.seated_idx == Some(idx) {
            Color::srgb(0.29, 0.87, 0.50)
        } else if player.nearest_seat.map(|(i, _)| i) == Some(idx) {
            Color::srgb(0.98, 0.75, 0.14)
        } else {
            Color::srgb(0.13, 0.83, 0.93)
        };
        gizmos.circle(
            Isometry3d::new(p, Quat::from_rotation_x(std::f32::consts::FRAC_PI_2)),
            0.42,
            col,
        );
    }
}
