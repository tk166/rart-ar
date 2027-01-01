//! `rart-ar` — 基于 Bevy 0.20 + Avian3D + `rart-spatial` 的跨平台 3D 空间音频漫游与 AR 客户端。

mod audio;
mod constraints;
mod coords;
mod editor;
mod lighting;
mod materials;
mod player;
mod project;
mod rigs;
mod room_pack;
mod speakers;
mod stereo;
mod ui;

use std::path::PathBuf;

use avian3d::prelude::*;
use bevy::asset::RenderAssetUsages;
use bevy::camera::CameraOutputMode;
use bevy::mesh::{Indices, PrimitiveTopology};
use bevy::prelude::*;
use bevy::render::render_resource::BlendState;
use bevy_egui::{EguiGlobalSettings, EguiPlugin, EguiPrimaryContextPass, PrimaryEguiContext};

use crate::audio::{sync_audio_system, AudioBridge, StartupTrackerSpec};
use crate::constraints::GameLayer;
use crate::coords::rart_to_bevy_vec3;
use crate::editor::{
    assembly_gizmo_ui_system, assembly_picking_system, draw_assembly_gizmos_system,
    AssemblyEditorState,
};
use crate::lighting::{spawn_room_lighting, sync_quality_lights_system};
use crate::materials::{spawn_wall_signage_murals, ProceduralMaterialLibrary};
use crate::player::{
    player_look_system, player_move_and_seat_system, spawn_player, spawn_seat_markers, PlayerState,
};
use crate::project::RartProject;
use crate::room_pack::{
    acoustic_meshes_by_material, bundle_bbox_rart, collision_trimesh, LoadedRoom,
};
use crate::speakers::{sync_speaker_props_system, SpeakerLayoutMode, SpeakerPropsSyncState};
use crate::stereo::{
    sync_stereo_and_quality_system, QualityPreset, StereoConfig, StereoMode,
};
use crate::ui::{hud_ui_system, HudState, UiLang};

struct CliArgs {
    project: Option<PathBuf>,
    room: Option<PathBuf>,
    bundle: Option<PathBuf>,
    scene: Option<PathBuf>,
    hrtf: Option<PathBuf>,
    audio: Option<PathBuf>,
    speaker: Option<PathBuf>,
    device: Option<String>,
    live_input: Option<String>,
    tracker: Option<StartupTrackerSpec>,
    layout: Option<SpeakerLayoutMode>,
    gain_db: f32,
    no_audio: bool,
    stereo_mode: StereoMode,
    fullscreen: bool,
    monitor: Option<usize>,
    ipd_mm: f32,
    focus_dist_m: f32,
    quality: QualityPreset,
}

impl Default for CliArgs {
    fn default() -> Self {
        Self {
            project: None,
            room: None,
            bundle: None,
            scene: None,
            hrtf: None,
            audio: None,
            speaker: None,
            device: None,
            live_input: None,
            tracker: None,
            layout: None,
            gain_db: -1.0,
            no_audio: false,
            stereo_mode: StereoMode::Mono,
            fullscreen: false,
            monitor: None,
            ipd_mm: 63.0,
            focus_dist_m: 3.5,
            quality: QualityPreset::Balanced,
        }
    }
}

fn parse_tracker_spec(raw: &str) -> Result<StartupTrackerSpec, String> {
    let trimmed = raw.trim();
    if let Some((kind, param)) = trimmed.split_once(':') {
        match kind.to_ascii_lowercase().as_str() {
            "rp2040" => {
                let port = param.trim();
                Ok(StartupTrackerSpec::Rp2040 {
                    port: if port.is_empty() {
                        "auto".into()
                    } else {
                        port.to_string()
                    },
                })
            }
            "opentrack" => {
                let addr = param.trim();
                Ok(StartupTrackerSpec::OpenTrack {
                    bind_addr: if addr.is_empty() {
                        "127.0.0.1:4242".into()
                    } else {
                        addr.to_string()
                    },
                })
            }
            "jsonl" => Ok(StartupTrackerSpec::Jsonl),
            _ => Err(format!(
                "无效 --tracker: {raw}（可选 rp2040[:PORT] | opentrack[:ADDR] | jsonl）"
            )),
        }
    } else {
        match trimmed.to_ascii_lowercase().as_str() {
            "rp2040" => Ok(StartupTrackerSpec::Rp2040 {
                port: "auto".into(),
            }),
            "opentrack" => Ok(StartupTrackerSpec::OpenTrack {
                bind_addr: "127.0.0.1:4242".into(),
            }),
            "jsonl" => Ok(StartupTrackerSpec::Jsonl),
            _ => Err(format!(
                "无效 --tracker: {raw}（可选 rp2040[:PORT] | opentrack[:ADDR] | jsonl）"
            )),
        }
    }
}

fn parse_layout_mode(raw: &str) -> Result<SpeakerLayoutMode, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "stereo" | "2.0" => Ok(SpeakerLayoutMode::StereoPair),
        "mono" | "1.0" => Ok(SpeakerLayoutMode::MonoCenter),
        "5.1" | "surround51" => Ok(SpeakerLayoutMode::Surround51),
        "7.1.4" | "atmos714" | "atmos" => Ok(SpeakerLayoutMode::Atmos714),
        "9.1.6" | "atmos916" => Ok(SpeakerLayoutMode::Atmos916),
        _ => Err(format!(
            "无效 --layout: {raw}（可选 stereo|mono|5.1|7.1.4|9.1.6）"
        )),
    }
}

/// 跨平台规范化 Bevy `AssetServer` 资产路径（修复 Windows 反斜杠 `\` 导致 `AssetPath` 拒绝加载的问题）。
pub fn normalize_bevy_asset_path(path: &std::path::Path) -> String {
    let raw = path.to_string_lossy().replace('\\', "/");
    if let Some(pos) = raw.find("/assets/") {
        raw[pos + "/assets/".len()..].to_string()
    } else if let Some(stripped) = raw.strip_prefix("assets/") {
        stripped.to_string()
    } else {
        raw
    }
}

fn parse_cli_args() -> Result<CliArgs, String> {
    parse_cli_args_from(std::env::args().skip(1))
}

fn parse_cli_args_from<I, S>(iter: I) -> Result<CliArgs, String>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    let mut args = CliArgs::default();
    let mut it = iter.into_iter().map(Into::into);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                println!(
                    "rart-ar —— RART 3D Spatial Audio & AR SBS Listening Room (Bevy 0.20)\n\n\
                     Usage:\n\
                       rart-ar [--project <rart_project.json>]\n\
                               [--room <room_pack.json> | --bundle <x.sabundle> [--scene <scene.json>]]\n\
                               [--hrtf <x.sahrf>] [--audio <dry.flac|wav>] [--speaker <dir|csv|omni>]\n\
                               [--layout <stereo|mono|5.1|7.1.4|9.1.6>]\n\
                               [--device <name>] [--live-input <device_substr>]\n\
                               [--tracker <rp2040[:PORT]|opentrack[:ADDR]|jsonl>]\n\
                               [--gain-db -1.0] [--no-audio]\n\
                               [--sbs | --sbs-half] [--fullscreen] [--monitor <idx>] [--ipd 63.0] [--focus 3.5]\n\
                               [--quality low|balanced|high]\n"
                );
                std::process::exit(0);
            }
            "--project" => {
                args.project = Some(PathBuf::from(it.next().ok_or("--project 缺少路径参数")?))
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
            "--speaker" => {
                args.speaker = Some(PathBuf::from(it.next().ok_or("--speaker 缺少路径或 omni")?))
            }
            "--device" => args.device = Some(it.next().ok_or("--device 缺少设备名称")?),
            "--live-input" => {
                args.live_input = Some(it.next().ok_or("--live-input 缺少输入设备名称/子串")?)
            }
            "--tracker" => {
                let v = it.next().ok_or("--tracker 缺少头追规格参数")?;
                args.tracker = Some(parse_tracker_spec(&v)?);
            }
            "--layout" => {
                let v = it.next().ok_or("--layout 缺少布局参数")?;
                args.layout = Some(parse_layout_mode(&v)?);
            }
            "--gain-db" => {
                let v = it.next().ok_or("--gain-db 缺少数值")?;
                let parsed: f32 = v.parse().map_err(|_| format!("无效 --gain-db: {v}"))?;
                if !parsed.is_finite() {
                    return Err(format!("无效 --gain-db（必须为有限数值）: {v}"));
                }
                args.gain_db = parsed.clamp(
                    crate::audio::MASTER_GAIN_MIN_DB,
                    crate::audio::MASTER_GAIN_MAX_DB,
                );
            }
            "--no-audio" => args.no_audio = true,
            "--sbs" => args.stereo_mode = StereoMode::SbsFull,
            "--sbs-half" => args.stereo_mode = StereoMode::SbsHalf,
            "--fullscreen" => args.fullscreen = true,
            "--monitor" => {
                let v = it.next().ok_or("--monitor 缺少显示器编号")?;
                args.monitor = Some(v.parse::<usize>().map_err(|_| format!("无效 --monitor: {v}"))?);
            }
            "--ipd" => {
                let v = it.next().ok_or("--ipd 缺少数值")?;
                args.ipd_mm = v.parse::<f32>().map_err(|_| format!("无效 --ipd: {v}"))?.clamp(50.0, 78.0);
            }
            "--focus" => {
                let v = it.next().ok_or("--focus 缺少数值")?;
                args.focus_dist_m = v.parse::<f32>().map_err(|_| format!("无效 --focus: {v}"))?.clamp(0.8, 20.0);
            }
            "--quality" => {
                let v = it.next().ok_or("--quality 缺少参数")?;
                args.quality = match v.to_ascii_lowercase().as_str() {
                    "low" => QualityPreset::Low,
                    "balanced" | "med" | "medium" => QualityPreset::Balanced,
                    "high" => QualityPreset::High,
                    _ => return Err(format!("无效 --quality: {v}（可选 low|balanced|high）")),
                };
            }
            other => return Err(format!("未知参数: {other}（使用 --help 查看用法）")),
        }
    }
    Ok(args)
}

#[derive(Resource)]
pub(crate) struct StartupRoom(pub LoadedRoom);

fn main() {
    let cli = match parse_cli_args() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("参数错误: {e}");
            std::process::exit(2);
        }
    };

    let startup_project = match &cli.project {
        Some(p) => match RartProject::load_from_file(p) {
            Ok(proj) => Some((p.clone(), proj)),
            Err(e) => {
                eprintln!("加载工程文件失败: {e}");
                std::process::exit(1);
            }
        },
        None => None,
    };

    let loaded_room = if let Some(bp) = &cli.bundle {
        LoadedRoom::from_standalone_bundle(bp, cli.scene.as_deref())
    } else if let Some(rp) = &cli.room {
        LoadedRoom::load_pack(rp)
    } else if let Some((_, ref proj)) = startup_project {
        if let Some(ref pack_p) = proj.room.room_pack_path {
            let p = PathBuf::from(pack_p);
            if p.exists() {
                LoadedRoom::load_pack(&p)
            } else {
                LoadedRoom::from_standalone_bundle(&proj.room.bundle_path, cli.scene.as_deref())
            }
        } else {
            LoadedRoom::from_standalone_bundle(&proj.room.bundle_path, cli.scene.as_deref())
        }
    } else {
        let pack_path =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("rooms/cr4_auditorium/room_pack.json");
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

    let mut audio_bridge = AudioBridge::start(
        &loaded_room,
        cli.hrtf.as_deref(),
        cli.audio.as_deref(),
        cli.speaker.as_deref(),
        cli.device.clone(),
        cli.gain_db,
        cli.no_audio,
    );

    let (t60_summary, _, _) =
        rart_spatial::align_band_t60(&loaded_room.bundle, rart_core::Convention::default());
    let hud_state = HudState {
        visible: true,
        show_wireframe: true,
        lang: UiLang::En,
        room_title_en: loaded_room.pack.name.en.clone(),
        room_title_zh: loaded_room.pack.name.zh.clone(),
        room_volume_m3: loaded_room.bundle.topology.volume_m3,
        room_triangles: loaded_room.bundle.geometry.num_triangles(),
        t60_summary,
        clipped_baseline: 0,
    };
    let mut player_state =
        PlayerState::from_pack(loaded_room.pack.clone()).with_bundle(loaded_room.bundle.clone());
    let mut editor_state = AssemblyEditorState::default();
    if let Some((proj_path, proj)) = startup_project {
        audio_bridge.apply_project(&proj, &mut player_state.pack.seats);
        editor_state.project_path = proj_path.to_string_lossy().into_owned();
        editor_state.project_status = Some(format!("Loaded {}", proj_path.display()));
    }
    if let Some(layout) = cli.layout {
        audio_bridge.set_layout_mode(layout);
    }
    if let Some(ref live_dev) = cli.live_input {
        audio_bridge.apply_startup_live_input(live_dev);
    }
    if let Some(ref tracker_spec) = cli.tracker {
        audio_bridge.apply_startup_tracker(tracker_spec, player_state.yaw_rad.to_degrees() as f64);
    }
    let mut stereo_cfg = StereoConfig::default();
    stereo_cfg.mode = cli.stereo_mode;
    stereo_cfg.ipd_mm = cli.ipd_mm;
    stereo_cfg.focus_dist_m = cli.focus_dist_m;
    stereo_cfg.quality = cli.quality;
    stereo_cfg.fullscreen = cli.fullscreen;
    stereo_cfg.monitor_index = cli.monitor;

    App::new()
        .insert_resource(ClearColor(Color::srgb(0.04, 0.04, 0.05)))
        .insert_resource(StartupRoom(loaded_room))
        .insert_resource(player_state)
        .insert_resource(stereo_cfg)
        .insert_non_send(audio_bridge)
        .insert_resource(hud_state)
        .insert_resource(editor_state)
        .insert_resource(SpeakerPropsSyncState::default())
        .add_plugins(DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "RART AR — 3D Spatial Audio & SBS Stereo Listening Room".into(),
                resolution: (1440u32, 840u32).into(),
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
                assembly_picking_system,
                player_look_system.after(assembly_picking_system),
                player_move_and_seat_system.after(player_look_system),
                sync_audio_system.after(player_move_and_seat_system),
                sync_speaker_props_system.after(sync_audio_system),
                sync_stereo_and_quality_system,
                sync_quality_lights_system.after(sync_stereo_and_quality_system),
                draw_gizmos_system.after(sync_speaker_props_system),
                draw_assembly_gizmos_system.after(draw_gizmos_system),
            ),
        )
        .add_systems(
            EguiPrimaryContextPass,
            (
                assembly_gizmo_ui_system,
                hud_ui_system.after(assembly_gizmo_ui_system),
            ),
        )
        .run();
}

#[allow(clippy::too_many_arguments)]
fn setup_scene_system(
    mut commands: Commands,
    mut egui_settings: ResMut<EguiGlobalSettings>,
    room: Res<StartupRoom>,
    player: Res<PlayerState>,
    stereo: Res<StereoConfig>,
    asset_server: Res<AssetServer>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut images: ResMut<Assets<Image>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    // 禁用自动绑定到首个 3D 相机，改由独立顶层 2D Overlay 相机统一承接 HUD（确保 Mono 与 SBS 双视口无缝叠加）。
    // 关键：自身离屏缓冲清为透明 Color::NONE，向交换链输出时用 ALPHA_BLENDING 且不清屏（见 bevy_egui split_screen 示例），
    // 避免 macOS Metal 离屏纹理未初始化导致整屏洋红覆盖 3D 画面。
    egui_settings.auto_create_primary_context = false;
    commands.spawn((
        Name::new("EguiOverlayCamera"),
        Camera2d,
        Camera {
            order: 10,
            output_mode: CameraOutputMode::Write {
                blend_state: Some(BlendState::ALPHA_BLENDING),
                clear_color: ClearColorConfig::None,
            },
            clear_color: ClearColorConfig::Custom(Color::NONE),
            ..default()
        },
        Msaa::Off,
        PrimaryEguiContext,
    ));

    let loaded = &room.0;
    let (lo, hi) = bundle_bbox_rart(&loaded.bundle);
    let center_bevy = rart_to_bevy_vec3([
        0.5 * (lo[0] + hi[0]),
        0.5 * (lo[1] + hi[1]),
        0.5 * (lo[2] + hi[2]),
    ]);

    // 1. 若房间包带有 Blender visual.glb，则加载高精 PBR 模型；否则使用程序化建筑 PBR 材质三件套渲染
    if let Some(glb_path) = &loaded.visual_glb_path {
        let scene_handle: Handle<WorldAsset> =
            asset_server.load(format!("{}#Scene0", normalize_bevy_asset_path(glb_path)));
        commands.spawn((
            Name::new("RoomVisualGlb"),
            WorldAssetRoot(scene_handle),
            Transform::from_translation(rart_to_bevy_vec3(loaded.pack.visual_to_acoustic_offset_m))
                .with_rotation(Quat::from_rotation_y(
                    loaded.pack.visual_yaw_offset_deg.to_radians() as f32,
                )),
        ));
    } else {
        let mut mat_lib = ProceduralMaterialLibrary::new();
        for part in acoustic_meshes_by_material(&loaded.bundle) {
            let mut mesh = Mesh::new(
                PrimitiveTopology::TriangleList,
                RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
            );
            mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, part.positions);
            mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, part.normals);
            mesh.insert_attribute(Mesh::ATTRIBUTE_TANGENT, part.tangents);
            mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, part.uvs);
            mesh.insert_indices(Indices::U32(part.indices));

            let mat = mat_lib.get_or_build(&part.material_name, &mut images, &mut materials);
            commands.spawn((
                Name::new(format!("AcousticMat_{}", part.material_name)),
                Mesh3d(meshes.add(mesh)),
                MeshMaterial3d(mat),
            ));
        }
        // 在左右主侧墙与舞台中央后墙叠加建筑标识超图形（仅针对匹配的 CR4 房间）
        spawn_wall_signage_murals(
            &mut commands,
            &loaded.pack,
            &loaded.bundle,
            &mut meshes,
            &mut images,
            &mut materials,
        );
    }

    // 2. Avian3D 静态三角网格碰撞体（直接复用声学网格防穿墙，同时铺一层兜底隐形地面防止网格开放边掉落）
    let (col_verts, col_indices) = collision_trimesh(&loaded.bundle);
    if !col_indices.is_empty() {
        commands.spawn((
            Name::new("RoomCollider"),
            RigidBody::Static,
            Collider::trimesh(col_verts, col_indices),
            CollisionLayers::new(GameLayer::RoomShell, LayerMask::ALL),
            Transform::default(),
        ));
    }
    let floor_y = lo[2] as f32 - 0.15;
    commands.spawn((
        Name::new("SafetyFloor"),
        RigidBody::Static,
        Collider::cuboid(200.0, 0.2, 200.0),
        CollisionLayers::new(GameLayer::RoomShell, LayerMask::ALL),
        Transform::from_xyz(center_bevy.x, floor_y, center_bevy.z),
    ));

    // 3. 分层音乐厅/建筑照明样板（舞台聚光灯 + 吊顶灯阵 + 侧墙洗墙灯 + 天窗方向光）
    spawn_room_lighting(&mut commands, &loaded.pack, lo, hi, &stereo);

    // 4. 座位地标与 Mono / SBS 3D 玩家胶囊体双目相机树（舞台音箱 3D 建模由 sync_speaker_props_system 动态同步）
    spawn_seat_markers(&mut commands, &mut meshes, &mut materials, &loaded.pack);
    spawn_player(&mut commands, &player, &stereo);
}

fn draw_gizmos_system(
    mut gizmos: Gizmos,
    hud: Res<HudState>,
    player: Res<PlayerState>,
    audio: NonSend<AudioBridge>,
) {
    if !hud.show_wireframe {
        return;
    }
    let eye_bevy = rart_to_bevy_vec3(player.eye_pos_rart);
    for pl in &audio.placements {
        let p = rart_to_bevy_vec3(pl.acoustic_pos_rart);
        // 听者到每只音箱声学轴心的直达视线
        gizmos.line(
            eye_bevy - Vec3::Y * 0.25,
            p,
            Color::srgba(0.98, 0.65, 0.25, 0.40),
        );
        // 音箱实测发射主轴（清晰指示 Toe-in 内拗汇聚方向）
        let aim_bevy = rart_to_bevy_vec3(pl.aim_rart).normalize_or(Vec3::NEG_Z);
        gizmos.arrow(
            p,
            p + aim_bevy * 2.2,
            Color::srgba(0.28, 0.88, 1.0, 0.80),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_gain_is_minus_one_db_and_asset_paths_normalize_cross_platform() {
        let args = CliArgs::default();
        assert!((args.gain_db - (-1.0)).abs() < 1e-6, "默认 Gain 应为 -1.0 dB");
        assert_eq!(
            normalize_bevy_asset_path(std::path::Path::new(r"C:\prj\rart-ar\assets\speakers\l100\model.glb")),
            "speakers/l100/model.glb"
        );
        assert_eq!(
            normalize_bevy_asset_path(std::path::Path::new("assets/speakers/l100/model.glb")),
            "speakers/l100/model.glb"
        );
    }

    #[test]
    fn cli_parses_live_input_tracker_and_layout_flags() {
        let parsed = parse_cli_args_from([
            "--live-input",
            "CABLE Output",
            "--tracker",
            "rp2040:COM4",
            "--layout",
            "7.1.4",
        ])
        .expect("应成功解析 --live-input / --tracker / --layout");
        assert_eq!(parsed.live_input.as_deref(), Some("CABLE Output"));
        assert_eq!(
            parsed.tracker,
            Some(StartupTrackerSpec::Rp2040 {
                port: "COM4".into()
            })
        );
        assert_eq!(parsed.layout, Some(SpeakerLayoutMode::Atmos714));

        // 缺省端口 / 地址以及 5.1 / stereo / mono / opentrack
        let p2 = parse_cli_args_from(["--tracker", "rp2040", "--layout", "5.1"])
            .expect("解析 rp2040 默认端口与 5.1 布局");
        assert_eq!(
            p2.tracker,
            Some(StartupTrackerSpec::Rp2040 {
                port: "auto".into()
            })
        );
        assert_eq!(p2.layout, Some(SpeakerLayoutMode::Surround51));

        let p3 = parse_cli_args_from([
            "--tracker",
            "opentrack:127.0.0.1:4242",
            "--layout",
            "stereo",
        ])
        .expect("解析 opentrack 与 stereo");
        assert_eq!(
            p3.tracker,
            Some(StartupTrackerSpec::OpenTrack {
                bind_addr: "127.0.0.1:4242".into()
            })
        );
        assert_eq!(p3.layout, Some(SpeakerLayoutMode::StereoPair));

        let p4 = parse_cli_args_from(["--tracker", "opentrack", "--layout", "mono"])
            .expect("解析默认 opentrack 与 mono");
        assert_eq!(
            p4.tracker,
            Some(StartupTrackerSpec::OpenTrack {
                bind_addr: "127.0.0.1:4242".into()
            })
        );
        assert_eq!(p4.layout, Some(SpeakerLayoutMode::MonoCenter));

        let p5 = parse_cli_args_from(["--layout", "9.1.6", "--project", "demo/rart_project.json"])
            .expect("解析 9.1.6 与 --project");
        assert_eq!(p5.layout, Some(SpeakerLayoutMode::Atmos916));
        assert_eq!(
            p5.project.as_deref(),
            Some(std::path::Path::new("demo/rart_project.json"))
        );

        assert!(parse_cli_args_from(["--tracker", "unknown_driver"]).is_err());
        assert!(parse_cli_args_from(["--layout", "9.9.9"]).is_err());
    }
}
