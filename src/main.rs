//! `rart-ar` — 基于 Bevy 0.20 + Avian3D + `rart-spatial` 的跨平台 3D 空间音频漫游与 AR 客户端。

mod acoustic_elements;
mod audio;
mod baker_sidecar;
mod closed_loop;
mod constraints;
mod coords;
mod editor;
mod face_select;
mod import;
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
use bevy::ecs::system::SystemParam;
use bevy::mesh::{Indices, PrimitiveTopology};
use bevy::prelude::*;
use bevy::render::render_resource::BlendState;
use bevy::transform::TransformSystems;
use bevy_egui::{
    EguiGlobalSettings, EguiPlugin, EguiPostUpdateSet, EguiPrimaryContextPass, PrimaryEguiContext,
};

use crate::audio::{
    poll_audio_background_system, sync_audio_system, AudioBridge, StartupTrackerSpec,
};
use crate::acoustic_elements::{
    acoustic_element_placement_system, sync_acoustic_elements_system, AcousticElementState,
    AcousticElementVisual,
};
use crate::baker_sidecar::{
    baker_sidecar_system, BakePreset, BakerSidecar, RendererBundleSwitch,
};
use crate::constraints::GameLayer;
use crate::coords::rart_to_bevy_vec3;
use crate::editor::{
    assembly_gizmo_ui_system, assembly_picking_system, draw_assembly_gizmos_system,
    AssemblyEditorState,
};
use crate::face_select::{
    face_select_input_system, face_selection_overlay_system, sync_face_qc_view_system,
    sync_face_selection_mesh_system, FacePainterState, FaceQcOverlay, FaceSelectionSurfaceOverlay,
};
use crate::import::{
    draw_preflight_overlay_system, init_preflight_from_room, poll_room_import_system,
    rebuild_imported_room_scene, safe_player_placement, spawn_imported_room_shell_and_grid,
    sync_imported_room_scene_system, PreflightOverlay, RoomImportState, RoomShellPhysics,
    RoomShellVisual, SourceUpAxis, UnitScale,
};
use crate::lighting::{
    interior_fog, spawn_interior_lighting_for_bbox, spawn_room_lighting,
    sync_quality_lights_system, RoomShellLight,
};
use crate::materials::{spawn_wall_signage_murals, ProceduralMaterialLibrary};
use crate::player::{
    baker_free_fly_system, player_look_system, player_move_and_seat_system, spawn_player,
    spawn_player_with_placement, spawn_seat_markers_with_visibility, PlayerBody, PlayerCamera,
    PlayerState, SavedPlayerPose, SeatMarker,
};
use crate::project::RartProject;
use crate::room_pack::{
    acoustic_meshes_by_material, bundle_bbox_rart, collision_trimesh, LoadedRoom,
};
use crate::speakers::{
    sync_speaker_props_system, SpeakerLayoutMode, SpeakerPropRoot, SpeakerPropsSyncState,
};
use crate::stereo::{
    sync_stereo_and_quality_system, LeftEyeCamera, MonoCamera, QualityPreset, RightEyeCamera,
    Scene3dCamera, StereoConfig, StereoMode,
};
use crate::ui::{
    hud_ui_system, sync_workspace_mode_and_tool, AppMode, BakerTab, BakerTool, HudState, UiLang,
};

struct CliArgs {
    project: Option<PathBuf>,
    room: Option<PathBuf>,
    bundle: Option<PathBuf>,
    scene: Option<PathBuf>,
    hrtf: Option<PathBuf>,
    media_dir: Option<PathBuf>,
    audio: Option<PathBuf>,
    bakes_dir: Option<PathBuf>,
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
    /// Phase 3C：启动时导入的外部房间模型（OBJ/glTF/GLB）。
    import: Option<PathBuf>,
    units: Option<UnitScale>,
    up_axis: Option<SourceUpAxis>,
    /// Phase 3 无头闭环：导入 → 画师 → 导出 → 烘焙 → 热重载预处理 → 写报告后退出（不创建窗口）。
    closed_loop: Option<PathBuf>,
    /// 仅导出与写报告，不烘焙（需配合 `--closed-loop`）。
    export_only: bool,
    /// L1 分组名 → 声学预设 id 的 JSON（内联对象或 JSON 文件路径；`"*"` = 默认预设）。
    paint_map: Option<String>,
    /// 闭环烘焙预设（`fast` | `full`，默认 `fast`）。
    bake_preset: BakePreset,
}

impl Default for CliArgs {
    fn default() -> Self {
        Self {
            project: None,
            room: None,
            bundle: None,
            scene: None,
            hrtf: None,
            media_dir: None,
            audio: None,
            bakes_dir: None,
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
            import: None,
            units: None,
            up_axis: None,
            closed_loop: None,
            export_only: false,
            paint_map: None,
            bake_preset: BakePreset::Fast,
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

/// `--help` 文本（独立函数便于单测检查新旗标已列入帮助）。
fn cli_help_text() -> &'static str {
    "rart-ar —— RART 3D Spatial Audio & AR SBS Listening Room (Bevy 0.20)\n\n\
     Usage:\n\
       rart-ar [--project <rart_project.json>]\n\
               [--room <room_pack.json> | --bundle <x.sabundle> [--scene <scene.json>]]\n\
               [--hrtf <x.sahrf>] [--media-dir <DIR>] [--audio <dry.flac|wav>] [--bakes-dir <DIR>]\n\
               [--speaker <dir|csv|omni>]\n\
               [--layout <stereo|mono|5.1|7.1.4|9.1.6>]\n\
               [--device <name>] [--live-input <device_substr>]\n\
               [--tracker <rp2040[:PORT]|opentrack[:ADDR]|jsonl>]\n\
               [--gain-db -1.0] [--no-audio]\n\
               [--sbs | --sbs-half] [--fullscreen] [--monitor <idx>] [--ipd 63.0] [--focus 3.5]\n\
               [--quality low|balanced|high]\n\
               [--import <model.obj|glb|gltf>] [--units mm|cm|m] [--up y-up|z-up]\n\
               [--closed-loop <DIR> [--export-only] [--paint-map <JSON|file>] [--bake-preset fast|full]]\n\n\
     Headless closed loop (no window, no GUI/CUA; requires --import):\n\
       --closed-loop <DIR>   import -> L1 paint -> export room.obj + face_materials.json\n\
                             (+ acoustic_elements.json when elements exist) -> rart-baker\n\
                             sidecar bake -> prepare hot reload -> write <DIR>/closed_loop_report.json,\n\
                             print a human summary, then exit (0 ok, 1 bake/export error, 2 precondition).\n\
       --export-only         with --closed-loop: only export files + report, exit 0 (no bake).\n\
       --paint-map <JSON>    inline JSON object or JSON file: exact L1 group name -> AcousticPreset id\n\
                             (\"Drywall\", \"Glass\", \"Wood Slats\", \"Concrete\", \"Carpet\", \"Velvet Seats\",\n\
                             \"Mineral Wool Absorber\", \"Broadband Bass Trap\", \"Diffuser\"); optional \"*\"\n\
                             = default preset for unmapped groups. Applied after --project overrides.\n\
       --bake-preset <fast|full>  sidecar bake preset (default fast).\n"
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
                println!("{}", cli_help_text());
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
            "--media-dir" => {
                args.media_dir = Some(PathBuf::from(it.next().ok_or("--media-dir 缺少目录参数")?))
            }
            "--audio" => {
                args.audio = Some(PathBuf::from(it.next().ok_or("--audio 缺少路径参数")?))
            }
            "--bakes-dir" => {
                args.bakes_dir = Some(PathBuf::from(it.next().ok_or("--bakes-dir 缺少目录参数")?))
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
            "--import" => {
                args.import = Some(PathBuf::from(it.next().ok_or("--import 缺少模型路径")?))
            }
            "--units" => {
                let v = it.next().ok_or("--units 缺少单位参数")?;
                let tokens: Vec<&str> = UnitScale::ALL.iter().map(|u| u.token()).collect();
                args.units = Some(UnitScale::from_token(&v).ok_or_else(|| {
                    format!("无效 --units: {v}（可选 {}）", tokens.join("|"))
                })?);
            }
            "--up" => {
                let v = it.next().ok_or("--up 缺少轴向参数")?;
                let tokens: Vec<&str> = SourceUpAxis::ALL.iter().map(|a| a.token()).collect();
                args.up_axis = Some(SourceUpAxis::from_token(&v).ok_or_else(|| {
                    format!("无效 --up: {v}（可选 {}）", tokens.join("|"))
                })?);
            }
            "--closed-loop" => {
                args.closed_loop =
                    Some(PathBuf::from(it.next().ok_or("--closed-loop 缺少目录参数")?));
            }
            "--export-only" => args.export_only = true,
            "--paint-map" => {
                args.paint_map =
                    Some(it.next().ok_or("--paint-map 缺少 JSON 对象或 JSON 文件路径")?);
            }
            "--bake-preset" => {
                let v = it.next().ok_or("--bake-preset 缺少预设参数")?;
                args.bake_preset = match v.trim().to_ascii_lowercase().as_str() {
                    "fast" => BakePreset::Fast,
                    "full" => BakePreset::Full,
                    _ => return Err(format!("无效 --bake-preset: {v}（可选 fast|full）")),
                };
            }
            other => return Err(format!("未知参数: {other}（使用 --help 查看用法）")),
        }
    }
    if args.export_only && args.closed_loop.is_none() {
        return Err("--export-only 必须与 --closed-loop <DIR> 一起使用".into());
    }
    Ok(args)
}

#[derive(Resource)]
pub(crate) struct StartupRoom(pub LoadedRoom);

/// 标记 `setup_scene_system` 是否已执行完毕。
///
/// Bevy 0.20 在首帧会先跑 `StateTransition`（`OnEnter(initial_mode)`）再跑 `Startup`
/// （`setup_scene_system`）；本守卫防止 `OnEnter` 在 `setup_scene_system` 之前提前生成
/// 房间壳体，从而彻底消除 `--import` 启动时导入房与 CR4 重叠的 Blocker。
#[derive(Resource, Default)]
pub(crate) struct SceneInitialized(pub bool);

/// Renderer 听音室默认深色背景。
pub const RENDERER_CLEAR_COLOR: Color = Color::srgb(0.04, 0.04, 0.05);
/// Baker 离线建模工作区默认中性棚拍灰背景。
pub const BAKER_EMPTY_CLEAR_COLOR: Color = Color::srgb(0.74, 0.76, 0.79);

/// 标识当前 3D 场景中的房间壳体/物理/灯光来源于已确认的 Renderer `.sabundle`、
/// Baker 空白画布（尚未导入模型），还是 Baker 导入网格。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveSceneSource {
    RendererBundle(u64),
    BakerEmpty,
    BakerImported(u64),
}

/// 严格追踪 Baker 3D 世界 vs Renderer 3D 世界的真源状态，彻底杜绝未烘焙模型与音频错配的幽灵场景。
#[derive(Resource, Debug, Clone)]
pub struct ActiveWorldKind {
    pub source: ActiveSceneSource,
    /// 进入 Baker 前保存的立体显示模式（Baker 期间临时强制全窗 Mono，返回 Renderer 时还原）。
    pub saved_stereo_mode: Option<StereoMode>,
    /// 从 Baker 带未烘焙修改返回 Renderer 时展示的简洁提示条 `(en, zh)`。
    pub renderer_notice: Option<(String, String)>,
    /// 当前确认用于 Renderer 的 `.sabundle` 是否为原始启动 `RoomPack`（控制 CR4 座位显隐与落座）。
    pub is_startup_room_pack: bool,
}

impl Default for ActiveWorldKind {
    fn default() -> Self {
        Self {
            source: ActiveSceneSource::RendererBundle(1),
            saved_stereo_mode: None,
            renderer_notice: None,
            is_startup_room_pack: true,
        }
    }
}

/// 工程装载的**先校验、后应用**序列（面材质覆写 + 声学构件）。
///
/// 先在当前编辑网格上做整体校验（[`RartProject::preflight_against_room`]），
/// 全部通过后才写画师与构件状态；任何一步失败都不改动这两处，返回错误由调用方决定
/// 是否继续启动（无头闭环必须据此中止）。
///
/// 启动/无头顺序：房间 bundle → `--import` 模型（成功则画师网格换成导入模型）
/// → 本序列（工程覆写与构件）→ 音频 / 闭环。因此覆写里的三角形索引指向
/// **导入模型**（有 `--import` 且成功）或房间 bundle（否则），与保存工程时的网格一致。
fn apply_project_materials_and_elements(
    proj: &RartProject,
    face_painter: &mut FacePainterState,
    element_state: &mut AcousticElementState,
) -> Result<crate::project::ProjectPreflightSummary, String> {
    let summary = proj.preflight_against_room(face_painter.tri_count())?;
    // 预检已保证不会失败；仍按 Result 处理：`apply_overrides` 本身也是「先校验后写入」。
    face_painter
        .apply_overrides(&proj.face_material_overrides)
        .map_err(|e| format!("面材质覆写应用失败（未改动任何数据）: {e}"))?;
    // 预检已拒绝所有会被 `clamp_params` 改写的构件，这里写入的就是工程里的原值。
    crate::acoustic_elements::apply_elements(element_state, &proj.acoustic_elements);
    Ok(summary)
}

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
            Ok(proj) => {
                // M2-project：容错加载跳过的畸形条目必须显式告警，不得静默丢弃
                for w in &proj.load_warnings {
                    eprintln!("[rart-ar project] ⚠ {w}");
                }
                Some((p.clone(), proj))
            }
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

    let initial_mode = if cli.import.is_some() {
        AppMode::Baker
    } else {
        AppMode::Renderer
    };
    let start_in_baker = initial_mode == AppMode::Baker;

    let mut audio_bridge = AudioBridge::start_for_mode_with_media(
        &loaded_room,
        cli.hrtf.as_deref(),
        cli.media_dir.as_deref(),
        cli.audio.as_deref(),
        cli.speaker.as_deref(),
        cli.device.clone(),
        cli.gain_db,
        cli.no_audio,
        start_in_baker,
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
        // 与 Bevy `State<AppMode>` 严格锁步：带 `--import` 启动直接进 Baker，否则默认 Renderer。
        workspace_mode: initial_mode,
        baker_tool: BakerTool::Navigate,
        baker_tab: BakerTab::Import,
    };
    let mut player_state =
        PlayerState::from_pack(loaded_room.pack.clone()).with_bundle(loaded_room.bundle.clone());
    let mut editor_state = AssemblyEditorState::default();
    // Phase 3C：预检叠加、面材质画师拓扑、声学构件与烘焙侧车资源（全部在房间载入后一次性构建）
    let mut preflight_overlay = PreflightOverlay::default();
    init_preflight_from_room(&mut preflight_overlay, &loaded_room.bundle);
    let mut face_painter = FacePainterState::default();
    face_painter.load_bundle(&loaded_room.bundle);
    let mut room_import_state = RoomImportState::default();
    if let Some(units) = cli.units {
        room_import_state.unit_scale = units;
    }
    if let Some(up) = cli.up_axis {
        room_import_state.source_up = up;
    }
    // CLI 一键导入：`--import <model>` + 可选 `--units` / `--up`
    if let Some(path) = cli.import.clone() {
        room_import_state.path_input = path.to_string_lossy().into_owned();
        match room_import_state.import(&mut preflight_overlay) {
            Ok(()) => {
                if let Some(model) = room_import_state.imported.as_ref() {
                    eprintln!("[rart-ar] {}", model.summary(false));
                    // Phase 3 闭环验证：启动日志同时输出世界空间包围盒 / 尺寸 / 有符号体积 / 分组数，
                    // 供独立实现的期望值（tris + world extents）逐项比对。
                    let rep = &model.preflight;
                    eprintln!(
                        "[rart-ar] preflight: bbox [{:.3}, {:.3}, {:.3}] -> [{:.3}, {:.3}, {:.3}] m · extents [{:.3}, {:.3}, {:.3}] m · area {:.2} m² · signed volume {:+.3} m³ · {} groups · {} embedded textures",
                        rep.bbox_min[0],
                        rep.bbox_min[1],
                        rep.bbox_min[2],
                        rep.bbox_max[0],
                        rep.bbox_max[1],
                        rep.bbox_max[2],
                        rep.extents_m[0],
                        rep.extents_m[1],
                        rep.extents_m[2],
                        rep.surface_area_m2,
                        rep.signed_volume_m3,
                        model.groups.len(),
                        model.embedded_textures.len()
                    );
                }
                // 接管导入流水线预先算好的选择拓扑 + L1 分组（与 GUI 异步导入完全同一条路径），
                // 避免启动时在主线程上重复建一遍 10 万面量级的邻接表/并查集。
                if let Some(data) = room_import_state.pending_painter_data.take() {
                    face_painter.load_prebuilt_mesh(
                        data.topology,
                        data.vertices,
                        data.triangles,
                        data.groups,
                        data.preflight,
                    );
                }
            }
            Err(e) => eprintln!("[rart-ar] 导入模型失败: {e}"),
        }
    }
    let mut element_state = AcousticElementState::default();
    let mut baker_sidecar = BakerSidecar::default();
    if let Some(ref dir) = cli.bakes_dir {
        baker_sidecar.set_artifacts_dir(dir.to_string_lossy());
    } else {
        baker_sidecar.rescan_artifacts_dir();
    }
    // P3-UX：启动时把顶层模式与 Baker 工具收敛到互斥的合法状态
    // （`--import` 启动 ⇒ Baker / Navigate；否则 Renderer 且所有 3D 编辑开关为 false）。
    sync_workspace_mode_and_tool(
        &hud_state,
        &mut editor_state,
        &mut face_painter,
        &mut element_state,
        &mut preflight_overlay,
    );
    // Phase 3C：工程装载 —— **先整体校验、再应用**（审查 02/03 + codex 复核）。
    // 变更前校验面材质覆写与声学构件；失败时不改动任何状态，并且**阻止无头闭环启动**
    // （旧实现只打一行警告就继续闭环，闭环报告会在面材质被丢弃的情况下仍写 ok=true）。
    let mut startup_project_error: Option<String> = None;
    if let Some((proj_path, proj)) = startup_project {
        // `--import` 失败 ⇒ 导入模型没载入，画师网格仍是房间 bundle；
        // 此时工程覆写的面索引可能"碰巧"落在范围内而贴错面，必须判为装载失败。
        let imported_missing = cli.import.is_some() && room_import_state.imported.is_none();
        let application = if imported_missing {
            Err("--import 模型未成功导入，工程的面材质覆写/声学构件无法绑定到目标网格".to_string())
        } else {
            apply_project_materials_and_elements(&proj, &mut face_painter, &mut element_state)
        };
        match application {
            Ok(summary) => {
                // 校验通过后才改动音频（座位 / 装配 / 路由），保证「面材质 + 构件 + 音频」一起生效
                audio_bridge.apply_project(&proj, &mut player_state.pack.seats);
                editor_state.project_path = proj_path.to_string_lossy().into_owned();
                editor_state.project_status = Some(format!(
                    "Loaded {} · {} 组面材质覆写 ({} 面) · {} 个声学构件",
                    proj_path.display(),
                    summary.face_override_groups,
                    summary.face_overrides_painted,
                    summary.acoustic_elements
                ));
                editor_state.project_error = None;
                eprintln!(
                    "[rart-ar] 工程已装载: {} · 面材质覆写 {} 组 / {} 面 / {} 种材质 · 声学构件 {}/{} 启用",
                    proj_path.display(),
                    summary.face_override_groups,
                    summary.face_overrides_painted,
                    summary.distinct_face_materials,
                    summary.acoustic_elements,
                    summary.enabled_acoustic_elements
                );
            }
            Err(e) => {
                eprintln!("[rart-ar] 工程装载失败（未应用任何面材质/构件/音频）: {e}");
                editor_state.project_path = proj_path.to_string_lossy().into_owned();
                editor_state.project_status = None;
                editor_state.project_error = Some(format!("工程装载失败: {e}"));
                startup_project_error = Some(e);
            }
        }
    }
    if startup_project_error.is_some() && cli.closed_loop.is_some() {
        // 无头闭环：前置条件失败，不进入 run_closed_loop（退出码 2 = 前置条件，见 closed_loop 模块文档）。
        // 注意：这条路径不写 closed_loop_report.json（报告写入在 closed_loop 内部完成），
        // 调用方应以退出码与 stderr 判定失败。
        eprintln!("[rart-ar] 工程校验失败，无头闭环未启动（exit 2）");
        std::process::exit(2);
    }
    // Phase 3 无头闭环（`--closed-loop <DIR>`）：此时 `--import` 模型与 `--project` 覆写/构件均已就绪，
    // 不创建窗口 / 不进入 Bevy 事件循环：画师批量赋值 → 导出 → rart-baker 侧车烘焙 → 热重载预处理
    // → 写 `<DIR>/closed_loop_report.json` → 按结果退出（0 成功 / 1 烘焙或导出失败 / 2 前置条件）。
    if let Some(loop_dir) = cli.closed_loop.clone() {
        let argv: Vec<String> = std::env::args().collect();
        let command_line = crate::closed_loop::format_command_line(&argv);
        let loop_req = crate::closed_loop::ClosedLoopRequest {
            dir: &loop_dir,
            command_line: &command_line,
            export_only: cli.export_only,
            bake_preset: cli.bake_preset,
            paint_map: cli.paint_map.as_deref(),
            import_requested: cli.import.is_some(),
            imported: room_import_state.imported.as_ref(),
        };
        let code = crate::closed_loop::run_closed_loop(&loop_req, &mut face_painter, &element_state);
        std::process::exit(code);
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

    let initial_clear_color = if start_in_baker {
        BAKER_EMPTY_CLEAR_COLOR
    } else {
        RENDERER_CLEAR_COLOR
    };

    App::new()
        .insert_resource(ClearColor(initial_clear_color))
        .insert_resource(StartupRoom(loaded_room))
        .insert_resource(SceneInitialized::default())
        .insert_resource(ActiveWorldKind::default())
        .insert_resource(player_state)
        .insert_resource(stereo_cfg)
        .insert_non_send(audio_bridge)
        .insert_resource(hud_state)
        .insert_resource(editor_state)
        .insert_resource(SpeakerPropsSyncState::default())
        // Phase 3C 资源
        .insert_resource(preflight_overlay)
        .insert_resource(face_painter)
        .insert_resource(room_import_state)
        .insert_resource(element_state)
        .insert_resource(baker_sidecar)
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
        .insert_state(initial_mode)
        .add_systems(Startup, setup_scene_system)
        .add_systems(OnExit(AppMode::Renderer), on_exit_renderer_system)
        .add_systems(OnEnter(AppMode::Baker), on_enter_baker_system)
        .add_systems(OnExit(AppMode::Baker), on_exit_baker_system)
        .add_systems(OnEnter(AppMode::Renderer), on_enter_renderer_system)
        // ── 共享舞台音箱同步与后台异步轮询（绝不在 Baker 中触碰或唤醒音频会话）──
        .add_systems(
            Update,
            (
                sync_speaker_props_system.after(sync_audio_system),
                baker_sidecar_system,
                poll_audio_background_system,
            ),
        )
        // ── Renderer 专属系统（仅 AppMode::Renderer 调度运行；Baker 期间零执行）──
        .add_systems(
            Update,
            (
                player_look_system,
                player_move_and_seat_system.after(player_look_system),
                renderer_ab_audition_system,
                sync_audio_system
                    .after(player_move_and_seat_system)
                    .after(renderer_ab_audition_system),
                sync_stereo_and_quality_system,
                sync_quality_lights_system.after(sync_stereo_and_quality_system),
                draw_gizmos_system.after(sync_speaker_props_system),
            )
                .run_if(in_state(AppMode::Renderer)),
        )
        // ── Baker 专属场景/同步/绘制系统（仅 AppMode::Baker 调度运行；Renderer 期间零执行）──
        .add_systems(
            Update,
            (
                draw_assembly_gizmos_system.after(sync_speaker_props_system),
                draw_preflight_overlay_system.after(draw_assembly_gizmos_system),
                poll_room_import_system.after(draw_preflight_overlay_system),
                sync_imported_room_scene_system.after(poll_room_import_system),
                face_selection_overlay_system.after(sync_imported_room_scene_system),
                sync_face_selection_mesh_system.after(face_selection_overlay_system),
                sync_face_qc_view_system.after(sync_face_selection_mesh_system),
                sync_acoustic_elements_system.after(sync_face_qc_view_system),
            )
                .run_if(in_state(AppMode::Baker)),
        )
        // ── [H4] Baker 视口交互输入系统：严格排在当帧 egui 消费指针/键盘输入之后、
        //    相机 Transform 传播渲染之前，彻底根除同帧 UI 穿透与滚轮错派 ──
        .add_systems(
            PostUpdate,
            (
                assembly_picking_system,
                baker_free_fly_system.after(assembly_picking_system),
                face_select_input_system.after(baker_free_fly_system),
                acoustic_element_placement_system.after(face_select_input_system),
            )
                .after(EguiPostUpdateSet::ProcessOutput)
                .before(TransformSystems::Propagate)
                .run_if(in_state(AppMode::Baker)),
        )
        .add_systems(
            EguiPrimaryContextPass,
            (
                assembly_gizmo_ui_system.run_if(in_state(AppMode::Baker)),
                hud_ui_system.after(assembly_gizmo_ui_system),
            ),
        )
        .run();
}

#[derive(SystemParam)]
struct SceneRebuildAssets<'w> {
    meshes: ResMut<'w, Assets<Mesh>>,
    images: ResMut<'w, Assets<Image>>,
    materials: ResMut<'w, Assets<StandardMaterial>>,
    asset_server: Option<Res<'w, AssetServer>>,
}

#[derive(SystemParam)]
struct RoomShellQueries<'w, 's> {
    visuals: Query<'w, 's, Entity, With<RoomShellVisual>>,
    physics: Query<'w, 's, Entity, With<RoomShellPhysics>>,
    lights: Query<'w, 's, Entity, With<RoomShellLight>>,
}

#[derive(SystemParam)]
struct PlayerBodyQueries<'w, 's> {
    body: Query<
        'w,
        's,
        (Entity, &'static mut Transform, &'static mut LinearVelocity),
        With<PlayerBody>,
    >,
    cam: Query<'w, 's, &'static mut Transform, (With<PlayerCamera>, Without<PlayerBody>)>,
}

#[derive(SystemParam)]
struct ModeOverlayVisQueries<'w, 's> {
    seats: Query<
        'w,
        's,
        &'static mut Visibility,
        (
            With<SeatMarker>,
            Without<AcousticElementVisual>,
            Without<SpeakerPropRoot>,
        ),
    >,
    elements: Query<
        'w,
        's,
        &'static mut Visibility,
        (
            With<AcousticElementVisual>,
            Without<SeatMarker>,
            Without<SpeakerPropRoot>,
        ),
    >,
    speakers: Query<
        'w,
        's,
        &'static mut Visibility,
        (
            With<SpeakerPropRoot>,
            Without<SeatMarker>,
            Without<AcousticElementVisual>,
        ),
    >,
}

#[derive(SystemParam)]
struct BakerToolsRes<'w> {
    editor: ResMut<'w, AssemblyEditorState>,
    painter: ResMut<'w, FacePainterState>,
    elements: ResMut<'w, AcousticElementState>,
    preflight: ResMut<'w, PreflightOverlay>,
}

#[derive(SystemParam)]
struct ModeVisualEnv<'w, 's> {
    clear_color: Option<ResMut<'w, ClearColor>>,
    fogs: Query<'w, 's, &'static mut DistanceFog, With<Scene3dCamera>>,
}

#[derive(SystemParam)]
struct CameraModeQueries<'w, 's> {
    mono: Query<
        'w,
        's,
        &'static mut Camera,
        (
            With<MonoCamera>,
            Without<LeftEyeCamera>,
            Without<RightEyeCamera>,
        ),
    >,
    left: Query<
        'w,
        's,
        &'static mut Camera,
        (
            With<LeftEyeCamera>,
            Without<MonoCamera>,
            Without<RightEyeCamera>,
        ),
    >,
    right: Query<
        'w,
        's,
        &'static mut Camera,
        (
            With<RightEyeCamera>,
            Without<MonoCamera>,
            Without<LeftEyeCamera>,
        ),
    >,
}

/// 按确认的 `.sabundle` 重建整个 3D 房间壳体、物理碰撞体、照明、走道网格与（必要时）玩家安全位置。
#[allow(clippy::too_many_arguments)]
fn rebuild_room_scene_from_bundle(
    commands: &mut Commands,
    bundle: &rart_core::bundle::Bundle,
    startup_room: &LoadedRoom,
    is_startup_room_pack: bool,
    stereo: &StereoConfig,
    player: &mut PlayerState,
    assets: &mut SceneRebuildAssets,
    shell: &RoomShellQueries,
    player_q: &mut PlayerBodyQueries,
    relocate_player: bool,
) {
    // 1. 清空旧房间的可视、物理与灯光实体
    for e in &shell.visuals {
        commands.entity(e).despawn();
    }
    for e in &shell.physics {
        commands.entity(e).despawn();
    }
    for e in &shell.lights {
        commands.entity(e).despawn();
    }

    let (lo, hi) = bundle_bbox_rart(bundle);
    let center_bevy = rart_to_bevy_vec3([
        0.5 * (lo[0] + hi[0]),
        0.5 * (lo[1] + hi[1]),
        0.5 * (lo[2] + hi[2]),
    ]);

    // 2. 3D 房间可视壳体
    if is_startup_room_pack {
        if let (Some(glb_path), Some(asset_server)) =
            (&startup_room.visual_glb_path, assets.asset_server.as_deref())
        {
            let scene_handle: Handle<WorldAsset> =
                asset_server.load(format!("{}#Scene0", normalize_bevy_asset_path(glb_path)));
            commands.spawn((
                Name::new("RoomVisualGlb"),
                RoomShellVisual,
                WorldAssetRoot(scene_handle),
                Transform::from_translation(rart_to_bevy_vec3(
                    startup_room.pack.visual_to_acoustic_offset_m,
                ))
                .with_rotation(Quat::from_rotation_y(
                    startup_room.pack.visual_yaw_offset_deg.to_radians() as f32,
                )),
            ));
        } else {
            let mut mat_lib = ProceduralMaterialLibrary::new();
            for part in acoustic_meshes_by_material(bundle) {
                let mut mesh = Mesh::new(
                    PrimitiveTopology::TriangleList,
                    RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
                );
                mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, part.positions);
                mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, part.normals);
                mesh.insert_attribute(Mesh::ATTRIBUTE_TANGENT, part.tangents);
                mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, part.uvs);
                mesh.insert_indices(Indices::U32(part.indices));

                let mat = mat_lib.get_or_build(
                    &part.material_name,
                    &mut assets.images,
                    &mut assets.materials,
                );
                commands.spawn((
                    Name::new(format!("AcousticMat_{}", part.material_name)),
                    RoomShellVisual,
                    Mesh3d(assets.meshes.add(mesh)),
                    MeshMaterial3d(mat),
                ));
            }
            spawn_wall_signage_murals(
                commands,
                &startup_room.pack,
                bundle,
                &mut assets.meshes,
                &mut assets.images,
                &mut assets.materials,
            );
        }
        spawn_room_lighting(commands, &startup_room.pack, lo, hi, stereo);
    } else {
        // 自定义烘焙产物：直接由该 `.sabundle` 几何重建（双面渲染防内翻法向黑洞）+ 自适应室内照明
        let mut mat_lib = ProceduralMaterialLibrary::new();
        for part in acoustic_meshes_by_material(bundle) {
            let mut mesh = Mesh::new(
                PrimitiveTopology::TriangleList,
                RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
            );
            mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, part.positions);
            mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, part.normals);
            mesh.insert_attribute(Mesh::ATTRIBUTE_TANGENT, part.tangents);
            mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, part.uvs);
            mesh.insert_indices(Indices::U32(part.indices));

            let mat = mat_lib.get_or_build(
                &part.material_name,
                &mut assets.images,
                &mut assets.materials,
            );
            if let Some(mut m) = assets.materials.get_mut(&mat) {
                m.double_sided = true;
                m.cull_mode = None;
            }
            commands.spawn((
                Name::new(format!("BakedBundleMat_{}", part.material_name)),
                RoomShellVisual,
                Mesh3d(assets.meshes.add(mesh)),
                MeshMaterial3d(mat),
            ));
        }
        spawn_interior_lighting_for_bbox(
            commands,
            lo,
            hi,
            player.pack.lighting.light_intensity_scale,
        );
    }

    // 3. Avian3D 静态三角网格碰撞体 + 兜底地面
    let (col_verts, col_indices) = collision_trimesh(bundle);
    if !col_indices.is_empty() {
        commands.spawn((
            Name::new("RoomCollider"),
            RoomShellPhysics,
            RigidBody::Static,
            Collider::trimesh(col_verts, col_indices),
            CollisionLayers::new(GameLayer::RoomShell, LayerMask::ALL),
            Transform::default(),
        ));
    }
    let floor_y = lo[2] as f32 - 0.15;
    commands.spawn((
        Name::new("SafetyFloor"),
        RoomShellPhysics,
        RigidBody::Static,
        Collider::cuboid(200.0, 0.2, 200.0),
        CollisionLayers::new(GameLayer::RoomShell, LayerMask::ALL),
        Transform::from_xyz(center_bevy.x, floor_y, center_bevy.z),
    ));

    // 4. 更新 FloorWalkGrid
    player.set_floor_grid_from_bundle(bundle);

    // 5. 安全落点（切换不同房间或玩家越界时，按层高夹紧眼高并切到自由漫游动态胶囊体）
    let margin = 0.5;
    let eye = player.eye_pos_rart;
    let outside = eye[0] < lo[0] - margin
        || eye[0] > hi[0] + margin
        || eye[1] < lo[1] - margin
        || eye[1] > hi[1] + margin
        || eye[2] < lo[2] - 1.5
        || eye[2] > hi[2] + 1.5;
    if relocate_player || outside {
        let place = if is_startup_room_pack {
            let sp = startup_room.pack.default_spawn.pos_rart;
            let in_bounds = sp[0] >= lo[0]
                && sp[0] <= hi[0]
                && sp[1] >= lo[1]
                && sp[1] <= hi[1]
                && sp[2] >= lo[2] - 0.5
                && sp[2] <= hi[2];
            if in_bounds {
                let clamped = safe_player_placement(lo, hi, player.eye_standing_m);
                crate::import::SafePlayerPlacement {
                    floor_rart: sp,
                    eye_height_m: clamped.eye_height_m,
                }
            } else {
                safe_player_placement(lo, hi, player.eye_standing_m)
            }
        } else {
            safe_player_placement(lo, hi, player.eye_standing_m)
        };
        player.seated_idx = None;
        player.nearest_seat = None;
        player.transition = None;
        player.pending_seat_cmd = None;
        player.look_drag_active = false;
        player.seat_just_changed = true;
        player.current_eye_height_m = place.eye_height_m;
        player.eye_pos_rart = place.eye_rart();
        let body_pos = PlayerState::body_pos_for_floor_rart(place.floor_rart);
        let cam_local_y = PlayerState::local_eye_y_for(place.eye_height_m);
        for (entity, mut tf, mut vel) in player_q.body.iter_mut() {
            tf.translation = body_pos;
            *vel = LinearVelocity::ZERO;
            commands
                .entity(entity)
                .insert((RigidBody::Dynamic, GravityScale(1.0)));
        }
        for mut cam_tf in player_q.cam.iter_mut() {
            cam_tf.translation.y = cam_local_y;
        }
    }
}

/// `OnExit(AppMode::Renderer)`：保存当前 Renderer 听者的精确位姿（位置、朝向、眼高、坐姿），
/// 防止在 Baker 中穿墙自由飞行后返回 Renderer 时听者卡进墙体或虚空。
fn on_exit_renderer_system(
    scene_init: Res<SceneInitialized>,
    mut player: ResMut<PlayerState>,
    q_body: Query<&Transform, With<PlayerBody>>,
    q_cam: Query<&Transform, (With<PlayerCamera>, Without<PlayerBody>)>,
) {
    if !scene_init.0 {
        return;
    }
    let Ok(body_tf) = q_body.single() else {
        return;
    };
    let cam_local_y = q_cam
        .single()
        .map(|c| c.translation.y)
        .unwrap_or_else(|_| player.local_eye_y(player.current_eye_height_m));
    player.saved_renderer_pose = Some(SavedPlayerPose {
        body_translation: body_tf.translation,
        cam_local_y,
        yaw_rad: player.yaw_rad,
        pitch_rad: player.pitch_rad,
        eye_pos_rart: player.eye_pos_rart,
        current_eye_height_m: player.current_eye_height_m,
        seated_idx: player.seated_idx,
    });
}

/// `OnEnter(AppMode::Baker)`：硬挂起实时音频、切换中性棚拍灰背景、禁用重力与物理碰撞启用创造模式自由飞行、
/// 隐藏座位地标、强制全窗 Mono；若尚未导入模型则彻底销毁 Renderer 房间壳体/灯光/物理并隐藏音箱，
/// 呈现纯净空白视口 (`ActiveSceneSource::BakerEmpty`)；若已导入则仅展示导入模型。
#[allow(clippy::too_many_arguments)]
fn on_enter_baker_system(
    mut commands: Commands,
    scene_init: Res<SceneInitialized>,
    mut env: ModeVisualEnv,
    mut hud: ResMut<HudState>,
    mut stereo: ResMut<StereoConfig>,
    mut active_world: ResMut<ActiveWorldKind>,
    mut player: ResMut<PlayerState>,
    mut tools: BakerToolsRes,
    mut baker: ResMut<BakerSidecar>,
    mut import: ResMut<RoomImportState>,
    mut audio: NonSendMut<AudioBridge>,
    mut assets: SceneRebuildAssets,
    shell: RoomShellQueries,
    mut vis: ModeOverlayVisQueries,
    mut player_q: PlayerBodyQueries,
    mut cams: CameraModeQueries,
) {
    // 1. 锁步 HUD 状态并重置到干净的 Baker / Navigate 工具
    hud.workspace_mode = AppMode::Baker;
    hud.baker_tool = BakerTool::Navigate;
    sync_workspace_mode_and_tool(
        &hud,
        &mut tools.editor,
        &mut tools.painter,
        &mut tools.elements,
        &mut tools.preflight,
    );
    active_world.renderer_notice = None;
    // 取消任何在途的 Renderer 磁盘产物异步加载，防止在 Baker 离线态下回流污染状态
    baker.cancel_pending_disk_load();

    // 2. 硬挂起实时音频（物理释放 cpal 输出/输入流、重建线程与硬件头追线程）
    audio.suspend_for_baker();

    // 3. 保存当前 StereoMode 并临时强制全窗 Mono（确保 3D 拾取/框选/Gizmo 精准）
    if active_world.saved_stereo_mode.is_none() {
        active_world.saved_stereo_mode = Some(stereo.mode);
    }
    stereo.mode = StereoMode::Mono;

    // 4. 切换中性棚拍灰背景并关闭 Renderer 室内雾
    if let Some(ref mut cc) = env.clear_color {
        cc.0 = BAKER_EMPTY_CLEAR_COLOR;
    }

    // 首帧 Startup 尚未执行时提前返回，把房间壳体/座位/玩家的初始生成统一交给 `setup_scene_system`
    // （避免导入房与 CR4 在启动首帧发生重叠）。
    if !scene_init.0 {
        return;
    }

    for mut fog in &mut env.fogs {
        fog.color = Color::NONE;
    }

    // 5. 隐藏 CR4 座位地标；按是否有导入模型决定 Baker 构件与音箱可见性
    for mut v in &mut vis.seats {
        *v = Visibility::Hidden;
    }
    let has_import = import.imported.is_some();
    for mut v in &mut vis.elements {
        *v = if has_import {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        };
    }
    let baker_speakers_ready =
        has_import && tools.editor.baker_rigs_ready_for_rev == Some(import.revision);
    for mut v in &mut vis.speakers {
        *v = if baker_speakers_ready {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        };
    }

    for mut cam in &mut cams.mono {
        cam.is_active = true;
        cam.viewport = None;
    }
    for mut cam in &mut cams.left {
        cam.is_active = false;
    }
    for mut cam in &mut cams.right {
        cam.is_active = false;
    }

    // 6. 切换至 Minecraft 创造模式自由飞行（RigidBody::Kinematic + LinearVelocity::ZERO + GravityScale(0.0)）
    player.seated_idx = None;
    player.nearest_seat = None;
    player.transition = None;
    player.pending_seat_cmd = None;
    player.look_drag_active = false;
    player.was_hw_tracker_live = false;
    for (entity, _, mut vel) in player_q.body.iter_mut() {
        *vel = LinearVelocity::ZERO;
        commands
            .entity(entity)
            .insert((RigidBody::Kinematic, GravityScale(0.0)));
    }
    let stand_eye_y = player.local_eye_y(player.eye_standing_m);
    for mut cam_tf in player_q.cam.iter_mut() {
        cam_tf.translation.y = stand_eye_y;
    }
    player.current_eye_height_m = player.eye_standing_m;

    // 7. 严格隔离 Baker 与 Renderer 的 3D 房间：
    //    - 未导入任何模型：销毁所有 Renderer 壳体/墙绘/物理/灯光，进入纯净空白画布 `BakerEmpty`；
    //    - 已有导入模型：仅展示该导入模型 (`BakerImported`)。
    if !has_import {
        for e in &shell.visuals {
            commands.entity(e).despawn();
        }
        for e in &shell.physics {
            commands.entity(e).despawn();
        }
        for e in &shell.lights {
            commands.entity(e).despawn();
        }
        // [H3] 清空从启动 Renderer 房间包遗留的预检叠加数据，保证空白画布零红黄线
        tools.preflight.clear();
        tools.preflight.visible = false;
        active_world.source = ActiveSceneSource::BakerEmpty;
        active_world.is_startup_room_pack = false;
    } else if import.revision > 0
        && active_world.source != ActiveSceneSource::BakerImported(import.revision)
    {
        rebuild_imported_room_scene(
            &mut commands,
            &mut import,
            &mut player,
            &mut assets.meshes,
            &mut assets.materials,
            &mut assets.images,
            shell.visuals.iter(),
            shell.physics.iter(),
            shell.lights.iter(),
            &mut player_q.body,
            &mut player_q.cam,
            true,
        );
        active_world.source = ActiveSceneSource::BakerImported(import.revision);
        active_world.is_startup_room_pack = false;
    }
}

/// `OnExit(AppMode::Baker)`：销毁所有 Baker 临时 3D 叠加网格，强制关闭全部 Baker 编辑开关、
/// 恢复因热力图隐藏的房间壳体可见性，并隐藏构件道具。
fn on_exit_baker_system(
    mut commands: Commands,
    mut tools: BakerToolsRes,
    sel_overlays: Query<Entity, With<FaceSelectionSurfaceOverlay>>,
    qc_overlays: Query<Entity, With<FaceQcOverlay>>,
    mut element_visuals: Query<
        &mut Visibility,
        (With<AcousticElementVisual>, Without<RoomShellVisual>),
    >,
    mut room_visuals: Query<
        &mut Visibility,
        (With<RoomShellVisual>, Without<AcousticElementVisual>),
    >,
) {
    for e in &sel_overlays {
        commands.entity(e).despawn();
    }
    for e in &qc_overlays {
        commands.entity(e).despawn();
    }
    tools.editor.enabled = false;
    tools.editor.surface_snap_armed = false;
    tools.editor.gizmo_dragging = false;
    tools.editor.gizmo_pointer_captured = false;
    tools.editor.rot_drag = None;
    tools.editor.baker_rigs_ready_for_rev = None;
    tools.painter.enabled = false;
    tools.painter.qc_view = false;
    tools.painter.marquee_start_px = None;
    tools.painter.marquee_current_px = None;
    tools.painter.marquee_screen_rect = None;
    tools.painter.marquee_active = false;
    tools.painter.lmb_owned_by_viewport = false;
    tools.elements.armed = false;
    tools.preflight.visible = false;
    for mut v in &mut element_visuals {
        *v = Visibility::Hidden;
    }
    for mut v in &mut room_visuals {
        *v = Visibility::Inherited;
    }
}

/// `OnEnter(AppMode::Renderer)`：恢复深色背景/雾效/立体显示模式、应用显式提升的烘焙快照（若有）、
/// 强保证 3D 场景与 `AudioBridge.bundle()` 100% 一致、还原离开前保存的 Renderer 玩家位姿与重力物理、
/// 恢复音箱与座位地标显隐，并重启实时音频引擎。
#[allow(clippy::too_many_arguments)]
fn on_enter_renderer_system(
    mut commands: Commands,
    scene_init: Res<SceneInitialized>,
    mut env: ModeVisualEnv,
    room: Res<StartupRoom>,
    mut hud: ResMut<HudState>,
    mut stereo: ResMut<StereoConfig>,
    mut active_world: ResMut<ActiveWorldKind>,
    mut player: ResMut<PlayerState>,
    mut tools: BakerToolsRes,
    mut baker: ResMut<BakerSidecar>,
    import: Res<RoomImportState>,
    mut audio: NonSendMut<AudioBridge>,
    mut assets: SceneRebuildAssets,
    shell: RoomShellQueries,
    mut vis: ModeOverlayVisQueries,
    mut player_q: PlayerBodyQueries,
) {
    // 1. 锁步 HUD 状态并强制关闭全部 Baker 编辑开关
    hud.workspace_mode = AppMode::Renderer;
    sync_workspace_mode_and_tool(
        &hud,
        &mut tools.editor,
        &mut tools.painter,
        &mut tools.elements,
        &mut tools.preflight,
    );

    // 恢复 Renderer 深色背景
    if let Some(ref mut cc) = env.clear_color {
        cc.0 = RENDERER_CLEAR_COLOR;
    }

    // 首帧 Startup 尚未执行时提前返回，初始场景由 `setup_scene_system` 统一构建。
    if !scene_init.0 {
        return;
    }

    let restored_fog = interior_fog(&player.pack);
    for mut fog in &mut env.fogs {
        *fog = restored_fog.clone();
    }

    // 2. 恢复进入 Baker 前保存的 StereoConfig.mode
    if let Some(saved) = active_world.saved_stereo_mode.take() {
        stereo.mode = saved;
    }

    // 3. Renderer 下隐藏 Baker 独立声学构件道具、恢复 Renderer 音箱视觉
    for mut v in &mut vis.elements {
        *v = Visibility::Hidden;
    }
    for mut v in &mut vis.speakers {
        *v = Visibility::Inherited;
    }

    // 4. 若用户从 Baker 点击了某快照的「进入 Renderer 试听」，按稳定路径将其提升为当前确认 Renderer `.sabundle`
    let mut promoted_snapshot = false;
    if let Some(snap_path) = baker.pending_open_in_renderer.take() {
        let matched_idx = baker.find_snapshot_index_by_path(&snap_path);
        match audio.load_confirmed_bundle_for_renderer(&snap_path) {
            Ok((t60, tri_count)) => {
                promoted_snapshot = true;
                audio.discard_baker_preview_saved_rigs();
                baker.active_audition = matched_idx;
                baker.active_disk_bundle_path = Some(snap_path);
                if let Some(idx) = matched_idx {
                    baker.snapshots[idx].hot_reload_applied = true;
                }
                baker.hot_reload_count += 1;
                baker.error = None;
                hud.t60_summary = t60;
                hud.room_triangles = tri_count;
                hud.room_volume_m3 = audio.bundle().topology.volume_m3;
                active_world.is_startup_room_pack = audio.is_startup_bundle;
                active_world.renderer_notice = None;
            }
            Err(e) => {
                baker.error = Some(format!("加载烘焙产物失败: {e}"));
            }
        }
    }
    if !promoted_snapshot {
        audio.restore_rigs_after_baker_preview();
    }

    // 5. 场景真源强保证：3D 房间视觉/物理/灯光/走道网格必须 100% 匹配 AudioBridge 当前确认的 `.sabundle`
    let target_source = ActiveSceneSource::RendererBundle(audio.bundle_generation);
    let returning_from_unbaked_import =
        matches!(active_world.source, ActiveSceneSource::BakerImported(_)) && !promoted_snapshot;
    let saved_pose = if promoted_snapshot {
        player.saved_renderer_pose = None;
        None
    } else {
        player.saved_renderer_pose.take()
    };
    if active_world.source != target_source {
        let bundle = std::sync::Arc::clone(audio.bundle());
        active_world.is_startup_room_pack = audio.is_startup_bundle;
        rebuild_room_scene_from_bundle(
            &mut commands,
            &bundle,
            &room.0,
            active_world.is_startup_room_pack,
            &stereo,
            &mut player,
            &mut assets,
            &shell,
            &mut player_q,
            saved_pose.is_none(),
        );
        hud.room_triangles = bundle.geometry.num_triangles();
        hud.room_volume_m3 = bundle.topology.volume_m3;
        active_world.source = target_source;
    }

    // 6. 还原离开 Renderer 时保存的玩家位姿与重力物理（防止 Baker 穿墙飞行把听者留在墙里/虚空）
    if let Some(pose) = saved_pose {
        player.yaw_rad = pose.yaw_rad;
        player.pitch_rad = pose.pitch_rad;
        player.eye_pos_rart = pose.eye_pos_rart;
        player.current_eye_height_m = pose.current_eye_height_m;
        player.seated_idx = pose.seated_idx;
        player.transition = None;
        player.pending_seat_cmd = None;
        player.look_drag_active = false;
        let q = Quat::from_rotation_y(pose.yaw_rad) * Quat::from_rotation_x(pose.pitch_rad);
        player.head_quat_rart = crate::coords::bevy_to_rart_quat(q);
        let rb = if pose.seated_idx.is_some() {
            RigidBody::Kinematic
        } else {
            RigidBody::Dynamic
        };
        for (entity, mut tf, mut vel) in player_q.body.iter_mut() {
            tf.translation = pose.body_translation;
            *vel = LinearVelocity::ZERO;
            commands.entity(entity).insert((rb, GravityScale(1.0)));
        }
        for mut cam_tf in player_q.cam.iter_mut() {
            cam_tf.translation.y = pose.cam_local_y;
            cam_tf.rotation = q;
        }
    } else if !promoted_snapshot {
        // 确保离开 Baker 的无重力运动学态一定切回正常物理重力
        let rb = if player.seated_idx.is_some() {
            RigidBody::Kinematic
        } else {
            RigidBody::Dynamic
        };
        for (entity, _, mut vel) in player_q.body.iter_mut() {
            *vel = LinearVelocity::ZERO;
            commands.entity(entity).insert((rb, GravityScale(1.0)));
        }
    }

    if returning_from_unbaked_import
        || (!promoted_snapshot && import.imported.is_some() && baker.active_audition.is_none())
    {
        active_world.renderer_notice = Some((
            "Renderer shows last baked scene (unbaked Baker edits remain saved in Baker)".into(),
            "Renderer 显示上次已烘焙场景（Baker 中未烘焙的编辑已保留）".into(),
        ));
    }

    // 7. 仅原始启动 RoomPack（bundle_generation == 1 且 is_startup_bundle）显示 CR4 座位地标
    let show_seats = audio.is_startup_bundle;
    active_world.is_startup_room_pack = show_seats;
    for mut v in &mut vis.seats {
        *v = if show_seats {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        };
    }

    // 8. 用当前玩家耳朵坐标同步场景听者后，重启实时 SpatialSession
    audio.scene.listener = player.eye_pos_rart;
    let _ = audio.resume_from_baker();
}

/// Renderer 内即时 A/B 切换与后台磁盘 `.sabundle` 异步装载系统（仅 `AppMode::Renderer` 运行）：
/// 同时切换音频引擎与 3D 房间壳体/碰撞体/灯光/走道网格，保持视听 100% 一致。
#[allow(clippy::too_many_arguments)]
fn renderer_ab_audition_system(
    mut commands: Commands,
    room: Res<StartupRoom>,
    mut baker: ResMut<BakerSidecar>,
    mut hud: ResMut<HudState>,
    stereo: Res<StereoConfig>,
    mut active_world: ResMut<ActiveWorldKind>,
    mut player: ResMut<PlayerState>,
    mut audio: NonSendMut<AudioBridge>,
    mut assets: SceneRebuildAssets,
    shell: RoomShellQueries,
    mut vis: ModeOverlayVisQueries,
    mut player_q: PlayerBodyQueries,
) {
    // 1. 优先响应用户在 Renderer A/B 栏的新点击
    let mut applied_outcome: Option<Result<(([f64; 6], usize), Option<usize>, Option<PathBuf>), String>> =
        None;
    if let Some(switch) = baker.pending_renderer_switch.take() {
        match switch {
            RendererBundleSwitch::StartupRoom => {
                baker.cancel_pending_disk_load();
                applied_outcome = Some(
                    audio
                        .restore_startup_bundle_for_renderer()
                        .map(|r| (r, None, None)),
                );
            }
            RendererBundleSwitch::SnapshotPath(path) => {
                baker.cancel_pending_disk_load();
                let matched_idx = baker.find_snapshot_index_by_path(&path);
                applied_outcome = Some(
                    audio
                        .load_confirmed_bundle_for_renderer(&path)
                        .map(|r| (r, matched_idx, Some(path))),
                );
            }
            RendererBundleSwitch::DiskBundle(path, label) => {
                // 非阻塞后台线程读取 + RoomAcousticsCache 校验
                baker.request_load_disk_bundle(path, label);
            }
        }
    }

    // 2. 若后台线程刚加载完磁盘 `.sabundle`，直接零磁盘 I/O 应用到 Renderer（此时必处于 AppMode::Renderer）
    if applied_outcome.is_none() {
        if let Some(ready) = baker.take_ready_disk_bundle() {
            let ready_canon = std::fs::canonicalize(&ready.bundle_path).ok();
            let matched_snap = baker.snapshots.iter().position(|s| {
                ready_canon
                    .as_ref()
                    .zip(std::fs::canonicalize(&s.bundle_path).ok().as_ref())
                    .map(|(a, b)| a == b)
                    .unwrap_or_else(|| s.bundle_path == ready.bundle_path)
            });
            let path = ready.bundle_path.clone();
            let label = ready.label;
            applied_outcome = Some(
                audio
                    .apply_prepared_bundle_for_renderer(ready.prepared, path.clone())
                    .map(|r| {
                        eprintln!(
                            "[rart-ar renderer] Loaded disk bundle '{}' ({} tris) from {}",
                            label,
                            r.1,
                            path.display()
                        );
                        (r, matched_snap, Some(path))
                    }),
            );
        }
    }

    let Some(result) = applied_outcome else {
        return;
    };
    match result {
        Ok(((t60, tri_count), active_idx, active_path)) => {
            baker.active_audition = active_idx;
            baker.active_disk_bundle_path = active_path;
            if let Some(i) = active_idx {
                baker.snapshots[i].hot_reload_applied = true;
            }
            baker.hot_reload_count += 1;
            baker.error = None;
            hud.t60_summary = t60;
            hud.room_triangles = tri_count;
            hud.room_volume_m3 = audio.bundle().topology.volume_m3;
            active_world.is_startup_room_pack = audio.is_startup_bundle;
            active_world.renderer_notice = None;

            let bundle = std::sync::Arc::clone(audio.bundle());
            rebuild_room_scene_from_bundle(
                &mut commands,
                &bundle,
                &room.0,
                active_world.is_startup_room_pack,
                &stereo,
                &mut player,
                &mut assets,
                &shell,
                &mut player_q,
                true,
            );
            active_world.source = ActiveSceneSource::RendererBundle(audio.bundle_generation);

            for mut v in &mut vis.seats {
                *v = if active_world.is_startup_room_pack {
                    Visibility::Inherited
                } else {
                    Visibility::Hidden
                };
            }
            audio.force_scene_refresh(player.eye_pos_rart, 0.100);
        }
        Err(e) => {
            baker.error = Some(format!("A/B 切换失败: {e}"));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn setup_scene_system(
    mut commands: Commands,
    egui_settings: Option<ResMut<EguiGlobalSettings>>,
    mode: Res<State<AppMode>>,
    mut scene_init: ResMut<SceneInitialized>,
    mut active_world: ResMut<ActiveWorldKind>,
    room: Res<StartupRoom>,
    mut import: ResMut<RoomImportState>,
    mut player: ResMut<PlayerState>,
    mut stereo: ResMut<StereoConfig>,
    audio: NonSend<AudioBridge>,
    mut assets: SceneRebuildAssets,
) {
    // 禁用自动绑定到首个 3D 相机，改由独立顶层 2D Overlay 相机统一承接 HUD（确保 Mono 与 SBS 双视口无缝叠加）。
    // 关键：自身离屏缓冲清为透明 Color::NONE，向交换链输出时用 ALPHA_BLENDING 且不清屏（见 bevy_egui split_screen 示例），
    // 避免 macOS Metal 离屏纹理未初始化导致整屏洋红覆盖 3D 画面。
    if let Some(mut settings) = egui_settings {
        settings.auto_create_primary_context = false;
    }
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
    let starting_in_baker = *mode.get() == AppMode::Baker;
    if starting_in_baker {
        if active_world.saved_stereo_mode.is_none() {
            active_world.saved_stereo_mode = Some(stereo.mode);
        }
        stereo.mode = StereoMode::Mono;
        player.seated_idx = None;
        player.nearest_seat = None;
        player.transition = None;
        player.pending_seat_cmd = None;
        player.look_drag_active = false;
        player.was_hw_tracker_live = false;
    }

    if starting_in_baker && import.imported.is_some() {
        // `--import` 启动直接进入 Baker：仅生成导入房间（绝不叠加 CR4 壳体/碰撞体/标识/灯光），
        // 座位地标隐藏生成，玩家直接以创造模式自由飞行 (Kinematic + GravityScale 0) 出生在导入房间内部。
        if let Some((lo, hi)) = spawn_imported_room_shell_and_grid(
            &mut commands,
            &mut import,
            &mut player,
            &mut assets.meshes,
            &mut assets.materials,
            &mut assets.images,
        ) {
            let place = safe_player_placement(lo, hi, player.eye_standing_m);
            player.current_eye_height_m = place.eye_height_m;
            player.eye_pos_rart = place.eye_rart();
            spawn_seat_markers_with_visibility(
                &mut commands,
                &mut assets.meshes,
                &mut assets.materials,
                &loaded.pack,
                false,
            );
            spawn_player_with_placement(&mut commands, &player, &stereo, Some(place), true);
            active_world.source = ActiveSceneSource::BakerImported(import.revision);
            active_world.is_startup_room_pack = false;
            scene_init.0 = true;
            return;
        }
    } else if starting_in_baker {
        // 以无导入模型直接进入 Baker：绝不加载 CR4 壳体/灯光，进入纯净空白画布 `BakerEmpty`
        spawn_seat_markers_with_visibility(
            &mut commands,
            &mut assets.meshes,
            &mut assets.materials,
            &loaded.pack,
            false,
        );
        spawn_player_with_placement(&mut commands, &player, &stereo, None, true);
        active_world.source = ActiveSceneSource::BakerEmpty;
        active_world.is_startup_room_pack = false;
        scene_init.0 = true;
        return;
    }

    let (lo, hi) = bundle_bbox_rart(&loaded.bundle);
    let center_bevy = rart_to_bevy_vec3([
        0.5 * (lo[0] + hi[0]),
        0.5 * (lo[1] + hi[1]),
        0.5 * (lo[2] + hi[2]),
    ]);

    // 1. 若房间包带有 Blender visual.glb，则加载高精 PBR 模型；否则使用程序化建筑 PBR 材质三件套渲染
    if let (Some(glb_path), Some(asset_server)) =
        (&loaded.visual_glb_path, assets.asset_server.as_deref())
    {
        let scene_handle: Handle<WorldAsset> =
            asset_server.load(format!("{}#Scene0", normalize_bevy_asset_path(glb_path)));
        commands.spawn((
            Name::new("RoomVisualGlb"),
            RoomShellVisual,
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

            let mat = mat_lib.get_or_build(
                &part.material_name,
                &mut assets.images,
                &mut assets.materials,
            );
            commands.spawn((
                Name::new(format!("AcousticMat_{}", part.material_name)),
                RoomShellVisual,
                Mesh3d(assets.meshes.add(mesh)),
                MeshMaterial3d(mat),
            ));
        }
        // 在左右主侧墙与舞台中央后墙叠加建筑标识超图形（仅针对匹配的 CR4 房间）
        spawn_wall_signage_murals(
            &mut commands,
            &loaded.pack,
            &loaded.bundle,
            &mut assets.meshes,
            &mut assets.images,
            &mut assets.materials,
        );
    }

    // 2. Avian3D 静态三角网格碰撞体（直接复用声学网格防穿墙，同时铺一层兜底隐形地面防止网格开放边掉落）
    let (col_verts, col_indices) = collision_trimesh(&loaded.bundle);
    if !col_indices.is_empty() {
        commands.spawn((
            Name::new("RoomCollider"),
            RoomShellPhysics,
            RigidBody::Static,
            Collider::trimesh(col_verts, col_indices),
            CollisionLayers::new(GameLayer::RoomShell, LayerMask::ALL),
            Transform::default(),
        ));
    }
    let floor_y = lo[2] as f32 - 0.15;
    commands.spawn((
        Name::new("SafetyFloor"),
        RoomShellPhysics,
        RigidBody::Static,
        Collider::cuboid(200.0, 0.2, 200.0),
        CollisionLayers::new(GameLayer::RoomShell, LayerMask::ALL),
        Transform::from_xyz(center_bevy.x, floor_y, center_bevy.z),
    ));

    // 3. 分层音乐厅/建筑照明样板（舞台聚光灯 + 吊顶灯阵 + 侧墙洗墙灯 + 天窗方向光）
    spawn_room_lighting(&mut commands, &loaded.pack, lo, hi, &stereo);

    // 4. 座位地标与 Mono / SBS 3D 玩家胶囊体双目相机树
    spawn_seat_markers_with_visibility(
        &mut commands,
        &mut assets.meshes,
        &mut assets.materials,
        &loaded.pack,
        !starting_in_baker,
    );
    spawn_player(&mut commands, &player, &stereo);
    active_world.source = ActiveSceneSource::RendererBundle(audio.bundle_generation);
    active_world.is_startup_room_pack = audio.is_startup_bundle;
    scene_init.0 = true;
}

fn draw_gizmos_system(
    mut gizmos: Gizmos,
    hud: Res<HudState>,
    active_world: Res<ActiveWorldKind>,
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
    if active_world.is_startup_room_pack {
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

    #[test]
    fn cli_parses_closed_loop_flags_and_validates_them() {
        // 默认值：不启用闭环，烘焙预设 fast。
        let def = parse_cli_args_from(Vec::<String>::new()).expect("空参数应成功");
        assert!(def.closed_loop.is_none());
        assert!(!def.export_only);
        assert!(def.paint_map.is_none());
        assert_eq!(def.bake_preset, BakePreset::Fast);

        // 全套闭环旗标。
        let p = parse_cli_args_from([
            "--import",
            "rooms/classroom2.glb",
            "--units",
            "m",
            "--up",
            "y-up",
            "--closed-loop",
            "out/loop-run",
            "--export-only",
            "--paint-map",
            r#"{"00_Floor":"Concrete","*":"Drywall"}"#,
            "--bake-preset",
            "full",
            "--no-audio",
        ])
        .expect("应成功解析闭环旗标");
        assert_eq!(p.import.as_deref(), Some(std::path::Path::new("rooms/classroom2.glb")));
        assert_eq!(p.units, Some(UnitScale::Metre));
        assert_eq!(p.up_axis, Some(SourceUpAxis::YUp));
        assert_eq!(p.closed_loop.as_deref(), Some(std::path::Path::new("out/loop-run")));
        assert!(p.export_only);
        assert_eq!(p.paint_map.as_deref(), Some(r#"{"00_Floor":"Concrete","*":"Drywall"}"#));
        assert_eq!(p.bake_preset, BakePreset::Full);
        assert!(p.no_audio);

        // 仅 --closed-loop：默认 fast，不带 export-only。
        let p2 = parse_cli_args_from(["--closed-loop", "out/a", "--import", "x.obj"]).unwrap();
        assert_eq!(p2.closed_loop.as_deref(), Some(std::path::Path::new("out/a")));
        assert!(!p2.export_only);
        assert!(p2.paint_map.is_none());
        assert_eq!(p2.bake_preset, BakePreset::Fast);
        // 显式 fast（大小写不敏感）+ --paint-map 文件路径形式原样保留（JSON 解析在闭环入口做）。
        let p3 = parse_cli_args_from([
            "--closed-loop",
            "d",
            "--bake-preset",
            "FAST",
            "--paint-map",
            "maps/hall.json",
        ])
        .unwrap();
        assert_eq!(p3.bake_preset, BakePreset::Fast);
        assert_eq!(p3.paint_map.as_deref(), Some("maps/hall.json"));

        // 校验失败路径。
        assert!(
            parse_cli_args_from(["--export-only"]).is_err(),
            "--export-only 必须配合 --closed-loop"
        );
        assert!(parse_cli_args_from(["--closed-loop"]).is_err(), "缺少目录参数");
        assert!(parse_cli_args_from(["--closed-loop", "d", "--bake-preset", "ultra"]).is_err());
        assert!(parse_cli_args_from(["--closed-loop", "d", "--bake-preset"]).is_err());
        assert!(parse_cli_args_from(["--closed-loop", "d", "--paint-map"]).is_err());

        // --help 文本列出全部新旗标。
        let help = cli_help_text();
        for flag in [
            "--closed-loop",
            "--export-only",
            "--paint-map",
            "--bake-preset",
            "--import",
            "--project",
        ] {
            assert!(help.contains(flag), "--help 应包含 {flag}:\n{help}");
        }
    }

    // ───────────── 工程装载事务：先整体校验、再应用（审查 02/03 · codex 复核） ─────────────

    use crate::acoustic_elements::{AcousticElement, MountMode};
    use crate::face_select::{AcousticPreset, FaceMaterial, FaceMaterialOverride};

    /// 生成 `n` 个四边形的平面网格（`2n` 个三角形，面积均 > 0）。
    fn plane_mesh(n: usize) -> (Vec<[f64; 3]>, Vec<[usize; 3]>) {
        let mut verts = Vec::with_capacity(n * 4);
        let mut tris = Vec::with_capacity(n * 2);
        for i in 0..n {
            let b = verts.len();
            let x = i as f64;
            verts.push([x, 0.0, 0.0]);
            verts.push([x + 1.0, 0.0, 0.0]);
            verts.push([x + 1.0, 1.0, 0.0]);
            verts.push([x, 1.0, 0.0]);
            tris.push([b, b + 1, b + 2]);
            tris.push([b, b + 2, b + 3]);
        }
        (verts, tris)
    }

    fn painter_with_mesh(quads: usize) -> FacePainterState {
        let mut painter = FacePainterState::default();
        let (verts, tris) = plane_mesh(quads);
        painter.load_mesh(verts, tris, &[], None);
        painter
    }

    fn carpet_override(triangles: Vec<u32>) -> FaceMaterialOverride {
        FaceMaterialOverride {
            triangles,
            material: FaceMaterial::from_preset(AcousticPreset::Carpet),
        }
    }

    fn wall_absorber() -> AcousticElement {
        let mut el =
            AcousticElement::absorber(MountMode::WallFlush, [1.0, 2.0, 1.2], [0.0, -1.0, 0.0]);
        el.id = "el_001".into();
        el.clamp_params();
        el
    }

    /// 回归：工程装载必须在改动**任何**状态之前完成面材质 + 构件的整体校验。
    ///
    /// 旧实现（main.rs 覆写失败只打警告；ui.rs 先改音频/构件再报告结果）会留下
    /// 「构件已恢复、面材质被丢弃 / 闭环仍跑完并写 ok」的半应用状态。
    #[test]
    fn startup_project_applies_only_after_full_validation() {
        // 1) 合法工程：面材质与构件一起生效，摘要计数正确
        let good = crate::project::test_project(vec![carpet_override(vec![0, 3])], vec![wall_absorber()]);
        let mut painter = painter_with_mesh(4); // 8 面
        let mut elements = AcousticElementState::default();
        let summary = apply_project_materials_and_elements(&good, &mut painter, &mut elements)
            .expect("合法工程必须通过校验并应用");
        assert_eq!(summary.face_override_groups, 1);
        assert_eq!(summary.face_overrides_painted, 2);
        assert_eq!(summary.acoustic_elements, 1);
        assert_eq!(summary.enabled_acoustic_elements, 1);
        assert_eq!(
            painter.material_of_tri(0),
            Some(&FaceMaterial::from_preset(AcousticPreset::Carpet))
        );
        assert_eq!(painter.material_of_tri(1), None, "未覆写的面应保持未分配");
        assert_eq!(elements.elements.len(), 1);
        assert_eq!(elements.elements[0].id, "el_001");

        // 2) 覆写合法但构件非法 ⇒ 整体拒绝：面材质一个都不许应用
        let mut bad_element = wall_absorber();
        bad_element.mount = MountMode::FloorStanding; // 吸声体不支持落地支架
        let mixed =
            crate::project::test_project(vec![carpet_override(vec![0, 1, 2, 4])], vec![bad_element]);
        let mut painter_b = painter_with_mesh(4);
        let mut elements_b = AcousticElementState::default();
        let err = apply_project_materials_and_elements(&mixed, &mut painter_b, &mut elements_b)
            .expect_err("非法构件必须阻止整体装载");
        assert!(err.contains("安装方式"), "{err}");
        assert!(painter_b.palette.is_empty(), "校验失败不得登记任何材质");
        assert!(
            painter_b.slots.iter().all(|s| s.is_none()),
            "构件校验失败时不得应用面材质"
        );
        assert!(elements_b.elements.is_empty(), "不得留下半应用的构件");

        // 3) 构件合法但覆写越界 ⇒ 同样整体拒绝：构件一个都不许应用
        let stale = crate::project::test_project(vec![carpet_override(vec![0, 99])], vec![wall_absorber()]);
        let mut painter_c = painter_with_mesh(4);
        let mut elements_c = AcousticElementState::default();
        let err = apply_project_materials_and_elements(&stale, &mut painter_c, &mut elements_c)
            .expect_err("越界覆写必须阻止整体装载");
        assert!(err.contains("超出当前网格范围"), "{err}");
        assert!(elements_c.elements.is_empty(), "覆写失败时构件也不得应用");
        assert!(painter_c.slots.iter().all(|s| s.is_none()));
    }

    /// 回归：校验必须针对**当前编辑网格**（无头导入顺序：房间 → 导入模型 → 工程覆写）。
    #[test]
    fn startup_project_validation_targets_current_imported_mesh() {
        let proj = crate::project::test_project(vec![carpet_override(vec![6, 7])], Vec::new());

        // 导入模型有 8 个面：索引 6/7 合法 → 正常应用
        let mut imported = painter_with_mesh(4);
        let mut elements = AcousticElementState::default();
        apply_project_materials_and_elements(&proj, &mut imported, &mut elements)
            .expect("导入网格上索引 6/7 应合法");
        assert!(imported.material_of_tri(7).is_some());

        // 退回房间 bundle 网格（只有 2 个面）：同一工程必须报错，绝不把覆写贴到别的面上
        let mut room_only = painter_with_mesh(1);
        let mut elements2 = AcousticElementState::default();
        let err = apply_project_materials_and_elements(&proj, &mut room_only, &mut elements2)
            .expect_err("网格变小后同一覆写必须被拒绝");
        assert!(err.contains("超出当前网格范围"), "{err}");
        assert!(room_only.slots.iter().all(|s| s.is_none()));
    }

    // ───────────── P0 事实隔离：Bevy States 状态机无头 App 回归 ─────────────

    #[derive(Resource, Default)]
    struct AudioSystemProbeCount(u32);

    #[derive(Resource, Default)]
    struct BakerSystemProbeCount(u32);

    fn probe_renderer_audio_system(mut count: ResMut<AudioSystemProbeCount>) {
        count.0 += 1;
    }

    fn probe_baker_system(mut count: ResMut<BakerSystemProbeCount>) {
        count.0 += 1;
    }

    /// P0 事实隔离回归：真实 Bevy `App` 执行 `Renderer → Baker → Renderer → Baker` 状态迁移，验证：
    /// 1. 在 `Baker` 中 Renderer 专属系统（`sync_audio_system` 探针）完全不调度执行；
    /// 2. `AudioBridge` 物理挂起（`is_audio_suspended() == true`, `session.is_none()`）；
    /// 3. `Baker` 工具重置为 `Navigate`，`SeatMarker` 隐藏，`StereoMode` 临时切为 `Mono`（MonoCamera 激活），
    ///    `PlayerBody` 强制退出坐姿切回 `RigidBody::Dynamic`；
    /// 4. 返回 `Renderer` 时：`FaceSelectionSurfaceOverlay` / `FaceQcOverlay` 被彻底销毁，
    ///    全部 Baker 工具开关强制 `false`，`StereoMode` 完整还原为 `SbsFull`，
    ///    且未烘焙的 Baker 导入模型绝不残留在 `Renderer` 3D 场景中（重建回确认 `.sabundle` 并给出提示条）。
    #[test]
    fn app_mode_transitions_isolate_baker_and_renderer_systems() {
        let pack_path =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("rooms/cr4_auditorium/room_pack.json");
        let loaded_room = LoadedRoom::load_pack(&pack_path).expect("加载 CR4 房间包");
        let audio_bridge =
            AudioBridge::start_for_mode(&loaded_room, None, None, None, None, -1.0, true, false);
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
            workspace_mode: AppMode::Renderer,
            baker_tool: BakerTool::Navigate,
            baker_tab: BakerTab::Import,
        };
        let player_state = PlayerState::from_pack(loaded_room.pack.clone())
            .with_bundle(loaded_room.bundle.clone());
        let mut stereo_cfg = StereoConfig::default();
        stereo_cfg.mode = StereoMode::SbsFull;

        let mut app = App::new();
        app.add_plugins(bevy::state::app::StatesPlugin)
            .insert_resource(ClearColor(RENDERER_CLEAR_COLOR))
            .insert_resource(StartupRoom(loaded_room))
            .insert_resource(SceneInitialized(true))
            .insert_resource(ActiveWorldKind::default())
            .insert_resource(player_state)
            .insert_resource(stereo_cfg)
            .insert_non_send(audio_bridge)
            .insert_resource(hud_state)
            .insert_resource(AssemblyEditorState::default())
            .insert_resource(PreflightOverlay::default())
            .insert_resource(FacePainterState::default())
            .insert_resource(RoomImportState::default())
            .insert_resource(AcousticElementState::default())
            .insert_resource(BakerSidecar::default())
            .insert_resource(Assets::<Mesh>::default())
            .insert_resource(Assets::<Image>::default())
            .insert_resource(Assets::<StandardMaterial>::default())
            .insert_resource(AudioSystemProbeCount::default())
            .insert_resource(BakerSystemProbeCount::default())
            .insert_state(AppMode::Renderer)
            .add_systems(OnExit(AppMode::Renderer), on_exit_renderer_system)
            .add_systems(OnEnter(AppMode::Baker), on_enter_baker_system)
            .add_systems(OnExit(AppMode::Baker), on_exit_baker_system)
            .add_systems(OnEnter(AppMode::Renderer), on_enter_renderer_system)
            .add_systems(
                Update,
                probe_renderer_audio_system.run_if(in_state(AppMode::Renderer)),
            )
            .add_systems(
                Update,
                (probe_baker_system, sync_imported_room_scene_system)
                    .run_if(in_state(AppMode::Baker)),
            );

        // 生成核心实体：座位地标、音箱道具、玩家胶囊体（初始坐姿 Kinematic + 特定 Renderer 位姿）、三台相机、构件视觉、初始房间壳体
        let seat_e = app
            .world_mut()
            .spawn((SeatMarker, Visibility::Inherited))
            .id();
        let speaker_e = app
            .world_mut()
            .spawn((SpeakerPropRoot, Visibility::Inherited))
            .id();
        let elem_e = app
            .world_mut()
            .spawn((AcousticElementVisual, Visibility::Hidden))
            .id();
        let saved_renderer_body = Vec3::new(1.25, 1.65, -3.5);
        let body_e = app
            .world_mut()
            .spawn((
                PlayerBody,
                Transform::from_translation(saved_renderer_body),
                LinearVelocity::ZERO,
                RigidBody::Kinematic,
                GravityScale(1.0),
            ))
            .id();
        let cam_e = app
            .world_mut()
            .spawn((PlayerCamera, Transform::from_xyz(0.0, 0.325, 0.0)))
            .id();
        {
            let mut p = app.world_mut().resource_mut::<PlayerState>();
            p.yaw_rad = 1.23;
            p.pitch_rad = -0.18;
            p.seated_idx = Some(0);
        }
        let mono_cam = app
            .world_mut()
            .spawn((
                MonoCamera,
                Camera {
                    is_active: false,
                    ..default()
                },
            ))
            .id();
        let left_cam = app
            .world_mut()
            .spawn((
                LeftEyeCamera,
                Camera {
                    is_active: true,
                    ..default()
                },
            ))
            .id();
        let right_cam = app
            .world_mut()
            .spawn((
                RightEyeCamera,
                Camera {
                    is_active: true,
                    ..default()
                },
            ))
            .id();
        app.world_mut()
            .spawn((Name::new("InitialRoomShell"), RoomShellVisual));
        app.world_mut()
            .spawn((Name::new("InitialRoomPhysics"), RoomShellPhysics));
        app.world_mut()
            .spawn((Name::new("InitialRoomLight"), RoomShellLight));

        // ── 阶段 1：Renderer 初始态 ──
        app.update();
        assert_eq!(*app.world().resource::<State<AppMode>>().get(), AppMode::Renderer);
        assert_eq!(app.world().resource::<AudioSystemProbeCount>().0, 1);
        assert_eq!(app.world().resource::<BakerSystemProbeCount>().0, 0);
        assert!(!app.world().non_send::<AudioBridge>().is_audio_suspended());
        assert_eq!(app.world().resource::<StereoConfig>().mode, StereoMode::SbsFull);
        assert_eq!(
            *app.world().entity(seat_e).get::<Visibility>().unwrap(),
            Visibility::Inherited
        );
        assert_eq!(
            *app.world().entity(speaker_e).get::<Visibility>().unwrap(),
            Visibility::Inherited
        );

        // ── 阶段 2：Renderer → Baker（尚未导入模型 → 空白画布 BakerEmpty + 棚拍灰背景 + 创造模式自由飞行）──
        app.world_mut()
            .resource_mut::<NextState<AppMode>>()
            .set(AppMode::Baker);
        app.update();
        app.update();

        assert_eq!(*app.world().resource::<State<AppMode>>().get(), AppMode::Baker);
        assert_eq!(app.world().resource::<HudState>().workspace_mode, AppMode::Baker);
        assert_eq!(app.world().resource::<HudState>().baker_tool, BakerTool::Navigate);
        assert_eq!(
            app.world().resource::<ActiveWorldKind>().source,
            ActiveSceneSource::BakerEmpty,
            "未导入模型进入 Baker 必须切入纯净空白画布 BakerEmpty"
        );
        assert_eq!(
            app.world().resource::<ClearColor>().0,
            BAKER_EMPTY_CLEAR_COLOR,
            "Baker 空白画布必须使用中性棚拍灰 ClearColor"
        );
        assert_eq!(
            app.world_mut()
                .query_filtered::<Entity, With<RoomShellVisual>>()
                .iter(app.world())
                .count(),
            0,
            "BakerEmpty 必须销毁所有 Renderer 房间壳体"
        );
        assert_eq!(
            app.world_mut()
                .query_filtered::<Entity, With<RoomShellPhysics>>()
                .iter(app.world())
                .count(),
            0,
            "BakerEmpty 必须销毁所有 Renderer 物理碰撞体"
        );
        assert_eq!(
            app.world_mut()
                .query_filtered::<Entity, With<RoomShellLight>>()
                .iter(app.world())
                .count(),
            0,
            "BakerEmpty 必须销毁所有 Renderer 灯光"
        );
        // Renderer 的 sync_audio_system 探针在 Baker 期间绝对不得再运行
        let audio_ticks_after_baker = app.world().resource::<AudioSystemProbeCount>().0;
        assert_eq!(
            audio_ticks_after_baker, 1,
            "进入 Baker 后 Renderer 专属音频系统不得再调度"
        );
        assert!(
            app.world().resource::<BakerSystemProbeCount>().0 >= 2,
            "进入 Baker 后 Baker 专属系统应正常调度"
        );
        // AudioBridge 已硬挂起
        {
            let audio = app.world().non_send::<AudioBridge>();
            assert!(audio.is_audio_suspended(), "Baker 期间音频必须硬挂起");
            assert!(audio.session.is_none());
        }
        // 座位/音箱/构件在 BakerEmpty 下全部隐藏；Stereo 临时切为 Mono；玩家处于无重力自由飞行 (Kinematic + GravityScale 0)
        assert_eq!(
            *app.world().entity(seat_e).get::<Visibility>().unwrap(),
            Visibility::Hidden,
            "Baker 下必须隐藏 SeatMarker"
        );
        assert_eq!(
            *app.world().entity(speaker_e).get::<Visibility>().unwrap(),
            Visibility::Hidden,
            "BakerEmpty 下必须隐藏 Renderer 音箱视觉"
        );
        assert_eq!(
            *app.world().entity(elem_e).get::<Visibility>().unwrap(),
            Visibility::Hidden,
            "BakerEmpty 下未导入模型时隐藏构件"
        );
        assert_eq!(app.world().resource::<StereoConfig>().mode, StereoMode::Mono);
        assert_eq!(
            app.world().resource::<ActiveWorldKind>().saved_stereo_mode,
            Some(StereoMode::SbsFull)
        );
        assert!(app.world().entity(mono_cam).get::<Camera>().unwrap().is_active);
        assert!(!app.world().entity(left_cam).get::<Camera>().unwrap().is_active);
        assert!(!app.world().entity(right_cam).get::<Camera>().unwrap().is_active);
        assert_eq!(app.world().resource::<PlayerState>().seated_idx, None);
        assert_eq!(
            *app.world().entity(body_e).get::<RigidBody>().unwrap(),
            RigidBody::Kinematic,
            "Baker 必须以 RigidBody::Kinematic 自由穿墙飞行"
        );
        assert_eq!(
            *app.world().entity(body_e).get::<GravityScale>().unwrap(),
            GravityScale(0.0),
            "Baker 必须禁用重力"
        );
        // 模拟在 Baker 中自由穿墙飞到很远的地方
        app.world_mut()
            .entity_mut(body_e)
            .get_mut::<Transform>()
            .unwrap()
            .translation = Vec3::new(99.0, 42.0, -77.0);
        {
            let mut p = app.world_mut().resource_mut::<PlayerState>();
            p.yaw_rad = -2.5;
            p.pitch_rad = 1.1;
        }
        // Baker 工具初始干净
        assert!(!app.world().resource::<AssemblyEditorState>().enabled);
        assert!(!app.world().resource::<FacePainterState>().enabled);
        assert!(!app.world().resource::<AcousticElementState>().armed);

        // 模拟用户在 Baker 中：开启所有工具、生成选区与伪彩覆盖实体，并导入一个未烘焙的 2×2×2 OBJ 房间
        let tmp_dir = std::env::temp_dir().join(format!(
            "rart_ar_mode_iso_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let obj_path = tmp_dir.join("unbaked_box.obj");
        std::fs::write(
            &obj_path,
            "v -1 -1 0\nv 1 -1 0\nv 1 1 0\nv -1 1 0\nv -1 -1 2\nv 1 -1 2\nv 1 1 2\nv -1 1 2\n\
             f 1 3 2\nf 1 4 3\nf 5 6 7\nf 5 7 8\nf 1 2 6\nf 1 6 5\nf 2 3 7\nf 2 7 6\n\
             f 3 4 8\nf 3 8 7\nf 4 1 5\nf 4 5 8\n",
        )
        .unwrap();
        {
            let mut overlay = PreflightOverlay::default();
            let mut import = app.world_mut().resource_mut::<RoomImportState>();
            import.path_input = obj_path.to_string_lossy().into_owned();
            import.import(&mut overlay).expect("导入未烘焙 OBJ 应成功");
            *app.world_mut().resource_mut::<PreflightOverlay>() = overlay;
        }
        app.world_mut().spawn(FaceSelectionSurfaceOverlay);
        app.world_mut().spawn(FaceQcOverlay);
        app.world_mut().resource_mut::<AssemblyEditorState>().enabled = true;
        app.world_mut()
            .resource_mut::<AssemblyEditorState>()
            .surface_snap_armed = true;
        app.world_mut().resource_mut::<FacePainterState>().enabled = true;
        app.world_mut().resource_mut::<FacePainterState>().qc_view = true;
        app.world_mut().resource_mut::<AcousticElementState>().armed = true;
        app.world_mut().resource_mut::<PreflightOverlay>().visible = true;

        // Baker 内跑一帧：sync_imported_room_scene_system 将 3D 世界切换到 BakerImported(1)
        app.update();
        assert_eq!(
            app.world().resource::<ActiveWorldKind>().source,
            ActiveSceneSource::BakerImported(1),
            "Baker 导入后 3D 世界应切换为 BakerImported(1)"
        );
        assert_eq!(
            *app.world().entity(speaker_e).get::<Visibility>().unwrap(),
            Visibility::Hidden,
            "导入未烘焙模型后，未经显式适配前必须继续隐藏 Renderer 音箱视觉，杜绝 CR4 音箱泄漏"
        );
        assert_eq!(
            *app.world().entity(elem_e).get::<Visibility>().unwrap(),
            Visibility::Inherited,
            "导入模型后 Baker 声学构件视觉应恢复可见"
        );
        let has_imported_visual = app
            .world_mut()
            .query_filtered::<&Name, With<RoomShellVisual>>()
            .iter(app.world())
            .any(|n| n.as_str().starts_with("ImportedRoom_"));
        assert!(has_imported_visual, "Baker 场景中应出现 ImportedRoom_* 网格");
        // 模拟用户在 Baker 导入模型内显式开启并适配了音箱预览
        app.world_mut()
            .non_send_mut::<AudioBridge>()
            .preview_fit_rigs_for_imported_bbox([0.0, 0.0, 0.0], [4.0, 4.0, 3.0]);
        app.world_mut()
            .resource_mut::<AssemblyEditorState>()
            .baker_rigs_ready_for_rev = Some(1);
        // Renderer 探针仍然零增长
        assert_eq!(app.world().resource::<AudioSystemProbeCount>().0, 1);

        // ── 阶段 3：Baker → Renderer（未烘焙直接切回 Renderer）──
        app.world_mut()
            .resource_mut::<NextState<AppMode>>()
            .set(AppMode::Renderer);
        app.update();

        assert_eq!(*app.world().resource::<State<AppMode>>().get(), AppMode::Renderer);
        assert_eq!(app.world().resource::<HudState>().workspace_mode, AppMode::Renderer);
        assert_eq!(
            app.world().resource::<ClearColor>().0,
            RENDERER_CLEAR_COLOR,
            "返回 Renderer 必须恢复深色 ClearColor"
        );
        // 离开 Renderer 时保存的玩家位姿与重力物理必须完整还原（不受 Baker 自由穿墙飞行影响）
        assert_eq!(
            app.world().entity(body_e).get::<Transform>().unwrap().translation,
            saved_renderer_body,
            "返回 Renderer 必须精确恢复离开前的玩家坐标"
        );
        assert!(
            (app.world().entity(cam_e).get::<Transform>().unwrap().translation.y - 0.325).abs()
                < 1e-5
        );
        assert!(
            (app.world().resource::<PlayerState>().yaw_rad - 1.23).abs() < 1e-5
                && (app.world().resource::<PlayerState>().pitch_rad - (-0.18)).abs() < 1e-5,
            "返回 Renderer 必须恢复离开前的 yaw/pitch"
        );
        assert_eq!(
            *app.world().entity(body_e).get::<GravityScale>().unwrap(),
            GravityScale(1.0),
            "返回 Renderer 必须恢复正常重力"
        );
        assert_eq!(
            *app.world().entity(speaker_e).get::<Visibility>().unwrap(),
            Visibility::Inherited,
            "返回 Renderer 必须恢复音箱视觉可见"
        );
        // Renderer 音频系统恢复运行，Baker 系统停止运行
        assert_eq!(
            app.world().resource::<AudioSystemProbeCount>().0,
            2,
            "返回 Renderer 后 Renderer 专属系统应恢复运行"
        );
        let baker_ticks_after_renderer = app.world().resource::<BakerSystemProbeCount>().0;
        app.update();
        assert_eq!(
            app.world().resource::<BakerSystemProbeCount>().0,
            baker_ticks_after_renderer,
            "在 Renderer 中 Baker 专属系统绝不能运行"
        );
        assert_eq!(app.world().resource::<AudioSystemProbeCount>().0, 3);

        // Baker 覆盖网格必须被彻底销毁
        let sel_overlay_cnt = app
            .world_mut()
            .query_filtered::<Entity, With<FaceSelectionSurfaceOverlay>>()
            .iter(app.world())
            .count();
        let qc_overlay_cnt = app
            .world_mut()
            .query_filtered::<Entity, With<FaceQcOverlay>>()
            .iter(app.world())
            .count();
        assert_eq!(sel_overlay_cnt, 0, "退出 Baker 后 FaceSelectionSurfaceOverlay 必须销毁");
        assert_eq!(qc_overlay_cnt, 0, "退出 Baker 后 FaceQcOverlay 必须销毁");

        // 全部 Baker 编辑开关强制 false（且 Baker 音箱预览就绪标记必须清空，防止重进 Baker 时串入 Renderer 音箱）
        assert!(!app.world().resource::<AssemblyEditorState>().enabled);
        assert!(!app.world().resource::<AssemblyEditorState>().surface_snap_armed);
        assert_eq!(
            app.world()
                .resource::<AssemblyEditorState>()
                .baker_rigs_ready_for_rev,
            None,
            "退出 Baker 时必须清空 baker_rigs_ready_for_rev"
        );
        assert!(!app.world().resource::<FacePainterState>().enabled);
        assert!(!app.world().resource::<FacePainterState>().qc_view);
        assert!(!app.world().resource::<AcousticElementState>().armed);
        assert!(!app.world().resource::<PreflightOverlay>().visible);

        // StereoMode 必须还原为进入 Baker 前的 SbsFull
        assert_eq!(
            app.world().resource::<StereoConfig>().mode,
            StereoMode::SbsFull,
            "返回 Renderer 必须恢复原 StereoMode"
        );
        // 音频挂起解除
        assert!(!app.world().non_send::<AudioBridge>().is_audio_suspended());
        // 座位地标重新显示，Baker 声学构件道具隐藏
        assert_eq!(
            *app.world().entity(seat_e).get::<Visibility>().unwrap(),
            Visibility::Inherited
        );
        assert_eq!(
            *app.world().entity(elem_e).get::<Visibility>().unwrap(),
            Visibility::Hidden
        );

        // 3D 世界真源保证：未烘焙的 ImportedRoom_* 绝不能残留在 Renderer 中，必须重建回确认 .sabundle！
        assert_eq!(
            app.world().resource::<ActiveWorldKind>().source,
            ActiveSceneSource::RendererBundle(1),
            "返回 Renderer 必须把 3D 场景重建回当前确认的 .sabundle"
        );
        assert!(
            app.world().resource::<ActiveWorldKind>().renderer_notice.is_some(),
            "带未烘焙导入切回 Renderer 必须显示提示横幅"
        );
        let imported_leaked = app
            .world_mut()
            .query_filtered::<&Name, With<RoomShellVisual>>()
            .iter(app.world())
            .any(|n| n.as_str().starts_with("ImportedRoom_"));
        assert!(!imported_leaked, "未烘焙的 Baker 导入几何绝不能残留在 Renderer 中");
        let confirmed_present = app
            .world_mut()
            .query_filtered::<&Name, With<RoomShellVisual>>()
            .iter(app.world())
            .any(|n| n.as_str().starts_with("AcousticMat_") || n.as_str() == "RoomVisualGlb");
        assert!(confirmed_present, "Renderer 必须重建出确认 .sabundle 的 3D 几何");

        // ── 阶段 4：再次切回 Baker，未烘焙的 Baker 导入房间必须无损恢复 ──
        app.world_mut()
            .resource_mut::<NextState<AppMode>>()
            .set(AppMode::Baker);
        app.update();
        assert_eq!(
            app.world().resource::<ActiveWorldKind>().source,
            ActiveSceneSource::BakerImported(1),
            "再次进入 Baker 必须自动恢复未烘焙的导入房间"
        );
        let imported_restored = app
            .world_mut()
            .query_filtered::<&Name, With<RoomShellVisual>>()
            .iter(app.world())
            .any(|n| n.as_str().starts_with("ImportedRoom_"));
        assert!(imported_restored, "再次进入 Baker 应重新渲染 ImportedRoom_*");
        assert_eq!(
            app.world()
                .resource::<AssemblyEditorState>()
                .baker_rigs_ready_for_rev,
            None,
            "再次进入 Baker 时不应保留陈旧的音箱预览就绪标记"
        );
        assert_eq!(
            *app.world().entity(speaker_e).get::<Visibility>().unwrap(),
            Visibility::Hidden,
            "重进 Baker 且未重新适配音箱前必须保持音箱隐藏，杜绝 Renderer 音箱回流"
        );

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    /// [BLOCKER #1] `--import` 直接以 `AppMode::Baker` 启动并走真实 `Startup` + `Update` 调度：
    /// 必须**零 CR4 重叠**（仅存在 `ImportedRoom_*` 可视网格与 `ImportedRoomCollider`/`ImportedSafetyFloor`），
    /// 全部 `SeatMarker` 为 `Visibility::Hidden`，`MonoCamera` 激活，且玩家出生在导入房间包围盒内部。
    #[test]
    fn baker_import_startup_spawns_only_imported_world_without_cr4_overlap() {
        let pack_path =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("rooms/cr4_auditorium/room_pack.json");
        let loaded_room = LoadedRoom::load_pack(&pack_path).expect("加载 CR4 房间包");
        let audio_bridge =
            AudioBridge::start_for_mode(&loaded_room, None, None, None, None, -1.0, false, true);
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
            workspace_mode: AppMode::Baker,
            baker_tool: BakerTool::Navigate,
            baker_tab: BakerTab::Import,
        };
        let player_state = PlayerState::from_pack(loaded_room.pack.clone())
            .with_bundle(loaded_room.bundle.clone());
        let mut stereo_cfg = StereoConfig::default();
        stereo_cfg.mode = StereoMode::SbsFull;

        let tmp_dir = std::env::temp_dir().join(format!(
            "rart_ar_baker_boot_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let obj_path = tmp_dir.join("hole_boot.obj");
        std::fs::write(
            &obj_path,
            "v -1 -1 0\nv 1 -1 0\nv 1 1 0\nv -1 1 0\nv -1 -1 2\nv 1 -1 2\nv 1 1 2\nv -1 1 2\n\
             f 1 3 2\nf 1 4 3\nf 5 6 7\nf 5 7 8\nf 1 2 6\nf 1 6 5\nf 2 3 7\nf 2 7 6\n\
             f 3 4 8\nf 3 8 7\nf 4 1 5\nf 4 5 8\n",
        )
        .unwrap();

        let mut import_state = RoomImportState::default();
        let mut preflight_overlay = PreflightOverlay::default();
        import_state.path_input = obj_path.to_string_lossy().into_owned();
        import_state
            .import(&mut preflight_overlay)
            .expect("导入启动模型应成功");

        let mut app = App::new();
        app.add_plugins(bevy::state::app::StatesPlugin)
            .insert_resource(StartupRoom(loaded_room))
            .insert_resource(SceneInitialized::default())
            .insert_resource(ActiveWorldKind::default())
            .insert_resource(player_state)
            .insert_resource(stereo_cfg)
            .insert_non_send(audio_bridge)
            .insert_resource(hud_state)
            .insert_resource(AssemblyEditorState::default())
            .insert_resource(preflight_overlay)
            .insert_resource(FacePainterState::default())
            .insert_resource(import_state)
            .insert_resource(AcousticElementState::default())
            .insert_resource(BakerSidecar::default())
            .insert_resource(Assets::<Mesh>::default())
            .insert_resource(Assets::<Image>::default())
            .insert_resource(Assets::<StandardMaterial>::default())
            .insert_state(AppMode::Baker)
            .add_systems(Startup, setup_scene_system)
            .add_systems(OnEnter(AppMode::Baker), on_enter_baker_system)
            .add_systems(OnExit(AppMode::Baker), on_exit_baker_system)
            .add_systems(OnEnter(AppMode::Renderer), on_enter_renderer_system)
            .add_systems(
                Update,
                sync_imported_room_scene_system.run_if(in_state(AppMode::Baker)),
            );

        // 跑两帧：首帧执行 StateTransition + Startup + Update，次帧验证稳态无重复生成
        app.update();
        app.update();

        assert!(app.world().resource::<SceneInitialized>().0);
        assert_eq!(
            app.world().resource::<ActiveWorldKind>().source,
            ActiveSceneSource::BakerImported(1)
        );
        assert!(app.world().non_send::<AudioBridge>().session.is_none());
        assert!(app.world().non_send::<AudioBridge>().is_audio_suspended());

        // 1. 零 CR4 视觉/物理重叠：所有 RoomShellVisual 必须来自 ImportedRoom_*
        let visual_names: Vec<String> = app
            .world_mut()
            .query_filtered::<&Name, With<RoomShellVisual>>()
            .iter(app.world())
            .map(|n| n.as_str().to_string())
            .collect();
        assert!(!visual_names.is_empty(), "应生成导入房间的可视网格");
        assert!(
            visual_names.iter().all(|n| n.starts_with("ImportedRoom_")),
            "不得残留任何 CR4 视觉网格，实得: {visual_names:?}"
        );

        let physics_names: Vec<String> = app
            .world_mut()
            .query_filtered::<&Name, With<RoomShellPhysics>>()
            .iter(app.world())
            .map(|n| n.as_str().to_string())
            .collect();
        assert_eq!(
            physics_names.len(),
            2,
            "物理壳体应仅有 1 个导入碰撞体 + 1 个安全地面，实得: {physics_names:?}"
        );
        assert!(
            physics_names
                .iter()
                .all(|n| n == "ImportedRoomCollider" || n == "ImportedSafetyFloor"),
            "不得残留 CR4 物理碰撞体，实得: {physics_names:?}"
        );

        // 2. 所有 SeatMarker 必须为 Visibility::Hidden
        let seat_vis: Vec<Visibility> = app
            .world_mut()
            .query_filtered::<&Visibility, With<SeatMarker>>()
            .iter(app.world())
            .copied()
            .collect();
        assert!(!seat_vis.is_empty(), "应生成隐藏的 SeatMarker 以便后续返回 CR4 时恢复");
        assert!(
            seat_vis.iter().all(|v| *v == Visibility::Hidden),
            "Baker 启动时所有 SeatMarker 必须为 Hidden，实得: {seat_vis:?}"
        );

        // 3. StereoMode 已强制 Mono 且保存了原 SbsFull，MonoCamera 激活
        assert_eq!(app.world().resource::<StereoConfig>().mode, StereoMode::Mono);
        assert_eq!(
            app.world().resource::<ActiveWorldKind>().saved_stereo_mode,
            Some(StereoMode::SbsFull)
        );
        let mono_active = app
            .world_mut()
            .query_filtered::<&Camera, With<MonoCamera>>()
            .iter(app.world())
            .all(|c| c.is_active);
        assert!(mono_active, "Baker 启动时 MonoCamera 必须激活");

        // 4. 玩家必须以 Dynamic 出生在导入房间 2×2×2 m 包围盒内且眼高低于天花板
        let player = app.world().resource::<PlayerState>();
        assert_eq!(player.seated_idx, None);
        assert!(
            player.eye_pos_rart[0] >= -1.0 && player.eye_pos_rart[0] <= 1.0
                && player.eye_pos_rart[1] >= -1.0 && player.eye_pos_rart[1] <= 1.0
                && player.eye_pos_rart[2] > 0.0 && player.eye_pos_rart[2] < 2.0,
            "玩家眼睛 {:?} 必须严格位于导入房间 [-1,1]×[-1,1]×(0,2) 内",
            player.eye_pos_rart
        );
        let body_rbs: Vec<RigidBody> = app
            .world_mut()
            .query_filtered::<&RigidBody, With<PlayerBody>>()
            .iter(app.world())
            .copied()
            .collect();
        assert_eq!(body_rbs, vec![RigidBody::Kinematic]);
        let body_gravs: Vec<GravityScale> = app
            .world_mut()
            .query_filtered::<&GravityScale, With<PlayerBody>>()
            .iter(app.world())
            .copied()
            .collect();
        assert_eq!(body_gravs, vec![GravityScale(0.0)]);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn cli_parses_bakes_dir_and_media_dir_flags() {
        let parsed = parse_cli_args_from([
            "--bakes-dir",
            "E:\\bakes\\session_1",
            "--media-dir",
            "E:\\music\\dry_flac",
        ])
        .expect("应成功解析 --bakes-dir 与 --media-dir");
        assert_eq!(
            parsed.bakes_dir.as_deref(),
            Some(std::path::Path::new("E:\\bakes\\session_1"))
        );
        assert_eq!(
            parsed.media_dir.as_deref(),
            Some(std::path::Path::new("E:\\music\\dry_flac"))
        );
        assert!(parse_cli_args_from(["--bakes-dir"]).is_err());
        assert!(parse_cli_args_from(["--media-dir"]).is_err());
        let help = cli_help_text();
        assert!(help.contains("--bakes-dir"), "--help 应列出 --bakes-dir");
        assert!(help.contains("--media-dir"), "--help 应列出 --media-dir");
    }
}
