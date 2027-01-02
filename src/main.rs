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
use bevy::mesh::{Indices, PrimitiveTopology};
use bevy::prelude::*;
use bevy::render::render_resource::BlendState;
use bevy_egui::{EguiGlobalSettings, EguiPlugin, EguiPrimaryContextPass, PrimaryEguiContext};

use crate::audio::{sync_audio_system, AudioBridge, StartupTrackerSpec};
use crate::acoustic_elements::{
    acoustic_element_placement_system, sync_acoustic_elements_system, AcousticElementState,
};
use crate::baker_sidecar::{baker_sidecar_system, BakePreset, BakerSidecar};
use crate::constraints::GameLayer;
use crate::coords::rart_to_bevy_vec3;
use crate::editor::{
    assembly_gizmo_ui_system, assembly_picking_system, draw_assembly_gizmos_system,
    AssemblyEditorState,
};
use crate::face_select::{
    face_select_input_system, face_selection_overlay_system, sync_face_qc_view_system,
    FacePainterState,
};
use crate::import::{
    draw_preflight_overlay_system, init_preflight_from_room, sync_imported_room_scene_system,
    PreflightOverlay, RoomImportState, RoomShellPhysics, RoomShellVisual, SourceUpAxis, UnitScale,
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
               [--hrtf <x.sahrf>] [--audio <dry.flac|wav>] [--speaker <dir|csv|omni>]\n\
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
                    face_painter.load_mesh(
                        model.positions.clone(),
                        model.triangles_usize(),
                        &model.tri_material_ids(),
                        Some(model.preflight.clone()),
                    );
                    // 与 UI 导入处理器保持一致：把导入模型的分组写入 L1 列表，供画师批量赋值 /
                    // 无头 `--closed-loop` 导出使用（此前 CLI 路径只 load_mesh 不 set_groups）。
                    face_painter.set_groups(model.face_group_stats());
                }
            }
            Err(e) => eprintln!("[rart-ar] 导入模型失败: {e}"),
        }
    }
    let mut element_state = AcousticElementState::default();
    let baker_sidecar = BakerSidecar::default();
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

    App::new()
        .insert_resource(ClearColor(Color::srgb(0.04, 0.04, 0.05)))
        .insert_resource(StartupRoom(loaded_room))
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
                // Phase 3C：预检叠加 / 面选择输入与高亮 / 伪彩 QC / 声学构件 / 烘焙侧车
                draw_preflight_overlay_system.after(draw_assembly_gizmos_system),
                sync_imported_room_scene_system.after(draw_preflight_overlay_system),
                face_select_input_system.after(player_move_and_seat_system),
                acoustic_element_placement_system.after(face_select_input_system),
                face_selection_overlay_system.after(acoustic_element_placement_system),
                sync_face_qc_view_system.after(face_selection_overlay_system),
                sync_acoustic_elements_system.after(sync_face_qc_view_system),
                baker_sidecar_system.after(sync_audio_system),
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

            let mat = mat_lib.get_or_build(&part.material_name, &mut images, &mut materials);
            commands.spawn((
                Name::new(format!("AcousticMat_{}", part.material_name)),
                RoomShellVisual,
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
}
