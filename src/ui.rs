//! `bevy_egui` 极简 HUD 控制台与座位交互提示（`PLAN25 Phase 1`）。

use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::Arc;

use avian3d::prelude::*;
use bevy::ecs::system::SystemParam;
use bevy::prelude::*;
use bevy_egui::{egui, EguiContexts};
use rart_spatial::{CalibrationStatus, PitchAxisCalibrationStatus, MAX_LIVE_SOURCES};

use crate::audio::{AudioBridge, AudioInputSource, HeadTrackerMode};
use crate::acoustic_elements::{
    AbGroup, AcousticElementState, ElementKind,
};
use crate::baker_sidecar::{BakePreset, BakerSidecar, RendererBundleSwitch};
use crate::constraints::{constrain_rig_to_room, GameLayer};
use crate::coords::bevy_to_rart_vec3;
use crate::editor::{mirror_selected_partner, AssemblyEditorState, EditorGizmoMode};
use crate::face_select::{
    alpha_to_heatmap_rgb, AcousticPreset, AlphaHeatmapBand, FaceListFilter, FaceListSort,
    FaceMaterial, FacePainterState, MaterialsPanelTab, SelectionMode, SelectionOp,
    SurfaceNormalClass, BAND_HZ, UNASSIGNED_MAGENTA,
};
use crate::import::{
    write_obj_file, PreflightOverlay, RoomImportState, SourceUpAxis, UnitScale,
};
use crate::player::PlayerState;
use crate::project::RartProject;
use crate::rigs::{
    cabinet_extents_m, evaluate_rig_kinematics, min_wall_arm_length, yaw_tilt_deg_from_aim_rart,
    MountAssembly, CEILING_DROP_MAX_M, CEILING_DROP_MIN_M, CEILING_TILT_MAX_DEG,
    CEILING_TILT_MIN_DEG, FLOOR_STAND_BASE_RADIUS_MAX_M, FLOOR_STAND_BASE_RADIUS_MIN_M,
    FLOOR_STAND_HEIGHT_MAX_M, FLOOR_STAND_HEIGHT_MIN_M, FLOOR_STAND_TILT_MAX_DEG,
    FLOOR_STAND_TILT_MIN_DEG, WALL_ARM_MAX_M, WALL_PAN_MAX_DEG, WALL_PAN_MIN_DEG,
    WALL_TILT_MAX_DEG, WALL_TILT_MIN_DEG,
};
use crate::speakers::SpeakerRole;
use crate::stereo::{QualityPreset, StereoConfig, StereoMode};
use crate::StartupRoom;

/// 跨平台系统 CJK 字体候选路径（免仓库内嵌大字体文件，按优先级回退）。
const SYSTEM_CJK_FONT_CANDIDATES: &[&str] = &[
    // 项目本地可选覆盖
    "assets/cjk.ttf",
    "assets/cjk.otf",
    // macOS 原生中文字体
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/STHeiti Light.ttc",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    // Windows 原生中文字体
    "C:\\Windows\\Fonts\\msyh.ttc",
    "C:\\Windows\\Fonts\\simhei.ttf",
    "C:\\Windows\\Fonts\\simsun.ttc",
    // Linux 常见 Noto / 文泉驿 CJK 字体
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansSC-Regular.otf",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
];

fn load_system_cjk_font_bytes() -> Option<(&'static str, Vec<u8>)> {
    for &path in SYSTEM_CJK_FONT_CANDIDATES {
        if Path::new(path).exists() {
            if let Ok(bytes) = std::fs::read(path) {
                if !bytes.is_empty() {
                    return Some((path, bytes));
                }
            }
        }
    }
    None
}

fn install_cjk_fonts(ctx: &egui::Context) {
    let Some((path, bytes)) = load_system_cjk_font_bytes() else {
        eprintln!("[rart-ar ui] 未找到系统 CJK 字体，中文可能显示为方块");
        return;
    };
    let mut fonts = egui::FontDefinitions::default();
    fonts.font_data.insert(
        "system_cjk".to_owned(),
        Arc::new(egui::FontData::from_owned(bytes)),
    );
    // 作为回退字体追加到 Proportional 和 Monospace（拉丁字符继续保持默认清晰度，中文无缝回退到系统 CJK）
    if let Some(fam) = fonts.families.get_mut(&egui::FontFamily::Proportional) {
        fam.push("system_cjk".to_owned());
    }
    if let Some(fam) = fonts.families.get_mut(&egui::FontFamily::Monospace) {
        fam.push("system_cjk".to_owned());
    }
    ctx.set_fonts(fonts);
    eprintln!("[rart-ar ui] 已加载中文字体: {path}");
}

/// HUD 界面语言（默认全英文，可在面板顶部一键切换中/英文）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum UiLang {
    #[default]
    En,
    Zh,
}

impl UiLang {
    #[inline]
    pub fn is_zh(self) -> bool {
        matches!(self, Self::Zh)
    }
}

/// 顶层 Bevy 应用状态：**实时渲染**（`Renderer`）↔ **离线场景构建与烘焙**（`Baker`）。
///
/// 两个模式由 Bevy `States` 调度层严格隔离：
/// - `AppMode::Baker`：实时音频引擎硬挂起（`session = None`，0 CPU / 0 设备句柄），自由漫游，
///   全窗 Mono 视角，仅运行 Baker 导入/画师/构件/装配/侧车系统；
/// - `AppMode::Renderer`：实时空间音频与硬件头追全开，3D 场景严格与当前确认 `.sabundle` 一致，
///   零 Baker 编辑控件与零幽灵几何错配。
#[derive(States, Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum AppMode {
    /// 实时空间音频试听与 AR 显示。
    #[default]
    Renderer,
    /// 场景建模 / 面材质 / 声学构件 / 离线烘焙。
    Baker,
}

/// 兼容别名：`AppWorkspaceMode` 即 `AppMode`（单一真源，绝不分叉）。
pub type AppWorkspaceMode = AppMode;

impl AppMode {
    pub fn label(self, is_zh: bool) -> &'static str {
        match (self, is_zh) {
            (Self::Baker, true) => "Baker · 场景与烘焙",
            (Self::Baker, false) => "Baker · Scene & Bake",
            (Self::Renderer, true) => "Renderer · 实时渲染",
            (Self::Renderer, false) => "Renderer · Live Audio",
        }
    }

    pub fn button_label(self) -> &'static str {
        match self {
            Self::Baker => "🛠 Baker",
            Self::Renderer => "🎧 Renderer",
        }
    }
}

/// Baker 工作区里**互斥**的 4 个 3D 左键工具。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BakerTool {
    /// 漫游：仅相机（LMB+RMB 自由旋转）。
    #[default]
    Navigate,
    /// 选面刷材质：LMB 选择/刷面，RMB 旋转相机。
    PaintFaces,
    /// 放声学件：LMB 在房间表面放置构件，RMB 旋转相机。
    PlaceElements,
    /// 摆音箱：LMB 拾取/拖拽 Gizmo，RMB 旋转相机。
    RigSpeakers,
}

impl BakerTool {
    pub const ALL: [Self; 4] = [
        Self::Navigate,
        Self::PaintFaces,
        Self::PlaceElements,
        Self::RigSpeakers,
    ];

    pub fn label(self, is_zh: bool) -> &'static str {
        match (self, is_zh) {
            (Self::Navigate, true) => "漫游",
            (Self::Navigate, false) => "Navigate",
            (Self::PaintFaces, true) => "选面刷材质",
            (Self::PaintFaces, false) => "Paint Faces",
            (Self::PlaceElements, true) => "放声学件",
            (Self::PlaceElements, false) => "Place Elements",
            (Self::RigSpeakers, true) => "摆音箱",
            (Self::RigSpeakers, false) => "Rig Speakers",
        }
    }

    /// 当前工具的一行鼠标提示（用户永远知道左键会做什么）。
    pub fn mouse_hint(self, is_zh: bool) -> &'static str {
        match (self, is_zh) {
            (Self::Navigate, true) => {
                "左/右键拖拽：旋转视角 · WASD+E/Q：自由飞行 · Alt 3× · 滚轮推拉 · F 聚焦"
            }
            (Self::Navigate, false) => {
                "LMB/RMB drag: look · WASD+E/Q: free fly · Alt 3× · Wheel: dolly · F: focus"
            }
            (Self::PaintFaces, true) => {
                "左键：框选/点选面 · Shift 加选 · Ctrl 减选/反选 · 右键拖拽转向 · WASD+E/Q 飞行"
            }
            (Self::PaintFaces, false) => {
                "LMB: box/click select · Shift add · Ctrl sub/toggle · RMB look · WASD+E/Q fly"
            }
            (Self::PlaceElements, true) => {
                "左键：在房间表面放置声学件 · 右键拖拽：旋转视角 · WASD+E/Q 飞行"
            }
            (Self::PlaceElements, false) => {
                "LMB: place element on surface · RMB drag: look · WASD+E/Q: fly"
            }
            (Self::RigSpeakers, true) => {
                "左键：拾取音箱 / 拖动 Gizmo · 右键拖拽：旋转视角 · WASD+E/Q 飞行"
            }
            (Self::RigSpeakers, false) => {
                "LMB: pick speaker / drag gizmo · RMB drag: look · WASD+E/Q: fly"
            }
        }
    }
}

/// Baker 工作区的 4 个干净子标签页（替代无穷无尽的可折叠长列表）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BakerTab {
    /// ① 导入房间模型。
    #[default]
    Import,
    /// ② 面材质画师。
    Materials,
    /// ③ 声学构件与音箱装配。
    SceneLayout,
    /// ④ 烘焙与 A/B 对比。
    Bake,
}

impl BakerTab {
    pub const ALL: [Self; 4] = [
        Self::Import,
        Self::Materials,
        Self::SceneLayout,
        Self::Bake,
    ];

    pub fn label(self, is_zh: bool) -> &'static str {
        match (self, is_zh) {
            (Self::Import, true) => "① 导入",
            (Self::Import, false) => "① Import",
            (Self::Materials, true) => "② 材质",
            (Self::Materials, false) => "② Materials",
            (Self::SceneLayout, true) => "③ 构件与音箱",
            (Self::SceneLayout, false) => "③ Elements & Rigs",
            (Self::Bake, true) => "④ 烘焙",
            (Self::Bake, false) => "④ Bake",
        }
    }
}

#[derive(Resource)]
pub struct HudState {
    pub visible: bool,
    pub show_wireframe: bool,
    pub lang: UiLang,
    pub room_title_en: String,
    pub room_title_zh: String,
    pub room_volume_m3: f64,
    pub room_triangles: usize,
    pub t60_summary: [f64; 6],
    /// 点击 "Reset Peak" 时记录的过载/限幅样本基线，用于 HUD 增量展示。
    pub clipped_baseline: u64,
    /// 顶层工作区模式（Baker ↔ Renderer）。
    pub workspace_mode: AppWorkspaceMode,
    /// Baker 内互斥的 3D 左键工具。
    pub baker_tool: BakerTool,
    /// Baker 当前子标签页。
    pub baker_tab: BakerTab,
}

impl HudState {
    #[allow(dead_code)]
    pub fn room_title(&self) -> &str {
        if self.lang.is_zh() {
            &self.room_title_zh
        } else {
            &self.room_title_en
        }
    }

    /// 是否处于 Baker（场景与烘焙）工作区。
    #[inline]
    pub fn is_baker(&self) -> bool {
        self.workspace_mode == AppWorkspaceMode::Baker
    }

    /// 是否处于 Renderer（实时渲染）工作区。
    #[allow(dead_code)]
    #[inline]
    pub fn is_renderer(&self) -> bool {
        self.workspace_mode == AppWorkspaceMode::Renderer
    }
}

/// **唯一的**工作区模式 / Baker 工具互斥收敛器。
///
/// 只在「模式」或「Baker 工具」发生变化时调用一次（不逐帧调用，否则会把用户在面板里
/// 手动打开的开关反复拍回去）。它保证：
///
/// - `Renderer`：`editor.enabled`、`editor.surface_snap_armed`、`painter.enabled`、
///   `elements.armed`、`painter.qc_view`、`preflight_overlay.visible` 全部强制为 false，
///   实时试听时鼠标绝不可能误改房间或误放构件。
/// - `Baker`：4 个左键工具严格互斥，任意时刻最多只有一个工具真正接管左键
///   （`Navigate` 一个都不接管，因此 LMB+RMB 都能自由旋转相机）。
pub fn sync_workspace_mode_and_tool(
    hud: &HudState,
    editor: &mut AssemblyEditorState,
    painter: &mut FacePainterState,
    elements: &mut AcousticElementState,
    preflight: &mut PreflightOverlay,
) {
    match hud.workspace_mode {
        AppWorkspaceMode::Renderer => {
            editor.enabled = false;
            editor.surface_snap_armed = false;
            painter.enabled = false;
            elements.armed = false;
            painter.qc_view = false;
            preflight.visible = false;
        }
        AppWorkspaceMode::Baker => {
            match hud.baker_tool {
                BakerTool::Navigate => {
                    editor.enabled = false;
                    editor.surface_snap_armed = false;
                    painter.enabled = false;
                    elements.armed = false;
                }
                BakerTool::PaintFaces => {
                    painter.enabled = true;
                    editor.enabled = false;
                    editor.surface_snap_armed = false;
                    elements.armed = false;
                }
                BakerTool::PlaceElements => {
                    elements.armed = true;
                    painter.enabled = false;
                    editor.enabled = false;
                    editor.surface_snap_armed = false;
                }
                BakerTool::RigSpeakers => {
                    editor.enabled = true;
                    painter.enabled = false;
                    editor.surface_snap_armed = false;
                    elements.armed = false;
                }
            }
            // 回到 Baker：有缝隙的房间立刻显示红色泄漏叠加（hole.obj 的 3 条开放边）。
            preflight.visible = preflight
                .report
                .as_ref()
                .map(|r| !r.is_watertight)
                .unwrap_or(false);
        }
    }
}

#[derive(SystemParam)]
pub struct BakerHudParams<'w> {
    pub import_state: ResMut<'w, RoomImportState>,
    pub preflight: ResMut<'w, PreflightOverlay>,
    pub painter: ResMut<'w, FacePainterState>,
    pub elements: ResMut<'w, AcousticElementState>,
    pub baker: ResMut<'w, BakerSidecar>,
}

#[allow(clippy::too_many_arguments)]
pub fn hud_ui_system(
    mut font_ready: Local<bool>,
    keys: Res<ButtonInput<KeyCode>>,
    mut contexts: EguiContexts,
    app_mode: Res<State<AppMode>>,
    mut next_mode: ResMut<NextState<AppMode>>,
    active_world: Res<crate::ActiveWorldKind>,
    room: Res<StartupRoom>,
    mut hud: ResMut<HudState>,
    mut player: ResMut<PlayerState>,
    mut stereo: ResMut<StereoConfig>,
    mut editor: ResMut<AssemblyEditorState>,
    spatial_query: SpatialQuery,
    mut audio: NonSendMut<AudioBridge>,
    baker_params: BakerHudParams,
) {
    let BakerHudParams {
        mut import_state,
        mut preflight,
        mut painter,
        mut elements,
        mut baker,
    } = baker_params;
    let Ok(ctx) = contexts.ctx_mut() else {
        return;
    };
    if !ctx.egui_wants_keyboard_input() && keys.just_pressed(KeyCode::KeyH) {
        hud.visible = !hud.visible;
    }
    if !*font_ready {
        install_cjk_fonts(ctx);
        *font_ready = true;
    }

    let current_mode = *app_mode.get();
    let is_zh = hud.lang.is_zh();

    // 底部居中座位交互提示条：仅在 Renderer + 原始启动 RoomPack 下显示，Baker 及自定义烘焙房绝不显示
    let prompt = if current_mode == AppMode::Renderer && active_world.is_startup_room_pack {
        if let Some(idx) = player.seated_idx {
            let lbl = player
                .pack
                .seats
                .get(idx)
                .map(|s| s.display_label(is_zh))
                .unwrap_or(if is_zh { "座位" } else { "Seat" });
            if is_zh {
                Some(format!("已落座: {lbl}   |   [F] / [WASD] 起身"))
            } else {
                Some(format!("Seated: {lbl}   |   [F] / [WASD] Stand up"))
            }
        } else if let Some((idx, dist)) = player.nearest_seat {
            let lbl = player
                .pack
                .seats
                .get(idx)
                .map(|s| s.display_label(is_zh))
                .unwrap_or(if is_zh { "座位" } else { "Seat" });
            if is_zh {
                Some(format!("[F] 落座 · {lbl} ({dist:.1} m)"))
            } else {
                Some(format!("[F] Sit down · {lbl} ({dist:.1} m)"))
            }
        } else {
            None
        }
    } else {
        None
    };

    if let Some(msg) = prompt {
        if stereo.mode.is_sbs() {
            // SBS 3D 模式下在左右半屏中心对称渲染座位提示条，双目自动融合为单像零重影
            let rect = ctx.content_rect();
            let half_w = rect.width() * 0.5;
            let y = rect.bottom() - 56.0;
            for (tag, cx) in [("seat_prompt_l", half_w * 0.5), ("seat_prompt_r", half_w * 1.5)] {
                egui::Area::new(egui::Id::new(tag))
                    .pivot(egui::Align2::CENTER_CENTER)
                    .fixed_pos([cx, y])
                    .show(ctx, |ui| {
                        draw_seat_prompt_pill(ui, &msg);
                    });
            }
        } else {
            egui::Area::new(egui::Id::new("seat_prompt"))
                .anchor(egui::Align2::CENTER_BOTTOM, [0.0, -28.0])
                .show(ctx, |ui| {
                    draw_seat_prompt_pill(ui, &msg);
                });
        }
    }

    // ── Baker 视口 2D 浮层（空白画布提示卡 / 2D 框选矩形 / 顶部引导条 / 右下角 α 热力图卡片）──
    if current_mode == AppMode::Baker {
        if import_state.imported.is_none() {
            draw_baker_empty_state_card(ctx, &mut import_state, is_zh);
        } else {
            draw_baker_marquee_overlay(ctx, &painter, is_zh);
            draw_baker_viewport_guide_overlay(ctx, &hud, &painter, is_zh);
            draw_baker_heatmap_hud_card(ctx, &mut painter, is_zh);
        }
    }

    if !hud.visible {
        return;
    }

    let max_hud_h = (ctx.content_rect().height() - 28.0).max(240.0);
    let sticky_materials_layout = current_mode == AppMode::Baker
        && hud.baker_tab == BakerTab::Materials
        && import_state.imported.is_some();
    let hud_win = egui::Window::new("RART AR")
        .default_pos([14.0, 14.0])
        .default_width(368.0)
        .default_height(max_hud_h)
        .max_height(max_hud_h)
        .vscroll(true)
        .resizable(true);
    hud_win.show(ctx, |ui| {
            // 顶部栏：应用标题 + 右侧 EN / 中文 语言切换按钮
            ui.horizontal(|ui| {
                ui.heading("RART AR");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.selectable_label(hud.lang == UiLang::Zh, "中文").clicked() {
                        hud.lang = UiLang::Zh;
                    }
                    if ui.selectable_label(hud.lang == UiLang::En, "EN").clicked() {
                        hud.lang = UiLang::En;
                    }
                });
            });
            let is_zh = hud.lang.is_zh();

            // ── 顶层：🛠 Baker ↔ 🎧 Renderer 两个大号高对比互斥模式按钮（严格走 NextState<AppMode>）──
            if let Some(target_mode) = draw_workspace_mode_bar(ui, current_mode, is_zh) {
                next_mode.set(target_mode);
            }
            // ── 显式运行时状态徽标（绝不隐藏真实音频引擎运行/停止态）──
            draw_runtime_mode_badge(ui, current_mode, &mut audio, is_zh);
            ui.separator();

            let renderer_mode = current_mode == AppMode::Renderer;
            if renderer_mode {
            // 若在 Baker 编辑/导入了未烘焙场景后直接返回 Renderer，显式说明 Renderer 展示的是上次已烘焙场景
            if let Some((ref en, ref zh)) = active_world.renderer_notice {
                egui::Frame::new()
                    .fill(egui::Color32::from_rgba_unmultiplied(30, 58, 95, 210))
                    .stroke(egui::Stroke::new(1.0, egui::Color32::from_rgb(96, 165, 250)))
                    .corner_radius(6.0)
                    .inner_margin(egui::Margin::symmetric(8, 6))
                    .show(ui, |ui| {
                        ui.label(
                            egui::RichText::new(if is_zh { zh } else { en })
                                .small()
                                .color(egui::Color32::from_rgb(219, 234, 254)),
                        );
                    });
                ui.add_space(4.0);
            }
            // ── Renderer 顶部紧凑 A/B 试听与烘焙产物目录栏（始终可见，支持跨会话加载磁盘 .sabundle）──
            draw_renderer_ab_audition_bar(ui, &mut baker, &audio, &room.0, is_zh);
            ui.separator();
            // 听者位置与姿态
            let (y, p, r) = player.head_quat_rart.to_ypr_deg();
            if is_zh {
                ui.label(format!(
                    "听者位置 (RART m): [{:.2}, {:.2}, {:.2}]",
                    player.eye_pos_rart[0], player.eye_pos_rart[1], player.eye_pos_rart[2]
                ));
                ui.label(format!(
                    "头部姿态: 偏航 {:+.1}°  俯仰 {:+.1}°  横滚 {:+.1}°",
                    y, p, r
                ));
            } else {
                ui.label(format!(
                    "Listener (RART m): [{:.2}, {:.2}, {:.2}]",
                    player.eye_pos_rart[0], player.eye_pos_rart[1], player.eye_pos_rart[2]
                ));
                ui.label(format!(
                    "Head YPR: yaw {:+.1}°  pitch {:+.1}°  roll {:+.1}°",
                    y, p, r
                ));
            }
            if let Some(target_pos) = audio
                .placements_centroid_rart()
                .or_else(|| crate::room_pack::sources_centroid_rart(&player.pack.default_sources))
            {
                let q_audio = audio
                    .session
                    .as_ref()
                    .map(|s| s.latest_pose().q)
                    .unwrap_or(player.head_quat_rart);
                let dx = target_pos[0] - player.eye_pos_rart[0];
                let dy = target_pos[1] - player.eye_pos_rart[1];
                let dz = target_pos[2] - player.eye_pos_rart[2];
                let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                if dist > 1e-6 {
                    let w_dir = [dx / dist, dy / dist, dz / dist];
                    let d_head = q_audio.rotate_inv(w_dir);
                    let az = d_head[1].atan2(d_head[0]).to_degrees();
                    let el = d_head[2].clamp(-1.0, 1.0).asin().to_degrees();
                    let fb = if d_head[0] >= 0.15 {
                        if is_zh { "前" } else { "Front" }
                    } else if d_head[0] <= -0.15 {
                        if is_zh { "后" } else { "Back" }
                    } else if is_zh {
                        "侧"
                    } else {
                        "Side"
                    };
                    let lr = if d_head[1] >= 0.15 {
                        if is_zh { "左" } else { "L" }
                    } else if d_head[1] <= -0.15 {
                        if is_zh { "右" } else { "R" }
                    } else if is_zh {
                        "中"
                    } else {
                        "C"
                    };
                    let stage_lbl = if is_zh { "舞台方位" } else { "Stage (Head)" };
                    ui.label(format!(
                        "{stage_lbl}: az {:+.1}° el {:+.1}° [{fb}·{lr}] ({dist:.1} m)",
                        az, el
                    ));
                }
            }

            // 快捷座位切换（仅原始启动 RoomPack 存在真实听音座位时显示，自定义烘焙房隐藏 CR4 幽灵座位）
            if active_world.is_startup_room_pack && !player.pack.seats.is_empty() {
                ui.add_space(4.0);
                ui.label(
                    egui::RichText::new(if is_zh {
                        "听音座位（点击或按 F 落座）:"
                    } else {
                        "Seats (click or press F):"
                    })
                    .strong(),
                );
                let mut clicked_cmd: Option<Option<usize>> = None;
                ui.horizontal_wrapped(|ui| {
                    for (idx, seat) in player.pack.seats.iter().enumerate() {
                        let active = player.seated_idx == Some(idx);
                        if ui.selectable_label(active, seat.display_label(is_zh)).clicked() {
                            clicked_cmd = Some(Some(idx));
                        }
                    }
                    if player.seated_idx.is_some()
                        && ui
                            .button(if is_zh { "起身" } else { "Stand up" })
                            .clicked()
                    {
                        clicked_cmd = Some(None);
                    }
                });
                if let Some(cmd) = clicked_cmd {
                    player.pending_seat_cmd = Some(cmd);
                }
            }

            ui.separator();
            ui.label(
                egui::RichText::new(if is_zh {
                    "实时空间音频"
                } else {
                    "Real-Time Spatial Audio"
                })
                .strong(),
            );
            if !audio.no_audio {
                let pref = audio.selected_output_device_preference().map(str::to_string);
                let active_resolved = if audio.is_audio_active() {
                    audio.active_output_device_name().map(str::to_string)
                } else {
                    None
                };
                // H3：音频会话活跃时必须优先展示底层**实际打开**的设备名，绝不用偏好字符串掩盖错配
                let selected_text = if let Some(ref actual) = active_resolved {
                    if pref.is_none() {
                        format!(
                            "{} ({actual})",
                            if is_zh { "系统默认" } else { "System Default" }
                        )
                    } else {
                        actual.clone()
                    }
                } else {
                    match pref.as_deref() {
                        None => (if is_zh { "系统默认" } else { "System Default" }).to_string(),
                        Some(p) => p.to_string(),
                    }
                };
                let pref_mismatch_warning = match (pref.as_deref(), active_resolved.as_deref()) {
                    (Some(req), Some(actual)) if !req.eq_ignore_ascii_case(actual) => {
                        Some(if is_zh {
                            format!("⚠ 请求设备 \"{req}\"，实际打开 \"{actual}\"（子串匹配）")
                        } else {
                            format!("⚠ Requested \"{req}\", opened \"{actual}\" (substring match)")
                        })
                    }
                    _ => None,
                };

                let mut picked_output_device: Option<Option<String>> = None;
                let mut do_refresh_output_devices = false;
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new(if is_zh {
                            "输出设备:"
                        } else {
                            "Output Device:"
                        })
                        .small()
                        .strong(),
                    );
                    egui::ComboBox::from_id_salt("renderer_output_device_combo")
                        .width(175.0)
                        .selected_text(selected_text)
                        .show_ui(ui, |ui| {
                            if ui
                                .selectable_label(
                                    pref.is_none(),
                                    if is_zh {
                                        "系统默认"
                                    } else {
                                        "System Default"
                                    },
                                )
                                .clicked()
                            {
                                picked_output_device = Some(None);
                            }
                            for dev in &audio.available_output_devices {
                                let star = if dev.is_default { " ★" } else { "" };
                                let khz = dev.default_fs as f64 / 1000.0;
                                let label = format!(
                                    "{} ({:.1} kHz, {}ch){star}",
                                    dev.name, khz, dev.channels
                                );
                                // 活跃时以真实打开设备作为选中真源；未活跃时仅在精确匹配偏好时高亮
                                let is_selected = if let Some(ref actual) = active_resolved {
                                    pref.is_some() && dev.name.eq_ignore_ascii_case(actual)
                                } else {
                                    pref.as_deref()
                                        .is_some_and(|p| dev.name.eq_ignore_ascii_case(p))
                                };
                                if ui.selectable_label(is_selected, label).clicked() {
                                    picked_output_device = Some(Some(dev.name.clone()));
                                }
                            }
                        });
                    if ui
                        .small_button("↻")
                        .on_hover_text(if is_zh {
                            "刷新音频输出设备列表"
                        } else {
                            "Refresh audio output devices"
                        })
                        .clicked()
                    {
                        do_refresh_output_devices = true;
                    }
                });
                if do_refresh_output_devices {
                    audio.refresh_output_devices();
                }
                if let Some(next_dev) = picked_output_device {
                    let _ = audio.select_output_device(next_dev);
                }
                if let Some(warn) = pref_mismatch_warning {
                    ui.colored_label(
                        egui::Color32::from_rgb(251, 191, 36),
                        egui::RichText::new(warn).small(),
                    );
                }
                if let Some(ref err) = audio.output_device_error {
                    ui.colored_label(
                        egui::Color32::from_rgb(248, 113, 113),
                        egui::RichText::new(err).small(),
                    );
                }
            }
            if let Some(err) = audio.init_error.clone() {
                ui.colored_label(egui::Color32::from_rgb(248, 113, 113), err);
                // M4：初始化失败 / 换包降级后允许手动重连（`--no-audio` 除外）
                if audio.session.is_none() && !audio.no_audio {
                    ui.horizontal(|ui| {
                        if ui
                            .button(if is_zh { "重连音频" } else { "Retry Audio" })
                            .clicked()
                        {
                            // 失败原因会写进 `init_error` 并在下一帧显示
                            let _ = audio.retry_audio_session();
                        }
                        ui.label(
                            egui::RichText::new(if is_zh {
                                "（设备恢复后可不重启重连）"
                            } else {
                                "(reconnect without restarting)"
                            })
                            .small()
                            .weak(),
                        );
                    });
                }
            } else if audio.session.is_some() {
                let (
                    dev_name,
                    dev_fs,
                    eng_fs,
                    dev_ch,
                    peak_dbfs,
                    rms_l_dbfs,
                    rms_r_dbfs,
                    ild_db,
                    audio_yaw_deg,
                    avg_cb_us,
                    max_cb_us,
                    budget_us,
                    cpu_pct,
                    xruns,
                    clipped_total,
                    swaps,
                    rebuild_ms,
                    rebuild_err,
                ) = {
                    let s = audio.session.as_ref().unwrap();
                    let st = s.stats();
                    (
                        s.device_name().to_string(),
                        s.device_fs(),
                        s.engine_fs(),
                        s.channels(),
                        st.peak_dbfs(),
                        st.rms_l_dbfs(),
                        st.rms_r_dbfs(),
                        st.ild_l_minus_r_db(),
                        st.active_yaw_deg(),
                        st.avg_callback_us(),
                        st.max_callback_us.load(Ordering::Relaxed),
                        st.last_budget_us.load(Ordering::Relaxed),
                        st.avg_cpu_load_pct(),
                        st.xruns.load(Ordering::Relaxed),
                        st.clipped_samples.load(Ordering::Relaxed),
                        st.swaps_completed.load(Ordering::Relaxed),
                        s.last_rebuild_ms(),
                        s.last_rebuild_error(),
                    )
                };
                let dev_prefix = if is_zh { "设备" } else { "Device" };
                if (dev_fs - eng_fs).abs() > 1.0 {
                    ui.label(format!(
                        "{dev_prefix}: {} ({:.0} Hz ← DSP {:.0} Hz, {} ch)",
                        dev_name, dev_fs, eng_fs, dev_ch
                    ));
                } else {
                    ui.label(format!(
                        "{dev_prefix}: {} ({:.0} Hz, {} ch)",
                        dev_name, dev_fs, dev_ch
                    ));
                }

                // 输入源切换：本地干声曲目 vs 实时虚拟声卡多声道输入
                ui.add_space(2.0);
                let mut next_input_src = audio.input_source;
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new(if is_zh { "音频输入源:" } else { "Input Source:" })
                            .small()
                            .strong(),
                    );
                    for src in [AudioInputSource::LocalTrack, AudioInputSource::LiveVirtualAudio] {
                        if ui
                            .selectable_label(next_input_src == src, src.label(is_zh))
                            .clicked()
                        {
                            next_input_src = src;
                        }
                    }
                });
                if next_input_src != audio.input_source {
                    audio.set_input_source(next_input_src);
                }

                if audio.input_source == AudioInputSource::LocalTrack {
                    // 显式媒体资源目录（支持手动路径、Browse… 文件夹对话框与刷新扫描，绝不阻塞 UI）
                    ui.label(
                        egui::RichText::new(if is_zh {
                            "媒体资源目录 (FLAC/WAV):"
                        } else {
                            "Media Dir (FLAC/WAV):"
                        })
                        .small()
                        .strong(),
                    );
                    let mut trigger_media_rescan = false;
                    ui.horizontal(|ui| {
                        let resp = ui.add(
                            egui::TextEdit::singleline(&mut audio.media_dir)
                                .desired_width(155.0)
                                .hint_text("assets/audio"),
                        );
                        if resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                            trigger_media_rescan = true;
                        }
                        if ui
                            .small_button(if is_zh { "浏览…" } else { "Browse…" })
                            .on_hover_text(if is_zh {
                                "选择包含 .flac / .wav 的媒体资源目录"
                            } else {
                                "Pick folder containing .flac / .wav audio files"
                            })
                            .clicked()
                        {
                            if let Some(dir) = pick_directory(
                                if is_zh {
                                    "选择媒体资源目录"
                                } else {
                                    "Pick Media Resources Directory"
                                },
                                &audio.media_dir,
                            ) {
                                audio.media_dir = dir;
                                trigger_media_rescan = true;
                            }
                        }
                        if ui
                            .small_button(if is_zh { "刷新" } else { "Rescan" })
                            .clicked()
                        {
                            trigger_media_rescan = true;
                        }
                    });
                    if trigger_media_rescan {
                        audio.rescan_media_dir(None);
                    }
                    if let Some(ref loading) = audio.track_loading_label {
                        ui.colored_label(
                            egui::Color32::from_rgb(147, 197, 253),
                            egui::RichText::new(if is_zh {
                                format!("⏳ 正在后台解码: {loading}…")
                            } else {
                                format!("⏳ Decoding {loading}…")
                            })
                            .small(),
                        );
                    } else if let Some(ref st) = audio.media_dir_status {
                        ui.label(
                            egui::RichText::new(st)
                                .small()
                                .color(egui::Color32::from_rgb(148, 163, 184)),
                        );
                    }
                    if let Some(ref err) = audio.media_dir_error {
                        ui.colored_label(
                            egui::Color32::from_rgb(251, 191, 36),
                            egui::RichText::new(err).small(),
                        );
                    }

                    // 无损试听干声曲目实时热切换（已解码条目瞬切，未解码条目后台异步解码；M6 绝不高亮未解码/损坏项）
                    if !audio.track_catalog.is_empty() {
                        ui.label(
                            egui::RichText::new(if is_zh {
                                "试听曲目 (无损 FLAC/WAV):"
                            } else {
                                "Source Track (Lossless FLAC/WAV):"
                            })
                            .small()
                            .strong(),
                        );
                        if audio.active_track_idx.is_none() {
                            ui.label(
                                egui::RichText::new(format!(
                                    "{}: {}",
                                    if is_zh { "当前播放" } else { "Now playing" },
                                    audio.audio_label
                                ))
                                .small()
                                .color(egui::Color32::from_rgb(134, 239, 172)),
                            );
                        }
                        let mut picked_track: Option<usize> = None;
                        let draw_tracks = |ui: &mut egui::Ui, picked: &mut Option<usize>| {
                            ui.horizontal_wrapped(|ui| {
                                for (idx, tr) in audio.track_catalog.iter().enumerate() {
                                    let active = audio.active_track_idx == Some(idx);
                                    let is_pending = audio.pending_track_idx == Some(idx);
                                    let label = if is_pending && !active {
                                        format!("⏳ {}", tr.display_label(is_zh))
                                    } else {
                                        tr.display_label(is_zh).to_string()
                                    };
                                    if ui.selectable_label(active, label).clicked() {
                                        *picked = Some(idx);
                                    }
                                }
                            });
                        };
                        if audio.track_catalog.len() > 6 {
                            egui::ScrollArea::vertical()
                                .id_salt("renderer_media_track_list")
                                .max_height(130.0)
                                .show(ui, |ui| draw_tracks(ui, &mut picked_track));
                        } else {
                            draw_tracks(ui, &mut picked_track);
                        }
                        if let Some(idx) = picked_track {
                            audio.select_track(idx);
                        }
                    } else {
                        ui.label(format!(
                            "{}: {}",
                            if is_zh { "曲目" } else { "Track" },
                            audio.audio_label
                        ));
                    }
                } else {
                    draw_live_virtual_audio_ui(ui, &mut audio, is_zh);
                }

                ui.horizontal(|ui| {
                    let btn_label = match (audio.playing, is_zh) {
                        (true, true) => "暂停 (Space)",
                        (false, true) => "播放 (Space)",
                        (true, false) => "Pause (Space)",
                        (false, false) => "Play (Space)",
                    };
                    if ui.button(btn_label).clicked() {
                        let next = !audio.playing;
                        audio.set_playing(next);
                    }
                    if ui
                        .button(if is_zh { "朝向舞台 (R)" } else { "Recenter (R)" })
                        .clicked()
                    {
                        if let Some(target) = audio.placements_centroid_rart().or_else(|| {
                            crate::room_pack::sources_centroid_rart(&player.pack.default_sources)
                        }) {
                            let yaw = crate::coords::rart_facing_yaw_deg(
                                player.eye_pos_rart,
                                target,
                            );
                            player.yaw_rad = yaw.to_radians() as f32;
                            player.pitch_rad = 0.0;
                            if audio.is_hardware_tracker_active() {
                                audio.set_tracker_reference_yaw_deg(yaw);
                                audio.recenter_tracker();
                            }
                        } else if audio.is_hardware_tracker_active() {
                            audio.recenter_tracker();
                        }
                    }
                    if ui
                        .button(if is_zh { "重置峰值" } else { "Reset Peak" })
                        .clicked()
                    {
                        if let Some(s) = &audio.session {
                            s.stats().reset_perf_peaks();
                            hud.clipped_baseline = clipped_total;
                        }
                    }
                });
                ui.horizontal(|ui| {
                    ui.label(if is_zh { "声道自检:" } else { "Channel Check:" });
                    if ui.button("Ping L (Ch0)").clicked() {
                        if let Some(s) = &audio.session {
                            s.trigger_channel_ping(false);
                        }
                    }
                    if ui.button("Ping R (Ch1)").clicked() {
                        if let Some(s) = &audio.session {
                            s.trigger_channel_ping(true);
                        }
                    }
                });

                let mut gain = audio.master_gain_db;
                if ui
                    .add(
                        egui::Slider::new(&mut gain, -36.0..=20.0)
                            .text(if is_zh { "主增益 (dB)" } else { "Gain (dB)" }),
                    )
                    .changed()
                {
                    audio.set_master_gain_db(gain);
                }

                let perf_color = if xruns > 0 {
                    egui::Color32::from_rgb(248, 113, 113)
                } else if cpu_pct > 55.0 {
                    egui::Color32::from_rgb(251, 191, 36)
                } else {
                    egui::Color32::from_rgb(134, 239, 172)
                };
                ui.colored_label(
                    perf_color,
                    format!(
                        "RT CPU: {:.1}% | CB avg/max: {}/{} µs (budget {} µs) | Xruns: {}",
                        cpu_pct, avg_cb_us, max_cb_us, budget_us, xruns
                    ),
                );
                let ild_side = if ild_db > 0.8 {
                    "← L"
                } else if ild_db < -0.8 {
                    "→ R"
                } else {
                    "· C"
                };
                ui.label(format!(
                    "RT Yaw: {:+.1}° | Out L/R: {:.1}/{:.1} dBFS (ILD {:+.1} dB {})",
                    audio_yaw_deg, rms_l_dbfs, rms_r_dbfs, ild_db, ild_side
                ));
                let clipped_since_reset = clipped_total.saturating_sub(hud.clipped_baseline);
                let clip_tag = if clipped_since_reset > 0 {
                    format!(
                        " [{} {}]",
                        if is_zh { "限幅/过载" } else { "CLIP/LIM" },
                        clipped_since_reset
                    )
                } else {
                    String::new()
                };
                let peak_text = format!(
                    "Peak: {:.1} dBFS{}  |  Rebuild: {:.1} ms  |  Swaps: {}",
                    peak_dbfs, clip_tag, rebuild_ms, swaps,
                );
                if clipped_since_reset > 0 || peak_dbfs >= -0.1 {
                    ui.colored_label(egui::Color32::from_rgb(248, 113, 113), peak_text);
                } else if peak_dbfs >= -1.0 {
                    ui.colored_label(egui::Color32::from_rgb(251, 191, 36), peak_text);
                } else {
                    ui.label(peak_text);
                }
                if let Some(err) = rebuild_err {
                    ui.colored_label(egui::Color32::from_rgb(251, 191, 36), err);
                }
            }

            if !audio.speaker_catalog.is_empty() {
                ui.add_space(4.0);
                ui.label(
                    egui::RichText::new(if is_zh {
                        "音箱建模与实测指向性:"
                    } else {
                        "Speakers & Measured Directivity:"
                    })
                    .strong(),
                );
                let mut picked_speaker: Option<usize> = None;
                ui.horizontal_wrapped(|ui| {
                    for (idx, spk) in audio.speaker_catalog.iter().enumerate() {
                        let active = idx == audio.active_speaker_idx;
                        if ui.selectable_label(active, spk.display_label(is_zh)).clicked() {
                            picked_speaker = Some(idx);
                        }
                    }
                });
                if let Some(idx) = picked_speaker {
                    audio.select_speaker(idx);
                }
                if let Some(spk) = audio.active_speaker() {
                    let di = spk.di_db;
                    let is_l100 = spk.visual_kind
                        == crate::speakers::SpeakerVisualKind::JblL100ClassicMkii
                        && spk.model_glb.is_none();
                    let is_line_array = spk.is_line_array_rig();
                    ui.label(
                        egui::RichText::new(format!(
                            "DI (125–4k): {:.1} / {:.1} / {:.1} / {:.1} / {:.1} / {:.1} dB",
                            di[0], di[1], di[2], di[3], di[4], di[5],
                        ))
                        .small()
                        .color(egui::Color32::from_rgb(160, 210, 255)),
                    );
                    let preamp_db = spk.visual_kind.relative_preamp_db();
                    let spec_txt = spk.visual_kind.power_spec_summary(is_zh);
                    ui.label(
                        egui::RichText::new(format!(
                            "{}: {:+.1} dB  ({})",
                            if is_zh { "功率前级" } else { "Power Preamp" },
                            preamp_db,
                            spec_txt,
                        ))
                        .small()
                        .color(egui::Color32::from_rgb(251, 191, 36)),
                    );
                    if is_l100 {
                        let mut next_grille = audio.grille_style;
                        ui.horizontal_wrapped(|ui| {
                            for g in [
                                crate::speakers::GrilleStyle::Exposed,
                                crate::speakers::GrilleStyle::OrangeQuadrex,
                                crate::speakers::GrilleStyle::BlackQuadrex,
                            ] {
                                if ui.selectable_label(next_grille == g, g.label(is_zh)).clicked() {
                                    next_grille = g;
                                }
                            }
                        });
                        if next_grille != audio.grille_style {
                            audio.set_grille_style(next_grille);
                        }
                    }
                    if is_line_array && !audio.layout_mode.is_surround() {
                        ui.add_space(3.0);
                        ui.label(
                            egui::RichText::new(if is_zh {
                                format!(
                                    "线阵分频与 PEQ DSP（超低声程对齐延迟 {:.2} ms）:",
                                    audio.last_sub_delay_ms
                                )
                            } else {
                                format!(
                                    "Line Array Crossover & PEQ (Sub Align Delay {:.2} ms):",
                                    audio.last_sub_delay_ms
                                )
                            })
                            .small()
                            .strong()
                            .color(egui::Color32::from_rgb(134, 239, 172)),
                        );
                        let mut sub_mode = audio.sub_cardioid_mode;
                        let mut xover = audio.crossover_hz;
                        let mut sub_trim = audio.sub_trim_db;
                        let mut hf_air = audio.hf_air_db;
                        let mut trim_h = audio.array_trim_height_m;
                        ui.horizontal_wrapped(|ui| {
                            for m in [
                                crate::speakers::SubCardioidMode::Cardioid,
                                crate::speakers::SubCardioidMode::Standard,
                            ] {
                                if ui.selectable_label(sub_mode == m, m.label(is_zh)).clicked() {
                                    sub_mode = m;
                                }
                            }
                        });
                        let c0 = ui
                            .add(
                                egui::Slider::new(
                                    &mut trim_h,
                                    crate::audio::LINE_ARRAY_MIN_TRIM_HEIGHT_M
                                        ..=crate::audio::LINE_ARRAY_MAX_TRIM_HEIGHT_M,
                                )
                                .text(if is_zh {
                                    "吊装高度 Trim (m)"
                                } else {
                                    "Trim Height (m)"
                                }),
                            )
                            .changed();
                        let c1 = ui
                            .add(egui::Slider::new(&mut xover, 60.0..=120.0).text(if is_zh {
                                "LR4 分频 (Hz)"
                            } else {
                                "LR4 Crossover (Hz)"
                            }))
                            .changed();
                        let c2 = ui
                            .add(egui::Slider::new(&mut sub_trim, -6.0..=9.0).text(if is_zh {
                                "超低增益 Sub (dB)"
                            } else {
                                "Sub Trim (dB)"
                            }))
                            .changed();
                        let c3 = ui
                            .add(egui::Slider::new(&mut hf_air, -4.0..=6.0).text(if is_zh {
                                "高频空气 PEQ (dB)"
                            } else {
                                "HF Air PEQ (dB)"
                            }))
                            .changed();
                        if sub_mode != audio.sub_cardioid_mode || c0 || c1 || c2 || c3 {
                            audio.set_line_array_dsp(sub_mode, xover, sub_trim, hf_air, trim_h);
                        }
                    }
                }

                let mut next_layout = audio.layout_mode;
                ui.horizontal_wrapped(|ui| {
                    for m in [
                        crate::speakers::SpeakerLayoutMode::StereoPair,
                        crate::speakers::SpeakerLayoutMode::MonoCenter,
                        crate::speakers::SpeakerLayoutMode::Surround51,
                        crate::speakers::SpeakerLayoutMode::Atmos714,
                        crate::speakers::SpeakerLayoutMode::Atmos916,
                    ] {
                        if ui
                            .selectable_label(next_layout == m, m.label(is_zh))
                            .clicked()
                        {
                            next_layout = m;
                        }
                    }
                });
                if next_layout != audio.layout_mode {
                    audio.set_layout_mode(next_layout);
                }
                if audio.layout_mode.is_surround() {
                    let info_txt = match (audio.layout_mode, is_zh) {
                        (crate::speakers::SpeakerLayoutMode::Surround51, true) => {
                            "ITU 5.1 (6声道: FL/FR/C/LFE 120Hz LPF/LS/RS，环绕皇帝位 MP1)"
                        }
                        (crate::speakers::SpeakerLayoutMode::Surround51, false) => {
                            "ITU 5.1 (6ch: FL/FR/C/LFE 120Hz LPF/LS/RS around MP1)"
                        }
                        (crate::speakers::SpeakerLayoutMode::Atmos714, true) => {
                            "Atmos 7.1.4 (12声道: 7地面 + LFE 120Hz LPF + 4高度，共享 FOA 加速)"
                        }
                        (crate::speakers::SpeakerLayoutMode::Atmos714, false) => {
                            "Atmos 7.1.4 (12ch: 7 bed + LFE 120Hz LPF + 4 height, shared FOA)"
                        }
                        (crate::speakers::SpeakerLayoutMode::Atmos916, true) => {
                            "Atmos 9.1.6 (16声道: 9地面 + LFE 120Hz LPF + 6高度，共享 FOA 加速)"
                        }
                        _ => "Atmos 9.1.6 (16ch: 9 bed + LFE 120Hz LPF + 6 height, shared FOA)",
                    };
                    ui.label(
                        egui::RichText::new(info_txt)
                            .small()
                            .color(egui::Color32::from_rgb(134, 239, 172)),
                    );
                }

                if audio.layout_mode == crate::speakers::SpeakerLayoutMode::StereoPair {
                    // H2：按当前房间可用净宽动态限制箱距滑块上下界（2 m 小房绝不越墙）
                    let (min_sp, max_sp) = audio.active_room_spacing_bounds_m();
                    let mut sp = audio.stereo_spacing_m.clamp(min_sp, max_sp);
                    let mut ti = audio.toe_in_deg;
                    let ch_sp = ui
                        .add(egui::Slider::new(&mut sp, min_sp..=max_sp).text(if is_zh {
                            "箱距 Spacing (m)"
                        } else {
                            "Spacing (m)"
                        }))
                        .changed();
                    let ch_ti = ui
                        .add(egui::Slider::new(&mut ti, 0.0..=45.0).text(if is_zh {
                            "内拗角 Toe-in (°)"
                        } else {
                            "Toe-in (°)"
                        }))
                        .changed();
                    if ch_sp || ch_ti {
                        audio.set_stereo_geometry(sp, ti);
                    }
                    if ui
                        .small_button(if is_zh {
                            "自动内拗对准皇帝位 (Auto Toe-in → MP1)"
                        } else {
                            "Auto Toe-in → Sweet Spot (MP1)"
                        })
                        .clicked()
                    {
                        let target = audio.mp1_target_rart();
                        audio.aim_stereo_at_point(target);
                    }
                }
            }

            ui.separator();
            draw_head_tracking_ui(ui, &mut audio, &player, is_zh);

            // ── 房间声学摘要（当前确认 .sabundle）──
            ui.separator();
            ui.label(
                egui::RichText::new(if is_zh {
                    "房间声学摘要"
                } else {
                    "Room Acoustics Summary"
                })
                .strong(),
            );
            ui.label(
                egui::RichText::new(format!(
                    "{}: {}",
                    if is_zh { "当前声学包" } else { "Active bundle" },
                    audio
                        .active_bundle_path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("bundle")
                ))
                .small()
                .color(egui::Color32::from_rgb(160, 210, 255)),
            );
            if baker.snapshots.is_empty() {
                ui.label(
                    egui::RichText::new(if is_zh {
                        "暂无烘焙快照（切到 🛠 Baker › ④ 烘焙 生成后可在此 A/B 试听）"
                    } else {
                        "No bake snapshots yet (bake in 🛠 Baker › ④ Bake to enable A/B)"
                    })
                    .small()
                    .weak(),
                );
            }

            } else {
            // ── Baker：3D 工具条（互斥；未导入模型时禁用编辑工具）+ 聚焦按钮 + 鼠标提示 + 4 个干净子标签页 ──
            let has_import = import_state.imported.is_some();
            if !has_import && hud.baker_tool != BakerTool::Navigate {
                hud.baker_tool = BakerTool::Navigate;
                sync_workspace_mode_and_tool(
                    &hud,
                    &mut editor,
                    &mut painter,
                    &mut elements,
                    &mut preflight,
                );
            }
            let prev_tool = hud.baker_tool;
            if draw_baker_tool_bar(ui, &mut hud, has_import, is_zh) {
                if hud.baker_tool == BakerTool::PaintFaces && prev_tool != BakerTool::PaintFaces {
                    painter.tool = SelectionMode::BoxSelect;
                }
                if hud.baker_tool == BakerTool::RigSpeakers
                    && has_import
                    && editor.baker_rigs_ready_for_rev != Some(import_state.revision)
                {
                    if let Some(imp) = import_state.imported.as_ref() {
                        audio.preview_fit_rigs_for_imported_bbox(
                            imp.preflight.bbox_min,
                            imp.preflight.bbox_max,
                        );
                    }
                    editor.baker_rigs_ready_for_rev = Some(import_state.revision);
                    if editor.selected_rig_idx.is_none() && !audio.rigs.is_empty() {
                        editor.selected_rig_idx = Some(0);
                    }
                }
                sync_workspace_mode_and_tool(
                    &hud,
                    &mut editor,
                    &mut painter,
                    &mut elements,
                    &mut preflight,
                );
            }
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(hud.baker_tool.mouse_hint(is_zh))
                        .small()
                        .color(egui::Color32::from_rgb(147, 197, 253)),
                );
                if has_import
                    && ui
                        .small_button(if is_zh { "🎯 聚焦 (F)" } else { "🎯 Focus (F)" })
                        .on_hover_text(if is_zh {
                            "聚焦选中面（无选区时聚焦整座导入模型）"
                        } else {
                            "Focus selected faces (or whole imported model if none selected)"
                        })
                        .clicked()
                {
                    player.pending_baker_focus = true;
                }
            });
            ui.separator();
            let prev_tab = hud.baker_tab;
            draw_baker_tab_bar(ui, &mut hud, is_zh);
            if has_import && hud.baker_tab == BakerTab::Materials && prev_tab != BakerTab::Materials
            {
                hud.baker_tool = BakerTool::PaintFaces;
                painter.tool = SelectionMode::BoxSelect;
                sync_workspace_mode_and_tool(
                    &hud,
                    &mut editor,
                    &mut painter,
                    &mut elements,
                    &mut preflight,
                );
            }
            ui.separator();

            // 4 个子标签页：用户永远只在**一页**里工作，不再需要滚过整面折叠框墙。
            let baker_tab = hud.baker_tab;
            // [MEDIUM-4] 面板里的开关（启用选择 / 放置 / 装配模式）不得再偷偷改
            // `painter.enabled` / `elements.armed` / `editor.enabled`：它们只返回"用户想要的
            // Baker 工具"，由这里统一写回 `hud.baker_tool` 再收敛一次。
            let mut requested_tool: Option<BakerTool> = None;
            match baker_tab {
                BakerTab::Import => {
                    draw_room_import_ui(
                        ui,
                        &mut import_state,
                        &mut preflight,
                        &mut painter,
                        is_zh,
                    );
                }
                BakerTab::Materials => {
                    requested_tool = draw_face_painter_ui(
                        ui,
                        &mut painter,
                        &mut import_state,
                        &mut player,
                        is_zh,
                    );
                }
                BakerTab::SceneLayout => {
                    if !has_import {
                        ui.add_space(6.0);
                        ui.label(
                            egui::RichText::new(if is_zh {
                                "请先在「① 导入模型」中加载 OBJ / glTF / GLB，再放置吸声件或装配音箱。"
                            } else {
                                "Import an OBJ / glTF / GLB model in ① Import first before placing acoustic elements or rigging speakers."
                            })
                            .small()
                            .color(egui::Color32::from_rgb(252, 211, 77)),
                        );
                        ui.add_space(6.0);
                        if ui
                            .button(if is_zh {
                                "📂 前往 ① 导入模型"
                            } else {
                                "📂 Go to ① Import Model"
                            })
                            .clicked()
                        {
                            hud.baker_tab = BakerTab::Import;
                        }
                    } else {
                        requested_tool = draw_acoustic_elements_ui(ui, &mut elements, is_zh);
                        ui.separator();
                        if editor.baker_rigs_ready_for_rev != Some(import_state.revision) {
                            ui.label(
                                egui::RichText::new(if is_zh {
                                    "ℹ 为防止 CR4/Renderer 音箱串入当前导入模型，音箱视觉默认隐藏；启用装配模式时将按导入模型包围盒自动适配（不污染 Renderer 原布局）。"
                                } else {
                                    "ℹ Renderer speakers stay hidden inside imported models to prevent bleed-through. Entering Assembly Mode fits preview rigs inside this model's bounds without altering Renderer."
                                })
                                .small()
                                .color(egui::Color32::from_rgb(148, 163, 184)),
                            );
                        }
                        let rig_tool = draw_assembly_editor_ui(
                            ui,
                            &mut editor,
                            &mut audio,
                            &mut player,
                            &room.0,
                            &spatial_query,
                            &mut painter,
                            &mut elements,
                            is_zh,
                        );
                        if rig_tool.is_some() {
                            requested_tool = rig_tool;
                        }
                    }
                }
                BakerTab::Bake => {
                    if let Some(snap_path) =
                        draw_baker_ui(ui, &mut baker, &painter, &elements, is_zh)
                    {
                        baker.pending_open_in_renderer = Some(snap_path);
                        next_mode.set(AppMode::Renderer);
                    }
                }
            }
            if let Some(tool) = requested_tool {
                let effective_tool = if !has_import && tool != BakerTool::Navigate {
                    BakerTool::Navigate
                } else {
                    tool
                };
                if effective_tool == BakerTool::RigSpeakers
                    && has_import
                    && editor.baker_rigs_ready_for_rev != Some(import_state.revision)
                {
                    if let Some(imp) = import_state.imported.as_ref() {
                        audio.preview_fit_rigs_for_imported_bbox(
                            imp.preflight.bbox_min,
                            imp.preflight.bbox_max,
                        );
                    }
                    editor.baker_rigs_ready_for_rev = Some(import_state.revision);
                    if editor.selected_rig_idx.is_none() && !audio.rigs.is_empty() {
                        editor.selected_rig_idx = Some(0);
                    }
                }
                hud.baker_tool = effective_tool;
                sync_workspace_mode_and_tool(
                    &hud,
                    &mut editor,
                    &mut painter,
                    &mut elements,
                    &mut preflight,
                );
            }
            } // ── end Baker ──

            if current_mode == AppMode::Renderer {
            ui.separator();
            ui.label(
                egui::RichText::new(if is_zh {
                    "AR 立体显示与画质 (F10 / F11)"
                } else {
                    "AR Stereo Display & Quality (F10 / F11)"
                })
                .strong(),
            );
            ui.horizontal_wrapped(|ui| {
                for mode in [StereoMode::Mono, StereoMode::SbsFull, StereoMode::SbsHalf] {
                    if ui
                        .selectable_label(stereo.mode == mode, mode.label())
                        .clicked()
                    {
                        stereo.mode = mode;
                    }
                }
            });
            ui.horizontal(|ui| {
                let fs_label = match (stereo.fullscreen, is_zh) {
                    (true, true) => "退出全屏 (F11)",
                    (false, true) => "无边框全屏 (F11)",
                    (true, false) => "Exit Fullscreen (F11)",
                    (false, false) => "Borderless Fullscreen (F11)",
                };
                if ui.button(fs_label).clicked() {
                    stereo.fullscreen = !stereo.fullscreen;
                }
            });
            if stereo.mode.is_sbs() {
                ui.add(egui::Slider::new(&mut stereo.ipd_mm, 55.0..=72.0).text(if is_zh {
                    "瞳距 IPD (mm)"
                } else {
                    "IPD (mm)"
                }));
                ui.add(
                    egui::Slider::new(&mut stereo.focus_dist_m, 1.0..=12.0).text(if is_zh {
                        "汇聚距离 (m)"
                    } else {
                        "Convergence (m)"
                    }),
                );
            }
            ui.add(
                egui::Slider::new(&mut stereo.fov_deg, 45.0..=95.0).text(if is_zh {
                    "垂直 FOV (°)"
                } else {
                    "Vertical FOV (°)"
                }),
            );
            ui.horizontal_wrapped(|ui| {
                ui.label(if is_zh { "画质:" } else { "Quality:" });
                for q in [QualityPreset::Low, QualityPreset::Balanced, QualityPreset::High] {
                    if ui.selectable_label(stereo.quality == q, q.label(is_zh)).clicked() {
                        stereo.quality = q;
                    }
                }
            });

            ui.separator();
            ui.checkbox(
                &mut hud.show_wireframe,
                if is_zh {
                    "显示声源与座位辅助线"
                } else {
                    "Show Source & Seat Gizmos"
                },
            );
            } // ── end Renderer-only（AR 立体显示与画质）──
            if !sticky_materials_layout {
                ui.small(match (current_mode, is_zh) {
                    (AppMode::Baker, true) => {
                        "WASD+E/Q/Space/C: 自由飞行 · Alt: 3×加速 · 右键拖拽: 转向 · F: 聚焦 · Ctrl+A/Esc/Ctrl+Z · H: HUD"
                    }
                    (AppMode::Baker, false) => {
                        "WASD+E/Q/Space/C: Free Fly · Alt: 3× · RMB drag: Look · F: Focus · Ctrl+A/Esc/Ctrl+Z · H: HUD"
                    }
                    (AppMode::Renderer, true) => {
                        "WASD: 漫游 · Shift: 微调 · 拖拽/方向键: 环视 · F: 落座 · F10: SBS 3D · F11: 全屏 · H: HUD"
                    }
                    (AppMode::Renderer, false) => {
                        "WASD: Walk · Shift: Precision · Drag/Arrows: Look · F: Sit · F10: SBS 3D · F11: Fullscreen · H: HUD"
                    }
                });
            }
        });
}

/// 顶层 `🛠 Baker` / `🎧 Renderer` 两个**大号高对比互斥**模式按钮。
/// 仅返回目标 `AppMode`（由调用方写入 `NextState<AppMode>`），不直接改任何布尔状态。
fn draw_workspace_mode_bar(
    ui: &mut egui::Ui,
    current_mode: AppMode,
    is_zh: bool,
) -> Option<AppMode> {
    let mut requested = None;
    let avail = ui.available_width().max(220.0);
    let btn_w = ((avail - 10.0) * 0.5).clamp(96.0, 260.0);
    ui.horizontal(|ui| {
        for mode in [AppMode::Baker, AppMode::Renderer] {
            let active = current_mode == mode;
            let (fill, stroke_color, text_color) = if active {
                (
                    egui::Color32::from_rgb(24, 148, 196),
                    egui::Color32::from_rgb(165, 235, 255),
                    egui::Color32::from_rgb(6, 14, 22),
                )
            } else {
                (
                    egui::Color32::from_rgb(42, 49, 58),
                    egui::Color32::from_rgb(74, 85, 99),
                    egui::Color32::from_rgb(226, 232, 240),
                )
            };
            let resp = ui
                .add_sized(
                    [btn_w, 48.0],
                    egui::Button::new(
                        egui::RichText::new(mode.button_label())
                            .size(16.0)
                            .strong()
                            .color(text_color),
                    )
                    .fill(fill)
                    .stroke(egui::Stroke::new(if active { 2.0 } else { 1.0 }, stroke_color))
                    .corner_radius(9.0),
                )
                .on_hover_text(mode.label(is_zh));
            if resp.clicked() && !active {
                requested = Some(mode);
            }
        }
    });
    requested
}

/// 紧跟顶层模式栏的显式运行时状态徽标：清楚呈现 Baker 离线停机 vs Renderer 实时音频运行态。
fn draw_runtime_mode_badge(
    ui: &mut egui::Ui,
    current_mode: AppMode,
    audio: &mut AudioBridge,
    is_zh: bool,
) {
    ui.add_space(4.0);
    match current_mode {
        AppMode::Baker => {
            egui::Frame::new()
                .fill(egui::Color32::from_rgba_unmultiplied(45, 52, 64, 220))
                .stroke(egui::Stroke::new(1.0, egui::Color32::from_rgb(148, 163, 184)))
                .corner_radius(6.0)
                .inner_margin(egui::Margin::symmetric(8, 5))
                .show(ui, |ui| {
                    ui.label(
                        egui::RichText::new(if is_zh {
                            "⏸ 实时音频引擎已停止（Baker 离线构建模式）"
                        } else {
                            "⏸ Live Audio Stopped (Baker Offline Mode)"
                        })
                        .small()
                        .strong()
                        .color(egui::Color32::from_rgb(226, 232, 240)),
                    );
                });
        }
        AppMode::Renderer => {
            if let Some(s) = audio.session.as_ref() {
                let text = if is_zh {
                    format!(
                        "▶ 实时音频运行中 · {} ({:.0} Hz)",
                        s.device_name(),
                        s.device_fs()
                    )
                } else {
                    format!(
                        "▶ Live Audio Active · {} ({:.0} Hz)",
                        s.device_name(),
                        s.device_fs()
                    )
                };
                egui::Frame::new()
                    .fill(egui::Color32::from_rgba_unmultiplied(20, 62, 42, 220))
                    .stroke(egui::Stroke::new(1.0, egui::Color32::from_rgb(74, 222, 128)))
                    .corner_radius(6.0)
                    .inner_margin(egui::Margin::symmetric(8, 5))
                    .show(ui, |ui| {
                        ui.label(
                            egui::RichText::new(text)
                                .small()
                                .strong()
                                .color(egui::Color32::from_rgb(187, 247, 208)),
                        );
                    });
            } else if audio.no_audio {
                egui::Frame::new()
                    .fill(egui::Color32::from_rgba_unmultiplied(55, 52, 42, 220))
                    .stroke(egui::Stroke::new(1.0, egui::Color32::from_rgb(251, 191, 36)))
                    .corner_radius(6.0)
                    .inner_margin(egui::Margin::symmetric(8, 5))
                    .show(ui, |ui| {
                        ui.label(
                            egui::RichText::new(if is_zh {
                                "🔇 实时音频已禁用 (--no-audio)"
                            } else {
                                "🔇 Live Audio Disabled (--no-audio)"
                            })
                            .small()
                            .strong()
                            .color(egui::Color32::from_rgb(254, 240, 138)),
                        );
                    });
            } else {
                egui::Frame::new()
                    .fill(egui::Color32::from_rgba_unmultiplied(78, 28, 32, 220))
                    .stroke(egui::Stroke::new(1.0, egui::Color32::from_rgb(248, 113, 113)))
                    .corner_radius(6.0)
                    .inner_margin(egui::Margin::symmetric(8, 5))
                    .show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                egui::RichText::new(if is_zh {
                                    "⚠ 音频会话已降级"
                                } else {
                                    "⚠ Live Audio Degraded"
                                })
                                .small()
                                .strong()
                                .color(egui::Color32::from_rgb(254, 202, 202)),
                            );
                            if ui
                                .small_button(if is_zh { "重试" } else { "Retry" })
                                .clicked()
                            {
                                let _ = audio.retry_audio_session();
                            }
                        });
                    });
            }
        }
    }
    ui.add_space(4.0);
}

/// Renderer 顶部紧凑的「已烘焙房间 / A-B 试听」与共享烘焙产物目录栏：
/// 合并展示本会话 `BakeSnapshot` 与磁盘扫描到的 `.sabundle`（按规范路径去重），支持异步非阻塞加载。
fn draw_renderer_ab_audition_bar(
    ui: &mut egui::Ui,
    baker: &mut BakerSidecar,
    audio: &AudioBridge,
    startup_room: &crate::room_pack::LoadedRoom,
    is_zh: bool,
) {
    ui.label(
        egui::RichText::new(if is_zh {
            "已烘焙房间 / A-B 实时试听"
        } else {
            "Baked Room / A-B Audition"
        })
        .small()
        .strong()
        .color(egui::Color32::from_rgb(165, 235, 255)),
    );

    // 1. 显式共享 Baker 烘焙产物目录选择（TextEdit + Browse… + Scan/刷新；M5：单 .sabundle 选择不污染 Baker out_dir）
    let mut trigger_rescan = false;
    ui.horizontal(|ui| {
        ui.label(
            egui::RichText::new(if is_zh { "烘焙产物目录:" } else { "Artifacts dir:" }).small(),
        );
        let resp = ui.add(
            egui::TextEdit::singleline(&mut baker.artifacts_dir)
                .desired_width(135.0)
                .hint_text("rart_bake_out"),
        );
        if resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
            trigger_rescan = true;
        }
        if ui
            .small_button(if is_zh { "浏览…" } else { "Browse…" })
            .on_hover_text(if is_zh {
                "选择 Baker 输出目录或单个 .sabundle 文件夹"
            } else {
                "Pick Baker artifacts folder or a single .sabundle directory"
            })
            .clicked()
        {
            if let Some(dir) = pick_directory(
                if is_zh {
                    "选择烘焙产物目录"
                } else {
                    "Pick Baker Artifacts Directory"
                },
                &baker.artifacts_dir,
            ) {
                baker.artifacts_dir = dir;
                trigger_rescan = true;
            }
        }
        if ui
            .small_button(if is_zh { "刷新" } else { "Scan" })
            .clicked()
        {
            trigger_rescan = true;
        }
    });
    if trigger_rescan {
        let dir = baker.artifacts_dir.clone();
        baker.set_artifacts_dir(dir);
    }
    if let Some(ref loading) = baker.disk_loading_label {
        ui.colored_label(
            egui::Color32::from_rgb(147, 197, 253),
            egui::RichText::new(if is_zh {
                format!("⏳ 正在加载 {loading}…")
            } else {
                format!("⏳ Loading {loading}…")
            })
            .small(),
        );
    } else if let Some(ref st) = baker.disk_scan_status {
        let col = if baker.disk_scan_dir_missing {
            egui::Color32::from_rgb(251, 191, 36)
        } else {
            egui::Color32::from_rgb(148, 163, 184)
        };
        ui.colored_label(col, egui::RichText::new(st).small());
    }
    if let Some(ref err) = baker.disk_scan_error {
        ui.colored_label(
            egui::Color32::from_rgb(248, 113, 113),
            egui::RichText::new(err).small(),
        );
    }

    // 2. 合并展示：原始房间 + 本会话快照（含 T20/质量告警）+ 磁盘去重产物（异步加载）
    let mut requested: Option<RendererBundleSwitch> = None;
    let active_bundle_canon = std::fs::canonicalize(&audio.active_bundle_path).ok();
    let snap_canons: Vec<Option<std::path::PathBuf>> = baker
        .snapshots
        .iter()
        .map(|s| std::fs::canonicalize(&s.bundle_path).ok())
        .collect();

    ui.horizontal_wrapped(|ui| {
        let orig_active = audio.is_startup_bundle && baker.active_audition.is_none();
        let orig_lbl = if is_zh {
            format!("{} 原始房间", if orig_active { "▶" } else { "▷" })
        } else {
            format!("{} Original Room", if orig_active { "▶" } else { "▷" })
        };
        if ui
            .selectable_label(orig_active, orig_lbl)
            .on_hover_text(startup_room.bundle_path.display().to_string())
            .clicked()
            && !orig_active
        {
            requested = Some(RendererBundleSwitch::StartupRoom);
        }

        // 本会话烘焙快照（保留 T20 / 逃逸光线 / 质量告警富信息）
        for (i, snap) in baker.snapshots.iter().enumerate() {
            let active = baker.active_audition == Some(i);
            let head = if active { "▶" } else { "▷" };
            let warn = if snap.t60_gate_ok == Some(false) { " ⚠" } else { "" };
            let t1k = if snap.t20_s[3].is_finite() {
                format!(" · {:.2}s", snap.t20_s[3])
            } else {
                String::new()
            };
            let label = format!("{head} #{} ({}){t1k}{warn}", i, snap.label);
            if ui
                .selectable_label(active, label)
                .on_hover_text(format!(
                    "{}\n{}",
                    snap.summary(is_zh),
                    snap.bundle_path.display()
                ))
                .clicked()
                && !active
            {
                requested = Some(RendererBundleSwitch::SnapshotPath(snap.bundle_path.clone()));
            }
        }

        // 磁盘扫描产物（按规范路径去除与本会话快照重复的项）
        for entry in &baker.disk_bundles {
            let dup_in_snaps = baker.snapshots.iter().enumerate().any(|(si, s)| {
                entry
                    .canonical_path
                    .as_ref()
                    .zip(snap_canons[si].as_ref())
                    .map(|(a, b)| a == b)
                    .unwrap_or_else(|| s.bundle_path == entry.path)
            });
            if dup_in_snaps {
                continue;
            }
            let active = active_bundle_canon
                .as_ref()
                .zip(entry.canonical_path.as_ref())
                .map(|(a, b)| a == b)
                .unwrap_or_else(|| {
                    baker.active_disk_bundle_path.as_ref() == Some(&entry.path)
                        || audio.active_bundle_path == entry.path
                });
            let head = if active { "▶" } else { "▷" };
            let tris_tag = entry
                .num_triangles
                .map(|t| format!(" · {t} tris"))
                .unwrap_or_default();
            let disp = entry.display_name().to_string();
            let label = format!("{head} {disp}{tris_tag}");
            if ui
                .selectable_label(active, label)
                .on_hover_text(format!(
                    "{}: {}",
                    if is_zh { "加载试听" } else { "Load & audition" },
                    entry.path.display()
                ))
                .clicked()
                && !active
            {
                requested = Some(RendererBundleSwitch::DiskBundle(entry.path.clone(), disp));
            }
        }

        if baker.snapshots.len() >= 2
            && ui
                .small_button(if is_zh { "切换 A/B" } else { "Switch A/B" })
                .clicked()
        {
            if let Some(target_path) = baker.next_ab_snapshot_path() {
                requested = Some(RendererBundleSwitch::SnapshotPath(target_path));
            }
        }
    });
    if let Some(sw) = requested {
        baker.pending_renderer_switch = Some(sw);
    }
    if let Some(err) = baker.error.clone() {
        ui.colored_label(egui::Color32::from_rgb(251, 191, 36), err);
    }
}

/// Baker 顶部 4 个**互斥** 3D 左键工具按钮（[H3] 未导入模型前禁用 PaintFaces / PlaceElements / RigSpeakers）。
///
/// 只要用户点了任意可用工具按钮就返回 `true`（**包括重复点击当前工具**）——
/// 调用方据此无条件调用 [`sync_workspace_mode_and_tool`]，从而把任何"面板偷偷改过
/// `painter.enabled` / `elements.armed` / `editor.enabled`"留下的陈旧状态当场治愈。
fn draw_baker_tool_bar(
    ui: &mut egui::Ui,
    hud: &mut HudState,
    has_import: bool,
    is_zh: bool,
) -> bool {
    let mut clicked = false;
    let avail = ui.available_width().max(260.0);
    let btn_w = ((avail - 18.0) / 4.0).clamp(58.0, 160.0);
    let need_import_tip = if is_zh {
        "请先导入模型"
    } else {
        "Import a model first"
    };
    ui.horizontal_wrapped(|ui| {
        for tool in BakerTool::ALL {
            let enabled = has_import || tool == BakerTool::Navigate;
            let active = hud.baker_tool == tool;
            let (fill, text_color) = if !enabled {
                (
                    egui::Color32::from_rgb(34, 38, 46),
                    egui::Color32::from_rgb(100, 110, 124),
                )
            } else if active {
                (
                    egui::Color32::from_rgb(214, 152, 22),
                    egui::Color32::from_rgb(18, 14, 6),
                )
            } else {
                (
                    egui::Color32::from_rgb(46, 52, 62),
                    egui::Color32::from_rgb(214, 222, 232),
                )
            };
            let resp = ui
                .add_enabled(
                    enabled,
                    egui::Button::new(
                        egui::RichText::new(tool.label(is_zh))
                            .size(13.5)
                            .strong()
                            .color(text_color),
                    )
                    .fill(fill)
                    .corner_radius(7.0)
                    .min_size(egui::vec2(btn_w, 34.0)),
                )
                .on_disabled_hover_text(need_import_tip);
            if resp.clicked() {
                hud.baker_tool = tool;
                clicked = true;
            }
        }
    });
    clicked
}

/// Baker 的 4 个干净子标签页（①导入 / ②材质 / ③构件与音箱 / ④烘焙）。
fn draw_baker_tab_bar(ui: &mut egui::Ui, hud: &mut HudState, is_zh: bool) {
    ui.horizontal_wrapped(|ui| {
        for tab in BakerTab::ALL {
            if ui
                .selectable_label(hud.baker_tab == tab, tab.label(is_zh))
                .clicked()
            {
                hud.baker_tab = tab;
            }
        }
    });
}

/// 原生文件「打开」对话框（桌面端）；WASM 目标没有原生对话框，按钮退化为纯文本框输入。
#[cfg(not(target_arch = "wasm32"))]
fn browse_for_file(title: &str, extensions: &[&str], current: &str) -> Option<String> {
    // 单个「Supported files」过滤器覆盖 `*.obj;*.glb;*.gltf`（或 `*.json`），
    // 用户一次就能看到全部可用模型，不必逐个扩展名切换下拉项。
    let mut dialog = rfd::FileDialog::new()
        .set_title(title)
        .add_filter("Supported files", extensions);
    let start = crate::import::sanitize_path_input(current);
    if !start.is_empty() {
        let p = std::path::Path::new(&start);
        let dir = if p.is_dir() {
            Some(p.to_path_buf())
        } else {
            p.parent().map(|d| d.to_path_buf()).filter(|d| d.is_dir())
        };
        if let Some(dir) = dir {
            dialog = dialog.set_directory(dir);
        }
    }
    dialog
        .pick_file()
        .map(|p| p.to_string_lossy().into_owned())
}

/// 原生文件「保存」对话框（桌面端）。
#[cfg(not(target_arch = "wasm32"))]
fn browse_for_save(title: &str, file_name: &str, extensions: &[&str], current: &str) -> Option<String> {
    let mut dialog = rfd::FileDialog::new()
        .set_title(title)
        .set_file_name(file_name)
        .add_filter("Supported files", extensions);
    let start = crate::import::sanitize_path_input(current);
    if !start.is_empty() {
        let p = std::path::Path::new(&start);
        let dir = if p.is_dir() {
            Some(p.to_path_buf())
        } else {
            p.parent().map(|d| d.to_path_buf()).filter(|d| d.is_dir())
        };
        if let Some(dir) = dir {
            dialog = dialog.set_directory(dir);
        }
    }
    dialog
        .save_file()
        .map(|p| p.to_string_lossy().into_owned())
}

#[cfg(target_arch = "wasm32")]
fn browse_for_file(_title: &str, _extensions: &[&str], _current: &str) -> Option<String> {
    None
}

/// 原生目录选择对话框（桌面端）。
#[cfg(not(target_arch = "wasm32"))]
fn pick_directory(title: &str, current: &str) -> Option<String> {
    let mut dialog = rfd::FileDialog::new().set_title(title);
    let start = crate::import::sanitize_path_input(current);
    if !start.is_empty() {
        let p = std::path::Path::new(&start);
        let dir = if p.is_dir() {
            Some(p.to_path_buf())
        } else {
            p.parent().map(|d| d.to_path_buf()).filter(|d| d.is_dir())
        };
        if let Some(dir) = dir {
            dialog = dialog.set_directory(dir);
        }
    }
    dialog
        .pick_folder()
        .map(|p| p.to_string_lossy().into_owned())
}

#[cfg(target_arch = "wasm32")]
fn pick_directory(_title: &str, _current: &str) -> Option<String> {
    None
}

#[cfg(target_arch = "wasm32")]
fn browse_for_save(
    _title: &str,
    _file_name: &str,
    _extensions: &[&str],
    _current: &str,
) -> Option<String> {
    None
}

fn os_virtual_audio_hint(is_zh: bool) -> &'static str {
    #[cfg(target_os = "windows")]
    {
        if is_zh {
            "提示: Windows 可安装 VB-Cable / Hi-Fi Cable 将任意播放器音频路由至此处。"
        } else {
            "Tip (Windows): Route apps via VB-Cable / Hi-Fi Cable virtual device."
        }
    }
    #[cfg(target_os = "macos")]
    {
        if is_zh {
            "提示: macOS 可安装 BlackHole 2ch / 16ch 虚拟声卡路由多声道音频。"
        } else {
            "Tip (macOS): Route multi-channel audio via BlackHole 2ch / 16ch."
        }
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        if is_zh {
            "提示: Linux 可通过 PipeWire 虚拟 Sink 将系统音频路由至此处。"
        } else {
            "Tip (Linux): Route app audio via PipeWire virtual sink."
        }
    }
}

fn draw_vu_meter_bar(ui: &mut egui::Ui, peak_dbfs: f32, muted: bool, is_zh: bool) {
    let desired = egui::vec2(86.0, 12.0);
    let (rect, resp) = ui.allocate_exact_size(desired, egui::Sense::hover());
    let painter = ui.painter();
    painter.rect_filled(rect, 3.0, egui::Color32::from_rgb(22, 26, 34));
    painter.rect_stroke(
        rect,
        3.0,
        egui::Stroke::new(1.0, egui::Color32::from_rgb(52, 60, 74)),
        egui::StrokeKind::Inside,
    );
    if !muted && peak_dbfs > -60.0 {
        let frac = ((peak_dbfs + 60.0) / 60.0).clamp(0.0, 1.0);
        let fill_w = (rect.width() - 2.0) * frac;
        let fill_rect = egui::Rect::from_min_size(
            egui::pos2(rect.left() + 1.0, rect.top() + 1.0),
            egui::vec2(fill_w.max(0.0), (rect.height() - 2.0).max(1.0)),
        );
        let color = if peak_dbfs > -3.0 {
            egui::Color32::from_rgb(248, 113, 113)
        } else if peak_dbfs > -12.0 {
            egui::Color32::from_rgb(251, 191, 36)
        } else {
            egui::Color32::from_rgb(74, 222, 128)
        };
        painter.rect_filled(fill_rect, 2.0, color);
    }
    let tip = if muted {
        if is_zh { "已静音" } else { "Muted" }.to_string()
    } else if peak_dbfs <= -119.0 {
        "-∞ dBFS".to_string()
    } else {
        format!("{peak_dbfs:.1} dBFS")
    };
    resp.on_hover_text(tip);
}

fn draw_live_virtual_audio_ui(ui: &mut egui::Ui, audio: &mut AudioBridge, is_zh: bool) {
    ui.add_space(2.0);
    // 1. 输入设备下拉框 + 刷新按钮
    let current_dev_label = match &audio.selected_input_device {
        Some(name) => name.clone(),
        None => {
            if is_zh {
                "(系统默认输入设备)".into()
            } else {
                "(System Default Input)".into()
            }
        }
    };
    ui.horizontal(|ui| {
        egui::ComboBox::from_id_salt("live_input_device_combo")
            .selected_text(current_dev_label)
            .width(210.0)
            .show_ui(ui, |ui| {
                let def_lbl = if is_zh {
                    "(系统默认输入设备)"
                } else {
                    "(System Default Input)"
                };
                if ui
                    .selectable_label(audio.selected_input_device.is_none(), def_lbl)
                    .clicked()
                {
                    audio.selected_input_device = None;
                }
                for dev in &audio.available_input_devices {
                    let selected = audio.selected_input_device.as_deref() == Some(dev.name.as_str());
                    let tag = if dev.is_default { " ★" } else { "" };
                    let text = format!("{} ({}ch){}", dev.name, dev.max_channels, tag);
                    if ui.selectable_label(selected, text).clicked() {
                        audio.selected_input_device = Some(dev.name.clone());
                    }
                }
            });
        if ui
            .small_button(if is_zh { "刷新" } else { "Refresh" })
            .clicked()
        {
            audio.refresh_input_devices();
        }
    });

    // 2. 通道数选择 + 启动/停止按钮
    ui.horizontal_wrapped(|ui| {
        ui.label(egui::RichText::new(if is_zh { "通道:" } else { "Ch:" }).small());
        for opt in [None, Some(2usize), Some(6), Some(8), Some(12), Some(16)] {
            let lbl = match opt {
                None => if is_zh { "自动" } else { "Auto" }.to_string(),
                Some(n) => format!("{n}"),
            };
            if ui
                .selectable_label(audio.requested_input_channels == opt, lbl)
                .clicked()
            {
                audio.requested_input_channels = opt;
            }
        }
    });

    ui.horizontal(|ui| {
        if audio.live_input_active {
            if ui
                .button(if is_zh {
                    "■ 停止实时输入"
                } else {
                    "■ Stop Live Input"
                })
                .clicked()
            {
                audio.stop_live_input();
            }
        } else if ui
            .button(if is_zh {
                "▶ 启动实时输入"
            } else {
                "▶ Start Live Input"
            })
            .clicked()
        {
            audio.start_live_input();
        }
        if let Some(ref lbl) = audio.live_input_device_label {
            if audio.live_input_active {
                ui.label(
                    egui::RichText::new(lbl)
                        .small()
                        .color(egui::Color32::from_rgb(134, 239, 172)),
                );
            }
        }
    });

    ui.label(
        egui::RichText::new(os_virtual_audio_hint(is_zh))
            .small()
            .color(egui::Color32::from_rgb(156, 163, 175)),
    );

    if let Some(ref err) = audio.live_input_error {
        ui.colored_label(egui::Color32::from_rgb(248, 113, 113), err);
    }

    // 3. 实时 ASRC 健康遥测
    let live_stats = audio.live_input_stats();
    let mut active_in_ch = 0usize;
    if let Some(ref st) = live_stats {
        if st.is_active() {
            let in_fs = st.input_fs_hz.load(Ordering::Relaxed);
            let in_ch = st.input_channels.load(Ordering::Relaxed) as usize;
            active_in_ch = in_ch;
            let fill_pct = st.fill_permille.load(Ordering::Relaxed) as f32 * 0.1;
            let ppm = st.asrc_drift_ppm.load(Ordering::Relaxed);
            let u = st.underruns.load(Ordering::Relaxed);
            let o = st.overruns.load(Ordering::Relaxed);
            let col = if u > 0 || o > 0 {
                egui::Color32::from_rgb(248, 113, 113)
            } else if !(10.0..=85.0).contains(&fill_pct) {
                egui::Color32::from_rgb(251, 191, 36)
            } else {
                egui::Color32::from_rgb(134, 239, 172)
            };
            let asrc_line = if is_zh {
                format!(
                    "输入: {} Hz · {} 声道 | 水位: {:.1}% | ASRC: {:+} ppm | 欠/溢: {}/{}",
                    in_fs, in_ch, fill_pct, ppm, u, o
                )
            } else {
                format!(
                    "Input: {} Hz · {} ch | Fill: {:.1}% | ASRC: {:+} ppm | U/O: {}/{}",
                    in_fs, in_ch, fill_pct, ppm, u, o
                )
            };
            ui.colored_label(col, asrc_line);
        }
    }

    // 4. 可折叠通道路由矩阵 + 逐通道实时 VU 电平条
    egui::CollapsingHeader::new(if is_zh {
        "输入通道路由矩阵 (Channel Routing)"
    } else {
        "Channel Routing Matrix"
    })
    .id_salt("channel_routing_matrix_hdr")
    .default_open(true)
    .show(ui, |ui| {
        ui.horizontal(|ui| {
            if ui
                .small_button(if is_zh { "恢复 1:1 映射" } else { "Reset 1:1" })
                .clicked()
            {
                audio.reset_channel_routes_identity();
            }
        });
        let n_in_opts = active_in_ch
            .max(audio.requested_input_channels.unwrap_or(0))
            .max(audio.placements.len())
            .clamp(2, MAX_LIVE_SOURCES);
        let spk_ids: Vec<String> = audio.placements.iter().map(|p| p.id.clone()).collect();
        let mut route_changes: Vec<(usize, Option<u8>)> = Vec::new();

        egui::Grid::new("channel_routing_grid")
            .striped(true)
            .spacing([8.0, 4.0])
            .show(ui, |ui| {
                ui.strong(if is_zh { "扬声器" } else { "Speaker" });
                ui.strong(if is_zh { "输入通道" } else { "Input Ch" });
                ui.strong(if is_zh { "电平 (VU)" } else { "Level (VU)" });
                ui.end_row();

                for (src_idx, spk_id) in spk_ids.iter().enumerate() {
                    let cur = audio.channel_route(src_idx);
                    ui.label(spk_id);

                    let cur_txt = match cur {
                        Some(ch) => format!("Ch {}", ch + 1),
                        None => if is_zh { "静音" } else { "Mute" }.to_string(),
                    };
                    egui::ComboBox::from_id_salt(("route_ch_sel", src_idx))
                        .selected_text(cur_txt)
                        .width(74.0)
                        .show_ui(ui, |ui| {
                            let mute_lbl = if is_zh { "静音" } else { "Mute" };
                            if ui.selectable_label(cur.is_none(), mute_lbl).clicked() {
                                route_changes.push((src_idx, None));
                            }
                            for c in 0..n_in_opts {
                                let ch_u8 = c as u8;
                                if ui
                                    .selectable_label(cur == Some(ch_u8), format!("Ch {}", c + 1))
                                    .clicked()
                                {
                                    route_changes.push((src_idx, Some(ch_u8)));
                                }
                            }
                        });

                    let peak_db = cur
                        .and_then(|ch| {
                            live_stats
                                .as_ref()
                                .filter(|st| st.is_active())
                                .map(|st| st.channel_peak_dbfs(ch as usize))
                        })
                        .unwrap_or(-120.0);
                    draw_vu_meter_bar(ui, peak_db, cur.is_none(), is_zh);
                    ui.end_row();
                }
            });

        for (si, r) in route_changes {
            audio.set_channel_route(si, r);
        }
    });
}

fn draw_head_tracking_ui(
    ui: &mut egui::Ui,
    audio: &mut AudioBridge,
    player: &PlayerState,
    is_zh: bool,
) {
    let hdr_title = if is_zh {
        "头部追踪 (Head Tracking)"
    } else {
        "Head Tracking"
    };
    egui::CollapsingHeader::new(egui::RichText::new(hdr_title).strong())
        .id_salt("head_tracking_section")
        .default_open(false)
        .show(ui, |ui| {
            let base_yaw = player.yaw_rad.to_degrees() as f64;
            let mut picked_mode: Option<HeadTrackerMode> = None;
            ui.horizontal_wrapped(|ui| {
                for m in [
                    HeadTrackerMode::ExternalMouse,
                    HeadTrackerMode::Rp2040Serial,
                    HeadTrackerMode::OpenTrackUdp,
                    HeadTrackerMode::JsonlBridge,
                ] {
                    let active = audio.tracker_ui_mode == m;
                    if ui.selectable_label(active, m.label(is_zh)).clicked() {
                        picked_mode = Some(m);
                    }
                }
            });
            if let Some(m) = picked_mode {
                audio.tracker_ui_mode = m;
                if m == HeadTrackerMode::ExternalMouse
                    && audio.tracker_mode != HeadTrackerMode::ExternalMouse
                {
                    audio.connect_tracker(HeadTrackerMode::ExternalMouse, base_yaw);
                } else if m == HeadTrackerMode::Rp2040Serial
                    && audio.available_serial_ports.is_empty()
                {
                    audio.refresh_serial_ports();
                }
            }

            match audio.tracker_ui_mode {
                HeadTrackerMode::ExternalMouse => {
                    ui.label(
                        egui::RichText::new(if is_zh {
                            "当前使用鼠标拖拽与方向键控制视角及双耳 HRTF。"
                        } else {
                            "Using mouse drag & arrow keys for camera and binaural HRTF."
                        })
                        .small()
                        .color(egui::Color32::from_rgb(156, 163, 175)),
                    );
                }
                HeadTrackerMode::Rp2040Serial => {
                    let auto_lbl = if is_zh { "自动 (auto)" } else { "auto" };
                    let sel_txt = if audio.selected_serial_port.is_empty()
                        || audio.selected_serial_port == "auto"
                    {
                        auto_lbl.to_string()
                    } else {
                        audio.selected_serial_port.clone()
                    };
                    ui.horizontal(|ui| {
                        egui::ComboBox::from_id_salt("rp2040_port_combo")
                            .selected_text(sel_txt)
                            .width(155.0)
                            .show_ui(ui, |ui| {
                                if ui
                                    .selectable_label(audio.selected_serial_port == "auto", auto_lbl)
                                    .clicked()
                                {
                                    audio.selected_serial_port = "auto".into();
                                }
                                for port in &audio.available_serial_ports {
                                    if ui
                                        .selectable_label(
                                            audio.selected_serial_port == *port,
                                            port,
                                        )
                                        .clicked()
                                    {
                                        audio.selected_serial_port = port.clone();
                                    }
                                }
                            });
                        if ui
                            .small_button(if is_zh { "刷新" } else { "Refresh" })
                            .clicked()
                        {
                            audio.refresh_serial_ports();
                        }
                        if ui
                            .button(if is_zh { "连接" } else { "Connect" })
                            .clicked()
                        {
                            audio.connect_tracker(HeadTrackerMode::Rp2040Serial, base_yaw);
                        }
                    });
                }
                HeadTrackerMode::OpenTrackUdp => {
                    ui.horizontal(|ui| {
                        ui.label(if is_zh { "监听地址:" } else { "Bind:" });
                        ui.add(
                            egui::TextEdit::singleline(&mut audio.opentrack_bind_addr)
                                .desired_width(145.0),
                        );
                        if ui
                            .button(if is_zh { "连接" } else { "Connect" })
                            .clicked()
                        {
                            audio.connect_tracker(HeadTrackerMode::OpenTrackUdp, base_yaw);
                        }
                    });
                    ui.label(
                        egui::RichText::new("AITrack / SmoothTrack / TrackIR / UDP 4242")
                            .small()
                            .color(egui::Color32::from_rgb(156, 163, 175)),
                    );
                }
                HeadTrackerMode::JsonlBridge => {
                    ui.horizontal(|ui| {
                        if ui
                            .button(if is_zh { "连接 JSONL 管道" } else { "Connect JSONL" })
                            .clicked()
                        {
                            audio.connect_tracker(HeadTrackerMode::JsonlBridge, base_yaw);
                        }
                    });
                    ui.label(
                        egui::RichText::new(if is_zh {
                            "标准输入 JSONL 桥接（适配 mousepods / AirPods Pro CoreMotion）。"
                        } else {
                            "stdin JSONL pose bridge (mousepods / AirPods Pro CoreMotion)."
                        })
                        .small()
                        .color(egui::Color32::from_rgb(156, 163, 175)),
                    );
                }
            }

            if audio.tracker_ui_mode != audio.tracker_mode
                && audio.tracker_ui_mode != HeadTrackerMode::ExternalMouse
            {
                ui.label(
                    egui::RichText::new(if is_zh {
                        "（尚未连接 — 请点击上方“连接”按钮）"
                    } else {
                        "(Not connected yet — click Connect)"
                    })
                    .small()
                    .color(egui::Color32::from_rgb(251, 191, 36)),
                );
            }

            if let Some(ref st) = audio.tracker_status {
                if audio.tracker_mode != HeadTrackerMode::ExternalMouse {
                    ui.label(
                        egui::RichText::new(format!(
                            "{}: {}",
                            if is_zh { "当前驱动" } else { "Active" },
                            st
                        ))
                        .small()
                        .color(egui::Color32::from_rgb(134, 239, 172)),
                    );
                }
            }
            if let Some(ref err) = audio.tracker_error {
                ui.colored_label(egui::Color32::from_rgb(248, 113, 113), err);
            }

            if audio.is_hardware_tracker_active() {
                let hw_live = audio.is_hardware_tracker_live();
                if hw_live {
                    ui.label(
                        egui::RichText::new(if is_zh {
                            "头追已激活：拖拽/方向键旋转基础朝向，按 R 键归零"
                        } else {
                            "Tracker active: drag/arrows rotate base heading, R recenters"
                        })
                        .small()
                        .color(egui::Color32::from_rgb(134, 239, 172)),
                    );
                } else {
                    ui.colored_label(
                        egui::Color32::from_rgb(251, 191, 36),
                        if is_zh {
                            "头追等待/断流中（已自动回退鼠标控制）"
                        } else {
                            "Tracker waiting/stale (mouse fallback)"
                        },
                    );
                }

                if let Some(snap) = audio.tracker_snapshot() {
                    ui.add_space(2.0);
                    let stats_line = if is_zh {
                        format!(
                            "模式: {} | {:.0} Hz | 样本: {} (位姿: {})",
                            snap.mode,
                            snap.telemetry.sample_rate_hz,
                            snap.telemetry.samples,
                            snap.poses_emitted
                        )
                    } else {
                        format!(
                            "Mode: {} | {:.0} Hz | Samples: {} (Poses: {})",
                            snap.mode,
                            snap.telemetry.sample_rate_hz,
                            snap.telemetry.samples,
                            snap.poses_emitted
                        )
                    };
                    ui.label(stats_line);
                    if let Some(ref reason) = snap.degrade_reason {
                        ui.label(
                            egui::RichText::new(format!(
                                "{}: {}",
                                if is_zh { "状态提示" } else { "Status" },
                                reason
                            ))
                            .small()
                            .color(egui::Color32::from_rgb(251, 191, 36)),
                        );
                    }

                    // 静止零偏标定状态
                    match &snap.calibration_status {
                        CalibrationStatus::Idle => {}
                        CalibrationStatus::Collecting { progress, samples } => {
                            let txt = if is_zh {
                                format!(
                                    "静止零偏标定中，请保持不动: {:.0}% ({} 帧)",
                                    progress * 100.0,
                                    samples
                                )
                            } else {
                                format!(
                                    "Stationary bias calib (hold still): {:.0}% ({} frames)",
                                    progress * 100.0,
                                    samples
                                )
                            };
                            ui.colored_label(egui::Color32::from_rgb(251, 191, 36), txt);
                        }
                        CalibrationStatus::Completed {
                            gyro_rms_dps,
                            accel_norm_g,
                            ..
                        } => {
                            ui.colored_label(
                                egui::Color32::from_rgb(134, 239, 172),
                                format!(
                                    "{} (RMS {:.2} dps, |a|={:.2}g)",
                                    if is_zh { "零偏标定完成" } else { "Bias calib OK" },
                                    gyro_rms_dps,
                                    accel_norm_g
                                ),
                            );
                        }
                        CalibrationStatus::Rejected { reason } => {
                            ui.colored_label(egui::Color32::from_rgb(248, 113, 113), reason);
                        }
                    }

                    // 点头安装轴系标定状态
                    let pitch_collecting = matches!(
                        snap.pitch_axis_status,
                        PitchAxisCalibrationStatus::Collecting { .. }
                    );
                    match &snap.pitch_axis_status {
                        PitchAxisCalibrationStatus::Idle => {}
                        PitchAxisCalibrationStatus::Collecting {
                            progress_deg,
                            samples,
                        } => {
                            let txt = if is_zh {
                                format!(
                                    "点头轴系标定中（请先向前低头 30° 再抬头）: {:.1}° ({} 帧)",
                                    progress_deg, samples
                                )
                            } else {
                                format!(
                                    "Pitch-axis calib (nod down ~30° then up): {:.1}° ({} frames)",
                                    progress_deg, samples
                                )
                            };
                            ui.colored_label(egui::Color32::from_rgb(251, 191, 36), txt);
                        }
                        PitchAxisCalibrationStatus::Completed(res) => {
                            let txt = if is_zh {
                                format!(
                                    "安装轴系标定完成 ({:.1}°, 平面度 {:.0}%)",
                                    res.excursion_deg,
                                    res.planarity * 100.0
                                )
                            } else {
                                format!(
                                    "Mount pitch-axis calib OK ({:.1}°, planarity {:.0}%)",
                                    res.excursion_deg,
                                    res.planarity * 100.0
                                )
                            };
                            ui.colored_label(egui::Color32::from_rgb(134, 239, 172), txt);
                        }
                        PitchAxisCalibrationStatus::Rejected { reason } => {
                            ui.colored_label(egui::Color32::from_rgb(248, 113, 113), reason);
                        }
                    }

                    ui.horizontal_wrapped(|ui| {
                        if ui
                            .small_button(if is_zh { "归零 (R)" } else { "Recenter (R)" })
                            .clicked()
                        {
                            audio.recenter_tracker();
                        }
                        if ui
                            .small_button(if is_zh {
                                "静止零偏标定 (2s)"
                            } else {
                                "Stationary Bias Calib (2s)"
                            })
                            .clicked()
                        {
                            audio.start_tracker_bias_calibration(2.0, true);
                        }
                        if pitch_collecting {
                            if ui
                                .small_button(if is_zh {
                                    "完成点头标定"
                                } else {
                                    "Finish Pitch-Axis"
                                })
                                .clicked()
                            {
                                audio.finish_tracker_pitch_axis_calibration();
                            }
                            if ui
                                .small_button(if is_zh { "取消" } else { "Cancel" })
                                .clicked()
                            {
                                audio.cancel_tracker_pitch_axis_calibration();
                            }
                        } else if ui
                            .small_button(if is_zh {
                                "点头安装轴标定"
                            } else {
                                "Pitch-Axis Mount Calib"
                            })
                            .clicked()
                        {
                            audio.start_tracker_pitch_axis_calibration();
                        }
                    });
                }
            }
        });
}

fn draw_assembly_editor_ui(
    ui: &mut egui::Ui,
    editor: &mut AssemblyEditorState,
    audio: &mut AudioBridge,
    player: &mut PlayerState,
    room: &crate::room_pack::LoadedRoom,
    spatial_query: &SpatialQuery,
    painter: &mut FacePainterState,
    elements: &mut AcousticElementState,
    is_zh: bool,
) -> Option<BakerTool> {
    // [MEDIUM-4] 只表达"用户想要哪个 Baker 工具"，绝不再直接写 `editor.enabled`。
    let mut requested: Option<BakerTool> = None;
    let hdr_title = if is_zh {
        "扬声器装配与支架编辑 (Assembly Mode)"
    } else {
        "Assembly & Rig Editor (Phase 2)"
    };
    egui::CollapsingHeader::new(egui::RichText::new(hdr_title).strong())
        .id_salt("assembly_rig_editor_section")
        .default_open(editor.enabled)
        .show(ui, |ui| {
            // 1. 装配模式总开关
            let toggle_txt = if is_zh {
                if editor.enabled {
                    "退出装配编辑模式"
                } else {
                    "启用装配编辑模式 (LMB 拾取/拖拽 · RMB 环视)"
                }
            } else {
                if editor.enabled {
                    "Exit Assembly Mode"
                } else {
                    "Assembly Mode (LMB: Pick/Gizmo · RMB: Look)"
                }
            };
            if ui.button(toggle_txt).clicked() {
                if editor.enabled {
                    requested = Some(BakerTool::Navigate);
                } else {
                    requested = Some(BakerTool::RigSpeakers);
                    // 真正 enable 由调用方的 `sync_workspace_mode_and_tool` 完成，
                    // 这里先把默认选中 rig 准备好，下一帧即可直接拖拽。
                    if editor.selected_rig_idx.is_none() && !audio.rigs.is_empty() {
                        editor.selected_rig_idx = Some(0);
                    }
                }
            }
            if !editor.enabled {
                editor.surface_snap_armed = false;
            }

            if editor.enabled {
                // 2. Gizmo 模式 + 吸附 + 镜像开关
                ui.horizontal_wrapped(|ui| {
                    for mode in [EditorGizmoMode::Translate, EditorGizmoMode::Rotate] {
                        if ui
                            .selectable_label(editor.gizmo_mode == mode, mode.label(is_zh))
                            .clicked()
                        {
                            editor.gizmo_mode = mode;
                        }
                    }
                });
                ui.horizontal_wrapped(|ui| {
                    ui.checkbox(
                        &mut editor.snapping,
                        if is_zh { "步进吸附 (5cm / 5°)" } else { "Snap (5cm / 5°)" },
                    );
                    ui.checkbox(
                        &mut editor.mirror_edit,
                        if is_zh { "左右镜像联动 (Mirror L/R)" } else { "Mirror L/R" },
                    );
                });

                // 3. 快捷操作栏
                let can_add_rig = audio.rigs.len() < MAX_LIVE_SOURCES;
                let cap_tip = if is_zh {
                    format!("已达实时声源上限（{MAX_LIVE_SOURCES} 只）")
                } else {
                    format!("Max live sources reached ({MAX_LIVE_SOURCES})")
                };
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .small_button(if is_zh { "全部瞄准 MP1" } else { "Aim All → MP1" })
                        .clicked()
                    {
                        audio.aim_all_rigs_at_mp1();
                    }
                    let add_mon_clicked = ui
                        .add_enabled_ui(can_add_rig, |ui| {
                            ui.small_button(if is_zh { "+ 添加监听" } else { "+ Add Monitor" })
                        })
                        .inner
                        .on_disabled_hover_text(&cap_tip)
                        .clicked();
                    if add_mon_clicked {
                        let mp1 = audio.mp1_target_rart();
                        let fwd = audio.stage_fwd_rart();
                        let anchor = [
                            mp1[0] - fwd[0] * 2.5,
                            mp1[1] - fwd[1] * 2.5,
                            audio.mp1_floor_z_rart(),
                        ];
                        let mount = MountAssembly::FloorStand {
                            anchor_rart: anchor,
                            stand_height_m: 0.85,
                            yaw_deg: 0.0,
                            tilt_deg: 0.0,
                            base_radius_m: 0.24,
                        };
                        if let Some(new_idx) =
                            audio.add_rig_uncommitted(mount, SpeakerRole::FullRange)
                        {
                            constrain_rig_to_room(&mut audio.rigs[new_idx], None, spatial_query);
                            audio.sync_rigs_to_audio(0.080);
                            editor.selected_rig_idx = Some(new_idx);
                        }
                    }
                    let add_sub_clicked = ui
                        .add_enabled_ui(can_add_rig, |ui| {
                            ui.small_button(if is_zh { "+ 添加超低" } else { "+ Add Sub" })
                        })
                        .inner
                        .on_disabled_hover_text(&cap_tip)
                        .clicked();
                    if add_sub_clicked {
                        let mp1 = audio.mp1_target_rart();
                        let fwd = audio.stage_fwd_rart();
                        let ac_pos = [
                            mp1[0] - fwd[0] * 3.0,
                            mp1[1] - fwd[1] * 3.0 + 1.0,
                            audio.mp1_floor_z_rart() + 0.28,
                        ];
                        let mount = MountAssembly::FreeMount {
                            acoustic_pos_rart: ac_pos,
                            yaw_deg: 0.0,
                            pitch_deg: 0.0,
                            roll_deg: 0.0,
                        };
                        if let Some(new_idx) =
                            audio.add_rig_uncommitted(mount, SpeakerRole::CompactSubwoofer)
                        {
                            constrain_rig_to_room(&mut audio.rigs[new_idx], None, spatial_query);
                            audio.sync_rigs_to_audio(0.080);
                            editor.selected_rig_idx = Some(new_idx);
                        }
                    }
                    if ui
                        .small_button(if is_zh { "恢复模板" } else { "Reset Template" })
                        .clicked()
                    {
                        audio.reset_rigs_to_template();
                        if !audio.rigs.is_empty() {
                            editor.selected_rig_idx = Some(0);
                        }
                    }
                });

                if let Some(sel) = editor.selected_rig_idx {
                    if sel < audio.rigs.len() {
                        ui.horizontal_wrapped(|ui| {
                            let snap_lbl = if editor.surface_snap_armed {
                                if is_zh {
                                    "● 吸附武装中（点击墙/地/顶）"
                                } else {
                                    "● Armed: Click Wall/Floor/Ceiling"
                                }
                            } else if is_zh {
                                "吸附到房间表面"
                            } else {
                                "Snap Selected to Surface"
                            };
                            let btn = if editor.surface_snap_armed {
                                egui::Button::new(
                                    egui::RichText::new(snap_lbl)
                                        .color(egui::Color32::from_rgb(251, 191, 36)),
                                )
                            } else {
                                egui::Button::new(snap_lbl)
                            };
                            if ui.add(btn).clicked() {
                                editor.surface_snap_armed = !editor.surface_snap_armed;
                            }
                            if audio.rigs.len() > 1
                                && ui
                                    .small_button(if is_zh { "删除选中" } else { "Delete Selected" })
                                    .clicked()
                            {
                                if audio.remove_rig(sel) {
                                    editor.selected_rig_idx = if audio.rigs.is_empty() {
                                        None
                                    } else {
                                        Some(sel.min(audio.rigs.len() - 1))
                                    };
                                }
                            }
                        });
                    }
                }

                // 4. 扬声器列表选择器
                if !audio.rigs.is_empty() {
                    ui.add_space(2.0);
                    ui.label(
                        egui::RichText::new(if is_zh {
                            format!("扬声器节点 ({}):", audio.rigs.len())
                        } else {
                            format!("Speaker Rigs ({}):", audio.rigs.len())
                        })
                        .small()
                        .strong(),
                    );
                    ui.horizontal_wrapped(|ui| {
                        for (idx, rig) in audio.rigs.iter().enumerate() {
                            let tag = match rig.mount {
                                MountAssembly::FloorStand { .. } => "F",
                                MountAssembly::WallBracket { .. } => "W",
                                MountAssembly::CeilingRig { .. } => "C",
                                MountAssembly::FreeMount { .. } => "6D",
                            };
                            let ch_str = match rig.channel_route {
                                Some(c) => format!("Ch{}", c + 1),
                                None => "M".into(),
                            };
                            let chip = format!("{} [{}·{}]", rig.id, tag, ch_str);
                            if ui
                                .selectable_label(editor.selected_rig_idx == Some(idx), chip)
                                .clicked()
                            {
                                editor.selected_rig_idx = Some(idx);
                            }
                        }
                    });
                }

                // 5. 选中扬声器参数检查器
                if let Some(sel) = editor.selected_rig_idx {
                    if sel < audio.rigs.len() {
                        ui.add_space(4.0);
                        ui.separator();
                        let rig_id = audio.rigs[sel].id.clone();
                        let cur_tag = audio.rigs[sel].mount.kind_tag();
                        let cur_mount_lbl = audio.rigs[sel].mount.kind_label(is_zh);
                        ui.label(
                            egui::RichText::new(format!(
                                "{}: {rig_id} ({cur_mount_lbl})",
                                if is_zh { "当前选中" } else { "Inspector" }
                            ))
                            .strong()
                            .color(egui::Color32::from_rgb(251, 191, 36)),
                        );

                        // 支架类型切换（切换时自动基于 SpatialQuery 吸附到地板/最近墙面/天花）
                        let mut desired_mount_kind: Option<&'static str> = None;
                        ui.horizontal_wrapped(|ui| {
                            for (tag, en, zh) in [
                                ("FloorStand", "Floor Stand", "落地架"),
                                ("WallBracket", "Wall Bracket", "壁挂架"),
                                ("CeilingRig", "Ceiling Rig", "天花吊"),
                                ("FreeMount", "Free Mount", "自由"),
                            ] {
                                let lbl = if is_zh { zh } else { en };
                                if ui.selectable_label(cur_tag == tag, lbl).clicked() && cur_tag != tag {
                                    desired_mount_kind = Some(tag);
                                }
                            }
                        });

                        let mut modified = false;
                        if let Some(new_kind) = desired_mount_kind {
                            let prev_ev = evaluate_rig_kinematics(&audio.rigs[sel]);
                            let ac_bevy = prev_ev.cabinet_transform_bevy.translation;
                            let (yaw, tilt) = yaw_tilt_deg_from_aim_rart(prev_ev.aim_rart);
                            let extents =
                                cabinet_extents_m(audio.rigs[sel].visual_kind, audio.rigs[sel].role);
                            let filter = SpatialQueryFilter::from_mask(GameLayer::RoomShell);

                            audio.rigs[sel].mount = match new_kind {
                                "FloorStand" => {
                                    let anchor_bevy = spatial_query
                                        .cast_ray(ac_bevy + Vec3::Y * 0.5, Dir3::NEG_Y, 15.0, false, &filter)
                                        .map(|h| ac_bevy + Vec3::Y * (0.5 - h.distance))
                                        .unwrap_or(prev_ev.anchor_bevy);
                                    MountAssembly::FloorStand {
                                        anchor_rart: bevy_to_rart_vec3(anchor_bevy),
                                        stand_height_m: 0.85,
                                        yaw_deg: yaw as f32,
                                        tilt_deg: (tilt as f32)
                                            .clamp(FLOOR_STAND_TILT_MIN_DEG, FLOOR_STAND_TILT_MAX_DEG),
                                        base_radius_m: 0.24,
                                    }
                                }
                                "WallBracket" => {
                                    // 探测 8 个水平方向找到最近墙面自动贴合
                                    let mut best_wall: Option<(f32, Vec3, Vec3)> = None;
                                    for k in 0..8 {
                                        let a = (k as f32) * std::f32::consts::FRAC_PI_4;
                                        let dv = Vec3::new(a.cos(), 0.0, a.sin());
                                        if let Ok(d) = Dir3::new(dv) {
                                            if let Some(h) =
                                                spatial_query.cast_ray(ac_bevy, d, 25.0, false, &filter)
                                            {
                                                if h.normal.y.abs() < 0.72
                                                    && best_wall.map_or(true, |(bd, _, _)| h.distance < bd)
                                                {
                                                    let mut hn = h.normal.normalize_or(-dv);
                                                    if hn.dot(dv) > 0.0 {
                                                        hn = -hn;
                                                    }
                                                    best_wall =
                                                        Some((h.distance, ac_bevy + dv * h.distance, hn));
                                                }
                                            }
                                        }
                                    }
                                    let (wpos, wn) = best_wall
                                        .map(|(_, p, n)| (p, n))
                                        .unwrap_or((ac_bevy, Vec3::NEG_Z));
                                    let min_arm = min_wall_arm_length(extents, 0.0, -10.0);
                                    MountAssembly::WallBracket {
                                        anchor_rart: bevy_to_rart_vec3(wpos),
                                        wall_normal_rart: bevy_to_rart_vec3(wn),
                                        arm_length_m: (min_arm + 0.04).min(WALL_ARM_MAX_M),
                                        pan_deg: 0.0,
                                        tilt_deg: -10.0,
                                    }
                                }
                                "CeilingRig" => {
                                    let c_bevy = spatial_query
                                        .cast_ray(ac_bevy, Dir3::Y, 20.0, false, &filter)
                                        .map(|h| ac_bevy + Vec3::Y * h.distance)
                                        .unwrap_or(ac_bevy + Vec3::Y * 2.0);
                                    let drop = (c_bevy.y - ac_bevy.y - extents[1] * 0.5)
                                        .clamp(CEILING_DROP_MIN_M, CEILING_DROP_MAX_M);
                                    MountAssembly::CeilingRig {
                                        ceiling_anchor_rart: bevy_to_rart_vec3(c_bevy),
                                        drop_length_m: drop,
                                        yaw_deg: yaw as f32,
                                        tilt_deg: (tilt as f32)
                                            .clamp(CEILING_TILT_MIN_DEG, CEILING_TILT_MAX_DEG),
                                        dual_wire: true,
                                    }
                                }
                                _ => MountAssembly::FreeMount {
                                    acoustic_pos_rart: prev_ev.acoustic_pos_rart,
                                    yaw_deg: yaw as f32,
                                    pitch_deg: (tilt as f32).clamp(-85.0, 85.0),
                                    roll_deg: 0.0,
                                },
                            };
                            modified = true;
                        }

                        // 按当前安装件显示精确参数滑块
                        let extents =
                            cabinet_extents_m(audio.rigs[sel].visual_kind, audio.rigs[sel].role);
                        let prev_ac_bevy = evaluate_rig_kinematics(&audio.rigs[sel])
                            .cabinet_transform_bevy
                            .translation;

                        match &mut audio.rigs[sel].mount {
                            MountAssembly::FloorStand {
                                stand_height_m,
                                yaw_deg,
                                tilt_deg,
                                base_radius_m,
                                ..
                            } => {
                                modified |= ui
                                    .add(
                                        egui::Slider::new(
                                            stand_height_m,
                                            FLOOR_STAND_HEIGHT_MIN_M..=FLOOR_STAND_HEIGHT_MAX_M,
                                        )
                                        .text(if is_zh { "支架高度 (m)" } else { "Stand Height (m)" }),
                                    )
                                    .changed();
                                modified |= ui
                                    .add(
                                        egui::Slider::new(yaw_deg, -180.0..=180.0)
                                            .text(if is_zh { "偏航 Yaw (°)" } else { "Yaw (°)" }),
                                    )
                                    .changed();
                                modified |= ui
                                    .add(
                                        egui::Slider::new(
                                            tilt_deg,
                                            FLOOR_STAND_TILT_MIN_DEG..=FLOOR_STAND_TILT_MAX_DEG,
                                        )
                                        .text(if is_zh { "俯仰 Tilt (°)" } else { "Tilt (°)" }),
                                    )
                                    .changed();
                                modified |= ui
                                    .add(
                                        egui::Slider::new(
                                            base_radius_m,
                                            FLOOR_STAND_BASE_RADIUS_MIN_M
                                                ..=FLOOR_STAND_BASE_RADIUS_MAX_M,
                                        )
                                        .text(if is_zh { "底座半径 (m)" } else { "Base Radius (m)" }),
                                    )
                                    .changed();
                            }
                            MountAssembly::WallBracket {
                                arm_length_m,
                                pan_deg,
                                tilt_deg,
                                ..
                            } => {
                                modified |= ui
                                    .add(
                                        egui::Slider::new(
                                            pan_deg,
                                            WALL_PAN_MIN_DEG..=WALL_PAN_MAX_DEG,
                                        )
                                        .text(if is_zh { "水平偏转 Pan (°)" } else { "Pan (°)" }),
                                    )
                                    .changed();
                                modified |= ui
                                    .add(
                                        egui::Slider::new(
                                            tilt_deg,
                                            WALL_TILT_MIN_DEG..=WALL_TILT_MAX_DEG,
                                        )
                                        .text(if is_zh { "俯仰 Tilt (°)" } else { "Tilt (°)" }),
                                    )
                                    .changed();
                                let min_arm = min_wall_arm_length(extents, *pan_deg, *tilt_deg);
                                if *arm_length_m < min_arm {
                                    *arm_length_m = min_arm;
                                }
                                modified |= ui
                                    .add(
                                        egui::Slider::new(arm_length_m, min_arm..=WALL_ARM_MAX_M)
                                            .text(if is_zh { "悬臂长度 (m)" } else { "Arm Length (m)" }),
                                    )
                                    .changed();
                            }
                            MountAssembly::CeilingRig {
                                drop_length_m,
                                yaw_deg,
                                tilt_deg,
                                dual_wire,
                                ..
                            } => {
                                modified |= ui
                                    .add(
                                        egui::Slider::new(
                                            drop_length_m,
                                            CEILING_DROP_MIN_M..=CEILING_DROP_MAX_M,
                                        )
                                        .text(if is_zh { "吊杆/钢索长 (m)" } else { "Drop Length (m)" }),
                                    )
                                    .changed();
                                modified |= ui
                                    .add(
                                        egui::Slider::new(yaw_deg, -180.0..=180.0)
                                            .text(if is_zh { "偏航 Yaw (°)" } else { "Yaw (°)" }),
                                    )
                                    .changed();
                                modified |= ui
                                    .add(
                                        egui::Slider::new(
                                            tilt_deg,
                                            CEILING_TILT_MIN_DEG..=CEILING_TILT_MAX_DEG,
                                        )
                                        .text(if is_zh { "俯仰 Tilt (°)" } else { "Tilt (°)" }),
                                    )
                                    .changed();
                                modified |= ui
                                    .checkbox(
                                        dual_wire,
                                        if is_zh { "双钢索防旋转吊装" } else { "Dual Steel Wire" },
                                    )
                                    .changed();
                            }
                            MountAssembly::FreeMount {
                                acoustic_pos_rart,
                                yaw_deg,
                                pitch_deg,
                                roll_deg,
                            } => {
                                ui.horizontal(|ui| {
                                    ui.label("RART XYZ:");
                                    for axis in 0..3 {
                                        modified |= ui
                                            .add(
                                                egui::DragValue::new(&mut acoustic_pos_rart[axis])
                                                    .speed(0.02)
                                                    .max_decimals(2),
                                            )
                                            .changed();
                                    }
                                });
                                modified |= ui
                                    .add(
                                        egui::Slider::new(yaw_deg, -180.0..=180.0)
                                            .text(if is_zh { "偏航 Yaw (°)" } else { "Yaw (°)" }),
                                    )
                                    .changed();
                                modified |= ui
                                    .add(
                                        egui::Slider::new(pitch_deg, -85.0..=85.0)
                                            .text(if is_zh { "俯仰 Pitch (°)" } else { "Pitch (°)" }),
                                    )
                                    .changed();
                                modified |= ui
                                    .add(
                                        egui::Slider::new(roll_deg, -180.0..=180.0)
                                            .text(if is_zh { "横滚 Roll (°)" } else { "Roll (°)" }),
                                    )
                                    .changed();
                            }
                        }

                        // 增益与角色调节
                        let mut gain_f32 = audio.rigs[sel].gain_db as f32;
                        if ui
                            .add(
                                egui::Slider::new(&mut gain_f32, -24.0..=12.0)
                                    .text(if is_zh { "声源增益 (dB)" } else { "Rig Gain (dB)" }),
                            )
                            .changed()
                        {
                            audio.rigs[sel].gain_db = gain_f32 as f64;
                            modified = true;
                        }
                        let mut role = audio.rigs[sel].role;
                        ui.horizontal_wrapped(|ui| {
                            ui.label(if is_zh { "角色:" } else { "Role:" });
                            for (r, en, zh) in [
                                (SpeakerRole::FullRange, "FullRange", "全频"),
                                (SpeakerRole::CompactSubwoofer, "Sub (120Hz)", "超低"),
                                (SpeakerRole::HeightMonitor, "Height", "高度"),
                            ] {
                                if ui.selectable_label(role == r, if is_zh { zh } else { en }).clicked() {
                                    role = r;
                                }
                            }
                        });
                        if role != audio.rigs[sel].role {
                            audio.rigs[sel].role = role;
                            modified = true;
                        }

                        if modified {
                            constrain_rig_to_room(
                                &mut audio.rigs[sel],
                                Some(prev_ac_bevy),
                                spatial_query,
                            );
                            if editor.mirror_edit {
                                mirror_selected_partner(audio, sel, spatial_query);
                            }
                            audio.custom_rigs_active = true;
                            audio.sync_rigs_to_audio(0.060);
                        }
                    }
                }
            }

            // 6. rart_project.json 工程文件保存 / 加载
            ui.add_space(4.0);
            ui.separator();
            ui.label(
                egui::RichText::new(if is_zh {
                    "工程文件 (rart_project.json):"
                } else {
                    "Project File (rart_project.json):"
                })
                .small()
                .strong(),
            );
            ui.horizontal(|ui| {
                ui.add(
                    egui::TextEdit::singleline(&mut editor.project_path).desired_width(185.0),
                );
                if ui
                    .button(if is_zh { "浏览…" } else { "Browse…" })
                    .on_hover_text(if is_zh {
                        "原生文件对话框（*.json 工程）"
                    } else {
                        "Native file dialog (*.json project)"
                    })
                    .clicked()
                {
                    if let Some(p) = browse_for_file(
                        if is_zh { "打开工程文件" } else { "Open project file" },
                        &["json"],
                        &editor.project_path,
                    ) {
                        editor.project_path = p;
                    }
                }
                if ui.button(if is_zh { "保存" } else { "Save" }).clicked() {
                    let path = Path::new(editor.project_path.trim());
                    // Phase 3C：逐面材质覆写 + 参数化声学构件一并写入 v1 工程文件
                    let proj = audio.export_project_with_phase3(
                        room,
                        &player.pack.seats,
                        &painter.overrides(),
                        &elements.elements,
                    );
                    match proj.save_to_file(path) {
                        Ok(()) => {
                            editor.project_status = Some(format!(
                                "{} ({})",
                                if is_zh { "已保存工程" } else { "Saved project" },
                                path.display()
                            ));
                            editor.project_error = None;
                            editor.project_warnings.clear();
                        }
                        Err(e) => {
                            editor.project_error = Some(e);
                            editor.project_status = None;
                            editor.project_warnings.clear();
                        }
                    }
                }
                if ui
                    .button(if is_zh { "另存为…" } else { "Save as…" })
                    .on_hover_text(if is_zh {
                        "原生保存对话框，另选工程文件路径"
                    } else {
                        "Native save dialog: choose a new project path"
                    })
                    .clicked()
                {
                    if let Some(p) = browse_for_save(
                        if is_zh { "工程另存为" } else { "Save project as" },
                        "rart_project.json",
                        &["json"],
                        &editor.project_path,
                    ) {
                        editor.project_path = p;
                    }
                }
                if ui.button(if is_zh { "加载" } else { "Load" }).clicked() {
                    let path = Path::new(editor.project_path.trim());
                    match RartProject::load_from_file(path).and_then(|proj| {
                        crate::apply_project_materials_and_elements(&proj, painter, elements)?;
                        Ok(proj)
                    }) {
                        Ok(proj) => {
                            audio.apply_project(&proj, &mut player.pack.seats);
                            editor.selected_rig_idx = if audio.rigs.is_empty() {
                                None
                            } else {
                                Some(0)
                            };
                            editor.project_status = Some(format!(
                                "{} ({} rigs)",
                                if is_zh { "已加载工程" } else { "Loaded project" },
                                audio.rigs.len()
                            ));
                            editor.project_error = None;
                            // M2-project：容错加载跳过的畸形条目必须显式告知用户
                            editor.project_warnings = proj.load_warnings.clone();
                        }
                        Err(e) => {
                            editor.project_error = Some(e);
                            editor.project_status = None;
                            editor.project_warnings.clear();
                        }
                    }
                }
            });
            if let Some(ref st) = editor.project_status {
                ui.colored_label(egui::Color32::from_rgb(134, 239, 172), st);
            }
            for warning in &editor.project_warnings {
                ui.colored_label(
                    egui::Color32::from_rgb(251, 191, 36),
                    format!("⚠ {warning}"),
                );
            }
            if let Some(ref err) = editor.project_error {
                ui.colored_label(egui::Color32::from_rgb(248, 113, 113), err);
            }
        });
    requested
}

/// Phase 3C ①：房间导入（OBJ/MTL · glTF/GLB）、单位/轴向重标定、贴图校验与预检叠加。
fn draw_room_import_ui(
    ui: &mut egui::Ui,
    import: &mut RoomImportState,
    overlay: &mut PreflightOverlay,
    painter: &mut FacePainterState,
    is_zh: bool,
) {
    let title = if is_zh {
        "① 房间导入与预检 (OBJ / glTF)"
    } else {
        "① Room Import & Preflight (OBJ / glTF)"
    };
    egui::CollapsingHeader::new(egui::RichText::new(title).strong())
        .default_open(true)
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.add(
                    egui::TextEdit::singleline(&mut import.path_input)
                        .desired_width(150.0)
                        .hint_text("rooms/my_room.obj | .glb | .gltf"),
                );
                // 原生文件浏览：用户不必再手动敲/粘贴绝对路径（粘贴的引号也会被剥掉）
                if ui
                    .button(if is_zh { "浏览…" } else { "Browse…" })
                    .on_hover_text(if is_zh {
                        "原生文件对话框（*.obj / *.glb / *.gltf）"
                    } else {
                        "Native file dialog (*.obj / *.glb / *.gltf)"
                    })
                    .clicked()
                {
                    if let Some(p) = browse_for_file(
                        if is_zh { "选择房间模型" } else { "Pick a room model" },
                        &["obj", "glb", "gltf"],
                        &import.path_input,
                    ) {
                        import.path_input = p;
                    }
                }
                let importing = import.is_importing();
                let import_btn = ui.add_enabled(
                    !importing,
                    egui::Button::new(if is_zh { "导入" } else { "Import" }),
                );
                if import_btn.clicked() {
                    // 绝不阻塞 UI 线程：解析/预检/拓扑/渲染分片全在后台线程。
                    let _ = import.start_import();
                }
            });
            // 后台导入进度条（含阶段文字）；完成后自动消失。
            if let Some(p) = import.progress_snapshot() {
                ui.add(
                    egui::ProgressBar::new((p.pct / 100.0).clamp(0.0, 1.0))
                        .text(p.label())
                        .desired_width(ui.available_width().min(320.0)),
                );
            }
            // 单位一键重标定（mm / cm / m）
            ui.horizontal_wrapped(|ui| {
                ui.label(if is_zh { "单位:" } else { "Units:" });
                for u in UnitScale::ALL {
                    if ui
                        .selectable_label(import.unit_scale == u, u.token())
                        .on_hover_text(u.label(is_zh))
                        .clicked()
                    {
                        import.unit_scale = u;
                        // [HIGH-4] 无损重标定画师顶点/拓扑/面积，完整保留已刷材质与撤销/重做历史。
                        if import.retransform(overlay) {
                            if let Some(model) = import.imported.as_ref() {
                                painter.update_transformed_geometry(
                                    model.positions.clone(),
                                    Some(model.preflight.clone()),
                                );
                            }
                            import.pending_painter_data = None;
                        }
                    }
                }
            });
            // Y-up ↔ Z-up 实时切换
            ui.horizontal_wrapped(|ui| {
                ui.label(if is_zh { "轴向:" } else { "Up axis:" });
                for a in SourceUpAxis::ALL {
                    if ui
                        .selectable_label(import.source_up == a, a.label(is_zh))
                        .clicked()
                    {
                        import.source_up = a;
                        // [HIGH-4] 无损重标定画师顶点/拓扑/面积，完整保留已刷材质与撤销/重做历史。
                        if import.retransform(overlay) {
                            if let Some(model) = import.imported.as_ref() {
                                painter.update_transformed_geometry(
                                    model.positions.clone(),
                                    Some(model.preflight.clone()),
                                );
                            }
                            import.pending_painter_data = None;
                        }
                    }
                }
            });
            if let Some(err) = import.error.clone() {
                ui.colored_label(egui::Color32::from_rgb(248, 113, 113), err);
            }
            if let Some(status) = import.status.clone() {
                ui.label(egui::RichText::new(status).small());
            }
            if let Some(model) = import.imported.as_ref() {
                let rep = &model.preflight;
                ui.label(
                    egui::RichText::new(format!(
                        "{} · {} tris · {} mats",
                        model
                            .path
                            .file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or("model"),
                        model.triangle_count(),
                        model.materials.len()
                    ))
                    .small(),
                );
                ui.label(
                    egui::RichText::new(rep.summary(is_zh)).small().color(
                        if rep.is_watertight {
                            egui::Color32::from_rgb(134, 239, 172)
                        } else {
                            egui::Color32::from_rgb(252, 211, 77)
                        },
                    ),
                );
                ui.label(
                    egui::RichText::new(format!(
                        "bbox [{:.2}, {:.2}, {:.2}] → [{:.2}, {:.2}, {:.2}] m",
                        rep.bbox_min[0],
                        rep.bbox_min[1],
                        rep.bbox_min[2],
                        rep.bbox_max[0],
                        rep.bbox_max[1],
                        rep.bbox_max[2]
                    ))
                    .small(),
                );
                if let Some(w) = &rep.scale_warning {
                    ui.colored_label(egui::Color32::from_rgb(252, 211, 77), w);
                }
                // 贴图校验结果
                if !model.textures.is_empty() {
                    egui::CollapsingHeader::new(
                        egui::RichText::new(format!(
                            "{} ({})",
                            if is_zh { "PBR 贴图校验" } else { "PBR textures" },
                            model.textures.len()
                        ))
                        .small(),
                    )
                    .id_salt(("p3c_textures", model.name.clone()))
                    .show(ui, |ui| {
                        for t in model.textures.iter().take(24) {
                            let color = if t.decoded {
                                egui::Color32::from_rgb(134, 239, 172)
                            } else {
                                egui::Color32::from_rgb(252, 211, 77)
                            };
                            ui.colored_label(
                                color,
                                egui::RichText::new(format!(
                                    "{} · {}",
                                    t.reference,
                                    t.status_label(is_zh)
                                ))
                                .small(),
                            );
                        }
                    });
                }
                // 材质清单（贴图缺失时展示程序化声学回退色）
                if !model.materials.is_empty() {
                    ui.label(
                        egui::RichText::new(if is_zh {
                            "材质（■ = 渲染回退色）"
                        } else {
                            "Materials (■ = render fallback)"
                        })
                        .small()
                        .strong(),
                    );
                    for m in model.materials.iter().take(10) {
                        let tex_ok = m
                            .base_color_texture
                            .as_ref()
                            .map(|t| {
                                model
                                    .textures
                                    .iter()
                                    .any(|r| &r.reference == t && r.decoded)
                            })
                            .unwrap_or(false);
                        let c = m.render_color(tex_ok);
                        let color = egui::Color32::from_rgb(
                            (c[0].clamp(0.0, 1.0) * 255.0) as u8,
                            (c[1].clamp(0.0, 1.0) * 255.0) as u8,
                            (c[2].clamp(0.0, 1.0) * 255.0) as u8,
                        );
                        ui.colored_label(
                            color,
                            egui::RichText::new(format!("■ {}", m.name)).small(),
                        );
                    }
                }
            }
            // 预检叠加开关
            ui.horizontal_wrapped(|ui| {
                ui.checkbox(
                    &mut overlay.visible,
                    if is_zh { "3D 预检叠加" } else { "3D overlay" },
                );
                ui.checkbox(
                    &mut overlay.show_open_edges,
                    if is_zh { "红色泄漏缝" } else { "Red leaks" },
                );
                ui.checkbox(
                    &mut overlay.show_non_manifold,
                    if is_zh { "黄色非流形" } else { "Yellow non-manifold" },
                );
                ui.checkbox(
                    &mut overlay.show_degenerate,
                    if is_zh { "退化面" } else { "Degenerate" },
                );
            });
            if let Some(rep) = overlay.report.as_ref() {
                ui.label(
                    egui::RichText::new(format!(
                        "{} open · {} non-manifold · {} degenerate",
                        rep.open_boundary_edges.len(),
                        rep.non_manifold_edges.len(),
                        rep.degenerate_triangles.len()
                    ))
                    .small(),
                );
            }
        });
}

/// RGB [0..1] → egui::Color32 + 自动高对比度文字色（黑/白）。
#[inline]
fn rgb_to_pill_colors(rgb: [f32; 3]) -> (egui::Color32, egui::Color32) {
    let r = (rgb[0].clamp(0.0, 1.0) * 255.0).round() as u8;
    let g = (rgb[1].clamp(0.0, 1.0) * 255.0).round() as u8;
    let b = (rgb[2].clamp(0.0, 1.0) * 255.0).round() as u8;
    let lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2];
    let fg = if lum > 0.54 {
        egui::Color32::from_rgb(12, 16, 22)
    } else {
        egui::Color32::from_rgb(248, 250, 252)
    };
    (egui::Color32::from_rgb(r, g, b), fg)
}

/// 绘制圆角吸声系数 Mean-α 彩色数字胶囊（与 3D 热力图共用同一 `alpha_to_heatmap_rgb` 色标）。
fn draw_alpha_pill(ui: &mut egui::Ui, mean_alpha: Option<f32>) {
    let (rgb, text) = match mean_alpha {
        Some(a) => (alpha_to_heatmap_rgb(a), format!("{a:.2}")),
        None => (UNASSIGNED_MAGENTA, "—".to_string()),
    };
    let (bg, fg) = rgb_to_pill_colors(rgb);
    egui::Frame::new()
        .fill(bg)
        .corner_radius(8.0)
        .inner_margin(egui::Margin::symmetric(6, 1))
        .show(ui, |ui| {
            ui.label(
                egui::RichText::new(text)
                    .size(11.0)
                    .strong()
                    .monospace()
                    .color(fg),
            );
        });
}

/// Baker 空白视口居中引导卡（当 `import.imported.is_none()` 时展示，与 Renderer 房间彻底隔离）。
fn draw_baker_empty_state_card(
    ctx: &egui::Context,
    import: &mut RoomImportState,
    is_zh: bool,
) {
    let rect = ctx.content_rect();
    // 避开左侧 350px 控制台，居中在 3D 视口空白区域中央
    let center_x = (rect.left() + 365.0 + rect.right()) * 0.5;
    let center_y = rect.center().y;
    egui::Area::new(egui::Id::new("baker_empty_viewport_card"))
        .order(egui::Order::Middle)
        .pivot(egui::Align2::CENTER_CENTER)
        .fixed_pos([center_x.clamp(rect.left() + 200.0, rect.right() - 200.0), center_y])
        .show(ctx, |ui| {
            egui::Frame::new()
                .fill(egui::Color32::from_rgba_unmultiplied(24, 29, 38, 236))
                .stroke(egui::Stroke::new(1.2, egui::Color32::from_rgb(100, 116, 139)))
                .corner_radius(14.0)
                .inner_margin(egui::Margin::symmetric(28, 22))
                .show(ui, |ui| {
                    ui.set_max_width(420.0);
                    ui.vertical_centered(|ui| {
                        ui.label(
                            egui::RichText::new(if is_zh {
                                "🛠 Baker 离线声学建模工作区"
                            } else {
                                "🛠 Baker Offline Modeling Workspace"
                            })
                            .size(19.0)
                            .strong()
                            .color(egui::Color32::from_rgb(241, 245, 249)),
                        );
                        ui.add_space(8.0);
                        ui.label(
                            egui::RichText::new(if is_zh {
                                "Baker 与 Renderer 实时试听房间完全隔离（实时音频已暂停）。\n导入您的 3D 房间模型（OBJ / GLB / glTF）以开始自由飞行漫游、框选刷声学材质、放置声学构件与离线烘焙。"
                            } else {
                                "Baker is isolated from the Renderer listening room (live audio paused).\nImport a 3D room model (OBJ / GLB / glTF) to fly freely, box-select faces, paint acoustic materials, place elements, and bake."
                            })
                            .size(13.0)
                            .color(egui::Color32::from_rgb(203, 213, 225)),
                        );
                        ui.add_space(14.0);
                        let importing = import.is_importing();
                        let btn_text = if is_zh {
                            "📂 浏览并导入模型…"
                        } else {
                            "📂 Browse & Import Model…"
                        };
                        let resp = ui.add_enabled(
                            !importing,
                            egui::Button::new(
                                egui::RichText::new(btn_text)
                                    .size(15.0)
                                    .strong()
                                    .color(egui::Color32::from_rgb(8, 16, 22)),
                            )
                            .fill(egui::Color32::from_rgb(56, 189, 248))
                            .corner_radius(9.0)
                            .min_size(egui::vec2(240.0, 42.0)),
                        );
                        if resp.clicked() {
                            if let Some(p) = browse_for_file(
                                if is_zh {
                                    "选择房间模型 (OBJ / GLB / glTF)"
                                } else {
                                    "Import Room Model (OBJ / GLB / glTF)"
                                },
                                &["obj", "glb", "gltf"],
                                &import.path_input,
                            ) {
                                import.path_input = p;
                                let _ = import.start_import();
                            }
                        }
                        if let Some(p) = import.progress_snapshot() {
                            ui.add_space(10.0);
                            ui.add(
                                egui::ProgressBar::new((p.pct / 100.0).clamp(0.0, 1.0))
                                    .text(p.label())
                                    .desired_width(320.0),
                            );
                        }
                        if let Some(ref err) = import.error {
                            ui.add_space(8.0);
                            ui.colored_label(egui::Color32::from_rgb(248, 113, 113), err);
                        }
                    });
                });
        });
}

/// 2D 清晰屏幕空间矩形框选浮层（左键拖拽 >= 4 px 实时绘制青/绿/橙框与修饰键徽标）。
fn draw_baker_marquee_overlay(ctx: &egui::Context, painter: &FacePainterState, is_zh: bool) {
    if !painter.enabled || painter.tool != SelectionMode::BoxSelect {
        return;
    }
    let Some((a, b)) = painter.marquee_screen_rect else {
        return;
    };
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    if dx * dx + dy * dy < 16.0 {
        return;
    }
    // 适配 egui `zoom_factor`：将 Bevy 逻辑窗口像素换算为 egui 点坐标
    let zoom = ctx.zoom_factor().max(0.01);
    let rect = egui::Rect::from_two_pos(
        egui::pos2(a[0] / zoom, a[1] / zoom),
        egui::pos2(b[0] / zoom, b[1] / zoom),
    );
    let (fill, stroke, badge): (egui::Color32, egui::Color32, Option<&'static str>) =
        match painter.marquee_op {
            SelectionOp::Add => (
                egui::Color32::from_rgba_unmultiplied(74, 222, 128, 46),
                egui::Color32::from_rgb(74, 222, 128),
                Some(if is_zh { "+ 加选" } else { "+ Add" }),
            ),
            SelectionOp::Subtract => (
                egui::Color32::from_rgba_unmultiplied(249, 115, 22, 50),
                egui::Color32::from_rgb(249, 115, 22),
                Some(if is_zh { "- 减选" } else { "- Subtract" }),
            ),
            SelectionOp::Replace | SelectionOp::Toggle => (
                egui::Color32::from_rgba_unmultiplied(34, 211, 238, 42),
                egui::Color32::from_rgb(34, 211, 238),
                None,
            ),
        };
    let vp = ctx.content_rect();
    egui::Area::new(egui::Id::new("baker_marquee_overlay"))
        .order(egui::Order::Foreground)
        .interactable(false)
        .fixed_pos(vp.min)
        .show(ctx, |ui| {
            let p = ui.painter().with_clip_rect(vp);
            p.rect_filled(rect, 2.0, fill);
            p.rect_stroke(
                rect,
                2.0,
                egui::Stroke::new(2.0, stroke),
                egui::StrokeKind::Inside,
            );
            if let Some(tag) = badge {
                let badge_pos = egui::pos2(rect.left() + 6.0, (rect.top() - 22.0).max(vp.top() + 4.0));
                let galley = p.layout_no_wrap(
                    tag.into(),
                    egui::FontId::proportional(12.5),
                    egui::Color32::from_rgb(10, 14, 20),
                );
                let bg_rect = egui::Rect::from_min_size(
                    badge_pos - egui::vec2(5.0, 2.0),
                    galley.size() + egui::vec2(10.0, 4.0),
                );
                p.rect_filled(bg_rect, 4.0, stroke);
                p.galley(badge_pos, galley, egui::Color32::from_rgb(10, 14, 20));
            }
        });
}

/// 2D 非交互视口操作引导条（锚定在 3D 视口顶部居中，随当前 Baker 工具与选择模式实时切换提示）。
fn draw_baker_viewport_guide_overlay(
    ctx: &egui::Context,
    hud: &HudState,
    painter: &FacePainterState,
    is_zh: bool,
) {
    let text = match hud.baker_tool {
        BakerTool::Navigate => {
            if is_zh {
                "[自由漫游] 左/右键拖拽: 转向 | WASD+E/Q/Space/C: 自由飞行 | Alt: 3×加速 | 滚轮: 推拉 | F: 聚焦"
            } else {
                "[Free Fly] LMB/RMB drag: Look | WASD+E/Q/Space/C: Fly | Alt: 3× | Wheel: Dolly | F: Focus"
            }
        }
        BakerTool::PaintFaces => match painter.tool {
            SelectionMode::BoxSelect => {
                if is_zh {
                    "[矩形框选 Box Select] 左键拖框: 选面 | 单击: 点选 | Shift: 加选 | Ctrl: 减选/反选 | 右键拖拽: 转向 | WASD+E/Q: 自由飞行 | F: 聚焦"
                } else {
                    "[Box Select] LMB drag: Box | Click: Pick | Shift: Add | Ctrl: Sub/Toggle | RMB drag: Look | WASD+E/Q: Fly | F: Focus"
                }
            }
            SelectionMode::Click => {
                if is_zh {
                    "[单面点选 Click] 左键: 选面 | Shift: 加选 | Ctrl: 反选 | 右键拖拽: 转向 | WASD+E/Q: 自由飞行 | F: 聚焦"
                } else {
                    "[Click Pick] LMB: Pick | Shift: Add | Ctrl: Toggle | RMB drag: Look | WASD+E/Q: Fly | F: Focus"
                }
            }
            SelectionMode::Coplanar => {
                if is_zh {
                    "[共面洪泛 Coplanar] 左键: 共面扩选 | Shift: 加选 | Ctrl: 反选 | 右键拖拽: 转向 | WASD+E/Q: 自由飞行 | F: 聚焦"
                } else {
                    "[Coplanar Flood] LMB: Flood | Shift: Add | Ctrl: Toggle | RMB drag: Look | WASD+E/Q: Fly | F: Focus"
                }
            }
            SelectionMode::Component => {
                if is_zh {
                    "[连通分量 Component] 左键: 整块选中 | Shift: 加选 | Ctrl: 反选 | 右键拖拽: 转向 | WASD+E/Q: 自由飞行 | F: 聚焦"
                } else {
                    "[Component] LMB: Select island | Shift: Add | Ctrl: Toggle | RMB drag: Look | WASD+E/Q: Fly | F: Focus"
                }
            }
            SelectionMode::Brush => {
                if is_zh {
                    "[圆形笔刷 Brush] 左键涂抹: 选面 | 滚轮: 半径 | Shift: 加选 | Ctrl: 减选 | 右键拖拽: 转向 | WASD+E/Q: 飞行 | F: 聚焦"
                } else {
                    "[Circle Brush] LMB paint: Select | Wheel: Radius | Shift: Add | Ctrl: Sub | RMB drag: Look | WASD+E/Q: Fly | F: Focus"
                }
            }
        },
        BakerTool::PlaceElements => {
            if is_zh {
                "[放声学件 Place Elements] 左键点击表面: 放置构件 | 右键拖拽: 转向 | WASD+E/Q: 自由飞行 | F: 聚焦"
            } else {
                "[Place Elements] LMB on surface: Place | RMB drag: Look | WASD+E/Q: Fly | F: Focus"
            }
        }
        BakerTool::RigSpeakers => {
            if is_zh {
                "[摆音箱 Rig Speakers] 左键: 拾取/拖动 Gizmo | G/T: 平移/旋转 | 右键拖拽: 转向 | WASD+E/Q: 自由飞行 | F: 聚焦"
            } else {
                "[Rig Speakers] LMB: Pick/Gizmo | G/T: Translate/Rotate | RMB drag: Look | WASD+E/Q: Fly | F: Focus"
            }
        }
    };
    egui::Area::new(egui::Id::new("baker_viewport_guide_overlay"))
        .order(egui::Order::Foreground)
        .interactable(false)
        .anchor(egui::Align2::CENTER_TOP, [140.0, 14.0])
        .show(ctx, |ui| {
            egui::Frame::new()
                .fill(egui::Color32::from_rgba_unmultiplied(15, 20, 30, 198))
                .stroke(egui::Stroke::new(1.0, egui::Color32::from_rgba_unmultiplied(96, 165, 250, 140)))
                .corner_radius(8.0)
                .inner_margin(egui::Margin::symmetric(12, 6))
                .show(ui, |ui| {
                    ui.label(
                        egui::RichText::new(text)
                            .size(12.0)
                            .color(egui::Color32::from_rgb(226, 232, 240)),
                    );
                });
        });
}

/// Baker 右下角浮动声学吸声系数 α 伪彩热力图控制卡片（快捷开关 + 频率滑块 + 色标图例）。
fn draw_baker_heatmap_hud_card(
    ctx: &egui::Context,
    painter: &mut FacePainterState,
    is_zh: bool,
) {
    egui::Area::new(egui::Id::new("baker_alpha_heatmap_hud"))
        .order(egui::Order::Middle)
        .anchor(egui::Align2::RIGHT_BOTTOM, [-16.0, -16.0])
        .show(ctx, |ui| {
            egui::Frame::new()
                .fill(egui::Color32::from_rgba_unmultiplied(18, 23, 33, 232))
                .stroke(egui::Stroke::new(
                    1.0,
                    if painter.qc_view {
                        egui::Color32::from_rgb(56, 189, 248)
                    } else {
                        egui::Color32::from_rgb(71, 85, 105)
                    },
                ))
                .corner_radius(10.0)
                .inner_margin(egui::Margin::symmetric(12, 9))
                .show(ui, |ui| {
                    ui.set_min_width(248.0);
                    let toggle_lbl = match (painter.qc_view, is_zh) {
                        (true, true) => "🌡 α 热力图 (Alpha Heatmap): ON",
                        (false, true) => "🌡 α 热力图 (Alpha Heatmap): OFF",
                        (true, false) => "🌡 Alpha Heatmap (α): ON",
                        (false, false) => "🌡 Alpha Heatmap (α): OFF",
                    };
                    let (fill, fg) = if painter.qc_view {
                        (
                            egui::Color32::from_rgb(24, 148, 196),
                            egui::Color32::from_rgb(6, 14, 22),
                        )
                    } else {
                        (
                            egui::Color32::from_rgb(46, 54, 68),
                            egui::Color32::from_rgb(226, 232, 240),
                        )
                    };
                    if ui
                        .add(
                            egui::Button::new(
                                egui::RichText::new(toggle_lbl).size(12.5).strong().color(fg),
                            )
                            .fill(fill)
                            .corner_radius(7.0)
                            .min_size(egui::vec2(240.0, 28.0)),
                        )
                        .clicked()
                    {
                        painter.qc_view = !painter.qc_view;
                        painter.qc_dirty = true;
                    }

                    if painter.qc_view {
                        ui.add_space(6.0);
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new(if is_zh { "频段:" } else { "Band:" })
                                    .small()
                                    .color(egui::Color32::from_rgb(203, 213, 225)),
                            );
                            let mut idx = painter.heatmap_band.slider_index();
                            let resp = ui
                                .add(
                                    egui::Slider::new(&mut idx, 0..=6)
                                        .show_value(false)
                                        .step_by(1.0),
                                )
                                .on_hover_text(painter.heatmap_band.label(is_zh));
                            if resp.changed() {
                                painter.set_heatmap_band(AlphaHeatmapBand::from_slider_index(idx));
                            }
                            egui::Frame::new()
                                .fill(egui::Color32::from_rgb(30, 41, 59))
                                .stroke(egui::Stroke::new(1.0, egui::Color32::from_rgb(56, 189, 248)))
                                .corner_radius(5.0)
                                .inner_margin(egui::Margin::symmetric(6, 2))
                                .show(ui, |ui| {
                                    ui.label(
                                        egui::RichText::new(painter.heatmap_band.short_label())
                                            .size(11.5)
                                            .strong()
                                            .monospace()
                                            .color(egui::Color32::from_rgb(186, 230, 253)),
                                    );
                                });
                        });

                        // 快捷频段刻度条（一键点选 Avg / 125..4k）
                        ui.horizontal_wrapped(|ui| {
                            for b in AlphaHeatmapBand::ALL {
                                let active = painter.heatmap_band == b;
                                if ui
                                    .selectable_label(
                                        active,
                                        egui::RichText::new(b.short_label()).size(10.5),
                                    )
                                    .clicked()
                                {
                                    painter.set_heatmap_band(b);
                                }
                            }
                        });

                        ui.add_space(4.0);
                        // 绘制连续伪彩色标条（0.0 深蓝 → 0.25 青绿 → 0.50 黄 → 0.75 橙 → 1.0 深红）
                        let bar_w = 240.0;
                        let bar_h = 13.0;
                        let (bar_rect, _) = ui.allocate_exact_size(
                            egui::vec2(bar_w, bar_h),
                            egui::Sense::hover(),
                        );
                        let p = ui.painter();
                        const STEPS: usize = 40;
                        let seg_w = bar_rect.width() / STEPS as f32;
                        for i in 0..STEPS {
                            let t = (i as f32 + 0.5) / STEPS as f32;
                            let rgb = alpha_to_heatmap_rgb(t);
                            let col = egui::Color32::from_rgb(
                                (rgb[0] * 255.0) as u8,
                                (rgb[1] * 255.0) as u8,
                                (rgb[2] * 255.0) as u8,
                            );
                            let x0 = bar_rect.left() + i as f32 * seg_w;
                            let seg = egui::Rect::from_min_max(
                                egui::pos2(x0, bar_rect.top()),
                                egui::pos2((x0 + seg_w + 0.6).min(bar_rect.right()), bar_rect.bottom()),
                            );
                            p.rect_filled(seg, 0.0, col);
                        }
                        p.rect_stroke(
                            bar_rect,
                            2.0,
                            egui::Stroke::new(1.0, egui::Color32::from_rgb(148, 163, 184)),
                            egui::StrokeKind::Inside,
                        );

                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new(if is_zh { "0.0 硬反射" } else { "0.0 Hard" })
                                    .size(10.5)
                                    .color(egui::Color32::from_rgb(147, 197, 253)),
                            );
                            ui.add_space(46.0);
                            ui.label(
                                egui::RichText::new("0.5")
                                    .size(10.5)
                                    .color(egui::Color32::from_rgb(253, 224, 71)),
                            );
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                ui.label(
                                    egui::RichText::new(if is_zh {
                                        "1.0 强吸声"
                                    } else {
                                        "1.0 Absorptive"
                                    })
                                    .size(10.5)
                                    .color(egui::Color32::from_rgb(252, 165, 165)),
                                );
                            });
                        });

                        // 未分配面洋红图例色块
                        ui.horizontal(|ui| {
                            let (sw_rect, _) = ui.allocate_exact_size(
                                egui::vec2(12.0, 12.0),
                                egui::Sense::hover(),
                            );
                            let m = UNASSIGNED_MAGENTA;
                            ui.painter().rect_filled(
                                sw_rect,
                                2.0,
                                egui::Color32::from_rgb(
                                    (m[0] * 255.0) as u8,
                                    (m[1] * 255.0) as u8,
                                    (m[2] * 255.0) as u8,
                                ),
                            );
                            ui.label(
                                egui::RichText::new(if is_zh {
                                    "未分配材质 (Unassigned)"
                                } else {
                                    "Unassigned face"
                                })
                                .size(10.5)
                                .color(egui::Color32::from_rgb(226, 232, 240)),
                            );
                        });
                    }
                });
        });
}

/// Phase 3C ②：2D 框选 + 多选模式 + 高性能虚拟化逐面列表 + 底部固定批量赋材质栏。
fn draw_face_painter_ui(
    ui: &mut egui::Ui,
    painter: &mut FacePainterState,
    import: &mut RoomImportState,
    player: &mut PlayerState,
    is_zh: bool,
) -> Option<BakerTool> {
    let mut requested: Option<BakerTool> = None;

    if import.imported.is_none() {
        ui.label(
            egui::RichText::new(if is_zh {
                "请先导入 3D 房间模型，再进行选面与声学材质分配。"
            } else {
                "Import a 3D room model first to select faces and assign acoustic materials."
            })
            .color(egui::Color32::from_rgb(252, 211, 77)),
        );
        if ui
            .button(if is_zh {
                "📂 浏览并导入模型…"
            } else {
                "📂 Browse & Import Model…"
            })
            .clicked()
        {
            if let Some(p) = browse_for_file(
                if is_zh { "选择房间模型" } else { "Pick a room model" },
                &["obj", "glb", "gltf"],
                &import.path_input,
            ) {
                import.path_input = p;
                let _ = import.start_import();
            }
        }
        return None;
    }

    // 1. 选择模式 Chips（默认 BoxSelect 矩形框选）+ 可见性开关 + 热力图同步开关
    ui.horizontal_wrapped(|ui| {
        for mode in SelectionMode::ALL {
            let active = painter.enabled && painter.tool == mode;
            if ui.selectable_label(active, mode.label(is_zh)).clicked() {
                painter.tool = mode;
                requested = Some(BakerTool::PaintFaces);
            }
        }
    });
    ui.horizontal_wrapped(|ui| {
        if ui
            .selectable_label(
                painter.visible_only,
                if is_zh { "仅选中可见正面" } else { "Visible only" },
            )
            .clicked()
        {
            painter.visible_only = true;
        }
        if ui
            .selectable_label(
                !painter.visible_only,
                if is_zh { "穿透选中 (X-Ray)" } else { "X-Ray" },
            )
            .clicked()
        {
            painter.visible_only = false;
        }
        let mut hm = painter.qc_view;
        if ui
            .checkbox(
                &mut hm,
                if is_zh { "α 热力图" } else { "α Heatmap" },
            )
            .changed()
        {
            painter.qc_view = hm;
            painter.qc_dirty = true;
        }
    });

    // 模式专属紧凑参数
    match painter.tool {
        SelectionMode::Coplanar => {
            ui.add(
                egui::Slider::new(&mut painter.dihedral_deg, 2.0..=35.0).text(if is_zh {
                    "共面二面角 (°)"
                } else {
                    "Dihedral (°)"
                }),
            );
            ui.checkbox(
                &mut painter.same_material_only,
                if is_zh {
                    "限制同一视觉材质"
                } else {
                    "Same visual material only"
                },
            );
        }
        SelectionMode::Brush => {
            ui.add(
                egui::Slider::new(&mut painter.brush_radius_px, 6.0..=420.0).text(if is_zh {
                    "笔刷半径 (px · 滚轮)"
                } else {
                    "Brush radius (px · wheel)"
                }),
            );
        }
        _ => {}
    }

    // 2. 子标签切换：逐面列表 (Faces) vs 材质分组 (Groups)
    ui.separator();
    ui.horizontal(|ui| {
        for tab in [MaterialsPanelTab::Faces, MaterialsPanelTab::Groups] {
            let lbl = match tab {
                MaterialsPanelTab::Faces => {
                    format!("{} ({})", tab.label(is_zh), painter.tri_count())
                }
                MaterialsPanelTab::Groups => {
                    format!("{} ({})", tab.label(is_zh), painter.groups.len())
                }
            };
            if ui
                .selectable_label(painter.materials_tab == tab, lbl)
                .clicked()
            {
                painter.materials_tab = tab;
            }
        }
    });

    // 3. 逐面列表（虚拟滚动）/ 材质分组列表（严格固定视口高 190 pt，杜绝与下方批量材质区重叠）
    match painter.materials_tab {
        MaterialsPanelTab::Faces => {
            // 过滤 chips + 可选分组过滤 + 排序下拉
            ui.horizontal_wrapped(|ui| {
                for f in FaceListFilter::ALL {
                    if ui
                        .selectable_label(painter.face_filter == f, f.label(is_zh))
                        .clicked()
                    {
                        painter.set_face_filter(f);
                    }
                }
            });
            ui.horizontal(|ui| {
                if !painter.groups.is_empty() {
                    let cur_grp = painter
                        .face_group_filter
                        .and_then(|gi| painter.groups.get(gi))
                        .map(|g| g.name.as_str())
                        .unwrap_or(if is_zh { "全部分组" } else { "All groups" });
                    let mut next_grp = painter.face_group_filter;
                    egui::ComboBox::from_id_salt("baker_face_group_filter")
                        .width(120.0)
                        .selected_text(cur_grp)
                        .show_ui(ui, |ui| {
                            if ui
                                .selectable_label(
                                    next_grp.is_none(),
                                    if is_zh { "全部分组" } else { "All groups" },
                                )
                                .clicked()
                            {
                                next_grp = None;
                            }
                            for (gi, g) in painter.groups.iter().enumerate() {
                                if ui
                                    .selectable_label(
                                        next_grp == Some(gi),
                                        format!("{} ({})", g.name, g.triangles.len()),
                                    )
                                    .clicked()
                                {
                                    next_grp = Some(gi);
                                }
                            }
                        });
                    if next_grp != painter.face_group_filter {
                        painter.set_face_group_filter(next_grp);
                    }
                }
                let mut next_sort = painter.face_sort;
                egui::ComboBox::from_id_salt("baker_face_sort_combo")
                    .width(115.0)
                    .selected_text(painter.face_sort.label(is_zh))
                    .show_ui(ui, |ui| {
                        for s in FaceListSort::ALL {
                            if ui.selectable_label(next_sort == s, s.label(is_zh)).clicked() {
                                next_sort = s;
                            }
                        }
                    });
                if next_sort != painter.face_sort {
                    painter.set_face_sort(next_sort);
                }
            });

            // 快捷批量选择操作栏（[H2] 与键盘 Ctrl+A 共用 `select_visible_face_rows()`）
            ui.horizontal_wrapped(|ui| {
                if ui
                    .small_button(if is_zh { "全选 (Ctrl+A)" } else { "All (Ctrl+A)" })
                    .clicked()
                {
                    painter.select_visible_face_rows();
                }
                if ui
                    .small_button(if is_zh { "清空 (Esc)" } else { "Clear (Esc)" })
                    .clicked()
                {
                    painter.clear_selection();
                }
                if ui
                    .small_button(if is_zh { "反选" } else { "Invert" })
                    .clicked()
                {
                    painter.invert_selection();
                }
                if ui
                    .small_button(if is_zh { "聚焦 (F)" } else { "Focus (F)" })
                    .clicked()
                {
                    player.pending_baker_focus = true;
                }
            });

            // 按需重建过滤+排序缓存（稳态 O(1) 零排序）
            painter.ensure_face_rows_cache();
            let row_count = painter.cached_face_rows.len();
            const ROW_HEIGHT: f32 = 24.0;
            let mut clicked_row: Option<(usize, bool, bool)> = None;

            egui::Frame::new()
                .fill(egui::Color32::from_rgb(18, 22, 30))
                .stroke(egui::Stroke::new(1.0, egui::Color32::from_rgb(51, 65, 85)))
                .corner_radius(6.0)
                .inner_margin(egui::Margin::symmetric(4, 4))
                .show(ui, |ui| {
                    if row_count == 0 {
                        ui.label(
                            egui::RichText::new(if is_zh {
                                "（当前筛选无匹配面）"
                            } else {
                                "(no matching faces)"
                            })
                            .small()
                            .weak(),
                        );
                    } else {
                        let list_h = ((row_count as f32) * ROW_HEIGHT).clamp(96.0, 192.0);
                        // [M8] 必须在调用 `show_rows` 之前在作用域内将 `item_spacing.y` 置零，
                        // 确保 egui 虚拟滚动计算行位与实际精确行高 100% 一致、零跳动零裁切。
                        ui.scope(|ui| {
                            ui.spacing_mut().item_spacing.y = 0.0;
                            egui::ScrollArea::vertical()
                                .id_salt("baker_virtual_face_list")
                                .max_height(list_h)
                                .auto_shrink([false, false])
                                .show_rows(ui, ROW_HEIGHT, row_count, |ui, row_range| {
                                    let row_w = ui.available_width().max(180.0);
                                    for row_pos in row_range {
                                        let tri_idx = painter.cached_face_rows[row_pos];
                                        let selected = painter.is_selected(tri_idx);
                                        let area = painter
                                            .topology
                                            .areas
                                            .get(tri_idx as usize)
                                            .copied()
                                            .unwrap_or(0.0);
                                        let mat = painter.material_of_tri(tri_idx as usize);
                                        let mat_name = mat
                                            .map(|m| m.name.as_str())
                                            .unwrap_or(if is_zh { "未分配" } else { "Unassigned" });
                                        let mean_a = mat.map(FaceMaterial::mean_alpha);

                                        let (row_rect, row_resp) = ui.allocate_exact_size(
                                            egui::vec2(row_w, ROW_HEIGHT),
                                            egui::Sense::click(),
                                        );
                                        let row_bg = if selected {
                                            egui::Color32::from_rgba_unmultiplied(24, 118, 168, 155)
                                        } else if row_resp.hovered() {
                                            egui::Color32::from_rgba_unmultiplied(51, 65, 85, 110)
                                        } else if row_pos % 2 == 0 {
                                            egui::Color32::from_rgba_unmultiplied(30, 36, 48, 88)
                                        } else {
                                            egui::Color32::TRANSPARENT
                                        };
                                        let p = ui.painter().with_clip_rect(row_rect);
                                        if row_bg != egui::Color32::TRANSPARENT {
                                            p.rect_filled(row_rect.shrink2(egui::vec2(1.0, 1.0)), 3.0, row_bg);
                                        }

                                        // 右侧圆角 Mean-α 彩色胶囊（固定宽 40 px）
                                        let pill_w = 40.0;
                                        let pill_h = 16.0;
                                        let pill_rect = egui::Rect::from_min_size(
                                            egui::pos2(
                                                row_rect.right() - pill_w - 4.0,
                                                row_rect.center().y - pill_h * 0.5,
                                            ),
                                            egui::vec2(pill_w, pill_h),
                                        );
                                        let (rgb, pill_txt) = match mean_a {
                                            Some(a) => (alpha_to_heatmap_rgb(a), format!("{a:.2}")),
                                            None => (UNASSIGNED_MAGENTA, "—".to_string()),
                                        };
                                        let (pill_bg, pill_fg) = rgb_to_pill_colors(rgb);
                                        p.rect_filled(pill_rect, 7.0, pill_bg);
                                        p.text(
                                            pill_rect.center(),
                                            egui::Align2::CENTER_CENTER,
                                            pill_txt,
                                            egui::FontId::monospace(10.5),
                                            pill_fg,
                                        );

                                        // 左侧面编号 + 面积 + 材质名（在胶囊左侧裁切，绝不重叠）
                                        let text_clip = egui::Rect::from_min_max(
                                            row_rect.min,
                                            egui::pos2(pill_rect.left() - 4.0, row_rect.max.y),
                                        );
                                        let text_col = if selected {
                                            egui::Color32::from_rgb(224, 242, 254)
                                        } else {
                                            egui::Color32::from_rgb(203, 213, 225)
                                        };
                                        let lbl = format!(
                                            "#{:<5} {:>5.2}m²  {}",
                                            tri_idx, area, mat_name
                                        );
                                        ui.painter().with_clip_rect(text_clip).text(
                                            egui::pos2(row_rect.left() + 6.0, row_rect.center().y),
                                            egui::Align2::LEFT_CENTER,
                                            lbl,
                                            egui::FontId::monospace(11.0),
                                            text_col,
                                        );

                                        if row_resp.clicked() {
                                            let (ctrl, shift) = ui.input(|i| {
                                                (
                                                    i.modifiers.ctrl || i.modifiers.command,
                                                    i.modifiers.shift,
                                                )
                                            });
                                            clicked_row = Some((row_pos, ctrl, shift));
                                        }
                                    }
                                });
                        });
                    }
                });
            if let Some((row_pos, ctrl, shift)) = clicked_row {
                painter.list_click_row(row_pos, ctrl, shift);
            }
        }
        MaterialsPanelTab::Groups => {
            egui::ScrollArea::vertical()
                .id_salt("p3c_face_groups")
                .max_height(192.0)
                .show(ui, |ui| {
                    if painter.groups.is_empty() {
                        ui.label(
                            egui::RichText::new(if is_zh {
                                "(无分组信息)"
                            } else {
                                "(no group info)"
                            })
                            .small(),
                        );
                    }
                    for idx in 0..painter.groups.len() {
                        let (name, n, area) = {
                            let g = &painter.groups[idx];
                            (g.name.clone(), g.triangles.len(), g.area_m2)
                        };
                        if ui
                            .small_button(format!("{name} · {n} tris · {area:.2} m²"))
                            .clicked()
                        {
                            let (ctrl, shift) = ui.input(|i| {
                                (
                                    i.modifiers.ctrl || i.modifiers.command,
                                    i.modifiers.shift,
                                )
                            });
                            let op = if shift {
                                SelectionOp::Add
                            } else if ctrl {
                                SelectionOp::Subtract
                            } else {
                                SelectionOp::Replace
                            };
                            painter.select_group_with_op(idx, op);
                        }
                    }
                });
        }
    }

    // 4. 底部批量赋材质区（顺排紧跟列表下方，3×3 预设网格永不横向溢出、绝不与上方列表重叠）
    ui.add_space(4.0);
    // L5 紧凑智能助手（默认折叠，不占高度）
    egui::CollapsingHeader::new(
        egui::RichText::new(if is_zh {
            "智能筛选与微小面继承 (L5)"
        } else {
            "Smart Filters & Tiny-Face Inherit (L5)"
        })
        .small(),
    )
    .id_salt("baker_l5_smart_filters")
    .default_open(false)
    .show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            if ui
                .small_button(if is_zh { "未分配" } else { "Unassigned" })
                .clicked()
            {
                painter.select_unassigned();
            }
            for class in SurfaceNormalClass::ALL {
                if ui.small_button(class.label(is_zh)).clicked() {
                    painter.select_class(class);
                }
            }
            if ui
                .small_button(if is_zh {
                    "微小面继承邻居"
                } else {
                    "Inherit tiny"
                })
                .clicked()
            {
                painter.inherit_tiny();
            }
        });
        ui.add(
            egui::Slider::new(&mut painter.tiny_area_m2, 0.0005..=0.5)
                .logarithmic(true)
                .text(if is_zh { "微小面阈值 (m²)" } else { "Tiny threshold (m²)" }),
        );
    });

    ui.add_space(2.0);
    egui::Frame::new()
        .fill(egui::Color32::from_rgb(24, 30, 42))
        .stroke(egui::Stroke::new(1.0, egui::Color32::from_rgb(56, 189, 248)))
        .corner_radius(8.0)
        .inner_margin(egui::Margin::symmetric(8, 7))
        .show(ui, |ui| {
            let sel_n = painter.selection.len();
            let sel_area = painter.selection_area_m2();
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(if is_zh {
                        format!("已选 {sel_n} 面 · {sel_area:.2} m²")
                    } else {
                        format!("Selected {sel_n} faces · {sel_area:.2} m²")
                    })
                    .strong()
                    .color(egui::Color32::from_rgb(125, 211, 252)),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    draw_alpha_pill(ui, Some(painter.brush_material.mean_alpha()));
                });
            });
            ui.add_space(4.0);

            // 9 种声学材质预设按钮（严格 3×3 自适应等宽网格，零横向溢出，每颗带 Mean-α 彩色色标）
            let avail_w = ui.available_width().max(240.0);
            let gap = 4.0;
            let col_w = ((avail_w - gap * 2.0) / 3.0).max(74.0);
            let chip_h = 22.0;
            ui.scope(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(gap, gap);
                for row_presets in AcousticPreset::ALL.chunks(3) {
                    ui.horizontal(|ui| {
                        for &preset in row_presets {
                            let m = FaceMaterial::from_preset(preset);
                            let active = painter.brush_material.name == m.name;
                            let mean_a = m.mean_alpha();
                            let (pill_bg, _) = rgb_to_pill_colors(alpha_to_heatmap_rgb(mean_a));
                            let (rect, resp) = ui.allocate_exact_size(
                                egui::vec2(col_w, chip_h),
                                egui::Sense::click(),
                            );
                            let bg = if active {
                                egui::Color32::from_rgb(24, 96, 142)
                            } else if resp.hovered() {
                                egui::Color32::from_rgb(46, 56, 74)
                            } else {
                                egui::Color32::from_rgb(33, 41, 56)
                            };
                            let stroke = if active {
                                egui::Stroke::new(1.2, egui::Color32::from_rgb(125, 211, 252))
                            } else {
                                egui::Stroke::new(1.0, egui::Color32::from_rgb(55, 65, 81))
                            };
                            let p = ui.painter().with_clip_rect(rect);
                            p.rect(rect, 4.0, bg, stroke, egui::StrokeKind::Inside);
                            // 左侧色标条
                            let dot_rect = egui::Rect::from_min_size(
                                egui::pos2(rect.left() + 4.0, rect.center().y - 6.0),
                                egui::vec2(5.0, 12.0),
                            );
                            p.rect_filled(dot_rect, 2.0, pill_bg);
                            // 右侧均值 α 数值
                            let val_txt = format!("{mean_a:.2}");
                            p.text(
                                egui::pos2(rect.right() - 4.0, rect.center().y),
                                egui::Align2::RIGHT_CENTER,
                                &val_txt,
                                egui::FontId::monospace(10.0),
                                if active {
                                    egui::Color32::from_rgb(224, 242, 254)
                                } else {
                                    egui::Color32::from_rgb(148, 163, 184)
                                },
                            );
                            // 中间材质名称（严格裁切在数值左侧，永不重叠溢出）
                            let name_clip = egui::Rect::from_min_max(
                                egui::pos2(dot_rect.right() + 4.0, rect.top()),
                                egui::pos2(
                                    (rect.right() - 32.0).max(dot_rect.right() + 8.0),
                                    rect.bottom(),
                                ),
                            );
                            ui.painter().with_clip_rect(name_clip).text(
                                egui::pos2(dot_rect.right() + 4.0, rect.center().y),
                                egui::Align2::LEFT_CENTER,
                                preset.label(is_zh),
                                egui::FontId::proportional(11.0),
                                if active {
                                    egui::Color32::WHITE
                                } else {
                                    egui::Color32::from_rgb(226, 232, 240)
                                },
                            );
                            let tip = format!(
                                "{} (avg α = {:.2})\n125–4k: {:.2} / {:.2} / {:.2} / {:.2} / {:.2} / {:.2}",
                                preset.label(is_zh),
                                mean_a,
                                m.alpha[0],
                                m.alpha[1],
                                m.alpha[2],
                                m.alpha[3],
                                m.alpha[4],
                                m.alpha[5],
                            );
                            if resp.on_hover_text(tip).clicked() {
                                painter.active_preset = preset;
                                painter.brush_material = m;
                            }
                        }
                    });
                }
            });

            // 可折叠自定义 6 段 α / s 滑块（带局部限高滚动，绝不把底部按钮顶出窗口）
            egui::CollapsingHeader::new(
                egui::RichText::new(if is_zh {
                    "自定义 6 段 α / s 滑块"
                } else {
                    "Custom 6-band α / s sliders"
                })
                .small(),
            )
            .id_salt("p3c_fine_tune")
            .default_open(false)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .id_salt("p3c_fine_tune_scroll")
                    .max_height(135.0)
                    .show(ui, |ui| {
                        for i in 0..6 {
                            ui.add(
                                egui::Slider::new(
                                    &mut painter.brush_material.alpha[i],
                                    0.0..=1.0,
                                )
                                .text(format!("{} Hz α", BAND_HZ[i] as u32)),
                            );
                        }
                        for i in 0..6 {
                            ui.add(
                                egui::Slider::new(
                                    &mut painter.brush_material.scattering[i],
                                    0.0..=1.0,
                                )
                                .text(format!("{} Hz s", BAND_HZ[i] as u32)),
                            );
                        }
                        if ui
                            .small_button(if is_zh {
                                "重置为预设值"
                            } else {
                                "Reset to preset"
                            })
                            .clicked()
                        {
                            painter.brush_material =
                                FaceMaterial::from_preset(painter.active_preset);
                        }
                    });
            });

            ui.add_space(4.0);
            ui.horizontal(|ui| {
                let apply_lbl = if is_zh {
                    format!("应用到选中面 ({sel_n})")
                } else {
                    format!("Apply to Selected ({sel_n})")
                };
                let apply_btn = ui.add_enabled(
                    sel_n > 0,
                    egui::Button::new(
                        egui::RichText::new(apply_lbl)
                            .strong()
                            .color(egui::Color32::from_rgb(6, 18, 12)),
                    )
                    .fill(egui::Color32::from_rgb(74, 222, 128))
                    .corner_radius(6.0),
                );
                if apply_btn.clicked() {
                    painter.assign_to_selection();
                }
                if ui
                    .add_enabled(
                        !painter.undo_stack.is_empty(),
                        egui::Button::new(if is_zh { "撤销" } else { "Undo" }),
                    )
                    .clicked()
                {
                    painter.undo();
                }
                if ui
                    .add_enabled(
                        !painter.redo_stack.is_empty(),
                        egui::Button::new(if is_zh { "重做" } else { "Redo" }),
                    )
                    .clicked()
                {
                    painter.redo();
                }
            });
        });

    if let Some(status) = painter.status.clone() {
        ui.label(egui::RichText::new(status).small());
    }
    let ov = painter.overrides();
    let painted_tris: usize = ov.iter().map(|o| o.triangles.len()).sum();
    let ov_area: f64 = ov.iter().map(|o| o.area_m2(&painter.topology)).sum();
    ui.label(
        egui::RichText::new(format!(
            "{}: {}/{} ({:.2} m²) · {:.2} ms",
            if is_zh { "已分配面" } else { "Painted" },
            painted_tris,
            painter.tri_count(),
            ov_area,
            painter.last_op_ms,
        ))
        .small()
        .color(egui::Color32::from_rgb(148, 163, 184)),
    );

    requested
}

/// Phase 3C ③：参数化声学构件（吸声体 / 挡板）放置、编辑与 JSON 导出。
fn draw_acoustic_elements_ui(
    ui: &mut egui::Ui,
    elements: &mut AcousticElementState,
    is_zh: bool,
) -> Option<BakerTool> {
    // [MEDIUM-4] 面板只表达意图，真正写 `elements.armed` 的是 `sync_workspace_mode_and_tool`。
    let mut requested: Option<BakerTool> = None;
    let title = if is_zh {
        "③ 声学构件（吸声体 / 挡板）"
    } else {
        "③ Acoustic Elements (Absorber / Baffle)"
    };
    egui::CollapsingHeader::new(egui::RichText::new(title).strong())
        .default_open(true)
        .show(ui, |ui| {
            // 类型
            ui.horizontal_wrapped(|ui| {
                let before = elements.spawn_kind;
                for kind in ElementKind::ALL {
                    ui.selectable_value(&mut elements.spawn_kind, kind, kind.label(is_zh));
                }
                if elements.spawn_kind != before {
                    elements.spawn_mount = elements.spawn_kind.allowed_mounts()[0];
                }
            });
            // 安装方式（随类型约束）
            ui.horizontal_wrapped(|ui| {
                for mount in elements.spawn_kind.allowed_mounts().iter().copied() {
                    ui.selectable_value(&mut elements.spawn_mount, mount, mount.label(is_zh));
                }
            });
            // 材质预设
            ui.horizontal_wrapped(|ui| {
                ui.label(if is_zh { "材料:" } else { "Material:" });
                for preset in AcousticPreset::ALL {
                    ui.selectable_value(
                        &mut elements.spawn_preset,
                        preset,
                        preset.label(is_zh),
                    );
                }
            });
            if ui
                .button(if elements.armed {
                    if is_zh { "取消放置" } else { "Cancel placement" }
                } else if is_zh {
                    "放置（点击房间表面）"
                } else {
                    "Place (click room surface)"
                })
                .clicked()
            {
                // 点「放置」= 请求切到 `PlaceElements` 工具；再点 = 回到 `Navigate`。
                requested = Some(if elements.armed {
                    BakerTool::Navigate
                } else {
                    BakerTool::PlaceElements
                });
                elements.error = None;
            }
            ui.checkbox(
                &mut elements.show_wires,
                if is_zh { "显示吊挂钢丝" } else { "Show suspension wires" },
            );
            // 已有构件列表
            egui::ScrollArea::vertical()
                .id_salt("p3c_elements")
                .max_height(110.0)
                .show(ui, |ui| {
                    for idx in 0..elements.elements.len() {
                        let label = {
                            let el = &elements.elements[idx];
                            format!(
                                "{} · {} / {} · {:.2}×{:.2}×{:.2} m · {}",
                                el.id,
                                el.kind.label(is_zh),
                                el.mount.id(),
                                el.width_m,
                                el.height_m,
                                el.thickness_m,
                                el.ab_group.id()
                            )
                        };
                        if ui
                            .selectable_label(elements.selected == Some(idx), label)
                            .clicked()
                        {
                            elements.selected = Some(idx);
                            // M10：选中态会改变 3D 高亮材质 → 必须重建可视化
                            elements.revision += 1;
                        }
                    }
                });
            // 选中构件参数编辑
            if let Some(idx) = elements.selected {
                if idx < elements.elements.len() {
                    let el = &mut elements.elements[idx];
                    let change = ui
                        .add(egui::Slider::new(&mut el.width_m, 0.10..=6.0).text("W (m)"))
                        .changed()
                        | ui.add(egui::Slider::new(&mut el.height_m, 0.10..=4.0).text("H (m)"))
                            .changed()
                        | ui.add(
                            egui::Slider::new(&mut el.thickness_m, 0.02..=0.60).text("T (m)"),
                        )
                        .changed()
                        | ui.add(
                            egui::Slider::new(&mut el.air_gap_m, 0.0..=0.30)
                                .text(if is_zh { "空气层 (m)" } else { "Air gap (m)" }),
                        )
                        .changed();
                    if change {
                        el.clamp_params();
                        elements.revision += 1;
                    }
                    ui.horizontal_wrapped(|ui| {
                        if ui
                            .checkbox(&mut el.enabled, if is_zh { "启用" } else { "Enabled" })
                            .changed()
                        {
                            // M10：启用态改变可视材质（淡出/实心）→ 重建
                            elements.revision += 1;
                        }
                        for g in AbGroup::ALL {
                            if ui
                                .selectable_value(&mut el.ab_group, g, g.label(is_zh))
                                .changed()
                            {
                                // M10：A/B 分组只是标签，但仍刷新以保持状态文字即时一致
                                elements.revision += 1;
                            }
                        }
                    });
                    // 水密性与 2 mm 背衬间隙自检（导出 baker 前的最后一道关）
                    let rep = el.preflight();
                    let gap = el.wall_clearance_m();
                    let mats = el.face_materials();
                    ui.label(
                        egui::RichText::new(format!(
                            "front/back/side = {} / {} / {}",
                            mats[0].1.name, mats[1].1.name, mats[2].1.name
                        ))
                        .small(),
                    );
                    let ok_color = if rep.is_watertight {
                        egui::Color32::from_rgb(134, 239, 172)
                    } else {
                        egui::Color32::from_rgb(248, 113, 113)
                    };
                    ui.colored_label(
                        ok_color,
                        egui::RichText::new(format!(
                            "{}: {} · {} tri · gap {:.1} mm · open {} / non-manifold {} / degenerate {}",
                            if is_zh { "水密自检" } else { "Watertight" },
                            if rep.is_watertight {
                                if is_zh { "通过" } else { "PASS" }
                            } else if is_zh {
                                "失败"
                            } else {
                                "FAIL"
                            },
                            rep.num_triangles,
                            gap * 1000.0,
                            rep.open_boundary_edges.len(),
                            rep.non_manifold_edges.len(),
                            rep.degenerate_triangles.len()
                        ))
                        .small(),
                    );
                    if let Some(err) = elements.error.clone() {
                        ui.colored_label(egui::Color32::from_rgb(248, 113, 113), err);
                    }
                }
            }
            ui.horizontal(|ui| {
                if ui.button(if is_zh { "复制" } else { "Duplicate" }).clicked() {
                    elements.duplicate_selected();
                }
                if ui.button(if is_zh { "删除" } else { "Delete" }).clicked() {
                    elements.remove_selected();
                }
            });
            if let Some(status) = elements.status.clone() {
                ui.label(egui::RichText::new(status).small());
            }
            ui.label(
                egui::RichText::new(elements.summary(is_zh))
                    .small()
                    .color(egui::Color32::from_rgb(147, 197, 253)),
            );
            ui.label(
                egui::RichText::new(format!(
                    "A: {} · B: {} · A+B: {}",
                    elements.active_elements(AbGroup::A).len(),
                    elements.active_elements(AbGroup::B).len(),
                    elements.active_elements(AbGroup::Both).len()
                ))
                .small(),
            );
            let abs = elements.total_absorption_by_band();
            ui.label(
                egui::RichText::new(format!(
                    "Σ α·S (m²): {:.2} / {:.2} / {:.2} / {:.2} / {:.2} / {:.2}",
                    abs[0], abs[1], abs[2], abs[3], abs[4], abs[5]
                ))
                .small(),
            );
        });
    requested
}

/// Phase 3C ④：`rart-baker` 侧车离线烘焙、实时进度、取消、A/B 指标对比与显式交接进入 Renderer。
///
/// 在 Baker 中**绝不**自动启动音频；用户点击某个已完成快照的「🎧 进入 Renderer 试听 / Open in Renderer」
/// 时返回该快照的稳定 `.sabundle` 路径，由调用方提交 `NextState<AppMode>::set(AppMode::Renderer)` 完成交接。
fn draw_baker_ui(
    ui: &mut egui::Ui,
    baker: &mut BakerSidecar,
    painter: &FacePainterState,
    elements: &AcousticElementState,
    is_zh: bool,
) -> Option<std::path::PathBuf> {
    let mut open_in_renderer_path: Option<std::path::PathBuf> = None;
    let title = if is_zh {
        "④ 烘焙与 A/B 对比（rart-baker）"
    } else {
        "④ Bake & A/B Compare (rart-baker)"
    };
    egui::CollapsingHeader::new(egui::RichText::new(title).strong())
        .default_open(true)
        .show(ui, |ui| {
            match baker.binary.clone() {
                Some(p) => {
                    ui.label(
                        egui::RichText::new(format!("rart-baker: {}", p.display())).small(),
                    );
                }
                None => {
                    ui.colored_label(
                        egui::Color32::from_rgb(252, 211, 77),
                        if is_zh {
                            "未找到 rart-baker（设置 RART_BAKER 或先构建 rart-baker）"
                        } else {
                            "rart-baker not found (set RART_BAKER or build rart-baker)"
                        },
                    );
                }
            }
            ui.horizontal_wrapped(|ui| {
                for p in BakePreset::ALL {
                    ui.selectable_value(&mut baker.preset, p, p.label(is_zh));
                }
                ui.checkbox(&mut baker.fem, "--fem");
            });
            let mut baker_rescan = false;
            ui.horizontal(|ui| {
                ui.label(if is_zh { "产物目录" } else { "Out dir" });
                let resp = ui.add(
                    egui::TextEdit::singleline(&mut baker.out_dir).desired_width(145.0),
                );
                if resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                    baker_rescan = true;
                }
                if ui
                    .button(if is_zh { "浏览…" } else { "Browse…" })
                    .on_hover_text(if is_zh {
                        "选择烘焙产物目录（与 Renderer 共享同一目录）"
                    } else {
                        "Pick the Baker artifacts directory (shared with Renderer)"
                    })
                    .clicked()
                {
                    if let Some(dir) = pick_directory(
                        if is_zh { "选择烘焙产物目录" } else { "Pick Baker Artifacts Directory" },
                        &baker.out_dir,
                    ) {
                        baker.out_dir = dir;
                        baker_rescan = true;
                    }
                }
                if ui
                    .small_button(if is_zh { "刷新" } else { "Scan" })
                    .clicked()
                {
                    baker_rescan = true;
                }
            });
            if baker_rescan {
                let dir = baker.out_dir.clone();
                baker.set_baker_out_dir(dir);
            }
            let mode_id = ui.make_persistent_id("bake_from_editor");
            let mut from_editor = ui.data_mut(|d| *d.get_temp_mut_or_insert_with(mode_id, || true));
            if ui.checkbox(&mut from_editor, if is_zh {
                "烘焙当前编辑内容（自动导出独立副本，取消勾选使用下方文件）"
            } else {
                "Bake a fresh editor snapshot (uncheck to use files below)"
            }).changed() {
                ui.data_mut(|d| d.insert_temp(mode_id, from_editor));
            }
            // 4 条手动文件路径 + 3 个手动导出按钮属于「高级」场景：默认折叠收起，
            // 普通用户只需要上面的一键烘焙，不再被一整页路径输入框劝退。
            egui::CollapsingHeader::new(
                egui::RichText::new(if is_zh {
                    "高级：手动文件路径"
                } else {
                    "Advanced: Manual Files"
                })
                .small(),
            )
            .id_salt("p3_baker_advanced_files")
            .default_open(false)
            .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(if is_zh { "房间 OBJ" } else { "Room OBJ" });
                ui.add(egui::TextEdit::singleline(&mut baker.mesh_obj_path).desired_width(150.0));
            });
            ui.horizontal(|ui| {
                ui.label(if is_zh { "材料 CSV" } else { "Materials CSV" });
                ui.add(
                    egui::TextEdit::singleline(&mut baker.materials_csv_path).desired_width(150.0),
                );
            });
            ui.horizontal(|ui| {
                ui.label(if is_zh { "构件 JSON" } else { "Elements" });
                ui.add(
                    egui::TextEdit::singleline(&mut baker.extra_elements_path).desired_width(150.0),
                );
            });
            ui.horizontal(|ui| {
                ui.label(if is_zh { "面材质 JSON" } else { "Face mats" });
                ui.add(
                    egui::TextEdit::singleline(&mut baker.face_materials_path).desired_width(150.0),
                );
            });
            ui.horizontal_wrapped(|ui| {
                if ui
                    .button(if is_zh { "导出房间 OBJ" } else { "Export room OBJ" })
                    .clicked()
                {
                    let groups: Vec<(String, Vec<u32>)> = painter
                        .groups
                        .iter()
                        .map(|g| (g.name.clone(), g.triangles.clone()))
                        .collect();
                    let path = std::path::Path::new(baker.mesh_obj_path.trim());
                    match write_obj_file(
                        path,
                        "rart_room",
                        &painter.vertices,
                        &painter.triangles,
                        &groups,
                    ) {
                        Ok(()) => {
                            baker.status = Some(format!(
                                "{}: {} ({} tris)",
                                if is_zh { "已导出 OBJ" } else { "Exported OBJ" },
                                path.display(),
                                painter.triangles.len()
                            ));
                            baker.error = None;
                        }
                        Err(e) => baker.error = Some(e),
                    }
                }
                if ui
                    .button(if is_zh { "导出构件" } else { "Export elements" })
                    .clicked()
                {
                    let path = std::path::Path::new(baker.extra_elements_path.trim());
                    // M3-ar：与 face_materials.json 一致，绑定当前 OBJ 的内容指纹
                    let obj_hash = crate::import::canonical_obj_hash(painter);
                    match elements.export_json_with_fingerprint(path, Some(&obj_hash)) {
                        Ok(()) => {
                            baker.status = Some(format!(
                                "{}: {} ({} 个构件)",
                                if is_zh { "已导出构件" } else { "Exported elements" },
                                path.display(),
                                elements.elements.len()
                            ));
                            baker.error = None;
                        }
                        Err(e) => baker.error = Some(e),
                    }
                }
                if ui
                    .button(if is_zh { "导出面材质" } else { "Export face mats" })
                    .clicked()
                {
                    let path = std::path::Path::new(baker.face_materials_path.trim());
                    match crate::import::write_bound_face_materials(&painter, path) {
                        Ok(()) => {
                            baker.status = Some(format!(
                                "{}: {} ({} 组)",
                                if is_zh { "已导出面材质" } else { "Exported face materials" },
                                path.display(),
                                painter.overrides().len()
                            ));
                            baker.error = None;
                        }
                        Err(e) => baker.error = Some(e),
                    }
                }
            });
            }); // ── end Advanced: Manual Files ──
            ui.horizontal(|ui| {
                if !baker.is_running() {
                    let bake_label = if from_editor {
                        if is_zh { "一键烘焙（当前场景）" } else { "1-Click Bake (current scene)" }
                    } else if is_zh {
                        "一键烘焙（用下方文件）"
                    } else {
                        "1-Click Bake (use files)"
                    };
                    let bake_btn = ui
                        .add(
                            egui::Button::new(
                                egui::RichText::new(bake_label).strong().color(egui::Color32::from_rgb(8, 16, 10)),
                            )
                            .fill(egui::Color32::from_rgb(86, 205, 128))
                            .corner_radius(7.0),
                        )
                        .on_hover_text(if is_zh {
                            "Fast/Full 预设立即开始烘焙；进度与取消见下方进度条"
                        } else {
                            "Start baking with the Fast/Full preset; progress and cancel below"
                        });
                    if bake_btn.clicked() {
                        let mut req = baker.request_from_fields();
                        let result = (|| -> Result<(), String> {
                            let inputs = req.out_bundle.with_extension("inputs");
                            if let Some(parent) = inputs.parent().filter(|p| !p.as_os_str().is_empty()) {
                                std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                            }
                            // Reserve a new input directory even if an earlier export failed.
                            let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
                                .unwrap_or_default().as_nanos();
                            let inputs = inputs.with_extension(format!("{stamp}.inputs"));
                            std::fs::create_dir(&inputs).map_err(|e| e.to_string())?;
                            let copy = |src: &std::path::Path, name: &str| {
                                let target = inputs.join(name);
                                std::fs::copy(src, &target).map_err(|e| format!("{}: {e}", src.display()))?;
                                Ok::<_, String>(target)
                            };
                            if from_editor {
                                let files = crate::closed_loop::export_inputs(&inputs, painter, elements)?;
                                req.mesh_obj = files.mesh_obj;
                                req.extra_elements = files.elements;
                                req.face_materials = Some(files.face_materials);
                            } else {
                                req.mesh_obj = copy(&req.mesh_obj, "room.obj")?;
                                req.extra_elements = req.extra_elements.as_deref().map(|p| copy(p, "acoustic_elements.json")).transpose()?;
                                req.face_materials = req.face_materials.as_deref().map(|p| copy(p, "face_materials.json")).transpose()?;
                            }
                            req.materials_csv = req.materials_csv.as_deref().map(|p| copy(p, "materials.csv")).transpose()?;
                            baker.start(req)
                        })();
                        if let Err(e) = result { baker.error = Some(e); }
                    }
                } else if ui
                    .button(if is_zh { "取消烘焙" } else { "Cancel bake" })
                    .clicked()
                {
                    baker.cancel();
                }
            });
            ui.add(
                egui::ProgressBar::new((baker.progress.pct / 100.0).clamp(0.0, 1.0))
                    .text(baker.progress.label(is_zh)),
            );
            if !baker.progress.detail.is_empty() {
                ui.label(egui::RichText::new(&baker.progress.detail).small());
            }
            if let Some(err) = baker.error.clone() {
                ui.colored_label(egui::Color32::from_rgb(248, 113, 113), err);
            }
            if let Some(status) = baker.status.clone() {
                ui.label(egui::RichText::new(status).small());
            }
            // A/B 快照与 6 段对比表（Baker 离线模式：仅显式点击「进入 Renderer 试听」才交接给 Renderer）
            if !baker.snapshots.is_empty() {
                let mut pending_select: Option<usize> = None;
                ui.label(
                    egui::RichText::new(if is_zh {
                        "已完成的烘焙快照（点击「进入 Renderer 试听」载入 3D 房间与实时音频）"
                    } else {
                        "Completed Bake Snapshots (click Open in Renderer to audition)"
                    })
                    .strong()
                    .small(),
                );
                egui::ScrollArea::vertical()
                    .id_salt("p3c_snapshots")
                    .max_height(130.0)
                    .show(ui, |ui| {
                        for (i, snap) in baker.snapshots.iter().enumerate() {
                            ui.horizontal_wrapped(|ui| {
                                let active = baker.active_audition == Some(i);
                                let head = if active { "▶ " } else { "" };
                                if ui
                                    .selectable_label(
                                        baker.compare_b == Some(i),
                                        format!(
                                            "{head}{} [{}] · {} tris · {} patches · {} ms · {} s ago",
                                            snap.summary(is_zh),
                                            i,
                                            snap.tri_count,
                                            snap.num_patches,
                                            snap.elapsed_ms,
                                            snap.created_at.elapsed().as_secs()
                                        ),
                                    )
                                    .on_hover_text(snap.bundle_path.display().to_string())
                                    .clicked()
                                {
                                    pending_select = Some(i);
                                }
                                if let Some(g) = &snap.geometry_evidence {
                                    let label = if is_zh { "几何探针" } else { "Geometry probe" };
                                    ui.label(format!(
                                        "{label} · {} · {:.1}% · {}",
                                        g["verdict"].as_str().unwrap_or("?"),
                                        g["coverage_pct"].as_f64().unwrap_or_default(),
                                        snap.escaped_rays
                                    ))
                                    .on_hover_text(g.to_string());
                                }
                                if snap.t60_gate_ok != Some(true) {
                                    let msg = match snap.t60_gate_ok {
                                        Some(false) => {
                                            if is_zh {
                                                "质量告警"
                                            } else {
                                                "Quality warning"
                                            }
                                        }
                                        _ => {
                                            if is_zh {
                                                "质量未知"
                                            } else {
                                                "Quality unknown"
                                            }
                                        }
                                    };
                                    let deviation = snap
                                        .worst_t60_err_pct
                                        .map(|v| format!(" {v:.2}%"))
                                        .unwrap_or_default();
                                    ui.colored_label(
                                        egui::Color32::from_rgb(251, 191, 36),
                                        format!("⚠ {msg}{deviation}"),
                                    );
                                }
                                // 显式主操作：把该快照提升到 Renderer 并切入实时音频试听
                                let cta = if is_zh {
                                    "🎧 进入 Renderer 试听"
                                } else {
                                    "🎧 Open in Renderer"
                                };
                                if ui
                                    .add(
                                        egui::Button::new(
                                            egui::RichText::new(cta)
                                                .small()
                                                .strong()
                                                .color(egui::Color32::from_rgb(235, 248, 255)),
                                        )
                                        .fill(egui::Color32::from_rgb(20, 96, 128))
                                        .corner_radius(6.0),
                                    )
                                    .on_hover_text(if is_zh {
                                        "载入该 .sabundle 的 3D 房间与声学模型，并切换到 Renderer 开始试听"
                                    } else {
                                        "Promote this .sabundle (3D room + acoustics) and switch to Renderer"
                                    })
                                    .clicked()
                                {
                                    open_in_renderer_path = Some(snap.bundle_path.clone());
                                }
                            });
                        }
                    });
                if let Some(i) = pending_select {
                    baker.compare_a = baker.compare_b;
                    baker.compare_b = Some(i);
                }
                if let Some(cmp) = baker.comparison() {
                    egui::Grid::new("p3c_ab_grid")
                        .num_columns(4)
                        .striped(true)
                        .show(ui, |ui| {
                            ui.label(if is_zh { "频段" } else { "Band" });
                            ui.label("T20 A (s)");
                            ui.label("T20 B (s)");
                            ui.label("Δ (B−A)");
                            ui.end_row();
                            for d in &cmp.t20 {
                                ui.label(format!("{} Hz", d.band_hz as u32));
                                let fmt = |v: f64| {
                                    if v.is_finite() {
                                        format!("{v:.2}")
                                    } else {
                                        "—".to_string()
                                    }
                                };
                                ui.label(fmt(d.a));
                                ui.label(fmt(d.b));
                                let color = if !d.is_finite() {
                                    egui::Color32::GRAY
                                } else if d.delta < -0.01 {
                                    egui::Color32::from_rgb(134, 239, 172)
                                } else if d.delta > 0.01 {
                                    egui::Color32::from_rgb(248, 113, 113)
                                } else {
                                    egui::Color32::GRAY
                                };
                                ui.colored_label(color, d.delta_label());
                                ui.end_row();
                            }
                            ui.label(if is_zh { "中高频均值" } else { "Mid/high avg" });
                            ui.label("");
                            ui.label("");
                            let mh = cmp.mid_high_t20_delta();
                            ui.label(if mh.is_finite() {
                                format!("{mh:+.2}")
                            } else {
                                "—".to_string()
                            });
                            ui.end_row();
                        });
                    // D50（明晰度/语言传输）6 段对比：升高 = 直达声更清晰
                    egui::Grid::new("p3c_ab_grid_d50")
                        .num_columns(4)
                        .striped(true)
                        .show(ui, |ui| {
                            ui.label(if is_zh { "频段" } else { "Band" });
                            ui.label("D50 A");
                            ui.label("D50 B");
                            ui.label("Δ (B−A)");
                            ui.end_row();
                            for d in &cmp.d50 {
                                ui.label(format!("{} Hz", d.band_hz as u32));
                                let fmt = |v: f64| {
                                    if v.is_finite() {
                                        format!("{v:.2}")
                                    } else {
                                        "—".to_string()
                                    }
                                };
                                ui.label(fmt(d.a));
                                ui.label(fmt(d.b));
                                let color = if !d.is_finite() {
                                    egui::Color32::GRAY
                                } else if d.delta > 0.01 {
                                    egui::Color32::from_rgb(134, 239, 172)
                                } else if d.delta < -0.01 {
                                    egui::Color32::from_rgb(248, 113, 113)
                                } else {
                                    egui::Color32::GRAY
                                };
                                ui.colored_label(color, d.delta_label());
                                ui.end_row();
                            }
                        });
                }
            }
            ui.label(
                egui::RichText::new(if from_editor { "rart-baker build <editor snapshot>".to_string() } else { baker.command_line_preview() })
                    .small()
                    .color(egui::Color32::from_rgb(147, 197, 253)),
            );
        });
    open_in_renderer_path
}

fn draw_seat_prompt_pill(ui: &mut egui::Ui, msg: &str) {
    egui::Frame::new()
        .fill(egui::Color32::from_rgba_unmultiplied(14, 20, 30, 220))
        .stroke(egui::Stroke::new(
            1.0,
            egui::Color32::from_rgb(56, 189, 248),
        ))
        .corner_radius(10.0)
        .inner_margin(egui::Margin::symmetric(18, 9))
        .show(ui, |ui| {
            ui.label(
                egui::RichText::new(msg)
                    .size(15.0)
                    .strong()
                    .color(egui::Color32::from_rgb(230, 238, 248)),
            );
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cjk_font_loads_and_resolves_chinese_glyphs_on_macos() {
        if cfg!(target_os = "macos") {
            let (path, bytes) =
                load_system_cjk_font_bytes().expect("macOS 应能自动定位系统 CJK 字体");
            let ctx = egui::Context::default();
            install_cjk_fonts(&ctx);
            let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
                let galley = ui.painter().layout_no_wrap(
                    "中央皇帝位".into(),
                    egui::FontId::proportional(15.0),
                    egui::Color32::WHITE,
                );
                assert!(
                    galley.size().x > 50.0,
                    "加载字体 {path} ({} bytes) 后 5 个汉字宽度应 > 50px，实际 {:?}",
                    bytes.len(),
                    galley.size()
                );
                // 确认无缺失字形（所有 5 个汉字均有真实像素级字形宽度）
                let row = &galley.rows[0];
                assert_eq!(row.glyphs.len(), 5);
                for g in &row.glyphs {
                    assert!(
                        g.uv_rect.size.x > 0.0 && g.uv_rect.size.y > 0.0,
                        "字符 '{}' 缺少有效字形",
                        g.chr
                    );
                }
            });
            out.textures_delta.clear();
        }
    }

    #[test]
    fn default_ui_lang_is_english_and_labels_stay_pure_english() {
        assert_eq!(UiLang::default(), UiLang::En);
        assert!(!UiLang::default().is_zh());
        let is_zh = false;
        let samples = [
            crate::speakers::SubCardioidMode::Cardioid.label(is_zh),
            crate::speakers::SubCardioidMode::Standard.label(is_zh),
            crate::speakers::GrilleStyle::Exposed.label(is_zh),
            crate::speakers::SpeakerLayoutMode::StereoPair.label(is_zh),
            crate::speakers::SpeakerLayoutMode::Surround51.label(is_zh),
            crate::speakers::SpeakerLayoutMode::Atmos714.label(is_zh),
            crate::speakers::SpeakerLayoutMode::Atmos916.label(is_zh),
            crate::editor::EditorGizmoMode::Translate.label(is_zh),
            crate::editor::EditorGizmoMode::Rotate.label(is_zh),
            crate::audio::HeadTrackerMode::ExternalMouse.label(is_zh),
            crate::audio::HeadTrackerMode::Rp2040Serial.label(is_zh),
            crate::audio::HeadTrackerMode::OpenTrackUdp.label(is_zh),
            crate::audio::HeadTrackerMode::JsonlBridge.label(is_zh),
            crate::audio::AudioInputSource::LocalTrack.label(is_zh),
            crate::audio::AudioInputSource::LiveVirtualAudio.label(is_zh),
            crate::stereo::QualityPreset::Balanced.label(is_zh),
        ];
        for s in samples {
            assert!(
                s.chars().all(|c| (c as u32) < 0x4E00),
                "默认英文模式不应含中文字符: {s}"
            );
        }
    }

    // ─────────────────── P3-UX：工作区模式 / Baker 工具互斥 ───────────────────

    fn leaky_report() -> crate::import::MeshPreflightReport {
        let mut rep = crate::import::MeshPreflightReport::default();
        rep.is_watertight = false;
        rep
    }

    /// 切到 Renderer：所有 3D 编辑/绘制/放置开关与预检叠加必须被强制关闭。
    #[test]
    fn renderer_mode_forces_every_3d_editing_switch_off() {
        let mut hud = HudState {
            visible: true,
            show_wireframe: true,
            lang: UiLang::En,
            room_title_en: "Room".into(),
            room_title_zh: "房间".into(),
            room_volume_m3: 1.0,
            room_triangles: 12,
            t60_summary: [0.0; 6],
            clipped_baseline: 0,
            workspace_mode: AppWorkspaceMode::Renderer,
            baker_tool: BakerTool::PaintFaces,
            baker_tab: BakerTab::Materials,
        };
        let mut editor = AssemblyEditorState::default();
        let mut painter = FacePainterState::default();
        let mut elements = AcousticElementState::default();
        let mut overlay = PreflightOverlay::default();

        // 先把所有开关暴力打开，模拟用户在 Baker 里干了一阵子活
        editor.enabled = true;
        editor.surface_snap_armed = true;
        painter.enabled = true;
        painter.qc_view = true;
        elements.armed = true;
        overlay.visible = true;

        sync_workspace_mode_and_tool(&hud, &mut editor, &mut painter, &mut elements, &mut overlay);

        assert!(!editor.enabled, "Renderer 必须关闭装配编辑器");
        assert!(!editor.surface_snap_armed, "Renderer 必须解除表面吸附");
        assert!(!painter.enabled, "Renderer 必须关闭面选择");
        assert!(!elements.armed, "Renderer 必须解除构件放置");
        assert!(!painter.qc_view, "Renderer 必须关闭伪彩 QC");
        assert!(!overlay.visible, "Renderer 必须关闭 3D 预检叠加");

        // Baker 里有缝隙的房间必须重新打开预检叠加
        hud.workspace_mode = AppWorkspaceMode::Baker;
        hud.baker_tool = BakerTool::Navigate;
        overlay.report = Some(leaky_report());
        sync_workspace_mode_and_tool(&hud, &mut editor, &mut painter, &mut elements, &mut overlay);
        assert!(overlay.visible, "Baker 下不闭合房间必须自动显示泄漏边");
        assert!(!painter.enabled && !elements.armed && !editor.enabled);
    }

    /// 4 个 Baker 工具任意时刻只允许一个左键接管者。
    #[test]
    fn baker_tool_variants_enforce_a_single_active_left_click_tool() {
        let mut hud = HudState {
            visible: true,
            show_wireframe: true,
            lang: UiLang::Zh,
            room_title_en: "Room".into(),
            room_title_zh: "房间".into(),
            room_volume_m3: 1.0,
            room_triangles: 12,
            t60_summary: [0.0; 6],
            clipped_baseline: 0,
            workspace_mode: AppWorkspaceMode::Baker,
            baker_tool: BakerTool::Navigate,
            baker_tab: BakerTab::Import,
        };
        let mut editor = AssemblyEditorState::default();
        let mut painter = FacePainterState::default();
        let mut elements = AcousticElementState::default();
        let mut overlay = PreflightOverlay::default();

        for tool in BakerTool::ALL {
            hud.baker_tool = tool;
            // 先把所有开关打开，模拟上一轮工具留下的残状态
            editor.enabled = true;
            editor.surface_snap_armed = true;
            painter.enabled = true;
            elements.armed = true;
            sync_workspace_mode_and_tool(
                &hud,
                &mut editor,
                &mut painter,
                &mut elements,
                &mut overlay,
            );
            let active = [editor.enabled, painter.enabled, elements.armed]
                .iter()
                .filter(|v| **v)
                .count();
            match tool {
                BakerTool::Navigate => {
                    assert_eq!(active, 0, "漫游工具不得接管左键");
                    assert!(!editor.surface_snap_armed);
                }
                BakerTool::PaintFaces => {
                    assert_eq!(active, 1, "刷材质只允许面选择接管左键");
                    assert!(painter.enabled);
                }
                BakerTool::PlaceElements => {
                    assert_eq!(active, 1, "放构件只允许构件放置接管左键");
                    assert!(elements.armed);
                }
                BakerTool::RigSpeakers => {
                    assert_eq!(active, 1, "摆音箱只允许装配编辑器接管左键");
                    assert!(editor.enabled);
                }
            }
        }
    }

    /// [MEDIUM-4] `hud.baker_tool` 是**唯一真相**：面板把开关改脏后，工具条一次点击
    /// （即使是重复点击当前工具）必须把状态治愈。
    #[test]
    fn baker_tool_reclick_heals_stale_panel_flags() {
        let mut hud = HudState {
            visible: true,
            show_wireframe: true,
            lang: UiLang::En,
            room_title_en: "Room".into(),
            room_title_zh: "房间".into(),
            room_volume_m3: 1.0,
            room_triangles: 12,
            t60_summary: [0.0; 6],
            clipped_baseline: 0,
            workspace_mode: AppWorkspaceMode::Baker,
            baker_tool: BakerTool::PaintFaces,
            baker_tab: BakerTab::Materials,
        };
        let mut editor = AssemblyEditorState::default();
        let mut painter = FacePainterState::default();
        let mut elements = AcousticElementState::default();
        let mut overlay = PreflightOverlay::default();

        // 1) 工具=刷材质 ⇒ 只有面选择接管左键
        sync_workspace_mode_and_tool(&hud, &mut editor, &mut painter, &mut elements, &mut overlay);
        assert!(painter.enabled && !elements.armed && !editor.enabled);

        // 2) 面板"停用选择"把 painter.enabled 改成 false（工具条仍显示 Paint Faces）
        painter.enabled = false;
        elements.armed = true; // 更脏：构件放置也被偷偷打开
        // 3) 重复点击 Paint Faces ⇒ 调用方无条件 sync ⇒ 状态被治愈
        hud.baker_tool = BakerTool::PaintFaces;
        sync_workspace_mode_and_tool(&hud, &mut editor, &mut painter, &mut elements, &mut overlay);
        assert!(painter.enabled, "重复点击当前工具也必须重新收敛");
        assert!(!elements.armed);
        assert!(!editor.enabled);

        // 4) 切到漫游后再把三个开关改脏，重复点击 Navigate 同样治愈
        hud.baker_tool = BakerTool::Navigate;
        painter.enabled = true;
        elements.armed = true;
        editor.enabled = true;
        hud.baker_tool = BakerTool::Navigate;
        sync_workspace_mode_and_tool(&hud, &mut editor, &mut painter, &mut elements, &mut overlay);
        assert!(!painter.enabled && !elements.armed && !editor.enabled);
    }

    #[test]
    fn workspace_mode_and_baker_tool_defaults_are_renderer_and_navigate() {
        assert_eq!(AppWorkspaceMode::default(), AppWorkspaceMode::Renderer);
        assert_eq!(BakerTool::default(), BakerTool::Navigate);
        assert_eq!(BakerTab::default(), BakerTab::Import);
        // 双语标签都存在且英文标签纯英文
        for mode in [AppWorkspaceMode::Baker, AppWorkspaceMode::Renderer] {
            assert!(!mode.label(false).is_empty());
            assert!(mode.label(false).chars().all(|c| (c as u32) < 0x4E00));
            assert!(!mode.label(true).is_empty());
        }
        for tool in BakerTool::ALL {
            assert!(tool.label(false).chars().all(|c| (c as u32) < 0x4E00));
            assert!(tool.mouse_hint(false).chars().all(|c| (c as u32) < 0x4E00));
            assert!(tool.mouse_hint(false).contains("RMB") || tool == BakerTool::Navigate);
        }
        for tab in BakerTab::ALL {
            assert!(tab.label(false).chars().all(|c| (c as u32) < 0x4E00));
        }
    }
}
