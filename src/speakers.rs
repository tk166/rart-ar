//! 1:1 真实物理尺寸音箱 3D 模型库与动态切换系统（支持 `model.glb` 外部精模覆盖）。
//!
//! - **Omni（全向球 Q=1）**：发光声学测量球 + 黄铜方向环 + 落地支架；
//! - **JBL L100 Classic MKII**（`389.6 × 636.5 × 371.5 mm`）：胡桃木箱体 + 12" 经典白色纸盆低音
//!   + 5.25" 中音 + 1" 钛膜高音透镜 + 前置倒相孔 + L-Pad 旋钮 + 7° 仰角 JS-120 黑色金属脚架
//!   + 可选橘色/黑色 Quadrex 格子海绵网罩；
//! - **JBL 4367 Studio Monitor**（`560 × 941 × 425 mm`）：大型监听胡桃木箱体 + 顶部超大黑色
//!   HDI 双辐射号角波导 + JBL 经典蓝色障板饰带 + 15" 2216Nd 巨型低音 + 双前置倒相孔 + 脚钉底座；
//! - **外部 `model.glb` 自动覆盖**：若音箱数据目录（如 `assets/speakers/jbl_l100_classic_mkii/`）
//!   中存在 `model.glb`，优先加载外部精模，否则自动渲染内置 1:1 比例 PBR 精模。

use std::f32::consts::FRAC_PI_2;

use bevy::prelude::*;
use serde::{Deserialize, Serialize};

use crate::audio::AudioBridge;
use crate::coords::rart_to_bevy_vec3;
use crate::rigs::{EvaluatedRig, MountAssembly};

/// 内置音箱视觉建模类型。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SpeakerVisualKind {
    OmniSphere,
    JblL100ClassicMkii,
    Jbl4367,
    JblVtxA8B18LineArray,
    GenericMonitor,
}

impl SpeakerVisualKind {
    /// 根据目录/文件名称自动推断内置 3D 模型类型。
    pub fn from_name_hint(name: &str) -> Self {
        let lower = name.to_ascii_lowercase();
        if lower.contains("omni") {
            Self::OmniSphere
        } else if lower.contains("vtx") || lower.contains("array") || lower.contains("a8") {
            Self::JblVtxA8B18LineArray
        } else if lower.contains("l100") {
            Self::JblL100ClassicMkii
        } else if lower.contains("4367") {
            Self::Jbl4367
        } else {
            Self::GenericMonitor
        }
    }

    /// 音箱真实声学发射中心（中高音分频声学轴）距舞台接触地面的高度（米）。
    pub fn acoustic_height_m(self) -> f64 {
        match self {
            Self::OmniSphere => 1.38,
            // JS-120 倾斜脚架抬升 ~0.24 m + 箱体中/高音轴心 ~0.52 m
            Self::JblL100ClassicMkii => 0.76,
            // 0.04 m 避震底座 + 15" 低音与 HDI 号角交汇声学中心 ~0.70 m
            Self::Jbl4367 => 0.74,
            // 6 只吊挂 VTX A8 J 型弯曲线阵几何中心高度（悬吊于舞台上方 3.25 m）
            Self::JblVtxA8B18LineArray => 3.25,
            Self::GenericMonitor => 0.92,
        }
    }

    /// 相对舞台专业线阵列音响组（`0.0 dB` 参考）的真实声功率/灵敏度前级衰减（dB）。
    ///
    /// 各实测指向性气球均已按轴向 `0 dB` 归一化，若不加功率前级校准，指向性更宽、摆位更近的小箱子
    /// （如 L100）反而会向厅堂辐射更多混响能量，产生“小箱比大箱和线阵还响”的失真错觉。
    /// - **JBL VTX A8×6 + B18×2 舞台线阵**：参考 `0.0 dB`（~139 dB 连续声压级，万瓦级功放群）；
    /// - **JBL 4367**（94 dB/W · 300 W RMS ≈ 118.8 dB 连续）：`-7.5 dB`；
    /// - **JBL L100 Classic MKII**（90 dB/W · 200 W RMS ≈ 113.0 dB 连续，较 4367 实测低 5.8 dB）：`-13.5 dB`；
    /// - **Omni 全向参考球**（DI = 0 dB 全空间辐射）：`-10.0 dB`。
    pub fn relative_preamp_db(self) -> f64 {
        match self {
            Self::JblVtxA8B18LineArray => 0.0,
            Self::Jbl4367 => -7.5,
            Self::JblL100ClassicMkii => -13.5,
            Self::OmniSphere => -10.0,
            Self::GenericMonitor => -9.0,
        }
    }

    /// 供 HUD 展示的功放与灵敏度规格简述。
    pub fn power_spec_summary(self, is_zh: bool) -> &'static str {
        match (self, is_zh) {
            (Self::JblVtxA8B18LineArray, false) => "6×A8 + 2×B18 PA Rig · Ref 0 dB",
            (Self::JblVtxA8B18LineArray, true) => "6×A8 + 2×B18 舞台线阵 · 参考 0 dB",
            (Self::Jbl4367, false) => "94 dB/W · 300 W RMS (~119 dB cont.)",
            (Self::Jbl4367, true) => "94 dB/W · 300 W 功放 (~119 dB 连续)",
            (Self::JblL100ClassicMkii, false) => "90 dB/W · 200 W RMS (~113 dB cont.)",
            (Self::JblL100ClassicMkii, true) => "90 dB/W · 200 W 功放 (~113 dB 连续)",
            (Self::OmniSphere, false) => "Dodecahedron Ref (DI = 0 dB)",
            (Self::OmniSphere, true) => "十二面体参考球 (DI = 0 dB)",
            (Self::GenericMonitor, false) => "Studio Monitor",
            (Self::GenericMonitor, true) => "监听音箱",
        }
    }
}

/// 线阵超低音堆叠模式（标准双正向 B18 vs 心形 1 正 1 反 B18 Cardioid）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SubCardioidMode {
    Standard,
    Cardioid,
}

impl SubCardioidMode {
    pub fn label(self, is_zh: bool) -> &'static str {
        match (self, is_zh) {
            (Self::Standard, false) => "Standard Dual B18",
            (Self::Cardioid, false) => "Cardioid B18 Sub",
            (Self::Standard, true) => "标准双 B18 (Forward)",
            (Self::Cardioid, true) => "心形超低 (B18 Cardioid)",
        }
    }
}

/// 舞台声源在系统中的声学/视觉角色。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SpeakerRole {
    FullRange,
    LineArrayTop,
    SubwooferStack,
    /// 5.1 / 7.1.4 环绕系统的低频效果通道（LFE）单箱落地超低音。
    CompactSubwoofer,
    /// 7.1.4 杜比全景声天花/悬吊高度声道音箱（以 3D `aim_rart` 俯角对准皇帝位）。
    HeightMonitor,
}

/// JBL L100 Classic 经典 Quadrex 泡沫网罩状态。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GrilleStyle {
    Exposed,
    OrangeQuadrex,
    BlackQuadrex,
}

impl GrilleStyle {
    pub fn label(self, is_zh: bool) -> &'static str {
        match (self, is_zh) {
            (Self::Exposed, false) => "Exposed Drivers",
            (Self::OrangeQuadrex, false) => "Orange Quadrex Grille",
            (Self::BlackQuadrex, false) => "Black Quadrex Grille",
            (Self::Exposed, true) => "露单元 (裸箱)",
            (Self::OrangeQuadrex, true) => "橘色 Quadrex 网罩",
            (Self::BlackQuadrex, true) => "黑色 Quadrex 网罩",
        }
    }
}

/// 舞台/房间声源摆位模式。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SpeakerLayoutMode {
    /// 真实大礼堂立体声左右摆位（含 Toe-in 内拗角，立体声 WAV 独立分左右声道渲染）。
    StereoPair,
    /// 舞台中置单声源（适合与传统单点测量球参考对比）。
    MonoCenter,
    /// ITU-R BS.775 标准 5.1 环绕声（6 ch: FL/FR/C/LFE/LS/RS）。
    Surround51,
    /// Dolby Atmos / ITU 7.1.4 沉浸式全景声（12 ch: FL/FR/C/LFE/LS/RS/LRS/RRS/TFL/TFR/TRL/TRR）。
    Atmos714,
    /// Dolby Atmos / ITU 9.1.6 旗舰沉浸式全景声（16 ch: 9 地面 + LFE + 6 高度）。
    Atmos916,
}

impl SpeakerLayoutMode {
    pub fn label(self, is_zh: bool) -> &'static str {
        match (self, is_zh) {
            (Self::StereoPair, false) => "Stereo Pair (2.0)",
            (Self::MonoCenter, false) => "Mono Center (1.0)",
            (Self::Surround51, false) => "5.1 Surround (6ch)",
            (Self::Atmos714, false) => "7.1.4 Atmos (12ch)",
            (Self::Atmos916, false) => "9.1.6 Atmos (16ch)",
            (Self::StereoPair, true) => "立体声双箱 (2.0)",
            (Self::MonoCenter, true) => "单声道中置 (1.0)",
            (Self::Surround51, true) => "5.1 环绕声 (6ch)",
            (Self::Atmos714, true) => "7.1.4 全景声 (12ch)",
            (Self::Atmos916, true) => "9.1.6 全景声 (16ch)",
        }
    }

    pub fn is_surround(self) -> bool {
        matches!(self, Self::Surround51 | Self::Atmos714 | Self::Atmos916)
    }
}

/// 单个舞台音箱的实时物理位姿（声学与 3D 视觉严格共用同一份坐标与朝向）。
#[derive(Debug, Clone)]
pub struct SpeakerPlacement {
    pub id: String,
    pub role: SpeakerRole,
    /// 舞台地板接触点（RART Z-up，米）。
    pub floor_pos_rart: [f64; 3],
    /// 声学发射中心（RART Z-up，米，用于直达/早期/指向性计算）。
    pub acoustic_pos_rart: [f64; 3],
    /// 声学主轴单位向量（RART 世界系，含水平 Toe-in 内拗角与吊挂俯角）。
    pub aim_rart: [f64; 3],
}

/// 标记由 `speakers.rs` 动态生成的舞台音箱根实体（切换音箱或摆位时整棵回收重建）。
#[derive(Component)]
pub struct SpeakerPropRoot;

/// 记录上一次渲染到场景中的音箱修订号，仅在变化时重建 3D 实体（稳态零开销）。
#[derive(Resource, Default)]
pub struct SpeakerPropsSyncState {
    pub synced_revision: u64,
}

/// 将 RART 舞台地板接触点与发射轴 `aim_rart` 严格映射为 Bevy 3D 变换：
/// 局部坐标系原点在舞台接触地面（`y = 0`），**局部 `-Z` 为音箱正前面板**，精确对齐 `aim_rart`。
pub fn speaker_transform_bevy(floor_pos_rart: [f64; 3], aim_rart: [f64; 3]) -> Transform {
    let base = rart_to_bevy_vec3(floor_pos_rart);
    let front_bevy = rart_to_bevy_vec3([aim_rart[0], aim_rart[1], 0.0]).normalize_or(Vec3::NEG_Z);
    Transform::from_translation(base).looking_to(front_bevy, Vec3::Y)
}

/// 实时监听 `AudioBridge.visual_revision`：切换音箱模型、单/双箱布局、箱距、Toe-in 或网罩时
/// 立即同步更新舞台上的 3D 音箱建模。
#[allow(clippy::too_many_arguments)]
pub fn sync_speaker_props_system(
    mut commands: Commands,
    mut existing: Query<(Entity, &mut Visibility), With<SpeakerPropRoot>>,
    active_world: Option<Res<crate::ActiveWorldKind>>,
    editor: Option<Res<crate::editor::AssemblyEditorState>>,
    mut sync_state: ResMut<SpeakerPropsSyncState>,
    audio: NonSend<AudioBridge>,
    asset_server: Res<AssetServer>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    // 严格隔离：Baker 空白画布绝不显示音箱；Baker 导入模型仅在用户显式为该导入版本适配/开启
    // 音箱装配（`baker_rigs_ready_for_rev == Some(rev)`）后才显示，杜绝 CR4 等 Renderer 音箱悬空泄漏。
    let speakers_allowed = match active_world.as_deref().map(|w| w.source) {
        None | Some(crate::ActiveSceneSource::RendererBundle(_)) => true,
        Some(crate::ActiveSceneSource::BakerEmpty) => false,
        Some(crate::ActiveSceneSource::BakerImported(rev)) => editor
            .as_deref()
            .is_some_and(|e| e.baker_rigs_ready_for_rev == Some(rev)),
    };
    if !speakers_allowed {
        for (_, mut vis) in &mut existing {
            *vis = Visibility::Hidden;
        }
        return;
    }

    if sync_state.synced_revision == audio.visual_revision && !existing.is_empty() {
        for (_, mut vis) in &mut existing {
            if *vis != Visibility::Inherited {
                *vis = Visibility::Inherited;
            }
        }
        return;
    }
    sync_state.synced_revision = audio.visual_revision;

    for (e, _) in &existing {
        commands.entity(e).despawn();
    }

    let (kind, model_glb) = audio
        .active_speaker()
        .map(|s| (s.visual_kind, s.model_glb.clone()))
        .unwrap_or((SpeakerVisualKind::OmniSphere, None));
    let grille = audio.grille_style;
    let sub_mode = audio.sub_cardioid_mode;
    let mats = SpeakerMaterials::new(&mut materials);

    // Phase 2B 参数化装配渲染路径：完整 3D Transform（俯仰/偏航/横滚与 aim_rart 误差 < 1e-5）+ 程序化支架硬件
    if audio.is_parametric_rigs_mode() {
        let evals = audio.evaluated_rigs();
        for (rig, ev) in audio.rigs.iter().zip(evals.iter()) {
            let cab_tf = Transform::from_translation(ev.obb_center_bevy)
                .with_rotation(ev.obb_rotation_bevy);
            let root_id = commands
                .spawn((
                    Name::new(format!("SpeakerProp_{}_{}", ev.id, ev.label)),
                    SpeakerPropRoot,
                    cab_tf,
                    Visibility::default(),
                ))
                .id();

            let mirror_x = if ev.id.contains("left")
                || ev.id == "FL"
                || ev.id == "LW"
                || ev.id == "LS"
                || ev.id == "LRS"
                || ev.id == "TFL"
                || ev.id == "TML"
                || ev.id == "TRL"
            {
                -1.0
            } else {
                1.0
            };

            match ev.role {
                SpeakerRole::CompactSubwoofer => {
                    spawn_centered_compact_sub_children(&mut commands, root_id, &mut meshes, &mats);
                }
                SpeakerRole::HeightMonitor => {
                    spawn_height_monitor_children(&mut commands, root_id, &mut meshes, &mats);
                }
                SpeakerRole::SubwooferStack => {
                    spawn_vtx_b18_sub_stack_children(
                        &mut commands,
                        root_id,
                        &mut meshes,
                        &mats,
                        sub_mode == SubCardioidMode::Cardioid,
                    );
                }
                SpeakerRole::LineArrayTop | SpeakerRole::FullRange => match ev.visual_kind {
                    SpeakerVisualKind::OmniSphere => {
                        spawn_centered_omni_sphere_children(
                            &mut commands,
                            root_id,
                            &mut meshes,
                            &mats,
                        );
                    }
                    SpeakerVisualKind::JblL100ClassicMkii => {
                        spawn_jbl_l100_cabinet_body(
                            &mut commands,
                            root_id,
                            &mut meshes,
                            &mats,
                            grille,
                            mirror_x,
                        );
                    }
                    SpeakerVisualKind::Jbl4367 => {
                        spawn_centered_jbl_4367_cabinet(
                            &mut commands,
                            root_id,
                            &mut meshes,
                            &mats,
                        );
                    }
                    SpeakerVisualKind::JblVtxA8B18LineArray
                    | SpeakerVisualKind::GenericMonitor => {
                        spawn_centered_generic_monitor_cabinet(
                            &mut commands,
                            root_id,
                            &mut meshes,
                            &mats,
                        );
                    }
                },
            }

            // 按安装件类型绘制精确衔接于 anchor_bevy ↔ pivot_bevy ↔ 箱体的 PBR 支架硬件
            spawn_mount_hardware(&mut commands, &mut meshes, &mats, &rig.mount, ev);
        }
        return;
    }

    for pl in &audio.placements {
        let root_tf = if pl.role == SpeakerRole::HeightMonitor {
            let pos = rart_to_bevy_vec3(pl.acoustic_pos_rart);
            let front_bevy = rart_to_bevy_vec3(pl.aim_rart).normalize_or(Vec3::NEG_Z);
            let up = if front_bevy.y.abs() > 0.98 {
                Vec3::X
            } else {
                Vec3::Y
            };
            Transform::from_translation(pos).looking_to(front_bevy, up)
        } else {
            speaker_transform_bevy(pl.floor_pos_rart, pl.aim_rart)
        };
        let root_name = format!("SpeakerProp_{}", pl.id);

        if let Some(ref glb_path) = model_glb {
            if pl.role == SpeakerRole::FullRange
                && kind != SpeakerVisualKind::JblVtxA8B18LineArray
            {
                let scene_handle: Handle<WorldAsset> = asset_server.load(format!(
                    "{}#Scene0",
                    crate::normalize_bevy_asset_path(glb_path)
                ));
                commands.spawn((
                    Name::new(root_name),
                    SpeakerPropRoot,
                    root_tf,
                    Visibility::default(),
                    WorldAssetRoot(scene_handle),
                ));
                continue;
            }
        }

        let root_id = commands
            .spawn((
                Name::new(root_name),
                SpeakerPropRoot,
                root_tf,
                Visibility::default(),
            ))
            .id();

        match pl.role {
            SpeakerRole::LineArrayTop => {
                let trim_h = (pl.acoustic_pos_rart[2] - pl.floor_pos_rart[2]) as f32;
                spawn_vtx_a8_hung_array_children(&mut commands, root_id, &mut meshes, &mats, trim_h);
            }
            SpeakerRole::SubwooferStack => {
                spawn_vtx_b18_sub_stack_children(
                    &mut commands,
                    root_id,
                    &mut meshes,
                    &mats,
                    sub_mode == SubCardioidMode::Cardioid,
                );
            }
            SpeakerRole::CompactSubwoofer => {
                spawn_compact_sub_children(&mut commands, root_id, &mut meshes, &mats);
            }
            SpeakerRole::HeightMonitor => {
                spawn_height_monitor_children(&mut commands, root_id, &mut meshes, &mats);
            }
            SpeakerRole::FullRange => match kind {
                SpeakerVisualKind::OmniSphere => {
                    spawn_omni_sphere_children(
                        &mut commands,
                        root_id,
                        &mut meshes,
                        &mats,
                        (pl.acoustic_pos_rart[2] - pl.floor_pos_rart[2]).clamp(0.4, 2.5) as f32,
                    );
                }
                SpeakerVisualKind::JblL100ClassicMkii => {
                    let mirror_x = if pl.id.contains("left") || pl.id == "FL" || pl.id == "LS" || pl.id == "LRS" {
                        -1.0
                    } else {
                        1.0
                    };
                    spawn_jbl_l100_children(
                        &mut commands,
                        root_id,
                        &mut meshes,
                        &mats,
                        grille,
                        mirror_x,
                    );
                }
                SpeakerVisualKind::Jbl4367 => {
                    spawn_jbl_4367_children(&mut commands, root_id, &mut meshes, &mats);
                }
                SpeakerVisualKind::JblVtxA8B18LineArray => {
                    // 5.1 / 7.1.4 环绕模式下若当前选定为线阵组，各环绕声道回退为精简书架/监听箱体，避免 12 串巨型吊挂线阵遮挡视线
                    spawn_generic_monitor_children(&mut commands, root_id, &mut meshes, &mats);
                }
                SpeakerVisualKind::GenericMonitor => {
                    spawn_generic_monitor_children(&mut commands, root_id, &mut meshes, &mats);
                }
            },
        }
    }
}

struct SpeakerMaterials {
    walnut: Handle<StandardMaterial>,
    matte_black: Handle<StandardMaterial>,
    dark_steel: Handle<StandardMaterial>,
    brushed_alu: Handle<StandardMaterial>,
    brass: Handle<StandardMaterial>,
    white_pulp: Handle<StandardMaterial>,
    dark_cone: Handle<StandardMaterial>,
    rubber_surround: Handle<StandardMaterial>,
    titanium_dome: Handle<StandardMaterial>,
    jbl_blue: Handle<StandardMaterial>,
    jbl_orange_foam: Handle<StandardMaterial>,
    black_foam: Handle<StandardMaterial>,
    jbl_badge_orange: Handle<StandardMaterial>,
    omni_orb: Handle<StandardMaterial>,
    port_cavity: Handle<StandardMaterial>,
}

impl SpeakerMaterials {
    fn new(materials: &mut Assets<StandardMaterial>) -> Self {
        Self {
            walnut: materials.add(StandardMaterial {
                base_color: Color::srgb(0.36, 0.21, 0.11),
                perceptual_roughness: 0.48,
                metallic: 0.02,
                ..default()
            }),
            matte_black: materials.add(StandardMaterial {
                base_color: Color::srgb(0.06, 0.065, 0.075),
                perceptual_roughness: 0.72,
                metallic: 0.08,
                ..default()
            }),
            dark_steel: materials.add(StandardMaterial {
                base_color: Color::srgb(0.11, 0.12, 0.14),
                perceptual_roughness: 0.34,
                metallic: 0.84,
                ..default()
            }),
            brushed_alu: materials.add(StandardMaterial {
                base_color: Color::srgb(0.76, 0.78, 0.81),
                perceptual_roughness: 0.28,
                metallic: 0.88,
                ..default()
            }),
            brass: materials.add(StandardMaterial {
                base_color: Color::srgb(0.86, 0.68, 0.36),
                emissive: LinearRgba::rgb(0.12, 0.08, 0.02),
                perceptual_roughness: 0.24,
                metallic: 0.86,
                ..default()
            }),
            white_pulp: materials.add(StandardMaterial {
                base_color: Color::srgb(0.91, 0.90, 0.87),
                perceptual_roughness: 0.82,
                metallic: 0.0,
                ..default()
            }),
            dark_cone: materials.add(StandardMaterial {
                base_color: Color::srgb(0.14, 0.15, 0.17),
                perceptual_roughness: 0.75,
                metallic: 0.05,
                ..default()
            }),
            rubber_surround: materials.add(StandardMaterial {
                base_color: Color::srgb(0.08, 0.08, 0.09),
                perceptual_roughness: 0.42,
                metallic: 0.04,
                ..default()
            }),
            titanium_dome: materials.add(StandardMaterial {
                base_color: Color::srgb(0.84, 0.85, 0.88),
                perceptual_roughness: 0.18,
                metallic: 0.94,
                ..default()
            }),
            jbl_blue: materials.add(StandardMaterial {
                base_color: Color::srgb(0.09, 0.28, 0.56),
                perceptual_roughness: 0.52,
                metallic: 0.10,
                ..default()
            }),
            jbl_orange_foam: materials.add(StandardMaterial {
                base_color: Color::srgb(0.84, 0.31, 0.06),
                perceptual_roughness: 0.94,
                metallic: 0.0,
                ..default()
            }),
            black_foam: materials.add(StandardMaterial {
                base_color: Color::srgb(0.08, 0.085, 0.09),
                perceptual_roughness: 0.95,
                metallic: 0.0,
                ..default()
            }),
            jbl_badge_orange: materials.add(StandardMaterial {
                base_color: Color::srgb(0.96, 0.38, 0.07),
                emissive: LinearRgba::rgb(0.18, 0.06, 0.01),
                perceptual_roughness: 0.35,
                metallic: 0.25,
                ..default()
            }),
            omni_orb: materials.add(StandardMaterial {
                base_color: Color::srgb(0.98, 0.42, 0.24),
                emissive: LinearRgba::rgb(2.4, 0.68, 0.24),
                perceptual_roughness: 0.22,
                metallic: 0.15,
                ..default()
            }),
            port_cavity: materials.add(StandardMaterial {
                base_color: Color::srgb(0.015, 0.015, 0.018),
                perceptual_roughness: 0.98,
                metallic: 0.0,
                ..default()
            }),
        }
    }
}

fn spawn_part(
    commands: &mut Commands,
    parent: Entity,
    mesh: Handle<Mesh>,
    mat: Handle<StandardMaterial>,
    transform: Transform,
) {
    let child = commands
        .spawn((Mesh3d(mesh), MeshMaterial3d(mat), transform))
        .id();
    commands.entity(parent).add_child(child);
}

/// 1) Omni 全向声学测量球 + 黄铜方向环 + 落地支架。
fn spawn_omni_sphere_children(
    commands: &mut Commands,
    root: Entity,
    meshes: &mut Assets<Mesh>,
    mats: &SpeakerMaterials,
    center_h: f32,
) {
    let orb = meshes.add(Sphere::new(0.20));
    let ring = meshes.add(Torus::new(0.24, 0.016));
    let pole_h = (center_h - 0.20).max(0.2);
    let pole = meshes.add(Cylinder::new(0.020, pole_h));
    let base = meshes.add(Cylinder::new(0.26, 0.032));

    spawn_part(
        commands,
        root,
        orb,
        mats.omni_orb.clone(),
        Transform::from_xyz(0.0, center_h, 0.0),
    );
    spawn_part(
        commands,
        root,
        ring,
        mats.brass.clone(),
        Transform::from_xyz(0.0, center_h, 0.0),
    );
    spawn_part(
        commands,
        root,
        pole,
        mats.dark_steel.clone(),
        Transform::from_xyz(0.0, pole_h * 0.5, 0.0),
    );
    spawn_part(
        commands,
        root,
        base,
        mats.dark_steel.clone(),
        Transform::from_xyz(0.0, 0.016, 0.0),
    );
}

/// 2) **JBL L100 Classic MKII** 1:1 真实尺寸建模（`389.6 × 636.5 × 371.5 mm` + 7° 仰角 JS-120 脚架）。
///    局部 `-Z` 为音箱正前面板，`y = 0` 精准贴地；所有前后部件保持 ≥ 2 mm 清晰层间距，零 Z-fighting。
fn spawn_jbl_l100_children(
    commands: &mut Commands,
    root: Entity,
    meshes: &mut Assets<Mesh>,
    mats: &SpeakerMaterials,
    grille: GrilleStyle,
    mirror_x: f32,
) {
    let w = 0.3896f32;
    let h = 0.6365f32;
    let d = 0.3715f32;

    // ── JS-120 黑色钢制低矮仰角脚架（前高 ~0.235 m，后高 ~0.185 m，7° 仰角对准观众耳高）
    let stand_front_h = 0.235f32;
    let stand_back_h = 0.185f32;
    let leg_x = w * 0.44;
    let leg_zf = -d * 0.38;
    let leg_zb = d * 0.38;
    let front_leg = meshes.add(Cuboid::new(0.024, stand_front_h, 0.024));
    let back_leg = meshes.add(Cuboid::new(0.024, stand_back_h, 0.024));
    let side_rail = meshes.add(Cuboid::new(0.020, 0.022, d * 0.74));
    let cross_bar = meshes.add(Cuboid::new(w * 0.84, 0.020, 0.020));
    let back_stop = meshes.add(Cuboid::new(w * 0.82, 0.13, 0.016));

    let tilt_rad = 7.0f32.to_radians();
    for sx in [-1.0f32, 1.0] {
        spawn_part(
            commands,
            root,
            front_leg.clone(),
            mats.dark_steel.clone(),
            Transform::from_xyz(sx * leg_x, stand_front_h * 0.5, leg_zf),
        );
        spawn_part(
            commands,
            root,
            back_leg.clone(),
            mats.dark_steel.clone(),
            Transform::from_xyz(sx * leg_x, stand_back_h * 0.5, leg_zb),
        );
        spawn_part(
            commands,
            root,
            side_rail.clone(),
            mats.dark_steel.clone(),
            Transform::from_xyz(sx * leg_x, 0.208, 0.0)
                .with_rotation(Quat::from_rotation_x(tilt_rad)),
        );
        spawn_part(
            commands,
            root,
            side_rail.clone(),
            mats.dark_steel.clone(),
            Transform::from_xyz(sx * leg_x, 0.022, 0.0),
        );
    }
    spawn_part(
        commands,
        root,
        cross_bar.clone(),
        mats.dark_steel.clone(),
        Transform::from_xyz(0.0, 0.222, leg_zf),
    );
    spawn_part(
        commands,
        root,
        cross_bar,
        mats.dark_steel.clone(),
        Transform::from_xyz(0.0, 0.178, leg_zb),
    );
    spawn_part(
        commands,
        root,
        back_stop,
        mats.dark_steel.clone(),
        Transform::from_xyz(0.0, 0.245, leg_zb + 0.020)
            .with_rotation(Quat::from_rotation_x(tilt_rad)),
    );

    // ── 箱体子根（位于脚架托面上，带真实 7° 后仰角：绕 +X 正旋转使 -Z 略向上抬）
    let cab_center_y = 0.224 + h * 0.5;
    let cab_root = commands
        .spawn((
            Name::new("L100_Cabinet"),
            Transform::from_xyz(0.0, cab_center_y, 0.0)
                .with_rotation(Quat::from_rotation_x(tilt_rad)),
            Visibility::default(),
        ))
        .id();
    commands.entity(root).add_child(cab_root);

    spawn_jbl_l100_cabinet_body(commands, cab_root, meshes, mats, grille, mirror_x);
}

/// JBL L100 Classic MKII 纯箱体（几何中心位于局部原点，`-Z` 为正前面板，适用于任意 3D 支架）。
fn spawn_jbl_l100_cabinet_body(
    commands: &mut Commands,
    cab_root: Entity,
    meshes: &mut Assets<Mesh>,
    mats: &SpeakerMaterials,
    grille: GrilleStyle,
    mirror_x: f32,
) {
    let w = 0.3896f32;
    let h = 0.6365f32;
    let d = 0.3715f32;

    // 严格分层的 Z 坐标布局（零共面，彻底杜绝 Z-fighting）：
    // - 胡桃木主箱体：z ∈ [-d/2 + 0.032, +d/2]
    // - 哑光黑前障板：z ∈ [-d/2 + 0.022, -d/2 + 0.030]（与主箱体隔 2 mm，外轮廓缩进前框内侧 1 mm）
    // - 四周胡桃木前框：z ∈ [-d/2, -d/2 + 0.0315]（仅接在主箱体前面，无重叠共面）
    let body_d = d - 0.032;
    spawn_part(
        commands,
        cab_root,
        meshes.add(Cuboid::new(w, h, body_d)),
        mats.walnut.clone(),
        Transform::from_xyz(0.0, 0.0, 0.016),
    );
    let rim_t = 0.018f32;
    let rim_d = 0.0315f32;
    let rim_z = -d * 0.5 + rim_d * 0.5;
    // 上/下/左/右胡桃木前框（左右框高度严格卡在上下框之间，杜绝角部共面）
    spawn_part(
        commands,
        cab_root,
        meshes.add(Cuboid::new(w, rim_t, rim_d)),
        mats.walnut.clone(),
        Transform::from_xyz(0.0, h * 0.5 - rim_t * 0.5, rim_z),
    );
    spawn_part(
        commands,
        cab_root,
        meshes.add(Cuboid::new(w, rim_t, rim_d)),
        mats.walnut.clone(),
        Transform::from_xyz(0.0, -h * 0.5 + rim_t * 0.5, rim_z),
    );
    let inner_h = h - 2.0 * rim_t - 0.001;
    spawn_part(
        commands,
        cab_root,
        meshes.add(Cuboid::new(rim_t, inner_h, rim_d)),
        mats.walnut.clone(),
        Transform::from_xyz(-w * 0.5 + rim_t * 0.5, 0.0, rim_z),
    );
    spawn_part(
        commands,
        cab_root,
        meshes.add(Cuboid::new(rim_t, inner_h, rim_d)),
        mats.walnut.clone(),
        Transform::from_xyz(w * 0.5 - rim_t * 0.5, 0.0, rim_z),
    );

    // 哑光黑内凹前障板（前面位于 baffle_front_z = -d/2 + 0.022，完全独立于胡桃木箱体与边框）
    let baffle_front_z = -d * 0.5 + 0.022;
    spawn_part(
        commands,
        cab_root,
        meshes.add(Cuboid::new(w - 2.0 * rim_t - 0.002, h - 2.0 * rim_t - 0.002, 0.008)),
        mats.matte_black.clone(),
        Transform::from_xyz(0.0, 0.0, baffle_front_z + 0.004),
    );

    let rot_face = Quat::from_rotation_x(FRAC_PI_2);

    // ── ① 标志性 12 英寸白色纯纸盆低音单元 JW300SW-8（位于中下部）
    let woofer_y = -0.115f32;
    spawn_part(
        commands,
        cab_root,
        meshes.add(Cylinder::new(0.124, 0.006)),
        mats.white_pulp.clone(),
        Transform::from_xyz(0.0, woofer_y, baffle_front_z - 0.004).with_rotation(rot_face),
    );
    spawn_part(
        commands,
        cab_root,
        meshes.add(Torus::new(0.130, 0.011)),
        mats.rubber_surround.clone(),
        Transform::from_xyz(0.0, woofer_y, baffle_front_z - 0.008).with_rotation(rot_face),
    );
    spawn_part(
        commands,
        cab_root,
        meshes.add(Torus::new(0.146, 0.010)),
        mats.brushed_alu.clone(),
        Transform::from_xyz(0.0, woofer_y, baffle_front_z - 0.006).with_rotation(rot_face),
    );
    spawn_part(
        commands,
        cab_root,
        meshes.add(Torus::new(0.086, 0.003)),
        mats.white_pulp.clone(),
        Transform::from_xyz(0.0, woofer_y, baffle_front_z - 0.009).with_rotation(rot_face),
    );
    spawn_part(
        commands,
        cab_root,
        meshes.add(Sphere::new(0.044)),
        mats.white_pulp.clone(),
        Transform::from_xyz(0.0, woofer_y, baffle_front_z - 0.006)
            .with_scale(Vec3::new(1.0, 1.0, 0.42)),
    );

    // ── ② 5.25 英寸中音单元 JM125PC-8（镜像对称于左右音箱内侧）
    let mid_x = 0.072 * mirror_x;
    let mid_y = 0.138f32;
    spawn_part(
        commands,
        cab_root,
        meshes.add(Cylinder::new(0.060, 0.006)),
        mats.dark_cone.clone(),
        Transform::from_xyz(mid_x, mid_y, baffle_front_z - 0.004).with_rotation(rot_face),
    );
    spawn_part(
        commands,
        cab_root,
        meshes.add(Torus::new(0.068, 0.006)),
        mats.brushed_alu.clone(),
        Transform::from_xyz(mid_x, mid_y, baffle_front_z - 0.006).with_rotation(rot_face),
    );
    spawn_part(
        commands,
        cab_root,
        meshes.add(Sphere::new(0.020)),
        mats.matte_black.clone(),
        Transform::from_xyz(mid_x, mid_y, baffle_front_z - 0.006)
            .with_scale(Vec3::new(1.0, 1.0, 0.45)),
    );

    // ── ③ 1 英寸钛膜球顶高音 JT025Ti2-4 + 浅波导透镜
    let tw_x = -0.055 * mirror_x;
    let tw_y = 0.215f32;
    spawn_part(
        commands,
        cab_root,
        meshes.add(Cylinder::new(0.044, 0.006)),
        mats.dark_steel.clone(),
        Transform::from_xyz(tw_x, tw_y, baffle_front_z - 0.004).with_rotation(rot_face),
    );
    spawn_part(
        commands,
        cab_root,
        meshes.add(Sphere::new(0.016)),
        mats.titanium_dome.clone(),
        Transform::from_xyz(tw_x, tw_y, baffle_front_z - 0.008)
            .with_scale(Vec3::new(1.0, 1.0, 0.55)),
    );
    spawn_part(
        commands,
        cab_root,
        meshes.add(Cuboid::new(0.040, 0.006, 0.005)),
        mats.matte_black.clone(),
        Transform::from_xyz(tw_x, tw_y, baffle_front_z - 0.018),
    );

    // ── ④ 前置低音倒相孔
    let port_x = -0.095 * mirror_x;
    let port_y = 0.115f32;
    spawn_part(
        commands,
        cab_root,
        meshes.add(Cylinder::new(0.034, 0.006)),
        mats.port_cavity.clone(),
        Transform::from_xyz(port_x, port_y, baffle_front_z - 0.004).with_rotation(rot_face),
    );
    spawn_part(
        commands,
        cab_root,
        meshes.add(Torus::new(0.038, 0.006)),
        mats.dark_steel.clone(),
        Transform::from_xyz(port_x, port_y, baffle_front_z - 0.006).with_rotation(rot_face),
    );

    // ── ⑤ 高频/中频 L-Pad 衰减面板 + 双旋钮 + JBL 铭牌
    let plate_x = 0.088 * mirror_x;
    let plate_y = 0.248f32;
    spawn_part(
        commands,
        cab_root,
        meshes.add(Cuboid::new(0.115, 0.056, 0.006)),
        mats.brushed_alu.clone(),
        Transform::from_xyz(plate_x, plate_y, baffle_front_z - 0.004),
    );
    for kx in [-0.026f32, 0.026] {
        spawn_part(
            commands,
            cab_root,
            meshes.add(Cylinder::new(0.011, 0.014)),
            mats.matte_black.clone(),
            Transform::from_xyz(plate_x + kx, plate_y, baffle_front_z - 0.012)
                .with_rotation(rot_face),
        );
    }
    spawn_part(
        commands,
        cab_root,
        meshes.add(Cuboid::new(0.042, 0.024, 0.006)),
        mats.jbl_badge_orange.clone(),
        Transform::from_xyz(-0.125 * mirror_x, -0.275, baffle_front_z - 0.004),
    );

    // ── ⑥ 可选经典 Quadrex 3D 格子海绵网罩（橘色 / 黑色）
    if grille != GrilleStyle::Exposed {
        let foam_mat = match grille {
            GrilleStyle::OrangeQuadrex => mats.jbl_orange_foam.clone(),
            GrilleStyle::BlackQuadrex => mats.black_foam.clone(),
            GrilleStyle::Exposed => unreachable!(),
        };
        let gw = w - 2.0 * rim_t - 0.008;
        let gh = h - 2.0 * rim_t - 0.008;
        let gz = -d * 0.5 + 0.006;
        spawn_part(
            commands,
            cab_root,
            meshes.add(Cuboid::new(gw, gh, 0.010)),
            foam_mat.clone(),
            Transform::from_xyz(0.0, 0.0, gz + 0.005),
        );
        let cols = 6usize;
        let rows = 10usize;
        let cell_w = gw / cols as f32;
        let cell_h = gh / rows as f32;
        let block_mesh = meshes.add(Cuboid::new(cell_w * 0.78, cell_h * 0.78, 0.014));
        for r in 0..rows {
            for c in 0..cols {
                let x = -gw * 0.5 + (c as f32 + 0.5) * cell_w;
                let y = -gh * 0.5 + (r as f32 + 0.5) * cell_h;
                spawn_part(
                    commands,
                    cab_root,
                    block_mesh.clone(),
                    foam_mat.clone(),
                    Transform::from_xyz(x, y, gz - 0.008),
                );
            }
        }
        spawn_part(
            commands,
            cab_root,
            meshes.add(Cuboid::new(0.046, 0.026, 0.006)),
            mats.brushed_alu.clone(),
            Transform::from_xyz(gw * 0.34 * mirror_x, -gh * 0.42, gz - 0.019),
        );
    }
}

/// 3) **JBL 4367 Studio Monitor** 1:1 真实尺寸建模（`560 × 941 × 425 mm` 旗舰 15" + HDI 号角监听箱）。
///    所有箱体/边框/前障板/号角严格 Z 分层（≥ 2 mm 间距），杜绝任何 Z-fighting。
fn spawn_jbl_4367_children(
    commands: &mut Commands,
    root: Entity,
    meshes: &mut Assets<Mesh>,
    mats: &SpeakerMaterials,
) {
    let w = 0.560f32;
    let h = 0.941f32;
    let d = 0.425f32;
    let plinth_h = 0.042f32;
    let rot_face = Quat::from_rotation_x(FRAC_PI_2);

    // ── 底部重型黑钢底座 + 四枚黄铜避震脚钉（精准落在 y = 0.0）
    let spike_h = 0.022f32;
    let spike_mesh = meshes.add(Cone::new(0.014, spike_h));
    for sx in [-1.0f32, 1.0] {
        for sz in [-1.0f32, 1.0] {
            spawn_part(
                commands,
                root,
                spike_mesh.clone(),
                mats.brass.clone(),
                Transform::from_xyz(sx * (w * 0.42), spike_h * 0.5, sz * (d * 0.40))
                    .with_rotation(Quat::from_rotation_x(std::f32::consts::PI)),
            );
        }
    }
    spawn_part(
        commands,
        root,
        meshes.add(Cuboid::new(w * 0.96, plinth_h - spike_h, d * 0.94)),
        mats.dark_steel.clone(),
        Transform::from_xyz(0.0, spike_h + (plinth_h - spike_h) * 0.5, 0.0),
    );

    // ── 大型胡桃木主箱体（严格位于 z ∈ [-d/2 + 0.032, +d/2]，不与前障板共面）
    let cy = plinth_h + h * 0.5;
    spawn_part(
        commands,
        root,
        meshes.add(Cuboid::new(w, h, d - 0.032)),
        mats.walnut.clone(),
        Transform::from_xyz(0.0, cy, 0.016),
    );

    // 前框饰条（z ∈ [-d/2, -d/2 + 0.0315]，与主箱体无共面）
    let rim = 0.020f32;
    let rim_d = 0.0315f32;
    let front_z = -d * 0.5;
    let rim_z = front_z + rim_d * 0.5;
    spawn_part(
        commands,
        root,
        meshes.add(Cuboid::new(w, rim, rim_d)),
        mats.walnut.clone(),
        Transform::from_xyz(0.0, plinth_h + h - rim * 0.5, rim_z),
    );
    spawn_part(
        commands,
        root,
        meshes.add(Cuboid::new(w, rim, rim_d)),
        mats.walnut.clone(),
        Transform::from_xyz(0.0, plinth_h + rim * 0.5, rim_z),
    );
    let inner_h = h - 2.0 * rim - 0.001;
    for sx in [-1.0f32, 1.0] {
        spawn_part(
            commands,
            root,
            meshes.add(Cuboid::new(rim, inner_h, rim_d)),
            mats.walnut.clone(),
            Transform::from_xyz(sx * (w * 0.5 - rim * 0.5), cy, rim_z),
        );
    }

    // 整张哑光黑内凹前障板（前面位于 baffle_front_z = -d/2 + 0.022，完全独立于胡桃木箱体）
    let baffle_front_z = front_z + 0.022;
    let inner_w = w - 2.0 * rim - 0.002;
    spawn_part(
        commands,
        root,
        meshes.add(Cuboid::new(inner_w, h - 2.0 * rim - 0.002, 0.008)),
        mats.matte_black.clone(),
        Transform::from_xyz(0.0, cy, baffle_front_z + 0.004),
    );
    // 标志性 JBL 监听蓝色中腰控制饰带 + HF/UHF 衰减旋钮 + 银色铭牌（凸出于前障板前 6 mm）
    let strip_y = plinth_h + h * 0.625;
    spawn_part(
        commands,
        root,
        meshes.add(Cuboid::new(inner_w - 0.002, 0.052, 0.008)),
        mats.jbl_blue.clone(),
        Transform::from_xyz(0.0, strip_y, baffle_front_z - 0.005),
    );
    spawn_part(
        commands,
        root,
        meshes.add(Cuboid::new(0.11, 0.030, 0.006)),
        mats.brushed_alu.clone(),
        Transform::from_xyz(0.0, strip_y, baffle_front_z - 0.013),
    );
    for kx in [-0.145f32, 0.145] {
        spawn_part(
            commands,
            root,
            meshes.add(Cylinder::new(0.013, 0.014)),
            mats.brushed_alu.clone(),
            Transform::from_xyz(kx, strip_y, baffle_front_z - 0.015).with_rotation(rot_face),
        );
    }

    // ── 上半部超大 HDI 双辐射号角波导（标志性宽口几何 + D2430K 压缩驱动器喉口）
    let horn_y = plinth_h + h * 0.815;
    let horn_w = inner_w - 0.004;
    let horn_h = 0.295f32;
    spawn_part(
        commands,
        root,
        meshes.add(Cuboid::new(horn_w, horn_h, 0.014)),
        mats.matte_black.clone(),
        Transform::from_xyz(0.0, horn_y, baffle_front_z - 0.008),
    );
    let lip_h = 0.042f32;
    for sy in [-1.0f32, 1.0] {
        spawn_part(
            commands,
            root,
            meshes.add(Cuboid::new(horn_w * 0.94, lip_h, 0.036)),
            mats.dark_steel.clone(),
            Transform::from_xyz(0.0, horn_y + sy * (horn_h * 0.40), baffle_front_z - 0.020)
                .with_rotation(Quat::from_rotation_x(sy * 0.24)),
        );
    }
    for sx in [-1.0f32, 1.0] {
        spawn_part(
            commands,
            root,
            meshes.add(Cuboid::new(0.075, horn_h * 0.66, 0.036)),
            mats.dark_steel.clone(),
            Transform::from_xyz(sx * (horn_w * 0.41), horn_y, baffle_front_z - 0.020)
                .with_rotation(Quat::from_rotation_y(-sx * 0.28)),
        );
    }
    spawn_part(
        commands,
        root,
        meshes.add(Cuboid::new(horn_w * 0.56, horn_h * 0.44, 0.008)),
        mats.port_cavity.clone(),
        Transform::from_xyz(0.0, horn_y, baffle_front_z - 0.019),
    );
    spawn_part(
        commands,
        root,
        meshes.add(Cylinder::new(0.028, 0.008)),
        mats.titanium_dome.clone(),
        Transform::from_xyz(0.0, horn_y, baffle_front_z - 0.026).with_rotation(rot_face),
    );

    // ── 下半部 15 英寸 2216Nd 巨型低音单元（外径 380 mm）
    let woofer_y = plinth_h + 0.345f32;
    spawn_part(
        commands,
        root,
        meshes.add(Cylinder::new(0.165, 0.008)),
        mats.dark_cone.clone(),
        Transform::from_xyz(0.0, woofer_y, baffle_front_z - 0.005).with_rotation(rot_face),
    );
    spawn_part(
        commands,
        root,
        meshes.add(Torus::new(0.172, 0.014)),
        mats.rubber_surround.clone(),
        Transform::from_xyz(0.0, woofer_y, baffle_front_z - 0.010).with_rotation(rot_face),
    );
    spawn_part(
        commands,
        root,
        meshes.add(Torus::new(0.192, 0.012)),
        mats.brushed_alu.clone(),
        Transform::from_xyz(0.0, woofer_y, baffle_front_z - 0.008).with_rotation(rot_face),
    );
    spawn_part(
        commands,
        root,
        meshes.add(Torus::new(0.115, 0.004)),
        mats.matte_black.clone(),
        Transform::from_xyz(0.0, woofer_y, baffle_front_z - 0.011).with_rotation(rot_face),
    );
    spawn_part(
        commands,
        root,
        meshes.add(Sphere::new(0.056)),
        mats.matte_black.clone(),
        Transform::from_xyz(0.0, woofer_y, baffle_front_z - 0.008)
            .with_scale(Vec3::new(1.0, 1.0, 0.42)),
    );

    // ── 左右双前置倒相孔（低音下方两侧）
    let port_y = plinth_h + 0.095f32;
    for sx in [-1.0f32, 1.0] {
        let px = sx * 0.175;
        spawn_part(
            commands,
            root,
            meshes.add(Cylinder::new(0.040, 0.006)),
            mats.port_cavity.clone(),
            Transform::from_xyz(px, port_y, baffle_front_z - 0.004).with_rotation(rot_face),
        );
        spawn_part(
            commands,
            root,
            meshes.add(Torus::new(0.044, 0.008)),
            mats.dark_steel.clone(),
            Transform::from_xyz(px, port_y, baffle_front_z - 0.007).with_rotation(rot_face),
        );
    }
}

/// 4) **JBL VTX A8 × 6 吊挂 J 型弯曲线阵**（精确 `.gll` 尺寸 `762 × 258 × 379 mm`、`NextPivot = 0.227 m`、
///    `A8 BP` 吊挂架 + 双钢索吊链 + 6 只渐进张角 `[0°, 0.5°, 1°, 2°, 3°, 4°]` 线阵单元）。
fn spawn_vtx_a8_hung_array_children(
    commands: &mut Commands,
    root: Entity,
    meshes: &mut Assets<Mesh>,
    mats: &SpeakerMaterials,
    trim_height_m: f32,
) {
    let w = 0.762f32;
    let h = 0.220f32; // 箱体垂直净高（支点间距 0.227 m，留 7 mm 机械缝隙防重叠）
    let d = 0.379f32;
    let pivot_step = 0.227f32;
    let roof_y = 8.40f32;
    // 默认最低吊装高度 3.25 m 时 bumper_y = 3.98 m（与 6 箱 J 曲线声学中心精确对齐），
    // 上调吊装高度滑块时整串线阵与电动葫芦同步抬升、顶部钢索随距顶棚净空自适应伸缩。
    let bumper_y = (trim_height_m + 0.73).clamp(3.98, roof_y - 0.45);

    // ── ① 顶部双钢索吊装链（从 A8 BP 吊挂架直达音乐厅天花板钢梁）
    let chain_h = (roof_y - bumper_y).max(0.25);
    let chain_mesh = meshes.add(Cylinder::new(0.011, chain_h));
    let motor_mesh = meshes.add(Cuboid::new(0.16, 0.24, 0.14));
    for sz in [-0.26f32, 0.26] {
        spawn_part(
            commands,
            root,
            chain_mesh.clone(),
            mats.brushed_alu.clone(),
            Transform::from_xyz(0.0, bumper_y + 0.04 + chain_h * 0.5, sz),
        );
        // 顶部电动葫芦电机壳
        spawn_part(
            commands,
            root,
            motor_mesh.clone(),
            mats.dark_steel.clone(),
            Transform::from_xyz(0.0, bumper_y + 0.28, sz),
        );
    }

    // ── ② A8 BP 专业钢制吊挂主梁（734 × 44 × 660 mm，含前后吊耳横梁）
    let site_tilt_deg = 7.0f32; // 整串线阵俯角 -7°（向下俯视观众席）
    spawn_part(
        commands,
        root,
        meshes.add(Cuboid::new(0.075, 0.068, 0.76)),
        mats.dark_steel.clone(),
        Transform::from_xyz(0.0, bumper_y + 0.03, 0.0),
    );
    spawn_part(
        commands,
        root,
        meshes.add(Cuboid::new(0.74, 0.044, 0.36)),
        mats.dark_steel.clone(),
        Transform::from_xyz(0.0, bumper_y - 0.02, 0.0)
            .with_rotation(Quat::from_rotation_x(-site_tilt_deg.to_radians())),
    );

    // ── ③ 6 只 VTX A8 按真实渐进张角链式吊挂（J 型曲线）
    let splays_deg = [0.0f32, 0.5, 1.0, 2.0, 3.0, 4.0];
    let box_body_mesh = meshes.add(Cuboid::new(w, h, d - 0.028));
    let grille_mesh = meshes.add(Cuboid::new(w - 0.036, h - 0.016, 0.012));
    let horn_slot_mesh = meshes.add(Cuboid::new(0.11, h - 0.028, 0.008));
    let rig_bar_mesh = meshes.add(Cuboid::new(0.022, h + 0.018, 0.036));
    let badge_mesh = meshes.add(Cuboid::new(0.044, 0.026, 0.006));

    let mut cur_y = bumper_y - 0.055;
    let mut cur_z = 0.0f32;
    let mut cum_pitch_deg = site_tilt_deg;

    for &splay in &splays_deg {
        cum_pitch_deg += splay;
        let pitch_rad = cum_pitch_deg.to_radians();
        // 绕局部 +X 负旋转使前面板 (-Z) 向下俯角 pitch_rad；同时下一支点沿弯曲线略微向 +Z 退缩形成 J 曲线
        let step_y = -pivot_step * pitch_rad.cos();
        let step_z = pivot_step * pitch_rad.sin();
        let box_center_y = cur_y + 0.5 * step_y;
        let box_center_z = cur_z + 0.5 * step_z;

        let box_root = commands
            .spawn((
                Transform::from_xyz(0.0, box_center_y, box_center_z)
                    .with_rotation(Quat::from_rotation_x(-pitch_rad)),
                Visibility::default(),
            ))
            .id();
        commands.entity(root).add_child(box_root);

        // 哑光深炭黑 DuraFlex 箱体主体（后退 28 mm，与前网罩完全分离零 Z-fighting）
        spawn_part(
            commands,
            box_root,
            box_body_mesh.clone(),
            mats.matte_black.clone(),
            Transform::from_xyz(0.0, 0.0, 0.014),
        );
        // 前凸穿孔钢网罩（位于 -d/2 + 0.010）
        let grille_z = -d * 0.5 + 0.010;
        spawn_part(
            commands,
            box_root,
            grille_mesh.clone(),
            mats.dark_steel.clone(),
            Transform::from_xyz(0.0, 0.0, grille_z),
        );
        // 中央 RBI 辐射边界集成波导竖缝饰条
        spawn_part(
            commands,
            box_root,
            horn_slot_mesh.clone(),
            mats.port_cavity.clone(),
            Transform::from_xyz(0.0, 0.0, grille_z - 0.009),
        );
        // 两侧标志性银色快速锁定吊装连杆
        for sx in [-1.0f32, 1.0] {
            spawn_part(
                commands,
                box_root,
                rig_bar_mesh.clone(),
                mats.brushed_alu.clone(),
                Transform::from_xyz(sx * (w * 0.5 + 0.008), 0.0, -d * 0.25),
            );
            spawn_part(
                commands,
                box_root,
                rig_bar_mesh.clone(),
                mats.brushed_alu.clone(),
                Transform::from_xyz(sx * (w * 0.5 + 0.008), 0.0, d * 0.25),
            );
        }
        // 中央下方经典 JBL 橘色小标
        spawn_part(
            commands,
            box_root,
            badge_mesh.clone(),
            mats.jbl_badge_orange.clone(),
            Transform::from_xyz(0.0, -h * 0.30, grille_z - 0.012),
        );

        cur_y += step_y;
        cur_z += step_z;
    }
}

/// 5) **JBL VTX B18 × 2 落地 18" 超低音堆叠**（精确 `.gll` 尺寸 `734 × 564 × 758 mm`）。
///    - 标准模式：两只 B18 均朝前（`-Z`）；
///    - 心形模式（`cardioid = true`）：上层 B18 真实反转 180° 朝后，露出背面铝制接线板与把手，还原真实巡演心形超低阵！
fn spawn_vtx_b18_sub_stack_children(
    commands: &mut Commands,
    root: Entity,
    meshes: &mut Assets<Mesh>,
    mats: &SpeakerMaterials,
    cardioid: bool,
) {
    let w = 0.734f32;
    let h = 0.556f32; // 单箱净高（叠加步距 0.564 m，留 8 mm 橡胶脚垫缝隙）
    let d = 0.758f32;
    let rot_face = Quat::from_rotation_x(FRAC_PI_2);

    let body_mesh = meshes.add(Cuboid::new(w, h, d - 0.032));
    let grille_mesh = meshes.add(Cuboid::new(w - 0.044, h - 0.044, 0.014));
    let port_mesh = meshes.add(Cuboid::new(w - 0.060, 0.072, 0.010));
    let woofer_ring = meshes.add(Torus::new(0.205, 0.014));
    let woofer_cone = meshes.add(Cylinder::new(0.195, 0.008));
    let rear_plate = meshes.add(Cuboid::new(0.18, 0.14, 0.008));
    let handle_bar = meshes.add(Cuboid::new(0.020, 0.15, 0.06));
    let badge_mesh = meshes.add(Cuboid::new(0.056, 0.034, 0.006));

    for layer in 0..2usize {
        let cy = 0.006 + layer as f32 * 0.564 + h * 0.5;
        let flipped = cardioid && layer == 1;
        let rot = if flipped {
            Quat::from_rotation_y(std::f32::consts::PI)
        } else {
            Quat::IDENTITY
        };
        let sub_root = commands
            .spawn((Transform::from_xyz(0.0, cy, 0.0).with_rotation(rot), Visibility::default()))
            .id();
        commands.entity(root).add_child(sub_root);

        // 哑光深炭黑厚重箱体
        spawn_part(
            commands,
            sub_root,
            body_mesh.clone(),
            mats.matte_black.clone(),
            Transform::from_xyz(0.0, 0.0, 0.016),
        );
        // 标志性前穿孔钢网罩 + 隐约透出的 18" 2288H 巨型低音轮廓 + 底部大型滑流倒相口
        let fz = -d * 0.5 + 0.010;
        spawn_part(
            commands,
            sub_root,
            grille_mesh.clone(),
            mats.dark_steel.clone(),
            Transform::from_xyz(0.0, 0.0, fz),
        );
        spawn_part(
            commands,
            sub_root,
            woofer_cone.clone(),
            mats.dark_cone.clone(),
            Transform::from_xyz(0.0, 0.04, fz - 0.008).with_rotation(rot_face),
        );
        spawn_part(
            commands,
            sub_root,
            woofer_ring.clone(),
            mats.matte_black.clone(),
            Transform::from_xyz(0.0, 0.04, fz - 0.011).with_rotation(rot_face),
        );
        spawn_part(
            commands,
            sub_root,
            port_mesh.clone(),
            mats.port_cavity.clone(),
            Transform::from_xyz(0.0, -h * 0.37, fz - 0.010),
        );
        spawn_part(
            commands,
            sub_root,
            badge_mesh.clone(),
            mats.jbl_badge_orange.clone(),
            Transform::from_xyz(w * 0.38, h * 0.36, fz - 0.011),
        );
        // 背面银色 SpeakON 接线面板（心形反转时正面可见，极具识别度！）
        spawn_part(
            commands,
            sub_root,
            rear_plate.clone(),
            mats.brushed_alu.clone(),
            Transform::from_xyz(0.0, -0.04, d * 0.5 + 0.003),
        );
        // 两侧搬运把手金属槽
        for sx in [-1.0f32, 1.0] {
            spawn_part(
                commands,
                sub_root,
                handle_bar.clone(),
                mats.brushed_alu.clone(),
                Transform::from_xyz(sx * (w * 0.5 + 0.005), 0.0, 0.0),
            );
        }
    }
}

/// 6) 通用实测监听音箱回退模型（用户自行放入任意 CTA-2034 CSV / Klippel 数据时自动使用）。
fn spawn_generic_monitor_children(
    commands: &mut Commands,
    root: Entity,
    meshes: &mut Assets<Mesh>,
    mats: &SpeakerMaterials,
) {
    let stand_h = 0.56f32;
    let w = 0.30f32;
    let h = 0.50f32;
    let d = 0.32f32;
    let rot_face = Quat::from_rotation_x(FRAC_PI_2);

    spawn_part(
        commands,
        root,
        meshes.add(Cuboid::new(0.32, 0.025, 0.34)),
        mats.dark_steel.clone(),
        Transform::from_xyz(0.0, 0.0125, 0.0),
    );
    spawn_part(
        commands,
        root,
        meshes.add(Cylinder::new(0.032, stand_h)),
        mats.dark_steel.clone(),
        Transform::from_xyz(0.0, stand_h * 0.5, 0.0),
    );
    let cy = stand_h + h * 0.5;
    spawn_part(
        commands,
        root,
        meshes.add(Cuboid::new(w, h, d)),
        mats.walnut.clone(),
        Transform::from_xyz(0.0, cy, 0.0),
    );
    let fz = -d * 0.5;
    spawn_part(
        commands,
        root,
        meshes.add(Torus::new(0.095, 0.009)),
        mats.brushed_alu.clone(),
        Transform::from_xyz(0.0, cy - 0.08, fz - 0.003).with_rotation(rot_face),
    );
    spawn_part(
        commands,
        root,
        meshes.add(Cylinder::new(0.088, 0.006)),
        mats.dark_cone.clone(),
        Transform::from_xyz(0.0, cy - 0.08, fz - 0.001).with_rotation(rot_face),
    );
    spawn_part(
        commands,
        root,
        meshes.add(Cylinder::new(0.042, 0.006)),
        mats.dark_steel.clone(),
        Transform::from_xyz(0.0, cy + 0.12, fz - 0.003).with_rotation(rot_face),
    );
    spawn_part(
        commands,
        root,
        meshes.add(Sphere::new(0.015)),
        mats.titanium_dome.clone(),
        Transform::from_xyz(0.0, cy + 0.12, fz - 0.006).with_scale(Vec3::new(1.0, 1.0, 0.55)),
    );
}

/// 7) 5.1 / 7.1.4 环绕系统单箱落地 LFE 超低音（`480 × 520 × 520 mm`，简洁利落无视觉堆叠遮挡）。
fn spawn_compact_sub_children(
    commands: &mut Commands,
    root: Entity,
    meshes: &mut Assets<Mesh>,
    mats: &SpeakerMaterials,
) {
    let w = 0.48f32;
    let h = 0.52f32;
    let d = 0.52f32;
    let rot_face = Quat::from_rotation_x(FRAC_PI_2);
    let cy = 0.016 + h * 0.5;

    // 底部防滑胶垫
    spawn_part(
        commands,
        root,
        meshes.add(Cuboid::new(w * 0.92, 0.016, d * 0.92)),
        mats.dark_steel.clone(),
        Transform::from_xyz(0.0, 0.008, 0.0),
    );
    // 哑光炭黑箱体
    spawn_part(
        commands,
        root,
        meshes.add(Cuboid::new(w, h, d - 0.020)),
        mats.matte_black.clone(),
        Transform::from_xyz(0.0, cy, 0.010),
    );
    let fz = -d * 0.5 + 0.006;
    spawn_part(
        commands,
        root,
        meshes.add(Cylinder::new(0.155, 0.008)),
        mats.dark_cone.clone(),
        Transform::from_xyz(0.0, cy + 0.03, fz - 0.004).with_rotation(rot_face),
    );
    spawn_part(
        commands,
        root,
        meshes.add(Torus::new(0.165, 0.012)),
        mats.brushed_alu.clone(),
        Transform::from_xyz(0.0, cy + 0.03, fz - 0.007).with_rotation(rot_face),
    );
    spawn_part(
        commands,
        root,
        meshes.add(Cuboid::new(w * 0.78, 0.052, 0.008)),
        mats.port_cavity.clone(),
        Transform::from_xyz(0.0, cy - h * 0.36, fz - 0.005),
    );
    spawn_part(
        commands,
        root,
        meshes.add(Cuboid::new(0.044, 0.024, 0.006)),
        mats.jbl_badge_orange.clone(),
        Transform::from_xyz(w * 0.36, cy + h * 0.38, fz - 0.006),
    );
}

/// 8) 7.1.4 全景声天花/高空悬吊监听音箱（局部原点为声学中心，`-Z` 精确瞄准皇帝位 MP1）。
fn spawn_height_monitor_children(
    commands: &mut Commands,
    root: Entity,
    meshes: &mut Assets<Mesh>,
    mats: &SpeakerMaterials,
) {
    let w = 0.24f32;
    let h = 0.34f32;
    let d = 0.24f32;
    let rot_face = Quat::from_rotation_x(FRAC_PI_2);

    // 紧致监听箱体
    spawn_part(
        commands,
        root,
        meshes.add(Cuboid::new(w, h, d)),
        mats.matte_black.clone(),
        Transform::IDENTITY,
    );
    // U 型金属吊装支架
    spawn_part(
        commands,
        root,
        meshes.add(Cuboid::new(w + 0.04, 0.018, 0.036)),
        mats.brushed_alu.clone(),
        Transform::from_xyz(0.0, h * 0.5 + 0.025, 0.0),
    );
    for sx in [-1.0f32, 1.0] {
        spawn_part(
            commands,
            root,
            meshes.add(Cuboid::new(0.016, h * 0.55, 0.030)),
            mats.dark_steel.clone(),
            Transform::from_xyz(sx * (w * 0.5 + 0.012), h * 0.25, 0.0),
        );
    }
    let fz = -d * 0.5;
    spawn_part(
        commands,
        root,
        meshes.add(Cylinder::new(0.072, 0.006)),
        mats.dark_cone.clone(),
        Transform::from_xyz(0.0, -0.055, fz - 0.003).with_rotation(rot_face),
    );
    spawn_part(
        commands,
        root,
        meshes.add(Torus::new(0.078, 0.007)),
        mats.brushed_alu.clone(),
        Transform::from_xyz(0.0, -0.055, fz - 0.005).with_rotation(rot_face),
    );
    spawn_part(
        commands,
        root,
        meshes.add(Cylinder::new(0.034, 0.006)),
        mats.dark_steel.clone(),
        Transform::from_xyz(0.0, 0.085, fz - 0.003).with_rotation(rot_face),
    );
    spawn_part(
        commands,
        root,
        meshes.add(Sphere::new(0.013)),
        mats.titanium_dome.clone(),
        Transform::from_xyz(0.0, 0.085, fz - 0.006).with_scale(Vec3::new(1.0, 1.0, 0.55)),
    );
    spawn_part(
        commands,
        root,
        meshes.add(Cuboid::new(0.036, 0.018, 0.005)),
        mats.jbl_badge_orange.clone(),
        Transform::from_xyz(0.0, -h * 0.42, fz - 0.004),
    );
}

/// 居中 Omni 全向测量球（无自带落地柱，供参数化支架挂载）。
fn spawn_centered_omni_sphere_children(
    commands: &mut Commands,
    root: Entity,
    meshes: &mut Assets<Mesh>,
    mats: &SpeakerMaterials,
) {
    spawn_part(
        commands,
        root,
        meshes.add(Sphere::new(0.20)),
        mats.omni_orb.clone(),
        Transform::IDENTITY,
    );
    spawn_part(
        commands,
        root,
        meshes.add(Torus::new(0.24, 0.016)),
        mats.brass.clone(),
        Transform::IDENTITY,
    );
}

/// 居中 JBL 4367 主箱体（几何中心位于局部原点，复用原始 1:1 真实建模平移 `-cy`）。
fn spawn_centered_jbl_4367_cabinet(
    commands: &mut Commands,
    root: Entity,
    meshes: &mut Assets<Mesh>,
    mats: &SpeakerMaterials,
) {
    let cy = 0.042 + 0.941 * 0.5;
    let inner = commands
        .spawn((Transform::from_xyz(0.0, -cy, 0.0), Visibility::default()))
        .id();
    commands.entity(root).add_child(inner);
    spawn_jbl_4367_children(commands, inner, meshes, mats);
}

/// 居中通用监听箱体（几何中心位于局部原点，无内置脚架）。
fn spawn_centered_generic_monitor_cabinet(
    commands: &mut Commands,
    root: Entity,
    meshes: &mut Assets<Mesh>,
    mats: &SpeakerMaterials,
) {
    let w = 0.30f32;
    let h = 0.50f32;
    let d = 0.32f32;
    let rot_face = Quat::from_rotation_x(FRAC_PI_2);
    spawn_part(
        commands,
        root,
        meshes.add(Cuboid::new(w, h, d)),
        mats.walnut.clone(),
        Transform::IDENTITY,
    );
    let fz = -d * 0.5;
    spawn_part(
        commands,
        root,
        meshes.add(Torus::new(0.095, 0.009)),
        mats.brushed_alu.clone(),
        Transform::from_xyz(0.0, -0.08, fz - 0.003).with_rotation(rot_face),
    );
    spawn_part(
        commands,
        root,
        meshes.add(Cylinder::new(0.088, 0.006)),
        mats.dark_cone.clone(),
        Transform::from_xyz(0.0, -0.08, fz - 0.001).with_rotation(rot_face),
    );
    spawn_part(
        commands,
        root,
        meshes.add(Cylinder::new(0.042, 0.006)),
        mats.dark_steel.clone(),
        Transform::from_xyz(0.0, 0.12, fz - 0.003).with_rotation(rot_face),
    );
    spawn_part(
        commands,
        root,
        meshes.add(Sphere::new(0.015)),
        mats.titanium_dome.clone(),
        Transform::from_xyz(0.0, 0.12, fz - 0.006).with_scale(Vec3::new(1.0, 1.0, 0.55)),
    );
}

/// 居中紧凑超低音箱体（几何中心位于局部原点）。
fn spawn_centered_compact_sub_children(
    commands: &mut Commands,
    root: Entity,
    meshes: &mut Assets<Mesh>,
    mats: &SpeakerMaterials,
) {
    let cy = 0.016 + 0.52 * 0.5;
    let inner = commands
        .spawn((Transform::from_xyz(0.0, -cy, 0.0), Visibility::default()))
        .id();
    commands.entity(root).add_child(inner);
    spawn_compact_sub_children(commands, inner, meshes, mats);
}

/// 按参数化安装硬件类型（`FloorStand` / `WallBracket` / `CeilingRig`）从单源运动学结果生成 PBR 支架几何。
fn spawn_mount_hardware(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    mats: &SpeakerMaterials,
    mount: &MountAssembly,
    ev: &EvaluatedRig,
) {
    match mount {
        MountAssembly::FloorStand { .. } => {
            let hw_root = commands
                .spawn((
                    Name::new(format!("MountFloorStand_{}", ev.id)),
                    SpeakerPropRoot,
                    Transform::IDENTITY,
                    Visibility::default(),
                ))
                .id();
            let base_r = ev.base_radius_m.clamp(0.14, 0.45);
            let base_h = 0.032f32;
            // 加重圆形钢制底座
            spawn_part(
                commands,
                hw_root,
                meshes.add(Cylinder::new(base_r, base_h)),
                mats.dark_steel.clone(),
                Transform::from_translation(ev.anchor_bevy + Vec3::Y * (base_h * 0.5)),
            );
            // 竖直伸缩支撑立柱（精准连接底座顶面到托盘支点）
            let pole_h = (ev.pivot_bevy.y - (ev.anchor_bevy.y + base_h)).max(0.08);
            spawn_part(
                commands,
                hw_root,
                meshes.add(Cylinder::new(0.022, pole_h)),
                mats.dark_steel.clone(),
                Transform::from_translation(
                    ev.anchor_bevy + Vec3::Y * (base_h + pole_h * 0.5),
                ),
            );
            // 顶部倾斜托盘与俯仰铰链
            let tray_w = (ev.obb_half_extents_bevy.x * 1.75).max(0.18);
            let tray_d = (ev.obb_half_extents_bevy.z * 1.65).max(0.18);
            spawn_part(
                commands,
                hw_root,
                meshes.add(Cylinder::new(0.034, 0.045)),
                mats.brushed_alu.clone(),
                Transform::from_translation(ev.pivot_bevy),
            );
            let tray_pos = ev.obb_center_bevy
                - ev.obb_rotation_bevy * Vec3::new(0.0, ev.obb_half_extents_bevy.y + 0.009, 0.0);
            spawn_part(
                commands,
                hw_root,
                meshes.add(Cuboid::new(tray_w, 0.018, tray_d)),
                mats.dark_steel.clone(),
                Transform::from_translation(tray_pos).with_rotation(ev.obb_rotation_bevy),
            );
        }
        MountAssembly::WallBracket { .. } => {
            let hw_root = commands
                .spawn((
                    Name::new(format!("MountWallBracket_{}", ev.id)),
                    SpeakerPropRoot,
                    Transform::IDENTITY,
                    Visibility::default(),
                ))
                .id();
            let n = ev.wall_normal_bevy.unwrap_or(Vec3::NEG_Z).normalize_or(Vec3::NEG_Z);
            let up = if n.y.abs() > 0.95 { Vec3::X } else { Vec3::Y };
            let flange_rot = Transform::IDENTITY.looking_to(n, up).rotation;
            // 墙面安装法兰板（贴墙放置）
            spawn_part(
                commands,
                hw_root,
                meshes.add(Cuboid::new(0.15, 0.20, 0.018)),
                mats.dark_steel.clone(),
                Transform::from_translation(ev.anchor_bevy + n * 0.009).with_rotation(flange_rot),
            );
            // 4 枚固定膨胀螺栓
            let bolt_mesh = meshes.add(Cylinder::new(0.007, 0.012));
            for sx in [-0.052f32, 0.052] {
                for sy in [-0.072f32, 0.072] {
                    let bpos = ev.anchor_bevy + flange_rot * Vec3::new(sx, sy, -0.020);
                    spawn_part(
                        commands,
                        hw_root,
                        bolt_mesh.clone(),
                        mats.brushed_alu.clone(),
                        Transform::from_translation(bpos)
                            .with_rotation(flange_rot * Quat::from_rotation_x(FRAC_PI_2)),
                    );
                }
            }
            // 墙面伸出悬臂与球形万向节
            let arm_vec = ev.pivot_bevy - (ev.anchor_bevy + n * 0.018);
            let arm_len = arm_vec.length().max(0.04);
            let arm_dir = arm_vec.normalize_or(n);
            let arm_rot = Quat::from_rotation_arc(Vec3::Y, arm_dir);
            spawn_part(
                commands,
                hw_root,
                meshes.add(Cylinder::new(0.018, arm_len)),
                mats.dark_steel.clone(),
                Transform::from_translation(ev.anchor_bevy + n * 0.018 + arm_vec * 0.5)
                    .with_rotation(arm_rot),
            );
            // 球头万向关节（位于箱体背面与臂端衔接处）
            let rear_joint =
                ev.obb_center_bevy + ev.obb_rotation_bevy * Vec3::new(0.0, 0.0, ev.obb_half_extents_bevy.z);
            spawn_part(
                commands,
                hw_root,
                meshes.add(Sphere::new(0.036)),
                mats.brushed_alu.clone(),
                Transform::from_translation(rear_joint),
            );
        }
        MountAssembly::CeilingRig { .. } => {
            let hw_root = commands
                .spawn((
                    Name::new(format!("MountCeilingRig_{}", ev.id)),
                    SpeakerPropRoot,
                    Transform::IDENTITY,
                    Visibility::default(),
                ))
                .id();
            // 天花固定圆盘
            spawn_part(
                commands,
                hw_root,
                meshes.add(Cylinder::new(0.085, 0.020)),
                mats.dark_steel.clone(),
                Transform::from_translation(ev.anchor_bevy - Vec3::Y * 0.010),
            );
            // 单钢索或双钢索吊装线
            let wire_len = (ev.anchor_bevy.y - ev.pivot_bevy.y).max(0.06);
            let wire_mesh = meshes.add(Cylinder::new(0.0055, wire_len));
            let cab_right_horiz = {
                let r = ev.obb_rotation_bevy * Vec3::X;
                Vec3::new(r.x, 0.0, r.z).normalize_or(Vec3::X)
            };
            let yoke_half_w = ev.obb_half_extents_bevy.x + 0.025;
            if ev.dual_wire {
                for sx in [-1.0f32, 1.0] {
                    let off = cab_right_horiz * (sx * yoke_half_w * 0.78);
                    let mid = Vec3::new(
                        ev.anchor_bevy.x + off.x,
                        ev.pivot_bevy.y + wire_len * 0.5,
                        ev.anchor_bevy.z + off.z,
                    );
                    spawn_part(
                        commands,
                        hw_root,
                        wire_mesh.clone(),
                        mats.brushed_alu.clone(),
                        Transform::from_translation(mid),
                    );
                }
            } else {
                let mid = Vec3::new(
                    ev.anchor_bevy.x,
                    ev.pivot_bevy.y + wire_len * 0.5,
                    ev.anchor_bevy.z,
                );
                spawn_part(
                    commands,
                    hw_root,
                    wire_mesh,
                    mats.brushed_alu.clone(),
                    Transform::from_translation(mid),
                );
            }
            // 顶部横梁 U 型吊轭 + 两侧吊臂
            let yoke_yaw = Quat::from_rotation_arc(Vec3::X, cab_right_horiz);
            spawn_part(
                commands,
                hw_root,
                meshes.add(Cuboid::new(yoke_half_w * 2.0, 0.022, 0.032)),
                mats.brushed_alu.clone(),
                Transform::from_translation(ev.pivot_bevy).with_rotation(yoke_yaw),
            );
            let arm_drop = (ev.pivot_bevy.y - ev.obb_center_bevy.y).max(0.08);
            let arm_mesh = meshes.add(Cuboid::new(0.016, arm_drop, 0.028));
            for sx in [-1.0f32, 1.0] {
                let off = cab_right_horiz * (sx * yoke_half_w);
                spawn_part(
                    commands,
                    hw_root,
                    arm_mesh.clone(),
                    mats.dark_steel.clone(),
                    Transform::from_translation(
                        ev.pivot_bevy + off - Vec3::Y * (arm_drop * 0.5),
                    )
                    .with_rotation(yoke_yaw),
                );
            }
        }
        MountAssembly::FreeMount { .. } => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speaker_transform_aligns_local_front_minus_z_with_rart_aim_and_toein() {
        // 左音箱位于 y = -2.1，内拗 +16° 指向观众席中轴 (+X, +Y)
        let toe_rad = 16.0f64.to_radians();
        let aim_l = [toe_rad.cos(), toe_rad.sin(), 0.0];
        let tf_l = speaker_transform_bevy([0.0, -2.1, 0.0], aim_l);
        let front_world = (tf_l.rotation * Vec3::NEG_Z).normalize();
        let want_front = rart_to_bevy_vec3(aim_l).normalize();
        assert!(
            front_world.dot(want_front) > 0.9999,
            "左音箱前面板朝向 {front_world:?} 未对齐 aim_rart {want_front:?}"
        );
        // 底座精准落在舞台高度 y = 0.0
        assert!(tf_l.translation.y.abs() < 1e-6);

        // 右音箱位于 y = +2.1，内拗 -16° 指向观众席中轴 (+X, -Y)
        let aim_r = [toe_rad.cos(), -toe_rad.sin(), 0.0];
        let tf_r = speaker_transform_bevy([0.0, 2.1, 0.0], aim_r);
        let front_r = (tf_r.rotation * Vec3::NEG_Z).normalize();
        let want_r = rart_to_bevy_vec3(aim_r).normalize();
        assert!(
            front_r.dot(want_r) > 0.9999,
            "右音箱前面板朝向 {front_r:?} 未对齐 aim_rart {want_r:?}"
        );
        // 左/右箱体的水平前向射线必须向中轴 x=0 收敛（即 Bevy X 分量方向相反）
        assert!(
            tf_l.translation.x > 1.0 && front_world.x < -0.1,
            "左音箱应位于 Bevy +X 侧并朝 -X（中轴）内拗"
        );
        assert!(
            tf_r.translation.x < -1.0 && front_r.x > 0.1,
            "右音箱应位于 Bevy -X 侧并朝 +X（中轴）内拗"
        );
    }
}
