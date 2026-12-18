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

use crate::audio::AudioBridge;
use crate::coords::rart_to_bevy_vec3;

/// 内置音箱视觉建模类型。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeakerVisualKind {
    OmniSphere,
    JblL100ClassicMkii,
    Jbl4367,
    GenericMonitor,
}

impl SpeakerVisualKind {
    /// 根据目录/文件名称自动推断内置 3D 模型类型。
    pub fn from_name_hint(name: &str) -> Self {
        let lower = name.to_ascii_lowercase();
        if lower.contains("omni") {
            Self::OmniSphere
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
            Self::GenericMonitor => 0.92,
        }
    }
}

/// JBL L100 Classic 经典 Quadrex 泡沫网罩状态。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GrilleStyle {
    Exposed,
    OrangeQuadrex,
    BlackQuadrex,
}

impl GrilleStyle {
    pub fn label(self) -> &'static str {
        match self {
            Self::Exposed => "露单元 (裸箱)",
            Self::OrangeQuadrex => "橘色 Quadrex 网罩",
            Self::BlackQuadrex => "黑色 Quadrex 网罩",
        }
    }
}

/// 舞台声源摆位模式。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeakerLayoutMode {
    /// 真实大礼堂立体声左右摆位（含 Toe-in 内拗角，立体声 WAV 独立分左右声道渲染）。
    StereoPair,
    /// 舞台中置单声源（适合与传统单点测量球参考对比）。
    MonoCenter,
}

impl SpeakerLayoutMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::StereoPair => "立体声双箱 (L/R + Toe-in)",
            Self::MonoCenter => "单声道中置 (Center)",
        }
    }
}

/// 单个舞台音箱的实时物理位姿（声学与 3D 视觉严格共用同一份坐标与朝向）。
#[derive(Debug, Clone)]
pub struct SpeakerPlacement {
    pub id: String,
    /// 舞台地板接触点（RART Z-up，米）。
    pub floor_pos_rart: [f64; 3],
    /// 声学发射中心（RART Z-up，米，用于直达/早期/指向性计算）。
    pub acoustic_pos_rart: [f64; 3],
    /// 水平声学主轴单位向量（RART 世界系，含 Toe-in 内拗角）。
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
    existing: Query<Entity, With<SpeakerPropRoot>>,
    mut sync_state: ResMut<SpeakerPropsSyncState>,
    audio: NonSend<AudioBridge>,
    asset_server: Res<AssetServer>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    if sync_state.synced_revision == audio.visual_revision && !existing.is_empty() {
        return;
    }
    sync_state.synced_revision = audio.visual_revision;

    for e in &existing {
        commands.entity(e).despawn();
    }

    let (kind, model_glb) = audio
        .active_speaker()
        .map(|s| (s.visual_kind, s.model_glb.clone()))
        .unwrap_or((SpeakerVisualKind::OmniSphere, None));
    let grille = audio.grille_style;
    let mats = SpeakerMaterials::new(&mut materials);

    for pl in &audio.placements {
        let root_tf = speaker_transform_bevy(pl.floor_pos_rart, pl.aim_rart);
        let root_name = format!("SpeakerProp_{}", pl.id);

        if let Some(ref glb_path) = model_glb {
            let scene_handle: Handle<WorldAsset> =
                asset_server.load(format!("{}#Scene0", glb_path.display()));
            commands.spawn((
                Name::new(root_name),
                SpeakerPropRoot,
                root_tf,
                Visibility::default(),
                WorldAssetRoot(scene_handle),
            ));
            continue;
        }

        let root_id = commands
            .spawn((
                Name::new(root_name),
                SpeakerPropRoot,
                root_tf,
                Visibility::default(),
            ))
            .id();

        match kind {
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
                spawn_jbl_l100_children(&mut commands, root_id, &mut meshes, &mats, grille);
            }
            SpeakerVisualKind::Jbl4367 => {
                spawn_jbl_4367_children(&mut commands, root_id, &mut meshes, &mats);
            }
            SpeakerVisualKind::GenericMonitor => {
                spawn_generic_monitor_children(&mut commands, root_id, &mut meshes, &mats);
            }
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
///    局部 `-Z` 为音箱正前面板，`y = 0` 精准贴地。
fn spawn_jbl_l100_children(
    commands: &mut Commands,
    root: Entity,
    meshes: &mut Assets<Mesh>,
    mats: &SpeakerMaterials,
    grille: GrilleStyle,
) {
    let w = 0.3896f32;
    let h = 0.6365f32;
    let d = 0.3715f32;

    // ── JS-120 黑色钢制低矮仰角脚架（前高 ~0.23 m，后高 ~0.18 m，7° 仰角对准观众耳高）
    let stand_front_h = 0.235f32;
    let stand_back_h = 0.185f32;
    let leg_x = w * 0.44;
    let leg_zf = -d * 0.38;
    let leg_zb = d * 0.38;
    let front_leg = meshes.add(Cuboid::new(0.024, stand_front_h, 0.024));
    let back_leg = meshes.add(Cuboid::new(0.024, stand_back_h, 0.024));
    let side_rail = meshes.add(Cuboid::new(0.024, 0.024, d * 0.80));
    let cross_bar = meshes.add(Cuboid::new(w * 0.90, 0.024, 0.024));
    let back_stop = meshes.add(Cuboid::new(w * 0.86, 0.14, 0.018));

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
        // 顶部倾斜托梁
        spawn_part(
            commands,
            root,
            side_rail.clone(),
            mats.dark_steel.clone(),
            Transform::from_xyz(sx * leg_x, 0.210, 0.0)
                .with_rotation(Quat::from_rotation_x(tilt_rad)),
        );
        // 底部稳固横梁
        spawn_part(
            commands,
            root,
            side_rail.clone(),
            mats.dark_steel.clone(),
            Transform::from_xyz(sx * leg_x, 0.024, 0.0),
        );
    }
    spawn_part(
        commands,
        root,
        cross_bar.clone(),
        mats.dark_steel.clone(),
        Transform::from_xyz(0.0, 0.228, leg_zf),
    );
    spawn_part(
        commands,
        root,
        cross_bar,
        mats.dark_steel.clone(),
        Transform::from_xyz(0.0, 0.184, leg_zb),
    );
    spawn_part(
        commands,
        root,
        back_stop,
        mats.dark_steel.clone(),
        Transform::from_xyz(0.0, 0.25, leg_zb + 0.016)
            .with_rotation(Quat::from_rotation_x(tilt_rad)),
    );

    // ── 箱体子根（位于脚架托面上，带真实 7° 后仰角：绕 +X 正旋转使 -Z 略向上抬）
    let cab_center_y = 0.218 + h * 0.5;
    let cab_root = commands
        .spawn((
            Name::new("L100_Cabinet"),
            Transform::from_xyz(0.0, cab_center_y, 0.0)
                .with_rotation(Quat::from_rotation_x(tilt_rad)),
            Visibility::default(),
        ))
        .id();
    commands.entity(root).add_child(cab_root);

    // 胡桃木主箱体 + 标志性前凸胡桃木边框（形成前障板内凹槽）
    let body_d = d - 0.024;
    spawn_part(
        commands,
        cab_root,
        meshes.add(Cuboid::new(w, h, body_d)),
        mats.walnut.clone(),
        Transform::from_xyz(0.0, 0.0, 0.012),
    );
    let rim_t = 0.018f32;
    let rim_d = 0.026f32;
    let rim_z = -d * 0.5 + rim_d * 0.5;
    // 上/下/左/右胡桃木前框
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
    spawn_part(
        commands,
        cab_root,
        meshes.add(Cuboid::new(rim_t, h - 2.0 * rim_t, rim_d)),
        mats.walnut.clone(),
        Transform::from_xyz(-w * 0.5 + rim_t * 0.5, 0.0, rim_z),
    );
    spawn_part(
        commands,
        cab_root,
        meshes.add(Cuboid::new(rim_t, h - 2.0 * rim_t, rim_d)),
        mats.walnut.clone(),
        Transform::from_xyz(w * 0.5 - rim_t * 0.5, 0.0, rim_z),
    );

    // 哑光黑内凹前障板
    let baffle_z = -d * 0.5 + 0.024;
    spawn_part(
        commands,
        cab_root,
        meshes.add(Cuboid::new(w - 2.0 * rim_t, h - 2.0 * rim_t, 0.008)),
        mats.matte_black.clone(),
        Transform::from_xyz(0.0, 0.0, baffle_z + 0.004),
    );

    // 辅助闭包：面向 -Z 放置圆柱/圆环（Bevy Cylinder/Torus 默认轴为 +Y，绕 X 转 +90° 朝向 -Z）
    let rot_face = Quat::from_rotation_x(FRAC_PI_2);

    // ── ① 标志性 12 英寸白色纯纸盆低音单元 JW300SW-8（位于中下部）
    let woofer_y = -0.115f32;
    spawn_part(
        commands,
        cab_root,
        meshes.add(Torus::new(0.146, 0.011)),
        mats.brushed_alu.clone(),
        Transform::from_xyz(0.0, woofer_y, baffle_z - 0.003).with_rotation(rot_face),
    );
    spawn_part(
        commands,
        cab_root,
        meshes.add(Torus::new(0.130, 0.012)),
        mats.rubber_surround.clone(),
        Transform::from_xyz(0.0, woofer_y, baffle_z - 0.004).with_rotation(rot_face),
    );
    // 白色纸盆（浅扁圆盘 + 标志性白色大防尘帽 + 同心加强肋环）
    spawn_part(
        commands,
        cab_root,
        meshes.add(Cylinder::new(0.124, 0.008)),
        mats.white_pulp.clone(),
        Transform::from_xyz(0.0, woofer_y, baffle_z - 0.001).with_rotation(rot_face),
    );
    spawn_part(
        commands,
        cab_root,
        meshes.add(Torus::new(0.088, 0.003)),
        mats.white_pulp.clone(),
        Transform::from_xyz(0.0, woofer_y, baffle_z - 0.005).with_rotation(rot_face),
    );
    spawn_part(
        commands,
        cab_root,
        meshes.add(Sphere::new(0.044)),
        mats.white_pulp.clone(),
        Transform::from_xyz(0.0, woofer_y, baffle_z - 0.001).with_scale(Vec3::new(1.0, 1.0, 0.45)),
    );

    // ── ② 5.25 英寸中音单元 JM125PC-8（中上部偏右）
    let mid_x = 0.072f32;
    let mid_y = 0.138f32;
    spawn_part(
        commands,
        cab_root,
        meshes.add(Torus::new(0.068, 0.006)),
        mats.brushed_alu.clone(),
        Transform::from_xyz(mid_x, mid_y, baffle_z - 0.003).with_rotation(rot_face),
    );
    spawn_part(
        commands,
        cab_root,
        meshes.add(Cylinder::new(0.060, 0.006)),
        mats.dark_cone.clone(),
        Transform::from_xyz(mid_x, mid_y, baffle_z - 0.002).with_rotation(rot_face),
    );
    spawn_part(
        commands,
        cab_root,
        meshes.add(Sphere::new(0.020)),
        mats.matte_black.clone(),
        Transform::from_xyz(mid_x, mid_y, baffle_z - 0.003).with_scale(Vec3::new(1.0, 1.0, 0.45)),
    );

    // ── ③ 1 英寸钛膜球顶高音 JT025Ti2-4 + 浅波导透镜（上部居中偏左）
    let tw_x = -0.055f32;
    let tw_y = 0.215f32;
    spawn_part(
        commands,
        cab_root,
        meshes.add(Cylinder::new(0.044, 0.006)),
        mats.dark_steel.clone(),
        Transform::from_xyz(tw_x, tw_y, baffle_z - 0.003).with_rotation(rot_face),
    );
    spawn_part(
        commands,
        cab_root,
        meshes.add(Sphere::new(0.016)),
        mats.titanium_dome.clone(),
        Transform::from_xyz(tw_x, tw_y, baffle_z - 0.006).with_scale(Vec3::new(1.0, 1.0, 0.55)),
    );
    // 声学透镜横条
    spawn_part(
        commands,
        cab_root,
        meshes.add(Cuboid::new(0.040, 0.006, 0.005)),
        mats.matte_black.clone(),
        Transform::from_xyz(tw_x, tw_y, baffle_z - 0.015),
    );

    // ── ④ 前置低音倒相孔（中上部偏左）
    let port_x = -0.095f32;
    let port_y = 0.115f32;
    spawn_part(
        commands,
        cab_root,
        meshes.add(Torus::new(0.038, 0.006)),
        mats.dark_steel.clone(),
        Transform::from_xyz(port_x, port_y, baffle_z - 0.003).with_rotation(rot_face),
    );
    spawn_part(
        commands,
        cab_root,
        meshes.add(Cylinder::new(0.034, 0.012)),
        mats.port_cavity.clone(),
        Transform::from_xyz(port_x, port_y, baffle_z + 0.002).with_rotation(rot_face),
    );

    // ── ⑤ 右上角高频/中频 L-Pad 衰减面板 + 双旋钮 + JBL 铭牌
    let plate_x = 0.088f32;
    let plate_y = 0.248f32;
    spawn_part(
        commands,
        cab_root,
        meshes.add(Cuboid::new(0.115, 0.056, 0.005)),
        mats.brushed_alu.clone(),
        Transform::from_xyz(plate_x, plate_y, baffle_z - 0.003),
    );
    for kx in [-0.026f32, 0.026] {
        spawn_part(
            commands,
            cab_root,
            meshes.add(Cylinder::new(0.011, 0.014)),
            mats.matte_black.clone(),
            Transform::from_xyz(plate_x + kx, plate_y, baffle_z - 0.010).with_rotation(rot_face),
        );
    }
    // 左下 JBL 橘色经典小铭牌
    spawn_part(
        commands,
        cab_root,
        meshes.add(Cuboid::new(0.042, 0.024, 0.005)),
        mats.jbl_badge_orange.clone(),
        Transform::from_xyz(-0.125, -0.275, baffle_z - 0.004),
    );

    // ── ⑥ 可选经典 Quadrex 3D 格子海绵网罩（橘色 / 黑色）
    if grille != GrilleStyle::Exposed {
        let foam_mat = match grille {
            GrilleStyle::OrangeQuadrex => mats.jbl_orange_foam.clone(),
            GrilleStyle::BlackQuadrex => mats.black_foam.clone(),
            GrilleStyle::Exposed => unreachable!(),
        };
        let gw = w - 2.0 * rim_t - 0.006;
        let gh = h - 2.0 * rim_t - 0.006;
        let gz = -d * 0.5 + 0.006;
        // 底层网罩背板
        spawn_part(
            commands,
            cab_root,
            meshes.add(Cuboid::new(gw, gh, 0.012)),
            foam_mat.clone(),
            Transform::from_xyz(0.0, 0.0, gz + 0.006),
        );
        // 标志性 6×10 立体凸起方块矩阵（Quadrex 华夫饼纹理）
        let cols = 6usize;
        let rows = 10usize;
        let cell_w = gw / cols as f32;
        let cell_h = gh / rows as f32;
        let block_mesh = meshes.add(Cuboid::new(cell_w * 0.78, cell_h * 0.78, 0.016));
        for r in 0..rows {
            for c in 0..cols {
                let x = -gw * 0.5 + (c as f32 + 0.5) * cell_w;
                let y = -gh * 0.5 + (r as f32 + 0.5) * cell_h;
                spawn_part(
                    commands,
                    cab_root,
                    block_mesh.clone(),
                    foam_mat.clone(),
                    Transform::from_xyz(x, y, gz - 0.006),
                );
            }
        }
        // 网罩右下角银黑经典 JBL 标志块
        spawn_part(
            commands,
            cab_root,
            meshes.add(Cuboid::new(0.046, 0.026, 0.008)),
            mats.brushed_alu.clone(),
            Transform::from_xyz(gw * 0.34, -gh * 0.42, gz - 0.016),
        );
    }
}

/// 3) **JBL 4367 Studio Monitor** 1:1 真实尺寸建模（`560 × 941 × 425 mm` 旗舰 15" + HDI 号角监听箱）。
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

    // ── 大型胡桃木箱体
    let cy = plinth_h + h * 0.5;
    spawn_part(
        commands,
        root,
        meshes.add(Cuboid::new(w, h, d - 0.018)),
        mats.walnut.clone(),
        Transform::from_xyz(0.0, cy, 0.009),
    );

    // 前框饰条
    let rim = 0.020f32;
    let front_z = -d * 0.5;
    spawn_part(
        commands,
        root,
        meshes.add(Cuboid::new(w, rim, 0.022)),
        mats.walnut.clone(),
        Transform::from_xyz(0.0, plinth_h + h - rim * 0.5, front_z + 0.011),
    );
    spawn_part(
        commands,
        root,
        meshes.add(Cuboid::new(w, rim, 0.022)),
        mats.walnut.clone(),
        Transform::from_xyz(0.0, plinth_h + rim * 0.5, front_z + 0.011),
    );
    for sx in [-1.0f32, 1.0] {
        spawn_part(
            commands,
            root,
            meshes.add(Cuboid::new(rim, h - 2.0 * rim, 0.022)),
            mats.walnut.clone(),
            Transform::from_xyz(sx * (w * 0.5 - rim * 0.5), cy, front_z + 0.011),
        );
    }

    // 下半部深邃经典 JBL Studio Monitor 哑光蓝黑障板
    let baffle_z = front_z + 0.018;
    spawn_part(
        commands,
        root,
        meshes.add(Cuboid::new(w - 2.0 * rim, h * 0.62, 0.008)),
        mats.matte_black.clone(),
        Transform::from_xyz(0.0, plinth_h + h * 0.31 + rim * 0.5, baffle_z + 0.004),
    );
    // 标志性 JBL 监听蓝色中腰控制饰带 + HF/UHF 衰减旋钮 + 银色铭牌
    let strip_y = plinth_h + h * 0.625;
    spawn_part(
        commands,
        root,
        meshes.add(Cuboid::new(w - 2.0 * rim, 0.052, 0.012)),
        mats.jbl_blue.clone(),
        Transform::from_xyz(0.0, strip_y, baffle_z - 0.002),
    );
    spawn_part(
        commands,
        root,
        meshes.add(Cuboid::new(0.11, 0.030, 0.006)),
        mats.brushed_alu.clone(),
        Transform::from_xyz(0.0, strip_y, baffle_z - 0.009),
    );
    for kx in [-0.145f32, 0.145] {
        spawn_part(
            commands,
            root,
            meshes.add(Cylinder::new(0.013, 0.016)),
            mats.brushed_alu.clone(),
            Transform::from_xyz(kx, strip_y, baffle_z - 0.010).with_rotation(rot_face),
        );
    }

    // ── 上半部超大 HDI 双辐射号角波导（标志性宽口几何 + D2430K 压缩驱动器喉口）
    let horn_y = plinth_h + h * 0.815;
    let horn_w = w - 2.0 * rim;
    let horn_h = 0.295f32;
    // 外层宽口波导框
    spawn_part(
        commands,
        root,
        meshes.add(Cuboid::new(horn_w, horn_h, 0.022)),
        mats.matte_black.clone(),
        Transform::from_xyz(0.0, horn_y, baffle_z - 0.006),
    );
    // 上下水平张开导流唇 + 左右垂直双辐射曲面阶梯（营造立体号角深邃感）
    let lip_h = 0.042f32;
    for sy in [-1.0f32, 1.0] {
        spawn_part(
            commands,
            root,
            meshes.add(Cuboid::new(horn_w * 0.94, lip_h, 0.048)),
            mats.dark_steel.clone(),
            Transform::from_xyz(0.0, horn_y + sy * (horn_h * 0.40), baffle_z - 0.016)
                .with_rotation(Quat::from_rotation_x(sy * 0.24)),
        );
    }
    for sx in [-1.0f32, 1.0] {
        spawn_part(
            commands,
            root,
            meshes.add(Cuboid::new(0.075, horn_h * 0.68, 0.048)),
            mats.dark_steel.clone(),
            Transform::from_xyz(sx * (horn_w * 0.41), horn_y, baffle_z - 0.016)
                .with_rotation(Quat::from_rotation_y(-sx * 0.28)),
        );
    }
    // 深黑号角喉口 + 钛金属相位塞亮点
    spawn_part(
        commands,
        root,
        meshes.add(Cuboid::new(horn_w * 0.56, horn_h * 0.44, 0.016)),
        mats.port_cavity.clone(),
        Transform::from_xyz(0.0, horn_y, baffle_z - 0.014),
    );
    spawn_part(
        commands,
        root,
        meshes.add(Cylinder::new(0.028, 0.012)),
        mats.titanium_dome.clone(),
        Transform::from_xyz(0.0, horn_y, baffle_z - 0.018).with_rotation(rot_face),
    );

    // ── 下半部 15 英寸 2216Nd 巨型低音单元（外径 380 mm）
    let woofer_y = plinth_h + 0.345f32;
    spawn_part(
        commands,
        root,
        meshes.add(Torus::new(0.192, 0.014)),
        mats.brushed_alu.clone(),
        Transform::from_xyz(0.0, woofer_y, baffle_z - 0.005).with_rotation(rot_face),
    );
    spawn_part(
        commands,
        root,
        meshes.add(Torus::new(0.172, 0.015)),
        mats.rubber_surround.clone(),
        Transform::from_xyz(0.0, woofer_y, baffle_z - 0.006).with_rotation(rot_face),
    );
    spawn_part(
        commands,
        root,
        meshes.add(Cylinder::new(0.165, 0.010)),
        mats.dark_cone.clone(),
        Transform::from_xyz(0.0, woofer_y, baffle_z - 0.002).with_rotation(rot_face),
    );
    spawn_part(
        commands,
        root,
        meshes.add(Torus::new(0.115, 0.004)),
        mats.matte_black.clone(),
        Transform::from_xyz(0.0, woofer_y, baffle_z - 0.007).with_rotation(rot_face),
    );
    spawn_part(
        commands,
        root,
        meshes.add(Sphere::new(0.056)),
        mats.matte_black.clone(),
        Transform::from_xyz(0.0, woofer_y, baffle_z - 0.003).with_scale(Vec3::new(1.0, 1.0, 0.42)),
    );

    // ── 左右双前置倒相孔（低音下方两侧）
    let port_y = plinth_h + 0.095f32;
    for sx in [-1.0f32, 1.0] {
        let px = sx * 0.175;
        spawn_part(
            commands,
            root,
            meshes.add(Torus::new(0.044, 0.008)),
            mats.dark_steel.clone(),
            Transform::from_xyz(px, port_y, baffle_z - 0.004).with_rotation(rot_face),
        );
        spawn_part(
            commands,
            root,
            meshes.add(Cylinder::new(0.040, 0.014)),
            mats.port_cavity.clone(),
            Transform::from_xyz(px, port_y, baffle_z + 0.002).with_rotation(rot_face),
        );
    }
}

/// 4) 通用实测监听音箱回退模型（用户自行放入任意 CTA-2034 CSV / Klippel 数据时自动使用）。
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
