//! 建筑声学 PBR 材质贴图库与左右墙面建筑标识贴图系统（`PLAN25 Phase 2`）。
//!
//! - 优先加载 `assets/textures/pbr/<slot>/` 下的真实 CC0 1K 建筑与声学 PBR 三件套
//!   （`albedo.jpg` sRGB + `normal.jpg` OpenGL 切线法线 + `arm.jpg` AO/Roughness/Metallic），
//!   缺失时自动回退至内置无缝程序化 PBR 合成器；
//! - 提供左/右侧墙面建筑标识超图形（`wall_left_signage.png` / `wall_right_signage.png`）的
//!   自动平面拟合与无镜像贴合网格生成。

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use bevy::asset::RenderAssetUsages;
use bevy::image::{
    CompressedImageFormats, ImageAddressMode, ImageFilterMode, ImageSampler,
    ImageSamplerDescriptor, ImageType,
};
use bevy::mesh::{Indices, PrimitiveTopology};
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
use rart_core::bundle::Bundle;

use crate::coords::rart_to_bevy_vec3;
use crate::room_pack::RoomPack;

const TEX_SIZE: usize = 256;

/// 建筑材质原型分类。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ArchMaterialKind {
    WoodSlats,
    Parquet,
    VelvetSeating,
    Brick,
    AcousticPanels,
    Linoleum,
    Concrete,
    Glass,
    Plaster,
}

impl ArchMaterialKind {
    pub fn from_acoustic_name(name: &str) -> Self {
        let low = name.to_ascii_lowercase();
        if low.contains("seating") || low.contains("chair") || low.contains("velvet") || low.contains("fabric") {
            Self::VelvetSeating
        } else if low.contains("parquet") || low.contains("stage") {
            Self::Parquet
        } else if low.contains("wood") || low.contains("timber") || low.contains("panel") && !low.contains("white") {
            Self::WoodSlats
        } else if low.contains("brick") || low.contains("masonry") {
            Self::Brick
        } else if low.contains("whitepanel") || low.contains("canopy") || low.contains("ceiling") {
            Self::AcousticPanels
        } else if low.contains("window") || low.contains("glass") {
            Self::Glass
        } else if low.contains("linoleum") || low.contains("floor") || low.contains("terrazzo") {
            Self::Linoleum
        } else if low.contains("concrete") || low.contains("stone") {
            Self::Concrete
        } else {
            Self::Plaster
        }
    }

    /// 每类材质在世界空间中的合理 UV 密铺倍率（tile / meter）。
    pub fn uv_scale_per_m(self) -> f32 {
        match self {
            Self::WoodSlats => 0.42,
            Self::Parquet => 0.42,
            Self::VelvetSeating => 0.90,
            Self::Brick => 0.55,
            Self::AcousticPanels => 0.35,
            Self::Linoleum => 0.50,
            Self::Concrete => 0.40,
            Self::Glass => 0.30,
            Self::Plaster => 0.38,
        }
    }

    /// 对应的 `assets/textures/pbr/<slot>/` CC0 实拍 PBR 目录名（水磨石地坪与玻璃沿用无缝程序化 PBR，避免曲面接缝畸变）。
    pub fn pbr_slot_dir(self) -> Option<&'static str> {
        match self {
            Self::WoodSlats => Some("wood_slats"),
            Self::Parquet => Some("parquet"),
            Self::VelvetSeating => Some("velvet_seating"),
            Self::Brick => Some("brick"),
            Self::AcousticPanels | Self::Plaster => Some("acoustic_panels"),
            Self::Linoleum => None,
            Self::Concrete => Some("concrete"),
            Self::Glass => None,
        }
    }

    /// 搭配 CC0 实拍贴图时的建筑色彩与粗糙度微调（保留实拍细节同时统一音乐厅暖冷平衡）。
    fn pbr_tint_and_roughness(self) -> (Color, f32) {
        match self {
            Self::Parquet => (Color::srgb(0.98, 0.94, 0.88), 0.92),
            Self::WoodSlats => (Color::srgb(1.00, 0.96, 0.92), 0.95),
            Self::VelvetSeating => (Color::srgb(0.84, 0.78, 0.80), 1.00),
            Self::Brick => (Color::srgb(1.00, 0.98, 0.95), 0.96),
            Self::AcousticPanels | Self::Plaster => (Color::srgb(1.00, 0.99, 0.96), 0.95),
            Self::Linoleum => (Color::srgb(0.92, 0.91, 0.90), 0.88),
            Self::Concrete => (Color::srgb(0.96, 0.96, 0.95), 0.96),
            Self::Glass => (Color::srgba(1.0, 1.0, 1.0, 0.46), 1.0),
        }
    }
}

fn resolve_asset_rel(rel: &str) -> Option<PathBuf> {
    let cwd = PathBuf::from(rel);
    if cwd.exists() {
        return Some(cwd);
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            let beside_exe = exe_dir.join(rel);
            if beside_exe.exists() {
                return Some(beside_exe);
            }
        }
    }
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(rel);
    if manifest.exists() {
        return Some(manifest);
    }
    None
}

fn decode_image_file(
    path: &Path,
    is_srgb: bool,
    address_mode: ImageAddressMode,
) -> Result<Image, String> {
    let bytes = std::fs::read(path)
        .map_err(|e| format!("读取贴图 {} 失败: {e}", path.display()))?;
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("jpg");
    let sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: address_mode,
        address_mode_v: address_mode,
        address_mode_w: address_mode,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        mipmap_filter: ImageFilterMode::Linear,
        anisotropy_clamp: 8,
        ..default()
    });
    Image::from_buffer(
        &bytes,
        ImageType::Extension(ext),
        CompressedImageFormats::NONE,
        is_srgb,
        sampler,
        RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
    )
    .map_err(|e| format!("解码贴图 {} 失败: {e}", path.display()))
}

fn try_load_cc0_pbr_material(
    kind: ArchMaterialKind,
    images: &mut Assets<Image>,
) -> Option<StandardMaterial> {
    let slot = kind.pbr_slot_dir()?;
    let rel_dir = format!("assets/textures/pbr/{slot}");
    let dir = resolve_asset_rel(&rel_dir)?;
    let albedo_img = decode_image_file(&dir.join("albedo.jpg"), true, ImageAddressMode::Repeat).ok()?;
    let normal_img = decode_image_file(&dir.join("normal.jpg"), false, ImageAddressMode::Repeat).ok();
    let arm_img = decode_image_file(&dir.join("arm.jpg"), false, ImageAddressMode::Repeat).ok();

    let albedo_h = images.add(albedo_img);
    let normal_h = normal_img.map(|img| images.add(img));
    let arm_h = arm_img.map(|img| images.add(img));
    let (base_color, rough_mul) = kind.pbr_tint_and_roughness();

    Some(StandardMaterial {
        base_color,
        base_color_texture: Some(albedo_h),
        normal_map_texture: normal_h,
        // Poly Haven `arm.jpg`: R=AO, G=Roughness, B=Metallic（严格对齐 glTF / Bevy 通道约定）
        metallic_roughness_texture: arm_h.clone(),
        occlusion_texture: arm_h,
        perceptual_roughness: rough_mul,
        metallic: 1.0,
        reflectance: 0.45,
        double_sided: true,
        cull_mode: None,
        alpha_mode: AlphaMode::Opaque,
        ..default()
    })
}

/// 已加载/合成的建筑 PBR 材质贴图句柄集合（优先使用 CC0 实拍 PBR，缺省无缝回退程序化贴图）。
pub struct ProceduralMaterialLibrary {
    cache: HashMap<ArchMaterialKind, Handle<StandardMaterial>>,
}

impl ProceduralMaterialLibrary {
    pub fn new() -> Self {
        Self {
            cache: HashMap::new(),
        }
    }

    pub fn get_or_build(
        &mut self,
        acoustic_name: &str,
        images: &mut Assets<Image>,
        materials: &mut Assets<StandardMaterial>,
    ) -> Handle<StandardMaterial> {
        let kind = ArchMaterialKind::from_acoustic_name(acoustic_name);
        if let Some(h) = self.cache.get(&kind) {
            return h.clone();
        }
        if let Some(mat) = try_load_cc0_pbr_material(kind, images) {
            let handle = materials.add(mat);
            self.cache.insert(kind, handle.clone());
            return handle;
        }
        let maps = synthesize_pbr_maps(kind);
        let albedo_h = images.add(make_bevy_image(maps.albedo_srgb, TextureFormat::Rgba8UnormSrgb));
        let normal_h = images.add(make_bevy_image(maps.normal_rgba, TextureFormat::Rgba8Unorm));
        let mr_h = images.add(make_bevy_image(maps.mr_rgba, TextureFormat::Rgba8Unorm));

        let is_glass = kind == ArchMaterialKind::Glass;
        let mat = StandardMaterial {
            base_color: if is_glass {
                Color::srgba(1.0, 1.0, 1.0, 0.46)
            } else {
                Color::WHITE
            },
            base_color_texture: Some(albedo_h),
            normal_map_texture: Some(normal_h),
            metallic_roughness_texture: Some(mr_h),
            // 在 glTF/Bevy 中，metallic 与 perceptual_roughness 作为乘数作用在贴图上
            perceptual_roughness: 1.0,
            metallic: if is_glass { 0.15 } else { 1.0 },
            reflectance: if is_glass { 0.75 } else { 0.45 },
            double_sided: true,
            cull_mode: None,
            alpha_mode: if is_glass {
                AlphaMode::Blend
            } else {
                AlphaMode::Opaque
            },
            ..default()
        };
        let handle = materials.add(mat);
        self.cache.insert(kind, handle.clone());
        handle
    }
}

/// 拟合得到的礼堂主侧墙平面（RART Z-up 坐标系，法向严格指向厅内）。
#[derive(Debug, Clone, Copy)]
pub struct SideWallPlane {
    /// 指向厅内的水平单位法向（RART Z-up，`nz = 0`）。
    pub inward_normal_rart: [f64; 3],
    /// 平面方程 `n · p = d`。
    pub plane_d: f64,
}

impl SideWallPlane {
    /// 给定 RART `(x, z)`，求恰好落在墙面上的点，并沿厅内法向偏移 `proud_m` 防止 Z-fighting。
    pub fn point_at(&self, x: f64, z: f64, proud_m: f64) -> [f64; 3] {
        let [nx, ny, _] = self.inward_normal_rart;
        let y_wall = (self.plane_d - nx * x) / ny;
        [x + nx * proud_m, y_wall + ny * proud_m, z]
    }
}

/// 从 `.sabundle` 几何自动提取观众席左侧（`-Y`）与右侧（`+Y`）面积最大的主垂直侧墙平面。
pub fn detect_side_wall_planes(bundle: &Bundle) -> Option<(SideWallPlane, SideWallPlane)> {
    let g = &bundle.geometry;
    let nt = g.num_triangles();
    let nv = g.vertices.len() / 3;

    let mut best_left: Option<(f64, SideWallPlane)> = None;
    let mut best_right: Option<(f64, SideWallPlane)> = None;

    for t in 0..nt {
        let i0 = g.triangles[t * 3] as usize;
        let i1 = g.triangles[t * 3 + 1] as usize;
        let i2 = g.triangles[t * 3 + 2] as usize;
        if i0 >= nv || i1 >= nv || i2 >= nv {
            continue;
        }
        let v = |i: usize| {
            [
                g.vertices[i * 3] as f64,
                g.vertices[i * 3 + 1] as f64,
                g.vertices[i * 3 + 2] as f64,
            ]
        };
        let (v0, v1, v2) = (v(i0), v(i1), v(i2));
        let cy = (v0[1] + v1[1] + v2[1]) / 3.0;
        let cz = (v0[2] + v1[2] + v2[2]) / 3.0;
        if cy.abs() < 4.0 || cz < 3.0 {
            continue;
        }
        let e1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
        let e2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];
        let cr = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        let len = (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt();
        if len < 1e-6 {
            continue;
        }
        let area = 0.5 * len;
        let mut n = [cr[0] / len, cr[1] / len, cr[2] / len];
        // 仅采纳竖直大侧墙（|ny| > 0.85, |nz| < 0.08）
        if n[1].abs() < 0.85 || n[2].abs() > 0.08 {
            continue;
        }
        // 确保法向指向厅内（y < 0 的左墙指向 +Y，y > 0 的右墙指向 -Y）
        if (cy < 0.0 && n[1] < 0.0) || (cy > 0.0 && n[1] > 0.0) {
            n = [-n[0], -n[1], -n[2]];
        }
        let hlen = n[0].hypot(n[1]);
        let n_horiz = [n[0] / hlen, n[1] / hlen, 0.0];
        let d = n_horiz[0] * v0[0] + n_horiz[1] * v0[1];
        let plane = SideWallPlane {
            inward_normal_rart: n_horiz,
            plane_d: d,
        };
        if cy < 0.0 {
            if best_left.as_ref().map(|(a, _)| area > *a).unwrap_or(true) {
                best_left = Some((area, plane));
            }
        } else if best_right.as_ref().map(|(a, _)| area > *a).unwrap_or(true) {
            best_right = Some((area, plane));
        }
    }

    match (best_left, best_right) {
        (Some((al, pl)), Some((ar, pr))) if al > 15.0 && ar > 15.0 => Some((pl, pr)),
        _ => None,
    }
}

/// 构造严格贴合建筑墙面且从厅内正视绝对无镜像、无倒置的墙面超图形四边形网格（Bevy Y-up）。
pub fn build_wall_signage_mesh(
    center_rart: [f64; 3],
    inward_normal_rart: [f64; 3],
    width_m: f32,
    height_m: f32,
) -> Mesh {
    let c = rart_to_bevy_vec3(center_rart);
    let n = rart_to_bevy_vec3(inward_normal_rart).normalize_or(Vec3::X);
    // 听者面对墙面（视线 = -n）时，屏幕向右读字方向为 (-n) × Y = Y × n；
    // 切平面向上方向严格取 n × right（使倾斜声学面板上下整幅贴合，不再穿模埋掉半截！）
    let right = Vec3::Y.cross(n).normalize_or(Vec3::Z);
    let up = n.cross(right).normalize_or(Vec3::Y);
    let hw = width_m * 0.5;
    let hh = height_m * 0.5;

    let tl = c - right * hw + up * hh;
    let tr = c + right * hw + up * hh;
    let br = c + right * hw - up * hh;
    let bl = c - right * hw - up * hh;

    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
    );
    mesh.insert_attribute(
        Mesh::ATTRIBUTE_POSITION,
        vec![tl.to_array(), tr.to_array(), br.to_array(), bl.to_array()],
    );
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, vec![n.to_array(); 4]);
    mesh.insert_attribute(
        Mesh::ATTRIBUTE_UV_0,
        vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
    );
    // CCW 绕序（从 +n 方向正视）：(BL, BR, TR) 与 (BL, TR, TL)，法向严格为 right × up = +n
    mesh.insert_indices(Indices::U32(vec![3, 2, 1, 3, 1, 0]));
    mesh
}

/// 自动拟合舞台中央最靠前的前悬声学面板平面（法向指向观众席 `+X_rart`），防止贴图埋入后方夹层。
fn detect_stage_back_wall_plane(bundle: &Bundle) -> Option<([f64; 3], f64)> {
    let g = &bundle.geometry;
    let nt = g.num_triangles();
    let nv = g.vertices.len() / 3;
    let mut best: Option<(f64, [f64; 3], f64)> = None;

    for t in 0..nt {
        let i0 = g.triangles[t * 3] as usize;
        let i1 = g.triangles[t * 3 + 1] as usize;
        let i2 = g.triangles[t * 3 + 2] as usize;
        if i0 >= nv || i1 >= nv || i2 >= nv {
            continue;
        }
        let v = |i: usize| {
            [
                g.vertices[i * 3] as f64,
                g.vertices[i * 3 + 1] as f64,
                g.vertices[i * 3 + 2] as f64,
            ]
        };
        let (v0, v1, v2) = (v(i0), v(i1), v(i2));
        let cx = (v0[0] + v1[0] + v2[0]) / 3.0;
        let cy = (v0[1] + v1[1] + v2[1]) / 3.0;
        if cx >= -5.5 || cy.abs() >= 1.5 {
            continue;
        }
        let e1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
        let e2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];
        let cr = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        let len = (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt();
        if len < 1e-6 {
            continue;
        }
        let area = 0.5 * len;
        let mut n = [cr[0] / len, cr[1] / len, cr[2] / len];
        if n[0].abs() <= 0.90 || n[1].abs() >= 0.05 {
            continue;
        }
        if n[0] < 0.0 {
            n = [-n[0], -n[1], -n[2]];
        }
        let d = n[0] * v0[0] + n[1] * v0[1] + n[2] * v0[2];
        let x_at_z2 = (d - n[2] * 2.0) / n[0];
        if area > 1.0 && best.as_ref().map(|x| x_at_z2 > x.0).unwrap_or(true) {
            best = Some((x_at_z2, n, d));
        }
    }
    best.map(|(_, n, d)| (n, d))
}

/// 在左右主侧墙与舞台中央后墙生成透明叠加的博物馆级建筑标识超图形（使用 `emissive_texture` 对齐 showcase 锐利观感）。
/// 仅对 `cr4_auditorium` 房间包启用专属标识贴图，避免在通用 `.sabundle` 房间错贴到无关墙面。
pub fn spawn_wall_signage_murals(
    commands: &mut Commands,
    pack: &RoomPack,
    bundle: &Bundle,
    meshes: &mut Assets<Mesh>,
    images: &mut Assets<Image>,
    materials: &mut Assets<StandardMaterial>,
) {
    if !pack.id.eq_ignore_ascii_case("cr4_auditorium") {
        return;
    }

    if let Some((left_wall, right_wall)) = detect_side_wall_planes(bundle) {
        let specs = [
            (
                "WallSignage_Left_Title",
                "assets/textures/wall_left_signage.png",
                left_wall,
            ),
            (
                "WallSignage_Right_SourceStandard",
                "assets/textures/wall_right_signage.png",
                right_wall,
            ),
        ];

        // 位于主观众席与舞台之间的中前区开阔上墙面（Z ∈ [5.85, 9.05]，完全避开 Z<=5.31 侧廊挡板且无任何遮挡）
        let center_x_rart = 4.2;
        let center_z_rart = 7.45;
        let width_m = 7.68f32;
        let height_m = 3.20f32;
        let proud_m = 0.036f64;

        for (entity_name, rel_tex, wall) in specs {
            let Some(tex_path) = resolve_asset_rel(rel_tex) else {
                eprintln!("[rart-ar materials] 未找到墙面建筑标识贴图: {rel_tex}");
                continue;
            };
            let Ok(img) = decode_image_file(&tex_path, true, ImageAddressMode::ClampToEdge) else {
                eprintln!("[rart-ar materials] 解码墙面建筑标识贴图失败: {}", tex_path.display());
                continue;
            };
            let tex_h = images.add(img);
            let center_rart = wall.point_at(center_x_rart, center_z_rart, proud_m);
            let mesh = build_wall_signage_mesh(center_rart, wall.inward_normal_rart, width_m, height_m);
            let mat = materials.add(StandardMaterial {
                base_color: Color::WHITE,
                base_color_texture: Some(tex_h.clone()),
                // 绑定 emissive_texture 仅让字形/徽标自发光（零灰底），对齐 showcase `emissiveMap`
                emissive: LinearRgba::rgb(0.42, 0.39, 0.34),
                emissive_texture: Some(tex_h),
                perceptual_roughness: 0.72,
                metallic: 0.08,
                alpha_mode: AlphaMode::Blend,
                double_sided: false,
                ..default()
            });
            commands.spawn((
                Name::new(entity_name),
                // 属于房间壳体的装饰：导入新房间时随旧房间一起重建
                crate::import::RoomShellVisual,
                Mesh3d(meshes.add(mesh)),
                MeshMaterial3d(mat),
            ));
        }
    }

    // 舞台中央后墙 RART Native AR 专属徽标贴图（与 showcase 舞台中央贴图同版式同精修猫头）
    if let Some((n, d)) = detect_stage_back_wall_plane(bundle) {
        let rel_tex = "assets/textures/wall_stage_center_native.png";
        let Some(tex_path) = resolve_asset_rel(rel_tex) else {
            eprintln!("[rart-ar materials] 未找到舞台中央标识贴图: {rel_tex}");
            return;
        };
        let img = match decode_image_file(&tex_path, true, ImageAddressMode::ClampToEdge) {
            Ok(img) => img,
            Err(e) => {
                eprintln!("[rart-ar materials] 解码舞台中央标识贴图失败: {} ({e})", tex_path.display());
                return;
            }
        };
        let tex_h = images.add(img);
        let stage_z = crate::room_pack::floor_z_below(bundle, -5.0, 0.0, 2.0).unwrap_or(0.0);
        let w_m = 2.28f32;
        let h_m = 3.04f32;
        let cz = stage_z + 0.52 + (h_m as f64) * 0.5;
        let cy = 0.0;
        let x_wall = (d - n[1] * cy - n[2] * cz) / n[0];
        let proud = 0.038;
        let center_rart = [x_wall + n[0] * proud, cy + n[1] * proud, cz + n[2] * proud];
        let mesh = build_wall_signage_mesh(center_rart, n, w_m, h_m);
        let mat = materials.add(StandardMaterial {
            base_color: Color::WHITE,
            base_color_texture: Some(tex_h.clone()),
            emissive: LinearRgba::rgb(0.42, 0.39, 0.34),
            emissive_texture: Some(tex_h),
            perceptual_roughness: 0.72,
            metallic: 0.08,
            alpha_mode: AlphaMode::Blend,
            double_sided: false,
            ..default()
        });
        commands.spawn((
            Name::new("WallSignage_StageCenter_Native"),
            crate::import::RoomShellVisual,
            Mesh3d(meshes.add(mesh)),
            MeshMaterial3d(mat),
        ));
    }
}

pub struct RawPbrMaps {
    pub albedo_srgb: Vec<u8>,
    pub normal_rgba: Vec<u8>,
    pub mr_rgba: Vec<u8>,
}

fn make_bevy_image(rgba: Vec<u8>, format: TextureFormat) -> Image {
    let mut img = Image::new(
        Extent3d {
            width: TEX_SIZE as u32,
            height: TEX_SIZE as u32,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        rgba,
        format,
        RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
    );
    img.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::Repeat,
        address_mode_v: ImageAddressMode::Repeat,
        address_mode_w: ImageAddressMode::Repeat,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        mipmap_filter: ImageFilterMode::Linear,
        anisotropy_clamp: 8,
        ..default()
    });
    img
}

/// 合成指定建筑材质的无缝可平铺 Albedo + Height→Normal + Metallic-Roughness 贴图。
pub fn synthesize_pbr_maps(kind: ArchMaterialKind) -> RawPbrMaps {
    let n = TEX_SIZE;
    let mut albedo = vec![0u8; n * n * 4];
    let mut height = vec![0.0f32; n * n];
    let mut mr = vec![0u8; n * n * 4];

    for y in 0..n {
        let v = y as f32 / n as f32;
        for x in 0..n {
            let u = x as f32 / n as f32;
            let idx = y * n + x;
            let (rgb, h, rough, metal) = sample_material_pixel(kind, u, v);
            let o = idx * 4;
            albedo[o] = to_u8(rgb[0]);
            albedo[o + 1] = to_u8(rgb[1]);
            albedo[o + 2] = to_u8(rgb[2]);
            albedo[o + 3] = 255;

            height[idx] = h;

            // glTF Metallic-Roughness 通道约定：R=unused(255), G=roughness, B=metallic, A=255
            mr[o] = 255;
            mr[o + 1] = to_u8(rough);
            mr[o + 2] = to_u8(metal);
            mr[o + 3] = 255;
        }
    }

    let bump_strength = match kind {
        ArchMaterialKind::WoodSlats => 3.4,
        ArchMaterialKind::Brick => 3.8,
        ArchMaterialKind::VelvetSeating => 2.2,
        ArchMaterialKind::Parquet => 1.8,
        ArchMaterialKind::AcousticPanels => 2.0,
        ArchMaterialKind::Concrete => 1.6,
        ArchMaterialKind::Linoleum => 0.7,
        ArchMaterialKind::Glass => 1.2,
        ArchMaterialKind::Plaster => 1.1,
    };
    let normal_rgba = height_to_normal_rgba(&height, n, bump_strength);

    RawPbrMaps {
        albedo_srgb: albedo,
        normal_rgba,
        mr_rgba: mr,
    }
}

fn sample_material_pixel(kind: ArchMaterialKind, u: f32, v: f32) -> ([f32; 3], f32, f32, f32) {
    match kind {
        ArchMaterialKind::WoodSlats => {
            // 音乐厅竖向声学实木格栅护墙板（12 条木条/tile，带深色吸声背缝与温润橡木木纹）
            let slats = 12.0;
            let sx = u * slats;
            let slat_id = sx.floor();
            let fx = sx.fract();
            let groove = smoothstep(0.0, 0.10, fx) * (1.0 - smoothstep(0.88, 1.0, fx));
            let tone = 0.88 + 0.22 * hash2(slat_id, 13.0);
            let grain = 0.5 + 0.5 * fbm_tile(u * 16.0 + slat_id * 0.37, v * 3.0, 3);
            let fine = 0.5 + 0.5 * ((v * 38.0 + grain * 5.0).sin());
            let wood_r = (0.60 + 0.14 * grain + 0.04 * fine) * tone;
            let wood_g = (0.40 + 0.11 * grain + 0.03 * fine) * tone;
            let wood_b = (0.22 + 0.06 * grain) * tone;
            // 背缝暗吸声毡
            let r = lerp(0.11, wood_r, groove);
            let g = lerp(0.08, wood_g, groove);
            let b = lerp(0.06, wood_b, groove);
            let h = groove * (0.85 + 0.15 * grain);
            let rough = lerp(0.92, 0.44 + 0.14 * (1.0 - fine), groove);
            ([r, g, b], h, rough, 0.02)
        }
        ArchMaterialKind::Parquet => {
            // 舞台暖金色条状实木拼花地板（交错木板 + 漆面细腻光泽变化）
            let cols = 6.0;
            let rows = 14.0;
            let gx = u * cols;
            let col = gx.floor();
            let stagger = (col % 2.0) * 0.5;
            let gy = v * rows + stagger;
            let row = gy.floor();
            let fx = gx.fract();
            let fy = gy.fract();
            let seam_x = smoothstep(0.0, 0.04, fx) * (1.0 - smoothstep(0.96, 1.0, fx));
            let seam_y = smoothstep(0.0, 0.06, fy) * (1.0 - smoothstep(0.94, 1.0, fy));
            let plank = seam_x * seam_y;
            let var = 0.84 + 0.28 * hash2(col, row);
            let grain = 0.5 + 0.5 * fbm_tile(u * 4.0 + col * 0.5, v * 20.0 + row * 0.3, 3);
            let r = lerp(0.18, (0.56 + 0.13 * grain) * var, plank);
            let g = lerp(0.12, (0.37 + 0.10 * grain) * var, plank);
            let b = lerp(0.07, (0.20 + 0.06 * grain) * var, plank);
            let h = plank * (0.78 + 0.22 * grain);
            let rough = lerp(0.85, 0.32 + 0.18 * (1.0 - grain), plank);
            ([r, g, b], h, rough, 0.03)
        }
        ArchMaterialKind::VelvetSeating => {
            // 交响乐厅酒红丝绒观众席（排布压褶纹理 + 织物微粗糙）
            let ribs = (u * 8.0 * std::f32::consts::TAU).sin() * 0.5 + 0.5;
            let tuft = (v * 6.0 * std::f32::consts::TAU).cos() * 0.5 + 0.5;
            let weave = fbm_tile(u * 24.0, v * 24.0, 3);
            let shade = 0.72 + 0.20 * ribs + 0.10 * tuft + 0.08 * weave;
            let r = (0.54 * shade).clamp(0.0, 1.0);
            let g = (0.12 * shade).clamp(0.0, 1.0);
            let b = (0.16 * shade).clamp(0.0, 1.0);
            let h = 0.45 + 0.35 * ribs * tuft + 0.20 * weave;
            let rough = 0.84 + 0.12 * (1.0 - ribs);
            ([r, g, b], h, rough, 0.0)
        }
        ArchMaterialKind::Brick => {
            // 暖陶土声学砌筑砖墙（错缝运行砌法 + 凹陷灰缝）
            let rows = 8.0;
            let cols = 4.0;
            let gy = v * rows;
            let row = gy.floor();
            let gx = u * cols + (row % 2.0) * 0.5;
            let col = gx.floor();
            let fx = gx.fract();
            let fy = gy.fract();
            let mx = smoothstep(0.0, 0.06, fx) * (1.0 - smoothstep(0.94, 1.0, fx));
            let my = smoothstep(0.0, 0.11, fy) * (1.0 - smoothstep(0.89, 1.0, fy));
            let mask = mx * my;
            let tone = 0.82 + 0.30 * hash2(col, row);
            let grit = fbm_tile(u * 16.0, v * 16.0, 3);
            let br = (0.56 + 0.10 * grit) * tone;
            let bg = (0.31 + 0.07 * grit) * tone;
            let bb = (0.22 + 0.05 * grit) * tone;
            // 浅暖灰砂浆缝
            let r = lerp(0.56, br, mask);
            let g = lerp(0.53, bg, mask);
            let b = lerp(0.47, bb, mask);
            let h = mask * (0.75 + 0.25 * grit);
            let rough = lerp(0.95, 0.80 + 0.12 * grit, mask);
            ([r, g, b], h, rough, 0.0)
        }
        ArchMaterialKind::AcousticPanels => {
            // 悬吊白色声学反射云板 / 穿孔吊顶板（模块分缝 + 柔和暖象牙漆面）
            let grid = 2.0;
            let fx = (u * grid).fract();
            let fy = (v * grid).fract();
            let sx = smoothstep(0.0, 0.03, fx) * (1.0 - smoothstep(0.97, 1.0, fx));
            let sy = smoothstep(0.0, 0.03, fy) * (1.0 - smoothstep(0.97, 1.0, fy));
            let tile = sx * sy;
            // 微细声学穿孔点阵
            let px = (u * 32.0).fract() - 0.5;
            let py = (v * 32.0).fract() - 0.5;
            let dot = smoothstep(0.14, 0.24, (px * px + py * py).sqrt());
            let grain = fbm_tile(u * 8.0, v * 8.0, 2);
            let base = (0.85 + 0.05 * grain) * lerp(0.86, 1.0, dot);
            let r = lerp(0.46, base * 1.00, tile);
            let g = lerp(0.44, base * 0.97, tile);
            let b = lerp(0.40, base * 0.91, tile);
            let h = tile * (0.80 + 0.15 * dot + 0.05 * grain);
            let rough = lerp(0.85, 0.46 + 0.10 * (1.0 - dot), tile);
            ([r, g, b], h, rough, 0.02)
        }
        ArchMaterialKind::Linoleum => {
            // 暖炭灰水磨石/亚麻地坪（细碎矿物颗粒 + 低饱和度缎面光泽）
            let base_n = fbm_tile(u * 10.0, v * 10.0, 3);
            let speck = hash2((u * 96.0).floor(), (v * 96.0).floor());
            let chip = if speck > 0.91 {
                0.14
            } else if speck < 0.07 {
                -0.08
            } else {
                0.0
            };
            let v0 = 0.34 + 0.07 * base_n + chip;
            let r = (v0 * 1.02).clamp(0.0, 1.0);
            let g = (v0 * 1.04).clamp(0.0, 1.0);
            let b = (v0 * 1.00).clamp(0.0, 1.0);
            let h = 0.5 + 0.2 * base_n + 0.3 * chip;
            let rough = (0.50 + 0.14 * (1.0 - base_n)).clamp(0.2, 0.9);
            ([r, g, b], h, rough, 0.03)
        }
        ArchMaterialKind::Concrete => {
            // 清水建筑混凝土（水平模板线 + 细腻矿物肌理）
            let band = (v * 4.0).fract();
            let seam = smoothstep(0.0, 0.03, band) * (1.0 - smoothstep(0.97, 1.0, band));
            let n1 = fbm_tile(u * 8.0, v * 8.0, 4);
            let tone = (0.48 + 0.10 * n1) * lerp(0.82, 1.0, seam);
            let r = tone * 1.01;
            let g = tone * 1.00;
            let b = tone * 0.98;
            let h = seam * (0.65 + 0.35 * n1);
            let rough = 0.78 + 0.14 * n1;
            ([r, g, b], h, rough, 0.01)
        }
        ArchMaterialKind::Glass => {
            // 建筑灰蓝隔声玻璃幕墙（暗色窗棂框 + 通透微反射玻璃面）
            let fx = u.min(1.0 - u);
            let fy = v.min(1.0 - v);
            let frame = smoothstep(0.03, 0.055, fx.min(fy));
            let tint_r = lerp(0.14, 0.38, frame);
            let tint_g = lerp(0.16, 0.56, frame);
            let tint_b = lerp(0.20, 0.68, frame);
            let h = lerp(1.0, 0.2, frame);
            let rough = lerp(0.35, 0.08, frame);
            let metal = lerp(0.55, 0.08, frame);
            ([tint_r, tint_g, tint_b], h, rough, metal)
        }
        ArchMaterialKind::Plaster => {
            // 温润建筑石膏抹灰墙面（细腻镘刀微起伏）
            let n1 = fbm_tile(u * 6.0, v * 6.0, 4);
            let tone = 0.75 + 0.08 * n1;
            let r = tone * 1.02;
            let g = tone * 0.98;
            let b = tone * 0.90;
            let h = 0.5 + 0.35 * n1;
            let rough = 0.76 + 0.12 * (1.0 - n1);
            ([r, g, b], h, rough, 0.0)
        }
    }
}

fn height_to_normal_rgba(height: &[f32], n: usize, strength: f32) -> Vec<u8> {
    let mut out = vec![0u8; n * n * 4];
    for y in 0..n {
        let ym = (y + n - 1) % n;
        let yp = (y + 1) % n;
        for x in 0..n {
            let xm = (x + n - 1) % n;
            let xp = (x + 1) % n;
            let dx = (height[y * n + xp] - height[y * n + xm]) * strength;
            let dy = (height[yp * n + x] - height[ym * n + x]) * strength;
            let nrm = Vec3::new(-dx, -dy, 1.0).normalize();
            let o = (y * n + x) * 4;
            out[o] = to_u8(nrm.x * 0.5 + 0.5);
            out[o + 1] = to_u8(nrm.y * 0.5 + 0.5);
            out[o + 2] = to_u8(nrm.z * 0.5 + 0.5);
            out[o + 3] = 255;
        }
    }
    out
}

#[inline]
fn to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn hash2(x: f32, y: f32) -> f32 {
    let h = (x * 127.1 + y * 311.7).sin() * 43_758.547;
    h.fract().abs()
}

/// 可周期无缝平铺的 2D value noise（周期 `period` 为整数）。
fn value_noise_tile(u: f32, v: f32, period: f32) -> f32 {
    let p = period.max(1.0);
    let x = u.rem_euclid(p);
    let y = v.rem_euclid(p);
    let ix = x.floor();
    let iy = y.floor();
    let fx = x - ix;
    let fy = y - iy;
    let sx = fx * fx * (3.0 - 2.0 * fx);
    let sy = fy * fy * (3.0 - 2.0 * fy);
    let ix1 = (ix + 1.0) % p;
    let iy1 = (iy + 1.0) % p;

    let v00 = hash2(ix, iy);
    let v10 = hash2(ix1, iy);
    let v01 = hash2(ix, iy1);
    let v11 = hash2(ix1, iy1);
    lerp(lerp(v00, v10, sx), lerp(v01, v11, sx), sy)
}

fn fbm_tile(u: f32, v: f32, octaves: u32) -> f32 {
    let mut amp = 0.5;
    let mut freq = 1.0;
    let mut sum = 0.0;
    let mut norm = 0.0;
    for _ in 0..octaves {
        sum += amp * value_noise_tile(u * freq, v * freq, (freq * 8.0).max(4.0));
        norm += amp;
        amp *= 0.5;
        freq *= 2.0;
    }
    if norm > 0.0 {
        sum / norm
    } else {
        0.5
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn procedural_pbr_maps_generate_valid_textures_for_all_cr4_materials() {
        let names = [
            "mat_scene11_woodPanels",
            "mat_scene11_parquet",
            "mat_scene11_seating",
            "mat_scene11_brickwall",
            "mat_scene11_whitePanels",
            "mat_scene11_linoleum",
            "mat_scene11_concrete",
            "mat_scene11_windows",
        ];
        for name in names {
            let kind = ArchMaterialKind::from_acoustic_name(name);
            let maps = synthesize_pbr_maps(kind);
            assert_eq!(maps.albedo_srgb.len(), TEX_SIZE * TEX_SIZE * 4);
            assert_eq!(maps.normal_rgba.len(), TEX_SIZE * TEX_SIZE * 4);
            assert_eq!(maps.mr_rgba.len(), TEX_SIZE * TEX_SIZE * 4);
            // 校验切线空间法线 Z 通道整体朝外（> 128）
            let avg_nz: f64 = maps
                .normal_rgba
                .chunks_exact(4)
                .map(|c| c[2] as f64)
                .sum::<f64>()
                / (TEX_SIZE * TEX_SIZE) as f64;
            assert!(avg_nz > 180.0, "材质 {name} 法线 Z 均值异常: {avg_nz}");
        }
    }

    #[test]
    fn cc0_pbr_textures_and_wall_signage_load_with_non_mirrored_orientation() {
        assert!(
            ArchMaterialKind::Linoleum.pbr_slot_dir().is_none(),
            "观众席曲面地坪应使用无缝程序化水磨石（无网格畸变）"
        );
        for kind in [
            ArchMaterialKind::Parquet,
            ArchMaterialKind::WoodSlats,
            ArchMaterialKind::Brick,
            ArchMaterialKind::Concrete,
            ArchMaterialKind::VelvetSeating,
            ArchMaterialKind::AcousticPanels,
        ] {
            let slot = kind.pbr_slot_dir().expect("应有 CC0 PBR 目录");
            let dir = resolve_asset_rel(&format!("assets/textures/pbr/{slot}"))
                .unwrap_or_else(|| panic!("缺少 CC0 PBR 目录: {slot}"));
            for (fname, srgb) in [("albedo.jpg", true), ("normal.jpg", false), ("arm.jpg", false)] {
                let img = decode_image_file(&dir.join(fname), srgb, ImageAddressMode::Repeat)
                    .unwrap_or_else(|e| panic!("解码 {slot}/{fname} 失败: {e}"));
                assert!(img.width() >= 512 && img.height() >= 512);
            }
        }

        for rel in [
            "assets/textures/wall_left_signage.png",
            "assets/textures/wall_right_signage.png",
        ] {
            let p = resolve_asset_rel(rel).unwrap_or_else(|| panic!("缺少墙面标识: {rel}"));
            let img = decode_image_file(&p, true, ImageAddressMode::ClampToEdge)
                .unwrap_or_else(|e| panic!("解码 {rel} 失败: {e}"));
            assert_eq!(img.width(), 2400);
            assert_eq!(img.height(), 1000);
        }

        let stage_mural_rel = "assets/textures/wall_stage_center_native.png";
        let stage_mural_path =
            resolve_asset_rel(stage_mural_rel).expect("缺少舞台中央标识贴图");
        let stage_mural_img =
            decode_image_file(&stage_mural_path, true, ImageAddressMode::ClampToEdge)
                .expect("解码舞台中央标识贴图失败");
        assert_eq!(stage_mural_img.width(), 1200);
        assert_eq!(stage_mural_img.height(), 1600);

        // 若本地存在 CR4 声学包，校验左右墙面平面提取与正视无镜像几何绕序
        let pack_path =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("rooms/cr4_auditorium/room_pack.json");
        if let Ok(room) = crate::room_pack::LoadedRoom::load_pack(&pack_path) {
            let (lw, rw) =
                detect_side_wall_planes(&room.bundle).expect("应能自动提取 CR4 左右主侧墙平面");
            assert!(lw.inward_normal_rart[1] > 0.95, "左墙法向应指向厅内 +Y");
            assert!(rw.inward_normal_rart[1] < -0.95, "右墙法向应指向厅内 -Y");

            let mp1_bevy = rart_to_bevy_vec3([8.5, 0.0, 1.011]);
            for wall in [lw, rw] {
                let c_rart = wall.point_at(4.2, 7.45, 0.032);
                let mesh = build_wall_signage_mesh(c_rart, wall.inward_normal_rart, 7.68, 3.20);
                let Some(bevy::mesh::VertexAttributeValues::Float32x3(pos)) =
                    mesh.attribute(Mesh::ATTRIBUTE_POSITION)
                else {
                    panic!("缺少顶点位置");
                };
                let tl = Vec3::from_array(pos[0]);
                let tr = Vec3::from_array(pos[1]);
                let bl = Vec3::from_array(pos[3]);
                let u_dir = (tr - tl).normalize();
                let up_dir = (tl - bl).normalize();
                let face_n = u_dir.cross(up_dir).normalize();
                let center = 0.25 * (tl + tr + Vec3::from_array(pos[2]) + bl);
                // 确认正面法向指向厅内听者（MP1）
                assert!(
                    face_n.dot((mp1_bevy - center).normalize()) > 0.7,
                    "墙面标识正面应严格朝向观众席 MP1"
                );
                // 确认从厅内正视墙面时，UV +u 方向与听者视线右侧严格一致（零镜像）
                let view_right = (-face_n).cross(Vec3::Y).normalize();
                assert!(
                    u_dir.dot(view_right) > 0.999,
                    "墙面文字读字方向必须与听者右侧一致（零镜像）"
                );
            }

            // 同步校验舞台中央后墙平面拟合与正视朝向 MP1（无镜像、无穿模）
            let (sn, sd) =
                detect_stage_back_wall_plane(&room.bundle).expect("应能自动拟合 CR4 舞台中央声学面板");
            assert!(sn[0] > 0.90, "舞台背墙法向应指向观众席 +X，实得 {:?}", sn);
            let stage_z = crate::room_pack::floor_z_below(&room.bundle, -5.0, 0.0, 2.0).unwrap_or(0.0);
            let cz = stage_z + 0.52 + 1.52;
            let x_wall = (sd - sn[2] * cz) / sn[0];
            let c_stage = [x_wall + sn[0] * 0.038, sn[1] * 0.038, cz + sn[2] * 0.038];
            let smesh = build_wall_signage_mesh(c_stage, sn, 2.28, 3.04);
            let Some(bevy::mesh::VertexAttributeValues::Float32x3(spos)) =
                smesh.attribute(Mesh::ATTRIBUTE_POSITION)
            else {
                panic!("缺少舞台壁画顶点");
            };
            let stl = Vec3::from_array(spos[0]);
            let str_ = Vec3::from_array(spos[1]);
            let sbl = Vec3::from_array(spos[3]);
            let su = (str_ - stl).normalize();
            let sup = (stl - sbl).normalize();
            let sface_n = su.cross(sup).normalize();
            let scenter = 0.25 * (stl + str_ + Vec3::from_array(spos[2]) + sbl);
            assert!(
                sface_n.dot((mp1_bevy - scenter).normalize()) > 0.9,
                "舞台中央壁画正面应严格朝向观众席 MP1"
            );
            let sview_right = (-sface_n).cross(Vec3::Y).normalize();
            assert!(
                su.dot(sview_right) > 0.999,
                "舞台中央壁画文字读字方向必须与听者右侧一致（零镜像）"
            );
        }
    }
}
