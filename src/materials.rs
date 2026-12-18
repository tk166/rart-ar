//! 建筑声学程序化 PBR 材质贴图库（`PLAN25 Phase 2`）。
//!
//! 当房间包尚未附带外部 Blender `visual.glb` 时，按 `.sabundle` 声学材质名称自动合成可无缝平铺的
//! `256×256` PBR 三件套贴图（sRGB Albedo + 切线空间 Normal Map + 线性 Metallic-Roughness），
//! 让任意声学房间开箱即拥有高辨识度建筑实木、丝绒、砖砌、反射板云与水磨石质感。

use std::collections::HashMap;

use bevy::asset::RenderAssetUsages;
use bevy::image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor};
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};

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
            Self::WoodSlats => 0.65,
            Self::Parquet => 0.55,
            Self::VelvetSeating => 0.85,
            Self::Brick => 0.70,
            Self::AcousticPanels => 0.40,
            Self::Linoleum => 0.50,
            Self::Concrete => 0.35,
            Self::Glass => 0.30,
            Self::Plaster => 0.45,
        }
    }
}

/// 已合成的 PBR 材质贴图句柄集合（按材质原型缓存，避免重复生成）。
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
}
