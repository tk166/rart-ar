//! Phase 3C —— 外部 3D 房间模型导入（OBJ + MTL / glTF + GLB）、PBR 纹理校验、
//! 网格预检诊断（开放边界 / 非流形 / 退化三角形 / 尺度告警）与 3D 泄漏红色/黄色叠加显示。
//!
//! # 坐标系与单位
//! 全部导入结果统一变换为 **RART 声学空间**（右手 Z-up，`+X` 前 / `+Y` 左 / `+Z` 上，单位：米）：
//! ```text
//! glTF / Bevy (右手 Y-up)  →  RART (右手 Z-up) :  (x, y, z) → (-z, -x, y)   (det = +1，旋转不翻转绕序)
//! Z-up 源模型（Blender / CAD 导出）           :  恒等映射 + 单位缩放
//! ```
//! 单位缩放 `mm / cm / m` 与 `Y-up ↔ Z-up` 均为**无损实时切换**（只作用于顶点坐标，索引拓扑不变），
//! 因此可在导入后随时纠正 Blender / Revit / SketchUp 常见的 1000× 单位错误。

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use avian3d::prelude::*;
use bevy::prelude::*;
use serde::{Deserialize, Serialize};

use crate::coords::rart_to_bevy_vec3;
use crate::face_select::FaceMaterial;

/// 退化三角形面积阈值（m²，与 `rart-core` Phase 3 预检约定一致）。
pub const DEGENERATE_AREA_M2: f64 = 1e-10;
/// 顶点焊接量化精度（1 µm，足以抵御 DCC 导出的浮点抖动而不误并真实缝隙）。
const WELD_EPS: f64 = 1e-6;
/// 房间最大合理尺度（m）：超过则几乎必然是把 `mm`/`cm` 当成 `m` 导入。
pub const MAX_SANE_EXTENT_M: f64 = 200.0;
/// 房间最小合理尺度（m）：小于则几乎必然是把 `m` 当成 `cm`/`mm` 导入。
pub const MIN_SANE_EXTENT_M: f64 = 1.0;

// ───────────────────────────── 单位与轴向 ─────────────────────────────

/// 模型单位（一键 `mm / cm / m` 实时重标定）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum UnitScale {
    Millimetre,
    Centimetre,
    #[default]
    Metre,
}

impl UnitScale {
    pub const ALL: [Self; 3] = [Self::Millimetre, Self::Centimetre, Self::Metre];

    /// 该单位换算到米的系数。
    #[inline]
    pub fn factor_m(self) -> f64 {
        match self {
            Self::Millimetre => 0.001,
            Self::Centimetre => 0.01,
            Self::Metre => 1.0,
        }
    }

    /// CLI / UI 词元（`mm` / `cm` / `m`）。
    #[inline]
    pub fn token(self) -> &'static str {
        match self {
            Self::Millimetre => "mm",
            Self::Centimetre => "cm",
            Self::Metre => "m",
        }
    }

    pub fn from_token(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "mm" | "millimetre" | "millimeter" => Some(Self::Millimetre),
            "cm" | "centimetre" | "centimeter" => Some(Self::Centimetre),
            "m" | "metre" | "meter" => Some(Self::Metre),
            _ => None,
        }
    }

    pub fn label(self, is_zh: bool) -> &'static str {
        match (self, is_zh) {
            (Self::Millimetre, true) => "毫米 mm",
            (Self::Centimetre, true) => "厘米 cm",
            (Self::Metre, true) => "米 m",
            (Self::Millimetre, false) => "Millimetre (mm)",
            (Self::Centimetre, false) => "Centimetre (cm)",
            (Self::Metre, false) => "Metre (m)",
        }
    }

    /// 由预检报告推荐单位（尺度告警自愈：一键修正）。
    pub fn suggested_for_extent(max_extent_m: f64) -> Option<Self> {
        if max_extent_m > MAX_SANE_EXTENT_M {
            Some(Self::Millimetre)
        } else if max_extent_m < MIN_SANE_EXTENT_M {
            Some(Self::Centimetre)
        } else {
            None
        }
    }
}

/// 源模型 up 轴（判定是否需要 Y-up → Z-up 旋转）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum SourceUpAxis {
    #[default]
    YUp,
    ZUp,
}

impl SourceUpAxis {
    pub const ALL: [Self; 2] = [Self::YUp, Self::ZUp];

    pub fn label(self, is_zh: bool) -> &'static str {
        match (self, is_zh) {
            (Self::YUp, true) => "Y 轴向上 (Blender/glTF)",
            (Self::ZUp, true) => "Z 轴向上 (CAD/comfy)",
            (Self::YUp, false) => "Y-up (glTF / Blender)",
            (Self::ZUp, false) => "Z-up (CAD)",
        }
    }

    pub fn token(self) -> &'static str {
        match self {
            Self::YUp => "y-up",
            Self::ZUp => "z-up",
        }
    }

    pub fn from_token(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "y-up" | "yup" | "y" => Some(Self::YUp),
            "z-up" | "zup" | "z" => Some(Self::ZUp),
            _ => None,
        }
    }
}

/// 导入变换：单位缩放 + up 轴旋转（严格右手旋转，`det = +1`，不改变三角形绕序）。
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ImportTransform {
    pub unit_scale: UnitScale,
    pub source_up: SourceUpAxis,
}

impl ImportTransform {
    pub const fn new(unit_scale: UnitScale, source_up: SourceUpAxis) -> Self {
        Self {
            unit_scale,
            source_up,
        }
    }

    /// 将源模型坐标变换到 RART 空间（米）。
    #[inline]
    pub fn apply(&self, p: [f64; 3]) -> [f64; 3] {
        let s = self.unit_scale.factor_m();
        let (x, y, z) = (p[0] * s, p[1] * s, p[2] * s);
        match self.source_up {
            // glTF/Bevy 右手 Y-up → RART 右手 Z-up（`p_rart = (-z, -x, y)`）。
            SourceUpAxis::YUp => [-z, -x, y],
            SourceUpAxis::ZUp => [x, y, z],
        }
    }

    /// 将 RART 空间（米）坐标反变换回源模型坐标（导出 / 回写时使用）。
    #[inline]
    pub fn invert(&self, p: [f64; 3]) -> [f64; 3] {
        let s = self.unit_scale.factor_m();
        let local = match self.source_up {
            SourceUpAxis::YUp => [-p[1], p[2], -p[0]],
            SourceUpAxis::ZUp => p,
        };
        [local[0] / s, local[1] / s, local[2] / s]
    }

}

// ───────────────────────────── 预检报告 ─────────────────────────────

/// 3D 网格预检诊断报告（与 `rart-core` Phase 3 `MeshPreflightReport` 字段严格一致，
/// 便于 `rart-baker preflight --json` 直接比对）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MeshPreflightReport {
    pub num_vertices: usize,
    pub num_triangles: usize,
    pub bbox_min: [f64; 3],
    pub bbox_max: [f64; 3],
    pub extents_m: [f64; 3],
    pub surface_area_m2: f64,
    pub signed_volume_m3: f64,
    /// 只被一个三角形使用的边（开放边界 / 房间泄漏缝隙）→ 亮红色叠加。
    pub open_boundary_edges: Vec<([f64; 3], [f64; 3])>,
    /// 被三个以上三角形共用的边（非流形 T 型接缝 / 重叠面）→ 黄色叠加。
    pub non_manifold_edges: Vec<([f64; 3], [f64; 3])>,
    /// 退化三角形（面积 < 1e-10 m²）索引 → 黄色叠加。
    pub degenerate_triangles: Vec<usize>,
    pub is_watertight: bool,
    pub scale_warning: Option<String>,
}

impl Default for MeshPreflightReport {
    fn default() -> Self {
        Self {
            num_vertices: 0,
            num_triangles: 0,
            bbox_min: [0.0; 3],
            bbox_max: [0.0; 3],
            extents_m: [0.0; 3],
            surface_area_m2: 0.0,
            signed_volume_m3: 0.0,
            open_boundary_edges: Vec::new(),
            non_manifold_edges: Vec::new(),
            degenerate_triangles: Vec::new(),
            is_watertight: false,
            scale_warning: None,
        }
    }
}

impl MeshPreflightReport {
    /// 是否零缺陷（无水密性/非流形/退化问题）。
    pub fn is_clean(&self) -> bool {
        self.is_watertight
            && self.open_boundary_edges.is_empty()
            && self.non_manifold_edges.is_empty()
            && self.degenerate_triangles.is_empty()
    }

    /// HUD 单行摘要。
    pub fn summary(&self, is_zh: bool) -> String {
        let mut s = if is_zh {
            format!(
                "{} 顶点 / {} 三角形 · 面积 {:.2} m² · 体积 {:+.2} m³",
                self.num_vertices, self.num_triangles, self.surface_area_m2, self.signed_volume_m3
            )
        } else {
            format!(
                "{} verts / {} tris · area {:.2} m² · volume {:+.2} m³",
                self.num_vertices, self.num_triangles, self.surface_area_m2, self.signed_volume_m3
            )
        };
        let head = if is_zh {
            format!(
                " · 边界缝 {} · 非流形 {} · 退化 {}",
                self.open_boundary_edges.len(),
                self.non_manifold_edges.len(),
                self.degenerate_triangles.len()
            )
        } else {
            format!(
                " · open {} · non-manifold {} · degenerate {}",
                self.open_boundary_edges.len(),
                self.non_manifold_edges.len(),
                self.degenerate_triangles.len()
            )
        };
        s.push_str(&head);
        let state = match (self.is_watertight, is_zh) {
            (true, true) => " · ✅ 水密",
            (true, false) => " · ✅ watertight",
            (false, true) => " · ⚠️ 非水密（漏声）",
            (false, false) => " · ⚠️ not watertight (leaks)",
        };
        s.push_str(state);
        if let Some(w) = &self.scale_warning {
            s.push_str(" · ⚠️ ");
            s.push_str(w);
        }
        s
    }
}

#[inline]
fn weld_key(p: [f64; 3]) -> (i64, i64, i64) {
    (
        (p[0] / WELD_EPS).round() as i64,
        (p[1] / WELD_EPS).round() as i64,
        (p[2] / WELD_EPS).round() as i64,
    )
}

/// 三角形面积（m²，双精度）。
#[inline]
pub fn tri_area(p0: [f64; 3], p1: [f64; 3], p2: [f64; 3]) -> f64 {
    let a = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
    let b = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
    let c = [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ];
    0.5 * (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt()
}

/// 三角形单位法向（退化时返回 `[0, 0, 1]`）。
pub fn tri_normal(p0: [f64; 3], p1: [f64; 3], p2: [f64; 3]) -> [f64; 3] {
    let a = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
    let b = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
    let c = [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ];
    let len = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();
    if len > 1e-15 {
        [c[0] / len, c[1] / len, c[2] / len]
    } else {
        [0.0, 0.0, 1.0]
    }
}

/// 全量网格预检：开放边界边、非流形边、退化三角形、包围盒、表面积、有符号体积与尺度告警。
pub fn analyze_mesh_preflight(
    vertices: &[[f64; 3]],
    triangles: &[[usize; 3]],
) -> MeshPreflightReport {
    let mut rep = MeshPreflightReport {
        num_vertices: vertices.len(),
        num_triangles: triangles.len(),
        ..Default::default()
    };
    if vertices.is_empty() || triangles.is_empty() {
        rep.scale_warning = Some(
            "网格为空（无顶点或无三角形）".to_string(),
        );
        return rep;
    }

    // 1. 包围盒 / 表面积 / 有符号体积 / 退化三角形
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in vertices {
        for i in 0..3 {
            lo[i] = lo[i].min(p[i]);
            hi[i] = hi[i].max(p[i]);
        }
    }
    let mut signed_volume = 0.0;
    for (idx, t) in triangles.iter().enumerate() {
        let (p0, p1, p2) = match (
            vertices.get(t[0]),
            vertices.get(t[1]),
            vertices.get(t[2]),
        ) {
            (Some(a), Some(b), Some(c)) => (*a, *b, *c),
            _ => {
                rep.degenerate_triangles.push(idx);
                continue;
            }
        };
        let area = tri_area(p0, p1, p2);
        rep.surface_area_m2 += area;
        if area < DEGENERATE_AREA_M2 {
            rep.degenerate_triangles.push(idx);
        }
        // p0 · (p1 × p2) / 6 —— 闭合外向绕序时为正
        let cx = p1[1] * p2[2] - p1[2] * p2[1];
        let cy = p1[2] * p2[0] - p1[0] * p2[2];
        let cz = p1[0] * p2[1] - p1[1] * p2[0];
        signed_volume += p0[0] * cx + p0[1] * cy + p0[2] * cz;
    }
    signed_volume /= 6.0;
    rep.bbox_min = lo;
    rep.bbox_max = hi;
    rep.extents_m = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
    rep.signed_volume_m3 = signed_volume;

    // 2. 顶点焊接后的边使用计数（HashMap<(u32,u32), u32>）
    let mut weld: HashMap<(i64, i64, i64), u32> = HashMap::with_capacity(vertices.len());
    let mut welded: Vec<u32> = Vec::with_capacity(vertices.len());
    let mut welded_positions: Vec<[f64; 3]> = Vec::with_capacity(vertices.len());
    for p in vertices {
        let key = weld_key(*p);
        let id = *weld.entry(key).or_insert_with(|| {
            welded_positions.push(*p);
            (welded_positions.len() - 1) as u32
        });
        welded.push(id);
    }

    // 边 → 使用次数；同时保存端点坐标用于叠加绘制
    let mut edge_count: HashMap<(u32, u32), u32> = HashMap::new();
    for t in triangles {
        let (Some(&a), Some(&b), Some(&c)) = (welded.get(t[0]), welded.get(t[1]), welded.get(t[2]))
        else {
            continue;
        };
        for (u, v) in [(a, b), (b, c), (c, a)] {
            if u == v {
                // 折叠三角形：记入退化，不计入边统计
                continue;
            }
            let key = if u < v { (u, v) } else { (v, u) };
            *edge_count.entry(key).or_insert(0) += 1;
        }
    }

    // 3. 分类：恰好 1 次 = 开放边界；> 2 次 = 非流形
    let mut open: Vec<([f64; 3], [f64; 3])> = Vec::new();
    let mut non_manifold: Vec<([f64; 3], [f64; 3])> = Vec::new();
    // HashMap 迭代顺序不稳定 → 排序后输出保证报告可复现（回归测试与 A/B 比对依赖）
    let mut keys: Vec<((u32, u32), u32)> = edge_count.into_iter().collect();
    keys.sort_unstable_by_key(|((u, v), _)| (*u, *v));
    for ((u, v), count) in keys {
        if count == 1 {
            open.push((welded_positions[u as usize], welded_positions[v as usize]));
        } else if count > 2 {
            non_manifold.push((welded_positions[u as usize], welded_positions[v as usize]));
        }
    }
    rep.open_boundary_edges = open;
    rep.non_manifold_edges = non_manifold;
    rep.degenerate_triangles.sort_unstable();

    rep.is_watertight =
        rep.open_boundary_edges.is_empty() && rep.non_manifold_edges.is_empty() && rep.num_triangles > 0;

    // 4. 尺度告警（mm / cm / m 一键重标定的触发条件）
    let max_extent = rep.extents_m.iter().copied().fold(0.0_f64, f64::max);
    if max_extent > MAX_SANE_EXTENT_M {
        rep.scale_warning = Some(format!(
            "最大尺寸 {max_extent:.1} m 异常偏大（疑似模型单位为 mm/cm，请改用 mm 或 cm 重标定）"
        ));
    } else if max_extent > 0.0 && max_extent < MIN_SANE_EXTENT_M {
        rep.scale_warning = Some(format!(
            "最大尺寸 {max_extent:.3} m 异常偏小（疑似模型单位为 cm/mm，请改用 cm 或 m 重标定）"
        ));
    }
    rep
}

// ───────────────────────────── 纹理校验 ─────────────────────────────

/// 单张贴图的校验结果（缺失 / 解码失败均降级为程序化材质颜色，绝不阻塞导入）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TextureReport {
    /// 材质中声明的原始引用（相对路径 / URI）。
    pub reference: String,
    /// 解析后的绝对路径（内嵌贴图为 `None`）。
    pub resolved_path: Option<String>,
    pub exists: bool,
    /// 是否成功解码出像素。
    pub decoded: bool,
    pub width: u32,
    pub height: u32,
    pub format: String,
    /// 是否内嵌在 GLB 缓冲区（无需文件系统校验）。
    pub embedded: bool,
    pub warning: Option<String>,
}

impl TextureReport {
    pub fn status_label(&self, is_zh: bool) -> String {
        if self.embedded {
            format!(
                "{}×{} {}",
                self.width,
                self.height,
                if is_zh { "内嵌" } else { "embedded" }
            )
        } else if self.decoded {
            format!("{}×{}", self.width, self.height)
        } else if !self.exists {
            if is_zh {
                "缺失 → 程序化回退".into()
            } else {
                "missing → procedural fallback".into()
            }
        } else if is_zh {
            "解码失败 → 程序化回退".into()
        } else {
            "decode failed → procedural fallback".into()
        }
    }
}

/// 解析贴图引用（支持 `textures/foo.png`、`./foo.png`、`foo.png` 与 Windows 反斜杠）。
pub fn resolve_texture_path(base_dir: &Path, reference: &str) -> PathBuf {
    let normalized = reference.replace('\\', "/");
    let p = Path::new(&normalized);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        base_dir.join(p)
    }
}

/// 校验并完整解码一张贴图；失败时记录告警而非返回错误（导入流程不允许被贴图阻断）。
pub fn validate_texture(base_dir: &Path, reference: &str) -> TextureReport {
    let path = resolve_texture_path(base_dir, reference);
    let mut rep = TextureReport {
        reference: reference.to_string(),
        resolved_path: Some(path.to_string_lossy().into_owned()),
        exists: path.is_file(),
        decoded: false,
        width: 0,
        height: 0,
        format: String::new(),
        embedded: false,
        warning: None,
    };
    if !rep.exists {
        rep.warning = Some(format!(
            "贴图缺失: {}（已回退为程序化声学材质颜色）",
            path.display()
        ));
        return rep;
    }
    match decode_texture(&path) {
        Ok((format, w, h)) => {
            rep.decoded = true;
            rep.format = format;
            rep.width = w;
            rep.height = h;
            if w == 0 || h == 0 {
                rep.decoded = false;
                rep.warning = Some(format!("贴图尺寸非法: {w}×{h}"));
            }
        }
        Err(e) => {
            rep.warning = Some(format!(
                "贴图解码失败 {}: {e}（已回退为程序化声学材质颜色）",
                path.display()
            ));
        }
    }
    rep
}

/// 用 `image` crate 完整解码一张贴图，返回 `(格式名, 宽, 高)`。
fn decode_texture(path: &Path) -> Result<(String, u32, u32), String> {
    let reader = image::ImageReader::open(path)
        .map_err(|e| e.to_string())?
        .with_guessed_format()
        .map_err(|e| e.to_string())?;
    let format = reader
        .format()
        .map(|f| format!("{f:?}"))
        .unwrap_or_else(|| "unknown".into());
    let img = reader.decode().map_err(|e| e.to_string())?;
    Ok((format, img.width(), img.height()))
}

// ───────────────────────────── 材质与分组 ─────────────────────────────

/// 导入后的材质（PBR 因子 + 贴图引用 + 声学回退色）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImportMaterial {
    pub name: String,
    pub diffuse: [f32; 3],
    pub alpha: f32,
    pub metallic: f32,
    pub roughness: f32,
    /// 漫反射贴图引用：外链贴图为相对模型目录的 URI；GLB / bufferView 内嵌贴图为
    /// `bufferView#<image_index>` 伪引用（由 `ImportedModel.embedded_textures` 解析）。
    pub base_color_texture: Option<String>,
    pub normal_texture: Option<String>,
    /// 贴图缺失/解码失败时使用的程序化声学材质回退色（保证永远有可见材质）。
    pub fallback_color: [f32; 3],
    /// 自动匹配的 6 段吸声预设名（供 L1 面材质画师一键起步）。
    pub acoustic_preset: String,
}

impl ImportMaterial {
    pub fn new(name: impl Into<String>) -> Self {
        let name = name.into();
        let preset = guess_acoustic_preset(&name);
        let mat = FaceMaterial::from_preset_name(preset);
        Self {
            fallback_color: crate::face_select::preset_color(preset),
            acoustic_preset: mat.name,
            name,
            diffuse: [0.72, 0.72, 0.70],
            alpha: 1.0,
            metallic: 0.0,
            roughness: 0.75,
            base_color_texture: None,
            normal_texture: None,
        }
    }

    /// 直接可用的显示颜色：贴图正常则用漫反射因子，否则用声学回退色。
    pub fn render_color(&self, texture_ok: bool) -> [f32; 3] {
        if texture_ok {
            self.diffuse
        } else {
            self.fallback_color
        }
    }
}

/// 依据材质名猜测 6 段吸声预设（地板/吊顶/玻璃/地毯/木饰/座椅/吸声棉/低频陷阱/扩散体）。
pub fn guess_acoustic_preset(name: &str) -> &'static str {
    let n = name.to_ascii_lowercase();
    let has = |keys: &[&str]| keys.iter().any(|k| n.contains(k));
    if has(&["carpet", "rug", "fabric_floor", "毯"]) {
        "Carpet"
    } else if has(&["glass", "window", "glazing", "玻璃"]) {
        "Glass"
    } else if has(&["concrete", "cement", "concrete_wall", "混凝土"]) {
        "Concrete"
    } else if has(&["drywall", "gypsum", "plaster", "石膏", "墙"]) {
        "Drywall"
    } else if has(&["slat", "timber", "wood", "oak", "木"]) {
        "Wood Slats"
    } else if has(&["seat", "chair", "velvet", "audience", "座"]) {
        "Velvet Seats"
    } else if has(&["wool", "absorber", "acoustic_panel", "fiber", "吸声", "吸音"]) {
        "Mineral Wool Absorber"
    } else if has(&["trap", "bass", "低频"]) {
        "Broadband Bass Trap"
    } else if has(&["diffuser", "qr", "skyline", "扩散"]) {
        "Diffuser"
    } else {
        "Drywall"
    }
}

/// 导入分组（OBJ 的 `g` / `o`，或 glTF 的 mesh/primitive 名），携带三角形索引与材质。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImportGroup {
    pub name: String,
    pub material: Option<usize>,
    /// 三角形索引（`triangles` 数组下标）。
    pub triangles: Vec<u32>,
}

impl ImportGroup {
}

/// 模型文件格式。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelFormat {
    Obj,
    Gltf,
    Glb,
}

impl ModelFormat {
    pub fn from_path(path: &Path) -> Option<Self> {
        match path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .as_deref()
        {
            Some("obj") => Some(Self::Obj),
            Some("gltf") => Some(Self::Gltf),
            Some("glb") => Some(Self::Glb),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Obj => "OBJ + MTL",
            Self::Gltf => "glTF 2.0",
            Self::Glb => "GLB (binary glTF)",
        }
    }
}

// ───────────────────────────── OBJ / MTL 解析 ─────────────────────────────

/// OBJ 原始解析结果（尚未做单位/轴向变换，顶点为**源模型空间**）。
#[derive(Debug, Clone, Default)]
pub struct ObjDocument {
    pub positions: Vec<[f64; 3]>,
    pub normals: Vec<[f64; 3]>,
    pub uv: Vec<[f64; 2]>,
    pub triangles: Vec<[u32; 3]>,
    /// 逐三角形顶点索引（源模型 `v` 索引，从 0 起）。
    pub tri_material: Vec<Option<usize>>,
    pub materials: Vec<ImportMaterial>,
    pub groups: Vec<ImportGroup>,
    pub mtllib: Vec<String>,
    pub warnings: Vec<String>,
}

#[inline]
fn parse_obj_index(raw: &str, count: usize) -> Option<usize> {
    let v: i64 = raw.trim().parse().ok()?;
    if v > 0 {
        let idx = (v - 1) as usize;
        (idx < count).then_some(idx)
    } else if v < 0 {
        let idx = count as i64 + v;
        (idx >= 0 && (idx as usize) < count).then_some(idx as usize)
    } else {
        None
    }
}

/// 纯 Rust OBJ 解析（`v` / `vt` / `vn` / `f` / `usemtl` / `g` / `o` / `mtllib`，
/// 支持 `v/vt/vn`、`v//vn` 与负数索引，n-gon 以扇形三角化）。
///
/// # L1 分组规则（显式 `g`/`o` 优先；仅有 `usemtl` 时按材质块分组）
/// - **显式 `g`/`o` 模式**：一旦文件出现 `g` 或 `o`，分组完全由 `g`/`o` 决定；`usemtl` 只更新
///   `cur_material`（供后续面与尚未定材质的组使用），不会另起分组。
/// - **隐式 `usemtl` 模式**（无任何 `g`/`o`，真实资产里非常常见：如 `living_room_sealed.obj`
///   只有 `usemtl` + `f`）：每个 `usemtl` 块是一个 L1 分组，组名 = 当前材质名（无材质时为
///   `default`）。实现：`usemtl` 在未进入显式分组时把 `cur_group` 清空；随后的第一个 `f`
///   以材质名创建隐式组并记住它，后续面复用该组。同一材质重复 `usemtl` → 另起一个同名块
///   （选择「每个 usemtl 语句一个块」而非合并，保持文件中的连续块顺序；同名组在画师/导出里
///   按组下标区分，`--paint-map` 按名称会同时命中它们）。
/// - 既无 `usemtl` 也无 `g`/`o` 的面归入单个 `default` 组（不再每面新建一组）。
pub fn parse_obj_str(src: &str, base_dir: &Path) -> ObjDocument {
    let mut doc = ObjDocument::default();
    let mut cur_material: Option<usize> = None;
    let mut cur_group: Option<usize> = None;
    // 是否已进入显式 `g`/`o` 分组模式（一旦为 true，`usemtl` 不再切换分组）。
    let mut explicit_group = false;
    let mut face_report_once = false;

    for (line_no, raw) in src.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut it = line.split_whitespace();
        let Some(kind) = it.next() else { continue };
        match kind {
            "v" => {
                let vals: Vec<f64> = it.filter_map(|t| t.parse::<f64>().ok()).collect();
                if vals.len() >= 3 {
                    doc.positions.push([vals[0], vals[1], vals[2]]);
                } else {
                    doc.warnings
                        .push(format!("第 {} 行顶点分量不足: {line}", line_no + 1));
                }
            }
            "vn" => {
                let vals: Vec<f64> = it.filter_map(|t| t.parse::<f64>().ok()).collect();
                if vals.len() >= 3 {
                    doc.normals.push([vals[0], vals[1], vals[2]]);
                }
            }
            "vt" => {
                let vals: Vec<f64> = it.filter_map(|t| t.parse::<f64>().ok()).collect();
                if vals.len() >= 2 {
                    doc.uv.push([vals[0], vals[1]]);
                }
            }
            "mtllib" => {
                let rest: Vec<&str> = it.collect();
                if !rest.is_empty() {
                    doc.mtllib.push(rest.join(" "));
                }
            }
            "usemtl" => {
                let rest: Vec<&str> = it.collect();
                let name = rest.join(" ");
                cur_material = doc
                    .materials
                    .iter()
                    .position(|m| m.name == name)
                    .or_else(|| {
                        // MTL 可能尚未解析（mtllib 在文件头部时已记录）：先占位，稍后回填
                        if name.is_empty() {
                            None
                        } else {
                            doc.materials.push(ImportMaterial::new(name.clone()));
                            Some(doc.materials.len() - 1)
                        }
                    });
                // 尚无显式 g/o：把 usemtl 视为隐式 L1 分组的边界，下一个面会按新材质名新建分组。
                // 已进入显式 g/o 模式：usemtl 只更新 cur_material，分组仍由 g/o 决定。
                if !explicit_group {
                    cur_group = None;
                }
            }
            "g" | "o" => {
                let rest: Vec<&str> = it.collect();
                let name = if rest.is_empty() {
                    format!("group_{}", doc.groups.len())
                } else {
                    rest.join(" ")
                };
                doc.groups.push(ImportGroup {
                    name,
                    material: cur_material,
                    triangles: Vec::new(),
                });
                cur_group = Some(doc.groups.len() - 1);
                explicit_group = true;
            }
            "f" => {
                let mut idx: Vec<u32> = Vec::with_capacity(4);
                let mut bad = false;
                for token in it {
                    let first = token.split('/').next().unwrap_or("");
                    match parse_obj_index(first, doc.positions.len()) {
                        Some(i) => idx.push(i as u32),
                        None => {
                            bad = true;
                            break;
                        }
                    }
                }
                if bad || idx.len() < 3 {
                    if !face_report_once {
                        doc.warnings.push(format!(
                            "第 {} 行面索引无效（已跳过，后续同类警告省略）: {line}",
                            line_no + 1
                        ));
                        face_report_once = true;
                    }
                    continue;
                }
                let g = match cur_group {
                    Some(g) => g,
                    None => {
                        // 隐式分组：以当前 usemtl 材质名命名（无材质 → "default"），并记住它，
                        // 使同一材质块内的后续面复用本组（修复：旧实现只 push 不设置 cur_group，
                        // 导致无 g/o 的 OBJ 每个面都新建一个 "default" 组、材质名全部丢失）。
                        let name = cur_material
                            .and_then(|m| doc.materials.get(m))
                            .map(|m| m.name.clone())
                            .filter(|n| !n.is_empty())
                            .unwrap_or_else(|| "default".to_string());
                        doc.groups.push(ImportGroup {
                            name,
                            material: cur_material,
                            triangles: Vec::new(),
                        });
                        let idx = doc.groups.len() - 1;
                        cur_group = Some(idx);
                        idx
                    }
                };
                // 扇形三角化（OBJ n-gon 默认为共面凸多边形）
                for k in 1..idx.len() - 1 {
                    let tri_no = doc.triangles.len() as u32;
                    doc.triangles.push([idx[0], idx[k], idx[k + 1]]);
                    doc.tri_material.push(cur_material);
                    doc.groups[g].triangles.push(tri_no);
                }
                if doc.groups[g].material.is_none() {
                    doc.groups[g].material = cur_material;
                }
            }
            _ => {}
        }
    }
    let _ = base_dir;
    doc
}

/// 纯 Rust MTL 解析（`newmtl` / `Kd` / `Ka` / `Ks` / `Ns` / `d` / `Tr` / `map_Kd` / `map_Bump` / `bump`）。
pub fn parse_mtl_str(src: &str) -> Vec<ImportMaterial> {
    let mut out: Vec<ImportMaterial> = Vec::new();
    for raw in src.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut it = line.split_whitespace();
        let Some(kind) = it.next() else { continue };
        match kind {
            "newmtl" => {
                let name: Vec<&str> = it.collect();
                out.push(ImportMaterial::new(name.join(" ")));
            }
            "Kd" | "kd" => {
                let v: Vec<f32> = it.filter_map(|t| t.parse::<f32>().ok()).collect();
                if v.len() >= 3 {
                    if let Some(m) = out.last_mut() {
                        m.diffuse = [v[0], v[1], v[2]];
                    }
                }
            }
            "Ks" | "ks" => {
                let v: Vec<f32> = it.filter_map(|t| t.parse::<f32>().ok()).collect();
                if v.len() >= 3 {
                    if let Some(m) = out.last_mut() {
                        m.metallic = (v.iter().sum::<f32>() / 3.0).clamp(0.0, 1.0);
                    }
                }
            }
            "Ns" | "ns" => {
                if let (Some(m), Some(v)) = (
                    out.last_mut(),
                    it.next().and_then(|t| t.parse::<f32>().ok()),
                ) {
                    // Blinn-Phong 高光指数 → 粗糙度（经典映射）
                    m.roughness = (1.0 - (v / 1000.0).clamp(0.0, 1.0)).clamp(0.02, 1.0);
                }
            }
            "d" | "D" => {
                if let (Some(m), Some(v)) = (
                    out.last_mut(),
                    it.next().and_then(|t| t.parse::<f32>().ok()),
                ) {
                    m.alpha = v.clamp(0.0, 1.0);
                }
            }
            "Tr" | "tr" => {
                if let (Some(m), Some(v)) = (
                    out.last_mut(),
                    it.next().and_then(|t| t.parse::<f32>().ok()),
                ) {
                    m.alpha = (1.0 - v).clamp(0.0, 1.0);
                }
            }
            "map_Kd" | "map_kd" => {
                let rest: Vec<&str> = it.collect();
                if let Some(m) = out.last_mut() {
                    // 忽略 -o/-s/-t 等选项，取最后一个非选项词元作为文件名
                    if let Some(name) = rest.iter().rev().find(|t| !t.starts_with('-')) {
                        m.base_color_texture = Some((*name).to_string());
                    }
                }
            }
            "map_Bump" | "map_bump" | "bump" | "norm" => {
                let rest: Vec<&str> = it.collect();
                if let Some(m) = out.last_mut() {
                    if let Some(name) = rest.iter().rev().find(|t| !t.starts_with('-')) {
                        m.normal_texture = Some((*name).to_string());
                    }
                }
            }
            _ => {}
        }
    }
    out
}

// ───────────────────────────── glTF / GLB 解析 ─────────────────────────────

/// glTF / GLB 导入原始结果（顶点已烘焙节点世界变换，仍为 glTF 源坐标系 Y-up）。
#[derive(Debug, Clone, Default)]
pub struct GltfDocument {
    pub positions: Vec<[f64; 3]>,
    pub triangles: Vec<[u32; 3]>,
    pub groups: Vec<ImportGroup>,
    pub materials: Vec<ImportMaterial>,
    pub textures: Vec<TextureReport>,
    /// 内嵌贴图（GLB/glTF `bufferView` 或 `.gltf` `data:` URI）的数据，按 `TextureReport.reference`
    /// 索引，供实时 PBR 渲染按需解码上传（仅保留被 `baseColorTexture` 引用的图像）。
    pub embedded_textures: Vec<EmbeddedTexture>,
    pub warnings: Vec<String>,
}

/// 内嵌贴图：GLB/glTF `bufferView` 保留原始编码图像字节；`.gltf` 的 `data:` URI 图像由 `gltf`
/// crate 解码后直接携带规范化 RGBA8 像素（`rgba8: Some(..)`）。
#[derive(Debug, Clone, PartialEq)]
pub struct EmbeddedTexture {
    /// 与 `TextureReport.reference` / `ImportMaterial.base_color_texture` 一致的伪引用键：
    /// `bufferView#<image_index>`（GLB / bufferView）或 `data-uri#<image_index>`（`.gltf` data URI）。
    /// **不是**文件系统路径。
    pub reference: String,
    /// 解码后的像素尺寸（来自 `gltf` crate 的解码结果，用于校验/报告）。
    pub width: u32,
    pub height: u32,
    /// 原始编码图像字节（直接取自 GLB BIN 块 / bufferView，未重新编码）；`data:` URI 图像为空。
    pub encoded: Vec<u8>,
    /// `.gltf` `data:` URI 内嵌图像：`gltf` crate 已解码并规范化为 RGBA8 的像素（`Some` 时优先于
    /// `encoded` 使用）。
    pub rgba8: Option<Vec<u8>>,
}

impl EmbeddedTexture {
    /// 按需把内嵌贴图解码为 Bevy `Image`（RGBA8 sRGB，与 `load_texture_image` 的外链贴图一致）。
    /// 解码失败或超过 `MAX_IMPORTED_TEXTURE_SIDE` 返回 `None`（渲染回退到材质基色）。
    pub fn to_bevy_image(&self) -> Option<Image> {
        if let Some(rgba) = &self.rgba8 {
            let (w, h) = (self.width, self.height);
            let expected = (w as usize)
                .checked_mul(h as usize)
                .and_then(|n| n.checked_mul(4))?;
            if w == 0 || h == 0 || w.max(h) > MAX_IMPORTED_TEXTURE_SIDE || rgba.len() != expected {
                return None;
            }
            return Some(bevy_image_from_rgba(w, h, rgba.clone()));
        }
        let (w, h, rgba) = decode_encoded_image_rgba(&self.encoded)?;
        Some(bevy_image_from_rgba(w, h, rgba))
    }
}

/// 内嵌图像的伪引用键（与 `TextureReport.reference` 一致）。
#[inline]
fn embedded_image_reference(image_index: usize) -> String {
    format!("bufferView#{image_index}")
}

/// `.gltf` 中 `data:` URI 内嵌图像的伪引用键（与 `TextureReport.reference` 一致）。
#[inline]
fn embedded_data_uri_reference(image_index: usize) -> String {
    format!("data-uri#{image_index}")
}

/// 内嵌图像（GLB/glTF `bufferView` 或 `.gltf` `data:` URI）的规范伪引用键；
/// 外链 URI 返回 `None`（其引用即 URI 本身）。
fn embedded_reference_for_image(image: &gltf::Image<'_>) -> Option<String> {
    match image.source() {
        gltf::image::Source::View { .. } => Some(embedded_image_reference(image.index())),
        gltf::image::Source::Uri { uri, .. } if uri.starts_with("data:") => {
            Some(embedded_data_uri_reference(image.index()))
        }
        gltf::image::Source::Uri { .. } => None,
    }
}

/// 把 `gltf` crate 已解码的图像（`gltf::image::Data`，多种通道布局/位深）规范化为 RGBA8。
///
/// `.gltf` 的 `data:` URI 图像由 `gltf::import` 解码为 `images[i]`，但没有独立的编码字节可取；
/// 这里直接按其像素格式转换（与 `decode_encoded_image_rgba` 一样输出 sRGB 直传的 RGBA8）。
/// 布局约定与 `gltf::image::Data::new` 一致：R8=灰度、R8G8=灰度+alpha、R8G8B8=RGB、R8G8B8A8=RGBA，
/// 16 位取高 8 位、32 位浮点 clamp 到 [0,1] 后量化。像素长度不足返回 `None`。
fn gltf_image_data_to_rgba8(img: &gltf::image::Data) -> Option<Vec<u8>> {
    use gltf::image::Format as F;
    let n = (img.width as usize).checked_mul(img.height as usize)?;
    let px = &img.pixels;
    let mut out: Vec<u8> = Vec::with_capacity(n.saturating_mul(4));
    match img.format {
        F::R8G8B8A8 => {
            if px.len() < n * 4 {
                return None;
            }
            out.extend_from_slice(&px[..n * 4]);
        }
        F::R8G8B8 => {
            if px.len() < n * 3 {
                return None;
            }
            for c in px[..n * 3].chunks_exact(3) {
                out.extend_from_slice(&[c[0], c[1], c[2], 255]);
            }
        }
        F::R8G8 => {
            if px.len() < n * 2 {
                return None;
            }
            for c in px[..n * 2].chunks_exact(2) {
                out.extend_from_slice(&[c[0], c[0], c[0], c[1]]);
            }
        }
        F::R8 => {
            if px.len() < n {
                return None;
            }
            for &g in &px[..n] {
                out.extend_from_slice(&[g, g, g, 255]);
            }
        }
        F::R16 => {
            if px.len() < n * 2 {
                return None;
            }
            for c in px[..n * 2].chunks_exact(2) {
                let g = c[1];
                out.extend_from_slice(&[g, g, g, 255]);
            }
        }
        F::R16G16 => {
            if px.len() < n * 4 {
                return None;
            }
            for c in px[..n * 4].chunks_exact(4) {
                let (g, a) = (c[1], c[3]);
                out.extend_from_slice(&[g, g, g, a]);
            }
        }
        F::R16G16B16 => {
            if px.len() < n * 6 {
                return None;
            }
            for c in px[..n * 6].chunks_exact(6) {
                out.extend_from_slice(&[c[1], c[3], c[5], 255]);
            }
        }
        F::R16G16B16A16 => {
            if px.len() < n * 8 {
                return None;
            }
            for c in px[..n * 8].chunks_exact(8) {
                out.extend_from_slice(&[c[1], c[3], c[5], c[7]]);
            }
        }
        F::R32G32B32FLOAT | F::R32G32B32A32FLOAT => {
            let channels = if img.format == F::R32G32B32FLOAT { 3 } else { 4 };
            let stride = channels * 4;
            if px.len() < n * stride {
                return None;
            }
            let q = |b: &[u8]| -> u8 {
                let v = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                if v.is_finite() {
                    (v.clamp(0.0, 1.0) * 255.0).round() as u8
                } else {
                    0
                }
            };
            for c in px[..n * stride].chunks_exact(stride) {
                out.extend_from_slice(&[
                    q(&c[0..4]),
                    q(&c[4..8]),
                    q(&c[8..12]),
                    if channels == 4 { q(&c[12..16]) } else { 255 },
                ]);
            }
        }
    }
    Some(out)
}

// ── 节点世界变换（列主序双精度 4×4）──────────────────────────────────────────

/// 列主序 4×4 矩阵（`m[col][row]`，与 glTF `matrix` 数组及 `gltf::Transform::matrix()` 一致）。
type Mat4d = [[f64; 4]; 4];

#[inline]
fn mat4d_identity() -> Mat4d {
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

/// `gltf::Transform::matrix()`（列主序 f32）→ 双精度列主序矩阵。
#[inline]
fn mat4d_from_gltf(m: [[f32; 4]; 4]) -> Mat4d {
    let mut out = [[0.0f64; 4]; 4];
    for col in 0..4 {
        for row in 0..4 {
            out[col][row] = m[col][row] as f64;
        }
    }
    out
}

/// 列主序矩阵乘法 `a * b`（先应用 `b`，再应用 `a`）：`out[col][row] = Σ_k a[k][row] * b[col][k]`。
fn mat4d_mul(a: &Mat4d, b: &Mat4d) -> Mat4d {
    let mut out = [[0.0f64; 4]; 4];
    for col in 0..4 {
        for row in 0..4 {
            let mut acc = 0.0;
            for k in 0..4 {
                acc += a[k][row] * b[col][k];
            }
            out[col][row] = acc;
        }
    }
    out
}

/// 变换点（齐次 w=1）：`p'[row] = Σ_col m[col][row] * p[col] + m[3][row]`。
#[inline]
fn mat4d_apply(m: &Mat4d, p: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * p[0] + m[1][0] * p[1] + m[2][0] * p[2] + m[3][0],
        m[0][1] * p[0] + m[1][1] * p[1] + m[2][1] * p[2] + m[3][1],
        m[0][2] * p[0] + m[1][2] * p[1] + m[2][2] * p[2] + m[3][2],
    ]
}

/// 线性部分（左上 3×3）的行列式。`< 0` 表示该节点世界变换含镜像（绕序需翻转）。
fn mat4d_linear_det(m: &Mat4d) -> f64 {
    let (m00, m01, m02) = (m[0][0], m[1][0], m[2][0]); // row 0
    let (m10, m11, m12) = (m[0][1], m[1][1], m[2][1]); // row 1
    let (m20, m21, m22) = (m[0][2], m[1][2], m[2][2]); // row 2
    m00 * (m11 * m22 - m12 * m21) - m01 * (m10 * m22 - m12 * m20) + m02 * (m10 * m21 - m11 * m20)
}

/// 场景图中的一个网格节点实例：节点索引 + 世界变换（列主序，双精度）。
struct GltfNodeInstance {
    node_index: usize,
    world: Mat4d,
    /// 世界矩阵线性部分的行列式（负值 = 镜像实例，按 glTF 规范需翻转三角形绕序）。
    determinant: f64,
}

/// 遍历 glTF 活动场景的节点树，计算每个带网格节点的世界矩阵（`world = parent_world * local`）。
///
/// 活动场景 = `document.default_scene()`（glTF `scene` 字段指向的 `scenes[]` 项）；缺省时回退到
/// 第一个 scene；资产完全没有 scenes 时按规范把「未被任何节点作为 children 引用」的节点视为根。
/// 节点局部矩阵来自 `gltf::Node::transform()`：
/// - `Transform::Matrix { matrix }`：直接是列主序 4×4（`matrix[col][row]`）；
/// - `Transform::Decomposed { translation, rotation, scale }`：`gltf::Transform::matrix()` 按
///   `T * R * S` 生成（四元数 `[x, y, z, w]` → 旋转矩阵；缩放先于旋转作用在局部坐标上）。
fn collect_gltf_node_instances(
    document: &gltf::Document,
    nodes: &[gltf::Node],
    path: &Path,
) -> Result<Vec<GltfNodeInstance>, String> {
    let scene = document.default_scene().or_else(|| document.scenes().next());
    let roots: Vec<usize> = match scene {
        Some(scene) => scene.nodes().map(|n| n.index()).collect(),
        None => {
            let mut is_child = vec![false; nodes.len()];
            for n in nodes {
                for c in n.children() {
                    if let Some(slot) = is_child.get_mut(c.index()) {
                        *slot = true;
                    }
                }
            }
            (0..nodes.len()).filter(|&i| !is_child[i]).collect()
        }
    };
    let mut instances: Vec<GltfNodeInstance> = Vec::new();
    // 显式栈（避免深层级递归爆栈）；逆序压栈保证按场景声明顺序（先序）访问。
    let mut stack: Vec<(usize, Mat4d)> = roots
        .into_iter()
        .rev()
        .map(|i| (i, mat4d_identity()))
        .collect();
    let max_visits = nodes.len().saturating_mul(4).saturating_add(8);
    let mut visits = 0usize;
    while let Some((node_index, parent_world)) = stack.pop() {
        visits += 1;
        if visits > max_visits {
            return Err(format!(
                "{} 的节点层级疑似有环（遍历访问超过 {max_visits} 次）",
                path.display()
            ));
        }
        let Some(node) = nodes.get(node_index) else {
            continue;
        };
        let local = mat4d_from_gltf(node.transform().matrix());
        let world = mat4d_mul(&parent_world, &local);
        if node.mesh().is_some() {
            instances.push(GltfNodeInstance {
                node_index,
                world,
                determinant: mat4d_linear_det(&world),
            });
        }
        let children: Vec<usize> = node.children().map(|c| c.index()).collect();
        for child in children.into_iter().rev() {
            stack.push((child, world));
        }
    }
    Ok(instances)
}

/// 纯 Rust glTF 2.0 / GLB 解析（`gltf` crate；顶点/索引/材质/内嵌贴图全部内联）。
///
/// # 场景图 / 实例化（Phase 3 闭环修复）
/// 旧实现直接遍历 `document.meshes()` 读取原始局部 POSITION，完全忽略节点 TRS/matrix、父子层级与
/// 网格实例化，真实场景（classroom2.glb：894 节点 / 330 网格 / 892 网格节点）会全部塌缩到原点。
/// 现实现：
/// 1. `collect_gltf_node_instances` 遍历活动场景节点树，按 `world = parent_world * local` 计算每个
///    带网格节点的世界矩阵（列主序双精度）；
/// 2. 每个网格节点实例都追加一份变换后的顶点副本（同一 mesh 被 N 个节点引用 → N 份实例）；
/// 3. 三角形索引重定位到该实例的顶点基址，材质索引 `prim.material().index()` 原样保留；
/// 4. 镜像实例（世界矩阵线性部分 `det < 0`）：按 glTF 2.0 规范（节点全局变换的行列式决定三角形
///    绕序）交换三角形第 2/3 个顶点，使烘焙后的绕序与「节点变换后的正面朝向」一致 —— 几何法向、
///    `analyze_mesh_preflight` 的有符号体积（闭合外向为正）与渲染背面剔除都保持外向一致；
/// 5. 分组名 = 节点实例名 + primitive 后缀：`{node}/{mesh}`；多 primitive 网格追加 `#{prim_idx}`；
///    节点名与网格名相同时只保留一份；重名实例追加 `@2`、`@3`… 保证每组名唯一可读。
///    材质分组语义不变：每个 `ImportGroup.material = Some(prim.material().index())`，由
///    `tri_material_ids()` 回填逐三角形材质，`build_render_parts()` 按材质索引合并渲染部件。
pub fn load_gltf_document(path: &Path) -> Result<GltfDocument, String> {
    let (document, buffers, images) =
        gltf::import(path).map_err(|e| format!("解析 {} 失败: {e}", path.display()))?;
    let mut doc = GltfDocument::default();
    let base_dir = path.parent().unwrap_or_else(|| Path::new("."));

    // 被 baseColorTexture 引用的内嵌图像索引（只保留这些内嵌图的编码字节供渲染按需解码）。
    let mut embedded_base_color_images: HashSet<usize> = HashSet::new();

    // 1. 材质表（保持 glTF 索引顺序，供 primitive.material().index() 直接取用）
    for mat in document.materials() {
        let mut im = ImportMaterial::new(mat.name().unwrap_or("gltf_material").to_string());
        let pbr = mat.pbr_metallic_roughness();
        let c = pbr.base_color_factor();
        im.diffuse = [c[0], c[1], c[2]];
        im.alpha = c[3];
        im.metallic = pbr.metallic_factor();
        im.roughness = pbr.roughness_factor();
        if let Some(info) = pbr.base_color_texture() {
            let image = info.texture().source();
            if let Some(reference) = embedded_reference_for_image(&image) {
                // GLB / bufferView 或 `.gltf` `data:` URI 内嵌贴图：统一用与 `TextureReport.reference`
                // 相同的伪引用键；渲染阶段经 `ImportedModel.embedded_textures` 直接解析上传。
                im.base_color_texture = Some(reference);
                embedded_base_color_images.insert(image.index());
            } else if let gltf::image::Source::Uri { uri, .. } = image.source() {
                // 外链贴图：保持相对 URI，渲染阶段走文件系统 `load_texture_image`。
                if !uri.starts_with("data:") {
                    im.base_color_texture = Some(uri.to_string());
                }
            }
        }
        if let Some(info) = mat.normal_texture() {
            if let gltf::image::Source::Uri { uri, .. } = info.texture().source().source() {
                // 法线贴图尚未接入渲染：仅保留外链 URI；`data:` URI 不写入（避免把整段 base64 当引用）。
                if !uri.starts_with("data:") {
                    im.normal_texture = Some(uri.to_string());
                }
            }
        }
        doc.materials.push(im);
    }

    // 2. 贴图校验 / 内嵌贴图收集
    //    - `Source::View`（GLB BIN 块 / .gltf bufferView 内嵌）：gltf crate 已解码 → 记录尺寸，
    //      并把**原始编码字节**保留在 `embedded_textures`（仅 baseColorTexture 引用的图像）；
    //    - `Source::Uri` 且以 `data:` 开头（单文件 .gltf 的 base64 内嵌图）：gltf crate 已解码为
    //      像素 → 规范化为 RGBA8 存入 `embedded_textures.rgba8`（伪引用 `data-uri#<i>`）；
    //    - `Source::Uri`（外链 png/jpg）：记录 URI 与解析后的绝对路径（随后由文件系统校验）。
    for (i, img) in images.iter().enumerate() {
        let image = document.images().nth(i);
        let embedded_reference = image.as_ref().and_then(embedded_reference_for_image);
        let (reference, embedded) = match (&embedded_reference, image.as_ref().map(|im| im.source()))
        {
            (Some(reference), _) => (reference.clone(), true),
            (None, Some(gltf::image::Source::Uri { uri, .. })) => (uri.to_string(), false),
            _ => (embedded_image_reference(i), true),
        };
        let mut rep = TextureReport {
            resolved_path: if embedded {
                None
            } else {
                Some(resolve_texture_path(base_dir, &reference).to_string_lossy().into_owned())
            },
            reference: reference.clone(),
            exists: true,
            decoded: true,
            width: img.width,
            height: img.height,
            format: format!("{:?}", img.format),
            embedded,
            warning: None,
        };
        if img.width == 0 || img.height == 0 || img.pixels.is_empty() {
            rep.decoded = false;
            rep.warning = Some("内嵌贴图像素为空（已回退为程序化材质）".into());
        } else if embedded && embedded_base_color_images.contains(&i) {
            match image.as_ref().map(|im| im.source()) {
                // 从 bufferView 取原始编码字节（PNG/JPEG/…），渲染阶段按需解码。
                Some(gltf::image::Source::View { view, .. }) => {
                    let start = view.offset();
                    let end = start.saturating_add(view.length());
                    let bytes = buffers
                        .get(view.buffer().index())
                        .map(|b| b.0.as_slice())
                        .filter(|bytes| end <= bytes.len());
                    match bytes {
                        Some(bytes) => doc.embedded_textures.push(EmbeddedTexture {
                            reference: reference.clone(),
                            width: img.width,
                            height: img.height,
                            encoded: bytes[start..end].to_vec(),
                            rgba8: None,
                        }),
                        None => {
                            rep.warning = Some(format!(
                                "内嵌贴图 {reference} 的 bufferView 超出缓冲区范围（已回退为程序化材质）"
                            ));
                        }
                    }
                }
                // `.gltf` 的 `data:` URI：gltf crate 已解码像素；规范化为 RGBA8 直接携带。
                Some(gltf::image::Source::Uri { uri, .. }) if uri.starts_with("data:") => {
                    match gltf_image_data_to_rgba8(img) {
                        Some(rgba) => doc.embedded_textures.push(EmbeddedTexture {
                            reference: reference.clone(),
                            width: img.width,
                            height: img.height,
                            encoded: Vec::new(),
                            rgba8: Some(rgba),
                        }),
                        None => {
                            rep.warning = Some(format!(
                                "内嵌贴图 {reference}（data: URI）像素格式无法转换为 RGBA8（已回退为程序化材质）"
                            ));
                        }
                    }
                }
                _ => {}
            }
        }
        doc.textures.push(rep);
    }
    // 外链贴图（.gltf + 独立 png）：文件系统校验 + image crate 解码
    for tex_idx in 0..document.textures().len() {
        let tex = document.textures().nth(tex_idx).expect("texture index");
        if let gltf::image::Source::Uri { uri, .. } = tex.source().source() {
            // `data:` URI 已按内嵌贴图处理（伪引用 data-uri#<i>），绝不能当文件路径再校验。
            if uri.starts_with("data:") {
                continue;
            }
            if doc.textures.iter().any(|t| t.reference == uri) {
                continue;
            }
            let mut rep = validate_texture(base_dir, uri);
            rep.embedded = false;
            doc.textures.push(rep);
        }
    }

    // 3. 场景图遍历 → 每个网格节点实例一份变换后的顶点/三角形副本
    let nodes: Vec<gltf::Node> = document.nodes().collect();
    let instances = collect_gltf_node_instances(&document, &nodes, path)?;
    // 分组名唯一化计数（重名实例追加 @2、@3…）。
    let mut name_uses: HashMap<String, usize> = HashMap::new();

    for inst in &instances {
        let Some(node) = nodes.get(inst.node_index) else {
            continue;
        };
        let Some(mesh) = node.mesh() else {
            continue;
        };
        let mesh_label = mesh
            .name()
            .filter(|n| !n.is_empty())
            .map(|n| n.to_string())
            .unwrap_or_else(|| format!("mesh_{}", mesh.index()));
        let node_label = node
            .name()
            .filter(|n| !n.is_empty())
            .map(|n| n.to_string())
            .unwrap_or_else(|| format!("node_{}", node.index()));
        let multi_prim = mesh.primitives().len() > 1;
        // 镜像实例（世界矩阵线性部分 det < 0）：按 glTF 2.0 规范翻转三角形绕序。
        let mirrored = inst.determinant < 0.0;
        for (prim_idx, prim) in mesh.primitives().enumerate() {
            // Match Baker: partial geometry could silently open an acoustic boundary.
            if prim.mode() != gltf::mesh::Mode::Triangles {
                return Err(format!("{mesh_label}[{prim_idx}] 不支持 {:?}，请先转换为三角形", prim.mode()));
            }
            let reader = prim.reader(|b| buffers.get(b.index()).map(|d| d.0.as_slice()));
            let Some(pos_iter) = reader.read_positions() else {
                // M2-import：与 `rart-baker/src/model_io.rs` 保持一致——缺少 `POSITION`
                // 的 primitive 会让声学边界静默缺口（导入看起来很成功，房间却有破洞），
                // 因此必须硬失败，而不是"告警 + 跳过"。
                return Err(format!(
                    "{mesh_label}[{prim_idx}] 缺少 POSITION 属性，无法导入（请修复 glTF 或先转换）"
                ));
            };
            let base = doc.positions.len() as u32;
            let mut local_verts = 0u32;
            for p in pos_iter {
                doc.positions.push(mat4d_apply(
                    &inst.world,
                    [p[0] as f64, p[1] as f64, p[2] as f64],
                ));
                local_verts += 1;
            }
            if local_verts == 0 {
                continue;
            }
            let indices: Vec<u32> = match reader.read_indices() {
                Some(idx) => idx.into_u32().collect(),
                None => (0..local_verts).collect(),
            };
            let mat_index = prim.material().index();
            // 分组名：{node}/{mesh}[#prim]；节点名与网格名相同则合并；重名实例追加 @2、@3…
            let part_label = if multi_prim {
                format!("{mesh_label}#{prim_idx}")
            } else {
                mesh_label.clone()
            };
            let base_name = if node_label == part_label {
                part_label
            } else {
                format!("{node_label}/{part_label}")
            };
            let group_name = {
                let uses = name_uses.entry(base_name.clone()).or_insert(0);
                *uses += 1;
                if *uses == 1 {
                    base_name
                } else {
                    format!("{base_name}@{}", *uses)
                }
            };
            let mut group = ImportGroup {
                name: group_name,
                material: mat_index,
                triangles: Vec::new(),
            };
            for chunk in indices.chunks_exact(3) {
                let tri_no = doc.triangles.len() as u32;
                let (a, b, c) = (base + chunk[0], base + chunk[1], base + chunk[2]);
                if mirrored {
                    // 交换后两个顶点：镜像后仍保持节点变换后的正面朝向（几何法向/有符号体积一致）。
                    doc.triangles.push([a, c, b]);
                } else {
                    doc.triangles.push([a, b, c]);
                }
                group.triangles.push(tri_no);
            }
            if !group.triangles.is_empty() {
                doc.groups.push(group);
            }
        }
    }

    if doc.triangles.is_empty() {
        return Err(format!(
            "{} 中未找到任何三角网格图元（仅支持 TRIANGLES 拓扑）",
            path.display()
        ));
    }
    Ok(doc)
}

// ───────────────────────────── 统一导入入口 ─────────────────────────────

/// 导入完成的模型（已变换到 RART 声学空间 / 米制，并附带预检与贴图校验结果）。
#[derive(Debug, Clone)]
pub struct ImportedModel {
    pub path: PathBuf,
    pub format: ModelFormat,
    pub name: String,
    /// RART 空间（米）顶点。
    pub positions: Vec<[f64; 3]>,
    pub triangles: Vec<[u32; 3]>,
    pub groups: Vec<ImportGroup>,
    pub materials: Vec<ImportMaterial>,
    pub textures: Vec<TextureReport>,
    /// 内嵌贴图（GLB `bufferView`）的原始编码字节；渲染时按 `ImportMaterial.base_color_texture`
    /// 中的 `bufferView#<i>` 键匹配并按需解码上传（外链贴图仍走文件系统 `load_texture_image`）。
    pub embedded_textures: Vec<EmbeddedTexture>,
    pub preflight: MeshPreflightReport,
    pub warnings: Vec<String>,
    pub transform: ImportTransform,
}

impl ImportedModel {
    #[inline]
    pub fn triangle_count(&self) -> usize {
        self.triangles.len()
    }

    /// 三角形索引 → `[usize; 3]`（预检 / 选择拓扑使用）。
    pub fn triangles_usize(&self) -> Vec<[usize; 3]> {
        self.triangles
            .iter()
            .map(|t| [t[0] as usize, t[1] as usize, t[2] as usize])
            .collect()
    }

    /// 逐三角形材质索引（`None` = 未分配）。
    pub fn tri_material_ids(&self) -> Vec<Option<u32>> {
        let mut out = vec![None; self.triangles.len()];
        for g in &self.groups {
            if let Some(m) = g.material {
                for &t in &g.triangles {
                    if let Some(slot) = out.get_mut(t as usize) {
                        *slot = Some(m as u32);
                    }
                }
            }
        }
        out
    }

    /// 每组的三角形数量与表面积（m²）——L1 材质/分组列表使用。
    pub fn group_stats(&self) -> Vec<(String, usize, f64)> {
        self.groups
            .iter()
            .map(|g| {
                let area: f64 = g
                    .triangles
                    .iter()
                    .filter_map(|&t| self.triangles.get(t as usize).copied())
                    .map(|t| {
                        let p0 = self.positions[t[0] as usize];
                        let p1 = self.positions[t[1] as usize];
                        let p2 = self.positions[t[2] as usize];
                        tri_area(p0, p1, p2)
                    })
                    .sum();
                (g.name.clone(), g.triangles.len(), area)
            })
            .collect()
    }

    /// 画师 L1 分组列表（名称 + 三角形索引 + 面积 m²）——UI 导入处理器与 CLI `--import` /
    /// `--closed-loop` 共用，确保 `painter.groups` 在两条入口上完全一致。
    pub fn face_group_stats(&self) -> Vec<crate::face_select::FaceGroupStat> {
        let stats = self.group_stats();
        self.groups
            .iter()
            .enumerate()
            .map(|(i, g)| crate::face_select::FaceGroupStat {
                name: g.name.clone(),
                triangles: g.triangles.clone(),
                area_m2: stats.get(i).map(|s| s.2).unwrap_or(0.0),
            })
            .collect()
    }

    /// 重新应用单位/轴向变换（在不重新解析文件的前提下实时切换 mm/cm/m 与 Y-up/Z-up）。
    ///
    /// 返回 `true` 表示几何确实发生变化（调用方据此决定是否重建 3D 场景与碰撞体）。
    pub fn retransform(&mut self, new_transform: ImportTransform) -> bool {
        if new_transform == self.transform {
            return false;
        }
        // 先反变换回源模型空间，再用新变换正变换 → 任意 mm/cm/m + Y-up/Z-up 组合都无损
        let old = self.transform;
        for p in &mut self.positions {
            *p = new_transform.apply(old.invert(*p));
        }
        self.transform = new_transform;
        let tris = self.triangles_usize();
        self.preflight = analyze_mesh_preflight(&self.positions, &tris);
        true
    }

    /// 单行摘要（HUD）。
    pub fn summary(&self, is_zh: bool) -> String {
        let mut s = format!(
            "{} · {} · {} {} / {} {}",
            self.name,
            self.format.label(),
            self.positions.len(),
            if is_zh { "顶点" } else { "verts" },
            self.triangles.len(),
            if is_zh { "三角形" } else { "tris" }
        );
        let broken = self.textures.iter().filter(|t| !t.decoded).count();
        if broken > 0 {
            let tail = if is_zh {
                format!(" · ⚠️ {broken} 张贴图回退")
            } else {
                format!(" · ⚠️ {broken} texture fallback(s)")
            };
            s.push_str(&tail);
        }
        s
    }
}

/// 贴图缺失/解码失败 → 把 `TextureReport.warning` 并入 `warnings`（OBJ 与 glTF 分支共用）。
fn append_texture_fallback_warnings(textures: &[TextureReport], warnings: &mut Vec<String>) {
    for tex in textures {
        if !tex.decoded {
            if let Some(w) = &tex.warning {
                warnings.push(w.clone());
            }
        }
    }
}

/// 材质引用了尚未校验过的贴图 → 补一份 `validate_texture` 报告（OBJ 与 glTF 分支共用）。
fn ensure_material_textures_validated(
    base_dir: &Path,
    materials: &[ImportMaterial],
    textures: &mut Vec<TextureReport>,
) {
    for m in materials {
        if let Some(tex) = &m.base_color_texture {
            if !textures.iter().any(|t| &t.reference == tex) {
                textures.push(validate_texture(base_dir, tex));
            }
        }
    }
}

/// 分组索引修正：丢弃越界三角形索引与零面分组（OBJ 与 glTF 分支共用）。
///
/// `o EmptyObj` + `g Wall`、`o Cube` + `g Cube` 这类常见 OBJ 写法会先创建空的 `o` 组；若不清理，
/// L1 列表/闭环报告会出现零面幻影组，且 raves `Patch_<k>` 序号出现空洞。
fn prune_and_fix_groups(groups: &mut Vec<ImportGroup>, triangle_count: usize) {
    for g in groups.iter_mut() {
        g.triangles.retain(|t| (*t as usize) < triangle_count);
    }
    groups.retain(|g| !g.triangles.is_empty());
}

/// 非有限 `fallback_color` → 默认回退色（OBJ 与 glTF 分支共用）。
fn sanitize_fallback_colors(materials: &mut [ImportMaterial]) {
    for m in materials {
        if m.fallback_color.iter().any(|c| !c.is_finite()) {
            m.fallback_color = [0.72, 0.72, 0.70];
        }
    }
}

/// 统一导入入口：按扩展名分派 OBJ(+MTL) / glTF / GLB，随后执行单位/轴向变换与预检。
pub fn import_model(path: &Path, transform: ImportTransform) -> Result<ImportedModel, String> {
    let format = ModelFormat::from_path(path)
        .ok_or_else(|| format!("不支持的文件格式: {}（仅支持 .obj / .gltf / .glb）", path.display()))?;
    if !path.is_file() {
        return Err(format!("模型文件不存在: {}", path.display()));
    }
    let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
    let name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model")
        .to_string();

    let (
        positions,
        triangles,
        mut groups,
        mut materials,
        mut textures,
        embedded_textures,
        mut warnings,
    ) =
        match format {
            ModelFormat::Obj => {
                let src = std::fs::read_to_string(path)
                    .map_err(|e| format!("读取 OBJ {} 失败: {e}", path.display()))?;
                let mut doc = parse_obj_str(&src, base_dir);
                // MTL：mtllib 声明的文件优先，缺失时回退为按材质名生成默认材质
                let mut loaded_materials: Vec<ImportMaterial> = Vec::new();
                let mut textures = Vec::new();
                for lib in &doc.mtllib {
                    let mtl_path = resolve_texture_path(base_dir, lib);
                    match std::fs::read_to_string(&mtl_path) {
                        Ok(mtl_src) => {
                            let parsed = parse_mtl_str(&mtl_src);
                            for m in &parsed {
                                if let Some(tex) = &m.base_color_texture {
                                    textures.push(validate_texture(base_dir, tex));
                                }
                                if let Some(tex) = &m.normal_texture {
                                    textures.push(validate_texture(base_dir, tex));
                                }
                            }
                            loaded_materials.extend(parsed);
                        }
                        Err(e) => doc.warnings.push(format!(
                            "MTL 库缺失 {mtl_path:?}: {e}（将按材质名使用程序化声学材质）"
                        )),
                    }
                }
                // 合并：MTL 文件中的同材质覆盖占位材质
                let mut merged: Vec<ImportMaterial> = Vec::new();
                for m in &doc.materials {
                    match loaded_materials.iter().find(|l| l.name == m.name) {
                        Some(l) => merged.push(l.clone()),
                        None => merged.push(m.clone()),
                    }
                }
                // 重新映射 usemtl 占位索引 → 合并后索引
                let remap: Vec<usize> = doc
                    .materials
                    .iter()
                    .map(|m| {
                        merged
                            .iter()
                            .position(|l| l.name == m.name)
                            .unwrap_or(0)
                    })
                    .collect();
                for g in &mut doc.groups {
                    if let Some(m) = g.material {
                        g.material = remap.get(m).copied();
                    }
                }
                let mut pos = Vec::with_capacity(doc.positions.len());
                for p in &doc.positions {
                    pos.push(transform.apply(*p));
                }
                let tris: Vec<[usize; 3]> =
                    doc.triangles.iter().map(|t| [t[0] as usize, t[1] as usize, t[2] as usize]).collect();
                let mut rep = analyze_mesh_preflight(&pos, &tris);
                let mut w = doc.warnings.clone();
                if !rep.is_clean() {
                    w.push(rep.summary(false));
                }
                if let Some(sw) = rep.scale_warning.clone() {
                    w.push(sw);
                }
                // M1：OBJ 分支此前提前 return，绕过了 glTF 共享后处理 —— 这里显式执行同一组步骤：
                // 1) 清理零面/越界分组；2) 贴图缺失告警并入 warnings；3) 补校验材质引用但未校验的贴图；
                // 4) fallback_color 消毒。函数与下方 glTF 共享路径完全同源，保证两条入口语义一致。
                prune_and_fix_groups(&mut doc.groups, doc.triangles.len());
                append_texture_fallback_warnings(&textures, &mut w);
                ensure_material_textures_validated(base_dir, &merged, &mut textures);
                sanitize_fallback_colors(&mut merged);
                rep.non_manifold_edges.shrink_to_fit();
                return Ok(ImportedModel {
                    path: path.to_path_buf(),
                    format,
                    name,
                    positions: pos,
                    triangles: doc.triangles.clone(),
                    groups: doc.groups.clone(),
                    materials: merged,
                    textures,
                    embedded_textures: Vec::new(),
                    preflight: rep,
                    warnings: w,
                    transform,
                });
            }
            ModelFormat::Gltf | ModelFormat::Glb => {
                let doc = load_gltf_document(path)?;
                let mut pos = Vec::with_capacity(doc.positions.len());
                for p in &doc.positions {
                    pos.push(transform.apply(*p));
                }
                (
                    pos,
                    doc.triangles.clone(),
                    doc.groups.clone(),
                    doc.materials.clone(),
                    doc.textures.clone(),
                    doc.embedded_textures.clone(),
                    doc.warnings.clone(),
                )
            }
        };

    // 贴图缺失 → 自动降级（记录告警，不阻塞）
    append_texture_fallback_warnings(&textures, &mut warnings);
    // 未在 MTL 中命中的材质也补一份程序化回退提示
    ensure_material_textures_validated(base_dir, &materials, &mut textures);
    let tris_usize: Vec<[usize; 3]> = triangles
        .iter()
        .map(|t| [t[0] as usize, t[1] as usize, t[2] as usize])
        .collect();
    let preflight = analyze_mesh_preflight(&positions, &tris_usize);
    if let Some(w) = &preflight.scale_warning {
        warnings.push(w.clone());
    }
    if !preflight.open_boundary_edges.is_empty() {
        warnings.push(format!(
            "检测到 {} 条开放边界边（房间泄漏缝隙，已在 3D 视图中标红）",
            preflight.open_boundary_edges.len()
        ));
    }
    if !preflight.non_manifold_edges.is_empty() {
        warnings.push(format!(
            "检测到 {} 条非流形边（已在 3D 视图中标黄）",
            preflight.non_manifold_edges.len()
        ));
    }
    // 分组索引修正（三角形索引对 base 偏移已由解析阶段内联）+ 零面分组清理
    prune_and_fix_groups(&mut groups, triangles.len());
    sanitize_fallback_colors(&mut materials);

    Ok(ImportedModel {
        path: path.to_path_buf(),
        format,
        name,
        positions,
        triangles,
        groups,
        materials,
        textures,
        embedded_textures,
        preflight,
        warnings,
        transform,
    })
}

// ───────────────────────────── OBJ 导出（供 baker 侧车使用） ─────────────────────────────

/// 写出最小可用 OBJ（`v` + 按组 `g` + `usemtl` + `f`），供 `rart-baker` 侧车烘焙使用。
///
/// 材质名遵循 **raves patch 命名约定** `Patch_<k>_Mat_<name>`，`rart-baker` 依赖它把面划分成
/// 声学 patch（`<k>` 为分组序号，`<name>` 为去掉空格/非字母数字的安全材质名）。
///
/// # ⚠️ 索引契约（Phase 3C Interop H1）
/// 三角形**严格按 `0..triangles.len()` 的规范顺序**逐条写出：分组/`usemtl` 只在当前三角形所属
/// 分组名发生变化时才切换。这样 OBJ 的第 `t` 个 `f` 行与 `FacePainterState` 的
/// `triangle index t` **永远 1:1 对齐**，`--face-materials` 的逐三角形覆写绝不会错位。
/// （早期实现按面积排序的分组顺序输出，导致多分组房间的覆写全部错位 —— 已修复并加回归测试。）
pub fn write_obj_file(
    path: &Path,
    name: &str,
    vertices: &[[f64; 3]],
    triangles: &[[usize; 3]],
    groups: &[(String, Vec<u32>)],
) -> Result<(), String> {
    let out = canonical_obj(name, vertices, triangles, groups);
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("创建 OBJ 目录 {} 失败: {e}", parent.display()))?;
        }
    }
    std::fs::write(path, out).map_err(|e| format!("写出 OBJ {} 失败: {e}", path.display()))
}

fn canonical_obj(
    name: &str,
    vertices: &[[f64; 3]],
    triangles: &[[usize; 3]],
    groups: &[(String, Vec<u32>)],
) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(vertices.len() * 24 + triangles.len() * 18);
    let _ = writeln!(out, "# rart-ar Phase 3 export · {name}");
    let _ = writeln!(out, "o {name}");
    for v in vertices {
        let _ = writeln!(out, "v {:.6} {:.6} {:.6}", v[0], v[1], v[2]);
    }
    // 逐三角形建立「分组名 + raves 材质令牌」（分组序号取 `groups` 中的稳定下标）
    let (group_of_tri, tokens) = obj_group_tokens(triangles.len(), groups);
    // 严格规范顺序：t 从 0 递增，仅在分组名切换时写出 `g` / `usemtl`
    let mut current: Option<&str> = None;
    for (ti, tri) in triangles.iter().enumerate() {
        let gname = group_of_tri[ti].as_str();
        if current != Some(gname) {
            let _ = writeln!(out, "g {gname}");
            let _ = writeln!(out, "usemtl {}", tokens[ti]);
            current = Some(gname);
        }
        let _ = writeln!(out, "f {} {} {}", tri[0] + 1, tri[1] + 1, tri[2] + 1);
    }
    out
}

/// 画师网格 → 与导出完全一致的 OBJ 内容指纹（FNV-1a64 hex）。
///
/// `face_materials.json` 与 `acoustic_elements.json` 都用它绑定到**同一个** OBJ，
/// 避免烘焙时把边车 JSON 绑到磁盘上残留的旧 OBJ。
pub fn canonical_obj_hash(painter: &crate::face_select::FacePainterState) -> String {
    let groups: Vec<_> = painter
        .groups
        .iter()
        .map(|g| (g.name.clone(), g.triangles.clone()))
        .collect();
    let obj = canonical_obj("rart_room", &painter.vertices, &painter.triangles, &groups);
    rart_core::bundle::fnv1a64_hex(obj.as_bytes())
}

/// Bind overrides to the exact OBJ the painter would export, never to a stale file on disk.
pub fn write_bound_face_materials(
    painter: &crate::face_select::FacePainterState,
    path: &Path,
) -> Result<(), String> {
    crate::acoustic_elements::write_face_materials_json(
        &painter.overrides(),
        path,
        canonical_obj_hash(painter),
    )
}

/// 计算每个三角形的分组名与 raves 材质令牌（按 `triangles` 顺序，未归组 → `default`）。
///
/// 分组令牌的序号取该分组在 `groups` 中的稳定下标，因此同一分组即使被其它分组打断成
/// 多个连续块，也始终引用同一个 `Patch_<k>_Mat_<name>`（raves patch 数不会虚高）。
pub fn obj_group_tokens(
    triangle_count: usize,
    groups: &[(String, Vec<u32>)],
) -> (Vec<String>, Vec<String>) {
    let default_name = "default".to_string();
    let mut group_of_tri: Vec<String> = vec![default_name.clone(); triangle_count];
    let mut token_of_tri: Vec<String> = vec![String::new(); triangle_count];
    let default_token = raves_material_token(&default_name, groups.len());
    for t in token_of_tri.iter_mut() {
        t.clone_from(&default_token);
    }
    for (k, (gname, tris)) in groups.iter().enumerate() {
        let token = raves_material_token(gname, k);
        for &ti in tris {
            if let Some(slot) = group_of_tri.get_mut(ti as usize) {
                *slot = gname.clone();
                token_of_tri[ti as usize] = token.clone();
            }
        }
    }
    (group_of_tri, token_of_tri)
}

/// 生成 raves 兼容材料名 `Patch_<k>_Mat_<sanitized>`。
pub fn raves_material_token(name: &str, index: usize) -> String {
    let mut safe = String::with_capacity(name.len());
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() {
            safe.push(ch);
        } else if !safe.ends_with('_') {
            safe.push('_');
        }
    }
    let mut safe = safe.trim_matches('_').to_string();
    if safe.is_empty() {
        safe.push_str("default");
    }
    format!("Patch_{index}_Mat_{safe}")
}

// ───────────────────────────── 3D 预检叠加显示资源 ─────────────────────────────

/// 房间导入与预检状态（HUD「房间导入与预检」面板）。
#[derive(Resource)]
pub struct RoomImportState {
    pub path_input: String,
    pub unit_scale: UnitScale,
    pub source_up: SourceUpAxis,
    pub imported: Option<ImportedModel>,
    pub status: Option<String>,
    pub error: Option<String>,
    pub warnings: Vec<String>,
    /// 导入几何代数：每次 `import()` / `retransform()` 自增，驱动场景系统重建房间网格与碰撞体。
    pub revision: u64,
    /// **全新房间**代数：仅在 `import()` 成功时追平 `revision`（`retransform()` 不追平）。
    ///
    /// 场景同步系统据此区分「换了一个房间」（必须无条件把玩家安全搬进去）与
    /// 「同一房间换了单位/轴向」（只在玩家跑到 shell 外时才搬）。
    pub new_room_revision: u64,
    /// 后台导入任务（`None` = 空闲）。UI 与场景系统只看它的进度与结果。
    pub job: Option<ImportJob>,
    /// 后台线程已算好的可渲染分片（主线程直接建网格，不再重算 UV/法向）。
    pub prebuilt_render_parts: Vec<ImportedRenderPart>,
    /// 后台线程已算好的选择拓扑，等待 `poll_room_import_system` 一次性交给画师。
    pub pending_painter_data: Option<PainterImportData>,
}

impl Default for RoomImportState {
    fn default() -> Self {
        Self {
            path_input: String::new(),
            unit_scale: UnitScale::Metre,
            source_up: SourceUpAxis::ZUp,
            imported: None,
            status: None,
            error: None,
            warnings: Vec::new(),
            revision: 0,
            new_room_revision: 0,
            job: None,
            prebuilt_render_parts: Vec::new(),
            pending_painter_data: None,
        }
    }
}

impl RoomImportState {
    /// 后台导入是否仍在进行（UI 用它禁用重复点击 `Import`）。
    #[inline]
    pub fn is_importing(&self) -> bool {
        self.job.is_some()
    }

    /// 当前后台导入进度快照（`None` = 空闲）。
    pub fn progress_snapshot(&self) -> Option<ImportProgress> {
        let job = self.job.as_ref()?;
        job.progress.lock().ok().map(|p| p.clone())
    }

    /// 清洗用户在文本框里粘贴的路径：去掉首尾空白，并剥掉**成对**的 `"…"` / `'…'` 引号。
    ///
    /// 从资源管理器「复制为路径」粘贴过来的值形如 `"E:\rooms\hole.obj"`，不剥引号时
    /// `PathBuf` 会把引号当成文件名字符，导入必然失败 —— 这是 Hands-on 测试里第二个
    /// 导入卡死的直接诱因之一。
    pub fn sanitized_path(&self) -> String {
        sanitize_path_input(&self.path_input)
    }

    /// 执行导入（**同步阻塞**版本：CLI `--import` / `--closed-loop` / 单测使用）。
    ///
    /// GUI 一律走 [`Self::start_import`] + [`poll_room_import_system`]，绝不阻塞 UI 线程。
    pub fn import(&mut self, overlay: &mut PreflightOverlay) -> Result<(), String> {
        let path = PathBuf::from(self.sanitized_path());
        let transform = ImportTransform::new(self.unit_scale, self.source_up);
        let progress = Arc::new(Mutex::new(ImportProgress::default()));
        match run_import_job(&path, transform, &progress) {
            Ok(out) => {
                self.apply_job_output(out, overlay);
                Ok(())
            }
            Err(e) => {
                self.error = Some(e.clone());
                self.status = None;
                Err(e)
            }
        }
    }

    /// 启动**后台**导入任务（立即返回；`poll_room_import_system` 逐帧收敛结果）。
    ///
    /// 已在导入中时拒绝重复启动 —— 否则两次 import 会同时抢占网格/预检状态。
    pub fn start_import(&mut self) -> Result<(), String> {
        if self.is_importing() {
            return Err("已有导入任务在后台运行，请等待完成".into());
        }
        let raw = self.sanitized_path();
        if raw.is_empty() {
            let err = "请先填写模型路径，或点击「浏览…」选择文件".to_string();
            self.error = Some(err.clone());
            return Err(err);
        }
        let path = PathBuf::from(&raw);
        let transform = ImportTransform::new(self.unit_scale, self.source_up);
        let progress = Arc::new(Mutex::new(ImportProgress {
            stage: "Queued / 排队中".to_string(),
            pct: 0.0,
        }));
        let (tx, rx) = std::sync::mpsc::channel::<Result<ImportJobOutput, String>>();
        let progress_worker = Arc::clone(&progress);
        // 关掉「导入后卡死」的根因：解析、预检、选择拓扑与渲染分片全部在工作线程完成，
        // 主线程只做资源替换（O(1) 级别），因此视口永不冻结。
        let spawned = std::thread::Builder::new()
            .name("rart-room-import".into())
            .spawn(move || {
                let result = run_import_job(&path, transform, &progress_worker);
                let _ = tx.send(result);
            });
        if let Err(e) = spawned {
            let err = format!("无法启动后台导入线程: {e}");
            self.error = Some(err.clone());
            return Err(err);
        }
        self.job = Some(ImportJob {
            progress,
            rx: Mutex::new(rx),
        });
        self.error = None;
        self.status = Some(format!("后台导入中: {raw}"));
        Ok(())
    }

    /// 后台任务成功后把产物落到状态里（主线程，全部是 move 语义，不再做几何重算）。
    pub fn apply_job_output(&mut self, out: ImportJobOutput, overlay: &mut PreflightOverlay) {
        let repr = out.model.preflight.clone();
        overlay.set_report(
            repr.clone(),
            out.model.positions.clone(),
            &out.triangles,
        );
        // 预检发现缝隙 ⇒ 立刻打开 3D 红色泄漏边叠加（`hole.obj` 的 3 条开放边一眼可见）。
        overlay.visible = !repr.is_watertight;
        self.status = Some(out.status);
        self.warnings = out.warnings;
        self.error = None;
        self.imported = Some(out.model);
        self.prebuilt_render_parts = out.render_parts;
        self.pending_painter_data = Some(PainterImportData {
            topology: out.topology,
            vertices: out.vertices,
            triangles: out.triangles,
            groups: out.groups,
            preflight: Some(repr.clone()),
            is_retransform: false,
        });
        self.revision += 1;
        self.new_room_revision = self.revision;
    }

    /// 单位 / 轴向实时切换（不重新解析文件，只重算坐标与预检）。
    ///
    /// 返回**是否真的发生了重标定**；为 `true` 时调用方必须紧接着调用
    /// [`Self::flush_painter`]，否则画师网格的顶点仍是旧单位/旧轴向 —— 用户点完
    /// `mm / cm / m` 会看到"面材质贴到了错误的位置"，这是 [HIGH-2] 的根因。
    pub fn retransform(&mut self, overlay: &mut PreflightOverlay) -> bool {
        let changed = {
            let Some(model) = self.imported.as_mut() else {
                return false;
            };
            if !model.retransform(ImportTransform::new(self.unit_scale, self.source_up)) {
                // 单位/轴向未变：无需重建 3D 场景与碰撞体
                return false;
            }
            let tris = model.triangles_usize();
            overlay.set_report(model.preflight.clone(), model.positions.clone(), &tris);
            overlay.visible = !model.preflight.is_watertight;
            model.preflight.summary(false)
        };
        // 几何已换 ⇒ 旧的选择拓扑与预计算渲染分片全部失效
        self.prebuilt_render_parts.clear();
        // [HIGH-4] 用重标定后的坐标准备无损更新数据（保留已刷面材质、选区与撤销/重做历史）。
        self.pending_painter_data = self.painter_data_from_imported().map(|mut d| {
            d.is_retransform = true;
            d
        });
        self.revision += 1;
        self.status = Some(format!("已重标定 · {changed}"));
        true
    }

    /// 由当前（已重标定的）`imported` 模型重建画师所需的全部几何。
    ///
    /// 顶点、三角形、材质 id、L1 分组、预检报告全部取自**同一份** `model.positions`，
    /// 因此画师画布与 3D 房间永远一致。
    pub fn painter_data_from_imported(&self) -> Option<PainterImportData> {
        let model = self.imported.as_ref()?;
        let vertices = model.positions.clone();
        let triangles = model.triangles_usize();
        let material_of_tri = model.tri_material_ids();
        let topology = crate::face_select::MeshSelectionTopology::build_with_materials(
            &vertices,
            &triangles,
            &material_of_tri,
        );
        Some(PainterImportData {
            topology,
            vertices,
            triangles,
            groups: model.face_group_stats(),
            preflight: Some(model.preflight.clone()),
            is_retransform: false,
        })
    }

    /// 把待接管的画师几何一次性交给 `painter`（没有待接管数据时是空操作）。
    ///
    /// - 全新导入（`!is_retransform`）：整网替换并清空旧材质与历史；
    /// - 单位/轴向重标定（`is_retransform`）：无损更新顶点/拓扑/面积，完整保留已刷材质、选区与撤销栈。
    #[allow(dead_code)]
    pub fn flush_painter(&mut self, painter: &mut crate::face_select::FacePainterState) {
        let Some(data) = self.pending_painter_data.take() else {
            return;
        };
        if data.is_retransform
            && painter.tri_count() == data.triangles.len()
            && !data.triangles.is_empty()
        {
            painter.update_transformed_geometry(data.vertices, data.preflight);
        } else {
            painter.load_prebuilt_mesh(
                data.topology,
                data.vertices,
                data.triangles,
                data.groups,
                data.preflight,
            );
        }
    }
}

/// 剥掉首尾空白与成对引号（`"E:\rooms\hole.obj"` → `E:\rooms\hole.obj`）。
pub fn sanitize_path_input(raw: &str) -> String {
    let trimmed = raw.trim();
    let bytes = trimmed.as_bytes();
    if bytes.len() >= 2 {
        let first = bytes[0];
        let last = bytes[bytes.len() - 1];
        let paired = (first == b'"' && last == b'"') || (first == b'\'' && last == b'\'');
        if paired {
            // 两侧都是 ASCII 引号 ⇒ 索引 1 与 len-1 必然是字符边界
            return trimmed[1..trimmed.len() - 1].trim().to_string();
        }
    }
    trimmed.to_string()
}

/// 后台导入的实时进度（工作线程写、UI 线程读）。
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ImportProgress {
    pub stage: String,
    /// 0–100。
    pub pct: f32,
}

impl ImportProgress {
    pub fn label(&self) -> String {
        format!("{:.0}% · {}", self.pct, self.stage)
    }
}

/// 一次后台导入任务：进度共享单元 + 结果通道。
pub struct ImportJob {
    pub progress: Arc<Mutex<ImportProgress>>,
    /// `Mutex` 包一层是为了让 `RoomImportState` 满足 Bevy `Resource: Send + Sync`。
    pub rx: Mutex<std::sync::mpsc::Receiver<Result<ImportJobOutput, String>>>,
}

/// 后台导入的完整产物：解析 / 预检 / 选择拓扑 / 渲染分片**全部已离线算好**。
pub struct ImportJobOutput {
    pub model: ImportedModel,
    pub topology: crate::face_select::MeshSelectionTopology,
    pub vertices: Vec<[f64; 3]>,
    pub triangles: Vec<[usize; 3]>,
    pub groups: Vec<crate::face_select::FaceGroupStat>,
    pub render_parts: Vec<ImportedRenderPart>,
    pub status: String,
    pub warnings: Vec<String>,
}

/// 已预计算、等待主线程一次性交给面材质画师的导入几何（避免主线程重建选择拓扑）。
pub struct PainterImportData {
    pub topology: crate::face_select::MeshSelectionTopology,
    pub vertices: Vec<[f64; 3]>,
    pub triangles: Vec<[usize; 3]>,
    pub groups: Vec<crate::face_select::FaceGroupStat>,
    /// 该网格的预检报告（画师 HUD 复用）。
    pub preflight: Option<MeshPreflightReport>,
    /// `true` = 同一模型的单位/轴向重标定（保留已刷材质与撤销/重做栈）；`false` = 全新导入。
    pub is_retransform: bool,
}

/// 导入流水线本体（可在线程里跑）：五个阶段各自回调进度。
pub fn run_import_job(
    path: &Path,
    transform: ImportTransform,
    progress: &Arc<Mutex<ImportProgress>>,
) -> Result<ImportJobOutput, String> {
    let set = |pct: f32, stage: &str| {
        if let Ok(mut p) = progress.lock() {
            p.pct = pct;
            p.stage = stage.to_string();
        }
    };
    set(10.0, "Reading file / 读取文件");
    let mut model = import_model(path, transform)?;

    set(35.0, "Parsing geometry & textures / 解析几何与贴图");
    let vertices = model.positions.clone();
    let triangles = model.triangles_usize();
    let material_of_tri = model.tri_material_ids();
    let groups = model.face_group_stats();

    set(65.0, "Running preflight checks / 预检中");
    let warnings = model.warnings.clone();

    set(85.0, "Building selection topology / 构建选择拓扑");
    let topology = crate::face_select::MeshSelectionTopology::build_with_materials(
        &vertices,
        &triangles,
        &material_of_tri,
    );
    let render_parts = build_render_parts(&model);

    let mut out_warnings = warnings;
    if let Some(hint) = UnitScale::suggested_for_extent(
        model
            .preflight
            .extents_m
            .iter()
            .copied()
            .fold(0.0, f64::max),
    ) {
        out_warnings.push(format!("建议将单位改为 {} 后重新导入", hint.token()));
    }
    let status = format!("已导入 · {}", model.summary(false));
    model.warnings = out_warnings.clone();

    set(100.0, "Updating 3D room / 更新 3D 房间");
    Ok(ImportJobOutput {
        model,
        topology,
        vertices,
        triangles,
        groups,
        render_parts,
        status,
        warnings: out_warnings,
    })
}

/// 逐帧收敛后台导入结果：成功则一次性接管（含预检叠加自动显示），失败则保留旧房间。
pub fn poll_room_import_system(
    mut import: ResMut<RoomImportState>,
    mut overlay: ResMut<PreflightOverlay>,
    mut painter: ResMut<crate::face_select::FacePainterState>,
    mut hud: ResMut<crate::ui::HudState>,
    mut editor: ResMut<crate::editor::AssemblyEditorState>,
    mut elements: ResMut<crate::acoustic_elements::AcousticElementState>,
) {
    let Some(job) = import.job.as_ref() else {
        return;
    };
    // 非阻塞 `try_recv`：本帧还没算完就继续渲染，UI 线程永不挂起。
    let received = match job.rx.lock() {
        Ok(rx) => rx.try_recv(),
        Err(_) => return,
    };
    match received {
        Ok(Ok(out)) => {
            use crate::ui::{AppWorkspaceMode, BakerTab, BakerTool};
            let status = out.status.clone();
            let warnings = out.warnings.clone();
            import.job = None;
            import.apply_job_output(out, &mut overlay);
            // 画师换网格：清空陈旧选区/伪彩，并回到 Baker→Navigate，让用户立刻能环视新房间。
            if let Some(data) = import.pending_painter_data.take() {
                painter.load_prebuilt_mesh(
                    data.topology,
                    data.vertices,
                    data.triangles,
                    data.groups,
                    data.preflight,
                );
            }
            hud.workspace_mode = AppWorkspaceMode::Baker;
            hud.baker_tool = BakerTool::Navigate;
            hud.baker_tab = BakerTab::Import;
            // [HIGH-1] 走**唯一**的互斥收敛器（而不是手写几个 false）：新房间导入后工具条显示
            // `Navigate` 时，左键绝不可能仍然被"刷材质 / 放构件 / 拖 Gizmo"锁住。
            crate::ui::sync_workspace_mode_and_tool(
                &hud,
                &mut editor,
                &mut painter,
                &mut elements,
                &mut overlay,
            );
            // 旧房间的伪彩 QC 对新网格没有意义，无条件关闭（`sync` 在 Baker 下不碰它）。
            painter.qc_view = false;
            import.status = Some(status);
            import.warnings = warnings;
        }
        Ok(Err(e)) => {
            // 失败：保留上一个房间的网格/碰撞体/玩家位置，只显示红色错误。
            import.job = None;
            import.error = Some(e);
            import.status = None;
        }
        Err(std::sync::mpsc::TryRecvError::Empty) => {}
        Err(std::sync::mpsc::TryRecvError::Disconnected) => {
            import.job = None;
            import.error = Some("后台导入线程异常结束（未返回结果）".into());
            import.status = None;
        }
    }
}


/// 3D 预检叠加显示（开放边界亮红、非流形/退化黄色）。
#[derive(Resource)]
pub struct PreflightOverlay {
    pub visible: bool,
    pub show_open_edges: bool,
    pub show_non_manifold: bool,
    pub show_degenerate: bool,
    /// 每帧最多绘制的边数上限（防止 10 万条缝隙导致 gizmo 爆量）。
    pub max_edges: usize,
    pub report: Option<MeshPreflightReport>,
    /// 叠加绘制使用的顶点表（RART 空间）。
    pub vertices: Vec<[f64; 3]>,
    /// 退化三角形的形心（在 `set_report` 时预计算，避免每帧反查索引）。
    pub degenerate_centroids: Vec<[f64; 3]>,
}

impl Default for PreflightOverlay {
    fn default() -> Self {
        Self {
            // 默认关闭：保持阶段 1/2 的 Listen Mode 画面零干扰，由 HUD「3D 预检叠加」开关按需打开
            visible: false,
            show_open_edges: true,
            show_non_manifold: true,
            show_degenerate: true,
            max_edges: 4000,
            report: None,
            vertices: Vec::new(),
            degenerate_centroids: Vec::new(),
        }
    }
}

impl PreflightOverlay {
    pub fn set_report(
        &mut self,
        report: MeshPreflightReport,
        vertices: Vec<[f64; 3]>,
        triangles: &[[usize; 3]],
    ) {
        self.degenerate_centroids = report
            .degenerate_triangles
            .iter()
            .take(2000)
            .filter_map(|&i| {
                let t = triangles.get(i)?;
                let a = vertices.get(t[0])?;
                let b = vertices.get(t[1])?;
                let c = vertices.get(t[2])?;
                Some([
                    (a[0] + b[0] + c[0]) / 3.0,
                    (a[1] + b[1] + c[1]) / 3.0,
                    (a[2] + b[2] + c[2]) / 3.0,
                ])
            })
            .collect();
        self.report = Some(report);
        self.vertices = vertices;
    }

    pub fn clear(&mut self) {
        self.report = None;
        self.vertices.clear();
        self.degenerate_centroids.clear();
    }
}

/// 由房间 `Bundle` 构建预检叠加数据（启动时自动运行一次，保证默认房间也能看到泄漏缝隙）。
pub fn preflight_from_bundle(bundle: &rart_core::bundle::Bundle) -> (MeshPreflightReport, Vec<[f64; 3]>) {
    let g = &bundle.geometry;
    let verts: Vec<[f64; 3]> = g
        .vertices
        .chunks_exact(3)
        .map(|c| [c[0] as f64, c[1] as f64, c[2] as f64])
        .collect();
    let tris: Vec<[usize; 3]> = g
        .triangles
        .chunks_exact(3)
        .map(|c| [c[0] as usize, c[1] as usize, c[2] as usize])
        .collect();
    let rep = analyze_mesh_preflight(&verts, &tris);
    (rep, verts)
}

/// 绘制 3D 预检叠加：开放边界边 = **亮红**，非流形边 = **黄色**，退化三角形 = 黄色小圆。
pub fn draw_preflight_overlay_system(
    mut gizmos: Gizmos,
    overlay: Res<PreflightOverlay>,
    active_world: Option<Res<crate::ActiveWorldKind>>,
) {
    // [H3] Baker 空白工作区绝不绘制启动包残留的预检红黄线
    if active_world
        .as_deref()
        .is_some_and(|w| w.source == crate::ActiveSceneSource::BakerEmpty)
    {
        return;
    }
    if !overlay.visible {
        return;
    }
    let Some(rep) = overlay.report.as_ref() else {
        return;
    };
    let red = Color::srgb(1.0, 0.08, 0.06);
    let yellow = Color::srgb(1.0, 0.86, 0.08);
    if overlay.show_open_edges {
        for (a, b) in rep.open_boundary_edges.iter().take(overlay.max_edges) {
            gizmos.line(rart_to_bevy_vec3(*a), rart_to_bevy_vec3(*b), red);
        }
    }
    if overlay.show_non_manifold {
        for (a, b) in rep.non_manifold_edges.iter().take(overlay.max_edges) {
            gizmos.line(rart_to_bevy_vec3(*a), rart_to_bevy_vec3(*b), yellow);
        }
    }
    if overlay.show_degenerate {
        for p in overlay.degenerate_centroids.iter().take(overlay.max_edges / 4) {
            gizmos.circle(
                Isometry3d::new(
                    rart_to_bevy_vec3(*p),
                    Quat::from_rotation_x(std::f32::consts::FRAC_PI_2),
                ),
                0.03,
                yellow,
            );
        }
    }
}

/// 启动时把房间网格的预检结果写入叠加层（保证默认 CR4 房间也有红灯/黄灯语义）。
pub fn init_preflight_from_room(
    overlay: &mut PreflightOverlay,
    bundle: &rart_core::bundle::Bundle,
) {
    overlay.clear();
    let (rep, verts) = preflight_from_bundle(bundle);
    let tris: Vec<[usize; 3]> = bundle
        .geometry
        .triangles
        .chunks_exact(3)
        .map(|c| [c[0] as usize, c[1] as usize, c[2] as usize])
        .collect();
    overlay.set_report(rep, verts, &tris);
}

// ───────────────────────────── 导入房间的实时 3D / 物理重建 ─────────────────────────────

/// 标记：当前房间壳体的**可视**网格实体（导入新房间或重标定后整体重建）。
#[derive(Component)]
pub struct RoomShellVisual;

/// 标记：当前房间壳体的**物理**实体（`RoomCollider` 三角网格 + `SafetyFloor` 兜底地面）。
#[derive(Component)]
pub struct RoomShellPhysics;

/// 导入网格的可渲染分组（逐三角形展平的 POSITION/NORMAL/UV + 索引）。
#[derive(Debug, Clone)]
pub struct ImportedRenderPart {
    pub name: String,
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
    pub base_color: [f32; 3],
    /// 漫反射贴图引用：外链贴图为相对模型目录的路径；内嵌 GLB 贴图为 `bufferView#<i>` 伪引用
    /// （由 `ImportedModel.embedded_textures` 解析）。
    pub texture_ref: Option<String>,
}

/// 贴图长边上限（超大贴图降采样前先拒绝，避免导入时爆显存）。
pub const MAX_IMPORTED_TEXTURE_SIDE: u32 = 4096;

/// 把导入模型按材质/分组切成可渲染部分：逐三角形展平顶点、平面法向、盒投影 UV。
///
/// 逐三角形展平（而非共享顶点）可保证 UV/法向不跨面插值，房间壳体不会出现光照撕裂。
pub fn build_render_parts(model: &ImportedModel) -> Vec<ImportedRenderPart> {
    // 三角形 → 材质索引（未归组 → None）
    let tri_mat = model.tri_material_ids();
    let mut parts: Vec<ImportedRenderPart> = Vec::new();
    let mut part_of_material: HashMap<Option<u32>, usize> = HashMap::new();
    for (ti, tri) in model.triangles.iter().enumerate() {
        let (Some(&p0), Some(&p1), Some(&p2)) = (
            model.positions.get(tri[0] as usize),
            model.positions.get(tri[1] as usize),
            model.positions.get(tri[2] as usize),
        ) else {
            continue;
        };
        let normal = tri_normal(p0, p1, p2);
        if tri_area(p0, p1, p2) < DEGENERATE_AREA_M2 {
            continue; // 退化三角形不渲染（也不进碰撞体，见下方 collider 过滤）
        }
        let mat_idx = tri_mat.get(ti).copied().flatten();
        let key = mat_idx;
        let part_idx = match part_of_material.get(&key) {
            Some(&i) => i,
            None => {
                let mat = mat_idx.and_then(|m| model.materials.get(m as usize));
                let name = mat
                    .map(|m| m.name.clone())
                    .unwrap_or_else(|| "default".to_string());
                let base_color = mat
                    .map(|m| m.render_color(true))
                    .unwrap_or([0.72, 0.72, 0.70]);
                let texture_ref = mat.and_then(|m| m.base_color_texture.clone());
                parts.push(ImportedRenderPart {
                    name,
                    positions: Vec::new(),
                    normals: Vec::new(),
                    uvs: Vec::new(),
                    indices: Vec::new(),
                    base_color,
                    texture_ref,
                });
                let i = parts.len() - 1;
                part_of_material.insert(key, i);
                i
            }
        };
        let part = &mut parts[part_idx];
        let base = part.positions.len() as u32;
        // 盒投影 UV：按法向主轴选取投影平面，1 m = 1 个贴图重复
        let (ua, va) = if normal[2].abs() >= normal[0].abs() && normal[2].abs() >= normal[1].abs() {
            ([0usize, 1usize], 1.0f64) // XY 平面
        } else if normal[0].abs() >= normal[1].abs() {
            ([1usize, 2usize], 1.0f64) // YZ 平面
        } else {
            ([0usize, 2usize], 1.0f64) // XZ 平面
        };
        for p in [p0, p1, p2] {
            let b = rart_to_bevy_vec3(p);
            part.positions.push([b.x, b.y, b.z]);
            let nb = rart_to_bevy_vec3(normal);
            part.normals.push([nb.x, nb.y, nb.z]);
            part.uvs.push([
                (p[ua[0]] * va) as f32,
                (p[ua[1]] * va) as f32,
            ]);
        }
        part.indices.extend_from_slice(&[base, base + 1, base + 2]);
    }
    parts.retain(|p| !p.indices.is_empty());
    parts
}

/// 由 RGBA8 像素构造 Bevy `Image`（sRGB）。外链贴图与内嵌贴图共用同一上传格式。
fn bevy_image_from_rgba(width: u32, height: u32, rgba: Vec<u8>) -> Image {
    Image::new(
        bevy::render::render_resource::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        bevy::render::render_resource::TextureDimension::D2,
        rgba,
        bevy::render::render_resource::TextureFormat::Rgba8UnormSrgb,
        bevy::asset::RenderAssetUsages::default(),
    )
}

/// 把编码图像字节（PNG / JPEG / WebP / …，来自 GLB bufferView）解码为 RGBA8：
/// 返回 `(宽, 高, RGBA8 像素)`；超过 `MAX_IMPORTED_TEXTURE_SIDE` 或解码失败返回 `None`。
fn decode_encoded_image_rgba(encoded: &[u8]) -> Option<(u32, u32, Vec<u8>)> {
    let img = image::load_from_memory(encoded).ok()?;
    let (w, h) = (img.width(), img.height());
    if w == 0 || h == 0 || w.max(h) > MAX_IMPORTED_TEXTURE_SIDE {
        return None;
    }
    Some((w, h, img.to_rgba8().into_raw()))
}

/// 解码一张已校验的贴图为 Bevy `Image`（超过 `MAX_IMPORTED_TEXTURE_SIDE` 的直接拒绝）。
pub fn load_texture_image(base_dir: &Path, reference: &str) -> Option<Image> {
    let path = resolve_texture_path(base_dir, reference);
    if !path.is_file() {
        return None;
    }
    let img = image::ImageReader::open(&path).ok()?.with_guessed_format().ok()?.decode().ok()?;
    let (w, h) = (img.width(), img.height());
    if w == 0 || h == 0 || w.max(h) > MAX_IMPORTED_TEXTURE_SIDE {
        return None;
    }
    Some(bevy_image_from_rgba(w, h, img.to_rgba8().into_raw()))
}

/// 导入房间后重建实时场景：可视 PBR 网格、`Collider::trimesh` 壳体、兜底地面、玩家 `floor_grid`
/// 与（必要时）玩家安全落点。
///
/// 仅在 `AppMode::Baker` 调度运行；以 `ActiveWorldKind.source` 作为唯一真源：
/// 无论新导入、单位/轴向重标定，还是从 `Renderer` 返回 `Baker` 恢复未烘焙导入房间，都走同一路径。
#[allow(clippy::too_many_arguments)]
pub fn sync_imported_room_scene_system(
    mut commands: Commands,
    mut import: ResMut<RoomImportState>,
    mut player: ResMut<crate::player::PlayerState>,
    mut active_world: ResMut<crate::ActiveWorldKind>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut images: ResMut<Assets<Image>>,
    visuals: Query<Entity, With<RoomShellVisual>>,
    physics: Query<Entity, With<RoomShellPhysics>>,
    mut q_body: Query<
        (Entity, &mut Transform, &mut LinearVelocity),
        With<crate::player::PlayerBody>,
    >,
    mut q_cam: Query<
        &mut Transform,
        (
            With<crate::player::PlayerCamera>,
            Without<crate::player::PlayerBody>,
        ),
    >,
    lights: Query<Entity, With<crate::lighting::RoomShellLight>>,
    mut elem_vis: Query<&mut Visibility, With<crate::acoustic_elements::AcousticElementVisual>>,
) {
    if import.revision == 0 || import.imported.is_none() {
        return;
    }
    if active_world.source == crate::ActiveSceneSource::BakerImported(import.revision) {
        return;
    }
    let switching_from_non_imported =
        !matches!(active_world.source, crate::ActiveSceneSource::BakerImported(_));
    let fresh_room = import.new_room_revision == import.revision;
    rebuild_imported_room_scene(
        &mut commands,
        &mut import,
        &mut player,
        &mut meshes,
        &mut materials,
        &mut images,
        visuals.iter(),
        physics.iter(),
        lights.iter(),
        &mut q_body,
        &mut q_cam,
        fresh_room || switching_from_non_imported,
    );
    for mut v in &mut elem_vis {
        *v = Visibility::Inherited;
    }
    active_world.source = crate::ActiveSceneSource::BakerImported(import.revision);
}

/// 仅生成导入房间的 3D 可视壳体、物理碰撞体、兜底地面、自适应照明并重建 `FloorWalkGrid`
/// （不触碰 `PlayerBody` 实体查询；供 `setup_scene_system` 启动期与 `rebuild_imported_room_scene` 共用）。
pub fn spawn_imported_room_shell_and_grid(
    commands: &mut Commands,
    import: &mut RoomImportState,
    player: &mut crate::player::PlayerState,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
    images: &mut Assets<Image>,
) -> Option<([f64; 3], [f64; 3])> {
    let prebuilt_parts = std::mem::take(&mut import.prebuilt_render_parts);
    let model = import.imported.as_ref()?;

    // 1. 新房间的可视 PBR 网格（贴图优先，缺失则用材质基色）
    let base_dir = model.path.parent().map(Path::to_path_buf);
    let mut texture_cache: HashMap<String, Handle<Image>> = HashMap::new();
    let parts: Vec<ImportedRenderPart> = if prebuilt_parts.is_empty() {
        build_render_parts(model)
    } else {
        prebuilt_parts
    };
    for part in parts {
        let mut mesh = Mesh::new(
            bevy::mesh::PrimitiveTopology::TriangleList,
            bevy::asset::RenderAssetUsages::MAIN_WORLD
                | bevy::asset::RenderAssetUsages::RENDER_WORLD,
        );
        mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, part.positions);
        mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, part.normals);
        mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, part.uvs);
        mesh.insert_indices(bevy::mesh::Indices::U32(part.indices));

        let mut mat = StandardMaterial {
            base_color: Color::srgb(part.base_color[0], part.base_color[1], part.base_color[2]),
            perceptual_roughness: 0.85,
            metallic: 0.0,
            double_sided: true,
            cull_mode: None,
            ..default()
        };
        if let Some(tex_ref) = part.texture_ref.as_ref() {
            if let Some(h) = texture_cache.get(tex_ref) {
                mat.base_color_texture = Some(h.clone());
            } else if let Some(img) = model
                .embedded_textures
                .iter()
                .find(|t| &t.reference == tex_ref)
                .and_then(EmbeddedTexture::to_bevy_image)
            {
                let h = images.add(img);
                mat.base_color_texture = Some(h.clone());
                texture_cache.insert(tex_ref.clone(), h);
            } else if let Some(img) =
                base_dir.as_deref().and_then(|dir| load_texture_image(dir, tex_ref))
            {
                let h = images.add(img);
                mat.base_color_texture = Some(h.clone());
                texture_cache.insert(tex_ref.clone(), h);
            }
        }
        commands.spawn((
            Name::new(format!("ImportedRoom_{}", part.name)),
            RoomShellVisual,
            Mesh3d(meshes.add(mesh)),
            MeshMaterial3d(materials.add(mat)),
        ));
    }

    // 2. 新房间的物理壳体（三角网格碰撞，过滤退化面）+ 兜底地面
    let mut col_verts: Vec<Vec3> = Vec::with_capacity(model.positions.len());
    for p in &model.positions {
        col_verts.push(rart_to_bevy_vec3(*p));
    }
    let mut col_tris: Vec<[u32; 3]> = Vec::with_capacity(model.triangles.len());
    for tri in &model.triangles {
        let (Some(&p0), Some(&p1), Some(&p2)) = (
            model.positions.get(tri[0] as usize),
            model.positions.get(tri[1] as usize),
            model.positions.get(tri[2] as usize),
        ) else {
            continue;
        };
        if tri_area(p0, p1, p2) < DEGENERATE_AREA_M2 {
            continue;
        }
        if (tri[0] as usize) < col_verts.len()
            && (tri[1] as usize) < col_verts.len()
            && (tri[2] as usize) < col_verts.len()
        {
            col_tris.push(*tri);
        }
    }
    let rep = &model.preflight;
    let (lo, hi) = (rep.bbox_min, rep.bbox_max);
    // 3. 按新房间精确包围盒重建内饰灯光
    crate::lighting::spawn_interior_lighting_for_bbox(
        commands,
        lo,
        hi,
        player.pack.lighting.light_intensity_scale,
    );
    if !col_tris.is_empty() {
        commands.spawn((
            Name::new("ImportedRoomCollider"),
            RoomShellPhysics,
            RigidBody::Static,
            Collider::trimesh(col_verts, col_tris.clone()),
            CollisionLayers::new(crate::constraints::GameLayer::RoomShell, LayerMask::ALL),
            Transform::default(),
        ));
    }
    let center_bevy = rart_to_bevy_vec3([
        0.5 * (lo[0] + hi[0]),
        0.5 * (lo[1] + hi[1]),
        0.5 * (lo[2] + hi[2]),
    ]);
    let floor_z = lo[2];
    commands.spawn((
        Name::new("ImportedSafetyFloor"),
        RoomShellPhysics,
        RigidBody::Static,
        Collider::cuboid(400.0, 0.2, 400.0),
        CollisionLayers::new(crate::constraints::GameLayer::RoomShell, LayerMask::ALL),
        Transform::from_xyz(center_bevy.x, floor_z as f32 - 0.15, center_bevy.z),
    ));

    // 4. 重建玩家台阶/障碍 2D 网格（RART 空间）
    if !col_tris.is_empty() {
        let (grid_verts, grid_tris) = floor_grid_buffers(&model.positions, &col_tris);
        player.rebuild_floor_grid(&grid_verts, &grid_tris);
    }

    Some((lo, hi))
}

/// 用 `RoomImportState.imported` 重建 Baker 的 3D 房间壳体、物理碰撞体、自适应照明与 `FloorWalkGrid`。
#[allow(clippy::too_many_arguments)]
pub fn rebuild_imported_room_scene(
    commands: &mut Commands,
    import: &mut RoomImportState,
    player: &mut crate::player::PlayerState,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
    images: &mut Assets<Image>,
    visuals: impl Iterator<Item = Entity>,
    physics: impl Iterator<Item = Entity>,
    lights: impl Iterator<Item = Entity>,
    q_body: &mut Query<
        (Entity, &mut Transform, &mut LinearVelocity),
        With<crate::player::PlayerBody>,
    >,
    q_cam: &mut Query<
        &mut Transform,
        (
            With<crate::player::PlayerCamera>,
            Without<crate::player::PlayerBody>,
        ),
    >,
    force_relocate: bool,
) {
    if import.imported.is_none() {
        return;
    }

    // 1. 清空旧房间的可视、物理与灯光实体
    for e in visuals {
        commands.entity(e).despawn();
    }
    for e in physics {
        commands.entity(e).despawn();
    }
    for e in lights {
        commands.entity(e).despawn();
    }

    // 2. 生成新房间壳体、物理、灯光与 FloorWalkGrid
    let Some((lo, hi)) =
        spawn_imported_room_shell_and_grid(commands, import, player, meshes, materials, images)
    else {
        return;
    };

    // 3. 玩家安全落点
    let margin = 0.5;
    let eye = player.eye_pos_rart;
    let outside = eye[0] < lo[0] - margin
        || eye[0] > hi[0] + margin
        || eye[1] < lo[1] - margin
        || eye[1] > hi[1] + margin
        || eye[2] < lo[2] - 1.5
        || eye[2] > hi[2] + 1.5;
    if force_relocate || outside {
        let place = safe_player_placement(lo, hi, player.eye_standing_m);
        player.seated_idx = None;
        player.nearest_seat = None;
        player.transition = None;
        player.look_drag_active = false;
        player.pending_seat_cmd = None;
        player.seat_just_changed = true;
        player.current_eye_height_m = place.eye_height_m;
        player.eye_pos_rart = place.eye_rart();
        let body_pos = crate::player::PlayerState::body_pos_for_floor_rart(place.floor_rart);
        let cam_local_y = crate::player::PlayerState::local_eye_y_for(place.eye_height_m);
        for (entity, mut tf, mut vel) in q_body.iter_mut() {
            tf.translation = body_pos;
            *vel = LinearVelocity::ZERO;
            // Baker 始终保持创造模式自由飞行（无重力、无物理碰撞阻塞）
            commands
                .entity(entity)
                .insert((RigidBody::Kinematic, GravityScale(0.0)));
        }
        for mut cam_tf in q_cam.iter_mut() {
            cam_tf.translation.y = cam_local_y;
        }
    }
}

/// 玩家在给定房间包围盒内的安全落点（RART 空间，脚底点 + 夹紧后的眼高）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SafePlayerPlacement {
    /// 脚底点（房间中心的地板高度）。
    pub floor_rart: [f64; 3],
    /// 眼高（m）：已按层高夹紧，**严格低于天花板**。
    pub eye_height_m: f32,
}

impl SafePlayerPlacement {
    /// 眼睛的 RART 坐标。
    pub fn eye_rart(&self) -> [f64; 3] {
        [
            self.floor_rart[0],
            self.floor_rart[1],
            self.floor_rart[2] + self.eye_height_m as f64,
        ]
    }
}

/// 计算玩家安全落点：房间水平中心 + 最低点作为地板，眼高按层高夹紧。
///
/// 规则（对 `hole.obj` 这类 2 m 层高的矮房尤其关键）：
/// - `ceiling_safe = height - 0.35`：与天花保留 35 cm 余量；
/// - `eye = min(ceiling_safe, eye_standing_m)`，且不低于 0.65 m（正常站立视角下限）；
/// - 极矮（`height < 1.0 m`）房间退化为层高一半，绝不产生 0 或负眼高。
///
/// 因此 `2×2×2 m` 房间得到 `eye <= 1.65 m < 2.0 m`，相机永远落在壳内。
pub fn safe_player_placement(
    lo: [f64; 3],
    hi: [f64; 3],
    eye_standing_m: f32,
) -> SafePlayerPlacement {
    let center = [
        0.5 * (lo[0] + hi[0]),
        0.5 * (lo[1] + hi[1]),
    ];
    let height = (hi[2] - lo[2]).abs().max(0.1) as f32;
    let ceiling_safe = height - 0.35;
    let upper = ceiling_safe.min(eye_standing_m.max(0.05));
    let eye_height_m = if upper < 0.65 {
        (height * 0.5).clamp(0.05, upper.max(0.05))
    } else {
        upper
    };
    SafePlayerPlacement {
        floor_rart: [center[0], center[1], lo[2]],
        eye_height_m,
    }
}

/// 构造 `FloorWalkGrid::from_raw_mesh` 所需的展平缓冲。
///
/// ⚠️ 必须保持 **RART 空间**（z-up）：`FloorWalkGrid::floor_z_below(x, y, max_z)` 接收 RART 水平坐标并
/// 返回 RART 高度；若误传 Bevy 顶点，水平轴会与高度轴错位，WASD 爬升/净空判定全部失效。
pub fn floor_grid_buffers(
    positions_rart: &[[f64; 3]],
    triangles: &[[u32; 3]],
) -> (Vec<f32>, Vec<u32>) {
    let mut verts: Vec<f32> = Vec::with_capacity(positions_rart.len() * 3);
    for p in positions_rart {
        verts.extend_from_slice(&[p[0] as f32, p[1] as f32, p[2] as f32]);
    }
    let mut tris: Vec<u32> = Vec::with_capacity(triangles.len() * 3);
    for t in triangles {
        tris.extend_from_slice(t);
    }
    (verts, tris)
}


#[cfg(test)]
mod tests {
    use super::*;

    fn cube_vertices() -> (Vec<[f64; 3]>, Vec<[usize; 3]>) {
        let v = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ];
        let t = vec![
            // bottom (outward -Z)
            [0, 2, 1],
            [0, 3, 2],
            // top (+Z)
            [4, 5, 6],
            [4, 6, 7],
            // front (-Y)
            [0, 1, 5],
            [0, 5, 4],
            // back (+Y)
            [3, 7, 6],
            [3, 6, 2],
            // left (-X)
            [0, 4, 7],
            [0, 7, 3],
            // right (+X)
            [1, 2, 6],
            [1, 6, 5],
        ];
        (v, t)
    }

    #[test]
    fn preflight_accepts_watertight_cube_and_reports_volume() {
        let (v, t) = cube_vertices();
        let rep = analyze_mesh_preflight(&v, &t);
        assert!(rep.is_watertight, "立方体应水密: {rep:?}");
        assert!(rep.open_boundary_edges.is_empty());
        assert!(rep.non_manifold_edges.is_empty());
        assert!(rep.degenerate_triangles.is_empty());
        assert!((rep.surface_area_m2 - 6.0).abs() < 1e-9, "{rep:?}");
        assert!((rep.signed_volume_m3 - 1.0).abs() < 1e-9, "{rep:?}");
        assert_eq!(rep.num_triangles, 12);
        assert!(rep.is_clean());
    }

    #[test]
    fn preflight_flags_open_boundary_and_non_manifold_edges() {
        // 去掉顶盖 → 4 条开放边界边
        let (v, t) = cube_vertices();
        let holed: Vec<[usize; 3]> = t.iter().take(10).copied().collect();
        let rep = analyze_mesh_preflight(&v, &holed);
        assert!(!rep.is_watertight);
        assert!(
            rep.open_boundary_edges.len() >= 4,
            "去顶盖立方体应报告 ≥4 条开放边: {}",
            rep.open_boundary_edges.len()
        );

        // T 型接缝：三个三角形共用同一条边 → 非流形
        let v2 = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let t2 = vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]];
        let rep2 = analyze_mesh_preflight(&v2, &t2);
        assert_eq!(rep2.non_manifold_edges.len(), 1, "{rep2:?}");
        assert!(!rep2.is_watertight);
    }

    #[test]
    fn preflight_detects_degenerate_triangles_and_scale_warning() {
        let v = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
        ];
        let t = vec![[0, 1, 2]];
        let rep = analyze_mesh_preflight(&v, &t);
        assert_eq!(rep.degenerate_triangles, vec![0]);

        // 1000 m 尺度 → 提示 mm
        let (mut big_v, big_t) = cube_vertices();
        for p in &mut big_v {
            for c in p.iter_mut() {
                *c *= 1000.0;
            }
        }
        let rep_big = analyze_mesh_preflight(&big_v, &big_t);
        assert!(rep_big.scale_warning.is_some());
        assert_eq!(
            UnitScale::suggested_for_extent(rep_big.extents_m[0]),
            Some(UnitScale::Millimetre)
        );
        // 0.01 m 尺度 → 提示 cm/m
        for p in &mut big_v {
            for c in p.iter_mut() {
                *c = *c / 1000.0 * 0.01;
            }
        }
        let rep_small = analyze_mesh_preflight(&big_v, &big_t);
        assert!(rep_small.scale_warning.is_some());

        let empty = analyze_mesh_preflight(&[], &[]);
        assert!(!empty.is_watertight);
        assert!(empty.scale_warning.is_some());
    }

    #[test]
    fn obj_parser_handles_quads_negative_indices_groups_and_mtl() {
        let src = "\
# test cube-ish
mtllib room.mtl
o Room
v 0 0 0
v 1 0 0
v 1 0 1
v 0 0 1
vt 0 0
vn 0 1 0
usemtl carpet_material
g Floor
f 1/1/1 2/1/1 3/1/1 4/1/1
";
        let doc = parse_obj_str(src, Path::new("."));
        assert_eq!(doc.positions.len(), 4);
        assert_eq!(doc.triangles.len(), 2, "四边形应被扇形成 2 个三角形");
        assert_eq!(doc.groups.len(), 2, "o + g 各生成一个分组");
        assert_eq!(doc.groups[1].name, "Floor");
        assert_eq!(doc.groups[1].triangles.len(), 2);
        assert_eq!(doc.mtllib, vec!["room.mtl".to_string()]);
        assert_eq!(doc.materials.len(), 1);
        assert_eq!(doc.materials[0].name, "carpet_material");
        assert_eq!(doc.materials[0].acoustic_preset, "Carpet");

        // 负数索引
        let neg = parse_obj_str("v 0 0 0\nv 1 0 0\nv 0 1 0\nf -3 -2 -1\n", Path::new("."));
        assert_eq!(neg.triangles, vec![[0, 1, 2]]);
    }

    /// P0 回归：无 `g`/`o`、仅有 `usemtl` 的 OBJ → 每个 `usemtl` 块是一个隐式 L1 分组
    /// （组名 = 材质名，后续同块面复用该组；不再每面新建 "default" 组）。
    #[test]
    fn obj_usemtl_only_blocks_become_implicit_material_groups() {
        let verts = "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\n";
        // A(2 faces) → B(1 face)：2 组 A/B，计数 2/1，逐三角形材质 [A, A, B]。
        let src = format!("{verts}usemtl A\nf 1 2 3\nf 1 2 4\nusemtl B\nf 1 3 4\n");
        let doc = parse_obj_str(&src, Path::new("."));
        assert_eq!(doc.groups.len(), 2, "应按 usemtl 块生成 2 组: {:?}", doc.groups);
        assert_eq!(doc.groups[0].name, "A");
        assert_eq!(doc.groups[0].material, Some(0));
        assert_eq!(doc.groups[0].triangles, vec![0, 1], "A 块 2 个面");
        assert_eq!(doc.groups[1].name, "B");
        assert_eq!(doc.groups[1].material, Some(1));
        assert_eq!(doc.groups[1].triangles, vec![2], "B 块 1 个面");
        assert_eq!(doc.materials.iter().map(|m| m.name.as_str()).collect::<Vec<_>>(), vec!["A", "B"]);
        assert_eq!(doc.triangles, vec![[0, 1, 2], [0, 1, 3], [0, 2, 3]]);
        // 逐三角形材质（与 tri_material_ids 同源）：tri 0,1 → A(0)，tri 2 → B(1)。
        let mut ids: Vec<Option<usize>> = vec![None; doc.triangles.len()];
        for g in &doc.groups {
            for &t in &g.triangles {
                ids[t as usize] = g.material;
            }
        }
        assert_eq!(ids, vec![Some(0), Some(0), Some(1)]);

        // 单一 usemtl 的 3 个面 → 只生成 1 组（不是 3 组）。
        let single = format!("{verts}usemtl Wood\nf 1 2 3\nf 1 2 4\nf 1 3 4\n");
        let doc_single = parse_obj_str(&single, Path::new("."));
        assert_eq!(doc_single.groups.len(), 1, "单一 usemtl 的 3 个面应复用同一组: {:?}", doc_single.groups);
        assert_eq!(doc_single.groups[0].name, "Wood");
        assert_eq!(doc_single.groups[0].material, Some(0));
        assert_eq!(doc_single.groups[0].triangles, vec![0, 1, 2]);

        // 同一材质重复 usemtl → 每个 usemtl 语句另起一个同名块（选择「按块」而非合并）：
        // A(2) → B(1) → A(1)：3 组，名称 A/B/A，计数 2/1/1；材质表仍只有 A、B 两项。
        let repeated = format!("{verts}usemtl A\nf 1 2 3\nf 1 2 4\nusemtl B\nf 1 3 4\nusemtl A\nf 1 2 4\n");
        let doc_rep = parse_obj_str(&repeated, Path::new("."));
        assert_eq!(doc_rep.groups.iter().map(|g| g.name.as_str()).collect::<Vec<_>>(), vec!["A", "B", "A"]);
        assert_eq!(doc_rep.groups.iter().map(|g| g.triangles.len()).collect::<Vec<_>>(), vec![2, 1, 1]);
        assert_eq!(doc_rep.groups.iter().map(|g| g.material).collect::<Vec<_>>(), vec![Some(0), Some(1), Some(0)]);
        assert_eq!(doc_rep.materials.len(), 2, "重复 usemtl 同材质应复用材质表项");

        // 既无 usemtl 也无 g/o → 所有面归入单个 "default" 组（旧实现每面一组）。
        let plain = format!("{verts}f 1 2 3\nf 1 2 4\nf 1 3 4\n");
        let doc_plain = parse_obj_str(&plain, Path::new("."));
        assert_eq!(doc_plain.groups.len(), 1, "无 g/o 无 usemtl 的面应归入单个 default 组: {:?}", doc_plain.groups);
        assert_eq!(doc_plain.groups[0].name, "default");
        assert_eq!(doc_plain.groups[0].material, None);
        assert_eq!(doc_plain.groups[0].triangles, vec![0, 1, 2]);
        assert!(doc_plain.materials.is_empty());
    }

    /// 回归：显式 `g`/`o` 出现后仍按 `g`/`o` 分组；`usemtl` 只更新 `cur_material`，
    /// 不把同一 `g` 组内的面拆到新组。
    #[test]
    fn obj_explicit_groups_keep_g_o_semantics_with_usemtl() {
        let verts = "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\n";
        // usemtl 先于 g：WallA 取 PaintA；WallA 中途 usemtl PaintB 只更新 cur_material，
        // 第二个面仍留在 WallA（组材质保持 PaintA）；g WallB 另起组并取当时材质 PaintC。
        let src = format!(
            "{verts}usemtl PaintA\ng WallA\nf 1 2 3\nusemtl PaintB\nf 1 2 4\nusemtl PaintC\ng WallB\nf 1 3 4\n"
        );
        let doc = parse_obj_str(&src, Path::new("."));
        assert_eq!(doc.groups.len(), 2, "显式 g 模式下 usemtl 不得新建分组: {:?}", doc.groups);
        assert_eq!(doc.groups[0].name, "WallA");
        assert_eq!(doc.groups[0].triangles, vec![0, 1], "usemtl PaintB 后的面仍在 WallA");
        assert_eq!(doc.groups[0].material, Some(0), "WallA 的组材质为创建时的 PaintA");
        assert_eq!(doc.groups[1].name, "WallB");
        assert_eq!(doc.groups[1].triangles, vec![2]);
        assert_eq!(doc.groups[1].material, Some(2), "WallB 的组材质为创建时的 PaintC");
        assert_eq!(
            doc.materials.iter().map(|m| m.name.as_str()).collect::<Vec<_>>(),
            vec!["PaintA", "PaintB", "PaintC"]
        );
        // 逐面原始材质仍跟随各面处的 usemtl。
        assert_eq!(doc.tri_material, vec![Some(0), Some(1), Some(2)]);

        // `o`/`g` 混用（既有语义）：o 与 g 各建一组，面归最近声明的组。
        let src2 = format!("{verts}o Room\nusemtl Carpet\ng Floor\nf 1 2 3\nf 1 2 4\n");
        let doc2 = parse_obj_str(&src2, Path::new("."));
        assert_eq!(doc2.groups.iter().map(|g| g.name.as_str()).collect::<Vec<_>>(), vec!["Room", "Floor"]);
        assert_eq!(doc2.groups[0].triangles.len(), 0);
        assert_eq!(doc2.groups[1].triangles, vec![0, 1]);
        assert_eq!(doc2.groups[1].material, Some(0));
    }

    fn obj_test_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("rart_ar_obj_{}_{}", std::process::id(), tag));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// M1 回归：`o EmptyObj` + `g Wall` + `usemtl A` + 2 faces —— 零面幻影 `o` 组必须被清理：
    /// 仅 1 个 `Wall` 组（带材质 A），L1 列表/报告不再出现 EmptyObj，导出令牌从 Patch_0 起（无空洞）。
    #[test]
    fn obj_import_prunes_phantom_o_group_and_keeps_wall_material() {
        let dir = obj_test_dir("phantom");
        let path = dir.join("phantom.obj");
        std::fs::write(
            &path,
            "v 0 0 0\nv 1 0 0\nv 0 1 0\no EmptyObj\ng Wall\nusemtl A\nf 1 2 3\nf 1 3 2\n",
        )
        .unwrap();
        let model =
            import_model(&path, ImportTransform::new(UnitScale::Metre, SourceUpAxis::ZUp)).unwrap();
        assert_eq!(model.triangles.len(), 2);
        assert_eq!(model.groups.len(), 1, "o EmptyObj 是零面幻影组，必须被清理: {:?}", model.groups);
        assert_eq!(model.groups[0].name, "Wall");
        assert_eq!(model.groups[0].triangles, vec![0, 1]);
        assert_eq!(model.groups[0].material, Some(0));
        assert_eq!(model.materials.len(), 1);
        assert_eq!(model.materials[0].name, "A");
        let stats = model.face_group_stats();
        assert_eq!(stats.iter().map(|g| g.name.as_str()).collect::<Vec<_>>(), vec!["Wall"]);
        assert_eq!(stats[0].triangles, vec![0, 1]);
        assert!(stats[0].area_m2 > 0.0);
        // 导出的 raves 令牌不再有 Patch 序号空洞：首个真实组即 Patch_0_Mat_Wall。
        let out = dir.join("room.obj");
        let groups: Vec<(String, Vec<u32>)> = model
            .groups
            .iter()
            .map(|g| (g.name.clone(), g.triangles.clone()))
            .collect();
        write_obj_file(&out, "rart_room", &model.positions, &model.triangles_usize(), &groups)
            .unwrap();
        let exported = std::fs::read_to_string(&out).unwrap();
        assert!(exported.contains("g Wall\n"), "{exported}");
        assert!(
            exported.contains("usemtl Patch_0_Mat_Wall\n"),
            "首个真实分组的令牌应为 Patch_0（无幻影组占位）:\n{exported}"
        );
        assert!(!exported.contains("EmptyObj"), "幻影组不得出现在导出 OBJ:\n{exported}");
        assert!(!exported.contains("Patch_1_"), "不得因幻影组产生 Patch_1 空洞:\n{exported}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// M1 回归：常见导出器模式 `o Cube` + `g Cube`（两行都建组，只有 g 组收到面）→ 仅 1 个 `Cube` 组，
    /// 材质取组内首面材质 A；材质表保留 A、B；导出令牌 `Patch_0_Mat_Cube`。
    #[test]
    fn obj_import_merges_object_and_group_with_same_name_into_one_group() {
        let dir = obj_test_dir("same_name");
        let path = dir.join("cube.obj");
        std::fs::write(
            &path,
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\no Cube\ng Cube\nusemtl A\nf 1 2 3\nusemtl B\nf 1 2 4\n",
        )
        .unwrap();
        let model =
            import_model(&path, ImportTransform::new(UnitScale::Metre, SourceUpAxis::ZUp)).unwrap();
        assert_eq!(model.triangles.len(), 2);
        assert_eq!(
            model.groups.len(),
            1,
            "o Cube + g Cube 只应保留有面的 1 个 Cube 组: {:?}",
            model.groups
        );
        assert_eq!(model.groups[0].name, "Cube");
        assert_eq!(model.groups[0].triangles, vec![0, 1]);
        assert_eq!(model.groups[0].material, Some(0), "显式 g 组取首面时的材质 A");
        assert_eq!(model.materials.len(), 2, "材质表仍包含 A、B");
        assert_eq!(model.face_group_stats().len(), 1);
        let out = dir.join("room.obj");
        let groups: Vec<(String, Vec<u32>)> = model
            .groups
            .iter()
            .map(|g| (g.name.clone(), g.triangles.clone()))
            .collect();
        write_obj_file(&out, "rart_room", &model.positions, &model.triangles_usize(), &groups)
            .unwrap();
        let exported = std::fs::read_to_string(&out).unwrap();
        assert!(
            exported.contains("usemtl Patch_0_Mat_Cube\n"),
            "首个真实令牌应为 Patch_0_Mat_Cube:\n{exported}"
        );
        assert_eq!(exported.matches("usemtl ").count(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// M1 回归：OBJ 分支必须与 glTF 共享后处理一致 —— 贴图缺失告警并入 `warnings`、
    /// `fallback_color` 非有限值消毒；同时验证共享 helper 本身。
    #[test]
    fn obj_import_applies_texture_fallback_warnings_and_sanitizes_fallback_color() {
        // fallback_color 消毒 helper：非有限值 → 默认回退色，有限值保持不变。
        let mut mats = vec![ImportMaterial::new("X"), ImportMaterial::new("Y")];
        mats[0].fallback_color = [f32::NAN, 0.5, f32::INFINITY];
        mats[1].fallback_color = [0.1, 0.2, 0.3];
        sanitize_fallback_colors(&mut mats);
        assert_eq!(mats[0].fallback_color, [0.72, 0.72, 0.70]);
        assert_eq!(mats[1].fallback_color, [0.1, 0.2, 0.3]);

        // OBJ + MTL 引用缺失贴图：告警并入 model.warnings（修复前 OBJ 提前 return 会丢掉该告警）。
        let dir = obj_test_dir("tex_warn");
        std::fs::write(
            dir.join("bad.mtl"),
            "newmtl WallA\nKd 0.5 0.5 0.5\nmap_Kd missing_albedo.png\n",
        )
        .unwrap();
        let path = dir.join("bad.obj");
        std::fs::write(
            &path,
            "mtllib bad.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\no EmptyObj\ng Wall\nusemtl WallA\nf 1 2 3\nf 1 3 2\n",
        )
        .unwrap();
        let model =
            import_model(&path, ImportTransform::new(UnitScale::Metre, SourceUpAxis::ZUp)).unwrap();
        assert_eq!(model.groups.len(), 1);
        assert_eq!(model.groups[0].name, "Wall");
        assert_eq!(model.materials.len(), 1);
        assert_eq!(model.materials[0].name, "WallA");
        assert_eq!(model.materials[0].base_color_texture.as_deref(), Some("missing_albedo.png"));
        assert!(model.materials[0].fallback_color.iter().all(|c| c.is_finite()));
        assert_eq!(model.textures.len(), 1);
        assert!(!model.textures[0].decoded && !model.textures[0].exists);
        assert!(
            model
                .warnings
                .iter()
                .any(|w| w.contains("贴图缺失") && w.contains("missing_albedo.png")),
            "OBJ 分支必须把贴图回退告警并入 warnings: {:?}",
            model.warnings
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mtl_parser_extracts_pbr_factors_and_textures() {
        let mtl = "\
newmtl wood_slats
Kd 0.42 0.30 0.18
Ks 0.10 0.10 0.10
Ns 250
d 0.9
map_Kd textures/oak.png
map_Bump textures/oak_n.png
newmtl glass_wall
Kd 0.9 0.95 0.98
Tr 0.4
map_Kd textures/glass.png
";
        let mats = parse_mtl_str(mtl);
        assert_eq!(mats.len(), 2);
        assert_eq!(mats[0].name, "wood_slats");
        assert!((mats[0].diffuse[0] - 0.42).abs() < 1e-6);
        assert!((mats[0].roughness - 0.75).abs() < 1e-6);
        assert_eq!(mats[0].base_color_texture.as_deref(), Some("textures/oak.png"));
        assert_eq!(mats[0].normal_texture.as_deref(), Some("textures/oak_n.png"));
        assert!((mats[1].alpha - 0.6).abs() < 1e-6);
        assert_eq!(mats[1].acoustic_preset, "Glass");
    }

    #[test]
    fn texture_validation_missing_file_falls_back_gracefully() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("rooms/cr4_auditorium");
        let missing = validate_texture(&dir, "textures/definitely_not_here.png");
        assert!(!missing.exists);
        assert!(!missing.decoded);
        assert!(missing.warning.is_some());
        assert!(missing.status_label(false).contains("fallback"));
        // 真实存在的 CC0 贴图应成功解码
        let existing = validate_texture(&dir, "assets/textures/walnut_veneer_albedo.png");
        if existing.exists {
            assert!(existing.decoded, "{existing:?}");
            assert!(existing.width > 0 && existing.height > 0);
        }
    }

    #[test]
    fn transform_maps_y_up_to_rart_z_up_and_roundtrips() {
        let t = ImportTransform::new(UnitScale::Metre, SourceUpAxis::YUp);
        // glTF +Y 上 → RART +Z 上
        let up = t.apply([0.0, 1.0, 0.0]);
        assert!((up[2] - 1.0).abs() < 1e-12, "{up:?}");
        // glTF -Z 前 → RART +X 前
        let front = t.apply([0.0, 0.0, -1.0]);
        assert!((front[0] - 1.0).abs() < 1e-12, "{front:?}");
        // 往返
        let p = [1.5, -2.25, 0.75];
        let back = t.invert(t.apply(p));
        for i in 0..3 {
            assert!((back[i] - p[i]).abs() < 1e-12, "{back:?} vs {p:?}");
        }
        // 单位缩放
        let cm = ImportTransform::new(UnitScale::Centimetre, SourceUpAxis::ZUp);
        assert!((cm.apply([100.0, 0.0, 0.0])[0] - 1.0).abs() < 1e-12);
        let mm = ImportTransform::new(UnitScale::Millimetre, SourceUpAxis::ZUp);
        assert!((mm.apply([250.0, 0.0, 0.0])[0] - 0.25).abs() < 1e-12);
    }

    #[test]
    fn imported_model_retransform_rescales_without_reparsing() {
        let (v, t) = cube_vertices();
        let mut model = ImportedModel {
            path: PathBuf::from("mem.obj"),
            format: ModelFormat::Obj,
            name: "cube".into(),
            positions: v.clone(),
            triangles: t.iter().map(|a| [a[0] as u32, a[1] as u32, a[2] as u32]).collect(),
            groups: vec![ImportGroup {
                name: "Floor".into(),
                material: Some(0),
                triangles: (0..12).collect(),
            }],
            materials: vec![ImportMaterial::new("Floor")],
            textures: Vec::new(),
            embedded_textures: Vec::new(),
            preflight: analyze_mesh_preflight(&v, &t),
            warnings: Vec::new(),
            transform: ImportTransform::new(UnitScale::Metre, SourceUpAxis::ZUp),
        };
        let stats = model.group_stats();
        assert_eq!(stats.len(), 1);
        assert_eq!(stats[0].1, 12);
        assert!((stats[0].2 - 6.0).abs() < 1e-9);
        assert_eq!(model.tri_material_ids()[0], Some(0));

        let changed =
            model.retransform(ImportTransform::new(UnitScale::Centimetre, SourceUpAxis::ZUp));
        assert!(changed, "单位变化必须报告几何已变（触发场景重建）");
        assert!((model.preflight.extents_m[0] - 0.01).abs() < 1e-9, "{:?}", model.preflight.extents_m);
        assert!(model.preflight.scale_warning.is_some());
        // 同一变换重复应用 → 不重复重建
        assert!(!model.retransform(ImportTransform::new(UnitScale::Centimetre, SourceUpAxis::ZUp)));
    }

    #[test]
    fn write_obj_roundtrips_through_parser() {
        let (v, t) = cube_vertices();
        let dir = std::env::temp_dir().join("rart_ar_p3c_obj");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("cube_export.obj");
        write_obj_file(&path, "cube", &v, &t, &[("Floor Carpet".into(), (0..6).collect())]).unwrap();
        let src = std::fs::read_to_string(&path).unwrap();
        let doc = parse_obj_str(&src, &dir);
        assert_eq!(doc.positions.len(), 8);
        assert_eq!(doc.triangles.len(), 12);
        // raves patch 命名约定：Patch_<k>_Mat_<name>
        assert!(src.contains("usemtl Patch_0_Mat_Floor_Carpet"), "{src}");
        assert!(src.contains("usemtl Patch_1_Mat_default"), "{src}");
        assert_eq!(raves_material_token("Wood Slats", 3), "Patch_3_Mat_Wood_Slats");
        assert_eq!(raves_material_token("", 0), "Patch_0_Mat_default");
        assert!(doc.materials.iter().any(|m| m.name == "Patch_0_Mat_Floor_Carpet"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Interop H1 回归：多分组交错时，OBJ 第 `t` 个 `f` 行必须严格等于顶点索引表的第 `t` 个三角形，
    /// 从而 `--face-materials` 的逐三角形索引与 OBJ 面序号 1:1 对齐（绝不因分组排序而错位）。
    #[test]
    fn write_obj_keeps_canonical_face_order_across_interleaved_groups() {
        // 6 个三角形，两组交错：A = {0,2,4}，B = {1,3,5}
        let verts = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
        ];
        let tris: Vec<[usize; 3]> = vec![
            [0, 1, 2],
            [0, 2, 3],
            [1, 4, 2],
            [0, 3, 5],
            [2, 4, 6],
            [1, 5, 3],
        ];
        let groups = vec![
            ("Wood Slats".to_string(), vec![0u32, 2, 4]),
            ("Carpet".to_string(), vec![1u32, 3, 5]),
        ];
        let dir = std::env::temp_dir().join("rart_ar_p3c_obj_order");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("multi_group.obj");
        write_obj_file(&path, "multi", &verts, &tris, &groups).unwrap();
        let src = std::fs::read_to_string(&path).unwrap();

        // 1) 面顺序必须与顶点索引表严格一致（1-based → 0-based）
        let faces: Vec<[usize; 3]> = src
            .lines()
            .filter_map(|l| l.strip_prefix("f "))
            .map(|rest| {
                let idx: Vec<usize> = rest
                    .split_whitespace()
                    .map(|t| t.parse::<usize>().unwrap() - 1)
                    .collect();
                [idx[0], idx[1], idx[2]]
            })
            .collect();
        assert_eq!(faces.len(), tris.len(), "面数必须与三角形数一致");
        for (t, (got, want)) in faces.iter().zip(tris.iter()).enumerate() {
            assert_eq!(got, want, "OBJ 第 {t} 个 f 行必须等于 triangles[{t}]");
        }

        // 2) 交错分组 → usemtl 在每个边界切换（6 个三角形、两组交错 = 6 次切换）
        let usemtl: Vec<&str> = src
            .lines()
            .filter_map(|l| l.strip_prefix("usemtl "))
            .collect();
        assert_eq!(usemtl.len(), 6, "交错分组应每次切换 usemtl: {usemtl:?}");
        assert_eq!(usemtl[0], "Patch_0_Mat_Wood_Slats");
        assert_eq!(usemtl[1], "Patch_1_Mat_Carpet");
        // 组令牌在整个文件内保持稳定（不会因重复出现而分配新 patch 号）
        assert_eq!(usemtl[2], "Patch_0_Mat_Wood_Slats");
        assert_eq!(usemtl[5], "Patch_1_Mat_Carpet");

        // 3) 重新解析出的三角形顺序与原作者索引 1:1（面材质覆写索引可直接使用）
        let doc = parse_obj_str(&src, &dir);
        assert_eq!(doc.triangles.len(), tris.len());
        for (t, (got, want)) in doc.triangles.iter().zip(tris.iter()).enumerate() {
            assert_eq!(
                [got[0] as usize, got[1] as usize, got[2] as usize],
                *want,
                "重新解析后第 {t} 个三角形错位"
            );
        }

        // 4) 令牌/分组映射本身：未归组三角形回落 `default`
        let (names, tokens) = obj_group_tokens(4, &[("Carpet".into(), vec![1u32])]);
        assert_eq!(names[1], "Carpet");
        assert_eq!(names[3], "default");
        assert_eq!(tokens[1], "Patch_0_Mat_Carpet");
        assert_eq!(tokens[3], "Patch_1_Mat_default");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn gltf_loader_rejects_unsupported_extension() {
        let err = import_model(Path::new("nope.stl"), ImportTransform::default());
        assert!(err.is_err());
        let err2 = import_model(Path::new("nope.glb"), ImportTransform::default());
        assert!(err2.is_err());
        assert!(ModelFormat::from_path(Path::new("a.GLB")) == Some(ModelFormat::Glb));
        assert!(ModelFormat::from_path(Path::new("a.obj")) == Some(ModelFormat::Obj));
    }

    // ─────────────── glTF 场景图 / 实例化 / 内嵌贴图测试夹具与用例 ───────────────

    /// 最小 glTF 2.0 夹具：累积 BIN 字节 / bufferView / accessor / mesh / material / node，
    /// 可写出为 `.gltf` + 外链 `.bin`，或单文件 GLB（JSON 块 + BIN 块）。
    #[derive(Default)]
    struct GltfFixture {
        bin: Vec<u8>,
        views: Vec<serde_json::Value>,
        accessors: Vec<serde_json::Value>,
        meshes: Vec<serde_json::Value>,
        materials: Vec<serde_json::Value>,
        nodes: Vec<serde_json::Value>,
        textures: Vec<serde_json::Value>,
        images: Vec<serde_json::Value>,
    }

    impl GltfFixture {
        fn push_view(&mut self, bytes: &[u8], target: Option<u32>) -> usize {
            while self.bin.len() % 4 != 0 {
                self.bin.push(0);
            }
            let offset = self.bin.len();
            self.bin.extend_from_slice(bytes);
            let mut view = serde_json::json!({
                "buffer": 0,
                "byteOffset": offset,
                "byteLength": bytes.len(),
            });
            if let Some(t) = target {
                view["target"] = serde_json::json!(t);
            }
            self.views.push(view);
            self.views.len() - 1
        }

        fn add_positions(&mut self, pts: &[[f32; 3]]) -> usize {
            let mut bytes = Vec::with_capacity(pts.len() * 12);
            for p in pts {
                for c in p {
                    bytes.extend_from_slice(&c.to_le_bytes());
                }
            }
            let view = self.push_view(&bytes, Some(34962));
            let mut min = [f32::INFINITY; 3];
            let mut max = [f32::NEG_INFINITY; 3];
            for p in pts {
                for i in 0..3 {
                    min[i] = min[i].min(p[i]);
                    max[i] = max[i].max(p[i]);
                }
            }
            self.accessors.push(serde_json::json!({
                "bufferView": view,
                "componentType": 5126,
                "count": pts.len(),
                "type": "VEC3",
                "min": min,
                "max": max,
            }));
            self.accessors.len() - 1
        }

        fn add_indices(&mut self, idx: &[u16]) -> usize {
            let mut bytes = Vec::with_capacity(idx.len() * 2);
            for i in idx {
                bytes.extend_from_slice(&i.to_le_bytes());
            }
            let view = self.push_view(&bytes, Some(34963));
            self.accessors.push(serde_json::json!({
                "bufferView": view,
                "componentType": 5123,
                "count": idx.len(),
                "type": "SCALAR",
            }));
            self.accessors.len() - 1
        }

        /// 追加一个 primitive（POSITION + 可选索引 / 材质 / 拓扑 mode；mode 缺省 = 4 TRIANGLES）。
        fn add_primitive(
            &mut self,
            positions: &[[f32; 3]],
            indices: Option<&[u16]>,
            material: Option<usize>,
            mode: Option<u32>,
        ) -> serde_json::Value {
            let pos_accessor = self.add_positions(positions);
            let mut prim = serde_json::json!({ "attributes": { "POSITION": pos_accessor } });
            if let Some(idx) = indices {
                prim["indices"] = serde_json::json!(self.add_indices(idx));
            }
            if let Some(m) = material {
                prim["material"] = serde_json::json!(m);
            }
            if let Some(mode) = mode {
                prim["mode"] = serde_json::json!(mode);
            }
            prim
        }

        fn add_mesh(&mut self, name: &str, primitives: Vec<serde_json::Value>) -> usize {
            self.meshes.push(serde_json::json!({ "name": name, "primitives": primitives }));
            self.meshes.len() - 1
        }

        /// 单 primitive 网格的便捷写法（避免 `fx.add_mesh(.., vec![fx.add_primitive(..)])` 双重可变借用）。
        fn add_single_mesh(
            &mut self,
            name: &str,
            positions: &[[f32; 3]],
            indices: Option<&[u16]>,
            material: Option<usize>,
            mode: Option<u32>,
        ) -> usize {
            let prim = self.add_primitive(positions, indices, material, mode);
            self.add_mesh(name, vec![prim])
        }

        fn add_material(&mut self, name: &str, base_color: [f32; 4]) -> usize {
            self.materials.push(serde_json::json!({
                "name": name,
                "pbrMetallicRoughness": {
                    "baseColorFactor": base_color,
                    "metallicFactor": 0.25,
                    "roughnessFactor": 0.5,
                },
            }));
            self.materials.len() - 1
        }

        fn add_node(&mut self, node: serde_json::Value) -> usize {
            self.nodes.push(node);
            self.nodes.len() - 1
        }

        fn document(&self, scenes: serde_json::Value, scene: Option<usize>) -> serde_json::Value {
            let mut json = serde_json::json!({
                "asset": { "version": "2.0" },
                "scenes": scenes,
                "nodes": self.nodes,
                "meshes": self.meshes,
                "accessors": self.accessors,
                "bufferViews": self.views,
            });
            if let Some(s) = scene {
                json["scene"] = serde_json::json!(s);
            }
            if !self.materials.is_empty() {
                json["materials"] = serde_json::json!(self.materials);
            }
            if !self.textures.is_empty() {
                json["textures"] = serde_json::json!(self.textures);
            }
            if !self.images.is_empty() {
                json["images"] = serde_json::json!(self.images);
            }
            json
        }

        /// 写成 `.gltf` + 同目录外链 `.bin`。
        fn write_gltf(
            &self,
            tag: &str,
            scenes: serde_json::Value,
            scene: Option<usize>,
        ) -> PathBuf {
            let dir = test_gltf_dir(tag);
            let bin_name = format!("{tag}.bin");
            std::fs::write(dir.join(&bin_name), &self.bin).unwrap();
            let mut json = self.document(scenes, scene);
            json["buffers"] =
                serde_json::json!([{ "uri": bin_name, "byteLength": self.bin.len() }]);
            let path = dir.join(format!("{tag}.gltf"));
            std::fs::write(&path, serde_json::to_vec(&json).unwrap()).unwrap();
            path
        }

        /// 写成单文件 GLB（JSON 块 + BIN 块；buffer 无 uri，图像可放在 bufferView 中）。
        fn write_glb(
            &self,
            tag: &str,
            scenes: serde_json::Value,
            scene: Option<usize>,
        ) -> PathBuf {
            let dir = test_gltf_dir(tag);
            let mut json = self.document(scenes, scene);
            let mut bin = self.bin.clone();
            while bin.len() % 4 != 0 {
                bin.push(0);
            }
            json["buffers"] = serde_json::json!([{ "byteLength": bin.len() }]);
            let mut json_bytes = serde_json::to_vec(&json).unwrap();
            while json_bytes.len() % 4 != 0 {
                json_bytes.push(b' ');
            }
            let total = 12 + 8 + json_bytes.len() + 8 + bin.len();
            let mut glb = Vec::with_capacity(total);
            glb.extend_from_slice(b"glTF");
            glb.extend_from_slice(&2u32.to_le_bytes());
            glb.extend_from_slice(&(total as u32).to_le_bytes());
            glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
            glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes()); // "JSON"
            glb.extend_from_slice(&json_bytes);
            glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
            glb.extend_from_slice(&0x004E_4942u32.to_le_bytes()); // "BIN\0"
            glb.extend_from_slice(&bin);
            let path = dir.join(format!("{tag}.glb"));
            std::fs::write(&path, glb).unwrap();
            path
        }
    }

    fn test_gltf_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("rart_ar_gltf_{}_{}", std::process::id(), tag));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn assert_pos_close(got: [f64; 3], want: [f64; 3], tol: f64, what: &str) {
        for i in 0..3 {
            assert!(
                (got[i] - want[i]).abs() <= tol,
                "{what}: 分量 {i} 期望 {:.6} 实际 {:.6}（got {got:?}, want {want:?}）",
                want[i],
                got[i]
            );
        }
    }

    fn png_rgba_sized(width: u32, height: u32, pixel: [u8; 4]) -> Vec<u8> {
        let img = image::RgbaImage::from_pixel(width, height, image::Rgba(pixel));
        let mut bytes = Vec::new();
        image::DynamicImage::ImageRgba8(img)
            .write_to(&mut std::io::Cursor::new(&mut bytes), image::ImageFormat::Png)
            .unwrap();
        bytes
    }

    fn tiny_png_rgba(pixel: [u8; 4]) -> Vec<u8> {
        png_rgba_sized(2, 2, pixel)
    }

    /// 最小 Base64 编码器（仅测试用：为 `.gltf` 的 `data:` URI 生成 base64 PNG）。
    fn base64_encode(bytes: &[u8]) -> String {
        const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::with_capacity((bytes.len() + 2) / 3 * 4);
        for chunk in bytes.chunks(3) {
            let b = [chunk[0], *chunk.get(1).unwrap_or(&0), *chunk.get(2).unwrap_or(&0)];
            let n = ((b[0] as u32) << 16) | ((b[1] as u32) << 8) | b[2] as u32;
            out.push(TABLE[((n >> 18) & 63) as usize] as char);
            out.push(TABLE[((n >> 12) & 63) as usize] as char);
            out.push(if chunk.len() > 1 {
                TABLE[((n >> 6) & 63) as usize] as char
            } else {
                '='
            });
            out.push(if chunk.len() > 2 {
                TABLE[(n & 63) as usize] as char
            } else {
                '='
            });
        }
        out
    }

    /// P0：节点 TRS（translation + rotation 四元数 [x,y,z,w] + scale）按 `T * R * S` 烘焙到顶点。
    #[test]
    fn gltf_node_trs_transform_bakes_rotation_translation_scale() {
        let mut fx = GltfFixture::default();
        let tri: [[f32; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let mesh = fx.add_single_mesh("Tri", &tri, Some(&[0, 1, 2]), None, None);
        let s = std::f32::consts::FRAC_1_SQRT_2;
        // T = [10, 20, 30]；R = 绕 +Y 轴 90°（四元数 [x,y,z,w] = [0, s, 0, s]）；S = [2, 3, 4]。
        let node = fx.add_node(serde_json::json!({
            "name": "TriNode",
            "mesh": mesh,
            "translation": [10.0, 20.0, 30.0],
            "rotation": [0.0, s, 0.0, s],
            "scale": [2.0, 3.0, 4.0],
        }));
        let path = fx.write_gltf("trs", serde_json::json!([{ "nodes": [node] }]), Some(0));
        let doc = load_gltf_document(&path).unwrap();
        assert_eq!(doc.positions.len(), 3);
        assert_eq!(doc.triangles, vec![[0, 1, 2]], "det > 0 不翻转绕序");
        // T * R * S：先缩放，再绕 +Y 轴 90°（(x,y,z) → (z, y, -x)），最后平移。
        assert_pos_close(doc.positions[0], [10.0, 20.0, 28.0], 1e-4, "p0");
        assert_pos_close(doc.positions[1], [10.0, 23.0, 30.0], 1e-4, "p1");
        assert_pos_close(doc.positions[2], [14.0, 20.0, 30.0], 1e-4, "p2");
        assert_eq!(doc.groups.len(), 1);
        assert_eq!(doc.groups[0].name, "TriNode/Tri");
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    /// P0：`node.matrix` 按 glTF 列主序读取（`matrix[col][row]`），不能转置。
    #[test]
    fn gltf_matrix_node_is_read_column_major() {
        let mut fx = GltfFixture::default();
        let tri: [[f32; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let mesh = fx.add_single_mesh("M", &tri, Some(&[0, 1, 2]), None, None);
        // 列主序：绕 +Z 轴 90°（(x,y,z) → (-y, x, z)）再平移 (5, 0, 0)。
        #[rustfmt::skip]
        let matrix = [
            0.0, 1.0, 0.0, 0.0,   // column 0 = (0, 1, 0)
            -1.0, 0.0, 0.0, 0.0,  // column 1 = (-1, 0, 0)
            0.0, 0.0, 1.0, 0.0,   // column 2 = (0, 0, 1)
            5.0, 0.0, 0.0, 1.0,   // column 3 = translation (5, 0, 0)
        ];
        let node = fx.add_node(serde_json::json!({ "name": "MNode", "mesh": mesh, "matrix": matrix }));
        let path = fx.write_gltf("matrix", serde_json::json!([{ "nodes": [node] }]), Some(0));
        let doc = load_gltf_document(&path).unwrap();
        assert_pos_close(doc.positions[0], [5.0, 1.0, 0.0], 1e-5, "p0");
        assert_pos_close(doc.positions[1], [4.0, 0.0, 0.0], 1e-5, "p1");
        assert_pos_close(doc.positions[2], [5.0, 0.0, 1.0], 1e-5, "p2");
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    /// P0：父子层级 → `world_child = world_parent * local_child`（父旋转/平移作用于子节点）。
    #[test]
    fn gltf_nested_parent_child_hierarchy_composes_world_matrices() {
        let mut fx = GltfFixture::default();
        let tri: [[f32; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let mesh = fx.add_single_mesh("ChildMesh", &tri, Some(&[0, 1, 2]), None, None);
        let s = std::f32::consts::FRAC_1_SQRT_2;
        // 子：先缩放 2 倍再平移 (0,1,0) → (2x, 2y+1, 2z)；父：绕 +Z 轴 90° 再平移 (1,2,3)。
        let child = fx.add_node(serde_json::json!({
            "name": "Child",
            "mesh": mesh,
            "translation": [0.0, 1.0, 0.0],
            "scale": [2.0, 2.0, 2.0],
        }));
        let parent = fx.add_node(serde_json::json!({
            "name": "Parent",
            "translation": [1.0, 2.0, 3.0],
            "rotation": [0.0, 0.0, s, s],
            "children": [child],
        }));
        let path = fx.write_gltf("nested", serde_json::json!([{ "nodes": [parent] }]), Some(0));
        let doc = load_gltf_document(&path).unwrap();
        assert_eq!(doc.positions.len(), 3, "子节点网格只导入一次（父节点无 mesh）");
        // p0 (1,0,0) → 子 (2,1,0) → 父 Rz90 (-1,2,0) + T = (0,4,3)
        assert_pos_close(doc.positions[0], [0.0, 4.0, 3.0], 1e-4, "child p0");
        assert_pos_close(doc.positions[1], [-2.0, 2.0, 3.0], 1e-4, "child p1");
        assert_pos_close(doc.positions[2], [0.0, 2.0, 5.0], 1e-4, "child p2");
        assert_eq!(doc.groups.len(), 1);
        assert_eq!(doc.groups[0].name, "Child/ChildMesh");
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    /// P0：网格实例化 —— 同一 mesh 被 3 个节点引用 → 3 份顶点副本 / 3 组三角形，位置各自不同。
    #[test]
    fn gltf_mesh_instancing_duplicates_geometry_per_node() {
        let mut fx = GltfFixture::default();
        let tri: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let m0 = fx.add_material("LampGlass", [0.8, 0.6, 0.2, 1.0]);
        let mesh = fx.add_single_mesh("Glow", &tri, Some(&[0, 1, 2]), Some(m0), None);
        let a = fx.add_node(serde_json::json!({ "name": "Lamp_A", "mesh": mesh }));
        let b = fx.add_node(serde_json::json!({ "name": "Lamp_B", "mesh": mesh, "translation": [5.0, 0.0, 0.0] }));
        let c = fx.add_node(serde_json::json!({
            "name": "Lamp_C",
            "mesh": mesh,
            "translation": [0.0, 0.0, 3.0],
            "scale": [2.0, 2.0, 2.0],
        }));
        let path = fx.write_gltf("instancing", serde_json::json!([{ "nodes": [a, b, c] }]), Some(0));
        let doc = load_gltf_document(&path).unwrap();
        assert_eq!(doc.positions.len(), 9, "同一 mesh 被 3 个节点引用 → 3 份顶点副本");
        assert_eq!(doc.triangles, vec![[0, 1, 2], [3, 4, 5], [6, 7, 8]], "每个实例的三角形索引重定位到自己的顶点基址");
        for i in 0..3 {
            let (x, y, z) = (tri[i][0] as f64, tri[i][1] as f64, tri[i][2] as f64);
            assert_pos_close(doc.positions[i], [x, y, z], 1e-6, "instance A");
            assert_pos_close(doc.positions[3 + i], [x + 5.0, y, z], 1e-6, "instance B");
            assert_pos_close(doc.positions[6 + i], [x * 2.0, y * 2.0, z * 2.0 + 3.0], 1e-6, "instance C");
        }
        let names: Vec<&str> = doc.groups.iter().map(|g| g.name.as_str()).collect();
        assert_eq!(names, vec!["Lamp_A/Glow", "Lamp_B/Glow", "Lamp_C/Glow"]);
        assert!(doc.groups.iter().all(|g| g.material == Some(m0)), "实例化后材质索引保持不变");
        assert_eq!(
            doc.groups.iter().map(|g| g.triangles.clone()).collect::<Vec<_>>(),
            vec![vec![0], vec![1], vec![2]]
        );
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    /// P0：负行列式（镜像）实例 → 按 glTF 规范翻转三角形绕序；几何法向与有符号体积保持外向为正。
    #[test]
    fn gltf_negative_scale_flips_winding_to_keep_outward_normals() {
        let (cube_v, cube_t) = cube_vertices(); // 闭合立方体，局部有符号体积 +1（外向绕序）
        let verts: Vec<[f32; 3]> = cube_v.iter().map(|p| [p[0] as f32, p[1] as f32, p[2] as f32]).collect();
        let idx: Vec<u16> = cube_t.iter().flatten().map(|&i| i as u16).collect();
        let mut fx = GltfFixture::default();
        let mesh = fx.add_single_mesh("Cube", &verts, Some(&idx), None, None);
        let normal = fx.add_node(serde_json::json!({ "name": "Normal", "mesh": mesh }));
        // X 轴镜像（det = -1）：几何变成 x ∈ [-1, 0]，平移 10 后 x ∈ [9, 10]。
        let mirrored = fx.add_node(serde_json::json!({
            "name": "Mirrored",
            "mesh": mesh,
            "translation": [10.0, 0.0, 0.0],
            "scale": [-1.0, 1.0, 1.0],
        }));
        let path = fx.write_gltf("mirror", serde_json::json!([{ "nodes": [normal, mirrored] }]), Some(0));
        let doc = load_gltf_document(&path).unwrap();
        assert_eq!(doc.triangles.len(), 24);
        let tris: Vec<[usize; 3]> = doc.triangles.iter().map(|t| [t[0] as usize, t[1] as usize, t[2] as usize]).collect();
        for (k, &[a, b, c]) in tris[..12].iter().enumerate() {
            assert_eq!([a, b, c], cube_t[k], "正向实例不翻转绕序");
        }
        for (k, &[a, b, c]) in tris[12..].iter().enumerate() {
            let orig = cube_t[k];
            assert_eq!(
                [a - 8, b - 8, c - 8],
                [orig[0], orig[2], orig[1]],
                "镜像实例第 {k} 个三角形必须交换后两个顶点"
            );
        }
        // 几何法向（叉积）朝外：镜像实例每个三角形的面法向与「质心 → 立方体中心的反方向」同向。
        let center = [9.5, 0.5, 0.5];
        for &[a, b, c] in &tris[12..] {
            let (p0, p1, p2) = (doc.positions[a], doc.positions[b], doc.positions[c]);
            let n = tri_normal(p0, p1, p2);
            let centroid = [
                (p0[0] + p1[0] + p2[0]) / 3.0,
                (p0[1] + p1[1] + p2[1]) / 3.0,
                (p0[2] + p1[2] + p2[2]) / 3.0,
            ];
            let outward = [centroid[0] - center[0], centroid[1] - center[1], centroid[2] - center[2]];
            let dot = n[0] * outward[0] + n[1] * outward[1] + n[2] * outward[2];
            assert!(dot > 0.0, "镜像实例三角形法向应朝外: n={n:?} outward={outward:?}");
        }
        // 有符号体积：正向实例 +1；镜像实例经绕序翻转后也应为 +1（未翻转会得到 -1）。
        let rep = analyze_mesh_preflight(&doc.positions, &tris[..12]);
        assert!((rep.signed_volume_m3 - 1.0).abs() < 1e-9, "正向实例体积: {rep:?}");
        let rep_m = analyze_mesh_preflight(&doc.positions, &tris[12..]);
        assert!((rep_m.signed_volume_m3 - 1.0).abs() < 1e-9, "镜像实例体积应为 +1: {rep_m:?}");
        // 端到端（Y-up → RART 为 det=+1 的旋转）：两个实例的有符号体积都保持为正 → +2。
        let model = import_model(&path, ImportTransform::new(UnitScale::Metre, SourceUpAxis::YUp)).unwrap();
        assert!(
            (model.preflight.signed_volume_m3 - 2.0).abs() < 1e-6,
            "导入后两个实例体积均应为正: {}",
            model.preflight.signed_volume_m3
        );
        assert!((model.preflight.surface_area_m2 - 12.0).abs() < 1e-6);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    /// P0：多 primitive / 多材质 / 实例化下材质索引原样保留，分组名唯一可读，材质分组语义不变。
    #[test]
    fn gltf_material_indices_and_group_names_preserved_across_instances() {
        let mut fx = GltfFixture::default();
        let m0 = fx.add_material("Wood", [0.42, 0.30, 0.18, 1.0]);
        let _m1 = fx.add_material("Unused", [0.1, 0.1, 0.1, 1.0]);
        let m2 = fx.add_material("Glass", [0.9, 0.95, 0.98, 0.6]);
        let quad_a: [[f32; 3]; 4] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]];
        let tri_b: [[f32; 3]; 3] = [[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]];
        let p0 = fx.add_primitive(&quad_a, Some(&[0, 1, 2, 0, 2, 3]), Some(m0), None);
        let p1 = fx.add_primitive(&tri_b, Some(&[0, 1, 2]), Some(m2), None);
        let mesh = fx.add_mesh("Multi", vec![p0, p1]);
        let node_a = fx.add_node(serde_json::json!({ "name": "NodeA", "mesh": mesh }));
        let node_b = fx.add_node(serde_json::json!({ "name": "NodeB", "mesh": mesh, "translation": [0.0, 5.0, 0.0] }));
        let path = fx.write_gltf("materials", serde_json::json!([{ "nodes": [node_a, node_b] }]), Some(0));
        let doc = load_gltf_document(&path).unwrap();
        assert_eq!(doc.materials.len(), 3, "材质表保持 glTF 索引顺序（含未被引用的材质）");
        assert_eq!(doc.materials[0].name, "Wood");
        assert_eq!(doc.materials[1].name, "Unused");
        assert_eq!(doc.materials[2].name, "Glass");
        assert!((doc.materials[2].alpha - 0.6).abs() < 1e-6);
        assert!((doc.materials[2].diffuse[2] - 0.98).abs() < 1e-6);
        let names: Vec<&str> = doc.groups.iter().map(|g| g.name.as_str()).collect();
        assert_eq!(names, vec!["NodeA/Multi#0", "NodeA/Multi#1", "NodeB/Multi#0", "NodeB/Multi#1"]);
        let mats: Vec<Option<usize>> = doc.groups.iter().map(|g| g.material).collect();
        assert_eq!(mats, vec![Some(0), Some(2), Some(0), Some(2)], "材质索引按 primitive 原样保留（跳过未引用的 1）");
        let tri_counts: Vec<usize> = doc.groups.iter().map(|g| g.triangles.len()).collect();
        assert_eq!(tri_counts, vec![2, 1, 2, 1]);
        assert_eq!(doc.triangles.len(), 6);
        // NodeA 占顶点 0..7（quad 4 + tri 3），NodeB 的副本从 7 开始。
        assert_eq!(doc.triangles[3], [7, 8, 9], "NodeB 的 Wood 三角形从第二份顶点副本开始");
        assert_eq!(doc.triangles[5], [11, 12, 13], "NodeB 的 Glass 三角形");

        // 端到端：tri_material_ids() 与 build_render_parts() 的材质分组语义保持不变。
        let model = import_model(&path, ImportTransform::new(UnitScale::Metre, SourceUpAxis::YUp)).unwrap();
        assert_eq!(model.tri_material_ids(), vec![Some(0), Some(0), Some(2), Some(0), Some(0), Some(2)]);
        let parts = build_render_parts(&model);
        let mut part_tris: Vec<(String, usize)> = parts.iter().map(|p| (p.name.clone(), p.indices.len() / 3)).collect();
        part_tris.sort();
        assert_eq!(
            part_tris,
            vec![("Glass".to_string(), 2), ("Wood".to_string(), 4)],
            "按材质合并：两个实例的 Wood(2+2) 与 Glass(1+1)"
        );
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn gltf_rejects_mixed_modes_instead_of_exporting_partial_geometry() {
        let mut fx = GltfFixture::default();
        let tri: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let strip: [[f32; 3]; 4] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]];
        let p_tri = fx.add_primitive(&tri, Some(&[0, 1, 2]), None, None);
        let p_strip = fx.add_primitive(&strip, None, None, Some(5)); // 5 = TRIANGLE_STRIP
        let mesh = fx.add_mesh("Mixed", vec![p_tri, p_strip]);
        let a = fx.add_node(serde_json::json!({ "name": "A", "mesh": mesh }));
        let b = fx.add_node(serde_json::json!({ "name": "B", "mesh": mesh, "translation": [2.0, 0.0, 0.0] }));
        let path = fx.write_gltf("modes", serde_json::json!([{ "nodes": [a, b] }]), Some(0));
        let err = load_gltf_document(&path).err().expect("mixed topology must fail");
        assert!(err.contains("TriangleStrip") && err.contains("Mixed"), "{err}");
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    /// M2-import：缺少 `POSITION` 的 primitive 必须**硬失败**（与 `rart-baker/src/model_io.rs`
    /// 的严格校验一致），而不是告警后静默跳过——静默跳过会让声学边界出现看不见的缺口。
    ///
    /// glTF 解析层（`gltf` crate）通常已经先一步拒绝这种文件；`import.rs` 里对
    /// `reader.read_positions() == None` 的硬失败是同一契约的第二道闸门（例如访问器
    /// 自身损坏时解析层可能放过），因此这里只断言"必定 `Err` 且指出 `POSITION`"。
    #[test]
    fn gltf_rejects_primitive_without_position_instead_of_skipping() {
        let mut fx = GltfFixture::default();
        let tri: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let good = fx.add_primitive(&tri, Some(&[0, 1, 2]), None, None);
        // 只有 NORMAL、没有 POSITION 的 primitive
        let normals = fx.add_positions(&[[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]);
        let bad = serde_json::json!({ "attributes": { "NORMAL": normals } });
        let mesh = fx.add_mesh("BrokenPos", vec![good, bad]);
        let node = fx.add_node(serde_json::json!({ "name": "N", "mesh": mesh }));
        let path = fx.write_gltf("no_position", serde_json::json!([{ "nodes": [node] }]), Some(0));

        let err = load_gltf_document(&path)
            .err()
            .expect("缺少 POSITION 的 primitive 必须被拒绝（Err），不得跳过");
        assert!(
            err.contains("POSITION"),
            "错误必须明确指出缺少 POSITION: {err}"
        );
        assert!(
            err.contains("primitives") || err.contains("BrokenPos"),
            "错误必须定位到具体的 primitive: {err}"
        );
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    /// P0：只导入默认 `scene`（`scene` 字段 / 回退第一个 scene）；匿名节点与重名节点获得唯一可读分组名。
    #[test]
    fn gltf_uses_default_scene_and_names_unnamed_or_duplicate_nodes() {
        let mut fx = GltfFixture::default();
        let tri: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let mesh = fx.add_single_mesh("Quad", &tri, Some(&[0, 1, 2]), None, None);
        let other = fx.add_node(serde_json::json!({ "name": "Other", "mesh": mesh }));
        let anon_a = fx.add_node(serde_json::json!({ "mesh": mesh }));
        let anon_b = fx.add_node(serde_json::json!({ "mesh": mesh, "translation": [1.0, 0.0, 0.0] }));
        let chair_a = fx.add_node(serde_json::json!({ "name": "Chair", "mesh": mesh }));
        let chair_b = fx.add_node(serde_json::json!({ "name": "Chair", "mesh": mesh, "translation": [0.0, 1.0, 0.0] }));
        let scenes = serde_json::json!([
            { "name": "unused", "nodes": [other] },
            { "name": "active", "nodes": [anon_a, anon_b, chair_a, chair_b] },
        ]);
        let path = fx.write_gltf("scenes", scenes, Some(1));
        let doc = load_gltf_document(&path).unwrap();
        assert_eq!(doc.triangles.len(), 4, "只导入默认 scene（scene=1）的 4 个节点，不导入 scene0");
        let names: Vec<String> = doc.groups.iter().map(|g| g.name.clone()).collect();
        assert_eq!(
            names,
            vec![
                format!("node_{anon_a}/Quad"),
                format!("node_{anon_b}/Quad"),
                "Chair/Quad".to_string(),
                "Chair/Quad@2".to_string(),
            ]
        );
        // 没有 `scene` 字段时回退到第一个 scene。
        let path2 = fx.write_gltf(
            "scenes_first",
            serde_json::json!([{ "nodes": [chair_a] }, { "nodes": [other] }]),
            None,
        );
        let doc2 = load_gltf_document(&path2).unwrap();
        assert_eq!(doc2.groups.iter().map(|g| g.name.as_str()).collect::<Vec<_>>(), vec!["Chair/Quad"]);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
        let _ = std::fs::remove_dir_all(path2.parent().unwrap());
    }

    /// P0 兜底：完全没有 scenes 的 glTF → 以「不是任何节点 child」的节点为根，子节点不会被重复导入。
    #[test]
    fn gltf_without_scenes_uses_parentless_nodes_as_roots() {
        let mut fx = GltfFixture::default();
        let tri: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let mesh = fx.add_single_mesh("Tri", &tri, Some(&[0, 1, 2]), None, None);
        let child = fx.add_node(serde_json::json!({ "name": "Child", "mesh": mesh, "translation": [1.0, 0.0, 0.0] }));
        // 父节点无名字引用需求：仅需存在于 nodes 中并声明 children。
        fx.add_node(serde_json::json!({
            "name": "Parent",
            "mesh": mesh,
            "translation": [10.0, 0.0, 0.0],
            "children": [child],
        }));
        let path = fx.write_gltf("noscenes", serde_json::json!([]), None);
        let doc = load_gltf_document(&path).unwrap();
        assert_eq!(doc.triangles.len(), 2, "父节点 + 子节点各一个实例（子节点不能同时被当作根重复导入）");
        assert_eq!(doc.groups.iter().map(|g| g.name.as_str()).collect::<Vec<_>>(), vec!["Parent/Tri", "Child/Tri"]);
        assert_pos_close(doc.positions[3], [11.0, 0.0, 0.0], 1e-6, "子节点世界位置 = 父平移 + 子平移");
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    /// P1：GLB bufferView 内嵌贴图 → 材质 base_color_texture 伪引用 → ImportedModel 携带编码字节 →
    /// build_render_parts.texture_ref 可直接解析（不再是「只报告不渲染」）。
    #[test]
    fn gltf_embedded_glb_texture_reaches_materials_and_render_parts() {
        let mut fx = GltfFixture::default();
        let tri: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let png = tiny_png_rgba([255, 0, 0, 255]);
        let normal_png = tiny_png_rgba([128, 128, 255, 255]);
        let image_view = fx.push_view(&png, None);
        let normal_view = fx.push_view(&normal_png, None);
        fx.images.push(serde_json::json!({ "bufferView": image_view, "mimeType": "image/png" }));
        fx.images.push(serde_json::json!({ "bufferView": normal_view, "mimeType": "image/png" }));
        fx.textures.push(serde_json::json!({ "source": 0 }));
        fx.textures.push(serde_json::json!({ "source": 1 }));
        fx.materials.push(serde_json::json!({
            "name": "BrickWall",
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "baseColorTexture": { "index": 0 },
            },
            "normalTexture": { "index": 1 },
        }));
        let mesh = fx.add_single_mesh("Wall", &tri, Some(&[0, 1, 2]), Some(0), None);
        let node = fx.add_node(serde_json::json!({ "name": "WallNode", "mesh": mesh }));
        let path = fx.write_glb("embedded", serde_json::json!([{ "nodes": [node] }]), Some(0));

        let doc = load_gltf_document(&path).unwrap();
        assert_eq!(doc.materials.len(), 1);
        assert_eq!(
            doc.materials[0].base_color_texture.as_deref(),
            Some("bufferView#0"),
            "内嵌 GLB 贴图必须写入材质 base_color_texture（伪引用键）"
        );
        assert!(doc.materials[0].normal_texture.is_none(), "法线贴图尚未接入渲染，不写入悬空引用");
        assert_eq!(doc.textures.len(), 2);
        let rep = &doc.textures[0];
        assert!(rep.embedded && rep.decoded && rep.exists);
        assert_eq!((rep.width, rep.height), (2, 2));
        assert_eq!(rep.reference, "bufferView#0");
        assert!(rep.resolved_path.is_none());
        // 只保留被 baseColorTexture 引用的内嵌图像（法线贴图不占用常驻内存）。
        assert_eq!(doc.embedded_textures.len(), 1);
        let emb = &doc.embedded_textures[0];
        assert_eq!(emb.reference, "bufferView#0");
        assert_eq!(&emb.encoded, &png, "保留原始 PNG 编码字节（不重新编码）");
        let (w, h, rgba) = decode_encoded_image_rgba(&emb.encoded).expect("内嵌 PNG 应可解码");
        assert_eq!((w, h), (2, 2));
        assert_eq!(rgba.len(), 16);
        assert_eq!(&rgba[..4], &[255, 0, 0, 255], "解码后应为 RGBA8 红色像素");
        let bevy_img = emb.to_bevy_image().expect("应可构造 Bevy Image");
        assert_eq!((bevy_img.width(), bevy_img.height()), (2, 2));

        // 端到端：ImportedModel 携带内嵌贴图 → texture_ref 与材质引用一致 → 导入后处理不会把
        // `bufferView#0` 当文件路径再校验一遍（贴图报告仍为 2 条，不新增缺失告警）。
        let model = import_model(&path, ImportTransform::new(UnitScale::Metre, SourceUpAxis::YUp)).unwrap();
        assert_eq!(model.textures.len(), 2);
        assert_eq!(model.embedded_textures.len(), 1);
        assert_eq!(model.embedded_textures[0].reference, "bufferView#0");
        assert!(model.warnings.iter().all(|w| !w.contains("bufferView#0")), "不应产生内嵌贴图缺失告警: {:?}", model.warnings);
        let parts = build_render_parts(&model);
        assert_eq!(parts.len(), 1);
        assert_eq!(parts[0].name, "BrickWall");
        assert_eq!(parts[0].texture_ref.as_deref(), Some("bufferView#0"));
        let tex_ok = model.materials[0]
            .base_color_texture
            .as_ref()
            .map(|t| model.textures.iter().any(|r| &r.reference == t && r.decoded))
            .unwrap_or(false);
        assert!(tex_ok, "HUD 的贴图可用性判断应命中内嵌贴图报告");
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    /// P1 回归：外链 URI 贴图（.gltf + 独立 png）仍走原有文件路径语义，不进入内嵌贴图表。
    #[test]
    fn gltf_external_uri_texture_still_uses_file_path_semantics() {
        let mut fx = GltfFixture::default();
        let tri: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        fx.images.push(serde_json::json!({ "uri": "wall_albedo.png" }));
        fx.textures.push(serde_json::json!({ "source": 0 }));
        fx.materials.push(serde_json::json!({
            "name": "WallUri",
            "pbrMetallicRoughness": { "baseColorTexture": { "index": 0 } },
        }));
        let mesh = fx.add_single_mesh("Wall", &tri, Some(&[0, 1, 2]), Some(0), None);
        let node = fx.add_node(serde_json::json!({ "name": "WallNode", "mesh": mesh }));
        let path = fx.write_gltf("uri_tex", serde_json::json!([{ "nodes": [node] }]), Some(0));
        std::fs::write(path.parent().unwrap().join("wall_albedo.png"), tiny_png_rgba([10, 20, 30, 255])).unwrap();

        let doc = load_gltf_document(&path).unwrap();
        assert_eq!(doc.materials[0].base_color_texture.as_deref(), Some("wall_albedo.png"));
        assert!(doc.embedded_textures.is_empty());
        assert_eq!(doc.textures.len(), 1);
        assert!(!doc.textures[0].embedded && doc.textures[0].decoded);
        assert_eq!(doc.textures[0].resolved_path.as_deref(), Some(path.parent().unwrap().join("wall_albedo.png").to_string_lossy().as_ref()));
        // 外链贴图仍可由 load_texture_image 从模型目录解码为 Bevy Image。
        let img = load_texture_image(path.parent().unwrap(), "wall_albedo.png").expect("外链 PNG 应可加载");
        assert_eq!((img.width(), img.height()), (2, 2));
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    /// M2 回归：`.gltf` 的 `data:` URI 内嵌贴图（base64 PNG）必须按内嵌贴图处理 —— 稳定伪引用
    /// `data-uri#<i>`、TextureReport embedded/decoded 且无文件路径、EmbeddedTexture 携带 RGBA8 并
    /// 可构造 Bevy Image；渲染查找（embedded_textures）命中，不再被当成外链文件。
    #[test]
    fn gltf_data_uri_texture_is_treated_as_embedded() {
        let mut fx = GltfFixture::default();
        let tri: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let png = png_rgba_sized(1, 1, [0, 255, 0, 255]);
        let data_uri = format!("data:image/png;base64,{}", base64_encode(&png));
        fx.images.push(serde_json::json!({ "uri": data_uri }));
        fx.textures.push(serde_json::json!({ "source": 0 }));
        fx.materials.push(serde_json::json!({
            "name": "GreenWall",
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "baseColorTexture": { "index": 0 },
            },
        }));
        let mesh = fx.add_single_mesh("Tri", &tri, Some(&[0, 1, 2]), Some(0), None);
        let node = fx.add_node(serde_json::json!({ "name": "N", "mesh": mesh }));
        let path = fx.write_gltf("datauri", serde_json::json!([{ "nodes": [node] }]), Some(0));

        let doc = load_gltf_document(&path).unwrap();
        assert_eq!(doc.materials.len(), 1);
        assert_eq!(
            doc.materials[0].base_color_texture.as_deref(),
            Some("data-uri#0"),
            "data: URI 应映射为稳定的内嵌伪引用，而不是整段 base64 URI"
        );
        assert_eq!(doc.textures.len(), 1);
        let rep = &doc.textures[0];
        assert!(rep.embedded && rep.decoded && rep.exists, "{rep:?}");
        assert_eq!(rep.reference, "data-uri#0");
        assert!(rep.resolved_path.is_none(), "data: URI 不是文件路径: {:?}", rep.resolved_path);
        assert_eq!((rep.width, rep.height), (1, 1));
        assert_eq!(doc.embedded_textures.len(), 1, "必须登记 EmbeddedTexture");
        let emb = &doc.embedded_textures[0];
        assert_eq!(emb.reference, "data-uri#0");
        assert!(emb.encoded.is_empty(), "data URI 不把整段 base64 当编码字节");
        assert_eq!(emb.rgba8.as_deref(), Some(&[0u8, 255, 0, 255][..]), "1x1 绿色 RGBA8 像素");
        let img = emb.to_bevy_image().expect("data URI 内嵌贴图应可构造 Bevy Image");
        assert_eq!((img.width(), img.height()), (1, 1));

        // 端到端：import_model 传播内嵌贴图；build_render_parts.texture_ref 可经 embedded_textures 解析；
        // 不再把 data URI 当外链文件校验/告警。
        let model = import_model(&path, ImportTransform::new(UnitScale::Metre, SourceUpAxis::YUp)).unwrap();
        assert_eq!(model.embedded_textures.len(), 1);
        assert_eq!(model.embedded_textures[0].reference, "data-uri#0");
        assert_eq!(model.textures.len(), 1, "不得为 data URI 追加外链校验报告");
        assert!(
            model.warnings.iter().all(|w| !w.contains("贴图缺失") && !w.contains("data-uri#0")),
            "data URI 内嵌贴图不应产生缺失/回退告警: {:?}",
            model.warnings
        );
        let parts = build_render_parts(&model);
        assert_eq!(parts.len(), 1);
        assert_eq!(parts[0].name, "GreenWall");
        assert_eq!(parts[0].texture_ref.as_deref(), Some("data-uri#0"));
        let tex_ref = parts[0].texture_ref.as_deref().unwrap();
        assert!(
            model
                .embedded_textures
                .iter()
                .find(|t| t.reference == tex_ref)
                .and_then(EmbeddedTexture::to_bevy_image)
                .is_some(),
            "渲染路径 embedded_textures 查找必须命中并成功解码"
        );
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    /// M2 辅助：`gltf::image::Data` 各种像素布局 → RGBA8 规范化（灰度/灰度+alpha/RGB/RGBA/16 位/浮点）。
    #[test]
    fn gltf_image_data_to_rgba8_converts_supported_pixel_formats() {
        use gltf::image::{Data, Format};
        let d = |format, pixels: Vec<u8>| Data { pixels, format, width: 1, height: 1 };
        assert_eq!(gltf_image_data_to_rgba8(&d(Format::R8G8B8A8, vec![1, 2, 3, 4])), Some(vec![1, 2, 3, 4]));
        assert_eq!(gltf_image_data_to_rgba8(&d(Format::R8G8B8, vec![10, 20, 30])), Some(vec![10, 20, 30, 255]));
        assert_eq!(gltf_image_data_to_rgba8(&d(Format::R8G8, vec![100, 200])), Some(vec![100, 100, 100, 200]));
        assert_eq!(gltf_image_data_to_rgba8(&d(Format::R8, vec![50])), Some(vec![50, 50, 50, 255]));
        // 16 位小端取高 8 位。
        assert_eq!(gltf_image_data_to_rgba8(&d(Format::R16, vec![0x34, 0x12])), Some(vec![0x12, 0x12, 0x12, 255]));
        assert_eq!(
            gltf_image_data_to_rgba8(&d(Format::R16G16B16A16, vec![0x00, 0x10, 0x00, 0x20, 0x00, 0x30, 0x00, 0x40])),
            Some(vec![0x10, 0x20, 0x30, 0x40])
        );
        // 32 位浮点 clamp 到 [0,1] 后量化。
        let mut px = Vec::new();
        for v in [1.5f32, 0.5, -0.25, 1.0] {
            px.extend_from_slice(&v.to_le_bytes());
        }
        assert_eq!(gltf_image_data_to_rgba8(&d(Format::R32G32B32A32FLOAT, px)), Some(vec![255, 128, 0, 255]));
        // 像素长度不足 → None（不 panic、不产出截断图像）。
        assert_eq!(gltf_image_data_to_rgba8(&d(Format::R8G8B8, vec![1, 2])), None);
        // rgba8 长度与宽高不符 → to_bevy_image 拒绝。
        let bad = EmbeddedTexture {
            reference: "data-uri#0".into(),
            width: 2,
            height: 2,
            encoded: Vec::new(),
            rgba8: Some(vec![0; 4]),
        };
        assert!(bad.to_bevy_image().is_none());
    }

    /// Phase 3 闭环验证（需已下载的开放研究场景，默认 `#[ignore]`）：
    /// `cargo test --offline --bin rart-ar -- --ignored --nocapture gltf_research_scenes`
    ///
    /// 期望值来自独立于 rart-ar 的世界空间统计（glTF Y-up 源坐标 → RART 轴向置换：extents `(x, y, z)` → `(z, x, y)`）。
    /// 同时验证每个真实内嵌 GLB 贴图都能解码为 Bevy `Image`（P1）。
    #[test]
    #[ignore = "requires open-room-assets/gltf-research-scenes (downloaded research scenes)"]
    fn gltf_research_scenes_match_independent_world_bounds() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../open-room-assets/gltf-research-scenes/scenes");
        // (名称, 相对路径, 世界三角形数, RART 空间 extents（米）, 内嵌 baseColor 贴图数)
        let cases: [(&str, &str, usize, [f64; 3], usize); 4] = [
            ("classroom2", "classroom2/gltf/classroom2.glb", 729_071, [8.499, 10.171, 3.106], 56),
            ("modern-hall", "modern-hall/gltf/modern_hall_core.gltf", 31_087, [10.032, 28.882, 15.073], 3),
            ("cornell-box", "cornell-box/gltf/cornell_box_core.gltf", 36, [2.0, 2.0, 2.0], 0),
            ("breakfast-room", "breakfast-room/gltf/breakfast_room_core.gltf", 269_538, [14.759, 11.617, 9.548], 3),
        ];
        let transform = ImportTransform::new(UnitScale::Metre, SourceUpAxis::YUp);
        for (name, rel, tris, extents, embedded) in cases {
            let path = root.join(rel);
            if !path.is_file() {
                eprintln!("跳过 {name}: 未找到 {}", path.display());
                continue;
            }
            let model = import_model(&path, transform).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(model.triangles.len(), tris, "{name} 世界三角形数");
            for i in 0..3 {
                assert!(
                    (model.preflight.extents_m[i] - extents[i]).abs() < 0.01,
                    "{name} extents[{i}] 期望 {} 实际 {}（全部 {:?}）",
                    extents[i],
                    model.preflight.extents_m[i],
                    model.preflight.extents_m
                );
            }
            assert_eq!(model.embedded_textures.len(), embedded, "{name} 内嵌 baseColor 贴图数");
            for emb in &model.embedded_textures {
                let img = emb
                    .to_bevy_image()
                    .unwrap_or_else(|| panic!("{name}: 内嵌贴图 {} 解码失败", emb.reference));
                assert!(img.width() > 0 && img.height() > 0, "{name}: {} 尺寸为 0", emb.reference);
            }
            println!(
                "{name}: tris={} extents={:?} groups={} embedded_decoded={} signed_volume={:+.3}",
                model.triangles.len(),
                model.preflight.extents_m,
                model.groups.len(),
                model.embedded_textures.len(),
                model.preflight.signed_volume_m3
            );
        }
    }

    #[test]
    fn guess_preset_matches_common_dcc_material_names() {
        assert_eq!(guess_acoustic_preset("Carpet_A"), "Carpet");
        assert_eq!(guess_acoustic_preset("glass_pane"), "Glass");
        assert_eq!(guess_acoustic_preset("concrete"), "Concrete");
        assert_eq!(guess_acoustic_preset("oak_slats"), "Wood Slats");
        assert_eq!(guess_acoustic_preset("mineral_wool_50mm"), "Mineral Wool Absorber");
        assert_eq!(guess_acoustic_preset("bass_trap"), "Broadband Bass Trap");
        assert_eq!(guess_acoustic_preset("velvet_seat"), "Velvet Seats");
        assert_eq!(guess_acoustic_preset("unknown_mat"), "Drywall");
    }

    /// AR H1 回归：`floor_grid_buffers` 必须保持 **RART 空间**（z 轴为高度）。
    /// 若误用 Bevy 顶点（y 轴为高度），`floor_z_below` 将永远找不到地板 —— 这里用一块
    /// RART z=0.5 的地板 + 一段 RART x 向薄墙直接验证查询语义。
    #[test]
    fn floor_grid_buffers_keep_rart_z_up_semantics() {
        use crate::room_pack::FloorWalkGrid;
        // RART: 地板 = z=0.5 的 10×10 四边形（x/y 为水平面）；另加一堵 x=4.0 的竖墙
        let positions: Vec<[f64; 3]> = vec![
            [0.0, 0.0, 0.5],
            [10.0, 0.0, 0.5],
            [10.0, 10.0, 0.5],
            [0.0, 10.0, 0.5],
            [4.0, 0.0, 0.5],
            [4.0, 0.0, 2.5],
            [4.0, 10.0, 2.5],
            [4.0, 10.0, 0.5],
            // 右侧 x∈[4,10] 上方 z=2.5 的吊顶（朝下的水平面）
            [4.0, 0.0, 2.5],
            [10.0, 0.0, 2.5],
            [10.0, 10.0, 2.5],
            [4.0, 10.0, 2.5],
        ];
        let triangles: Vec<[u32; 3]> = vec![
            [0, 1, 2],
            [0, 2, 3],
            [4, 5, 6],
            [4, 6, 7],
            [8, 10, 9],
            [8, 11, 10],
        ];
        let (verts, tris) = floor_grid_buffers(&positions, &triangles);
        assert_eq!(verts.len(), positions.len() * 3);
        assert_eq!(tris.len(), triangles.len() * 3);
        // 顶点必须按 RART 顺序展平（x, y, z）
        assert!((verts[2] - 0.5).abs() < 1e-6, "第 0 顶点的 RART 高度应在 index 2");
        assert!((verts[0]).abs() < 1e-6 && (verts[1]).abs() < 1e-6);

        let grid = FloorWalkGrid::from_raw_mesh(&verts, &tris);
        // RART (x=2, y=2) 处地板高度 = 0.5
        let z = grid.floor_z_below(2.0, 2.0, 2.0).expect("应找到地板面");
        assert!((z - 0.5).abs() < 1e-5, "地板高度应为 0.5 m，实测 {z}");
        // 吊顶只覆盖 x ≥ 4：左侧无顶棚 → None；右侧顶棚 2.5 m
        assert!(grid.ceiling_z_above(2.0, 5.0, 0.55).is_none());
        let ceil = grid
            .ceiling_z_above(6.0, 5.0, 0.55)
            .expect("右侧应有 2.5 m 吊顶");
        assert!((ceil - 2.5).abs() < 1e-5, "顶棚高度应为 2.5 m，实测 {ceil}");
        // 薄墙阻挡：从 (2,5) 到 (6,5) 在 0.6..2.0 m 高度被 x=4.0 的墙挡住
        assert!(
            grid.has_vertical_blocker([2.0, 5.0], [6.0, 5.0], 0.6, 2.0),
            "RART 竖向薄墙必须被识别（坐标空间用错时会漏检）"
        );
        // 站立净空：吊顶下净高 2.0 m → 要求 2.1 m 失败，要求 1.8 m 通过
        assert!(!grid.has_headroom(6.0, 5.0, 0.5, 2.1));
        assert!(grid.has_headroom(6.0, 5.0, 0.5, 1.8));
    }

    #[test]
    fn unit_and_axis_tokens_parse_and_relabel() {
        assert_eq!(UnitScale::from_token("mm"), Some(UnitScale::Millimetre));
        assert_eq!(UnitScale::from_token("CM"), Some(UnitScale::Centimetre));
        assert_eq!(UnitScale::from_token("m"), Some(UnitScale::Metre));
        assert_eq!(UnitScale::from_token("furlong"), None);
        assert_eq!(SourceUpAxis::from_token("y-up"), Some(SourceUpAxis::YUp));
        assert_eq!(SourceUpAxis::from_token("Z"), Some(SourceUpAxis::ZUp));
        assert!(UnitScale::Metre.label(true).contains("m"));
        assert!(SourceUpAxis::YUp.label(false).contains("Y-up"));
        assert_eq!(UnitScale::Metre.token(), "m");
    }

    // ───────────────────────── P3-UX 回归测试 ─────────────────────────

    /// 资源管理器「复制为路径」粘进文本框的值带成对引号：必须被剥掉，否则导入必然失败。
    #[test]
    fn sanitize_path_input_strips_quotes_and_whitespace() {
        assert_eq!(
            sanitize_path_input("  \"E:\\rooms\\hole.obj\"  "),
            "E:\\rooms\\hole.obj"
        );
        assert_eq!(sanitize_path_input("'rooms/my room.obj'"), "rooms/my room.obj");
        assert_eq!(sanitize_path_input("rooms/hole.obj"), "rooms/hole.obj");
        // 只有一侧引号 ⇒ 不是成对包裹，保持原样（文件名本身可能含引号）
        assert_eq!(sanitize_path_input("\"rooms/hole.obj"), "\"rooms/hole.obj");
        assert_eq!(sanitize_path_input("   "), "");
        // 非 ASCII 字符不能被字节切片切坏
        assert_eq!(sanitize_path_input(" \"房间/hole.obj\" "), "房间/hole.obj");
    }

    /// 矮房眼高夹紧：`hole.obj`（2.0 m 层高）的相机必须严格低于天花。
    #[test]
    fn safe_player_placement_keeps_eye_below_low_ceiling() {
        let place = safe_player_placement([-1.0, -1.0, 0.0], [1.0, 1.0, 2.0], 1.6);
        assert!(place.eye_height_m < 2.0, "眼高必须低于层高 2.0 m");
        assert!((place.eye_height_m - 1.6).abs() < 1e-6);
        let eye = place.eye_rart();
        assert!((eye[0] - 0.0).abs() < 1e-9);
        assert!((eye[1] - 0.0).abs() < 1e-9);
        assert!((place.floor_rart[2] - 0.0).abs() < 1e-9);
        assert!(eye[2] < 2.0);

        // 大礼堂保持站立眼高、落在水平中心
        let big = safe_player_placement([0.0, 0.0, 0.0], [28.0, 20.0, 12.0], 1.7);
        assert!((big.eye_height_m - 1.7).abs() < 1e-6);
        assert!((big.floor_rart[0] - 14.0).abs() < 1e-9);
        assert!((big.floor_rart[1] - 10.0).abs() < 1e-9);

        // 极矮盒子：退化为层高一半，绝不为 0 或 >= 层高
        let tiny = safe_player_placement([0.0, 0.0, 0.0], [2.0, 2.0, 0.8], 1.7);
        assert!(tiny.eye_height_m > 0.0);
        assert!(tiny.eye_height_m < 0.8);
    }

    /// 连续导入（嵌入夹具版）：第二条导入必须推进 `revision`、清空旧选区、自动打开预检叠加。
    #[test]
    fn consecutive_import_from_embedded_fixtures_uses_job_pipeline_twice() {
        let dir = obj_test_dir("p3_consecutive");
        // 夹具 A：闭合立方体（无缝隙）
        let sealed = dir.join("sealed.obj");
        std::fs::write(
            &sealed,
            "v -1 -1 0\nv 1 -1 0\nv 1 1 0\nv -1 1 0\nv -1 -1 2\nv 1 -1 2\nv 1 1 2\nv -1 1 2\n\
             f 1 3 2\nf 1 4 3\nf 5 6 7\nf 5 7 8\nf 1 2 6\nf 1 6 5\nf 2 3 7\nf 2 7 6\n\
             f 3 4 8\nf 3 8 7\nf 4 1 5\nf 4 5 8\n",
        )
        .unwrap();
        // 夹具 B：同一立方体但顶盖只铺一个三角形 ⇒ 必然有开放边
        let holed = dir.join("holed.obj");
        std::fs::write(
            &holed,
            "v -1 -1 0\nv 1 -1 0\nv 1 1 0\nv -1 1 0\nv -1 -1 2\nv 1 -1 2\nv 1 1 2\nv -1 1 2\n\
             f 1 3 2\nf 1 4 3\nf 5 6 7\nf 1 2 6\nf 1 6 5\nf 2 3 7\nf 2 7 6\n\
             f 3 4 8\nf 3 8 7\nf 4 1 5\nf 4 5 8\n",
        )
        .unwrap();

        let mut state = RoomImportState::default();
        let mut overlay = PreflightOverlay::default();
        assert_eq!(state.revision, 0);

        state.path_input = format!("\"{}\"", sealed.display());
        state.import(&mut overlay).expect("第一次导入成功");
        assert_eq!(state.revision, 1);
        assert_eq!(state.new_room_revision, 1);
        assert!(overlay.report.as_ref().unwrap().is_watertight);

        // 第二次导入：路径同样带粘贴引号
        state.path_input = format!("\"{}\"", holed.display());
        state.import(&mut overlay).expect("第二次导入成功");
        assert_eq!(state.revision, 2, "第二次导入必须推进 revision 1→2");
        assert_eq!(state.new_room_revision, 2, "全新房间代数必须追平 revision");
        let rep = state.imported.as_ref().expect("模型已就位").preflight.clone();
        assert!(!rep.is_watertight, "缺一个顶盖三角形必须被预检判为不闭合");
        assert!(
            !rep.open_boundary_edges.is_empty(),
            "必须检出红色泄漏开放边"
        );
        assert!(
            overlay.visible,
            "预检发现有缝隙时必须自动打开 3D 叠加，用户立刻看到泄漏边"
        );
        // 后台线程预计算的选择拓扑必须已就位（主线程零重算）
        let data = state.pending_painter_data.take().expect("预计算拓扑已就位");
        assert_eq!(data.triangles.len(), 11);
        assert_eq!(data.topology.tri_count, 11);
        assert!(!data.topology.adjacency.is_empty());
    }

    /// 真实文件复现 Hands-on 的第二段导入：`sr.obj` → `hole.obj`。
    #[test]
    fn consecutive_import_sr_obj_then_hole_obj_real_files() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let sr = root.join("../retest/inputs/sr.obj");
        let hole = root.join("../rs-review/audit-82beb0ff/hole.obj");
        if !sr.is_file() || !hole.is_file() {
            eprintln!(
                "[skip] 真实样例缺失: sr.obj={} hole.obj={}",
                sr.display(),
                hole.display()
            );
            return;
        }
        let mut state = RoomImportState::default();
        let mut overlay = PreflightOverlay::default();

        // ① sr.obj（粘贴引号路径必须能正常导入）
        state.path_input = format!("\"{}\"", sr.display());
        state.import(&mut overlay).expect("sr.obj 导入成功");
        assert_eq!(state.revision, 1);
        assert!(state.imported.is_some());

        // ② hole.obj —— Hands-on 里「第二次导入后卡死」的那一步
        state.path_input = format!("\"{}\"", hole.display());
        state.import(&mut overlay).expect("hole.obj 导入成功");
        assert_eq!(state.revision, 2);
        assert_eq!(state.new_room_revision, 2);

        let model = state.imported.as_ref().expect("hole.obj 已就位");
        let rep = model.preflight.clone();
        eprintln!(
            "[probe] hole.obj: tris={} open={} non_manifold={} watertight={} bbox=[{:.3},{:.3},{:.3}]->[{:.3},{:.3},{:.3}]",
            model.triangle_count(),
            rep.open_boundary_edges.len(),
            rep.non_manifold_edges.len(),
            rep.is_watertight,
            rep.bbox_min[0],
            rep.bbox_min[1],
            rep.bbox_min[2],
            rep.bbox_max[0],
            rep.bbox_max[1],
            rep.bbox_max[2]
        );
        assert!(!rep.is_watertight, "hole.obj 必须被预检判为不闭合");
        assert_eq!(
            rep.open_boundary_edges.len(),
            3,
            "hole.obj 应恰好有 3 条开放（泄漏）边"
        );
        assert!(overlay.visible, "有缝隙时必须自动开启 3D 预检叠加");

        // ③ `[-1, 1] × [-1, 1] × [0, 2]` 安全落点：严格在壳内且眼高 < 2.0 m
        let place = safe_player_placement(rep.bbox_min, rep.bbox_max, 1.6);
        let eye = place.eye_rart();
        assert!(place.eye_height_m < 2.0);
        assert!(eye[2] < rep.bbox_max[2], "眼睛必须在天花板之下");
        assert!(eye[2] > rep.bbox_min[2]);
        assert!(eye[0] > rep.bbox_min[0] && eye[0] < rep.bbox_max[0]);
        assert!(eye[1] > rep.bbox_min[1] && eye[1] < rep.bbox_max[1]);
        assert!((rep.bbox_min[0] + 1.0).abs() < 1e-3);
        assert!((rep.bbox_max[0] - 1.0).abs() < 1e-3);
        assert!((rep.bbox_max[2] - 2.0).abs() < 1e-3);
    }

    /// 异步导入：工作线程跑完后由 `try_recv` 收敛，且进度阶段全部被写入。
    #[test]
    fn background_import_job_reports_progress_and_finishes() {
        let dir = obj_test_dir("p3_async");
        let obj = dir.join("box.obj");
        std::fs::write(
            &obj,
            "v -1 -1 0\nv 1 -1 0\nv 1 1 0\nv -1 1 0\nv -1 -1 2\nv 1 -1 2\nv 1 1 2\nv -1 1 2\n\
             f 1 3 2\nf 1 4 3\nf 5 6 7\nf 5 7 8\nf 1 2 6\nf 1 6 5\nf 2 3 7\nf 2 7 6\n\
             f 3 4 8\nf 3 8 7\nf 4 1 5\nf 4 5 8\n",
        )
        .unwrap();
        let mut state = RoomImportState::default();
        state.path_input = format!("\"{}\"", obj.display());
        state.start_import().expect("后台导入已启动");
        assert!(state.is_importing(), "启动后必须处于导入中");
        // 重复点击必须被拒绝（否则两条流水线会互相踩网格/预检状态）
        assert!(state.start_import().is_err());
        // 进度必须可读
        let p = state.progress_snapshot().expect("进度可读");
        assert!((0.0..=100.0).contains(&p.pct));

        // 等待后台线程收敛（不使用 Bevy 调度器，直接轮询通道）
        let mut done = false;
        for _ in 0..600 {
            let received = state
                .job
                .as_ref()
                .and_then(|j| j.rx.lock().ok().and_then(|rx| rx.try_recv().ok()));
            match received {
                Some(Ok(out)) => {
                    assert_eq!(out.triangles.len(), 12);
                    assert!(!out.render_parts.is_empty());
                    assert!(out.topology.tri_count == 12);
                    state.job = None;
                    state.apply_job_output(out, &mut PreflightOverlay::default());
                    done = true;
                    break;
                }
                Some(Err(e)) => panic!("后台导入失败: {e}"),
                None => std::thread::sleep(std::time::Duration::from_millis(10)),
            }
        }
        assert!(done, "后台导入未在 6 s 内完成");
        assert_eq!(state.revision, 1);
        assert!(!state.is_importing());
        assert!(state.error.is_none());
        assert!(state.status.is_some());
    }

    /// 端到端：`poll_room_import_system` 在真实 Bevy `App` 调度里收敛后台导入，
    /// 并把模式/工具收敛成 `Baker + Navigate`（用户导入完立刻能环视新房间）。
    #[test]
    fn poll_system_applies_background_import_inside_a_bevy_app() {
        use crate::ui::{AppWorkspaceMode, BakerTab, BakerTool, HudState, UiLang};
        let dir = obj_test_dir("p3_poll");
        let obj = dir.join("room.obj");
        std::fs::write(
            &obj,
            "v -1 -1 0\nv 1 -1 0\nv 1 1 0\nv -1 1 0\nv -1 -1 2\nv 1 -1 2\nv 1 1 2\nv -1 1 2\n\
             f 1 3 2\nf 1 4 3\nf 5 6 7\nf 1 2 6\nf 1 6 5\nf 2 3 7\nf 2 7 6\n\
             f 3 4 8\nf 3 8 7\nf 4 1 5\nf 4 5 8\n",
        )
        .unwrap();

        let mut import_state = RoomImportState::default();
        import_state.path_input = format!("\"{}\"", obj.display());
        import_state.start_import().expect("后台导入启动");

        // [HIGH-1] 模拟"用户在 PaintFaces / PlaceElements / RigSpeakers 状态下直接点导入"：
        // 三个开关事先全部打开，导入收敛后它们必须全部变回 false（否则工具条显示 Navigate
        // 而左键仍被刷材质锁死，这是独立评审抓到的高危交互 bug）。
        let mut pre_painter = crate::face_select::FacePainterState::default();
        pre_painter.enabled = true;
        pre_painter.qc_view = true;
        let mut pre_editor = crate::editor::AssemblyEditorState::default();
        pre_editor.enabled = true;
        pre_editor.surface_snap_armed = true;
        let mut pre_elements = crate::acoustic_elements::AcousticElementState::default();
        pre_elements.armed = true;

        let mut app = App::new();
        app.insert_resource(import_state)
            .insert_resource(PreflightOverlay::default())
            .insert_resource(pre_painter)
            .insert_resource(HudState {
                visible: true,
                show_wireframe: true,
                lang: UiLang::En,
                room_title_en: "R".into(),
                room_title_zh: "R".into(),
                room_volume_m3: 1.0,
                room_triangles: 1,
                t60_summary: [0.0; 6],
                clipped_baseline: 0,
                workspace_mode: AppWorkspaceMode::Renderer,
                baker_tool: BakerTool::RigSpeakers,
                baker_tab: BakerTab::Bake,
            })
            .insert_resource(pre_editor)
            .insert_resource(pre_elements)
            .add_systems(Update, poll_room_import_system);

        // 断言基准：导入**之前**确实处于"三个工具全开"的脏状态
        {
            let w = app.world();
            assert!(w.resource::<crate::face_select::FacePainterState>().enabled);
            assert!(w.resource::<crate::editor::AssemblyEditorState>().enabled);
            assert!(w.resource::<crate::acoustic_elements::AcousticElementState>().armed);
        }

        // 轮询若干帧直到后台线程收敛
        let mut applied = false;
        for _ in 0..600 {
            app.update();
            if !app.world().resource::<RoomImportState>().is_importing()
                && app.world().resource::<RoomImportState>().revision > 0
            {
                applied = true;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(applied, "Bevy 调度下后台导入未收敛");

        let st = app.world().resource::<RoomImportState>();
        assert_eq!(st.revision, 1);
        assert!(st.error.is_none());
        assert!(st.pending_painter_data.is_none(), "拓扑必须已被画师接管");

        // 导入完成后：Baker 模式 + Navigate 工具 + 所有编辑开关关闭
        let hud = app.world().resource::<HudState>();
        assert_eq!(hud.workspace_mode, AppWorkspaceMode::Baker);
        assert_eq!(hud.baker_tool, BakerTool::Navigate);
        assert_eq!(hud.baker_tab, BakerTab::Import);
        let elements = app.world().resource::<crate::acoustic_elements::AcousticElementState>();
        assert!(!elements.armed, "[HIGH-1] 新房间导入后构件放置必须已解除");
        let painter = app.world().resource::<crate::face_select::FacePainterState>();
        assert!(
            !painter.enabled,
            "[HIGH-1] 新房间导入后左键必须能立刻自由环视（不得残留刷材质）"
        );
        assert!(painter.selection.is_empty());
        assert!(!painter.qc_view, "[HIGH-1] 旧房间的伪彩 QC 必须关闭");
        assert_eq!(painter.tri_count(), 11);
        // 有缝隙的夹具 ⇒ 预检叠加自动打开
        let overlay = app.world().resource::<PreflightOverlay>();
        assert!(overlay.visible);
        assert!(!overlay.report.as_ref().unwrap().is_watertight);

        // 三个编辑开关必须同时为 false（HIGH-1 的核心断言）
        let editor = app.world().resource::<crate::editor::AssemblyEditorState>();
        assert!(!editor.enabled, "[HIGH-1] 新房间导入后装配编辑器必须关闭");
        assert!(!editor.surface_snap_armed, "[HIGH-1] 表面吸附必须解除");
    }

    /// [HIGH-2] 重标定（mm/cm/m 或 Y-up/Z-up）后，画师网格的顶点必须跟着变，
    /// 否则面材质会被刷到"旧单位/旧轴向"的位置上。
    #[test]
    fn retransform_rebuilds_face_painter_geometry_to_the_new_scale() {
        let dir = obj_test_dir("p3_retransform_painter");
        let obj = dir.join("room.obj");
        // 米制 Z-up 的 2×2×2 盒子
        std::fs::write(
            &obj,
            "v -1 -1 0\nv 1 -1 0\nv 1 1 0\nv -1 1 0\nv -1 -1 2\nv 1 -1 2\nv 1 1 2\nv -1 1 2\n\
             f 1 3 2\nf 1 4 3\nf 5 6 7\nf 5 7 8\nf 1 2 6\nf 1 6 5\nf 2 3 7\nf 2 7 6\n\
             f 3 4 8\nf 3 8 7\nf 4 1 5\nf 4 5 8\n",
        )
        .unwrap();

        let mut state = RoomImportState::default();
        let mut overlay = PreflightOverlay::default();
        state.path_input = format!("\"{}\"", obj.display());
        state.import(&mut overlay).expect("导入成功");

        let mut painter = crate::face_select::FacePainterState::default();
        state.flush_painter(&mut painter);
        assert_eq!(painter.tri_count(), 12);
        assert_eq!(painter.vertices.len(), 8);
        // [HIGH-4] 重标定之前刷自定义 6 段材料并产生撤销历史，重标定后必须完整保留！
        let custom_mat = crate::face_select::FaceMaterial::new(
            "CustomAbsorber",
            [0.21, 0.34, 0.55, 0.72, 0.81, 0.88],
            [0.15, 0.20, 0.25, 0.30, 0.35, 0.40],
        );
        painter.selection = vec![0, 1, 2];
        painter.brush_material = custom_mat.clone();
        painter.assign_to_selection();
        assert_eq!(painter.material_of_tri(0), Some(&custom_mat));
        assert_eq!(painter.material_of_tri(2), Some(&custom_mat));
        assert_eq!(painter.material_of_tri(5), None);
        assert!(!painter.undo_stack.is_empty(), "赋值后应产生撤销历史");
        let undo_len_before = painter.undo_stack.len();

        // 初始：米制 ⇒ x ∈ [-1, 1]
        let x0 = painter.vertices.iter().map(|p| p[0]).fold(f64::MAX, f64::min);
        assert!((x0 + 1.0).abs() < 1e-6, "米制导入后画师 x_min 应为 -1");

        // 切到厘米：`--units cm` 表示源文件以厘米记录 ⇒ 世界坐标 ÷100，画师顶点必须同步 ÷100
        state.unit_scale = UnitScale::Centimetre;
        assert!(state.retransform(&mut overlay), "单位真正变化时必须返回 true");
        assert!(
            state.pending_painter_data.is_some(),
            "重标定必须准备好新的画师几何"
        );
        state.flush_painter(&mut painter);
        let x0_cm = painter.vertices.iter().map(|p| p[0]).fold(f64::MAX, f64::min);
        let x1_cm = painter.vertices.iter().map(|p| p[0]).fold(f64::MIN, f64::max);
        assert!(
            (x0_cm + 0.01).abs() < 1e-9,
            "厘米重标定后画师 x_min 应为 -0.01 m，实际 {x0_cm}"
        );
        assert!((x1_cm - 0.01).abs() < 1e-9);
        assert_eq!(painter.tri_count(), 12, "拓扑量不变（只换坐标）");
        // [HIGH-4] 已刷自定义 6 段材料、选区与撤销栈必须 100% 存活
        assert_eq!(
            painter.material_of_tri(0),
            Some(&custom_mat),
            "单位重标定不得销毁已刷面材质"
        );
        assert_eq!(painter.material_of_tri(2), Some(&custom_mat));
        assert_eq!(painter.selection, vec![0, 1, 2], "重标定应保留当前选区");
        assert_eq!(
            painter.undo_stack.len(),
            undo_len_before,
            "重标定不得清空撤销历史"
        );

        // 画师顶点必须与 3D 房间模型逐点一致（同一份 positions）
        let model = state.imported.as_ref().unwrap();
        assert_eq!(painter.vertices.len(), model.positions.len());
        for (a, b) in painter.vertices.iter().zip(model.positions.iter()) {
            assert!((a[0] - b[0]).abs() < 1e-12);
            assert!((a[1] - b[1]).abs() < 1e-12);
            assert!((a[2] - b[2]).abs() < 1e-12);
        }

        // 再切 Y-up → Z-up：轴向改变同样必须重建，同时保留材质与撤销栈
        state.source_up = SourceUpAxis::YUp;
        assert!(state.retransform(&mut overlay), "轴向变化必须返回 true");
        state.flush_painter(&mut painter);
        let model = state.imported.as_ref().unwrap();
        let x0_y = painter.vertices.iter().map(|p| p[0]).fold(f64::MAX, f64::min);
        let y0_y = painter.vertices.iter().map(|p| p[1]).fold(f64::MAX, f64::min);
        assert!(
            (x0_y + 0.02).abs() < 1e-9,
            "Y-up 重标定后 x_min 应为 -0.02，实际 {x0_y}"
        );
        assert!(
            (y0_y + 0.01).abs() < 1e-9,
            "Y-up 重标定后 y_min 应为 -0.01，实际 {y0_y}"
        );
        assert_eq!(
            painter.material_of_tri(0),
            Some(&custom_mat),
            "轴向重标定不得销毁已刷面材质"
        );
        assert_eq!(painter.undo_stack.len(), undo_len_before);
        // 撤销仍可正常工作！
        assert!(painter.undo(), "重标定后 Undo 必须仍然可用");
        assert_eq!(painter.material_of_tri(0), None, "Undo 后应退回未赋值");
        assert!(painter.redo(), "重标定后 Redo 必须仍然可用");
        assert_eq!(painter.material_of_tri(0), Some(&custom_mat));
        for (a, b) in painter.vertices.iter().zip(model.positions.iter()) {
            assert!(
                (a[0] - b[0]).abs() < 1e-12,
                "画师顶点必须与 3D 房间完全一致"
            );
            assert!((a[1] - b[1]).abs() < 1e-12);
            assert!((a[2] - b[2]).abs() < 1e-12);
        }

        // 未改变时不得重建（避免无意义的拓扑重建与选区清空）
        assert!(!state.retransform(&mut overlay));
        assert!(state.pending_painter_data.is_none());
    }
}
