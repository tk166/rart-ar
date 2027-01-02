//! Phase 3C —— 参数化声学构件（吸声体 `AbsorberBlock` / 扩散-吸声挡板 `AcousticBaffle`）、
//! `avian3d::SpatialQuery` 表面吸附、程序化 3D PBR 渲染与**水密 12 三角形包围盒 JSON 导出**
//! （严格沿表面法向 `+2 mm` 偏移，消除共面 Z-fighting 与 `SideAnalyzer` 退化）。
//!
//! 导出的 `acoustic_elements.json` 由 `rart-baker --extra-elements` 在构建 BVH/ART 之前合并进
//! 房间网格，因此每个构件必须是**闭合、外向绕序、零开放边界/零非流形/零退化**的实体。

use std::path::Path;

use avian3d::prelude::*;
use bevy::prelude::*;
use serde::{Deserialize, Serialize};

use crate::coords::{bevy_to_rart_vec3, rart_to_bevy_vec3};
use crate::constraints::{AvianRoomQuery, RoomSurfaceQuery};
use crate::face_select::{AcousticPreset, FaceMaterial, BAND_HZ};
use crate::import::{analyze_mesh_preflight, MeshPreflightReport};

/// 构件背离背衬表面的强制偏移（m）：2 mm，消除共面 Z-fighting 与侧向分析退化。
pub const WALL_CLEARANCE_M: f64 = 0.002;

/// 吸声体空气层上限（m）。
pub const MAX_AIR_GAP_M: f64 = 0.30;

/// 导出 JSON schema 版本（与 `rart-baker --extra-elements` 约定一致）。
pub const ELEMENTS_SCHEMA_VERSION: u32 = 1;

// ───────────────────────────── 枚举 ─────────────────────────────

    /// A/B 场景分组（现场试听对比：A 现状 / B 改造后）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum AbGroup {
    #[default]
    A,
    B,
    Both,
}

impl AbGroup {
    pub const ALL: [Self; 3] = [Self::A, Self::B, Self::Both];

    pub fn id(self) -> &'static str {
        match self {
            Self::A => "A",
            Self::B => "B",
            Self::Both => "both",
        }
    }

    pub fn label(self, is_zh: bool) -> &'static str {
        match (self, is_zh) {
            (Self::A, true) => "A 组（现状）",
            (Self::B, true) => "B 组（改造）",
            (Self::Both, true) => "A+B 组（共用）",
            (Self::A, false) => "Group A (as-is)",
            (Self::B, false) => "Group B (treated)",
            (Self::Both, false) => "A+B (shared)",
        }
    }

    /// 该构件是否参与指定的烘焙场景。
    #[inline]
    pub fn active_in(self, scenario: Self) -> bool {
        matches!(self, Self::Both) || self == scenario
    }

    /// JSON / CLI 反查（供外部工具与手写脚本使用）。
    #[allow(dead_code)]
    pub fn from_id(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "a" => Some(Self::A),
            "b" => Some(Self::B),
            "both" | "a+b" | "ab" => Some(Self::Both),
            _ => None,
        }
    }
}

/// 构件类型。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ElementKind {
    /// 吸声体（墙面平贴 / 吊顶云板 / 墙角低频陷阱）。
    #[default]
    AbsorberBlock,
    /// 挡板（落地或吊挂，正/背/侧独立材质）。
    AcousticBaffle,
}

impl ElementKind {
    pub const ALL: [Self; 2] = [Self::AbsorberBlock, Self::AcousticBaffle];

    pub fn id(self) -> &'static str {
        match self {
            Self::AbsorberBlock => "absorber_block",
            Self::AcousticBaffle => "acoustic_baffle",
        }
    }

    pub fn label(self, is_zh: bool) -> &'static str {
        match (self, is_zh) {
            (Self::AbsorberBlock, true) => "吸声体 (Absorber)",
            (Self::AbsorberBlock, false) => "Absorber Block",
            (Self::AcousticBaffle, true) => "声学挡板 (Baffle)",
            (Self::AcousticBaffle, false) => "Acoustic Baffle",
        }
    }

    /// 该类型支持的安装方式。
    pub fn allowed_mounts(self) -> &'static [MountMode] {
        match self {
            Self::AbsorberBlock => &[
                MountMode::WallFlush,
                MountMode::CeilingCloud,
                MountMode::CornerTrap,
            ],
            Self::AcousticBaffle => &[MountMode::FloorStanding, MountMode::CeilingSuspended],
        }
    }

    /// JSON / CLI 反查（供外部工具与手写脚本使用）。
    #[allow(dead_code)]
    #[inline]
    pub fn from_id(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "absorber_block" | "absorber" | "block" => Some(Self::AbsorberBlock),
            "acoustic_baffle" | "baffle" => Some(Self::AcousticBaffle),
            _ => None,
        }
    }
}

/// 安装方式。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum MountMode {
    /// 墙面平贴（法向即背衬法向）。
    #[default]
    WallFlush,
    /// 吊顶云板（悬挂钢丝 + 空气层）。
    CeilingCloud,
    /// 墙角低频陷阱（自动探测两面墙交线）。
    CornerTrap,
    /// 落地挡板（带底板 + 偏航角）。
    FloorStanding,
    /// 吊挂挡板（钢丝悬挂）。
    CeilingSuspended,
}

impl MountMode {
    /// 全部安装方式（外部工具遍历 / 文档生成）。
    #[allow(dead_code)]
    pub const ALL: [Self; 5] = [
        Self::WallFlush,
        Self::CeilingCloud,
        Self::CornerTrap,
        Self::FloorStanding,
        Self::CeilingSuspended,
    ];

    pub fn id(self) -> &'static str {
        match self {
            Self::WallFlush => "wall_flush",
            Self::CeilingCloud => "ceiling_cloud",
            Self::CornerTrap => "corner_trap",
            Self::FloorStanding => "floor_standing",
            Self::CeilingSuspended => "ceiling_suspended",
        }
    }

    pub fn label(self, is_zh: bool) -> &'static str {
        match (self, is_zh) {
            (Self::WallFlush, true) => "墙面平贴",
            (Self::CeilingCloud, true) => "吊顶云板",
            (Self::CornerTrap, true) => "墙角低频陷阱",
            (Self::FloorStanding, true) => "落地挡板",
            (Self::CeilingSuspended, true) => "吊挂挡板",
            (Self::WallFlush, false) => "Wall Flush",
            (Self::CeilingCloud, false) => "Ceiling Cloud",
            (Self::CornerTrap, false) => "Corner Trap",
            (Self::FloorStanding, false) => "Floor Standing",
            (Self::CeilingSuspended, false) => "Ceiling Suspended",
        }
    }

    /// JSON / CLI 反查（供外部工具与手写脚本使用）。
    #[allow(dead_code)]
    #[inline]
    pub fn from_id(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "wall_flush" | "wall" => Some(Self::WallFlush),
            "ceiling_cloud" | "cloud" => Some(Self::CeilingCloud),
            "corner_trap" | "corner" => Some(Self::CornerTrap),
            "floor_standing" | "floor" => Some(Self::FloorStanding),
            "ceiling_suspended" | "suspended" => Some(Self::CeilingSuspended),
            _ => None,
        }
    }

    /// 是否需要钢丝悬挂（3D 渲染画钢丝、baker 无需处理）。
    #[inline]
    pub fn has_wires(self) -> bool {
        matches!(
            self,
            Self::CeilingCloud | Self::CeilingSuspended
        )
    }
}

// ───────────────────────────── 构件 ─────────────────────────────

/// 参数化声学构件（可序列化进 `rart_project.json`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AcousticElement {
    pub id: String,
    #[serde(default)]
    pub label: String,
    pub kind: ElementKind,
    pub mount: MountMode,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub ab_group: AbGroup,
    /// 几何中心（RART m）——前表面中心在同一法向高度上。
    pub center: [f64; 3],
    /// 背衬表面外法向（指向房间内部，单位向量）。
    pub normal: [f64; 3],
    /// 上方向提示（仅用于构造正交标架，可为空）。
    #[serde(default)]
    pub up_hint: [f64; 3],
    pub width_m: f64,
    pub height_m: f64,
    pub thickness_m: f64,
    /// 背衬表面与构件背面之间的空气层（0..=0.30 m）。
    #[serde(default)]
    pub air_gap_m: f64,
    /// 前表面 6 段材料。
    pub front: FaceMaterial,
    /// 背面 6 段材料（挡板独立可调；吸声体默认与正面相同）。
    #[serde(default)]
    pub back: FaceMaterial,
    /// 侧面 6 段材料。
    #[serde(default)]
    pub side: FaceMaterial,
    /// 落地挡板偏航角（度，仅 `FloorStanding` 使用）。
    #[serde(default)]
    pub yaw_deg: f64,
}

fn default_true() -> bool {
    true
}

impl Default for AcousticElement {
    fn default() -> Self {
        Self::absorber(MountMode::WallFlush, [0.0, 0.0, 1.0], [0.0, 0.0, -1.0])
    }
}

impl AcousticElement {
    fn base(id: impl Into<String>, kind: ElementKind, mount: MountMode) -> Self {
        let mat = FaceMaterial::from_preset(AcousticPreset::MineralWool);
        Self {
            id: id.into(),
            label: String::new(),
            kind,
            mount,
            enabled: true,
            ab_group: AbGroup::B,
            center: [0.0, 0.0, 1.0],
            normal: [0.0, 0.0, 1.0],
            up_hint: [0.0, 0.0, 1.0],
            width_m: 1.2,
            height_m: 0.6,
            thickness_m: 0.10,
            air_gap_m: 0.05,
            front: mat.clone(),
            back: mat.clone(),
            side: mat,
            yaw_deg: 0.0,
        }
    }

    /// 构造吸声体（`WallFlush` / `CeilingCloud` / `CornerTrap`）。
    pub fn absorber(mount: MountMode, center: [f64; 3], normal: [f64; 3]) -> Self {
        let mut e = Self::base("absorber", ElementKind::AbsorberBlock, mount);
        e.center = center;
        e.normal = normal;
        match mount {
            MountMode::CeilingCloud => {
                e.width_m = 1.8;
                e.height_m = 0.9;
                e.thickness_m = 0.10;
                e.air_gap_m = 0.20;
                e.front = FaceMaterial::from_preset(AcousticPreset::MineralWool);
                e.back = e.front.clone();
                e.side = e.front.clone();
            }
            MountMode::CornerTrap => {
                e.width_m = 0.6;
                e.height_m = 1.8;
                e.thickness_m = 0.30;
                e.air_gap_m = 0.10;
                e.front = FaceMaterial::from_preset(AcousticPreset::BassTrap);
                e.back = e.front.clone();
                e.side = e.front.clone();
            }
            _ => {
                e.width_m = 1.2;
                e.height_m = 0.6;
                e.thickness_m = 0.08;
                e.air_gap_m = 0.05;
                e.front = FaceMaterial::from_preset(AcousticPreset::MineralWool);
                e.back = e.front.clone();
                e.side = e.front.clone();
            }
        }
        e
    }

    /// 构造挡板（`FloorStanding` / `CeilingSuspended`），正/背/侧材质独立。
    pub fn baffle(mount: MountMode, center: [f64; 3], normal: [f64; 3]) -> Self {
        let mut e = Self::base("baffle", ElementKind::AcousticBaffle, mount);
        e.center = center;
        e.normal = normal;
        e.width_m = 1.2;
        e.height_m = 1.8;
        e.thickness_m = 0.10;
        e.air_gap_m = 0.0;
        e.front = FaceMaterial::from_preset(AcousticPreset::MineralWool);
        e.back = FaceMaterial::from_preset(AcousticPreset::BassTrap);
        e.side = FaceMaterial::from_preset(AcousticPreset::WoodSlats);
        e
    }

    /// 参数合法化（厚度/尺寸/空气层夹紧到工程可实施范围）。
    pub fn clamp_params(&mut self) {
        self.width_m = self.width_m.clamp(0.10, 6.0);
        self.height_m = self.height_m.clamp(0.10, 4.0);
        let t_lo = match self.kind {
            ElementKind::AbsorberBlock => 0.02,
            ElementKind::AcousticBaffle => 0.05,
        };
        self.thickness_m = self.thickness_m.clamp(t_lo, 0.60);
        self.air_gap_m = self.air_gap_m.clamp(0.0, MAX_AIR_GAP_M);
        if self.kind == ElementKind::AcousticBaffle {
            // 挡板不贴墙：空气层无意义
            self.air_gap_m = 0.0;
        }
        for v in [&mut self.center, &mut self.normal, &mut self.up_hint] {
            for c in v.iter_mut() {
                if !c.is_finite() {
                    *c = 0.0;
                }
            }
        }
        let n = self.normal;
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        self.normal = if len > 1e-9 {
            [n[0] / len, n[1] / len, n[2] / len]
        } else {
            [0.0, 0.0, 1.0]
        };
        if !self.yaw_deg.is_finite() {
            self.yaw_deg = 0.0;
        }
        // 安装方式必须与类型匹配
        if !self.kind.allowed_mounts().contains(&self.mount) {
            self.mount = self.kind.allowed_mounts()[0];
        }
        self.front.clamp();
        self.back.clamp();
        self.side.clamp();
    }

    /// 正交标架 `(right, up, normal)`（右手系，`normal × right = up`）。
    pub fn frame(&self) -> ([f64; 3], [f64; 3], [f64; 3]) {
        let n = self.normal;
        let mut hint = self.up_hint;
        let hlen = (hint[0] * hint[0] + hint[1] * hint[1] + hint[2] * hint[2]).sqrt();
        if hlen < 1e-9 || (n[0] * hint[0] + n[1] * hint[1] + n[2] * hint[2]).abs() > 0.95 {
            // 法向接近竖直时改用 +Y 作为 up 提示
            hint = [0.0, 1.0, 0.0];
            if (n[0] * hint[0] + n[1] * hint[1] + n[2] * hint[2]).abs() > 0.95 {
                hint = [1.0, 0.0, 0.0];
            }
        } else {
            hint = [hint[0] / hlen, hint[1] / hlen, hint[2] / hlen];
        }
        let cross = |a: [f64; 3], b: [f64; 3]| {
            [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ]
        };
        let norm = |v: [f64; 3]| {
            let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            if l > 1e-12 {
                [v[0] / l, v[1] / l, v[2] / l]
            } else {
                [1.0, 0.0, 0.0]
            }
        };
        let right = norm(cross(hint, n));
        let up = norm(cross(n, right));
        (right, up, n)
    }

    /// 生成水密 12 三角形板式包围盒（含 `+2 mm` 背衬间隙与空气层）。
    pub fn geometry(&self) -> ElementGeometry {
        let (r, u, n) = self.frame();
        let hw = self.width_m * 0.5;
        let hh = self.height_m * 0.5;
        // 背面距背衬表面的距离 = 空气层 + 2 mm 强制间隙
        let d_back = self.air_gap_m + WALL_CLEARANCE_M;
        let d_front = d_back + self.thickness_m;
        let mut positions = Vec::with_capacity(8);
        // 0..=3 背面（-n 侧），4..=7 前表面（+n 侧）
        for (d, _tag) in [(d_back, "back"), (d_front, "front")] {
            for (sx, sy) in [(-1.0f64, -1.0f64), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                positions.push([
                    self.center[0] + r[0] * hw * sx + u[0] * hh * sy + n[0] * d,
                    self.center[1] + r[1] * hw * sx + u[1] * hh * sy + n[1] * d,
                    self.center[2] + r[2] * hw * sx + u[2] * hh * sy + n[2] * d,
                ]);
            }
        }
        // 12 三角形，全部外向绕序（正面 +n、背面 -n、四侧 ±r/±u）
        let front = vec![[4usize, 5, 6], [4, 6, 7]];
        let back = vec![[0usize, 2, 1], [0, 3, 2]];
        let sides = vec![
            // bottom (-u)
            [0usize, 1, 5],
            [0, 5, 4],
            // top (+u)
            [3, 6, 2],
            [3, 7, 6],
            // left (-r)
            [0, 7, 3],
            [0, 4, 7],
            // right (+r)
            [1, 2, 6],
            [1, 6, 5],
        ];
        let mut triangles: Vec<[usize; 3]> = Vec::with_capacity(12);
        triangles.extend_from_slice(&front);
        triangles.extend_from_slice(&back);
        triangles.extend_from_slice(&sides);
        ElementGeometry {
            positions,
            triangles,
            front_idx: vec![0, 1],
            back_idx: vec![2, 3],
            side_idx: (4..12).collect(),
        }
    }

    /// 预检报告（Gate 3：必须 `is_watertight == true` 且零开放/非流形/退化）。
    pub fn preflight(&self) -> MeshPreflightReport {
        let g = self.geometry();
        analyze_mesh_preflight(&g.positions, &g.triangles)
    }

    /// 体积（m³）。
    pub fn volume_m3(&self) -> f64 {
        self.width_m * self.height_m * self.thickness_m
    }

    /// 外表面面积（m²，仅用于统计：不扣除粘贴面）。
    pub fn surface_area_m2(&self) -> f64 {
        let (w, h, t) = (self.width_m, self.height_m, self.thickness_m);
        2.0 * (w * h + w * t + h * t)
    }

    /// 有效吸声面面积（前表面，m²）。
    pub fn face_area_m2(&self) -> f64 {
        self.width_m * self.height_m
    }

    /// 6 段等效吸声量（赛宾 m²，前表面计权 + 背面 + 侧面近似）。
    pub fn absorption_by_band(&self) -> [f64; 6] {
        let front = self.face_area_m2();
        let back = front;
        let side = 2.0 * (self.width_m + self.height_m) * self.thickness_m;
        std::array::from_fn(|i| {
            self.front.alpha[i] as f64 * front
                + self.back.alpha[i] as f64 * back
                + self.side.alpha[i] as f64 * side
        })
    }

    /// 三个面区的 6 段材料（导出 JSON 使用）。
    pub fn face_materials(&self) -> [(&'static str, &FaceMaterial); 3] {
        [("front", &self.front), ("back", &self.back), ("side", &self.side)]
    }

    /// 构件中心到背衬表面的距离（含 2 mm 间隙），用于 HUD 校验显示。
    pub fn wall_clearance_m(&self) -> f64 {
        self.air_gap_m + WALL_CLEARANCE_M
    }
}

/// 构件板式包围盒几何（8 顶点 / 12 三角形 + 三个面区分组）。
#[derive(Debug, Clone, PartialEq)]
pub struct ElementGeometry {
    pub positions: Vec<[f64; 3]>,
    pub triangles: Vec<[usize; 3]>,
    /// 前表面三角形索引（`triangles` 下标）。
    pub front_idx: Vec<usize>,
    pub back_idx: Vec<usize>,
    pub side_idx: Vec<usize>,
}

impl ElementGeometry {
}

// ───────────────────────────── 表面吸附 ─────────────────────────────

/// 表面命中结果（RART 空间）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceHit {
    pub point_rart: [f64; 3],
    pub normal_rart: [f64; 3],
    pub distance: f32,
}

/// 沿射线做房间壳体吸附（`GameLayer::RoomShell` 严格过滤）。
pub fn snap_surface(
    query: &dyn RoomSurfaceQuery,
    origin_bevy: Vec3,
    dir_bevy: Dir3,
    max_dist: f32,
) -> Option<SurfaceHit> {
    let (distance, normal) = query.cast_ray(origin_bevy, dir_bevy, max_dist)?;
    let point = origin_bevy + *dir_bevy * distance;
    Some(SurfaceHit {
        point_rart: bevy_to_rart_vec3(point),
        normal_rart: bevy_to_rart_vec3(normal),
        distance,
    })
}

/// 运行时便捷封装：由 `avian3d::SpatialQuery` 吸附房间表面。
pub fn snap_surface_avian(
    spatial_query: &SpatialQuery,
    origin_bevy: Vec3,
    dir_bevy: Dir3,
    max_dist: f32,
) -> Option<SurfaceHit> {
    let q = AvianRoomQuery(spatial_query);
    snap_surface(&q, origin_bevy, dir_bevy, max_dist)
}

/// 墙角探测：从命中点沿切线方向扫描相邻垂直墙，返回 `(角落点, 角平分法向)`。
///
/// `cast` 为纯射线闭包 `(origin, dir, max_dist) -> Option<(distance, outward_normal)>`，
/// 与 `RoomSurfaceQuery::cast_ray` 同构，便于无物理世界的单元测试。
pub fn detect_corner(
    hit_point: Vec3,
    hit_normal: Vec3,
    cast: &dyn Fn(Vec3, Dir3, f32) -> Option<(f32, Vec3)>,
) -> Option<(Vec3, Vec3)> {
    let n = hit_normal.normalize_or(Vec3::Y);
    // 墙面法向的水平切线方向
    let up = Vec3::Y;
    let tangent = up.cross(n).normalize_or(Vec3::X);
    let mut best: Option<(f32, Vec3, Vec3)> = None;
    for sign in [1.0f32, -1.0] {
        let dir = Dir3::new(tangent * sign).ok()?;
        if let Some((dist, other_n)) = cast(hit_point, dir, 1.2) {
            let on = other_n.normalize_or(Vec3::ZERO);
            // 相邻墙必须与当前墙近似垂直
            if on.dot(n).abs() < 0.35 && (0.05..=1.2).contains(&dist) {
                if best.map(|(bd, _, _)| dist < bd).unwrap_or(true) {
                    best = Some((dist, hit_point + *dir * dist, on));
                }
            }
        }
    }
    let (dist, corner_pt, other_n) = best?;
    let bisector = (n + other_n).normalize_or(n);
    // 构件中心从墙面退到角落点：角落点 + 角平分法向 * 0.5 * 半宽
    let _ = dist;
    Some((corner_pt, bisector))
}

// ───────────────────────────── 状态资源 ─────────────────────────────

/// 声学构件编辑状态（HUD「声学构件」面板）。
#[derive(Resource)]
pub struct AcousticElementState {
    pub elements: Vec<AcousticElement>,
    pub selected: Option<usize>,
    pub spawn_kind: ElementKind,
    pub spawn_mount: MountMode,
    pub spawn_preset: AcousticPreset,
    pub armed: bool,
    pub show_wires: bool,
    pub status: Option<String>,
    pub error: Option<String>,
    pub revision: u64,
    next_id: u64,
}

impl Default for AcousticElementState {
    fn default() -> Self {
        Self {
            elements: Vec::new(),
            selected: None,
            spawn_kind: ElementKind::AbsorberBlock,
            spawn_mount: MountMode::WallFlush,
            spawn_preset: AcousticPreset::MineralWool,
            armed: false,
            show_wires: true,
            status: None,
            error: None,
            revision: 1,
            next_id: 1,
        }
    }
}

impl AcousticElementState {
    fn new_id(&mut self) -> String {
        let id = format!("el_{:03}", self.next_id);
        self.next_id += 1;
        id
    }

    /// 在表面命中点新增构件（自动法向 + 2 mm 间隙吸附）。
    pub fn add_element(&mut self, hit: SurfaceHit) -> usize {
        let mut el = match self.spawn_kind {
            ElementKind::AbsorberBlock => {
                AcousticElement::absorber(self.spawn_mount, hit.point_rart, hit.normal_rart)
            }
            ElementKind::AcousticBaffle => {
                AcousticElement::baffle(self.spawn_mount, hit.point_rart, hit.normal_rart)
            }
        };
        el.id = self.new_id();
        el.label = format!(
            "{} {}",
            el.kind.label(false),
            self.elements.len() + 1
        );
        // 构件中心 = 命中点 + 法向 * (间隙 + 空气层 + 半厚)
        let mut preset = FaceMaterial::from_preset(self.spawn_preset);
        preset.clamp();
        el.front = preset.clone();
        el.back = preset.clone();
        el.side = preset;
        el.clamp_params();
        let (_r, _u, n) = el.frame();
        let offset = WALL_CLEARANCE_M + el.air_gap_m + el.thickness_m * 0.5;
        el.center = [
            hit.point_rart[0] + n[0] * offset,
            hit.point_rart[1] + n[1] * offset,
            hit.point_rart[2] + n[2] * offset,
        ];
        self.elements.push(el);
        self.selected = Some(self.elements.len() - 1);
        self.revision += 1;
        self.status = Some(format!(
            "已放置构件 #{}（{}）",
            self.elements.len(),
            self.elements[self.elements.len() - 1].kind.label(false)
        ));
        self.elements.len() - 1
    }

    /// 删除选中构件。
    pub fn remove_selected(&mut self) -> bool {
        let Some(idx) = self.selected else {
            return false;
        };
        if idx >= self.elements.len() {
            self.selected = None;
            return false;
        }
        self.elements.remove(idx);
        self.selected = if self.elements.is_empty() {
            None
        } else {
            Some(idx.min(self.elements.len() - 1))
        };
        self.revision += 1;
        self.status = Some("已删除构件".into());
        true
    }

    /// 复制选中构件（沿切向偏移 0.1 m，形成数组）。
    pub fn duplicate_selected(&mut self) -> Option<usize> {
        let idx = self.selected?;
        let mut copy = self.elements.get(idx)?.clone();
        let (r, _u, _n) = copy.frame();
        copy.center = [
            copy.center[0] + r[0] * (copy.width_m + 0.05),
            copy.center[1] + r[1] * (copy.width_m + 0.05),
            copy.center[2] + r[2] * (copy.width_m + 0.05),
        ];
        copy.id = self.new_id();
        copy.label = format!("{} (copy)", copy.label);
        self.elements.push(copy);
        self.selected = Some(self.elements.len() - 1);
        self.revision += 1;
        Some(self.elements.len() - 1)
    }

    /// 启用并参与指定 A/B 场景的构件。
    pub fn active_elements(&self, scenario: AbGroup) -> Vec<&AcousticElement> {
        self.elements
            .iter()
            .filter(|e| e.enabled && e.ab_group.active_in(scenario))
            .collect()
    }

    /// 构件总数 / 启用数摘要。
    pub fn summary(&self, is_zh: bool) -> String {
        let enabled: Vec<&AcousticElement> = self.elements.iter().filter(|e| e.enabled).collect();
        let area: f64 = enabled.iter().map(|e| e.face_area_m2()).sum();
        if is_zh {
            format!(
                "{} 个构件（{} 启用）· 有效面积 {:.2} m²",
                self.elements.len(),
                enabled.len(),
                area
            )
        } else {
            format!(
                "{} elements ({} enabled) · active area {:.2} m²",
                self.elements.len(),
                enabled.len(),
                area
            )
        }
    }

    /// 构件总吸声量（6 段赛宾 m²）。
    pub fn total_absorption_by_band(&self) -> [f64; 6] {
        let mut out = [0.0f64; 6];
        for e in &self.elements {
            if !e.enabled {
                continue;
            }
            let a = e.absorption_by_band();
            for i in 0..6 {
                out[i] += a[i];
            }
        }
        out
    }

    /// 导出 `acoustic_elements.json`（`rart-baker --extra-elements` 契约），
    /// 并按 `face_materials.json` 同样的方式绑定 OBJ 指纹（M3-ar）。
    pub fn elements_json_with_fingerprint(
        &self,
        obj_fnv1a64: Option<&str>,
    ) -> serde_json::Value {
        elements_to_json_with_fingerprint(&self.elements, obj_fnv1a64)
    }

    /// 写出 `acoustic_elements.json`，并（可选）写入 `"obj_fnv1a64"` 内容绑定。
    ///
    /// M3-ar：与 `face_materials.json` 一致——同一份 OBJ 导出时，两份边车 JSON 都带上
    /// 该 OBJ 的 FNV-1a64，baker 与审计流程可以校验"这些构件/材质配的是哪一个网格"。
    pub fn export_json_with_fingerprint(
        &self,
        path: &Path,
        obj_fnv1a64: Option<&str>,
    ) -> Result<(), String> {
        let json =
            serde_json::to_string_pretty(&self.elements_json_with_fingerprint(obj_fnv1a64))
            .map_err(|e| format!("序列化 acoustic_elements.json 失败: {e}"))?;
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("创建目录 {} 失败: {e}", parent.display()))?;
            }
        }
        std::fs::write(path, json)
            .map_err(|e| format!("写出 {} 失败: {e}", path.display()))
    }
}

// ───────────────────────────── JSON 导出 ─────────────────────────────

fn material_json(m: &FaceMaterial) -> serde_json::Value {
    // 与 `rart-baker --extra-elements` / `--face-materials` 内联材料内联 schema 严格一致：
    // `{"alpha":[6],"scatter":[6]}`（散射键为 `scatter`，非 `scattering`）
    serde_json::json!({
        "alpha": m.alpha,
        "scatter": m.scattering,
    })
}

/// 构件列表 → `rart-baker --extra-elements` JSON。
///
/// # 与 Workstream 3B（`p3b-baker-impl`）确认的字段契约
/// ```text
/// {"elements":[{"kind":"absorber_block"|"acoustic_baffle","id","enabled",
///   "ab_group":"A"|"B"|"both","center":[x,y,z],"right":[...],"up":[...],"normal":[...],
///   "width_m","height_m","thickness_m","air_gap_m","yaw_deg",
///   "front_mat"/"back_mat"/"side_mat": {"alpha":[6],"scatter":[6]} | "material": 同 front}]}
/// ```
/// baker 自己按 `air_gap_m + 2 mm` 沿 `+normal` 生成 8 顶点 / 12 三角形 / 6 patch 的水密盒，
/// 因此这里只发送参数化定义（几何由双方共用同一算法，`AcousticElement::geometry()` 与之等价）。
pub fn elements_to_json(elements: &[AcousticElement]) -> serde_json::Value {
    let mut total_volume = 0.0;
    let mut total_area = 0.0;
    let items: Vec<serde_json::Value> = elements
        .iter()
        .map(|e| {
            total_volume += e.volume_m3();
            total_area += e.surface_area_m2();
            let (r, u, n) = e.frame();
            serde_json::json!({
                "id": e.id,
                "kind": e.kind.id(),
                "enabled": e.enabled,
                "ab_group": e.ab_group.id(),
                "center": e.center,
                "right": r,
                "up": u,
                "normal": n,
                "width_m": e.width_m,
                "height_m": e.height_m,
                "thickness_m": e.thickness_m,
                "air_gap_m": e.air_gap_m,
                "yaw_deg": e.yaw_deg,
                // 三面区独立材料（内联 6 段系数，baker 无需查表即可直接使用）
                "material": material_json(&e.front),
                "front_mat": material_json(&e.front),
                "back_mat": material_json(&e.back),
                "side_mat": material_json(&e.side),
            })
        })
        .collect();
    serde_json::json!({
        "schema_version": ELEMENTS_SCHEMA_VERSION,
        "band_centers_hz": BAND_HZ,
        "elements": items,
        "totals": {
            "count": elements.len(),
            "volume_m3": total_volume,
            "surface_area_m2": total_area,
        },
    })
}

/// 构件列表 → `--extra-elements` JSON，并可选写入 `"obj_fnv1a64"` 内容绑定。
///
/// M3-ar：与 `face_materials.json` 的 `obj_fnv1a64` 字段保持同一语义——同一份 OBJ
/// 导出的两份边车 JSON 携带同一个指纹，baker / 审计可校验绑定关系。
/// `None` 时输出与 [`elements_to_json`] 完全一致（向后兼容）。
pub fn elements_to_json_with_fingerprint(
    elements: &[AcousticElement],
    obj_fnv1a64: Option<&str>,
) -> serde_json::Value {
    let mut data = elements_to_json(elements);
    if let Some(hash) = obj_fnv1a64 {
        data["obj_fnv1a64"] = serde_json::Value::String(hash.to_string());
    }
    data
}

/// 覆写材质 → `materials` 表的唯一键。
///
/// 02 整改：02 之前 `materials` 按**名字**建表，两组同名不同系数（例如都叫 `Carpet`、
/// 但其中一组被滑块细调过）会塌成一个键——后出现的系数被静默丢弃，baker 拿到的
/// 是别人的 α/s。现在按**完整材质值**分配键：首次出现的名字原样保留
/// （既有导出与 `closed_loop` 断言不变），同名的不同系数追加 `#2`、`#3`…，
/// 同名同值仍共用一个键（3B 契约不变）。
pub(crate) fn unique_material_keys(
    overrides: &[crate::face_select::FaceMaterialOverride],
) -> Vec<String> {
    let mut used: Vec<(String, FaceMaterial)> = Vec::with_capacity(overrides.len());
    let mut keys: Vec<String> = Vec::with_capacity(overrides.len());
    for o in overrides {
        let base = {
            let trimmed = o.material.name.trim();
            if trimmed.is_empty() {
                "material".to_string()
            } else {
                trimmed.to_string()
            }
        };
        let mut key = base.clone();
        let mut suffix = 1u32;
        loop {
            match used.iter().find(|(k, _)| *k == key) {
                // 该键未被占用，或已被同值材质占用 → 可直接用
                None => break,
                Some((_, existing)) if existing.same_values(&o.material) => break,
                // 同名异值：换一个带后缀的键再查
                Some(_) => {
                    suffix += 1;
                    key = format!("{base}#{suffix}");
                }
            }
        }
        if !used
            .iter()
            .any(|(k, m)| *k == key && m.same_values(&o.material))
        {
            used.push((key.clone(), o.material.clone()));
        }
        keys.push(key);
    }
    keys
}

/// 面材质覆写 → `rart-baker --face-materials` JSON。
///
/// # 契约（3B 确认；02 起材质键唯一）
/// ```text
/// {"materials": {"<name>": {"alpha":[6],"scatter":[6]}},
///  "overrides": [{"triangles":[...], "material":"<name>"}]}
/// ```
/// 同名异值的材质会得到不同键（`Carpet` / `Carpet#2`），每个 override 引用的键都能在
/// `materials` 里取到它自己的 6 段系数——baker 按名字取系数，键重复即数据丢失。
/// 覆写在构件合并**之前**应用，因此被画师改过材质的面会先变成对应吸声系数。
pub fn face_materials_to_json(
    overrides: &[crate::face_select::FaceMaterialOverride],
) -> serde_json::Value {
    let keys = unique_material_keys(overrides);
    let mut materials: serde_json::Map<String, serde_json::Value> = serde_json::Map::new();
    for (o, key) in overrides.iter().zip(keys.iter()) {
        materials
            .entry(key.clone())
            .or_insert_with(|| material_json(&o.material));
    }
    let items: Vec<serde_json::Value> = overrides
        .iter()
        .zip(keys.iter())
        .map(|(o, key)| {
            serde_json::json!({
                "triangles": o.triangles,
                "material": key,
            })
        })
        .collect();
    serde_json::json!({
        "schema_version": ELEMENTS_SCHEMA_VERSION,
        "band_centers_hz": BAND_HZ,
        "materials": serde_json::Value::Object(materials),
        "overrides": items,
    })
}

/// 写出 `--face-materials` JSON。
pub fn write_face_materials_json(
    overrides: &[crate::face_select::FaceMaterialOverride],
    path: &Path,
    obj_hash: String,
) -> Result<(), String> {
    let mut data = face_materials_to_json(overrides);
    data["obj_fnv1a64"] = serde_json::Value::String(obj_hash);
    let json = serde_json::to_string_pretty(&data)
        .map_err(|e| format!("序列化 face_materials.json 失败: {e}"))?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("创建目录 {} 失败: {e}", parent.display()))?;
        }
    }
    std::fs::write(path, json).map_err(|e| format!("写出 {} 失败: {e}", path.display()))
}

// ───────────────────────────── Bevy 渲染与交互 ─────────────────────────────

/// 声学构件可视化实体标记。
#[derive(Component)]
pub struct AcousticElementVisual;

/// 构件材质颜色的 PBR 生成（按前端材质预设名取色）。
pub fn element_color(el: &AcousticElement) -> [f32; 3] {
    AcousticPreset::from_name(&el.front.name)
        .map(|p| p.color())
        .unwrap_or([0.86, 0.84, 0.78])
}

/// 构件网格数据：**逐三角形展平**的 36 顶点 / 36 法向 / 索引 `0..36`（平面着色）。
///
/// 早期实现共享 8 个位置顶点却塞入 36 个法向，触发 Bevy `Mesh::count_vertices` 不一致告警且
/// 光照错误；展平后 POSITION / NORMAL / 索引三者数量严格一致（12 三角形 × 3）。
pub fn element_mesh_data(el: &AcousticElement) -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u32>) {
    let g = el.geometry();
    let mut positions: Vec<[f32; 3]> = Vec::with_capacity(36);
    let mut normals: Vec<[f32; 3]> = Vec::with_capacity(36);
    let mut indices: Vec<u32> = Vec::with_capacity(36);
    for tri in &g.triangles {
        let (p0, p1, p2) = (
            g.positions[tri[0]],
            g.positions[tri[1]],
            g.positions[tri[2]],
        );
        let n = crate::import::tri_normal(p0, p1, p2);
        let nb = rart_to_bevy_vec3(n);
        for p in [p0, p1, p2] {
            let b = rart_to_bevy_vec3(p);
            indices.push(positions.len() as u32);
            positions.push([b.x, b.y, b.z]);
            normals.push([nb.x, nb.y, nb.z]);
        }
    }
    (positions, normals, indices)
}

/// 同步构件 3D 可视化（几何变更时重建；含吊挂钢丝 gizmo）。
#[allow(clippy::too_many_arguments)]
pub fn sync_acoustic_elements_system(
    mut commands: Commands,
    state: ResMut<AcousticElementState>,
    active_world: Option<Res<crate::ActiveWorldKind>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut gizmos: Gizmos,
    existing: Query<Entity, With<AcousticElementVisual>>,
    mut seen_revision: Local<u64>,
) {
    // [H3] Baker 空白工作区（未导入模型）：彻底抑制构件道具与吊挂钢丝 gizmo
    if active_world
        .as_deref()
        .is_some_and(|w| w.source == crate::ActiveSceneSource::BakerEmpty)
    {
        if !existing.is_empty() {
            for e in &existing {
                commands.entity(e).despawn();
            }
        }
        *seen_revision = 0;
        return;
    }
    if *seen_revision == state.revision {
        // 几何未变：只补画悬挂钢丝（每帧轻量 gizmo）
        if state.show_wires {
            for el in &state.elements {
                draw_wires(&mut gizmos, el);
            }
        }
        return;
    }
    for e in &existing {
        commands.entity(e).despawn();
    }
    for (idx, el) in state.elements.iter().enumerate() {
        let mut mesh = Mesh::new(
            bevy::mesh::PrimitiveTopology::TriangleList,
            bevy::asset::RenderAssetUsages::MAIN_WORLD | bevy::asset::RenderAssetUsages::RENDER_WORLD,
        );
        // 36 顶点 / 36 法向 / 索引 0..36：三者数量严格一致（Flat shading，无 Bevy 顶点数量告警）
        let (positions, normals, indices) = element_mesh_data(el);
        mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
        mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
        mesh.insert_indices(bevy::mesh::Indices::U32(indices));
        let c = element_color(el);
        let selected = state.selected == Some(idx);
        let base = if !el.enabled {
            Color::srgba(c[0] * 0.55, c[1] * 0.55, c[2] * 0.55, 0.55)
        } else if selected {
            Color::srgb(0.30, 0.95, 1.0)
        } else {
            Color::srgb(c[0], c[1], c[2])
        };
        let mat = materials.add(StandardMaterial {
            base_color: base,
            perceptual_roughness: 0.85,
            metallic: 0.0,
            double_sided: true,
            cull_mode: None,
            ..default()
        });
        commands.spawn((
            Name::new(format!("AcousticElement_{}", el.id)),
            AcousticElementVisual,
            Mesh3d(meshes.add(mesh)),
            MeshMaterial3d(mat),
        ));
        if state.show_wires {
            draw_wires(&mut gizmos, el);
        }
    }
    *seen_revision = state.revision;
}

/// 吊顶云板 / 吊挂挡板的钢丝示意。
fn draw_wires(gizmos: &mut Gizmos, el: &AcousticElement) {
    if !el.mount.has_wires() {
        return;
    }
    let (r, u, n) = el.frame();
    let hw = el.width_m * 0.5;
    let hh = el.height_m * 0.5;
    let color = Color::srgba(0.75, 0.85, 1.0, 0.55);
    // 前表面四个角 → 上方 0.35 m
    for (sx, sy) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
        let corner = [
            el.center[0] + r[0] * hw * sx + u[0] * hh * sy + n[0] * el.thickness_m * 0.5,
            el.center[1] + r[1] * hw * sx + u[1] * hh * sy + n[1] * el.thickness_m * 0.5,
            el.center[2] + r[2] * hw * sx + u[2] * hh * sy + n[2] * el.thickness_m * 0.5,
        ];
        let top = [corner[0], corner[1], corner[2] + 0.35];
        gizmos.line(rart_to_bevy_vec3(corner), rart_to_bevy_vec3(top), color);
    }
}

/// 构件放置输入系统：`armed` 时左键点击房间表面 → 吸附并新增构件。
#[allow(clippy::too_many_arguments)]
pub fn acoustic_element_placement_system(
    mouse: Res<ButtonInput<MouseButton>>,
    mut contexts: bevy_egui::EguiContexts,
    active_world: Option<Res<crate::ActiveWorldKind>>,
    windows: Query<&Window, With<bevy::window::PrimaryWindow>>,
    cameras: Query<(&Camera, &GlobalTransform), With<Camera3d>>,
    spatial_query: SpatialQuery,
    mut state: ResMut<AcousticElementState>,
    // [MEDIUM-4] 放置完成必须把工具条同步回 `Navigate`，否则工具条还写着「放声学件」，
    // 而实际已经不再监听左键 —— 用户会以为下一个左键还能继续放。
    mut hud: ResMut<crate::ui::HudState>,
) {
    // [H3] 未导入模型前绝不响应构件放置
    if active_world
        .as_deref()
        .is_some_and(|w| w.source == crate::ActiveSceneSource::BakerEmpty)
    {
        return;
    }
    if !state.armed || !mouse.just_pressed(MouseButton::Left) {
        return;
    }
    // 指针悬停在 HUD 上（例如刚点完「放置」按钮）：本次点击不得穿透到 3D 场景
    let hud_over = contexts
        .ctx_mut()
        .map(|c| {
            c.is_pointer_over_egui()
                || c.egui_wants_pointer_input()
                || crate::editor::is_pointer_over_hud_layer(c)
        })
        .unwrap_or(false);
    if hud_over {
        return;
    }
    let Ok(window) = windows.single() else {
        return;
    };
    let Some(cursor) = window.cursor_position() else {
        return;
    };
    for (camera, transform) in cameras.iter() {
        // [MEDIUM-4] 与面选择/装配拾取保持一致：SBS 未激活的另一只眼相机绝不参与射线
        // （否则放置点会整体偏移半屏，甚至落到房间外面）。
        if !camera.is_active {
            continue;
        }
        let Some(rect) = camera.logical_viewport_rect() else {
            continue;
        };
        if !rect.contains(cursor) {
            continue;
        }
        let Ok(ray) = camera.viewport_to_world(transform, cursor) else {
            continue;
        };
        if let Some(mut hit) = snap_surface_avian(&spatial_query, ray.origin, ray.direction, 80.0) {
            // 墙角陷阱：探测相邻垂直墙，吸附到两面墙交线并取角平分法向
            if state.spawn_mount == MountMode::CornerTrap {
                let query = AvianRoomQuery(&spatial_query);
                let hit_point = rart_to_bevy_vec3(hit.point_rart);
                let hit_normal = rart_to_bevy_vec3(hit.normal_rart);
                if let Some((corner, bisector)) =
                    detect_corner(hit_point, hit_normal, &|o, d, m| query.cast_ray(o, d, m))
                {
                    hit.point_rart = bevy_to_rart_vec3(corner);
                    hit.normal_rart = bevy_to_rart_vec3(bisector);
                }
            }
            let dist = hit.distance;
            state.add_element(hit);
            state.armed = false;
            hud.baker_tool = crate::ui::BakerTool::Navigate;
            if let Some(s) = state.status.take() {
                state.status = Some(format!("{s} · 命中 {dist:.2} m"));
            }
            return;
        }
        state.error = Some("未命中房间壳体（请朝墙面/吊顶/地面点击）".into());
        return;
    }
}

/// 由工程文件恢复构件列表。
pub fn apply_elements(state: &mut AcousticElementState, elements: &[AcousticElement]) {
    state.elements = elements.to_vec();
    for el in &mut state.elements {
        el.clamp_params();
    }
    // 推进 next_id：解析既有 `el_<N>` 的最大编号 +1，保证加载工程后新建构件不会撞 id（L2）
    let mut next = state.next_id.max(1);
    for el in &state.elements {
        if let Some(rest) = el.id.strip_prefix("el_") {
            if let Ok(n) = rest.parse::<u64>() {
                next = next.max(n.saturating_add(1));
            }
        }
    }
    state.next_id = next;
    state.selected = if state.elements.is_empty() {
        None
    } else {
        Some(0)
    };
    state.revision += 1;
    state.status = Some(format!(
        "已恢复 {} 个声学构件（下一个 id: el_{:03}）",
        state.elements.len(),
        state.next_id
    ));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_watertight(el: &AcousticElement) {
        let g = el.geometry();
        assert_eq!(g.positions.len(), 8, "板式包围盒必须是 8 顶点");
        assert_eq!(g.triangles.len(), 12, "板式包围盒必须是 12 三角形");
        assert_eq!(g.front_idx.len() + g.back_idx.len() + g.side_idx.len(), 12);
        let rep = analyze_mesh_preflight(&g.positions, &g.triangles);
        assert!(
            rep.is_watertight,
            "构件必须水密: {:?} open={} nonmanifold={} degenerate={}",
            el.id,
            rep.open_boundary_edges.len(),
            rep.non_manifold_edges.len(),
            rep.degenerate_triangles.len()
        );
        assert!(rep.open_boundary_edges.is_empty(), "开放边界必须为 0");
        assert!(rep.non_manifold_edges.is_empty(), "非流形必须为 0");
        assert!(rep.degenerate_triangles.is_empty(), "退化三角形必须为 0");
        // 外向绕序 → 有符号体积为正
        assert!(
            rep.signed_volume_m3 > 0.0,
            "绕序应外向（体积为正）: {}",
            rep.signed_volume_m3
        );
        let expect = el.width_m * el.height_m * el.thickness_m;
        assert!(
            (rep.signed_volume_m3 - expect).abs() < 1e-9,
            "体积 {} 应等于 {expect}",
            rep.signed_volume_m3
        );
    }

    #[test]
    fn absorber_blocks_are_watertight_and_offset_two_millimetres() {
        for mount in ElementKind::AbsorberBlock.allowed_mounts() {
            let mut el = AcousticElement::absorber(*mount, [1.0, 2.0, 1.2], [0.0, -1.0, 0.0]);
            el.clamp_params();
            assert_watertight(&el);
            // 背面 2 mm 间隙 + 空气层
            let (_r, _u, n) = el.frame();
            let g = el.geometry();
            let back_center = [
                0.25 * (g.positions[0][0] + g.positions[1][0] + g.positions[2][0] + g.positions[3][0]),
                0.25 * (g.positions[0][1] + g.positions[1][1] + g.positions[2][1] + g.positions[3][1]),
                0.25 * (g.positions[0][2] + g.positions[1][2] + g.positions[2][2] + g.positions[3][2]),
            ];
            let dist = (back_center[0] - el.center[0]) * n[0]
                + (back_center[1] - el.center[1]) * n[1]
                + (back_center[2] - el.center[2]) * n[2];
            assert!(
                (dist - (el.air_gap_m + WALL_CLEARANCE_M)).abs() < 1e-12,
                "背面偏移 {} 应为 air_gap + 2 mm = {}",
                dist,
                el.air_gap_m + WALL_CLEARANCE_M
            );
            assert!((el.wall_clearance_m() - el.air_gap_m - 0.002).abs() < 1e-12);
        }
        assert_eq!(ElementKind::AbsorberBlock.allowed_mounts().len(), 3);
    }

    #[test]
    fn baffles_are_watertight_with_independent_face_materials() {
        for mount in ElementKind::AcousticBaffle.allowed_mounts() {
            let mut el = AcousticElement::baffle(*mount, [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]);
            el.thickness_m = 0.12;
            el.clamp_params();
            assert_watertight(&el);
            assert_eq!(el.air_gap_m, 0.0, "挡板不贴墙，空气层应为 0");
            assert_ne!(el.front.name, el.side.name, "正/侧材质应独立");
            let mats = el.face_materials();
            assert_eq!(mats[0].0, "front");
            assert_eq!(mats[1].0, "back");
            assert_eq!(mats[2].0, "side");
            assert_eq!(el.kind, ElementKind::AcousticBaffle);
            assert_eq!(el.mount, *mount);
        }
        assert_eq!(ElementKind::AcousticBaffle.allowed_mounts().len(), 2);
        // 与类型不匹配的安装方式会被纠正
        let mut bad = AcousticElement::absorber(MountMode::WallFlush, [0.0; 3], [0.0, 0.0, 1.0]);
        bad.kind = ElementKind::AcousticBaffle;
        bad.clamp_params();
        assert!(ElementKind::AcousticBaffle
            .allowed_mounts()
            .contains(&bad.mount));
    }

    #[test]
    fn clamp_params_enforces_engineering_ranges() {
        let mut el = AcousticElement::absorber(
            MountMode::WallFlush,
            [f64::NAN, 0.0, 0.0],
            [f64::NAN, 0.0, 0.0],
        );
        el.width_m = 100.0;
        el.height_m = 0.001;
        el.thickness_m = 5.0;
        el.air_gap_m = 9.0;
        el.clamp_params();
        assert!((el.width_m - 6.0).abs() < 1e-12);
        assert!((el.height_m - 0.10).abs() < 1e-12);
        assert!((el.thickness_m - 0.60).abs() < 1e-12);
        assert!((el.air_gap_m - MAX_AIR_GAP_M).abs() < 1e-12);
        assert!(el.center.iter().all(|c| c.is_finite()));
        assert!((el.normal[2] - 1.0).abs() < 1e-12, "退化法向应回退 +Z");
        let mut neg = AcousticElement::absorber(MountMode::WallFlush, [0.0; 3], [0.0, 0.0, -3.0]);
        neg.clamp_params();
        assert!((neg.normal[2] + 1.0).abs() < 1e-12, "法向应归一化");
    }

    #[test]
    fn json_export_matches_baker_extra_elements_contract() {
        let mut a = AcousticElement::absorber(MountMode::WallFlush, [2.0, 0.0, 1.5], [0.0, 1.0, 0.0]);
        a.id = "el_001".into();
        a.ab_group = AbGroup::B;
        let mut b = AcousticElement::baffle(MountMode::CeilingSuspended, [0.0, 0.0, 3.0], [0.0, 0.0, -1.0]);
        b.id = "el_002".into();
        b.enabled = false;
        let json = elements_to_json(&[a.clone(), b.clone()]);
        assert_eq!(json["schema_version"], ELEMENTS_SCHEMA_VERSION);
        assert_eq!(json["band_centers_hz"].as_array().unwrap().len(), 6);
        let els = json["elements"].as_array().unwrap();
        assert_eq!(els.len(), 2);
        for el in els {
            // 3B 契约字段（键名逐字一致）
            assert_eq!(el["center"].as_array().unwrap().len(), 3);
            assert_eq!(el["normal"].as_array().unwrap().len(), 3);
            assert_eq!(el["right"].as_array().unwrap().len(), 3);
            assert_eq!(el["up"].as_array().unwrap().len(), 3);
            assert_eq!(el["front_mat"]["alpha"].as_array().unwrap().len(), 6);
            assert_eq!(el["back_mat"]["scatter"].as_array().unwrap().len(), 6);
            assert_eq!(el["side_mat"]["alpha"].as_array().unwrap().len(), 6);
            assert_eq!(el["material"]["alpha"].as_array().unwrap().len(), 6);
            assert!(el["width_m"].as_f64().unwrap() > 0.0);
            assert!(el["height_m"].as_f64().unwrap() > 0.0);
            assert!(el["thickness_m"].as_f64().unwrap() > 0.0);
            assert!(el["air_gap_m"].as_f64().unwrap() >= 0.0);
            assert!(el["yaw_deg"].as_f64().is_some());
        }
        assert_eq!(els[0]["kind"], "absorber_block");
        assert_eq!(els[1]["kind"], "acoustic_baffle");
        assert_eq!(els[0]["ab_group"], "B");
        assert_eq!(els[1]["enabled"], false);
        // M3-ar：提供 OBJ 指纹时必须写入 `obj_fnv1a64`（与 `face_materials.json` 同语义）
        assert!(
            json.get("obj_fnv1a64").is_none(),
            "未提供指纹时不得凭空写出 obj_fnv1a64（向后兼容）"
        );
        let fingerprinted =
            elements_to_json_with_fingerprint(&[a, b], Some("0123456789abcdef"));
        assert_eq!(fingerprinted["obj_fnv1a64"], "0123456789abcdef");
        // 其它契约字段不受影响
        assert_eq!(
            fingerprinted["elements"].as_array().unwrap().len(),
            json["elements"].as_array().unwrap().len()
        );
        assert_eq!(fingerprinted["totals"]["count"], json["totals"]["count"]);
        assert_eq!(fingerprinted["schema_version"], ELEMENTS_SCHEMA_VERSION);
        // 序列化 → 反序列化回环
        let text = serde_json::to_string(&json).unwrap();
        let back: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(back["totals"]["count"], 2);
        assert!(back["totals"]["volume_m3"].as_f64().unwrap() > 0.0);
        assert!(back["totals"]["surface_area_m2"].as_f64().unwrap() > 0.0);
        // baker 侧会用同一算法重建 8 顶点 / 12 三角形：本地几何必须与之一致且水密
        let g = AcousticElement::absorber(MountMode::WallFlush, [0.0; 3], [0.0, 0.0, 1.0]).geometry();
        assert_eq!(g.positions.len(), 8);
        assert_eq!(g.triangles.len(), 12);
    }

    #[test]
    fn face_materials_json_carries_six_band_overrides() {
        use crate::face_select::{FaceMaterialOverride, FaceMaterial};
        let ov = vec![FaceMaterialOverride {
            triangles: vec![0, 5, 9],
            material: FaceMaterial::from_preset(AcousticPreset::Carpet),
        }];
        let json = face_materials_to_json(&ov);
        assert_eq!(json["overrides"].as_array().unwrap().len(), 1);
        let o = &json["overrides"][0];
        assert_eq!(o["material"], "Carpet");
        assert_eq!(o["triangles"].as_array().unwrap().len(), 3);
        // 材料系数集中在 `materials` 表里（baker 先建表再按名引用）
        assert_eq!(json["materials"]["Carpet"]["alpha"].as_array().unwrap().len(), 6);
        assert_eq!(json["materials"]["Carpet"]["scatter"].as_array().unwrap().len(), 6);
        // 自包含性：每个 override 引用的材质名都必须已内联在 `materials` 表里，
        // 这样即使 baker 侧没有任何 `--materials` CSV / 预设命中也能得到正确吸声系数
        let mats = json["materials"].as_object().unwrap();
        for o in json["overrides"].as_array().unwrap() {
            let name = o["material"].as_str().unwrap();
            assert!(
                mats.contains_key(name),
                "override 引用的材质 `{name}` 未内联到 materials 表"
            );
            assert_eq!(
                mats[name]["alpha"].as_array().unwrap().len(),
                6,
                "材质 `{name}` 必须带完整 6 段 α"
            );
            assert_eq!(mats[name]["scatter"].as_array().unwrap().len(), 6);
        }
        // 多组覆写共用同一材质时只建一条材料项
        let ov2 = vec![
            FaceMaterialOverride {
                triangles: vec![0],
                material: FaceMaterial::from_preset(AcousticPreset::Carpet),
            },
            FaceMaterialOverride {
                triangles: vec![1],
                material: FaceMaterial::from_preset(AcousticPreset::Carpet),
            },
        ];
        let json2 = face_materials_to_json(&ov2);
        assert_eq!(json2["materials"].as_object().unwrap().len(), 1);
        assert_eq!(json2["overrides"].as_array().unwrap().len(), 2);
    }

    /// 02 回归：同名异值材质导出必须各占一个唯一键。
    ///
    /// baker 按名字查 `materials` 取 6 段系数；键重复会让后出现的系数组被静默丢弃，
    /// 于是被滑块细调过的面在烘焙里用的是别人的 α/s。
    #[test]
    fn face_materials_export_gives_same_name_materials_unique_keys() {
        use crate::face_select::{FaceMaterial, FaceMaterialOverride};
        let a = FaceMaterial::new(
            "Carpet",
            [0.90, 0.80, 0.70, 0.60, 0.50, 0.40],
            [0.05, 0.10, 0.15, 0.20, 0.25, 0.30],
        );
        let b = FaceMaterial::new(
            "Carpet",
            [0.11, 0.22, 0.33, 0.44, 0.55, 0.66],
            [0.60, 0.50, 0.40, 0.30, 0.20, 0.10],
        );
        let ov = vec![
            FaceMaterialOverride {
                triangles: vec![0, 1],
                material: a.clone(),
            },
            FaceMaterialOverride {
                triangles: vec![2, 3],
                material: b.clone(),
            },
        ];
        let json = face_materials_to_json(&ov);
        let mats = json["materials"].as_object().expect("materials 必须是对象");
        assert_eq!(mats.len(), 2, "同名异值必须两个键: {mats:?}");
        let ovs = json["overrides"].as_array().unwrap();
        assert_eq!(ovs.len(), 2);
        let k0 = ovs[0]["material"].as_str().unwrap();
        let k1 = ovs[1]["material"].as_str().unwrap();
        // 首个同名材质保留原名（既有导出与 closed_loop 的 `materials.Carpet` 断言不变）
        assert_eq!(k0, "Carpet");
        assert_ne!(k0, k1, "同名异值必须拿到不同键");
        for (key, m) in [(k0, &a), (k1, &b)] {
            assert!(mats.contains_key(key), "覆盖项引用了未内联的键 `{key}`");
            let alpha = mats[key]["alpha"].as_array().unwrap();
            let scatter = mats[key]["scatter"].as_array().unwrap();
            assert_eq!(alpha.len(), 6);
            assert_eq!(scatter.len(), 6);
            for i in 0..6 {
                assert!(
                    (alpha[i].as_f64().unwrap() - m.alpha[i] as f64).abs() < 1e-6,
                    "键 `{key}` 的 α[{i}] 与材质值不符"
                );
                assert!(
                    (scatter[i].as_f64().unwrap() - m.scattering[i] as f64).abs() < 1e-6,
                    "键 `{key}` 的 s[{i}] 与材质值不符"
                );
            }
        }
        assert_eq!(ovs[0]["triangles"], serde_json::json!([0, 1]));
        assert_eq!(ovs[1]["triangles"], serde_json::json!([2, 3]));

        // 同名同值仍然共用一个键（两组覆写引用同一个 `Carpet`）
        let dup = vec![
            FaceMaterialOverride {
                triangles: vec![0],
                material: a.clone(),
            },
            FaceMaterialOverride {
                triangles: vec![1],
                material: a.clone(),
            },
        ];
        let j2 = face_materials_to_json(&dup);
        assert_eq!(j2["materials"].as_object().unwrap().len(), 1);
        assert_eq!(j2["overrides"][0]["material"], j2["overrides"][1]["material"]);

        // 名字本身就以 `#` 结尾/带后缀时也不得撞键
        let c = FaceMaterial::new("Carpet#2", [0.3; 6], [0.2; 6]);
        let collide = vec![
            FaceMaterialOverride {
                triangles: vec![0],
                material: a.clone(),
            },
            FaceMaterialOverride {
                triangles: vec![1],
                material: b.clone(),
            },
            FaceMaterialOverride {
                triangles: vec![2],
                material: c.clone(),
            },
        ];
        let j3 = face_materials_to_json(&collide);
        let mats3 = j3["materials"].as_object().unwrap();
        assert_eq!(mats3.len(), 3, "三个不同材质值必须三个键: {mats3:?}");
        let k2 = j3["overrides"][2]["material"].as_str().unwrap();
        assert_ne!(k2, "Carpet", "`Carpet#2` 名字不得占用别人的键");
        assert_ne!(k2, j3["overrides"][1]["material"].as_str().unwrap());
        assert!(
            (mats3.get(k2).unwrap()["alpha"][0].as_f64().unwrap() - 0.3).abs() < 1e-6,
            "键 `{k2}` 必须是 `Carpet#2` 材质自己的系数"
        );
        for o in j3["overrides"].as_array().unwrap() {
            let k = o["material"].as_str().unwrap();
            assert!(mats3.contains_key(k), "键 `{k}` 未内联");
        }

        // 空名称退化为 `material` 前缀，仍保证唯一
        let empty = vec![
            FaceMaterialOverride {
                triangles: vec![0],
                material: FaceMaterial::new("", [0.1; 6], [0.1; 6]),
            },
            FaceMaterialOverride {
                triangles: vec![1],
                material: FaceMaterial::new("", [0.9; 6], [0.9; 6]),
            },
        ];
        let j4 = face_materials_to_json(&empty);
        assert_eq!(j4["materials"].as_object().unwrap().len(), 2);
        assert_ne!(j4["overrides"][0]["material"], j4["overrides"][1]["material"]);
    }

    #[test]
    fn ab_group_filtering_and_absorption_totals() {
        let mut state = AcousticElementState::default();
        let hit = SurfaceHit {
            point_rart: [0.0, 0.0, 1.0],
            normal_rart: [0.0, 1.0, 0.0],
            distance: 5.0,
        };
        state.spawn_kind = ElementKind::AbsorberBlock;
        state.spawn_mount = MountMode::WallFlush;
        state.spawn_preset = AcousticPreset::MineralWool;
        let i0 = state.add_element(hit);
        assert_eq!(i0, 0);
        state.elements[0].ab_group = AbGroup::A;
        let i1 = state.add_element(hit);
        state.elements[i1].ab_group = AbGroup::B;
        assert_eq!(state.elements.len(), 2);
        assert_eq!(state.active_elements(AbGroup::A).len(), 1);
        assert_eq!(state.active_elements(AbGroup::B).len(), 1);
        let absorb = state.total_absorption_by_band();
        assert!(absorb.iter().all(|a| *a > 0.0), "{absorb:?}");
        // 复制 / 删除
        state.selected = Some(0);
        let dup = state.duplicate_selected().expect("应能复制");
        assert_eq!(state.elements.len(), 3);
        assert!(state.elements[dup].label.contains("copy"));
        state.selected = Some(dup);
        assert!(state.remove_selected());
        assert_eq!(state.elements.len(), 2);
        assert!(state.summary(true).contains("构件"));
        assert!(state.summary(false).contains("elements"));
        // 构件中心偏移应等于 2 mm + 空气层 + 半厚
        let el = &state.elements[0];
        let expect = WALL_CLEARANCE_M + el.air_gap_m + el.thickness_m * 0.5;
        // 命中点为 [0, 0, 1]（y=0），法向 +Y → 偏移落在 center[1] 上
        let delta = el.center[1] - hit.point_rart[1];
        assert!((delta - expect).abs() < 1e-12, "中心偏移 {delta} 应为 {expect}");
        // 导出文件
        let dir = std::env::temp_dir().join("rart_ar_p3c_elements");
        let path = dir.join("acoustic_elements.json");
        // M3-ar：与 OBJ 一起导出时必须带 `obj_fnv1a64` 指纹
        state
            .export_json_with_fingerprint(&path, Some("fedcba9876543210"))
            .unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains("\"acoustic_elements\"") || text.contains("\"elements\""));
        let parsed: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(parsed["schema_version"], ELEMENTS_SCHEMA_VERSION);
        assert_eq!(
            parsed["obj_fnv1a64"], "fedcba9876543210",
            "acoustic_elements.json 必须携带 OBJ 指纹"
        );
        // 无指纹时（历史调用方）不得凭空写出该字段
        let unfingerprinted = state.elements_json_with_fingerprint(None);
        assert!(unfingerprinted.get("obj_fnv1a64").is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn corner_detection_finds_perpendicular_wall() {
        // 合成墙角：x = 0 的墙（法向 +X）+ z = 0 的墙（法向 +Z）
        // 从 x=0 墙面上的点沿墙面水平切线（±Z）扫描可命中最邻近的垂直墙 z=0
        let cast = |origin: Vec3, dir: Dir3, max: f32| -> Option<(f32, Vec3)> {
            let d = *dir;
            if d.z.abs() > 0.9 && origin.z > 0.0 {
                let dist = origin.z / d.z.abs();
                if dist <= max {
                    return Some((dist, Vec3::Z));
                }
            }
            None
        };
        let hit = Vec3::new(0.0, 0.6, 1.0);
        let n = Vec3::X;
        let found = detect_corner(hit, n, &cast);
        assert!(found.is_some(), "应探测到垂直相邻墙");
        let (corner, bisector) = found.unwrap();
        assert!((corner.z - 0.0).abs() < 1e-5, "角落点应在 z≈0: {corner:?}");
        assert!((corner.y - 0.6).abs() < 1e-5, "角落点 y 不应偏移: {corner:?}");
        assert!(
            bisector.x > 0.0 && bisector.z > 0.0,
            "角平分法向应指向室内: {bisector:?}"
        );
        // 空旷平面 → None
        let empty = |_o: Vec3, _d: Dir3, _m: f32| -> Option<(f32, Vec3)> { None };
        assert!(detect_corner(hit, n, &empty).is_none());
    }

    #[test]
    fn kinds_and_mounts_roundtrip_through_ids() {
        for k in ElementKind::ALL {
            assert_eq!(ElementKind::from_id(k.id()), Some(k));
            assert!(k.label(true).len() > 1);
            assert!(k.label(false).len() > 1);
            assert!(!k.allowed_mounts().is_empty());
        }
        for m in MountMode::ALL {
            assert_eq!(MountMode::from_id(m.id()), Some(m));
            assert!(m.label(true).len() > 1);
            assert!(m.label(false).len() > 1);
        }
        for g in AbGroup::ALL {
            assert_eq!(AbGroup::from_id(g.id()), Some(g));
            assert!(g.label(true).len() > 1);
            assert!(g.label(false).len() > 1);
        }
        assert!(AbGroup::Both.active_in(AbGroup::A));
        assert!(AbGroup::Both.active_in(AbGroup::B));
        assert!(!AbGroup::A.active_in(AbGroup::B));
        assert!(ElementKind::from_id("bogus").is_none());
        assert!(MountMode::CeilingCloud.has_wires());
        assert!(!MountMode::WallFlush.has_wires());
    }

    /// M9 回归：构件渲染网格必须是 **36 顶点 / 36 法向 / 索引 0..36**（12 三角形平面着色），
    /// 绝不能出现"8 个位置顶点 + 36 个法向"的顶点数量不一致（Bevy 会告警且光照错乱）。
    #[test]
    fn element_mesh_data_has_matching_vertex_and_normal_counts() {
        for el in [
            AcousticElement::absorber(MountMode::WallFlush, [1.0, 2.0, 3.0], [0.0, 1.0, 0.0]),
            AcousticElement::absorber(MountMode::CeilingCloud, [0.0, 0.0, 3.0], [0.0, 0.0, -1.0]),
            AcousticElement::baffle(MountMode::FloorStanding, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
            AcousticElement::baffle(MountMode::CeilingSuspended, [0.0, 0.0, 3.0], [0.0, 0.0, -1.0]),
        ] {
            let (positions, normals, indices) = element_mesh_data(&el);
            assert_eq!(positions.len(), 36, "12 三角形 × 3 = 36 顶点");
            assert_eq!(normals.len(), 36, "法向数量必须与顶点数量一致");
            assert_eq!(indices.len(), 36);
            assert_eq!(indices, (0..36u32).collect::<Vec<_>>(), "索引必须是 0..36 顺序");
            // 每个三角形 3 个顶点共享同一平面法向（Flat shading）
            for tri in 0..12 {
                let n0 = normals[tri * 3];
                for k in 1..3 {
                    let n = normals[tri * 3 + k];
                    assert!((n[0] - n0[0]).abs() < 1e-6);
                    assert!((n[1] - n0[1]).abs() < 1e-6);
                    assert!((n[2] - n0[2]).abs() < 1e-6);
                }
                // 法向为单位向量（否则 StandardMaterial 光照会偏暗/偏亮）
                let len = (n0[0] * n0[0] + n0[1] * n0[1] + n0[2] * n0[2]).sqrt();
                assert!((len - 1.0).abs() < 1e-5, "法向必须归一化: {len}");
            }
            // 每个三角形的 3 个顶点都能构成非退化面积
            for tri in 0..12 {
                let p = [
                    positions[tri * 3],
                    positions[tri * 3 + 1],
                    positions[tri * 3 + 2],
                ];
                let a = [
                    (p[1][0] - p[0][0]) as f64,
                    (p[1][1] - p[0][1]) as f64,
                    (p[1][2] - p[0][2]) as f64,
                ];
                let b = [
                    (p[2][0] - p[0][0]) as f64,
                    (p[2][1] - p[0][1]) as f64,
                    (p[2][2] - p[0][2]) as f64,
                ];
                let c = [
                    a[1] * b[2] - a[2] * b[1],
                    a[2] * b[0] - a[0] * b[2],
                    a[0] * b[1] - a[1] * b[0],
                ];
                let area = 0.5 * (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();
                assert!(area > 1e-6, "三角形 {tri} 面积为 {area}");
            }
        }
    }

    /// L2 回归：从工程恢复构件后 `next_id` 必须推进到既有编号之后，新建构件不会撞 `el_001`。
    #[test]
    fn apply_elements_advances_next_id_past_existing_ids() {
        let mut state = AcousticElementState::default();
        assert_eq!(state.next_id, 1);
        let mut a = AcousticElement::absorber(MountMode::WallFlush, [0.0; 3], [0.0, 1.0, 0.0]);
        a.id = "el_001".into();
        let mut b = AcousticElement::baffle(MountMode::CeilingSuspended, [0.0; 3], [0.0; 3]);
        b.id = "el_007".into();
        // 非法/异构 id 不应影响推进逻辑
        let mut c = AcousticElement::absorber(MountMode::CeilingCloud, [0.0; 3], [0.0, 0.0, -1.0]);
        c.id = "custom_panel".into();
        apply_elements(&mut state, &[a, b, c]);
        assert_eq!(state.elements.len(), 3);
        assert_eq!(state.next_id, 8, "next_id 应推进到 el_007 之后");
        let hit = SurfaceHit {
            point_rart: [0.0, 0.0, 1.0],
            normal_rart: [0.0, 1.0, 0.0],
            distance: 3.0,
        };
        state.add_element(hit);
        assert_eq!(state.elements.last().unwrap().id, "el_008");
        assert!(state.summary(true).contains("构件"));
        // 空列表也要安全
        let mut empty = AcousticElementState::default();
        apply_elements(&mut empty, &[]);
        assert!(empty.elements.is_empty());
        assert_eq!(empty.next_id, 1);
        assert_eq!(empty.selected, None);
    }
}
