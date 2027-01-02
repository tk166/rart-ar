//! Phase 3C —— 五层面选择漏斗（L1 材质分组 / L2 共面 BFS / L3 连通分量 / L4 屏空间笔刷与框选 /
//! L5 智能筛选与微小面继承）、6 段声学材质预设库、声学伪彩 QC 视图与撤销/重做栈。
//!
//! # 性能目标（Gate 1）
//! `>= 10,000` 三角形网格上：L2 共面 BFS + L3 连通分量 + L4 屏空间圆形笔刷
//! 全程必须 **< 16.6 ms**（`>= 60 fps` 预算）。为此所有几何量（三角形法向/形心/面积/
//! 边邻接/并查集分量）在房间载入时**一次性预计算**，逐帧只做 O(选中面数) 的工作。

use std::collections::HashMap;

use bevy::input::mouse::AccumulatedMouseScroll;
use bevy::prelude::*;
use bevy::window::PrimaryWindow;
use bevy_egui::EguiContexts;
use serde::{Deserialize, Serialize};

use crate::coords::{bevy_to_rart_vec3, rart_to_bevy_vec3};
use crate::editor::is_pointer_over_hud_layer;
use crate::import::{tri_area, tri_normal, MeshPreflightReport};

/// 6 段声学材料中心频率（Hz）——与 `rart-core` / `.sabundle` 材料表一致。
pub const BAND_HZ: [f64; 6] = [125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0];

/// 微小面阈值（m²）——小于该面积的面在 L5 步骤继承邻居材质。
pub const TINY_FACE_AREA_M2: f64 = 0.01;

/// 屏空间笔刷移动节流阈值（px）：光标位移小于该值时不重算选择（避免每帧全量投影）。
pub const BRUSH_MOVE_THROTTLE_PX: f32 = 3.0;

// ───────────────────────────── 6 段材料 ─────────────────────────────

/// 6 段声学材料（吸声系数 α + 散射系数 s），可自由细调。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FaceMaterial {
    pub name: String,
    pub alpha: [f32; 6],
    pub scattering: [f32; 6],
}

impl Default for FaceMaterial {
    fn default() -> Self {
        Self::from_preset(AcousticPreset::Drywall)
    }
}

impl FaceMaterial {
    pub fn new(name: impl Into<String>, alpha: [f32; 6], scattering: [f32; 6]) -> Self {
        let mut s = Self {
            name: name.into(),
            alpha,
            scattering,
        };
        s.clamp();
        s
    }

    pub fn from_preset(preset: AcousticPreset) -> Self {
        Self::new(preset.id(), preset.alpha(), preset.scattering())
    }

    /// 按预设 id（或名称包含关系）构造；未知名称回退 `Drywall`。
    pub fn from_preset_name(name: &str) -> Self {
        match AcousticPreset::from_name(name) {
            Some(p) => Self::from_preset(p),
            None => Self::new(name, [0.10, 0.10, 0.08, 0.06, 0.05, 0.05], [0.10; 6]),
        }
    }

    pub fn clamp(&mut self) {
        for i in 0..6 {
            if !self.alpha[i].is_finite() {
                self.alpha[i] = 0.0;
            }
            if !self.scattering[i].is_finite() {
                self.scattering[i] = 0.0;
            }
            self.alpha[i] = self.alpha[i].clamp(0.0, 1.0);
            self.scattering[i] = self.scattering[i].clamp(0.0, 1.0);
        }
    }

    /// 1 kHz 吸声系数（伪彩 QC 视图与 HUD 摘要使用）。
    #[inline]
    pub fn alpha_1k(&self) -> f32 {
        self.alpha[3].clamp(0.0, 1.0)
    }

    /// 规范化副本（有限性 + `0..=1` 夹紧）：登记进材质表 / 持久化 / 导出前统一清洗。
    pub fn clamped(&self) -> Self {
        let mut m = self.clone();
        m.clamp();
        m
    }

    /// 能否安全持久化并导出：名称非空，且 6 段 α / s 全为**有限数且在 `0..=1`**。
    ///
    /// 用于**校验外部数据**（工程文件 / 撤销快照）时拒绝会被静默改写的记录；
    /// 界面上滑块编辑与赋值走 [`Self::clamped`] 的夹紧语义，不会因为越界而丢值。
    pub fn is_valid(&self) -> bool {
        !self.name.trim().is_empty()
            && self
                .alpha
                .iter()
                .all(|a| a.is_finite() && (0.0..=1.0).contains(a))
            && self
                .scattering
                .iter()
                .all(|s| s.is_finite() && (0.0..=1.0).contains(s))
    }

    /// 逐值比对（忽略名称）：导出时判断同名材质能否共用同一个键。
    pub fn same_values(&self, other: &Self) -> bool {
        self.alpha == other.alpha && self.scattering == other.scattering
    }

    /// 6 段等效吸声量 `α · S`（m² 赛宾）——A/B 对比与房间统计使用。
    pub fn absorption_sabins(&self, area_m2: f64) -> [f64; 6] {
        std::array::from_fn(|i| self.alpha[i] as f64 * area_m2)
    }
}

/// 内置 6 段声学材料预设库（9 种工程常用构造）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AcousticPreset {
    Concrete,
    Drywall,
    Glass,
    Carpet,
    WoodSlats,
    VelvetSeats,
    MineralWool,
    BassTrap,
    Diffuser,
}

impl AcousticPreset {
    pub const ALL: [Self; 9] = [
        Self::Concrete,
        Self::Drywall,
        Self::Glass,
        Self::Carpet,
        Self::WoodSlats,
        Self::VelvetSeats,
        Self::MineralWool,
        Self::BassTrap,
        Self::Diffuser,
    ];

    pub fn id(self) -> &'static str {
        match self {
            Self::Concrete => "Concrete",
            Self::Drywall => "Drywall",
            Self::Glass => "Glass",
            Self::Carpet => "Carpet",
            Self::WoodSlats => "Wood Slats",
            Self::VelvetSeats => "Velvet Seats",
            Self::MineralWool => "Mineral Wool Absorber",
            Self::BassTrap => "Broadband Bass Trap",
            Self::Diffuser => "Diffuser",
        }
    }

    pub fn label(self, is_zh: bool) -> &'static str {
        match (self, is_zh) {
            (Self::Concrete, true) => "混凝土",
            (Self::Drywall, true) => "石膏板墙",
            (Self::Glass, true) => "玻璃幕墙",
            (Self::Carpet, true) => "地毯",
            (Self::WoodSlats, true) => "木格栅",
            (Self::VelvetSeats, true) => "丝绒座椅",
            (Self::MineralWool, true) => "岩棉吸声板",
            (Self::BassTrap, true) => "宽频低频陷阱",
            (Self::Diffuser, true) => "扩散体",
            (Self::Concrete, false) => "Concrete",
            (Self::Drywall, false) => "Drywall",
            (Self::Glass, false) => "Glass",
            (Self::Carpet, false) => "Carpet",
            (Self::WoodSlats, false) => "Wood Slats",
            (Self::VelvetSeats, false) => "Velvet Seats",
            (Self::MineralWool, false) => "Mineral Wool Absorber",
            (Self::BassTrap, false) => "Broadband Bass Trap",
            (Self::Diffuser, false) => "Diffuser",
        }
    }

    /// 6 段吸声系数 α（125 / 250 / 500 / 1k / 2k / 4k Hz）。
    pub fn alpha(self) -> [f32; 6] {
        match self {
            Self::Concrete => [0.01, 0.01, 0.02, 0.02, 0.02, 0.03],
            Self::Drywall => [0.10, 0.10, 0.08, 0.06, 0.05, 0.05],
            Self::Glass => [0.35, 0.25, 0.18, 0.12, 0.07, 0.04],
            Self::Carpet => [0.08, 0.24, 0.57, 0.69, 0.71, 0.73],
            Self::WoodSlats => [0.15, 0.20, 0.18, 0.12, 0.10, 0.10],
            Self::VelvetSeats => [0.44, 0.60, 0.75, 0.84, 0.87, 0.90],
            Self::MineralWool => [0.30, 0.60, 0.90, 0.95, 0.97, 0.98],
            Self::BassTrap => [0.70, 0.80, 0.85, 0.80, 0.75, 0.70],
            Self::Diffuser => [0.10, 0.10, 0.12, 0.10, 0.10, 0.10],
        }
    }

    /// 6 段散射系数 s。
    pub fn scattering(self) -> [f32; 6] {
        match self {
            Self::Concrete => [0.05; 6],
            Self::Drywall => [0.10; 6],
            Self::Glass => [0.02; 6],
            Self::Carpet => [0.35; 6],
            Self::WoodSlats => [0.25, 0.25, 0.30, 0.30, 0.35, 0.35],
            Self::VelvetSeats => [0.40; 6],
            Self::MineralWool => [0.45; 6],
            Self::BassTrap => [0.30; 6],
            Self::Diffuser => [0.85; 6],
        }
    }

    /// 伪彩 QC / 3D 预览用基色。
    pub fn color(self) -> [f32; 3] {
        match self {
            Self::Concrete => [0.55, 0.55, 0.54],
            Self::Drywall => [0.88, 0.87, 0.84],
            Self::Glass => [0.62, 0.80, 0.86],
            Self::Carpet => [0.34, 0.16, 0.14],
            Self::WoodSlats => [0.50, 0.33, 0.18],
            Self::VelvetSeats => [0.16, 0.20, 0.42],
            Self::MineralWool => [0.90, 0.86, 0.76],
            Self::BassTrap => [0.24, 0.24, 0.26],
            Self::Diffuser => [0.74, 0.60, 0.38],
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return None;
        }
        let n = trimmed.to_ascii_lowercase();
        // 1. 与预设 id 完全一致（大小写不敏感）
        if let Some(p) = Self::ALL.iter().find(|p| p.id().eq_ignore_ascii_case(trimmed)) {
            return Some(*p);
        }
        // 2. 同义词包含匹配（取最长命中关键词，避免短词误抢）
        const SYNONYMS: [(&str, &[&str]); 9] = [
            ("Concrete", &["concrete", "cement", "混凝土"]),
            ("Drywall", &["drywall", "gypsum", "plaster", "石膏"]),
            ("Glass", &["glass", "glazing", "window", "玻璃"]),
            ("Carpet", &["carpet", "rug", "毯"]),
            ("Wood Slats", &["wood", "oak", "slat", "timber", "木"]),
            ("Velvet Seats", &["velvet", "seat", "chair", "audience", "座"]),
            (
                "Mineral Wool Absorber",
                &["mineral wool", "wool", "absorber", "fiber", "吸声"],
            ),
            (
                "Broadband Bass Trap",
                &["bass trap", "bass", "trap", "低频"],
            ),
            ("Diffuser", &["diffuser", "skyline", "扩散"]),
        ];
        let mut best: Option<(usize, Self)> = None;
        for (id, keys) in SYNONYMS {
            let Some(preset) = Self::ALL.iter().find(|p| p.id() == id).copied() else {
                continue;
            };
            for key in keys {
                if n.contains(key) && best.map(|(s, _)| key.len() > s).unwrap_or(true) {
                    best = Some((key.len(), preset));
                }
            }
        }
        best.map(|(_, p)| p)
    }

    /// 由预设名取伪彩基色（导入材质回退色使用）。
    pub fn color_for_name(name: &str) -> [f32; 3] {
        Self::from_name(name).map(|p| p.color()).unwrap_or([0.72, 0.72, 0.70])
    }
}

/// 由预设名取回退色（`import.rs` 使用）。
pub fn preset_color(name: &str) -> [f32; 3] {
    AcousticPreset::color_for_name(name)
}

/// 逐三角形双精度材料覆写（`rart_project.json` 持久化单元：同材质的一组三角形）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FaceMaterialOverride {
    /// 三角形索引（房间 `Bundle.geometry.triangles` 顺序）。
    pub triangles: Vec<u32>,
    pub material: FaceMaterial,
}

/// **变更前校验**：`overrides` 能否完整应用到 `tri_count` 个三角形的网格上。
///
/// 只读，不修改任何状态；通过时返回将被覆写的面数（各组三角形数之和）。
///
/// 这是启动流程与 GUI 的**唯一**材质校验入口：调用方（`main.rs` 启动装载、`ui.rs`
/// 加载工程）必须在改动音频 / 构件 / 画师任何状态**之前**先过这一关，
/// 否则一旦中途失败，已经改过的其它状态就无法回滚（见审查 02/03 与 codex 复核）。
pub fn validate_face_overrides(
    overrides: &[FaceMaterialOverride],
    tri_count: usize,
) -> Result<usize, String> {
    // 1) 材质值合法性 + 三角形列表非空 + 索引在当前网格范围内
    let mut painted = 0usize;
    for (i, o) in overrides.iter().enumerate() {
        if !o.material.is_valid() {
            return Err(format!(
                "面材质覆写[{i}] 的材质 `{}` 非法（名称不能为空，6 段 α/s 必须在 0..=1 且有限）",
                o.material.name,
            ));
        }
        if o.triangles.is_empty() {
            return Err(format!("面材质覆写[{i}] 三角形列表为空"));
        }
        if let Some(bad) = o.triangles.iter().find(|&&t| t as usize >= tri_count) {
            return Err(format!(
                "面材质覆写[{i}] 三角形索引 {bad} 超出当前网格范围 0..{tri_count}（房间网格已变化）"
            ));
        }
        painted = painted.saturating_add(o.triangles.len());
    }
    // 2) 材质种类上限：槽位是 `u8` 下标，最多容纳 256 种不同材质
    let mut distinct: Vec<FaceMaterial> = Vec::new();
    for o in overrides {
        let m = o.material.clamped();
        if !distinct.iter().any(|x| *x == m) {
            distinct.push(m);
        }
    }
    let palette_cap = u8::MAX as usize + 1;
    if distinct.len() > palette_cap {
        return Err(format!(
            "面材质覆写共 {} 种不同材质，超过上限 {palette_cap} 种（逐面槽位为 u8 下标）",
            distinct.len()
        ));
    }
    // 3) 同一面只能被赋一次值：重复会让结果取决于覆写顺序，必须明确报错。
    //    排序后找相邻重复，避免按 `tri_count` 分配标记数组（工程文件校验时 `tri_count` 可能未知）。
    let mut all_tris: Vec<u32> = overrides
        .iter()
        .flat_map(|o| o.triangles.iter().copied())
        .collect();
    all_tris.sort_unstable();
    for pair in all_tris.windows(2) {
        if pair[0] == pair[1] {
            let i = overrides
                .iter()
                .position(|o| o.triangles.contains(&pair[0]))
                .unwrap_or(0);
            return Err(format!(
                "面材质覆写[{i}] 三角形 {} 被重复赋值（同一面只能出现在一条覆写里）",
                pair[0]
            ));
        }
    }
    Ok(painted)
}

impl FaceMaterialOverride {
    /// 覆写覆盖面积（m²）——A/B 声学对比与 HUD 统计使用。
    pub fn area_m2(&self, topology: &MeshSelectionTopology) -> f64 {
        self.triangles
            .iter()
            .filter_map(|&t| topology.areas.get(t as usize))
            .sum()
    }
}

/// 表面法向分类（L5 智能筛选）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SurfaceNormalClass {
    Floor,
    Ceiling,
    Wall,
}

impl SurfaceNormalClass {
    pub const ALL: [Self; 3] = [Self::Floor, Self::Ceiling, Self::Wall];

    pub fn label(self, is_zh: bool) -> &'static str {
        match (self, is_zh) {
            (Self::Floor, true) => "地面 (nz ≥ 0.7)",
            (Self::Ceiling, true) => "天花 (nz ≤ -0.7)",
            (Self::Wall, true) => "墙面 (|nz| < 0.35)",
            (Self::Floor, false) => "Floors (nz ≥ 0.7)",
            (Self::Ceiling, false) => "Ceilings (nz ≤ -0.7)",
            (Self::Wall, false) => "Walls (|nz| < 0.35)",
        }
    }

    #[inline]
    pub fn matches(self, nz: f64) -> bool {
        match self {
            Self::Floor => nz >= 0.7,
            Self::Ceiling => nz <= -0.7,
            Self::Wall => nz.abs() < 0.35,
        }
    }
}

// ───────────────────────────── 并查集 ─────────────────────────────

struct UnionFind {
    parent: Vec<u32>,
    rank: Vec<u8>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n as u32).collect(),
            rank: vec![0; n],
        }
    }

    fn find(&mut self, mut x: u32) -> u32 {
        // 路径压缩（迭代版，避免深递归爆栈）
        let mut root = x;
        while self.parent[root as usize] != root {
            root = self.parent[root as usize];
        }
        while self.parent[x as usize] != root {
            let next = self.parent[x as usize];
            self.parent[x as usize] = root;
            x = next;
        }
        root
    }

    fn union(&mut self, a: u32, b: u32) {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra == rb {
            return;
        }
        match self.rank[ra as usize].cmp(&self.rank[rb as usize]) {
            std::cmp::Ordering::Less => self.parent[ra as usize] = rb,
            std::cmp::Ordering::Greater => self.parent[rb as usize] = ra,
            std::cmp::Ordering::Equal => {
                self.parent[rb as usize] = ra;
                self.rank[ra as usize] += 1;
            }
        }
    }
}

// ───────────────────────────── 选择拓扑 ─────────────────────────────

/// 选择拓扑（房间载入时一次性预计算；10k+ 三角形构建 < 15 ms）。
#[derive(Debug, Clone, Default)]
pub struct MeshSelectionTopology {
    pub tri_count: usize,
    pub vertex_count: usize,
    pub centroids: Vec<[f64; 3]>,
    pub normals: Vec<[f64; 3]>,
    pub areas: Vec<f64>,
    /// 共享边邻接表（每个三角形最多 3 个邻居；非流形边容忍）。
    pub adjacency: Vec<Vec<u32>>,
    /// 并查集连通分量 id（逐三角形）。
    pub component_of_tri: Vec<u32>,
    pub component_count: usize,
    /// 逐三角形源材质 id（L1/L2 同材质门控）。
    pub material_of_tri: Vec<Option<u32>>,
    pub total_area_m2: f64,
    pub bbox_min: [f64; 3],
    pub bbox_max: [f64; 3],
}

impl MeshSelectionTopology {
    /// 构建拓扑（顶点焊接精度 1 µm，与预检一致）。
    pub fn build(vertices: &[[f64; 3]], triangles: &[[usize; 3]]) -> Self {
        Self::build_with_materials(vertices, triangles, &[])
    }

    pub fn build_with_materials(
        vertices: &[[f64; 3]],
        triangles: &[[usize; 3]],
        material_of_tri: &[Option<u32>],
    ) -> Self {
        let tri_count = triangles.len();
        let mut topo = MeshSelectionTopology {
            tri_count,
            vertex_count: vertices.len(),
            centroids: Vec::with_capacity(tri_count),
            normals: Vec::with_capacity(tri_count),
            areas: Vec::with_capacity(tri_count),
            adjacency: vec![Vec::new(); tri_count],
            component_of_tri: vec![0; tri_count],
            component_count: 0,
            material_of_tri: if material_of_tri.len() == tri_count {
                material_of_tri.to_vec()
            } else {
                vec![None; tri_count]
            },
            total_area_m2: 0.0,
            bbox_min: [0.0; 3],
            bbox_max: [0.0; 3],
        };
        if tri_count == 0 {
            return topo;
        }

        // 1. 顶点焊接（1 µm 量化）
        const Q: f64 = 1e6;
        let mut weld: HashMap<(i64, i64, i64), u32> =
            HashMap::with_capacity(vertices.len().max(8));
        let mut welded: Vec<u32> = Vec::with_capacity(vertices.len());
        for p in vertices {
            let key = (
                (p[0] * Q).round() as i64,
                (p[1] * Q).round() as i64,
                (p[2] * Q).round() as i64,
            );
            let next = weld.len() as u32;
            let id = *weld.entry(key).or_insert(next);
            welded.push(id);
        }

        // 2. 逐三角形几何量
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for t in triangles {
            let (p0, p1, p2) = match (
                vertices.get(t[0]),
                vertices.get(t[1]),
                vertices.get(t[2]),
            ) {
                (Some(a), Some(b), Some(c)) => (*a, *b, *c),
                _ => {
                    topo.centroids.push([0.0; 3]);
                    topo.normals.push([0.0, 0.0, 1.0]);
                    topo.areas.push(0.0);
                    continue;
                }
            };
            topo.centroids.push([
                (p0[0] + p1[0] + p2[0]) / 3.0,
                (p0[1] + p1[1] + p2[1]) / 3.0,
                (p0[2] + p1[2] + p2[2]) / 3.0,
            ]);
            topo.normals.push(tri_normal(p0, p1, p2));
            let area = tri_area(p0, p1, p2);
            topo.areas.push(area);
            topo.total_area_m2 += area;
            for p in [p0, p1, p2] {
                for i in 0..3 {
                    lo[i] = lo[i].min(p[i]);
                    hi[i] = hi[i].max(p[i]);
                }
            }
        }
        topo.bbox_min = lo;
        topo.bbox_max = hi;

        // 3. 边 → 三角形（最多记录前两个），同时并查集合并
        let mut edges: HashMap<(u32, u32), [u32; 2]> =
            HashMap::with_capacity(tri_count * 3 / 2 + 8);
        let mut uf = UnionFind::new(tri_count);
        for (ti, t) in triangles.iter().enumerate() {
            let (Some(&a), Some(&b), Some(&c)) = (welded.get(t[0]), welded.get(t[1]), welded.get(t[2]))
            else {
                continue;
            };
            for (u, v) in [(a, b), (b, c), (c, a)] {
                if u == v {
                    continue;
                }
                let key = if u < v { (u, v) } else { (v, u) };
                match edges.get_mut(&key) {
                    None => {
                        edges.insert(key, [ti as u32, u32::MAX]);
                    }
                    Some(slot) => {
                        let other = if slot[1] == u32::MAX {
                            let o = slot[0];
                            slot[1] = ti as u32;
                            o
                        } else {
                            // 非流形：仍与已记录的两个相邻面建立邻接
                            slot[0]
                        };
                        if topo.adjacency[ti].len() < 8 && !topo.adjacency[ti].contains(&other) {
                            topo.adjacency[ti].push(other);
                        }
                        if topo.adjacency[other as usize].len() < 8
                            && !topo.adjacency[other as usize].contains(&(ti as u32))
                        {
                            topo.adjacency[other as usize].push(ti as u32);
                        }
                        uf.union(other, ti as u32);
                    }
                }
            }
        }

        // 4. 连通分量重编号（0..component_count 稠密）
        let mut remap: HashMap<u32, u32> = HashMap::new();
        for ti in 0..tri_count {
            let root = uf.find(ti as u32);
            let next = remap.len() as u32;
            let id = *remap.entry(root).or_insert(next);
            topo.component_of_tri[ti] = id;
        }
        topo.component_count = remap.len();
        topo
    }

    /// L2：从种子三角形沿共享边做共面对称 BFS（二面角阈制度数）。
    pub fn coplanar_bfs(
        &self,
        seed: u32,
        max_dihedral_deg: f64,
        material_filter: Option<&[u32]>,
    ) -> Vec<u32> {
        let n = self.tri_count;
        if n == 0 || seed as usize >= n {
            return Vec::new();
        }
        // 二面角阈值以**度**输入 → 转弧度后取余弦（dot ≥ cos(阈值) 视为平滑可扩展）
        let threshold = max_dihedral_deg.clamp(0.0, 179.0).to_radians().cos();
        let allow = |ti: u32| -> bool {
            match material_filter {
                None => true,
                Some(list) => match self.material_of_tri[ti as usize] {
                    Some(m) => list.contains(&m),
                    None => false,
                },
            }
        };
        let mut visited = vec![false; n];
        let mut out = Vec::with_capacity(n.min(4096));
        let mut stack = vec![seed];
        visited[seed as usize] = true;
        out.push(seed);
        let seed_normal = self.normals[seed as usize];
        while let Some(cur) = stack.pop() {
            for &nb in &self.adjacency[cur as usize] {
                if visited[nb as usize] {
                    continue;
                }
                if !allow(nb) {
                    continue;
                }
                let a = self.normals[cur as usize];
                let b = self.normals[nb as usize];
                let dot = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]).clamp(-1.0, 1.0);
                if dot < threshold {
                    continue;
                }
                // 同时限制与种子法向的整体偏差，避免沿曲面缓慢爬满全房间
                let dot_seed =
                    (seed_normal[0] * b[0] + seed_normal[1] * b[1] + seed_normal[2] * b[2])
                        .clamp(-1.0, 1.0);
                if dot_seed < threshold {
                    continue;
                }
                visited[nb as usize] = true;
                out.push(nb);
                stack.push(nb);
            }
        }
        out.sort_unstable();
        out
    }

    /// L3：种子所在连通分量（整件家具 / 整面墙）。
    pub fn connected_component(&self, seed: u32) -> Vec<u32> {
        if self.tri_count == 0 || seed as usize >= self.tri_count {
            return Vec::new();
        }
        let cid = self.component_of_tri[seed as usize];
        self.component_of_tri
            .iter()
            .enumerate()
            .filter(|(_, c)| **c == cid)
            .map(|(i, _)| i as u32)
            .collect()
    }

    /// L5：按表面法向分类筛选（地面 / 天花 / 墙面）。
    pub fn select_by_normal_class(&self, class: SurfaceNormalClass) -> Vec<u32> {
        self.normals
            .iter()
            .enumerate()
            .filter(|(i, n)| {
                class.matches(n[2]) && self.areas.get(*i).copied().unwrap_or(0.0) > 0.0
            })
            .map(|(i, _)| i as u32)
            .collect()
    }

    /// 未分配材质的三角形（L5「全选未分配」与伪彩 QC 洋红高亮共用）。
    pub fn select_unassigned(&self, slots: &[Option<u8>]) -> Vec<u32> {
        (0..self.tri_count)
            .filter(|i| slots.get(*i).map(|s| s.is_none()).unwrap_or(true))
            .map(|i| i as u32)
            .collect()
    }

    /// L5：`< 0.01 m²` 微小面继承邻居材质（返回被继承的面数）。
    ///
    /// 11 整改：投票只统计**本面本次**邻居的票（有效前缀）。旧实现复用 8 槽数组，
    /// 只在 `adjacency[ti]` 覆盖到的下标写值，却按全数组计数，于是上一面的残票会留在
    /// 后面的空槽里——「有三个 A 邻居的微小面」之后的「只有一个 B 邻居的微小面」
    /// 会被残票改判给 A。现在每次先清空并压紧投票前缀，再只在前缀内计票。
    pub fn inherit_tiny_face_materials(
        &self,
        mat_ids: &mut [Option<usize>],
        max_area_m2: f64,
    ) -> usize {
        let mut changed = 0;
        let mut votes: [Option<usize>; 8] = [None; 8];
        for ti in 0..self.tri_count {
            if self.areas[ti] >= max_area_m2 {
                continue;
            }
            if mat_ids.get(ti).map(|m| m.is_some()).unwrap_or(false) {
                continue;
            }
            // 邻居材质众数：清空后压紧投票前缀，`count` 即本次有效票数
            votes.fill(None);
            let mut count = 0usize;
            for &nb in self.adjacency[ti].iter().take(8) {
                if let Some(Some(m)) = mat_ids.get(nb as usize) {
                    votes[count] = Some(*m);
                    count += 1;
                }
            }
            if count == 0 {
                continue;
            }
            let mut best: Option<(usize, usize)> = None;
            for v in votes.iter().take(count) {
                let Some(m) = v else { continue };
                let n = votes.iter().take(count).filter(|x| *x == &Some(*m)).count();
                if best.map(|(c, _)| n > c).unwrap_or(true) {
                    best = Some((n, *m));
                }
            }
            if let Some((_, m)) = best {
                if let Some(slot) = mat_ids.get_mut(ti) {
                    *slot = Some(m);
                    changed += 1;
                }
            }
        }
        changed
    }

    /// 射线拾取（Möller–Trumbore，返回最近命中的三角形索引）。
    pub fn raycast(
        &self,
        vertices: &[[f64; 3]],
        triangles: &[[usize; 3]],
        origin: [f64; 3],
        dir: [f64; 3],
    ) -> Option<u32> {
        let mut best: Option<(f64, u32)> = None;
        for (ti, t) in triangles.iter().enumerate() {
            let (Some(p0), Some(p1), Some(p2)) = (
                vertices.get(t[0]),
                vertices.get(t[1]),
                vertices.get(t[2]),
            ) else {
                continue;
            };
            let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
            let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
            let h = [
                dir[1] * e2[2] - dir[2] * e2[1],
                dir[2] * e2[0] - dir[0] * e2[2],
                dir[0] * e2[1] - dir[1] * e2[0],
            ];
            let a = e1[0] * h[0] + e1[1] * h[1] + e1[2] * h[2];
            if a.abs() < 1e-12 {
                continue;
            }
            let f = 1.0 / a;
            let s = [origin[0] - p0[0], origin[1] - p0[1], origin[2] - p0[2]];
            let u = f * (s[0] * h[0] + s[1] * h[1] + s[2] * h[2]);
            if !(-1e-9..=1.0 + 1e-9).contains(&u) {
                continue;
            }
            let q = [
                s[1] * e1[2] - s[2] * e1[1],
                s[2] * e1[0] - s[0] * e1[2],
                s[0] * e1[1] - s[1] * e1[0],
            ];
            let v = f * (dir[0] * q[0] + dir[1] * q[1] + dir[2] * q[2]);
            if v < -1e-9 || u + v > 1.0 + 1e-9 {
                continue;
            }
            let t_hit = f * (e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2]);
            if t_hit <= 1e-6 {
                continue;
            }
            if best.map(|(bt, _)| t_hit < bt).unwrap_or(true) {
                best = Some((t_hit, ti as u32));
            }
        }
        best.map(|(_, ti)| ti)
    }

    /// 拓扑构建耗时与规模摘要（HUD 显示）。
    pub fn summary(&self, is_zh: bool) -> String {
        if is_zh {
            format!(
                "{} 顶点 / {} 面 · {} 连通分量 · 总面积 {:.2} m²",
                self.vertex_count, self.tri_count, self.component_count, self.total_area_m2
            )
        } else {
            format!(
                "{} verts / {} tris · {} components · total {:.2} m²",
                self.vertex_count, self.tri_count, self.component_count, self.total_area_m2
            )
        }
    }
}

// ───────────────────────────── 屏空间投影与 L4 选择 ─────────────────────────────

/// 行主序视图投影矩阵 → 屏空间投影器（L4 笔刷 / 框选使用）。
#[derive(Debug, Clone, Copy)]
pub struct ScreenProjector {
    /// 行主序 `row-major` 4×4。
    pub matrix: [[f32; 4]; 4],
    pub width: f32,
    pub height: f32,
}

impl ScreenProjector {
    /// 由 Bevy 列主序 `Mat4` + 视口像素尺寸构造。
    pub fn from_mat4(view_proj: Mat4, width: f32, height: f32) -> Self {
        let cols = view_proj.to_cols_array_2d();
        // 列主序 cols[c][r] → 行主序 matrix[r][c]
        let mut matrix = [[0.0f32; 4]; 4];
        for r in 0..4 {
            for c in 0..4 {
                matrix[r][c] = cols[c][r];
            }
        }
        Self {
            matrix,
            width,
            height,
        }
    }

    /// 由相机变换与投影矩阵构造（`view_proj = clip_from_view * view⁻¹`）。
    pub fn from_camera(
        camera_transform: &GlobalTransform,
        clip_from_view: Mat4,
        width: f32,
        height: f32,
    ) -> Self {
        let view = Mat4::from(camera_transform.affine().inverse());
        Self::from_mat4(clip_from_view * view, width, height)
    }

    /// 投影 RART 坐标到屏幕像素（`None` = 在相机背后或不可见）。
    #[inline]
    pub fn project(&self, p: [f64; 3]) -> Option<[f32; 2]> {
        let bevy = rart_to_bevy_vec3(p);
        let (x, y, z) = (bevy.x, bevy.y, bevy.z);
        let m = &self.matrix;
        let w = m[3][0] * x + m[3][1] * y + m[3][2] * z + m[3][3];
        if w <= 1e-6 {
            return None;
        }
        let cx = m[0][0] * x + m[0][1] * y + m[0][2] * z + m[0][3];
        let cy = m[1][0] * x + m[1][1] * y + m[1][2] * z + m[1][3];
        let nx = cx / w;
        let ny = cy / w;
        if !(-1.5..=1.5).contains(&nx) || !(-1.5..=1.5).contains(&ny) {
            return None;
        }
        Some([
            (nx * 0.5 + 0.5) * self.width,
            (1.0 - (ny * 0.5 + 0.5)) * self.height,
        ])
    }
}

/// L4：屏空间圆形笔刷选择（可选前向遮挡剔除）。
pub fn select_screen_circle(
    topology: &MeshSelectionTopology,
    projector: &ScreenProjector,
    center_px: [f32; 2],
    radius_px: f32,
    front_visible: Option<&dyn Fn([f64; 3]) -> bool>,
) -> Vec<u32> {
    let r2 = radius_px * radius_px;
    let mut out = Vec::new();
    for (ti, centroid) in topology.centroids.iter().enumerate() {
        if let Some(pred) = front_visible {
            if !pred(*centroid) {
                continue;
            }
        }
        let Some(sp) = projector.project(*centroid) else {
            continue;
        };
        let dx = sp[0] - center_px[0];
        let dy = sp[1] - center_px[1];
        if dx * dx + dy * dy <= r2 {
            out.push(ti as u32);
        }
    }
    out
}

/// L4：屏空间框选（marquee，可选前向遮挡剔除）。
pub fn select_screen_rect(
    topology: &MeshSelectionTopology,
    projector: &ScreenProjector,
    min_px: [f32; 2],
    max_px: [f32; 2],
    front_visible: Option<&dyn Fn([f64; 3]) -> bool>,
) -> Vec<u32> {
    let x0 = min_px[0].min(max_px[0]);
    let x1 = min_px[0].max(max_px[0]);
    let y0 = min_px[1].min(max_px[1]);
    let y1 = min_px[1].max(max_px[1]);
    let mut out = Vec::new();
    for (ti, centroid) in topology.centroids.iter().enumerate() {
        if let Some(pred) = front_visible {
            if !pred(*centroid) {
                continue;
            }
        }
        let Some(sp) = projector.project(*centroid) else {
            continue;
        };
        if sp[0] >= x0 && sp[0] <= x1 && sp[1] >= y0 && sp[1] <= y1 {
            out.push(ti as u32);
        }
    }
    out
}

// ───────────────────────────── 伪彩 QC ─────────────────────────────

/// 1 kHz 吸声系数伪彩映射：蓝（α≈0，强反射）→ 橙（α≈1，强吸声）。
pub fn false_color_1k(alpha: f32) -> [f32; 3] {
    let a = alpha.clamp(0.0, 1.0);
    const BLUE: [f32; 3] = [0.12, 0.32, 0.95];
    const TEAL: [f32; 3] = [0.15, 0.80, 0.72];
    const AMBER: [f32; 3] = [0.97, 0.80, 0.18];
    const ORANGE: [f32; 3] = [1.00, 0.38, 0.04];
    let lerp = |a: [f32; 3], b: [f32; 3], t: f32| {
        [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
    };
    if a < 0.5 {
        lerp(BLUE, TEAL, a * 2.0)
    } else if a < 0.75 {
        lerp(TEAL, AMBER, (a - 0.5) * 4.0)
    } else {
        lerp(AMBER, ORANGE, (a - 0.75) * 4.0)
    }
}

/// 未分配材质的洋红警示色（伪彩 QC 视图）。
pub const UNASSIGNED_MAGENTA: [f32; 3] = [0.96, 0.09, 0.86];

/// 伪彩 QC 叠加层沿法向的偏移（m）：确保热力图永不与房间壳体共面 Z-fighting。
pub const QC_OVERLAY_OFFSET_M: f64 = 0.0025;

// ───────────────────────────── 选择工具与状态 ─────────────────────────────

/// L1 分组/材质列表条目（名称 + 三角形集合 + 面积）。
#[derive(Debug, Clone, PartialEq)]
pub struct FaceGroupStat {
    pub name: String,
    pub triangles: Vec<u32>,
    pub area_m2: f64,
}

/// 面选择工具。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FaceSelectTool {
    /// L2：单击 + 共面 BFS 洪泛。
    #[default]
    CoplanarFlood,
    /// L3：单击 + 连通分量（`L`）。
    Component,
    /// L4：屏空间圆形笔刷（`C` + 滚轮调半径）。
    CircleBrush,
    /// L4：屏空间框选（`B` 拖拽）。
    Marquee,
}

impl FaceSelectTool {
    pub fn label(self, is_zh: bool) -> &'static str {
        match (self, is_zh) {
            (Self::CoplanarFlood, true) => "共面洪泛 (L2)",
            (Self::Component, true) => "连通分量 (L3 · L)",
            (Self::CircleBrush, true) => "圆形笔刷 (L4 · C)",
            (Self::Marquee, true) => "框选 (L4 · B)",
            (Self::CoplanarFlood, false) => "Coplanar Flood (L2)",
            (Self::Component, false) => "Component (L3 · L)",
            (Self::CircleBrush, false) => "Circle Brush (L4 · C)",
            (Self::Marquee, false) => "Marquee (L4 · B)",
        }
    }
}

/// 面材质画师全局状态（5 层选择漏斗 + 6 段材质 + 撤销/重做 + 伪彩 QC）。
#[derive(Resource)]
pub struct FacePainterState {
    pub topology: MeshSelectionTopology,
    /// L1 材质 / 分组列表（名称 + 三角形数 + 面积 m²）。
    pub groups: Vec<FaceGroupStat>,
    /// RART 空间顶点（与 `topology` 同源）。
    pub vertices: Vec<[f64; 3]>,
    pub triangles: Vec<[usize; 3]>,
    /// 逐三角形材质表下标（`None` = 未分配），指向 [`Self::palette`]。
    ///
    /// 02 整改：**不再只存预设序号**。滑块细调后的 6 段 α/s 必须原样保留，
    /// 因此槽位改为「本会话唯一材质表」的下标（同名异值的两组系数各占一项）。
    pub slots: Vec<Option<u8>>,
    /// 唯一材质表（名称 + 6 段 α + 6 段 s），`slots` 用它的下标。
    ///
    /// 只在加载 / 赋值 / 工程恢复时按**完整材质值**登记；撤销、重做、伪彩 QC 与导出
    /// 全部读这一份数据，因此不会再出现「滑块调过、导出却按预设名重建」的脱节。
    pub palette: Vec<FaceMaterial>,
    pub selection: Vec<u32>,
    pub tool: FaceSelectTool,
    /// L2 二面角阈值（2°–35°，默认 10°）。
    pub dihedral_deg: f32,
    /// L2 是否限制为同一视觉材质。
    pub same_material_only: bool,
    /// L4 笔刷半径（px）。
    pub brush_radius_px: f32,
    /// L4 是否启用前向遮挡剔除。
    pub front_occlusion: bool,
    /// L5 微小面阈值（m²）。
    pub tiny_area_m2: f64,
    /// 声学伪彩 QC 视图开关。
    pub qc_view: bool,
    /// QC 网格需要重建。
    pub qc_dirty: bool,
    /// QC 洋红闪烁相位（0/1 交替）。
    pub qc_blink_phase: u32,
    /// 当前用于赋值的新面材质预设。
    pub active_preset: AcousticPreset,
    /// 细调后的当前材质（slider 编辑目标）。
    pub brush_material: FaceMaterial,
    pub enabled: bool,
    pub undo_stack: Vec<Vec<FaceMaterialOverride>>,
    pub redo_stack: Vec<Vec<FaceMaterialOverride>>,
    pub status: Option<String>,
    /// 上次笔刷位置（`>= 3 px` 移动节流）。
    pub last_brush_px: Option<[f32; 2]>,
    /// marquee 起点（像素）。
    pub marquee_start_px: Option<[f32; 2]>,
    pub marquee_current_px: Option<[f32; 2]>,
    /// 最近一次操作的耗时（ms，Gate 1 性能自检显示）。
    pub last_op_ms: f64,
    pub revision: u64,
    /// **选区代数**：`selection` 每次变化（选择/清空/撤销/重做/换网格）自增。
    ///
    /// 3D 高亮网格与轮廓线只在代数变化时重建，逐帧 O(1) 早退 —— 这是
    /// 「点击 L1 分组后立刻在 3D 里看到面高亮」的低代价前提。
    pub selection_revision: u64,
    /// 载入的 mesh 预检报告（HUD 复用）。
    pub preflight: Option<MeshPreflightReport>,
}

impl Default for FacePainterState {
    fn default() -> Self {
        Self {
            topology: MeshSelectionTopology::default(),
            groups: Vec::new(),
            vertices: Vec::new(),
            triangles: Vec::new(),
            slots: Vec::new(),
            palette: Vec::new(),
            selection: Vec::new(),
            tool: FaceSelectTool::CoplanarFlood,
            dihedral_deg: 10.0,
            same_material_only: false,
            brush_radius_px: 42.0,
            front_occlusion: false,
            tiny_area_m2: TINY_FACE_AREA_M2,
            qc_view: false,
            qc_dirty: false,
            qc_blink_phase: 0,
            active_preset: AcousticPreset::Drywall,
            brush_material: FaceMaterial::from_preset(AcousticPreset::Drywall),
            enabled: false,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            status: None,
            last_brush_px: None,
            marquee_start_px: None,
            marquee_current_px: None,
            last_op_ms: 0.0,
            revision: 1,
            selection_revision: 1,
            preflight: None,
        }
    }
}

impl FacePainterState {
    /// 载入房间/导入网格：一次性构建选择拓扑（Gate 1 预算内）。
    pub fn load_mesh(
        &mut self,
        vertices: Vec<[f64; 3]>,
        triangles: Vec<[usize; 3]>,
        material_of_tri: &[Option<u32>],
        preflight: Option<MeshPreflightReport>,
    ) {
        let t0 = std::time::Instant::now();
        self.topology = if material_of_tri.len() == triangles.len() {
            MeshSelectionTopology::build_with_materials(&vertices, &triangles, material_of_tri)
        } else {
            MeshSelectionTopology::build(&vertices, &triangles)
        };
        self.slots = vec![None; triangles.len()];
        self.palette.clear();
        self.vertices = vertices;
        self.triangles = triangles;
        self.selection.clear();
        self.selection_revision = self.selection_revision.wrapping_add(1);
        self.undo_stack.clear();
        self.redo_stack.clear();
        self.preflight = preflight;
        self.qc_dirty = true;
        self.revision += 1;
        self.last_op_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.status = Some(self.topology.summary(false));
    }

    /// 接管**后台导入线程已建好的**选择拓扑（主线程零几何重算，杜绝导入卡顿）。
    ///
    /// 与 [`Self::load_mesh`] 的区别：不重新构建邻接表 / 并查集 / 法向 / 面积，
    /// 只是一次 move 赋值。导入路径必须走这里，否则大房间（10 万面）光建拓扑就会
    /// 卡住 UI 线程数百毫秒 —— 这正是 Hands-on 测试里「第二次导入后界面卡死」的元凶。
    ///
    /// 同时**清空**陈旧选区、伪彩 QC 与撤销/重做栈：旧网格的三角形索引对新网格毫无意义。
    pub fn load_prebuilt_mesh(
        &mut self,
        topology: MeshSelectionTopology,
        vertices: Vec<[f64; 3]>,
        triangles: Vec<[usize; 3]>,
        groups: Vec<FaceGroupStat>,
        preflight: Option<MeshPreflightReport>,
    ) {
        self.topology = topology;
        self.vertices = vertices;
        self.triangles = triangles;
        self.groups = groups;
        self.slots = vec![None; self.triangles.len()];
        self.palette.clear();
        self.selection.clear();
        self.marquee_start_px = None;
        self.marquee_current_px = None;
        self.last_brush_px = None;
        self.undo_stack.clear();
        self.redo_stack.clear();
        self.qc_view = false;
        self.qc_dirty = true;
        self.preflight = preflight;
        self.revision = self.revision.wrapping_add(1);
        self.selection_revision = self.selection_revision.wrapping_add(1);
        self.status = Some(self.topology.summary(false));
    }

    /// 单位（mm/cm/m）或轴向（Y-up/Z-up）重标定后的**无损几何更新**：
    /// 仅更新顶点坐标、重建法向/形心/面积/包围盒拓扑并重算 L1 分组面积，
    /// **100% 保留已刷面材质（`slots`/`palette`）、当前选区与撤销/重做栈**！
    pub fn update_transformed_geometry(
        &mut self,
        positions: Vec<[f64; 3]>,
        preflight: Option<MeshPreflightReport>,
    ) {
        let t0 = std::time::Instant::now();
        let mat_of_tri = self.topology.material_of_tri.clone();
        self.vertices = positions;
        self.topology = if mat_of_tri.len() == self.triangles.len() {
            MeshSelectionTopology::build_with_materials(
                &self.vertices,
                &self.triangles,
                &mat_of_tri,
            )
        } else {
            MeshSelectionTopology::build(&self.vertices, &self.triangles)
        };
        for g in &mut self.groups {
            g.area_m2 = g
                .triangles
                .iter()
                .filter_map(|&ti| self.topology.areas.get(ti as usize).copied())
                .sum();
        }
        self.preflight = preflight;
        self.qc_dirty = true;
        self.revision = self.revision.wrapping_add(1);
        self.selection_revision = self.selection_revision.wrapping_add(1);
        self.last_op_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.status = Some(self.topology.summary(false));
    }

    /// 载入房间 `Bundle` 几何（启动时调用）。
    pub fn load_bundle(&mut self, bundle: &rart_core::bundle::Bundle) {
        let g = &bundle.geometry;
        let vertices: Vec<[f64; 3]> = g
            .vertices
            .chunks_exact(3)
            .map(|c| [c[0] as f64, c[1] as f64, c[2] as f64])
            .collect();
        let triangles: Vec<[usize; 3]> = g
            .triangles
            .chunks_exact(3)
            .map(|c| [c[0] as usize, c[1] as usize, c[2] as usize])
            .collect();
        let mats: Vec<Option<u32>> = g.material_ids.iter().map(|m| Some(*m)).collect();
        let (rep, _) = crate::import::preflight_from_bundle(bundle);
        let mats_fixed = if mats.len() == triangles.len() {
            mats
        } else {
            vec![None; triangles.len()]
        };
        self.load_mesh(vertices, triangles, &mats_fixed, Some(rep));
        // L1 分组：按 bundle 材质名聚合（名称 → 三角形集合 → 面积）
        let names: Vec<String> = bundle.materials.materials.keys().cloned().collect();
        let mut groups: Vec<FaceGroupStat> = Vec::new();
        for (ti, m) in self.topology.material_of_tri.clone().iter().enumerate() {
            let Some(mid) = m else { continue };
            let name = names
                .get(*mid as usize)
                .cloned()
                .unwrap_or_else(|| format!("Material #{mid}"));
            let area = self.topology.areas.get(ti).copied().unwrap_or(0.0);
            match groups.iter_mut().find(|g| g.name == name) {
                Some(g) => {
                    g.triangles.push(ti as u32);
                    g.area_m2 += area;
                }
                None => groups.push(FaceGroupStat {
                    name,
                    triangles: vec![ti as u32],
                    area_m2: area,
                }),
            }
        }
        groups.sort_by(|a, b| b.area_m2.total_cmp(&a.area_m2));
        self.groups = groups;
        // 房间载入时按 bundle 材质名初始化逐面预设（L1 材质列表的起点）
        for (ti, m) in self.topology.material_of_tri.clone().iter().enumerate() {
            let Some(mid) = m else { continue };
            let name = names.get(*mid as usize).cloned().unwrap_or_default();
            if let Some(preset) = AcousticPreset::from_name(&name) {
                // 02：L1 播种也走材质表（按完整六带值登记），槽位不再存预设序号。
                let Some(idx) = self.intern_material(&FaceMaterial::from_preset(preset)) else {
                    continue;
                };
                if let Some(slot) = self.slots.get_mut(ti) {
                    *slot = Some(idx);
                }
            }
        }
        self.qc_dirty = true;
    }

    /// 材质表登记（按**完整材质值**去重），返回逐面槽位下标。
    ///
    /// `None` = 材质值非法（名称空 / 系数非有限）或材质表已满（`u8` 下标上限 256 项）。
    /// 同名不同值的材质各自登记一项，绝不合并——这是 02 的核心不变量。
    fn intern_material(&mut self, m: &FaceMaterial) -> Option<u8> {
        let m = m.clamped();
        if !m.is_valid() {
            return None;
        }
        if let Some(i) = self.palette.iter().position(|x| *x == m) {
            return Some(i as u8);
        }
        if self.palette.len() > u8::MAX as usize {
            return None;
        }
        let idx = self.palette.len() as u8;
        self.palette.push(m);
        Some(idx)
    }

    /// 三角形当前材质（`None` = 未分配，或槽位越界/材质表缺失）。
    #[allow(dead_code)] // 单测与外部工具读取；UI 走 `overrides()` / `qc_colors()`
    pub fn material_of_tri(&self, ti: usize) -> Option<&FaceMaterial> {
        let slot = self.slots.get(ti).copied().flatten()?;
        self.palette.get(slot as usize)
    }

    /// 本会话已登记的材质表（同名异值各自一项，顺序 = 首次使用顺序）。
    #[allow(dead_code)] // 供外部工具 / 后续 HUD 复用；当前 UI 只读 overrides()
    pub fn materials_in_use(&self) -> &[FaceMaterial] {
        &self.palette
    }

    /// 替换 L1 分组列表（导入模型时按 OBJ/glTF 的 `g`/`o`/primitive 分组）。
    #[allow(dead_code)] // 导入路径统一走 `load_prebuilt_mesh`（分组随拓扑一起接管）；保留给单测与外部工具
    pub fn set_groups(&mut self, groups: Vec<FaceGroupStat>) {
        self.groups = groups;
    }

    /// L1：按分组一键选中（返回选中面数）。
    pub fn select_group(&mut self, idx: usize) -> usize {
        let Some(g) = self.groups.get(idx) else {
            return 0;
        };
        self.selection = g.triangles.clone();
        self.selection_revision = self.selection_revision.wrapping_add(1);
        self.status = Some(format!(
            "L1 分组「{}」: {} 面 / {:.2} m²",
            g.name,
            g.triangles.len(),
            g.area_m2
        ));
        self.selection.len()
    }

    /// 清空当前选区（`Esc` / 切换房间 / 模式互斥时调用）。
    ///
    /// 返回清空前是否有选区；`selection_revision` 只在**真正变化**时自增，
    /// 因此反复清空不会白建一次 3D 高亮网格。
    pub fn clear_selection(&mut self) -> bool {
        self.marquee_start_px = None;
        self.marquee_current_px = None;
        if self.selection.is_empty() {
            return false;
        }
        self.selection.clear();
        self.selection_revision = self.selection_revision.wrapping_add(1);
        true
    }

    /// 当前逐三角形材质覆写（用于 `rart_project.json` 持久化）。
    ///
    /// 02：每组覆写携带**完整六带材质值**（`FaceMaterial`），不再只存预设名；
    /// 同名不同值的两组材质是两条独立记录，工程往返后仍然是两组。
    pub fn overrides(&self) -> Vec<FaceMaterialOverride> {
        let mut by_material: Vec<(u8, Vec<u32>)> = Vec::new();
        for (ti, slot) in self.slots.iter().enumerate() {
            let Some(p) = slot else { continue };
            if (*p as usize) >= self.palette.len() {
                continue;
            }
            match by_material.iter_mut().find(|(k, _)| k == p) {
                Some((_, list)) => list.push(ti as u32),
                None => by_material.push((*p, vec![ti as u32])),
            }
        }
        by_material.sort_unstable_by_key(|(k, _)| *k);
        by_material
            .into_iter()
            .filter_map(|(p, tris)| {
                let material = self.palette.get(p as usize)?.clone();
                Some(FaceMaterialOverride {
                    triangles: tris,
                    material,
                })
            })
            .collect()
    }

    /// 由工程文件恢复逐面材质覆写（Phase 3 工程载入）。
    ///
    /// # Phase 2 兼容（M6）
    /// `overrides` 为空 ⇒ **保留** `load_bundle` / `load_mesh` 播种的 L1 基础材质，绝不整体清空。
    ///
    /// # 严格校验
    /// 越界三角形索引（房间网格已变）、空三角形列表、系数非有限或名称为空一律返回错误，
    /// 绝不静默裁剪 —— 否则材质会被悄悄贴到错误的面或丢掉，用户无从察觉。
    ///
    /// # 02 兼容说明
    /// 材质按工程里存储的**完整六带值**恢复（旧工程写的就是预设值，结果不变）；
    /// 不再要求名称命中内置预设，因此自定义材质（任意名称 + 任意系数）可原样往返。
    pub fn apply_overrides(
        &mut self,
        overrides: &[FaceMaterialOverride],
    ) -> Result<usize, String> {
        if overrides.is_empty() {
            self.status = Some("工程无逐面材质覆写：保留 L1 基础材质 (Phase 2 兼容)".into());
            return Ok(0);
        }
        self.replace_overrides(overrides)
    }

    /// **变更前校验**（只读）：这批覆写能否完整应用到当前网格。
    ///
    /// GUI / 启动流程在调用 [`Self::apply_overrides`]（以及任何其它状态改动）之前先调用它，
    /// 校验失败时什么都不要应用 —— 否则会出现「构件已恢复、面材质被丢弃却显示成功」。
    /// 通过时返回将被覆写的面数。
    #[allow(dead_code)] // GUI（`ui.rs` 加载工程）与外部工具的先验入口；应用内部走 `apply_overrides`
    pub fn validate_overrides(&self, overrides: &[FaceMaterialOverride]) -> Result<usize, String> {
        validate_face_overrides(overrides, self.tri_count())
    }

    /// 无条件以给定覆写重建全部槽位（空列表 = 全部清空）——撤销/重做栈专用。
    ///
    /// 与 [`Self::apply_overrides`] 的区别：后者对空列表保留 L1 播种材质（Phase 2 工程语义），
    /// 而撤销到「初始无覆写」状态时**必须**真正清空，否则撤销无效。
    fn restore_snapshot(&mut self, overrides: &[FaceMaterialOverride]) -> Result<usize, String> {
        self.replace_overrides(overrides)
    }

    /// 严格校验后重建全部槽位。
    ///
    /// 02：材质以**存储的完整六带值**恢复，不再按名称回查预设
    /// （旧实现用 `AcousticPreset::from_name` 关键词识别，会把自定义系数悄悄换成预设值）。
    /// 因此这里的「严格」只针对真正会造成静默损坏的情形：
    /// 名称空 / 系数越界或非有限、三角形列表为空、三角形索引越界、同一面重复赋值、
    /// 材质种类超过 256 项（`u8` 槽位上限）。
    ///
    /// **必须在改动任何数据之前完成全部校验**：报错时槽位与材质表保持原样。
    fn replace_overrides(&mut self, overrides: &[FaceMaterialOverride]) -> Result<usize, String> {
        // 1) 变更前完整校验：唯一实现见 `validate_face_overrides`（只读，不触碰任何状态）
        validate_face_overrides(overrides, self.tri_count())?;
        // 2) 先按覆写顺序在临时表里登记材质（纯计算）。校验已通过 ⇒ 登记不会失败，
        //    因此不会出现「材质表已改、槽位没改」的半应用状态。
        let mut palette: Vec<FaceMaterial> = Vec::with_capacity(overrides.len());
        let mut slot_of_override: Vec<u8> = Vec::with_capacity(overrides.len());
        for o in overrides {
            let m = o.material.clamped();
            let idx = match palette.iter().position(|x| *x == m) {
                Some(i) => i,
                None => {
                    palette.push(m);
                    palette.len() - 1
                }
            };
            slot_of_override.push(idx as u8);
        }
        // —— 校验全部通过，下面才开始改动数据 ——
        for slot in self.slots.iter_mut() {
            *slot = None;
        }
        self.palette = palette;
        let mut painted = 0usize;
        for (o, idx) in overrides.iter().zip(slot_of_override) {
            for &t in &o.triangles {
                if let Some(slot) = self.slots.get_mut(t as usize) {
                    *slot = Some(idx);
                    painted += 1;
                }
            }
        }
        self.qc_dirty = true;
        self.revision += 1;
        self.status = Some(format!(
            "已恢复 {} 组面材质覆写（{painted} 个面）",
            overrides.len()
        ));
        Ok(painted)
    }

    fn push_undo(&mut self) {
        self.undo_stack.push(self.overrides());
        self.redo_stack.clear();
        if self.undo_stack.len() > 64 {
            self.undo_stack.remove(0);
        }
    }

    /// `Ctrl+Z` 撤销。
    pub fn undo(&mut self) -> bool {
        let Some(prev) = self.undo_stack.pop() else {
            return false;
        };
        self.redo_stack.push(self.overrides());
        // 材质回滚 ⇒ 选区高亮必须重建（缩略语义：撤销也算一次「选区状态变化」）。
        self.selection_revision = self.selection_revision.wrapping_add(1);
        // 撤销栈内的快照必然是对当前网格有效的，理论上不会失败；失败则保留当前状态并提示
        match self.restore_snapshot(&prev) {
            Ok(_) => self.status = Some("撤销 (Ctrl+Z)".into()),
            Err(e) => self.status = Some(format!("撤销失败（保留当前状态）: {e}")),
        }
        true
    }

    /// `Ctrl+Y` 重做。
    pub fn redo(&mut self) -> bool {
        let Some(next) = self.redo_stack.pop() else {
            return false;
        };
        self.undo_stack.push(self.overrides());
        // 同 `undo`：重做同样需要刷新 3D 当面高亮。
        self.selection_revision = self.selection_revision.wrapping_add(1);
        match self.restore_snapshot(&next) {
            Ok(_) => self.status = Some("重做 (Ctrl+Y)".into()),
            Err(e) => self.status = Some(format!("重做失败（保留当前状态）: {e}")),
        }
        true
    }

    /// 把当前 `brush_material` 赋给选中的三角形（单帧内完成，含撤销点）。
    ///
    /// 02：写入的是**完整材质值**（含 6 段滑块细调），不是预设序号——导出、伪彩与
    /// 工程保存都从这份值取数，因此不会再退回预设系数。
    pub fn assign_to_selection(&mut self) -> usize {
        if self.selection.is_empty() {
            self.status = Some("未选中任何面".into());
            return 0;
        }
        // 02：完整材质值入库前先校验（越界 / 非有限 / 空名一律明确报错，不静默夹紧成别的系数）。
        // 校验通过后 `clamped()` 是恒等变换，登记的就是用户设定的系数。
        if !self.brush_material.is_valid() {
            self.status = Some(format!(
                "材质非法（名称空或 6 段 α/s 不在 0..=1），未赋值: {}",
                self.brush_material.name
            ));
            return 0;
        }
        let material = self.brush_material.clamped();
        let Some(mat_idx) = self.intern_material(&material) else {
            self.status = Some("材质表已满（256 项不同材质），未赋值".into());
            return 0;
        };
        self.push_undo();
        let t0 = std::time::Instant::now();
        for &t in &self.selection {
            if let Some(slot) = self.slots.get_mut(t as usize) {
                *slot = Some(mat_idx);
            }
        }
        let n = self.selection.len();
        self.last_op_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.qc_dirty = true;
        self.revision += 1;
        self.status = Some(format!(
            "已为 {n} 个面赋材质 {}（α₁ₖ={:.2}，{:.2} m²）",
            self.brush_material.name,
            material.alpha_1k(),
            self.selection_area_m2()
        ));
        n
    }

    /// 选区总面积（m²）。
    pub fn selection_area_m2(&self) -> f64 {
        self.selection
            .iter()
            .filter_map(|&t| self.topology.areas.get(t as usize))
            .sum()
    }

    /// L5：全选未分配材质的面。
    pub fn select_unassigned(&mut self) -> usize {
        self.selection = self.topology.select_unassigned(&self.slots);
        self.selection_revision = self.selection_revision.wrapping_add(1);
        self.status = Some(format!("选中 {} 个未分配面", self.selection.len()));
        self.selection.len()
    }

    /// L5：按法向分类筛选（地面/天花/墙面）。
    pub fn select_class(&mut self, class: SurfaceNormalClass) -> usize {
        self.selection = self.topology.select_by_normal_class(class);
        self.selection_revision = self.selection_revision.wrapping_add(1);
        self.status = Some(format!("选中 {} 个{}面", self.selection.len(), class.label(true)));
        self.selection.len()
    }

    /// L5：微小面继承邻居材质（`< 0.01 m²`）。
    pub fn inherit_tiny(&mut self) -> usize {
        let mut ids: Vec<Option<usize>> = self.slots.iter().map(|s| s.map(|v| v as usize)).collect();
        let n = self.topology.inherit_tiny_face_materials(&mut ids, self.tiny_area_m2);
        if n > 0 {
            self.push_undo();
            for (i, v) in ids.iter().enumerate() {
                self.slots[i] = v.map(|x| x as u8);
            }
            self.qc_dirty = true;
            self.revision += 1;
        }
        self.status = Some(format!("{n} 个微小面继承邻居材质"));
        n
    }

    /// L2：以种子面做共面洪泛（同一视觉材质门控可选）。
    pub fn select_coplanar(&mut self, seed: u32) -> usize {
        let filter: Option<Vec<u32>> = if self.same_material_only {
            match self.topology.material_of_tri.get(seed as usize).copied().flatten() {
                Some(m) => Some(vec![m]),
                None => None,
            }
        } else {
            None
        };
        let t0 = std::time::Instant::now();
        self.selection = self
            .topology
            .coplanar_bfs(seed, self.dihedral_deg as f64, filter.as_deref());
        self.selection_revision = self.selection_revision.wrapping_add(1);
        self.last_op_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.status = Some(format!(
            "L2 共面洪泛: {} 面（{:.1}° 阈值，{:.3} ms）",
            self.selection.len(),
            self.dihedral_deg,
            self.last_op_ms
        ));
        self.selection.len()
    }

    /// L3：以种子面选中整个连通分量。
    pub fn select_component(&mut self, seed: u32) -> usize {
        let t0 = std::time::Instant::now();
        self.selection = self.topology.connected_component(seed);
        self.selection_revision = self.selection_revision.wrapping_add(1);
        self.last_op_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.status = Some(format!(
            "L3 连通分量: {} 面（{:.3} ms）",
            self.selection.len(),
            self.last_op_ms
        ));
        self.selection.len()
    }

    /// L4：屏空间圆形笔刷。
    pub fn brush_select(
        &mut self,
        projector: &ScreenProjector,
        center_px: [f32; 2],
        add: bool,
        front_visible: Option<&dyn Fn([f64; 3]) -> bool>,
    ) -> usize {
        let t0 = std::time::Instant::now();
        let hit = select_screen_circle(
            &self.topology,
            projector,
            center_px,
            self.brush_radius_px,
            front_visible,
        );
        if add {
            for t in hit {
                if !self.selection.contains(&t) {
                    self.selection.push(t);
                }
            }
        } else {
            self.selection = hit;
        }
        self.selection_revision = self.selection_revision.wrapping_add(1);
        self.last_op_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.last_brush_px = Some(center_px);
        self.status = Some(format!(
            "L4 圆形笔刷: {} 面（r={:.0} px，{:.3} ms）",
            self.selection.len(),
            self.brush_radius_px,
            self.last_op_ms
        ));
        self.selection.len()
    }

    /// L4：屏空间框选。
    pub fn marquee_select(
        &mut self,
        projector: &ScreenProjector,
        a: [f32; 2],
        b: [f32; 2],
        add: bool,
        front_visible: Option<&dyn Fn([f64; 3]) -> bool>,
    ) -> usize {
        let t0 = std::time::Instant::now();
        let hit = select_screen_rect(&self.topology, projector, a, b, front_visible);
        if add {
            for t in hit {
                if !self.selection.contains(&t) {
                    self.selection.push(t);
                }
            }
        } else {
            self.selection = hit;
        }
        self.selection_revision = self.selection_revision.wrapping_add(1);
        self.last_op_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.marquee_start_px = None;
        self.marquee_current_px = None;
        self.status = Some(format!(
            "L4 框选: {} 面（{:.3} ms）",
            self.selection.len(),
            self.last_op_ms
        ));
        self.selection.len()
    }

    /// 伪彩 QC：逐三角形颜色（1 kHz α 蓝→橙；未分配 = 洋红）。
    ///
    /// 02：按**实际保存的六带材质值**取 1 kHz α，而不是按预设名重建，
    /// 因此滑块细调/自定义材质的伪彩与烘焙系数一致。
    pub fn qc_colors(&self) -> Vec<[f32; 3]> {
        let mut out = Vec::with_capacity(self.tri_count());
        for slot in &self.slots {
            match (*slot).and_then(|p| self.palette.get(p as usize)) {
                Some(m) => out.push(false_color_1k(m.alpha_1k())),
                None => out.push(UNASSIGNED_MAGENTA),
            }
        }
        out
    }

    #[inline]
    pub fn tri_count(&self) -> usize {
        self.topology.tri_count
    }
}

#[inline]
#[allow(dead_code)] // 02 整改后槽位存材质表下标；保留供旧数据/外部工具解码与单测使用
fn preset_from_index(i: u8) -> Option<AcousticPreset> {
    AcousticPreset::ALL.get(i as usize).copied()
}

/// 预设索引（`AcousticPreset as u8` 的逆向查询）。
///
/// 02 整改后逐面槽位保存的是 [`FacePainterState::palette`] 下标而非预设序号，
/// 这里保留给外部工具 / 旧数据解码与单测使用。
#[allow(dead_code)]
pub fn preset_index(preset: AcousticPreset) -> u8 {
    AcousticPreset::ALL
        .iter()
        .position(|p| *p == preset)
        .unwrap_or(1) as u8
}

// ───────────────────────────── Bevy 系统 ─────────────────────────────

/// 屏幕覆盖层标记（伪彩 QC 网格实体）。
#[derive(Component)]
pub struct FaceQcOverlay;

/// 选中面**半透明面覆盖**实体标记（3D 里一眼看清「哪些面被选中」）。
#[derive(Component)]
pub struct FaceSelectionSurfaceOverlay;

/// 面选择高亮每帧上限（避免超大选区拖垮绘制）。
pub const MAX_HIGHLIGHT_TRIS: usize = 8_000;

/// 选中面半透明覆盖层沿**朝房间内部**法向的抬升量（m）。
///
/// 数值关系是刻意设计的，三层叠加**零 Z-fighting**：
/// 房间壳体 `0` < 伪彩 QC 热力图 [`QC_OVERLAY_OFFSET_M`] `0.0025` < 选中面填充 `0.0045`
/// < 选区内部棱线 `0.0055` < 选区外轮廓亮边 `0.0065`。
pub const FACE_SELECT_SURFACE_OFFSET_M: f64 = 0.0045;
/// 选区内侧（相邻 >=2 个选中面）棱线抬升量（m）。
pub const FACE_SELECT_INTERIOR_OFFSET_M: f64 = 0.0055;
/// 选区外轮廓（只被 1 个选中面引用）亮边抬升量（m）。
pub const FACE_SELECT_BOUNDARY_OFFSET_M: f64 = 0.0065;
/// 选区外轮廓亮边颜色（鲜亮琥珀黄，屏幕上一眼跳出）。
pub const FACE_SELECT_BOUNDARY_COLOR: Color = Color::srgba(1.0, 0.90, 0.18, 1.0);
/// 选区内部棱线颜色（柔和青，弱于外轮廓）。
pub const FACE_SELECT_INTERIOR_COLOR: Color = Color::srgba(0.20, 0.95, 1.0, 0.45);
/// 选中面半透明填充基色（与 `sync_face_selection_mesh_system` 的材质一致）。
pub const FACE_SELECT_FILL_COLOR: [f32; 4] = [0.10, 0.85, 1.0, 0.36];

/// 逐三角形「朝房间内部」的单位法向。
///
/// 符号逻辑与 `sync_face_qc_view_system` **完全一致**：取三角形自身法向，若它背离房间
/// 包围盒中心则整体取反。所有叠加层（伪彩、选中填充、选区棱线）都用这同一个方向抬升，
/// 因此贴面永不共面 Z-fighting。
pub fn inward_unit_normal(topology: &MeshSelectionTopology, ti: usize) -> [f64; 3] {
    let n = topology
        .normals
        .get(ti)
        .copied()
        .unwrap_or([0.0, 0.0, 1.0]);
    let centroid = topology.centroids.get(ti).copied().unwrap_or([0.0; 3]);
    let bbox_center = [
        0.5 * (topology.bbox_min[0] + topology.bbox_max[0]),
        0.5 * (topology.bbox_min[1] + topology.bbox_max[1]),
        0.5 * (topology.bbox_min[2] + topology.bbox_max[2]),
    ];
    let to_center = [
        bbox_center[0] - centroid[0],
        bbox_center[1] - centroid[1],
        bbox_center[2] - centroid[2],
    ];
    let facing = n[0] * to_center[0] + n[1] * to_center[1] + n[2] * to_center[2];
    let sign = if facing >= 0.0 { 1.0 } else { -1.0 };
    let unit = [n[0] * sign, n[1] * sign, n[2] * sign];
    let len = (unit[0] * unit[0] + unit[1] * unit[1] + unit[2] * unit[2]).sqrt();
    if len.is_finite() && len > 1e-12 {
        [unit[0] / len, unit[1] / len, unit[2] / len]
    } else {
        [0.0, 0.0, 1.0]
    }
}

/// 受抬升后的选中面填充几何（flat-shaded，每面 3 个独立顶点）。
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FaceSelectionSurfaceGeometry {
    /// Bevy 空间位置（每三角形 3 个顶点，已沿朝内法向抬升 `offset_m`）。
    pub positions: Vec<[f32; 3]>,
    /// Bevy 空间平直法向（unlit 渲染也会写入，保持网格完整）。
    pub normals: Vec<[f32; 3]>,
    pub indices: Vec<u32>,
    /// 实际参与的三角形数（`<= MAX_HIGHLIGHT_TRIS`）。
    pub tri_count: usize,
}

impl FaceSelectionSurfaceGeometry {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tri_count == 0
    }
}

/// 构建选中面半透明填充网格（沿朝内法向抬升 `offset_m`）。
///
/// 所有输出顶点、法向必须有限（无 `NaN` / `inf`）：几何来自房间壳体，理论上有界，
/// 但这里仍逐分量过滤，保证坏数据不会把整个 3D 高亮拖成一片空白。
pub fn build_face_selection_surface_geometry(
    vertices: &[[f64; 3]],
    triangles: &[[usize; 3]],
    topology: &MeshSelectionTopology,
    selection: &[u32],
    offset_m: f64,
) -> FaceSelectionSurfaceGeometry {
    let mut out = FaceSelectionSurfaceGeometry::default();
    for &ti in selection.iter().take(MAX_HIGHLIGHT_TRIS) {
        let Some(t) = triangles.get(ti as usize) else {
            continue;
        };
        let (Some(&p0), Some(&p1), Some(&p2)) =
            (vertices.get(t[0]), vertices.get(t[1]), vertices.get(t[2]))
        else {
            continue;
        };
        let n = inward_unit_normal(topology, ti as usize);
        let o = [n[0] * offset_m, n[1] * offset_m, n[2] * offset_m];
        let lifted = [
            [p0[0] + o[0], p0[1] + o[1], p0[2] + o[2]],
            [p1[0] + o[0], p1[1] + o[1], p1[2] + o[2]],
            [p2[0] + o[0], p2[1] + o[1], p2[2] + o[2]],
        ];
        if lifted
            .iter()
            .any(|p| p.iter().any(|c| !c.is_finite()))
            || n.iter().any(|c| !c.is_finite())
        {
            continue;
        }
        // 朝向房间内部的法向在 Bevy 空间里可直接作为顶点法向（同一 SO(3) 旋转）。
        let n_bevy = rart_to_bevy_vec3(n);
        let base = out.positions.len() as u32;
        for p in lifted {
            let b = rart_to_bevy_vec3(p);
            out.positions.push([b.x, b.y, b.z]);
            out.normals.push([n_bevy.x, n_bevy.y, n_bevy.z]);
        }
        out.indices.extend_from_slice(&[base, base + 1, base + 2]);
        out.tri_count += 1;
    }
    out
}

/// 一条已抬升的选区棱线（RART 空间）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FaceSelectionEdge {
    pub a: [f64; 3],
    pub b: [f64; 3],
}

/// 选区棱线拆分结果：外轮廓 vs 内部。
#[derive(Debug, Clone, Default)]
pub struct FaceSelectionEdges {
    /// 只被 **1** 个选中三角形引用的边 = 选区外轮廓（亮点）。
    pub boundary: Vec<FaceSelectionEdge>,
    /// 被 **>= 2** 个选中三角形共享的边 = 选区内部（暗青）。
    pub interior: Vec<FaceSelectionEdge>,
}

/// 计算选区外轮廓边与内部边，并按各自抬升量沿朝内法向抬升。
///
/// 边的判据是无向顶点对 `(min_idx, max_idx)` 在选中三角形集合里出现的次数：
/// `1` => 轮廓，`>= 2` => 内部。抬升方向取引用该边的三角形朝内法向**均值**
/// （轮廓边只有 1 个贡献者，内部边 2 个），因此折角处也不会陷进壳体。
pub fn build_face_selection_edges(
    vertices: &[[f64; 3]],
    triangles: &[[usize; 3]],
    topology: &MeshSelectionTopology,
    selection: &[u32],
) -> FaceSelectionEdges {
    // (min, max) -> (出现次数, 抬升向量和)
    let mut acc: HashMap<(u32, u32), (u32, [f64; 3])> = HashMap::new();
    for &ti in selection.iter().take(MAX_HIGHLIGHT_TRIS) {
        let Some(t) = triangles.get(ti as usize) else {
            continue;
        };
        if t.iter().any(|&v| v >= vertices.len()) {
            continue;
        }
        let n = inward_unit_normal(topology, ti as usize);
        let dir = [
            n[0] * FACE_SELECT_BOUNDARY_OFFSET_M,
            n[1] * FACE_SELECT_BOUNDARY_OFFSET_M,
            n[2] * FACE_SELECT_BOUNDARY_OFFSET_M,
        ];
        for k in 0..3 {
            let (i, j) = (t[k] as u32, t[(k + 1) % 3] as u32);
            if i == j {
                continue;
            }
            let key = if i < j { (i, j) } else { (j, i) };
            let e = acc.entry(key).or_insert((0, [0.0; 3]));
            e.0 += 1;
            e.1[0] += dir[0];
            e.1[1] += dir[1];
            e.1[2] += dir[2];
        }
    }
    let mut out = FaceSelectionEdges::default();
    for ((i, j), (count, sum)) in acc {
        let (Some(&pa), Some(&pb)) = (vertices.get(i as usize), vertices.get(j as usize)) else {
            continue;
        };
        let offset_m = if count <= 1 {
            FACE_SELECT_BOUNDARY_OFFSET_M
        } else {
            FACE_SELECT_INTERIOR_OFFSET_M
        };
        let mean = [
            sum[0] / count as f64,
            sum[1] / count as f64,
            sum[2] / count as f64,
        ];
        let len = (mean[0] * mean[0] + mean[1] * mean[1] + mean[2] * mean[2]).sqrt();
        let o = if len.is_finite() && len > 1e-12 {
            [
                mean[0] / len * offset_m,
                mean[1] / len * offset_m,
                mean[2] / len * offset_m,
            ]
        } else {
            [0.0, 0.0, offset_m]
        };
        let edge = FaceSelectionEdge {
            a: [pa[0] + o[0], pa[1] + o[1], pa[2] + o[2]],
            b: [pb[0] + o[0], pb[1] + o[1], pb[2] + o[2]],
        };
        if count <= 1 {
            out.boundary.push(edge);
        } else {
            out.interior.push(edge);
        }
    }
    // HashMap 迭代顺序不稳定：固定排序让单测可复现。
    let key = |e: &FaceSelectionEdge| (e.a[0], e.a[1], e.a[2], e.b[0], e.b[1], e.b[2]);
    out.boundary.sort_by(|x, y| {
        let (a, b) = (key(x), key(y));
        a.0.total_cmp(&b.0)
            .then(a.1.total_cmp(&b.1))
            .then(a.2.total_cmp(&b.2))
            .then(a.3.total_cmp(&b.3))
            .then(a.4.total_cmp(&b.4))
            .then(a.5.total_cmp(&b.5))
    });
    out.interior.sort_by(|x, y| {
        let (a, b) = (key(x), key(y));
        a.0.total_cmp(&b.0)
            .then(a.1.total_cmp(&b.1))
            .then(a.2.total_cmp(&b.2))
            .then(a.3.total_cmp(&b.3))
            .then(a.4.total_cmp(&b.4))
            .then(a.5.total_cmp(&b.5))
    });
    out
}

/// 读取当前活动 3D 相机的相位投影器（SBS 模式取该视口的一半）。
fn active_projector(
    windows: &Query<&Window, With<PrimaryWindow>>,
    cameras: &Query<(&Camera, &GlobalTransform), With<Camera3d>>,
) -> Option<(ScreenProjector, [f32; 2], Rect)> {
    let Ok(window) = windows.single() else {
        return None;
    };
    let cursor = window.cursor_position()?;
    for (camera, transform) in cameras.iter() {
        // P3-UX 修复：SBS 双目模式下未激活的另一只眼相机绝不可参与拾取/投影
        // （否则射线原点落在被隐藏的眼睛上，屏幕笔刷与点选会整体偏移半屏）。
        if !camera.is_active {
            continue;
        }
        let Some(rect) = camera.logical_viewport_rect() else {
            continue;
        };
        if !rect.contains(cursor) {
            continue;
        }
        let size = rect.size();
        if size.x < 2.0 || size.y < 2.0 {
            continue;
        }
        let projector = ScreenProjector::from_camera(
            transform,
            camera.clip_from_view(),
            size.x,
            size.y,
        );
        let local = [cursor.x - rect.min.x, cursor.y - rect.min.y];
        return Some((projector, local, rect));
    }
    None
}

/// 面选择键盘/鼠标输入系统（`L` / `C` / `B` / `Ctrl+Z` / `Ctrl+Y` / 滚轮笔刷半径）。
#[allow(clippy::too_many_arguments)]
pub fn face_select_input_system(
    keys: Res<ButtonInput<KeyCode>>,
    mouse: Res<ButtonInput<MouseButton>>,
    scroll: Res<AccumulatedMouseScroll>,
    mut contexts: EguiContexts,
    windows: Query<&Window, With<PrimaryWindow>>,
    cameras: Query<(&Camera, &GlobalTransform), With<Camera3d>>,
    spatial_query: avian3d::prelude::SpatialQuery,
    mut state: ResMut<FacePainterState>,
) {
    if !state.enabled {
        return;
    }

    // HUD 命中测试：指针悬停在 HUD 面板上时绝不穿透到 3D 选择/笔刷，
    // egui 正在输入时绝不抢走 L / C / B / Ctrl+Z 等键盘快捷键
    let (hud_over, egui_wants_kb) = contexts
        .ctx_mut()
        .map(|c| (is_pointer_over_hud_layer(c), c.egui_wants_keyboard_input()))
        .unwrap_or((false, false));

    // 滚轮调整笔刷半径（仅在启用且指针不在 HUD 上时生效）
    let wheel_delta = scroll.delta.y;
    if !hud_over && wheel_delta.abs() > 1e-4 {
        state.brush_radius_px =
            (state.brush_radius_px * (1.0 + 0.12 * wheel_delta)).clamp(6.0, 420.0);
    }

    if egui_wants_kb {
        // egui 正在编辑文本/滑动条：跳过所有键盘快捷键与鼠标绘制
        return;
    }

    // 快捷键
    if keys.just_pressed(KeyCode::KeyL) {
        state.tool = FaceSelectTool::Component;
        state.status = Some("L3 连通分量模式".into());
    }
    if keys.just_pressed(KeyCode::KeyC) {
        state.tool = FaceSelectTool::CircleBrush;
        state.status = Some("L4 圆形笔刷模式（滚轮调半径）".into());
    }
    if keys.just_pressed(KeyCode::KeyB) {
        state.tool = FaceSelectTool::Marquee;
        state.status = Some("L4 框选模式（拖拽选区）".into());
        state.marquee_start_px = None;
    }
    let ctrl = keys.pressed(KeyCode::ControlLeft) || keys.pressed(KeyCode::ControlRight);
    if ctrl && keys.just_pressed(KeyCode::KeyZ) {
        state.undo();
    }
    if ctrl && keys.just_pressed(KeyCode::KeyY) {
        state.redo();
    }
    if keys.just_pressed(KeyCode::Escape) {
        // 统一走 `clear_selection()`：同时重置 marquee 状态并递增 `selection_revision`。
        state.clear_selection();
    }

    // 指针在 HUD 上：不投影、不拾取、不绘制（避免点击面板时误改材质）
    if hud_over {
        state.last_brush_px = None;
        return;
    }

    let Some((projector, local_px, _rect)) = active_projector(&windows, &cameras) else {
        return;
    };
    let shift = keys.pressed(KeyCode::ShiftLeft) || keys.pressed(KeyCode::ShiftRight);
    let front_pred = |p: [f64; 3]| -> bool {
        // 前向遮挡剔除：从相机向面形心做 ray cast，命中的首个面需在该形心附近
        // P3-UX 修复：必须取**激活**的 3D 相机（SBS 未激活眼会给出错误视点）。
        let eye = match cameras.iter().find(|(c, _)| c.is_active) {
            Some((_, t)) => t.translation(),
            None => return true,
        };
        let target = rart_to_bevy_vec3(p);
        let dir = (target - eye).normalize_or_zero();
        if dir == Vec3::ZERO {
            return true;
        }
        let filter = avian3d::prelude::SpatialQueryFilter::from_mask(
            crate::constraints::GameLayer::RoomShell,
        );
        let Ok(dir3) = bevy::math::Dir3::new(dir) else {
            return true;
        };
        match spatial_query.cast_ray(
            eye,
            dir3,
            (target - eye).length() + 0.06,
            true,
            &filter,
        ) {
            Some(hit) => hit.distance + 0.05 >= (target - eye).length(),
            None => true,
        }
    };
    let front_opt: Option<&dyn Fn([f64; 3]) -> bool> = if state.front_occlusion {
        Some(&front_pred)
    } else {
        None
    };

    match state.tool {
        FaceSelectTool::CircleBrush => {
            if mouse.pressed(MouseButton::Left) {
                let need_move = match state.last_brush_px {
                    Some(prev) => {
                        let dx = local_px[0] - prev[0];
                        let dy = local_px[1] - prev[1];
                        dx * dx + dy * dy >= BRUSH_MOVE_THROTTLE_PX * BRUSH_MOVE_THROTTLE_PX
                    }
                    None => true,
                };
                if need_move {
                    let add = shift || state.last_brush_px.is_some();
                    state.brush_select(&projector, local_px, add, front_opt);
                }
            } else {
                state.last_brush_px = None;
            }
        }
        FaceSelectTool::Marquee => {
            if mouse.just_pressed(MouseButton::Left) {
                state.marquee_start_px = Some(local_px);
                state.marquee_current_px = Some(local_px);
            } else if mouse.pressed(MouseButton::Left) {
                state.marquee_current_px = Some(local_px);
            } else if mouse.just_released(MouseButton::Left) {
                if let (Some(a), Some(b)) = (state.marquee_start_px, state.marquee_current_px) {
                    let dist2 = (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2);
                    if dist2 >= 4.0 {
                        state.marquee_select(&projector, a, b, shift, front_opt);
                    }
                }
                state.marquee_start_px = None;
                state.marquee_current_px = None;
            }
        }
        FaceSelectTool::CoplanarFlood | FaceSelectTool::Component => {
            if mouse.just_pressed(MouseButton::Left) {
                let Some(seed) = pick_triangle(&cameras, &windows, &state) else {
                    return;
                };
                match state.tool {
                    FaceSelectTool::Component => {
                        state.select_component(seed);
                    }
                    _ => {
                        state.select_coplanar(seed);
                    }
                }
            }
        }
    }
}

/// 由光标位置反投影出拾取射线并命中三角形（RART 空间）。
fn pick_triangle(
    cameras: &Query<(&Camera, &GlobalTransform), With<Camera3d>>,
    windows: &Query<&Window, With<PrimaryWindow>>,
    state: &FacePainterState,
) -> Option<u32> {
    let window = windows.single().ok()?;
    let cursor = window.cursor_position()?;
    for (camera, transform) in cameras.iter() {
        // P3-UX 修复：绝不能从 SBS 未激活的另一只眼相机反投影（会错位半屏）。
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
        let origin = bevy_to_rart_vec3(ray.origin);
        let dir = bevy_to_rart_vec3(*ray.direction);
        let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
        if len < 1e-9 {
            continue;
        }
        let dir = [dir[0] / len, dir[1] / len, dir[2] / len];
        if let Some(ti) = state
            .topology
            .raycast(&state.vertices, &state.triangles, origin, dir)
        {
            return Some(ti);
        }
    }
    None
}

/// 选中面高亮 + marquee 矩形 gizmo 绘制。
pub fn face_selection_overlay_system(
    mut gizmos: Gizmos,
    state: Res<FacePainterState>,
    hud: Res<crate::ui::HudState>,
    windows: Query<&Window, With<PrimaryWindow>>,
    cameras: Query<(&Camera, &GlobalTransform), With<Camera3d>>,
    // [MEDIUM-5] 选区棱线只在 `selection_revision` 变化时重算：
    // `build_face_selection_edges` 每次都要建 HashMap + 双路排序，60–120 fps 下逐帧跑
    // 就是纯浪费（10k 面选区约 30k 条边）。缓存后每帧只有 O(1) 命中判断。
    mut cached: Local<Option<(u64, FaceSelectionEdges)>>,
) {
    // P3-UX：高亮不再被 `state.enabled` 门控！只要在 Baker 工作区且有选区，
    // 点任意 L1 分组按钮即立刻在 3D 里看到该组面的亮黄外轮廓。
    if !hud.is_baker() || state.selection.is_empty() {
        *cached = None;
        return;
    }

    // 外轮廓（只被 1 个选中面引用的边）与内部共享边（>= 2 个选中面）分开绘制：
    // 轮廓亮黄抬升 6.5 mm、内部暗青抬升 5.5 mm，始终压在 4.5 mm 的半透明填充之上。
    if cached.as_ref().map(|(rev, _)| *rev) != Some(state.selection_revision) {
        *cached = Some((
            state.selection_revision,
            build_face_selection_edges(
                &state.vertices,
                &state.triangles,
                &state.topology,
                &state.selection,
            ),
        ));
    }
    let Some((_, edges)) = cached.as_ref() else {
        return;
    };
    for e in &edges.interior {
        gizmos.line(
            rart_to_bevy_vec3(e.a),
            rart_to_bevy_vec3(e.b),
            FACE_SELECT_INTERIOR_COLOR,
        );
    }
    for e in &edges.boundary {
        gizmos.line(
            rart_to_bevy_vec3(e.a),
            rart_to_bevy_vec3(e.b),
            FACE_SELECT_BOUNDARY_COLOR,
        );
    }

    // marquee 矩形（屏幕坐标 → 世界：直接绘制在相机前方固定距离的平面上）
    if let (Some(a), Some(b)) = (state.marquee_start_px, state.marquee_current_px) {
        if let Some((camera, transform)) = cameras.iter().find(|(c, _)| c.is_active) {
            if let Some(rect) = camera.logical_viewport_rect() {
                let to_world = |p: [f32; 2]| -> Option<Vec3> {
                    camera
                        .viewport_to_world(transform, Vec2::new(p[0] + rect.min.x, p[1] + rect.min.y))
                        .ok()
                        .map(|r| r.origin + r.direction * 1.4)
                };
                if let (Some(w0), Some(w1)) = (to_world(a), to_world(b)) {
                    let d = w1 - w0;
                    let corners = [w0, w0 + Vec3::new(d.x, 0.0, 0.0), w1, w0 + Vec3::new(0.0, d.y, 0.0)];
                    for i in 0..4 {
                        gizmos.line(
                            corners[i],
                            corners[(i + 1) % 4],
                            Color::srgba(1.0, 0.85, 0.15, 0.9),
                        );
                    }
                }
            }
        }
    }
    let _ = windows;
}

/// 选中面**半透明面填充**网格同步（`FaceSelectionSurfaceOverlay`）。
///
/// 触发条件：`hud.workspace_mode == Baker && !selected.is_empty()`，并在
/// `selection_revision` 变化时重建 —— **不再**依赖 `painter.enabled`，因此点击 L1
/// 分组 / 智能筛选按钮后立刻就能在 3D 里看到选中面被青色半透明覆盖。
/// Renderer 模式或选区为空时销毁该实体。
pub fn sync_face_selection_mesh_system(
    mut commands: Commands,
    state: Res<FacePainterState>,
    hud: Res<crate::ui::HudState>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    existing: Query<(Entity, &Mesh3d, &MeshMaterial3d<StandardMaterial>), With<FaceSelectionSurfaceOverlay>>,
    mut last_rev: Local<Option<u64>>,
) {
    let should_show =
        hud.is_baker() && !state.selection.is_empty();
    let overlay_exists = !existing.is_empty();
    if !should_show {
        if overlay_exists {
            for (e, _, _) in &existing {
                commands.entity(e).despawn();
            }
        }
        // 下次重新进入 Baker 时即使选区没变也必须重建网格
        *last_rev = None;
        return;
    }
    if *last_rev == Some(state.selection_revision) && overlay_exists {
        return;
    }
    let geom = build_face_selection_surface_geometry(
        &state.vertices,
        &state.triangles,
        &state.topology,
        &state.selection,
        FACE_SELECT_SURFACE_OFFSET_M,
    );
    if geom.is_empty() {
        for (e, _, _) in &existing {
            commands.entity(e).despawn();
        }
        *last_rev = Some(state.selection_revision);
        return;
    }
    let mut mesh = Mesh::new(
        bevy::mesh::PrimitiveTopology::TriangleList,
        bevy::asset::RenderAssetUsages::MAIN_WORLD | bevy::asset::RenderAssetUsages::RENDER_WORLD,
    );
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, geom.positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, geom.normals);
    mesh.insert_indices(bevy::mesh::Indices::U32(geom.indices));
    if let Some((_, mesh_handle, mat_handle)) = existing.iter().next() {
        let _ = meshes.insert(&mesh_handle.0, mesh);
        let _ = materials.insert(&mat_handle.0, face_selection_fill_material());
    } else {
        commands.spawn((
            Name::new("FaceSelectionSurfaceOverlay"),
            FaceSelectionSurfaceOverlay,
            Mesh3d(meshes.add(mesh)),
            MeshMaterial3d(materials.add(face_selection_fill_material())),
        ));
    }
    *last_rev = Some(state.selection_revision);
}

/// 选中面填充材质：无光照、半透明混合、双面渲染（背面也可见，绕序不敏感）。
fn face_selection_fill_material() -> StandardMaterial {
    StandardMaterial {
        base_color: Color::srgba(
            FACE_SELECT_FILL_COLOR[0],
            FACE_SELECT_FILL_COLOR[1],
            FACE_SELECT_FILL_COLOR[2],
            FACE_SELECT_FILL_COLOR[3],
        ),
        unlit: true,
        alpha_mode: AlphaMode::Blend,
        double_sided: true,
        cull_mode: None,
        ..default()
    }
}

/// 声学伪彩 QC 视图网格同步（`qc_view` 打开时显示，关闭时移除）。
#[allow(clippy::too_many_arguments)]
pub fn sync_face_qc_view_system(
    mut commands: Commands,
    mut state: ResMut<FacePainterState>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    existing: Query<(Entity, &Mesh3d, &MeshMaterial3d<StandardMaterial>), With<FaceQcOverlay>>,
    time: Res<Time>,
) {
    if !state.qc_view {
        for (e, _, _) in &existing {
            commands.entity(e).despawn();
        }
        return;
    }
    // 洋红未分配面闪烁：每 0.42 s 翻转一次亮度（只在 QC 视图开启时重建，代价可忽略）
    let phase = ((time.elapsed_secs() / 0.42) as u32) & 1;
    let blink = if phase == 0 { 1.0 } else { 0.62 };
    // 仅在几何/材质变更（或闪烁相位翻转）时重建顶点色，避免每帧重建大网格
    let blink_changed = state.qc_blink_phase != phase;
    state.qc_blink_phase = phase;
    if !state.qc_dirty && !blink_changed && !existing.is_empty() {
        return;
    }
    if state.tri_count() == 0 || state.vertices.is_empty() {
        return;
    }
    // 逐三角形展平（每面 3 独立顶点，便于逐面着色）
    let colors = state.qc_colors();
    let mut positions: Vec<[f32; 3]> = Vec::with_capacity(state.tri_count() * 3);
    let mut vertex_colors: Vec<[f32; 4]> = Vec::with_capacity(state.tri_count() * 3);
    for (ti, t) in state.triangles.iter().enumerate() {
        let c = colors.get(ti).copied().unwrap_or(UNASSIGNED_MAGENTA);
        // 未分配面（洋红）随闪烁相位起伏，已分配面恒定为伪彩色
        let c = if c == UNASSIGNED_MAGENTA {
            [c[0] * blink, c[1] * blink, c[2] * blink]
        } else {
            c
        };
        // 沿「朝向房间 bbox 中心」的方向抬升 2.5 mm：伪彩热力图与房间壳体永不共面 Z-fighting
        let centroid = state
            .topology
            .centroids
            .get(ti)
            .copied()
            .unwrap_or([0.0; 3]);
        let n = state
            .topology
            .normals
            .get(ti)
            .copied()
            .unwrap_or([0.0, 0.0, 1.0]);
        let bbox_center = [
            0.5 * (state.topology.bbox_min[0] + state.topology.bbox_max[0]),
            0.5 * (state.topology.bbox_min[1] + state.topology.bbox_max[1]),
            0.5 * (state.topology.bbox_min[2] + state.topology.bbox_max[2]),
        ];
        let to_center = [
            bbox_center[0] - centroid[0],
            bbox_center[1] - centroid[1],
            bbox_center[2] - centroid[2],
        ];
        let facing = n[0] * to_center[0] + n[1] * to_center[1] + n[2] * to_center[2];
        let sign = if facing >= 0.0 { 1.0 } else { -1.0 };
        let offset = [
            n[0] * QC_OVERLAY_OFFSET_M * sign,
            n[1] * QC_OVERLAY_OFFSET_M * sign,
            n[2] * QC_OVERLAY_OFFSET_M * sign,
        ];
        for k in 0..3 {
            let Some(p) = state.vertices.get(t[k]) else {
                positions.push([0.0; 3]);
                vertex_colors.push([c[0], c[1], c[2], 1.0]);
                continue;
            };
            let b = rart_to_bevy_vec3([
                p[0] + offset[0],
                p[1] + offset[1],
                p[2] + offset[2],
            ]);
            positions.push([b.x, b.y, b.z]);
            vertex_colors.push([c[0], c[1], c[2], 1.0]);
        }
    }
    let mut mesh = Mesh::new(
        bevy::mesh::PrimitiveTopology::TriangleList,
        bevy::asset::RenderAssetUsages::MAIN_WORLD | bevy::asset::RenderAssetUsages::RENDER_WORLD,
    );
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, vertex_colors);
    mesh.insert_indices(bevy::mesh::Indices::U32((0..(state.tri_count() * 3) as u32).collect()));

    if let Some((_, mesh_handle, _)) = existing.iter().next() {
        let _ = meshes.insert(&mesh_handle.0, mesh);
    } else {
        let mesh_handle = meshes.add(mesh);
        let mat = materials.add(StandardMaterial {
            base_color: Color::WHITE,
            unlit: true,
            cull_mode: None,
            alpha_mode: AlphaMode::Opaque,
            emissive: LinearRgba::rgb(0.42, 0.02, 0.38),
            ..default()
        });
        commands.spawn((
            Name::new("FaceQcOverlay"),
            FaceQcOverlay,
            Mesh3d(mesh_handle),
            MeshMaterial3d(mat),
        ));
    }
    state.qc_dirty = false;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 生成 `n×n` 四边形网格（`2n²` 三角形，取 `n = 72` → 10,368 面 ≥ Gate 1 的 10k 门槛）。
    fn grid_mesh(n: usize) -> (Vec<[f64; 3]>, Vec<[usize; 3]>) {
        let mut verts = Vec::with_capacity((n + 1) * (n + 1));
        for j in 0..=n {
            for i in 0..=n {
                verts.push([i as f64 * 0.1, j as f64 * 0.1, 0.0]);
            }
        }
        let mut tris = Vec::with_capacity(n * n * 2);
        let idx = |i: usize, j: usize| j * (n + 1) + i;
        for j in 0..n {
            for i in 0..n {
                tris.push([idx(i, j), idx(i + 1, j), idx(i + 1, j + 1)]);
                tris.push([idx(i, j), idx(i + 1, j + 1), idx(i, j + 1)]);
            }
        }
        (verts, tris)
    }

    fn test_projector(n: usize) -> ScreenProjector {
        // 网络范围：RART x,y ∈ [0, 0.1n]，z = 0
        // `ScreenProjector::project` 内部先做 RART→Bevy：bevy = (-y_rart, z_rart, -x_rart)
        // 令屏幕 X ← bevy.x（-y_rart ∈ [-0.1n, 0] → NDC [-1, 1]：ndc = 2*bx/(0.1n) + 1）
        // 屏幕 Y ← bevy.y = z_rart = 0 → NDC 恒 0
        let span = (n as f32 * 0.1).max(1e-6);
        let sx = 2.0 / span;
        let matrix = [
            [sx, 0.0, 0.0, 1.0], // screen x ← bevy.x，并平移到 NDC [-1, 1]
            [0.0, 1.0, 0.0, 0.0], // screen y ← bevy.y（本测试恒为 0）
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        ScreenProjector {
            matrix,
            width: 1024.0,
            height: 1024.0,
        }
    }

    #[test]
    fn preset_library_covers_six_bands_and_lookup_by_name() {
        assert_eq!(AcousticPreset::ALL.len(), 9);
        for p in AcousticPreset::ALL {
            let alpha = p.alpha();
            let scat = p.scattering();
            assert_eq!(alpha.len(), 6);
            assert_eq!(scat.len(), 6);
            for a in alpha {
                assert!((0.0..=1.0).contains(&a), "{:?} α 越界: {a}", p.id());
            }
            for s in scat {
                assert!((0.0..=1.0).contains(&s), "{:?} s 越界: {s}", p.id());
            }
            // 查名回环
            assert_eq!(AcousticPreset::from_name(p.id()), Some(p));
            assert!(p.label(true).len() > 1);
            assert!(p.label(false).len() > 1);
        }
        // 关键词匹配
        assert_eq!(
            AcousticPreset::from_name("mineral wool 50mm"),
            Some(AcousticPreset::MineralWool)
        );
        assert_eq!(AcousticPreset::from_name("oak slats"), Some(AcousticPreset::WoodSlats));
        assert_eq!(AcousticPreset::from_name("unknown"), None);
        let m = FaceMaterial::from_preset(AcousticPreset::Carpet);
        assert!((m.alpha_1k() - 0.69).abs() < 1e-6);
        let sab = m.absorption_sabins(10.0);
        assert!((sab[3] - 6.9).abs() < 1e-5);
        // 越界裁剪
        let mut clamped = FaceMaterial::new("x", [2.0, -1.0, 0.5, 0.5, 0.5, 0.5], [0.0; 6]);
        clamped.alpha[0] = 5.0;
        clamped.clamp();
        assert!((clamped.alpha[0] - 1.0).abs() < 1e-6);
        assert!((m.absorption_sabins(0.0)[0]).abs() < 1e-12);
        assert_eq!(preset_index(AcousticPreset::Concrete), 0);
        assert_eq!(preset_from_index(0), Some(AcousticPreset::Concrete));
        assert_eq!(preset_from_index(99), None);
        assert_eq!(preset_color("Carpet"), AcousticPreset::Carpet.color());
    }

    #[test]
    fn topology_builds_adjacency_components_and_normals_on_grid() {
        let (verts, tris) = grid_mesh(8);
        let topo = MeshSelectionTopology::build(&verts, &tris);
        assert_eq!(topo.tri_count, 128);
        assert_eq!(topo.component_count, 1, "平面网格应为一个连通分量");
        assert!((topo.total_area_m2 - 0.64).abs() < 1e-9, "{}", topo.total_area_m2);
        for n in &topo.normals {
            assert!((n[2] - 1.0).abs() < 1e-9, "平面法向应为 +Z: {n:?}");
        }
        assert!(topo.adjacency.iter().all(|a| !a.is_empty()));
        // 连通分量 = 全体
        assert_eq!(topo.connected_component(0).len(), 128);
        // 共面 BFS 在平面上应等于全体
        assert_eq!(topo.coplanar_bfs(0, 10.0, None).len(), 128);
        // 极小阈值下仍因零二面角而连通
        assert_eq!(topo.coplanar_bfs(0, 0.5, None).len(), 128);
        // 法向分类：平面为 +Z → Floor
        assert_eq!(topo.select_by_normal_class(SurfaceNormalClass::Floor).len(), 128);
        assert!(topo.select_by_normal_class(SurfaceNormalClass::Wall).is_empty());
        // 未分配筛选
        let slots = vec![None; 128];
        assert_eq!(topo.select_unassigned(&slots).len(), 128);
        // 射线拾取命中平面
        let hit = topo.raycast(&verts, &tris, [0.4, 0.4, 1.0], [0.0, 0.0, -1.0]);
        assert!(hit.is_some());
        assert!(topo.summary(true).contains("面"));
    }

    #[test]
    fn coplanar_bfs_respects_dihedral_threshold_and_material_gate() {
        // 两个 90° 折角平面
        let verts = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
        ];
        let tris = vec![[0, 1, 2], [0, 2, 3], [3, 2, 5], [3, 5, 4]];
        let topo = MeshSelectionTopology::build(&verts, &tris);
        // 10° 阈值：不能跨越 90° 折边
        let l2 = topo.coplanar_bfs(0, 10.0, None);
        assert_eq!(l2, vec![0, 1], "10° 应只覆盖同一平面: {l2:?}");
        // 120° 阈值：可越过（90° < 120°），但受种子法向整体偏差限制 → 仍只在本平面
        let l2_wide = topo.coplanar_bfs(0, 120.0, None);
        assert!(l2_wide.len() >= 2);

        // 同视觉材质门控
        let mats = vec![Some(0), Some(1), Some(1), Some(2)];
        let topo2 = MeshSelectionTopology::build_with_materials(&verts, &tris, &mats);
        let l2_mat = topo2.coplanar_bfs(0, 10.0, Some(&[0]));
        assert_eq!(l2_mat, vec![0], "材质门控应排除相邻平面: {l2_mat:?}");
        assert_eq!(topo2.material_of_tri[1], Some(1));
    }

    #[test]
    fn tiny_face_material_inheritance_and_normal_classes() {
        // 大面 + 共享一条边的微小面（面积 < 0.01 m²）
        let verts = vec![
            [0.0, 0.0, 0.0], // 0
            [2.0, 0.0, 0.0], // 1
            [0.0, 2.0, 0.0], // 2
            [0.0, 0.0, 0.005], // 3 —— 与边 (0,1) 构成 5 mm 高微小面
        ];
        let tris = vec![[0, 1, 2], [0, 1, 3]];
        let topo = MeshSelectionTopology::build(&verts, &tris);
        assert!(topo.areas[1] < 0.01, "第 2 面应为微小面: {}", topo.areas[1]);
        assert_eq!(topo.adjacency[1], vec![0], "微小面应与大面共享边");
        let mut mats = vec![Some(1), None];
        let n = topo.inherit_tiny_face_materials(&mut mats, 0.01);
        assert_eq!(n, 1);
        assert_eq!(mats[1], Some(1), "微小面应继承邻居材质");

        // 法向分类：天花板（法向 -Z）与墙面（|nz| < 0.35）
        let v2 = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let t2 = vec![[0, 1, 2], [3, 4, 5]];
        let topo2 = MeshSelectionTopology::build(&v2, &t2);
        // [0,1,2] 法向 +Z → ceiling 分类需 -Z，先翻转
        assert!(topo2.normals[0][2] > 0.9);
        assert!(topo2.select_by_normal_class(SurfaceNormalClass::Ceiling).is_empty());
        assert!(!topo2.select_by_normal_class(SurfaceNormalClass::Floor).is_empty());
        assert!(SurfaceNormalClass::Wall.matches(0.1));
        assert!(!SurfaceNormalClass::Wall.matches(0.9));
        assert!(SurfaceNormalClass::Ceiling.matches(-0.9));
        assert!(SurfaceNormalClass::Floor.label(true).contains("地面"));
        assert!(SurfaceNormalClass::Ceiling.label(false).contains("Ceilings"));
    }

    /// 11 回归：微小面投票只统计**本面本次**邻居的票（有效前缀）。
    ///
    /// 旧实现复用 8 槽数组却按全数组计票：先处理「有 3 个 A 邻居的微小面」后，
    /// 紧跟着的「只有 1 个 B 邻居的微小面」会读到残留的 A 票，被以 2:1 改判给 A。
    #[test]
    fn tiny_face_votes_use_only_current_neighbour_prefix() {
        let verts = vec![
            [0.0, 0.0, 0.0],   // 0 ┐
            [0.1, 0.0, 0.0],   // 1 ├ 面 0（面积 5e-3 m²，微小面），三边各有邻居
            [0.0, 0.1, 0.0],   // 2 ┘
            [0.0, -0.2, 0.0],  // 3 → 面 1（A）
            [0.3, 0.3, 0.0],   // 4 → 面 2（A）
            [-0.3, 0.3, 0.0],  // 5 → 面 3（A）
            [10.0, 0.0, 0.0],  // 6 ┐
            [10.1, 0.0, 0.0],  // 7 ├ 面 4（大面，B）与面 5（微小面）共享边 (6,7)
            [10.0, 0.2, 0.0],  // 8 ┘
            [10.0, 0.01, 0.0], // 9 → 面 5（面积 5e-4 m²，只有一个邻居）
        ];
        let tris = vec![
            [0usize, 1, 2], // 面 0：微小面，3 个邻居
            [0, 1, 3],      // 面 1：A
            [1, 2, 4],      // 面 2：A
            [2, 0, 5],      // 面 3：A
            [6, 7, 8],      // 面 4：大面，B
            [6, 7, 9],      // 面 5：微小面，只有 1 个邻居
        ];
        let topo = MeshSelectionTopology::build(&verts, &tris);
        assert!(topo.areas[0] < 0.01, "面 0 应为微小面: {}", topo.areas[0]);
        assert!(topo.areas[5] < 0.01, "面 5 应为微小面: {}", topo.areas[5]);
        assert_eq!(topo.adjacency[0], vec![1, 2, 3], "面 0 应有三个 A 邻居");
        assert_eq!(topo.adjacency[5], vec![4], "面 5 只有一个邻居");

        const A: usize = 1;
        const B: usize = 2;
        let mut mats = vec![None, Some(A), Some(A), Some(A), Some(B), None];
        let changed = topo.inherit_tiny_face_materials(&mut mats, 0.01);
        assert_eq!(changed, 2);
        assert_eq!(mats[0], Some(A), "三个 A 邻居 → 继承 A");
        assert_eq!(
            mats[5],
            Some(B),
            "只有一个 B 邻居时必须继承 B，不能被上一面的残票 2:1 改写"
        );

        // 三角形下标置换（1 票的面排在 3 票的面之前）时同样按本次邻居计票，
        // 证明修复不是靠「遍历顺序碰巧正确」，也没有反向过修。
        let tris_perm = vec![
            [6usize, 7, 9], // 面 0：微小面，只有 1 个邻居（B）
            [6, 7, 8],      // 面 1：B
            [0, 1, 2],      // 面 2：微小面，3 个邻居
            [0, 1, 3],      // 面 3：A
            [1, 2, 4],      // 面 4：A
            [2, 0, 5],      // 面 5：A
        ];
        let topo_perm = MeshSelectionTopology::build(&verts, &tris_perm);
        assert_eq!(topo_perm.adjacency[0], vec![1]);
        assert_eq!(topo_perm.adjacency[2].len(), 3);
        let mut mats2 = vec![None, Some(B), None, Some(A), Some(A), Some(A)];
        let changed2 = topo_perm.inherit_tiny_face_materials(&mut mats2, 0.01);
        assert_eq!(changed2, 2);
        assert_eq!(mats2[0], Some(B), "单邻居微小面继承 B");
        assert_eq!(mats2[2], Some(A), "三邻居微小面继承 A");
    }

    #[test]
    fn screen_projection_circle_and_marquee_select_are_consistent() {
        let (verts, tris) = grid_mesh(10);
        let topo = MeshSelectionTopology::build(&verts, &tris);
        let proj = test_projector(10);
        // 全部形心都应可投影
        assert!(topo.centroids.iter().all(|c| proj.project(*c).is_some()));
        // 圆心位于屏幕中心、半径覆盖半屏 → 应选中可观的子集
        let sel = select_screen_circle(&topo, &proj, [512.0, 512.0], 200.0, None);
        assert!(!sel.is_empty(), "圆形笔刷应选中部分面");
        assert!(sel.len() < topo.tri_count, "半径 200px 不应覆盖全部 200 面");
        // 超大半径 → 全选
        let all = select_screen_circle(&topo, &proj, [512.0, 512.0], 9000.0, None);
        assert_eq!(all.len(), topo.tri_count);
        // 框选整屏 ≈ 全选
        let rect = select_screen_rect(&topo, &proj, [0.0, 0.0], [1024.0, 1024.0], None);
        assert_eq!(rect.len(), topo.tri_count);
        // 前向遮挡剔除可以让结果为空
        let none = select_screen_circle(&topo, &proj, [512.0, 512.0], 9000.0, Some(&|_| false));
        assert!(none.is_empty());
    }

    /// Gate 1：10k+ 三角形上 L2 + L3 + L4 全流程必须 < 16.6 ms。
    #[test]
    fn gate1_ten_thousand_triangles_l2_l3_l4_under_budget() {
        let (verts, tris) = grid_mesh(72);
        assert!(tris.len() >= 10_000, "基准网格必须 >= 10k 三角形: {}", tris.len());
        let t_build = std::time::Instant::now();
        let topo = MeshSelectionTopology::build(&verts, &tris);
        let build_ms = t_build.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(topo.tri_count, tris.len());

        let proj = test_projector(72);
        let t0 = std::time::Instant::now();
        let l2 = topo.coplanar_bfs(0, 10.0, None);
        let l2_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = std::time::Instant::now();
        let l3 = topo.connected_component(0);
        let l3_ms = t1.elapsed().as_secs_f64() * 1000.0;

        let t2 = std::time::Instant::now();
        let l4 = select_screen_circle(&topo, &proj, [512.0, 512.0], 220.0, None);
        let l4_ms = t2.elapsed().as_secs_f64() * 1000.0;

        let total = l2_ms + l3_ms + l4_ms;
        eprintln!(
            "[Gate1] tris={} build={build_ms:.2} ms | L2={l2_ms:.3} ms ({} 面) | L3={l3_ms:.3} ms ({} 面) | L4={l4_ms:.3} ms ({} 面) | 总 {total:.3} ms",
            topo.tri_count, l2.len(), l3.len(), l4.len()
        );
        assert_eq!(l2.len(), topo.tri_count, "平面应全共面");
        assert_eq!(l3.len(), topo.tri_count);
        assert!(!l4.is_empty());
        assert!(total < 16.6, "Gate 1 失败：L2+L3+L4 合计 {total:.3} ms 超 16.6 ms 预算");
        assert!(build_ms < 60.0, "拓扑构建 {build_ms:.2} ms 过慢（10k 面应 < 60 ms）");
    }

    #[test]
    fn undo_redo_restores_face_material_assignment() {
        let (verts, tris) = grid_mesh(4);
        let mut state = FacePainterState::default();
        state.load_mesh(verts, tris, &[], None);
        assert_eq!(state.tri_count(), 32);
        assert!(state.slots.iter().all(|s| s.is_none()));

        state.selection = vec![0, 1, 2, 3];
        let carpet = FaceMaterial::from_preset(AcousticPreset::Carpet);
        state.brush_material = carpet.clone();
        let n = state.assign_to_selection();
        assert_eq!(n, 4);
        assert!(state.slots[0..4].iter().all(|s| s.is_some()));
        for ti in 0..4 {
            assert_eq!(state.material_of_tri(ti), Some(&carpet));
        }
        assert_eq!(state.overrides().len(), 1);
        assert_eq!(state.overrides()[0].triangles.len(), 4);
        assert_eq!(state.overrides()[0].material, carpet);
        assert_eq!(state.palette.len(), 1, "同一材质值只登记一项");

        // 再赋一次别的材质
        state.selection = vec![10, 11];
        let wool = FaceMaterial::from_preset(AcousticPreset::MineralWool);
        state.brush_material = wool.clone();
        state.assign_to_selection();
        assert_eq!(state.overrides().len(), 2);
        assert_eq!(state.palette.len(), 2);

        // 撤销一步
        assert!(state.undo());
        assert_eq!(state.overrides().len(), 1);
        assert!(state.slots[10].is_none());
        assert_eq!(state.palette.len(), 1, "撤销后材质表与槽位保持一致");
        // 撤销到底
        assert!(state.undo());
        assert!(state.slots.iter().all(|s| s.is_none()));
        assert!(state.palette.is_empty());
        assert!(!state.undo(), "空栈撤销应返回 false");
        // 重做
        assert!(state.redo());
        for ti in 0..4 {
            assert_eq!(state.material_of_tri(ti), Some(&carpet));
        }
        assert!(state.redo());
        assert_eq!(state.material_of_tri(10), Some(&wool));
        assert!(!state.redo());

        // 应用覆写（工程载入路径）
        let overrides = state.overrides();
        let mut restored = FacePainterState::default();
        restored.load_mesh(state.vertices.clone(), state.triangles.clone(), &[], None);
        restored
            .apply_overrides(&overrides)
            .expect("工程覆写索引必须全部合法");
        assert_eq!(restored.slots, state.slots);
        assert_eq!(restored.palette, state.palette);
    }

    /// 02 回归：滑块细调后的**完整六带系数**必须按值保存与恢复（赋值 / 撤销 / 重做 /
    /// 工程往返 / 伪彩），同名不同值的两组材质不得被合并成一组预设。
    #[test]
    fn custom_six_band_values_survive_assign_undo_redo_and_project_roundtrip() {
        let (verts, tris) = grid_mesh(4);
        let mut state = FacePainterState::default();
        state.load_mesh(verts, tris, &[], None);

        // 同一预设名 `Carpet`，两组不同的 6 段系数（模拟滑块细调）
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
        let preset = FaceMaterial::from_preset(AcousticPreset::Carpet);
        assert_eq!(a.name, b.name, "两组材质同名");
        assert_ne!(a.alpha, b.alpha, "两组材质系数不同");
        assert_ne!(a.alpha, preset.alpha, "自定义值必须不同于预设");

        state.selection = vec![0, 1];
        state.brush_material = a.clone();
        assert_eq!(state.assign_to_selection(), 2);
        state.selection = vec![2, 3];
        state.brush_material = b.clone();
        assert_eq!(state.assign_to_selection(), 2);

        // 逐面取到的是细调值，不是预设值
        assert_eq!(state.material_of_tri(0), Some(&a));
        assert_eq!(state.material_of_tri(1), Some(&a));
        assert_eq!(state.material_of_tri(2), Some(&b));
        assert_eq!(state.palette.len(), 2, "同名异值必须各占一项");

        // 导出（工程持久化 / face_materials.json 共用同一 overrides()）
        let ov = state.overrides();
        assert_eq!(ov.len(), 2, "同名异值必须是两条独立覆写");
        assert!(ov.iter().all(|o| o.material.name == "Carpet"));
        assert_eq!(ov[0].triangles, vec![0, 1]);
        assert_eq!(ov[0].material, a);
        assert_eq!(ov[1].triangles, vec![2, 3]);
        assert_eq!(ov[1].material, b);

        // 伪彩 QC 用实际保存的 1 kHz α
        let qc = state.qc_colors();
        assert_eq!(qc[0], false_color_1k(a.alpha_1k()));
        assert_eq!(qc[2], false_color_1k(b.alpha_1k()));
        assert_ne!(qc[0], qc[2], "两组系数的伪彩必须不同");
        assert_ne!(
            qc[0],
            false_color_1k(preset.alpha_1k()),
            "伪彩不得退回预设系数"
        );

        // 撤销 / 重做保留数值
        assert!(state.undo());
        assert_eq!(state.overrides().len(), 1);
        assert_eq!(state.material_of_tri(0), Some(&a));
        assert!(state.material_of_tri(2).is_none());
        assert!(state.redo());
        assert_eq!(state.overrides().len(), 2);
        assert_eq!(state.material_of_tri(0), Some(&a));
        assert_eq!(state.material_of_tri(2), Some(&b));

        // 工程往返（与 rart_project.json 同一 serde 路径）
        let txt = serde_json::to_string(&state.overrides()).unwrap();
        let back: Vec<FaceMaterialOverride> = serde_json::from_str(&txt).unwrap();
        let mut restored = FacePainterState::default();
        restored.load_mesh(state.vertices.clone(), state.triangles.clone(), &[], None);
        assert_eq!(restored.apply_overrides(&back).unwrap(), 4);
        assert_eq!(restored.material_of_tri(0), Some(&a), "恢复不得按名称重建");
        assert_eq!(restored.material_of_tri(2), Some(&b));
        assert_eq!(restored.overrides(), back);
        assert_eq!(restored.qc_colors()[0], qc[0]);
    }

    /// M6 回归：Phase 2 工程的两个扩展字段是空数组 ⇒ **必须保留** `load_bundle` 播种的 L1 基础材质，
    /// 绝不能把整张网格的材质清空；同时越界三角形索引 / 空三角形列表 / 非法系数必须明确报错
    /// 而不是静默裁剪。（02 起材质按完整六带值恢复，因此「非法」判据从「名称不识别」改为
    /// 「系数非有限或名称为空」——校验目的不变：绝不静默贴错面或丢材质。）
    #[test]
    fn phase2_empty_overrides_preserve_l1_baseline_and_strict_validation() {
        let (verts, tris) = grid_mesh(4);
        let mut state = FacePainterState::default();
        state.load_mesh(verts.clone(), tris.clone(), &[], None);
        // 模拟 `load_bundle` 播种 L1 默认材质（例如 bundle 材质名命中 Carpet 预设）
        let carpet = FaceMaterial::from_preset(AcousticPreset::Carpet);
        let carpet_idx = state.intern_material(&carpet).expect("材质表可登记");
        for slot in state.slots.iter_mut().take(8) {
            *slot = Some(carpet_idx);
        }
        let baseline = state.slots.clone();

        // Phase 2 工程：空覆写 → 返回 0 且槽位不变（不清空）
        let applied = state
            .apply_overrides(&[])
            .expect("空覆写必须成功且不清空 L1 材质");
        assert_eq!(applied, 0);
        assert_eq!(state.slots, baseline, "Phase 2 空覆写不得清空 L1 基础材质");
        assert!(state.status.as_deref().unwrap_or("").contains("Phase 2"));

        // 越界索引 → 严格报错，且不改变任何槽位
        let bad = vec![FaceMaterialOverride {
            triangles: vec![0, 1, 99_999],
            material: FaceMaterial::from_preset(AcousticPreset::MineralWool),
        }];
        let err = state.apply_overrides(&bad).expect_err("越界索引必须报错");
        assert!(err.contains("99999") || err.contains("超出"), "{err}");
        assert_eq!(state.slots, baseline, "校验失败时不得部分应用覆写");

        // 自定义材质：02 起按完整系数恢复（不再要求名称命中预设），值必须原样保留
        let custom = FaceMaterial::new(
            "Custom Panel 60mm",
            [0.20, 0.35, 0.55, 0.70, 0.75, 0.80],
            [0.15, 0.20, 0.25, 0.30, 0.35, 0.40],
        );
        let custom_ov = vec![FaceMaterialOverride {
            triangles: vec![0, 1],
            material: custom.clone(),
        }];
        assert_eq!(state.apply_overrides(&custom_ov).expect("自定义材质应可恢复"), 2);
        assert_eq!(state.material_of_tri(0), Some(&custom));
        assert_eq!(state.material_of_tri(1), Some(&custom));

        // 非有限系数 / 空名称 → 严格报错（否则会静默写成 NaN / 无名材质）
        let nan = vec![FaceMaterialOverride {
            triangles: vec![0],
            material: FaceMaterial {
                name: "Broken".into(),
                alpha: [f32::NAN; 6],
                scattering: [0.1; 6],
            },
        }];
        assert!(state.apply_overrides(&nan).is_err());
        let nameless = vec![FaceMaterialOverride {
            triangles: vec![0],
            material: FaceMaterial::new("  ", [0.2; 6], [0.1; 6]),
        }];
        assert!(state.apply_overrides(&nameless).is_err());
        // 空三角形列表 → 严格报错
        let empty_tris = vec![FaceMaterialOverride {
            triangles: Vec::new(),
            material: FaceMaterial::from_preset(AcousticPreset::Carpet),
        }];
        assert!(state.apply_overrides(&empty_tris).is_err());

        // 合法覆写 → 清空后按覆写重建
        let good = vec![FaceMaterialOverride {
            triangles: vec![0, 3, 5],
            material: FaceMaterial::from_preset(AcousticPreset::MineralWool),
        }];
        let applied = state.apply_overrides(&good).expect("合法覆写应成功");
        assert_eq!(applied, 3);
        assert_eq!(
            state.material_of_tri(0),
            Some(&FaceMaterial::from_preset(AcousticPreset::MineralWool))
        );
        assert_eq!(state.slots[1], None, "非覆写面应为未分配");
        assert!(state.qc_dirty);

        // 02：预检失败必须**先报错、后不改变任何数据**（槽位与材质表都保持原样）
        let before_slots = state.slots.clone();
        let before_palette = state.palette.clone();

        // 越界系数（不在 0..=1）→ 报错，不静默夹紧
        let out_of_range = vec![FaceMaterialOverride {
            triangles: vec![0],
            material: FaceMaterial {
                name: "Hot".into(),
                alpha: [1.5; 6],
                scattering: [0.1; 6],
            },
        }];
        let err = state
            .apply_overrides(&out_of_range)
            .expect_err("系数越界必须报错");
        assert!(err.contains("0..=1"), "{err}");
        assert_eq!(state.slots, before_slots, "参数错误不得改动槽位");
        assert_eq!(state.palette, before_palette, "参数错误不得改动材质表");

        // 同一面重复赋值（跨覆写组）→ 报错
        let dup_tri = vec![
            FaceMaterialOverride {
                triangles: vec![0, 1],
                material: FaceMaterial::from_preset(AcousticPreset::Carpet),
            },
            FaceMaterialOverride {
                triangles: vec![1, 2],
                material: FaceMaterial::from_preset(AcousticPreset::Glass),
            },
        ];
        let err = state
            .apply_overrides(&dup_tri)
            .expect_err("同一面重复赋值必须报错");
        assert!(err.contains("重复"), "{err}");
        assert_eq!(state.slots, before_slots, "重复赋值失败不得改动槽位");
        assert_eq!(state.palette, before_palette, "重复赋值失败不得改动材质表");

        // 材质种类超过 256 项（`u8` 槽位上限）→ 报错
        let many: Vec<FaceMaterialOverride> = (0..257u32)
            .map(|i| FaceMaterialOverride {
                triangles: vec![i % 32],
                material: FaceMaterial::new(format!("mat_{i}"), [0.5; 6], [0.5; 6]),
            })
            .collect();
        let err = state
            .apply_overrides(&many)
            .expect_err("材质种类超过 256 必须报错");
        assert!(err.contains("256"), "{err}");
        assert_eq!(state.slots, before_slots, "材质超限失败不得改动槽位");
        assert_eq!(state.palette, before_palette, "材质超限失败不得改动材质表");
    }

    /// 变更前校验入口（启动流程 / GUI 装载工程时先调用）：只读，且与 `apply_overrides`
    /// 共用同一套判据 —— 通过与否完全等价，校验本身绝不写槽位或材质表。
    #[test]
    fn validate_overrides_is_a_read_only_gate_for_apply() {
        let (verts, tris) = grid_mesh(2); // 8 个面
        let mut state = FacePainterState::default();
        state.load_mesh(verts, tris, &[], None);
        let good = vec![FaceMaterialOverride {
            triangles: vec![0, 7],
            material: FaceMaterial::from_preset(AcousticPreset::Carpet),
        }];
        assert_eq!(state.validate_overrides(&good).expect("合法覆写应通过校验"), 2);
        assert!(state.slots.iter().all(|s| s.is_none()), "校验不得写入槽位");
        assert!(state.palette.is_empty(), "校验不得登记材质");
        // 与真正应用的结论一致
        assert_eq!(state.apply_overrides(&good).expect("应用同一批覆写"), 2);

        // 越界索引：校验失败，且 `apply_overrides` 同样失败
        let mut small = FacePainterState::default();
        let (v2, t2) = grid_mesh(2);
        small.load_mesh(v2, t2, &[], None);
        let stale = vec![FaceMaterialOverride {
            triangles: vec![0, 8],
            material: FaceMaterial::from_preset(AcousticPreset::MineralWool),
        }];
        assert!(small.validate_overrides(&stale).is_err());
        assert!(small.apply_overrides(&stale).is_err());

        // 同一批数据在更大的网格（18 面）上合法 —— 判定确实基于当前网格面数
        let mut bigger = FacePainterState::default();
        let (v3, t3) = grid_mesh(3);
        bigger.load_mesh(v3, t3, &[], None);
        assert_eq!(bigger.validate_overrides(&stale).expect("更大网格上应合法"), 2);
    }

    #[test]
    fn smart_filters_select_unassigned_and_inherit_tiny_faces() {
        let (verts, tris) = grid_mesh(4);
        let mut state = FacePainterState::default();
        state.load_mesh(verts, tris, &[], None);
        state.selection = vec![0, 1];
        state.brush_material = FaceMaterial::from_preset(AcousticPreset::Carpet);
        state.assign_to_selection();
        let n = state.select_unassigned();
        assert_eq!(n, 30);
        // 法向分类：全部 +Z → Floor
        let f = state.select_class(SurfaceNormalClass::Floor);
        assert_eq!(f, 32);
        assert!(state.selection_area_m2() > 0.0);
        // 微小面继承（阈值放大到把普通面也纳入选举）
        // 网格每面 0.005 m²；把阈值收紧到 0.001 m² 后不应有任何面被继承
        state.tiny_area_m2 = 0.001;
        let inherited = state.inherit_tiny();
        assert_eq!(inherited, 0, "已分配材质的面不应被覆盖");
        assert_eq!(state.tiny_area_m2, 0.001);
        let qc = state.qc_colors();
        assert_eq!(qc.len(), 32);
        assert_eq!(qc[0], false_color_1k(FaceMaterial::from_preset(AcousticPreset::Carpet).alpha_1k()));
        assert_eq!(qc[31], UNASSIGNED_MAGENTA);
    }

    #[test]
    fn false_color_ramp_is_monotonic_from_blue_to_orange() {
        let lo = false_color_1k(0.0);
        let mid = false_color_1k(0.5);
        let hi = false_color_1k(1.0);
        assert!(lo[2] > lo[0], "低吸声应为蓝色: {lo:?}");
        assert!(hi[0] > hi[2], "高吸声应为橙色: {hi:?}");
        assert!(mid[1] > lo[1], "中段绿色分量应升高: {mid:?}");
        assert_eq!(false_color_1k(-1.0), lo);
        assert_eq!(false_color_1k(2.0), hi);
        assert!(UNASSIGNED_MAGENTA[0] > 0.9 && UNASSIGNED_MAGENTA[2] > 0.8);
    }

    #[test]
    fn load_bundle_builds_topology_from_room_geometry() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("rooms/cr4_auditorium/auditorium.sabundle");
        let Ok(bundle) = rart_core::bundle::Bundle::read(&path) else {
            return; // 测试环境缺少房间产物时跳过（CI 与本地均可运行）
        };
        let mut state = FacePainterState::default();
        state.load_bundle(&bundle);
        assert_eq!(state.tri_count(), bundle.geometry.num_triangles());
        assert!(state.topology.component_count >= 1);
        assert!(state.topology.total_area_m2 > 1.0);
        assert_eq!(state.preflight.as_ref().unwrap().num_triangles, state.tri_count());
        assert!(state.qc_view == false);
        assert!(state.qc_colors().len() == state.tri_count());
    }

    // ─────────────────── P3-UX：3D 选中面高亮几何 ───────────────────

    /// `grid_mesh(1)` = 1 个四边形 = 2 个三角形（共享一条对角线），位于 `z = 0` 平面。
    fn unit_quad() -> (Vec<[f64; 3]>, Vec<[usize; 3]>) {
        (
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            vec![[0, 1, 2], [0, 2, 3]],
        )
    }

    #[test]
    fn selection_perimeter_and_interior_edges_split_on_shared_diagonal() {
        let (verts, tris) = unit_quad();
        let topo = MeshSelectionTopology::build(&verts, &tris);
        let edges = build_face_selection_edges(&verts, &tris, &topo, &[0, 1]);
        // 四边形外轮廓 4 条边只被 1 个选中三角形引用；对角线被 2 个共享 ⇒ 内部边
        assert_eq!(edges.boundary.len(), 4, "选区外轮廓应为 4 条边");
        assert_eq!(edges.interior.len(), 1, "共享对角线应为 1 条内部边");
        // 外轮廓抬升 6.5 mm、内部边抬升 5.5 mm（沿 +z 的朝内法向）
        for e in &edges.boundary {
            assert!((e.a[2] - FACE_SELECT_BOUNDARY_OFFSET_M).abs() < 1e-12);
            assert!((e.b[2] - FACE_SELECT_BOUNDARY_OFFSET_M).abs() < 1e-12);
            assert!(e.a.iter().all(|c| c.is_finite()) && e.b.iter().all(|c| c.is_finite()));
        }
        for e in &edges.interior {
            assert!((e.a[2] - FACE_SELECT_INTERIOR_OFFSET_M).abs() < 1e-12);
            assert!((e.b[2] - FACE_SELECT_INTERIOR_OFFSET_M).abs() < 1e-12);
        }
        // 只选 1 个三角形：3 条边全在轮廓上，没有内部边
        let single = build_face_selection_edges(&verts, &tris, &topo, &[0]);
        assert_eq!(single.boundary.len(), 3);
        assert_eq!(single.interior.len(), 0);
    }

    #[test]
    fn selection_surface_mesh_lifts_vertices_and_has_no_nan() {
        let (verts, tris) = unit_quad();
        let topo = MeshSelectionTopology::build(&verts, &tris);
        let geom = build_face_selection_surface_geometry(
            &verts,
            &tris,
            &topo,
            &[0, 1],
            FACE_SELECT_SURFACE_OFFSET_M,
        );
        assert_eq!(geom.tri_count, 2);
        assert_eq!(geom.positions.len(), 6); // flat-shaded：每面 3 个独立顶点
        assert_eq!(geom.indices.len(), 6);
        assert_eq!(geom.normals.len(), 6);
        for p in &geom.positions {
            assert!(p.iter().all(|c| c.is_finite()), "顶点不得含 NaN/inf");
            // RART +z 抬升 4.5 mm ⇒ Bevy +y 抬升 4.5 mm
            assert!((p[1] - FACE_SELECT_SURFACE_OFFSET_M as f32).abs() < 1e-6);
            assert!(p[0].abs() <= 1.0 + 1e-6 && p[2].abs() <= 1.0 + 1e-6);
        }
        for n in &geom.normals {
            assert!(n.iter().all(|c| c.is_finite()));
        }
        // 三层叠加严格有序：QC 热力图 < 选中填充 < 内部棱线 < 外轮廓
        assert!(QC_OVERLAY_OFFSET_M < FACE_SELECT_SURFACE_OFFSET_M);
        assert!(FACE_SELECT_SURFACE_OFFSET_M < FACE_SELECT_INTERIOR_OFFSET_M);
        assert!(FACE_SELECT_INTERIOR_OFFSET_M < FACE_SELECT_BOUNDARY_OFFSET_M);

        // 空选区 ⇒ 空几何（实体必须被销毁，不留幽灵网格）
        let empty = build_face_selection_surface_geometry(&verts, &tris, &topo, &[], 0.0045);
        assert!(empty.is_empty());
        assert!(empty.positions.is_empty());
    }

    #[test]
    fn selection_revision_tracks_every_selection_change() {
        let (verts, tris) = grid_mesh(2);
        let mut state = FacePainterState::default();
        state.load_mesh(verts, tris, &[], None);
        let after_load = state.selection_revision;

        state.select_coplanar(0);
        assert!(state.selection_revision > after_load, "select_coplanar 必须推进代数");
        let after_coplanar = state.selection_revision;
        state.select_component(0);
        assert!(state.selection_revision > after_coplanar);

        // L1 分组点击也必须推进代数（否则 3D 高亮不会刷新）
        state.set_groups(vec![FaceGroupStat {
            name: "Wall".into(),
            triangles: vec![0, 1],
            area_m2: 0.02,
        }]);
        let before_group = state.selection_revision;
        assert_eq!(state.select_group(0), 2);
        assert!(state.selection_revision > before_group);
        assert_eq!(state.selection, vec![0, 1]);

        // 清空：真正变化时自增；重复清空不再自增
        let before_clear = state.selection_revision;
        assert!(state.clear_selection());
        assert!(state.selection_revision > before_clear);
        assert!(state.selection.is_empty());
        let after_clear = state.selection_revision;
        assert!(!state.clear_selection());
        assert_eq!(state.selection_revision, after_clear);

        // 换网格必须清空旧选区
        state.select_class(SurfaceNormalClass::Floor);
        assert!(!state.selection.is_empty());
        let (v2, t2) = grid_mesh(2);
        state.load_mesh(v2, t2, &[], None);
        assert!(state.selection.is_empty());
    }

    #[test]
    fn prebuilt_mesh_handoff_clears_stale_selection_and_qc() {
        let (verts, tris) = grid_mesh(2);
        let mut state = FacePainterState::default();
        state.load_mesh(verts.clone(), tris.clone(), &[], None);
        state.select_coplanar(0);
        state.qc_view = true;
        let before = state.selection_revision;
        assert!(!state.selection.is_empty());

        let topo = MeshSelectionTopology::build(&verts, &tris);
        state.load_prebuilt_mesh(
            topo,
            verts,
            tris,
            vec![FaceGroupStat {
                name: "Floor".into(),
                triangles: vec![0],
                area_m2: 0.01,
            }],
            None,
        );
        assert!(state.selection.is_empty(), "换房间必须清空陈旧选区");
        assert!(!state.qc_view, "换房间必须关闭旧的伪彩 QC");
        assert_eq!(state.groups.len(), 1);
        assert!(state.selection_revision > before);
        assert_eq!(state.tri_count(), 8);
    }
}
