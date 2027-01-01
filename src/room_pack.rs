//! 声画解耦的房间资产包规范（`RoomPack v1`，`PLAN25 §4`）与 `.sabundle` 程序化网格回退生成器。
//!
//! - 标准房间包位于 `rooms/<room_id>/`，包含 `room_pack.json`、`acoustics.sabundle`、
//!   以及可选的 `visual.glb`（Blender 导出的 PBR 贴图与灯光模型）或 `visual.spz`（3DGS）。
//! - 若尚未提供 `visual.glb`，自动从 `acoustics.sabundle` 按材质分区生成带法向与建筑配色的 Bevy 网格，
//!   并用同一份几何构建 `Avian3D` 防穿墙碰撞体，确保任意新烘焙的 `.sabundle` 都能零配置直接进房漫游试听。

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use bevy::math::Vec3;
use rart_core::bundle::Bundle;
use rart_spatial::{Scene, Source};
use serde::{Deserialize, Serialize};

use crate::coords::{rart_facing_yaw_deg, rart_to_bevy_vec3_f32};
use crate::lighting::LightingSpec;
use crate::materials::ArchMaterialKind;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalizedName {
    pub zh: String,
    pub en: String,
}

impl Default for LocalizedName {
    fn default() -> Self {
        Self {
            zh: "未命名房间".into(),
            en: "Untitled Room".into(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpawnSpec {
    /// 初始站立脚底/基准位置（RART 右手 Z-up，米）。
    pub pos_rart: [f64; 3],
    /// 初始水平朝向（度，绕 RART `+Z` 左转；`0°` = `+X`，`180°` = `-X`）。
    pub yaw_deg: f64,
}

impl Default for SpawnSpec {
    fn default() -> Self {
        Self {
            pos_rart: [2.0, 0.0, 0.0],
            yaw_deg: 180.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SeatSpec {
    pub id: String,
    pub label: String,
    #[serde(default)]
    pub label_en: Option<String>,
    /// 座位基准位置（RART Z-up，米，地面高度处；坐下后眼高 = `z + eye_height_seated_m`）。
    pub pos_rart: [f64; 3],
    /// 落座后面向舞台的偏航角（度，RART `+Z`）。
    pub facing_yaw_deg: f64,
}

impl SeatSpec {
    /// 返回与当前界面语言对应的座位名称（英文模式下优先使用 `label_en`）。
    pub fn display_label(&self, is_zh: bool) -> &str {
        if is_zh {
            &self.label
        } else {
            self.label_en.as_deref().unwrap_or(&self.label)
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceSpec {
    pub id: String,
    pub label: String,
    pub pos_rart: [f64; 3],
    #[serde(default = "default_aim")]
    pub aim_rart: [f64; 3],
    #[serde(default = "default_directivity")]
    pub directivity: String,
    #[serde(default)]
    pub gain_db: f64,
    #[serde(default)]
    pub audio_file: Option<String>,
}

fn default_aim() -> [f64; 3] {
    [1.0, 0.0, 0.0]
}

fn default_directivity() -> String {
    "omni".into()
}

fn default_schema_version() -> u32 {
    1
}

fn default_eye_standing() -> f64 {
    1.65
}

fn default_eye_seated() -> f64 {
    1.15
}

/// 房间资产包元数据（`room_pack.json`）。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoomPack {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    pub id: String,
    #[serde(default)]
    pub name: LocalizedName,
    pub acoustics_bundle: String,
    #[serde(default)]
    pub visual_glb: Option<String>,
    #[serde(default)]
    pub visual_gsplat: Option<String>,
    #[serde(default)]
    pub visual_to_acoustic_offset_m: [f64; 3],
    #[serde(default)]
    pub visual_yaw_offset_deg: f64,
    #[serde(default)]
    pub default_spawn: SpawnSpec,
    #[serde(default = "default_eye_standing")]
    pub eye_height_standing_m: f64,
    #[serde(default = "default_eye_seated")]
    pub eye_height_seated_m: f64,
    #[serde(default)]
    pub seats: Vec<SeatSpec>,
    #[serde(default)]
    pub default_sources: Vec<SourceSpec>,
    #[serde(default)]
    pub lighting: LightingSpec,
}

impl RoomPack {
    pub fn from_json_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let p = path.as_ref();
        let txt = std::fs::read_to_string(p)
            .map_err(|e| format!("读取房间包配置 {} 失败: {e}", p.display()))?;
        serde_json::from_str(&txt)
            .map_err(|e| format!("解析房间包配置 {} 失败: {e}", p.display()))
    }

    /// 将相对路径按 `base_dir` 解析为绝对/可用路径。
    pub fn resolve_path(base_dir: &Path, raw: &str) -> PathBuf {
        let p = PathBuf::from(raw);
        if p.is_absolute() {
            p
        } else {
            base_dir.join(p)
        }
    }

    /// 构造初始 `rart_spatial::Scene`（若配置了听音座位则与 `PlayerState` 一致，默认坐于 MP1 坐姿眼高处）。
    pub fn initial_scene(&self) -> Scene {
        let listener = if let Some(s0) = self.seats.first() {
            [
                s0.pos_rart[0],
                s0.pos_rart[1],
                s0.pos_rart[2] + self.eye_height_seated_m,
            ]
        } else {
            [
                self.default_spawn.pos_rart[0],
                self.default_spawn.pos_rart[1],
                self.default_spawn.pos_rart[2] + self.eye_height_standing_m,
            ]
        };
        let sources: Vec<Source> = self
            .default_sources
            .iter()
            .map(|s| Source {
                name: s.label.clone(),
                pos: s.pos_rart,
                gain_db: s.gain_db,
            })
            .collect();
        Scene { listener, sources }
    }
}

/// 加载完毕的房间运行时资产包。
pub struct LoadedRoom {
    pub pack: RoomPack,
    pub base_dir: PathBuf,
    pub bundle_path: PathBuf,
    pub visual_glb_path: Option<PathBuf>,
    pub bundle: Arc<Bundle>,
}

impl LoadedRoom {
    /// 从 `room_pack.json`（或房间目录）加载完整房间包。
    pub fn load_pack(path: impl AsRef<Path>) -> Result<Self, String> {
        let p = path.as_ref();
        let json_path = if p.is_dir() {
            p.join("room_pack.json")
        } else {
            p.to_path_buf()
        };
        let base_dir = json_path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."));
        let pack = RoomPack::from_json_file(&json_path)?;
        let bundle_path = RoomPack::resolve_path(&base_dir, &pack.acoustics_bundle);
        let bundle = Bundle::read(&bundle_path)
            .map_err(|e| format!("加载声学产物 {} 失败: {e}", bundle_path.display()))?;
        let visual_glb_path = pack
            .visual_glb
            .as_deref()
            .map(|rel| RoomPack::resolve_path(&base_dir, rel))
            .filter(|p| p.exists());

        Ok(Self {
            pack,
            base_dir,
            bundle_path,
            visual_glb_path,
            bundle: Arc::new(bundle),
        })
    }

    /// 零配置直开：仅给一个 `.sabundle` 路径（及可选 `scene.json`），自动合成房间包。
    pub fn from_standalone_bundle(
        bundle_path: impl AsRef<Path>,
        scene_path: Option<&Path>,
    ) -> Result<Self, String> {
        let bp = bundle_path.as_ref().to_path_buf();
        let bundle = Bundle::read(&bp)
            .map_err(|e| format!("加载声学产物 {} 失败: {e}", bp.display()))?;
        let (lo, hi) = bundle_bbox_rart(&bundle);
        let center = [
            0.5 * (lo[0] + hi[0]),
            0.5 * (lo[1] + hi[1]),
            lo[2],
        ];
        let scene = if let Some(sp) = scene_path {
            let txt = std::fs::read_to_string(sp)
                .map_err(|e| format!("读取场景文件 {} 失败: {e}", sp.display()))?;
            serde_json::from_str::<Scene>(&txt)
                .map_err(|e| format!("解析场景文件 {} 失败: {e}", sp.display()))?
        } else {
            let src_pos = [
                lo[0] + 0.25 * (hi[0] - lo[0]),
                center[1],
                lo[2] + (1.4f64).min(0.6 * (hi[2] - lo[2])),
            ];
            let dst_pos = [
                lo[0] + 0.70 * (hi[0] - lo[0]),
                center[1],
                lo[2] + (1.5f64).min(0.6 * (hi[2] - lo[2])),
            ];
            Scene {
                listener: dst_pos,
                sources: vec![Source {
                    name: "source_0".into(),
                    pos: src_pos,
                    gain_db: 0.0,
                }],
            }
        };

        let first_src = scene.sources.first().map(|s| s.pos).unwrap_or(center);
        let spawn_floor_z = lo[2];
        let spawn_pos = [scene.listener[0], scene.listener[1], spawn_floor_z];
        let yaw_deg = rart_facing_yaw_deg(spawn_pos, first_src);
        let name_str = bp
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("room")
            .to_string();

        let pack = RoomPack {
            schema_version: 1,
            id: name_str.clone(),
            name: LocalizedName {
                zh: name_str.clone(),
                en: name_str,
            },
            acoustics_bundle: bp.to_string_lossy().into_owned(),
            visual_glb: None,
            visual_gsplat: None,
            visual_to_acoustic_offset_m: [0.0; 3],
            visual_yaw_offset_deg: 0.0,
            default_spawn: SpawnSpec {
                pos_rart: spawn_pos,
                yaw_deg,
            },
            eye_height_standing_m: 1.65,
            eye_height_seated_m: 1.15,
            seats: vec![SeatSpec {
                id: "seat_default".into(),
                label: "参考听音位 (MP1)".into(),
                label_en: Some("Reference Seat (MP1)".into()),
                pos_rart: spawn_pos,
                facing_yaw_deg: yaw_deg,
            }],
            default_sources: scene
                .sources
                .iter()
                .enumerate()
                .map(|(i, s)| SourceSpec {
                    id: format!("src_{i}"),
                    label: s.name.clone(),
                    pos_rart: s.pos,
                    aim_rart: [1.0, 0.0, 0.0],
                    directivity: "omni".into(),
                    gain_db: s.gain_db,
                    audio_file: None,
                })
                .collect(),
            lighting: LightingSpec::default(),
        };

        Ok(Self {
            pack,
            base_dir: bp.parent().map(Path::to_path_buf).unwrap_or_else(|| PathBuf::from(".")),
            bundle_path: bp,
            visual_glb_path: None,
            bundle: Arc::new(bundle),
        })
    }
}

/// 按材质拆分好的 Bevy 三角网格片段（含法向、世界米制 UV 与正交切线，供 PBR 法线贴图使用）。
pub struct MaterialMeshPart {
    pub material_name: String,
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub tangents: Vec<[f32; 4]>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
}

/// 将 `.sabundle` 几何按声学材质分组，生成带世界尺度盒投影 UV 与精确切线的 Bevy 网格列表。
pub fn acoustic_meshes_by_material(bundle: &Bundle) -> Vec<MaterialMeshPart> {
    let g = &bundle.geometry;
    let mat_names: Vec<String> = bundle.materials.materials.keys().cloned().collect();
    let n_tri = g.num_triangles();
    let verts_bevy: Vec<Vec3> = g
        .vertices
        .chunks_exact(3)
        .map(|c| rart_to_bevy_vec3_f32([c[0], c[1], c[2]]))
        .collect();

    let mut buckets: BTreeMap<String, MaterialMeshPart> = BTreeMap::new();
    for t in 0..n_tri {
        let i0 = g.triangles[t * 3] as usize;
        let i1 = g.triangles[t * 3 + 1] as usize;
        let i2 = g.triangles[t * 3 + 2] as usize;
        if i0 >= verts_bevy.len() || i1 >= verts_bevy.len() || i2 >= verts_bevy.len() {
            continue;
        }
        let v0 = verts_bevy[i0];
        let v1 = verts_bevy[i1];
        let v2 = verts_bevy[i2];
        let n = (v1 - v0).cross(v2 - v0);
        let n_len = n.length();
        if n_len < 1e-8 {
            continue;
        }
        let normal = n / n_len;

        let mi = g.material_ids.get(t).copied().unwrap_or(0) as usize;
        let mat_name = mat_names
            .get(mi)
            .cloned()
            .unwrap_or_else(|| "default".to_string());
        let uv_scale = ArchMaterialKind::from_acoustic_name(&mat_name).uv_scale_per_m();

        let part = buckets.entry(mat_name.clone()).or_insert_with(|| MaterialMeshPart {
            material_name: mat_name,
            positions: Vec::new(),
            normals: Vec::new(),
            tangents: Vec::new(),
            uvs: Vec::new(),
            indices: Vec::new(),
        });

        // 盒投影 UV + 对应解析正交切线（保障斜面观众席与折面吊顶法线贴图不扭曲）
        let (proj_u_axis, proj_v_axis) = if normal.y.abs() > 0.72 {
            (Vec3::X, Vec3::Z)
        } else if normal.x.abs() > 0.72 {
            (Vec3::Z, Vec3::Y)
        } else {
            (Vec3::X, Vec3::Y)
        };
        let mut tang = proj_u_axis - normal * normal.dot(proj_u_axis);
        if tang.length_squared() < 1e-6 {
            tang = proj_v_axis.cross(normal);
        }
        tang = tang.normalize();
        let bitang_sign = if normal.cross(tang).dot(proj_v_axis) < 0.0 {
            -1.0
        } else {
            1.0
        };
        let tangent4 = [tang.x, tang.y, tang.z, bitang_sign];

        let base = part.positions.len() as u32;
        for v in [v0, v1, v2] {
            part.positions.push(v.to_array());
            part.normals.push(normal.to_array());
            part.tangents.push(tangent4);
            part.uvs.push([
                v.dot(proj_u_axis) * uv_scale,
                v.dot(proj_v_axis) * uv_scale,
            ]);
        }
        part.indices.extend_from_slice(&[base, base + 1, base + 2]);
    }
    buckets.into_values().collect()
}

/// 生成供 `Avian3D` 静态碰撞体使用的三角网格（Bevy Y-up 坐标）。
pub fn collision_trimesh(bundle: &Bundle) -> (Vec<Vec3>, Vec<[u32; 3]>) {
    let g = &bundle.geometry;
    let verts: Vec<Vec3> = g
        .vertices
        .chunks_exact(3)
        .map(|c| rart_to_bevy_vec3_f32([c[0], c[1], c[2]]))
        .collect();
    let indices: Vec<[u32; 3]> = g
        .triangles
        .chunks_exact(3)
        .filter_map(|c| {
            let (a, b, d) = (c[0] as usize, c[1] as usize, c[2] as usize);
            if a < verts.len() && b < verts.len() && d < verts.len() {
                let area2 = (verts[b] - verts[a]).cross(verts[d] - verts[a]).length_squared();
                if area2 > 1e-10 {
                    return Some([c[0], c[1], c[2]]);
                }
            }
            None
        })
        .collect();
    (verts, indices)
}

/// 计算 `.sabundle` 在 RART Z-up 坐标系下的包围盒 `(min, max)`。
pub fn bundle_bbox_rart(bundle: &Bundle) -> ([f64; 3], [f64; 3]) {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for c in bundle.geometry.vertices.chunks_exact(3) {
        for k in 0..3 {
            let v = c[k] as f64;
            if v < lo[k] {
                lo[k] = v;
            }
            if v > hi[k] {
                hi[k] = v;
            }
        }
    }
    if !lo[0].is_finite() {
        return ([0.0; 3], [5.0, 4.0, 3.0]);
    }
    (lo, hi)
}

/// 在 RART 坐标系 `(x, y)` 处沿 `-Z` 向下做精确三角网格射线求交，返回 `z <= max_z + 0.05`
/// 的最高近水平地面/舞台高度（确保不同摆位下的音箱支架与箱体精准贴地、不悬空不穿模）。
pub fn floor_z_below(bundle: &Bundle, x: f64, y: f64, max_z: f64) -> Option<f64> {
    let g = &bundle.geometry;
    let n_tri = g.num_triangles();
    let mut best_z = f64::NEG_INFINITY;
    for t in 0..n_tri {
        let i0 = g.triangles[t * 3] as usize;
        let i1 = g.triangles[t * 3 + 1] as usize;
        let i2 = g.triangles[t * 3 + 2] as usize;
        if (i0 + 1) * 3 > g.vertices.len()
            || (i1 + 1) * 3 > g.vertices.len()
            || (i2 + 1) * 3 > g.vertices.len()
        {
            continue;
        }
        let v0 = [
            g.vertices[i0 * 3] as f64,
            g.vertices[i0 * 3 + 1] as f64,
            g.vertices[i0 * 3 + 2] as f64,
        ];
        let v1 = [
            g.vertices[i1 * 3] as f64,
            g.vertices[i1 * 3 + 1] as f64,
            g.vertices[i1 * 3 + 2] as f64,
        ];
        let v2 = [
            g.vertices[i2 * 3] as f64,
            g.vertices[i2 * 3 + 1] as f64,
            g.vertices[i2 * 3 + 2] as f64,
        ];
        // 快速 XY 包围盒剔除
        let min_x = v0[0].min(v1[0]).min(v2[0]);
        let max_x = v0[0].max(v1[0]).max(v2[0]);
        let min_y = v0[1].min(v1[1]).min(v2[1]);
        let max_y = v0[1].max(v1[1]).max(v2[1]);
        if x < min_x - 1e-6 || x > max_x + 1e-6 || y < min_y - 1e-6 || y > max_y + 1e-6 {
            continue;
        }
        // 法向过滤：只采纳近水平地面/舞台面（|nz| > 0.35）
        let e1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
        let e2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];
        let nx = e1[1] * e2[2] - e1[2] * e2[1];
        let ny = e1[2] * e2[0] - e1[0] * e2[2];
        let nz = e1[0] * e2[1] - e1[1] * e2[0];
        let n_len = (nx * nx + ny * ny + nz * nz).sqrt();
        if n_len < 1e-9 || (nz / n_len).abs() < 0.35 {
            continue;
        }
        // 2D 重心坐标检验
        let det = e1[0] * e2[1] - e1[1] * e2[0];
        if det.abs() < 1e-12 {
            continue;
        }
        let dx = x - v0[0];
        let dy = y - v0[1];
        let u = (dx * e2[1] - dy * e2[0]) / det;
        let v = (e1[0] * dy - e1[1] * dx) / det;
        if u >= -1e-6 && v >= -1e-6 && u + v <= 1.0 + 1e-6 {
            let z = v0[2] + u * e1[2] + v * e2[2];
            if z <= max_z + 0.05 && z > best_z {
                best_z = z;
            }
        }
    }
    if best_z.is_finite() {
        Some(best_z)
    } else {
        None
    }
}

#[derive(Debug, Clone, Copy)]
struct HorizontalTri {
    v0: [f64; 3],
    e1: [f64; 3],
    e2: [f64; 3],
    det_xy: f64,
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
}

#[derive(Debug, Clone, Copy)]
struct VerticalTri {
    v0: [f64; 3],
    v1: [f64; 3],
    v2: [f64; 3],
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
    min_z: f64,
    max_z: f64,
}

/// 预构建的 2D XY 均匀网格索引：将漫游时的台阶地面查询、净空检测与薄墙阻挡检测从每帧 `O(N_tri)` 降至均摊 `O(1)`。
#[derive(Debug, Clone)]
pub struct FloorWalkGrid {
    cell_size: f64,
    origin_x: f64,
    origin_y: f64,
    nx: usize,
    ny: usize,
    horiz_tris: Vec<HorizontalTri>,
    horiz_cells: Vec<Vec<u32>>,
    vert_tris: Vec<VerticalTri>,
    vert_cells: Vec<Vec<u32>>,
}

impl FloorWalkGrid {
    pub fn build(bundle: &Bundle) -> Self {
        Self::from_raw_mesh(&bundle.geometry.vertices, &bundle.geometry.triangles)
    }

    pub fn from_raw_mesh(vertices: &[f32], triangles: &[u32]) -> Self {
        const CELL_SIZE: f64 = 1.0;
        let nv = vertices.len() / 3;
        let nt = triangles.len() / 3;
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for i in 0..nv {
            for k in 0..3 {
                let v = vertices[i * 3 + k] as f64;
                if v < lo[k] {
                    lo[k] = v;
                }
                if v > hi[k] {
                    hi[k] = v;
                }
            }
        }
        if !lo[0].is_finite() {
            lo = [0.0; 3];
            hi = [1.0; 3];
        }
        let origin_x = lo[0] - 0.5;
        let origin_y = lo[1] - 0.5;
        let nx = (((hi[0] - origin_x + 0.5) / CELL_SIZE).ceil().max(1.0) as usize).min(512);
        let ny = (((hi[1] - origin_y + 0.5) / CELL_SIZE).ceil().max(1.0) as usize).min(512);
        let eff_cell_x = ((hi[0] - origin_x + 0.5) / nx as f64).max(CELL_SIZE);
        let eff_cell_y = ((hi[1] - origin_y + 0.5) / ny as f64).max(CELL_SIZE);
        let cell_size = eff_cell_x.max(eff_cell_y);
        let nx = (((hi[0] - origin_x + 0.5) / cell_size).ceil().max(1.0) as usize).min(512);
        let ny = (((hi[1] - origin_y + 0.5) / cell_size).ceil().max(1.0) as usize).min(512);

        let mut horiz_tris = Vec::new();
        let mut horiz_cells = vec![Vec::<u32>::new(); nx * ny];
        let mut vert_tris = Vec::new();
        let mut vert_cells = vec![Vec::<u32>::new(); nx * ny];

        let cell_range = |v_min: f64, v_max: f64, orig: f64, n: usize| -> (usize, usize) {
            let lo_i = (((v_min - orig) / cell_size).floor() as isize).clamp(0, n as isize - 1) as usize;
            let hi_i = (((v_max - orig) / cell_size).floor() as isize).clamp(0, n as isize - 1) as usize;
            (lo_i, hi_i)
        };

        for t in 0..nt {
            let i0 = triangles[t * 3] as usize;
            let i1 = triangles[t * 3 + 1] as usize;
            let i2 = triangles[t * 3 + 2] as usize;
            if i0 >= nv || i1 >= nv || i2 >= nv {
                continue;
            }
            let v0 = [
                vertices[i0 * 3] as f64,
                vertices[i0 * 3 + 1] as f64,
                vertices[i0 * 3 + 2] as f64,
            ];
            let v1 = [
                vertices[i1 * 3] as f64,
                vertices[i1 * 3 + 1] as f64,
                vertices[i1 * 3 + 2] as f64,
            ];
            let v2 = [
                vertices[i2 * 3] as f64,
                vertices[i2 * 3 + 1] as f64,
                vertices[i2 * 3 + 2] as f64,
            ];
            let e1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
            let e2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];
            let nx_v = e1[1] * e2[2] - e1[2] * e2[1];
            let ny_v = e1[2] * e2[0] - e1[0] * e2[2];
            let nz_v = e1[0] * e2[1] - e1[1] * e2[0];
            let n_len = (nx_v * nx_v + ny_v * ny_v + nz_v * nz_v).sqrt();
            if n_len < 1e-9 {
                continue;
            }
            let abs_nz = (nz_v / n_len).abs();
            let min_x = v0[0].min(v1[0]).min(v2[0]);
            let max_x = v0[0].max(v1[0]).max(v2[0]);
            let min_y = v0[1].min(v1[1]).min(v2[1]);
            let max_y = v0[1].max(v1[1]).max(v2[1]);
            let (ix0, ix1) = cell_range(min_x, max_x, origin_x, nx);
            let (iy0, iy1) = cell_range(min_y, max_y, origin_y, ny);

            if abs_nz >= 0.35 {
                let det_xy = e1[0] * e2[1] - e1[1] * e2[0];
                if det_xy.abs() >= 1e-12 {
                    let idx = horiz_tris.len() as u32;
                    horiz_tris.push(HorizontalTri {
                        v0,
                        e1,
                        e2,
                        det_xy,
                        min_x,
                        max_x,
                        min_y,
                        max_y,
                    });
                    for iy in iy0..=iy1 {
                        for ix in ix0..=ix1 {
                            horiz_cells[iy * nx + ix].push(idx);
                        }
                    }
                }
            }
            if abs_nz < 0.70 {
                let min_z = v0[2].min(v1[2]).min(v2[2]);
                let max_z = v0[2].max(v1[2]).max(v2[2]);
                let idx = vert_tris.len() as u32;
                vert_tris.push(VerticalTri {
                    v0,
                    v1,
                    v2,
                    min_x,
                    max_x,
                    min_y,
                    max_y,
                    min_z,
                    max_z,
                });
                for iy in iy0..=iy1 {
                    for ix in ix0..=ix1 {
                        vert_cells[iy * nx + ix].push(idx);
                    }
                }
            }
        }

        Self {
            cell_size,
            origin_x,
            origin_y,
            nx,
            ny,
            horiz_tris,
            horiz_cells,
            vert_tris,
            vert_cells,
        }
    }

    #[inline]
    fn cell_index(&self, x: f64, y: f64) -> Option<usize> {
        let ix = ((x - self.origin_x) / self.cell_size).floor() as isize;
        let iy = ((y - self.origin_y) / self.cell_size).floor() as isize;
        if ix < 0 || iy < 0 || ix >= self.nx as isize || iy >= self.ny as isize {
            return None;
        }
        Some(iy as usize * self.nx + ix as usize)
    }

    #[inline]
    fn eval_horiz_z(tri: &HorizontalTri, x: f64, y: f64) -> Option<f64> {
        if x < tri.min_x - 1e-6 || x > tri.max_x + 1e-6 || y < tri.min_y - 1e-6 || y > tri.max_y + 1e-6 {
            return None;
        }
        let dx = x - tri.v0[0];
        let dy = y - tri.v0[1];
        let u = (dx * tri.e2[1] - dy * tri.e2[0]) / tri.det_xy;
        let v = (tri.e1[0] * dy - tri.e1[1] * dx) / tri.det_xy;
        if u >= -1e-6 && v >= -1e-6 && u + v <= 1.0 + 1e-6 {
            Some(tri.v0[2] + u * tri.e1[2] + v * tri.e2[2])
        } else {
            None
        }
    }

    /// 均摊 `O(1)` 查询 `(x, y)` 处 `z <= max_z + 0.05` 的最高地面高程（与 `floor_z_below` 语义一致）。
    pub fn floor_z_below(&self, x: f64, y: f64, max_z: f64) -> Option<f64> {
        let ci = self.cell_index(x, y)?;
        let mut best_z = f64::NEG_INFINITY;
        for &ti in &self.horiz_cells[ci] {
            let tri = &self.horiz_tris[ti as usize];
            if let Some(z) = Self::eval_horiz_z(tri, x, y) {
                if z <= max_z + 0.05 && z > best_z {
                    best_z = z;
                }
            }
        }
        best_z.is_finite().then_some(best_z)
    }

    /// 查询 `(x, y)` 处高于 `min_z` 的最低顶棚/悬挑面高程。
    pub fn ceiling_z_above(&self, x: f64, y: f64, min_z: f64) -> Option<f64> {
        let ci = self.cell_index(x, y)?;
        let mut lowest_z = f64::INFINITY;
        for &ti in &self.horiz_cells[ci] {
            let tri = &self.horiz_tris[ti as usize];
            if let Some(z) = Self::eval_horiz_z(tri, x, y) {
                if z > min_z + 0.08 && z < lowest_z {
                    lowest_z = z;
                }
            }
        }
        lowest_z.is_finite().then_some(lowest_z)
    }

    /// 校验目标立足点上方是否具备足够站立净空（避免在低矮悬挑下强行抬升穿顶）。
    pub fn has_headroom(&self, x: f64, y: f64, floor_z: f64, required_h: f64) -> bool {
        match self.ceiling_z_above(x, y, floor_z) {
            Some(ceil_z) => ceil_z - floor_z >= required_h,
            None => true,
        }
    }

    /// 检测从 `p0_xy` 到 `p1_xy` 在高度带 `[z_lo, z_hi]` 内是否存在近竖直阻挡面（薄墙/隔板/扶手）。
    pub fn has_vertical_blocker(&self, p0_xy: [f64; 2], p1_xy: [f64; 2], z_lo: f64, z_hi: f64) -> bool {
        if z_hi <= z_lo {
            return false;
        }
        let seg_min_x = p0_xy[0].min(p1_xy[0]);
        let seg_max_x = p0_xy[0].max(p1_xy[0]);
        let seg_min_y = p0_xy[1].min(p1_xy[1]);
        let seg_max_y = p0_xy[1].max(p1_xy[1]);

        let ix0 = (((seg_min_x - self.origin_x) / self.cell_size).floor() as isize)
            .clamp(0, self.nx as isize - 1) as usize;
        let ix1 = (((seg_max_x - self.origin_x) / self.cell_size).floor() as isize)
            .clamp(0, self.nx as isize - 1) as usize;
        let iy0 = (((seg_min_y - self.origin_y) / self.cell_size).floor() as isize)
            .clamp(0, self.ny as isize - 1) as usize;
        let iy1 = (((seg_max_y - self.origin_y) / self.cell_size).floor() as isize)
            .clamp(0, self.ny as isize - 1) as usize;

        let span = z_hi - z_lo;
        let probe_zs = [z_lo + 0.15 * span, z_lo + 0.65 * span];
        let dir = [p1_xy[0] - p0_xy[0], p1_xy[1] - p0_xy[1], 0.0];

        for iy in iy0..=iy1 {
            for ix in ix0..=ix1 {
                for &ti in &self.vert_cells[iy * self.nx + ix] {
                    let tri = &self.vert_tris[ti as usize];
                    if tri.max_z < z_lo || tri.min_z > z_hi {
                        continue;
                    }
                    if tri.max_x < seg_min_x - 1e-5
                        || tri.min_x > seg_max_x + 1e-5
                        || tri.max_y < seg_min_y - 1e-5
                        || tri.min_y > seg_max_y + 1e-5
                    {
                        continue;
                    }
                    for &pz in &probe_zs {
                        if pz < tri.min_z - 1e-5 || pz > tri.max_z + 1e-5 {
                            continue;
                        }
                        let orig = [p0_xy[0], p0_xy[1], pz];
                        if segment_hits_triangle(orig, dir, tri.v0, tri.v1, tri.v2) {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }
}

fn segment_hits_triangle(
    orig: [f64; 3],
    dir: [f64; 3],
    v0: [f64; 3],
    v1: [f64; 3],
    v2: [f64; 3],
) -> bool {
    let e1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
    let e2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];
    let p = [
        dir[1] * e2[2] - dir[2] * e2[1],
        dir[2] * e2[0] - dir[0] * e2[2],
        dir[0] * e2[1] - dir[1] * e2[0],
    ];
    let det = e1[0] * p[0] + e1[1] * p[1] + e1[2] * p[2];
    if det.abs() < 1e-12 {
        return false;
    }
    let inv_det = 1.0 / det;
    let tvec = [orig[0] - v0[0], orig[1] - v0[1], orig[2] - v0[2]];
    let u = (tvec[0] * p[0] + tvec[1] * p[1] + tvec[2] * p[2]) * inv_det;
    if !(-1e-6..=1.0 + 1e-6).contains(&u) {
        return false;
    }
    let q = [
        tvec[1] * e1[2] - tvec[2] * e1[1],
        tvec[2] * e1[0] - tvec[0] * e1[2],
        tvec[0] * e1[1] - tvec[1] * e1[0],
    ];
    let v = (dir[0] * q[0] + dir[1] * q[1] + dir[2] * q[2]) * inv_det;
    if v < -1e-6 || u + v > 1.0 + 1e-6 {
        return false;
    }
    let t = (e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2]) * inv_det;
    (1e-5..=1.0 - 1e-5).contains(&t)
}

/// 计算默认声源的几何中心（单声源时即声源位置，立体声双箱时为舞台声像中心）。
pub fn sources_centroid_rart(sources: &[SourceSpec]) -> Option<[f64; 3]> {
    if sources.is_empty() {
        return None;
    }
    let n = sources.len() as f64;
    let mut sum = [0.0f64; 3];
    for s in sources {
        sum[0] += s.pos_rart[0];
        sum[1] += s.pos_rart[1];
        sum[2] += s.pos_rart[2];
    }
    Some([sum[0] / n, sum[1] / n, sum[2] / n])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_cr4_room_pack_parses_and_builds_scene() {
        let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("rooms/cr4_auditorium/room_pack.json");
        let pack = RoomPack::from_json_file(&p).expect("CR4 room_pack.json 应能正常解析");
        assert_eq!(pack.schema_version, 1);
        assert!(!pack.seats.is_empty(), "应至少包含 1 个可交互座位");
        assert!(!pack.default_sources.is_empty(), "应至少包含 1 个默认声源");
        let scene = pack.initial_scene();
        scene.validate().expect("初始声学场景应合法");

        // 若本地存在 cr4_v2.sabundle，则顺带验真完整加载 + 材质网格切分 + Avian 碰撞网格生成
        let base_dir = p.parent().unwrap();
        let bp = RoomPack::resolve_path(base_dir, &pack.acoustics_bundle);
        if bp.exists() {
            let loaded = LoadedRoom::load_pack(&p).expect("应能加载本地 CR4 声学产物");
            let parts = acoustic_meshes_by_material(&loaded.bundle);
            assert!(!parts.is_empty(), "按材质切分的视觉网格不应为空");
            let total_tris: usize = parts.iter().map(|part| part.indices.len() / 3).sum();
            assert!(total_tris > 100, "CR4 网格三角形数量应 > 100，实际 {total_tris}");
            let (col_v, col_i) = collision_trimesh(&loaded.bundle);
            assert!(!col_v.is_empty() && !col_i.is_empty(), "碰撞网格不应为空");

            // 验证 FloorWalkGrid 与暴力扫描 floor_z_below 在代表点位上完全一致
            let grid = FloorWalkGrid::build(&loaded.bundle);
            for (x, y, max_z) in [
                (8.5, 0.0, 2.0),
                (-5.0, 0.0, 2.0),
                (14.0, 0.0, 4.0),
                (0.0, 0.0, 2.0),
            ] {
                let ref_z = floor_z_below(&loaded.bundle, x, y, max_z);
                let grid_z = grid.floor_z_below(x, y, max_z);
                match (ref_z, grid_z) {
                    (Some(a), Some(b)) => assert!((a - b).abs() < 1e-6, "grid({b}) != brute({a}) at ({x},{y})"),
                    (None, None) => {}
                    _ => panic!("grid={grid_z:?} != brute={ref_z:?} at ({x},{y})"),
                }
            }
        }
    }

    #[test]
    fn floor_walk_grid_detects_vertical_wall_blocker_and_low_headroom() {
        // 构造合成几何：
        // - 地板 z=0 (x∈[0,4], y∈[-2,2])
        // - 台阶 z=0.3 (x∈[1.0,4.0], y∈[-2,2])
        // - x=0.8 处薄隔墙 z∈[0, 2.2]（应阻挡从 x=0.5 跨步到 x=1.2）
        // - x∈[2.0, 3.0] 处低净空悬挑 z=1.5（净空 1.2m < 1.7m 应拒绝抬升）
        let vertices = vec![
            // 0..4: floor z=0
            0.0f32, -2.0, 0.0, 4.0, -2.0, 0.0, 4.0, 2.0, 0.0, 0.0, 2.0, 0.0,
            // 4..8: step z=0.3
            1.0, -2.0, 0.3, 4.0, -2.0, 0.3, 4.0, 2.0, 0.3, 1.0, 2.0, 0.3,
            // 8..12: thin wall at x=0.8, y∈[-1,1], z∈[0, 2.2]
            0.8, -1.0, 0.0, 0.8, 1.0, 0.0, 0.8, 1.0, 2.2, 0.8, -1.0, 2.2,
            // 12..16: low overhang at z=1.5, x∈[2.0, 3.0], y∈[-1,1]
            2.0, -1.0, 1.5, 3.0, -1.0, 1.5, 3.0, 1.0, 1.5, 2.0, 1.0, 1.5,
        ];
        let triangles = vec![
            0u32, 1, 2, 0, 2, 3,
            4, 5, 6, 4, 6, 7,
            8, 9, 10, 8, 10, 11,
            12, 13, 14, 12, 14, 15,
        ];

        let grid = FloorWalkGrid::from_raw_mesh(&vertices, &triangles);
        assert!((grid.floor_z_below(1.2, 0.0, 0.8).unwrap() - 0.3).abs() < 1e-6);
        // 穿过 x=0.8 薄隔墙应判阻挡
        assert!(grid.has_vertical_blocker([0.5, 0.0], [1.2, 0.0], 0.38, 1.95));
        // 绕开隔墙（y=1.5）则无阻挡
        assert!(!grid.has_vertical_blocker([0.5, 1.5], [1.2, 1.5], 0.38, 1.95));
        // 低净空区（z=1.5，距台阶 1.2 m < 1.7 m）拒绝抬升，开阔区允许
        assert!(!grid.has_headroom(2.5, 0.0, 0.3, 1.7));
        assert!(grid.has_headroom(1.5, 0.0, 0.3, 1.7));
    }
}
