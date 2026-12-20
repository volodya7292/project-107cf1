use crate::rendering::texture_material::Opacity;
use crate::rendering::textured_block_model::{
    AO_STEP, PackedVertex, TexturedBranch, TexturedPresets, Vertex, VertexAo, orient_uvs,
};
use crate::resource_mapping::ResourceMapping;
use base::overworld::accessor::ClusterNeighbourhoodAccessor;
use base::overworld::block_appearance::{BranchDir, FoliageVariant, QuadPresets};
use base::overworld::facing::Facing;
use base::overworld::light_state::LightLevel;
use base::overworld::liquid_state::LiquidState;
use base::overworld::occluder::Occluder;
use base::overworld::position::RelativeBlockPos;
use base::overworld::raw_cluster::BlockDataImpl;
use base::overworld::raw_cluster::RawCluster;
use base::procedural_texture::TEXELS_PER_BLOCK;
use base::registry::Registry;
use common::glm;
use common::glm::{I32Vec3, Vec2, Vec3};
use common::types::Bool;
use engine::module::main_renderer::VertexMesh;
use engine::module::main_renderer::vertex_mesh::{VAttributes, VertexMeshCreate};
use engine::vkw;
use std::sync::Arc;

#[derive(Default)]
pub struct ClusterMeshes {
    pub opaque: VertexMesh<PackedVertex, ()>,
    pub cutout: VertexMesh<PackedVertex, ()>,
    pub translucent: VertexMesh<PackedVertex, ()>,
}

impl ClusterMeshes {
    pub fn is_empty(&self) -> bool {
        self.opaque.vertex_count() == 0
            && self.cutout.vertex_count() == 0
            && self.translucent.vertex_count() == 0
    }
}

/// Vertices of the meshes of a cluster ([`ClusterMeshes`]): four per quad, drawn as the
/// triangles `0 2 1` and `2 3 1`.
#[derive(Default)]
pub(crate) struct ClusterVertices {
    /// Quads that hide everything behind them, drawn with back-face culling. Nothing in the pixel
    /// shader removes their fragments, so depth tests run before it.
    pub opaque: Vec<PackedVertex>,
    /// Quads with holes in their material, and quads seen from both sides. Drawn without
    /// back-face culling; the pixel shader removes the fragments in the holes.
    pub cutout: Vec<PackedVertex>,
    /// Blended quads, drawn with back-face culling.
    pub translucent: Vec<PackedVertex>,
}

pub trait ClusterMeshBuilder {
    fn build_mesh(&self, device: &Arc<vkw::Device>, res_map: &ResourceMapping) -> ClusterMeshes;
}

/// Ambient occlusion level of a face vertex, from the two side blocks and the corner block in front
/// of the face next to it: 3 when none occludes, one step lower per occluder, and 0 when both sides
/// occlude (the corner is hidden then).
#[inline]
fn calculate_ao(
    accessor: &ClusterNeighbourhoodAccessor,
    block_pos: &RelativeBlockPos,
    vertex_pos: &Vec3,
    facing: Facing,
) -> u8 {
    let registry = accessor.registry();
    let facing_dir = facing.direction();
    let facing_comp = facing_dir.iter().cloned().position(|v| v != 0).unwrap_or(0);

    let mut vertex_pos = *vertex_pos;
    vertex_pos[facing_comp] = 0.0;

    let mut center = Vec3::from_element(0.5);
    center[facing_comp] = 0.0;

    let side_dir: I32Vec3 = glm::convert_unchecked(glm::sign(&(vertex_pos - center)));

    let side1_comp = (facing_comp + 1) % 3;
    let side2_comp = (facing_comp + 2) % 3;

    let mut side1_dir = I32Vec3::default();
    side1_dir[side1_comp] = side_dir[side1_comp];

    let mut side2_dir = I32Vec3::default();
    side2_dir[side2_comp] = side_dir[side2_comp];

    let new_pos = block_pos.offset(facing_dir);
    let corner_pos = new_pos.offset(&side_dir);
    let side1_pos = new_pos.offset(&side1_dir);
    let side2_pos = new_pos.offset(&side2_dir);

    let corner = accessor.get_block(&corner_pos);
    let side1 = accessor.get_block(&side1_pos);
    let side2 = accessor.get_block(&side2_pos);

    let corner_occluder = corner.map_or(Occluder::EMPTY, |v| {
        registry.get_block(v.block_id()).unwrap().occluder()
    });
    let side1_occluder = side1.map_or(Occluder::EMPTY, |v| {
        registry.get_block(v.block_id()).unwrap().occluder()
    });
    let side2_occluder = side2.map_or(Occluder::EMPTY, |v| {
        registry.get_block(v.block_id()).unwrap().occluder()
    });

    let (side1, side2, corner) = (
        !side1_occluder.is_empty(),
        !side2_occluder.is_empty(),
        !corner_occluder.is_empty(),
    );
    if side1 && side2 {
        0
    } else {
        3 - (side1 as u8 + side2 as u8 + corner as u8)
    }
}

/// Which cells around a block hold something that takes ambient light away (solid blocks and
/// foliage), for the ambient occlusion of quads that reach out of the block.
struct AmbientCells {
    cells: [f32; 27],
    /// Bit per cell (index as in `cells`): it is foliage or a full block, so it hides what is
    /// behind it.
    hiding: u32,
}

impl AmbientCells {
    const CENTER: usize = 13;

    fn new(
        accessor: &ClusterNeighbourhoodAccessor,
        res_map: &ResourceMapping,
        pos: &RelativeBlockPos,
    ) -> Self {
        let registry = accessor.registry();
        let mut cells = [0.0; 27];
        let mut hiding = 0;
        for (i, cell) in cells.iter_mut().enumerate() {
            let offset = Self::offset(i);
            let Some(state) = accessor.get_block(&pos.offset(&offset)) else {
                continue;
            };
            let block = registry.get_block(state.block_id()).unwrap();
            let model = res_map.textured_model_for_block(state.block_id());
            let foliage = model.presets().is_some();
            let fills = !block.occluder().is_empty() || foliage;
            *cell = fills as u8 as f32;
            if foliage || block.occluder().is_full() {
                hiding |= 1 << i;
            }
        }
        Self { cells, hiding }
    }

    fn offset(cell: usize) -> I32Vec3 {
        let i = cell as i32;
        I32Vec3::new(i % 3 - 1, i / 3 % 3 - 1, i / 9 - 1)
    }

    fn is_enclosed(&self) -> bool {
        (0..27)
            .filter(|&i| i != Self::CENTER)
            .all(|i| self.hiding & (1 << i) != 0)
    }

    /// Ambient occlusion at `p` (relative to the block): how much of the space around it is
    /// filled, interpolated between the cells. 255 where at most half of it is filled, like
    /// on a flat outside of a crown, 0 where all of it is.
    fn ao_at(&self, p: Vec3) -> u8 {
        // Coordinates of the cell centers: the block's own is at 0
        let q = (p - Vec3::from_element(0.5)).map(|c| c.clamp(-1.0, 1.0));
        let base = q.map(|c| c.floor().min(0.0));
        let frac = q - base;

        let mut filled = 0.0;
        for corner in 0..8 {
            let d = I32Vec3::new(corner & 1, (corner >> 1) & 1, (corner >> 2) & 1);
            let weight = (0..3)
                .map(|axis| {
                    if d[axis] == 1 {
                        frac[axis]
                    } else {
                        1.0 - frac[axis]
                    }
                })
                .product::<f32>();
            let cell = |axis: usize| (base[axis] as i32 + d[axis] + 1) as usize;
            filled += weight * self.cells[cell(0) + cell(1) * 3 + cell(2) * 9];
        }
        (((1.0 - filled) * 2.0).clamp(0.0, 1.0) * 255.0).round() as u8
    }
}

/// How bright a vertex appears, to choose the diagonal of its quad.
fn vertex_brightness(v: &Vertex) -> u32 {
    let light = |raw: u16| ((raw >> 10) & 0x1f) as u32 + ((raw >> 5) & 0x1f) as u32 + (raw & 0x1f) as u32;
    (v.ao.own() as u32 + 1) * (light(v.lighting) + light(v.sky_lighting) + 1)
}

/// How much the light of two vertices differs, to choose the diagonal of their quad.
fn light_difference(a: &Vertex, b: &Vertex) -> u32 {
    let diff = |a: u16, b: u16| {
        (0..3)
            .map(|i| ((a >> (5 * i)) & 0x1f).abs_diff((b >> (5 * i)) & 0x1f) as u32)
            .sum::<u32>()
    };
    diff(a.lighting, b.lighting) + diff(a.sky_lighting, b.sky_lighting)
}

/// Whether the triangles of a quad share the diagonal 0-3 instead of 1-2. Light is blended per
/// triangle, so the diagonal runs between the corners with the most similar light: where light
/// ends or saturates, its border then runs straight through the quad instead of around a corner.
/// Equal choices fall back to the brighter diagonal.
fn diagonal_through_first_corner(quad: &[Vertex; 4]) -> bool {
    let along_03 = light_difference(&quad[0], &quad[3]);
    let along_12 = light_difference(&quad[1], &quad[2]);
    if along_03 != along_12 {
        return along_03 < along_12;
    }
    let brightness = quad.map(|v| vertex_brightness(&v));
    brightness[0] + brightness[3] > brightness[1] + brightness[2]
}

/// Regular and sky light of a cell, `None` if the cell holds no light: a block that light does not
/// pass, or a cell that is not loaded.
type CellLight = Option<[LightLevel; 2]>;

/// Light (in light levels) at a corner of a face: the mean of the 4 cells in front of the face
/// that touch the corner. `base` is the cell right in front of the face, `side_a` and `side_b`
/// are next to it and `corner` is diagonal to it. Cells that hold no light count as `base`, so a
/// wall does not darken the faces at its foot; so does the corner cell behind two of them, as its
/// light does not reach the face. Cells that hold light always count with their own level, also
/// when it is zero: every face around the corner then gets the same light there.
fn blend_corner_light(base: CellLight, side_a: CellLight, side_b: CellLight, corner: CellLight) -> [Vec3; 2] {
    let base = base.unwrap_or([LightLevel::ZERO; 2]);
    let corner = if side_a.is_none() && side_b.is_none() {
        None
    } else {
        corner
    };
    let cells = [
        base,
        side_a.unwrap_or(base),
        side_b.unwrap_or(base),
        corner.unwrap_or(base),
    ];
    [0, 1].map(|ty| {
        cells
            .iter()
            .map(|cell| glm::convert::<_, Vec3>(cell[ty].components()))
            .sum::<Vec3>()
            * 0.25
    })
}

/// Regular and sky light of the 4 vertices of a face quad, blended from the cells in front of the
/// face ([`blend_corner_light`]).
#[inline]
fn calc_quad_lighting(
    accessor: &ClusterNeighbourhoodAccessor,
    block_pos: &RelativeBlockPos,
    quad: &[Vertex; 4],
    facing: Facing,
) -> [[u16; 4]; 2] {
    const RELATIVE_SIDES: [[I32Vec3; 4]; 6] = [
        [
            *Facing::NegativeY.direction(),
            *Facing::NegativeZ.direction(),
            *Facing::PositiveY.direction(),
            *Facing::PositiveZ.direction(),
        ],
        [
            *Facing::NegativeY.direction(),
            *Facing::NegativeZ.direction(),
            *Facing::PositiveY.direction(),
            *Facing::PositiveZ.direction(),
        ],
        [
            *Facing::NegativeX.direction(),
            *Facing::NegativeZ.direction(),
            *Facing::PositiveX.direction(),
            *Facing::PositiveZ.direction(),
        ],
        [
            *Facing::NegativeX.direction(),
            *Facing::NegativeZ.direction(),
            *Facing::PositiveX.direction(),
            *Facing::PositiveZ.direction(),
        ],
        [
            *Facing::NegativeX.direction(),
            *Facing::NegativeY.direction(),
            *Facing::PositiveX.direction(),
            *Facing::PositiveY.direction(),
        ],
        [
            *Facing::NegativeX.direction(),
            *Facing::NegativeY.direction(),
            *Facing::PositiveX.direction(),
            *Facing::PositiveY.direction(),
        ],
    ];

    let registry = accessor.registry();
    let cell_light = |pos: &RelativeBlockPos| -> CellLight {
        let cell = accessor.get_block(pos)?;
        registry
            .get_block(cell.block_id())
            .unwrap()
            .can_pass_light()
            .then(|| [cell.regular_light_state(), cell.sky_light_state()])
    };

    let sides = &RELATIVE_SIDES[facing as usize];

    // FIXME: if block shape is not of full block, rel_pos = block_pos.
    let dir = facing.direction();
    let rel_pos = block_pos.offset(dir);

    let base = cell_light(&rel_pos);
    let side: [CellLight; 4] = std::array::from_fn(|i| cell_light(&rel_pos.offset(&sides[i])));
    // Between side `i` and the next one
    let corner: [CellLight; 4] =
        std::array::from_fn(|i| cell_light(&rel_pos.offset(&sides[i]).offset(&sides[(i + 1) % 4])));

    // The order of values implies quad in Z curve (viewing from +Y, with origin at X=0,Z=1)
    let lights = [
        blend_corner_light(base, side[3], side[0], corner[3]),
        blend_corner_light(base, side[2], side[3], corner[2]),
        blend_corner_light(base, side[0], side[1], corner[0]),
        blend_corner_light(base, side[1], side[2], corner[1]),
    ];

    const ADJACENT_COORD_IDS: [[usize; 2]; 3] = [[1, 2], [0, 2], [0, 1]];

    let facing_comp = dir.iamax();
    let [vi, vj] = ADJACENT_COORD_IDS[facing_comp];

    let mut result = [[0_u16; 4]; 2];

    for (v_idx, v) in quad.iter().enumerate() {
        let ij = Vec2::new(v.position[vi], v.position[vj]);
        let inv_v = Vec2::from_element(1.0) - ij;
        let weights = [inv_v.x * inv_v.y, ij.x * inv_v.y, inv_v.x * ij.y, ij.x * ij.y];

        for (ty, result) in result.iter_mut().enumerate() {
            let levels = weights[0] * lights[2][ty]
                + weights[1] * lights[3][ty]
                + weights[2] * lights[0][ty]
                + weights[3] * lights[1][ty];
            // Rounded down; the margin keeps whole levels whole
            let max = LightLevel::MAX_COMPONENT_VALUE as f32;
            result[v_idx] = LightLevel::from_vec(levels.map(|c| (c + 1e-3).clamp(0.0, max) as u8)).raw();
        }
    }

    result
}

// `+ 1` in height is not needed
type LiquidHeightsCache =
    Box<[[[Option<f32>; RawCluster::SIZE + 1]; RawCluster::SIZE]; RawCluster::SIZE + 1]>;

/// Calculates liquid height in range \[0..25]\[0..24]\[0..25]
/// where XZ coords are quad vertices and Y coord is a particular block.
fn calc_liquid_height(
    pos: &RelativeBlockPos,
    accessor: &ClusterNeighbourhoodAccessor,
    registry: &Registry,
) -> f32 {
    let mut height_sum = 0_u32;
    let mut count = 0_u32;
    let mut level_bias_allowed = false;

    'outer: for i in -1..=0_i32 {
        for j in -1..=0_i32 {
            let rel_pos = pos.offset(&glm::vec3(i, 0, j));
            let Some(rel_data) = accessor.get_block(&rel_pos) else {
                continue;
            };

            let rel_liquid = rel_data.liquid_state();
            let rel_block = registry.get_block(rel_data.block_id()).unwrap();

            if !rel_block.can_pass_liquid() {
                continue;
            }

            let top_liquid_exists = {
                let top_rel_pos = rel_pos.offset(Facing::PositiveY.direction());
                let top_level = accessor
                    .get_block(&top_rel_pos)
                    .map_or(0, |v| v.liquid_state().level());
                top_level > 0
            };

            if rel_liquid.is_max() && top_liquid_exists {
                height_sum = LiquidState::MAX_LEVEL as u32;
                count = 1;
                level_bias_allowed = false;
                break 'outer;
            }

            height_sum += rel_liquid.level() as u32;
            count += 1;
        }
    }

    // if there is no liquid above all four corners, lower current level slightly
    let top_factor = 1.0 - level_bias_allowed.into_f32() * 0.1;
    let factor = height_sum as f32 / (count * LiquidState::MAX_LEVEL as u32) as f32;

    top_factor * factor
}

fn calc_liquid_height_cached(
    accessor: &ClusterNeighbourhoodAccessor,
    cache: &mut LiquidHeightsCache,
    pos: &RelativeBlockPos,
) -> f32 {
    let registry = accessor.registry();
    if pos.0.y < 0 {
        // Corners below the cluster are only asked for by its bottom layer
        return calc_liquid_height(pos, accessor, registry);
    }
    let entry = &mut cache[pos.0.x as usize][pos.0.y as usize][pos.0.z as usize];
    // Use a cache to reduce the number of calculations by a factor of ~4
    *entry.get_or_insert_with(|| calc_liquid_height(pos, accessor, registry))
}

/// Whether the top corner at `pos` (same layout as [calc_liquid_height]) belongs to a free liquid
/// surface, that is, one of the four blocks around it holds liquid with no liquid above.
fn liquid_corner_on_surface(pos: &RelativeBlockPos, accessor: &ClusterNeighbourhoodAccessor) -> bool {
    (-1..=0_i32).any(|i| {
        (-1..=0_i32).any(|j| {
            let rel_pos = pos.offset(&glm::vec3(i, 0, j));
            let has_liquid = |p: &RelativeBlockPos| {
                accessor
                    .get_block(p)
                    .is_some_and(|b| b.liquid_state().level() > 0)
            };
            has_liquid(&rel_pos) && !has_liquid(&rel_pos.offset(Facing::PositiveY.direction()))
        })
    })
}

/// Which corners of a liquid block move with the surface waves. All faces that meet at a point
/// must agree, otherwise the waves open gaps between them.
#[derive(Default)]
struct LiquidCornerWaving {
    /// Corners at the liquid height of the block.
    top: [bool; 4],
    /// Corners at the bottom of the block. These move only where they lie on the surface of the
    /// liquid below, as at the foot of a step in flowing liquid.
    bottom: [bool; 4],
}

fn construct_liquid_quad(
    posf: &Vec3,
    material_id: u16,
    liquid_heights: &[f32; 4],
    waving: &LiquidCornerWaving,
    facing: Facing,
    light_level: LightLevel,
    sky_light_level: LightLevel,
    vertices: &mut Vec<PackedVertex>,
) {
    const P000: Vec3 = Vec3::new(0.0, 0.0, 0.0);
    const P001: Vec3 = Vec3::new(0.0, 0.0, 1.0);
    const P100: Vec3 = Vec3::new(1.0, 0.0, 0.0);
    const P101: Vec3 = Vec3::new(1.0, 0.0, 1.0);
    const QUAD_UV_2D: [Vec2; 4] = [
        Vec2::new(0.0, 0.0),
        Vec2::new(0.0, 1.0),
        Vec2::new(1.0, 0.0),
        Vec2::new(1.0, 1.0),
    ];

    let material_id = material_id as u32;
    let lighting = light_level.raw();
    let sky_lighting = sky_light_level.raw();

    let quad_vertices;
    let mut normal: Vec3 = glm::convert(*facing.direction());

    match facing {
        Facing::NegativeY => {
            quad_vertices = [P000, P100, P001, P101];
        }
        Facing::PositiveY => {
            quad_vertices = [
                Vec3::new(0.0, liquid_heights[1], 1.0),
                Vec3::new(1.0, liquid_heights[3], 1.0),
                Vec3::new(0.0, liquid_heights[0], 0.0),
                Vec3::new(1.0, liquid_heights[2], 0.0),
            ];
            normal =
                common::utils::calc_triangle_normal(&quad_vertices[0], &quad_vertices[1], &quad_vertices[2]);
        }
        Facing::NegativeX => {
            quad_vertices = [
                Vec3::new(0.0, liquid_heights[0], 0.0),
                P000,
                Vec3::new(0.0, liquid_heights[1], 1.0),
                P001,
            ];
        }
        Facing::PositiveX => {
            quad_vertices = [
                Vec3::new(1.0, liquid_heights[3], 1.0),
                P101,
                Vec3::new(1.0, liquid_heights[2], 0.0),
                P100,
            ];
        }
        Facing::NegativeZ => {
            quad_vertices = [
                Vec3::new(1.0, liquid_heights[2], 0.0),
                P100,
                Vec3::new(0.0, liquid_heights[0], 0.0),
                P000,
            ];
        }
        Facing::PositiveZ => {
            quad_vertices = [
                Vec3::new(0.0, liquid_heights[1], 1.0),
                P001,
                Vec3::new(1.0, liquid_heights[3], 1.0),
                P101,
            ];
        }
    };

    vertices.extend(quad_vertices.into_iter().zip(QUAD_UV_2D).map(|(pos, uv)| {
        // Corners are at 0 or 1 in XZ, indexed like `liquid_heights`
        let corner = (pos.x as usize) * 2 + pos.z as usize;
        let waving = if pos.y > 0.0 {
            waving.top[corner]
        } else {
            waving.bottom[corner]
        };
        Vertex {
            position: posf + pos,
            normal,
            tex_uv: uv,
            ao: VertexAo::Own(u8::MAX),
            lighting,
            sky_lighting,
            material_id,
            waving,
            swaying: false,
        }
        .pack()
    }));
}

/// Small deterministic random stream for per-block variation.
struct BlockRng(u32);

impl BlockRng {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_add(0x9e3779b9);
        let mut h = self.0;
        h ^= h >> 16;
        h = h.wrapping_mul(0x7feb352d);
        h ^= h >> 15;
        h = h.wrapping_mul(0x846ca68b);
        h ^ (h >> 16)
    }

    /// Uniform in `[lo, hi)`.
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * (self.next() >> 8) as f32 / (1 << 24) as f32
    }
}

/// Emits an opaque diagonal branch beam anchored inside the adjacent trunk cell and rising into
/// the block, oriented by the cardinal direction stored in `CellInfo::variant`.
fn gen_branch_quads(
    accessor: &ClusterNeighbourhoodAccessor,
    ambient: &AmbientCells,
    pos: &RelativeBlockPos,
    branch: &TexturedBranch,
    vertices: &mut Vec<PackedVertex>,
) {
    let state = accessor.get_block(pos).unwrap();
    let dir = match BranchDir::from_variant(state.variant()) {
        BranchDir::PosX => Vec3::new(1.0, 0.0, 0.0),
        BranchDir::NegX => Vec3::new(-1.0, 0.0, 0.0),
        BranchDir::PosZ => Vec3::new(0.0, 0.0, 1.0),
        BranchDir::NegZ => Vec3::new(0.0, 0.0, -1.0),
    };
    let side0 = Vec3::new(-dir.z, 0.0, dir.x);
    let mut rng = BlockRng(face_variant(pos, 17));
    let sway_side = rng.range(-0.06, 0.06);

    // Lower end sits inside the neighbouring trunk (up to 0.35 blocks across the border, well
    // inside `MAX_MODEL_OVERHANG`) so even `log_medium` trunks join without any gap.
    let p0 = Vec3::new(0.5, -0.04, 0.5) - dir * 0.85;
    let p1 = Vec3::new(0.5, 1.02, 0.5) + side0 * sway_side;
    let mid = (p0 + p1) * 0.5;
    let half_axis = (p1 - p0) * 0.5;
    let axis = half_axis.normalize();
    let side = side0.normalize();
    let perp = axis.cross(&side).normalize();

    let width = branch.geometry.width as f32 / TEXELS_PER_BLOCK as f32;
    let half_w = width * 0.5;
    let (u0, u1) = (0.5 - half_w, 0.5 + half_w);
    let posf: Vec3 = glm::convert(pos.0);
    let lighting = state.regular_light_state().raw();
    let sky_lighting = state.sky_light_state().raw();

    // Emits one outward-facing quad whose strip winding `(v1 - v0) x (v2 - v0)` points along `n`.
    let mut emit = |center: Vec3,
                    u_vec: Vec3,
                    n: Vec3,
                    half_r: f32,
                    u_uv: (f32, f32),
                    v_uv: (f32, f32),
                    material_id: u32| {
        let r = u_vec.normalize().cross(&n).normalize() * half_r;
        let corners = [
            (center - r + u_vec, Vec2::new(u_uv.0, v_uv.0)),
            (center - r - u_vec, Vec2::new(u_uv.0, v_uv.1)),
            (center + r + u_vec, Vec2::new(u_uv.1, v_uv.0)),
            (center + r - u_vec, Vec2::new(u_uv.1, v_uv.1)),
        ];
        vertices.extend(corners.map(|(p, tex_uv)| {
            Vertex {
                position: posf + p,
                normal: n,
                tex_uv,
                ao: VertexAo::Own(ambient.ao_at(p)),
                lighting,
                sky_lighting,
                material_id,
                waving: false,
                swaying: false,
            }
            .pack()
        }));
    };

    // 4 bark sides around the diagonal beam
    for n in [side, -side, perp, -perp] {
        emit(
            mid + n * half_w,
            half_axis,
            n,
            half_w,
            (u0, u1),
            (0.0, 1.0),
            branch.side_material_id,
        );
    }
    // Top and bottom end caps
    emit(
        p1,
        perp * half_w,
        axis,
        half_w,
        (u0, u1),
        (u0, u1),
        branch.end_material_id,
    );
    emit(
        p0,
        -perp * half_w,
        -axis,
        half_w,
        (u0, u1),
        (u0, u1),
        branch.end_material_id,
    );
}

/// Places the hardcoded base quads of the block's stored role and 8-way orientation
/// (`CellInfo::variant`), adding deterministic per-block jitter within each role's bounds.
fn gen_preset_quads(
    accessor: &ClusterNeighbourhoodAccessor,
    ambient: &AmbientCells,
    pos: &RelativeBlockPos,
    presets: &TexturedPresets,
    vertices: &mut Vec<PackedVertex>,
) {
    use std::f32::consts::{FRAC_PI_4, TAU};

    if ambient.is_enclosed() {
        return;
    }

    let state = accessor.get_block(pos).unwrap();
    let fv = FoliageVariant::decode(state.variant());
    let cfg = presets.presets.preset(fv.role);
    let material_id = presets.material(fv.shade);
    let posf: Vec3 = glm::convert(pos.0);
    let mut rng = BlockRng(face_variant(pos, 16));

    let base_yaw = if cfg.free_yaw {
        rng.range(0.0, TAU)
    } else {
        fv.octant as f32 * FRAC_PI_4
    };
    let (dir_x, dir_z) = (base_yaw.cos(), base_yaw.sin());
    // Flip twist sign deterministically by cell parity so neighbouring blocks never skew one way
    let parity = if (pos.0.x + pos.0.y + pos.0.z).rem_euclid(2) == 0 {
        1.0
    } else {
        -1.0
    };
    // Shared per-block height offset breaks horizontal block rows without exceeding `pos_jitter`
    let block_y_jitter = rng.range(-cfg.pos_jitter * 0.6, cfg.pos_jitter * 0.6);
    let quad_y_jitter = cfg.pos_jitter * 0.4;

    for q in cfg.quads {
        let yaw = base_yaw + q.yaw + rng.range(-cfg.yaw_jitter, cfg.yaw_jitter);
        let droop = q.droop + rng.range(-cfg.droop_jitter, cfg.droop_jitter);
        let length =
            (q.length * (1.0 + rng.range(-cfg.size_jitter, cfg.size_jitter))).max(presets.presets.min_length);
        let half = length * 0.5;
        let half_w = half * q.width;

        let out = Vec3::new(yaw.cos(), 0.0, yaw.sin());
        let up = Vec3::new(0.0, droop.sin(), 0.0) - out * droop.cos();
        let right0 = Vec3::new(-out.z, 0.0, out.x);
        let twist = q.twist * parity + rng.range(-QuadPresets::TWIST_JITTER, QuadPresets::TWIST_JITTER);
        let right = right0 * twist.cos() + up.cross(&right0) * twist.sin();

        let center = Vec3::new(
            0.5 - dir_x * q.inward + rng.range(-cfg.pos_jitter, cfg.pos_jitter),
            q.y + block_y_jitter + rng.range(-quad_y_jitter, quad_y_jitter),
            0.5 - dir_z * q.inward + rng.range(-cfg.pos_jitter, cfg.pos_jitter),
        ) - up * (half * q.shift);

        let reach = half * presets.uv_per_block;
        let reach_u = half_w * presets.uv_per_block;
        let (u0, u1) = if rng.next() & 1 == 0 {
            (0.5 - reach_u, 0.5 + reach_u)
        } else {
            (0.5 + reach_u, 0.5 - reach_u)
        };
        let (v0, v1) = (0.5 - reach, 0.5 + reach);

        let corners = [
            (center - right * half_w + up * half, Vec2::new(u0, v0)),
            (center - right * half_w - up * half, Vec2::new(u0, v1)),
            (center + right * half_w + up * half, Vec2::new(u1, v0)),
            (center + right * half_w - up * half, Vec2::new(u1, v1)),
        ]
        .map(|(position, tex_uv)| (position, tex_uv, ambient.ao_at(position)));
        let normal = common::utils::calc_triangle_normal(&corners[0].0, &corners[1].0, &corners[2].0);
        vertices.extend(corners.map(|(position, tex_uv, ao)| {
            Vertex {
                position: posf + position,
                normal,
                tex_uv,
                ao: VertexAo::Own(ao),
                lighting: state.regular_light_state().raw(),
                sky_lighting: state.sky_light_state().raw(),
                material_id,
                waving: false,
                swaying: presets.presets.sway,
            }
            .pack()
        }));
    }
}

/// Pseudo-random number per block face, used to vary the orientation of its texture.
fn face_variant(pos: &RelativeBlockPos, face: u32) -> u32 {
    let mut h = (pos.0.x as u32).wrapping_mul(0x9e3779b1)
        ^ (pos.0.y as u32).wrapping_mul(0x85ebca6b)
        ^ (pos.0.z as u32).wrapping_mul(0xc2b2ae35)
        ^ face.wrapping_mul(0x27d4eb2f);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2c1b3c6d);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297a2d39);
    h ^ (h >> 15)
}

fn gen_block_vertices(
    accessor: &ClusterNeighbourhoodAccessor,
    res_map: &ResourceMapping,
    pos: &RelativeBlockPos,
    liquid_cache: &mut LiquidHeightsCache,
    out: &mut ClusterVertices,
) {
    let ClusterVertices {
        opaque: vertices,
        cutout: vertices_cutout,
        translucent: vertices_translucent,
    } = out;
    let registry = accessor.registry();

    let state = accessor.get_block(pos).unwrap();
    let block = registry.get_block(state.block_id()).unwrap();

    let posf: Vec3 = glm::convert(pos.0);
    let model = res_map.textured_model_for_block(state.block_id());

    let contains_liquid = state.liquid_state().level() > 0;
    let mut liquid_material_id = u16::MAX;
    let mut liquid_heights = [0_f32; 4];
    let mut liquid_waving = LiquidCornerWaving::default();

    // Calculate liquid heights if it is present
    if contains_liquid {
        liquid_material_id = res_map.material_for_liquid(state.liquid_state().liquid_id());
        for x in 0..2 {
            for z in 0..2 {
                let corner = (x * 2 + z) as usize;
                let rel = pos.offset(&glm::vec3(x, 0, z));
                liquid_heights[corner] = calc_liquid_height_cached(accessor, liquid_cache, &rel);
                liquid_waving.top[corner] = liquid_corner_on_surface(&rel, accessor);

                let below = rel.offset(Facing::NegativeY.direction());
                liquid_waving.bottom[corner] = liquid_corner_on_surface(&below, accessor)
                    && calc_liquid_height_cached(accessor, liquid_cache, &below) >= 1.0;
            }
        }
    } else if block.is_model_invisible() {
        // Nothing to render
        return;
    }

    // Quads within the block (plants, foliage, branches) darken where they reach into foliage or walls
    let ambient =
        (model.presets().is_some() || model.branch().is_some() || !model.get_inner_quads().is_empty())
            .then(|| AmbientCells::new(accessor, res_map, pos));

    if let (Some(presets), Some(ambient)) = (model.presets(), &ambient) {
        gen_preset_quads(accessor, ambient, pos, presets, vertices_cutout);
    } else if let (Some(branch), Some(ambient)) = (model.branch(), &ambient) {
        gen_branch_quads(accessor, ambient, pos, branch, vertices);
    }

    // Inner quads inside a block cannot be seen when the same block surrounds it on all sides
    let enclosed_by_same = Facing::DIRECTIONS.iter().all(|dir| {
        accessor
            .get_block(&pos.offset(dir))
            .is_some_and(|neighbour| neighbour.block_id() == state.block_id())
    });

    // Generate inner faces
    if !block.is_model_invisible() && !model.get_inner_quads().is_empty() && !enclosed_by_same {
        // TODO: REMOVE: For inner quads use the light level of the current block
        // let aligned_pos = pos.add_scalar(1);
        // let index = aligned_block_index(&glm::convert_unchecked(aligned_pos));
        // let light_level = intrinsics[index].light_level;

        for quad in model.get_inner_quads() {
            let mut quad_vertices = quad.vertices;
            orient_uvs(&mut quad_vertices, quad.orientation, face_variant(pos, 6));
            let normal = common::utils::calc_triangle_normal(
                &quad_vertices[0].position,
                &quad_vertices[1].position,
                &quad_vertices[2].position,
            );

            // Quads inside the block are lit by the block's own cell: sampling a neighbour would
            // make them black next to walls. Filled cells around a vertex darken it softly.
            let ambient = ambient.as_ref().unwrap();
            for vert in &mut quad_vertices {
                vert.ao = VertexAo::Own(ambient.ao_at(vert.position));
                vert.lighting = state.regular_light_state().raw();
                vert.sky_lighting = state.sky_light_state().raw();
            }

            for v in &mut quad_vertices {
                v.position += posf;
                v.normal = normal;
            }

            if quad.opacity != Opacity::Translucent {
                let target = if quad.opacity == Opacity::Cutout || model.is_two_sided() {
                    &mut *vertices_cutout
                } else {
                    &mut *vertices
                };
                target.extend(quad_vertices.map(|v| v.pack()));
            } else {
                vertices_translucent.extend(quad_vertices.map(|v| v.pack()));
                // Blended quads are drawn with back-face culling, so the back needs its own quad
                if model.is_two_sided() {
                    vertices_translucent.extend([2, 3, 0, 1].map(|i| {
                        let mut v = quad_vertices[i];
                        v.normal = -normal;
                        v.pack()
                    }));
                }
            }
        }
    }

    // Generate side faces
    for i in 0..6 {
        let facing = Facing::from_u8(i as u8);
        let rel_pos = pos.offset(facing.direction());
        let rel_cell = accessor.get_block(&rel_pos);

        // Render liquid if present
        if let Some(rel_cell) = rel_cell {
            let rel_block = registry.get_block(rel_cell.block_id()).unwrap();
            let rel_occludes = rel_block.occluder().occludes_side(facing.mirror());

            // Render liquid quad if liquid is present
            if contains_liquid
                && (rel_cell.liquid_state().level() == 0
                    || (facing == Facing::NegativeY && !rel_cell.liquid_state().is_max())
                    || (facing == Facing::PositiveY && !state.liquid_state().is_max()))
            {
                // Add respective liquid quad
                construct_liquid_quad(
                    &posf,
                    liquid_material_id,
                    &liquid_heights,
                    &liquid_waving,
                    facing,
                    state.regular_light_state(),
                    state.sky_light_state(),
                    vertices_translucent,
                );
            }

            // Do not emit face if this side is fully occluded by neighbouring block
            if rel_occludes {
                continue;
            }

            if block.is_model_invisible() {
                // The model is invisible, skip further rendering
                continue;
            }

            // Do not emit face if certain conditions are met
            if model.merge_enabled() {
                if state.block_id() == rel_cell.block_id() && model.side_shapes_equality()[facing.axis_idx()]
                {
                    // Side faces are of the same shape
                    continue;
                } else {
                    let rel_model = res_map.textured_model_for_block(rel_cell.block_id());
                    if model
                        .first_side_quad_vsorted(facing)
                        .cmp_ordered(rel_model.first_side_quad_vsorted(facing.mirror()))
                    {
                        // `model` and `rel_model` have side quad of the same shape
                        continue;
                    }
                }
            }
        }

        if block.is_model_invisible() {
            // do not render side faces
            continue;
        }

        // Render model side faces
        for quad in model.get_quads_by_facing(facing) {
            let mut quad_vertices = quad.vertices;
            orient_uvs(&mut quad_vertices, quad.orientation, face_variant(pos, i as u32));

            let normal = common::utils::calc_triangle_normal(
                &quad_vertices[0].position,
                &quad_vertices[1].position,
                &quad_vertices[2].position,
            );

            let [regular_lighting, sky_lighting] = calc_quad_lighting(accessor, pos, &quad_vertices, facing);

            for ((v, regular_light), sky_light) in
                quad_vertices.iter_mut().zip(regular_lighting).zip(sky_lighting)
            {
                let ao = calculate_ao(accessor, pos, &v.position, facing);
                v.position += posf;
                v.normal = normal;
                v.ao = VertexAo::Own(ao * AO_STEP);
                v.lighting = regular_light;
                v.sky_lighting = sky_light;
            }

            // The triangles share the diagonal 1-2
            if diagonal_through_first_corner(&quad_vertices) {
                let vc = quad_vertices;
                quad_vertices[1] = vc[0];
                quad_vertices[3] = vc[1];
                quad_vertices[0] = vc[2];
                quad_vertices[2] = vc[3];
            }
            // Every vertex carries the AO of all 4 corners: the pixel shader blends them over the
            // whole quad, so the corners fade out softly and the diagonal does not show.
            // With 1-2 as the diagonal, corner i lies at (i & 1, i >> 1) of the quad.
            let levels = quad_vertices
                .iter()
                .enumerate()
                .fold(0u8, |levels, (i, v)| levels | (v.ao.own() / AO_STEP) << (2 * i));
            for (i, v) in quad_vertices.iter_mut().enumerate() {
                v.ao = VertexAo::Quad {
                    levels,
                    corner: i as u8,
                };
            }

            let vertices_vec = match quad.opacity {
                Opacity::Translucent => &mut *vertices_translucent,
                Opacity::Cutout => &mut *vertices_cutout,
                Opacity::Opaque => &mut *vertices,
            };

            vertices_vec.extend(quad_vertices.map(|v| v.pack()));
        }
    }
}

/// Vertices of the meshes of the accessor's center cluster.
pub(crate) fn cluster_vertices(
    accessor: &ClusterNeighbourhoodAccessor,
    res_map: &ResourceMapping,
) -> ClusterVertices {
    let mut out = ClusterVertices::default();
    let mut liquid_cache = LiquidHeightsCache::default();

    for x in 0..RawCluster::SIZE {
        for y in 0..RawCluster::SIZE {
            for z in 0..RawCluster::SIZE {
                let pos = I32Vec3::new(x as i32, y as i32, z as i32);
                gen_block_vertices(
                    accessor,
                    res_map,
                    &RelativeBlockPos(pos),
                    &mut liquid_cache,
                    &mut out,
                );
            }
        }
    }
    out
}

impl ClusterMeshBuilder for ClusterNeighbourhoodAccessor {
    fn build_mesh(&self, device: &Arc<vkw::Device>, res_map: &ResourceMapping) -> ClusterMeshes {
        let vertices = cluster_vertices(self, res_map);

        let mesh = |vertices: &[PackedVertex]| {
            let indices: Vec<u32> = (0..vertices.len() as u32 / 4)
                .flat_map(|quad| [0, 2, 1, 2, 3, 1].map(|i| quad * 4 + i))
                .collect();
            device
                .create_vertex_mesh(VAttributes::Slice(vertices), Some(&indices))
                .unwrap()
        };

        ClusterMeshes {
            opaque: mesh(&vertices.opaque),
            cutout: mesh(&vertices.cutout),
            translucent: mesh(&vertices.translucent),
        }
    }
}

#[cfg(test)]
mod ambient_tests {
    use super::*;

    /// Cells filled (with foliage) where `filled(offset)` says so.
    fn cells(filled: impl Fn(I32Vec3) -> bool) -> AmbientCells {
        let filled = |i| filled(AmbientCells::offset(i));
        AmbientCells {
            cells: std::array::from_fn(|i| filled(i) as u8 as f32),
            hiding: (0..27).filter(|&i| filled(i)).fold(0, |mask, i| mask | 1 << i),
        }
    }

    #[test]
    fn enclosed_foliage_is_detected() {
        assert!(cells(|_| true).is_enclosed());
        // Any open neighbour (even a diagonal corner) keeps the block visible
        assert!(!cells(|d| d != I32Vec3::new(1, 1, 1)).is_enclosed());
        assert!(!cells(|d| d != I32Vec3::new(0, 1, 0)).is_enclosed());
        assert!(!cells(|d| d == I32Vec3::zeros()).is_enclosed());
    }

    #[test]
    fn corners_inside_foliage_are_dark() {
        let all = cells(|_| true);
        assert_eq!(all.ao_at(Vec3::new(0.5, 0.5, 0.5)), 0);
        assert_eq!(all.ao_at(Vec3::new(-0.2, 1.3, 0.9)), 0);
    }

    #[test]
    fn flat_outside_is_lit_and_darkens_inwards() {
        // The block and everything below and beside it: the top of a crown
        let crown = cells(|d| d.y <= 0);
        assert_eq!(crown.ao_at(Vec3::new(0.3, 1.0, 0.7)), 255);
        assert_eq!(crown.ao_at(Vec3::new(0.3, 1.2, 0.7)), 255);
        assert_eq!(crown.ao_at(Vec3::new(0.3, 0.5, 0.7)), 0);
        let half_way = crown.ao_at(Vec3::new(0.3, 0.75, 0.7));
        assert!(half_way > 100 && half_way < 155, "{half_way}");
    }

    #[test]
    fn a_lone_block_is_lit_at_its_corners() {
        let lone = cells(|d| d == I32Vec3::zeros());
        assert_eq!(lone.ao_at(Vec3::new(1.0, 1.0, 0.0)), 255);
        assert_eq!(lone.ao_at(Vec3::new(1.2, -0.2, 1.1)), 255);
    }
}

#[cfg(test)]
mod light_tests {
    use super::*;

    fn cell(regular: u8, sky: u8) -> CellLight {
        Some([
            LightLevel::from_intensity(regular),
            LightLevel::from_intensity(sky),
        ])
    }

    fn vertex(light: u8) -> Vertex {
        Vertex {
            lighting: LightLevel::from_intensity(light).raw(),
            ..Default::default()
        }
    }

    #[test]
    fn unlit_cells_count_the_same_for_every_face_around_a_corner() {
        // Where light ends: one of the 4 cells around the corner is lit, three hold no light.
        // Each face around the corner has another of them in front of it.
        let cells = [cell(1, 0), cell(0, 0), cell(0, 0), cell(0, 0)];
        for base in 0..4 {
            let [regular, sky] = blend_corner_light(
                cells[base],
                cells[(base + 1) % 4],
                cells[(base + 3) % 4],
                cells[(base + 2) % 4],
            );
            assert_eq!(regular, Vec3::from_element(0.25));
            assert_eq!(sky, Vec3::zeros());
        }
    }

    #[test]
    fn cells_without_light_count_as_the_cell_in_front() {
        // At the foot of a wall
        let [regular, sky] = blend_corner_light(cell(8, 20), None, cell(8, 20), None);
        assert_eq!(regular, Vec3::from_element(8.0));
        assert_eq!(sky, Vec3::from_element(20.0));
        // Light behind two walls does not reach the face
        let [regular, _] = blend_corner_light(cell(8, 0), None, None, cell(31, 0));
        assert_eq!(regular, Vec3::from_element(8.0));
        // Past one wall it does
        let [regular, _] = blend_corner_light(cell(8, 0), None, cell(8, 0), cell(16, 0));
        assert_eq!(regular, Vec3::from_element(10.0));
    }

    #[test]
    fn diagonal_runs_between_corners_with_similar_light() {
        // Where light ends (one lit corner) and where it saturates (one darker corner), the
        // diagonal does not go through the odd corner
        for odd in 0..4 {
            for (others, odd_light) in [(0, 1), (31, 30)] {
                let mut quad = [vertex(others); 4];
                quad[odd] = vertex(odd_light);
                assert_eq!(diagonal_through_first_corner(&quad), odd == 1 || odd == 2);
            }
        }
        // A ridge of light stays a ridge
        let ridge = [vertex(5), vertex(4), vertex(4), vertex(5)];
        assert!(diagonal_through_first_corner(&ridge));
        // Equal light: the brighter (less occluded) diagonal
        let mut occluded = [vertex(5); 4];
        occluded[1].ao = VertexAo::Own(255);
        occluded[2].ao = VertexAo::Own(255);
        assert!(!diagonal_through_first_corner(&occluded));
        occluded.swap(0, 1);
        occluded.swap(2, 3);
        assert!(diagonal_through_first_corner(&occluded));
    }
}
