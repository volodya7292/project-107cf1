use crate::rendering::texture_material::Opacity;
use crate::rendering::textured_block_model::{
    PackedVertex, QuadTexUV, TexturedFoliage, TexturedGround, TexturedPlant, Vertex, VertexAo, orient_uvs,
};
use crate::resource_mapping::ResourceMapping;
use base::overworld::accessor::ClusterNeighbourhoodAccessor;
use base::overworld::block_appearance::FoliageVariant;
use base::overworld::branch_shape::{BranchShape, Piece};
use base::overworld::facing::Facing;
use base::overworld::light_state::LightLevel;
use base::overworld::liquid_state::LiquidState;
use base::overworld::plant_shape::MAX_PLANT_HEIGHT;
use base::overworld::position::RelativeBlockPos;
use base::overworld::raw_cluster::BlockDataImpl;
use base::overworld::raw_cluster::RawCluster;
use base::procedural_texture::{Margin, TEXELS_PER_BLOCK};
use base::registry::Registry;
use common::glm;
use common::glm::{I32Vec3, Vec2, Vec3};
use engine::module::main_renderer::VertexMesh;
use engine::module::main_renderer::vertex_mesh::{VAttributes, VertexMeshCreate};
use engine::vkw;
use smallvec::SmallVec;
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

/// The cubes of a cluster and the ring of blocks around it.
struct CubeGrid {
    /// Whether the block fills its whole cell.
    is_cube: Vec<bool>,
    /// Block ids; `u16::MAX` where nothing is loaded.
    blocks: Vec<u16>,
}

impl CubeGrid {
    const SIDE: i32 = RawCluster::SIZE as i32 + 2;

    fn new(accessor: &ClusterNeighbourhoodAccessor) -> Self {
        let registry = accessor.registry();
        let range = -1..Self::SIDE - 1;
        let mut is_cube = Vec::with_capacity(Self::SIDE.pow(3) as usize);
        let mut blocks = Vec::with_capacity(is_cube.capacity());
        for x in range.clone() {
            for y in range.clone() {
                for z in range.clone() {
                    let cell = accessor.get_block(&RelativeBlockPos(I32Vec3::new(x, y, z)));
                    let id = cell.map(|cell| cell.block_id());
                    blocks.push(id.unwrap_or(u16::MAX));
                    is_cube.push(id.is_some_and(|id| registry.get_block(id).unwrap().occluder().is_full()));
                }
            }
        }
        Self { is_cube, blocks }
    }

    fn index(pos: I32Vec3) -> usize {
        let p = pos.add_scalar(1);
        ((p.x * Self::SIDE + p.y) * Self::SIDE + p.z) as usize
    }

    fn is_cube(&self, pos: I32Vec3) -> bool {
        self.is_cube[Self::index(pos)]
    }

    /// Whether the block and the 6 blocks next to it are cubes, so that nothing of it shows.
    fn is_buried(&self, pos: I32Vec3) -> bool {
        const STEPS: [usize; 3] = [
            (CubeGrid::SIDE * CubeGrid::SIDE) as usize,
            CubeGrid::SIDE as usize,
            1,
        ];
        let i = Self::index(pos);
        self.is_cube[i]
            && STEPS
                .iter()
                .all(|step| self.is_cube[i - step] && self.is_cube[i + step])
    }

    /// Ambient occlusion level at the vertex `vertex_pos` (relative to the block) of a quad on the
    /// `facing` side of the block at `pos`: 3 when nothing occludes, one step lower for each cube
    /// beside and diagonal to the cell in front of the side, and 0 when there are cubes on both sides
    /// (the diagonal one is hidden then).
    fn vertex_ao(&self, pos: I32Vec3, vertex_pos: &Vec3, facing: Facing) -> u8 {
        let front = pos + facing.direction();
        let outward = |axis: usize| {
            let mut dir = I32Vec3::zeros();
            dir[axis] = if vertex_pos[axis] > 0.5 { 1 } else { -1 };
            dir
        };
        let axis = facing.axis_idx();
        let (side_a, side_b) = (outward((axis + 1) % 3), outward((axis + 2) % 3));
        let (a, b) = (self.is_cube(front + side_a), self.is_cube(front + side_b));
        if a && b {
            return 0;
        }
        3 - (a as u8 + b as u8 + self.is_cube(front + side_a + side_b) as u8)
    }

    /// Id and materials of the block at `pos` if it is ground with nothing on it.
    fn open_ground<'r>(
        &self,
        pos: I32Vec3,
        res_map: &'r ResourceMapping,
    ) -> Option<(u16, &'r TexturedGround)> {
        if !self.is_cube(pos) || self.is_cube(pos + Facing::PositiveY.direction()) {
            return None;
        }
        let id = self.blocks[Self::index(pos)];
        Some((id, res_map.textured_model_for_block(id).ground()?))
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
            let foliage = model.foliage().is_some();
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

    /// Whether the six cells next to the block hide it. What shows through at its edges looks like
    /// the leaves in front of it.
    fn is_enclosed(&self) -> bool {
        const BESIDE: u32 = 1 << 4 | 1 << 10 | 1 << 12 | 1 << 14 | 1 << 16 | 1 << 22;
        self.hiding & BESIDE == BESIDE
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

/// Regular and sky light on a side of a block, blended from the cells in front of it
/// ([`blend_corner_light`]).
struct SideLight {
    /// At the corners of the side: bit 0 of the index is the coordinate along the first of `axes`,
    /// bit 1 along the second.
    corners: [[Vec3; 2]; 4],
    axes: [usize; 2],
}

impl SideLight {
    fn new(accessor: &ClusterNeighbourhoodAccessor, block_pos: &RelativeBlockPos, facing: Facing) -> Self {
        let axes = [[1, 2], [0, 2], [0, 1]][facing.axis_idx()];
        // The negative directions of the axes, then the positive ones
        let sides: [I32Vec3; 4] = std::array::from_fn(|i| {
            let mut dir = I32Vec3::zeros();
            dir[axes[i % 2]] = if i < 2 { -1 } else { 1 };
            dir
        });

        // Side quads lie in the plane of the side, also those of blocks that do not fill their cell.
        // All others count as inner quads, which the block's own cell lights.
        let rel_pos = block_pos.offset(facing.direction());

        let base = cell_light(accessor, &rel_pos);
        let side: [CellLight; 4] = std::array::from_fn(|i| cell_light(accessor, &rel_pos.offset(&sides[i])));
        // Between side `i` and the next one
        let corner: [CellLight; 4] = std::array::from_fn(|i| {
            cell_light(accessor, &rel_pos.offset(&sides[i]).offset(&sides[(i + 1) % 4]))
        });

        Self {
            corners: [
                blend_corner_light(base, side[0], side[1], corner[0]),
                blend_corner_light(base, side[1], side[2], corner[1]),
                blend_corner_light(base, side[3], side[0], corner[3]),
                blend_corner_light(base, side[2], side[3], corner[2]),
            ],
            axes,
        }
    }

    /// Packed regular and sky light at `p`, relative to the block.
    fn at(&self, p: &Vec3) -> [u16; 2] {
        let [i, j] = self.axes.map(|axis| p[axis]);
        let weights = [(1.0 - i) * (1.0 - j), i * (1.0 - j), (1.0 - i) * j, i * j];
        [0, 1].map(|ty| {
            let levels: Vec3 = (0..4).map(|c| self.corners[c][ty] * weights[c]).sum();
            // Rounded down; the margin keeps whole levels whole
            let max = LightLevel::MAX_COMPONENT_VALUE as f32;
            LightLevel::from_vec(levels.map(|c| (c + 1e-3).clamp(0.0, max) as u8)).raw()
        })
    }
}

/// See [`CellLight`].
fn cell_light(accessor: &ClusterNeighbourhoodAccessor, pos: &RelativeBlockPos) -> CellLight {
    let cell = accessor.get_block(pos)?;
    accessor
        .registry()
        .get_block(cell.block_id())
        .unwrap()
        .can_pass_light()
        .then(|| [cell.regular_light_state(), cell.sky_light_state()])
}

/// The liquid at a corner that up to four blocks share.
#[derive(Copy, Clone, Default)]
struct LiquidCorner {
    height: f32,
    /// One of the blocks keeps liquid out.
    on_shore: bool,
}

// `+ 1` in height is not needed
type LiquidCornersCache =
    Box<[[[Option<LiquidCorner>; RawCluster::SIZE + 1]; RawCluster::SIZE]; RawCluster::SIZE + 1]>;

/// Calculates liquid height in range \[0..25]\[0..24]\[0..25]
/// where XZ coords are quad vertices and Y coord is a particular block.
fn calc_liquid_corner(
    pos: &RelativeBlockPos,
    accessor: &ClusterNeighbourhoodAccessor,
    registry: &Registry,
) -> LiquidCorner {
    let mut height_sum = 0_u32;
    let mut count = 0_u32;
    let mut on_shore = false;

    'outer: for i in -1..=0_i32 {
        for j in -1..=0_i32 {
            let rel_pos = pos.offset(&glm::vec3(i, 0, j));
            let Some(rel_data) = accessor.get_block(&rel_pos) else {
                continue;
            };

            let rel_liquid = rel_data.liquid_state();
            let rel_block = registry.get_block(rel_data.block_id()).unwrap();

            if !rel_block.can_pass_liquid() {
                on_shore = true;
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
                break 'outer;
            }

            height_sum += rel_liquid.level() as u32;
            count += 1;
        }
    }

    LiquidCorner {
        height: height_sum as f32 / (count * LiquidState::MAX_LEVEL as u32) as f32,
        on_shore,
    }
}

fn calc_liquid_corner_cached(
    accessor: &ClusterNeighbourhoodAccessor,
    cache: &mut LiquidCornersCache,
    pos: &RelativeBlockPos,
) -> LiquidCorner {
    let registry = accessor.registry();
    if pos.0.y < 0 {
        // Corners below the cluster are only asked for by its bottom layer
        return calc_liquid_corner(pos, accessor, registry);
    }
    let entry = &mut cache[pos.0.x as usize][pos.0.y as usize][pos.0.z as usize];
    // Use a cache to reduce the number of calculations by a factor of ~4
    *entry.get_or_insert_with(|| calc_liquid_corner(pos, accessor, registry))
}

/// Whether the top corner at `pos` (same layout as [calc_liquid_corner]) belongs to a free liquid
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

/// `from_below`: the surface is seen from inside of the liquid too.
fn construct_liquid_quad(
    posf: &Vec3,
    material_id: u16,
    corners: &[LiquidCorner; 4],
    waving: &LiquidCornerWaving,
    facing: Facing,
    from_below: bool,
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
                Vec3::new(0.0, corners[1].height, 1.0),
                Vec3::new(1.0, corners[3].height, 1.0),
                Vec3::new(0.0, corners[0].height, 0.0),
                Vec3::new(1.0, corners[2].height, 0.0),
            ];
            normal =
                common::utils::calc_triangle_normal(&quad_vertices[0], &quad_vertices[1], &quad_vertices[2]);
        }
        Facing::NegativeX => {
            quad_vertices = [
                Vec3::new(0.0, corners[0].height, 0.0),
                P000,
                Vec3::new(0.0, corners[1].height, 1.0),
                P001,
            ];
        }
        Facing::PositiveX => {
            quad_vertices = [
                Vec3::new(1.0, corners[3].height, 1.0),
                P101,
                Vec3::new(1.0, corners[2].height, 0.0),
                P100,
            ];
        }
        Facing::NegativeZ => {
            quad_vertices = [
                Vec3::new(1.0, corners[2].height, 0.0),
                P100,
                Vec3::new(0.0, corners[0].height, 0.0),
                P000,
            ];
        }
        Facing::PositiveZ => {
            quad_vertices = [
                Vec3::new(0.0, corners[1].height, 1.0),
                P001,
                Vec3::new(1.0, corners[3].height, 1.0),
                P101,
            ];
        }
    };

    // The surface holds where the shore is in place of ambient occlusion, for the foam: level 0 at
    // corners on the shore, 3 at the others
    let corner_of = |pos: &Vec3| (pos.x as usize) * 2 + pos.z as usize;
    let levels = (0..4).fold(0, |levels, i| {
        levels | (!corners[corner_of(&quad_vertices[i])].on_shore as u8 * 3) << (2 * i)
    });

    let quad: [PackedVertex; 4] = std::array::from_fn(|i| {
        let pos = quad_vertices[i];
        // Corners are at 0 or 1 in XZ, indexed like `corners`
        let corner = corner_of(&pos);
        let (y, waving) = if pos.y > 0.0 {
            (pos.y, waving.top[corner])
        } else {
            (0.0, waving.bottom[corner])
        };
        Vertex {
            position: posf + Vec3::new(pos.x, y, pos.z),
            normal,
            tex_uv: QUAD_UV_2D[i],
            ao: if facing == Facing::PositiveY {
                let i = i as u8;
                VertexAo::Face {
                    levels,
                    at: [i & 1, i >> 1].map(|c| c * 2),
                }
            } else {
                VertexAo::Own(u8::MAX)
            },
            lighting,
            sky_lighting,
            material_id,
            waving,
            swaying: false,
            overlay: false,
        }
        .pack()
    });
    vertices.extend(quad);
    if from_below {
        // The same surface, wound the other way round
        vertices.extend([quad[1], quad[0], quad[3], quad[2]]);
    }
}

/// Emits the piece of a branch with bark all around.
fn gen_branch_quads(
    state: &impl BlockDataImpl,
    ambient: &AmbientCells,
    pos: &RelativeBlockPos,
    material_id: u32,
    vertices: &mut Vec<PackedVertex>,
) {
    let posf: Vec3 = glm::convert(pos.0);
    let texel = 1.0 / TEXELS_PER_BLOCK as f32;
    let mut choice = face_variant(pos, 17);

    let Piece { min, max, along } = BranchShape::from_variant(state.variant()).piece();
    let (middle, size) = ((min + max) * 0.5, max - min);

    for side in 0..6 {
        let (axis, sign) = (side / 2, if side % 2 == 0 { 1.0 } else { -1.0 });
        let out = Vec3::ith(axis, sign);
        // The texture's height runs along the bark, on the ends in any direction
        let up_axis = if axis == along { (axis + 1) % 3 } else { along };
        let up = Vec3::ith(up_axis, size[up_axis] * 0.5);
        let right = up.normalize().cross(&out);
        let (width, height) = (right.abs().dot(&size), size[up_axis]);
        let right = right * (width * 0.5);
        let center = middle + out * (size[axis] * 0.5);

        // A part of the bark that differs from side to side
        choice = choice.rotate_left(5).wrapping_mul(0x9e3779b1);
        let free_texels = TEXELS_PER_BLOCK.saturating_sub((width / texel).round() as u32);
        let u0 = ((choice >> 16) % (free_texels + 1)) as f32 * texel;
        let corners = [
            (center - right + up, Vec2::new(u0, 0.0)),
            (center - right - up, Vec2::new(u0, height)),
            (center + right + up, Vec2::new(u0 + width, 0.0)),
            (center + right - up, Vec2::new(u0 + width, height)),
        ];
        vertices.extend(corners.map(|(p, tex_uv)| {
            Vertex {
                position: posf + p,
                normal: out,
                tex_uv,
                ao: VertexAo::Own(ambient.ao_at(p)),
                lighting: state.regular_light_state().raw(),
                sky_lighting: state.sky_light_state().raw(),
                material_id,
                waving: false,
                swaying: false,
                overlay: false,
            }
            .pack()
        }));
    }
}

/// Emits the leaves of a block. Which way they look is stored in its variant.
fn gen_foliage_quads(
    state: &impl BlockDataImpl,
    ambient: &AmbientCells,
    pos: &RelativeBlockPos,
    foliage: &TexturedFoliage,
    vertices: &mut Vec<PackedVertex>,
) {
    if ambient.is_enclosed() {
        return;
    }
    let variant = FoliageVariant::decode(state.variant());
    let posf: Vec3 = glm::convert(pos.0);
    let is_odd = pos.0.x + pos.0.y + pos.0.z & 1;
    let choice = face_variant(pos, 16) & !1 | is_odd as u32;

    for quad in foliage.shape.quads(variant.role, variant.octant, choice) {
        vertices.extend((0..4).map(|i| {
            Vertex {
                position: posf + quad.corners[i],
                normal: quad.normal,
                tex_uv: quad.tex_uv[i],
                ao: VertexAo::Own(ambient.ao_at(quad.corners[i])),
                lighting: state.regular_light_state().raw(),
                sky_lighting: state.sky_light_state().raw(),
                material_id: foliage.material(variant.shade),
                waving: false,
                swaying: true,
                overlay: false,
            }
            .pack()
        }));
    }
}

/// Places the quads of a plant. They look the same whatever is beside them: only the shader darkens
/// them, by their height above the root.
fn gen_plant_quads(
    state: &impl BlockDataImpl,
    pos: &RelativeBlockPos,
    plant: &TexturedPlant,
    vertices: &mut Vec<PackedVertex>,
) {
    let posf: Vec3 = glm::convert(pos.0);
    for quad in plant.shape.quads(face_variant(pos, 6)) {
        vertices.extend((0..4).map(|i| {
            let corner = quad.corners[i];
            let height = (corner.y / MAX_PLANT_HEIGHT).clamp(0.0, 1.0);
            Vertex {
                position: posf + corner,
                // Lit like the ground, so quads in different directions look the same
                normal: Vec3::y(),
                tex_uv: quad.tex_uv[i],
                ao: VertexAo::Height((height * u8::MAX as f32).round() as u8),
                lighting: state.regular_light_state().raw(),
                sky_lighting: state.sky_light_state().raw(),
                material_id: plant.material_id,
                waving: false,
                swaying: true,
                overlay: false,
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

/// The mesh for quads whose material has this opacity.
fn target_of(out: &mut ClusterVertices, opacity: Opacity) -> &mut Vec<PackedVertex> {
    match opacity {
        Opacity::Translucent => &mut out.translucent,
        Opacity::Cutout => &mut out.cutout,
        Opacity::Opaque => &mut out.opaque,
    }
}

/// Emits a quad; its triangles share the diagonal with the most even light.
fn push_quad(vertices: &mut Vec<PackedVertex>, mut quad: [Vertex; 4]) {
    // The triangles share the diagonal 1-2
    if diagonal_through_first_corner(&quad) {
        quad = [2, 0, 3, 1].map(|i| quad[i]);
    }
    vertices.extend(quad.map(|v| v.pack()));
}

/// Draws the ground beside a block of ground over the edges of its top, in the same plane, where it
/// lies as high and ranks higher. `top` is the quad on top of the block, with its `light`.
fn gen_ground_margins(
    cubes: &CubeGrid,
    res_map: &ResourceMapping,
    pos: &RelativeBlockPos,
    top: &[Vertex; 4],
    light: &SideLight,
    vertices: &mut Vec<PackedVertex>,
) {
    let Some((_, own)) = cubes.open_ground(pos.0, res_map) else {
        return;
    };
    // Along the width and the height of the texture
    let edges = [2, 1].map(|i: usize| top[i].position - top[0].position);
    let steps = edges.map(|edge| edge.map(|c| c.round() as i32));
    // Ground around, by the steps along the edges
    let around: [[Option<(u16, &TexturedGround)>; 3]; 3] = std::array::from_fn(|s| {
        std::array::from_fn(|t| {
            let step = steps[0] * (s as i32 - 1) + steps[1] * (t as i32 - 1);
            cubes.open_ground(pos.0 + step, res_map)
        })
    });
    let mut higher: SmallVec<[(u8, u16, [u32; Margin::COUNT]); 4]> = around
        .iter()
        .flatten()
        .flatten()
        .filter(|(_, ground)| ground.rank > own.rank)
        .filter_map(|(id, ground)| Some((ground.rank, *id, ground.margins?)))
        .collect();
    // The highest is drawn last
    higher.sort_unstable();
    higher.dedup();
    if higher.is_empty() {
        return;
    }

    let posf: Vec3 = glm::convert(pos.0);
    let VertexAo::Face { levels, .. } = top[0].ao else {
        unreachable!("sides of cubes have the ambient occlusion of a face");
    };
    let tex_uv = QuadTexUV::default().corners();
    // At a point of the top, in halves of its edges
    let vertex = |[s, t]: [u8; 2], material_id: u32| {
        let along = [s, t].map(|v| v as f32 * 0.5);
        let position = top[0].position + edges[0] * along[0] + edges[1] * along[1];
        let [lighting, sky_lighting] = light.at(&(position - posf));
        Vertex {
            position,
            tex_uv: tex_uv[0] + (tex_uv[2] - tex_uv[0]) * along[0] + (tex_uv[1] - tex_uv[0]) * along[1],
            ao: VertexAo::Face { levels, at: [t, s] },
            lighting,
            sky_lighting,
            material_id,
            overlay: true,
            ..top[0]
        }
    };

    // Each quarter has other neighbours. All quads over a quarter have the same corners and so the
    // same depths: the last one shows.
    for [right, bottom] in [[false, false], [false, true], [true, false], [true, true]] {
        let (s, t) = (right as usize * 2, bottom as usize * 2);
        for (_, id, margins) in &higher {
            let is_same = |s: usize, t: usize| around[s][t].is_some_and(|(other, _)| other == *id);
            let (beside_s, beside_t) = (is_same(s, 1), is_same(1, t));
            // Where one of the two sides is a wall or a drop, no strip leads up to the corner
            let reached = around[s][1].is_some() && around[1][t].is_some();
            let across = is_same(s, t) && reached && !beside_s && !beside_t;

            let shown = [
                (beside_t, Margin::Rows),
                (beside_s, Margin::Columns),
                (across, Margin::Corner { right, bottom }),
            ];
            for (_, margin) in shown.into_iter().filter(|(is_shown, _)| *is_shown) {
                let first = [right as u8, bottom as u8];
                let corner = |i: u8| [first[0] + (i >> 1), first[1] + (i & 1)];
                let quad = [0, 1, 2, 3].map(|i| vertex(corner(i), margins[margin.index()]));
                push_quad(vertices, quad);
            }
        }
    }
}

fn gen_block_vertices(
    accessor: &ClusterNeighbourhoodAccessor,
    res_map: &ResourceMapping,
    pos: &RelativeBlockPos,
    cubes: &CubeGrid,
    liquid_cache: &mut LiquidCornersCache,
    out: &mut ClusterVertices,
) {
    if cubes.is_buried(pos.0) {
        return;
    }
    let registry = accessor.registry();

    let state = accessor.get_block(pos).unwrap();
    let block = registry.get_block(state.block_id()).unwrap();

    let posf: Vec3 = glm::convert(pos.0);
    let model = res_map.textured_model_for_block(state.block_id());

    let contains_liquid = state.liquid_state().level() > 0;
    let mut liquid_material_id = u16::MAX;
    let mut liquid_corners = [LiquidCorner::default(); 4];
    let mut liquid_waving = LiquidCornerWaving::default();

    // Calculate liquid heights if it is present
    if contains_liquid {
        liquid_material_id = res_map.material_for_liquid(state.liquid_state().liquid_id());
        for x in 0..2 {
            for z in 0..2 {
                let corner = (x * 2 + z) as usize;
                let rel = pos.offset(&glm::vec3(x, 0, z));
                liquid_corners[corner] = calc_liquid_corner_cached(accessor, liquid_cache, &rel);
                liquid_waving.top[corner] = liquid_corner_on_surface(&rel, accessor);

                let below = rel.offset(Facing::NegativeY.direction());
                liquid_waving.bottom[corner] = liquid_corner_on_surface(&below, accessor)
                    && calc_liquid_corner_cached(accessor, liquid_cache, &below).height >= 1.0;
            }
        }
    } else if block.is_model_invisible() {
        // Nothing to render
        return;
    }

    // Quads within the block (foliage, branches) darken where they reach into foliage or walls
    let has_dimmed_quads =
        model.foliage().is_some() || model.branch().is_some() || !model.get_inner_quads().is_empty();
    let ambient = has_dimmed_quads.then(|| AmbientCells::new(accessor, res_map, pos));

    if let (Some(foliage), Some(ambient)) = (model.foliage(), &ambient) {
        gen_foliage_quads(&state, ambient, pos, foliage, &mut out.cutout);
    } else if let (Some(bark), Some(ambient)) = (model.branch(), &ambient) {
        gen_branch_quads(&state, ambient, pos, bark, &mut out.opaque);
    } else if let Some(plant) = model.plant() {
        gen_plant_quads(&state, pos, plant, &mut out.cutout);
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
            for vert in &mut quad_vertices {
                let ao = ambient
                    .as_ref()
                    .map_or(u8::MAX, |cells| cells.ao_at(vert.position));
                vert.ao = VertexAo::Own(ao);
                vert.lighting = state.regular_light_state().raw();
                vert.sky_lighting = state.sky_light_state().raw();
            }

            for v in &mut quad_vertices {
                v.position += posf;
                v.normal = normal;
            }

            target_of(out, quad.opacity).extend(quad_vertices.map(|v| v.pack()));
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
                    &liquid_corners,
                    &liquid_waving,
                    facing,
                    facing == Facing::PositiveY && !rel_occludes,
                    state.regular_light_state(),
                    state.sky_light_state(),
                    &mut out.translucent,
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
        let quads = model.get_quads_by_facing(facing);
        if quads.is_empty() {
            continue;
        }
        let light = SideLight::new(accessor, pos, facing);
        for quad in quads {
            let mut quad_vertices = quad.vertices;
            orient_uvs(&mut quad_vertices, quad.orientation, face_variant(pos, i as u32));

            let normal = common::utils::calc_triangle_normal(
                &quad_vertices[0].position,
                &quad_vertices[1].position,
                &quad_vertices[2].position,
            );
            // Every vertex carries the AO of all 4 corners: the pixel shader blends them over the
            // whole quad, so the corners fade out softly and the diagonal does not show.
            let levels = quad_vertices.iter().enumerate().fold(0, |levels, (i, v)| {
                levels | cubes.vertex_ao(pos.0, &v.position, facing) << (2 * i)
            });
            for (i, v) in quad_vertices.iter_mut().enumerate() {
                let i = i as u8;
                [v.lighting, v.sky_lighting] = light.at(&v.position);
                v.position += posf;
                v.normal = normal;
                v.ao = VertexAo::Face {
                    levels,
                    at: [i & 1, i >> 1].map(|c| c * 2),
                };
            }
            push_quad(target_of(out, quad.opacity), quad_vertices);
            if facing == Facing::PositiveY {
                gen_ground_margins(cubes, res_map, pos, &quad_vertices, &light, &mut out.cutout);
            }
        }
    }
}

/// Vertices of the meshes of the accessor's center cluster.
pub(crate) fn cluster_vertices(
    accessor: &ClusterNeighbourhoodAccessor,
    res_map: &ResourceMapping,
) -> ClusterVertices {
    let mut out = ClusterVertices::default();
    let mut liquid_cache = LiquidCornersCache::default();
    let cubes = CubeGrid::new(accessor);

    for x in 0..RawCluster::SIZE {
        for y in 0..RawCluster::SIZE {
            for z in 0..RawCluster::SIZE {
                let pos = I32Vec3::new(x as i32, y as i32, z as i32);
                gen_block_vertices(
                    accessor,
                    res_map,
                    &RelativeBlockPos(pos),
                    &cubes,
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
        // An open side keeps the block visible, an open edge or corner does not
        assert!(cells(|d| d.abs().sum() == 1).is_enclosed());
        for facing in (0..6).map(Facing::from_u8) {
            assert!(!cells(|d| d != *facing.direction()).is_enclosed());
        }
        assert!(!cells(|d| d == I32Vec3::zeros()).is_enclosed());
    }

    /// The bark looks outwards on all sides, and its pixels are as large as those of blocks.
    #[test]
    fn branches_show_bark_on_all_sides() {
        let main_reg = base::main_registry::MainRegistry::init();
        let id = main_reg.registry().block_id_by_name("log_branch").unwrap();
        let branch = base::overworld::block::BlockState::new(id, base::registry::StatelessBlock);
        let open = cells(|_| false);

        let mut raw = RawCluster::new();
        let pos = base::overworld::position::ClusterBlockPos::new(5, 6, 7);
        for shape in [
            BranchShape::new(I32Vec3::new(-1, 0, 0), 8.0),
            BranchShape::new(I32Vec3::new(0, -1, 0), 24.0),
            BranchShape::root(I32Vec3::new(0, 0, 1), 20.0),
        ] {
            raw.get_mut(&pos).set(branch.with_variant(shape));
            let mut vertices = Vec::new();
            let at = RelativeBlockPos(I32Vec3::new(5, 6, 7));
            gen_branch_quads(&raw.get(&pos), &open, &at, 0, &mut vertices);
            assert_eq!(vertices.len(), 6 * 4);

            let quads = vertices.chunks_exact(4);
            let quads: Vec<[Vertex; 4]> = quads.map(|q| std::array::from_fn(|i| q[i].unpack())).collect();
            for beam in quads.chunks_exact(6) {
                let middle = beam.iter().flatten().map(|v| v.position).sum::<Vec3>() / 24.0;
                for quad in beam {
                    let p = quad.map(|v| v.position);
                    let out = (p[1] - p[0]).cross(&(p[2] - p[0])).normalize();
                    assert!(out.dot(&quad[0].normal) > 0.99, "seen from the inside");
                    assert!(out.dot(&(p[0] - middle)) > 0.0, "looks inwards");
                    let pixels = |i: usize| (quad[i].tex_uv - quad[0].tex_uv).norm();
                    for i in [1, 2] {
                        assert!((pixels(i) - (p[i] - p[0]).norm()).abs() < 0.01);
                    }
                }
            }
        }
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

#[cfg(test)]
mod cube_tests {
    use super::*;
    use crate::preview::load_resource_mapping;
    use base::main_registry::MainRegistry;
    use base::overworld::block::BlockState;
    use base::overworld::cluster_part_set::ClusterPartSet;
    use base::overworld::position::{ClusterBlockPos, ClusterPos};
    use base::overworld::{ClusterState, LoadedClusters, OverworldCluster, TrackingCluster};
    use base::registry::StatelessBlock;
    use common::glm::I64Vec3;
    use std::collections::HashMap;

    /// Mesh of a cluster holding the blocks `block_at` gives (or "water"), without neighbours.
    fn mesh(main_reg: &MainRegistry, block_at: impl Fn(I32Vec3) -> Option<&'static str>) -> ClusterVertices {
        let registry = main_reg.registry();
        let mut raw = RawCluster::new();
        for i in 0..RawCluster::VOLUME {
            let pos = ClusterBlockPos::from_index(i);
            let mut data = raw.get_mut(&pos);
            data.set(main_reg.block_empty);
            let name = block_at(pos.get().map(|v| v as i32));
            if name == Some("water") {
                *data.liquid_state_mut() = LiquidState::source(main_reg.liquid_water);
            } else if let Some(name) = name {
                let id = registry.block_id_by_name(name).unwrap();
                data.set(BlockState::new(id, StatelessBlock));
            }
        }
        let origin = ClusterPos::new(I64Vec3::zeros());
        let cluster = OverworldCluster::new();
        *cluster.cluster.write() = ClusterState::Ready(TrackingCluster::new(raw, ClusterPartSet::NONE));
        let loaded = LoadedClusters::default();
        loaded.write().insert(origin, cluster);

        let accessor = ClusterNeighbourhoodAccessor::new(registry.clone(), &loaded, origin);
        cluster_vertices(&accessor, load_resource_mapping(main_reg).storage())
    }

    /// Random blocks away from the border of the cluster.
    fn random_block(pos: I32Vec3) -> Option<&'static str> {
        let roll = |i: u32| face_variant(&RelativeBlockPos(pos), 77 + i) as usize;
        let inside = pos.iter().all(|v| (1..RawCluster::SIZE as i32 - 1).contains(v));
        (inside && roll(0) & 1 == 0).then(|| ["stone", "grass", "dirt"][roll(1) % 3])
    }

    /// The surface must be closed: triangles that share an edge share both of its ends, or the
    /// background would shine through.
    #[test]
    fn cubes_have_closed_surfaces() {
        let main_reg = MainRegistry::init();
        let out = mesh(&main_reg, random_block);
        assert!(out.translucent.is_empty());

        let mut edges = HashMap::<([i32; 3], [i32; 3]), i32>::new();
        for quad in out.opaque.chunks_exact(4) {
            let quad: [Vertex; 4] = std::array::from_fn(|i| quad[i].unpack());
            for corners in [[0, 2, 1], [2, 3, 1]] {
                let p = corners.map(|i: usize| quad[i].position);
                let cross = (p[2] - p[0]).cross(&(p[1] - p[0]));
                assert!(cross.normalize().dot(&quad[0].normal) > 0.99, "inverted triangle");

                let p = p.map(|p| {
                    assert_eq!(p, p.map(f32::round));
                    [p.x as i32, p.y as i32, p.z as i32]
                });
                for (from, to) in [(p[0], p[1]), (p[1], p[2]), (p[2], p[0])] {
                    *edges.entry((from, to)).or_default() += 1;
                    *edges.entry((to, from)).or_default() -= 1;
                }
            }
        }
        let open = edges.values().filter(|n| **n != 0).count();
        assert_eq!(open, 0, "{open} open edges");

        // Exactly the faces between cubes and empty cells
        let faces: usize = (0..RawCluster::VOLUME)
            .map(|i| ClusterBlockPos::from_index(i).get().map(|v| v as i32))
            .filter(|pos| random_block(*pos).is_some())
            .map(|pos| {
                let open = |dir: &&I32Vec3| random_block(pos + **dir).is_none();
                Facing::DIRECTIONS.iter().filter(open).count()
            })
            .sum();
        assert_eq!(out.opaque.len(), faces * 4);
    }

    #[test]
    fn liquid_surfaces_know_where_the_shore_is() {
        let out = mesh(&MainRegistry::init(), |pos| {
            let level = pos.y == 5 && (4..=6).contains(&pos.x) && (4..=6).contains(&pos.z);
            level.then_some(if pos.x == 4 { "sand" } else { "water" })
        });
        let surface: Vec<Vertex> = out.translucent.iter().map(|v| v.unpack()).collect();
        // It slopes down where the water is open to the side
        let surface: Vec<_> = surface.iter().filter(|v| v.normal.y > 0.3).collect();
        // From above and from below
        assert_eq!(surface.len(), 6 * 4 * 2);
        for vertex in surface {
            let on_shore = vertex.position.x == 5.0;
            assert_eq!(vertex.ao.own(), if on_shore { 0 } else { u8::MAX });
        }
    }

    /// Ground drawn over the block at (5, 5, 5) of the blocks `block_at` gives: which quarter it is
    /// on, by X and Z, and its material.
    fn overlays_on_top(
        main_reg: &MainRegistry,
        block_at: impl Fn(I32Vec3) -> Option<&'static str>,
    ) -> Vec<([i32; 2], u32)> {
        let out = mesh(main_reg, block_at);
        let mut overlays = Vec::new();
        for quad in out.cutout.chunks_exact(4) {
            let quad: [Vertex; 4] = std::array::from_fn(|i| quad[i].unpack());
            let on_block = quad.map(|v| v.position - Vec3::new(5.0, 6.0, 5.0));
            let middle = on_block.iter().sum::<Vec3>() * 0.25;
            let quarter = [middle.x, middle.z].map(|v| (v * 2.0).floor() as i32);
            if !quarter.iter().all(|q| (0..2).contains(q)) {
                continue;
            }
            // The texture lies on the block as on its own block
            for (v, p) in quad.iter().zip(&on_block) {
                assert!(v.overlay && p.y == 0.0);
                assert_eq!(v.tex_uv, Vec2::new(1.0 - p.z, p.x));
            }
            overlays.push((quarter, quad[0].material_id));
        }
        overlays.sort_unstable();
        overlays
    }

    #[test]
    fn higher_ground_grows_over_the_edges_of_lower_ground() {
        let main_reg = MainRegistry::init();
        let mapping = load_resource_mapping(&main_reg);
        let id = main_reg.registry().block_id_by_name("grass").unwrap();
        let ground = mapping.storage().textured_model_for_block(id).ground();
        let grass = ground.unwrap().margins.unwrap();
        let edges = [Margin::Rows, Margin::Columns].map(|margin| grass[margin.index()]);

        // On a block in a level area of the same, with one other block
        let overlays = |ground, other, offset: I32Vec3| {
            overlays_on_top(&main_reg, |pos| match pos - I32Vec3::new(5, 5, 5) {
                p if p == offset => Some(other),
                p if p.y == 0 && p.abs().max() <= 1 => Some(ground),
                _ => None,
            })
        };

        // Along the edge at the same height, not at the foot of a step
        let beside = overlays("sand", "grass", I32Vec3::new(1, 0, 0));
        assert_eq!(
            beside.iter().map(|(quarter, _)| *quarter).collect::<Vec<_>>(),
            [[1, 0], [1, 1]]
        );
        assert!(beside.iter().all(|(_, material)| edges.contains(material)));
        assert!(overlays("sand", "grass", I32Vec3::new(1, 1, 0)).is_empty());
        // Only the higher rank, and only over ground
        assert!(overlays("grass", "sand", I32Vec3::new(1, 0, 0)).is_empty());
        assert!(overlays("log", "grass", I32Vec3::new(1, 0, 0)).is_empty());

        let corner = Margin::Corner {
            right: false,
            bottom: true,
        };
        let across = overlays("sand", "grass", I32Vec3::new(1, 0, 1));
        assert_eq!(across, [([1, 1], grass[corner.index()])]);
    }
}
