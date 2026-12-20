use crate::rendering::vertex_packing::{
    MATERIAL_ID_BITS, POSITION_MARGIN, POSITION_STEPS_PER_BLOCK, TEX_UV_STEPS_PER_UNIT,
};
use crate::resource_mapping::ResourceMapping;
use base::overworld::block_appearance::QuadScatter;
use base::overworld::block_model;
use base::overworld::block_model::{BlockModel, ContentType, MAX_MODEL_OVERHANG, Quad};
use base::overworld::facing::Facing;
use base::overworld::occluder::Occluder;
use base::overworld::raw_cluster::RawCluster;
use base::physics::aabb::AABB;
use base::procedural_texture::Orientation;
use bit_vec::BitVec;
use common::glm;
use common::glm::{U32Vec2, U32Vec3, UVec4, Vec2, Vec3};
use engine::attributes_impl;
use engine::module::main_renderer::vertex_mesh::VertexPositionImpl;
use smallvec::SmallVec;
use std::ops::Range;

#[derive(Debug, Copy, Clone, Default)]
#[repr(C)]
pub struct PackedVertex {
    pack1: UVec4,
    pack2: u32,
}
attributes_impl!(PackedVertex, pack1, pack2);

const POSITION_RANGE: f32 = RawCluster::SIZE as f32 + 2.0 * POSITION_MARGIN;
const _: () = assert!(POSITION_MARGIN == MAX_MODEL_OVERHANG);
const _: () = assert!(POSITION_RANGE * POSITION_STEPS_PER_BLOCK <= 65535.0);

impl VertexPositionImpl for PackedVertex {
    fn position(&self) -> Vec3 {
        let unpack = |v: u32| (v & 0xffff) as f32 / POSITION_STEPS_PER_BLOCK - POSITION_MARGIN;
        Vec3::new(
            unpack(self.pack1[0] >> 16),
            unpack(self.pack1[0]),
            unpack(self.pack1[1] >> 16),
        )
    }
}

/// One of the 3 steps of [`VertexAo::Own`] between AO levels `0..=3`: level 3 (nothing occludes) is 255.
pub const AO_STEP: u8 = u8::MAX / 3;

/// Ambient occlusion of a vertex.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum VertexAo {
    /// The vertex's own AO, 255 where nothing occludes. Blended per triangle.
    Own(u8),
    /// AO levels (`0..=3`, 2 bits per corner, corner 0 lowest) of all 4 corners of the vertex's quad
    /// and which of them the vertex is. Blended over the whole quad.
    Quad { levels: u8, corner: u8 },
}

impl VertexAo {
    /// AO at the vertex itself, 255 where nothing occludes.
    pub fn own(self) -> u8 {
        match self {
            Self::Own(ao) => ao,
            Self::Quad { levels, corner } => (levels >> (2 * corner) & 3) * AO_STEP,
        }
    }
}

impl Default for VertexAo {
    fn default() -> Self {
        Self::Own(0)
    }
}

#[derive(Debug, Copy, Clone, Default)]
pub struct Vertex {
    pub position: Vec3,
    pub normal: Vec3,
    pub tex_uv: Vec2,
    pub ao: VertexAo,
    pub lighting: u16,
    pub sky_lighting: u16,
    pub material_id: u32,
    /// Moves with the waves of a liquid surface.
    pub waving: bool,
    /// Moves in the wind.
    pub swaying: bool,
}

impl Vertex {
    pub fn pack(&self) -> PackedVertex {
        let enc_pos: U32Vec3 = glm::convert_unchecked(
            (self.position.add_scalar(POSITION_MARGIN) * POSITION_STEPS_PER_BLOCK).map(f32::round),
        );
        // 254 (instead of 255) for proper precision of zeros
        let enc_normal: U32Vec3 = glm::convert_unchecked(glm::clamp(
            &(self.normal.add_scalar(1.0) * 254.0 / 2.0),
            0.0,
            254.0,
        ));
        let enc_tex_uv: U32Vec2 =
            glm::convert_unchecked((self.tex_uv * TEX_UV_STEPS_PER_UNIT).map(f32::round));

        let pack1_0 = ((enc_pos[0] & 0xffff) << 16) | (enc_pos[1] & 0xffff);
        let pack1_1 = ((enc_pos[2] & 0xffff) << 16) | ((enc_normal[0] & 0xff) << 8) | (enc_normal[1] & 0xff);
        debug_assert!(self.material_id < 1 << MATERIAL_ID_BITS);
        let (ao, ao_mode) = match self.ao {
            VertexAo::Quad { levels, corner } => (levels as u32, 1 | (corner as u32 & 3) << 1),
            VertexAo::Own(ao) => (ao as u32, 0),
        };
        let pack1_2 = ((enc_normal[2] & 0xff) << 24)
            | (ao << 16)
            | (ao_mode << MATERIAL_ID_BITS)
            | (self.material_id & ((1 << MATERIAL_ID_BITS) - 1));
        let pack1_3 = ((enc_tex_uv[0] & 0xffff) << 16) | (enc_tex_uv[1] & 0xffff);

        // Light levels use 15 bits each, which leaves bits 15 and 31 for the motion flags
        debug_assert!(self.lighting < 1 << 15 && self.sky_lighting < 1 << 15);
        let pack2_4 = self.lighting as u32
            | ((self.waving as u32) << 15)
            | ((self.sky_lighting as u32) << 16)
            | ((self.swaying as u32) << 31);

        PackedVertex {
            pack1: UVec4::new(pack1_0, pack1_1, pack1_2, pack1_3),
            pack2: pack2_4,
        }
    }
}

#[cfg(test)]
impl PackedVertex {
    /// Decodes the vertex like `cluster.vert` does. Light levels stay packed (5 bits per channel).
    pub fn unpack(&self) -> Vertex {
        let [p0, p1, p2, p3] = [self.pack1.x, self.pack1.y, self.pack1.z, self.pack1.w];
        let position =
            Vec3::new((p0 >> 16) as f32, (p0 & 0xffff) as f32, (p1 >> 16) as f32) / POSITION_STEPS_PER_BLOCK;
        let normal =
            Vec3::new(((p1 >> 8) & 0xff) as f32, (p1 & 0xff) as f32, (p2 >> 24) as f32) / 254.0 * 2.0;
        let ao = ((p2 >> 16) & 0xff) as u8;
        let ao_mode = (p2 >> MATERIAL_ID_BITS) & 7;
        Vertex {
            position: position.add_scalar(-POSITION_MARGIN),
            normal: normal.add_scalar(-1.0),
            tex_uv: Vec2::new((p3 >> 16) as f32, (p3 & 0xffff) as f32) / TEX_UV_STEPS_PER_UNIT,
            ao: if ao_mode & 1 != 0 {
                VertexAo::Quad {
                    levels: ao,
                    corner: (ao_mode >> 1) as u8,
                }
            } else {
                VertexAo::Own(ao)
            },
            lighting: (self.pack2 & 0x7fff) as u16,
            sky_lighting: ((self.pack2 >> 16) & 0x7fff) as u16,
            material_id: p2 & ((1 << MATERIAL_ID_BITS) - 1),
            waving: (self.pack2 >> 15) & 1 != 0,
            swaying: self.pack2 >> 31 != 0,
        }
    }
}

#[derive(Copy, Clone)]
pub enum QuadRotation {
    Rot0,
    Rot90,
    Rot180,
    Rot270,
}

#[derive(Copy, Clone)]
pub struct QuadTexUV([Vec2; 4]);

impl QuadTexUV {
    pub fn new(uv: [Vec2; 4]) -> QuadTexUV {
        QuadTexUV(uv)
    }

    pub fn rotate(&self, rotation: QuadRotation) -> QuadTexUV {
        let p = self.0;

        let v = match rotation {
            QuadRotation::Rot0 => [p[0], p[1], p[2], p[3]],
            QuadRotation::Rot90 => [p[2], p[0], p[3], p[1]],
            QuadRotation::Rot180 => [p[3], p[2], p[1], p[0]],
            QuadRotation::Rot270 => [p[1], p[3], p[0], p[2]],
        };

        QuadTexUV(v)
    }
}

impl Default for QuadTexUV {
    fn default() -> Self {
        QuadTexUV([
            Vec2::new(0.0, 0.0),
            Vec2::new(0.0, 1.0),
            Vec2::new(1.0, 0.0),
            Vec2::new(1.0, 1.0),
        ])
    }
}

#[derive(Debug, Default, Copy, Clone)]
pub struct TexturedQuad {
    pub vertices: [Vertex; 4],
    pub transparent: bool,
    /// The material has holes (see [`crate::rendering::texture_material::TextureMaterial::cutout`]).
    pub cutout: bool,
    /// How the quad's texture may be turned per block; see [`orient_uvs`].
    pub orientation: Orientation,
}

/// Turns the UVs of a quad into one of the variants `orientation` allows, chosen by `choice`.
/// UVs must span the unit square.
pub fn orient_uvs(vertices: &mut [Vertex; 4], orientation: Orientation, choice: u32) {
    let (flip_u, flip_v, transpose) = match orientation {
        Orientation::Fixed => return,
        Orientation::MirrorX => (choice & 1 != 0, false, false),
        Orientation::Mirror => (choice & 1 != 0, choice & 2 != 0, false),
        Orientation::Free => (choice & 1 != 0, choice & 2 != 0, choice & 4 != 0),
    };
    for vertex in vertices {
        let uv = &mut vertex.tex_uv;
        if flip_u {
            uv.x = 1.0 - uv.x;
        }
        if flip_v {
            uv.y = 1.0 - uv.y;
        }
        if transpose {
            *uv = Vec2::new(uv.y, uv.x);
        }
    }
}

#[derive(Copy, Clone)]
pub struct QuadMaterial {
    material_id: u16,
    texture_uv: QuadTexUV,
}

impl QuadMaterial {
    pub fn new(material_id: u16) -> Self {
        Self {
            material_id,
            texture_uv: Default::default(),
        }
    }

    pub fn with_tex_uv(mut self, texture_uv: QuadTexUV) -> Self {
        self.texture_uv = texture_uv;
        self
    }

    pub fn invisible() -> Self {
        Self {
            material_id: u16::MAX,
            texture_uv: QuadTexUV::new(Default::default()),
        }
    }
}

/// [`QuadScatter`] with the material of its quads.
#[derive(Copy, Clone)]
pub struct TexturedScatter {
    pub layout: QuadScatter,
    pub material_id: u32,
    /// Texture coordinates along one block: quads show pixels as large as those of the blocks.
    pub uv_per_block: f32,
}

pub struct TexturedBlockModel {
    content_type: ContentType,
    quads: Vec<TexturedQuad>,
    side_quad_vertices: [Range<usize>; 6],
    first_side_quads_vsorted: [Quad; 6],
    inner_quad_vertices: Range<usize>,
    side_shapes_equality: [bool; 3],
    occluder: Occluder,
    quads_transparency: BitVec,
    merge_enabled: bool,
    scatter: Option<TexturedScatter>,
    aabbs: Vec<AABB>,
    two_sided: bool,
}

impl TexturedBlockModel {
    pub fn new(
        model: &BlockModel,
        quad_materials: &[QuadMaterial],
        res_map: &ResourceMapping,
    ) -> TexturedBlockModel {
        let mut tex_model = TexturedBlockModel {
            content_type: model.content_type(),
            quads: vec![],
            side_quad_vertices: model.side_quads_range(),
            first_side_quads_vsorted: Default::default(),
            inner_quad_vertices: model.inner_quads_range(),
            side_shapes_equality: [false; 3],
            occluder: model.occluder(),
            quads_transparency: quad_materials
                .iter()
                .map(|m| res_map.get_material(m.material_id).unwrap().translucent())
                .collect(),
            merge_enabled: true,
            scatter: None,
            aabbs: model.aabbs().to_vec(),
            two_sided: model.is_two_sided(),
        };

        // Calculate general occluder
        for (f_i, range) in model.side_quads_range().iter().enumerate() {
            let facing = Facing::from_u8(f_i as u8);

            for (i, q) in model.all_quads()[range.clone()].iter().enumerate() {
                if i == 0 {
                    let centroid = q
                        .vertices()
                        .iter()
                        .fold(Vec3::from_element(0.0), |accum, v| accum + v)
                        / (q.vertices().len() as f32);

                    let mut quad_sorted = *q;
                    quad_sorted.vertices_mut().sort_by(|a, b| {
                        let (x_i, y_i) = match facing.axis_idx() {
                            0 => (1, 2),
                            1 => (0, 2),
                            2 => (0, 1),
                            _ => unreachable!(),
                        };
                        let a = Vec2::new(a[x_i], a[y_i]);
                        let b = Vec2::new(b[x_i], b[y_i]);

                        let a = (a.x - centroid.x).atan2(a.y - centroid.y);
                        let b = (b.x - centroid.x).atan2(b.y - centroid.y);
                        if facing.is_positive() {
                            a.total_cmp(&b)
                        } else {
                            b.total_cmp(&a)
                        }
                    });
                    tex_model.first_side_quads_vsorted[f_i] = quad_sorted;
                }

                let mat = res_map
                    .get_material(quad_materials[range.start + i].material_id)
                    .unwrap();

                if block_model::quad_occludes_side(q) && mat.see_through() {
                    tex_model.occluder.clear_side(facing);
                    break;
                }
            }
        }

        // Check if opposite side shapes are equal
        for (i, f) in [Facing::NegativeX, Facing::NegativeY, Facing::NegativeZ]
            .into_iter()
            .enumerate()
        {
            let inv_f = f.mirror();
            let neg_quads = model.get_quads_by_facing(f);
            let pos_quads = model.get_quads_by_facing(inv_f);

            let mut dir_mask: Vec3 = Vec3::from_element(1.0);
            dir_mask[f.axis_idx()] = 0.0;

            let equal = neg_quads.iter().all(|q0| {
                pos_quads.iter().any(|q1| {
                    let mut q0 = *q0;
                    let mut q1 = *q1;
                    let v0 = q0.vertices_mut();
                    let v1 = q1.vertices_mut();

                    for v in v0.iter_mut().chain(v1) {
                        *v = v.component_mul(&dir_mask);
                    }

                    q1.cmp_shape(&q0)
                })
            });

            tex_model.side_shapes_equality[i] = equal;
        }

        tex_model.quads = model
            .all_quads()
            .iter()
            .zip(quad_materials)
            .map(|(quad, q_mat)| {
                let material_id = q_mat.material_id as u32;
                let vertices = quad.vertices();
                let normal = common::utils::calc_triangle_normal(&vertices[0], &vertices[1], &vertices[2]);

                let tex_vertices: SmallVec<[_; 4]> = vertices
                    .iter()
                    .zip(&q_mat.texture_uv.0)
                    .map(move |(p, uv)| Vertex {
                        position: *p,
                        normal,
                        tex_uv: *uv,
                        ao: VertexAo::default(),
                        lighting: 0,
                        sky_lighting: 0,
                        material_id,
                        waving: false,
                        swaying: false,
                    })
                    .collect();

                let mat = res_map.get_material(q_mat.material_id).unwrap();

                TexturedQuad {
                    vertices: tex_vertices.into_inner().unwrap(),
                    transparent: mat.translucent(),
                    cutout: mat.cutout(),
                    orientation: mat.orientation(),
                }
            })
            .collect();

        tex_model
    }

    /// Specify whether to merge occluded blocks with the same model.
    pub fn with_merge(mut self, merge_enabled: bool) -> Self {
        self.merge_enabled = merge_enabled;
        self
    }

    /// Adds quads the mesher scatters at random around the free sides of each block.
    pub fn with_scatter(mut self, scatter: Option<TexturedScatter>) -> Self {
        self.scatter = scatter;
        self
    }

    pub fn scatter(&self) -> Option<&TexturedScatter> {
        self.scatter.as_ref()
    }

    pub fn merge_enabled(&self) -> bool {
        self.merge_enabled
    }

    /// Whether opposite sides on a given axis (X,Y,Z) have equal shapes.
    pub fn side_shapes_equality(&self) -> &[bool; 3] {
        &self.side_shapes_equality
    }

    pub fn first_side_quad_vsorted(&self, facing: Facing) -> &Quad {
        &self.first_side_quads_vsorted[facing as usize]
    }

    pub fn get_quads_by_facing(&self, facing: Facing) -> &[TexturedQuad] {
        let range = self.side_quad_vertices[facing as usize].clone();
        &self.quads[range]
    }

    /// Whether the quads are seen from both sides (see [`BlockModel::two_sided`]).
    pub fn is_two_sided(&self) -> bool {
        self.two_sided
    }

    pub fn get_inner_quads(&self) -> &[TexturedQuad] {
        let range = self.inner_quad_vertices.clone();
        &self.quads[range]
    }

    pub fn occluder(&self) -> Occluder {
        // TODO: account for texture transparency
        self.occluder
    }

    pub fn aabbs(&self) -> &[AABB] {
        &self.aabbs
    }

    pub fn is_opaque(&self) -> bool {
        self.occluder.is_full()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_quad() -> [Vertex; 4] {
        let uvs = QuadTexUV::default().0;
        std::array::from_fn(|i| Vertex {
            tex_uv: uvs[i],
            ..Default::default()
        })
    }

    fn variants(orientation: Orientation) -> usize {
        let mut seen: Vec<[(i32, i32); 4]> = (0..64)
            .map(|choice| {
                let mut quad = unit_quad();
                orient_uvs(&mut quad, orientation, choice);
                // Every variant still maps the corners onto the corners of the texture
                quad.map(|v| {
                    assert!([0.0, 1.0].contains(&v.tex_uv.x) && [0.0, 1.0].contains(&v.tex_uv.y));
                    (v.tex_uv.x as i32, v.tex_uv.y as i32)
                })
            })
            .collect();
        seen.sort();
        seen.dedup();
        for corners in &seen {
            let mut sorted = corners.to_vec();
            sorted.sort();
            assert_eq!(sorted, [(0, 0), (0, 1), (1, 0), (1, 1)]);
        }
        seen.len()
    }

    #[test]
    fn orientations_offer_the_expected_variants() {
        assert_eq!(variants(Orientation::Fixed), 1);
        assert_eq!(variants(Orientation::MirrorX), 2);
        assert_eq!(variants(Orientation::Mirror), 4);
        assert_eq!(variants(Orientation::Free), 8);
    }

    #[test]
    fn mirror_x_keeps_the_up_direction() {
        for choice in 0..8 {
            let mut quad = unit_quad();
            orient_uvs(&mut quad, Orientation::MirrorX, choice);
            for (turned, original) in quad.iter().zip(unit_quad()) {
                assert_eq!(turned.tex_uv.y, original.tex_uv.y);
            }
        }
    }

    #[test]
    fn positions_outside_the_block_survive_packing() {
        let size = RawCluster::SIZE as f32;
        for position in [
            Vec3::new(-0.3, 0.0, size + 0.3),
            Vec3::new(size, size * 0.5, -1.0),
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(7.25, size + 1.0, 3.5),
        ] {
            let vertex = Vertex {
                position,
                ..Default::default()
            };
            let unpacked = vertex.pack().position();
            assert!(
                (unpacked - position).norm() < 1e-3,
                "{position:?} -> {unpacked:?}"
            );
        }
    }

    #[test]
    fn quad_ao_and_material_survive_packing() {
        let material_id = (1 << MATERIAL_ID_BITS) - 1;
        for corner in 0..4 {
            let vertex = Vertex {
                ao: VertexAo::Quad {
                    levels: 0b10_01_00_11,
                    corner,
                },
                material_id,
                ..Default::default()
            };
            let unpacked = vertex.pack().unpack();
            assert_eq!(unpacked.ao, vertex.ao);
            assert_eq!(unpacked.material_id, material_id);
            assert_eq!(unpacked.ao.own(), [3, 0, 1, 2][corner as usize] * AO_STEP);
        }
        let plain = Vertex {
            ao: VertexAo::Own(170),
            material_id: 5,
            ..Default::default()
        };
        let unpacked = plain.pack().unpack();
        assert_eq!((unpacked.ao, unpacked.material_id), (VertexAo::Own(170), 5));
    }

    #[test]
    fn block_corners_pack_exactly() {
        // The far border of one cluster and the near border of the next must meet without a gap
        let size = RawCluster::SIZE as i32;
        for coord in -1..=size + 1 {
            for frac in [0.0, 0.125, 0.5, 0.875] {
                let c = coord as f32 + frac;
                if c > size as f32 + POSITION_MARGIN {
                    continue;
                }
                let position = Vec3::new(c, c, c);
                let vertex = Vertex {
                    position,
                    ..Default::default()
                };
                assert_eq!(vertex.pack().position(), position);
                assert_eq!(vertex.pack().unpack().position, position);
            }
        }
    }

    #[test]
    fn texel_borders_pack_exactly() {
        for texel in 0..=64 {
            let uv = Vec2::new(texel as f32 / 64.0, 1.0 - texel as f32 / 64.0);
            let vertex = Vertex {
                tex_uv: uv,
                ..Default::default()
            };
            assert_eq!(vertex.pack().unpack().tex_uv, uv);
        }
    }
}
