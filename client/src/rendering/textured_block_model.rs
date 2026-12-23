use crate::rendering::texture_material::Opacity;
use crate::rendering::vertex_packing::{
    AO_PLACE_HEIGHT, MATERIAL_ID_BITS, PLANT_HEIGHT_RANGE, POSITION_MARGIN, POSITION_STEPS_PER_BLOCK,
    TEX_UV_STEPS_PER_UNIT,
};
use crate::resource_mapping::ResourceMapping;
use base::overworld::block_appearance::FoliageShade;
use base::overworld::block_model::{BlockModel, MAX_MODEL_OVERHANG, Quad};
use base::overworld::facing::Facing;
use base::overworld::foliage_shape::FoliageShape;
use base::overworld::plant_shape::{MAX_PLANT_HEIGHT, PlantShape};
use base::overworld::raw_cluster::RawCluster;
use base::procedural_texture::{Margin, Orientation};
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
const _: () = assert!(PLANT_HEIGHT_RANGE == MAX_PLANT_HEIGHT);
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
const AO_STEP: u8 = u8::MAX / 3;

/// Ambient occlusion of a vertex.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum VertexAo {
    /// The vertex's own AO, 255 where nothing occludes. Blended per triangle.
    Own(u8),
    /// AO levels (`0..=3`, 2 bits per corner, corner 0 lowest) of the 4 corners of a face and where
    /// on it the vertex is, in halves of its edges (`0..=2`). Corner `i` is at `[i & 1, i >> 1] * 2`.
    /// Blended over the whole face.
    Face { levels: u8, at: [u8; 2] },
    /// Of plants: the height above the root, `0..=255` for up to [`MAX_PLANT_HEIGHT`] blocks. The
    /// shader darkens them towards the root and lets the wind move the tips.
    Height(u8),
}

impl VertexAo {
    /// AO at the vertex itself, 255 where nothing occludes.
    pub fn own(self) -> u8 {
        match self {
            Self::Own(ao) => ao,
            Self::Height(_) => u8::MAX,
            Self::Face { levels, at } => {
                let weight = |along: u8, bit: u8| (if bit == 1 { along } else { 2 - along }) as u32;
                let sum: u32 = (0..4u8)
                    .map(|i| (levels >> (2 * i) & 3) as u32 * weight(at[0], i & 1) * weight(at[1], i >> 1))
                    .sum();
                (sum * AO_STEP as u32 / 4) as u8
            }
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
    /// Of a quad that is drawn over another one in the same plane.
    pub overlay: bool,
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
        let (ao, ao_place) = match self.ao {
            VertexAo::Face { levels, at: [u, v] } => (levels as u32, 1 + u as u32 + 3 * v as u32),
            VertexAo::Own(ao) => (ao as u32, 0),
            VertexAo::Height(height) => (height as u32, AO_PLACE_HEIGHT),
        };
        let pack1_2 = ((enc_normal[2] & 0xff) << 24)
            | (ao << 16)
            | (ao_place << MATERIAL_ID_BITS)
            | (self.material_id & ((1 << MATERIAL_ID_BITS) - 1));
        debug_assert!(enc_tex_uv[0] < 1 << 15);
        let pack1_3 =
            ((self.overlay as u32) << 31) | ((enc_tex_uv[0] & 0x7fff) << 16) | (enc_tex_uv[1] & 0xffff);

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
        let ao_place = ((p2 >> MATERIAL_ID_BITS) & 15) as u8;
        Vertex {
            position: position.add_scalar(-POSITION_MARGIN),
            normal: normal.add_scalar(-1.0),
            tex_uv: Vec2::new((p3 >> 16 & 0x7fff) as f32, (p3 & 0xffff) as f32) / TEX_UV_STEPS_PER_UNIT,
            ao: match ao_place {
                0 => VertexAo::Own(ao),
                place if place as u32 == AO_PLACE_HEIGHT => VertexAo::Height(ao),
                place => VertexAo::Face {
                    levels: ao,
                    at: [(place - 1) % 3, (place - 1) / 3],
                },
            },
            lighting: (self.pack2 & 0x7fff) as u16,
            sky_lighting: ((self.pack2 >> 16) & 0x7fff) as u16,
            material_id: p2 & ((1 << MATERIAL_ID_BITS) - 1),
            waving: (self.pack2 >> 15) & 1 != 0,
            swaying: self.pack2 >> 31 != 0,
            overlay: p3 >> 31 != 0,
        }
    }
}

#[derive(Copy, Clone)]
pub struct QuadTexUV([Vec2; 4]);

impl QuadTexUV {
    /// Center-cropped UVs spanning `size` of the unit square, keeping texel density equal to a
    /// full block on narrower quads (such as tapered tree trunks).
    pub fn cropped(size: Vec2) -> QuadTexUV {
        let half = size * 0.5;
        let (u0, u1) = (0.5 - half.x, 0.5 + half.x);
        let (v0, v1) = (0.5 - half.y, 0.5 + half.y);
        QuadTexUV([
            Vec2::new(u0, v0),
            Vec2::new(u0, v1),
            Vec2::new(u1, v0),
            Vec2::new(u1, v1),
        ])
    }

    /// Those of the 4 vertices.
    pub fn corners(&self) -> [Vec2; 4] {
        self.0
    }

    /// Center-cropped UVs matching the physical edge lengths of `quad`, capped at 1 block.
    pub fn for_quad(quad: &Quad) -> QuadTexUV {
        let v = quad.vertices();
        let u = (v[2] - v[0]).norm().min(1.0);
        let w = (v[1] - v[0]).norm().min(1.0);
        Self::cropped(Vec2::new(u, w))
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
    /// That of the quad's material.
    pub opacity: Opacity,
    /// How the quad's texture may be turned per block; see [`orient_uvs`].
    pub orientation: Orientation,
}

/// Turns the UVs of a quad into one of the variants `orientation` allows, chosen by `choice`.
/// UVs must span the unit square.
pub fn orient_uvs(vertices: &mut [Vertex; 4], orientation: Orientation, choice: u32) {
    let (flip_u, flip_v, transpose) = match orientation {
        Orientation::Fixed => return,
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
}

/// [`FoliageShape`] with the shade variant materials (`[Neutral, Dark, Light]`) of its quads.
pub struct TexturedFoliage {
    pub shape: FoliageShape,
    pub materials: [u32; FoliageShade::COUNT],
}

impl TexturedFoliage {
    pub fn material(&self, shade: FoliageShade) -> u32 {
        self.materials[shade as usize]
    }
}

/// [`PlantShape`] with the material of its quads.
pub struct TexturedPlant {
    pub shape: PlantShape,
    pub material_id: u32,
}

/// Materials with which natural ground is drawn over other ground (see
/// [`BlockAppearance::as_ground`](base::overworld::block_appearance::BlockAppearance::as_ground)).
#[derive(Copy, Clone)]
pub struct TexturedGround {
    /// Ground is drawn over ground with a lower rank.
    pub rank: u8,
    /// Over the edges of neighbours, by [`Margin::index`].
    pub margins: Option<[u32; Margin::COUNT]>,
}

pub struct TexturedBlockModel {
    quads: Vec<TexturedQuad>,
    side_quad_vertices: [Range<usize>; 6],
    first_side_quads_vsorted: [Quad; 6],
    inner_quad_vertices: Range<usize>,
    side_shapes_equality: [bool; 3],
    merge_enabled: bool,
    foliage: Option<TexturedFoliage>,
    bark: Option<u32>,
    plant: Option<TexturedPlant>,
    ground: Option<TexturedGround>,
}

impl TexturedBlockModel {
    pub fn new(
        model: &BlockModel,
        quad_materials: &[QuadMaterial],
        res_map: &ResourceMapping,
    ) -> TexturedBlockModel {
        let mut tex_model = TexturedBlockModel {
            quads: vec![],
            side_quad_vertices: model.side_quads_range(),
            first_side_quads_vsorted: Default::default(),
            inner_quad_vertices: model.inner_quads_range(),
            side_shapes_equality: [false; 3],
            merge_enabled: true,
            foliage: None,
            bark: None,
            plant: None,
            ground: None,
        };

        // Pre-sort the first quad of each side so face-merging can compare neighbouring faces
        for (f_i, range) in model.side_quads_range().iter().enumerate() {
            let facing = Facing::from_u8(f_i as u8);
            let Some(q) = model.all_quads()[range.clone()].first() else {
                continue;
            };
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
                        overlay: false,
                    })
                    .collect();

                let mat = res_map.get_material(q_mat.material_id).unwrap();

                TexturedQuad {
                    vertices: tex_vertices.into_inner().unwrap(),
                    opacity: mat.opacity(),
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

    /// Draws leaves on the quads that the variant and the position of a block pick.
    pub fn with_foliage(mut self, foliage: Option<TexturedFoliage>) -> Self {
        self.foliage = foliage;
        self
    }

    pub fn foliage(&self) -> Option<&TexturedFoliage> {
        self.foliage.as_ref()
    }

    /// Draws the beams of a branch with this material.
    pub fn with_branch(mut self, bark: Option<u32>) -> Self {
        self.bark = bark;
        self
    }

    pub fn branch(&self) -> Option<u32> {
        self.bark
    }

    /// Draws a plant on the quads its position picks.
    pub fn with_plant(mut self, plant: Option<TexturedPlant>) -> Self {
        self.plant = plant;
        self
    }

    pub fn plant(&self) -> Option<&TexturedPlant> {
        self.plant.as_ref()
    }

    pub fn with_ground(mut self, ground: Option<TexturedGround>) -> Self {
        self.ground = ground;
        self
    }

    pub fn ground(&self) -> Option<&TexturedGround> {
        self.ground.as_ref()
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

    pub fn get_inner_quads(&self) -> &[TexturedQuad] {
        let range = self.inner_quad_vertices.clone();
        &self.quads[range]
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
        assert_eq!(variants(Orientation::Mirror), 4);
        assert_eq!(variants(Orientation::Free), 8);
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
        // Levels at the corners, their means halfway along the edges and in the middle
        let expected = [3.0, 1.5, 0.0, 2.0, 1.5, 1.0, 1.0, 1.5, 2.0];
        for (place, level) in expected.into_iter().enumerate() {
            let vertex = Vertex {
                ao: VertexAo::Face {
                    levels: 0b10_01_00_11,
                    at: [place as u8 % 3, place as u8 / 3],
                },
                material_id,
                ..Default::default()
            };
            let unpacked = vertex.pack().unpack();
            assert_eq!(unpacked.ao, vertex.ao);
            assert_eq!(unpacked.material_id, material_id);
            assert_eq!(unpacked.ao.own(), (level * AO_STEP as f32) as u8);
        }
        let plain = Vertex {
            ao: VertexAo::Own(170),
            material_id: 5,
            ..Default::default()
        };
        let unpacked = plain.pack().unpack();
        assert_eq!((unpacked.ao, unpacked.material_id), (VertexAo::Own(170), 5));
        let plant = Vertex {
            ao: VertexAo::Height(200),
            swaying: true,
            ..plain
        };
        let unpacked = plant.pack().unpack();
        assert_eq!((unpacked.ao, unpacked.swaying), (VertexAo::Height(200), true));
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
