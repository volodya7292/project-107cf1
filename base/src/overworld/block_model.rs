use crate::overworld::branch_shape::BranchShape;
use crate::overworld::facing::Facing;
use crate::overworld::occluder::Occluder;
use crate::overworld::raw_cluster::BlockDataImpl;
use crate::physics::aabb::AABB;
use approx::AbsDiffEq;
use common::glm;
use glm::{BVec3, Vec3};
use std::ops::Range;

const EQUITY_EPSILON: f32 = 1e-6;

#[derive(Debug, Default, Copy, Clone)]
pub struct Quad {
    vertices: [Vec3; 4],
}

impl Quad {
    /// Creates a new quad. Vertices must be ordered in triangle strip manner (Z).
    pub fn new(vertices: [Vec3; 4]) -> Quad {
        Quad { vertices }
    }

    pub fn vertices(&self) -> &[Vec3; 4] {
        &self.vertices
    }

    pub fn vertices_mut(&mut self) -> &mut [Vec3; 4] {
        &mut self.vertices
    }

    /// May return 0 if vertices are ordered incorrectly
    pub fn area(&self) -> f32 {
        let d0 = self.vertices[0] - self.vertices[1];
        let d1 = self.vertices[2] - self.vertices[1];
        let d2 = self.vertices[3] - self.vertices[1];

        (d0.cross(&d1) + d1.cross(&d2)).magnitude() / 2.0
    }

    /// Returns true if quads have the same shape. This is faster than `cmp_shape`, but quads vertices must be ordered.
    pub fn cmp_ordered(&self, other: &Self) -> bool {
        self.vertices
            .iter()
            .zip(&other.vertices)
            .all(|(v0, v1)| v0.abs_diff_eq(v1, EQUITY_EPSILON))
    }

    /// Returns true if quads have the same shape
    pub fn cmp_shape(&self, other: &Self) -> bool {
        self.vertices
            .iter()
            .all(|v0| other.vertices.iter().any(|v1| v1.abs_diff_eq(v0, EQUITY_EPSILON)))
    }
}

pub fn cube_quads(p0: Vec3, p1: Vec3) -> [Quad; 6] {
    let p000 = p0;
    let p001 = Vec3::new(p0.x, p0.y, p1.z);
    let p010 = Vec3::new(p0.x, p1.y, p0.z);
    let p011 = Vec3::new(p0.x, p1.y, p1.z);
    let p100 = Vec3::new(p1.x, p0.y, p0.z);
    let p101 = Vec3::new(p1.x, p0.y, p1.z);
    let p110 = Vec3::new(p1.x, p1.y, p0.z);
    let p111 = p1;

    [
        // Z
        Quad::new([p110, p100, p010, p000]),
        Quad::new([p011, p001, p111, p101]),
        // Y
        Quad::new([p000, p100, p001, p101]),
        Quad::new([p011, p111, p010, p110]),
        // X
        Quad::new([p010, p000, p011, p001]),
        Quad::new([p111, p101, p110, p100]),
    ]
}

/// Largest distance block geometry may reach outside its block, in blocks.
pub const MAX_MODEL_OVERHANG: f32 = 1.0;

pub struct BlockModel {
    quads: Vec<Quad>,
    side_quads_range: [Range<usize>; 6],
    inner_quads_range: Range<usize>,
    occluder: Occluder,
    collision: Collision,
}

enum Collision {
    Boxes(Vec<AABB>),
    /// Of the [`BranchShape`] that the cell stores.
    Branch,
}

pub fn determine_quad_side(quad: &Quad) -> Option<Facing> {
    let v = quad.vertices()[0];

    // Find quad axis. If it's X axis, then v_eq = (1, 0, 0)
    let v_eq = quad.vertices().iter().fold(BVec3::from_element(true), |s, x| {
        glm::equal(&v, x).zip_map(&s, |a, b| a && b)
    });

    fn check(v: f32, f0: Facing, f1: Facing) -> Option<Facing> {
        if v.abs_diff_eq(&0.0, EQUITY_EPSILON) {
            Some(f0)
        } else if v.abs_diff_eq(&1.0, EQUITY_EPSILON) {
            Some(f1)
        } else {
            None
        }
    }

    // Determine side direction
    if v_eq.x {
        check(v.x, Facing::NegativeX, Facing::PositiveX)
    } else if v_eq.y {
        check(v.y, Facing::NegativeY, Facing::PositiveY)
    } else if v_eq.z {
        check(v.z, Facing::NegativeZ, Facing::PositiveZ)
    } else {
        None
    }
}

pub fn quad_occludes_side(quad: &Quad) -> bool {
    quad.area().abs_diff_eq(&1.0, EQUITY_EPSILON)
}

impl BlockModel {
    pub fn new(quads: &[Quad], aabbs: &[AABB]) -> BlockModel {
        let mut model = BlockModel {
            quads: vec![],
            side_quads_range: Default::default(),
            inner_quads_range: Default::default(),
            occluder: Default::default(),
            collision: Collision::Boxes(aabbs.to_vec()),
        };

        let mut inner_quads = Vec::<Quad>::new();
        let mut side_quads = vec![Vec::<Quad>::new(); 6];

        for quad in quads {
            let facing = determine_quad_side(quad);

            if let Some(facing) = facing {
                side_quads[facing as usize].push(*quad);

                if quad_occludes_side(quad) {
                    model.occluder.occlude_side(facing);
                }
            } else {
                inner_quads.push(*quad);
            }
        }

        model.inner_quads_range = 0..inner_quads.len();
        model.quads.extend(inner_quads);

        let mut offset = model.inner_quads_range.end;

        for (side_quads_i, side_quads_range) in side_quads.iter().zip(model.side_quads_range.iter_mut()) {
            let end = offset + side_quads_i.len();
            *side_quads_range = offset..end;
            model.quads.extend(side_quads_i);
            offset = end;
        }

        model
    }

    /// For branches: their geometry comes from what the cells store.
    pub fn branch() -> BlockModel {
        BlockModel {
            collision: Collision::Branch,
            ..Self::new(&[], &[])
        }
    }

    pub fn occluder(&self) -> Occluder {
        self.occluder
    }

    pub fn get_quads_by_facing(&self, facing: Facing) -> &[Quad] {
        let range = self.side_quads_range[facing as usize].clone();
        &self.quads[range]
    }

    pub fn get_inner_quads(&self) -> &[Quad] {
        let range = self.inner_quads_range.clone();
        &self.quads[range]
    }

    /// Collision boxes of the block `data` of this model, relative to the block.
    pub fn collision_boxes(&self, data: &impl BlockDataImpl) -> impl Iterator<Item = AABB> + '_ {
        let (boxes, branch) = match &self.collision {
            Collision::Boxes(boxes) => (boxes.as_slice(), None),
            Collision::Branch => {
                let branch = BranchShape::from_variant(data.variant());
                (&[][..], Some(branch.collision_box()))
            }
        };
        boxes.iter().copied().chain(branch)
    }

    pub fn all_quads(&self) -> &[Quad] {
        &self.quads
    }

    pub fn inner_quads_range(&self) -> Range<usize> {
        self.inner_quads_range.clone()
    }

    pub fn side_quads_range(&self) -> [Range<usize>; 6] {
        self.side_quads_range.clone()
    }
}
