//! Branches, roots and thin trunks: chains of cells at right angles, each of which knows the cell it
//! grows out of and its thickness ([`BlockVariant`]). A cell draws one straight piece, from the
//! middle of its parent to its own, so the pieces meet without looking at other cells.

use crate::overworld::block::BlockVariant;
use crate::physics::aabb::AABB;
use crate::procedural_texture::TEXELS_PER_BLOCK;
use common::glm::{self, DVec3, I32Vec3, Vec3};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct BranchShape {
    /// Index into [`DIRECTIONS`].
    direction: u8,
    /// Index into [`WIDTHS`].
    width: u8,
    /// Lies on the ground; see [`Self::root`].
    is_root: bool,
}

/// Offsets of the parent cell. Worlds from before there were upright branches have the first four.
const DIRECTIONS: [I32Vec3; 6] = [
    I32Vec3::new(-1, 0, 0),
    I32Vec3::new(1, 0, 0),
    I32Vec3::new(0, 0, -1),
    I32Vec3::new(0, 0, 1),
    I32Vec3::new(0, 1, 0),
    I32Vec3::new(0, -1, 0),
];

/// Thicknesses in texels, even so that the pieces lie on the grid of the texture. The first one is
/// that of branches in older worlds.
const WIDTHS: [u32; 6] = [12, 6, 8, 16, 20, 24];

/// Variants from this one on are roots, which come in fewer directions and widths.
const FIRST_ROOT: usize = DIRECTIONS.len() * WIDTHS.len();
/// All but the last one: roots do not come from below.
const ROOT_DIRECTIONS: usize = DIRECTIONS.len() - 1;
/// Indices into [`WIDTHS`].
const ROOT_WIDTHS: [u8; 2] = [0, 4];
/// Roots go on this far below their cell, in texels: into the ground.
const ROOT_DEPTH: f32 = 2.0;

/// The straight piece of a branch cell, relative to the cell.
#[derive(Copy, Clone, Debug)]
pub struct Piece {
    pub min: Vec3,
    pub max: Vec3,
    /// The axis the bark runs along.
    pub along: usize,
}

impl BranchShape {
    /// A branch that grows out of the cell at the offset `parent`, about `width` texels thick.
    pub fn new(parent: I32Vec3, width: f32) -> Self {
        Self {
            direction: Self::direction(parent),
            width: nearest_width(0..WIDTHS.len() as u8, width),
            is_root: false,
        }
    }

    /// A root that comes from the cell at the offset `parent`, which is beside it or above.
    pub fn root(parent: I32Vec3, width: f32) -> Self {
        assert!(parent.y >= 0, "roots grow downwards");
        Self {
            direction: Self::direction(parent),
            width: nearest_width(ROOT_WIDTHS, width),
            is_root: true,
        }
    }

    fn direction(parent: I32Vec3) -> u8 {
        let direction = DIRECTIONS.iter().position(|dir| *dir == parent);
        direction.expect("the parent of a branch is next to one of its six sides") as u8
    }

    pub fn from_variant(variant: BlockVariant) -> Self {
        let raw = variant.raw() as usize;
        if raw < FIRST_ROOT {
            return Self {
                direction: (raw % DIRECTIONS.len()) as u8,
                width: (raw / DIRECTIONS.len()) as u8,
                is_root: false,
            };
        }
        let raw = raw - FIRST_ROOT;
        Self {
            direction: (raw % ROOT_DIRECTIONS) as u8,
            // No branch has the variants after those of the roots
            width: ROOT_WIDTHS[(raw / ROOT_DIRECTIONS).min(ROOT_WIDTHS.len() - 1)],
            is_root: true,
        }
    }

    /// Offset of the cell it grows out of.
    pub fn parent(self) -> I32Vec3 {
        DIRECTIONS[self.direction as usize]
    }

    /// In blocks.
    pub fn width(self) -> f32 {
        WIDTHS[self.width as usize] as f32 / TEXELS_PER_BLOCK as f32
    }

    /// What the cell shows. Starts at the surface of the parent if that is as thick, so no two sides
    /// lie in the same plane, and ends as far behind its middle, which closes the corner.
    pub fn piece(self) -> Piece {
        let parent: Vec3 = glm::convert(self.parent());
        let half = self.width() * 0.5;
        let middle = Vec3::from_element(0.5);
        let (start, end) = (middle + parent * (1.0 - half), middle - parent * half);
        let along = self.parent().iamax();
        let across = Vec3::from_fn(|axis, _| if axis == along { 0.0 } else { half });
        let (mut min, mut max) = (start.inf(&end) - across, start.sup(&end) + across);
        if self.is_root {
            // Lies on the ground and goes into it
            min.y = -ROOT_DEPTH / TEXELS_PER_BLOCK as f32;
            max.y = if along == 1 { 1.0 + min.y } else { self.width() };
        }
        Piece { min, max, along }
    }

    /// Box around the part of the branch in its own cell.
    pub fn collision_box(self) -> AABB {
        let Piece { min, max, .. } = self.piece();
        let inside = |p: Vec3| glm::convert::<_, DVec3>(p.map(|v| v.clamp(0.0, 1.0)));
        AABB::new(inside(min), inside(max))
    }
}

impl From<BranchShape> for BlockVariant {
    fn from(shape: BranchShape) -> Self {
        let raw = if shape.is_root {
            let width = ROOT_WIDTHS.iter().position(|w| *w == shape.width).unwrap();
            FIRST_ROOT + width * ROOT_DIRECTIONS + shape.direction as usize
        } else {
            shape.width as usize * DIRECTIONS.len() + shape.direction as usize
        };
        BlockVariant::from_raw(raw as u8)
    }
}

/// The one of `widths`, indices into [`WIDTHS`], that is closest to `width` texels.
fn nearest_width(widths: impl IntoIterator<Item = u8>, width: f32) -> u8 {
    let off = |i: u8| (WIDTHS[i as usize] as f32 - width).abs();
    widths
        .into_iter()
        .min_by(|a, b| off(*a).total_cmp(&off(*b)))
        .unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::overworld::block_model::MAX_MODEL_OVERHANG;

    fn all() -> impl Iterator<Item = BranchShape> {
        let count = FIRST_ROOT + ROOT_WIDTHS.len() * ROOT_DIRECTIONS;
        (0..count as u8).map(|raw| BranchShape::from_variant(BlockVariant::from_raw(raw)))
    }

    #[test]
    fn variants_survive() {
        for (raw, shape) in all().enumerate() {
            assert_eq!(BlockVariant::from(shape).raw() as usize, raw);
            let make = if shape.is_root {
                BranchShape::root
            } else {
                BranchShape::new
            };
            let width = shape.width() * TEXELS_PER_BLOCK as f32;
            assert_eq!(make(shape.parent(), width), shape);
        }
        // What was written by nobody still looks like a branch
        BranchShape::from_variant(BlockVariant::from_raw(255)).piece();
    }

    #[test]
    fn pieces_meet_and_stay_within_reach() {
        for shape in all() {
            let Piece { min, max, along } = shape.piece();
            let reach = -MAX_MODEL_OVERHANG..=1.0 + MAX_MODEL_OVERHANG;
            assert!(
                min.iter().chain(max.iter()).all(|v| reach.contains(v)),
                "{shape:?}"
            );
            assert!((max[along] - min[along] - 1.0).abs() < 1e-6, "{shape:?}");
            // Whole texels, so the pixels of the bark are as large as all others
            for v in min.iter().chain(max.iter()) {
                assert_eq!((v * TEXELS_PER_BLOCK as f32).fract(), 0.0, "{shape:?}: {v}");
            }

            // A piece of the same thickness that goes on in any direction starts at the surface
            let is_next = |next: &BranchShape| {
                next.width == shape.width && next.is_root == shape.is_root && next.parent() != -shape.parent()
            };
            for next in all().filter(is_next) {
                let offset: Vec3 = glm::convert(-next.parent());
                let piece = next.piece();
                let (next_min, next_max) = (piece.min + offset, piece.max + offset);
                let shared = max.inf(&next_max) - min.sup(&next_min);
                assert!(shared.min() > -1e-5, "{next:?} is apart from {shape:?}");
                let touching = shared.iter().filter(|v| v.abs() < 1e-5).count();
                assert!(
                    touching == 1 || shape.is_root,
                    "{next:?} overlaps {shape:?}: {shared}"
                );
            }

            let bounds = shape.collision_box();
            assert!(bounds.min().iter().all(|v| *v >= 0.0) && bounds.max().iter().all(|v| *v <= 1.0));
        }
    }
}
