//! Plants: a few flat quads scattered over the block, each showing a part of the plant's texture.
//!
//! The quads stand at random places and in random directions, but on a coarse grid, and no two lie
//! in one plane. All arrangements are made in advance; a block picks one by its position alone.

use crate::procedural_texture::TEXELS_PER_BLOCK;
use crate::procedural_texture::drawing::Area;
use crate::procedural_texture::graph::Rng;
use common::glm::{Vec2, Vec3};
use std::f32::consts::{FRAC_PI_2, PI, TAU};
use std::sync::Arc;

/// Quads of every plant.
pub const PLANT_QUADS: usize = 6;
/// Plants reach up to this many blocks above their root.
pub const MAX_PLANT_HEIGHT: f32 = 2.0;

/// Distance between the places quads can stand at, in blocks.
const STEP: f32 = 1.0 / 8.0;
/// Quads turn by multiples of this.
const TURN: f32 = PI / TURNS as f32;
/// Directions a quad seen from both sides can have.
const TURNS: usize = 8;
/// Arrangements per plant: enough that a meadow does not repeat visibly.
const ARRANGEMENTS: u64 = 64;

/// One quad of a plant, standing upright or leaning away from the middle of the block.
#[derive(Clone, Debug)]
pub struct PlantPart {
    /// Parts of the texture it may show, their roots in the middle of the lower edge.
    pub areas: Vec<Area>,
    /// Angles by which it may lean, in degrees.
    pub leans: &'static [f32],
    /// Height above the ground at which it lies face up, as blossoms seen from above do.
    pub lies_at: Option<f32>,
    /// Half the width of what stands on the ground, in blocks. The quad moves towards the middle
    /// until all of it is over the block, so that nothing floats beside the edge of a step.
    pub root: f32,
}

impl PlantPart {
    pub fn standing(areas: Vec<Area>, leans: &'static [f32]) -> Self {
        Self {
            areas,
            leans,
            lies_at: None,
            root: 0.0,
        }
    }

    /// `leans` are from level.
    pub fn lying(area: Area, height: f32, leans: &'static [f32]) -> Self {
        Self {
            areas: vec![area],
            leans,
            lies_at: Some(height),
            root: 0.0,
        }
    }

    /// Sets half the width of the root, in pixels.
    pub fn rooted(mut self, half_width: f32) -> Self {
        self.root = half_width / TEXELS_PER_BLOCK as f32;
        self
    }

    /// How many steps from the middle the quad may stand along each axis when it faces `yaw`.
    fn max_steps(&self, yaw: f32) -> (i32, i32) {
        let (along_x, along_z) = match self.lies_at {
            Some(_) => (1.0, 1.0),
            None => (yaw.cos().abs(), yaw.sin().abs()),
        };
        let steps = |along: f32| ((0.5 - self.root * along) / STEP).max(0.0) as i32;
        (steps(along_x), steps(along_z))
    }
}

/// How the quads spread over the block.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PlantLayout {
    /// At random places up to this many eighths of a block from the middle along each axis. The
    /// first parts stand nearest to the middle.
    Scattered { reach: i32 },
    /// All around the middle, like the fronds of a fern.
    Rosette,
}

#[derive(Copy, Clone, Debug)]
pub struct PlantQuad {
    /// Relative to the block, the root at height 0. In the order of block quads: top left, bottom
    /// left, top right, bottom right of what the texture shows.
    pub corners: [Vec3; 4],
    pub tex_uv: [Vec2; 4],
}

#[derive(Clone, Debug)]
pub struct PlantShape {
    arrangements: Arc<[[PlantQuad; PLANT_QUADS]]>,
}

impl PlantShape {
    /// `resolution` is that of the texture.
    pub fn new(parts: &[PlantPart; PLANT_QUADS], layout: PlantLayout, resolution: u32) -> Self {
        for area in parts.iter().flat_map(|part| &part.areas) {
            assert!(
                area.x + area.width <= resolution && area.y + area.height <= resolution,
                "{area:?} lies outside of a texture of {resolution} pixels"
            );
        }
        Self {
            arrangements: (0..ARRANGEMENTS)
                .map(|seed| arrange(parts, layout, resolution, &mut Rng(seed)))
                .collect(),
        }
    }

    /// The quads of a plant; `choice` is a random number that belongs to its block.
    pub fn quads(&self, choice: u32) -> &[PlantQuad; PLANT_QUADS] {
        &self.arrangements[choice as usize % self.arrangements.len()]
    }

    pub fn arrangements(&self) -> &[[PlantQuad; PLANT_QUADS]] {
        &self.arrangements
    }

    /// Largest distance a quad reaches outside of the block.
    pub fn max_overhang(&self) -> f32 {
        self.arrangements
            .iter()
            .flatten()
            .flat_map(|quad| quad.corners)
            .flat_map(|p| [p.x, p.y, p.z])
            .map(|v| (-v).max(v - 1.0))
            .fold(0.0, f32::max)
    }
}

/// Places on the grid within `reach` steps around the middle, nearest first, as far apart as the
/// space allows but at most `gap` steps.
fn places(reach: i32, mut gap: f32, rng: &mut Rng) -> [(i32, i32); PLANT_QUADS] {
    let mut grid: Vec<(i32, i32)> = (-reach..=reach)
        .flat_map(|x| (-reach..=reach).map(move |z| (x, z)))
        .collect();
    loop {
        rng.shuffle(&mut grid);
        let mut taken: Vec<(i32, i32)> = Vec::with_capacity(PLANT_QUADS);
        for &(x, z) in &grid {
            let is_free = |&(ox, oz): &(i32, i32)| ((x - ox) as f32).hypot((z - oz) as f32) >= gap;
            if taken.len() < PLANT_QUADS && taken.iter().all(is_free) {
                taken.push((x, z));
            }
        }
        if let Ok(mut places) = <[_; PLANT_QUADS]>::try_from(taken) {
            places.sort_by_key(|(x, z)| x * x + z * z);
            return places;
        }
        gap *= 0.9;
    }
}

fn arrange(
    parts: &[PlantPart; PLANT_QUADS],
    layout: PlantLayout,
    resolution: u32,
    rng: &mut Rng,
) -> [PlantQuad; PLANT_QUADS] {
    let mut turns: [usize; TURNS] = std::array::from_fn(|i| i);
    let places = match layout {
        PlantLayout::Scattered { reach } => {
            rng.shuffle(&mut turns);
            places(reach, 2.4, rng)
        }
        PlantLayout::Rosette => {
            // Evenly around, rounded to the grid of directions
            let first = rng.int(0, 2) as usize;
            for (i, turn) in turns.iter_mut().enumerate() {
                *turn = first + (i as f32 * TAU / PLANT_QUADS as f32 / TURN).round() as usize;
            }
            let mut places = places(1, 1.0, rng);
            places.sort_by(|a, b| {
                (a.0 as f32)
                    .atan2(a.1 as f32)
                    .total_cmp(&(b.0 as f32).atan2(b.1 as f32))
            });
            places
        }
    };

    std::array::from_fn(|i| {
        let part = &parts[i];
        let mut yaw = turns[i] as f32 * TURN;
        let (max_x, max_z) = part.max_steps(yaw);
        let x = places[i].0.clamp(-max_x, max_x) as f32 * STEP;
        let z = places[i].1.clamp(-max_z, max_z) as f32 * STEP;
        // Lean away from the middle, so the plant spreads
        if layout != PlantLayout::Rosette && yaw.sin() * x + yaw.cos() * z < 0.0 {
            yaw += PI;
        }
        let lean = rng.pick(part.leans).to_radians();
        let mirrored = rng.unit() < 0.5;
        let area = rng.pick(&part.areas);
        let foot = Vec3::new(0.5 + x, part.lies_at.unwrap_or(0.0), 0.5 + z);
        plant_quad(
            area,
            foot,
            yaw,
            lean,
            part.lies_at.is_some(),
            mirrored,
            resolution,
        )
    })
}

/// The quad showing `area` with its root at `foot`, facing `yaw` and leaning that way by `lean`. If
/// it lies, `foot` is its middle and `lean` the angle by which it is not level.
fn plant_quad(
    area: Area,
    foot: Vec3,
    yaw: f32,
    lean: f32,
    lies: bool,
    mirrored: bool,
    resolution: u32,
) -> PlantQuad {
    let blocks = |pixels: u32| pixels as f32 / TEXELS_PER_BLOCK as f32;
    let (width, height) = (blocks(area.width), blocks(area.height));
    let front = Vec3::new(yaw.sin(), 0.0, yaw.cos());
    let right = Vec3::new(yaw.cos(), 0.0, -yaw.sin()) * (width * 0.5);
    let tilt = if lies { lean - FRAC_PI_2 } else { lean };
    let up = (Vec3::y() * tilt.cos() + front * tilt.sin()) * height;
    let bottom = if lies { foot - up * 0.5 } else { foot };

    PlantQuad {
        corners: [
            bottom - right + up,
            bottom - right,
            bottom + right + up,
            bottom + right,
        ],
        tex_uv: area_uv(area, resolution, mirrored),
    }
}

/// Texture coordinates of `area` at the top left, bottom left, top right and bottom right.
pub(super) fn area_uv(area: Area, resolution: u32, mirrored: bool) -> [Vec2; 4] {
    let unit = |pixels: u32| pixels as f32 / resolution as f32;
    let (mut u0, mut u1) = (unit(area.x), unit(area.x + area.width));
    if mirrored {
        (u0, u1) = (u1, u0);
    }
    let (v0, v1) = (unit(area.y), unit(area.y + area.height));
    [
        Vec2::new(u0, v0),
        Vec2::new(u0, v1),
        Vec2::new(u1, v0),
        Vec2::new(u1, v1),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn part(leans: &'static [f32]) -> PlantPart {
        PlantPart::standing(vec![Area::new(0, 0, 32, 64)], leans)
    }

    #[test]
    fn quads_stand_apart_on_the_grid_and_never_in_one_plane() {
        let parts = std::array::from_fn(|_| part(&[0.0, 8.0]));
        for layout in [
            PlantLayout::Scattered { reach: 2 },
            PlantLayout::Scattered { reach: 3 },
            PlantLayout::Rosette,
        ] {
            let shape = PlantShape::new(&parts, layout, 64);
            assert_eq!(shape.arrangements().len() as u64, ARRANGEMENTS);
            for quads in shape.arrangements() {
                let roots = quads.map(|q| (q.corners[1] + q.corners[3]) * 0.5);
                for (i, root) in roots.iter().enumerate() {
                    assert_eq!(root.y, 0.0);
                    for v in [root.x, root.z] {
                        let steps = (v - 0.5) / STEP;
                        assert!((steps - steps.round()).abs() < 1e-4, "{root}");
                    }
                    for (k, other) in roots.iter().enumerate().skip(i + 1) {
                        assert!(
                            (root - other).norm() > 0.9 * STEP,
                            "{layout:?}: two quads at one place"
                        );
                        let direction = |q: &PlantQuad| (q.corners[3] - q.corners[1]).normalize();
                        let turned = direction(&quads[i]).cross(&direction(&quads[k])).norm() > 0.1;
                        assert!(turned || layout == PlantLayout::Rosette, "two parallel quads");
                    }
                }
            }
        }
    }

    #[test]
    fn roots_stay_over_the_block() {
        let root = 10.0 / TEXELS_PER_BLOCK as f32;
        let parts = std::array::from_fn(|_| part(&[8.0]).rooted(10.0));
        let shape = PlantShape::new(&parts, PlantLayout::Scattered { reach: 3 }, 64);
        for quad in shape.arrangements().iter().flatten() {
            let middle = (quad.corners[1] + quad.corners[3]) * 0.5;
            let along = (quad.corners[3] - quad.corners[1]).normalize() * root;
            for end in [middle - along, middle + along] {
                for v in [end.x, end.z] {
                    assert!((-1e-4..=1.0001).contains(&v), "a root at {end}");
                }
            }
        }
    }

    #[test]
    fn standing_quads_lean_away_from_the_middle() {
        let parts = std::array::from_fn(|_| part(&[16.0]));
        let shape = PlantShape::new(&parts, PlantLayout::Scattered { reach: 3 }, 64);
        for quad in shape.arrangements().iter().flatten() {
            let from_middle = |p: Vec3| Vec2::new(p.x - 0.5, p.z - 0.5);
            let root = from_middle((quad.corners[1] + quad.corners[3]) * 0.5);
            let tip = from_middle((quad.corners[0] + quad.corners[2]) * 0.5);
            assert!((tip - root).dot(&root) >= -1e-4);
        }
    }
}
