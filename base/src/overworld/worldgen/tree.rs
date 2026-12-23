//! Trees: a straight trunk of whole blocks with roots, a few boughs of straight pieces at right angles,
//! and leaves around their ends, or tiers of hanging needles around the trunk.
//!
//! A tree is grown once per seed when its kind is created. Every place in the world picks one of
//! these, so placing a large tree costs no more than writing its blocks.

use super::hash;
use super::prop::{Prop, PropBounds, PropRng, PropSink, PropSite, Replace, tree_shade};
use crate::overworld::block::BlockState;
use crate::overworld::block_appearance::{BroadleafRole, ConiferRole, FoliageShade, FoliageVariant};
use crate::overworld::branch_shape::BranchShape;
use crate::procedural_texture::TEXELS_PER_BLOCK;
use crate::registry::StatelessBlock;
use common::glm::{self, I32Vec3, I64Vec3, Vec3};
use common::rayon::prelude::*;
use common::types::{HashMap, HashSet};
use std::f32::consts::{FRAC_PI_4, TAU};
use std::ops::Range;

/// Different trees per kind: enough that no two next to each other are the same.
const MODELS: u64 = 24;
/// Trunks go on this far below the ground, so nothing hangs in the air on slopes. Roots follow
/// the ground no further down than this.
const DEPTH: i32 = 3;
/// Roots go down steps of the ground up to this high.
const ROOT_STEP: i32 = 2;
/// Of roots at the trunk and at their tip, in texels.
const ROOT_THICKNESS: (f32, f32) = (20.0, 12.0);
/// The way boughs and roots leave the trunk. Neighbours in the list are across from each other, so
/// those that follow each other up the trunk keep it in balance.
const SIDES: [I32Vec3; 4] = [
    I32Vec3::new(1, 0, 0),
    I32Vec3::new(-1, 0, 0),
    I32Vec3::new(0, 0, 1),
    I32Vec3::new(0, 0, -1),
];

#[derive(Clone)]
pub struct TreeBlocks {
    pub log: BlockState<StatelessBlock>,
    pub branch: BlockState<StatelessBlock>,
    pub leaves: BlockState<StatelessBlock>,
}

/// A straight column of whole blocks.
#[derive(Clone, Debug)]
pub struct Trunk {
    pub height: f32,
    /// Of each side, in blocks.
    pub width: i32,
}

impl Trunk {
    /// The cells across the trunk along X and Z.
    fn across(&self) -> Range<i32> {
        let first = -(self.width / 2);
        first..first + self.width
    }

    /// The middle at a height.
    fn at(&self, y: f32) -> Vec3 {
        let across = self.across();
        let middle = (across.start + across.end) as f32 * 0.5;
        Vec3::new(middle, y, middle)
    }
}

/// A tree with a round crown: boughs with leaves around their ends.
#[derive(Clone, Debug)]
pub struct Broadleaf {
    pub trunk: Trunk,
    pub boughs: u32,
    /// Of the lowest boughs; the upper ones are shorter.
    pub length: f32,
    /// How far boughs go up on their way out, and down again at their ends, in blocks.
    pub rise: i32,
    pub droop: i32,
    /// Thickness of the lowest boughs at the trunk, in texels.
    pub thickness: f32,
    /// Where the lowest bough starts, as a share of the height.
    pub first: f32,
    /// Radius of the leaves around the end of a bough, and their height relative to it.
    pub leaves: f32,
    pub flatness: f32,
}

/// Tiers of hanging boughs around an upright trunk.
#[derive(Clone, Debug)]
pub struct Conifer {
    pub trunk: Trunk,
    /// Of the lowest tier.
    pub radius: f32,
}

#[derive(Clone, Debug)]
pub enum TreeForm {
    /// A slender trunk with a small crown; the range of its height.
    Sapling {
        height: (f32, f32),
    },
    Broadleaf(Broadleaf),
    Conifer(Conifer),
}

#[derive(Copy, Clone, Debug, PartialEq)]
enum Part {
    Trunk,
    Branch(BranchShape),
    /// The shade is that of the tree.
    Leaves(FoliageVariant),
}

struct Model {
    parts: Vec<([i8; 3], Part)>,
    roots: Vec<Root>,
}

/// A root on its way out of the trunk. How high it lies depends on the ground of the place.
struct Root {
    /// In the trunk.
    start: I32Vec3,
    /// The columns it goes through, each one beside the one before.
    columns: Vec<glm::I32Vec2>,
}

impl Root {
    /// The cells of the root on ground whose first empty cell in a column is at `ground_at`.
    fn cells(&self, ground_at: impl Fn(i32, i32) -> i32) -> Vec<(I32Vec3, BranchShape)> {
        let mut cells = Vec::new();
        let mut last = self.start;
        for (i, column) in self.columns.iter().enumerate() {
            let ground = ground_at(column.x, column.y);
            // Uphill it disappears in the ground, and it does not climb down cliffs
            if ground > last.y || ground < (last.y - ROOT_STEP).max(-DEPTH) {
                break;
            }
            let thickness = if i + 1 == self.columns.len() {
                ROOT_THICKNESS.1
            } else {
                ROOT_THICKNESS.0
            };
            // Out over the edge, then down
            let outwards = I32Vec3::new(column.x, last.y, column.y);
            let down = (ground..last.y)
                .rev()
                .map(|y| I32Vec3::new(column.x, y, column.y));
            for cell in std::iter::once(outwards).chain(down) {
                cells.push((cell, BranchShape::root(last - cell, thickness)));
                last = cell;
            }
        }
        cells
    }
}

pub struct Tree {
    blocks: TreeBlocks,
    models: Vec<Model>,
    bounds: PropBounds,
}

impl Tree {
    pub fn new(blocks: TreeBlocks, form: TreeForm) -> Self {
        let models: Vec<Model> = (0..MODELS)
            .into_par_iter()
            .map(|seed| Growth::new(seed).grow(&form))
            .collect();
        let offsets = models
            .iter()
            .flat_map(|model| &model.parts)
            .map(|(offset, _)| I64Vec3::from(offset.map(i64::from)));
        let roots = models.iter().flat_map(|model| &model.roots);
        let root_ends = roots.flat_map(|root| {
            let columns = root.columns.iter();
            columns.map(|column| I64Vec3::new(column.x as i64, -DEPTH as i64, column.y as i64))
        });
        let bounds = offsets.chain(root_ends).fold(
            PropBounds {
                min: I64Vec3::zeros(),
                max: I64Vec3::zeros(),
            },
            |bounds, offset| PropBounds {
                min: bounds.min.inf(&offset),
                max: bounds.max.sup(&offset),
            },
        );
        Self {
            blocks,
            models,
            bounds,
        }
    }
}

impl Prop for Tree {
    fn bounds(&self) -> PropBounds {
        self.bounds
    }

    fn place(&self, site: PropSite, rng: &mut PropRng, sink: &mut dyn PropSink) {
        let model = &self.models[(rng.next_u64() % MODELS) as usize];
        let shade = tree_shade(site, rng);
        for (offset, part) in &model.parts {
            let offset = I64Vec3::from(offset.map(i64::from));
            let in_ground = offset.y < 0;
            match *part {
                Part::Trunk => {
                    let replace = if in_ground {
                        Replace::IfEmpty
                    } else {
                        Replace::Always
                    };
                    sink.set(offset, self.blocks.log, replace);
                }
                Part::Branch(shape) => {
                    sink.set(
                        offset,
                        self.blocks.branch.with_variant(shape),
                        Replace::IfYielding,
                    );
                }
                Part::Leaves(variant) => {
                    let variant = FoliageVariant { shade, ..variant };
                    sink.set(offset, self.blocks.leaves.with_variant(variant), Replace::IfEmpty);
                }
            }
        }
        for root in &model.roots {
            let cells = root.cells(|x, z| sink.ground_at(x as i64, z as i64) as i32);
            for (cell, shape) in cells {
                let block = self.blocks.branch.with_variant(shape);
                sink.set(glm::convert(cell), block, Replace::IfYielding);
            }
        }
    }
}

/// A tree that is growing. Its trunk goes through the cell (0, 0, 0).
struct Growth {
    rng: PropRng,
    trunk: HashSet<I32Vec3>,
    branches: HashMap<I32Vec3, BranchShape>,
    /// The direction out of the leaves, and how far outside in a cloud the cell is, or the radius of
    /// its tier.
    leaves: HashMap<I32Vec3, (Vec3, f32)>,
    roots: Vec<Root>,
}

/// Tiers of conifers up to this radius lie close around the trunk.
const COLLAR_REACH: f32 = 1.75;
/// Tiers of conifers wider than this rest on boughs.
const BOUGH_REACH: f32 = 2.6;

fn cell_of(point: Vec3) -> I32Vec3 {
    point.map(|v| v.floor() as i32)
}

fn middle_of(cell: I32Vec3) -> Vec3 {
    glm::convert::<_, Vec3>(cell).add_scalar(0.5)
}

fn texels(branch: &BranchShape) -> f32 {
    branch.width() * TEXELS_PER_BLOCK as f32
}

impl Growth {
    fn new(seed: u64) -> Self {
        Self {
            rng: PropRng::new(hash::combine(seed, 0x7_4ee5)),
            trunk: HashSet::default(),
            branches: HashMap::default(),
            leaves: HashMap::default(),
            roots: Vec::new(),
        }
    }

    fn grow(mut self, form: &TreeForm) -> Model {
        let is_conifer = matches!(form, TreeForm::Conifer(_));
        match form {
            TreeForm::Sapling { height } => self.sapling(*height),
            TreeForm::Broadleaf(form) => self.broadleaf(form),
            TreeForm::Conifer(form) => self.conifer(form),
        }

        let entry = |offset: I32Vec3, part: Part| (offset.map(|v| v as i8).into(), part);
        let mut model: Vec<([i8; 3], Part)> = Vec::new();
        for cell in &self.trunk {
            model.push(entry(*cell, Part::Trunk));
        }
        for (cell, branch) in &self.branches {
            model.push(entry(*cell, Part::Branch(*branch)));
        }
        for (cell, (out, reach)) in &self.leaves {
            if self.is_wood(*cell) {
                continue;
            }
            let octant = (out.z.atan2(out.x) / FRAC_PI_4).round().rem_euclid(8.0) as u8;
            let shade = FoliageShade::default();
            let holds = |offset: I32Vec3| self.leaves.contains_key(&(cell + offset));
            // Further leaves out of the crown
            let step = octant as f32 * FRAC_PI_4;
            let (x, z) = (
                I32Vec3::x() * step.cos().round() as i32,
                I32Vec3::z() * step.sin().round() as i32,
            );
            let is_diagonal = x != I32Vec3::zeros() && z != I32Vec3::zeros();
            let has_outer = holds(x + z) || (is_diagonal && (holds(x) || holds(z)));
            let variant = if is_conifer {
                let role = match (out.y > 0.9, *reach <= COLLAR_REACH, has_outer) {
                    (true, ..) => ConiferRole::Tip,
                    (_, true, _) => ConiferRole::Collar,
                    (_, _, true) => ConiferRole::TierInner,
                    _ => ConiferRole::TierEdge,
                };
                FoliageVariant::conifer(role, octant, shade)
            } else {
                let role = match (holds(I32Vec3::y()), holds(-I32Vec3::y()), has_outer) {
                    (false, ..) => BroadleafRole::Top,
                    (_, false, _) => BroadleafRole::Under,
                    (_, _, true) => BroadleafRole::Core,
                    _ => BroadleafRole::Side,
                };
                FoliageVariant::broadleaf(role, octant, shade)
            };
            model.push(entry(*cell, Part::Leaves(variant)));
        }
        // The maps have no order
        model.sort_unstable_by_key(|(offset, _)| *offset);
        Model {
            parts: model,
            roots: self.roots,
        }
    }

    fn is_wood(&self, cell: I32Vec3) -> bool {
        self.trunk.contains(&cell) || self.branches.contains_key(&cell)
    }

    fn trunk(&mut self, trunk: &Trunk) {
        for y in -DEPTH..trunk.height.round() as i32 {
            for x in trunk.across() {
                self.trunk.extend(trunk.across().map(|z| I32Vec3::new(x, y, z)));
            }
        }
    }

    /// Wood that starts in the cell `from` and goes on by each of `steps` in turn, from where it
    /// leaves the wood that is there already. It gets thinner from `thickness.0` to `thickness.1`
    /// texels. Returns the last cell.
    fn limb(&mut self, from: I32Vec3, steps: &[I32Vec3], thickness: (f32, f32)) -> I32Vec3 {
        let mut cells = vec![from];
        for step in steps {
            let length = step.abs().max();
            assert_eq!(length, step.abs().sum(), "limbs have right angles");
            for _ in 0..length {
                cells.push(cells[cells.len() - 1] + step / length);
            }
        }
        let start = cells.iter().rposition(|cell| self.is_wood(*cell)).unwrap_or(0);
        let mut limit = self.branches.get(&cells[start]).map_or(f32::MAX, texels);
        for i in start + 1..cells.len() {
            let along = i as f32 / (cells.len() - 1) as f32;
            let width = thickness.0 * (thickness.1 / thickness.0).powf(along);
            // No thicker than what it grows out of
            let shape = BranchShape::new(cells[i - 1] - cells[i], width.min(limit));
            limit = texels(&shape);
            self.branches.insert(cells[i], shape);
        }
        cells[cells.len() - 1]
    }

    /// Leaves around `middle`.
    fn cloud(&mut self, middle: Vec3, radius: f32, flatness: f32) {
        const ROUGHNESS: f32 = 0.16;
        let seed = self.rng.next_u64();
        let turns: [f32; 2] = std::array::from_fn(|_| self.rng.between(0.0, TAU));
        let reach = radius as i32 + 2;
        for i in 0..(2 * reach + 1).pow(3) {
            let side = 2 * reach + 1;
            let around = I32Vec3::new(i % side, i / side % side, i / side / side).add_scalar(-reach);
            let cell = cell_of(middle) + around;
            let d = middle_of(cell) - middle;
            // Flatter below than above
            let height = radius * flatness * if d.y > 0.0 { 1.0 } else { 0.72 };
            let relative = Vec3::new(d.x / radius, d.y / height, d.z / radius);
            let angle = d.z.atan2(d.x);
            let wave = 0.6 * (3.0 * angle + turns[0]).sin() + 0.4 * (2.0 * angle - d.y + turns[1]).sin();
            let ragged = hash::unit_f32(hash::hash3(seed, cell.x as i64, cell.y as i64, cell.z as i64));
            let distance = relative.norm();
            if distance >= 1.0 + ROUGHNESS * (wave - 0.5 * ragged) {
                continue;
            }
            // Clouds that overlap look like one: each cell belongs to the closest
            if self.leaves.get(&cell).is_none_or(|(_, other)| distance < *other) {
                let out = Vec3::new(relative.x, relative.y * 0.9, relative.z);
                let out = out.try_normalize(1e-3).unwrap_or_else(Vec3::y);
                self.leaves.insert(cell, (out, distance));
            }
        }
    }

    fn sapling(&mut self, height: (f32, f32)) {
        let height = self.rng.between(height.0, height.1).round() as i32;
        // The first cell is the parent of the one above it, and always in the ground
        let top = self.limb(
            I32Vec3::new(0, -2, 0),
            &[I32Vec3::y() * (height + 2)],
            (20.0, 16.0),
        );
        let mut ends = vec![top + I32Vec3::y()];
        let first = self.rng.next_u64() as usize;
        for k in 0..3 {
            let out = SIDES[(first + k) % 4];
            let from = top - I32Vec3::y() * (2 - k as i32);
            ends.push(self.limb(from, &[out * 2, I32Vec3::y()], (12.0, 8.0)));
        }
        for end in ends {
            let radius = 1.95 * self.rng.between(0.92, 1.1);
            self.cloud(middle_of(end), radius, 0.8);
        }
    }

    fn broadleaf(&mut self, form: &Broadleaf) {
        let trunk = Trunk {
            height: form.trunk.height * self.rng.between(0.9, 1.12),
            ..form.trunk
        };
        let height = trunk.height;
        self.trunk(&trunk);
        // Where leaves grow, and how large they are there
        let mut ends = Vec::new();

        let first = self.rng.next_u64() as usize;
        for i in 0..form.boughs {
            let up = i as f32 / (form.boughs - 1).max(1) as f32;
            let from = cell_of(trunk.at(height * (form.first + (0.92 - form.first) * up)));
            let out = SIDES[(first + i as usize) % 4];
            // To the left and to the right in turn, so the crown is round
            let aside = I32Vec3::new(out.z, 0, out.x) * if (i / 4 + i / 2) % 2 == 0 { 1 } else { -1 };
            let length = form.length * (1.0 - 0.38 * up) * self.rng.between(0.88, 1.12);
            let part = |share: f32| (length * share).round().max(1.0) as i32;

            let thickness = form.thickness * (1.0 - 0.3 * up);
            let knot = self.limb(
                from,
                &[out * part(0.5), I32Vec3::y() * form.rise],
                (thickness, 12.0),
            );
            let end = self.limb(
                knot,
                &[out * part(0.25), aside * part(0.4), -I32Vec3::y() * form.droop],
                (12.0, 6.0),
            );
            let twig = self.limb(knot, &[-aside * part(0.35), I32Vec3::y()], (8.0, 6.0));
            let corner = knot + out * part(0.35);
            ends.extend([(end, 1.0), (twig, 0.9), (corner, 0.85)].map(|(end, size)| (middle_of(end), size)));
        }

        let leader = [I32Vec3::y() * (height * 0.16 + 1.0).round() as i32];
        let leader = self.limb(cell_of(trunk.at(height - 0.5)), &leader, (16.0, 8.0));
        ends.push((middle_of(leader), 1.05));
        // The end of the trunk stays hidden
        ends.push((trunk.at(height) + Vec3::y() * 1.1, 0.95));
        for (end, size) in ends {
            let radius = form.leaves * size * self.rng.between(0.9, 1.1);
            self.cloud(end, radius, form.flatness);
        }
        self.cover_trunk(height - 1.5);
        self.roots(&trunk);
    }

    /// Leaves on the parts of the trunk above `from` that one would see from above.
    fn cover_trunk(&mut self, from: f32) {
        let tops: Vec<I32Vec3> = self
            .trunk
            .iter()
            .filter(|cell| cell.y as f32 >= from)
            .map(|cell| cell + I32Vec3::y())
            .filter(|above| !self.trunk.contains(above))
            .collect();
        for above in tops {
            self.leaves.entry(above).or_insert((Vec3::y(), 1.0));
        }
    }

    /// A root on each side of the trunk.
    fn roots(&mut self, trunk: &Trunk) {
        for out in SIDES {
            let along = trunk.across().start + self.rng.between(0.0, trunk.width as f32) as i32;
            let lane = I32Vec3::new(out.z, 0, out.x).abs() * along;
            // Beside the foot of the trunk
            let foot = (0..=4).map(|i| lane + out * i);
            let Some(start) = foot.filter(|cell| self.trunk.contains(cell)).last() else {
                continue;
            };
            let length = self.rng.between(1.3, trunk.width as f32 * 0.5 + 2.0) as i32;
            self.roots.push(Root {
                start,
                columns: (1..=length).map(|i| (start + out * i).xz()).collect(),
            });
        }
    }

    fn conifer(&mut self, form: &Conifer) {
        let size = self.rng.between(0.88, 1.12);
        let height = form.trunk.height * size;
        let radius = form.radius * (0.5 + 0.5 * size);
        let lowest = (height * 0.17).round().max(2.0);
        let reach_at = |y: f32| {
            let up = (y - lowest) / (height - lowest);
            radius * (1.0 - up).powf(0.85) + 0.75
        };
        // The trunk ends with the boughs, or it would show between the narrow tiers above
        let carried = (lowest as i32..height as i32).take_while(|y| reach_at(*y as f32) > BOUGH_REACH);
        let trunk = Trunk {
            height: lowest + carried.count() as f32,
            ..form.trunk
        };
        self.trunk(&trunk);
        if trunk.width > 1 {
            self.roots(&trunk);
        }
        let middle = trunk.at(0.0);
        let mut y = lowest;
        while y < height - 1.0 {
            let reach = reach_at(y);
            // Boughs that carry the tier, seen from below
            if reach > BOUGH_REACH {
                for out in SIDES {
                    let from = cell_of(middle + Vec3::y() * (y + 0.5));
                    self.limb(from, &[out * (reach - 1.6).round() as i32], (8.0, 6.0));
                }
            }
            // A skirt of several layers, the upper ones narrower
            let (layers, narrower) = match reach {
                ..=1.5 => (2, 0.2),
                ..=2.2 => (2, 0.3),
                _ => (3, 0.3),
            };
            let turn = self.rng.between(0.0, TAU);
            for k in 0..layers {
                let layer = y + k as f32;
                // At least all around the trunk, above it as narrow as they get
                let least = if layer < trunk.height {
                    trunk.width as f32 * 0.5 + 0.75
                } else {
                    0.0
                };
                let reach = (reach * (1.0 - narrower * k as f32)).max(least);
                self.tier(middle + Vec3::y() * layer, reach, turn);
            }
            y += layers as f32;
        }
        for k in 0..2 {
            let cell = cell_of(middle + Vec3::y() * (y - 1.0 + k as f32));
            self.leaves.insert(cell, (Vec3::y(), 0.0));
        }
    }

    /// A ring of hanging needles; `turn` rotates its uneven outline.
    fn tier(&mut self, middle: Vec3, radius: f32, turn: f32) {
        let reach = radius as i32 + 2;
        for dx in -reach..=reach {
            for dz in -reach..=reach {
                let cell = cell_of(middle) + I32Vec3::new(dx, 0, dz);
                let d = Vec3::new(
                    cell.x as f32 + 0.5 - middle.x,
                    0.0,
                    cell.z as f32 + 0.5 - middle.z,
                );
                let (distance, angle) = (d.norm(), d.z.atan2(d.x));
                // Nothing is seen of what is further inside
                if distance <= radius - 2.3 || distance >= radius + 0.28 * (3.0 * angle + turn).sin() {
                    continue;
                }
                let out = (d / distance.max(0.3) + Vec3::y() * 0.5).normalize();
                self.leaves.entry(cell).or_insert((out, radius));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::overworld::worldgen::presets;

    fn cell(offset: [i8; 3]) -> I32Vec3 {
        I32Vec3::from(offset.map(i32::from))
    }

    #[test]
    fn trees_hold_together() {
        for (name, form) in presets::tree_forms() {
            let (mut roles, mut octants) = (HashSet::default(), HashSet::default());
            let (mut height, mut reach) = (0, 0);

            for seed in 0..MODELS {
                let model = Growth::new(seed).grow(&form);
                let parts: HashMap<I32Vec3, Part> = model.parts.iter().map(|(o, p)| (cell(*o), *p)).collect();
                assert_eq!(parts.len(), model.parts.len(), "{name}: two parts in one cell");
                assert!(
                    !matches!(parts[&I32Vec3::zeros()], Part::Leaves(_)),
                    "{name}: no foot"
                );

                for (at, part) in &parts {
                    match part {
                        Part::Trunk => {
                            let above = |up: i32| parts.get(&(at + I32Vec3::y() * up));
                            let covered = matches!(above(1), Some(Part::Trunk))
                                || (1..12).any(|up| matches!(above(up), Some(Part::Leaves(_))));
                            assert!(covered, "{name}: the trunk is open to the sky at {at}");
                        }
                        Part::Branch(shape) => {
                            let parent = parts.get(&(at + shape.parent()));
                            let grows_from_ground = at.y < 0;
                            if let Some(Part::Branch(parent)) = parent {
                                assert!(shape.width() <= parent.width(), "{name}: thicker at {at}");
                            }
                            assert!(
                                grows_from_ground || matches!(parent, Some(Part::Trunk | Part::Branch(_))),
                                "{name}: the branch at {at} hangs in the air"
                            );
                        }
                        Part::Leaves(variant) => {
                            assert!(at.y >= 1, "{name}: leaves on the ground at {at}");
                            roles.insert(variant.role);
                            octants.insert(variant.octant);
                        }
                    }
                    height = height.max(at.y + 1);
                    reach = reach.max(at.x.abs().max(at.z.abs()));
                }
            }

            assert_eq!(octants.len(), 8, "{name}");
            assert!(roles.len() >= 2, "{name}: {roles:?}");
            assert!(
                reach <= 16 && height <= 40,
                "{name} is too large: {reach}, {height}"
            );
        }
    }

    /// Every part of a root lies on the ground or on another part, whatever the slope.
    #[test]
    fn roots_follow_the_ground() {
        let (_, form) = presets::tree_forms()
            .into_iter()
            .find(|(name, _)| *name == "oak")
            .unwrap();
        // How far the ground falls towards +X per block
        for slope in [-1.0f32, -0.5, 0.0, 0.4, 1.0, 1.7, 9.0] {
            let ground_at = |x: i32, _z: i32| (-slope * x as f32).round() as i32;
            let mut count = 0;
            for seed in 0..MODELS {
                let model = Growth::new(seed).grow(&form);
                assert!(!model.roots.is_empty());
                for root in &model.roots {
                    let cells = root.cells(ground_at);
                    count += cells.len();
                    let mut last = root.start;
                    for (i, (cell, shape)) in cells.iter().enumerate() {
                        assert_eq!(cell + shape.parent(), last, "slope {slope}");
                        assert!(
                            cell.y >= ground_at(cell.x, cell.z),
                            "slope {slope}: in the ground"
                        );
                        let is_carried = cell.y == ground_at(cell.x, cell.z)
                            || cells
                                .get(i + 1)
                                .is_some_and(|(next, _)| *next == cell - I32Vec3::y());
                        assert!(is_carried, "slope {slope}: hangs in the air at {cell}");
                        last = *cell;
                    }
                }
            }
            assert!(count > 0, "slope {slope}: no roots");
        }
    }

    #[test]
    fn sapling_trunks_stand_upright() {
        for seed in 0..MODELS {
            let model = Growth::new(seed).grow(&TreeForm::Sapling { height: (5.0, 6.5) });
            let upright = model.parts.iter().filter(|(offset, part)| {
                offset[0] == 0
                    && offset[2] == 0
                    && matches!(part, Part::Branch(shape) if shape.parent() == -I32Vec3::y())
            });
            // Nothing beside the axis, where the trunk would have a kink
            assert!(upright.count() >= 5);
        }
    }
}
