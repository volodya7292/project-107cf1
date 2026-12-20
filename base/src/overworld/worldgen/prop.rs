//! Props: objects scattered over the terrain surface (trees, boulders, ...).
//!
//! A [`PropDistribution`] combines a position provider ([`Positions`]), placement rules and a [`Prop`].
//! Placement is a pure function of the world seed and the terrain, so a prop that crosses cluster
//! borders is generated identically by every cluster it touches.

use super::density::{Density, Salt};
use super::hash;
use crate::overworld::block::BlockState;
use crate::overworld::block_appearance::{
    BranchDir, BroadleafRole, ConiferRole, FoliageShade, FoliageVariant,
};
use crate::registry::StatelessBlock;
use common::glm::I64Vec3;
use common::types::HashSet;
use std::ops::{Range, RangeInclusive};
use std::sync::Arc;

/// Small deterministic RNG handed to props.
pub struct PropRng(u64);

impl PropRng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        hash::mix64(self.0)
    }

    /// Uniform in `[0, 1)`.
    pub fn unit(&mut self) -> f32 {
        hash::unit_f32(self.next_u64())
    }

    pub fn range(&mut self, range: RangeInclusive<u32>) -> u32 {
        let (lo, hi) = (*range.start(), *range.end());
        assert!(lo <= hi);
        lo + (self.next_u64() % (hi - lo + 1) as u64) as u32
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Replace {
    /// Only fill cells that are empty and contain no liquid (leaves, decorations).
    IfEmpty,
    /// Always overwrite (trunks).
    Always,
}

/// Receives the blocks of a prop. Positions are relative to the prop's anchor.
pub trait PropSink {
    fn set(&mut self, offset: I64Vec3, block: BlockState<StatelessBlock>, replace: Replace);
}

/// Conservative box (inclusive, relative to the anchor) containing every block a prop may place.
#[derive(Copy, Clone, Debug)]
pub struct PropBounds {
    pub min: I64Vec3,
    pub max: I64Vec3,
}

/// World context where a prop is placed, used for coherent spatial variation across nearby props.
#[derive(Copy, Clone, Debug, Default)]
pub struct PropSite {
    pub anchor: I64Vec3,
    pub world_seed: u64,
}

pub trait Prop: Send + Sync {
    fn bounds(&self) -> PropBounds;

    /// Places the prop. The anchor is the first empty cell above the ground.
    /// Must only write inside [`Prop::bounds`] and must be deterministic for a given `site` and `rng`.
    fn place(&self, site: PropSite, rng: &mut PropRng, sink: &mut dyn PropSink);
}

/// Where a distribution tries to place props.
#[derive(Clone, Debug)]
pub enum Positions {
    /// One candidate per `spacing x spacing` grid cell, offset randomly by up to `jitter * spacing`.
    /// With `jitter < 1` candidates keep at least `(1 - jitter) * spacing` blocks apart.
    JitteredGrid { spacing: u32, jitter: f32 },
}

/// Conditions a candidate position must satisfy.
#[derive(Clone, Debug)]
pub enum PlacementRule {
    /// The ground block's Y must be in range.
    GroundY(Range<i64>),
    /// Max height difference between the ground and its 4 horizontal neighbours.
    MaxSlope(u32),
    /// The ground block must be one of these block ids.
    OnBlocks(Vec<u16>),
    /// The owning biome's blend weight at the position must be at least this (avoids props on biome edges).
    MinBiomeWeight(f32),
}

pub struct PropDistribution {
    pub(super) prop: Arc<dyn Prop>,
    pub(super) positions: Positions,
    pub(super) chance: f32,
    pub(super) density: Option<Density>,
    pub(super) rules: Vec<PlacementRule>,
    pub(super) salt: Salt,
}

impl PropDistribution {
    pub fn new(salt: impl Into<Salt>, prop: impl Prop + 'static, positions: Positions) -> Self {
        let Positions::JitteredGrid { spacing, jitter } = &positions;
        assert!(*spacing > 0, "grid spacing must be positive");
        assert!((0.0..=1.0).contains(jitter), "jitter must be in [0, 1]");

        Self {
            prop: Arc::new(prop),
            positions,
            chance: 1.0,
            density: None,
            rules: Vec::new(),
            salt: salt.into(),
        }
    }

    /// Probability that a candidate is kept.
    pub fn chance(mut self, chance: f32) -> Self {
        self.chance = chance;
        self
    }

    /// Multiplies the chance by `clamp(field, 0, 1)` at the ground position, e.g. for forest patches.
    pub fn density(mut self, field: impl Into<Density>) -> Self {
        self.density = Some(field.into());
        self
    }

    pub fn rule(mut self, rule: PlacementRule) -> Self {
        self.rules.push(rule);
        self
    }
}

// Built-in props
// --------------------------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub enum TreeShape {
    /// Deciduous: an irregular ellipsoid canopy around the trunk top. Radii in blocks.
    Round { radius: (f32, f32) },
    /// Spruce: filled layers from a raised crown up to a leaf tip. Every second layer
    /// reaches farther out, and taller trees get the wider crowns of `radius`.
    Conifer { radius: (f32, f32) },
}

/// Smooth 2D value noise in `[-1, 1]` for natural forest-stand foliage shade patches.
fn shade_patch_noise(seed: u64, x: f64, z: f64) -> f32 {
    let xi = x.floor() as i64;
    let zi = z.floor() as i64;
    let fx = (x - xi as f64) as f32;
    let fz = (z - zi as f64) as f32;
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uz = fz * fz * (3.0 - 2.0 * fz);
    let corner = |cx: i64, cz: i64| hash::unit_f32(hash::hash2(seed, cx, cz)) * 2.0 - 1.0;
    let a = corner(xi, zi) + (corner(xi + 1, zi) - corner(xi, zi)) * ux;
    let b = corner(xi, zi + 1) + (corner(xi + 1, zi + 1) - corner(xi, zi + 1)) * ux;
    a + (b - a) * uz
}

/// Picks one foliage shade per tree: smoothly clustered over forest stands with gentle
/// tree-to-tree variation.
fn tree_shade(site: PropSite, rng: &mut PropRng) -> FoliageShade {
    let seed = hash::combine(site.world_seed, 0x72ee_54ad_e001);
    let patch = shade_patch_noise(seed, site.anchor.x as f64 / 36.0, site.anchor.z as f64 / 36.0);
    let jitter = (rng.unit() - 0.5) * 0.6;
    let v = patch * 0.75 + jitter;
    if v < -0.22 {
        FoliageShade::Dark
    } else if v > 0.22 {
        FoliageShade::Light
    } else {
        FoliageShade::Neutral
    }
}

/// Horizontal 8-way octant (`0..8`, 45° steps) pointing away from `(0, 0)`.
fn octant_of(dx: i64, dz: i64) -> u8 {
    let step = (dz as f32).atan2(dx as f32) / std::f32::consts::FRAC_PI_4;
    (step.round() as i32).rem_euclid(8) as u8
}

/// Unit grid step corresponding to an 8-way octant (`-1..=1` per axis).
fn octant_step(octant: u8) -> (i64, i64) {
    let angle = octant as f32 * std::f32::consts::FRAC_PI_4;
    (angle.cos().round() as i64, angle.sin().round() as i64)
}

#[derive(Clone)]
pub struct Tree {
    /// `[thick, medium, thin]` trunk blocks; tapers inside the crown.
    pub logs: [BlockState<StatelessBlock>; 3],
    /// Optional diagonal branch block for forked boughs on larger broadleaf trees.
    pub branch: Option<BlockState<StatelessBlock>>,
    pub leaves: BlockState<StatelessBlock>,
    pub trunk_height: RangeInclusive<u32>,
    pub shape: TreeShape,
}

impl Tree {
    fn max_radius(&self) -> i64 {
        match &self.shape {
            TreeShape::Round { radius } => radius.1.ceil() as i64,
            TreeShape::Conifer { radius } => (radius.1 + 0.35).floor() as i64,
        }
    }

    fn place_round(&self, site: PropSite, rng: &mut PropRng, sink: &mut dyn PropSink, radius: (f32, f32)) {
        let height = rng.range(self.trunk_height.clone()) as i64;
        let r = radius.0 + (radius.1 - radius.0) * rng.unit();
        let rv = (r * 0.8).max(1.5);
        let center_y = height - 1;
        let ri = r.ceil() as i64;
        let rvi = rv.ceil() as i64;
        let trim_seed = rng.next_u64();
        let shade = tree_shade(site, rng);
        let top_octant = (rng.next_u64() & 7) as u8;

        // Collect all canopy cells first so each cell's role depends on its neighbours in the crown
        let mut cells = HashSet::default();
        for dy in (1 - center_y).max(-rvi)..=rvi {
            for dz in -ri..=ri {
                for dx in -ri..=ri {
                    let dist = (dx * dx + dz * dz) as f32 / (r * r) + (dy * dy) as f32 / (rv * rv);
                    // Ragged outer shell
                    let trim = hash::unit_f32(hash::hash3(trim_seed, dx, dy, dz)) * 0.35;
                    if dist <= 1.0 - trim {
                        cells.insert((dx, center_y + dy, dz));
                    }
                }
            }
        }

        for &(dx, y, dz) in &cells {
            if (dx, dz) == (0, 0) && y < height {
                continue;
            }
            let has_above = cells.contains(&(dx, y + 1, dz));
            let has_below = cells.contains(&(dx, y - 1, dz));
            let octant = if (dx, dz) == (0, 0) {
                top_octant
            } else {
                octant_of(dx, dz)
            };
            let role = if !has_above {
                BroadleafRole::Top
            } else if !has_below {
                BroadleafRole::Under
            } else if (dx, dz) == (0, 0) {
                BroadleafRole::Core
            } else {
                let (ox, oz) = octant_step(octant);
                let has_outer = cells.contains(&(dx + ox, y, dz + oz))
                    || (ox != 0
                        && oz != 0
                        && (cells.contains(&(dx + ox, y, dz)) || cells.contains(&(dx, y, dz + oz))));
                if has_outer {
                    BroadleafRole::Core
                } else {
                    BroadleafRole::Side
                }
            };
            let leaf = self
                .leaves
                .with_variant(FoliageVariant::broadleaf(role, octant, shade));
            sink.set(I64Vec3::new(dx, y, dz), leaf, Replace::IfEmpty);
        }

        // Taper the trunk from full log at the base to medium/thin inside the crown.
        // Shorter young trees start directly at medium width.
        let crown_bottom = (center_y - rvi).max(1);
        for y in 0..height {
            let log = if y >= center_y {
                self.logs[2]
            } else if y > crown_bottom || height < 8 {
                self.logs[1]
            } else {
                self.logs[0]
            };
            sink.set(I64Vec3::new(0, y, 0), log, Replace::Always);
        }

        // Tall broadleaf trees fork 2–3 diagonal boughs out of the upper trunk into the crown.
        if let Some(branch) = self.branch
            && height >= 8
            && r >= 3.3
        {
            let mut dirs = BranchDir::ALL;
            for i in (1..dirs.len()).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                dirs.swap(i, j);
            }
            let count = if height >= 10 { 3 } else { 2 };
            let base_y = (center_y - 1).clamp(crown_bottom.max(2), height - 2);
            for (k, &dir) in dirs[..count].iter().enumerate() {
                let (dx, dz) = dir.offset();
                // Stagger branches slightly in height so the fork looks organic
                let by = (base_y - (k as i64 % 2)).max(2);
                sink.set(
                    I64Vec3::new(dx, by, dz),
                    branch.with_variant(dir),
                    Replace::Always,
                );
                // On wide crowns, extend the bough one thin vertical block further into the foliage
                if r >= 3.6 && cells.contains(&(dx, by + 1, dz)) {
                    sink.set(I64Vec3::new(dx, by + 1, dz), self.logs[2], Replace::Always);
                }
            }
        }
    }

    fn place_conifer(&self, site: PropSite, rng: &mut PropRng, sink: &mut dyn PropSink, radius: (f32, f32)) {
        let (min_height, max_height) = (*self.trunk_height.start(), *self.trunk_height.end());
        let height = rng.range(self.trunk_height.clone()) as i64;
        let grown = (height - min_height as i64) as f32 / (max_height - min_height).max(1) as f32;
        let crown =
            (radius.0 + (radius.1 - radius.0) * grown + (rng.unit() - 0.5) * 0.3).clamp(radius.0, radius.1);
        let shade = tree_shade(site, rng);
        let tip = height;
        let top = height - 1;
        let lowest = (height / 5).max(2) + 1;
        let taper = 0.82;

        let mut tiers = vec![top];
        while tiers[tiers.len() - 1] - 2 >= lowest {
            tiers.push(tiers[tiers.len() - 1] - 2);
        }
        let start = tiers[tiers.len() - 1];
        let tier_radius = |y: i64| {
            let below = (top - y) as f32 / (top - start).max(1) as f32;
            1.0 + (crown - 1.0).max(0.0) * below.powf(taper)
        };

        // Assign each cell an explicit (role, 8-way octant, tree shade) so the mesher places
        // hardcoded base boughs oriented away from the trunk plus deterministic jitter.
        for y in start..=top {
            let is_tier = tiers.contains(&y);
            let r = if is_tier { tier_radius(y) } else { 1.2 };
            let ri = (r + 0.25).floor() as i64;
            let inside = |dx: i64, dz: i64| ((dx * dx + dz * dz) as f32) <= (r + 0.25).powi(2);

            let mut cells = HashSet::default();
            for dz in -ri..=ri {
                for dx in -ri..=ri {
                    if !inside(dx, dz) {
                        continue;
                    }
                    // A single block at the end of a cardinal row hangs beside the tier like an ear
                    let beside = [(1, 0), (-1, 0), (0, 1), (0, -1)]
                        .into_iter()
                        .filter(|&(sx, sz)| inside(dx + sx, dz + sz))
                        .count();
                    if ri >= 2 && beside < 2 {
                        continue;
                    }
                    cells.insert((dx, dz));
                }
            }

            for &(dx, dz) in &cells {
                if (dx, dz) == (0, 0) {
                    continue;
                }
                let octant = octant_of(dx, dz);
                let role = if !is_tier || r <= 1.25 {
                    ConiferRole::Collar
                } else {
                    let (ox, oz) = octant_step(octant);
                    let has_outer = cells.contains(&(dx + ox, dz + oz))
                        || (ox != 0
                            && oz != 0
                            && (cells.contains(&(dx + ox, dz)) || cells.contains(&(dx, dz + oz))));
                    if has_outer {
                        ConiferRole::TierInner
                    } else {
                        ConiferRole::TierEdge
                    }
                };
                let leaf = self
                    .leaves
                    .with_variant(FoliageVariant::conifer(role, octant, shade));
                sink.set(I64Vec3::new(dx, y, dz), leaf, Replace::IfEmpty);
            }
        }

        let tip_leaf = self
            .leaves
            .with_variant(FoliageVariant::conifer(ConiferRole::Tip, 0, shade));
        sink.set(I64Vec3::new(0, top, 0), tip_leaf, Replace::IfEmpty);
        sink.set(I64Vec3::new(0, tip, 0), tip_leaf, Replace::IfEmpty);

        // Full trunk below the crown, tapering through medium into thin inside the upper tiers.
        let thin_start = start + (top - start) / 2;
        for y in 0..top {
            let log = if y < start {
                self.logs[0]
            } else if y < thin_start {
                self.logs[1]
            } else {
                self.logs[2]
            };
            sink.set(I64Vec3::new(0, y, 0), log, Replace::Always);
        }
    }
}

impl Prop for Tree {
    fn bounds(&self) -> PropBounds {
        let r = self.max_radius();
        let h = *self.trunk_height.end() as i64;
        PropBounds {
            min: I64Vec3::new(-r, 0, -r),
            max: I64Vec3::new(r, h + r + 1, r),
        }
    }

    fn place(&self, site: PropSite, rng: &mut PropRng, sink: &mut dyn PropSink) {
        match &self.shape {
            TreeShape::Round { radius } => self.place_round(site, rng, sink, *radius),
            TreeShape::Conifer { radius } => self.place_conifer(site, rng, sink, *radius),
        }
    }
}

/// A single block on the ground: plants, mushrooms, pebbles.
#[derive(Clone)]
pub struct SingleBlock {
    pub block: BlockState<StatelessBlock>,
}

impl Prop for SingleBlock {
    fn bounds(&self) -> PropBounds {
        PropBounds {
            min: I64Vec3::zeros(),
            max: I64Vec3::zeros(),
        }
    }

    fn place(&self, _site: PropSite, _rng: &mut PropRng, sink: &mut dyn PropSink) {
        sink.set(I64Vec3::zeros(), self.block, Replace::IfEmpty);
    }
}

/// An irregular rock, partly sunk into the ground.
#[derive(Clone)]
pub struct Boulder {
    pub block: BlockState<StatelessBlock>,
    pub radius: RangeInclusive<u32>,
}

impl Prop for Boulder {
    fn bounds(&self) -> PropBounds {
        let r = *self.radius.end() as i64;
        PropBounds {
            min: I64Vec3::new(-r, -1, -r),
            max: I64Vec3::new(r, 2 * r, r),
        }
    }

    fn place(&self, _site: PropSite, rng: &mut PropRng, sink: &mut dyn PropSink) {
        let r = rng.range(self.radius.clone()) as f32;
        // Squashed and stretched a little so boulders do not look like spheres
        let scale = [
            0.8 + 0.4 * rng.unit(),
            0.7 + 0.3 * rng.unit(),
            0.8 + 0.4 * rng.unit(),
        ];
        let center_y = r * scale[1] - 1.0;
        let trim_seed = rng.next_u64();
        let reach = r.ceil() as i64;

        for dy in -1..=2 * reach {
            for dz in -reach..=reach {
                for dx in -reach..=reach {
                    let (nx, ny, nz) = (
                        dx as f32 / (r * scale[0]),
                        (dy as f32 - center_y) / (r * scale[1]),
                        dz as f32 / (r * scale[2]),
                    );
                    let trim = hash::unit_f32(hash::hash3(trim_seed, dx, dy, dz)) * 0.25;
                    if nx * nx + ny * ny + nz * nz <= 1.0 - trim {
                        sink.set(I64Vec3::new(dx, dy, dz), self.block, Replace::IfEmpty);
                    }
                }
            }
        }
    }
}
