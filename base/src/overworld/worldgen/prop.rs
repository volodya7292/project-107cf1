//! Props: objects scattered over the terrain surface (trees, boulders, ...).
//!
//! A [`PropDistribution`] combines a position provider ([`Positions`]), placement rules and a [`Prop`].
//! Placement is a pure function of the world seed and the terrain, so a prop that crosses cluster
//! borders is generated identically by every cluster it touches.

use super::density::{Density, Salt};
use super::hash;
use crate::overworld::block::BlockState;
use crate::registry::StatelessBlock;
use common::glm::I64Vec3;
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

pub trait Prop: Send + Sync {
    fn bounds(&self) -> PropBounds;

    /// Places the prop. The anchor is the first empty cell above the ground.
    /// Must only write inside [`Prop::bounds`] and must be deterministic for a given `rng`.
    fn place(&self, rng: &mut PropRng, sink: &mut dyn PropSink);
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
    /// Spruce-like: a slender cone of branch whorls with a pointed tip. Taller trees get the
    /// wider crowns of `radius`.
    Conifer { radius: (f32, f32) },
}

#[derive(Clone)]
pub struct Tree {
    pub log: BlockState<StatelessBlock>,
    pub leaves: BlockState<StatelessBlock>,
    pub trunk_height: RangeInclusive<u32>,
    pub shape: TreeShape,
}

impl Tree {
    fn max_radius(&self) -> i64 {
        match &self.shape {
            TreeShape::Round { radius } | TreeShape::Conifer { radius } => radius.1.ceil() as i64,
        }
    }

    fn place_round(&self, rng: &mut PropRng, sink: &mut dyn PropSink, radius: (f32, f32)) {
        let height = rng.range(self.trunk_height.clone()) as i64;
        let r = radius.0 + (radius.1 - radius.0) * rng.unit();
        let rv = (r * 0.8).max(1.5);
        let center_y = height - 1;
        let ri = r.ceil() as i64;
        let rvi = rv.ceil() as i64;
        let trim_seed = rng.next_u64();

        // Keep the canopy above the ground
        for dy in (1 - center_y).max(-rvi)..=rvi {
            for dz in -ri..=ri {
                for dx in -ri..=ri {
                    let dist = (dx * dx + dz * dz) as f32 / (r * r) + (dy * dy) as f32 / (rv * rv);
                    // Ragged outer shell
                    let trim = hash::unit_f32(hash::hash3(trim_seed, dx, dy, dz)) * 0.35;
                    if dist <= 1.0 - trim {
                        sink.set(I64Vec3::new(dx, center_y + dy, dz), self.leaves, Replace::IfEmpty);
                    }
                }
            }
        }

        for y in 0..height {
            sink.set(I64Vec3::new(0, y, 0), self.log, Replace::Always);
        }
    }

    fn place_conifer(&self, rng: &mut PropRng, sink: &mut dyn PropSink, radius: (f32, f32)) {
        let (min_height, max_height) = (*self.trunk_height.start(), *self.trunk_height.end());
        let height = rng.range(self.trunk_height.clone()) as i64;
        let grown = (height - min_height as i64) as f32 / (max_height - min_height).max(1) as f32;
        let crown = (radius.0 + (radius.1 - radius.0) * grown + (rng.unit() - 0.5) * 0.4).min(radius.1);
        // Highest leaves and lowest branches
        let top = height + 1;
        let start = (height / 5).max(2);
        // Every whorl is a wide layer of branches under narrower ones
        let whorl = 2 + (rng.next_u64() % 2) as i64;
        let trim_seed = rng.next_u64();

        for y in start..=top {
            let t = (y - start) as f32 / (top - start).max(1) as f32;
            // A little fuller than a straight cone
            let cone = crown * (1.0 - t).powf(0.8);
            let from_tip = top - 2 - y;
            let r = if from_tip < 0 {
                // The tip: a single column
                0.0
            } else if from_tip % whorl == whorl - 1 {
                cone.max(1.0)
            } else {
                // Narrower layers still close around the trunk
                (cone * 0.6).max(1.0)
            };
            let ri = r.floor() as i64;
            for dz in -ri..=ri {
                for dx in -ri..=ri {
                    let d2 = (dx * dx + dz * dz) as f32;
                    // Ragged branch ends
                    let outer = d2 > (r - 1.0).max(0.0).powi(2);
                    let trimmed = outer && hash::unit_f32(hash::hash3(trim_seed, dx, y, dz)) < 0.3;
                    if d2 <= r * r + 0.3 && !trimmed || (dx, dz) == (0, 0) {
                        sink.set(I64Vec3::new(dx, y, dz), self.leaves, Replace::IfEmpty);
                    }
                }
            }
        }

        // The trunk ends a few layers below the tip, where the foliage hides its cut top
        for y in 0..top - 3 {
            sink.set(I64Vec3::new(0, y, 0), self.log, Replace::Always);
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

    fn place(&self, rng: &mut PropRng, sink: &mut dyn PropSink) {
        match &self.shape {
            TreeShape::Round { radius } => self.place_round(rng, sink, *radius),
            TreeShape::Conifer { radius } => self.place_conifer(rng, sink, *radius),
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

    fn place(&self, _rng: &mut PropRng, sink: &mut dyn PropSink) {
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

    fn place(&self, rng: &mut PropRng, sink: &mut dyn PropSink) {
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
