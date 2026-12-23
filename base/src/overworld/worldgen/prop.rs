//! Props: objects scattered over the terrain surface (trees, boulders, ...).
//!
//! A [`PropDistribution`] combines a position provider ([`Positions`]), placement rules and a [`Prop`].
//! Placement is a pure function of the world seed and the terrain, so a prop that crosses cluster
//! borders is generated identically by every cluster it touches.

use super::density::{Density, Salt};
use super::hash;
use crate::overworld::block::BlockState;
use crate::overworld::block_appearance::FoliageShade;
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

    /// Uniform in `[lo, hi)`.
    pub fn between(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.unit()
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Replace {
    /// Only fill cells that are empty and contain no liquid (leaves, decorations).
    IfEmpty,
    /// Also take the place of plants and leaves (branches).
    IfYielding,
    /// Always overwrite (trunks).
    Always,
}

/// Receives the blocks of a prop. Positions are relative to the prop's anchor.
pub trait PropSink {
    fn set(&mut self, offset: I64Vec3, block: BlockState<StatelessBlock>, replace: Replace);

    /// Height of the first empty cell above the terrain in the column at this offset. Without
    /// props, and the same whichever cluster is being filled.
    fn ground_at(&self, x: i64, z: i64) -> i64;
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

    /// Whether the prop may stand in this column at all. Asked before the terrain is looked at.
    fn wants(&self, _world_seed: u64, _x: i64, _z: i64) -> bool {
        true
    }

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
    pub(super) apart: Vec<(Salt, u32)>,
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
            apart: Vec::new(),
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

    /// Keeps at least `distance` blocks away from the props of the distribution with the salt
    /// `other`, which the same biome must have before this one.
    pub fn apart_from(mut self, other: impl Into<Salt>, distance: u32) -> Self {
        self.apart.push((other.into(), distance));
        self
    }
}

// Built-in props
// --------------------------------------------------------------------------------------------------------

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
pub(super) fn tree_shade(site: PropSite, rng: &mut PropRng) -> FoliageShade {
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

/// The item that `roll` (`0..1`) falls on, if each takes up its share.
fn pick_by_share<T>(items: &[T], share: impl Fn(&T) -> f32, roll: f32) -> Option<&T> {
    let mut rest = roll * items.iter().map(&share).sum::<f32>();
    items.iter().find(|item| {
        rest -= share(item);
        rest < 0.0
    })
}

/// One of several props, each with its share among them.
pub struct AnyOf {
    kinds: Vec<(f32, Box<dyn Prop>)>,
}

impl AnyOf {
    pub fn new(kinds: impl IntoIterator<Item = (f32, Box<dyn Prop>)>) -> Self {
        let kinds: Vec<_> = kinds.into_iter().collect();
        assert!(!kinds.is_empty(), "there must be something to choose from");
        Self { kinds }
    }
}

impl Prop for AnyOf {
    fn bounds(&self) -> PropBounds {
        let all = self.kinds.iter().map(|(_, prop)| prop.bounds());
        all.reduce(|a, b| PropBounds {
            min: a.min.inf(&b.min),
            max: a.max.sup(&b.max),
        })
        .unwrap()
    }

    fn place(&self, site: PropSite, rng: &mut PropRng, sink: &mut dyn PropSink) {
        let chosen = pick_by_share(&self.kinds, |(share, _)| *share, rng.unit());
        let (_, prop) = chosen.unwrap_or(&self.kinds[0]);
        prop.place(site, rng, sink);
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

/// Plants of one kind that stand together.
#[derive(Clone)]
pub struct PlantGroup {
    /// How often this group occurs, relative to the others.
    pub share: f32,
    /// What grows up to which distance from the middle, in blocks, from the inside out.
    pub rings: Vec<(f32, BlockState<StatelessBlock>)>,
}

/// Groups of plants with open ground between them, one per `spacing x spacing` blocks. Meant for
/// a distribution with a candidate in every column.
#[derive(Clone)]
pub struct PlantGroups {
    pub salt: Salt,
    pub spacing: u32,
    pub groups: Vec<PlantGroup>,
}

impl PlantGroups {
    fn plant_at(&self, world_seed: u64, x: i64, z: i64) -> Option<BlockState<StatelessBlock>> {
        let seed = hash::combine(world_seed, self.salt.0);
        let spacing = self.spacing as i64;
        let (cell_x, cell_z) = (x.div_euclid(spacing), z.div_euclid(spacing));
        let (local_x, local_z) = (x.rem_euclid(spacing) as f32, z.rem_euclid(spacing) as f32);

        // The nearest group; each has its middle at a random place in its cell
        let (distance, group) = (-1..=1)
            .flat_map(|dx| (-1..=1).map(move |dz| (dx, dz)))
            .map(|(dx, dz)| {
                let h = hash::hash2(seed, cell_x + dx, cell_z + dz);
                let middle = |cell: i64, h: u64| (cell as f32 + hash::unit_f32(h)) * spacing as f32 - 0.5;
                let (ox, oz) = (
                    middle(dx, hash::mix64(h ^ 1)) - local_x,
                    middle(dz, hash::mix64(h ^ 2)) - local_z,
                );
                (ox.hypot(oz), hash::mix64(h ^ 3))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))?;

        let group = pick_by_share(&self.groups, |group| group.share, hash::unit_f32(group))?;
        // Uneven outlines
        let distance = distance + hash::unit_f32(hash::hash2(seed ^ 4, x, z)) * 0.6 - 0.3;
        let ring = group.rings.iter().find(|(radius, _)| distance < *radius)?;
        Some(ring.1)
    }
}

impl Prop for PlantGroups {
    fn bounds(&self) -> PropBounds {
        PropBounds {
            min: I64Vec3::zeros(),
            max: I64Vec3::zeros(),
        }
    }

    fn wants(&self, world_seed: u64, x: i64, z: i64) -> bool {
        self.plant_at(world_seed, x, z).is_some()
    }

    fn place(&self, site: PropSite, _rng: &mut PropRng, sink: &mut dyn PropSink) {
        if let Some(plant) = self.plant_at(site.world_seed, site.anchor.x, site.anchor.z) {
            sink.set(I64Vec3::zeros(), plant, Replace::IfEmpty);
        }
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
