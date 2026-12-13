//! Deposits: pockets of one block inside the terrain, such as ores.
//!
//! Each cell of a 3D grid holds at most one pocket, centered anywhere in the cell, so pockets have
//! no preferred planes. Pockets are placed like props: a cluster visits only the pockets that
//! reach into it, so generation cost grows with the number of pockets instead of with the
//! number of blocks.

use super::density::Salt;
use super::hash;
use crate::overworld::block::BlockState;
use crate::registry::StatelessBlock;
use common::glm::{I64Vec3, Vec3};
use std::ops::Range;
use std::sync::Arc;

/// One pocket: its center relative to the minimum corner of its grid cell, and its radius (blocks).
/// The center lies inside the cell; the pocket may reach into the neighbouring cells.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(super) struct Pocket {
    pub center: Vec3,
    pub radius: f32,
}

/// A grid with at most one pocket per cell. Shared by deposits and the `blobs3d` density node.
#[derive(Copy, Clone, Debug)]
pub(super) struct PocketGrid {
    pub seed: u64,
    pub spacing: f32,
    pub radius: (f32, f32),
    pub chance: f32,
}

impl PocketGrid {
    /// How far the surface of a pocket is pulled inwards per block, at most.
    const RAGGEDNESS: f32 = 0.3;

    pub fn validate(&self) {
        assert!(
            self.radius.0 > 0.0 && self.radius.0 <= self.radius.1,
            "invalid pocket radius range"
        );
        // Pockets then reach at most into the neighbouring cells
        assert!(
            self.radius.1 * 2.0 <= self.spacing,
            "the pocket diameter must not exceed the grid spacing"
        );
        assert!((0.0..=1.0).contains(&self.chance));
    }

    pub fn pocket(&self, cell: [i64; 3]) -> Option<Pocket> {
        let mut h = hash::hash3(self.seed, cell[0], cell[1], cell[2]);
        if hash::unit_f32(h) >= self.chance {
            return None;
        }
        let mut next = || {
            h = hash::mix64(h);
            hash::unit_f32(h)
        };
        let radius = self.radius.0 + (self.radius.1 - self.radius.0) * next();
        let center = Vec3::new(next(), next(), next()) * self.spacing;
        Some(Pocket { center, radius })
    }

    /// How far a pocket can reach beyond its cell, in blocks.
    pub fn reach(&self) -> f32 {
        self.radius.1
    }

    /// The largest [`Self::value`] of the pockets around a position. `own` is the pocket of the
    /// position's `cell` (if any) and `local` the position relative to that cell.
    pub fn value_around(&self, cell: [i64; 3], own: Option<&Pocket>, local: Vec3, block: I64Vec3) -> f32 {
        let mut best = own.map_or(-1.0, |pocket| self.value(pocket, local, block));
        // Neighbour cells along the axes where the position is within reach of the cell's wall
        let range = |v: f32| {
            let lo = if v < self.reach() { -1 } else { 0 };
            let hi = if v > self.spacing - self.reach() { 1 } else { 0 };
            lo..=hi
        };
        for dx in range(local.x) {
            for dy in range(local.y) {
                for dz in range(local.z) {
                    if (dx, dy, dz) == (0, 0, 0) {
                        continue;
                    }
                    let neighbour = [cell[0] + dx, cell[1] + dy, cell[2] + dz];
                    if let Some(pocket) = self.pocket(neighbour) {
                        let shifted = local - Vec3::new(dx as f32, dy as f32, dz as f32) * self.spacing;
                        best = best.max(self.value(&pocket, shifted, block));
                    }
                }
            }
        }
        best
    }

    /// Positive inside the pocket (up to 1 at its center), negative outside. `local` is relative
    /// to the minimum corner of the pocket's cell; `block` gives the surface its per-block raggedness.
    pub fn value(&self, pocket: &Pocket, local: Vec3, block: I64Vec3) -> f32 {
        let value = 1.0 - (local - pocket.center).norm() / pocket.radius;
        if value <= 0.0 {
            return value;
        }
        // Only computed for the few positions inside a pocket
        let ragged = hash::unit_f32(hash::hash3(self.seed ^ 0x0b10b, block.x, block.y, block.z));
        value - ragged * Self::RAGGEDNESS
    }
}

#[derive(Clone)]
pub(super) struct DepositDef {
    pub salt: Salt,
    pub block: BlockState<StatelessBlock>,
    /// Block ids a pocket may replace; empty means the world's default solid block.
    pub replaces: Vec<u16>,
    pub spacing: u32,
    pub radius: (f32, f32),
    pub chance: f32,
    pub y: Range<i64>,
}

/// Pockets of `block` scattered through the terrain. A cheap handle: biomes that share a deposit
/// share its pockets, which are then placed once for all of them.
#[derive(Clone)]
pub struct Deposit(pub(super) Arc<DepositDef>);

impl Deposit {
    /// One pocket of `radius` blocks (range) in every `spacing`³ cell, with probability `chance`.
    /// By default pockets replace the world's default solid block at any height.
    pub fn new(
        salt: impl Into<Salt>,
        block: BlockState<StatelessBlock>,
        spacing: u32,
        radius: (f32, f32),
        chance: f32,
    ) -> Self {
        let def = DepositDef {
            salt: salt.into(),
            block,
            replaces: Vec::new(),
            spacing,
            radius,
            chance,
            y: i64::MIN..i64::MAX,
        };
        PocketGrid {
            seed: 0,
            spacing: spacing as f32,
            radius,
            chance,
        }
        .validate();
        Self(Arc::new(def))
    }

    /// Only pockets whose center is in this Y range are placed.
    pub fn y(self, range: Range<i64>) -> Self {
        self.with(|def| def.y = range)
    }

    /// The blocks pockets may replace, instead of the world's default solid block.
    pub fn replacing(self, block_ids: impl IntoIterator<Item = u16>) -> Self {
        self.with(|def| def.replaces = block_ids.into_iter().collect())
    }

    fn with(self, f: impl FnOnce(&mut DepositDef)) -> Self {
        let mut def = Arc::unwrap_or_clone(self.0);
        f(&mut def);
        Self(Arc::new(def))
    }
}
