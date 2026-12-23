//! Runtime of a compiled world: generates clusters from a [`WorldStructure`].
//!
//! Pipeline per cluster:
//! 1. Column data (shared by all clusters of a vertical column, cached): biome blend weights per
//!    block column, a coarse grid of blended terrain densities over the whole vertical range,
//!    and the terrain surface height per block column.
//! 2. Terrain & materials: densities are interpolated per cell; material providers get each cell's
//!    depth below the surface and the open space above it.
//! 3. Deposits: the pockets (ores, ...) of grid cells overlapping the cluster replace host blocks.
//! 4. Props: every prop whose bounds touch the cluster is replayed and clipped to the cluster.
//! 5. Sky light: cells above the highest solid block (terrain or prop) are lit; dark cells
//!    bordering lit ones are activated so the light engine spreads light into overhangs.

use super::density::Axis;
use super::density::compiled::{CompiledDensities, DensityCompiler, DensityCtx, NodeId};
use super::deposit::{DepositDef, PocketGrid};
use super::hash;
use super::material::{CompiledMaterials, MatId, Material, MaterialCompiler, MaterialCtx};
use super::pos::SamplePos;
use super::prop::{PlacementRule, Positions, Prop, PropBounds, PropRng, PropSink, PropSite, Replace};
use super::world_structure::{WorldSettings, WorldStructure};
use crate::overworld::block::BlockState;
use crate::overworld::light_state::LightLevel;
use crate::overworld::liquid_state::LiquidState;
use crate::overworld::position::ClusterBlockPos;
use crate::overworld::raw_cluster::{BlockDataImpl, RawCluster};
use crate::overworld::weather::LocalClimate;
use crate::registry::{Registry, StatelessBlock};
use common::glm::{I64Vec2, I64Vec3};
use common::types::{ConcurrentCache, ConcurrentCacheExt, HashMap};
use std::ops::Range;
use std::sync::{Arc, OnceLock};

const SIZE: usize = RawCluster::SIZE;
const SIZE_I: i64 = SIZE as i64;
/// Max blocks scanned above a cell to compute its depth / space above. Values saturate at this.
pub const MAX_SCAN: u32 = 32;
/// Max number of biomes blended at one position.
pub const MAX_BLEND: usize = 4;
/// Max memory used by cached column data, in KiB.
const MAX_COLUMN_CACHE_KB: usize = 96 * 1024;

/// Biome weights at a position, sorted by descending weight, summing to 1.
#[derive(Copy, Clone, Debug, Default)]
pub struct BiomeBlend {
    ids: [u16; MAX_BLEND],
    weights: [f32; MAX_BLEND],
    len: u8,
}

impl BiomeBlend {
    fn single(id: u16) -> Self {
        let mut blend = Self::default();
        blend.ids[0] = id;
        blend.weights[0] = 1.0;
        blend.len = 1;
        blend
    }

    /// The biome with the highest weight.
    pub fn dominant(&self) -> u16 {
        self.ids[0]
    }

    pub fn iter(&self) -> impl Iterator<Item = (u16, f32)> + '_ {
        (0..self.len as usize).map(|i| (self.ids[i], self.weights[i]))
    }

    pub fn weight_of(&self, biome: u16) -> f32 {
        self.iter().find(|(id, _)| *id == biome).map_or(0.0, |(_, w)| w)
    }
}

struct RtBiome {
    name: String,
    climate: Vec<f32>,
    bias: f32,
    terrain: NodeId,
    materials: MatId,
    map_color: [u8; 3],
}

struct WeatherClimate {
    temperature: Option<usize>,
    humidity: Option<usize>,
}

struct RtProp {
    biome: u16,
    prop: Arc<dyn Prop>,
    bounds: PropBounds,
    spacing: i64,
    jitter: f32,
    chance: f32,
    density: Option<NodeId>,
    rules: Vec<PlacementRule>,
    /// Indices of other props, and how many blocks to stay away from them.
    apart: Vec<(usize, i64)>,
    seed: u64,
}

/// Where a prop may be placed, if the terrain allows it.
struct PropCandidate {
    x: i64,
    z: i64,
    /// `0..1`, for the chance that it is placed.
    roll: f32,
    seed: u64,
}

impl RtProp {
    /// The candidate in a cell of the grid.
    fn candidate(&self, cx: i64, cz: i64) -> PropCandidate {
        let h = hash::hash2(self.seed, cx, cz);
        let jitter_range = self.jitter * self.spacing as f32;
        let offset = |h: u64| {
            let center = (self.spacing as f32 - jitter_range) * 0.5;
            (center + hash::unit_f32(h) * jitter_range).floor() as i64
        };
        PropCandidate {
            x: cx * self.spacing + offset(hash::mix64(h ^ 1)),
            z: cz * self.spacing + offset(hash::mix64(h ^ 2)),
            roll: hash::unit_f32(hash::mix64(h ^ 3)),
            seed: hash::mix64(h ^ 4),
        }
    }

    /// Whether a candidate that the terrain may still rule out is closer than `distance`.
    fn may_be_near(&self, x: i64, z: i64, distance: i64) -> bool {
        let cells =
            |v: i64| (v - distance).div_euclid(self.spacing)..=(v + distance).div_euclid(self.spacing);
        cells(x)
            .flat_map(|cx| cells(z).map(move |cz| self.candidate(cx, cz)))
            .any(|other| {
                let (dx, dz) = (other.x - x, other.z - z);
                other.roll < self.chance && dx * dx + dz * dz < distance * distance
            })
    }
}

struct RtDeposit {
    grid: PocketGrid,
    spacing: i64,
    block: BlockState<StatelessBlock>,
    replaces: Vec<u16>,
    y: Range<i64>,
    /// Which biomes own the deposit, by biome id; `None` when all of them do.
    biomes: Option<Vec<bool>>,
}

/// Cached generation data of one vertical column of clusters.
struct Column {
    /// Blended terrain densities: `[(gx * grid_n + gz) * levels + level]`.
    grid: Vec<f32>,
    /// Biome blend per block column, `(SIZE + 1)^2` entries (includes the +X/+Z border).
    blends: Vec<BiomeBlend>,
    /// Highest solid terrain Y per block column, `SIZE^2` entries.
    surface: Vec<i64>,
    /// Filled on first use: needs the neighbouring columns, which may not exist yet when this
    /// one is built.
    ring: OnceLock<ColumnRing>,
}

/// Terrain facts about a column of clusters and the 1-block ring around it.
struct ColumnRing {
    /// Highest solid terrain Y per block column of the ring table (see [`ring_index`]).
    surface: Vec<i64>,
    /// Lowest and highest surface in the ring table.
    min: i64,
    max: i64,
    /// Steepness per block column inside the cluster column, `SIZE^2` entries: the largest
    /// height difference to the four neighbouring columns.
    slopes: Vec<u32>,
}

impl Column {
    fn blend(&self, x: usize, z: usize) -> &BiomeBlend {
        &self.blends[x * (SIZE + 1) + z]
    }

    fn surface(&self, x: usize, z: usize) -> i64 {
        self.surface[x * SIZE + z]
    }

    fn size_kb(&self) -> u32 {
        let bytes = self.grid.len() * size_of::<f32>()
            + self.blends.len() * size_of::<BiomeBlend>()
            + self.surface.len() * size_of::<i64>()
            + RING * RING * size_of::<i64>()
            + SIZE * SIZE * size_of::<u32>();
        (bytes / 1024).max(1) as u32
    }
}

/// Interpolates densities along one block column of a [`Column`].
struct ColumnSampler<'a> {
    world: &'a WorldGen,
    corners: [(&'a [f32], f32); 4],
}

impl ColumnSampler<'_> {
    fn level(&self, level: usize) -> f32 {
        self.corners.iter().map(|(values, w)| values[level] * w).sum()
    }

    /// Density at world Y. Below the vertical range everything is solid, above it empty.
    fn density(&self, y: i64) -> f32 {
        self.world.density_between_levels(y, |level| self.level(level))
    }

    /// The densities of all levels of this block column, for many lookups along it.
    fn blend_levels(&self, levels: &mut Vec<f32>) {
        levels.clear();
        levels.extend((0..self.world.levels).map(|level| self.level(level)));
    }

    /// Highest Y with positive density, or `vertical_range.start - 1` if the whole range is empty.
    fn surface(&self) -> i64 {
        let s = &self.world.settings;
        let cy = s.cell_size_y as i64;
        let levels = self.world.levels;

        if self.level(levels - 1) > 0.0 {
            return s.vertical_range.end;
        }
        for level in (0..levels - 1).rev() {
            if self.level(level) > 0.0 {
                let lo = s.vertical_range.start + level as i64 * cy;
                // Linear between levels, so the crossing lies inside this cell
                return (lo..lo + cy).rev().find(|y| self.density(*y) > 0.0).unwrap_or(lo);
            }
        }
        s.vertical_range.start - 1
    }
}

/// How a block interacts with light, taken from the registry.
#[derive(Copy, Clone, Default)]
struct BlockLight {
    passes: bool,
    attenuation: u8,
}

/// Side of the per-column tables covering a cluster and the 1-block ring around it.
const RING: usize = SIZE + 2;

fn ring_index(x: i64, z: i64) -> usize {
    (x + 1) as usize * RING + (z + 1) as usize
}

/// How the props around a cluster shade it.
struct PropShade {
    /// Highest opaque prop block per ring column.
    opaque_top: Vec<i64>,
    /// Attenuation of light-passing prop cells above the cluster, keyed by `(local x, local z, y)`.
    dimming_above: HashMap<(u8, u8, i64), u8>,
}

/// A prop that passed all placement checks.
struct PropInstance<'a> {
    prop: &'a RtProp,
    anchor: I64Vec3,
    seed: u64,
}

/// Generates a world from a [`WorldStructure`] for one seed. Thread-safe; share it between workers.
/// Coordinates are world-local (relative to the world structure's center).
pub struct WorldGen {
    seed: u64,
    settings: WorldSettings,
    densities: CompiledDensities,
    materials: CompiledMaterials,
    climate: Vec<(NodeId, f32)>,
    /// Indices into `climate` of the parameters the weather depends on.
    weather_climate: WeatherClimate,
    biomes: Vec<RtBiome>,
    props: Vec<RtProp>,
    deposits: Vec<RtDeposit>,
    /// Indexed by block id.
    block_light: Vec<BlockLight>,
    /// See [`Block::yields_to_wood`](crate::overworld::block::Block::yields_to_wood).
    yields_to_wood: Vec<bool>,
    /// Highest and lowest Y a prop block can have, relative to the terrain surface below its anchor.
    prop_reach: (i64, i64),
    /// Whether any biome's materials may fill cells that are not solid terrain.
    /// Material providers may fill empty cells only below this Y.
    empty_fill_top: i64,
    /// Number of coarse grid points along Y.
    levels: usize,
    /// Number of coarse grid points along X/Z per column.
    grid_n: usize,
    columns: ConcurrentCache<I64Vec2, Arc<Column>>,
}

impl WorldGen {
    /// Compiles `structure` for a world seed. `registry` provides the properties of the placed blocks.
    pub fn new(registry: &Registry, structure: WorldStructure, seed: u64) -> Self {
        structure.validate();
        let WorldStructure {
            settings,
            climate,
            biomes,
        } = structure;

        let mut dc = DensityCompiler::new(seed);
        let mut mc = MaterialCompiler::new(seed);

        let climate_ids: Vec<(NodeId, f32)> = climate
            .iter()
            .map(|p| (dc.add_root(&p.field), p.weight))
            .collect();

        let mut rt_biomes = Vec::with_capacity(biomes.len());
        let mut rt_props: Vec<RtProp> = Vec::new();
        // How many distributions there are with each salt
        let mut salts = HashMap::<u64, u64>::default();
        let mut rt_deposits: Vec<RtDeposit> = Vec::new();
        // Deposits shared by several biomes are placed once for all of them
        let mut deposit_ids = HashMap::<*const DepositDef, usize>::default();
        let biome_count = biomes.len();

        for (biome_idx, biome) in biomes.into_iter().enumerate() {
            let climate_values = climate
                .iter()
                .map(|p| biome.climate.iter().find(|(name, _)| *name == p.name).unwrap().1)
                .collect();

            let first_prop = rt_props.len();
            for dist in &biome.props {
                let Positions::JitteredGrid { spacing, jitter } = dist.positions;
                let apart = dist.apart.iter().map(|(salt, distance)| {
                    let earlier = &biome.props[..rt_props.len() - first_prop];
                    let other = earlier.iter().position(|other| other.salt.0 == salt.0);
                    let other = other.expect("props can only stay apart from earlier ones of their biome");
                    (first_prop + other, *distance as i64)
                });
                let apart = apart.collect();
                let same_salt = salts.entry(dist.salt.0).or_default();
                let prop_seed = hash::combine(hash::combine(seed, dist.salt.0), *same_salt);
                *same_salt += 1;
                rt_props.push(RtProp {
                    biome: biome_idx as u16,
                    bounds: dist.prop.bounds(),
                    prop: Arc::clone(&dist.prop),
                    spacing: spacing as i64,
                    jitter,
                    chance: dist.chance,
                    density: dist.density.as_ref().map(|d| dc.add_root(d)),
                    rules: dist.rules.clone(),
                    apart,
                    seed: prop_seed,
                });
            }

            for deposit in &biome.deposits {
                let id = *deposit_ids.entry(Arc::as_ptr(&deposit.0)).or_insert_with(|| {
                    let def = &deposit.0;
                    rt_deposits.push(RtDeposit {
                        grid: PocketGrid {
                            seed: hash::combine(hash::combine(seed, def.salt.0), 0xde9051),
                            spacing: def.spacing as f32,
                            radius: def.radius,
                            chance: def.chance,
                        },
                        spacing: def.spacing as i64,
                        block: def.block,
                        replaces: if def.replaces.is_empty() {
                            vec![settings.default_solid.block_id]
                        } else {
                            def.replaces.clone()
                        },
                        y: def.y.clone(),
                        biomes: Some(vec![false; biome_count]),
                    });
                    rt_deposits.len() - 1
                });
                if let Some(owners) = &mut rt_deposits[id].biomes {
                    owners[biome_idx] = true;
                }
            }

            rt_biomes.push(RtBiome {
                terrain: dc.add_root(&biome.terrain),
                materials: mc.add(&biome.materials, &mut dc),
                name: biome.name,
                climate: climate_values,
                bias: biome.bias,
                map_color: biome.map_color,
            });
        }

        for deposit in &mut rt_deposits {
            if deposit
                .biomes
                .as_ref()
                .is_some_and(|owners| owners.iter().all(|o| *o))
            {
                deposit.biomes = None;
            }
        }

        let densities = dc.finish();
        for (param, (id, _)) in climate.iter().zip(&climate_ids) {
            assert!(
                !densities.depends_on(*id, Axis::Y),
                "climate parameter '{}' must not depend on Y",
                param.name
            );
        }

        let levels = ((settings.vertical_range.end - settings.vertical_range.start)
            / settings.cell_size_y as i64) as usize
            + 1;
        let grid_n = SIZE / settings.cell_size_xz as usize + 1;

        let materials = mc.finish();
        // Anchors sit one block above the surface
        let prop_reach = rt_props.iter().fold((0, 0), |(up, down), p| {
            (up.max(1 + p.bounds.max.y), down.min(1 + p.bounds.min.y))
        });
        let empty_fill_top = rt_biomes
            .iter()
            .map(|b| materials.empty_fill_range(b.materials))
            .filter(|range| !range.is_empty())
            .map(|range| range.end)
            .max()
            .unwrap_or(i64::MIN);

        Self {
            seed,
            settings,
            densities,
            materials,
            prop_reach,
            empty_fill_top,
            weather_climate: WeatherClimate {
                temperature: climate.iter().position(|p| p.name == "temperature"),
                humidity: climate.iter().position(|p| p.name == "humidity"),
            },
            climate: climate_ids,
            biomes: rt_biomes,
            props: rt_props,
            deposits: rt_deposits,
            block_light: registry
                .blocks()
                .iter()
                .map(|b| BlockLight {
                    passes: b.can_pass_light(),
                    attenuation: b.light_attenuation(),
                })
                .collect(),
            yields_to_wood: registry
                .blocks()
                .iter()
                .map(|block| block.yields_to_wood())
                .collect(),
            levels,
            grid_n,
            columns: ConcurrentCache::with_weigher(MAX_COLUMN_CACHE_KB, |_, c: &Arc<Column>| c.size_kb()),
        }
    }

    fn block_light(&self, block_id: u16) -> BlockLight {
        self.block_light[block_id as usize]
    }

    /// Interpolates the density at world Y between the coarse levels of a block column.
    /// Below the vertical range everything is solid, above it empty.
    #[inline]
    fn density_between_levels(&self, y: i64, level_at: impl Fn(usize) -> f32) -> f32 {
        let s = &self.settings;
        if y < s.vertical_range.start {
            return 1.0;
        }
        if y > s.vertical_range.end {
            return -1.0;
        }
        let cy = s.cell_size_y as i64;
        let rel = y - s.vertical_range.start;
        let level = (rel / cy) as usize;
        if level + 1 >= self.levels {
            return level_at(self.levels - 1);
        }
        let t = (rel % cy) as f32 / cy as f32;
        let d0 = level_at(level);
        d0 + (level_at(level + 1) - d0) * t
    }

    pub fn settings(&self) -> &WorldSettings {
        &self.settings
    }

    pub fn biome_count(&self) -> usize {
        self.biomes.len()
    }

    pub fn biome_name(&self, id: u16) -> &str {
        &self.biomes[id as usize].name
    }

    pub fn biome_id(&self, name: &str) -> Option<u16> {
        self.biomes.iter().position(|b| b.name == name).map(|i| i as u16)
    }

    /// A block column on land well inside `biome`, among the nearest to `near` (x, z); looks up
    /// to `max_distance` blocks away. Gives the first empty block above the ground.
    pub fn find_biome(&self, near: I64Vec2, biome: u16, max_distance: i64) -> Option<I64Vec3> {
        /// Blocks between the tested columns.
        const STEP: i64 = 16;
        /// Blend weight that counts as inside the biome.
        const MIN_WEIGHT: f32 = 0.9;

        let matches = |x: i64, z: i64| {
            let blend = self.biome_at(x, z);
            let surface = self.surface_at(x, z);
            (blend.dominant() == biome
                && blend.weight_of(biome) >= MIN_WEIGHT
                && surface >= self.settings.sea_level)
                .then(|| I64Vec3::new(x, surface + 1, z))
        };
        // Square rings around `near`, the nearest column of the first ring with a match
        (0..=max_distance / STEP).find_map(|ring| {
            (-ring..=ring)
                .flat_map(|a| [(a, -ring), (a, ring), (-ring, a), (ring, a)])
                .filter_map(|(dx, dz)| {
                    matches(near.x + dx * STEP, near.y + dz * STEP).map(|pos| (dx * dx + dz * dz, pos))
                })
                .min_by_key(|(dist, _)| *dist)
                .map(|(_, pos)| pos)
        })
    }

    pub fn biome_map_color(&self, id: u16) -> [u8; 3] {
        self.biomes[id as usize].map_color
    }

    /// Approximate memory used by caches, in KiB.
    pub fn cache_size_kb(&self) -> u64 {
        self.columns.run_pending_tasks();
        self.columns.weighted_size()
    }

    // Climate & biomes
    // ----------------------------------------------------------------------------------------------------

    /// Values of the climate parameters at a block column, in declaration order.
    pub fn climate_at(&self, x: i64, z: i64) -> Vec<f32> {
        let mut ctx = self.densities.new_ctx();
        let p = SamplePos::at_block(I64Vec3::new(x, 0, z));
        self.climate
            .iter()
            .map(|(id, _)| self.densities.eval(*id, &p, &mut ctx))
            .collect()
    }

    /// Temperature and humidity at a block column, for the weather; 0 where the world has no such
    /// climate parameter.
    pub fn local_climate(&self, x: i64, z: i64) -> LocalClimate {
        let mut ctx = self.densities.new_ctx();
        let p = SamplePos::at_block(I64Vec3::new(x, 0, z));
        let mut value = |param: Option<usize>| {
            param.map_or(0.0, |i| self.densities.eval(self.climate[i].0, &p, &mut ctx))
        };
        LocalClimate {
            temperature: value(self.weather_climate.temperature),
            humidity: value(self.weather_climate.humidity),
        }
    }

    /// The biome whose climate point is nearest to the climate at a position (no blending).
    fn hard_biome(&self, p: &SamplePos, ctx: &mut DensityCtx) -> u16 {
        let mut values = [0.0; 8];
        let mut heap_values = Vec::new();
        let values: &mut [f32] = if self.climate.len() <= values.len() {
            &mut values[..self.climate.len()]
        } else {
            heap_values.resize(self.climate.len(), 0.0);
            &mut heap_values
        };
        for (v, (id, _)) in values.iter_mut().zip(&self.climate) {
            *v = self.densities.eval(*id, p, ctx);
        }

        let mut best = 0;
        let mut best_dist = f32::MAX;
        for (i, biome) in self.biomes.iter().enumerate() {
            let dist: f32 = values
                .iter()
                .zip(&biome.climate)
                .zip(&self.climate)
                .map(|((v, target), (_, weight))| weight * (v - target) * (v - target))
                .sum::<f32>()
                - biome.bias;
            if dist < best_dist {
                best_dist = dist;
                best = i;
            }
        }
        best as u16
    }

    /// Blend weights for the block columns `[origin, origin + SIZE]^2`.
    fn compute_blends(&self, origin: I64Vec2, ctx: &mut DensityCtx) -> Vec<BiomeBlend> {
        let s = &self.settings;
        let spacing = s.blend_spacing as i64;
        let radius = s.blend_radius;
        let r = radius.ceil() as i64;
        let inv_r2 = 1.0 / (radius * radius);

        // Jittered climate samples on a global grid, so neighbouring columns see the same samples.
        // Kept relative to the origin: only the local part enters the f32 math.
        let lo = (origin.add_scalar(-r - spacing)).map(|v| v.div_euclid(spacing));
        let hi = (origin.add_scalar(SIZE_I + r + spacing)).map(|v| v.div_euclid(spacing));
        let sample_seed = hash::combine(self.seed, 0xb1e7d);
        let mut samples = Vec::with_capacity(((hi.x - lo.x + 1) * (hi.y - lo.y + 1)) as usize);
        for gz in lo.y..=hi.y {
            for gx in lo.x..=hi.x {
                let h = hash::hash2(sample_seed, gx, gz);
                let jitter = [hash::unit_f32(h), hash::unit_f32(hash::mix64(h))].map(|u| u * spacing as f32);
                let corner = I64Vec3::new(gx * spacing, 0, gz * spacing);
                let pos = SamplePos::new(corner, [jitter[0], 0.0, jitter[1]].into());
                let sx = (corner.x - origin.x) as f32 + jitter[0];
                let sz = (corner.z - origin.y) as f32 + jitter[1];
                samples.push((sx, sz, self.hard_biome(&pos, ctx)));
            }
        }

        let mut acc = vec![0.0f32; self.biomes.len()];
        let mut touched: Vec<u16> = Vec::with_capacity(16);
        let mut blends = Vec::with_capacity((SIZE + 1) * (SIZE + 1));

        for x in 0..=SIZE {
            for z in 0..=SIZE {
                let (px, pz) = (x as f32, z as f32);

                for (sx, sz, biome) in &samples {
                    let d2 = ((sx - px) * (sx - px) + (sz - pz) * (sz - pz)) * inv_r2;
                    if d2 >= 1.0 {
                        continue;
                    }
                    let w = (1.0 - d2) * (1.0 - d2);
                    if acc[*biome as usize] == 0.0 {
                        touched.push(*biome);
                    }
                    acc[*biome as usize] += w;
                }

                touched.sort_by(|a, b| acc[*b as usize].total_cmp(&acc[*a as usize]).then(a.cmp(b)));
                let blend = if touched.is_empty() {
                    let column = I64Vec3::new(origin.x + x as i64, 0, origin.y + z as i64);
                    BiomeBlend::single(self.hard_biome(&SamplePos::at_block(column), ctx))
                } else {
                    let mut blend = BiomeBlend::default();
                    let n = touched.len().min(MAX_BLEND);
                    let total: f32 = touched[..n].iter().map(|b| acc[*b as usize]).sum();
                    for (i, b) in touched[..n].iter().enumerate() {
                        blend.ids[i] = *b;
                        blend.weights[i] = acc[*b as usize] / total;
                    }
                    blend.len = n as u8;
                    blend
                };
                blends.push(blend);

                for b in touched.drain(..) {
                    acc[b as usize] = 0.0;
                }
            }
        }

        blends
    }

    // Columns
    // ----------------------------------------------------------------------------------------------------

    fn column(&self, origin: I64Vec2) -> Arc<Column> {
        debug_assert!(origin.x.rem_euclid(SIZE_I) == 0 && origin.y.rem_euclid(SIZE_I) == 0);
        self.columns
            .get_with(origin, || Arc::new(self.build_column(origin)))
    }

    fn column_of(&self, x: i64, z: i64) -> (Arc<Column>, usize, usize) {
        let origin = I64Vec2::new(x.div_euclid(SIZE_I), z.div_euclid(SIZE_I)) * SIZE_I;
        let column = self.column(origin);
        (column, (x - origin.x) as usize, (z - origin.y) as usize)
    }

    fn build_column(&self, origin: I64Vec2) -> Column {
        let s = &self.settings;
        let mut ctx = self.densities.new_ctx();
        let blends = self.compute_blends(origin, &mut ctx);
        let cxz = s.cell_size_xz as usize;
        let cy = s.cell_size_y as i64;

        let mut grid = vec![0.0f32; self.grid_n * self.grid_n * self.levels];
        for gx in 0..self.grid_n {
            for gz in 0..self.grid_n {
                let blend = &blends[gx * cxz * (SIZE + 1) + gz * cxz];
                let px = origin.x + (gx * cxz) as i64;
                let pz = origin.y + (gz * cxz) as i64;
                let base = (gx * self.grid_n + gz) * self.levels;

                for level in 0..self.levels {
                    let py = s.vertical_range.start + level as i64 * cy;
                    let p = SamplePos::at_block(I64Vec3::new(px, py, pz));
                    grid[base + level] = blend
                        .iter()
                        .map(|(b, w)| w * self.densities.eval(self.biomes[b as usize].terrain, &p, &mut ctx))
                        .sum();
                }
            }
        }

        let mut column = Column {
            grid,
            blends,
            surface: Vec::new(),
            ring: OnceLock::new(),
        };
        let surface = (0..SIZE)
            .flat_map(|x| (0..SIZE).map(move |z| (x, z)))
            .map(|(x, z)| self.sampler(&column, x, z).surface())
            .collect();
        column.surface = surface;
        column
    }

    fn sampler<'a>(&'a self, column: &'a Column, x: usize, z: usize) -> ColumnSampler<'a> {
        let c = self.settings.cell_size_xz as usize;
        let (gx, gz) = (x / c, z / c);
        let tx = (x % c) as f32 / c as f32;
        let tz = (z % c) as f32 / c as f32;
        let at = |gx: usize, gz: usize| {
            let base = (gx * self.grid_n + gz) * self.levels;
            &column.grid[base..base + self.levels]
        };
        ColumnSampler {
            world: self,
            corners: [
                (at(gx, gz), (1.0 - tx) * (1.0 - tz)),
                (at(gx + 1, gz), tx * (1.0 - tz)),
                (at(gx, gz + 1), (1.0 - tx) * tz),
                (at(gx + 1, gz + 1), tx * tz),
            ],
        }
    }

    /// Biome blend at a block column.
    pub fn biome_at(&self, x: i64, z: i64) -> BiomeBlend {
        let (column, lx, lz) = self.column_of(x, z);
        *column.blend(lx, lz)
    }

    /// Highest solid terrain Y at a block column (props not included).
    pub fn surface_at(&self, x: i64, z: i64) -> i64 {
        let (column, lx, lz) = self.column_of(x, z);
        column.surface(lx, lz)
    }

    /// Interpolated terrain density at a block.
    pub fn density_at(&self, pos: I64Vec3) -> f32 {
        let (column, lx, lz) = self.column_of(pos.x, pos.z);
        self.sampler(&column, lx, lz).density(pos.y)
    }

    // Props
    // ----------------------------------------------------------------------------------------------------

    /// Material of the top terrain block at a column, as its biome's provider decides it.
    fn ground_material(
        &self,
        x: i64,
        ground_y: i64,
        z: i64,
        biome: u16,
        ctx: &mut DensityCtx,
    ) -> Option<Material> {
        let ctx_m = MaterialCtx {
            pos: I64Vec3::new(x, ground_y, z),
            solid: true,
            depth: 0,
            space_above: MAX_SCAN,
            exposed: true,
            slope: self.slope_at(x, z, ground_y),
            sea: false,
        };
        let materials = self.biomes[biome as usize].materials;
        self.materials
            .eval(materials, &ctx_m, &self.densities, ctx)
            .or(Some(Material::Block(self.settings.default_solid)))
    }

    /// Checks a candidate and returns its anchor (first empty cell above the ground) if valid.
    fn validate_candidate(
        &self,
        prop: &RtProp,
        x: i64,
        z: i64,
        roll: f32,
        ctx: &mut DensityCtx,
    ) -> Option<I64Vec3> {
        if roll >= prop.chance || !prop.prop.wants(self.seed, x, z) {
            return None;
        }
        let blend = self.biome_at(x, z);
        if blend.dominant() != prop.biome {
            return None;
        }
        let ground = self.surface_at(x, z);
        if ground < self.settings.vertical_range.start {
            return None;
        }

        if let Some(field) = prop.density {
            let v = self
                .densities
                .eval(field, &SamplePos::at_block(I64Vec3::new(x, ground, z)), ctx);
            if roll >= prop.chance * v.clamp(0.0, 1.0) {
                return None;
            }
        }

        for rule in &prop.rules {
            let ok = match rule {
                PlacementRule::GroundY(range) => range.contains(&ground),
                PlacementRule::MaxSlope(max) => [(1, 0), (-1, 0), (0, 1), (0, -1)]
                    .iter()
                    .all(|(dx, dz)| (self.surface_at(x + dx, z + dz) - ground).unsigned_abs() <= *max as u64),
                PlacementRule::OnBlocks(ids) => self
                    .ground_material(x, ground, z, prop.biome, ctx)
                    .and_then(|m| m.block_id())
                    .is_some_and(|id| ids.contains(&id)),
                PlacementRule::MinBiomeWeight(min) => blend.weight_of(prop.biome) >= *min,
            };
            if !ok {
                return None;
            }
        }
        let crowded = prop
            .apart
            .iter()
            .any(|(other, distance)| self.props[*other].may_be_near(x, z, *distance));
        (!crowded).then(|| I64Vec3::new(x, ground + 1, z))
    }

    /// Visits, in a deterministic order, all props whose bounds intersect the XZ area `[min, max]`.
    fn for_each_prop<'s>(
        &'s self,
        min: I64Vec2,
        max: I64Vec2,
        ctx: &mut DensityCtx,
        mut visit: impl FnMut(PropInstance<'s>),
    ) {
        for prop in &self.props {
            let b = &prop.bounds;
            // Anchors whose bounds may reach the area
            let amin = I64Vec2::new(min.x - b.max.x, min.y - b.max.z);
            let amax = I64Vec2::new(max.x - b.min.x, max.y - b.min.z);
            let cmin = amin.map(|v| v.div_euclid(prop.spacing));
            let cmax = amax.map(|v| v.div_euclid(prop.spacing));

            for cz in cmin.y..=cmax.y {
                for cx in cmin.x..=cmax.x {
                    let PropCandidate { x, z, roll, seed } = prop.candidate(cx, cz);
                    if x < amin.x || x > amax.x || z < amin.y || z > amax.y {
                        continue;
                    }
                    if let Some(anchor) = self.validate_candidate(prop, x, z, roll, ctx) {
                        visit(PropInstance { prop, anchor, seed });
                    }
                }
            }
        }
    }

    // Cluster generation
    // ----------------------------------------------------------------------------------------------------

    /// Terrain facts about `column` and the ring around it, computed on first use.
    fn column_ring<'a>(&self, origin: I64Vec2, column: &'a Column) -> &'a ColumnRing {
        column.ring.get_or_init(|| {
            let mut surface = vec![0; RING * RING];
            for x in -1..=SIZE_I {
                for z in -1..=SIZE_I {
                    let inside = (0..SIZE_I).contains(&x) && (0..SIZE_I).contains(&z);
                    surface[ring_index(x, z)] = if inside {
                        column.surface(x as usize, z as usize)
                    } else {
                        self.surface_at(origin.x + x, origin.y + z)
                    };
                }
            }

            let mut slopes = Vec::with_capacity(SIZE * SIZE);
            for x in 0..SIZE_I {
                for z in 0..SIZE_I {
                    let ground = surface[ring_index(x, z)];
                    let slope = [(1, 0), (-1, 0), (0, 1), (0, -1)]
                        .iter()
                        .map(|(dx, dz)| (surface[ring_index(x + dx, z + dz)] - ground).unsigned_abs() as u32)
                        .max()
                        .unwrap();
                    slopes.push(slope);
                }
            }

            ColumnRing {
                min: *surface.iter().min().unwrap(),
                max: *surface.iter().max().unwrap(),
                surface,
                slopes,
            }
        })
    }

    /// Fills `cluster` whose (0,0,0) block is at world-local `origin`.
    pub fn generate_cluster(&self, origin: I64Vec3, cluster: &mut RawCluster) {
        debug_assert!(origin.iter().all(|v| v.rem_euclid(SIZE_I) == 0));
        let column = self.column(origin.xz());
        let ring = self.column_ring(origin.xz(), &column);
        let (y0, y1) = (origin.y, origin.y + SIZE_I);

        // Open sky: above all terrain, every prop and the sea. Nothing to evaluate.
        if y0 > ring.max + self.prop_reach.0 && y0 > self.settings.sea_level && y0 >= self.empty_fill_top {
            self.fill_open_sky(cluster);
            return;
        }

        let mut ctx = self.densities.new_ctx();
        self.fill_terrain(origin, &column, ring, cluster, &mut ctx);
        self.place_deposits(origin, cluster);

        // Buried: below all surfaces and every prop. No prop reaches in and no sky light either
        // (cells start dark), so both passes can be skipped.
        if y1 - 1 < ring.min + self.prop_reach.1 {
            return;
        }

        let shade = self.place_props(origin, cluster, &mut ctx);
        self.apply_sky_light(origin, ring, &shade, cluster);
    }

    fn fill_open_sky(&self, cluster: &mut RawCluster) {
        for x in 0..SIZE {
            for y in 0..SIZE {
                for z in 0..SIZE {
                    let mut data = cluster.get_mut(&ClusterBlockPos::new(x, y, z));
                    data.set(self.settings.empty_block);
                    *data.sky_light_state_mut() = LightLevel::MAX;
                }
            }
        }
    }

    /// Steepness at a block column whose surface is at `ground`: the largest height difference
    /// to the four neighbouring columns.
    fn slope_at(&self, x: i64, z: i64, ground: i64) -> u32 {
        [(1, 0), (-1, 0), (0, 1), (0, -1)]
            .iter()
            .map(|(dx, dz)| (self.surface_at(x + dx, z + dz) - ground).unsigned_abs() as u32)
            .max()
            .unwrap()
    }

    fn fill_terrain(
        &self,
        origin: I64Vec3,
        column: &Column,
        ring: &ColumnRing,
        cluster: &mut RawCluster,
        ctx: &mut DensityCtx,
    ) {
        let s = &self.settings;
        let y0 = origin.y;
        let y1 = origin.y + SIZE_I;
        let mut levels = Vec::with_capacity(self.levels);

        for x in 0..SIZE {
            for z in 0..SIZE {
                let biome = column.blend(x, z).dominant();
                let materials = self.biomes[biome as usize].materials;
                let fill_empty = self.materials.empty_fill_range(materials);
                let surface = column.surface(x, z);
                // Blend the column's levels once instead of for every cell
                self.sampler(column, x, z).blend_levels(&mut levels);
                let wx = origin.x + x as i64;
                let wz = origin.z + z as i64;
                let slope = ring.slopes[x * SIZE + z];

                // Sea water only fills cells above the terrain surface, so caves stay dry.
                let mut set = |y: i64,
                               solid: bool,
                               depth: u32,
                               space_above: u32,
                               exposed: bool,
                               cluster: &mut RawCluster| {
                    let sea = !solid && s.sea_liquid.is_some() && y > surface && y <= s.sea_level;
                    let mctx = MaterialCtx {
                        pos: I64Vec3::new(wx, y, wz),
                        solid,
                        depth,
                        space_above,
                        exposed: solid && exposed,
                        slope,
                        sea,
                    };
                    let material = if solid || fill_empty.contains(&y) {
                        self.materials.eval(materials, &mctx, &self.densities, ctx)
                    } else {
                        None
                    };
                    let mut data = cluster.get_mut(&ClusterBlockPos::new(x, (y - y0) as usize, z));
                    match material {
                        Some(Material::Block(block)) => data.set(block),
                        Some(Material::Liquid(liquid)) => {
                            data.set(s.empty_block);
                            *data.liquid_state_mut() = LiquidState::source(liquid);
                        }
                        None if solid => data.set(s.default_solid),
                        None => {
                            data.set(s.empty_block);
                            if let Some(liquid) = s.sea_liquid
                                && sea
                            {
                                *data.liquid_state_mut() = LiquidState::source(liquid);
                            }
                        }
                    }
                };

                // Cells above the surface are empty
                for y in (surface + 1).max(y0)..y1 {
                    set(y, false, 0, 0, false, cluster);
                }
                if surface < y0 {
                    continue;
                }

                // Scan down from above the cluster to know depth and open space of each cell
                let start = surface.min(y1 - 1 + MAX_SCAN as i64);
                let mut prev_solid = start != surface;
                let mut depth = MAX_SCAN;
                let mut space_above = MAX_SCAN;
                let mut air_run = if start == surface { MAX_SCAN } else { 0 };
                // Only the first run below the surface is exposed. A run continuing from above the scan
                // window is deeper than MAX_SCAN, where exposure is not tracked.
                let mut runs_seen = 0;
                let mut exposed = false;

                for y in (y0..=start).rev() {
                    let solid = self.density_between_levels(y, |level| levels[level]) > 0.0;
                    if solid {
                        if prev_solid {
                            depth = (depth + 1).min(MAX_SCAN);
                        } else {
                            depth = 0;
                            space_above = air_run;
                            exposed = start == surface && runs_seen == 0;
                            runs_seen += 1;
                        }
                        air_run = 0;
                    } else {
                        air_run = (air_run + 1).min(MAX_SCAN);
                    }
                    prev_solid = solid;

                    if y < y1 {
                        let (d, sa) = if solid { (depth, space_above) } else { (0, 0) };
                        set(y, solid, d, sa, exposed, cluster);
                    }
                }
            }
        }
    }

    /// Replaces host blocks inside the deposit pockets that reach into the cluster. Only the
    /// grid cells within a pocket's reach of the cluster need to be visited.
    fn place_deposits(&self, origin: I64Vec3, cluster: &mut RawCluster) {
        let last = origin.add_scalar(SIZE_I - 1);

        for deposit in &self.deposits {
            let spacing = deposit.spacing;
            let reach = deposit.grid.reach().ceil() as i64;
            let lo = origin.add_scalar(-reach).map(|v| v.div_euclid(spacing));
            let hi = last.add_scalar(reach).map(|v| v.div_euclid(spacing));

            for cx in lo.x..=hi.x {
                for cy in lo.y..=hi.y {
                    for cz in lo.z..=hi.z {
                        let Some(pocket) = deposit.grid.pocket([cx, cy, cz]) else {
                            continue;
                        };
                        let corner = I64Vec3::new(cx, cy, cz) * spacing;
                        let center = corner + pocket.center.map(|v| v.floor() as i64);
                        if !deposit.y.contains(&center.y) {
                            continue;
                        }
                        if let Some(owners) = &deposit.biomes
                            && !owners[self.biome_at(center.x, center.z).dominant() as usize]
                        {
                            continue;
                        }

                        let reach = pocket.radius.ceil() as i64 + 1;
                        let min = center.add_scalar(-reach).sup(&origin);
                        let max = center.add_scalar(reach).inf(&last);
                        for x in min.x..=max.x {
                            for y in min.y..=max.y {
                                for z in min.z..=max.z {
                                    let block = I64Vec3::new(x, y, z);
                                    let local = (block - corner).map(|v| v as f32).add_scalar(0.5);
                                    if deposit.grid.value(&pocket, local, block) <= 0.0 {
                                        continue;
                                    }
                                    let rel = block - origin;
                                    let mut data = cluster.get_mut(&ClusterBlockPos::new(
                                        rel.x as usize,
                                        rel.y as usize,
                                        rel.z as usize,
                                    ));
                                    if deposit.replaces.contains(&data.block_id()) {
                                        data.set(deposit.block);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// The block a deposit puts at `block` if it holds a host block, decided per block instead
    /// of per cluster: the reference for testing [`Self::place_deposits`].
    #[cfg(test)]
    pub(super) fn deposit_at(&self, block: I64Vec3, host: u16) -> Option<BlockState<StatelessBlock>> {
        // Deposits are placed in order and replace host blocks only, so the first one wins
        self.deposits.iter().find_map(|deposit| {
            // Pockets reach at most into the neighbouring cells
            let own = block.map(|v| v.div_euclid(deposit.spacing));
            let inside = (0..27).any(|i| {
                let cell = own + I64Vec3::new(i % 3 - 1, i / 3 % 3 - 1, i / 9 - 1);
                let Some(pocket) = deposit.grid.pocket([cell.x, cell.y, cell.z]) else {
                    return false;
                };
                let corner = cell * deposit.spacing;
                let center = corner + pocket.center.map(|v| v.floor() as i64);
                let owned = deposit
                    .biomes
                    .as_ref()
                    .is_none_or(|owners| owners[self.biome_at(center.x, center.z).dominant() as usize]);
                let local = (block - corner).map(|v| v as f32).add_scalar(0.5);
                deposit.y.contains(&center.y) && owned && deposit.grid.value(&pocket, local, block) > 0.0
            });
            (inside && deposit.replaces.contains(&host)).then_some(deposit.block)
        })
    }

    /// Places props intersecting the cluster and records how they shade it.
    fn place_props(&self, origin: I64Vec3, cluster: &mut RawCluster, ctx: &mut DensityCtx) -> PropShade {
        struct Sink<'a> {
            world: &'a WorldGen,
            cluster: &'a mut RawCluster,
            origin: I64Vec3,
            anchor: I64Vec3,
            shade: &'a mut PropShade,
        }

        impl PropSink for Sink<'_> {
            fn ground_at(&self, x: i64, z: i64) -> i64 {
                self.world.surface_at(self.anchor.x + x, self.anchor.z + z) + 1 - self.anchor.y
            }

            fn set(&mut self, offset: I64Vec3, block: BlockState<StatelessBlock>, replace: Replace) {
                let rel = self.anchor + offset - self.origin;
                let light = self.world.block_light(block.block_id);
                let inside_xz = (0..SIZE_I).contains(&rel.x) && (0..SIZE_I).contains(&rel.z);

                if !light.passes {
                    if (-1..=SIZE_I).contains(&rel.x) && (-1..=SIZE_I).contains(&rel.z) {
                        let top = &mut self.shade.opaque_top[ring_index(rel.x, rel.z)];
                        *top = (*top).max(rel.y + self.origin.y);
                    }
                } else if inside_xz && rel.y >= SIZE_I {
                    // Dims the light entering the cluster from above. Cells can be written by
                    // several props; resolve them like real cells would be.
                    let key = (rel.x as u8, rel.z as u8, rel.y + self.origin.y);
                    match replace {
                        Replace::Always | Replace::IfYielding => {
                            self.shade.dimming_above.insert(key, light.attenuation);
                        }
                        Replace::IfEmpty => {
                            self.shade.dimming_above.entry(key).or_insert(light.attenuation);
                        }
                    }
                }

                if !inside_xz || !(0..SIZE_I).contains(&rel.y) {
                    return;
                }
                let pos = ClusterBlockPos::new(rel.x as usize, rel.y as usize, rel.z as usize);
                let mut data = self.cluster.get_mut(&pos);
                let is_free = data.liquid_state().is_empty()
                    && (data.block_id() == self.world.settings.empty_block.block_id
                        || replace == Replace::IfYielding
                            && self.world.yields_to_wood[data.block_id() as usize]);
                if replace != Replace::Always && !is_free {
                    return;
                }
                data.set(block);
                *data.liquid_state_mut() = LiquidState::NONE;
            }
        }

        let mut shade = PropShade {
            opaque_top: vec![i64::MIN; RING * RING],
            dimming_above: HashMap::default(),
        };
        let min = origin.xz().add_scalar(-1);
        let max = origin.xz().add_scalar(SIZE_I);
        let y0 = origin.y;

        let mut instances = Vec::new();
        self.for_each_prop(min, max, ctx, |inst| {
            // Props entirely below the cluster neither touch nor shade it
            if inst.anchor.y + inst.prop.bounds.max.y >= y0 {
                instances.push(inst);
            }
        });

        for inst in instances {
            let mut sink = Sink {
                world: self,
                cluster: &mut *cluster,
                origin,
                anchor: inst.anchor,
                shade: &mut shade,
            };
            let site = PropSite {
                anchor: inst.anchor,
                world_seed: self.seed,
            };
            inst.prop
                .prop
                .place(site, &mut PropRng::new(inst.seed), &mut sink);
        }

        shade
    }

    /// Sets the sky light the light engine would settle on for straight-down light: full light
    /// above the highest opaque block of each column, dimmed by foliage on the way down.
    /// Cells whose horizontal neighbours are brighter are activated so the engine spreads light sideways.
    fn apply_sky_light(
        &self,
        origin: I64Vec3,
        ring: &ColumnRing,
        shade: &PropShade,
        cluster: &mut RawCluster,
    ) {
        const MAX_LIGHT: u8 = LightLevel::MAX_COMPONENT_VALUE;
        let s = &self.settings;

        // Highest light-blocking Y per column, including the ring around the cluster
        let sky_top: Vec<i64> = ring
            .surface
            .iter()
            .zip(&shade.opaque_top)
            .map(|(surface, prop)| *surface.max(prop))
            .collect();

        // Light lost in foliage above the cluster, per column
        let mut dimmed_above = [[0u8; SIZE]; SIZE];
        for ((x, z, y), attenuation) in &shade.dimming_above {
            if *y > sky_top[ring_index(*x as i64, *z as i64)] {
                let dimmed = &mut dimmed_above[*x as usize][*z as usize];
                *dimmed = dimmed.saturating_add(*attenuation);
            }
        }

        // Light level per cell; 0 for dark and opaque cells
        let mut levels = vec![0u8; RawCluster::VOLUME];
        let level_index = |x: usize, ly: usize, z: usize| (x * SIZE + z) * SIZE + ly;

        for x in 0..SIZE {
            for z in 0..SIZE {
                let top = sky_top[ring_index(x as i64, z as i64)];
                let mut dimmed = dimmed_above[x][z];

                for ly in (0..SIZE).rev() {
                    let y = origin.y + ly as i64;
                    let mut data = cluster.get_mut(&ClusterBlockPos::new(x, ly, z));
                    let light = self.block_light(data.block_id());
                    if !light.passes {
                        continue;
                    }
                    if y <= top {
                        *data.sky_light_state_mut() = LightLevel::ZERO;
                        continue;
                    }

                    dimmed = dimmed.saturating_add(light.attenuation);
                    let mut level = MAX_LIGHT.saturating_sub(dimmed);
                    if !data.liquid_state().is_empty() {
                        let depth = (s.sea_level - y).clamp(0, u8::MAX as i64) as u8;
                        level = level.min(crate::sky_light_value_in_liquid(depth).components().x);
                    }
                    levels[level_index(x, ly, z)] = level;
                    *data.sky_light_state_mut() = LightLevel::from_intensity(level);
                }
            }
        }

        for x in 0..SIZE {
            for z in 0..SIZE {
                for ly in 0..SIZE {
                    let level = levels[level_index(x, ly, z)];
                    if level == MAX_LIGHT {
                        continue;
                    }
                    let y = origin.y + ly as i64;
                    let (xi, zi) = (x as i64, z as i64);
                    let brighter_neighbour = [(xi + 1, zi), (xi - 1, zi), (xi, zi + 1), (xi, zi - 1)]
                        .into_iter()
                        .any(|(nx, nz)| {
                            let neighbour = if (0..SIZE_I).contains(&nx) && (0..SIZE_I).contains(&nz) {
                                levels[level_index(nx as usize, ly, nz as usize)]
                            } else if y > sky_top[ring_index(nx, nz)] {
                                MAX_LIGHT
                            } else {
                                0
                            };
                            neighbour > level + 1
                        });
                    if !brighter_neighbour {
                        continue;
                    }
                    let mut data = cluster.get_mut(&ClusterBlockPos::new(x, ly, z));
                    if self.block_light(data.block_id()).passes {
                        *data.active_mut() = true;
                    }
                }
            }
        }
    }

    // Spawn
    // ----------------------------------------------------------------------------------------------------

    /// Finds a dry, prop-free surface position near `near` and returns the first empty cell above it.
    pub fn find_spawn(&self, near: I64Vec2) -> I64Vec3 {
        const SEARCH_RADIUS: i64 = 32;
        let s = &self.settings;
        let mut ctx = self.densities.new_ctx();
        let center = near.map(|v| v.div_euclid(SIZE_I));

        // Rings of increasing radius around the start, in cluster units
        for r in 0..=SEARCH_RADIUS {
            for dz in -r..=r {
                for dx in -r..=r {
                    if dx.abs() != r && dz.abs() != r {
                        continue;
                    }
                    let x = (center.x + dx) * SIZE_I + SIZE_I / 2;
                    let z = (center.y + dz) * SIZE_I + SIZE_I / 2;
                    let ground = self.surface_at(x, z);
                    if ground <= s.sea_level || ground >= s.vertical_range.end {
                        continue;
                    }
                    let mut blocked = false;
                    let p = I64Vec2::new(x, z);
                    self.for_each_prop(p, p, &mut ctx, |_| blocked = true);
                    if !blocked {
                        return I64Vec3::new(x, ground + 1, z);
                    }
                }
            }
        }

        I64Vec3::new(
            near.x,
            self.surface_at(near.x, near.y).max(s.sea_level) + 1,
            near.y,
        )
    }
}
