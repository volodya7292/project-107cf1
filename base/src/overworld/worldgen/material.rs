//! Material providers: graphs that decide which block or liquid fills a cell.
//!
//! Providers are evaluated per cell with a [`MaterialCtx`] describing the cell's surroundings
//! (depth below the surface, open space above it, ...). A provider may return nothing, which lets
//! [`queue`] fall through to the next provider.
//!
//! ```ignore
//! use base::overworld::worldgen::material::{self as m, cond};
//! let ground = m::solidity(
//!     m::queue([
//!         m::layers([(m::Thickness::Fixed(1), m::block(grass)), (m::Thickness::Fixed(3), m::block(dirt))]),
//!         m::block(stone),
//!     ]),
//!     m::nothing(),
//! );
//! ```

use super::density::compiled::{CompiledDensities, DensityCompiler, DensityCtx, NodeId};
use super::density::{Density, Salt};
use super::hash;
use super::pos::SamplePos;
use crate::overworld::block::BlockState;
use crate::registry::StatelessBlock;
use common::glm::I64Vec3;
use std::ops::Range;
use std::sync::Arc;

#[derive(Copy, Clone)]
pub enum Material {
    Block(BlockState<StatelessBlock>),
    /// A liquid source in an otherwise empty cell.
    Liquid(u16),
}

impl Material {
    pub fn block_id(&self) -> Option<u16> {
        match self {
            Material::Block(b) => Some(b.block_id),
            Material::Liquid(_) => None,
        }
    }
}

/// Vertical layer thickness in blocks.
#[derive(Clone)]
pub enum Thickness {
    Fixed(u32),
    /// `field` (expected in `[-1, 1]`) is mapped to `[min, max]` blocks.
    Field {
        field: Density,
        min: u32,
        max: u32,
    },
}

#[derive(Clone)]
pub enum Condition {
    /// The cell is solid terrain.
    Solid,
    /// World-space Y is in range.
    Y(Range<i64>),
    /// Number of solid cells above this one until the first empty cell (0 = top block).
    Depth(Range<u32>),
    /// Number of empty cells above the top of this solid run (capped by the scan distance).
    SpaceAbove(Range<u32>),
    /// Steepness of the terrain at the cell's column: the largest height difference between its
    /// surface and those of the four neighbouring columns, in blocks.
    Slope(Range<u32>),
    /// The cell's solid run reaches the terrain surface, i.e. it is not a cave floor or ceiling.
    Exposed,
    /// The cell is empty and holds sea water: above the terrain surface and not above sea level.
    /// Rivers count as sea; caves stay dry.
    Sea,
    /// The value of a density field at the cell is in range.
    Field(Density, Range<f32>),
    And(Vec<Condition>),
    Or(Vec<Condition>),
    Not(Box<Condition>),
}

impl Condition {
    pub fn and(self, other: Condition) -> Condition {
        Condition::And(vec![self, other])
    }

    pub fn or(self, other: Condition) -> Condition {
        Condition::Or(vec![self, other])
    }

    pub fn not(self) -> Condition {
        Condition::Not(Box::new(self))
    }
}

/// Condition builders.
pub mod cond {
    use super::Condition;
    use crate::overworld::worldgen::density::Density;
    use std::ops::Range;

    pub fn solid() -> Condition {
        Condition::Solid
    }

    pub fn y(range: Range<i64>) -> Condition {
        Condition::Y(range)
    }

    pub fn depth(range: Range<u32>) -> Condition {
        Condition::Depth(range)
    }

    pub fn space_above(range: Range<u32>) -> Condition {
        Condition::SpaceAbove(range)
    }

    pub fn exposed() -> Condition {
        Condition::Exposed
    }

    pub fn sea() -> Condition {
        Condition::Sea
    }

    pub fn slope(range: Range<u32>) -> Condition {
        Condition::Slope(range)
    }

    pub fn field(field: impl Into<Density>, range: Range<f32>) -> Condition {
        Condition::Field(field.into(), range)
    }
}

pub(super) enum MatNode {
    Nothing,
    Constant(Material),
    Solidity {
        solid: MaterialProvider,
        empty: MaterialProvider,
    },
    Queue(Vec<MaterialProvider>),
    Layers(Vec<(Thickness, MaterialProvider)>),
    If {
        cond: Condition,
        then: MaterialProvider,
        otherwise: MaterialProvider,
    },
    Weighted {
        salt: Salt,
        entries: Vec<(f32, MaterialProvider)>,
    },
    Field {
        field: Density,
        bands: Vec<(f32, MaterialProvider)>,
        fallback: MaterialProvider,
    },
}

/// Handle to a node of a material provider graph.
#[derive(Clone)]
pub struct MaterialProvider(pub(super) Arc<MatNode>);

impl MaterialProvider {
    fn new(node: MatNode) -> Self {
        Self(Arc::new(node))
    }
}

impl From<Material> for MaterialProvider {
    fn from(m: Material) -> Self {
        constant(m)
    }
}

impl From<BlockState<StatelessBlock>> for MaterialProvider {
    fn from(b: BlockState<StatelessBlock>) -> Self {
        block(b)
    }
}

// Builder functions
// --------------------------------------------------------------------------------------------------------

/// Provides no material; the cell keeps the world default (stone if solid, air/water if empty).
pub fn nothing() -> MaterialProvider {
    MaterialProvider::new(MatNode::Nothing)
}

pub fn constant(material: Material) -> MaterialProvider {
    MaterialProvider::new(MatNode::Constant(material))
}

pub fn block(block: BlockState<StatelessBlock>) -> MaterialProvider {
    constant(Material::Block(block))
}

pub fn liquid(liquid_id: u16) -> MaterialProvider {
    constant(Material::Liquid(liquid_id))
}

/// Splits on terrain solidity: `solid` for solid cells, `empty` for empty ones.
pub fn solidity(solid: impl Into<MaterialProvider>, empty: impl Into<MaterialProvider>) -> MaterialProvider {
    MaterialProvider::new(MatNode::Solidity {
        solid: solid.into(),
        empty: empty.into(),
    })
}

/// Returns the first provider that yields a material (highest priority first).
pub fn queue<I: IntoIterator<Item = MaterialProvider>>(providers: I) -> MaterialProvider {
    MaterialProvider::new(MatNode::Queue(providers.into_iter().collect()))
}

/// Stacks layers from the surface downwards (by depth). Below the last layer nothing is provided.
/// Only applies to solid cells.
pub fn layers<I: IntoIterator<Item = (Thickness, MaterialProvider)>>(layers: I) -> MaterialProvider {
    MaterialProvider::new(MatNode::Layers(layers.into_iter().collect()))
}

pub fn when(cond: Condition, then: impl Into<MaterialProvider>) -> MaterialProvider {
    if_else(cond, then, nothing())
}

pub fn if_else(
    cond: Condition,
    then: impl Into<MaterialProvider>,
    otherwise: impl Into<MaterialProvider>,
) -> MaterialProvider {
    MaterialProvider::new(MatNode::If {
        cond,
        then: then.into(),
        otherwise: otherwise.into(),
    })
}

/// Picks one provider per cell at random, proportionally to its weight.
pub fn weighted<I: IntoIterator<Item = (f32, MaterialProvider)>>(
    salt: impl Into<Salt>,
    entries: I,
) -> MaterialProvider {
    let entries: Vec<_> = entries.into_iter().collect();
    assert!(entries.iter().all(|e| e.0 >= 0.0), "weights must be non-negative");
    assert!(
        entries.iter().any(|e| e.0 > 0.0),
        "at least one weight must be positive"
    );
    MaterialProvider::new(MatNode::Weighted {
        salt: salt.into(),
        entries,
    })
}

/// Picks a provider by the value of `field`: the first band whose upper bound is greater than the value.
pub fn field<I: IntoIterator<Item = (f32, MaterialProvider)>>(
    field: impl Into<Density>,
    bands: I,
    fallback: impl Into<MaterialProvider>,
) -> MaterialProvider {
    let bands: Vec<_> = bands.into_iter().collect();
    assert!(
        bands.windows(2).all(|w| w[0].0 < w[1].0),
        "field bands must be sorted by their upper bound"
    );
    MaterialProvider::new(MatNode::Field {
        field: field.into(),
        bands,
        fallback: fallback.into(),
    })
}

// Compilation & evaluation
// --------------------------------------------------------------------------------------------------------

/// What a material provider knows about the cell being filled.
#[derive(Copy, Clone, Debug)]
pub struct MaterialCtx {
    /// The cell's block.
    pub pos: I64Vec3,
    pub solid: bool,
    /// Solid cells above this one until the first empty cell; 0 for empty cells.
    pub depth: u32,
    /// Empty cells above the top of this solid run; 0 for empty cells.
    pub space_above: u32,
    /// The solid run reaches the terrain surface (not inside a cave). Exact only for `depth < MAX_SCAN`.
    pub exposed: bool,
    /// Largest surface height difference to the four neighbouring columns, in blocks.
    pub slope: u32,
    /// The cell is empty and filled by the sea (see [`Condition::Sea`]).
    pub sea: bool,
}

impl MaterialCtx {
    fn sample_pos(&self) -> SamplePos {
        SamplePos::at_block(self.pos)
    }
}

pub type MatId = u32;

enum RtThickness {
    Fixed(u32),
    Field { field: NodeId, min: u32, max: u32 },
}

enum RtCond {
    Solid,
    Y(Range<i64>),
    Depth(Range<u32>),
    SpaceAbove(Range<u32>),
    Slope(Range<u32>),
    Exposed,
    Sea,
    Field(NodeId, Range<f32>),
    And(Vec<RtCond>),
    Or(Vec<RtCond>),
    Not(Box<RtCond>),
}

enum RtMat {
    Nothing,
    Constant(Material),
    Solidity {
        solid: MatId,
        empty: MatId,
    },
    Queue(Vec<MatId>),
    Layers(Vec<(RtThickness, MatId)>),
    If {
        cond: RtCond,
        then: MatId,
        otherwise: MatId,
    },
    Weighted {
        seed: u64,
        cumulative: Vec<(f32, MatId)>,
    },
    Field {
        field: NodeId,
        bands: Vec<(f32, MatId)>,
        fallback: MatId,
    },
}

pub struct MaterialCompiler {
    seed: u64,
    nodes: Vec<RtMat>,
    memo: common::types::HashMap<*const MatNode, MatId>,
    keep_alive: Vec<MaterialProvider>,
}

impl MaterialCompiler {
    pub fn new(seed: u64) -> Self {
        Self {
            seed,
            nodes: Vec::new(),
            memo: Default::default(),
            keep_alive: Vec::new(),
        }
    }

    pub fn add(&mut self, provider: &MaterialProvider, densities: &mut DensityCompiler) -> MatId {
        let ptr = Arc::as_ptr(&provider.0);
        if let Some(id) = self.memo.get(&ptr) {
            return *id;
        }

        let node = match &*provider.0 {
            MatNode::Nothing => RtMat::Nothing,
            MatNode::Constant(m) => RtMat::Constant(*m),
            MatNode::Solidity { solid, empty } => RtMat::Solidity {
                solid: self.add(solid, densities),
                empty: self.add(empty, densities),
            },
            MatNode::Queue(list) => RtMat::Queue(list.iter().map(|p| self.add(p, densities)).collect()),
            MatNode::Layers(layers) => RtMat::Layers(
                layers
                    .iter()
                    .map(|(thickness, p)| {
                        let thickness = match thickness {
                            Thickness::Fixed(v) => RtThickness::Fixed(*v),
                            Thickness::Field { field, min, max } => {
                                assert!(min <= max);
                                RtThickness::Field {
                                    field: densities.add_root(field),
                                    min: *min,
                                    max: *max,
                                }
                            }
                        };
                        (thickness, self.add(p, densities))
                    })
                    .collect(),
            ),
            MatNode::If {
                cond,
                then,
                otherwise,
            } => RtMat::If {
                cond: compile_cond(cond, densities),
                then: self.add(then, densities),
                otherwise: self.add(otherwise, densities),
            },
            MatNode::Weighted { salt, entries } => {
                let total: f32 = entries.iter().map(|e| e.0).sum();
                let mut acc = 0.0;
                let cumulative = entries
                    .iter()
                    .map(|(w, p)| {
                        acc += w / total;
                        (acc, self.add(p, densities))
                    })
                    .collect();
                RtMat::Weighted {
                    seed: hash::combine(self.seed, salt.0),
                    cumulative,
                }
            }
            MatNode::Field {
                field,
                bands,
                fallback,
            } => RtMat::Field {
                field: densities.add_root(field),
                bands: bands.iter().map(|(v, p)| (*v, self.add(p, densities))).collect(),
                fallback: self.add(fallback, densities),
            },
        };

        self.nodes.push(node);
        let id = (self.nodes.len() - 1) as MatId;
        self.memo.insert(ptr, id);
        self.keep_alive.push(provider.clone());
        id
    }

    pub fn finish(self) -> CompiledMaterials {
        let empty_fill = (0..self.nodes.len())
            .map(|id| empty_fill_range(&self.nodes, id as MatId))
            .collect();
        CompiledMaterials {
            nodes: self.nodes,
            empty_fill,
        }
    }
}

fn compile_cond(cond: &Condition, densities: &mut DensityCompiler) -> RtCond {
    match cond {
        Condition::Solid => RtCond::Solid,
        Condition::Y(r) => RtCond::Y(r.clone()),
        Condition::Depth(r) => RtCond::Depth(r.clone()),
        Condition::SpaceAbove(r) => RtCond::SpaceAbove(r.clone()),
        Condition::Exposed => RtCond::Exposed,
        Condition::Sea => RtCond::Sea,
        Condition::Slope(r) => RtCond::Slope(r.clone()),
        Condition::Field(d, r) => RtCond::Field(densities.add_root(d), r.clone()),
        Condition::And(list) => RtCond::And(list.iter().map(|c| compile_cond(c, densities)).collect()),
        Condition::Or(list) => RtCond::Or(list.iter().map(|c| compile_cond(c, densities)).collect()),
        Condition::Not(c) => RtCond::Not(Box::new(compile_cond(c, densities))),
    }
}

const ALL_Y: Range<i64> = i64::MIN..i64::MAX;
const NO_Y: Range<i64> = 0..0;

/// The smallest range containing both.
fn hull(a: Range<i64>, b: Range<i64>) -> Range<i64> {
    if a.is_empty() {
        b
    } else if b.is_empty() {
        a
    } else {
        a.start.min(b.start)..a.end.max(b.end)
    }
}

fn intersection(a: Range<i64>, b: Range<i64>) -> Range<i64> {
    let range = a.start.max(b.start)..a.end.min(b.end);
    if range.is_empty() { NO_Y } else { range }
}

/// Conservative range of Y in which `cond` can hold for an empty cell.
fn cond_empty_range(cond: &RtCond) -> Range<i64> {
    match cond {
        RtCond::Solid | RtCond::Depth(_) | RtCond::SpaceAbove(_) | RtCond::Exposed => NO_Y,
        RtCond::Y(r) => r.clone(),
        RtCond::And(list) => list.iter().map(cond_empty_range).fold(ALL_Y, intersection),
        RtCond::Or(list) => list.iter().map(cond_empty_range).fold(NO_Y, hull),
        RtCond::Slope(_) | RtCond::Sea | RtCond::Field(..) | RtCond::Not(_) => ALL_Y,
    }
}

/// Conservative range of Y in which a provider can return a material for an empty cell.
/// Lets the generator skip evaluating providers for the (very common) empty cells elsewhere.
fn empty_fill_range(nodes: &[RtMat], id: MatId) -> Range<i64> {
    match &nodes[id as usize] {
        RtMat::Nothing | RtMat::Layers(_) => NO_Y,
        RtMat::Constant(_) => ALL_Y,
        RtMat::Solidity { empty, .. } => empty_fill_range(nodes, *empty),
        RtMat::Queue(list) => list.iter().map(|p| empty_fill_range(nodes, *p)).fold(NO_Y, hull),
        RtMat::If {
            cond,
            then,
            otherwise,
        } => hull(
            intersection(cond_empty_range(cond), empty_fill_range(nodes, *then)),
            empty_fill_range(nodes, *otherwise),
        ),
        RtMat::Weighted { cumulative, .. } => cumulative
            .iter()
            .map(|(_, p)| empty_fill_range(nodes, *p))
            .fold(NO_Y, hull),
        RtMat::Field { bands, fallback, .. } => bands
            .iter()
            .map(|(_, p)| empty_fill_range(nodes, *p))
            .fold(empty_fill_range(nodes, *fallback), hull),
    }
}

pub struct CompiledMaterials {
    nodes: Vec<RtMat>,
    empty_fill: Vec<Range<i64>>,
}

impl CompiledMaterials {
    /// A range of Y outside of which the provider returns nothing for empty cells; empty if it
    /// never fills them.
    pub fn empty_fill_range(&self, id: MatId) -> Range<i64> {
        self.empty_fill[id as usize].clone()
    }

    pub fn eval(
        &self,
        id: MatId,
        ctx: &MaterialCtx,
        densities: &CompiledDensities,
        dctx: &mut DensityCtx,
    ) -> Option<Material> {
        match &self.nodes[id as usize] {
            RtMat::Nothing => None,
            RtMat::Constant(m) => Some(*m),
            RtMat::Solidity { solid, empty } => {
                self.eval(if ctx.solid { *solid } else { *empty }, ctx, densities, dctx)
            }
            RtMat::Queue(list) => list.iter().find_map(|p| self.eval(*p, ctx, densities, dctx)),
            RtMat::Layers(layers) => {
                if !ctx.solid {
                    return None;
                }
                let mut top = 0;
                for (thickness, provider) in layers {
                    let t = match thickness {
                        RtThickness::Fixed(v) => *v,
                        RtThickness::Field { field, min, max } => {
                            let v =
                                densities.eval(*field, &ctx.sample_pos(), dctx).clamp(-1.0, 1.0) * 0.5 + 0.5;
                            min + ((max - min) as f32 * v).round() as u32
                        }
                    };
                    top += t;
                    if ctx.depth < top {
                        return self.eval(*provider, ctx, densities, dctx);
                    }
                }
                None
            }
            RtMat::If {
                cond,
                then,
                otherwise,
            } => {
                let branch = if check(cond, ctx, densities, dctx) {
                    *then
                } else {
                    *otherwise
                };
                self.eval(branch, ctx, densities, dctx)
            }
            RtMat::Weighted { seed, cumulative } => {
                let p = &ctx.pos;
                let r = hash::unit_f32(hash::hash3(*seed, p.x, p.y, p.z));
                let idx = cumulative
                    .partition_point(|(c, _)| *c <= r)
                    .min(cumulative.len() - 1);
                self.eval(cumulative[idx].1, ctx, densities, dctx)
            }
            RtMat::Field {
                field,
                bands,
                fallback,
            } => {
                let v = densities.eval(*field, &ctx.sample_pos(), dctx);
                let provider = bands
                    .iter()
                    .find(|(upper, _)| v < *upper)
                    .map_or(*fallback, |b| b.1);
                self.eval(provider, ctx, densities, dctx)
            }
        }
    }
}

fn check(cond: &RtCond, ctx: &MaterialCtx, densities: &CompiledDensities, dctx: &mut DensityCtx) -> bool {
    match cond {
        RtCond::Solid => ctx.solid,
        RtCond::Y(r) => r.contains(&ctx.pos.y),
        RtCond::Depth(r) => ctx.solid && r.contains(&ctx.depth),
        RtCond::SpaceAbove(r) => ctx.solid && r.contains(&ctx.space_above),
        RtCond::Exposed => ctx.solid && ctx.exposed,
        RtCond::Sea => ctx.sea,
        RtCond::Slope(r) => r.contains(&ctx.slope),
        RtCond::Field(field, r) => r.contains(&densities.eval(*field, &ctx.sample_pos(), dctx)),
        RtCond::And(list) => list.iter().all(|c| check(c, ctx, densities, dctx)),
        RtCond::Or(list) => list.iter().any(|c| check(c, ctx, densities, dctx)),
        RtCond::Not(c) => !check(c, ctx, densities, dctx),
    }
}
