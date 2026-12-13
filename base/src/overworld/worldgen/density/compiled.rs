//! Compilation of density graphs into a flat arena and their evaluation.
//!
//! Compilation binds the graphs to a world seed, deduplicates shared nodes, folds constants
//! and assigns cache slots to nodes whose value is reused (shared nodes and 2D sub-graphs below 3D nodes).

use super::simplex::{Gradients, Lattice};
use super::{
    Axis, BinaryOp, CellReturn, CellularDef, Curve, CustomDensity, Density, Node, NoiseDef, NoiseDims,
    UnaryOp,
};
use crate::overworld::worldgen::deposit::{Pocket, PocketGrid};
use crate::overworld::worldgen::hash;
use crate::overworld::worldgen::pos::{SamplePos, Scale, split};
use common::glm::{I64Vec3, Vec3};
use common::types::HashMap;
use std::sync::Arc;

pub type NodeId = u32;

const DEP_X: u8 = 1;
const DEP_Y: u8 = 2;
const DEP_Z: u8 = 4;

const fn axis_dep(axis: usize) -> u8 {
    1 << axis
}

struct Fbm {
    /// Seed and lattice of each octave.
    octaves: Vec<(u64, Lattice)>,
    gradients: Gradients,
    dims: NoiseDims,
    persistence: f32,
    norm: f32,
}

impl Fbm {
    fn new(def: &NoiseDef, seed: u64) -> Self {
        let base = hash::combine(seed, def.salt.0);
        let octaves = (0..def.octaves)
            .map(|i| {
                let frequency = def.frequency * def.lacunarity.powi(i as i32);
                (hash::combine(base, i as u64), Lattice::new(frequency))
            })
            .collect();
        let amplitude_sum: f32 = (0..def.octaves).map(|i| def.persistence.powi(i as i32)).sum();

        Self {
            octaves,
            gradients: Gradients::get(),
            dims: def.dims,
            persistence: def.persistence,
            norm: 1.0 / amplitude_sum,
        }
    }

    fn sample(&self, p: &SamplePos) -> f32 {
        let mut total = 0.0;
        let mut amplitude = 1.0;

        for (seed, lattice) in &self.octaves {
            total += amplitude
                * match self.dims {
                    NoiseDims::D2 => self.gradients.noise2(*seed, p, lattice),
                    NoiseDims::D3 => self.gradients.noise3(*seed, p, lattice),
                };
            amplitude *= self.persistence;
        }

        total * self.norm
    }
}

struct Cellular {
    seed: u64,
    frequency: Scale,
    jitter: f32,
    output: CellReturn,
}

impl Cellular {
    fn new(def: &CellularDef, seed: u64) -> Self {
        assert!(
            (0.0..=1.0).contains(&def.jitter),
            "cellular jitter must be in [0, 1]"
        );
        Self {
            seed: hash::combine(seed, def.salt.0),
            frequency: Scale::new(def.frequency as f64),
            // Keep feature points inside their cells so a 3x3 search is sufficient
            jitter: def.jitter * 0.9,
            output: def.output,
        }
    }

    fn sample(&self, p: &SamplePos) -> f32 {
        let (cx, fx) = p.scaled_axis(0, self.frequency);
        let (cz, fz) = p.scaled_axis(2, self.frequency);

        let mut f1 = f32::MAX;
        let mut f2 = f32::MAX;
        let mut nearest_hash = 0;

        for dz in -1..=1 {
            for dx in -1..=1 {
                let h = hash::hash2(self.seed, cx.wrapping_add(dx), cz.wrapping_add(dz));
                let jx = (hash::unit_f32(h) - 0.5) * self.jitter;
                let jz = (hash::unit_f32(hash::mix64(h)) - 0.5) * self.jitter;
                // Feature point minus position, in cell units
                let ox = dx as f32 + 0.5 + jx - fx;
                let oz = dz as f32 + 0.5 + jz - fz;
                let d = (ox * ox + oz * oz).sqrt();

                if d < f1 {
                    f2 = f1;
                    f1 = d;
                    nearest_hash = h;
                } else if d < f2 {
                    f2 = d;
                }
            }
        }

        match self.output {
            CellReturn::Distance => f1,
            CellReturn::BorderDistance => f2 - f1,
            CellReturn::CellValue => hash::unit_f32(hash::mix64(nearest_hash ^ 0x5bd1e995)) * 2.0 - 1.0,
        }
    }
}

struct Blobs {
    grid: PocketGrid,
    /// `1 / spacing`: maps positions to grid cells.
    to_cell: Scale,
    /// Index of this node's [`BlobMemo`] in the evaluation context.
    memo: usize,
}

/// The pocket of the grid cell a [`Blobs`] node looked at last. Terrain is filled column by
/// column, so successive positions mostly fall into the same grid cell.
#[derive(Copy, Clone, Default)]
struct BlobMemo {
    valid: bool,
    cell: [i64; 3],
    pocket: Option<Pocket>,
}

impl Blobs {
    fn sample(&self, p: &SamplePos, memo: &mut BlobMemo) -> f32 {
        let mut cell = [0i64; 3];
        let mut local = Vec3::zeros();
        for axis in 0..3 {
            let (c, f) = p.scaled_axis(axis, self.to_cell);
            cell[axis] = c;
            local[axis] = f * self.grid.spacing;
        }
        if !memo.valid || memo.cell != cell {
            *memo = BlobMemo {
                valid: true,
                cell,
                pocket: self.grid.pocket(cell),
            };
        }
        self.grid
            .value_around(cell, memo.pocket.as_ref(), local, p.block())
    }
}

enum Op {
    Constant(f32),
    Coord(usize),
    YGradient {
        from_y: f32,
        inv_range: f32,
        from_value: f32,
        delta: f32,
    },
    Noise(Fbm),
    Cellular(Cellular),
    Blobs(Blobs),
    Unary(UnaryOp, NodeId),
    Binary(BinaryOp, NodeId, NodeId),
    Clamp(NodeId, f32, f32),
    Terrace(NodeId, f32, f32),
    Lerp(NodeId, NodeId, NodeId),
    /// `input * mul + add`
    Affine(NodeId, f32, f32),
    Curve(NodeId, Arc<Curve>),
    Select {
        input: NodeId,
        threshold: f32,
        below: NodeId,
        above: NodeId,
    },
    Transform {
        input: NodeId,
        scale: [Scale; 3],
        /// Split into block and offset, like positions.
        shift: [(i64, f32); 3],
    },
    Warp {
        input: NodeId,
        offsets: [Option<NodeId>; 3],
        strength: f32,
    },
    YOverride(NodeId, f32),
    Custom(CustomDensity),
}

impl Op {
    fn children(&self) -> impl Iterator<Item = NodeId> {
        let list: [Option<NodeId>; 4] = match self {
            Op::Constant(_) | Op::Coord(_) | Op::YGradient { .. } | Op::Noise(_) | Op::Cellular(_) => {
                [None; 4]
            }
            Op::Blobs(_) | Op::Custom(_) => [None; 4],
            Op::Unary(_, a)
            | Op::Clamp(a, _, _)
            | Op::Terrace(a, _, _)
            | Op::Affine(a, _, _)
            | Op::Curve(a, _)
            | Op::Transform { input: a, .. }
            | Op::YOverride(a, _) => [Some(*a), None, None, None],
            Op::Binary(_, a, b) => [Some(*a), Some(*b), None, None],
            Op::Lerp(a, b, c) => [Some(*a), Some(*b), Some(*c), None],
            Op::Select {
                input, below, above, ..
            } => [Some(*input), Some(*below), Some(*above), None],
            Op::Warp { input, offsets, .. } => [Some(*input), offsets[0], offsets[1], offsets[2]],
        };
        list.into_iter().flatten()
    }

    /// Nodes that are too cheap to be worth caching.
    fn is_trivial(&self) -> bool {
        matches!(self, Op::Constant(_) | Op::Coord(_) | Op::YGradient { .. })
    }
}

struct RtNode {
    op: Op,
    deps: u8,
    cache_slot: Option<u32>,
}

/// Compiles density graphs for one world seed. All graphs of a world share one compiler,
/// so sub-graphs shared between biomes are evaluated once per position.
pub struct DensityCompiler {
    seed: u64,
    nodes: Vec<RtNode>,
    memo: HashMap<*const Node, NodeId>,
    force_cache: Vec<bool>,
    roots: Vec<NodeId>,
    blob_nodes: usize,
    /// Keeps memoized nodes alive so their addresses stay unique during compilation.
    keep_alive: Vec<Density>,
}

impl DensityCompiler {
    pub fn new(seed: u64) -> Self {
        Self {
            seed,
            nodes: Vec::new(),
            memo: HashMap::default(),
            force_cache: Vec::new(),
            roots: Vec::new(),
            blob_nodes: 0,
            keep_alive: Vec::new(),
        }
    }

    /// Adds a graph whose output will be queried directly.
    pub fn add_root(&mut self, density: &Density) -> NodeId {
        let id = self.add(density);
        self.roots.push(id);
        id
    }

    fn push(&mut self, op: Op, deps: u8) -> NodeId {
        self.nodes.push(RtNode {
            op,
            deps,
            cache_slot: None,
        });
        self.force_cache.push(false);
        (self.nodes.len() - 1) as NodeId
    }

    fn constant_of(&self, id: NodeId) -> Option<f32> {
        match self.nodes[id as usize].op {
            Op::Constant(v) => Some(v),
            _ => None,
        }
    }

    fn deps(&self, id: NodeId) -> u8 {
        self.nodes[id as usize].deps
    }

    fn add(&mut self, density: &Density) -> NodeId {
        let ptr = Arc::as_ptr(&density.0);
        if let Some(id) = self.memo.get(&ptr) {
            return *id;
        }

        let id = self.compile_node(&density.0);
        self.memo.insert(ptr, id);
        self.keep_alive.push(density.clone());
        id
    }

    fn compile_node(&mut self, node: &Node) -> NodeId {
        match node {
            Node::Constant(v) => self.push(Op::Constant(*v), 0),
            Node::Coord(axis) => self.push(Op::Coord(*axis as usize), axis_dep(*axis as usize)),
            Node::YGradient {
                from_y,
                to_y,
                from_value,
                to_value,
            } => self.push(
                Op::YGradient {
                    from_y: *from_y,
                    inv_range: 1.0 / (to_y - from_y),
                    from_value: *from_value,
                    delta: to_value - from_value,
                },
                DEP_Y,
            ),
            Node::Noise(def) => {
                let deps = match def.dims {
                    NoiseDims::D2 => DEP_X | DEP_Z,
                    NoiseDims::D3 => DEP_X | DEP_Y | DEP_Z,
                };
                self.push(Op::Noise(Fbm::new(def, self.seed)), deps)
            }
            Node::Cellular(def) => self.push(Op::Cellular(Cellular::new(def, self.seed)), DEP_X | DEP_Z),
            Node::Blobs(def) => {
                self.blob_nodes += 1;
                self.push(
                    Op::Blobs(Blobs {
                        grid: PocketGrid {
                            seed: hash::combine(self.seed, def.salt.0),
                            spacing: def.spacing,
                            radius: def.radius,
                            chance: def.chance,
                        },
                        to_cell: Scale::new(1.0 / def.spacing as f64),
                        memo: self.blob_nodes - 1,
                    }),
                    DEP_X | DEP_Y | DEP_Z,
                )
            }
            Node::Unary(op, input) => {
                let a = self.add(input);
                if let Some(v) = self.constant_of(a) {
                    return self.push(Op::Constant(eval_unary(*op, v)), 0);
                }
                self.push(Op::Unary(*op, a), self.deps(a))
            }
            Node::Binary(op, lhs, rhs) => {
                let a = self.add(lhs);
                let b = self.add(rhs);
                match (self.constant_of(a), self.constant_of(b)) {
                    (Some(va), Some(vb)) => return self.push(Op::Constant(eval_binary(*op, va, vb)), 0),
                    (Some(0.0), None) if *op == BinaryOp::Add => return b,
                    (None, Some(0.0)) if matches!(op, BinaryOp::Add | BinaryOp::Sub) => return a,
                    (Some(1.0), None) if *op == BinaryOp::Mul => return b,
                    (None, Some(1.0)) if *op == BinaryOp::Mul => return a,
                    (Some(0.0), None) | (None, Some(0.0)) if *op == BinaryOp::Mul => {
                        return self.push(Op::Constant(0.0), 0);
                    }
                    _ => {}
                }
                self.push(Op::Binary(*op, a, b), self.deps(a) | self.deps(b))
            }
            Node::Terrace {
                input,
                step,
                sharpness,
            } => {
                let a = self.add(input);
                if let Some(v) = self.constant_of(a) {
                    return self.push(Op::Constant(terrace(v, *step, *sharpness)), 0);
                }
                self.push(Op::Terrace(a, *step, *sharpness), self.deps(a))
            }
            Node::Clamp { input, min, max } => {
                let a = self.add(input);
                if let Some(v) = self.constant_of(a) {
                    return self.push(Op::Constant(v.clamp(*min, *max)), 0);
                }
                self.push(Op::Clamp(a, *min, *max), self.deps(a))
            }
            Node::Lerp { t, a, b } => {
                let (t, a, b) = (self.add(t), self.add(a), self.add(b));
                match self.constant_of(t) {
                    Some(v) if v <= 0.0 => return a,
                    Some(v) if v >= 1.0 => return b,
                    _ => {}
                }
                self.push(Op::Lerp(t, a, b), self.deps(t) | self.deps(a) | self.deps(b))
            }
            Node::Remap { input, from, to } => {
                let a = self.add(input);
                let mul = (to.1 - to.0) / (from.1 - from.0);
                let add = to.0 - from.0 * mul;
                if let Some(v) = self.constant_of(a) {
                    return self.push(Op::Constant(v * mul + add), 0);
                }
                self.push(Op::Affine(a, mul, add), self.deps(a))
            }
            Node::Curve { input, curve } => {
                let a = self.add(input);
                if let Some(v) = self.constant_of(a) {
                    return self.push(Op::Constant(curve.eval(v)), 0);
                }
                self.push(Op::Curve(a, Arc::clone(curve)), self.deps(a))
            }
            Node::Select {
                input,
                threshold,
                below,
                above,
            } => {
                let input = self.add(input);
                let below = self.add(below);
                let above = self.add(above);
                if let Some(v) = self.constant_of(input) {
                    return if v < *threshold { below } else { above };
                }
                let deps = self.deps(input) | self.deps(below) | self.deps(above);
                self.push(
                    Op::Select {
                        input,
                        threshold: *threshold,
                        below,
                        above,
                    },
                    deps,
                )
            }
            Node::Transform { input, scale, offset } => {
                let a = self.add(input);
                if self.deps(a) == 0 {
                    return a;
                }
                self.push(
                    Op::Transform {
                        input: a,
                        scale: std::array::from_fn(|axis| Scale::new(scale[axis] as f64)),
                        shift: std::array::from_fn(|axis| split(0, offset[axis])),
                    },
                    self.deps(a),
                )
            }
            Node::Warp {
                input,
                offsets,
                strength,
            } => {
                let a = self.add(input);
                let input_deps = self.deps(a);
                let mut deps = input_deps;
                let mut ids = [None; 3];
                for (axis, offset) in offsets.iter().enumerate() {
                    // Offsets along axes the input ignores have no effect
                    if let Some(offset) = offset
                        && input_deps & axis_dep(axis) != 0
                    {
                        let id = self.add(offset);
                        deps |= self.deps(id);
                        ids[axis] = Some(id);
                    }
                }
                if ids.iter().all(Option::is_none) {
                    return a;
                }
                self.push(
                    Op::Warp {
                        input: a,
                        offsets: ids,
                        strength: *strength,
                    },
                    deps,
                )
            }
            Node::YOverride { input, y } => {
                let a = self.add(input);
                if self.deps(a) & DEP_Y == 0 {
                    return a;
                }
                self.push(Op::YOverride(a, *y), self.deps(a) & !DEP_Y)
            }
            Node::Cache(input) => {
                let a = self.add(input);
                self.force_cache[a as usize] = true;
                a
            }
            Node::Custom(custom) => {
                let deps = custom
                    .depends_on
                    .iter()
                    .enumerate()
                    .filter(|(_, d)| **d)
                    .fold(0, |acc, (axis, _)| acc | axis_dep(axis));
                self.push(Op::Custom(custom.clone()), deps)
            }
        }
    }

    /// Assigns cache slots and freezes the arena.
    pub fn finish(mut self) -> CompiledDensities {
        let n = self.nodes.len();
        let mut parent_count = vec![0u32; n];
        let mut cache = std::mem::take(&mut self.force_cache);

        for node in &self.nodes {
            for child in node.op.children() {
                parent_count[child as usize] += 1;
                // A 2D sub-graph below a 3D node is re-evaluated for every Y of a column
                if node.deps & DEP_Y != 0 && self.nodes[child as usize].deps & DEP_Y == 0 {
                    cache[child as usize] = true;
                }
            }
        }
        for root in &self.roots {
            parent_count[*root as usize] += 1;
        }

        let mut next_slot = 0;
        for (i, node) in self.nodes.iter_mut().enumerate() {
            let wanted = cache[i] || parent_count[i] > 1;
            if wanted && !node.op.is_trivial() && node.deps != 0 {
                node.cache_slot = Some(next_slot);
                next_slot += 1;
            }
        }

        CompiledDensities {
            seed: self.seed,
            nodes: self.nodes,
            num_slots: next_slot as usize,
            num_blob_memos: self.blob_nodes,
        }
    }
}

/// Maps each interval of length `step` onto itself with an S-curve: slow near the ends, fast in
/// the middle.
fn terrace(v: f32, step: f32, sharpness: f32) -> f32 {
    let scaled = v / step;
    let base = scaled.floor();
    let t = scaled - base;
    let (rise, rest) = (t.powf(sharpness), (1.0 - t).powf(sharpness));
    step * (base + rise / (rise + rest))
}

fn eval_unary(op: UnaryOp, v: f32) -> f32 {
    match op {
        UnaryOp::Neg => -v,
        UnaryOp::Abs => v.abs(),
        UnaryOp::Square => v * v,
        UnaryOp::Cube => v * v * v,
    }
}

fn eval_binary(op: BinaryOp, a: f32, b: f32) -> f32 {
    match op {
        BinaryOp::Add => a + b,
        BinaryOp::Sub => a - b,
        BinaryOp::Mul => a * b,
        BinaryOp::Min => a.min(b),
        BinaryOp::Max => a.max(b),
    }
}

/// The position a cached value belongs to, with the axes the node ignores zeroed.
#[derive(Copy, Clone, Default, PartialEq)]
struct CacheKey {
    block: [i64; 3],
    offset: [u32; 3],
}

#[derive(Copy, Clone)]
struct CacheEntry {
    key: CacheKey,
    value: f32,
    valid: bool,
}

/// Per-thread evaluation scratch space (node caches). Create one per generation task.
pub struct DensityCtx {
    entries: Vec<CacheEntry>,
    blob_memos: Vec<BlobMemo>,
}

/// Immutable, seed-bound density graphs of a world.
pub struct CompiledDensities {
    seed: u64,
    nodes: Vec<RtNode>,
    num_slots: usize,
    num_blob_memos: usize,
}

impl CompiledDensities {
    pub fn new_ctx(&self) -> DensityCtx {
        DensityCtx {
            entries: vec![
                CacheEntry {
                    key: CacheKey::default(),
                    value: 0.0,
                    valid: false,
                };
                self.num_slots
            ],
            blob_memos: vec![BlobMemo::default(); self.num_blob_memos],
        }
    }

    pub fn depends_on(&self, id: NodeId, axis: Axis) -> bool {
        self.nodes[id as usize].deps & axis_dep(axis as usize) != 0
    }

    #[cfg(test)]
    pub fn is_cached(&self, id: NodeId) -> bool {
        self.nodes[id as usize].cache_slot.is_some()
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    #[inline]
    pub fn eval(&self, id: NodeId, p: &SamplePos, ctx: &mut DensityCtx) -> f32 {
        let node = &self.nodes[id as usize];

        let Some(slot) = node.cache_slot else {
            return self.compute(&node.op, p, ctx);
        };

        let mut key = CacheKey::default();
        let (block, offset) = (p.block(), p.offset());
        for axis in 0..3 {
            if node.deps & axis_dep(axis) != 0 {
                key.block[axis] = block[axis];
                key.offset[axis] = offset[axis].to_bits();
            }
        }

        let entry = &ctx.entries[slot as usize];
        if entry.valid && entry.key == key {
            return entry.value;
        }

        let value = self.compute(&node.op, p, ctx);
        ctx.entries[slot as usize] = CacheEntry {
            key,
            value,
            valid: true,
        };
        value
    }

    fn compute(&self, op: &Op, p: &SamplePos, ctx: &mut DensityCtx) -> f32 {
        match op {
            Op::Constant(v) => *v,
            Op::Coord(axis) => p.coord(*axis),
            Op::YGradient {
                from_y,
                inv_range,
                from_value,
                delta,
            } => from_value + delta * ((p.coord(1) - from_y) * inv_range).clamp(0.0, 1.0),
            Op::Noise(fbm) => fbm.sample(p),
            Op::Cellular(cellular) => cellular.sample(p),
            Op::Blobs(blobs) => blobs.sample(p, &mut ctx.blob_memos[blobs.memo]),
            Op::Unary(op, a) => eval_unary(*op, self.eval(*a, p, ctx)),
            Op::Binary(op, a, b) => {
                let va = self.eval(*a, p, ctx);
                // Zero masks skip their (often expensive) other operand
                if *op == BinaryOp::Mul && va == 0.0 {
                    return 0.0;
                }
                eval_binary(*op, va, self.eval(*b, p, ctx))
            }
            Op::Clamp(a, min, max) => self.eval(*a, p, ctx).clamp(*min, *max),
            Op::Terrace(a, step, sharpness) => terrace(self.eval(*a, p, ctx), *step, *sharpness),
            Op::Lerp(t, a, b) => {
                let t = self.eval(*t, p, ctx).clamp(0.0, 1.0);
                if t == 0.0 {
                    self.eval(*a, p, ctx)
                } else if t == 1.0 {
                    self.eval(*b, p, ctx)
                } else {
                    let va = self.eval(*a, p, ctx);
                    va + (self.eval(*b, p, ctx) - va) * t
                }
            }
            Op::Affine(a, mul, add) => self.eval(*a, p, ctx) * mul + add,
            Op::Curve(a, curve) => curve.eval(self.eval(*a, p, ctx)),
            Op::Select {
                input,
                threshold,
                below,
                above,
            } => {
                if self.eval(*input, p, ctx) < *threshold {
                    self.eval(*below, p, ctx)
                } else {
                    self.eval(*above, p, ctx)
                }
            }
            Op::Transform { input, scale, shift } => {
                let (block, offset) = (p.block(), p.offset());
                let mut q_block = I64Vec3::zeros();
                let mut q_offset = Vec3::zeros();
                for axis in 0..3 {
                    let (b, o) = if scale[axis].is_one() {
                        (block[axis], offset[axis])
                    } else {
                        p.scaled_axis(axis, scale[axis])
                    };
                    q_block[axis] = b.wrapping_add(shift[axis].0);
                    q_offset[axis] = o + shift[axis].1;
                }
                self.eval(*input, &SamplePos::new(q_block, q_offset), ctx)
            }
            Op::Warp {
                input,
                offsets,
                strength,
            } => {
                let mut q = *p;
                for (axis, offset) in offsets.iter().enumerate() {
                    if let Some(offset) = offset {
                        q = q.translated_axis(axis, self.eval(*offset, p, ctx) * strength);
                    }
                }
                self.eval(*input, &q, ctx)
            }
            Op::YOverride(a, y) => self.eval(*a, &p.with_y(*y), ctx),
            Op::Custom(custom) => (custom.func)(self.seed, p),
        }
    }
}
