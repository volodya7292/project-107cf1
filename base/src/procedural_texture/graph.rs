//! Texture graphs: fields over a pixel grid, built from composable nodes.
//!
//! A [`Tex`] is a cheap handle to a node; reusing a handle shares the node (and its random stream).
//! Fields hold a value and a coverage per pixel: sparse sources such as [`scatter`] cover only the
//! pixels they draw and are 0 elsewhere, so they can be added to a base or laid over it.
//! Values are measured in palette tone steps around the middle tone.
//!
//! ```ignore
//! use base::procedural_texture::graph as t;
//! let grass = (t::clusters(3.0) * 2.2).round()
//!     + t::scatter(22.0, t::Stamp::pixels(&[(0, 0, 1.0, 1.0), (0, -1, 2.0, 0.5)]))
//!     + t::scatter(12.0, t::Stamp::pixel(-1.0));
//! ```

use common::types::HashMap;
use std::f32::consts::TAU;
use std::ops::{Add, Mul, Sub};
use std::sync::Arc;

/// A small shape drawn by [`scatter`].
#[derive(Clone, Debug)]
pub enum Stamp {
    /// Pixels `(dx, dy, value, chance)` relative to the stamp position; `chance` is the
    /// probability that the pixel is drawn.
    Pixels(Vec<(i32, i32, f32, f32)>),
    /// A straight line of `length.0..=length.1` pixels growing down or to the right.
    /// After its second pixel it may step sideways once per pixel with probability `jog`.
    Line {
        length: (u32, u32),
        vertical: bool,
        value: f32,
        jog: f32,
    },
}

impl Stamp {
    pub fn pixel(value: f32) -> Self {
        Stamp::Pixels(vec![(0, 0, value, 1.0)])
    }

    pub fn pixels(pixels: &[(i32, i32, f32, f32)]) -> Self {
        Stamp::Pixels(pixels.to_vec())
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub enum CellOutput {
    /// A random value per cell in `[-0.5, 0.5]`.
    Tone,
    /// Distance to the nearest cell border in pixels.
    BorderDistance,
}

#[derive(Debug)]
enum Node {
    // Sources covering every pixel
    Constant(f32),
    Clusters {
        size: f32,
        stretch: (f32, f32),
    },
    Noise {
        cells: (u32, u32),
        octaves: u32,
    },
    Grain,
    Bands {
        width: f32,
        vertical: bool,
        bend: f32,
    },
    Waves {
        count: u32,
        vertical: bool,
        wobble: f32,
    },
    Rings {
        count: f32,
        wobble: f32,
    },
    Ramp {
        vertical: bool,
    },
    Cells {
        layout: u32,
        cells: (u32, u32),
        output: CellOutput,
    },
    // Sparse sources
    Scatter {
        per_256: f32,
        stamp: Stamp,
    },
    Frame {
        width: u32,
    },
    Fringe {
        depth: (u32, u32),
    },
    Blades {
        count: u32,
        height: (u32, u32),
        spread: f32,
        lean: f32,
    },
    Disc {
        center: (f32, f32),
        radius: f32,
        petals: u32,
    },
    Leaves {
        count: u32,
        length: (f32, f32),
        slenderness: f32,
        spread: f32,
    },
    // Operators
    Add(Tex, Tex),
    Sub(Tex, Tex),
    Scale(Tex, f32),
    Min(Tex, Tex),
    Max(Tex, Tex),
    Round(Tex),
    Clamp(Tex, f32, f32),
    Over(Tex, Tex),
    Select {
        input: Tex,
        threshold: f32,
        below: Tex,
        above: Tex,
    },
    Below(Tex, f32),
    Above(Tex, f32),
    Shift(Tex, i32, i32),
    Warp {
        input: Tex,
        dx: Tex,
        dy: Tex,
        amount: f32,
    },
}

/// Handle to a node of a texture graph.
#[derive(Clone, Debug)]
pub struct Tex(Arc<Node>);

impl Tex {
    fn new(node: Node) -> Self {
        Self(Arc::new(node))
    }

    pub fn min(&self, other: impl Into<Tex>) -> Tex {
        Tex::new(Node::Min(self.clone(), other.into()))
    }

    pub fn max(&self, other: impl Into<Tex>) -> Tex {
        Tex::new(Node::Max(self.clone(), other.into()))
    }

    /// Rounds to whole tone steps.
    pub fn round(&self) -> Tex {
        Tex::new(Node::Round(self.clone()))
    }

    pub fn clamp(&self, min: f32, max: f32) -> Tex {
        Tex::new(Node::Clamp(self.clone(), min, max))
    }

    /// Replaces this field by `top` wherever `top` covers.
    pub fn over(&self, top: impl Into<Tex>) -> Tex {
        Tex::new(Node::Over(self.clone(), top.into()))
    }

    /// `below` where this field is less than `threshold`, `above` elsewhere.
    pub fn select(&self, threshold: f32, below: impl Into<Tex>, above: impl Into<Tex>) -> Tex {
        Tex::new(Node::Select {
            input: self.clone(),
            threshold,
            below: below.into(),
            above: above.into(),
        })
    }

    /// A mask covering the pixels where this field is less than `threshold`.
    pub fn below(&self, threshold: f32) -> Tex {
        Tex::new(Node::Below(self.clone(), threshold))
    }

    /// A mask covering the pixels where this field is at least `threshold`.
    pub fn above(&self, threshold: f32) -> Tex {
        Tex::new(Node::Above(self.clone(), threshold))
    }

    /// Moves the field by whole pixels, wrapping around.
    pub fn shift(&self, dx: i32, dy: i32) -> Tex {
        Tex::new(Node::Shift(self.clone(), dx, dy))
    }

    /// Samples the field at `(x + dx * amount, y + dy * amount)`, wrapping around.
    pub fn warp(&self, dx: impl Into<Tex>, dy: impl Into<Tex>, amount: f32) -> Tex {
        Tex::new(Node::Warp {
            input: self.clone(),
            dx: dx.into(),
            dy: dy.into(),
            amount,
        })
    }
}

impl From<f32> for Tex {
    fn from(v: f32) -> Self {
        constant(v)
    }
}

impl From<&Tex> for Tex {
    fn from(v: &Tex) -> Self {
        v.clone()
    }
}

macro_rules! impl_binary_op {
    ($trait: ident, $fn: ident, $node: ident) => {
        impl<R: Into<Tex>> $trait<R> for Tex {
            type Output = Tex;
            fn $fn(self, rhs: R) -> Tex {
                Tex::new(Node::$node(self, rhs.into()))
            }
        }
        impl<R: Into<Tex>> $trait<R> for &Tex {
            type Output = Tex;
            fn $fn(self, rhs: R) -> Tex {
                Tex::new(Node::$node(self.clone(), rhs.into()))
            }
        }
    };
}

impl_binary_op!(Add, add, Add);
impl_binary_op!(Sub, sub, Sub);

impl Mul<f32> for Tex {
    type Output = Tex;
    fn mul(self, rhs: f32) -> Tex {
        Tex::new(Node::Scale(self, rhs))
    }
}

impl Mul<f32> for &Tex {
    type Output = Tex;
    fn mul(self, rhs: f32) -> Tex {
        Tex::new(Node::Scale(self.clone(), rhs))
    }
}

// Builder functions
// --------------------------------------------------------------------------------------------------------

pub fn constant(value: f32) -> Tex {
    Tex::new(Node::Constant(value))
}

/// Small clustered variation in `[-0.5, 0.5]` with features about `size` pixels wide.
/// There are no larger structures, so the tiling stays invisible.
pub fn clusters(size: f32) -> Tex {
    clusters_stretched(size, (1.0, 1.0))
}

/// Like [`clusters`] with features `stretch` times as wide / tall.
pub fn clusters_stretched(size: f32, stretch: (f32, f32)) -> Tex {
    assert!(size > 0.0 && stretch.0 > 0.0 && stretch.1 > 0.0);
    Tex::new(Node::Clusters { size, stretch })
}

/// Smooth fractal noise in `[-0.5, 0.5]` with `cells` lattice cells per tile.
pub fn noise(cells: (u32, u32), octaves: u32) -> Tex {
    Tex::new(Node::Noise { cells, octaves })
}

/// Uncorrelated per-pixel noise in `[-0.5, 0.5]`.
pub fn grain() -> Tex {
    Tex::new(Node::Grain)
}

/// Bands `width` pixels wide with a random value in `[-0.5, 0.5]` each, bent by up to `bend` pixels.
pub fn bands(width: f32, vertical: bool, bend: f32) -> Tex {
    assert!(width >= 1.0);
    Tex::new(Node::Bands {
        width,
        vertical,
        bend,
    })
}

/// Sine waves in `[-0.5, 0.5]`; `wobble` shifts their phase by up to that many periods.
pub fn waves(count: u32, vertical: bool, wobble: f32) -> Tex {
    Tex::new(Node::Waves {
        count,
        vertical,
        wobble,
    })
}

/// Concentric rings in `[-0.5, 0.5]` around the middle of the tile. Not periodic.
pub fn rings(count: f32, wobble: f32) -> Tex {
    Tex::new(Node::Rings { count, wobble })
}

/// Linear ramp from -0.5 (top / left) to 0.5 (bottom / right). Not periodic.
pub fn ramp(vertical: bool) -> Tex {
    Tex::new(Node::Ramp { vertical })
}

/// Irregular cells (`cells` per tile on each axis). Nodes with the same `layout` number and cell
/// counts share their cells, so tones and borders of one layout line up.
pub fn cells(layout: u32, cells: (u32, u32), output: CellOutput) -> Tex {
    Tex::new(Node::Cells {
        layout,
        cells,
        output,
    })
}

/// Draws `per_256` stamps per 16x16 pixels at random positions. Sparse.
pub fn scatter(per_256: f32, stamp: Stamp) -> Tex {
    Tex::new(Node::Scatter { per_256, stamp })
}

/// The outermost `width` pixels of the tile, value 1. Sparse, not periodic.
pub fn frame(width: u32) -> Tex {
    Tex::new(Node::Frame { width })
}

/// An uneven strip hanging from the top edge, `depth.0..=depth.1` pixels deep, value 1. Sparse.
pub fn fringe(depth: (u32, u32)) -> Tex {
    Tex::new(Node::Fringe { depth })
}

/// Curved blades growing from the bottom edge, rooted within `spread` (fraction of the tile width)
/// around the middle and bending by up to `lean` pixels. Values run from -2 at the roots to 2 at
/// the tips. Sparse, not periodic.
pub fn blades(count: u32, height: (u32, u32), spread: f32, lean: f32) -> Tex {
    Tex::new(Node::Blades {
        count,
        height,
        spread,
        lean,
    })
}

/// A disc around `center` (tile fractions) with `radius` pixels; `petals > 0` scallops its rim.
/// Values run from -2 in the middle to 2 at the rim. Sparse, not periodic.
pub fn disc(center: (f32, f32), radius: f32, petals: u32) -> Tex {
    Tex::new(Node::Disc {
        center,
        radius,
        petals,
    })
}

/// A spray of `count` separate leaves radiating from the middle of the tile, denser towards the
/// middle and ragged at the rim; the corners of the tile stay empty. Leaves are round-ended,
/// `length` pixels long and `slenderness` times as wide (0.45: broad leaves, 0.2: needles). `spread` is the radius
/// of the spray as a fraction of half the tile. Each leaf has its own tone with a darker lower
/// half; later leaves lie over earlier ones. Sparse, not periodic.
pub fn leaves(count: u32, length: (f32, f32), slenderness: f32, spread: f32) -> Tex {
    assert!(length.0 > 0.0 && length.0 <= length.1 && slenderness > 0.0);
    Tex::new(Node::Leaves {
        count,
        length,
        slenderness,
        spread,
    })
}

// Evaluation
// --------------------------------------------------------------------------------------------------------

/// A node evaluated on an `n x n` grid, row-major.
pub(super) struct Field {
    pub value: Vec<f32>,
    pub coverage: Vec<f32>,
}

impl Field {
    fn full(n: usize, mut f: impl FnMut(usize, usize) -> f32) -> Self {
        let mut value = Vec::with_capacity(n * n);
        for y in 0..n {
            for x in 0..n {
                value.push(f(x, y));
            }
        }
        Self {
            value,
            coverage: vec![1.0; n * n],
        }
    }

    fn empty(n: usize) -> Self {
        Self {
            value: vec![0.0; n * n],
            coverage: vec![0.0; n * n],
        }
    }

    fn set_wrapped(&mut self, n: usize, x: i64, y: i64, value: f32) {
        let i = y.rem_euclid(n as i64) as usize * n + x.rem_euclid(n as i64) as usize;
        self.value[i] = value;
        self.coverage[i] = 1.0;
    }

    fn set_clipped(&mut self, n: usize, x: i64, y: i64, value: f32) {
        if (0..n as i64).contains(&x) && (0..n as i64).contains(&y) {
            self.set_wrapped(n, x, y, value);
        }
    }

    /// Stretches the values to exactly `[-0.5, 0.5]`.
    fn normalized(mut self) -> Self {
        let (min, max) = self
            .value
            .iter()
            .fold((f32::MAX, f32::MIN), |(lo, hi), v| (lo.min(*v), hi.max(*v)));
        let range = (max - min).max(1e-6);
        for v in &mut self.value {
            *v = (*v - min) / range - 0.5;
        }
        self
    }

    fn zip(a: &Field, b: &Field, f: impl Fn(f32, f32) -> f32) -> Field {
        Field {
            value: a.value.iter().zip(&b.value).map(|(x, y)| f(*x, *y)).collect(),
            coverage: a
                .coverage
                .iter()
                .zip(&b.coverage)
                .map(|(x, y)| x.max(*y))
                .collect(),
        }
    }

    fn map(&self, f: impl Fn(f32) -> f32) -> Field {
        Field {
            value: self.value.iter().map(|v| f(*v)).collect(),
            coverage: self.coverage.clone(),
        }
    }
}

pub(crate) fn mix(seed: u64, value: u64) -> u64 {
    let mut z = seed ^ value.wrapping_mul(0x9e3779b97f4a7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

fn unit(h: u64) -> f32 {
    (h >> 40) as f32 / (1u64 << 24) as f32
}

fn hash01(seed: u64, x: i64, y: i64) -> f32 {
    unit(mix(mix(seed, x as u64), y as u64))
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        mix(self.0, 0x51ed)
    }

    fn unit(&mut self) -> f32 {
        unit(self.next())
    }

    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.unit()
    }

    fn int(&mut self, lo: u32, hi: u32) -> u32 {
        lo + (self.next() % (hi.max(lo) - lo + 1) as u64) as u32
    }
}

/// Value noise with a period of `(cx, cy)` cells over the unit square, in `[0, 1]`.
fn value_noise(u: f32, v: f32, cx: u32, cy: u32, seed: u64) -> f32 {
    let (px, py) = (u * cx as f32, v * cy as f32);
    let (x0, y0) = (px.floor() as i64, py.floor() as i64);
    let (fx, fy) = (px - x0 as f32, py - y0 as f32);
    let (sx, sy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
    let at = |dx: i64, dy: i64| {
        hash01(
            seed,
            (x0 + dx).rem_euclid(cx as i64),
            (y0 + dy).rem_euclid(cy as i64),
        )
    };

    let top = at(0, 0) + (at(1, 0) - at(0, 0)) * sx;
    let bottom = at(0, 1) + (at(1, 1) - at(0, 1)) * sx;
    top + (bottom - top) * sy
}

fn fractal_noise(u: f32, v: f32, cells: (u32, u32), octaves: u32, seed: u64) -> f32 {
    let (mut total, mut norm, mut amplitude) = (0.0, 0.0, 1.0);
    for octave in 0..octaves.max(1) {
        let scale = 1 << octave;
        total += amplitude * value_noise(u, v, cells.0 * scale, cells.1 * scale, mix(seed, octave as u64));
        norm += amplitude;
        amplitude *= 0.5;
    }
    total / norm
}

fn cell_field(n: usize, cells: (u32, u32), output: CellOutput, seed: u64) -> Field {
    let (cx, cy) = (cells.0.max(1) as i64, cells.1.max(1) as i64);
    let (sx, sy) = (n as f32 / cx as f32, n as f32 / cy as f32);

    Field::full(n, |x, y| {
        let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
        let (gx0, gy0) = ((px / sx).floor() as i64, (py / sy).floor() as i64);
        // Nearest and second nearest feature points, in pixels: (distance², x, y, id)
        let mut best = [(f32::MAX, 0.0, 0.0, 0u64); 2];

        for dy in -1..=1 {
            for dx in -1..=1 {
                let (gx, gy) = (gx0 + dx, gy0 + dy);
                let (wx, wy) = (gx.rem_euclid(cx), gy.rem_euclid(cy));
                let fx = (gx as f32 + 0.15 + 0.7 * hash01(seed, wx, wy)) * sx;
                let fy = (gy as f32 + 0.15 + 0.7 * hash01(mix(seed, 1), wx, wy)) * sy;
                let entry = (
                    (fx - px).powi(2) + (fy - py).powi(2),
                    fx,
                    fy,
                    (wy * cx + wx) as u64,
                );
                if entry.0 < best[0].0 {
                    best[1] = best[0];
                    best[0] = entry;
                } else if entry.0 < best[1].0 {
                    best[1] = entry;
                }
            }
        }

        match output {
            CellOutput::Tone => unit(mix(mix(seed, 3), best[0].3)) - 0.5,
            CellOutput::BorderDistance => {
                let between = ((best[1].1 - best[0].1).powi(2) + (best[1].2 - best[0].2).powi(2)).sqrt();
                (best[1].0 - best[0].0) / (2.0 * between.max(1e-3))
            }
        }
    })
}

/// Evaluates the nodes of one texture. Shared nodes are evaluated once.
pub(super) struct Evaluator {
    n: usize,
    seed: u64,
    sources: u64,
    memo: HashMap<*const Node, Arc<Field>>,
}

impl Evaluator {
    pub fn new(resolution: u32, seed: u64) -> Self {
        Self {
            n: resolution as usize,
            seed,
            sources: 0,
            memo: HashMap::default(),
        }
    }

    pub fn eval(&mut self, tex: &Tex) -> Arc<Field> {
        let key = Arc::as_ptr(&tex.0);
        if let Some(field) = self.memo.get(&key) {
            return Arc::clone(field);
        }
        let field = Arc::new(self.compute(&tex.0));
        self.memo.insert(key, Arc::clone(&field));
        field
    }

    /// Random stream of the next source node, in evaluation order.
    fn next_seed(&mut self) -> u64 {
        self.sources += 1;
        mix(self.seed, self.sources)
    }

    fn compute(&mut self, node: &Node) -> Field {
        let n = self.n;
        let nf = n as f32;
        let uv = |x: usize, y: usize| ((x as f32 + 0.5) / nf, (y as f32 + 0.5) / nf);

        match node {
            Node::Constant(v) => Field::full(n, |_, _| *v),
            Node::Clusters { size, stretch } => {
                let seed = self.next_seed();
                let cells = |stretch: f32| ((nf / (size * stretch)).round() as u32).max(2);
                let (cx, cy) = (cells(stretch.0), cells(stretch.1));
                Field::full(n, |x, y| {
                    let (u, v) = uv(x, y);
                    value_noise(u, v, cx, cy, seed)
                })
                .normalized()
            }
            Node::Noise { cells, octaves } => {
                let seed = self.next_seed();
                Field::full(n, |x, y| {
                    let (u, v) = uv(x, y);
                    fractal_noise(u, v, *cells, *octaves, seed)
                })
                .normalized()
            }
            Node::Grain => {
                let seed = self.next_seed();
                Field::full(n, |x, y| hash01(seed, x as i64, y as i64) - 0.5)
            }
            Node::Bands {
                width,
                vertical,
                bend,
            } => {
                let seed = self.next_seed();
                let count = ((nf / width).round() as i64).max(1);
                Field::full(n, |x, y| {
                    let (along, across) = if *vertical { (y, x) } else { (x, y) };
                    let offset =
                        ((value_noise(along as f32 / nf, 0.0, 4, 1, seed) - 0.5) * 2.0 * bend).round();
                    let band = ((across as f32 + offset).rem_euclid(nf) / nf * count as f32) as i64;
                    hash01(mix(seed, 7), band.rem_euclid(count), 0) - 0.5
                })
            }
            Node::Waves {
                count,
                vertical,
                wobble,
            } => {
                let seed = self.next_seed();
                Field::full(n, |x, y| {
                    let (u, v) = uv(x, y);
                    let across = if *vertical { u } else { v };
                    let phase = (fractal_noise(u, v, (3, 3), 1, seed) - 0.5) * 2.0 * wobble;
                    0.5 * ((across * *count as f32 + phase) * TAU).sin()
                })
            }
            Node::Rings { count, wobble } => {
                let seed = self.next_seed();
                Field::full(n, |x, y| {
                    let (u, v) = uv(x, y);
                    let distance = ((u - 0.5).powi(2) + (v - 0.5).powi(2)).sqrt() * 2.0;
                    let phase = (fractal_noise(u, v, (3, 3), 1, seed) - 0.5) * 2.0 * wobble;
                    0.5 * ((distance * count + phase) * TAU).cos()
                })
            }
            Node::Ramp { vertical } => Field::full(n, |x, y| {
                let (u, v) = uv(x, y);
                (if *vertical { v } else { u }) - 0.5
            }),
            Node::Cells {
                layout,
                cells,
                output,
            } => {
                let seed = mix(mix(self.seed, 0xce11), *layout as u64);
                cell_field(n, *cells, *output, seed)
            }
            Node::Scatter { per_256, stamp } => {
                let mut rng = Rng(self.next_seed());
                let mut field = Field::empty(n);
                let count = (per_256 * (n * n) as f32 / 256.0).round() as u32;
                for _ in 0..count {
                    let (x, y) = (rng.int(0, n as u32 - 1) as i64, rng.int(0, n as u32 - 1) as i64);
                    match stamp {
                        Stamp::Pixels(pixels) => {
                            for (dx, dy, value, chance) in pixels {
                                if rng.unit() < *chance {
                                    field.set_wrapped(n, x + *dx as i64, y + *dy as i64, *value);
                                }
                            }
                        }
                        Stamp::Line {
                            length,
                            vertical,
                            value,
                            jog,
                        } => {
                            let mut side = 0;
                            for i in 0..rng.int(length.0, length.1) as i64 {
                                if i > 1 && rng.unit() < *jog {
                                    side += 1;
                                }
                                let (px, py) = if *vertical {
                                    (x + side, y + i)
                                } else {
                                    (x + i, y + side)
                                };
                                field.set_wrapped(n, px, py, *value);
                            }
                        }
                    }
                }
                field
            }
            Node::Frame { width } => {
                let mut field = Field::empty(n);
                let w = (*width as usize).min(n);
                for y in 0..n {
                    for x in 0..n {
                        if x < w || y < w || x >= n - w || y >= n - w {
                            field.set_wrapped(n, x as i64, y as i64, 1.0);
                        }
                    }
                }
                field
            }
            Node::Fringe { depth } => {
                let seed = self.next_seed();
                let mut field = Field::empty(n);
                for x in 0..n {
                    let smooth = value_noise(x as f32 / nf, 0.0, (n as u32 / 4).max(1), 1, seed);
                    let jitter = hash01(mix(seed, 9), x as i64, 0);
                    let t = (smooth * 0.65 + jitter * 0.35).clamp(0.0, 1.0);
                    let d = depth.0 + ((depth.1.max(depth.0) - depth.0) as f32 * t).round() as u32;
                    for y in 0..(d as usize).min(n) {
                        field.set_wrapped(n, x as i64, y as i64, 1.0);
                    }
                }
                field
            }
            Node::Blades {
                count,
                height,
                spread,
                lean,
            } => {
                let mut rng = Rng(self.next_seed());
                let mut field = Field::empty(n);
                for _ in 0..*count {
                    let root = nf * 0.5 + rng.range(-0.5, 0.5) * spread * nf;
                    let h = rng.int(height.0, height.1) as i64;
                    let bend = rng.range(-*lean, *lean);
                    let tone = rng.range(-0.6, 0.6);
                    for i in 0..h {
                        let t = i as f32 / h.max(1) as f32;
                        let x = (root + bend * t * t).floor() as i64;
                        let y = n as i64 - 1 - i;
                        let value = (-2.0 + 4.0 * t + tone).round();
                        field.set_clipped(n, x, y, value);
                        // Thicker near the root
                        if t < 0.35 {
                            field.set_clipped(n, x + 1, y, value - 1.0);
                        }
                    }
                }
                field
            }
            Node::Disc {
                center,
                radius,
                petals,
            } => {
                let mut field = Field::empty(n);
                let (cx, cy) = (center.0 * nf, center.1 * nf);
                for y in 0..n {
                    for x in 0..n {
                        let (ox, oy) = (x as f32 + 0.5 - cx, y as f32 + 0.5 - cy);
                        let distance = (ox * ox + oy * oy).sqrt();
                        let rim = if *petals > 0 {
                            radius * (0.62 + 0.38 * (oy.atan2(ox) * *petals as f32).cos().abs())
                        } else {
                            *radius
                        };
                        if distance <= rim {
                            let value = (-2.0 + 4.0 * distance / radius.max(1e-3)).round();
                            field.set_wrapped(n, x as i64, y as i64, value);
                        }
                    }
                }
                field
            }
            Node::Leaves {
                count,
                length,
                slenderness,
                spread,
            } => {
                let mut rng = Rng(self.next_seed());
                let mut field = Field::empty(n);
                for _ in 0..*count {
                    // The exponent crowds the leaves towards the middle
                    let distance = rng.unit().powf(0.75) * spread * nf * 0.5;
                    let direction = rng.range(0.0, TAU);
                    let (cx, cy) = (
                        nf * 0.5 + distance * direction.cos(),
                        nf * 0.5 + distance * direction.sin(),
                    );
                    // Leaves point outwards, give or take
                    let angle = direction + rng.range(-0.9, 0.9);
                    let half_length = rng.range(length.0, length.1) * 0.5;
                    let half_width = (half_length * slenderness).max(0.6);
                    let tone = rng.range(-1.4, 1.4).round();

                    let reach = half_length.ceil() as i64 + 1;
                    for dy in -reach..=reach {
                        for dx in -reach..=reach {
                            let (x, y) = (cx.floor() as i64 + dx, cy.floor() as i64 + dy);
                            let (ox, oy) = (x as f32 + 0.5 - cx, y as f32 + 0.5 - cy);
                            let along = (ox * angle.cos() + oy * angle.sin()) / half_length;
                            let across = -ox * angle.sin() + oy * angle.cos();
                            // Elliptic: round at both ends instead of pointed
                            if along.abs() > 1.0 || across.abs() > half_width * (1.0 - along * along).sqrt() {
                                continue;
                            }
                            let shade = if across > half_width * 0.15 { -1.0 } else { 0.0 };
                            field.set_clipped(n, x, y, tone + shade);
                        }
                    }
                }
                field
            }
            Node::Add(a, b) => {
                let (a, b) = (self.eval(a), self.eval(b));
                Field::zip(&a, &b, |x, y| x + y)
            }
            Node::Sub(a, b) => {
                let (a, b) = (self.eval(a), self.eval(b));
                Field::zip(&a, &b, |x, y| x - y)
            }
            Node::Min(a, b) => {
                let (a, b) = (self.eval(a), self.eval(b));
                Field::zip(&a, &b, f32::min)
            }
            Node::Max(a, b) => {
                let (a, b) = (self.eval(a), self.eval(b));
                Field::zip(&a, &b, f32::max)
            }
            Node::Scale(a, k) => self.eval(a).map(|v| v * k),
            Node::Round(a) => self.eval(a).map(f32::round),
            Node::Clamp(a, min, max) => self.eval(a).map(|v| v.clamp(*min, *max)),
            Node::Over(base, top) => {
                let (base, top) = (self.eval(base), self.eval(top));
                let mut field = Field::zip(&base, &top, |x, _| x);
                for i in 0..n * n {
                    if top.coverage[i] > 0.5 {
                        field.value[i] = top.value[i];
                    }
                }
                field
            }
            Node::Select {
                input,
                threshold,
                below,
                above,
            } => {
                let (input, below, above) = (self.eval(input), self.eval(below), self.eval(above));
                let mut field = Field::empty(n);
                for i in 0..n * n {
                    let chosen = if input.value[i] < *threshold {
                        &below
                    } else {
                        &above
                    };
                    field.value[i] = chosen.value[i];
                    field.coverage[i] = chosen.coverage[i];
                }
                field
            }
            Node::Below(a, threshold) => {
                let a = self.eval(a);
                Field {
                    value: vec![1.0; n * n],
                    coverage: a.value.iter().map(|v| (*v < *threshold) as u8 as f32).collect(),
                }
            }
            Node::Above(a, threshold) => {
                let a = self.eval(a);
                Field {
                    value: vec![1.0; n * n],
                    coverage: a.value.iter().map(|v| (*v >= *threshold) as u8 as f32).collect(),
                }
            }
            Node::Shift(a, dx, dy) => {
                let a = self.eval(a);
                self.resample(&a, |_| (*dx as f32, *dy as f32))
            }
            Node::Warp {
                input,
                dx,
                dy,
                amount,
            } => {
                let (input, dx, dy) = (self.eval(input), self.eval(dx), self.eval(dy));
                self.resample(&input, |i| (-dx.value[i] * amount, -dy.value[i] * amount))
            }
        }
    }

    /// Moves each pixel of `source` by `offset(index)` pixels, wrapping around.
    fn resample(&self, source: &Field, offset: impl Fn(usize) -> (f32, f32)) -> Field {
        let n = self.n as i64;
        let mut field = Field::empty(self.n);
        for y in 0..n {
            for x in 0..n {
                let i = (y * n + x) as usize;
                let (dx, dy) = offset(i);
                let sx = (x - dx.round() as i64).rem_euclid(n);
                let sy = (y - dy.round() as i64).rem_euclid(n);
                let src = (sy * n + sx) as usize;
                field.value[i] = source.value[src];
                field.coverage[i] = source.coverage[src];
            }
        }
        field
    }
}
