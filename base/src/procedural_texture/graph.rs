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
use std::f32::consts::{PI, TAU};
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

#[derive(Copy, Clone, Debug, PartialEq)]
pub enum LumpOutput {
    /// Shaded tone steps: 1 highlight, 0 body, -1 shadow side, plus the lump's own offset of one
    /// step at most; -1 in the gaps and at most -2 in the crevice below and left of a lump's
    /// neighbour.
    Tone,
    /// A random value per lump in `[-0.5, 0.5]`, -1 in the gaps.
    Id,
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
    Ripples {
        count: u32,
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
    Lumps {
        layout: u32,
        grid: u32,
        size: (f32, f32),
        output: LumpOutput,
    },
    Stones {
        layout: u32,
        count: u32,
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
    Frond {
        count: u32,
        length: (f32, f32),
        slenderness: f32,
        spread: f32,
        width: f32,
        splay: f32,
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

/// Ripples in `[-0.5, 0.5]`: patches of sine waves, `count` per tile, running in three directions
/// a third of a turn apart; which direction shows changes across the tile, so no direction
/// dominates. `wobble` shifts their phase by up to that many periods.
pub fn ripples(count: u32, wobble: f32) -> Tex {
    assert!(count >= 2);
    Tex::new(Node::Ripples { count, wobble })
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

/// Rounded, slightly irregular lumps lit from the top left, one per cell of a `grid` x `grid`
/// raster at a random spot in it, so they spread evenly and the tiling shows no clusters or
/// holes. Lumps are `size.0..=size.1` pixels wide, a little flatter than wide, and lie over each
/// other in random order. Nodes with the same `layout`, grid and size share their lumps. Covers
/// only the lumps, so small ones work as a sparse layer (nuggets, pebbles).
pub fn lumps(layout: u32, grid: u32, size: (f32, f32), output: LumpOutput) -> Tex {
    assert!(grid >= 1 && size.0 > 0.0 && size.0 <= size.1);
    Tex::new(Node::Lumps {
        layout,
        grid,
        size,
        output,
    })
}

/// Cobblestones, `count` x `count` per tile in staggered rows, packed without gaps. Each stone is
/// a rounded square, turned by up to 40 degrees and of its own height, so joints run in changing
/// directions, and bent by noise. A bevel is lit from the top left. Tone steps: -4 in the
/// joints, 1..3 on the lit rim and -3 on the shadowed rim, 0..2 on the inner rim against -2, and
/// -1..1 on the face; each stone is one of three brightnesses. Nodes with the same `layout` and
/// count share their stones.
pub fn stones(layout: u32, count: u32) -> Tex {
    assert!(count >= 1);
    Tex::new(Node::Stones { layout, count })
}

/// Draws `per_256` stamps per 16x16 pixels, spread evenly: each at a random spot in its own cell
/// of a raster, so there are no clusters or empty stretches that would show the tiling. Sparse.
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
/// middle and ragged at the rim. The rim wanders, so a foliage quad does not read as a square
/// tile; leaves still reach the corners often enough that neighbouring quads overlap. Leaves are
/// round-ended, `length` pixels long and `slenderness` times as wide (0.45: broad leaves, 0.2: needles).
/// `spread` is the half-extent of the spray as a fraction of half the tile; no leaf pixel lies past
/// it. Each leaf has its own tone, lit from the top left: a light edge on that side, a dark one on
/// the other; later leaves lie over earlier ones. Sparse, not periodic.
pub fn leaves(count: u32, length: (f32, f32), slenderness: f32, spread: f32) -> Tex {
    assert!(length.0 > 0.0 && length.0 <= length.1 && slenderness > 0.0);
    Tex::new(Node::Leaves {
        count,
        length,
        slenderness,
        spread,
    })
}

/// A hanging frond: `count` elliptic leaves along a central rib from the top towards the tip.
/// Each leaf starts at the rib and angles down and sideways by `splay` radians; towards the tip
/// leaves get shorter. `spread` is half the frond length as a fraction of half the tile, and
/// `width` scales its horizontal extent relative to its length. Sparse, not periodic.
pub fn frond(count: u32, length: (f32, f32), slenderness: f32, spread: f32, width: f32, splay: f32) -> Tex {
    assert!(length.0 > 0.0 && length.0 <= length.1 && slenderness > 0.0 && width > 0.0 && splay >= 0.0);
    Tex::new(Node::Frond {
        count,
        length,
        slenderness,
        spread,
        width,
        splay,
    })
}

/// Leaves of a [`frond`] at its tip are this much shorter than those at its root.
const FROND_TAPER: f32 = 0.58;

/// Draws an elliptic leaf around `center` pointing along `angle`, lit from the top left.
fn draw_leaf(
    field: &mut Field,
    n: usize,
    (cx, cy): (f32, f32),
    angle: f32,
    (half_length, half_width): (f32, f32),
    tone: f32,
) {
    let reach = half_length.ceil() as i64 + 1;
    let (ca, sa) = (angle.cos(), angle.sin());
    for dy in -reach..=reach {
        for dx in -reach..=reach {
            let (x, y) = (cx.floor() as i64 + dx, cy.floor() as i64 + dy);
            let (ox, oy) = (x as f32 + 0.5 - cx, y as f32 + 0.5 - cy);
            let along = (ox * ca + oy * sa) / half_length;
            let across = -ox * sa + oy * ca;
            if along.abs() > 1.0 || across.abs() > half_width * (1.0 - along * along).sqrt() {
                continue;
            }
            let (nu, nv) = (along * 0.4, across / half_width);
            let (nx, ny) = (nu * ca - nv * sa, nu * sa + nv * ca);
            let lit = -(nx + ny) * std::f32::consts::FRAC_1_SQRT_2;
            let shade = if lit > 0.5 {
                1.0
            } else if lit < -0.25 {
                -1.0
            } else {
                0.0
            };
            field.set_clipped(n, x, y, tone + shade);
        }
    }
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

/// A hash as a number in `[0, 1)`.
pub(super) fn unit(h: u64) -> f32 {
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

/// See [`stones`].
fn stone_field(n: usize, count: u32, seed: u64) -> Field {
    // Lengths are given for 32 pixels per tile
    let (nf, px) = (n as f32, n as f32 / 32.0);
    let mut rng = Rng(seed);
    let cell = nf / count as f32;
    let mut stones = Vec::with_capacity((count * count) as usize);
    for j in 0..count {
        for i in 0..count {
            // Every other row is shifted, so joints do not line up into a grid
            let x = (i as f32 + 0.8 * rng.unit() + 0.45 * (j % 2) as f32) * cell;
            let y = (j as f32 + 0.75 * rng.unit()) * cell;
            let brightness = rng.int(0, 2) as f32;
            let turn = rng.range(-1.0, 1.0) * 40f32.to_radians();
            // A little flatter than wide, each stone by its own amount
            let flat = 1.16 * rng.range(0.8, 1.2);
            stones.push((x, y, brightness, turn.sin_cos(), flat));
        }
    }

    // Two periodic noises each, fine and coarse, bend the outlines; a finer one breaks up the
    // straight stretches that are left
    const COARSE: f32 = 0.38;
    let gain = 1.0 / COARSE.hypot(1.0 - COARSE);
    let (bend_x, bend_y, wobble_x, wobble_y) = (mix(seed, 1), mix(seed, 2), mix(seed, 3), mix(seed, 4));
    let wobble = |u: f32, v: f32, seed: u64| (value_noise(u, v, 8, 8, seed) * 2.0 - 1.0) * px;
    let bend = |u: f32, v: f32, fine: u32, coarse: u32, seed: u64| {
        let fine = value_noise(u, v, fine, fine, seed) * 2.0 - 1.0;
        let coarse = value_noise(u, v, coarse, coarse, mix(seed, 1)) * 2.0 - 1.0;
        gain * ((1.0 - COARSE) * fine + COARSE * coarse)
    };
    // Shortest offset around the tile
    let wrap = |d: f32| (d + nf * 0.5).rem_euclid(nf) - nf * 0.5;

    Field::full(n, |x, y| {
        let (u, v) = (x as f32 / nf, y as f32 / nf);
        let sx = x as f32 + bend(u, v, 5, 2, bend_x) * 1.8 * px + wobble(u, v, wobble_x);
        let sy = y as f32 + bend(u, v, 10, 4, bend_y) * 1.25 * px + wobble(u, v, wobble_y);
        // Nearest stone: (distance, brightness, offset from its middle); distance to the next one
        let (mut first, mut next) = ((f32::MAX, 0.0, 0.0, 0.0), f32::MAX);
        for &(cx, cy, brightness, (sin, cos), flat) in &stones {
            let (dx, dy) = (wrap(sx - cx), wrap(sy - cy));
            // Between a square and a circle, in the stone's own turn
            let (a, b) = ((dx * cos + dy * sin).abs(), (dy * cos - dx * sin).abs() * flat);
            let d = a.max(b) * 0.58 + a.hypot(b) * 0.42;
            if d < first.0 {
                next = first.0;
                first = (d, brightness, dx, dy);
            } else if d < next {
                next = d;
            }
        }

        let (_, brightness, dx, dy) = first;
        let rim = (next - first.0) / px;
        let lit = dy + dx * 0.5 < 0.0;
        let step = if rim < 0.65 {
            0.0
        } else if rim < 1.6 {
            if lit { 5.0 + brightness } else { 1.0 }
        } else if rim < 2.6 {
            if lit { 4.0 + brightness } else { 2.0 }
        } else {
            3.0 + brightness
        };
        step - 4.0
    })
}

/// See [`lumps`].
fn lump_field(n: usize, grid: u32, size: (f32, f32), output: LumpOutput, seed: u64) -> Field {
    const NO_LUMP: usize = usize::MAX;
    let light = {
        let (x, y, z) = (-1.0f32, -1.0f32, 1.3f32);
        let len = (x * x + y * y + z * z).sqrt();
        (x / len, y / len, z / len)
    };
    let mut rng = Rng(seed);
    let cell = n as f32 / grid as f32;

    // Random drawing order, so no direction of overlap repeats
    let count = (grid * grid) as usize;
    let mut order: Vec<usize> = (0..count).collect();
    for i in (1..count).rev() {
        order.swap(i, rng.int(0, i as u32) as usize);
    }

    let mut owner = vec![NO_LUMP; n * n];
    let mut shade = vec![-1.0f32; n * n];
    let mut ids = vec![0.0f32; count];
    for (lump, c) in order.into_iter().enumerate() {
        let (gx, gy) = ((c as u32 % grid) as f32, (c as u32 / grid) as f32);
        let (cx, cy) = ((gx + rng.unit()) * cell, (gy + rng.unit()) * cell);
        let radius = rng.range(size.0, size.1) * 0.5;
        let (rx, ry) = (radius * rng.range(1.0, 1.3), radius * rng.range(0.75, 0.95));
        let (phase_2, phase_3) = (rng.range(0.0, TAU), rng.range(0.0, TAU));
        let wobble = rng.range(0.05, 0.2);
        // Most lumps keep the middle tone, a few lie a step lower or higher; more would stand out
        // as landmarks that show the tiling
        let offset = [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0][rng.int(0, 7) as usize];
        ids[lump] = rng.unit() - 0.5;

        let reach = (rx * 1.3).ceil() as i64 + 2;
        for dy in -reach..=reach {
            for dx in -reach..=reach {
                let (x, y) = (cx.floor() as i64 + dx, cy.floor() as i64 + dy);
                let (ox, oy) = (x as f32 + 0.5 - cx, y as f32 + 0.5 - cy);
                let angle = oy.atan2(ox);
                let edge =
                    1.0 + wobble * ((2.0 * angle + phase_2).sin() + 0.6 * (3.0 * angle + phase_3).sin());
                let (u, v) = (ox / rx / edge, oy / ry / edge);
                let d2 = u * u + v * v;
                if d2 > 1.0 {
                    continue;
                }
                // Normal of a dome over the lump
                let (nx, ny, nz) = (u, v, (1.0 - d2).sqrt() * 1.6);
                let len = (nx * nx + ny * ny + nz * nz).sqrt();
                let lit = (nx * light.0 + ny * light.1 + nz * light.2) / len;
                let step = if lit > 0.86 {
                    1.0
                } else if lit > 0.45 {
                    0.0
                } else {
                    -1.0
                };
                let i = y.rem_euclid(n as i64) as usize * n + x.rem_euclid(n as i64) as usize;
                owner[i] = lump;
                shade[i] = step + offset;
            }
        }
    }

    let mut field = Field::full(n, |x, y| {
        let i = y * n + x;
        let above = owner[(y + n - 1) % n * n + x];
        let left = owner[y * n + (x + n - 1) % n];
        match output {
            LumpOutput::Id if owner[i] == NO_LUMP => -1.0,
            LumpOutput::Id => ids[owner[i]],
            LumpOutput::Tone => {
                // A neighbouring lump above or to the left casts a crevice
                let crevice = (above != NO_LUMP && above != owner[i])
                    || (left != NO_LUMP && left != owner[i] && above != owner[i]);
                if crevice {
                    (shade[i] - 1.0).min(-2.0)
                } else {
                    shade[i]
                }
            }
        }
    });
    for (coverage, owner) in field.coverage.iter_mut().zip(&owner) {
        *coverage = (*owner != NO_LUMP) as u8 as f32;
    }
    field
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
            Node::Ripples { count, wobble } => {
                let seed = self.next_seed();
                let first = Rng(seed).range(0.0, PI);
                // Whole wave numbers on both axes keep the waves periodic
                let trains = [0.0, 1.0, 2.0].map(|i| {
                    let (sin, cos) = (first + i * PI / 3.0).sin_cos();
                    ((cos * *count as f32).round(), (sin * *count as f32).round())
                });
                Field::full(n, |x, y| {
                    let (u, v) = uv(x, y);
                    let phase = (fractal_noise(u, v, (3, 3), 1, seed) - 0.5) * 2.0 * wobble;
                    // Each direction holds a patch where its own noise is highest
                    let weights =
                        [0u64, 1, 2].map(|i| (value_noise(u, v, 4, 4, mix(seed, 10 + i)) * 40.0).exp());
                    let total: f32 = weights.iter().sum();
                    let wave: f32 = trains
                        .iter()
                        .zip(weights)
                        .map(|(&(kx, ky), w)| w * ((kx * u + ky * v + phase) * TAU).sin())
                        .sum();
                    0.5 * wave / total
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
            Node::Lumps {
                layout,
                grid,
                size,
                output,
            } => {
                let seed = mix(mix(self.seed, 0x1a3b), *layout as u64);
                lump_field(n, *grid, *size, *output, seed)
            }
            Node::Stones { layout, count } => {
                let seed = mix(mix(self.seed, 0x5701), *layout as u64);
                stone_field(n, *count, seed)
            }
            Node::Scatter { per_256, stamp } => {
                let mut rng = Rng(self.next_seed());
                let mut field = Field::empty(n);
                let count = (per_256 * (n * n) as f32 / 256.0).round() as u32;
                // Raster with at least `count` cells; the stamps take random ones of them
                let side = (count as f32).sqrt().ceil().max(1.0) as u32;
                let mut cells: Vec<u32> = (0..side * side).collect();
                for i in (1..cells.len()).rev() {
                    cells.swap(i, rng.int(0, i as u32) as usize);
                }
                let cell = n as f32 / side as f32;
                for &c in cells.iter().take(count as usize) {
                    let (gx, gy) = ((c % side) as f32, (c / side) as f32);
                    let (x, y) = (
                        ((gx + rng.unit()) * cell).floor() as i64,
                        ((gy + rng.unit()) * cell).floor() as i64,
                    );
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
                let outline = self.next_seed();
                let mut field = Field::empty(n);
                for _ in 0..*count {
                    let half_length = rng.range(length.0, length.1) * 0.5;
                    let half_width = (half_length * slenderness).max(0.6);
                    // Leaves fill the quad, including the corners, so neighbouring sprays overlap.
                    let limit = (spread * nf * 0.5 - 2.0).max(0.0);
                    let sx = rng.range(-1.0, 1.0);
                    let sy = rng.range(-1.0, 1.0);
                    let crowd = 0.62 + 0.38 * rng.unit();
                    let (cx, cy) = (nf * 0.5 + sx * crowd * limit, nf * 0.5 + sy * crowd * limit);
                    let direction = if sx == 0.0 && sy == 0.0 {
                        rng.range(0.0, TAU)
                    } else {
                        sy.atan2(sx)
                    };
                    // Leaves point outwards, give or take
                    let angle = direction + rng.range(-0.9, 0.9);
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
                            let half = spread * nf * 0.5;
                            let px = x as f32 + 0.5 - nf * 0.5;
                            let py = y as f32 + 0.5 - nf * 0.5;
                            if px.abs() > half || py.abs() > half {
                                continue;
                            }
                            // A shallow ragged rim, so the spray is not a hard square, while the
                            // quad stays covered enough for neighbouring sprays to overlap.
                            let rim = value_noise(px / nf + 0.5, py / nf + 0.5, 6, 6, outline);
                            let bite = 0.6 + 2.2 * rim;
                            if px.abs().max(py.abs()) > half - bite && hash01(outline, x, y) > 0.45 {
                                continue;
                            }
                            // Lit from the top left like a slightly curved blade: normal across
                            // the leaf, turned into the tile
                            let (nu, nv) = (along * 0.4, across / half_width);
                            let (nx, ny) = (
                                nu * angle.cos() - nv * angle.sin(),
                                nu * angle.sin() + nv * angle.cos(),
                            );
                            let lit = -(nx + ny) * std::f32::consts::FRAC_1_SQRT_2;
                            let shade = if lit > 0.5 {
                                1.0
                            } else if lit < -0.25 {
                                -1.0
                            } else {
                                0.0
                            };
                            field.set_clipped(n, x, y, tone + shade);
                        }
                    }
                }
                field
            }
            Node::Frond {
                count,
                length,
                slenderness,
                spread,
                width,
                splay,
            } => {
                let mut rng = Rng(self.next_seed());
                let mut field = Field::empty(n);
                let (reach_x, reach_y) = (spread * width * nf * 0.5, spread * nf * 0.5);
                for i in 0..*count {
                    // From the root down, so leaves nearer the tip lie over those above them
                    let place = (i as f32 + rng.unit()) / *count as f32;
                    let taper = 1.0 - FROND_TAPER * place * place;
                    let side = if rng.next() & 1 == 0 { 1.0 } else { -1.0 };
                    let splay = (splay + rng.range(-0.18, 0.18)).max(0.0);
                    let (dx, dy) = (side * splay.sin(), splay.cos());
                    // Exact ellipse support along X and Y so no leaf pixel ever exceeds the frond box
                    let extent_x = dx.abs() + dx.hypot(dy * slenderness);
                    let extent_y = dy.hypot(dx * slenderness);
                    let max_half_x = (reach_x - 1.0).max(0.0) / extent_x.max(1e-3);
                    let max_half_y = (reach_y - 1.0).max(0.0) / extent_y.max(1e-3);
                    let half_length = (rng.range(length.0, length.1) * taper * 0.5)
                        .min(max_half_x)
                        .min(max_half_y);
                    if half_length < 1.0 {
                        continue;
                    }
                    let top_y = nf * 0.5 - reach_y + 1.0 + (extent_y - dy).max(0.0) * half_length;
                    let bottom_y = nf * 0.5 + reach_y - 1.0 - (dy + extent_y) * half_length;
                    let root_y = top_y + place * (bottom_y - top_y).max(0.0);
                    let (cx, cy) = (nf * 0.5 + dx * half_length, root_y + dy * half_length);
                    let half_width = (half_length * slenderness).max(0.65);
                    let tone = rng.range(-1.4, 1.4).round();
                    draw_leaf(
                        &mut field,
                        n,
                        (cx, cy),
                        dy.atan2(dx),
                        (half_length, half_width),
                        tone,
                    );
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
