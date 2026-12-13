//! Density graphs: scalar fields over world space, built from composable nodes.
//!
//! Values and parameters are `f32`. Positions are [`SamplePos`]: a global integer block plus a
//! local offset, so graphs keep their precision at any distance from the origin.
//!
//! A [`Density`] is a cheap handle (`Arc`) to a node; reusing a handle in several places shares the
//! node, which the compiler deduplicates and caches. Positive values mean "solid" for terrain graphs.
//!
//! ```ignore
//! use base::overworld::worldgen::density as d;
//! let hills = d::fbm2d("hills", 1.0 / 200.0, 4) * 24.0;
//! let terrain = d::height_field(hills + 64.0, 16.0) + d::fbm3d("overhangs", 1.0 / 40.0, 2) * 0.3;
//! ```

pub(super) mod compiled;
pub(super) mod simplex;

use super::hash;
use super::pos::SamplePos;
use common::glm::Vec3;
use std::fmt;
use std::ops::{Add, Div, Mul, Neg, Sub};
use std::sync::Arc;

/// Identifies a random stream. Two noise nodes with the same salt and parameters produce the same field.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Salt(pub u64);

impl From<&str> for Salt {
    fn from(s: &str) -> Self {
        Salt(hash::fnv1a(s))
    }
}

impl From<u64> for Salt {
    fn from(v: u64) -> Self {
        Salt(v)
    }
}

impl From<u32> for Salt {
    fn from(v: u32) -> Self {
        Salt(v as u64)
    }
}

impl From<i32> for Salt {
    fn from(v: i32) -> Self {
        Salt(v as u64)
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Axis {
    X = 0,
    Y = 1,
    Z = 2,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum NoiseDims {
    /// Samples the XZ plane, independent of Y.
    D2,
    D3,
}

/// Fractal (fBm) simplex noise. Output is normalized to roughly `[-1, 1]`.
#[derive(Clone, Debug)]
pub struct NoiseDef {
    pub dims: NoiseDims,
    pub salt: Salt,
    pub frequency: f32,
    pub octaves: u32,
    pub lacunarity: f32,
    pub persistence: f32,
}

impl NoiseDef {
    pub fn simplex2d(salt: impl Into<Salt>, frequency: f32) -> Self {
        Self {
            dims: NoiseDims::D2,
            salt: salt.into(),
            frequency,
            octaves: 1,
            lacunarity: 2.0,
            persistence: 0.5,
        }
    }

    pub fn simplex3d(salt: impl Into<Salt>, frequency: f32) -> Self {
        Self {
            dims: NoiseDims::D3,
            ..Self::simplex2d(salt, frequency)
        }
    }

    pub fn octaves(mut self, octaves: u32) -> Self {
        assert!(octaves >= 1, "noise needs at least one octave");
        self.octaves = octaves;
        self
    }

    pub fn lacunarity(mut self, lacunarity: f32) -> Self {
        self.lacunarity = lacunarity;
        self
    }

    pub fn persistence(mut self, persistence: f32) -> Self {
        self.persistence = persistence;
        self
    }
}

impl From<NoiseDef> for Density {
    fn from(def: NoiseDef) -> Self {
        Density::new(Node::Noise(def))
    }
}

/// What a cellular (Worley) noise node returns.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CellReturn {
    /// Distance to the nearest feature point, in cell units (`~[0, 1]`).
    Distance,
    /// `F2 - F1`: zero on cell borders, useful for ridges, cracks and rivers (`~[0, 1]`).
    BorderDistance,
    /// A random constant per cell in `[-1, 1]`.
    CellValue,
}

#[derive(Clone, Debug)]
pub struct CellularDef {
    pub salt: Salt,
    pub frequency: f32,
    /// Feature point jitter inside its cell, `[0, 1]`.
    pub jitter: f32,
    pub output: CellReturn,
}

/// Scattered 3D blobs (ore pockets). At most one blob per grid cell, centered inside its cell.
#[derive(Clone, Debug)]
pub struct BlobsDef {
    pub salt: Salt,
    /// Size of the grid cells in blocks.
    pub spacing: f32,
    /// Blob radius range in blocks; the maximum must not exceed half the spacing.
    pub radius: (f32, f32),
    /// Probability that a grid cell contains a blob.
    pub chance: f32,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum UnaryOp {
    Neg,
    Abs,
    Square,
    Cube,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Min,
    Max,
}

/// A 1D transfer function defined by control points, clamped outside the first/last point.
#[derive(Clone, Debug)]
pub struct Curve {
    xs: Vec<f32>,
    ys: Vec<f32>,
    /// Hermite tangents for smooth curves, empty for linear ones.
    tangents: Vec<f32>,
}

impl Curve {
    /// Piecewise linear curve through `points` (sorted by x).
    pub fn linear(points: &[(f32, f32)]) -> Self {
        Self::validate(points);
        Self {
            xs: points.iter().map(|p| p.0).collect(),
            ys: points.iter().map(|p| p.1).collect(),
            tangents: vec![],
        }
    }

    /// Monotone cubic (Fritsch-Carlson) curve through `points` (sorted by x). Never overshoots.
    pub fn smooth(points: &[(f32, f32)]) -> Self {
        Self::validate(points);
        let n = points.len();
        let xs: Vec<f32> = points.iter().map(|p| p.0).collect();
        let ys: Vec<f32> = points.iter().map(|p| p.1).collect();

        if n < 2 {
            return Self {
                xs,
                ys,
                tangents: vec![0.0; n],
            };
        }

        let secants: Vec<f32> = (0..n - 1)
            .map(|i| (ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i]))
            .collect();
        let mut tangents = vec![0.0; n];
        tangents[0] = secants[0];
        tangents[n - 1] = secants[n - 2];
        for i in 1..n - 1 {
            tangents[i] = if secants[i - 1] * secants[i] <= 0.0 {
                0.0
            } else {
                (secants[i - 1] + secants[i]) * 0.5
            };
        }
        for i in 0..n - 1 {
            if secants[i] == 0.0 {
                tangents[i] = 0.0;
                tangents[i + 1] = 0.0;
                continue;
            }
            let a = tangents[i] / secants[i];
            let b = tangents[i + 1] / secants[i];
            let s = a * a + b * b;
            if s > 9.0 {
                let t = 3.0 / s.sqrt();
                tangents[i] = t * a * secants[i];
                tangents[i + 1] = t * b * secants[i];
            }
        }

        Self { xs, ys, tangents }
    }

    fn validate(points: &[(f32, f32)]) {
        assert!(!points.is_empty(), "curve needs at least one point");
        assert!(
            points.windows(2).all(|w| w[0].0 < w[1].0),
            "curve points must be strictly increasing in x"
        );
    }

    pub fn eval(&self, x: f32) -> f32 {
        let n = self.xs.len();
        if x <= self.xs[0] {
            return self.ys[0];
        }
        if x >= self.xs[n - 1] {
            return self.ys[n - 1];
        }
        // Index of the segment containing x
        let i = self.xs.partition_point(|&v| v <= x) - 1;
        let (x0, x1) = (self.xs[i], self.xs[i + 1]);
        let (y0, y1) = (self.ys[i], self.ys[i + 1]);
        let h = x1 - x0;
        let t = (x - x0) / h;

        if self.tangents.is_empty() {
            return y0 + (y1 - y0) * t;
        }

        let t2 = t * t;
        let t3 = t2 * t;
        let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
        let h10 = t3 - 2.0 * t2 + t;
        let h01 = -2.0 * t3 + 3.0 * t2;
        let h11 = t3 - t2;
        h00 * y0 + h10 * h * self.tangents[i] + h01 * y1 + h11 * h * self.tangents[i + 1]
    }
}

pub type CustomFn = dyn Fn(u64, &SamplePos) -> f32 + Send + Sync;

/// User-defined node: `f(world_seed, position)`. Must be deterministic.
#[derive(Clone)]
pub struct CustomDensity {
    pub(super) func: Arc<CustomFn>,
    pub(super) depends_on: [bool; 3],
}

impl fmt::Debug for CustomDensity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CustomDensity")
            .field("depends_on", &self.depends_on)
            .finish_non_exhaustive()
    }
}

#[derive(Debug)]
pub(super) enum Node {
    Constant(f32),
    Coord(Axis),
    YGradient {
        from_y: f32,
        to_y: f32,
        from_value: f32,
        to_value: f32,
    },
    Noise(NoiseDef),
    Cellular(CellularDef),
    Blobs(BlobsDef),
    Unary(UnaryOp, Density),
    Binary(BinaryOp, Density, Density),
    Clamp {
        input: Density,
        min: f32,
        max: f32,
    },
    Terrace {
        input: Density,
        step: f32,
        sharpness: f32,
    },
    Lerp {
        t: Density,
        a: Density,
        b: Density,
    },
    Remap {
        input: Density,
        from: (f32, f32),
        to: (f32, f32),
    },
    Curve {
        input: Density,
        curve: Arc<Curve>,
    },
    Select {
        input: Density,
        threshold: f32,
        below: Density,
        above: Density,
    },
    Transform {
        input: Density,
        scale: Vec3,
        offset: Vec3,
    },
    Warp {
        input: Density,
        offsets: [Option<Density>; 3],
        strength: f32,
    },
    YOverride {
        input: Density,
        y: f32,
    },
    Cache(Density),
    Custom(CustomDensity),
}

/// Handle to a node of a density graph.
#[derive(Clone, Debug)]
pub struct Density(pub(super) Arc<Node>);

impl Density {
    fn new(node: Node) -> Self {
        Self(Arc::new(node))
    }

    pub fn abs(&self) -> Density {
        Density::new(Node::Unary(UnaryOp::Abs, self.clone()))
    }

    pub fn square(&self) -> Density {
        Density::new(Node::Unary(UnaryOp::Square, self.clone()))
    }

    pub fn cube(&self) -> Density {
        Density::new(Node::Unary(UnaryOp::Cube, self.clone()))
    }

    pub fn min(&self, other: impl Into<Density>) -> Density {
        Density::new(Node::Binary(BinaryOp::Min, self.clone(), other.into()))
    }

    pub fn max(&self, other: impl Into<Density>) -> Density {
        Density::new(Node::Binary(BinaryOp::Max, self.clone(), other.into()))
    }

    /// Bends the values into steps of height `step`: flat ledges at the multiples of `step` with
    /// steep rises between them. `sharpness` 1 leaves the input unchanged, larger values make the
    /// ledges flatter and the rises steeper. Useful for rock bands on a height.
    pub fn terrace(&self, step: f32, sharpness: f32) -> Density {
        assert!(step > 0.0 && sharpness >= 1.0);
        Density::new(Node::Terrace {
            input: self.clone(),
            step,
            sharpness,
        })
    }

    pub fn clamp(&self, min: f32, max: f32) -> Density {
        assert!(min <= max);
        Density::new(Node::Clamp {
            input: self.clone(),
            min,
            max,
        })
    }

    /// Linearly maps `[from_min, from_max]` to `[to_min, to_max]` without clamping.
    pub fn remap(&self, from_min: f32, from_max: f32, to_min: f32, to_max: f32) -> Density {
        assert!(from_min != from_max, "remap source range must not be empty");
        Density::new(Node::Remap {
            input: self.clone(),
            from: (from_min, from_max),
            to: (to_min, to_max),
        })
    }

    /// `1 - |x|`: turns zero-crossings of a noise into sharp ridges.
    pub fn ridge(&self) -> Density {
        1.0 - self.abs()
    }

    pub fn curve(&self, curve: Curve) -> Density {
        Density::new(Node::Curve {
            input: self.clone(),
            curve: Arc::new(curve),
        })
    }

    /// Shortcut for a [`Curve::linear`] mapping.
    pub fn curve_linear(&self, points: &[(f32, f32)]) -> Density {
        self.curve(Curve::linear(points))
    }

    /// Shortcut for a [`Curve::smooth`] mapping.
    pub fn curve_smooth(&self, points: &[(f32, f32)]) -> Density {
        self.curve(Curve::smooth(points))
    }

    /// Returns `below` where `self < threshold`, `above` otherwise.
    pub fn select(&self, threshold: f32, below: impl Into<Density>, above: impl Into<Density>) -> Density {
        Density::new(Node::Select {
            input: self.clone(),
            threshold,
            below: below.into(),
            above: above.into(),
        })
    }

    /// Samples the input at `pos * scale`. Use e.g. `(1, 2, 1)` to squash 3D noise vertically.
    pub fn scale_domain(&self, scale: Vec3) -> Density {
        Density::new(Node::Transform {
            input: self.clone(),
            scale,
            offset: Vec3::zeros(),
        })
    }

    /// Samples the input at `pos + offset`.
    pub fn shift_domain(&self, offset: Vec3) -> Density {
        Density::new(Node::Transform {
            input: self.clone(),
            scale: Vec3::from_element(1.0),
            offset,
        })
    }

    /// Domain warp in the XZ plane: samples the input at `pos + (dx, 0, dz) * strength`.
    pub fn warp_xz(&self, dx: impl Into<Density>, dz: impl Into<Density>, strength: f32) -> Density {
        Density::new(Node::Warp {
            input: self.clone(),
            offsets: [Some(dx.into()), None, Some(dz.into())],
            strength,
        })
    }

    /// Full 3D domain warp: samples the input at `pos + (dx, dy, dz) * strength`.
    pub fn warp(
        &self,
        dx: impl Into<Density>,
        dy: impl Into<Density>,
        dz: impl Into<Density>,
        strength: f32,
    ) -> Density {
        Density::new(Node::Warp {
            input: self.clone(),
            offsets: [Some(dx.into()), Some(dy.into()), Some(dz.into())],
            strength,
        })
    }

    /// Evaluates the input at a fixed Y, making the result 2D.
    pub fn at_y(&self, y: f32) -> Density {
        Density::new(Node::YOverride {
            input: self.clone(),
            y,
        })
    }

    /// Memoizes the last evaluated position. Shared and 2D sub-graphs are cached automatically,
    /// so this is only needed for hand-tuning.
    pub fn cache(&self) -> Density {
        Density::new(Node::Cache(self.clone()))
    }
}

impl From<f32> for Density {
    fn from(v: f32) -> Self {
        constant(v)
    }
}

impl From<&Density> for Density {
    fn from(v: &Density) -> Self {
        v.clone()
    }
}

macro_rules! impl_binary_op {
    ($trait: ident, $fn: ident, $op: expr) => {
        impl<R: Into<Density>> $trait<R> for Density {
            type Output = Density;
            fn $fn(self, rhs: R) -> Density {
                Density::new(Node::Binary($op, self, rhs.into()))
            }
        }
        impl<R: Into<Density>> $trait<R> for &Density {
            type Output = Density;
            fn $fn(self, rhs: R) -> Density {
                Density::new(Node::Binary($op, self.clone(), rhs.into()))
            }
        }
        impl $trait<Density> for f32 {
            type Output = Density;
            fn $fn(self, rhs: Density) -> Density {
                Density::new(Node::Binary($op, constant(self), rhs))
            }
        }
        impl $trait<&Density> for f32 {
            type Output = Density;
            fn $fn(self, rhs: &Density) -> Density {
                Density::new(Node::Binary($op, constant(self), rhs.clone()))
            }
        }
    };
}

impl_binary_op!(Add, add, BinaryOp::Add);
impl_binary_op!(Sub, sub, BinaryOp::Sub);
impl_binary_op!(Mul, mul, BinaryOp::Mul);

impl Div<f32> for Density {
    type Output = Density;
    fn div(self, rhs: f32) -> Density {
        self * (1.0 / rhs)
    }
}

impl Div<f32> for &Density {
    type Output = Density;
    fn div(self, rhs: f32) -> Density {
        self.clone() * (1.0 / rhs)
    }
}

impl Neg for Density {
    type Output = Density;
    fn neg(self) -> Density {
        Density::new(Node::Unary(UnaryOp::Neg, self))
    }
}

impl Neg for &Density {
    type Output = Density;
    fn neg(self) -> Density {
        Density::new(Node::Unary(UnaryOp::Neg, self.clone()))
    }
}

// Builder functions
// --------------------------------------------------------------------------------------------------------

pub fn constant(value: f32) -> Density {
    Density::new(Node::Constant(value))
}

pub fn x() -> Density {
    Density::new(Node::Coord(Axis::X))
}

pub fn y() -> Density {
    Density::new(Node::Coord(Axis::Y))
}

pub fn z() -> Density {
    Density::new(Node::Coord(Axis::Z))
}

/// Linear gradient along Y, clamped outside `[from_y, to_y]`.
pub fn y_gradient(from_y: f32, to_y: f32, from_value: f32, to_value: f32) -> Density {
    assert!(from_y != to_y, "y_gradient range must not be empty");
    Density::new(Node::YGradient {
        from_y,
        to_y,
        from_value,
        to_value,
    })
}

pub fn noise(def: NoiseDef) -> Density {
    def.into()
}

/// Single-octave 2D simplex noise in `[-1, 1]`.
pub fn simplex2d(salt: impl Into<Salt>, frequency: f32) -> Density {
    NoiseDef::simplex2d(salt, frequency).into()
}

/// Single-octave 3D simplex noise in `[-1, 1]`.
pub fn simplex3d(salt: impl Into<Salt>, frequency: f32) -> Density {
    NoiseDef::simplex3d(salt, frequency).into()
}

/// 2D fractal simplex noise (persistence 0.5, lacunarity 2).
pub fn fbm2d(salt: impl Into<Salt>, frequency: f32, octaves: u32) -> Density {
    NoiseDef::simplex2d(salt, frequency).octaves(octaves).into()
}

/// 3D fractal simplex noise (persistence 0.5, lacunarity 2).
pub fn fbm3d(salt: impl Into<Salt>, frequency: f32, octaves: u32) -> Density {
    NoiseDef::simplex3d(salt, frequency).octaves(octaves).into()
}

/// 2D cellular (Worley) noise.
pub fn cellular2d(salt: impl Into<Salt>, frequency: f32, output: CellReturn) -> Density {
    Density::new(Node::Cellular(CellularDef {
        salt: salt.into(),
        frequency,
        jitter: 1.0,
        output,
    }))
}

/// Scattered 3D blobs: positive inside a blob (up to 1 at its center), negative outside.
/// Blob surfaces are slightly ragged per block. To fill pockets with a block, a
/// [`Deposit`](super::deposit::Deposit) is much cheaper than a material condition on this field.
pub fn blobs3d(salt: impl Into<Salt>, spacing: f32, radius: (f32, f32), chance: f32) -> Density {
    super::deposit::PocketGrid {
        seed: 0,
        spacing,
        radius,
        chance,
    }
    .validate();
    Density::new(Node::Blobs(BlobsDef {
        salt: salt.into(),
        spacing,
        radius,
        chance,
    }))
}

/// `a + (b - a) * clamp(t, 0, 1)`
pub fn lerp(t: impl Into<Density>, a: impl Into<Density>, b: impl Into<Density>) -> Density {
    Density::new(Node::Lerp {
        t: t.into(),
        a: a.into(),
        b: b.into(),
    })
}

/// Turns a surface height (in blocks) into a terrain density: `(height - y) / falloff`.
/// The result is `> 0` below the surface and reaches `±1` at `falloff` blocks from it.
pub fn height_field(height: impl Into<Density>, falloff: f32) -> Density {
    assert!(falloff > 0.0);
    (height.into() - y()) / falloff
}

/// Escape hatch for nodes not expressible with the built-in ones.
/// `depends_on` lists the axes `f` reads; it drives automatic caching, so it must be correct.
pub fn custom(depends_on: &[Axis], f: impl Fn(u64, &SamplePos) -> f32 + Send + Sync + 'static) -> Density {
    let mut deps = [false; 3];
    for axis in depends_on {
        deps[*axis as usize] = true;
    }
    Density::new(Node::Custom(CustomDensity {
        func: Arc::new(f),
        depends_on: deps,
    }))
}
