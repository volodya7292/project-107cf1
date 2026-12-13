//! Sample positions: world positions split into a global integer part and a local `f32` part.

use common::glm::{I64Vec3, Vec3};

/// A world position that stays exact at any distance from the origin: the integer `block` is
/// global, the `offset` inside it is local and always in `[0, 1)`.
///
/// Graph math only sees local `f32` values. Global coordinates enter it as differences of
/// integers or, for scaled lattices like noise, through a fixed-point [`Scale`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SamplePos {
    block: I64Vec3,
    offset: Vec3,
}

impl SamplePos {
    /// `block + offset`; the offset may be any value `f32` holds precisely.
    pub fn new(block: I64Vec3, offset: Vec3) -> Self {
        let mut pos = Self::at_block(block);
        for axis in 0..3 {
            (pos.block[axis], pos.offset[axis]) = split(block[axis], offset[axis]);
        }
        pos
    }

    /// The minimum corner of a block.
    pub fn at_block(block: I64Vec3) -> Self {
        Self {
            block,
            offset: Vec3::zeros(),
        }
    }

    pub fn block(&self) -> I64Vec3 {
        self.block
    }

    /// Position inside [`Self::block`], in `[0, 1)` per axis.
    pub fn offset(&self) -> Vec3 {
        self.offset
    }

    /// The coordinate along `axis` as a value. Exact only near the origin, so meant for Y.
    pub fn coord(&self, axis: usize) -> f32 {
        self.block[axis] as f32 + self.offset[axis]
    }

    pub fn translated_axis(&self, axis: usize, delta: f32) -> Self {
        let mut pos = *self;
        (pos.block[axis], pos.offset[axis]) = split(self.block[axis], self.offset[axis] + delta);
        pos
    }

    pub fn translated(&self, delta: Vec3) -> Self {
        Self::new(self.block, self.offset + delta)
    }

    pub fn with_y(&self, y: f32) -> Self {
        let mut pos = *self;
        (pos.block.y, pos.offset.y) = split(0, y);
        pos
    }

    /// The coordinate along `axis` times `scale`, split into integer and fraction.
    #[inline]
    pub(crate) fn scaled_axis(&self, axis: usize, scale: Scale) -> (i64, f32) {
        fixed_split(
            scale.mul_int(self.block[axis] as i128),
            scale.mul_local(self.offset[axis]),
        )
    }
}

/// A scale factor for global coordinates, in 64.64 fixed point: scaling a block coordinate is
/// exact integer math, however far it is from the origin. Offsets inside a block, which are
/// small, are scaled with the `f32` approximation.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct Scale {
    fixed: i128,
    approx: f32,
}

impl Scale {
    /// Setup only: converts a parameter, not a position.
    pub fn new(value: f64) -> Self {
        assert!(value.is_finite() && value.abs() < (1u64 << 62) as f64);
        Self {
            fixed: (value * 2f64.powi(64)).round() as i128,
            approx: value as f32,
        }
    }

    pub fn is_one(&self) -> bool {
        self.fixed == 1 << 64
    }

    /// `v * self` in fixed point. Wraps after 2^63 units, far beyond any world.
    #[inline]
    pub fn mul_int(&self, v: i128) -> i128 {
        v.wrapping_mul(self.fixed)
    }

    #[inline]
    pub fn mul_local(&self, v: f32) -> f32 {
        v * self.approx
    }
}

/// `int + frac` with the fraction moved into `[0, 1)`.
#[inline]
pub(crate) fn split(int: i64, frac: f32) -> (i64, f32) {
    let whole = frac.floor();
    let rest = frac - whole;
    // Rounds up to 1 for tiny negative fractions
    if rest >= 1.0 {
        (int.wrapping_add(whole as i64 + 1), 0.0)
    } else {
        (int.wrapping_add(whole as i64), rest)
    }
}

/// A 64.64 fixed-point value plus a small local part, split into integer and fraction.
#[inline]
pub(crate) fn fixed_split(fixed: i128, local: f32) -> (i64, f32) {
    // The arithmetic shift floors; the low bits are the fraction in [0, 1)
    let whole = (fixed >> 64) as i64;
    let frac = ((fixed as u64) >> 40) as f32 * (1.0 / (1u32 << 24) as f32);
    split(whole, frac + local)
}
