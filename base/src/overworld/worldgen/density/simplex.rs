//! Gradient noise in `f32` on integer lattices.
//!
//! Lattice points are hashed from their full 64-bit coordinates, so the noise has no period, and
//! positions arrive split ([`SamplePos`]), so it keeps its precision at any distance from the origin.
//!
//! - 2D: simplex (triangular) lattice, kernel radius² 2/3 (the shape of OpenSimplex2S).
//! - 3D: body-centered cubic lattice (two interleaved cubic grids), kernel radius² 3/4, seen
//!   through a reflection about the plane normal to (1, 1, 1) so cardinal slices show no grid.

use crate::overworld::worldgen::pos::{SamplePos, Scale, fixed_split};
use std::sync::OnceLock;

/// `(sqrt(3) - 1) / 2`
const SKEW_2D: f64 = 0.366_025_403_784_438_6;
/// `(3 - sqrt(3)) / 6`
const UNSKEW_2D: f32 = 0.211_324_87;
const RADIUS2_2D: f32 = 2.0 / 3.0;
const RADIUS2_3D: f32 = 0.75;
/// Scale the outputs to roughly `[-1, 1]`. Matched to the spread of the SuperSimplex noise the
/// presets were tuned with (standard deviation 0.42 in 2D, 0.34 in 3D).
const NORM_2D: f32 = 18.49;
const NORM_3D: f32 = 11.23;

/// Lattice points (relative to the skewed cell of a position) that can be within the kernel radius.
const CANDIDATES_2D: [(i64, i64); 8] = [(0, 0), (1, 0), (0, 1), (1, 1), (-1, 0), (0, -1), (2, 1), (1, 2)];

const GRADIENT_BITS: u32 = 6;
const GRADIENTS: usize = 1 << GRADIENT_BITS;

const PRIME_X: u64 = 0x5205_402b_9270_c86f;
const PRIME_Y: u64 = 0x598c_d327_0038_17b5;
const PRIME_Z: u64 = 0x5bcc_226e_9fa0_bacb;
const HASH_MUL: u64 = 0x53a3_f72d_eec5_46f5;
/// Separates the gradients of the second cubic grid of the 3D lattice from the first one.
const SECOND_GRID: u64 = 0x2f1e_9d3c_b7a5_4c61;

type Gradients2 = [[f32; 2]; GRADIENTS];
type Gradients3 = [[f32; 3]; GRADIENTS];

/// Maps world positions onto the noise lattices for one frequency.
#[derive(Copy, Clone, Debug)]
pub(super) struct Lattice {
    frequency: Scale,
    skew_2d: Scale,
    two_thirds: Scale,
}

impl Lattice {
    pub fn new(frequency: f32) -> Self {
        let f = frequency as f64;
        Self {
            frequency: Scale::new(f),
            skew_2d: Scale::new(f * SKEW_2D),
            two_thirds: Scale::new(f * 2.0 / 3.0),
        }
    }
}

/// Unit gradients: evenly spaced directions, so the noise has no preferred orientation.
#[derive(Copy, Clone)]
pub(super) struct Gradients {
    d2: &'static Gradients2,
    d3: &'static Gradients3,
}

impl Gradients {
    pub fn get() -> Self {
        static D2: OnceLock<Gradients2> = OnceLock::new();
        static D3: OnceLock<Gradients3> = OnceLock::new();

        let d2 = D2.get_or_init(|| {
            std::array::from_fn(|i| {
                // Half a step off the axes
                let angle = (i as f64 + 0.5) / GRADIENTS as f64 * std::f64::consts::TAU;
                [angle.cos() as f32, angle.sin() as f32]
            })
        });
        // Fibonacci sphere
        let d3 = D3.get_or_init(|| {
            let golden_angle = std::f64::consts::PI * (3.0 - 5f64.sqrt());
            std::array::from_fn(|i| {
                let y = 1.0 - (i as f64 + 0.5) / GRADIENTS as f64 * 2.0;
                let r = (1.0 - y * y).sqrt();
                let angle = golden_angle * i as f64;
                [(angle.cos() * r) as f32, y as f32, (angle.sin() * r) as f32]
            })
        });
        Self { d2, d3 }
    }

    /// Noise over the XZ plane, roughly in `[-1, 1]`.
    pub fn noise2(&self, seed: u64, pos: &SamplePos, lattice: &Lattice) -> f32 {
        let (block, offset) = (pos.block(), pos.offset());
        let f = lattice.frequency;

        // Skew into lattice space: `v + (x + z) * SKEW`, all scaled by the frequency
        let skew = lattice.skew_2d.mul_int(block.x as i128 + block.z as i128);
        let local_skew = lattice.skew_2d.mul_local(offset.x + offset.z);
        let (cx, fx) = fixed_split(
            f.mul_int(block.x as i128).wrapping_add(skew),
            f.mul_local(offset.x) + local_skew,
        );
        let (cz, fz) = fixed_split(
            f.mul_int(block.z as i128).wrapping_add(skew),
            f.mul_local(offset.z) + local_skew,
        );

        let mut value = 0.0;
        for (dx, dz) in CANDIDATES_2D {
            let (sx, sz) = (fx - dx as f32, fz - dz as f32);
            let unskew = (sx + sz) * UNSKEW_2D;
            let (px, pz) = (sx - unskew, sz - unskew);
            let a = RADIUS2_2D - px * px - pz * pz;
            if a > 0.0 {
                let g = self.d2[gradient_index(seed, cx.wrapping_add(dx), cz.wrapping_add(dz), 0)];
                let a2 = a * a;
                value += a2 * a2 * (g[0] * px + g[1] * pz);
            }
        }
        value * NORM_2D
    }

    /// Noise in 3D, roughly in `[-1, 1]`.
    pub fn noise3(&self, seed: u64, pos: &SamplePos, lattice: &Lattice) -> f32 {
        let (block, offset) = (pos.block(), pos.offset());
        let f = lattice.frequency;

        // Reflect: `r - v` with `r = 2/3 (x + y + z)`, all scaled by the frequency
        let r = lattice
            .two_thirds
            .mul_int(block.x as i128 + block.y as i128 + block.z as i128);
        let local_r = lattice.two_thirds.mul_local(offset.x + offset.y + offset.z);
        let mut cell = [0i64; 3];
        let mut frac = [0f32; 3];
        for axis in 0..3 {
            (cell[axis], frac[axis]) = fixed_split(
                r.wrapping_sub(f.mul_int(block[axis] as i128)),
                local_r - f.mul_local(offset[axis]),
            );
        }

        // The first grid sits on integer points: only the corners of the cell are within reach.
        let first = frac.map(|f| [f, f - 1.0]);
        // The second one sits on half-integer points: per axis, the two nearest ones are.
        let lower = frac.map(|f| if f < 0.5 { -1i64 } else { 0 });
        let second: [[f32; 2]; 3] = std::array::from_fn(|axis| {
            let d = frac[axis] - lower[axis] as f32 - 0.5;
            [d, d - 1.0]
        });
        let second_cell = std::array::from_fn(|axis| cell[axis].wrapping_add(lower[axis]));

        let value = self.cell_corners(seed, cell, &first)
            + self.cell_corners(seed ^ SECOND_GRID, second_cell, &second);
        value * NORM_3D
    }

    /// Contributions of the corners of one cubic cell. `deltas[axis]` holds the position minus the
    /// lower and the upper corner along that axis.
    #[inline]
    fn cell_corners(&self, seed: u64, cell: [i64; 3], deltas: &[[f32; 2]; 3]) -> f32 {
        let squares = deltas.map(|d| [d[0] * d[0], d[1] * d[1]]);
        let mut value = 0.0;
        for i in 0..2 {
            for j in 0..2 {
                let xy = squares[0][i] + squares[1][j];
                if xy >= RADIUS2_3D {
                    continue;
                }
                for k in 0..2 {
                    let a = RADIUS2_3D - xy - squares[2][k];
                    if a <= 0.0 {
                        continue;
                    }
                    let g = self.d3[gradient_index(
                        seed,
                        cell[0].wrapping_add(i as i64),
                        cell[1].wrapping_add(j as i64),
                        cell[2].wrapping_add(k as i64),
                    )];
                    let a2 = a * a;
                    value += a2 * a2 * (g[0] * deltas[0][i] + g[1] * deltas[1][j] + g[2] * deltas[2][k]);
                }
            }
        }
        value
    }
}

/// Hashes a lattice point from its full coordinates: no table, so no repetition.
#[inline]
fn gradient_index(seed: u64, x: i64, y: i64, z: i64) -> usize {
    let h = (seed
        ^ (x as u64).wrapping_mul(PRIME_X)
        ^ (y as u64).wrapping_mul(PRIME_Y)
        ^ (z as u64).wrapping_mul(PRIME_Z))
    .wrapping_mul(HASH_MUL);
    ((h ^ (h >> 29)).wrapping_mul(HASH_MUL) >> (64 - GRADIENT_BITS)) as usize
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use common::glm::{I64Vec3, Vec3};

    fn pos(block: I64Vec3, offset: Vec3) -> SamplePos {
        SamplePos::new(block, offset)
    }

    #[test]
    fn candidates_cover_the_kernel() {
        // Every lattice point within the kernel radius of a point in the cell must be a candidate
        let n = 200;
        for i in 0..n {
            for j in 0..n {
                let (fx, fz) = (i as f32 / n as f32, j as f32 / n as f32);
                for dx in -3..=4 {
                    for dz in -3..=4 {
                        let (sx, sz) = (fx - dx as f32, fz - dz as f32);
                        let unskew = (sx + sz) * UNSKEW_2D;
                        let d2 = (sx - unskew).powi(2) + (sz - unskew).powi(2);
                        // Points exactly on the kernel rim contribute nothing; allow for f32 rounding there
                        if d2 < RADIUS2_2D - 1e-5 {
                            assert!(
                                CANDIDATES_2D.contains(&(dx, dz)),
                                "missing candidate ({dx}, {dz})"
                            );
                        }
                    }
                }
            }
        }
    }

    /// Mean, standard deviation and largest magnitude over a set of positions.
    pub fn stats(values: impl Iterator<Item = f32>) -> (f32, f32, f32) {
        let values: Vec<f32> = values.collect();
        let n = values.len() as f32;
        let mean = values.iter().sum::<f32>() / n;
        let var = values.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / n;
        let max = values.iter().fold(0f32, |m, v| m.max(v.abs()));
        (mean, var.sqrt(), max)
    }

    fn samples(origin: I64Vec3) -> impl Iterator<Item = SamplePos> {
        (0..40_000).map(move |i| {
            let (a, b) = ((i % 200) as f32, (i / 200) as f32);
            pos(origin, Vec3::new(a * 0.37, a * 0.11 + b * 0.29, b * 0.41))
        })
    }

    #[test]
    fn output_is_normalized() {
        let g = Gradients::get();
        let (mean, std, max) = stats(samples(I64Vec3::zeros()).map(|p| g.noise2(7, &p, &Lattice::new(0.1))));
        assert!(
            mean.abs() < 0.02 && (0.40..0.44).contains(&std) && max <= 1.05,
            "2D: {mean} {std} {max}"
        );
        let (mean, std, max) = stats(samples(I64Vec3::zeros()).map(|p| g.noise3(7, &p, &Lattice::new(0.1))));
        assert!(
            mean.abs() < 0.02 && (0.32..0.36).contains(&std) && max <= 1.05,
            "3D: {mean} {std} {max}"
        );
    }

    #[test]
    fn continuous_across_cells() {
        let g = Gradients::get();
        let step = 1e-3;
        for i in 0..20_000 {
            let p = pos(
                I64Vec3::zeros(),
                Vec3::new(i as f32 * 0.013, i as f32 * 0.007, i as f32 * 0.011),
            );
            let q = p.translated(Vec3::from_element(step));
            assert!((g.noise2(3, &p, &Lattice::new(0.5)) - g.noise2(3, &q, &Lattice::new(0.5))).abs() < 0.02);
            assert!((g.noise3(3, &p, &Lattice::new(0.5)) - g.noise3(3, &q, &Lattice::new(0.5))).abs() < 0.02);
        }
    }

    fn correlation(a: &[f32], b: &[f32]) -> f32 {
        let (ma, mb) = (
            a.iter().sum::<f32>() / a.len() as f32,
            b.iter().sum::<f32>() / b.len() as f32,
        );
        let cov: f32 = a.iter().zip(b).map(|(x, y)| (x - ma) * (y - mb)).sum();
        let va: f32 = a.iter().map(|x| (x - ma).powi(2)).sum();
        let vb: f32 = b.iter().map(|y| (y - mb).powi(2)).sum();
        cov / (va * vb).sqrt()
    }

    #[test]
    fn never_repeats() {
        // Table-based hashes repeat after 256 lattice cells; this one must not repeat at any power of two
        let g = Gradients::get();
        let field = |origin: I64Vec3| -> (Vec<f32>, Vec<f32>) {
            samples(origin)
                .map(|p| {
                    (
                        g.noise2(11, &p, &Lattice::new(1.0)),
                        g.noise3(11, &p, &Lattice::new(1.0)),
                    )
                })
                .unzip()
        };
        let (base2, base3) = field(I64Vec3::zeros());
        for shift in (6..62).map(|bit| 1i64 << bit) {
            for dir in [
                I64Vec3::new(shift, 0, 0),
                I64Vec3::new(0, 0, shift),
                I64Vec3::new(shift, shift, shift),
            ] {
                let (other2, other3) = field(dir);
                let (c2, c3) = (correlation(&base2, &other2), correlation(&base3, &other3));
                assert!(
                    c2.abs() < 0.1 && c3.abs() < 0.1,
                    "repeats after {dir:?}: {c2} {c3}"
                );
            }
        }
    }

    #[test]
    fn precise_far_from_origin() {
        // Same spread and the same smoothness 10^12 blocks away as at the origin
        let g = Gradients::get();
        let far = I64Vec3::new(1_000_000_000_000, 0, -1_000_000_000_000);
        for lattice in [Lattice::new(1.0 / 48.0), Lattice::new(0.5)] {
            let (_, near_std, _) = stats(samples(I64Vec3::zeros()).map(|p| g.noise3(5, &p, &lattice)));
            let (_, far_std, _) = stats(samples(far).map(|p| g.noise3(5, &p, &lattice)));
            assert!((near_std - far_std).abs() < 0.03, "{near_std} vs {far_std}");

            // Tiny steps change the value smoothly, never in jumps or not at all
            let mut prev = g.noise3(5, &pos(far, Vec3::zeros()), &lattice);
            let mut changes = 0;
            for i in 1..2000 {
                let v = g.noise3(5, &pos(far, Vec3::new(i as f32 * 0.01, 0.0, 0.0)), &lattice);
                assert!((v - prev).abs() < 0.05);
                changes += (v != prev) as u32;
                prev = v;
            }
            assert!(changes > 1900);
        }
    }

    #[test]
    fn split_positions_agree() {
        let g = Gradients::get();
        let a = pos(I64Vec3::new(1_000_000_007, 3, -42), Vec3::new(1.25, -0.5, 2.75));
        let b = pos(I64Vec3::new(1_000_000_008, 2, -40), Vec3::new(0.25, 0.5, 0.75));
        assert_eq!(a, b);
        assert_eq!(
            g.noise3(1, &a, &Lattice::new(0.3)),
            g.noise3(1, &b, &Lattice::new(0.3))
        );
    }
}
