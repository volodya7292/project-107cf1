//! Measures of how a tiled texture is perceived, for tests. Each works on one tile in CIE L*
//! (lightness) and treats it as repeating. See STIL.md for the rules they check.

use super::TextureImage;
use std::f32::consts::TAU;

/// Length in pixels (of a 32 pixel tile) from which a dark line counts as a straight run.
const STRAIGHT_RUN: usize = 7;

/// Lightness (CIE L*, 0..100) of every pixel; `None` for textures with transparent pixels.
pub fn lightness(image: &TextureImage) -> Option<Vec<f32>> {
    image
        .rgba
        .chunks_exact(4)
        .map(|p| {
            (p[3] == 255).then(|| {
                let lin = |c: u8| {
                    let c = c as f32 / 255.0;
                    if c <= 0.04045 {
                        c / 12.92
                    } else {
                        ((c + 0.055) / 1.055).powf(2.4)
                    }
                };
                let y = 0.2126 * lin(p[0]) + 0.7152 * lin(p[1]) + 0.0722 * lin(p[2]);
                let f = if y > (6.0f32 / 29.0).powi(3) {
                    y.cbrt()
                } else {
                    y / (3.0 * (6.0f32 / 29.0).powi(2)) + 4.0 / 29.0
                };
                116.0 * f - 16.0
            })
        })
        .collect()
}

/// Whether lines in the tile share one direction (rows) or two perpendicular ones (grids).
pub struct Direction {
    /// 0: no direction, 1: all lines parallel.
    pub coherence: f32,
    /// Angle of the lines in degrees, 0 = horizontal.
    pub angle: f32,
    /// Fourfold coherence: positive for lines at 0 and 90 degrees, negative for 45 and 135.
    pub grid: f32,
}

/// Coherence of the frequency angles over a ring of the spectrum (periods of 3 to 16 pixels of a
/// 32 pixel tile; a ring, so the square pixel grid adds no bias), weighted by power.
pub fn direction(tile: &[f32], n: usize) -> Direction {
    let blurred = blur(tile, n, 0.7 * n as f32 / 32.0);
    let spectrum = dft(&blurred, n);
    let (mut total, mut two, mut four) = (0.0, (0.0, 0.0), 0.0);
    for ky in 0..n {
        for kx in 0..n {
            let (fx, fy) = (frequency(kx, n), frequency(ky, n));
            let radius = fx.hypot(fy);
            if radius < n as f32 / 16.0 || radius > n as f32 / 3.0 {
                continue;
            }
            let (re, im) = spectrum[ky * n + kx];
            let power = re * re + im * im;
            let theta = fy.atan2(fx);
            total += power;
            two.0 += power * (2.0 * theta).cos();
            two.1 += power * (2.0 * theta).sin();
            four += power * (4.0 * theta).cos();
        }
    }
    if total <= 0.0 {
        return Direction {
            coherence: 0.0,
            angle: 0.0,
            grid: 0.0,
        };
    }
    // Frequencies run across the lines they make
    let angle = (two.1.atan2(two.0).to_degrees() / 2.0 + 90.0).rem_euclid(180.0);
    Direction {
        coherence: (two.0 / total).hypot(two.1 / total),
        angle,
        grid: four / total,
    }
}

/// How straight the dark lines (joints, cracks) run, robust to grain: the depth of 1 and 2
/// pixel wide valleys of lightness, in the darkest third of the blurred tile, averaged along
/// rows over [`STRAIGHT_RUN`] pixels and over 2 pixels (and the same along columns). Returns the
/// ratio of their energies: 1 for lines straight across the tile, 0.9 for a grid of 8 pixel
/// squares, 0.42 for diagonal lines, 0.58 for white noise. Stones with 15 % of their joints in straight runs of 7 pixels or more give
/// about 0.635, 23 % about 0.645, 30 % about 0.655, at any grain.
pub fn straightness(tile: &[f32], n: usize) -> f32 {
    let scale = n as f32 / 32.0;
    let blurred = blur(tile, n, 0.7 * scale);
    let mut sorted = blurred.clone();
    sorted.sort_by(f32::total_cmp);
    let rank = 0.35 * (n * n - 1) as f32;
    let (lo, hi) = (sorted[rank.floor() as usize], sorted[rank.ceil() as usize]);
    let darkest = lo + (hi - lo) * rank.fract();
    let length = ((STRAIGHT_RUN as f32 * scale).round() as usize) | 1;

    let (mut long, mut short) = (0.0, 0.0);
    for transposed in [false, true] {
        let index = |x: usize, y: usize| {
            let (x, y) = (x % n, y % n);
            if transposed { x * n + y } else { y * n + x }
        };
        // Valleys across the rows: lines along them
        let at = |x: usize, y: usize| tile[index(x, y)];
        let two =
            |x: usize, y: usize| (at(x, y + n - 1) + at(x, y + 2)) / 2.0 - (at(x, y) + at(x, y + 1)) / 2.0;
        let valley: Vec<f32> = (0..n * n)
            .map(|i| {
                let (x, y) = (i % n, i / n);
                if blurred[index(x, y)] > darkest {
                    return 0.0;
                }
                let one = (at(x, y + n - 1) + at(x, y + 1)) / 2.0 - at(x, y);
                one.max(two(x, y)).max(two(x, y + n - 1)).max(0.0)
            })
            .collect();
        let mean = |x: usize, y: usize, len: usize| {
            (0..len)
                .map(|d| valley[y * n + (x + n + d - len / 2) % n])
                .sum::<f32>()
                / len as f32
        };
        for y in 0..n {
            for x in 0..n {
                long += mean(x, y, length).powi(2);
                short += mean(x, y, 2).powi(2);
            }
        }
    }
    if short > 0.0 { long / short } else { 0.0 }
}

/// Root mean square (Delta L*) of the coarse pattern that repeats with the tile when it lies
/// unturned on a large surface seen from far away, a block `block_px` screen pixels wide:
/// harmonics 1 to 4 of the tile, dimmed as a blur of half a screen pixel dims them.
pub fn pattern(tile: &[f32], n: usize, block_px: f32) -> f32 {
    let sigma = 0.5 * n as f32 / block_px;
    let spectrum = dft(tile, n);
    let mut total = 0.0;
    for ky in -4i32..=4 {
        for kx in -4i32..=4 {
            if kx == 0 && ky == 0 {
                continue;
            }
            let (re, im) = spectrum[ky.rem_euclid(n as i32) as usize * n + kx.rem_euclid(n as i32) as usize];
            let f2 = ((kx * kx + ky * ky) as f32) / (n * n) as f32;
            let gain = (-2.0 * (std::f32::consts::PI * sigma).powi(2) * f2).exp();
            total += (re * re + im * im) * gain * gain;
        }
    }
    total.sqrt() / (n * n) as f32
}

/// Gaussian blur around the tile, cut off at 4 sigma.
fn blur(tile: &[f32], n: usize, sigma: f32) -> Vec<f32> {
    let radius = (4.0 * sigma + 0.5) as i64;
    let weights: Vec<f32> = (-radius..=radius)
        .map(|d| (-0.5 * (d as f32 / sigma).powi(2)).exp())
        .collect();
    let norm: f32 = weights.iter().sum();
    let pass = |src: &[f32], horizontal: bool| -> Vec<f32> {
        let mut out = vec![0.0; n * n];
        for y in 0..n {
            for x in 0..n {
                out[y * n + x] = weights
                    .iter()
                    .enumerate()
                    .map(|(k, w)| {
                        let d = k as i64 - radius;
                        let (sx, sy) = if horizontal {
                            (x as i64 + d, y as i64)
                        } else {
                            (x as i64, y as i64 + d)
                        };
                        w * src[sy.rem_euclid(n as i64) as usize * n + sx.rem_euclid(n as i64) as usize]
                    })
                    .sum::<f32>()
                    / norm;
            }
        }
        out
    };
    pass(&pass(tile, true), false)
}

/// Discrete Fourier transform of the tile without its mean, as (real, imaginary) per frequency.
fn dft(tile: &[f32], n: usize) -> Vec<(f32, f32)> {
    let mean = tile.iter().sum::<f32>() / (n * n) as f32;
    let twiddle: Vec<(f32, f32)> = (0..n)
        .map(|k| (TAU * k as f32 / n as f32).sin_cos())
        .map(|(s, c)| (c, -s))
        .collect();
    // Rows first, then columns
    let mut rows = vec![(0.0, 0.0); n * n];
    for y in 0..n {
        for k in 0..n {
            rows[y * n + k] = (0..n).fold((0.0, 0.0), |(re, im), x| {
                let (c, s) = twiddle[(k * x) % n];
                let v = tile[y * n + x] - mean;
                (re + v * c, im + v * s)
            });
        }
    }
    let mut out = vec![(0.0, 0.0); n * n];
    for k in 0..n {
        for l in 0..n {
            out[l * n + k] = (0..n).fold((0.0, 0.0), |(re, im), y| {
                let (c, s) = twiddle[(l * y) % n];
                let (a, b) = rows[y * n + k];
                (re + a * c - b * s, im + a * s + b * c)
            });
        }
    }
    out
}

/// Signed frequency of DFT bin `k`, in periods per tile.
fn frequency(k: usize, n: usize) -> f32 {
    if k < n / 2 { k as f32 } else { k as f32 - n as f32 }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tile(n: usize, f: impl Fn(usize, usize) -> f32) -> Vec<f32> {
        (0..n * n).map(|i| f(i % n, i / n)).collect()
    }

    #[test]
    fn known_patterns_measure_as_expected() {
        let n = 32;
        let rows = tile(n, |_, y| if y / 4 % 2 == 0 { 40.0 } else { 70.0 });
        let diagonal = tile(n, |x, y| if (x + y) / 4 % 2 == 0 { 40.0 } else { 70.0 });
        let grid = tile(n, |x, y| if x % 8 == 0 || y % 8 == 0 { 40.0 } else { 70.0 });

        let d = direction(&rows, n);
        assert!(d.coherence > 0.99 && (d.angle < 1.0 || d.angle > 179.0));
        let d = direction(&diagonal, n);
        assert!(d.coherence > 0.99 && (d.angle - 135.0).abs() < 1.0);
        let d = direction(&grid, n);
        assert!(d.coherence < 0.01 && d.grid > 0.95);

        // Dark lines one pixel wide
        let line = |on: bool| if on { 40.0 } else { 70.0 };
        let rows = tile(n, |_, y| line(y % 8 == 0));
        let diagonal = tile(n, |x, y| line((x + y) % 8 == 0));
        let grid = tile(n, |x, y| line(x % 8 == 0 || y % 8 == 0));
        assert!((straightness(&rows, n) - 1.0).abs() < 1e-4);
        assert!((straightness(&grid, n) - 0.9).abs() < 0.01);
        assert!((straightness(&diagonal, n) - 0.416).abs() < 0.01);
    }
}
