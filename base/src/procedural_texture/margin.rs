//! The uneven edge with which ground grows over the block next to it.
//!
//! A [`Margin`] cuts a ground texture down to what lies on the neighbour. Each quarter of it works on
//! its own: strips are [`MEETING_DEPTH`] deep where they enter or leave a quarter, and corner patches
//! are as wide, so whatever meets there fits together.

use super::finish;
use super::graph::{mix, unit};
use super::{TEXELS_PER_BLOCK, TextureImage};

/// Depth of all margins at the borders of the quarters, in pixels.
const MEETING_DEPTH: i32 = 6;
/// How much deeper or shallower a strip gets in between.
const DEPTH_VARIATION: f32 = 4.5;

/// Which part of the covered block a margin texture is for.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Margin {
    /// Strips along the top and the bottom edge of the texture.
    Rows,
    /// Strips along the left and the right edge.
    Columns,
    /// In every quarter a patch at one of its corners, where only the block across that corner
    /// spreads: at its right end if `right`, at its bottom end if `bottom`.
    Corner { right: bool, bottom: bool },
}

impl Margin {
    pub const COUNT: usize = 6;
    pub const ALL: [Self; Self::COUNT] = [
        Self::Rows,
        Self::Columns,
        Self::corner(false, false),
        Self::corner(false, true),
        Self::corner(true, false),
        Self::corner(true, true),
    ];

    const fn corner(right: bool, bottom: bool) -> Self {
        Self::Corner { right, bottom }
    }

    /// Place in [`Self::ALL`].
    pub const fn index(self) -> usize {
        match self {
            Self::Rows => 0,
            Self::Columns => 1,
            Self::Corner { right, bottom } => 2 + (right as usize) * 2 + bottom as usize,
        }
    }

    /// Pixels the margin covers, row by row.
    fn mask(self, n: i32, seed: u64) -> Vec<bool> {
        let half = n / 2;
        let strips: Vec<Strip> = (0..4).map(|i| Strip::new(half, mix(seed, i))).collect();
        let mut mask = Vec::with_capacity((n * n) as usize);
        for y in 0..n {
            for x in 0..n {
                let covered = match self {
                    // Position along the strip and distance from the edge it lies on
                    Self::Rows => {
                        strips[(x / half + y / half * 2) as usize].covers(x % half, y.min(n - 1 - y))
                    }
                    Self::Columns => {
                        strips[(y / half + x / half * 2) as usize].covers(y % half, x.min(n - 1 - x))
                    }
                    Self::Corner { right, bottom } => {
                        let from_corner = |v: i32, far: bool| {
                            let v = v % half;
                            (if far { half - 1 - v } else { v }) as f32 + 0.5
                        };
                        let distance = from_corner(x, right).hypot(from_corner(y, bottom));
                        distance < MEETING_DEPTH as f32 + 0.3
                    }
                };
                mask.push(covered);
            }
        }
        mask
    }

    /// Makes everything outside of the margin transparent and shades its rim on the side away
    /// from the light, which falls from the top left as in all textures.
    pub(super) fn cut(self, image: &mut TextureImage, seed: u64) {
        assert_eq!(image.size, TEXELS_PER_BLOCK, "margins are for ground textures");
        let n = image.size as i32;
        for (px, covered) in image
            .rgba
            .chunks_exact_mut(4)
            .zip(self.mask(n, mix(seed, self.index() as u64)))
        {
            if !covered {
                px[3] = 0;
            }
        }
        finish::remove_lone_shape_pixels(image);

        let covered = |x: i32, y: i32| image.rgba[((y * n + x) * 4 + 3) as usize] == 255;
        // What lies across the border of a quarter continues the margin
        let is_free = |v: i32, next: bool| v % (n / 2) != n / 2 - 1 && next;
        let rim: Vec<bool> = (0..n * n)
            .map(|i| {
                let (x, y) = (i % n, i / n);
                covered(x, y)
                    && (is_free(x, x + 1 < n && !covered(x + 1, y))
                        || is_free(y, y + 1 < n && !covered(x, y + 1)))
            })
            .collect();
        finish::shade(image, &rim);
    }
}

/// Half a block of an edge that ground grows over.
struct Strip {
    /// Depth by the position along the edge.
    depths: Vec<i32>,
    /// A tuft in front of the strip: position along the edge, distance from it, radius.
    tuft: [f32; 3],
}

impl Strip {
    fn new(length: i32, seed: u64) -> Self {
        /// Pixels between the independent depths.
        const STEP: i32 = 3;
        let random = |i: i32| unit(mix(seed, i as u64)) * 2.0 - 1.0;
        let depths: Vec<i32> = (0..length)
            .map(|k| {
                let (i, t) = (k / STEP, (k % STEP) as f32 / STEP as f32);
                let smooth = random(i) + (random(i + 1) - random(i)) * t;
                let to_end = k.min(length - 1 - k);
                let freedom = (to_end as f32 * 0.5).min(1.0);
                MEETING_DEPTH + (smooth * freedom * DEPTH_VARIATION).round() as i32
            })
            .collect();

        let along = 4.0 + unit(mix(seed, 100)) * (length as f32 - 8.0);
        let radius = 1.3 + unit(mix(seed, 101)) * 0.6;
        let away = depths[along as usize] as f32 + radius + 1.5;
        Self {
            depths,
            tuft: [along, away.min(length as f32 - 3.0), radius],
        }
    }

    fn covers(&self, along: i32, away: i32) -> bool {
        let [tuft_along, tuft_away, radius] = self.tuft;
        away < self.depths[along as usize]
            || (along as f32 + 0.5 - tuft_along).hypot(away as f32 + 0.5 - tuft_away) < radius
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::procedural_texture::graph::constant;
    use crate::procedural_texture::{Palette, TextureRecipe};

    const N: usize = TEXELS_PER_BLOCK as usize;
    const HALF: usize = N / 2;

    /// Opaque pixels of a margin, by `[y][x]`.
    fn rendered(margin: Margin, seed: u64) -> Vec<Vec<bool>> {
        let ground = TextureRecipe::new(N as u32, Palette::colors(&[0x808080]), constant(0.0));
        let image = ground.margin(margin).render(seed);
        let opaque: Vec<bool> = image.rgba.chunks_exact(4).map(|px| px[3] == 255).collect();
        opaque.chunks_exact(N).map(|row| row.to_vec()).collect()
    }

    /// Wherever a strip ends, a strip or a patch of the next quarter continues it.
    #[test]
    fn margins_fit_together_at_the_borders_of_quarters() {
        let expected: Vec<bool> = (0..HALF).map(|away| away < MEETING_DEPTH as usize).collect();
        for seed in 0..32 {
            let rows = rendered(Margin::Rows, seed);
            let columns = rendered(Margin::Columns, seed);
            for end in [0, HALF - 1, HALF, N - 1] {
                let from_edge = |far: bool, away: usize| if far { N - 1 - away } else { away };
                for far in [false, true] {
                    let row: Vec<bool> = (0..HALF).map(|a| rows[from_edge(far, a)][end]).collect();
                    let column: Vec<bool> = (0..HALF).map(|a| columns[end][from_edge(far, a)]).collect();
                    assert_eq!((&row, &column), (&expected, &expected), "seed {seed}, end {end}");
                }
            }
            for (right, bottom) in [(false, false), (false, true), (true, false), (true, true)] {
                let patch = rendered(Margin::Corner { right, bottom }, seed);
                for (qx, qy) in [(0, 0), (HALF, 0), (0, HALF), (HALF, HALF)] {
                    let from_corner = |far: bool, away: usize| if far { HALF - 1 - away } else { away };
                    let at = |x, y| patch[qy + from_corner(bottom, y)][qx + from_corner(right, x)];
                    assert_eq!((0..HALF).map(|a| at(a, 0)).collect::<Vec<_>>(), expected);
                    assert_eq!((0..HALF).map(|a| at(0, a)).collect::<Vec<_>>(), expected);
                }
            }
        }
    }

    #[test]
    fn margins_stay_within_their_quarter() {
        for seed in 0..32 {
            let rows = rendered(Margin::Rows, seed);
            for x in 0..N {
                assert!(rows[0][x] && rows[N - 1][x]);
                assert!(!rows[HALF - 1][x] && !rows[HALF][x], "seed {seed}");
            }
        }
    }

    #[test]
    fn index_matches_the_order() {
        for (i, margin) in Margin::ALL.into_iter().enumerate() {
            assert_eq!(margin.index(), i);
        }
    }
}
