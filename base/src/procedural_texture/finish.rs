//! Clean-up passes on rendered textures. Pixel art looks noisy with lone pixels, so every texture
//! loses them: specks of another color (per layer), crumbs of the shape and pinholes. Recipes may add shadow
//! edges along their outline.
//!
//! Neighbours wrap around the tile, like the texture does on a face.

use super::graph::{mix, unit};
use super::{TextureImage, hsv_to_rgb, rgb_to_hsv};

/// Pieces of shadow edge shorter than this many pixels are left out.
const MIN_EDGE_PIECE: usize = 3;

const SIDES: [(i64, i64); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
const AROUND: [(i64, i64); 8] = [
    (1, 0),
    (-1, 0),
    (0, 1),
    (0, -1),
    (1, 1),
    (1, -1),
    (-1, 1),
    (-1, -1),
];

struct Grid {
    n: i64,
}

impl Grid {
    fn of(image: &TextureImage) -> Self {
        Self { n: image.size as i64 }
    }

    fn index(&self, x: i64, y: i64) -> usize {
        (y.rem_euclid(self.n) * self.n + x.rem_euclid(self.n)) as usize
    }

    fn neighbours(&self, i: usize, offsets: &'static [(i64, i64)]) -> impl Iterator<Item = usize> + '_ {
        let (x, y) = (i as i64 % self.n, i as i64 / self.n);
        offsets.iter().map(move |(dx, dy)| self.index(x + dx, y + dy))
    }
}

/// Groups of `member` pixels connected through sides or corners.
fn pieces(grid: &Grid, member: &[bool]) -> Vec<Vec<usize>> {
    let mut seen = vec![false; member.len()];
    let mut pieces = Vec::new();
    for start in 0..member.len() {
        if !member[start] || seen[start] {
            continue;
        }
        seen[start] = true;
        let mut piece = vec![start];
        let mut next = 0;
        while next < piece.len() {
            let i = piece[next];
            next += 1;
            for j in grid.neighbours(i, &AROUND) {
                if member[j] && !seen[j] {
                    seen[j] = true;
                    piece.push(j);
                }
            }
        }
        pieces.push(piece);
    }
    pieces
}

fn opaque(image: &TextureImage, i: usize) -> bool {
    image.rgba[i * 4 + 3] == 255
}

fn color(image: &TextureImage, i: usize) -> [u8; 3] {
    image.rgba[i * 4..i * 4 + 3].try_into().unwrap()
}

/// The color most of the opaque pixels among `pixels` have (the first one on a tie), and how many
/// have it.
fn most_common(image: &TextureImage, pixels: impl Iterator<Item = usize>) -> Option<([u8; 3], usize)> {
    let colors: Vec<[u8; 3]> = pixels
        .filter(|i| opaque(image, *i))
        .map(|i| color(image, i))
        .collect();
    let mut best: Option<([u8; 3], usize)> = None;
    for c in &colors {
        let count = colors.iter().filter(|o| *o == c).count();
        if best.is_none_or(|(_, most)| count > most) {
            best = Some((*c, count));
        }
    }
    best
}

/// Removes crumbs (pieces of one or two pixels touching nothing else, diagonals count) and
/// straight stubs: one or two pixels in a row that stick out of a flat edge. Diagonal tips and
/// steps stay, they keep outlines from looking blocky. Fills transparent pixels that are closed
/// on all four sides.
pub(super) fn remove_lone_shape_pixels(image: &mut TextureImage) {
    let grid = Grid::of(image);
    let source = image.clone();
    let count = source.rgba.len() / 4;
    let at = |x: i64, y: i64| opaque(&source, grid.index(x, y));
    let xy = |i: usize| (i as i64 % grid.n, i as i64 / grid.n);

    // A stub of `len` pixels going from (x, y) along -(dx, dy), on an edge facing -(dx, dy)
    let is_stub = |(x, y): (i64, i64), (dx, dy): (i64, i64), len: i64| {
        let (px, py) = (dy, dx);
        let flat_base = at(x + dx, y + dy) && at(x + dx + px, y + dy + py) && at(x + dx - px, y + dy - py);
        let free_sides = (0..len).all(|k| {
            let (sx, sy) = (x - dx * k, y - dy * k);
            !at(sx + px, sy + py) && !at(sx - px, sy - py)
        });
        let free_tip = !at(x - dx * len, y - dy * len);
        flat_base && free_sides && free_tip
    };

    let shape: Vec<bool> = (0..count).map(|i| opaque(&source, i)).collect();
    for piece in pieces(&grid, &shape) {
        if piece.len() <= 2 {
            for i in piece {
                image.rgba[i * 4 + 3] = 0;
            }
        }
    }
    for i in 0..count {
        if !opaque(&source, i) {
            continue;
        }
        let (x, y) = xy(i);
        for d in SIDES {
            // The pixel itself is the base end of the stub: one or two pixels long
            let len = if is_stub((x, y), d, 1) {
                1
            } else if is_stub((x, y), d, 2) {
                2
            } else {
                continue;
            };
            for k in 0..len {
                image.rgba[grid.index(x - d.0 * k, y - d.1 * k) * 4 + 3] = 0;
            }
            break;
        }
    }

    for i in 0..count {
        if !opaque(&source, i) && grid.neighbours(i, &SIDES).all(|j| opaque(&source, j)) {
            let (fill, _) = most_common(&source, grid.neighbours(i, &SIDES)).unwrap();
            image.rgba[i * 4..i * 4 + 4].copy_from_slice(&[fill[0], fill[1], fill[2], 255]);
        }
    }
}

/// Gives specks the color around them: opaque pixels whose color no neighbour shares (diagonals
/// count) take the color that at least two of their sides have. Meant for one layer of a texture
/// before overlays: small shapes of several tones in their own layer (ore nuggets) have no two
/// equal sides and stay.
pub(super) fn remove_lone_color_pixels(image: &mut TextureImage) {
    let grid = Grid::of(image);
    let source = image.clone();
    for i in 0..source.rgba.len() / 4 {
        if !opaque(&source, i) {
            continue;
        }
        let own = color(&source, i);
        let shared = grid
            .neighbours(i, &AROUND)
            .any(|j| opaque(&source, j) && color(&source, j) == own);
        if shared {
            continue;
        }
        if let Some((fill, count)) = most_common(&source, grid.neighbours(i, &SIDES))
            && count >= 2
        {
            image.rgba[i * 4..i * 4 + 3].copy_from_slice(&fill);
        }
    }
}

/// Smooths the outline of the shape: a pixel is opaque when at least five of the nine pixels
/// around it (itself included) are. Removes 1 pixel wide tips and lines, rounds off square
/// bumps and closes notches, while diagonal edges stay. Pixels that become opaque take the most
/// common color around them.
pub(super) fn smooth_outline(image: &mut TextureImage) {
    let grid = Grid::of(image);
    let source = image.clone();
    for i in 0..source.rgba.len() / 4 {
        let around = grid
            .neighbours(i, &AROUND)
            .filter(|j| opaque(&source, *j))
            .count();
        let count = around + opaque(&source, i) as usize;
        if count >= 5 {
            if !opaque(&source, i) {
                let (fill, _) = most_common(&source, grid.neighbours(i, &AROUND)).unwrap();
                image.rgba[i * 4..i * 4 + 4].copy_from_slice(&[fill[0], fill[1], fill[2], 255]);
            }
        } else {
            image.rgba[i * 4 + 3] = 0;
        }
    }
}

/// How bright a shadow edge is relative to the color it covers.
const SHADOW_BRIGHTNESS: f32 = 0.85;

/// The color of a shadow edge: the same hue, only darker. The palette carries the hue shifts.
fn shadow_color([r, g, b]: [u8; 3]) -> [u8; 3] {
    let (h, s, v) = rgb_to_hsv([r, g, b].map(|c| c as f32 / 255.0));
    hsv_to_rgb(h, s, v * SHADOW_BRIGHTNESS).map(|c| (c * 255.0).round() as u8)
}

/// Darkens the outline of the shape where `covered` is set: opaque pixels next to a transparent
/// one. Pieces of outline shorter than [`MIN_EDGE_PIECE`] (diagonals connect) stay as they are.
pub(super) fn shadow_edges(image: &mut TextureImage, covered: &[bool]) {
    let grid = Grid::of(image);
    let count = image.rgba.len() / 4;
    let edge: Vec<bool> = (0..count)
        .map(|i| covered[i] && opaque(image, i) && grid.neighbours(i, &SIDES).any(|j| !opaque(image, j)))
        .collect();

    for piece in pieces(&grid, &edge) {
        if piece.len() >= MIN_EDGE_PIECE {
            for i in piece {
                let shaded = shadow_color(color(image, i));
                image.rgba[i * 4..i * 4 + 3].copy_from_slice(&shaded);
            }
        }
    }
}

/// Brightness range of grain at full amount, as in Pixelhain's "Körnung": at 10 % a pixel is
/// up to 6.4 lighter or darker (of 255).
const GRAIN_RANGE: f32 = 64.0;
/// Grain moves pixels by whole shades of this size, so the colors stay flat. About the step
/// between neighbouring colors after Pixelhain reduces a tile to 16 colors.
const GRAIN_STEP: f32 = 6.0;

/// Fine grain like Pixelhain's "Körnung" at `amount` (0.1 is 10 %): every opaque pixel gets a
/// random brightness offset (triangular, up to `amount * GRAIN_RANGE`), rounded to whole
/// [`GRAIN_STEP`]s. At 10 % about a quarter of the pixels turn one shade lighter or darker;
/// with `lighten` only lighter (sparkle on snow). The only intended single pixels: one shade
/// is too faint to read as a speck.
pub(super) fn grain(image: &mut TextureImage, amount: f32, lighten: bool, seed: u64) {
    let range = amount * GRAIN_RANGE;
    for (i, px) in image.rgba.chunks_exact_mut(4).enumerate() {
        if px[3] == 0 {
            continue;
        }
        let h = mix(seed, i as u64);
        let offset = (unit(h) + unit(mix(h, 1)) - 1.0) * range;
        let shift = (offset / GRAIN_STEP).round() * GRAIN_STEP;
        let shift = if lighten { shift.abs() } else { shift };
        for c in &mut px[..3] {
            *c = (*c as f32 + shift).clamp(0.0, 255.0) as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grain_moves_some_pixels_by_one_shade() {
        let mut img = image(&["gggggggg"; 8]);
        img.rgba[3] = 0;
        grain(&mut img, 0.1, false, 3);
        let shifts: Vec<i32> = img
            .rgba
            .chunks_exact(4)
            .map(|px| px[1] as i32 - GREEN[1] as i32)
            .collect();
        assert_eq!(img.rgba[..3], GREEN, "transparent pixels keep their color");
        assert!(shifts.iter().all(|s| [-6, 0, 6].contains(s)), "{shifts:?}");
        let moved = shifts.iter().filter(|s| **s != 0).count();
        assert!((5..=30).contains(&moved), "{moved} of 64 moved");
    }

    const GREEN: [u8; 3] = [40, 120, 30];
    const LIGHT: [u8; 3] = [80, 160, 60];

    /// `rows` of `.` (transparent), `g` (green) and `l` (light green).
    fn image(rows: &[&str]) -> TextureImage {
        let mut rgba = Vec::new();
        for row in rows {
            for c in row.chars() {
                match c {
                    '.' => rgba.extend_from_slice(&[0, 0, 0, 0]),
                    'g' => rgba.extend_from_slice(&[GREEN[0], GREEN[1], GREEN[2], 255]),
                    'l' => rgba.extend_from_slice(&[LIGHT[0], LIGHT[1], LIGHT[2], 255]),
                    _ => unreachable!(),
                }
            }
        }
        TextureImage {
            size: rows.len() as u32,
            rgba,
        }
    }

    fn at(image: &TextureImage, x: usize, y: usize) -> Option<[u8; 3]> {
        let i = y * image.size as usize + x;
        opaque(image, i).then(|| color(image, i))
    }

    #[test]
    fn crumbs_go_and_pinholes_close() {
        let mut img = image(&[
            "......", //
            ".g....", // crumb
            "......", //
            "..ggg.", //
            "..g.g.", // pinhole
            "..ggg.", //
        ]);
        remove_lone_shape_pixels(&mut img);
        assert_eq!(at(&img, 1, 1), None);
        assert_eq!(at(&img, 3, 4), Some(GREEN));
    }

    #[test]
    fn stubs_go_and_lines_stay() {
        let mut img = image(&[
            "........", //
            ".ggg....", //
            ".ggggg..", // a stub of two pixels
            ".ggg....", //
            ".ggg....", //
            ".gggggg.", // a line of three pixels
            ".ggg....", //
            "........", //
        ]);
        remove_lone_shape_pixels(&mut img);
        assert_eq!((at(&img, 4, 2), at(&img, 5, 2)), (None, None));
        assert_eq!((at(&img, 3, 2), at(&img, 6, 5)), (Some(GREEN), Some(GREEN)));
    }

    #[test]
    fn smoothing_rounds_bumps_and_removes_tips() {
        let mut img = image(&[
            "..........", //
            "...gg.....", // a square bump
            "...gg.....", //
            ".gggggg...", //
            ".ggggggggg", // a 1 pixel line sticking out to the right
            ".gggggg...", //
            ".gggggg...", //
            "..........", //
            "..........", //
            "..........", //
        ]);
        smooth_outline(&mut img);
        // The bump loses its top corners, the tip of the line goes, the inside stays
        assert_eq!((at(&img, 3, 1), at(&img, 4, 1)), (None, None));
        assert_eq!(at(&img, 9, 4), None);
        assert_eq!(at(&img, 4, 5), Some(GREEN));
    }

    #[test]
    fn short_bridges_stay() {
        let mut img = image(&[
            "........", //
            ".gg..gg.", //
            ".gggggg.", // a bridge of two pixels between two blocks
            ".gg..gg.", //
            "........", //
            "........", //
            "........", //
            "........", //
        ]);
        let before = img.clone();
        remove_lone_shape_pixels(&mut img);
        assert_eq!(img, before);
    }

    #[test]
    fn diagonal_lines_stay() {
        let mut img = image(&[
            "g.....", //
            ".g....", //
            "..g...", //
            "......", //
            "......", //
            "......", //
        ]);
        let before = img.clone();
        remove_lone_shape_pixels(&mut img);
        remove_lone_color_pixels(&mut img);
        assert_eq!(img, before);
    }

    #[test]
    fn specks_take_the_color_around_them() {
        let mut img = image(&[
            "gggggg", //
            "glgggg", // a lone light speck
            "gggggg", //
            "gggggg", //
            "gggllg", // two light pixels next to each other stay
            "gggggg", //
        ]);
        remove_lone_color_pixels(&mut img);
        assert_eq!(at(&img, 1, 1), Some(GREEN));
        assert_eq!((at(&img, 3, 4), at(&img, 4, 4)), (Some(LIGHT), Some(LIGHT)));
    }

    #[test]
    fn shapes_of_several_tones_are_no_specks() {
        // A nugget in its own layer: a light, a green and a third tone in an L
        let mut img = image(&[
            "......", //
            "..lg..", //
            "..g...", //
            "......", //
            "......", //
            "......", //
        ]);
        img.rgba[(2 * 6 + 2) * 4..][..4].copy_from_slice(&[200, 100, 20, 255]);
        let before = img.clone();
        remove_lone_color_pixels(&mut img);
        assert_eq!(img, before);
    }

    #[test]
    fn short_edge_pieces_stay_unshaded() {
        let mut img = image(&[
            "........", //
            ".gggggg.", //
            ".gggggg.", //
            ".gggggg.", //
            "........", //
            "........", //
            "........", //
            "........", //
        ]);
        let n = 8;
        // The whole outline, and a mask that covers only one corner pixel of it
        let covered = vec![true; n * n];
        let mut lone = vec![false; n * n];
        lone[n + 1] = true;

        let mut shaded = img.clone();
        shadow_edges(&mut shaded, &covered);
        let shadow = shadow_color(GREEN);
        assert_eq!(at(&shaded, 3, 1), Some(shadow));
        assert_eq!(at(&shaded, 3, 2), Some(GREEN), "inside stays");

        shadow_edges(&mut img, &lone);
        assert_eq!(at(&img, 1, 1), Some(GREEN), "a single edge pixel is no edge");
    }
}
