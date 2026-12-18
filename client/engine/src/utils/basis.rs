//! Helpers for Basis Universal textures.

use crate::utils::srgb;
use basis_universal::{BasisTextureFormat, ColorSpace, Compressor, CompressorParams, UASTC_QUALITY_DEFAULT};

/// How the mip chain of an encoded texture is made.
#[derive(Copy, Clone, Debug)]
pub enum Mipmaps {
    /// 2x2 box filter of the stored values. Exact for pixel art upscaled by a power of two: every
    /// texel stays one color down to its own size. (The encoder's own filter, Kaiser, rings around
    /// the texel edges.)
    Box,
    /// For alpha-tested textures, which otherwise thin out with distance: 2x2 box filter of the
    /// stored values, colors weighted by alpha, and each level's alpha scaled so that the share of
    /// texels reaching `threshold` (in 0..=1) stays that of the full-size image.
    PreserveAlphaCoverage { threshold: f32 },
}

/// Encodes a square RGBA8 image with a full mip chain into a `.basis` (UASTC) file.
/// `srgb` tells whether the pixels are sRGB-encoded colors (as opposed to linear values): the mip
/// levels then average the colors in linear light, and the encoder's error metric is tuned to it.
/// Takes ~0.1 s for 256x256; thread-safe, so batches can be encoded in parallel.
pub fn encode_rgba_to_basis(size: u32, rgba: &[u8], srgb: bool, mipmaps: Mipmaps) -> Vec<u8> {
    assert!(size.is_power_of_two());
    assert_eq!(rgba.len(), (size * size * 4) as usize);

    let mut params = CompressorParams::new();
    params.set_basis_format(BasisTextureFormat::UASTC4x4);
    params.set_uastc_quality_level(UASTC_QUALITY_DEFAULT);
    params.set_color_space(if srgb {
        ColorSpace::Srgb
    } else {
        ColorSpace::Linear
    });
    params.source_image_mut(0).init(rgba, size, size, 4);
    match mipmaps {
        Mipmaps::Box => {
            // Source mipmap images start at level 1
            for (i, (level_size, level)) in box_mips(size, rgba, srgb).iter().enumerate() {
                params
                    .source_mipmap_image_mut(0, i as u32)
                    .init(level, *level_size, *level_size, 4);
            }
        }
        Mipmaps::PreserveAlphaCoverage { threshold } => {
            // Source mipmap images start at level 1
            for (i, (level_size, level)) in coverage_preserving_mips(size, rgba, srgb, threshold)
                .iter()
                .enumerate()
            {
                params
                    .source_mipmap_image_mut(0, i as u32)
                    .init(level, *level_size, *level_size, 4);
            }
        }
    }

    let mut compressor = Compressor::new(1);
    // SAFETY: the source image holds `size * size` RGBA pixels, as asserted above
    unsafe {
        compressor.init(&params);
        compressor.process().unwrap();
    }
    compressor.basis_file().to_vec()
}

/// Color channels of an RGBA8 image as linear values (0..=1), and back; alpha stays linear.
fn to_linear(rgba: &[u8], srgb: bool) -> Vec<[f32; 4]> {
    let color = |v: u8| if srgb { srgb::decode(v) } else { v as f32 / 255.0 };
    rgba.chunks_exact(4)
        .map(|p| [color(p[0]), color(p[1]), color(p[2]), p[3] as f32 / 255.0])
        .collect()
}

fn to_rgba8(pixels: &[[f32; 4]], srgb: bool) -> Vec<u8> {
    let color = |v: f32| {
        if srgb {
            srgb::encode(v)
        } else {
            (v.clamp(0.0, 1.0) * 255.0).round() as u8
        }
    };
    pixels
        .iter()
        .flat_map(|p| {
            [
                color(p[0]),
                color(p[1]),
                color(p[2]),
                (p[3].clamp(0.0, 1.0) * 255.0).round() as u8,
            ]
        })
        .collect()
}

/// Mip levels 1.. (down to 1x1) of a square RGBA8 image as `(size, rgba)`, see [`Mipmaps::Box`].
/// Averages in linear values and keeps full precision from level to level.
fn box_mips(size: u32, rgba: &[u8], srgb: bool) -> Vec<(u32, Vec<u8>)> {
    let mut pixels = to_linear(rgba, srgb);
    let mut levels = Vec::new();
    let mut n = size as usize;
    while n > 1 {
        let half = n / 2;
        pixels = (0..half * half)
            .map(|i| {
                let (x, y) = (i % half, i / half);
                let texels =
                    [(0, 0), (1, 0), (0, 1), (1, 1)].map(|(dx, dy)| pixels[(2 * y + dy) * n + 2 * x + dx]);
                std::array::from_fn(|c| texels.iter().map(|t| t[c]).sum::<f32>() / 4.0)
            })
            .collect();
        levels.push((half as u32, to_rgba8(&pixels, srgb)));
        n = half;
    }
    levels
}

/// Mip levels 1.. (down to 1x1) of a square RGBA8 image as `(size, rgba)`, see
/// [`Mipmaps::PreserveAlphaCoverage`].
fn coverage_preserving_mips(size: u32, rgba: &[u8], srgb: bool, threshold: f32) -> Vec<(u32, Vec<u8>)> {
    let cutoff = threshold * 255.0;
    let mut rgb: Vec<[f32; 3]> = to_linear(rgba, srgb).iter().map(|p| [p[0], p[1], p[2]]).collect();
    // Levels are filtered from the unscaled alpha of the previous level, so scale errors do not add up
    let mut alpha: Vec<f32> = rgba.chunks_exact(4).map(|p| p[3] as f32).collect();
    let coverage = alpha.iter().filter(|&&a| a >= cutoff).count() as f32 / alpha.len() as f32;

    let mut levels = Vec::new();
    let mut n = size as usize;
    while n > 1 {
        let half = n / 2;
        let (mut next_rgb, mut next_alpha) =
            (Vec::with_capacity(half * half), Vec::with_capacity(half * half));
        for y in 0..half {
            for x in 0..half {
                let texels = [(0, 0), (1, 0), (0, 1), (1, 1)].map(|(dx, dy)| (2 * y + dy) * n + 2 * x + dx);
                let alpha_sum: f32 = texels.iter().map(|&i| alpha[i]).sum();
                // Weighted by alpha, so the color of transparent texels does not bleed into the edges
                let color = std::array::from_fn(|c| {
                    if alpha_sum > 0.0 {
                        texels.iter().map(|&i| rgb[i][c] * alpha[i]).sum::<f32>() / alpha_sum
                    } else {
                        texels.iter().map(|&i| rgb[i][c]).sum::<f32>() / 4.0
                    }
                });
                next_rgb.push(color);
                next_alpha.push(alpha_sum / 4.0);
            }
        }
        (rgb, alpha, n) = (next_rgb, next_alpha, half);

        let scale = alpha_scale_for_coverage(&alpha, cutoff, coverage * alpha.len() as f32);
        let pixels: Vec<[f32; 4]> = rgb
            .iter()
            .zip(&alpha)
            .map(|(c, a)| [c[0], c[1], c[2], (a * scale / 255.0).min(1.0)])
            .collect();
        let level = to_rgba8(&pixels, srgb);
        levels.push((n as u32, level));
    }
    levels
}

/// Factor for `alpha` (in 0..=255) that brings the count of texels reaching `cutoff` closest to
/// `target_count`; among equally close factors, the one closest to 1.
fn alpha_scale_for_coverage(alpha: &[f32], cutoff: f32, target_count: f32) -> f32 {
    let mut sorted: Vec<f32> = alpha.iter().copied().filter(|&a| a > 0.0).collect();
    sorted.sort_by(|a, b| b.total_cmp(a));
    if sorted.is_empty() {
        return 1.0;
    }

    // The k brightest texels pass for scales in [cutoff / sorted[k-1], cutoff / sorted[k])
    let interval = |k: usize| {
        let lo = if k == 0 { 0.0 } else { cutoff / sorted[k - 1] };
        let hi = sorted.get(k).map_or(f32::INFINITY, |&a| cutoff / a);
        (lo, hi)
    };
    let distance_to_one = |(lo, hi): (f32, f32)| (lo - 1.0).max(1.0 - hi).max(0.0);
    let k = (0..=sorted.len())
        .filter(|&k| k == 0 || k == sorted.len() || sorted[k] < sorted[k - 1])
        .min_by(|&a, &b| {
            let key = |k: usize| ((k as f32 - target_count).abs(), distance_to_one(interval(k)));
            key(a).partial_cmp(&key(b)).unwrap()
        })
        .unwrap();

    // Keep a margin from the interval ends, so rounding to 8 bits does not cross the cutoff
    let (lo, hi) = interval(k);
    if 1.0 < lo {
        (lo * 1.001).min((lo + hi) / 2.0)
    } else if 1.0 >= hi {
        (hi * 0.999).max((lo + hi) / 2.0)
    } else {
        1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use basis_universal::{TranscodeParameters, Transcoder, TranscoderTextureFormat};

    #[test]
    fn rgba_roundtrips_through_basis_to_bc7() {
        let size = 256u32;
        let rgba: Vec<u8> = (0..size * size)
            .flat_map(|i| [(i % size) as u8, (i / size) as u8, 128, (i % 251) as u8])
            .collect();

        for mipmaps in [Mipmaps::Box, Mipmaps::PreserveAlphaCoverage { threshold: 0.5 }] {
            let basis = encode_rgba_to_basis(size, &rgba, true, mipmaps);

            let mut t = Transcoder::new();
            t.prepare_transcoding(&basis).unwrap();
            let info = t.image_info(&basis, 0).unwrap();
            assert_eq!((info.m_width, info.m_height), (size, size));
            // Texture atlases need every level down to 4x4
            assert!(info.m_total_levels >= size.ilog2() - 1, "{mipmaps:?}");

            for level in 0..=(size / 4).ilog2() {
                let data = t
                    .transcode_image_level(
                        &basis,
                        TranscoderTextureFormat::BC7_RGBA,
                        TranscodeParameters {
                            image_index: 0,
                            level_index: level,
                            decode_flags: None,
                            output_row_pitch_in_blocks_or_pixels: None,
                            output_rows_in_pixels: None,
                        },
                    )
                    .unwrap();
                let blocks = ((size >> level) / 4).pow(2) as usize;
                assert!(data.len() >= blocks * 16, "{mipmaps:?} level {level}");
            }
            t.end_transcoding();
        }
    }

    #[test]
    fn box_mips_keep_upscaled_pixels_exact() {
        // 4x4 pixels of random colors, upscaled 8 times
        let mut seed = 777u32;
        let pixels: Vec<[u8; 4]> = (0..16)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                [(seed >> 24) as u8, (seed >> 16) as u8, (seed >> 8) as u8, 255]
            })
            .collect();
        let size = 32usize;
        let rgba: Vec<u8> = (0..size * size)
            .flat_map(|i| pixels[(i / size / 8) * 4 + i % size / 8])
            .collect();
        for (level_size, level) in box_mips(size as u32, &rgba, true) {
            if level_size < 4 {
                break;
            }
            let factor = level_size as usize / 4;
            for (i, px) in level.chunks_exact(4).enumerate() {
                let (x, y) = (i % level_size as usize, i / level_size as usize);
                assert_eq!(
                    px,
                    pixels[(y / factor) * 4 + x / factor],
                    "level {level_size}, ({x}, {y})"
                );
            }
        }
    }

    fn coverage(rgba: &[u8], cutoff: u8) -> f32 {
        let n = rgba.len() / 4;
        rgba.chunks_exact(4).filter(|p| p[3] >= cutoff).count() as f32 / n as f32
    }

    #[test]
    fn mips_keep_alpha_coverage_of_scattered_holes() {
        // Leaf-like noise: 40 % of the texels are opaque. Plain averaging pulls the small levels
        // towards alpha 0.4, and the alpha test then removes almost everything.
        let size = 64u32;
        let mut seed = 12345u32;
        let rgba: Vec<u8> = (0..size * size)
            .flat_map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                [40, 120, 30, if (seed >> 8) % 100 < 40 { 255 } else { 0 }]
            })
            .collect();
        let full = coverage(&rgba, 128);

        // Plain mipmaps for comparison: threshold 0 keeps every scale at 1
        let plain = coverage_preserving_mips(size, &rgba, false, 0.0);
        let levels = coverage_preserving_mips(size, &rgba, false, 0.5);
        assert_eq!(levels.len(), size.ilog2() as usize);
        for ((level_size, level), (_, plain)) in levels.iter().zip(&plain).filter(|((s, _), _)| *s >= 4) {
            let (c, c_plain) = (coverage(level, 128), coverage(plain, 128));
            // Binary alpha averages to few values, so only some coverages are reachable at the upper levels
            let msg = format!("{level_size}x{level_size}: coverage {c}, plain {c_plain}, full size {full}");
            assert!(
                (c - full).abs() <= (c_plain - full).abs() && (c - full).abs() <= 0.15,
                "{msg}"
            );
            // Opaque texels keep their color, transparent ones do not darken it
            assert!(
                level
                    .chunks_exact(4)
                    .filter(|p| p[3] > 0)
                    .all(|p| p[..3] == [40, 120, 30])
            );
        }
    }

    #[test]
    fn mips_of_upscaled_pixel_art_keep_alpha() {
        // Each texel of an 8x8 checkerboard covers 4x4 texels: the first two levels are exact
        let size = 32u32;
        let rgba: Vec<u8> = (0..size * size)
            .flat_map(|i| {
                let (x, y) = (i % size / 4, i / size / 4);
                [200, 200, 200, if (x + y) % 2 == 0 { 255 } else { 0 }]
            })
            .collect();
        let levels = coverage_preserving_mips(size, &rgba, false, 0.5);
        for (_, level) in &levels[..2] {
            assert!(level.chunks_exact(4).all(|p| p[3] == 0 || p[3] == 255));
            assert_eq!(coverage(level, 128), 0.5);
        }
    }
}
