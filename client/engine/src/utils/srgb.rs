//! Conversions between sRGB-encoded and linear color values.

/// Gamma used throughout the engine to approximate the sRGB transfer function.
pub const GAMMA: f32 = 2.2;

/// Converts the color channels of an RGBA8 image from sRGB encoding to linear values; alpha is kept.
/// Texture atlases are UNORM and shaders compute in linear space, so color textures must hold
/// linear values.
pub fn srgb_to_linear_rgba8(rgba: &[u8]) -> Vec<u8> {
    let lut: [u8; 256] = std::array::from_fn(|i| ((i as f32 / 255.0).powf(GAMMA) * 255.0).round() as u8);
    rgba.chunks_exact(4)
        .flat_map(|p| [lut[p[0] as usize], lut[p[1] as usize], lut[p[2] as usize], p[3]])
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_colors_and_keeps_alpha() {
        let linear = srgb_to_linear_rgba8(&[0, 255, 128, 77, 188, 64, 32, 0]);
        // Black, white and alpha are unchanged; mid gray becomes much darker
        assert_eq!(&linear[..4], &[0, 255, 56, 77]);
        assert_eq!(linear[7], 0);
        assert!(linear[4] < 188 && linear[5] < 64 && linear[6] < 32);
        assert!(linear[4] > linear[5] && linear[5] > linear[6]);
    }
}
