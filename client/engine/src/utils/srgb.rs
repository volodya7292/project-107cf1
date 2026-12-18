//! Conversions between sRGB-encoded and linear color values.

/// Gamma used throughout the engine to approximate the sRGB transfer function.
pub const GAMMA: f32 = 2.2;

/// Linear value (0..=1) of an sRGB-encoded channel, with the exact sRGB curve that the GPU applies
/// when it samples an sRGB texture.
pub fn decode(v: u8) -> f32 {
    let v = v as f32 / 255.0;
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

/// sRGB-encoded channel of a linear value (0..=1); the inverse of [`decode`].
pub fn encode(linear: f32) -> u8 {
    let l = linear.clamp(0.0, 1.0);
    let v = if l <= 0.0031308 {
        l * 12.92
    } else {
        1.055 * l.powf(1.0 / 2.4) - 0.055
    };
    (v * 255.0).round() as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_inverts_decode() {
        for v in 0..=255u8 {
            assert_eq!(encode(decode(v)), v);
        }
        // Mid gray is much darker in linear values
        assert!((decode(128) - 0.216).abs() < 0.001);
    }
}
