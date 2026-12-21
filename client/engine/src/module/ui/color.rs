use crate::utils::srgb;
use common::glm::Vec4;

/// A linear RGBA color.
///
/// `r`, `g`, `b` are linear light values in `[0; inf)` (HDR allowed); `a` is opacity in `[0; 1]`.
/// Construct from sRGB values via [`Color::from_srgb*`] or [`Color::from_hex`], or directly from
/// linear values via [`Color::from_linear*`].
#[derive(Debug, Copy, Clone, Default, PartialEq)]
pub struct Color(Vec4);

impl Color {
    pub const TRANSPARENT: Color = Color::from_linear(0.0, 0.0, 0.0, 0.0);
    pub const BLACK: Color = Color::from_linear_rgb(0.0, 0.0, 0.0);
    pub const WHITE: Color = Color::from_linear_rgb(1.0, 1.0, 1.0);
    pub const DARK_RED: Color = Color::from_srgb_u8(179, 26, 26);

    /// Constructs from already-linear RGBA components.
    pub const fn from_linear(r: f32, g: f32, b: f32, a: f32) -> Self {
        Self(Vec4::new(r, g, b, a))
    }

    /// Constructs from already-linear RGB components with alpha `1.0`.
    pub const fn from_linear_rgb(r: f32, g: f32, b: f32) -> Self {
        Self::from_linear(r, g, b, 1.0)
    }

    /// Constructs from an already-linear RGBA `Vec4`.
    pub const fn from_linear_vec4(rgba: Vec4) -> Self {
        Self(rgba)
    }

    /// Converts sRGB-encoded float RGB components (`0..=1`) to linear, with alpha `1.0`.
    pub fn from_srgb(r: f32, g: f32, b: f32) -> Self {
        Self::from_srgba(r, g, b, 1.0)
    }

    /// Converts sRGB-encoded float RGB components (`0..=1`) to linear, keeping linear `a`.
    pub fn from_srgba(r: f32, g: f32, b: f32, a: f32) -> Self {
        Self::from_linear(srgb::decode_f32(r), srgb::decode_f32(g), srgb::decode_f32(b), a)
    }

    /// Converts an sRGB-encoded grayscale float (`0..=1`) to linear, with alpha `1.0`.
    pub fn from_srgb_gray(v: f32) -> Self {
        let lin = srgb::decode_f32(v);
        Self::from_linear(lin, lin, lin, 1.0)
    }

    /// Converts 8-bit sRGB RGB components to linear, with alpha `1.0`.
    pub const fn from_srgb_u8(r: u8, g: u8, b: u8) -> Self {
        Self::from_srgba_u8(r, g, b, 255)
    }

    /// Converts 8-bit sRGB RGB components to linear, with 8-bit linear alpha.
    pub const fn from_srgba_u8(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self::from_linear(
            srgb::decode(r),
            srgb::decode(g),
            srgb::decode(b),
            a as f32 / 255.0,
        )
    }

    /// Converts an 8-bit sRGB grayscale value to linear, with alpha `1.0`.
    pub const fn from_srgb_gray_u8(v: u8) -> Self {
        let lin = srgb::decode(v);
        Self::from_linear(lin, lin, lin, 1.0)
    }

    /// Converts an `0xRRGGBBAA` sRGB hex color to linear.
    pub const fn from_hex(hex: u32) -> Self {
        Self::from_srgba_u8(
            (hex >> 24 & 0xff) as u8,
            (hex >> 16 & 0xff) as u8,
            (hex >> 8 & 0xff) as u8,
            (hex & 0xff) as u8,
        )
    }

    pub const fn with_alpha(self, a: f32) -> Self {
        let [r, g, b, _] = self.0.data.0[0];
        Self::from_linear(r, g, b, a)
    }

    /// Scales linear RGB brightness without affecting alpha or shifting hue.
    pub const fn with_brightness(self, brightness: f32) -> Self {
        let [r, g, b, a] = self.0.data.0[0];
        Self::from_linear(r * brightness, g * brightness, b * brightness, a)
    }

    pub const fn alpha(&self) -> f32 {
        self.0.data.0[0][3]
    }

    /// Returns the raw linear RGBA components for GPU upload.
    pub const fn to_raw_linear(self) -> Vec4 {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn srgb_constructors_decode_once_and_match_hex() {
        let a = Color::from_hex(0x804020ff);
        let b = Color::from_srgb_u8(0x80, 0x40, 0x20);
        let c = Color::from_srgb(0x80 as f32 / 255.0, 0x40 as f32 / 255.0, 0x20 as f32 / 255.0);
        assert_eq!(a, b);
        for i in 0..4 {
            assert!((a.to_raw_linear()[i] - c.to_raw_linear()[i]).abs() < 1e-6);
        }
        assert!((a.to_raw_linear().x - srgb::decode(0x80)).abs() < 1e-7);
    }

    #[test]
    fn with_brightness_scales_linear_rgb_preserving_hue_and_alpha() {
        let base = Color::from_srgb(0.4, 0.8, 0.2).with_alpha(0.5);
        let brighter = base.with_brightness(3.0);
        assert_eq!(brighter.alpha(), 0.5);
        assert!((brighter.to_raw_linear().x - base.to_raw_linear().x * 3.0).abs() < 1e-6);
        assert!((brighter.to_raw_linear().y - base.to_raw_linear().y * 3.0).abs() < 1e-6);
        assert!((brighter.to_raw_linear().z - base.to_raw_linear().z * 3.0).abs() < 1e-6);
    }
}
