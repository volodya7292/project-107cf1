use crate::module::main_renderer::constants::MAX_FRAMES_IN_FLIGHT;
use common::glm::U32Vec2;

#[derive(Copy, Clone)]
pub enum TextureQuality {
    STANDARD = 128,
    HIGH = 256,
}

#[derive(Copy, Clone, Eq, PartialEq)]
pub enum FPSLimit {
    VSync,
    /// No vsync and no frame cap.
    Unlimited,
    /// No vsync, the CPU sleeps to hold this many frames per second.
    Limit(u32),
}

/// Renderer settings that can be changed at runtime with `MainRenderer::set_settings`.
#[derive(Copy, Clone)]
pub struct Settings {
    pub fps_limit: FPSLimit,
    pub prefer_triple_buffering: bool,
    /// Scene resolution relative to the surface, in `MIN_RENDER_SCALE..=1.0`. The scene is
    /// upscaled bilinearly; the UI overlay always renders at full resolution.
    pub render_scale: f32,
    /// How many frames the CPU may record ahead of the GPU, in `1..=MAX_FRAMES_IN_FLIGHT`.
    /// 1 makes the CPU wait for each frame.
    pub frames_in_flight: u32,
}

pub const MIN_RENDER_SCALE: f32 = 0.25;

impl Default for Settings {
    fn default() -> Self {
        Self {
            fps_limit: FPSLimit::VSync,
            prefer_triple_buffering: true,
            render_scale: 1.0,
            frames_in_flight: MAX_FRAMES_IN_FLIGHT as u32,
        }
    }
}

/// Texture atlas settings, fixed at startup: changing them would require rebuilding the atlases.
#[derive(Copy, Clone)]
pub struct TextureSettings {
    pub mipmaps: bool,
    pub quality: TextureQuality,
    pub max_anisotropy: f32,
}

impl Default for TextureSettings {
    fn default() -> Self {
        Self {
            mipmaps: true,
            quality: TextureQuality::STANDARD,
            max_anisotropy: 1.0,
        }
    }
}

impl Settings {
    /// Clamps the values to their valid ranges.
    pub(super) fn clamped(mut self) -> Self {
        self.render_scale = self.render_scale.clamp(MIN_RENDER_SCALE, 1.0);
        self.frames_in_flight = self.frames_in_flight.clamp(1, MAX_FRAMES_IN_FLIGHT as u32);
        self
    }

    /// Whether switching from `self` to `other` needs a new swapchain (present mode or image count).
    pub(super) fn swapchain_differs(&self, other: &Settings) -> bool {
        (self.fps_limit == FPSLimit::VSync) != (other.fps_limit == FPSLimit::VSync)
            || self.prefer_triple_buffering != other.prefer_triple_buffering
    }
}

/// Scene render size for a surface size and a render scale (at least 1x1).
pub(super) fn scaled_render_size(surface_size: U32Vec2, render_scale: f32) -> U32Vec2 {
    surface_size.map(|v| ((v as f32 * render_scale).round() as u32).max(1))
}
