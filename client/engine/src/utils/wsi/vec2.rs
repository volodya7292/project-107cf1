use crate::utils::wsi::find_best_video_mode;
use common::glm;
use common::glm::{TVec2, Vec2};
use std::fmt::Debug;
use winit::window::Window;

pub trait WSINumber: Copy + PartialEq + Debug + 'static {}

impl WSINumber for u32 {}
impl WSINumber for f32 {}

pub struct WSizingInfo {
    ratio_x: f64,
    ratio_y: f64,
    /// Backing pixel density for the platform surface (CAMetalLayer.contentsScale).
    /// Always matches the compositor/panel 1:1 to avoid fractional resampling.
    backing_scale: f32,
    /// Effective UI pixels per logical unit (`backing_scale * ui_scale_multiplier`).
    scale_factor: f32,
}

impl WSizingInfo {
    pub fn get(window: &Window) -> Self {
        Self::get_with_ui_scale(window, 1.0)
    }

    pub fn get_with_ui_scale(window: &Window, ui_scale: f32) -> Self {
        let winit_sf = window.scale_factor();
        // In windowed mode on scaled Retina displays (e.g. macOS "More Space"),
        // WindowServer composites into the virtual 2x desktop framebuffer first and
        // downscales once at scanout. Rendering at the window's native backing scale
        // (ratio = 1.0) avoids double fractional resampling (1916 -> 2560 -> 1916).
        // In fullscreen mode, macOS can scan out the CAMetalLayer directly to the panel,
        // so matching native physical panel pixels (native / mon_size) gives exact 1:1 sharpness
        // while keeping identical physical UI/text size in both modes.
        let use_native_panel_ratio = window.fullscreen().is_some();
        let (ratio_x, ratio_y) = if use_native_panel_ratio {
            if let Some(monitor) = window.current_monitor() {
                let native_size = find_best_video_mode(&monitor).size();
                let mon_size = monitor.size();
                if mon_size.width > 0 && mon_size.height > 0 {
                    (
                        native_size.width as f64 / mon_size.width as f64,
                        native_size.height as f64 / mon_size.height as f64,
                    )
                } else {
                    (1.0, 1.0)
                }
            } else {
                (1.0, 1.0)
            }
        } else {
            (1.0, 1.0)
        };

        let backing_scale = (winit_sf * ratio_x) as f32;
        let ui_scale = ui_scale.clamp(0.5, 2.0);
        Self {
            ratio_x,
            ratio_y,
            backing_scale,
            scale_factor: backing_scale * ui_scale,
        }
    }
}

#[derive(Debug, Copy, Clone, PartialEq)]
pub struct WSIVec2<T: WSINumber> {
    real: TVec2<T>,
    backing_scale: f32,
    scale_factor: f32,
}

impl<T: WSINumber> WSIVec2<T> {
    pub fn backing_scale(&self) -> f32 {
        self.backing_scale
    }

    pub fn scale_factor(&self) -> f32 {
        self.scale_factor
    }

    pub fn real(&self) -> TVec2<T> {
        self.real
    }
}

impl WSIVec2<u32> {
    pub fn from_logical(logical: Vec2, window: &Window) -> WSIVec2<u32> {
        let sizing_info = WSizingInfo::get(window);
        let scale_factor = sizing_info.scale_factor;

        let real = logical * scale_factor;
        WSIVec2 {
            real: glm::vec2(real.x.round() as u32, real.y.round() as u32),
            backing_scale: sizing_info.backing_scale,
            scale_factor,
        }
    }

    pub fn from_raw(raw: (u32, u32), sizing_info: &WSizingInfo) -> Self {
        let real = glm::vec2(
            (raw.0 as f64 * sizing_info.ratio_x).round() as u32,
            (raw.1 as f64 * sizing_info.ratio_y).round() as u32,
        );
        Self {
            real,
            backing_scale: sizing_info.backing_scale,
            scale_factor: sizing_info.scale_factor,
        }
    }

    pub fn logical(&self) -> Vec2 {
        glm::convert::<_, Vec2>(self.real) / self.scale_factor
    }
}

impl WSIVec2<f32> {
    pub fn from_raw(raw: (f32, f32), sizing_info: &WSizingInfo) -> Self {
        WSIVec2 {
            real: glm::vec2(
                (raw.0 as f64 * sizing_info.ratio_x) as f32,
                (raw.1 as f64 * sizing_info.ratio_y) as f32,
            ),
            backing_scale: sizing_info.backing_scale,
            scale_factor: sizing_info.scale_factor,
        }
    }

    pub fn logical(&self) -> Vec2 {
        self.real / self.scale_factor
    }
}
