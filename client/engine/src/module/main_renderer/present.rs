use crate::module::main_renderer::settings::{FPSLimit, Settings};
use crate::utils::wsi::{WSISize, real_window_size};
use common::glm;
use common::glm::U32Vec2;
use std::sync::Arc;
use vk_wrapper::{Device, QueueType, Surface, Swapchain, SwapchainImage, swapchain};
use winit::window::Window;

pub(crate) enum SurfaceStatus {
    Ready,
    /// The swapchain was recreated with a new `surface_size`.
    Recreated,
    /// The surface has zero size: skip the frame.
    Unavailable,
}

/// Surface and swapchain state.
pub(crate) struct Presenter {
    surface: Arc<Surface>,
    swapchain: Option<Arc<Swapchain>>,
    surface_changed: bool,
    surface_size: U32Vec2,
    backing_scale: f32,
    scale_factor: f32,
}

impl Presenter {
    pub(crate) fn new(surface: Arc<Surface>, size: WSISize<u32>) -> Self {
        Self {
            surface,
            swapchain: None,
            surface_changed: false,
            surface_size: glm::convert_unchecked(size.real()),
            backing_scale: size.backing_scale(),
            scale_factor: size.scale_factor(),
        }
    }

    pub(crate) fn surface_size(&self) -> U32Vec2 {
        self.surface_size
    }

    pub(crate) fn scale_factor(&self) -> f32 {
        self.scale_factor
    }

    pub(crate) fn swapchain(&self) -> &Arc<Swapchain> {
        self.swapchain.as_ref().unwrap()
    }

    pub(crate) fn is_surface_valid(&self, device: &Device) -> bool {
        device.adapter().is_surface_valid(&self.surface).unwrap()
    }

    /// Recreates the swapchain if the surface has changed.
    pub(crate) fn update_swapchain(
        &mut self,
        device: &Arc<Device>,
        window: &Window,
        settings: &Settings,
    ) -> SurfaceStatus {
        if !self.surface_changed {
            return SurfaceStatus::Ready;
        }

        Surface::update(window, Some(self.backing_scale as f64)).unwrap();
        let surf_size = device.adapter().get_surface_size(&self.surface).unwrap();
        let surf_size = if surf_size.0 == u32::MAX || surf_size.1 == u32::MAX {
            let win_size = real_window_size(window).real();
            (win_size.x, win_size.y)
        } else {
            surf_size
        };
        if surf_size.0 == 0 || surf_size.1 == 0 {
            return SurfaceStatus::Unavailable;
        }
        self.surface_size = glm::vec2(surf_size.0, surf_size.1);

        // Ensure no in-flight presentation or GPU work still references the old swapchain.
        device.wait_idle().unwrap();

        self.swapchain = Some(Arc::new(
            device
                .create_swapchain(
                    &self.surface,
                    (self.surface_size.x, self.surface_size.y),
                    settings.fps_limit == FPSLimit::VSync,
                    if settings.prefer_triple_buffering { 3 } else { 2 },
                    self.swapchain.take(),
                )
                .unwrap(),
        ));

        self.surface_changed = false;
        SurfaceStatus::Recreated
    }

    /// Returns `None` if the surface is out of date; the swapchain is then recreated on the next frame.
    pub(crate) fn acquire(&mut self) -> Option<SwapchainImage> {
        let acquire_result = self.swapchain().acquire_image();

        match acquire_result {
            Ok((sw_image, suboptimal)) => {
                self.surface_changed |= suboptimal;
                Some(sw_image)
            }
            Err(swapchain::Error::IncompatibleSurface) => {
                self.surface_changed = true;
                None
            }
            _ => {
                acquire_result.unwrap();
                None
            }
        }
    }

    pub(crate) fn present(&mut self, device: &Device, sw_image: SwapchainImage) {
        let present_queue = device.get_queue(QueueType::Present);
        let present_result = present_queue.present(sw_image);

        match present_result {
            Ok(suboptimal) => {
                self.surface_changed |= suboptimal;
            }
            Err(swapchain::Error::IncompatibleSurface) => {
                self.surface_changed = true;
            }
            _ => {
                present_result.unwrap();
            }
        }
    }

    /// Recreates the swapchain on the next frame, e.g. to apply new present settings.
    pub(crate) fn invalidate_swapchain(&mut self) {
        self.surface_changed = true;
    }

    pub(crate) fn on_resize(&mut self, new_wsi_size: WSISize<u32>) {
        let new_surface_size = new_wsi_size.real();
        let new_backing_scale = new_wsi_size.backing_scale();
        if new_surface_size.x == 0 || new_surface_size.y == 0 {
            self.surface_changed = true;
            return;
        }

        let surface_needs_update = self.swapchain.is_none()
            || new_surface_size != self.surface_size
            || (new_backing_scale - self.backing_scale).abs() > 1e-4;

        self.backing_scale = new_backing_scale;
        self.scale_factor = new_wsi_size.scale_factor();

        // on_draw() takes the new surface size from the swapchain and derives the render size
        if surface_needs_update {
            self.surface_changed = true;
        }
    }
}
