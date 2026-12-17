use crate::FORMAT_SIZES;
use crate::adapter::{Adapter, QueueId};
use crate::entry::VK_API_VERSION;
#[cfg(target_os = "macos")]
use crate::platform::metal;
use crate::{Entry, format, surface::Surface, utils};
use ash::vk;
use raw_window_handle::{HasDisplayHandle, HasWindowHandle, RawDisplayHandle, RawWindowHandle};
use std::ptr::addr_of_mut;
use std::sync::Arc;
use std::{collections::HashMap, os::raw::c_void};

pub struct Instance {
    pub(crate) entry: Arc<Entry>,
    pub(crate) native: ash::Instance,
    pub(crate) debug_utils_ext: Option<ash::extensions::ext::DebugUtils>,
    pub(crate) debug_utils_messenger: Option<vk::DebugUtilsMessengerEXT>,
    pub(crate) surface_khr: ash::extensions::khr::Surface,
    pub(crate) validation_layer_enabled: bool,
    pub(crate) sync_validation_enabled: bool,
    pub(crate) headless_surface_enabled: bool,
}

impl Instance {
    pub fn is_validation_layer_enabled(&self) -> bool {
        self.validation_layer_enabled
    }

    pub fn is_sync_validation_enabled(&self) -> bool {
        self.sync_validation_enabled
    }

    pub fn is_headless_surface_enabled(&self) -> bool {
        self.headless_surface_enabled
    }

    pub fn create_headless_surface(self: &Arc<Self>) -> Result<Arc<Surface>, vk::Result> {
        if !self.headless_surface_enabled {
            return Err(vk::Result::ERROR_EXTENSION_NOT_PRESENT);
        }
        let headless_fn = ash::extensions::ext::HeadlessSurface::new(&self.entry.ash_entry, &self.native);
        let create_info = vk::HeadlessSurfaceCreateInfoEXT::builder();
        let native = unsafe { headless_fn.create_headless_surface(&create_info, None)? };
        Ok(Arc::new(Surface {
            instance: Arc::clone(self),
            native,
        }))
    }
    pub fn create_surface<H>(self: &Arc<Self>, window: &H) -> Result<Arc<Surface>, vk::Result>
    where
        H: HasWindowHandle + HasDisplayHandle,
    {
        let window_handle = window.window_handle().unwrap();
        let surface = match window_handle.as_raw() {
            RawWindowHandle::Win32(handle) => {
                let surface_desc = vk::Win32SurfaceCreateInfoKHR::builder()
                    .hinstance(handle.hinstance.unwrap().get() as *const _)
                    .hwnd(handle.hwnd.get() as *const _);
                let surface_fn = ash::extensions::khr::Win32Surface::new(&self.entry.ash_entry, &self.native);
                unsafe { surface_fn.create_win32_surface(&surface_desc, None) }
            }
            RawWindowHandle::Wayland(handle) => {
                let display = if let RawDisplayHandle::Wayland(display_handle) =
                    window.display_handle().unwrap().as_raw()
                {
                    display_handle
                } else {
                    unreachable!()
                };
                let surface_desc = vk::WaylandSurfaceCreateInfoKHR::builder()
                    .display(display.display.as_ptr())
                    .surface(handle.surface.as_ptr());
                let surface_fn =
                    ash::extensions::khr::WaylandSurface::new(&self.entry.ash_entry, &self.native);
                unsafe { surface_fn.create_wayland_surface(&surface_desc, None) }
            }
            RawWindowHandle::Xlib(handle) => {
                let display = if let RawDisplayHandle::Xlib(display_handle) =
                    window.display_handle().unwrap().as_raw()
                {
                    display_handle
                } else {
                    unreachable!()
                };
                let surface_desc = vk::XlibSurfaceCreateInfoKHR::builder()
                    .dpy(display.display.unwrap().as_ptr() as *mut _)
                    .window(handle.window);
                let surface_fn = ash::extensions::khr::XlibSurface::new(&self.entry.ash_entry, &self.native);
                unsafe { surface_fn.create_xlib_surface(&surface_desc, None) }
            }
            RawWindowHandle::Xcb(handle) => {
                let display = if let RawDisplayHandle::Xcb(display_handle) =
                    window.display_handle().unwrap().as_raw()
                {
                    display_handle
                } else {
                    unreachable!()
                };
                let surface_desc = vk::XcbSurfaceCreateInfoKHR::builder()
                    .connection(display.connection.unwrap().as_ptr())
                    .window(handle.window.get());
                let surface_fn = ash::extensions::khr::XcbSurface::new(&self.entry.ash_entry, &self.native);
                unsafe { surface_fn.create_xcb_surface(&surface_desc, None) }
            }
            #[cfg(target_os = "macos")]
            RawWindowHandle::AppKit(handle) => {
                let layer = unsafe { metal::metal_layer_from_handle(handle) };
                let layer = match layer {
                    metal::Layer::Allocated(layer) | metal::Layer::Existing(layer) => layer as *mut _,
                    _ => return Err(vk::Result::ERROR_INITIALIZATION_FAILED),
                };

                let surface_desc = vk::MetalSurfaceCreateInfoEXT::builder().layer(layer);
                let surface_fn = ash::extensions::ext::MetalSurface::new(&self.entry.ash_entry, &self.native);
                unsafe { surface_fn.create_metal_surface(&surface_desc, None) }
            }
            _ => Err(vk::Result::ERROR_EXTENSION_NOT_PRESENT), // not supported
        };

        Ok(Arc::new(Surface {
            instance: Arc::clone(self),
            native: surface?,
        }))
    }

    fn enumerate_device_extension_names(
        &self,
        p_device: vk::PhysicalDevice,
    ) -> Result<Vec<String>, vk::Result> {
        Ok(
            unsafe { self.native.enumerate_device_extension_properties(p_device) }?
                .iter()
                .map(|ext| unsafe { utils::c_ptr_to_string(ext.extension_name.as_ptr()) })
                .collect(),
        )
    }

    pub fn enumerate_adapters(
        self: &Arc<Self>,
        surface: Option<&Arc<Surface>>,
    ) -> Result<Vec<Arc<Adapter>>, vk::Result> {
        let physical_devices = unsafe { self.native.enumerate_physical_devices()? };
        let mut adapters = Vec::<Arc<Adapter>>::new();

        'g: for p_device in physical_devices {
            let props = unsafe { self.native.get_physical_device_properties(p_device) };

            if vk::api_version_major(props.api_version) != vk::api_version_major(VK_API_VERSION)
                || vk::api_version_minor(props.api_version) < vk::api_version_minor(VK_API_VERSION)
            {
                continue;
            }

            let mut driver_props = vk::PhysicalDeviceDriverProperties::default();
            let mut props2 = vk::PhysicalDeviceProperties2::builder().push_next(&mut driver_props);
            unsafe { self.native.get_physical_device_properties2(p_device, &mut props2) };
            let driver_name = unsafe { utils::c_ptr_to_string(driver_props.driver_name.as_ptr()) };

            // Check queue families
            // ------------------------------------------------------------------------------------
            let queue_families = unsafe { self.native.get_physical_device_queue_family_properties(p_device) };

            let mut graphics_queue_id = QueueId::null();
            let mut compute_queue_id = QueueId::null();
            let mut transfer_queue_id = QueueId::null();
            let mut present_queue_id = QueueId::null();

            for (i, fam_prop) in queue_families.iter().enumerate() {
                // Check for present usage

                let surface_supported = if let Some(surface) = surface {
                    unsafe {
                        self.surface_khr
                            .get_physical_device_surface_support(p_device, i as u32, surface.native)
                            .unwrap()
                    }
                } else {
                    false
                };
                let max_queue_idx = fam_prop.queue_count - 1;

                if surface_supported && present_queue_id.family_index == u32::MAX {
                    present_queue_id.family_index = i as u32;
                    present_queue_id.index = 0;
                }

                // Seek different family for each queue type for maximum parallelism
                if fam_prop.queue_flags.contains(vk::QueueFlags::GRAPHICS) {
                    if graphics_queue_id.family_index == u32::MAX {
                        graphics_queue_id.family_index = i as u32;
                        graphics_queue_id.index = 0;

                        compute_queue_id.family_index = i as u32;
                        compute_queue_id.index = 1.min(max_queue_idx);

                        transfer_queue_id.family_index = i as u32;
                        transfer_queue_id.index = 2.min(max_queue_idx);
                    }
                } else if fam_prop.queue_flags.contains(vk::QueueFlags::COMPUTE) {
                    compute_queue_id.family_index = i as u32;
                    compute_queue_id.index = 0;

                    transfer_queue_id.family_index = i as u32;
                    transfer_queue_id.index = 1.min(max_queue_idx);
                } else if fam_prop.queue_flags.contains(vk::QueueFlags::TRANSFER) {
                    transfer_queue_id.family_index = i as u32;
                    transfer_queue_id.index = 0;
                }
            }

            if graphics_queue_id.family_index == u32::MAX
                || (present_queue_id.family_index == u32::MAX && surface.is_some())
            {
                continue;
            }

            let queue_ids = [
                graphics_queue_id,
                compute_queue_id,
                transfer_queue_id,
                present_queue_id,
            ];

            // Check extensions
            // ------------------------------------------------------------------------------------
            let available_extensions = self.enumerate_device_extension_names(p_device).unwrap();
            let required_extensions = ["VK_KHR_swapchain", "VK_KHR_dynamic_rendering"];
            let mut preferred_extensions = vec!["VK_KHR_portability_subset"];

            if cfg!(debug_assertions) {
                preferred_extensions.push("VK_KHR_shader_non_semantic_info");
            }

            let enabled_extensions_res =
                utils::filter_names(&available_extensions, &required_extensions, true);
            if enabled_extensions_res.is_err() {
                continue;
            }
            let mut enabled_extensions = enabled_extensions_res.unwrap();
            enabled_extensions
                .extend(utils::filter_names(&available_extensions, &preferred_extensions, false).unwrap());

            // Check features
            // ------------------------------------------------------------------------------------
            let mut available_dyn_render_features = vk::PhysicalDeviceDynamicRenderingFeaturesKHR::default();

            let mut available_vulkan12_features = vk::PhysicalDeviceVulkan12Features::default();
            available_vulkan12_features.p_next = addr_of_mut!(available_dyn_render_features) as *mut c_void;

            let mut available_features2 = vk::PhysicalDeviceFeatures2 {
                p_next: addr_of_mut!(available_vulkan12_features) as *mut c_void,
                ..Default::default()
            };
            unsafe {
                self.native
                    .get_physical_device_features2(p_device, &mut available_features2)
            };
            let available_features = available_features2.features;

            let mut enabled_features = vk::PhysicalDeviceFeatures::default();
            let mut enabled_vulkan12_features = vk::PhysicalDeviceVulkan12Features::default();
            let mut enabled_dyn_render_features = vk::PhysicalDeviceDynamicRenderingFeaturesKHR::default();

            macro_rules! require_features {
                ($available: ident, $to_set: ident, $($name: ident),+) => {
                    $(
                        if $available.$name == 0 {
                            continue;
                        } else {
                            $to_set.$name = vk::TRUE;
                        }
                    )*
                };
            }

            require_features!(
                available_features,
                enabled_features,
                sampler_anisotropy,
                independent_blend,
                fragment_stores_and_atomics,
                shader_uniform_buffer_array_dynamic_indexing,
                shader_sampled_image_array_dynamic_indexing,
                shader_storage_buffer_array_dynamic_indexing,
                shader_storage_image_array_dynamic_indexing,
                texture_compression_bc
            );
            require_features!(
                available_vulkan12_features,
                enabled_vulkan12_features,
                timeline_semaphore,
                storage_buffer8_bit_access,
                shader_int8,
                scalar_block_layout,
                descriptor_binding_partially_bound,
                runtime_descriptor_array
            );
            require_features!(
                available_dyn_render_features,
                enabled_dyn_render_features,
                dynamic_rendering
            );

            // Check formats
            // ------------------------------------------------------------------------------------

            // Buffer formats
            for (format, feature_bits) in format::BUFFER_FORMATS.iter() {
                let props = unsafe {
                    self.native
                        .get_physical_device_format_properties(p_device, format.0)
                };
                if !props.buffer_features.intersects(feature_bits.0) {
                    continue 'g;
                }
            }

            let depth_format_features = vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT
                | vk::FormatFeatureFlags::SAMPLED_IMAGE
                | vk::FormatFeatureFlags::TRANSFER_SRC
                | vk::FormatFeatureFlags::TRANSFER_DST;

            // Image formats
            for (format, feature_bits) in format::IMAGE_FORMATS.iter() {
                let props = unsafe {
                    self.native
                        .get_physical_device_format_properties(p_device, format.0)
                };
                if !props.optimal_tiling_features.contains(feature_bits.0) {
                    continue 'g;
                }
            }

            // Depth format
            {
                let props = unsafe {
                    self.native
                        .get_physical_device_format_properties(p_device, format::DEPTH_FORMAT.0)
                };
                if !props.optimal_tiling_features.contains(depth_format_features) {
                    continue 'g;
                }
            }

            let mut formats_props = HashMap::<vk::Format, vk::FormatProperties>::new();

            // Get properties for each format
            for (format, _size) in FORMAT_SIZES.iter() {
                let props = unsafe {
                    self.native
                        .get_physical_device_format_properties(p_device, format.0)
                };
                formats_props.insert(format.0, props);
            }

            adapters.push(Arc::new(Adapter {
                instance: Arc::clone(self),
                native: p_device,
                props,
                driver_name,
                enabled_extensions,
                features: enabled_features,
                vulkan12_features: enabled_vulkan12_features,
                queue_family_indices: queue_ids,
                formats_props,
            }));
        }

        Ok(adapters)
    }
}

impl Drop for Instance {
    fn drop(&mut self) {
        unsafe {
            if let (Some(debug_utils_ext), Some(messenger)) =
                (&self.debug_utils_ext, self.debug_utils_messenger)
            {
                debug_utils_ext.destroy_debug_utils_messenger(messenger, None);
            }
            self.native.destroy_instance(None);
        };
    }
}
