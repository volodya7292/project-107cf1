use crate::Instance;
use crate::utils;
use ash::vk;
use common::log::{error, info, warn};
use common::parking_lot::Mutex;
use raw_window_handle::{HasWindowHandle, RawWindowHandle};
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_void};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

pub(crate) const VK_API_VERSION: u32 = vk::API_VERSION_1_2;

static VALIDATION_ERROR_COUNT: AtomicUsize = AtomicUsize::new(0);
static VALIDATION_ABORT_ON_ERROR: AtomicBool = AtomicBool::new(true);
static VALIDATION_ERRORS: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// `VkLayerSettingEXT` from VK_EXT_layer_settings (not in ash 0.37).
#[repr(C)]
struct LayerSettingEXT {
    layer_name: *const c_char,
    setting_name: *const c_char,
    ty: i32,
    value_count: u32,
    values: *const c_void,
}

/// `VkLayerSettingsCreateInfoEXT` from VK_EXT_layer_settings (not in ash 0.37).
#[repr(C)]
struct LayerSettingsCreateInfoEXT {
    s_type: vk::StructureType,
    p_next: *const c_void,
    setting_count: u32,
    settings: *const LayerSettingEXT,
}

unsafe impl vk::ExtendsInstanceCreateInfo for LayerSettingsCreateInfoEXT {}

const STRUCTURE_TYPE_LAYER_SETTINGS_CREATE_INFO_EXT: vk::StructureType =
    vk::StructureType::from_raw(1000496000);
const LAYER_SETTING_TYPE_BOOL32_EXT: i32 = 0;

#[derive(Debug, Default, Clone, Copy)]
pub struct InstanceConfig {
    pub enable_validation: bool,
    pub enable_sync_validation: bool,
    pub enable_best_practices: bool,
    pub enable_headless_surface: bool,
}

pub fn validation_error_count() -> usize {
    VALIDATION_ERROR_COUNT.load(Ordering::SeqCst)
}

pub fn reset_validation_error_count() {
    VALIDATION_ERROR_COUNT.store(0, Ordering::SeqCst);
    VALIDATION_ERRORS.lock().clear();
}

pub fn take_validation_errors() -> Vec<String> {
    std::mem::take(&mut *VALIDATION_ERRORS.lock())
}

pub fn set_validation_abort_on_error(abort: bool) {
    VALIDATION_ABORT_ON_ERROR.store(abort, Ordering::SeqCst);
}

#[derive(Debug)]
pub enum InstanceError {
    AshError(ash::LoadingError),
    VkError(vk::Result),
}

impl From<ash::LoadingError> for InstanceError {
    fn from(err: ash::LoadingError) -> Self {
        InstanceError::AshError(err)
    }
}

impl From<vk::Result> for InstanceError {
    fn from(err: vk::Result) -> Self {
        InstanceError::VkError(err)
    }
}

pub struct Entry {
    pub(crate) ash_entry: ash::Entry,
}

fn vk_debug_callback_filter(message_type: vk::DebugUtilsMessageTypeFlagsEXT, msg: &str) -> bool {
    if message_type == vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE
        && msg.contains("CoreValidation-Shader-OutputNotConsumed")
    {
        return false;
    }

    if message_type == vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
        && msg.contains("Metal does not support disabling primitive restart")
    {
        return false;
    }

    true
}

unsafe extern "system" fn vk_debug_callback(
    message_severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    message_type: vk::DebugUtilsMessageTypeFlagsEXT,
    p_callback_data: *const vk::DebugUtilsMessengerCallbackDataEXT,
    _p_user_data: *mut c_void,
) -> vk::Bool32 {
    let _ = std::panic::catch_unwind(|| unsafe {
        if p_callback_data.is_null() {
            return;
        }
        let p_message = (*p_callback_data).p_message;
        if p_message.is_null() {
            return;
        }
        let msg = CStr::from_ptr(p_message).to_string_lossy();

        if !vk_debug_callback_filter(message_type, &msg) {
            return;
        }

        let msg_type = match message_type {
            vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION => "VAL",
            vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE => "PERF",
            _ => "",
        };

        match message_severity {
            vk::DebugUtilsMessageSeverityFlagsEXT::WARNING => {
                warn!(target: "vulkan", "[{}] {:?}", msg_type, msg)
            }
            vk::DebugUtilsMessageSeverityFlagsEXT::ERROR => {
                VALIDATION_ERROR_COUNT.fetch_add(1, Ordering::SeqCst);
                VALIDATION_ERRORS.lock().push(format!("[{}] {}", msg_type, msg));
                error!(target: "vulkan", "[{}] {:?}", msg_type, msg);
                if VALIDATION_ABORT_ON_ERROR.load(Ordering::SeqCst)
                    && !env_flag("VKW_VALIDATION_CONTINUE")
                {
                    error!(
                        target: "vulkan",
                        "Aborting due to Vulkan validation error (set VKW_VALIDATION_CONTINUE=1 to continue)."
                    );
                    std::process::abort();
                }
            }
            _ => info!(target: "vulkan", "[{}] {:?}", msg_type, msg),
        }
    });

    vk::FALSE
}

/// True if the environment variable is set to anything except "" or "0".
fn env_flag(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| !v.is_empty() && v != "0")
}

pub fn enumerate_required_window_extensions(
    window_handle: &dyn HasWindowHandle,
) -> Result<Vec<String>, vk::Result> {
    let extensions = match window_handle.window_handle().unwrap().as_raw() {
        RawWindowHandle::Win32(_) => {
            const WINDOWS_EXTS: [&CStr; 2] = [
                ash::extensions::khr::Surface::name(),
                ash::extensions::khr::Win32Surface::name(),
            ];
            &WINDOWS_EXTS
        }
        RawWindowHandle::Wayland(_) => {
            const WAYLAND_EXTS: [&CStr; 2] = [
                ash::extensions::khr::Surface::name(),
                ash::extensions::khr::WaylandSurface::name(),
            ];
            &WAYLAND_EXTS
        }
        RawWindowHandle::Xlib(_) => {
            const XLIB_EXTS: [&CStr; 2] = [
                ash::extensions::khr::Surface::name(),
                ash::extensions::khr::XlibSurface::name(),
            ];
            &XLIB_EXTS
        }
        RawWindowHandle::Xcb(_) => {
            const XCB_EXTS: [&CStr; 2] = [
                ash::extensions::khr::Surface::name(),
                ash::extensions::khr::XcbSurface::name(),
            ];
            &XCB_EXTS
        }
        RawWindowHandle::AppKit(_) => {
            const MACOS_EXTS: [&CStr; 2] = [
                ash::extensions::khr::Surface::name(),
                ash::extensions::ext::MetalSurface::name(),
            ];
            &MACOS_EXTS
        }
        _ => return Err(vk::Result::ERROR_EXTENSION_NOT_PRESENT),
    };

    Ok(extensions
        .iter()
        .map(|&name| String::from(name.to_str().unwrap()))
        .collect())
}

impl Entry {
    pub fn new() -> Result<Arc<Entry>, ash::LoadingError> {
        Ok(Arc::new(Entry {
            ash_entry: unsafe { ash::Entry::load()? },
        }))
    }

    fn enumerate_instance_layer_names(&self) -> Result<Vec<String>, vk::Result> {
        Ok(self
            .ash_entry
            .enumerate_instance_layer_properties()?
            .iter()
            .map(|layer| unsafe { utils::c_ptr_to_string(layer.layer_name.as_ptr()) })
            .collect())
    }

    fn enumerate_instance_extension_names(&self) -> Result<Vec<String>, vk::Result> {
        Ok(self
            .ash_entry
            .enumerate_instance_extension_properties(None)?
            .iter()
            .map(|ext| unsafe { utils::c_ptr_to_string(ext.extension_name.as_ptr()) })
            .collect())
    }

    fn enumerate_layer_extension_names(&self, layer_name: &CStr) -> Result<Vec<String>, vk::Result> {
        Ok(self
            .ash_entry
            .enumerate_instance_extension_properties(Some(layer_name))?
            .iter()
            .map(|ext| unsafe { utils::c_ptr_to_string(ext.extension_name.as_ptr()) })
            .collect())
    }

    pub fn create_instance(
        self: &Arc<Self>,
        app_name: &str,
        window: Option<&dyn HasWindowHandle>,
    ) -> Result<Arc<Instance>, InstanceError> {
        self.create_instance_with_config(
            app_name,
            window,
            InstanceConfig {
                enable_validation: cfg!(debug_assertions),
                enable_sync_validation: env_flag("VKW_SYNC_VALIDATION"),
                enable_best_practices: env_flag("VKW_BEST_PRACTICES"),
                ..Default::default()
            },
        )
    }

    pub fn create_instance_with_config(
        self: &Arc<Self>,
        app_name: &str,
        window: Option<&dyn HasWindowHandle>,
        config: InstanceConfig,
    ) -> Result<Arc<Instance>, InstanceError> {
        let want_validation =
            config.enable_validation || config.enable_sync_validation || config.enable_best_practices;

        let c_app_name = CString::new(app_name).unwrap();
        let c_engine_name = CString::new("VULKAN").unwrap();
        let app_info = vk::ApplicationInfo::builder()
            .application_name(c_app_name.as_c_str())
            .engine_name(c_engine_name.as_c_str())
            .api_version(VK_API_VERSION);

        let required_extensions =
            window.map_or(Ok(vec![]), |window| enumerate_required_window_extensions(window))?;
        let available_layers = self.enumerate_instance_layer_names()?;
        let mut available_extensions = self.enumerate_instance_extension_names()?;

        let required_layers: Vec<&str> = vec![];
        let mut preferred_layers: Vec<&str> = vec![];
        let mut required_extensions: Vec<&str> = required_extensions.iter().map(|a| a.as_ref()).collect();
        let mut preferred_extensions: Vec<&str> =
            vec!["VK_KHR_portability_enumeration", "VK_EXT_layer_settings"];

        if want_validation {
            preferred_layers.push("VK_LAYER_KHRONOS_validation");
            required_extensions.push("VK_EXT_debug_utils");
        } else {
            // Labels of command buffer regions name the passes in GPU profilers
            preferred_extensions.push("VK_EXT_debug_utils");
        }
        if config.enable_headless_surface {
            preferred_extensions.push("VK_EXT_headless_surface");
        }
        required_extensions.push("VK_KHR_surface");

        // Filter layers
        let mut enabled_layers = utils::filter_names(&available_layers, &required_layers, true).unwrap();
        enabled_layers.extend(utils::filter_names(&available_layers, &preferred_layers, false).unwrap());
        let enabled_layers_raw: Vec<*const c_char> =
            enabled_layers.iter().map(|name| name.as_ptr()).collect();

        let validation_layer_name = CString::new("VK_LAYER_KHRONOS_validation").unwrap();
        let validation_layer_enabled = enabled_layers.contains(&validation_layer_name);

        if want_validation && !validation_layer_enabled {
            warn!(target: "vulkan", "VK_LAYER_KHRONOS_validation is not available; Vulkan validation disabled");
        }

        // Query extensions provided by the validation layer (e.g. VK_EXT_validation_features)
        let mut validation_enables: Vec<vk::ValidationFeatureEnableEXT> = Vec::new();
        if validation_layer_enabled {
            if let Ok(layer_exts) = self.enumerate_layer_extension_names(&validation_layer_name) {
                for ext in layer_exts {
                    if !available_extensions.contains(&ext) {
                        available_extensions.push(ext);
                    }
                }
            }
            if config.enable_sync_validation {
                validation_enables.push(vk::ValidationFeatureEnableEXT::SYNCHRONIZATION_VALIDATION);
            }
            if config.enable_best_practices {
                validation_enables.push(vk::ValidationFeatureEnableEXT::BEST_PRACTICES);
            }
            if !validation_enables.is_empty() {
                preferred_extensions.push("VK_EXT_validation_features");
            }
        }

        // Filter extensions
        let mut enabled_extensions =
            utils::filter_names(&available_extensions, &required_extensions, true).unwrap();
        enabled_extensions
            .extend(utils::filter_names(&available_extensions, &preferred_extensions, false).unwrap());
        let enabled_extensions_raw: Vec<*const c_char> =
            enabled_extensions.iter().map(|name| name.as_ptr()).collect();

        let validation_features_enabled = !validation_enables.is_empty()
            && enabled_extensions.contains(&CString::new("VK_EXT_validation_features").unwrap());
        if validation_features_enabled {
            info!(target: "vulkan", "Validation features enabled: {:?}", validation_enables);
        } else if !validation_enables.is_empty() {
            warn!(target: "vulkan", "VK_EXT_validation_features is not available; {:?} disabled", validation_enables);
        }
        let layer_settings_enabled =
            enabled_extensions.contains(&CString::new("VK_EXT_layer_settings").unwrap());
        let headless_surface_enabled =
            enabled_extensions.contains(&CString::new("VK_EXT_headless_surface").unwrap());

        // Infos
        let mut info = vk::InstanceCreateInfo::builder()
            .application_info(&app_info)
            .enabled_layer_names(&enabled_layers_raw)
            .enabled_extension_names(&enabled_extensions_raw);

        if enabled_extensions.contains(&CString::new("VK_KHR_portability_enumeration").unwrap()) {
            info = info.flags(vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR);
        }

        let mut debug_msg_info = vk::DebugUtilsMessengerCreateInfoEXT::builder()
            .message_severity(
                vk::DebugUtilsMessageSeverityFlagsEXT::VERBOSE
                    | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING
                    | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR,
            )
            .message_type(
                vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                    | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
            )
            .pfn_user_callback(Some(vk_debug_callback));

        let mut validation_features = vk::ValidationFeaturesEXT::builder()
            .enabled_validation_features(&validation_enables);

        // MoltenVK encodes Metal commands inside vkQueueSubmit on the calling thread by default,
        // including the wait for the next drawable. Asynchronous submits move that to its own thread.
        let sync_submits_value: vk::Bool32 = vk::FALSE;
        let layer_settings = [LayerSettingEXT {
            layer_name: c"MoltenVK".as_ptr(),
            setting_name: c"MVK_CONFIG_SYNCHRONOUS_QUEUE_SUBMITS".as_ptr(),
            ty: LAYER_SETTING_TYPE_BOOL32_EXT,
            value_count: 1,
            values: (&sync_submits_value as *const vk::Bool32).cast(),
        }];
        let mut layer_settings_info = LayerSettingsCreateInfoEXT {
            s_type: STRUCTURE_TYPE_LAYER_SETTINGS_CREATE_INFO_EXT,
            p_next: std::ptr::null(),
            setting_count: layer_settings.len() as u32,
            settings: layer_settings.as_ptr(),
        };

        // Push extension structures
        if layer_settings_enabled {
            info = info.push_next(&mut layer_settings_info);
        }
        if want_validation {
            info = info.push_next(&mut debug_msg_info);
        }
        if validation_features_enabled {
            info = info.push_next(&mut validation_features);
        }

        let native_instance = unsafe { self.ash_entry.create_instance(&info, None)? };

        // Init DebugUtils extension & create DebugUtilsMessenger
        let debug_utils_enabled = enabled_extensions.contains(&CString::new("VK_EXT_debug_utils").unwrap());
        let (debug_utils_ext, debug_utils_messenger) = if want_validation {
            let debug_utils = ash::extensions::ext::DebugUtils::new(&self.ash_entry, &native_instance);
            let debug_utils_messenger =
                match unsafe { debug_utils.create_debug_utils_messenger(&debug_msg_info, None) } {
                    Ok(messenger) => messenger,
                    Err(err) => {
                        unsafe { native_instance.destroy_instance(None) };
                        return Err(err.into());
                    }
                };
            (Some(debug_utils), Some(debug_utils_messenger))
        } else if debug_utils_enabled {
            let debug_utils = ash::extensions::ext::DebugUtils::new(&self.ash_entry, &native_instance);
            (Some(debug_utils), None)
        } else {
            (None, None)
        };

        // Init Surface extension
        let surface_khr = ash::extensions::khr::Surface::new(&self.ash_entry, &native_instance);

        Ok(Arc::new(Instance {
            entry: Arc::clone(self),
            native: native_instance,
            debug_utils_ext,
            debug_utils_messenger,
            surface_khr,
            validation_layer_enabled,
            sync_validation_enabled: validation_features_enabled && config.enable_sync_validation,
            headless_surface_enabled,
        }))
    }
}
