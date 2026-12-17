use crate::game::MainApp;
use common::log;
use serde::Deserialize;
use std::path::PathBuf;

const FILE_NAME: &str = "dev_config.yaml";

/// Optional developer settings from `dev_config.yaml` in the app data directory.
/// A missing file gives the defaults.
#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DevConfig {
    /// World to enter on startup, skipping the main menu.
    pub autoload_world: Option<String>,
    /// Prints averaged renderer CPU timings to stdout every few seconds.
    pub log_frame_timings: bool,
    /// Initial scene render scale (0.25..=1.0) instead of 1.0.
    pub render_scale: Option<f32>,
    /// Frames the CPU may record ahead of the GPU (1..=2) instead of 2. 1 is for A/B tests.
    pub frames_in_flight: Option<u32>,
    /// Vulkan driver by its `driverName` (e.g. `KosmicKrisp`) instead of MoltenVK.
    pub driver: Option<String>,
    /// Starts in fullscreen instead of a window.
    pub fullscreen: bool,
    /// Settings of the `render_scene_preview` test.
    pub preview: PreviewConfig,
}

/// Only the `render_scene_preview` test reads it.
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PreviewConfig {
    pub output: PathBuf,
    pub seed: u64,
    /// Radius in clusters around the camera.
    pub radius: i64,
    /// Fixed camera. Ignored when `find_biome` is set.
    pub camera: Option<PreviewCamera>,
    /// Places the camera on a river bank in this biome.
    pub find_biome: Option<String>,
    /// Minimum bank height above sea level for `find_biome`.
    pub bank_height: i64,
}

#[cfg_attr(not(test), allow(dead_code))]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PreviewCamera {
    pub position: [f32; 3],
    pub yaw: f32,
    pub pitch: f32,
}

impl Default for PreviewConfig {
    fn default() -> Self {
        Self {
            output: "scene_preview.png".into(),
            seed: 1,
            radius: 7,
            camera: None,
            find_biome: None,
            bank_height: 25,
        }
    }
}

impl DevConfig {
    pub fn path() -> PathBuf {
        MainApp::data_dir().join(FILE_NAME)
    }

    /// Reads the config; an invalid file is logged and gives the defaults.
    pub fn load() -> Self {
        Self::try_load().unwrap_or_else(|e| {
            log::warn!("{e}");
            Self::default()
        })
    }

    pub fn try_load() -> Result<Self, String> {
        let path = Self::path();
        let Ok(text) = std::fs::read_to_string(&path) else {
            return Ok(Self::default());
        };
        serde_yaml::from_str(&text).map_err(|e| format!("Invalid {}: {e}", path.display()))
    }
}
