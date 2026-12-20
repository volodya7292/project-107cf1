use crate::game::MainApp;
use common::log;
use serde::Deserialize;
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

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
    /// File with console commands, one per line. They run while a world is open, once and again
    /// whenever the file changes: drives the game from scripts. A line waits until the one before
    /// it is over, so `/tp`, `/wait_loaded`, `/screenshot`, `/quit` gives a picture of a place.
    pub commands_file: Option<PathBuf>,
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

/// Follows `DevConfig::commands_file`.
#[derive(Default)]
pub struct CommandsFile {
    modified: Option<SystemTime>,
    since_check: f64,
    /// Lines that have not run yet: a command may take several frames.
    queue: VecDeque<String>,
}

impl CommandsFile {
    /// Seconds between looks at the file.
    const INTERVAL: f64 = 0.25;

    /// Queues the lines of the file at `path` if it changed since the last look.
    /// `dt` is the time since the last call, in seconds.
    pub fn poll(&mut self, path: &Path, dt: f64) {
        self.since_check += dt;
        if self.since_check < Self::INTERVAL {
            return;
        }
        self.since_check = 0.0;
        let modified = std::fs::metadata(path).and_then(|m| m.modified()).ok();
        if modified.is_none() || modified == self.modified {
            return;
        }
        self.modified = modified;
        let text = std::fs::read_to_string(path).unwrap_or_default();
        self.queue.extend(
            text.lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .map(String::from),
        );
    }

    /// The next line to run.
    pub fn next_line(&mut self) -> Option<String> {
        self.queue.pop_front()
    }

    /// Drops the lines that have not run.
    pub fn clear(&mut self) {
        self.queue.clear();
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
