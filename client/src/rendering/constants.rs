//! Client-side rendering & chunk streaming constants.

/// Maximum number of concurrent cluster mesh build jobs in flight.
pub const MAX_IN_FLIGHT_MESH_BUILDS: usize = 64;

/// Distance around the player within which cluster mesh updates (e.g. block edits)
/// bypass the in-flight build cap and schedule immediately.
pub const IMMEDIATE_MESH_UPDATE_RADIUS: f64 = 48.0;
pub const IMMEDIATE_MESH_UPDATE_RADIUS_SQ: f64 = IMMEDIATE_MESH_UPDATE_RADIUS * IMMEDIATE_MESH_UPDATE_RADIUS;

/// Maximum number of cluster scene removals processed per frame.
pub const MAX_REMOVALS_PER_FRAME: usize = 24;

/// Maximum number of visible (non-empty) cluster mesh uploads applied per frame.
pub const MAX_MESH_UPDATES_PER_FRAME: usize = 12;

/// Time in which new clusters fade in, in seconds.
pub const CLUSTER_FADE_IN_TIME: f32 = 0.4;

/// Default anisotropic texture filtering level for world materials.
pub const DEFAULT_MAX_ANISOTROPY: f32 = 8.0;

/// Maximum number of textures allocated in the world texture atlas.
pub const MAX_TEXTURE_COUNT: u32 = 512;
