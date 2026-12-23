//! Engine rendering pipeline, GPU transfer, bloom, and MSDF text constants.

pub const TEXTURE_ID_NONE: u16 = u16::MAX;
pub const CUSTOM_OBJ_BINDING_START_ID: u32 = shader_ids::CUSTOM_OBJ_BINDING_START_ID;

pub const N_MAX_MATERIALS: u32 = 4096;
pub const CUTOUT_ALPHA_THRESHOLD: f32 = shader_ids::CUTOUT_ALPHA_THRESHOLD as f32;
pub const COMPUTE_LOCAL_THREADS_1D: u32 = shader_ids::THREAD_GROUP_1D_SIZE;
pub const COMPUTE_LOCAL_THREADS_2D: u32 = shader_ids::THREAD_GROUP_2D_SIZE;

/// Number of frames the CPU may record ahead of the GPU; CPU-written resources exist once per slot.
pub const MAX_FRAMES_IN_FLIGHT: usize = 2;

pub const RESET_CAMERA_POS_THRESHOLD: f64 = 4096.0;
/// Per frame slot.
pub const STAGING_BUFFER_SIZE: u64 = 32_000_000;

/// Maximum vertex/index buffer transfer volume per frame (1.5 MiB) for smooth p99 frametimes.
pub const MAX_TRANSFER_SIZE_PER_RUN: u64 = 1_572_864;

/// Bloom pyramid upper bound and mip count.
pub const BLOOM_BLURRED_MAX_SIZE: u32 = 2_u32.pow(8);
pub const BLOOM_BLURRED_MAX_MIPS: u32 = 5;

/// MSDF glyph atlas sizing & warm-cache eviction threshold.
pub const GLYPH_SIZE: u32 = 64;
pub const GLYPH_BYTE_SIZE: usize = (GLYPH_SIZE * GLYPH_SIZE * 4) as usize; // RGBA8
pub const PREFERRED_MAX_GLYPHS: u32 = 1024;
pub const MSDF_PX_RANGE: u32 = 4;
pub const GLYPH_ATLAS_EVICT_THRESHOLD: usize = 128;
