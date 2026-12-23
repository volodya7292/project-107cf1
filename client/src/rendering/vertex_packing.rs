//! Fixed-point layout of packed cluster vertices, shared with `cluster.vert` through
//! `shaders/shared_constants.h`.

use super::shader_constants as header;

pub const POSITION_MARGIN: f32 = header::POSITION_MARGIN as f32;
pub const POSITION_STEPS_PER_BLOCK: f32 = header::POSITION_STEPS_PER_BLOCK as f32;
pub const TEX_UV_STEPS_PER_UNIT: f32 = header::TEX_UV_STEPS_PER_UNIT as f32;
pub const MATERIAL_ID_BITS: u32 = header::MATERIAL_ID_BITS as u32;
pub const AO_PLACE_HEIGHT: u32 = header::AO_PLACE_HEIGHT as u32;
pub const PLANT_HEIGHT_RANGE: f32 = header::PLANT_HEIGHT_RANGE as f32;
