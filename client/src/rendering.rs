pub mod block_outline;
pub mod clouds;
pub mod constants;
pub mod item_visuals;
pub mod material_pipelines;
pub mod overworld_renderer;
pub mod precipitation;
/// `shaders/shared_constants.h`.
#[allow(dead_code)]
mod shader_constants {
    include!(concat!(env!("OUT_DIR"), "/shader_constants.rs"));
}
pub mod texture_material;
pub mod textured_block_model;
pub mod ui;
pub mod vertex_packing;
