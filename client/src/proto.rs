//! Debug helpers for inspecting world generation.

use base::overworld::generator::OverworldGenerator;
use base::overworld::position::BlockPos;
use base::overworld::worldgen::{WorldGen, presets};
use common::glm::{I64Vec2, I64Vec3};
use common::image;
use std::time::Instant;

/// Renders a top-down biome/height map of the world around the spawn structure to `world_preview.png`.
pub fn make_world_preview_image(generator: &OverworldGenerator) {
    const SIZE: usize = 1024;
    const BLOCKS_PER_PIXEL: i64 = 4;

    let world_pos = generator.gen_world_pos(BlockPos(I64Vec3::zeros()));
    let world_seed = generator.get_world_seed(world_pos.center_pos);
    let registry = generator.main_registry().registry();
    let world = WorldGen::new(registry, presets::overworld(registry), world_seed);

    let t0 = Instant::now();
    let rgb = world.render_map(I64Vec2::zeros(), SIZE, BLOCKS_PER_PIXEL);
    println!("World preview rendered in {:.2}s", t0.elapsed().as_secs_f64());

    image::save_buffer(
        "world_preview.png",
        &rgb,
        SIZE as u32,
        SIZE as u32,
        image::ColorType::Rgb8,
    )
    .unwrap();
}
