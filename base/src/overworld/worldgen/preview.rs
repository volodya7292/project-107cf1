//! Top-down map rendering for inspecting worlds while tuning graphs.

use super::WorldGen;
use common::glm::I64Vec2;
use common::rayon::prelude::*;

impl WorldGen {
    /// Renders a `size x size` RGB8 map centered at `center`, one pixel per `blocks_per_pixel` blocks.
    /// Land is colored by biome and hill-shaded, water by depth.
    pub fn render_map(&self, center: I64Vec2, size: usize, blocks_per_pixel: i64) -> Vec<u8> {
        let half = (size as i64 / 2) * blocks_per_pixel;
        let samples: Vec<(i64, u16)> = (0..size * size)
            .into_par_iter()
            .map(|i| {
                let x = center.x - half + (i % size) as i64 * blocks_per_pixel;
                let z = center.y - half + (i / size) as i64 * blocks_per_pixel;
                (self.surface_at(x, z), self.biome_at(x, z).dominant())
            })
            .collect();

        let sea = self.settings().sea_level;
        let mut rgb = vec![0u8; size * size * 3];
        for (i, (height, biome)) in samples.iter().enumerate() {
            let (px, pz) = (i % size, i / size);
            let color = if *height < sea {
                let depth = ((sea - height) as f32 / 64.0).min(1.0);
                [
                    (40.0 - 25.0 * depth) as u8,
                    (110.0 - 70.0 * depth) as u8,
                    (190.0 - 80.0 * depth) as u8,
                ]
            } else {
                // Light from the north-west
                let west = samples[pz * size + px.saturating_sub(1)].0;
                let north = samples[pz.saturating_sub(1) * size + px].0;
                let slope = ((height - west) + (height - north)) as f32 / blocks_per_pixel as f32;
                let shade = (1.0 + slope * 0.15).clamp(0.55, 1.35);
                self.biome_map_color(*biome)
                    .map(|c| (c as f32 * shade).min(255.0) as u8)
            };
            rgb[i * 3..i * 3 + 3].copy_from_slice(&color);
        }
        rgb
    }
}
