//! Data of `post_precipitation.frag`: how much rain and snow falls, how it moves, and the height
//! map that keeps it out from under roofs and out of caves.

use base::overworld::Overworld;
use base::overworld::accessor::ReadOnlyOverworldAccessorImpl;
use base::overworld::light_state::LightLevel;
use base::overworld::position::BlockPos;
use base::overworld::raw_cluster::BlockDataImpl;
use common::glm::{I64Vec3, Vec2};

mod header {
    include!(concat!(env!("OUT_DIR"), "/precipitation.rs"));
}

/// Columns of the height map along X and Z.
pub const GRID: usize = header::PRECIPITATION_GRID as usize;
const OPEN: i16 = header::PRECIPITATION_OPEN as i16;
pub const RAIN_SPACING: f64 = header::RAIN_SPACING;
pub const SNOW_SPACING: f64 = header::SNOW_SPACING;
pub const PHASE_WRAP: f64 = header::PRECIPITATION_PHASE_WRAP as f64;

/// The height map starts this many blocks above the camera: precipitation falls into the area
/// below it only through columns open to the sky.
const SCAN_ABOVE: i64 = 48;
/// ... and ends this many blocks below it.
const SCAN_BELOW: i64 = 64;

/// The `PrecipitationBlock` of `post_precipitation.frag`.
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct PrecipitationUniforms {
    pub amounts: [f32; 4],
    pub drift: [f32; 4],
    pub fall: [f32; 4],
    pub grid: [i32; 4],
    pub heights: [u32; GRID * GRID / 2],
}

impl Default for PrecipitationUniforms {
    fn default() -> Self {
        let mut uniforms: Self = bytemuck::Zeroable::zeroed();
        uniforms.set_height_map(&HeightMap::open(I64Vec3::zeros()));
        uniforms
    }
}

impl PrecipitationUniforms {
    pub fn set_amounts(&mut self, rain: f32, snow: f32, rain_drift: Vec2, snow_drift: Vec2) {
        self.amounts = [rain, snow, 0.0, 0.0];
        self.drift = [rain_drift.x, rain_drift.y, snow_drift.x, snow_drift.y];
    }

    /// `rain` and `snow`: how far they have fallen, `sway`: phase of the snow's sway.
    pub fn set_fall(&mut self, rain: f64, snow: f64, sway: f64) {
        self.fall = [
            rain.rem_euclid(RAIN_SPACING * PHASE_WRAP) as f32,
            snow.rem_euclid(SNOW_SPACING * PHASE_WRAP) as f32,
            sway.rem_euclid(std::f64::consts::TAU) as f32,
            0.0,
        ];
    }

    pub fn set_height_map(&mut self, map: &HeightMap) {
        let corner = map.corner();
        self.grid = [
            corner.x as i32,
            corner.z as i32,
            map.center.y as i32,
            0,
        ];
        for (word, pair) in self.heights.iter_mut().zip(map.heights.chunks_exact(2)) {
            *word = (pair[0] as u16 as u32) | ((pair[1] as u16 as u32) << 16);
        }
    }
}

/// How far down precipitation falls in each block column around a center block.
#[derive(Clone)]
pub struct HeightMap {
    center: I64Vec3,
    /// Row by row along X, relative to the center's Y.
    heights: Vec<i16>,
}

impl HeightMap {
    /// Nothing stops the precipitation.
    pub fn open(center: I64Vec3) -> Self {
        Self {
            center,
            heights: vec![OPEN; GRID * GRID],
        }
    }

    pub fn center(&self) -> I64Vec3 {
        self.center
    }

    fn corner(&self) -> I64Vec3 {
        self.center - I64Vec3::new(GRID as i64 / 2, 0, GRID as i64 / 2)
    }

    /// Scans the loaded blocks of `overworld` around `center`. A column is open to the sky down to
    /// the first cell without full sky light: solid blocks, foliage and liquids stop precipitation,
    /// plants do not. Columns that are not loaded count as open.
    pub fn scan(overworld: &Overworld, center: I64Vec3) -> Self {
        let mut map = Self::open(center);
        let corner = map.corner();
        let mut access = overworld.access();
        let (top, bottom) = (center.y + SCAN_ABOVE, center.y - SCAN_BELOW);

        for z in 0..GRID {
            for x in 0..GRID {
                let (wx, wz) = (corner.x + x as i64, corner.z + z as i64);
                let sheltered_at = (bottom..=top).rev().find(|&y| {
                    access
                        .get_block(&BlockPos::new(wx, y, wz))
                        .is_some_and(|data| data.sky_light_state() != LightLevel::MAX)
                });
                if let Some(y) = sheltered_at {
                    // Down to the top of the sheltering cell
                    map.heights[z * GRID + x] = (y + 1 - center.y).clamp(i16::MIN as i64 + 1, i16::MAX as i64) as i16;
                }
            }
        }
        map
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heights_pack_two_per_word_lower_half_first() {
        let mut map = HeightMap::open(I64Vec3::new(100, 20, -50));
        map.heights[0] = -3;
        map.heights[1] = 7;
        map.heights[GRID + 1] = OPEN;
        let mut uniforms = PrecipitationUniforms::default();
        uniforms.set_height_map(&map);
        assert_eq!(uniforms.grid, [100 - 32, -50 - 32, 20, 0]);
        let unpack = |i: usize| {
            let word = uniforms.heights[i / 2];
            // As `columnTop` in the shader
            ((word << (16 * (1 - (i as u32 & 1)))) as i32) >> 16
        };
        assert_eq!(unpack(0), -3);
        assert_eq!(unpack(1), 7);
        assert_eq!(unpack(GRID + 1), header::PRECIPITATION_OPEN);
        assert_eq!(unpack(2), header::PRECIPITATION_OPEN);
    }
}
