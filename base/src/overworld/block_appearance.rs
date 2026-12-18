//! How a block looks, described independently of any renderer.

use crate::overworld::block_model::MAX_MODEL_OVERHANG;
use crate::overworld::facing::Facing;
use crate::procedural_texture::{TEXELS_PER_BLOCK, TextureRecipe};

#[derive(Clone, Debug)]
pub enum FaceTextures {
    /// The same texture on every quad.
    All(TextureRecipe),
    /// Different textures for the top, the four sides and the bottom (grass, logs).
    Column {
        top: TextureRecipe,
        side: TextureRecipe,
        bottom: TextureRecipe,
    },
}

/// Loose quads placed at random inside and around a block, different for every block.
/// They use the texture of the block's inner quads and are visible from both sides. Each quad
/// shows the middle of the texture at [`TEXELS_PER_BLOCK`], as much as fits its size, so the
/// texture must cover the largest quad and keep its content inside the smallest.
/// A block whose model has no quads consists of these alone (foliage).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct QuadScatter {
    /// Number of quads per block. Their turns around the vertical axis are spread evenly.
    pub count: u32,
    /// Side length of the square quads in blocks (range).
    pub size: (f32, f32),
    /// How far quad centers may lie from the middle of the block, in blocks.
    pub spread: f32,
    /// Largest tilt away from upright, in radians.
    pub tilt: f32,
    /// Whether each quad turns by a random angle within its plane (textures without an up
    /// direction). Turned pixels no longer line up with the block grid.
    pub roll: bool,
    /// Whether the quads move in the wind.
    pub sway: bool,
}

impl QuadScatter {
    /// Wind moves swaying quads by up to this many blocks.
    pub const SWAY_REACH: f32 = 0.1;

    /// Largest distance a quad can reach outside its block.
    pub fn max_overhang(&self) -> f32 {
        // Half the diagonal of the largest quad around the farthest center
        let sway = if self.sway { Self::SWAY_REACH } else { 0.0 };
        self.spread + self.size.1 * std::f32::consts::FRAC_1_SQRT_2 + sway - 0.5
    }
}

/// Registered together with a block; clients build their materials from it.
#[derive(Clone, Debug)]
pub struct BlockAppearance {
    pub faces: FaceTextures,
    pub scatter: Option<QuadScatter>,
}

impl BlockAppearance {
    pub fn all(texture: TextureRecipe) -> Self {
        Self {
            faces: FaceTextures::All(texture),
            scatter: None,
        }
    }

    pub fn column(top: TextureRecipe, side: TextureRecipe, bottom: TextureRecipe) -> Self {
        Self {
            faces: FaceTextures::Column { top, side, bottom },
            scatter: None,
        }
    }

    /// Adds randomly placed quads to the block; see [`QuadScatter`].
    pub fn with_scatter(mut self, scatter: QuadScatter) -> Self {
        assert!(
            scatter.max_overhang() <= MAX_MODEL_OVERHANG,
            "scattered quads would reach {} blocks outside the block, the limit is {MAX_MODEL_OVERHANG}",
            scatter.max_overhang()
        );
        assert!(scatter.count > 0 && scatter.size.0 <= scatter.size.1);
        let resolution = self.textures()[self.texture_index(None)].resolution();
        assert!(
            scatter.size.1 * TEXELS_PER_BLOCK as f32 <= resolution as f32,
            "a texture of {resolution} pixels is too small for scattered quads of {} blocks",
            scatter.size.1
        );
        self.scatter = Some(scatter);
        self
    }

    /// The distinct textures of this appearance.
    pub fn textures(&self) -> Vec<&TextureRecipe> {
        match &self.faces {
            FaceTextures::All(texture) => vec![texture],
            FaceTextures::Column { top, side, bottom } => vec![top, side, bottom],
        }
    }

    /// Index into [`Self::textures`] for a quad on the given side (`None` for quads inside the block).
    pub fn texture_index(&self, facing: Option<Facing>) -> usize {
        match (&self.faces, facing) {
            (FaceTextures::All(_), _) => 0,
            (FaceTextures::Column { .. }, Some(Facing::PositiveY)) => 0,
            (FaceTextures::Column { .. }, Some(Facing::NegativeY)) => 2,
            (FaceTextures::Column { .. }, _) => 1,
        }
    }
}
