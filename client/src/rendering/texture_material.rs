use base::procedural_texture::Orientation;
use common::glm::Vec4;
use engine::module::main_renderer::MatComponent;
use engine::module::main_renderer::{
    MATERIAL_FLAG_CUTOUT, MATERIAL_FLAG_ROOTED, MATERIAL_FLAG_SPARKLE, MATERIAL_FLAG_THIN,
    MATERIAL_FLAG_UV_MAPPED, MATERIAL_FLAG_WAVES, MaterialInfo, TEXTURE_ID_NONE,
};

#[derive(Debug, Default, Copy, Clone, PartialEq, Eq)]
pub enum Opacity {
    /// Hides everything behind it.
    #[default]
    Opaque,
    /// Transparent texels of the diffuse texture are holes; the others are opaque.
    Cutout,
    /// Blended with what is behind it.
    Translucent,
}

pub struct TextureMaterial {
    diffuse: MatComponent,
    emission: Vec4,
    opacity: Opacity,
    uv_mapped: bool,
    waves: bool,
    sparkle: bool,
    thin: bool,
    rooted: bool,
    pixel_grid: u32,
    orientation: Orientation,
}

impl TextureMaterial {
    pub fn new(diffuse: MatComponent) -> TextureMaterial {
        Self {
            diffuse,
            emission: Default::default(),
            opacity: Opacity::Opaque,
            uv_mapped: false,
            waves: false,
            sparkle: false,
            thin: false,
            rooted: false,
            pixel_grid: 0,
            orientation: Orientation::Fixed,
        }
    }

    pub fn with_emission(mut self, emission: Vec4) -> Self {
        self.emission = emission;
        self
    }

    pub fn with_opacity(mut self, opacity: Opacity) -> Self {
        self.opacity = opacity;
        self
    }

    pub fn opacity(&self) -> Opacity {
        self.opacity
    }

    /// Maps the diffuse texture once per quad using the quad's UVs (pixel art, sprites)
    /// instead of the seamless world-space projection.
    pub fn with_uv_mapped(mut self, uv_mapped: bool) -> Self {
        self.uv_mapped = uv_mapped;
        self
    }

    /// How block faces may turn the texture at random to hide its tiling. Only for UV-mapped materials.
    pub fn with_orientation(mut self, orientation: Orientation) -> Self {
        self.orientation = orientation;
        self
    }

    pub fn orientation(&self) -> Orientation {
        self.orientation
    }

    /// Shades upward faces as a waving liquid surface. The mesher marks the surface vertices of
    /// liquids so the vertex shader moves them with the same waves.
    pub fn with_waves(mut self, waves: bool) -> Self {
        self.waves = waves;
        self
    }

    /// Single texels glint in direct light, like snow crystals. Needs a pixel grid.
    pub fn with_sparkle(mut self, sparkle: bool) -> Self {
        self.sparkle = sparkle;
        self
    }

    /// Leaves and plants: light reaches around to their far side, and both sides are lit alike.
    pub fn with_thin(mut self, thin: bool) -> Self {
        self.thin = thin;
        self
    }

    /// Grows from the ground (plants): darkens towards its root and is lit like the ground around
    /// it. Vertices hold the height above the root instead of ambient occlusion.
    pub fn with_rooted(mut self, rooted: bool) -> Self {
        self.rooted = rooted;
        self
    }

    #[cfg(test)]
    pub fn is_thin(&self) -> bool {
        self.thin
    }

    #[cfg(test)]
    pub fn is_rooted(&self) -> bool {
        self.rooted
    }

    /// The diffuse texture is pixel art of `texels` per side; the light is constant over each texel.
    pub fn with_pixel_grid(mut self, texels: u32) -> Self {
        self.pixel_grid = texels;
        self
    }

    #[cfg(test)]
    pub fn diffuse(&self) -> MatComponent {
        self.diffuse
    }

    pub fn info(&self) -> MaterialInfo {
        let mut flags = 0;
        if self.uv_mapped {
            flags |= MATERIAL_FLAG_UV_MAPPED;
        }
        if self.opacity == Opacity::Cutout {
            flags |= MATERIAL_FLAG_CUTOUT;
        }
        if self.waves {
            flags |= MATERIAL_FLAG_WAVES;
        }
        if self.sparkle {
            flags |= MATERIAL_FLAG_SPARKLE;
        }
        if self.thin {
            flags |= MATERIAL_FLAG_THIN;
        }
        if self.rooted {
            flags |= MATERIAL_FLAG_ROOTED;
        }
        MaterialInfo::new(
            self.diffuse,
            MatComponent::Color(Default::default()),
            TEXTURE_ID_NONE,
            self.emission,
        )
        .with_flags(flags)
        .with_pixel_grid(self.pixel_grid as f32)
    }
}
