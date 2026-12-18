use base::procedural_texture::Orientation;
use common::glm::Vec4;
use engine::module::main_renderer::MatComponent;
use engine::module::main_renderer::{
    MATERIAL_FLAG_CUTOUT, MATERIAL_FLAG_SPARKLE, MATERIAL_FLAG_UV_MAPPED, MATERIAL_FLAG_WAVES, MaterialInfo,
    TEXTURE_ID_NONE,
};

const TEXTURE_ID_NAME: u16 = u16::MAX;

pub struct TextureMaterial {
    diffuse: MatComponent,
    specular: MatComponent,
    normal_tex_id: u16,
    emission: Vec4,
    translucent: bool,
    uv_mapped: bool,
    cutout: bool,
    waves: bool,
    sparkle: bool,
    pixel_grid: u32,
    orientation: Orientation,
}

impl TextureMaterial {
    pub fn new(diffuse: MatComponent) -> TextureMaterial {
        Self {
            diffuse,
            specular: MatComponent::Color(Default::default()),
            normal_tex_id: TEXTURE_ID_NONE,
            emission: Default::default(),
            translucent: false,
            uv_mapped: false,
            cutout: false,
            waves: false,
            sparkle: false,
            pixel_grid: 0,
            orientation: Orientation::Fixed,
        }
    }

    pub fn with_specular(mut self, specular: MatComponent) -> Self {
        self.specular = specular;
        self
    }

    pub fn with_normal_tex(mut self, tex_id: u16) -> Self {
        self.normal_tex_id = tex_id;
        self
    }

    pub fn with_emission(mut self, emission: Vec4) -> Self {
        self.emission = emission;
        self
    }

    pub fn with_translucent(mut self, translucent: bool) -> Self {
        self.translucent = translucent;
        self
    }

    pub fn translucent(&self) -> bool {
        self.translucent
    }

    /// Maps the diffuse texture once per quad using the quad's UVs (pixel art, sprites)
    /// instead of the seamless world-space projection.
    pub fn with_uv_mapped(mut self, uv_mapped: bool) -> Self {
        self.uv_mapped = uv_mapped;
        self
    }

    /// Transparent texels of the diffuse texture become holes.
    pub fn with_cutout(mut self, cutout: bool) -> Self {
        self.cutout = cutout;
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

    /// The diffuse texture is pixel art of `texels` per side; the light is constant over each texel.
    pub fn with_pixel_grid(mut self, texels: u32) -> Self {
        self.pixel_grid = texels;
        self
    }

    pub fn cutout(&self) -> bool {
        self.cutout
    }

    /// Whether quads with this material hide what is behind them.
    #[cfg(test)]
    pub fn diffuse(&self) -> MatComponent {
        self.diffuse
    }

    pub fn see_through(&self) -> bool {
        self.translucent || self.cutout
    }

    pub fn info(&self) -> MaterialInfo {
        let mut flags = 0;
        if self.uv_mapped {
            flags |= MATERIAL_FLAG_UV_MAPPED;
        }
        if self.cutout {
            flags |= MATERIAL_FLAG_CUTOUT;
        }
        if self.waves {
            flags |= MATERIAL_FLAG_WAVES;
        }
        if self.sparkle {
            flags |= MATERIAL_FLAG_SPARKLE;
        }
        MaterialInfo::new(self.diffuse, self.specular, self.normal_tex_id, self.emission)
            .with_flags(flags)
            .with_pixel_grid(self.pixel_grid as f32)
    }
}
