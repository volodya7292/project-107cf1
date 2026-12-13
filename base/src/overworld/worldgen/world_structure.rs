//! The top-level description of a world: settings, climate fields and biomes.

use super::biome::Biome;
use super::density::Density;
use crate::overworld::block::BlockState;
use crate::overworld::raw_cluster::RawCluster;
use crate::registry::StatelessBlock;
use std::ops::Range;

pub struct WorldSettings {
    /// Empty cells at or below this Y are filled with `sea_liquid`.
    pub sea_level: i64,
    pub sea_liquid: Option<u16>,
    /// Y range where terrain graphs are evaluated. Below it everything is solid, above it empty.
    /// Both ends must be multiples of `cell_size_y`.
    pub vertical_range: Range<i64>,
    /// Terrain density is sampled on a coarse grid and interpolated in between.
    /// Must divide the cluster size.
    pub cell_size_xz: u32,
    pub cell_size_y: u32,
    /// Radius (blocks) over which terrain of neighbouring biomes is blended.
    pub blend_radius: f32,
    /// Spacing (blocks) of the climate samples used for blending. Should be well below `blend_radius`.
    pub blend_spacing: u32,
    pub empty_block: BlockState<StatelessBlock>,
    /// Used for solid cells for which the biome's material provider returns nothing.
    pub default_solid: BlockState<StatelessBlock>,
}

impl WorldSettings {
    pub fn new(empty_block: BlockState<StatelessBlock>, default_solid: BlockState<StatelessBlock>) -> Self {
        Self {
            sea_level: 0,
            sea_liquid: None,
            vertical_range: -128..256,
            cell_size_xz: 4,
            cell_size_y: 8,
            blend_radius: 32.0,
            blend_spacing: 8,
            empty_block,
            default_solid,
        }
    }

    fn validate(&self) {
        let size = RawCluster::SIZE as u32;
        assert!(
            self.cell_size_xz > 0 && size % self.cell_size_xz == 0,
            "cell_size_xz must divide the cluster size ({size})"
        );
        assert!(self.cell_size_y > 0, "cell_size_y must be positive");
        let cy = self.cell_size_y as i64;
        assert!(
            self.vertical_range.start % cy == 0 && self.vertical_range.end % cy == 0,
            "vertical_range must be aligned to cell_size_y"
        );
        assert!(
            self.vertical_range.end - self.vertical_range.start >= cy,
            "vertical_range must span at least one cell"
        );
        assert!(self.blend_spacing > 0, "blend_spacing must be positive");
        assert!(
            self.blend_radius >= self.blend_spacing as f32,
            "blend_radius must be at least blend_spacing, otherwise columns may see no samples"
        );
    }
}

/// A named 2D field biomes are matched against (e.g. temperature).
pub struct ClimateParam {
    pub(super) name: String,
    pub(super) field: Density,
    pub(super) weight: f32,
}

pub struct WorldStructure {
    pub(super) settings: WorldSettings,
    pub(super) climate: Vec<ClimateParam>,
    pub(super) biomes: Vec<Biome>,
}

impl WorldStructure {
    pub fn new(settings: WorldSettings) -> Self {
        Self {
            settings,
            climate: Vec::new(),
            biomes: Vec::new(),
        }
    }

    /// Declares a climate parameter. `field` must not depend on Y.
    /// `weight` scales the parameter's influence on biome distances.
    pub fn climate_param(mut self, name: impl Into<String>, field: impl Into<Density>, weight: f32) -> Self {
        let name = name.into();
        assert!(
            !self.climate.iter().any(|p| p.name == name),
            "climate parameter '{name}' declared twice"
        );
        self.climate.push(ClimateParam {
            name,
            field: field.into(),
            weight,
        });
        self
    }

    pub fn biome(mut self, biome: Biome) -> Self {
        self.biomes.push(biome);
        self
    }

    pub fn settings(&self) -> &WorldSettings {
        &self.settings
    }

    pub fn biomes(&self) -> &[Biome] {
        &self.biomes
    }

    /// Panics with a descriptive message if the structure is inconsistent.
    pub fn validate(&self) {
        self.settings.validate();
        assert!(!self.biomes.is_empty(), "a world needs at least one biome");
        assert!(self.biomes.len() <= u16::MAX as usize, "too many biomes");

        for biome in &self.biomes {
            for (param, _) in &biome.climate {
                assert!(
                    self.climate.iter().any(|p| p.name == *param),
                    "biome '{}' uses undeclared climate parameter '{param}'",
                    biome.name
                );
            }
            for p in &self.climate {
                assert!(
                    biome.climate.iter().any(|(name, _)| *name == p.name),
                    "biome '{}' does not set climate parameter '{}'",
                    biome.name,
                    p.name
                );
            }
        }
    }
}
