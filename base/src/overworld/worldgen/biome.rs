//! Biomes: self-contained bundles of terrain, material and prop graphs placed by climate.

use super::density::Density;
use super::deposit::Deposit;
use super::material::MaterialProvider;
use super::prop::PropDistribution;

pub struct Biome {
    pub(super) name: String,
    pub(super) climate: Vec<(String, f32)>,
    pub(super) bias: f32,
    pub(super) terrain: Density,
    pub(super) materials: MaterialProvider,
    pub(super) props: Vec<PropDistribution>,
    pub(super) deposits: Vec<Deposit>,
    pub(super) map_color: [u8; 3],
}

impl Biome {
    /// `terrain` is a density graph (`> 0` solid); `materials` fills the cells of this biome.
    pub fn new(
        name: impl Into<String>,
        terrain: impl Into<Density>,
        materials: impl Into<MaterialProvider>,
    ) -> Self {
        Self {
            name: name.into(),
            climate: Vec::new(),
            bias: 0.0,
            terrain: terrain.into(),
            materials: materials.into(),
            props: Vec::new(),
            deposits: Vec::new(),
            map_color: [255, 0, 255],
        }
    }

    /// Sets the target value of a climate parameter declared by the [`WorldStructure`](super::WorldStructure).
    /// Each position gets the biome whose climate point is nearest to the local climate.
    pub fn climate(mut self, param: impl Into<String>, value: f32) -> Self {
        let param = param.into();
        assert!(
            !self.climate.iter().any(|(name, _)| *name == param),
            "biome '{}' sets climate parameter '{param}' twice",
            self.name
        );
        self.climate.push((param, value));
        self
    }

    /// Sets several climate parameters at once, e.g. `[("temperature", 0.5), ("humidity", -0.2)]`.
    pub fn climate_point<'a>(mut self, point: impl IntoIterator<Item = (&'a str, f32)>) -> Self {
        for (param, value) in point {
            self = self.climate(param, value);
        }
        self
    }

    /// Enlarges (positive) or shrinks (negative) the biome's region in climate space.
    /// The value is subtracted from the squared climate distance.
    pub fn bias(mut self, bias: f32) -> Self {
        self.bias = bias;
        self
    }

    pub fn prop(mut self, distribution: PropDistribution) -> Self {
        self.props.push(distribution);
        self
    }

    /// Pockets of a block inside this biome's terrain, e.g. ores. A pocket belongs to the biome
    /// at its center. Where pockets overlap, the deposit added first wins, unless a later one
    /// lists its block among the blocks it replaces.
    pub fn deposit(mut self, deposit: Deposit) -> Self {
        self.deposits.push(deposit);
        self
    }

    /// Color used for map previews, `0xRRGGBB`.
    pub fn map_color(mut self, rgb: u32) -> Self {
        self.map_color = [(rgb >> 16) as u8, (rgb >> 8) as u8, rgb as u8];
        self
    }

    pub fn name(&self) -> &str {
        &self.name
    }
}
