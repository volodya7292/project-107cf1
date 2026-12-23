//! How a block looks, described independently of any renderer.

use crate::overworld::block::BlockVariant;
use crate::overworld::block_model::MAX_MODEL_OVERHANG;
use crate::overworld::facing::Facing;
use crate::overworld::foliage_shape::FoliageShape;
use crate::overworld::plant_shape::PlantShape;
use crate::procedural_texture::{Margin, TextureRecipe};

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

/// Per-tree foliage shade variant stored in the upper 2 bits of [`BlockVariant`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum FoliageShade {
    #[default]
    Neutral = 0,
    Dark = 1,
    Light = 2,
}

impl FoliageShade {
    pub const COUNT: usize = 3;

    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            1 => Self::Dark,
            2 => Self::Light,
            _ => Self::Neutral,
        }
    }
}

/// Role of a conifer foliage block, indexed into the roles of its [`FoliageShape`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ConiferRole {
    /// Tip of the leader and default role for hand-placed spruce blocks (`BlockVariant::DEFAULT`).
    #[default]
    Tip = 0,
    /// Close to the trunk, where the crown is narrow.
    Collar = 1,
    /// Inner block of a wide tier with further tier blocks outside it.
    TierInner = 2,
    /// Outermost rim of a tier.
    TierEdge = 3,
}

/// Role of a broadleaf foliage block, indexed into the roles of its [`FoliageShape`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum BroadleafRole {
    /// Inside of the crown and default role for hand-placed blocks (`BlockVariant::DEFAULT`).
    #[default]
    Core = 0,
    /// Nothing of the crown is above it.
    Top = 1,
    /// Outer rim of the crown.
    Side = 2,
    /// Nothing of the crown is below it.
    Under = 3,
}

/// Decoded foliage cell metadata packed into a 1-byte [`BlockVariant`]:
/// - bits `0..3`: 8-way horizontal `octant` (`0..8`, 45° steps)
/// - bits `3..6`: `role` (`0..8`, of a [`FoliageShape`])
/// - bits `6..8`: [`FoliageShade`]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct FoliageVariant {
    pub role: u8,
    pub octant: u8,
    pub shade: FoliageShade,
}

impl FoliageVariant {
    pub const fn conifer(role: ConiferRole, octant: u8, shade: FoliageShade) -> Self {
        Self {
            role: role as u8,
            octant: octant & 7,
            shade,
        }
    }

    pub const fn broadleaf(role: BroadleafRole, octant: u8, shade: FoliageShade) -> Self {
        Self {
            role: role as u8,
            octant: octant & 7,
            shade,
        }
    }

    pub const fn encode(self) -> BlockVariant {
        BlockVariant::from_raw(((self.shade as u8 & 3) << 6) | ((self.role & 7) << 3) | (self.octant & 7))
    }

    pub const fn decode(variant: BlockVariant) -> Self {
        let raw = variant.raw();
        Self {
            role: (raw >> 3) & 7,
            octant: raw & 7,
            shade: FoliageShade::from_raw(raw >> 6),
        }
    }
}

impl From<FoliageVariant> for BlockVariant {
    fn from(v: FoliageVariant) -> Self {
        v.encode()
    }
}

/// Registered together with a block; clients build their materials from it.
#[derive(Clone, Debug)]
pub struct BlockAppearance {
    pub faces: FaceTextures,
    /// Optional `[darker, lighter]` shade variants of the inner texture, selected by the upper
    /// 2 bits of `CellInfo::variant` (`shade == 0` uses the base texture).
    pub shade_textures: Option<[TextureRecipe; 2]>,
    pub foliage: Option<FoliageShape>,
    /// Drawn as a beam; see [`BranchShape`](crate::overworld::branch_shape::BranchShape).
    pub branch: bool,
    pub plant: Option<PlantShape>,
    /// See [`BlockAppearance::as_ground`].
    pub ground_rank: Option<u8>,
}

fn assert_overhang(overhang: f32) {
    assert!(
        overhang <= MAX_MODEL_OVERHANG,
        "quads reach {overhang} blocks outside the block, the limit is {MAX_MODEL_OVERHANG}"
    );
}

impl BlockAppearance {
    fn new(faces: FaceTextures) -> Self {
        Self {
            faces,
            shade_textures: None,
            foliage: None,
            branch: false,
            plant: None,
            ground_rank: None,
        }
    }

    pub fn all(texture: TextureRecipe) -> Self {
        Self::new(FaceTextures::All(texture))
    }

    pub fn column(top: TextureRecipe, side: TextureRecipe, bottom: TextureRecipe) -> Self {
        Self::new(FaceTextures::Column { top, side, bottom })
    }

    /// A plant that shows parts of `texture` on the quads of `shape`.
    pub fn plant(texture: TextureRecipe, shape: PlantShape) -> Self {
        assert_overhang(shape.max_overhang());
        Self {
            plant: Some(shape),
            ..Self::all(texture)
        }
    }

    /// Leaves that show parts of `texture` on the quads of `shape`.
    pub fn foliage(texture: TextureRecipe, shape: FoliageShape) -> Self {
        assert_overhang(shape.max_overhang());
        Self {
            foliage: Some(shape),
            ..Self::all(texture)
        }
    }

    /// Registers `[darker, lighter]` shade variants of the block's foliage texture.
    pub fn with_shade_textures(mut self, shades: [TextureRecipe; 2]) -> Self {
        let base_res = self.textures()[self.texture_index(None)].resolution();
        for shade in &shades {
            assert_eq!(
                shade.resolution(),
                base_res,
                "shade textures must share the base texture's resolution"
            );
        }
        self.shade_textures = Some(shades);
        self
    }

    /// A branch, root or thin trunk with `bark` all around.
    pub fn branch(bark: TextureRecipe) -> Self {
        Self {
            branch: true,
            ..Self::all(bark)
        }
    }

    /// Natural ground. Where the tops of two such blocks meet, the one with the higher rank grows
    /// over the edge of the other, so different ground (and with it different biomes) does not
    /// meet in straight lines. Equal ranks keep their edge.
    pub fn as_ground(mut self, rank: u8) -> Self {
        self.ground_rank = Some(rank);
        self
    }

    /// What this ground covers of its neighbours, by [`Margin::index`]; `None` if it never covers
    /// any. To be rendered with the seed of the top texture, which they continue.
    pub fn margin_textures(&self) -> Option<[TextureRecipe; Margin::COUNT]> {
        self.ground_rank.filter(|rank| *rank > 0)?;
        let top = self.textures()[self.texture_index(Some(Facing::PositiveY))];
        Some(Margin::ALL.map(|margin| top.clone().margin(margin)))
    }

    /// The distinct textures of this appearance.
    pub fn textures(&self) -> Vec<&TextureRecipe> {
        let mut out = match &self.faces {
            FaceTextures::All(texture) => vec![texture],
            FaceTextures::Column { top, side, bottom } => vec![top, side, bottom],
        };
        if let Some([dark, light]) = &self.shade_textures {
            out.push(dark);
            out.push(light);
        }
        out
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

    /// Indices into [`Self::textures`] for `[Neutral, Dark, Light]` foliage shades.
    pub fn shade_texture_indices(&self) -> [usize; FoliageShade::COUNT] {
        let base = self.texture_index(None);
        if self.shade_textures.is_some() {
            let offset = match &self.faces {
                FaceTextures::All(_) => 1,
                FaceTextures::Column { .. } => 3,
            };
            [base, offset, offset + 1]
        } else {
            [base; FoliageShade::COUNT]
        }
    }
}
