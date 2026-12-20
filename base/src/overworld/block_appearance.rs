//! How a block looks, described independently of any renderer.

use crate::overworld::block::BlockVariant;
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

/// Cardinal horizontal direction a diagonal branch grows away from its trunk.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum BranchDir {
    #[default]
    PosX = 0,
    NegX = 1,
    PosZ = 2,
    NegZ = 3,
}

impl BranchDir {
    pub const ALL: [Self; 4] = [Self::PosX, Self::NegX, Self::PosZ, Self::NegZ];

    /// Horizontal cell offset `(dx, dz)` from the trunk cell.
    pub const fn offset(self) -> (i64, i64) {
        match self {
            Self::PosX => (1, 0),
            Self::NegX => (-1, 0),
            Self::PosZ => (0, 1),
            Self::NegZ => (0, -1),
        }
    }

    pub const fn from_variant(variant: BlockVariant) -> Self {
        match variant.raw() & 3 {
            0 => Self::PosX,
            1 => Self::NegX,
            2 => Self::PosZ,
            _ => Self::NegZ,
        }
    }
}

impl From<BranchDir> for BlockVariant {
    fn from(dir: BranchDir) -> Self {
        BlockVariant::from_raw(dir as u8)
    }
}

/// Diagonal branch beam emitted from a block's [`BlockVariant`] ([`BranchDir`]),
/// anchored inside the adjacent trunk cell and rising into the crown.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct BranchGeometry {
    /// Cross-section width in texels (`< TEXELS_PER_BLOCK`).
    pub width: u32,
}

/// One quad in a hardcoded base configuration, relative to the block center and the block's
/// horizontal 8-way orientation (`0..8` in 45° steps).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BaseQuad {
    /// Angle relative to the block's orientation (0 = straight outwards), in radians.
    pub yaw: f32,
    /// Angle below horizontal, in radians (0 = level, PI/2 = straight down).
    pub droop: f32,
    /// Shift back towards the tree axis along the block's orientation, in blocks.
    pub inward: f32,
    /// Vertical center inside the block (0.5 = block middle).
    pub y: f32,
    /// Shift along `-up` as a fraction of half-length, pulling the root towards the pivot.
    pub shift: f32,
    /// Twist around the quad's rib, in radians, so quads along block axes stay visible edge-on.
    pub twist: f32,
    /// Quad length along its texture's vertical, in blocks.
    pub length: f32,
    /// Quad width as a fraction of `length`.
    pub width: f32,
}

/// Hardcoded base quad layout for one block role, plus the deterministic jitter applied at
/// meshing time.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct QuadPreset {
    pub quads: &'static [BaseQuad],
    /// If true, ignores the stored octant and picks a random base yaw per block (e.g. a tree tip).
    pub free_yaw: bool,
    /// Maximum random center shift per axis, in blocks.
    pub pos_jitter: f32,
    /// Maximum random yaw jitter per quad, in radians.
    pub yaw_jitter: f32,
    /// Maximum random droop jitter per quad, in radians.
    pub droop_jitter: f32,
    /// Maximum random relative length scale per quad.
    pub size_jitter: f32,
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

/// Role of a conifer foliage block, indexed into [`QuadPresets::roles`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ConiferRole {
    /// Tip of the leader and default role for hand-placed spruce blocks (`BlockVariant::DEFAULT`).
    #[default]
    Tip = 0,
    /// Collar around the trunk (fill rings between tiers and tight upper tier).
    Collar = 1,
    /// Inner block of a wide tier with further tier blocks outside it.
    TierInner = 2,
    /// Outermost rim of a tier.
    TierEdge = 3,
}

/// Role of a broadleaf foliage block, indexed into [`QuadPresets::roles`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum BroadleafRole {
    /// Interior block around the trunk and default role for hand-placed blocks (`BlockVariant::DEFAULT`).
    #[default]
    Core = 0,
    /// Upper dome cap of the crown (open sky directly above).
    Top = 1,
    /// Outer vertical rim of the crown.
    Side = 2,
    /// Lower underside of the crown (air directly below).
    Under = 3,
}

/// Decoded foliage cell metadata packed into a 1-byte [`BlockVariant`]:
/// - bits `0..3`: 8-way horizontal `octant` (`0..8`, 45° steps)
/// - bits `3..6`: `role` (`0..8`, index into [`QuadPresets::roles`])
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

/// Hardcoded base quad configurations selected by a cell's [`FoliageVariant`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct QuadPresets {
    /// Indexed by `role`; index 0 is the default for [`BlockVariant::DEFAULT`].
    pub roles: &'static [QuadPreset],
    /// Smallest quad length emitted after jitter, in blocks (texture content must fit inside it).
    pub min_length: f32,
    /// Shared width ratio of the texture.
    pub width: f32,
    /// Whether the quads move in the wind.
    pub sway: bool,
}

impl QuadPresets {
    /// Wind moves swaying quads by up to this many blocks.
    pub const SWAY_REACH: f32 = 0.1;
    /// Maximum random twist jitter added to each quad's base twist, in radians.
    pub const TWIST_JITTER: f32 = 0.11;

    /// Returns the preset for `role`, falling back to role 0 if out of range.
    pub fn preset(&self, role: u8) -> &QuadPreset {
        self.roles.get(role as usize).unwrap_or(&self.roles[0])
    }

    /// Largest quad length any preset can produce after jitter.
    pub fn max_length(&self) -> f32 {
        self.roles
            .iter()
            .flat_map(|r| r.quads.iter().map(|q| q.length * (1.0 + r.size_jitter)))
            .fold(0.0_f32, f32::max)
    }

    /// Largest distance any preset quad can reach outside its block.
    pub fn max_overhang(&self) -> f32 {
        let sway = if self.sway { Self::SWAY_REACH } else { 0.0 };
        let mut max_reach = 0.0_f32;
        for role in self.roles {
            for q in role.quads {
                let half = q.length * (1.0 + role.size_jitter) * 0.5;
                let half_w = half * q.width;
                let flat = (q.droop - role.droop_jitter).max(0.0);
                let steep = (q.droop + role.droop_jitter).min(std::f32::consts::FRAC_PI_2);
                let twist_max = (q.twist.abs() + Self::TWIST_JITTER).min(std::f32::consts::FRAC_PI_2);
                let twist_min = (q.twist.abs() - Self::TWIST_JITTER).max(0.0);
                let twist_sin = twist_max.sin();
                let side_w = half_w * twist_min.cos();

                let out = (1.0 + q.shift) * half * flat.cos() + half_w * twist_sin * flat.sin();
                let back = (1.0 - q.shift).max(0.0) * half * flat.cos() + half_w * twist_sin * flat.sin();
                let xz_out = (-q.inward).max(0.0) + role.pos_jitter + out.hypot(side_w);
                let xz_back = q.inward.max(0.0) + role.pos_jitter + back.hypot(side_w);
                let y_off = (0.5 - q.y).abs() + role.pos_jitter;
                let y_down = y_off + (1.0 + q.shift) * half * steep.sin() + half_w * twist_sin * flat.cos();
                let y_up =
                    y_off + (1.0 - q.shift).max(0.0) * half * steep.sin() + half_w * twist_sin * flat.cos();
                max_reach = max_reach.max(xz_out).max(xz_back).max(y_down).max(y_up);
            }
        }
        max_reach + sway - 0.5
    }
}

/// Registered together with a block; clients build their materials from it.
#[derive(Clone, Debug)]
pub struct BlockAppearance {
    pub faces: FaceTextures,
    /// Optional `[darker, lighter]` shade variants of the inner texture, selected by the upper
    /// 2 bits of `CellInfo::variant` (`shade == 0` uses the base texture).
    pub shade_textures: Option<[TextureRecipe; 2]>,
    pub presets: Option<QuadPresets>,
    pub branch: Option<BranchGeometry>,
}

impl BlockAppearance {
    pub fn all(texture: TextureRecipe) -> Self {
        Self {
            faces: FaceTextures::All(texture),
            shade_textures: None,
            presets: None,
            branch: None,
        }
    }

    pub fn column(top: TextureRecipe, side: TextureRecipe, bottom: TextureRecipe) -> Self {
        Self {
            faces: FaceTextures::Column { top, side, bottom },
            shade_textures: None,
            presets: None,
            branch: None,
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

    /// Uses a variant-oriented diagonal branch beam anchored inside the adjacent trunk cell.
    pub fn with_branch(mut self, width: u32) -> Self {
        assert!(width > 0 && width < TEXELS_PER_BLOCK);
        self.branch = Some(BranchGeometry { width });
        self
    }

    /// Uses hardcoded per-role quad presets with runtime jitter; see [`QuadPresets`].
    pub fn with_presets(mut self, presets: QuadPresets) -> Self {
        assert!(!presets.roles.is_empty(), "QuadPresets needs at least role 0");
        assert!(presets.roles.len() <= 8, "QuadPresets supports at most 8 roles");
        assert!(
            presets.max_overhang() <= MAX_MODEL_OVERHANG,
            "preset quads would reach {} blocks outside the block, the limit is {MAX_MODEL_OVERHANG}",
            presets.max_overhang()
        );
        let resolution = self.textures()[self.texture_index(None)].resolution();
        let max_len = presets.max_length();
        assert!(
            max_len * presets.width.max(1.0) * TEXELS_PER_BLOCK as f32 <= resolution as f32,
            "a texture of {resolution} pixels is too small for preset quads of {max_len} blocks"
        );
        self.presets = Some(presets);
        self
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
