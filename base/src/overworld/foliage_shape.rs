//! Foliage: every block of leaves shows a few loose quads with a whole cushion or bough each. They
//! lean in different directions and reach into the blocks around, so a crown is full and uneven from
//! everywhere, although none of them ever turns or hides. The arrangements are made in advance; a
//! block picks one by its position.

use crate::overworld::plant_shape::area_uv;
use crate::procedural_texture::TEXELS_PER_BLOCK;
use crate::procedural_texture::drawing::Area;
use crate::procedural_texture::graph::Rng;
use common::glm::{Vec2, Vec3};
use std::f32::consts::{FRAC_PI_4, TAU};
use std::sync::Arc;

/// Wind moves leaves by up to this many blocks.
pub const SWAY_REACH: f32 = 0.1;
/// Arrangements per role: enough that a crown does not repeat visibly.
const ARRANGEMENTS: u64 = 64;

/// How one quad of a block that looks towards +X is placed. Angles are in radians, lengths in blocks.
#[derive(Copy, Clone, Debug)]
pub(crate) struct LeafPose {
    /// Direction it hangs in: 0 is straight out of the crown.
    pub yaw: f32,
    /// How far it hangs below level.
    pub droop: f32,
    /// Shift of its middle back into the crown.
    pub inward: f32,
    /// Height of its middle in the block.
    pub y: f32,
    /// Shift towards its lower end, as a share of half its length.
    pub shift: f32,
    /// Turn around its middle line, to one side in every other block.
    pub twist: f32,
}

/// The largest random differences between blocks to either side.
#[derive(Copy, Clone, Debug)]
pub(crate) struct LeafJitter {
    pub position: f32,
    pub yaw: f32,
    pub droop: f32,
    pub twist: f32,
}

#[derive(Copy, Clone, Debug)]
pub(crate) struct LeafRole {
    pub poses: &'static [LeafPose],
    /// Turned at random as a whole instead of out of the crown.
    pub any_direction: bool,
    pub jitter: LeafJitter,
    /// Where the surface of the crown looks here, for a block that looks towards +X.
    pub surface: Vec3,
}

#[derive(Copy, Clone, Debug)]
pub struct FoliageQuad {
    /// Relative to the block. In the order of block quads: top left, bottom left, top right, bottom
    /// right of what the texture shows.
    pub corners: [Vec3; 4],
    pub tex_uv: [Vec2; 4],
    /// Of the light.
    pub normal: Vec3,
}

impl FoliageQuad {
    /// Turned around the axis of the block by `angle`, from X towards Z.
    fn turned(&self, angle: f32) -> Self {
        let axis = Vec3::new(0.5, 0.0, 0.5);
        Self {
            corners: self.corners.map(|p| turned(p - axis, angle) + axis),
            tex_uv: self.tex_uv,
            normal: turned(self.normal, angle),
        }
    }
}

fn turned(v: Vec3, angle: f32) -> Vec3 {
    let (sin, cos) = angle.sin_cos();
    Vec3::new(v.x * cos - v.z * sin, v.y, v.x * sin + v.z * cos)
}

type Arrangement = Vec<FoliageQuad>;

#[derive(Clone, Debug)]
pub struct FoliageShape {
    /// By role and choice.
    roles: Arc<[Vec<Arrangement>]>,
}

impl FoliageShape {
    /// The quads show the `areas` of a texture with `resolution` pixels. `roles` are those of a
    /// [`FoliageVariant`](super::block_appearance::FoliageVariant).
    pub(crate) fn new(roles: &[LeafRole], areas: &[Area], resolution: u32) -> Self {
        assert!((1..=8).contains(&roles.len()), "a block stores up to 8 roles");
        let arrangements = roles.iter().enumerate().map(|(i, role)| {
            (0..ARRANGEMENTS)
                .map(|choice| {
                    let mut rng = Rng(choice << 8 | i as u64);
                    arrange(role, areas, resolution, choice % 2 == 0, &mut rng)
                })
                .collect()
        });
        Self {
            roles: arrangements.collect(),
        }
    }

    /// The quads of a block. `choice` is a random number that belongs to it, even in every other block.
    pub fn quads(&self, role: u8, octant: u8, choice: u32) -> impl Iterator<Item = FoliageQuad> + '_ {
        // Worlds may hold roles from before; they look like the first one
        let arrangements = self.roles.get(role as usize).unwrap_or(&self.roles[0]);
        let arrangement = &arrangements[choice as usize % arrangements.len()];
        arrangement
            .iter()
            .map(move |quad| quad.turned(octant as f32 * FRAC_PI_4))
    }

    /// Every quad a block can show.
    pub fn all_quads(&self) -> impl Iterator<Item = FoliageQuad> + '_ {
        (0..self.roles.len() as u8)
            .flat_map(|role| (0..8).map(move |octant| (role, octant)))
            .flat_map(move |(role, octant)| {
                (0..ARRANGEMENTS as u32).flat_map(move |choice| self.quads(role, octant, choice))
            })
    }

    /// Largest distance a quad reaches outside of the block, also in the wind.
    pub fn max_overhang(&self) -> f32 {
        self.all_quads()
            .flat_map(|quad| quad.corners)
            .flat_map(|p| [p.x, p.y, p.z])
            .map(|v| (-v).max(v - 1.0) + SWAY_REACH)
            .fold(0.0, f32::max)
    }
}

fn arrange(role: &LeafRole, areas: &[Area], resolution: u32, is_even: bool, rng: &mut Rng) -> Arrangement {
    /// How much the light follows the surface of the crown instead of each quad: enough that crowns
    /// look round, and little enough that one sees how the leaves lie.
    const CROWN_SHARE: f32 = 0.5;
    /// Share of the jitter of the height that all quads of a block have in common, so blocks form no
    /// rows.
    const COMMON_HEIGHT: f32 = 0.6;

    let jitter = role.jitter;
    let block_yaw = if role.any_direction {
        rng.range(0.0, TAU)
    } else {
        0.0
    };
    let block_height = jitter.position * COMMON_HEIGHT * rng.range(-1.0, 1.0);
    // Neighbours twist to different sides, so a crown never looks skewed
    let side = if is_even { 1.0 } else { -1.0 };

    let quad = |pose: &LeafPose| {
        let area = rng.pick(areas);
        let yaw = block_yaw + pose.yaw + jitter.yaw * rng.range(-1.0, 1.0);
        let droop = pose.droop + jitter.droop * rng.range(-1.0, 1.0);
        let twist = pose.twist * side + jitter.twist * rng.range(-1.0, 1.0);

        let out = Vec3::new(yaw.cos(), 0.0, yaw.sin());
        let up = Vec3::y() * droop.sin() - out * droop.cos();
        let level = Vec3::new(-out.z, 0.0, out.x);
        let right = level * twist.cos() + up.cross(&level) * twist.sin();

        let half = |pixels: u32| pixels as f32 / TEXELS_PER_BLOCK as f32 * 0.5;
        let (right, up) = (right * half(area.width), up * half(area.height));
        let inward = turned(Vec3::x(), block_yaw) * pose.inward;
        let middle = Vec3::new(
            0.5 + jitter.position * rng.range(-1.0, 1.0),
            pose.y + block_height + jitter.position * (1.0 - COMMON_HEIGHT) * rng.range(-1.0, 1.0),
            0.5 + jitter.position * rng.range(-1.0, 1.0),
        ) - inward
            - up * pose.shift;

        let outside = up.cross(&right).normalize();
        let surface = turned(role.surface, block_yaw);
        FoliageQuad {
            corners: [up - right, -up - right, up + right, right - up].map(|corner| middle + corner),
            tex_uv: area_uv(area, resolution, rng.unit() < 0.5),
            normal: (outside * (1.0 - CROWN_SHARE) + surface * CROWN_SHARE).normalize(),
        }
    };
    role.poses.iter().map(quad).collect()
}
