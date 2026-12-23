//! Looks of the foliage of trees: round cushions of small leaves, and hanging boughs of needles. The
//! rules for their style are in STIL.md.

use super::content::GRAIN;
use crate::overworld::block_appearance::BlockAppearance;
#[cfg(doc)]
use crate::overworld::block_appearance::{BroadleafRole, ConiferRole};
use crate::overworld::foliage_shape::{FoliageShape, LeafJitter, LeafPose, LeafRole};
use crate::procedural_texture::drawing::{Area, Shape};
use crate::procedural_texture::graph as t;
use crate::procedural_texture::{Palette, TextureRecipe, shift_color};
use common::glm::Vec3;

/// Pixel grid of foliage textures: four cushions or boughs side by side.
const RES: u32 = 128;

/// Starts from the green of the ground, a little darker below and warmer above.
const BROADLEAF: [u32; 6] = [0x365f2a, 0x3f6d2f, 0x487a34, 0x52873a, 0x5d9441, 0x6aa14a];
const SPRUCE: [u32; 6] = [0x264a2a, 0x2e5731, 0x376438, 0x427141, 0x4f7f4b, 0x5d8d55];

/// An area of each of the four sizes in the middle of each quarter of the texture.
fn quarters(sizes: [(u32, u32); 4]) -> [Area; 4] {
    const QUARTER: u32 = RES / 2;
    std::array::from_fn(|i| {
        let (width, height) = sizes[i];
        Area::new(
            i as u32 % 2 * QUARTER + (QUARTER - width) / 2,
            i as u32 / 2 * QUARTER + (QUARTER - height) / 2,
            width,
            height,
        )
    })
}

/// `shapes` in the colors `palette`, and darker and lighter ones for some of the trees.
fn foliage(palette: [u32; 6], shapes: Vec<(Area, Shape)>, shape: FoliageShape) -> BlockAppearance {
    let texture = |hue: f32, brightness: f32| {
        let palette = Palette::colors(&palette.map(|rgb| shift_color(rgb, hue, brightness)));
        let drawing = t::drawing(shapes.clone());
        let tone = &drawing - palette.middle() as f32;
        TextureRecipe::new(RES, palette, tone)
            .visible_where(drawing)
            .smooth_outline()
            .grained(GRAIN)
    };
    BlockAppearance::foliage(texture(0.0, 0.0), shape)
        .with_shade_textures([texture(0.012, -0.09), texture(-0.012, 0.08)])
}

/// See [`LeafPose`]; `yaw` and `twist` are in degrees.
const fn pose(yaw: f32, droop: f32, inward: f32, y: f32, shift: f32, twist: f32) -> LeafPose {
    LeafPose {
        yaw: yaw.to_radians(),
        droop,
        inward,
        y,
        shift,
        twist: twist.to_radians(),
    }
}

const fn jitter(position: f32, yaw: f32, droop: f32) -> LeafJitter {
    LeafJitter {
        position,
        yaw: yaw.to_radians(),
        droop,
        twist: 0.11,
    }
}

/// In the order of [`BroadleafRole`].
fn broadleaf_roles() -> [LeafRole; 4] {
    const CORE: &[LeafPose] = &[
        pose(0.0, 1.12, 0.0, 0.42, 0.0, 16.0),
        pose(46.0, 1.24, 0.0, 0.58, 0.0, -18.0),
        pose(92.0, 1.08, 0.0, 0.46, 0.0, 18.0),
        pose(138.0, 1.20, 0.0, 0.54, 0.0, -16.0),
    ];
    // Closes the crown from above without making it flat
    const TOP: &[LeafPose] = &[
        pose(0.0, 0.72, 0.08, 0.46, 0.0, 16.0),
        pose(0.0, 1.08, -0.02, 0.56, 0.04, -18.0),
        pose(-56.0, 1.12, 0.06, 0.40, 0.0, 18.0),
        pose(56.0, 1.12, 0.06, 0.52, 0.0, -18.0),
    ];
    const SIDE: &[LeafPose] = &[
        pose(0.0, 1.16, -0.06, 0.48, 0.04, 16.0),
        pose(-52.0, 1.10, 0.04, 0.58, 0.0, -18.0),
        pose(52.0, 1.10, 0.04, 0.42, 0.0, 18.0),
        pose(90.0, 1.22, 0.14, 0.52, 0.0, -16.0),
    ];
    // Hangs, so the crown stays full from below
    const UNDER: &[LeafPose] = &[
        pose(0.0, 0.74, 0.10, 0.58, 0.0, 16.0),
        pose(-44.0, 1.12, 0.04, 0.46, 0.08, -18.0),
        pose(44.0, 1.12, 0.04, 0.54, 0.08, 18.0),
        pose(88.0, 1.22, 0.16, 0.50, 0.0, -16.0),
    ];
    let role = |poses, any_direction, jitter, surface: Vec3| LeafRole {
        poses,
        any_direction,
        jitter,
        surface: surface.normalize(),
    };
    [
        role(CORE, true, jitter(0.17, 20.0, 0.13), Vec3::y()),
        role(TOP, false, jitter(0.16, 20.0, 0.12), Vec3::new(0.35, 1.0, 0.0)),
        role(SIDE, false, jitter(0.17, 20.0, 0.13), Vec3::new(1.0, 0.45, 0.0)),
        role(UNDER, false, jitter(0.16, 20.0, 0.12), Vec3::new(0.8, -0.5, 0.0)),
    ]
}

/// In the order of [`ConiferRole`].
fn spruce_roles() -> [LeafRole; 4] {
    const TIP: &[LeafPose] = &[
        pose(0.0, 1.18, 0.0, 0.56, 0.45, 0.0),
        pose(72.0, 1.18, 0.0, 0.56, 0.45, 0.0),
        pose(144.0, 1.18, 0.0, 0.56, 0.45, 0.0),
        pose(216.0, 1.18, 0.0, 0.56, 0.45, 0.0),
        pose(288.0, 1.18, 0.0, 0.56, 0.45, 0.0),
    ];
    const COLLAR: &[LeafPose] = &[
        pose(-32.0, 1.24, 0.42, 0.48, 0.22, 14.0),
        pose(32.0, 1.24, 0.42, 0.48, 0.22, -14.0),
        pose(-48.0, 0.98, 0.42, 0.50, 0.42, 12.0),
        pose(0.0, 0.96, 0.42, 0.52, 0.42, 22.0),
        pose(48.0, 0.98, 0.42, 0.50, 0.42, -12.0),
    ];
    const TIER_INNER: &[LeafPose] = &[
        pose(0.0, 0.48, -0.18, 0.52, 0.0, 34.0),
        pose(15.0, 1.22, 0.34, 0.48, 0.22, -15.0),
        pose(-42.0, 0.94, 0.22, 0.50, 0.42, 14.0),
        pose(0.0, 0.92, 0.22, 0.50, 0.42, -20.0),
        pose(42.0, 0.94, 0.22, 0.50, 0.42, -14.0),
    ];
    const TIER_EDGE: &[LeafPose] = &[
        pose(0.0, 0.46, 0.36, 0.54, 0.0, 30.0),
        pose(-46.0, 1.02, 0.42, 0.46, 0.42, 14.0),
        pose(-15.0, 0.98, 0.42, 0.46, 0.42, -16.0),
        pose(15.0, 0.98, 0.42, 0.46, 0.42, 16.0),
        pose(46.0, 1.02, 0.42, 0.46, 0.42, -14.0),
    ];
    // Lit like the sides of a cone, the tip from above
    let role = |poses, any_direction, jitter| LeafRole {
        poses,
        any_direction,
        jitter,
        surface: if any_direction {
            Vec3::y()
        } else {
            Vec3::new(0.55, 0.8, 0.0).normalize()
        },
    };
    [
        role(TIP, true, jitter(0.06, 14.0, 0.08)),
        role(COLLAR, false, jitter(0.10, 14.0, 0.09)),
        role(TIER_INNER, false, jitter(0.11, 14.0, 0.09)),
        role(TIER_EDGE, false, jitter(0.10, 16.0, 0.10)),
    ]
}

pub fn broadleaf() -> BlockAppearance {
    let areas = quarters([(48, 48), (48, 48), (46, 46), (46, 46)]);
    let shapes = areas
        .iter()
        .map(|area| (*area, Shape::LeafCushion { count: 90 }))
        .collect();
    foliage(
        BROADLEAF,
        shapes,
        FoliageShape::new(&broadleaf_roles(), &areas, RES),
    )
}

pub fn spruce() -> BlockAppearance {
    let areas = quarters([(34, 46); 4]);
    let shapes = areas.iter().map(|area| (*area, Shape::NeedleBough)).collect();
    foliage(SPRUCE, shapes, FoliageShape::new(&spruce_roles(), &areas, RES))
}

#[cfg(test)]
mod tests {
    use super::*;
    use common::glm::Vec2;

    #[test]
    fn foliage_shows_whole_cushions() {
        for appearance in [broadleaf(), spruce()] {
            let shape = appearance.foliage.as_ref().unwrap();
            let mut areas: Vec<[i32; 4]> = Vec::new();
            for quad in shape.all_quads() {
                assert!((quad.normal.norm() - 1.0).abs() < 1e-3);
                let pixels = |uv: Vec2| uv.map(|v| (v * RES as f32).round() as i32);
                let (p, q) = (pixels(quad.tex_uv[0]), pixels(quad.tex_uv[3]));
                areas.push([p.x.min(q.x), p.y, p.x.max(q.x), q.y]);
            }
            areas.sort_unstable();
            areas.dedup();
            assert_eq!(areas.len(), 4, "every shape is in use");

            for recipe in appearance.textures() {
                for seed in 0..8 {
                    let image = recipe.render(seed);
                    let filled = |x: i32, y: i32| image.rgba[((y * RES as i32 + x) * 4 + 3) as usize] > 0;
                    for area @ [x0, y0, x1, y1] in &areas {
                        // Nothing is cut off at the edges, and much of the area is covered
                        let edge = (*x0..*x1).any(|x| filled(x, *y0) || filled(x, y1 - 1))
                            || (*y0..*y1).any(|y| filled(*x0, y) || filled(x1 - 1, y));
                        assert!(!edge, "{area:?} is cut off");
                        let pixels = (*y0..*y1).flat_map(|y| (*x0..*x1).map(move |x| (x, y)));
                        let covered = pixels.filter(|(x, y)| filled(*x, *y)).count() as i32;
                        assert!(
                            covered * 5 > (x1 - x0) * (y1 - y0) * 2,
                            "{area:?} is mostly empty"
                        );
                    }
                }
            }
        }
    }
}
