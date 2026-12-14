//! Definitions of the default terrain blocks: behaviour and appearance, by registry name.

use crate::overworld::block::BlockBuilder;
use crate::overworld::block_appearance::{BlockAppearance, QuadScatter};
use crate::procedural_texture::graph::{self as t, CellOutput, Stamp, Tex};
use crate::procedural_texture::{Orientation, Palette, TextureRecipe};
use crate::registry::{Registry, StatelessBlock};

/// Pixel grid of terrain textures.
const RES: u32 = 32;
/// Tones per material. Most pixels use the middle three; the outer ones are for accents.
const TONES: u32 = 7;

/// A calm ramp around `mid`; `hue_shift` turns the lights (negative: towards yellow/red).
fn ramp(mid: u32, hue_shift: f32) -> Palette {
    Palette::ramp(mid, TONES, 0.17, hue_shift)
}

fn grass_palette() -> Palette {
    ramp(0x5f9640, -0.07)
}

fn dirt_palette() -> Palette {
    ramp(0x7d5c3c, -0.025)
}

fn stone_palette() -> Palette {
    ramp(0x7c7f83, 0.04)
}

fn bark_palette() -> Palette {
    ramp(0x665033, -0.02)
}

fn texture(palette: Palette, tone: Tex) -> TextureRecipe {
    TextureRecipe::new(RES, palette, tone)
}

/// Single pixels one tone lighter or darker.
fn flecks(per_256: f32, tone: f32) -> Tex {
    t::scatter(per_256, Stamp::pixel(tone))
}

// Tone graphs: every material has its own
// --------------------------------------------------------------------------------------------------------

/// Soft clumps with small light tufts.
fn grass_tone() -> Tex {
    let tufts = t::scatter(22.0, Stamp::pixels(&[(0, 0, 1.0, 1.0), (0, -1, 2.0, 0.5)]));
    (t::clusters(3.0) * 2.2).round() + tufts + flecks(12.0, -1.0)
}

/// Crumbly soil with a few pebbles (light on top, dark below).
fn dirt_tone() -> Tex {
    let pebbles = t::scatter(
        2.2,
        Stamp::pixels(&[
            (0, 0, 2.0, 1.0),
            (1, 0, 2.0, 1.0),
            (0, 1, 1.0, 1.0),
            (1, 1, 0.0, 1.0),
        ]),
    );
    ((t::clusters(3.0) * 2.4).round() + flecks(14.0, -1.0) + flecks(8.0, 1.0)).over(pebbles)
}

/// Short horizontal strata with hairline cracks.
fn stone_tone() -> Tex {
    let cracks = t::scatter(
        2.0,
        Stamp::Line {
            length: (2, 4),
            vertical: false,
            value: -2.0,
            jog: 0.5,
        },
    );
    (t::clusters_stretched(2.5, (2.4, 1.0)) * 2.6).round() + cracks + flecks(6.0, 1.0)
}

/// Nearly even, with drifts a little wider than tall and loose grains.
fn sand_tone() -> Tex {
    (t::clusters_stretched(4.0, (1.6, 1.0)) * 1.5).round() + flecks(9.0, 1.0) + flecks(6.0, -1.0)
}

/// Rounded stones of mixed tones, packed tightly.
fn gravel_tone() -> Tex {
    let stones = (t::cells(0, (8, 8), CellOutput::Tone) * 4.4).round();
    let gaps = t::cells(0, (8, 8), CellOutput::BorderDistance);
    gaps.select(0.5, t::constant(-2.0), stones) + flecks(8.0, 1.0)
}

/// Clear ice: long faint streaks, white cracks and trapped bubbles.
fn ice_tone() -> Tex {
    let cracks = t::scatter(
        1.4,
        Stamp::Line {
            length: (5, 11),
            vertical: false,
            value: 2.0,
            jog: 0.4,
        },
    );
    let streaks = t::clusters_stretched(2.5, (3.0, 1.0)) * 1.3;
    (streaks.round() + flecks(4.0, -1.0)).over(cracks) + flecks(3.0, 2.0)
}

/// Smooth drifts with single glints.
fn snow_tone() -> Tex {
    (t::clusters_stretched(5.0, (1.5, 1.0)) * 1.6).round() + flecks(5.0, 2.0)
}

/// Narrow vertical streaks with dark furrows.
fn bark_tone() -> Tex {
    let furrows = t::scatter(
        4.5,
        Stamp::Line {
            length: (3, 7),
            vertical: true,
            value: -2.0,
            jog: 0.0,
        },
    );
    (t::bands(2.0, true, 1.1) * 2.4 + t::clusters_stretched(3.0, (1.0, 2.5)) * 1.2)
        .round()
        .over(furrows)
}

/// Growth rings with a few radial cracks.
fn log_end_tone() -> Tex {
    let cracks = t::scatter(
        1.0,
        Stamp::Line {
            length: (3, 6),
            vertical: true,
            value: -2.0,
            jog: 0.3,
        },
    );
    (t::rings(4.5, 0.2) * 2.6 + t::clusters(3.0) * 0.8).round() + cracks
}

// Textures
// --------------------------------------------------------------------------------------------------------

fn stone() -> TextureRecipe {
    texture(stone_palette(), stone_tone()).oriented(Orientation::Mirror)
}

fn dirt() -> TextureRecipe {
    texture(dirt_palette(), dirt_tone()).oriented(Orientation::Free)
}

fn grass_top() -> TextureRecipe {
    texture(grass_palette(), grass_tone()).oriented(Orientation::Free)
}

/// Dirt with grass hanging over the top edge.
fn grass_side() -> TextureRecipe {
    let fringe = t::fringe((3, 7));
    // Darker towards the lower end of the overhang
    let shaded = grass_tone() + (t::ramp(true) + 0.36).select(0.0, t::constant(0.0), t::constant(-1.0));
    texture(dirt_palette(), dirt_tone())
        .overlay(texture(grass_palette(), shaded).visible_where(fringe))
        .oriented(Orientation::MirrorX)
}

fn sand() -> TextureRecipe {
    texture(ramp(0xdaca97, -0.02), sand_tone()).oriented(Orientation::Free)
}

fn gravel() -> TextureRecipe {
    texture(ramp(0x7f7b76, 0.03), gravel_tone()).oriented(Orientation::Free)
}

fn snow() -> TextureRecipe {
    texture(Palette::ramp(0xe6edf3, TONES, 0.06, 0.03), snow_tone()).oriented(Orientation::Free)
}

fn ice() -> TextureRecipe {
    texture(Palette::ramp(0xa9cde8, TONES, 0.09, 0.02), ice_tone()).oriented(Orientation::Free)
}

fn bark() -> TextureRecipe {
    texture(bark_palette(), bark_tone()).oriented(Orientation::Mirror)
}

fn log_end() -> TextureRecipe {
    texture(ramp(0xb08f58, -0.02), log_end_tone())
        .overlay(texture(bark_palette(), bark_tone()).visible_where(t::frame(3)))
        .oriented(Orientation::Free)
}

/// Foliage has no cube: every block is a few large leaf sprays that move in the wind. Turned
/// in their plane, so the crown does not show the block grid; large and close to the middle, so
/// neighbouring blocks still overlap.
fn leaf_sprays() -> QuadScatter {
    QuadScatter {
        count: 4,
        size: (1.25, 1.55),
        spread: 0.18,
        tilt: 0.8,
        roll: true,
        sway: true,
    }
}

/// One layer of a leaf spray: `count` leaves `length` pixels long, scattered over `spread` of the tile.
struct LeafLayer {
    palette: Palette,
    count: u32,
    length: (f32, f32),
    slenderness: f32,
    spread: f32,
}

/// A bushy spray for the loose quads of foliage blocks: a dense, darker core closes the gaps,
/// lighter leaves on top reach further out and keep the outline leafy. Patches of the outline
/// have a shadow edge.
fn leaf_spray(core: LeafLayer, outer: LeafLayer) -> TextureRecipe {
    let layer = |l: LeafLayer| {
        let leaves = t::leaves(l.count, l.length, l.slenderness, l.spread);
        texture(l.palette, leaves.clone()).visible_where(leaves)
    };
    layer(core)
        .overlay(layer(outer))
        .smooth_outline()
        .shadow_edges(t::noise((4, 4), 2).above(-0.08))
        .oriented(Orientation::Free)
}

/// Stone with nuggets of the given palette.
fn ore(nuggets: Palette) -> TextureRecipe {
    let spots = t::scatter(
        2.6,
        Stamp::pixels(&[
            (0, 0, 1.0, 1.0),
            (1, 0, 2.0, 1.0),
            (0, 1, -1.0, 1.0),
            (1, 1, 0.0, 1.0),
            (2, 0, 0.0, 0.5),
            (-1, 1, -1.0, 0.5),
            (1, -1, 1.0, 0.4),
        ]),
    );
    texture(stone_palette(), stone_tone())
        .overlay(texture(nuggets, spots.clone()).visible_where(spots))
        .oriented(Orientation::Mirror)
}

fn tall_grass() -> TextureRecipe {
    let blades = t::blades(11, (9, 26), 0.7, 6.0);
    texture(grass_palette(), blades.clone())
        .visible_where(blades)
        .oriented(Orientation::MirrorX)
}

fn flower(petals: Palette, heart: Palette) -> TextureRecipe {
    let stem = t::blades(1, (22, 22), 0.0, 0.0);
    let leaves = t::blades(3, (5, 10), 0.12, 5.0);
    let head = t::disc((0.5, 0.3), 6.0, 5);
    let middle = t::disc((0.5, 0.3), 1.8, 0);
    let green = grass_palette();
    texture(green.clone(), stem.clone() * 0.5)
        .visible_where(stem)
        .overlay(texture(green, leaves.clone()).visible_where(leaves))
        .overlay(texture(petals, head.clone()).visible_where(head))
        .overlay(texture(heart, t::constant(0.0)).visible_where(middle))
        .oriented(Orientation::MirrorX)
}

/// What a block is physically; decides its model and how light and liquids pass.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BlockKind {
    /// Opaque full cube.
    Solid,
    /// Full cube that lets light through, dimming it (ice).
    Clear { light_attenuation: u8 },
    /// Loose leaves filling a block: solid to walk on, lets light through, dimming it.
    Foliage { light_attenuation: u8 },
    /// Crossed sprites without collision.
    Plant,
}

pub struct BlockDef {
    pub name: &'static str,
    pub kind: BlockKind,
    pub appearance: BlockAppearance,
}

fn def(name: &'static str, kind: BlockKind, appearance: BlockAppearance) -> BlockDef {
    BlockDef {
        name,
        kind,
        appearance,
    }
}

pub fn terrain_blocks() -> Vec<BlockDef> {
    use BlockAppearance as A;
    use BlockKind::*;
    let foliage_kind = Foliage { light_attenuation: 2 };

    vec![
        def("stone", Solid, A::all(stone())),
        def("dirt", Solid, A::all(dirt())),
        def("grass", Solid, A::column(grass_top(), grass_side(), dirt())),
        def("sand", Solid, A::all(sand())),
        def("gravel", Solid, A::all(gravel())),
        def("snow", Solid, A::all(snow())),
        def("ice", Clear { light_attenuation: 2 }, A::all(ice())),
        def("log", Solid, A::column(log_end(), bark(), log_end())),
        def(
            "leaves",
            foliage_kind,
            A::all(leaf_spray(
                LeafLayer {
                    palette: ramp(0x3a6430, -0.06),
                    count: 120,
                    length: (6.0, 9.0),
                    slenderness: 0.5,
                    spread: 0.66,
                },
                LeafLayer {
                    palette: ramp(0x457632, -0.06),
                    count: 40,
                    length: (6.0, 10.0),
                    slenderness: 0.42,
                    spread: 0.86,
                },
            ))
            .with_scatter(leaf_sprays()),
        ),
        def(
            "spruce_leaves",
            foliage_kind,
            A::all(leaf_spray(
                LeafLayer {
                    palette: ramp(0x244b36, -0.03),
                    count: 170,
                    length: (5.0, 8.0),
                    slenderness: 0.32,
                    spread: 0.66,
                },
                LeafLayer {
                    palette: ramp(0x2c5a40, -0.03),
                    count: 55,
                    length: (5.0, 8.0),
                    slenderness: 0.3,
                    spread: 0.8,
                },
            ))
            .with_scatter(leaf_sprays()),
        ),
        def(
            "coal_ore",
            Solid,
            A::all(ore(Palette::ramp(0x2b2b31, 5, 0.3, 0.0))),
        ),
        def(
            "iron_ore",
            Solid,
            A::all(ore(Palette::ramp(0xb98862, 5, 0.2, -0.02))),
        ),
        def("tall_grass", Plant, A::all(tall_grass())),
        def(
            "flower_red",
            Plant,
            A::all(flower(
                Palette::ramp(0xc8433f, 5, 0.2, -0.03),
                Palette::colors(&[0xe9bf3a]),
            )),
        ),
        def(
            "flower_yellow",
            Plant,
            A::all(flower(
                Palette::ramp(0xe6b534, 5, 0.18, -0.03),
                Palette::colors(&[0x8a5a22]),
            )),
        ),
    ]
}

/// Block models of the kinds of terrain blocks.
pub struct TerrainModels {
    pub solid: u16,
    /// Collision only; the visible geometry comes from the appearance's scattered quads.
    pub foliage: u16,
    pub plant: u16,
}

/// Registers [`terrain_blocks`].
pub fn register_terrain_blocks(reg: &mut Registry, models: &TerrainModels) {
    for block in terrain_blocks() {
        let builder = match block.kind {
            BlockKind::Solid => BlockBuilder::new(models.solid),
            BlockKind::Clear { light_attenuation } => BlockBuilder::new(models.solid)
                .with_can_pass_light(true)
                .with_light_attenuation(light_attenuation),
            BlockKind::Foliage { light_attenuation } => BlockBuilder::new(models.foliage)
                .with_transparent(true)
                .with_can_pass_light(true)
                .with_light_attenuation(light_attenuation),
            BlockKind::Plant => BlockBuilder::new(models.plant)
                .with_transparent(true)
                .with_can_pass_light(true)
                .with_can_pass_liquid(true),
        };
        let id = reg.register_named_block::<StatelessBlock>(block.name, builder);
        reg.set_block_appearance(id, block.appearance);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writes all terrain textures into one sheet, for visual inspection. Each texture is tiled 4x4
    /// with a random orientation per tile, as block faces show it:
    /// `TEXTURE_PREVIEW=/path/sheet.png cargo test -p base -- --ignored render_terrain_texture_sheet`
    #[test]
    #[ignore]
    fn render_terrain_texture_sheet() {
        use crate::procedural_texture::graph::mix;

        let path = std::env::var("TEXTURE_PREVIEW").unwrap_or_else(|_| "terrain_textures.png".into());
        let textures: Vec<(&str, TextureRecipe)> = terrain_blocks()
            .iter()
            .flat_map(|b| {
                let textures = b.appearance.textures();
                textures
                    .into_iter()
                    .map(|t| (b.name, t.clone()))
                    .collect::<Vec<_>>()
            })
            .collect();

        let (res, scale, repeat, columns) = (RES as usize, 2usize, 4usize, 7usize);
        let tile = res * scale * repeat;
        let (cell, rows) = (tile + 8, textures.len().div_ceil(columns));
        let (width, height) = (columns * cell + 8, rows * cell + 8);
        let mut sheet = vec![40u8; width * height * 3];

        for (i, (name, recipe)) in textures.iter().enumerate() {
            let seed = name.bytes().fold(i as u64, |h, b| h * 31 + b as u64);
            let img = recipe.render(seed);
            let (ox, oy) = (8 + (i % columns) * cell, 8 + (i / columns) * cell);
            for y in 0..tile {
                for x in 0..tile {
                    // Same variants as the client picks per block face
                    let choice = mix(seed, ((y / scale / res) * repeat + x / scale / res) as u64);
                    let (mut u, mut v) = (x / scale % res, y / scale % res);
                    let (flip_u, flip_v, transpose) = match recipe.orientation() {
                        Orientation::Fixed => (false, false, false),
                        Orientation::MirrorX => (choice & 1 != 0, false, false),
                        Orientation::Mirror => (choice & 1 != 0, choice & 2 != 0, false),
                        Orientation::Free => (choice & 1 != 0, choice & 2 != 0, choice & 4 != 0),
                    };
                    if flip_u {
                        u = res - 1 - u;
                    }
                    if flip_v {
                        v = res - 1 - v;
                    }
                    if transpose {
                        (u, v) = (v, u);
                    }
                    let src = (v * res + u) * 4;
                    let dst = ((oy + y) * width + ox + x) * 3;
                    // Transparent pixels show a checkerboard
                    let checker = if (x / 8 + y / 8) % 2 == 0 { 200 } else { 235 };
                    let px = if img.rgba[src + 3] == 255 {
                        [img.rgba[src], img.rgba[src + 1], img.rgba[src + 2]]
                    } else {
                        [checker; 3]
                    };
                    sheet[dst..dst + 3].copy_from_slice(&px);
                }
            }
        }
        common::image::save_buffer(
            &path,
            &sheet,
            width as u32,
            height as u32,
            common::image::ColorType::Rgb8,
        )
        .unwrap();
    }
}
