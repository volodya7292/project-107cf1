//! Definitions of the default terrain blocks: behaviour and appearance, by registry name.

use crate::overworld::block::BlockBuilder;
use crate::overworld::block_appearance::{BlockAppearance, QuadScatter};
use crate::procedural_texture::graph::{self as t, CellOutput, LumpOutput, Stamp, Tex};
use crate::procedural_texture::{Orientation, Palette, TEXELS_PER_BLOCK, TextureRecipe};
use crate::registry::{Registry, StatelessBlock};

/// Pixel grid of terrain textures: one block.
const RES: u32 = TEXELS_PER_BLOCK;
/// Pixel grid of leaf sprays: their quads are larger than a block.
const SPRAY_RES: u32 = 2 * TEXELS_PER_BLOCK;
/// Fine grain over every texture, as Pixelhain's "Körnung".
const GRAIN: f32 = 0.1;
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

/// Nine tones for [`t::stones`]: a warm gray, steeper towards the light.
fn stone_palette() -> Palette {
    Palette::colors(&[
        0x5f5556, 0x6b6263, 0x776d70, 0x82797d, 0x918a90, 0xa7a0a2, 0xb9b5b9, 0xc7c2c3, 0xdce2ee,
    ])
}

/// White with light blue shadows; most pixels use the lighter half.
fn snow_palette() -> Palette {
    Palette::colors(&[
        0xbfcfe9, 0xcddcf3, 0xdce9f9, 0xecf3fc, 0xf6f9fe, 0xfcfdff, 0xffffff,
    ])
}

fn bark_palette() -> Palette {
    ramp(0x665033, -0.02)
}

fn texture(palette: Palette, tone: Tex) -> TextureRecipe {
    TextureRecipe::new(RES, palette, tone).grained(GRAIN)
}

/// Pulls each pixel `amount` of the way to the mean of itself (counted twice) and its four
/// neighbours, in whole steps: rounder shapes and softer bevels.
fn soften(tone: &Tex, amount: f32) -> Tex {
    let mean = (tone.shift(1, 0) + tone.shift(-1, 0) + tone.shift(0, 1) + tone.shift(0, -1) + tone * 2.0)
        * (1.0 / 6.0);
    (tone + (mean - tone) * amount).round()
}

/// Single pixels one tone lighter or darker.
fn flecks(per_256: f32, tone: f32) -> Tex {
    t::scatter(per_256, Stamp::pixel(tone))
}

// Tone graphs: every material has its own
// --------------------------------------------------------------------------------------------------------

/// Lumps of one layout: their shaded tones and a random value per lump (for tints).
fn lumps(layout: u32, grid: u32, size: (f32, f32)) -> (Tex, Tex) {
    (
        t::lumps(layout, grid, size, LumpOutput::Tone),
        t::lumps(layout, grid, size, LumpOutput::Id),
    )
}

/// Hand-drawn tufts of grass seen from above: `b` a light blade tip, `c` a blade, `d` the shadow
/// at the root.
const GRASS_TUFTS: [&[&str]; 4] = [
    &["b.b", "c.c", ".c."],
    &["b...b", "c.b.c", ".ccc.", "..d.."],
    &[".b..", "bc.b", "c.cc", ".cc.", "..d."],
    &["b..", "cb.", "c.b", ".cc", ".d."],
];

/// [`GRASS_TUFTS`], each also mirrored, `per_256` per 16x16 pixels in all.
fn grass_tufts(per_256: f32) -> Tex {
    let stamps = GRASS_TUFTS.iter().flat_map(|rows| {
        [false, true].map(|mirror| {
            let mut pixels = Vec::new();
            for (y, row) in rows.iter().enumerate() {
                for (x, c) in row.chars().enumerate() {
                    let tone = match c {
                        'b' => 1.0,
                        'c' => -1.0,
                        'd' => -2.0,
                        _ => continue,
                    };
                    let x = if mirror { -(x as i32) } else { x as i32 };
                    pixels.push((x, y as i32, tone, 1.0));
                }
            }
            t::scatter(per_256 / (2 * GRASS_TUFTS.len()) as f32, Stamp::pixels(&pixels))
        })
    });
    stamps.reduce(|all, s| all.over(s)).unwrap()
}

/// Pairs of pixels `tone` steps off, lying or standing, `per_256` per 16x16 pixels.
fn specks(per_256: f32, tone: f32) -> Tex {
    let lying = t::scatter(
        per_256 / 2.0,
        Stamp::pixels(&[(0, 0, tone, 1.0), (1, 0, tone, 1.0)]),
    );
    let standing = t::scatter(
        per_256 / 2.0,
        Stamp::pixels(&[(0, 0, tone, 1.0), (0, 1, tone, 1.0)]),
    );
    lying.over(standing)
}

/// A mask covering where `field` lies in `lo..hi`. For cell tones (uniform in `[-0.5, 0.5]`):
/// a random share `hi - lo` of the cells.
fn band(field: &Tex, lo: f32, hi: f32) -> Tex {
    field.select(lo, 0.0, field.select(hi, 1.0, 0.0)).above(0.5)
}

/// Crumbly soil: small packed clods lit from the top left, a few grey pebbles. Some clods are
/// redder, some greyer.
fn dirt() -> TextureRecipe {
    let (clods, ids) = lumps(1, 7, (4.0, 7.0));
    let (pebbles, _) = lumps(4, 2, (3.5, 5.0));
    texture(dirt_palette(), clods)
        .tinted(ramp(0x815a3b, -0.025), band(&ids, 0.05, 0.3))
        .tinted(ramp(0x76593e, -0.02), band(&ids, -0.45, -0.25))
        .overlay(texture(ramp(0x80705f, 0.0), pebbles.clone()).visible_where(pebbles))
        .oriented(Orientation::Fixed)
}

/// Cobblestones with a soft bevel, lit from the top left.
fn stone() -> TextureRecipe {
    texture(stone_palette(), soften(&t::stones(0, 4), 0.85)).oriented(Orientation::Fixed)
}

/// Wind ripples in patches of changing direction, a light crest with a dark lee side below and
/// right of it, and evenly spread grains, some of them warmer.
fn sand() -> TextureRecipe {
    let crest = t::ripples(5, 0.3).select(0.3, 0.0, 1.0);
    let lee = (crest.shift(1, 1) - &crest).max(0.0);
    let warm = specks(2.0, 1.0);
    let tone = &crest - lee + specks(2.5, -1.0) + &warm;
    texture(ramp(0xdaca97, -0.02), tone)
        .tinted(ramp(0xdfc990, -0.02), warm)
        .oriented(Orientation::Fixed)
}

/// Rounded stones of mixed tones, packed tightly.
fn gravel_tone() -> Tex {
    let stones = (t::cells(0, (8, 8), CellOutput::Tone) * 4.4).round();
    let gaps = t::cells(0, (8, 8), CellOutput::BorderDistance);
    gaps.select(0.5, t::constant(-2.0), stones) + flecks(8.0, 1.0)
}

/// Clear ice: flat plates that differ only a little in color, and loose white cracks.
fn ice() -> TextureRecipe {
    let cracks = t::scatter(
        1.4,
        Stamp::Line {
            length: (5, 11),
            vertical: false,
            value: 2.0,
            jog: 0.4,
        },
    );
    let (_, ids) = lumps(3, 3, (13.0, 17.0));
    texture(
        Palette::ramp(0xa9cde8, TONES, 0.09, 0.02),
        t::constant(0.0).over(cracks),
    )
    .tinted(Palette::ramp(0x9dc6e7, TONES, 0.09, 0.02), band(&ids, -0.5, -0.2))
    .tinted(Palette::ramp(0xb2d2e9, TONES, 0.09, 0.02), band(&ids, 0.25, 0.5))
    .oriented(Orientation::Fixed)
}

/// Powder snow: many small clumps lit from the top left, a few sparkles. White with light blue
/// shadows; the grain only lightens, or the snow looks dirty.
fn snow() -> TextureRecipe {
    let (clumps, _) = lumps(3, 6, (4.0, 7.0));
    let sparkles = t::scatter(1.0, Stamp::pixels(&[(0, 0, 2.0, 1.0), (1, 0, 1.0, 1.0)]));
    texture(snow_palette(), soften(&(clumps * 0.35 + 0.8), 0.7) + sparkles)
        .lightly_grained(GRAIN)
        .oriented(Orientation::Fixed)
        .sparkling()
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

/// A calm meadow: soft clumps lit from the top left, tufts of blades scattered over it.
fn grass_top() -> TextureRecipe {
    let (clumps, _) = lumps(5, 6, (4.0, 8.0));
    let tufts = grass_tufts(5.0);
    texture(grass_palette(), soften(&(clumps * 0.4), 0.7))
        .overlay(texture(grass_palette(), tufts.clone()).visible_where(tufts))
        .oriented(Orientation::Fixed)
}

/// Dirt with grass hanging over the top third, darker at its lower end, and a thin shadow below.
fn grass_side() -> TextureRecipe {
    let fringe = t::fringe((8, 13));
    let (clumps, _) = lumps(5, 6, (4.0, 8.0));
    let blades = t::scatter(
        6.0,
        Stamp::Line {
            length: (2, 3),
            vertical: true,
            value: 1.0,
            jog: 0.0,
        },
    );
    let lower = (&fringe - fringe.shift(0, -2)).max(0.0);
    let grass = soften(&(clumps * 0.4), 0.7) + blades - lower;
    // One row of shadow below the overhang
    let shadow = (fringe.shift(0, 1) - &fringe).max(0.0);
    let tone = shadow.select(0.5, grass, t::constant(0.0));
    let overhang = texture(grass_palette(), tone)
        .tinted(ramp(0x5c4430, -0.02), shadow.above(0.5))
        .visible_where((&fringe + fringe.shift(0, 1)).above(0.5));
    dirt().overlay(overhang)
}

fn gravel() -> TextureRecipe {
    texture(ramp(0x7f7b76, 0.03), gravel_tone()).oriented(Orientation::Free)
}

fn bark() -> TextureRecipe {
    texture(bark_palette(), bark_tone()).oriented(Orientation::Mirror)
}

fn log_end() -> TextureRecipe {
    texture(ramp(0xb08f58, -0.02), log_end_tone())
        .overlay(texture(bark_palette(), bark_tone()).visible_where(t::frame(3)))
        .oriented(Orientation::Free)
}

/// Foliage has no cube: every block is a few large leaf sprays that move in the wind. Large and
/// close to the middle, so neighbouring blocks still overlap. Not turned in their plane: their
/// pixels stay upright like those of the blocks.
fn leaf_sprays() -> QuadScatter {
    QuadScatter {
        count: 4,
        size: (1.25, 1.55),
        spread: 0.18,
        tilt: 0.8,
        roll: false,
        sway: true,
    }
}

/// One layer of a leaf spray: `count` leaves `length` pixels long, scattered over `spread` of the
/// tile. Leaves and spread must stay inside the smallest quad of [`leaf_sprays`].
struct LeafLayer {
    palette: Palette,
    count: u32,
    length: (f32, f32),
    slenderness: f32,
    spread: f32,
}

/// A bushy spray for the loose quads of foliage blocks: a dense, darker core closes the gaps,
/// lighter leaves on top reach further out and keep the outline leafy, a few light accent leaves
/// lie on top. Patches of the outline have a shadow edge.
fn leaf_spray(core: LeafLayer, outer: LeafLayer, accent: LeafLayer) -> TextureRecipe {
    let layer = |l: LeafLayer| {
        let leaves = t::leaves(l.count, l.length, l.slenderness, l.spread);
        TextureRecipe::new(SPRAY_RES, l.palette, leaves.clone()).visible_where(leaves)
    };
    layer(core)
        .overlay(layer(outer))
        .overlay(layer(accent))
        .smooth_outline()
        .shadow_edges(t::noise((8, 8), 2).above(-0.08))
        .grained(GRAIN)
        .oriented(Orientation::MirrorX)
}

/// Stone with nuggets of the given palette.
fn ore(nuggets: Palette) -> TextureRecipe {
    let (spots, _) = lumps(6, 3, (4.0, 6.0));
    stone().overlay(texture(nuggets, spots.clone()).visible_where(spots))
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
                    length: (8.0, 12.0),
                    slenderness: 0.5,
                    spread: 0.55,
                },
                LeafLayer {
                    palette: ramp(0x457632, -0.06),
                    count: 40,
                    length: (8.0, 12.0),
                    slenderness: 0.42,
                    spread: 0.62,
                },
                LeafLayer {
                    palette: ramp(0x55863a, -0.06),
                    count: 10,
                    length: (8.0, 12.0),
                    slenderness: 0.45,
                    spread: 0.58,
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
                    length: (7.0, 11.0),
                    slenderness: 0.32,
                    spread: 0.55,
                },
                LeafLayer {
                    palette: ramp(0x2c5a40, -0.03),
                    count: 55,
                    length: (7.0, 11.0),
                    slenderness: 0.3,
                    spread: 0.62,
                },
                LeafLayer {
                    palette: ramp(0x376b4b, -0.03),
                    count: 14,
                    length: (7.0, 10.0),
                    slenderness: 0.3,
                    spread: 0.58,
                },
            ))
            .with_scatter(leaf_sprays()),
        ),
        def(
            "coal_ore",
            Solid,
            A::all(ore(Palette::ramp(0x34343c, 5, 0.45, 0.0))),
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

    /// The rules of STIL.md, measured on every opaque terrain texture over 16 seeds: lines have
    /// no common direction (rows) and joints no long straight stretches. Prints all measures:
    /// `cargo test -p base terrain_textures_follow_perception_rules -- --nocapture`
    #[test]
    fn terrain_textures_follow_perception_rules() {
        use crate::procedural_texture::perception::{direction, lightness, pattern, straightness};

        /// Mean coherence of line directions; random blobs give about 0.2, clear rows from 0.5.
        const MAX_DIRECTION: f32 = 0.4;
        /// Straightness of the dark lines; on stones 0.655 is about 30 % straight joints.
        const MAX_STRAIGHTNESS: f32 = 0.655;
        // Texture (block, index in its textures), measure, why the material has it
        let allowed = [
            ("grass", 1, "Richtung", "the grass hangs from the top edge"),
            ("log", 1, "Richtung", "bark grows along the trunk"),
            ("log", 1, "Gerade", "bark grows along the trunk"),
            ("log", 0, "Gerade", "the bark ring follows the block edges"),
            ("log", 2, "Gerade", "the bark ring follows the block edges"),
        ];
        let is_allowed = |block: &str, i: usize, measure: &str| {
            allowed
                .iter()
                .any(|&(b, j, m, _)| b == block && j == i && m == measure)
        };

        println!(
            "{:20} {:>9} {:>7} {:>7} {:>14}",
            "Textur", "Richtung", "Gitter", "Gerade", "Muster m/w ΔL*"
        );
        let mut failures = Vec::new();
        for block in terrain_blocks() {
            for (i, recipe) in block.appearance.textures().into_iter().enumerate() {
                let n = recipe.resolution() as usize;
                let tiles: Option<Vec<Vec<f32>>> =
                    (0..16).map(|seed| lightness(&recipe.render(seed))).collect();
                let Some(tiles) = tiles else {
                    continue; // cut-out textures (plants, leaves) are not tiled
                };
                let mean =
                    |f: &dyn Fn(&[f32]) -> f32| tiles.iter().map(|t| f(t)).sum::<f32>() / tiles.len() as f32;
                let coherence = mean(&|t| direction(t, n).coherence);
                let grid = mean(&|t| direction(t, n).grid);
                let straight = mean(&|t| straightness(t, n));
                let (middle, far) = (mean(&|t| pattern(t, n, 16.0)), mean(&|t| pattern(t, n, 8.0)));
                let name = format!("{}#{i}", block.name);
                println!("{name:20} {coherence:>9.2} {grid:>7.2} {straight:>7.3} {middle:>8.2}/{far:.2}");

                if coherence > MAX_DIRECTION && !is_allowed(block.name, i, "Richtung") {
                    failures.push(format!(
                        "{name}: lines share a direction ({coherence:.2} > {MAX_DIRECTION})"
                    ));
                }
                if straight > MAX_STRAIGHTNESS && !is_allowed(block.name, i, "Gerade") {
                    failures.push(format!(
                        "{name}: straight joints ({straight:.3} > {MAX_STRAIGHTNESS})"
                    ));
                }
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }

    /// Scattered quads show the middle of their texture, as much as fits; nothing may be cut off
    /// at the edge of the smallest quad.
    #[test]
    fn scattered_textures_fit_the_smallest_quad() {
        for block in terrain_blocks() {
            let Some(scatter) = block.appearance.scatter else {
                continue;
            };
            let recipe = block.appearance.textures()[block.appearance.texture_index(None)];
            let res = recipe.resolution() as f32;
            let reach = scatter.size.0 * TEXELS_PER_BLOCK as f32 * 0.5;
            for seed in 0..64 {
                let img = recipe.render(seed);
                for (i, px) in img.rgba.chunks_exact(4).enumerate() {
                    let (x, y) = ((i as u32 % img.size) as f32, (i as u32 / img.size) as f32);
                    let outside = (x + 0.5 - res * 0.5).abs() > reach || (y + 0.5 - res * 0.5).abs() > reach;
                    assert!(
                        px[3] == 0 || !outside,
                        "{}: pixel ({x}, {y}) lies outside the smallest quad",
                        block.name
                    );
                }
            }
        }
    }

    /// Writes all terrain textures into one sheet, for visual inspection. Each texture is tiled at
    /// the same pixel size with a random orientation per tile, as block faces show it:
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

        let (scale, columns) = (2usize, 7usize);
        let tile = RES as usize * scale * 4;
        let (cell, rows) = (tile + 8, textures.len().div_ceil(columns));
        let (width, height) = (columns * cell + 8, rows * cell + 8);
        let mut sheet = vec![40u8; width * height * 3];

        for (i, (name, recipe)) in textures.iter().enumerate() {
            let seed = name
                .bytes()
                .fold(i as u64, |h, b| h.wrapping_mul(31).wrapping_add(b as u64));
            let img = recipe.render(seed);
            // Same pixel size for every texture: larger ones repeat less often
            let res = recipe.resolution() as usize;
            let repeat = tile / (res * scale);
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
