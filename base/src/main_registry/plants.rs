//! Looks of the plants. Each species has one texture that holds all of its parts, and six quads that
//! show them; see [`PlantShape`]. The rules for their style are in STIL.md.

use super::content::GRAIN;
use crate::overworld::block_appearance::BlockAppearance;
use crate::overworld::plant_shape::{PLANT_QUADS, PlantLayout, PlantPart, PlantShape};
use crate::procedural_texture::drawing::{Area, Fan, Shape};
use crate::procedural_texture::graph as t;
use crate::procedural_texture::{Palette, TEXELS_PER_BLOCK, TextureRecipe};

/// Pixel grid of plant textures: two blocks.
const RES: u32 = 2 * TEXELS_PER_BLOCK;
const BLOCK: u32 = TEXELS_PER_BLOCK;
/// Quads stand close enough to the middle that a plant does not float beside the edge of a step.
const LAYOUT: PlantLayout = PlantLayout::Scattered { reach: 2 };

// Greens around the tone of the ground, which plants grow out of
fn soft_green() -> Palette {
    Palette::colors(&[0x457d2c, 0x508a30, 0x5c9837, 0x6ba53f, 0x7db34c])
}

fn warm_green() -> Palette {
    Palette::colors(&[0x537f2e, 0x608d32, 0x6f9b39, 0x81aa45, 0x96b956])
}

fn deep_green() -> Palette {
    Palette::colors(&[0x42772b, 0x4d8430, 0x5a9236, 0x6aa13e, 0x7cb04b])
}

fn leaf_green() -> Palette {
    Palette::colors(&[0x417331, 0x4c8134, 0x5a903a, 0x6b9f42, 0x7dae4f])
}

/// Colors of a blossom and its heart.
struct Bloom {
    petals: Palette,
    heart: Palette,
}

fn white() -> Bloom {
    Bloom {
        petals: Palette::colors(&[0x9e9880, 0xb0aa94, 0xbfbba8, 0xccc9ba]),
        heart: honey(),
    }
}

fn rose() -> Bloom {
    Bloom {
        petals: Palette::colors(&[0xb0626a, 0xc27a80, 0xd29498, 0xdfaeab]),
        heart: butter(),
    }
}

fn yellow() -> Bloom {
    Bloom {
        petals: butter(),
        heart: honey(),
    }
}

fn lilac() -> Bloom {
    let petals = Palette::colors(&[0x7364a4, 0x8979b7, 0xa092c9, 0xb8acd9]);
    Bloom {
        heart: petals.clone(),
        petals,
    }
}

fn butter() -> Palette {
    Palette::colors(&[0xbd8c38, 0xcfa34c, 0xddb863, 0xe8cc84])
}

fn honey() -> Palette {
    Palette::colors(&[0xb27a30, 0xc89443])
}

#[derive(Copy, Clone)]
enum Blossom {
    /// From above, 8 pixels wide.
    Large,
    /// 6 pixels wide.
    Small,
    /// Small, from the side.
    Side,
    Bud,
}

impl Blossom {
    fn petals(self) -> &'static [&'static str] {
        match self {
            Self::Large => &[
                "..3322..", ".333222.", "33322222", "33222221", "32222221", "22222211", ".222211.",
                "..2211..",
            ],
            Self::Small => &[".3322.", "332222", "322221", "222221", "222211", ".2211."],
            Self::Side => &[".3322.", "332222", "322221", ".2211."],
            Self::Bud => &[".32.", "3221", "2211", ".21."],
        }
    }

    fn has_heart(self) -> bool {
        matches!(self, Self::Large | Self::Small)
    }
}

/// The parts of a plant's texture, by the palette they are drawn with. Petals lie over the greens.
#[derive(Default)]
struct Sheet {
    greens: Vec<(Area, Shape)>,
    petals: Vec<(Area, Shape)>,
    hearts: Vec<(Area, Shape)>,
}

impl Sheet {
    fn blossom(&mut self, area: Area, kind: Blossom, center: (f32, f32)) {
        let sprite = |rows| (area, Shape::Sprite { rows, center });
        self.petals.push(sprite(kind.petals()));
        if kind.has_heart() {
            self.hearts.push(sprite(&["11", "00"]));
        }
    }

    fn leaf(&mut self, area: Area, center: (f32, f32), radius: (f32, f32), tone: f32) {
        self.greens.push((area, disc(center, radius, tone, 0.8)));
    }

    fn cushion(&mut self, area: Area, count: u32, height: f32, leaf: f32) {
        self.greens.push((area, Shape::Cushion { count, height, leaf }));
    }

    fn texture(self, green: Palette, bloom: Option<Bloom>) -> TextureRecipe {
        let layer = |palette: Palette, shapes| {
            let drawing = t::drawing(shapes);
            let tone = &drawing - palette.middle() as f32;
            TextureRecipe::new(RES, palette, tone).visible_where(drawing)
        };
        let mut texture = layer(green, self.greens).grained(GRAIN);
        if let Some(bloom) = bloom {
            texture = texture
                .overlay(layer(bloom.petals, self.petals))
                .overlay(layer(bloom.heart, self.hearts));
        }
        texture
    }
}

fn disc(center: (f32, f32), radius: (f32, f32), tone: f32, dome: f32) -> Shape {
    Shape::Disc {
        center,
        radius,
        tone,
        dome,
    }
}

fn plant(texture: TextureRecipe, parts: [PlantPart; PLANT_QUADS], layout: PlantLayout) -> BlockAppearance {
    let shape = PlantShape::new(&parts, layout, texture.resolution());
    BlockAppearance::plant(texture, shape)
}

/// Areas of a texture in which `count` parts stand side by side, `width` wide, with their roots at
/// `bottom`.
fn row(count: u32, width: u32, height: u32, bottom: u32) -> impl Iterator<Item = Area> {
    (0..count).map(move |i| Area::new(i * width, bottom - height, width, height))
}

/// Tufts as wide as a block: four of up to one block, or two of up to two blocks.
fn grass(green: Palette, blades: Fan) -> BlockAppearance {
    let is_high = blades.height > BLOCK as f32 - 1.0;
    let mut sheet = Sheet::default();
    let mut areas = Vec::new();
    // Each tuft has another height
    for (i, scale) in [1.0, 0.82, 0.9, 0.74][..if is_high { 2 } else { 4 }]
        .iter()
        .enumerate()
    {
        let (column, row) = (i as u32 % 2, i as u32 / 2);
        let height = (blades.height * scale).round();
        let bottom = if is_high { RES } else { (row + 1) * BLOCK };
        let area = Area::new(
            column * BLOCK,
            bottom - height as u32 - 1,
            BLOCK,
            height as u32 + 1,
        );
        sheet.greens.push((area, Shape::Fan(Fan { height, ..blades })));
        areas.push(area);
    }
    let leans: &[f32] = if is_high {
        &[0.0, 4.0, 8.0]
    } else {
        &[8.0, 16.0, 24.0]
    };
    let root = blades.root * (BLOCK as f32 * 0.5) + 1.0;
    let parts = std::array::from_fn(|_| PlantPart::standing(areas.clone(), leans).rooted(root));
    plant(sheet.texture(green, None), parts, LAYOUT)
}

/// Blades of a low tuft: they rise and then hang over.
const LOW: Fan = Fan {
    count: 5,
    height: 0.0,
    reach: 13.0,
    width: 2,
    droop: 0.35,
    droop_middle: 0.0,
    root: 0.65,
    taper: 0.35,
    bend: 1.08,
    bend_out: 0.3,
};

/// Blades of a high tuft: they lean outwards all the way.
const HIGH: Fan = Fan {
    height: 0.0,
    droop: 0.1,
    taper: 0.32,
    bend: 0.65,
    bend_out: 0.1,
    ..LOW
};

pub fn short_grass() -> BlockAppearance {
    let blades = Fan {
        count: 7,
        height: 14.0,
        reach: 12.5,
        root: 0.75,
        ..LOW
    };
    grass(soft_green(), blades)
}

pub fn sparse_grass() -> BlockAppearance {
    let blades = Fan {
        height: 19.0,
        droop: 0.32,
        ..LOW
    };
    grass(warm_green(), blades)
}

pub fn arching_grass() -> BlockAppearance {
    let blades = Fan {
        height: 27.0,
        reach: 13.5,
        droop: 0.45,
        droop_middle: 0.1,
        root: 0.5,
        bend: 1.11,
        ..LOW
    };
    grass(soft_green(), blades)
}

pub fn broad_grass() -> BlockAppearance {
    let blades = Fan {
        count: 4,
        height: 23.0,
        reach: 12.0,
        width: 3,
        droop: 0.38,
        root: 0.6,
        ..LOW
    };
    grass(deep_green(), blades)
}

pub fn upright_grass() -> BlockAppearance {
    let blades = Fan {
        height: 30.0,
        reach: 11.0,
        droop: 0.14,
        bend: 1.03,
        ..LOW
    };
    grass(soft_green(), blades)
}

pub fn high_grass() -> BlockAppearance {
    let blades = Fan {
        height: 60.0,
        reach: 12.0,
        ..HIGH
    };
    grass(soft_green(), blades)
}

pub fn high_arching_grass() -> BlockAppearance {
    let blades = Fan {
        height: 55.0,
        reach: 14.0,
        droop: 0.34,
        root: 0.5,
        taper: 0.28,
        bend: 0.98,
        ..HIGH
    };
    grass(warm_green(), blades)
}

pub fn high_broad_grass() -> BlockAppearance {
    let blades = Fan {
        count: 3,
        height: 57.0,
        reach: 12.5,
        width: 3,
        droop: 0.2,
        root: 0.6,
        bend: 0.8,
        ..HIGH
    };
    grass(deep_green(), blades)
}

/// A low carpet with a few white buds: patches of leaves seen from above, and cushions that give
/// them a side.
pub fn clover() -> BlockAppearance {
    let mut sheet = Sheet::default();
    let cushions: Vec<Area> = row(3, 21, 11, RES).collect();
    for &area in &cushions {
        sheet.cushion(area, 12, 8.0, 1.9);
    }
    let patches: Vec<Area> = row(3, 21, 21, 40).collect();
    let buds = [&[(-4.0, -3.0), (4.0, 3.0)][..], &[(3.0, -4.0)], &[(-3.0, 4.0)]];
    for (i, &area) in patches.iter().enumerate() {
        let (cx, cy) = (area.x as f32 + 10.5, area.y as f32 + 10.5);
        // Evenly spread around the middle; the inner leaves lie over the outer ones
        const LEAVES: usize = 22;
        for k in (0..LEAVES).rev() {
            let (sin, cos) = (k as f32 * 2.4 + i as f32).sin_cos();
            let out = 7.8 * (k as f32 / LEAVES as f32).sqrt();
            let tone = 1.4 + (k * 7 % 5) as f32 * 0.3;
            sheet.leaf(area, (cx + cos * out, cy + sin * out), (2.4, 2.2), tone);
        }
        for (dx, dy) in buds[i] {
            sheet.blossom(area, Blossom::Bud, (cx + dx, cy + dy));
        }
    }
    let patch = |i: usize, height: f32| PlantPart::lying(patches[i], height, &[4.0, 8.0]).rooted(8.0);
    let cushion = || PlantPart::standing(cushions.clone(), &[8.0, 16.0]).rooted(8.0);
    let parts = [
        patch(0, 0.17),
        cushion(),
        patch(1, 0.12),
        cushion(),
        patch(2, 0.08),
        cushion(),
    ];
    plant(sheet.texture(leaf_green(), Some(white())), parts, LAYOUT)
}

/// Fronds that spread from the middle, every other one flatter.
pub fn fern() -> BlockAppearance {
    let mut sheet = Sheet::default();
    let areas = [Area::new(0, 26, 22, 38), Area::new(24, 26, 22, 38)];
    for (i, &area) in areas.iter().enumerate() {
        let (cx, bottom) = area.root();
        let mut up = 6.0;
        while up < 35.0 {
            let along: f32 = up / 38.0;
            let taper = if along < 0.35 {
                1.0
            } else {
                ((1.0 - along) / 0.65).powf(0.6)
            };
            let reach = 9.4 * (0.5 + 2.0 * along).min(1.0) * taper;
            for (side, light) in [(-1.0, 0.35), (1.0, -0.1)] {
                // Rows of small leaves, the inner ones lie over the outer ones
                let count = ((reach / 2.4) as u32).max(1);
                for k in (1..=count).rev() {
                    let out = k as f32 / count as f32;
                    let center = (cx + side * reach * out * 0.86, bottom - up - out * out * 2.0);
                    let tone = 1.5 + 1.3 * out + light + 0.3 * i as f32;
                    sheet.greens.push((area, disc(center, (1.9, 1.55), tone, 0.7)));
                }
            }
            up += 3.7 - 0.9 * along;
        }
        sheet
            .greens
            .push((area, disc((cx, bottom - 35.5), (1.7, 1.7), 3.0, 0.5)));
        let rib = Shape::Stroke {
            points: [(cx, bottom - 0.5), (cx, bottom - 19.0), (cx, bottom - 34.0)],
            width: (1, 1),
            narrow_from: 1.0,
            tone: (0.6, 2.4),
            lit: 0.0,
        };
        sheet.greens.push((area, rib));
    }
    let parts = std::array::from_fn(|i| {
        let leans: &[f32] = if i % 2 == 0 { &[28.0] } else { &[56.0] };
        PlantPart::standing(vec![areas[i % 2]], leans)
    });
    plant(sheet.texture(leaf_green(), None), parts, PlantLayout::Rosette)
}

/// Cushions of leaves with small blossoms at different heights, and more of them seen from above.
fn flowers(bloom: Bloom) -> BlockAppearance {
    use Blossom::*;

    let mut sheet = Sheet::default();
    let cushions: Vec<Area> = row(3, 21, 32, RES).collect();
    // Offset from the middle, height and kind of the blossoms
    let blossoms = [
        [(-5.0, 20.0, Small), (4.0, 26.0, Small), (8.0, 16.0, Bud)],
        [(-3.0, 23.0, Small), (6.0, 19.0, Side), (-8.0, 15.0, Bud)],
        [(1.0, 18.0, Small), (-7.0, 21.0, Side), (7.0, 13.0, Bud)],
    ];
    for (i, &area) in cushions.iter().enumerate() {
        let (cx, bottom) = area.root();
        for (dx, up, _) in blossoms[i] {
            let stem = Shape::Stroke {
                points: [
                    (cx + dx * 0.3, bottom - 3.0),
                    (cx + dx * 0.6, bottom - up * 0.6),
                    (cx + dx, bottom + 1.0 - up),
                ],
                width: (1, 1),
                narrow_from: 1.0,
                tone: (1.6, 2.6),
                lit: 0.0,
            };
            sheet.greens.push((area, stem));
        }
        sheet.cushion(area, 20, [15.0, 13.0, 12.0][i], 2.3);
        for (dx, up, kind) in blossoms[i] {
            sheet.blossom(area, kind, (cx + dx, bottom - up));
        }
    }

    let tops: Vec<Area> = (0..3).map(|i| Area::new(i * 16, 4, 15, 13)).collect();
    let blossoms: [&[_]; 3] = [
        &[(-3.0, -2.0, Small), (3.5, 2.5, Small)],
        &[(0.0, 0.0, Large)],
        &[(3.0, -2.0, Small), (-3.5, 2.5, Small)],
    ];
    for (i, &area) in tops.iter().enumerate() {
        let (cx, cy) = (area.x as f32 + 7.5, area.y as f32 + 6.5);
        for k in 0..7 {
            let (sin, cos) = (k as f32 * 0.9 + i as f32).sin_cos();
            sheet.leaf(area, (cx + cos * 4.0, cy + sin * 3.2), (2.2, 1.9), 2.6);
        }
        for &(dx, dy, kind) in blossoms[i] {
            sheet.blossom(area, kind, (cx + dx, cy + dy));
        }
    }

    let cushion = |i: usize| PlantPart::standing(vec![cushions[i]], &[0.0, 8.0, 16.0]).rooted(9.0);
    let top = |i: usize, height: f32| PlantPart::lying(tops[i], height, &[24.0, 32.0]);
    let parts = [
        cushion(0),
        top(0, 0.40),
        cushion(1),
        top(1, 0.52),
        cushion(2),
        top(2, 0.46),
    ];
    plant(sheet.texture(leaf_green(), Some(bloom)), parts, LAYOUT)
}

pub fn daisies() -> BlockAppearance {
    flowers(white())
}

pub fn rose_flowers() -> BlockAppearance {
    flowers(rose())
}

pub fn buttercups() -> BlockAppearance {
    flowers(yellow())
}

/// Tall stems with blossoms along their upper half, which `bloom` draws: it gets the area, the
/// middle of the stem, the height of its top and the length of the part with blossoms.
fn perennial(colors: Bloom, bloom: impl Fn(&mut Sheet, Area, f32, f32, f32)) -> BlockAppearance {
    let mut sheet = Sheet::default();
    let areas: Vec<Area> = row(3, 21, RES, RES).collect();
    for (i, &area) in areas.iter().enumerate() {
        let (cx, bottom) = area.root();
        let (height, length) = [(56.0, 27.0), (45.0, 21.0), (34.0, 14.0)][i];
        let top = bottom - height;
        let stem = Shape::Stroke {
            points: [
                (cx, bottom - 0.5),
                (cx + 0.5, bottom - height * 0.5),
                (cx, top + 2.0),
            ],
            width: (2, 1),
            narrow_from: 0.6,
            tone: (1.3, 2.9),
            lit: 0.5,
        };
        sheet.greens.push((area, stem));
        sheet.cushion(area, 18, [17.0, 15.0, 13.0][i], 2.5);
        for (dx, up, tone) in [(-3.2, 0.0, 2.2), (3.4, 4.0, 2.6)] {
            sheet.leaf(area, (cx + dx, bottom - height * 0.36 - up), (2.6, 1.8), tone);
        }
        bloom(&mut sheet, area, cx, top, length);
    }
    // The highest stem stands in the middle, the low ones around it
    let parts =
        [0, 1, 1, 2, 2, 2].map(|i: usize| PlantPart::standing(vec![areas[i]], &[0.0, 4.0]).rooted(9.0));
    plant(sheet.texture(leaf_green(), Some(colors)), parts, LAYOUT)
}

/// Dense candles of soft blossoms, rounded at the tip.
pub fn lupine() -> BlockAppearance {
    perennial(lilac(), |sheet, area, cx, top, length| {
        let mut y = top + length;
        while y > top + 1.0 {
            let along = (top + length - y) / length;
            let radius = 3.6 * (1.0 - along.powf(1.7)).powf(0.6) + 0.4;
            let offsets: &[f32] = if radius > 2.8 {
                &[1.2 - radius, 0.0, radius - 1.2]
            } else if radius > 1.4 {
                &[-0.8, 0.8]
            } else {
                &[0.0]
            };
            for &dx in offsets {
                let tone = 1.1 + 1.5 * along - if dx > 0.0 { 0.5 } else { 0.0 };
                let center = (cx + dx, y + dx.abs() * 0.25);
                sheet.petals.push((area, disc(center, (1.75, 1.5), tone, 1.3)));
            }
            y -= 3.7 - along;
        }
    })
}

/// Round blossoms left and right of the stem, buds at its top.
pub fn hollyhock() -> BlockAppearance {
    perennial(rose(), |sheet, area, cx, top, length| {
        let mut y = top + length;
        let mut side = -1.0;
        while y > top + 1.0 {
            let along = (top + length - y) / length;
            if along < 0.62 {
                sheet.blossom(area, Blossom::Small, (cx + side * 2.7, y));
                y -= 4.6;
            } else {
                let center = (cx + side, y);
                if along < 0.85 {
                    sheet.blossom(area, Blossom::Bud, center);
                } else {
                    let rows = Blossom::Bud.petals();
                    sheet.greens.push((area, Shape::Sprite { rows, center }));
                }
                y -= 3.2;
            }
            side = -side;
        }
    })
}

#[cfg(test)]
mod tests {
    use crate::main_registry::content::{BlockKind, terrain_blocks};
    use crate::overworld::plant_shape::MAX_PLANT_HEIGHT;

    /// What no other test would notice: a part cut off by its area, or a texture without holes.
    #[test]
    fn every_plant_shows_whole_parts() {
        let mut heights = Vec::new();
        for block in terrain_blocks().iter().filter(|b| b.kind == BlockKind::Plant) {
            let shape = block.appearance.plant.as_ref().expect("a plant without a shape");
            let recipe = block.appearance.textures()[0];
            let resolution = recipe.resolution();
            let image = recipe.render(1);
            assert!(image.has_transparency());
            let is_filled =
                |x: u32, y: u32| x < resolution && image.rgba[((y * resolution + x) * 4 + 3) as usize] > 0;
            let mut highest = 0.0_f32;
            for quad in shape.arrangements().iter().flatten() {
                let pixels = quad
                    .tex_uv
                    .map(|uv| (uv * resolution as f32).map(|v| v.round() as u32));
                let (x0, x1) = (pixels[0].x.min(pixels[2].x), pixels[0].x.max(pixels[2].x));
                let (y0, y1) = (pixels[0].y, pixels[1].y);
                let filled = (x0..x1).any(|x| (y0..y1).any(|y| is_filled(x, y)));
                assert!(filled, "{}: an empty quad", block.name);
                highest = quad.corners.iter().map(|p| p.y).fold(highest, f32::max);
            }
            assert!(
                highest <= MAX_PLANT_HEIGHT,
                "{} is {highest} blocks high",
                block.name
            );
            heights.push(highest);
        }
        assert_eq!(heights.len(), 15);
        assert!(heights.iter().any(|h| *h > 1.5) && heights.iter().any(|h| *h < 0.6));
    }

    /// Worlds store block ids: new blocks go to the end of the list.
    #[test]
    fn ids_of_older_plants_stay() {
        let names: Vec<&str> = terrain_blocks().iter().map(|b| b.name).collect();
        let first = names.iter().position(|n| *n == "tall_grass").unwrap();
        assert_eq!(
            &names[first..first + 4],
            ["tall_grass", "flower_red", "flower_yellow", "log_medium"]
        );
        let last_older = names.iter().position(|n| *n == "spruce_log_thin").unwrap();
        assert_eq!(names[last_older + 1], "short_grass");
    }
}
