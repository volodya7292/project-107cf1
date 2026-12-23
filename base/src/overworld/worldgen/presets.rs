//! World types shipped with the game, expressed as worldgen graphs.
//! Blocks and liquids are looked up by registry name.

use super::biome::Biome;
use super::density::{self as d, Density};
use super::deposit::Deposit;
use super::material::{self as m, Condition, MaterialProvider, Thickness, cond};
use super::palette::BlockPalette;
use super::prop::{
    AnyOf, Boulder, PlacementRule, PlantGroup, PlantGroups, Positions, Prop, PropDistribution, SingleBlock,
};
use super::tree::{Broadleaf, Conifer, Tree, TreeBlocks, TreeForm, Trunk};
use super::world_structure::{WorldSettings, WorldStructure};
use crate::registry::Registry;

pub const SEA_LEVEL: i64 = 0;
/// River beds lie this deep below the sea level.
const RIVER_DEPTH: f32 = 4.0;

/// Climate fields, shared by all biomes so their terrain lines up at biome borders.
struct Climate {
    continentalness: Density,
    temperature: Density,
    humidity: Density,
    ruggedness: Density,
}

impl Climate {
    fn new() -> Self {
        let warp = |salt: &str| d::fbm2d(salt, 1.0 / 400.0, 2);
        let continentalness = (d::fbm2d("continents", 1.0 / 1600.0, 5).warp_xz(
            warp("continents_wx"),
            warp("continents_wz"),
            160.0,
        ) * 1.8)
            .clamp(-1.0, 1.0);

        Self {
            continentalness,
            temperature: (d::fbm2d("temperature", 1.0 / 2200.0, 3) * 1.6).clamp(-1.0, 1.0),
            humidity: (d::fbm2d("humidity", 1.0 / 1700.0, 3) * 1.6).clamp(-1.0, 1.0),
            ruggedness: (d::fbm2d("ruggedness", 1.0 / 1300.0, 3) * 1.6).clamp(-1.0, 1.0),
        }
    }

    /// Continental base height: deep ocean, shelf, coast, inland plateaus.
    fn base_height(&self) -> Density {
        self.continentalness.curve_smooth(&[
            (-1.0, -64.0),
            (-0.45, -36.0),
            (-0.2, -8.0),
            (-0.05, 2.0),
            (0.3, 12.0),
            (1.0, 40.0),
        ])
    }
}

/// Worm-like tunnels: negative inside tunnels, positive elsewhere. Fades out towards the surface layer.
fn tunnels() -> Density {
    let a = d::fbm3d("tunnels_a", 1.0 / 90.0, 2).scale_domain([1.0, 1.6, 1.0].into());
    let b = d::fbm3d("tunnels_b", 1.0 / 90.0, 2).scale_domain([1.0, 1.6, 1.0].into());
    (a.square() + b.square() - 0.012) * 60.0 + d::y_gradient(-40.0, 30.0, 0.0, 2.0)
}

fn surface_layers(
    top: impl Into<MaterialProvider>,
    below: impl Into<MaterialProvider>,
    below_thickness: Thickness,
) -> MaterialProvider {
    m::layers([(Thickness::Fixed(1), top.into()), (below_thickness, below.into())])
}

/// Ground too steep for soil and cover, which would show as stripes of cover and subsoil on the
/// steps of the slope. The limit varies a little, so the edge of the bare rock is not a contour line.
fn steep() -> Condition {
    let edge = cond::field(d::fbm2d("steep_edge", 1.0 / 16.0, 2), 0.0..f32::MAX);
    cond::slope(3..u32::MAX).or(cond::slope(2..3).and(edge))
}

/// Bare rock, with scree on the gentler parts.
fn rock_face(p: &BlockPalette) -> MaterialProvider {
    let scree = cond::slope(0..4)
        .and(cond::depth(0..2))
        .and(cond::field(d::fbm2d("scree", 1.0 / 25.0, 2), 0.15..f32::MAX));
    m::if_else(scree, m::block(p.block("gravel")), m::block(p.block("stone")))
}

/// `cover` on gentle ground, bare rock on steep ground.
fn on_slopes(p: &BlockPalette, cover: MaterialProvider) -> MaterialProvider {
    m::if_else(steep(), rock_face(p), cover)
}

/// Ice on the sea and rivers where it is cold. Noise breaks its edge into floes.
fn sea_ice(p: &BlockPalette, climate: &Climate) -> MaterialProvider {
    let frost = &climate.temperature + d::fbm2d("ice_floes", 1.0 / 9.0, 2) * 0.12;
    m::when(
        cond::y(SEA_LEVEL..SEA_LEVEL + 1)
            .and(cond::sea())
            .and(cond::field(frost, f32::MIN..-0.62)),
        m::block(p.block("ice")),
    )
}

/// Sand on gentle beaches and the sea floor, `inland` elsewhere; `water` for the cells of the sea.
fn with_shore(p: &BlockPalette, water: &MaterialProvider, inland: MaterialProvider) -> MaterialProvider {
    let shore = cond::exposed()
        .and(cond::y(i64::MIN..SEA_LEVEL + 3))
        .and(cond::depth(0..4))
        .and(steep().not());
    let seabed = m::field(
        d::fbm2d("seabed_material", 1.0 / 40.0, 2),
        [(0.35, m::block(p.block("sand")))],
        m::block(p.block("gravel")),
    );
    m::solidity(
        m::queue([
            m::when(
                shore.clone().and(cond::y(SEA_LEVEL - 2..SEA_LEVEL + 3)),
                m::block(p.block("sand")),
            ),
            m::when(shore, seabed),
            m::when(cond::exposed(), inland),
        ]),
        water.clone(),
    )
}

/// Ore pockets in stone: coal is common and reaches high, iron is rarer and deeper.
fn ores(p: &BlockPalette) -> [Deposit; 2] {
    [
        Deposit::new("coal_ore", p.block("coal_ore"), 14, (1.6, 3.2), 0.55).y(i64::MIN..110),
        Deposit::new("iron_ore", p.block("iron_ore"), 16, (1.4, 2.6), 0.4).y(i64::MIN..40),
    ]
}

/// Minimum of `a` and `b` with the corner rounded off over `k` blocks.
fn smooth_min(a: &Density, b: &Density, k: f32) -> Density {
    let closeness = ((a - b).abs() * -1.0 + k).max(0.0) * (1.0 / k);
    a.min(b) - closeness.square() * (k * 0.25)
}

/// River valleys. Rivers follow the winding zero lines of a noise; near a river the land is
/// capped by a valley profile that rises with the distance to the river. The higher the land,
/// the wider its valley. Most valleys are open, in some regions rivers cut canyons instead.
struct Rivers {
    /// Highest ground allowed by the valleys, in blocks.
    cap: Density,
    /// 0 for open valleys, 1 for canyons.
    canyon: Density,
    /// Breaks up the regular steps that a smooth valley side would show.
    rocks: Density,
}

impl Rivers {
    fn new() -> Self {
        let warp = |salt: &str| d::fbm2d(salt, 1.0 / 250.0, 2);
        // The noise grows about linearly away from its zero lines (by 1 per ~530 blocks on
        // average), so it approximates the distance to the river; valleys get wider where it
        // grows slowly and narrower where it grows fast
        let distance = d::fbm2d("rivers", 1.0 / 1000.0, 2)
            .warp_xz(warp("rivers_wx"), warp("rivers_wz"), 60.0)
            .abs()
            * 530.0;
        let open = distance.curve_smooth(&[
            (7.0, 0.0),
            (14.0, 1.5),
            (25.0, 5.0),
            (40.0, 12.0),
            (60.0, 25.0),
            (90.0, 50.0),
            (130.0, 95.0),
            (180.0, 165.0),
            (240.0, 260.0),
        ]);
        let steep = distance.curve_smooth(&[
            (7.0, 0.0),
            (9.0, 10.0),
            (12.0, 40.0),
            (16.0, 90.0),
            (22.0, 160.0),
            (30.0, 280.0),
        ]);
        // About a tenth of the river length runs through canyons
        let canyon = d::fbm2d("canyons", 1.0 / 1400.0, 2).curve_smooth(&[(0.35, 0.0), (0.5, 1.0)]);
        Self {
            cap: d::lerp(&canyon, open, steep) + (SEA_LEVEL as f32 - RIVER_DEPTH),
            canyon,
            rocks: d::fbm3d("valley_rocks", 1.0 / 24.0, 3).scale_domain([1.0, 2.2, 1.0].into()),
        }
    }

    /// Terrain density of land with its surface at `height`, cut by the valleys; `falloff` as
    /// in [`d::height_field`].
    fn carve(&self, height: &Density, falloff: f32) -> Density {
        let carved = smooth_min(height, &self.cap, 6.0);
        // Rough rock where the valley cuts into the land, fading out towards the rims and the bed
        let cut = (height - &carved).clamp(0.0, 8.0) * (1.0 / 8.0);
        let above_bed = (&carved - (SEA_LEVEL as f32 - RIVER_DEPTH)).clamp(0.0, 3.0) * (1.0 / 3.0);
        let amplitude = (&self.canyon * 4.0 + 4.0) * (1.0 / falloff);
        d::height_field(carved, falloff) + &self.rocks * cut * above_bed * amplitude
    }
}

/// Plants and other single blocks scattered on `ground`; `patches` (0..1) thins them out locally.
fn ground_cover(
    p: &BlockPalette,
    block: &str,
    ground: &str,
    spacing: u32,
    chance: f32,
    patches: Option<Density>,
) -> PropDistribution {
    let salt = format!("{block}_on_{ground}");
    let mut dist = PropDistribution::new(
        salt.as_str(),
        SingleBlock {
            block: p.block(block),
        },
        Positions::JitteredGrid { spacing, jitter: 1.0 },
    )
    .chance(chance)
    .rule(PlacementRule::GroundY(SEA_LEVEL + 1..i64::MAX))
    .rule(PlacementRule::OnBlocks(vec![p.block_id(ground)]));
    if let Some(patches) = patches {
        dist = dist.density(patches);
    }
    dist
}

/// Patchy 0..1 field for flower meadows and similar clusters.
fn patches(salt: &str, scale: f32, coverage: f32) -> Density {
    d::fbm2d(salt, 1.0 / scale, 2).remap(-1.0, 1.0, coverage * 2.0 - 1.6, coverage * 2.0 + 0.6)
}

/// Field that is 0 along winding ways, a few blocks wide, and 1 beside them.
fn beside_ways() -> Density {
    d::fbm2d("ways", 1.0 / 45.0, 2).abs().remap(0.05, 0.13, 0.0, 1.0)
}

/// Groups of plants on grass, one per `spacing x spacing` blocks. Each is given by its share among
/// the groups and by what grows up to which distance from its middle.
fn plant_groups(
    p: &BlockPalette,
    salt: &str,
    spacing: u32,
    chance: f32,
    groups: &[(f32, &[(f32, &str)])],
) -> PropDistribution {
    let groups = PlantGroups {
        salt: salt.into(),
        spacing,
        groups: groups
            .iter()
            .map(|(share, rings)| PlantGroup {
                share: *share,
                rings: rings
                    .iter()
                    .map(|(radius, name)| (*radius, p.block(name)))
                    .collect(),
            })
            .collect(),
    };
    PropDistribution::new(
        salt,
        groups,
        Positions::JitteredGrid {
            spacing: 1,
            jitter: 0.0,
        },
    )
    .chance(chance)
    .density(beside_ways())
    .rule(PlacementRule::GroundY(SEA_LEVEL + 1..i64::MAX))
    .rule(PlacementRule::OnBlocks(vec![p.block_id("grass")]))
}

/// Grass of many forms: high grass only in small groups, so it does not block the view.
fn meadow_grass(p: &BlockPalette) -> PropDistribution {
    plant_groups(
        p,
        "meadow_grass",
        6,
        0.8,
        &[
            (0.08, &[(1.3, "high_grass"), (2.2, "tall_grass")]),
            (0.08, &[(1.3, "high_arching_grass"), (2.2, "tall_grass")]),
            (0.06, &[(1.3, "high_broad_grass"), (2.2, "broad_grass")]),
            (0.18, &[(1.5, "tall_grass"), (2.3, "short_grass")]),
            (0.15, &[(1.5, "broad_grass"), (2.3, "short_grass")]),
            (0.13, &[(1.4, "upright_grass"), (2.2, "sparse_grass")]),
            (0.17, &[(2.1, "sparse_grass")]),
            (0.15, &[(2.2, "short_grass")]),
        ],
    )
}

fn meadow_flowers(p: &BlockPalette) -> PropDistribution {
    plant_groups(
        p,
        "meadow_flowers",
        11,
        0.75,
        &[
            (0.26, &[(1.4, "daisy"), (2.2, "short_grass")]),
            (0.22, &[(1.4, "flower_red"), (2.0, "daisy")]),
            (0.26, &[(1.5, "flower_yellow"), (2.2, "short_grass")]),
            (0.17, &[(1.0, "lupine"), (2.0, "daisy")]),
            (0.09, &[(0.8, "hollyhock"), (1.8, "tall_grass")]),
        ],
    )
}

/// Deep grass with a few flowers for the green parts of mountains.
fn mountain_meadow(p: &BlockPalette) -> PropDistribution {
    plant_groups(
        p,
        "mountain_meadow",
        6,
        0.85,
        &[
            (0.17, &[(1.9, "high_grass"), (2.6, "tall_grass")]),
            (0.15, &[(1.9, "high_arching_grass"), (2.6, "tall_grass")]),
            (0.10, &[(1.7, "high_broad_grass"), (2.5, "broad_grass")]),
            (0.18, &[(1.8, "tall_grass"), (2.5, "short_grass")]),
            (0.14, &[(1.6, "upright_grass"), (2.4, "sparse_grass")]),
            (0.10, &[(1.2, "lupine"), (2.2, "tall_grass")]),
            (0.09, &[(1.4, "flower_yellow"), (2.2, "short_grass")]),
            (0.07, &[(1.4, "daisy"), (2.2, "short_grass")]),
        ],
    )
}

fn boulders(p: &BlockPalette, salt: &str, spacing: u32, chance: f32) -> PropDistribution {
    PropDistribution::new(
        salt,
        Boulder {
            block: p.block("stone"),
            radius: 1..=2,
        },
        Positions::JitteredGrid { spacing, jitter: 0.9 },
    )
    .chance(chance)
    .rule(PlacementRule::GroundY(SEA_LEVEL + 2..i64::MAX))
    .rule(PlacementRule::MaxSlope(3))
}

fn dirt_thickness() -> Thickness {
    Thickness::Field {
        field: d::fbm2d("dirt_thickness", 1.0 / 30.0, 2),
        min: 2,
        max: 5,
    }
}

fn tree(p: &BlockPalette, form: TreeForm) -> Box<dyn Prop> {
    let [log, branch, leaves] = match form {
        TreeForm::Conifer(_) => ["spruce_log", "spruce_branch", "spruce_leaves"],
        _ => ["log", "log_branch", "leaves"],
    }
    .map(|name| p.block(name));
    Box::new(Tree::new(TreeBlocks { log, branch, leaves }, form))
}

fn young_tree() -> TreeForm {
    TreeForm::Sapling { height: (5.0, 6.5) }
}

/// Wide crown on a few strong boughs.
fn oak() -> TreeForm {
    TreeForm::Broadleaf(Broadleaf {
        trunk: Trunk {
            height: 10.5,
            width: 2,
        },
        boughs: 7,
        length: 8.4,
        rise: 2,
        droop: 0,
        thickness: 23.0,
        first: 0.42,
        leaves: 2.45,
        flatness: 0.7,
    })
}

/// Short and thick, with boughs that hang at their ends.
fn old_oak() -> TreeForm {
    TreeForm::Broadleaf(Broadleaf {
        trunk: Trunk {
            height: 7.5,
            width: 3,
        },
        boughs: 6,
        length: 8.6,
        rise: 1,
        droop: 1,
        thickness: 24.0,
        first: 0.42,
        leaves: 2.6,
        flatness: 0.62,
    })
}

/// High and narrow.
fn beech() -> TreeForm {
    TreeForm::Broadleaf(Broadleaf {
        trunk: Trunk {
            height: 17.0,
            width: 2,
        },
        boughs: 10,
        length: 6.0,
        rise: 2,
        droop: 0,
        thickness: 18.0,
        first: 0.42,
        leaves: 2.4,
        flatness: 0.75,
    })
}

fn spruce() -> TreeForm {
    TreeForm::Conifer(Conifer {
        trunk: Trunk {
            height: 16.0,
            width: 1,
        },
        radius: 3.7,
    })
}

fn big_spruce() -> TreeForm {
    TreeForm::Conifer(Conifer {
        trunk: Trunk {
            height: 26.0,
            width: 2,
        },
        radius: 5.3,
    })
}

#[cfg(test)]
pub(super) fn tree_forms() -> [(&'static str, TreeForm); 6] {
    [
        ("young tree", young_tree()),
        ("oak", oak()),
        ("old oak", old_oak()),
        ("beech", beech()),
        ("spruce", spruce()),
        ("big spruce", big_spruce()),
    ]
}

/// Trees on `ground`, on average one per `spacing x spacing` blocks if the chance is 1.
fn trees(
    p: &BlockPalette,
    salt: &str,
    kinds: impl IntoIterator<Item = (f32, TreeForm)>,
    ground: &str,
    (spacing, jitter): (u32, f32),
    chance: f32,
) -> PropDistribution {
    PropDistribution::new(
        salt,
        AnyOf::new(kinds.into_iter().map(|(share, form)| (share, tree(p, form)))),
        Positions::JitteredGrid { spacing, jitter },
    )
    .chance(chance)
    .rule(PlacementRule::GroundY(SEA_LEVEL + 1..i64::MAX))
    .rule(PlacementRule::MaxSlope(2))
    .rule(PlacementRule::OnBlocks(vec![p.block_id(ground)]))
    .rule(PlacementRule::MinBiomeWeight(0.5))
}

/// Thins the forest out in places, from 0.2 up to its full density.
fn forest_patches() -> Density {
    d::fbm2d("forest_patches", 1.0 / 90.0, 2).remap(-1.0, 1.0, 0.2, 1.6)
}

/// The default world: continents and oceans, seven climate-driven biomes, rivers, caves and ores.
pub fn overworld(registry: &Registry) -> WorldStructure {
    let p = &BlockPalette::new(registry);
    let climate = Climate::new();
    let base = climate.base_height();
    let caves = tunnels();
    // Ruggedness lifts the land towards mountain country in every biome, so mountains grow out
    // of foothills instead of standing on the plain like towers
    let uplift = climate
        .ruggedness
        .curve_smooth(&[(-0.2, 0.0), (0.3, 12.0), (1.0, 34.0)]);
    let mountain_rise = climate.ruggedness.curve_smooth(&[(0.1, 0.0), (0.8, 1.0)]);
    // Land of every biome: lifted and cut by river valleys
    let rivers = Rivers::new();
    let land = |height: Density, falloff: f32| rivers.carve(&(height + &uplift), falloff);
    let with_caves = |terrain: Density| terrain.min(&caves);
    let ice = sea_ice(p, &climate);

    let mut settings = WorldSettings::new(p.empty(), p.block("stone"));
    settings.sea_level = SEA_LEVEL;
    settings.sea_liquid = Some(p.liquid("water"));
    settings.vertical_range = -128..256;

    let grassy = with_shore(
        p,
        &ice,
        on_slopes(
            p,
            surface_layers(p.block("grass"), p.block("dirt"), dirt_thickness()),
        ),
    );

    let ocean = Biome::new(
        "ocean",
        d::height_field(&base + d::fbm2d("seabed", 1.0 / 90.0, 3) * 5.0, 12.0),
        with_shore(
            p,
            &ice,
            on_slopes(p, m::layers([(Thickness::Fixed(3), m::block(p.block("sand")))])),
        ),
    )
    .map_color(0x1f4e8c);

    let plains = Biome::new(
        "plains",
        with_caves(land(&base + d::fbm2d("plains", 1.0 / 180.0, 3) * 6.0 + 2.0, 12.0)),
        grassy.clone(),
    )
    .map_color(0x8db360)
    .prop(trees(
        p,
        "plains_oaks",
        [(0.75, oak()), (0.25, old_oak())],
        "grass",
        (48, 0.8),
        0.5,
    ))
    .prop(
        trees(p, "plains_trees", [(1.0, young_tree())], "grass", (18, 0.8), 0.3).apart_from("plains_oaks", 9),
    );

    let forest = Biome::new(
        "forest",
        with_caves(land(
            &base + d::fbm2d("forest_hills", 1.0 / 120.0, 4) * 14.0 + 6.0,
            14.0,
        )),
        grassy.clone(),
    )
    .map_color(0x2f6b2a)
    .prop(
        trees(
            p,
            "forest_trees",
            [(0.35, oak()), (0.12, old_oak()), (0.53, beech())],
            "grass",
            (14, 0.6),
            0.85,
        )
        .density(forest_patches()),
    )
    .prop(
        trees(
            p,
            "young_forest_trees",
            [(1.0, young_tree())],
            "grass",
            (8, 0.8),
            0.7,
        )
        .density(forest_patches())
        .apart_from("forest_trees", 5),
    );

    let taiga = Biome::new(
        "taiga",
        with_caves(land(
            &base + d::fbm2d("taiga_hills", 1.0 / 150.0, 4) * 18.0 + 8.0,
            14.0,
        )),
        grassy.clone(),
    )
    .map_color(0x31594a)
    .prop(trees(
        p,
        "big_taiga_trees",
        [(1.0, big_spruce())],
        "grass",
        (24, 0.7),
        0.6,
    ))
    .prop(
        trees(p, "taiga_trees", [(1.0, spruce())], "grass", (8, 0.7), 0.75).apart_from("big_taiga_trees", 6),
    );

    let tundra = Biome::new(
        "tundra",
        with_caves(land(&base + d::fbm2d("tundra", 1.0 / 250.0, 3) * 8.0 + 3.0, 12.0)),
        with_shore(
            p,
            &ice,
            on_slopes(
                p,
                surface_layers(p.block("snow"), p.block("dirt"), Thickness::Fixed(2)),
            ),
        ),
    )
    .map_color(0xdfe9ee)
    .prop(trees(
        p,
        "tundra_trees",
        [(1.0, spruce())],
        "snow",
        (14, 0.8),
        0.15,
    ));

    let dunes = (1.0 - d::fbm2d("dunes", 1.0 / 70.0, 2).abs()).square() * 9.0;
    let desert = Biome::new(
        "desert",
        with_caves(land(
            &base + dunes + d::fbm2d("desert", 1.0 / 300.0, 3) * 6.0 + 3.0,
            12.0,
        )),
        with_shore(
            p,
            &ice,
            on_slopes(
                p,
                m::layers([(
                    Thickness::Field {
                        field: d::fbm2d("sand_thickness", 1.0 / 50.0, 2),
                        min: 4,
                        max: 9,
                    },
                    m::block(p.block("sand")),
                )]),
            ),
        ),
    )
    .map_color(0xe3d08a);

    // Mountains: a ridged massif with smaller crags on top, bent into rock bands
    let ridges = d::fbm2d("mountain_ridges", 1.0 / 350.0, 5).ridge().square();
    let crags = d::fbm2d("mountain_crags", 1.0 / 75.0, 3).ridge() * 26.0;
    let rough = &ridges * 150.0 + crags * &ridges;
    // Ledges follow a wavy level instead of exact heights, and only part of the range has them
    let bend = d::fbm2d("ledge_bend", 1.0 / 130.0, 2) * 12.0;
    let ledged = (&rough + &bend).terrace(26.0, 3.2) - &bend;
    let ledge_share = d::fbm2d("ledge_share", 1.0 / 220.0, 2).remap(-0.35, 0.35, 0.0, 1.0);
    let peaks = d::lerp(ledge_share, &rough, ledged);
    let cliffs = d::fbm3d("cliffs", 1.0 / 48.0, 3).scale_domain([1.0, 1.5, 1.0].into()) * 0.55;

    // Materials follow the terrain: meadows and snow only where it is flat enough, with wavy
    // tree and snow lines; steep faces stay bare rock
    let below_meadow_line = cond::field(
        d::y() + d::fbm2d("meadow_line", 1.0 / 90.0, 2) * 18.0,
        f32::MIN..92.0,
    );
    let above_snow_line = cond::field(
        d::y() + d::fbm2d("snow_line", 1.0 / 70.0, 2) * 16.0,
        122.0..f32::MAX,
    );
    let mountain_surface = m::queue([
        m::when(
            above_snow_line.and(cond::slope(0..3)).and(cond::depth(0..2)),
            m::block(p.block("snow")),
        ),
        m::when(
            below_meadow_line.and(cond::slope(0..2)),
            surface_layers(p.block("grass"), p.block("dirt"), Thickness::Fixed(2)),
        ),
        // Scree gathers on moderate slopes
        m::when(
            cond::slope(1..4)
                .and(cond::depth(0..2))
                .and(cond::field(d::fbm2d("scree", 1.0 / 25.0, 2), 0.1..f32::MAX)),
            m::block(p.block("gravel")),
        ),
    ]);
    let mountains = Biome::new(
        "mountains",
        with_caves(land(&base + peaks * &mountain_rise, 20.0) + cliffs),
        with_shore(p, &ice, mountain_surface),
    )
    .map_color(0x8a8580)
    .prop(
        trees(
            p,
            "mountain_trees",
            [(0.8, spruce()), (0.2, big_spruce())],
            "grass",
            (11, 0.7),
            0.4,
        )
        .rule(PlacementRule::GroundY(SEA_LEVEL + 1..85)),
    );

    let plains = plains
        .prop(meadow_flowers(p))
        .prop(meadow_grass(p))
        .prop(ground_cover(
            p,
            "clover",
            "grass",
            2,
            0.5,
            Some(patches("clover", 30.0, 0.6)),
        ))
        .prop(boulders(p, "plains_boulders", 40, 0.25));
    let forest = forest
        .prop(plant_groups(
            p,
            "forest_plants",
            6,
            0.75,
            &[
                (0.34, &[(1.8, "fern"), (2.3, "short_grass")]),
                (0.18, &[(2.1, "clover")]),
                (0.14, &[(1.5, "daisy"), (2.2, "fern")]),
                (0.14, &[(1.5, "broad_grass"), (2.2, "short_grass")]),
                (0.16, &[(2.0, "sparse_grass")]),
                (0.04, &[(1.1, "hollyhock"), (2.0, "clover")]),
            ],
        ))
        .prop(ground_cover(p, "clover", "grass", 3, 0.4, None));
    let taiga = taiga
        .prop(plant_groups(
            p,
            "taiga_plants",
            7,
            0.75,
            &[
                (0.45, &[(1.5, "fern"), (2.0, "sparse_grass")]),
                (0.25, &[(1.2, "upright_grass"), (1.9, "sparse_grass")]),
                (0.20, &[(1.8, "sparse_grass")]),
                (0.10, &[(1.0, "lupine"), (1.8, "short_grass")]),
            ],
        ))
        .prop(boulders(p, "taiga_boulders", 28, 0.3));
    let tundra = tundra.prop(boulders(p, "tundra_boulders", 22, 0.35));
    let mountains = mountains
        .prop(boulders(p, "mountain_boulders", 16, 0.4))
        .prop(mountain_meadow(p));

    // Every biome shares the same ores, so their pockets are placed once for all of them
    let ores = ores(p);
    let with_ores = |biome: Biome| ores.iter().fold(biome, |biome, ore| biome.deposit(ore.clone()));

    WorldStructure::new(settings)
        .climate_param("continentalness", climate.continentalness, 3.0)
        .climate_param("temperature", climate.temperature, 1.0)
        .climate_param("humidity", climate.humidity, 1.0)
        .climate_param("ruggedness", climate.ruggedness, 1.0)
        .biome(with_ores(ocean).climate_point([
            ("continentalness", -0.7),
            ("temperature", 0.0),
            ("humidity", 0.0),
            ("ruggedness", 0.0),
        ]))
        .biome(with_ores(plains).climate_point([
            ("continentalness", 0.25),
            ("temperature", 0.1),
            ("humidity", -0.2),
            ("ruggedness", -0.4),
        ]))
        .biome(with_ores(forest).climate_point([
            ("continentalness", 0.3),
            ("temperature", 0.15),
            ("humidity", 0.5),
            ("ruggedness", -0.1),
        ]))
        .biome(with_ores(taiga).climate_point([
            ("continentalness", 0.35),
            ("temperature", -0.5),
            ("humidity", 0.3),
            ("ruggedness", 0.0),
        ]))
        .biome(with_ores(tundra).climate_point([
            ("continentalness", 0.3),
            ("temperature", -0.85),
            ("humidity", -0.2),
            ("ruggedness", -0.2),
        ]))
        .biome(with_ores(desert).climate_point([
            ("continentalness", 0.3),
            ("temperature", 0.75),
            ("humidity", -0.6),
            ("ruggedness", -0.2),
        ]))
        .biome(with_ores(mountains).climate_point([
            ("continentalness", 0.6),
            ("temperature", -0.1),
            ("humidity", 0.0),
            ("ruggedness", 0.85),
        ]))
}

/// A flat meadow with scattered trees: for building and for testing.
pub fn flat(registry: &Registry) -> WorldStructure {
    const GROUND: f32 = 8.0;
    let p = &BlockPalette::new(registry);

    let mut settings = WorldSettings::new(p.empty(), p.block("stone"));
    settings.vertical_range = -64..128;

    let meadow = Biome::new(
        "meadow",
        d::height_field(GROUND + 0.5, 8.0),
        m::solidity(
            surface_layers(p.block("grass"), p.block("dirt"), Thickness::Fixed(3)),
            m::nothing(),
        ),
    )
    .map_color(0x8db360)
    .climate("uniform", 0.0)
    .prop(
        PropDistribution::new(
            "flat_trees",
            AnyOf::new(
                [(0.6, young_tree()), (0.3, oak()), (0.1, old_oak())]
                    .map(|(share, form)| (share, tree(p, form))),
            ),
            Positions::JitteredGrid {
                spacing: 26,
                jitter: 0.6,
            },
        )
        .chance(0.4),
    )
    .prop(meadow_flowers(p))
    .prop(meadow_grass(p));

    WorldStructure::new(settings)
        .climate_param("uniform", d::constant(0.0), 1.0)
        .biome(meadow)
}
