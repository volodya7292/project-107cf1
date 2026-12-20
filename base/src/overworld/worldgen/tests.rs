use super::density::compiled::{CompiledDensities, DensityCompiler, NodeId};
use super::density::{self as d, Axis, Curve, Density};
use super::material::{self as m, MaterialCompiler, MaterialCtx, Thickness, cond};
use super::prop::{
    PlacementRule, Positions, Prop, PropBounds, PropDistribution, PropRng, PropSink, PropSite, Replace,
};
use super::{Biome, BlockPalette, Deposit, SamplePos, WorldGen, WorldSettings, WorldStructure, presets};
use crate::main_registry::MainRegistry;
use crate::overworld::block::BlockState;
use crate::overworld::light_state::LightLevel;
use crate::overworld::position::ClusterBlockPos;
use crate::overworld::raw_cluster::{BlockDataImpl, RawCluster};
use crate::registry::StatelessBlock;
use approx::assert_abs_diff_eq;
use common::glm::{I64Vec2, I64Vec3, Vec3};
use std::sync::Arc;

const SIZE: i64 = RawCluster::SIZE as i64;

fn compile(density: &Density) -> (CompiledDensities, NodeId) {
    let mut c = DensityCompiler::new(42);
    let id = c.add_root(density);
    (c.finish(), id)
}

/// A position near the origin.
fn at(p: Vec3) -> SamplePos {
    SamplePos::new(I64Vec3::zeros(), p)
}

fn eval(density: &Density, p: Vec3) -> f32 {
    let (compiled, id) = compile(density);
    compiled.eval(id, &at(p), &mut compiled.new_ctx())
}

fn test_points() -> Vec<SamplePos> {
    (0..64)
        .map(|i| {
            let f = i as f32;
            at(Vec3::new(
                f * 13.7 - 400.0,
                (f * 7.3) % 200.0 - 100.0,
                f * -5.1 + 77.0,
            ))
        })
        .collect()
}

// Density graphs
// --------------------------------------------------------------------------------------------------------

#[test]
fn density_math_nodes() {
    let p = Vec3::new(3.0, -2.0, 5.0);
    assert_abs_diff_eq!(eval(&(d::x() * 2.0 + d::z() - 1.0), p), 10.0);
    assert_abs_diff_eq!(eval(&(-d::y()).abs().square(), p), 4.0);
    assert_abs_diff_eq!(eval(&d::y().cube(), p), -8.0);
    assert_abs_diff_eq!(eval(&d::x().min(d::z()).max(4.0), p), 4.0);
    assert_abs_diff_eq!(eval(&(d::x() * 10.0).clamp(-1.0, 1.0), p), 1.0);
    assert_abs_diff_eq!(eval(&d::x().remap(0.0, 6.0, -1.0, 1.0), p), 0.0);
    assert_abs_diff_eq!(eval(&(d::x() / 2.0), p), 1.5);
    assert_abs_diff_eq!(eval(&(10.0 - d::x()), p), 7.0);
    assert_abs_diff_eq!(eval(&d::lerp(0.25, d::constant(0.0), d::x() * 4.0), p), 3.0);
    assert_abs_diff_eq!(
        eval(&d::x().select(4.0, d::constant(-1.0), d::constant(1.0)), p),
        -1.0
    );
    assert_abs_diff_eq!(
        eval(&d::z().select(4.0, d::constant(-1.0), d::constant(1.0)), p),
        1.0
    );
    assert_abs_diff_eq!(eval(&d::y_gradient(0.0, -4.0, 0.0, 1.0), p), 0.5);
    assert_abs_diff_eq!(
        eval(&d::y_gradient(0.0, -4.0, 0.0, 1.0), Vec3::new(0.0, -100.0, 0.0)),
        1.0
    );
    assert_abs_diff_eq!(eval(&d::height_field(10.0, 4.0), p), 3.0);
}

#[test]
fn terrace_makes_ledges() {
    let at = |v: f32, sharpness: f32| eval(&d::x().terrace(10.0, sharpness), Vec3::new(v, 0.0, 0.0));
    // Multiples and midpoints of the step stay in place
    for v in [-20.0, 0.0, 10.0, 15.0, 30.0] {
        assert_abs_diff_eq!(at(v, 3.0), v, epsilon = 1e-4);
    }
    // Sharpness 1 changes nothing
    assert_abs_diff_eq!(at(3.7, 1.0), 3.7, epsilon = 1e-4);
    // Near a ledge the height barely changes, in the middle of a rise it changes fast
    assert!(at(2.0, 3.0) < 0.2 && at(8.0, 3.0) > 9.8);
    assert!(at(5.5, 3.0) - at(4.5, 3.0) > 2.0);
    // Monotone, so ledges never overhang
    let mut prev = f32::MIN;
    for i in -300..300 {
        let v = at(i as f32 * 0.1, 3.0);
        assert!(v >= prev);
        prev = v;
    }
}

#[test]
fn slope_condition_separates_flats_from_faces() {
    let reg = MainRegistry::init();
    let bl = blocks(&reg);
    let mut settings = WorldSettings::new(bl.empty, bl.c);
    settings.vertical_range = -48..96;
    // A ramp along X: flat below x = 0, rising 3 blocks per block above
    let height = (d::x() * 3.0).clamp(0.0, 60.0) + 0.5;
    let materials = m::solidity(
        m::queue([
            m::when(cond::slope(0..2).and(cond::depth(0..1)), m::block(bl.a)),
            m::when(cond::depth(0..1), m::block(bl.b)),
        ]),
        m::nothing(),
    );
    let structure = WorldStructure::new(settings)
        .climate_param("c", d::constant(0.0), 1.0)
        .biome(Biome::new("ramp", d::height_field(height, 4.0), materials).climate("c", 0.0));
    let world = WorldGen::new(reg.registry(), structure, 1);

    let top_block = |x: i64| {
        let y = world.surface_at(x, 5);
        let origin = I64Vec3::new(x, y, 5).map(|v| v.div_euclid(SIZE) * SIZE);
        let cluster = generate(&world, origin);
        block_id(&cluster, x - origin.x, y - origin.y, 5 - origin.z)
    };
    assert_eq!(top_block(-10), bl.a.block_id);
    assert_eq!(top_block(8), bl.b.block_id);
    // Also right at a cluster border, where the neighbour column is in another cluster
    assert_eq!(top_block(-SIZE), bl.a.block_id);
    assert_eq!(top_block(SIZE / 3 * 3 - 12), bl.b.block_id);
}

#[test]
fn density_domain_nodes() {
    let p = Vec3::new(3.0, -2.0, 5.0);
    let coords = d::x() + d::y() * 100.0 + d::z() * 10_000.0;

    assert_abs_diff_eq!(eval(&coords.at_y(7.0), p), 3.0 + 700.0 + 50_000.0);
    assert_abs_diff_eq!(
        eval(&coords.scale_domain(Vec3::new(2.0, 1.0, 0.5)), p),
        6.0 - 200.0 + 25_000.0
    );
    assert_abs_diff_eq!(
        eval(&coords.shift_domain(Vec3::new(1.0, 1.0, 1.0)), p),
        4.0 - 100.0 + 60_000.0
    );
    assert_abs_diff_eq!(
        eval(&coords.warp_xz(d::constant(1.0), d::y(), 2.0), p),
        5.0 - 200.0 + 10_000.0
    );
}

#[test]
fn curves() {
    let linear = Curve::linear(&[(0.0, 0.0), (1.0, 10.0), (2.0, 10.0)]);
    assert_abs_diff_eq!(linear.eval(-5.0), 0.0);
    assert_abs_diff_eq!(linear.eval(0.5), 5.0);
    assert_abs_diff_eq!(linear.eval(1.5), 10.0);
    assert_abs_diff_eq!(linear.eval(5.0), 10.0);

    let points = [(-1.0, -50.0), (-0.2, -5.0), (0.0, 0.0), (0.3, 10.0), (1.0, 12.0)];
    let smooth = Curve::smooth(&points);
    for (x, y) in points {
        assert_abs_diff_eq!(smooth.eval(x), y, epsilon = 1e-4);
    }
    // Monotone input gives a monotone curve without overshoot
    let mut prev = f32::MIN;
    for i in 0..=1000 {
        let v = smooth.eval(-1.0 + i as f32 * 0.002);
        assert!(v >= prev - 1e-4 && (-50.0..=12.0).contains(&v));
        prev = v;
    }
}

#[test]
fn noise_is_seeded_and_bounded() {
    let noise = d::fbm3d("n", 1.0 / 30.0, 4);
    let mut a = DensityCompiler::new(1);
    let mut b = DensityCompiler::new(2);
    let (ia, ib) = (a.add_root(&noise), b.add_root(&noise));
    let (a, b) = (a.finish(), b.finish());
    let (mut ca, mut cb) = (a.new_ctx(), b.new_ctx());

    let mut differs = false;
    for p in test_points() {
        let va = a.eval(ia, &p, &mut ca);
        assert!((-1.0..=1.0).contains(&va));
        assert_eq!(va, a.eval(ia, &p, &mut a.new_ctx()));
        differs |= va != b.eval(ib, &p, &mut cb);
    }
    assert!(differs, "different world seeds must give different noise");

    for output in [
        d::CellReturn::Distance,
        d::CellReturn::BorderDistance,
        d::CellReturn::CellValue,
    ] {
        let cell = d::cellular2d("c", 1.0 / 20.0, output);
        let (compiled, id) = compile(&cell);
        for p in test_points() {
            let v = compiled.eval(id, &p, &mut compiled.new_ctx());
            assert!((-1.0..=1.5).contains(&v), "{output:?}: {v}");
        }
    }
}

#[test]
fn compiler_folds_constants_and_dedupes_shared_nodes() {
    let folded = (d::constant(2.0) * 3.0 + 1.0).clamp(0.0, 5.0);
    let (compiled, id) = compile(&folded);
    assert_abs_diff_eq!(
        compiled.eval(id, &at(Vec3::zeros()), &mut compiled.new_ctx()),
        5.0
    );
    assert!(!compiled.depends_on(id, Axis::X));

    let shared = d::fbm2d("shared", 0.01, 3);
    let graph = &shared * d::y() + &shared;
    let (compiled, _) = compile(&graph);
    // noise, y, mul, add
    assert_eq!(compiled.len(), 4);
}

#[test]
fn caches_never_change_results() {
    let base = d::fbm2d("base", 1.0 / 200.0, 3) * 40.0;
    let warp = d::fbm2d("warp", 1.0 / 50.0, 1);
    let graph = d::height_field(&base, 10.0) + d::fbm3d("detail", 1.0 / 20.0, 2).warp_xz(&warp, &warp, 8.0)
        - (&base * 0.01).at_y(3.0);

    let mut c = DensityCompiler::new(7);
    let id = c.add_root(&graph);
    let base_id = c.add_root(&base);
    let compiled = c.finish();
    assert!(
        compiled.is_cached(base_id),
        "a 2D node below a 3D node must be cached"
    );

    // Interleave positions so caches see hits and misses
    let mut shared_ctx = compiled.new_ctx();
    for p in test_points().iter().chain(test_points().iter().rev()) {
        for dy in [0.0, 1.0, 0.0] {
            let q = p.translated(Vec3::new(0.0, dy, 0.0));
            let cached = compiled.eval(id, &q, &mut shared_ctx);
            let fresh = compiled.eval(id, &q, &mut compiled.new_ctx());
            assert_eq!(cached, fresh);
        }
    }
}

#[test]
fn custom_nodes_receive_seed() {
    let graph = d::custom(&[Axis::X], |seed, p| seed as f32 + p.coord(0));
    assert_abs_diff_eq!(eval(&graph, Vec3::new(1.0, 0.0, 0.0)), 43.0);
}

// Materials
// --------------------------------------------------------------------------------------------------------

struct Blocks {
    empty: BlockState<StatelessBlock>,
    a: BlockState<StatelessBlock>,
    b: BlockState<StatelessBlock>,
    c: BlockState<StatelessBlock>,
}

fn named(reg: &MainRegistry, name: &str) -> BlockState<StatelessBlock> {
    BlockPalette::new(reg.registry()).block(name)
}

fn blocks(reg: &MainRegistry) -> Blocks {
    Blocks {
        empty: reg.block_empty,
        a: named(&reg, "grass"),
        b: named(&reg, "dirt"),
        c: named(&reg, "stone"),
    }
}

fn mat_ctx(depth: u32, y: i64, solid: bool) -> MaterialCtx {
    MaterialCtx {
        pos: I64Vec3::new(0, y, 0),
        solid,
        depth,
        space_above: 10,
        exposed: true,
        slope: 0,
        sea: false,
    }
}

#[test]
fn material_layers_and_queue() {
    let reg = MainRegistry::init();
    let bl = blocks(&reg);
    let provider = m::solidity(
        m::queue([
            m::when(cond::y(100..200), m::block(bl.c)),
            m::layers([
                (Thickness::Fixed(1), m::block(bl.a)),
                (Thickness::Fixed(2), m::block(bl.b)),
            ]),
        ]),
        m::nothing(),
    );

    let mut dc = DensityCompiler::new(0);
    let mut mc = MaterialCompiler::new(0);
    let id = mc.add(&provider, &mut dc);
    let (densities, materials) = (dc.finish(), mc.finish());
    let mut ctx = densities.new_ctx();
    let mut block_at = |depth, y, solid| {
        materials
            .eval(id, &mat_ctx(depth, y, solid), &densities, &mut ctx)
            .and_then(|m| m.block_id())
    };

    assert_eq!(block_at(0, 0, true), Some(bl.a.block_id));
    assert_eq!(block_at(1, 0, true), Some(bl.b.block_id));
    assert_eq!(block_at(2, 0, true), Some(bl.b.block_id));
    assert_eq!(block_at(3, 0, true), None);
    assert_eq!(block_at(0, 150, true), Some(bl.c.block_id));
    assert_eq!(block_at(0, 0, false), None);
    assert!(materials.empty_fill_range(id).is_empty());
}

#[test]
fn material_weighted_is_deterministic_and_distributed() {
    let reg = MainRegistry::init();
    let bl = blocks(&reg);
    let provider = m::weighted("w", [(1.0, m::block(bl.a)), (3.0, m::block(bl.b))]);

    let mut dc = DensityCompiler::new(0);
    let mut mc = MaterialCompiler::new(0);
    let id = mc.add(&provider, &mut dc);
    let (densities, materials) = (dc.finish(), mc.finish());
    let mut ctx = densities.new_ctx();

    let mut count_b = 0;
    for i in 0..4000 {
        let mctx = MaterialCtx {
            pos: I64Vec3::new(i, i, i * 7),
            ..mat_ctx(0, i, true)
        };
        let first = materials
            .eval(id, &mctx, &densities, &mut ctx)
            .unwrap()
            .block_id();
        let second = materials
            .eval(id, &mctx, &densities, &mut ctx)
            .unwrap()
            .block_id();
        assert_eq!(first, second);
        count_b += (first == Some(bl.b.block_id)) as u32;
    }
    assert!((2700..3300).contains(&count_b), "{count_b}");
    assert_eq!(materials.empty_fill_range(id), i64::MIN..i64::MAX);
}

// World generation
// --------------------------------------------------------------------------------------------------------

/// Places a horizontal plus sign: `center` at the anchor and arms of `ARM` blocks along X and Z.
struct PlusProp {
    center: BlockState<StatelessBlock>,
    arm: BlockState<StatelessBlock>,
}

const ARM: i64 = 7;

impl Prop for PlusProp {
    fn bounds(&self) -> PropBounds {
        PropBounds {
            min: I64Vec3::new(-ARM, 2, -ARM),
            max: I64Vec3::new(ARM, 2, ARM),
        }
    }

    fn place(&self, _site: PropSite, _rng: &mut PropRng, sink: &mut dyn PropSink) {
        for i in 1..=ARM {
            for offset in [
                I64Vec3::new(i, 2, 0),
                I64Vec3::new(-i, 2, 0),
                I64Vec3::new(0, 2, i),
                I64Vec3::new(0, 2, -i),
            ] {
                sink.set(offset, self.arm, Replace::Always);
            }
        }
        sink.set(I64Vec3::new(0, 2, 0), self.center, Replace::Always);
    }
}

const FLAT_HEIGHT: i64 = 10;

/// A flat world; `prop_arms` scatters [`PlusProp`]s with arms of that block.
fn flat_world(reg: &MainRegistry, prop_arms: Option<&str>) -> WorldStructure {
    let bl = blocks(reg);
    let mut settings = WorldSettings::new(bl.empty, named(&reg, "stone"));
    settings.vertical_range = -48..96;

    let mut biome = Biome::new(
        "flat",
        d::height_field(FLAT_HEIGHT as f32 + 0.5, 4.0),
        m::solidity(m::layers([(Thickness::Fixed(1), m::block(bl.a))]), m::nothing()),
    )
    .climate("c", 0.0);
    if let Some(arm) = prop_arms {
        biome = biome.prop(
            PropDistribution::new(
                "plus",
                PlusProp {
                    center: named(&reg, "log"),
                    arm: named(&reg, arm),
                },
                Positions::JitteredGrid {
                    spacing: 20,
                    jitter: 0.5,
                },
            )
            .rule(PlacementRule::OnBlocks(vec![bl.a.block_id])),
        );
    }

    WorldStructure::new(settings)
        .climate_param("c", d::constant(0.0), 1.0)
        .biome(biome)
}

fn generate(world: &WorldGen, origin: I64Vec3) -> RawCluster {
    let mut cluster = RawCluster::new();
    world.generate_cluster(origin, &mut cluster);
    cluster
}

fn block_id(cluster: &RawCluster, x: i64, y: i64, z: i64) -> u16 {
    cluster
        .get(&ClusterBlockPos::new(x as usize, y as usize, z as usize))
        .block_id()
}

#[test]
fn flat_world_terrain_materials_and_sky_light() {
    let reg = MainRegistry::init();
    let world = WorldGen::new(reg.registry(), flat_world(&reg, None), 1);
    let cluster = generate(&world, I64Vec3::zeros());

    assert_eq!(world.surface_at(5, 5), FLAT_HEIGHT);
    for y in 0..SIZE {
        let expected = if y < FLAT_HEIGHT {
            named(&reg, "stone").block_id
        } else if y == FLAT_HEIGHT {
            named(&reg, "grass").block_id
        } else {
            reg.block_empty.block_id
        };
        assert_eq!(block_id(&cluster, 3, y, 7), expected, "y = {y}");

        let light = cluster
            .get(&ClusterBlockPos::new(3, y as usize, 7))
            .sky_light_state();
        if y > FLAT_HEIGHT {
            assert_eq!(light, LightLevel::MAX);
        }
    }

    // Far below the vertical range everything is the default solid block
    let deep = generate(&world, I64Vec3::new(0, -10 * SIZE, 0));
    assert_eq!(block_id(&deep, 0, 0, 0), named(&reg, "stone").block_id);
    // Far above it everything is empty
    let sky = generate(&world, I64Vec3::new(0, 10 * SIZE, 0));
    assert_eq!(block_id(&sky, 0, 0, 0), reg.block_empty.block_id);
}

#[test]
fn generation_is_deterministic() {
    let reg = MainRegistry::init();
    let a = WorldGen::new(reg.registry(), presets::overworld(reg.registry()), 1234);
    let b = WorldGen::new(reg.registry(), presets::overworld(reg.registry()), 1234);

    for origin in [I64Vec3::new(0, 0, 0), I64Vec3::new(-SIZE * 3, -SIZE, SIZE * 5)] {
        let (ca, cb) = (generate(&a, origin), generate(&b, origin));
        assert!(
            ca.cells()
                .iter()
                .zip(cb.cells())
                .all(|(x, y)| x.block_id == y.block_id
                    && x.variant == y.variant
                    && x.sky_light_state == y.sky_light_state)
        );
    }
}

#[test]
fn conifer_assigns_roles_orientations_and_tapered_trunk() {
    use super::prop::{PropSite, Tree, TreeShape};
    use crate::overworld::block::BlockVariant;
    use crate::overworld::block_appearance::{ConiferRole, FoliageVariant};

    struct Collect(Vec<(I64Vec3, u16, BlockVariant)>);
    impl PropSink for Collect {
        fn set(&mut self, offset: I64Vec3, block: BlockState<StatelessBlock>, _: Replace) {
            self.0.push((offset, block.block_id, block.variant));
        }
    }

    let reg = MainRegistry::init();
    let logs = [
        named(&reg, "spruce_log"),
        named(&reg, "spruce_log_medium"),
        named(&reg, "spruce_log_thin"),
    ];
    let leaves = named(&reg, "spruce_leaves");
    let tree = Tree {
        logs,
        branch: None,
        leaves,
        trunk_height: 15..=15,
        shape: TreeShape::Conifer { radius: (3.6, 3.6) },
    };
    let mut out = Collect(Vec::new());
    tree.place(
        PropSite {
            anchor: I64Vec3::new(10, 20, -15),
            world_seed: 7,
        },
        &mut PropRng::new(42),
        &mut out,
    );

    let mut roles = [0u32; 4];
    let mut octants = [0u32; 8];
    let mut log_counts = [0u32; 3];
    let mut tree_shade = None;
    for (pos, id, variant) in out.0 {
        if let Some(i) = logs.iter().position(|b| b.block_id == id) {
            log_counts[i] += 1;
            continue;
        }
        if id != leaves.block_id {
            continue;
        }
        let fv = FoliageVariant::decode(variant);
        assert!(fv.role < 4, "unexpected role {} at {pos:?}", fv.role);
        assert_eq!(
            *tree_shade.get_or_insert(fv.shade),
            fv.shade,
            "shade must stay constant per tree"
        );
        roles[fv.role as usize] += 1;
        octants[fv.octant as usize] += 1;
        if (pos.x, pos.z) == (0, 0) {
            assert_eq!(fv.role, ConiferRole::Tip as u8);
        }
    }
    assert!(roles.iter().all(|&c| c > 0), "missing conifer roles: {roles:?}");
    assert!(octants.iter().all(|&c| c > 0), "missing octants: {octants:?}");
    assert!(
        log_counts.iter().all(|&c| c > 0),
        "expected tapered trunk across all 3 log widths: {log_counts:?}"
    );
}

#[test]
fn broadleaf_assigns_roles_orientations_and_shades() {
    use super::prop::{PropSite, Tree, TreeShape};
    use crate::overworld::block::BlockVariant;
    use crate::overworld::block_appearance::{BroadleafRole, FoliageShade, FoliageVariant};

    struct Collect(Vec<(I64Vec3, u16, BlockVariant)>);
    impl PropSink for Collect {
        fn set(&mut self, offset: I64Vec3, block: BlockState<StatelessBlock>, _: Replace) {
            self.0.push((offset, block.block_id, block.variant));
        }
    }

    let reg = MainRegistry::init();
    let logs = [
        named(&reg, "log"),
        named(&reg, "log_medium"),
        named(&reg, "log_thin"),
    ];
    let branch = named(&reg, "log_branch");
    let leaves = named(&reg, "leaves");
    let tree = Tree {
        logs,
        branch: Some(branch),
        leaves,
        trunk_height: 10..=10,
        shape: TreeShape::Round { radius: (4.0, 4.0) },
    };

    let mut roles = [0u32; 4];
    let mut octants = [0u32; 8];
    let mut log_counts = [0u32; 3];
    let mut branch_count = 0u32;
    let mut shades_seen = [0u32; FoliageShade::COUNT];

    for i in 0..40 {
        let mut out = Collect(Vec::new());
        tree.place(
            PropSite {
                anchor: I64Vec3::new(i * 19, 10, i * 13 - 200),
                world_seed: 99,
            },
            &mut PropRng::new(i as u64 + 1),
            &mut out,
        );
        let mut tree_shade = None;
        for (pos, id, variant) in out.0 {
            if let Some(k) = logs.iter().position(|b| b.block_id == id) {
                log_counts[k] += 1;
                continue;
            }
            if id == branch.block_id {
                assert!(
                    variant.raw() < 4,
                    "unexpected branch direction {variant:?} at {pos:?}"
                );
                branch_count += 1;
                continue;
            }
            if id != leaves.block_id {
                continue;
            }
            let fv = FoliageVariant::decode(variant);
            assert!(
                fv.role <= BroadleafRole::Under as u8,
                "unexpected role {} at {pos:?}",
                fv.role
            );
            assert_eq!(*tree_shade.get_or_insert(fv.shade), fv.shade);
            roles[fv.role as usize] += 1;
            octants[fv.octant as usize] += 1;
        }
        shades_seen[tree_shade.unwrap() as usize] += 1;
    }
    assert!(roles.iter().all(|&c| c > 0), "missing broadleaf roles: {roles:?}");
    assert!(octants.iter().all(|&c| c > 0), "missing octants: {octants:?}");
    assert!(
        log_counts.iter().all(|&c| c > 0),
        "missing tapered logs: {log_counts:?}"
    );
    assert!(
        branch_count >= 80,
        "expected forked branches on tall trees, got {branch_count}"
    );
    assert!(
        shades_seen.iter().all(|&c| c > 0),
        "expected all 3 tree shades across forest sites: {shades_seen:?}"
    );
}

#[test]
fn props_are_seamless_across_clusters() {
    let reg = MainRegistry::init();
    let world = WorldGen::new(reg.registry(), flat_world(&reg, Some("leaves")), 99);

    // 6x6 clusters around the origin; check props centered in the inner 4x4
    let range = -3..3;
    let mut blocks = common::types::HashMap::<(i64, i64), u16>::default();
    let prop_y = FLAT_HEIGHT + 1 + 2;
    for cx in range.clone() {
        for cz in range.clone() {
            let origin = I64Vec3::new(cx * SIZE, 0, cz * SIZE);
            let cluster = generate(&world, origin);
            for x in 0..SIZE {
                for z in 0..SIZE {
                    blocks.insert((origin.x + x, origin.z + z), block_id(&cluster, x, prop_y, z));
                }
            }
        }
    }

    let inner = -2 * SIZE..2 * SIZE;
    let centers: Vec<_> = blocks
        .iter()
        .filter(|((x, z), id)| inner.contains(x) && inner.contains(z) && **id == named(&reg, "log").block_id)
        .map(|(p, _)| *p)
        .collect();
    assert!(
        centers.len() >= 4,
        "expected several props, found {}",
        centers.len()
    );

    let mut crossing = 0;
    for (x, z) in centers {
        for i in 1..=ARM {
            for (ax, az) in [(x + i, z), (x - i, z), (x, z + i), (x, z - i)] {
                assert_eq!(
                    blocks[&(ax, az)],
                    named(&reg, "leaves").block_id,
                    "missing arm block of prop at ({x}, {z})"
                );
                crossing += (ax.div_euclid(SIZE) != x.div_euclid(SIZE)
                    || az.div_euclid(SIZE) != z.div_euclid(SIZE)) as u32;
            }
        }
    }
    assert!(
        crossing > 0,
        "no prop crossed a cluster border; the test is not meaningful"
    );
}

/// Sky light of the cells of the arms of [`PlusProp`]s in the origin cluster and of the cells below them.
fn light_at_prop_arms(reg: &MainRegistry, arm: &str) -> Vec<(LightLevel, LightLevel, bool)> {
    let world = WorldGen::new(reg.registry(), flat_world(reg, Some(arm)), 99);
    let cluster = generate(&world, I64Vec3::zeros());
    let arm_y = (FLAT_HEIGHT + 3) as usize;
    let arm_id = named(reg, arm).block_id;

    let mut result = Vec::new();
    for x in 0..SIZE as usize {
        for z in 0..SIZE as usize {
            let cell = cluster.get(&ClusterBlockPos::new(x, arm_y, z));
            if cell.block_id() == arm_id {
                let below = cluster.get(&ClusterBlockPos::new(x, arm_y - 1, z));
                result.push((cell.sky_light_state(), below.sky_light_state(), below.active()));
            }
        }
    }
    assert!(!result.is_empty());
    result
}

#[test]
fn opaque_props_shade_cells_below_them() {
    let reg = MainRegistry::init();
    for (_, below, below_active) in light_at_prop_arms(&reg, "dirt") {
        assert_eq!(below, LightLevel::ZERO);
        // Arms are one block wide, so every shaded cell borders a lit one
        assert!(below_active);
    }
}

#[test]
fn foliage_dims_light_instead_of_blocking_it() {
    let reg = MainRegistry::init();
    let leaves = reg.registry().get_block(named(&reg, "leaves").block_id).unwrap();
    assert!(leaves.can_pass_light() && leaves.light_attenuation() > 0);
    let dimmed = LightLevel::from_intensity(LightLevel::MAX_COMPONENT_VALUE - leaves.light_attenuation());

    for (inside, below, below_active) in light_at_prop_arms(&reg, "leaves") {
        assert_eq!(inside, dimmed);
        assert_eq!(below, dimmed);
        // Brighter neighbours let the light engine even the light out
        assert!(below_active);
    }
}

#[test]
fn plants_do_not_shade_the_ground() {
    let reg = MainRegistry::init();
    let world = WorldGen::new(reg.registry(), presets::flat(reg.registry()), 3);
    let plant = named(&reg, "tall_grass").block_id;
    let grass = named(&reg, "grass").block_id;

    let (mut plants, mut fully_lit) = (0, 0);
    for origin in [
        I64Vec3::zeros(),
        I64Vec3::new(SIZE, 0, 0),
        I64Vec3::new(0, 0, SIZE),
    ] {
        let cluster = generate(&world, origin);
        for x in 0..SIZE {
            for z in 0..SIZE {
                let y = world.surface_at(origin.x + x, origin.z + z) + 1;
                if block_id(&cluster, x, y, z) != plant {
                    continue;
                }
                plants += 1;
                assert_eq!(block_id(&cluster, x, y - 1, z), grass);
                let cell = cluster.get(&ClusterBlockPos::new(x as usize, y as usize, z as usize));
                // Only tree crowns above may dim a plant
                assert!(!cell.sky_light_state().is_zero());
                fully_lit += (cell.sky_light_state() == LightLevel::MAX) as u32;
            }
        }
    }
    assert!(plants > 20, "expected a meadow, found {plants} plants");
    assert!(
        fully_lit * 10 >= plants * 8,
        "{fully_lit} of {plants} plants are fully lit"
    );
}

#[test]
fn ore_pockets_are_sparse_and_compact() {
    let pockets = d::blobs3d("ore", 12.0, (1.5, 3.0), 0.5);
    let (compiled, id) = compile(&pockets);
    let mut ctx = compiled.new_ctx();

    let (mut inside, mut total) = (0, 0);
    for x in 0..48 {
        for y in 0..48 {
            for z in 0..48 {
                let p = SamplePos::new(I64Vec3::new(x, y, z), Vec3::from_element(0.5));
                let v = compiled.eval(id, &p, &mut ctx);
                assert!(v <= 1.0);
                inside += (v > 0.0) as u32;
                total += 1;
            }
        }
    }
    let share = inside as f32 / total as f32;
    assert!((0.002..0.05).contains(&share), "ore share {share}");
}

#[test]
fn material_fields_use_world_coordinates() {
    // Grass where x + 2z < 0, dirt elsewhere: must hold in clusters at any height
    let reg = MainRegistry::init();
    let bl = blocks(&reg);
    let mut settings = WorldSettings::new(bl.empty, bl.c);
    settings.vertical_range = -96..96;
    let materials = m::solidity(
        m::field(d::x() + d::z() * 2.0, [(0.0, m::block(bl.a))], m::block(bl.b)),
        m::nothing(),
    );
    let structure = WorldStructure::new(settings)
        .climate_param("c", d::constant(0.0), 1.0)
        .biome(Biome::new("flat", d::height_field(80.5, 4.0), materials).climate("c", 0.0));
    let world = WorldGen::new(reg.registry(), structure, 1);

    for cy in -3..3 {
        for (cx, cz) in [(0, 0), (-1, 2), (3, -2)] {
            let origin = I64Vec3::new(cx, cy, cz) * SIZE;
            let cluster = generate(&world, origin);
            for (x, z) in [(0, 0), (5, 17), (23, 3), (11, 23)] {
                let (wx, wz) = (origin.x + x, origin.z + z);
                let expected = if wx + 2 * wz < 0 { bl.a } else { bl.b };
                assert_eq!(
                    block_id(&cluster, x, 0, z),
                    expected.block_id,
                    "at ({wx}, {}, {wz})",
                    origin.y
                );
            }
        }
    }
}

#[test]
fn deposits_match_per_block_reference() {
    // Pockets are placed per cluster by visiting grid cells; every block must come out as if
    // decided on its own, including pockets cut by cluster borders
    let reg = MainRegistry::init();
    let bl = blocks(&reg);
    let mut settings = WorldSettings::new(bl.empty, bl.c);
    settings.vertical_range = -48..96;
    let structure = WorldStructure::new(settings)
        .climate_param("c", d::constant(0.0), 1.0)
        .biome(
            Biome::new("flat", d::height_field(10.5, 4.0), m::nothing())
                .climate("c", 0.0)
                .deposit(Deposit::new("a", bl.a, 9, (1.5, 4.0), 0.7).y(-60..0))
                .deposit(Deposit::new("b", bl.b, 7, (1.2, 3.0), 0.5)),
        );
    let world = WorldGen::new(reg.registry(), structure, 3);

    let (mut deposits, mut crossing) = (0, 0);
    for origin in (-3..1)
        .flat_map(|cy| (-1..1).flat_map(move |cx| (-1..1).map(move |cz| I64Vec3::new(cx, cy, cz) * SIZE)))
    {
        let cluster = generate(&world, origin);
        for x in 0..SIZE {
            for y in 0..SIZE {
                for z in 0..SIZE {
                    let block = origin + I64Vec3::new(x, y, z);
                    let host = if block.y <= 10 {
                        bl.c.block_id
                    } else {
                        bl.empty.block_id
                    };
                    let expected = world.deposit_at(block, host).map_or(host, |b| b.block_id);
                    let actual = block_id(&cluster, x, y, z);
                    assert_eq!(actual, expected, "at {block:?}");
                    if actual != host {
                        deposits += 1;
                        let border = [x, y, z].iter().any(|v| *v == 0 || *v == SIZE - 1);
                        crossing += border as u32;
                    }
                }
            }
        }
    }
    assert!(
        deposits > 500 && crossing > 20,
        "{deposits} deposit blocks, {crossing} on borders"
    );
}

#[test]
fn overworld_ores_are_sparse() {
    let reg = MainRegistry::init();
    let world = WorldGen::new(reg.registry(), presets::overworld(reg.registry()), 11);
    let ores = [named(&reg, "coal_ore").block_id, named(&reg, "iron_ore").block_id];

    let mut counts = [0u32; 2];
    let mut total = 0;
    for i in 0..6 {
        let cluster = generate(&world, I64Vec3::new(i * SIZE, -3 * SIZE, -i * SIZE));
        for cell in cluster.cells() {
            total += 1;
            for (count, ore) in counts.iter_mut().zip(ores) {
                *count += (cell.block_id == ore) as u32;
            }
        }
    }
    let share = (counts[0] + counts[1]) as f32 / total as f32;
    assert!(counts.iter().all(|c| *c > 0), "{counts:?}");
    assert!((0.002..0.05).contains(&share), "ore share {share}");
}

#[test]
fn world_types_are_selectable() {
    use crate::overworld::generator::OverworldGenerator;

    let reg = MainRegistry::init();
    let names: Vec<_> = reg.registry().world_type_names().collect();
    assert_eq!(names, [MainRegistry::DEFAULT_WORLD_TYPE, "flat"]);
    assert_eq!(
        OverworldGenerator::new(1, &reg).world_type(),
        MainRegistry::DEFAULT_WORLD_TYPE
    );

    // The flat world has grass at the same height everywhere
    let generator = OverworldGenerator::with_world_type(1, &reg, "flat");
    let ground = generator.gen_spawn_point().offset(&I64Vec3::new(0, -1, 0));
    let mut cluster = RawCluster::new();
    generator.generate_cluster(&mut cluster, ground.cluster_pos());
    let grass = named(&reg, "grass").block_id;
    let tops: Vec<i64> = [(0, 0), (7, 19), (23, 23)]
        .iter()
        .map(|(x, z)| {
            (0..SIZE)
                .rev()
                .find(|y| block_id(&cluster, *x, *y, *z) == grass)
                .unwrap()
        })
        .collect();
    assert!(tops.windows(2).all(|w| w[0] == w[1]), "{tops:?}");
}

#[test]
fn biome_blending_mixes_neighbours() {
    let reg = MainRegistry::init();
    let bl = blocks(&reg);
    let mut settings = WorldSettings::new(bl.empty, bl.c);
    settings.vertical_range = -48..96;
    let biome = |name: &str, height: f32, c: f32| {
        Biome::new(name, d::height_field(height, 4.0), m::nothing()).climate("c", c)
    };
    // Biome border along x = 0
    let structure = WorldStructure::new(settings)
        .climate_param("c", d::x().clamp(-1.0, 1.0), 1.0)
        .biome(biome("low", 0.5, -1.0))
        .biome(biome("high", 40.5, 1.0));
    let world = WorldGen::new(reg.registry(), structure, 5);

    let far_low = world.biome_at(-200, 0);
    assert_eq!(far_low.iter().count(), 1);
    assert_eq!(world.biome_name(far_low.dominant()), "low");
    assert_eq!(world.biome_name(world.biome_at(200, 0).dominant()), "high");

    let border = world.biome_at(0, 0);
    assert_eq!(border.iter().count(), 2);
    assert_abs_diff_eq!(border.iter().map(|(_, w)| w).sum::<f32>(), 1.0, epsilon = 1e-5);

    // Terrain ramps smoothly instead of forming a 40-block cliff
    let heights: Vec<i64> = (-48..=48).map(|x| world.surface_at(x, 0)).collect();
    assert_eq!(*heights.first().unwrap(), 0);
    assert_eq!(*heights.last().unwrap(), 40);
    assert!(
        heights.windows(2).all(|w| (w[1] - w[0]).abs() <= 4),
        "{heights:?}"
    );
}

#[test]
#[should_panic(expected = "does not set climate parameter")]
fn validation_reports_missing_climate() {
    let reg = MainRegistry::init();
    let bl = blocks(&reg);
    let structure = WorldStructure::new(WorldSettings::new(bl.empty, bl.c))
        .climate_param("c", d::constant(0.0), 1.0)
        .biome(Biome::new("b", d::constant(1.0), m::nothing()));
    WorldGen::new(reg.registry(), structure, 0);
}

#[test]
#[should_panic(expected = "must not depend on Y")]
fn validation_rejects_3d_climate() {
    let reg = MainRegistry::init();
    let bl = blocks(&reg);
    let structure = WorldStructure::new(WorldSettings::new(bl.empty, bl.c))
        .climate_param("c", d::y(), 1.0)
        .biome(Biome::new("b", d::constant(1.0), m::nothing()).climate("c", 0.0));
    WorldGen::new(reg.registry(), structure, 0);
}

#[test]
fn terrain_stays_smooth_far_from_origin() {
    // Positions are split into a global integer and a local f32 part, so the terrain must look
    // the same at any distance: no noisy jitter from lost precision
    let reg = MainRegistry::init();
    let world = WorldGen::new(reg.registry(), presets::overworld(reg.registry()), 9);
    let roughness = |x0: i64, z0: i64| {
        let heights: Vec<i64> = (0..1500).map(|i| world.surface_at(x0 + i, z0 + i / 3)).collect();
        let steps: i64 = heights.windows(2).map(|w| (w[1] - w[0]).abs()).sum();
        steps as f32 / (heights.len() - 1) as f32
    };
    let near = roughness(0, 0);
    for (x, z) in [
        (1_000_000_000_000, -1_000_000_000_000),
        (-4_000_000_000_000_000, 3_000_000_000_000_000),
        (i64::MAX / 2, i64::MIN / 2),
    ] {
        let far = roughness(x, z);
        assert!(
            far <= (near * 2.0).max(3.0),
            "roughness at ({x}, {z}): {far}, near origin {near}"
        );
    }
}

#[test]
fn overworld_spawn_is_on_dry_land() {
    let reg = MainRegistry::init();
    let world = Arc::new(WorldGen::new(
        reg.registry(),
        presets::overworld(reg.registry()),
        77,
    ));
    let spawn = world.find_spawn(I64Vec2::zeros());
    assert!(spawn.y > presets::SEA_LEVEL);

    let origin = spawn.map(|v| v.div_euclid(SIZE) * SIZE);
    let below = spawn - I64Vec3::new(0, 1, 0);
    let rel = |p: I64Vec3| p - p.map(|v| v.div_euclid(SIZE) * SIZE);

    let cluster = generate(&world, origin);
    let r = rel(spawn);
    assert_eq!(block_id(&cluster, r.x, r.y, r.z), reg.block_empty.block_id);

    let below_cluster = generate(&world, below.map(|v| v.div_euclid(SIZE) * SIZE));
    let r = rel(below);
    assert_ne!(block_id(&below_cluster, r.x, r.y, r.z), reg.block_empty.block_id);
}

/// Writes a map of the default overworld, for visual inspection:
/// `WORLDGEN_PREVIEW=/path/map.png cargo test -p base --release -- --ignored render_overworld_preview`
#[test]
#[ignore]
fn render_overworld_preview() {
    let path = std::env::var("WORLDGEN_PREVIEW").unwrap_or_else(|_| "worldgen_preview.png".into());
    let seed = std::env::var("WORLDGEN_SEED")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let reg = MainRegistry::init();
    let world = WorldGen::new(reg.registry(), presets::overworld(reg.registry()), seed);

    let size = 768;
    let rgb = world.render_map(I64Vec2::zeros(), size, 8);
    common::image::save_buffer(
        &path,
        &rgb,
        size as u32,
        size as u32,
        common::image::ColorType::Rgb8,
    )
    .unwrap();
}

/// Writes a vertical X/Y slice through the default overworld (blocks colored by type), for visual inspection:
/// `WORLDGEN_SLICE=/path/slice.png cargo test -p base --release -- --ignored render_overworld_slice`
#[test]
#[ignore]
fn render_overworld_slice() {
    let path = std::env::var("WORLDGEN_SLICE").unwrap_or_else(|_| "worldgen_slice.png".into());
    let seed = std::env::var("WORLDGEN_SEED")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let mut z: i64 = std::env::var("WORLDGEN_SLICE_Z")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let reg = MainRegistry::init();
    let world = WorldGen::new(reg.registry(), presets::overworld(reg.registry()), seed);

    // `WORLDGEN_SLICE_PEAK=1` centers the slice on the highest point within 3000 blocks
    let mut center_x = 0;
    if std::env::var("WORLDGEN_SLICE_PEAK").is_ok() {
        let peak = (-60..60)
            .flat_map(|i| (-60..60).map(move |j| (i * 48, j * 48)))
            .max_by_key(|(x, z)| world.surface_at(*x, *z))
            .unwrap();
        (center_x, z) = (peak.0.div_euclid(SIZE) * SIZE, peak.1);
    }

    let colors = [
        (named(&reg, "stone"), [120, 120, 125]),
        (named(&reg, "dirt"), [122, 85, 52]),
        (named(&reg, "grass"), [90, 160, 60]),
        (named(&reg, "sand"), [219, 203, 143]),
        (named(&reg, "gravel"), [150, 140, 135]),
        (named(&reg, "snow"), [245, 248, 250]),
        (named(&reg, "log"), [108, 89, 67]),
        (named(&reg, "log_medium"), [118, 98, 74]),
        (named(&reg, "log_thin"), [128, 107, 82]),
        (named(&reg, "log_branch"), [128, 107, 82]),
        (named(&reg, "spruce_log"), [82, 55, 40]),
        (named(&reg, "spruce_log_medium"), [92, 63, 47]),
        (named(&reg, "spruce_log_thin"), [102, 71, 54]),
        (named(&reg, "leaves"), [40, 110, 30]),
        (named(&reg, "spruce_leaves"), [25, 80, 50]),
        (named(&reg, "coal_ore"), [20, 20, 24]),
        (named(&reg, "iron_ore"), [214, 150, 100]),
        (named(&reg, "tall_grass"), [130, 200, 80]),
        (named(&reg, "flower_red"), [220, 50, 50]),
        (named(&reg, "flower_yellow"), [245, 210, 60]),
    ];
    let (clusters_x, y_min, y_max) = (40, -96, 264);
    let (width, height) = ((clusters_x * SIZE) as usize, (y_max - y_min) as usize);
    let mut rgb = vec![0u8; width * height * 3];

    let cz = z.div_euclid(SIZE) * SIZE;
    for cx in 0..clusters_x {
        for cy in (y_min / SIZE)..(y_max / SIZE) {
            let origin = I64Vec3::new(center_x + (cx - clusters_x / 2) * SIZE, cy * SIZE, cz);
            let cluster = generate(&world, origin);
            for x in 0..SIZE {
                for y in 0..SIZE {
                    let data = cluster.get(&ClusterBlockPos::new(x as usize, y as usize, (z - cz) as usize));
                    let color = if data.block_id() == reg.block_empty.block_id {
                        if data.liquid_state().is_empty() {
                            let l = data.sky_light_state().components().x as f32 / 31.0;
                            [
                                (40.0 + 130.0 * l) as u8,
                                (40.0 + 170.0 * l) as u8,
                                (50.0 + 200.0 * l) as u8,
                            ]
                        } else {
                            [30, 80, 170]
                        }
                    } else {
                        colors
                            .iter()
                            .find(|(b, _)| b.block_id == data.block_id())
                            .map_or([255, 0, 255], |(_, c)| *c)
                    };
                    let (px, py) = ((cx * SIZE + x) as usize, (y_max - 1 - (origin.y + y)) as usize);
                    rgb[(py * width + px) * 3..(py * width + px) * 3 + 3].copy_from_slice(&color);
                }
            }
        }
    }
    common::image::save_buffer(
        &path,
        &rgb,
        width as u32,
        height as u32,
        common::image::ColorType::Rgb8,
    )
    .unwrap();
}

/// Prints generation timings: `cargo test -p base --release -- --ignored --nocapture bench_generation`
#[test]
#[ignore]
fn bench_generation() {
    let reg = MainRegistry::init();
    let world = WorldGen::new(reg.registry(), presets::overworld(reg.registry()), 1);
    let columns = 8;
    let layers = -4..8;
    let run = |cy: i64| {
        let t0 = std::time::Instant::now();
        for cx in 0..columns {
            for cz in 0..columns {
                generate(&world, I64Vec3::new(cx * SIZE, cy * SIZE, cz * SIZE));
            }
        }
        t0.elapsed().as_secs_f64() * 1000.0 / (columns * columns) as f64
    };

    let cold = layers.clone().map(&run).sum::<f64>() / layers.clone().count() as f64;
    let per_layer: Vec<f64> = layers.clone().map(&run).collect();
    let warm = per_layer.iter().sum::<f64>() / per_layer.len() as f64;
    for (cy, ms) in layers.clone().zip(&per_layer) {
        println!("  y {:>4}..{:<4} {ms:.2} ms", cy * SIZE, (cy + 1) * SIZE);
    }
    println!(
        "per cluster: {cold:.2} ms (cold columns), {warm:.2} ms (cached columns); cache {} KiB",
        world.cache_size_kb()
    );
}
