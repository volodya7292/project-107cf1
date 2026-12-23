//! Software rendering of generated terrain with the game's own cluster meshes, shaded like
//! `cluster.glsl` (without waves, wind, shadows and post-processing). Shows changes to worldgen
//! and meshing without starting the game:
//!
//! `cargo test -p project-107cf1 --release -- --ignored render_scene_preview`
//!
//! Settings come from the `preview` section of `dev_config.yaml` in the app data directory:
//!
//! ```yaml
//! preview:
//!   output: out.png          # default scene_preview.png
//!   camera: { position: [x, y, z], yaw: 0, pitch: -20 }
//!   # find_biome: <biome>    # instead of camera: look across a river bank in that biome
//!   # bank_height: 25        # min bank height above sea for find_biome
//!   # seed: 1
//!   # radius: 7              # clusters loaded around the camera
//! ```
//!
//! Positions are worldgen block coordinates; yaw and pitch are in degrees (yaw 0 looks along -Z,
//! 90 along +X; negative pitch looks down).

use crate::client::overworld::raw_cluster_mesher::cluster_vertices;
use crate::default_resource_mapping::DefaultResourceMapping;
use crate::dev_config::DevConfig;
use crate::rendering::texture_material::Opacity;
use crate::rendering::textured_block_model::VertexAo;
use crate::resource_mapping::{ResourceMapping, TextureSource};
use base::main_registry::MainRegistry;
use base::overworld::accessor::ClusterNeighbourhoodAccessor;
use base::overworld::cluster_part_set::ClusterPartSet;
use base::overworld::plant_shape::MAX_PLANT_HEIGHT;
use base::overworld::position::ClusterPos;
use base::overworld::raw_cluster::RawCluster;
use base::overworld::worldgen::{WorldGen, presets};
use base::overworld::{ClusterState, LoadedClusters, OverworldCluster, TrackingCluster};
use common::glm::{I64Vec3, Vec3};
use common::rayon::prelude::*;
use common::resource_file::{BufferedResourceReader, ResourceFile};
use engine::module::main_renderer::MatComponent;
use engine::module::main_renderer::sky::SkyLighting;
use engine::utils::srgb;
use std::collections::HashMap;
use std::sync::Arc;

const SIZE: i64 = RawCluster::SIZE as i64;
const WIDTH: usize = 1280;
const HEIGHT: usize = 720;
/// Samples per pixel along each axis.
const SUPERSAMPLE: usize = 2;
const NEAR: f32 = 0.05;
const FOG_COLOR: [f32; 3] = [0.42, 0.54, 0.70];

struct Camera {
    /// Block the camera is in; all geometry is placed relative to it.
    origin: I64Vec3,
    /// Position inside `origin`.
    offset: Vec3,
    right: Vec3,
    up: Vec3,
    forward: Vec3,
    focal: f32,
}

impl Camera {
    fn new(pos: [f32; 3], yaw: f32, pitch: f32, fov: f32, height: usize) -> Self {
        let origin = I64Vec3::new(
            pos[0].floor() as i64,
            pos[1].floor() as i64,
            pos[2].floor() as i64,
        );
        let (yaw, pitch) = (yaw.to_radians(), pitch.to_radians());
        let forward = Vec3::new(yaw.sin() * pitch.cos(), pitch.sin(), -yaw.cos() * pitch.cos());
        let right = Vec3::new(yaw.cos(), 0.0, yaw.sin());
        let up = right.cross(&forward);
        Self {
            origin,
            offset: Vec3::new(pos[0].fract(), pos[1].fract(), pos[2].fract()).map(|v| v.rem_euclid(1.0)),
            right,
            up,
            forward,
            focal: height as f32 * 0.5 / (fov.to_radians() * 0.5).tan(),
        }
    }

    fn to_view(&self, p: Vec3) -> Vec3 {
        let p = p - self.offset;
        Vec3::new(p.dot(&self.right), p.dot(&self.up), p.dot(&self.forward))
    }
}

/// Attributes interpolated over a triangle: uv, ao, light, sky light, view-relative position.
type Attrs = [f32; 12];

struct Triangle {
    view: [Vec3; 3],
    attrs: [Attrs; 3],
    /// Of the light that falls on it.
    normal: Vec3,
    /// Of the plane it lies in.
    plane: Vec3,
    material: u32,
    overlay: bool,
}

struct Textures {
    /// Linear RGBA per generated texture.
    images: HashMap<u16, (usize, Vec<[f32; 4]>)>,
}

impl Textures {
    fn new(map: &ResourceMapping) -> Self {
        let images = map
            .textures()
            .iter()
            .enumerate()
            .filter_map(|(id, (_, source))| match source {
                TextureSource::Generated { size, rgba, .. } => {
                    let pixels = rgba
                        .chunks_exact(4)
                        .map(|p| {
                            [
                                srgb::decode(p[0]),
                                srgb::decode(p[1]),
                                srgb::decode(p[2]),
                                p[3] as f32 / 255.0,
                            ]
                        })
                        .collect();
                    Some((id as u16, (*size as usize, pixels)))
                }
                TextureSource::Resource(_) => None,
            })
            .collect();
        Self { images }
    }

    fn sample(&self, map: &ResourceMapping, material: u32, u: f32, v: f32) -> [f32; 4] {
        match map.get_material(material as u16).map(|m| m.diffuse()) {
            Some(MatComponent::Color(color)) => color.to_raw_linear().into(),
            Some(MatComponent::Texture(id)) => match self.images.get(&id) {
                Some((size, pixels)) => {
                    let x = ((u.rem_euclid(1.0) * *size as f32) as usize).min(size - 1);
                    let y = ((v.rem_euclid(1.0) * *size as f32) as usize).min(size - 1);
                    pixels[y * size + x]
                }
                // Textures from resource files are not decoded here
                None => [0.5, 0.5, 0.5, 1.0],
            },
            None => [1.0, 0.0, 1.0, 1.0],
        }
    }
}

struct Target {
    width: usize,
    height: usize,
    /// Pixels per unit of view-space slope.
    focal: f32,
    color: Vec<[f32; 3]>,
    depth: Vec<f32>,
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn sky_color(dir: Vec3) -> [f32; 3] {
    let y = dir.normalize().y;
    if y >= 0.0 {
        let t = (y * 2.0).clamp(0.0, 1.0);
        [
            lerp(FOG_COLOR[0], 0.22, t),
            lerp(FOG_COLOR[1], 0.38, t),
            lerp(FOG_COLOR[2], 0.62, t),
        ]
    } else {
        let t = (-y * 1.6).clamp(0.0, 1.0);
        let t = t * t * (3.0 - 2.0 * t);
        [
            lerp(FOG_COLOR[0], 0.26, t),
            lerp(FOG_COLOR[1], 0.35, t),
            lerp(FOG_COLOR[2], 0.48, t),
        ]
    }
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// `cluster.glsl` without waves, emission and shadows.
fn shade(albedo: [f32; 4], normal: Vec3, is_leaf: bool, a: &Attrs, light: &SkyLighting) -> [f32; 3] {
    let facing = normal.dot(&light.light_dir);
    let lambert = if is_leaf {
        // `leafLight` in `cluster.glsl`
        ((facing + 0.45).max(0.0) / 1.45).powf(1.25)
    } else {
        facing.max(0.0)
    };
    let ao = lerp(0.45, 1.0, a[2].clamp(1e-4, 1.0).powf(1.2));
    let sky_level = a[6] * 0.2126 + a[7] * 0.7152 + a[8] * 0.0722;
    let direct = lambert * smoothstep(0.02, 0.2, sky_level) * lerp(1.0, ao, 0.4);
    let sky_facing = if normal.y >= 0.0 {
        lerp(0.8, 1.0, normal.y)
    } else {
        lerp(0.8, 0.55, -normal.y)
    };
    let block_tint = [1.08, 0.92, 0.72];
    let cave = [0.035, 0.04, 0.05];
    let hemi = normal.y * 0.5 + 0.5;
    let mut out = [0.0; 3];
    for c in 0..3 {
        let sky = light.light_color[c] * direct + light.ambient_color[c] * a[6 + c] * sky_facing * ao;
        let total = sky.max(cave[c] * lerp(0.85, 1.0, hemi)) + a[3 + c] * block_tint[c] * ao;
        out[c] = albedo[c] * total;
    }
    out
}

fn rasterize(
    tri: &Triangle,
    translucent: bool,
    map: &ResourceMapping,
    textures: &Textures,
    light: &SkyLighting,
    target: &mut Target,
) {
    // Clip against the near plane
    let mut poly: Vec<(Vec3, Attrs)> = Vec::with_capacity(4);
    for i in 0..3 {
        let (a, b) = (
            (tri.view[i], tri.attrs[i]),
            (tri.view[(i + 1) % 3], tri.attrs[(i + 1) % 3]),
        );
        if a.0.z >= NEAR {
            poly.push(a);
        }
        if (a.0.z >= NEAR) != (b.0.z >= NEAR) {
            let t = (NEAR - a.0.z) / (b.0.z - a.0.z);
            let mut attrs = [0.0; 12];
            for k in 0..12 {
                attrs[k] = lerp(a.1[k], b.1[k], t);
            }
            poly.push((a.0 + (b.0 - a.0) * t, attrs));
        }
    }
    if poly.len() < 3 {
        return;
    }

    let (w, h) = (target.width as f32, target.height as f32);
    let focal = target.focal;
    let project = |p: Vec3| {
        (
            w * 0.5 + p.x / p.z * focal,
            h * 0.5 - p.y / p.z * focal,
            1.0 / p.z,
        )
    };

    for k in 1..poly.len() - 1 {
        let verts = [poly[0], poly[k], poly[k + 1]];
        let s = verts.map(|(p, _)| project(p));
        let area = (s[1].0 - s[0].0) * (s[2].1 - s[0].1) - (s[2].0 - s[0].0) * (s[1].1 - s[0].1);
        if area.abs() < 1e-9 {
            continue;
        }
        let min_x = s.iter().map(|v| v.0).fold(f32::MAX, f32::min).floor().max(0.0) as usize;
        let max_x =
            (s.iter().map(|v| v.0).fold(f32::MIN, f32::max).ceil() as isize).min(target.width as isize - 1);
        let min_y = s.iter().map(|v| v.1).fold(f32::MAX, f32::min).floor().max(0.0) as usize;
        let max_y =
            (s.iter().map(|v| v.1).fold(f32::MIN, f32::max).ceil() as isize).min(target.height as isize - 1);
        if max_x < 0 || max_y < 0 {
            continue;
        }

        for py in min_y..=max_y as usize {
            for px in min_x..=max_x as usize {
                let (x, y) = (px as f32 + 0.5, py as f32 + 0.5);
                let edge = |a: (f32, f32, f32), b: (f32, f32, f32)| {
                    (b.0 - a.0) * (y - a.1) - (x - a.0) * (b.1 - a.1)
                };
                let bary = [
                    edge(s[1], s[2]) / area,
                    edge(s[2], s[0]) / area,
                    edge(s[0], s[1]) / area,
                ];
                if bary.iter().any(|b| *b < 0.0) {
                    continue;
                }
                let inv_z = bary[0] * s[0].2 + bary[1] * s[1].2 + bary[2] * s[2].2;
                let z = 1.0 / inv_z;
                let idx = py * target.width + px;
                // Overlays lie in the plane of what they cover, the last one shows
                let hidden = if tri.overlay {
                    z * (1.0 - 1e-4) > target.depth[idx]
                } else {
                    z >= target.depth[idx]
                };
                if hidden {
                    continue;
                }
                let mut a = [0.0; 12];
                for (i, (_, attrs)) in verts.iter().enumerate() {
                    let weight = bary[i] * s[i].2 * z;
                    for k in 0..12 {
                        a[k] += attrs[k] * weight;
                    }
                }

                let albedo = textures.sample(map, tri.material, a[0], a[1]);
                let material = map.get_material(tri.material as u16);
                if material.is_some_and(|m| m.opacity() == Opacity::Cutout) && albedo[3] < 0.5 {
                    continue;
                }
                let rel = Vec3::new(a[9], a[10], a[11]);
                let dist = rel.magnitude();
                let is_thin = material.is_some_and(|m| m.is_thin());
                let is_rooted = material.is_some_and(|m| m.is_rooted());
                // `isEdgeOn` in `cluster.glsl`
                if is_rooted && rel.dot(&tri.plane).abs() < 0.14 * dist {
                    continue;
                }
                if dist >= 230.0 {
                    continue;
                }
                let fog = {
                    let t = ((dist - 85.0) / (230.0 - 85.0)).clamp(0.0, 1.0);
                    t * t * (3.0 - 2.0 * t)
                };
                if is_rooted {
                    // `rootOcclusion` in `cluster.glsl`
                    a[2] = lerp(0.48, 1.0, smoothstep(0.0, 0.6, a[2] * MAX_PLANT_HEIGHT));
                }
                let lit = shade(albedo, tri.normal, is_thin && !is_rooted, &a, light);
                let bg = sky_color(rel);
                let rgb = std::array::from_fn(|c| lerp(lit[c], bg[c], fog));
                let dst = &mut target.color[idx];
                if translucent {
                    let vis_alpha = albedo[3] * (1.0 - fog);
                    for c in 0..3 {
                        dst[c] = lerp(dst[c], lit[c], vis_alpha);
                    }
                } else {
                    *dst = rgb;
                    target.depth[idx] = z;
                }
            }
        }
    }
}

/// Triangles of `vertices`; `two_sided` quads other than those of plants and leaves are lit on the side
/// facing the camera, like `cluster.glsl` does for them.
fn triangles(
    vertices: &[crate::rendering::textured_block_model::PackedVertex],
    two_sided: bool,
    origin: Vec3,
    camera: &Camera,
    map: &ResourceMapping,
) -> Vec<Triangle> {
    let decode = |raw: u16| [(raw >> 10) & 0x1f, (raw >> 5) & 0x1f, raw & 0x1f].map(|v| v as f32 / 32.0);
    let mut out = Vec::with_capacity(vertices.len() / 2);
    for quad in vertices.chunks_exact(4) {
        let v = [
            quad[0].unpack(),
            quad[1].unpack(),
            quad[2].unpack(),
            quad[3].unpack(),
        ];
        let view = v.map(|v| camera.to_view(v.position + origin));
        if view.iter().all(|p| p.z < NEAR) {
            continue;
        }
        let attrs: [Attrs; 4] = std::array::from_fn(|i| {
            let (light, sky) = (decode(v[i].lighting), decode(v[i].sky_lighting));
            let rel = v[i].position + origin - camera.offset;
            [
                v[i].tex_uv.x,
                v[i].tex_uv.y,
                match v[i].ao {
                    VertexAo::Height(height) => height,
                    ao => ao.own(),
                } as f32
                    / 255.0,
                light[0],
                light[1],
                light[2],
                sky[0],
                sky[1],
                sky[2],
                rel.x,
                rel.y,
                rel.z,
            ]
        });
        let faces_away = v[0].normal.dot(&(v[0].position + origin - camera.offset)) > 0.0;
        let is_thin = map
            .get_material(v[0].material_id as u16)
            .is_some_and(|m| m.is_thin());
        let normal = if two_sided && faces_away && !is_thin {
            -v[0].normal
        } else {
            v[0].normal
        };
        // Same split as the index buffer: 0 2 1 and 2 3 1
        for ids in [[0, 2, 1], [2, 3, 1]] {
            out.push(Triangle {
                view: ids.map(|i| view[i]),
                attrs: ids.map(|i| attrs[i]),
                normal,
                plane: common::utils::calc_triangle_normal(&v[0].position, &v[1].position, &v[2].position),
                material: v[0].material_id,
                overlay: v[0].overlay,
            });
        }
    }
    out
}

/// Puts the camera above a river bank of `biome`: searches outwards from the origin for a river
/// bed with ground at least `bank` blocks above the sea beside it.
fn find_river(world: &WorldGen, biome: &str, bank_height: i64) -> ([f32; 3], f32, f32) {
    let sea = world.settings().sea_level;
    for ring in 1..400i64 {
        for i in 0..ring * 8 {
            let side = i / (ring * 2);
            let t = i % (ring * 2) - ring;
            let (gx, gz) = match side {
                0 => (t, -ring),
                1 => (ring, t),
                2 => (-t, ring),
                _ => (-ring, -t),
            };
            let (x, z) = (gx * 16, gz * 16);
            if world.biome_name(world.biome_at(x, z).dominant()) != biome || world.surface_at(x, z) > sea - 2
            {
                continue;
            }
            // High ground on one side, then look back across the river
            for (dx, dz) in [(1i64, 0i64), (-1, 0), (0, 1), (0, -1)] {
                let (bx, bz) = (x + dx * 40, z + dz * 40);
                let bank = world.surface_at(bx, bz);
                let lake = (1..6).all(|k| world.surface_at(x + dz * k * 8, z + dx * k * 8) < sea);
                if bank > sea + bank_height && !lake {
                    let yaw = (-dx as f32).atan2(dz as f32).to_degrees();
                    return ([bx as f32 + 0.5, bank as f32 + 14.0, bz as f32 + 0.5], yaw, -28.0);
                }
            }
        }
    }
    panic!("no river bank found in {biome}");
}

/// Materials and models of all blocks, as the game loads them.
pub(crate) fn load_resource_mapping(main_reg: &MainRegistry) -> Arc<DefaultResourceMapping> {
    // build.rs writes the resources file into the profile directory, which holds OUT_DIR
    let profile_dir = std::path::Path::new(env!("OUT_DIR"))
        .ancestors()
        .find(|p| p.file_name().is_some_and(|name| name == "build"))
        .and_then(|p| p.parent())
        .unwrap();
    let resources =
        BufferedResourceReader::new(ResourceFile::open_direct(profile_dir.join("resources")).unwrap());
    DefaultResourceMapping::init(main_reg, &resources)
}

#[test]
#[ignore]
fn render_scene_preview() {
    let config = DevConfig::try_load().unwrap().preview;
    let path = &config.output;

    let main_reg = MainRegistry::init();
    let registry = main_reg.registry().clone();
    let world = WorldGen::new(&registry, presets::overworld(&registry), config.seed);
    let radius = config.radius;

    let (pos, yaw, pitch) = match (&config.find_biome, &config.camera) {
        (Some(biome), _) => find_river(&world, biome, config.bank_height),
        (None, Some(cam)) => (cam.position, cam.yaw, cam.pitch),
        (None, None) => panic!(
            "set preview.camera or preview.find_biome in {}",
            DevConfig::path().display()
        ),
    };
    println!(
        "camera: {{ position: [{}, {}, {}], yaw: {yaw}, pitch: {pitch} }}",
        pos[0], pos[1], pos[2]
    );
    let (width, height) = (WIDTH * SUPERSAMPLE, HEIGHT * SUPERSAMPLE);
    let camera = Camera::new(pos, yaw, pitch, 70.0, height);

    let res_map = load_resource_mapping(&main_reg);
    let map = res_map.storage();
    let textures = Textures::new(map);

    // Clusters around the camera; the outer ring only provides neighbours for meshing
    let center = camera.origin.map(|v| v.div_euclid(SIZE));
    let surface_top = (-radius..=radius)
        .flat_map(|x| (-radius..=radius).map(move |z| (x, z)))
        .map(|(x, z)| world.surface_at((center.x + x) * SIZE, (center.z + z) * SIZE))
        .max()
        .unwrap();
    let ys =
        (world.settings().sea_level - 2 * SIZE).div_euclid(SIZE)..=(surface_top + 40).div_euclid(SIZE) + 1;
    let mut positions = Vec::new();
    for x in -radius - 1..=radius + 1 {
        for z in -radius - 1..=radius + 1 {
            for y in ys.clone() {
                positions.push(I64Vec3::new(center.x + x, y, center.z + z) * SIZE);
            }
        }
    }
    let generated: Vec<(I64Vec3, RawCluster)> = positions
        .par_iter()
        .map(|origin| {
            let mut raw = RawCluster::new();
            world.generate_cluster(*origin, &mut raw);
            (*origin, raw)
        })
        .collect();
    let loaded = LoadedClusters::default();
    for (origin, raw) in generated {
        let cluster = OverworldCluster::new();
        *cluster.cluster.write() = ClusterState::Ready(TrackingCluster::new(raw, ClusterPartSet::NONE));
        loaded.write().insert(ClusterPos::new(origin), cluster);
    }

    let inner: Vec<I64Vec3> = positions
        .into_iter()
        .filter(|p| {
            let c = p.map(|v| v / SIZE) - center;
            c.x.abs() <= radius && c.z.abs() <= radius && c.y > *ys.start() && c.y < *ys.end()
        })
        .collect();
    let meshes: Vec<(Vec<Triangle>, Vec<Triangle>)> = inner
        .par_iter()
        .map(|origin| {
            let accessor =
                ClusterNeighbourhoodAccessor::new(registry.clone(), &loaded, ClusterPos::new(*origin));
            let vertices = cluster_vertices(&accessor, map);
            let rel = (origin - camera.origin).map(|v| v as f32);
            (
                triangles(&vertices.opaque, false, rel, &camera, map)
                    .into_iter()
                    .chain(triangles(&vertices.cutout, true, rel, &camera, map))
                    .collect(),
                triangles(&vertices.translucent, false, rel, &camera, map),
            )
        })
        .collect();

    // Late morning
    let light = SkyLighting::new(crate::game::day_cycle::sun_direction(0.4));

    // Sky: horizon color fading to a deeper blue upwards
    let mut target = Target {
        width,
        height,
        focal: camera.focal,
        color: vec![[0.0; 3]; width * height],
        depth: vec![f32::MAX; width * height],
    };
    for py in 0..height {
        for px in 0..width {
            let dir = camera.forward * camera.focal + camera.right * (px as f32 - width as f32 * 0.5)
                - camera.up * (py as f32 - height as f32 * 0.5);
            target.color[py * width + px] = sky_color(dir);
        }
    }
    for (solid, _) in &meshes {
        for tri in solid {
            rasterize(tri, false, map, &textures, &light, &mut target);
        }
    }
    for (_, translucent) in &meshes {
        for tri in translucent {
            rasterize(tri, true, map, &textures, &light, &mut target);
        }
    }

    let mut rgb = vec![0u8; WIDTH * HEIGHT * 3];
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let mut sum = [0.0f32; 3];
            for sy in 0..SUPERSAMPLE {
                for sx in 0..SUPERSAMPLE {
                    let c = target.color[(y * SUPERSAMPLE + sy) * width + x * SUPERSAMPLE + sx];
                    for k in 0..3 {
                        sum[k] += c[k];
                    }
                }
            }
            for k in 0..3 {
                let linear = sum[k] / (SUPERSAMPLE * SUPERSAMPLE) as f32;
                rgb[(y * WIDTH + x) * 3 + k] = srgb::encode(linear);
            }
        }
    }
    common::image::save_buffer(
        path,
        &rgb,
        WIDTH as u32,
        HEIGHT as u32,
        common::image::ColorType::Rgb8,
    )
    .unwrap();
}
