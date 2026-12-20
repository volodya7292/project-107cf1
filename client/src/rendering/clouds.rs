//! The table of cumulus clouds around the camera for `post_clouds.frag`. The clouds are those of
//! `clouds.glsl` (`cumulusOfCell`, `cumulusPuffs`), which shadows the terrain with them: both
//! must lay them out the same way. The sky shader only looks them up, which is much less work
//! per pixel than laying them out.

use common::glm::DVec2;

use super::shader_constants as header;

const LAYERS: usize = 2;
const SIZES: [usize; LAYERS] = [
    header::CLOUD_TABLE_SIZE_0 as usize,
    header::CLOUD_TABLE_SIZE_1 as usize,
];
const FIRSTS: [i64; LAYERS] = [
    header::CLOUD_TABLE_FIRST_0 as i64,
    header::CLOUD_TABLE_FIRST_1 as i64,
];
const CELLS: usize = SIZES[0] * SIZES[0] + SIZES[1] * SIZES[1];
const MAX_CLOUDS: usize = header::CLOUD_TABLE_CLOUDS as usize;
const SPHERES: usize = header::CLOUD_TABLE_SPHERES as usize;
const SECTORS: usize = header::CLOUD_TABLE_SECTORS as usize;
/// The camera of the frame may be this far from the position the table is filled for, in blocks:
/// it is above the player's feet, and both move on until the frame is drawn.
const CAMERA_MARGIN: f32 = 8.0;

/// `CLOUD_PERIOD` of the engine shaders.
const PERIOD: i64 = shader_ids::CLOUD_PERIOD as i64;
/// `CUMULUS_CELLS` of `clouds.glsl`.
const CELL_SIZES: [i64; LAYERS] = [2048, 512];
/// `CUMULUS_BILLOW_REACH` of `post_clouds.frag`.
const BILLOW_REACH: f32 = 0.14;
/// Cell size of the noise of `cloudFields`.
const FIELD_SIZE: i64 = 4096;
/// `CUMULUS_LOW_FIELDS` of `clouds.glsl`.
const LOW_FIELDS: f32 = 0.3;
/// Distance up to which the clouds of each layer are drawn, in blocks.
const MAX_DISTS: [f64; LAYERS] = [
    header::CUMULUS_MAX_DIST_0 as f64,
    header::CUMULUS_MAX_DIST_1 as f64,
];
/// The frame's size divided by this is the size the clouds are drawn at.
pub const RESOLUTION_DIVISOR: u32 = header::CLOUD_RESOLUTION_DIVISOR;

/// A cloud in the table. Positions are relative to the table's origin, heights to the cloud base.
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct CloudEntry {
    /// `.w`: radius of the cloud.
    box_min: [f32; 4],
    box_max: [f32; 4],
    /// Origin of the cloud's billows.
    billow_origin: [f32; 4],
    /// Center and radius.
    spheres: [[f32; 4]; SPHERES],
}

/// The `CloudTableBlock` of `post_clouds.frag`.
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct CloudUniforms {
    /// `.xy`: X and Z of the table's origin in the wind-moved space of the clouds.
    origin: [i32; 4],
    /// For each layer and each sector of directions around the camera (`cloudSector` of the
    /// shader), where its clouds are: `.xy`: least and greatest height per horizontal distance,
    /// `.zw`: least and greatest horizontal distance. Elsewhere, the shader does not look for clouds.
    sectors: [[f32; 4]; LAYERS * SECTORS],
    /// For each cell of the layers, row by row along X: index of its cloud + 1, or 0.
    cells: [u32; CELLS],
    clouds: [CloudEntry; MAX_CLOUDS],
}

impl Default for CloudUniforms {
    fn default() -> Self {
        bytemuck::Zeroable::zeroed()
    }
}

impl CloudUniforms {
    /// Fills the table with the clouds around `position` (X and Z in the wind-moved space of the
    /// clouds: the camera's position plus the wind offset) for the weather's `cover` and `darkness`.
    /// `height`: the camera's height above the cloud base.
    pub fn fill(&mut self, position: DVec2, height: f32, cover: f32, darkness: f32) {
        let origin_cell = position.map(|v| (v / CELL_SIZES[0] as f64).floor() as i64);
        let origin = origin_cell * CELL_SIZES[0];
        self.origin = [
            origin.x.rem_euclid(PERIOD) as i32,
            origin.y.rem_euclid(PERIOD) as i32,
            0,
            0,
        ];
        self.cells.fill(0);

        // (distance to the camera, index in `cells`, cloud)
        let mut found = Vec::with_capacity(MAX_CLOUDS);
        let mut cells_start = 0;
        for layer in 0..LAYERS {
            let (size, first, cell_size) = (SIZES[layer], FIRSTS[layer], CELL_SIZES[layer]);
            let period = PERIOD / cell_size;
            for z in 0..size {
                for x in 0..size {
                    // Relative to the origin, and in the world
                    let local = [first + x as i64, first + z as i64];
                    let cell = [
                        (origin.x / cell_size + local[0]).rem_euclid(period) as i32,
                        (origin.y / cell_size + local[1]).rem_euclid(period) as i32,
                    ];
                    let corner = [(local[0] * cell_size) as f32, (local[1] * cell_size) as f32];
                    let Some(cloud) = cumulus_of_cell(layer, cell, corner, cover, darkness) else {
                        continue;
                    };
                    let center = DVec2::new(
                        (cloud.box_min[0] + cloud.box_max[0]) as f64 * 0.5,
                        (cloud.box_min[2] + cloud.box_max[2]) as f64 * 0.5,
                    );
                    let distance = (center + origin.map(|v| v as f64) - position).norm();
                    // Too far to be drawn, all of it
                    let reach =
                        (cloud.box_max[0] - cloud.box_min[0]).hypot(cloud.box_max[2] - cloud.box_min[2]);
                    if distance - 0.5 * reach as f64 > MAX_DISTS[layer] {
                        continue;
                    }
                    found.push((distance, cells_start + z * size + x, layer, cloud));
                }
            }
            cells_start += size * size;
        }

        found.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        self.sectors.fill(NO_CLOUDS);
        let camera = [
            (position.x - origin.x as f64) as f32,
            height,
            (position.y - origin.y as f64) as f32,
        ];
        for (i, (_, cell, layer, cloud)) in found.into_iter().take(MAX_CLOUDS).enumerate() {
            self.cells[cell] = i as u32 + 1;
            self.clouds[i] = cloud;
            mark_sectors(&mut self.sectors[layer * SECTORS..][..SECTORS], &cloud, camera);
        }
    }
}

/// A sector without clouds: no direction is within its heights.
const NO_CLOUDS: [f32; 4] = [1e30, -1e30, 1e30, 0.0];

/// `cloudSector` of `post_sky.frag` before it is rounded down: the direction `(x, z)` as a number
/// that grows around the circle, from 0 to `SECTORS`.
fn sector_of(x: f32, z: f32) -> f32 {
    let u = x / (x.abs() + z.abs()).max(1e-9);
    (if z >= 0.0 { 1.0 - u } else { 3.0 + u }) * (SECTORS as f32 / 4.0)
}

/// Adds the box of `cloud`, seen from `camera`, to the `sectors` of its layer.
fn mark_sectors(sectors: &mut [[f32; 4]], cloud: &CloudEntry, camera: [f32; 3]) {
    let min = [
        cloud.box_min[0] - camera[0] - CAMERA_MARGIN,
        cloud.box_min[2] - camera[2] - CAMERA_MARGIN,
    ];
    let max = [
        cloud.box_max[0] - camera[0] + CAMERA_MARGIN,
        cloud.box_max[2] - camera[2] + CAMERA_MARGIN,
    ];
    let low = cloud.box_min[1] - camera[1] - CAMERA_MARGIN;
    let high = cloud.box_max[1] - camera[1] + CAMERA_MARGIN;
    let corners = [
        [min[0], min[1]],
        [max[0], min[1]],
        [min[0], max[1]],
        [max[0], max[1]],
    ];
    let far = corners.iter().map(|c| c[0].hypot(c[1])).fold(0.0, f32::max);

    let mut add = |sector: usize, entry: [f32; 4]| {
        let s = &mut sectors[sector % SECTORS];
        *s = [
            s[0].min(entry[0]),
            s[1].max(entry[1]),
            s[2].min(entry[2]),
            s[3].max(entry[3]),
        ];
    };

    // The camera under, over or in the box: it is in all directions, at all heights
    if min[0] <= 0.0 && max[0] >= 0.0 && min[1] <= 0.0 && max[1] >= 0.0 {
        for sector in 0..SECTORS {
            add(sector, [-1e30, 1e30, 0.0, far]);
        }
        return;
    }

    // Beside the camera, the box is in the arc between its corners, which is less than half the circle
    let near = [0.0f32.clamp(min[0], max[0]), 0.0f32.clamp(min[1], max[1])];
    let near = near[0].hypot(near[1]).max(1.0);
    let center = sector_of(min[0] + max[0], min[1] + max[1]);
    let (mut first, mut last) = (0.0f32, 0.0f32);
    for corner in corners {
        let offset = (sector_of(corner[0], corner[1]) - center + 1.5 * SECTORS as f32) % SECTORS as f32
            - 0.5 * SECTORS as f32;
        first = first.min(offset);
        last = last.max(offset);
    }
    let entry = [
        (low / near).min(low / far),
        (high / near).max(high / far),
        near,
        far,
    ];
    // A sector more on both sides: the shader may round a direction at a border to the other side
    let first = (center + first).floor() as i64 - 1;
    let last = (center + last).floor() as i64 + 1;
    for sector in first..=last {
        add(sector.rem_euclid(SECTORS as i64) as usize, entry);
    }
}

fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// `cloudHash` of `clouds.glsl`.
fn cloud_hash(cell: [i32; 2], period: i32) -> f32 {
    let x = (cell[0] & (period - 1)) as u32;
    let y = (cell[1] & (period - 1)) as u32;
    let mut h = x.wrapping_mul(0x8da6_b343) ^ y.wrapping_mul(0xd816_3841);
    h ^= h >> 13;
    h = h.wrapping_mul(0x5bd1_e995);
    h ^= h >> 15;
    (h & 0xffff) as f32 / 65535.0
}

/// `cloudNoise` of `clouds.glsl`.
fn cloud_noise(p: [f32; 2], period: i32) -> f32 {
    let i = [p[0].floor() as i32, p[1].floor() as i32];
    let f = [p[0] - p[0].floor(), p[1] - p[1].floor()];
    let u = f.map(|f| f * f * (3.0 - 2.0 * f));
    let a = cloud_hash(i, period);
    let b = cloud_hash([i[0] + 1, i[1]], period);
    let c = cloud_hash([i[0], i[1] + 1], period);
    let d = cloud_hash([i[0] + 1, i[1] + 1], period);
    mix(mix(a, b, u[0]), mix(c, d, u[0]), u[1])
}

/// `cloudFields` of `clouds.glsl`.
fn cloud_fields(xz: [f32; 2], cover: f32, wider: f32) -> f32 {
    let n = cloud_noise(xz.map(|v| v / FIELD_SIZE as f32), (PERIOD / FIELD_SIZE) as i32);
    let fields = (cover * 0.9 + 0.2 + wider).min(1.0);
    let threshold = 0.8 - 0.6 * fields;
    smoothstep(threshold - 0.08, threshold + 0.12, n)
}

/// `cloudHash4` of `clouds.glsl`.
fn cloud_hash4(mut v: [u32; 4]) -> [u32; 4] {
    fn stir(v: &mut [u32; 4]) {
        v[0] = v[0].wrapping_add(v[1].wrapping_mul(v[3]));
        v[1] = v[1].wrapping_add(v[2].wrapping_mul(v[0]));
        v[2] = v[2].wrapping_add(v[0].wrapping_mul(v[1]));
        v[3] = v[3].wrapping_add(v[1].wrapping_mul(v[2]));
    }
    v = v.map(|v| v.wrapping_mul(1_664_525).wrapping_add(1_013_904_223));
    stir(&mut v);
    v = v.map(|v| v ^ (v >> 16));
    stir(&mut v);
    v
}

/// `cloudRandom` of `clouds.glsl`.
fn cloud_random(seed: [u32; 2], salt: u32) -> [f32; 4] {
    cloud_hash4([seed[0], seed[1], salt, seed[0] ^ (seed[1] << 11)]).map(|v| (v >> 8) as f32 / 16_777_215.0)
}

/// `cumulusOfCell` and `cumulusPuffs` of `clouds.glsl` for the `cell` of `layer` whose corner is at
/// `corner` in the table.
fn cumulus_of_cell(
    layer: usize,
    cell: [i32; 2],
    corner: [f32; 2],
    cover: f32,
    darkness: f32,
) -> Option<CloudEntry> {
    let cell_size = CELL_SIZES[layer] as f32;
    let period = (PERIOD / CELL_SIZES[layer]) as i32;
    let seed = [cell[0] as u32, cell[1] as u32];
    let big = layer == 0;

    let shift = layer as i32 * 7919;
    let chance = cloud_hash([cell[0] + shift, cell[1] + shift], period);
    let max_chance = if big { 0.6 + 0.3 * cover } else { 0.85 };
    if chance >= max_chance {
        return None;
    }
    let field = cloud_fields(
        [
            (cell[0] as f32 + 0.5) * cell_size,
            (cell[1] as f32 + 0.5) * cell_size,
        ],
        cover,
        if big { 0.0 } else { LOW_FIELDS },
    );
    let grow = smoothstep(0.0, 0.15, field * max_chance - chance);
    if grow <= 0.0 {
        return None;
    }
    let r0 = cloud_random(seed, layer as u32 * 8);
    let r1 = cloud_random(seed, layer as u32 * 8 + 1);

    let mut radius = if big {
        mix(210.0, 380.0, r0[1])
    } else {
        mix(70.0, 160.0, r0[1])
    };
    radius *= mix(0.4, 1.0, grow) * mix(0.6, 1.0, field);
    let tower_range = if big {
        mix(0.7, 1.3, r1[1])
    } else {
        mix(0.2, 0.7, r1[1])
    };
    let t = ((1.0 + 0.4 * darkness) * tower_range).min(1.5);
    let stretch = mix(0.85, 1.3, r1[2]);
    // The clouds stay inside their cells: this is the most they reach to the sides
    let half_width = (0.75 + 0.6 * stretch) * radius;
    let jitter = (cell_size - 2.0 * half_width - 4.0).max(0.0);
    let center = [
        corner[0] + 0.5 * cell_size + (r0[2] - 0.5) * jitter,
        corner[1] + 0.5 * cell_size + (r0[3] - 0.5) * jitter,
    ];
    let b = (r1[0] - 0.5) * if big { 30.0 } else { 12.0 };
    let cloud_seed = (seed[0].wrapping_mul(period as u32).wrapping_add(seed[1]))
        .wrapping_mul(2)
        .wrapping_add(layer as u32);

    // The puffs
    let puff_seed = [cloud_seed, 0x5bd1];
    let r1 = cloud_random(puff_seed, 1);
    let r2 = cloud_random(puff_seed, 2);
    let r3 = cloud_random(puff_seed, 3);
    let r = radius;
    let angle = r1[1] * std::f32::consts::TAU;
    let ax = [angle.cos(), angle.sin()];
    let side = [-ax[1], ax[0]];
    let along = 0.6 * stretch;
    // `center + (ax * a + side * s) * R` at height `y * R` above the base
    let puff = |a: f32, s: f32, y: f32, size: f32| {
        [
            center[0] + (ax[0] * a + side[0] * s) * r,
            b + y * r,
            center[1] + (ax[1] * a + side[1] * s) * r,
            size * r,
        ]
    };
    let lean = [(r3[0] - 0.5) * 0.6, (r3[1] - 0.5) * 0.6];
    let turret = [
        if r3[2] < 0.5 { 0.5 } else { -0.5 } * stretch,
        (r3[3] - 0.5) * 0.5,
    ];
    let spheres = [
        puff(0.0, 0.0, 0.34, 0.58 * mix(0.9, 1.1, r1[2])),
        puff(along, 0.0, 0.24, 0.42 * mix(0.85, 1.15, r1[3])),
        puff(-along * 0.95, 0.0, 0.22, 0.40 * mix(0.85, 1.15, r2[0])),
        puff((r2[2] - 0.3) * 0.45, 0.45, 0.26, 0.38 * mix(0.85, 1.15, r2[1])),
        puff(-(r2[3] - 0.3) * 0.42, -0.42, 0.24, 0.36 * mix(0.85, 1.15, r2[2])),
        puff(lean[0] * 0.3, lean[1] * 0.3, 0.25 + 0.5 * t, 0.50),
        puff(lean[0] * 0.65, lean[1] * 0.65, 0.25 + 0.9 * t, 0.42),
        puff(lean[0], lean[1], 0.25 + 1.3 * t, 0.33),
        puff(turret[0], turret[1], 0.2 + 0.45 * t, 0.40),
        puff(turret[0] * 1.15, turret[1] * 1.15, 0.2 + 0.8 * t, 0.30),
    ];

    // The box around the spheres and their billows: the tighter, the fewer pixels look at the spheres
    let reach = BILLOW_REACH * r;
    let mut box_min = [f32::MAX, b, f32::MAX, r];
    let mut box_max = [f32::MIN, b, f32::MIN, 0.0];
    for s in spheres {
        for axis in 0..3 {
            box_max[axis] = box_max[axis].max(s[axis] + s[3] + reach);
            if axis != 1 {
                box_min[axis] = box_min[axis].min(s[axis] - s[3] - reach);
            }
        }
    }

    // The billows of each cloud are laid out differently
    let offset = [
        cloud_seed & 255,
        (cloud_seed >> 8) & 255,
        (cloud_seed >> 16) & 255,
    ]
    .map(|v| v as f32 * r);
    Some(CloudEntry {
        box_min,
        box_max,
        billow_origin: [center[0] - offset[0], b - offset[1], center[1] - offset[2], 0.0],
        spheres,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every sphere of every cloud lies in the heights and distances of the sectors it is seen in.
    #[test]
    fn sectors_cover_the_clouds() {
        let position = DVec2::new(-5_000.3, 77_123.9);
        for height in [-250.0, 10.0, 400.0] {
            let mut table = Box::new(CloudUniforms::default());
            table.fill(position, height, 0.6, 0.3);
            let origin = position.map(|v| (v / CELL_SIZES[0] as f64).floor() * CELL_SIZES[0] as f64);
            let camera = [
                (position.x - origin.x) as f32,
                height,
                (position.y - origin.y) as f32,
            ];

            let mut cells_start = 0;
            let mut checked = 0;
            for layer in 0..LAYERS {
                let cells = SIZES[layer] * SIZES[layer];
                for &index in &table.cells[cells_start..cells_start + cells] {
                    if index == 0 {
                        continue;
                    }
                    let cloud = table.clouds[index as usize - 1];
                    for s in cloud.spheres {
                        // Points around the sphere, above the flat base
                        for k in 0..26 {
                            let d = [
                                (k % 3) as f32 - 1.0,
                                (k / 3 % 3) as f32 - 1.0,
                                (k / 9) as f32 - 1.0,
                            ];
                            let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-6);
                            let mut p = [0, 1, 2].map(|a| s[a] + d[a] / len * s[3]);
                            p[1] = p[1].max(cloud.box_min[1]);
                            let p = [0, 1, 2].map(|a| p[a] - camera[a]);
                            let flat = p[0].hypot(p[2]);
                            let sector =
                                table.sectors[layer * SECTORS + sector_of(p[0], p[2]) as usize % SECTORS];
                            assert!(
                                p[1] >= sector[0] * flat && p[1] <= sector[1] * flat,
                                "height {p:?} {sector:?}"
                            );
                            assert!(
                                flat >= sector[2] - 1e-3 && flat <= sector[3] + 1e-3,
                                "distance {p:?} {sector:?}"
                            );
                            checked += 1;
                        }
                    }
                }
                cells_start += cells;
            }
            assert!(checked > 1000);
        }
    }

    #[test]
    fn clouds_lie_in_their_cells_and_boxes() {
        let mut table = Box::new(CloudUniforms::default());
        let position = DVec2::new(123_456.7, -98_765.4);
        table.fill(position, -200.0, 0.6, 0.0);

        let mut clouds = 0;
        let mut cells_start = 0;
        for layer in 0..LAYERS {
            let (size, cell_size) = (SIZES[layer], CELL_SIZES[layer] as f32);
            for (i, &index) in table.cells[cells_start..cells_start + size * size]
                .iter()
                .enumerate()
            {
                if index == 0 {
                    continue;
                }
                clouds += 1;
                let cloud = &table.clouds[index as usize - 1];
                let corner = [
                    (FIRSTS[layer] + (i % size) as i64) as f32 * cell_size,
                    (FIRSTS[layer] + (i / size) as i64) as f32 * cell_size,
                ];
                assert!(cloud.box_min[0] >= corner[0] && cloud.box_max[0] <= corner[0] + cell_size);
                assert!(cloud.box_min[2] >= corner[1] && cloud.box_max[2] <= corner[1] + cell_size);
                for s in cloud.spheres {
                    assert!(s[0] - s[3] >= cloud.box_min[0] && s[0] + s[3] <= cloud.box_max[0]);
                    assert!(s[2] - s[3] >= cloud.box_min[2] && s[2] + s[3] <= cloud.box_max[2]);
                    assert!(s[1] + s[3] <= cloud.box_max[1]);
                }
            }
            cells_start += size * size;
        }
        assert!(clouds > 20, "{clouds} clouds");

        // The same clouds a cell further: the table moves, the clouds stay
        let first = table.clouds[0];
        let mut moved = Box::new(CloudUniforms::default());
        moved.fill(position + DVec2::new(CELL_SIZES[0] as f64, 0.0), -200.0, 0.6, 0.0);
        assert!(moved.clouds.iter().any(|c| {
            (c.box_min[0] + CELL_SIZES[0] as f32 - first.box_min[0]).abs() < 0.01
                && c.box_min[2] == first.box_min[2]
        }));
    }
}
