//! Shapes drawn at given places of a texture, for sprites that consist of parts: several sprites
//! share one texture, each in an [`Area`] of its own.
//!
//! Tones count from 0 for the darkest color of a palette. Lengths and places are in pixels, y down.

use super::graph::{Field, Rng};
use std::f32::consts::{FRAC_PI_2, PI, TAU};

/// A rectangle of a texture.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Area {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl Area {
    pub const fn new(x: u32, y: u32, width: u32, height: u32) -> Self {
        Self { x, y, width, height }
    }

    /// The middle of the lower edge, where the root of a plant is.
    pub fn root(&self) -> (f32, f32) {
        (self.x as f32 + self.width as f32 * 0.5, self.bottom())
    }

    fn bottom(&self) -> f32 {
        (self.y + self.height) as f32
    }

    fn contains(&self, x: i64, y: i64) -> bool {
        (self.x as i64..(self.x + self.width) as i64).contains(&x)
            && (self.y as i64..(self.y + self.height) as i64).contains(&y)
    }
}

/// Grass blades that fan out from a common root and bend over, as a cushion: high in the middle
/// and lower at the sides. A darker layer stands behind a lighter one. Fills its area up to a
/// small margin.
#[derive(Copy, Clone, Debug)]
pub struct Fan {
    /// Blades of the layer behind; the one in front has one less.
    pub count: u32,
    pub height: f32,
    /// How far the tips of the outer blades are from the middle.
    pub reach: f32,
    /// Width of a blade; it gets one pixel narrower at its end, but not below 2.
    pub width: u32,
    /// Share of their height by which the outer blades hang down.
    pub droop: f32,
    /// By how much of `droop` also the blades in the middle hang down.
    pub droop_middle: f32,
    /// Width of the root as a share of the area.
    pub root: f32,
    /// Share by which the outer blades are shorter.
    pub taper: f32,
    /// Height of the bend of each blade as a share of its length. Blades bend outwards early if it
    /// is low.
    pub bend: f32,
    /// Share of the way outwards that a blade has gone at its bend.
    pub bend_out: f32,
}

#[derive(Clone, Debug)]
pub enum Shape {
    /// A curve from the first point to the last one that turns towards the one in between, as wide
    /// as `width.0` up to `narrow_from` (share of its length) and then as `width.1`. The tone runs
    /// from `tone.0` to `tone.1`; its left side is lighter by `lit`, its right side darker.
    Stroke {
        points: [(f32, f32); 3],
        width: (u32, u32),
        narrow_from: f32,
        tone: (f32, f32),
        lit: f32,
    },
    /// An ellipse, lighter towards the top left by up to `dome` tones.
    Disc {
        center: (f32, f32),
        radius: (f32, f32),
        tone: f32,
        dome: f32,
    },
    /// Rows of pixels around `center`: digits are tones, everything else stays open.
    Sprite {
        rows: &'static [&'static str],
        center: (f32, f32),
    },
    /// Blades of grass at the root of the area.
    Fan(Fan),
    /// A round cushion of `count` small leaves at the root of the area, lighter towards its top.
    Cushion { count: u32, height: f32, leaf: f32 },
    /// A round cushion of `count` blunt leaves that fills the area: a few lumps beside and in front
    /// of each other, each lighter towards its top.
    LeafCushion { count: u32 },
    /// A bough of a conifer that hangs from the middle of the upper edge: broad blunt fingers of
    /// needles to both sides of a rib, darker towards the tip.
    NeedleBough,
}

pub(super) fn draw(n: usize, shapes: &[(Area, Shape)], rng: &mut Rng) -> Field {
    let mut canvas = Canvas {
        field: Field::empty(n),
        n,
        area: Area::new(0, 0, n as u32, n as u32),
    };
    for (area, shape) in shapes {
        canvas.area = *area;
        canvas.shape(shape, rng);
    }
    canvas.field
}

struct Canvas {
    field: Field,
    n: usize,
    area: Area,
}

impl Canvas {
    fn put(&mut self, x: f32, y: f32, tone: f32) {
        let (x, y) = (x.floor() as i64, y.floor() as i64);
        if self.area.contains(x, y) {
            self.field.set_clipped(self.n, x, y, tone.round());
        }
    }

    fn shape(&mut self, shape: &Shape, rng: &mut Rng) {
        match shape {
            Shape::Stroke {
                points,
                width,
                narrow_from,
                tone,
                lit,
            } => self.stroke(*points, *width, *narrow_from, *tone, *lit),
            Shape::Disc {
                center,
                radius,
                tone,
                dome,
            } => self.disc(*center, *radius, *tone, *dome),
            Shape::Sprite { rows, center } => self.sprite(rows, *center),
            Shape::Fan(fan) => self.fan(fan, rng),
            Shape::Cushion { count, height, leaf } => self.cushion(*count, *height, *leaf, rng),
            Shape::LeafCushion { count } => self.leaf_cushion(*count, rng),
            Shape::NeedleBough => self.needle_bough(rng),
        }
    }

    fn stroke(
        &mut self,
        [a, b, c]: [(f32, f32); 3],
        width: (u32, u32),
        narrow_from: f32,
        tone: (f32, f32),
        lit: f32,
    ) {
        let distance = |p: (f32, f32), q: (f32, f32)| (q.0 - p.0).hypot(q.1 - p.1);
        // Close enough steps to leave no gaps
        let steps = (distance(a, b) + distance(b, c)) as u32 * 3 + 2;
        for i in 0..=steps {
            let t = i as f32 / steps as f32;
            let s = 1.0 - t;
            let at = |a: f32, b: f32, c: f32| s * s * a + 2.0 * t * s * b + t * t * c;
            let along = |a: f32, b: f32, c: f32| s * (b - a) + t * (c - b);
            let (x, y) = (at(a.0, b.0, c.0), at(a.1, b.1, c.1));
            let (dx, dy) = (along(a.0, b.0, c.0), along(a.1, b.1, c.1));
            let length = dx.hypot(dy).max(1e-6);
            // Across the curve, towards its lit side: left, or up where it runs level
            let (mut nx, mut ny) = (dy / length, -dx / length);
            if nx > 0.0 || (nx == 0.0 && ny > 0.0) {
                (nx, ny) = (-nx, -ny);
            }
            let width = if t < narrow_from { width.0 } else { width.1 };
            for j in 0..width {
                let across = j as f32 - (width - 1) as f32 * 0.5;
                let side = if across == 0.0 { 0.0 } else { across.signum() };
                let tone = tone.0 + (tone.1 - tone.0) * t + lit * side;
                self.put(x + nx * across, y + ny * across, tone);
            }
        }
    }

    fn disc(&mut self, (cx, cy): (f32, f32), (rx, ry): (f32, f32), tone: f32, dome: f32) {
        for y in (cy - ry).floor() as i64..=(cy + ry).ceil() as i64 {
            for x in (cx - rx).floor() as i64..=(cx + rx).ceil() as i64 {
                let (ox, oy) = ((x as f32 + 0.5 - cx) / rx, (y as f32 + 0.5 - cy) / ry);
                if ox * ox + oy * oy <= 1.0 {
                    self.put(x as f32, y as f32, tone - dome * (ox * 0.6 + oy * 0.8));
                }
            }
        }
    }

    fn sprite(&mut self, rows: &[&str], (cx, cy): (f32, f32)) {
        let left = (cx - rows[0].len() as f32 * 0.5).round();
        let top = (cy - rows.len() as f32 * 0.5).round();
        for (j, row) in rows.iter().enumerate() {
            for (i, pixel) in row.chars().enumerate() {
                if let Some(tone) = pixel.to_digit(10) {
                    self.put(left + i as f32, top + j as f32, tone as f32);
                }
            }
        }
    }

    fn fan(&mut self, fan: &Fan, rng: &mut Rng) {
        let (cx, bottom) = self.area.root();
        let half = self.area.width as f32 * 0.5 - 1.5;
        let layers = [(fan.count, 1.0, (0.8, 2.3)), (fan.count - 1, 0.84, (1.4, 3.5))];
        for (count, scale, tone) in layers {
            let mut places: Vec<f32> = (0..count)
                .map(|i| (i as f32 + rng.range(0.25, 0.75)) / count as f32 * 2.0 - 1.0)
                .collect();
            // Which blade covers which is random
            rng.shuffle(&mut places);
            for place in places {
                let outer = place.abs();
                let length = fan.height * scale * (1.0 - fan.taper * outer.powf(1.6)) * rng.range(0.84, 1.0);
                let root = place * half * fan.root;
                let tip = (place * fan.reach + rng.range(-1.2, 1.2)).clamp(-half, half);
                let droop = fan.droop * (outer + fan.droop_middle).min(1.0);
                let shift = rng.range(-0.2, 0.2);
                self.stroke(
                    [
                        (cx + root, bottom - 0.5),
                        (
                            cx + root + (tip - root) * fan.bend_out,
                            bottom - length * fan.bend,
                        ),
                        (cx + tip, bottom - length * (1.0 - droop)),
                    ],
                    (fan.width, (fan.width - 1).max(2)),
                    0.78,
                    (tone.0 + shift, tone.1 + shift),
                    0.2,
                );
            }
        }
    }

    fn cushion(&mut self, count: u32, height: f32, leaf: f32, rng: &mut Rng) {
        let (cx, bottom) = self.area.root();
        let half = self.area.width as f32 * 0.5 - 2.5;
        let mut leaves: Vec<(f32, f32)> = (0..count)
            .map(|_| {
                let place = rng.range(-1.0, 1.0);
                (rng.unit().powf(0.8) * (1.0 - place.abs().powf(2.4)), place)
            })
            .collect();
        // Lower leaves lie over the higher ones behind them
        leaves.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (up, place) in leaves {
            self.disc(
                (
                    cx + place * half * (1.0 - 0.25 * up),
                    bottom - 2.0 - up * (height - 4.0),
                ),
                (leaf + 0.5, leaf),
                1.0 + 2.3 * up + rng.range(-0.35, 0.35),
                0.9,
            );
        }
    }

    /// A leaf that is blunt at both ends, with a lighter edge towards the top left. `size` is half
    /// its length and width, `angle` that of its length.
    fn leaf(&mut self, (cx, cy): (f32, f32), angle: f32, size: (f32, f32), tone: f32) {
        let (sin, cos) = angle.sin_cos();
        let reach = size.0.max(size.1).ceil() as i64 + 1;
        for y in cy.floor() as i64 - reach..=cy.floor() as i64 + reach {
            for x in cx.floor() as i64 - reach..=cx.floor() as i64 + reach {
                let (ox, oy) = (x as f32 + 0.5 - cx, y as f32 + 0.5 - cy);
                let (along, across) = ((ox * cos + oy * sin) / size.0, (oy * cos - ox * sin) / size.1);
                if along.abs().powf(2.6) + across.abs().powf(2.2) > 1.0 {
                    continue;
                }
                let lit = across * (sin - cos) - along * 0.4 * (cos + sin);
                let edge = if lit > 0.75 { 1.0 } else { 0.0 };
                self.put(x as f32, y as f32, tone + edge);
            }
        }
    }

    fn leaf_cushion(&mut self, count: u32, rng: &mut Rng) {
        const LUMPS: u32 = 6;
        /// Angle between neighbours in a sunflower, which spreads them evenly.
        const GOLDEN_ANGLE: f32 = 2.399_963;
        const LENGTH: (f32, f32) = (3.4, 4.6);
        let half = self.area.width.min(self.area.height) as f32 * 0.5;
        let radius = half - 1.5;
        // Leaves stay in the area as a whole
        let limit = half - 1.5 - LENGTH.1;
        let (cx, cy) = (
            self.area.x as f32 + self.area.width as f32 * 0.5,
            self.area.y as f32 + self.area.height as f32 * 0.5,
        );

        // Evenly around the middle, so the outline stays round, and one in the middle
        let mut lumps: Vec<(f32, f32, f32)> = (0..LUMPS)
            .map(|i| {
                let angle = TAU * (i as f32 + rng.range(-0.25, 0.25)) / LUMPS as f32;
                let distance = radius * rng.range(0.42, 0.52);
                (
                    cx + distance * angle.cos(),
                    cy + distance * angle.sin() * 0.9,
                    radius * rng.range(0.42, 0.50),
                )
            })
            .collect();
        lumps.push((cx + rng.range(-2.0, 2.0), cy - 1.0, radius * 0.55));
        // Lower lumps lie in front
        lumps.sort_by(|a, b| a.1.total_cmp(&b.1));

        let per_lump = count / lumps.len() as u32;
        for (lump_x, lump_y, lump_radius) in lumps {
            let first = rng.range(0.0, TAU);
            let mut leaves: Vec<(f32, f32)> = (0..per_lump)
                .map(|i| {
                    let distance = lump_radius * ((i as f32 + 0.5) / per_lump as f32).sqrt();
                    let angle = first + i as f32 * GOLDEN_ANGLE;
                    let x = lump_x + distance * angle.cos() + rng.range(-0.7, 0.7) - cx;
                    let y = lump_y + distance * angle.sin() + rng.range(-0.7, 0.7) - cy;
                    let inwards = (limit / x.hypot(y)).min(1.0);
                    (cx + x * inwards, cy + y * inwards)
                })
                .collect();
            // Upper leaves lie over the lower ones, like tiles
            leaves.sort_by(|a, b| b.1.total_cmp(&a.1));
            for (x, y) in leaves {
                let (in_lump, in_cushion) = ((lump_y - y) / lump_radius, (cy - y) / radius);
                let tone = 1.9 + 1.05 * in_lump + 0.5 * in_cushion + rng.range(-0.8, 0.8);
                let outwards = (y - lump_y).atan2(x - lump_x);
                self.leaf(
                    (x, y),
                    outwards + FRAC_PI_2 + rng.range(-0.6, 0.6),
                    (
                        rng.range(LENGTH.0, LENGTH.1),
                        rng.range(LENGTH.0, LENGTH.1) * 0.66,
                    ),
                    tone.round().clamp(0.0, 4.0),
                );
            }
        }
    }

    fn needle_bough(&mut self, rng: &mut Rng) {
        const FINGERS: u32 = 9;
        const STEPS: u32 = 9;
        let (left, top) = (self.area.x as f32, self.area.y as f32);
        let (width, height) = (self.area.width as f32, self.area.height as f32);
        let cx = left + width * 0.5;
        // How far the last fingers hang down
        let lowest = (width * 0.5 - 1.5) * 0.65;
        // The tip first, so the upper fingers lie over the lower ones
        for i in (0..FINGERS).rev() {
            let down = i as f32 / (FINGERS - 1) as f32;
            let root = top + 5.0 + down * (height - 9.5 - lowest);
            for side in if i % 2 == 0 { [1.0, -1.0] } else { [-1.0, 1.0] } {
                let shorter = if i == 0 { 0.72 } else { 1.0 };
                let length =
                    (width * 0.5 - 1.5) * (1.0 - 0.38 * down * down) * rng.range(0.92, 1.0) * shorter;
                let angle = (rng.range(38.0, 50.0) + 18.0 * down).to_radians();
                let tone = 2.2 - 1.1 * down + rng.range(-0.7, 0.7);
                for step in 0..STEPS {
                    let s = step as f32 / (STEPS - 1) as f32;
                    let center = (
                        cx + side * angle.cos() * length * s,
                        root + angle.sin() * length * s * 1.05,
                    );
                    let angle = if side > 0.0 { angle } else { PI - angle };
                    let tone = (tone + 0.9 * s).round().clamp(0.0, 4.0);
                    self.leaf(center, angle, (3.4, 2.9 - 0.5 * s), tone);
                }
            }
        }
        self.leaf((cx, top + height - 9.0), FRAC_PI_2, (6.0, 4.2), 2.0);
    }
}
