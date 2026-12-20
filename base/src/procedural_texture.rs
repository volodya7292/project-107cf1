//! Procedural pixel-art textures, described by node graphs.
//!
//! A [`TextureRecipe`] owns a tone graph (see [`graph`]) evaluated on a small pixel grid. Tones are
//! whole steps around the middle of a [`Palette`]: a short ramp of close colors, so textures stay
//! calm. Masks cut holes or shapes (leaves, plant sprites) and overlays stack recipes (ore in stone).
//!
//! Every block texture has its own graph, which is what makes materials distinct.

mod finish;
pub mod graph;
#[cfg(test)]
pub(crate) mod perception;

use graph::{Evaluator, Tex};

/// Texture pixels along one block: every surface in the world shows pixels of the same size.
pub const TEXELS_PER_BLOCK: u32 = 32;

/// How a texture may be turned on a block face. Random orientations hide the tiling.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub enum Orientation {
    /// Always drawn as rendered.
    #[default]
    Fixed,
    /// May be mirrored left-right (textures with an up direction).
    MirrorX,
    /// May be mirrored along both axes (textures with a grain direction).
    Mirror,
    /// May be rotated in quarter turns and mirrored (textures without direction).
    Free,
}

/// The colors of a texture from dark to light.
#[derive(Clone, Debug)]
pub struct Palette(Vec<[u8; 3]>);

impl Palette {
    pub fn colors(colors: &[u32]) -> Self {
        assert!(!colors.is_empty(), "palette needs at least one color");
        Self(
            colors
                .iter()
                .map(|c| [(c >> 16) as u8, (c >> 8) as u8, *c as u8])
                .collect(),
        )
    }

    /// `tones` close colors around `mid` (`0xRRGGBB`). `spread` is the relative brightness
    /// difference between `mid` and the ends. Towards the light end the hue turns by
    /// `hue_shift` (in turns, negative towards red) and the saturation drops, so the ramp is
    /// richer than a plain brightness scale.
    pub fn ramp(mid: u32, tones: u32, spread: f32, hue_shift: f32) -> Self {
        assert!(tones >= 2);
        let rgb = [(mid >> 16) as u8, (mid >> 8) as u8, mid as u8].map(|c| c as f32 / 255.0);
        let (h, s, v) = rgb_to_hsv(rgb);
        let colors = (0..tones)
            .map(|i| {
                let t = i as f32 / (tones - 1) as f32 - 0.5;
                let color = hsv_to_rgb(
                    (h + hue_shift * t).rem_euclid(1.0),
                    (s * (1.0 - 0.25 * t)).clamp(0.0, 1.0),
                    (v * (1.0 + spread * 2.0 * t)).clamp(0.0, 1.0),
                );
                color.map(|c| (c * 255.0).round() as u8)
            })
            .collect();
        Self(colors)
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// The color of a tone given in steps around the middle tone.
    fn color(&self, tone: f32) -> [u8; 3] {
        let idx = tone.round() as i64 + self.0.len() as i64 / 2;
        self.0[idx.clamp(0, self.0.len() as i64 - 1) as usize]
    }
}

fn rgb_to_hsv([r, g, b]: [f32; 3]) -> (f32, f32, f32) {
    let max = r.max(g).max(b);
    let delta = max - r.min(g).min(b);
    let hue = if delta == 0.0 {
        0.0
    } else if max == r {
        ((g - b) / delta).rem_euclid(6.0)
    } else if max == g {
        (b - r) / delta + 2.0
    } else {
        (r - g) / delta + 4.0
    };
    (hue / 6.0, if max == 0.0 { 0.0 } else { delta / max }, max)
}

fn hsv_to_rgb(h: f32, s: f32, v: f32) -> [f32; 3] {
    let sector = (h * 6.0).rem_euclid(6.0);
    let chroma = v * s;
    let x = chroma * (1.0 - (sector % 2.0 - 1.0).abs());
    let (r, g, b) = match sector as u32 {
        0 => (chroma, x, 0.0),
        1 => (x, chroma, 0.0),
        2 => (0.0, chroma, x),
        3 => (0.0, x, chroma),
        4 => (x, 0.0, chroma),
        _ => (chroma, 0.0, x),
    };
    [r, g, b].map(|c| c + v - chroma)
}

/// Shifts a `0xRRGGBB` color in hue (in turns) and relative brightness, for subtle natural shade
/// variants (e.g. per-tree foliage tones).
pub fn shift_color(rgb: u32, hue_shift: f32, brightness_shift: f32) -> u32 {
    let channels = [(rgb >> 16) as u8, (rgb >> 8) as u8, rgb as u8].map(|c| c as f32 / 255.0);
    let (h, s, v) = rgb_to_hsv(channels);
    let out = hsv_to_rgb(
        (h + hue_shift).rem_euclid(1.0),
        s.clamp(0.0, 1.0),
        (v * (1.0 + brightness_shift)).clamp(0.0, 1.0),
    )
    .map(|c| (c * 255.0).round() as u32);
    (out[0] << 16) | (out[1] << 8) | out[2]
}

/// A rendered square RGBA8 image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextureImage {
    pub size: u32,
    pub rgba: Vec<u8>,
}

impl TextureImage {
    /// Nearest-neighbour upscale to `size` (a multiple of the current size), keeping pixels crisp.
    pub fn upscaled(&self, size: u32) -> TextureImage {
        assert!(
            size >= self.size && size % self.size == 0,
            "target size must be a multiple of {}",
            self.size
        );
        let factor = (size / self.size) as usize;
        let n = self.size as usize;
        let mut rgba = Vec::with_capacity((size * size * 4) as usize);
        for y in 0..size as usize {
            for x in 0..size as usize {
                let src = ((y / factor) * n + x / factor) * 4;
                rgba.extend_from_slice(&self.rgba[src..src + 4]);
            }
        }
        TextureImage { size, rgba }
    }

    pub fn has_transparency(&self) -> bool {
        self.rgba.chunks_exact(4).any(|p| p[3] < 255)
    }

    fn composite(&mut self, top: &TextureImage) {
        assert_eq!(self.size, top.size, "overlays must have the same resolution");
        for (dst, src) in self.rgba.chunks_exact_mut(4).zip(top.rgba.chunks_exact(4)) {
            if src[3] == 255 {
                dst.copy_from_slice(src);
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct TextureRecipe {
    resolution: u32,
    palette: Palette,
    tone: Tex,
    /// Other palettes for the same tones where their mask covers; later ones win.
    tints: Vec<(Palette, Tex)>,
    /// Opaque only where all of these cover.
    visible: Vec<Tex>,
    /// Transparent where any of these covers.
    hidden: Vec<Tex>,
    overlays: Vec<TextureRecipe>,
    orientation: Orientation,
    /// Where the outline gets a shadow edge.
    shadow_edges: Option<Tex>,
    /// Whether the outline is smoothed; see [`TextureRecipe::smooth_outline`].
    smooth_outline: bool,
    /// Amount of grain and whether it only lightens; see [`TextureRecipe::grained`].
    grain: (f32, bool),
    /// See [`TextureRecipe::sparkling`].
    sparkling: bool,
}

impl TextureRecipe {
    /// `resolution` is the side of the pixel grid (a power of two). `tone` gives each pixel's
    /// tone in steps around the middle of `palette`.
    pub fn new(resolution: u32, palette: Palette, tone: impl Into<Tex>) -> Self {
        assert!(resolution.is_power_of_two() && resolution >= 4);
        Self {
            resolution,
            palette,
            tone: tone.into(),
            tints: Vec::new(),
            visible: Vec::new(),
            hidden: Vec::new(),
            overlays: Vec::new(),
            orientation: Orientation::Fixed,
            shadow_edges: None,
            smooth_outline: false,
            grain: (0.0, false),
            sparkling: false,
        }
    }

    pub fn resolution(&self) -> u32 {
        self.resolution
    }

    /// Draws the tones with `palette` instead where `mask` covers: color variation within one
    /// layer, along shapes of the tone graph. Pass nodes of the tone graph to line up with its
    /// shapes; overlays have graphs of their own. Later tints win.
    pub fn tinted(mut self, palette: Palette, mask: impl Into<Tex>) -> Self {
        self.tints.push((palette, mask.into()));
        self
    }

    /// Makes every pixel transparent that `mask` does not cover (sprites, overlays).
    /// Pass the same node as in the tone graph to cut exactly along a drawn shape.
    pub fn visible_where(mut self, mask: impl Into<Tex>) -> Self {
        self.visible.push(mask.into());
        self
    }

    /// Makes the pixels `mask` covers transparent (holes).
    pub fn hidden_where(mut self, mask: impl Into<Tex>) -> Self {
        self.hidden.push(mask.into());
        self
    }

    /// Draws another recipe on top; its transparent pixels keep this one visible.
    pub fn overlay(mut self, top: TextureRecipe) -> Self {
        assert_eq!(
            top.resolution, self.resolution,
            "overlays must have the same resolution"
        );
        self.overlays.push(top);
        self
    }

    pub fn orientation(&self) -> Orientation {
        self.orientation
    }

    /// How faces may turn this texture; see [`Orientation`].
    pub fn oriented(mut self, orientation: Orientation) -> Self {
        self.orientation = orientation;
        self
    }

    /// Darkens the outline of the shape where `mask` covers, in a bluer tone (sprites with
    /// holes). Not everywhere, or the outline looks drawn.
    pub fn shadow_edges(mut self, mask: impl Into<Tex>) -> Self {
        self.shadow_edges = Some(mask.into());
        self
    }

    /// Rounds the outline of the shape: no 1 pixel wide tips or lines, no square bumps. For
    /// organic sprites (leaves), not for ones made of thin lines (grass blades, stems).
    pub fn smooth_outline(mut self) -> Self {
        self.smooth_outline = true;
        self
    }

    /// Adds fine grain over the finished texture, like Pixelhain's "Körnung" at `amount`
    /// (0.1 is 10 %). Only the recipe that is rendered counts, not its overlays.
    pub fn grained(mut self, amount: f32) -> Self {
        self.grain = (amount, false);
        self
    }

    /// Grain like [`TextureRecipe::grained`] that only lightens: sparkle on bright materials,
    /// where darker grain looks like dirt.
    pub fn lightly_grained(mut self, amount: f32) -> Self {
        self.grain = (amount, true);
        self
    }

    /// Single pixels glint in direct light, like snow crystals. A property of the material,
    /// not of the image: the renderer draws the glints.
    pub fn sparkling(mut self) -> Self {
        self.sparkling = true;
        self
    }

    pub fn sparkles(&self) -> bool {
        self.sparkling
    }

    /// Renders at the recipe's resolution. `seed` varies the details, not the look.
    /// The result has no lone pixels apart from grain; see [`finish`].
    pub fn render(&self, seed: u64) -> TextureImage {
        let mut evaluator = Evaluator::new(self.resolution, seed);
        let mut image = self.render_layers(&mut evaluator, seed);
        if self.smooth_outline {
            finish::smooth_outline(&mut image);
        }
        finish::remove_lone_shape_pixels(&mut image);
        if let Some(mask) = &self.shadow_edges {
            let covered: Vec<bool> = evaluator.eval(mask).coverage.iter().map(|c| *c > 0.5).collect();
            finish::shadow_edges(&mut image, &covered);
        }
        if self.grain.0 > 0.0 {
            finish::grain(&mut image, self.grain.0, self.grain.1, graph::mix(seed, 0x6a41));
        }
        image
    }

    /// This recipe with its overlays, without clean-up.
    fn render_layers(&self, evaluator: &mut Evaluator, seed: u64) -> TextureImage {
        let n = self.resolution as usize;
        let tone = evaluator.eval(&self.tone);

        let mut opaque = vec![true; n * n];
        for mask in &self.visible {
            let field = evaluator.eval(mask);
            for i in 0..n * n {
                opaque[i] &= field.coverage[i] > 0.5;
            }
        }
        for mask in &self.hidden {
            let field = evaluator.eval(mask);
            for i in 0..n * n {
                opaque[i] &= field.coverage[i] <= 0.5;
            }
        }

        let mut palette = vec![&self.palette; n * n];
        for (tint, mask) in &self.tints {
            let field = evaluator.eval(mask);
            for i in 0..n * n {
                if field.coverage[i] > 0.5 {
                    palette[i] = tint;
                }
            }
        }

        let mut rgba = Vec::with_capacity(n * n * 4);
        for i in 0..n * n {
            rgba.extend_from_slice(&palette[i].color(tone.value[i]));
            rgba.push(if opaque[i] { 255 } else { 0 });
        }

        let mut image = TextureImage {
            size: self.resolution,
            rgba,
        };
        // Per layer: overlays have their own crumbs and specks (single ore pixels)
        finish::remove_lone_shape_pixels(&mut image);
        finish::remove_lone_color_pixels(&mut image);
        for (i, overlay) in self.overlays.iter().enumerate() {
            let seed = graph::mix(seed, 0x0f00 + i as u64);
            image.composite(&overlay.render_layers(&mut Evaluator::new(self.resolution, seed), seed));
        }
        image
    }
}

#[cfg(test)]
mod tests {
    use super::graph as t;
    use super::*;

    /// 16 grays; a tone range of [-0.5, 0.5] scaled by 14 uses nearly all of them.
    fn gray(tone: Tex) -> TextureRecipe {
        let palette: Vec<u32> = (0..16).map(|i| i * 17 * 0x010101).collect();
        TextureRecipe::new(32, Palette::colors(&palette), tone * 14.0)
    }

    fn periodic_sources() -> Vec<(&'static str, Tex)> {
        let line = t::Stamp::Line {
            length: (3, 7),
            vertical: true,
            value: 0.5,
            jog: 0.3,
        };
        vec![
            ("clusters", t::clusters(3.0)),
            ("stretched clusters", t::clusters_stretched(2.5, (2.4, 1.0))),
            ("noise", t::noise((4, 4), 2)),
            ("grain", t::grain()),
            ("bands", t::bands(2.0, true, 1.1)),
            ("waves", t::waves(4, false, 0.3)),
            ("cell tones", t::cells(0, (4, 4), t::CellOutput::Tone)),
            (
                "cell borders",
                t::cells(0, (4, 4), t::CellOutput::BorderDistance) * 0.1,
            ),
            ("lumps", t::lumps(0, 5, (7.0, 11.0), t::LumpOutput::Tone) * 0.15),
            ("lump ids", t::lumps(0, 5, (7.0, 11.0), t::LumpOutput::Id)),
            ("stones", t::stones(0, 4) * 0.1),
            ("ripples", t::ripples(5, 0.3)),
            ("pixels", t::scatter(20.0, t::Stamp::pixel(0.5))),
            ("lines", t::scatter(6.0, line)),
            (
                "warp",
                t::bands(4.0, false, 0.0).warp(t::clusters(6.0), t::clusters(6.0), 4.0),
            ),
        ]
    }

    #[test]
    fn render_is_deterministic() {
        for (name, tex) in periodic_sources() {
            let a = gray(tex.clone()).render(7);
            assert_eq!(a.rgba.len(), 32 * 32 * 4);
            assert_eq!(a, gray(tex.clone()).render(7), "{name}");
            assert_ne!(a, gray(tex).render(8), "{name} ignores the seed");
        }
    }

    #[test]
    fn periodic_sources_have_no_seam() {
        // The wrap-around edge must not stand out: it has about as many tone changes as the busiest
        // line inside the tile, horizontally and vertically.
        for (name, tex) in periodic_sources() {
            let img = gray(tex).render(3);
            let n = 32usize;
            let px = |x: usize, y: usize| img.rgba[(y * n + x) * 4];
            let columns = |x0: usize, x1: usize| (0..n).filter(|y| px(x0, *y) != px(x1, *y)).count();
            let rows = |y0: usize, y1: usize| (0..n).filter(|x| px(*x, y0) != px(*x, y1)).count();

            let max_columns = (0..n - 1).map(|x| columns(x, x + 1)).max().unwrap();
            let max_rows = (0..n - 1).map(|y| rows(y, y + 1)).max().unwrap();
            // Sparse sources vary from line to line, hence the small allowance
            assert!(columns(n - 1, 0) <= max_columns + 3, "{name}: vertical seam");
            assert!(rows(n - 1, 0) <= max_rows + 3, "{name}: horizontal seam");
        }
    }

    #[test]
    fn shared_nodes_use_one_random_stream() {
        // The same handle twice cancels out; two separately built nodes do not
        let shared = t::grain();
        let zero = gray(&shared - &shared).render(1);
        assert!(zero.rgba.chunks_exact(4).all(|p| p[0] == zero.rgba[0]));

        let different = gray(t::grain() - t::grain()).render(1);
        assert!(different.rgba.chunks_exact(4).any(|p| p[0] != different.rgba[0]));
    }

    #[test]
    fn tints_recolor_the_same_tones_where_their_mask_covers() {
        let base = Palette::colors(&[0x000000, 0x404040, 0x808080]);
        let tint = Palette::colors(&[0x400000, 0x804040, 0xc08080]);
        let tone = t::ramp(false) * 2.0;
        let img = TextureRecipe::new(8, base.clone(), tone.clone())
            .tinted(tint.clone(), t::ramp(true).above(0.0))
            .render(0);
        let px = |x: usize, y: usize| img.rgba[(y * 8 + x) * 4..(y * 8 + x) * 4 + 3].to_vec();
        for x in 0..8 {
            let t = (((x as f32 + 0.5) / 8.0 - 0.5) * 2.0).round();
            assert_eq!(px(x, 0), base.color(t).to_vec(), "upper half keeps the palette");
            assert_eq!(px(x, 7), tint.color(t).to_vec(), "lower half is tinted");
        }
    }

    #[test]
    fn tones_index_the_palette_around_its_middle() {
        let palette = Palette::colors(&[0x000000, 0x404040, 0x808080, 0xc0c0c0, 0xffffff]);
        let px = |tone: f32| {
            TextureRecipe::new(8, palette.clone(), t::constant(tone))
                .render(0)
                .rgba[0]
        };
        assert_eq!(px(0.0), 0x80);
        assert_eq!(px(-1.0), 0x40);
        assert_eq!(px(2.0), 0xff);
        assert_eq!(px(9.0), 0xff);
        assert_eq!(px(-9.0), 0x00);
        assert_eq!(px(0.4), 0x80);
    }

    #[test]
    fn ramp_is_centered_on_its_mid_color_and_gets_lighter() {
        let ramp = Palette::ramp(0x639a42, 7, 0.17, -0.02);
        assert_eq!(ramp.len(), 7);
        assert_eq!(ramp.color(0.0), [0x63, 0x9a, 0x42]);
        let brightness = |tone: f32| ramp.color(tone).iter().map(|c| *c as u32).max().unwrap();
        assert!((-3..3).all(|i| brightness(i as f32) < brightness(i as f32 + 1.0)));
        // Close tones: the ends stay within the spread
        assert!(brightness(3.0) as f32 <= 0x9a as f32 * 1.18);
    }

    #[test]
    fn operators_and_masks() {
        let ramp = t::ramp(true);
        let value = |tex: Tex, y: usize| {
            let palette: Vec<u32> = (0..9).map(|i| i * 0x010101).collect();
            TextureRecipe::new(8, Palette::colors(&palette), tex)
                .render(0)
                .rgba[y * 8 * 4] as i32
                - 4
        };
        // The ramp runs from -0.5 at the top to 0.5 at the bottom
        assert_eq!(value((&ramp * 6.0).round(), 0), -3);
        assert_eq!(value((&ramp * 6.0).round(), 7), 3);
        assert_eq!(
            value(ramp.select(0.0, t::constant(-2.0), t::constant(2.0)), 0),
            -2
        );
        assert_eq!(value(ramp.select(0.0, t::constant(-2.0), t::constant(2.0)), 7), 2);
        assert_eq!(value((&ramp * 6.0).clamp(-1.0, 1.0), 7), 1);
        assert_eq!(value((&ramp * 6.0).max(t::constant(0.0)), 0), 0);
        assert_eq!(value((&ramp * 6.0).shift(0, 4).round(), 4), -3);
        // `over` replaces only where the top covers
        assert_eq!(value(t::constant(1.0).over(t::frame(1) * 3.0), 0), 3);
        assert_eq!(value(t::constant(1.0).over(t::frame(1) * 3.0), 3), 3); // left column
        let inner = TextureRecipe::new(
            8,
            Palette::colors(&[0, 0x010101]),
            t::constant(-1.0).over(t::frame(1)),
        );
        assert_eq!(inner.render(0).rgba[(3 * 8 + 3) * 4], 0);
    }

    #[test]
    fn masks_and_overlays() {
        let base = TextureRecipe::new(16, Palette::colors(&[0x112233]), t::constant(0.0));
        assert!(!base.render(1).has_transparency());

        let frame = t::frame(2);
        let holes = base.clone().hidden_where(&frame).render(1);
        let sprite = base.clone().visible_where(&frame).render(1);
        let alpha = |img: &TextureImage, x: usize, y: usize| img.rgba[(y * 16 + x) * 4 + 3];
        assert_eq!((alpha(&holes, 0, 0), alpha(&holes, 8, 8)), (0, 255));
        assert_eq!((alpha(&sprite, 0, 0), alpha(&sprite, 8, 8)), (255, 0));

        // The overlay's opaque frame is drawn over the base, its transparent middle is not
        let top =
            TextureRecipe::new(16, Palette::colors(&[0xff0000]), t::constant(0.0)).visible_where(&frame);
        let img = base.overlay(top).render(1);
        assert_eq!(&img.rgba[0..4], &[0xff, 0, 0, 255]);
        assert_eq!(&img.rgba[(8 * 16 + 8) * 4..][..4], &[0x11, 0x22, 0x33, 255]);
    }

    #[test]
    fn upscale_keeps_pixels() {
        let img = TextureRecipe::new(8, Palette::colors(&[0x000000, 0xffffff]), t::grain() * 2.0).render(5);
        let big = img.upscaled(32);
        assert_eq!(big.size, 32);
        for y in 0..32 {
            for x in 0..32 {
                assert_eq!(
                    big.rgba[(y * 32 + x) * 4..][..4],
                    img.rgba[((y / 4) * 8 + x / 4) * 4..][..4]
                );
            }
        }
    }
}
