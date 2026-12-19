//! The sky of `sky.glsl` on the CPU. The light on the terrain is derived from it, so its colors
//! follow the sky above: blue shadows at noon, a warm sun and violet shadows at sunset, moonlight at night.

use common::glm::{DVec2, DVec3, Vec2, Vec3};

// The model and constants of `sky.glsl`
const BETA_R: DVec3 = DVec3::new(5.5e-6, 13.0e-6, 22.4e-6);
const BETA_M: f64 = 21e-6;
const H_R: f64 = 7994.0;
const H_M: f64 = 1200.0;
const MIE_G: f64 = 0.76;
const EARTH_RADIUS: f64 = 6360e3;
const ATMOSPHERE_RADIUS: f64 = 6420e3;
const SUN_POWER: f64 = 40.0;
const NUM_SAMPLES: usize = 5;
const BIG: f64 = 1e20;
const SMALL: f64 = 1e-20;

/// The colors below are given for the sun at this height (sine of its elevation), about 56°.
const REFERENCE_SUN_HEIGHT: f64 = 0.83;
/// Luminance of direct sunlight on a face that looks at the sun.
const SUN_LIGHT: f64 = 0.6;
/// Luminance of the sky light on an upward face under the open sky.
const SKY_LIGHT: f64 = 0.5;
/// How much of the sky's own saturation the sky light keeps; the rest is light bounced off the ground.
const SKY_LIGHT_SATURATION: f64 = 0.55;
/// The sky light leans to violet, as in paintings: shadows on snow look violet, not cyan.
const SKY_LIGHT_TINT: DVec3 = DVec3::new(1.15, 0.95, 1.0);
/// Fog and haze at the horizon. The sky shader blends the scattered sky into it.
const REFERENCE_HORIZON: DVec3 = DVec3::new(0.42, 0.54, 0.70);

/// Direct light of the moon, opposite of the sun, when it is high.
const MOON_LIGHT: DVec3 = DVec3::new(0.085, 0.11, 0.19);
/// Starlight and airglow: the sky light and the horizon never get darker than this.
const NIGHT_SKY_LIGHT: DVec3 = DVec3::new(0.045, 0.06, 0.11);
const NIGHT_HORIZON: DVec3 = DVec3::new(0.022, 0.03, 0.055);
/// Added to the scattered sky, which is black at night.
const NIGHT_SKY: DVec3 = DVec3::new(0.012, 0.018, 0.04);
/// The night light is bright enough to play in; the clouds belong to the dark night sky and get
/// only this much of it.
const NIGHT_CLOUD_LIGHT: f64 = 0.3;

/// The sky gradient's horizon colors are those of the scattered sky at this height (Y of the
/// direction), the sunward one this far beside the sun, in radians.
const SKY_HORIZON_HEIGHT: f64 = 0.06;
const SKY_SUN_SIDE_ANGLE: f64 = 0.7;
/// The scattered sky is not brighter than this.
const MAX_SKY: f64 = 15.0;

/// Density of the haze of a clear day at sea level, per block.
pub const CLEAR_HAZE_DENSITY: f32 = 2.5e-4;
/// Height over which the haze thins by a factor of e, in blocks.
pub const HAZE_HEIGHT: f32 = 200.0;

/// Light of the scene for a position of the sun. All colors are linear.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SkyLighting {
    /// Towards the sun.
    pub sun_dir: Vec3,
    /// Towards the direct light: the sun while it is above the horizon, else the moon.
    pub light_dir: Vec3,
    pub light_color: Vec3,
    /// Sky light on an upward face under the open sky.
    pub ambient_color: Vec3,
    /// Fog and haze at the horizon.
    pub horizon_color: Vec3,
    /// Color of the sun disc relative to its color at noon: redder and darker at sunset.
    pub sun_tint: Vec3,
    /// Added to the scattered sky.
    pub night_sky: Vec3,
    /// How visible the moon disc is.
    pub moon: f32,
    /// Sky light on the top of the clouds.
    pub cloud_sky_light: Vec3,
    /// Share of the direct light the clouds get.
    pub cloud_direct_light: f32,
    /// The scattered sky at the zenith, and low above the horizon towards the sun and away from
    /// it: the sky shader draws a gradient between them.
    pub sky_zenith: Vec3,
    pub sky_horizon_sun: Vec3,
    pub sky_horizon_away: Vec3,
}

impl SkyLighting {
    /// `sun_dir` points towards the sun.
    pub fn new(sun_dir: Vec3) -> Self {
        let sun = DVec3::new(sun_dir.x as f64, sun_dir.y as f64, sun_dir.z as f64).normalize();
        let reference_sun = DVec3::new(
            0.0,
            REFERENCE_SUN_HEIGHT,
            (1.0 - REFERENCE_SUN_HEIGHT.powi(2)).sqrt(),
        );

        let transmittance = sun_transmittance(sun);
        let reference_transmittance = sun_transmittance(reference_sun);
        let sun_tint = transmittance.component_div(&reference_transmittance);
        let sunlight = transmittance * (SUN_LIGHT / luminance(reference_transmittance));

        let sky_light = |sun| {
            let light = sky_irradiance(sun);
            let gray = DVec3::repeat(luminance(light));
            gray.lerp(&light, SKY_LIGHT_SATURATION)
                .component_mul(&SKY_LIGHT_TINT)
        };
        let sky_light_scale = SKY_LIGHT / luminance(sky_light(reference_sun));
        let ambient = sky_light(sun) * sky_light_scale + NIGHT_SKY_LIGHT;

        let horizon_scale = REFERENCE_HORIZON.component_div(&horizon_radiance(reference_sun));
        let mut horizon = horizon_radiance(sun).component_mul(&horizon_scale);
        // The low sun brightens the haze around it, but the fog must not outshine the noon fog
        let max_horizon = luminance(REFERENCE_HORIZON) * 1.1;
        horizon *= (max_horizon / luminance(horizon).max(1e-9)).min(1.0);
        horizon += NIGHT_HORIZON;

        let moon_dir = -sun;
        let moon = smoothstep(-0.02, 0.2, moon_dir.y);
        let night = 1.0 - smoothstep(-0.25, 0.05, sun.y);
        let cloud_light = 1.0 - (1.0 - NIGHT_CLOUD_LIGHT) * night;

        // Beside the sun, not at it: its glare is drawn on top
        let azimuth = sun.z.atan2(sun.x);
        let low_sky = |azimuth: f64| {
            let dir = DVec3::new(azimuth.cos(), SKY_HORIZON_HEIGHT, azimuth.sin()).normalize();
            incident_light(dir, sun).map(|v| v.min(MAX_SKY))
        };
        let sky_zenith = incident_light(DVec3::y(), sun).map(|v| v.min(MAX_SKY));
        let sky_horizon_sun = low_sky(azimuth + SKY_SUN_SIDE_ANGLE);
        let sky_horizon_away = low_sky(azimuth + std::f64::consts::PI);

        let (light_dir, light) = if sun.y >= 0.0 {
            (sun, sunlight)
        } else {
            (moon_dir, MOON_LIGHT * moon)
        };

        Self {
            sun_dir: to_f32(sun),
            light_dir: to_f32(light_dir),
            light_color: to_f32(light),
            ambient_color: to_f32(ambient),
            horizon_color: to_f32(horizon),
            sun_tint: to_f32(sun_tint),
            night_sky: to_f32(NIGHT_SKY * night),
            moon: (moon * night) as f32,
            cloud_sky_light: to_f32(ambient * cloud_light),
            cloud_direct_light: cloud_light as f32,
            sky_zenith: to_f32(sky_zenith),
            sky_horizon_sun: to_f32(sky_horizon_sun),
            sky_horizon_away: to_f32(sky_horizon_away),
        }
    }
}

/// Clouds, haze and lightning: what the weather shows in the sky and does to the light.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SkyWeather {
    /// How much of the sky the clouds cover, `0..=1`.
    pub cloud_cover: f32,
    /// How dark the clouds are, `0..=1`: rain clouds are grey, storm clouds nearly black.
    pub cloud_darkness: f32,
    /// How far the wind has carried the clouds, in blocks along X and Z.
    pub cloud_offset: DVec2,
    /// World Y of the clouds.
    pub cloud_height: f64,
    /// Brightness of a lightning flash, `0` without one.
    pub flash: f32,
    pub bolt: Option<LightningBolt>,
    /// Haze at the camera: `.x` its density per block, `.y` how fast it thins upwards, per block.
    /// It hides the far terrain and clouds, little on a clear day, much in rain.
    pub haze: Vec2,
}

impl Default for SkyWeather {
    fn default() -> Self {
        Self {
            cloud_cover: 0.0,
            cloud_darkness: 0.0,
            cloud_offset: DVec2::zeros(),
            cloud_height: 0.0,
            flash: 0.0,
            bolt: None,
            haze: Vec2::new(CLEAR_HAZE_DENSITY, 1.0 / HAZE_HEIGHT),
        }
    }
}

/// A lightning bolt in the sky, from the clouds down to the horizon.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct LightningBolt {
    /// Direction of the bolt around the viewer, in radians from +X towards +Z.
    pub azimuth: f32,
    /// Varies the shape of the bolt.
    pub seed: f32,
    /// How bright the bolt is, `0..=1`.
    pub brightness: f32,
}

/// Clouds start to dim and grey the light from this cover on; isolated clouds do not.
const OVERCAST_START: f32 = 0.3;
/// Under a full overcast, the sky light keeps this much of the clear sky light and gains this much
/// of the sunlight, which the clouds scatter.
const OVERCAST_SKY_LIGHT: f32 = 0.75;
const OVERCAST_SUNLIGHT: f32 = 0.45;
/// How much darker the darkest clouds make the sky light.
const STORM_DIMMING: f32 = 0.6;
/// The cold tint of the light under clouds.
const OVERCAST_TINT: Vec3 = Vec3::new(0.95, 1.0, 1.08);
/// Color of the light of a lightning flash, per unit of flash.
const FLASH_LIGHT: Vec3 = Vec3::new(1.2, 1.3, 1.6);

impl SkyLighting {
    /// The light under `weather`'s clouds and flash. The direct light is left as it is: the
    /// shaders shadow it with the clouds where they are.
    pub fn with_weather(&self, weather: &SkyWeather) -> Self {
        let lum = |c: Vec3| c.dot(&Vec3::new(0.2126, 0.7152, 0.0722));
        let overcast = smoothstep(OVERCAST_START as f64, 1.0, weather.cloud_cover as f64) as f32;
        let dimming = 1.0 - STORM_DIMMING * weather.cloud_darkness;

        let grey_sky = (lum(self.ambient_color) * OVERCAST_SKY_LIGHT + lum(self.light_color) * OVERCAST_SUNLIGHT)
            * dimming;
        let grey_horizon = lum(self.horizon_color) * 0.8 * dimming;
        let flash = FLASH_LIGHT * weather.flash;

        Self {
            ambient_color: self
                .ambient_color
                .lerp(&(OVERCAST_TINT * grey_sky), overcast)
                + flash,
            cloud_sky_light: self
                .cloud_sky_light
                .lerp(&(OVERCAST_TINT * grey_sky * self.cloud_direct_light), overcast)
                + flash,
            horizon_color: self
                .horizon_color
                .lerp(&(OVERCAST_TINT * grey_horizon), overcast)
                + flash * 0.3,
            ..*self
        }
    }
}

fn to_f32(v: DVec3) -> Vec3 {
    Vec3::new(v.x as f32, v.y as f32, v.z as f32)
}

fn luminance(c: DVec3) -> f64 {
    c.dot(&DVec3::new(0.2126, 0.7152, 0.0722))
}

fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The fraction of sunlight that reaches the ground through the atmosphere.
fn sun_transmittance(sun: DVec3) -> DVec3 {
    let origin = DVec3::new(0.0, EARTH_RADIUS + 1.0, 0.0);
    let (depth_r, depth_m) = sun_optical_depth(origin, sun);
    exp(-(BETA_R * depth_r + DVec3::repeat(BETA_M * 1.1 * depth_m)))
}

/// Cosine-weighted average of the sky over the upper hemisphere: the sky light on an upward face.
fn sky_irradiance(sun: DVec3) -> DVec3 {
    const RINGS: usize = 4;
    const AZIMUTHS: usize = 12;
    let mut sum = DVec3::zeros();
    let mut weights = 0.0;
    for ring in 0..RINGS {
        let elevation = (ring as f64 + 0.5) / RINGS as f64 * std::f64::consts::FRAC_PI_2;
        // Cosine weight times the ring's share of the hemisphere
        let weight = elevation.sin() * elevation.cos();
        for azimuth in 0..AZIMUTHS {
            let azimuth = (azimuth as f64 + 0.5) / AZIMUTHS as f64 * std::f64::consts::TAU;
            let dir = DVec3::new(
                elevation.cos() * azimuth.cos(),
                elevation.sin(),
                elevation.cos() * azimuth.sin(),
            );
            sum += incident_light(dir, sun) * weight;
            weights += weight;
        }
    }
    sum / weights
}

/// Average of the sky just above the horizon, all around.
fn horizon_radiance(sun: DVec3) -> DVec3 {
    const AZIMUTHS: usize = 16;
    let elevation = 0.04f64;
    let mut sum = DVec3::zeros();
    for azimuth in 0..AZIMUTHS {
        let azimuth = (azimuth as f64 + 0.5) / AZIMUTHS as f64 * std::f64::consts::TAU;
        let dir = DVec3::new(azimuth.cos(), elevation, azimuth.sin()).normalize();
        sum += incident_light(dir, sun);
    }
    sum / AZIMUTHS as f64
}

fn exp(v: DVec3) -> DVec3 {
    v.map(f64::exp)
}

/// Entry and exit distances of a ray through a sphere around the origin.
fn isect_sphere(origin: DVec3, dir: DVec3, radius: f64) -> Option<(f64, f64)> {
    let rc = -origin;
    let tca = rc.dot(&dir);
    let d2 = rc.dot(&rc) - tca * tca;
    let radius2 = radius * radius;
    if d2 > radius2 {
        return None;
    }
    let thc = (radius2 - d2).sqrt();
    Some((tca - thc, tca + thc))
}

/// `approx_air_column_density_ratio_through_atmosphere` of `sky.glsl`. Lengths are in scale heights.
fn air_column_density_ratio(a: f64, b: f64, z2: f64, r0: f64) -> f64 {
    let sqrt_half_pi = (std::f64::consts::PI / 2.0).sqrt();
    let k = 0.6;
    let x0 = (r0 * r0 - z2).max(SMALL).sqrt();
    // Obstructed by the planet
    if a < x0 && -x0 < b && z2 < r0 * r0 {
        return BIG;
    }
    let abs_a = a.abs();
    let abs_b = b.abs();
    let z = z2.sqrt();
    let sqrt_z = z.sqrt();
    let ra = (a * a + z2).sqrt();
    let rb = (b * b + z2).sqrt();
    let ch0 = (1.0 - 1.0 / (2.0 * r0)) * sqrt_half_pi * sqrt_z + k * x0;
    let cha = (1.0 - 1.0 / (2.0 * ra)) * sqrt_half_pi * sqrt_z + k * abs_a;
    let chb = (1.0 - 1.0 / (2.0 * rb)) * sqrt_half_pi * sqrt_z + k * abs_b;
    let s0 = (r0 - z).exp().min(1.0) / (x0 / r0 + 1.0 / ch0);
    let sa = (r0 - ra).exp() / (abs_a / ra + 1.0 / cha).max(0.01);
    let sb = (r0 - rb).exp() / (abs_b / rb + 1.0 / chb).max(0.01);
    (b.signum() * (s0 - sb) - a.signum() * (s0 - sa)).max(0.0)
}

/// Optical depth (in meters of air at sea level) from `origin` along `dir` to the edge of the atmosphere.
fn column_density(origin: DVec3, dir: DVec3, length: f64, scale_height: f64) -> f64 {
    let p = origin / scale_height;
    let x = length / scale_height;
    let xz = (-p).dot(&dir);
    let z2 = p.dot(&p) - xz * xz;
    scale_height * air_column_density_ratio(-xz, x - xz, z2, EARTH_RADIUS / scale_height)
}

/// Rayleigh and Mie optical depths towards the sun; huge where the planet is in the way.
fn sun_optical_depth(origin: DVec3, sun: DVec3) -> (f64, f64) {
    let (_, t1) = isect_sphere(origin, sun, ATMOSPHERE_RADIUS).unwrap_or((0.0, 0.0));
    (
        column_density(origin, sun, t1, H_R),
        column_density(origin, sun, t1, H_M),
    )
}

/// `get_incident_light` of `sky.glsl` for a viewer on the ground.
fn incident_light(dir: DVec3, sun: DVec3) -> DVec3 {
    let origin = DVec3::new(0.0, EARTH_RADIUS + 1.0, 0.0);
    let Some((_, t1)) = isect_sphere(origin, dir, ATMOSPHERE_RADIUS) else {
        return DVec3::zeros();
    };
    let march_step = t1 / NUM_SAMPLES as f64;

    let mu = dir.dot(&sun);
    let phase_r = 3.0 * (1.0 + mu * mu) / (16.0 * std::f64::consts::PI);
    let phase_m = (1.0 - MIE_G * MIE_G)
        / ((4.0 + std::f64::consts::PI) * (1.0 + MIE_G * MIE_G - 2.0 * MIE_G * mu).powf(1.5));

    let mut depth_r = 0.0;
    let mut depth_m = 0.0;
    let mut sum_r = DVec3::zeros();
    let mut sum_m = DVec3::zeros();
    for i in 0..NUM_SAMPLES {
        let s = origin + dir * ((i as f64 + 0.5) * march_step);
        let height = s.norm() - EARTH_RADIUS;
        let hr = (-height / H_R).exp() * march_step;
        let hm = (-height / H_M).exp() * march_step;
        depth_r += hr;
        depth_m += hm;

        let (light_r, light_m) = sun_optical_depth(s, sun);
        let tau = BETA_R * (depth_r + light_r) + DVec3::repeat(BETA_M * 1.1 * (depth_m + light_m));
        let attenuation = exp(-tau);
        sum_r += attenuation * hr;
        sum_m += attenuation * hm;
    }

    (sum_r.component_mul(&BETA_R) * phase_r + sum_m * (BETA_M * phase_m)) * SUN_POWER
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sun_at(height: f32) -> Vec3 {
        Vec3::new((1.0 - height * height).max(0.0).sqrt(), height, 0.0)
    }

    #[test]
    fn noon_matches_the_reference() {
        let height = REFERENCE_SUN_HEIGHT as f32;
        let light = SkyLighting::new(Vec3::new(0.0, height, (1.0 - height * height).sqrt()));
        let lum = |c: Vec3| luminance(DVec3::new(c.x as f64, c.y as f64, c.z as f64));
        assert!((lum(light.light_color) - SUN_LIGHT).abs() < 1e-4);
        assert!((lum(light.ambient_color) - SKY_LIGHT - luminance(NIGHT_SKY_LIGHT)).abs() < 1e-4);
        // Shadows under the open sky are bluish, the sun is warm
        assert!(light.ambient_color.z > light.ambient_color.x);
        assert!(light.light_color.x > light.light_color.z);
    }

    #[test]
    fn sunset_is_redder_and_night_is_moonlit() {
        let noon = SkyLighting::new(sun_at(0.83));
        let sunset = SkyLighting::new(sun_at(0.05));
        let night = SkyLighting::new(sun_at(-0.8));

        let warmth = |c: Vec3| c.x / c.z;
        assert!(warmth(sunset.light_color) > 2.0 * warmth(noon.light_color));
        assert!(sunset.light_color.y < noon.light_color.y);

        assert!(night.light_dir.y > 0.7);
        assert!(night.light_color.z > night.light_color.x);
        assert!(night.light_color.y < 0.25 * noon.light_color.y);
        assert!(night.horizon_color.y < 0.1 * noon.horizon_color.y);

        // The clouds stay as dark as the night sky, while the terrain gets the brightened night light
        assert_eq!(noon.cloud_direct_light, 1.0);
        assert_eq!(noon.cloud_sky_light, noon.ambient_color);
        assert!(night.cloud_direct_light < 0.5);
        assert!(night.cloud_sky_light.y < 0.5 * night.ambient_color.y);
    }

    #[test]
    fn overcast_light_is_grey_and_darker_in_storms() {
        let noon = SkyLighting::new(sun_at(0.83));
        let clear = noon.with_weather(&SkyWeather {
            cloud_cover: 0.15,
            ..Default::default()
        });
        assert_eq!(clear, noon);

        let overcast = |darkness| {
            noon.with_weather(&SkyWeather {
                cloud_cover: 1.0,
                cloud_darkness: darkness,
                ..Default::default()
            })
        };
        let lum = |c: Vec3| luminance(DVec3::new(c.x as f64, c.y as f64, c.z as f64));
        let (cloudy, storm) = (overcast(0.0), overcast(1.0));
        // Brighter than the blue sky light alone, as it gets some of the sunlight
        assert!(lum(cloudy.ambient_color) > lum(noon.ambient_color) * 0.9);
        assert!(lum(storm.ambient_color) < 0.5 * lum(cloudy.ambient_color));
        let saturation = |c: Vec3| c.max() / c.min();
        assert!(saturation(cloudy.ambient_color) < saturation(noon.ambient_color));
        assert_eq!(cloudy.light_color, noon.light_color);
    }

    /// Prints the light over a day: `cargo test -p engine sky::tests::print_day -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn print_day() {
        for i in -4..=20 {
            let height = i as f32 * 0.05;
            let l = SkyLighting::new(sun_at(height));
            let f = |c: Vec3| format!("({:.3} {:.3} {:.3})", c.x, c.y, c.z);
            println!(
                "sun {height:+.2}: light {} ambient {} horizon {} tint {}",
                f(l.light_color),
                f(l.ambient_color),
                f(l.horizon_color),
                f(l.sun_tint)
            );
        }
    }
}
