//! What the weather looks like where the player is: clouds moving with the wind, rain or snow as
//! the climate there decides, and lightning in thunderstorms.

use crate::rendering::clouds::CloudUniforms;
use crate::rendering::precipitation::{HeightMap, PrecipitationUniforms};
use base::overworld::Overworld;
use base::overworld::position::BlockPos;
use base::overworld::weather::{LocalClimate, LocalPrecipitation, WeatherLevels};
use common::glm::{DVec2, DVec3, I64Vec3, Vec2};
use engine::module::main_renderer::sky::{CLEAR_HAZE_DENSITY, HAZE_HEIGHT};
use common::parking_lot::Mutex;
use common::threading::SafeThreadPool;
use engine::module::main_renderer::sky::{LightningBolt, SkyWeather};
use std::f64::consts::TAU;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Seconds between looks at the climate where the player is.
const CLIMATE_INTERVAL: f64 = 0.5;
/// Seconds the precipitation takes to change to that of another climate, while walking.
const CLIMATE_TRANSITION: f32 = 2.5;
/// Height of the clouds above the sea, in blocks.
const CLOUD_ALTITUDE: f64 = 300.0;
/// Seconds between scans of the height map that keeps precipitation from under roofs.
const HEIGHT_MAP_INTERVAL: f64 = 0.5;

/// Speed of the falling drops and flakes, in blocks per second.
const RAIN_SPEED: f64 = 14.0;
const SNOW_SPEED: f64 = 1.3;
/// Sway of the falling flakes, in radians per second.
const SNOW_SWAY_SPEED: f64 = 1.6;

/// Lightning strikes per second in the strongest storm.
const STRIKES_PER_SECOND: f64 = 0.12;
/// A strike flashes this long, in seconds.
const STRIKE_DURATION: f64 = 0.9;

/// Density of the haze at sea level in the heaviest rain and snow, and added by a full overcast,
/// per block: the haze of a clear day is `CLEAR_HAZE_DENSITY`.
const RAIN_HAZE_DENSITY: f32 = 0.01;
const SNOW_HAZE_DENSITY: f32 = 0.016;
const OVERCAST_HAZE_DENSITY: f32 = 5e-4;

struct Strike {
    age: f64,
    /// Flickers of the strike: start time and strength.
    pulses: [(f64, f32); 3],
    bolt: Option<(f32, f32)>,
}

impl Strike {
    fn brightness(&self) -> f32 {
        self.pulses
            .iter()
            .filter(|(start, _)| self.age >= *start)
            .map(|(start, strength)| strength * (-(self.age - start) as f32 / 0.08).exp())
            .sum::<f32>()
            .min(1.0)
    }
}

pub struct WeatherEffects {
    precipitation_uniforms: Arc<Mutex<PrecipitationUniforms>>,
    precipitation_enabled: Arc<AtomicBool>,
    cloud_uniforms: Arc<Mutex<CloudUniforms>>,

    climate: Option<LocalClimate>,
    sea_level: Option<i64>,
    climate_timer: f64,
    local: LocalPrecipitation,

    height_map: Arc<Mutex<Option<HeightMap>>>,
    height_map_busy: Arc<AtomicBool>,
    height_map_timer: f64,

    time: f64,
    cloud_offset: DVec2,
    rain_fallen: f64,
    snow_fallen: f64,
    snow_sway: f64,

    strike: Option<Strike>,
    random: u64,
}

impl WeatherEffects {
    pub fn new(
        precipitation_uniforms: Arc<Mutex<PrecipitationUniforms>>,
        precipitation_enabled: Arc<AtomicBool>,
        cloud_uniforms: Arc<Mutex<CloudUniforms>>,
    ) -> Self {
        Self {
            precipitation_uniforms,
            precipitation_enabled,
            cloud_uniforms,
            climate: None,
            sea_level: None,
            climate_timer: 0.0,
            local: LocalPrecipitation::default(),
            height_map: Arc::new(Mutex::new(None)),
            height_map_busy: Arc::new(AtomicBool::new(false)),
            height_map_timer: 0.0,
            time: 0.0,
            cloud_offset: DVec2::zeros(),
            rain_fallen: 0.0,
            snow_fallen: 0.0,
            snow_sway: 0.0,
            strike: None,
            random: 0x2545_f491_4f6c_dd1d,
        }
    }

    /// Rain and snow where the player is now.
    pub fn local_precipitation(&self) -> LocalPrecipitation {
        self.local
    }

    /// Advances the effects by `dt` seconds of `levels` at the player's `position` and returns
    /// the sky for the renderer.
    pub fn update(
        &mut self,
        dt: f64,
        levels: WeatherLevels,
        position: DVec3,
        overworld: &Arc<Overworld>,
        queue: &Arc<SafeThreadPool>,
    ) -> SkyWeather {
        self.time += dt;
        let block = BlockPos::from_f64(&position);

        // Climate: rain or snow, or nothing in a desert
        self.climate_timer -= dt;
        if self.climate_timer <= 0.0 || self.climate.is_none() {
            self.climate_timer = CLIMATE_INTERVAL;
            let generator = overworld.interface().generator();
            self.climate = generator.local_climate(block);
            self.sea_level = generator.sea_level_at(block);
        }
        let target = self
            .climate
            .unwrap_or_default()
            .precipitation(levels.precipitation);
        let step = (dt as f32 / CLIMATE_TRANSITION).min(1.0);
        let approach = |value: f32, target: f32| value + (target - value).clamp(-step, step);
        self.local = LocalPrecipitation {
            rain: approach(self.local.rain, target.rain),
            snow: approach(self.local.snow, target.snow),
        };

        // Wind: turns slowly, blows harder in storms
        let wind_angle = 0.7 + 0.5 * (self.time / 170.0).sin() + 0.2 * (self.time / 47.0).sin();
        let wind_dir = DVec2::new(wind_angle.cos(), wind_angle.sin());
        let wind_speed = 3.0 + 3.0 * levels.precipitation as f64 + 9.0 * levels.storm as f64;
        self.cloud_offset += wind_dir * (wind_speed * dt);

        self.rain_fallen += RAIN_SPEED * dt;
        self.snow_fallen += SNOW_SPEED * dt;
        self.snow_sway += SNOW_SWAY_SPEED * dt;

        self.update_height_map(dt, block.0, overworld, queue);
        {
            let wind: Vec2 = common::glm::convert(wind_dir);
            let mut uniforms = self.precipitation_uniforms.lock();
            uniforms.set_amounts(
                self.local.rain,
                self.local.snow,
                wind * (0.06 + 0.25 * levels.storm),
                wind * (0.25 + 0.4 * levels.storm),
            );
            uniforms.set_fall(self.rain_fallen, self.snow_fallen, self.snow_sway);
            if let Some(map) = self.height_map.lock().take() {
                uniforms.set_height_map(&map);
            }
        }
        self.precipitation_enabled
            .store(self.local.rain + self.local.snow > 0.005, Ordering::Relaxed);

        let (flash, bolt) = self.update_lightning(dt, levels.storm);
        let sea_level = self.sea_level.unwrap_or(block.0.y) as f64;

        // Haze: thin on a clear day, so the clouds are seen far; thick in rain and snow. It is
        // densest at sea level and thins upwards.
        let sea_level_haze = CLEAR_HAZE_DENSITY
            + OVERCAST_HAZE_DENSITY * levels.clouds
            + RAIN_HAZE_DENSITY * self.local.rain
            + SNOW_HAZE_DENSITY * self.local.snow;
        let height = ((position.y - sea_level) as f32).clamp(-HAZE_HEIGHT, 4.0 * HAZE_HEIGHT);
        let haze = sea_level_haze * (-height / HAZE_HEIGHT).exp();

        let cloud_darkness = (0.5 * levels.precipitation + 0.45 * levels.storm).min(1.0);
        self.cloud_uniforms
            .lock()
            .fill(
                position.xz() + self.cloud_offset,
                (position.y - sea_level - CLOUD_ALTITUDE) as f32,
                levels.clouds,
                cloud_darkness,
            );

        SkyWeather {
            cloud_cover: levels.clouds,
            cloud_darkness,
            cloud_offset: self.cloud_offset,
            cloud_height: sea_level + CLOUD_ALTITUDE,
            flash,
            bolt,
            haze: Vec2::new(haze, 1.0 / HAZE_HEIGHT),
        }
    }

    /// Scans the height map around `center` in the background now and then.
    fn update_height_map(
        &mut self,
        dt: f64,
        center: I64Vec3,
        overworld: &Arc<Overworld>,
        queue: &Arc<SafeThreadPool>,
    ) {
        self.height_map_timer -= dt;
        if self.local.rain + self.local.snow <= 0.0
            || self.height_map_timer > 0.0
            || self.height_map_busy.swap(true, Ordering::Acquire)
        {
            return;
        }
        self.height_map_timer = HEIGHT_MAP_INTERVAL;
        let (overworld, result, busy) = (
            Arc::clone(overworld),
            Arc::clone(&self.height_map),
            Arc::clone(&self.height_map_busy),
        );
        queue.spawn(move || {
            *result.lock() = Some(HeightMap::scan(&overworld, center));
            busy.store(false, Ordering::Release);
        });
    }

    /// Strikes now and then in a storm. Returns the brightness of the flash and the bolt.
    fn update_lightning(&mut self, dt: f64, storm: f32) -> (f32, Option<LightningBolt>) {
        if let Some(strike) = &mut self.strike {
            strike.age += dt;
            if strike.age > STRIKE_DURATION {
                self.strike = None;
            }
        }
        if self.strike.is_none() && storm > 0.2 && self.unit() < STRIKES_PER_SECOND * storm as f64 * dt {
            let pulses = [
                (0.0, 0.7 + 0.3 * self.unit() as f32),
                (0.1 + 0.1 * self.unit(), 0.3 + 0.5 * self.unit() as f32),
                (0.3 + 0.2 * self.unit(), 0.2 * self.unit() as f32),
            ];
            // Some flashes stay inside the clouds
            let bolt = (self.unit() < 0.7).then(|| ((self.unit() * TAU) as f32, self.unit() as f32));
            self.strike = Some(Strike {
                age: 0.0,
                pulses,
                bolt,
            });
        }

        let Some(strike) = &self.strike else {
            return (0.0, None);
        };
        let brightness = strike.brightness();
        let bolt = strike.bolt.map(|(azimuth, seed)| LightningBolt {
            azimuth,
            seed,
            brightness,
        });
        (brightness * storm, bolt)
    }

    /// In `0..1` (xorshift).
    fn unit(&mut self) -> f64 {
        self.random ^= self.random << 13;
        self.random ^= self.random >> 7;
        self.random ^= self.random << 17;
        (self.random >> 11) as f64 / (1u64 << 53) as f64
    }
}
