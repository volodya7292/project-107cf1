//! The weather of a world: one state for the whole world that changes now and then, with smooth
//! transitions. Where it rains, the climate decides whether the precipitation falls as rain or snow.

use serde::{Deserialize, Serialize};

/// Game ticks per second.
const TICKS_PER_SECOND: f32 = 50.0;
/// Seconds the clouds take to go from clear to fully overcast.
const CLOUDS_TRANSITION_SECONDS: f32 = 45.0;
/// Seconds the precipitation takes to go from none to the heaviest.
const PRECIPITATION_TRANSITION_SECONDS: f32 = 20.0;
/// Seconds a thunderstorm takes to build up or calm down.
const STORM_TRANSITION_SECONDS: f32 = 15.0;
/// How close the clouds must be to the weather's own before it starts or stops raining.
const CLOUDS_READY_MARGIN: f32 = 0.1;

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WeatherKind {
    Clear,
    Cloudy,
    Rain,
    Thunderstorm,
}

impl WeatherKind {
    pub const ALL: [Self; 4] = [Self::Clear, Self::Cloudy, Self::Rain, Self::Thunderstorm];

    pub fn name(self) -> &'static str {
        match self {
            Self::Clear => "Clear",
            Self::Cloudy => "Cloudy",
            Self::Rain => "Rain",
            Self::Thunderstorm => "Thunderstorm",
        }
    }

    /// The levels the weather settles at.
    pub fn levels(self) -> WeatherLevels {
        let (clouds, precipitation, storm) = match self {
            Self::Clear => (0.15, 0.0, 0.0),
            Self::Cloudy => (0.6, 0.0, 0.0),
            Self::Rain => (0.9, 0.65, 0.0),
            Self::Thunderstorm => (1.0, 1.0, 1.0),
        };
        WeatherLevels {
            clouds,
            precipitation,
            storm,
        }
    }

    /// How long the weather lasts, in seconds of game time.
    fn duration_seconds(self) -> (f32, f32) {
        match self {
            Self::Clear => (360.0, 840.0),
            Self::Cloudy => (180.0, 480.0),
            Self::Rain => (120.0, 360.0),
            Self::Thunderstorm => (90.0, 240.0),
        }
    }

    /// The weather that may follow, with weights: rain comes after clouds more often than after
    /// a clear sky, a thunderstorm calms down to rain.
    fn successors(self) -> &'static [(Self, f32)] {
        match self {
            Self::Clear => &[(Self::Cloudy, 0.75), (Self::Rain, 0.25)],
            Self::Cloudy => &[(Self::Clear, 0.45), (Self::Rain, 0.4), (Self::Thunderstorm, 0.15)],
            Self::Rain => &[(Self::Cloudy, 0.5), (Self::Clear, 0.2), (Self::Thunderstorm, 0.3)],
            Self::Thunderstorm => &[(Self::Rain, 0.7), (Self::Cloudy, 0.3)],
        }
    }

    /// The weather after this one in `ALL`, to step through all of them.
    pub fn cycled(self) -> Self {
        let i = Self::ALL.iter().position(|&k| k == self).unwrap();
        Self::ALL[(i + 1) % Self::ALL.len()]
    }
}

/// How strong each part of the weather is, all in `0..=1`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct WeatherLevels {
    /// How much of the sky the clouds cover.
    pub clouds: f32,
    /// Rain or snow, before the climate decides how much falls and in which form.
    pub precipitation: f32,
    /// Thunder and lightning.
    pub storm: f32,
}

#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Weather {
    /// The weather the levels move towards.
    kind: WeatherKind,
    /// Ticks until the weather changes.
    ticks_left: u64,
    /// The levels now.
    levels: WeatherLevels,
    /// Changes so far: with the world seed, it decides the next weather.
    changes: u64,
}

impl Default for Weather {
    fn default() -> Self {
        Self::new(0)
    }
}

impl Weather {
    /// The weather of a new world: clear, for a duration that depends on `seed`.
    pub fn new(seed: u64) -> Self {
        let kind = WeatherKind::Clear;
        Self {
            kind,
            ticks_left: duration_ticks(kind, &mut Random::new(seed, 0)),
            levels: kind.levels(),
            changes: 0,
        }
    }

    pub fn kind(&self) -> WeatherKind {
        self.kind
    }

    pub fn levels(&self) -> WeatherLevels {
        self.levels
    }

    /// Moves the weather on by a game tick. `seed` is the world seed.
    pub fn tick(&mut self, seed: u64) {
        if self.ticks_left == 0 {
            self.changes += 1;
            let mut random = Random::new(seed, self.changes);
            let kind = random.pick(self.kind.successors());
            self.change_to(kind, &mut random);
        }
        self.ticks_left -= 1;
        self.levels = approach_levels(self.levels, self.kind.levels(), 1.0 / TICKS_PER_SECOND);
    }

    /// Switches to `kind` now; the levels still change smoothly. `seed` is the world seed.
    pub fn set_kind(&mut self, kind: WeatherKind, seed: u64) {
        self.changes += 1;
        self.change_to(kind, &mut Random::new(seed, self.changes));
    }

    fn change_to(&mut self, kind: WeatherKind, random: &mut Random) {
        self.kind = kind;
        self.ticks_left = duration_ticks(kind, random).max(1);
    }
}

fn duration_ticks(kind: WeatherKind, random: &mut Random) -> u64 {
    let (min, max) = kind.duration_seconds();
    ((min + (max - min) * random.unit()) * TICKS_PER_SECOND) as u64
}

/// `levels` after `seconds` of moving towards `target`. Precipitation starts only once the clouds
/// have gathered, and the clouds break up only once it has stopped.
fn approach_levels(levels: WeatherLevels, target: WeatherLevels, seconds: f32) -> WeatherLevels {
    let step = |value: f32, target: f32, transition: f32| {
        let max_step = seconds / transition;
        if (target - value).abs() <= max_step {
            target
        } else {
            value + max_step.copysign(target - value)
        }
    };

    let clouds_ready = levels.clouds >= target.clouds - CLOUDS_READY_MARGIN;
    let precipitation_target = if clouds_ready {
        target.precipitation
    } else {
        target.precipitation.min(levels.precipitation)
    };
    let storm_target = if clouds_ready {
        target.storm
    } else {
        target.storm.min(levels.storm)
    };
    let falling = levels.precipitation > target.precipitation + 1e-3;
    let clouds_target = if falling {
        target.clouds.max(levels.clouds)
    } else {
        target.clouds
    };

    WeatherLevels {
        clouds: step(levels.clouds, clouds_target, CLOUDS_TRANSITION_SECONDS),
        precipitation: step(
            levels.precipitation,
            precipitation_target,
            PRECIPITATION_TRANSITION_SECONDS,
        ),
        storm: step(levels.storm, storm_target, STORM_TRANSITION_SECONDS),
    }
}

/// Precipitation as it falls at a place: how much rain and how much snow, from the weather's
/// precipitation and the climate there.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct LocalPrecipitation {
    pub rain: f32,
    pub snow: f32,
}

/// Climate of a place, in the units of the world generator's climate parameters (about `-1..=1`).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct LocalClimate {
    pub temperature: f32,
    pub humidity: f32,
}

impl LocalClimate {
    /// The temperature `blocks_above_sea` blocks above the sea level: the air gets colder upwards,
    /// so high peaks get snow.
    pub fn at_height(self, blocks_above_sea: f32) -> Self {
        Self {
            temperature: self.temperature - (blocks_above_sea - 48.0).max(0.0) * 0.006,
            ..self
        }
    }

    /// How the weather's `precipitation` falls here: hot dry places (deserts) get none, cold ones
    /// get snow.
    pub fn precipitation(self, precipitation: f32) -> LocalPrecipitation {
        let dry = smoothstep(-0.35, -0.55, self.humidity) * smoothstep(0.3, 0.55, self.temperature);
        let amount = precipitation * (1.0 - dry);
        let snow = smoothstep(-0.2, -0.4, self.temperature);
        LocalPrecipitation {
            rain: amount * (1.0 - snow),
            snow: amount * snow,
        }
    }
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Numbers that depend only on the world seed and the number of weather changes.
struct Random(u64);

impl Random {
    fn new(seed: u64, changes: u64) -> Self {
        Self(seed ^ changes.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x5745_4154_4845_5221)
    }

    /// SplitMix64
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// In `0..1`.
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }

    fn pick<T: Copy>(&mut self, weighted: &[(T, f32)]) -> T {
        let total: f32 = weighted.iter().map(|(_, w)| w).sum();
        let mut r = self.unit() * total;
        for &(item, weight) in weighted {
            if r < weight {
                return item;
            }
            r -= weight;
        }
        weighted.last().unwrap().0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(weather: &mut Weather, seconds: f32, seed: u64) {
        for _ in 0..(seconds * TICKS_PER_SECOND) as u32 {
            weather.tick(seed);
        }
    }

    #[test]
    fn rain_waits_for_the_clouds_and_the_clouds_for_the_rain() {
        let mut weather = Weather::new(1);
        weather.set_kind(WeatherKind::Rain, 1);
        run(&mut weather, 10.0, 1);
        assert!(weather.levels().clouds > 0.3);
        assert_eq!(weather.levels().precipitation, 0.0);
        run(&mut weather, 60.0, 1);
        assert_eq!(weather.levels(), WeatherKind::Rain.levels());

        weather.set_kind(WeatherKind::Clear, 1);
        run(&mut weather, 5.0, 1);
        assert_eq!(weather.levels().clouds, WeatherKind::Rain.levels().clouds);
        assert!(weather.levels().precipitation < WeatherKind::Rain.levels().precipitation);
        run(&mut weather, 60.0, 1);
        assert_eq!(weather.levels(), WeatherKind::Clear.levels());
    }

    #[test]
    fn weather_changes_the_same_way_for_a_seed() {
        let (mut a, mut b, mut other) = (Weather::new(7), Weather::new(7), Weather::new(8));
        let mut kinds = std::collections::HashSet::new();
        let mut differs = false;
        for _ in 0..400 {
            run(&mut a, 30.0, 7);
            run(&mut b, 30.0, 7);
            run(&mut other, 30.0, 8);
            assert_eq!(a, b);
            kinds.insert(a.kind());
            differs |= a.kind() != other.kind();
        }
        // Over 200 minutes every kind of weather comes up
        assert_eq!(kinds.len(), WeatherKind::ALL.len());
        assert!(differs);
    }

    #[test]
    fn deserts_stay_dry_and_cold_places_get_snow() {
        let desert = LocalClimate {
            temperature: 0.75,
            humidity: -0.6,
        };
        let tundra = LocalClimate {
            temperature: -0.85,
            humidity: -0.2,
        };
        let plains = LocalClimate {
            temperature: 0.1,
            humidity: -0.2,
        };
        assert_eq!(desert.precipitation(1.0), LocalPrecipitation::default());
        assert_eq!(
            tundra.precipitation(1.0),
            LocalPrecipitation { rain: 0.0, snow: 1.0 }
        );
        assert_eq!(
            plains.precipitation(1.0),
            LocalPrecipitation { rain: 1.0, snow: 0.0 }
        );
        // High up in the plains it snows
        assert_eq!(plains.at_height(200.0).precipitation(1.0).rain, 0.0);
    }
}
