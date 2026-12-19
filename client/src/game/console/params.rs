//! Parameters the console reads and changes by name.

use crate::game::{
    FOV_DEGREES_RANGE, GameProcessState, MOUSE_SENSITIVITY_RANGE, MainApp, RENDER_DISTANCE_RANGE,
    UI_SCALE_RANGE, day_cycle,
};
use base::overworld::weather::WeatherKind;
use base::overworld::{OverworldState, START_DAY_TIME};
use engine::EngineContext;
use engine::module::main_renderer::MIN_RENDER_SCALE;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Value {
    Bool(bool),
    Int(i64),
    Float(f64),
    /// Index into the names of a `Kind::Choice`.
    Choice(usize),
    /// Fraction of the day, as `OverworldState::day_time`.
    TimeOfDay(f64),
}

impl Value {
    // `Kind::parse` gives the variant of the kind, so the setters can rely on it
    fn bool(self) -> bool {
        match self {
            Self::Bool(v) => v,
            _ => panic!("{self:?} is not a bool"),
        }
    }

    fn int(self) -> i64 {
        match self {
            Self::Int(v) => v,
            _ => panic!("{self:?} is not an integer"),
        }
    }

    fn float(self) -> f64 {
        match self {
            Self::Float(v) => v,
            _ => panic!("{self:?} is not a float"),
        }
    }

    fn choice(self) -> usize {
        match self {
            Self::Choice(v) => v,
            _ => panic!("{self:?} is not a choice"),
        }
    }

    fn time_of_day(self) -> f64 {
        match self {
            Self::TimeOfDay(v) => v,
            _ => panic!("{self:?} is not a time of day"),
        }
    }
}

pub enum Kind {
    Bool,
    Int {
        min: i64,
        max: i64,
    },
    Float {
        min: f64,
        max: f64,
    },
    /// One of the names, in any case.
    Choice(fn() -> Vec<&'static str>),
    /// `HH:MM` or one of `NAMED_TIMES`.
    TimeOfDay,
}

/// Times of day by name, in the order of the day.
const NAMED_TIMES: [(&str, f64); 6] = [
    ("midnight", 0.0),
    ("sunrise", 0.25),
    ("day", START_DAY_TIME),
    ("noon", 0.5),
    ("sunset", 0.75),
    ("night", 0.875),
];

impl Kind {
    pub fn parse(&self, text: &str) -> Result<Value, String> {
        match *self {
            Self::Bool => match text.to_ascii_lowercase().as_str() {
                "on" | "true" | "yes" | "1" => Ok(Value::Bool(true)),
                "off" | "false" | "no" | "0" => Ok(Value::Bool(false)),
                _ => Err(format!("Expected on or off, got \"{text}\"")),
            },
            Self::Int { min, max } => {
                let v: i64 = text
                    .parse()
                    .map_err(|_| format!("Expected a whole number in {min}..{max}, got \"{text}\""))?;
                if !(min..=max).contains(&v) {
                    return Err(format!("{v} is outside {min}..{max}"));
                }
                Ok(Value::Int(v))
            }
            Self::Float { min, max } => {
                let range = format!("{}..{}", format_float(min), format_float(max));
                // A decimal comma, as typed on German keyboards, works too
                let v: f64 = text
                    .replace(',', ".")
                    .parse()
                    .ok()
                    .filter(|v: &f64| v.is_finite())
                    .ok_or_else(|| format!("Expected a number in {range}, got \"{text}\""))?;
                if !(min..=max).contains(&v) {
                    return Err(format!("{} is outside {range}", format_float(v)));
                }
                Ok(Value::Float(v))
            }
            Self::Choice(names) => names()
                .iter()
                .position(|name| name.eq_ignore_ascii_case(text))
                .map(Value::Choice)
                .ok_or_else(|| format!("Expected {}, got \"{text}\"", self.usage())),
            Self::TimeOfDay => parse_time_of_day(text)
                .map(Value::TimeOfDay)
                .ok_or_else(|| format!("Expected HH:MM or a time like noon, got \"{text}\"")),
        }
    }

    /// The accepted values, e.g. `50..110` or `on|off`.
    pub fn usage(&self) -> String {
        match *self {
            Self::Bool => "on|off".to_string(),
            Self::Int { min, max } => format!("{min}..{max}"),
            Self::Float { min, max } => format!("{}..{}", format_float(min), format_float(max)),
            Self::Choice(_) | Self::TimeOfDay => {
                let names = self.completions();
                let prefix = if matches!(self, Self::TimeOfDay) {
                    "HH:MM|"
                } else {
                    ""
                };
                format!("{prefix}{}", names.join("|"))
            }
        }
    }

    /// Values Tab completes to.
    pub fn completions(&self) -> Vec<String> {
        match self {
            Self::Bool => vec!["on".to_string(), "off".to_string()],
            Self::Int { .. } | Self::Float { .. } => vec![],
            Self::Choice(names) => names().iter().map(|n| n.to_lowercase()).collect(),
            Self::TimeOfDay => NAMED_TIMES.iter().map(|(n, _)| n.to_string()).collect(),
        }
    }
}

fn parse_time_of_day(text: &str) -> Option<f64> {
    if let Some((_, time)) = NAMED_TIMES.iter().find(|(n, _)| n.eq_ignore_ascii_case(text)) {
        return Some(*time);
    }
    let (hours, minutes) = text.split_once(':')?;
    let hours: u32 = hours.parse().ok()?;
    let minutes: u32 = minutes.parse().ok()?;
    (hours < 24 && minutes < 60).then(|| (hours * 60 + minutes) as f64 / (24.0 * 60.0))
}

/// Up to 3 decimals, without trailing zeros.
fn format_float(v: f64) -> String {
    let text = format!("{v:.3}");
    let text = text.trim_end_matches('0').trim_end_matches('.');
    if text == "-0" {
        "0".to_string()
    } else {
        text.to_string()
    }
}

pub struct Param {
    pub name: &'static str,
    pub help: &'static str,
    pub kind: Kind,
    /// Appended to the value, e.g. `°`.
    pub unit: &'static str,
    /// `None` when it does not apply, e.g. world parameters without an open world.
    get: fn(&MainApp, &EngineContext) -> Option<Value>,
    set: fn(&mut MainApp, &EngineContext, Value) -> Result<(), String>,
}

impl Param {
    pub fn get(&self, app: &MainApp, ctx: &EngineContext) -> Option<Value> {
        (self.get)(app, ctx)
    }

    pub fn set(&self, app: &mut MainApp, ctx: &EngineContext, value: Value) -> Result<(), String> {
        (self.set)(app, ctx, value)
    }

    pub fn format(&self, value: Value) -> String {
        let text = match value {
            Value::Bool(v) => if v { "on" } else { "off" }.to_string(),
            Value::Int(v) => v.to_string(),
            Value::Float(v) => format_float(v),
            Value::Choice(i) => match self.kind {
                Kind::Choice(names) => names()[i].to_lowercase(),
                _ => panic!("{} is not a choice", self.name),
            },
            Value::TimeOfDay(t) => day_cycle::clock_time(t),
        };
        format!("{text}{}", self.unit)
    }

    /// The value now, or a dash when it does not apply.
    pub fn format_current(&self, app: &MainApp, ctx: &EngineContext) -> String {
        self.get(app, ctx)
            .map_or_else(|| "-".to_string(), |v| self.format(v))
    }
}

pub fn find(name: &str) -> Option<&'static Param> {
    PARAMS.iter().find(|p| p.name.eq_ignore_ascii_case(name))
}

const NO_WORLD: &str = "No world is open";

fn world<T>(app: &MainApp, f: impl FnOnce(&mut GameProcessState) -> T) -> Option<T> {
    app.game_state.as_ref().map(|state| f(&mut state.lock()))
}

fn persisted(app: &MainApp) -> Option<OverworldState> {
    world(app, |state| state.overworld.interface().persisted_state())
}

fn update_persisted(app: &MainApp, f: &dyn Fn(&mut OverworldState)) -> Result<(), String> {
    world(app, |state| state.overworld.interface().update_persisted_state(f)).ok_or(NO_WORLD.into())
}

fn weather_names() -> Vec<&'static str> {
    WeatherKind::ALL.iter().map(|k| k.name()).collect()
}

pub static PARAMS: &[Param] = &[
    Param {
        name: "fov",
        help: "Vertical field of view",
        kind: Kind::Float {
            min: FOV_DEGREES_RANGE.0 as f64,
            max: FOV_DEGREES_RANGE.1 as f64,
        },
        unit: "°",
        get: |app, _| Some(Value::Float(app.fov_degrees() as f64)),
        set: |app, _, v| {
            app.set_fov_degrees(v.float() as f32);
            Ok(())
        },
    },
    Param {
        name: "sensitivity",
        help: "Mouse sensitivity",
        kind: Kind::Float {
            min: MOUSE_SENSITIVITY_RANGE.0,
            max: MOUSE_SENSITIVITY_RANGE.1,
        },
        unit: "x",
        get: |app, _| Some(Value::Float(app.mouse_sensitivity())),
        set: |app, _, v| {
            app.set_mouse_sensitivity(v.float());
            Ok(())
        },
    },
    Param {
        name: "head_bobbing",
        help: "Camera bobbing while walking",
        kind: Kind::Bool,
        unit: "",
        get: |app, _| Some(Value::Bool(app.head_bobbing_enabled())),
        set: |app, _, v| {
            app.set_head_bobbing_enabled(v.bool());
            Ok(())
        },
    },
    Param {
        name: "render_distance",
        help: "How far the world loads, in blocks",
        kind: Kind::Int {
            min: RENDER_DISTANCE_RANGE.0 as i64,
            max: RENDER_DISTANCE_RANGE.1 as i64,
        },
        unit: "",
        get: |app, _| Some(Value::Int(app.render_distance() as i64)),
        set: |app, ctx, v| {
            app.set_render_distance(v.int() as u32, ctx);
            Ok(())
        },
    },
    Param {
        name: "render_scale",
        help: "Scene resolution relative to the window",
        kind: Kind::Float {
            min: MIN_RENDER_SCALE as f64,
            max: 1.0,
        },
        unit: "",
        get: |_, ctx| Some(Value::Float(MainApp::render_scale(ctx) as f64)),
        set: |_, ctx, v| {
            MainApp::set_render_scale(v.float() as f32, ctx);
            Ok(())
        },
    },
    Param {
        name: "vsync",
        help: "Waits for the display refresh; off renders as fast as possible",
        kind: Kind::Bool,
        unit: "",
        get: |_, ctx| Some(Value::Bool(MainApp::vsync(ctx))),
        set: |_, ctx, v| {
            MainApp::set_vsync(v.bool(), ctx);
            Ok(())
        },
    },
    Param {
        name: "fullscreen",
        help: "Borderless fullscreen",
        kind: Kind::Bool,
        unit: "",
        get: |_, ctx| Some(Value::Bool(ctx.window().fullscreen().is_some())),
        set: |_, ctx, v| {
            MainApp::set_fullscreen(&ctx.window(), v.bool());
            Ok(())
        },
    },
    Param {
        name: "ui_scale",
        help: "Size of the interface, in steps of 0.05",
        kind: Kind::Float {
            min: UI_SCALE_RANGE.0 as f64,
            max: UI_SCALE_RANGE.1 as f64,
        },
        unit: "",
        get: |app, _| Some(Value::Float(app.ui_scale() as f64)),
        set: |app, ctx, v| {
            app.set_ui_scale(v.float() as f32, ctx);
            Ok(())
        },
    },
    Param {
        name: "time",
        help: "Time of day",
        kind: Kind::TimeOfDay,
        unit: "",
        get: |app, _| persisted(app).map(|s| Value::TimeOfDay(s.day_time)),
        set: |app, _, v| {
            let day_time = v.time_of_day();
            update_persisted(app, &|state| state.day_time = day_time)
        },
    },
    Param {
        name: "time_speed",
        help: "How fast the day passes: 1 is a 20-minute day, 0 stops the time",
        kind: Kind::Float {
            min: 0.0,
            max: 1000.0,
        },
        unit: "x",
        get: |app, _| world(app, |s| Value::Float(s.time_speed)),
        set: |app, _, v| world(app, |s| s.time_speed = v.float()).ok_or(NO_WORLD.into()),
    },
    Param {
        name: "weather",
        help: "Weather the sky moves towards; it changes on its own later",
        kind: Kind::Choice(weather_names),
        unit: "",
        get: |app, _| {
            let kind = persisted(app)?.weather.kind();
            Some(Value::Choice(WeatherKind::ALL.iter().position(|&k| k == kind)?))
        },
        set: |app, _, v| {
            let kind = WeatherKind::ALL[v.choice()];
            update_persisted(app, &|state| state.weather.set_kind(kind, state.seed))
        },
    },
    Param {
        name: "fly",
        help: "Flying through blocks",
        kind: Kind::Bool,
        unit: "",
        get: |app, _| world(app, |s| Value::Bool(!s.player_collision_enabled)),
        set: |app, _, v| world(app, |s| s.player_collision_enabled = !v.bool()).ok_or(NO_WORLD.into()),
    },
    Param {
        name: "health",
        help: "Health of the player; 0 kills",
        kind: Kind::Int { min: 0, max: 100 },
        unit: "%",
        get: |app, _| persisted(app).map(|s| Value::Int((s.player_state.health() * 100.0).round() as i64)),
        set: |app, _, v| {
            let health = v.int() as f64 / 100.0;
            update_persisted(app, &|state| state.update_player_state(|p| p.set_health(health)))
        },
    },
    Param {
        name: "food",
        help: "Satiety of the player; health regenerates faster when fed",
        kind: Kind::Int { min: 0, max: 100 },
        unit: "%",
        get: |app, _| persisted(app).map(|s| Value::Int((s.player_state.satiety() * 100.0).round() as i64)),
        set: |app, _, v| {
            let satiety = v.int() as f64 / 100.0;
            update_persisted(app, &|state| {
                state.update_player_state(|p| p.set_satiety(satiety))
            })
        },
    },
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_unique_lowercase_words() {
        for (i, param) in PARAMS.iter().enumerate() {
            assert!(
                param.name.chars().all(|c| c.is_ascii_lowercase() || c == '_'),
                "{}",
                param.name
            );
            assert!(
                PARAMS[..i].iter().all(|p| p.name != param.name),
                "{} twice",
                param.name
            );
        }
    }

    #[test]
    fn values_parse_by_kind() {
        assert_eq!(Kind::Bool.parse("ON"), Ok(Value::Bool(true)));
        assert_eq!(Kind::Bool.parse("0"), Ok(Value::Bool(false)));
        assert!(Kind::Bool.parse("maybe").is_err());

        let int = Kind::Int { min: 0, max: 100 };
        assert_eq!(int.parse("42"), Ok(Value::Int(42)));
        assert!(int.parse("101").is_err());
        assert!(int.parse("4.2").is_err());

        let float = Kind::Float { min: 0.25, max: 1.0 };
        assert_eq!(float.parse("0,5"), Ok(Value::Float(0.5)));
        assert_eq!(float.parse("1"), Ok(Value::Float(1.0)));
        assert!(float.parse("0.1").is_err());
        assert!(float.parse("NaN").is_err());

        let weather = Kind::Choice(weather_names);
        assert_eq!(weather.parse("thunderstorm"), Ok(Value::Choice(3)));
        assert!(weather.parse("snow").is_err());
    }

    #[test]
    fn time_of_day_parses_clock_and_names() {
        assert_eq!(Kind::TimeOfDay.parse("12:00"), Ok(Value::TimeOfDay(0.5)));
        assert_eq!(Kind::TimeOfDay.parse("6:00"), Ok(Value::TimeOfDay(0.25)));
        assert_eq!(Kind::TimeOfDay.parse("Sunset"), Ok(Value::TimeOfDay(0.75)));
        assert!(Kind::TimeOfDay.parse("24:00").is_err());
        assert!(Kind::TimeOfDay.parse("12:60").is_err());
        assert!(Kind::TimeOfDay.parse("teatime").is_err());
    }

    #[test]
    fn values_format_with_units() {
        let fov = find("FOV").unwrap();
        assert_eq!(fov.format(Value::Float(80.0)), "80°");
        let scale = find("render_scale").unwrap();
        assert_eq!(scale.format(Value::Float(1.0 / 3.0)), "0.333");
        let weather = find("weather").unwrap();
        assert_eq!(weather.format(Value::Choice(2)), "rain");
        let time = find("time").unwrap();
        assert_eq!(time.format(Value::TimeOfDay(0.5)), "12:00");
        assert_eq!(
            Kind::TimeOfDay.usage(),
            "HH:MM|midnight|sunrise|day|noon|sunset|night"
        );
    }
}
