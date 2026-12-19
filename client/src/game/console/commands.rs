//! Console commands: parsing, running and Tab completion.

use super::LineKind;
use super::params::{self, Kind, PARAMS, Param};
use crate::game::MainApp;
use common::glm::{DVec3, Vec3};
use engine::EngineContext;
use engine::module::main_renderer::MainRenderer;

struct Command {
    name: &'static str,
    args: &'static str,
    help: &'static str,
    /// Gives the text to print.
    run: fn(&mut MainApp, &EngineContext, &[&str]) -> Result<String, String>,
}

static COMMANDS: &[Command] = &[
    Command {
        name: "help",
        args: "[name]",
        help: "Lists the commands, or describes one or a parameter",
        run: help,
    },
    Command {
        name: "set",
        args: "<param> [value]",
        help: "Changes a parameter; without a value, on/off parameters toggle",
        run: |app, ctx, args| match args {
            [] => Err("Usage: /set <param> [value]".to_string()),
            [name, rest @ ..] => set_param(app, ctx, find_param(name)?, rest),
        },
    },
    Command {
        name: "get",
        args: "[param]",
        help: "Shows a parameter, or all of them",
        run: |app, ctx, args| match args {
            [] => Ok(PARAMS
                .iter()
                .map(|p| show_param(app, ctx, p))
                .collect::<Vec<_>>()
                .join("\n")),
            [name] => Ok(show_param(app, ctx, find_param(name)?)),
            _ => Err("Usage: /get [param]".to_string()),
        },
    },
    Command {
        name: "tp",
        args: "<x> <y> <z>",
        help: "Moves the player; ~ is the current coordinate, ~5 five blocks from it",
        run: teleport,
    },
    Command {
        name: "look",
        args: "<yaw> <pitch>",
        help: "Turns the view, in degrees: yaw 0 looks along -Z and 90 along +X, positive pitch looks up",
        run: look,
    },
    Command {
        name: "respawn",
        args: "",
        help: "Moves the player to the spawn point and heals",
        run: |app, _, _| {
            if !app.is_in_game() {
                return Err("No world is open".to_string());
            }
            app.respawn_player();
            Ok("Respawned".to_string())
        },
    },
    Command {
        name: "clear",
        args: "",
        help: "Clears the console",
        run: |app, _, _| {
            app.console.clear_output();
            Ok(String::new())
        },
    },
];

/// Commands that take a parameter name as their first argument.
const PARAM_COMMANDS: [&str; 2] = ["set", "get"];

fn find_command(name: &str) -> Option<&'static Command> {
    COMMANDS.iter().find(|c| c.name.eq_ignore_ascii_case(name))
}

fn find_param(name: &str) -> Result<&'static Param, String> {
    params::find(name).ok_or_else(|| format!("Unknown parameter \"{name}\", /get lists them"))
}

/// Splits off the leading `/` and the words.
fn words(line: &str) -> Vec<&str> {
    let line = line.trim_start();
    line.strip_prefix('/')
        .unwrap_or(line)
        .split_whitespace()
        .collect()
}

/// Runs the line and prints it with the result.
pub fn execute(app: &mut MainApp, ctx: &EngineContext, line: &str) {
    app.console.print(LineKind::Input, line.trim());
    let result = match words(line).as_slice() {
        [] => Ok(String::new()),
        [name, args @ ..] => {
            if let Some(command) = find_command(name) {
                (command.run)(app, ctx, args)
            } else if let Some(param) = params::find(name) {
                // `/fov 90` is short for `/set fov 90`
                set_param(app, ctx, param, args)
            } else {
                Err(format!("Unknown command \"{name}\", /help lists them"))
            }
        }
    };
    match result {
        Ok(text) if text.is_empty() => {}
        Ok(text) => app.console.print(LineKind::Info, &text),
        Err(text) => app.console.print(LineKind::Error, &text),
    }
}

/// Sets the value in `args`, toggles an on/off parameter without one, or shows the value.
fn set_param(app: &mut MainApp, ctx: &EngineContext, param: &Param, args: &[&str]) -> Result<String, String> {
    let value = match args {
        [] => match (&param.kind, param.get(app, ctx)) {
            (_, None) => return Err(format!("{} does not apply now", param.name)),
            (Kind::Bool, Some(params::Value::Bool(on))) => params::Value::Bool(!on),
            _ => return Ok(show_param(app, ctx, param)),
        },
        [text] => param.kind.parse(text)?,
        _ => return Err(format!("Usage: /set {} <{}>", param.name, param.kind.usage())),
    };
    param.set(app, ctx, value)?;
    app.notify_settings_changed();
    Ok(show_param(app, ctx, param))
}

/// `name = value`; `/help` gives the accepted values and the description.
fn show_param(app: &MainApp, ctx: &EngineContext, param: &Param) -> String {
    format!("{} = {}", param.name, param.format_current(app, ctx))
}

fn describe_param(app: &MainApp, ctx: &EngineContext, param: &Param) -> String {
    format!(
        "{} = {}  <{}>  {}",
        param.name,
        param.format_current(app, ctx),
        param.kind.usage(),
        param.help
    )
}

fn describe_command(command: &Command) -> String {
    let usage = format!("/{} {}", command.name, command.args);
    format!("{}  {}", usage.trim_end(), command.help)
}

fn help(app: &mut MainApp, ctx: &EngineContext, args: &[&str]) -> Result<String, String> {
    match args {
        [] => {
            let mut lines: Vec<String> = COMMANDS.iter().map(describe_command).collect();
            lines.push("/<param> [value]  Short for /set".to_string());
            let names: Vec<_> = PARAMS.iter().map(|p| p.name).collect();
            lines.push(format!("Parameters: {}", names.join(", ")));
            Ok(lines.join("\n"))
        }
        [name] => match (find_command(name), params::find(name)) {
            (Some(command), _) => Ok(describe_command(command)),
            (None, Some(param)) => Ok(describe_param(app, ctx, param)),
            (None, None) => Err(format!("No command or parameter \"{name}\"")),
        },
        _ => Err("Usage: /help [name]".to_string()),
    }
}

fn teleport(app: &mut MainApp, _: &EngineContext, args: &[&str]) -> Result<String, String> {
    let [x, y, z] = args else {
        return Err("Usage: /tp <x> <y> <z>".to_string());
    };
    let state = app.game_state.as_ref().ok_or("No world is open")?;
    let mut state = state.lock();
    let current = state
        .overworld
        .interface()
        .persisted_state()
        .player_state()
        .position()
        .ok_or("The player has no position yet")?;
    let target = DVec3::new(
        parse_coordinate(x, current.x)?,
        parse_coordinate(y, current.y)?,
        parse_coordinate(z, current.z)?,
    );

    state.fall_time = 0.0;
    state.walk_velocity = Vec3::zeros();
    state.overworld.interface().update_persisted_state(&|s| {
        s.update_player_state(|p| {
            p.set_position(target);
            p.set_velocity(Vec3::zeros());
        })
    });
    Ok(format!(
        "Teleported to {:.1} {:.1} {:.1}",
        target.x, target.y, target.z
    ))
}

fn look(app: &mut MainApp, ctx: &EngineContext, args: &[&str]) -> Result<String, String> {
    let [yaw, pitch] = args else {
        return Err("Usage: /look <yaw> <pitch>".to_string());
    };
    if !app.is_in_game() {
        return Err("No world is open".to_string());
    }
    let degrees = |text: &str| {
        text.replace(',', ".")
            .parse::<f32>()
            .ok()
            .filter(|v| v.is_finite())
            .ok_or_else(|| format!("Expected an angle in degrees, got \"{text}\""))
    };
    let (yaw, pitch) = (degrees(yaw)?, degrees(pitch)?.clamp(-89.9, 89.9));
    let mut renderer = ctx.module_mut::<MainRenderer>();
    let camera = renderer.active_camera_mut();
    let roll = camera.rotation().z;
    camera.set_rotation(Vec3::new(-pitch.to_radians(), yaw.to_radians(), roll));
    Ok(format!("Looking at yaw {yaw:.1}, pitch {pitch:.1}"))
}

/// A number, or `~` with an optional offset from `current`.
fn parse_coordinate(text: &str, current: f64) -> Result<f64, String> {
    let (base, offset) = match text.strip_prefix('~') {
        Some("") => return Ok(current),
        Some(offset) => (current, offset),
        None => (0.0, text),
    };
    offset
        .replace(',', ".")
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .map(|v| base + v)
        .ok_or_else(|| format!("Expected a coordinate like 12, -3.5 or ~2, got \"{text}\""))
}

/// The candidates for the word that ends `before_cursor`.
#[derive(Debug, PartialEq)]
pub struct Completion {
    /// Byte index in `before_cursor` where the word starts.
    pub start: usize,
    /// Sorted.
    pub candidates: Vec<String>,
}

pub fn complete(before_cursor: &str) -> Completion {
    let trimmed = before_cursor.trim_start();
    let body_start = before_cursor.len() - trimmed.len() + usize::from(trimmed.starts_with('/'));
    let body = &before_cursor[body_start..];
    let word_start = body.rfind(char::is_whitespace).map_or(0, |i| i + 1);
    let word = body[word_start..].to_lowercase();
    let previous: Vec<&str> = body[..word_start].split_whitespace().collect();

    let all_names = || {
        COMMANDS
            .iter()
            .map(|c| c.name)
            .chain(PARAMS.iter().map(|p| p.name))
            .map(str::to_string)
            .collect::<Vec<_>>()
    };
    let param_names = || PARAMS.iter().map(|p| p.name.to_string()).collect::<Vec<_>>();
    let is = |word: &str, name: &str| word.eq_ignore_ascii_case(name);

    let options = match previous.as_slice() {
        [] => all_names(),
        [command] if is(command, "help") => all_names(),
        [command] if PARAM_COMMANDS.iter().any(|c| is(command, c)) => param_names(),
        [param] => params::find(param).map_or_else(Vec::new, |p| p.kind.completions()),
        [command, param] if is(command, "set") => {
            params::find(param).map_or_else(Vec::new, |p| p.kind.completions())
        }
        _ => vec![],
    };

    let mut candidates: Vec<String> = options.into_iter().filter(|o| o.starts_with(&word)).collect();
    candidates.sort();
    candidates.dedup();
    Completion {
        start: body_start + word_start,
        candidates,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn candidates(line: &str) -> Vec<String> {
        complete(line).candidates
    }

    #[test]
    fn command_and_param_names_are_distinct() {
        for command in COMMANDS {
            assert!(params::find(command.name).is_none(), "{} is both", command.name);
        }
    }

    #[test]
    fn completes_names_after_the_slash() {
        assert_eq!(
            complete("/f"),
            Completion {
                start: 1,
                candidates: vec!["fly".into(), "food".into(), "fov".into(), "fullscreen".into()],
            }
        );
        assert_eq!(candidates("/HE"), ["head_bobbing", "health", "help"]);
        assert!(candidates("/").len() > PARAMS.len());
    }

    #[test]
    fn completes_parameters_and_their_values() {
        assert_eq!(
            complete("/set ren"),
            Completion {
                start: 5,
                candidates: vec!["render_distance".into(), "render_scale".into()],
            }
        );
        assert_eq!(candidates("/get vs"), ["vsync"]);
        assert_eq!(candidates("/weather th"), ["thunderstorm"]);
        assert_eq!(candidates("/set fly "), ["off", "on"]);
        assert_eq!(candidates("/time no"), ["noon"]);
        assert!(candidates("/fov 9").is_empty());
        assert!(candidates("/tp 1 ").is_empty());
    }

    #[test]
    fn coordinates_may_be_relative() {
        assert_eq!(parse_coordinate("~", 10.5), Ok(10.5));
        assert_eq!(parse_coordinate("~-2", 10.5), Ok(8.5));
        assert_eq!(parse_coordinate("3,5", 10.5), Ok(3.5));
        assert!(parse_coordinate("~x", 0.0).is_err());
        assert!(parse_coordinate("inf", 0.0).is_err());
    }
}
