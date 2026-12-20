//! Console commands: parsing, running and Tab completion.

use super::params::{self, Kind, PARAMS, Param};
use super::{LineKind, Pending};
use crate::game::MainApp;
use base::overworld::position::BlockPos;
use common::glm::{DVec3, Vec3};
use engine::EngineContext;
use engine::module::main_renderer::MainRenderer;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime};

/// `/locate` looks this many blocks far.
const LOCATE_DISTANCE: i64 = 4096;
/// Default of `/wait_loaded`.
const LOAD_TIMEOUT: Duration = Duration::from_secs(120);
/// Frames with nothing left to load after which `/wait_loaded` is over: meshes that were
/// uploaded in a frame are drawn from the next one.
const LOADED_IDLE_FRAMES: u32 = 3;
/// No frame is rendered while the window is hidden.
const SCREENSHOT_TIMEOUT: Duration = Duration::from_secs(10);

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
        name: "locate",
        args: "[biome] [tp]",
        help: "Finds the nearest place in a biome, with tp also moves the player there; without a biome, names the current one",
        run: locate,
    },
    Command {
        name: "wait_loaded",
        args: "[seconds]",
        help: "Holds the commands file until the world around the player is loaded and drawn",
        run: wait_loaded,
    },
    Command {
        name: "screenshot",
        args: "[file] [ui]",
        help: "Saves the next frame as a PNG, without the UI unless asked; files go to the screenshots folder of the game data",
        run: screenshot,
    },
    Command {
        name: "quit",
        args: "",
        help: "Saves the world and closes the game",
        run: |_, ctx, _| {
            ctx.request_stop();
            Ok(String::new())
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
    let current = player_position(app)?;
    let target = DVec3::new(
        parse_coordinate(x, current.x)?,
        parse_coordinate(y, current.y)?,
        parse_coordinate(z, current.z)?,
    );
    move_player(app, target)?;
    Ok(format!(
        "Teleported to {:.1} {:.1} {:.1}",
        target.x, target.y, target.z
    ))
}

fn player_position(app: &MainApp) -> Result<DVec3, String> {
    let state = app.game_state.as_ref().ok_or("No world is open")?;
    let position = state
        .lock()
        .overworld
        .interface()
        .persisted_state()
        .player_state()
        .position();
    position.ok_or("The player has no position yet".to_string())
}

fn move_player(app: &MainApp, target: DVec3) -> Result<(), String> {
    let state = app.game_state.as_ref().ok_or("No world is open")?;
    let mut state = state.lock();
    state.fall_time = 0.0;
    state.walk_velocity = Vec3::zeros();
    state.overworld.interface().update_persisted_state(&|s| {
        s.update_player_state(|p| {
            p.set_position(target);
            p.set_velocity(Vec3::zeros());
        })
    });
    Ok(())
}

fn locate(app: &mut MainApp, _: &EngineContext, args: &[&str]) -> Result<String, String> {
    let position = player_position(app)?;
    let block = BlockPos::from_f64(&position);
    let generator = {
        let state = app.game_state.as_ref().ok_or("No world is open")?.lock();
        state.overworld.interface().generator().clone()
    };
    let names = generator
        .biome_names_at(block)
        .ok_or("There is no world here")?;

    let (biome, teleport) = match args {
        [] => {
            let current = generator.biome_name_at(block).unwrap_or_default();
            return Ok(format!("In {current}. Biomes: {}", names.join(", ")));
        }
        [biome] => (biome.to_lowercase(), false),
        [biome, tp] if tp.eq_ignore_ascii_case("tp") => (biome.to_lowercase(), true),
        _ => return Err("Usage: /locate [biome] [tp]".to_string()),
    };
    if !names.contains(&biome) {
        return Err(format!("Unknown biome \"{biome}\": {}", names.join(", ")));
    }
    let found = generator
        .find_biome(block, &biome, LOCATE_DISTANCE)
        .ok_or_else(|| format!("No {biome} within {LOCATE_DISTANCE} blocks"))?;

    let target = DVec3::new(found.0.x as f64 + 0.5, found.0.y as f64, found.0.z as f64 + 0.5);
    let distance = (target - position).xz().norm();
    let place = format!(
        "{biome} at {:.1} {:.1} {:.1}, {distance:.0} blocks away",
        target.x, target.y, target.z
    );
    if teleport {
        move_player(app, target)?;
        Ok(format!("Teleported to {place}"))
    } else {
        Ok(place)
    }
}

fn wait_loaded(app: &mut MainApp, _: &EngineContext, args: &[&str]) -> Result<String, String> {
    let timeout = match args {
        [] => LOAD_TIMEOUT,
        [seconds] => seconds
            .replace(',', ".")
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite() && *v > 0.0)
            .map(Duration::from_secs_f64)
            .ok_or_else(|| format!("Expected seconds, got \"{seconds}\""))?,
        _ => return Err("Usage: /wait_loaded [seconds]".to_string()),
    };
    let state = app.game_state.as_ref().ok_or("No world is open")?;
    let from_tick = state.lock().tick_count;
    start_pending(
        app,
        Pending::Loaded {
            from_tick,
            idle_frames: 0,
            started: Instant::now(),
            timeout,
        },
    )
}

fn screenshot(app: &mut MainApp, ctx: &EngineContext, args: &[&str]) -> Result<String, String> {
    let is_ui = |arg: &&str| arg.eq_ignore_ascii_case("ui");
    let (file, with_ui) = match args {
        [] => (None, false),
        [ui] if is_ui(ui) => (None, true),
        [file] => (Some(*file), false),
        [file, ui] if is_ui(ui) => (Some(*file), true),
        _ => return Err("Usage: /screenshot [file] [ui]".to_string()),
    };
    if !app.is_in_game() {
        return Err("No world is open".to_string());
    }
    let path = screenshot_path(file);
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("Cannot create {}: {e}", dir.display()))?;
    }
    start_pending(
        app,
        Pending::Screenshot {
            path,
            started: Instant::now(),
        },
    )?;
    ctx.module_mut::<MainRenderer>().request_capture(!with_ui);
    Ok(String::new())
}

/// The PNG file for `file`: relative names are inside the screenshots folder, no name gives one
/// with the current time.
fn screenshot_path(file: Option<&str>) -> PathBuf {
    let dir = MainApp::data_dir().join("screenshots");
    let Some(file) = file else {
        let seconds = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        return dir.join(format!("screenshot-{seconds}.png"));
    };
    let mut path = dir.join(Path::new(file));
    if path.extension().is_none() {
        path.set_extension("png");
    }
    path
}

fn start_pending(app: &mut MainApp, pending: Pending) -> Result<String, String> {
    if app.pending_command.is_some() {
        return Err("The previous command has not finished".to_string());
    }
    app.pending_command = Some(pending);
    Ok(String::new())
}

/// Clusters to load, cluster meshes to build and meshes to upload. `None` while the world is
/// in the middle of an update.
fn loading_counts(app: &MainApp, ctx: &EngineContext) -> Option<(u64, [usize; 3])> {
    let state = app.game_state.as_ref()?.lock();
    let loads = state.overworld_orchestrator.as_ref()?.try_lock()?.pending_loads();
    let meshes = state.overworld_renderer.as_ref()?.try_lock()?.pending_meshes();
    let uploads = ctx.module::<MainRenderer>().pending_mesh_uploads();
    Some((state.tick_count, [loads, meshes, uploads]))
}

/// Looks whether what the pending command waits for has happened, and prints the result.
pub fn update_pending(app: &mut MainApp, ctx: &EngineContext) {
    let Some(pending) = app.pending_command.take() else {
        return;
    };
    let result = match pending {
        Pending::Loaded {
            from_tick,
            idle_frames,
            started,
            timeout,
        } => {
            let counts = loading_counts(app, ctx);
            // The first ticks after the command take in where the player is now
            let idle = counts.is_some_and(|(tick, left)| tick >= from_tick + 2 && left == [0; 3]);
            let idle_frames = if idle { idle_frames + 1 } else { 0 };
            if idle_frames >= LOADED_IDLE_FRAMES {
                Ok(format!("Loaded in {:.1} s", started.elapsed().as_secs_f64()))
            } else if started.elapsed() > timeout {
                let [loads, meshes, uploads] = counts.map_or([0; 3], |(_, left)| left);
                Err(format!(
                    "Still loading after {:.0} s: {loads} clusters, {meshes} meshes, {uploads} uploads left",
                    timeout.as_secs_f64()
                ))
            } else {
                app.pending_command = Some(Pending::Loaded {
                    from_tick,
                    idle_frames,
                    started,
                    timeout,
                });
                return;
            }
        }
        Pending::Screenshot { path, started } => {
            let frame = ctx.module_mut::<MainRenderer>().take_captured_frame();
            match frame {
                Some(frame) => {
                    // Converting and encoding takes a noticeable part of a second
                    let file = path.clone();
                    let thread = std::thread::spawn(move || {
                        common::image::save_buffer(
                            &file,
                            &frame.to_rgba(),
                            frame.size.x,
                            frame.size.y,
                            common::image::ColorType::Rgba8,
                        )
                        .map_err(|e| e.to_string())
                    });
                    app.pending_command = Some(Pending::Saving { path, thread });
                    return;
                }
                None if started.elapsed() > SCREENSHOT_TIMEOUT => {
                    Err("No frame was rendered for the screenshot".to_string())
                }
                None => {
                    app.pending_command = Some(Pending::Screenshot { path, started });
                    return;
                }
            }
        }
        Pending::Saving { path, thread } => {
            if !thread.is_finished() {
                app.pending_command = Some(Pending::Saving { path, thread });
                return;
            }
            match thread.join() {
                Ok(Ok(())) => Ok(format!("Saved {}", path.display())),
                Ok(Err(e)) => Err(format!("Cannot save {}: {e}", path.display())),
                Err(_) => Err(format!("Saving {} failed", path.display())),
            }
        }
    };
    match result {
        Ok(text) => app.console.print(LineKind::Info, &text),
        Err(text) => app.console.print(LineKind::Error, &text),
    }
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

/// `biomes` are the names `/locate` takes.
pub fn complete(before_cursor: &str, biomes: &[String]) -> Completion {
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
        [command] if is(command, "locate") => biomes.to_vec(),
        [command, _] if is(command, "locate") => vec!["tp".to_string()],
        [command] if is(command, "screenshot") => vec![],
        [command, _] if is(command, "screenshot") => vec!["ui".to_string()],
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
        complete(line, &["forest".to_string(), "taiga".to_string()]).candidates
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
            complete("/f", &[]),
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
            complete("/set ren", &[]),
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
    fn completes_biomes_for_locate() {
        assert_eq!(candidates("/locate "), ["forest", "taiga"]);
        assert_eq!(candidates("/locate ta"), ["taiga"]);
        assert_eq!(candidates("/locate taiga "), ["tp"]);
        assert_eq!(candidates("/screenshot shot "), ["ui"]);
    }

    #[test]
    fn screenshots_go_to_the_screenshots_folder() {
        let dir = MainApp::data_dir().join("screenshots");
        assert_eq!(screenshot_path(Some("tree")), dir.join("tree.png"));
        assert_eq!(screenshot_path(Some("a/b.png")), dir.join("a/b.png"));
        assert_eq!(screenshot_path(Some("/tmp/x.png")), PathBuf::from("/tmp/x.png"));
        assert_eq!(screenshot_path(None).parent(), Some(dir.as_path()));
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
