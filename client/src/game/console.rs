//! The command line, opened in game by typing `/`: the line being edited, its history and the
//! printed output. Enter runs the line and closes it.

pub mod commands;
pub mod params;

use common::log;
use common::utils::StringExt;
use engine::winit::keyboard::KeyCode;
use std::collections::VecDeque;
use std::path::PathBuf;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Typing it in game opens the console, with it as the first character.
pub const OPEN_CHAR: char = '/';

/// Output lines kept.
const MAX_LINES: usize = 200;
/// Output lines shown while the console is open.
const OPEN_VISIBLE_LINES: usize = 14;
/// Output lines shown while it is closed, if printed within `CLOSED_LINE_TIME`.
const CLOSED_VISIBLE_LINES: usize = 6;
const CLOSED_LINE_TIME: Duration = Duration::from_secs(8);
const MAX_HISTORY: usize = 100;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LineKind {
    /// A line that was run.
    Input,
    Info,
    Error,
}

#[derive(Clone, PartialEq, Debug)]
pub struct ConsoleLine {
    pub kind: LineKind,
    pub text: String,
}

/// What the UI shows of the console.
#[derive(Clone, PartialEq, Default)]
pub struct ConsoleView {
    pub open: bool,
    pub input: String,
    /// Caret position in chars.
    pub cursor: usize,
    pub lines: Vec<ConsoleLine>,
}

#[derive(Debug, PartialEq)]
pub enum KeyResult {
    Handled,
    /// The line to run; the console has closed.
    Submit(String),
    Closed,
}

/// What a command that has run still waits for. Until it is over, no line of the commands file runs.
pub enum Pending {
    /// `/wait_loaded`: the world around the player loads.
    Loaded {
        /// World tick the command ran in.
        from_tick: u64,
        /// Frames in a row with nothing left to load.
        idle_frames: u32,
        started: Instant,
        timeout: Duration,
    },
    /// `/screenshot`: the renderer captures a frame.
    Screenshot { path: PathBuf, started: Instant },
    /// `/screenshot`: a thread writes the captured frame to `path`.
    Saving {
        path: PathBuf,
        thread: JoinHandle<Result<(), String>>,
    },
}

#[derive(Default)]
pub struct Console {
    open: bool,
    input: String,
    /// In chars.
    cursor: usize,
    history: Vec<String>,
    /// Index in `history` while going through it, and the line typed before.
    browsing: Option<(usize, String)>,
    lines: VecDeque<(ConsoleLine, Instant)>,
    /// Biomes of the open world, for Tab completion.
    biome_names: Vec<String>,
}

impl Console {
    pub fn is_open(&self) -> bool {
        self.open
    }

    pub fn open(&mut self, input: &str) {
        self.open = true;
        self.set_input(input.to_string());
        self.browsing = None;
    }

    pub fn close(&mut self) {
        self.open = false;
        self.set_input(String::new());
        self.browsing = None;
    }

    fn set_input(&mut self, input: String) {
        self.cursor = input.chars().count();
        self.input = input;
    }

    /// Prints each line of `text`, also to the log.
    pub fn print(&mut self, kind: LineKind, text: &str) {
        let now = Instant::now();
        for line in text.lines() {
            match kind {
                LineKind::Error => log::warn!("console: {line}"),
                _ => log::info!("console: {line}"),
            }
            self.lines.push_back((
                ConsoleLine {
                    kind,
                    text: line.to_string(),
                },
                now,
            ));
        }
        while self.lines.len() > MAX_LINES {
            self.lines.pop_front();
        }
    }

    pub fn set_biome_names(&mut self, names: Vec<String>) {
        self.biome_names = names;
    }

    pub fn clear_output(&mut self) {
        self.lines.clear();
    }

    /// Edits the line with a pressed key and the character it types. `super_key` is Cmd on macOS,
    /// Ctrl elsewhere.
    pub fn on_key(&mut self, key: Option<KeyCode>, ch: Option<char>, super_key: bool) -> KeyResult {
        let n_chars = self.input.chars().count();
        match key {
            Some(KeyCode::Escape) => {
                self.close();
                return KeyResult::Closed;
            }
            Some(KeyCode::Enter | KeyCode::NumpadEnter) => {
                let line = self.input.trim().to_string();
                self.close();
                if line.is_empty() || line == OPEN_CHAR.to_string() {
                    return KeyResult::Closed;
                }
                if self.history.last() != Some(&line) {
                    self.history.push(line.clone());
                    if self.history.len() > MAX_HISTORY {
                        self.history.remove(0);
                    }
                }
                return KeyResult::Submit(line);
            }
            Some(KeyCode::Backspace) if super_key => {
                self.input = self.input.chars().skip(self.cursor).collect();
                self.cursor = 0;
            }
            Some(KeyCode::Backspace) => {
                if self.cursor > 0 {
                    self.cursor -= 1;
                    self.input.remove_at_char(self.cursor);
                }
            }
            Some(KeyCode::Delete) => {
                if self.cursor < n_chars {
                    self.input.remove_at_char(self.cursor);
                }
            }
            Some(KeyCode::ArrowLeft) if super_key => self.cursor = 0,
            Some(KeyCode::ArrowRight) if super_key => self.cursor = n_chars,
            Some(KeyCode::Home) => self.cursor = 0,
            Some(KeyCode::End) => self.cursor = n_chars,
            Some(KeyCode::ArrowLeft) => self.cursor = self.cursor.saturating_sub(1),
            Some(KeyCode::ArrowRight) => self.cursor = (self.cursor + 1).min(n_chars),
            Some(KeyCode::ArrowUp) => self.browse_history(-1),
            Some(KeyCode::ArrowDown) => self.browse_history(1),
            Some(KeyCode::Tab) => self.complete(),
            Some(KeyCode::KeyV) if super_key => self.insert(&clipboard_text()),
            _ => {
                if let Some(ch) = ch.filter(|ch| !ch.is_control() && !super_key) {
                    self.insert(ch.encode_utf8(&mut [0; 4]));
                }
            }
        }
        KeyResult::Handled
    }

    /// Inserts the first line of `text` at the caret.
    fn insert(&mut self, text: &str) {
        let text: String = text
            .lines()
            .next()
            .unwrap_or("")
            .chars()
            .filter(|c| !c.is_control())
            .collect();
        self.input.insert_str_at_char(self.cursor, &text);
        self.cursor += text.chars().count();
    }

    /// `step` -1 goes to the line before, 1 to the one after and finally back to the typed line.
    fn browse_history(&mut self, step: isize) {
        let next = match &self.browsing {
            None if step < 0 => self.history.len().checked_sub(1),
            None => return,
            Some((idx, _)) => idx.checked_add_signed(step),
        };
        match next {
            Some(idx) if idx < self.history.len() => {
                let typed = match self.browsing.take() {
                    Some((_, typed)) => typed,
                    None => self.input.clone(),
                };
                self.browsing = Some((idx, typed));
                self.set_input(self.history[idx].clone());
            }
            // Past the newest line: back to the typed one
            Some(_) => {
                if let Some((_, typed)) = self.browsing.take() {
                    self.set_input(typed);
                }
            }
            // Before the oldest line: stay there
            None => {}
        }
    }

    /// Completes the word before the caret: fully if only one name fits, else as far as all agree.
    fn complete(&mut self) {
        let before: String = self.input.chars().take(self.cursor).collect();
        let after: String = self.input.chars().skip(self.cursor).collect();
        let completion = commands::complete(&before, &self.biome_names);
        let Some(first) = completion.candidates.first() else {
            return;
        };

        let completed = if completion.candidates.len() == 1 {
            format!("{first} ")
        } else {
            let common_len = completion.candidates.iter().fold(first.len(), |len, c| {
                first
                    .bytes()
                    .zip(c.bytes())
                    .take(len)
                    .take_while(|(a, b)| a == b)
                    .count()
            });
            // Typed letters stay as they are when the candidates add nothing
            if common_len <= before.len() - completion.start {
                return;
            }
            first[..common_len].to_string()
        };

        let new_before = format!("{}{completed}", &before[..completion.start]);
        self.cursor = new_before.chars().count();
        self.input = new_before + after.trim_start();
    }

    /// The view at `now`.
    pub fn view(&self, now: Instant) -> ConsoleView {
        let lines: Vec<ConsoleLine> = if self.open {
            let skip = self.lines.len().saturating_sub(OPEN_VISIBLE_LINES);
            self.lines
                .iter()
                .skip(skip)
                .map(|(line, _)| line.clone())
                .collect()
        } else {
            let recent: Vec<_> = self
                .lines
                .iter()
                .rev()
                .take(CLOSED_VISIBLE_LINES)
                .take_while(|(_, time)| now.duration_since(*time) < CLOSED_LINE_TIME)
                .map(|(line, _)| line.clone())
                .collect();
            recent.into_iter().rev().collect()
        };

        ConsoleView {
            open: self.open,
            input: self.input.clone(),
            cursor: self.cursor,
            lines,
        }
    }
}

fn clipboard_text() -> String {
    use clipboard::ClipboardProvider;
    clipboard::ClipboardContext::new()
        .and_then(|mut c| c.get_contents())
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn typed(console: &mut Console, text: &str) {
        for ch in text.chars() {
            console.on_key(None, Some(ch), false);
        }
    }

    fn key(console: &mut Console, key: KeyCode) -> KeyResult {
        console.on_key(Some(key), None, false)
    }

    #[test]
    fn edits_at_the_caret() {
        let mut console = Console::default();
        console.open("/");
        typed(&mut console, "fv 90");
        for _ in 0..4 {
            key(&mut console, KeyCode::ArrowLeft);
        }
        typed(&mut console, "o");
        assert_eq!(console.input, "/fov 90");
        key(&mut console, KeyCode::End);
        key(&mut console, KeyCode::Backspace);
        key(&mut console, KeyCode::Home);
        key(&mut console, KeyCode::Delete);
        assert_eq!(console.input, "fov 9");
        // Control characters, e.g. from Enter in the text of a key, are not typed
        console.on_key(None, Some('\r'), false);
        console.on_key(None, Some('x'), true);
        assert_eq!(console.input, "fov 9");
    }

    #[test]
    fn enter_submits_and_remembers_the_line() {
        let mut console = Console::default();
        console.open("/");
        assert_eq!(key(&mut console, KeyCode::Enter), KeyResult::Closed);
        assert!(!console.is_open());

        for line in ["/fly", "/time noon", "/time noon"] {
            console.open("/");
            typed(&mut console, &line[1..]);
            assert_eq!(
                key(&mut console, KeyCode::Enter),
                KeyResult::Submit(line.to_string())
            );
        }
        assert_eq!(console.history, ["/fly", "/time noon"]);

        console.open("/");
        typed(&mut console, "fo");
        key(&mut console, KeyCode::ArrowUp);
        assert_eq!(console.input, "/time noon");
        key(&mut console, KeyCode::ArrowUp);
        key(&mut console, KeyCode::ArrowUp);
        assert_eq!(console.input, "/fly");
        key(&mut console, KeyCode::ArrowDown);
        key(&mut console, KeyCode::ArrowDown);
        assert_eq!(console.input, "/fo");
        key(&mut console, KeyCode::ArrowDown);
        assert_eq!(console.input, "/fo");
    }

    #[test]
    fn tab_completes_the_word_before_the_caret() {
        let mut console = Console::default();
        console.open("/");
        typed(&mut console, "wea");
        key(&mut console, KeyCode::Tab);
        assert_eq!(console.input, "/weather ");
        typed(&mut console, "c");
        key(&mut console, KeyCode::Tab);
        assert_eq!(console.input, "/weather cl");
        typed(&mut console, "e");
        key(&mut console, KeyCode::Tab);
        assert_eq!(console.input, "/weather clear ");

        // Upper case stays when the candidates add nothing
        console.open("/F");
        key(&mut console, KeyCode::Tab);
        assert_eq!(console.input, "/F");
    }

    #[test]
    fn closed_console_shows_only_recent_lines() {
        let mut console = Console::default();
        console.print(LineKind::Info, "a\nb");
        let now = Instant::now();
        assert_eq!(console.view(now).lines.len(), 2);
        assert!(console.view(now + CLOSED_LINE_TIME).lines.is_empty());

        console.open("/");
        assert_eq!(console.view(now + CLOSED_LINE_TIME).lines.len(), 2);
    }
}
