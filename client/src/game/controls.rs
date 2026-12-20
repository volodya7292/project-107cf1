use crate::game::MainApp;
use common::log;
use engine::event::{WSIEvent, WSIKeyboardInput};
use engine::module::input::Input;
use engine::winit::event::{ElementState, MouseButton};
use engine::winit::keyboard::KeyCode;
use serde::de::IntoDeserializer;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::path::PathBuf;

const FILE_NAME: &str = "controls.yaml";

/// Bindings per action. Each slot triggers the action on its own.
pub const BINDING_SLOTS: usize = 2;

/// Cancels a binding capture. Also opens the menu, so it cannot be bound.
pub const CAPTURE_CANCEL_KEY: KeyCode = KeyCode::Escape;
/// Removes the binding of the captured slot.
pub const CAPTURE_UNBIND_KEY: KeyCode = KeyCode::Backspace;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Action {
    MoveForward,
    MoveBack,
    MoveLeft,
    MoveRight,
    /// Jumps while walking, swims up in water, ascends while flying.
    Jump,
    /// Crouches while walking, descends while flying.
    Down,
    Sprint,
    ToggleFlying,
    PlaceBlock,
    BreakBlock,
    HotbarPrev,
    HotbarNext,
    HotbarSlot1,
    HotbarSlot2,
    HotbarSlot3,
    Inventory,
    DebugInfo,
    Fullscreen,
    /// Saves the frame without the UI, like `/screenshot`.
    Screenshot,
    ToggleStreamPos,
    PrintPosition,
    ToggleCursorGrab,
    /// Time of day runs fast while held.
    FastForwardTime,
    /// Switches to the next kind of weather.
    NextWeather,
}

impl Action {
    pub const COUNT: usize = Self::NextWeather as usize + 1;

    /// Every action once, grouped for the settings view.
    pub const SECTIONS: [(&'static str, &'static [Action]); 5] = [
        (
            "Movement",
            &[
                Self::MoveForward,
                Self::MoveBack,
                Self::MoveLeft,
                Self::MoveRight,
                Self::Jump,
                Self::Down,
                Self::Sprint,
                Self::ToggleFlying,
            ],
        ),
        ("Blocks", &[Self::PlaceBlock, Self::BreakBlock]),
        (
            "Hotbar",
            &[
                Self::HotbarPrev,
                Self::HotbarNext,
                Self::HotbarSlot1,
                Self::HotbarSlot2,
                Self::HotbarSlot3,
            ],
        ),
        (
            "Interface",
            &[
                Self::Inventory,
                Self::DebugInfo,
                Self::Fullscreen,
                Self::Screenshot,
            ],
        ),
        (
            "Debug",
            &[
                Self::ToggleStreamPos,
                Self::PrintPosition,
                Self::ToggleCursorGrab,
                Self::FastForwardTime,
                Self::NextWeather,
            ],
        ),
    ];

    /// Short, so a settings row fits next to two binding buttons; the section names the context.
    pub fn label(self) -> &'static str {
        match self {
            Self::MoveForward => "Forward",
            Self::MoveBack => "Back",
            Self::MoveLeft => "Left",
            Self::MoveRight => "Right",
            Self::Jump => "Jump / Up",
            Self::Down => "Crouch / Down",
            Self::Sprint => "Sprint",
            Self::ToggleFlying => "Fly",
            Self::PlaceBlock => "Place",
            Self::BreakBlock => "Break",
            Self::HotbarPrev => "Previous",
            Self::HotbarNext => "Next",
            Self::HotbarSlot1 => "Slot 1",
            Self::HotbarSlot2 => "Slot 2",
            Self::HotbarSlot3 => "Slot 3",
            Self::Inventory => "Inventory",
            Self::DebugInfo => "Debug Info",
            Self::Fullscreen => "Fullscreen",
            Self::Screenshot => "Screenshot",
            Self::ToggleStreamPos => "Freeze Streaming",
            Self::PrintPosition => "Print Position",
            Self::ToggleCursorGrab => "Cursor Grab",
            Self::FastForwardTime => "Fast Time",
            Self::NextWeather => "Next Weather",
        }
    }

    fn default_bindings(self) -> [Option<Binding>; BINDING_SLOTS] {
        use Binding::{Key, Mouse};
        let (a, b) = match self {
            Self::MoveForward => (Key(KeyCode::KeyW), None),
            Self::MoveBack => (Key(KeyCode::KeyS), None),
            Self::MoveLeft => (Key(KeyCode::KeyA), None),
            Self::MoveRight => (Key(KeyCode::KeyD), None),
            Self::Jump => (Key(KeyCode::Space), None),
            Self::Down => (Key(KeyCode::ControlLeft), None),
            Self::Sprint => (Key(KeyCode::ShiftLeft), None),
            Self::ToggleFlying => (Key(KeyCode::KeyC), None),
            Self::PlaceBlock => (Mouse(MouseButton::Left), None),
            Self::BreakBlock => (Mouse(MouseButton::Right), None),
            Self::HotbarPrev => (Key(KeyCode::KeyQ), None),
            Self::HotbarNext => (Key(KeyCode::KeyE), None),
            Self::HotbarSlot1 => (Key(KeyCode::Digit1), None),
            Self::HotbarSlot2 => (Key(KeyCode::Digit2), None),
            Self::HotbarSlot3 => (Key(KeyCode::Digit3), None),
            Self::Inventory => (Key(KeyCode::Tab), Some(Key(KeyCode::KeyI))),
            Self::DebugInfo => (Key(KeyCode::F3), Some(Key(KeyCode::BracketRight))),
            Self::Fullscreen => (Key(KeyCode::F11), None),
            Self::Screenshot => (Key(KeyCode::F2), None),
            Self::ToggleStreamPos => (Key(KeyCode::KeyL), None),
            Self::PrintPosition => (Key(KeyCode::KeyP), None),
            Self::ToggleCursorGrab => (Key(KeyCode::KeyT), None),
            Self::FastForwardTime => (Key(KeyCode::KeyK), None),
            Self::NextWeather => (Key(KeyCode::KeyN), None),
        };
        [Some(a), b]
    }
}

/// Saved as the `KeyCode` name (`KeyW`), or `Mouse` and the button (`MouseLeft`, `Mouse7`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Binding {
    Key(KeyCode),
    Mouse(MouseButton),
}

impl Serialize for Binding {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let text = match self {
            // Debug gives the variant name, as serde does: all `KeyCode` variants are units
            Self::Key(code) => format!("{code:?}"),
            Self::Mouse(MouseButton::Other(n)) => format!("Mouse{n}"),
            Self::Mouse(button) => format!("Mouse{button:?}"),
        };
        serializer.serialize_str(&text)
    }
}

impl<'de> Deserialize<'de> for Binding {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let text = String::deserialize(deserializer)?;
        let unknown = || serde::de::Error::custom(format!("unknown input \"{text}\""));

        if let Some(button) = text.strip_prefix("Mouse") {
            let button = match button {
                "Left" => MouseButton::Left,
                "Right" => MouseButton::Right,
                "Middle" => MouseButton::Middle,
                "Back" => MouseButton::Back,
                "Forward" => MouseButton::Forward,
                n => MouseButton::Other(n.parse().map_err(|_| unknown())?),
            };
            return Ok(Self::Mouse(button));
        }
        let code: Result<KeyCode, serde::de::value::Error> =
            KeyCode::deserialize(text.as_str().into_deserializer());
        code.map(Self::Key).map_err(|_| unknown())
    }
}

impl Binding {
    /// The binding and whether it was pressed, for key and mouse button events.
    pub fn from_event(event: &WSIEvent) -> Option<(Self, bool)> {
        match event {
            WSIEvent::KeyboardInput {
                input: WSIKeyboardInput::Virtual(Some(code), state, _),
            } => Some((Self::Key(*code), *state == ElementState::Pressed)),
            WSIEvent::MouseInput { state, button } => {
                Some((Self::Mouse(*button), *state == ElementState::Pressed))
            }
            _ => None,
        }
    }

    pub fn is_held(self, input: &Input) -> bool {
        match self {
            Self::Key(code) => input.keyboard().is_key_pressed(code),
            Self::Mouse(button) => input.mouse().is_button_pressed(button),
        }
    }

    pub fn name(self) -> Cow<'static, str> {
        match self {
            Self::Key(code) => key_name(code),
            Self::Mouse(MouseButton::Left) => "LMB".into(),
            Self::Mouse(MouseButton::Right) => "RMB".into(),
            Self::Mouse(MouseButton::Middle) => "MMB".into(),
            Self::Mouse(MouseButton::Back) => "Mouse 4".into(),
            Self::Mouse(MouseButton::Forward) => "Mouse 5".into(),
            Self::Mouse(MouseButton::Other(n)) => format!("Mouse {n}").into(),
        }
    }
}

fn key_name(code: KeyCode) -> Cow<'static, str> {
    let mac = cfg!(target_os = "macos");
    let name = match code {
        KeyCode::ShiftLeft => "L Shift",
        KeyCode::ShiftRight => "R Shift",
        KeyCode::ControlLeft => "L Ctrl",
        KeyCode::ControlRight => "R Ctrl",
        KeyCode::AltLeft if mac => "L Option",
        KeyCode::AltRight if mac => "R Option",
        KeyCode::AltLeft => "L Alt",
        KeyCode::AltRight => "R Alt",
        KeyCode::SuperLeft if mac => "L Cmd",
        KeyCode::SuperRight if mac => "R Cmd",
        KeyCode::SuperLeft => "L Super",
        KeyCode::SuperRight => "R Super",
        KeyCode::CapsLock => "Caps Lock",
        KeyCode::Backquote => "`",
        KeyCode::Minus => "-",
        KeyCode::Equal => "=",
        KeyCode::BracketLeft => "[",
        KeyCode::BracketRight => "]",
        KeyCode::Backslash => "\\",
        KeyCode::Semicolon => ";",
        KeyCode::Quote => "'",
        KeyCode::Comma => ",",
        KeyCode::Period => ".",
        KeyCode::Slash => "/",
        KeyCode::ArrowUp => "Up",
        KeyCode::ArrowDown => "Down",
        KeyCode::ArrowLeft => "Left",
        KeyCode::ArrowRight => "Right",
        _ => {
            let debug = format!("{code:?}");
            let name = if let Some(rest) = debug.strip_prefix("Numpad") {
                format!("Num {rest}")
            } else {
                debug
                    .strip_prefix("Key")
                    .or_else(|| debug.strip_prefix("Digit"))
                    .unwrap_or(&debug)
                    .to_string()
            };
            return name.into();
        }
    };
    name.into()
}

/// Input bindings of all actions, saved in `controls.yaml` in the app data directory.
#[derive(Clone, PartialEq)]
pub struct Controls {
    bindings: [[Option<Binding>; BINDING_SLOTS]; Action::COUNT],
}

impl Default for Controls {
    fn default() -> Self {
        let mut bindings = [[None; BINDING_SLOTS]; Action::COUNT];
        for (_, actions) in Action::SECTIONS {
            for &action in actions {
                bindings[action as usize] = action.default_bindings();
            }
        }
        Self { bindings }
    }
}

impl Controls {
    pub fn bindings(&self, action: Action) -> [Option<Binding>; BINDING_SLOTS] {
        self.bindings[action as usize]
    }

    pub fn is_held(&self, action: Action, input: &Input) -> bool {
        self.bindings(action).iter().flatten().any(|b| b.is_held(input))
    }

    pub fn actions_for(&self, binding: Binding) -> impl Iterator<Item = Action> + '_ {
        Action::SECTIONS
            .iter()
            .flat_map(|(_, actions)| actions.iter().copied())
            .filter(move |&action| self.bindings(action).contains(&Some(binding)))
    }

    /// Binds the slot and unbinds `binding` everywhere else, so one input triggers one action.
    pub fn bind(&mut self, action: Action, slot: usize, binding: Option<Binding>) {
        if let Some(binding) = binding {
            for slots in &mut self.bindings {
                for b in slots.iter_mut().filter(|b| **b == Some(binding)) {
                    *b = None;
                }
            }
        }
        self.bindings[action as usize][slot] = binding;
    }

    fn path() -> PathBuf {
        MainApp::data_dir().join(FILE_NAME)
    }

    /// Reads the bindings; actions missing in the file keep their defaults.
    /// An invalid file is logged and gives the defaults.
    pub fn load() -> Self {
        let path = Self::path();
        let Ok(text) = std::fs::read_to_string(&path) else {
            return Self::default();
        };
        let file: BTreeMap<Action, Vec<Binding>> = match serde_yaml::from_str(&text) {
            Ok(file) => file,
            Err(e) => {
                log::warn!("Invalid {}: {e}", path.display());
                return Self::default();
            }
        };

        let mut controls = Self::default();
        for (action, bindings) in file {
            let mut slots = [None; BINDING_SLOTS];
            for (slot, binding) in slots.iter_mut().zip(bindings) {
                *slot = Some(binding);
            }
            controls.bindings[action as usize] = slots;
        }
        controls
    }

    pub fn save(&self) {
        let file: BTreeMap<Action, Vec<Binding>> = Action::SECTIONS
            .iter()
            .flat_map(|(_, actions)| actions.iter().copied())
            .map(|action| (action, self.bindings(action).into_iter().flatten().collect()))
            .collect();
        let path = Self::path();
        let result = serde_yaml::to_string(&file)
            .map_err(|e| e.to_string())
            .and_then(|text| std::fs::write(&path, text).map_err(|e| e.to_string()));
        if let Err(e) = result {
            log::warn!("Failed to save {}: {e}", path.display());
        }
    }
}

/// What a binding capture does to its slot.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum CaptureResult {
    Cancel,
    Unbind,
    Bind(Binding),
}

/// A rebinding in progress, started from the settings view.
#[derive(Clone, Copy)]
pub struct BindingCapture {
    pub action: Action,
    pub slot: usize,
    /// The first pressed input and its result.
    captured: Option<(Binding, CaptureResult)>,
    released: bool,
}

impl BindingCapture {
    pub fn new(action: Action, slot: usize) -> Self {
        Self {
            action,
            slot,
            captured: None,
            released: false,
        }
    }

    /// Records the first pressed input. Its result is ready once that input is released, so the
    /// release does not click the UI behind the capture overlay. Another press also completes it,
    /// in case the release gets lost (e.g. keys pressed with Cmd on macOS).
    pub fn on_input(&mut self, binding: Binding, pressed: bool) {
        match self.captured {
            Some((captured, _)) => {
                self.released |= pressed || captured == binding;
                return;
            }
            None if !pressed => return,
            None => {}
        }
        let result = match binding {
            Binding::Key(CAPTURE_CANCEL_KEY) => CaptureResult::Cancel,
            Binding::Key(CAPTURE_UNBIND_KEY) => CaptureResult::Unbind,
            _ => CaptureResult::Bind(binding),
        };
        self.captured = Some((binding, result));
    }

    pub fn result(&self) -> Option<CaptureResult> {
        self.captured.filter(|_| self.released).map(|(_, result)| result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_action_is_in_a_section_once() {
        let mut seen = [false; Action::COUNT];
        for (_, actions) in Action::SECTIONS {
            for &action in actions {
                assert!(!seen[action as usize], "{action:?} is listed twice");
                seen[action as usize] = true;
            }
        }
        assert!(seen.iter().all(|s| *s), "an action is missing from SECTIONS");
    }

    #[test]
    fn default_bindings_are_unique() {
        let controls = Controls::default();
        for (_, actions) in Action::SECTIONS {
            for &action in actions {
                for binding in controls.bindings(action).into_iter().flatten() {
                    assert_eq!(
                        controls.actions_for(binding).count(),
                        1,
                        "{binding:?} is bound twice"
                    );
                }
            }
        }
    }

    #[test]
    fn bind_moves_binding_from_other_action() {
        let mut controls = Controls::default();
        let w = Binding::Key(KeyCode::KeyW);
        controls.bind(Action::Jump, 1, Some(w));
        assert_eq!(controls.bindings(Action::MoveForward), [None, None]);
        assert_eq!(controls.bindings(Action::Jump)[1], Some(w));
    }

    #[test]
    fn bindings_round_trip_through_yaml() {
        let mut file = BTreeMap::new();
        file.insert(
            Action::PlaceBlock,
            vec![Binding::Mouse(MouseButton::Other(7)), Binding::Key(KeyCode::KeyF)],
        );
        file.insert(
            Action::Down,
            vec![
                Binding::Mouse(MouseButton::Back),
                Binding::Key(KeyCode::ControlLeft),
            ],
        );
        let text = serde_yaml::to_string(&file).unwrap();
        let parsed: BTreeMap<Action, Vec<Binding>> = serde_yaml::from_str(&text).unwrap();
        assert_eq!(parsed, file);
        assert!(text.contains("place_block:\n- Mouse7\n- KeyF"), "{text}");
    }

    #[test]
    fn unknown_input_is_an_error() {
        assert!(serde_yaml::from_str::<Binding>("KeyNope").is_err());
        assert!(serde_yaml::from_str::<Binding>("MouseNope").is_err());
    }
}
