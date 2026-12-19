pub use crate::game::ui::inventory::game_inventory_overlay;
pub use crate::game::{EngineCtxGameExt, MainApp};
pub use crate::rendering::ui::backgrounds::game_effects;
pub use crate::rendering::ui::container::{
    ContainerProps, background, container, container_props, container_props_init, expander, height_spacer,
    width_spacer,
};
pub use crate::rendering::ui::fancy_button::fancy_button;
pub use crate::rendering::ui::fancy_text_input::{FancyTextInputProps, fancy_text_input};
pub use crate::rendering::ui::image::reactive::{UIImageProps, ui_image, ui_image_props};
pub use crate::rendering::ui::image::{ImageFitness, ImageSource};
pub use crate::rendering::ui::scrollable_container::scrollable_container;
pub use crate::rendering::ui::text::reactive::{ui_text, ui_text_props};
pub use crate::rendering::ui::{STATE_ENTITY_ID, backgrounds, ui_callbacks};
pub use base::overworld::item::ItemStack;
pub use base::player;
pub use common::glm::Vec2;
pub use common::make_static_id;
pub use common::types::CmpArc;
pub use engine::ecs::component::simple_text::{StyledString, TextHAlign, TextStyle};
pub use engine::ecs::component::ui::{
    ClickedCallback, CrossAlign, FlowAlign, Padding, Position, Sizing, UILayoutC,
};
pub use engine::module::ui::color::Color;
pub use engine::module::ui::reactive::{ReactiveState, UIReactor, UIScopeContext};
pub use engine::utils::transition::{AnimatedValue, TransitionTarget};
pub use engine::{EngineContext, remember_state};
pub use entity_data::EntityId;
pub use std::sync::Arc;

pub type ModalFn = CmpArc<dyn Fn(&mut UIScopeContext) + Send + Sync + 'static>;

pub const FRAMETIME_GRAPH_SAMPLES: usize = 128;

#[derive(Clone, Copy, PartialEq)]
pub struct FrametimeTextStats {
    pub current_ms: f32,
    pub fps: f32,
    pub p50_ms: f32,
    pub p95_ms: f32,
    pub p99_ms: f32,
    pub max_ms: f32,
}

impl Default for FrametimeTextStats {
    fn default() -> Self {
        Self {
            current_ms: 0.0,
            fps: 0.0,
            p50_ms: 0.0,
            p95_ms: 0.0,
            p99_ms: 0.0,
            max_ms: 25.0,
        }
    }
}

#[derive(Clone, PartialEq)]
pub struct FrametimeStats {
    pub text: FrametimeTextStats,
    pub sample_count: u32,
    pub packed_samples: [u32; FRAMETIME_GRAPH_SAMPLES / 4],
}

impl Default for FrametimeStats {
    fn default() -> Self {
        Self {
            text: FrametimeTextStats::default(),
            sample_count: 0,
            packed_samples: [0; FRAMETIME_GRAPH_SAMPLES / 4],
        }
    }
}

pub mod ui_root_states {
    use super::{FrametimeStats, FrametimeTextStats, ModalFn};
    use crate::game::console::ConsoleView;
    use crate::game::controls::Controls;
    use base::overworld::item::ItemStack;
    use engine::module::ui::reactive::StateId;
    use lazy_static::lazy_static;

    lazy_static! {
        pub static ref DEBUG_INFO: StateId<Vec<String>> = "debug_info".into();
        pub static ref DEBUG_INFO_VISIBLE: StateId<bool> = "debug_info_visible".into();
        pub static ref FRAMETIME_STATS: StateId<FrametimeStats> = "frametime_stats".into();
        pub static ref FRAMETIME_TEXT_STATS: StateId<FrametimeTextStats> = "frametime_text_stats".into();
        pub static ref MENU_VISIBLE: StateId<bool> = "menu_visible".into();
        /// Mirrors the window state, also when it changes outside the settings (F11, OS controls).
        pub static ref FULLSCREEN: StateId<bool> = "fullscreen".into();
        pub static ref ACTIVE_MODAL_VIEWS: StateId<Vec<ModalFn>> = "curr_modal_view".into();
        pub static ref CURR_MENU_TAB: StateId<&'static str> = "curr_menu_tab".into();
        pub static ref IN_GAME_PROCESS: StateId<bool> = "in_game_process".into();
        pub static ref VISION_OBSTRUCTED: StateId<bool> = "vision_obstructed".into();
        pub static ref PLAYER_HEALTH: StateId<f64> = "player_health".into();
        pub static ref PLAYER_SATIETY: StateId<f64> = "player_satiety".into();
        pub static ref WORLD_NAME_LIST: StateId<Vec<String>> = "world_name_list".into();
        pub static ref INVENTORY_VISIBLE: StateId<bool> = "inventory_visible".into();
        pub static ref INVENTORY_ITEMS: StateId<Vec<ItemStack>> = "inventory_items".into();
        pub static ref SELECTED_INVENTORY_ITEM_IDX: StateId<u32> = "selected_inventory_item_idx".into();
        pub static ref CONTROLS: StateId<Controls> = "controls".into();
        /// Label of the action whose binding is being captured.
        pub static ref BINDING_CAPTURE: StateId<Option<&'static str>> = "binding_capture".into();
        pub static ref CONSOLE: StateId<ConsoleView> = "console".into();
        pub static ref CONSOLE_OPEN: StateId<bool> = "console_open".into();
        /// Changes with every setting, so the settings view reads them again.
        pub static ref SETTINGS_REVISION: StateId<u64> = "settings_revision".into();
    }
}

pub const TAB_TITLE_COLOR: Color = Color::rgb(0.5, 1.8, 0.5);
// const BUTTON_TEXT_COLOR: Color = Color::rgb(3.0, 6.0, 3.0);
pub const BUTTON_TEXT_COLOR: Color = Color::rgb(0.9, 2.0, 0.9);
pub const TEXT_COLOR: Color = Color::grayscale(0.9);

#[derive(Copy, Clone, PartialEq)]
pub struct HotbarSlotInfo {
    pub key: &'static str,
    pub label: &'static str,
    pub accent: Color,
}

pub const HOTBAR_SLOTS: [HotbarSlotInfo; 3] = [
    HotbarSlotInfo {
        key: "1",
        label: "Block",
        accent: Color::rgb(0.36, 0.72, 0.34),
    },
    HotbarSlotInfo {
        key: "2",
        label: "Glow",
        accent: Color::rgb(0.95, 0.74, 0.22),
    },
    HotbarSlotInfo {
        key: "3",
        label: "Water",
        accent: Color::rgb(0.24, 0.62, 0.92),
    },
];
