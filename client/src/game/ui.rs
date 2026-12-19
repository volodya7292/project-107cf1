pub(super) mod actions;
pub mod common;
mod console;
mod debug_overlay;
mod elements;
mod hud;
mod inventory;
mod main_menu;

use crate::game::console::ConsoleView;
use crate::game::ui::{
    console::console_overlay, debug_overlay::debug_overlay, hud::hud_overlay, main_menu::main_menu_overlay,
};
use common::*;

pub fn overlay_root(ctx: &mut UIScopeContext, root_entity: EntityId) {
    ctx.request_state(STATE_ENTITY_ID, || root_entity);

    ctx.request_state(&*ui_root_states::DEBUG_INFO, Vec::<String>::new);
    ctx.request_state(&*ui_root_states::DEBUG_INFO_VISIBLE, || false);
    ctx.request_state(&*ui_root_states::FRAMETIME_STATS, FrametimeStats::default);
    ctx.request_state(
        &*ui_root_states::FRAMETIME_TEXT_STATS,
        FrametimeTextStats::default,
    );
    ctx.request_state(&*ui_root_states::MENU_VISIBLE, || true);
    let fullscreen = ctx.ctx().window().fullscreen().is_some();
    ctx.request_state(&*ui_root_states::FULLSCREEN, move || fullscreen);
    ctx.request_state(&*ui_root_states::CURR_MENU_TAB, || "");
    ctx.request_state(&*ui_root_states::WORLD_NAME_LIST, Vec::<String>::new);
    ctx.request_state(&*ui_root_states::ACTIVE_MODAL_VIEWS, Vec::<ModalFn>::new);
    ctx.request_state(&*ui_root_states::PLAYER_HEALTH, || 0.0_f64);
    ctx.request_state(&*ui_root_states::PLAYER_SATIETY, || 0.0_f64);
    ctx.request_state(&*ui_root_states::VISION_OBSTRUCTED, || false);
    ctx.request_state(&*ui_root_states::INVENTORY_VISIBLE, || false);
    ctx.request_state(&*ui_root_states::INVENTORY_ITEMS, Vec::<ItemStack>::new);
    ctx.request_state(&*ui_root_states::SELECTED_INVENTORY_ITEM_IDX, || 0);
    let controls = ctx.ctx().app().controls().clone();
    ctx.request_state(&*ui_root_states::CONTROLS, move || controls);
    ctx.request_state(&*ui_root_states::BINDING_CAPTURE, || None);
    ctx.request_state(&*ui_root_states::CONSOLE, ConsoleView::default);
    ctx.request_state(&*ui_root_states::CONSOLE_OPEN, || false);
    ctx.request_state(&*ui_root_states::SETTINGS_REVISION, || 0_u64);

    let in_game_process_state = ctx.request_state(&*ui_root_states::IN_GAME_PROCESS, || false);
    let in_game_process = ctx.subscribe(&in_game_process_state);

    ctx.descend(
        make_static_id!(),
        (),
        |ui_ctx, ()| {
            let is_in_game = ui_ctx.subscribe(&ui_ctx.root_state(&ui_root_states::IN_GAME_PROCESS));
            let menu_visible = ui_ctx.subscribe(&ui_ctx.root_state(&ui_root_states::MENU_VISIBLE));
            let player_health = ui_ctx.subscribe(&ui_ctx.root_state(&ui_root_states::PLAYER_HEALTH));
            let inventory_visible = ui_ctx.subscribe(&ui_ctx.root_state(&ui_root_states::INVENTORY_VISIBLE));
            let console_open = ui_ctx.subscribe(&ui_ctx.root_state(&ui_root_states::CONSOLE_OPEN));

            let player_dead = *is_in_game && *player_health == 0.0;
            let cursor_grabbed = !*menu_visible && !player_dead && !*inventory_visible && !*console_open;

            let mut app = ui_ctx.ctx().app();
            app.grab_cursor(&ui_ctx.ctx().window(), cursor_grabbed, ui_ctx.ctx());
        },
        |_, _| {},
    );

    container(
        make_static_id!(),
        ctx,
        container_props()
            .layout(UILayoutC::new().with_grow())
            .children_props(*in_game_process),
        move |ctx, in_game| {
            if in_game {
                hud_overlay(ctx);
                game_inventory_overlay(ctx);
                console_overlay(ctx);
            }
            main_menu_overlay(ctx);
            debug_overlay(ctx);
        },
    );
}
