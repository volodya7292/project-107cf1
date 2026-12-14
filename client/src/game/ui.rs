pub(super) mod actions;
pub mod common;
mod debug_overlay;
mod elements;
mod hud;
mod inventory;
mod main_menu;

use crate::game::ui::{debug_overlay::debug_overlay, hud::hud_overlay, main_menu::main_menu_overlay};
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

            let player_dead = *is_in_game && *player_health == 0.0;
            let cursor_grabbed = !*menu_visible && !player_dead && !*inventory_visible;

            let mut app = ui_ctx.ctx().app();
            app.grab_cursor(&ui_ctx.ctx().window(), cursor_grabbed, ui_ctx.ctx());
        },
        |_, _| {},
    );

    fn on_keyboard(_: &EntityId, ctx: &EngineContext, input: WSIKeyboardInput) {
        let WSIKeyboardInput::Virtual(code, state, _) = input else {
            return;
        };

        if state != ElementState::Pressed {
            return;
        }

        let Some(code) = code else {
            return;
        };

        match code {
            KeyCode::BracketRight | KeyCode::F3 => {
                let app = ctx.app();
                let ui_reactor = app.ui_reactor();
                let debug_info_visible = ui_reactor
                    .root_state(&ui_root_states::DEBUG_INFO_VISIBLE)
                    .unwrap();
                debug_info_visible.update_with(|visible| !*visible);
            }
            KeyCode::Tab | KeyCode::KeyI => {
                let app = ctx.app();
                let ui_reactor = app.ui_reactor();
                let in_game = *ui_reactor
                    .root_state(&ui_root_states::IN_GAME_PROCESS)
                    .unwrap()
                    .value();
                let menu_visible = *ui_reactor
                    .root_state(&ui_root_states::MENU_VISIBLE)
                    .unwrap()
                    .value();
                let player_health = *ui_reactor
                    .root_state(&ui_root_states::PLAYER_HEALTH)
                    .unwrap()
                    .value();
                if in_game && !menu_visible && player_health > 0.0 {
                    let inventory_state = ui_reactor.root_state(&ui_root_states::INVENTORY_VISIBLE).unwrap();
                    inventory_state.update_with(|visible| !*visible);
                }
            }
            KeyCode::KeyQ | KeyCode::KeyE => {
                let mut app = ctx.app();
                let next_slot = {
                    let ui_reactor = app.ui_reactor();
                    let in_game = *ui_reactor
                        .root_state(&ui_root_states::IN_GAME_PROCESS)
                        .unwrap()
                        .value();
                    let menu_visible = *ui_reactor
                        .root_state(&ui_root_states::MENU_VISIBLE)
                        .unwrap()
                        .value();
                    let player_health = *ui_reactor
                        .root_state(&ui_root_states::PLAYER_HEALTH)
                        .unwrap()
                        .value();
                    if in_game && !menu_visible && player_health > 0.0 {
                        let current = *ui_reactor
                            .root_state(&ui_root_states::SELECTED_INVENTORY_ITEM_IDX)
                            .unwrap()
                            .value();
                        let delta: i32 = if code == KeyCode::KeyE { 1 } else { -1 };
                        Some((current as i32 + delta).rem_euclid(HOTBAR_SLOTS.len() as i32) as u32)
                    } else {
                        None
                    }
                };
                if let Some(slot) = next_slot {
                    app.select_hotbar_slot(slot);
                }
            }
            _ => {}
        }
    }

    container(
        make_static_id!(),
        ctx,
        container_props()
            .layout(UILayoutC::new().with_grow())
            .children_props(*in_game_process)
            .callbacks(
                ui_callbacks()
                    .focusable(true)
                    .autofocus(true)
                    .on_keyboard(Arc::new(on_keyboard)),
            ),
        move |ctx, in_game| {
            if in_game {
                hud_overlay(ctx);
                game_inventory_overlay(ctx);
            }
            main_menu_overlay(ctx);
            debug_overlay(ctx);
        },
    );
}
