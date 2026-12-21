use super::common::*;
use crate::game::ui::elements::action_button;

fn crosshair_overlay(ctx: &mut UIScopeContext) {
    container(
        make_static_id!(),
        ctx,
        container_props()
            .layout(
                UILayoutC::column()
                    .with_grow()
                    .with_position(Position::Relative(Vec2::zeros())),
            )
            .callbacks(ui_callbacks().interaction(false)),
        |ctx, ()| {
            expander(make_static_id!(), ctx, 1.0);

            container(
                make_static_id!(),
                ctx,
                container_props()
                    .layout(
                        UILayoutC::new()
                            .with_fixed_size(20.0)
                            .with_align(CrossAlign::Center),
                    )
                    .callbacks(ui_callbacks().interaction(false)),
                |ctx, ()| {
                    // Subtle dark backing for readability against bright sky
                    container(
                        make_static_id!(),
                        ctx,
                        container_props()
                            .layout(
                                UILayoutC::new()
                                    .with_position(Position::Relative(Vec2::new(1.0, 8.0)))
                                    .with_fixed_width(18.0)
                                    .with_fixed_height(4.0),
                            )
                            .callbacks(ui_callbacks().interaction(false))
                            .background(Some(background::solid_color(Color::BLACK.with_alpha(0.55)))),
                        |_, ()| {},
                    );
                    container(
                        make_static_id!(),
                        ctx,
                        container_props()
                            .layout(
                                UILayoutC::new()
                                    .with_position(Position::Relative(Vec2::new(8.0, 1.0)))
                                    .with_fixed_width(4.0)
                                    .with_fixed_height(18.0),
                            )
                            .callbacks(ui_callbacks().interaction(false))
                            .background(Some(background::solid_color(Color::BLACK.with_alpha(0.55)))),
                        |_, ()| {},
                    );

                    // Crisp white center bars
                    container(
                        make_static_id!(),
                        ctx,
                        container_props()
                            .layout(
                                UILayoutC::new()
                                    .with_position(Position::Relative(Vec2::new(2.0, 9.0)))
                                    .with_fixed_width(16.0)
                                    .with_fixed_height(2.0),
                            )
                            .callbacks(ui_callbacks().interaction(false))
                            .background(Some(background::solid_color(Color::WHITE.with_alpha(0.88)))),
                        |_, ()| {},
                    );
                    container(
                        make_static_id!(),
                        ctx,
                        container_props()
                            .layout(
                                UILayoutC::new()
                                    .with_position(Position::Relative(Vec2::new(9.0, 2.0)))
                                    .with_fixed_width(2.0)
                                    .with_fixed_height(16.0),
                            )
                            .callbacks(ui_callbacks().interaction(false))
                            .background(Some(background::solid_color(Color::WHITE.with_alpha(0.88)))),
                        |_, ()| {},
                    );
                },
            );

            expander(make_static_id!(), ctx, 1.0);
        },
    );
}

fn hotbar_slot(local_id: &str, ctx: &mut UIScopeContext, idx: u32, slot: HotbarSlotInfo, is_selected: bool) {
    let border_color = if is_selected {
        Color::from_srgb(1.0, 0.90, 0.45).with_alpha(0.95)
    } else {
        Color::WHITE.with_alpha(0.18)
    };

    container(
        local_id,
        ctx,
        container_props_init((slot, is_selected))
            .layout(
                UILayoutC::new()
                    .with_fixed_width(88.0)
                    .with_fixed_height(68.0)
                    .with_padding(Padding::equal(2.5)),
            )
            .callbacks(ui_callbacks().on_click(Arc::new(
                move |_: &EntityId, ctx: &EngineContext, _: Vec2| {
                    ctx.app().select_hotbar_slot(idx);
                },
            )))
            .background(Some(background::solid_color(border_color)))
            .corner_radius(10.0),
        move |ctx, (slot, is_selected)| {
            let card_bg = if is_selected {
                Color::from_srgba(0.14, 0.17, 0.15, 0.94)
            } else {
                Color::from_srgba(0.05, 0.06, 0.07, 0.84)
            };

            container(
                make_static_id!(),
                ctx,
                container_props_init((slot, is_selected))
                    .layout(
                        UILayoutC::column()
                            .with_grow()
                            .with_padding(Padding::hv(8.0, 6.0)),
                    )
                    .callbacks(ui_callbacks().interaction(false))
                    .background(Some(background::solid_color(card_bg)))
                    .corner_radius(8.0),
                move |ctx, (slot, is_selected)| {
                    container(
                        make_static_id!(),
                        ctx,
                        container_props_init((slot, is_selected))
                            .layout(UILayoutC::row().with_width_grow())
                            .callbacks(ui_callbacks().interaction(false)),
                        move |ctx, (slot, is_selected)| {
                            let key_color = if is_selected {
                                Color::from_srgb(1.0, 0.92, 0.55)
                            } else {
                                Color::from_srgb_gray(0.62)
                            };
                            ui_text(
                                make_static_id!(),
                                ctx,
                                ui_text_props(slot.key)
                                    .callbacks(ui_callbacks().interaction(false))
                                    .style(TextStyle::new().with_color(key_color).with_font_size(14.0))
                                    .wrap(false),
                            );
                            expander(make_static_id!(), ctx, 1.0);
                            container(
                                make_static_id!(),
                                ctx,
                                container_props()
                                    .layout(
                                        UILayoutC::new()
                                            .with_fixed_size(16.0)
                                            .with_align(CrossAlign::Center),
                                    )
                                    .callbacks(ui_callbacks().interaction(false))
                                    .background(Some(background::solid_color(slot.accent)))
                                    .corner_radius(4.0),
                                |_, ()| {},
                            );
                        },
                    );

                    expander(make_static_id!(), ctx, 1.0);

                    let label_color = if is_selected {
                        Color::WHITE
                    } else {
                        Color::from_srgb_gray(0.72)
                    };
                    ui_text(
                        make_static_id!(),
                        ctx,
                        ui_text_props(slot.label)
                            .layout(UILayoutC::new().with_width_grow())
                            .callbacks(ui_callbacks().interaction(false))
                            .style(TextStyle::new().with_color(label_color).with_font_size(16.0))
                            .align(TextHAlign::Center)
                            .wrap(false),
                    );
                },
            );
        },
    );
}

fn hotbar(local_id: &str, ctx: &mut UIScopeContext) {
    container(
        local_id,
        ctx,
        container_props()
            .layout(
                UILayoutC::row()
                    .with_align(CrossAlign::End)
                    .with_padding(Padding::hv(10.0, 8.0)),
            )
            .background(Some(background::solid_color(Color::BLACK.with_alpha(0.58))))
            .corner_radius(14.0),
        |ctx, ()| {
            let selected_idx = ctx.subscribe(&ctx.root_state(&ui_root_states::SELECTED_INVENTORY_ITEM_IDX));

            for (i, slot) in HOTBAR_SLOTS.iter().enumerate() {
                hotbar_slot(
                    &make_static_id!(i),
                    ctx,
                    i as u32,
                    *slot,
                    *selected_idx == i as u32,
                );
                if i + 1 < HOTBAR_SLOTS.len() {
                    width_spacer(&make_static_id!(i), ctx, 8.0);
                }
            }
        },
    );
}

fn health_satiety_panel(local_id: &str, ctx: &mut UIScopeContext) {
    container(
        local_id,
        ctx,
        container_props()
            .layout(UILayoutC::row().with_width_grow().with_align(CrossAlign::End))
            .callbacks(ui_callbacks().interaction(false)),
        |ctx, ()| {
            let player_health = ctx.subscribe(&ctx.root_state(&ui_root_states::PLAYER_HEALTH));
            let player_satiety = ctx.subscribe(&ctx.root_state(&ui_root_states::PLAYER_SATIETY));

            let hp_pct = (player_health.clamp(0.0, 1.0) * 100.0).round() as u32;
            let food_pct = (player_satiety.clamp(0.0, 1.0) * 100.0).round() as u32;

            container(
                make_static_id!(),
                ctx,
                container_props()
                    .layout(
                        UILayoutC::new()
                            .with_fixed_size(108.0)
                            .with_align(CrossAlign::End),
                    )
                    .callbacks(ui_callbacks().interaction(false))
                    .background(Some(backgrounds::health_indicators(
                        *player_health as f32,
                        *player_satiety as f32,
                    ))),
                |_, ()| {},
            );

            width_spacer(make_static_id!(), ctx, 12.0);

            container(
                make_static_id!(),
                ctx,
                container_props_init((hp_pct, food_pct))
                    .layout(
                        UILayoutC::column()
                            .with_align(CrossAlign::End)
                            .with_padding(Padding::hv(12.0, 8.0)),
                    )
                    .callbacks(ui_callbacks().interaction(false))
                    .background(Some(background::solid_color(Color::BLACK.with_alpha(0.52))))
                    .corner_radius(10.0),
                |ctx, (hp_pct, food_pct)| {
                    let hp_color = if hp_pct <= 35 {
                        Color::from_srgb(1.0, 0.42, 0.42)
                    } else {
                        Color::from_srgb(0.96, 0.86, 0.86)
                    };
                    ui_text(
                        make_static_id!(),
                        ctx,
                        ui_text_props(format!("HP   {:>3}%", hp_pct))
                            .callbacks(ui_callbacks().interaction(false))
                            .style(TextStyle::new().with_color(hp_color).with_font_size(16.0))
                            .wrap(false),
                    );
                    height_spacer(make_static_id!(), ctx, 4.0);
                    ui_text(
                        make_static_id!(),
                        ctx,
                        ui_text_props(format!("Food {:>3}%", food_pct))
                            .callbacks(ui_callbacks().interaction(false))
                            .style(
                                TextStyle::new()
                                    .with_color(Color::from_srgb(0.98, 0.86, 0.48))
                                    .with_font_size(16.0),
                            )
                            .wrap(false),
                    );
                },
            );
        },
    );
}

pub fn hud_overlay(ctx: &mut UIScopeContext) {
    let is_in_game = ctx.subscribe(&ctx.root_state(&ui_root_states::IN_GAME_PROCESS));
    let vision_obstructed = ctx.subscribe(&ctx.root_state(&ui_root_states::VISION_OBSTRUCTED));
    let player_health = ctx.subscribe(&ctx.root_state(&ui_root_states::PLAYER_HEALTH));
    let menu_visible = ctx.subscribe(&ctx.root_state(&ui_root_states::MENU_VISIBLE));
    let inventory_visible = ctx.subscribe(&ctx.root_state(&ui_root_states::INVENTORY_VISIBLE));

    let player_dead = *is_in_game && *player_health == 0.0;
    let show_crosshair =
        *is_in_game && !player_dead && !*menu_visible && !*inventory_visible && !*vision_obstructed;

    let color_filter = if player_dead {
        // death
        Color::BLACK.with_alpha(0.9)
    } else {
        Color::TRANSPARENT
    };

    fn on_respawn(_: &EntityId, ctx: &EngineContext, _: Vec2) {
        let app = ctx.app();
        app.respawn_player();
    }

    container(
        make_static_id!(),
        ctx,
        container_props()
            .layout(
                UILayoutC::column()
                    .with_grow()
                    .with_position(Position::Relative(Vec2::zeros())),
            )
            .background(Some(game_effects(
                color_filter,
                1.0 - *player_health as f32,
                *vision_obstructed,
            )))
            .children_props((*vision_obstructed, player_dead)),
        move |ctx, (vision_obstructed, player_dead)| {
            expander(make_static_id!(), ctx, 1.0);

            if player_dead {
                container(
                    make_static_id!(),
                    ctx,
                    container_props().layout(UILayoutC::column().with_grow()),
                    |ctx, ()| {
                        expander(make_static_id!(), ctx, 1.0);
                        ui_text(
                            make_static_id!(),
                            ctx,
                            ui_text_props("YOU DIED")
                                .layout(UILayoutC::row().with_align(CrossAlign::Center))
                                .style(
                                    TextStyle::new()
                                        .with_color(Color::from_srgb(0.92, 0.22, 0.22))
                                        .with_font_size(56.0),
                                )
                                .wrap(false),
                        );
                        height_spacer(make_static_id!(), ctx, 14.0);
                        ui_text(
                            make_static_id!(),
                            ctx,
                            ui_text_props("Your journey ended here.")
                                .layout(UILayoutC::row().with_align(CrossAlign::Center))
                                .style(
                                    TextStyle::new()
                                        .with_color(Color::from_srgb_gray(0.75))
                                        .with_font_size(20.0),
                                )
                                .wrap(false),
                        );
                        height_spacer(make_static_id!(), ctx, 44.0);
                        action_button(
                            make_static_id!(),
                            ctx,
                            CrossAlign::Center,
                            "RESPAWN",
                            Arc::new(on_respawn),
                        );
                        expander(make_static_id!(), ctx, 1.0);
                    },
                );
            } else if vision_obstructed {
                ui_text(
                    make_static_id!(),
                    ctx,
                    ui_text_props("Your vision is obstructed!")
                        .layout(
                            UILayoutC::new()
                                .with_width_grow()
                                .with_padding(Padding::hv(0.0, 24.0)),
                        )
                        .callbacks(ui_callbacks().interaction(false))
                        .style(TextStyle::new().with_font_size(28.0))
                        .align(TextHAlign::Center)
                        .wrap(true),
                );
            }

            expander(make_static_id!(), ctx, 1.0);

            if !player_dead {
                container(
                    make_static_id!(),
                    ctx,
                    container_props().layout(
                        UILayoutC::row()
                            .with_width_grow()
                            .with_padding(Padding::new(24.0, 24.0, 0.0, 20.0)),
                    ),
                    |ctx, ()| {
                        health_satiety_panel(make_static_id!(), ctx);
                        hotbar(make_static_id!(), ctx);
                        expander(make_static_id!(), ctx, 1.0);
                    },
                );
            }
        },
    );

    if show_crosshair {
        crosshair_overlay(ctx);
    }
}
