use crate::game::ui::common::*;

pub fn inventory_slot(
    local_name: &str,
    ctx: &mut UIScopeContext,
    slot_info: Option<HotbarSlotInfo>,
    is_selected: bool,
    on_click: ClickedCallback,
) {
    container(
        local_name,
        ctx,
        container_props_init((slot_info, is_selected)).layout(UILayoutC::new().with_fixed_size(100.0)),
        move |ctx, (slot_info, is_selected)| {
            remember_state!(ctx, hovered, false);

            let on_cursor_enter = {
                let hovered = hovered.state();
                move |_: &EntityId, _: &EngineContext| {
                    hovered.update(true);
                }
            };
            let on_cursor_leave = {
                let hovered = hovered.state();
                move |_: &EntityId, _: &EngineContext| {
                    hovered.update(false);
                }
            };

            let border_color = if is_selected {
                Color::from_srgb(1.0, 0.86, 0.32)
            } else if *hovered {
                if slot_info.is_some() {
                    Color::WHITE.with_alpha(0.75)
                } else {
                    Color::WHITE.with_alpha(0.28)
                }
            } else if slot_info.is_some() {
                Color::WHITE.with_alpha(0.25)
            } else {
                Color::WHITE.with_alpha(0.10)
            };

            let card_bg = if is_selected {
                Color::from_srgba(0.16, 0.19, 0.16, 0.96)
            } else if *hovered && slot_info.is_some() {
                Color::from_srgba(0.12, 0.14, 0.14, 0.94)
            } else if slot_info.is_some() {
                Color::from_srgba(0.08, 0.09, 0.10, 0.90)
            } else {
                Color::from_srgba(0.05, 0.05, 0.06, 0.72)
            };

            let border_width = if is_selected { 3.0 } else { 2.0 };

            container(
                make_static_id!(),
                ctx,
                container_props_init((slot_info, is_selected, card_bg))
                    .layout(
                        UILayoutC::new()
                            .with_grow()
                            .with_padding(Padding::equal(border_width)),
                    )
                    .callbacks(
                        ui_callbacks()
                            .on_click(on_click.clone())
                            .on_cursor_enter(Arc::new(on_cursor_enter))
                            .on_cursor_leave(Arc::new(on_cursor_leave)),
                    )
                    .background(Some(background::solid_color(border_color)))
                    .corner_radius(14.0),
                |ctx, (slot_info, is_selected, card_bg)| {
                    container(
                        make_static_id!(),
                        ctx,
                        container_props_init((slot_info, is_selected))
                            .layout(
                                UILayoutC::column()
                                    .with_grow()
                                    .with_padding(Padding::hv(8.0, 7.0)),
                            )
                            .callbacks(ui_callbacks().interaction(false))
                            .background(Some(background::solid_color(card_bg)))
                            .corner_radius(11.0),
                        |ctx, (slot_info, is_selected)| {
                            if let Some(info) = slot_info {
                                let key_color = if is_selected {
                                    Color::from_srgb(1.0, 0.90, 0.45)
                                } else {
                                    Color::from_srgb_gray(0.60)
                                };
                                ui_text(
                                    make_static_id!(),
                                    ctx,
                                    ui_text_props(info.key)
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
                                                .with_fixed_size(34.0)
                                                .with_align(CrossAlign::Center),
                                        )
                                        .callbacks(ui_callbacks().interaction(false))
                                        .background(Some(background::solid_color(info.accent)))
                                        .corner_radius(8.0),
                                    |_, ()| {},
                                );

                                expander(make_static_id!(), ctx, 1.0);

                                let label_color = if is_selected {
                                    Color::WHITE
                                } else {
                                    Color::from_srgb_gray(0.80)
                                };
                                ui_text(
                                    make_static_id!(),
                                    ctx,
                                    ui_text_props(info.label)
                                        .layout(UILayoutC::new().with_width_grow())
                                        .callbacks(ui_callbacks().interaction(false))
                                        .style(TextStyle::new().with_color(label_color).with_font_size(16.0))
                                        .align(TextHAlign::Center)
                                        .wrap(false),
                                );
                            }
                        },
                    );
                },
            );
        },
    );
}

pub fn inventory_slots(local_name: &str, ctx: &mut UIScopeContext) {
    const ROWS: u32 = 3;
    const COLS: u32 = 5;
    assert_eq!(ROWS * COLS, player::NUM_INTENTORY_ITEM_SLOTS);

    container(
        local_name,
        ctx,
        container_props().layout(UILayoutC::column()),
        |ctx, ()| {
            let selected_idx = ctx.subscribe(&ctx.root_state(&ui_root_states::SELECTED_INVENTORY_ITEM_IDX));

            for i in 0..ROWS {
                let selected = *selected_idx;
                container(
                    &make_static_id!(i),
                    ctx,
                    container_props_init(selected).layout(UILayoutC::row()),
                    move |ctx, selected| {
                        for j in 0..COLS {
                            let item_idx = COLS * i + j;
                            let slot_info = HOTBAR_SLOTS.get(item_idx as usize).copied();

                            inventory_slot(
                                &make_static_id!(j),
                                ctx,
                                slot_info,
                                selected == item_idx,
                                Arc::new(move |_, ctx, _| {
                                    ctx.app().select_hotbar_slot(item_idx);
                                }),
                            );

                            if j < COLS - 1 {
                                width_spacer(&make_static_id!(j), ctx, 12.0);
                            }
                        }
                    },
                );
                if i < ROWS - 1 {
                    height_spacer(&make_static_id!(i), ctx, 12.0);
                }
            }
        },
    );
}

pub fn game_inventory_overlay(ctx: &mut UIScopeContext) {
    let visible = ctx.subscribe(&ctx.root_state(&ui_root_states::INVENTORY_VISIBLE));
    let menu_visible = ctx.subscribe(&ctx.root_state(&ui_root_states::MENU_VISIBLE));
    let player_health = ctx.subscribe(&ctx.root_state(&ui_root_states::PLAYER_HEALTH));

    let inventory_open = *visible && !*menu_visible && *player_health > 0.0;

    remember_state!(ctx, inv_opacity, AnimatedValue::immediate(0.0));

    let inv_opacity_state = inv_opacity.state();
    ctx.descend(
        make_static_id!(),
        inventory_open,
        move |_, open| {
            inv_opacity_state.update_with(move |prev| {
                let mut d = *prev;
                let opacity = if open { 1.0 } else { 0.0 };
                d.retarget(TransitionTarget::new(opacity, 0.12));
                d
            });
        },
        |_, _| {},
    );
    ctx.drive_transition(&inv_opacity);

    container(
        make_static_id!(),
        ctx,
        container_props()
            .layout(
                UILayoutC::column()
                    .with_grow()
                    .with_position(Position::Relative(Vec2::zeros())),
            )
            .background(Some(background::solid_color(Color::BLACK.with_alpha(0.38))))
            .callbacks(ui_callbacks().interaction(inventory_open))
            .opacity(*inv_opacity.current()),
        |ctx, ()| {
            expander(make_static_id!(), ctx, 1.0);
            container(
                make_static_id!(),
                ctx,
                container_props()
                    .layout(
                        UILayoutC::column()
                            .with_align(CrossAlign::Center)
                            .with_padding(Padding::equal(40.0)),
                    )
                    .background(Some(backgrounds::hud_popup(Color::BLACK.with_alpha(0.9))))
                    .corner_radius(28.0),
                |ctx, ()| {
                    ui_text(
                        make_static_id!(),
                        ctx,
                        ui_text_props("Inventory")
                            .style(TextStyle::new().with_color(TAB_TITLE_COLOR).with_font_size(34.0))
                            .wrap(false),
                    );
                    height_spacer(make_static_id!(), ctx, 6.0);
                    ui_text(
                        make_static_id!(),
                        ctx,
                        ui_text_props("Click a slot or press 1-3 / Q / E to select  |  Tab / Esc to close")
                            .style(
                                TextStyle::new()
                                    .with_color(Color::from_srgb_gray(0.68))
                                    .with_font_size(15.0),
                            )
                            .wrap(false),
                    );
                    height_spacer(make_static_id!(), ctx, 22.0);
                    inventory_slots(make_static_id!(), ctx);
                },
            );
            expander(make_static_id!(), ctx, 1.0);
        },
    );
}
