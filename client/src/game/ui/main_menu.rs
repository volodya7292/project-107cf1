mod world_list;

use super::common::*;
use crate::game::controls::{Action, BINDING_SLOTS};
use crate::game::ui::{
    actions::{close_overworld, load_overworld, update_overworlds_list},
    elements::{
        action_button, setting_binding_row, setting_section_header, setting_stepper_row, setting_toggle_row,
    },
    main_menu::world_list::world_selection_list,
};

fn menu_button(local_id: &str, ctx: &mut UIScopeContext, text: &str, on_click: ClickedCallback) {
    fancy_button(
        local_id,
        ctx,
        UILayoutC::new()
            .with_min_width(240.0)
            .with_padding(Padding::hv(12.0, 6.0)),
        StyledString::new(
            text,
            TextStyle::new()
                .with_color(BUTTON_TEXT_COLOR)
                .with_font_size(38.0),
        ),
        on_click,
    );
}

fn main_menu_controls(local_id: &str, ctx: &mut UIScopeContext, curr_tab_state: ReactiveState<&'static str>) {
    let image_source =
        EngineContext::resource_image(&ctx.ctx().scene(), "/textures/main_menu_background.jpg").unwrap();

    ui_image(
        local_id,
        ctx,
        UIImageProps {
            layout: UILayoutC::column()
                .with_width(Sizing::Preferred(400.0))
                .with_height(Sizing::Grow(1.0))
                .with_padding(Padding::equal(30.0)),
            source: Some(ImageSource::Data(image_source)),
            fitness: ImageFitness::Cover,
            ..Default::default()
        },
        move |ctx, ()| {
            let is_in_game = ctx.subscribe(&ctx.root_state(&ui_root_states::IN_GAME_PROCESS));

            expander(make_static_id!(), ctx, 1.0);

            if !*is_in_game {
                world_selection_list(make_static_id!(), ctx);
            }

            height_spacer(make_static_id!(), ctx, 30.0);

            if *is_in_game {
                menu_button(
                    make_static_id!(),
                    ctx,
                    "CONTINUE",
                    Arc::new(move |_: &EntityId, ctx: &EngineContext, _| {
                        ctx.app().show_main_menu(false);
                    }),
                );
            } else {
                let curr_tab_state2 = curr_tab_state.clone();
                menu_button(
                    make_static_id!(),
                    ctx,
                    "NEW OVERWORLD",
                    Arc::new(move |_: &EntityId, _ctx: &EngineContext, _| {
                        curr_tab_state2.update(TAB_WORLD_CREATION);
                    }),
                );
            }
            height_spacer(make_static_id!(), ctx, 30.0);

            let curr_tab_state2 = curr_tab_state.clone();
            menu_button(
                make_static_id!(),
                ctx,
                "SETTINGS",
                Arc::new(move |_: &EntityId, _ctx: &EngineContext, _| {
                    curr_tab_state2.update(TAB_SETTINGS);
                }),
            );
            height_spacer(make_static_id!(), ctx, 30.0);

            if *is_in_game {
                menu_button(
                    make_static_id!(),
                    ctx,
                    "EXIT OVERWORLD",
                    Arc::new(|_: &EntityId, ctx: &EngineContext, _| {
                        close_overworld(ctx);
                    }),
                );
            } else {
                menu_button(
                    make_static_id!(),
                    ctx,
                    "EXIT",
                    Arc::new(|_: &EntityId, ctx: &EngineContext, _| ctx.request_stop()),
                );
            }

            height_spacer(make_static_id!(), ctx, 100.0);
        },
    );
}

const TAB_WORLD_CREATION: &str = "world_creation";
const TAB_SETTINGS: &str = "settings";
const TABS: [&str; 2] = [TAB_WORLD_CREATION, TAB_SETTINGS];

fn tab_name(tab_id: &str) -> &'static str {
    match tab_id {
        TAB_WORLD_CREATION => "New Overworld",
        TAB_SETTINGS => "Settings",
        _ => "",
    }
}

fn world_creation_view(local_id: &str, ctx: &mut UIScopeContext) {
    container(
        local_id,
        ctx,
        container_props().layout(UILayoutC::column().with_grow()),
        |ctx, ()| {
            remember_state!(ctx, name, "world".to_string());
            remember_state!(ctx, seed, rand::random::<u64>().to_string());
            remember_state!(ctx, error, "".to_string());

            let name_state = name.state();
            let seed_state = seed.state();
            let error_state = error.state();
            let on_proceed = move |_: &EntityId, ctx: &EngineContext, _: Vec2| {
                let mut app = ctx.app();
                let overworld_name = name_state.value();

                if MainApp::make_world_path(&overworld_name).exists() {
                    error_state.update(format!(
                        "Overworld with name \"{}\" already exists!",
                        overworld_name
                    ));
                } else {
                    app.create_overworld(&overworld_name, &seed_state.value());
                    drop(app);
                    update_overworlds_list(ctx);
                    load_overworld(ctx, &overworld_name);
                }
            };

            fancy_text_input(
                make_static_id!(),
                ctx,
                FancyTextInputProps {
                    label: "Name".to_string(),
                    layout: UILayoutC::new().with_width_grow().with_max_width(300.0),
                    multiline: false,
                    text_state: name.state(),
                    style: TextStyle::new().with_font_size(20.0),
                },
            );
            height_spacer(make_static_id!(), ctx, 30.0);
            fancy_text_input(
                make_static_id!(),
                ctx,
                FancyTextInputProps {
                    label: "Seed".to_string(),
                    layout: UILayoutC::new().with_width_grow().with_max_width(300.0),
                    multiline: false,
                    text_state: seed.state(),
                    style: TextStyle::new().with_font_size(20.0),
                },
            );
            expander(make_static_id!(), ctx, 1.0);
            ui_text(
                make_static_id!(),
                ctx,
                ui_text_props(error.clone())
                    .layout(UILayoutC::new().with_width_grow().with_align(CrossAlign::End))
                    .align(TextHAlign::Right)
                    .style(TextStyle::new().with_color(Color::DARK_RED).with_font_size(20.0))
                    .wrap(true),
            );
            height_spacer(make_static_id!(), ctx, 10.0);
            action_button(
                make_static_id!(),
                ctx,
                CrossAlign::End,
                "> PROCEED",
                Arc::new(on_proceed),
            );
        },
    );
}

/// Selectable scene render scales.
const RENDER_SCALE_STEPS: [f32; 5] = [0.25, 1.0 / 3.0, 0.5, 0.75, 1.0];

fn render_scale_step(current: f32, up: bool) -> f32 {
    let idx = RENDER_SCALE_STEPS
        .iter()
        .position(|s| (s - current).abs() < 1e-3)
        .unwrap_or(RENDER_SCALE_STEPS.len() - 1);
    let next = if up {
        (idx + 1).min(RENDER_SCALE_STEPS.len() - 1)
    } else {
        idx.saturating_sub(1)
    };
    RENDER_SCALE_STEPS[next]
}

fn settings_view(local_id: &str, ctx: &mut UIScopeContext) {
    fn stepper_setting<T: Clone + PartialEq + Send + Sync + 'static>(
        local_id: &str,
        ctx: &mut UIScopeContext,
        label: &str,
        state: ReactiveState<T>,
        value_text: String,
        step_dec: impl Fn(&mut MainApp, &EngineContext) -> T + Send + Sync + 'static,
        step_inc: impl Fn(&mut MainApp, &EngineContext) -> T + Send + Sync + 'static,
    ) {
        let dec_state = state.clone();
        let on_dec = Arc::new(move |_: &EntityId, ctx: &EngineContext, _: Vec2| {
            let actual = {
                let mut app = ctx.app();
                step_dec(&mut app, ctx)
            };
            dec_state.update(actual);
        });
        let on_inc = Arc::new(move |_: &EntityId, ctx: &EngineContext, _: Vec2| {
            let actual = {
                let mut app = ctx.app();
                step_inc(&mut app, ctx)
            };
            state.update(actual);
        });
        setting_stepper_row(local_id, ctx, label, value_text, on_dec, on_inc);
    }

    scrollable_container(
        local_id,
        ctx,
        // Right padding keeps the rows clear of the scroll bar
        container_props().layout(UILayoutC::column().with_grow().with_padding(Padding {
            right: 14.0,
            ..Padding::ZERO
        })),
        |ctx, ()| {
            let (init_fov, init_sens, init_bobbing, init_render_dist, init_ui_scale) = {
                let app = ctx.ctx().app();
                (
                    app.fov_degrees(),
                    app.mouse_sensitivity(),
                    app.head_bobbing_enabled(),
                    app.render_distance(),
                    app.ui_scale(),
                )
            };
            let init_render_scale = MainApp::render_scale(ctx.ctx());
            let init_vsync = MainApp::vsync(ctx.ctx());
            let fullscreen = *ctx.subscribe(&ctx.root_state(&ui_root_states::FULLSCREEN));

            remember_state!(ctx, fov_degrees, init_fov);
            remember_state!(ctx, mouse_sensitivity, init_sens);
            remember_state!(ctx, head_bobbing, init_bobbing);
            remember_state!(ctx, render_distance, init_render_dist);
            remember_state!(ctx, ui_scale, init_ui_scale);
            remember_state!(ctx, render_scale, init_render_scale);
            remember_state!(ctx, vsync, init_vsync);

            stepper_setting(
                make_static_id!(),
                ctx,
                "Field of View (FOV)",
                fov_degrees.state(),
                format!("{:.0}°", *fov_degrees),
                |app, _| {
                    app.set_fov_degrees((app.fov_degrees() - 5.0).max(40.0));
                    app.fov_degrees()
                },
                |app, _| {
                    app.set_fov_degrees((app.fov_degrees() + 5.0).min(120.0));
                    app.fov_degrees()
                },
            );

            height_spacer(make_static_id!(), ctx, 10.0);

            stepper_setting(
                make_static_id!(),
                ctx,
                "Mouse Sensitivity",
                mouse_sensitivity.state(),
                format!("{:.1}x", *mouse_sensitivity),
                |app, _| {
                    let next = (((app.mouse_sensitivity() - 0.1) * 10.0).round() / 10.0).max(0.1);
                    app.set_mouse_sensitivity(next);
                    app.mouse_sensitivity()
                },
                |app, _| {
                    let next = (((app.mouse_sensitivity() + 0.1) * 10.0).round() / 10.0).min(5.0);
                    app.set_mouse_sensitivity(next);
                    app.mouse_sensitivity()
                },
            );

            height_spacer(make_static_id!(), ctx, 10.0);

            let bobbing_state = head_bobbing.state();
            let on_bobbing_toggle = Arc::new(move |_: &EntityId, ctx: &EngineContext, _: Vec2| {
                let actual = {
                    let mut app = ctx.app();
                    let next = !app.head_bobbing_enabled();
                    app.set_head_bobbing_enabled(next);
                    app.head_bobbing_enabled()
                };
                bobbing_state.update(actual);
            });

            setting_toggle_row(
                make_static_id!(),
                ctx,
                "Head Bobbing",
                *head_bobbing,
                on_bobbing_toggle,
            );

            height_spacer(make_static_id!(), ctx, 10.0);

            stepper_setting(
                make_static_id!(),
                ctx,
                "Render Distance",
                render_distance.state(),
                format!("{}", *render_distance),
                |app, ctx| {
                    app.set_render_distance(app.render_distance().saturating_sub(32).max(64), ctx);
                    app.render_distance()
                },
                |app, ctx| {
                    app.set_render_distance(app.render_distance().saturating_add(32).min(1024), ctx);
                    app.render_distance()
                },
            );

            height_spacer(make_static_id!(), ctx, 10.0);

            stepper_setting(
                make_static_id!(),
                ctx,
                "Render Resolution",
                render_scale.state(),
                format!("{:.0}%", *render_scale * 100.0),
                |_, ctx| {
                    MainApp::set_render_scale(render_scale_step(MainApp::render_scale(ctx), false), ctx);
                    MainApp::render_scale(ctx)
                },
                |_, ctx| {
                    MainApp::set_render_scale(render_scale_step(MainApp::render_scale(ctx), true), ctx);
                    MainApp::render_scale(ctx)
                },
            );

            height_spacer(make_static_id!(), ctx, 10.0);

            let vsync_state = vsync.state();
            let on_vsync_toggle = Arc::new(move |_: &EntityId, ctx: &EngineContext, _: Vec2| {
                MainApp::set_vsync(!MainApp::vsync(ctx), ctx);
                vsync_state.update(MainApp::vsync(ctx));
            });
            setting_toggle_row(make_static_id!(), ctx, "VSync", *vsync, on_vsync_toggle);

            height_spacer(make_static_id!(), ctx, 10.0);

            // The FULLSCREEN root state follows the window, so this needs no local state
            let on_fullscreen_toggle = Arc::new(move |_: &EntityId, ctx: &EngineContext, _: Vec2| {
                MainApp::set_fullscreen(&ctx.window(), !fullscreen);
            });
            setting_toggle_row(
                make_static_id!(),
                ctx,
                "Fullscreen",
                fullscreen,
                on_fullscreen_toggle,
            );

            height_spacer(make_static_id!(), ctx, 10.0);

            stepper_setting(
                make_static_id!(),
                ctx,
                "UI Scale",
                ui_scale.state(),
                format!("{:.0}%", (*ui_scale * 100.0).round()),
                |app, ctx| {
                    app.set_ui_scale((app.ui_scale() - 0.05).max(0.75), ctx);
                    app.ui_scale()
                },
                |app, ctx| {
                    app.set_ui_scale((app.ui_scale() + 0.05).min(1.50), ctx);
                    app.ui_scale()
                },
            );

            height_spacer(make_static_id!(), ctx, 30.0);
            controls_settings(make_static_id!(), ctx);
        },
    );
}

fn controls_settings(local_id: &str, ctx: &mut UIScopeContext) {
    container(
        local_id,
        ctx,
        container_props().layout(UILayoutC::column().with_width_grow()),
        |ctx, ()| {
            let controls = ctx.subscribe(&ctx.root_state(&ui_root_states::CONTROLS));

            container(
                make_static_id!(),
                ctx,
                container_props().layout(UILayoutC::row().with_width_grow()),
                |ctx, ()| {
                    ui_text(
                        make_static_id!(),
                        ctx,
                        ui_text_props("Controls")
                            .layout(UILayoutC::new().with_align(CrossAlign::Center))
                            .style(TextStyle::new().with_color(TAB_TITLE_COLOR).with_font_size(28.0))
                            .wrap(false),
                    );
                    expander(make_static_id!(), ctx, 1.0);
                    fancy_button(
                        make_static_id!(),
                        ctx,
                        UILayoutC::new()
                            .with_padding(Padding::hv(14.0, 6.0))
                            .with_align(CrossAlign::Center),
                        StyledString::new(
                            "RESET",
                            TextStyle::new()
                                .with_color(BUTTON_TEXT_COLOR)
                                .with_font_size(20.0),
                        ),
                        Arc::new(|_: &EntityId, ctx: &EngineContext, _| ctx.app().reset_controls()),
                    );
                },
            );
            ui_text(
                make_static_id!(),
                ctx,
                ui_text_props("Click a binding, then press a key or mouse button.")
                    .layout(UILayoutC::new().with_width_grow())
                    .style(
                        TextStyle::new()
                            .with_color(Color::grayscale(0.7))
                            .with_font_size(16.0),
                    )
                    .wrap(true),
            );

            for (section, actions) in Action::SECTIONS {
                height_spacer(&make_static_id!(section), ctx, 14.0);
                setting_section_header(&make_static_id!(section), ctx, section);

                for &action in actions {
                    height_spacer(&make_static_id!(action.label()), ctx, 6.0);
                    let bindings = controls
                        .bindings(action)
                        .iter()
                        .map(|b| b.map(|b| b.name().into_owned()))
                        .collect();
                    let on_click = (0..BINDING_SLOTS)
                        .map(|slot| -> ClickedCallback {
                            Arc::new(move |_: &EntityId, ctx: &EngineContext, _| {
                                ctx.app().start_binding_capture(action, slot);
                            })
                        })
                        .collect();
                    setting_binding_row(
                        &make_static_id!(action.label()),
                        ctx,
                        action.label(),
                        bindings,
                        on_click,
                    );
                }
            }
        },
    );
}

/// Covers the screen while a binding is captured, so the captured click hits nothing behind it.
fn binding_capture_overlay(local_id: &str, ctx: &mut UIScopeContext, action_label: &'static str) {
    container(
        local_id,
        ctx,
        container_props_init(action_label)
            .layout(
                UILayoutC::column()
                    .with_position(Position::Relative(Vec2::zeros()))
                    .with_grow(),
            )
            .background(Some(background::solid_color(Color::BLACK.with_alpha(0.6)))),
        |ctx, action_label| {
            expander(make_static_id!(), ctx, 1.0);
            container(
                make_static_id!(),
                ctx,
                container_props_init(action_label)
                    .layout(
                        UILayoutC::column()
                            .with_width(Sizing::FitContent)
                            .with_height(Sizing::FitContent)
                            .with_padding(Padding::equal(24.0))
                            .with_align(CrossAlign::Center),
                    )
                    .background(Some(background::solid_color(Color::BLACK)))
                    .corner_radius(10.0),
                |ctx, action_label| {
                    ui_text(
                        make_static_id!(),
                        ctx,
                        ui_text_props(format!("Press a key or mouse button for \"{action_label}\""))
                            .style(TextStyle::new().with_color(TEXT_COLOR).with_font_size(24.0))
                            .wrap(false),
                    );
                    height_spacer(make_static_id!(), ctx, 10.0);
                    ui_text(
                        make_static_id!(),
                        ctx,
                        ui_text_props("Esc: cancel  |  Backspace: unbind")
                            .style(
                                TextStyle::new()
                                    .with_color(Color::grayscale(0.7))
                                    .with_font_size(18.0),
                            )
                            .wrap(false),
                    );
                },
            );
            expander(make_static_id!(), ctx, 1.0);
        },
    );
}

fn navigation_view(local_id: &str, ctx: &mut UIScopeContext, tab_id: &'static str) {
    let image_source =
        EngineContext::resource_image(&ctx.ctx().scene(), "/textures/main_menu_background.jpg").unwrap();

    if !TABS.into_iter().any(|v| v == tab_id) {
        return;
    }

    ui_image(
        local_id,
        ctx,
        ui_image_props()
            .layout(UILayoutC::column().with_grow().with_padding(Padding::equal(30.0)))
            .source(ImageSource::Data(image_source))
            .fitness(ImageFitness::Cover)
            .children_props((tab_id,)),
        move |ctx, &(tab_id,)| {
            ui_text(
                make_static_id!(),
                ctx,
                ui_text_props(tab_name(tab_id))
                    .style(TextStyle::new().with_color(TAB_TITLE_COLOR).with_font_size(30.0)),
            );
            height_spacer(make_static_id!(), ctx, 30.0);
            match tab_id {
                TAB_WORLD_CREATION => {
                    world_creation_view(make_static_id!(), ctx);
                }
                TAB_SETTINGS => {
                    settings_view(make_static_id!(), ctx);
                }
                _ => {}
            }
            height_spacer(make_static_id!(), ctx, 100.0);
        },
    );
}

pub fn main_menu_overlay(ctx: &mut UIScopeContext) {
    let active_modal_views_state = ctx.root_state(&ui_root_states::ACTIVE_MODAL_VIEWS);

    ctx.once(make_static_id!(), |ctx| {
        ctx.ctx().dispatch_callback(|ctx, _| {
            update_overworlds_list(ctx);
        });
    });

    let player_health = ctx.subscribe(&ctx.root_state(&ui_root_states::PLAYER_HEALTH));
    let is_in_game = ctx.subscribe(&ctx.root_state(&ui_root_states::IN_GAME_PROCESS));

    let menu_visible = {
        let menu_visible = ctx.subscribe(&ctx.root_state(&ui_root_states::MENU_VISIBLE));
        let death_screen_visible = *is_in_game && *player_health == 0.0;
        *menu_visible && !death_screen_visible
    };

    remember_state!(ctx, menu_opacity, AnimatedValue::immediate(0.0));

    let menu_opacity_state = menu_opacity.state();
    ctx.descend(
        make_static_id!(),
        menu_visible,
        move |_, menu_visible| {
            menu_opacity_state.update_with(move |prev| {
                let mut d = *prev;
                let opacity = if menu_visible { 1.0 } else { 0.0 };
                d.retarget(TransitionTarget::new(opacity, 0.07));
                d
            });
        },
        |_, _| {},
    );
    ctx.drive_transition(&menu_opacity);

    container(
        make_static_id!(),
        ctx,
        container_props()
            .layout(
                UILayoutC::row()
                    .with_position(Position::Relative(Vec2::zeros()))
                    .with_grow(),
            )
            .background(Some(background::solid_color(Color::BLACK.with_alpha(0.6))))
            .opacity(*menu_opacity.current())
            .callbacks(ui_callbacks().interaction(menu_visible)),
        move |ctx, ()| {
            let curr_nav_view = ctx.subscribe(&ctx.root_state(&ui_root_states::CURR_MENU_TAB));

            expander(make_static_id!(), ctx, 0.2);

            main_menu_controls(make_static_id!(), ctx, curr_nav_view.state());
            width_spacer(make_static_id!(), ctx, 50.0);

            container(
                make_static_id!(),
                ctx,
                container_props_init((*curr_nav_view,)).layout(
                    UILayoutC::new()
                        .with_width(Sizing::Grow(1.5))
                        .with_height(Sizing::Grow(1.0)),
                ),
                move |ctx, (tab_id,)| {
                    navigation_view(make_static_id!(), ctx, tab_id);
                },
            );

            expander(make_static_id!(), ctx, 1.0);
        },
    );

    let active_modal_views = ctx.subscribe(&active_modal_views_state);

    for modal_fn in active_modal_views.iter().cloned() {
        container(
            "modal_wrapper",
            ctx,
            container_props()
                .layout(
                    UILayoutC::column()
                        .with_position(Position::Relative(Vec2::new(0.0, 0.0)))
                        .with_grow(),
                )
                .background(Some(background::solid_color(Color::BLACK.with_alpha(0.4)))),
            move |ctx, ()| {
                let modal_fn = modal_fn.clone();
                expander(make_static_id!(), ctx, 1.0);
                container(
                    make_static_id!(),
                    ctx,
                    container_props().layout(
                        UILayoutC::new()
                            .with_width(Sizing::FitContent)
                            .with_height(Sizing::FitContent)
                            .with_align(CrossAlign::Center),
                    ),
                    move |ctx, ()| {
                        modal_fn(ctx);
                    },
                );
                expander(make_static_id!(), ctx, 1.0);
            },
        );
    }

    let binding_capture = ctx.subscribe(&ctx.root_state(&ui_root_states::BINDING_CAPTURE));
    if let Some(action_label) = *binding_capture {
        binding_capture_overlay(make_static_id!(), ctx, action_label);
    }
}
