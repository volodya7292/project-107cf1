use super::common::*;

const COL_P50: Color = Color::from_srgb_u8(66, 214, 245);
const COL_P95: Color = Color::from_srgb_u8(250, 184, 46);
const COL_P99: Color = Color::from_srgb_u8(250, 71, 97);

fn frametime_legend_item(
    local_id: &str,
    ctx: &mut UIScopeContext,
    label: &'static str,
    value_ms: f32,
    color: Color,
) {
    container(
        local_id,
        ctx,
        container_props_init(value_ms)
            .layout(UILayoutC::row().with_align(CrossAlign::Center))
            .callbacks(ui_callbacks().interaction(false)),
        move |ctx, value_ms| {
            container(
                make_static_id!(),
                ctx,
                container_props()
                    .layout(UILayoutC::new().with_fixed_width(10.0).with_fixed_height(3.0))
                    .callbacks(ui_callbacks().interaction(false))
                    .background(Some(background::solid_color(color)))
                    .corner_radius(1.5),
                |_, ()| {},
            );
            width_spacer(make_static_id!(), ctx, 5.0);
            ui_text(
                make_static_id!(),
                ctx,
                ui_text_props(format!("{label}: {value_ms:.1} ms"))
                    .callbacks(ui_callbacks().interaction(false))
                    .style(TextStyle::new().with_color(color).with_font_size(14.0))
                    .wrap(false),
            );
        },
    );
}

fn frametime_graph_widget(ctx: &mut UIScopeContext) {
    // Subscribes in its own isolated child scope so per-frame GPU uniform updates
    // NEVER re-layout or rebuild any surrounding UIText widgets!
    container(
        make_static_id!(),
        ctx,
        container_props()
            .layout(UILayoutC::new().with_width_grow().with_fixed_height(88.0))
            .callbacks(ui_callbacks().interaction(false)),
        |ctx, ()| {
            let stats = ctx.subscribe(&ctx.root_state(&ui_root_states::FRAMETIME_STATS));
            container(
                make_static_id!(),
                ctx,
                container_props()
                    .layout(UILayoutC::new().with_grow())
                    .callbacks(ui_callbacks().interaction(false))
                    .corner_radius(6.0)
                    .background(Some(backgrounds::frametime_graph(
                        stats.text.p50_ms,
                        stats.text.p95_ms,
                        stats.text.p99_ms,
                        stats.text.max_ms,
                        stats.sample_count,
                        stats.packed_samples,
                    ))),
                |_, ()| {},
            );
        },
    );
}

fn frametime_section(ctx: &mut UIScopeContext) {
    let text_stats = *ctx.subscribe(&ctx.root_state(&ui_root_states::FRAMETIME_TEXT_STATS));

    let one_pct_low_fps = if text_stats.p99_ms > 0.001 {
        1000.0 / text_stats.p99_ms
    } else {
        0.0
    };

    ui_text(
        make_static_id!(),
        ctx,
        ui_text_props(format!(
            "Frame: {:.1} ms ({:.0} FPS)  |  1% low: {:.0} FPS",
            text_stats.current_ms, text_stats.fps, one_pct_low_fps
        ))
        .layout(UILayoutC::new().with_width_grow())
        .callbacks(ui_callbacks().interaction(false))
        .style(
            TextStyle::new()
                .with_color(Color::from_srgb_gray(0.96))
                .with_font_size(15.0),
        )
        .wrap(false),
    );
    height_spacer(make_static_id!(), ctx, 5.0);

    // Color-coded p50 / p95 / p99 legend matching the graph overlay lines
    container(
        make_static_id!(),
        ctx,
        container_props_init((text_stats.p50_ms, text_stats.p95_ms, text_stats.p99_ms))
            .layout(UILayoutC::row().with_width_grow().with_align(CrossAlign::Center))
            .callbacks(ui_callbacks().interaction(false)),
        move |ctx, (p50, p95, p99)| {
            frametime_legend_item(make_static_id!(), ctx, "p50", p50, COL_P50);
            width_spacer(make_static_id!(), ctx, 14.0);
            frametime_legend_item(make_static_id!(), ctx, "p95", p95, COL_P95);
            width_spacer(make_static_id!(), ctx, 14.0);
            frametime_legend_item(make_static_id!(), ctx, "p99", p99, COL_P99);
        },
    );
    height_spacer(make_static_id!(), ctx, 6.0);

    frametime_graph_widget(ctx);
    height_spacer(make_static_id!(), ctx, 4.0);

    ui_text(
        make_static_id!(),
        ctx,
        ui_text_props(format!(
            "128 frames | scale 0-{:.0} ms | dashed: 8.3 ms (120) / 16.7 ms (60)",
            text_stats.max_ms
        ))
        .layout(UILayoutC::new().with_width_grow())
        .callbacks(ui_callbacks().interaction(false))
        .style(
            TextStyle::new()
                .with_color(Color::from_srgb_gray(0.62))
                .with_font_size(12.0),
        )
        .wrap(false),
    );
}

pub fn debug_overlay(ctx: &mut UIScopeContext) {
    let visible = ctx.subscribe(&ctx.root_state(&ui_root_states::DEBUG_INFO_VISIBLE));
    if !*visible {
        return;
    }

    container(
        make_static_id!(),
        ctx,
        container_props()
            .layout(
                UILayoutC::column()
                    .with_grow()
                    .with_position(Position::Relative(Vec2::zeros()))
                    .with_padding(Padding::equal(14.0)),
            )
            .callbacks(ui_callbacks().interaction(false)),
        |ctx, ()| {
            container(
                make_static_id!(),
                ctx,
                container_props()
                    .layout(
                        UILayoutC::column()
                            .with_preferred_width(480.0)
                            .with_max_width(560.0)
                            .with_padding(Padding::equal(14.0)),
                    )
                    .callbacks(ui_callbacks().interaction(false))
                    .background(Some(background::solid_color(Color::BLACK.with_alpha(0.66))))
                    .corner_radius(12.0),
                |ctx, ()| {
                    ui_text(
                        make_static_id!(),
                        ctx,
                        ui_text_props("DEBUG (F3)")
                            .callbacks(ui_callbacks().interaction(false))
                            .style(TextStyle::new().with_color(TAB_TITLE_COLOR).with_font_size(14.0))
                            .wrap(false),
                    );
                    height_spacer(make_static_id!(), ctx, 6.0);

                    frametime_section(ctx);

                    let debug_info = ctx.subscribe(&ctx.root_state(&ui_root_states::DEBUG_INFO));
                    if !debug_info.is_empty() {
                        height_spacer(make_static_id!(), ctx, 10.0);
                        container(
                            make_static_id!(),
                            ctx,
                            container_props()
                                .layout(UILayoutC::new().with_width_grow().with_fixed_height(1.0))
                                .callbacks(ui_callbacks().interaction(false))
                                .background(Some(background::solid_color(Color::WHITE.with_alpha(0.14)))),
                            |_, ()| {},
                        );
                        height_spacer(make_static_id!(), ctx, 8.0);
                    }

                    for (idx, str_info) in debug_info.iter().enumerate() {
                        ui_text(
                            &make_static_id!(idx),
                            ctx,
                            ui_text_props(str_info.clone())
                                .layout(UILayoutC::new().with_width_grow())
                                .callbacks(ui_callbacks().interaction(false))
                                .style(
                                    TextStyle::new()
                                        .with_color(Color::from_srgb_gray(0.93))
                                        .with_font_size(15.0),
                                )
                                .wrap(true),
                        );
                        if idx + 1 < debug_info.len() {
                            height_spacer(&make_static_id!(idx), ctx, 3.0);
                        }
                    }
                },
            );
        },
    );
}
