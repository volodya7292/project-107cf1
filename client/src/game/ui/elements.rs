use super::common::*;

pub fn action_button(
    local_id: &str,
    ctx: &mut UIScopeContext,
    align: CrossAlign,
    text: &str,
    on_click: ClickedCallback,
) {
    fancy_button(
        local_id,
        ctx,
        UILayoutC::new()
            .with_min_height(24.0)
            .with_padding(Padding::hv(14.0, 10.0))
            .with_align(align),
        StyledString::new(
            text,
            TextStyle::new()
                .with_color(BUTTON_TEXT_COLOR)
                .with_font_size(26.0),
        ),
        on_click,
    );
}

pub fn setting_stepper_row(
    local_id: &str,
    ctx: &mut UIScopeContext,
    label: &str,
    value_text: String,
    on_decrease: ClickedCallback,
    on_increase: ClickedCallback,
) {
    container(
        local_id,
        ctx,
        container_props_init((label.to_string(), value_text))
            .layout(
                UILayoutC::row()
                    .with_width_grow()
                    .with_padding(Padding::hv(16.0, 12.0)),
            )
            .background(Some(background::solid_color(Color::BLACK.with_alpha(0.32))))
            .corner_radius(10.0),
        move |ctx, (label, value_text)| {
            ui_text(
                make_static_id!(),
                ctx,
                ui_text_props(label)
                    .layout(UILayoutC::new().with_align(CrossAlign::Center))
                    .style(TextStyle::new().with_color(TEXT_COLOR).with_font_size(22.0))
                    .wrap(false),
            );

            width_spacer(make_static_id!(), ctx, 12.0);
            expander(make_static_id!(), ctx, 1.0);

            fancy_button(
                make_static_id!(),
                ctx,
                UILayoutC::row()
                    .with_min_width(44.0)
                    .with_padding(Padding::hv(14.0, 6.0))
                    .with_flow_align(FlowAlign::Center)
                    .with_align(CrossAlign::Center),
                StyledString::new(
                    "-",
                    TextStyle::new()
                        .with_color(BUTTON_TEXT_COLOR)
                        .with_font_size(24.0),
                ),
                on_decrease.clone(),
            );

            width_spacer(make_static_id!(), ctx, 8.0);

            ui_text(
                make_static_id!(),
                ctx,
                ui_text_props(value_text)
                    .layout(
                        UILayoutC::new()
                            .with_fixed_width(78.0)
                            .with_align(CrossAlign::Center),
                    )
                    .style(TextStyle::new().with_color(Color::WHITE).with_font_size(22.0))
                    .align(TextHAlign::Center)
                    .wrap(false),
            );

            width_spacer(make_static_id!(), ctx, 8.0);

            fancy_button(
                make_static_id!(),
                ctx,
                UILayoutC::row()
                    .with_min_width(44.0)
                    .with_padding(Padding::hv(14.0, 6.0))
                    .with_flow_align(FlowAlign::Center)
                    .with_align(CrossAlign::Center),
                StyledString::new(
                    "+",
                    TextStyle::new()
                        .with_color(BUTTON_TEXT_COLOR)
                        .with_font_size(24.0),
                ),
                on_increase.clone(),
            );
        },
    );
}

pub fn setting_toggle_row(
    local_id: &str,
    ctx: &mut UIScopeContext,
    label: &str,
    enabled: bool,
    on_toggle: ClickedCallback,
) {
    container(
        local_id,
        ctx,
        container_props_init((label.to_string(), enabled))
            .layout(
                UILayoutC::row()
                    .with_width_grow()
                    .with_padding(Padding::hv(16.0, 12.0)),
            )
            .background(Some(background::solid_color(Color::BLACK.with_alpha(0.32))))
            .corner_radius(10.0),
        move |ctx, (label, enabled)| {
            ui_text(
                make_static_id!(),
                ctx,
                ui_text_props(label)
                    .layout(UILayoutC::new().with_align(CrossAlign::Center))
                    .style(TextStyle::new().with_color(TEXT_COLOR).with_font_size(22.0))
                    .wrap(false),
            );

            expander(make_static_id!(), ctx, 1.0);

            let indicator_color = if enabled {
                Color::from_srgb(0.35, 0.85, 0.42)
            } else {
                Color::from_srgb_gray(0.45)
            };
            container(
                make_static_id!(),
                ctx,
                container_props()
                    .layout(
                        UILayoutC::new()
                            .with_fixed_size(12.0)
                            .with_align(CrossAlign::Center),
                    )
                    .callbacks(ui_callbacks().interaction(false))
                    .background(Some(background::solid_color(indicator_color)))
                    .corner_radius(6.0),
                |_, ()| {},
            );

            width_spacer(make_static_id!(), ctx, 12.0);

            fancy_button(
                make_static_id!(),
                ctx,
                UILayoutC::row()
                    .with_min_width(104.0)
                    .with_padding(Padding::hv(18.0, 6.0))
                    .with_flow_align(FlowAlign::Center)
                    .with_align(CrossAlign::Center),
                StyledString::new(
                    if enabled { "ON" } else { "OFF" },
                    TextStyle::new()
                        .with_color(BUTTON_TEXT_COLOR)
                        .with_font_size(22.0),
                ),
                on_toggle.clone(),
            );
        },
    );
}

pub fn setting_section_header(local_id: &str, ctx: &mut UIScopeContext, title: &str) {
    ui_text(
        local_id,
        ctx,
        ui_text_props(title.to_string())
            .layout(UILayoutC::new().with_padding(Padding::hv(4.0, 6.0)))
            .style(TextStyle::new().with_color(TAB_TITLE_COLOR).with_font_size(24.0))
            .wrap(false),
    );
}

/// A row with one button per binding slot; `None` shows an unbound slot.
pub fn setting_binding_row(
    local_id: &str,
    ctx: &mut UIScopeContext,
    label: &str,
    bindings: Vec<Option<String>>,
    on_click: Vec<ClickedCallback>,
) {
    container(
        local_id,
        ctx,
        container_props_init((label.to_string(), bindings))
            .layout(
                UILayoutC::row()
                    .with_width_grow()
                    .with_padding(Padding::hv(16.0, 6.0)),
            )
            .background(Some(background::solid_color(Color::BLACK.with_alpha(0.32))))
            .corner_radius(10.0),
        move |ctx, (label, bindings)| {
            ui_text(
                make_static_id!(),
                ctx,
                ui_text_props(label)
                    .layout(UILayoutC::new().with_align(CrossAlign::Center))
                    .style(TextStyle::new().with_color(TEXT_COLOR).with_font_size(20.0))
                    .wrap(false),
            );

            width_spacer(make_static_id!(), ctx, 12.0);
            expander(make_static_id!(), ctx, 1.0);

            for (i, (binding, on_click)) in bindings.into_iter().zip(on_click.iter()).enumerate() {
                if i > 0 {
                    width_spacer(&make_static_id!(i), ctx, 8.0);
                }
                let (text, color) = match binding {
                    Some(name) => (name, BUTTON_TEXT_COLOR),
                    None => ("none".to_string(), Color::from_srgb_gray(0.55)),
                };
                fancy_button(
                    &make_static_id!(i),
                    ctx,
                    // A row, so `FlowAlign::Center` centers the text horizontally
                    UILayoutC::row()
                        .with_min_width(92.0)
                        .with_padding(Padding::hv(10.0, 4.0))
                        .with_flow_align(FlowAlign::Center)
                        .with_align(CrossAlign::Center),
                    StyledString::new(text, TextStyle::new().with_color(color).with_font_size(18.0)),
                    on_click.clone(),
                );
            }
        },
    );
}
