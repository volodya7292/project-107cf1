use super::common::*;
use crate::game::console::{ConsoleLine, LineKind};
use engine::ecs::component::ui::{Constraint, UITransform};
use engine::module::text_renderer::TextRenderer;

const PANEL_WIDTH: f32 = 660.0;
const PANEL_PADDING: Padding = Padding::hv(10.0, 6.0);
const FONT_SIZE: f32 = 17.0;
const CARET_WIDTH: f32 = 2.0;
/// Keeps the console above the hotbar and the health panel.
const BOTTOM_OFFSET: f32 = 148.0;

fn line_color(kind: LineKind) -> Color {
    match kind {
        LineKind::Input => Color::from_srgb_gray(0.6),
        LineKind::Info => TEXT_COLOR,
        LineKind::Error => Color::from_srgb(1.0, 0.45, 0.42),
    }
}

fn panel_props<P: Clone + PartialEq + 'static>(props: P, alpha: f32) -> ContainerProps<P> {
    container_props_init(props)
        .layout(
            UILayoutC::column()
                .with_fixed_width(PANEL_WIDTH)
                .with_padding(PANEL_PADDING),
        )
        .callbacks(ui_callbacks().interaction(false))
        .background(Some(background::solid_color(Color::BLACK.with_alpha(alpha))))
        .corner_radius(6.0)
}

fn output_lines(local_id: &str, ctx: &mut UIScopeContext, lines: Vec<ConsoleLine>) {
    container(local_id, ctx, panel_props(lines, 0.5), |ctx, lines| {
        for (i, line) in lines.iter().enumerate() {
            ui_text(
                &make_static_id!(i),
                ctx,
                ui_text_props(line.text.clone())
                    .layout(UILayoutC::new().with_width_grow())
                    .callbacks(ui_callbacks().interaction(false))
                    .style(
                        TextStyle::new()
                            .with_color(line_color(line.kind))
                            .with_font_size(FONT_SIZE),
                    )
                    .wrap(true),
            );
        }
    });
}

/// The edited line with its caret; it scrolls left when the caret would leave the panel.
fn input_line(local_id: &str, ctx: &mut UIScopeContext, input: String, cursor: usize) {
    let style = TextStyle::new().with_color(TEXT_COLOR).with_font_size(FONT_SIZE);
    let (line_height, caret_x) = {
        let text_renderer = ctx.ctx().module::<TextRenderer>();
        let n_chars = input.chars().count();
        let caret_x = if n_chars == 0 {
            0.0
        } else {
            let char_idx = cursor.min(n_chars - 1);
            let info = text_renderer.calculate_char_offset(&input, &style, f32::INFINITY, char_idx);
            info.offset().x + if cursor >= n_chars { info.size().x } else { 0.0 }
        };
        (text_renderer.get_min_line_height(&style), caret_x)
    };
    let visible_width = PANEL_WIDTH - PANEL_PADDING.size().x;
    let scroll = (visible_width - CARET_WIDTH - caret_x).min(0.0);

    container(
        local_id,
        ctx,
        panel_props((input, style, caret_x, scroll, line_height), 0.72),
        |ctx, (input, style, caret_x, scroll, line_height)| {
            container(
                make_static_id!(),
                ctx,
                container_props_init((input, style, caret_x, line_height))
                    .layout(
                        UILayoutC::new()
                            .with_width_grow()
                            .with_min_height(line_height)
                            .with_content_transform(UITransform::new().with_offset(Vec2::new(scroll, 0.0))),
                    )
                    .callbacks(ui_callbacks().interaction(false)),
                |ctx, (input, style, caret_x, line_height)| {
                    ui_text(
                        make_static_id!(),
                        ctx,
                        ui_text_props(input)
                            .layout(
                                UILayoutC::new()
                                    .with_width_grow()
                                    .with_height(Sizing::FitContent)
                                    .with_min_height(line_height),
                            )
                            .callbacks(ui_callbacks().interaction(false))
                            .style(style)
                            .wrap(false),
                    );
                    container(
                        make_static_id!(),
                        ctx,
                        container_props()
                            .layout(
                                UILayoutC::new()
                                    .with_position(Position::Relative(Vec2::new(caret_x, 0.0)))
                                    .with_width_constraint(Constraint::exact(CARET_WIDTH))
                                    .with_height_constraint(Constraint::exact(line_height)),
                            )
                            .callbacks(ui_callbacks().interaction(false))
                            .background(Some(background::solid_color(Color::from_srgb_gray(0.85)))),
                        |_, ()| {},
                    );
                },
            );
        },
    );
}

/// The output above the HUD and, while open, the edited line below it.
pub fn console_overlay(ctx: &mut UIScopeContext) {
    container(
        make_static_id!(),
        ctx,
        container_props()
            .layout(
                UILayoutC::column()
                    .with_grow()
                    .with_position(Position::Relative(Vec2::zeros()))
                    .with_padding(Padding::new(24.0, 24.0, 24.0, BOTTOM_OFFSET)),
            )
            .callbacks(ui_callbacks().interaction(false)),
        |ctx, ()| {
            // Subscribed in its own scope, so typing rebuilds only the console
            let view = ctx.subscribe(&ctx.root_state(&ui_root_states::CONSOLE));
            if !view.open && view.lines.is_empty() {
                return;
            }

            expander(make_static_id!(), ctx, 1.0);
            if !view.lines.is_empty() {
                output_lines(make_static_id!(), ctx, view.lines.clone());
            }
            if view.open {
                height_spacer(make_static_id!(), ctx, 6.0);
                input_line(make_static_id!(), ctx, view.input.clone(), view.cursor);
            }
        },
    );
}
