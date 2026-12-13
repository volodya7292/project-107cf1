use super::image::ImageSource;
use crate::rendering::ui::container::ContainerBackground;
use common::make_static_id;
use engine::EngineContext;
use engine::module::main_renderer::MainRenderer;
use engine::module::main_renderer::vertex_mesh::RawVertexMesh;
use engine::module::scene::Scene;
use engine::module::ui::color::Color;
use engine::vkw;
use engine::vkw::PrimitiveTopology;
use engine::vkw::pipeline::CullMode;
use std::sync::Arc;

mod fancy {
    use super::*;
    use common::glm::Vec4;
    use engine::module::main_renderer::shader::VkwShaderBundleDeviceExt;

    pub const MATERIAL_PIPE_RES_NAME: &str = make_static_id!();

    #[derive(Default, Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
    #[repr(C)]
    pub struct UniformData {
        pub background_color: Vec4,
    }

    pub fn register(ctx: &EngineContext) {
        let mut renderer = ctx.module_mut::<MainRenderer>();
        let scene = ctx.module_mut::<Scene>();

        let vertex = renderer
            .device()
            .load_vertex_shader_bundle(
                include_bytes!("../../../res/shaders/ui_rect.vert.b"),
                &[],
                "ui_rect.vert",
            )
            .unwrap();
        let pixel = renderer
            .device()
            .load_pixel_shader_bundle(
                include_bytes!("../../../res/shaders/fancy_background.frag.b"),
                "fancy_background.frag",
            )
            .unwrap();

        let mat_pipe_id = renderer.register_material_pipeline(
            &[vertex, pixel],
            PrimitiveTopology::TRIANGLE_STRIP,
            CullMode::BACK,
        );

        scene.register_named_resource(MATERIAL_PIPE_RES_NAME, mat_pipe_id);
    }
}

mod game_effects {
    use super::*;
    use common::glm::Vec4;
    use engine::{module::main_renderer::shader::VkwShaderBundleDeviceExt, vkw::utils::GLSLBool};

    pub const MATERIAL_PIPE_RES_NAME: &str = make_static_id!();

    #[derive(Default, Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
    #[repr(C)]
    pub struct UniformData {
        pub filter: Vec4,
        // [0;1]
        pub pain_factor: f32,
        pub vision_obstructed: GLSLBool,
    }

    pub fn register(ctx: &EngineContext) {
        let mut renderer = ctx.module_mut::<MainRenderer>();
        let scene = ctx.module_mut::<Scene>();

        let vertex = renderer
            .device()
            .load_vertex_shader_bundle(
                include_bytes!("../../../res/shaders/ui_rect.vert.b"),
                &[],
                "ui_rect.vert",
            )
            .unwrap();
        let pixel = renderer
            .device()
            .load_pixel_shader_bundle(
                include_bytes!("../../../res/shaders/game_effects_background.frag.b"),
                "game_effects_background.frag",
            )
            .unwrap();

        let mat_pipe_id = renderer.register_material_pipeline(
            &[vertex, pixel],
            PrimitiveTopology::TRIANGLE_STRIP,
            CullMode::BACK,
        );

        scene.register_named_resource(MATERIAL_PIPE_RES_NAME, mat_pipe_id);
    }
}

mod health_indicators {
    use engine::module::main_renderer::shader::VkwShaderBundleDeviceExt;

    use super::*;

    pub const MATERIAL_PIPE_RES_NAME: &str = make_static_id!();

    #[derive(Default, Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
    #[repr(C)]
    pub struct UniformData {
        pub health_factor: f32,
        pub satiety_factor: f32,
    }

    pub fn register(ctx: &EngineContext) {
        let mut renderer = ctx.module_mut::<MainRenderer>();
        let scene = ctx.module_mut::<Scene>();

        let vertex = renderer
            .device()
            .load_vertex_shader_bundle(
                include_bytes!("../../../res/shaders/ui_rect.vert.b"),
                &[],
                "ui_rect.vert",
            )
            .unwrap();
        let pixel = renderer
            .device()
            .load_pixel_shader_bundle(
                include_bytes!("../../../res/shaders/ui_background_health_indicators.frag.b"),
                "ui_background_health_indicators.frag",
            )
            .unwrap();

        let mat_pipe_id = renderer.register_material_pipeline(
            &[vertex, pixel],
            PrimitiveTopology::TRIANGLE_STRIP,
            CullMode::BACK,
        );

        scene.register_named_resource(MATERIAL_PIPE_RES_NAME, mat_pipe_id);
    }
}

mod hud_popup {
    use super::*;
    use common::glm::Vec4;
    use engine::module::main_renderer::shader::VkwShaderBundleDeviceExt;

    pub const MATERIAL_PIPE_RES_NAME: &str = make_static_id!();

    #[derive(Default, Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
    #[repr(C)]
    pub struct UniformData {
        pub background_color: Vec4,
    }

    pub fn register(ctx: &EngineContext) {
        let mut renderer = ctx.module_mut::<MainRenderer>();
        let scene = ctx.module_mut::<Scene>();

        let vertex = renderer
            .device()
            .load_vertex_shader_bundle(
                include_bytes!("../../../res/shaders/ui_rect.vert.b"),
                &[],
                "ui_rect.vert",
            )
            .unwrap();
        let pixel = renderer
            .device()
            .load_pixel_shader_bundle(
                include_bytes!("../../../res/shaders/ui_background_hud_popup.frag.b"),
                "ui_background_slot_circle.frag",
            )
            .unwrap();

        let mat_pipe_id = renderer.register_material_pipeline(
            &[vertex, pixel],
            PrimitiveTopology::TRIANGLE_STRIP,
            CullMode::BACK,
        );

        scene.register_named_resource(MATERIAL_PIPE_RES_NAME, mat_pipe_id);
    }
}

mod item_slot {
    use super::*;
    use common::glm::Vec4;
    use engine::module::main_renderer::shader::VkwShaderBundleDeviceExt;

    pub const MATERIAL_PIPE_RES_NAME: &str = make_static_id!();

    #[derive(Default, Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
    #[repr(C)]
    pub struct UniformData {
        pub background_color: Vec4,
    }

    pub fn register(ctx: &EngineContext) {
        let mut renderer = ctx.module_mut::<MainRenderer>();
        let scene = ctx.module_mut::<Scene>();

        let vertex = renderer
            .device()
            .load_vertex_shader_bundle(
                include_bytes!("../../../res/shaders/ui_rect.vert.b"),
                &[],
                "ui_rect.vert",
            )
            .unwrap();
        let pixel = renderer
            .device()
            .load_pixel_shader_bundle(
                include_bytes!("../../../res/shaders/ui_background_item_slot.frag.b"),
                "ui_background_item_slot.frag",
            )
            .unwrap();

        let mat_pipe_id = renderer.register_material_pipeline(
            &[vertex, pixel],
            PrimitiveTopology::TRIANGLE_STRIP,
            CullMode::BACK,
        );

        scene.register_named_resource(MATERIAL_PIPE_RES_NAME, mat_pipe_id);
    }
}

mod material_item {
    use super::*;
    use engine::module::main_renderer::shader::VkwShaderBundleDeviceExt;

    pub const MATERIAL_PIPE_RES_NAME: &str = make_static_id!();

    #[derive(Default, Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
    #[repr(C)]
    pub struct UniformData {
        // pub background_color: Vec4,
    }

    pub fn register(ctx: &EngineContext) {
        let mut renderer = ctx.module_mut::<MainRenderer>();
        let scene = ctx.module_mut::<Scene>();

        let vertex = renderer
            .device()
            .load_vertex_shader_bundle(
                include_bytes!("../../../res/shaders/ui_rect.vert.b"),
                &[],
                "ui_rect.vert",
            )
            .unwrap();
        let pixel = renderer
            .device()
            .load_pixel_shader_bundle(
                include_bytes!("../../../res/shaders/ui_background_material_item.frag.b"),
                "ui_background_material_item.frag",
            )
            .unwrap();

        let mat_pipe_id = renderer.register_material_pipeline(
            &[vertex, pixel],
            PrimitiveTopology::TRIANGLE_STRIP,
            CullMode::BACK,
        );

        scene.register_named_resource(MATERIAL_PIPE_RES_NAME, mat_pipe_id);
    }
}

mod model_3d {
    use super::*;
    use engine::{module::main_renderer::shader::VkwShaderBundleDeviceExt, vkw::shader::VInputRate};

    pub const MATERIAL_PIPE_RES_NAME: &str = make_static_id!();

    #[derive(Default, Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
    #[repr(C)]
    pub struct UniformData {
        pub material_id: u32,
    }

    pub fn register(ctx: &EngineContext) {
        let mut renderer = ctx.module_mut::<MainRenderer>();
        let scene = ctx.module_mut::<Scene>();

        let vertex = renderer
            .device()
            .load_vertex_shader_bundle(
                include_bytes!("../../../res/shaders/ui_background_model_3d.vert.b"),
                &[
                    ("inPosition", vkw::Format::RGB32_FLOAT, VInputRate::VERTEX),
                    ("inNormal", vkw::Format::RGB32_FLOAT, VInputRate::VERTEX),
                ],
                "ui_background_model_3d.vert",
            )
            .unwrap();
        let pixel = renderer
            .device()
            .load_pixel_shader_bundle(
                include_bytes!("../../../res/shaders/ui_background_model_3d.frag.b"),
                "ui_background_model_3d.frag",
            )
            .unwrap();

        let mat_pipe_id = renderer.register_material_pipeline(
            &[vertex, pixel],
            PrimitiveTopology::TRIANGLE_LIST,
            CullMode::BACK,
        );

        scene.register_named_resource(MATERIAL_PIPE_RES_NAME, mat_pipe_id);
    }
}

mod frametime_graph {
    use super::*;
    use engine::module::main_renderer::shader::VkwShaderBundleDeviceExt;

    pub const MATERIAL_PIPE_RES_NAME: &str = make_static_id!();

    #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
    #[repr(C)]
    pub struct UniformData {
        pub p50_ms: f32,
        pub p95_ms: f32,
        pub p99_ms: f32,
        pub max_ms: f32,
        pub sample_count: u32,
        pub packed_samples: [u32; 32],
    }

    // Ensure Model (64) + UI UniformData (24) + custom UniformData <= 256 bytes
    const _: () = assert!(std::mem::size_of::<UniformData>() <= 168);

    pub fn register(ctx: &EngineContext) {
        let mut renderer = ctx.module_mut::<MainRenderer>();
        let scene = ctx.module_mut::<Scene>();

        let vertex = renderer
            .device()
            .load_vertex_shader_bundle(
                include_bytes!("../../../res/shaders/ui_rect.vert.b"),
                &[],
                "ui_rect.vert",
            )
            .unwrap();
        let pixel = renderer
            .device()
            .load_pixel_shader_bundle(
                include_bytes!("../../../res/shaders/ui_background_frametime_graph.frag.b"),
                "ui_background_frametime_graph.frag",
            )
            .unwrap();

        let mat_pipe_id = renderer.register_material_pipeline(
            &[vertex, pixel],
            PrimitiveTopology::TRIANGLE_STRIP,
            CullMode::BACK,
        );

        scene.register_named_resource(MATERIAL_PIPE_RES_NAME, mat_pipe_id);
    }
}

pub fn fancy(color: Color) -> ContainerBackground {
    ContainerBackground::new_raw(
        fancy::MATERIAL_PIPE_RES_NAME,
        fancy::UniformData {
            background_color: color.into_raw_linear(),
        },
        None,
        vec![],
    )
}

pub fn game_effects(filter: Color, pain_factor: f32, vision_obstructed: bool) -> ContainerBackground {
    ContainerBackground::new_raw(
        game_effects::MATERIAL_PIPE_RES_NAME,
        game_effects::UniformData {
            filter: filter.into_raw_linear(),
            pain_factor,
            vision_obstructed: vision_obstructed as u32,
        },
        None,
        vec![],
    )
}

pub fn health_indicators(health_factor: f32, satiety_factor: f32) -> ContainerBackground {
    ContainerBackground::new_raw(
        health_indicators::MATERIAL_PIPE_RES_NAME,
        health_indicators::UniformData {
            health_factor,
            satiety_factor,
        },
        None,
        vec![],
    )
}

pub fn hud_popup(background_color: Color) -> ContainerBackground {
    ContainerBackground::new_raw(
        hud_popup::MATERIAL_PIPE_RES_NAME,
        hud_popup::UniformData {
            background_color: background_color.into_raw_linear(),
        },
        None,
        vec![],
    )
}

pub fn item_slot(background_color: Color) -> ContainerBackground {
    ContainerBackground::new_raw(
        item_slot::MATERIAL_PIPE_RES_NAME,
        item_slot::UniformData {
            background_color: background_color.into_raw_linear(),
        },
        None,
        vec![],
    )
}

pub fn material_item(image: ImageSource) -> ContainerBackground {
    ContainerBackground::new_raw(
        material_item::MATERIAL_PIPE_RES_NAME,
        material_item::UniformData {
            // background_color: background_color.into_raw_linear(),
        },
        None,
        vec![image.to_gpu_resource("material_item").into()],
    )
}

pub fn model_3d(mesh: Arc<RawVertexMesh>, material_id: u32) -> ContainerBackground {
    ContainerBackground::new_raw(
        model_3d::MATERIAL_PIPE_RES_NAME,
        model_3d::UniformData { material_id },
        Some(mesh),
        vec![],
    )
}

pub fn frametime_graph(
    p50_ms: f32,
    p95_ms: f32,
    p99_ms: f32,
    max_ms: f32,
    sample_count: u32,
    packed_samples: [u32; 32],
) -> ContainerBackground {
    ContainerBackground::new_raw(
        frametime_graph::MATERIAL_PIPE_RES_NAME,
        frametime_graph::UniformData {
            p50_ms,
            p95_ms,
            p99_ms,
            max_ms,
            sample_count,
            packed_samples,
        },
        None,
        vec![],
    )
}

pub fn register(ctx: &EngineContext) {
    fancy::register(ctx);
    game_effects::register(ctx);
    health_indicators::register(ctx);
    hud_popup::register(ctx);
    item_slot::register(ctx);
    material_item::register(ctx);
    model_3d::register(ctx);
    frametime_graph::register(ctx);
}

pub const DEFAULT_FANCY_COLOR: Color = Color::rgb(0.4, 0.5, 0.4);
