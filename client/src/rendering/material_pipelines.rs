use common::resource_file::BufferedResourceReader;
use engine::module::main_renderer::shader::{VkwShaderBundle, VkwShaderBundleDeviceExt};
use engine::module::main_renderer::{MainRenderer, MaterialPipelineId};
use engine::module::text_renderer::{self, TextRenderer};
use engine::vkw::PrimitiveTopology;
use engine::vkw::pipeline::CullMode;
use engine::vkw::shader::VInputRate;
use engine::{EngineContext, vkw};
use std::sync::Arc;

pub struct MaterialPipelines {
    /// Cluster quads that hide everything behind them; also draws the translucent ones.
    pub cluster_opaque: MaterialPipelineId,
    /// Cluster quads with holes in their material or seen from both sides: no back-face
    /// culling, and the pixel shader removes the fragments in the holes.
    pub cluster_cutout: MaterialPipelineId,
    pub block_outline: MaterialPipelineId,
    pub text_3d: MaterialPipelineId,
}

fn load_vertex_shader_bundle(
    device: &Arc<vkw::Device>,
    bundle_data: &[u8],
    input_formats: &[(&str, vkw::Format)],
    name: &str,
) -> Result<Arc<VkwShaderBundle>, vkw::DeviceError> {
    device.load_vertex_shader_bundle(
        bundle_data,
        &input_formats
            .iter()
            .cloned()
            .map(|(name, format)| (name, format, VInputRate::VERTEX))
            .collect::<Vec<_>>(),
        name,
    )
}

pub fn create(resources: &Arc<BufferedResourceReader>, ctx: &EngineContext) -> MaterialPipelines {
    let mut renderer = ctx.module_mut::<MainRenderer>();
    let mut text_renderer = ctx.module_mut::<TextRenderer>();

    let device = Arc::clone(renderer.device());

    let (cluster_opaque, cluster_cutout) = {
        let vertex = load_vertex_shader_bundle(
            &device,
            &resources.get("shaders/cluster.vert.b").unwrap(),
            &[
                ("inPack1", vkw::Format::RGBA32_UINT),
                ("inPack2", vkw::Format::R32_UINT),
            ],
            "cluster.vert",
        )
        .unwrap();
        let pixel = |name: &str| {
            device
                .load_pixel_shader_bundle(&resources.get(&format!("shaders/{name}.b")).unwrap(), name)
                .unwrap()
        };

        (
            renderer.register_material_pipeline(
                &[Arc::clone(&vertex), pixel("cluster_opaque.frag")],
                PrimitiveTopology::TRIANGLE_LIST,
                CullMode::BACK,
            ),
            renderer.register_material_pipeline(
                &[vertex, pixel("cluster_cutout.frag")],
                PrimitiveTopology::TRIANGLE_LIST,
                CullMode::NONE,
            ),
        )
    };

    let block_outline = {
        let vertex = load_vertex_shader_bundle(
            &device,
            &resources.get("shaders/block_outline.vert.b").unwrap(),
            &[
                ("inPosition", vkw::Format::RGB32_FLOAT),
                ("inOther", vkw::Format::RGB32_FLOAT),
                ("inSide", vkw::Format::R32_FLOAT),
                ("inOutward", vkw::Format::RGB32_FLOAT),
            ],
            "block_outline.vert",
        )
        .unwrap();
        let pixel = device
            .load_pixel_shader_bundle(
                &resources.get("shaders/block_outline.frag.b").unwrap(),
                "block_outline.frag",
            )
            .unwrap();

        // The winding of the widened edges depends on the view; component-wise MAX blending keeps
        // premultiplied color and opacity uniform where three edges meet at a corner.
        renderer.register_material_pipeline_with_blend(
            &[vertex, pixel],
            PrimitiveTopology::TRIANGLE_LIST,
            CullMode::NONE,
            vkw::AttachmentColorBlend::max(),
        )
    };

    let text_3d = {
        let vertex = device
            .load_vertex_shader_bundle(
                &resources.get("shaders/text_char.vert.b").unwrap(),
                &text_renderer::VERTEX_INPUTS,
                "text_char.vert",
            )
            .unwrap();
        let pixel = device
            .load_pixel_shader_bundle(
                &resources.get("shaders/text_char_3d.frag.b").unwrap(),
                "text_char_3d.frag",
            )
            .unwrap();

        text_renderer.register_text_pipeline(&mut renderer, &[vertex, pixel])
    };

    MaterialPipelines {
        cluster_opaque,
        cluster_cutout,
        block_outline,
        text_3d,
    }
}

#[derive(Default, Copy, Clone)]
#[repr(C)]
pub struct BasicUniformInfo {}
