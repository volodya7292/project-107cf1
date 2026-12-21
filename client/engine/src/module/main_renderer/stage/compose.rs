use crate::module::main_renderer::resource_manager::ResourceManagementScope;
use crate::module::main_renderer::stage::post_process::PostProcessStage;
use crate::module::main_renderer::stage::{FrameView, RenderStage};
use std::sync::Arc;
use vk_wrapper::sampler::SamplerClamp;
use vk_wrapper::{
    AccessFlags, Attachment, AttachmentRef, BindingRes, CmdList, Device, Framebuffer, ImageLayout, ImageMod,
    LoadStore, PipelineSignature, PipelineStageFlags, PrimitiveTopology, Sampler, SamplerFilter,
    SamplerMipmap, Subpass,
};

#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct ComposePushConstants {
    /// Non-zero when the das Swapchain format is UNORM and needs explicit linear -> sRGB encoding.
    encode_srgb: u32,
}

pub struct ComposeStage {
    device: Arc<Device>,
    compose_signature: Arc<PipelineSignature>,
    compose_sampler: Arc<Sampler>,
}

impl ComposeStage {
    pub fn new(device: &Arc<Device>) -> Self {
        let quad_vert_shader = device
            .create_vertex_shader(
                include_bytes!("../../../../shaders/build/quad.vert.spv"),
                &[],
                "quad.vert",
            )
            .unwrap();
        let compose_pixel_shader = device
            .create_pixel_shader(
                include_bytes!("../../../../shaders/build/compose.frag.spv"),
                "compose.frag",
            )
            .unwrap();
        let compose_signature = device
            .create_pipeline_signature(&[quad_vert_shader, compose_pixel_shader], &[])
            .unwrap();

        let compose_sampler = device
            .create_sampler(
                SamplerFilter::LINEAR,
                SamplerFilter::LINEAR,
                SamplerMipmap::NEAREST,
                SamplerClamp::CLAMP_TO_EDGE,
                1.0,
            )
            .unwrap();

        Self {
            device: Arc::clone(device),
            compose_signature,
            compose_sampler,
        }
    }
}

impl RenderStage for ComposeStage {
    fn name(&self) -> &'static str {
        "compose"
    }

    fn run(&mut self, cl: &mut CmdList, resources: &ResourceManagementScope, ctx: &FrameView) {
        let render_pass = resources.request(
            "compose-render_pass",
            (ctx.sw_image.get().format(),),
            |(format,), _| {
                self.device
                    .create_render_pass(
                        &[Attachment {
                            format: *format,
                            init_layout: ImageLayout::UNDEFINED,
                            final_layout: ImageLayout::PRESENT,
                            load_store: LoadStore::FinalStore,
                        }],
                        &[Subpass::new().with_color(vec![AttachmentRef {
                            index: 0,
                            layout: ImageLayout::COLOR_ATTACHMENT,
                        }])],
                        &[],
                    )
                    .unwrap()
            },
        );

        let compose_pipeline = resources.request(
            "compose-pipeline",
            (Arc::clone(&render_pass),),
            |(render_pass,), _| {
                self.device
                    .create_graphics_pipeline(
                        vk_wrapper::PipelineOutputInfo::RenderPass {
                            pass: render_pass.clone(),
                            subpass: 0,
                        },
                        PrimitiveTopology::TRIANGLE_LIST,
                        Default::default(),
                        Default::default(),
                        &[],
                        &self.compose_signature,
                        &[],
                    )
                    .unwrap()
            },
        );

        let sw_framebuffers = resources.request(
            "compose-framebuffer",
            (Arc::clone(ctx.swapchain),),
            |(swapchain,), _| {
                let framebuffers: Vec<_> = swapchain
                    .images()
                    .iter()
                    .map(|img| {
                        render_pass
                            .create_framebuffer(
                                img.size_2d(),
                                &[(0, ImageMod::OverrideImage(Arc::clone(img)))],
                            )
                            .unwrap()
                    })
                    .collect();
                Arc::new(framebuffers)
            },
        );

        let post_framebuffer: Arc<Framebuffer> = resources.get(PostProcessStage::RES_OUTPUT_FRAMEBUFFER);
        let source_image = post_framebuffer.get_image(0).unwrap();

        let compose_desc = resources.request_descriptors("compose-desc", compose_pipeline.signature(), 0, 1);

        // -----------------------------------------------------------------------------

        unsafe {
            self.device.update_descriptor_set(
                compose_desc.get(0),
                &[compose_desc.create_binding(
                    0,
                    0,
                    BindingRes::Image(
                        Arc::clone(source_image),
                        Some(Arc::clone(&self.compose_sampler)),
                        ImageLayout::SHADER_READ,
                    ),
                )],
            );
        }

        // -----------------------------------------------------------------------------

        // Compose final swapchain image
        let encode_srgb = u32::from(!ctx.sw_image.get().format().is_srgb());
        cl.begin_label("compose");
        cl.begin_render_pass(
            &render_pass,
            &sw_framebuffers[ctx.sw_image.index() as usize],
            &[],
            false,
        );
        cl.bind_pipeline(&compose_pipeline);
        cl.bind_graphics_inputs(&self.compose_signature, 0, &[compose_desc.get(0)], &[]);
        cl.push_constants(&self.compose_signature, &ComposePushConstants { encode_srgb });
        cl.draw(3, 0);
        cl.end_render_pass();
        cl.end_label();

        let Some(capture) = ctx.capture else {
            return;
        };

        // The swapchain image cannot be read back, its source can: both have the surface size
        let read_barrier = |old_layout, new_layout, src_access, dst_access| {
            [source_image
                .barrier()
                .src_access_mask(src_access)
                .dst_access_mask(dst_access)
                .old_layout(old_layout)
                .new_layout(new_layout)]
        };
        cl.begin_label("capture");
        cl.barrier_image(
            PipelineStageFlags::PIXEL_SHADER,
            PipelineStageFlags::TRANSFER,
            &read_barrier(
                ImageLayout::SHADER_READ,
                ImageLayout::TRANSFER_SRC,
                AccessFlags::SHADER_READ,
                AccessFlags::TRANSFER_READ,
            ),
        );
        cl.copy_image_to_host(source_image, ImageLayout::TRANSFER_SRC, &capture.buffer);
        cl.barrier_image(
            PipelineStageFlags::TRANSFER,
            PipelineStageFlags::PIXEL_SHADER,
            &read_barrier(
                ImageLayout::TRANSFER_SRC,
                ImageLayout::SHADER_READ,
                AccessFlags::TRANSFER_READ,
                AccessFlags::SHADER_READ,
            ),
        );
        cl.end_label();
    }
}
