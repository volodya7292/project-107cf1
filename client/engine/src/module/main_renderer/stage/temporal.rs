//! Temporal history buffers (`prev_depth`, `prev_normal`) and deferred shadow filtering.

use crate::module::main_renderer::gpu_types::{FrameInfo, N_SHADOW_CASCADES};
use crate::module::main_renderer::resource_manager::ResourceManagementScope;
use crate::module::main_renderer::stage::depth::DepthStage;
use crate::module::main_renderer::stage::g_buffer::GBufferStage;
use crate::module::main_renderer::stage::shadow::ShadowStage;
use crate::module::main_renderer::stage::{FrameView, RenderStage};
use std::mem;
use std::sync::Arc;
use vk_wrapper::buffer::BufferHandleImpl;
use vk_wrapper::image::ImageParams;
use vk_wrapper::sampler::SamplerClamp;
use vk_wrapper::{
    AccessFlags, Attachment, AttachmentRef, BindingRes, CmdList, Device, Format, Framebuffer, ImageLayout,
    ImageMod, ImageUsageFlags, LoadStore, Pipeline, PipelineOutputInfo, PipelineStageFlags,
    PrimitiveTopology, RenderPass, Sampler, SamplerFilter, SamplerMipmap, Subpass, SubpassDependency,
};

pub struct TemporalStage {
    device: Arc<Device>,
    nearest_sampler: Arc<Sampler>,
    rg16_render_pass: Arc<RenderPass>,
    shadow_temporal_pipeline: Arc<Pipeline>,
}

impl TemporalStage {
    pub const RES_PREV_DEPTH: &'static str = "temporal-prev-depth";
    pub const RES_PREV_NORMAL: &'static str = "temporal-prev-normal";

    const RES_SHADOW_HISTORY: [&'static str; 2] = ["temporal-shadow-history-0", "temporal-shadow-history-1"];
    const RES_SHADOW_HISTORY_FB: [&'static str; 2] =
        ["temporal-shadow-history-fb-0", "temporal-shadow-history-fb-1"];

    pub fn shadow_mask_name(temporal_frame: u32) -> &'static str {
        Self::RES_SHADOW_HISTORY[(temporal_frame & 1) as usize]
    }

    pub fn new(device: &Arc<Device>) -> Self {
        let rg16_render_pass = device
            .create_render_pass(
                &[Attachment {
                    format: Format::RG16_FLOAT,
                    init_layout: ImageLayout::UNDEFINED,
                    final_layout: ImageLayout::SHADER_READ,
                    load_store: LoadStore::FinalStore,
                }],
                &[Subpass::new().with_color(vec![AttachmentRef {
                    index: 0,
                    layout: ImageLayout::COLOR_ATTACHMENT,
                }])],
                &[SubpassDependency {
                    src_subpass: 0,
                    dst_subpass: Subpass::EXTERNAL,
                    src_stage_mask: PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    dst_stage_mask: PipelineStageFlags::PIXEL_SHADER,
                    src_access_mask: AccessFlags::COLOR_ATTACHMENT_WRITE,
                    dst_access_mask: AccessFlags::SHADER_READ,
                }],
            )
            .unwrap();

        let quad_shader = device
            .create_vertex_shader(
                include_bytes!("../../../../shaders/build/quad.vert.spv"),
                &[],
                "quad.vert",
            )
            .unwrap();

        let shadow_temporal_shader = device
            .create_pixel_shader(
                include_bytes!("../../../../shaders/build/shadow_temporal.frag.spv"),
                "shadow_temporal.frag",
            )
            .unwrap();
        let shadow_temporal_sig = device
            .create_pipeline_signature(&[quad_shader, shadow_temporal_shader], &[])
            .unwrap();
        let shadow_temporal_pipeline = device
            .create_graphics_pipeline(
                PipelineOutputInfo::RenderPass {
                    pass: Arc::clone(&rg16_render_pass),
                    subpass: 0,
                },
                PrimitiveTopology::TRIANGLE_LIST,
                Default::default(),
                Default::default(),
                &[],
                &shadow_temporal_sig,
                &[],
            )
            .unwrap();

        let nearest_sampler = device
            .create_sampler(
                SamplerFilter::NEAREST,
                SamplerFilter::NEAREST,
                SamplerMipmap::NEAREST,
                SamplerClamp::CLAMP_TO_EDGE,
                1.0,
            )
            .unwrap();

        Self {
            device: Arc::clone(device),
            nearest_sampler,
            rg16_render_pass,
            shadow_temporal_pipeline,
        }
    }
}

impl RenderStage for TemporalStage {
    fn name(&self) -> &'static str {
        "temporal_pass"
    }

    fn run(&mut self, cl: &mut CmdList, resources: &ResourceManagementScope, view: &FrameView) {
        let size = view.render_size;
        let curr_idx = (view.temporal_frame & 1) as usize;
        let prev_idx = 1 - curr_idx;

        let prev_depth = resources.request_image(
            Self::RES_PREV_DEPTH,
            ImageParams::d2(
                Format::D32_FLOAT,
                ImageUsageFlags::SAMPLED | ImageUsageFlags::TRANSFER_DST,
                size,
            ),
        );
        let prev_normal = resources.request_image(
            Self::RES_PREV_NORMAL,
            ImageParams::d2(
                Format::RG16_FLOAT,
                ImageUsageFlags::SAMPLED | ImageUsageFlags::TRANSFER_DST,
                size,
            ),
        );

        let history_params = ImageParams::d2(
            Format::RG16_FLOAT,
            ImageUsageFlags::COLOR_ATTACHMENT | ImageUsageFlags::SAMPLED,
            size,
        );
        let history_images = [
            resources.request_image(Self::RES_SHADOW_HISTORY[0], history_params.clone()),
            resources.request_image(Self::RES_SHADOW_HISTORY[1], history_params),
        ];
        let history_fbs = [0, 1].map(|i| {
            resources.request(
                Self::RES_SHADOW_HISTORY_FB[i],
                (size, Arc::clone(&history_images[i])),
                |(size, img), _| {
                    self.rg16_render_pass
                        .create_framebuffer(*size, &[(0, ImageMod::OverrideImage(Arc::clone(img)))])
                        .unwrap()
                },
            )
        });

        let mut init_barriers = Vec::new();
        for (name, img) in [
            (Self::RES_PREV_DEPTH, &prev_depth),
            (Self::RES_PREV_NORMAL, &prev_normal),
            (Self::RES_SHADOW_HISTORY[prev_idx], &history_images[prev_idx]),
        ] {
            if resources.was_created(name) {
                init_barriers.push(
                    img.barrier()
                        .old_layout(ImageLayout::UNDEFINED)
                        .new_layout(ImageLayout::SHADER_READ)
                        .dst_access_mask(AccessFlags::SHADER_READ),
                );
            }
        }
        if !init_barriers.is_empty() {
            cl.barrier_image(
                PipelineStageFlags::TOP_OF_PIPE,
                PipelineStageFlags::PIXEL_SHADER,
                &init_barriers,
            );
        }

        let g_fb: Arc<Framebuffer> = resources.get(GBufferStage::RES_FRAMEBUFFER);
        let g_position = g_fb.get_image(GBufferStage::POSITION_ATTACHMENT_ID).unwrap();
        let g_direct = g_fb.get_image(GBufferStage::SPECULAR_ATTACHMENT_ID).unwrap();
        let g_normal = g_fb.get_image(GBufferStage::NORMAL_ATTACHMENT_ID).unwrap();
        let g_depth = resources.get_image(DepthStage::RES_DEPTH_IMAGE);

        let temporal_desc = resources.request_descriptors(
            "temporal-shadow-desc",
            self.shadow_temporal_pipeline.signature(),
            0,
            1,
        );
        {
            let mut bindings = Vec::with_capacity(8 + N_SHADOW_CASCADES);
            bindings.push(temporal_desc.create_binding(
                0,
                0,
                BindingRes::Image(Arc::clone(g_position), None, ImageLayout::SHADER_READ),
            ));
            bindings.push(temporal_desc.create_binding(
                1,
                0,
                BindingRes::Image(Arc::clone(g_normal), None, ImageLayout::SHADER_READ),
            ));
            bindings.push(temporal_desc.create_binding(
                2,
                0,
                BindingRes::Image(Arc::clone(&g_depth), None, ImageLayout::DEPTH_STENCIL_READ),
            ));
            bindings.push(temporal_desc.create_binding(
                3,
                0,
                BindingRes::Image(Arc::clone(g_direct), None, ImageLayout::SHADER_READ),
            ));
            bindings.push(temporal_desc.create_binding(
                4,
                0,
                BindingRes::Image(Arc::clone(&prev_depth), None, ImageLayout::SHADER_READ),
            ));
            bindings.push(temporal_desc.create_binding(
                5,
                0,
                BindingRes::Image(Arc::clone(&prev_normal), None, ImageLayout::SHADER_READ),
            ));
            bindings.push(temporal_desc.create_binding(
                6,
                0,
                BindingRes::Image(
                    Arc::clone(&history_images[prev_idx]),
                    None,
                    ImageLayout::SHADER_READ,
                ),
            ));
            for i in 0..N_SHADOW_CASCADES {
                let map = resources.get_image(&format!("{}{i}", ShadowStage::RES_SHADOW_MAP_PREFIX));
                bindings.push(temporal_desc.create_binding(
                    7,
                    i as u32,
                    BindingRes::Image(
                        map,
                        Some(Arc::clone(&self.nearest_sampler)),
                        ImageLayout::SHADER_READ,
                    ),
                ));
            }
            bindings.push(temporal_desc.create_binding(
                8,
                0,
                BindingRes::BufferRange(view.per_frame_ub.handle(), 0..mem::size_of::<FrameInfo>() as u64),
            ));
            unsafe {
                self.device.update_descriptor_set(temporal_desc.get(0), &bindings);
            }
        }

        cl.begin_label("shadow_temporal");
        cl.bind_pipeline(&self.shadow_temporal_pipeline);
        cl.begin_render_pass(&self.rg16_render_pass, &history_fbs[curr_idx], &[], false);
        cl.bind_graphics_inputs(
            self.shadow_temporal_pipeline.signature(),
            0,
            &[temporal_desc.get(0)],
            &[],
        );
        cl.draw(3, 0);
        cl.end_render_pass();
        cl.end_label();

        cl.begin_label("temporal_copy_history");
        cl.barrier_image(
            PipelineStageFlags::PIXEL_SHADER,
            PipelineStageFlags::TRANSFER,
            &[
                g_depth
                    .barrier()
                    .old_layout(ImageLayout::DEPTH_STENCIL_READ)
                    .new_layout(ImageLayout::TRANSFER_SRC)
                    .src_access_mask(AccessFlags::SHADER_READ)
                    .dst_access_mask(AccessFlags::TRANSFER_READ),
                g_normal
                    .barrier()
                    .old_layout(ImageLayout::SHADER_READ)
                    .new_layout(ImageLayout::TRANSFER_SRC)
                    .src_access_mask(AccessFlags::SHADER_READ)
                    .dst_access_mask(AccessFlags::TRANSFER_READ),
                prev_depth
                    .barrier()
                    .old_layout(ImageLayout::SHADER_READ)
                    .new_layout(ImageLayout::TRANSFER_DST)
                    .src_access_mask(AccessFlags::SHADER_READ)
                    .dst_access_mask(AccessFlags::TRANSFER_WRITE),
                prev_normal
                    .barrier()
                    .old_layout(ImageLayout::SHADER_READ)
                    .new_layout(ImageLayout::TRANSFER_DST)
                    .src_access_mask(AccessFlags::SHADER_READ)
                    .dst_access_mask(AccessFlags::TRANSFER_WRITE),
            ],
        );

        cl.copy_image_2d(
            &g_depth,
            ImageLayout::TRANSFER_SRC,
            (0, 0),
            0,
            &prev_depth,
            ImageLayout::TRANSFER_DST,
            (0, 0),
            0,
            size,
        );
        cl.copy_image_2d(
            g_normal,
            ImageLayout::TRANSFER_SRC,
            (0, 0),
            0,
            &prev_normal,
            ImageLayout::TRANSFER_DST,
            (0, 0),
            0,
            size,
        );

        cl.barrier_image(
            PipelineStageFlags::TRANSFER,
            PipelineStageFlags::PIXEL_SHADER,
            &[
                g_depth
                    .barrier()
                    .old_layout(ImageLayout::TRANSFER_SRC)
                    .new_layout(ImageLayout::DEPTH_STENCIL_READ)
                    .src_access_mask(AccessFlags::TRANSFER_READ)
                    .dst_access_mask(AccessFlags::SHADER_READ),
                g_normal
                    .barrier()
                    .old_layout(ImageLayout::TRANSFER_SRC)
                    .new_layout(ImageLayout::SHADER_READ)
                    .src_access_mask(AccessFlags::TRANSFER_READ)
                    .dst_access_mask(AccessFlags::SHADER_READ),
                prev_depth
                    .barrier()
                    .old_layout(ImageLayout::TRANSFER_DST)
                    .new_layout(ImageLayout::SHADER_READ)
                    .src_access_mask(AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(AccessFlags::SHADER_READ),
                prev_normal
                    .barrier()
                    .old_layout(ImageLayout::TRANSFER_DST)
                    .new_layout(ImageLayout::SHADER_READ)
                    .src_access_mask(AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(AccessFlags::SHADER_READ),
            ],
        );
        cl.end_label();
    }
}
