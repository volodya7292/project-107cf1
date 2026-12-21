use crate::module::main_renderer::draw_list::SplitPass;
use crate::module::main_renderer::gpu_types::{FrameInfo, calc_group_count_1d, calc_group_count_2d};
use crate::module::main_renderer::material_pipeline::{MaterialPipelineSet, PipelineConfig, PipelineKindId};
use crate::module::main_renderer::resource_manager::{
    CmdListParams, DeviceBufferParams, HostBufferParams, ResourceManagementScope,
};
use crate::module::main_renderer::resources::MaterialPipelineParams;
use crate::module::main_renderer::stage::{FrameView, RenderStage, StageRegistry};
use crate::module::scene::N_MAX_OBJECTS;
use common::glm::{Vec2, Vec4};
use common::rayon;
use common::utils::prev_power_of_two;
use shader_ids::shader_variant;
use std::mem;
use std::sync::Arc;
use vk_wrapper::buffer::BufferHandleImpl;
use vk_wrapper::image::ImageParams;
use vk_wrapper::sampler::SamplerClamp;
use vk_wrapper::{
    AccessFlags, Attachment, AttachmentRef, BindingRes, BufferUsageFlags, ClearValue, CmdList, Device,
    Format, ImageLayout, ImageMod, ImageUsageFlags, LoadStore, Pipeline, PipelineStageFlags, QueueType,
    RenderPass, Sampler, SamplerFilter, SamplerMipmap, Subpass, SubpassDependency,
};

const TRANSLUCENCY_N_DEPTH_LAYERS: u32 = shader_ids::OIT_N_CLOSEST_LAYERS;

pub type VisibilityType = u32;

pub struct DepthStage {
    device: Arc<Device>,
    depth_render_pass: Arc<RenderPass>,

    depth_pyramid_pipeline: Arc<Pipeline>,
    depth_sampler: Arc<Sampler>,
    cull_pipeline: Arc<Pipeline>,

    depth_write_pipe: PipelineKindId,
    translucency_depths_pipe: PipelineKindId,
}

#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct CullObject {
    pub sphere: Vec4,
    pub id: u32,
}

#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct DepthPyramidConstants {
    out_size: Vec2,
}

#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct CullConstants {
    pyramid_size: Vec2,
    max_pyramid_levels: u32,
    object_count: u32,
}

impl DepthStage {
    pub const RES_DEPTH_IMAGE: &'static str = "depth_image";
    pub const RES_VISIBILITY_HOST_BUFFER: &'static str = "visibility_host_buffer";
    pub const RES_TRANSLUCENCY_DEPTHS_IMAGE: &'static str = "translucency_depths_image";
    pub const RES_TRANSLUCENCY_COLORS_IMAGE: &'static str = "translucency_colors_image";

    pub fn new(device: &Arc<Device>, registry: &mut StageRegistry) -> Self {
        let depth_render_pass = device
            .create_render_pass(
                &[Attachment {
                    format: Format::D32_FLOAT,
                    init_layout: ImageLayout::UNDEFINED,
                    final_layout: ImageLayout::SHADER_READ,
                    load_store: LoadStore::InitClearFinalStore,
                }],
                &[
                    Subpass::new().with_depth(AttachmentRef {
                        index: 0,
                        layout: ImageLayout::DEPTH_STENCIL_ATTACHMENT,
                    }),
                    Subpass::new()
                        .with_input(vec![AttachmentRef {
                            index: 0,
                            layout: ImageLayout::DEPTH_STENCIL_READ,
                        }])
                        .with_depth(AttachmentRef {
                            index: 0,
                            layout: ImageLayout::DEPTH_STENCIL_READ,
                        }),
                ],
                &[
                    SubpassDependency {
                        src_subpass: 0,
                        dst_subpass: 1,
                        src_stage_mask: PipelineStageFlags::ALL_GRAPHICS,
                        dst_stage_mask: PipelineStageFlags::ALL_GRAPHICS,
                        src_access_mask: AccessFlags::MEMORY_READ | AccessFlags::MEMORY_WRITE,
                        dst_access_mask: AccessFlags::MEMORY_READ | AccessFlags::MEMORY_WRITE,
                    },
                    SubpassDependency {
                        src_subpass: 1,
                        dst_subpass: Subpass::EXTERNAL,
                        src_stage_mask: PipelineStageFlags::ALL_GRAPHICS,
                        dst_stage_mask: PipelineStageFlags::COMPUTE,
                        src_access_mask: AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
                            | AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                            | AccessFlags::INPUT_ATTACHMENT_READ,
                        dst_access_mask: AccessFlags::SHADER_READ,
                    },
                ],
            )
            .unwrap();

        // Depth pyramid pipeline
        // -----------------------------------------------------------------------------------------------------------------
        let depth_pyramid_compute = device
            .create_compute_shader(
                include_bytes!("../../../../shaders/build/depth_pyramid.comp.spv"),
                "depth_pyramid",
            )
            .unwrap();
        let depth_pyramid_signature = device
            .create_pipeline_signature(&[depth_pyramid_compute], &[])
            .unwrap();
        let depth_pyramid_pipeline = device.create_compute_pipeline(&depth_pyramid_signature).unwrap();
        let depth_sampler = device
            .create_sampler(
                SamplerFilter::NEAREST,
                SamplerFilter::NEAREST,
                SamplerMipmap::NEAREST,
                SamplerClamp::CLAMP_TO_EDGE,
                1.0,
            )
            .unwrap();

        // Cull pipeline
        // -----------------------------------------------------------------------------------------------------------------
        let cull_compute = device
            .create_compute_shader(include_bytes!("../../../../shaders/build/cull.comp.spv"), "cull")
            .unwrap();
        let cull_signature = device.create_pipeline_signature(&[cull_compute], &[]).unwrap();
        let cull_pipeline = device.create_compute_pipeline(&cull_signature).unwrap();

        Self {
            device: Arc::clone(device),
            depth_render_pass,
            depth_pyramid_pipeline,
            depth_sampler,
            cull_pipeline,
            depth_write_pipe: registry.pipeline_kind(),
            translucency_depths_pipe: registry.pipeline_kind(),
        }
    }
}

impl RenderStage for DepthStage {
    fn name(&self) -> &'static str {
        "depth_pass"
    }

    fn register_pipeline_kind(&self, params: MaterialPipelineParams, pipeline_set: &mut MaterialPipelineSet) {
        let depth_signature = &params.signatures[&shader_variant::DEPTH_SOLID];
        let translucency_depth_signature = &params.signatures[&shader_variant::DEPTH_TRANSPARENT];

        pipeline_set.prepare_pipeline(
            self.depth_write_pipe,
            &PipelineConfig {
                render_pass: &self.depth_render_pass,
                signature: depth_signature,
                subpass_index: 0,
                cull: params.cull,
                blend_attachments: &[],
                depth_test: true,
                depth_write: true,
                spec_consts: &[],
            },
        );
        pipeline_set.prepare_pipeline(
            self.translucency_depths_pipe,
            &PipelineConfig {
                render_pass: &self.depth_render_pass,
                signature: translucency_depth_signature,
                subpass_index: 1,
                cull: params.cull,
                blend_attachments: &[],
                depth_test: true,
                depth_write: false,
                spec_consts: &[],
            },
        );
    }

    fn run(&mut self, cl: &mut CmdList, resources: &ResourceManagementScope, ctx: &FrameView) {
        let available_threads = rayon::current_num_threads();

        let depth_cmd_lists = resources.request_cmd_lists(
            "depth-secondary",
            CmdListParams::secondary(QueueType::Graphics).with_count(available_threads),
        );
        let translucency_depths_cmd_lists = resources.request_cmd_lists(
            "depth-secondary-translucency_depths",
            CmdListParams::secondary(QueueType::Graphics).with_count(available_threads),
        );

        let depth_image = resources.request_image(
            Self::RES_DEPTH_IMAGE,
            ImageParams::d2(
                Format::D32_FLOAT,
                ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                    | ImageUsageFlags::INPUT_ATTACHMENT
                    | ImageUsageFlags::SAMPLED
                    | ImageUsageFlags::TRANSFER_SRC,
                ctx.render_size,
            ),
        );
        let depth_pyramid_image = resources.request_image(
            "depth_pyramid",
            ImageParams::d2(
                Format::R32_FLOAT,
                ImageUsageFlags::SAMPLED | ImageUsageFlags::STORAGE,
                // Note: prev_power_of_two makes sure all reductions are at most by 2x2
                // which makes sure they are conservative
                (
                    prev_power_of_two(ctx.render_size.0),
                    prev_power_of_two(ctx.render_size.1),
                ),
            )
            .with_preferred_mip_levels(0),
        );

        let depth_pyramid_views = resources.request(
            "depth_pyramid_views",
            (Arc::clone(&depth_pyramid_image),),
            |(depth_pyramid_image,), _| {
                let views = (0..depth_pyramid_image.mip_levels())
                    .map(|i| {
                        depth_pyramid_image
                            .create_view_named(&format!("view-mip{}", i))
                            .base_mip_level(i)
                            .mip_level_count(1)
                            .build()
                            .unwrap()
                    })
                    .collect::<Vec<_>>();
                Arc::new(views)
            },
        );
        let depth_pyramid_levels = depth_pyramid_image.mip_levels();

        let depth_pyramid_descs = resources.request_descriptors(
            "depth-pyramid-descs",
            self.depth_pyramid_pipeline.signature(),
            0,
            depth_pyramid_levels as usize,
        );

        let translucency_depths_image = resources.request_device_buffer(
            Self::RES_TRANSLUCENCY_DEPTHS_IMAGE,
            DeviceBufferParams::new(
                BufferUsageFlags::STORAGE | BufferUsageFlags::TRANSFER_DST,
                mem::size_of::<u32>() as u64,
                (ctx.render_size.0 * ctx.render_size.1 * TRANSLUCENCY_N_DEPTH_LAYERS) as u64,
            ),
        );

        // Owned here, though the g-buffer pass writes it: this stage records first in the frame's
        // submit and binds both translucency resources to the per-frame set before any recording
        // uses it. Updating the set later would invalidate the already recorded command buffers.
        let translucency_colors_image = resources.request_image(
            Self::RES_TRANSLUCENCY_COLORS_IMAGE,
            ImageParams::d2_array(
                Format::RGBA16_FLOAT,
                ImageUsageFlags::STORAGE | ImageUsageFlags::TRANSFER_DST,
                (ctx.render_size.0, ctx.render_size.1, TRANSLUCENCY_N_DEPTH_LAYERS),
            ),
        );

        let framebuffer = resources.request(
            "depth-framebuffer",
            (
                ctx.render_size,
                Arc::clone(&self.depth_render_pass),
                Arc::clone(&depth_image),
            ),
            |(render_size, render_pass, depth_image), _| {
                render_pass
                    .create_framebuffer(
                        *render_size,
                        &[(0, ImageMod::OverrideImage(Arc::clone(depth_image)))],
                    )
                    .unwrap()
            },
        );

        let cull_host_buffer = resources.request_host_buffer::<CullObject>(
            "cull_host_buffer",
            HostBufferParams::new(BufferUsageFlags::TRANSFER_SRC, N_MAX_OBJECTS as u64),
        );

        let cull_buffer = resources.request_device_buffer(
            "cull_buffer",
            DeviceBufferParams::new(
                BufferUsageFlags::STORAGE | BufferUsageFlags::TRANSFER_DST,
                mem::size_of::<CullObject>() as u64,
                N_MAX_OBJECTS as u64,
            ),
        );

        let visibility_buffer = resources.request_device_buffer(
            "visibility_buffer",
            DeviceBufferParams::new(
                BufferUsageFlags::STORAGE | BufferUsageFlags::TRANSFER_SRC | BufferUsageFlags::TRANSFER_DST,
                mem::size_of::<u32>() as u64,
                N_MAX_OBJECTS as u64,
            ),
        );

        let visibility_host_buffer = resources.request_host_buffer::<VisibilityType>(
            Self::RES_VISIBILITY_HOST_BUFFER,
            HostBufferParams::new(BufferUsageFlags::TRANSFER_DST, N_MAX_OBJECTS as u64),
        );

        let cull_descriptor =
            resources.request_descriptors("depth-cull-desc", self.cull_pipeline.signature(), 0, 1);

        // ----------------------------------------------------------------------------------

        unsafe {
            self.device.update_descriptor_set(
                ctx.per_frame_set,
                &[
                    ctx.per_frame_pool.create_binding(
                        shader_ids::BINDING_TRANSPARENCY_DEPTHS,
                        0,
                        BindingRes::Buffer(translucency_depths_image.handle()),
                    ),
                    ctx.per_frame_pool.create_binding(
                        shader_ids::BINDING_TRANSPARENCY_COLORS,
                        0,
                        BindingRes::Image(Arc::clone(&translucency_colors_image), None, ImageLayout::GENERAL),
                    ),
                    ctx.per_frame_pool.create_binding(
                        shader_ids::BINDING_SOLID_DEPTHS,
                        0,
                        BindingRes::Image(Arc::clone(&depth_image), None, ImageLayout::DEPTH_STENCIL_READ),
                    ),
                    ctx.per_frame_pool.create_binding(
                        shader_ids::BINDING_SCENE_DEPTH,
                        0,
                        BindingRes::Image(
                            Arc::clone(&depth_image),
                            Some(Arc::clone(&self.depth_sampler)),
                            ImageLayout::DEPTH_STENCIL_READ,
                        ),
                    ),
                ],
            );

            for (i, set) in depth_pyramid_descs.sets().iter().enumerate() {
                self.device.update_descriptor_set(
                    *set,
                    &[
                        depth_pyramid_descs.create_binding(
                            0,
                            0,
                            if i == 0 {
                                BindingRes::ImageView(
                                    Arc::clone(depth_image.view()),
                                    Some(Arc::clone(&self.depth_sampler)),
                                    ImageLayout::SHADER_READ,
                                )
                            } else {
                                BindingRes::ImageView(
                                    Arc::clone(&depth_pyramid_views[i - 1]),
                                    Some(Arc::clone(&self.depth_sampler)),
                                    ImageLayout::GENERAL,
                                )
                            },
                        ),
                        depth_pyramid_descs.create_binding(
                            1,
                            0,
                            BindingRes::ImageView(
                                Arc::clone(&depth_pyramid_views[i]),
                                None,
                                ImageLayout::GENERAL,
                            ),
                        ),
                    ],
                );
            }

            self.device.update_descriptor_set(
                cull_descriptor.get(0),
                &[
                    cull_descriptor.create_binding(
                        0,
                        0,
                        BindingRes::Image(
                            Arc::clone(&depth_pyramid_image),
                            Some(Arc::clone(&self.depth_sampler)),
                            ImageLayout::GENERAL,
                        ),
                    ),
                    cull_descriptor.create_binding(
                        1,
                        0,
                        BindingRes::BufferRange(
                            ctx.per_frame_ub.handle(),
                            0..mem::size_of::<FrameInfo>() as u64,
                        ),
                    ),
                    cull_descriptor.create_binding(2, 0, BindingRes::Buffer(cull_buffer.handle())),
                    cull_descriptor.create_binding(3, 0, BindingRes::Buffer(visibility_buffer.handle())),
                ],
            )
        };

        SplitPass {
            render_pass: &self.depth_render_pass,
            framebuffer: &framebuffer,
            solid_pipe: self.depth_write_pipe,
            translucent_pipe: self.translucency_depths_pipe,
        }
        .record(
            &mut depth_cmd_lists.lock(),
            &mut translucency_depths_cmd_lists.lock(),
            &ctx.draw_list.main,
            |_| true,
            ctx,
        );

        let cull_objects: Vec<_> = ctx
            .draw_list
            .main
            .iter()
            .map(|item| CullObject {
                sphere: item.sphere,
                id: item.entity_index,
            })
            .collect();
        let n_frustum_visible_objects = cull_objects.len();

        cull_host_buffer.lock().write(0, &cull_objects);

        // ----------------------------------------------------------------------------------

        if resources.was_created(Self::RES_TRANSLUCENCY_DEPTHS_IMAGE) {
            // Fill closest depths with the farthest value (z is reversed). Afterwards the
            // g-buffer merge pass resets the layers it used, so no fill is needed per frame.
            cl.fill_buffer(&*translucency_depths_image, shader_ids::FARTHEST_DEPTH_UINT);
            cl.barrier_buffer(
                PipelineStageFlags::TRANSFER,
                PipelineStageFlags::PIXEL_SHADER,
                &[translucency_depths_image
                    .barrier()
                    .src_access_mask(AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(AccessFlags::SHADER_WRITE | AccessFlags::SHADER_READ)],
            );
        } else {
            // Wait for the reset by the previous frame's merge pass
            cl.barrier_buffer(
                PipelineStageFlags::PIXEL_SHADER,
                PipelineStageFlags::PIXEL_SHADER,
                &[translucency_depths_image
                    .barrier()
                    .src_access_mask(AccessFlags::SHADER_WRITE)
                    .dst_access_mask(AccessFlags::SHADER_WRITE | AccessFlags::SHADER_READ)],
            );
        }

        if resources.was_created(Self::RES_TRANSLUCENCY_COLORS_IMAGE) {
            // Afterwards the g-buffer merge pass resets the layers it used, so no clear is needed per frame
            cl.barrier_image(
                PipelineStageFlags::TOP_OF_PIPE,
                PipelineStageFlags::TRANSFER,
                &[translucency_colors_image
                    .barrier()
                    .dst_access_mask(AccessFlags::TRANSFER_WRITE)
                    .old_layout(ImageLayout::UNDEFINED)
                    .new_layout(ImageLayout::GENERAL)],
            );
            cl.clear_image(
                &translucency_colors_image,
                ImageLayout::GENERAL,
                ClearValue::ColorF32([0.0; 4]),
            );
            cl.barrier_image(
                PipelineStageFlags::TRANSFER,
                PipelineStageFlags::PIXEL_SHADER,
                &[translucency_colors_image
                    .barrier()
                    .src_access_mask(AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(AccessFlags::SHADER_WRITE)
                    .layout(ImageLayout::GENERAL)],
            );
        }

        // Render solid objects
        cl.begin_label("depth");
        cl.begin_render_pass(
            &self.depth_render_pass,
            &framebuffer,
            // 0.0 due to reversed-z
            &[ClearValue::Depth(0.0)],
            true,
        );
        cl.execute_secondary(depth_cmd_lists.lock().iter());

        // Find closest depths of translucent objects
        cl.next_subpass(true);
        cl.execute_secondary(translucency_depths_cmd_lists.lock().iter());
        cl.end_render_pass();
        cl.end_label();

        // Build depth pyramid
        // ----------------------------------------------------------------------------------------
        // depth_image layout transition (DEPTH_STENCIL_READ -> SHADER_READ) and synchronization with
        // COMPUTE are handled by depth_render_pass's external SubpassDependency.
        cl.barrier_image(
            PipelineStageFlags::TOP_OF_PIPE,
            PipelineStageFlags::COMPUTE,
            &[depth_pyramid_image
                .barrier()
                .dst_access_mask(AccessFlags::SHADER_WRITE)
                .old_layout(ImageLayout::UNDEFINED)
                .new_layout(ImageLayout::GENERAL)],
        );

        cl.bind_pipeline(&self.depth_pyramid_pipeline);

        let mut out_size = depth_pyramid_image.size_2d();

        for i in 0..(depth_pyramid_image.mip_levels() as usize) {
            cl.bind_compute_inputs(
                self.depth_pyramid_pipeline.signature(),
                0,
                &[depth_pyramid_descs.get(i)],
                &[],
            );

            let constants = DepthPyramidConstants {
                out_size: Vec2::new(out_size.0 as f32, out_size.1 as f32),
            };
            cl.push_constants(self.depth_pyramid_pipeline.signature(), &constants);

            let n_groups = calc_group_count_2d(out_size);
            cl.dispatch(n_groups.0, n_groups.1, 1);

            cl.barrier_image(
                PipelineStageFlags::COMPUTE,
                PipelineStageFlags::COMPUTE,
                &[depth_pyramid_image
                    .barrier()
                    .src_access_mask(AccessFlags::SHADER_WRITE)
                    .dst_access_mask(AccessFlags::SHADER_READ)
                    .old_layout(ImageLayout::GENERAL)
                    .new_layout(ImageLayout::GENERAL)
                    .mip_levels(i as u32, 1)],
            );

            out_size = ((out_size.0 >> 1).max(1), (out_size.1 >> 1).max(1));
        }

        cl.barrier_image(
            PipelineStageFlags::COMPUTE,
            PipelineStageFlags::BOTTOM_OF_PIPE,
            &[depth_image
                .barrier()
                .src_access_mask(AccessFlags::SHADER_READ)
                .dst_access_mask(Default::default())
                .old_layout(ImageLayout::SHADER_READ)
                .new_layout(ImageLayout::DEPTH_STENCIL_READ)],
        );

        // Compute visibilities
        // ----------------------------------------------------------------------------------------

        cl.copy_buffer_to_device(
            &*cull_host_buffer.lock(),
            0,
            &*cull_buffer,
            0,
            n_frustum_visible_objects as u64,
        );
        // Objects the cull pass does not test (outside the frustum, inactive) count as visible:
        // the g-buffer stage uses this result in the next frame and tests the frustum itself.
        cl.fill_buffer(&*visibility_buffer, 1);

        cl.barrier_buffer(
            PipelineStageFlags::TRANSFER,
            PipelineStageFlags::COMPUTE,
            &[
                cull_buffer
                    .barrier()
                    .src_access_mask(AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(AccessFlags::SHADER_READ),
                visibility_buffer
                    .barrier()
                    .src_access_mask(AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(AccessFlags::SHADER_WRITE | AccessFlags::SHADER_READ),
            ],
        );

        cl.bind_pipeline(&self.cull_pipeline);
        cl.bind_compute_inputs(self.cull_pipeline.signature(), 0, &[cull_descriptor.get(0)], &[]);

        let pyramid_size = depth_pyramid_image.size_2d();
        let constants = CullConstants {
            pyramid_size: Vec2::new(pyramid_size.0 as f32, pyramid_size.1 as f32),
            max_pyramid_levels: depth_pyramid_image.mip_levels(),
            object_count: n_frustum_visible_objects as u32,
        };
        cl.push_constants(self.cull_pipeline.signature(), &constants);

        let n_groups = calc_group_count_1d(n_frustum_visible_objects as u32);
        cl.dispatch(n_groups, 1, 1);

        cl.barrier_buffer(
            PipelineStageFlags::COMPUTE,
            PipelineStageFlags::TRANSFER,
            &[visibility_buffer
                .barrier()
                .src_access_mask(AccessFlags::SHADER_WRITE)
                .dst_access_mask(AccessFlags::TRANSFER_READ)],
        );

        let object_count = ctx.ordered_entities.len() as u32;
        cl.copy_buffer_to_host(
            &*visibility_buffer,
            0,
            &*visibility_host_buffer.lock(),
            0,
            object_count as u64,
        );
    }
}
