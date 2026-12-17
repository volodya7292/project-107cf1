use crate::ecs::component::MeshRenderConfigC;
use crate::ecs::component::internal::HierarchyCacheC;
use crate::ecs::component::render_config::RenderLayer;
use crate::module::main_renderer::camera::Frustum;
use crate::module::main_renderer::material_pipeline::{MaterialPipelineSet, PipelineConfig, PipelineKindId};
use crate::module::main_renderer::resource_manager::{
    CmdListParams, DeviceBufferParams, HostBufferParams, ResourceManagementScope,
};
use crate::module::main_renderer::resources::{GENERAL_OBJECT_DESCRIPTOR_IDX, MaterialPipelineParams};
use crate::module::main_renderer::stage::{FrameContext, RenderStage, StageContext, StageRunResult};
use crate::module::main_renderer::vertex_mesh::VertexMeshCmdList;
use crate::module::main_renderer::{
    FrameInfo, calc_group_count_1d, calc_group_count_2d, camera, compose_descriptor_sets,
};
use crate::module::scene::N_MAX_OBJECTS;
use common::glm::{Mat4, Vec2, Vec3, Vec4};
use common::parking_lot::Mutex;
use common::rayon::prelude::*;
use common::utils::prev_power_of_two;
use common::{glm, rayon};
use shader_ids::shader_variant;
use std::mem;
use std::sync::Arc;
use vk_wrapper::buffer::BufferHandleImpl;
use vk_wrapper::image::ImageParams;
use vk_wrapper::sampler::SamplerClamp;
use vk_wrapper::{
    AccessFlags, Attachment, AttachmentRef, BindingRes, BufferUsageFlags, ClearValue, CmdList, Device,
    Format, Framebuffer, ImageLayout, ImageMod, ImageUsageFlags, LoadStore, Pipeline, PipelineStageFlags,
    QueueType, RenderPass, Sampler, SamplerFilter, SamplerMipmap, Subpass, SubpassDependency,
};

const TRANSLUCENCY_N_DEPTH_LAYERS: u32 = shader_ids::OIT_N_CLOSEST_LAYERS;

pub type VisibilityType = u32;

pub struct DepthStage {
    device: Arc<Device>,
    depth_render_pass: Arc<RenderPass>,

    depth_pyramid_pipeline: Arc<Pipeline>,
    depth_sampler: Arc<Sampler>,
    cull_pipeline: Arc<Pipeline>,

    shadow_map_render_pass: Arc<RenderPass>,

    depth_write_pipe: PipelineKindId,
    translucency_depths_pipe: PipelineKindId,
    shadow_map_pipe: PipelineKindId,
    frame_infos_indices: Vec<usize>,
    last_light_proj: Mat4,
    last_light_view: Mat4,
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
    pub const MAIN_LIGHT_DIR: Vec3 = Vec3::new(0.0, -1.0, 0.0);
    pub const RES_DEPTH_IMAGE: &'static str = "depth_image";
    pub const RES_VISIBILITY_HOST_BUFFER: &'static str = "visibility_host_buffer";
    pub const RES_TRANSLUCENCY_DEPTHS_IMAGE: &'static str = "translucency_depths_image";
    pub const RES_TRANSLUCENCY_COLORS_IMAGE: &'static str = "translucency_colors_image";
    pub const RES_MAIN_SHADOW_MAP: &'static str = "main_shadow_map";
    pub const RES_LIGHT_VIEW: &'static str = "depth-main_light_view";
    pub const RES_LIGHT_PROJ: &'static str = "depth-main_light_proj";

    pub fn new(device: &Arc<Device>) -> Self {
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

        let shadow_map_render_pass = device
            .create_render_pass(
                &[Attachment {
                    format: Format::D32_FLOAT,
                    init_layout: ImageLayout::UNDEFINED,
                    final_layout: ImageLayout::SHADER_READ,
                    load_store: LoadStore::InitClearFinalStore,
                }],
                &[Subpass::new().with_depth(AttachmentRef {
                    index: 0,
                    layout: ImageLayout::DEPTH_STENCIL_ATTACHMENT,
                })],
                &[],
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
            shadow_map_render_pass,
            depth_write_pipe: u32::MAX,
            translucency_depths_pipe: u32::MAX,
            shadow_map_pipe: u32::MAX,
            frame_infos_indices: vec![],
            last_light_proj: Default::default(),
            last_light_view: Default::default(),
        }
    }

    fn record_depth_cmd_lists(
        &mut self,
        depth_cls: &mut [CmdList],
        depth_translucency_cls: &mut [CmdList],
        framebuffer: &Framebuffer,
        ctx: &StageContext,
    ) -> Vec<CullObject> {
        let mat_pipelines = ctx.material_pipelines;
        let object_count = ctx.ordered_entities.len();
        let draw_count_step = object_count / depth_cls.len() + 1;
        let cull_objects = Mutex::new(Vec::<CullObject>::with_capacity(object_count));

        let proj_mat = ctx.active_camera.projection();
        let view_mat = camera::create_view_matrix(&ctx.relative_camera_pos, ctx.active_camera.rotation());
        let frustum = Frustum::new(&(proj_mat * view_mat));

        depth_cls
            .par_iter_mut()
            .zip(depth_translucency_cls)
            .enumerate()
            .for_each(|(i, (cl_sol, cl_trans))| {
                let mut curr_cull_objects = Vec::with_capacity(draw_count_step);

                cl_sol
                    .begin_secondary_graphics(false, &self.depth_render_pass, 0, Some(framebuffer))
                    .unwrap();
                cl_trans
                    .begin_secondary_graphics(false, &self.depth_render_pass, 1, Some(framebuffer))
                    .unwrap();

                for j in 0..draw_count_step {
                    let entity_index = i * draw_count_step + j;
                    if entity_index >= object_count {
                        break;
                    }

                    let renderable_id = ctx.ordered_entities[entity_index];
                    let entry = ctx.storage.entry(&renderable_id).unwrap();

                    let (Some(h_cache), Some(render_config), Some(vertex_mesh)) = (
                        entry.get::<HierarchyCacheC>(),
                        entry.get::<MeshRenderConfigC>(),
                        ctx.curr_vertex_meshes.get(&renderable_id),
                    ) else {
                        continue;
                    };

                    if render_config.render_layer != RenderLayer::Main
                        || !h_cache.active
                        || vertex_mesh.is_empty()
                    {
                        continue;
                    }

                    if let Some(sphere) = vertex_mesh.sphere() {
                        let center = sphere.center() + h_cache.position_f32();
                        let radius = sphere.radius() * h_cache.scale.max();
                        let max_dist = ctx.fog_end + radius;

                        if (ctx.fog_end > 0.0
                            && (center - ctx.relative_camera_pos).norm_squared() >= max_dist * max_dist)
                            || !frustum.is_sphere_visible(&center, radius)
                        {
                            continue;
                        }

                        curr_cull_objects.push(CullObject {
                            sphere: Vec4::new(center.x, center.y, center.z, radius),
                            id: entity_index as u32,
                        });
                    } else {
                        curr_cull_objects.push(CullObject {
                            sphere: Default::default(),
                            id: entity_index as u32,
                        });
                    }

                    let Some(mat_pipeline) = mat_pipelines.get(render_config.mat_pipeline as usize) else {
                        continue;
                    };
                    let renderable = &ctx.renderables[&renderable_id];

                    let (cl, pipeline_id) = if render_config.translucent {
                        (&mut *cl_trans, self.translucency_depths_pipe)
                    } else {
                        (&mut *cl_sol, self.depth_write_pipe)
                    };
                    let pipeline = mat_pipeline.get_pipeline(pipeline_id).unwrap();
                    let signature = pipeline.signature();
                    cl.bind_pipeline(pipeline);

                    let descriptors = compose_descriptor_sets(
                        ctx.g_per_frame_in,
                        mat_pipeline.per_frame_desc,
                        renderable.descriptor_sets[GENERAL_OBJECT_DESCRIPTOR_IDX],
                    );

                    cl.bind_graphics_inputs(
                        signature,
                        0,
                        &descriptors,
                        &[
                            self.frame_infos_indices[0] as u32 * ctx.per_frame_ub.element_size() as u32,
                            renderable.uniform_buf_index as u32
                                * ctx.uniform_buffer_basic.element_size() as u32,
                        ],
                    );

                    cl.bind_and_draw_vertex_mesh(vertex_mesh);
                }

                cl_sol.end().unwrap();
                cl_trans.end().unwrap();

                cull_objects.lock().extend(curr_cull_objects);
            });

        cull_objects.into_inner()
    }

    fn record_main_shadow_map_cmd_lists(
        &self,
        cls: &mut [CmdList],
        framebuffer: &Framebuffer,
        ctx: &StageContext,
        proj_view: &Mat4,
    ) {
        let mat_pipelines = ctx.material_pipelines;
        let object_count = ctx.ordered_entities.len();
        let draw_count_step = object_count / cls.len() + 1;
        let frustum = Frustum::new(proj_view);

        cls.par_iter_mut().enumerate().for_each(|(i, cl)| {
            cl.begin_secondary_graphics(false, framebuffer.render_pass(), 0, Some(framebuffer))
                .unwrap();

            for j in 0..draw_count_step {
                let entity_index = i * draw_count_step + j;
                if entity_index >= object_count {
                    break;
                }

                let renderable_id = ctx.ordered_entities[entity_index];
                let entry = ctx.storage.entry(&renderable_id).unwrap();

                let (Some(h_cache), Some(render_config), Some(vertex_mesh)) = (
                    entry.get::<HierarchyCacheC>(),
                    entry.get::<MeshRenderConfigC>(),
                    ctx.curr_vertex_meshes.get(&renderable_id),
                ) else {
                    continue;
                };

                if render_config.render_layer != RenderLayer::Main
                    || !h_cache.active
                    || render_config.translucent
                    || vertex_mesh.is_empty()
                {
                    continue;
                }

                if let Some(sphere) = vertex_mesh.sphere() {
                    let center = sphere.center() + h_cache.position_f32();
                    let radius = sphere.radius() * h_cache.scale.max();

                    if !frustum.is_sphere_visible(&center, radius) {
                        continue;
                    }
                }

                let Some(mat_pipeline) = mat_pipelines.get(render_config.mat_pipeline as usize) else {
                    continue;
                };
                let renderable = &ctx.renderables[&renderable_id];

                let pipeline = mat_pipeline.get_pipeline(self.shadow_map_pipe).unwrap();
                let signature = pipeline.signature();
                cl.bind_pipeline(pipeline);

                let descriptors = compose_descriptor_sets(
                    ctx.g_per_frame_in,
                    mat_pipeline.per_frame_desc,
                    renderable.descriptor_sets[GENERAL_OBJECT_DESCRIPTOR_IDX],
                );

                cl.bind_graphics_inputs(
                    signature,
                    0,
                    &descriptors,
                    &[
                        self.frame_infos_indices[1] as u32 * ctx.per_frame_ub.element_size() as u32,
                        renderable.uniform_buf_index as u32 * ctx.uniform_buffer_basic.element_size() as u32,
                    ],
                );

                cl.bind_and_draw_vertex_mesh(vertex_mesh);
            }

            cl.end().unwrap();
        });
    }

    fn gen_shadow_maps(&mut self, cl: &mut CmdList, resources: &ResourceManagementScope, ctx: &StageContext) {
        let available_threads = rayon::current_num_threads();
        let cmd_lists = resources.request_cmd_lists(
            "depth-main_shadow_map_cl",
            CmdListParams::secondary(QueueType::Graphics).with_count(available_threads),
        );

        // TODO: may be extract this to renderer settings
        let shadow_map_size = (1024, 1024);

        let main_shadow_map = resources.request_image(
            Self::RES_MAIN_SHADOW_MAP,
            ImageParams::d2(
                Format::D32_FLOAT,
                ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | ImageUsageFlags::SAMPLED,
                shadow_map_size,
            ),
        );

        let main_shadow_framebuffer = resources.request(
            "depth-main_shadow_fb",
            (main_shadow_map,),
            |(main_shadow_map,), _| {
                self.shadow_map_render_pass
                    .create_framebuffer(
                        shadow_map_size,
                        &[(0, ImageMod::OverrideImage(Arc::clone(main_shadow_map)))],
                    )
                    .unwrap()
            },
        );

        self.record_main_shadow_map_cmd_lists(
            &mut cmd_lists.lock(),
            &main_shadow_framebuffer,
            ctx,
            &(self.last_light_proj * self.last_light_view),
        );

        // Render solid objects for each cascade
        cl.begin_label("shadow_map");
        cl.begin_render_pass(
            &self.shadow_map_render_pass,
            &main_shadow_framebuffer,
            &[ClearValue::Depth(0.0)],
            true,
        );
        cl.execute_secondary(cmd_lists.lock().iter());
        cl.end_render_pass();
        cl.end_label();

        resources.create(Self::RES_LIGHT_PROJ, Arc::new(self.last_light_proj));
        resources.create(Self::RES_LIGHT_VIEW, Arc::new(self.last_light_view));
    }
}

impl RenderStage for DepthStage {
    fn name(&self) -> &'static str {
        "depth_pass"
    }

    fn num_pipeline_kinds(&self) -> u32 {
        2
    }

    fn num_per_frame_infos(&self) -> u32 {
        // 1 + 1 // main depth map + main shadow depth map
        1
    }

    fn setup(&mut self, pipeline_kinds: &[PipelineKindId]) {
        self.depth_write_pipe = pipeline_kinds[0];
        self.translucency_depths_pipe = pipeline_kinds[1];
        // self.shadow_map_pipe = pipeline_kinds[2];
    }

    fn update_frame_infos(
        &mut self,
        _infos: &mut [FrameInfo],
        frame_infos_indices: &[usize],
        ctx: &FrameContext,
    ) {
        self.frame_infos_indices = frame_infos_indices.to_vec();

        let light_proj = glm::ortho_rh_zo(-256.0, 256.0, -256.0, 256.0, 512.0, 0.0);
        let light_view = glm::look_at_rh(
            &(ctx.relative_camera_pos + glm::vec3(0.0, 256.0, 0.0).component_mul(&(-ctx.main_light_dir))),
            &ctx.relative_camera_pos,
            &Vec3::new(0.0002324, 0.99922454, 0.0006574),
        );
        // let light_proj_view = light_proj * light_view;

        // let shadow_info = &mut infos[frame_infos_indices[1]];
        // shadow_info.camera = CameraInfo {
        //     pos: Default::default(), // TODO
        //     dir: Default::default(), // TODO
        //     proj: light_proj,
        //     view: light_view,
        //     view_inverse: Default::default(), // TODO
        //     proj_view: light_proj_view,
        //     z_near: 0.0,
        //     fovy: 0.0,
        // };
        // shadow_info.frame_size = glm::vec2(1024, 1024);

        self.last_light_proj = light_proj;
        self.last_light_view = light_view;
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
        // pipeline_set.prepare_pipeline(
        //     self.shadow_map_pipe,
        //     &PipelineConfig {
        //         render_pass: &self.shadow_map_render_pass,
        //         signature: &depth_signature,
        //         subpass_index: 0,
        //         cull: params.cull,
        //         blend_attachments: &[],
        //         depth_test: true,
        //         depth_write: true,
        //         spec_consts: &[],
        //     },
        // );
    }

    fn run(
        &mut self,
        cl: &mut CmdList,
        resources: &ResourceManagementScope,
        ctx: &StageContext,
    ) -> StageRunResult {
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
                    | ImageUsageFlags::SAMPLED,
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
                Format::RGBA8_UNORM,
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
                ctx.g_per_frame_in,
                &[
                    ctx.g_per_frame_pool.create_binding(
                        shader_ids::BINDING_TRANSPARENCY_DEPTHS,
                        0,
                        BindingRes::Buffer(translucency_depths_image.handle()),
                    ),
                    ctx.g_per_frame_pool.create_binding(
                        shader_ids::BINDING_TRANSPARENCY_COLORS,
                        0,
                        BindingRes::Image(Arc::clone(&translucency_colors_image), None, ImageLayout::GENERAL),
                    ),
                    ctx.g_per_frame_pool.create_binding(
                        shader_ids::BINDING_SOLID_DEPTHS,
                        0,
                        BindingRes::Image(Arc::clone(&depth_image), None, ImageLayout::DEPTH_STENCIL_READ),
                    ),
                    ctx.g_per_frame_pool.create_binding(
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

        let cull_objects = self.record_depth_cmd_lists(
            &mut depth_cmd_lists.lock(),
            &mut translucency_depths_cmd_lists.lock(),
            &framebuffer,
            ctx,
        );
        let n_frustum_visible_objects = cull_objects.len();

        cull_host_buffer.lock().write(0, &cull_objects);

        // ----------------------------------------------------------------------------------

        cl.begin(true).unwrap();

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

        // Render main shadow map
        // ----------------------------------------------------------------------------------------
        // self.gen_shadow_maps(cl, resources, ctx);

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

        cl.end().unwrap();

        StageRunResult::new()
    }
}
