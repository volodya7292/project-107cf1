use crate::ecs::component::MeshRenderConfigC;
use crate::ecs::component::internal::HierarchyCacheC;
use crate::ecs::component::render_config::RenderLayer;
use crate::ecs::component::uniform_data::BASIC_UNIFORM_BLOCK_MAX_SIZE;
use crate::module::main_renderer::camera::Frustum;
use crate::module::main_renderer::constants::MAX_FRAMES_IN_FLIGHT;
use crate::module::main_renderer::material_pipeline::{MaterialPipelineSet, PipelineConfig, PipelineKindId};
use crate::module::main_renderer::resource_manager::{CmdListParams, ResourceManagementScope};
use crate::module::main_renderer::resources::{GENERAL_OBJECT_DESCRIPTOR_IDX, MaterialPipelineParams};
use crate::module::main_renderer::stage::depth::{DepthStage, VisibilityType};
use crate::module::main_renderer::stage::{
    FrameContext, RenderStage, RenderStageId, StageContext, StageRunResult,
};
use crate::module::main_renderer::vertex_mesh::VertexMeshCmdList;
use crate::module::main_renderer::{CameraInfo, FrameInfo, camera, compose_descriptor_sets};
use common::glm::Vec4;
use common::rayon::prelude::*;
use common::types::HashMap;
use common::{glm, rayon};
use entity_data::EntityId;
use shader_ids::shader_variant;
use std::iter;
use std::sync::Arc;
use vk_wrapper::image::ImageParams;
use vk_wrapper::{
    AccessFlags, Attachment, AttachmentRef, ClearValue, CmdList, Device, Format, Framebuffer, ImageLayout,
    ImageMod, ImageUsageFlags, LoadStore, PipelineStageFlags, QueueType, RenderPass, Subpass,
    SubpassDependency,
};

pub struct GBufferStage {
    color_pipe: PipelineKindId,
    color_with_blending_pipe: PipelineKindId,
    overlay_pipe: PipelineKindId,
    world_overlay_pipe: PipelineKindId,
    render_pass: Arc<RenderPass>,
    overlay_render_pass: Arc<RenderPass>,
    frame_infos_indices: Vec<usize>,
    /// Per frame slot: entity order of the slot's previous frame, which wrote the slot's occlusion
    /// result read while recording. Empty means no result yet, so everything counts as visible.
    prev_ordered_entities: [Vec<EntityId>; MAX_FRAMES_IN_FLIGHT],
}

impl GBufferStage {
    pub const POSITION_ATTACHMENT_ID: u32 = 0;
    pub const ALBEDO_ATTACHMENT_ID: u32 = 1;
    pub const SPECULAR_ATTACHMENT_ID: u32 = 2;
    pub const EMISSIVE_ATTACHMENT_ID: u32 = 3;
    pub const NORMAL_ATTACHMENT_ID: u32 = 4;
    pub const DEPTH_ATTACHMENT_ID: u32 = 5;
    pub const OVERLAY_ALBEDO_ATTACHMENT_ID: u32 = 0;
    pub const RES_FRAMEBUFFER: &'static str = "g-framebuffer";
    pub const RES_OVERLAY_FRAMEBUFFER: &'static str = "g-overlay_framebuffer";
    pub const RES_OVERLAY_DEPTH_IMAGE: &'static str = "g-overlay-depth";

    pub fn new(device: &Arc<Device>) -> Self {
        // Create G-Buffer pass resources
        // -----------------------------------------------------------------------------------------------------------------
        let render_pass = device
            .create_render_pass(
                &[
                    // Position
                    Attachment {
                        format: Format::RGBA32_FLOAT,
                        init_layout: ImageLayout::UNDEFINED,
                        final_layout: ImageLayout::SHADER_READ,
                        load_store: LoadStore::InitClearFinalStore,
                    },
                    // Albedo
                    Attachment {
                        format: Format::RGBA8_UNORM,
                        init_layout: ImageLayout::UNDEFINED,
                        final_layout: ImageLayout::SHADER_READ,
                        load_store: LoadStore::InitClearFinalStore,
                    },
                    // Specular
                    Attachment {
                        format: Format::RGBA8_UNORM,
                        init_layout: ImageLayout::UNDEFINED,
                        final_layout: ImageLayout::SHADER_READ,
                        load_store: LoadStore::InitClearFinalStore,
                    },
                    // Emission
                    Attachment {
                        format: Format::RGBA16_FLOAT,
                        init_layout: ImageLayout::UNDEFINED,
                        final_layout: ImageLayout::SHADER_READ,
                        load_store: LoadStore::InitClearFinalStore,
                    },
                    // Normal
                    Attachment {
                        format: Format::RG16_FLOAT,
                        init_layout: ImageLayout::UNDEFINED,
                        final_layout: ImageLayout::SHADER_READ,
                        load_store: LoadStore::InitClearFinalStore,
                    },
                    // Depth (read)
                    Attachment {
                        format: Format::D32_FLOAT,
                        init_layout: ImageLayout::DEPTH_STENCIL_READ,
                        final_layout: ImageLayout::DEPTH_STENCIL_READ,
                        load_store: LoadStore::InitLoadFinalStore,
                    },
                ],
                &[
                    // Solid-colors pass
                    Subpass::new()
                        .with_color(vec![
                            AttachmentRef {
                                index: 0,
                                layout: ImageLayout::COLOR_ATTACHMENT,
                            },
                            AttachmentRef {
                                index: 1,
                                layout: ImageLayout::COLOR_ATTACHMENT,
                            },
                            AttachmentRef {
                                index: 2,
                                layout: ImageLayout::COLOR_ATTACHMENT,
                            },
                            AttachmentRef {
                                index: 3,
                                layout: ImageLayout::COLOR_ATTACHMENT,
                            },
                            AttachmentRef {
                                index: 4,
                                layout: ImageLayout::COLOR_ATTACHMENT,
                            },
                        ])
                        .with_depth(AttachmentRef {
                            index: 5,
                            layout: ImageLayout::DEPTH_STENCIL_READ,
                        }),
                    // Transparent pass (writes tail-blended albedo to gAlbedo)
                    Subpass::new()
                        .with_color(vec![AttachmentRef {
                            index: Self::ALBEDO_ATTACHMENT_ID,
                            layout: ImageLayout::COLOR_ATTACHMENT,
                        }])
                        .with_depth(AttachmentRef {
                            index: Self::DEPTH_ATTACHMENT_ID,
                            layout: ImageLayout::DEPTH_STENCIL_READ,
                        }),
                ],
                &[
                    SubpassDependency {
                        src_subpass: 0,
                        dst_subpass: 1,
                        src_stage_mask: PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                            | PipelineStageFlags::PIXEL_SHADER,
                        dst_stage_mask: PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                            | PipelineStageFlags::PIXEL_SHADER,
                        src_access_mask: AccessFlags::COLOR_ATTACHMENT_WRITE
                            | AccessFlags::MEMORY_READ
                            | AccessFlags::MEMORY_WRITE,
                        dst_access_mask: AccessFlags::COLOR_ATTACHMENT_READ
                            | AccessFlags::COLOR_ATTACHMENT_WRITE
                            | AccessFlags::MEMORY_READ
                            | AccessFlags::MEMORY_WRITE,
                    },
                    SubpassDependency {
                        src_subpass: 1,
                        dst_subpass: Subpass::EXTERNAL,
                        src_stage_mask: PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                            | PipelineStageFlags::PIXEL_SHADER,
                        dst_stage_mask: PipelineStageFlags::PIXEL_SHADER,
                        src_access_mask: AccessFlags::COLOR_ATTACHMENT_WRITE | AccessFlags::SHADER_WRITE,
                        dst_access_mask: AccessFlags::SHADER_READ,
                    },
                ],
            )
            .unwrap();

        let overlay_render_pass = device
            .create_render_pass(
                &[
                    // Albedo
                    Attachment {
                        format: Format::RGBA16_FLOAT,
                        init_layout: ImageLayout::UNDEFINED,
                        final_layout: ImageLayout::SHADER_READ,
                        load_store: LoadStore::InitClearFinalStore,
                    },
                    // Overlay depth (read/write)
                    Attachment {
                        format: Format::D32_FLOAT,
                        init_layout: ImageLayout::UNDEFINED,
                        final_layout: ImageLayout::DEPTH_STENCIL_READ,
                        load_store: LoadStore::InitClearFinalStore,
                    },
                ],
                &[Subpass::new()
                    .with_color(vec![AttachmentRef {
                        index: 0,
                        layout: ImageLayout::COLOR_ATTACHMENT,
                    }])
                    .with_depth(AttachmentRef {
                        index: 1,
                        layout: ImageLayout::DEPTH_STENCIL_ATTACHMENT,
                    })],
                &[SubpassDependency {
                    src_subpass: 0,
                    dst_subpass: Subpass::EXTERNAL,
                    src_stage_mask: PipelineStageFlags::ALL_GRAPHICS,
                    dst_stage_mask: PipelineStageFlags::PIXEL_SHADER,
                    src_access_mask: AccessFlags::COLOR_ATTACHMENT_WRITE
                        | AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                    dst_access_mask: AccessFlags::SHADER_READ,
                }],
            )
            .unwrap();

        Self {
            color_pipe: u32::MAX,
            color_with_blending_pipe: u32::MAX,
            overlay_pipe: u32::MAX,
            world_overlay_pipe: u32::MAX,
            render_pass,
            overlay_render_pass,
            frame_infos_indices: vec![],
            prev_ordered_entities: Default::default(),
        }
    }

    fn record_g_cmd_lists(
        &self,
        solid_objects_cls: &mut [CmdList],
        translucent_objects_cls: &mut [CmdList],
        framebuffer: &Framebuffer,
        resources: &ResourceManagementScope,
        ctx: &StageContext,
    ) {
        let mat_pipelines = ctx.material_pipelines;
        let object_count = ctx.ordered_entities.len();
        let draw_count_step = object_count / solid_objects_cls.len() + 1;
        let ordered_entities = ctx.ordered_entities;

        // Occlusion culling uses the result of this slot's previous frame, so the depth pass and this
        // pass go in one submit. Entities can be added or removed between frames, so look them up by
        // id when the order changed. Entities without a previous result count as visible.
        let visibility_host_buffer = resources
            .get_host_buffer::<VisibilityType>(DepthStage::RES_VISIBILITY_HOST_BUFFER)
            .lock_arc();
        let prev_ordered_entities = &self.prev_ordered_entities[ctx.frame_slot];
        let same_order = prev_ordered_entities.as_slice() == ordered_entities;
        let prev_indices: HashMap<EntityId, usize> = if same_order {
            HashMap::default()
        } else {
            prev_ordered_entities
                .iter()
                .enumerate()
                .map(|(i, id)| (*id, i))
                .collect()
        };
        let was_visible = |entity_index: usize, id: &EntityId| {
            let prev_index = if same_order {
                Some(entity_index)
            } else {
                prev_indices.get(id).copied()
            };
            prev_index.is_none_or(|i| visibility_host_buffer[i] != 0)
        };

        let proj_mat = ctx.active_camera.projection();
        let view_mat = camera::create_view_matrix(&ctx.relative_camera_pos, ctx.active_camera.rotation());
        let frustum = Frustum::new(&(proj_mat * view_mat));

        solid_objects_cls
            .par_iter_mut()
            .zip(translucent_objects_cls)
            .enumerate()
            .for_each(|(i, (cmd_list_solid, cmd_list_translucent))| {
                let cl_sol = cmd_list_solid;
                let cl_trans = cmd_list_translucent;

                cl_sol
                    .begin_secondary_graphics(true, &self.render_pass, 0, Some(framebuffer))
                    .unwrap();
                cl_trans
                    .begin_secondary_graphics(true, &self.render_pass, 1, Some(framebuffer))
                    .unwrap();

                for j in 0..draw_count_step {
                    let entity_index = i * draw_count_step + j;
                    if entity_index >= object_count {
                        break;
                    }

                    let renderable_id = ordered_entities[entity_index];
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
                        || !was_visible(entity_index, &renderable_id)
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
                    }

                    let Some(mat_pipeline) = mat_pipelines.get(render_config.mat_pipeline as usize) else {
                        continue;
                    };
                    let renderable = ctx.renderables.get(&renderable_id).unwrap();

                    let (cl, pipeline_id) = if render_config.translucent {
                        (&mut *cl_trans, self.color_with_blending_pipe)
                    } else {
                        (&mut *cl_sol, self.color_pipe)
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
                            renderable.uniform_buf_index as u32 * BASIC_UNIFORM_BLOCK_MAX_SIZE as u32,
                        ],
                    );

                    cl.bind_and_draw_vertex_mesh(vertex_mesh);
                }

                cl_sol.end().unwrap();
                cl_trans.end().unwrap();
            });
    }

    fn record_overlay_cmd_list(&self, cl: &mut CmdList, framebuffer: &Framebuffer, ctx: &StageContext) {
        cl.begin_secondary_graphics(true, &self.overlay_render_pass, 0, Some(framebuffer))
            .unwrap();

        // The world under the UI
        self.record_overlay_layer(
            cl,
            RenderLayer::WorldOverlay,
            self.world_overlay_pipe,
            self.frame_infos_indices[2],
            ctx,
        );
        self.record_overlay_layer(
            cl,
            RenderLayer::Overlay,
            self.overlay_pipe,
            self.frame_infos_indices[1],
            ctx,
        );

        cl.end().unwrap();
    }

    fn record_overlay_layer(
        &self,
        cl: &mut CmdList,
        layer: RenderLayer,
        pipeline_kind: PipelineKindId,
        frame_info_index: usize,
        ctx: &StageContext,
    ) {
        let mat_pipelines = ctx.material_pipelines;

        for renderable_id in ctx.ordered_entities {
            let (Some(h_cache), Some(render_config)) = (
                ctx.storage.get::<HierarchyCacheC>(renderable_id),
                ctx.storage.get::<MeshRenderConfigC>(renderable_id),
            ) else {
                continue;
            };
            if render_config.render_layer != layer || !h_cache.active {
                continue;
            }

            let Some(vertex_mesh) = ctx.curr_vertex_meshes.get(renderable_id) else {
                continue;
            };
            let Some(mat_pipeline) = mat_pipelines.get(render_config.mat_pipeline as usize) else {
                continue;
            };
            let Some(renderable) = ctx.renderables.get(renderable_id) else {
                continue;
            };
            let pipeline = mat_pipeline.get_pipeline(pipeline_kind).unwrap();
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
                    frame_info_index as u32 * ctx.per_frame_ub.element_size() as u32,
                    renderable.uniform_buf_index as u32 * BASIC_UNIFORM_BLOCK_MAX_SIZE as u32,
                ],
            );

            cl.bind_and_draw_vertex_mesh(vertex_mesh);
        }
    }
}

impl RenderStage for GBufferStage {
    fn name(&self) -> &'static str {
        "g-buffer-pass"
    }

    fn num_pipeline_kinds(&self) -> u32 {
        4
    }

    fn num_per_frame_infos(&self) -> u32 {
        3
    }

    fn execution_dependencies(&self) -> Vec<RenderStageId> {
        vec![RenderStageId::of::<DepthStage>()]
    }

    fn setup(&mut self, pipeline_kinds: &[PipelineKindId]) {
        self.color_pipe = pipeline_kinds[0];
        self.color_with_blending_pipe = pipeline_kinds[1];
        self.overlay_pipe = pipeline_kinds[2];
        self.world_overlay_pipe = pipeline_kinds[3];
    }

    fn register_pipeline_kind(&self, params: MaterialPipelineParams, pipeline_set: &mut MaterialPipelineSet) {
        pipeline_set.prepare_pipeline(
            self.color_pipe,
            &PipelineConfig {
                render_pass: &self.render_pass,
                signature: &params.signatures[&shader_variant::GBUFFER_SOLID],
                subpass_index: 0,
                cull: params.cull,
                blend_attachments: &[],
                depth_test: true,
                depth_write: false,
                spec_consts: &[],
            },
        );
        pipeline_set.prepare_pipeline(
            self.color_with_blending_pipe,
            &PipelineConfig {
                render_pass: &self.render_pass,
                signature: &params.signatures[&shader_variant::GBUFFER_TRANSPARENT],
                subpass_index: 1,
                cull: params.cull,
                // Subpass 1 has a single color attachment at subpass index 0 (pointing to gAlbedo).
                blend_attachments: &[(0, params.blend)],
                depth_test: true,
                depth_write: false,
                spec_consts: &[],
            },
        );
        pipeline_set.prepare_pipeline(
            self.overlay_pipe,
            &PipelineConfig {
                render_pass: &self.overlay_render_pass,
                signature: &params.signatures[&shader_variant::GBUFFER_OVERLAY],
                subpass_index: 0,
                cull: params.cull,
                blend_attachments: &[(Self::OVERLAY_ALBEDO_ATTACHMENT_ID, params.blend)],
                depth_test: true,
                depth_write: true,
                spec_consts: &[],
            },
        );
        pipeline_set.prepare_pipeline(
            self.world_overlay_pipe,
            &PipelineConfig {
                render_pass: &self.overlay_render_pass,
                signature: &params.signatures[&shader_variant::GBUFFER_OVERLAY],
                subpass_index: 0,
                cull: params.cull,
                blend_attachments: &[(Self::OVERLAY_ALBEDO_ATTACHMENT_ID, params.blend)],
                // Over the whole scene; the UI drawn after it is not hidden either
                depth_test: false,
                depth_write: false,
                spec_consts: &[],
            },
        );
    }

    fn update_frame_infos(
        &mut self,
        infos: &mut [FrameInfo],
        frame_infos_indices: &[usize],
        ctx: &FrameContext,
    ) {
        self.frame_infos_indices = frame_infos_indices.to_vec();
        // The main camera, in the coordinates of the overlay framebuffer
        let world_overlay = &mut infos[frame_infos_indices[2]];
        world_overlay.frame_size = world_overlay.surface_size;

        let overlay = &mut infos[frame_infos_indices[1]];
        // Overlay shaders work in the coordinates of the overlay framebuffer
        overlay.frame_size = overlay.surface_size;

        let overlay_cam_dir = ctx.overlay_camera.direction();
        let overlay_proj = ctx.overlay_camera.projection();
        let overlay_view = camera::create_view_matrix(
            &glm::convert(*ctx.overlay_camera.position()),
            ctx.overlay_camera.rotation(),
        );

        overlay.camera = CameraInfo {
            pos: Vec4::from_element(0.0),
            dir: overlay_cam_dir.push(0.0),
            proj: overlay_proj,
            view: overlay_view,
            view_inverse: glm::inverse(&overlay_view),
            proj_view: overlay_proj * overlay_view,
            z_near: ctx.overlay_camera.z_near(),
            fovy: 0.0,
        };
    }

    fn run(
        &mut self,
        cl: &mut CmdList,
        resources: &ResourceManagementScope,
        ctx: &StageContext,
    ) -> StageRunResult {
        let available_threads = rayon::current_num_threads();

        let solid_objects_cmd_lists = resources.request_cmd_lists(
            "solid-objects-secondary",
            CmdListParams::secondary(QueueType::Graphics).with_count(available_threads),
        );
        let translucent_objects_cmd_lists = resources.request_cmd_lists(
            "translucent-objects-secondary",
            CmdListParams::secondary(QueueType::Graphics).with_count(available_threads),
        );
        let overlay_cmd_list = resources.request_cmd_list(
            "overlay-objects-secondary",
            CmdListParams::secondary(QueueType::Graphics),
        );

        let depth_image = resources.get_image(DepthStage::RES_DEPTH_IMAGE);
        let overlay_depth_image = resources.request_image(
            Self::RES_OVERLAY_DEPTH_IMAGE,
            ImageParams::d2(
                Format::D32_FLOAT,
                ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                    | ImageUsageFlags::INPUT_ATTACHMENT
                    | ImageUsageFlags::SAMPLED,
                ctx.surface_size,
            ),
        );

        let framebuffer = resources.request(
            Self::RES_FRAMEBUFFER,
            (
                ctx.render_size,
                Arc::clone(&self.render_pass),
                Arc::clone(&depth_image),
            ),
            |(render_size, render_pass, depth_image), _| {
                render_pass
                    .create_framebuffer(
                        *render_size,
                        &[
                            (
                                0,
                                ImageMod::AdditionalUsage(
                                    ImageUsageFlags::INPUT_ATTACHMENT | ImageUsageFlags::SAMPLED,
                                ),
                            ),
                            (
                                1,
                                ImageMod::AdditionalUsage(
                                    ImageUsageFlags::INPUT_ATTACHMENT | ImageUsageFlags::SAMPLED,
                                ),
                            ),
                            (
                                2,
                                ImageMod::AdditionalUsage(
                                    ImageUsageFlags::INPUT_ATTACHMENT | ImageUsageFlags::SAMPLED,
                                ),
                            ),
                            (
                                3,
                                ImageMod::AdditionalUsage(
                                    ImageUsageFlags::INPUT_ATTACHMENT | ImageUsageFlags::SAMPLED,
                                ),
                            ),
                            (
                                4,
                                ImageMod::AdditionalUsage(
                                    ImageUsageFlags::INPUT_ATTACHMENT | ImageUsageFlags::SAMPLED,
                                ),
                            ),
                            (5, ImageMod::OverrideImage(Arc::clone(depth_image))),
                        ],
                    )
                    .unwrap()
            },
        );

        // The UI overlay renders at full surface resolution, independent of the scene render scale
        let overlay_framebuffer = resources.request(
            Self::RES_OVERLAY_FRAMEBUFFER,
            (
                ctx.surface_size,
                Arc::clone(&self.overlay_render_pass),
                Arc::clone(&overlay_depth_image),
            ),
            |(surface_size, render_pass, overlay_depth_image), _| {
                render_pass
                    .create_framebuffer(
                        *surface_size,
                        &[
                            (
                                0,
                                ImageMod::AdditionalUsage(
                                    ImageUsageFlags::INPUT_ATTACHMENT | ImageUsageFlags::SAMPLED,
                                ),
                            ),
                            (1, ImageMod::OverrideImage(Arc::clone(overlay_depth_image))),
                        ],
                    )
                    .unwrap()
            },
        );

        // Created, bound and initially cleared by the depth stage
        let translucency_colors_image = resources.get_image(DepthStage::RES_TRANSLUCENCY_COLORS_IMAGE);

        // ------------------------------------------------------------------------------------------

        self.record_g_cmd_lists(
            &mut solid_objects_cmd_lists.lock(),
            &mut translucent_objects_cmd_lists.lock(),
            &framebuffer,
            resources,
            ctx,
        );
        self.record_overlay_cmd_list(&mut overlay_cmd_list.lock(), &overlay_framebuffer, ctx);
        // This frame's cull pass writes the slot's visibility in this order
        let prev_ordered_entities = &mut self.prev_ordered_entities[ctx.frame_slot];
        prev_ordered_entities.clear();
        prev_ordered_entities.extend_from_slice(ctx.ordered_entities);

        // ------------------------------------------------------------------------------------------

        cl.begin(true).unwrap();

        // Wait for the reset by the previous frame's merge pass (or the depth stage's initial clear)
        cl.barrier_image(
            PipelineStageFlags::PIXEL_SHADER,
            PipelineStageFlags::PIXEL_SHADER,
            &[translucency_colors_image
                .barrier()
                .src_access_mask(AccessFlags::SHADER_WRITE)
                .dst_access_mask(AccessFlags::SHADER_WRITE)
                .layout(ImageLayout::GENERAL)],
        );

        let farthest_pos = {
            let cam_dir = ctx.active_camera.direction();
            ctx.relative_camera_pos + cam_dir * 10_000.0
        };

        // Main g-buffer pass
        cl.begin_label("g_buffer");
        cl.begin_render_pass(
            &self.render_pass,
            &framebuffer,
            &[
                ClearValue::ColorF32([farthest_pos[0], farthest_pos[1], farthest_pos[2], 0.0]),
                ClearValue::ColorU32([0; 4]),
                ClearValue::ColorU32([0; 4]),
                ClearValue::ColorU32([0; 4]),
                ClearValue::ColorU32([0; 4]),
                ClearValue::Undefined,
            ],
            true,
        );
        cl.execute_secondary(solid_objects_cmd_lists.lock().iter());

        // Transparency subpass
        cl.next_subpass(true);
        cl.execute_secondary(translucent_objects_cmd_lists.lock().iter());
        cl.end_render_pass();
        cl.end_label();

        // Overlay pass
        cl.begin_label("overlay");
        cl.begin_render_pass(
            &self.overlay_render_pass,
            &overlay_framebuffer,
            &[ClearValue::ColorU32([0; 4]), ClearValue::Depth(0.0)],
            true,
        );
        cl.execute_secondary(iter::once(&*overlay_cmd_list.lock()));
        cl.end_render_pass();
        cl.end_label();

        cl.end().unwrap();

        StageRunResult::new()
    }
}
