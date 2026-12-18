//! Depths of the solid scene seen from the direct light (the sun or the moon), for its shadows.
//! Cascades of growing size around the camera: sharp shadows near it, coarse ones far away.

use crate::module::main_renderer::gpu_types::{FrameInfo, N_SHADOW_CASCADES};
use crate::module::main_renderer::material_pipeline::{MaterialPipelineSet, PipelineConfig, PipelineKindId};
use crate::module::main_renderer::resource_manager::{CmdListParams, ResourceManagementScope};
use crate::module::main_renderer::resources::MaterialPipelineParams;
use crate::module::main_renderer::stage::{FrameInfoSlot, FrameView, RenderStage, StageRegistry};
use common::glm::{Mat4, Vec3};
use common::rayon;
use common::rayon::prelude::*;
use shader_ids::shader_variant;
use std::sync::Arc;
use vk_wrapper::image::ImageParams;
use vk_wrapper::sampler::SamplerClamp;
use vk_wrapper::{
    AccessFlags, Attachment, AttachmentRef, BindingRes, ClearValue, CmdList, Device, Format, Image,
    ImageLayout, ImageMod, ImageUsageFlags, LoadStore, PipelineStageFlags, QueueType, RenderPass, Sampler,
    SamplerFilter, SamplerMipmap, Subpass, SubpassDependency,
};

pub(crate) const SHADOW_MAP_SIZE: u32 = 2048;
/// Half the width of the area around the camera each cascade covers, in blocks.
/// The first one has about 25 shadow texels per block, close to the 32 texture texels.
const CASCADE_RADII: [f32; N_SHADOW_CASCADES] = [40.0, 192.0];
/// Casters this far towards the light from the camera still cast shadows into the cascades.
const REACH_TOWARDS_LIGHT: f32 = 384.0;

/// World (relative to the camera origin) to clip space of each cascade, and the size of
/// a shadow map texel in blocks. `to_light` points towards the light; `path_axis` is the axis the
/// light turns around over the day.
pub(crate) fn cascades(
    camera_pos: Vec3,
    to_light: Vec3,
    path_axis: Vec3,
) -> ([Mat4; N_SHADOW_CASCADES], [f32; N_SHADOW_CASCADES]) {
    // The direction in which the light travels
    let forward = -to_light.normalize();
    // The maps keep the light's path axis as their x axis: while the light moves, their texel
    // rows do not turn, so the edges are not rasterized anew in every frame
    let on_plane = path_axis - forward * path_axis.dot(&forward);
    let right = if on_plane.norm() > 0.1 {
        on_plane.normalize()
    } else {
        let reference = if forward.z.abs() < 0.99 {
            Vec3::z()
        } else {
            Vec3::x()
        };
        forward.cross(&reference).normalize()
    };
    let up = right.cross(&forward);

    let texel_sizes = CASCADE_RADII.map(|radius| 2.0 * radius / SHADOW_MAP_SIZE as f32);
    let matrices = std::array::from_fn(|i| {
        let radius = CASCADE_RADII[i];
        // Receivers up to `radius` behind the camera, seen from the light, can be shadowed; deeper
        // ones use the next cascade. Deeper casters (caves under the ground) are left out.
        let reach_away = radius;
        let depth_range = REACH_TOWARDS_LIGHT + reach_away;
        // Move the cascade in whole texels, so its texels stay on the same spots of the world
        // and the shadow edges do not shimmer while the camera moves
        let snap = |v: f32| (v / texel_sizes[i]).round() * texel_sizes[i];
        let x = snap(camera_pos.dot(&right));
        let y = snap(camera_pos.dot(&up));
        let d = camera_pos.dot(&forward);
        // Reversed depth like the camera: 1 nearest to the light, 0 farthest
        #[rustfmt::skip]
        let m = Mat4::new(
            right.x / radius, right.y / radius, right.z / radius, -x / radius,
            up.x / radius, up.y / radius, up.z / radius, -y / radius,
            -forward.x / depth_range, -forward.y / depth_range, -forward.z / depth_range,
            (d + reach_away) / depth_range,
            0.0, 0.0, 0.0, 1.0,
        );
        m
    });
    (matrices, texel_sizes)
}

pub struct ShadowStage {
    device: Arc<Device>,
    render_pass: Arc<RenderPass>,
    sampler: Arc<Sampler>,
    depth_pipe: PipelineKindId,
    cascade_infos: [FrameInfoSlot; N_SHADOW_CASCADES],
    /// The frame's shadow maps from `prepare`: a resource is requested once per frame.
    frame_maps: Option<[Arc<Image>; N_SHADOW_CASCADES]>,
}

impl ShadowStage {
    pub fn new(device: &Arc<Device>, registry: &mut StageRegistry) -> Self {
        let render_pass = device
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
                &[SubpassDependency {
                    src_subpass: 0,
                    dst_subpass: Subpass::EXTERNAL,
                    src_stage_mask: PipelineStageFlags::ALL_GRAPHICS,
                    dst_stage_mask: PipelineStageFlags::PIXEL_SHADER,
                    src_access_mask: AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                    dst_access_mask: AccessFlags::SHADER_READ,
                }],
            )
            .unwrap();

        // Pixel-art shadows: each lookup reads a single texel
        let sampler = device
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
            render_pass,
            sampler,
            depth_pipe: registry.pipeline_kind(),
            cascade_infos: std::array::from_fn(|_| registry.frame_info()),
            frame_maps: None,
        }
    }

    fn shadow_maps(&self, resources: &ResourceManagementScope) -> [Arc<Image>; N_SHADOW_CASCADES] {
        std::array::from_fn(|i| {
            resources.request_image(
                &format!("shadow_map_{i}"),
                ImageParams::d2(
                    Format::D32_FLOAT,
                    ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | ImageUsageFlags::SAMPLED,
                    (SHADOW_MAP_SIZE, SHADOW_MAP_SIZE),
                ),
            )
        })
    }
}

impl RenderStage for ShadowStage {
    fn name(&self) -> &'static str {
        "shadow_pass"
    }

    fn register_pipeline_kind(&self, params: MaterialPipelineParams, pipeline_set: &mut MaterialPipelineSet) {
        pipeline_set.prepare_pipeline(
            self.depth_pipe,
            &PipelineConfig {
                render_pass: &self.render_pass,
                signature: &params.signatures[&shader_variant::DEPTH_SOLID],
                subpass_index: 0,
                // As the material draws it: closed solid meshes only need the faces towards the light
                cull: params.cull,
                blend_attachments: &[],
                depth_test: true,
                depth_write: true,
                spec_consts: &[],
            },
        );
    }

    fn update_frame_infos(&self, infos: &mut [FrameInfo], _view: &FrameView) {
        for (i, slot) in self.cascade_infos.iter().enumerate() {
            let info = &mut infos[*slot];
            info.camera.proj_view = info.shadow_cascades[i];
        }
    }

    fn prepare(&mut self, resources: &ResourceManagementScope, view: &FrameView) {
        let maps = self.shadow_maps(resources);
        let bindings: Vec<_> = maps
            .iter()
            .cloned()
            .enumerate()
            .map(|(i, map)| {
                view.per_frame_pool.create_binding(
                    shader_ids::BINDING_SHADOW_MAPS,
                    i as u32,
                    BindingRes::Image(map, Some(Arc::clone(&self.sampler)), ImageLayout::SHADER_READ),
                )
            })
            .collect();
        unsafe { self.device.update_descriptor_set(view.per_frame_set, &bindings) };
        self.frame_maps = Some(maps);
    }

    fn run(&mut self, cl: &mut CmdList, resources: &ResourceManagementScope, view: &FrameView) {
        let n_threads = rayon::current_num_threads();

        let maps = self.frame_maps.take().expect("prepare runs before run");
        for (i, map) in maps.into_iter().enumerate() {
            let framebuffer = resources.request(
                &format!("shadow-framebuffer-{i}"),
                (Arc::clone(&self.render_pass), map),
                |(render_pass, map), _| {
                    render_pass
                        .create_framebuffer(
                            (SHADOW_MAP_SIZE, SHADOW_MAP_SIZE),
                            &[(0, ImageMod::OverrideImage(Arc::clone(map)))],
                        )
                        .unwrap()
                },
            );
            let cmd_lists = resources.request_cmd_lists(
                &format!("shadow-secondary-{i}"),
                CmdListParams::secondary(QueueType::Graphics).with_count(n_threads),
            );

            let items = &view.draw_list.shadow_casters[i];
            let chunk_len = items.len() / n_threads + 1;
            cmd_lists
                .lock()
                .par_iter_mut()
                .enumerate()
                .for_each(|(t, secondary)| {
                    secondary
                        .begin_secondary_graphics(true, &self.render_pass, 0, Some(&framebuffer))
                        .unwrap();
                    let start = (t * chunk_len).min(items.len());
                    let end = (start + chunk_len).min(items.len());
                    for item in &items[start..end] {
                        item.record(secondary, self.depth_pipe, self.cascade_infos[i], view);
                    }
                    secondary.end().unwrap();
                });

            cl.begin_label(&format!("shadow cascade {i}"));
            // 0.0 is the farthest depth
            cl.begin_render_pass(&self.render_pass, &framebuffer, &[ClearValue::Depth(0.0)], true);
            cl.execute_secondary(cmd_lists.lock().iter());
            cl.end_render_pass();
            cl.end_label();
        }
    }
}
