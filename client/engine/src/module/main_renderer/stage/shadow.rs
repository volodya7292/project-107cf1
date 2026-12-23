//! Depths of the solid scene seen from the direct light (the sun or the moon), for its shadows.
//! Cascades of growing size around the camera: sharp shadows near it, coarse ones far away.

use crate::module::main_renderer::gpu_types::{FrameInfo, N_SHADOW_CASCADES};
use crate::module::main_renderer::material_pipeline::{MaterialPipelineSet, PipelineConfig, PipelineKindId};
use crate::module::main_renderer::resource_manager::{CmdListParams, ResourceManagementScope};
use crate::module::main_renderer::resources::MaterialPipelineParams;
use crate::module::main_renderer::stage::{FrameInfoSlot, FrameView, RenderStage, StageRegistry};
use common::glm::{DVec3, Mat4, Vec3, Vec4};
use common::rayon;
use common::rayon::prelude::*;
use shader_ids::shader_variant;
use std::ops::Range;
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
pub(crate) const CASCADE_RADII: [f32; N_SHADOW_CASCADES] = [40.0, 192.0];
/// Casters this far towards the light from the camera still cast shadows into the cascades.
const REACH_TOWARDS_LIGHT: f32 = 384.0;

/// World (relative to `camera_pivot`) to clip space of each cascade, and the size of a shadow map
/// texel in blocks.
pub(crate) fn cascades(
    camera_pos: Vec3,
    camera_pivot: DVec3,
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

    let world_pos = camera_pivot + DVec3::new(camera_pos.x as f64, camera_pos.y as f64, camera_pos.z as f64);
    let right64 = DVec3::new(right.x as f64, right.y as f64, right.z as f64);
    let up64 = DVec3::new(up.x as f64, up.y as f64, up.z as f64);

    let texel_sizes = CASCADE_RADII.map(|radius| 2.0 * radius / SHADOW_MAP_SIZE as f32);
    let matrices = std::array::from_fn(|i| {
        let radius = CASCADE_RADII[i];
        // Receivers up to `radius` behind the camera, seen from the light, can be shadowed; deeper
        // ones use the next cascade. Deeper casters (caves under the ground) are left out.
        let reach_away = radius;
        let depth_range = REACH_TOWARDS_LIGHT + reach_away;
        // Snap in absolute world coordinates (f64) before converting back to pivot-relative space,
        // so texels stay locked to the same world points both while walking and across pivot resets
        let texel = texel_sizes[i] as f64;
        let snap_rel = |axis: DVec3| -> f32 {
            let snapped_world = (world_pos.dot(&axis) / texel).round() * texel;
            (snapped_world - camera_pivot.dot(&axis)) as f32
        };
        let x = snap_rel(right64);
        let y = snap_rel(up64);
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

/// The space that the camera sees, to leave out casters whose shadow can not be in it.
pub(crate) struct ShadowReceivers {
    to_light: Vec3,
    /// How far towards the light the space begins.
    begin: f32,
    /// Directions across the light and the extent of the space along each. A shadow keeps its place
    /// along them on its whole way.
    across: [(Vec3, Range<f32>); 8],
}

impl ShadowReceivers {
    pub fn new(info: &FrameInfo) -> Self {
        /// Where no fog limits the view, in blocks.
        const MAX_DEPTH: f32 = 4096.0;

        let camera = &info.camera;
        let depth = if info.fog_distance.y > 0.0 {
            info.fog_distance.y
        } else {
            MAX_DEPTH
        };
        let eye = camera.pos.xyz();
        let half_height = (camera.fovy * 0.5).tan() * depth;
        let half_width = half_height * info.frame_size.x as f32 / info.frame_size.y as f32;
        let corners = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)].map(|(x, y)| {
            let corner = Vec4::new(x * half_width, y * half_height, -depth, 0.0);
            eye + (camera.view_inverse * corner).xyz()
        });
        let extent = |axis: &Vec3| {
            let places = corners.iter().chain([&eye]).map(|corner| corner.dot(axis));
            places.fold(f32::INFINITY..f32::NEG_INFINITY, |range, place| {
                range.start.min(place)..range.end.max(place)
            })
        };

        let to_light = info.light_dir.xyz();
        // The silhouette of the space, seen from the light, is made of its edges
        let across = std::array::from_fn(|i| {
            let start = corners[i % 4];
            let end = if i < 4 { eye } else { corners[(i + 1) % 4] };
            let axis = (end - start).normalize().cross(&to_light);
            let extent = extent(&axis);
            (axis, extent)
        });
        Self {
            to_light,
            begin: extent(&to_light).start,
            across,
        }
    }

    /// How far towards the light `pos` is.
    pub fn place_towards_light(&self, pos: &Vec3) -> f32 {
        pos.dot(&self.to_light)
    }

    /// Whether the shadow of what is in the sphere may be seen.
    pub fn may_see_shadow(&self, center: &Vec3, radius: f32) -> bool {
        self.place_towards_light(center) + radius >= self.begin
            && self.across.iter().all(|(axis, extent)| {
                let place = center.dot(axis);
                place + radius >= extent.start && place - radius <= extent.end
            })
    }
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
    const RES_SHADOW_MAPS: [&'static str; N_SHADOW_CASCADES] = ["shadow_map_0", "shadow_map_1"];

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

    fn request_shadow_maps(resources: &ResourceManagementScope) -> [Arc<Image>; N_SHADOW_CASCADES] {
        let params = ImageParams::d2(
            Format::D32_FLOAT,
            ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | ImageUsageFlags::SAMPLED,
            (SHADOW_MAP_SIZE, SHADOW_MAP_SIZE),
        );
        Self::RES_SHADOW_MAPS.map(|name| resources.request_image(name, params.clone()))
    }

    /// The depths seen from the light, one map per cascade.
    pub fn shadow_maps(resources: &ResourceManagementScope) -> [Arc<Image>; N_SHADOW_CASCADES] {
        Self::RES_SHADOW_MAPS.map(|name| resources.get_image(name))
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
        let maps = Self::request_shadow_maps(resources);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::module::main_renderer::gpu_types::CameraInfo;
    use common::glm::{UVec2, Vec2};

    /// Shadow texel coordinates of a fixed world point must only shift by whole texels when the
    /// camera moves, and must not shift at all when `camera_pos_pivot` is reset.
    #[test]
    fn cascades_stay_locked_across_camera_motion_and_pivot_resets() {
        let to_light = Vec3::new(0.4, 0.8, 0.45).normalize();
        let path_axis = Vec3::new(0.0, -0.56, 0.83).normalize();
        let world_point = DVec3::new(138_090.25, 125_341.0, 116_160.75);

        let pivot_a = DVec3::new(138_084.88, 125_339.39, 116_155.75);
        let cam_a = Vec3::new(1.37, 0.42, -2.19);
        let (mats_a, _) = cascades(cam_a, pivot_a, to_light, path_axis);

        // Camera walks a fractional distance
        let cam_b = cam_a + Vec3::new(3.1415, -0.73, 5.2718);
        let (mats_b, _) = cascades(cam_b, pivot_a, to_light, path_axis);

        // Pivot resets to the exact same world camera position as B
        let pivot_c = pivot_a + DVec3::new(cam_b.x as f64, cam_b.y as f64, cam_b.z as f64);
        let (mats_c, _) = cascades(Vec3::zeros(), pivot_c, to_light, path_axis);

        let to_texels = |m: &Mat4, pivot: DVec3| -> (f32, f32) {
            let rel = world_point - pivot;
            let clip = m * Vec4::new(rel.x as f32, rel.y as f32, rel.z as f32, 1.0);
            let half = SHADOW_MAP_SIZE as f32 * 0.5;
            (clip.x * half, clip.y * half)
        };

        for i in 0..N_SHADOW_CASCADES {
            let (ax, ay) = to_texels(&mats_a[i], pivot_a);
            let (bx, by) = to_texels(&mats_b[i], pivot_a);
            let (cx, cy) = to_texels(&mats_c[i], pivot_c);

            // Moving the camera shifts texels by an exact integer
            assert!(
                ((bx - ax) - (bx - ax).round()).abs() < 1e-3,
                "cascade {i} x drifted: {}",
                bx - ax
            );
            assert!(
                ((by - ay) - (by - ay).round()).abs() < 1e-3,
                "cascade {i} y drifted: {}",
                by - ay
            );
            // Resetting the pivot preserves the exact same texel position
            assert!((cx - bx).abs() < 1e-3, "cascade {i} pivot reset x: {cx} vs {bx}");
            assert!((cy - by).abs() < 1e-3, "cascade {i} pivot reset y: {cy} vs {by}");
        }
    }

    #[test]
    fn casters_without_a_visible_shadow_are_left_out() {
        // Looks along -Z, 90 degrees wide and high; the light comes from the left and above
        let info = FrameInfo {
            camera: CameraInfo {
                view_inverse: Mat4::identity(),
                fovy: std::f32::consts::FRAC_PI_2,
                ..Default::default()
            },
            frame_size: UVec2::new(100, 100),
            fog_distance: Vec2::new(80.0, 100.0),
            light_dir: Vec3::new(-1.0, 1.0, 0.0).normalize().push(0.0),
            ..Default::default()
        };
        let receivers = ShadowReceivers::new(&info);
        let may_see = |x, y, z| receivers.may_see_shadow(&Vec3::new(x, y, z), 2.0);

        // In view
        assert!(may_see(0.0, 0.0, -50.0));
        // Out of view, but the shadow falls into it
        assert!(may_see(-150.0, 140.0, -50.0));
        // Behind the camera, and to the side away from the light
        assert!(!may_see(0.0, 0.0, 10.0));
        assert!(!may_see(80.0, 40.0, -20.0));
        // Below everything in view
        assert!(!may_see(60.0, -160.0, -50.0));
    }
}
