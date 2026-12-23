use crate::ecs::component::MeshRenderConfigC;
use crate::ecs::component::internal::HierarchyCacheC;
use crate::ecs::component::render_config::RenderLayer;
use crate::ecs::component::uniform_data::BASIC_UNIFORM_BLOCK_MAX_SIZE;
use crate::module::main_renderer::camera::Frustum;
use crate::module::main_renderer::gpu_types::{N_SHADOW_CASCADES, compose_descriptor_sets};
use crate::module::main_renderer::material_pipeline::{MaterialPipelineSet, PipelineKindId};
use crate::module::main_renderer::mesh_streamer::MeshStreamer;
use crate::module::main_renderer::resources::{GENERAL_OBJECT_DESCRIPTOR_IDX, Renderable, RendererResources};
use crate::module::main_renderer::stage::shadow::ShadowReceivers;
use crate::module::main_renderer::stage::{FrameInfoSlot, FrameView};
use crate::module::main_renderer::vertex_mesh::{RawVertexMesh, VertexMeshCmdList};
use common::glm::{Vec3, Vec4};
use common::rayon::prelude::*;
use entity_data::{EntityId, EntityStorage};
use std::sync::Arc;
use vk_wrapper::{CmdList, Framebuffer, RenderPass};

/// A mesh to draw in the frame.
#[derive(Clone)]
pub(crate) struct DrawItem<'a> {
    /// Index in the frame's ordered entities; the occlusion cull result is indexed by it.
    pub entity_index: u32,
    pub mesh: &'a Arc<RawVertexMesh>,
    pub renderable: &'a Renderable,
    pub mat_pipeline: &'a MaterialPipelineSet,
    pub translucent: bool,
    /// Bounding sphere (center relative to the camera origin, radius); zero if the mesh has none.
    pub sphere: Vec4,
}

impl DrawItem<'_> {
    /// Binds the material pipeline of `kind` with the item's inputs and draws the mesh.
    pub fn record(
        &self,
        cl: &mut CmdList,
        kind: PipelineKindId,
        frame_info: FrameInfoSlot,
        view: &FrameView,
    ) {
        let pipeline = self.mat_pipeline.get_pipeline(kind).unwrap();
        cl.bind_pipeline(pipeline);

        let descriptors = compose_descriptor_sets(
            view.per_frame_set,
            self.mat_pipeline.per_frame_desc,
            self.renderable.descriptor_sets[GENERAL_OBJECT_DESCRIPTOR_IDX],
        );
        // The uniform data is written at BASIC_UNIFORM_BLOCK_MAX_SIZE strides (= the buffer's element size)
        cl.bind_graphics_inputs(
            pipeline.signature(),
            0,
            &descriptors,
            &[
                view.frame_info_offset(frame_info),
                (self.renderable.uniform_buf_index * BASIC_UNIFORM_BLOCK_MAX_SIZE) as u32,
            ],
        );
        cl.bind_and_draw_vertex_mesh(self.mesh);
    }
}

/// The meshes to draw in a frame per render layer, in the order of the ordered entities.
/// Built once per frame; the main layer is already frustum and fog culled.
pub(crate) struct DrawList<'a> {
    pub main: Vec<DrawItem<'a>>,
    pub world_overlay: Vec<DrawItem<'a>>,
    pub overlay: Vec<DrawItem<'a>>,
    /// Solid meshes of the main layer inside each shadow cascade whose shadow the camera may see.
    pub shadow_casters: [Vec<DrawItem<'a>>; N_SHADOW_CASCADES],
}

impl<'a> DrawList<'a> {
    /// `frustum`, `shadow_frusta`, `shadow_receivers` and `camera_pos` are relative to the camera origin;
    /// `fog_end <= 0.0` disables the fog cull.
    pub fn build(
        storage: &EntityStorage,
        ordered_entities: &[EntityId],
        res: &'a RendererResources,
        meshes: &'a MeshStreamer,
        frustum: &Frustum,
        shadow_frusta: &[Frustum; N_SHADOW_CASCADES],
        shadow_receivers: &ShadowReceivers,
        camera_pos: Vec3,
        fog_end: f32,
    ) -> Self {
        let items: Vec<(RenderLayer, DrawItem, bool, [bool; N_SHADOW_CASCADES])> = ordered_entities
            .par_iter()
            .enumerate()
            .filter_map(|(entity_index, id)| {
                let entry = storage.entry(id)?;
                let h_cache = entry.get::<HierarchyCacheC>()?;
                let render_config = entry.get::<MeshRenderConfigC>()?;
                let mesh = meshes.resident(id)?;
                if !h_cache.active || mesh.is_empty() {
                    return None;
                }

                let main_layer = render_config.render_layer == RenderLayer::Main;
                let casts_shadow = main_layer && !render_config.translucent;
                let mut visible = true;
                let mut in_cascades = [casts_shadow; N_SHADOW_CASCADES];
                let mut sphere = Vec4::zeros();
                if let Some(bounds) = mesh.sphere() {
                    let center = bounds.center() + h_cache.position_f32();
                    let radius = bounds.radius() * h_cache.scale.max();
                    sphere = Vec4::new(center.x, center.y, center.z, radius);

                    if main_layer {
                        let max_dist = fog_end + radius;
                        visible = !(fog_end > 0.0
                            && (center - camera_pos).norm_squared() >= max_dist * max_dist)
                            && frustum.is_sphere_visible(&center, radius);
                    }
                    let shadow_visible = casts_shadow && shadow_receivers.may_see_shadow(&center, radius);
                    for (in_cascade, cascade) in in_cascades.iter_mut().zip(shadow_frusta) {
                        *in_cascade = shadow_visible && cascade.is_sphere_visible(&center, radius);
                    }
                }
                if !visible && !in_cascades.contains(&true) {
                    return None;
                }

                let item = DrawItem {
                    entity_index: entity_index as u32,
                    mesh,
                    renderable: res.renderables.get(id)?,
                    mat_pipeline: res.material_pipelines.get(render_config.mat_pipeline as usize)?,
                    translucent: render_config.translucent,
                    sphere,
                };
                Some((render_config.render_layer, item, visible, in_cascades))
            })
            .collect();

        let mut list = Self {
            main: Vec::with_capacity(items.len()),
            world_overlay: vec![],
            overlay: vec![],
            shadow_casters: Default::default(),
        };
        for (layer, item, visible, in_cascades) in items {
            for (casters, _) in list
                .shadow_casters
                .iter_mut()
                .zip(in_cascades)
                .filter(|(_, inside)| *inside)
            {
                casters.push(item.clone());
            }
            if !visible {
                continue;
            }
            match layer {
                RenderLayer::Main => list.main.push(item),
                RenderLayer::WorldOverlay => list.world_overlay.push(item),
                RenderLayer::Overlay => list.overlay.push(item),
            }
        }
        // What is next to the light hides most of what is behind it
        for casters in &mut list.shadow_casters {
            let place = |item: &DrawItem| shadow_receivers.place_towards_light(&item.sphere.xyz());
            casters.sort_unstable_by(|a, b| place(b).total_cmp(&place(a)));
        }
        list
    }
}

/// A render pass whose subpass 0 draws solid and subpass 1 translucent items.
pub(crate) struct SplitPass<'a> {
    pub render_pass: &'a Arc<RenderPass>,
    pub framebuffer: &'a Framebuffer,
    pub solid_pipe: PipelineKindId,
    pub translucent_pipe: PipelineKindId,
}

impl SplitPass<'_> {
    /// Records the `items` for which `keep` is true into one solid and one translucent secondary
    /// cmd list per thread. Each pair gets a contiguous chunk of `items`, so the draw order is kept.
    pub fn record(
        &self,
        solid_cls: &mut [CmdList],
        translucent_cls: &mut [CmdList],
        items: &[DrawItem],
        keep: impl Fn(&DrawItem) -> bool + Sync,
        view: &FrameView,
    ) {
        let chunk_len = items.len() / solid_cls.len() + 1;

        solid_cls
            .par_iter_mut()
            .zip(translucent_cls)
            .enumerate()
            .for_each(|(i, (cl_solid, cl_trans))| {
                cl_solid
                    .begin_secondary_graphics(true, self.render_pass, 0, Some(self.framebuffer))
                    .unwrap();
                cl_trans
                    .begin_secondary_graphics(true, self.render_pass, 1, Some(self.framebuffer))
                    .unwrap();

                let start = (i * chunk_len).min(items.len());
                let end = (start + chunk_len).min(items.len());

                for item in items[start..end].iter().filter(|item| keep(item)) {
                    if item.translucent {
                        item.record(cl_trans, self.translucent_pipe, FrameInfoSlot::MAIN, view);
                    } else {
                        item.record(cl_solid, self.solid_pipe, FrameInfoSlot::MAIN, view);
                    }
                }

                cl_solid.end().unwrap();
                cl_trans.end().unwrap();
            });
    }
}
