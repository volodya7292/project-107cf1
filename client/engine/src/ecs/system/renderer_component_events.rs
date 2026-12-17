use crate::ecs::component::MeshRenderConfigC;
use crate::ecs::component::render_config::GPUResource;
use crate::ecs::component::uniform_data::BASIC_UNIFORM_BLOCK_MAX_SIZE;
use crate::module::main_renderer::frame_ring::{DeferredRelease, ReleaseQueue};
use crate::module::main_renderer::material_pipeline::MaterialPipelineSet;
use crate::module::main_renderer::resources::{GENERAL_OBJECT_DESCRIPTOR_IDX, Renderable};
use crate::module::main_renderer::upload::{BufferUpdate, BufferWrite, ImageWrite};
use crate::module::scene::change_manager::{ChangeType, ComponentChange};
use common::types::HashMap;
use entity_data::{EntityId, SystemAccess, SystemHandler};
use index_pool::IndexPool;
use smallvec::{SmallVec, smallvec};
use std::mem;
use std::ops::Range;
use std::sync::Arc;
use std::time::Instant;
use vk_wrapper as vkw;
use vk_wrapper::buffer::BufferHandleImpl;
use vk_wrapper::{BindingRes, DescriptorSet, DeviceBuffer, ImageLayout};

pub(crate) struct RenderConfigComponentEvents<'a> {
    pub device: &'a Arc<vkw::Device>,
    pub renderables: &'a mut HashMap<EntityId, Renderable>,
    pub component_changes: Vec<ComponentChange>,
    pub buffer_updates: &'a mut Vec<BufferUpdate>,
    pub material_pipelines: &'a mut [MaterialPipelineSet],
    pub uniform_buffer_basic: &'a DeviceBuffer,
    pub uniform_buffer_offsets: &'a mut IndexPool,
    /// Old descriptor sets and resources may still be used by a frame in flight.
    pub retired: &'a ReleaseQueue,
    pub run_time: f64,
}

impl RenderConfigComponentEvents<'_> {
    fn renderer_comp_created(renderable: &mut Renderable, mat_pipelines: &mut [MaterialPipelineSet]) {
        let mat_pipe = &mut mat_pipelines[renderable.mat_pipeline as usize];

        renderable.descriptor_sets[GENERAL_OBJECT_DESCRIPTOR_IDX] =
            mat_pipe.per_object_desc_pool.alloc().unwrap();
    }

    fn renderer_comp_modified(
        config: &mut MeshRenderConfigC,
        renderable: &mut Renderable,
        buffer_updates: &mut Vec<BufferUpdate>,
        binding_updates: &mut Vec<vkw::Binding>,
        material_pipelines: &mut [MaterialPipelineSet],
        desc_updates: &mut Vec<(DescriptorSet, Range<usize>)>,
        uniform_buffer_basic: &DeviceBuffer,
        device: &Arc<vkw::Device>,
    ) {
        let mat_pipe = &mut material_pipelines[renderable.mat_pipeline as usize];
        let object_desc_pool = &mat_pipe.per_object_desc_pool;

        // Update pipeline inputs
        // ------------------------------------------------------------------------------------------
        let inputs = &mut renderable.descriptor_sets;
        let mut new_binding_updates: SmallVec<[vkw::Binding; 4]> = smallvec![];

        // Add default uniform buffer binding
        new_binding_updates.push(object_desc_pool.create_binding(
            shader_ids::BINDING_OBJECT_INFO,
            0,
            BindingRes::BufferRange(
                uniform_buffer_basic.handle(),
                0..BASIC_UNIFORM_BLOCK_MAX_SIZE as u64,
            ),
        ));

        for (binding_id, res) in &mut config.resources {
            match res {
                GPUResource::Buffer(res) => {
                    let buffer_handle = res.acquire_buffer(device).unwrap();

                    if let Some(data) = res.new_source_data.lock().take() {
                        buffer_updates.push(BufferUpdate::Write(BufferWrite {
                            buffer: buffer_handle,
                            dst_offset: 0,
                            data: data.into(),
                        }));
                    };
                    new_binding_updates.push(object_desc_pool.create_binding(
                        *binding_id,
                        0,
                        BindingRes::Buffer(buffer_handle),
                    ));
                }
                GPUResource::Image(res) => {
                    let image = res.acquire_image(device).unwrap();

                    if let Some(data) = res.new_source_data.lock().take() {
                        // A new source replaces the whole image
                        buffer_updates.push(BufferUpdate::InitImage(Arc::clone(&image)));
                        buffer_updates.push(BufferUpdate::Image(ImageWrite::full(Arc::clone(&image), data)));
                    };
                    new_binding_updates.push(object_desc_pool.create_binding(
                        *binding_id,
                        0,
                        BindingRes::Image(image, None, ImageLayout::SHADER_READ),
                    ));
                }
                GPUResource::None => continue,
            }
            renderable.bound_resources.push(res.clone());
        }

        if !new_binding_updates.is_empty() {
            let s0 = binding_updates.len();
            binding_updates.extend(new_binding_updates);
            let bindings_range = s0..binding_updates.len();

            desc_updates.push((inputs[GENERAL_OBJECT_DESCRIPTOR_IDX], bindings_range));
        }
    }

    /// Defers freeing until the frames that may use the renderable have finished.
    /// A set is never rewritten in place: under MoltenVK that would corrupt pending frames.
    fn renderer_comp_removed(renderable: &mut Renderable, retired: &ReleaseQueue, keep_uniform: bool) {
        retired.push(DeferredRelease::DescriptorSet {
            mat_pipeline: renderable.mat_pipeline,
            set: renderable.descriptor_sets[GENERAL_OBJECT_DESCRIPTOR_IDX],
        });
        retired.extend(
            mem::take(&mut renderable.bound_resources)
                .into_iter()
                .map(DeferredRelease::Resource),
        );

        if !keep_uniform {
            retired.push(DeferredRelease::UniformIndex(renderable.uniform_buf_index));
        }
    }
}

impl SystemHandler for RenderConfigComponentEvents<'_> {
    fn run(&mut self, data: SystemAccess) {
        let t0 = Instant::now();

        let mut renderer_comps = data.component_mut::<MeshRenderConfigC>();

        let mut binding_updates = Vec::<vkw::Binding>::with_capacity(self.component_changes.len());
        let mut desc_updates =
            Vec::<(DescriptorSet, Range<usize>)>::with_capacity(self.component_changes.len());

        for change in &self.component_changes {
            let entity = change.entity();

            let config = if change.ty() == ChangeType::Removed {
                None
            } else {
                renderer_comps
                    .get_mut(entity)
                    .filter(|config| config.mat_pipeline != u32::MAX)
            };

            // A recreated renderable keeps its uniform slot: its uniform data is not re-uploaded.
            let mut uniform_buf_index = None;
            if change.ty() == ChangeType::Removed || change.ty() == ChangeType::Modified {
                if let Some(mut renderable) = self.renderables.remove(entity) {
                    let keep_uniform = config.is_some();
                    Self::renderer_comp_removed(&mut renderable, self.retired, keep_uniform);
                    if keep_uniform {
                        uniform_buf_index = Some(renderable.uniform_buf_index);
                    }
                }
            }

            let Some(config) = config else {
                continue;
            };

            let mut renderable = Renderable {
                bound_resources: smallvec![],
                mat_pipeline: config.mat_pipeline,
                uniform_buf_index: uniform_buf_index.unwrap_or_else(|| self.uniform_buffer_offsets.new_id()),
                descriptor_sets: Default::default(),
            };
            Self::renderer_comp_created(&mut renderable, self.material_pipelines);
            Self::renderer_comp_modified(
                config,
                &mut renderable,
                self.buffer_updates,
                &mut binding_updates,
                self.material_pipelines,
                &mut desc_updates,
                self.uniform_buffer_basic,
                self.device,
            );
            self.renderables.insert(*entity, renderable);
        }

        let t1 = Instant::now();
        self.run_time = (t1 - t0).as_secs_f64();

        unsafe {
            self.device
                .update_descriptor_sets(&binding_updates, &desc_updates)
        };
    }
}
