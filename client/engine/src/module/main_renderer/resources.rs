use crate::ecs::component::render_config::GPUResource;
use crate::module::main_renderer::constants::MAX_FRAMES_IN_FLIGHT;
use crate::module::main_renderer::material_pipeline::MaterialPipelineSet;
use crate::module::main_renderer::texture_atlas::TextureAtlas;
use crate::module::main_renderer::vertex_mesh::RawVertexMesh;
use common::shader_compiler::ShaderVariantConfig;
use common::types::HashMap;
use entity_data::EntityId;
use index_pool::IndexPool;
use smallvec::SmallVec;
use std::sync::Arc;
use vk_wrapper::pipeline::CullMode;
use vk_wrapper::{
    AttachmentColorBlend, DescriptorPool, DescriptorSet, DeviceBuffer, PipelineSignature, PrimitiveTopology,
    Sampler,
};

pub(crate) const N_CUSTOM_DESCRIPTORS: usize = 1;
pub(crate) const GENERAL_OBJECT_DESCRIPTOR_IDX: usize = 0;

pub struct RendererResources {
    pub texture_atlases: [TextureAtlas; 4],
    pub _tex_atlas_sampler: Arc<Sampler>,

    pub g_per_frame_pool: DescriptorPool,
    /// One per frame slot: stages rewrite it while recording.
    pub g_per_frame_in: [DescriptorSet; MAX_FRAMES_IN_FLIGHT],

    pub per_frame_ub: DeviceBuffer,
    pub material_buffer: DeviceBuffer,

    pub uniform_buffer_basic: DeviceBuffer,
    pub uniform_buffer_offsets: IndexPool,

    pub renderables: HashMap<EntityId, Renderable>,
    /// Meshes ready to be used on GPU (their staging buffers have been uploaded to GPU)
    pub curr_vertex_meshes: HashMap<EntityId, Arc<RawVertexMesh>>,
    pub material_pipelines: Vec<MaterialPipelineSet>,
}

pub struct Renderable {
    /// Keeps the resources written into `descriptor_sets` alive while the sets may be in use.
    pub bound_resources: SmallVec<[GPUResource; 2]>,
    pub mat_pipeline: u32,
    pub uniform_buf_index: usize,
    pub descriptor_sets: [DescriptorSet; N_CUSTOM_DESCRIPTORS],
}

/// GPU objects that are no longer used by new frames but may still be read by a frame in flight.
/// They are released when the frame slot comes around again.
#[derive(Default)]
pub(crate) struct RetiredResources {
    pub meshes: Vec<Arc<RawVertexMesh>>,
    pub renderables: RetiredRenderables,
}

#[derive(Default)]
pub(crate) struct RetiredRenderables {
    /// `(material pipeline, per-object set)`
    pub desc_sets: Vec<(u32, DescriptorSet)>,
    pub uniform_indices: Vec<usize>,
    pub resources: Vec<GPUResource>,
}

impl RetiredResources {
    /// Releases everything. The GPU must have finished all frames that could use these objects.
    pub fn free(
        &mut self,
        material_pipelines: &mut [MaterialPipelineSet],
        uniform_buffer_offsets: &mut IndexPool,
    ) {
        self.meshes.clear();

        let r = &mut self.renderables;
        for (mat_pipeline, set) in r.desc_sets.drain(..) {
            material_pipelines[mat_pipeline as usize]
                .per_object_desc_pool
                .free(set);
        }
        for idx in r.uniform_indices.drain(..) {
            let _ = uniform_buffer_offsets.return_id(idx);
        }
        r.resources.clear();
    }
}

pub struct MaterialPipelineParams<'a> {
    pub topology: PrimitiveTopology,
    pub cull: CullMode,
    pub blend: AttachmentColorBlend,
    pub signatures: &'a HashMap<ShaderVariantConfig, Arc<PipelineSignature>>,
}
