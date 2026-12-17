use crate::ecs::component::render_config::GPUResource;
use crate::ecs::component::uniform_data::BASIC_UNIFORM_BLOCK_MAX_SIZE;
use crate::module::main_renderer::constants::{MAX_FRAMES_IN_FLIGHT, N_MAX_MATERIALS};
use crate::module::main_renderer::gpu_types::{ADDITIONAL_PIPELINE_BINDINGS, FrameInfo, MaterialInfo};
use crate::module::main_renderer::material_pipeline::MaterialPipelineSet;
use crate::module::main_renderer::settings::TextureSettings;
use crate::module::main_renderer::texture_atlas::TextureAtlas;
use crate::module::main_renderer::textures::{self, N_TEXTURE_ATLASES, TextureAtlasType};
use crate::module::scene::N_MAX_OBJECTS;
use common::shader_compiler::ShaderVariantConfig;
use common::types::HashMap;
use entity_data::EntityId;
use index_pool::IndexPool;
use smallvec::SmallVec;
use std::mem;
use std::sync::Arc;
use vk_wrapper::buffer::BufferHandleImpl;
use vk_wrapper::pipeline::CullMode;
use vk_wrapper::sampler::SamplerClamp;
use vk_wrapper::{
    AttachmentColorBlend, BindingRes, BufferUsageFlags, DescriptorPool, DescriptorSet, Device, DeviceBuffer,
    ImageLayout, PipelineSignature, Sampler, SamplerFilter, SamplerMipmap,
};

pub(crate) const N_CUSTOM_DESCRIPTORS: usize = 1;
pub(crate) const GENERAL_OBJECT_DESCRIPTOR_IDX: usize = 0;

pub struct RendererResources {
    pub texture_atlases: [TextureAtlas; N_TEXTURE_ATLASES],
    pub _tex_atlas_sampler: Arc<Sampler>,

    pub per_frame_pool: DescriptorPool,
    /// One per frame slot: stages rewrite it while recording.
    pub per_frame_sets: [DescriptorSet; MAX_FRAMES_IN_FLIGHT],

    pub per_frame_ub: DeviceBuffer,
    pub material_buffer: DeviceBuffer,

    pub uniform_buffer_basic: DeviceBuffer,
    pub uniform_buffer_offsets: IndexPool,

    pub renderables: HashMap<EntityId, Renderable>,
    pub material_pipelines: Vec<MaterialPipelineSet>,
}

impl RendererResources {
    pub(crate) fn new(
        device: &Arc<Device>,
        texture_settings: &TextureSettings,
        max_texture_count: u32,
    ) -> Self {
        let per_frame_ub = device
            .create_device_buffer(
                BufferUsageFlags::TRANSFER_DST | BufferUsageFlags::UNIFORM,
                device.align_for_uniform_dynamic_offset(mem::size_of::<FrameInfo>() as u64),
                64,
            )
            .unwrap();
        let uniform_buffer_basic = device
            .create_device_buffer(
                BufferUsageFlags::UNIFORM | BufferUsageFlags::TRANSFER_DST,
                BASIC_UNIFORM_BLOCK_MAX_SIZE as u64,
                N_MAX_OBJECTS as u64,
            )
            .unwrap();
        // TODO: allow different alignments
        assert_eq!(
            uniform_buffer_basic.element_size(),
            BASIC_UNIFORM_BLOCK_MAX_SIZE as u64
        );
        let material_buffer = device
            .create_device_buffer(
                BufferUsageFlags::TRANSFER_DST | BufferUsageFlags::STORAGE,
                mem::size_of::<MaterialInfo>() as u64,
                N_MAX_MATERIALS as u64,
            )
            .unwrap();

        let g_signature = device
            .create_pipeline_signature(&[], &*ADDITIONAL_PIPELINE_BINDINGS)
            .unwrap();
        let mut per_frame_pool = g_signature
            .create_pool(
                shader_ids::SET_GENERAL_PER_FRAME,
                MAX_FRAMES_IN_FLIGHT as u32,
                "per-frame",
            )
            .unwrap();
        let per_frame_sets: [DescriptorSet; MAX_FRAMES_IN_FLIGHT] =
            std::array::from_fn(|_| per_frame_pool.alloc().unwrap());

        let texture_atlases = textures::create_texture_atlases(device, texture_settings, max_texture_count);
        let tex_atlas_sampler = device
            .create_sampler(
                SamplerFilter::NEAREST,
                SamplerFilter::LINEAR,
                SamplerMipmap::LINEAR,
                SamplerClamp::REPEAT,
                texture_settings.max_anisotropy,
            )
            .unwrap();

        // Update pipeline inputs
        for set in per_frame_sets {
            unsafe {
                device.update_descriptor_set(
                    set,
                    &[
                        per_frame_pool.create_binding(
                            shader_ids::BINDING_FRAME_INFO,
                            0,
                            BindingRes::BufferRange(
                                per_frame_ub.handle(),
                                0..mem::size_of::<FrameInfo>() as u64,
                            ),
                        ),
                        per_frame_pool.create_binding(
                            shader_ids::BINDING_MATERIAL_BUFFER,
                            0,
                            BindingRes::Buffer(material_buffer.handle()),
                        ),
                        per_frame_pool.create_binding(
                            shader_ids::BINDING_ALBEDO_ATLAS,
                            0,
                            BindingRes::Image(
                                texture_atlases[TextureAtlasType::ALBEDO as usize].image(),
                                Some(Arc::clone(&tex_atlas_sampler)),
                                ImageLayout::SHADER_READ,
                            ),
                        ),
                        per_frame_pool.create_binding(
                            shader_ids::BINDING_SPECULAR_ATLAS,
                            0,
                            BindingRes::Image(
                                texture_atlases[TextureAtlasType::SPECULAR as usize].image(),
                                Some(Arc::clone(&tex_atlas_sampler)),
                                ImageLayout::SHADER_READ,
                            ),
                        ),
                        per_frame_pool.create_binding(
                            shader_ids::BINDING_NORMAL_ATLAS,
                            0,
                            BindingRes::Image(
                                texture_atlases[TextureAtlasType::NORMAL as usize].image(),
                                Some(Arc::clone(&tex_atlas_sampler)),
                                ImageLayout::SHADER_READ,
                            ),
                        ),
                    ],
                );
            }
        }

        RendererResources {
            texture_atlases,
            _tex_atlas_sampler: tex_atlas_sampler,
            per_frame_pool,
            per_frame_sets,
            per_frame_ub,
            material_buffer,
            uniform_buffer_basic,
            uniform_buffer_offsets: IndexPool::new(),
            renderables: HashMap::with_capacity(N_MAX_OBJECTS),
            material_pipelines: vec![],
        }
    }
}

pub struct Renderable {
    /// Keeps the resources written into `descriptor_sets` alive while the sets may be in use.
    pub bound_resources: SmallVec<[GPUResource; 2]>,
    pub mat_pipeline: u32,
    pub uniform_buf_index: usize,
    pub descriptor_sets: [DescriptorSet; N_CUSTOM_DESCRIPTORS],
}

pub struct MaterialPipelineParams<'a> {
    pub cull: CullMode,
    pub blend: AttachmentColorBlend,
    pub signatures: &'a HashMap<ShaderVariantConfig, Arc<PipelineSignature>>,
}
