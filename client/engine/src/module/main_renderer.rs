//! ## Overall rendering pipeline
//! 1. Depth pass
//! 1.1. Render depth image of solid objects.
//! 1.2. Construct depth pyramid.
//! 1.3. Use depth pyramid to cull objects by occlusion.
//! 1.4. Render translucent objects: find `TRANSLUCENCY_DEPTH_LAYERS` closest depths.
//! 2. Shadow pass: depths of solid objects seen from the sun or moon, one map per cascade.
//! 4. Render solid objects into g-buffer (with early-z testing).
//! 5. Render translucent objects: match depths with respective colors.
//! 6. Compose solid and translucent colors.

pub(crate) mod texture_atlas;

#[macro_use]
pub mod material_pipeline;
#[macro_use]
pub mod vertex_mesh;
pub mod camera;
pub mod component;
pub mod constants;
pub(crate) mod draw_list;
pub(crate) mod frame_ring;
pub(crate) mod gpu_executor;
pub(crate) mod gpu_types;
pub(crate) mod mesh_streamer;
mod present;
pub(crate) mod resource_manager;
pub(crate) mod resources;
mod settings;
pub mod shader;
pub mod sky;
pub(crate) mod stage;
pub(crate) mod stage_manager;
mod textures;
mod timings;
pub(crate) mod upload;

use self::shader::VkwShaderBundle;
use crate::EngineContext;
use crate::ecs::component::internal::HierarchyCacheC;
use crate::ecs::component::{MeshRenderConfigC, TransformC, UniformDataC, VertexMeshC};
use crate::ecs::system;
use crate::event::WSIEvent;
use crate::module::EngineModule;
use crate::module::main_renderer::camera::{Frustum, OrthoCamera};
use crate::module::main_renderer::draw_list::DrawList;
use crate::module::main_renderer::frame_ring::{FrameRing, FrameToken, ReleaseTargets};
use crate::module::main_renderer::gpu_types::{ADDITIONAL_PIPELINE_BINDINGS, CameraInfo, FrameInfo};
use crate::module::main_renderer::material_pipeline::MaterialPipelineSet;
use crate::module::main_renderer::mesh_streamer::MeshStreamer;
use crate::module::main_renderer::present::{Presenter, SurfaceStatus};
use crate::module::main_renderer::resources::{MaterialPipelineParams, RendererResources};
use crate::module::main_renderer::settings::scaled_render_size;
use crate::module::main_renderer::sky::{SkyLighting, SkyWeather};
use crate::module::main_renderer::stage::compose::ComposeStage;
use crate::module::main_renderer::stage::depth::DepthStage;
use crate::module::main_renderer::stage::g_buffer::GBufferStage;
use crate::module::main_renderer::stage::post_process::PostProcessStage;
pub use crate::module::main_renderer::stage::post_process::PostProcessTarget;
use crate::module::main_renderer::stage::shadow::{self, ShadowReceivers, ShadowStage};
use crate::module::main_renderer::stage::temporal::TemporalStage;
use crate::module::main_renderer::stage::{CaptureTarget, FrameView, RenderStage, StageRegistry};
use crate::module::main_renderer::stage_manager::StageManager;
use crate::module::main_renderer::upload::{BufferRegionsWrite, BufferUpdate, BufferWrite, StagingUploader};
use crate::module::scene::change_manager::ComponentChangesHandle;
use crate::module::scene::{N_MAX_OBJECTS, Scene};
use crate::utils::wsi::real_window_size;
use camera::PerspectiveCamera;
use common::glm;
use common::glm::{DVec3, I32Vec3, Mat4, U32Vec2, U32Vec4, Vec2, Vec3, Vec4};
use common::parking_lot::Mutex;
use common::resource_file::ResourceRef;
use common::scene::relation::Relation;
use common::shader_compiler::ShaderVariantConfig;
use common::types::HashMap;
use entity_data::{EntityId, System, SystemHandler};
use lazy_static::lazy_static;
use shader_ids::shader_variant;
use smallvec::{ToSmallVec, smallvec};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};
use std::{fs, mem};
pub use vertex_mesh::VertexMesh;
use vk_wrapper as vkw;
use vk_wrapper::buffer::BufferHandleImpl;
use vk_wrapper::pipeline::CullMode;
use vk_wrapper::{CopyRegion, Device, PrimitiveTopology, Shader, SwapchainImage};
use vkw::PipelineSignature;
use winit::window::Window;

// TODO: Defragment VK memory (every frame?).
// TODO: Relocate memory from CPU (that was allocated there due to out of device-local memory) onto GPU.

/// Called once per rendered frame; pushes the uploads the frame needs.
pub(crate) type UpdateHandler = dyn Fn(&EngineContext, &mut Vec<BufferUpdate>);

pub struct MainRenderer {
    root_entity: EntityId,
    render_config_component_changes: ComponentChangesHandle,
    mesh_component_changes: ComponentChangesHandle,
    transform_component_changes: ComponentChangesHandle,
    uniform_data_component_changes: ComponentChangesHandle,

    active_camera: PerspectiveCamera,
    overlay_camera: OrthoCamera,
    camera_pos_pivot: DVec3,
    relative_camera_pos: Vec3,

    /// Previous frame's view-projection and world camera state for temporal reprojection.
    prev_proj_view: Mat4,
    prev_camera_pivot: DVec3,
    prev_camera_world: DVec3,
    prev_render_size: U32Vec2,
    temporal_frame: u32,
    has_temporal_history: bool,

    presenter: Presenter,
    render_size: U32Vec2,
    settings: Settings,
    texture_settings: TextureSettings,
    /// End of the previous frame, for the FPS limiter.
    last_frame_ts: Instant,
    shader_time: f32,
    device: Arc<Device>,

    uploader: StagingUploader,
    /// Uploads queued outside of a frame (texture loading); submitted with the next frame.
    pending_uploads: Vec<BufferUpdate>,
    meshes: MeshStreamer,

    material_updates: HashMap<u32, MaterialInfo>,
    frame_ring: FrameRing,

    /// Entities ordered in respect to children order inside `Children` components:
    /// global parents are not in order, but all the children are.
    /// Parents are ordered first.
    ordered_entities: Vec<EntityId>,

    res: RendererResources,
    update_handlers: Vec<Box<UpdateHandler>>,
    stage_manager: StageManager,
    lighting: SkyLighting,
    weather: SkyWeather,
    /// The axis the sun turns around over the day.
    sun_path_axis: Vec3,
    fog_distance: Vec2,
    camera_liquid_depth: Option<f32>,

    last_timings: RendererTimings,
    /// A capture of the next frame was requested; the value is `CaptureTarget::hide_ui`.
    capture_request: Option<bool>,
    captured_frame: Option<CapturedFrame>,
}

/// The pixels of a presented frame.
pub struct CapturedFrame {
    pub size: U32Vec2,
    /// The linear HDR image before the final swapchain encode: RGBA half floats, rows from the top.
    halves: Vec<u8>,
}

impl CapturedFrame {
    /// The frame as shown on screen (sRGB-encoded): rows from the top, 4 bytes per pixel.
    /// Takes a while, so call it off the main thread.
    pub fn to_rgba(&self) -> Vec<u8> {
        let to_byte = |half: &[u8]| {
            let linear = crate::utils::half_to_f32(u16::from_le_bytes([half[0], half[1]]));
            crate::utils::srgb::encode(linear)
        };
        let pixel_size = vkw::FORMAT_SIZES[&vkw::Format::RGBA16_FLOAT] as usize;
        self.halves
            .chunks_exact(pixel_size)
            .flat_map(|pixel| {
                [
                    to_byte(&pixel[0..2]),
                    to_byte(&pixel[2..4]),
                    to_byte(&pixel[4..6]),
                    u8::MAX,
                ]
            })
            .collect()
    }
}

pub type MaterialPipelineId = u32;

pub use crate::module::scene::objects::{VertexMeshObject, WrapperObject};
pub use gpu_types::{
    MATERIAL_FLAG_CUTOUT, MATERIAL_FLAG_ROOTED, MATERIAL_FLAG_SPARKLE, MATERIAL_FLAG_THIN,
    MATERIAL_FLAG_UV_MAPPED, MATERIAL_FLAG_WAVES, MatComponent, MaterialInfo,
};
pub use settings::{FPSLimit, MIN_RENDER_SCALE, Settings, TextureQuality, TextureSettings};
pub use textures::TextureAtlasType;
pub use timings::{RenderTimings, RendererTimings, UpdateTimings};

pub use constants::{
    COMPUTE_LOCAL_THREADS_1D, COMPUTE_LOCAL_THREADS_2D, CUSTOM_OBJ_BINDING_START_ID, CUTOUT_ALPHA_THRESHOLD,
    MAX_FRAMES_IN_FLIGHT, N_MAX_MATERIALS, RESET_CAMERA_POS_THRESHOLD, STAGING_BUFFER_SIZE, TEXTURE_ID_NONE,
};

lazy_static! {
    static ref PIPELINE_CACHE_FILENAME: &'static str = if cfg!(debug_assertions) {
        "pipeline_cache-debug"
    } else {
        "pipeline_cache"
    };
}

pub trait UniformsBlock: Send + Sync + 'static {
    fn as_raw(&self) -> &[u8];
}

impl<T: bytemuck::Pod + Send + Sync + 'static> UniformsBlock for T {
    fn as_raw(&self) -> &[u8] {
        bytemuck::bytes_of(self)
    }
}

pub struct PostProcess {
    pub name: String,
    pub shader_code: Vec<u8>,
    pub uniform_data: Arc<Mutex<dyn UniformsBlock>>,
    pub enabled: Option<Arc<AtomicBool>>,
    pub target: PostProcessTarget,
}

impl MainRenderer {
    pub fn new<F: Fn(&[Arc<vkw::Adapter>]) -> usize>(
        name: &str,
        window: &Window,
        settings: Settings,
        texture_settings: TextureSettings,
        max_texture_count: u32,
        adapter_selector: F,
        root_entity: EntityId,
        ctx: &EngineContext,
        post_processes: Vec<PostProcess>,
    ) -> MainRenderer {
        let settings = settings.clamped();
        let vke = vkw::Entry::new().unwrap();
        let instance = vke.create_instance(name, Some(window)).unwrap();
        let surface = instance.create_surface(window).unwrap();
        let adapters = instance.enumerate_adapters(Some(&surface)).unwrap();

        let adapter_idx = adapter_selector(&adapters);
        let adapter = &adapters[adapter_idx];
        let device = adapter.create_device().unwrap();

        // ------------------------------------------------------------------------------------------------

        let scene = ctx.module_mut::<Scene>();
        let mut change_manager = scene.change_manager_mut();
        let render_config_component_changes = change_manager.register_component_flow::<MeshRenderConfigC>();
        let mesh_component_changes = change_manager.register_component_flow::<VertexMeshC>();
        let transform_component_changes = change_manager.register_component_flow::<TransformC>();
        let uniform_data_component_changes = change_manager.register_component_flow::<UniformDataC>();

        // ------------------------------------------------------------------------------------------------

        let curr_size = real_window_size(window);

        // Load pipeline cache
        if let Ok(res) = fs::read(*PIPELINE_CACHE_FILENAME) {
            device.load_pipeline_cache(&res).unwrap();
        }

        let active_camera = PerspectiveCamera::new(1.0, std::f32::consts::FRAC_PI_2, 0.1);
        let overlay_camera = OrthoCamera::new();

        let resources = RendererResources::new(&device, &texture_settings, max_texture_count);
        let uploader = StagingUploader::new(&device);
        let pending_uploads = resources
            .texture_atlases
            .iter()
            .map(|atlas| atlas.init_update())
            .collect();

        let mut registry = StageRegistry::new();
        let stages: Vec<Box<dyn RenderStage>> = vec![
            Box::new(DepthStage::new(&device, &mut registry)),
            Box::new(ShadowStage::new(&device, &mut registry)),
            Box::new(GBufferStage::new(&device, &mut registry)),
            Box::new(TemporalStage::new(&device)),
            {
                let mut stage = Box::new(PostProcessStage::new(&device));
                for process in post_processes {
                    stage.add_custom_post_process(
                        &process.name,
                        device.create_pixel_shader(&process.shader_code, name).unwrap(),
                        process.uniform_data,
                        process.enabled,
                        process.target,
                    );
                }
                stage
            },
            Box::new(ComposeStage::new(&device)),
        ];

        let stage_manager = StageManager::new(&device, registry, stages);
        let frame_ring = FrameRing::new(&device);
        let meshes = MeshStreamer::new(&device);

        let mut renderer = MainRenderer {
            root_entity,
            render_config_component_changes,
            mesh_component_changes,
            transform_component_changes,
            uniform_data_component_changes,
            active_camera,
            overlay_camera,
            camera_pos_pivot: Default::default(),
            relative_camera_pos: Default::default(),
            prev_proj_view: Mat4::identity(),
            prev_camera_pivot: Default::default(),
            prev_camera_world: Default::default(),
            prev_render_size: U32Vec2::zeros(),
            temporal_frame: 0,
            has_temporal_history: false,
            presenter: Presenter::new(surface, curr_size),
            render_size: scaled_render_size(glm::convert_unchecked(curr_size.real()), settings.render_scale),
            settings,
            texture_settings,
            last_frame_ts: Instant::now(),
            shader_time: 0.0,
            device,
            uploader,
            pending_uploads,
            meshes,
            material_updates: Default::default(),
            frame_ring,
            ordered_entities: Vec::with_capacity(N_MAX_OBJECTS),
            res: resources,
            update_handlers: vec![],
            stage_manager,
            lighting: SkyLighting::new(Vec3::new(0.48, 0.72, 0.50)),
            weather: SkyWeather::default(),
            sun_path_axis: Vec3::z(),
            fog_distance: Vec2::zeros(),
            camera_liquid_depth: None,
            last_timings: Default::default(),
            capture_request: None,
            captured_frame: None,
        };
        renderer.presenter.on_resize(curr_size);

        renderer
    }

    pub fn device(&self) -> &Arc<Device> {
        &self.device
    }

    pub fn active_camera(&self) -> &PerspectiveCamera {
        &self.active_camera
    }

    pub fn active_camera_mut(&mut self) -> &mut PerspectiveCamera {
        &mut self.active_camera
    }

    /// Sets the start and end distance of atmospheric post-process fog (`end <= 0.0` disables fog).
    /// Objects completely beyond `end` are culled before rendering.
    pub fn set_fog_distance(&mut self, start: f32, end: f32) {
        self.fog_distance = Vec2::new(start, end);
    }

    /// Moves the sun; the light, the sky and the shadows follow it. `to_sun` points towards the sun,
    /// `path_axis` is the axis it turns around over the day: shadow maps keep it fixed, so their
    /// texels do not turn with the sun.
    pub fn set_sun_direction(&mut self, to_sun: Vec3, path_axis: Vec3) {
        if to_sun != self.lighting.sun_dir {
            self.lighting = SkyLighting::new(to_sun);
        }
        self.sun_path_axis = path_axis;
    }

    /// The light of the sun's position, without the weather.
    pub fn lighting(&self) -> &SkyLighting {
        &self.lighting
    }

    /// Sets the clouds and lightning of the sky; they also change the light.
    pub fn set_weather(&mut self, weather: SkyWeather) {
        self.weather = weather;
    }

    /// Tells what the camera is in; `None` outside of liquids.
    pub fn set_camera_liquid_depth(&mut self, depth: Option<f32>) {
        self.camera_liquid_depth = depth;
    }

    /// The position the rendered coordinates are relative to; it moves when the camera gets far away.
    pub fn camera_pos_pivot(&self) -> DVec3 {
        self.camera_pos_pivot
    }

    pub fn settings(&self) -> &Settings {
        &self.settings
    }

    pub fn render_size(&self) -> U32Vec2 {
        self.render_size
    }

    pub fn surface_size(&self) -> U32Vec2 {
        self.presenter.surface_size()
    }

    pub fn scale_factor(&self) -> f32 {
        self.presenter.scale_factor()
    }

    pub fn set_settings(&mut self, settings: Settings) {
        let settings = settings.clamped();
        if settings.swapchain_differs(&self.settings) {
            self.presenter.invalidate_swapchain();
        }
        self.settings = settings;
        // Stage resources are keyed by the render size and get recreated on the next frame
        self.render_size = scaled_render_size(self.presenter.surface_size(), settings.render_scale);
    }

    pub(crate) fn register_update_handler(&mut self, handler: Box<UpdateHandler>) {
        self.update_handlers.push(handler);
    }

    /// Queues an upload for the next rendered frame.
    pub(crate) fn queue_upload(&mut self, update: BufferUpdate) {
        self.pending_uploads.push(update);
    }

    pub fn load_texture_into_atlas(
        &mut self,
        texture_index: u32,
        atlas_type: TextureAtlasType,
        res_ref: ResourceRef,
    ) {
        let res_data = res_ref.read().unwrap();
        self.load_basis_texture_into_atlas(texture_index, atlas_type, &res_data);
    }

    /// Loads the contents of a `.basis` file into an atlas.
    pub fn load_basis_texture_into_atlas(
        &mut self,
        texture_index: u32,
        atlas_type: TextureAtlasType,
        res_data: &[u8],
    ) {
        let Some(mipmaps) =
            textures::transcode_basis_texture(res_data, atlas_type, self.texture_settings.quality)
        else {
            return;
        };

        // The atlas image is shared by all frames. The write is submitted with the next frame's uploads,
        // which wait on the GPU for the previous frame (and thus all earlier ones) to finish reading.
        let updates = self.res.texture_atlases[atlas_type as usize]
            .set_texture(texture_index, mipmaps)
            .unwrap();
        self.pending_uploads.extend(updates);
    }

    /// Returns id of registered material pipeline.
    pub fn register_material_pipeline(
        &mut self,
        shader_components: &[Arc<VkwShaderBundle>],
        topology: PrimitiveTopology,
        cull: CullMode,
    ) -> MaterialPipelineId {
        self.register_material_pipeline_with_blend(
            shader_components,
            topology,
            cull,
            vkw::AttachmentColorBlend::default().enabled(true),
        )
    }

    /// Returns id of registered material pipeline with a custom blend state for blended passes.
    pub fn register_material_pipeline_with_blend(
        &mut self,
        shader_components: &[Arc<VkwShaderBundle>],
        topology: PrimitiveTopology,
        cull: CullMode,
        blend: vkw::AttachmentColorBlend,
    ) -> MaterialPipelineId {
        let signatures: HashMap<ShaderVariantConfig, Arc<PipelineSignature>> = shader_variant::ALL
            .iter()
            .map(|config| {
                let shaders: Vec<Arc<Shader>> = shader_components
                    .iter()
                    .map(|bundle| bundle.variants.get(config).unwrap())
                    .cloned()
                    .collect();

                let signature = self
                    .device
                    .create_pipeline_signature(&shaders, &*ADDITIONAL_PIPELINE_BINDINGS)
                    .unwrap();

                (config.clone(), signature)
            })
            .collect();

        let main_signature = signatures.get(&shader_variant::GBUFFER_SOLID).unwrap();

        let mut per_frame_desc_pool = main_signature
            .create_pool(shader_ids::SET_CUSTOM_PER_FRAME, 1, "per-frame-custom")
            .unwrap();
        let per_frame_desc = per_frame_desc_pool.alloc().unwrap();
        let per_object_desc_pool = main_signature
            .create_pool(shader_ids::SET_PER_OBJECT, 16, "per-object")
            .unwrap();
        let mut pipeline_set = MaterialPipelineSet {
            device: Arc::clone(&self.device),
            main_signature: Arc::clone(main_signature),
            pipelines: Default::default(),
            topology,
            per_object_desc_pool,
            per_frame_desc_pool,
            per_frame_desc,
        };

        for stage in self.stage_manager.stages() {
            stage.register_pipeline_kind(
                MaterialPipelineParams {
                    cull,
                    blend,
                    signatures: &signatures,
                },
                &mut pipeline_set,
            );
        }

        self.res.material_pipelines.push(pipeline_set);
        (self.res.material_pipelines.len() - 1) as u32
    }

    pub fn get_material_pipeline(&self, id: u32) -> Option<&MaterialPipelineSet> {
        self.res.material_pipelines.get(id as usize)
    }

    pub fn get_material_pipeline_mut(&mut self, id: u32) -> Option<&mut MaterialPipelineSet> {
        self.res.material_pipelines.get_mut(id as usize)
    }

    pub fn set_material(&mut self, id: u32, info: MaterialInfo) {
        assert!(id < N_MAX_MATERIALS);
        self.material_updates.insert(id, info);
    }

    /// Runs the ECS systems and returns the buffer updates of the frame.
    /// Buffers referenced by the updates must be kept alive (retired) until `frame` has finished.
    fn on_update(&mut self, frame: &FrameToken, ctx: &EngineContext) -> (UpdateTimings, Vec<BufferUpdate>) {
        let mut timings = UpdateTimings::default();
        let total_t0 = Instant::now();

        let camera = *self.active_camera();
        let curr_rel_camera_pos = camera.position() - self.camera_pos_pivot;

        // Reset camera to origin (0, 0, 0) to save rendering precision
        // when camera position is too far (distance > 4096) from origin
        if curr_rel_camera_pos.magnitude() >= RESET_CAMERA_POS_THRESHOLD {
            let mut scene = ctx.module_mut::<Scene>();
            let mut root = scene.entry(&self.root_entity);

            let global_transform = root.get_mut::<TransformC>();
            global_transform.position -= curr_rel_camera_pos;

            self.relative_camera_pos = Vec3::default();
            self.camera_pos_pivot = *camera.position();
        } else {
            self.relative_camera_pos = glm::convert(curr_rel_camera_pos);
        }

        // --------------------------------------------------------------------

        let mut buffer_updates = mem::take(&mut self.pending_uploads);

        let t_mod0 = Instant::now();
        for handler in &self.update_handlers {
            handler(ctx, &mut buffer_updates);
        }
        timings.module_jobs = (Instant::now() - t_mod0).as_secs_f64();

        // --------------------------------------------------------------------

        let mut scene = ctx.module_mut::<Scene>();
        let mut change_manager = scene.change_manager_mut();

        let mut uniform_buffer_updates = BufferRegionsWrite {
            buffer: self.res.uniform_buffer_basic.handle(),
            data: smallvec![],
            regions: vec![],
        };

        // Take over the previous frame's mesh copies on the graphics queue before this frame's render
        let t_xfer0 = Instant::now();
        if let Some(acquired) = self.meshes.acquire(&self.device, self.frame_ring.retired(frame)) {
            self.frame_ring.add_render_wait(frame, acquired);
        }
        timings.transfer_sync = (Instant::now() - t_xfer0).as_secs_f64();
        let retired = self.frame_ring.retired(frame);

        let t00 = Instant::now();

        let mut renderer_events_system = system::RenderConfigComponentEvents {
            device: &self.device,
            renderables: &mut self.res.renderables,
            component_changes: change_manager.take(self.render_config_component_changes),
            buffer_updates: &mut buffer_updates,
            material_pipelines: &mut self.res.material_pipelines,
            uniform_buffer_basic: &self.res.uniform_buffer_basic,
            uniform_buffer_offsets: &mut self.res.uniform_buffer_offsets,
            retired,
            run_time: 0.0,
        };
        let mut vertex_mesh_system = system::VertexMeshCompEvents {
            component_changes: change_manager.take(self.mesh_component_changes),
            meshes: &mut self.meshes,
            buffer_updates: vec![],
            retired,
            run_time: 0.0,
        };
        let mut hierarchy_propagation_system = system::HierarchyPropagation {
            root_entity: self.root_entity,
            dirty_transforms: change_manager.take_new(self.transform_component_changes),
            ordered_entities: &mut self.ordered_entities,
            changed_h_caches: Vec::with_capacity(4096),
            run_time: 0.0,
        };

        scene.storage_mut().dispatch_par([
            System::new(&mut renderer_events_system).with_mut::<MeshRenderConfigC>(),
            System::new(&mut vertex_mesh_system).with::<VertexMeshC>(),
            System::new(&mut hierarchy_propagation_system)
                .with::<Relation>()
                .with::<TransformC>()
                .with_mut::<HierarchyCacheC>(),
        ]);

        timings.batch0_render_events = renderer_events_system.run_time;
        timings.batch0_vertex_meshes = vertex_mesh_system.run_time;
        timings.batch0_hierarchy_propag = hierarchy_propagation_system.run_time;

        let t11 = Instant::now();
        timings.systems_batch0 = (t11 - t00).as_secs_f64();

        let t00 = Instant::now();

        // --------------------------------------------------------------------------------------------------

        buffer_updates.append(&mut vertex_mesh_system.buffer_updates);

        // --------------------------------------------------------------------------------------------------

        let mut h_cache_events_system = system::HierarchyCacheEvents {
            dirty_components: hierarchy_propagation_system.changed_h_caches,
            changed_uniforms: Default::default(),
            run_time: 0.0,
        };
        h_cache_events_system.run(scene.storage_mut().access());

        for entity in &h_cache_events_system.changed_uniforms {
            change_manager.record_modification::<UniformDataC>(*entity);
        }

        // --------------------------------------------------------------------------------------------------

        let mut uniform_data_events_system = system::UniformDataCompEvents {
            uniform_buffer_updates: &mut uniform_buffer_updates,
            dirty_components: change_manager.take_new(self.uniform_data_component_changes),
            renderables: &self.res.renderables,
            run_time: 0.0,
        };
        let mut mesh_upload_system = system::MeshUpload {
            device: &self.device,
            frame,
            meshes: &mut self.meshes,
            camera_pos: self.relative_camera_pos,
            run_time: 0.0,
        };

        scene.storage_mut().dispatch_par([
            System::new(&mut uniform_data_events_system).with::<UniformDataC>(),
            System::new(&mut mesh_upload_system).with::<HierarchyCacheC>(),
        ]);

        timings.batch1_h_cache = h_cache_events_system.run_time;
        timings.batch1_mesh_upload = mesh_upload_system.run_time;

        let t11 = Instant::now();
        timings.systems_batch1 = (t11 - t00).as_secs_f64();

        // Update material buffer
        // -------------------------------------------------------------------------------------------------------------
        if !self.material_updates.is_empty() {
            let mut data = Vec::<MaterialInfo>::with_capacity(self.material_updates.len());
            let mat_size = mem::size_of::<MaterialInfo>() as u64;

            let regions: Vec<CopyRegion> = self
                .material_updates
                .drain()
                .enumerate()
                .map(|(i, (id, info))| {
                    data.push(info);
                    CopyRegion::new(
                        i as u64 * mat_size,
                        id as u64 * mat_size,
                        mat_size.try_into().unwrap(),
                    )
                })
                .collect();

            let data: &[u8] = bytemuck::cast_slice(&data);

            buffer_updates.push(BufferUpdate::RegionsWrite(BufferRegionsWrite {
                buffer: self.res.material_buffer.handle(),
                data: data.to_smallvec(),
                regions,
            }));
        }

        if !uniform_buffer_updates.regions.is_empty() {
            buffer_updates.push(BufferUpdate::RegionsWrite(uniform_buffer_updates));
        }

        let t1 = Instant::now();
        timings.uniform_buffers_update = (t1 - t11).as_secs_f64();
        timings.total = (t1 - total_t0).as_secs_f64();

        (timings, buffer_updates)
    }

    fn main_frame_info(&self) -> FrameInfo {
        let camera = &self.active_camera;
        let cam_pos = self.relative_camera_pos;
        let cam_dir = camera.direction();
        let cam_proj = camera.projection();
        let cam_view: Mat4 = camera::create_view_matrix(&cam_pos, camera.rotation());
        let light = &self.lighting.with_weather(&self.weather);
        let weather = &self.weather;
        let origin_block = self.camera_pos_pivot.map(f64::floor);
        let origin_offset: Vec3 = glm::convert(self.camera_pos_pivot - origin_block);
        let cloud_offset = weather
            .cloud_offset
            .map(|v| v.rem_euclid(shader_ids::CLOUD_PERIOD as f64));
        let bolt = weather.bolt.map_or(Vec4::zeros(), |bolt| {
            Vec4::new(0.0, bolt.azimuth, bolt.seed, bolt.brightness)
        });
        let (shadow_cascades, shadow_texel_sizes) = shadow::cascades(
            cam_pos,
            self.camera_pos_pivot,
            light.light_dir,
            self.sun_path_axis,
        );
        let mut texel_sizes = Vec4::zeros();
        texel_sizes.as_mut_slice()[..shadow_texel_sizes.len()].copy_from_slice(&shadow_texel_sizes);

        let world_cam = *camera.position();
        let history_valid = self.has_temporal_history
            && self.render_size == self.prev_render_size
            && (world_cam - self.prev_camera_world).norm() < 64.0;
        let pivot_delta: Vec3 = if history_valid {
            glm::convert(self.camera_pos_pivot - self.prev_camera_pivot)
        } else {
            Vec3::zeros()
        };
        let temporal_reproj = Vec4::new(
            pivot_delta.x,
            pivot_delta.y,
            pivot_delta.z,
            if history_valid { 1.0 } else { 0.0 },
        );

        FrameInfo {
            camera: CameraInfo {
                pos: Vec4::new(cam_pos.x, cam_pos.y, cam_pos.z, 0.0),
                dir: Vec4::new(cam_dir.x, cam_dir.y, cam_dir.z, 0.0),
                proj: cam_proj,
                view: cam_view,
                view_inverse: glm::inverse(&cam_view),
                proj_view: cam_proj * cam_view,
                z_near: camera.z_near(),
                fovy: camera.fovy(),
            },
            // Points from the sun towards the ground
            main_light_dir: (-light.sun_dir).push(0.0),
            atlas_info: U32Vec4::new(self.res.texture_atlases[0].tile_width(), 0, 0, 0),
            frame_size: self.render_size,
            surface_size: self.presenter.surface_size(),
            scale_factor: self.presenter.scale_factor(),
            time: self.shader_time,
            fog_distance: self.fog_distance,
            light_dir: light.light_dir.push(0.0),
            light_color: light.light_color.push(0.0),
            ambient_color: light.ambient_color.push(0.0),
            horizon_color: light.horizon_color.push(0.0),
            sun_tint: light.sun_tint.push(0.0),
            night_sky: light.night_sky.push(light.moon),
            shadow_cascades,
            shadow_texel_sizes: texel_sizes,
            origin_block: glm::convert_unchecked::<_, I32Vec3>(origin_block).push(0),
            origin_offset: origin_offset.push((weather.cloud_height - origin_block.y) as f32),
            clouds: Vec4::new(
                weather.cloud_cover,
                weather.cloud_darkness,
                cloud_offset.x as f32,
                cloud_offset.y as f32,
            ),
            lightning: Vec4::new(weather.flash, bolt.y, bolt.z, bolt.w),
            cloud_light: light.cloud_sky_light.push(light.cloud_direct_light),
            haze: Vec4::new(weather.haze.x, weather.haze.y, 0.0, 0.0),
            sky_zenith: light.sky_zenith.push(0.0),
            sky_horizon_sun: light.sky_horizon_sun.push(0.0),
            sky_horizon_away: light.sky_horizon_away.push(0.0),
            camera_liquid: Vec4::new(self.camera_liquid_depth.unwrap_or(0.0), 0.0, 0.0, 0.0),
            prev_proj_view: self.prev_proj_view,
            temporal_reproj,
            temporal_frame: U32Vec4::new(self.temporal_frame, 0, 0, 0),
        }
    }

    /// Uploads the frame's buffer updates and records and submits the stages.
    fn on_render(
        &mut self,
        frame: &FrameToken,
        sw_image: &SwapchainImage,
        capture: Option<&CaptureTarget>,
        ctx: &EngineContext,
        mut buffer_updates: Vec<BufferUpdate>,
        update_timings: &mut UpdateTimings,
    ) -> RenderTimings {
        let mut timings = RenderTimings::default();
        let t0 = Instant::now();

        let scene = ctx.module_mut::<Scene>();
        let main_frame_info = self.main_frame_info();
        let surface_size = self.presenter.surface_size();

        let t_draw0 = Instant::now();
        let draw_list = DrawList::build(
            scene.storage(),
            &self.ordered_entities,
            &self.res,
            &self.meshes,
            &Frustum::new(&main_frame_info.camera.proj_view),
            &main_frame_info
                .shadow_cascades
                .map(|cascade| Frustum::new(&cascade)),
            &ShadowReceivers::new(&main_frame_info),
            self.relative_camera_pos,
            self.fog_distance.y,
        );
        let draw_list_time = (Instant::now() - t_draw0).as_secs_f64();

        let view = FrameView {
            ordered_entities: &self.ordered_entities,
            draw_list: &draw_list,
            active_camera: &self.active_camera,
            overlay_camera: &self.overlay_camera,
            relative_camera_pos: self.relative_camera_pos,
            per_frame_pool: &self.res.per_frame_pool,
            per_frame_set: self.res.per_frame_sets[frame.slot()],
            frame_slot: frame.slot(),
            temporal_frame: self.temporal_frame,
            per_frame_ub: &self.res.per_frame_ub,
            render_size: (self.render_size.x, self.render_size.y),
            surface_size: (surface_size.x, surface_size.y),
            swapchain: self.presenter.swapchain(),
            sw_image,
            capture,
        };

        let t_upload0 = Instant::now();
        let frame_infos = self.stage_manager.frame_infos(main_frame_info, &view);
        buffer_updates.extend(frame_infos.iter().enumerate().map(|(idx, info)| {
            BufferUpdate::Write(BufferWrite {
                buffer: self.res.per_frame_ub.handle(),
                dst_offset: idx as u64 * self.res.per_frame_ub.element_size(),
                data: bytemuck::bytes_of(info).to_smallvec(),
            })
        }));

        // Writes into resources shared by all frames (atlases, glyphs, frame infos) stay ordered after
        // earlier frames' reads: the frame's submit, which starts with the upload, waits on the GPU for the
        // previous frame, which finishes after all frames before it (one queue, increasing timeline values).
        let prev_frame_wait = self.frame_ring.prev_frame_wait();
        let upload = self
            .uploader
            .record(&self.device, frame, &buffer_updates, prev_frame_wait);
        let upload_time = (Instant::now() - t_upload0).as_secs_f64();
        update_timings.uniform_buffers_update += upload_time;
        update_timings.total += upload_time;

        let initial_waits = self.frame_ring.take_render_waits(frame);
        let frame_done = self.frame_ring.frame_done(frame);
        self.stage_manager
            .execute(
                &view,
                frame,
                upload,
                self.frame_ring.retired(frame),
                &initial_waits,
                frame_done,
            )
            .unwrap();

        // Advance shared temporal state after the frame has been submitted
        self.prev_proj_view = main_frame_info.camera.proj_view;
        self.prev_camera_pivot = self.camera_pos_pivot;
        self.prev_camera_world = *self.active_camera.position();
        self.prev_render_size = self.render_size;
        self.has_temporal_history = true;
        self.temporal_frame = self.temporal_frame.wrapping_add(1);

        let t1 = Instant::now();

        timings.stages.push(("draw_list".to_owned(), draw_list_time));
        timings
            .stages
            .extend_from_slice(self.stage_manager.last_stage_timings());
        // The upload counts as update time
        timings.total = (t1 - t0).as_secs_f64() - upload_time;
        timings
    }

    /// Whether the mesh of `entity` is on the GPU and drawn.
    pub fn has_mesh(&self, entity: &EntityId) -> bool {
        self.meshes.resident(entity).is_some()
    }

    /// Meshes that wait for their upload to the GPU and are not drawn yet.
    pub fn pending_mesh_uploads(&self) -> usize {
        self.meshes.n_queued()
    }

    /// Captures the next presented frame; `take_captured_frame` gives it afterwards.
    pub fn request_capture(&mut self, hide_ui: bool) {
        self.capture_request = Some(hide_ui);
    }

    pub fn take_captured_frame(&mut self) -> Option<CapturedFrame> {
        self.captured_frame.take()
    }

    /// Reads back the frame that was just submitted with `capture`. Waits for the GPU.
    fn finish_capture(&mut self, capture: CaptureTarget) {
        self.device.wait_idle().unwrap();
        self.captured_frame = Some(CapturedFrame {
            size: self.presenter.surface_size(),
            halves: capture.buffer.as_slice().to_vec(),
        });
    }

    pub fn on_draw(&mut self, ctx: &EngineContext) -> RendererTimings {
        let mut timings = RendererTimings::default();

        if !self.presenter.is_surface_valid(&self.device) {
            return timings;
        }

        // Wait until the GPU has finished the frame that last used this frame's slot
        let t_wait0 = Instant::now();
        let frame = self.frame_ring.begin_frame(
            self.settings.frames_in_flight,
            &mut ReleaseTargets {
                material_pipelines: &mut self.res.material_pipelines,
                uniform_buffer_offsets: &mut self.res.uniform_buffer_offsets,
            },
        );
        timings.frame_wait = (Instant::now() - t_wait0).as_secs_f64();

        let surface_status =
            self.presenter
                .update_swapchain(&self.device, &ctx.window.borrow(), &self.settings);
        match surface_status {
            SurfaceStatus::Ready => {}
            SurfaceStatus::Recreated => {
                let surface_size = self.presenter.surface_size();
                self.render_size = scaled_render_size(surface_size, self.settings.render_scale);
                self.active_camera.set_aspect(surface_size.x, surface_size.y);
            }
            SurfaceStatus::Unavailable => {
                self.frame_ring.cancel_frame(frame);
                return timings;
            }
        }

        let t_acq0 = Instant::now();
        let sw_image = self.presenter.acquire();
        timings.acquire = (Instant::now() - t_acq0).as_secs_f64();

        if let Some(sw_image) = sw_image {
            let capture = self.capture_request.take().map(|hide_ui| {
                let size = self.presenter.surface_size();
                CaptureTarget {
                    buffer: self
                        .device
                        .create_host_buffer(
                            vkw::BufferUsageFlags::TRANSFER_DST,
                            size.x as u64
                                * size.y as u64
                                * vkw::FORMAT_SIZES[&vkw::Format::RGBA16_FLOAT] as u64,
                        )
                        .unwrap(),
                    hide_ui,
                }
            });
            let (mut update_timings, buffer_updates) = self.on_update(&frame, ctx);
            timings.render = self.on_render(
                &frame,
                &sw_image,
                capture.as_ref(),
                ctx,
                buffer_updates,
                &mut update_timings,
            );
            timings.update = update_timings;
            // Only a submitted frame signals the timeline
            self.frame_ring.end_frame(frame);

            let t_pres0 = Instant::now();
            self.presenter.present(&self.device, sw_image);
            timings.present = (Instant::now() - t_pres0).as_secs_f64();

            if let Some(capture) = capture {
                self.finish_capture(capture);
            }
        } else {
            self.frame_ring.cancel_frame(frame);
        }

        if let FPSLimit::Limit(limit) = self.settings.fps_limit {
            let frame_delta = (Instant::now() - self.last_frame_ts).as_secs_f64();
            let to_wait = (1.0 / (limit as f64) - frame_delta).max(0.0);
            common::utils::high_precision_sleep(Duration::from_secs_f64(to_wait), Duration::from_micros(50));
        }
        self.last_frame_ts = Instant::now();

        timings
    }

    pub fn last_timings(&self) -> RendererTimings {
        self.last_timings.clone()
    }
}

impl EngineModule for MainRenderer {
    fn on_update(&mut self, dt: f64, ctx: &EngineContext) {
        self.last_timings = self.on_draw(ctx);
        self.shader_time = (self.shader_time + dt as f32) % 65536.0;
    }

    fn on_wsi_event(&mut self, _: &Window, event: &WSIEvent, _: &EngineContext) {
        match event {
            WSIEvent::Resized(new_size) => {
                self.presenter.on_resize(*new_size);
            }
            _ => {}
        }
    }

    fn on_stop(&mut self, _: &EngineContext) {
        // Up to two frames may still run on the GPU; other modules free their GPU resources after this
        let _ = self.device.wait_idle();
    }
}

impl Drop for MainRenderer {
    fn drop(&mut self) {
        self.frame_ring.release_all(
            &self.device,
            &mut ReleaseTargets {
                material_pipelines: &mut self.res.material_pipelines,
                uniform_buffer_offsets: &mut self.res.uniform_buffer_offsets,
            },
        );

        // Save pipeline cache
        if let Ok(pl_cache) = self.device.get_pipeline_cache() {
            let _ = fs::write(*PIPELINE_CACHE_FILENAME, pl_cache);
        }
    }
}
