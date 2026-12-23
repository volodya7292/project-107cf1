mod console;
pub mod controls;
pub(crate) mod day_cycle;
mod ui;
mod weather;

use crate::default_resource_mapping::DefaultResourceMapping;
use crate::dev_config::{CommandsFile, DevConfig};
use crate::frame_timings_log::FrameTimingsLog;
use crate::game::console::{Console, KeyResult};
use crate::game::controls::{Action, Binding, BindingCapture, CAPTURE_CANCEL_KEY, CaptureResult, Controls};
use crate::game::weather::WeatherEffects;
use crate::rendering::block_outline::BlockOutline;
use crate::rendering::clouds::CloudUniforms;
use crate::rendering::material_pipelines::MaterialPipelines;
use crate::rendering::overworld_renderer::OverworldRenderer;
use crate::rendering::precipitation::PrecipitationUniforms;
use crate::rendering::ui::register_ui_elements;
use crate::rendering::{self, material_pipelines};
use crate::resource_mapping::TextureSource;
use approx::AbsDiffEq;
use base::check_block;
use base::execution::default_queue;
use base::execution::timer::IntervalTimer;
use base::execution::virtual_processor::VirtualProcessor;
use base::main_registry::MainRegistry;
use base::overworld::accessor::ReadOnlyOverworldAccessorImpl;
use base::overworld::actions_storage::OverworldActionsStorage;
use base::overworld::block::AnyBlockState;
use base::overworld::facing::Facing;
use base::overworld::interface::local_interface::LocalOverworldInterface;
use base::overworld::light_state::LightLevel;
use base::overworld::liquid_state::LiquidState;
use base::overworld::position::BlockPos;
use base::overworld::raw_cluster::{BlockDataImpl, LightType};
use base::overworld::{DAY_LENGTH_TICKS, Overworld, OverworldOrchestrator, OverworldState};
use base::physics::aabb::AABB;
use base::physics::{G_ACCEL, MOTION_EPSILON, STEP_HEIGHTS, calc_acceleration, calc_force};
use common::glm::{DVec3, I64Vec3, Vec2, Vec3};
use common::lrc::{Lrc, LrcExtSized, OwnedRefMut};
use common::parking_lot::Mutex;
use common::rayon::prelude::*;
use common::resource_file::{BufferedResourceReader, ResourceFile};
use common::threading::SafeThreadPool;
use common::{glm, image};
use engine::event::{WSIEvent, WSIKeyboardInput};
use engine::module::input::Input;
use engine::module::main_renderer::vertex_mesh::VertexMeshCreate;
use engine::module::main_renderer::{MainRenderer, PostProcess, PostProcessTarget, WrapperObject, camera};
use engine::module::scene::Scene;
use engine::module::text_renderer::TextRenderer;
use engine::module::ui::UIRenderer;
use engine::module::ui::reactive::{StateId, UIReactor};
use engine::module::ui_interaction_manager::UIInteractionManager;
use engine::module::{EngineModule, main_renderer};
use engine::utils::basis::{Mipmaps, encode_rgba_to_basis};
use engine::vkw;
use engine::winit::event::ElementState;
use engine::winit::event_loop::ActiveEventLoop;
use engine::winit::window::{CursorGrabMode, Fullscreen, Window, WindowAttributes};
use engine::{EngineContext, winit};
use entity_data::EntityId;
use std::cell::RefMut;
use std::collections::VecDeque;
use std::f32::consts::FRAC_PI_2;
use std::f64::consts::PI;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use self::ui::common::{
    FRAMETIME_GRAPH_SAMPLES, FrametimeStats, FrametimeTextStats, HOTBAR_SLOTS, ui_root_states,
};

const PROGRAM_NAME: &str = "project-107cf1";
const DEF_WINDOW_SIZE: (u32, u32) = (1280, 720);
const PLAYER_CAMERA_OFFSET: DVec3 = DVec3::new(0.0, 0.625, 0.0);

pub trait SceneGameExt {
    fn resources(&self) -> Arc<BufferedResourceReader>;
}

impl SceneGameExt for Scene {
    fn resources(&self) -> Arc<BufferedResourceReader> {
        Arc::clone(&self.resource::<Arc<BufferedResourceReader>>())
    }
}

pub trait EngineCtxGameExt {
    fn app(&self) -> OwnedRefMut<dyn EngineModule, MainApp>;
    fn scene(&self) -> OwnedRefMut<dyn EngineModule, Scene>;
    fn resource_image(
        scene: &Scene,
        filename: &str,
    ) -> Result<Arc<image::RgbaImage>, Arc<common::resource_file::Error>>;
}

impl EngineCtxGameExt for EngineContext<'_> {
    fn app(&self) -> OwnedRefMut<dyn EngineModule, MainApp> {
        self.module_mut::<MainApp>()
    }

    fn scene(&self) -> OwnedRefMut<dyn EngineModule, Scene> {
        self.module_mut::<Scene>()
    }

    fn resource_image(
        scene: &Scene,
        filename: &str,
    ) -> Result<Arc<image::RgbaImage>, Arc<common::resource_file::Error>> {
        let resources = scene.resources();
        resources.get_image(filename)
    }
}

const DEFAULT_RENDER_DISTANCE: u32 = 256;

fn fog_range_for_render_distance(render_distance: u32) -> (f32, f32) {
    // End fog inside the loaded cluster sphere (one 24-block cluster plus margin before the load
    // boundary) so distant clusters are 100% faded into the sky and culled before the edge.
    let fog_end = (render_distance as f32 - 26.0).max(38.0);
    let fog_start = fog_end * 0.37;
    (fog_start, fog_end)
}

/// KosmicKrisp 1.4.363 drops to 44-77 FPS with FIFO present on 120 Hz, MoltenVK holds ~115.
const DEFAULT_VULKAN_DRIVER: &str = "MoltenVK";

/// Index of the first adapter whose Vulkan driver is `driver` (case-insensitive), else 0.
fn select_adapter(adapters: &[Arc<vkw::Adapter>], driver: &str) -> usize {
    let idx = adapters
        .iter()
        .position(|a| a.driver_name().eq_ignore_ascii_case(driver));
    if idx.is_none() {
        let available: Vec<_> = adapters.iter().map(|a| a.driver_name()).collect();
        common::log::warn!("Vulkan driver {driver} not found, available: {available:?}");
    }
    let idx = idx.unwrap_or(0);
    if let Some(a) = adapters.get(idx) {
        common::log::info!("Vulkan adapter: {} ({})", a.device_name(), a.driver_name());
    }
    idx
}

/// Valid values of the settings: their setters clamp to them.
pub const FOV_DEGREES_RANGE: (f32, f32) = (50.0, 110.0);
pub const MOUSE_SENSITIVITY_RANGE: (f64, f64) = (0.2, 3.0);
pub const RENDER_DISTANCE_RANGE: (u32, u32) = (64, 1024);
pub const UI_SCALE_RANGE: (f32, f32) = (0.75, 1.50);

struct GameSettings {
    fov_y: f32,
    mouse_sensitivity: f64,
    head_bobbing_enabled: bool,
    render_distance: u32,
    ui_scale: f32,
    controls: Controls,
}

/// Actions polled every frame, read once per frame from their bindings.
#[derive(Default)]
struct HeldActions {
    forward: bool,
    back: bool,
    left: bool,
    right: bool,
    jump: bool,
    down: bool,
    sprint: bool,
    place_block: bool,
    break_block: bool,
    fast_forward_time: bool,
}

impl HeldActions {
    fn new(controls: &Controls, input: &Input) -> Self {
        let held = |action| controls.is_held(action, input);
        Self {
            forward: held(Action::MoveForward),
            back: held(Action::MoveBack),
            left: held(Action::MoveLeft),
            right: held(Action::MoveRight),
            jump: held(Action::Jump),
            down: held(Action::Down),
            sprint: held(Action::Sprint),
            place_block: held(Action::PlaceBlock),
            break_block: held(Action::BreakBlock),
            fast_forward_time: held(Action::FastForwardTime),
        }
    }
}

pub struct MainApp {
    resources: Arc<BufferedResourceReader>,
    main_registry: Arc<MainRegistry>,
    res_map: Arc<DefaultResourceMapping>,
    default_queue: Arc<SafeThreadPool>,

    cursor_rel: Vec2,
    tick_timer: Option<IntervalTimer>,

    material_pipelines: MaterialPipelines,
    game_state: Option<Arc<Mutex<GameProcessState>>>,
    settings: GameSettings,
    selected_hotbar_slot: u32,
    god_rays_enabled: Arc<AtomicBool>,
    post_distortions_enabled: Arc<AtomicBool>,
    weather_effects: WeatherEffects,

    cursor_grab: bool,
    binding_capture: Option<BindingCapture>,
    console: Console,
    /// Set while a console command waits for something.
    pending_command: Option<console::Pending>,
    root_entity: EntityId,
    ui_reactor: Lrc<UIReactor>,

    frametime_samples_ms: VecDeque<f64>,
    graph_max_ms: f32,
    last_debug_text_update: Instant,
    dev_config: DevConfig,
    commands_file: CommandsFile,
    frame_timings_log: Option<FrameTimingsLog>,
    /// Edges of the block the player looks at; exists while an overworld is open.
    block_outline: Option<BlockOutline>,
}

const WALK_VELOCITY: f64 = 4.6;
const SPRINT_MULTIPLIER: f64 = 1.5;
const CROUCH_MULTIPLIER: f64 = 0.45;
const FLY_SPRINT_MULTIPLIER: f64 = 2.5;
const WATER_SPEED_MULTIPLIER: f64 = 0.75;
const JUMP_VELOCITY: f32 = 8.7;
const COYOTE_TIME: f64 = 0.11;
const JUMP_BUFFER_TIME: f64 = 0.12;
const CROUCH_EYE_DROP: f64 = 0.25;
/// How fast the eyes catch up after a step up, as the rate of an exponential decay per second.
const STEP_SMOOTHING: f64 = 14.0;
/// How far the eyes can fall behind. Without a limit, the quick steps of a steep slope add up until
/// the eyes are at the feet.
const MAX_STEP_LAG: f64 = STEP_HEIGHTS[STEP_HEIGHTS.len() - 1];
const WATER_GRAVITY: f32 = -4.5;
const WATER_TERMINAL_VEL: f32 = -2.5;
const WATER_SWIM_UP_VEL: f32 = 4.2;

fn has_ground_support(overworld: &Overworld, pos: DVec3, player_aabb: &AABB) -> bool {
    let foot_min_y = pos.y + player_aabb.min().y - 0.15;
    let foot_max_y = pos.y + player_aabb.min().y + 0.01;
    let probe_aabb = AABB::new(
        DVec3::new(
            pos.x + player_aabb.min().x,
            foot_min_y,
            pos.z + player_aabb.min().z,
        ),
        DVec3::new(
            pos.x + player_aabb.max().x,
            foot_max_y,
            pos.z + player_aabb.max().z,
        ),
    );

    let start: I64Vec3 = glm::convert_unchecked(glm::floor(probe_aabb.min()));
    let end: I64Vec3 = glm::convert_unchecked(glm::floor(probe_aabb.max()));

    let reg = overworld.main_registry().registry();
    let mut access = overworld.access();

    for x in start.x..=end.x {
        for y in start.y..=end.y {
            for z in start.z..=end.z {
                let bpos = BlockPos(I64Vec3::new(x, y, z));
                let Some(entry) = access.get_block(&bpos) else {
                    continue;
                };
                let block = reg.get_block(entry.block_id()).unwrap();
                if let Some(model) = reg.get_block_model(block.model_id()) {
                    let offset: DVec3 = glm::convert(bpos.0);
                    for block_aabb in model.collision_boxes(&entry) {
                        if block_aabb.translate(&offset).collides_with(&probe_aabb) {
                            return true;
                        }
                    }
                }
            }
        }
    }

    false
}

fn calc_bobbing_displacement(walk_time: f64, walk_vel: f64, camera_orientation: Vec3) -> DVec3 {
    const BOBBING_HEIGHT: f64 = 0.05;
    const BOBBING_WIDTH: f64 = 0.04;

    let bobbing_freq: f64 = 0.7 * walk_vel;
    let wave = (walk_time * 2.0 * PI * bobbing_freq * 0.5).sin();

    let disp_y_norm = wave.powi(2);

    let mut displacement = DVec3::zeros();
    displacement += camera::move_xz(camera_orientation, 0.0, (wave) * BOBBING_WIDTH * 0.5);
    displacement.y -= disp_y_norm * BOBBING_HEIGHT;

    displacement
}

/// How far the surface of the liquid that `eye` is in is above it.
fn depth_in_liquid(access: &mut impl ReadOnlyOverworldAccessorImpl, eye: DVec3) -> Option<f32> {
    /// Deeper, there is no light from the surface.
    const MAX_DEPTH: i32 = 64;

    let block_pos = BlockPos::from_f64(&eye);
    let mut depth = block_pos.0.y as f64 - eye.y;
    for up in 0..MAX_DEPTH {
        let Some(block) = access.get_block(&block_pos.offset_i32(&glm::vec3(0, up, 0))) else {
            break;
        };
        let level = block.liquid_state().level();
        depth += level as f64 / LiquidState::MAX_LEVEL as f64;
        if level < LiquidState::MAX_LEVEL {
            break;
        }
    }
    // The surface swings below the level of the blocks
    depth -= shader_ids::LIQUID_SWELL_HEIGHT;
    (depth > 0.0).then_some(depth as f32)
}

impl MainApp {
    const BASE_MOUSE_SENSITIVITY: f64 = 0.0022;
    const PLAYER_MASS: f32 = 80.0;
    const DAY_CYCLE_TIME_INTERVAL: f64 = 60.0 * 30.0; // 30 minutes
    const SATIETY_IDLE_DECREASE_SPEED: f64 = 1.0 / Self::DAY_CYCLE_TIME_INTERVAL;
    const HEALTH_MAX_REGEN_SPEED: f64 = 1.0 / 200.0;
    const HEALTH_REGEN_THRESHOLD: f64 = 0.5; // health won't automatically regenerate past this value
    const MAX_SAFE_PLAYER_VELOCITY: f32 = 16.0;
    const FATAL_PLAYER_VELOCITY: f32 = 28.0;

    pub fn init(ctx: &EngineContext) {
        let dev_config = DevConfig::load();
        if dev_config.fullscreen {
            Self::set_fullscreen(&ctx.window(), true);
        }

        ctx.register_module(Scene::new());

        let root_entity = *ctx
            .module_mut::<Scene>()
            .add_object(None, WrapperObject::new())
            .unwrap();

        let god_rays_enabled = Arc::new(AtomicBool::new(false));
        let post_distortions_enabled = Arc::new(AtomicBool::new(false));
        let precipitation_uniforms = Arc::new(Mutex::new(PrecipitationUniforms::default()));
        let precipitation_enabled = Arc::new(AtomicBool::new(false));
        let cloud_uniforms = Arc::new(Mutex::new(CloudUniforms::default()));
        let renderer_post_processes = vec![
            PostProcess {
                name: "clouds".to_string(),
                shader_code: include_bytes!("../res/shaders/post_process/post_clouds.frag.spv").to_vec(),
                uniform_data: cloud_uniforms.clone(),
                enabled: None,
                target: PostProcessTarget::Side {
                    divisor: rendering::clouds::RESOLUTION_DIVISOR,
                },
            },
            PostProcess {
                name: "sky".to_string(),
                shader_code: include_bytes!("../res/shaders/post_process/post_sky.frag.spv").to_vec(),
                uniform_data: Arc::new(Mutex::new(())),
                enabled: None,
                target: PostProcessTarget::Frame,
            },
            PostProcess {
                name: "god_rays".to_string(),
                shader_code: include_bytes!("../res/shaders/post_process/post_god_rays.frag.spv").to_vec(),
                uniform_data: Arc::new(Mutex::new(())),
                enabled: Some(god_rays_enabled.clone()),
                target: PostProcessTarget::Side { divisor: 4 },
            },
            PostProcess {
                name: "god_rays_add".to_string(),
                shader_code: include_bytes!("../res/shaders/post_process/post_god_rays_add.frag.spv")
                    .to_vec(),
                uniform_data: Arc::new(Mutex::new(())),
                enabled: Some(god_rays_enabled.clone()),
                target: PostProcessTarget::Frame,
            },
            PostProcess {
                name: "precipitation".to_string(),
                shader_code: include_bytes!("../res/shaders/post_process/post_precipitation.frag.spv")
                    .to_vec(),
                uniform_data: precipitation_uniforms.clone(),
                enabled: Some(precipitation_enabled.clone()),
                target: PostProcessTarget::Frame,
            },
            PostProcess {
                name: "liquid_shafts".to_string(),
                shader_code: include_bytes!("../res/shaders/post_process/post_liquid_shafts.frag.spv")
                    .to_vec(),
                uniform_data: Arc::new(Mutex::new(())),
                enabled: Some(post_distortions_enabled.clone()),
                target: PostProcessTarget::Side { divisor: 4 },
            },
            PostProcess {
                name: "liquid_distortions".to_string(),
                shader_code: include_bytes!("../res/shaders/post_process/post_distortions.frag.spv").to_vec(),
                uniform_data: Arc::new(Mutex::new(())),
                enabled: Some(post_distortions_enabled.clone()),
                target: PostProcessTarget::Frame,
            },
        ];
        let mut renderer = MainRenderer::new(
            "VulkanRenderer",
            &ctx.window(),
            main_renderer::Settings {
                fps_limit: main_renderer::FPSLimit::VSync,
                prefer_triple_buffering: true,
                render_scale: dev_config.render_scale.unwrap_or(1.0),
                frames_in_flight: dev_config
                    .frames_in_flight
                    .unwrap_or(main_renderer::MAX_FRAMES_IN_FLIGHT as u32),
            },
            main_renderer::TextureSettings {
                mipmaps: true,
                quality: main_renderer::TextureQuality::STANDARD,
                max_anisotropy: rendering::constants::DEFAULT_MAX_ANISOTROPY,
            },
            rendering::constants::MAX_TEXTURE_COUNT,
            |adapters| {
                select_adapter(
                    adapters,
                    dev_config.driver.as_deref().unwrap_or(DEFAULT_VULKAN_DRIVER),
                )
            },
            root_entity,
            ctx,
            renderer_post_processes,
        );
        let (fog_start, fog_end) = fog_range_for_render_distance(DEFAULT_RENDER_DISTANCE);
        renderer.set_fog_distance(fog_start, fog_end);
        ctx.register_module(renderer);

        ctx.register_module(TextRenderer::new(ctx));
        ctx.register_module(UIRenderer::new(ctx, root_entity));
        ctx.register_module(UIInteractionManager::new(ctx));
        ctx.register_module(Input::new());

        register_ui_elements(ctx);

        let resources = BufferedResourceReader::new(ResourceFile::open("resources").unwrap());

        let main_registry = MainRegistry::init();
        let res_map = DefaultResourceMapping::init(&main_registry, &resources);

        let mat_pipelines;
        {
            mat_pipelines = material_pipelines::create(&resources, ctx);

            let mut renderer = ctx.module_mut::<MainRenderer>();

            // Generated textures are encoded in parallel; loading into the atlas is sequential
            let textures = res_map.storage().textures();
            let encoded: Vec<Option<Vec<u8>>> = textures
                .par_iter()
                .map(|(ty, source)| match source {
                    TextureSource::Resource(_) => None,
                    TextureSource::Generated { size, rgba, cutout } => {
                        let mipmaps = if *cutout {
                            Mipmaps::PreserveAlphaCoverage {
                                threshold: main_renderer::CUTOUT_ALPHA_THRESHOLD,
                            }
                        } else {
                            Mipmaps::Box
                        };
                        // Generated images are sRGB, as the albedo atlas
                        Some(encode_rgba_to_basis(*size, rgba, ty.is_srgb(), mipmaps))
                    }
                })
                .collect();

            for (index, ((ty, source), encoded)) in textures.iter().zip(&encoded).enumerate() {
                match (source, encoded) {
                    (TextureSource::Resource(res_ref), _) => {
                        renderer.load_texture_into_atlas(index as u32, *ty, res_ref.clone());
                    }
                    (TextureSource::Generated { .. }, Some(basis)) => {
                        renderer.load_basis_texture_into_atlas(index as u32, *ty, basis);
                    }
                    (TextureSource::Generated { .. }, None) => unreachable!(),
                }
            }

            for (id, material) in res_map.storage().materials().iter().enumerate() {
                renderer.set_material(id as u32, material.info());
            }
        }

        let ui_root_element = {
            let ui_renderer = ctx.module_mut::<UIRenderer>();
            *ui_renderer.root_ui_entity()
        };

        let ui_reactor = { UIReactor::new(move |ctx| ui::overlay_root(ctx, ui_root_element)) };

        let test_mesh = {
            let gltf_model =
                engine::gltf::load_simple_gltf(&resources.get("models/material_item_blob.glb").unwrap())
                    .unwrap();
            let gltf_vertices: Vec<_> = gltf_model.vertices().collect();

            let renderer = ctx.module::<MainRenderer>();

            renderer
                .device()
                .create_vertex_mesh(gltf_vertices.as_slice().into(), gltf_model.indices.as_deref())
                .unwrap()
        };

        let game = MainApp {
            resources: Arc::clone(&resources),
            main_registry: Arc::clone(&main_registry),
            res_map,
            default_queue: default_queue().unwrap(),
            cursor_rel: Default::default(),
            tick_timer: None,
            material_pipelines: mat_pipelines,
            game_state: None,
            settings: GameSettings {
                fov_y: 80.0_f32.to_radians(),
                mouse_sensitivity: 1.0,
                head_bobbing_enabled: true,
                render_distance: DEFAULT_RENDER_DISTANCE,
                ui_scale: 1.0,
                controls: Controls::load(),
            },
            selected_hotbar_slot: 0,
            god_rays_enabled,
            post_distortions_enabled,
            weather_effects: WeatherEffects::new(
                precipitation_uniforms,
                precipitation_enabled,
                cloud_uniforms,
            ),
            cursor_grab: false,
            binding_capture: None,
            console: Console::default(),
            pending_command: None,
            root_entity,
            ui_reactor: Lrc::wrap(ui_reactor),
            frametime_samples_ms: VecDeque::with_capacity(300),
            graph_max_ms: 25.0,
            last_debug_text_update: Instant::now() - Duration::from_secs(1),
            frame_timings_log: dev_config.log_frame_timings.then(FrameTimingsLog::new),
            block_outline: None,
            dev_config,
            commands_file: CommandsFile::default(),
        };
        ctx.register_module(game);

        ctx.module::<Scene>().register_resource(resources);

        if !Self::data_dir().exists() {
            fs::create_dir(Self::data_dir()).unwrap();
        }
        if !Self::worlds_dir().exists() {
            fs::create_dir(Self::worlds_dir()).unwrap();
        }
    }

    pub fn create_window(event_loop: &ActiveEventLoop) -> Window {
        let window = event_loop
            .create_window(
                WindowAttributes::default()
                    .with_title(PROGRAM_NAME)
                    .with_inner_size(winit::dpi::LogicalSize::new(DEF_WINDOW_SIZE.0, DEF_WINDOW_SIZE.1))
                    .with_resizable(true),
            )
            .unwrap();

        // Center the window
        let win_size = window.outer_size();
        let mon_size = window.current_monitor().unwrap().size();
        window.set_outer_position(winit::dpi::PhysicalPosition {
            x: (mon_size.width as i32 - win_size.width as i32) / 2,
            y: (mon_size.height as i32 - win_size.height as i32) / 2,
        });

        window
    }

    pub fn resources(&self) -> &Arc<BufferedResourceReader> {
        &self.resources
    }

    pub fn ui_reactor(&self) -> RefMut<'_, UIReactor> {
        self.ui_reactor.borrow_mut()
    }

    pub fn grab_cursor(&mut self, window: &Window, enabled: bool, _ctx: &EngineContext) {
        if self.cursor_grab == enabled {
            return;
        }
        self.cursor_grab = enabled;
        self.cursor_rel = Vec2::zeros();

        if !enabled {
            if let Some(game_state) = self.game_state.as_ref() {
                let mut curr_state = game_state.lock();
                curr_state.do_set_block = false;
                curr_state.do_remove_block = false;
                curr_state.pending_set_block = false;
                curr_state.pending_remove_block = false;
            }
        }

        if enabled {
            window
                .set_cursor_grab(CursorGrabMode::Locked)
                .or_else(|_| window.set_cursor_grab(CursorGrabMode::Confined))
                .unwrap();
        } else {
            window.set_cursor_grab(CursorGrabMode::None).unwrap();
        }

        window.set_cursor_visible(!enabled);
    }

    pub fn is_in_game(&self) -> bool {
        self.game_state.is_some()
    }

    pub fn is_cursor_grabbed(&self) -> bool {
        self.cursor_grab
    }

    pub fn fov_degrees(&self) -> f32 {
        self.settings.fov_y.to_degrees()
    }

    pub fn set_fov_degrees(&mut self, deg: f32) {
        self.settings.fov_y = deg.clamp(FOV_DEGREES_RANGE.0, FOV_DEGREES_RANGE.1).to_radians();
    }

    pub fn mouse_sensitivity(&self) -> f64 {
        self.settings.mouse_sensitivity
    }

    pub fn set_mouse_sensitivity(&mut self, sens: f64) {
        self.settings.mouse_sensitivity = sens.clamp(MOUSE_SENSITIVITY_RANGE.0, MOUSE_SENSITIVITY_RANGE.1);
    }

    pub fn head_bobbing_enabled(&self) -> bool {
        self.settings.head_bobbing_enabled
    }

    pub fn set_head_bobbing_enabled(&mut self, enabled: bool) {
        self.settings.head_bobbing_enabled = enabled;
    }

    pub fn render_distance(&self) -> u32 {
        self.settings.render_distance
    }

    pub fn set_render_distance(&mut self, dist: u32, ctx: &EngineContext) {
        let dist = dist.clamp(RENDER_DISTANCE_RANGE.0, RENDER_DISTANCE_RANGE.1);
        self.settings.render_distance = dist;
        let (fog_start, fog_end) = fog_range_for_render_distance(dist);
        ctx.module_mut::<MainRenderer>()
            .set_fog_distance(fog_start, fog_end);
        if let Some(game_state) = self.game_state.as_ref() {
            let state = game_state.lock();
            if let Some(orchestrator) = state.overworld_orchestrator.as_ref() {
                let mut orch = orchestrator.lock();
                orch.set_xz_render_distance(dist as u64);
                orch.set_y_render_distance(dist as u64);
            }
        }
    }

    pub fn ui_scale(&self) -> f32 {
        self.settings.ui_scale
    }

    pub fn render_scale(ctx: &EngineContext) -> f32 {
        ctx.module::<MainRenderer>().settings().render_scale
    }

    pub fn vsync(ctx: &EngineContext) -> bool {
        ctx.module::<MainRenderer>().settings().fps_limit == main_renderer::FPSLimit::VSync
    }

    pub fn set_vsync(enabled: bool, ctx: &EngineContext) {
        let mut renderer = ctx.module_mut::<MainRenderer>();
        let mut settings = *renderer.settings();
        settings.fps_limit = if enabled {
            main_renderer::FPSLimit::VSync
        } else {
            main_renderer::FPSLimit::Unlimited
        };
        renderer.set_settings(settings);
    }

    pub fn set_render_scale(scale: f32, ctx: &EngineContext) {
        let mut renderer = ctx.module_mut::<MainRenderer>();
        let mut settings = *renderer.settings();
        settings.render_scale = scale;
        renderer.set_settings(settings);
    }

    pub fn set_fullscreen(window: &Window, fullscreen: bool) {
        window.set_fullscreen(fullscreen.then_some(Fullscreen::Borderless(None)));
    }

    pub fn set_ui_scale(&mut self, scale: f32, ctx: &EngineContext) {
        let clamped = (scale * 20.0).round() / 20.0;
        let clamped = clamped.clamp(UI_SCALE_RANGE.0, UI_SCALE_RANGE.1);
        self.settings.ui_scale = clamped;
        ctx.set_ui_scale(clamped);
    }

    /// Makes the settings view read the settings again, after they changed elsewhere.
    pub fn notify_settings_changed(&self) {
        if let Ok(ui_reactor) = self.ui_reactor.try_borrow()
            && let Some(state) = ui_reactor.root_state(&ui_root_states::SETTINGS_REVISION)
        {
            state.update_with(|v| v.wrapping_add(1));
        }
    }

    pub fn select_hotbar_slot(&mut self, slot: u32) {
        let slot = slot % 3;
        self.selected_hotbar_slot = slot;

        if let Some(game_state) = self.game_state.as_ref() {
            let mut curr_state = game_state.lock();
            match slot {
                0 => {
                    curr_state.curr_block = self.main_registry.block_test.into_any();
                    curr_state.set_water = false;
                }
                1 => {
                    curr_state.curr_block = self.main_registry.block_glow.into_any();
                    curr_state.set_water = false;
                }
                _ => {
                    curr_state.set_water = true;
                }
            }
        }

        if let Ok(ui_reactor) = self.ui_reactor.try_borrow() {
            if let Some(state) = ui_reactor.root_state(&ui_root_states::SELECTED_INVENTORY_ITEM_IDX) {
                state.update(slot);
            }
        }
    }

    pub fn show_main_menu(&self, visible: bool) {
        let ui_reactor = self.ui_reactor.borrow();
        if let Some(state) = ui_reactor.root_state(&ui_root_states::MENU_VISIBLE) {
            state.update(visible);
        }
    }

    pub fn is_menu_visible(&self) -> Option<bool> {
        let ui_reactor = self.ui_reactor.borrow();
        ui_reactor
            .root_state(&ui_root_states::MENU_VISIBLE)
            .map(|v| *v.value())
    }

    pub fn make_world_path(overworld_name: &str) -> PathBuf {
        Self::worlds_dir().join(overworld_name)
    }

    pub fn create_overworld(&mut self, overworld_name: &str, seed_str: &str) {
        let world_path = Self::make_world_path(overworld_name);

        let seed_digest = common::ring::digest::digest(&common::ring::digest::SHA256, seed_str.as_bytes());
        let seed = u64::from_le_bytes((seed_digest.as_ref()[..8]).try_into().unwrap());

        LocalOverworldInterface::create_overworld(world_path, OverworldState::new(seed));
    }

    pub fn delete_overworld(&mut self, overworld_name: &str) {
        let world_path = Self::make_world_path(overworld_name);
        let _ = fs::remove_dir_all(world_path);
    }

    pub fn enter_overworld(&mut self, ctx: &EngineContext, overworld_name: &str) {
        let world_path = Self::make_world_path(overworld_name);

        let interface = LocalOverworldInterface::new(world_path, &self.main_registry);
        let overworld = Overworld::new(&self.main_registry, Arc::new(interface));

        // crate::proto::make_world_preview_image(overworld.generator());

        let params = overworld.interface().persisted_state();

        let player_pos = params.player_state().position().unwrap_or_else(|| {
            let block_spawn_point = overworld.interface().generator().gen_spawn_point().0;
            let real_spawn_point: DVec3 = glm::convert(block_spawn_point);
            real_spawn_point + glm::vec3(0.5, 0.5, 0.5)
        });
        let _player_velocity = params.player_state().velocity();
        self.console.set_biome_names(
            overworld
                .interface()
                .generator()
                .biome_names_at(BlockPos::from_f64(&player_pos))
                .unwrap_or_default(),
        );

        let mut overworld_orchestrator = OverworldOrchestrator::new(&overworld);
        let render_dist = self.settings.render_distance as u64;
        overworld_orchestrator.set_xz_render_distance(render_dist);
        overworld_orchestrator.set_y_render_distance(render_dist);
        overworld_orchestrator.set_stream_pos(player_pos);
        let overworld_orchestrator = Arc::new(Mutex::new(overworld_orchestrator));

        let overworld_renderer = OverworldRenderer::new(
            Arc::clone(ctx.module::<MainRenderer>().device()),
            self.material_pipelines.cluster_opaque,
            self.material_pipelines.cluster_cutout,
            Arc::clone(self.main_registry.registry()),
            Arc::clone(self.res_map.storage()),
            Arc::clone(overworld_orchestrator.lock().loaded_clusters()),
            self.root_entity,
        );
        let overworld_renderer = Arc::new(Mutex::new(overworld_renderer));

        overworld.interface().update_persisted_state(&|state| {
            state.update_player_state(|p_state| {
                p_state.set_position(player_pos);
            })
        });

        // TODO: save tick_count_state to disk

        let new_game_state = Arc::new(Mutex::new(GameProcessState {
            last_tick_start: Instant::now(),
            tick_count: params.tick_count,
            overworld,
            overworld_orchestrator: Some(overworld_orchestrator),
            overworld_renderer: Some(Arc::clone(&overworld_renderer)),
            res_map: Arc::clone(&self.res_map),
            player_aabb: AABB::from_size(DVec3::new(0.6, 1.75, 0.6)),
            fall_time: 0.0,
            walk_time: 0.0,
            walk_velocity: Vec3::zeros(),
            bobbing_offset: Vec3::zeros(),
            is_grounded: false,
            is_sprinting: false,
            is_crouching: false,
            in_water: false,
            coyote_timer: 0.0,
            jump_buffer_timer: 0.0,
            crouch_offset: 0.0,
            landing_dip_offset: 0.0,
            step_offset: 0.0,
            current_fov_y: self.settings.fov_y,
            look_at_block: None,
            block_set_cooldown: 0.0,
            do_set_block: false,
            curr_block: self.main_registry.block_test.into_any(),
            set_water: false,
            change_stream_pos: true,
            player_collision_enabled: true,
            time_speed: 1.0,
            do_remove_block: false,
            pending_set_block: false,
            pending_remove_block: false,
        }));

        self.game_state = Some(Arc::clone(&new_game_state));
        self.block_outline = Some(BlockOutline::new(
            Arc::clone(ctx.module::<MainRenderer>().device()),
            self.material_pipelines.block_outline,
            &mut ctx.scene(),
            self.root_entity,
        ));
        self.select_hotbar_slot(self.selected_hotbar_slot);
        self.tick_timer = Some(IntervalTimer::start(
            Duration::from_millis(20),
            VirtualProcessor::new(&self.default_queue),
            move || {
                let _t0 = Instant::now();
                on_tick(new_game_state.clone(), overworld_renderer.clone());
                let _t1 = Instant::now();
                // println!("tick_inner {}", (t1 - t0).as_millis());
            },
        ));

        self.show_main_menu(false);
    }

    /// The block the player looks at and the box around its collision shapes.
    fn look_at_block_bounds(&self) -> Option<(BlockPos, AABB)> {
        let state = self.game_state.as_ref()?.lock();
        let (pos, _) = state.look_at_block?;
        let registry = self.main_registry.registry();
        let mut access = state.overworld.access();
        let data = access.get_block(&pos)?;
        let block = registry.get_block(data.block_id())?;
        let bounds = registry
            .get_block_model(block.model_id())?
            .collision_boxes(&data)
            .reduce(|a, b| a.combine(&b))
            .unwrap_or_else(AABB::block);
        Some((pos, bounds))
    }

    pub fn exit_overworld(&mut self, ctx: &EngineContext) {
        self.console.close();
        if let Some(tick_timer) = self.tick_timer.take() {
            tick_timer.stop_and_join();
            println!("World timer stopped.");
        }

        let Some(game_state) = self.game_state.take() else {
            return;
        };
        {
            let mut game_state = game_state.lock();

            if let Some(overworld_orchestrator) = game_state.overworld_orchestrator.take() {
                overworld_orchestrator.lock().stop_and_join();
            }

            if let Some(overworld_renderer) = game_state.overworld_renderer.take() {
                overworld_renderer.lock().cleanup_everything(&mut ctx.scene());
            }

            if let Some(outline) = self.block_outline.take() {
                outline.remove(&mut ctx.scene());
            }

            println!("Overworld engine stopped. Saving changes...");

            let local_interface = game_state
                .overworld
                .interface()
                .as_any()
                .downcast_ref::<LocalOverworldInterface>()
                .unwrap();
            local_interface.stop_and_commit_changes();
        }

        println!("Cleaning up...");
        drop(game_state);
    }

    pub fn respawn_player(&self) {
        let mut game_state = self.game_state.as_ref().unwrap().lock();

        let player_pos = {
            let block_spawn_point = game_state.overworld.interface().generator().gen_spawn_point().0;
            let real_spawn_point: DVec3 = glm::convert(block_spawn_point);
            real_spawn_point + glm::vec3(0.5, 0.5, 0.5)
        };

        game_state.fall_time = 0.0;
        game_state.walk_velocity = Vec3::zeros();
        game_state.bobbing_offset = Vec3::zeros();
        game_state.is_grounded = false;
        game_state.coyote_timer = 0.0;
        game_state.jump_buffer_timer = 0.0;
        game_state.crouch_offset = 0.0;
        game_state.landing_dip_offset = 0.0;
        game_state.step_offset = 0.0;

        game_state.overworld.interface().update_persisted_state(&|state| {
            state.update_player_state(|p_state| {
                p_state.set_health(1.0);
                p_state.set_satiety(1.0);
                p_state.set_position(player_pos);
                p_state.set_velocity(Vec3::zeros());
            });
        });
    }

    pub fn data_dir() -> PathBuf {
        dirs::data_dir().unwrap().join(PROGRAM_NAME)
    }

    pub fn worlds_dir() -> PathBuf {
        Self::data_dir().join("overworlds")
    }

    pub fn get_world_name_list(&self) -> Vec<String> {
        let dir = Self::worlds_dir();
        let contents = dir.read_dir().unwrap();
        contents
            .filter_map(Result::ok)
            .filter(|entry| entry.path().is_dir())
            .filter_map(|entry| entry.file_name().to_str().map(|v| v.to_string()))
            .collect()
    }

    fn on_game_wsi_event(&mut self, main_window: &Window, event: &WSIEvent) {
        match event {
            WSIEvent::MouseWheel { delta } => {
                if delta.abs() > 1e-6 {
                    self.step_hotbar_slot(if *delta > 0.0 { -1 } else { 1 });
                }
            }
            // Raw mouse motion also arrives while another app is in front (macOS)
            WSIEvent::MouseMotion { delta } if main_window.has_focus() => {
                self.cursor_rel += glm::convert::<_, Vec2>(*delta);
            }
            _ => {}
        }
    }

    fn step_hotbar_slot(&mut self, delta: i32) {
        let count = HOTBAR_SLOTS.len() as i32;
        let next_slot = (self.selected_hotbar_slot as i32 + delta).rem_euclid(count) as u32;
        self.select_hotbar_slot(next_slot);
    }

    /// Whether the HUD takes input: in game, menu closed and the player alive.
    /// Unlike player control, this also holds while the inventory is open.
    fn is_hud_active(&self) -> bool {
        let ui_reactor = self.ui_reactor.borrow();
        let flag = |id: &StateId<bool>| ui_reactor.root_state(id).is_some_and(|s| *s.value());
        let health = ui_reactor
            .root_state(&ui_root_states::PLAYER_HEALTH)
            .map_or(0.0, |s| *s.value());
        flag(&ui_root_states::IN_GAME_PROCESS) && !flag(&ui_root_states::MENU_VISIBLE) && health > 0.0
    }

    fn toggle_root_state(&self, id: &StateId<bool>) {
        if let Some(state) = self.ui_reactor.borrow().root_state(id) {
            state.update_with(|v| !*v);
        }
    }

    /// Closes the inventory, otherwise toggles the menu while in game.
    fn on_escape(&self) {
        if !self.is_in_game() {
            return;
        }
        let closed_inventory = {
            let ui_reactor = self.ui_reactor.borrow();
            match ui_reactor.root_state(&ui_root_states::INVENTORY_VISIBLE) {
                Some(inv_state) if *inv_state.value() => {
                    inv_state.update(false);
                    true
                }
                _ => false,
            }
        };
        if !closed_inventory {
            self.show_main_menu(!self.is_menu_visible().unwrap_or(false));
        }
    }

    /// Handles a press or release of a bound input. Held actions are polled in `on_update_game_input`.
    fn on_action(&mut self, action: Action, pressed: bool, main_window: &Window, ctx: &EngineContext) {
        let controls_player = self.cursor_grab && self.game_state.is_some();

        match action {
            Action::Fullscreen if pressed => {
                Self::set_fullscreen(main_window, main_window.fullscreen().is_none());
            }
            Action::DebugInfo if pressed => {
                self.toggle_root_state(&ui_root_states::DEBUG_INFO_VISIBLE);
            }
            Action::Screenshot if pressed && self.is_in_game() => {
                console::commands::execute(self, ctx, "/screenshot");
            }
            Action::Inventory if pressed && self.is_hud_active() => {
                self.toggle_root_state(&ui_root_states::INVENTORY_VISIBLE);
            }
            Action::HotbarPrev if pressed && self.is_hud_active() => self.step_hotbar_slot(-1),
            Action::HotbarNext if pressed && self.is_hud_active() => self.step_hotbar_slot(1),
            _ if !controls_player => {}
            Action::HotbarSlot1 if pressed => self.select_hotbar_slot(0),
            Action::HotbarSlot2 if pressed => self.select_hotbar_slot(1),
            Action::HotbarSlot3 if pressed => self.select_hotbar_slot(2),
            Action::ToggleCursorGrab if pressed => {
                self.grab_cursor(main_window, !self.cursor_grab, ctx);
            }
            Action::Jump
            | Action::ToggleFlying
            | Action::ToggleStreamPos
            | Action::NextWeather
            | Action::PrintPosition
            | Action::PlaceBlock
            | Action::BreakBlock => {
                let mut curr_state = self.game_state.as_ref().unwrap().lock();
                match (action, pressed) {
                    (Action::Jump, true) => curr_state.jump_buffer_timer = JUMP_BUFFER_TIME,
                    (Action::ToggleFlying, true) => {
                        curr_state.player_collision_enabled = !curr_state.player_collision_enabled;
                    }
                    (Action::ToggleStreamPos, true) => {
                        curr_state.change_stream_pos = !curr_state.change_stream_pos;
                    }
                    (Action::NextWeather, true) => {
                        curr_state.overworld.interface().update_persisted_state(&|state| {
                            let next = state.weather.kind().cycled();
                            state.weather.set_kind(next, state.seed);
                        });
                    }
                    (Action::PrintPosition, true) => {
                        let player_state = curr_state.overworld.interface().persisted_state().player_state();
                        println!("{:?}", player_state.position());
                    }
                    (Action::PlaceBlock, true) => {
                        curr_state.pending_set_block = true;
                        curr_state.do_set_block = true;
                    }
                    (Action::BreakBlock, true) => {
                        curr_state.pending_remove_block = true;
                        curr_state.do_remove_block = true;
                    }
                    (Action::PlaceBlock, false) => {
                        curr_state.do_set_block = false;
                        curr_state.block_set_cooldown = 0.0;
                    }
                    (Action::BreakBlock, false) => {
                        curr_state.do_remove_block = false;
                        curr_state.block_set_cooldown = 0.0;
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }

    pub fn controls(&self) -> &Controls {
        &self.settings.controls
    }

    fn set_controls(&mut self, controls: Controls) {
        controls.save();
        self.settings.controls = controls.clone();
        if let Some(state) = self.ui_reactor.borrow().root_state(&ui_root_states::CONTROLS) {
            state.update(controls);
        }
    }

    pub fn reset_controls(&mut self) {
        self.set_controls(Controls::default());
    }

    /// Captures the next pressed input as the binding of the slot.
    pub fn start_binding_capture(&mut self, action: Action, slot: usize) {
        self.binding_capture = Some(BindingCapture::new(action, slot));
        self.update_binding_capture_state();
    }

    fn update_binding_capture_state(&self) {
        let label = self.binding_capture.map(|c| c.action.label());
        if let Some(state) = self
            .ui_reactor
            .borrow()
            .root_state(&ui_root_states::BINDING_CAPTURE)
        {
            state.update(label);
        }
    }

    /// Applies the capture once it has a result.
    fn update_binding_capture(&mut self) {
        let Some(capture) = self.binding_capture else {
            return;
        };
        let Some(result) = capture.result() else {
            return;
        };

        let new_binding = match result {
            CaptureResult::Cancel => None,
            CaptureResult::Unbind => Some(None),
            CaptureResult::Bind(binding) => Some(Some(binding)),
        };
        if let Some(new_binding) = new_binding {
            let mut controls = self.settings.controls.clone();
            controls.bind(capture.action, capture.slot, new_binding);
            self.set_controls(controls);
        }

        self.binding_capture = None;
        self.update_binding_capture_state();
    }

    /// Opens the console on its character, or feeds it keys while open. Returns whether the event
    /// was for the console: then key and mouse button events trigger no actions.
    fn on_console_input(&mut self, event: &WSIEvent, ctx: &EngineContext) -> bool {
        let key = match event {
            WSIEvent::KeyboardInput {
                input: WSIKeyboardInput::Virtual(key, state, ch),
            } => Some((*key, *state == ElementState::Pressed, *ch)),
            _ => None,
        };

        if !self.console.is_open() {
            let open_requested =
                key.is_some_and(|(_, pressed, ch)| pressed && ch == Some(console::OPEN_CHAR));
            let inventory_open = self
                .ui_reactor
                .borrow()
                .root_state(&ui_root_states::INVENTORY_VISIBLE)
                .is_some_and(|s| *s.value());
            if open_requested && self.is_hud_active() && !inventory_open {
                self.console.open(&console::OPEN_CHAR.to_string());
                return true;
            }
            return false;
        }

        if let Some((key, true, ch)) = key {
            let super_key = ctx.module::<Input>().keyboard().is_super_key_pressed();
            if let KeyResult::Submit(line) = self.console.on_key(key, ch, super_key) {
                console::commands::execute(self, ctx, &line);
            }
        }
        key.is_some() || matches!(event, WSIEvent::MouseInput { .. })
    }

    fn update_console_view(&self) {
        let view = self.console.view(Instant::now());
        let ui_reactor = self.ui_reactor.borrow();
        if let Some(state) = ui_reactor.root_state(&ui_root_states::CONSOLE_OPEN) {
            state.update(view.open);
        }
        if let Some(state) = ui_reactor.root_state(&ui_root_states::CONSOLE) {
            state.update(view);
        }
    }

    fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
        if sorted.is_empty() {
            return 0.0;
        }
        let pos = p.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
        let lo = pos.floor() as usize;
        let hi = pos.ceil() as usize;
        let frac = pos - lo as f64;
        sorted[lo] * (1.0 - frac) + sorted[hi] * frac
    }

    fn record_frametime(&mut self, delta_time: f64) -> FrametimeStats {
        let current_ms = (delta_time * 1000.0).clamp(0.001, 1000.0);
        self.frametime_samples_ms.push_back(current_ms);
        if self.frametime_samples_ms.len() > 300 {
            self.frametime_samples_ms.pop_front();
        }

        let mut sorted: Vec<f64> = self.frametime_samples_ms.iter().copied().collect();
        sorted.sort_by(|a, b| a.total_cmp(b));

        let p50_ms = Self::percentile_sorted(&sorted, 0.50) as f32;
        let p95_ms = Self::percentile_sorted(&sorted, 0.95) as f32;
        let p99_ms = Self::percentile_sorted(&sorted, 0.99) as f32;

        let visible_count = self.frametime_samples_ms.len().min(FRAMETIME_GRAPH_SAMPLES);
        let skip = self.frametime_samples_ms.len() - visible_count;

        let visible_max = self
            .frametime_samples_ms
            .iter()
            .skip(skip)
            .copied()
            .fold(0.0_f64, f64::max) as f32;

        let target_max_ms = (visible_max * 1.15).max(p99_ms * 1.2).clamp(25.0, 200.0);
        if target_max_ms > self.graph_max_ms {
            self.graph_max_ms = target_max_ms;
        } else {
            let decay = (1.0 - (-2.5 * delta_time.min(0.1)).exp()) as f32;
            self.graph_max_ms += (target_max_ms - self.graph_max_ms) * decay;
        }
        let max_ms = self.graph_max_ms.max(25.0);

        let mut packed_samples = [0_u32; FRAMETIME_GRAPH_SAMPLES / 4];
        for (i, &ms) in self.frametime_samples_ms.iter().skip(skip).enumerate() {
            let norm = ((ms as f32) / max_ms).clamp(0.0, 1.0);
            let byte = (norm * 255.0).round() as u32;
            packed_samples[i >> 2] |= byte << ((i & 3) * 8);
        }

        FrametimeStats {
            text: FrametimeTextStats {
                current_ms: current_ms as f32,
                fps: (1000.0 / current_ms) as f32,
                p50_ms,
                p95_ms,
                p99_ms,
                max_ms,
            },
            sample_count: visible_count as u32,
            packed_samples,
        }
    }

    fn calc_player_velocity(
        held: &HeldActions,
        collision_enabled: bool,
        is_sprinting: bool,
        is_crouching: bool,
        in_water: bool,
        orientation: Vec3,
    ) -> Vec3 {
        let mut vel_front_back = 0;
        let mut vel_left_right = 0;
        let mut vel_up_down = 0;

        if held.forward {
            vel_front_back += 1;
        }
        if held.back {
            vel_front_back -= 1;
        }
        if held.left {
            vel_left_right -= 1;
        }
        if held.right {
            vel_left_right += 1;
        }
        if !collision_enabled {
            if held.jump {
                vel_up_down += 1;
            }
            if held.down {
                vel_up_down -= 1;
            }
        }

        let mut horizontal_move: Vec3 = glm::convert(camera::move_xz(
            orientation,
            vel_front_back as f64,
            vel_left_right as f64,
        ));
        let horiz_len = horizontal_move.magnitude();
        if horiz_len > 1e-6 {
            horizontal_move /= horiz_len;
        }

        let vertical_move = Vec3::new(0.0, vel_up_down as f32, 0.0);

        let speed_mult = if !collision_enabled {
            if is_sprinting { FLY_SPRINT_MULTIPLIER } else { 1.0 }
        } else {
            let base_mult = if is_crouching {
                CROUCH_MULTIPLIER
            } else if is_sprinting {
                SPRINT_MULTIPLIER
            } else {
                1.0
            };
            if in_water {
                base_mult * WATER_SPEED_MULTIPLIER
            } else {
                base_mult
            }
        };

        (horizontal_move + vertical_move) * (WALK_VELOCITY * speed_mult) as f32
    }

    fn on_update_game_input(&mut self, delta_time: f64, ctx: &EngineContext) {
        let Some(main_state) = self.game_state.as_ref() else {
            return;
        };

        let dt = delta_time.min(0.05);

        let input = ctx.module::<Input>();
        // Typing in the console moves nothing
        let held = if self.console.is_open() {
            HeldActions::default()
        } else {
            HeldActions::new(&self.settings.controls, &input)
        };

        let mut curr_state = main_state.lock();
        if held.fast_forward_time {
            curr_state.overworld.interface().update_persisted_state(&|state| {
                state.advance_day_time(dt * day_cycle::FAST_FORWARD_DAYS_PER_SECOND);
            });
        }
        let player_state = curr_state.overworld.interface().persisted_state().player_state();

        if player_state.is_dead() {
            self.cursor_rel = Vec2::zeros();
            return;
        }
        let Some(player_position) = player_state.position() else {
            self.cursor_rel = Vec2::zeros();
            return;
        };

        // Handle framerate-independent mouse look
        let rotation = {
            let mut renderer = ctx.module_mut::<MainRenderer>();
            let camera = renderer.active_camera_mut();

            let sensitivity = (Self::BASE_MOUSE_SENSITIVITY * self.settings.mouse_sensitivity) as f32;
            let cursor_offset = self.cursor_rel * sensitivity;

            const MAX_PITCH: f32 = FRAC_PI_2 - 0.001;
            let mut rotation = *camera.rotation();
            rotation.x = (rotation.x + cursor_offset.y).clamp(-MAX_PITCH, MAX_PITCH);
            rotation.y += cursor_offset.x;

            camera.set_rotation(rotation);
            self.cursor_rel = Vec2::zeros();
            *camera.rotation()
        };
        let new_player_orientation: DVec3 = glm::convert(rotation);

        // Check chunk availability and whether player is in liquid
        let (chunk_loaded, in_water) = {
            let mut access = curr_state.overworld.access();
            let (chunk_loaded, body_in_liquid) = match access.get_block(&BlockPos::from_f64(&player_position))
            {
                Some(b) => (true, !b.liquid_state().is_empty()),
                None => (false, false),
            };
            let in_water = if curr_state.player_collision_enabled {
                let feet_in_liquid = access
                    .get_block(&BlockPos::from_f64(
                        &(player_position - DVec3::new(0.0, 0.4, 0.0)),
                    ))
                    .map(|b| !b.liquid_state().is_empty())
                    .unwrap_or(false);
                body_in_liquid || feet_in_liquid
            } else {
                false
            };
            (chunk_loaded, in_water)
        };
        curr_state.in_water = in_water;

        // Crouch & sprint states
        let is_crouching = curr_state.player_collision_enabled && held.down;
        let is_sprinting = if curr_state.player_collision_enabled {
            held.sprint && held.forward && !is_crouching && !in_water
        } else {
            held.sprint
        };
        curr_state.is_crouching = is_crouching;
        curr_state.is_sprinting = is_sprinting;

        // Update coyote time & hold-to-jump buffer
        if curr_state.is_grounded && curr_state.player_collision_enabled && !in_water {
            curr_state.coyote_timer = COYOTE_TIME;
        } else {
            curr_state.coyote_timer = (curr_state.coyote_timer - dt).max(0.0);
        }
        if held.jump && curr_state.is_grounded && curr_state.player_collision_enabled && !in_water {
            curr_state.jump_buffer_timer = JUMP_BUFFER_TIME;
        }

        // Framerate-independent exponential damping for horizontal/fly velocity
        let target_vel = Self::calc_player_velocity(
            &held,
            curr_state.player_collision_enabled,
            is_sprinting,
            is_crouching,
            in_water,
            rotation,
        );
        if curr_state.player_collision_enabled {
            curr_state.walk_velocity.y = 0.0;
        }

        let accel_rate = if !curr_state.player_collision_enabled {
            if target_vel.magnitude_squared() > 0.001 {
                16.0
            } else {
                14.0
            }
        } else if in_water {
            7.0
        } else if curr_state.is_grounded {
            if target_vel.xz().magnitude_squared() > 0.001 {
                18.0
            } else {
                22.0
            }
        } else {
            6.5
        };

        let vel_factor = (1.0 - (-accel_rate * dt).exp()) as f32;
        let prev_walk_vel = curr_state.walk_velocity;
        curr_state.walk_velocity = prev_walk_vel + (target_vel - prev_walk_vel) * vel_factor;
        if target_vel == Vec3::zeros() && curr_state.walk_velocity.magnitude_squared() < 1e-6 {
            curr_state.walk_velocity = Vec3::zeros();
        }
        let walk_vel = curr_state.walk_velocity;

        // Vertical physics integration (gravity, jump impulse, water buoyancy)
        let mut new_player_velocity = player_state.velocity();
        let mut motion_delta: DVec3;

        if curr_state.player_collision_enabled {
            if chunk_loaded {
                if in_water {
                    curr_state.fall_time = 0.0;
                    curr_state.coyote_timer = 0.0;
                    curr_state.jump_buffer_timer = 0.0;

                    if held.jump {
                        let swim_factor = (1.0 - (-8.0 * dt).exp()) as f32;
                        new_player_velocity.y += (WATER_SWIM_UP_VEL - new_player_velocity.y) * swim_factor;
                    } else {
                        new_player_velocity.y =
                            (new_player_velocity.y + WATER_GRAVITY * dt as f32).max(WATER_TERMINAL_VEL);
                    }
                } else {
                    let g_force = calc_force(MainApp::PLAYER_MASS, Vec3::new(0.0, -G_ACCEL as f32, 0.0));
                    new_player_velocity += calc_acceleration(g_force, MainApp::PLAYER_MASS) * dt as f32;

                    if curr_state.jump_buffer_timer > 0.0 && curr_state.coyote_timer > 0.0 {
                        new_player_velocity.y = JUMP_VELOCITY;
                        curr_state.coyote_timer = 0.0;
                        curr_state.jump_buffer_timer = 0.0;
                        curr_state.is_grounded = false;
                        curr_state.fall_time = 0.0;
                    }
                }
            } else {
                new_player_velocity = Vec3::zeros();
            }

            curr_state.jump_buffer_timer = (curr_state.jump_buffer_timer - dt).max(0.0);
            motion_delta = glm::convert::<_, DVec3>(new_player_velocity + walk_vel) * dt;
        } else {
            new_player_velocity = Vec3::zeros();
            curr_state.is_grounded = false;
            curr_state.fall_time = 0.0;
            curr_state.coyote_timer = 0.0;
            curr_state.jump_buffer_timer = 0.0;
            motion_delta = glm::convert::<_, DVec3>(walk_vel) * dt;
        }

        let mut new_player_pos = player_position;
        let mut health_decrease = 0.0;

        if curr_state.player_collision_enabled {
            let prev_pos = player_position;
            let was_grounded = curr_state.is_grounded;

            // Ledge edge protection when grounded and crouching
            if was_grounded && is_crouching && !in_water {
                if has_ground_support(&curr_state.overworld, prev_pos, &curr_state.player_aabb) {
                    if motion_delta.x != 0.0
                        && !has_ground_support(
                            &curr_state.overworld,
                            prev_pos + DVec3::new(motion_delta.x, 0.0, 0.0),
                            &curr_state.player_aabb,
                        )
                    {
                        motion_delta.x = 0.0;
                        curr_state.walk_velocity.x = 0.0;
                    }
                    if motion_delta.z != 0.0
                        && !has_ground_support(
                            &curr_state.overworld,
                            prev_pos + DVec3::new(0.0, 0.0, motion_delta.z),
                            &curr_state.player_aabb,
                        )
                    {
                        motion_delta.z = 0.0;
                        curr_state.walk_velocity.z = 0.0;
                    }
                    if motion_delta.x != 0.0
                        && motion_delta.z != 0.0
                        && !has_ground_support(
                            &curr_state.overworld,
                            prev_pos + DVec3::new(motion_delta.x, 0.0, motion_delta.z),
                            &curr_state.player_aabb,
                        )
                    {
                        motion_delta.x = 0.0;
                        motion_delta.z = 0.0;
                        curr_state.walk_velocity.x = 0.0;
                        curr_state.walk_velocity.z = 0.0;
                    }
                }
            }

            let new_pos = if was_grounded {
                let (new_pos, step) =
                    curr_state
                        .overworld
                        .walk(prev_pos, motion_delta, &curr_state.player_aabb);
                curr_state.step_offset = (curr_state.step_offset - step).max(-MAX_STEP_LAG);
                new_pos
            } else {
                curr_state
                    .overworld
                    .try_resolve_collisions(prev_pos, motion_delta, &curr_state.player_aabb)
            };

            let expected_y = prev_pos.y + motion_delta.y;
            let hit_ground = motion_delta.y < 0.0
                && (new_pos.y > expected_y + MOTION_EPSILON
                    || new_pos.y.abs_diff_eq(&prev_pos.y, MOTION_EPSILON));
            let hit_ceiling = motion_delta.y > 0.0
                && (new_pos.y < expected_y - MOTION_EPSILON
                    || new_pos.y.abs_diff_eq(&prev_pos.y, MOTION_EPSILON));

            if hit_ground {
                if !in_water && new_player_velocity.y < -Self::MAX_SAFE_PLAYER_VELOCITY {
                    health_decrease = ((new_player_velocity.y.abs() - Self::MAX_SAFE_PLAYER_VELOCITY)
                        / (Self::FATAL_PLAYER_VELOCITY - Self::MAX_SAFE_PLAYER_VELOCITY))
                        as f64;
                }

                if !was_grounded && curr_state.fall_time > 0.15 && !in_water {
                    let impact_speed = (-new_player_velocity.y).max(0.0) as f64;
                    let dip = -(impact_speed * 0.012).min(0.14);
                    curr_state.landing_dip_offset = curr_state.landing_dip_offset.min(dip);
                }

                new_player_velocity.y = 0.0;
                curr_state.fall_time = 0.0;
                curr_state.is_grounded = true;
            } else if hit_ceiling {
                new_player_velocity.y = 0.0;
                curr_state.is_grounded = false;
                if !in_water {
                    curr_state.fall_time += dt;
                }
            } else {
                curr_state.is_grounded = false;
                if !in_water {
                    curr_state.fall_time += dt;
                }
            }

            new_player_pos = new_pos;
        } else {
            new_player_pos += motion_delta;
        }

        // Smooth crouch eye height & landing dip recovery
        let target_crouch_offset = if is_crouching { -CROUCH_EYE_DROP } else { 0.0 };
        let crouch_factor = 1.0 - (-14.0 * dt).exp();
        curr_state.crouch_offset += (target_crouch_offset - curr_state.crouch_offset) * crouch_factor;

        let dip_recover = 1.0 - (-14.0 * dt).exp();
        curr_state.landing_dip_offset += (0.0 - curr_state.landing_dip_offset) * dip_recover;
        if curr_state.landing_dip_offset.abs() < 1e-4 {
            curr_state.landing_dip_offset = 0.0;
        }

        curr_state.step_offset *= (-STEP_SMOOTHING * dt).exp();
        if curr_state.step_offset.abs() < 1e-4 {
            curr_state.step_offset = 0.0;
        }

        // Head bobbing (only on ground, walking, not crouching/water/noclip, when enabled)
        let horiz_speed = curr_state.walk_velocity.xz().magnitude() as f64;
        let should_bob = self.settings.head_bobbing_enabled
            && curr_state.player_collision_enabled
            && curr_state.is_grounded
            && !is_crouching
            && !in_water
            && horiz_speed >= 0.4;

        let target_bobbing = if should_bob {
            let speed_scale = (horiz_speed / WALK_VELOCITY).clamp(0.0, 1.5);
            curr_state.walk_time += dt * speed_scale;
            let raw_bob = calc_bobbing_displacement(curr_state.walk_time, WALK_VELOCITY, rotation);
            glm::convert::<_, Vec3>(raw_bob) * speed_scale as f32
        } else {
            curr_state.walk_time = 0.0;
            Vec3::zeros()
        };
        let bob_factor = (1.0 - (-12.0 * dt).exp()) as f32;
        let prev_bobbing = curr_state.bobbing_offset;
        curr_state.bobbing_offset = prev_bobbing + (target_bobbing - prev_bobbing) * bob_factor;
        if !should_bob && curr_state.bobbing_offset.magnitude_squared() < 1e-8 {
            curr_state.bobbing_offset = Vec3::zeros();
        }

        let eye_offset = PLAYER_CAMERA_OFFSET
            + DVec3::new(
                0.0,
                curr_state.crouch_offset + curr_state.landing_dip_offset + curr_state.step_offset,
                0.0,
            );
        let bobbing_offset: DVec3 = glm::convert(curr_state.bobbing_offset);

        // Apply camera position & look-at raycast (5.0 block reach)
        {
            let mut renderer = ctx.module_mut::<MainRenderer>();
            let camera = renderer.active_camera_mut();
            camera.set_position(new_player_pos + eye_offset + bobbing_offset);

            let cam_pos = camera.position();
            let cam_dir = camera.direction();

            let mut access = curr_state.overworld.access();
            curr_state.look_at_block = access.get_block_at_ray(cam_pos, &glm::convert(cam_dir), 5.0);
        }

        // Handle inside-block vision filters & smooth FOV (sprint + underwater)
        {
            let registry = self.main_registry.registry();
            let reactor = self.ui_reactor();
            let vision_obstructed_state = reactor.root_state(&ui_root_states::VISION_OBSTRUCTED).unwrap();
            let mut access = curr_state.overworld.access();

            let block_pos = BlockPos::from_f64(&(new_player_pos + eye_offset));
            if let Some(data) = access.get_block(&block_pos) {
                let block = registry.get_block(data.block_id()).unwrap();

                vision_obstructed_state
                    .update(!block.transparent() && registry.get_block_model(block.model_id()).is_some());
            }

            let liquid_depth = depth_in_liquid(&mut access, new_player_pos + eye_offset);
            let inside_liquid = liquid_depth.is_some();
            self.post_distortions_enabled
                .store(inside_liquid, Ordering::Relaxed);

            let target_fov = if inside_liquid {
                self.settings.fov_y * 0.82
            } else if is_sprinting && curr_state.walk_velocity.magnitude() > 1.0 {
                self.settings.fov_y + 8.0_f32.to_radians()
            } else {
                self.settings.fov_y
            };
            let fov_factor = (1.0 - (-10.0 * dt).exp()) as f32;
            curr_state.current_fov_y += (target_fov - curr_state.current_fov_y) * fov_factor;

            let mut renderer = ctx.module_mut::<MainRenderer>();
            renderer.set_camera_liquid_depth(liquid_depth);
            let camera = renderer.active_camera_mut();
            camera.set_fovy(curr_state.current_fov_y);
        }

        curr_state.do_set_block = self.cursor_grab && held.place_block;
        curr_state.do_remove_block = self.cursor_grab && held.break_block;

        curr_state.overworld.interface().update_persisted_state(&|state| {
            state.update_player_state(|p_state| {
                p_state.set_position(new_player_pos);
                p_state.set_orientation(new_player_orientation);
                p_state.set_velocity(new_player_velocity);

                p_state.set_health((p_state.health() - health_decrease).max(0.0));
                // TODO: death screen
            });
        });
    }
}

impl EngineModule for MainApp {
    fn on_start(&mut self, _ctx: &EngineContext) {}

    fn on_update(&mut self, delta_time: f64, ctx: &EngineContext) {
        self.update_binding_capture();

        {
            let ui_reactor = self.ui_reactor.clone();
            ctx.dispatch_callback(move |ctx, _| {
                ui_reactor.borrow_mut().on_update(*ctx, delta_time);
            });
        }

        self.update_console_view();

        // Wait for the UI root states, otherwise the menu state set by loading is lost.
        let ui_ready = self
            .ui_reactor()
            .root_state(&ui_root_states::MENU_VISIBLE)
            .is_some();
        if ui_ready && let Some(world_name) = self.dev_config.autoload_world.take() {
            if self.get_world_name_list().contains(&world_name) {
                ctx.dispatch_callback(move |ctx, _| ui::actions::load_overworld(ctx, &world_name));
            } else {
                common::log::warn!("autoload_world: there is no world \"{world_name}\"");
            }
        }

        if self.is_in_game() {
            if let Some(path) = &self.dev_config.commands_file {
                self.commands_file.poll(path, delta_time);
            }
            console::commands::update_pending(self, ctx);
            while self.pending_command.is_none()
                && let Some(line) = self.commands_file.next_line()
            {
                console::commands::execute(self, ctx, &line);
            }
        } else {
            self.pending_command = None;
            self.commands_file.clear();
        }

        let frametime_stats = self.record_frametime(delta_time);
        if let Some(log) = &mut self.frame_timings_log {
            log.add(delta_time, &ctx.module::<MainRenderer>().last_timings());
        }
        let now = Instant::now();
        let should_update_debug_text =
            now.duration_since(self.last_debug_text_update) >= Duration::from_millis(100);
        let debug_visible = {
            let reactor = self.ui_reactor();
            let visible = reactor
                .root_state(&ui_root_states::DEBUG_INFO_VISIBLE)
                .map(|s| *s.value())
                .unwrap_or(false);
            if visible {
                if should_update_debug_text {
                    if let Some(ft_text) = reactor.root_state(&ui_root_states::FRAMETIME_TEXT_STATS) {
                        ft_text.update(frametime_stats.text);
                    }
                }
                if let Some(ft_state) = reactor.root_state(&ui_root_states::FRAMETIME_STATS) {
                    ft_state.update(frametime_stats);
                }
            }
            visible
        };

        if let Some(curr_state) = self.game_state.as_ref().map(|v| v.lock()) {
            let reactor = self.ui_reactor();
            let player_state = curr_state.overworld.interface().persisted_state().player_state();

            // Update HUD only on meaningful quantized changes (avoids 50Hz UI layout rebuilds from 1e-5 satiety drift)
            {
                let player_health_state = reactor.root_state(&ui_root_states::PLAYER_HEALTH).unwrap();
                let player_satiety_state = reactor.root_state(&ui_root_states::PLAYER_SATIETY).unwrap();

                let q_health = if player_state.health() <= 0.0 {
                    0.0
                } else {
                    (player_state.health() * 200.0).round() / 200.0
                };
                let q_satiety = (player_state.satiety() * 200.0).round() / 200.0;

                player_health_state.update(q_health);
                player_satiety_state.update(q_satiety);
            }

            // Update F3 debug text at 10 Hz while visible (GPU frametime graph still updates every frame)
            if debug_visible && should_update_debug_text {
                let app_time = ctx.module_last_update_time::<MainApp>();
                let input_time = ctx.module_last_update_time::<Input>();
                let ui_inter_manager_time = ctx.module_last_update_time::<UIInteractionManager>();
                let ui_renderer_time = ctx.module_last_update_time::<UIRenderer>();
                let main_renderer_time = ctx.module_last_update_time::<MainRenderer>();
                let scene_time = ctx.module_last_update_time::<Scene>();

                let (renderer_timings, render_size, surface_size, scale_factor) = {
                    let r = ctx.module::<MainRenderer>();
                    (
                        r.last_timings(),
                        r.render_size(),
                        r.surface_size(),
                        r.scale_factor(),
                    )
                };
                let res_line = format!(
                    "Render: {}x{} (surf {}x{}, scale {:.2}x)",
                    render_size.x, render_size.y, surface_size.x, surface_size.y, scale_factor
                );

                let pos_line = if let Some(p) = player_state.position() {
                    format!("Pos: {:.2} {:.2} {:.2}", p.x, p.y, p.z)
                } else {
                    "Pos: none".to_string()
                };

                let total_vel = player_state.velocity() + curr_state.walk_velocity;
                let mut state_flags = Vec::new();
                if !curr_state.player_collision_enabled {
                    state_flags.push("NOCLIP");
                } else if curr_state.is_grounded {
                    state_flags.push("GROUND");
                } else {
                    state_flags.push("AIR");
                }
                if curr_state.is_sprinting {
                    state_flags.push("SPRINT");
                }
                if curr_state.is_crouching {
                    state_flags.push("CROUCH");
                }
                if curr_state.in_water {
                    state_flags.push("WATER");
                }
                let vel_line = format!(
                    "Vel: {:.2} {:.2} {:.2} | State: {}",
                    total_vel.x,
                    total_vel.y,
                    total_vel.z,
                    state_flags.join(" ")
                );

                let look_at_line = if let Some((pos, facing)) = curr_state.look_at_block {
                    format!("LookAt: ({}, {}, {}) [{:?}]", pos.0.x, pos.0.y, pos.0.z, facing)
                } else {
                    "LookAt: none".to_string()
                };

                let selected_name = if curr_state.set_water {
                    "Water"
                } else if curr_state.curr_block.block_id == self.main_registry.block_glow.block_id {
                    "Glow"
                } else {
                    "Block"
                };
                let selected_line = format!("Selected: {selected_name}");
                let day_time = curr_state.overworld.interface().persisted_state().day_time;
                let time_line = format!("Time: {}", day_cycle::clock_time(day_time));
                let weather = curr_state.overworld.interface().persisted_state().weather;
                let levels = weather.levels();
                let local = self.weather_effects.local_precipitation();
                let weather_line = format!(
                    "Weather: {} (clouds {:.2}, rain {:.2}, snow {:.2}, storm {:.2})",
                    weather.kind().name(),
                    levels.clouds,
                    local.rain,
                    local.snow,
                    levels.storm
                );

                let debug_info_state = reactor.root_state(&ui_root_states::DEBUG_INFO).unwrap();
                debug_info_state.update(vec![
                    res_line,
                    pos_line,
                    vel_line,
                    look_at_line,
                    selected_line,
                    time_line,
                    weather_line,
                    format!("MainApp: {:.1} ms", app_time * 1000.0),
                    format!("Input: {:.1} ms", input_time * 1000.0),
                    format!("UIInteractionManager: {:.1} ms", ui_inter_manager_time * 1000.0),
                    format!("UIRenderer: {:.1} ms", ui_renderer_time * 1000.0),
                    format!(
                        "MainRenderer: {:.1} ms: {}",
                        main_renderer_time * 1000.0,
                        renderer_timings
                    ),
                    format!("Scene: {:.1} ms", scene_time * 1000.0),
                ]);
            }
        };

        if debug_visible && should_update_debug_text {
            self.last_debug_text_update = now;
        }

        // The sun follows the time of day of the world, the sky its weather
        if let Some(state) = &self.game_state {
            let (overworld, persisted) = {
                let state = state.lock();
                (
                    Arc::clone(&state.overworld),
                    state.overworld.interface().persisted_state(),
                )
            };
            let sky_weather = persisted.player_state().position().map(|position| {
                self.weather_effects.update(
                    delta_time,
                    persisted.weather.levels(),
                    position,
                    &overworld,
                    &self.default_queue,
                )
            });
            let (fog_start, fog_end) = fog_range_for_render_distance(self.settings.render_distance);

            let mut renderer = ctx.module_mut::<MainRenderer>();
            let to_sun = day_cycle::sun_direction(persisted.day_time);
            renderer.set_sun_direction(to_sun, day_cycle::sun_path_axis());
            // Elsewhere, `post_god_rays.frag` draws nothing
            let sun_in_front = renderer.active_camera().direction().dot(&to_sun) > 0.0;
            self.god_rays_enabled
                .store(sun_in_front && to_sun.y > -0.02, Ordering::Relaxed);
            renderer.set_weather(sky_weather.unwrap_or_default());
            renderer.set_fog_distance(fog_start, fog_end);
        } else {
            ctx.module_mut::<MainRenderer>().set_weather(Default::default());
        }

        if self.is_menu_visible().unwrap_or(true) {
            return;
        }

        self.on_update_game_input(delta_time, ctx);

        let Some(main_state) = self.game_state.as_ref() else {
            return;
        };

        let overworld_renderer = Arc::clone(main_state.lock().overworld_renderer.as_ref().unwrap());
        if let Some(mut or) = overworld_renderer.try_lock() {
            or.update_scene(
                &mut ctx.module_mut::<Scene>(),
                &ctx.module::<MainRenderer>(),
                delta_time as f32,
            );
        }

        let outline_target = self.look_at_block_bounds();
        if let Some(outline) = &mut self.block_outline {
            outline.update(&mut ctx.module_mut::<Scene>(), outline_target);
        }
    }

    fn on_wsi_event(&mut self, main_window: &Window, event: &WSIEvent, ctx: &EngineContext) {
        let input = Binding::from_event(event);

        if let Some(capture) = &mut self.binding_capture {
            // Applied in `on_update`, after the UI has seen this event with the capture overlay on top
            if let Some((binding, pressed)) = input {
                capture.on_input(binding, pressed);
            }
        } else if self.on_console_input(event, ctx) {
            // Keys and buttons trigger no actions while the console is open
        } else if let Some((binding, pressed)) = input {
            if binding == Binding::Key(CAPTURE_CANCEL_KEY) {
                if pressed {
                    self.on_escape();
                }
            } else {
                let actions: Vec<Action> = self.settings.controls.actions_for(binding).collect();
                for action in actions {
                    self.on_action(action, pressed, main_window, ctx);
                }
            }
        }

        if self.is_cursor_grabbed() && self.game_state.is_some() {
            self.on_game_wsi_event(main_window, event);
        }

        if let WSIEvent::Resized(_) = event {
            // The engine sends a resize after every fullscreen transition
            let fullscreen = main_window.fullscreen().is_some();
            if let Some(state) = self.ui_reactor.borrow().root_state(&ui_root_states::FULLSCREEN) {
                if *state.value() != fullscreen {
                    state.update(fullscreen);
                }
            }
        }
    }

    fn on_stop(&mut self, ctx: &EngineContext) {
        if self.is_in_game() {
            self.exit_overworld(ctx);
        }
    }
}

#[derive(Clone)]
struct GameProcessState {
    last_tick_start: Instant,
    tick_count: u64,
    overworld: Arc<Overworld>,
    overworld_orchestrator: Option<Arc<Mutex<OverworldOrchestrator>>>,
    overworld_renderer: Option<Arc<Mutex<OverworldRenderer>>>,
    res_map: Arc<DefaultResourceMapping>,

    player_aabb: AABB,
    fall_time: f64,
    walk_time: f64,
    walk_velocity: Vec3,
    bobbing_offset: Vec3,
    is_grounded: bool,
    is_sprinting: bool,
    is_crouching: bool,
    in_water: bool,
    coyote_timer: f64,
    jump_buffer_timer: f64,
    crouch_offset: f64,
    landing_dip_offset: f64,
    /// How far the eyes are still below the player after a step up; evens out the jump in height.
    step_offset: f64,
    current_fov_y: f32,
    look_at_block: Option<(BlockPos, Facing)>,
    curr_block: AnyBlockState,
    set_water: bool,

    change_stream_pos: bool,
    player_collision_enabled: bool,
    /// Multiplies how fast the time of day passes.
    time_speed: f64,
    block_set_cooldown: f64,
    do_set_block: bool,
    do_remove_block: bool,
    pending_set_block: bool,
    pending_remove_block: bool,
}

fn on_tick(main_state: Arc<Mutex<GameProcessState>>, overworld_renderer: Arc<Mutex<OverworldRenderer>>) {
    let curr_state = main_state.lock().clone();
    let player_state = curr_state.overworld.interface().persisted_state().player_state();

    let curr_tick = curr_state.tick_count;
    let mut new_actions = OverworldActionsStorage::new();

    player_on_update(&main_state, &mut new_actions);

    let update_res = base::on_tick(
        curr_tick,
        curr_state.overworld.main_registry().registry(),
        &mut curr_state.overworld_orchestrator.as_ref().unwrap().lock(),
        &new_actions,
    );

    let mut overworld_renderer = overworld_renderer.lock();
    if let Some(player_pos) = player_state.position() {
        overworld_renderer.update(player_pos, &update_res);
    }

    main_state.lock().tick_count += 1;

    // Update persisted params
    {
        let (tick_count, time_speed) = {
            let state = main_state.lock();
            (state.tick_count, state.time_speed)
        };
        curr_state.overworld.interface().update_persisted_state(&|state| {
            state.tick_count = tick_count;
            state.advance_day_time(time_speed / DAY_LENGTH_TICKS as f64);
            state.tick_weather();
        });
    }
}

fn player_on_update(main_state: &Arc<Mutex<GameProcessState>>, new_actions: &mut OverworldActionsStorage) {
    let start_t = Instant::now();
    let curr_state = main_state.lock().clone();
    let player_state = curr_state.overworld.interface().persisted_state().player_state();
    let Some(player_pos) = player_state.position() else {
        return;
    };
    let registry = curr_state.overworld.main_registry();
    let delta_time = (start_t - curr_state.last_tick_start).as_secs_f64().min(0.1);

    let overworld = Arc::clone(&curr_state.overworld);
    let mut consumed_set = false;
    let mut consumed_remove = false;
    let mut did_block_action = false;

    // Set/remove block on mouse button click or buffered quick tap
    if curr_state.block_set_cooldown == 0.0 {
        let wants_set = curr_state.pending_set_block || curr_state.do_set_block;
        let wants_remove = curr_state.pending_remove_block || curr_state.do_remove_block;

        if wants_set {
            consumed_set = true;
            if let Some((pos, facing)) = curr_state.look_at_block {
                let dir: I64Vec3 = glm::convert(*facing.direction());
                let set_pos = pos.offset(&dir);

                let new_block_global_aabb = AABB::block().translate(&glm::convert(set_pos.0));
                let player_global_aabb = curr_state.player_aabb.translate(&player_pos);

                if curr_state.set_water {
                    overworld
                        .access()
                        .set_liquid_state(&set_pos, LiquidState::source(registry.liquid_water));
                } else if !player_global_aabb.collides_with(&new_block_global_aabb) {
                    overworld.access().update_block(&set_pos, |data| {
                        data.set(curr_state.curr_block.clone());

                        if curr_state.curr_block.block_id == registry.block_glow.block_id {
                            *data.light_source_type_mut() = LightType::Regular;
                            *data.raw_light_source_mut() = LightLevel::from_intensity(10);
                        } else {
                            *data.raw_light_source_mut() = LightLevel::ZERO;
                        }
                    });
                }

                check_block(registry.registry(), &mut overworld.access(), &set_pos);

                did_block_action = true;
            }
        } else if wants_remove {
            consumed_remove = true;
            if let Some(inter) = curr_state.look_at_block {
                overworld.access().update_block(&inter.0, |data| {
                    data.set(registry.block_empty);
                    *data.raw_light_source_mut() = LightLevel::ZERO;
                });
                check_block(registry.registry(), &mut overworld.access(), &inter.0);

                let mut access = overworld.access().into_read_only();
                let data = access.get_block(&inter.0).unwrap();

                base::on_light_tick(
                    &inter.0,
                    data,
                    registry.registry(),
                    &mut overworld.access().into_read_only(),
                    new_actions.builder(),
                );
                base::on_sky_light_tick(
                    &inter.0,
                    data,
                    registry.registry(),
                    &mut overworld.access().into_read_only(),
                    new_actions.builder(),
                );

                did_block_action = true;
            }
        }
    }

    if curr_state.change_stream_pos {
        curr_state
            .overworld_orchestrator
            .as_ref()
            .unwrap()
            .lock()
            .set_stream_pos(player_pos);
    }

    {
        let mut new_state = main_state.lock();
        new_state.last_tick_start = start_t;
        if consumed_set {
            new_state.pending_set_block = false;
        }
        if consumed_remove {
            new_state.pending_remove_block = false;
        }
        if did_block_action {
            if new_state.do_set_block || new_state.do_remove_block {
                new_state.block_set_cooldown = 0.15;
            } else {
                new_state.block_set_cooldown = 0.0;
            }
        } else {
            new_state.block_set_cooldown = (new_state.block_set_cooldown - delta_time).max(0.0);
        }
    }

    curr_state.overworld.interface().update_persisted_state(&|state| {
        state.update_player_state(|p_state| {
            p_state.set_satiety(
                (p_state.satiety() - MainApp::SATIETY_IDLE_DECREASE_SPEED * delta_time).max(0.0),
            );

            if p_state.health() > 0.0 && p_state.health() < MainApp::HEALTH_REGEN_THRESHOLD {
                let regen = p_state.satiety() * MainApp::HEALTH_MAX_REGEN_SPEED * delta_time;
                p_state.set_health((p_state.health() + regen).min(MainApp::HEALTH_REGEN_THRESHOLD));
            }
        });
    });
}
