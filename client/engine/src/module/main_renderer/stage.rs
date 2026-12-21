use crate::module::main_renderer::camera::{OrthoCamera, PerspectiveCamera};
use crate::module::main_renderer::draw_list::DrawList;
use crate::module::main_renderer::gpu_types::FrameInfo;
use crate::module::main_renderer::material_pipeline::{MaterialPipelineSet, PipelineKindId};
use crate::module::main_renderer::resource_manager::ResourceManagementScope;
use crate::module::main_renderer::resources::MaterialPipelineParams;
use common::glm::Vec3;
use entity_data::EntityId;
use std::sync::Arc;
use vk_wrapper::{
    CmdList, DescriptorPool, DescriptorSet, DeviceBuffer, HostBuffer, Swapchain, SwapchainImage,
};

pub mod compose;
pub mod depth;
pub mod g_buffer;
pub mod post_process;
pub mod shadow;
pub mod temporal;

/// Where a frame that is captured leaves its pixels.
pub(crate) struct CaptureTarget {
    /// Receives the image the swapchain shows, as RGBA half floats.
    pub buffer: HostBuffer<u8>,
    /// Leaves the UI out of the frame.
    pub hide_ui: bool,
}

/// Everything the stages read while a frame is prepared and recorded.
pub(crate) struct FrameView<'a> {
    pub ordered_entities: &'a [EntityId],
    pub draw_list: &'a DrawList<'a>,
    pub active_camera: &'a PerspectiveCamera,
    pub overlay_camera: &'a OrthoCamera,
    pub relative_camera_pos: Vec3,
    pub per_frame_pool: &'a DescriptorPool,
    /// The current slot's per-frame set.
    pub per_frame_set: DescriptorSet,
    /// Slot of the frame being recorded, for state the CPU keeps per frame in flight.
    pub frame_slot: usize,
    /// Monotonic frame index (for ping-pong temporal buffers).
    pub temporal_frame: u32,
    pub per_frame_ub: &'a DeviceBuffer,
    /// Size of the scene images.
    pub render_size: (u32, u32),
    /// Size of the swapchain images; the UI overlay and the final output use it.
    pub surface_size: (u32, u32),
    pub swapchain: &'a Arc<Swapchain>,
    pub sw_image: &'a SwapchainImage,
    /// Set for a frame that is captured.
    pub capture: Option<&'a CaptureTarget>,
}

impl FrameView<'_> {
    /// Dynamic offset of a frame info in `per_frame_ub`.
    pub fn frame_info_offset(&self, slot: FrameInfoSlot) -> u32 {
        (slot.0 * self.per_frame_ub.element_size() as usize) as u32
    }
}

/// Index of a [FrameInfo] in the per-frame uniform buffer.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct FrameInfoSlot(usize);

impl FrameInfoSlot {
    /// The main camera's frame info; shaders that bind the buffer without an offset read it.
    pub const MAIN: Self = Self(0);
}

/// Hands out pipeline kinds and frame infos to the stages while they are created.
pub(crate) struct StageRegistry {
    n_pipeline_kinds: u32,
    n_frame_infos: usize,
}

impl StageRegistry {
    pub fn new() -> Self {
        Self {
            n_pipeline_kinds: 0,
            n_frame_infos: 1,
        }
    }

    pub fn pipeline_kind(&mut self) -> PipelineKindId {
        self.n_pipeline_kinds += 1;
        PipelineKindId::new(self.n_pipeline_kinds - 1)
    }

    /// A frame info besides [FrameInfoSlot::MAIN]; the owning stage fills it in
    /// [RenderStage::update_frame_infos].
    pub fn frame_info(&mut self) -> FrameInfoSlot {
        self.n_frame_infos += 1;
        FrameInfoSlot(self.n_frame_infos - 1)
    }

    pub fn n_frame_infos(&self) -> usize {
        self.n_frame_infos
    }
}

impl std::ops::Index<FrameInfoSlot> for [FrameInfo] {
    type Output = FrameInfo;

    fn index(&self, slot: FrameInfoSlot) -> &FrameInfo {
        &self[slot.0]
    }
}

impl std::ops::IndexMut<FrameInfoSlot> for [FrameInfo] {
    fn index_mut(&mut self, slot: FrameInfoSlot) -> &mut FrameInfo {
        &mut self[slot.0]
    }
}

pub(crate) trait RenderStage: Send + Sync + 'static {
    fn name(&self) -> &'static str;

    fn register_pipeline_kind(
        &self,
        _params: MaterialPipelineParams,
        _material_pipeline_set: &mut MaterialPipelineSet,
    ) {
    }
    /// Fills the frame infos this stage got from the [StageRegistry]. They start as a copy of the main one.
    fn update_frame_infos(&self, _infos: &mut [FrameInfo], _view: &FrameView) {}

    /// Runs for all stages before any of them records. Binds resources to the per-frame set here:
    /// updating the set invalidates the command buffers recorded with it before.
    fn prepare(&mut self, _resources: &ResourceManagementScope, _view: &FrameView) {}

    /// Records the stage's commands into `cl`, which the stage manager begins and ends.
    /// The stage runs on the GPU after the previous stage has finished.
    fn run(&mut self, cl: &mut CmdList, resources: &ResourceManagementScope, view: &FrameView);
}
