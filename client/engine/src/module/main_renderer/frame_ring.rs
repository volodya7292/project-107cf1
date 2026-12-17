use crate::ecs::component::render_config::GPUResource;
use crate::module::main_renderer::constants::MAX_FRAMES_IN_FLIGHT;
use crate::module::main_renderer::material_pipeline::MaterialPipelineSet;
use crate::module::main_renderer::vertex_mesh::RawVertexMesh;
use common::parking_lot::Mutex;
use index_pool::IndexPool;
use smallvec::SmallVec;
use std::any::Any;
use std::sync::Arc;
use vk_wrapper::{DescriptorSet, Device, PipelineStageFlags, Semaphore, SignalSemaphore, WaitSemaphore};

/// A GPU object that a frame in flight may still use. Released when that frame has finished.
pub(crate) enum DeferredRelease {
    Mesh(Arc<RawVertexMesh>),
    Resource(GPUResource),
    /// Per-object set of a material pipeline.
    DescriptorSet {
        mat_pipeline: u32,
        set: DescriptorSet,
    },
    UniformIndex(usize),
    /// A replaced or unused resource manager value.
    Any(Box<dyn Any + Send + Sync>),
}

/// Pools that released objects are returned to.
pub(crate) struct ReleaseTargets<'a> {
    pub material_pipelines: &'a mut [MaterialPipelineSet],
    pub uniform_buffer_offsets: &'a mut IndexPool,
}

impl DeferredRelease {
    fn release(self, targets: &mut ReleaseTargets) {
        match self {
            Self::DescriptorSet { mat_pipeline, set } => {
                targets.material_pipelines[mat_pipeline as usize]
                    .per_object_desc_pool
                    .free(set);
            }
            Self::UniformIndex(idx) => {
                let _ = targets.uniform_buffer_offsets.return_id(idx);
            }
            Self::Mesh(mesh) => drop(mesh),
            Self::Resource(res) => drop(res),
            Self::Any(value) => drop(value),
        }
    }
}

/// Objects retired while recording the frames of one slot.
#[derive(Default)]
pub(crate) struct ReleaseQueue(Mutex<Vec<DeferredRelease>>);

impl ReleaseQueue {
    pub fn push(&self, item: DeferredRelease) {
        self.0.lock().push(item);
    }

    pub fn extend(&self, items: impl IntoIterator<Item = DeferredRelease>) {
        self.0.lock().extend(items);
    }

    fn release(&mut self, targets: &mut ReleaseTargets) {
        for item in self.0.get_mut().drain(..) {
            item.release(targets);
        }
    }
}

/// Proof that the GPU has finished the previous frame of `slot`, so its per-slot state may be reused.
/// Lives from [FrameRing::begin_frame] until [FrameRing::end_frame] or [FrameRing::cancel_frame].
#[must_use]
pub(crate) struct FrameToken {
    slot: usize,
    number: u64,
}

impl FrameToken {
    pub fn slot(&self) -> usize {
        self.slot
    }
}

/// Frames-in-flight state: frame timeline, frame numbers and per-slot deferred releases.
pub(crate) struct FrameRing {
    /// Signalled with the frame number when the GPU finishes a frame.
    timeline: Arc<Semaphore>,
    /// Number of the last submitted frame; the first frame is 1.
    number: u64,
    recording: bool,
    retired: [ReleaseQueue; MAX_FRAMES_IN_FLIGHT],
    /// GPU work that the render of the current frame must wait for.
    render_waits: SmallVec<[WaitSemaphore; 4]>,
}

impl FrameRing {
    pub fn new(device: &Arc<Device>) -> Self {
        Self {
            timeline: Arc::new(device.create_timeline_semaphore().unwrap()),
            number: 0,
            recording: false,
            retired: Default::default(),
            render_waits: SmallVec::new(),
        }
    }

    /// Waits until the GPU has finished the frame that last used the next slot, then releases
    /// what that frame retired. `frames_in_flight` is in `1..=MAX_FRAMES_IN_FLIGHT`.
    pub fn begin_frame(&mut self, frames_in_flight: u32, targets: &mut ReleaseTargets) -> FrameToken {
        assert!(
            !self.recording,
            "the previous frame was neither ended nor cancelled"
        );
        let number = self.number + 1;
        self.timeline
            .wait(number.saturating_sub(frames_in_flight as u64))
            .unwrap();

        let slot = (number % MAX_FRAMES_IN_FLIGHT as u64) as usize;
        self.retired[slot].release(targets);
        self.render_waits.clear();
        self.recording = true;
        FrameToken { slot, number }
    }

    /// Marks the frame as submitted; its last submit signals [Self::frame_done].
    pub fn end_frame(&mut self, frame: FrameToken) {
        self.number = frame.number;
        self.recording = false;
    }

    /// The frame was not submitted; the next frame reuses its number and slot.
    pub fn cancel_frame(&mut self, _frame: FrameToken) {
        self.recording = false;
    }

    /// Objects retired by `frame` are released when its slot is reused.
    pub fn retired(&self, frame: &FrameToken) -> &ReleaseQueue {
        &self.retired[frame.slot]
    }

    /// GPU wait for the previous frame: uploads into shared buffers must not overtake its reads.
    pub fn prev_frame_wait(&self) -> WaitSemaphore {
        WaitSemaphore {
            semaphore: Arc::clone(&self.timeline),
            wait_dst_mask: PipelineStageFlags::ALL_COMMANDS,
            wait_value: self.number,
        }
    }

    pub fn add_render_wait(&mut self, _frame: &FrameToken, wait: WaitSemaphore) {
        self.render_waits.push(wait);
    }

    /// Everything the frame's first submit waits for. Frames run one after another on the GPU
    /// because they share GPU-only resources.
    pub fn take_render_waits(&mut self, _frame: &FrameToken) -> SmallVec<[WaitSemaphore; 4]> {
        let mut waits = std::mem::take(&mut self.render_waits);
        waits.push(self.prev_frame_wait());
        waits
    }

    pub fn frame_done(&self, frame: &FrameToken) -> SignalSemaphore {
        SignalSemaphore {
            semaphore: Arc::clone(&self.timeline),
            signal_value: frame.number,
        }
    }

    /// Waits for the device to go idle and releases everything.
    pub fn release_all(&mut self, device: &Device, targets: &mut ReleaseTargets) {
        let _ = device.wait_idle();
        for queue in &mut self.retired {
            queue.release(targets);
        }
    }
}
