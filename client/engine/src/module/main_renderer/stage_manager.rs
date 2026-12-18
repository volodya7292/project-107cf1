use crate::module::main_renderer::constants::MAX_FRAMES_IN_FLIGHT;
use crate::module::main_renderer::frame_ring::{FrameToken, ReleaseQueue};
use crate::module::main_renderer::gpu_executor::{GPUJob, GPUJobDeviceExt, GPUJobExecInfo};
use crate::module::main_renderer::gpu_types::FrameInfo;
use crate::module::main_renderer::resource_manager::ResourceManager;
use crate::module::main_renderer::stage::{FrameView, RenderStage, StageRegistry};
use smallvec::smallvec;
use std::sync::Arc;
use std::time::Instant;
use vk_wrapper::{
    AccessFlags, CmdList, Device, DeviceError, ImageLayout, PipelineStageFlags, QueueType, SignalSemaphore,
    SwapchainImage, WaitSemaphore,
};

struct StageEntry {
    stage: Box<dyn RenderStage>,
    /// One per frame slot, so recording a frame never waits for the cmd list of a frame in flight.
    jobs: [GPUJob; MAX_FRAMES_IN_FLIGHT],
}

/// Runs the render stages in their declared order, each after the previous one, in one graphics submit.
pub(crate) struct StageManager {
    device: Arc<Device>,
    res_manager: ResourceManager,
    stages: Vec<StageEntry>,
    /// Per frame slot: acquires the swapchain image on the present queue when it is in another
    /// queue family than the graphics queue.
    present_transfer_jobs: Option<[GPUJob; MAX_FRAMES_IN_FLIGHT]>,
    n_frame_infos: usize,
    last_stage_timings: Vec<(String, f64)>,
}

impl StageManager {
    /// The last stage renders into the swapchain image.
    pub(crate) fn new(
        device: &Arc<Device>,
        registry: StageRegistry,
        stages: Vec<Box<dyn RenderStage>>,
    ) -> Self {
        assert!(!stages.is_empty());
        let stages = stages
            .into_iter()
            .map(|stage| StageEntry {
                jobs: std::array::from_fn(|_| device.create_job(stage.name(), QueueType::Graphics).unwrap()),
                stage,
            })
            .collect();

        let graphics_queue = device.get_queue(QueueType::Graphics);
        let present_queue = device.get_queue(QueueType::Present);
        let present_transfer_jobs =
            (graphics_queue.family_index() != present_queue.family_index()).then(|| {
                std::array::from_fn(|_| {
                    device
                        .create_job("present_queue_transition", QueueType::Present)
                        .unwrap()
                })
            });

        Self {
            device: Arc::clone(device),
            res_manager: ResourceManager::new(device),
            stages,
            present_transfer_jobs,
            n_frame_infos: registry.n_frame_infos(),
            last_stage_timings: vec![],
        }
    }

    pub fn stages(&self) -> impl Iterator<Item = &dyn RenderStage> {
        self.stages.iter().map(|entry| &*entry.stage)
    }

    /// The frame infos of all stages, starting from `main`.
    pub fn frame_infos(&self, main: FrameInfo, view: &FrameView) -> Vec<FrameInfo> {
        let mut infos = vec![main; self.n_frame_infos];
        for stage in self.stages() {
            stage.update_frame_infos(&mut infos, view);
        }
        infos
    }

    /// Records and submits all stages of a frame. The last submit signals `frame_done` and
    /// the swapchain image's completion semaphore.
    /// `frame` proves that the previous frame of its slot has finished, so the slot's jobs and
    /// resources are reused without stalling.
    pub fn execute(
        &mut self,
        view: &FrameView,
        frame: &FrameToken,
        retired: &ReleaseQueue,
        initial_wait_semaphores: &[WaitSemaphore],
        frame_done: SignalSemaphore,
    ) -> Result<(), DeviceError> {
        let slot = frame.slot();
        let scope = self.res_manager.scope(frame, retired);
        let device = &*self.device;
        let present_transfer = self.present_transfer_jobs.is_some();
        let n_stages = self.stages.len();
        let mut timings = Vec::with_capacity(n_stages + 3);

        for entry in self.stages.iter_mut() {
            entry.stage.prepare(&scope, view);
        }
        for (i, entry) in self.stages.iter_mut().enumerate() {
            let cl = entry.jobs[slot].get_cmd_list_for_recording();

            let t0 = Instant::now();
            cl.begin(true).unwrap();
            entry.stage.run(cl, &scope, view);
            if present_transfer && i == n_stages - 1 {
                record_present_transfer_release(device, cl, view.sw_image);
            }
            cl.end().unwrap();
            timings.push((entry.stage.name().to_owned(), (Instant::now() - t0).as_secs_f64()));
        }

        let sw_image_done = SignalSemaphore {
            semaphore: Arc::clone(view.sw_image.completion_semaphore()),
            signal_value: 0,
        };

        let mut exec_infos = Vec::with_capacity(n_stages);
        let mut prev_stage_done: Option<WaitSemaphore> = None;
        for entry in &mut self.stages {
            let job = &mut entry.jobs[slot];
            let wait_semaphores = match prev_stage_done {
                None => initial_wait_semaphores.into(),
                Some(wait) => smallvec![wait],
            };
            // Submitted together, so wait for the value the submit is about to signal
            prev_stage_done = Some(job.wait_semaphore_next());
            exec_infos.push(GPUJobExecInfo {
                job,
                wait_semaphores,
                signal_semaphores: smallvec![],
            });
        }
        if !present_transfer {
            let last = exec_infos.last_mut().unwrap();
            last.signal_semaphores.push(sw_image_done.clone());
            last.signal_semaphores.push(frame_done.clone());
        }

        let t0 = Instant::now();
        // Asynchronous: the CPU does not wait for the submitted stages
        device.run_jobs(&mut exec_infos)?;
        timings.push(("exec".to_owned(), (Instant::now() - t0).as_secs_f64()));

        if let Some(present_jobs) = &mut self.present_transfer_jobs {
            let last_stage_done = self.stages.last().unwrap().jobs[slot].wait_semaphore();
            let job = &mut present_jobs[slot];

            let t0 = Instant::now();
            let cl = job.get_cmd_list_for_recording();
            cl.begin(true).unwrap();
            record_present_transfer_acquire(device, cl, view.sw_image);
            cl.end().unwrap();
            timings.push((
                "present_queue_transition".to_owned(),
                (Instant::now() - t0).as_secs_f64(),
            ));

            let t0 = Instant::now();
            device.run_jobs(&mut [GPUJobExecInfo {
                job,
                wait_semaphores: smallvec![last_stage_done],
                signal_semaphores: smallvec![sw_image_done, frame_done],
            }])?;
            timings.push(("exec".to_owned(), (Instant::now() - t0).as_secs_f64()));
        }

        self.last_stage_timings = timings;
        Ok(())
    }

    pub fn last_stage_timings(&self) -> &[(String, f64)] {
        &self.last_stage_timings
    }
}

/// Releases the swapchain image from the graphics queue family to the present queue family.
fn record_present_transfer_release(device: &Device, cl: &mut CmdList, sw_image: &SwapchainImage) {
    cl.barrier_image(
        PipelineStageFlags::ALL_GRAPHICS,
        PipelineStageFlags::BOTTOM_OF_PIPE,
        &[sw_image
            .get()
            .barrier()
            .src_access_mask(AccessFlags::COLOR_ATTACHMENT_WRITE)
            .old_layout(ImageLayout::PRESENT)
            .new_layout(ImageLayout::PRESENT)
            .src_queue(device.get_queue(QueueType::Graphics))
            .dst_queue(device.get_queue(QueueType::Present))],
    );
}

/// The present queue's half of [record_present_transfer_release].
fn record_present_transfer_acquire(device: &Device, cl: &mut CmdList, sw_image: &SwapchainImage) {
    cl.barrier_image(
        PipelineStageFlags::TOP_OF_PIPE,
        PipelineStageFlags::BOTTOM_OF_PIPE,
        &[sw_image
            .get()
            .barrier()
            .old_layout(ImageLayout::PRESENT)
            .new_layout(ImageLayout::PRESENT)
            .src_queue(device.get_queue(QueueType::Graphics))
            .dst_queue(device.get_queue(QueueType::Present))],
    );
}

impl Drop for StageManager {
    fn drop(&mut self) {
        let _ = self.device.wait_idle();
    }
}
