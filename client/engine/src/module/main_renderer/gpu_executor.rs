use common::utils::AllSameBy;
use std::sync::Arc;
use vk_wrapper::{
    CmdList, Device, DeviceError, PipelineStageFlags, QueueType, Semaphore, SignalSemaphore, SubmitInfo,
    WaitSemaphore,
};

pub struct GPUJob {
    queue_type: QueueType,
    completion_semaphore: Arc<Semaphore>,
    completion_value: u64,
    cmd_list: CmdList,
}

impl GPUJob {
    pub fn new(name: &str, device: &Arc<Device>, queue_type: QueueType) -> Result<Self, DeviceError> {
        let queue = device.get_queue(queue_type);

        Ok(Self {
            queue_type,
            completion_semaphore: Arc::new(device.create_timeline_semaphore()?),
            completion_value: 0,
            cmd_list: queue.create_primary_cmd_list(name)?,
        })
    }

    pub fn wait_semaphore(&self) -> WaitSemaphore {
        WaitSemaphore {
            semaphore: Arc::clone(&self.completion_semaphore),
            wait_dst_mask: PipelineStageFlags::ALL_COMMANDS,
            wait_value: self.completion_value,
        }
    }

    pub fn wait(&self) -> Result<(), DeviceError> {
        self.completion_semaphore.wait(self.completion_value)
    }

    pub fn get_cmd_list_for_recording(&mut self) -> &mut CmdList {
        self.wait().unwrap();
        &mut self.cmd_list
    }
}

pub trait GPUJobDeviceExt {
    fn create_job(self: &Arc<Self>, name: &str, queue_type: QueueType) -> Result<GPUJob, DeviceError>;
    fn run_jobs(
        &self,
        jobs: &mut [&mut GPUJob],
        wait_semaphores: &[WaitSemaphore],
        signal_semaphores: &[SignalSemaphore],
    ) -> Result<(), DeviceError>;
}

impl GPUJobDeviceExt for Device {
    fn create_job(self: &Arc<Self>, name: &str, queue_type: QueueType) -> Result<GPUJob, DeviceError> {
        GPUJob::new(name, self, queue_type)
    }

    /// Runs jobs asynchronously in one submit: a submit of its own for each would leave the GPU idle in
    /// between. Only the barriers in their cmd lists keep them in order, and all of them count as
    /// completed when the last one is.
    fn run_jobs(
        &self,
        jobs: &mut [&mut GPUJob],
        wait_semaphores: &[WaitSemaphore],
        signal_semaphores: &[SignalSemaphore],
    ) -> Result<(), DeviceError> {
        assert!(jobs.iter().all_same_by_key(|job| job.queue_type));

        let mut signal_semaphores = signal_semaphores.to_vec();
        for job in &mut *jobs {
            job.wait()?;
            job.completion_value += 1;
            signal_semaphores.push(SignalSemaphore {
                semaphore: Arc::clone(&job.completion_semaphore),
                signal_value: job.completion_value,
            });
        }

        let queue = self.get_queue(jobs[0].queue_type);
        let submit = SubmitInfo {
            wait_semaphores: wait_semaphores.to_vec(),
            cmd_lists: jobs.iter().map(|job| &job.cmd_list).collect(),
            signal_semaphores,
        };
        queue.submit_infos(&[submit], None)
    }
}
