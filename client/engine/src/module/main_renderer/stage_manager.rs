use crate::module::main_renderer::constants::MAX_FRAMES_IN_FLIGHT;
use crate::module::main_renderer::gpu_executor::{GPUJob, GPUJobDeviceExt, GPUJobExecInfo};
use crate::module::main_renderer::resource_manager::ResourceManager;
use crate::module::main_renderer::stage::{RenderStage, RenderStageId, StageContext};
use common::parking_lot::Mutex;
use common::types::{HashMap, HashSet};
use smallvec::SmallVec;
use std::sync::Arc;
use std::time::Instant;
use vk_wrapper::{Device, DeviceError, SignalSemaphore, WaitSemaphore};

struct StageInfo {
    execution_dependencies: HashSet<RenderStageId>,
    /// One per frame slot, so recording a frame never waits for the cmd list of a frame in flight.
    jobs: [Mutex<GPUJob>; MAX_FRAMES_IN_FLIGHT],
}

#[derive(Debug)]
struct SubmitStages {
    /// This is sorted in execution-dependencies order
    stages: Vec<RenderStageId>,
    /// Recording this batch reads results of earlier batches, so the CPU must wait for them first.
    needs_cpu_wait: bool,
}

pub(crate) struct StageManager {
    device: Arc<Device>,
    res_manager: ResourceManager,
    stages: HashMap<RenderStageId, Mutex<Box<dyn RenderStage>>>,
    last_stage_timings: Vec<(String, f64)>,
    stages_infos: HashMap<RenderStageId, StageInfo>,
    submits: Vec<SubmitStages>,
}

/// Partitions unrelated stages into batches.
fn partition_dependencies(
    stages: HashSet<RenderStageId>,
    k_depends_on_v: &HashMap<RenderStageId, HashSet<RenderStageId>>,
) -> Vec<Vec<RenderStageId>> {
    let mut stages_left = stages;
    let mut batches = Vec::with_capacity(stages_left.len());

    while !stages_left.is_empty() {
        let mut batch = Vec::with_capacity(stages_left.len());

        for step in &stages_left {
            let ready = k_depends_on_v
                .get(step)
                .map_or(true, |deps| deps.iter().all(|d| !stages_left.contains(d)));

            if ready {
                batch.push(*step);
            }
        }

        for stage in &batch {
            stages_left.remove(stage);
        }

        if batch.is_empty() {
            panic!("Invalid dependencies!");
        }
        batches.push(batch);
    }

    batches
}

impl StageManager {
    /// Valid usage: Later stages must not be dependencies of previous stages.
    pub(crate) fn new(device: &Arc<Device>, stages: Vec<Box<dyn RenderStage>>) -> Self {
        let stages: HashMap<_, _> = stages
            .into_iter()
            .map(|v| (v.as_ref().type_id(), Mutex::new(v)))
            .collect();

        let execution_dependencies: HashMap<RenderStageId, HashSet<RenderStageId>> = stages
            .iter()
            .map(|(id, stage)| {
                (
                    *id,
                    stage
                        .lock()
                        .execution_dependencies()
                        .into_iter()
                        .collect::<HashSet<_>>(),
                )
            })
            .collect();

        let record_dependencies: HashMap<RenderStageId, HashSet<RenderStageId>> = stages
            .iter()
            .map(|(id, stage)| {
                (
                    *id,
                    stage
                        .lock()
                        .record_dependencies()
                        .into_iter()
                        .collect::<HashSet<_>>(),
                )
            })
            .collect();

        let combined_dependencies: HashMap<_, _> =
            execution_dependencies.iter().chain(&record_dependencies).fold(
                HashMap::<RenderStageId, HashSet<RenderStageId>>::new(),
                |mut acc, (id, deps)| {
                    let entry = acc.entry(*id).or_default();
                    entry.extend(deps);
                    acc
                },
            );

        let partitioned = partition_dependencies(stages.keys().cloned().collect(), &combined_dependencies);
        let mut submits = vec![SubmitStages {
            stages: vec![],
            needs_cpu_wait: false,
        }];

        for stage_id in partitioned.into_iter().flatten() {
            let stage_queue_type = stages[&stage_id].lock().queue_type();
            let last_batch = submits.last().unwrap();
            let queue_type_changed = last_batch.stages.last().map_or(false, |prev_id| {
                stages[prev_id].lock().queue_type() != stage_queue_type
            });
            let has_record_deps = record_dependencies
                .get(&stage_id)
                .map_or(false, |deps| !deps.is_empty());

            if !last_batch.stages.is_empty() && (has_record_deps || queue_type_changed) {
                submits.push(SubmitStages {
                    stages: vec![],
                    needs_cpu_wait: false,
                });
            }
            let batch = submits.last_mut().unwrap();
            batch.stages.push(stage_id);
            batch.needs_cpu_wait |= has_record_deps;
        }

        let stages_infos: HashMap<_, _> = stages
            .iter()
            .map(|(id, stage)| {
                let stage = stage.lock();
                (
                    *id,
                    StageInfo {
                        execution_dependencies: execution_dependencies.get(id).cloned().unwrap_or_default(),
                        jobs: std::array::from_fn(|_| {
                            Mutex::new(GPUJob::new(stage.name(), device, stage.queue_type()).unwrap())
                        }),
                    },
                )
            })
            .collect();

        Self {
            device: Arc::clone(device),
            res_manager: ResourceManager::new(device),
            stages,
            stages_infos,
            submits,
            last_stage_timings: vec![],
        }
    }

    pub fn stages(&self) -> &HashMap<RenderStageId, Mutex<Box<dyn RenderStage>>> {
        &self.stages
    }

    /// Records and submits all stages of a frame. The last stage signals `frame_done`.
    /// The caller must have waited for the previous frame in `slot` to finish on the GPU.
    pub unsafe fn execute(
        &mut self,
        ctx: &StageContext,
        slot: usize,
        initial_wait_semaphores: &[WaitSemaphore],
        frame_done: SignalSemaphore,
    ) -> Result<(), DeviceError> {
        unsafe {
            // Safety: the jobs and resources of `slot` were last used by the frame that the caller
            // has waited for, so they can be reused without stalling.
            let scope = self.res_manager.scope(slot);
            let n_batches = self.submits.len();
            let mut last_stage_timings = vec![];
            last_stage_timings.clear();

            for (batch_idx, submit_batch) in self.submits.iter().enumerate() {
                if submit_batch.needs_cpu_wait {
                    for id in self.submits[..batch_idx].iter().flat_map(|b| &b.stages) {
                        self.stages_infos[id].jobs[slot].lock().wait()?;
                    }
                }

                let run_results: Vec<_> = submit_batch
                    .stages
                    .iter()
                    .map(|id| {
                        let mut stage = self.stages[id].lock();
                        let info = &self.stages_infos[id];

                        let mut job = info.jobs[slot].lock();
                        let cmd_list = job.get_cmd_list_for_recording();

                        let t0 = Instant::now();
                        let result = stage.run(cmd_list, &scope, ctx);
                        let t1 = Instant::now();

                        let time = (t1 - t0).as_secs_f64();
                        last_stage_timings.push((stage.name().to_owned(), time));

                        result
                    })
                    .collect();

                let stages_wait_semaphores: Vec<_> = submit_batch
                    .stages
                    .iter()
                    .zip(&run_results)
                    .enumerate()
                    .map(|(stage_idx, (id, run_result))| {
                        let info = &self.stages_infos[id];
                        let mut waits: Vec<_> = info
                            .execution_dependencies
                            .iter()
                            .map(|dep_id| {
                                let dep_info = &self.stages_infos[dep_id];
                                let dep_job = dep_info.jobs[slot].lock();
                                // Dependencies submitted in the same batch haven't incremented completion_value yet;
                                // dependencies from earlier batches already completed and incremented completion_value.
                                if submit_batch.stages.contains(dep_id) {
                                    dep_job.wait_semaphore_next()
                                } else {
                                    dep_job.wait_semaphore()
                                }
                            })
                            .chain(run_result.wait_semaphores.iter().cloned())
                            .collect();
                        if batch_idx == 0 && stage_idx == 0 && !initial_wait_semaphores.is_empty() {
                            waits.extend(initial_wait_semaphores.iter().cloned());
                        }
                        waits
                    })
                    .collect();
                let mut submit_jobs: Vec<_> = submit_batch
                    .stages
                    .iter()
                    .map(|id| self.stages_infos[id].jobs[slot].lock())
                    .collect();
                let last_stage_idx = submit_jobs.len() - 1;

                let mut exec_infos: Vec<_> = submit_jobs
                    .iter_mut()
                    .zip(stages_wait_semaphores)
                    .zip(run_results)
                    .enumerate()
                    .map(|(stage_idx, ((job, wait_semaphores), run_results))| {
                        let mut signal_semaphores: SmallVec<_> = run_results.signal_semaphores.into();
                        // The last stage depends on all the others, so it finishes the frame
                        if batch_idx == n_batches - 1 && stage_idx == last_stage_idx {
                            signal_semaphores.push(frame_done.clone());
                        }
                        GPUJobExecInfo {
                            job: &mut *job,
                            wait_semaphores: wait_semaphores.into(),
                            signal_semaphores,
                        }
                    })
                    .collect();

                let t0 = Instant::now();
                // Asynchronous: the CPU only waits when a later batch has record dependencies (see above)
                self.device.run_jobs(&mut exec_infos)?;
                let t1 = Instant::now();

                let time = (t1 - t0).as_secs_f64();
                last_stage_timings.push(("exec".to_owned(), time));
            }

            self.last_stage_timings = last_stage_timings;

            Ok(())
        }
    }

    pub fn last_stage_timings(&self) -> &[(String, f64)] {
        &self.last_stage_timings
    }

    fn wait_idle(&self) {
        let _ = self.device.wait_idle();
    }
}

impl Drop for StageManager {
    fn drop(&mut self) {
        self.wait_idle();
    }
}
