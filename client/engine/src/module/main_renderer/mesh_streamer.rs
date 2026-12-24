use crate::module::main_renderer::constants::{MAX_FRAMES_IN_FLIGHT, MAX_TRANSFER_SIZE_PER_RUN};
use crate::module::main_renderer::frame_ring::{DeferredRelease, FrameToken, ReleaseQueue};
use crate::module::main_renderer::gpu_executor::{GPUJob, GPUJobDeviceExt};
use crate::module::main_renderer::upload::{BufferCopy, BufferUpdate};
use crate::module::main_renderer::vertex_mesh::RawVertexMesh;
use common::types::{HashMap, HashSet};
use entity_data::EntityId;
use std::sync::Arc;
use vk_wrapper::buffer::BufferHandleImpl;
use vk_wrapper::{AccessFlags, Device, PipelineStageFlags, QueueType, WaitSemaphore};

/// Mesh copies of one frame slot: `copy` runs on the transfer queue, `acquire` takes the buffers
/// over to the graphics queue in the next frame.
struct TransferJob {
    copy: GPUJob,
    acquire: GPUJob,
}

/// Meshes whose copies were submitted in the previous frame.
struct InFlight {
    slot: usize,
    meshes: HashMap<EntityId, Arc<RawVertexMesh>>,
}

/// A mesh that becomes resident in this frame's [MeshStreamer::commit].
enum Arrival {
    /// Copied in the previous frame and acquired in this one.
    Acquired(Arc<RawVertexMesh>),
    /// Copied by the staging uploader in this frame, if it has data.
    Immediate(Arc<RawVertexMesh>),
}

/// Streams the vertex meshes of entities to the GPU and owns the meshes used for drawing.
///
/// A mesh is Queued → InFlight(slot) → Resident: the nearest queued meshes are copied on the transfer
/// queue in frame n ([Self::upload]); frame n+1 acquires them on the graphics queue before its render
/// ([Self::acquire]) and makes them resident ([Self::commit]). Immediate meshes (and meshes without data)
/// are copied by the staging uploader and become resident in the same frame.
pub(crate) struct MeshStreamer {
    jobs: [TransferJob; MAX_FRAMES_IN_FLIGHT],
    queued: HashMap<EntityId, Arc<RawVertexMesh>>,
    in_flight: Option<InFlight>,
    arrived: HashMap<EntityId, Arrival>,
    resident: HashMap<EntityId, Arc<RawVertexMesh>>,
}

impl MeshStreamer {
    pub fn new(device: &Arc<Device>) -> Self {
        Self {
            jobs: std::array::from_fn(|i| TransferJob {
                copy: device
                    .create_job(&format!("transfer-{i}"), QueueType::Transfer)
                    .unwrap(),
                acquire: device
                    .create_job(&format!("transfer-acquire-{i}"), QueueType::Graphics)
                    .unwrap(),
            }),
            queued: HashMap::with_capacity(1024),
            in_flight: None,
            arrived: HashMap::with_capacity(1024),
            resident: HashMap::with_capacity(1024),
        }
    }

    pub fn n_queued(&self) -> usize {
        self.queued.len()
    }

    /// The mesh to draw for `entity`.
    pub fn resident(&self, entity: &EntityId) -> Option<&Arc<RawVertexMesh>> {
        self.resident.get(entity)
    }

    /// Submits the acquire of the previous frame's copies; the frame's render must wait for the returned
    /// semaphore. The meshes go to the frame's `retired` queue so they outlive the copy even if their
    /// entity is removed.
    pub fn acquire(&mut self, device: &Device, retired: &ReleaseQueue) -> Option<WaitSemaphore> {
        let in_flight = self.in_flight.take()?;
        let jobs = &mut self.jobs[in_flight.slot];
        let copy_done = jobs.copy.wait_semaphore();
        device
            .run_jobs(&mut [&mut jobs.acquire], &[copy_done], &[])
            .unwrap();

        retired.extend(
            in_flight
                .meshes
                .values()
                .map(|mesh| DeferredRelease::Mesh(Arc::clone(mesh))),
        );
        self.arrived.extend(
            in_flight
                .meshes
                .into_iter()
                .map(|(entity, mesh)| (entity, Arrival::Acquired(mesh))),
        );
        Some(jobs.acquire.wait_semaphore())
    }

    /// Sets a new mesh for `entity`, replacing any mesh of it that has not been submitted yet.
    pub fn set(&mut self, entity: EntityId, mesh: Arc<RawVertexMesh>, immediate: bool) {
        if immediate || mesh.staging_buffer.is_none() {
            self.queued.remove(&entity);
            self.arrived.insert(entity, Arrival::Immediate(mesh));
        } else {
            self.queued.insert(entity, mesh);
        }
    }

    /// The entity has no mesh any more. In-flight meshes stay retained until their copy has finished.
    pub fn remove(&mut self, entity: &EntityId, retired: &ReleaseQueue) {
        if let Some(mesh) = self.resident.remove(entity) {
            retired.push(DeferredRelease::Mesh(mesh));
        }
        self.queued.remove(entity);
        self.arrived.remove(entity);
    }

    /// Makes the arrived meshes of entities that still have a mesh component resident.
    /// Pushes the staging copies of the immediate meshes; replaced meshes are retired.
    pub fn commit(
        &mut self,
        has_mesh: impl Fn(&EntityId) -> bool,
        retired: &ReleaseQueue,
        buffer_updates: &mut Vec<BufferUpdate>,
    ) {
        for (entity, arrival) in self.arrived.drain() {
            if !has_mesh(&entity) {
                continue;
            }
            let mesh = match arrival {
                Arrival::Acquired(mesh) => mesh,
                Arrival::Immediate(mesh) => {
                    if let Some(staging_buffer) = &mesh.staging_buffer {
                        retired.push(DeferredRelease::Mesh(Arc::clone(&mesh)));
                        buffer_updates.push(BufferUpdate::Copy(BufferCopy {
                            src_buffer: staging_buffer.handle(),
                            dst_buffer: mesh.buffer.as_ref().unwrap().handle(),
                            src_offset: 0,
                            dst_offset: 0,
                            size: staging_buffer.size(),
                        }));
                    }
                    mesh
                }
            };
            if let Some(old_mesh) = self.resident.insert(entity, mesh) {
                retired.push(DeferredRelease::Mesh(old_mesh));
            }
        }
    }

    /// Copies the nearest queued meshes (up to [MAX_TRANSFER_SIZE_PER_RUN]) on the transfer queue using the
    /// jobs of `frame`'s slot. Their previous use was acquired in the frame after the slot's last frame,
    /// so waiting for them doesn't wait for the previous frame.
    pub fn upload(&mut self, device: &Device, frame: &FrameToken, distance: impl Fn(&EntityId) -> f32) {
        assert!(self.in_flight.is_none(), "the previous copies were not acquired");
        if self.queued.is_empty() {
            return;
        }

        let mut order: Vec<_> = self
            .queued
            .keys()
            .map(|entity| (*entity, distance(entity)))
            .collect();
        order.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));

        let transfer_queue = device.get_queue(QueueType::Transfer);
        let graphics_queue = device.get_queue(QueueType::Graphics);
        let jobs = &mut self.jobs[frame.slot()];
        jobs.copy.wait().unwrap();
        jobs.acquire.wait().unwrap();

        let t_cl = jobs.copy.get_cmd_list_for_recording();
        let g_cl = jobs.acquire.get_cmd_list_for_recording();
        t_cl.begin(true).unwrap();
        g_cl.begin(true).unwrap();

        let mut meshes = HashMap::with_capacity(order.len());
        let mut copied = HashSet::new();
        let mut total_copy_size = 0;
        let mut transfer_barriers = Vec::with_capacity(order.len());
        let mut graphics_barriers = Vec::with_capacity(order.len());

        for (entity, _) in order {
            let mesh = self.queued.remove(&entity).unwrap();
            let src_buffer = mesh.staging_buffer.as_ref().unwrap();
            let dst_buffer = mesh.buffer.as_ref().unwrap();

            // Multiple entities may use the same mesh: copy it only once but commit all entities
            if copied.insert(src_buffer.as_ptr()) {
                t_cl.copy_buffer(src_buffer, 0, dst_buffer, 0, src_buffer.size());
                transfer_barriers.push(
                    dst_buffer
                        .barrier()
                        .src_access_mask(AccessFlags::TRANSFER_WRITE)
                        .src_queue(transfer_queue)
                        .dst_queue(graphics_queue),
                );
                graphics_barriers.push(
                    dst_buffer
                        .barrier()
                        .src_queue(transfer_queue)
                        .dst_queue(graphics_queue),
                );
                total_copy_size += src_buffer.size();
            }
            meshes.insert(entity, mesh);

            if total_copy_size >= MAX_TRANSFER_SIZE_PER_RUN {
                break;
            }
        }

        t_cl.barrier_buffer(
            PipelineStageFlags::TRANSFER,
            PipelineStageFlags::BOTTOM_OF_PIPE,
            &transfer_barriers,
        );
        g_cl.barrier_buffer(
            PipelineStageFlags::TOP_OF_PIPE,
            PipelineStageFlags::BOTTOM_OF_PIPE,
            &graphics_barriers,
        );
        t_cl.end().unwrap();
        g_cl.end().unwrap();

        device.run_jobs(&mut [&mut jobs.copy], &[], &[]).unwrap();
        self.in_flight = Some(InFlight {
            slot: frame.slot(),
            meshes,
        });
    }
}
