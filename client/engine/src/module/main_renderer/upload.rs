use crate::module::main_renderer::constants::{MAX_FRAMES_IN_FLIGHT, STAGING_BUFFER_SIZE};
use crate::module::main_renderer::frame_ring::FrameToken;
use crate::module::main_renderer::gpu_executor::{GPUJob, GPUJobDeviceExt};
use smallvec::SmallVec;
use std::sync::Arc;
use vk_wrapper::buffer::{BufferHandle, BufferHandleImpl};
use vk_wrapper::{
    AccessFlags, BC_IMAGE_FORMATS, BufferUsageFlags, CmdList, CopyRegion, Device, FORMAT_SIZES, HostBuffer,
    Image, ImageLayout, PipelineStageFlags, QueueType, WaitSemaphore,
};

/// Writes `data` into `buffer` at `dst_offset`.
pub(crate) struct BufferWrite {
    pub buffer: BufferHandle,
    pub dst_offset: u64,
    pub data: SmallVec<[u8; 256]>,
}

/// Writes parts of `data` into `buffer`; region source offsets are relative to `data`.
pub(crate) struct BufferRegionsWrite {
    pub buffer: BufferHandle,
    pub data: SmallVec<[u8; 256]>,
    pub regions: Vec<CopyRegion>,
}

/// Device-side copy between two buffers; uses no staging memory.
pub(crate) struct BufferCopy {
    pub src_buffer: BufferHandle,
    pub dst_buffer: BufferHandle,
    pub src_offset: u64,
    pub dst_offset: u64,
    pub size: u64,
}

/// Writes tightly packed texels into a region of one mip level of one array layer.
/// The image must be in `SHADER_READ` layout (see [BufferUpdate::InitImage]) and is left in it.
/// Writes of one upload must not overlap: copies within a batch are not ordered against each other.
pub(crate) struct ImageWrite {
    pub image: Arc<Image>,
    pub mip_level: u32,
    pub array_layer: u32,
    pub offset: (u32, u32),
    pub size: (u32, u32),
    pub data: Vec<u8>,
}

impl ImageWrite {
    /// Writes mip level 0 of the whole (2D) image.
    pub fn full(image: Arc<Image>, data: Vec<u8>) -> Self {
        let size = image.size_2d();
        Self {
            image,
            mip_level: 0,
            array_layer: 0,
            offset: (0, 0),
            size,
            data,
        }
    }
}

pub(crate) enum BufferUpdate {
    Write(BufferWrite),
    RegionsWrite(BufferRegionsWrite),
    Copy(BufferCopy),
    /// Discards the image contents and moves it to `SHADER_READ` layout. Must precede the image's writes.
    InitImage(Arc<Image>),
    Image(ImageWrite),
}

impl BufferUpdate {
    /// Staging bytes and their required offset alignment.
    fn staging_need(&self) -> (u64, u64) {
        match self {
            Self::Write(update) => (update.data.len() as u64, 1),
            Self::RegionsWrite(update) => (update.data.len() as u64, 1),
            Self::Copy(_) | Self::InitImage(_) => (0, 1),
            Self::Image(update) => {
                let format = update.image.format();
                // Buffer offsets must be multiples of 4 and of the texel (or compressed block) size
                let texel_size = if BC_IMAGE_FORMATS.contains(&format) {
                    16
                } else {
                    FORMAT_SIZES[&format] as u64
                };
                let align = if texel_size % 4 == 0 {
                    texel_size
                } else {
                    texel_size * 4
                };
                (update.data.len() as u64, align)
            }
        }
    }
}

/// Uploads CPU data into device buffers and images through a host-visible staging buffer.
pub(crate) struct StagingUploader {
    /// One per frame slot: the GPU reads a slot's buffer until its frame has finished.
    slots: [StagingSlot; MAX_FRAMES_IN_FLIGHT],
}

struct StagingSlot {
    buffer: HostBuffer<u8>,
    job: GPUJob,
}

impl StagingUploader {
    pub(crate) fn new(device: &Arc<Device>) -> Self {
        Self {
            slots: std::array::from_fn(|i| StagingSlot {
                buffer: device
                    .create_host_buffer(BufferUsageFlags::TRANSFER_SRC, STAGING_BUFFER_SIZE)
                    .unwrap(),
                job: device
                    .create_job(&format!("renderer-staging-{i}"), QueueType::Graphics)
                    .unwrap(),
            }),
        }
    }

    /// Records `updates` in order and returns the job to run at the start of the frame's submit.
    /// What does not fit into the staging buffer at once is submitted here in batches before it.
    /// Batches wait on the GPU for `prev_frame_wait`, as the frame's submit must too, so writes into
    /// resources shared by all frames (atlases, glyphs, per-frame infos) can't overtake reads of frames
    /// submitted earlier.
    pub(crate) fn record(
        &mut self,
        device: &Device,
        frame: &FrameToken,
        updates: &[BufferUpdate],
        prev_frame_wait: WaitSemaphore,
    ) -> Option<&mut GPUJob> {
        if updates.is_empty() {
            return None;
        }

        let StagingSlot { buffer, job } = &mut self.slots[frame.slot()];
        let staging_size = buffer.size();
        let mut staging_offsets = Vec::with_capacity(updates.len());
        let mut start = 0;

        while start < updates.len() {
            // Fit as many updates as possible into the staging buffer
            staging_offsets.clear();
            let mut used = 0u64;
            for update in &updates[start..] {
                let (size, align) = update.staging_need();
                assert!(
                    size <= staging_size,
                    "upload of {size} bytes exceeds the staging buffer"
                );
                let offset = used.next_multiple_of(align);
                if offset + size > staging_size {
                    break;
                }
                staging_offsets.push(offset);
                used = offset + size;
            }
            let batch = &updates[start..(start + staging_offsets.len())];
            start += batch.len();

            // Waits for the previous batch, which may still read the staging buffer
            let cl = job.get_cmd_list_for_recording();
            cl.begin(true).unwrap();
            record_batch(cl, buffer, batch, &staging_offsets);
            cl.end().unwrap();

            if start < updates.len() {
                device
                    .run_jobs(&mut [&mut *job], &[prev_frame_wait.clone()], &[])
                    .unwrap();
            }
        }

        Some(job)
    }
}

/// Images written by a batch and whether their contents are discarded first.
fn batch_images(batch: &[BufferUpdate]) -> SmallVec<[(&Arc<Image>, bool); 4]> {
    let mut images: SmallVec<[(&Arc<Image>, bool); 4]> = SmallVec::new();
    for update in batch {
        let (image, discard) = match update {
            BufferUpdate::InitImage(image) => (image, true),
            BufferUpdate::Image(update) => (&update.image, false),
            _ => continue,
        };
        if let Some(entry) = images.iter().find(|(v, _)| Arc::ptr_eq(v, image)) {
            assert!(!discard || entry.1, "InitImage after a write of the same image");
        } else {
            images.push((image, discard));
        }
    }
    images
}

fn record_batch(
    cl: &mut CmdList,
    staging_buffer: &mut HostBuffer<u8>,
    batch: &[BufferUpdate],
    staging_offsets: &[u64],
) {
    // One transition per image and batch instead of one per write
    let images = batch_images(batch);
    if !images.is_empty() {
        let barriers: SmallVec<[_; 4]> = images
            .iter()
            .map(|(image, discard)| {
                image
                    .barrier()
                    .old_layout(if *discard {
                        ImageLayout::UNDEFINED
                    } else {
                        ImageLayout::SHADER_READ
                    })
                    .new_layout(ImageLayout::TRANSFER_DST)
                    .dst_access_mask(AccessFlags::TRANSFER_WRITE)
            })
            .collect();
        cl.barrier_image(
            PipelineStageFlags::TOP_OF_PIPE,
            PipelineStageFlags::TRANSFER,
            &barriers,
        );
    }

    for (update, &offset) in batch.iter().zip(staging_offsets) {
        match update {
            BufferUpdate::Write(update) => {
                staging_buffer.write(offset, &update.data);
                cl.copy_buffer_to_device(
                    staging_buffer,
                    offset,
                    &update.buffer,
                    update.dst_offset,
                    update.data.len() as u64,
                );
            }
            BufferUpdate::RegionsWrite(update) => {
                staging_buffer.write(offset, &update.data);
                let regions: SmallVec<[CopyRegion; 64]> = update
                    .regions
                    .iter()
                    .map(|region| {
                        CopyRegion::new(
                            offset + region.src_offset(),
                            region.dst_offset(),
                            region.size().try_into().unwrap(),
                        )
                    })
                    .collect();
                cl.copy_buffer_regions_to_device_bytes(staging_buffer, &update.buffer, &regions);
            }
            BufferUpdate::Copy(update) => {
                cl.copy_buffer(
                    &update.src_buffer,
                    update.src_offset,
                    &update.dst_buffer,
                    update.dst_offset,
                    update.size,
                );
            }
            BufferUpdate::InitImage(_) => {}
            BufferUpdate::Image(update) => {
                assert_eq!(
                    update.data.len(),
                    update.size.0 as usize
                        * update.size.1 as usize
                        * FORMAT_SIZES[&update.image.format()] as usize
                );
                staging_buffer.write(offset, &update.data);
                cl.copy_buffer_to_image(
                    staging_buffer.handle(),
                    offset,
                    &update.image,
                    ImageLayout::TRANSFER_DST,
                    update.offset,
                    update.array_layer,
                    update.mip_level,
                    update.size,
                );
            }
        }
    }

    if !images.is_empty() {
        let barriers: SmallVec<[_; 4]> = images
            .iter()
            .map(|(image, _)| {
                image
                    .barrier()
                    .old_layout(ImageLayout::TRANSFER_DST)
                    .new_layout(ImageLayout::SHADER_READ)
                    .src_access_mask(AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(AccessFlags::MEMORY_READ)
            })
            .collect();
        cl.barrier_image(
            PipelineStageFlags::TRANSFER,
            PipelineStageFlags::ALL_COMMANDS,
            &barriers,
        );
    }
}
