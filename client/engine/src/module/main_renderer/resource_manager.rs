use crate::module::main_renderer::UniformsBlock;
use crate::module::main_renderer::constants::MAX_FRAMES_IN_FLIGHT;
use common::parking_lot::Mutex;
use common::types::{HashMap, HashSet};
use std::any::Any;
use std::collections::hash_map;
use std::hash::Hash;
use std::mem;
use std::sync::Arc;
use vk_wrapper::image::ImageParams;
use vk_wrapper::{
    AccessFlags, Binding, BindingRes, BufferUsageFlags, CmdList, DescriptorPool, DescriptorSet, Device,
    DeviceBuffer, HostBuffer, Image, PipelineSignature, PipelineStageFlags, QueueType,
};

pub struct OwnedDescriptorSets {
    pool: DescriptorPool,
    sets: Vec<DescriptorSet>,
}

impl OwnedDescriptorSets {
    pub fn create_binding(&self, id: u32, array_index: u32, res: BindingRes) -> Binding {
        self.pool.create_binding(id, array_index, res)
    }

    pub fn sets(&self) -> &[DescriptorSet] {
        &self.sets
    }

    pub fn get(&self, idx: usize) -> DescriptorSet {
        self.sets[idx]
    }
}

type Name = String;
type Entry = Box<dyn Any + Send + Sync>;

#[derive(Default)]
struct ResourceMap {
    res_params: HashMap<Name, Entry>,
    resources: HashMap<Name, Entry>,
}

#[derive(Copy, Clone)]
enum Location {
    /// Touched only by the GPU, so frames serialized on the GPU can share one instance.
    Shared,
    /// Written by the CPU while recording, so each frame slot needs its own instance.
    Slot,
}

pub struct ResourceManager {
    device: Arc<Device>,
    shared: Mutex<ResourceMap>,
    per_slot: [Mutex<ResourceMap>; MAX_FRAMES_IN_FLIGHT],
    /// Replaced or unused shared values; the last frame that may use them ran in this slot.
    retired: [Mutex<Vec<Entry>>; MAX_FRAMES_IN_FLIGHT],
}

impl ResourceManager {
    pub fn new(device: &Arc<Device>) -> Self {
        Self {
            device: Arc::clone(device),
            shared: Default::default(),
            per_slot: Default::default(),
            retired: Default::default(),
        }
    }

    /// The caller must ensure that the previous frame in `slot` has finished on the GPU.
    pub fn scope(&mut self, slot: usize) -> ResourceManagementScope<'_> {
        // Everything retired here was last usable by the previous frame in this slot
        self.retired[slot].get_mut().clear();

        ResourceManagementScope {
            manager: self,
            slot,
            used_names: Mutex::new(HashSet::with_capacity(128)),
            created_names: Default::default(),
        }
    }
}

pub struct ResourceManagementScope<'a> {
    manager: &'a ResourceManager,
    slot: usize,
    used_names: Mutex<HashSet<String>>,
    /// Names whose resource was (re)created by a `request` in this scope.
    created_names: Mutex<HashSet<String>>,
}

impl ResourceManagementScope<'_> {
    pub fn add_used_name(&self, name: &str) {
        let name_is_new = self.used_names.lock().insert(name.to_owned());
        if !name_is_new {
            panic!("Resource name \"{}\" is already used", name);
        }
    }

    /// Whether a `request` in this scope has just (re)created the resource, so its contents are undefined.
    pub fn was_created(&self, name: &str) -> bool {
        self.created_names.lock().contains(name)
    }

    fn map(&self, location: Location) -> &Mutex<ResourceMap> {
        match location {
            Location::Shared => &self.manager.shared,
            Location::Slot => &self.manager.per_slot[self.slot],
        }
    }

    /// Keeps `values` alive until the next scope of this slot, when no in-flight frame can use them.
    fn retire(&self, values: impl IntoIterator<Item = Entry>) {
        self.manager.retired[self.slot].lock().extend(values);
    }

    fn try_get_in<Res: 'static>(&self, location: Location, name: &str) -> Option<Arc<Res>> {
        let map = self.map(location).lock();
        let res = map.resources.get(name)?;
        Some(Arc::clone(res.downcast_ref::<Arc<Res>>().unwrap()))
    }

    pub fn get<Res: 'static>(&self, name: &str) -> Arc<Res> {
        self.try_get_in(Location::Slot, name)
            .or_else(|| self.try_get_in(Location::Shared, name))
            .unwrap()
    }

    pub fn get_host_buffer<T: Copy + 'static>(&self, name: &str) -> Arc<Mutex<HostBuffer<T>>> {
        self.try_get_in(Location::Slot, name).unwrap()
    }

    pub fn get_image(&self, name: &str) -> Arc<Image> {
        self.get(name)
    }

    /// Creates a resource.
    /// Panics if the resource with `name` has already been requested.
    pub fn create<Res: Send + Sync + 'static>(&self, name: &str, value: Arc<Res>) -> Arc<Res> {
        self.add_used_name(name);

        let mut map = self.map(Location::Shared).lock();

        match map.resources.entry(name.to_owned()) {
            hash_map::Entry::Vacant(res) => {
                res.insert(Box::new(Arc::clone(&value)));
            }
            hash_map::Entry::Occupied(mut curr_res) => {
                assert!(curr_res.get().is::<Arc<Res>>());
                let old = mem::replace(curr_res.get_mut(), Box::new(Arc::clone(&value)));
                self.retire([old]);
            }
        }
        value
    }

    /// Requests a resource. If `key_params` has been changed, `on_create` is called.
    /// Panics if the resource with `name` has already been requested.
    pub fn request<
        Params: PartialEq + Send + Sync + 'static,
        Res: Send + Sync + 'static,
        F: FnOnce(&Params, &str) -> Arc<Res>,
    >(
        &self,
        name: &str,
        key_params: Params,
        on_create: F,
    ) -> Arc<Res> {
        self.request_in(Location::Shared, name, key_params, on_create)
    }

    fn request_in<
        Params: PartialEq + Send + Sync + 'static,
        Res: Send + Sync + 'static,
        F: FnOnce(&Params, &str) -> Arc<Res>,
    >(
        &self,
        location: Location,
        name: &str,
        key_params: Params,
        on_create: F,
    ) -> Arc<Res> {
        self.add_used_name(name);

        let mut map = self.map(location).lock();
        let ResourceMap {
            res_params,
            resources,
        } = &mut *map;

        match (
            res_params.entry(name.to_owned()),
            resources.entry(name.to_owned()),
        ) {
            (hash_map::Entry::Vacant(params), hash_map::Entry::Vacant(res)) => {
                self.created_names.lock().insert(name.to_owned());
                let val = on_create(&key_params, name);
                params.insert(Box::new(key_params));
                res.insert(Box::new(Arc::clone(&val)));
                val
            }
            (hash_map::Entry::Occupied(mut curr_params), hash_map::Entry::Occupied(mut curr_res)) => {
                let params_changed = curr_params.get().downcast_ref::<Params>().unwrap() != &key_params;

                if params_changed {
                    self.created_names.lock().insert(name.to_owned());
                    let val = on_create(&key_params, name);
                    let old_params = mem::replace(curr_params.get_mut(), Box::new(key_params));
                    let old_res = mem::replace(curr_res.get_mut(), Box::new(Arc::clone(&val)));
                    // The previous frame may still be using the old value on the GPU
                    self.retire([old_params, old_res]);
                    val
                } else {
                    Arc::clone(curr_res.get().downcast_ref::<Arc<Res>>().unwrap())
                }
            }
            _ => unreachable!(),
        }
    }

    pub fn request_cmd_lists(&self, name: &str, params: CmdListParams) -> Arc<Mutex<Vec<CmdList>>> {
        self.request_in(Location::Slot, name, params, |params, name| {
            let queue = self.manager.device.get_queue(params.queue_type);
            let cmd_lists = (0..params.count)
                .map(|i| {
                    if params.secondary {
                        queue.create_secondary_cmd_list(&format!("{name}-{i}")).unwrap()
                    } else {
                        queue.create_primary_cmd_list(&format!("{name}-{i}")).unwrap()
                    }
                })
                .collect::<Vec<_>>();
            Arc::new(Mutex::new(cmd_lists))
        })
    }

    pub fn request_cmd_list(&self, name: &str, params: CmdListParams) -> Arc<Mutex<CmdList>> {
        assert_eq!(params.count, 1);

        self.request_in(Location::Slot, name, params, |params, name| {
            let queue = self.manager.device.get_queue(params.queue_type);
            let cmd_list = if params.secondary {
                queue.create_secondary_cmd_list(name).unwrap()
            } else {
                queue.create_primary_cmd_list(name).unwrap()
            };
            Arc::new(Mutex::new(cmd_list))
        })
    }

    /// Per frame slot: the CPU writes or reads it while the GPU may still run the other slot.
    pub fn request_host_buffer<T: Copy + Send + 'static>(
        &self,
        name: &str,
        params: HostBufferParams,
    ) -> Arc<Mutex<HostBuffer<T>>> {
        self.request_in(Location::Slot, name, params, |params, name| {
            let buffer = self
                .manager
                .device
                .create_host_buffer_named(params.usage, params.len, name)
                .unwrap();
            Arc::new(Mutex::new(buffer))
        })
    }

    fn request_device_buffer_in(
        &self,
        location: Location,
        name: &str,
        params: DeviceBufferParams,
    ) -> Arc<DeviceBuffer> {
        self.request_in(location, name, params, |params, name| {
            let buffer = self
                .manager
                .device
                .create_device_buffer_named(params.usage, params.element_size, params.len, name)
                .unwrap();
            Arc::new(buffer)
        })
    }

    pub fn request_device_buffer(&self, name: &str, params: DeviceBufferParams) -> Arc<DeviceBuffer> {
        self.request_device_buffer_in(Location::Shared, name, params)
    }

    pub fn request_uniform_buffer_raw(
        &self,
        name: &str,
        data: &[u8],
        copy_cl: &mut CmdList,
    ) -> Arc<DeviceBuffer> {
        let len = data.len();

        let staging_buffer = self.request_host_buffer(
            &format!("{name}-staging"),
            HostBufferParams::new(BufferUsageFlags::TRANSFER_SRC, len as u64),
        );

        // Per slot as well, so a frame's uniforms never alias another in-flight frame's
        let device_buffer = self.request_device_buffer_in(
            Location::Slot,
            name,
            DeviceBufferParams::new(
                BufferUsageFlags::TRANSFER_DST | BufferUsageFlags::UNIFORM,
                1,
                len as u64,
            ),
        );

        let mut staging_buffer = staging_buffer.lock();
        staging_buffer.write(0, data);

        copy_cl.copy_buffer(&*staging_buffer, 0, &*device_buffer, 0, len as u64);
        copy_cl.barrier_buffer(
            PipelineStageFlags::TRANSFER,
            PipelineStageFlags::VERTEX_SHADER
                | PipelineStageFlags::PIXEL_SHADER
                | PipelineStageFlags::COMPUTE,
            &[device_buffer
                .barrier()
                .src_access_mask(AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(AccessFlags::SHADER_READ)],
        );

        device_buffer
    }

    pub fn request_uniform_buffer<T: UniformsBlock>(
        &self,
        name: &str,
        data: T,
        copy_cl: &mut CmdList,
    ) -> Arc<DeviceBuffer> {
        self.request_uniform_buffer_raw(name, data.as_raw(), copy_cl)
    }

    pub fn request_image(&self, name: &str, params: ImageParams) -> Arc<Image> {
        self.request(name, params, |params, name| {
            self.manager.device.create_image(params, name).unwrap()
        })
    }

    /// Per frame slot: descriptor sets are updated on the CPU while recording.
    pub fn request_descriptors(
        &self,
        name: &str,
        signature: &Arc<PipelineSignature>,
        set_layout_id: u32,
        num_descriptors: usize,
    ) -> Arc<OwnedDescriptorSets> {
        self.request_in(
            Location::Slot,
            name,
            (Arc::clone(signature), set_layout_id, num_descriptors),
            |(signature, set_layout_id, num_descriptors), name| {
                let mut pool = signature.create_pool(*set_layout_id, 1, name).unwrap();
                let sets = (0..*num_descriptors)
                    .map(|_| pool.alloc().unwrap())
                    .collect::<Vec<_>>();

                Arc::new(OwnedDescriptorSets { pool, sets })
            },
        )
    }
}

impl Drop for ResourceManagementScope<'_> {
    fn drop(&mut self) {
        let used_names = self.used_names.get_mut();

        // The previous frame may still use unused shared values, so retire them
        let mut shared = self.manager.shared.lock();
        let ResourceMap {
            res_params,
            resources,
        } = &mut *shared;
        let mut retired = self.manager.retired[self.slot].lock();
        for map in [res_params, resources] {
            retired.extend(
                map.extract_if(|name, _| !used_names.contains(name))
                    .map(|(_, v)| v),
            );
        }
        drop(retired);
        drop(shared);

        // Unused per-slot values were last used by the previous frame in this slot, which has finished
        let mut slot_map = self.manager.per_slot[self.slot].lock();
        slot_map.resources.retain(|name, _| used_names.contains(name));
        slot_map.res_params.retain(|name, _| used_names.contains(name));
    }
}

#[derive(Eq, PartialEq, Hash)]
pub struct CmdListParams {
    queue_type: QueueType,
    secondary: bool,
    count: usize,
}

impl CmdListParams {
    pub fn secondary(queue: QueueType) -> Self {
        Self {
            queue_type: queue,
            secondary: true,
            count: 1,
        }
    }

    pub fn with_count(mut self, count: usize) -> Self {
        self.count = count;
        self
    }
}

#[derive(Eq, PartialEq, Hash)]
pub struct HostBufferParams {
    usage: BufferUsageFlags,
    len: u64,
}

impl HostBufferParams {
    pub fn new(usage: BufferUsageFlags, len: u64) -> Self {
        Self { usage, len }
    }
}

#[derive(Eq, PartialEq, Hash)]
pub struct DeviceBufferParams {
    usage: BufferUsageFlags,
    element_size: u64,
    len: u64,
}

impl DeviceBufferParams {
    pub fn new(usage: BufferUsageFlags, element_size: u64, len: u64) -> Self {
        Self {
            usage,
            element_size,
            len,
        }
    }
}
