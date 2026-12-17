use crate::ecs::component::internal::HierarchyCacheC;
use crate::module::main_renderer::frame_ring::FrameToken;
use crate::module::main_renderer::mesh_streamer::MeshStreamer;
use common::glm;
use common::glm::Vec3;
use entity_data::{SystemAccess, SystemHandler};
use std::time::Instant;
use vk_wrapper::Device;

/// Starts the transfer of the queued meshes nearest to the camera.
pub(crate) struct MeshUpload<'a> {
    pub device: &'a Device,
    pub frame: &'a FrameToken,
    pub meshes: &'a mut MeshStreamer,
    pub camera_pos: Vec3,
    pub run_time: f64,
}

impl SystemHandler for MeshUpload<'_> {
    fn run(&mut self, data: SystemAccess) {
        let t0 = Instant::now();
        let transforms = data.component::<HierarchyCacheC>();

        self.meshes.upload(self.device, self.frame, |entity| {
            transforms.get(entity).map_or(f32::MAX, |transform| {
                (glm::convert::<_, Vec3>(transform.position) - self.camera_pos).magnitude_squared()
            })
        });

        self.run_time = (Instant::now() - t0).as_secs_f64();
    }
}
