use crate::ecs::component::VertexMeshC;
use crate::module::main_renderer::frame_ring::ReleaseQueue;
use crate::module::main_renderer::mesh_streamer::MeshStreamer;
use crate::module::main_renderer::upload::BufferUpdate;
use crate::module::scene::change_manager::{ChangeType, ComponentChange};
use entity_data::{SystemAccess, SystemHandler};
use std::sync::Arc;
use std::time::Instant;

/// Feeds vertex mesh changes to the mesh streamer and commits the meshes that arrived this frame.
pub(crate) struct VertexMeshCompEvents<'a> {
    pub component_changes: Vec<ComponentChange>,
    pub meshes: &'a mut MeshStreamer,
    /// Staging copies of immediate meshes.
    pub buffer_updates: Vec<BufferUpdate>,
    /// Removed and replaced meshes may still be read by a frame in flight.
    pub retired: &'a ReleaseQueue,
    pub run_time: f64,
}

impl SystemHandler for VertexMeshCompEvents<'_> {
    fn run(&mut self, data: SystemAccess) {
        let t0 = Instant::now();
        let vertex_mesh_comps = data.component::<VertexMeshC>();

        for change in &self.component_changes {
            let entity = change.entity();

            if change.ty() == ChangeType::Removed {
                self.meshes.remove(entity, self.retired);
            } else if let Some(comp) = vertex_mesh_comps.get(entity) {
                self.meshes
                    .set(*entity, Arc::clone(&comp.raw_mesh), comp.load_immediate);
            }
        }

        self.meshes.commit(
            |entity| vertex_mesh_comps.contains(entity),
            self.retired,
            &mut self.buffer_updates,
        );

        self.run_time = (Instant::now() - t0).as_secs_f64();
    }
}
