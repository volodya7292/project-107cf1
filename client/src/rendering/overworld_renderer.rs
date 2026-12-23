use crate::client::overworld::raw_cluster_mesher::{ClusterMeshBuilder, ClusterMeshes};
use crate::rendering::constants::{
    CLUSTER_FADE_IN_TIME, IMMEDIATE_MESH_UPDATE_RADIUS_SQ, MAX_IN_FLIGHT_MESH_BUILDS,
    MAX_MESH_UPDATES_PER_FRAME, MAX_REMOVALS_PER_FRAME,
};
use crate::resource_mapping::ResourceMapping;
use base::execution;
use base::execution::virtual_processor::{VirtualProcessor, VirtualTask};
use base::execution::{Task, default_queue};
use base::overworld::LoadedClusters;
use base::overworld::accessor::ClusterNeighbourhoodAccessor;
use base::overworld::cluster_part_set::{ClusterPartSet, part_idx_to_dir};
use base::overworld::orchestrator::OverworldUpdateResult;
use base::overworld::orchestrator::get_side_clusters;
use base::overworld::position::ClusterPos;
use base::overworld::raw_cluster::RawCluster;
use base::registry::Registry;
use common::glm::DVec3;
use common::parking_lot::Mutex;
use common::rayon::prelude::*;
use common::threading::SafeThreadPool;
use common::tokio::sync::Notify;
use common::types::{HashMap, HashSet};
use common::utils::smoothstep;
use common::{MO_ACQUIRE, MO_RELEASE, glm};
use engine::ecs::component::{MeshRenderConfigC, TransformC, UniformDataC, VertexMeshC};
use engine::module::main_renderer::{MainRenderer, VertexMeshObject};
use engine::module::scene::{ObjectEntityId, Scene};
use engine::vkw;
use entity_data::EntityId;
use smallvec::SmallVec;
use std::collections::hash_map;
use std::mem;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

pub struct OverworldRenderer {
    default_queue: Arc<SafeThreadPool>,
    device: Arc<vkw::Device>,
    cluster_opaque_mat_pipeline: u32,
    cluster_cutout_mat_pipeline: u32,
    registry: Arc<Registry>,
    resource_mapping: Arc<ResourceMapping>,
    loaded_clusters: LoadedClusters,
    root_entity: EntityId,

    to_remove: HashSet<ClusterPos>,
    to_build_meshes: HashMap<ClusterPos, ClusterPartSet>,
    to_update_meshes: Arc<Mutex<HashMap<ClusterPos, ClusterMeshes>>>,

    entities: HashMap<ClusterPos, ClusterEntities>,
    /// New clusters in `entities`, and for how many seconds each has been fading in.
    fading_in: HashMap<ClusterPos, f32>,
    r_clusters: HashMap<ClusterPos, RCluster>,
    last_stream_pos: DVec3,
}

#[derive(Default)]
struct BooleanFlag {
    event: Notify,
    value: AtomicBool,
}

impl BooleanFlag {
    fn signal(&self) {
        self.value.store(true, MO_RELEASE);
        self.event.notify_waiters();
    }

    async fn wait(&self) {
        loop {
            if self.value.load(MO_ACQUIRE) {
                return;
            }
            let mut notified = std::pin::pin!(self.event.notified());
            notified.as_mut().enable();
            if self.value.load(MO_ACQUIRE) {
                return;
            }
            notified.await;
        }
    }
}

struct PendingUpdate {
    pos: ClusterPos,
    dependencies: SmallVec<[Arc<BooleanFlag>; ClusterPartSet::NUM]>,
    finish_event: Arc<BooleanFlag>,
    to_update_meshes: Arc<Mutex<HashMap<ClusterPos, ClusterMeshes>>>,
    build_task: VirtualTask<Option<ClusterMeshes>>,
}

struct RCluster {
    build_mesh_task: Option<Task<()>>,
    finish_event: Arc<BooleanFlag>,
    /// It has had a mesh, even if an empty one: what is built there from now on does not fade in.
    known: bool,
}

/// Uniforms of `cluster.vert` after the model matrix.
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct ClusterUniforms {
    presence_opacity: f32,
}

#[derive(Default)]
struct ClusterEntities {
    opaque: ObjectEntityId<VertexMeshObject>,
    cutout: ObjectEntityId<VertexMeshObject>,
    translucent: ObjectEntityId<VertexMeshObject>,
}

impl ClusterEntities {
    fn remove(&self, scene: &mut Scene) {
        for object in self.all() {
            scene.remove_object(object);
        }
    }

    fn all(&self) -> [&ObjectEntityId<VertexMeshObject>; 3] {
        [&self.opaque, &self.cutout, &self.translucent]
    }

    fn set_presence_opacity(&self, scene: &mut Scene, presence_opacity: f32) {
        for object in self.all() {
            let uniforms = ClusterUniforms { presence_opacity };
            scene.object(object).get_mut::<UniformDataC>().copy_from(uniforms);
        }
    }
}

async fn build_cluster_mesh(update: PendingUpdate) {
    // 1. Perform the update
    let meshes = update.build_task.future().await;

    // 2. Notify others
    update.finish_event.signal();

    // 3. Wait for dependencies clusters to update
    for dep in &update.dependencies {
        dep.wait().await;
    }

    // 4. Commit the mesh
    if let Some(meshes) = meshes {
        update.to_update_meshes.lock().insert(update.pos, meshes);
    };
}

impl OverworldRenderer {
    pub fn new(
        device: Arc<vkw::Device>,
        cluster_opaque_mat_pipeline: u32,
        cluster_cutout_mat_pipeline: u32,
        registry: Arc<Registry>,
        resource_mapping: Arc<ResourceMapping>,
        loaded_clusters: LoadedClusters,
        root_entity: EntityId,
    ) -> Self {
        Self {
            default_queue: default_queue().unwrap(),
            device,
            cluster_opaque_mat_pipeline,
            cluster_cutout_mat_pipeline,
            registry,
            resource_mapping,
            loaded_clusters,
            root_entity,
            to_remove: HashSet::with_capacity(8192),
            to_build_meshes: HashMap::with_capacity(8192),
            to_update_meshes: Arc::new(Mutex::new(HashMap::with_capacity(1024))),
            entities: HashMap::with_capacity(8192),
            fading_in: HashMap::with_capacity(1024),
            r_clusters: HashMap::with_capacity(8192),
            last_stream_pos: DVec3::zeros(),
        }
    }

    pub fn manage_changes(&mut self, overworld_update: &OverworldUpdateResult) {
        // Handle new clusters
        for pos in &overworld_update.new_clusters {
            self.r_clusters.insert(
                *pos,
                RCluster {
                    build_mesh_task: None,
                    finish_event: Default::default(),
                    known: false,
                },
            );
            self.to_remove.remove(pos);
        }

        let to_remove_iter = overworld_update.removed_clusters.iter();

        // Handle removed clusters
        for pos in to_remove_iter.clone() {
            let mut r_cl = self.r_clusters.remove(pos).unwrap();
            if let Some(task) = r_cl.build_mesh_task.take() {
                task.cancel();
            }
            r_cl.finish_event.signal();

            self.to_remove.insert(*pos);
            self.to_build_meshes.remove(pos);
        }

        // Nearby clusters must be updated if the central cluster is removed
        for pos in to_remove_iter {
            for rel_pos in get_side_clusters(pos) {
                if !self.r_clusters.contains_key(&rel_pos) {
                    continue;
                }
                if let hash_map::Entry::Vacant(e) = self.to_build_meshes.entry(rel_pos) {
                    e.insert(ClusterPartSet::NONE);
                }
            }
        }
    }

    pub fn update(&mut self, stream_pos: DVec3, overworld_update: &OverworldUpdateResult) {
        self.manage_changes(overworld_update);
        self.last_stream_pos = stream_pos;

        let o_clusters = self.loaded_clusters.read();

        // 1. Accumulate updates
        for (pos, parts) in &overworld_update.dirty_clusters_parts {
            let curr_parts = self.to_build_meshes.entry(*pos).or_default();
            *curr_parts |= *parts;
        }

        // 2. Collect dependent clusters, meshes of which may have been affected by changes of this cluster
        for (pos, parts) in &overworld_update.dirty_clusters_parts {
            for part_idx in parts.border_parts() {
                let dir = part_idx_to_dir(part_idx);
                let rel_pos = pos.offset_i32(&dir);

                if !o_clusters
                    .get(&rel_pos)
                    .is_some_and(|o_cluster| o_cluster.state().is_loaded())
                {
                    continue;
                }

                if let hash_map::Entry::Vacant(e) = self.to_build_meshes.entry(rel_pos) {
                    e.insert(ClusterPartSet::NONE);
                }
            }
        }

        // 3. Collect cluster meshes ready to build
        let half_cluster = RawCluster::SIZE as i64 / 2;
        let dist_sq_3d = |pos: &ClusterPos| -> f64 {
            let center: DVec3 = glm::convert(pos.get().add_scalar(half_cluster));
            glm::distance2(&center, &stream_pos)
        };

        let mut active_builds: usize = 0;
        for r_cl in self.r_clusters.values_mut() {
            if let Some(task) = r_cl.build_mesh_task.as_ref() {
                if task.is_finished() {
                    r_cl.build_mesh_task = None;
                    r_cl.finish_event = Default::default();
                } else {
                    active_builds += 1;
                }
            }
        }

        let mut sorted_build_positions: Vec<(ClusterPos, f64)> = self
            .to_build_meshes
            .keys()
            .filter(|pos| {
                let r_cl = self.r_clusters.get(*pos).unwrap();
                if r_cl.build_mesh_task.is_some() {
                    return false;
                }

                // If any neighbour is not loaded yet, do not build the mesh of this cluster
                if get_side_clusters(pos)
                    .iter()
                    .any(|rel_pos| o_clusters.get(rel_pos).map_or(false, |v| !v.state().is_loaded()))
                {
                    return false;
                }

                true
            })
            .map(|pos| (*pos, dist_sq_3d(pos)))
            .collect();

        // Sort strictly nearest-first in 3D from observer
        sorted_build_positions.par_sort_unstable_by(|a, b| a.1.total_cmp(&b.1));

        // Bound in-flight mesh builds so newly-near clusters never wait behind a huge far backlog,
        // while always allowing immediate nearby updates (e.g. block break/place) through.
        let budget = MAX_IN_FLIGHT_MESH_BUILDS.saturating_sub(active_builds);
        let immediate_count = sorted_build_positions
            .iter()
            .take_while(|(_, d2)| *d2 <= IMMEDIATE_MESH_UPDATE_RADIUS_SQ)
            .count();
        sorted_build_positions.truncate(immediate_count.max(budget));

        let to_build_meshes: HashSet<ClusterPos> = sorted_build_positions.iter().map(|(p, _)| *p).collect();

        // 4. Schedule new updates
        if !sorted_build_positions.is_empty() {
            let build_processor = VirtualProcessor::new(&self.default_queue);

            for (pos, _) in &sorted_build_positions {
                let r_cl = self.r_clusters.get(pos).unwrap();

                let deps: SmallVec<[ClusterPos; ClusterPartSet::NUM]> = get_side_clusters(pos)
                    .into_iter()
                    .filter(|v| to_build_meshes.contains(v))
                    .collect();

                let build_task = {
                    let registry = self.registry.clone();
                    let loaded_clusters = self.loaded_clusters.clone();
                    let pos = *pos;
                    let res_map = self.resource_mapping.clone();
                    let device = self.device.clone();

                    build_processor.spawn(move || {
                        let accessor = ClusterNeighbourhoodAccessor::new(registry, &loaded_clusters, pos);
                        accessor
                            .is_center_available()
                            .then(|| accessor.build_mesh(&device, &res_map))
                    })
                };

                let update_info = PendingUpdate {
                    pos: *pos,
                    dependencies: deps
                        .iter()
                        .map(|v| Arc::clone(&self.r_clusters[v].finish_event))
                        .collect(),
                    finish_event: Arc::clone(&r_cl.finish_event),
                    to_update_meshes: Arc::clone(&self.to_update_meshes),
                    build_task,
                };

                let build_mesh_task = execution::spawn_coroutine(build_cluster_mesh(update_info));

                let r_cl = self.r_clusters.get_mut(pos).unwrap();
                r_cl.build_mesh_task = Some(build_mesh_task);
            }
            build_processor.detach();

            // Remove scheduled clusters
            self.to_build_meshes
                .retain(|pos, _| !to_build_meshes.contains(pos));
        }
    }

    /// Cluster meshes that are waiting to be built, being built, not in the scene or not fully
    /// visible yet.
    pub fn pending_meshes(&self) -> usize {
        let building = self
            .r_clusters
            .values()
            .filter(|cluster| {
                cluster
                    .build_mesh_task
                    .as_ref()
                    .is_some_and(|task| !task.is_finished())
            })
            .count();
        self.to_build_meshes.len() + building + self.to_update_meshes.lock().len() + self.fading_in.len()
    }

    /// New clusters fade in from when all their meshes are on the GPU.
    fn update_fading(&mut self, scene: &mut Scene, renderer: &MainRenderer, delta_time: f32) {
        self.fading_in.retain(|pos, elapsed| {
            let Some(entities) = self.entities.get(pos) else {
                return false;
            };
            if entities.all().iter().all(|object| renderer.has_mesh(object)) {
                *elapsed += delta_time;
                let presence_opacity = smoothstep((*elapsed / CLUSTER_FADE_IN_TIME).min(1.0));
                entities.set_presence_opacity(scene, presence_opacity);
            }
            *elapsed < CLUSTER_FADE_IN_TIME
        });
    }

    pub fn update_scene(&mut self, scene: &mut Scene, renderer: &MainRenderer, delta_time: f32) {
        self.update_fading(scene, renderer, delta_time);

        let mut to_update_mesh = self.to_update_meshes.lock();

        // Remove objects (budgeted per frame to avoid p99 spikes)
        let removals: SmallVec<[ClusterPos; MAX_REMOVALS_PER_FRAME]> = self
            .to_remove
            .iter()
            .take(MAX_REMOVALS_PER_FRAME)
            .copied()
            .collect();
        for pos in removals {
            self.to_remove.remove(&pos);
            if let Some(entities) = self.entities.remove(&pos) {
                entities.remove(scene);
            }
            to_update_mesh.remove(&pos);
        }

        // 1. Drain empty ready meshes immediately so invisible air/underground clusters
        // never consume the visible per-frame upload budget.
        let mut empty_keys: Vec<ClusterPos> = Vec::new();
        let mut non_empty: Vec<(ClusterPos, f64)> = Vec::new();
        let half_cluster = RawCluster::SIZE as i64 / 2;
        let stream_pos = self.last_stream_pos;

        for (pos, meshes) in to_update_mesh.iter() {
            if meshes.is_empty() {
                empty_keys.push(*pos);
            } else {
                let center: DVec3 = glm::convert(pos.get().add_scalar(half_cluster));
                non_empty.push((*pos, glm::distance2(&center, &stream_pos)));
            }
        }
        for pos in empty_keys {
            to_update_mesh.remove(&pos);
            if let Some(r_cl) = self.r_clusters.get_mut(&pos) {
                r_cl.known = true;
            }
            if let Some(entities) = self.entities.remove(&pos) {
                entities.remove(scene);
            }
        }

        // 2. Upload the nearest non-empty cluster meshes first (budgeted per frame to smooth frame pacing)
        if non_empty.len() > MAX_MESH_UPDATES_PER_FRAME {
            non_empty.select_nth_unstable_by(MAX_MESH_UPDATES_PER_FRAME, |a, b| a.1.total_cmp(&b.1));
            non_empty.truncate(MAX_MESH_UPDATES_PER_FRAME);
        }
        non_empty.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));

        for (pos, _) in non_empty {
            let Some(meshes) = to_update_mesh.remove(&pos) else {
                continue;
            };

            let is_new = self
                .r_clusters
                .get_mut(&pos)
                .is_some_and(|r_cl| !mem::replace(&mut r_cl.known, true));
            let entities = self.entities.entry(pos).or_insert_with(|| {
                let transform_comp = TransformC::new().with_position(glm::convert(*pos.get()));
                let render_config_opaque = MeshRenderConfigC::new(self.cluster_opaque_mat_pipeline, false);
                let render_config_cutout = MeshRenderConfigC::new(self.cluster_cutout_mat_pipeline, false);
                let render_config_translucent =
                    MeshRenderConfigC::new(self.cluster_opaque_mat_pipeline, true);
                let mut add = |config| {
                    scene
                        .add_object(
                            Some(self.root_entity),
                            VertexMeshObject::new(transform_comp, config, Default::default()),
                        )
                        .unwrap()
                };

                let entities = ClusterEntities {
                    opaque: add(render_config_opaque),
                    cutout: add(render_config_cutout),
                    translucent: add(render_config_translucent),
                };
                if is_new {
                    self.fading_in.insert(pos, 0.0);
                } else {
                    entities.set_presence_opacity(scene, 1.0);
                }
                entities
            });

            for (object, mesh) in [
                (&entities.opaque, &meshes.opaque),
                (&entities.cutout, &meshes.cutout),
                (&entities.translucent, &meshes.translucent),
            ] {
                *scene.object(object).get_mut::<VertexMeshC>() = VertexMeshC::new(&mesh.raw());
            }
        }
    }

    pub fn cleanup_everything(&mut self, scene: &mut Scene) {
        for entities in self.entities.values() {
            entities.remove(scene);
        }
    }
}
