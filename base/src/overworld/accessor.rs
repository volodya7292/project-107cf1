use crate::overworld::facing::Facing;
use crate::overworld::light_state::LightLevel;
use crate::overworld::liquid_state::LiquidState;
use crate::overworld::position::{BlockPos, ClusterPos, RelativeBlockPos};
use crate::overworld::raw_cluster::{BlockData, BlockDataImpl, BlockDataMut, LightType};
use crate::overworld::{ClusterState, LoadedClusters, OverworldCluster, TrackingCluster};
use crate::registry::Registry;
use common::glm::TVec3;
use common::nd_range::NDRange;
use common::parking_lot::RawRwLock;
use common::parking_lot::lock_api::{ArcRwLockReadGuard, ArcRwLockUpgradableReadGuard, ArcRwLockWriteGuard};
use common::types::Bool;
use common::types::{HashMap, HashSet};
use common::{MO_RELAXED, glm};
use entity_data::EntityStorage;
use glm::{DVec3, I64Vec3};
use lazy_static::lazy_static;
use std::collections::hash_map;
use std::sync::Arc;

lazy_static! {
    static ref EMPTY_BLOCK_STORAGE: EntityStorage = EntityStorage::new();
}

pub enum AccessGuard {
    Read(ArcRwLockReadGuard<RawRwLock, ClusterState>),
    Write(ArcRwLockWriteGuard<RawRwLock, ClusterState>),
}

impl AccessGuard {
    /// Returns cluster for the specified global block position.
    /// Returns `None` if the cluster is offloaded.
    #[inline]
    pub fn cluster(&self) -> &TrackingCluster {
        match self {
            Self::Read(g) => g.unwrap(),
            Self::Write(g) => g.unwrap(),
        }
    }

    /// Returns cluster for the specified global block position.
    /// Returns `None` if the cluster is offloaded.
    #[inline]
    pub fn cluster_mut(&mut self) -> &mut TrackingCluster {
        match self {
            Self::Write(g) => g.unwrap_mut(),
            _ => unreachable!(),
        }
    }
}

pub struct ClustersAccessorCache {
    loaded_clusters: LoadedClusters,
    clusters_cache: HashMap<ClusterPos, AccessGuard>,
    /// Clusters already marked as [`OverworldCluster::dirty`] through this cache.
    marked_dirty: HashSet<ClusterPos>,
}

fn read_access_cluster(o_cluster: &OverworldCluster) -> Option<AccessGuard> {
    let mut t_cluster = o_cluster.cluster.upgradable_read_arc();
    if t_cluster.is_initial() {
        return None;
    }
    if t_cluster.is_compressed() {
        let mut t_cluster_write = ArcRwLockUpgradableReadGuard::upgrade(t_cluster);
        t_cluster_write.decompress();
        t_cluster = ArcRwLockWriteGuard::downgrade_to_upgradable(t_cluster_write);
    }
    t_cluster.unwrap().update_used_time();

    Some(AccessGuard::Read(ArcRwLockUpgradableReadGuard::downgrade(
        t_cluster,
    )))
}

impl ClustersAccessorCache {
    pub fn new(loaded_clusters: LoadedClusters) -> Self {
        Self {
            loaded_clusters,
            clusters_cache: HashMap::with_capacity(32),
            marked_dirty: HashSet::with_capacity(8),
        }
    }

    /// Tells the orchestrator that the cluster changed (see [`OverworldCluster::dirty`]).
    fn mark_dirty(&mut self, cluster_pos: &ClusterPos) {
        if !self.marked_dirty.insert(*cluster_pos) {
            return;
        }
        if let Some(o_cluster) = self.loaded_clusters.read().get(cluster_pos) {
            o_cluster.dirty.store(true, MO_RELAXED);
        }
    }

    /// Returns `None` if the cluster is not loaded yet.
    pub fn access_cluster(&mut self, cluster_pos: &ClusterPos) -> Option<&AccessGuard> {
        match self.clusters_cache.entry(*cluster_pos) {
            hash_map::Entry::Occupied(e) => Some(e.into_mut()),
            hash_map::Entry::Vacant(e) => {
                let clusters = self.loaded_clusters.read();
                let o_cluster = clusters.get(cluster_pos)?;
                let guard = read_access_cluster(o_cluster)?;
                Some(e.insert(guard))
            }
        }
    }

    /// Returns `None` if the cluster is not loaded yet.
    pub fn access_cluster_mut(&mut self, cluster_pos: &ClusterPos) -> Option<&mut AccessGuard> {
        match self.clusters_cache.entry(*cluster_pos) {
            hash_map::Entry::Occupied(mut guard) => {
                if let AccessGuard::Write(_) = guard.get() {
                    return Some(guard.into_mut());
                }

                replace_with::replace_with_or_abort(guard.get_mut(), |v| {
                    let AccessGuard::Read(read_guard) = v else {
                        unreachable!()
                    };

                    let rwlock = Arc::clone(ArcRwLockReadGuard::rwlock(&read_guard));
                    drop(read_guard);

                    AccessGuard::Write(rwlock.write_arc())
                });

                if let AccessGuard::Write(t_cluster) = guard.get_mut() {
                    if t_cluster.is_initial() {
                        guard.remove();
                        return None;
                    }
                    if t_cluster.is_compressed() {
                        t_cluster.decompress();
                    }
                };

                Some(guard.into_mut())
            }
            hash_map::Entry::Vacant(e) => {
                let clusters = self.loaded_clusters.read();
                let o_cluster = clusters.get(cluster_pos)?;
                let state = o_cluster.state();

                if !state.is_loaded() {
                    return None;
                }

                let mut t_cluster = o_cluster.cluster.write_arc();
                if t_cluster.is_initial() {
                    return None;
                }
                if t_cluster.is_compressed() {
                    t_cluster.decompress();
                }

                t_cluster.unwrap().update_used_time();
                Some(e.insert(AccessGuard::Write(t_cluster)))
            }
        }
    }
}

pub trait ReadOnlyOverworldAccessorImpl {
    /// Returns block data or `None` if the respective cluster is not loaded
    fn get_block(&mut self, pos: &BlockPos) -> Option<BlockData<'_>>;

    /// Returns intersection facing and position of the block that specified ray intersect.
    fn get_block_at_ray(
        &mut self,
        ray_origin: &DVec3,
        ray_dir: &DVec3,
        max_ray_length: f64,
    ) -> Option<(BlockPos, Facing)>;
}

pub struct OverworldAccessor {
    registry: Arc<Registry>,
    cache: ClustersAccessorCache,
}

impl ReadOnlyOverworldAccessorImpl for OverworldAccessor {
    /// Returns block data or `None` if the respective cluster is not loaded
    fn get_block(&mut self, pos: &BlockPos) -> Option<BlockData<'_>> {
        self.cache
            .access_cluster(&pos.cluster_pos())
            .map(|access| access.cluster().raw.get(&pos.cluster_block_pos()))
    }

    /// Returns intersection facing and position of the block that specified ray intersect.
    fn get_block_at_ray(
        &mut self,
        ray_origin: &DVec3,
        ray_dir: &DVec3,
        max_ray_length: f64,
    ) -> Option<(BlockPos, Facing)> {
        assert!(ray_dir.magnitude_squared() > 0.0);

        let registry = Arc::clone(&self.registry);
        let step = ray_dir.map(|v| v.signum());
        let step_dt = step.component_div(ray_dir);

        let curr_origin = *ray_origin;
        let mut curr_block_pos = glm::floor(ray_origin);
        let mut dt = curr_block_pos.zip_zip_map(&curr_origin, ray_dir, |pos, origin, dir| {
            (pos + (dir > 0.0).into_f64() - origin) / dir
        });
        let mut t = 0.0;

        loop {
            let curr_block_upos = BlockPos::from_f64(&curr_block_pos);
            let curr_block = self.get_block(&curr_block_upos);

            if let Some(data) = &curr_block {
                let block = registry.get_block(data.block_id()).unwrap();

                if !block.is_model_invisible() {
                    let model = registry.get_block_model(block.model_id()).unwrap();
                    let mut closest_inter = None;
                    let mut min_length = f64::MAX;

                    for aabb in model.collision_boxes(data) {
                        if let Some(inter) = aabb
                            .translate(&curr_block_pos)
                            .ray_intersection(ray_origin, ray_dir)
                        {
                            let len = (inter.point() - ray_origin).magnitude();

                            if len < min_length {
                                min_length = len;
                                closest_inter = Some(inter);
                            }
                        }
                    }

                    // The ray goes on where it misses the boxes of the block
                    if let Some(inter) = closest_inter {
                        return (min_length <= max_ray_length).then(|| (curr_block_upos, inter.facing()));
                    }
                }
            } else {
                return None;
            }

            let min_i = dt.imin();
            curr_block_pos[min_i] += step[min_i];
            t += dt[min_i];
            dt.add_scalar_mut(-dt[min_i]);
            dt[min_i] += step_dt[min_i];

            if t > max_ray_length {
                return None;
            }
        }
    }
}

impl OverworldAccessor {
    pub fn new(registry: Arc<Registry>, loaded_clusters: LoadedClusters) -> Self {
        Self {
            registry,
            cache: ClustersAccessorCache::new(loaded_clusters),
        }
    }

    pub fn into_read_only(self) -> ReadOnlyOverworldAccessor {
        ReadOnlyOverworldAccessor { inner: self }
    }

    pub fn registry(&self) -> &Arc<Registry> {
        &self.registry
    }

    pub fn cache_mut(&mut self) -> &mut ClustersAccessorCache {
        &mut self.cache
    }

    /// Changes the block at `pos` if its cluster is loaded; `change` tells what it changed.
    /// Returns `false` if the cluster is not loaded.
    fn modify_block<F: FnOnce(&mut BlockDataMut) -> BlockChange>(
        &mut self,
        pos: &BlockPos,
        change: F,
    ) -> bool {
        let cluster_pos = pos.cluster_pos();
        let Some(access) = self.cache.access_cluster_mut(&cluster_pos) else {
            return false;
        };
        let cluster = access.cluster_mut();
        let cluster_block_pos = pos.cluster_block_pos();
        let mut data = cluster.raw.get_mut(&cluster_block_pos);

        let change = change(&mut data);
        let active = data.active();

        match change {
            BlockChange::None => return true,
            BlockChange::Hidden => {}
            BlockChange::Visible => {
                cluster.mesh_changes.set_from_block_pos(&cluster_block_pos);
            }
        }
        cluster.active_cells.set(cluster_block_pos.index(), active);
        self.cache.mark_dirty(&cluster_pos);
        true
    }

    /// Returns `false` if the respective cluster is not loaded
    pub fn update_block<F: FnOnce(&mut BlockDataMut)>(&mut self, pos: &BlockPos, update_fn: F) -> bool {
        self.modify_block(pos, |data| {
            update_fn(data);
            BlockChange::Visible
        })
    }

    /// Activates or deactivates the cell if the respective cluster is loaded.
    pub fn set_active(&mut self, pos: &BlockPos, active: bool) {
        self.modify_block(pos, |data| {
            if data.active() == active {
                return BlockChange::None;
            }
            *data.active_mut() = active;
            BlockChange::Hidden
        });
    }

    /// Sets liquid state if the respective cluster is loaded. Activates the cell if the liquid is a source.
    pub fn set_liquid_state(&mut self, pos: &BlockPos, liquid: LiquidState) {
        self.modify_block(pos, |data| {
            let changed = *data.liquid_state() != liquid;
            let activated = !data.active();

            *data.liquid_state_mut() = liquid;
            // The liquid must spread or vanish
            *data.active_mut() = true;

            BlockChange::of(changed, activated)
        });
    }

    /// Sets light level if the respective cluster is loaded
    pub fn set_light_source(&mut self, pos: &BlockPos, light_level: LightLevel, ty: LightType) {
        self.modify_block(pos, |data| {
            let changed = data.raw_light_source() != light_level || data.light_source_type() != ty;
            let activated = !data.active();

            *data.raw_light_source_mut() = light_level;
            *data.light_source_type_mut() = ty;
            // The light must spread or vanish
            *data.active_mut() = true;

            BlockChange::of(changed, activated)
        });
    }

    /// Sets light level if the respective cluster is loaded
    pub fn set_light_state(&mut self, pos: &BlockPos, light_level: LightLevel, ty: LightType) {
        self.modify_block(pos, |data| {
            let state = match ty {
                LightType::Regular => data.regular_light_state_mut(),
                LightType::Sky => data.sky_light_state_mut(),
            };
            if *state == light_level {
                return BlockChange::None;
            }
            *state = light_level;
            BlockChange::Visible
        });
    }
}

/// What a change of a block changed.
enum BlockChange {
    None,
    /// Only saved state that meshes don't show, like the activity of the cell
    Hidden,
    Visible,
}

impl BlockChange {
    fn of(visible_changed: bool, hidden_changed: bool) -> Self {
        if visible_changed {
            Self::Visible
        } else if hidden_changed {
            Self::Hidden
        } else {
            Self::None
        }
    }
}

pub struct ReadOnlyOverworldAccessor {
    inner: OverworldAccessor,
}

impl ReadOnlyOverworldAccessorImpl for ReadOnlyOverworldAccessor {
    fn get_block(&mut self, pos: &BlockPos) -> Option<BlockData<'_>> {
        self.inner.get_block(pos)
    }

    fn get_block_at_ray(
        &mut self,
        ray_origin: &DVec3,
        ray_dir: &DVec3,
        max_ray_length: f64,
    ) -> Option<(BlockPos, Facing)> {
        self.inner.get_block_at_ray(ray_origin, ray_dir, max_ray_length)
    }
}

pub struct ClusterNeighbourhoodAccessor {
    registry: Arc<Registry>,
    neighbours: [Option<AccessGuard>; 3 * 3 * 3],
}

impl ClusterNeighbourhoodAccessor {
    pub fn new(registry: Arc<Registry>, loaded_clusters: &LoadedClusters, pos: ClusterPos) -> Self {
        let o_clusters = loaded_clusters.read();

        let neighbours: Vec<_> = NDRange::of_size(TVec3::from_element(3))
            .into_iter()
            .map(|offset| {
                let offset: I64Vec3 = glm::convert(offset);
                let rel_pos = pos.offset(&offset).offset(&I64Vec3::from_element(-1));
                let o_cluster = o_clusters.get(&rel_pos)?;
                read_access_cluster(o_cluster)
            })
            .collect();

        Self {
            registry,
            neighbours: neighbours.try_into().ok().unwrap(),
        }
    }

    pub fn registry(&self) -> &Arc<Registry> {
        &self.registry
    }

    pub fn is_center_available(&self) -> bool {
        let center = self.neighbours[1 * 9 + 1 * 3 + 1].as_ref();
        center.is_some()
    }

    pub fn get_block(&self, pos: &RelativeBlockPos) -> Option<BlockData<'_>> {
        let neighbour_pos = pos.cluster_idx();

        let access = self.neighbours[neighbour_pos].as_ref()?;
        let t_cluster = access.cluster();

        let cluster_block_pos = pos.cluster_block_pos();
        Some(t_cluster.raw.get(&cluster_block_pos))
    }
}
