pub mod aabb;

use crate::overworld::Overworld;
use crate::overworld::accessor::ReadOnlyOverworldAccessorImpl;
use crate::overworld::position::BlockPos;
use crate::overworld::raw_cluster::BlockDataImpl;
use aabb::AABB;
use approx::AbsDiffEq;
use common::glm;
use common::glm::{DVec3, I64Vec3, Vec3};

pub const MOTION_EPSILON: f64 = 1e-10;
pub const G_ACCEL: f64 = 26.0;
/// How high walking objects step up without a jump, lowest first.
pub const STEP_HEIGHTS: [f64; 2] = [0.5, 1.0];

pub fn calc_force(mass: f32, accel: Vec3) -> Vec3 {
    accel * mass
}

pub fn calc_acceleration(forces: Vec3, object_mass: f32) -> Vec3 {
    forces / object_mass
}

pub fn collision_delta_many2one(aabbs: &[AABB], other: &AABB, resolve_direction: &DVec3) -> DVec3 {
    if aabbs.is_empty() {
        return DVec3::zeros();
    }

    let deltas: Vec<_> = aabbs
        .iter()
        .map(|aabb| aabb.collision_delta(other, resolve_direction))
        .collect();

    let positive_delta = deltas
        .iter()
        .map(|v| v.sup(&DVec3::zeros()))
        .fold(DVec3::zeros(), |total_delta, delta| total_delta.sup(&delta));

    let negative_delta = deltas
        .iter()
        .map(|v| v.inf(&DVec3::zeros()))
        .fold(DVec3::zeros(), |total_delta, delta| total_delta.inf(&delta));

    positive_delta + negative_delta
}

impl Overworld {
    /// If collisions can't be resolved, applies resolutions for each collider
    /// effectively averaging all resolutions. Returns new object position.
    /// This resolution may be unstable (the object at new position may collide with other objects).
    pub fn resolve_collisions_fairly(
        &self,
        curr_object_pos: DVec3,
        motion_delta: DVec3,
        object_aabb: &AABB,
    ) -> DVec3 {
        let aabb_in_full_motion = object_aabb.combine(&object_aabb.translate(&motion_delta));
        let global_motion_aabb = aabb_in_full_motion.translate(&curr_object_pos);

        // Use motion_aabb to account for extreme motion deltas to prevent 'tunneling'
        let start: I64Vec3 = glm::convert_unchecked(glm::floor(global_motion_aabb.min()));
        let size: I64Vec3 = glm::convert_unchecked(glm::ceil(&global_motion_aabb.size()).add_scalar(1.0));

        let reg = self.main_registry().registry();
        let mut access = self.access();
        let mut blocks_aabbs = Vec::<AABB>::with_capacity((size.x * size.y * size.z) as usize * 2);

        for x in 0..size.x {
            for y in 0..size.y {
                for z in 0..size.z {
                    let pos = start + I64Vec3::new(x, y, z);

                    let Some(entry) = access.get_block(&BlockPos(pos)) else {
                        continue;
                    };

                    let block_id = entry.block_id();
                    let block = reg.get_block(block_id).unwrap();

                    if let Some(model) = reg.get_block_model(block.model_id()) {
                        let offset: DVec3 = glm::convert(pos);
                        blocks_aabbs.extend(model.collision_boxes(&entry).map(|v| v.translate(&offset)));
                    }
                }
            }
        }

        let mut new_object_pos = curr_object_pos;

        // Resolve collisions per axis sequentially (Y first, then X, then Z), updating the
        // swept AABB from the *current* resolved position after each axis so wall/corner
        // contacts never create phantom Y collisions that cancel jumps or block ledge climbs.
        if motion_delta.y != 0.0 {
            let y_start = object_aabb.translate(&new_object_pos);
            new_object_pos.y += motion_delta.y;
            let in_motion_aabb = y_start.combine(&object_aabb.translate(&new_object_pos));
            let res_dir = DVec3::new(0.0, -motion_delta.y, 0.0);
            new_object_pos.y -= collision_delta_many2one(&blocks_aabbs, &in_motion_aabb, &res_dir).y;
        }

        if motion_delta.x != 0.0 {
            let x_start = object_aabb.translate(&new_object_pos);
            new_object_pos.x += motion_delta.x;
            let in_motion_aabb = x_start.combine(&object_aabb.translate(&new_object_pos));
            let res_dir = DVec3::new(-motion_delta.x, 0.0, 0.0);
            new_object_pos.x -= collision_delta_many2one(&blocks_aabbs, &in_motion_aabb, &res_dir).x;
        }

        if motion_delta.z != 0.0 {
            let z_start = object_aabb.translate(&new_object_pos);
            new_object_pos.z += motion_delta.z;
            let in_motion_aabb = z_start.combine(&object_aabb.translate(&new_object_pos));
            let res_dir = DVec3::new(0.0, 0.0, -motion_delta.z);
            new_object_pos.z -= collision_delta_many2one(&blocks_aabbs, &in_motion_aabb, &res_dir).z;
        }

        // If motion_delta is zero (stability check), resolve any residual overlap on all axes
        if motion_delta == DVec3::zeros() {
            let curr_aabb = object_aabb.translate(&new_object_pos);
            new_object_pos -= collision_delta_many2one(&blocks_aabbs, &curr_aabb, &DVec3::zeros());
        }

        new_object_pos
    }

    /// Resolves collisions cleanly per axis without letting an X/Z corner rollback cancel a valid Y jump.
    pub fn try_resolve_collisions(
        &self,
        curr_object_pos: DVec3,
        motion_delta: DVec3,
        object_aabb: &AABB,
    ) -> DVec3 {
        let new_pos = self.resolve_collisions_fairly(curr_object_pos, motion_delta, object_aabb);
        let new_pos2 = self.resolve_collisions_fairly(new_pos, DVec3::zeros(), object_aabb);

        if new_pos.abs_diff_eq(&new_pos2, MOTION_EPSILON * 10.0) {
            return new_pos;
        }

        // Fallback: preserve vertical (Y) motion even if horizontal corner contact is unresolvable
        let y_only = self.resolve_collisions_fairly(
            curr_object_pos,
            DVec3::new(0.0, motion_delta.y, 0.0),
            object_aabb,
        );
        let y_check = self.resolve_collisions_fairly(y_only, DVec3::zeros(), object_aabb);
        if y_only.abs_diff_eq(&y_check, MOTION_EPSILON * 10.0) {
            y_only
        } else {
            curr_object_pos
        }
    }

    /// Like [`Self::try_resolve_collisions`] for an object that stands on the ground: where something
    /// is in its way that is not higher than one of [`STEP_HEIGHTS`], it steps onto it. Returns the
    /// new position and how far the object stepped up.
    pub fn walk(&self, curr_object_pos: DVec3, motion_delta: DVec3, object_aabb: &AABB) -> (DVec3, f64) {
        /// Share of the motion that counts as a difference.
        const TOLERANCE: f64 = 1e-6;

        let straight = self.try_resolve_collisions(curr_object_pos, motion_delta, object_aabb);
        let motion_xz = DVec3::new(motion_delta.x, 0.0, motion_delta.z);
        let wanted = motion_xz.norm_squared();
        let advance = |pos: DVec3| (pos - curr_object_pos).dot(&motion_xz);
        if motion_delta.y > 0.0 || wanted == 0.0 || advance(straight) >= wanted * (1.0 - TOLERANCE) {
            return (straight, 0.0);
        }

        for height in STEP_HEIGHTS {
            let up = DVec3::new(0.0, height, 0.0);
            let raised = self.try_resolve_collisions(curr_object_pos, up, object_aabb);
            if raised.y - curr_object_pos.y < height * (1.0 - TOLERANCE) {
                break; // Something is above
            }
            let ahead = self.try_resolve_collisions(raised, motion_xz, object_aabb);
            if advance(ahead) <= advance(straight) + wanted * TOLERANCE {
                continue;
            }
            let landed = self.try_resolve_collisions(ahead, -up, object_aabb);
            let rise = landed.y - curr_object_pos.y;
            if rise > height * TOLERANCE {
                return (landed, rise);
            }
        }
        (straight, 0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::main_registry::MainRegistry;
    use crate::overworld::block::BlockState;
    use crate::overworld::branch_shape::BranchShape;
    use crate::overworld::cluster_part_set::ClusterPartSet;
    use crate::overworld::facing::Facing;
    use crate::overworld::generator::OverworldGenerator;
    use crate::overworld::interface::{LoadedType, OverworldInterface};
    use crate::overworld::position::{ClusterBlockPos, ClusterPos};
    use crate::overworld::raw_cluster::RawCluster;
    use crate::overworld::{
        ClusterState, ClusterStateEnum, OverworldCluster, OverworldState, TrackingCluster,
    };
    use crate::registry::StatelessBlock;
    use common::MO_RELAXED;
    use common::glm::I32Vec3;
    use common::parking_lot::RwLock;
    use std::any::Any;
    use std::sync::Arc;

    /// The tests put their clusters into the overworld themselves.
    struct NoStorage;

    impl OverworldInterface for NoStorage {
        fn generator(&self) -> &Arc<OverworldGenerator> {
            unimplemented!()
        }

        fn load_cluster(&self, _: &ClusterPos) -> (RawCluster, LoadedType) {
            unimplemented!()
        }

        fn persist_cluster(&self, _: &ClusterPos, _: Arc<RwLock<ClusterState>>) {}

        fn persisted_state(&self) -> OverworldState {
            unimplemented!()
        }

        fn update_persisted_state(&self, _: &dyn Fn(&mut OverworldState)) {}

        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    /// Stone floor up to y = 5 with a block on it at (8, 5, 8), and in front of that at (7, 5, 8) a
    /// root that grows out of it, 3/8 of a block high and wide, from x = 7.3125 on.
    fn overworld_with_step() -> Arc<Overworld> {
        let main_reg = MainRegistry::init();
        let id = |name| main_reg.registry().block_id_by_name(name).unwrap();
        let stone = BlockState::new(id("stone"), StatelessBlock);
        let root = BlockState::new(id("log_branch"), StatelessBlock);
        let root = root.with_variant(BranchShape::root(I32Vec3::x(), 12.0));

        let mut raw = RawCluster::new();
        for i in 0..RawCluster::VOLUME {
            let pos = ClusterBlockPos::from_index(i);
            let mut data = raw.get_mut(&pos);
            data.set(match [pos.get().x, pos.get().y, pos.get().z] {
                [_, 0..5, _] | [8, 5, 8] => stone,
                [7, 5, 8] => root,
                _ => main_reg.block_empty,
            });
        }
        let cluster = OverworldCluster::new();
        *cluster.cluster.write() = ClusterState::Ready(TrackingCluster::new(raw, ClusterPartSet::NONE));
        cluster.state.store(ClusterStateEnum::Loaded as u32, MO_RELAXED);

        let overworld = Overworld::new(&main_reg, Arc::new(NoStorage));
        let origin = ClusterPos::new(I64Vec3::zeros());
        overworld.loaded_clusters().write().insert(origin, cluster);
        overworld
    }

    #[test]
    fn walking_objects_step_up() {
        let overworld = overworld_with_step();
        let stone = overworld
            .main_registry()
            .registry()
            .block_id_by_name("stone")
            .unwrap();
        let place = |x: i64, y: i64, z: i64| {
            let pos = BlockPos(I64Vec3::new(x, y, z));
            let block = BlockState::new(stone, StatelessBlock);
            assert!(overworld.access().update_block(&pos, |data| data.set(block)));
        };
        // A wall of 2 blocks, and a block whose top is out of reach below a ceiling
        place(12, 5, 8);
        place(12, 6, 8);
        place(16, 5, 8);
        place(15, 7, 8);

        let object = AABB::from_size(DVec3::new(0.4, 1.8, 0.4));
        let half = object.max().y;
        let walk = |x: f64, floor: f64, dx: f64| {
            let motion = DVec3::new(dx, -0.01, 0.0);
            let (pos, step) = overworld.walk(DVec3::new(x, floor + half, 8.5), motion, &object);
            (
                (pos.x * 1e4).round() / 1e4,
                ((pos.y - half) * 1e4).round() / 1e4,
                (step * 1e4).round() / 1e4,
            )
        };

        // Onto the root, from there onto the block, and onto the block at once
        assert_eq!(walk(7.05, 5.0, 0.1), (7.15, 5.375, 0.375));
        assert_eq!(walk(7.75, 5.375, 0.1), (7.85, 6.0, 0.625));
        assert_eq!(walk(9.25, 5.0, -0.1), (9.15, 6.0, 1.0));
        // Free ground, a wall, and no room to rise
        assert_eq!(walk(6.0, 5.0, 0.1), (6.1, 5.0, 0.0));
        assert_eq!(walk(11.75, 5.0, 0.1), (11.8, 5.0, 0.0));
        assert_eq!(walk(15.75, 5.0, 0.1), (15.8, 5.0, 0.0));
        // Over the block and down again without losing speed
        let mut pos = DVec3::new(7.0, 5.0 + half, 8.5);
        for _ in 0..40 {
            pos = overworld.walk(pos, DVec3::new(0.1, -0.2, 0.0), &object).0;
        }
        assert!((pos - DVec3::new(11.0, 5.0 + half, 8.5)).norm() < 1e-6, "{pos:?}");
        // Not while moving up
        let up = overworld.walk(
            DVec3::new(7.05, 5.0 + half, 8.5),
            DVec3::new(0.1, 0.1, 0.0),
            &object,
        );
        assert_eq!(up.1, 0.0);
    }

    #[test]
    fn rays_go_on_where_they_miss_a_block() {
        let overworld = overworld_with_step();
        let mut access = overworld.access();
        let mut hit = |from: [f64; 3], dir: [f64; 3]| {
            access
                .get_block_at_ray(&from.into(), &dir.into(), 10.0)
                .map(|(pos, facing)| (pos.0, facing))
        };
        let (root, stone) = (I64Vec3::new(7, 5, 8), I64Vec3::new(8, 5, 8));

        assert_eq!(
            hit([7.5, 8.0, 8.5], [1e-6, -1.0, 1e-6]),
            Some((root, Facing::PositiveY))
        );
        assert_eq!(
            hit([6.0, 5.25, 8.5], [1.0, 1e-6, 1e-6]),
            Some((root, Facing::NegativeX))
        );
        // Over the root against the side of the block
        assert_eq!(
            hit([6.0, 5.75, 8.5], [1.0, 1e-6, 1e-6]),
            Some((stone, Facing::NegativeX))
        );
    }
}
