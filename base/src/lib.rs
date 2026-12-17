pub mod execution;
pub mod main_registry;
pub mod overworld;
pub mod physics;
pub mod player;
pub mod procedural_texture;
pub mod registry;
#[cfg(test)]
mod tests;
pub mod utils;

use crate::overworld::accessor::{
    OverworldAccessor, ReadOnlyOverworldAccessor, ReadOnlyOverworldAccessorImpl,
};
use crate::overworld::block::Block;
use crate::overworld::cluster_part_set::{ClusterPartSet, part_idx_to_dir};
use crate::overworld::facing::Facing;
use crate::overworld::light_state::LightLevel;
use crate::overworld::liquid_state::LiquidState;
use crate::overworld::orchestrator::{OverworldOrchestrator, OverworldUpdateResult};
use crate::overworld::position::{BlockPos, ClusterPos};
use crate::overworld::raw_cluster::{BlockData, BlockDataImpl, LightType};
use crate::overworld::{ClusterState, LoadedClusters};
use crate::registry::Registry;
use common::glm::U8Vec3;
use common::parking_lot::Mutex;
use common::rayon::prelude::*;
use common::types::HashMap;
use common::{MO_RELAXED, glm};
use overworld::actions_storage::{OverworldActionsBuilder, OverworldActionsStorage, StateChangeInfo};
use std::collections::hash_map;
use std::sync::Arc;

pub fn on_liquid_tick(
    tick: u64,
    pos: &BlockPos,
    block_data: BlockData,
    registry: &Registry,
    access: &mut ReadOnlyOverworldAccessor,
    mut result: OverworldActionsBuilder,
) -> bool {
    let block = registry.get_block(block_data.block_id()).unwrap();
    if !block.can_pass_liquid() {
        return false;
    }
    // Liquids move one step every 10 ticks
    if tick % 10 != 0 {
        return true;
    }
    const SPREAD_DENSITY: u8 = 2;

    let curr_liquid = *block_data.liquid_state();

    let mut new_liquid = if curr_liquid.is_source() {
        curr_liquid
    } else {
        LiquidState::new(curr_liquid.liquid_id(), 0)
    };

    // Check top
    {
        let rel_pos = pos.offset_i32(Facing::PositiveY.direction());
        let Some(rel_data) = access.get_block(&rel_pos) else {
            return true;
        };

        let rel_liquid = rel_data.liquid_state();

        if rel_liquid.level() > 0 && !new_liquid.is_source() {
            new_liquid = LiquidState::max(rel_liquid.liquid_id());
        }
    }

    // Check horizontal neighbours
    for dir in &Facing::XZ_DIRECTIONS {
        let rel_pos = pos.offset_i32(dir);

        let bottom_is_solid = {
            let bottom_pos = rel_pos.offset_i32(Facing::NegativeY.direction());
            let Some(bottom_data) = access.get_block(&bottom_pos) else {
                return true;
            };
            let bottom_block = registry.get_block(bottom_data.block_id()).unwrap();
            !bottom_block.can_pass_liquid()
        };

        if !bottom_is_solid {
            continue;
        }
        let Some(rel_data) = access.get_block(&rel_pos) else {
            return true;
        };

        let rel_liquid = rel_data.liquid_state();

        if !new_liquid.is_source() && rel_liquid.level() > new_liquid.level() {
            new_liquid = LiquidState::new(
                rel_liquid.liquid_id(),
                rel_liquid.level().saturating_sub(SPREAD_DENSITY),
            );
        }
    }

    let liquid_changed = new_liquid != curr_liquid;

    if liquid_changed {
        result.set_liquid(*pos, new_liquid);
    }

    // Spread/vanish current liquid to neighbours
    {
        // Check horizontal neighbours
        for dir in &Facing::XZ_DIRECTIONS {
            let rel_pos = pos.offset_i32(dir);
            let Some(rel_data) = access.get_block(&rel_pos) else {
                return true;
            };
            let rel_liquid = rel_data.liquid_state();

            if liquid_changed || rel_liquid.level() < curr_liquid.level().saturating_sub(SPREAD_DENSITY) {
                result.set_activity(rel_pos, true);
            }
        }

        // Check bottom neighbour
        {
            let rel_pos = pos.offset_i32(Facing::NegativeY.direction());
            let Some(rel_data) = access.get_block(&rel_pos) else {
                return true;
            };

            let rel_block = registry.get_block(rel_data.block_id()).unwrap();
            let rel_liquid = rel_data.liquid_state();

            if liquid_changed || rel_block.can_pass_liquid() && rel_liquid.level() != curr_liquid.level() {
                result.set_activity(rel_pos, true);
            }
        }
    }

    false
}

/// Sky light levels lost per block when light travels down through liquid.
pub const LIQUID_SKY_LIGHT_LOSS: u8 = 3;

#[inline]
pub fn sky_light_attenuation_in_liquid(top_light: U8Vec3) -> U8Vec3 {
    top_light.map(|v| v.saturating_sub(LIQUID_SKY_LIGHT_LOSS))
}

/// Sky light of a liquid cell `liquid_depth` blocks below the topmost liquid cell (depth 0) under
/// open sky. Matches what [`on_sky_light_tick`] settles on, down to a floor of 1.
#[inline]
pub fn sky_light_value_in_liquid(liquid_depth: u8) -> LightLevel {
    let loss = (liquid_depth as u32 + 1) * LIQUID_SKY_LIGHT_LOSS as u32;
    LightLevel::from_intensity(
        (LightLevel::MAX_COMPONENT_VALUE as u32)
            .saturating_sub(loss)
            .max(1) as u8,
    )
}

/// Applies the block's light attenuation (e.g. foliage) to light collected from its neighbours.
/// The block's own light source is not attenuated.
#[inline]
fn attenuate_entering_light(block: &Block, own_source: U8Vec3, collected: U8Vec3) -> U8Vec3 {
    let attenuation = block.light_attenuation();
    if attenuation == 0 {
        return collected;
    }
    collected.map(|v| v.saturating_sub(attenuation)).sup(&own_source)
}

pub fn on_light_tick(
    pos: &BlockPos,
    block_data: BlockData,
    registry: &Registry,
    access: &mut ReadOnlyOverworldAccessor,
    mut result: OverworldActionsBuilder,
) -> bool {
    let prev_light = block_data.regular_light_state().components();
    let block = registry.get_block(block_data.block_id()).unwrap();

    // Collect neighbouring light (vanishing)
    let new_light = if block.can_pass_light() {
        let mut new_light = block_data.regular_light_source().components();

        for dir in Facing::DIRECTIONS {
            let rel_pos = pos.offset_i32(&dir);
            let Some(rel_data) = access.get_block(&rel_pos) else {
                return true;
            };
            let rel_block = registry.get_block(rel_data.block_id()).unwrap();

            let rel_light = if rel_block.can_pass_light() {
                rel_data
                    .regular_light_state()
                    .components()
                    .sup(&rel_data.regular_light_source().components())
            } else {
                rel_data.regular_light_source().components()
            };

            let rel_curr_light = rel_light.map(|v| v.saturating_sub(1));

            new_light = new_light.sup(&rel_curr_light);
        }

        attenuate_entering_light(block, block_data.regular_light_source().components(), new_light)
    } else {
        U8Vec3::zeros()
    };

    // Spread current light to neighbours
    if new_light != prev_light {
        for dir in Facing::DIRECTIONS {
            let rel_pos = pos.offset_i32(&dir);
            result.set_activity(rel_pos, true);
        }

        let new_state = LightLevel::from_vec(new_light);
        result.set_regular_light_state(*pos, new_state);
        return true;
    }

    false
}

pub fn on_sky_light_tick(
    pos: &BlockPos,
    block_data: BlockData,
    registry: &Registry,
    access: &mut ReadOnlyOverworldAccessor,
    mut result: OverworldActionsBuilder,
) -> bool {
    let prev_light = block_data.sky_light_state().components();
    let block = registry.get_block(block_data.block_id()).unwrap();

    // Collect neighbouring light (vanishing)
    let new_light = if block.can_pass_light() {
        let mut new_light = block_data.sky_light_source().components();
        let liquid_present = block_data.liquid_state().level() > 0;

        for dir in Facing::DIRECTIONS {
            let rel_pos = pos.offset_i32(&dir);
            let Some(rel_data) = access.get_block(&rel_pos) else {
                return true;
            };
            let rel_block = registry.get_block(rel_data.block_id()).unwrap();

            let rel_light = if rel_block.can_pass_light() {
                rel_data
                    .sky_light_state()
                    .components()
                    .sup(&rel_data.sky_light_source().components())
            } else {
                rel_data.sky_light_source().components()
            };

            let rel_curr_light = if &dir == Facing::PositiveY.direction() {
                if liquid_present {
                    sky_light_attenuation_in_liquid(rel_light)
                } else {
                    rel_light
                }
            } else {
                rel_light.map(|v| v.saturating_sub(1))
            };

            new_light = new_light.sup(&rel_curr_light);
        }

        attenuate_entering_light(block, block_data.sky_light_source().components(), new_light)
    } else {
        U8Vec3::zeros()
    };

    // Spread current light to neighbours
    if new_light != prev_light {
        for dir in Facing::DIRECTIONS {
            let rel_pos = pos.offset_i32(&dir);
            result.set_activity(rel_pos, true);
        }

        let new_state = LightLevel::from_vec(new_light);
        result.set_sky_light_state(*pos, new_state);
        return true;
    }

    false
}

pub fn process_active_blocks(
    tick: u64,
    registry: &Arc<Registry>,
    loaded_clusters: &LoadedClusters,
) -> Vec<OverworldActionsStorage> {
    let total_after_actions = Mutex::new(Vec::with_capacity(loaded_clusters.read().len()));

    let o_clusters = loaded_clusters.read();

    o_clusters.par_iter().for_each(|(cl_pos, o_cluster)| {
        if !o_cluster.has_active_blocks.load(MO_RELAXED) {
            return;
        }

        // Cells next to a cluster that is not loaded wait until it is: their ticks read it. Clusters
        // beyond the loaded region never load, so cells there stay active without any work.
        let neighbour_loaded: [bool; ClusterPartSet::NUM] = std::array::from_fn(|idx| {
            o_clusters
                .get(&cl_pos.offset_i32(&part_idx_to_dir(idx)))
                .is_some_and(|o_cluster| o_cluster.state().is_loaded())
        });
        let all_neighbours_loaded = neighbour_loaded.iter().all(|loaded| *loaded);

        let Some(cluster) = ClusterState::ready(&o_cluster.cluster) else {
            return;
        };
        let cluster = cluster.unwrap();

        let mut after_actions = OverworldActionsStorage::new();
        let mut accessor =
            OverworldAccessor::new(Arc::clone(registry), Arc::clone(loaded_clusters)).into_read_only();

        for (pos, block_data) in cluster.active_blocks() {
            if !all_neighbours_loaded && !ClusterPartSet::touched_by(&pos).all(|idx| neighbour_loaded[idx]) {
                continue;
            }
            let global_pos = cl_pos.to_block_pos().offset(&glm::convert(*pos.get()));
            let block = registry.get_block(block_data.block_id()).unwrap();
            let mut keep_active = false;

            // Spread/vanish liquids
            keep_active |= on_liquid_tick(
                tick,
                &global_pos,
                block_data,
                registry,
                &mut accessor,
                after_actions.builder(),
            );

            // Spread/vanish lights
            keep_active |= on_light_tick(
                &global_pos,
                block_data,
                registry,
                &mut accessor,
                after_actions.builder(),
            );

            // Spread/vanish sky lights
            keep_active |= on_sky_light_tick(
                &global_pos,
                block_data,
                registry,
                &mut accessor,
                after_actions.builder(),
            );

            // Block-specific on-tick event
            if let Some(on_tick) = &block.event_handlers().on_tick {
                keep_active |= on_tick(
                    tick,
                    &global_pos,
                    block_data,
                    registry,
                    &mut accessor,
                    after_actions.builder(),
                );
            }

            after_actions.set_active(global_pos, keep_active);
        }

        total_after_actions.lock().push(after_actions);
    });

    total_after_actions.into_inner()
}

/// Used to propagate lighting and liquids from neighbours when the block at `block_pos` is removed.
pub fn check_block(registry: &Registry, access: &mut OverworldAccessor, pos: &BlockPos) {
    let curr_data = access.get_block(pos).unwrap();
    let curr_block = registry.get_block(curr_data.block_id()).unwrap();

    if !curr_block.can_pass_light() {
        access.update_block(pos, |data| {
            *data.regular_light_state_mut() = LightLevel::ZERO;
            *data.sky_light_state_mut() = LightLevel::ZERO;
        });
    }
    if !curr_block.can_pass_liquid() {
        access.update_block(pos, |data| {
            *data.liquid_state_mut() = LiquidState::NONE;
        });
    }

    for dir in &Facing::DIRECTIONS {
        let rel_pos = pos.offset_i32(dir);
        access.set_active(&rel_pos, true);
    }
}

pub fn apply_overworld_actions(
    registry: &Arc<Registry>,
    loaded_clusters: &LoadedClusters,
    actions: &[&OverworldActionsStorage],
) {
    struct AllChanges<'a> {
        params: Vec<&'a StateChangeInfo>,
        activities: HashMap<BlockPos, bool>,
        liquids: HashMap<BlockPos, LiquidState>,
        lights_sources: HashMap<BlockPos, (LightLevel, LightType)>,
        lights_states: HashMap<BlockPos, LightLevel>,
        sky_lights_states: HashMap<BlockPos, LightLevel>,
    }
    impl Default for AllChanges<'_> {
        fn default() -> Self {
            Self {
                params: Vec::with_capacity(256),
                activities: HashMap::with_capacity(256),
                liquids: HashMap::with_capacity(256),
                lights_sources: HashMap::with_capacity(256),
                lights_states: HashMap::with_capacity(256),
                sky_lights_states: HashMap::with_capacity(256),
            }
        }
    }

    let mut after_actions_by_cluster = HashMap::<ClusterPos, AllChanges>::with_capacity(4096);

    // Group actions by cluster
    for info in std::iter::empty()
        .chain(actions.iter().flat_map(|v| &v.components_infos))
        .chain(actions.iter().flat_map(|v| &v.states_infos))
    {
        let changes = after_actions_by_cluster
            .entry(info.pos.cluster_pos())
            .or_default();
        changes.params.push(info);
    }

    // Merge block activity changes
    for info in actions.iter().flat_map(|v| &v.activity_infos) {
        let changes = after_actions_by_cluster
            .entry(info.pos.cluster_pos())
            .or_default();

        let curr_activity = changes.activities.entry(info.pos).or_insert(false);
        *curr_activity |= info.active;
    }

    // Merge liquid changes
    for info in actions.iter().flat_map(|v| &v.liquid_infos) {
        let changes = after_actions_by_cluster
            .entry(info.pos.cluster_pos())
            .or_default();

        match changes.liquids.entry(info.pos) {
            hash_map::Entry::Vacant(e) => {
                e.insert(info.liquid);
            }
            hash_map::Entry::Occupied(mut e) => {
                if info.liquid.level() > e.get().level() {
                    e.insert(info.liquid);
                }
            }
        }
    }

    // Merge light source changes
    for info in actions.iter().flat_map(|v| &v.light_source_infos) {
        let changes = after_actions_by_cluster
            .entry(info.pos.cluster_pos())
            .or_default();

        if let hash_map::Entry::Vacant(e) = changes.lights_sources.entry(info.pos) {
            e.insert((info.light, info.ty));
        }
    }

    // Merge light state changes
    for info in actions.iter().flat_map(|v| &v.light_state_infos) {
        let changes = after_actions_by_cluster
            .entry(info.pos.cluster_pos())
            .or_default();

        if let hash_map::Entry::Vacant(e) = changes.lights_states.entry(info.pos) {
            e.insert(info.light);
        }
    }

    // Merge sky light state changes
    for info in actions.iter().flat_map(|v| &v.sky_light_state_infos) {
        let changes = after_actions_by_cluster
            .entry(info.pos.cluster_pos())
            .or_default();

        if let hash_map::Entry::Vacant(e) = changes.sky_lights_states.entry(info.pos) {
            e.insert(info.light);
        }
    }

    let all_affected_positions = Mutex::new(Vec::with_capacity(after_actions_by_cluster.len()));

    // Apply all the actions
    after_actions_by_cluster.par_iter().for_each(|(_, changes)| {
        let mut access = OverworldAccessor::new(Arc::clone(registry), Arc::clone(loaded_clusters));
        let affected_positions: Vec<_> = changes.params.iter().map(|v| v.pos).collect();

        for action in &changes.params {
            // Safety: action's referenced data exists inside `total_after_actions`.
            // Note: `action` can't fail because we have read-write access to the cluster at `pos`.
            unsafe { action.apply(&mut access) };
        }
        for (pos, activity) in &changes.activities {
            access.set_active(pos, *activity);
        }
        for (pos, liquid) in &changes.liquids {
            access.set_liquid_state(pos, *liquid);
        }
        for (pos, (light, ty)) in &changes.lights_sources {
            access.set_light_source(pos, *light, *ty);
        }
        for (pos, light) in &changes.lights_states {
            access.set_light_state(pos, *light, LightType::Regular);
        }
        for (pos, light) in &changes.sky_lights_states {
            access.set_light_state(pos, *light, LightType::Sky);
        }

        all_affected_positions.lock().push(affected_positions);
    });

    let mut access = OverworldAccessor::new(Arc::clone(registry), Arc::clone(loaded_clusters));

    // Check neighbourhood for lighting or liquid changes
    for pos in all_affected_positions.into_inner().iter().flatten() {
        check_block(registry, &mut access, pos);
    }
}

pub fn on_tick(
    tick: u64,
    registry: &Arc<Registry>,
    overworld_orchestrator: &mut OverworldOrchestrator,
    additional_actions: &OverworldActionsStorage,
) -> OverworldUpdateResult {
    let loaded_clusters = Arc::clone(overworld_orchestrator.loaded_clusters());

    let active_blocks_actions = process_active_blocks(tick, registry, &loaded_clusters);

    // Add additional actions
    let mut actions_storages: Vec<_> = active_blocks_actions.iter().collect();
    actions_storages.push(additional_actions);

    apply_overworld_actions(registry, &loaded_clusters, &actions_storages);

    overworld_orchestrator.update()
}
