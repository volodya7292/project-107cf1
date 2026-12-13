//! The world structure: hosts the graph-based overworld generator.

use crate::overworld::generator::{OverworldGenerator, StructureCache};
use crate::overworld::position::BlockPos;
use crate::overworld::raw_cluster::RawCluster;
use crate::overworld::structure::Structure;
use crate::overworld::worldgen::WorldGen;
use common::glm::I64Vec2;
use std::any::Any;
use std::sync::{Arc, OnceLock};

pub const MIN_RADIUS: u64 = 2_048;
pub const MAX_RADIUS: u64 = 100_000;

pub struct WorldState {
    generator: WorldGen,
}

impl WorldState {
    pub fn new(seed: u64, generator: &OverworldGenerator) -> Self {
        let registry = generator.main_registry().registry();
        let factory = registry.world_type(generator.world_type()).unwrap();
        Self {
            generator: WorldGen::new(registry, factory(registry), seed),
        }
    }

    pub fn world_gen(&self) -> &WorldGen {
        &self.generator
    }

    /// Returns the state of the world with `seed`, creating it on first use.
    pub fn get_or_init<'a>(
        state: &'a OnceLock<Box<dyn StructureCache>>,
        seed: u64,
        generator: &OverworldGenerator,
    ) -> &'a WorldState {
        state
            .get_or_init(|| Box::new(WorldState::new(seed, generator)))
            .as_any()
            .downcast_ref::<WorldState>()
            .unwrap()
    }
}

impl StructureCache for WorldState {
    fn size(&self) -> u32 {
        self.generator.cache_size_kb().min(u32::MAX as u64) as u32
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

pub fn gen_fn(
    _structure: &Structure,
    generator: &OverworldGenerator,
    structure_seed: u64,
    cluster_origin: BlockPos,
    cluster: &mut RawCluster,
    state: Arc<OnceLock<Box<dyn StructureCache>>>,
) {
    let state = WorldState::get_or_init(&state, structure_seed, generator);
    state.generator.generate_cluster(cluster_origin.0, cluster);
}

pub fn spawn_point_fn(
    _structure: &Structure,
    generator: &OverworldGenerator,
    structure_seed: u64,
    state: Arc<OnceLock<Box<dyn StructureCache>>>,
) -> BlockPos {
    let state = WorldState::get_or_init(&state, structure_seed, generator);
    BlockPos(state.generator.find_spawn(I64Vec2::zeros()))
}
