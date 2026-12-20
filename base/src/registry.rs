use crate::overworld::block::{Block, BlockBuilder, BlockStateArchetype};
use crate::overworld::block_appearance::BlockAppearance;
use crate::overworld::block_model::BlockModel;
use crate::overworld::interface::block_states::{StateDeserializeFn, StateSerializeInfo};
use crate::overworld::item::Item;
use crate::overworld::raw_cluster::{CellInfo, LightType};
use crate::overworld::structure::Structure;
use crate::overworld::worldgen::WorldStructure;
use common::types::HashMap;
use entity_data::Archetype;
use serde::{Deserialize, Serialize};
use std::any::TypeId;
use std::convert::TryInto;

#[derive(Copy, Clone, Archetype, Serialize, Deserialize)]
pub struct StatelessBlock;

impl BlockStateArchetype for StatelessBlock {
    fn canon_name() -> &'static str {
        "StatelessBlock"
    }
}

pub struct LiquidType {}

/// Builds the description of a kind of world from the registered content.
pub type WorldTypeFactory = fn(&Registry) -> WorldStructure;

pub struct Registry {
    structures: Vec<Structure>,
    // structures_by_level: [Vec<Structure>; overworld::LOD_LEVELS],
    models: Vec<BlockModel>,
    liquids: Vec<LiquidType>,
    blocks: Vec<Block>,
    /// State archetype of each block.
    block_state_types: Vec<TypeId>,
    block_names: HashMap<String, u16>,
    world_types: Vec<(String, WorldTypeFactory)>,
    block_appearances: HashMap<u16, BlockAppearance>,
    liquid_names: HashMap<String, u16>,
    items: Vec<Item>,
    block_state_serializers: HashMap<TypeId, StateSerializeInfo>,
    block_state_deserializers: HashMap<&'static str, StateDeserializeFn>,
    block_empty: u16,
    inner_block_state_empty: Option<CellInfo>,
}

impl Registry {
    pub const MODEL_ID_NULL: u16 = u16::MAX;
    pub const MAX_BLOCKS: u16 = u16::MAX;
    pub const MAX_LIQUIDS: u16 = u16::MAX;
    pub const MAX_MODELS: u16 = u16::MAX;
    pub const MAX_ITEMS: u16 = u16::MAX;
    pub const BLOCK_EMPTY_NAME: &'static str = "empty";

    pub fn new() -> Self {
        let mut registry = Registry {
            structures: vec![],
            // structures_by_level: Default::default(),
            models: vec![],
            liquids: vec![],
            blocks: vec![],
            block_state_types: vec![],
            block_names: Default::default(),
            world_types: vec![],
            block_appearances: Default::default(),
            liquid_names: Default::default(),
            items: vec![],
            block_state_serializers: Default::default(),
            block_state_deserializers: Default::default(),
            block_empty: u16::MAX,
            inner_block_state_empty: None,
        };

        let block_empty = registry.register_named_block::<StatelessBlock>(
            Self::BLOCK_EMPTY_NAME,
            BlockBuilder::new(Self::MODEL_ID_NULL)
                .with_can_pass_light(true)
                .with_can_pass_liquid(true),
        );
        registry.block_empty = block_empty;
        registry.inner_block_state_empty = Some(CellInfo {
            entity_id: Default::default(),
            block_id: block_empty,
            light_source: Default::default(),
            light_source_type: LightType::Regular,
            regular_light_state: Default::default(),
            sky_light_state: Default::default(),
            liquid_state: Default::default(),
            active: false,
            variant: Default::default(),
        });

        registry
    }

    pub fn register_block_model(&mut self, block_model: BlockModel) -> u16 {
        if self.models.len() >= Self::MAX_MODELS as usize {
            panic!("Maximum number of materials is reached!");
        }
        self.models.push(block_model);
        (self.models.len() - 1).try_into().unwrap()
    }

    pub fn block_empty(&self) -> u16 {
        self.block_empty
    }

    pub fn register_block<S: BlockStateArchetype>(&mut self, builder: BlockBuilder) -> u16 {
        if self.blocks.len() >= Self::MAX_BLOCKS as usize {
            panic!("Maximum number of blocks is reached!");
        }

        let block = builder.build(self);

        self.block_state_serializers.insert(
            TypeId::of::<S>(),
            StateSerializeInfo {
                canon_name: S::canon_name(),
                func: S::serialize_from,
            },
        );
        self.block_state_deserializers
            .insert(S::canon_name(), S::deserialize_into);

        self.blocks.push(block);
        self.block_state_types.push(TypeId::of::<S>());
        (self.blocks.len() - 1) as u16
    }

    /// Registers a block that can be looked up by `name` (e.g. by world generation presets).
    pub fn register_named_block<S: BlockStateArchetype>(&mut self, name: &str, builder: BlockBuilder) -> u16 {
        assert!(
            !self.block_names.contains_key(name),
            "block '{name}' is already registered"
        );
        let id = self.register_block::<S>(builder);
        self.block_names.insert(name.to_owned(), id);
        id
    }

    /// Registers a liquid that can be looked up by `name`.
    pub fn register_named_liquid(&mut self, name: &str) -> u16 {
        assert!(
            !self.liquid_names.contains_key(name),
            "liquid '{name}' is already registered"
        );
        let id = self.register_liquid();
        self.liquid_names.insert(name.to_owned(), id);
        id
    }

    /// Registers a kind of world that overworlds can be generated as.
    pub fn register_world_type(&mut self, name: &str, factory: WorldTypeFactory) {
        assert!(
            self.world_type(name).is_none(),
            "world type '{name}' is already registered"
        );
        self.world_types.push((name.to_owned(), factory));
    }

    pub fn world_type(&self, name: &str) -> Option<WorldTypeFactory> {
        self.world_types.iter().find(|(n, _)| n == name).map(|(_, f)| *f)
    }

    /// Names of the registered world types, in registration order.
    pub fn world_type_names(&self) -> impl Iterator<Item = &str> {
        self.world_types.iter().map(|(name, _)| name.as_str())
    }

    /// Describes how a block looks; clients build textures and materials from it.
    pub fn set_block_appearance(&mut self, id: u16, appearance: BlockAppearance) {
        assert!((id as usize) < self.blocks.len(), "unknown block id {id}");
        self.block_appearances.insert(id, appearance);
    }

    pub fn block_appearance(&self, id: u16) -> Option<&BlockAppearance> {
        self.block_appearances.get(&id)
    }

    /// All blocks with a registered appearance, ordered by id.
    pub fn block_appearances(&self) -> Vec<(u16, &BlockAppearance)> {
        let mut list: Vec<_> = self.block_appearances.iter().map(|(id, a)| (*id, a)).collect();
        list.sort_by_key(|(id, _)| *id);
        list
    }

    pub fn blocks(&self) -> &[Block] {
        &self.blocks
    }

    pub fn block_id_by_name(&self, name: &str) -> Option<u16> {
        self.block_names.get(name).copied()
    }

    pub fn liquid_id_by_name(&self, name: &str) -> Option<u16> {
        self.liquid_names.get(name).copied()
    }

    /// Names of all named blocks with their ids.
    pub fn named_blocks(&self) -> impl Iterator<Item = (&str, u16)> {
        self.block_names.iter().map(|(name, id)| (name.as_str(), *id))
    }

    /// Whether the block's state archetype is `S`.
    pub fn block_has_state<S: BlockStateArchetype>(&self, id: u16) -> bool {
        self.block_state_types.get(id as usize) == Some(&TypeId::of::<S>())
    }

    pub fn register_liquid(&mut self) -> u16 {
        if self.liquids.len() >= Self::MAX_LIQUIDS as usize {
            panic!("Maximum number of liquids is reached!");
        }
        self.liquids.push(LiquidType {});
        self.liquids.len() as u16 - 1
    }

    pub fn register_structure(&mut self, structure: Structure) -> u32 {
        self.structures.push(structure);
        self.structures.len() as u32 - 1
    }

    pub fn register_item(&mut self, item: Item) -> u32 {
        if self.items.len() >= Self::MAX_ITEMS as usize {
            panic!("Maximum number of items is reached!");
        }
        self.items.push(item);
        self.items.len() as u32 - 1
    }

    pub fn get_block(&self, id: u16) -> Option<&Block> {
        self.blocks.get(id as usize)
    }

    pub fn get_block_model(&self, id: u16) -> Option<&BlockModel> {
        self.models.get(id as usize)
    }

    pub fn get_item(&self, id: u32) -> Option<&Item> {
        self.items.get(id as usize)
    }

    pub fn get_structure(&self, id: u32) -> Option<&Structure> {
        self.structures.get(id as usize)
    }

    pub fn get_block_state_serializer(&self, state_id: &TypeId) -> Option<&StateSerializeInfo> {
        self.block_state_serializers.get(state_id)
    }

    pub fn get_block_state_deserializer(&self, type_canon_name: &str) -> Option<&StateDeserializeFn> {
        self.block_state_deserializers.get(type_canon_name)
    }

    // pub fn get_structures_by_lod(&self, cluster_level: u32) -> &[Structure] {
    //     &self.structures_by_level[cluster_level as usize]
    // }

    pub fn inner_block_state_empty(&self) -> &CellInfo {
        self.inner_block_state_empty.as_ref().unwrap()
    }
}

impl Default for Registry {
    fn default() -> Self {
        Self::new()
    }
}
