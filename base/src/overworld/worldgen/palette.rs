//! Name-based access to registry blocks and liquids for world graphs.

use crate::overworld::block::BlockState;
use crate::registry::{Registry, StatelessBlock};

/// Resolves blocks and liquids by their registry names, so world presets do not depend on
/// hardcoded ids or fields. Unknown names panic with a descriptive message when the world is built.
#[derive(Copy, Clone)]
pub struct BlockPalette<'a> {
    registry: &'a Registry,
}

impl<'a> BlockPalette<'a> {
    pub fn new(registry: &'a Registry) -> Self {
        Self { registry }
    }

    pub fn registry(&self) -> &'a Registry {
        self.registry
    }

    /// A stateless block registered under `name`.
    pub fn block(&self, name: &str) -> BlockState<StatelessBlock> {
        let id = self
            .registry
            .block_id_by_name(name)
            .unwrap_or_else(|| panic!("worldgen: no block named '{name}' is registered"));
        assert!(
            self.registry.block_has_state::<StatelessBlock>(id),
            "worldgen: block '{name}' has state and cannot be placed by world generation"
        );
        BlockState::new(id, StatelessBlock)
    }

    pub fn block_id(&self, name: &str) -> u16 {
        self.block(name).block_id
    }

    pub fn empty(&self) -> BlockState<StatelessBlock> {
        BlockState::new(self.registry.block_empty(), StatelessBlock)
    }

    pub fn liquid(&self, name: &str) -> u16 {
        self.registry
            .liquid_id_by_name(name)
            .unwrap_or_else(|| panic!("worldgen: no liquid named '{name}' is registered"))
    }
}
