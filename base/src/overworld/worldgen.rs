//! Graph-based world generation, inspired by Hytale's WorldGen V2.
//!
//! A world is described by a [`WorldStructure`]: climate fields, a set of [`Biome`]s and global settings.
//! Each biome owns three graphs:
//! - a terrain [`Density`] graph (`> 0` is solid, `<= 0` is empty),
//! - a [`MaterialProvider`] graph that decides which block/liquid fills each cell,
//! - a list of [`PropDistribution`]s that scatter props (e.g. trees) over the terrain surface,
//! - a list of [`Deposit`]s that place pockets of a block (e.g. ores) inside the terrain.
//!
//! Graphs are built with a Rust builder API (see [`density`] and [`material`]) and compiled
//! once per world seed into a [`WorldGen`], which generates clusters deterministically.
//! The generation pipeline is described in `generator.rs`; the default world lives in [`presets`].
//!
//! All graph math is `f32`. Global coordinates only enter it split into a global integer and a
//! local fraction ([`SamplePos`]), so worlds stay precise and never repeat at any distance.

pub mod biome;
pub mod density;
pub mod deposit;
mod generator;
mod hash;
pub mod material;
pub mod palette;
pub mod pos;
pub mod presets;
mod preview;
pub mod prop;
#[cfg(test)]
mod tests;
pub mod tree;
pub mod world_structure;

pub use biome::Biome;
pub use density::Density;
pub use deposit::Deposit;
pub use generator::{BiomeBlend, WorldGen};
pub use material::{Material, MaterialProvider};
pub use palette::BlockPalette;
pub use pos::SamplePos;
pub use prop::{Prop, PropDistribution};
pub use world_structure::{ClimateParam, WorldSettings, WorldStructure};
