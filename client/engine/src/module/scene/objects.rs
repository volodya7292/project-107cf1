use crate::ecs::component::internal::HierarchyCacheC;
use crate::ecs::component::{MeshRenderConfigC, TransformC, UniformDataC, VertexMeshC};
use crate::module::scene::SceneObject;
use common::scene::relation::Relation;
use entity_data::Archetype;

#[derive(Archetype)]
pub struct VertexMeshObject {
    h_cache: HierarchyCacheC,
    relation: Relation,
    transform: TransformC,
    uniforms: UniformDataC,
    render_config: MeshRenderConfigC,
    mesh: VertexMeshC,
}

impl VertexMeshObject {
    pub fn new(transform: TransformC, render_config: MeshRenderConfigC, mesh: VertexMeshC) -> Self {
        Self {
            h_cache: Default::default(),
            relation: Default::default(),
            transform,
            uniforms: Default::default(),
            render_config,
            mesh,
        }
    }
}

impl SceneObject for VertexMeshObject {}

#[derive(Archetype)]
pub struct WrapperObject {
    h_cache: HierarchyCacheC,
    relation: Relation,
    transform: TransformC,
}

impl WrapperObject {
    pub fn new() -> Self {
        Self {
            h_cache: Default::default(),
            relation: Default::default(),
            transform: Default::default(),
        }
    }
}

impl Default for WrapperObject {
    fn default() -> Self {
        Self::new()
    }
}

impl SceneObject for WrapperObject {}
