//! Dark lines along the edges of the block the player looks at.

use base::overworld::position::BlockPos;
use base::physics::aabb::AABB;
use common::glm;
use common::glm::Vec3;
use engine::attributes_impl;
use engine::ecs::component::render_config::RenderLayer;
use engine::ecs::component::{MeshRenderConfigC, TransformC, VertexMeshC};
use engine::module::main_renderer::vertex_mesh::{VAttributes, VertexMeshCreate, VertexPositionImpl};
use engine::module::main_renderer::{MaterialPipelineId, VertexMeshObject};
use engine::module::scene::{ObjectEntityId, Scene};
use engine::vkw;
use entity_data::EntityId;
use std::sync::Arc;

#[derive(Debug, Copy, Clone, Default)]
#[repr(C)]
pub struct OutlineVertex {
    position: Vec3,
    /// The other end of the vertex's edge; the shader widens the edge on screen.
    other: Vec3,
    /// The side of the edge the vertex moves to (-1 or 1).
    side: f32,
    /// Sum of the outward normals of the two faces next to the edge.
    outward: Vec3,
}
attributes_impl!(OutlineVertex, position, other, side, outward);

impl VertexPositionImpl for OutlineVertex {
    fn position(&self) -> Vec3 {
        self.position
    }
}

/// Two triangles per edge of the box from `min` to `max`.
fn box_edges(min: Vec3, max: Vec3) -> Vec<OutlineVertex> {
    let corner = |i: usize| {
        Vec3::new(
            if i & 1 == 0 { min.x } else { max.x },
            if i & 2 == 0 { min.y } else { max.y },
            if i & 4 == 0 { min.z } else { max.z },
        )
    };
    // Corners that differ in exactly one axis bit
    let edges = (0..8).flat_map(|a| {
        [1, 2, 4]
            .into_iter()
            .map(move |bit| (a, a | bit))
            .filter(move |(a, b)| a != b)
    });

    let mut vertices = Vec::with_capacity(12 * 6);
    for (a, b) in edges {
        let (pa, pb) = (corner(a), corner(b));
        // Axes other than the edge's: the edge lies on the min or the max face of each
        let outward = Vec3::from_fn(|axis, _| {
            let bit = 1 << axis;
            if a ^ b == bit {
                0.0
            } else if a & bit == 0 {
                -1.0
            } else {
                1.0
            }
        });
        let v = |position, other, side| OutlineVertex {
            position,
            other,
            side,
            outward,
        };
        vertices.extend([
            v(pa, pb, -1.0),
            v(pa, pb, 1.0),
            v(pb, pa, 1.0),
            v(pb, pa, 1.0),
            v(pb, pa, -1.0),
            v(pa, pb, -1.0),
        ]);
    }
    vertices
}

pub struct BlockOutline {
    device: Arc<vkw::Device>,
    entity: ObjectEntityId<VertexMeshObject>,
    /// What the mesh shows now.
    shown: Option<(BlockPos, AABB)>,
}

impl BlockOutline {
    pub fn new(
        device: Arc<vkw::Device>,
        mat_pipeline: MaterialPipelineId,
        scene: &mut Scene,
        parent: EntityId,
    ) -> Self {
        let entity = scene
            .add_object(
                Some(parent),
                VertexMeshObject::new(
                    TransformC::new(),
                    // Over the finished image: nothing in front hides the lines, and neither light
                    // nor water changes them. The shader hides the edges behind the box.
                    MeshRenderConfigC::new(mat_pipeline, false).with_render_layer(RenderLayer::WorldOverlay),
                    Default::default(),
                ),
            )
            .unwrap();
        Self {
            device,
            entity,
            shown: None,
        }
    }

    /// Outlines `bounds` (relative to the block) of the block at `pos`, or nothing.
    pub fn update(&mut self, scene: &mut Scene, target: Option<(BlockPos, AABB)>) {
        if target == self.shown {
            return;
        }
        self.shown = target;

        let mut entry = scene.entry(&self.entity);
        let Some((pos, bounds)) = target else {
            *entry.get_mut::<VertexMeshC>() = Default::default();
            return;
        };

        let min: Vec3 = glm::convert(*bounds.min());
        let max: Vec3 = glm::convert(*bounds.max());
        let mesh = self
            .device
            .create_vertex_mesh(VAttributes::Slice(&box_edges(min, max)), None)
            .unwrap();
        *entry.get_mut::<VertexMeshC>() = VertexMeshC::new(&mesh.raw());
        entry.get_mut::<TransformC>().position = glm::convert(pos.0);
    }

    pub fn remove(self, scene: &mut Scene) {
        scene.remove_object(&self.entity);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn box_has_twelve_edges_along_the_axes() {
        let vertices = box_edges(Vec3::zeros(), Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(vertices.len(), 12 * 6);
        let mut edges: Vec<_> = vertices
            .chunks_exact(6)
            .map(|quad| {
                let d = quad[0].other - quad[0].position;
                // Exactly one axis changes along an edge, the two others point outwards
                assert_eq!(d.iter().filter(|c| **c != 0.0).count(), 1);
                assert_eq!(d.dot(&quad[0].outward), 0.0);
                assert_eq!(quad[0].outward.abs().sum(), 2.0);
                let center = Vec3::new(0.5, 1.0, 1.5);
                assert!((quad[0].position - center).dot(&quad[0].outward) > 0.0);
                (
                    d.abs().map(|c| c as i32).data.0[0],
                    quad[0].position.map(|c| c as i32).data.0[0],
                )
            })
            .collect();
        edges.sort();
        edges.dedup();
        assert_eq!(edges.len(), 12);
    }
}
