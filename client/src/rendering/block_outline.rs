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
        // Swapping `position` and `other` flips `normal` in the shader
        vertices.extend([
            v(pa, pb, -1.0),
            v(pa, pb, 1.0),
            v(pb, pa, 1.0),
            v(pb, pa, 1.0),
            v(pa, pb, 1.0),
            v(pb, pa, -1.0),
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

    #[test]
    fn edge_quads_tile_rectangle_without_notch() {
        let project = |p: Vec3| common::glm::vec2(p.x * 10.0, p.y * 10.0);
        let reach = 2.0f32;
        let expand = |v: &OutlineVertex| {
            let s = project(v.position);
            let o = project(v.other);
            let dir = (s - o).normalize();
            let normal = common::glm::vec2(-dir.y, dir.x);
            s + (normal * v.side + dir) * reach
        };
        let signed_area2 = |a: common::glm::Vec2, b: common::glm::Vec2, c: common::glm::Vec2| {
            let ab = b - a;
            let ac = c - a;
            ab.x * ac.y - ab.y * ac.x
        };

        let vertices = box_edges(Vec3::zeros(), Vec3::new(1.0, 1.0, 1.0));
        let quad = vertices
            .chunks_exact(6)
            .find(|q| (q[0].other.x - q[0].position.x).abs() > 0.5)
            .unwrap();

        let p: Vec<_> = quad.iter().map(expand).collect();
        let a1 = signed_area2(p[0], p[1], p[2]);
        let a2 = signed_area2(p[3], p[4], p[5]);
        assert!((a1 - a2).abs() < 1e-4, "unequal triangle areas: {a1} vs {a2}");
        assert!(((a1 + a2).abs() - 2.0 * 14.0 * 4.0).abs() < 1e-3);
    }
}
