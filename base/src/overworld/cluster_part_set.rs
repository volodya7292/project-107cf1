use crate::overworld::position::ClusterBlockPos;
use crate::overworld::raw_cluster::RawCluster;
use common::glm::I32Vec3;
use std::ops::{BitOr, BitOrAssign};

/// A set of the 27 parts of a cluster: the center (the inner cells) and the 26 parts on its
/// border: 6 sides, 12 edges, 8 corners. As a set of changes, the center stands for the cluster's
/// own cells and the border parts for the neighbour clusters that read the changed cells.
#[derive(Copy, Clone, Eq, PartialEq)]
pub struct ClusterPartSet(u32);

impl ClusterPartSet {
    /// Maximum number of parts in a set.
    pub const NUM: usize = 3 * 3 * 3;
    pub const CENTER: usize = Self::NUM / 2;
    pub const ALL: Self = Self((1 << Self::NUM) - 1);
    pub const NONE: Self = Self(0);

    /// Parts the cell at `pos` lies in: the center and, on the border of the cluster, every side,
    /// edge and corner it touches (up to 8 parts in a corner).
    pub fn touched_by(pos: &ClusterBlockPos) -> impl Iterator<Item = usize> + use<> {
        // Per axis: 0 = negative side, 1 = middle, 2 = positive side
        let range = |v: usize| (if v == 0 { 0 } else { 1 })..=(if v == RawCluster::SIZE - 1 { 2 } else { 1 });
        let p = pos.get();
        let (xs, ys, zs) = (range(p.x), range(p.y), range(p.z));

        xs.flat_map(move |x| {
            let zs = zs.clone();
            ys.clone()
                .flat_map(move |y| zs.clone().map(move |z| x * 9 + y * 3 + z))
        })
    }

    /// Marks every part that the cell at `pos` lies in (see [`Self::touched_by`]): the cluster's
    /// own mesh and the meshes of all neighbour clusters next to the cell read it.
    #[inline]
    pub fn set_from_block_pos(&mut self, pos: &ClusterBlockPos) {
        for idx in Self::touched_by(pos) {
            self.0 |= 1 << idx;
        }
    }

    /// Iterator over part indices.
    pub fn iter_ones(&self) -> impl Iterator<Item = usize> + '_ {
        (0..Self::NUM).filter(|i| self.0 & (1 << i) != 0)
    }

    pub fn has_any(&self) -> bool {
        self.0 != 0
    }

    /// Indices of the border parts in the set, without the center.
    pub fn border_parts(&self) -> impl Iterator<Item = usize> + '_ {
        self.iter_ones().filter(|&idx| idx != Self::CENTER)
    }
}

impl Default for ClusterPartSet {
    fn default() -> Self {
        Self::NONE
    }
}

impl BitOr for ClusterPartSet {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self::Output {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for ClusterPartSet {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

pub fn part_idx_from_dir(dir: &I32Vec3) -> usize {
    let p = dir.add_scalar(1);
    (p.x * 9 + p.y * 3 + p.z) as usize
}

pub fn part_idx_to_dir(index: usize) -> I32Vec3 {
    I32Vec3::new(index as i32 / 9 % 3, index as i32 / 3 % 3, index as i32 % 3).add_scalar(-1)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Directions of the neighbours that read the cell at `pos`.
    fn dirs(pos: ClusterBlockPos) -> Vec<I32Vec3> {
        let mut parts = ClusterPartSet::NONE;
        parts.set_from_block_pos(&pos);
        assert!(parts.iter_ones().any(|idx| idx == ClusterPartSet::CENTER));
        parts.border_parts().map(part_idx_to_dir).collect()
    }

    #[test]
    fn inner_cell_touches_no_neighbour() {
        assert!(dirs(ClusterBlockPos::new(5, 7, 9)).is_empty());
    }

    #[test]
    fn side_cell_touches_one_neighbour() {
        assert_eq!(dirs(ClusterBlockPos::new(0, 7, 9)), [I32Vec3::new(-1, 0, 0)]);
    }

    #[test]
    fn corner_cell_touches_seven_neighbours() {
        let last = RawCluster::SIZE - 1;
        let dirs = dirs(ClusterBlockPos::new(0, last, 0));
        assert_eq!(dirs.len(), 7);
        for dir in dirs {
            assert!(dir.x <= 0 && dir.y >= 0 && dir.z <= 0 && dir != I32Vec3::zeros());
        }
    }
}
