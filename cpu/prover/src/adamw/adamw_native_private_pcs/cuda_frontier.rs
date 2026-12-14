//! Public sparse tree topology for the CUDA verifier. Index ordering and
//! frontier positions are derived by the same policy as the CPU verifier.
use super::{Error, shared};
use std::collections::{BTreeMap, BTreeSet};

pub(super) struct FrontierPlan {
    /// For each unique leaf (ascending column), the first query occurrence.
    pub leaves: Vec<u32>,
    /// Flattened pairs of child slots, in tree-level then parent-index order.
    pub children: Vec<u32>,
    pub level_counts: Vec<u32>,
}

impl FrontierPlan {
    pub fn new(indices: &[usize], encoded: usize) -> Result<Self, Error> {
        let positions = shared::multiproof::frontier_positions(indices, encoded)?;
        let mut occurrences = BTreeMap::new();
        for (query, &index) in indices.iter().enumerate() {
            occurrences.entry(index).or_insert(query);
        }
        let leaves = occurrences
            .values()
            .map(|&query| u32::try_from(query).map_err(|_| Error::Shape))
            .collect::<Result<Vec<_>, _>>()?;
        let mut active: BTreeMap<_, _> = occurrences.keys().copied().zip(0..).collect();
        let frontier: BTreeMap<_, _> = positions.iter().copied().zip(active.len()..).collect();
        let mut next_slot = active.len() + frontier.len();
        let mut children = Vec::new();
        let mut level_counts = Vec::new();
        let depth = encoded.trailing_zeros() as usize;
        for height in 0..depth {
            let parents: BTreeSet<_> = active.keys().map(|index| index / 2).collect();
            level_counts.push(u32::try_from(parents.len()).map_err(|_| Error::Shape)?);
            let mut next = BTreeMap::new();
            for parent in parents {
                for child in [parent * 2, parent * 2 + 1] {
                    let slot = active
                        .get(&child)
                        .or_else(|| frontier.get(&(height, child)))
                        .ok_or(Error::Merkle)?;
                    children.push(u32::try_from(*slot).map_err(|_| Error::Shape)?);
                }
                next.insert(parent, next_slot);
                next_slot += 1;
            }
            active = next;
        }
        if active.len() != 1 || active.get(&0) != next_slot.checked_sub(1).as_ref() {
            return Err(Error::Merkle);
        }
        Ok(Self {
            leaves,
            children,
            level_counts,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hash_pcs::hash_pair;

    #[test]
    fn native_sparse_tree_topology_reconstructs_the_dense_root() {
        let encoded = 1024;
        let leaves: Vec<[u8; 32]> = (0..encoded)
            .map(|i| {
                let mut hash = [0; 32];
                hash[..8].copy_from_slice(&(i as u64).to_le_bytes());
                hash
            })
            .collect();
        let tree = super::super::tree(leaves);
        for indices in [
            vec![363; shared::QUERIES],
            (0..shared::QUERIES).map(|i| i * 13 % encoded).collect(),
            (0..shared::QUERIES).map(|i| i * 12 % encoded).collect(),
        ] {
            let positions = shared::multiproof::frontier_positions(&indices, encoded).unwrap();
            let plan = FrontierPlan::new(&indices, encoded).unwrap();
            let mut nodes: Vec<_> = plan
                .leaves
                .iter()
                .map(|&q| tree[0][indices[q as usize]])
                .chain(positions.iter().map(|&(height, i)| tree[height][i]))
                .collect();
            assert_eq!(
                plan.level_counts.iter().map(|&n| n as usize).sum::<usize>() * 2,
                plan.children.len(),
            );
            for pair in plan.children.chunks_exact(2) {
                nodes.push(hash_pair(
                    &nodes[pair[0] as usize],
                    &nodes[pair[1] as usize],
                ));
            }
            assert_eq!(nodes.last(), tree.last().unwrap().first());
        }
    }
}
