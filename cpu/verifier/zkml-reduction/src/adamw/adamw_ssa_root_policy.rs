//! Fresh physical tensor-root inventory for one direct-SSA AdamW packet.
//!
//! Source references inside lookup/join forms intentionally reuse roots and are
//! NOT new commitments. Every root listed here is created by an honest prover
//! as a distinct allocation. Rejecting aliases makes that packet policy
//! explicit; it does not prove fresh entropy or a PCS soundness/ZK theorem.
use super::adamw_logup_gkr::{LayerRoots, MAX_QUERY_VARIABLES, RelationProof};
use super::adamw_native_private_pcs::{self as pcs, Root};
use super::adamw_ssa_gkr::KernelProof;
use super::adamw_ssa_handoff::Proof;
use super::adamw_wire_logup;
use std::collections::HashSet;

struct Inventory {
    digests: HashSet<[u8; 32]>,
}
impl Inventory {
    fn root(&mut self, root: &Root) -> Result<(), ()> {
        // Key by the physical Merkle digest alone: relabelling the same digest
        // with a different geometry or hiding flag cannot buy another budget.
        if !self.digests.insert(root.commitment.root) {
            return Err(());
        }
        pcs::geometry(root).map_err(|_| ())?;
        Ok(())
    }
    fn layers(&mut self, layers: &[LayerRoots]) -> Result<(), ()> {
        if layers.is_empty() || layers.len() > MAX_QUERY_VARIABLES + 1 {
            return Err(());
        }
        for layer in layers {
            self.root(&layer.p)?;
            self.root(&layer.q)?;
        }
        Ok(())
    }
    fn relation(&mut self, p: &RelationProof) -> Result<(), ()> {
        self.root(&p.algebra)?;
        self.root(&p.additive)
    }
    fn kernel(&mut self, p: &KernelProof) -> Result<(), ()> {
        self.root(&p.algebra)?;
        self.root(&p.additive)
    }
    fn wiring(&mut self, p: &adamw_wire_logup::Proof) -> Result<(), ()> {
        if p.witness_relations.len() > MAX_QUERY_VARIABLES
            || p.table_relations.len() > MAX_QUERY_VARIABLES
        {
            return Err(());
        }
        self.layers(&p.witness_layers)?;
        self.layers(&p.table_layers)?;
        self.root(&p.inverses)?;
        self.relation(&p.root_relation)?;
        for relation in p.witness_relations.iter().chain(&p.table_relations) {
            self.relation(relation)?;
        }
        Ok(())
    }
    fn bytes(&mut self, p: &super::adamw_logup_gkr::Proof) -> Result<(), ()> {
        if p.witness_relations.len() > MAX_QUERY_VARIABLES
            || p.table_relations.len() > MAX_QUERY_VARIABLES
        {
            return Err(());
        }
        self.root(&p.multiplicities)?;
        self.layers(&p.witness_layers)?;
        self.layers(&p.table_layers)?;
        self.root(&p.inverses)?;
        self.relation(&p.root_relation)?;
        for relation in p.witness_relations.iter().chain(&p.table_relations) {
            self.relation(relation)?;
        }
        Ok(())
    }
}
/// Check all newly declared tensor commitments across the composed packet.
///
/// The fifteen roots include raw state/gradient boundaries and byte queries.
/// Intentional source reuse by kernel/lookup/port equations is represented by
/// references, not additional entries in this inventory. Per-response PCS mask
/// trees are authenticated by their own protocol and are not tensor roots here.
pub fn validate(p: &Proof, targets: &[Root]) -> Result<(), ()> {
    if targets.len() != 15 {
        return Err(());
    }
    let mut inventory = Inventory {
        digests: HashSet::new(),
    };
    for root in [&p.statement.witness, &p.statement.operands, &p.ports] {
        inventory.root(root)?;
    }
    for root in targets {
        inventory.root(root)?;
    }
    inventory.kernel(&p.arithmetic.linear)?;
    inventory.kernel(&p.arithmetic.mul)?;
    inventory.wiring(&p.wire_reads)?;
    inventory.wiring(&p.port_reads)?;
    inventory.bytes(&p.bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adamw_native_private_pcs;
    use crate::adamw_native_sumcheck;
    use crate::goldilocks::Goldilocks2 as E;
    use ark_ff::Zero;
    struct Factory(u64);
    impl Factory {
        fn root(&mut self) -> Root {
            self.0 += 1;
            let mut digest = [0; 32];
            digest[..8].copy_from_slice(&self.0.to_le_bytes());
            Root {
                variables: pcs::MIN_VARIABLES,
                commitment: crate::hash_pcs::LigeroCommitment::with_hiding(digest, true),
            }
        }
        fn relation(&mut self) -> RelationProof {
            RelationProof {
                algebra: self.root(),
                additive: self.root(),
                mask_sum: E::zero(),
                mask_sum_open: empty(),
                sumcheck: adamw_native_sumcheck::Proof { rounds: vec![] },
                masked_values: [E::zero(); 6],
                additive_at: E::zero(),
                terminal_open: empty(),
            }
        }
        fn kernel(&mut self) -> KernelProof {
            KernelProof {
                algebra: self.root(),
                additive: self.root(),
                mask_sum: E::zero(),
                mask_sum_open: empty(),
                sumcheck: adamw_native_sumcheck::Proof { rounds: vec![] },
                masked_values: [E::zero(); 4],
                additive_at: E::zero(),
                terminal_open: empty(),
            }
        }
        fn layers(&mut self) -> Vec<LayerRoots> {
            vec![LayerRoots {
                p: self.root(),
                q: self.root(),
            }]
        }
        fn wiring(&mut self) -> adamw_wire_logup::Proof {
            adamw_wire_logup::Proof {
                witness_layers: self.layers(),
                table_layers: self.layers(),
                inverses: self.root(),
                root_relation: self.relation(),
                witness_relations: vec![self.relation()],
                table_relations: vec![self.relation()],
                leaf_open: empty(),
            }
        }
        fn bytes(&mut self) -> super::super::adamw_logup_gkr::Proof {
            super::super::adamw_logup_gkr::Proof {
                multiplicities: self.root(),
                witness_layers: self.layers(),
                table_layers: self.layers(),
                inverses: self.root(),
                root_relation: self.relation(),
                witness_relations: vec![self.relation()],
                table_relations: vec![self.relation()],
                leaf_open: empty(),
            }
        }
        fn packet(&mut self) -> (Proof, Vec<Root>) {
            let packet = Proof {
                statement: super::super::adamw_ssa_gkr::Statement {
                    shape_sha256: [0; 32],
                    context: vec![],
                    witness: self.root(),
                    operands: self.root(),
                    wires: 1,
                    operations: 0,
                },
                arithmetic: super::super::adamw_ssa_gkr::Proof {
                    constant: empty(),
                    linear: self.kernel(),
                    mul: self.kernel(),
                },
                ports: self.root(),
                wire_reads: self.wiring(),
                port_reads: self.wiring(),
                join: empty(),
                bytes: self.bytes(),
            };
            let targets = (0..15).map(|_| self.root()).collect();
            (packet, targets)
        }
    }
    fn empty() -> adamw_native_private_pcs::Proof {
        adamw_native_private_pcs::Proof { responses: vec![] }
    }
    #[test]
    fn distinct_tensor_inventory_passes_without_treating_source_references_as_new_roots() {
        let (p, targets) = Factory(0).packet();
        assert_eq!(validate(&p, &targets), Ok(()));
        // These synthetic packets only test root policy; they are not proofs.
        let mut few = targets;
        few.pop();
        assert_eq!(validate(&p, &few), Err(()));
    }
    #[test]
    fn cross_component_source_target_and_helper_aliases_reject() {
        let (p, targets) = Factory(0).packet();
        let mut bad = p.clone();
        bad.ports = bad.statement.witness.clone();
        assert!(validate(&bad, &targets).is_err());
        let mut bad_targets = targets.clone();
        bad_targets[0] = p.statement.operands.clone();
        assert!(validate(&p, &bad_targets).is_err());
        let mut bad = p.clone();
        bad.arithmetic.mul.algebra = bad.arithmetic.linear.additive.clone();
        assert!(validate(&bad, &targets).is_err());
        let mut bad = p.clone();
        bad.wire_reads.table_layers[0].p = bad.port_reads.witness_layers[0].q.clone();
        assert!(validate(&bad, &targets).is_err());
        let mut bad = p.clone();
        bad.bytes.multiplicities = targets[14].clone();
        assert!(validate(&bad, &targets).is_err());
        let mut bad = p.clone();
        bad.bytes.table_relations[0].additive = bad.statement.witness.clone();
        bad.bytes.table_relations[0].additive.variables += 1;
        assert!(validate(&bad, &targets).is_err());
        let mut bad_targets = targets.clone();
        bad_targets[1] = bad_targets[0].clone();
        assert!(validate(&p, &bad_targets).is_err());
    }
}
