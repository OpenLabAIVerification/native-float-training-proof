//! Fresh physical tensor-root inventory for one private SSA training packet.
//!
//! Source references inside lookup/join forms intentionally reuse roots and are
//! NOT new commitments. Every root listed here is created by an honest prover
//! as a distinct allocation. Rejecting aliases makes that packet policy
//! explicit; it does not prove fresh entropy or a PCS soundness/ZK theorem.
use super::argument::Proof;
use crate::adamw_logup_gkr::{LayerRoots, MAX_QUERY_VARIABLES, RelationProof};
use crate::adamw_native_private_pcs::{self as pcs, Root};
use crate::adamw_ssa_gkr::KernelProof;
use crate::adamw_wire_logup;
use std::collections::{HashMap, HashSet};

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
}

/// One canonical inventory of newly allocated internal tensor commitments.
/// Boundary endpoints are deliberately collected separately: composition may
/// reuse an endpoint, but must never reuse an internal helper allocation.
struct HelperRoots<'a> {
    roots: Vec<&'a Root>,
    profile: crate::adamw_logup_gkr::MaskProfile,
}
impl<'a> HelperRoots<'a> {
    fn root(&mut self, root: &'a Root) -> Result<(), ()> {
        self.roots.push(root);
        Ok(())
    }
    fn layers(&mut self, layers: &'a [LayerRoots]) -> Result<(), ()> {
        if layers.is_empty() || layers.len() > MAX_QUERY_VARIABLES + 1 {
            return Err(());
        }
        for layer in layers {
            self.root(&layer.p)?;
            self.root(&layer.q)?;
        }
        Ok(())
    }
    fn relation(&mut self, p: &'a RelationProof) -> Result<(), ()> {
        self.root(&p.algebra)?;
        match self.profile {
            crate::adamw_logup_gkr::MaskProfile::SeparateV1 => self.root(&p.additive),
            crate::adamw_logup_gkr::MaskProfile::PackedV1 => {
                if !crate::adamw_logup_gkr::same_root(&p.algebra, &p.additive) {
                    return Err(());
                }
                Ok(())
            }
        }
    }
    fn kernel(&mut self, p: &'a KernelProof) -> Result<(), ()> {
        self.root(&p.algebra)?;
        self.root(&p.additive)
    }
    fn wiring(&mut self, p: &'a adamw_wire_logup::Proof) -> Result<(), ()> {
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
    fn bytes(&mut self, p: &'a crate::adamw_logup_gkr::Proof) -> Result<(), ()> {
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

fn helper_roots(p: &Proof) -> Result<Vec<&Root>, ()> {
    helper_roots_with_profile(p, crate::adamw_logup_gkr::MaskProfile::SeparateV1)
}
pub(crate) fn helper_roots_with_profile(
    p: &Proof,
    profile: crate::adamw_logup_gkr::MaskProfile,
) -> Result<Vec<&Root>, ()> {
    if p.extra.len() > 2 || p.bytes.is_some() != p.byte_queries.is_some() {
        return Err(());
    }
    let mut inventory = HelperRoots {
        roots: Vec::new(),
        profile,
    };
    for root in [
        &p.arithmetic_statement.witness,
        &p.arithmetic_statement.operands,
        &p.ports,
    ] {
        inventory.root(root)?;
    }
    // This is an internal independently padded query column, even though its
    // root is public in the proof packet. It is never a reusable endpoint.
    if let Some(root) = &p.byte_queries {
        inventory.root(root)?;
    }
    inventory.kernel(&p.arithmetic.linear)?;
    inventory.kernel(&p.arithmetic.mul)?;
    inventory.wiring(&p.wire_reads)?;
    inventory.wiring(&p.port_reads)?;
    for chunk in &p.extra {
        if !crate::adamw_ssa_gkr::same_root(
            &chunk.statement.witness,
            &p.arithmetic_statement.witness,
        ) || chunk.statement.wires != p.arithmetic_statement.wires
            || !chunk.arithmetic.constant.responses.is_empty()
        {
            return Err(());
        }
        // The ONE shared witness is inventoried exactly once. Each additional
        // chunk has independently fresh operands, masks and wire helpers.
        inventory.root(&chunk.statement.operands)?;
        inventory.kernel(&chunk.arithmetic.linear)?;
        inventory.kernel(&chunk.arithmetic.mul)?;
        inventory.wiring(&chunk.wire_reads)?;
    }
    if let Some(bytes) = &p.bytes {
        inventory.bytes(bytes)?;
    }
    Ok(inventory.roots)
}
/// Check all newly declared tensor commitments across the composed packet.
///
/// Tensor boundary order and count are independently owned by the argument's
/// approved layout; this inventory additionally forbids physical root aliases.
/// Intentional source reuse by kernel/lookup/port equations is represented by
/// references, not additional entries in this inventory. Per-response PCS mask
/// trees are authenticated by their own protocol and are not tensor roots here.
pub fn validate(p: &Proof, targets: &[Root]) -> Result<(), ()> {
    validate_with_profile(p, targets, crate::adamw_logup_gkr::MaskProfile::SeparateV1)
}
pub fn validate_with_profile(
    p: &Proof,
    targets: &[Root],
    profile: crate::adamw_logup_gkr::MaskProfile,
) -> Result<(), ()> {
    let total = targets.len() + usize::from(p.byte_queries.is_some());
    if targets.is_empty()
        || total > super::step_layout::MAX_ROLES
        || p.joins.len() != total.div_ceil(super::step_layout::BATCH_SIZE)
    {
        return Err(());
    }
    let mut inventory = Inventory {
        digests: HashSet::new(),
    };
    for root in targets {
        inventory.root(root)?;
    }
    for root in helper_roots_with_profile(p, profile)? {
        inventory.root(root)?;
    }
    Ok(())
}

/// Check a complete declared composition BEFORE accepting its component proofs.
/// The caller must pass every packet and that packet's approved external roots.
/// This is a lifetime inventory, not an arithmetic or PCS proof verifier.
///
/// Endpoints may be reused across packets only with identical geometry/hiding
/// metadata; each target consumes one native opening per packet. Internal roots
/// (including private byte columns) must be globally fresh and disjoint from
/// ALL endpoints, including endpoints of packets appearing later in the list.
/// Per-response PCS mask trees remain governed by their own protocol.
pub fn validate_composition(packets: &[(&Proof, &[Root])]) -> Result<(), ()> {
    validate_composition_with_charges(packets, &[])
}

/// Include direct native PCS joins in the SAME complete lifetime inventory.
/// `extra` must be reconstructed from every approved join plan, never copied
/// from a prover's claimed opening count. Join-only roots become endpoints
/// before ANY helper allocation is inspected, including helpers in earlier
/// packets. One positive charge is one physical native PCS opening occurrence.
pub fn validate_composition_with_charges(
    packets: &[(&Proof, &[Root])],
    extra: &[(Root, usize)],
) -> Result<(), ()> {
    validate_composition_with_charges_and_profile(
        packets,
        extra,
        crate::adamw_logup_gkr::MaskProfile::SeparateV1,
    )
}

pub fn validate_composition_with_profile(
    packets: &[(&Proof, &[Root])],
    profile: crate::adamw_logup_gkr::MaskProfile,
) -> Result<(), ()> {
    validate_composition_with_charges_and_profile(packets, &[], profile)
}

pub fn validate_composition_with_charges_and_profile(
    packets: &[(&Proof, &[Root])],
    extra: &[(Root, usize)],
    profile: crate::adamw_logup_gkr::MaskProfile,
) -> Result<(), ()> {
    let expected = packets
        .iter()
        .map(|(_, roots)| roots.to_vec())
        .collect::<Vec<_>>();
    let mut census = CompositionInventory::new_with_profile(&expected, extra, profile)?;
    for &(packet, targets) in packets {
        census.record_packet(packet, targets)?;
    }
    census.finish()
}

/// A bounded streaming inventory: only approved root metadata and physical
/// digests survive each packet. This is NOT a cryptographic proof verifier.
/// The enclosing verifier must also verify every packet's approved arithmetic,
/// contexts, joins and public statement, and accept only after finish succeeds.
/// All expected endpoint sets and direct-join charges are supplied up front;
/// discovering endpoints from packets as they arrive would permit helper aliases.
pub struct CompositionInventory {
    profile: crate::adamw_logup_gkr::MaskProfile,
    expected: Vec<Vec<Root>>,
    inventory: Inventory,
    next: usize,
    poisoned: bool,
}
pub const MAX_COMPOSITION_PACKETS: usize = 512;
impl CompositionInventory {
    pub fn new(expected: &[Vec<Root>], extra: &[(Root, usize)]) -> Result<Self, ()> {
        Self::new_with_profile(
            expected,
            extra,
            crate::adamw_logup_gkr::MaskProfile::SeparateV1,
        )
    }
    /// Select the protocol before any endpoint/helper allocation is inspected.
    pub fn new_with_profile(
        expected: &[Vec<Root>],
        extra: &[(Root, usize)],
        profile: crate::adamw_logup_gkr::MaskProfile,
    ) -> Result<Self, ()> {
        if (expected.is_empty() && extra.is_empty()) || expected.len() > MAX_COMPOSITION_PACKETS {
            return Err(());
        }
        let mut endpoints: HashMap<[u8; 32], (usize, bool, usize)> = HashMap::new();
        let mut charge = |root: &Root, count: usize| -> Result<(), ()> {
            if count == 0 || count > pcs::MAX_NATIVE_OPENINGS {
                return Err(());
            }
            pcs::geometry(root).map_err(|_| ())?;
            let entry = endpoints.entry(root.commitment.root).or_insert((
                root.variables,
                root.commitment.hide,
                0,
            ));
            if entry.0 != root.variables || entry.1 != root.commitment.hide {
                return Err(());
            }
            entry.2 = entry.2.checked_add(count).ok_or(())?;
            if entry.2 > pcs::MAX_NATIVE_OPENINGS {
                return Err(());
            }
            Ok(())
        };
        for targets in expected {
            if targets.is_empty() || targets.len() > super::step_layout::MAX_ROLES {
                return Err(());
            }
            let mut seen = HashSet::new();
            for root in targets {
                if !seen.insert(root.commitment.root) {
                    return Err(());
                }
                charge(root, 1)?;
            }
        }
        for (root, count) in extra {
            charge(root, *count)?;
        }
        Ok(Self {
            profile,
            expected: expected.to_vec(),
            inventory: Inventory {
                digests: endpoints.keys().copied().collect(),
            },
            next: 0,
            poisoned: false,
        })
    }
    /// Consume the next expected packet's helper roots. Exact target order and
    /// metadata must match the predeclared list. An error permanently poisons
    /// this inventory; retrying a partial insertion cannot recover acceptance.
    pub fn record_packet(&mut self, packet: &Proof, targets: &[Root]) -> Result<(), ()> {
        if self.poisoned {
            return Err(());
        }
        self.poisoned = true;
        if self.next >= self.expected.len() {
            return Err(());
        }
        let expected = &self.expected[self.next];
        if expected.len() != targets.len()
            || expected
                .iter()
                .zip(targets)
                .any(|(a, b)| !crate::adamw_ssa_gkr::same_root(a, b))
        {
            return Err(());
        }
        validate_with_profile(packet, targets, self.profile)?;
        for root in helper_roots_with_profile(packet, self.profile)? {
            self.inventory.root(root)?;
        }
        self.next += 1;
        self.poisoned = false;
        Ok(())
    }
    pub fn recorded(&self) -> usize {
        self.next
    }
    pub fn expected_packets(&self) -> usize {
        self.expected.len()
    }
    pub fn finish(self) -> Result<(), ()> {
        if self.poisoned || self.next != self.expected.len() {
            Err(())
        } else {
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
        fn bytes(&mut self) -> crate::adamw_logup_gkr::Proof {
            crate::adamw_logup_gkr::Proof {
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
        fn chunk(&mut self, witness: Root) -> super::super::argument::ArithmeticChunk {
            super::super::argument::ArithmeticChunk {
                statement: crate::adamw_ssa_gkr::Statement {
                    shape_sha256: [1; 32],
                    context: b"chunk".to_vec(),
                    witness,
                    operands: self.root(),
                    wires: 2,
                    operations: 1,
                },
                arithmetic: crate::adamw_ssa_gkr::Proof {
                    constant: empty(),
                    linear: self.kernel(),
                    mul: self.kernel(),
                },
                wire_reads: self.wiring(),
            }
        }
        fn packet(&mut self, n: usize, bytes: bool) -> (Proof, Vec<Root>) {
            let p = Proof {
                arithmetic_statement: crate::adamw_ssa_gkr::Statement {
                    shape_sha256: [0; 32],
                    context: vec![],
                    witness: self.root(),
                    operands: self.root(),
                    wires: 2,
                    operations: 0,
                },
                arithmetic: crate::adamw_ssa_gkr::Proof {
                    constant: empty(),
                    linear: self.kernel(),
                    mul: self.kernel(),
                },
                ports: self.root(),
                wire_reads: self.wiring(),
                port_reads: self.wiring(),
                joins: (0..(n + usize::from(bytes))
                    .div_ceil(super::super::step_layout::BATCH_SIZE))
                    .map(|_| empty())
                    .collect(),
                extra: vec![],
                byte_queries: bytes.then(|| self.root()),
                bytes: bytes.then(|| self.bytes()),
            };
            let targets = (0..n).map(|_| self.root()).collect();
            (p, targets)
        }
    }
    fn empty() -> pcs::Proof {
        pcs::Proof { responses: vec![] }
    }
    #[test]
    fn whole_step_inventory_accepts_distinct_roots_with_or_without_private_byte_lookup() {
        // Synthetic inventory fixtures only: empty protocol messages are NOT proofs.
        for (count, bytes) in [(18, false), (24, false), (24, true), (25, true)] {
            let (p, targets) = Factory(0).packet(count, bytes);
            assert_eq!(validate(&p, &targets), Ok(()));
        }
    }
    #[test]
    fn aliases_across_boundaries_wiring_and_masks_are_rejected() {
        let (mut p, targets) = Factory(0).packet(24, false);
        p.ports = p.arithmetic_statement.witness.clone();
        assert!(validate(&p, &targets).is_err());
        let (p, mut targets) = Factory(0).packet(24, false);
        targets[0] = p.arithmetic_statement.operands.clone();
        assert!(validate(&p, &targets).is_err());
        let (p, mut targets) = Factory(0).packet(24, false);
        targets[1] = targets[0].clone();
        assert!(validate(&p, &targets).is_err());
        let (mut p, targets) = Factory(0).packet(24, false);
        p.arithmetic.mul.additive = p.arithmetic.linear.algebra.clone();
        assert!(validate(&p, &targets).is_err());
        let (mut p, targets) = Factory(0).packet(24, false);
        p.port_reads.table_layers[0].p = p.wire_reads.witness_layers[0].q.clone();
        assert!(validate(&p, &targets).is_err());
        let (mut p, targets) = Factory(0).packet(25, true);
        p.bytes.as_mut().unwrap().multiplicities = p.byte_queries.as_ref().unwrap().clone();
        assert!(validate(&p, &targets).is_err());
    }
    #[test]
    fn bounded_chunks_share_only_the_authenticated_witness() {
        let mut f = Factory(0);
        let (mut p, targets) = f.packet(24, false);
        for _ in 0..2 {
            p.extra
                .push(f.chunk(p.arithmetic_statement.witness.clone()));
        }
        assert!(validate(&p, &targets).is_ok());
        p.extra
            .push(f.chunk(p.arithmetic_statement.witness.clone()));
        assert!(validate(&p, &targets).is_err());
        p.extra.pop();
        p.extra[0].statement.witness = f.root();
        assert!(validate(&p, &targets).is_err());
        p.extra[0].statement.witness = p.arithmetic_statement.witness.clone();
        p.extra[0].statement.operands = p.arithmetic_statement.operands.clone();
        assert!(validate(&p, &targets).is_err());
        p.extra[0].statement.operands = f.root();
        p.extra[1].arithmetic.linear.algebra = p.extra[0].arithmetic.mul.additive.clone();
        assert!(validate(&p, &targets).is_err());
    }
    #[test]
    fn chunk_constant_openings_are_forbidden_by_the_global_lifetime_policy() {
        let mut f = Factory(0);
        let (mut p, targets) = f.packet(24, false);
        p.extra
            .push(f.chunk(p.arithmetic_statement.witness.clone()));
        p.extra[0]
            .arithmetic
            .constant
            .responses
            .push(pcs::Response {
                mask_root: [0; 32],
                blended: vec![],
                code_blind_root: [0; 32],
                code_test: vec![],
                queries: vec![],
            });
        assert!(validate(&p, &targets).is_err());
    }
    #[test]
    fn relabelled_digest_and_missing_join_do_not_create_new_authority() {
        let (mut p, targets) = Factory(0).packet(24, false);
        p.port_reads.inverses = p.arithmetic_statement.witness.clone();
        p.port_reads.inverses.variables += 1;
        assert!(validate(&p, &targets).is_err());
        let (mut p, targets) = Factory(0).packet(24, false);
        p.joins.pop();
        assert!(validate(&p, &targets).is_err());
        let (mut p, targets) = Factory(0).packet(24, false);
        p.wire_reads.witness_layers.clear();
        assert!(validate(&p, &targets).is_err());
        let (mut p, targets) = Factory(0).packet(24, true);
        p.byte_queries = None;
        assert!(validate(&p, &targets).is_err());
        let (mut p, targets) = Factory(0).packet(24, true);
        p.bytes = None;
        assert!(validate(&p, &targets).is_err());
        let (mut p, targets) = Factory(0).packet(24, true);
        p.byte_queries = Some(targets[0].clone());
        assert!(validate(&p, &targets).is_err());
    }

    #[test]
    fn composition_allows_the_same_raw_gradient_endpoint_in_distinct_packets() {
        // Structural inventories only: these synthetic messages are NOT proofs.
        let mut f = Factory(0);
        let (first, a) = f.packet(2, true);
        let (second, mut b) = f.packet(12, true);
        b[5] = a[1].clone(); // FP32 backward output -> raw AdamW gradient input
        assert!(validate(&first, &a).is_ok());
        assert!(validate(&second, &b).is_ok());
        assert!(validate_composition(&[(&first, &a), (&second, &b)]).is_ok());
        assert!(validate_composition(&[]).is_err());
    }

    #[test]
    fn composition_rejects_cross_packet_helper_and_byte_column_aliases() {
        let mut f = Factory(0);
        let (first, a) = f.packet(2, true);
        let (mut second, b) = f.packet(2, true);
        second.arithmetic.linear.algebra = first.port_reads.inverses.clone();
        assert!(validate(&second, &b).is_ok());
        assert!(validate_composition(&[(&first, &a), (&second, &b)]).is_err());

        let (mut second, b) = f.packet(2, true);
        second.byte_queries = first.byte_queries.clone();
        assert!(validate(&second, &b).is_ok());
        assert!(validate_composition(&[(&first, &a), (&second, &b)]).is_err());
    }

    #[test]
    fn composition_rejects_helper_aliasing_another_packets_endpoint_in_either_order() {
        let mut f = Factory(0);
        let (first, a) = f.packet(2, true);
        let (second, mut b) = f.packet(2, true);
        b[0] = first.wire_reads.table_layers[0].q.clone();
        assert!(validate(&first, &a).is_ok());
        assert!(validate(&second, &b).is_ok());
        assert!(validate_composition(&[(&first, &a), (&second, &b)]).is_err());
        assert!(validate_composition(&[(&second, &b), (&first, &a)]).is_err());
    }

    #[test]
    fn composition_counts_native_endpoint_openings_and_rejects_the_sixth_use() {
        let mut f = Factory(0);
        let shared_endpoint = f.root();
        let mut packets = Vec::new();
        for _ in 0..pcs::MAX_NATIVE_OPENINGS + 1 {
            let (packet, mut targets) = f.packet(2, true);
            targets[0] = shared_endpoint.clone();
            packets.push((packet, targets));
        }
        let views = packets
            .iter()
            .map(|(packet, targets)| (packet, targets.as_slice()))
            .collect::<Vec<_>>();
        assert!(validate_composition(&views[..pcs::MAX_NATIVE_OPENINGS]).is_ok());
        assert!(validate_composition(&views).is_err());
    }

    #[test]
    fn composition_cannot_reset_a_reused_digest_by_relabelling_its_geometry() {
        let mut f = Factory(0);
        let (first, a) = f.packet(2, true);
        let (second, mut b) = f.packet(2, true);
        b[0] = a[0].clone();
        b[0].variables += 1;
        // Both geometries individually qualify for hiding; the physical digest
        // still denotes one allocation and cannot acquire a second geometry.
        assert!(validate(&first, &a).is_ok());
        assert!(validate(&second, &b).is_ok());
        assert!(validate_composition(&[(&first, &a), (&second, &b)]).is_err());
    }

    #[test]
    fn direct_join_charges_share_the_complete_native_lifetime() {
        let mut f = Factory(0);
        let (packet, targets) = f.packet(2, true);
        let extra = vec![(targets[0].clone(), 4)];
        assert!(validate_composition_with_charges(&[(&packet, &targets)], &extra).is_ok());
        let mut sixth = extra;
        sixth.push((targets[0].clone(), 1));
        assert!(validate_composition_with_charges(&[(&packet, &targets)], &sixth).is_err());
        for count in [0, pcs::MAX_NATIVE_OPENINGS + 1, usize::MAX] {
            assert!(
                validate_composition_with_charges(&[(&packet, &targets)], &[(f.root(), count)])
                    .is_err()
            );
        }
    }

    #[test]
    fn join_only_roots_cannot_alias_any_packet_helper() {
        let mut f = Factory(0);
        let (first, a) = f.packet(2, true);
        let (second, b) = f.packet(2, true);
        let ordinary = vec![(f.root(), 2)];
        assert!(
            validate_composition_with_charges(&[(&first, &a), (&second, &b)], &ordinary).is_ok()
        );
        for root in [
            first.arithmetic_statement.witness.clone(),
            second.ports.clone(),
            first.byte_queries.clone().unwrap(),
            second.wire_reads.table_layers[0].p.clone(),
        ] {
            let extra = vec![(root, 1)];
            assert!(
                validate_composition_with_charges(&[(&first, &a), (&second, &b)], &extra).is_err()
            );
            assert!(
                validate_composition_with_charges(&[(&second, &b), (&first, &a)], &extra).is_err()
            );
        }
    }

    #[test]
    fn relabelled_direct_join_roots_do_not_reset_the_physical_budget() {
        let mut f = Factory(0);
        let (packet, targets) = f.packet(2, true);
        let mut relabelled = targets[0].clone();
        relabelled.variables += 1;
        assert!(pcs::geometry(&relabelled).is_ok());
        assert!(
            validate_composition_with_charges(&[(&packet, &targets)], &[(relabelled, 1)]).is_err()
        );
        let joined = f.root();
        assert!(
            validate_composition_with_charges(&[], &[(joined.clone(), 2), (joined, 3)]).is_ok()
        );
        assert!(validate_composition_with_charges(&[], &[]).is_err());
    }

    #[test]
    fn streaming_inventory_requires_every_preapproved_packet_in_order() {
        let mut f = Factory(0);
        let (first, a) = f.packet(2, true);
        let (second, b) = f.packet(2, true);
        let expected = vec![a.clone(), b.clone()];
        let mut census = CompositionInventory::new(&expected, &[]).unwrap();
        assert_eq!(census.expected_packets(), 2);
        census.record_packet(&first, &a).unwrap();
        assert_eq!(census.recorded(), 1);
        assert!(census.finish().is_err());
        let mut census = CompositionInventory::new(&expected, &[]).unwrap();
        census.record_packet(&first, &a).unwrap();
        census.record_packet(&second, &b).unwrap();
        assert!(census.finish().is_ok());
        let mut census = CompositionInventory::new(&expected, &[]).unwrap();
        assert!(census.record_packet(&second, &b).is_err());
        assert!(census.record_packet(&first, &a).is_err());
        assert!(census.finish().is_err());
        let mut census = CompositionInventory::new(&expected, &[]).unwrap();
        census.record_packet(&first, &a).unwrap();
        census.record_packet(&second, &b).unwrap();
        assert!(census.record_packet(&second, &b).is_err());
        assert!(census.finish().is_err());
    }

    #[test]
    fn streaming_inventory_knows_future_and_join_only_endpoints_before_helpers() {
        let mut f = Factory(0);
        let (first, a) = f.packet(2, true);
        let (_second, mut b) = f.packet(2, true);
        b[0] = first.port_reads.inverses.clone();
        let mut census = CompositionInventory::new(&[a.clone(), b], &[]).unwrap();
        assert!(census.record_packet(&first, &a).is_err());
        assert!(census.finish().is_err());
        let (third, c) = f.packet(2, true);
        let extra = vec![(third.ports.clone(), 1)];
        let mut census = CompositionInventory::new(&[a.clone(), c.clone()], &extra).unwrap();
        census.record_packet(&first, &a).unwrap();
        assert!(census.record_packet(&third, &c).is_err());
        assert!(census.finish().is_err());
        // Join-only endpoints are reserved even when the conflicting helper
        // would otherwise be inspected in a much later streamed packet.
        let mut census =
            CompositionInventory::new(&[a.clone()], &[(first.ports.clone(), 1)]).unwrap();
        assert!(census.record_packet(&first, &a).is_err());
        assert!(census.finish().is_err());
    }

    fn packed(packet: &mut Proof) {
        fn relation(p: &mut RelationProof) {
            p.additive = p.algebra.clone();
        }
        fn wiring(p: &mut adamw_wire_logup::Proof) {
            relation(&mut p.root_relation);
            for r in p.witness_relations.iter_mut().chain(&mut p.table_relations) {
                relation(r);
            }
        }
        wiring(&mut packet.wire_reads);
        wiring(&mut packet.port_reads);
        for chunk in &mut packet.extra {
            wiring(&mut chunk.wire_reads);
        }
        if let Some(b) = &mut packet.bytes {
            relation(&mut b.root_relation);
            for r in b.witness_relations.iter_mut().chain(&mut b.table_relations) {
                relation(r);
            }
        }
    }
    #[test]
    fn packed_composition_requires_explicit_profile_and_rejects_cross_packet_mask_aliases() {
        use crate::adamw_logup_gkr::MaskProfile;
        // Synthetic inventory fixtures, not cryptographic proofs.
        let mut f = Factory(0);
        let (mut a, ar) = f.packet(2, true);
        let (mut b, br) = f.packet(2, true);
        packed(&mut a);
        packed(&mut b);
        assert!(
            validate_composition_with_profile(&[(&a, &ar), (&b, &br)], MaskProfile::PackedV1)
                .is_ok()
        );
        assert!(validate_composition(&[(&a, &ar), (&b, &br)]).is_err());
        let mut expected = vec![ar.clone(), br.clone()];
        let mut census =
            CompositionInventory::new_with_profile(&expected, &[], MaskProfile::PackedV1).unwrap();
        census.record_packet(&a, &ar).unwrap();
        assert!(census.finish().is_err());
        b.port_reads.root_relation.algebra = a.wire_reads.root_relation.algebra.clone();
        b.port_reads.root_relation.additive = b.port_reads.root_relation.algebra.clone();
        assert!(validate_with_profile(&b, &br, MaskProfile::PackedV1).is_ok());
        let mut census =
            CompositionInventory::new_with_profile(&expected, &[], MaskProfile::PackedV1).unwrap();
        census.record_packet(&a, &ar).unwrap();
        assert!(census.record_packet(&b, &br).is_err());
        assert!(census.record_packet(&b, &br).is_err());
        assert!(census.finish().is_err());
        expected[1][0] = a.wire_reads.root_relation.algebra.clone();
        let mut census =
            CompositionInventory::new_with_profile(&expected, &[], MaskProfile::PackedV1).unwrap();
        assert!(census.record_packet(&a, &ar).is_err());
        assert!(census.finish().is_err());
    }
    #[test]
    fn packed_inventory_rejects_metadata_relabelling_mixed_profile_and_join_only_aliases() {
        use crate::adamw_logup_gkr::MaskProfile;
        let mut f = Factory(0);
        let (mut a, ar) = f.packet(2, true);
        packed(&mut a);
        let (b, br) = f.packet(2, true);
        assert!(
            validate_composition_with_profile(&[(&a, &ar), (&b, &br)], MaskProfile::PackedV1)
                .is_err()
        );
        let alias = a.wire_reads.root_relation.algebra.clone();
        assert!(
            validate_composition_with_charges_and_profile(
                &[(&a, &ar)],
                &[(alias, 1)],
                MaskProfile::PackedV1
            )
            .is_err()
        );
        a.wire_reads.root_relation.additive.variables += 1;
        assert!(validate_with_profile(&a, &ar, MaskProfile::PackedV1).is_err());
    }
}
