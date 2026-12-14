//! Complete bounded CPU linear-layer composition, including terminal metadata.
//!
//! The first48 packet positions and all numerical programs/contexts retain the
//! existing optimizer protocol. Packet48 supplies the metadata proof over the
//! SAME layer endpoints. Every argument and canonical join must verify before
//! the one full-lifetime inventory can finish. Statement validation, a packet
//! counter or an inventory alone is never a complete-layer proof.
//! Native PCS/masking/LogUp/Fiat-Shamir composition assumptions remain explicit;
//! this module establishes no new aggregate security theorem or bit claim.
use super::{
    argument, argument_root_policy::CompositionInventory, compiled_backward, compiled_forward,
    compiled_initial, compiled_input, compiled_layer as layer, compiled_loss, compiled_metadata,
    compiled_norm, compiled_optimizer as optimizer, compiled_prefix as prefix, fp8_conversion,
    global_word_join as join,
};
use crate::{adamw_native_private_pcs::Root, adamw_ssa::Program};

pub type Statement = optimizer::Statement;
pub const OPTIMIZER_ARITHMETIC_PACKETS: usize = prefix::STAGES.len() + 1 + optimizer::BATCH_COUNT;
pub const JOIN_PACKETS: usize = 1 + optimizer::PAGE_COUNT;
pub const METADATA_PACKET: usize = OPTIMIZER_ARITHMETIC_PACKETS + JOIN_PACKETS;
pub const METADATA_INDEX: usize = METADATA_PACKET;
pub const TOTAL_PACKETS: usize = METADATA_PACKET + 1;
pub const ARITHMETIC_PACKETS: usize = OPTIMIZER_ARITHMETIC_PACKETS + 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Statement,
    Index,
    Kind,
    Order,
    Poisoned,
    Program,
    Proof,
    Join,
    Inventory,
    Incomplete,
    Size,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PacketKind {
    Prefix(layer::Stage),
    Norm,
    OptimizerBatch(usize),
    SnapshotJoin,
    PageJoin(usize),
    Metadata,
}
impl PacketKind {
    pub fn is_argument(self) -> bool {
        !matches!(self, Self::SnapshotJoin | Self::PageJoin(_))
    }
}

pub fn packet_kind(index: usize) -> Result<PacketKind, Error> {
    if index < prefix::STAGES.len() {
        Ok(PacketKind::Prefix(prefix::STAGES[index]))
    } else if index == prefix::STAGES.len() {
        Ok(PacketKind::Norm)
    } else if index < OPTIMIZER_ARITHMETIC_PACKETS {
        let batch = index - prefix::STAGES.len() - 1;
        optimizer::batch_spec(batch).map_err(|_| Error::Index)?;
        Ok(PacketKind::OptimizerBatch(batch))
    } else if index == OPTIMIZER_ARITHMETIC_PACKETS {
        Ok(PacketKind::SnapshotJoin)
    } else if index < METADATA_PACKET {
        Ok(PacketKind::PageJoin(
            index - OPTIMIZER_ARITHMETIC_PACKETS - 1,
        ))
    } else if index == METADATA_PACKET {
        Ok(PacketKind::Metadata)
    } else {
        Err(Error::Index)
    }
}

/// Verifier-owned equations, port map, roots and context for ONE argument.
/// Returned data are not a certificate that the argument or layer was proved.
pub struct ApprovedArgument {
    pub program: Program,
    pub groups: Vec<(String, Vec<usize>)>,
    pub roots: Vec<Root>,
    pub context: Vec<u8>,
}

pub fn argument_roots(st: &Statement, index: usize) -> Result<Vec<Root>, Error> {
    optimizer::validate_statement(st).map_err(|_| Error::Statement)?;
    match packet_kind(index)? {
        PacketKind::Prefix(stage) => prefix::roots(&st.layer, stage).map_err(|_| Error::Statement),
        PacketKind::Norm => optimizer::norm_roots(st)
            .map(|roots| roots.to_vec())
            .map_err(|_| Error::Statement),
        PacketKind::OptimizerBatch(batch) => optimizer::batch_root(st, batch)
            .map(|root| vec![root.clone()])
            .map_err(|_| Error::Statement),
        PacketKind::Metadata => compiled_metadata::expected_roots(&st.layer)
            .map(|roots| roots.to_vec())
            .map_err(|_| Error::Statement),
        _ => Err(Error::Kind),
    }
}

pub fn approved_argument(st: &Statement, index: usize) -> Result<ApprovedArgument, Error> {
    let roots = argument_roots(st, index)?;
    let l = &st.layer;
    let (program, groups, context) = match packet_kind(index)? {
        PacketKind::Prefix(layer::Stage::FreshDomainAndComputeState) => {
            let (p, g) = compiled_initial::approved().map_err(|_| Error::Program)?;
            (
                p,
                g,
                compiled_initial::context(l).map_err(|_| Error::Statement)?,
            )
        }
        PacketKind::Prefix(layer::Stage::MasterConversion) => {
            let s = layer::master_conversion_statement(l).map_err(|_| Error::Statement)?;
            let (p, g) = fp8_conversion::approved(&s.scope).map_err(|_| Error::Program)?;
            (
                p,
                g,
                fp8_conversion::context(&s).map_err(|_| Error::Statement)?,
            )
        }
        PacketKind::Prefix(layer::Stage::InputAndSeedQuantization) => {
            let (p, g) = compiled_input::approved().map_err(|_| Error::Program)?;
            (
                p,
                g,
                compiled_input::context(l).map_err(|_| Error::Statement)?,
            )
        }
        PacketKind::Prefix(layer::Stage::ForwardDot) => {
            let (p, g) = compiled_forward::approved().map_err(|_| Error::Program)?;
            (
                p,
                g,
                compiled_forward::context(l).map_err(|_| Error::Statement)?,
            )
        }
        PacketKind::Prefix(layer::Stage::SyntheticLoss) => {
            let (p, g) = compiled_loss::approved().map_err(|_| Error::Program)?;
            (
                p,
                g,
                compiled_loss::context(l).map_err(|_| Error::Statement)?,
            )
        }
        PacketKind::Prefix(layer::Stage::CustomBackward) => {
            let (p, g) = compiled_backward::approved().map_err(|_| Error::Program)?;
            (
                p,
                g,
                compiled_backward::context(l).map_err(|_| Error::Statement)?,
            )
        }
        PacketKind::Norm => {
            let (p, g) = compiled_norm::approved().map_err(|_| Error::Program)?;
            (
                p,
                g,
                optimizer::norm_context(st).map_err(|_| Error::Statement)?,
            )
        }
        PacketKind::OptimizerBatch(batch) => {
            let (p, g) = optimizer::approved_batch(batch).map_err(|_| Error::Program)?;
            (
                p,
                g,
                optimizer::batch_context(st, batch).map_err(|_| Error::Statement)?,
            )
        }
        PacketKind::Metadata => {
            let (p, g) = compiled_metadata::approved().map_err(|_| Error::Program)?;
            (
                p,
                g,
                compiled_metadata::context(l).map_err(|_| Error::Statement)?,
            )
        }
        _ => return Err(Error::Kind),
    };
    Ok(ApprovedArgument {
        program,
        groups,
        roots,
        context,
    })
}

pub fn verify_argument(st: &Statement, index: usize, proof: &argument::Proof) -> Result<(), Error> {
    let a = approved_argument(st, index)?;
    argument::verify(&a.program, &a.groups, &a.roots, &a.context, proof).map_err(|_| Error::Proof)
}
pub fn join_plan(index: usize) -> Result<join::Plan, Error> {
    match packet_kind(index)? {
        PacketKind::SnapshotJoin => optimizer::snapshot_plan().map_err(|_| Error::Join),
        PacketKind::PageJoin(page) => optimizer::page_plan(page).map_err(|_| Error::Join),
        _ => Err(Error::Kind),
    }
}
pub fn verify_join(st: &Statement, index: usize, proof: &join::Proof) -> Result<(), Error> {
    match packet_kind(index)? {
        PacketKind::SnapshotJoin => {
            optimizer::verify_snapshot_join(st, proof).map_err(|_| Error::Join)
        }
        PacketKind::PageJoin(page) => {
            optimizer::verify_page_join(st, page, proof).map_err(|_| Error::Join)
        }
        _ => Err(Error::Kind),
    }
}

/// Forty expected arithmetic packets, in recording order. The nine joins are
/// additionally enforced by the typed49-packet schedule, not by this census.
pub fn expected_arguments(st: &Statement) -> Result<Vec<Vec<Root>>, Error> {
    let mut roots = optimizer::expected_packets(st).map_err(|_| Error::Statement)?;
    roots.push(argument_roots(st, METADATA_PACKET)?);
    Ok(roots)
}
/// Same total endpoint charges as the partial optimizer's metadata reservation.
/// Here metadata is an ACTUAL required packet, so only direct joins are extras;
/// adding the old metadata reservation again would double-charge its endpoints.
pub fn inventory(st: &Statement) -> Result<CompositionInventory, Error> {
    CompositionInventory::new(
        &expected_arguments(st)?,
        &optimizer::join_opening_charges(st).map_err(|_| Error::Inventory)?,
    )
    .map_err(|_| Error::Inventory)
}

#[derive(Default)]
struct Progress {
    next: usize,
    poisoned: bool,
}
impl Progress {
    fn begin(&mut self, index: usize, argument: bool) -> Result<(), Error> {
        if self.poisoned {
            return Err(Error::Poisoned);
        }
        self.poisoned = true;
        if index != self.next {
            return Err(Error::Order);
        }
        if packet_kind(index)?.is_argument() != argument {
            return Err(Error::Kind);
        }
        Ok(())
    }
    fn accepted(&mut self) {
        self.next += 1;
        self.poisoned = false;
    }
    fn finish(&self) -> Result<(), Error> {
        if self.poisoned {
            Err(Error::Poisoned)
        } else if self.next != TOTAL_PACKETS {
            Err(Error::Incomplete)
        } else {
            Ok(())
        }
    }
}

/// The public-only full composition verifier. No method imports private prover
/// state, trusts a supplied Program, or permits resetting an opening inventory.
pub struct Verifier {
    statement: Statement,
    census: CompositionInventory,
    progress: Progress,
}
impl Verifier {
    pub fn new(statement: Statement) -> Result<Self, Error> {
        let census = inventory(&statement)?;
        Ok(Self {
            statement,
            census,
            progress: Progress::default(),
        })
    }
    pub fn statement(&self) -> &Statement {
        &self.statement
    }
    pub fn next_packet(&self) -> usize {
        self.progress.next
    }
    pub fn recorded_arguments(&self) -> usize {
        self.census.recorded()
    }
    fn argument_after_begin(&mut self, index: usize, proof: &argument::Proof) -> Result<(), Error> {
        verify_argument(&self.statement, index, proof)?;
        self.census
            .record_packet(proof, &argument_roots(&self.statement, index)?)
            .map_err(|_| Error::Inventory)?;
        self.progress.accepted();
        Ok(())
    }
    pub fn accept_argument(&mut self, index: usize, proof: &argument::Proof) -> Result<(), Error> {
        self.progress.begin(index, true)?;
        self.argument_after_begin(index, proof)
    }
    pub fn accept_argument_bytes(&mut self, index: usize, bytes: &[u8]) -> Result<(), Error> {
        self.progress.begin(index, true)?;
        if bytes.len() > argument::MAX_PROOF_BYTES {
            return Err(Error::Size);
        }
        let proof = argument::proof_from_bytes(bytes).map_err(|_| Error::Proof)?;
        self.argument_after_begin(index, &proof)
    }
    pub fn accept_join(&mut self, index: usize, proof: &join::Proof) -> Result<(), Error> {
        self.progress.begin(index, false)?;
        verify_join(&self.statement, index, proof)?;
        self.progress.accepted();
        Ok(())
    }
    pub fn accept_join_bytes(&mut self, index: usize, bytes: &[u8]) -> Result<(), Error> {
        self.progress.begin(index, false)?;
        if bytes.len() > join::MAX_PROOF_BYTES {
            return Err(Error::Size);
        }
        let proof = join::proof_from_bytes(&join_plan(index)?, bytes).map_err(|_| Error::Proof)?;
        verify_join(&self.statement, index, &proof)?;
        self.progress.accepted();
        Ok(())
    }
    /// Consumes the verifier. Success requires every argument, every join, and
    /// the full metadata-inclusive census; partial optimizer acceptance fails.
    pub fn finish(self) -> Result<(), Error> {
        self.progress.finish()?;
        self.census.finish().map_err(|_| Error::Inventory)
    }
}

#[cfg(test)]
mod schedule_tests {
    use super::*;
    fn through(last: usize) -> Progress {
        let mut p = Progress::default();
        for index in 0..=last {
            p.begin(index, packet_kind(index).unwrap().is_argument())
                .unwrap();
            p.accepted();
        }
        p
    }
    #[test]
    fn terminal_metadata_is_required_in_the_order_machine_but_not_a_proof_by_itself() {
        assert_eq!(
            through(METADATA_PACKET - 1).finish(),
            Err(Error::Incomplete)
        );
        let mut p = through(METADATA_PACKET - 1);
        assert_eq!(p.begin(METADATA_PACKET, false), Err(Error::Kind));
        assert_eq!(p.finish(), Err(Error::Poisoned));
        let mut p = through(METADATA_PACKET);
        assert_eq!(p.begin(METADATA_PACKET, true), Err(Error::Order));
        assert_eq!(p.finish(), Err(Error::Poisoned));
    }
    #[test]
    fn no_missing_reordered_duplicate_or_unknown_packet_can_finish_the_schedule() {
        for bad in [
            1,
            OPTIMIZER_ARITHMETIC_PACKETS,
            METADATA_PACKET,
            TOTAL_PACKETS,
        ] {
            let mut p = Progress::default();
            assert!(p.begin(bad, true).is_err());
            assert_eq!(p.begin(0, true), Err(Error::Poisoned));
        }
        let mut p = through(0);
        assert_eq!(p.begin(0, true), Err(Error::Order));
        assert_eq!(p.finish(), Err(Error::Poisoned));
    }
}
