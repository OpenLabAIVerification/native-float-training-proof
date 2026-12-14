//! Complete retained-state producer for the frozen 512-weight CPU component.
//!
//! The first 48 packets are exactly the existing optimizer protocol. Terminal
//! packet48 proves metadata against the same six live endpoint allocations;
//! no public-root import, fresh counter, clone or resume handle exists here.
//! Progress/counters do not replace the independent complete proof verifier.
use super::{argument, compiled_optimizer as optimizer, compiled_prefix as prefix};
use zkml_reduction::private_training::{compiled_complete as shared, global_word_join as join};

pub use optimizer::Error;
/// Only this contiguous leading range is dispatched by prove_arithmetic().
pub const LEADING_ARITHMETIC_PACKETS: usize = optimizer::ARITHMETIC_PACKETS;
/// Total arithmetic arguments, including the separately dispatched metadata.
pub const ARITHMETIC_PACKETS: usize = LEADING_ARITHMETIC_PACKETS + 1;
pub const JOIN_PACKETS: usize =
    1 + zkml_reduction::private_training::compiled_optimizer::PAGE_COUNT;
pub const METADATA_PACKET: usize = optimizer::TOTAL_PACKETS;
pub const METADATA_INDEX: usize = METADATA_PACKET;
pub const TOTAL_PACKETS: usize = METADATA_PACKET + 1;

pub struct LiveComplete {
    optimizer: optimizer::LiveOptimizer,
}
impl LiveComplete {
    /// Commit once before any challenge. This moves the sole private value
    /// owner into the retained producer; no endpoint counter is reconstructed.
    pub fn commit(run: [u8; 32], values: prefix::Values) -> Result<Self, Error> {
        let optimizer = optimizer::LiveOptimizer::commit(run, values)?;
        // The full census treats metadata as real arithmetic, not a permanent
        // reservation. It must be approved before any stage spends openings.
        shared::inventory(optimizer.statement()).map_err(|_| Error::Budget)?;
        Ok(Self { optimizer })
    }
    pub fn statement(&self) -> &shared::Statement {
        self.optimizer.statement()
    }
    pub fn next_packet(&self) -> usize {
        self.optimizer.next_packet()
    }
    pub fn opening_counters(&self) -> Result<Vec<([u8; 32], usize)>, Error> {
        self.optimizer.opening_counters()
    }
    /// Producer progress only. Auditor acceptance additionally requires all
    /// 49 canonical packet verifications and the complete verifier's finish().
    pub fn complete(&self) -> bool {
        self.optimizer.complete_with_metadata()
    }
    pub fn check_final_counters(&self) -> Result<(), Error> {
        self.optimizer.check_complete_counters()
    }
    pub fn prove_arithmetic(
        &mut self,
        index: usize,
        observer: &mut impl FnMut(&'static str),
    ) -> Result<argument::LiveProof, Error> {
        self.optimizer.prove_arithmetic(index, observer)
    }
    pub fn prove_snapshot_join(&mut self) -> Result<join::Proof, Error> {
        self.optimizer.prove_snapshot_join()
    }
    pub fn prove_page_join(&mut self, page: usize) -> Result<join::Proof, Error> {
        self.optimizer.prove_page_join(page)
    }
    pub fn prove_metadata(
        &mut self,
        observer: &mut impl FnMut(&'static str),
    ) -> Result<argument::LiveProof, Error> {
        self.optimizer.prove_metadata(observer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zkml_reduction::private_training::{compiled_layer as layer, compiled_optimizer as plan};

    fn fixture() -> prefix::Values {
        let mut values = layer::ROLES
            .into_iter()
            .map(|role| vec![0; layer::role_spec(role).words])
            .collect::<prefix::Values>();
        for role in [
            layer::Role::InitialScalesFp32,
            layer::Role::OverwriteScalesFp32,
        ] {
            values[role as usize].fill(0x3f80_0000);
        }
        values[layer::Role::ComputeScalesBf16 as usize].fill(0x3f80);
        values[layer::Role::NextAdamCount as usize][0] = 1;
        values[layer::Role::OverwriteHistoriesFp32 as usize][2 * layer::HISTORY] = 0x3e70_0000;
        values
    }

    #[test]
    fn complete_protocol_keeps_48_packet_optimizer_order_and_requires_metadata_last() {
        assert_eq!(LEADING_ARITHMETIC_PACKETS, 39);
        assert_eq!(ARITHMETIC_PACKETS, 40);
        assert_eq!(JOIN_PACKETS, 9);
        assert_eq!(METADATA_PACKET, 48);
        assert_eq!(TOTAL_PACKETS, 49);
        assert_eq!(TOTAL_PACKETS, shared::TOTAL_PACKETS);
        let mut live = LiveComplete::commit([0x91; 32], fixture()).unwrap();
        assert!(!live.complete());
        assert_eq!(live.next_packet(), 0);
        assert_eq!(live.check_final_counters(), Err(Error::Order));
        assert_eq!(live.prove_metadata(&mut |_| {}).err(), Some(Error::Order));
        assert_eq!(
            live.prove_arithmetic(METADATA_PACKET, &mut |_| {}).err(),
            Some(Error::Order)
        );
        assert_eq!(live.prove_snapshot_join().err(), Some(Error::Order));
        assert_eq!(live.prove_page_join(0).err(), Some(Error::Order));
        assert_eq!(
            live.prove_page_join(plan::PAGE_COUNT).err(),
            Some(Error::Order)
        );
        assert_eq!(
            live.next_packet(),
            0,
            "preflight ordering errors spend no stage"
        );
        assert!(!live.complete());
    }

    #[test]
    fn failed_initial_equations_poison_the_whole_wrapper_including_metadata() {
        let mut invalid = fixture();
        invalid[layer::Role::ComputeScalesBf16 as usize][0] = 0;
        let mut live = LiveComplete::commit([0x92; 32], invalid).unwrap();
        // Compilation fails before a proof job; the allocation still cannot
        // retry the first stage or skip directly to its terminal metadata.
        assert_eq!(
            live.prove_arithmetic(0, &mut |_| {}).err(),
            Some(Error::Proof)
        );
        assert_eq!(
            live.prove_arithmetic(0, &mut |_| {}).err(),
            Some(Error::Poisoned)
        );
        assert_eq!(
            live.prove_metadata(&mut |_| {}).err(),
            Some(Error::Poisoned)
        );
        assert_eq!(live.prove_snapshot_join().err(), Some(Error::Poisoned));
        assert!(!live.complete());
        assert_eq!(live.check_final_counters(), Err(Error::Order));
    }
}
