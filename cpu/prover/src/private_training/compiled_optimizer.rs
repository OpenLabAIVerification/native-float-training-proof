//! Retained-state producer for the frozen CPU norm/clipping/AdamW composition.
//! Numerical packets and canonical joins are deliberately staged so a separate
//! verifier can check one packet at a time without keeping a huge proof bundle.
//! No public root record can reconstruct/reset a private endpoint allocation.
use super::{argument, compiled_prefix as prefix, global_word_join as join};
use crate::{adamw_native_private_pcs::FreshCommitment, goldilocks::Goldilocks as B};
use std::collections::HashMap;
use zkml_reduction::{
    adamw_ssa::compiled_optimizer as numeric,
    private_training::{
        arithmetic, compiled_layer as layer, compiled_metadata, compiled_norm,
        compiled_optimizer as shared, compiled_prefix as prefix_shared,
        global_word_join as join_shared,
    },
};

pub const ARITHMETIC_PACKETS: usize = prefix_shared::STAGES.len() + 1 + shared::BATCH_COUNT;
pub const TOTAL_PACKETS: usize = ARITHMETIC_PACKETS + 1 + shared::PAGE_COUNT;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Shape,
    Commitment,
    Statement,
    Order,
    Poisoned,
    Circuit,
    Proof,
    Join,
    Budget,
}

pub struct LiveOptimizer {
    statement: shared::Statement,
    prefix: Option<prefix::LiveLayer>,
    retained: Option<prefix::RetainedLayer>,
    values: prefix::Values,
    snapshot: FreshCommitment,
    pages: Vec<FreshCommitment>,
    batches: Vec<FreshCommitment>,
    batch_values: Vec<Vec<u32>>,
    next: usize,
    poisoned: bool,
}
fn commit(words: &[u32]) -> Result<FreshCommitment, Error> {
    FreshCommitment::commit(&words.iter().map(|&raw| B::from(raw)).collect::<Vec<_>>())
        .map_err(|_| Error::Commitment)
}
impl LiveOptimizer {
    /// All auxiliary endpoint roots exist before any proof is produced. Their
    /// words are still unproved until the complete approved composition passes.
    pub fn commit(run: [u8; 32], values: prefix::Values) -> Result<Self, Error> {
        prefix::validate_values(&values).map_err(|_| Error::Shape)?;
        let prefix = prefix::LiveLayer::commit(run, &values).map_err(|_| Error::Commitment)?;
        let packed = shared::pack_snapshot(&values).map_err(|_| Error::Shape)?;
        let snapshot = commit(&packed)?;
        let page_values = (0..shared::PAGE_COUNT)
            .map(|page| shared::pack_page(&packed, page))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| Error::Shape)?;
        let pages = page_values
            .iter()
            .map(|words| commit(words))
            .collect::<Result<Vec<_>, _>>()?;
        let batch_values = shared::batches()
            .into_iter()
            .map(|spec| shared::pack_batch(&page_values[spec.page], spec))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| Error::Shape)?;
        let batches = batch_values
            .iter()
            .map(|words| commit(words))
            .collect::<Result<Vec<_>, _>>()?;
        let statement = shared::Statement::new(
            prefix.statement().clone(),
            snapshot.public_root(),
            pages.iter().map(FreshCommitment::public_root).collect(),
            batches.iter().map(FreshCommitment::public_root).collect(),
        )
        .map_err(|_| Error::Statement)?;
        shared::inventory(&statement).map_err(|_| Error::Budget)?;
        Ok(Self {
            statement,
            prefix: Some(prefix),
            retained: None,
            values,
            snapshot,
            pages,
            batches,
            batch_values,
            next: 0,
            poisoned: false,
        })
    }
    pub fn statement(&self) -> &shared::Statement {
        &self.statement
    }
    pub fn next_packet(&self) -> usize {
        self.next
    }
    fn begin(&mut self, index: usize) -> Result<(), Error> {
        if self.poisoned {
            return Err(Error::Poisoned);
        }
        if self.next != index {
            return Err(Error::Order);
        }
        shared::validate_statement(&self.statement).map_err(|_| Error::Statement)?;
        self.poisoned = true;
        Ok(())
    }
    fn accepted(&mut self) {
        self.next += 1;
        self.poisoned = false;
    }
    fn endpoints(&self) -> Result<&prefix::RetainedLayer, Error> {
        let retained = self.retained.as_ref().ok_or(Error::Order)?;
        if layer::statement_to_bytes(&retained.statement)
            != layer::statement_to_bytes(&self.statement.layer)
        {
            return Err(Error::Statement);
        }
        Ok(retained)
    }
    pub fn prove_arithmetic(
        &mut self,
        index: usize,
        observer: &mut impl FnMut(&'static str),
    ) -> Result<argument::LiveProof, Error> {
        if index >= ARITHMETIC_PACKETS {
            return Err(Error::Order);
        }
        self.begin(index)?;
        if index < prefix_shared::STAGES.len() {
            let proof = self
                .prefix
                .as_mut()
                .ok_or(Error::Order)?
                .prove_stage(prefix_shared::STAGES[index], &self.values, observer)
                .map_err(|_| Error::Proof)?;
            if index + 1 == prefix_shared::STAGES.len() {
                self.retained = Some(
                    self.prefix
                        .take()
                        .ok_or(Error::Order)?
                        .into_retained()
                        .map_err(|_| Error::Order)?,
                );
            }
            self.accepted();
            return Ok(proof);
        }
        let proof = if index == prefix_shared::STAGES.len() {
            observer("approved-norm-compilation");
            let c = compiled_norm::compile(&self.values[layer::Role::WeightGradientFp32 as usize])
                .map_err(|_| Error::Circuit)?;
            if c.norm != self.values[layer::Role::GradientNormFp32 as usize][0] {
                return Err(Error::Circuit);
            }
            let endpoints = self.endpoints()?;
            let states = compiled_norm::ROLES
                .iter()
                .map(|&role| &endpoints.states[role as usize])
                .collect::<Vec<_>>();
            let context = shared::norm_context(&self.statement).map_err(|_| Error::Statement)?;
            argument::prove_with_observer(&c.circuit, &c.groups, &states, &context, observer)
                .map_err(|_| Error::Proof)?
        } else {
            let batch = index - prefix_shared::STAGES.len() - 1;
            let spec = shared::batch_spec(batch).map_err(|_| Error::Order)?;
            observer("approved-coordinate-compilation");
            let take = |role| {
                self.values[role as usize]
                    [spec.first_coordinate..spec.first_coordinate + spec.count]
                    .to_vec()
            };
            let input = numeric::BatchInput {
                weights: take(layer::Role::MasterFp32),
                gradients: take(layer::Role::WeightGradientFp32),
                m0: take(layer::Role::InitialAdamM),
                v0: take(layer::Role::InitialAdamV),
                norm: self.values[layer::Role::GradientNormFp32 as usize][0],
                count0: self.values[layer::Role::InitialAdamCount as usize][0],
            };
            let compiled = numeric::compile_batch(
                numeric::BatchSpec {
                    first_coordinate: spec.first_coordinate,
                    count: spec.count,
                },
                &input,
            )
            .map_err(|_| Error::Circuit)?;
            if compiled.packed_values() != self.batch_values[batch] {
                return Err(Error::Circuit);
            }
            let groups = compiled.argument_groups();
            let circuit = arithmetic::Circuit {
                witness: compiled.circuit.witness,
                program: compiled.circuit.program,
            };
            let context =
                shared::batch_context(&self.statement, batch).map_err(|_| Error::Statement)?;
            argument::prove_with_observer(
                &circuit,
                &groups,
                &[&self.batches[batch]],
                &context,
                observer,
            )
            .map_err(|_| Error::Proof)?
        };
        self.accepted();
        Ok(proof)
    }
    pub fn prove_snapshot_join(&mut self) -> Result<join_shared::Proof, Error> {
        self.begin(ARITHMETIC_PACKETS)?;
        let plan = shared::snapshot_plan().map_err(|_| Error::Statement)?;
        let statement =
            shared::snapshot_statement(&self.statement).map_err(|_| Error::Statement)?;
        let endpoints = self.endpoints()?;
        let leaves = shared::VECTOR_ROLES
            .into_iter()
            .chain(shared::SCALAR_ROLES)
            .map(|role| &endpoints.states[role as usize])
            .chain(self.pages.iter())
            .collect::<Vec<_>>();
        let proof =
            join::prove(&plan, &statement, &self.snapshot, &leaves).map_err(|_| Error::Join)?;
        self.accepted();
        Ok(proof)
    }
    pub fn prove_page_join(&mut self, page: usize) -> Result<join_shared::Proof, Error> {
        if page >= shared::PAGE_COUNT {
            return Err(Error::Order);
        }
        self.begin(ARITHMETIC_PACKETS + 1 + page)?;
        let plan = shared::page_plan(page).map_err(|_| Error::Statement)?;
        let statement =
            shared::page_statement(&self.statement, page).map_err(|_| Error::Statement)?;
        let per_page = shared::PAGE_WIDTH / shared::BATCH_WIDTH;
        let leaves = self.batches[page * per_page..(page + 1) * per_page]
            .iter()
            .collect::<Vec<_>>();
        let proof =
            join::prove(&plan, &statement, &self.pages[page], &leaves).map_err(|_| Error::Join)?;
        self.accepted();
        Ok(proof)
    }
    /// Append the terminal metadata argument to the SAME retained optimizer
    /// run. All preceding arithmetic and direct joins must already be done.
    /// A compilation/proving/approved-verification failure poisons this private
    /// allocation, including failures after some openings may have been spent.
    /// The original 48-packet partial protocol and its completion API remain
    /// unchanged; the complete-layer wrapper owns acceptance of this extension.
    pub fn prove_metadata(
        &mut self,
        observer: &mut impl FnMut(&'static str),
    ) -> Result<argument::LiveProof, Error> {
        self.begin(TOTAL_PACKETS)?;
        observer("approved-metadata-compilation");
        let narrow = |role: layer::Role| {
            self.values[role as usize]
                .iter()
                .map(|&raw| u16::try_from(raw).map_err(|_| Error::Shape))
                .collect::<Result<Vec<_>, _>>()
        };
        let input = narrow(layer::Role::InputBf16)?;
        let scales = narrow(layer::Role::ComputeScalesBf16)?;
        let histories = narrow(layer::Role::ComputeHistoriesBf16)?;
        let compiled = compiled_metadata::compile(&compiled_metadata::Witness {
            input: &input,
            weights_bf16_expanded: &self.values[layer::Role::WeightBf16Expanded as usize],
            compute_scales: &scales,
            compute_histories: &histories,
            overwrite_scales: &self.values[layer::Role::OverwriteScalesFp32 as usize],
            overwrite_histories: &self.values[layer::Role::OverwriteHistoriesFp32 as usize],
        })
        .map_err(|_| Error::Circuit)?;
        let endpoints = self.endpoints()?;
        let states = compiled_metadata::ROLES
            .iter()
            .map(|&role| &endpoints.states[role as usize])
            .collect::<Vec<_>>();
        let context =
            compiled_metadata::context(&self.statement.layer).map_err(|_| Error::Statement)?;
        let proof = argument::prove_with_observer(
            &compiled.circuit,
            &compiled.groups,
            &states,
            &context,
            observer,
        )
        .map_err(|_| Error::Proof)?;
        observer("approved-metadata-verification");
        // Reconstruct the approved program/ports independently; generic
        // self-verification alone must not authorize a supplied circuit.
        compiled_metadata::verify(&self.statement.layer, &proof.proof).map_err(|_| Error::Proof)?;
        self.accepted();
        observer("metadata-complete");
        Ok(proof)
    }
    /// Public counters only. Returning them does not disclose private tensors,
    /// pads/nonces, or authorize unproved arithmetic.
    pub fn opening_counters(&self) -> Result<Vec<([u8; 32], usize)>, Error> {
        let endpoints = self.endpoints()?;
        Ok(endpoints
            .states
            .iter()
            .chain(std::iter::once(&self.snapshot))
            .chain(&self.pages)
            .chain(&self.batches)
            .map(|state| (state.public_root().commitment.root, state.openings_used()))
            .collect())
    }
    pub fn complete(&self) -> bool {
        !self.poisoned && self.next == TOTAL_PACKETS
    }
    pub(crate) fn complete_with_metadata(&self) -> bool {
        !self.poisoned && self.next == TOTAL_PACKETS + 1
    }
    /// The complete protocol has actually used the formerly reserved metadata
    /// openings. Compare EVERY retained allocation against the full lifetime
    /// manifest, without subtracting or resetting that reservation.
    pub(crate) fn check_complete_counters(&self) -> Result<(), Error> {
        if !self.complete_with_metadata() {
            return Err(Error::Order);
        }
        let mut expected = shared::opening_charges(&self.statement)
            .map_err(|_| Error::Budget)?
            .into_iter()
            .map(|(root, n)| (root.commitment.root, n))
            .collect::<HashMap<_, _>>();
        for (digest, n) in self.opening_counters()? {
            if expected.remove(&digest) != Some(n) {
                return Err(Error::Budget);
            }
        }
        if !expected.is_empty() {
            return Err(Error::Budget);
        }
        Ok(())
    }
    /// Check real retained counters against the full call graph, subtracting
    /// only the explicit still-unproved metadata reservation.
    pub fn check_final_counters(&self) -> Result<(), Error> {
        if !self.complete() {
            return Err(Error::Order);
        }
        let mut expected = shared::opening_charges(&self.statement)
            .map_err(|_| Error::Budget)?
            .into_iter()
            .map(|(root, n)| (root.commitment.root, n))
            .collect::<HashMap<_, _>>();
        let metadata = layer::stage_contract(layer::Stage::QuantizationStateOverwrite);
        for port in metadata.inputs.iter().chain(&metadata.outputs) {
            let digest = self.statement.layer.boundaries[port.view.role as usize]
                .root
                .commitment
                .root;
            let n = expected.get_mut(&digest).ok_or(Error::Budget)?;
            *n = n.checked_sub(1).ok_or(Error::Budget)?;
        }
        for (digest, n) in self.opening_counters()? {
            if expected.remove(&digest) != Some(n) {
                return Err(Error::Budget);
            }
        }
        if !expected.is_empty() {
            return Err(Error::Budget);
        }
        Ok(())
    }
}
