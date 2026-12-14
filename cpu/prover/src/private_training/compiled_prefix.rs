//! Retained common commitments for the six implemented compiled-layer stages.
//! No old public root is reimported as a fresh private state. All real native
//! opening counters survive between stages; a failed attempt poisons this run.
use super::argument;
use crate::{adamw_native_private_pcs::FreshCommitment, goldilocks::Goldilocks as B};
use zkml_reduction::{
    adamw_ssa_gkr,
    private_training::{
        arithmetic, compiled_backward, compiled_forward, compiled_initial, compiled_input,
        compiled_layer as layer, compiled_loss, compiled_prefix as shared, fp8_conversion,
    },
};

pub type Values = Vec<Vec<u32>>;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Shape,
    Encoding,
    Commitment,
    Statement,
    Order,
    Poisoned,
    Root,
    Circuit,
    Proof,
    Verification,
}
pub struct LiveLayer {
    statement: layer::Statement,
    states: Vec<FreshCommitment>,
    next: usize,
    poisoned: bool,
}

/// The actual private allocations after the complete approved six-stage
/// prefix. This is crate-private, cannot be rebuilt from public root records,
/// and carries the original native opening counters into later components.
pub(crate) struct RetainedLayer {
    pub(crate) statement: layer::Statement,
    pub(crate) states: Vec<FreshCommitment>,
}

pub fn validate_values(values: &[Vec<u32>]) -> Result<(), Error> {
    if values.len() != layer::ROLE_COUNT {
        return Err(Error::Shape);
    }
    for (role, words) in layer::ROLES.into_iter().zip(values) {
        let spec = layer::role_spec(role);
        if words.len() != spec.words {
            return Err(Error::Shape);
        }
        let bound = match spec.encoding {
            layer::Encoding::Bf16Bits => u16::MAX as u32,
            layer::Encoding::E4m3fnCode => u8::MAX as u32,
            _ => u32::MAX,
        };
        if words.iter().any(|&w| w > bound) {
            return Err(Error::Encoding);
        }
    }
    Ok(())
}
fn u16_words(values: &[Vec<u32>], role: layer::Role) -> Result<Vec<u16>, Error> {
    values[role as usize]
        .iter()
        .map(|&w| u16::try_from(w).map_err(|_| Error::Encoding))
        .collect()
}
fn u8_words(values: &[Vec<u32>], role: layer::Role) -> Result<Vec<u8>, Error> {
    values[role as usize]
        .iter()
        .map(|&w| u8::try_from(w).map_err(|_| Error::Encoding))
        .collect()
}

fn compile(
    stage: layer::Stage,
    values: &[Vec<u32>],
) -> Result<(arithmetic::Circuit, Vec<(String, Vec<usize>)>), Error> {
    use layer::{Role::*, Stage::*};
    validate_values(values)?;
    let words = |role: layer::Role| values[role as usize].as_slice();
    match stage {
        FreshDomainAndComputeState => {
            let input = u16_words(values, InputBf16)?;
            let scales = u16_words(values, ComputeScalesBf16)?;
            let histories = u16_words(values, ComputeHistoriesBf16)?;
            let witness = compiled_initial::Witness {
                masters: words(MasterFp32),
                input: &input,
                m: words(InitialAdamM),
                v: words(InitialAdamV),
                count: words(InitialAdamCount)[0],
                scales: words(InitialScalesFp32),
                histories: words(InitialHistoriesFp32),
                compute_scales: &scales,
                compute_histories: &histories,
            };
            let c = compiled_initial::compile(&witness).map_err(|_| Error::Circuit)?;
            Ok((c.circuit, c.groups))
        }
        MasterConversion => {
            let c = fp8_conversion::compile(words(MasterFp32)).map_err(|_| Error::Circuit)?;
            Ok((c.circuit, c.groups))
        }
        InputAndSeedQuantization => {
            let c = compiled_input::compile(
                &u16_words(values, InputBf16)?,
                &u16_words(values, ComputeScalesBf16)?,
            )
            .map_err(|_| Error::Circuit)?;
            Ok((c.circuit, c.groups))
        }
        ForwardDot => {
            let c = compiled_forward::compile(
                &u8_words(values, InputE4m3fn)?,
                &u8_words(values, WeightE4m3fn)?,
                &u16_words(values, ComputeScalesBf16)?,
            )
            .map_err(|_| Error::Circuit)?;
            // This diagnostic compares the integer-oracle result to the
            // captured CPU words. The proof's OutputBf16 boundary join below
            // independently binds those same words to the approved equations.
            if c.output != u16_words(values, OutputBf16)? {
                return Err(Error::Circuit);
            }
            Ok((c.circuit, c.groups))
        }
        SyntheticLoss => {
            let c = compiled_loss::compile(&u16_words(values, OutputBf16)?)
                .map_err(|_| Error::Circuit)?;
            if c.loss != words(LossFp32)[0] {
                return Err(Error::Circuit);
            }
            Ok((c.circuit, c.groups))
        }
        CustomBackward => {
            let c = compiled_backward::compile(
                &u8_words(values, InputE4m3fn)?,
                &u8_words(values, WeightE4m3fn)?,
                &u16_words(values, ComputeScalesBf16)?,
            )
            .map_err(|_| Error::Circuit)?;
            // These comparisons are diagnostics against the captured CPU
            // words. The actual six boundary joins additionally bind all
            // operand/output words to the same live endpoint commitments.
            if c.input_gradient != u16_words(values, InputGradientBf16)?
                || c.local_weight_gradient != u16_words(values, LocalWeightGradientBf16)?
                || c.weight_gradient != words(WeightGradientFp32)
            {
                return Err(Error::Circuit);
            }
            Ok((c.circuit, c.groups))
        }
        _ => Err(Error::Order),
    }
}

impl LiveLayer {
    pub fn commit(run: [u8; 32], values: &[Vec<u32>]) -> Result<Self, Error> {
        validate_values(values)?;
        let states = values
            .iter()
            .map(|words| {
                FreshCommitment::commit(&words.iter().map(|&w| B::from(w)).collect::<Vec<_>>())
                    .map_err(|_| Error::Commitment)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let roots = states
            .iter()
            .map(FreshCommitment::public_root)
            .collect::<Vec<_>>();
        let statement = layer::Statement::new(run, roots.try_into().map_err(|_| Error::Shape)?)
            .map_err(|_| Error::Statement)?;
        shared::inventory(&statement).map_err(|_| Error::Statement)?;
        Ok(Self {
            statement,
            states,
            next: 0,
            poisoned: false,
        })
    }
    /// Canonical prefix order only. A failed proof may already have spent
    /// openings, so there is no retry/reset API on this retained allocation.
    pub fn prove_stage(
        &mut self,
        stage: layer::Stage,
        values: &[Vec<u32>],
        observer: &mut impl FnMut(&'static str),
    ) -> Result<argument::LiveProof, Error> {
        if self.poisoned {
            return Err(Error::Poisoned);
        }
        if shared::STAGES.get(self.next) != Some(&stage) {
            return Err(Error::Order);
        }
        self.poisoned = true;
        layer::validate_statement(&self.statement).map_err(|_| Error::Statement)?;
        if self
            .states
            .iter()
            .zip(&self.statement.boundaries)
            .any(|(state, b)| !adamw_ssa_gkr::same_root(&state.public_root(), &b.root))
        {
            return Err(Error::Root);
        }
        observer("approved-compilation");
        let (circuit, groups) = compile(stage, values)?;
        let roles = shared::roles(stage).map_err(|_| Error::Order)?;
        let states = roles
            .iter()
            .map(|&role| &self.states[role as usize])
            .collect::<Vec<_>>();
        let context = match stage {
            layer::Stage::FreshDomainAndComputeState => {
                compiled_initial::context(&self.statement).map_err(|_| Error::Statement)?
            }
            layer::Stage::MasterConversion => {
                layer::implemented_conversion_context(&self.statement)
                    .map_err(|_| Error::Statement)?
            }
            layer::Stage::InputAndSeedQuantization => {
                compiled_input::context(&self.statement).map_err(|_| Error::Statement)?
            }
            layer::Stage::ForwardDot => {
                compiled_forward::context(&self.statement).map_err(|_| Error::Statement)?
            }
            layer::Stage::SyntheticLoss => {
                compiled_loss::context(&self.statement).map_err(|_| Error::Statement)?
            }
            layer::Stage::CustomBackward => {
                compiled_backward::context(&self.statement).map_err(|_| Error::Statement)?
            }
            _ => return Err(Error::Order),
        };
        let live = argument::prove_with_observer(&circuit, &groups, &states, &context, observer)
            .map_err(|_| Error::Proof)?;
        observer("approved-stage-verification");
        shared::verify_packet(&self.statement, stage, &live.proof)
            .map_err(|_| Error::Verification)?;
        self.next += 1;
        self.poisoned = false;
        observer("stage-complete");
        Ok(live)
    }
    pub fn openings_used(&self) -> Vec<usize> {
        self.states
            .iter()
            .map(FreshCommitment::openings_used)
            .collect()
    }
    /// Producer progress only. Composition acceptance additionally requires
    /// recording every packet and successfully finishing the global inventory.
    pub fn complete_prefix(&self) -> bool {
        !self.poisoned && self.next == shared::STAGES.len()
    }
    pub fn statement(&self) -> &layer::Statement {
        &self.statement
    }

    pub(crate) fn into_retained(self) -> Result<RetainedLayer, Error> {
        if !self.complete_prefix() {
            return Err(Error::Order);
        }
        layer::validate_statement(&self.statement).map_err(|_| Error::Statement)?;
        if self.states.len() != layer::ROLE_COUNT
            || self
                .states
                .iter()
                .zip(&self.statement.boundaries)
                .any(|(state, boundary)| {
                    !adamw_ssa_gkr::same_root(&state.public_root(), &boundary.root)
                })
        {
            return Err(Error::Root);
        }
        Ok(RetainedLayer {
            statement: self.statement,
            states: self.states,
        })
    }
}
