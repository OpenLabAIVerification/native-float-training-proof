//! Private producer for the approved compiled-CPU master conversion edge.
//! Fresh native commitments retain their live opening counters for later joins.
use super::argument;
use crate::adamw_native_private_pcs::FreshCommitment;
use crate::goldilocks::Goldilocks as B;
use zkml_reduction::private_training::fp8_conversion as shared;

pub struct LiveProof {
    pub statement: shared::Statement,
    pub argument: argument::LiveProof,
    pub master: FreshCommitment,
    pub bf16: FreshCommitment,
    pub fp8: FreshCommitment,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Scope,
    Circuit,
    Commitment,
    Statement,
    Root,
    Argument,
    Verification,
}

/// Prove against caller-retained commitments, preserving their real lifetime
/// counters. The expected statement must name these exact three allocations.
pub fn prove_with_commitments(
    expected: &shared::Statement,
    masters: &[u32],
    states: [&FreshCommitment; 3],
) -> Result<argument::LiveProof, Error> {
    prove_with_commitments_observed(expected, masters, states, &mut |_| {})
}

pub fn prove_with_commitments_observed(
    expected: &shared::Statement,
    masters: &[u32],
    states: [&FreshCommitment; 3],
    observer: &mut impl FnMut(&'static str),
) -> Result<argument::LiveProof, Error> {
    observer("conversion-compilation-and-preflight");
    expected.validate().map_err(|_| Error::Statement)?;
    if masters.len() != expected.scope.count {
        return Err(Error::Scope);
    }
    if states
        .iter()
        .zip(&expected.roots)
        .any(|(state, root)| !zkml_reduction::adamw_ssa_gkr::same_root(&state.public_root(), root))
    {
        return Err(Error::Root);
    }
    let compiled = shared::compile(masters).map_err(|_| Error::Circuit)?;
    let context = shared::context(expected).map_err(|_| Error::Statement)?;
    let live = argument::prove_with_observer(
        &compiled.circuit,
        &compiled.groups,
        &states,
        &context,
        observer,
    )
    .map_err(|_| Error::Argument)?;
    observer("internal-approved-verification");
    shared::verify(expected, &live.proof).map_err(|_| Error::Verification)?;
    observer("prover-return");
    Ok(live)
}

pub fn prove(scope: &shared::Scope, masters: &[u32]) -> Result<LiveProof, Error> {
    prove_with_observer(scope, masters, &mut |_| {})
}

/// Instrument the same producer path, including both existing internal checks.
/// Observers affect neither the approved equations nor transcript inputs.
pub fn prove_with_observer(
    scope: &shared::Scope,
    masters: &[u32],
    observer: &mut impl FnMut(&'static str),
) -> Result<LiveProof, Error> {
    observer("preparation-compilation");
    scope.validate().map_err(|_| Error::Scope)?;
    if masters.len() != scope.count {
        return Err(Error::Scope);
    }
    let compiled = shared::compile(masters).map_err(|_| Error::Circuit)?;
    let master_values = masters.iter().map(|&w| B::from(w)).collect::<Vec<_>>();
    let bf16_values = compiled
        .bf16_words
        .iter()
        .map(|&w| B::from(w))
        .collect::<Vec<_>>();
    let fp8_values = compiled
        .fp8_codes
        .iter()
        .map(|&w| B::from(w))
        .collect::<Vec<_>>();
    observer("endpoint-commitments");
    let master = FreshCommitment::commit(&master_values).map_err(|_| Error::Commitment)?;
    let bf16 = FreshCommitment::commit(&bf16_values).map_err(|_| Error::Commitment)?;
    let fp8 = FreshCommitment::commit(&fp8_values).map_err(|_| Error::Commitment)?;
    let statement = shared::Statement {
        scope: scope.clone(),
        roots: [master.public_root(), bf16.public_root(), fp8.public_root()],
    };
    // Use the same compiler/commitment path as caller-owned future composition.
    let argument =
        prove_with_commitments_observed(&statement, masters, [&master, &bf16, &fp8], observer)?;
    Ok(LiveProof {
        statement,
        argument,
        master,
        bf16,
        fp8,
    })
}

#[cfg(test)]
mod tests;
