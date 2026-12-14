//! Producers for the tiny792 native private input proof components.
//! Caller-retained hiding commitments carry their native lifetime counters.
use super::argument;
use crate::adamw_native_private_pcs::FreshCommitment;
use zkml_reduction::private_training::{
    tiny_transformer as tiny, tiny_transformer_inputs as shared,
};

pub use shared::Component;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Shape,
    Statement,
    Root,
    Circuit,
    Argument,
    Verification,
}

/// Inputs and retained commitments are both in `shared::expected_roles` order.
/// This function cannot reconstruct live commitments from public root records.
pub fn prove(
    expected: &tiny::Statement,
    component: Component,
    words: &[&[u32]],
    states: &[&FreshCommitment],
) -> Result<argument::LiveProof, Error> {
    prove_with_observer(expected, component, words, states, &mut |_| {})
}

pub fn prove_with_observer(
    expected: &tiny::Statement,
    component: Component,
    words: &[&[u32]],
    states: &[&FreshCommitment],
    observer: &mut impl FnMut(&'static str),
) -> Result<argument::LiveProof, Error> {
    prove_with_observer_and_profile(
        expected,
        component,
        words,
        states,
        observer,
        zkml_reduction::adamw_logup_gkr::MaskProfile::SeparateV1,
    )
}

pub fn prove_with_observer_and_profile(
    expected: &tiny::Statement,
    component: Component,
    words: &[&[u32]],
    states: &[&FreshCommitment],
    observer: &mut impl FnMut(&'static str),
    profile: zkml_reduction::adamw_logup_gkr::MaskProfile,
) -> Result<argument::LiveProof, Error> {
    observer("tiny-input-compilation-and-preflight");
    let context =
        shared::context_with_profile(expected, component, profile).map_err(|_| Error::Statement)?;
    let targets = shared::targets(expected, component).map_err(|_| Error::Statement)?;
    if states.len() != targets.len() || words.len() != targets.len() {
        return Err(Error::Shape);
    }
    if states
        .iter()
        .zip(&targets)
        .any(|(state, root)| !zkml_reduction::adamw_ssa_gkr::same_root(&state.public_root(), root))
    {
        return Err(Error::Root);
    }
    let compiled = shared::compile(component, words).map_err(|_| Error::Circuit)?;
    let live = argument::prove_with_observer_and_profile(
        &compiled.circuit,
        &compiled.groups,
        states,
        &context,
        observer,
        profile,
    )
    .map_err(|_| Error::Argument)?;
    observer("tiny-input-independent-verification");
    shared::verify_with_profile(expected, component, &live.proof, profile)
        .map_err(|_| Error::Verification)?;
    observer("tiny-input-prover-return");
    Ok(live)
}
