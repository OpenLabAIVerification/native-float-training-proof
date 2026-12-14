//! Retained-allocation producer for one approved native word-equality schedule.
use crate::adamw_native_private_pcs::{self as pcs, FreshCommitment};
use ark_ff::Zero;
use zkml_reduction::private_training::tiny_transformer_word_join as shared;
pub use zkml_reduction::private_training::tiny_transformer_word_join::{
    Error, Pair, Plan, Proof, RootSlot, Statement,
};

pub fn prove(
    plan: &Plan,
    expected: &Statement,
    states: &[&FreshCommitment],
) -> Result<Proof, Error> {
    let mut backend = pcs::ProverBackend::new(pcs::OpeningMode::Paths);
    let proof = prove_with_backend(plan, expected, states, &mut backend)?;
    backend.finish().map_err(|_| Error::Opening)?;
    Ok(proof)
}
pub fn prove_with_backend(
    plan: &Plan,
    expected: &Statement,
    states: &[&FreshCommitment],
    backend: &mut pcs::ProverBackend,
) -> Result<Proof, Error> {
    let start = backend.call_count();
    let (forms, mut transcript) = shared::parameters(plan, expected)?;
    if states.len() != expected.roots.len() {
        return Err(Error::Shape);
    }
    for (state, root) in states.iter().zip(&expected.roots) {
        if !zkml_reduction::adamw_ssa_gkr::same_root(&state.public_root(), root) {
            return Err(Error::Root);
        }
        if state.openings_used() >= zkml_reduction::adamw_native_private_pcs::MAX_NATIVE_OPENINGS {
            return Err(Error::Budget);
        }
    }
    // Native PCS charges each SAME live allocation once. Failed work keeps
    // those reservations; no roots/pads/counters are reconstructed or reset.
    let (claim, opening) = backend
        .open(states, &forms, shared::opening_context(), &mut transcript)
        .map_err(|_| Error::Opening)?;
    if !claim.is_zero() {
        return Err(Error::Claim);
    }
    let proof = Proof { opening };
    let mut checker = backend.verifier_since(start).map_err(|_| Error::Opening)?;
    shared::verify_with_backend(plan, expected, &proof, &mut checker)?;
    checker.finish().map_err(|_| Error::Opening)?;
    Ok(proof)
}
