//! Compact private token binding prover using direct SSA kernels, private
//! indexed LogUp and native PCS; no VM or dense S-by-V selector.
//!
//! This is a component proof, not private embedding gather / whole training.
use super::argument;
use crate::adamw_native_private_pcs::FreshCommitment;
use crate::adamw_ssa_gkr::LiveWitness;
use crate::goldilocks::Goldilocks as B;
use zkml_reduction::private_training::token_binding::{
    self as shared, Error, Proof, Request, Statement,
};
use zkml_reduction::private_training::token_binding_circuit as circuit;

pub struct LiveTokenBinding {
    pub statement: Statement,
    pub proof: Proof,
    /// Input roots remain the caller's exact allocations, with spent opening
    /// counters retained for future consumers. Do not reconstruct/reset them.
    pub tokens: FreshCommitment,
    pub labels: FreshCommitment,
    pub selector: FreshCommitment,
    pub witness: LiveWitness,
    /// Retain the spent port allocation and its opening counter.
    _ports: FreshCommitment,
}
/// Proves the expected public query using caller-owned fresh input roots.
/// A mismatch between private values and supplied roots fails the private join.
pub fn prove(
    request: Request,
    token_ids: &[u32],
    label_ids: &[u32],
    tokens: FreshCommitment,
    labels: FreshCommitment,
) -> Result<LiveTokenBinding, Error> {
    request.validate()?;
    let compiled = circuit::compile(request.shape, &request.point, token_ids, label_ids)
        .map_err(|_| Error::Circuit)?;
    compiled.check().map_err(|_| Error::Circuit)?;
    let value = compiled.selector();
    let selector = FreshCommitment::commit(&[value.c0, value.c1]).map_err(|_| Error::Commitment)?;
    let statement = Statement {
        request,
        tokens: tokens.public_root(),
        labels: labels.public_root(),
        selector: selector.public_root(),
    };
    let context = shared::context(&statement)?;
    let (approved, groups) = shared::with_layout(compiled)?;
    let live = argument::prove(&approved, &groups, &[&tokens, &labels, &selector], &context)
        .map_err(|_| Error::Arithmetic)?;
    Ok(LiveTokenBinding {
        statement,
        proof: live.proof,
        tokens,
        labels,
        selector,
        witness: live.witness,
        _ports: live.ports,
    })
}
pub fn commit_ids(ids: &[u32]) -> Result<FreshCommitment, Error> {
    FreshCommitment::commit(&ids.iter().map(|&v| B::from(v as u64)).collect::<Vec<_>>())
        .map_err(|_| Error::Commitment)
}
