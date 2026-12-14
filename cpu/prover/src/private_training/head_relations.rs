//! Typed SSA/GKR arithmetic proofs joined to existing private head tensors.
use super::argument;
use crate::adamw_native_private_pcs::FreshCommitment;
use crate::adamw_ssa_gkr::LiveWitness;
use crate::goldilocks::Goldilocks as B;
use zkml_reduction::private_training::head_relations::{self as shared, Error, Proof, Statement};
pub struct LiveProof {
    pub proof: Proof,
    pub witness: LiveWitness,
    // Retain the exact committed private port allocation and lifetime counters.
    _ports: FreshCommitment,
}
/// Caller retains SAME source allocations and their cumulative opening counts.
pub fn prove(
    st: &Statement,
    values: &[&[B]],
    states: &[&FreshCommitment],
) -> Result<LiveProof, Error> {
    st.validate()?;
    if states.len() != st.roots.len()
        || states.iter().zip(&st.roots).any(|(s, r)| {
            !zkml_reduction::private_training::masked_inner_product::same_root(&s.public_root(), r)
        })
    {
        return Err(Error::Commitment);
    }
    let compiled = shared::compile(&st.rule, values)?;
    compiled.circuit.check().map_err(|_| Error::Circuit)?;
    let (c, groups) = shared::with_layout(compiled)?;
    let context = shared::context(st)?;
    let live = argument::prove(&c, &groups, states, &context).map_err(|_| Error::Arithmetic)?;
    Ok(LiveProof {
        proof: live.proof,
        witness: live.witness,
        _ports: live.ports,
    })
}
