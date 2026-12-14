//! Prover for authenticated private forward leaves of the provisional CPU step.
//! No field-to-FP32 conversion or IEEE backward proof is supplied by this module.
use super::{argument, step};
use crate::adamw_native_private_pcs::FreshCommitment;
pub use shared::{Error, Statement};
use zkml_reduction::private_training::{numeric_step as shared, step_circuit as circuit};
pub struct Roots {
    /// Retain the same owned allocations and their live opening counters.
    pub base: step::Roots,
    pub anchors: FreshCommitment,
}
pub type LiveProof = argument::LiveProof;
pub fn commit(profile: &circuit::Profile, trace: &circuit::Trace) -> Result<Roots, Error> {
    let base = step::commit(trace).map_err(|_| Error::Anchor)?;
    with_base(base, profile, trace)
}
/// Add only the anchor allocation to caller-owned base commitments. Their
/// values are authenticated by the eventual argument; no commitment is reset,
/// imported as fresh, or replaced with a host-asserted equivalent root.
pub fn with_base(
    base: step::Roots,
    profile: &circuit::Profile,
    trace: &circuit::Trace,
) -> Result<Roots, Error> {
    shared::recipe_for_profile(profile)?;
    if base.states.len() != 24 {
        return Err(Error::Anchor);
    }
    let compiled = circuit::compile(profile, trace).map_err(|_| Error::Circuit)?;
    compiled.circuit.check().map_err(|_| Error::Circuit)?;
    let values = shared::anchor_values(profile, &compiled)?;
    let anchors = FreshCommitment::commit(&values).map_err(|_| Error::Anchor)?;
    Ok(Roots { base, anchors })
}
impl Roots {
    pub fn statement(&self, profile: circuit::Profile, context: &[u8]) -> Result<Statement, Error> {
        let recipe = shared::recipe_for_profile(&profile)?;
        let st = Statement {
            base: self.base.statement(profile, context),
            anchors: self.anchors.public_root(),
            recipe_sha256: recipe.digest().map_err(|_| Error::Recipe)?,
        };
        st.validate()?;
        Ok(st)
    }
    pub fn openings_used(&self) -> Vec<usize> {
        let mut counts = self.base.openings_used();
        counts.push(self.anchors.openings_used());
        counts
    }
}
pub fn prove(st: &Statement, trace: &circuit::Trace, roots: &Roots) -> Result<LiveProof, Error> {
    st.validate()?;
    let expected = roots.statement(st.base.profile.clone(), &st.base.context)?;
    if shared::statement_to_bytes(st) != shared::statement_to_bytes(&expected) {
        return Err(Error::Anchor);
    }
    let mut states = roots.base.states.iter().collect::<Vec<_>>();
    states.push(&roots.anchors);
    prove_with_states(st, trace, &states)
}
/// Borrow the caller's SAME base/anchor allocations. This is the checkpoint
/// chain entry point: ownership and every spent opening counter stay with the
/// caller. The roots must match the complete canonical statement order.
pub fn prove_with_states(
    st: &Statement,
    trace: &circuit::Trace,
    states: &[&FreshCommitment],
) -> Result<LiveProof, Error> {
    st.validate()?;
    let expected = st.base.roots.iter().chain(std::iter::once(&st.anchors));
    if states.len() != st.base.roots.len() + 1
        || expected.zip(states).any(|(root, state)| {
            !zkml_reduction::adamw_ssa_gkr::same_root(root, &state.public_root())
        })
    {
        return Err(Error::Anchor);
    }
    let compiled = circuit::compile(&st.base.profile, trace).map_err(|_| Error::Circuit)?;
    compiled.circuit.check().map_err(|_| Error::Circuit)?;
    let groups = shared::groups_for_compiled(&st.base.profile, &compiled)?;
    argument::prove(&compiled.circuit, &groups, states, &shared::context(st)?)
        .map_err(|_| Error::Proof)
}
