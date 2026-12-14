//! Private full CPU training producer on the shared native backend. Retains
//! original per-tensor roots and lifetime budgets for downstream AdamW joins.
use super::argument;
use crate::adamw_native_private_pcs::FreshCommitment;
use shared::{Error, Statement};
use zkml_reduction::private_training::{step as shared, step_circuit as circuit};
pub struct Roots {
    /// Tokens, all weights, all gradients, loss; original owned join states.
    pub states: Vec<FreshCommitment>,
}
pub type LiveProof = argument::LiveProof;
pub fn commit(t: &circuit::Trace) -> Result<Roots, Error> {
    if !matches!(t.weights.len(), 8 | 11) || t.gradients.len() != t.weights.len() {
        return Err(Error::Root);
    }
    let mut values = vec![t.tokens.as_slice()];
    values.extend(t.weights.iter().map(Vec::as_slice));
    values.extend(t.gradients.iter().map(Vec::as_slice));
    let loss = [t.scalar_loss];
    values.push(&loss);
    Ok(Roots {
        states: values
            .iter()
            .map(|v| FreshCommitment::commit(v).map_err(|_| Error::Root))
            .collect::<Result<_, _>>()?,
    })
}
impl Roots {
    pub fn statement(&self, profile: circuit::Profile, context: &[u8]) -> Statement {
        Statement {
            profile,
            context: context.to_vec(),
            roots: self
                .states
                .iter()
                .map(FreshCommitment::public_root)
                .collect(),
        }
    }
    pub fn openings_used(&self) -> Vec<usize> {
        self.states
            .iter()
            .map(FreshCommitment::openings_used)
            .collect()
    }
}
pub fn prove(st: &Statement, t: &circuit::Trace, roots: &Roots) -> Result<LiveProof, Error> {
    st.validate()?;
    if shared::statement_to_bytes(st)
        != shared::statement_to_bytes(&roots.statement(st.profile.clone(), &st.context))
    {
        return Err(Error::Root);
    }
    let compiled = circuit::compile(&st.profile, t).map_err(|_| Error::Circuit)?;
    compiled.circuit.check().map_err(|_| Error::Circuit)?;
    let context = shared::context(st)?;
    let states = roots.states.iter().collect::<Vec<_>>();
    argument::prove(&compiled.circuit, &compiled.groups, &states, &context)
        .map_err(|_| Error::Arithmetic)
}
