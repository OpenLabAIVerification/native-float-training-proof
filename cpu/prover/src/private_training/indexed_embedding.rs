//! Linked private indexed training producer. No dense one-hot selector is used.
use super::argument;
use super::masked_inner_product as ip;
use crate::adamw_native_private_pcs::{self as pcs, FreshCommitment};
use crate::adamw_ssa_gkr::LiveWitness;
use crate::goldilocks::{Goldilocks as B, Goldilocks2 as E, eq_weights, lift};
use ark_ff::Zero;
use zkml_reduction::adamw_gkr_encoding::extension_coefficients as packed;
use zkml_reduction::private_training::indexed_embedding::{
    self as shared, Error, Proof, Statement,
};
use zkml_reduction::private_training::indexed_embedding_circuit as circuit;
use zkml_reduction::private_training::token_binding_circuit::Shape;
pub struct Inputs<'a> {
    pub tokens: &'a [u32],
    pub labels: &'a [u32],
    /// Row-major [vocabulary,feature].
    pub embedding: &'a [B],
    /// Row-major [sequence,feature].
    pub input: &'a [B],
    pub upstream: &'a [B],
    /// Row-major [vocabulary,feature], input-side gradient (before tied-head sum).
    pub scatter: &'a [B],
    /// Row-major [sequence,padded vocabulary].
    pub probabilities: &'a [B],
    pub logit_gradient: &'a [B],
}
pub struct Roots {
    pub tokens: FreshCommitment,
    pub labels: FreshCommitment,
    pub embedding: FreshCommitment,
    pub input: FreshCommitment,
    pub upstream: FreshCommitment,
    pub scatter: FreshCommitment,
    pub probabilities: FreshCommitment,
    pub logit_gradient: FreshCommitment,
}
pub struct LiveProof {
    pub proof: Proof,
    pub operand: FreshCommitment,
    pub folded_upstream: FreshCommitment,
    pub endpoints: FreshCommitment,
    pub witness: LiveWitness,
    /// Retain the spent port allocation and its opening counter.
    _ports: FreshCommitment,
}
fn commit_values(values: &[B]) -> Result<FreshCommitment, Error> {
    FreshCommitment::commit(values).map_err(|_| Error::Commitment)
}
pub fn commit(input: &Inputs<'_>) -> Result<Roots, Error> {
    Ok(Roots {
        tokens: commit_values(
            &input
                .tokens
                .iter()
                .map(|&v| B::from(v as u64))
                .collect::<Vec<_>>(),
        )?,
        labels: commit_values(
            &input
                .labels
                .iter()
                .map(|&v| B::from(v as u64))
                .collect::<Vec<_>>(),
        )?,
        embedding: commit_values(input.embedding)?,
        input: commit_values(input.input)?,
        upstream: commit_values(input.upstream)?,
        scatter: commit_values(input.scatter)?,
        probabilities: commit_values(input.probabilities)?,
        logit_gradient: commit_values(input.logit_gradient)?,
    })
}
impl Roots {
    pub fn statement(&self, shape: Shape, model_bits: usize, context: &[u8]) -> Statement {
        Statement {
            shape,
            model_bits,
            context: context.to_vec(),
            tokens: self.tokens.public_root(),
            labels: self.labels.public_root(),
            embedding: self.embedding.public_root(),
            input: self.input.public_root(),
            upstream: self.upstream.public_root(),
            scatter: self.scatter.public_root(),
            probabilities: self.probabilities.public_root(),
            logit_gradient: self.logit_gradient.public_root(),
        }
    }
}
fn folded_rows(values: &[B], rows: usize, feature: &[E]) -> Result<Vec<E>, Error> {
    let weights = eq_weights(feature);
    let width = weights.len();
    if values.len() != rows.checked_mul(width).ok_or(Error::Shape)? {
        return Err(Error::Shape);
    }
    Ok(values
        .chunks_exact(width)
        .map(|row| row.iter().zip(&weights).map(|(v, w)| lift(*v) * *w).sum())
        .collect())
}
pub fn prove(st: &Statement, input: &Inputs<'_>, roots: &Roots) -> Result<LiveProof, Error> {
    st.validate()?;
    if shared::statement_to_bytes(st)
        != shared::statement_to_bytes(&roots.statement(st.shape, st.model_bits, &st.context))
    {
        return Err(Error::Commitment);
    }
    let s = st.shape.sequence;
    let v = st.shape.storage_vocab().map_err(|_| Error::Shape)?;
    let d = 1usize << st.model_bits;
    if input.tokens.len() != s
        || input.labels.len() != st.shape.label_count().map_err(|_| Error::Shape)?
        || input.embedding.len() != v * d
        || input.input.len() != s * d
        || input.upstream.len() != s * d
        || input.scatter.len() != v * d
        || input.probabilities.len() != s * v
        || input.logit_gradient.len() != s * v
        || input
            .tokens
            .iter()
            .any(|&id| id as usize >= st.shape.logical_vocab)
        || input
            .labels
            .iter()
            .any(|&id| id as usize >= st.shape.logical_vocab)
    {
        return Err(Error::Shape);
    }
    let p = shared::points(st)?;
    let pos = eq_weights(&p.gather_sequence);
    let mut f = vec![E::zero(); v];
    for (i, &id) in input.tokens.iter().enumerate() {
        f[id as usize] += pos[i];
    }
    let operand = commit_values(
        &packed::pack(
            &f,
            1 << (zkml_reduction::adamw_native_private_pcs::MIN_VARIABLES - 1),
        )
        .map_err(|_| Error::Shape)?,
    )?;
    let e = folded_rows(input.embedding, v, &p.gather_feature)?;
    let x = folded_rows(input.input, s, &p.gather_feature)?;
    let x_value = x.iter().zip(&pos).map(|(a, b)| *a * *b).sum();
    let (gather, gather_point) = ip::prove(
        &shared::gather_statement(st, &operand.public_root())?,
        &e,
        &f,
        x_value,
        &roots.embedding,
        &operand,
        &roots.input,
    )
    .map_err(|_| Error::Gather)?;
    let q = folded_rows(input.upstream, s, &p.scatter_feature)?;
    let q_values: Vec<_> = q
        .iter()
        .map(|x| x.c0)
        .chain(q.iter().map(|x| x.c1))
        .collect();
    let folded_upstream = commit_values(&q_values)?;
    let compiled = circuit::compile(
        st.shape,
        &shared::query(st, &gather_point)?,
        input.tokens,
        input.labels,
        &q,
    )
    .map_err(|_| Error::Circuit)?;
    compiled.circuit.check().map_err(|_| Error::Circuit)?;
    let output: Vec<_> = compiled
        .output_wires
        .iter()
        .map(|&w| compiled.circuit.witness[w])
        .collect();
    let endpoints = commit_values(&output)?;
    let ctx = shared::arithmetic_context(
        st,
        &operand.public_root(),
        &folded_upstream.public_root(),
        &endpoints.public_root(),
        &gather_point,
    )?;
    let arithmetic_live = argument::prove(
        &compiled.circuit,
        &compiled.groups,
        &[&roots.tokens, &roots.labels, &folded_upstream, &endpoints],
        &ctx,
    )
    .map_err(|_| Error::Arithmetic)?;
    // Public helper only examines roots/query context, so a placeholder opening is
    // not observed. Replace the placeholder immediately with the real joint proof.
    let mut proof = Proof {
        operand: operand.public_root(),
        folded_upstream: folded_upstream.public_root(),
        endpoints: endpoints.public_root(),
        gather,
        arithmetic: arithmetic_live.proof,
        consumers: zkml_reduction::adamw_native_private_pcs::Proof { responses: vec![] },
    };
    let (mut t, expected, forms) = shared::consumer_forms(st, &proof, &gather_point)?;
    let mut states = vec![
        &operand,
        &roots.scatter,
        &folded_upstream,
        &roots.upstream,
        &roots.probabilities,
    ];
    if st.shape.label_rule
        == zkml_reduction::private_training::token_binding_circuit::LabelRule::ShiftedNextToken
    {
        states.push(&roots.probabilities);
    }
    states.extend([&roots.logit_gradient, &endpoints]);
    if states.len() != expected.len() {
        return Err(Error::Shape);
    }
    let (claim, consumers) = pcs::prove(&states, &forms, b"private-indexed-consumers", &mut t)
        .map_err(|_| Error::Consumer)?;
    if claim != E::zero() {
        return Err(Error::Consumer);
    }
    proof.consumers = consumers;
    Ok(LiveProof {
        proof,
        operand,
        folded_upstream,
        endpoints,
        witness: arithmetic_live.witness,
        _ports: arithmetic_live.ports,
    })
}
#[cfg(test)]
#[path = "indexed_embedding_tests.rs"]
mod tests;
