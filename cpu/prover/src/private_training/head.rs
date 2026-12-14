//! Producer for the linked private output-head slice, preserving source roots.
//! Decoder, normalization and scalar-loss proofs are separate obligations.
use super::{head_relations as relations, indexed_embedding as indexed, matmul};
use crate::adamw_native_private_pcs::FreshCommitment;
use crate::goldilocks::Goldilocks as B;
use zkml_reduction::private_training::head::{self as shared, Error, Proof, Statement};
use zkml_reduction::private_training::head_probability_circuit::Profile;
use zkml_reduction::private_training::token_binding_circuit::Shape;

pub struct Inputs<'a> {
    pub indexed: indexed::Inputs<'a>,
    pub normalized: &'a [B],
    pub logits: &'a [B],
    pub grad_normalized: &'a [B],
    /// Physical [features,vocabulary].
    pub head_gradient: &'a [B],
    /// Physical [vocabulary,features].
    pub tied_gradient: &'a [B],
}
pub struct Roots {
    pub indexed: indexed::Roots,
    pub normalized: FreshCommitment,
    pub logits: FreshCommitment,
    pub grad_normalized: FreshCommitment,
    pub head_gradient: FreshCommitment,
    pub tied_gradient: FreshCommitment,
}
fn commit_values(v: &[B]) -> Result<FreshCommitment, Error> {
    FreshCommitment::commit(v).map_err(|_| Error::Commitment)
}
/// Commit all thirteen sources BEFORE deriving any operation challenges.
pub fn commit(input: &Inputs<'_>) -> Result<Roots, Error> {
    Ok(Roots {
        indexed: indexed::commit(&input.indexed).map_err(|_| Error::Commitment)?,
        normalized: commit_values(input.normalized)?,
        logits: commit_values(input.logits)?,
        grad_normalized: commit_values(input.grad_normalized)?,
        head_gradient: commit_values(input.head_gradient)?,
        tied_gradient: commit_values(input.tied_gradient)?,
    })
}
impl Roots {
    pub fn statement(
        &self,
        shape: Shape,
        model_bits: usize,
        probability_profile: Profile,
        context: &[u8],
    ) -> Statement {
        let i = &self.indexed;
        Statement {
            shape,
            model_bits,
            probability_profile,
            context: context.to_vec(),
            tokens: i.tokens.public_root(),
            labels: i.labels.public_root(),
            embedding: i.embedding.public_root(),
            input: i.input.public_root(),
            upstream: i.upstream.public_root(),
            scatter: i.scatter.public_root(),
            probabilities: i.probabilities.public_root(),
            logit_gradient: i.logit_gradient.public_root(),
            normalized: self.normalized.public_root(),
            logits: self.logits.public_root(),
            grad_normalized: self.grad_normalized.public_root(),
            head_gradient: self.head_gradient.public_root(),
            tied_gradient: self.tied_gradient.public_root(),
        }
    }
    /// Cumulative source-opening counts, in the public statement's field order.
    pub fn openings_used(&self) -> [usize; 13] {
        let i = &self.indexed;
        [
            i.tokens.openings_used(),
            i.labels.openings_used(),
            i.embedding.openings_used(),
            i.input.openings_used(),
            i.upstream.openings_used(),
            i.scatter.openings_used(),
            i.probabilities.openings_used(),
            i.logit_gradient.openings_used(),
            self.normalized.openings_used(),
            self.logits.openings_used(),
            self.grad_normalized.openings_used(),
            self.head_gradient.openings_used(),
            self.tied_gradient.openings_used(),
        ]
    }
}
/// Uses the SAME borrowed source allocations throughout; no root is imported or
/// recommitted and no opening counter is reset. Keep these allocations for later
/// consumers and account for the remaining budget before composing another proof.
pub fn prove(st: &Statement, input: &Inputs<'_>, roots: &Roots) -> Result<Proof, Error> {
    st.validate()?;
    if shared::statement_to_bytes(st)
        != shared::statement_to_bytes(&roots.statement(
            st.shape,
            st.model_bits,
            st.probability_profile,
            &st.context,
        ))
    {
        return Err(Error::Commitment);
    }
    let i = &roots.indexed;
    let v = &input.indexed;
    let indexed = indexed::prove(&shared::indexed_statement(st)?, v, i)
        .map_err(|_| Error::Indexed)?
        .proof;
    let probability = relations::prove(
        &shared::probability_statement(st)?,
        &[input.logits, v.probabilities],
        &[&roots.logits, &i.probabilities],
    )
    .map_err(|_| Error::Probability)?
    .proof;
    let forward = matmul::prove(
        &shared::forward_statement(st)?,
        &matmul::Inputs {
            a: input.normalized,
            b: v.embedding,
            c: input.logits,
        },
        &roots.normalized,
        &i.embedding,
        &roots.logits,
    )
    .map_err(|_| Error::Forward)?;
    let activation_backward = matmul::prove(
        &shared::activation_backward_statement(st)?,
        &matmul::Inputs {
            a: v.logit_gradient,
            b: v.embedding,
            c: input.grad_normalized,
        },
        &i.logit_gradient,
        &i.embedding,
        &roots.grad_normalized,
    )
    .map_err(|_| Error::ActivationBackward)?;
    let weight_backward = matmul::prove(
        &shared::weight_backward_statement(st)?,
        &matmul::Inputs {
            a: input.normalized,
            b: v.logit_gradient,
            c: input.head_gradient,
        },
        &roots.normalized,
        &i.logit_gradient,
        &roots.head_gradient,
    )
    .map_err(|_| Error::WeightBackward)?;
    let tied = relations::prove(
        &shared::tied_statement(st)?,
        &[v.scatter, input.head_gradient, input.tied_gradient],
        &[&i.scatter, &roots.head_gradient, &roots.tied_gradient],
    )
    .map_err(|_| Error::Tied)?
    .proof;
    Ok(Proof {
        indexed,
        probability,
        forward,
        activation_backward,
        weight_backward,
        tied,
    })
}
