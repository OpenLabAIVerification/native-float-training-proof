//! **The verifier half of the Hadamard-product argument** (TCB_SPLIT_MAP.md
//! §5.2 step 2).
//!
//! The reduction: `C = A ⊙ B` iff for random `τ`,
//! `C(τ) = Σ_x eq(τ,x)·A(x)·B(x)`. That is a degree-3 sum-check; in the
//! commit-nothing chaining the verifier consumes `C`'s claim at `τ` and returns
//! the two input claims at the shared sum-check point `r`.
//!
//! `eq(τ,r)` is PUBLIC and the verifier evaluates it itself rather than reading
//! a prover-supplied value — the property [`eq_at`]/[`eq_at_ext`] exist to make
//! true, and the reason they are `S` rather than `V`.
//!
//! # Why this module was blocked on nothing it calls
//!
//! `hadamard` measures ZERO out-edges under both passes of the import graph and
//! still could not move: [`HadamardError`] is local, and three of its five
//! variants wrap `pcs::PcsError` while a fourth wraps `sumcheck::SumcheckError`.
//! An item moves only when the transitive closure of every type in its
//! SIGNATURE has moved, and shared error enums are where that closure is widest.
//! Both wrapped enums crossed with this step; the enum itself is unchanged, so
//! the BN254-era `verify` that still returns `APcs`/`BPcs`/`CPcs` keeps working
//! from `zkml_proto::hadamard`.
//!
//! The prover half — `hadamard`, `prove`, `prove_chained`, `prove_chained_ext`,
//! `eq_evals_ext`, `lift2` — and the BN254-era committed `verify` stayed in
//! `zkml_proto::hadamard`, which re-exports this module.

use crate::goldilocks::Goldilocks2;
use crate::matmul::EvalClaim;
use crate::pcs::PcsError;
use crate::sumcheck::{self, Sumcheck3Proof, SumcheckError};
use crate::sumcheck_ext::{self, Sumcheck3ExtProof};
use crate::transcript::Transcript;
use ark_ff::PrimeField;

#[derive(Debug, PartialEq, Eq)]
pub enum HadamardError {
    Sumcheck(SumcheckError),
    FinalEvalMismatch,
    APcs(PcsError),
    BPcs(PcsError),
    CPcs(PcsError),
}

/// eq(tau, r) = prod_i ( tau_i r_i + (1 - tau_i)(1 - r_i) ).
///
/// `S`: the prover builds the same tensor and the verifier evaluates this
/// closed form, so a divergence here is a divergence in the protocol — which is
/// why it is ONE body now, [`crate::goldilocks::eq_eval`], re-exported under the
/// old name. No call site and no transcript byte moves.
pub use crate::goldilocks::eq_eval as eq_at;

#[derive(Clone, Debug)]
pub struct ChainedHadamardProof<F: PrimeField> {
    pub sumcheck_proof: Sumcheck3Proof<F>,
    pub a_final_eval: F,
    pub b_final_eval: F,
}

/// Verifier for `prove_chained`: returns the reduced (A, B) claims.
pub fn verify_chained<F: PrimeField>(
    c_claim: &EvalClaim<F>,
    num_vars: usize,
    transcript: &mut Transcript,
    proof: &ChainedHadamardProof<F>,
) -> Result<(EvalClaim<F>, EvalClaim<F>), HadamardError> {
    let (r, expected_final) = sumcheck::verify3(c_claim.value, num_vars, &proof.sumcheck_proof, transcript)
        .map_err(HadamardError::Sumcheck)?;
    // eq is public: verifier evaluates it at (tau, r) directly.
    if expected_final != eq_at(&c_claim.point, &r) * proof.a_final_eval * proof.b_final_eval {
        return Err(HadamardError::FinalEvalMismatch);
    }
    Ok((
        EvalClaim { point: r.clone(), value: proof.a_final_eval },
        EvalClaim { point: r, value: proof.b_final_eval },
    ))
}

/// eq(tau, r) over GF(p²) — the same [`crate::goldilocks::eq_eval`] at
/// `F = Goldilocks2`. It was a separate hard-typed body only because the
/// original predated the `Field`-generic one.
pub use crate::goldilocks::eq_eval as eq_at_ext;

#[derive(Clone, Debug)]
pub struct ChainedHadamardProofExt {
    pub sumcheck_proof: Sumcheck3ExtProof,
    pub a_final_eval: Goldilocks2,
    pub b_final_eval: Goldilocks2,
}

/// Verifier for `prove_chained_ext`.
pub fn verify_chained_ext(
    c_claim: &EvalClaim<Goldilocks2>,
    num_vars: usize,
    transcript: &mut Transcript,
    proof: &ChainedHadamardProofExt,
) -> Result<(EvalClaim<Goldilocks2>, EvalClaim<Goldilocks2>), HadamardError> {
    let (r, expected_final) = sumcheck_ext::verify3_ext(c_claim.value, num_vars, &proof.sumcheck_proof, transcript)
        .ok_or(HadamardError::FinalEvalMismatch)?;
    if expected_final != eq_at_ext(&c_claim.point, &r) * proof.a_final_eval * proof.b_final_eval {
        return Err(HadamardError::FinalEvalMismatch);
    }
    Ok((
        EvalClaim { point: r.clone(), value: proof.a_final_eval },
        EvalClaim { point: r, value: proof.b_final_eval },
    ))
}
