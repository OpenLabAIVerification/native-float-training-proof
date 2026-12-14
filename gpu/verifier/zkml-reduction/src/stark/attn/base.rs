//! **The verifier half of the commit-nothing reduction primitives**
//! (TCB_SPLIT_MAP.md §5.2 step 3): the five that are field-generic and need no
//! table — bilinear matmul, matmul against a PUBLIC operand, sum, and the
//! two-point / N-point claim batchers.
//!
//! Two things here are `S` rather than `V`, and both are load-bearing:
//!
//! * [`eq_weights`] / [`eq_eval`] — the equality-indicator MLE. The prover
//!   builds the tensor; the verifier evaluates the closed form. `eq_eval` in
//!   particular is why [`verify_batch_two`]/[`verify_batch_n`] are sound: `w`'s
//!   value at the sum-check point is PUBLIC and the verifier computes it rather
//!   than reading it. Two copies that disagreed anywhere would accept a
//!   different protocol.
//! * [`verify_matmul_public_b`] recomputes B's restriction from the public
//!   `Matrix` instead of trusting a prover-supplied `b_final`. That is the whole
//!   argument for a public linear map (RoPE), and it is why `Matrix` had to
//!   cross with these.
//!
//! Every `prove_*`, the softmax/attention-inner pair (which need `lookup::Table`
//! and the `field_bound!` magnitude consts) and the canonical exponential stayed
//! in `zkml_proto::stark::attn::base`, which re-exports this module.

use crate::matmul::{EvalClaim, Matrix};
use crate::sumcheck::{self, SumcheckProof};
use crate::transcript::Transcript;
use ark_ff::PrimeField;
use ark_poly::{DenseMultilinearExtension, Polynomial};

/// eq(z, ·) weights, z[0] = LSB (matches `sumcheck`'s little-endian point).
pub use crate::goldilocks::eq_weights;

/// eq(a, b) = ∏_i (a_i b_i + (1-a_i)(1-b_i)); the MLE of the equality indicator.
/// ONE body, beside `eq_weights` above.
pub use crate::goldilocks::eq_eval;

pub fn mle<F: PrimeField>(n_vars: usize, evals: Vec<F>) -> DenseMultilinearExtension<F> {
    DenseMultilinearExtension::from_evaluations_vec(n_vars, evals)
}

#[derive(Clone, Debug)]
pub struct MatmulVirtualProof<F: PrimeField> {
    pub sumcheck: SumcheckProof<F>,
    pub a_final: F,
    pub b_final: F,
}

/// Verifier for `prove_matmul_virtual`.
pub fn verify_matmul_virtual<F: PrimeField>(
    a_n_row_vars: usize,
    b_n_row_vars: usize,
    b_n_col_vars: usize,
    c_claim: &EvalClaim<F>,
    transcript: &mut Transcript,
    proof: &MatmulVirtualProof<F>,
) -> Option<(EvalClaim<F>, EvalClaim<F>)> {
    if c_claim.point.len() != b_n_col_vars + a_n_row_vars {
        return None;
    }
    let (r_j, r_i) = c_claim.point.split_at(b_n_col_vars);
    let (k_point, expected) = sumcheck::verify(c_claim.value, b_n_row_vars, &proof.sumcheck, transcript).ok()?;
    if expected != proof.a_final * proof.b_final {
        return None;
    }
    let a_point: Vec<F> = k_point.iter().chain(r_i.iter()).copied().collect();
    let b_point: Vec<F> = r_j.iter().chain(k_point.iter()).copied().collect();
    Some((EvalClaim { point: a_point, value: proof.a_final }, EvalClaim { point: b_point, value: proof.b_final }))
}

#[derive(Clone, Debug)]
pub struct MatmulPublicBProof<F: PrimeField> {
    pub sumcheck: SumcheckProof<F>,
    pub a_final: F,
}

/// Verifier for `prove_matmul_public_b`: recomputes B's restriction by `r_j`
/// (public), evaluates it at the sum-check point, and checks the product.
pub fn verify_matmul_public_b<F: PrimeField>(
    a_n_row_vars: usize,
    b: &Matrix<F>,
    c_claim: &EvalClaim<F>,
    transcript: &mut Transcript,
    proof: &MatmulPublicBProof<F>,
) -> Option<EvalClaim<F>> {
    if c_claim.point.len() != b.n_col_vars + a_n_row_vars {
        return None;
    }
    let (r_j, r_i) = c_claim.point.split_at(b.n_col_vars);
    let (k_point, expected) = sumcheck::verify(c_claim.value, b.n_row_vars, &proof.sumcheck, transcript).ok()?;
    // b_final = (B restricted by r_j)(k_point), recomputed from public B.
    let eq_bcol = eq_weights(r_j);
    let n_k = 1usize << b.n_row_vars;
    let b_cols = 1usize << b.n_col_vars;
    let g: Vec<F> = (0..n_k).map(|k| (0..b_cols).fold(F::zero(), |s, j| s + eq_bcol[j] * b.get(k, j))).collect();
    let b_final = mle(b.n_row_vars, g).evaluate(&k_point);
    if expected != proof.a_final * b_final {
        return None;
    }
    let a_point: Vec<F> = k_point.iter().chain(r_i.iter()).copied().collect();
    Some(EvalClaim { point: a_point, value: proof.a_final })
}

/// Verifier for `prove_sum_virtual`. The all-ones poly's MLE at `point` is 1
/// (public), so the reduced product equals `f(point)` directly.
pub fn verify_sum_virtual<F: PrimeField>(
    claimed_sum: F,
    n_vars: usize,
    transcript: &mut Transcript,
    proof: &SumcheckProof<F>,
) -> Option<EvalClaim<F>> {
    let (point, expected) = sumcheck::verify(claimed_sum, n_vars, proof, transcript).ok()?;
    Some(EvalClaim { point, value: expected })
}

#[derive(Clone, Debug)]
pub struct BatchTwoProof<F: PrimeField> {
    pub sumcheck: SumcheckProof<F>,
    pub f_final: F,
}

/// Verifier for `prove_batch_two`.
pub fn verify_batch_two<F: PrimeField>(
    n_vars: usize,
    p1: &[F],
    y1: F,
    p2: &[F],
    y2: F,
    transcript: &mut Transcript,
    proof: &BatchTwoProof<F>,
) -> Option<EvalClaim<F>> {
    let alpha: F = transcript.challenge_field_element();
    let target = y1 + alpha * y2;
    let (p3, expected) = sumcheck::verify(target, n_vars, &proof.sumcheck, transcript).ok()?;
    let w_p3 = eq_eval(p1, &p3) + alpha * eq_eval(p2, &p3);
    if expected != w_p3 * proof.f_final {
        return None;
    }
    Some(EvalClaim { point: p3, value: proof.f_final })
}

/// Verifier for `prove_batch_n`.
pub fn verify_batch_n<F: PrimeField>(
    n_vars: usize,
    claims: &[EvalClaim<F>],
    transcript: &mut Transcript,
    proof: &BatchTwoProof<F>,
) -> Option<EvalClaim<F>> {
    let alpha: F = transcript.challenge_field_element();
    let mut power = F::one();
    let mut target = F::zero();
    for c in claims {
        target += power * c.value;
        power *= alpha;
    }
    let (p, expected) = sumcheck::verify(target, n_vars, &proof.sumcheck, transcript).ok()?;
    let mut wp = F::zero();
    let mut power = F::one();
    for c in claims {
        wp += power * eq_eval(&c.point, &p);
        power *= alpha;
    }
    if expected != wp * proof.f_final {
        return None;
    }
    Some(EvalClaim { point: p, value: proof.f_final })
}
