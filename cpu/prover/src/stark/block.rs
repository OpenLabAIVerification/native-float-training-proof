//! STARK bet, end-to-end: a full decode attention sub-block reduced
//! commit-nothing to its input, composing every WS1/WS2 primitive plus the
//! WS0-style committed-weight matmul, PCS-generic over Goldilocks / BN254.
//!
//! Forward (decode, 1 query row, one head, S cached keys):
//!   h   = RMSNorm(x)                    (x = block input, committed anchor)
//!   q   = h · Wq                        (Wq committed weight)
//!   qr  = RoPE(q)                       (public rotation)
//!   attn= softmax(qr·Kᵀ / √d) · V       (Kᵀ, V = committed cache anchors)
//!   o   = attn · Wo                     (Wo committed weight)
//!   out = x + o                         (residual)
//!
//! Backward `EvalClaim` walk, from a claim on `out`:
//!   out → [residual split, reveal o(ρ)] → x_A , o_claim
//!   o_claim → [Wo matmul] → attn_claim
//!   attn_claim → [attention inner] → (qr_claim, kᵀ_claim, v_claim)
//!   qr_claim → [RoPE] → q_claim → [Wq matmul] → h_claim → [RMSNorm] → x_B
//!   batch(x_A, x_B) → x_claim
//! committing ONLY {x, Kᵀ, V, Wq, Wo}; h, q, qr, scores, exp, P, attn, o all
//! virtual. In decode, K/V come from the cache (committed), so only Q chains
//! back to x — exactly the anchor treatment WS1 already uses.

use crate::hash_pcs::MultilinearPcs;
use crate::lookup::Table;
use crate::matmul::{EvalClaim, Matrix};
use crate::stark::attn::base::{
    prove_attention_inner, prove_batch_n, verify_attention_inner, verify_batch_n, AttnInnerProof, AttnInnerWitness,
    BatchTwoProof,
};
use crate::stark::mlp::base::{prove_chained_matmul, verify_chained_matmul, ChainedMatmulPcsProof};
use crate::stark::norm::{
    prove_rmsnorm_chained, prove_rope_chained, verify_rmsnorm_chained, verify_rope_chained, RmsNormChainedProof,
    RmsNormParams, RopeChainedProof,
};
use crate::transcript::Transcript;
use ark_ff::PrimeField;
use ark_poly::Polynomial;

/// Witness for the attention sub-block. `*_prover`/`*_c` are the PCS handles for
/// the committed weights; the anchors (x, Kᵀ, V) are committed by the caller.
pub struct AttnBlockWitness<'a, F: PrimeField, P: MultilinearPcs<F>> {
    pub x_evals: &'a [F],       // 1×d_model input (residual)
    pub x_real: &'a [f64],      // for RMSNorm's rsqrt
    pub h: &'a Matrix<F>,       // RMSNorm(x), 1×d_model
    pub wq: &'a Matrix<F>,      // d_model×d_head
    pub wq_prover: &'a P::Prover,
    pub wq_c: &'a P::Commitment,
    pub q: &'a Matrix<F>,       // h·Wq, 1×d_head
    pub rope: &'a Matrix<F>,    // public d_head×d_head rotation
    pub qr: &'a Matrix<F>,      // RoPE(q), 1×d_head (attention query)
    pub p: &'a Matrix<F>,       // P = exp·r, normalized weights, 1×S (virtual)
    pub kt: &'a Matrix<F>,      // Kᵀ, d_head×S (cache anchor)
    pub v: &'a Matrix<F>,       // V, S×d_head (cache anchor)
    pub exp_evals: &'a [F],
    pub scaled_scores_evals: &'a [F],
    pub r_sm: F,                // softmax reciprocal 1/Σexp
    pub sum_sm: F,              // Σexp
    pub attn: &'a Matrix<F>,    // P·V, 1×d_head
    pub wo: &'a Matrix<F>,      // d_head×d_model
    pub wo_prover: &'a P::Prover,
    pub wo_c: &'a P::Commitment,
    pub o: &'a Matrix<F>,       // attn·Wo, 1×d_model
}

pub struct AttnBlockProof<F: PrimeField, P: MultilinearPcs<F>> {
    pub o_at_out: F,
    pub o_matmul: ChainedMatmulPcsProof<F, P>,
    pub attn: AttnInnerProof<F>,
    pub rope: RopeChainedProof<F>,
    pub q_matmul: ChainedMatmulPcsProof<F, P>,
    pub rmsnorm: RmsNormChainedProof<F>,
    pub x_batch: BatchTwoProof<F>,
}

/// Prover: reduce a claim on the sub-block output `out` to a claim on the input
/// `x` (plus the Kᵀ/V cache-anchor claims), committing only {x, Kᵀ, V, Wq, Wo}.
#[allow(clippy::too_many_arguments)]
pub fn prove_attention_block<F: PrimeField, P: MultilinearPcs<F>>(
    pcs: &P,
    wit: &AttnBlockWitness<'_, F, P>,
    table: &Table<F>,
    n_model_vars: usize,
    n_dim_vars: usize,
    n_s_vars: usize,
    rms: &RmsNormParams,
    out_claim: &EvalClaim<F>,
    transcript: &mut Transcript,
) -> ((EvalClaim<F>, EvalClaim<F>, EvalClaim<F>), AttnBlockProof<F, P>) {
    pcs.absorb_commitment(wit.wq_c, transcript);
    pcs.absorb_commitment(wit.wo_c, transcript);

    // 1. residual out = x + o: reveal o(ρ_out); split into x_A and o_claim.
    let o_at_out = wit.o.mle().evaluate(&out_claim.point);
    transcript.absorb_field_elements(&[o_at_out]);
    let x_a = EvalClaim { point: out_claim.point.clone(), value: out_claim.value - o_at_out };
    let o_claim = EvalClaim { point: out_claim.point.clone(), value: o_at_out };

    // 2. o = attn·Wo → attn_claim.
    let (attn_claim, o_matmul) = prove_chained_matmul(pcs, wit.attn, wit.wo, wit.wo_prover, &o_claim, transcript);

    // 3. attention inner → (qr, kᵀ, v) claims.
    let half = (n_dim_vars as u32) / 2;
    let aw = AttnInnerWitness {
        q: wit.qr, kt: wit.kt, v: wit.v, p: wit.p, exp_evals: wit.exp_evals,
        scaled_scores_evals: wit.scaled_scores_evals, r: wit.r_sm, sum: wit.sum_sm,
    };
    let ((qr_claim, kt_claim, v_claim), attn) =
        prove_attention_inner(&aw, table, n_dim_vars, n_s_vars, half, &attn_claim, transcript);

    // 4. qr = RoPE(q) → q_claim; q = h·Wq → h_claim; h = RMSNorm(x) → x_B.
    let (q_claim, rope) = prove_rope_chained(wit.q, wit.rope, &qr_claim, transcript);
    let (h_claim, q_matmul) = prove_chained_matmul(pcs, wit.h, wit.wq, wit.wq_prover, &q_claim, transcript);
    let (x_b, rmsnorm) = prove_rmsnorm_chained(wit.x_evals, wit.x_real, rms, &h_claim, transcript);

    // 5. fuse the two input claims.
    let (x_claim, x_batch) = prove_batch_n(wit.x_evals, n_model_vars, &[x_a, x_b], transcript);

    ((x_claim, kt_claim, v_claim), AttnBlockProof { o_at_out, o_matmul, attn, rope, q_matmul, rmsnorm, x_batch })
}

/// Verifier: mirror the walk, returning (x, Kᵀ, V) claims for the caller to
/// check against the committed anchors. `rope` is the public rotation matrix.
#[allow(clippy::too_many_arguments)]
pub fn verify_attention_block<F: PrimeField, P: MultilinearPcs<F>>(
    pcs: &P,
    wq_c: &P::Commitment,
    wo_c: &P::Commitment,
    rope: &Matrix<F>,
    table: &Table<F>,
    n_model_vars: usize,
    n_dim_vars: usize,
    n_s_vars: usize,
    rms: &RmsNormParams,
    out_claim: &EvalClaim<F>,
    transcript: &mut Transcript,
    proof: &AttnBlockProof<F, P>,
) -> Option<(EvalClaim<F>, EvalClaim<F>, EvalClaim<F>)> {
    pcs.absorb_commitment(wq_c, transcript);
    pcs.absorb_commitment(wo_c, transcript);

    transcript.absorb_field_elements(&[proof.o_at_out]);
    let x_a = EvalClaim { point: out_claim.point.clone(), value: out_claim.value - proof.o_at_out };
    let o_claim = EvalClaim { point: out_claim.point.clone(), value: proof.o_at_out };

    let attn_claim = verify_chained_matmul(pcs, 0, n_dim_vars, n_model_vars, wo_c, &o_claim, transcript, &proof.o_matmul)?;

    let half = (n_dim_vars as u32) / 2;
    let (qr_claim, kt_claim, v_claim) =
        verify_attention_inner(table, n_dim_vars, n_s_vars, half, &attn_claim, transcript, &proof.attn)?;

    let q_claim = verify_rope_chained(rope, &qr_claim, transcript, &proof.rope)?;
    let h_claim = verify_chained_matmul(pcs, 0, n_model_vars, n_dim_vars, wq_c, &q_claim, transcript, &proof.q_matmul)?;
    let x_b = verify_rmsnorm_chained(rms, &h_claim, transcript, &proof.rmsnorm)?;

    let x_claim = verify_batch_n(n_model_vars, &[x_a, x_b], transcript, &proof.x_batch)?;
    Some((x_claim, kt_claim, v_claim))
}

#[cfg(test)]
mod tests;
