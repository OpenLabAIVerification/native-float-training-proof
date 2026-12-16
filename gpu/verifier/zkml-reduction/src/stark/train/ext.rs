//! **`stark::train::ext`'s VERIFIER half** — TCB_SPLIT_MAP.md §5.2 step 5, the
//! second hub and the largest single item on the list.
//!
//! EIGHTEEN of the module's nineteen `verify_*`, with the proof and view structs
//! their signatures name. Every `prove_*`, every witness builder and the
//! `MultilinearPcsProve` / `LigeroProverState` edges stayed with the prover.
//!
//! Impl-block tax, measured before starting: **ZERO**. `stark::train::ext`
//! declares 22 types and contains no inherent `impl` at all — the same
//! measurement that made §7.6's "the extension-trait tax is worst there" wrong
//! for the first hub.
//!
//! THE NINETEENTH, `verify_drmsnorm_matrix_chained_ext`, is NOT here, and the
//! reason is ownership rather than difficulty: its signature names
//! `stark::norm::RmsNormParams` and its body calls `reduce::check_rsqrt_approx`,
//! both in files another workstream holds this pass (the rsqrt accuracy band).
//! It moves with them, and `resident::reduce::verify_drmsnorm_reduce` — its
//! three-line delegation — moves after that.

use crate::cast::{self, verify_chained_ext, CastProof};
use crate::embed_scatter::public_onehot_eval;
use crate::fp8::Fp8;
use crate::goldilocks::{challenge_goldilocks2, Goldilocks};
use crate::hash_pcs::{LigeroCommitment, LigeroPcs, MultilinearPcsExt};
use crate::matmul::EvalClaim;
use crate::stark::attn::ext::{
    verify_batch_n_ext, verify_batch_n_multi_ext, verify_batch_two_ext, verify_matmul_virtual_ext,
    BatchNMultiProofExt, BatchTwoProofExt, MatmulVirtualProofExt,
};
use crate::stark::requant_ext::{verify_softmax_requant_matrix_ext, SoftmaxRequantProofExt};
use crate::stark::wide_exp_ext::{verify_wide_exp_matrix_ext, WideExpMatrixProofExt};
use crate::transcript::Transcript;
use crate::wide::pow2;
use crate::wide_exp::WideExpTables;

type B = Goldilocks;
type E = crate::goldilocks::Ext;

pub use crate::goldilocks::lift;

/// eq(z, ·) weights over the extension (z[0] = LSB, sum-check variable order).
pub use crate::goldilocks::eq_weights as eq_ext;

/// Transpose a matrix-claim by reordering the point (MLE_{Mᵀ}(r_b,r_a)=MLE_M(r_a,r_b)).
/// `n_lo` = # low (col) vars of the transposed claim's point.
pub fn transpose_claim(c: &EvalClaim<E>, n_lo: usize) -> EvalClaim<E> {
    let (lo, hi) = c.point.split_at(n_lo);
    EvalClaim { point: hi.iter().chain(lo).copied().collect(), value: c.value }
}

pub fn unscale_ext(c: EvalClaim<E>, s: i32) -> EvalClaim<E> {
    EvalClaim { value: c.value * lift(pow2::<B>(s)), point: c.point }
}

/// Convert a claim on the TRUE weight gradient into the claim on the CODE
/// contraction that [`prove_backward_matmul_ext`] / [`verify_backward_matmul_ext`]
/// actually argue.
///
/// # Why this exists (the operand-scale edge)
///
/// `mixed::projection_witness` computes `out = (A·W)·2^-(s_a + s_w)` where `A` is
/// the fp8 operand CODE. The forward therefore multiplies the REAL activation
/// `A·2^-s_a` by the REAL weight `W·2^-s_w`, and the gradient with respect to the
/// real weight is
///
/// ```text
///     dL/dW_real = A_realᵀ·grad_out = (Aᵀ·grad_out)·2^-s_a
/// ```
///
/// The house style for a weight gradient is `grad_W = operandᵀ·grad_out`, which
/// omits that `2^-s_a` — right only when the operand is ALREADY real (attention's
/// `av_norm = P·V`, or any clean unit whose forward has no fp8 operand cast). When
/// the operand is fp8 code the witness must carry `(Aᵀ·grad_out)·2^-s_a`, and the
/// matmul argument underneath — which proves the plain product `Aᵀ·grad_out` —
/// must be handed the claim scaled BACK UP by `2^s_a`. That is this function.
///
/// `s_a` is PUBLIC: it is the same exponent the verifier already spends in its
/// `s_a + s_w` forward unscale sums and pins through the operand's rescale
/// argument, so nothing new is trusted. `s_a = 0` is the identity, which is what
/// every clean (operand-already-real) site passes.
///
/// WHERE THE ENFORCEMENT ACTUALLY LIVES — measured, not assumed. Neutering this
/// on the PROVER side alone leaves every honest proof VERIFYING (mutations
/// M10/M11/M15), because a sum-check's round polynomials are determined by the
/// OPERANDS, not by the claimed value: the prover's `grad_w_claim` argument is
/// never absorbed and never constrains the proof it emits. Neutering it on the
/// VERIFIER side alone, or on both, is caught immediately (M3/M4/M12/M14). So
/// the verifier's `s_a` is the load-bearing one and the prover's is bookkeeping
/// that keeps the two readable as a pair. This is not a soundness gap — the
/// verifier is what decides — but it does mean a prover-only regression here is
/// SILENT, and a future change that made the verifier read `s_a` out of the
/// proof instead of from a public parameter would turn that silence into a hole.
#[inline]
pub fn operand_unscaled_claim(c: &EvalClaim<E>, s_a: i32) -> EvalClaim<E> {
    if s_a == 0 {
        return c.clone();
    }
    EvalClaim { point: c.point.clone(), value: c.value * lift(pow2::<B>(s_a)) }
}

#[derive(Clone)]
pub struct SgdUpdateProofExt {
    pub grad_w_at: E,
}

pub fn verify_sgd_update_ext(
    lr: B,
    wprime_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &SgdUpdateProofExt,
) -> (EvalClaim<E>, EvalClaim<E>) {
    transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&proof.grad_w_at));
    let w_claim = EvalClaim { point: wprime_claim.point.clone(), value: wprime_claim.value + lift(lr) * proof.grad_w_at };
    let grad_w_claim = EvalClaim { point: wprime_claim.point.clone(), value: proof.grad_w_at };
    (w_claim, grad_w_claim)
}

#[derive(Clone)]
pub struct SgdUpdateBatchedProofExt {
    /// grad_b(ρ) for each of the B per-sequence gradients, at the W'-claim point.
    pub grad_at: Vec<E>,
}

pub fn verify_sgd_update_batched_ext(
    n_batch: usize,
    lr: B,
    wprime_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &SgdUpdateBatchedProofExt,
) -> Option<(EvalClaim<E>, Vec<EvalClaim<E>>)> {
    if proof.grad_at.len() != n_batch {
        return None;
    }
    transcript.absorb_ext_slice(&proof.grad_at);
    let sum: E = proof.grad_at.iter().copied().sum();
    let w_claim = EvalClaim { point: wprime_claim.point.clone(), value: wprime_claim.value + lift(lr) * sum };
    let grad_claims = proof
        .grad_at
        .iter()
        .map(|&v| EvalClaim { point: wprime_claim.point.clone(), value: v })
        .collect();
    Some((w_claim, grad_claims))
}

#[derive(Clone)]
pub struct SgdChainProofExt {
    /// One relational update per step, emitted in REVERSE application order
    /// (step T−1 first): the verifier replays them front-to-back to walk the
    /// claim from master_T down to master_0.
    pub steps: Vec<SgdUpdateProofExt>,
}

/// Verifier mirror: walk the claim from master_T to master_0. Returns
/// `(master_0_claim, grad_claims_in_step_order)` or `None` on step-count mismatch.
pub fn verify_sgd_chain_ext(
    n_steps: usize,
    lr: B,
    master_t_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &SgdChainProofExt,
) -> Option<(EvalClaim<E>, Vec<EvalClaim<E>>)> {
    if proof.steps.len() != n_steps {
        return None;
    }
    let mut claim = master_t_claim.clone();
    let mut grad_claims = Vec::with_capacity(n_steps);
    for sgd in &proof.steps {
        let (master_prev, grad_claim) = verify_sgd_update_ext(lr, &claim, transcript, sgd);
        grad_claims.push(grad_claim);
        claim = master_prev;
    }
    grad_claims.reverse(); // steps were emitted in reverse; restore step order
    Some((claim, grad_claims))
}

#[derive(Clone)]
pub struct ModelSgdChainProofExt {
    pub weights: Vec<SgdChainProofExt>,
}

/// Verifier mirror. `n_steps` is the (shared) step count. Returns per-weight
/// `master_0` claims, or `None` on a step-count mismatch in any weight.
pub fn verify_model_sgd_chain_ext(
    n_weights: usize,
    n_steps: usize,
    lr: B,
    master_t_claims: &[EvalClaim<E>],
    transcript: &mut Transcript,
    proof: &ModelSgdChainProofExt,
) -> Option<Vec<EvalClaim<E>>> {
    if proof.weights.len() != n_weights || master_t_claims.len() != n_weights {
        return None;
    }
    let mut m0_claims = Vec::with_capacity(n_weights);
    for (claim, wp) in master_t_claims.iter().zip(&proof.weights) {
        let (m0, _grad_claims) = verify_sgd_chain_ext(n_steps, lr, claim, transcript, wp)?;
        m0_claims.push(m0);
    }
    Some(m0_claims)
}

#[derive(Clone)]
pub struct ModelSgdChainMultiProofExt {
    /// `[weight][fused-claim]` — one chain per (weight, fused point).
    pub weights: Vec<Vec<SgdChainProofExt>>,
}

/// Verifier mirror for the fused-shape whole-model chain.
pub fn verify_model_sgd_chain_multi_ext(
    n_steps: usize,
    lr: B,
    master_t_claims: &[Vec<EvalClaim<E>>],
    transcript: &mut Transcript,
    proof: &ModelSgdChainMultiProofExt,
) -> Option<Vec<Vec<EvalClaim<E>>>> {
    if proof.weights.len() != master_t_claims.len() {
        return None;
    }
    let mut m0 = Vec::with_capacity(master_t_claims.len());
    for (claim_list, w_proofs) in master_t_claims.iter().zip(&proof.weights) {
        if w_proofs.len() != claim_list.len() {
            return None;
        }
        let mut w_m0 = Vec::with_capacity(claim_list.len());
        for (claim, p) in claim_list.iter().zip(w_proofs) {
            let (m0c, _g) = verify_sgd_chain_ext(n_steps, lr, claim, transcript, p)?;
            w_m0.push(m0c);
        }
        m0.push(w_m0);
    }
    Some(m0)
}

#[derive(Clone)]
pub struct ModelSgdChainPrefixProofExt {
    /// `[weight][step][fused-claim]` — each a prefix-length (= step index) chain.
    pub weights: Vec<Vec<Vec<SgdChainProofExt>>>,
}

/// Verifier mirror. `step_claims[w][t]` supplies both the incoming master_t
/// claims and (by position `t`) each chain's required prefix length. Returns
/// `[weight][step][fused]` master_0 claims, or `None` on any structural mismatch.
pub fn verify_model_sgd_chain_prefix_ext(
    lr: B,
    step_claims: &[Vec<Vec<EvalClaim<E>>>],
    transcript: &mut Transcript,
    proof: &ModelSgdChainPrefixProofExt,
) -> Option<Vec<Vec<Vec<EvalClaim<E>>>>> {
    if proof.weights.len() != step_claims.len() {
        return None;
    }
    let mut m0 = Vec::with_capacity(step_claims.len());
    for (w_steps, w_proofs) in step_claims.iter().zip(&proof.weights) {
        if w_proofs.len() != w_steps.len() {
            return None;
        }
        let mut w_m0 = Vec::with_capacity(w_steps.len());
        for (t, (fused_list, s_proofs)) in w_steps.iter().zip(w_proofs).enumerate() {
            if s_proofs.len() != fused_list.len() {
                return None;
            }
            let mut s_m0 = Vec::with_capacity(fused_list.len());
            for (claim, p) in fused_list.iter().zip(s_proofs) {
                let (m0c, _g) = verify_sgd_chain_ext(t, lr, claim, transcript, p)?;
                s_m0.push(m0c);
            }
            w_m0.push(s_m0);
        }
        m0.push(w_m0);
    }
    Some(m0)
}

pub struct MasterWeightSgdProofExt {
    pub cast: CastProof<B, Fp8>, // W_fp8 = round(W_m) at master_frac
    pub sgd: SgdUpdateProofExt,  // W_m' = W_m − lr·grad_W
    pub batch: BatchTwoProofExt, // fuse the two W_m claims
}

pub struct MasterWeightSgdFusedProofExt {
    pub cast: CastProof<B, Fp8>, // W_fp8 = round(W_m) at master_frac (one reveal)
    pub sgd: SgdUpdateProofExt,  // W_m' = W_m − lr·grad_W
}

/// Verifier for `prove_master_weight_sgd_fused_ext`. Returns (master claims,
/// grad_W claim); every master claim must be checked against the committed
/// master (multi-point open).
pub fn verify_master_weight_sgd_fused_ext(
    master_frac: u32,
    lr: B,
    n_vars: usize,
    wfp8_claims: &[EvalClaim<E>],
    wmaster_prime_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &MasterWeightSgdFusedProofExt,
) -> Option<(Vec<EvalClaim<E>>, EvalClaim<E>)> {
    let mut master_claims =
        cast::verify_chained_multi_ext::<Fp8>(wfp8_claims, n_vars, master_frac, transcript, &proof.cast).ok()?;
    let (master_claim_sgd, grad_w_claim) = verify_sgd_update_ext(lr, wmaster_prime_claim, transcript, &proof.sgd);
    master_claims.push(master_claim_sgd);
    Some((master_claims, grad_w_claim))
}

/// Verifier for `prove_master_weight_sgd_ext`. Returns (master anchor, grad_W claim).
pub fn verify_master_weight_sgd_ext(
    master_frac: u32,
    lr: B,
    n_vars: usize,
    wfp8_claim: &EvalClaim<E>,
    wmaster_prime_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &MasterWeightSgdProofExt,
) -> Option<(EvalClaim<E>, EvalClaim<E>)> {
    let master_claim_1 = verify_chained_ext::<Fp8>(wfp8_claim, n_vars, master_frac, transcript, &proof.cast).ok()?;
    let (master_claim_2, grad_w_claim) = verify_sgd_update_ext(lr, wmaster_prime_claim, transcript, &proof.sgd);
    let master_anchor = verify_batch_two_ext(
        n_vars, &master_claim_1.point, master_claim_1.value, &master_claim_2.point, master_claim_2.value, transcript,
        &proof.batch,
    )?;
    Some((master_anchor, grad_w_claim))
}

#[derive(Clone)]
pub struct BackwardMatmulProofExt {
    pub matmul: MatmulVirtualProofExt,
}

pub fn verify_backward_matmul_ext(
    n_model_vars: usize,
    n_s_vars: usize,
    n_vocab_vars: usize,
    grad_w_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &BackwardMatmulProofExt,
) -> Option<(EvalClaim<E>, EvalClaim<E>)> {
    // grad_W = xᵀ·grad_logits: a=xᵀ (dm rows, S contract), b=grad_logits (S rows, V cols).
    let (xt_claim, grad_logits_claim) =
        verify_matmul_virtual_ext(n_model_vars, n_s_vars, n_vocab_vars, grad_w_claim, transcript, &proof.matmul)?;
    let x_claim = transpose_claim(&xt_claim, n_s_vars);
    Some((x_claim, grad_logits_claim))
}

pub fn verify_backward_input_matmul_ext(
    pcs: &LigeroPcs,
    n_s_vars: usize,
    n_vocab_vars: usize,
    n_model_vars: usize,
    w_c: &LigeroCommitment,
    grad_in_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &crate::stark::mlp::ext::ChainedMatmulExtProof,
) -> Option<EvalClaim<E>> {
    let (go_claim, w_claim) = verify_backward_input_matmul_core_ext(
        n_s_vars, n_vocab_vars, n_model_vars, grad_in_claim, &proof.sumcheck, proof.a_final,
        proof.b_final, transcript,
    )?;
    // The only thing the committed-W wrapper adds: discharge the W claim on the
    // spot instead of returning it.
    if !pcs.verify_ext(
        w_c, &w_claim.point, w_claim.value, &proof.b_proof, n_model_vars + n_vocab_vars, transcript,
    ) {
        return None;
    }
    Some(go_claim)
}

/// THE ONE BODY of the backward input-matmul verifier
/// (`grad_in = grad_out·Wᵀ`), over the proof's FIELDS and WITHOUT the PCS check.
///
/// `resident::reduce::verify_matmul_reduce_bt` was a second copy of this minus the
/// opening — the resident path leaves `W` virtual and discharges its claim
/// upstream through the master tie — and now delegates here. So the "same shape,
/// opposite contraction axis" pair the resident module's own doc warns about is
/// one implementation, and the difference between the two entry points is
/// exactly and only whether the emitted W claim is opened or returned.
///
/// **Point layout**, which is where the forward and backward twins get confused:
/// `grad_in_claim.point` is `[r_k (dm) ‖ r_i (s)]`; BOTH halves are consumed as
/// restriction eq-vectors and the `V` axis is re-randomized, so the grad_out
/// claim lands at `[j_point ‖ r_i]` and the W claim at `[j_point ‖ r_k]`. Note
/// that is `[col ‖ row]` — the same layout `verify_matmul_virtual_core_ext` opens
/// a committed `B` at, which is what lets the forward and backward claims on one
/// weight batch together.
#[allow(clippy::too_many_arguments)]
pub fn verify_backward_input_matmul_core_ext(
    n_s_vars: usize,
    n_vocab_vars: usize,
    n_model_vars: usize,
    grad_in_claim: &EvalClaim<E>,
    sumcheck: &crate::sumcheck_ext::SumcheckExtProof,
    a_final: E,
    b_final: E,
    transcript: &mut Transcript,
) -> Option<(EvalClaim<E>, EvalClaim<E>)> {
    use crate::sumcheck_ext::verify_ext;
    if grad_in_claim.point.len() != n_model_vars + n_s_vars {
        return None;
    }
    let (r_k, r_i) = grad_in_claim.point.split_at(n_model_vars);
    let (j_point, expected) =
        verify_ext(grad_in_claim.value, n_vocab_vars, sumcheck, transcript)?;
    if expected != a_final * b_final {
        return None;
    }
    let go_point: Vec<E> = j_point.iter().chain(r_i).copied().collect();
    let w_point: Vec<E> = j_point.iter().chain(r_k).copied().collect();
    Some((
        EvalClaim { point: go_point, value: a_final },
        EvalClaim { point: w_point, value: b_final },
    ))
}

#[allow(clippy::too_many_arguments)]
pub fn verify_backward_input_matmul_fused_ext(
    pcs: &LigeroPcs,
    n_s_vars: usize,
    n_vocab_vars: usize,
    n_model_vars: usize,
    fused_c: &LigeroCommitment,
    head_prefix: &[E],
    grad_in_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &crate::stark::mlp::ext::ChainedMatmulExtProof,
) -> Option<EvalClaim<E>> {
    use crate::sumcheck_ext::verify_ext;
    if grad_in_claim.point.len() != n_model_vars + n_s_vars {
        return None;
    }
    let (r_k, r_i) = grad_in_claim.point.split_at(n_model_vars);
    let (j_point, expected) = verify_ext(grad_in_claim.value, n_vocab_vars, &proof.sumcheck, transcript)?;
    if expected != proof.a_final * proof.b_final {
        return None;
    }
    let w_open_point: Vec<E> = j_point.iter().chain(r_k).chain(head_prefix).copied().collect();
    let n_vars = n_model_vars + n_vocab_vars + head_prefix.len();
    if !pcs.verify_ext(fused_c, &w_open_point, proof.b_final, &proof.b_proof, n_vars, transcript) {
        return None;
    }
    let go_point: Vec<E> = j_point.iter().chain(r_i).copied().collect();
    Some(EvalClaim { point: go_point, value: proof.a_final })
}

pub struct CeGradProofExt {
    /// The one-hot MLE at the incoming claim's point. Kept in the proof (rather
    /// than recomputed silently) so the equality below has a left-hand side to
    /// name in a rejection — but it is CHECKED against the verifier's own
    /// derivation from `token_ids`, never trusted.
    pub onehot_at: E,
    pub requant: SoftmaxRequantProofExt,
    pub wide_exp: WideExpMatrixProofExt,
}

#[allow(clippy::too_many_arguments)]
pub fn verify_ce_grad_ext(
    token_ids: &[usize],
    sum_exp_int: &[u128],
    sum_exp_field: &[B],
    softmax_frac: u32,
    tables: &WideExpTables<B>,
    n_s_vars: usize,
    n_vocab_vars: usize,
    grad_logits_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &CeGradProofExt,
) -> Option<EvalClaim<E>> {
    transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&proof.onehot_at));
    // ARITY FIRST — `public_onehot_eval` asserts on both of these, and a
    // verifier must REFUSE where a prover may panic (finding #13's shape).
    if token_ids.len() != (1usize << n_s_vars)
        || grad_logits_claim.point.len() != n_vocab_vars + n_s_vars
        || token_ids.iter().any(|&t| t >= (1usize << n_vocab_vars))
    {
        return None;
    }
    // DERIVE the target indicator from the PUBLIC token ids and bind it. This is
    // the whole of finding #1: the right-hand side is not a parameter.
    if public_onehot_eval(
        token_ids, n_s_vars, n_vocab_vars, &grad_logits_claim.point,
    ) != proof.onehot_at
    {
        return None;
    }
    let softmax_claim = EvalClaim { point: grad_logits_claim.point.clone(), value: grad_logits_claim.value + proof.onehot_at };
    // The vocab-row denominator ceiling, `2^n_vocab_vars · 2^out_frac_bits`,
    // derived from the shape. `sum_exp_int` is a PUBLIC PARAMETER here — the CE
    // head is the one softmax site whose denominator is handed rather than
    // derived — so this is the bound that refuses the `D = 2^61` forgery
    // documented below at the requant, independently of the tie that follows it.
    let max_d = crate::stark::wide_exp_ext::denominator_ceiling(
        1usize << n_vocab_vars,
        &tables.cfg,
    )?;
    let exp_claim = verify_softmax_requant_matrix_ext(
        sum_exp_int, sum_exp_field, max_d, softmax_frac, n_s_vars, n_vocab_vars, &softmax_claim, transcript, &proof.requant,
    )?;
    let (logits_claim, row_sums) =
        verify_wide_exp_matrix_ext(n_s_vars, n_vocab_vars, tables, &exp_claim, transcript, &proof.wide_exp)?;
    // BIND THE SOFTMAX NORMALIZER. `sum_exp_field` is a PUBLIC parameter and
    // `verify_softmax_requant_matrix_ext` reconstructs its numerator exactly for
    // ANY D > 0, so without tying D to the exp values the wide-exp argument just
    // bound, it is free. Executed attack: proving with D = 2^61 instead of the
    // true Σexp is ACCEPTED, the emitted logits claim is still the TRUE logits'
    // MLE (so the committed-unembedding chain below verifies happily), and the
    // proven grad_logits comes out as exactly −onehot — every softmax probability
    // forced to zero. `verify_ce_grad_ext` is on the whole-model SGD path, so
    // that is an arbitrary-gradient forgery for proven TRAINING.
    //
    // Same defect, same fix as `resident::attn::sound`'s attention softmax; this
    // one is the LM-head CE softmax and was missed when that was repaired.
    if row_sums.len() != (1usize << n_s_vars) || sum_exp_field.len() != (1usize << n_s_vars) {
        return None;
    }
    for i in 0..(1usize << n_s_vars) {
        if row_sums[i] != sum_exp_field[i] {
            return None;
        }
    }
    Some(logits_claim)
}

pub struct DsiluProofExt {
    pub hadamard: crate::hadamard::ChainedHadamardProofExt,
    pub lookup: crate::lookup::ChainedLookupProof,
}

/// SiLU derivative: `silu'(x) = σ(x) + x·σ(x)·(1−σ(x))`, σ the logistic sigmoid.
///
/// The DEFINITION `resident::mlp::sound::silu_prime_public_table` recomputes the
/// backward's public derivative table from — `archive:verifier-boundary` finding #3's
/// fix — so it is read by the auditor and crossed with that table.
/// `zkml_proto::stark::train::ext` re-exports it; there is still exactly one body.
pub fn silu_prime_ref(x: f64) -> f64 {
    // The sigmoid, with the same libm-free rearrangement `silu_ref` uses: the
    // exponential is always of a negative argument, so it can be
    // `crate::dyadic::exp_neg` and the verifier's table recomputation stops
    // depending on which libm it links.
    let t = crate::dyadic::exp_neg(x.abs());
    let s = if x >= 0.0 { 1.0 / (1.0 + t) } else { t / (t + 1.0) };
    s + x * s * (1.0 - s)
}

/// **`spec` IS MANDATORY** (`archive:verifier-boundary` finding #5, closed
/// 2026-08-04). This used to forward `table_deriv` to
/// [`crate::stark::attn::ext::verify_lookup_chained_ext`], the delegate marked
/// "UNSOUND FOR A PROVER-SUPPLIED TABLE", and rely on every caller to run
/// `check_table_spec` for itself. All eight did; the primitive did not, which
/// made the ninth caller a live forgery.
/// `tests::an_all_zero_silu_derivative_table_is_refused_by_the_primitive`
/// executes it in one call — `silu'(.) == 0` gives `grad_gate == 0`, hence
/// `grad_Wgate == 0`, and with the pre-fix body it VERIFIES (measured
/// 2026-08-04, that gate goes red the moment the spec is ignored).
///
/// It now takes the public pointwise spec itself and goes through
/// [`crate::stark::attn::ext::verify_lookup_chained_spec_ext`], which is the
/// identical body plus [`crate::stark::attn::ext::check_table_spec`] — and is
/// TRANSCRIPT-IDENTICAL, so no prover-side change was needed.
///
/// `spec` must be built from PUBLIC constants (the block's fracs), never from
/// anything read out of the proof; see
/// [`crate::stark::mlp::backward_ext::clean_silu_prime_spec`] and
/// [`crate::stark::mlp::backward_ext::faithful_silu_prime_spec`].
pub fn verify_dsilu_ext(
    n_vars: usize,
    table_deriv: &crate::lookup::Table<B>,
    spec: crate::stark::attn::ext::TableSpec<'_>,
    grad_gate_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &DsiluProofExt,
) -> Option<(EvalClaim<E>, EvalClaim<E>)> {
    let (grad_silu_claim, silu_prime_claim) =
        crate::hadamard::verify_chained_ext(grad_gate_claim, n_vars, transcript, &proof.hadamard).ok()?;
    let gate_claim = crate::stark::attn::ext::verify_lookup_chained_spec_ext(
        &silu_prime_claim, n_vars, table_deriv, spec, transcript, &proof.lookup,
    )?;
    Some((grad_silu_claim, gate_claim))
}

#[derive(Clone, Debug)]
pub struct DsoftmaxProofExt {
    pub dot: Vec<B>, // per-row ⟨p, grad_p⟩ (revealed, bound)
    pub t1: E,       // Term1(ρ) (revealed; Term2 = t1 − grad_z(ρ))
    pub term1_3: crate::sumcheck_ext::Sumcheck3ExtProof,
    pub p_final_1: E,
    pub gp_final_1: E,
    pub term2: crate::sumcheck_ext::SumcheckExtProof,
    pub p_final_2: E,
    pub dot3: crate::sumcheck_ext::Sumcheck3ExtProof,
    pub p_final_d: E,
    pub gp_final_d: E,
    /// CLAIM-PLUMBING FUSION: the p-claims (Term1, Term2, dot) and the
    /// grad_p-claims (Term1, dot) used to be two separate `batch_n`/`batch_two`
    /// walks. They are two instances of the same arity, so they now share ONE
    /// batched-instances walk — instance 0 = p (3 claims), instance 1 = grad_p
    /// (2 claims). Same claims, same reduction, half the walks; d-softmax runs
    /// once per q-head per layer, so this is the single highest-count site in
    /// the census.
    pub pgp_batch: BatchNMultiProofExt,
}

/// Verifier for `prove_dsoftmax_matrix_ext`. Returns (grad_p-claim, p-claim).
pub fn verify_dsoftmax_matrix_ext(
    n_row_vars: usize,
    n_col_vars: usize,
    grad_z_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &DsoftmaxProofExt,
) -> Option<(EvalClaim<E>, EvalClaim<E>)> {
    use crate::sumcheck_ext::{eval_ext_mle, verify3_ext, verify_ext};
    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col_vars);
    let n_vars = n_row_vars + n_col_vars;
    if grad_z_claim.point.len() != n_vars || proof.dot.len() != rows {
        return None;
    }
    transcript.absorb_field_elements(&proof.dot);
    let eq_rho = eq_ext(&grad_z_claim.point);
    transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&proof.t1));

    let (pt1, exp1) = verify3_ext(proof.t1, n_vars, &proof.term1_3, transcript)?;
    if exp1 != eval_ext_mle(&eq_rho, &pt1) * proof.p_final_1 * proof.gp_final_1 {
        return None;
    }
    let t2 = proof.t1 - grad_z_claim.value;
    let w2: Vec<E> = (0..rows * cols).map(|i| eq_rho[i] * lift(proof.dot[i / cols])).collect();
    let (pt2, exp2) = verify_ext(t2, n_vars, &proof.term2, transcript)?;
    if exp2 != eval_ext_mle(&w2, &pt2) * proof.p_final_2 {
        return None;
    }
    let tau: Vec<E> = (0..n_row_vars).map(|_| challenge_goldilocks2(transcript)).collect();
    let eq_tau = eq_ext(&tau);
    let claimed_dot: E = (0..rows).map(|r| eq_tau[r] * lift(proof.dot[r])).sum();
    let (ptd, expd) = verify3_ext(claimed_dot, n_vars, &proof.dot3, transcript)?;
    let a_dot: Vec<E> = (0..rows * cols).map(|i| eq_tau[i / cols]).collect();
    if expd != eval_ext_mle(&a_dot, &ptd) * proof.p_final_d * proof.gp_final_d {
        return None;
    }

    // Mirror the fused claim plumbing: instance 0 = p (3 claims), 1 = grad_p (2).
    let p_claims = [
        EvalClaim { point: pt1.clone(), value: proof.p_final_1 },
        EvalClaim { point: pt2, value: proof.p_final_2 },
        EvalClaim { point: ptd.clone(), value: proof.p_final_d },
    ];
    let gp_claims = [
        EvalClaim { point: pt1, value: proof.gp_final_1 },
        EvalClaim { point: ptd, value: proof.gp_final_d },
    ];
    let out = verify_batch_n_multi_ext(n_vars, &[&p_claims, &gp_claims], transcript, &proof.pgp_batch)?;
    Some((out[1].clone(), out[0].clone()))
}

pub struct DmulProofExt {
    pub had_a: crate::hadamard::ChainedHadamardProofExt, // grad_a = grad_h ⊙ b
    pub had_b: crate::hadamard::ChainedHadamardProofExt, // grad_b = grad_h ⊙ a
    pub gh_batch: BatchTwoProofExt,
}

/// Verifier for `prove_dmul_ext`. Returns (grad_h-claim, a-claim, b-claim).
pub fn verify_dmul_ext(
    n_vars: usize,
    grad_a_claim: &EvalClaim<E>,
    grad_b_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &DmulProofExt,
) -> Option<(EvalClaim<E>, EvalClaim<E>, EvalClaim<E>)> {
    let (gh_claim_1, b_claim) = crate::hadamard::verify_chained_ext(grad_a_claim, n_vars, transcript, &proof.had_a).ok()?;
    let (gh_claim_2, a_claim) = crate::hadamard::verify_chained_ext(grad_b_claim, n_vars, transcript, &proof.had_b).ok()?;
    let gh_claim = verify_batch_two_ext(
        n_vars, &gh_claim_1.point, gh_claim_1.value, &gh_claim_2.point, gh_claim_2.value, transcript, &proof.gh_batch,
    )?;
    Some((gh_claim, a_claim, b_claim))
}

pub struct TrainStepProofExt {
    pub sgd: SgdUpdateProofExt,
    pub backward: BackwardMatmulProofExt,
    pub ce: CeGradProofExt,
    pub forward: crate::stark::mlp::ext::ChainedMatmulExtProof,
    pub x_batch: BatchTwoProofExt,
    /// W-claim from the SGD split (opens committed W a 2nd time, at the SGD point).
    pub w_sgd_at: E,
}

pub struct TrainStepVerify<'a> {
    pub w_c: &'a LigeroCommitment,
    /// The PUBLIC per-row cross-entropy targets. The one-hot indicator is
    /// DERIVED from these (`public_onehot_eval`), never supplied — see
    /// `prove_ce_grad_ext`'s header and VERIFIER-BOUNDARY finding #1.
    pub token_ids: &'a [usize],
    pub sum_exp_int: &'a [u128],
    pub sum_exp_field: &'a [B],
    pub softmax_frac: u32,
    pub s_w: i32,
    pub lr: B,
    pub tables: &'a WideExpTables<B>,
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_vocab_vars: usize,
}

/// Verifier: returns (x-claim, W-claim-from-SGD) to open against committed x / W.
pub fn verify_linear_ce_sgd_step_ext(
    pcs: &LigeroPcs,
    p: &TrainStepVerify<'_>,
    wprime_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &TrainStepProofExt,
) -> Option<(EvalClaim<E>, EvalClaim<E>)> {
    let (ns, nm, nv) = (p.n_s_vars, p.n_model_vars, p.n_vocab_vars);
    let (w_sgd_claim, grad_w_claim) = verify_sgd_update_ext(p.lr, wprime_claim, transcript, &proof.sgd);
    let (x_claim_a, grad_logits_claim) =
        verify_backward_matmul_ext(nm, ns, nv, &grad_w_claim, transcript, &proof.backward)?;
    let logits_real_claim = verify_ce_grad_ext(
        p.token_ids, p.sum_exp_int, p.sum_exp_field, p.softmax_frac, p.tables, ns, nv, &grad_logits_claim, transcript,
        &proof.ce,
    )?;
    let logits_fp8_claim = unscale_ext(logits_real_claim, p.s_w);
    let x_claim_b = crate::stark::mlp::ext::verify_chained_matmul_ext(
        pcs, ns, nm, nv, p.w_c, &logits_fp8_claim, transcript, &proof.forward,
    )?;
    let x_claim = verify_batch_n_ext(ns + nm, &[x_claim_a, x_claim_b], transcript, &proof.x_batch)?;
    Some((x_claim, w_sgd_claim))
}

pub struct MasterTrainStepProofExt {
    pub sgd: SgdUpdateProofExt,
    pub backward: BackwardMatmulProofExt,
    pub ce: CeGradProofExt,
    pub forward: MatmulVirtualProofExt, // logits = x·W_fp8 (both virtual)
    pub cast: CastProof<B, Fp8>,        // W_fp8 = fp8(W_m)
    pub master_batch: BatchTwoProofExt,
    pub x_batch: BatchTwoProofExt,
}

pub struct MasterTrainStepVerify<'a> {
    pub master_frac: u32,
    /// The PUBLIC per-row cross-entropy targets. The one-hot indicator is
    /// DERIVED from these (`public_onehot_eval`), never supplied — see
    /// `prove_ce_grad_ext`'s header and VERIFIER-BOUNDARY finding #1.
    pub token_ids: &'a [usize],
    pub sum_exp_int: &'a [u128],
    pub sum_exp_field: &'a [B],
    pub softmax_frac: u32,
    pub s_w: i32,
    /// The ACTIVATION operand's own fp8-rescale exponent, when `x` is an fp8 CODE
    /// buffer rather than a real activation.
    ///
    /// This unit's forward is `logits_real = (x·W_fp8)·2^-s_w`. When the caller's
    /// `x` is a plain bf16 activation, `s_w` is the weight scale alone and the
    /// weight gradient `xᵀ·grad_logits` is already the true one — `s_a = 0`.
    ///
    /// But the model head passes `x = nf_op`, the fp8 CODE of the final norm, and
    /// sets `s_w = s_a_nf + s_unemb`. Then the forward multiplies the REAL
    /// activation `nf_op·2^-s_a_nf`, and the true gradient is
    /// `(nf_opᵀ·grad_logits)·2^-s_a_nf`. Leaving `s_a = 0` there makes
    /// `grad_W_unemb` exactly `2^s_a_nf` too large — the SIXTH instance of the
    /// operand-scale defect class (T12), and the one that hid longest because
    /// this unit reaches the backward matmul through a GENERIC primitive rather
    /// than through any site named like a weight gradient.
    pub s_a: i32,
    pub lr: B,
    pub tables: &'a WideExpTables<B>,
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_vocab_vars: usize,
}

/// Verifier: returns (x-claim, master-claim) to open against committed x / master.
pub fn verify_master_linear_ce_sgd_step_ext(
    p: &MasterTrainStepVerify<'_>,
    wmaster_prime_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &MasterTrainStepProofExt,
) -> Option<(EvalClaim<E>, EvalClaim<E>)> {
    let (ns, nm, nv) = (p.n_s_vars, p.n_model_vars, p.n_vocab_vars);
    let (master_c2, grad_w_claim) = verify_sgd_update_ext(p.lr, wmaster_prime_claim, transcript, &proof.sgd);
    let (x_a, grad_logits_claim) =
        verify_backward_matmul_ext(nm, ns, nv, &operand_unscaled_claim(&grad_w_claim, p.s_a), transcript, &proof.backward)?;
    let logits_real_claim = verify_ce_grad_ext(
        p.token_ids, p.sum_exp_int, p.sum_exp_field, p.softmax_frac, p.tables, ns, nv, &grad_logits_claim, transcript,
        &proof.ce,
    )?;
    let logits_fp8_claim = unscale_ext(logits_real_claim, p.s_w);
    let (x_b, w_fp8_claim) = verify_matmul_virtual_ext(ns, nm, nv, &logits_fp8_claim, transcript, &proof.forward)?;
    let master_c1 = verify_chained_ext::<Fp8>(&w_fp8_claim, nm + nv, p.master_frac, transcript, &proof.cast).ok()?;
    let master_anchor = verify_batch_two_ext(
        nm + nv, &master_c1.point, master_c1.value, &master_c2.point, master_c2.value, transcript, &proof.master_batch,
    )?;
    let x_claim = verify_batch_n_ext(ns + nm, &[x_a, x_b], transcript, &proof.x_batch)?;
    Some((x_claim, master_anchor))
}
