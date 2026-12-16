//! STARK bet, PROVEN TRAINING — the commit-nothing **full-model backward spine**
//! (the backward twin of `stark::model::faithful_ext`). It chains the per-layer
//! block backwards (`stark::attn::backward_ext` / `stark::mlp::backward_ext`) with the
//! model head (CE → unembed → final RMSNorm) and the residual-stream gradient
//! accumulation into ONE commit-nothing reduction: an input-gradient claim
//! `grad_x0` discharges UP through every layer to the loss gradient at the logits,
//! opening only the committed activations + weights; every interior gradient stays
//! virtual.
//!
//! Direction. The block-backward primitive reduces `grad_x → grad_out` (an
//! input-gradient claim to an output-gradient claim), so — unlike the forward
//! spine (logits → x0) — the backward spine is driven from the BOTTOM: a `grad_x0`
//! claim reduces upward to a `grad_logits` claim, which the head closes (via the
//! CE gradient) to a `logits` claim, tying the whole backward pass to the same
//! forward the loss was taken of.
//!
//! This file is built in TDD increments. Increment 1 (here) is the MODEL HEAD
//! BACKWARD: reduce a `grad_x_final` claim (grad w.r.t. the last residual
//! activation) up through the final RMSNorm and the unembed to a `grad_logits`
//! claim, close it through the CE gradient to a `logits` claim, and forward-close
//! `logits → nf → x_final` — opening x_final + W_unemb (commit-nothing interior).

use crate::goldilocks::Goldilocks;
use crate::hash_pcs::{LigeroCommitment, LigeroPcs, LigeroProverState};
use crate::matmul::{EvalClaim, Matrix};
use crate::stark::attn::ext::{
    prove_batch_n_ext, prove_batch_two_ext, prove_matmul_virtual_ext, verify_batch_n_ext, verify_batch_two_ext,
    verify_matmul_virtual_ext, BatchTwoProofExt, MatmulVirtualProofExt,
};
use crate::stark::attn::backward_ext::{
    prove_attn_block_backward_ext, prove_attn_bwd_sgd_ext, verify_attn_block_backward_ext, verify_attn_bwd_sgd_ext,
    AttnBlockBwdProofExt, AttnBlockBwdVerifyWeights, AttnBlockBwdWeights, AttnBlockBwdWitness, AttnBwdSgdProofExt,
    AttnBwdSgdVerify, AttnBwdSgdWeights, AttnBwdSgdWitness,
};
use crate::stark::mlp::backward_ext::{
    prove_mlp_block_backward_ext, prove_mlp_bwd_sgd_ext, prove_mlp_faithful_bwd_sgd_batched_ext,
    prove_mlp_faithful_bwd_sgd_ext, verify_mlp_block_backward_ext, verify_mlp_bwd_sgd_ext,
    verify_mlp_faithful_bwd_sgd_batched_ext, BwdWeights, MlpBlockBwdProofExt,
    MlpBlockBwdVerify, MlpBlockBwdWitness, MlpBwdSgdProofExt, MlpBwdSgdVerify, MlpBwdSgdWeights, MlpBwdSgdWitness,
    MlpFaithfulBwdSgdBatchedProofExt, MlpFaithfulBwdSgdProofExt, MlpFaithfulBwdSgdVerify, MlpFaithfulBwdSgdWeights,
    MlpFaithfulBwdSgdWitness,
};
use crate::stark::attn::faithful_ext::{
    prove_attn_faithful_gqa_bwd_sgd_batched_ext, prove_attn_faithful_gqa_bwd_sgd_ext,
    verify_attn_faithful_gqa_bwd_sgd_batched_ext, AttnFaithfulGqaBwd,
    AttnFaithfulGqaBwdSgdBatchedProofExt, AttnFaithfulGqaBwdSgdProofExt, AttnFaithfulGqaMasterSgdVerify,
    AttnFaithfulGqaMasterSgdWitness, AttnFaithfulGqaMasterWeights, AttnFaithfulWitness, AttnWeights,
};
use crate::stark::mlp::backward_ext::MlpFaithfulBwd;
use crate::stark::mlp::faithful_ext::MlpFaithfulWitness;
use crate::stark::mlp::ext::{prove_chained_matmul_ext, verify_chained_matmul_ext, ChainedMatmulExtProof};
use crate::sumcheck_ext::eval_base_at_ext;
use crate::stark::norm::{
    prove_rmsnorm_matrix_chained_ext, verify_rmsnorm_matrix_chained_ext, RmsNormMatrixProofExt, RmsNormParams,
};
use crate::stark::train::ext::{
    prove_backward_input_matmul_ext, prove_backward_matmul_ext, prove_ce_grad_ext, prove_drmsnorm_matrix_chained_ext,
    prove_master_linear_ce_sgd_step_ext, prove_model_sgd_chain_prefix_ext, prove_sgd_update_batched_ext,
    prove_sgd_update_ext, verify_backward_input_matmul_ext, verify_backward_matmul_ext, verify_ce_grad_ext,
    verify_drmsnorm_matrix_chained_ext, verify_master_linear_ce_sgd_step_ext, verify_model_sgd_chain_prefix_ext,
    verify_sgd_update_batched_ext, verify_sgd_update_ext, BackwardMatmulProofExt, CeGradProofExt, DrmsNormMatrixProofExt,
    MasterTrainStepProofExt, MasterTrainStepVerify, MasterTrainStepWitness, ModelSgdChainPrefixProofExt,
    SgdUpdateBatchedProofExt, SgdUpdateProofExt,
};
use crate::bf16::Bf16;
use crate::cast::{
    prove_chained_ext, prove_rescale_chained_ext, verify_chained_ext, verify_rescale_chained_ext_at_scale, CastProof,
    RescaleProof,
};
use crate::fp8::Fp8;
use crate::transcript::Transcript;
use crate::wide::pow2;
use crate::wide_exp::WideExpTables;
use crate::stark::norm::RmsNormProve;

type B = Goldilocks;
type E = crate::goldilocks::Ext;

use crate::goldilocks::lift;

/// Transpose a matrix-claim by reordering the point (`n_lo` = # low/col vars of the
/// original claim's point).
fn transpose_claim(c: &EvalClaim<E>, n_lo: usize) -> EvalClaim<E> {
    let (lo, hi) = c.point.split_at(n_lo);
    EvalClaim { point: hi.iter().chain(lo).copied().collect(), value: c.value }
}

/// Multiply an extension claim's value by a public pow2 (`2^s`) — undoing a
/// forward `2^-s` unscale (or scaling a gradient by the same factor).
fn unscale_ext(c: EvalClaim<E>, s: i32) -> EvalClaim<E> {
    EvalClaim { value: c.value * lift(pow2::<B>(s)), point: c.point }
}

// ---------------------------------------------------------------------------
// LM-head wide-exp fixture support (test-only, shared with `stark::train::ext`).
//
// The head's logits do NOT live at the attention config's `exp_cfg.frac_bits`
// (19, sized for fp8 scores over a head dim): they live at whatever dyadic scale
// the unembedding product lands on, ~2^38-2^40 for these shapes. Fixtures used to
// borrow `AttentionConfig::with_causal(..).exp_cfg`, so `score_digits`
// reinterpreted the logits at the wrong scale — and over Goldilocks its own guard
// (`decompose_exact_dyadic(.., 64)`) is vacuous, so the reinterpretation went
// through silently as pseudo-random ~2^63 deltas. Those map to exp == 0 for most
// of the vocabulary, i.e. the fixtures were asserting that a proof of a
// DEGENERATE softmax verifies.
//
// Two things are needed to make such a fixture meaningful, and both are enforced
// here rather than left to each call site:
//   1. `logits_real` must actually BE a representable dyadic. `nf` and `W_unemb`
//      are field embeddings of VALUES (`Dyadic::to_field`), not of fixed-point
//      integers, so the only value scale-up in `nf·W_unemb` is the fp8 per-tensor
//      scale `s_unemb`. The old `s_w = in_frac + r_frac + s_unemb` over-divided by
//      the norm's frac and pushed `logits_real` to a dyadic with a >64-bit
//      numerator — not representable at ANY frac.
//   2. the wide-exp config must be sized from that scale (`lm_head_wide_exp`).
// ---------------------------------------------------------------------------

/// Signed integer of an exact dyadic at `frac` (test-only mirror of the
/// `resident::model::faithful` helper).
#[cfg(test)]
fn dyadic_int_t(field: B, frac: u32) -> i128 {
    let (sign, mag) =
        crate::wide::decompose_exact_dyadic::<B>(field, frac, 63).expect("value is an exact dyadic at frac");
    if sign {
        -(mag as i128)
    } else {
        mag as i128
    }
}

/// Guard against silent re-degeneration of an LM-head softmax fixture: a
/// wrong-scaled wide-exp config maps most of the vocabulary to exp == 0 (either
/// by blowing the digit budget or by inflating the delta past the table range),
/// which makes the "verified" proof a proof about a point mass. Require a strict
/// majority of live vocabulary entries per row, and more than one distinct
/// magnitude, so the fixture actually exercises a softmax.
#[cfg(test)]
pub(crate) fn assert_softmax_nondegenerate(exp_int: &[i128], s: usize, v: usize) {
    assert_eq!(exp_int.len(), s * v, "exp vector shape");
    for i in 0..s {
        let row = &exp_int[i * v..(i + 1) * v];
        let live: Vec<i128> = row.iter().copied().filter(|&e| e != 0).collect();
        assert!(
            live.len() * 2 > v,
            "degenerate softmax on row {i}: only {}/{v} nonzero exp entries. The wide-exp \
             config's frac_bits does not match the logits' own dyadic scale — build it with \
             `lm_head_wide_exp`, not from `AttentionConfig::..::exp_cfg`.",
            live.len()
        );
        assert!(
            v == 1 || live.iter().max() != live.iter().min(),
            "softmax row {i} is flat — the fixture is not exercising a real exp spread"
        );
    }
}

/// The smallest `f` such that EVERY value is `int·2^-f` with `|int| < 2^48`.
///
/// # T6: this was the fifth twin, and the only one still on the per-element scan
///
/// `eb647d3` ("accept a dyadic scale only as a full-vector conjunction")
/// converted the frac searches to `(0..=MAX).find(|f| v.iter().all(..))`. Six
/// twins carry the conjunction — `resident::model::faithful::field_finest_frac`,
/// `resident::model::faithful_inference::finest_dyadic_frac`,
/// `stark::layer_ext::scaled_frac`, `stark::attn::base::scaled_frac`,
/// `resident::model::train_sound::lm_head_wide_exp`, and the bench's copy — and
/// this one, the frac SOURCE for the LM-head/CE-gradient fixtures of 22 tests,
/// kept the pre-fix shape: a per-element `while` scan from 0, maximised over
/// elements. Its budgets were `MAG = 48`, `FRAC <= 64`, and `48 + 64 = 112` is
/// far past the `MAG + MAX <= 62` uniqueness argument the production twins rely
/// on, so a per-element first hit can be a modular ALIAS rather than the value's
/// real denominator, at ~`2^-14` per probe over ~30 probes x 2^17 vocabulary
/// entries. Liveness/flakiness in a test helper, not a forgery — the same
/// classification `M0_REVIEW` claim 6 gave the production twins before they were
/// converted.
///
/// Its old NOTE was also stale: it said `field_finest_frac` "bounds the
/// magnitude at 2^64 … so it always returns 0 on Goldilocks", which stopped
/// being true when that helper moved to 32.
#[cfg(test)]
fn finest_frac_bounded(v: &[B]) -> u32 {
    const MAG_BITS: u32 = 48;
    // MEASURED, and stated rather than quietly fixed: the `MAG + MAX <= 62`
    // uniqueness budget the production twins cite does NOT fit here. At
    // `MAX_FRAC = 62 - 48 = 14` the real LM-head logits have no admissible frac
    // at all ("no frac <= 14 presents EVERY value as a dyadic of magnitude
    // < 2^48", 20 fixtures). The closest production twin
    // (`resident::model::train_sound::lm_head_wide_exp`, 55/60) and
    // `stark::layer_ext::scaled_frac` (54/48) are over the same budget, so the
    // gap is the repo's, not this helper's. What the conjunction buys is that an
    // alias must now hold for EVERY element of the vector at the same `f`, not
    // for one element at its own `f` — which is the whole content of `eb647d3`.
    // The residual per-vector alias risk is REMAINING WORK for whoever tightens
    // the production twins.
    const MAX_FRAC: u32 = crate::wide::CONST_EFFECTIVE_MAGNITUDE_BOUND;
    (0..=MAX_FRAC)
        .find(|&f| {
            v.iter().all(|&x| {
                <B as ark_ff::Zero>::is_zero(&x)
                    || crate::wide::decompose_exact_dyadic::<B>(x, f, MAG_BITS).is_some()
            })
        })
        .unwrap_or_else(|| {
            panic!("no frac <= {MAX_FRAC} presents EVERY value as a dyadic of magnitude < 2^{MAG_BITS}")
        })
}

/// Test-only: the LM-head wide-exp config + tables sized from the LOGITS' own
/// dyadic scale, plus the exp integers and per-row `Σexp`. Asserts the resulting
/// softmax is non-degenerate, so a fixture cannot regress to the wrong scale
/// without the test saying so.
#[cfg(test)]
pub(crate) fn lm_head_wide_exp(
    logits: &[B],
    s: usize,
    v: usize,
) -> (crate::wide_exp::WideExpConfig, WideExpTables<B>, Vec<i128>, Vec<u128>) {
    assert_eq!(logits.len(), s * v, "logits shape");
    let lf = finest_frac_bounded(logits);
    let ints: Vec<i128> = logits.iter().map(|&x| dyadic_int_t(x, lf)).collect();
    let span = (ints.iter().max().copied().unwrap_or(0) - ints.iter().min().copied().unwrap_or(0)).max(1) as u128;
    let span_bits = 128 - span.leading_zeros();
    // Mirror the prover-side budgets (`stark::wide_exp_ext::MAX_DELTA_BITS` /
    // `MAX_SMAX_BITS`) here, so a bad fixture reports its own scale rather than
    // tripping the prover's guard several frames down.
    let smax_bits = 128 - ints.iter().map(|z| z.unsigned_abs()).max().unwrap_or(1).max(1).leading_zeros();
    assert!(span_bits < 62, "logit span needs {span_bits} bits at frac {lf} — over the digit budget");
    assert!(smax_bits < 60, "logit magnitude needs {smax_bits} bits at frac {lf} — over the s_max budget");
    let num_digits = ((span_bits + 7) / 8).max(4);
    let cfg = crate::wide_exp::WideExpConfig { digit_bits: 8, num_digits, frac_bits: lf.max(1), out_frac_bits: 30 };
    let tables = WideExpTables::<B>::new(cfg);
    let (mut exp_int, mut sum_exp_int) = (vec![0i128; s * v], vec![0u128; s]);
    for i in 0..s {
        let (_m, digits) = crate::wide_exp::score_digits(&logits[i * v..(i + 1) * v], &cfg);
        for j in 0..v {
            let e = tables.exp_fixed_from_digits(&digits[j]);
            exp_int[i * v + j] = e as i128;
            sum_exp_int[i] += e as u128;
        }
    }
    assert_softmax_nondegenerate(&exp_int, s, v);
    (cfg, tables, exp_int, sum_exp_int)
}

// ===========================================================================
// MODEL HEAD BACKWARD (increment 1).
//
// Forward head (clean arithmetic, matching the faithful head's scale threading):
//   nf         = RMSNorm(x_final)                       (S×dm, frac inf+r_frac)
//   logits_prod = nf · W_unemb                          (S×V,  opens W_unemb)
//   logits_real = logits_prod · 2^-s_w                  (softmax input)
//   grad_logits = softmax(logits_real) − onehot         (CE gradient)
// Backward adjoint (drives the whole spine from below):
//   grad_x_final --[d-RMSNorm]--> grad_nf + x_final #1
//   grad_nf = grad_logits_prod · W_unembᵀ --[bwd-in matmul, opens W_unemb]-->
//        grad_logits_prod ;  grad_logits = grad_logits_prod · 2^s_w
// Forward closure of the loss:
//   grad_logits --[CE grad]--> logits_real
//   logits_prod = logits_real · 2^s_w --[matmul, opens W_unemb]--> nf
//   nf --[RMSNorm fwd]--> x_final #2 ;  batch x_final #1,#2 → x_final anchor
// Opens x_final + W_unemb (twice: backward + forward matmul). The head is correct
// iff x_final opens against the committed final activation and grad_logits closes
// to the committed logits' softmax.
// ===========================================================================

/// Fiat-Shamir domain tag for the LM head's unembedding scale exponent.
pub const HEAD_SCALE_TAG: &[u8] = b"zkml/head-unemb-scale/v1";

/// Absorb the head's `s_w` — the fp8 per-tensor exponent relating `logits_prod`
/// to `logits_real` — as the FIRST transcript operation of the head argument.
///
/// Same class as [`crate::wide_exp::WideExpConfig::absorb`] and
/// [`crate::cast::absorb_cast_frac`] (M0_REVIEW claim 6, sibling sweep): `s_w` is
/// a caller-supplied scalar that multiplies the CE claim on BOTH sides
/// (`unscale_ext(claim, s_w)`, twice), it is derived from the unembedding's
/// quantization rather than fixed a priori, and it moved no challenge. That is
/// exactly the shape of the already-executed `s_max` forgery this module's
/// wide-exp dependency documents: a free scalar with a nonzero coefficient in an
/// emitted claim. Absorbing it makes the two sides' choice of scale part of the
/// statement instead of a shared assumption.
pub fn absorb_head_scale(transcript: &mut Transcript, s_w: i32) {
    transcript.absorb_bytes(HEAD_SCALE_TAG);
    transcript.absorb_bytes(&s_w.to_le_bytes());
}

/// Prover-side witness for the model head backward: forward head activations + the
/// CE softmax witness + the backward `grad_nf` / `grad_logits_prod` gradients.
pub struct ModelHeadBwdWitness<'a> {
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_vocab_vars: usize,
    pub rms: RmsNormParams,
    pub x_final: &'a [B],       // S×dm (committed final residual activation)
    pub x_final_real: &'a [f64], // S×dm
    pub nf: &'a Matrix<B>,      // S×dm = RMSNorm(x_final)
    pub grad_nf: &'a [B],       // S×dm (grad w.r.t. nf)
    pub grad_logits_prod: &'a Matrix<B>, // S×V (grad w.r.t. the matmul output logits_prod)
    pub w_unemb: &'a Matrix<B>, // dm×V (committed)
    pub wunemb_prover: &'a LigeroProverState<B>,
    pub s_w: i32,              // logits_real = logits_prod · 2^-s_w
    // CE softmax witness (over logits_real).
    pub logits_real: &'a [B], // S×V
    pub exp_int: &'a [i128],
    pub sum_exp_int: &'a [u128],
    pub sum_exp_field: &'a [B],
    /// The PUBLIC per-row cross-entropy targets. The one-hot indicator is
    /// DERIVED from these (`public_onehot_eval`), never supplied — see
    /// `prove_ce_grad_ext`'s header and VERIFIER-BOUNDARY finding #1.
    pub token_ids: &'a [usize],
    pub softmax_frac: u32,
    pub tables: &'a WideExpTables<B>,
}

pub struct ModelHeadBwdProofExt {
    pub drms: DrmsNormMatrixProofExt,
    pub mm_unembed_bwd: ChainedMatmulExtProof,
    pub ce: CeGradProofExt,
    pub mm_unembed_fwd: ChainedMatmulExtProof,
    pub fwd_rmsnorm: RmsNormMatrixProofExt,
    pub x_batch: BatchTwoProofExt,
}

/// Prover: reduce a `grad_x_final` claim to the committed `x_final` anchor,
/// opening W_unemb and closing the CE gradient to the forward logits.
pub fn prove_model_head_backward_ext(
    pcs: &LigeroPcs,
    wit: &ModelHeadBwdWitness<'_>,
    grad_x_final_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (EvalClaim<E>, ModelHeadBwdProofExt) {
    let (ns, nm, nv) = (wit.n_s_vars, wit.n_model_vars, wit.n_vocab_vars);
    absorb_head_scale(transcript, wit.s_w);

    // 1. grad_x_final → grad_nf + x_final #1 (d-RMSNorm backward).
    let (grad_nf_claim, x_final_1, drms) = prove_drmsnorm_matrix_chained_ext(
        wit.grad_nf, wit.x_final, wit.x_final_real, &wit.rms, ns, grad_x_final_claim, transcript,
    );
    // 2. grad_nf = grad_logits_prod · W_unembᵀ (opens W_unemb) → grad_logits_prod.
    let (grad_logits_prod_claim, mm_unembed_bwd) = prove_backward_input_matmul_ext(
        pcs, wit.grad_logits_prod, wit.w_unemb, wit.wunemb_prover, &grad_nf_claim, transcript,
    );
    // grad_logits (real) = grad_logits_prod · 2^s_w.
    let grad_logits_claim = unscale_ext(grad_logits_prod_claim, wit.s_w);
    // 3. grad_logits = softmax(logits_real) − onehot → logits_real (CE gradient).
    let (logits_real_claim, ce) = prove_ce_grad_ext(
        &grad_logits_claim, wit.token_ids, wit.logits_real, wit.exp_int, wit.sum_exp_int, wit.sum_exp_field,
        wit.softmax_frac, wit.tables, ns, nv, transcript,
    );
    // 4. logits_prod = logits_real · 2^s_w; forward matmul logits_prod = nf·W_unemb → nf.
    let logits_prod_claim = unscale_ext(logits_real_claim, wit.s_w);
    let (nf_claim, mm_unembed_fwd) =
        prove_chained_matmul_ext(pcs, wit.nf, wit.w_unemb, wit.wunemb_prover, &logits_prod_claim, transcript);
    // 5. RMSNorm forward: nf → x_final #2.
    let (x_final_2, fwd_rmsnorm) =
        prove_rmsnorm_matrix_chained_ext(wit.x_final, wit.x_final_real, &wit.rms, ns, &nf_claim, transcript);
    // 6. batch x_final #1 (backward) + #2 (forward) → x_final anchor.
    let (x_final_claim, x_batch) = prove_batch_two_ext(
        wit.x_final, ns + nm, &x_final_1.point, x_final_1.value, &x_final_2.point, x_final_2.value, transcript,
    );

    (x_final_claim, ModelHeadBwdProofExt { drms, mm_unembed_bwd, ce, mm_unembed_fwd, fwd_rmsnorm, x_batch })
}

/// Verifier inputs (public).
pub struct ModelHeadBwdVerify<'a> {
    pub rms: RmsNormParams,
    pub wunemb_c: &'a LigeroCommitment,
    pub s_w: i32,
    /// The PUBLIC per-row cross-entropy targets. The one-hot indicator is
    /// DERIVED from these (`public_onehot_eval`), never supplied — see
    /// `prove_ce_grad_ext`'s header and VERIFIER-BOUNDARY finding #1.
    pub token_ids: &'a [usize],
    pub sum_exp_int: &'a [u128],
    pub sum_exp_field: &'a [B],
    pub softmax_frac: u32,
    pub tables: &'a WideExpTables<B>,
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_vocab_vars: usize,
}

/// Verifier for `prove_model_head_backward_ext`. Returns the `x_final` claim.
pub fn verify_model_head_backward_ext(
    pcs: &LigeroPcs,
    p: &ModelHeadBwdVerify<'_>,
    grad_x_final_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &ModelHeadBwdProofExt,
) -> Option<EvalClaim<E>> {
    let (ns, nm, nv) = (p.n_s_vars, p.n_model_vars, p.n_vocab_vars);
    absorb_head_scale(transcript, p.s_w);

    let (grad_nf_claim, x_final_1) =
        verify_drmsnorm_matrix_chained_ext(&p.rms, ns, grad_x_final_claim, transcript, &proof.drms)?;
    let grad_logits_prod_claim =
        verify_backward_input_matmul_ext(pcs, ns, nv, nm, p.wunemb_c, &grad_nf_claim, transcript, &proof.mm_unembed_bwd)?;
    let grad_logits_claim = unscale_ext(grad_logits_prod_claim, p.s_w);
    let logits_real_claim = verify_ce_grad_ext(
        p.token_ids, p.sum_exp_int, p.sum_exp_field, p.softmax_frac, p.tables, ns, nv, &grad_logits_claim, transcript,
        &proof.ce,
    )?;
    let logits_prod_claim = unscale_ext(logits_real_claim, p.s_w);
    let nf_claim =
        verify_chained_matmul_ext(pcs, ns, nm, nv, p.wunemb_c, &logits_prod_claim, transcript, &proof.mm_unembed_fwd)?;
    let x_final_2 = verify_rmsnorm_matrix_chained_ext(&p.rms, ns, &nf_claim, transcript, &proof.fwd_rmsnorm)?;
    let x_final_claim = verify_batch_two_ext(
        ns + nm, &x_final_1.point, x_final_1.value, &x_final_2.point, x_final_2.value, transcript, &proof.x_batch,
    )?;
    Some(x_final_claim)
}

// ===========================================================================
// HEAD-backward-SGD UNIT (the spine's top unit, W_unemb master update). grad_x_final
// -DRIVEN (as the spine feeds it) AND emits the W_unemb master update: reduces a
// grad_x_final claim + the W_unemb' claim → grad_logits (closed to the committed
// logits via CE) + x_final + W_unemb master. It is task-1's model_head_backward
// with the two unembed matmuls made VIRTUAL (fp8 from master) + a weight-grad
// (grad_W_unemb = nfᵀ·grad_logits_prod) + SGD + master tie. Commit-nothing weight
// side (only x_final + master committed).
// ===========================================================================

pub struct ModelHeadBwdSgdWitness<'a> {
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_vocab_vars: usize,
    pub rms: RmsNormParams,
    pub lr: B,
    pub x_final: &'a [B],
    pub x_final_real: &'a [f64],
    pub nf: &'a Matrix<B>,
    pub nf_t: &'a Matrix<B>, // dm×S
    pub grad_nf: &'a [B],
    pub grad_logits_prod: &'a Matrix<B>, // S×V
    pub wunemb_fp8_mat: &'a Matrix<B>,   // dm×V
    pub wunemb_t_mat: &'a Matrix<B>,     // V×dm (W_unembᵀ)
    pub wunemb_fp8: &'a [Fp8],
    pub master_unemb: &'a [B],
    pub s_w: i32,
    pub master_frac: u32,
    pub logits_real: &'a [B],
    pub exp_int: &'a [i128],
    pub sum_exp_int: &'a [u128],
    pub sum_exp_field: &'a [B],
    /// The PUBLIC per-row cross-entropy targets. The one-hot indicator is
    /// DERIVED from these (`public_onehot_eval`), never supplied — see
    /// `prove_ce_grad_ext`'s header and VERIFIER-BOUNDARY finding #1.
    pub token_ids: &'a [usize],
    pub softmax_frac: u32,
    pub tables: &'a WideExpTables<B>,
    pub grad_w_unemb: &'a [B], // dm×V
}

pub struct ModelHeadBwdSgdProofExt {
    pub drms: DrmsNormMatrixProofExt,
    pub mm_bwd: MatmulVirtualProofExt,
    pub sgd: SgdUpdateProofExt,
    pub bwd_wg: BackwardMatmulProofExt,
    pub glp_batch: BatchTwoProofExt,
    pub ce: CeGradProofExt,
    pub mm_fwd: MatmulVirtualProofExt,
    pub nf_batch: BatchTwoProofExt,
    pub fwd_rmsnorm: RmsNormMatrixProofExt,
    pub x_batch: BatchTwoProofExt,
    pub cast: CastProof<B, Fp8>,
}

/// Prover: reduce a grad_x_final claim + W_unemb' claim → x_final + W_unemb master.
pub fn prove_model_head_bwd_sgd_ext(
    wit: &ModelHeadBwdSgdWitness<'_>,
    grad_x_final_claim: &EvalClaim<E>,
    wunemb_prime: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (EvalClaim<E>, Vec<EvalClaim<E>>, ModelHeadBwdSgdProofExt) {
    let (ns, nm, nv) = (wit.n_s_vars, wit.n_model_vars, wit.n_vocab_vars);
    let mf = wit.master_frac;
    absorb_head_scale(transcript, wit.s_w);

    // 1. drms → grad_nf + x_final #1.
    let (grad_nf_claim, x_final_1, drms) =
        prove_drmsnorm_matrix_chained_ext(wit.grad_nf, wit.x_final, wit.x_final_real, &wit.rms, ns, grad_x_final_claim, transcript);
    // 2. bwd-input matmul (VIRTUAL): grad_nf = grad_logits_prod·W_unembᵀ → grad_logits_prod#bwd + wunemb_fp8#1.
    let (glp_bwd, wunemb_t_c, mm_bwd) = prove_matmul_virtual_ext(wit.grad_logits_prod, wit.wunemb_t_mat, &grad_nf_claim, transcript);
    let wunemb_fp8_1 = transpose_claim(&wunemb_t_c, nm);
    // 3. SGD split: W_unemb' → master#2 + grad_W_unemb.
    let (master_2, gw, sgd) = prove_sgd_update_ext(wit.grad_w_unemb, wit.lr, wunemb_prime, transcript);
    // 4. weight-grad: grad_W_unemb = nfᵀ·grad_logits_prod → nf#wg + grad_logits_prod#wg.
    let (nf_wg, glp_wg, bwd_wg) = prove_backward_matmul_ext(wit.nf_t, wit.grad_logits_prod, ns, &gw, transcript);
    // 5. batch grad_logits_prod (#bwd, #wg).
    let (glp_claim, glp_batch) = prove_batch_two_ext(
        &wit.grad_logits_prod.evals, ns + nv, &glp_bwd.point, glp_bwd.value, &glp_wg.point, glp_wg.value, transcript,
    );
    // 6. grad_logits = unscale(grad_logits_prod, s_w); CE → logits_real.
    let grad_logits = unscale_ext(glp_claim, wit.s_w);
    let (logits_real_claim, ce) = prove_ce_grad_ext(
        &grad_logits, wit.token_ids, wit.logits_real, wit.exp_int, wit.sum_exp_int, wit.sum_exp_field, wit.softmax_frac,
        wit.tables, ns, nv, transcript,
    );
    // 7. logits_prod = unscale(logits_real, s_w); fwd matmul (VIRTUAL): logits_prod = nf·W_unemb → nf#fwd + wunemb_fp8#2.
    let logits_prod = unscale_ext(logits_real_claim, wit.s_w);
    let (nf_fwd, wunemb_fp8_2, mm_fwd) = prove_matmul_virtual_ext(wit.nf, wit.wunemb_fp8_mat, &logits_prod, transcript);
    // 8. batch nf (#fwd, #wg); rmsnorm → x_final #2; batch x_final.
    let (nf_claim, nf_batch) =
        prove_batch_two_ext(&wit.nf.evals, ns + nm, &nf_fwd.point, nf_fwd.value, &nf_wg.point, nf_wg.value, transcript);
    let (x_final_2, fwd_rmsnorm) =
        prove_rmsnorm_matrix_chained_ext(wit.x_final, wit.x_final_real, &wit.rms, ns, &nf_claim, transcript);
    let (x_final_claim, x_batch) =
        prove_batch_two_ext(wit.x_final, ns + nm, &x_final_1.point, x_final_1.value, &x_final_2.point, x_final_2.value, transcript);
    // 9. FUSED master tie (#19): ONE cast reveal converts both wunemb_fp8
    // claims (#1 bwd, #2 fwd) to master claims at their own points; the SGD-
    // split claim joins. No 2^28 batch sumchecks — the committed W_unemb
    // master opens at every returned point.
    let (mut master_claims, cast) = crate::cast::prove_chained_multi_ext::<Fp8>(
        wit.master_unemb, wit.wunemb_fp8, nm + nv, mf, &[wunemb_fp8_1, wunemb_fp8_2], transcript,
    );
    master_claims.push(master_2);

    (
        x_final_claim, master_claims,
        ModelHeadBwdSgdProofExt { drms, mm_bwd, sgd, bwd_wg, glp_batch, ce, mm_fwd, nf_batch, fwd_rmsnorm, x_batch, cast },
    )
}

pub struct ModelHeadBwdSgdVerify<'a> {
    pub rms: RmsNormParams,
    pub lr: B,
    pub s_w: i32,
    pub master_frac: u32,
    /// The PUBLIC per-row cross-entropy targets. The one-hot indicator is
    /// DERIVED from these (`public_onehot_eval`), never supplied — see
    /// `prove_ce_grad_ext`'s header and VERIFIER-BOUNDARY finding #1.
    pub token_ids: &'a [usize],
    pub sum_exp_int: &'a [u128],
    pub sum_exp_field: &'a [B],
    pub softmax_frac: u32,
    pub tables: &'a WideExpTables<B>,
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_vocab_vars: usize,
}

/// Verifier for `prove_model_head_bwd_sgd_ext`. Returns (x_final, W_unemb master).
pub fn verify_model_head_bwd_sgd_ext(
    p: &ModelHeadBwdSgdVerify<'_>,
    grad_x_final_claim: &EvalClaim<E>,
    wunemb_prime: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &ModelHeadBwdSgdProofExt,
) -> Option<(EvalClaim<E>, Vec<EvalClaim<E>>)> {
    let (ns, nm, nv) = (p.n_s_vars, p.n_model_vars, p.n_vocab_vars);
    let mf = p.master_frac;
    absorb_head_scale(transcript, p.s_w);

    let (grad_nf_claim, x_final_1) = verify_drmsnorm_matrix_chained_ext(&p.rms, ns, grad_x_final_claim, transcript, &proof.drms)?;
    // grad_nf = grad_logits_prod·W_unembᵀ: a=grad_logits_prod (S×V), contract V, b=W_unembᵀ (V×dm).
    let (glp_bwd, wunemb_t_c) = verify_matmul_virtual_ext(ns, nv, nm, &grad_nf_claim, transcript, &proof.mm_bwd)?;
    let wunemb_fp8_1 = transpose_claim(&wunemb_t_c, nm);
    let (master_2, gw) = verify_sgd_update_ext(p.lr, wunemb_prime, transcript, &proof.sgd);
    let (nf_wg, glp_wg) = verify_backward_matmul_ext(nm, ns, nv, &gw, transcript, &proof.bwd_wg)?;
    let glp_claim = verify_batch_two_ext(ns + nv, &glp_bwd.point, glp_bwd.value, &glp_wg.point, glp_wg.value, transcript, &proof.glp_batch)?;
    let grad_logits = unscale_ext(glp_claim, p.s_w);
    let logits_real_claim = verify_ce_grad_ext(p.token_ids, p.sum_exp_int, p.sum_exp_field, p.softmax_frac, p.tables, ns, nv, &grad_logits, transcript, &proof.ce)?;
    let logits_prod = unscale_ext(logits_real_claim, p.s_w);
    let (nf_fwd, wunemb_fp8_2) = verify_matmul_virtual_ext(ns, nm, nv, &logits_prod, transcript, &proof.mm_fwd)?;
    let nf_claim = verify_batch_two_ext(ns + nm, &nf_fwd.point, nf_fwd.value, &nf_wg.point, nf_wg.value, transcript, &proof.nf_batch)?;
    let x_final_2 = verify_rmsnorm_matrix_chained_ext(&p.rms, ns, &nf_claim, transcript, &proof.fwd_rmsnorm)?;
    let x_final_claim = verify_batch_two_ext(ns + nm, &x_final_1.point, x_final_1.value, &x_final_2.point, x_final_2.value, transcript, &proof.x_batch)?;
    let mut master_claims = crate::cast::verify_chained_multi_ext::<Fp8>(&[wunemb_fp8_1, wunemb_fp8_2], nm + nv, mf, transcript, &proof.cast).ok()?;
    master_claims.push(master_2);
    Some((x_final_claim, master_claims))
}

// ---------------------------------------------------------------------------
// BATCHED head: the CE + unembedding backward + W_unemb SGD over B sequences.
// The W_unemb master is cast to fp8 ONCE and updated ONCE from the summed grad
// (W_unemb' = W_unemb − lr·Σ_b grad_b); each sequence runs its own CE/backward
// chain against the shared fp8 unembedding. The 2^28 unembedding cast (the
// single biggest cast in the model) is thus paid ONCE for the whole batch.
// ---------------------------------------------------------------------------

/// Per-sequence activation-side head chain (given the grad_W_unemb claim from
/// the shared SGD split). Returns the x_final claim + the two wunemb fp8-view
/// claims (#1 bwd, #2 fwd) + the per-seq proof pieces.
#[allow(clippy::type_complexity)]
struct HeadChainProofExt {
    drms: DrmsNormMatrixProofExt,
    mm_bwd: MatmulVirtualProofExt,
    bwd_wg: BackwardMatmulProofExt,
    glp_batch: BatchTwoProofExt,
    ce: CeGradProofExt,
    mm_fwd: MatmulVirtualProofExt,
    nf_batch: BatchTwoProofExt,
    fwd_rmsnorm: RmsNormMatrixProofExt,
    x_batch: BatchTwoProofExt,
}

fn prove_head_chain_ext(
    wit: &ModelHeadBwdSgdWitness<'_>,
    grad_x_final_claim: &EvalClaim<E>,
    gw: &EvalClaim<E>, // grad_W_unemb claim (from the shared SGD split)
    transcript: &mut Transcript,
) -> (EvalClaim<E>, EvalClaim<E>, EvalClaim<E>, HeadChainProofExt) {
    let (ns, nm, nv) = (wit.n_s_vars, wit.n_model_vars, wit.n_vocab_vars);
    absorb_head_scale(transcript, wit.s_w);
    let (grad_nf_claim, x_final_1, drms) =
        prove_drmsnorm_matrix_chained_ext(wit.grad_nf, wit.x_final, wit.x_final_real, &wit.rms, ns, grad_x_final_claim, transcript);
    let (glp_bwd, wunemb_t_c, mm_bwd) = prove_matmul_virtual_ext(wit.grad_logits_prod, wit.wunemb_t_mat, &grad_nf_claim, transcript);
    let wunemb_fp8_1 = transpose_claim(&wunemb_t_c, nm);
    let (nf_wg, glp_wg, bwd_wg) = prove_backward_matmul_ext(wit.nf_t, wit.grad_logits_prod, ns, gw, transcript);
    let (glp_claim, glp_batch) = prove_batch_two_ext(
        &wit.grad_logits_prod.evals, ns + nv, &glp_bwd.point, glp_bwd.value, &glp_wg.point, glp_wg.value, transcript,
    );
    let grad_logits = unscale_ext(glp_claim, wit.s_w);
    let (logits_real_claim, ce) = prove_ce_grad_ext(
        &grad_logits, wit.token_ids, wit.logits_real, wit.exp_int, wit.sum_exp_int, wit.sum_exp_field, wit.softmax_frac,
        wit.tables, ns, nv, transcript,
    );
    let logits_prod = unscale_ext(logits_real_claim, wit.s_w);
    let (nf_fwd, wunemb_fp8_2, mm_fwd) = prove_matmul_virtual_ext(wit.nf, wit.wunemb_fp8_mat, &logits_prod, transcript);
    let (nf_claim, nf_batch) =
        prove_batch_two_ext(&wit.nf.evals, ns + nm, &nf_fwd.point, nf_fwd.value, &nf_wg.point, nf_wg.value, transcript);
    let (x_final_2, fwd_rmsnorm) =
        prove_rmsnorm_matrix_chained_ext(wit.x_final, wit.x_final_real, &wit.rms, ns, &nf_claim, transcript);
    let (x_final_claim, x_batch) =
        prove_batch_two_ext(wit.x_final, ns + nm, &x_final_1.point, x_final_1.value, &x_final_2.point, x_final_2.value, transcript);
    (
        x_final_claim, wunemb_fp8_1, wunemb_fp8_2,
        HeadChainProofExt { drms, mm_bwd, bwd_wg, glp_batch, ce, mm_fwd, nf_batch, fwd_rmsnorm, x_batch },
    )
}

fn verify_head_chain_ext(
    p: &ModelHeadBwdSgdVerify<'_>,
    grad_x_final_claim: &EvalClaim<E>,
    gw: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &HeadChainProofExt,
) -> Option<(EvalClaim<E>, EvalClaim<E>, EvalClaim<E>)> {
    let (ns, nm, nv) = (p.n_s_vars, p.n_model_vars, p.n_vocab_vars);
    absorb_head_scale(transcript, p.s_w);
    let (grad_nf_claim, x_final_1) = verify_drmsnorm_matrix_chained_ext(&p.rms, ns, grad_x_final_claim, transcript, &proof.drms)?;
    let (glp_bwd, wunemb_t_c) = verify_matmul_virtual_ext(ns, nv, nm, &grad_nf_claim, transcript, &proof.mm_bwd)?;
    let wunemb_fp8_1 = transpose_claim(&wunemb_t_c, nm);
    let (nf_wg, glp_wg) = verify_backward_matmul_ext(nm, ns, nv, gw, transcript, &proof.bwd_wg)?;
    let glp_claim = verify_batch_two_ext(ns + nv, &glp_bwd.point, glp_bwd.value, &glp_wg.point, glp_wg.value, transcript, &proof.glp_batch)?;
    let grad_logits = unscale_ext(glp_claim, p.s_w);
    let logits_real_claim = verify_ce_grad_ext(p.token_ids, p.sum_exp_int, p.sum_exp_field, p.softmax_frac, p.tables, ns, nv, &grad_logits, transcript, &proof.ce)?;
    let logits_prod = unscale_ext(logits_real_claim, p.s_w);
    let (nf_fwd, wunemb_fp8_2) = verify_matmul_virtual_ext(ns, nm, nv, &logits_prod, transcript, &proof.mm_fwd)?;
    let nf_claim = verify_batch_two_ext(ns + nm, &nf_fwd.point, nf_fwd.value, &nf_wg.point, nf_wg.value, transcript, &proof.nf_batch)?;
    let x_final_2 = verify_rmsnorm_matrix_chained_ext(&p.rms, ns, &nf_claim, transcript, &proof.fwd_rmsnorm)?;
    let x_final_claim = verify_batch_two_ext(ns + nm, &x_final_1.point, x_final_1.value, &x_final_2.point, x_final_2.value, transcript, &proof.x_batch)?;
    Some((x_final_claim, wunemb_fp8_1, wunemb_fp8_2))
}

pub struct ModelHeadBwdSgdBatchedProofExt {
    pub sgd: SgdUpdateBatchedProofExt, // shared W_unemb update over the batch
    pub cast: CastProof<B, Fp8>,       // shared ONE unembedding cast
    chains: Vec<HeadChainProofExt>,    // per-sequence
}

/// Prover: batched head over B sequences. `wits[b]` is seq b's head witness (its
/// own `grad_w_unemb`); the W_unemb master/fp8 are SHARED (identical across the
/// slice). `wunemb_prime` is the shared post-update claim. Returns (per-seq
/// x_final claims, shared W_unemb master claim list).
pub fn prove_model_head_bwd_sgd_batched_ext(
    wits: &[ModelHeadBwdSgdWitness<'_>],
    grad_x_final_claims: &[EvalClaim<E>],
    wunemb_prime: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (Vec<EvalClaim<E>>, Vec<EvalClaim<E>>, ModelHeadBwdSgdBatchedProofExt) {
    let bsz = wits.len();
    assert!(bsz > 0 && grad_x_final_claims.len() == bsz);
    let (nm, nv) = (wits[0].n_model_vars, wits[0].n_vocab_vars);
    let mf = wits[0].master_frac;
    let lr = wits[0].lr;
    // Shared batched SGD split.
    let grads: Vec<&[B]> = wits.iter().map(|w| w.grad_w_unemb).collect();
    let (master_2, gw_seq, sgd) = prove_sgd_update_batched_ext(&grads, lr, wunemb_prime, transcript);
    // Per-sequence chains.
    let mut x_finals = Vec::with_capacity(bsz);
    let mut views = Vec::with_capacity(2 * bsz);
    let mut chains = Vec::with_capacity(bsz);
    for i in 0..bsz {
        let (xf, v1, v2, chain) = prove_head_chain_ext(&wits[i], &grad_x_final_claims[i], &gw_seq[i], transcript);
        x_finals.push(xf);
        views.push(v1);
        views.push(v2);
        chains.push(chain);
    }
    // Shared cast: ONE reveal ties all B sequences' fp8-view claims to the master.
    let (mut master_claims, cast) = crate::cast::prove_chained_multi_ext::<Fp8>(
        wits[0].master_unemb, wits[0].wunemb_fp8, nm + nv, mf, &views, transcript,
    );
    master_claims.push(master_2);
    (x_finals, master_claims, ModelHeadBwdSgdBatchedProofExt { sgd, cast, chains })
}

/// Verifier for the batched head. `ps[b]` is seq b's verify params (shared parts
/// from `ps[0]`).
pub fn verify_model_head_bwd_sgd_batched_ext(
    ps: &[ModelHeadBwdSgdVerify<'_>],
    grad_x_final_claims: &[EvalClaim<E>],
    wunemb_prime: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &ModelHeadBwdSgdBatchedProofExt,
) -> Option<(Vec<EvalClaim<E>>, Vec<EvalClaim<E>>)> {
    let bsz = ps.len();
    if bsz == 0 || grad_x_final_claims.len() != bsz || proof.chains.len() != bsz {
        return None;
    }
    let (nm, nv) = (ps[0].n_model_vars, ps[0].n_vocab_vars);
    let (mf, lr) = (ps[0].master_frac, ps[0].lr);
    let (master_2, gw_seq) = verify_sgd_update_batched_ext(bsz, lr, wunemb_prime, transcript, &proof.sgd)?;
    let mut x_finals = Vec::with_capacity(bsz);
    let mut views = Vec::with_capacity(2 * bsz);
    for i in 0..bsz {
        let (xf, v1, v2) = verify_head_chain_ext(&ps[i], &grad_x_final_claims[i], &gw_seq[i], transcript, &proof.chains[i])?;
        x_finals.push(xf);
        views.push(v1);
        views.push(v2);
    }
    let mut master_claims = crate::cast::verify_chained_multi_ext::<Fp8>(&views, nm + nv, mf, transcript, &proof.cast).ok()?;
    master_claims.push(master_2);
    Some((x_finals, master_claims))
}

// ===========================================================================
// EMBEDDING-GRADIENT SCATTER (spine bottom): the token-embedding WEIGHT UPDATE.
//
// Forward embedding is a gather: x0 = onehot · E, where onehot (S×Vocab) selects
// each position's token row of the embedding table E (Vocab×dm). Its backward
// SCATTERS the input gradient back to the touched rows:
//   grad_E = onehotᵀ · grad_x0                              (Vocab×dm)
// and the SGD update is E' = E − lr·grad_E. This unit is DRIVEN from the updated
// master E' claim and reduces to:
//   1. SGD split:      E' → E #master + grad_E
//   2. weight-grad:    grad_E = onehotᵀ·grad_x0 → onehot #claim + grad_x0 #claim
// The onehot claim is checked against the PUBLIC one-hot MLE (token ids are public
// inputs — no commitment); the PRODUCED grad_x0 claim is exactly the gradient the
// backward spine is driven from, so wiring the scatter below the spine makes
// grad_x0 commit-nothing (it need never be committed — it is pinned to the
// committed embedding master through this reduction). Untied embedding (the tied
// embed==unembed coupling of Llama is a documented follow-up: it adds the head's
// grad_W_unemb into grad_E before the SGD split).
// ===========================================================================

pub struct ModelEmbedScatterWitness<'a> {
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_vocab_vars: usize,
    pub lr: B,
    pub onehot_t: &'a Matrix<B>, // Vocab×S (onehotᵀ)
    pub grad_x0: &'a Matrix<B>,  // S×dm
    pub grad_emb: &'a [B],       // Vocab×dm (grad_E = onehotᵀ·grad_x0)
}

pub struct ModelEmbedScatterProofExt {
    pub sgd: SgdUpdateProofExt,
    pub bwd: BackwardMatmulProofExt,
}

/// Prover: reduce an updated-master `E'` (embedding) claim to the committed
/// embedding master anchor + the driving `grad_x0` claim + the (public) onehot
/// claim. Returns (E master, grad_x0 claim, onehot claim, proof).
pub fn prove_model_embed_scatter_ext(
    wit: &ModelEmbedScatterWitness<'_>,
    emb_prime_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (EvalClaim<E>, EvalClaim<E>, EvalClaim<E>, ModelEmbedScatterProofExt) {
    // 1. SGD split: E' → E #master + grad_E.
    let (emb_master, grad_emb_claim, sgd) = prove_sgd_update_ext(wit.grad_emb, wit.lr, emb_prime_claim, transcript);
    // 2. weight-grad: grad_E = onehotᵀ·grad_x0 → onehot claim + grad_x0 claim.
    let (onehot_claim, grad_x0_claim, bwd) =
        prove_backward_matmul_ext(wit.onehot_t, wit.grad_x0, wit.n_s_vars, &grad_emb_claim, transcript);
    (emb_master, grad_x0_claim, onehot_claim, ModelEmbedScatterProofExt { sgd, bwd })
}

pub struct ModelEmbedScatterVerify<'a> {
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_vocab_vars: usize,
    pub lr: B,
    /// The PUBLIC token ids (`S` of them, each `< 2^n_vocab_vars`) — the tokens
    /// the statement says this step trained on.
    ///
    /// **RED TEAM ROUND 11.** This used to be `onehot: &'a [B]`, the dense
    /// `S×Vocab` indicator, handed in by the caller and checked only against
    /// ITSELF (`onehot_claim.value == eval_base_at_ext(vp.onehot, ..)`). That is
    /// round 10's class — a public table the verifier is HANDED rather than
    /// DERIVES — and the array is not even constrained to *be* a one-hot: an
    /// all-zero selector (`grad_E = 0`, so `E' = E`) and a selector naming other
    /// rows entirely were both accepted, executed at
    /// `tests::the_embed_scatter_verifier_refuses_a_selector_that_is_not_the_declared_tokens_*`.
    ///
    /// The resident twin `resident::embed_scatter_sound::verify_embed_scatter_sound`
    /// has taken ids and derived the MLE since VERIFIER-BOUNDARY finding #1; the
    /// host `_ext` family never got the fix. Deriving it here removes the
    /// parameter rather than adding a check, so the forgery is unrepresentable.
    pub token_ids: &'a [usize],
}

/// Verifier for `prove_model_embed_scatter_ext`. Returns (E master, grad_x0 claim);
/// the onehot claim is checked against the one-hot MLE DERIVED from the public
/// token ids (`zkml_reduction::embed_scatter::public_onehot_eval`) — never
/// against an indicator matrix the caller supplies.
pub fn verify_model_embed_scatter_ext(
    vp: &ModelEmbedScatterVerify<'_>,
    emb_prime_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &ModelEmbedScatterProofExt,
) -> Option<(EvalClaim<E>, EvalClaim<E>)> {
    let (emb_master, grad_emb_claim) = verify_sgd_update_ext(vp.lr, emb_prime_claim, transcript, &proof.sgd);
    // grad_E = onehotᵀ·grad_x0: grad_W is Vocab×dm (rows Vocab, cols dm), contract S.
    let (onehot_claim, grad_x0_claim) =
        verify_backward_matmul_ext(vp.n_vocab_vars, vp.n_s_vars, vp.n_model_vars, &grad_emb_claim, transcript, &proof.bwd)?;
    if !onehot_claim_is_the_declared_tokens(vp.token_ids, vp.n_s_vars, vp.n_vocab_vars, &onehot_claim) {
        return None;
    }
    Some((emb_master, grad_x0_claim))
}

/// The scatter selector's binding, in one place: the sum-check's one-hot claim
/// must equal the MLE of the one-hot OF THE DECLARED IDS. Shared by the single
/// and batched verifiers so the two cannot drift apart (round 11).
///
/// Returns `false` rather than panicking on a malformed id list: the ids reach
/// this crate from a statement decoder in the general case, and a verifier that
/// aborts the process on bad public input is a denial-of-service surface.
fn onehot_claim_is_the_declared_tokens(
    ids: &[usize],
    n_s_vars: usize,
    n_vocab_vars: usize,
    onehot_claim: &EvalClaim<E>,
) -> bool {
    if ids.len() != 1usize << n_s_vars
        || onehot_claim.point.len() != n_vocab_vars + n_s_vars
        || ids.iter().any(|&t| t >= 1usize << n_vocab_vars)
    {
        return false;
    }
    onehot_claim.value
        == zkml_reduction::embed_scatter::public_onehot_eval(ids, n_s_vars, n_vocab_vars, &onehot_claim.point)
}

// ---------------------------------------------------------------------------
// BATCHED embedding scatter: E' = E − lr·Σ_b grad_E_b over B sequences. The
// embedding master is updated ONCE from the summed gradient; each sequence's
// scatter (grad_E_b = onehot_bᵀ·grad_x0_b) produces its own grad_x0_b claim
// (the per-seq bottom gradient the layer spine is driven from) + a per-seq
// public-onehot claim.
// ---------------------------------------------------------------------------

pub struct ModelEmbedScatterBatchedProofExt {
    pub sgd: SgdUpdateBatchedProofExt, // shared E update
    pub bwd: Vec<BackwardMatmulProofExt>, // per-sequence scatter
}

/// Prover: batched embedding scatter. `wits[b]` is seq b's scatter witness (own
/// `grad_emb`, `onehot_t`, `grad_x0`); the embedding master is SHARED (updated
/// once from the summed grad). Returns (E master, per-seq grad_x0 claims, per-seq
/// onehot claims, proof).
pub fn prove_model_embed_scatter_batched_ext(
    wits: &[ModelEmbedScatterWitness<'_>],
    emb_prime_claim: &EvalClaim<E>,
    lr: B,
    transcript: &mut Transcript,
) -> (EvalClaim<E>, Vec<EvalClaim<E>>, Vec<EvalClaim<E>>, ModelEmbedScatterBatchedProofExt) {
    let bsz = wits.len();
    assert!(bsz > 0);
    let grads: Vec<&[B]> = wits.iter().map(|w| w.grad_emb).collect();
    let (emb_master, grad_emb_seq, sgd) = prove_sgd_update_batched_ext(&grads, lr, emb_prime_claim, transcript);
    let mut grad_x0s = Vec::with_capacity(bsz);
    let mut onehots = Vec::with_capacity(bsz);
    let mut bwd = Vec::with_capacity(bsz);
    for i in 0..bsz {
        let (onehot_claim, grad_x0_claim, b) =
            prove_backward_matmul_ext(wits[i].onehot_t, wits[i].grad_x0, wits[i].n_s_vars, &grad_emb_seq[i], transcript);
        grad_x0s.push(grad_x0_claim);
        onehots.push(onehot_claim);
        bwd.push(b);
    }
    (emb_master, grad_x0s, onehots, ModelEmbedScatterBatchedProofExt { sgd, bwd })
}

/// Verifier for the batched embedding scatter. `ids[b]` is sequence `b`'s public
/// token ids; each sequence's selector is DERIVED from them, exactly as in the
/// single-sequence verifier (round 11 — see [`ModelEmbedScatterVerify::token_ids`];
/// this parameter used to be `onehots: &[&[B]]`, an indicator matrix per sequence).
/// Returns (E master, per-seq grad_x0 claims).
pub fn verify_model_embed_scatter_batched_ext(
    vp: &ModelEmbedScatterVerify<'_>,
    ids: &[&[usize]],
    emb_prime_claim: &EvalClaim<E>,
    lr: B,
    transcript: &mut Transcript,
    proof: &ModelEmbedScatterBatchedProofExt,
) -> Option<(EvalClaim<E>, Vec<EvalClaim<E>>)> {
    let bsz = ids.len();
    if bsz == 0 || proof.bwd.len() != bsz {
        return None;
    }
    let (emb_master, grad_emb_seq) = verify_sgd_update_batched_ext(bsz, lr, emb_prime_claim, transcript, &proof.sgd)?;
    let mut grad_x0s = Vec::with_capacity(bsz);
    for i in 0..bsz {
        let (onehot_claim, grad_x0_claim) = verify_backward_matmul_ext(
            vp.n_vocab_vars, vp.n_s_vars, vp.n_model_vars, &grad_emb_seq[i], transcript, &proof.bwd[i],
        )?;
        if !onehot_claim_is_the_declared_tokens(ids[i], vp.n_s_vars, vp.n_vocab_vars, &onehot_claim) {
            return None;
        }
        grad_x0s.push(grad_x0_claim);
    }
    Some((emb_master, grad_x0s))
}

// ===========================================================================
// MODEL-HEAD master SGD (CPU task #4): the faithful head WEIGHT UPDATE. Head is
// nf = RMSNorm(x_final); nf_op = fp8(nf); logits = bf16(nf_op·W_unemb·2^-s_w);
// loss = CE. Drives from the W_unemb' master claim + the CE softmax witness;
// reduces to x_final (chains to the last layer's x3 in the spine) + the W_unemb
// MASTER anchor — reusing `prove_master_linear_ce_sgd_step_ext` (fp8 unembed + CE
// + master update, opening nf_op) then the final-RMSNorm tail (nf_op → nf →
// x_final). Commit-nothing weight side (W_unemb virtual → master).
// ===========================================================================

pub struct ModelHeadMasterSgdProofExt {
    pub linear_ce: MasterTrainStepProofExt,
    pub rescale: RescaleProof<B, Bf16, Fp8>,
    pub nf_cast: CastProof<B, Bf16>,
    pub rmsnorm: RmsNormMatrixProofExt,
}

pub struct ModelHeadMasterSgdWitness<'a> {
    pub train: MasterTrainStepWitness<'a>, // x = nf_op (S×dm), master = W_unemb
    pub s_a_nf: i32,
    pub nf_bf16: &'a [Bf16],
    pub nf_op_fp8: &'a [Fp8],
    pub nf_wide: &'a [B],
    pub frac_wide: u32,
    pub x_final: &'a [B],
    pub x_final_real: &'a [f64],
    pub rms: RmsNormParams,
}

/// Prover: reduce a `W_unemb'` master claim (+ CE softmax witness) to the x_final
/// claim + the W_unemb master anchor.
pub fn prove_model_head_master_sgd_step_ext(
    wit: &ModelHeadMasterSgdWitness<'_>,
    wunemb_prime: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (EvalClaim<E>, EvalClaim<E>, ModelHeadMasterSgdProofExt) {
    let (ns, nm) = (wit.train.n_s_vars, wit.train.n_model_vars);
    // master-linear-CE (fp8 unembed + CE): W_unemb' → nf_op (x) + W_unemb master.
    let (nf_op_claim, master, linear_ce) = prove_master_linear_ce_sgd_step_ext(&wit.train, wunemb_prime, transcript);
    // nf_op = fp8(nf·2^s_a) → nf; nf = bf16(nf_wide) → nf_wide = x_final·r; rmsnorm → x_final.
    let (nf_claim, rescale) =
        prove_rescale_chained_ext::<Bf16, Fp8>(wit.nf_bf16, wit.s_a_nf, wit.nf_op_fp8, ns + nm, &nf_op_claim, transcript);
    let (wide_claim, nf_cast) =
        prove_chained_ext::<Bf16>(wit.nf_wide, wit.nf_bf16, ns + nm, wit.frac_wide, &nf_claim, transcript);
    let (x_final_claim, rmsnorm) =
        prove_rmsnorm_matrix_chained_ext(wit.x_final, wit.x_final_real, &wit.rms, ns, &wide_claim, transcript);
    (x_final_claim, master, ModelHeadMasterSgdProofExt { linear_ce, rescale, nf_cast, rmsnorm })
}

pub struct ModelHeadMasterSgdVerify<'a> {
    pub train: MasterTrainStepVerify<'a>,
    pub s_a_nf: i32,
    pub frac_wide: u32,
    pub rms: RmsNormParams,
}

/// Verifier for `prove_model_head_master_sgd_step_ext`. Returns (x_final, master).
pub fn verify_model_head_master_sgd_step_ext(
    vp: &ModelHeadMasterSgdVerify<'_>,
    wunemb_prime: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &ModelHeadMasterSgdProofExt,
) -> Option<(EvalClaim<E>, EvalClaim<E>)> {
    let (ns, nm) = (vp.train.n_s_vars, vp.train.n_model_vars);
    let (nf_op_claim, master) = verify_master_linear_ce_sgd_step_ext(&vp.train, wunemb_prime, transcript, &proof.linear_ce)?;
    // A2 (soundness): pin the final-norm operand cast to the PUBLIC `s_a_nf`.
    // The exponent is otherwise read out of the proof, while the linear-CE step
    // below spends the SAME scale baked into its public `s_w = s_a_nf + s_unemb`
    // — so a shifted cast with a compensating `s_unemb` used to verify, handing
    // the prover a free `2^(s'-s)` on the tensor entering the unembedding.
    let nf_claim =
        verify_rescale_chained_ext_at_scale::<Bf16, Fp8>(&nf_op_claim, ns + nm, vp.s_a_nf, transcript, &proof.rescale).ok()?;
    let wide_claim = verify_chained_ext::<Bf16>(&nf_claim, ns + nm, vp.frac_wide, transcript, &proof.nf_cast).ok()?;
    let x_final_claim = verify_rmsnorm_matrix_chained_ext(&vp.rms, ns, &wide_claim, transcript, &proof.rmsnorm)?;
    Some((x_final_claim, master))
}

// ===========================================================================
// LAYER BACKWARD (increment 2): the residual-accumulating twin of
// `stark::layer_ext::prove_layer_ext`. Reduces a layer-input gradient claim
// `grad_a` (= dL/da) UP to the layer-output gradient claim `grad_x3` (= dL/dx3),
// composing the attention + MLP block backwards with the two residual-stream
// gradient accumulations.
//
// Forward layer:  a --attn--> x2 = a + attn(a) --mlp--> x3 = x2 + mlp(x2).
// The residual makes each block's OUTPUT gradient equal the stream gradient at
// that point (dL/d(out_attn) = dL/dx2, dL/d(out_mlp) = dL/dx3), and each stream
// gradient is the sum of the passthrough + the through-block contribution:
//   dL/da  = dL/dx2 + grad_x_attn ,   dL/dx2 = dL/dx3 + grad_x_mlp .
// So (claims flow input→output, opposite to data flow):
//   1. attn residual split: reveal grad_x_attn(ρ) → grad_x_attn-claim + dL/dx2 #A
//   2. attn block backward(grad_x_attn) → dL/dx2 #B + a/Q/K/V/P anchors, opens Wq/Wk/Wv/Wo
//   3. batch dL/dx2 #A,#B → dL/dx2
//   4. mlp residual split: reveal grad_x_mlp(ρ') → grad_x_mlp-claim + dL/dx3 #A
//   5. mlp block backward(grad_x_mlp) → dL/dx3 #B + x2 anchor, opens Wgate/Wup/Wdown
//   6. batch dL/dx3 #A,#B → dL/dx3 (the layer output grad, chains to the next layer)
// The two reveals are the residual splits (verifier reconstructs the passthrough);
// the block backwards leave a/x2/Q/K/V/P as committed anchors (clean-arithmetic
// level — the faithful commit-nothing closure of Q/K/V/P/x2 layers on next).
// ===========================================================================

/// Prover-side layer witness: the two block backward witnesses + the residual
/// gradient vectors used by the splits and batches.
pub struct LayerBwdWitness<'a> {
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub attn: &'a AttnBlockBwdWitness<'a>,
    pub mlp: &'a MlpBlockBwdWitness<'a>,
    pub grad_x_attn: &'a [B], // through-attn input grad (S×dm) — attn residual split reveal
    pub grad_x2: &'a [B],     // dL/dx2 (S×dm) — batched
    pub grad_x_mlp: &'a [B],  // through-mlp input grad (S×dm) — mlp residual split reveal
    pub grad_x3: &'a [B],     // dL/dx3 (S×dm) — batched
}

pub struct LayerBwdProofExt {
    pub attn_reveal: E, // grad_x_attn(ρ)
    pub attn: AttnBlockBwdProofExt,
    pub x2_batch: BatchTwoProofExt,
    pub mlp_reveal: E, // grad_x_mlp(ρ')
    pub mlp: MlpBlockBwdProofExt,
    pub x3_batch: BatchTwoProofExt,
}

/// The claims a layer backward discharges to: the output-gradient claim (chains to
/// the next layer's `grad_a`) + the committed activation anchors.
pub struct LayerBwdClaims {
    pub grad_x3: EvalClaim<E>,
    pub a: EvalClaim<E>,
    pub x2: EvalClaim<E>,
    pub q: EvalClaim<E>,
    pub k: EvalClaim<E>,
    pub v: EvalClaim<E>,
    pub p: EvalClaim<E>,
}

/// Prover: reduce a `grad_a` claim to `grad_x3` + activation anchors, opening all
/// seven layer weights (Wq/Wk/Wv/Wo + Wgate/Wup/Wdown).
pub fn prove_layer_backward_ext(
    pcs: &LigeroPcs,
    wit: &LayerBwdWitness<'_>,
    attn_w: &AttnBlockBwdWeights<'_>,
    mlp_w: &BwdWeights<'_>,
    grad_a_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (LayerBwdClaims, LayerBwdProofExt) {
    let (ns, nm) = (wit.n_s_vars, wit.n_model_vars);

    // 1. attn residual split: dL/da = dL/dx2 + grad_x_attn.
    let attn_reveal = eval_base_at_ext(wit.grad_x_attn, &grad_a_claim.point);
    transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&attn_reveal));
    let grad_x_attn_claim = EvalClaim { point: grad_a_claim.point.clone(), value: attn_reveal };
    let grad_x2_a = EvalClaim { point: grad_a_claim.point.clone(), value: grad_a_claim.value - attn_reveal };
    // 2. attn block backward(grad_x_attn) → dL/dx2 #B + a/Q/K/V/P.
    let (attn_claims, attn) = prove_attn_block_backward_ext(pcs, wit.attn, attn_w, &grad_x_attn_claim, transcript);
    // 3. batch dL/dx2 #A,#B.
    let (grad_x2_claim, x2_batch) = prove_batch_two_ext(
        wit.grad_x2, ns + nm, &grad_x2_a.point, grad_x2_a.value, &attn_claims.grad_out.point,
        attn_claims.grad_out.value, transcript,
    );

    // 4. mlp residual split: dL/dx2 = dL/dx3 + grad_x_mlp.
    let mlp_reveal = eval_base_at_ext(wit.grad_x_mlp, &grad_x2_claim.point);
    transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&mlp_reveal));
    let grad_x_mlp_claim = EvalClaim { point: grad_x2_claim.point.clone(), value: mlp_reveal };
    let grad_x3_a = EvalClaim { point: grad_x2_claim.point.clone(), value: grad_x2_claim.value - mlp_reveal };
    // 5. mlp block backward(grad_x_mlp) → dL/dx3 #B + x2.
    let (mlp_claims, mlp) = prove_mlp_block_backward_ext(pcs, wit.mlp, mlp_w, &grad_x_mlp_claim, transcript);
    // 6. batch dL/dx3 #A,#B → the layer output grad.
    let (grad_x3_claim, x3_batch) = prove_batch_two_ext(
        wit.grad_x3, ns + nm, &grad_x3_a.point, grad_x3_a.value, &mlp_claims.grad_out.point, mlp_claims.grad_out.value,
        transcript,
    );

    (
        LayerBwdClaims {
            grad_x3: grad_x3_claim, a: attn_claims.x, x2: mlp_claims.x, q: attn_claims.q, k: attn_claims.k,
            v: attn_claims.v, p: attn_claims.p,
        },
        LayerBwdProofExt { attn_reveal, attn, x2_batch, mlp_reveal, mlp, x3_batch },
    )
}

/// Verifier inputs (public): dims + the attention RMSNorm/weights + the MLP verify
/// bundle (which carries the MLP RMSNorm, weights, and SiLU tables).
pub struct LayerBwdVerify<'a> {
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_dim_vars: usize,
    pub rms_a: RmsNormParams,
    pub attn_weights: &'a AttnBlockBwdVerifyWeights<'a>,
    pub mlp: &'a MlpBlockBwdVerify<'a>,
}

/// Verifier for `prove_layer_backward_ext`.
pub fn verify_layer_backward_ext(
    pcs: &LigeroPcs,
    p: &LayerBwdVerify<'_>,
    grad_a_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &LayerBwdProofExt,
) -> Option<LayerBwdClaims> {
    let (ns, nm, nd) = (p.n_s_vars, p.n_model_vars, p.n_dim_vars);

    transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&proof.attn_reveal));
    let grad_x_attn_claim = EvalClaim { point: grad_a_claim.point.clone(), value: proof.attn_reveal };
    let grad_x2_a = EvalClaim { point: grad_a_claim.point.clone(), value: grad_a_claim.value - proof.attn_reveal };
    let attn_claims =
        verify_attn_block_backward_ext(pcs, ns, nm, nd, &p.rms_a, p.attn_weights, &grad_x_attn_claim, transcript, &proof.attn)?;
    let grad_x2_claim = verify_batch_two_ext(
        ns + nm, &grad_x2_a.point, grad_x2_a.value, &attn_claims.grad_out.point, attn_claims.grad_out.value, transcript,
        &proof.x2_batch,
    )?;

    transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&proof.mlp_reveal));
    let grad_x_mlp_claim = EvalClaim { point: grad_x2_claim.point.clone(), value: proof.mlp_reveal };
    let grad_x3_a = EvalClaim { point: grad_x2_claim.point.clone(), value: grad_x2_claim.value - proof.mlp_reveal };
    let mlp_claims = verify_mlp_block_backward_ext(pcs, p.mlp, &grad_x_mlp_claim, transcript, &proof.mlp)?;
    let grad_x3_claim = verify_batch_two_ext(
        ns + nm, &grad_x3_a.point, grad_x3_a.value, &mlp_claims.grad_out.point, mlp_claims.grad_out.value, transcript,
        &proof.x3_batch,
    )?;

    Some(LayerBwdClaims {
        grad_x3: grad_x3_claim, a: attn_claims.x, x2: mlp_claims.x, q: attn_claims.q, k: attn_claims.k,
        v: attn_claims.v, p: attn_claims.p,
    })
}

// ===========================================================================
// FULL-MODEL BACKWARD SPINE (increment 3): chain the per-layer backwards + the
// model head into ONE reduction, the backward twin of `prove_faithful_model_ext`.
//
// Driven from the BOTTOM: a `grad_x0` (= dL/dx0) claim reduces UP layer by layer
// (each layer's `grad_x3` output claim becomes the next layer's `grad_a` input
// claim — the gradient residual stream chaining while inference ran forward), to
// `grad_x_final` (= last layer's grad_x3), which the head reduces to the CE
// gradient / committed logits, opening x_final + W_unemb. Layer 0's `a` anchor is
// the committed embedding x0.
//
// This is the CLEAN-arithmetic level: each layer's activations (a/x2/Q/K/V/P) and
// x_final are committed independently (the block backwards leave them as anchors);
// the spine ties the GRADIENT stream (commit-nothing gradients) but not yet the
// activation stream (the faithful forward-closure of the residual activations —
// mirroring the forward spine's virtual residual — is the remaining follow-up,
// blocked on a faithful MLP block backward).
// ===========================================================================

pub struct ModelBwdProofExt {
    pub layers: Vec<LayerBwdProofExt>,
    pub head: ModelHeadBwdProofExt,
}

/// The claims the full-model backward discharges to: per-layer activation anchors
/// (layer 0's `a` = committed x0 embedding) + the head's x_final anchor.
pub struct ModelBwdClaims {
    pub layers: Vec<LayerBwdClaims>,
    pub x_final: EvalClaim<E>,
}

/// Prover: reduce a `grad_x0` claim up through every layer + the head. `layer_wits`
/// / `attn_ws` / `mlp_ws` are in FORWARD order (layer 0 first).
pub fn prove_model_backward_ext(
    pcs: &LigeroPcs,
    layer_wits: &[LayerBwdWitness<'_>],
    attn_ws: &[AttnBlockBwdWeights<'_>],
    mlp_ws: &[BwdWeights<'_>],
    head_wit: &ModelHeadBwdWitness<'_>,
    grad_x0_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (ModelBwdClaims, ModelBwdProofExt) {
    let mut claim = grad_x0_claim.clone();
    let mut layer_claims = Vec::with_capacity(layer_wits.len());
    let mut layer_proofs = Vec::with_capacity(layer_wits.len());
    for i in 0..layer_wits.len() {
        let (lc, lp) = prove_layer_backward_ext(pcs, &layer_wits[i], &attn_ws[i], &mlp_ws[i], &claim, transcript);
        claim = lc.grad_x3.clone(); // grad_x3 of layer i = grad_a of layer i+1
        layer_claims.push(lc);
        layer_proofs.push(lp);
    }
    // claim is now grad_x_final; the head closes it to the CE gradient / logits.
    let (x_final_claim, head) = prove_model_head_backward_ext(pcs, head_wit, &claim, transcript);
    (ModelBwdClaims { layers: layer_claims, x_final: x_final_claim }, ModelBwdProofExt { layers: layer_proofs, head })
}

/// Verifier for `prove_model_backward_ext` (verify params in FORWARD order).
pub fn verify_model_backward_ext(
    pcs: &LigeroPcs,
    layer_vps: &[LayerBwdVerify<'_>],
    head_vp: &ModelHeadBwdVerify<'_>,
    grad_x0_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &ModelBwdProofExt,
) -> Option<ModelBwdClaims> {
    if proof.layers.len() != layer_vps.len() {
        return None;
    }
    let mut claim = grad_x0_claim.clone();
    let mut layer_claims = Vec::with_capacity(layer_vps.len());
    for i in 0..layer_vps.len() {
        let lc = verify_layer_backward_ext(pcs, &layer_vps[i], &claim, transcript, &proof.layers[i])?;
        claim = lc.grad_x3.clone();
        layer_claims.push(lc);
    }
    let x_final_claim = verify_model_head_backward_ext(pcs, head_vp, &claim, transcript, &proof.head)?;
    Some(ModelBwdClaims { layers: layer_claims, x_final: x_final_claim })
}

// ===========================================================================
// FULL-MODEL SGD SPINE (the culmination): a whole-model proven SGD step. Driven
// from a grad_x0 claim + every layer's W' claims, it chains the per-block
// backward-SGD units (attn + MLP, grad_x-driven, emitting the master updates) with
// the two residual gradient accumulations per layer — grad_x0 → grad_x3_0 → … →
// grad_x_final — then the head reduces grad_x_final to the CE gradient / committed
// logits. Opens x0 (layer-0 `a`) + x_final + every layer master + per-layer P +
// the head W_unemb. This is the proven-training analogue of the forward model
// spine: correct iff every anchor opens. (Single-head / clean-diamond level; the
// GQA + faithful units are drop-in for the block calls, and the head-weight update
// is the small documented add.)
// ===========================================================================

/// Per-layer witness bundle for the SGD spine (the two block-backward-SGD witnesses
/// + the residual gradient vectors used by the splits/batches).
pub struct SgdLayerWitness<'a> {
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub attn: &'a AttnBwdSgdWitness<'a>,
    pub mlp: &'a MlpBwdSgdWitness<'a>,
    pub grad_x_attn: &'a [B], // through-attn input grad (S×dm), attn residual split reveal
    pub grad_x2: &'a [B],     // dL/dx2 (S×dm), batched
    pub grad_x_mlp: &'a [B],  // through-mlp input grad (S×dm), mlp residual split reveal
    pub grad_x3: &'a [B],     // dL/dx3 (S×dm), batched
}

pub struct SgdLayerWeights<'a> {
    pub attn: &'a AttnBwdSgdWeights<'a>,
    pub mlp: &'a MlpBwdSgdWeights<'a>,
}

/// The four attn + three MLP updated-master claims driving a layer.
#[derive(Clone, Copy)]
pub struct SgdLayerPrime<'a> {
    pub wq: &'a EvalClaim<E>,
    pub wk: &'a EvalClaim<E>,
    pub wv: &'a EvalClaim<E>,
    pub wo: &'a EvalClaim<E>,
    pub wgate: &'a EvalClaim<E>,
    pub wup: &'a EvalClaim<E>,
    pub wdown: &'a EvalClaim<E>,
}

pub struct SgdLayerProofExt {
    pub attn_reveal: E,
    pub attn: AttnBwdSgdProofExt,
    pub x2_batch: BatchTwoProofExt,
    pub mlp_reveal: E,
    pub mlp: MlpBwdSgdProofExt,
    pub x3_batch: BatchTwoProofExt,
}

pub struct SgdLayerClaims {
    pub grad_x3: EvalClaim<E>,
    pub a: EvalClaim<E>, // attn block input activation
    pub x2: EvalClaim<E>, // mlp block input activation
    pub p: EvalClaim<E>,  // attn softmax weights
    pub attn_masters: [EvalClaim<E>; 4], // q,k,v,o
    pub mlp_masters: [EvalClaim<E>; 3],  // gate,up,down
}

pub struct ModelSgdSpineProofExt {
    pub layers: Vec<SgdLayerProofExt>,
    pub head: ModelHeadBwdProofExt,
}

pub struct ModelSgdSpineClaims {
    pub layers: Vec<SgdLayerClaims>,
    pub x_final: EvalClaim<E>,
}

/// Prover: reduce a `grad_x0` claim + every layer's W' claims up through the layers
/// + the head, emitting the master weight updates.
#[allow(clippy::too_many_arguments)]
pub fn prove_model_sgd_spine_ext(
    pcs: &LigeroPcs,
    layer_wits: &[SgdLayerWitness<'_>],
    layer_ws: &[SgdLayerWeights<'_>],
    layer_primes: &[SgdLayerPrime<'_>],
    head_wit: &ModelHeadBwdWitness<'_>,
    grad_x0_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (ModelSgdSpineClaims, ModelSgdSpineProofExt) {
    let mut claim = grad_x0_claim.clone();
    let mut layer_claims = Vec::with_capacity(layer_wits.len());
    let mut layer_proofs = Vec::with_capacity(layer_wits.len());
    for i in 0..layer_wits.len() {
        let lw = &layer_wits[i];
        let ww = &layer_ws[i];
        let pr = &layer_primes[i];
        let (ns, nm) = (lw.n_s_vars, lw.n_model_vars);
        // attn residual split: grad_a = dL/dx2 + grad_x_attn.
        let attn_reveal = eval_base_at_ext(lw.grad_x_attn, &claim.point);
        transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&attn_reveal));
        let gx_attn = EvalClaim { point: claim.point.clone(), value: attn_reveal };
        let gx2_a = EvalClaim { point: claim.point.clone(), value: claim.value - attn_reveal };
        let (attn_c, attn_p) = prove_attn_bwd_sgd_ext(lw.attn, ww.attn, &gx_attn, pr.wq, pr.wk, pr.wv, pr.wo, transcript);
        let (grad_x2_claim, x2_batch) = prove_batch_two_ext(
            lw.grad_x2, ns + nm, &gx2_a.point, gx2_a.value, &attn_c.grad_out.point, attn_c.grad_out.value, transcript,
        );
        // mlp residual split: dL/dx2 = dL/dx3 + grad_x_mlp.
        let mlp_reveal = eval_base_at_ext(lw.grad_x_mlp, &grad_x2_claim.point);
        transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&mlp_reveal));
        let gx_mlp = EvalClaim { point: grad_x2_claim.point.clone(), value: mlp_reveal };
        let gx3_a = EvalClaim { point: grad_x2_claim.point.clone(), value: grad_x2_claim.value - mlp_reveal };
        let (mlp_c, mlp_p) = prove_mlp_bwd_sgd_ext(pcs, lw.mlp, ww.mlp, &gx_mlp, pr.wgate, pr.wup, pr.wdown, transcript);
        let (grad_x3_claim, x3_batch) = prove_batch_two_ext(
            lw.grad_x3, ns + nm, &gx3_a.point, gx3_a.value, &mlp_c.grad_out.point, mlp_c.grad_out.value, transcript,
        );
        claim = grad_x3_claim.clone();
        layer_claims.push(SgdLayerClaims {
            grad_x3: grad_x3_claim, a: attn_c.x, x2: mlp_c.x, p: attn_c.p,
            attn_masters: [attn_c.master_q, attn_c.master_k, attn_c.master_v, attn_c.master_o],
            mlp_masters: [mlp_c.master_gate, mlp_c.master_up, mlp_c.master_down],
        });
        layer_proofs.push(SgdLayerProofExt { attn_reveal, attn: attn_p, x2_batch, mlp_reveal, mlp: mlp_p, x3_batch });
    }
    let (x_final_claim, head) = prove_model_head_backward_ext(pcs, head_wit, &claim, transcript);
    (ModelSgdSpineClaims { layers: layer_claims, x_final: x_final_claim }, ModelSgdSpineProofExt { layers: layer_proofs, head })
}

pub struct SgdLayerVerify<'a> {
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub attn: AttnBwdSgdVerify,
    pub mlp: MlpBwdSgdVerify<'a>,
}

/// Verifier for `prove_model_sgd_spine_ext`.
pub fn verify_model_sgd_spine_ext(
    pcs: &LigeroPcs,
    layer_vps: &[SgdLayerVerify<'_>],
    layer_primes: &[SgdLayerPrime<'_>],
    head_vp: &ModelHeadBwdVerify<'_>,
    grad_x0_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &ModelSgdSpineProofExt,
) -> Option<ModelSgdSpineClaims> {
    if proof.layers.len() != layer_vps.len() {
        return None;
    }
    let mut claim = grad_x0_claim.clone();
    let mut layer_claims = Vec::with_capacity(layer_vps.len());
    for i in 0..layer_vps.len() {
        let vp = &layer_vps[i];
        let pr = &layer_primes[i];
        let lp = &proof.layers[i];
        let (ns, nm) = (vp.n_s_vars, vp.n_model_vars);
        transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&lp.attn_reveal));
        let gx_attn = EvalClaim { point: claim.point.clone(), value: lp.attn_reveal };
        let gx2_a = EvalClaim { point: claim.point.clone(), value: claim.value - lp.attn_reveal };
        let attn_c = verify_attn_bwd_sgd_ext(&vp.attn, &gx_attn, pr.wq, pr.wk, pr.wv, pr.wo, transcript, &lp.attn)?;
        let grad_x2_claim = verify_batch_two_ext(ns + nm, &gx2_a.point, gx2_a.value, &attn_c.grad_out.point, attn_c.grad_out.value, transcript, &lp.x2_batch)?;
        transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&lp.mlp_reveal));
        let gx_mlp = EvalClaim { point: grad_x2_claim.point.clone(), value: lp.mlp_reveal };
        let gx3_a = EvalClaim { point: grad_x2_claim.point.clone(), value: grad_x2_claim.value - lp.mlp_reveal };
        let mlp_c = verify_mlp_bwd_sgd_ext(pcs, &vp.mlp, &gx_mlp, pr.wgate, pr.wup, pr.wdown, transcript, &lp.mlp)?;
        let grad_x3_claim = verify_batch_two_ext(ns + nm, &gx3_a.point, gx3_a.value, &mlp_c.grad_out.point, mlp_c.grad_out.value, transcript, &lp.x3_batch)?;
        claim = grad_x3_claim.clone();
        layer_claims.push(SgdLayerClaims {
            grad_x3: grad_x3_claim, a: attn_c.x, x2: mlp_c.x, p: attn_c.p,
            attn_masters: [attn_c.master_q, attn_c.master_k, attn_c.master_v, attn_c.master_o],
            mlp_masters: [mlp_c.master_gate, mlp_c.master_up, mlp_c.master_down],
        });
    }
    let x_final_claim = verify_model_head_backward_ext(pcs, head_vp, &claim, transcript, &proof.head)?;
    Some(ModelSgdSpineClaims { layers: layer_claims, x_final: x_final_claim })
}

// ===========================================================================
// FULL-MODEL SGD STEP (the whole model, including embedding + head weights). The
// spine above updates the per-layer weights and opens W_unemb as a committed
// anchor without updating it, and is driven from an external grad_x0. This wraps
// it into ONE proven step that also UPDATES the embedding table and the head:
//   embed scatter (E' → E master, PRODUCES grad_x0)
//     → per-layer block-backward-SGD chain (grad_x0 → … → grad_x_final)
//       → head-backward-SGD (grad_x_final + W_unemb' → x_final + W_unemb master)
// grad_x0 is never committed — it is produced by the embed scatter (pinned to the
// committed embedding master) and consumed by layer 0. Every weight in the model
// (embedding + 7·L layer masters + W_unemb) is updated and opens as an anchor; the
// only committed activations are the per-layer P and x_final. Single-head /
// clean-diamond level (the GQA + faithful units are drop-in; tied embed==unembed
// is the documented follow-up).
// ===========================================================================

pub struct ModelFullSgdProofExt {
    pub embed: ModelEmbedScatterProofExt,
    pub layers: Vec<SgdLayerProofExt>,
    pub head: ModelHeadBwdSgdProofExt,
}

pub struct ModelFullSgdClaims {
    pub emb_master: EvalClaim<E>,
    pub layers: Vec<SgdLayerClaims>,
    pub x_final: EvalClaim<E>,
    /// #19 fused: W_unemb master claims (bwd + fwd fp8 points + the SGD point).
    pub wunemb_master: Vec<EvalClaim<E>>,
}

/// One layer of the whole-model SGD spine: the attention block-backward-SGD +
/// residual m-claim split + the MLP block-backward-SGD, consuming the incoming
/// grad_x3 claim and returning this layer's claims, its proof, and the outgoing
/// grad_x3 claim for the next layer. Extracted so the collecting and STREAMING
/// drivers share one body (the O(n) reveal buffers live in the returned proof).
#[allow(clippy::too_many_arguments)]
fn prove_sgd_layer_ext(
    pcs: &LigeroPcs,
    lw: &SgdLayerWitness<'_>,
    ww: &SgdLayerWeights<'_>,
    pr: &SgdLayerPrime<'_>,
    claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (SgdLayerClaims, SgdLayerProofExt, EvalClaim<E>) {
    let (ns, nm) = (lw.n_s_vars, lw.n_model_vars);
    let attn_reveal = eval_base_at_ext(lw.grad_x_attn, &claim.point);
    transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&attn_reveal));
    let gx_attn = EvalClaim { point: claim.point.clone(), value: attn_reveal };
    let gx2_a = EvalClaim { point: claim.point.clone(), value: claim.value - attn_reveal };
    let (attn_c, attn_p) = prove_attn_bwd_sgd_ext(lw.attn, ww.attn, &gx_attn, pr.wq, pr.wk, pr.wv, pr.wo, transcript);
    let (grad_x2_claim, x2_batch) = prove_batch_two_ext(
        lw.grad_x2, ns + nm, &gx2_a.point, gx2_a.value, &attn_c.grad_out.point, attn_c.grad_out.value, transcript,
    );
    let mlp_reveal = eval_base_at_ext(lw.grad_x_mlp, &grad_x2_claim.point);
    transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&mlp_reveal));
    let gx_mlp = EvalClaim { point: grad_x2_claim.point.clone(), value: mlp_reveal };
    let gx3_a = EvalClaim { point: grad_x2_claim.point.clone(), value: grad_x2_claim.value - mlp_reveal };
    let (mlp_c, mlp_p) = prove_mlp_bwd_sgd_ext(pcs, lw.mlp, ww.mlp, &gx_mlp, pr.wgate, pr.wup, pr.wdown, transcript);
    let (grad_x3_claim, x3_batch) = prove_batch_two_ext(
        lw.grad_x3, ns + nm, &gx3_a.point, gx3_a.value, &mlp_c.grad_out.point, mlp_c.grad_out.value, transcript,
    );
    let layer_claims = SgdLayerClaims {
        grad_x3: grad_x3_claim.clone(), a: attn_c.x, x2: mlp_c.x, p: attn_c.p,
        attn_masters: [attn_c.master_q, attn_c.master_k, attn_c.master_v, attn_c.master_o],
        mlp_masters: [mlp_c.master_gate, mlp_c.master_up, mlp_c.master_down],
    };
    let layer_proof = SgdLayerProofExt { attn_reveal, attn: attn_p, x2_batch, mlp_reveal, mlp: mlp_p, x3_batch };
    (layer_claims, layer_proof, grad_x3_claim)
}

/// STREAMING whole-model SGD prover (Tier-1 peak-break). Identical proof to
/// `prove_model_full_sgd_ext`, but each layer's proof — which holds the O(n)
/// cast-reveal buffers — is handed to `on_layer` the instant it's built and then
/// dropped, so the prover never accumulates all layers at once. This turns the
/// prover's peak memory from Σ-over-all-layers reveals down to ONE layer's,
/// which is what lets a large model's proven training step fit in host RAM. The
/// sink may serialize the layer to disk, verify it immediately, or (for a
/// prove-only measurement) discard it. Only the SMALL per-layer claims and the
/// embed/head proofs are retained + returned. The transcript and algorithm are
/// unchanged — verification is already sequential per-layer.
#[allow(clippy::too_many_arguments)]
pub fn prove_model_full_sgd_ext_streaming(
    pcs: &LigeroPcs,
    embed_wit: &ModelEmbedScatterWitness<'_>,
    emb_prime_claim: &EvalClaim<E>,
    layer_wits: &[SgdLayerWitness<'_>],
    layer_ws: &[SgdLayerWeights<'_>],
    layer_primes: &[SgdLayerPrime<'_>],
    head_wit: &ModelHeadBwdSgdWitness<'_>,
    wunemb_prime_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    on_layer: &mut dyn FnMut(usize, SgdLayerProofExt),
) -> (ModelFullSgdClaims, ModelEmbedScatterProofExt, ModelHeadBwdSgdProofExt) {
    // Embedding scatter produces the driving grad_x0 claim.
    let (emb_master, mut claim, _onehot, embed) = prove_model_embed_scatter_ext(embed_wit, emb_prime_claim, transcript);
    let mut layer_claims = Vec::with_capacity(layer_wits.len());
    for i in 0..layer_wits.len() {
        let (lc, lp, next) = prove_sgd_layer_ext(pcs, &layer_wits[i], &layer_ws[i], &layer_primes[i], &claim, transcript);
        claim = next;
        layer_claims.push(lc);
        on_layer(i, lp); // sink consumes + drops; the reveal buffers do not accumulate
    }
    let (x_final_claim, wunemb_master, head) = prove_model_head_bwd_sgd_ext(head_wit, &claim, wunemb_prime_claim, transcript);
    (ModelFullSgdClaims { emb_master, layers: layer_claims, x_final: x_final_claim, wunemb_master }, embed, head)
}

/// Prover: reduce the embedding + every layer + the head UPDATED-master claims into
/// one whole-model proven SGD step. Driven from E' + every layer's W' + W_unemb'.
/// Thin collecting wrapper over [`prove_model_full_sgd_ext_streaming`] (retains
/// every layer proof in memory — see the streaming variant to bound the peak).
#[allow(clippy::too_many_arguments)]
pub fn prove_model_full_sgd_ext(
    pcs: &LigeroPcs,
    embed_wit: &ModelEmbedScatterWitness<'_>,
    emb_prime_claim: &EvalClaim<E>,
    layer_wits: &[SgdLayerWitness<'_>],
    layer_ws: &[SgdLayerWeights<'_>],
    layer_primes: &[SgdLayerPrime<'_>],
    head_wit: &ModelHeadBwdSgdWitness<'_>,
    wunemb_prime_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (ModelFullSgdClaims, ModelFullSgdProofExt) {
    let mut layer_proofs = Vec::with_capacity(layer_wits.len());
    let (claims, embed, head) = prove_model_full_sgd_ext_streaming(
        pcs, embed_wit, emb_prime_claim, layer_wits, layer_ws, layer_primes, head_wit, wunemb_prime_claim, transcript,
        &mut |_, lp| layer_proofs.push(lp),
    );
    (claims, ModelFullSgdProofExt { embed, layers: layer_proofs, head })
}

/// Verifier for `prove_model_full_sgd_ext`.
#[allow(clippy::too_many_arguments)]
pub fn verify_model_full_sgd_ext(
    pcs: &LigeroPcs,
    embed_vp: &ModelEmbedScatterVerify<'_>,
    emb_prime_claim: &EvalClaim<E>,
    layer_vps: &[SgdLayerVerify<'_>],
    layer_primes: &[SgdLayerPrime<'_>],
    head_vp: &ModelHeadBwdSgdVerify<'_>,
    wunemb_prime_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &ModelFullSgdProofExt,
) -> Option<ModelFullSgdClaims> {
    if proof.layers.len() != layer_vps.len() {
        return None;
    }
    // ROUND 11: the loss's targets and the scatter's targets are the SAME tokens.
    // Nothing else in the composition says so — the gradient chain between the
    // head and the embedding carries no labels — so a step could take its loss
    // against token `t` and write the resulting gradient into token `t'`'s
    // embedding row. This is the only place that holds both, so it goes here.
    //
    // ONE identity, deliberately: `resident::model::train_sound::TrainStepPublic`
    // has a single `token_ids` field feeding both the head (`:4223`) and the
    // scatter (`:2980`), so "the step trained on these tokens" is ONE statement
    // in this system, and the equality is how the host family says the same
    // thing. A trainer with SHIFTED next-token targets would want
    // `embed_ids[i + 1] == head_ids[i]` instead; that shift is not modelled
    // anywhere in this repository today (see REDTEAM_ROUND11.md), and changing
    // the statement to carry it is a product decision, not a red-team fix.
    if embed_vp.token_ids != head_vp.token_ids {
        return None;
    }
    let (emb_master, mut claim) = verify_model_embed_scatter_ext(embed_vp, emb_prime_claim, transcript, &proof.embed)?;
    let mut layer_claims = Vec::with_capacity(layer_vps.len());
    for i in 0..layer_vps.len() {
        let vp = &layer_vps[i];
        let pr = &layer_primes[i];
        let lp = &proof.layers[i];
        let (ns, nm) = (vp.n_s_vars, vp.n_model_vars);
        transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&lp.attn_reveal));
        let gx_attn = EvalClaim { point: claim.point.clone(), value: lp.attn_reveal };
        let gx2_a = EvalClaim { point: claim.point.clone(), value: claim.value - lp.attn_reveal };
        let attn_c = verify_attn_bwd_sgd_ext(&vp.attn, &gx_attn, pr.wq, pr.wk, pr.wv, pr.wo, transcript, &lp.attn)?;
        let grad_x2_claim = verify_batch_two_ext(ns + nm, &gx2_a.point, gx2_a.value, &attn_c.grad_out.point, attn_c.grad_out.value, transcript, &lp.x2_batch)?;
        transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&lp.mlp_reveal));
        let gx_mlp = EvalClaim { point: grad_x2_claim.point.clone(), value: lp.mlp_reveal };
        let gx3_a = EvalClaim { point: grad_x2_claim.point.clone(), value: grad_x2_claim.value - lp.mlp_reveal };
        let mlp_c = verify_mlp_bwd_sgd_ext(pcs, &vp.mlp, &gx_mlp, pr.wgate, pr.wup, pr.wdown, transcript, &lp.mlp)?;
        let grad_x3_claim = verify_batch_two_ext(ns + nm, &gx3_a.point, gx3_a.value, &mlp_c.grad_out.point, mlp_c.grad_out.value, transcript, &lp.x3_batch)?;
        claim = grad_x3_claim.clone();
        layer_claims.push(SgdLayerClaims {
            grad_x3: grad_x3_claim, a: attn_c.x, x2: mlp_c.x, p: attn_c.p,
            attn_masters: [attn_c.master_q, attn_c.master_k, attn_c.master_v, attn_c.master_o],
            mlp_masters: [mlp_c.master_gate, mlp_c.master_up, mlp_c.master_down],
        });
    }
    let (x_final_claim, wunemb_master) = verify_model_head_bwd_sgd_ext(head_vp, &claim, wunemb_prime_claim, transcript, &proof.head)?;
    Some(ModelFullSgdClaims { emb_master, layers: layer_claims, x_final: x_final_claim, wunemb_master })
}

// ===========================================================================
// FAITHFUL + GQA FULL-MODEL SGD STEP (#12). Structurally identical to
// `prove_model_full_sgd_ext` — embed scatter → per-layer block-backward-SGD chain
// → head-backward-SGD — but each layer drives the FAITHFUL+GQA block units
// (`prove_attn_faithful_gqa_bwd_sgd_ext` #11 + `prove_mlp_faithful_bwd_sgd_ext`
// #10) instead of the clean single-head units. This is the honest-1B assembly: the
// masters/P are per-head (Wq/Wo) / per-group (Wk/Wv) vectors, the attention is
// GQA-faithful (fp8 operands, RoPE, √d, s_wo), and the MLP is faithful (fp8/bf16
// casts, faithful prod path). The embed scatter + head-backward-SGD are the model
// boundary and are precision-agnostic, so they are reused unchanged (making them
// faithful is a separate refinement). Every weight in the model — embedding +
// (4·n_q + 2·n_kv + 3)·L layer masters + W_unemb — updates and opens in one proof;
// the only committed activations are the per-layer/per-head P and x_final.
// ===========================================================================

pub struct FaithfulSgdLayerWitness<'a> {
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub attn: &'a AttnFaithfulGqaMasterSgdWitness<'a>,
    pub mlp: &'a MlpFaithfulBwdSgdWitness<'a>,
    pub grad_x_attn: &'a [B], // through-attn input grad (S×dm), attn residual split reveal
    pub grad_x2: &'a [B],     // dL/dx2 (S×dm), batched
    pub grad_x_mlp: &'a [B],  // through-mlp input grad (S×dm), mlp residual split reveal
    pub grad_x3: &'a [B],     // dL/dx3 (S×dm), batched
}

pub struct FaithfulSgdLayerWeights<'a> {
    pub attn: &'a AttnFaithfulGqaMasterWeights<'a>,
    pub mlp: &'a MlpFaithfulBwdSgdWeights<'a>,
}

/// Owned per-layer backward store: chains the faithful MLP-block backward and the
/// faithful+GQA attention-block backward with the TWO residual gradient
/// accumulations, computing the layer's whole in-field backward from the incoming
/// output gradient `grad_x3` (dL/dx3). Top-down: MLP block (grad_out = grad_x3) →
/// grad_x2 = grad_x3 + grad_x_mlp → attn block (grad_out = grad_x2) → grad_x
/// = grad_x2 + grad_x_attn (this layer's INPUT gradient, the next-lower layer's
/// incoming; grad_x0 at the bottom). The whole-model backward generator is a
/// top-down loop of these (see the multilayer test); the caller binds the sub-
/// witnesses (`attn.witness()`, `mlp.witness()`) and assembles `FaithfulSgdLayerWitness`.
pub struct FaithfulLayerBwd {
    pub attn: AttnFaithfulGqaBwd,
    pub mlp: MlpFaithfulBwd,
    pub grad_x2: Vec<B>, // dL/dx2 (= grad_x3 + grad_x_mlp)
    pub grad_x3: Vec<B>, // dL/dx3 (incoming output gradient)
    pub grad_x: Vec<B>,  // dL/d(layer input) (= grad_x2 + grad_x_attn)
}

impl FaithfulLayerBwd {
    /// Compute a layer's backward from its forward witnesses + weights + the incoming
    /// output gradient `grad_x3`. `grad_x_mlp` = `mlp.grad_x`, `grad_x_attn` =
    /// `attn.bw.grad_x`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        attn_wit: &AttnFaithfulWitness,
        attn_w: &AttnWeights<'_>,
        mlp_wit: &MlpFaithfulWitness,
        wgate_fp8: &[Fp8],
        s_gate: i32,
        wup_fp8: &[Fp8],
        s_up: i32,
        wdown_fp8: &[Fp8],
        s_down: i32,
        grad_x3: &[B],
    ) -> Self {
        let mlp = MlpFaithfulBwd::new(mlp_wit, wgate_fp8, s_gate, wup_fp8, s_up, wdown_fp8, s_down, grad_x3);
        let grad_x2: Vec<B> = (0..grad_x3.len()).map(|i| grad_x3[i] + mlp.grad_x[i]).collect();
        let attn = AttnFaithfulGqaBwd::new(attn_wit, attn_w, &grad_x2);
        let grad_x: Vec<B> = (0..grad_x2.len()).map(|i| grad_x2[i] + attn.bw.grad_x[i]).collect();
        FaithfulLayerBwd { attn, mlp, grad_x2, grad_x3: grad_x3.to_vec(), grad_x }
    }
}

/// The per-head (Wq/Wo) + per-group (Wk/Wv) attn + three MLP updated-master claims.
#[derive(Clone, Copy)]
pub struct FaithfulSgdLayerPrime<'a> {
    pub wq: &'a [EvalClaim<E>],
    pub wo: &'a [EvalClaim<E>],
    pub wk: &'a [EvalClaim<E>],
    pub wv: &'a [EvalClaim<E>],
    pub wgate: &'a EvalClaim<E>,
    pub wup: &'a EvalClaim<E>,
    pub wdown: &'a EvalClaim<E>,
}

pub struct FaithfulSgdLayerProofExt {
    pub attn_reveal: E,
    pub attn: AttnFaithfulGqaBwdSgdProofExt,
    pub x2_batch: BatchTwoProofExt,
    pub mlp_reveal: E,
    pub mlp: MlpFaithfulBwdSgdProofExt,
    pub x3_batch: BatchTwoProofExt,
}

pub struct FaithfulSgdLayerClaims {
    pub grad_x3: EvalClaim<E>,
    pub a: EvalClaim<E>,  // attn block input activation (= layer input)
    pub x2: EvalClaim<E>, // mlp block input activation
    pub p: Vec<EvalClaim<E>>, // per-q-head softmax weights
    pub attn_master_q: Vec<Vec<EvalClaim<E>>>, // per q-head claim lists (#19 fused)
    pub attn_master_o: Vec<Vec<EvalClaim<E>>>, // per q-head
    pub attn_master_k: Vec<Vec<EvalClaim<E>>>, // per kv-group
    pub attn_master_v: Vec<Vec<EvalClaim<E>>>, // per kv-group
    /// gate,up,down — each a #19-fused claim LIST (proj/fwd cast points + the
    /// SGD-split point); the committed master opens at every point.
    pub mlp_masters: [Vec<EvalClaim<E>>; 3],
}

// `FaithfulSgdLayerVerify` — the per-layer "verify params" bundle — was DELETED
// together with `verify_model_faithful_gqa_full_sgd_ext`. It existed only to feed
// that function, and every field it carried was lifted verbatim out of the
// prover's own witness structs by the caller (`rope_c: &awit.rope_c`,
// `tables: &awit.tables`, `mask: &awit.mask`, `silu_table: &mwit.table`, …).
// See the tombstone at the former verifier's site, below.

pub struct ModelFaithfulGqaFullSgdProofExt {
    pub embed: ModelEmbedScatterProofExt,
    pub layers: Vec<FaithfulSgdLayerProofExt>,
    pub head: ModelHeadBwdSgdProofExt,
}

pub struct ModelFaithfulGqaFullSgdClaims {
    pub emb_master: EvalClaim<E>,
    pub layers: Vec<FaithfulSgdLayerClaims>,
    pub x_final: EvalClaim<E>,
    /// #19 fused: W_unemb master claims (bwd + fwd fp8 points + the SGD point).
    pub wunemb_master: Vec<EvalClaim<E>>,
}

/// One faithful+GQA layer of the whole-model SGD spine — extracted so the
/// collecting and STREAMING drivers share one body (the O(n) reveal buffers live
/// in the returned `FaithfulSgdLayerProofExt`). Consumes the incoming grad_x3
/// claim, returns this layer's claims + proof + the outgoing grad_x3 claim.
fn prove_faithful_gqa_sgd_layer_ext(
    lw: &FaithfulSgdLayerWitness<'_>,
    ww: &FaithfulSgdLayerWeights<'_>,
    pr: &FaithfulSgdLayerPrime<'_>,
    claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (FaithfulSgdLayerClaims, FaithfulSgdLayerProofExt, EvalClaim<E>) {
    let (ns, nm) = (lw.n_s_vars, lw.n_model_vars);
    // attn residual split: grad_a = dL/dx2 + grad_x_attn.
    let attn_reveal = eval_base_at_ext(lw.grad_x_attn, &claim.point);
    transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&attn_reveal));
    let gx_attn = EvalClaim { point: claim.point.clone(), value: attn_reveal };
    let gx2_a = EvalClaim { point: claim.point.clone(), value: claim.value - attn_reveal };
    let (attn_c, attn_p) = crate::profile::timed_cpu("train.attn", || {
        prove_attn_faithful_gqa_bwd_sgd_ext(lw.attn, ww.attn, &gx_attn, pr.wq, pr.wo, pr.wk, pr.wv, transcript)
    });
    let (grad_x2_claim, x2_batch) = prove_batch_two_ext(
        lw.grad_x2, ns + nm, &gx2_a.point, gx2_a.value, &attn_c.grad_out.point, attn_c.grad_out.value, transcript,
    );
    // mlp residual split: dL/dx2 = dL/dx3 + grad_x_mlp.
    let mlp_reveal = eval_base_at_ext(lw.grad_x_mlp, &grad_x2_claim.point);
    transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&mlp_reveal));
    let gx_mlp = EvalClaim { point: grad_x2_claim.point.clone(), value: mlp_reveal };
    let gx3_a = EvalClaim { point: grad_x2_claim.point.clone(), value: grad_x2_claim.value - mlp_reveal };
    let (mlp_c, mlp_p) = crate::profile::timed_cpu("train.mlp", || {
        prove_mlp_faithful_bwd_sgd_ext(lw.mlp, ww.mlp, &gx_mlp, pr.wgate, pr.wup, pr.wdown, transcript)
    });
    let (grad_x3_claim, x3_batch) = prove_batch_two_ext(
        lw.grad_x3, ns + nm, &gx3_a.point, gx3_a.value, &mlp_c.grad_out.point, mlp_c.grad_out.value, transcript,
    );
    let layer_claims = FaithfulSgdLayerClaims {
        grad_x3: grad_x3_claim.clone(), a: attn_c.x, x2: mlp_c.x, p: attn_c.p,
        attn_master_q: attn_c.master_q, attn_master_o: attn_c.master_o, attn_master_k: attn_c.master_k,
        attn_master_v: attn_c.master_v,
        mlp_masters: [mlp_c.master_gate, mlp_c.master_up, mlp_c.master_down],
    };
    let layer_proof = FaithfulSgdLayerProofExt { attn_reveal, attn: attn_p, x2_batch, mlp_reveal, mlp: mlp_p, x3_batch };
    (layer_claims, layer_proof, grad_x3_claim)
}

/// STREAMING faithful+GQA whole-model SGD prover (Tier-1 peak-break). Identical
/// proof to `prove_model_faithful_gqa_full_sgd_ext`, but each layer's proof (which
/// holds the O(n) cast-reveal buffers) is handed to `on_layer` the instant it is
/// built and then dropped — so the prover's peak memory is ONE layer's reveals,
/// not Σ-over-all-layers. This is what lets L=16 (and 8B) fit under the box's
/// host-RAM cap (measured: the collecting path peaks 49.8 GB at L=8 → L=16 OOMs
/// the 57 GB cap). The sink may serialize the layer to disk or discard it (a
/// prove-only run). Only the small per-layer claims + embed/head proofs are kept.
#[allow(clippy::too_many_arguments)]
pub fn prove_model_faithful_gqa_full_sgd_ext_streaming(
    embed_wit: &ModelEmbedScatterWitness<'_>,
    emb_prime_claim: &EvalClaim<E>,
    layer_wits: &[FaithfulSgdLayerWitness<'_>],
    layer_ws: &[FaithfulSgdLayerWeights<'_>],
    layer_primes: &[FaithfulSgdLayerPrime<'_>],
    head_wit: &ModelHeadBwdSgdWitness<'_>,
    wunemb_prime_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    on_layer: &mut dyn FnMut(usize, FaithfulSgdLayerProofExt),
) -> (ModelFaithfulGqaFullSgdClaims, ModelEmbedScatterProofExt, ModelHeadBwdSgdProofExt) {
    let (emb_master, mut claim, _onehot, embed) =
        crate::profile::timed_cpu("train.embed", || prove_model_embed_scatter_ext(embed_wit, emb_prime_claim, transcript));
    let mut layer_claims = Vec::with_capacity(layer_wits.len());
    for i in 0..layer_wits.len() {
        let (lc, lp, next) =
            prove_faithful_gqa_sgd_layer_ext(&layer_wits[i], &layer_ws[i], &layer_primes[i], &claim, transcript);
        claim = next;
        layer_claims.push(lc);
        on_layer(i, lp); // sink consumes + drops; the reveal buffers do not accumulate
    }
    let (x_final_claim, wunemb_master, head) = crate::profile::timed_cpu("train.head", || {
        prove_model_head_bwd_sgd_ext(head_wit, &claim, wunemb_prime_claim, transcript)
    });
    (
        ModelFaithfulGqaFullSgdClaims { emb_master, layers: layer_claims, x_final: x_final_claim, wunemb_master },
        embed,
        head,
    )
}

/// Prover: the whole faithful+GQA model SGD step. Driven from E' + every layer's
/// per-head/group W' + W_unemb'. Thin collecting wrapper over the streaming
/// variant (retains every layer proof — use the streaming prover to bound peak).
#[allow(clippy::too_many_arguments)]
pub fn prove_model_faithful_gqa_full_sgd_ext(
    pcs: &LigeroPcs,
    embed_wit: &ModelEmbedScatterWitness<'_>,
    emb_prime_claim: &EvalClaim<E>,
    layer_wits: &[FaithfulSgdLayerWitness<'_>],
    layer_ws: &[FaithfulSgdLayerWeights<'_>],
    layer_primes: &[FaithfulSgdLayerPrime<'_>],
    head_wit: &ModelHeadBwdSgdWitness<'_>,
    wunemb_prime_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (ModelFaithfulGqaFullSgdClaims, ModelFaithfulGqaFullSgdProofExt) {
    let _ = pcs;
    let mut layer_proofs = Vec::with_capacity(layer_wits.len());
    let (claims, embed, head) = prove_model_faithful_gqa_full_sgd_ext_streaming(
        embed_wit, emb_prime_claim, layer_wits, layer_ws, layer_primes, head_wit, wunemb_prime_claim, transcript,
        &mut |_, lp| layer_proofs.push(lp),
    );
    (claims, ModelFaithfulGqaFullSgdProofExt { embed, layers: layer_proofs, head })
}

// ===========================================================================
// BATCHED (data-parallel) WHOLE-MODEL SGD STEP (#19/#20). The EXACT analog of a
// real training step over B sequences: the fp32 masters are cast to fp8 ONCE,
// all B sequences run forward+backward against the SAME fp8 weights, every
// weight-gradient SUMS into ONE update, and each master opens once at the union
// of the B sequences' fp8-view points + the shared SGD point. So the weight-side
// work (all master casts + all SGD anchors) is paid ONCE regardless of B while
// the per-sequence activation chain repeats B times — the exact batch economy a
// real prover sees, MEASURED not projected. B=1 reproduces the single-sequence
// spine's claims. Built on the batched block provers (attn/mlp) + batched head +
// batched embed scatter.
// ===========================================================================

/// Per-sequence layer witnesses (contiguous across the batch) + shared weights.
pub struct FaithfulSgdLayerBatchedWitness<'a> {
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub attn: &'a [AttnFaithfulGqaMasterSgdWitness<'a>], // per-seq
    pub mlp: &'a [MlpFaithfulBwdSgdWitness<'a>],          // per-seq
    pub grad_x_attn: &'a [&'a [B]],                       // per-seq attn residual reveal
    pub grad_x2: &'a [&'a [B]],                           // per-seq dL/dx2
    pub grad_x_mlp: &'a [&'a [B]],                        // per-seq mlp residual reveal
    pub grad_x3: &'a [&'a [B]],                           // per-seq dL/dx3
}

pub struct FaithfulSgdLayerBatchedProofExt {
    pub attn_reveal: Vec<E>, // per-seq
    pub attn: AttnFaithfulGqaBwdSgdBatchedProofExt,
    pub x2_batch: Vec<BatchTwoProofExt>, // per-seq
    pub mlp_reveal: Vec<E>,  // per-seq
    pub mlp: MlpFaithfulBwdSgdBatchedProofExt,
    pub x3_batch: Vec<BatchTwoProofExt>, // per-seq
}

pub struct FaithfulSgdLayerBatchedClaims {
    pub grad_x3: Vec<EvalClaim<E>>, // per-seq
    pub a: Vec<EvalClaim<E>>,       // per-seq attn block input
    pub x2: Vec<EvalClaim<E>>,      // per-seq mlp block input
    pub p: Vec<Vec<EvalClaim<E>>>,  // per-seq, then per q-head
    // shared master lists (span the batch: per-head/group #19-fused, len 2B+1/B+1):
    pub attn_master_q: Vec<Vec<EvalClaim<E>>>,
    pub attn_master_o: Vec<Vec<EvalClaim<E>>>,
    pub attn_master_k: Vec<Vec<EvalClaim<E>>>,
    pub attn_master_v: Vec<Vec<EvalClaim<E>>>,
    pub mlp_masters: [Vec<EvalClaim<E>>; 3],
}

/// One batched layer of the spine: per-seq attn residual split → batched attn
/// block → per-seq grad_x2 batch → per-seq mlp residual split → batched mlp block
/// → per-seq grad_x3 batch. Consumes B incoming claims, returns B outgoing claims
/// + this layer's batched claims/proof.
fn prove_faithful_gqa_sgd_layer_batched_ext(
    lw: &FaithfulSgdLayerBatchedWitness<'_>,
    ww: &FaithfulSgdLayerWeights<'_>,
    pr: &FaithfulSgdLayerPrime<'_>,
    claims: &[EvalClaim<E>],
    transcript: &mut Transcript,
) -> (FaithfulSgdLayerBatchedClaims, FaithfulSgdLayerBatchedProofExt, Vec<EvalClaim<E>>) {
    let (ns, nm) = (lw.n_s_vars, lw.n_model_vars);
    let bsz = lw.attn.len();
    // 1. per-seq attn residual split.
    let mut attn_reveal = Vec::with_capacity(bsz);
    let mut gx_attn = Vec::with_capacity(bsz);
    let mut gx2_a = Vec::with_capacity(bsz);
    for i in 0..bsz {
        let r = eval_base_at_ext(lw.grad_x_attn[i], &claims[i].point);
        transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&r));
        attn_reveal.push(r);
        gx_attn.push(EvalClaim { point: claims[i].point.clone(), value: r });
        gx2_a.push(EvalClaim { point: claims[i].point.clone(), value: claims[i].value - r });
    }
    // 2. batched attn block.
    let (attn_c, attn_p) = crate::profile::timed_cpu("train.attn", || {
        prove_attn_faithful_gqa_bwd_sgd_batched_ext(lw.attn, ww.attn, &gx_attn, pr.wq, pr.wo, pr.wk, pr.wv, transcript)
    });
    // 3. per-seq grad_x2 batch.
    let mut grad_x2 = Vec::with_capacity(bsz);
    let mut x2_batch = Vec::with_capacity(bsz);
    for i in 0..bsz {
        let (c, b) = prove_batch_two_ext(
            lw.grad_x2[i], ns + nm, &gx2_a[i].point, gx2_a[i].value, &attn_c.grad_out[i].point, attn_c.grad_out[i].value, transcript,
        );
        grad_x2.push(c);
        x2_batch.push(b);
    }
    // 4. per-seq mlp residual split.
    let mut mlp_reveal = Vec::with_capacity(bsz);
    let mut gx_mlp = Vec::with_capacity(bsz);
    let mut gx3_a = Vec::with_capacity(bsz);
    for i in 0..bsz {
        let r = eval_base_at_ext(lw.grad_x_mlp[i], &grad_x2[i].point);
        transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&r));
        mlp_reveal.push(r);
        gx_mlp.push(EvalClaim { point: grad_x2[i].point.clone(), value: r });
        gx3_a.push(EvalClaim { point: grad_x2[i].point.clone(), value: grad_x2[i].value - r });
    }
    // 5. batched mlp block.
    let (mlp_c, mlp_p) = crate::profile::timed_cpu("train.mlp", || {
        prove_mlp_faithful_bwd_sgd_batched_ext(lw.mlp, ww.mlp, &gx_mlp, pr.wgate, pr.wup, pr.wdown, transcript)
    });
    // 6. per-seq grad_x3 batch.
    let mut grad_x3 = Vec::with_capacity(bsz);
    let mut x3_batch = Vec::with_capacity(bsz);
    for i in 0..bsz {
        let (c, b) = prove_batch_two_ext(
            lw.grad_x3[i], ns + nm, &gx3_a[i].point, gx3_a[i].value, &mlp_c.grad_out[i].point, mlp_c.grad_out[i].value, transcript,
        );
        grad_x3.push(c);
        x3_batch.push(b);
    }
    let claims_out = FaithfulSgdLayerBatchedClaims {
        grad_x3: grad_x3.clone(), a: attn_c.x, x2: mlp_c.x, p: attn_c.p,
        attn_master_q: attn_c.master_q, attn_master_o: attn_c.master_o, attn_master_k: attn_c.master_k, attn_master_v: attn_c.master_v,
        mlp_masters: [mlp_c.master_gate, mlp_c.master_up, mlp_c.master_down],
    };
    let proof = FaithfulSgdLayerBatchedProofExt { attn_reveal, attn: attn_p, x2_batch, mlp_reveal, mlp: mlp_p, x3_batch };
    (claims_out, proof, grad_x3)
}

pub struct ModelFaithfulGqaFullSgdBatchedProofExt {
    pub embed: ModelEmbedScatterBatchedProofExt,
    pub layers: Vec<FaithfulSgdLayerBatchedProofExt>,
    pub head: ModelHeadBwdSgdBatchedProofExt,
}

pub struct ModelFaithfulGqaFullSgdBatchedClaims {
    pub emb_master: EvalClaim<E>,
    pub layers: Vec<FaithfulSgdLayerBatchedClaims>,
    pub x_final: Vec<EvalClaim<E>>, // per-seq
    pub wunemb_master: Vec<EvalClaim<E>>,
}

/// Prover: the batched whole-model SGD step over B sequences. Embed scatter and
/// head share their weight updates (E, W_unemb) across the batch; each layer is a
/// batched block. `embed_wits`/`head_wits` are per-seq; `layer_wits[l]` is layer
/// l's batched witness; the masters (via `emb_prime`, `layer_primes`, `wunemb_
/// prime`) are shared post-update claims about master' = master − lr·Σ_b grad_b.
#[allow(clippy::too_many_arguments)]
pub fn prove_model_faithful_gqa_full_sgd_batched_ext(
    embed_wits: &[ModelEmbedScatterWitness<'_>],
    emb_prime_claim: &EvalClaim<E>,
    lr: B,
    layer_wits: &[FaithfulSgdLayerBatchedWitness<'_>],
    layer_ws: &[FaithfulSgdLayerWeights<'_>],
    layer_primes: &[FaithfulSgdLayerPrime<'_>],
    head_wits: &[ModelHeadBwdSgdWitness<'_>],
    wunemb_prime_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (ModelFaithfulGqaFullSgdBatchedClaims, ModelFaithfulGqaFullSgdBatchedProofExt) {
    // Task #6: when ZKML_BATCH_REVEAL is set (and no batch was already installed
    // by a caller, e.g. the equivalence gate), self-harvest every cast reveal in
    // prove-order and precompute ONE digest batch for the whole step, so the cast
    // absorbs below pop precomputed digests instead of launching a per-cast hash.
    // Byte-identical (gated); a no-op when the flag is off (the default).
    let self_batch = crate::resident::spine::reveal::batch_reveal_enabled() && !crate::resident::spine::reveal::batch_installed();
    if self_batch {
        let walked = crate::profile::timed("reveal.harvest", || {
            harvest_faithful_gqa_full_sgd_batched(layer_wits, layer_ws, head_wits)
        });
        let batch = crate::profile::timed("reveal.batch_hash", || crate::resident::spine::reveal::batch_from_recorded(&walked));
        crate::resident::spine::reveal::install_batch(batch);
    }
    let (emb_master, mut claims, _onehots, embed) = crate::profile::timed_cpu("train.embed", || {
        prove_model_embed_scatter_batched_ext(embed_wits, emb_prime_claim, lr, transcript)
    });
    let mut layer_claims = Vec::with_capacity(layer_wits.len());
    let mut layer_proofs = Vec::with_capacity(layer_wits.len());
    for i in 0..layer_wits.len() {
        let (lc, lp, next) =
            prove_faithful_gqa_sgd_layer_batched_ext(&layer_wits[i], &layer_ws[i], &layer_primes[i], &claims, transcript);
        claims = next;
        layer_claims.push(lc);
        layer_proofs.push(lp);
    }
    let (x_final, wunemb_master, head) = crate::profile::timed_cpu("train.head", || {
        prove_model_head_bwd_sgd_batched_ext(head_wits, &claims, wunemb_prime_claim, transcript)
    });
    if self_batch {
        // Every harvested cast must have been popped exactly once (a mismatch is a
        // harvest/prove order bug); clear the thread-local for the next step.
        let b = crate::resident::spine::reveal::take_batch();
        debug_assert!(b.map(|x| x.is_exhausted()).unwrap_or(false), "batched reveal: not fully consumed — harvest/prove cast order disagree");
    }
    (
        ModelFaithfulGqaFullSgdBatchedClaims { emb_master, layers: layer_claims, x_final, wunemb_master },
        ModelFaithfulGqaFullSgdBatchedProofExt { embed, layers: layer_proofs, head },
    )
}

/// Task #6 batched-reveal HARVEST for the PRODUCTION 1B path: emit every cast
/// reveal of `prove_model_faithful_gqa_full_sgd_batched_ext` in EXACT prove-order
/// (embed = none → per layer: attn block casts then mlp block casts → head =
/// one shared W_unemb master cast), WITHOUT running the prove. Feeds
/// `resident::spine::reveal::RevealBatch::precompute` / `batch_from_recorded` so the
/// batched prove pops precomputed digests instead of launching a per-cast hash.
/// Byte-identical to the recording harvest (gated by the whole-proof equivalence
/// test), which is the correctness anchor for this hand-mirrored walk.
pub fn harvest_faithful_gqa_full_sgd_batched(
    layer_wits: &[FaithfulSgdLayerBatchedWitness<'_>],
    layer_ws: &[FaithfulSgdLayerWeights<'_>],
    head_wits: &[ModelHeadBwdSgdWitness<'_>],
) -> Vec<(Vec<u8>, usize)> {
    let mut out = Vec::new();
    // Embed scatter contributes NO cast reveals.
    for l in 0..layer_wits.len() {
        crate::stark::attn::faithful_ext::harvest_attn_faithful_gqa_bwd_sgd_batched(layer_wits[l].attn, layer_ws[l].attn, &mut out);
        crate::stark::mlp::backward_ext::harvest_mlp_faithful_bwd_sgd_batched(layer_wits[l].mlp, layer_ws[l].mlp, &mut out);
    }
    // Head: one shared W_unemb master cast (fires once, after all layers).
    let hw = &head_wits[0];
    out.push(crate::cast::harvest_chained_reveal::<Fp8>(hw.master_unemb, hw.wunemb_fp8, hw.master_frac));
    out
}

/// Per-sequence layer verify params (contiguous across the batch).
pub struct FaithfulSgdLayerBatchedVerify<'a> {
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub attn: &'a [AttnFaithfulGqaMasterSgdVerify<'a>], // per-seq
    pub mlp: &'a [MlpFaithfulBwdSgdVerify<'a>],          // per-seq
}

/// Verifier for the batched whole-model SGD step.
#[allow(clippy::too_many_arguments)]
pub fn verify_model_faithful_gqa_full_sgd_batched_ext(
    embed_vp: &ModelEmbedScatterVerify<'_>,
    emb_prime_claim: &EvalClaim<E>,
    lr: B,
    layer_vps: &[FaithfulSgdLayerBatchedVerify<'_>],
    layer_primes: &[FaithfulSgdLayerPrime<'_>],
    head_vps: &[ModelHeadBwdSgdVerify<'_>],
    wunemb_prime_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &ModelFaithfulGqaFullSgdBatchedProofExt,
) -> Option<ModelFaithfulGqaFullSgdBatchedClaims> {
    if proof.layers.len() != layer_vps.len() {
        return None;
    }
    // ROUND 11: per-sequence, the scatter's targets ARE the loss's targets —
    // taken from the head, not accepted as a separate parameter. This used to be
    // an `onehots: &[&[B]]` argument: a per-sequence indicator matrix bound to
    // nothing, so sequence `b`'s gradient could be scattered into any rows at all.
    // `embed_vp.token_ids` stays as the seq-0 declaration the arity checks use.
    let ids: Vec<&[usize]> = head_vps.iter().map(|h| h.token_ids).collect();
    if head_vps.is_empty() || ids[0] != embed_vp.token_ids {
        return None;
    }
    let (emb_master, mut claims) =
        verify_model_embed_scatter_batched_ext(embed_vp, &ids, emb_prime_claim, lr, transcript, &proof.embed)?;
    let bsz = claims.len();
    let mut layer_claims = Vec::with_capacity(layer_vps.len());
    for i in 0..layer_vps.len() {
        let vp = &layer_vps[i];
        let pr = &layer_primes[i];
        let lp = &proof.layers[i];
        let (ns, nm) = (vp.n_s_vars, vp.n_model_vars);
        // RT8: `attn_reveal` was the only one of the FOUR per-sequence proof
        // vectors this loop indexes that was arity-checked, so an empty
        // `x2_batch` index-PANICKED the verifier — after the attention
        // sub-verifier had already run to completion. Measured, then closed.
        if lp.attn_reveal.len() != bsz
            || lp.mlp_reveal.len() != bsz
            || lp.x2_batch.len() != bsz
            || lp.x3_batch.len() != bsz
        {
            return None;
        }
        // per-seq attn residual split.
        let mut gx_attn = Vec::with_capacity(bsz);
        let mut gx2_a = Vec::with_capacity(bsz);
        for b in 0..bsz {
            transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&lp.attn_reveal[b]));
            gx_attn.push(EvalClaim { point: claims[b].point.clone(), value: lp.attn_reveal[b] });
            gx2_a.push(EvalClaim { point: claims[b].point.clone(), value: claims[b].value - lp.attn_reveal[b] });
        }
        let attn_c = verify_attn_faithful_gqa_bwd_sgd_batched_ext(vp.attn, &gx_attn, pr.wq, pr.wo, pr.wk, pr.wv, transcript, &lp.attn)?;
        let mut grad_x2 = Vec::with_capacity(bsz);
        for b in 0..bsz {
            grad_x2.push(verify_batch_two_ext(ns + nm, &gx2_a[b].point, gx2_a[b].value, &attn_c.grad_out[b].point, attn_c.grad_out[b].value, transcript, &lp.x2_batch[b])?);
        }
        // per-seq mlp residual split.
        let mut gx_mlp = Vec::with_capacity(bsz);
        let mut gx3_a = Vec::with_capacity(bsz);
        for b in 0..bsz {
            transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&lp.mlp_reveal[b]));
            gx_mlp.push(EvalClaim { point: grad_x2[b].point.clone(), value: lp.mlp_reveal[b] });
            gx3_a.push(EvalClaim { point: grad_x2[b].point.clone(), value: grad_x2[b].value - lp.mlp_reveal[b] });
        }
        let mlp_c = verify_mlp_faithful_bwd_sgd_batched_ext(vp.mlp, &gx_mlp, pr.wgate, pr.wup, pr.wdown, transcript, &lp.mlp)?;
        let mut grad_x3 = Vec::with_capacity(bsz);
        for b in 0..bsz {
            grad_x3.push(verify_batch_two_ext(ns + nm, &gx3_a[b].point, gx3_a[b].value, &mlp_c.grad_out[b].point, mlp_c.grad_out[b].value, transcript, &lp.x3_batch[b])?);
        }
        claims = grad_x3.clone();
        layer_claims.push(FaithfulSgdLayerBatchedClaims {
            grad_x3, a: attn_c.x, x2: mlp_c.x, p: attn_c.p,
            attn_master_q: attn_c.master_q, attn_master_o: attn_c.master_o, attn_master_k: attn_c.master_k, attn_master_v: attn_c.master_v,
            mlp_masters: [mlp_c.master_gate, mlp_c.master_up, mlp_c.master_down],
        });
    }
    let (x_final, wunemb_master) =
        verify_model_head_bwd_sgd_batched_ext(head_vps, &claims, wunemb_prime_claim, transcript, &proof.head)?;
    Some(ModelFaithfulGqaFullSgdBatchedClaims { emb_master, layers: layer_claims, x_final, wunemb_master })
}

// ---------------------------------------------------------------------------
// WHOLE-MODEL T-STEP AMORTIZATION (#4) — the claim-flattening seam. A single
// faithful SGD step yields per-weight master CLAIM LISTS (the #19 fused points);
// prove-only reduces the forward/backward but does NOT commit or open the master
// weights. Over a T-step run each master evolves master_t = master_0 − lr·Σ_{s<t}
// grad_s, and the step-t claims are about master_t. This seam collects the run's
// per-step whole-model claims, flattens them into the prefix-chain reducer's
// [weight][step][fused] shape (canonical weight order below), and reduces EVERY
// claim to the ONE committed master_0 — so the run commits each master ONCE (W
// commits, not W·T). That is the amortization lever: it removes the per-step
// master-COMMIT tax (the ~2 s/step 1B weight commit that a per-step-recommit
// prover pays), NOT the per-step reduction (which prove-only already measures)
// nor the per-step master OPENS (each step opens master_0 at its own reduced
// points). The remaining box-scale piece is the numerical OUTER LOOP that runs
// the faithful prover T times over evolving witnesses to PRODUCE these claims;
// this seam is what that loop feeds.
// ---------------------------------------------------------------------------

/// Canonical per-weight fused-claim list for ONE faithful whole-model SGD step,
/// in the fixed weight order `[embed][per layer: q0.., o0.., k0.., v0.., gate, up,
/// down][unembed]`. The embedding contributes a single fused claim; every other
/// weight contributes its #19 fused list. This is exactly the shape the
/// prefix-chain amortization reducer consumes (one entry per committed master).
pub fn flatten_faithful_master_claims(c: &ModelFaithfulGqaFullSgdClaims) -> Vec<Vec<EvalClaim<E>>> {
    let mut out: Vec<Vec<EvalClaim<E>>> = Vec::new();
    out.push(vec![c.emb_master.clone()]); // embedding: single fused claim
    for lc in &c.layers {
        out.extend(lc.attn_master_q.iter().cloned());
        out.extend(lc.attn_master_o.iter().cloned());
        out.extend(lc.attn_master_k.iter().cloned());
        out.extend(lc.attn_master_v.iter().cloned());
        out.extend(lc.mlp_masters.iter().cloned());
    }
    out.push(c.wunemb_master.clone()); // unembedding: fused list
    out
}

pub struct ModelFaithfulMultistepAmortizedProofExt {
    pub chain: ModelSgdChainPrefixProofExt,
}

/// Whole-model T-step amortization. `step_claims[t]` is step t's faithful
/// whole-model claims (as returned by `prove_model_faithful_gqa_full_sgd_ext`);
/// `grads[w][t]` is weight w's step-t gradient in the canonical order of
/// [`flatten_faithful_master_claims`]. Flattens each step, transposes to
/// `[weight][step][fused]`, and reduces every claim to master_0 through its
/// prefix chain — committing each master ONCE across the whole run. Returns
/// `[weight][step][fused]` master_0 claims (open the one committed master_0 per
/// weight at those points).
pub fn prove_model_faithful_multistep_amortized_ext(
    step_claims: &[ModelFaithfulGqaFullSgdClaims],
    grads: &[Vec<&[B]>],
    lr: B,
    transcript: &mut Transcript,
) -> (Vec<Vec<Vec<EvalClaim<E>>>>, ModelFaithfulMultistepAmortizedProofExt) {
    let by_weight = transpose_faithful_steps(step_claims, grads.len());
    let (m0, chain) = prove_model_sgd_chain_prefix_ext(grads, lr, &by_weight, transcript);
    (m0, ModelFaithfulMultistepAmortizedProofExt { chain })
}

/// Verifier mirror.
pub fn verify_model_faithful_multistep_amortized_ext(
    step_claims: &[ModelFaithfulGqaFullSgdClaims],
    n_weights: usize,
    lr: B,
    transcript: &mut Transcript,
    proof: &ModelFaithfulMultistepAmortizedProofExt,
) -> Option<Vec<Vec<Vec<EvalClaim<E>>>>> {
    let by_weight = transpose_faithful_steps(step_claims, n_weights);
    verify_model_sgd_chain_prefix_ext(lr, &by_weight, transcript, &proof.chain)
}

/// Flatten each step's whole-model claims and transpose to `[weight][step][fused]`.
fn transpose_faithful_steps(
    step_claims: &[ModelFaithfulGqaFullSgdClaims],
    n_weights: usize,
) -> Vec<Vec<Vec<EvalClaim<E>>>> {
    assert!(!step_claims.is_empty(), "at least one step");
    let per_step: Vec<Vec<Vec<EvalClaim<E>>>> = step_claims.iter().map(flatten_faithful_master_claims).collect();
    for (t, ps) in per_step.iter().enumerate() {
        assert_eq!(ps.len(), n_weights, "step {t} weight count ({}) != {n_weights}", ps.len());
    }
    (0..n_weights)
        .map(|w| (0..per_step.len()).map(|t| per_step[t][w].clone()).collect())
        .collect()
}

// ===========================================================================
// TOMBSTONE — `verify_model_faithful_gqa_full_sgd_ext` (DELETED 2026-08-04)
//
// The host whole-step "verifier" lived here. It is gone, and this note records
// WHY, so nobody reintroduces it as "the cheap host verifier".
//
// It was not a weaker verifier. In the commitment sense it was not a verifier:
//
//  * **Its `pcs: &LigeroPcs` was (U) — declared and never read.** The token
//    occurred exactly once in the function, in the signature. The prover agreed
//    (`let _ = pcs;`). EXECUTED: `LigeroPcs { queries: 0 }` is a scheme that
//    refuses everything (`hash_pcs.rs` `verify`/`verify_ext` bail on
//    `self.queries == 0`), and handing it in changed no verdict — all 8 fixtures
//    still returned `Some`. No commitment was absorbed and no claim was opened,
//    so the step anchored to nothing.
//  * **Its `W'` opening points came from the caller's RNG.** The production
//    caller (`examples/stark_train_model_bench.rs`) built `emb_prime_claim`,
//    `layer_primes` and `wunemb_prime_claim` with `ark_std::test_rng()` and
//    handed the SAME object to prove and to verify.
//  * **Its "verify params" were the prover's own witness.** `rope_c: &awit.rope_c`,
//    `rope_s: &awit.rope_s`, `tables: &awit.tables`, `mask: &awit.mask`,
//    `rms: awit.rms`, `s_a_n1: awit.s_a_n1`, `silu_table: &mwit.table`,
//    `table_deriv: &lb.mlp.table_deriv`.
//  * **No exponent validation** anywhere on the path (zero hits for
//    `validate_train_exponents` / `matches_spec` / `causal_mask_spec` /
//    `c_scale_spec` / `public_params_match_specs`).
//  * **No `lr` well-formedness.** `verify_sgd_update_ext` (`stark/train/ext.rs`)
//    returns a TUPLE, not an `Option`: it is total and structurally cannot reject
//    `lr = 0` or `lr < 0`.
//
// See `archive:verifier-boundary` §3 for the full parameter-by-parameter inventory.
//
// THE SOUND PATH IS `resident::model::train_sound::verify_train_step_sound`
// (production-reachable via `examples/resident_sound_train_bench.rs` and
// `tests/grad_cap.rs`). It threads a real `LigeroPcs`, validates the exponent
// ledger (`validate_train_exponents`), recomputes the attention public constants
// from dims, holds the activation tables to their specs, and screens `lr` via
// `lr_is_wellformed`.
//
// WHERE THE DELETED COVERAGE WENT — the arms this function carried in
// `run_faithful_gqa_full_sgd`, and their surviving homes:
//   * "verifier returns the same x_final / E-master / W_unemb-master the prover
//     claimed" -> subsumed by the prove-side asserts that each claim equals the
//     TRUE MLE (`eval_base_at_ext`), which are strictly stronger (they compare
//     against the witness, not against the prover's other output). Retained.
//   * "every master opens under the PCS at every fused claim point" -> retained
//     verbatim; it never went through this function, it calls
//     `pcs.open_ext` / `pcs.verify_ext` directly.
//   * "a tampered E' must break" -> the embed-scatter binding it exercised is
//     independently gated by `model_embed_scatter_{single,multi}_row_verifies_
//     and_rejects` (unit level) and by `run_faithful_gqa_full_sgd_batched`'s own
//     tampered-E' arms (whole-model level, twice: reveal and LogUp discharge).
//   * the blind-PCS demonstration -> moot; the function it demonstrated is gone.
//     `archive:verifier-boundary` §3 keeps the executed result on record.
//
// The BATCHED twin (`verify_model_faithful_gqa_full_sgd_batched_ext`) SURVIVES
// deliberately and is NOT a recommendation. It shares this construction, but it
// is not production-reachable as a verifier (the bench calls only the batched
// PROVER, for timing) and it is the sole gate for two production levers: the
// `ZKML_BATCH_REVEAL` four-way byte-identity equivalence and the
// `ZKML_LOGUP_CAST` A/B, which asserts that `RescaleChainedDischarge::LogupFloat`
// proofs dispatch and are accepted at whole-model scale and that a tamper still
// rejects. Deleting it would remove those gates with nothing to port them to,
// since no resident sound BATCHED training verifier exists. It should go the
// moment one does.
// ===========================================================================

#[cfg(test)]
mod tests;
