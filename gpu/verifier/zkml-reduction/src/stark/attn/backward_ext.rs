//! **`stark::attn::backward_ext`'s VERIFIER half** — TCB_SPLIT_MAP.md §8.5's
//! third-largest stratum-1 remainder, and the FIRST of the four
//! `stark_*_backward_ext` / `_faithful_ext` files.
//!
//! ALL TWELVE `verify_*` (`verify_attn_core_backward_ext`,
//! `_proj_backward_ext`, `_wo_backward_ext`, `_rope_backward_ext`,
//! `_proj_backward_rope_ext`, `_block_backward_ext`,
//! `_softmax_forward_close_ext`, `_block_sgd_step_ext`,
//! `_block_master_sgd_step_ext`, `_bwd_sgd_ext`, `_gqa_master_sgd_step_ext`,
//! and the local `verify_batch_n_ext_local`) with the 27 proof/view records
//! their signatures name and the three shared scalars `transpose_claim`,
//! `lift` and `swap_lsb`.
//!
//! §8.5 called this file "unblocked by hubs 1+2". MEASURED, it was not: nine of
//! its twelve were blocked, all on `stark::norm` and its
//! `stark::train::ext::verify_drmsnorm_matrix_chained_ext` delegate, neither of
//! which had crossed. Both did in the three preceding commits, and the file
//! then went from 3 movable to 12 with no other change.
//!
//! Every `prove_*` and every WITNESS record (`AttnCoreBwdWitness`,
//! `AttnProjBwdWeights`, `AttnBlockBwdWeights`, `AttnMasterWeights`,
//! `AttnBwdSgdWeights`, `AttnGqaMasterWeights`, …) stayed: those are the
//! prover's private inputs and naming one here would be the thing the
//! dependency arrow exists to forbid.
//!
//! Impl-block tax, measured before starting: **ZERO**. 39 declared types, zero
//! inherent impls — the plain-proof-record shape §8.2 identified, and unlike
//! `RmsNormParams` in the previous commit it does hold here.
//!
//! Bodies unedited.

use crate::cast::{verify_chained_ext as verify_cast_chained_ext, CastProof};
use crate::fp8::Fp8;
use crate::goldilocks::Goldilocks;
use crate::hash_pcs::{LigeroCommitment, LigeroPcs};
use crate::matmul::{EvalClaim, Matrix};
use crate::stark::attn::ext::{
    verify_batch_n_multi_ext, verify_batch_two_ext, verify_gen_rope_chained_ext, verify_matmul_virtual_ext,
    BatchNMultiProofExt, BatchTwoProofExt, GenRopeProofExt, MatmulVirtualProofExt,
};
use crate::stark::mlp::ext::{verify_chained_matmul_ext, ChainedMatmulExtProof};
use crate::stark::norm::{verify_rmsnorm_matrix_chained_ext, RmsNormMatrixProofExt, RmsNormParams};
use crate::stark::requant_ext::{verify_softmax_requant_matrix_ext, SoftmaxRequantProofExt};
use crate::drmsnorm::{verify_drmsnorm_matrix_chained_ext, DrmsNormMatrixProofExt};
use crate::stark::train::ext::{
    verify_backward_input_matmul_ext, verify_backward_matmul_ext, verify_dsoftmax_matrix_ext,
    verify_sgd_update_ext, BackwardMatmulProofExt, DsoftmaxProofExt, SgdUpdateProofExt,
};
use crate::stark::wide_exp_ext::WideExpMatrixProofExt;
use crate::sumcheck_ext::eval_base_at_ext;
use crate::transcript::Transcript;
use crate::wide::pow2;
use crate::wide_exp::WideExpTables;

pub type B = Goldilocks;

pub type E = crate::goldilocks::Ext;

/// Transpose a matrix-claim by reordering the point (MLE_{Mᵀ}(r_b,r_a) = MLE_M(r_a,r_b)).
/// `n_lo` = number of low (col) vars of the ORIGINAL claim's point.
pub fn transpose_claim(c: &EvalClaim<E>, n_lo: usize) -> EvalClaim<E> {
    let (lo, hi) = c.point.split_at(n_lo);
    EvalClaim { point: hi.iter().chain(lo).copied().collect(), value: c.value }
}

pub struct AttnCoreBwdProofExt {
    pub qk_q: MatmulVirtualProofExt,  // grad_Q = grad_scores·K
    pub qk_k: MatmulVirtualProofExt,  // grad_K = grad_scoresᵀ·Q
    pub gs_batch: BatchTwoProofExt,   // grad_scores #1,#2
    pub dsoftmax: DsoftmaxProofExt,   // grad_scores → grad_P + P
    pub av_p: MatmulVirtualProofExt,  // grad_P = grad_av·Vᵀ
    pub av_v: MatmulVirtualProofExt,  // grad_V = Pᵀ·grad_av
    pub gav_batch: BatchTwoProofExt,  // grad_av #1,#2
    pub p_batch: BatchTwoProofExt,    // P #1,#2
}

/// The anchors the core discharges to (all committed in the standalone core; in the
/// full block Q/K/V reduce through the projections and grad_av through the Wo path).
pub struct AttnCoreBwdClaims {
    pub grad_av: EvalClaim<E>,
    pub q: EvalClaim<E>,
    pub k: EvalClaim<E>,
    pub v: EvalClaim<E>,
    pub p: EvalClaim<E>,
}

/// Verifier for `prove_attn_core_backward_ext`.
pub fn verify_attn_core_backward_ext(
    n_s_vars: usize,
    n_dim_vars: usize,
    half: u32,
    grad_q_claim: &EvalClaim<E>,
    grad_k_claim: &EvalClaim<E>,
    grad_v_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &AttnCoreBwdProofExt,
) -> Option<AttnCoreBwdClaims> {
    let (ns, nd) = (n_s_vars, n_dim_vars);

    // grad_Q = grad_scores·K: a=grad_scores (S rows), b=K (S rows, d cols).
    let (gs_claim_1, k_claim) = verify_matmul_virtual_ext(ns, ns, nd, grad_q_claim, transcript, &proof.qk_q)?;
    // grad_K = grad_scoresᵀ·Q: a=grad_scoresᵀ (S rows), b=Q (S rows, d cols).
    let (gst_claim, q_claim) = verify_matmul_virtual_ext(ns, ns, nd, grad_k_claim, transcript, &proof.qk_k)?;
    let gs_claim_2 = transpose_claim(&gst_claim, ns);
    let gs_claim = verify_batch_two_ext(
        2 * ns, &gs_claim_1.point, gs_claim_1.value, &gs_claim_2.point, gs_claim_2.value, transcript, &proof.gs_batch,
    )?;
    // grad_scaled = grad_scores·2^half (see prover).
    let gs_scaled = EvalClaim { point: gs_claim.point.clone(), value: gs_claim.value * lift(pow2::<B>(half as i32)) };
    let (grad_p_claim, p_claim_1) = verify_dsoftmax_matrix_ext(ns, ns, &gs_scaled, transcript, &proof.dsoftmax)?;
    // grad_P = grad_av·Vᵀ: a=grad_av (S rows), b=Vᵀ (d rows, S cols).
    let (gav_claim_1, vt_claim) = verify_matmul_virtual_ext(ns, nd, ns, &grad_p_claim, transcript, &proof.av_p)?;
    let v_claim = transpose_claim(&vt_claim, ns);
    // grad_V = Pᵀ·grad_av: a=Pᵀ (S rows), b=grad_av (S rows, d cols).
    let (pt_claim, gav_claim_2) = verify_matmul_virtual_ext(ns, ns, nd, grad_v_claim, transcript, &proof.av_v)?;
    let p_claim_2 = transpose_claim(&pt_claim, ns);
    let grad_av_claim = verify_batch_two_ext(
        ns + nd, &gav_claim_1.point, gav_claim_1.value, &gav_claim_2.point, gav_claim_2.value, transcript,
        &proof.gav_batch,
    )?;
    let p_claim = verify_batch_two_ext(
        2 * ns, &p_claim_1.point, p_claim_1.value, &p_claim_2.point, p_claim_2.value, transcript, &proof.p_batch,
    )?;

    Some(AttnCoreBwdClaims { grad_av: grad_av_claim, q: q_claim, k: k_claim, v: v_claim, p: p_claim })
}

/// Committed projection weight commitments (verifier side).
pub struct AttnProjBwdVerifyWeights<'a> {
    pub wq_c: &'a LigeroCommitment,
    pub wk_c: &'a LigeroCommitment,
    pub wv_c: &'a LigeroCommitment,
}

pub struct AttnProjBwdProofExt {
    pub drms: DrmsNormMatrixProofExt,
    pub gnq_at: E, // grad_normed_q(ρ) revealed
    pub gnk_at: E, // grad_normed_k(ρ) revealed
    pub mm_q: ChainedMatmulExtProof,
    pub mm_k: ChainedMatmulExtProof,
    pub mm_v: ChainedMatmulExtProof,
}

pub struct AttnProjBwdClaims {
    pub grad_q: EvalClaim<E>,
    pub grad_k: EvalClaim<E>,
    pub grad_v: EvalClaim<E>,
    pub x: EvalClaim<E>,
}

/// Verifier for `prove_attn_proj_backward_ext`.
pub fn verify_attn_proj_backward_ext(
    pcs: &LigeroPcs,
    n_s_vars: usize,
    n_model_vars: usize,
    n_dim_vars: usize,
    rms: &RmsNormParams,
    weights: &AttnProjBwdVerifyWeights<'_>,
    grad_x_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &AttnProjBwdProofExt,
) -> Option<AttnProjBwdClaims> {
    let (ns, nm, nd) = (n_s_vars, n_model_vars, n_dim_vars);

    let (grad_normed_claim, x_claim) =
        verify_drmsnorm_matrix_chained_ext(rms, ns, grad_x_claim, transcript, &proof.drms)?;

    transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&proof.gnq_at));
    transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&proof.gnk_at));
    let gnq_claim = EvalClaim { point: grad_normed_claim.point.clone(), value: proof.gnq_at };
    let gnk_claim = EvalClaim { point: grad_normed_claim.point.clone(), value: proof.gnk_at };
    let gnv_claim =
        EvalClaim { point: grad_normed_claim.point.clone(), value: grad_normed_claim.value - proof.gnq_at - proof.gnk_at };

    // Wq/Wk/Wv are dm×d: grad_out cols = d (nd), W rows = dm (nm).
    let grad_q_claim =
        verify_backward_input_matmul_ext(pcs, ns, nd, nm, weights.wq_c, &gnq_claim, transcript, &proof.mm_q)?;
    let grad_k_claim =
        verify_backward_input_matmul_ext(pcs, ns, nd, nm, weights.wk_c, &gnk_claim, transcript, &proof.mm_k)?;
    let grad_v_claim =
        verify_backward_input_matmul_ext(pcs, ns, nd, nm, weights.wv_c, &gnv_claim, transcript, &proof.mm_v)?;

    Some(AttnProjBwdClaims { grad_q: grad_q_claim, grad_k: grad_k_claim, grad_v: grad_v_claim, x: x_claim })
}

pub struct AttnWoBwdProofExt {
    pub mm: ChainedMatmulExtProof,
}

/// Verifier for `prove_attn_wo_backward_ext`. `n_model_vars` = dm (out/Wo cols,
/// the contracted axis), `n_dim_vars` = d (av/Wo rows).
pub fn verify_attn_wo_backward_ext(
    pcs: &LigeroPcs,
    n_s_vars: usize,
    n_model_vars: usize,
    n_dim_vars: usize,
    wo_c: &LigeroCommitment,
    grad_av_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &AttnWoBwdProofExt,
) -> Option<EvalClaim<E>> {
    verify_backward_input_matmul_ext(pcs, n_s_vars, n_model_vars, n_dim_vars, wo_c, grad_av_claim, transcript, &proof.mm)
}

/// Adjacent-column swap of a rope table (S'_i = S_{i^1}) — the transpose twist.
pub fn swap_lsb(t: &[B]) -> Vec<B> {
    (0..t.len()).map(|i| t[i ^ 1]).collect()
}

/// Verifier for `prove_attn_rope_backward_ext`.
pub fn verify_attn_rope_backward_ext(
    n_vars: usize,
    c: &[B],
    s: &[B],
    grad_x_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &GenRopeProofExt,
) -> Option<EvalClaim<E>> {
    verify_gen_rope_chained_ext(n_vars, c, &swap_lsb(s), grad_x_claim, transcript, proof)
}

pub struct AttnProjBwdRopeProofExt {
    pub drms: DrmsNormMatrixProofExt,
    pub gnq_at: E,
    pub gnk_at: E,
    pub mm_q: ChainedMatmulExtProof,
    pub q_rope: GenRopeProofExt,
    pub mm_k: ChainedMatmulExtProof,
    pub k_rope: GenRopeProofExt,
    pub mm_v: ChainedMatmulExtProof,
}

/// The committed fp8 weight per-tensor scales (Wq/Wk/Wv = W_true·2^s_w). The
/// projection-leg gradient contribution is `grad_pre·W_fieldᵀ·2^-s_w` (the
/// operand-rescale 2^s_a_n1 cancels the matmul's 2^-(s_a_n1+s_w) unscale, leaving
/// just 2^-s_w), so each split leg claim is scaled by 2^s_w before its matmul.
/// All-zero = the clean (unscaled) top half.
#[derive(Clone, Copy, Default)]
pub struct ProjWeightScales {
    pub s_wq: i32,
    pub s_wk: i32,
    pub s_wv: i32,
}

/// Verifier for `prove_attn_proj_backward_rope_ext`.
#[allow(clippy::too_many_arguments)]
pub fn verify_attn_proj_backward_rope_ext(
    pcs: &LigeroPcs,
    n_s_vars: usize,
    n_model_vars: usize,
    n_dim_vars: usize,
    rms: &RmsNormParams,
    weights: &AttnProjBwdVerifyWeights<'_>,
    scales: ProjWeightScales,
    rope_c: &[B],
    rope_s: &[B],
    grad_x_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &AttnProjBwdRopeProofExt,
) -> Option<AttnProjBwdClaims> {
    let (ns, nm, nd) = (n_s_vars, n_model_vars, n_dim_vars);

    let (grad_normed_claim, x_claim) =
        verify_drmsnorm_matrix_chained_ext(rms, ns, grad_x_claim, transcript, &proof.drms)?;

    transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&proof.gnq_at));
    transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&proof.gnk_at));
    let scale = |c: EvalClaim<E>, s: i32| EvalClaim { point: c.point, value: c.value * lift(pow2::<B>(s)) };
    let gnq_claim = scale(EvalClaim { point: grad_normed_claim.point.clone(), value: proof.gnq_at }, scales.s_wq);
    let gnk_claim = scale(EvalClaim { point: grad_normed_claim.point.clone(), value: proof.gnk_at }, scales.s_wk);
    let gnv_claim = scale(
        EvalClaim { point: grad_normed_claim.point.clone(), value: grad_normed_claim.value - proof.gnq_at - proof.gnk_at },
        scales.s_wv,
    );

    let grad_q_pre_claim =
        verify_backward_input_matmul_ext(pcs, ns, nd, nm, weights.wq_c, &gnq_claim, transcript, &proof.mm_q)?;
    let grad_q_claim =
        verify_attn_rope_backward_ext(ns + nd, rope_c, rope_s, &grad_q_pre_claim, transcript, &proof.q_rope)?;
    let grad_k_pre_claim =
        verify_backward_input_matmul_ext(pcs, ns, nd, nm, weights.wk_c, &gnk_claim, transcript, &proof.mm_k)?;
    let grad_k_claim =
        verify_attn_rope_backward_ext(ns + nd, rope_c, rope_s, &grad_k_pre_claim, transcript, &proof.k_rope)?;
    let grad_v_claim =
        verify_backward_input_matmul_ext(pcs, ns, nd, nm, weights.wv_c, &gnv_claim, transcript, &proof.mm_v)?;

    Some(AttnProjBwdClaims { grad_q: grad_q_claim, grad_k: grad_k_claim, grad_v: grad_v_claim, x: x_claim })
}

pub struct AttnBlockBwdVerifyWeights<'a> {
    pub wq_c: &'a LigeroCommitment,
    pub wk_c: &'a LigeroCommitment,
    pub wv_c: &'a LigeroCommitment,
    pub wo_c: &'a LigeroCommitment,
}

pub struct AttnBlockBwdProofExt {
    pub proj: AttnProjBwdProofExt,
    pub core: AttnCoreBwdProofExt,
    pub wo: AttnWoBwdProofExt,
}

/// The claims the block backward discharges to: the output-gradient claim (chains
/// upstream), the x residual anchor, and the committed forward-activation anchors
/// Q/K/V/P (forward-closed through the faithful softmax in the full block).
pub struct AttnBlockBwdClaims {
    pub grad_out: EvalClaim<E>,
    pub x: EvalClaim<E>,
    pub q: EvalClaim<E>,
    pub k: EvalClaim<E>,
    pub v: EvalClaim<E>,
    pub p: EvalClaim<E>,
}

/// Verifier for `prove_attn_block_backward_ext`.
pub fn verify_attn_block_backward_ext(
    pcs: &LigeroPcs,
    n_s_vars: usize,
    n_model_vars: usize,
    n_dim_vars: usize,
    rms: &RmsNormParams,
    weights: &AttnBlockBwdVerifyWeights<'_>,
    grad_x_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &AttnBlockBwdProofExt,
) -> Option<AttnBlockBwdClaims> {
    let (ns, nm, nd) = (n_s_vars, n_model_vars, n_dim_vars);

    let proj_vw = AttnProjBwdVerifyWeights { wq_c: weights.wq_c, wk_c: weights.wk_c, wv_c: weights.wv_c };
    let proj_claims = verify_attn_proj_backward_ext(pcs, ns, nm, nd, rms, &proj_vw, grad_x_claim, transcript, &proof.proj)?;

    let core_claims = verify_attn_core_backward_ext(
        ns, nd, 0, &proj_claims.grad_q, &proj_claims.grad_k, &proj_claims.grad_v, transcript, &proof.core,
    )?;

    let grad_out_claim =
        verify_attn_wo_backward_ext(pcs, ns, nm, nd, weights.wo_c, &core_claims.grad_av, transcript, &proof.wo)?;

    Some(AttnBlockBwdClaims {
        grad_out: grad_out_claim, x: proj_claims.x, q: core_claims.q, k: core_claims.k, v: core_claims.v,
        p: core_claims.p,
    })
}

pub struct AttnSoftmaxFwdCloseProofExt {
    pub requant: SoftmaxRequantProofExt,  // P → exp
    pub wide_exp: WideExpMatrixProofExt,  // exp → scaled
    pub qk_matmul: MatmulVirtualProofExt, // scores → Q + Kᵀ
}

/// Verifier for `prove_attn_softmax_forward_close_ext`. Returns (Q claim, Kᵀ claim).
///
/// The requant's public denominator Σexp is DERIVED here from the wide-exp
/// deltas, not supplied (`BREAK3_RIDERS.md` rider 2, the training twin of the
/// resident attention half). It used to be two caller arguments that this body
/// then compared, elementwise, against the row sums of the exp matrix the
/// wide-exp argument binds — i.e. a second copy of a value the verifier
/// computes. On the training path those arguments came off
/// `TrainStepStatement`, in the clear, as `O(L·H·S)` of plaintext attention
/// mass. The tie is now an identity: the denominator IS the row sum.
///
/// The derivation is hoisted above the requant because the requant is what
/// absorbs `d_int`; `e_pub` rides with it so the `O(s²)` exp reconstruction is
/// paid once.
pub fn verify_attn_softmax_forward_close_ext(
    n_s_vars: usize,
    n_dim_vars: usize,
    tables: &WideExpTables<B>,
    half: u32,
    p_frac: u32,
    p_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &AttnSoftmaxFwdCloseProofExt,
) -> Option<(EvalClaim<E>, EvalClaim<E>)> {
    let (ns, nd) = (n_s_vars, n_dim_vars);
    let (e_pub, d_int) =
        crate::stark::wide_exp_ext::exp_denominators(ns, ns, tables, &proof.wide_exp.rho)?;
    let d_field: Vec<B> = d_int.iter().map(|&d| B::from(d as u64)).collect();
    // Shape-derived denominator ceiling: `s` exp numerators per row, each at most
    // `2^out_frac_bits`. See `stark::wide_exp_ext::denominator_ceiling`.
    let max_d = crate::stark::wide_exp_ext::denominator_ceiling(1usize << ns, &tables.cfg)?;
    let exp_claim =
        verify_softmax_requant_matrix_ext(&d_int, &d_field, max_d, p_frac, ns, ns, p_claim, transcript, &proof.requant)?;
    let scaled_claim = crate::stark::wide_exp_ext::verify_wide_exp_matrix_given_exp_ext(
        ns, ns, tables, &e_pub, &exp_claim, transcript, &proof.wide_exp,
    )?;
    // DERIVED, not supplied (red team round 9): the mask is a pure function of
    // the sequence width, and taking it from the caller meant taking it from the
    // prover's own witness on every faithful path. See
    // `resident::attn::sound::causal_mask_ss`.
    let mask_at = eval_base_at_ext(&crate::resident::attn::sound::causal_mask_ss(ns), &scaled_claim.point);
    let scores_claim = EvalClaim {
        point: scaled_claim.point.clone(),
        value: (scaled_claim.value - mask_at) * lift(pow2::<B>(half as i32)),
    };
    let (q_claim, kt_claim) = verify_matmul_virtual_ext(ns, nd, ns, &scores_claim, transcript, &proof.qk_matmul)?;
    Some((q_claim, kt_claim))
}

pub use crate::goldilocks::lift;

pub struct AttnBlockSgdProofExt {
    pub sgd_o: SgdUpdateProofExt,
    pub sgd_q: SgdUpdateProofExt,
    pub sgd_k: SgdUpdateProofExt,
    pub sgd_v: SgdUpdateProofExt,
    pub bwd_o: BackwardMatmulProofExt,
    pub bwd_q: BackwardMatmulProofExt,
    pub bwd_k: BackwardMatmulProofExt,
    pub bwd_v: BackwardMatmulProofExt,
    pub qk_q: MatmulVirtualProofExt,
    pub qk_k: MatmulVirtualProofExt,
    pub gs_batch: BatchTwoProofExt,
    pub dsoftmax: DsoftmaxProofExt,
    pub av_v: MatmulVirtualProofExt,
    pub av_p: MatmulVirtualProofExt,
    pub gav_batch: BatchTwoProofExt,
    pub wo_bwd: AttnWoBwdProofExt,
    pub grad_out_batch: BatchTwoProofExt,
    pub av_had: MatmulVirtualProofExt, // av = P·V
    pub p_batch: BatchTwoProofExt,
    pub v_batch: BatchTwoProofExt,
    pub mm_v_fwd: ChainedMatmulExtProof,
    pub mm_q_fwd: ChainedMatmulExtProof,
    pub mm_k_fwd: ChainedMatmulExtProof,
    pub normed_batch: BatchTwoProofExt,
    pub fwd_rmsnorm: RmsNormMatrixProofExt,
}

pub struct AttnBlockSgdClaims {
    pub x: EvalClaim<E>,
    pub grad_out: EvalClaim<E>,
    pub p: EvalClaim<E>,
    pub wq: EvalClaim<E>,
    pub wk: EvalClaim<E>,
    pub wv: EvalClaim<E>,
    pub wo: EvalClaim<E>,
}

/// Verifier inputs for the attention-block SGD step.
pub struct AttnBlockSgdVerify<'a> {
    pub weights: &'a AttnBlockBwdVerifyWeights<'a>,
    pub rms: RmsNormParams,
    pub lr: B,
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_dim_vars: usize,
}

/// Verifier for `prove_attn_block_sgd_step_ext`.
pub fn verify_attn_block_sgd_step_ext(
    pcs: &LigeroPcs,
    vp: &AttnBlockSgdVerify<'_>,
    wq_prime_claim: &EvalClaim<E>,
    wk_prime_claim: &EvalClaim<E>,
    wv_prime_claim: &EvalClaim<E>,
    wo_prime_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &AttnBlockSgdProofExt,
) -> Option<AttnBlockSgdClaims> {
    let (ns, nm, nd) = (vp.n_s_vars, vp.n_model_vars, vp.n_dim_vars);

    let (wo_claim, grad_wo_claim) = verify_sgd_update_ext(vp.lr, wo_prime_claim, transcript, &proof.sgd_o);
    let (wq_claim, grad_wq_claim) = verify_sgd_update_ext(vp.lr, wq_prime_claim, transcript, &proof.sgd_q);
    let (wk_claim, grad_wk_claim) = verify_sgd_update_ext(vp.lr, wk_prime_claim, transcript, &proof.sgd_k);
    let (wv_claim, grad_wv_claim) = verify_sgd_update_ext(vp.lr, wv_prime_claim, transcript, &proof.sgd_v);

    // grad_Wo = avᵀ·grad_out: grad_W rows = d, cols = dm.
    let (av_claim, grad_out_claim_1) = verify_backward_matmul_ext(nd, ns, nm, &grad_wo_claim, transcript, &proof.bwd_o)?;
    // grad_Wq/k/v = normedᵀ·grad_{Q,K,V}: grad_W rows = dm, cols = d.
    let (normed_claim_1, grad_q_claim) = verify_backward_matmul_ext(nm, ns, nd, &grad_wq_claim, transcript, &proof.bwd_q)?;
    let (normed_claim_2, grad_k_claim) = verify_backward_matmul_ext(nm, ns, nd, &grad_wk_claim, transcript, &proof.bwd_k)?;
    let (normed_claim_3, grad_v_claim) = verify_backward_matmul_ext(nm, ns, nd, &grad_wv_claim, transcript, &proof.bwd_v)?;

    let (gs_claim_1, k_claim_1) = verify_matmul_virtual_ext(ns, ns, nd, &grad_q_claim, transcript, &proof.qk_q)?;
    let (gst_claim, q_claim_1) = verify_matmul_virtual_ext(ns, ns, nd, &grad_k_claim, transcript, &proof.qk_k)?;
    let gs_claim_2 = transpose_claim(&gst_claim, ns);
    let gs_claim = verify_batch_two_ext(
        2 * ns, &gs_claim_1.point, gs_claim_1.value, &gs_claim_2.point, gs_claim_2.value, transcript, &proof.gs_batch,
    )?;
    let (grad_p_claim, p_claim_1) = verify_dsoftmax_matrix_ext(ns, ns, &gs_claim, transcript, &proof.dsoftmax)?;
    let (pt_claim, gav_claim_1) = verify_matmul_virtual_ext(ns, ns, nd, &grad_v_claim, transcript, &proof.av_v)?;
    let p_claim_2 = transpose_claim(&pt_claim, ns);
    let (gav_claim_2, vt_claim) = verify_matmul_virtual_ext(ns, nd, ns, &grad_p_claim, transcript, &proof.av_p)?;
    let v_claim_1 = transpose_claim(&vt_claim, ns);
    let grad_av_claim = verify_batch_two_ext(
        ns + nd, &gav_claim_1.point, gav_claim_1.value, &gav_claim_2.point, gav_claim_2.value, transcript, &proof.gav_batch,
    )?;
    let grad_out_claim_2 = verify_attn_wo_backward_ext(pcs, ns, nm, nd, vp.weights.wo_c, &grad_av_claim, transcript, &proof.wo_bwd)?;
    let grad_out_claim = verify_batch_two_ext(
        ns + nm, &grad_out_claim_1.point, grad_out_claim_1.value, &grad_out_claim_2.point, grad_out_claim_2.value,
        transcript, &proof.grad_out_batch,
    )?;

    let (p_claim_3, v_claim_2) = verify_matmul_virtual_ext(ns, ns, nd, &av_claim, transcript, &proof.av_had)?;
    let p_claim = verify_batch_n_ext_local(2 * ns, &[p_claim_1, p_claim_2, p_claim_3], transcript, &proof.p_batch)?;
    let v_claim = verify_batch_two_ext(
        ns + nd, &v_claim_1.point, v_claim_1.value, &v_claim_2.point, v_claim_2.value, transcript, &proof.v_batch,
    )?;
    let normed_claim_4 = verify_chained_matmul_ext(pcs, ns, nm, nd, vp.weights.wv_c, &v_claim, transcript, &proof.mm_v_fwd)?;
    let normed_claim_5 = verify_chained_matmul_ext(pcs, ns, nm, nd, vp.weights.wq_c, &q_claim_1, transcript, &proof.mm_q_fwd)?;
    let normed_claim_6 = verify_chained_matmul_ext(pcs, ns, nm, nd, vp.weights.wk_c, &k_claim_1, transcript, &proof.mm_k_fwd)?;
    let normed_claim = verify_batch_n_ext_local(
        ns + nm, &[normed_claim_1, normed_claim_2, normed_claim_3, normed_claim_4, normed_claim_5, normed_claim_6],
        transcript, &proof.normed_batch,
    )?;
    let x_claim = verify_rmsnorm_matrix_chained_ext(&vp.rms, ns, &normed_claim, transcript, &proof.fwd_rmsnorm)?;

    Some(AttnBlockSgdClaims { x: x_claim, grad_out: grad_out_claim, p: p_claim, wq: wq_claim, wk: wk_claim, wv: wv_claim, wo: wo_claim })
}

pub fn verify_batch_n_ext_local(
    n_vars: usize, claims: &[EvalClaim<E>], transcript: &mut Transcript, proof: &BatchTwoProofExt,
) -> Option<EvalClaim<E>> {
    crate::stark::attn::ext::verify_batch_n_ext(n_vars, claims, transcript, proof)
}

pub struct AttnBlockMasterSgdProofExt {
    pub sgd_o: SgdUpdateProofExt,
    pub sgd_q: SgdUpdateProofExt,
    pub sgd_k: SgdUpdateProofExt,
    pub sgd_v: SgdUpdateProofExt,
    pub bwd_o: BackwardMatmulProofExt,
    pub bwd_q: BackwardMatmulProofExt,
    pub bwd_k: BackwardMatmulProofExt,
    pub bwd_v: BackwardMatmulProofExt,
    pub qk_q: MatmulVirtualProofExt,
    pub qk_k: MatmulVirtualProofExt,
    pub gs_batch: BatchTwoProofExt,
    pub dsoftmax: DsoftmaxProofExt,
    pub av_v: MatmulVirtualProofExt,
    pub av_p: MatmulVirtualProofExt,
    pub gav_batch: BatchTwoProofExt,
    pub wo_bwd: MatmulVirtualProofExt, // grad_av = grad_out·Woᵀ (virtual)
    pub grad_out_batch: BatchTwoProofExt,
    pub av_had: MatmulVirtualProofExt,
    pub p_batch: BatchTwoProofExt,
    pub v_batch: BatchTwoProofExt,
    pub mm_v_fwd: MatmulVirtualProofExt, // V = normed·Wv (virtual)
    pub mm_q_fwd: MatmulVirtualProofExt,
    pub mm_k_fwd: MatmulVirtualProofExt,
    pub normed_batch: BatchTwoProofExt,
    pub fwd_rmsnorm: RmsNormMatrixProofExt,
    pub cast_q: CastProof<B, Fp8>,
    pub cast_k: CastProof<B, Fp8>,
    pub cast_v: CastProof<B, Fp8>,
    pub cast_o: CastProof<B, Fp8>,
    pub master_batch_q: BatchTwoProofExt,
    pub master_batch_k: BatchTwoProofExt,
    pub master_batch_v: BatchTwoProofExt,
    pub master_batch_o: BatchTwoProofExt,
}

pub struct AttnBlockMasterSgdClaims {
    pub x: EvalClaim<E>,
    pub grad_out: EvalClaim<E>,
    pub p: EvalClaim<E>,
    pub master_q: EvalClaim<E>,
    pub master_k: EvalClaim<E>,
    pub master_v: EvalClaim<E>,
    pub master_o: EvalClaim<E>,
}

/// Verifier inputs (public) for the master attention-block SGD step.
pub struct AttnBlockMasterSgdVerify {
    pub rms: RmsNormParams,
    pub lr: B,
    pub master_frac: u32,
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_dim_vars: usize,
}

/// Verifier for `prove_attn_block_master_sgd_step_ext`.
pub fn verify_attn_block_master_sgd_step_ext(
    vp: &AttnBlockMasterSgdVerify,
    wq_prime_claim: &EvalClaim<E>,
    wk_prime_claim: &EvalClaim<E>,
    wv_prime_claim: &EvalClaim<E>,
    wo_prime_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &AttnBlockMasterSgdProofExt,
) -> Option<AttnBlockMasterSgdClaims> {
    let (ns, nm, nd) = (vp.n_s_vars, vp.n_model_vars, vp.n_dim_vars);
    let mf = vp.master_frac;

    let (master_o_2, grad_wo_claim) = verify_sgd_update_ext(vp.lr, wo_prime_claim, transcript, &proof.sgd_o);
    let (master_q_2, grad_wq_claim) = verify_sgd_update_ext(vp.lr, wq_prime_claim, transcript, &proof.sgd_q);
    let (master_k_2, grad_wk_claim) = verify_sgd_update_ext(vp.lr, wk_prime_claim, transcript, &proof.sgd_k);
    let (master_v_2, grad_wv_claim) = verify_sgd_update_ext(vp.lr, wv_prime_claim, transcript, &proof.sgd_v);

    let (av_claim, grad_out_claim_1) = verify_backward_matmul_ext(nd, ns, nm, &grad_wo_claim, transcript, &proof.bwd_o)?;
    let (normed_claim_1, grad_q_claim) = verify_backward_matmul_ext(nm, ns, nd, &grad_wq_claim, transcript, &proof.bwd_q)?;
    let (normed_claim_2, grad_k_claim) = verify_backward_matmul_ext(nm, ns, nd, &grad_wk_claim, transcript, &proof.bwd_k)?;
    let (normed_claim_3, grad_v_claim) = verify_backward_matmul_ext(nm, ns, nd, &grad_wv_claim, transcript, &proof.bwd_v)?;

    let (gs_claim_1, k_claim_1) = verify_matmul_virtual_ext(ns, ns, nd, &grad_q_claim, transcript, &proof.qk_q)?;
    let (gst_claim, q_claim_1) = verify_matmul_virtual_ext(ns, ns, nd, &grad_k_claim, transcript, &proof.qk_k)?;
    let gs_claim_2 = transpose_claim(&gst_claim, ns);
    let gs_claim = verify_batch_two_ext(2 * ns, &gs_claim_1.point, gs_claim_1.value, &gs_claim_2.point, gs_claim_2.value, transcript, &proof.gs_batch)?;
    let (grad_p_claim, p_claim_1) = verify_dsoftmax_matrix_ext(ns, ns, &gs_claim, transcript, &proof.dsoftmax)?;
    let (pt_claim, gav_claim_1) = verify_matmul_virtual_ext(ns, ns, nd, &grad_v_claim, transcript, &proof.av_v)?;
    let p_claim_2 = transpose_claim(&pt_claim, ns);
    let (gav_claim_2, vt_claim) = verify_matmul_virtual_ext(ns, nd, ns, &grad_p_claim, transcript, &proof.av_p)?;
    let v_claim_1 = transpose_claim(&vt_claim, ns);
    let grad_av_claim = verify_batch_two_ext(ns + nd, &gav_claim_1.point, gav_claim_1.value, &gav_claim_2.point, gav_claim_2.value, transcript, &proof.gav_batch)?;
    // grad_av = grad_out·Woᵀ (virtual): a=grad_out (S rows, dm contract), b=Woᵀ (dm rows, d cols).
    let (grad_out_claim_2, wo_t_claim) = verify_matmul_virtual_ext(ns, nm, nd, &grad_av_claim, transcript, &proof.wo_bwd)?;
    let wo_fp8_claim = transpose_claim(&wo_t_claim, nd);
    let grad_out_claim = verify_batch_two_ext(ns + nm, &grad_out_claim_1.point, grad_out_claim_1.value, &grad_out_claim_2.point, grad_out_claim_2.value, transcript, &proof.grad_out_batch)?;

    let (p_claim_3, v_claim_2) = verify_matmul_virtual_ext(ns, ns, nd, &av_claim, transcript, &proof.av_had)?;
    let p_claim = verify_batch_n_ext_local(2 * ns, &[p_claim_1, p_claim_2, p_claim_3], transcript, &proof.p_batch)?;
    let v_claim = verify_batch_two_ext(ns + nd, &v_claim_1.point, v_claim_1.value, &v_claim_2.point, v_claim_2.value, transcript, &proof.v_batch)?;
    let (normed_claim_4, wv_fp8_claim) = verify_matmul_virtual_ext(ns, nm, nd, &v_claim, transcript, &proof.mm_v_fwd)?;
    let (normed_claim_5, wq_fp8_claim) = verify_matmul_virtual_ext(ns, nm, nd, &q_claim_1, transcript, &proof.mm_q_fwd)?;
    let (normed_claim_6, wk_fp8_claim) = verify_matmul_virtual_ext(ns, nm, nd, &k_claim_1, transcript, &proof.mm_k_fwd)?;
    let normed_claim = verify_batch_n_ext_local(
        ns + nm, &[normed_claim_1, normed_claim_2, normed_claim_3, normed_claim_4, normed_claim_5, normed_claim_6], transcript, &proof.normed_batch,
    )?;
    let x_claim = verify_rmsnorm_matrix_chained_ext(&vp.rms, ns, &normed_claim, transcript, &proof.fwd_rmsnorm)?;

    let mq1 = verify_cast_chained_ext::<Fp8>(&wq_fp8_claim, nm + nd, mf, transcript, &proof.cast_q).ok()?;
    let master_q = verify_batch_two_ext(nm + nd, &mq1.point, mq1.value, &master_q_2.point, master_q_2.value, transcript, &proof.master_batch_q)?;
    let mk1 = verify_cast_chained_ext::<Fp8>(&wk_fp8_claim, nm + nd, mf, transcript, &proof.cast_k).ok()?;
    let master_k = verify_batch_two_ext(nm + nd, &mk1.point, mk1.value, &master_k_2.point, master_k_2.value, transcript, &proof.master_batch_k)?;
    let mv1 = verify_cast_chained_ext::<Fp8>(&wv_fp8_claim, nm + nd, mf, transcript, &proof.cast_v).ok()?;
    let master_v = verify_batch_two_ext(nm + nd, &mv1.point, mv1.value, &master_v_2.point, master_v_2.value, transcript, &proof.master_batch_v)?;
    let mo1 = verify_cast_chained_ext::<Fp8>(&wo_fp8_claim, nd + nm, mf, transcript, &proof.cast_o).ok()?;
    let master_o = verify_batch_two_ext(nd + nm, &mo1.point, mo1.value, &master_o_2.point, master_o_2.value, transcript, &proof.master_batch_o)?;

    Some(AttnBlockMasterSgdClaims { x: x_claim, grad_out: grad_out_claim, p: p_claim, master_q, master_k, master_v, master_o })
}

pub struct AttnBwdSgdProofExt {
    pub drms: DrmsNormMatrixProofExt,
    pub gnq_at: E,
    pub gnk_at: E,
    pub mm_q_proj: MatmulVirtualProofExt,
    pub mm_k_proj: MatmulVirtualProofExt,
    pub mm_v_proj: MatmulVirtualProofExt,
    pub sgd_o: SgdUpdateProofExt,
    pub sgd_q: SgdUpdateProofExt,
    pub sgd_k: SgdUpdateProofExt,
    pub sgd_v: SgdUpdateProofExt,
    pub bwd_o: BackwardMatmulProofExt,
    pub bwd_q: BackwardMatmulProofExt,
    pub bwd_k: BackwardMatmulProofExt,
    pub bwd_v: BackwardMatmulProofExt,
    pub gq_batch: BatchTwoProofExt,
    pub gk_batch: BatchTwoProofExt,
    pub gv_batch: BatchTwoProofExt,
    pub qk_q: MatmulVirtualProofExt,
    pub qk_k: MatmulVirtualProofExt,
    pub gs_batch: BatchTwoProofExt,
    pub dsoftmax: DsoftmaxProofExt,
    pub av_v: MatmulVirtualProofExt,
    pub av_p: MatmulVirtualProofExt,
    pub gav_batch: BatchTwoProofExt,
    pub wo_bwd: MatmulVirtualProofExt,
    pub grad_out_batch: BatchTwoProofExt,
    pub av_had: MatmulVirtualProofExt,
    pub p_batch: BatchTwoProofExt,
    pub v_batch: BatchTwoProofExt,
    pub mm_v_fwd: MatmulVirtualProofExt,
    pub mm_q_fwd: MatmulVirtualProofExt,
    pub mm_k_fwd: MatmulVirtualProofExt,
    pub normed_batch: BatchTwoProofExt,
    pub fwd_rmsnorm: RmsNormMatrixProofExt,
    pub x_batch: BatchTwoProofExt,
    pub wq_fp8_batch: BatchTwoProofExt,
    pub wk_fp8_batch: BatchTwoProofExt,
    pub wv_fp8_batch: BatchTwoProofExt,
    pub cast_q: CastProof<B, Fp8>,
    pub cast_k: CastProof<B, Fp8>,
    pub cast_v: CastProof<B, Fp8>,
    pub cast_o: CastProof<B, Fp8>,
    pub master_batch_q: BatchTwoProofExt,
    pub master_batch_k: BatchTwoProofExt,
    pub master_batch_v: BatchTwoProofExt,
    pub master_batch_o: BatchTwoProofExt,
}

pub struct AttnBwdSgdClaims {
    pub grad_out: EvalClaim<E>,
    pub x: EvalClaim<E>,
    pub p: EvalClaim<E>,
    pub master_q: EvalClaim<E>,
    pub master_k: EvalClaim<E>,
    pub master_v: EvalClaim<E>,
    pub master_o: EvalClaim<E>,
}

pub struct AttnBwdSgdVerify {
    pub rms: RmsNormParams,
    pub lr: B,
    pub master_frac: u32,
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_dim_vars: usize,
}

/// Verifier for `prove_attn_bwd_sgd_ext`. Returns (grad_out, x, P, masters).
pub fn verify_attn_bwd_sgd_ext(
    vp: &AttnBwdSgdVerify,
    grad_x_claim: &EvalClaim<E>,
    wq_prime: &EvalClaim<E>,
    wk_prime: &EvalClaim<E>,
    wv_prime: &EvalClaim<E>,
    wo_prime: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &AttnBwdSgdProofExt,
) -> Option<AttnBwdSgdClaims> {
    let (ns, nm, nd) = (vp.n_s_vars, vp.n_model_vars, vp.n_dim_vars);
    let mf = vp.master_frac;

    let (grad_normed_claim, x_drms) = verify_drmsnorm_matrix_chained_ext(&vp.rms, ns, grad_x_claim, transcript, &proof.drms)?;
    transcript.absorb_ext_slice(&[proof.gnq_at, proof.gnk_at]);
    let rho = grad_normed_claim.point.clone();
    let gnq = EvalClaim { point: rho.clone(), value: proof.gnq_at };
    let gnk = EvalClaim { point: rho.clone(), value: proof.gnk_at };
    let gnv = EvalClaim { point: rho.clone(), value: grad_normed_claim.value - proof.gnq_at - proof.gnk_at };
    let (grad_q_proj, wq_t_c) = verify_matmul_virtual_ext(ns, nd, nm, &gnq, transcript, &proof.mm_q_proj)?;
    let wq_fp8_proj = transpose_claim(&wq_t_c, nm);
    let (grad_k_proj, wk_t_c) = verify_matmul_virtual_ext(ns, nd, nm, &gnk, transcript, &proof.mm_k_proj)?;
    let wk_fp8_proj = transpose_claim(&wk_t_c, nm);
    let (grad_v_proj, wv_t_c) = verify_matmul_virtual_ext(ns, nd, nm, &gnv, transcript, &proof.mm_v_proj)?;
    let wv_fp8_proj = transpose_claim(&wv_t_c, nm);

    let (master_o_2, gwo) = verify_sgd_update_ext(vp.lr, wo_prime, transcript, &proof.sgd_o);
    let (master_q_2, gwq) = verify_sgd_update_ext(vp.lr, wq_prime, transcript, &proof.sgd_q);
    let (master_k_2, gwk) = verify_sgd_update_ext(vp.lr, wk_prime, transcript, &proof.sgd_k);
    let (master_v_2, gwv) = verify_sgd_update_ext(vp.lr, wv_prime, transcript, &proof.sgd_v);
    let (av_claim, grad_out_1) = verify_backward_matmul_ext(nd, ns, nm, &gwo, transcript, &proof.bwd_o)?;
    let (normed_1, grad_q_wg) = verify_backward_matmul_ext(nm, ns, nd, &gwq, transcript, &proof.bwd_q)?;
    let (normed_2, grad_k_wg) = verify_backward_matmul_ext(nm, ns, nd, &gwk, transcript, &proof.bwd_k)?;
    let (normed_3, grad_v_wg) = verify_backward_matmul_ext(nm, ns, nd, &gwv, transcript, &proof.bwd_v)?;
    let grad_q_claim = verify_batch_two_ext(ns + nd, &grad_q_proj.point, grad_q_proj.value, &grad_q_wg.point, grad_q_wg.value, transcript, &proof.gq_batch)?;
    let grad_k_claim = verify_batch_two_ext(ns + nd, &grad_k_proj.point, grad_k_proj.value, &grad_k_wg.point, grad_k_wg.value, transcript, &proof.gk_batch)?;
    let grad_v_claim = verify_batch_two_ext(ns + nd, &grad_v_proj.point, grad_v_proj.value, &grad_v_wg.point, grad_v_wg.value, transcript, &proof.gv_batch)?;

    let (gs_claim_1, k_claim_1) = verify_matmul_virtual_ext(ns, ns, nd, &grad_q_claim, transcript, &proof.qk_q)?;
    let (gst_claim, q_claim_1) = verify_matmul_virtual_ext(ns, ns, nd, &grad_k_claim, transcript, &proof.qk_k)?;
    let gs_claim_2 = transpose_claim(&gst_claim, ns);
    let gs_claim = verify_batch_two_ext(2 * ns, &gs_claim_1.point, gs_claim_1.value, &gs_claim_2.point, gs_claim_2.value, transcript, &proof.gs_batch)?;
    let (grad_p_claim, p_claim_1) = verify_dsoftmax_matrix_ext(ns, ns, &gs_claim, transcript, &proof.dsoftmax)?;
    let (pt_claim, gav_claim_1) = verify_matmul_virtual_ext(ns, ns, nd, &grad_v_claim, transcript, &proof.av_v)?;
    let p_claim_2 = transpose_claim(&pt_claim, ns);
    let (gav_claim_2, vt_claim) = verify_matmul_virtual_ext(ns, nd, ns, &grad_p_claim, transcript, &proof.av_p)?;
    let v_claim_1 = transpose_claim(&vt_claim, ns);
    let grad_av_claim = verify_batch_two_ext(ns + nd, &gav_claim_1.point, gav_claim_1.value, &gav_claim_2.point, gav_claim_2.value, transcript, &proof.gav_batch)?;
    let (grad_out_2, wo_t_claim) = verify_matmul_virtual_ext(ns, nm, nd, &grad_av_claim, transcript, &proof.wo_bwd)?;
    let wo_fp8_claim = transpose_claim(&wo_t_claim, nd);
    let grad_out_claim = verify_batch_two_ext(ns + nm, &grad_out_1.point, grad_out_1.value, &grad_out_2.point, grad_out_2.value, transcript, &proof.grad_out_batch)?;

    let (p_claim_3, v_claim_2) = verify_matmul_virtual_ext(ns, ns, nd, &av_claim, transcript, &proof.av_had)?;
    let p_claim = verify_batch_n_ext_local(2 * ns, &[p_claim_1, p_claim_2, p_claim_3], transcript, &proof.p_batch)?;
    let v_claim = verify_batch_two_ext(ns + nd, &v_claim_1.point, v_claim_1.value, &v_claim_2.point, v_claim_2.value, transcript, &proof.v_batch)?;
    let (normed_4, wv_fp8_fwd) = verify_matmul_virtual_ext(ns, nm, nd, &v_claim, transcript, &proof.mm_v_fwd)?;
    let (normed_5, wq_fp8_fwd) = verify_matmul_virtual_ext(ns, nm, nd, &q_claim_1, transcript, &proof.mm_q_fwd)?;
    let (normed_6, wk_fp8_fwd) = verify_matmul_virtual_ext(ns, nm, nd, &k_claim_1, transcript, &proof.mm_k_fwd)?;
    let normed_claim = verify_batch_n_ext_local(ns + nm, &[normed_1, normed_2, normed_3, normed_4, normed_5, normed_6], transcript, &proof.normed_batch)?;
    let x_fwd = verify_rmsnorm_matrix_chained_ext(&vp.rms, ns, &normed_claim, transcript, &proof.fwd_rmsnorm)?;
    let x_claim = verify_batch_two_ext(ns + nm, &x_drms.point, x_drms.value, &x_fwd.point, x_fwd.value, transcript, &proof.x_batch)?;

    let wq_fp8_claim = verify_batch_two_ext(nm + nd, &wq_fp8_proj.point, wq_fp8_proj.value, &wq_fp8_fwd.point, wq_fp8_fwd.value, transcript, &proof.wq_fp8_batch)?;
    let wk_fp8_claim = verify_batch_two_ext(nm + nd, &wk_fp8_proj.point, wk_fp8_proj.value, &wk_fp8_fwd.point, wk_fp8_fwd.value, transcript, &proof.wk_fp8_batch)?;
    let wv_fp8_claim = verify_batch_two_ext(nm + nd, &wv_fp8_proj.point, wv_fp8_proj.value, &wv_fp8_fwd.point, wv_fp8_fwd.value, transcript, &proof.wv_fp8_batch)?;
    let mq1 = verify_cast_chained_ext::<Fp8>(&wq_fp8_claim, nm + nd, mf, transcript, &proof.cast_q).ok()?;
    let master_q = verify_batch_two_ext(nm + nd, &mq1.point, mq1.value, &master_q_2.point, master_q_2.value, transcript, &proof.master_batch_q)?;
    let mk1 = verify_cast_chained_ext::<Fp8>(&wk_fp8_claim, nm + nd, mf, transcript, &proof.cast_k).ok()?;
    let master_k = verify_batch_two_ext(nm + nd, &mk1.point, mk1.value, &master_k_2.point, master_k_2.value, transcript, &proof.master_batch_k)?;
    let mv1 = verify_cast_chained_ext::<Fp8>(&wv_fp8_claim, nm + nd, mf, transcript, &proof.cast_v).ok()?;
    let master_v = verify_batch_two_ext(nm + nd, &mv1.point, mv1.value, &master_v_2.point, master_v_2.value, transcript, &proof.master_batch_v)?;
    let mo1 = verify_cast_chained_ext::<Fp8>(&wo_fp8_claim, nd + nm, mf, transcript, &proof.cast_o).ok()?;
    let master_o = verify_batch_two_ext(nd + nm, &mo1.point, mo1.value, &master_o_2.point, master_o_2.value, transcript, &proof.master_batch_o)?;

    Some(AttnBwdSgdClaims { grad_out: grad_out_claim, x: x_claim, p: p_claim, master_q, master_k, master_v, master_o })
}

/// Per-q-head proof (SGD/weight-grad + diamond + Wo/master ties for this head).
pub struct GqaHeadSgdProofExt {
    pub sgd_o: SgdUpdateProofExt,
    pub sgd_q: SgdUpdateProofExt,
    pub bwd_o: BackwardMatmulProofExt,
    pub bwd_q: BackwardMatmulProofExt,
    pub qk_q: MatmulVirtualProofExt,
    pub kdecomp_at: Option<E>,
    pub kdecomp_mm: MatmulVirtualProofExt,
    pub gs_batch: BatchTwoProofExt,
    pub dsoftmax: DsoftmaxProofExt,
    pub av_p: MatmulVirtualProofExt,
    pub vdecomp_at: Option<E>,
    pub vdecomp_mm: MatmulVirtualProofExt,
    pub gav_batch: BatchTwoProofExt,
    pub wo_bwd: MatmulVirtualProofExt, // grad_av_h = grad_out·Wo_hᵀ (virtual)
    pub av_had: MatmulVirtualProofExt, // av_h = P_h·V_g (forward)
    pub p_batch: BatchTwoProofExt,
    pub mm_q_fwd: MatmulVirtualProofExt, // Q_h = normed·Wq_h (virtual)
    pub cast_q: CastProof<B, Fp8>,
    pub cast_o: CastProof<B, Fp8>,
    pub master_batch_q: BatchTwoProofExt,
    pub master_batch_o: BatchTwoProofExt,
}

/// Per-kv-group proof (SGD/weight-grad + K/V forward matmuls + master ties).
pub struct GqaGroupSgdProofExt {
    pub sgd_k: SgdUpdateProofExt,
    pub sgd_v: SgdUpdateProofExt,
    pub bwd_k: BackwardMatmulProofExt,
    pub bwd_v: BackwardMatmulProofExt,
    pub k_batch: BatchTwoProofExt, // batch_n the group's K_g claims
    pub v_batch: BatchTwoProofExt, // batch_n the group's V_g claims
    pub mm_k_fwd: MatmulVirtualProofExt, // K_g = normed·Wk_g (virtual)
    pub mm_v_fwd: MatmulVirtualProofExt, // V_g = normed·Wv_g (virtual)
    pub cast_k: CastProof<B, Fp8>,
    pub cast_v: CastProof<B, Fp8>,
    pub master_batch_k: BatchTwoProofExt,
    pub master_batch_v: BatchTwoProofExt,
}

pub struct AttnGqaMasterSgdProofExt {
    pub heads: Vec<GqaHeadSgdProofExt>,
    pub groups: Vec<GqaGroupSgdProofExt>,
    pub normed_batch: BatchTwoProofExt,
    pub grad_out_batch: BatchTwoProofExt,
    pub fwd_rmsnorm: RmsNormMatrixProofExt,
}

pub struct AttnGqaMasterSgdClaims {
    pub x: EvalClaim<E>,
    pub grad_out: EvalClaim<E>,
    pub p: Vec<EvalClaim<E>>,        // per q-head
    pub master_q: Vec<EvalClaim<E>>, // per q-head
    pub master_o: Vec<EvalClaim<E>>, // per q-head
    pub master_k: Vec<EvalClaim<E>>, // per kv-group
    pub master_v: Vec<EvalClaim<E>>, // per kv-group
}

/// Verifier inputs (public) for the GQA master attention-block SGD step.
pub struct AttnGqaMasterSgdVerify {
    pub rms: RmsNormParams,
    pub lr: B,
    pub master_frac: u32,
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_dim_vars: usize,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
}

/// Verifier for `prove_attn_gqa_master_sgd_step_ext`.
#[allow(clippy::too_many_arguments)]
pub fn verify_attn_gqa_master_sgd_step_ext(
    vp: &AttnGqaMasterSgdVerify,
    wq_prime: &[EvalClaim<E>],
    wo_prime: &[EvalClaim<E>],
    wk_prime: &[EvalClaim<E>],
    wv_prime: &[EvalClaim<E>],
    transcript: &mut Transcript,
    proof: &AttnGqaMasterSgdProofExt,
) -> Option<AttnGqaMasterSgdClaims> {
    let (ns, nm, nd) = (vp.n_s_vars, vp.n_model_vars, vp.n_dim_vars);
    let (nq, nkv) = (vp.n_q_heads, vp.n_kv_heads);
    let group = nq / nkv;
    let mf = vp.master_frac;
    if proof.heads.len() != nq || proof.groups.len() != nkv {
        return None;
    }
    let heads_of = |g: usize| (0..nq).filter(move |h| h / group == g);

    // SGD splits.
    let mut master_o_2 = Vec::with_capacity(nq);
    let mut master_q_2 = Vec::with_capacity(nq);
    let mut grad_wo = Vec::with_capacity(nq);
    let mut grad_wq = Vec::with_capacity(nq);
    for h in 0..nq {
        let (mo2, gwo) = verify_sgd_update_ext(vp.lr, &wo_prime[h], transcript, &proof.heads[h].sgd_o);
        let (mq2, gwq) = verify_sgd_update_ext(vp.lr, &wq_prime[h], transcript, &proof.heads[h].sgd_q);
        master_o_2.push(mo2); master_q_2.push(mq2); grad_wo.push(gwo); grad_wq.push(gwq);
    }
    let mut master_k_2 = Vec::with_capacity(nkv);
    let mut master_v_2 = Vec::with_capacity(nkv);
    let mut grad_wk = Vec::with_capacity(nkv);
    let mut grad_wv = Vec::with_capacity(nkv);
    for g in 0..nkv {
        let (mk2, gwk) = verify_sgd_update_ext(vp.lr, &wk_prime[g], transcript, &proof.groups[g].sgd_k);
        let (mv2, gwv) = verify_sgd_update_ext(vp.lr, &wv_prime[g], transcript, &proof.groups[g].sgd_v);
        master_k_2.push(mk2); master_v_2.push(mv2); grad_wk.push(gwk); grad_wv.push(gwv);
    }

    // weight-gradient matmuls.
    let mut av_claim = Vec::with_capacity(nq);
    let mut grad_out_1 = Vec::with_capacity(nq);
    let mut normed_q = Vec::with_capacity(nq);
    let mut grad_q_claim = Vec::with_capacity(nq);
    for h in 0..nq {
        let (avc, go1) = verify_backward_matmul_ext(nd, ns, nm, &grad_wo[h], transcript, &proof.heads[h].bwd_o)?;
        let (nq_c, gq) = verify_backward_matmul_ext(nm, ns, nd, &grad_wq[h], transcript, &proof.heads[h].bwd_q)?;
        av_claim.push(avc); grad_out_1.push(go1); normed_q.push(nq_c); grad_q_claim.push(gq);
    }
    let mut normed_k = Vec::with_capacity(nkv);
    let mut grad_k_claim = Vec::with_capacity(nkv);
    let mut normed_v = Vec::with_capacity(nkv);
    let mut grad_v_claim = Vec::with_capacity(nkv);
    for g in 0..nkv {
        let (nk_c, gk) = verify_backward_matmul_ext(nm, ns, nd, &grad_wk[g], transcript, &proof.groups[g].bwd_k)?;
        let (nv_c, gv) = verify_backward_matmul_ext(nm, ns, nd, &grad_wv[g], transcript, &proof.groups[g].bwd_v)?;
        normed_k.push(nk_c); grad_k_claim.push(gk); normed_v.push(nv_c); grad_v_claim.push(gv);
    }

    // Diamond phase 1.
    let mut gs1: Vec<EvalClaim<E>> = Vec::with_capacity(nq);
    let mut kg_from_h: Vec<Vec<EvalClaim<E>>> = vec![Vec::new(); nkv];
    for h in 0..nq {
        let g = h / group;
        let (gs1_h, kg_h) = verify_matmul_virtual_ext(ns, ns, nd, &grad_q_claim[h], transcript, &proof.heads[h].qk_q)?;
        gs1.push(gs1_h); kg_from_h[g].push(kg_h);
    }
    // Phase 2 (grad_K_g decomposition).
    let mut gs2: Vec<Option<EvalClaim<E>>> = vec![None; nq];
    let mut q_anchor: Vec<Option<EvalClaim<E>>> = vec![None; nq];
    for g in 0..nkv {
        let hs: Vec<usize> = heads_of(g).collect();
        let rho = grad_k_claim[g].point.clone();
        let mut sum = <E as ark_ff::Zero>::zero();
        for (idx, &h) in hs.iter().enumerate() {
            let at = if idx < hs.len() - 1 {
                let a = proof.heads[h].kdecomp_at?;
                transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&a));
                sum += a;
                a
            } else {
                grad_k_claim[g].value - sum
            };
            let contrib = EvalClaim { point: rho.clone(), value: at };
            let (gst_h, q_h) = verify_matmul_virtual_ext(ns, ns, nd, &contrib, transcript, &proof.heads[h].kdecomp_mm)?;
            gs2[h] = Some(transpose_claim(&gst_h, ns));
            q_anchor[h] = Some(q_h);
        }
    }
    // Phase 3.
    let mut gav1: Vec<EvalClaim<E>> = Vec::with_capacity(nq);
    let mut p1: Vec<EvalClaim<E>> = Vec::with_capacity(nq);
    let mut vg_from_h: Vec<Vec<EvalClaim<E>>> = vec![Vec::new(); nkv];
    for h in 0..nq {
        let g = h / group;
        let gs_h = verify_batch_two_ext(
            2 * ns, &gs1[h].point, gs1[h].value, &gs2[h].as_ref().unwrap().point, gs2[h].as_ref().unwrap().value,
            transcript, &proof.heads[h].gs_batch,
        )?;
        let (grad_p_h, p1_h) = verify_dsoftmax_matrix_ext(ns, ns, &gs_h, transcript, &proof.heads[h].dsoftmax)?;
        let (gav1_h, vgt_h) = verify_matmul_virtual_ext(ns, nd, ns, &grad_p_h, transcript, &proof.heads[h].av_p)?;
        vg_from_h[g].push(transpose_claim(&vgt_h, ns));
        gav1.push(gav1_h); p1.push(p1_h);
    }
    // Phase 4 (grad_V_g decomposition).
    let mut gav2: Vec<Option<EvalClaim<E>>> = vec![None; nq];
    let mut p2: Vec<Option<EvalClaim<E>>> = vec![None; nq];
    for g in 0..nkv {
        let hs: Vec<usize> = heads_of(g).collect();
        let rho = grad_v_claim[g].point.clone();
        let mut sum = <E as ark_ff::Zero>::zero();
        for (idx, &h) in hs.iter().enumerate() {
            let at = if idx < hs.len() - 1 {
                let a = proof.heads[h].vdecomp_at?;
                transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&a));
                sum += a;
                a
            } else {
                grad_v_claim[g].value - sum
            };
            let contrib = EvalClaim { point: rho.clone(), value: at };
            let (pt_h, gav2_h) = verify_matmul_virtual_ext(ns, ns, nd, &contrib, transcript, &proof.heads[h].vdecomp_mm)?;
            p2[h] = Some(transpose_claim(&pt_h, ns));
            gav2[h] = Some(gav2_h);
        }
    }
    // Phase 5.
    let mut go_2: Vec<EvalClaim<E>> = Vec::with_capacity(nq);
    let mut wo_fp8_claim: Vec<EvalClaim<E>> = Vec::with_capacity(nq);
    let mut p_anchor: Vec<EvalClaim<E>> = Vec::with_capacity(nq);
    for h in 0..nq {
        let g = h / group;
        let gav_h = verify_batch_two_ext(
            ns + nd, &gav1[h].point, gav1[h].value, &gav2[h].as_ref().unwrap().point, gav2[h].as_ref().unwrap().value,
            transcript, &proof.heads[h].gav_batch,
        )?;
        let (go2_h, wo_t_h) = verify_matmul_virtual_ext(ns, nm, nd, &gav_h, transcript, &proof.heads[h].wo_bwd)?;
        wo_fp8_claim.push(transpose_claim(&wo_t_h, nd));
        go_2.push(go2_h);
        let (p3_h, vg_c) = verify_matmul_virtual_ext(ns, ns, nd, &av_claim[h], transcript, &proof.heads[h].av_had)?;
        vg_from_h[g].push(vg_c);
        let p_h = verify_batch_n_ext_local(
            2 * ns, &[p1[h].clone(), p2[h].as_ref().unwrap().clone(), p3_h], transcript, &proof.heads[h].p_batch,
        )?;
        p_anchor.push(p_h);
    }

    // Forward closure.
    let mut normed_all: Vec<EvalClaim<E>> = Vec::new();
    for c in normed_q.iter().chain(normed_k.iter()).chain(normed_v.iter()) {
        normed_all.push(c.clone());
    }
    let mut wq_fp8_claim: Vec<EvalClaim<E>> = Vec::with_capacity(nq);
    for h in 0..nq {
        let (nq_fwd, wq_c) =
            verify_matmul_virtual_ext(ns, nm, nd, q_anchor[h].as_ref().unwrap(), transcript, &proof.heads[h].mm_q_fwd)?;
        normed_all.push(nq_fwd);
        wq_fp8_claim.push(wq_c);
    }
    let mut wk_fp8_claim: Vec<EvalClaim<E>> = Vec::with_capacity(nkv);
    let mut wv_fp8_claim: Vec<EvalClaim<E>> = Vec::with_capacity(nkv);
    for g in 0..nkv {
        let kc = verify_batch_n_ext_local(ns + nd, &kg_from_h[g], transcript, &proof.groups[g].k_batch)?;
        let vc = verify_batch_n_ext_local(ns + nd, &vg_from_h[g], transcript, &proof.groups[g].v_batch)?;
        let (nk_fwd, wk_c) = verify_matmul_virtual_ext(ns, nm, nd, &kc, transcript, &proof.groups[g].mm_k_fwd)?;
        let (nv_fwd, wv_c) = verify_matmul_virtual_ext(ns, nm, nd, &vc, transcript, &proof.groups[g].mm_v_fwd)?;
        normed_all.push(nk_fwd);
        normed_all.push(nv_fwd);
        wk_fp8_claim.push(wk_c);
        wv_fp8_claim.push(wv_c);
    }
    let normed_claim = verify_batch_n_ext_local(ns + nm, &normed_all, transcript, &proof.normed_batch)?;
    let x_claim = verify_rmsnorm_matrix_chained_ext(&vp.rms, ns, &normed_claim, transcript, &proof.fwd_rmsnorm)?;

    // grad_out anchor.
    let mut go_all: Vec<EvalClaim<E>> = Vec::with_capacity(2 * nq);
    for c in grad_out_1.iter() { go_all.push(c.clone()); }
    for c in go_2.iter() { go_all.push(c.clone()); }
    let grad_out_claim = verify_batch_n_ext_local(ns + nm, &go_all, transcript, &proof.grad_out_batch)?;

    // Master ties.
    let mut master_q = Vec::with_capacity(nq);
    let mut master_o = Vec::with_capacity(nq);
    for h in 0..nq {
        let mq1 = verify_cast_chained_ext::<Fp8>(&wq_fp8_claim[h], nm + nd, mf, transcript, &proof.heads[h].cast_q).ok()?;
        let mqa = verify_batch_two_ext(nm + nd, &mq1.point, mq1.value, &master_q_2[h].point, master_q_2[h].value, transcript, &proof.heads[h].master_batch_q)?;
        let mo1 = verify_cast_chained_ext::<Fp8>(&wo_fp8_claim[h], nd + nm, mf, transcript, &proof.heads[h].cast_o).ok()?;
        let moa = verify_batch_two_ext(nd + nm, &mo1.point, mo1.value, &master_o_2[h].point, master_o_2[h].value, transcript, &proof.heads[h].master_batch_o)?;
        master_q.push(mqa); master_o.push(moa);
    }
    let mut master_k = Vec::with_capacity(nkv);
    let mut master_v = Vec::with_capacity(nkv);
    for g in 0..nkv {
        let mk1 = verify_cast_chained_ext::<Fp8>(&wk_fp8_claim[g], nm + nd, mf, transcript, &proof.groups[g].cast_k).ok()?;
        let mka = verify_batch_two_ext(nm + nd, &mk1.point, mk1.value, &master_k_2[g].point, master_k_2[g].value, transcript, &proof.groups[g].master_batch_k)?;
        let mv1 = verify_cast_chained_ext::<Fp8>(&wv_fp8_claim[g], nm + nd, mf, transcript, &proof.groups[g].cast_v).ok()?;
        let mva = verify_batch_two_ext(nm + nd, &mv1.point, mv1.value, &master_v_2[g].point, master_v_2[g].value, transcript, &proof.groups[g].master_batch_v)?;
        master_k.push(mka); master_v.push(mva);
    }

    Some(AttnGqaMasterSgdClaims { x: x_claim, grad_out: grad_out_claim, p: p_anchor, master_q, master_o, master_k, master_v })
}
