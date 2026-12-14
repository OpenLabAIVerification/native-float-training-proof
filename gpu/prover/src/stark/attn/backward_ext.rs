//! STARK bet, PROVEN TRAINING — the commit-nothing **attention-core backward**
//! (clean arithmetic, single head). The heart of the attention block backward:
//! the AV + softmax + QK gradient DIAMOND. Given the driver gradient claims on
//! `grad_Q`/`grad_K`/`grad_V`, it discharges (commit-nothing) to a `grad_av`
//! claim (the block output gradient, flows up to the Wo path) plus the `Q`/`K`/
//! `V`/`P` anchors, threading every interior gradient virtual.
//!
//! Clean forward core (no fp8/bf16 casts, no RoPE, no √d scale — those layer on):
//!   scores = Q·Kᵀ;   P = softmax(scores);   av = P·V
//! Gradient data flow (grad_av → grad_P/grad_V → grad_scores → grad_Q/grad_K),
//! so the ARGUMENT (claims flow opposite):
//!   1. grad_Q = grad_scores·K            → grad_scores #1 + K
//!   2. grad_K = grad_scoresᵀ·Q           → grad_scores #2 (transpose) + Q
//!   3. batch grad_scores #1,#2
//!   4. d-softmax(grad_scores)            → grad_P + P #1
//!   5. grad_P = grad_av·Vᵀ               → grad_av #1 + V (transpose)
//!   6. grad_V = Pᵀ·grad_av               → P #2 (transpose) + grad_av #2
//!   7. batch grad_av #1,#2  → grad_av (produced)
//!   8. batch P #1,#2        → P anchor
//! Every gradient matmul is a `prove_matmul_virtual_ext` (both operands virtual);
//! the softmax VJP is `prove_dsoftmax_matrix_ext`. Row-major `[col-low ++ row-high]`
//! layout threads through unmodified. In the full block the Q/K/V anchors reduce
//! further through the projections (opening Wq/Wk/Wv) and the grad_av claim through
//! the Wo path; here they are committed so the core is testable in isolation.

use crate::cast::{prove_chained_ext as prove_cast_chained_ext, verify_chained_ext as verify_cast_chained_ext, CastProof};
use crate::fp8::Fp8;
use crate::goldilocks::Goldilocks;
use crate::hash_pcs::{LigeroCommitment, LigeroPcs, LigeroProverState};
use crate::matmul::{EvalClaim, Matrix};
use crate::stark::attn::ext::{
    prove_batch_two_ext, prove_gen_rope_chained_ext, prove_matmul_virtual_ext, verify_batch_two_ext,
    verify_gen_rope_chained_ext, verify_matmul_virtual_ext, BatchTwoProofExt, GenRopeProofExt, MatmulVirtualProofExt,
};
use crate::stark::mlp::ext::{prove_chained_matmul_ext, verify_chained_matmul_ext, ChainedMatmulExtProof};
use crate::stark::norm::{
    prove_rmsnorm_matrix_chained_ext, verify_rmsnorm_matrix_chained_ext, RmsNormMatrixProofExt, RmsNormParams,
};
use crate::stark::requant_ext::{
    prove_softmax_requant_matrix_ext, verify_softmax_requant_matrix_ext, SoftmaxRequantProofExt,
};
use crate::stark::train::ext::{
    prove_backward_input_matmul_ext, prove_backward_matmul_ext, prove_drmsnorm_matrix_chained_ext,
    prove_dsoftmax_matrix_ext, prove_sgd_update_ext, verify_backward_input_matmul_ext, verify_backward_matmul_ext,
    verify_drmsnorm_matrix_chained_ext, verify_dsoftmax_matrix_ext, verify_sgd_update_ext, BackwardMatmulProofExt,
    DrmsNormMatrixProofExt, DsoftmaxProofExt, SgdUpdateProofExt,
};
use crate::stark::wide_exp_ext::{prove_wide_exp_matrix_ext, verify_wide_exp_matrix_ext, WideExpMatrixProofExt};
use crate::sumcheck_ext::eval_base_at_ext;
use crate::transcript::Transcript;
use crate::wide::pow2;
use crate::wide_exp::WideExpTables;
use crate::stark::norm::RmsNormProve;

type B = Goldilocks;
type E = crate::goldilocks::Ext;

// **MOVED to `zkml_reduction::stark::attn::backward_ext`** — ALL TWELVE `verify_*`
// and the 27 proof/view records their signatures name (TCB_SPLIT_MAP.md §8.5,
// first of the four `stark_*_backward_ext` / `_faithful_ext` files).
//
// §8.5 called this file "unblocked by hubs 1+2"; measured, NINE of its twelve
// were blocked, every one of them on `stark::norm` / `verify_drmsnorm_matrix_
// chained_ext`. Those crossed in the three preceding commits and this file then
// moved with no other change.
//
// Impl-block tax, measured before starting: ZERO (39 types, no inherent impl).
// Bodies unedited; everything re-exported, so all callers are untouched.
pub use zkml_reduction::stark::attn::backward_ext::{
    AttnBlockBwdClaims, AttnBlockBwdProofExt, AttnBlockBwdVerifyWeights,
    AttnBlockMasterSgdClaims, AttnBlockMasterSgdProofExt, AttnBlockMasterSgdVerify,
    AttnBlockSgdClaims, AttnBlockSgdProofExt, AttnBlockSgdVerify, AttnBwdSgdClaims,
    AttnBwdSgdProofExt, AttnBwdSgdVerify, AttnCoreBwdClaims, AttnCoreBwdProofExt,
    AttnGqaMasterSgdClaims, AttnGqaMasterSgdProofExt, AttnGqaMasterSgdVerify, AttnProjBwdClaims,
    AttnProjBwdProofExt, AttnProjBwdRopeProofExt, AttnProjBwdVerifyWeights,
    AttnSoftmaxFwdCloseProofExt, AttnWoBwdProofExt, GqaGroupSgdProofExt, GqaHeadSgdProofExt,
    ProjWeightScales, verify_attn_block_backward_ext, verify_attn_block_master_sgd_step_ext,
    verify_attn_block_sgd_step_ext, verify_attn_bwd_sgd_ext, verify_attn_core_backward_ext,
    verify_attn_gqa_master_sgd_step_ext, verify_attn_proj_backward_ext,
    verify_attn_proj_backward_rope_ext, verify_attn_rope_backward_ext,
    verify_attn_softmax_forward_close_ext, verify_attn_wo_backward_ext,
};
pub(crate) use zkml_reduction::stark::attn::backward_ext::{lift, swap_lsb, transpose_claim, verify_batch_n_ext_local};




/// The prover witness for the attention core backward: the forward softmax weights
/// / value matrix and the interior gradients (all computed exactly in the field),
/// plus the transposes the gradient matmuls consume.
pub struct AttnCoreBwdWitness<'a> {
    pub n_s_vars: usize,   // S (query & key positions)
    pub n_dim_vars: usize, // d (head dim)
    pub q: &'a Matrix<B>,          // S×d
    pub k: &'a Matrix<B>,          // S×d
    pub v_t: &'a Matrix<B>,        // d×S (Vᵀ, for grad_P)
    pub p: &'a Matrix<B>,          // S×S (softmax weights)
    pub p_t: &'a Matrix<B>,        // S×S (Pᵀ, for grad_V)
    pub grad_p: &'a [B],           // S×S
    pub grad_scores: &'a Matrix<B>,   // S×S
    pub grad_scores_t: &'a Matrix<B>, // S×S (transpose, for grad_K)
    pub grad_av: &'a Matrix<B>,    // S×d (committed block output gradient)
}



/// Prover: reduce the driver gradient claims (grad_Q, grad_K, grad_V) to a grad_av
/// claim + Q/K/V/P anchors.
pub fn prove_attn_core_backward_ext(
    wit: &AttnCoreBwdWitness<'_>,
    half: u32,
    grad_q_claim: &EvalClaim<E>,
    grad_k_claim: &EvalClaim<E>,
    grad_v_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (AttnCoreBwdClaims, AttnCoreBwdProofExt) {
    let ns = wit.n_s_vars;

    // 1. grad_Q = grad_scores·K → grad_scores #1 + K. (grad_scores here is the
    //    gradient w.r.t. the RAW scores Q·Kᵀ.)
    let (gs_claim_1, k_claim, qk_q) = prove_matmul_virtual_ext(wit.grad_scores, wit.k, grad_q_claim, transcript);
    // 2. grad_K = grad_scoresᵀ·Q → grad_scoresᵀ-claim + Q; transpose → grad_scores #2.
    let (gst_claim, q_claim, qk_k) = prove_matmul_virtual_ext(wit.grad_scores_t, wit.q, grad_k_claim, transcript);
    let gs_claim_2 = transpose_claim(&gst_claim, ns);
    // 3. batch grad_scores #1,#2.
    let (gs_claim, gs_batch) = prove_batch_two_ext(
        &wit.grad_scores.evals, 2 * ns, &gs_claim_1.point, gs_claim_1.value, &gs_claim_2.point, gs_claim_2.value,
        transcript,
    );
    // Convert the RAW-scores gradient to the softmax-INPUT gradient: the faithful
    // forward softmaxes `scaled = scores·2^-half + mask`, so grad_scaled =
    // grad_scores·2^half (the mask is additive → no gradient). half=0 = clean.
    let gs_scaled = EvalClaim { point: gs_claim.point.clone(), value: gs_claim.value * lift(pow2::<B>(half as i32)) };
    // 4. d-softmax(grad_scaled) → grad_P + P #1. The materialized P holds the
    //    probability VALUE (dyadic ≈ exp/Σexp), so the standard VJP is correct.
    let (grad_p_claim, p_claim_1, dsoftmax) =
        prove_dsoftmax_matrix_ext(&wit.p.evals, wit.grad_p, ns, ns, &gs_scaled, transcript);
    // 5. grad_P = grad_av·Vᵀ → grad_av #1 + Vᵀ-claim; transpose → V.
    let (gav_claim_1, vt_claim, av_p) = prove_matmul_virtual_ext(wit.grad_av, wit.v_t, &grad_p_claim, transcript);
    let v_claim = transpose_claim(&vt_claim, ns);
    // 6. grad_V = Pᵀ·grad_av → Pᵀ-claim + grad_av #2; transpose → P #2.
    let (pt_claim, gav_claim_2, av_v) = prove_matmul_virtual_ext(wit.p_t, wit.grad_av, grad_v_claim, transcript);
    let p_claim_2 = transpose_claim(&pt_claim, ns);
    // 7. batch grad_av #1,#2 → grad_av.
    let (grad_av_claim, gav_batch) = prove_batch_two_ext(
        &wit.grad_av.evals, ns + wit.n_dim_vars, &gav_claim_1.point, gav_claim_1.value, &gav_claim_2.point,
        gav_claim_2.value, transcript,
    );
    // 8. batch P #1,#2 → P.
    let (p_claim, p_batch) = prove_batch_two_ext(
        &wit.p.evals, 2 * ns, &p_claim_1.point, p_claim_1.value, &p_claim_2.point, p_claim_2.value, transcript,
    );

    (
        AttnCoreBwdClaims { grad_av: grad_av_claim, q: q_claim, k: k_claim, v: v_claim, p: p_claim },
        AttnCoreBwdProofExt { qk_q, qk_k, gs_batch, dsoftmax, av_p, av_v, gav_batch, p_batch },
    )
}


// ===========================================================================
// ATTENTION PROJECTIONS BACKWARD (the block "top half", block-driven direction).
//
// The commit-nothing backward of the shared-input Q/K/V projections + the input
// RMSNorm: a block input-gradient claim `grad_x` (S×dm) discharges to the three
// projection-gradient claims grad_Q/grad_K/grad_V (S×d), opening the residual x
// and Wq/Wk/Wv. Its outputs are exactly the drivers of
// `prove_attn_core_backward_ext` — chaining the two gives grad_x → grad_av.
//
// Forward: normed = RMSNorm(x);  Q = normed·Wq;  K = normed·Wk;  V = normed·Wv.
// Since normed fans out to three projections, grad_normed is a SUM of the three
// input-gradients; the argument:
//   1. d-RMSNorm:        grad_x → grad_normed + x                (opens x)
//   2. 3-way split:      grad_normed = grad_normed_q + _k + _v   (reveal q,k)
//   3. grad_normed_q = grad_Q·Wqᵀ (opens Wq) → grad_Q            (backward-input matmul)
//      grad_normed_k = grad_K·Wkᵀ (opens Wk) → grad_K
//      grad_normed_v = grad_V·Wvᵀ (opens Wv) → grad_V
// Clean arithmetic (RoPE + fp8/bf16 casts layer on): with no RoPE the projection
// output equals the scores input, so grad_Q/grad_K here feed the core directly.
// ===========================================================================

/// Committed projection weights (prover side): Wq/Wk/Wv are dm×d.
pub struct AttnProjBwdWeights<'a> {
    pub wq: &'a Matrix<B>,
    pub wq_prover: &'a LigeroProverState<B>,
    pub wk: &'a Matrix<B>,
    pub wk_prover: &'a LigeroProverState<B>,
    pub wv: &'a Matrix<B>,
    pub wv_prover: &'a LigeroProverState<B>,
}


pub struct AttnProjBwdWitness<'a> {
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_dim_vars: usize,
    pub rms: RmsNormParams,
    pub x: &'a [B],          // S×dm
    pub x_real: &'a [f64],   // S×dm
    pub grad_normed: &'a [B],   // S×dm
    pub grad_normed_q: &'a [B], // S×dm (Q-path contribution)
    pub grad_normed_k: &'a [B], // S×dm (K-path contribution)
    pub grad_q: &'a Matrix<B>,  // S×d
    pub grad_k: &'a Matrix<B>,  // S×d
    pub grad_v: &'a Matrix<B>,  // S×d
}



/// Prover: reduce a `grad_x` claim to grad_Q/grad_K/grad_V + x, opening x + Wq/Wk/Wv.
pub fn prove_attn_proj_backward_ext(
    pcs: &LigeroPcs,
    wit: &AttnProjBwdWitness<'_>,
    w: &AttnProjBwdWeights<'_>,
    grad_x_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (AttnProjBwdClaims, AttnProjBwdProofExt) {
    let ns = wit.n_s_vars;

    // 1. d-RMSNorm: grad_x → grad_normed + x.
    let (grad_normed_claim, x_claim, drms) =
        prove_drmsnorm_matrix_chained_ext(wit.grad_normed, wit.x, wit.x_real, &wit.rms, ns, grad_x_claim, transcript);

    // 2. 3-way residual split: reveal grad_normed_q(ρ), grad_normed_k(ρ).
    let gnq_at = eval_base_at_ext(wit.grad_normed_q, &grad_normed_claim.point);
    transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&gnq_at));
    let gnk_at = eval_base_at_ext(wit.grad_normed_k, &grad_normed_claim.point);
    transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&gnk_at));
    let gnq_claim = EvalClaim { point: grad_normed_claim.point.clone(), value: gnq_at };
    let gnk_claim = EvalClaim { point: grad_normed_claim.point.clone(), value: gnk_at };
    let gnv_claim = EvalClaim { point: grad_normed_claim.point.clone(), value: grad_normed_claim.value - gnq_at - gnk_at };

    // 3. grad_normed_{q,k,v} = grad_{Q,K,V}·W{q,k,v}ᵀ (opens Wq/Wk/Wv).
    let (grad_q_claim, mm_q) =
        prove_backward_input_matmul_ext(pcs, wit.grad_q, w.wq, w.wq_prover, &gnq_claim, transcript);
    let (grad_k_claim, mm_k) =
        prove_backward_input_matmul_ext(pcs, wit.grad_k, w.wk, w.wk_prover, &gnk_claim, transcript);
    let (grad_v_claim, mm_v) =
        prove_backward_input_matmul_ext(pcs, wit.grad_v, w.wv, w.wv_prover, &gnv_claim, transcript);

    (
        AttnProjBwdClaims { grad_q: grad_q_claim, grad_k: grad_k_claim, grad_v: grad_v_claim, x: x_claim },
        AttnProjBwdProofExt { drms, gnq_at, gnk_at, mm_q, mm_k, mm_v },
    )
}


// ===========================================================================
// ATTENTION OUTPUT (Wo) BACKWARD (the block "bottom half").
//
// Forward: out = av·Wo   (av = attention output S×d, Wo = d×dm, out = S×dm).
// Backward data flow is grad_out → grad_av; the ARGUMENT drives from the core's
// `grad_av` claim and produces the `grad_out` anchor, opening Wo:
//     grad_av (S×d)  --[grad_av = grad_out·Woᵀ, opens Wo]-->  grad_out (S×dm)
// A single backward-INPUT matmul (contracts Wo's column axis dm, opens the same
// committed Wo the forward `out = av·Wo` uses). The produced grad_out claim is
// the block's committed output-gradient anchor (in the full model it chains to
// the next block's residual). `grad_av`'s layout `[d cols ++ S rows]` is exactly
// what `prove_attn_core_backward_ext` emits, so chaining core→Wo gives the block
// output gradient claim directly from the core's grad_av. The layout mapping
// (av's d = Wo's ROW axis, out's dm = Wo's COLUMN/contract axis) is the only
// subtlety, hence this thin named wrapper + its own regression test.
// ===========================================================================


/// Prover: reduce the core's `grad_av` claim to the committed `grad_out` anchor,
/// opening Wo. `grad_out` (S×dm) is the committed block output gradient, `wo`
/// (d×dm) is the output projection, `grad_av_claim` is laid out `[d ++ S]`.
pub fn prove_attn_wo_backward_ext(
    pcs: &LigeroPcs,
    grad_out: &Matrix<B>,
    wo: &Matrix<B>,
    wo_prover: &LigeroProverState<B>,
    grad_av_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (EvalClaim<E>, AttnWoBwdProofExt) {
    let (grad_out_claim, mm) =
        prove_backward_input_matmul_ext(pcs, grad_out, wo, wo_prover, grad_av_claim, transcript);
    (grad_out_claim, AttnWoBwdProofExt { mm })
}


// ===========================================================================
// RoPE BACKWARD (per-row, general positions).
//
// Forward (per-row rotation): Y_i = C_i·X_i + S_i·X_{i^1}   (X = Q or K pre-RoPE,
// Y = roped, C/S the PUBLIC rope tables, ^1 = adjacent-column swap). RoPE is a
// fixed linear map R (R[i,i]=C_i, R[i,i^1]=S_i), so the VJP is Rᵀ:
//     grad_X_j = C_j·grad_Y_j + S_{j^1}·grad_Y_{j^1}.
// Hence a claim grad_X(ρ) = Σ_m (eq_ρ[m]·C_m + eq_ρ[m^1]·S_m)·grad_Y_m — EXACTLY
// the gen-rope FORWARD reduction with the SAME C table but a SWAPPED S table
// (S'_k = S_{k^1}). So the RoPE backward IS `prove_gen_rope_chained_ext` on the
// grad_Y witness with tables (C, swap(S)): it drives from a grad_X (pre-RoPE
// gradient, produced by the projections) claim and yields the grad_Y (roped
// gradient, the core backward's grad_Q/grad_K driver) claim. RoPE opens no
// weight. In the full block it slots projections → RoPE bwd → QK core.
// ===========================================================================


/// Prover: reduce a `grad_x` (pre-RoPE gradient) claim to the `grad_y` (roped
/// gradient) claim. `grad_y` is the roped-gradient witness (S×d), `c`/`s` the
/// public rope tables.
pub fn prove_attn_rope_backward_ext(
    grad_y: &Matrix<B>,
    c: &[B],
    s: &[B],
    grad_x_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (EvalClaim<E>, GenRopeProofExt) {
    prove_gen_rope_chained_ext(grad_y, c, &swap_lsb(s), grad_x_claim, transcript)
}


// ===========================================================================
// ATTENTION PROJECTIONS BACKWARD *WITH RoPE* (the faithful top half).
//
// The clean projections backward feeds grad_Q/grad_K straight from the matmul to
// the core. The FAITHFUL forward ropes Q/K after the projection matmul
// (Q = rope(Q_pre), Q_pre = n1_op·Wq), so the gradient path must insert the RoPE
// VJP between the projection matmul and the core:
//     grad_x --[d-RMSNorm]--> grad_normed + x
//            --[3-way split]--> grad_normed_{q,k,v}
//     grad_normed_q --[grad_Q_pre·Wqᵀ, opens Wq]--> grad_Q_pre
//                   --[RoPE bwd = Rᵀ]--> grad_Q            (core driver, roped)
//     grad_normed_k --[…·Wkᵀ, opens Wk]--> grad_K_pre --[RoPE bwd]--> grad_K
//     grad_normed_v --[…·Wvᵀ, opens Wv]--> grad_V          (no RoPE on V)
// Gradients pass through the fp8/bf16 casts straight-through (STE), so those casts
// do not appear here — only the RoPE map does. Its grad_Q/grad_K outputs are the
// core's roped-gradient drivers (layout `[nd ++ ns]` matches).
// ===========================================================================

pub struct AttnProjBwdRopeWitness<'a> {
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_dim_vars: usize,
    pub rms: RmsNormParams,
    pub x: &'a [B],             // S×dm
    pub x_real: &'a [f64],      // S×dm
    pub grad_normed: &'a [B],   // S×dm
    pub grad_normed_q: &'a [B], // S×dm
    pub grad_normed_k: &'a [B], // S×dm
    pub grad_q_pre: &'a Matrix<B>, // S×d (pre-RoPE Q gradient = matmul output)
    pub grad_k_pre: &'a Matrix<B>, // S×d
    pub grad_v: &'a Matrix<B>,     // S×d
    pub grad_q_roped: &'a Matrix<B>, // S×d (roped Q gradient = core driver)
    pub grad_k_roped: &'a Matrix<B>, // S×d
    pub rope_c: &'a [B],
    pub rope_s: &'a [B],
}



/// Prover: reduce a `grad_x` claim to roped grad_Q/grad_K + grad_V + x, opening
/// x + Wq/Wk/Wv, inserting the RoPE VJP on the Q/K legs. `scales` are the fp8
/// weight scales (all-zero = clean).
pub fn prove_attn_proj_backward_rope_ext(
    pcs: &LigeroPcs,
    wit: &AttnProjBwdRopeWitness<'_>,
    w: &AttnProjBwdWeights<'_>,
    scales: ProjWeightScales,
    grad_x_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (AttnProjBwdClaims, AttnProjBwdRopeProofExt) {
    // d-RMSNorm: grad_x → grad_normed + x.
    let (grad_normed_claim, x_claim, drms) =
        prove_drmsnorm_matrix_chained_ext(wit.grad_normed, wit.x, wit.x_real, &wit.rms, wit.n_s_vars, grad_x_claim, transcript);

    // 3-way residual split: reveal grad_normed_q(ρ), grad_normed_k(ρ).
    let gnq_at = eval_base_at_ext(wit.grad_normed_q, &grad_normed_claim.point);
    transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&gnq_at));
    let gnk_at = eval_base_at_ext(wit.grad_normed_k, &grad_normed_claim.point);
    transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&gnk_at));
    // Scale each split leg by 2^s_w (converts the real grad_normed leg to the field
    // grad the matmul expects; the operand 2^s_a_n1 cancelled the unscale).
    let scale = |c: &EvalClaim<E>, s: i32| EvalClaim { point: c.point.clone(), value: c.value * lift(pow2::<B>(s)) };
    let gnq_claim = scale(&EvalClaim { point: grad_normed_claim.point.clone(), value: gnq_at }, scales.s_wq);
    let gnk_claim = scale(&EvalClaim { point: grad_normed_claim.point.clone(), value: gnk_at }, scales.s_wk);
    let gnv_claim = scale(
        &EvalClaim { point: grad_normed_claim.point.clone(), value: grad_normed_claim.value - gnq_at - gnk_at },
        scales.s_wv,
    );

    // Q leg: grad_normed_q = grad_Q_pre·Wqᵀ (opens Wq) → RoPE bwd → grad_Q (roped).
    let (grad_q_pre_claim, mm_q) =
        prove_backward_input_matmul_ext(pcs, wit.grad_q_pre, w.wq, w.wq_prover, &gnq_claim, transcript);
    let (grad_q_claim, q_rope) =
        prove_attn_rope_backward_ext(wit.grad_q_roped, wit.rope_c, wit.rope_s, &grad_q_pre_claim, transcript);
    // K leg.
    let (grad_k_pre_claim, mm_k) =
        prove_backward_input_matmul_ext(pcs, wit.grad_k_pre, w.wk, w.wk_prover, &gnk_claim, transcript);
    let (grad_k_claim, k_rope) =
        prove_attn_rope_backward_ext(wit.grad_k_roped, wit.rope_c, wit.rope_s, &grad_k_pre_claim, transcript);
    // V leg (no RoPE).
    let (grad_v_claim, mm_v) =
        prove_backward_input_matmul_ext(pcs, wit.grad_v, w.wv, w.wv_prover, &gnv_claim, transcript);

    (
        AttnProjBwdClaims { grad_q: grad_q_claim, grad_k: grad_k_claim, grad_v: grad_v_claim, x: x_claim },
        AttnProjBwdRopeProofExt { drms, gnq_at, gnk_at, mm_q, q_rope, mm_k, k_rope, mm_v },
    )
}


// ===========================================================================
// CLEAN ATTENTION-BLOCK BACKWARD SPINE (single head, committed activations).
//
// Composes the three backward pieces into ONE chained reduction, the attention
// analogue of `prove_mlp_block_backward_ext`. A block input-gradient claim
// `grad_x` (S×dm) discharges to the block output-gradient claim `grad_out`
// (S×dm) + the x residual anchor, opening Wq/Wk/Wv (projections) and Wo (output):
//   grad_x --[projections]--> grad_Q/grad_K/grad_V + x
//          --[core: AV+softmax+QK]--> grad_av + Q/K/V/P
//          --[Wo]--> grad_out
// Clean arithmetic (no RoPE, no fp8/bf16 casts, no √d scale — RoPE inserts as
// projections→RoPE-bwd→core, and the fully commit-nothing block forward-closes
// Q/K/V/P through the FAITHFUL softmax; both layer on top of this spine). Here
// Q/K/V/P stay committed so the composition — shared transcript, layout threading
// projections→core→Wo — is testable in isolation. `grad_out` is the committed
// block output-gradient anchor (chains to the next block's residual upstream).
// ===========================================================================

pub struct AttnBlockBwdWeights<'a> {
    pub wq: &'a Matrix<B>,
    pub wq_prover: &'a LigeroProverState<B>,
    pub wk: &'a Matrix<B>,
    pub wk_prover: &'a LigeroProverState<B>,
    pub wv: &'a Matrix<B>,
    pub wv_prover: &'a LigeroProverState<B>,
    pub wo: &'a Matrix<B>,
    pub wo_prover: &'a LigeroProverState<B>,
}


pub struct AttnBlockBwdWitness<'a> {
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_dim_vars: usize,
    pub rms: RmsNormParams,
    // projections top-half
    pub x: &'a [B],             // S×dm
    pub x_real: &'a [f64],      // S×dm
    pub grad_normed: &'a [B],   // S×dm
    pub grad_normed_q: &'a [B], // S×dm
    pub grad_normed_k: &'a [B], // S×dm
    pub grad_q: &'a Matrix<B>,  // S×d (projection-output gradient = scores input, no RoPE)
    pub grad_k: &'a Matrix<B>,  // S×d
    pub grad_v: &'a Matrix<B>,  // S×d
    // core
    pub q: &'a Matrix<B>,       // S×d
    pub k: &'a Matrix<B>,       // S×d
    pub v_t: &'a Matrix<B>,     // d×S
    pub p: &'a Matrix<B>,       // S×S
    pub p_t: &'a Matrix<B>,     // S×S
    pub grad_p: &'a [B],        // S×S
    pub grad_scores: &'a Matrix<B>,   // S×S
    pub grad_scores_t: &'a Matrix<B>, // S×S
    pub grad_av: &'a Matrix<B>, // S×d
    // Wo bottom-half
    pub grad_out: &'a Matrix<B>, // S×dm
}



/// Prover: reduce a `grad_x` claim to a `grad_out` claim, opening x + Wq/Wk/Wv/Wo
/// (commit-nothing interior; Q/K/V/P committed).
pub fn prove_attn_block_backward_ext(
    pcs: &LigeroPcs,
    wit: &AttnBlockBwdWitness<'_>,
    w: &AttnBlockBwdWeights<'_>,
    grad_x_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (AttnBlockBwdClaims, AttnBlockBwdProofExt) {
    let (ns, nm, nd) = (wit.n_s_vars, wit.n_model_vars, wit.n_dim_vars);

    // 1. projections: grad_x → grad_Q/grad_K/grad_V + x (opens Wq/Wk/Wv).
    let proj_wit = AttnProjBwdWitness {
        n_s_vars: ns, n_model_vars: nm, n_dim_vars: nd, rms: wit.rms, x: wit.x, x_real: wit.x_real,
        grad_normed: wit.grad_normed, grad_normed_q: wit.grad_normed_q, grad_normed_k: wit.grad_normed_k,
        grad_q: wit.grad_q, grad_k: wit.grad_k, grad_v: wit.grad_v,
    };
    let proj_w = AttnProjBwdWeights {
        wq: w.wq, wq_prover: w.wq_prover, wk: w.wk, wk_prover: w.wk_prover, wv: w.wv, wv_prover: w.wv_prover,
    };
    let (proj_claims, proj) = prove_attn_proj_backward_ext(pcs, &proj_wit, &proj_w, grad_x_claim, transcript);

    // 2. core (AV+softmax+QK diamond): grad_Q/grad_K/grad_V → grad_av + Q/K/V/P.
    let core_wit = AttnCoreBwdWitness {
        n_s_vars: ns, n_dim_vars: nd, q: wit.q, k: wit.k, v_t: wit.v_t, p: wit.p, p_t: wit.p_t, grad_p: wit.grad_p,
        grad_scores: wit.grad_scores, grad_scores_t: wit.grad_scores_t, grad_av: wit.grad_av,
    };
    let (core_claims, core) = prove_attn_core_backward_ext(
        &core_wit, 0, &proj_claims.grad_q, &proj_claims.grad_k, &proj_claims.grad_v, transcript,
    );

    // 3. Wo: grad_av → grad_out (opens Wo).
    let (grad_out_claim, wo) =
        prove_attn_wo_backward_ext(pcs, wit.grad_out, w.wo, w.wo_prover, &core_claims.grad_av, transcript);

    (
        AttnBlockBwdClaims {
            grad_out: grad_out_claim, x: proj_claims.x, q: core_claims.q, k: core_claims.k, v: core_claims.v,
            p: core_claims.p,
        },
        AttnBlockBwdProofExt { proj, core, wo },
    )
}


// ===========================================================================
// SOFTMAX / P FORWARD-CLOSURE (the critical-path new piece).
//
// The clean core backward leaves `P` (the S×S softmax weights) committed. The
// FULLY commit-nothing block must instead forward-close P down to the same Q/Kᵀ
// operands the projections feed — mirroring the FAITHFUL forward's softmax chain
// (`stark::attn::faithful_ext`) so the backward proves the gradient of exactly the
// forward that produced the loss.
//
// The faithful forward is FUSED (no explicit P: attn = requant(exp·V·Wo/Σexp)),
// but the backward diamond needs the NORMALIZED weights P = exp/Σexp. We resolve
// the "materialize-P vs fused" design decision by MATERIALIZING P via the same
// per-row division-requant the forward uses on its output:
//     P[i,j] = round(exp[i,j]·2^pf / Σexpᵢ) · 2^-pf              (frac pf)
// This is a well-defined, provable fixed-point function of the committed exp /
// denominators (exact in the reals up to the pf rounding), so the backward's P is
// consistent with the forward's implicit normalization. The closure then walks
// the forward chain in reverse:
//   P (S×S) --[requant: P=round(exp/Σexp)]-->  exp (S×S)
//           --[wide-exp: exp=wideexp(scaled)]-->  scaled (verifier binds Σexp)
//           --[scores=(scaled-mask)·2^½]-->  scores
//           --[scores=Q·Kᵀ virtual matmul]-->  Q claim + Kᵀ claim
// The produced Q / Kᵀ claims join (batch with) the core's grad-side Q / K claims,
// after which the shared Q/K/V projection paths reduce everything to `n1_op` and
// the residual x. This is single-head / single-kv (the GQA loop layers on next);
// here Q/Kᵀ stay committed so the closure is testable in isolation.
// ===========================================================================

pub struct AttnSoftmaxFwdCloseWitness<'a> {
    pub n_s_vars: usize,
    pub n_dim_vars: usize,
    pub exp_int: &'a [i128],     // S×S unnormalized exp integers (numerator of P)
    pub sum_exp_int: &'a [u128], // per query row Σexp (P's denominator, UNfolded)
    pub sum_exp_field: &'a [B],
    pub p_frac: u32,             // P's fractional bits (out_frac of the P requant)
    pub scaled: &'a [B],         // S×S masked scaled scores (= (Q·Kᵀ)·2^-½ + mask)
    pub q: &'a Matrix<B>,        // S×d (post-RoPE-cast Q)
    pub kt: &'a Matrix<B>,       // d×S (Kᵀ, post-RoPE-cast K transposed)
}


/// Prover: reduce a `P` (softmax-weights) claim to a `Q` claim + a `Kᵀ` claim,
/// forward-closing the faithful softmax (P=requant(exp/Σexp) → wide-exp → scores
/// → Q·Kᵀ). `tables`/`mask`/`half` are the public wide-exp tables, causal mask,
/// and √d log. Returns (Q claim, Kᵀ claim).
#[allow(clippy::too_many_arguments)]
pub fn prove_attn_softmax_forward_close_ext(
    wit: &AttnSoftmaxFwdCloseWitness<'_>,
    tables: &WideExpTables<B>,
    mask: &[B],
    half: u32,
    p_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (EvalClaim<E>, EvalClaim<E>, AttnSoftmaxFwdCloseProofExt) {
    let ns = wit.n_s_vars;
    // 1. P = round(exp·2^pf / Σexp) → exp claim (numerator, frac 0).
    let (exp_claim, requant) = prove_softmax_requant_matrix_ext(
        wit.exp_int, wit.sum_exp_int, wit.sum_exp_field, wit.p_frac, 0, ns, ns, p_claim, transcript,
    );
    // 2. exp = wideexp(scaled) → scaled claim.
    let (scaled_claim, wide_exp) = prove_wide_exp_matrix_ext(wit.scaled, ns, ns, tables, &exp_claim, transcript);
    // 3. scores = (scaled − mask)·2^½.
    let mask_at = eval_base_at_ext(mask, &scaled_claim.point);
    let scores_claim = EvalClaim {
        point: scaled_claim.point.clone(),
        value: (scaled_claim.value - mask_at) * lift(pow2::<B>(half as i32)),
    };
    // 4. scores = Q·Kᵀ → Q claim + Kᵀ claim (both virtual).
    let (q_claim, kt_claim, qk_matmul) = prove_matmul_virtual_ext(wit.q, wit.kt, &scores_claim, transcript);
    (q_claim, kt_claim, AttnSoftmaxFwdCloseProofExt { requant, wide_exp, qk_matmul })
}



// ===========================================================================
// CLEAN ATTENTION-BLOCK SGD STEP (single head, committed activations).
//
// The attention analogue of `prove_mlp_block_sgd_step_ext`: the PROVEN training
// step for one attention block. REDUCED form — drive from the four W'-claims
// (Wq'/Wk'/Wv'/Wo') + committed grad_out, NOT from a block grad_x. Clean
// arithmetic (fp8/bf16/RoPE/√d cast VJPs skipped; P committed), exactly matching
// the MLP SGD step's fidelity. Forward:
//   normed = RMSNorm(x); Q=normed·Wq; K=normed·Wk; V=normed·Wv;
//   scores = Q·Kᵀ; P = softmax(scores); av = P·V; out = av·Wo
// Argument (claims flow OUTPUT→INPUT):
//   1. SGD splits (q/k/v/o): W'-claim → W-anchor + grad_W-claim.
//   2. weight-grad matmuls (both virtual):
//        grad_Wo = avᵀ·grad_out       → av        + grad_out #1
//        grad_Wq = normedᵀ·grad_Q     → normed #1 + grad_Q
//        grad_Wk = normedᵀ·grad_K     → normed #2 + grad_K
//        grad_Wv = normedᵀ·grad_V     → normed #3 + grad_V
//   3. gradient diamond:
//        grad_Q = grad_scores·K       → grad_scores #1 + K
//        grad_K = grad_scoresᵀ·Q      → grad_scores #2 + Q
//        batch grad_scores; d-softmax → grad_P + P #1
//        grad_V = Pᵀ·grad_av          → P #2 + grad_av #1
//        grad_P = grad_av·Vᵀ          → grad_av #2 + V #1
//        batch grad_av; Wo bwd (opens Wo) → grad_out #2; batch grad_out
//   4. forward closure:
//        av = P·V                     → P #3 + V #2
//        batch P #1..#3 → P anchor (committed)
//        batch V #1,#2; V = normed·Wv (opens Wv) → normed #4
//        Q = normed·Wq (opens Wq) → normed #5;  K = normed·Wk (opens Wk) → normed #6
//        batch normed #1..#6; RMSNorm → x anchor
// Opens x + grad_out + P + Wq/Wk/Wv/Wo (each weight twice: SGD point + forward
// matmul / Wo backward). Correct iff all seven anchors open. The attention-block
// training analogue of the argmax==12366 / MLP-SGD milestone.
// ===========================================================================

pub struct AttnBlockSgdWitness<'a> {
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_dim_vars: usize,
    pub rms: RmsNormParams,
    pub lr: B,
    pub x: &'a [B],
    pub x_real: &'a [f64],
    pub normed: &'a Matrix<B>,   // S×dm
    pub normed_t: &'a Matrix<B>, // dm×S
    pub q: &'a Matrix<B>,        // S×d
    pub k: &'a Matrix<B>,        // S×d
    pub v: &'a Matrix<B>,        // S×d
    pub v_t: &'a Matrix<B>,      // d×S
    pub p: &'a Matrix<B>,        // S×S
    pub p_t: &'a Matrix<B>,      // S×S
    pub av: &'a Matrix<B>,       // S×d
    pub av_t: &'a Matrix<B>,     // d×S
    pub grad_out: &'a Matrix<B>, // S×dm
    pub grad_av: &'a Matrix<B>,  // S×d
    pub grad_p: &'a [B],         // S×S
    pub grad_scores: &'a Matrix<B>,   // S×S
    pub grad_scores_t: &'a Matrix<B>, // S×S
    pub grad_q: &'a Matrix<B>,   // S×d
    pub grad_k: &'a Matrix<B>,   // S×d
    pub grad_v: &'a Matrix<B>,   // S×d
    pub grad_w_q: &'a [B],       // dm×d
    pub grad_w_k: &'a [B],       // dm×d
    pub grad_w_v: &'a [B],       // dm×d
    pub grad_w_o: &'a [B],       // d×dm
    pub w: &'a AttnBlockBwdWeights<'a>,
}



/// Prover: reduce the four W'-claims (+ committed grad_out) to the x, grad_out, P,
/// and Wq/Wk/Wv/Wo anchors.
pub fn prove_attn_block_sgd_step_ext(
    pcs: &LigeroPcs,
    wit: &AttnBlockSgdWitness<'_>,
    wq_prime_claim: &EvalClaim<E>,
    wk_prime_claim: &EvalClaim<E>,
    wv_prime_claim: &EvalClaim<E>,
    wo_prime_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (AttnBlockSgdClaims, AttnBlockSgdProofExt) {
    let ns = wit.n_s_vars;

    // 1. SGD splits.
    let (wo_claim, grad_wo_claim, sgd_o) = prove_sgd_update_ext(wit.grad_w_o, wit.lr, wo_prime_claim, transcript);
    let (wq_claim, grad_wq_claim, sgd_q) = prove_sgd_update_ext(wit.grad_w_q, wit.lr, wq_prime_claim, transcript);
    let (wk_claim, grad_wk_claim, sgd_k) = prove_sgd_update_ext(wit.grad_w_k, wit.lr, wk_prime_claim, transcript);
    let (wv_claim, grad_wv_claim, sgd_v) = prove_sgd_update_ext(wit.grad_w_v, wit.lr, wv_prime_claim, transcript);

    // 2. weight-gradient matmuls (both virtual).
    let (av_claim, grad_out_claim_1, bwd_o) = prove_backward_matmul_ext(wit.av_t, wit.grad_out, ns, &grad_wo_claim, transcript);
    let (normed_claim_1, grad_q_claim, bwd_q) = prove_backward_matmul_ext(wit.normed_t, wit.grad_q, ns, &grad_wq_claim, transcript);
    let (normed_claim_2, grad_k_claim, bwd_k) = prove_backward_matmul_ext(wit.normed_t, wit.grad_k, ns, &grad_wk_claim, transcript);
    let (normed_claim_3, grad_v_claim, bwd_v) = prove_backward_matmul_ext(wit.normed_t, wit.grad_v, ns, &grad_wv_claim, transcript);

    // 3. gradient diamond.
    let (gs_claim_1, k_claim_1, qk_q) = prove_matmul_virtual_ext(wit.grad_scores, wit.k, &grad_q_claim, transcript);
    let (gst_claim, q_claim_1, qk_k) = prove_matmul_virtual_ext(wit.grad_scores_t, wit.q, &grad_k_claim, transcript);
    let gs_claim_2 = transpose_claim(&gst_claim, ns);
    let (gs_claim, gs_batch) = prove_batch_two_ext(
        &wit.grad_scores.evals, 2 * ns, &gs_claim_1.point, gs_claim_1.value, &gs_claim_2.point, gs_claim_2.value, transcript,
    );
    let (grad_p_claim, p_claim_1, dsoftmax) = prove_dsoftmax_matrix_ext(&wit.p.evals, wit.grad_p, ns, ns, &gs_claim, transcript);
    let (pt_claim, gav_claim_1, av_v) = prove_matmul_virtual_ext(wit.p_t, wit.grad_av, &grad_v_claim, transcript);
    let p_claim_2 = transpose_claim(&pt_claim, ns);
    let (gav_claim_2, vt_claim, av_p) = prove_matmul_virtual_ext(wit.grad_av, wit.v_t, &grad_p_claim, transcript);
    let v_claim_1 = transpose_claim(&vt_claim, ns);
    let (grad_av_claim, gav_batch) = prove_batch_two_ext(
        &wit.grad_av.evals, ns + wit.n_dim_vars, &gav_claim_1.point, gav_claim_1.value, &gav_claim_2.point,
        gav_claim_2.value, transcript,
    );
    let (grad_out_claim_2, wo_bwd) =
        prove_attn_wo_backward_ext(pcs, wit.grad_out, wit.w.wo, wit.w.wo_prover, &grad_av_claim, transcript);
    let (grad_out_claim, grad_out_batch) = prove_batch_two_ext(
        &wit.grad_out.evals, ns + wit.n_model_vars, &grad_out_claim_1.point, grad_out_claim_1.value,
        &grad_out_claim_2.point, grad_out_claim_2.value, transcript,
    );

    // 4. forward closure.
    let (p_claim_3, v_claim_2, av_had) = prove_matmul_virtual_ext(wit.p, wit.v, &av_claim, transcript);
    let (p_claim, p_batch) = prove_batch_n_ext_local(&wit.p.evals, 2 * ns, &[p_claim_1, p_claim_2, p_claim_3], transcript);
    let (v_claim, v_batch) = prove_batch_two_ext(
        &wit.v.evals, ns + wit.n_dim_vars, &v_claim_1.point, v_claim_1.value, &v_claim_2.point, v_claim_2.value, transcript,
    );
    let (normed_claim_4, mm_v_fwd) = prove_chained_matmul_ext(pcs, wit.normed, wit.w.wv, wit.w.wv_prover, &v_claim, transcript);
    let (normed_claim_5, mm_q_fwd) = prove_chained_matmul_ext(pcs, wit.normed, wit.w.wq, wit.w.wq_prover, &q_claim_1, transcript);
    let (normed_claim_6, mm_k_fwd) = prove_chained_matmul_ext(pcs, wit.normed, wit.w.wk, wit.w.wk_prover, &k_claim_1, transcript);
    let (normed_claim, normed_batch) = prove_batch_n_ext_local(
        &wit.normed.evals, ns + wit.n_model_vars,
        &[normed_claim_1, normed_claim_2, normed_claim_3, normed_claim_4, normed_claim_5, normed_claim_6], transcript,
    );
    let (x_claim, fwd_rmsnorm) =
        prove_rmsnorm_matrix_chained_ext(wit.x, wit.x_real, &wit.rms, ns, &normed_claim, transcript);

    (
        AttnBlockSgdClaims { x: x_claim, grad_out: grad_out_claim, p: p_claim, wq: wq_claim, wk: wk_claim, wv: wv_claim, wo: wo_claim },
        AttnBlockSgdProofExt {
            sgd_o, sgd_q, sgd_k, sgd_v, bwd_o, bwd_q, bwd_k, bwd_v, qk_q, qk_k, gs_batch, dsoftmax, av_v, av_p,
            gav_batch, wo_bwd, grad_out_batch, av_had, p_batch, v_batch, mm_v_fwd, mm_q_fwd, mm_k_fwd, normed_batch,
            fwd_rmsnorm,
        },
    )
}



/// Local re-exports of the batch-N ext argument (avoids threading the faithful
/// module's re-export; the underlying primitive is `stark::attn::ext`'s).
fn prove_batch_n_ext_local(
    f: &[B], n_vars: usize, claims: &[EvalClaim<E>], transcript: &mut Transcript,
) -> (EvalClaim<E>, BatchTwoProofExt) {
    crate::stark::attn::ext::prove_batch_n_ext(f, n_vars, claims, transcript)
}

// ===========================================================================
// ATTENTION-BLOCK SGD STEP with fp32 MASTER WEIGHTS (weight-only quant, single
// head, clean diamond). The attention analogue of `prove_mlp_block_master_sgd
// _step_ext`: each weight is a fine-grid MASTER `W_m` (committed); the forward
// uses `W_fp8 = fp8(W_m)` as VIRTUAL operands (both-virtual matmuls, so the fp8
// weights are NOT committed) tied to the masters by rounding casts; the updates
// `W_m' = W_m − lr·grad_W` are EXACT on the fine grid. Same reduced-form spine as
// `prove_attn_block_sgd_step_ext` with the Wo backward + Q/K/V forward matmuls
// made virtual + a cast/master-batch tie per weight. Opens ONLY x + grad_out + P
// + the four masters (P still committed, clean diamond).
// ===========================================================================

/// fp8 forward weights (virtual) + committed fine-grid masters (same row-major
/// layout as the weight). `wo_t_mat` = Woᵀ (dm×d) for the virtual Wo backward.
pub struct AttnMasterWeights<'a> {
    pub wq_fp8_mat: &'a Matrix<B>,
    pub wq_fp8: &'a [Fp8],
    pub master_q: &'a [B],
    pub wk_fp8_mat: &'a Matrix<B>,
    pub wk_fp8: &'a [Fp8],
    pub master_k: &'a [B],
    pub wv_fp8_mat: &'a Matrix<B>,
    pub wv_fp8: &'a [Fp8],
    pub master_v: &'a [B],
    pub wo_fp8: &'a [Fp8],
    pub master_o: &'a [B],
    pub wo_t_mat: &'a Matrix<B>, // Woᵀ (dm×d)
    pub master_frac: u32,
}



/// Prover: reduce the four master `W_m'` claims (+ committed grad_out) to the x,
/// grad_out, P, and Wq/Wk/Wv/Wo MASTER anchors.
pub fn prove_attn_block_master_sgd_step_ext(
    wit: &AttnBlockSgdWitness<'_>,
    mw: &AttnMasterWeights<'_>,
    wq_prime_claim: &EvalClaim<E>,
    wk_prime_claim: &EvalClaim<E>,
    wv_prime_claim: &EvalClaim<E>,
    wo_prime_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (AttnBlockMasterSgdClaims, AttnBlockMasterSgdProofExt) {
    let (ns, nm, nd) = (wit.n_s_vars, wit.n_model_vars, wit.n_dim_vars);
    let mf = mw.master_frac;

    // 1. SGD splits (on masters) → master #2 + grad_W.
    let (master_o_2, grad_wo_claim, sgd_o) = prove_sgd_update_ext(wit.grad_w_o, wit.lr, wo_prime_claim, transcript);
    let (master_q_2, grad_wq_claim, sgd_q) = prove_sgd_update_ext(wit.grad_w_q, wit.lr, wq_prime_claim, transcript);
    let (master_k_2, grad_wk_claim, sgd_k) = prove_sgd_update_ext(wit.grad_w_k, wit.lr, wk_prime_claim, transcript);
    let (master_v_2, grad_wv_claim, sgd_v) = prove_sgd_update_ext(wit.grad_w_v, wit.lr, wv_prime_claim, transcript);

    // 2. weight-gradient matmuls (both virtual).
    let (av_claim, grad_out_claim_1, bwd_o) = prove_backward_matmul_ext(wit.av_t, wit.grad_out, ns, &grad_wo_claim, transcript);
    let (normed_claim_1, grad_q_claim, bwd_q) = prove_backward_matmul_ext(wit.normed_t, wit.grad_q, ns, &grad_wq_claim, transcript);
    let (normed_claim_2, grad_k_claim, bwd_k) = prove_backward_matmul_ext(wit.normed_t, wit.grad_k, ns, &grad_wk_claim, transcript);
    let (normed_claim_3, grad_v_claim, bwd_v) = prove_backward_matmul_ext(wit.normed_t, wit.grad_v, ns, &grad_wv_claim, transcript);

    // 3. gradient diamond.
    let (gs_claim_1, k_claim_1, qk_q) = prove_matmul_virtual_ext(wit.grad_scores, wit.k, &grad_q_claim, transcript);
    let (gst_claim, q_claim_1, qk_k) = prove_matmul_virtual_ext(wit.grad_scores_t, wit.q, &grad_k_claim, transcript);
    let gs_claim_2 = transpose_claim(&gst_claim, ns);
    let (gs_claim, gs_batch) = prove_batch_two_ext(
        &wit.grad_scores.evals, 2 * ns, &gs_claim_1.point, gs_claim_1.value, &gs_claim_2.point, gs_claim_2.value, transcript,
    );
    let (grad_p_claim, p_claim_1, dsoftmax) = prove_dsoftmax_matrix_ext(&wit.p.evals, wit.grad_p, ns, ns, &gs_claim, transcript);
    let (pt_claim, gav_claim_1, av_v) = prove_matmul_virtual_ext(wit.p_t, wit.grad_av, &grad_v_claim, transcript);
    let p_claim_2 = transpose_claim(&pt_claim, ns);
    let (gav_claim_2, vt_claim, av_p) = prove_matmul_virtual_ext(wit.grad_av, wit.v_t, &grad_p_claim, transcript);
    let v_claim_1 = transpose_claim(&vt_claim, ns);
    let (grad_av_claim, gav_batch) = prove_batch_two_ext(
        &wit.grad_av.evals, ns + nd, &gav_claim_1.point, gav_claim_1.value, &gav_claim_2.point, gav_claim_2.value, transcript,
    );
    // grad_av = grad_out·Woᵀ (VIRTUAL) → grad_out #2 + Wo_fp8.
    let (grad_out_claim_2, wo_t_claim, wo_bwd) =
        prove_matmul_virtual_ext(wit.grad_out, mw.wo_t_mat, &grad_av_claim, transcript);
    let wo_fp8_claim = transpose_claim(&wo_t_claim, nd);
    let (grad_out_claim, grad_out_batch) = prove_batch_two_ext(
        &wit.grad_out.evals, ns + nm, &grad_out_claim_1.point, grad_out_claim_1.value, &grad_out_claim_2.point,
        grad_out_claim_2.value, transcript,
    );

    // 4. forward closure.
    let (p_claim_3, v_claim_2, av_had) = prove_matmul_virtual_ext(wit.p, wit.v, &av_claim, transcript);
    let (p_claim, p_batch) = prove_batch_n_ext_local(&wit.p.evals, 2 * ns, &[p_claim_1, p_claim_2, p_claim_3], transcript);
    let (v_claim, v_batch) = prove_batch_two_ext(
        &wit.v.evals, ns + nd, &v_claim_1.point, v_claim_1.value, &v_claim_2.point, v_claim_2.value, transcript,
    );
    // V/Q/K = normed·W (VIRTUAL) → normed # + W_fp8.
    let (normed_claim_4, wv_fp8_claim, mm_v_fwd) = prove_matmul_virtual_ext(wit.normed, mw.wv_fp8_mat, &v_claim, transcript);
    let (normed_claim_5, wq_fp8_claim, mm_q_fwd) = prove_matmul_virtual_ext(wit.normed, mw.wq_fp8_mat, &q_claim_1, transcript);
    let (normed_claim_6, wk_fp8_claim, mm_k_fwd) = prove_matmul_virtual_ext(wit.normed, mw.wk_fp8_mat, &k_claim_1, transcript);
    let (normed_claim, normed_batch) = prove_batch_n_ext_local(
        &wit.normed.evals, ns + nm,
        &[normed_claim_1, normed_claim_2, normed_claim_3, normed_claim_4, normed_claim_5, normed_claim_6], transcript,
    );
    let (x_claim, fwd_rmsnorm) = prove_rmsnorm_matrix_chained_ext(wit.x, wit.x_real, &wit.rms, ns, &normed_claim, transcript);

    // Master ties: W_fp8 = fp8(W_m) → master #1; batch with the SGD master #2.
    let (mq1, cast_q) = prove_cast_chained_ext::<Fp8>(mw.master_q, mw.wq_fp8, nm + nd, mf, &wq_fp8_claim, transcript);
    let (master_q, master_batch_q) = prove_batch_two_ext(mw.master_q, nm + nd, &mq1.point, mq1.value, &master_q_2.point, master_q_2.value, transcript);
    let (mk1, cast_k) = prove_cast_chained_ext::<Fp8>(mw.master_k, mw.wk_fp8, nm + nd, mf, &wk_fp8_claim, transcript);
    let (master_k, master_batch_k) = prove_batch_two_ext(mw.master_k, nm + nd, &mk1.point, mk1.value, &master_k_2.point, master_k_2.value, transcript);
    let (mv1, cast_v) = prove_cast_chained_ext::<Fp8>(mw.master_v, mw.wv_fp8, nm + nd, mf, &wv_fp8_claim, transcript);
    let (master_v, master_batch_v) = prove_batch_two_ext(mw.master_v, nm + nd, &mv1.point, mv1.value, &master_v_2.point, master_v_2.value, transcript);
    let (mo1, cast_o) = prove_cast_chained_ext::<Fp8>(mw.master_o, mw.wo_fp8, nd + nm, mf, &wo_fp8_claim, transcript);
    let (master_o, master_batch_o) = prove_batch_two_ext(mw.master_o, nd + nm, &mo1.point, mo1.value, &master_o_2.point, master_o_2.value, transcript);

    (
        AttnBlockMasterSgdClaims { x: x_claim, grad_out: grad_out_claim, p: p_claim, master_q, master_k, master_v, master_o },
        AttnBlockMasterSgdProofExt {
            sgd_o, sgd_q, sgd_k, sgd_v, bwd_o, bwd_q, bwd_k, bwd_v, qk_q, qk_k, gs_batch, dsoftmax, av_v, av_p, gav_batch,
            wo_bwd, grad_out_batch, av_had, p_batch, v_batch, mm_v_fwd, mm_q_fwd, mm_k_fwd, normed_batch, fwd_rmsnorm,
            cast_q, cast_k, cast_v, cast_o, master_batch_q, master_batch_k, master_batch_v, master_batch_o,
        },
    )
}



// ===========================================================================
// ATTENTION block-backward-SGD UNIT (the full-model SGD spine's per-block attn
// unit, single head, clean-diamond / weight-only-quant / fp32-master, matching
// cdd8a79). grad_x-DRIVEN (chains in the spine) AND emits master updates: reduces
// a grad_x claim + the four W_m' claims → grad_out (produced, chains up) + x + P +
// Wq/Wk/Wv/Wo masters. It is the master SGD (cdd8a79) with a grad_x TOP (d-RMSNorm
// + 3-way residual split + proj backward producing grad_Q/K/V#proj) + the
// reconciliation batches (grad_Q#proj = grad_Q#weight-grad) + grad_out produced.
// ===========================================================================

pub struct AttnBwdSgdWeights<'a> {
    pub wq_fp8_mat: &'a Matrix<B>, // dm×d
    pub wq_t_mat: &'a Matrix<B>,   // d×dm (Wqᵀ, for the proj backward)
    pub wq_fp8: &'a [Fp8],
    pub master_q: &'a [B],
    pub wk_fp8_mat: &'a Matrix<B>,
    pub wk_t_mat: &'a Matrix<B>,
    pub wk_fp8: &'a [Fp8],
    pub master_k: &'a [B],
    pub wv_fp8_mat: &'a Matrix<B>,
    pub wv_t_mat: &'a Matrix<B>,
    pub wv_fp8: &'a [Fp8],
    pub master_v: &'a [B],
    pub wo_fp8: &'a [Fp8],
    pub master_o: &'a [B],
    pub wo_t_mat: &'a Matrix<B>, // dm×d (Woᵀ)
    pub master_frac: u32,
}

pub struct AttnBwdSgdWitness<'a> {
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_dim_vars: usize,
    pub rms: RmsNormParams,
    pub lr: B,
    pub x: &'a [B],
    pub x_real: &'a [f64],
    pub normed: &'a Matrix<B>,
    pub normed_t: &'a Matrix<B>,
    pub q: &'a Matrix<B>,
    pub k: &'a Matrix<B>,
    pub v: &'a Matrix<B>,
    pub v_t: &'a Matrix<B>,
    pub p: &'a Matrix<B>,
    pub p_t: &'a Matrix<B>,
    pub av: &'a Matrix<B>,
    pub av_t: &'a Matrix<B>,
    pub grad_out: &'a Matrix<B>, // produced (grad w.r.t. attn output)
    pub grad_av: &'a Matrix<B>,
    pub grad_p: &'a [B],
    pub grad_scores: &'a Matrix<B>,
    pub grad_scores_t: &'a Matrix<B>,
    pub grad_q: &'a Matrix<B>,
    pub grad_k: &'a Matrix<B>,
    pub grad_v: &'a Matrix<B>,
    pub grad_normed: &'a [B],
    pub grad_normed_q: &'a [B],
    pub grad_normed_k: &'a [B],
    pub grad_w_q: &'a [B],
    pub grad_w_k: &'a [B],
    pub grad_w_v: &'a [B],
    pub grad_w_o: &'a [B],
}



/// Prover for the attention block-backward-SGD unit.
pub fn prove_attn_bwd_sgd_ext(
    wit: &AttnBwdSgdWitness<'_>,
    w: &AttnBwdSgdWeights<'_>,
    grad_x_claim: &EvalClaim<E>,
    wq_prime: &EvalClaim<E>,
    wk_prime: &EvalClaim<E>,
    wv_prime: &EvalClaim<E>,
    wo_prime: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (AttnBwdSgdClaims, AttnBwdSgdProofExt) {
    let (ns, nm, nd) = (wit.n_s_vars, wit.n_model_vars, wit.n_dim_vars);
    let mf = w.master_frac;

    // TOP: drms → grad_normed + x#drms; 3-way residual split (reveal q,k; v = rest).
    let (grad_normed_claim, x_drms, drms) =
        prove_drmsnorm_matrix_chained_ext(wit.grad_normed, wit.x, wit.x_real, &wit.rms, ns, grad_x_claim, transcript);
    let gnq_at = eval_base_at_ext(wit.grad_normed_q, &grad_normed_claim.point);
    let gnk_at = eval_base_at_ext(wit.grad_normed_k, &grad_normed_claim.point);
    transcript.absorb_ext_slice(&[gnq_at, gnk_at]);
    let rho = grad_normed_claim.point.clone();
    let gnq = EvalClaim { point: rho.clone(), value: gnq_at };
    let gnk = EvalClaim { point: rho.clone(), value: gnk_at };
    let gnv = EvalClaim { point: rho.clone(), value: grad_normed_claim.value - gnq_at - gnk_at };
    // proj backward (virtual): grad_normed_leg = grad_LEG·Wᵀ → grad_LEG#proj + wfp8#proj.
    let (grad_q_proj, wq_t_c, mm_q_proj) = prove_matmul_virtual_ext(wit.grad_q, w.wq_t_mat, &gnq, transcript);
    let wq_fp8_proj = transpose_claim(&wq_t_c, nm);
    let (grad_k_proj, wk_t_c, mm_k_proj) = prove_matmul_virtual_ext(wit.grad_k, w.wk_t_mat, &gnk, transcript);
    let wk_fp8_proj = transpose_claim(&wk_t_c, nm);
    let (grad_v_proj, wv_t_c, mm_v_proj) = prove_matmul_virtual_ext(wit.grad_v, w.wv_t_mat, &gnv, transcript);
    let wv_fp8_proj = transpose_claim(&wv_t_c, nm);

    // SGD splits + weight-grad matmuls.
    let (master_o_2, gwo, sgd_o) = prove_sgd_update_ext(wit.grad_w_o, wit.lr, wo_prime, transcript);
    let (master_q_2, gwq, sgd_q) = prove_sgd_update_ext(wit.grad_w_q, wit.lr, wq_prime, transcript);
    let (master_k_2, gwk, sgd_k) = prove_sgd_update_ext(wit.grad_w_k, wit.lr, wk_prime, transcript);
    let (master_v_2, gwv, sgd_v) = prove_sgd_update_ext(wit.grad_w_v, wit.lr, wv_prime, transcript);
    let (av_claim, grad_out_1, bwd_o) = prove_backward_matmul_ext(wit.av_t, wit.grad_out, ns, &gwo, transcript);
    let (normed_1, grad_q_wg, bwd_q) = prove_backward_matmul_ext(wit.normed_t, wit.grad_q, ns, &gwq, transcript);
    let (normed_2, grad_k_wg, bwd_k) = prove_backward_matmul_ext(wit.normed_t, wit.grad_k, ns, &gwk, transcript);
    let (normed_3, grad_v_wg, bwd_v) = prove_backward_matmul_ext(wit.normed_t, wit.grad_v, ns, &gwv, transcript);
    // batch grad_Q/K/V (proj + weight-grad).
    let (grad_q_claim, gq_batch) = prove_batch_two_ext(&wit.grad_q.evals, ns + nd, &grad_q_proj.point, grad_q_proj.value, &grad_q_wg.point, grad_q_wg.value, transcript);
    let (grad_k_claim, gk_batch) = prove_batch_two_ext(&wit.grad_k.evals, ns + nd, &grad_k_proj.point, grad_k_proj.value, &grad_k_wg.point, grad_k_wg.value, transcript);
    let (grad_v_claim, gv_batch) = prove_batch_two_ext(&wit.grad_v.evals, ns + nd, &grad_v_proj.point, grad_v_proj.value, &grad_v_wg.point, grad_v_wg.value, transcript);

    // diamond (cdd8a79).
    let (gs_claim_1, k_claim_1, qk_q) = prove_matmul_virtual_ext(wit.grad_scores, wit.k, &grad_q_claim, transcript);
    let (gst_claim, q_claim_1, qk_k) = prove_matmul_virtual_ext(wit.grad_scores_t, wit.q, &grad_k_claim, transcript);
    let gs_claim_2 = transpose_claim(&gst_claim, ns);
    let (gs_claim, gs_batch) = prove_batch_two_ext(&wit.grad_scores.evals, 2 * ns, &gs_claim_1.point, gs_claim_1.value, &gs_claim_2.point, gs_claim_2.value, transcript);
    let (grad_p_claim, p_claim_1, dsoftmax) = prove_dsoftmax_matrix_ext(&wit.p.evals, wit.grad_p, ns, ns, &gs_claim, transcript);
    let (pt_claim, gav_claim_1, av_v) = prove_matmul_virtual_ext(wit.p_t, wit.grad_av, &grad_v_claim, transcript);
    let p_claim_2 = transpose_claim(&pt_claim, ns);
    let (gav_claim_2, vt_claim, av_p) = prove_matmul_virtual_ext(wit.grad_av, wit.v_t, &grad_p_claim, transcript);
    let v_claim_1 = transpose_claim(&vt_claim, ns);
    let (grad_av_claim, gav_batch) = prove_batch_two_ext(&wit.grad_av.evals, ns + nd, &gav_claim_1.point, gav_claim_1.value, &gav_claim_2.point, gav_claim_2.value, transcript);
    let (grad_out_2, wo_t_claim, wo_bwd) = prove_matmul_virtual_ext(wit.grad_out, w.wo_t_mat, &grad_av_claim, transcript);
    let wo_fp8_claim = transpose_claim(&wo_t_claim, nd);
    let (grad_out_claim, grad_out_batch) = prove_batch_two_ext(&wit.grad_out.evals, ns + nm, &grad_out_1.point, grad_out_1.value, &grad_out_2.point, grad_out_2.value, transcript);

    // forward closure.
    let (p_claim_3, v_claim_2, av_had) = prove_matmul_virtual_ext(wit.p, wit.v, &av_claim, transcript);
    let (p_claim, p_batch) = prove_batch_n_ext_local(&wit.p.evals, 2 * ns, &[p_claim_1, p_claim_2, p_claim_3], transcript);
    let (v_claim, v_batch) = prove_batch_two_ext(&wit.v.evals, ns + nd, &v_claim_1.point, v_claim_1.value, &v_claim_2.point, v_claim_2.value, transcript);
    let (normed_4, wv_fp8_fwd, mm_v_fwd) = prove_matmul_virtual_ext(wit.normed, w.wv_fp8_mat, &v_claim, transcript);
    let (normed_5, wq_fp8_fwd, mm_q_fwd) = prove_matmul_virtual_ext(wit.normed, w.wq_fp8_mat, &q_claim_1, transcript);
    let (normed_6, wk_fp8_fwd, mm_k_fwd) = prove_matmul_virtual_ext(wit.normed, w.wk_fp8_mat, &k_claim_1, transcript);
    let (normed_claim, normed_batch) = prove_batch_n_ext_local(&wit.normed.evals, ns + nm, &[normed_1, normed_2, normed_3, normed_4, normed_5, normed_6], transcript);
    let (x_fwd, fwd_rmsnorm) = prove_rmsnorm_matrix_chained_ext(wit.x, wit.x_real, &wit.rms, ns, &normed_claim, transcript);
    let (x_claim, x_batch) = prove_batch_two_ext(wit.x, ns + nm, &x_drms.point, x_drms.value, &x_fwd.point, x_fwd.value, transcript);

    // master ties: batch wq/wk/wv fp8 (proj + fwd) → cast → master; wo only from wo_bwd.
    let (wq_fp8_claim, wq_fp8_batch) = prove_batch_two_ext(&w.wq_fp8_mat.evals, nm + nd, &wq_fp8_proj.point, wq_fp8_proj.value, &wq_fp8_fwd.point, wq_fp8_fwd.value, transcript);
    let (wk_fp8_claim, wk_fp8_batch) = prove_batch_two_ext(&w.wk_fp8_mat.evals, nm + nd, &wk_fp8_proj.point, wk_fp8_proj.value, &wk_fp8_fwd.point, wk_fp8_fwd.value, transcript);
    let (wv_fp8_claim, wv_fp8_batch) = prove_batch_two_ext(&w.wv_fp8_mat.evals, nm + nd, &wv_fp8_proj.point, wv_fp8_proj.value, &wv_fp8_fwd.point, wv_fp8_fwd.value, transcript);
    let (mq1, cast_q) = prove_cast_chained_ext::<Fp8>(w.master_q, w.wq_fp8, nm + nd, mf, &wq_fp8_claim, transcript);
    let (master_q, master_batch_q) = prove_batch_two_ext(w.master_q, nm + nd, &mq1.point, mq1.value, &master_q_2.point, master_q_2.value, transcript);
    let (mk1, cast_k) = prove_cast_chained_ext::<Fp8>(w.master_k, w.wk_fp8, nm + nd, mf, &wk_fp8_claim, transcript);
    let (master_k, master_batch_k) = prove_batch_two_ext(w.master_k, nm + nd, &mk1.point, mk1.value, &master_k_2.point, master_k_2.value, transcript);
    let (mv1, cast_v) = prove_cast_chained_ext::<Fp8>(w.master_v, w.wv_fp8, nm + nd, mf, &wv_fp8_claim, transcript);
    let (master_v, master_batch_v) = prove_batch_two_ext(w.master_v, nm + nd, &mv1.point, mv1.value, &master_v_2.point, master_v_2.value, transcript);
    let (mo1, cast_o) = prove_cast_chained_ext::<Fp8>(w.master_o, w.wo_fp8, nd + nm, mf, &wo_fp8_claim, transcript);
    let (master_o, master_batch_o) = prove_batch_two_ext(w.master_o, nd + nm, &mo1.point, mo1.value, &master_o_2.point, master_o_2.value, transcript);

    (
        AttnBwdSgdClaims { grad_out: grad_out_claim, x: x_claim, p: p_claim, master_q, master_k, master_v, master_o },
        AttnBwdSgdProofExt {
            drms, gnq_at, gnk_at, mm_q_proj, mm_k_proj, mm_v_proj, sgd_o, sgd_q, sgd_k, sgd_v, bwd_o, bwd_q, bwd_k, bwd_v,
            gq_batch, gk_batch, gv_batch, qk_q, qk_k, gs_batch, dsoftmax, av_v, av_p, gav_batch, wo_bwd, grad_out_batch,
            av_had, p_batch, v_batch, mm_v_fwd, mm_q_fwd, mm_k_fwd, normed_batch, fwd_rmsnorm, x_batch, wq_fp8_batch,
            wk_fp8_batch, wv_fp8_batch, cast_q, cast_k, cast_v, cast_o, master_batch_q, master_batch_k, master_batch_v,
            master_batch_o,
        },
    )
}



// ===========================================================================
// GQA MASTER-WEIGHT ATTENTION-BLOCK SGD STEP (task 2). The GQA generalization of
// `prove_attn_block_master_sgd_step_ext`: n_q q-heads reading n_kv shared kv-groups
// (group = n_q/n_kv). Clean diamond (fp8/RoPE/√d skipped, P committed), weight-only
// quant with fp32 masters — each weight (per q-head Wq/Wo, per kv-group Wk/Wv) is a
// committed fine-grid master, forward uses fp8(master) as VIRTUAL operands, update
// W_m' = W_m − lr·grad_W exact on the fine grid. Weights committed PER HEAD/GROUP
// (not fused — orthogonal commit-cost optimization). Drives from the per-head/group
// W_m' claims + committed grad_out.
//
// The GQA coupling: K_g/V_g are shared across a group's q-heads, so the weight
// gradients grad_Wk_g/grad_Wv_g contract the GROUP gradients grad_K_g/grad_V_g,
// which are SUMS over the group: grad_K_g = Σ_{h∈g} grad_scores_hᵀ·Q_h,
// grad_V_g = Σ_{h∈g} P_hᵀ·grad_av_h. The SGD split yields a grad_K_g/grad_V_g
// claim; the diamond DECOMPOSES it over the group's heads via reveals (verifier
// checks Σ), exactly like `prove_attn_core_backward_gqa_ext`. group=1 (MHA) is the
// degenerate case (no reveal — the single head IS the group gradient).
// ===========================================================================

/// Per-head/group committed fp8 forward weights + fine-grid masters.
pub struct AttnGqaMasterWeights<'a> {
    // per q-head
    pub wq_fp8_mat: &'a [Matrix<B>], // n_q, dm×d
    pub wq_fp8: &'a [Vec<Fp8>],
    pub master_q: &'a [Vec<B>],
    pub wo_fp8: &'a [Vec<Fp8>], // n_q, d×dm
    pub master_o: &'a [Vec<B>],
    pub wo_t_mat: &'a [Matrix<B>], // n_q, dm×d (Wo_hᵀ)
    // per kv-group
    pub wk_fp8_mat: &'a [Matrix<B>], // n_kv, dm×d
    pub wk_fp8: &'a [Vec<Fp8>],
    pub master_k: &'a [Vec<B>],
    pub wv_fp8_mat: &'a [Matrix<B>], // n_kv, dm×d
    pub wv_fp8: &'a [Vec<Fp8>],
    pub master_v: &'a [Vec<B>],
    pub master_frac: u32,
}

pub struct AttnGqaMasterSgdWitness<'a> {
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_dim_vars: usize,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub rms: RmsNormParams,
    pub lr: B,
    pub x: &'a [B],
    pub x_real: &'a [f64],
    pub normed: &'a Matrix<B>,   // S×dm
    pub normed_t: &'a Matrix<B>, // dm×S
    pub grad_out: &'a Matrix<B>, // S×dm
    // per q-head
    pub q: &'a [Matrix<B>],             // S×d
    pub p: &'a [Matrix<B>],             // S×S
    pub p_t: &'a [Matrix<B>],           // S×S
    pub av: &'a [Matrix<B>],            // S×d
    pub av_t: &'a [Matrix<B>],          // d×S
    pub grad_av: &'a [Matrix<B>],       // S×d
    pub grad_p: &'a [Vec<B>],           // S×S
    pub grad_scores: &'a [Matrix<B>],   // S×S
    pub grad_scores_t: &'a [Matrix<B>], // S×S
    pub grad_q: &'a [Matrix<B>],        // S×d
    pub grad_k_contribution: &'a [Vec<B>], // n_q, S×d (grad_scores_hᵀ·Q_h)
    pub grad_v_contribution: &'a [Vec<B>], // n_q, S×d (P_hᵀ·grad_av_h)
    pub grad_w_q: &'a [Vec<B>], // n_q, dm×d
    pub grad_w_o: &'a [Vec<B>], // n_q, d×dm
    // per kv-group
    pub k: &'a [Matrix<B>],     // S×d
    pub v: &'a [Matrix<B>],     // S×d
    pub v_t: &'a [Matrix<B>],   // d×S
    pub grad_k: &'a [Matrix<B>], // S×d (group gradient)
    pub grad_v: &'a [Matrix<B>], // S×d
    pub grad_w_k: &'a [Vec<B>], // n_kv, dm×d
    pub grad_w_v: &'a [Vec<B>], // n_kv, dm×d
}





/// Prover: reduce the per-head/group W_m' claims (+ committed grad_out) to x,
/// grad_out, the per-head P anchors, and the per-head/group MASTER anchors.
#[allow(clippy::too_many_arguments)]
pub fn prove_attn_gqa_master_sgd_step_ext(
    wit: &AttnGqaMasterSgdWitness<'_>,
    mw: &AttnGqaMasterWeights<'_>,
    wq_prime: &[EvalClaim<E>], // per q-head
    wo_prime: &[EvalClaim<E>], // per q-head
    wk_prime: &[EvalClaim<E>], // per kv-group
    wv_prime: &[EvalClaim<E>], // per kv-group
    transcript: &mut Transcript,
) -> (AttnGqaMasterSgdClaims, AttnGqaMasterSgdProofExt) {
    let (ns, nm, nd) = (wit.n_s_vars, wit.n_model_vars, wit.n_dim_vars);
    let (nq, nkv) = (wit.n_q_heads, wit.n_kv_heads);
    let group = nq / nkv;
    let mf = mw.master_frac;
    let heads_of = |g: usize| (0..nq).filter(move |h| h / group == g);

    // --- SGD splits (masters): per q-head Wo/Wq, per kv-group Wk/Wv. ---
    let mut sgd_o = Vec::with_capacity(nq);
    let mut sgd_q = Vec::with_capacity(nq);
    let mut master_o_2 = Vec::with_capacity(nq);
    let mut master_q_2 = Vec::with_capacity(nq);
    let mut grad_wo = Vec::with_capacity(nq);
    let mut grad_wq = Vec::with_capacity(nq);
    for h in 0..nq {
        let (mo2, gwo, so) = prove_sgd_update_ext(&wit.grad_w_o[h], wit.lr, &wo_prime[h], transcript);
        let (mq2, gwq, sq) = prove_sgd_update_ext(&wit.grad_w_q[h], wit.lr, &wq_prime[h], transcript);
        sgd_o.push(so); sgd_q.push(sq); master_o_2.push(mo2); master_q_2.push(mq2); grad_wo.push(gwo); grad_wq.push(gwq);
    }
    let mut sgd_k = Vec::with_capacity(nkv);
    let mut sgd_v = Vec::with_capacity(nkv);
    let mut master_k_2 = Vec::with_capacity(nkv);
    let mut master_v_2 = Vec::with_capacity(nkv);
    let mut grad_wk = Vec::with_capacity(nkv);
    let mut grad_wv = Vec::with_capacity(nkv);
    for g in 0..nkv {
        let (mk2, gwk, sk) = prove_sgd_update_ext(&wit.grad_w_k[g], wit.lr, &wk_prime[g], transcript);
        let (mv2, gwv, sv) = prove_sgd_update_ext(&wit.grad_w_v[g], wit.lr, &wv_prime[g], transcript);
        sgd_k.push(sk); sgd_v.push(sv); master_k_2.push(mk2); master_v_2.push(mv2); grad_wk.push(gwk); grad_wv.push(gwv);
    }

    // --- weight-gradient matmuls (both virtual). ---
    let mut av_claim = Vec::with_capacity(nq);
    let mut grad_out_1 = Vec::with_capacity(nq);
    let mut normed_q = Vec::with_capacity(nq);
    let mut grad_q_claim = Vec::with_capacity(nq);
    let mut bwd_o = Vec::with_capacity(nq);
    let mut bwd_q = Vec::with_capacity(nq);
    for h in 0..nq {
        let (avc, go1, bo) = prove_backward_matmul_ext(&wit.av_t[h], wit.grad_out, ns, &grad_wo[h], transcript);
        let (nq_c, gq, bq) = prove_backward_matmul_ext(wit.normed_t, &wit.grad_q[h], ns, &grad_wq[h], transcript);
        av_claim.push(avc); grad_out_1.push(go1); normed_q.push(nq_c); grad_q_claim.push(gq); bwd_o.push(bo); bwd_q.push(bq);
    }
    let mut normed_k = Vec::with_capacity(nkv);
    let mut grad_k_claim = Vec::with_capacity(nkv);
    let mut normed_v = Vec::with_capacity(nkv);
    let mut grad_v_claim = Vec::with_capacity(nkv);
    let mut bwd_k = Vec::with_capacity(nkv);
    let mut bwd_v = Vec::with_capacity(nkv);
    for g in 0..nkv {
        let (nk_c, gk, bk) = prove_backward_matmul_ext(wit.normed_t, &wit.grad_k[g], ns, &grad_wk[g], transcript);
        let (nv_c, gv, bv) = prove_backward_matmul_ext(wit.normed_t, &wit.grad_v[g], ns, &grad_wv[g], transcript);
        normed_k.push(nk_c); grad_k_claim.push(gk); normed_v.push(nv_c); grad_v_claim.push(gv); bwd_k.push(bk); bwd_v.push(bv);
    }

    // --- gradient diamond (GQA core structure, driven by grad_Q/K/V). ---
    // Phase 1: grad_Q_h = grad_scores_h·K_g → grad_scores_h#1 + K_g[collect].
    let mut gs1: Vec<EvalClaim<E>> = Vec::with_capacity(nq);
    let mut qk_q: Vec<MatmulVirtualProofExt> = Vec::with_capacity(nq);
    let mut kg_from_h: Vec<Vec<EvalClaim<E>>> = vec![Vec::new(); nkv];
    for h in 0..nq {
        let g = h / group;
        let (gs1_h, kg_h, mm) = prove_matmul_virtual_ext(&wit.grad_scores[h], &wit.k[g], &grad_q_claim[h], transcript);
        gs1.push(gs1_h); kg_from_h[g].push(kg_h); qk_q.push(mm);
    }
    // Phase 2: grad_K_g = Σ_{h∈g} grad_scores_hᵀ·Q_h (decomposition reveals).
    let mut gs2: Vec<Option<EvalClaim<E>>> = vec![None; nq];
    let mut q_anchor: Vec<Option<EvalClaim<E>>> = vec![None; nq];
    let mut kdecomp_at: Vec<Option<E>> = vec![None; nq];
    let mut kdecomp_mm: Vec<Option<MatmulVirtualProofExt>> = (0..nq).map(|_| None).collect();
    for g in 0..nkv {
        let hs: Vec<usize> = heads_of(g).collect();
        let rho = grad_k_claim[g].point.clone();
        let mut sum = crate::goldilocks::lift(B::from(0u64));
        for (idx, &h) in hs.iter().enumerate() {
            let at = if idx < hs.len() - 1 {
                let a = eval_base_at_ext(&wit.grad_k_contribution[h], &rho);
                transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&a));
                kdecomp_at[h] = Some(a);
                sum += a;
                a
            } else {
                grad_k_claim[g].value - sum
            };
            let contrib = EvalClaim { point: rho.clone(), value: at };
            let (gst_h, q_h, mm) = prove_matmul_virtual_ext(&wit.grad_scores_t[h], &wit.q[h], &contrib, transcript);
            gs2[h] = Some(transpose_claim(&gst_h, ns));
            q_anchor[h] = Some(q_h);
            kdecomp_mm[h] = Some(mm);
        }
    }
    // Phase 3: batch grad_scores_h; d-softmax; grad_P_h = grad_av_h·V_gᵀ.
    let mut gs_batch: Vec<BatchTwoProofExt> = Vec::with_capacity(nq);
    let mut dsoftmax: Vec<DsoftmaxProofExt> = Vec::with_capacity(nq);
    let mut av_p: Vec<MatmulVirtualProofExt> = Vec::with_capacity(nq);
    let mut gav1: Vec<EvalClaim<E>> = Vec::with_capacity(nq);
    let mut p1: Vec<EvalClaim<E>> = Vec::with_capacity(nq);
    let mut vg_from_h: Vec<Vec<EvalClaim<E>>> = vec![Vec::new(); nkv];
    for h in 0..nq {
        let g = h / group;
        let (gs_h, batch) = prove_batch_two_ext(
            &wit.grad_scores[h].evals, 2 * ns, &gs1[h].point, gs1[h].value, &gs2[h].as_ref().unwrap().point,
            gs2[h].as_ref().unwrap().value, transcript,
        );
        let (grad_p_h, p1_h, dsoft) = prove_dsoftmax_matrix_ext(&wit.p[h].evals, &wit.grad_p[h], ns, ns, &gs_h, transcript);
        let (gav1_h, vgt_h, mm) = prove_matmul_virtual_ext(&wit.grad_av[h], &wit.v_t[g], &grad_p_h, transcript);
        vg_from_h[g].push(transpose_claim(&vgt_h, ns));
        gs_batch.push(batch); dsoftmax.push(dsoft); av_p.push(mm); gav1.push(gav1_h); p1.push(p1_h);
    }
    // Phase 4: grad_V_g = Σ_{h∈g} P_hᵀ·grad_av_h (decomposition reveals).
    let mut gav2: Vec<Option<EvalClaim<E>>> = vec![None; nq];
    let mut p2: Vec<Option<EvalClaim<E>>> = vec![None; nq];
    let mut vdecomp_at: Vec<Option<E>> = vec![None; nq];
    let mut vdecomp_mm: Vec<Option<MatmulVirtualProofExt>> = (0..nq).map(|_| None).collect();
    for g in 0..nkv {
        let hs: Vec<usize> = heads_of(g).collect();
        let rho = grad_v_claim[g].point.clone();
        let mut sum = crate::goldilocks::lift(B::from(0u64));
        for (idx, &h) in hs.iter().enumerate() {
            let at = if idx < hs.len() - 1 {
                let a = eval_base_at_ext(&wit.grad_v_contribution[h], &rho);
                transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&a));
                vdecomp_at[h] = Some(a);
                sum += a;
                a
            } else {
                grad_v_claim[g].value - sum
            };
            let contrib = EvalClaim { point: rho.clone(), value: at };
            let (pt_h, gav2_h, mm) = prove_matmul_virtual_ext(&wit.p_t[h], &wit.grad_av[h], &contrib, transcript);
            p2[h] = Some(transpose_claim(&pt_h, ns));
            gav2[h] = Some(gav2_h);
            vdecomp_mm[h] = Some(mm);
        }
    }
    // Phase 5: batch grad_av_h; Wo_h backward (virtual) → grad_out#2_h + wo_fp8_h;
    // forward av_h = P_h·V_g → p3_h + V_g[collect]; batch P_h.
    let mut gav_batch: Vec<BatchTwoProofExt> = Vec::with_capacity(nq);
    let mut wo_bwd: Vec<MatmulVirtualProofExt> = Vec::with_capacity(nq);
    let mut av_had: Vec<MatmulVirtualProofExt> = Vec::with_capacity(nq);
    let mut p_batch: Vec<BatchTwoProofExt> = Vec::with_capacity(nq);
    let mut go_2: Vec<EvalClaim<E>> = Vec::with_capacity(nq);
    let mut wo_fp8_claim: Vec<EvalClaim<E>> = Vec::with_capacity(nq);
    let mut p_anchor: Vec<EvalClaim<E>> = Vec::with_capacity(nq);
    for h in 0..nq {
        let g = h / group;
        let (gav_h, gbatch) = prove_batch_two_ext(
            &wit.grad_av[h].evals, ns + nd, &gav1[h].point, gav1[h].value, &gav2[h].as_ref().unwrap().point,
            gav2[h].as_ref().unwrap().value, transcript,
        );
        let (go2_h, wo_t_h, wob) = prove_matmul_virtual_ext(wit.grad_out, &mw.wo_t_mat[h], &gav_h, transcript);
        wo_fp8_claim.push(transpose_claim(&wo_t_h, nd));
        go_2.push(go2_h);
        let (p3_h, vg_c, ah) = prove_matmul_virtual_ext(&wit.p[h], &wit.v[g], &av_claim[h], transcript);
        vg_from_h[g].push(vg_c);
        let (p_h, pbatch) = prove_batch_n_ext_local(
            &wit.p[h].evals, 2 * ns, &[p1[h].clone(), p2[h].as_ref().unwrap().clone(), p3_h], transcript,
        );
        gav_batch.push(gbatch); wo_bwd.push(wob); av_had.push(ah); p_batch.push(pbatch); p_anchor.push(p_h);
    }

    // --- forward closure: Q_h/K_g/V_g = normed·W (virtual) → normed claims. ---
    let mut normed_all: Vec<EvalClaim<E>> = Vec::new();
    for c in normed_q.iter().chain(normed_k.iter()).chain(normed_v.iter()) {
        normed_all.push(c.clone());
    }
    let mut mm_q_fwd: Vec<MatmulVirtualProofExt> = Vec::with_capacity(nq);
    let mut wq_fp8_claim: Vec<EvalClaim<E>> = Vec::with_capacity(nq);
    for h in 0..nq {
        let (nq_fwd, wq_c, mm) = prove_matmul_virtual_ext(wit.normed, &mw.wq_fp8_mat[h], q_anchor[h].as_ref().unwrap(), transcript);
        normed_all.push(nq_fwd);
        wq_fp8_claim.push(wq_c);
        mm_q_fwd.push(mm);
    }
    let mut k_anchor: Vec<EvalClaim<E>> = Vec::with_capacity(nkv);
    let mut v_anchor: Vec<EvalClaim<E>> = Vec::with_capacity(nkv);
    let mut k_batch: Vec<BatchTwoProofExt> = Vec::with_capacity(nkv);
    let mut v_batch: Vec<BatchTwoProofExt> = Vec::with_capacity(nkv);
    let mut mm_k_fwd: Vec<MatmulVirtualProofExt> = Vec::with_capacity(nkv);
    let mut mm_v_fwd: Vec<MatmulVirtualProofExt> = Vec::with_capacity(nkv);
    let mut wk_fp8_claim: Vec<EvalClaim<E>> = Vec::with_capacity(nkv);
    let mut wv_fp8_claim: Vec<EvalClaim<E>> = Vec::with_capacity(nkv);
    for g in 0..nkv {
        let (kc, kb) = prove_batch_n_ext_local(&wit.k[g].evals, ns + nd, &kg_from_h[g], transcript);
        let (vc, vb) = prove_batch_n_ext_local(&wit.v[g].evals, ns + nd, &vg_from_h[g], transcript);
        let (nk_fwd, wk_c, mmk) = prove_matmul_virtual_ext(wit.normed, &mw.wk_fp8_mat[g], &kc, transcript);
        let (nv_fwd, wv_c, mmv) = prove_matmul_virtual_ext(wit.normed, &mw.wv_fp8_mat[g], &vc, transcript);
        normed_all.push(nk_fwd);
        normed_all.push(nv_fwd);
        k_anchor.push(kc); v_anchor.push(vc); k_batch.push(kb); v_batch.push(vb);
        mm_k_fwd.push(mmk); mm_v_fwd.push(mmv); wk_fp8_claim.push(wk_c); wv_fp8_claim.push(wv_c);
    }
    let _ = (&k_anchor, &v_anchor);
    let (normed_claim, normed_batch) = prove_batch_n_ext_local(&wit.normed.evals, ns + nm, &normed_all, transcript);
    let (x_claim, fwd_rmsnorm) = prove_rmsnorm_matrix_chained_ext(wit.x, wit.x_real, &wit.rms, ns, &normed_claim, transcript);

    // --- grad_out anchor: batch all grad_out#1_h (weight-grad) + #2_h (Wo bwd). ---
    let mut go_all: Vec<EvalClaim<E>> = Vec::with_capacity(2 * nq);
    for c in grad_out_1.iter() { go_all.push(c.clone()); }
    for c in go_2.iter() { go_all.push(c.clone()); }
    let (grad_out_claim, grad_out_batch) = prove_batch_n_ext_local(&wit.grad_out.evals, ns + nm, &go_all, transcript);

    // --- master ties: cast W_fp8 = fp8(master) → master#1; batch with SGD master#2. ---
    let mut master_q = Vec::with_capacity(nq);
    let mut master_o = Vec::with_capacity(nq);
    let mut cast_q_v = Vec::with_capacity(nq);
    let mut cast_o_v = Vec::with_capacity(nq);
    let mut mbatch_q = Vec::with_capacity(nq);
    let mut mbatch_o = Vec::with_capacity(nq);
    for h in 0..nq {
        let (mq1, cq) = prove_cast_chained_ext::<Fp8>(&mw.master_q[h], &mw.wq_fp8[h], nm + nd, mf, &wq_fp8_claim[h], transcript);
        let (mqa, mbq) = prove_batch_two_ext(&mw.master_q[h], nm + nd, &mq1.point, mq1.value, &master_q_2[h].point, master_q_2[h].value, transcript);
        let (mo1, co) = prove_cast_chained_ext::<Fp8>(&mw.master_o[h], &mw.wo_fp8[h], nd + nm, mf, &wo_fp8_claim[h], transcript);
        let (moa, mbo) = prove_batch_two_ext(&mw.master_o[h], nd + nm, &mo1.point, mo1.value, &master_o_2[h].point, master_o_2[h].value, transcript);
        master_q.push(mqa); master_o.push(moa); cast_q_v.push(cq); cast_o_v.push(co); mbatch_q.push(mbq); mbatch_o.push(mbo);
    }
    let mut master_k = Vec::with_capacity(nkv);
    let mut master_v = Vec::with_capacity(nkv);
    let mut cast_k_v = Vec::with_capacity(nkv);
    let mut cast_v_v = Vec::with_capacity(nkv);
    let mut mbatch_k = Vec::with_capacity(nkv);
    let mut mbatch_v = Vec::with_capacity(nkv);
    for g in 0..nkv {
        let (mk1, ck) = prove_cast_chained_ext::<Fp8>(&mw.master_k[g], &mw.wk_fp8[g], nm + nd, mf, &wk_fp8_claim[g], transcript);
        let (mka, mbk) = prove_batch_two_ext(&mw.master_k[g], nm + nd, &mk1.point, mk1.value, &master_k_2[g].point, master_k_2[g].value, transcript);
        let (mv1, cv) = prove_cast_chained_ext::<Fp8>(&mw.master_v[g], &mw.wv_fp8[g], nm + nd, mf, &wv_fp8_claim[g], transcript);
        let (mva, mbv) = prove_batch_two_ext(&mw.master_v[g], nm + nd, &mv1.point, mv1.value, &master_v_2[g].point, master_v_2[g].value, transcript);
        master_k.push(mka); master_v.push(mva); cast_k_v.push(ck); cast_v_v.push(cv); mbatch_k.push(mbk); mbatch_v.push(mbv);
    }

    // Assemble per-head / per-group proofs (drain the non-Clone matmul proofs).
    let mut qk_q_it = qk_q.into_iter();
    let heads: Vec<GqaHeadSgdProofExt> = (0..nq)
        .map(|h| GqaHeadSgdProofExt {
            sgd_o: sgd_o[h].clone(), sgd_q: sgd_q[h].clone(), bwd_o: bwd_o[h].clone(), bwd_q: bwd_q[h].clone(),
            qk_q: qk_q_it.next().unwrap(), kdecomp_at: kdecomp_at[h], kdecomp_mm: kdecomp_mm[h].take().unwrap(),
            gs_batch: gs_batch[h].clone(), dsoftmax: dsoftmax[h].clone(), av_p: av_p[h].clone(),
            vdecomp_at: vdecomp_at[h], vdecomp_mm: vdecomp_mm[h].take().unwrap(), gav_batch: gav_batch[h].clone(),
            wo_bwd: wo_bwd[h].clone(), av_had: av_had[h].clone(), p_batch: p_batch[h].clone(),
            mm_q_fwd: mm_q_fwd[h].clone(), cast_q: cast_q_v[h].clone(), cast_o: cast_o_v[h].clone(),
            master_batch_q: mbatch_q[h].clone(), master_batch_o: mbatch_o[h].clone(),
        })
        .collect();
    let groups: Vec<GqaGroupSgdProofExt> = (0..nkv)
        .map(|g| GqaGroupSgdProofExt {
            sgd_k: sgd_k[g].clone(), sgd_v: sgd_v[g].clone(), bwd_k: bwd_k[g].clone(), bwd_v: bwd_v[g].clone(),
            k_batch: k_batch[g].clone(), v_batch: v_batch[g].clone(), mm_k_fwd: mm_k_fwd[g].clone(),
            mm_v_fwd: mm_v_fwd[g].clone(), cast_k: cast_k_v[g].clone(), cast_v: cast_v_v[g].clone(),
            master_batch_k: mbatch_k[g].clone(), master_batch_v: mbatch_v[g].clone(),
        })
        .collect();

    (
        AttnGqaMasterSgdClaims { x: x_claim, grad_out: grad_out_claim, p: p_anchor, master_q, master_o, master_k, master_v },
        AttnGqaMasterSgdProofExt { heads, groups, normed_batch, grad_out_batch, fwd_rmsnorm },
    )
}



#[cfg(test)]
mod tests;
