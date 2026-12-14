//! STARK bet, PROVEN TRAINING — the commit-nothing BACKWARD-pass argument
//! primitives (full fine-tune + SGD). Each reduces a gradient/weight EvalClaim to
//! upstream claims, reusing the forward toolkit; the claim flows OUTPUT→INPUT of
//! the training step (W' → W + grad_W → x + grad_logits → logits → x + W).
//!
//!   * SGD update:      W' = W − lr·grad_W       (linear split, reveal grad_W(ρ))
//!   * backward matmul: grad_W = xᵀ·grad_logits  (two-virtual-operand matmul + transpose)
//!   * CE gradient:     grad_logits = softmax(logits) − onehot   (÷Σexp requant + wide-exp)
//! Assembled with the forward linear matmul (logits = x·W) this proves one SGD
//! training step for a linear head + cross-entropy loss (the numeric de-risk of
//! `stark::train::numeric`), opening only x + W + W'.

// `Bf16`, `LigeroCommitment` and `matmul` are now used only by this module's
// GATES: the items that named them in production went to `zkml-reduction`.
use crate::cast::{self, prove_chained_ext};
use crate::fp8::Fp8;
use crate::goldilocks::{challenge_goldilocks2, Goldilocks};
use crate::hash_pcs::LigeroCommitment;
use crate::hash_pcs::{LigeroPcs, MultilinearPcsProve, LigeroProverState};
use crate::matmul::{EvalClaim, Matrix};
use crate::stark::attn::ext::{prove_batch_n_ext, prove_batch_n_multi_ext, prove_batch_two_ext, prove_matmul_virtual_ext, verify_batch_n_multi_ext, BatchNMultiProofExt};
use crate::stark::requant_ext::prove_softmax_requant_matrix_ext;
use crate::stark::wide_exp_ext::prove_wide_exp_matrix_ext;
use crate::sumcheck_ext::eval_base_at_ext;
use crate::transcript::Transcript;
use crate::wide::pow2;
use crate::wide_exp::WideExpTables;
use crate::stark::norm::RmsNormProve;


// **MOVED to `zkml_reduction::stark::train::ext`** — eighteen of this module's
// nineteen `verify_*` and the structs their signatures name (TCB_SPLIT_MAP.md
// §5.2 step 5, the second hub). `verify_drmsnorm_matrix_chained_ext` stayed:
// its signature names `stark::norm::RmsNormParams` and its body calls
// `reduce::check_rsqrt_approx`, both of which belong to the rsqrt accuracy-band
// workstream this pass. Everything is re-exported under its old path, so the
// eight `stark_*_backward_ext` / `resident_*_sound` callers are untouched.
pub use zkml_reduction::stark::train::ext::{
    operand_unscaled_claim, verify_backward_input_matmul_core_ext,
    verify_backward_input_matmul_ext, verify_backward_input_matmul_fused_ext,
    verify_backward_matmul_ext, verify_ce_grad_ext, verify_dmul_ext, verify_dsilu_ext,
    verify_dsoftmax_matrix_ext, verify_linear_ce_sgd_step_ext,
    verify_master_linear_ce_sgd_step_ext, verify_master_weight_sgd_ext,
    verify_master_weight_sgd_fused_ext, verify_model_sgd_chain_ext,
    verify_model_sgd_chain_multi_ext, verify_model_sgd_chain_prefix_ext, verify_sgd_chain_ext,
    verify_sgd_update_batched_ext, verify_sgd_update_ext, BackwardMatmulProofExt, CeGradProofExt,
    DmulProofExt, DsiluProofExt, DsoftmaxProofExt, MasterTrainStepProofExt, MasterTrainStepVerify,
    MasterWeightSgdFusedProofExt, MasterWeightSgdProofExt, ModelSgdChainMultiProofExt,
    ModelSgdChainPrefixProofExt, ModelSgdChainProofExt, SgdChainProofExt,
    SgdUpdateBatchedProofExt, SgdUpdateProofExt, TrainStepProofExt, TrainStepVerify,
};
pub(crate) use zkml_reduction::stark::train::ext::{eq_ext, lift, transpose_claim, unscale_ext};

type B = Goldilocks;
type E = crate::goldilocks::Ext;




// ---------------------------------------------------------------------------
// SGD update: W' = W − lr·grad_W. Reduce a W'-claim to a W-claim (opens the
// committed input weights) + a grad_W-claim (reduced further by the backward
// matmul). Linear split — reveal grad_W(ρ), the verifier reconstructs.
// ---------------------------------------------------------------------------


/// `lr` is the (public, field) learning rate. `grad_w_evals` the gradient the
/// prover computed. Returns (W-claim, grad_W-claim).
pub fn prove_sgd_update_ext(
    grad_w_evals: &[B],
    lr: B,
    wprime_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (EvalClaim<E>, EvalClaim<E>, SgdUpdateProofExt) {
    // M0-A budget bucket: the optimizer (SGD) weight-update split.
    let _bkt = crate::profile::scope_cpu("bkt.sgd");
    crate::profile::hist("bkt.sgd.elems", grad_w_evals.len().trailing_zeros() as u64, grad_w_evals.len() as u128);
    let grad_w_at = eval_base_at_ext(grad_w_evals, &wprime_claim.point);
    transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&grad_w_at));
    // W' = W − lr·grad_W  ⇒  W = W' + lr·grad_W.
    let w_claim = EvalClaim { point: wprime_claim.point.clone(), value: wprime_claim.value + lift(lr) * grad_w_at };
    let grad_w_claim = EvalClaim { point: wprime_claim.point.clone(), value: grad_w_at };
    (w_claim, grad_w_claim, SgdUpdateProofExt { grad_w_at })
}


// ---------------------------------------------------------------------------
// BATCHED (data-parallel) SGD update: W' = W − lr·Σ_b grad_b. In a real
// training step over a batch of B sequences the per-sequence gradients SUM into
// one weight update (the proven analog of native's `loss.backward()` summing
// grads, then one `opt.step()`). Because the update is point-preserving and the
// gradient is a sum, ONE shared master anchor serves the whole batch: reveal
// each grad_b(ρ) at the W'-claim point, and the verifier reconstructs
// W(ρ) = W'(ρ) + lr·Σ_b grad_b(ρ). Returns the shared W-claim (opens the ONE
// committed master) + a per-sequence grad_b-claim (each factored by its own
// backward matmul). B=1 reproduces `prove_sgd_update_ext` exactly.
// ---------------------------------------------------------------------------


/// `grads[b]` is sequence b's weight gradient (all same shape as W). Returns
/// (shared W-claim, per-sequence grad_b-claims, proof).
pub fn prove_sgd_update_batched_ext(
    grads: &[&[B]],
    lr: B,
    wprime_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (EvalClaim<E>, Vec<EvalClaim<E>>, SgdUpdateBatchedProofExt) {
    let grad_at: Vec<E> = grads.iter().map(|g| eval_base_at_ext(g, &wprime_claim.point)).collect();
    transcript.absorb_ext_slice(&grad_at);
    let sum: E = grad_at.iter().copied().sum();
    let w_claim = EvalClaim { point: wprime_claim.point.clone(), value: wprime_claim.value + lift(lr) * sum };
    let grad_claims = grad_at
        .iter()
        .map(|&v| EvalClaim { point: wprime_claim.point.clone(), value: v })
        .collect();
    (w_claim, grad_claims, SgdUpdateBatchedProofExt { grad_at })
}


// ---------------------------------------------------------------------------
// Multi-step SGD CHAIN (weight-commit amortization). The SGD update above is
// POINT-PRESERVING (W-claim and W'-claim share the point), so over T steps a
// claim on master_T = master_0 − lr·Σ_t grad_t (elementwise) reduces, one
// relational step at a time, back to a claim on master_0 AT THE SAME POINT plus
// one grad claim per step. So the whole run needs master_0 committed ONCE and
// opened once — NOT a fresh weight commitment per step. This is the structural
// lever that turns the training headline from ~per-step-recommit (~500–600×
// FP8-native, the ~2 s/step 1B commit dominating) into ~amortized (~200×): the
// weight commit is paid a single time across the chained run. The grads stay
// per-step witness (revealed at the shared point, as the single-step update
// already does). CPU-only, exact field arithmetic — no GPU.
// ---------------------------------------------------------------------------


/// Reduce a `master_T` claim through T point-preserving SGD updates to a
/// `master_0` claim (same point) + a grad claim per step. `grads[t]` is step t's
/// weight gradient. Returns `(master_0_claim, grad_claims_in_step_order, proof)`;
/// the caller opens the ONE committed `master_0` at the returned point.
pub fn prove_sgd_chain_ext(
    grads: &[&[B]],
    lr: B,
    master_t_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (EvalClaim<E>, Vec<EvalClaim<E>>, SgdChainProofExt) {
    let mut claim = master_t_claim.clone();
    let mut steps = Vec::with_capacity(grads.len());
    let mut grad_claims = Vec::with_capacity(grads.len());
    for t in (0..grads.len()).rev() {
        let (master_prev, grad_claim, sgd) = prove_sgd_update_ext(grads[t], lr, &claim, transcript);
        steps.push(sgd);
        grad_claims.push(grad_claim);
        claim = master_prev;
    }
    grad_claims.reverse(); // back to step order (grad_claims[t] ↔ grads[t])
    (claim, grad_claims, SgdChainProofExt { steps })
}


// ---------------------------------------------------------------------------
// WHOLE-MODEL multi-step amortization driver. A model has W masters (embedding,
// per-layer q/k/v/o/gate/up/down, unembedding = 7·L+2). Over a T-step run each
// evolves master^w_T = master^w_0 − lr·Σ_t grad^w_t. This driver runs the
// per-weight chain for every master under one transcript, so the whole run
// reduces every weight's master_T claim to a master_0 claim and the prover
// commits each master ONCE (W commits total), NOT W×T. That is the amortized-
// training regime (~200× FP8-native) vs per-step recommit (~500–600×).
//
// Scope note: this is the amortization LOGIC at the weight-set level (the part
// that removes the per-step commit tax). Coupling it into the real
// forward/backward whole-model prover — threading each step's true anchor points
// and the head's #19 fused multi-claims — is the box-scale follow-up; the driver
// here takes each weight's final master_T claim + per-step grads directly.
// ---------------------------------------------------------------------------


/// Chain T SGD steps for every master in the model. `grads[w][t]` is master w's
/// step-t gradient; `master_t_claims[w]` its final claim. Returns each weight's
/// reduced `master_0` claim (open the ONE committed master_0 per weight).
pub fn prove_model_sgd_chain_ext(
    grads: &[Vec<&[B]>],
    lr: B,
    master_t_claims: &[EvalClaim<E>],
    transcript: &mut Transcript,
) -> (Vec<EvalClaim<E>>, ModelSgdChainProofExt) {
    assert_eq!(grads.len(), master_t_claims.len(), "one grad-history per master");
    let mut m0_claims = Vec::with_capacity(grads.len());
    let mut weights = Vec::with_capacity(grads.len());
    for (w_grads, claim) in grads.iter().zip(master_t_claims) {
        let refs: Vec<&[B]> = w_grads.clone();
        let (m0, _grad_claims, proof) = prove_sgd_chain_ext(&refs, lr, claim, transcript);
        m0_claims.push(m0);
        weights.push(proof);
    }
    (m0_claims, ModelSgdChainProofExt { weights })
}


// ---------------------------------------------------------------------------
// FUSED (#19) shape. The faithful-GQA whole-model prover emits, per master, a
// LIST of final claims — the #19 fused points (the weight's proj/fwd cast points
// + the SGD-split point), because the master is used at several points in a step
// and the committed master must open at each. Every one of those claims reduces
// INDEPENDENTLY to master_0 at its own point (the SGD chain is point-preserving),
// against the ONE committed master_0. So the amortization reducer the coupling
// actually needs takes a claim LIST per weight. This matches the prover's
// `Vec<Vec<EvalClaim>>` output shape directly.
// ---------------------------------------------------------------------------


/// Whole-model amortization for the fused shape: reduce every master's LIST of
/// final claims to master_0 claims (one per fused point), committing each master
/// ONCE. `grads[w][t]` is weight w's step-t gradient; `master_t_claims[w]` its
/// fused final-claim list. Returns `[weight][fused] master_0 claims`.
pub fn prove_model_sgd_chain_multi_ext(
    grads: &[Vec<&[B]>],
    lr: B,
    master_t_claims: &[Vec<EvalClaim<E>>],
    transcript: &mut Transcript,
) -> (Vec<Vec<EvalClaim<E>>>, ModelSgdChainMultiProofExt) {
    assert_eq!(grads.len(), master_t_claims.len(), "one grad-history per master");
    let mut m0 = Vec::with_capacity(grads.len());
    let mut weights = Vec::with_capacity(grads.len());
    for (w_grads, claim_list) in grads.iter().zip(master_t_claims) {
        let mut w_m0 = Vec::with_capacity(claim_list.len());
        let mut w_proofs = Vec::with_capacity(claim_list.len());
        for claim in claim_list {
            let refs: Vec<&[B]> = w_grads.clone();
            let (m0c, _g, p) = prove_sgd_chain_ext(&refs, lr, claim, transcript);
            w_m0.push(m0c);
            w_proofs.push(p);
        }
        m0.push(w_m0);
        weights.push(w_proofs);
    }
    (m0, ModelSgdChainMultiProofExt { weights })
}


// ---------------------------------------------------------------------------
// PREFIX-CHAIN whole-model amortization — the seam the real T-step run plugs
// into. `prove_model_sgd_chain_multi_ext` above assumes EVERY claim is about the
// FINAL master_T (a fixed-length-T chain). But in an actual T-step run the
// forward at step t uses master_t = master_0 − lr·Σ_{s<t} grad_s, so the claims
// step t emits (the #19 fused proj/fwd/SGD-split points) are about master_t, NOT
// master_T. Reducing a master_t claim to the ONE committed master_0 therefore
// needs a chain over exactly the PREFIX grads[0..t] (length = the step index) —
// step 0's claims are about master_0 already (empty chain), step T−1's need a
// (T−1)-length chain. This driver takes the run's collected per-step claim lists
// (shape `[weight][step][fused]`, exactly what looping the faithful prover T
// times yields via each step's `ModelFaithfulGqaFullSgdClaims`) and its per-step
// grad histories, and reduces every claim to master_0 — so the whole run commits
// each master ONCE (W commits, not W×T), the amortization headline. The outer
// loop (run the faithful prover T times over evolving witnesses) is the remaining
// box-scale integration; this is the claim-reduction seam it feeds, and it is the
// piece that makes "commit master_0 once" hold for a genuine multi-step run.
// ---------------------------------------------------------------------------


/// Reduce every per-step master claim to the committed master_0 via a prefix
/// chain of length = the step index. `grads[w][t]` is weight w's step-t gradient
/// (full T-step history); `step_claims[w][t]` is the fused claim list weight w
/// emits at step t (claims about master_t). Returns `[weight][step][fused]`
/// master_0 claims; the caller opens the ONE committed master_0 per weight at all
/// returned points.
pub fn prove_model_sgd_chain_prefix_ext(
    grads: &[Vec<&[B]>],
    lr: B,
    step_claims: &[Vec<Vec<EvalClaim<E>>>],
    transcript: &mut Transcript,
) -> (Vec<Vec<Vec<EvalClaim<E>>>>, ModelSgdChainPrefixProofExt) {
    assert_eq!(grads.len(), step_claims.len(), "one grad-history per master");
    let mut m0 = Vec::with_capacity(grads.len());
    let mut weights = Vec::with_capacity(grads.len());
    for (w_grads, w_steps) in grads.iter().zip(step_claims) {
        assert!(w_steps.len() <= w_grads.len() + 1, "at most T+1 step slots per weight");
        let mut w_m0 = Vec::with_capacity(w_steps.len());
        let mut w_proofs = Vec::with_capacity(w_steps.len());
        for (t, fused_list) in w_steps.iter().enumerate() {
            assert!(t <= w_grads.len(), "step index {t} within grad history");
            let prefix: Vec<&[B]> = w_grads[..t].to_vec(); // grads[0..t] reduces master_t → master_0
            let mut s_m0 = Vec::with_capacity(fused_list.len());
            let mut s_proofs = Vec::with_capacity(fused_list.len());
            for claim in fused_list {
                let (m0c, _g, p) = prove_sgd_chain_ext(&prefix, lr, claim, transcript);
                s_m0.push(m0c);
                s_proofs.push(p);
            }
            w_m0.push(s_m0);
            w_proofs.push(s_proofs);
        }
        m0.push(w_m0);
        weights.push(w_proofs);
    }
    (m0, ModelSgdChainPrefixProofExt { weights })
}


// ---------------------------------------------------------------------------
// fp32 MASTER-WEIGHT SGD update. The numeric de-risk (increment 0) found that
// ~93% of bf16 weight updates UNDERFLOW (lr·grad ~1e-4 vs bf16's ~8-bit
// mantissa), so full fine-tune needs higher-precision MASTER weights: the SGD
// step must commit + update the weights on a FINER grid than the fp8/bf16 used in
// the forward, or the step carries ~no signal. This primitive realizes that:
//   * the MASTER weight `W_m` is committed on a fine grid (frac `master_frac`,
//     e.g. Fp32's ~23-bit mantissa) — the update `W_m' = W_m − lr·grad_W` is
//     EXACT on that grid (no rounding, so no underflow);
//   * the FORWARD uses `W_fp8 = fp8(W_m)` — a quantized VIEW of the master, tied
//     back to it by a rounding cast.
// So both the forward's fp8-weight claim AND the SGD update reduce to the SAME
// committed master anchor:
//   W_fp8-claim --[cast: W_fp8 = round(W_m)]--> W_m #1
//   W_m'-claim  --[SGD split]--> W_m #2 + grad_W
//   batch W_m #1,#2 → W_m anchor (opens the committed master)
// The step is meaningful (carries signal) iff the master grid is fine enough that
// lr·grad_W does not underflow — a fidelity property of `master_frac`, checked by
// the caller; the argument itself is exact on whatever grid the master uses.
// ---------------------------------------------------------------------------


/// Prover: reduce a forward `W_fp8` claim + an updated-master `W_m'` claim to the
/// committed master anchor (+ the grad_W claim for the weight-gradient matmul).
#[allow(clippy::too_many_arguments)]
pub fn prove_master_weight_sgd_ext(
    master_field: &[B], // committed master weights (field, dyadics at master_frac)
    master_frac: u32,
    w_fp8: &[Fp8], // forward weight = fp8(master)
    grad_w_evals: &[B],
    lr: B,
    n_vars: usize,
    wfp8_claim: &EvalClaim<E>,
    wmaster_prime_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (EvalClaim<E>, EvalClaim<E>, MasterWeightSgdProofExt) {
    // W_fp8 = round(W_m) → W_m #1 (ties the forward's quantized weight to the master).
    let (master_claim_1, cast) = prove_chained_ext::<Fp8>(master_field, w_fp8, n_vars, master_frac, wfp8_claim, transcript);
    // W_m' = W_m − lr·grad_W → W_m #2 + grad_W (exact on the master grid).
    let (master_claim_2, grad_w_claim, sgd) = prove_sgd_update_ext(grad_w_evals, lr, wmaster_prime_claim, transcript);
    // Fuse the two master claims → the master anchor.
    let (master_anchor, batch) = prove_batch_two_ext(
        master_field, n_vars, &master_claim_1.point, master_claim_1.value, &master_claim_2.point, master_claim_2.value,
        transcript,
    );
    (master_anchor, grad_w_claim, MasterWeightSgdProofExt { cast, sgd, batch })
}

// ---------------------------------------------------------------------------
// FUSED master tie (#19): no batch sumcheck at all. The cast reveal is point-
// independent, so ONE reveal ties W_fp8 = fp8(W_m) and converts EVERY fp8-view
// claim (proj, fwd, ...) to a master claim at its own point by plain MLE
// evaluation; the SGD split is linear and converts the W' claim to a master
// claim + grad claim at the W' point. The caller opens the committed master at
// all returned points (a multi-point Ligero open shares one column set)
// instead of running two 2^24-sized eq/lift/sumcheck batches per weight.
// ---------------------------------------------------------------------------


/// Prover: reduce N forward/backward `W_fp8` claims + the updated-master `W_m'`
/// claim to N+1 master claims (each at its incoming point) + the grad_W claim.
#[allow(clippy::too_many_arguments)]
pub fn prove_master_weight_sgd_fused_ext(
    master_field: &[B],
    master_frac: u32,
    w_fp8: &[Fp8],
    grad_w_evals: &[B],
    lr: B,
    n_vars: usize,
    wfp8_claims: &[EvalClaim<E>],
    wmaster_prime_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (Vec<EvalClaim<E>>, EvalClaim<E>, MasterWeightSgdFusedProofExt) {
    let (mut master_claims, cast) =
        cast::prove_chained_multi_ext::<Fp8>(master_field, w_fp8, n_vars, master_frac, wfp8_claims, transcript);
    let (master_claim_sgd, grad_w_claim, sgd) = prove_sgd_update_ext(grad_w_evals, lr, wmaster_prime_claim, transcript);
    master_claims.push(master_claim_sgd);
    (master_claims, grad_w_claim, MasterWeightSgdFusedProofExt { cast, sgd })
}



// ---------------------------------------------------------------------------
// Backward matmul: grad_W = xᵀ·grad_logits  (grad_W is dm×V, contraction over the
// S rows). Both operands are virtual (x committed, grad_logits an activation), so
// `prove_matmul_virtual_ext` returns both claims; the xᵀ-claim transposes to an
// x-claim (opens committed x), and the grad_logits-claim reduces via CE-gradient.
// ---------------------------------------------------------------------------



/// The witness-side twin of [`operand_unscaled_claim`]: turn the CODE contraction
/// `operandᵀ·grad` into the TRUE gradient by paying the operand's own `2^-s_a`.
/// Applying this and NOT [`operand_unscaled_claim`] (or the reverse) makes the
/// argument prove a statement about a buffer the witness no longer holds, so the
/// two always move together.
#[inline]
pub fn operand_scale_wgrad(g: &mut [B], s_a: i32) {
    if s_a == 0 {
        return;
    }
    let inv = pow2::<B>(-s_a);
    for v in g.iter_mut() {
        *v *= inv;
    }
}

/// `xt` = xᵀ (dm×S), `grad_logits` (S×V). `grad_w_claim` on grad_W (dm×V). Returns
/// (x-claim, grad_logits-claim).
pub fn prove_backward_matmul_ext(
    xt: &Matrix<B>,
    grad_logits: &Matrix<B>,
    n_s_vars: usize,
    grad_w_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (EvalClaim<E>, EvalClaim<E>, BackwardMatmulProofExt) {
    let (xt_claim, grad_logits_claim, matmul) = prove_matmul_virtual_ext(xt, grad_logits, grad_w_claim, transcript);
    // xᵀ-claim → x-claim: xᵀ is dm×S; transpose reorders to x (S×dm). n_lo of the
    // xᵀ claim point = S cols.
    let x_claim = transpose_claim(&xt_claim, n_s_vars);
    (x_claim, grad_logits_claim, BackwardMatmulProofExt { matmul })
}


// ---------------------------------------------------------------------------
// Backward input matmul: grad_in = grad_out·Wᵀ (opens the SAME committed weight
// W as the forward `out = in·W`). grad_out is S×V (virtual), W is dm×V
// (committed), grad_in is S×dm. Unlike the forward matmul (contracts W's ROW
// axis k), this contracts W's COLUMN axis j:
//     grad_in[i,k] = Σ_j grad_out[i,j]·W[k,j].
// So the sum-check runs over j (V), restricting grad_out's rows by ρ_i and W's
// rows by ρ_k, and the committed W opens at `[j_point ++ ρ_k]` — the SAME
// `[col ++ row]` layout `prove_chained_matmul_ext` opens (here col=V, row=dm).
// Returns the grad_out-claim (flows upstream in the backward chain).
// ---------------------------------------------------------------------------

pub fn prove_backward_input_matmul_ext(
    pcs: &LigeroPcs,
    grad_out: &Matrix<B>,
    w: &Matrix<B>,
    w_prover: &LigeroProverState<B>,
    grad_in_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (EvalClaim<E>, crate::stark::mlp::ext::ChainedMatmulExtProof) {
    let (n_s, n_v, n_dm) = (grad_out.n_row_vars, grad_out.n_col_vars, w.n_row_vars);
    assert_eq!(w.n_col_vars, n_v, "W and grad_out must share the V (output) axis");
    assert_eq!(grad_in_claim.point.len(), n_dm + n_s, "grad_in claim layout [dm cols ++ S rows]");
    let (r_k, r_i) = grad_in_claim.point.split_at(n_dm);
    let (nv, s, dm) = (1usize << n_v, 1usize << n_s, 1usize << n_dm);
    let eq_i = eq_ext(r_i); // over S (grad_out rows)
    let eq_k = eq_ext(r_k); // over dm (W rows)
    // Restrict both operands over their row axes to the V-indexed sum-check
    // operands. The W restriction is the O(dm·V)=2^28 hot path for the 1B head
    // (was a serial map, the bulk of `train.head`); `restrict_base_by_ext`
    // parallelizes it and offloads it to the GPU base×ext GEMV when large.
    let f: Vec<E> = crate::profile::timed("bwd_in.restrict_f", || {
        crate::sumcheck_ext::restrict_base_by_ext(&grad_out.evals, &eq_i, s, nv, true)
    });
    let g: Vec<E> = crate::profile::timed("bwd_in.restrict_w", || {
        crate::sumcheck_ext::restrict_base_by_ext(&w.evals, &eq_k, dm, nv, true)
    });
    let (sum, sumcheck, j_point, a_final, b_final) =
        crate::profile::timed("bwd_in.sumcheck", || crate::sumcheck_ext::prove_ext_accel(&f, &g, transcript));
    debug_assert_eq!(sum, grad_in_claim.value, "sum-check discharges the grad_in claim");
    let w_open_point: Vec<E> = j_point.iter().chain(r_k).copied().collect();
    let (w_val, b_proof) = pcs.open_ext(w_prover, &w_open_point, transcript);
    debug_assert_eq!(w_val, b_final, "open_ext eval must equal sum-check b_final");
    let go_point: Vec<E> = j_point.iter().chain(r_i).copied().collect();
    (
        EvalClaim { point: go_point, value: a_final },
        crate::stark::mlp::ext::ChainedMatmulExtProof { sumcheck, a_final, b_final, b_proof },
    )
}



// ---------------------------------------------------------------------------
// THE PARKED TRAINING / BACKWARD EXEMPTION FROM `K_MAX_OPENINGS`, BY NAME.
// ---------------------------------------------------------------------------

/// **THE TRAINING / BACKWARD FAMILIES THAT ARE EXEMPT FROM `K_MAX_OPENINGS`, BY
/// NAME** — the second and last such list (the first is
/// `committed_cast_lean::EXEMPT_FROM_K_RULE`).
///
/// `smax-pad-0917` armed `LigeroProverState::charge_open` on OPEN commitments
/// too, and its own doc recorded training as "unswept — box gate". Swept
/// 2026-09-21; every count below is MEASURED on the named test, at that test's
/// fixture shape, by a census in `charge_open` keyed on the prover-state object:
///
/// | family | commitment | measured | law |
/// |---|---|---:|---|
/// | `prove_backward_input_matmul_fused_ext` | fused Wq/Wk/Wv/Wo (2×32) | 4 per proof, 24 over `attn_proj_backward_gqa_verifies_and_rejects` | **one open per HEAD** (`n_q_heads`, `n_kv_heads`) |
/// | `prove_attn_activation_close_gqa_ext` | the same fused weight | +4 per proof (8 per `attn_block_backward_gqa_*` proof) | one open per head, again |
/// | `run_faithful_multistep_real` | committed master weight (1×16) | 9 = 3 claims × 3 steps | one open per (step, claim) anchor |
/// | `model_sgd_chain_prefix_reduces_per_step_master` | committed `master_0` (1×16) | 8 = 4 steps × 2 fused | one open per (step, fused) claim |
///
/// **These commitments can never hide until the openings are BATCHED.** The
/// count is not a constant one can raise `K` past: the per-head law puts the
/// reference shape at 32 openings of one fused Wq in a single backward proof,
/// and the per-step law grows with the training chain. `K` sizes the pad
/// (`K_MAX_OPENINGS * T`), so no pad this tree can buy masks them, and a
/// training weight committed under a private profile is therefore NOT private.
/// [`exempt_the_parked_training_family`] refuses to waive that: it applies only
/// while the commitment is OPEN, so the day one of these hides, the meter's own
/// refusal comes back with the batching remedy in the message.
///
/// ponytail: the upgrade path is already built on the other side of the house —
/// `resident::attn::sound::fused_head_open` batches the per-head claims through
/// `reduce::batch_claims_multi` and opens the fused commitment ONCE, which is
/// why the inference path is at k = 1 per proof. Doing the same to the backward
/// legs (and to the per-step master anchors) drops every row above to 1 and
/// deletes this list; it changes `AttnProjBwdGqaProofExt` /
/// `AttnActivationCloseGqaProofExt`, i.e. the wire, so it is a decision, not a
/// cleanup. Training is parked by decision (`priority-workable-proven-inference`),
/// which is why it is a list and not a fix.
pub const EXEMPT_FROM_K_RULE: [&str; 4] = [
    "stark::train::ext::prove_backward_input_matmul_fused_ext",
    "stark::attn::faithful_ext::prove_attn_activation_close_gqa_ext",
    "stark::model::backward_ext::tests::run_faithful_multistep_real",
    "stark::train::ext::tests::model_sgd_chain_prefix_reduces_per_step_master",
];

/// Opt one PARKED TRAINING commitment out of the `k <= K` rule — see
/// [`EXEMPT_FROM_K_RULE`] for the families and their measured counts.
///
/// **The `is_open` test is what keeps the exemption honest**, and it is a
/// condition rather than an assert on purpose: a hiding training commitment is
/// not something this function may waive, and it is also not something it should
/// abort on, because the refusal that the meter itself raises names the remedy
/// (batch the claims) and this one would not.
pub fn exempt_the_parked_training_family(pr: &LigeroProverState<B>) {
    if pr.is_open() {
        pr.exempt_from_k_rule();
    }
}

// ---------------------------------------------------------------------------
// FUSED (head-sliced) backward input matmul: the gradient-side analogue of
// `prove_chained_matmul_fused_ext`. Same `grad_in = grad_out·Wᵀ` reduction, but
// W is head `h`'s slice of a FUSED commitment (heads stacked in the HIGH bits),
// so the anchor open targets `[j_point ++ ρ_k ++ head_prefix]` — the SAME
// `[col ++ row ++ head]` layout the forward fused matmul opens. This lets the
// GRADIENT side open the same per-layer fused Wq/Wk/Wv/Wo commitment the forward
// opens (needed for GQA multi-head, where n_head_vars > 0). `head_prefix` = the
// head index as little-endian GF(p²) bits.
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub fn prove_backward_input_matmul_fused_ext(
    pcs: &LigeroPcs,
    grad_out: &Matrix<B>,
    w: &Matrix<B>,
    fused_prover: &LigeroProverState<B>,
    head_prefix: &[E],
    grad_in_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (EvalClaim<E>, crate::stark::mlp::ext::ChainedMatmulExtProof) {
    let (n_s, n_v, n_dm) = (grad_out.n_row_vars, grad_out.n_col_vars, w.n_row_vars);
    assert_eq!(w.n_col_vars, n_v, "W and grad_out must share the V (output) axis");
    assert_eq!(grad_in_claim.point.len(), n_dm + n_s, "grad_in claim layout [dm cols ++ S rows]");
    let (r_k, r_i) = grad_in_claim.point.split_at(n_dm);
    let (nv, s, dm) = (1usize << n_v, 1usize << n_s, 1usize << n_dm);
    let eq_i = eq_ext(r_i);
    let eq_k = eq_ext(r_k);
    // Parallel base×ext restriction (the O(dm·V) W leg is the head hot path).
    let f: Vec<E> = crate::sumcheck_ext::restrict_base_by_ext(&grad_out.evals, &eq_i, s, nv, true);
    let g: Vec<E> = crate::sumcheck_ext::restrict_base_by_ext(&w.evals, &eq_k, dm, nv, true);
    let (sum, sumcheck, j_point, a_final, b_final) = crate::sumcheck_ext::prove_ext_accel(&f, &g, transcript);
    debug_assert_eq!(sum, grad_in_claim.value, "sum-check discharges the grad_in claim");
    // Fused open: [col(j) ++ row(ρ_k) ++ head bits]. ONE PER HEAD, and the
    // caller loops over heads — `EXEMPT_FROM_K_RULE`, row 1.
    exempt_the_parked_training_family(fused_prover);
    let w_open_point: Vec<E> = j_point.iter().chain(r_k).chain(head_prefix).copied().collect();
    let (w_val, b_proof) = pcs.open_ext(fused_prover, &w_open_point, transcript);
    debug_assert_eq!(w_val, b_final, "fused open eval must equal sum-check b_final");
    let go_point: Vec<E> = j_point.iter().chain(r_i).copied().collect();
    (
        EvalClaim { point: go_point, value: a_final },
        crate::stark::mlp::ext::ChainedMatmulExtProof { sumcheck, a_final, b_final, b_proof },
    )
}


// ---------------------------------------------------------------------------
// CE gradient: grad_logits = softmax(logits) − onehot(target). Since softmax =
// exp/Σexp, we have grad_logits + onehot = softmax, and the softmax division +
// exp both REUSE the forward softmax args:
//   grad_logits-claim  +onehot(ρ)→  softmax-claim  ÷Σexp(requant)→  exp-claim
//   exp-claim  wide-exp→  logits-claim
// The target indicator is DERIVED, never supplied: both sides evaluate the
// one-hot MLE straight from the PUBLIC `token_ids` through
// [`crate::resident::embed_scatter_sound::public_onehot_eval`]. No causal mask /
// 1-√d scaling for the LM-head softmax (exp = wideexp(logits)).
//
// # VERIFIER-BOUNDARY finding #1 — why this takes ids and not a vector
//
// It used to take `onehot: &[B]`, a free parameter, and the only check on it
// (below) bound it TO ITSELF: recompute its MLE at ρ, compare to
// `proof.onehot_at`. Nothing tied it to the token ids in the same public
// statement, so **the prover supplied its own training targets** — an attested
// SGD step whose every gradient, and therefore every published master update,
// was taken against labels that are not the declared tokens. Executed and
// gated at
// `resident::model::train_sound::tests::a_step_trained_on_targets_that_are_not_the_declared_tokens_rejects`.
//
// `public_onehot_eval` costs `O(S·(log S + log V))` against `eval_base_at_ext`'s
// `O(S·V)`, so deriving is also strictly cheaper than the check it replaces
// (`S·V = 32·2^17 = 4.2 M` per step at Llama-3.2-1B dims).
// ---------------------------------------------------------------------------


/// Reduce a `grad_logits` claim (S×V, at `softmax_frac`) to a `logits` claim.
/// `exp_int`/`sum_exp_*` are the softmax numerator/denominator witness; `logits`
/// the pre-softmax scores (wide-exp input); `token_ids` the PUBLIC per-row
/// cross-entropy targets the one-hot indicator is derived from.
#[allow(clippy::too_many_arguments)]
pub fn prove_ce_grad_ext(
    grad_logits_claim: &EvalClaim<E>,
    token_ids: &[usize],
    logits: &[B],
    exp_int: &[i128],
    sum_exp_int: &[u128],
    sum_exp_field: &[B],
    softmax_frac: u32,
    tables: &WideExpTables<B>,
    n_s_vars: usize,
    n_vocab_vars: usize,
    transcript: &mut Transcript,
) -> (EvalClaim<E>, CeGradProofExt) {
    // softmax = grad_logits + onehot, and `onehot` is a function of the public
    // ids — so the PROVER derives it exactly as the verifier will.
    let onehot_at = crate::resident::embed_scatter_sound::public_onehot_eval(
        token_ids, n_s_vars, n_vocab_vars, &grad_logits_claim.point,
    );
    transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&onehot_at));
    let softmax_claim = EvalClaim { point: grad_logits_claim.point.clone(), value: grad_logits_claim.value + onehot_at };
    // softmax = round(exp·2^f / Σexp): reduce to the exp claim (numerator, frac 0).
    let (exp_claim, requant) = prove_softmax_requant_matrix_ext(
        exp_int, sum_exp_int, sum_exp_field, softmax_frac, 0, n_s_vars, n_vocab_vars, &softmax_claim, transcript,
    );
    // exp = wideexp(logits): reduce to the logits claim.
    let (logits_claim, wide_exp) =
        prove_wide_exp_matrix_ext(logits, n_s_vars, n_vocab_vars, tables, &exp_claim, transcript);
    (logits_claim, CeGradProofExt { onehot_at, requant, wide_exp })
}


// ---------------------------------------------------------------------------
// d-SiLU: grad_gate = grad_silu ⊙ silu'(gate). silu'(gate) = table'[gate] (a
// derivative lookup over the same gate alphabet as the forward SiLU table). The
// hadamard-backward is just the forward hadamard reduction; the lookup reduces the
// silu' claim to the gate claim (which flows into the gate matmul). Reuses both.
// (The silu' table is trusted-public here, same fidelity level as the forward
// SiLU table — closed-form pinning is the shared [[stark-chatbot-progress]] item.)
// ---------------------------------------------------------------------------

// **MOVED to `zkml_reduction::stark::train::ext`** — the SiLU derivative is the
// DEFINITION `resident::mlp::sound::silu_prime_public_table` recomputes the
// public derivative table from, so the auditor reads it. Re-exported so
// `crate::stark::train::ext::silu_prime_ref` keeps resolving at its ~25 call sites.
pub use zkml_reduction::stark::train::ext::silu_prime_ref;


/// Reduce a `grad_gate` claim (S×dff) to (grad_silu-claim, gate-claim). `silu_prime`
/// is silu'(gate) (S×dff); `table_deriv` maps gate→silu'(gate).
pub fn prove_dsilu_ext(
    grad_silu: &Matrix<B>,
    silu_prime: &Matrix<B>,
    gate_field: &[B],
    table_deriv: &crate::lookup::Table<B>,
    n_vars: usize,
    grad_gate_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (EvalClaim<E>, EvalClaim<E>, DsiluProofExt) {
    // grad_gate = grad_silu ⊙ silu_prime → grad_silu-claim + silu_prime-claim.
    let (grad_silu_claim, silu_prime_claim, hadamard) =
        crate::hadamard::prove_chained_ext(grad_silu, silu_prime, grad_gate_claim, transcript);
    // silu_prime = table_deriv[gate] → gate-claim.
    let (gate_claim, lookup) =
        crate::stark::attn::ext::prove_lookup_chained_ext(gate_field, n_vars, table_deriv, &silu_prime_claim, transcript);
    (grad_silu_claim, gate_claim, DsiluProofExt { hadamard, lookup })
}


// **MOVED to `zkml_reduction::drmsnorm`** — the NINETEENTH `verify_*` of this
// module and the one HUB 2 could not take. Its signature named
// `stark::norm::RmsNormParams` and its body called `reduce::check_rsqrt_approx`;
// both crossed in the two preceding commits, so it followed, body unedited.
// `resident::reduce::verify_drmsnorm_reduce` — its three-line delegation and the
// twelfth of that file's `verify_*` — went with it.
//
// stark::train::ext's verifier half is now COMPLETE on the auditor's side.
pub use zkml_reduction::drmsnorm::{verify_drmsnorm_matrix_chained_ext, DrmsNormMatrixProofExt};

#[allow(clippy::too_many_arguments)]
pub fn prove_drmsnorm_matrix_chained_ext(
    grad_n_evals: &[B],
    x_evals: &[B],
    x_real: &[f64],
    p: &crate::stark::norm::RmsNormParams,
    n_row_vars: usize,
    grad_x_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (EvalClaim<E>, EvalClaim<E>, DrmsNormMatrixProofExt) {
    use crate::sumcheck_ext::{prove3_ext, prove_ext};
    let n_col = p.n_col;
    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col);
    // M0-A budget bucket: "non-linearities" (RMSNorm backward).
    let _bkt = crate::profile::scope_cpu("bkt.nonlin.drmsnorm");
    crate::profile::hist("bkt.nonlin.drmsnorm.elems", (n_row_vars + n_col) as u64, (rows * cols) as u128);
    let n_vars = n_row_vars + n_col;
    assert_eq!(grad_n_evals.len(), rows * cols);
    assert_eq!(x_evals.len(), rows * cols);
    assert_eq!(grad_x_claim.point.len(), n_vars, "grad_x claim arity");
    let ms_frac = 2 * p.in_frac + n_col as u32;
    let eps_field: B = crate::wide::fixed_point_to_field(false, p.eps_magnitude, ms_frac);
    let inv_n = pow2::<B>(-(n_col as i32));

    // Per-row sum-of-squares + rsqrt (revealed, checked publicly).
    let (mut sum_sq, mut r_mag, mut r_field) = (Vec::new(), Vec::new(), Vec::new());
    for r in 0..rows {
        let row = &x_evals[r * cols..(r + 1) * cols];
        let ss: B = row.iter().map(|&v| v * v).sum();
        let s_field = ss * inv_n + eps_field;
        let rr = &x_real[r * cols..(r + 1) * cols];
        let s_real = rr.iter().map(|v| v * v).sum::<f64>() / cols as f64 + p.eps_magnitude as f64 / 2f64.powi(ms_frac as i32);
        let rm = p.prove_rsqrt_at(s_field, s_real, ms_frac);
        sum_sq.push(ss);
        r_mag.push(rm);
        r_field.push(crate::wide::fixed_point_to_field::<B>(false, rm, p.r_frac));
    }
    // dot_r = Σ_c grad_n·x; c_r = (r³/N)·dot_r (the Term2 per-row coefficient).
    let dot: Vec<B> = (0..rows)
        .map(|r| (0..cols).map(|c| grad_n_evals[r * cols + c] * x_evals[r * cols + c]).sum())
        .collect();
    let c_r: Vec<B> = (0..rows).map(|r| r_field[r] * r_field[r] * r_field[r] * inv_n * dot[r]).collect();

    transcript.absorb_field_elements(&sum_sq);
    transcript.absorb_field_elements(&r_field);
    transcript.absorb_field_elements(&dot);

    // Term1(ρ) = Σ_i (eq_ρ·r_row)·grad_n_i (revealed).
    let eq_rho = eq_ext(&grad_x_claim.point);
    let gnf: Vec<E> = grad_n_evals.iter().map(|&v| lift(v)).collect();
    let xf: Vec<E> = x_evals.iter().map(|&v| lift(v)).collect();
    let w1: Vec<E> = (0..rows * cols).map(|i| eq_rho[i] * lift(r_field[i / cols])).collect();
    let t1: E = (0..rows * cols).map(|i| w1[i] * gnf[i]).sum();
    transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&t1));

    // (a) sum_sq binding via RLC over rows: prove3(eq_row(τ_a), x, x).
    let tau_a: Vec<E> = (0..n_row_vars).map(|_| challenge_goldilocks2(transcript)).collect();
    let eq_tau_a = eq_ext(&tau_a);
    let a_ss: Vec<E> = (0..rows * cols).map(|i| eq_tau_a[i / cols]).collect();
    let (_s_ss, sumsq3, pt_ss, _a_f, x_final_ss, _x_f2) = prove3_ext(&a_ss, &xf, &xf, transcript);
    let x_claim_ss = EvalClaim { point: pt_ss, value: x_final_ss };

    // (d) dot binding via RLC over rows: prove3(eq_row(τ_d), grad_n, x).
    let tau_d: Vec<E> = (0..n_row_vars).map(|_| challenge_goldilocks2(transcript)).collect();
    let eq_tau_d = eq_ext(&tau_d);
    let a_dot: Vec<E> = (0..rows * cols).map(|i| eq_tau_d[i / cols]).collect();
    let (_s_dot, dot3, pt_dot, _a_f2, gn_final_dot, x_final_dot) = prove3_ext(&a_dot, &gnf, &xf, transcript);
    let gn_claim_dot = EvalClaim { point: pt_dot.clone(), value: gn_final_dot };
    let x_claim_dot = EvalClaim { point: pt_dot, value: x_final_dot };

    // (b1) Term1: Σ_i w1_i·grad_n_i = t1 → grad_n-claim.
    let (_s_t1, t1_sumcheck, pt_t1, _w1_f, gn_final_t1) = prove_ext(&w1, &gnf, transcript);
    let gn_claim_t1 = EvalClaim { point: pt_t1, value: gn_final_t1 };

    // (b2) Term2: Σ_i w2_i·x_i = t1 − grad_x(ρ) → x-claim.
    let w2: Vec<E> = (0..rows * cols).map(|i| eq_rho[i] * lift(c_r[i / cols])).collect();
    let (_s_t2, t2_sumcheck, pt_t2, _w2_f, x_final_t2) = prove_ext(&w2, &xf, transcript);
    let x_claim_t2 = EvalClaim { point: pt_t2, value: x_final_t2 };

    // CLAIM-PLUMBING FUSION: grad_n (Term1, dot) and x (sum_sq, dot, Term2) are
    // two same-arity instances → ONE walk instead of batch_two + batch_n.
    let gn_claims = [gn_claim_t1, gn_claim_dot];
    let x_claims = [x_claim_ss, x_claim_dot, x_claim_t2];
    let (out, gnx_batch) =
        prove_batch_n_multi_ext(&[grad_n_evals, x_evals], n_vars, &[&gn_claims, &x_claims], transcript);
    let (gn_claim, x_claim) = (out[0].clone(), out[1].clone());
    (
        gn_claim,
        x_claim,
        DrmsNormMatrixProofExt {
            sum_sq, r_magnitude: r_mag,
            dot, t1, sumsq3, x_final_ss, dot3, gn_final_dot, x_final_dot, t1_sumcheck, gn_final_t1, t2_sumcheck,
            x_final_t2, gnx_batch,
        },
    )
}


// ---------------------------------------------------------------------------
// d-softmax: the VJP of a per-row softmax `p = softmax(z)` (both attention weights
// and the LM-head softmax). With `dot_r = ⟨p_r, grad_p_r⟩` per row:
//     grad_z_i = p_i·grad_p_i − p_i·dot_row.
// A grad_z-claim (S×K) reduces to a grad_p-claim + a p-claim (both virtual — p
// reduces DOWN to z via the forward softmax args exp/÷Σexp; grad_p reduces UP to
// grad_attn_out). Structurally the softmax twin of d-RMSNorm: reveal per-row dot,
// bind it via RLC prove3(eq_τ, p, grad_p), and split grad_z(ρ) = Term1 − Term2
// with Term1 = Σ (eq_ρ)·p·grad_p (revealed t1, a prove3 in BOTH virtual operands)
// and Term2 = Σ (eq_ρ·dot_row)·p (a public-weight prove_ext in p). The three
// p-claims (Term1, Term2, dot) batch; the two grad_p-claims (Term1, dot) batch.
// ---------------------------------------------------------------------------


/// Reduce a `grad_z` claim (S×K softmax scores, `n_col_vars` per-row keys,
/// `n_row_vars` rows) to a `grad_p`-claim + a `p`-claim. `p_evals`/`grad_p_evals`
/// are the S×K softmax weights / their upstream gradient. Returns (grad_p, p).
pub fn prove_dsoftmax_matrix_ext(
    p_evals: &[B],
    grad_p_evals: &[B],
    n_row_vars: usize,
    n_col_vars: usize,
    grad_z_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (EvalClaim<E>, EvalClaim<E>, DsoftmaxProofExt) {
    use crate::sumcheck_ext::{prove3_ext, prove_ext};
    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col_vars);
    let n_vars = n_row_vars + n_col_vars;
    // M0-A budget bucket: "non-linearities" (softmax backward / d-softmax).
    let _bkt = crate::profile::scope_cpu("bkt.nonlin.dsoftmax");
    crate::profile::hist("bkt.nonlin.dsoftmax.elems", n_vars as u64, (rows * cols) as u128);
    assert_eq!(p_evals.len(), rows * cols);
    assert_eq!(grad_p_evals.len(), rows * cols);
    assert_eq!(grad_z_claim.point.len(), n_vars, "grad_z claim arity");

    let dot: Vec<B> = (0..rows)
        .map(|r| (0..cols).map(|c| p_evals[r * cols + c] * grad_p_evals[r * cols + c]).sum())
        .collect();
    transcript.absorb_field_elements(&dot);

    let eq_rho = eq_ext(&grad_z_claim.point);
    let pf: Vec<E> = p_evals.iter().map(|&v| lift(v)).collect();
    let gpf: Vec<E> = grad_p_evals.iter().map(|&v| lift(v)).collect();
    let t1: E = (0..rows * cols).map(|i| eq_rho[i] * pf[i] * gpf[i]).sum();
    transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&t1));

    // Term1: Σ eq_ρ·p·grad_p = t1 (both operands virtual → prove3).
    let (_s1, term1_3, pt1, _e1, p_final_1, gp_final_1) = prove3_ext(&eq_rho, &pf, &gpf, transcript);
    // Term2: Σ (eq_ρ·dot_row)·p = t1 − grad_z(ρ).
    let w2: Vec<E> = (0..rows * cols).map(|i| eq_rho[i] * lift(dot[i / cols])).collect();
    let (_s2, term2, pt2, _w2, p_final_2) = prove_ext(&w2, &pf, transcript);
    // dot binding: Σ eq(τ,r)·dot_r = prove3(eq_row, p, grad_p).
    let tau: Vec<E> = (0..n_row_vars).map(|_| challenge_goldilocks2(transcript)).collect();
    let eq_tau = eq_ext(&tau);
    let a_dot: Vec<E> = (0..rows * cols).map(|i| eq_tau[i / cols]).collect();
    let (_sd, dot3, ptd, _ad, p_final_d, gp_final_d) = prove3_ext(&a_dot, &pf, &gpf, transcript);

    // CLAIM-PLUMBING FUSION: p (3 claims) and grad_p (2 claims) are two
    // instances of the same arity `n_vars`, so ONE batched-instances walk
    // replaces the former `batch_n` + `batch_two` pair. The claims are
    // identical and both instances still get their own claims-bound α.
    let p_claims = [
        EvalClaim { point: pt1.clone(), value: p_final_1 },
        EvalClaim { point: pt2, value: p_final_2 },
        EvalClaim { point: ptd.clone(), value: p_final_d },
    ];
    let gp_claims =
        [EvalClaim { point: pt1, value: gp_final_1 }, EvalClaim { point: ptd, value: gp_final_d }];
    let (out, pgp_batch) = prove_batch_n_multi_ext(
        &[p_evals, grad_p_evals],
        n_vars,
        &[&p_claims, &gp_claims],
        transcript,
    );
    let (p_claim, gp_claim) = (out[0].clone(), out[1].clone());
    (
        gp_claim,
        p_claim,
        DsoftmaxProofExt {
            dot, t1, term1_3, p_final_1, gp_final_1, term2, p_final_2, dot3, p_final_d, gp_final_d, pgp_batch,
        },
    )
}


// ---------------------------------------------------------------------------
// d-hadamard: the VJP of an elementwise product `h = a ⊙ b` (the SwiGLU
// `h = silu ⊙ up` node). Backward:  grad_a = grad_h ⊙ b,  grad_b = grad_h ⊙ a.
// Each is itself a FORWARD hadamard, so reduce with `hadamard::prove_chained_ext`:
//   grad_a-claim → grad_h-claim(1) + b-claim
//   grad_b-claim → grad_h-claim(2) + a-claim
// The two grad_h-claims batch; a/b flow to their upstream matmuls. Pure reuse of
// the forward hadamard argument — the backward of a product is two products.
// ---------------------------------------------------------------------------


/// Reduce (grad_a-claim, grad_b-claim) for `h = a ⊙ b` to (grad_h-claim, a-claim,
/// b-claim). `grad_h`/`a`/`b` are the (virtual) S×N matrices; grad_a = grad_h⊙b,
/// grad_b = grad_h⊙a.
pub fn prove_dmul_ext(
    grad_h: &Matrix<B>,
    a: &Matrix<B>,
    b: &Matrix<B>,
    grad_a_claim: &EvalClaim<E>,
    grad_b_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (EvalClaim<E>, EvalClaim<E>, EvalClaim<E>, DmulProofExt) {
    let n_vars = grad_h.n_row_vars + grad_h.n_col_vars;
    // grad_a = grad_h ⊙ b → grad_h-claim(1) + b-claim.
    let (gh_claim_1, b_claim, had_a) = crate::hadamard::prove_chained_ext(grad_h, b, grad_a_claim, transcript);
    // grad_b = grad_h ⊙ a → grad_h-claim(2) + a-claim.
    let (gh_claim_2, a_claim, had_b) = crate::hadamard::prove_chained_ext(grad_h, a, grad_b_claim, transcript);
    let (gh_claim, gh_batch) = prove_batch_two_ext(
        &grad_h.evals, n_vars, &gh_claim_1.point, gh_claim_1.value, &gh_claim_2.point, gh_claim_2.value, transcript,
    );
    (gh_claim, a_claim, b_claim, DmulProofExt { had_a, had_b, gh_batch })
}


// ---------------------------------------------------------------------------
// Assembled proven SGD training step for a linear head + cross-entropy loss:
//   logits = x·W;  L = CE(softmax(logits), target);  grad_W = xᵀ·(softmax−onehot);
//   W' = W − lr·grad_W
// A W'-claim reduces backward to committed x and W (opened twice: SGD split + the
// forward matmul). This proves W' is the correct SGD update on the committed batch
// x + weights W — the "proven training step" milestone. `unscale_ext` puts the
// real (softmax-input) logits back onto the fp8-product grid the forward matmul
// discharges.
// ---------------------------------------------------------------------------



#[allow(clippy::too_many_arguments)]
pub struct TrainStepWitness<'a> {
    pub x: &'a Matrix<B>,       // S×dm (bf16 field)
    pub xt: &'a Matrix<B>,      // dm×S
    pub w: &'a Matrix<B>,       // dm×V (fp8 field values)
    pub w_prover: &'a LigeroProverState<B>,
    pub grad_w: &'a [B],        // dm×V
    pub grad_logits: &'a Matrix<B>, // S×V
    pub logits_real: &'a [B],   // S×V (fp8 product · 2^-s_w)
    pub exp_int: &'a [i128],
    pub sum_exp_int: &'a [u128],
    pub sum_exp_field: &'a [B],
    /// The PUBLIC per-row cross-entropy targets. The one-hot indicator is
    /// DERIVED from these (`public_onehot_eval`), never supplied — see
    /// `prove_ce_grad_ext`'s header and VERIFIER-BOUNDARY finding #1.
    pub token_ids: &'a [usize],
    pub softmax_frac: u32,
    pub s_w: i32,
    pub lr: B,
    pub tables: &'a WideExpTables<B>,
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_vocab_vars: usize,
}

/// Prover: reduce a `W'` claim to the committed `x` and `W` (the training step is
/// correct iff both anchors open). Returns (x-claim, W-claim-from-SGD, proof).
pub fn prove_linear_ce_sgd_step_ext(
    pcs: &LigeroPcs,
    wit: &TrainStepWitness<'_>,
    wprime_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (EvalClaim<E>, EvalClaim<E>, TrainStepProofExt) {
    let (ns, nm, nv) = (wit.n_s_vars, wit.n_model_vars, wit.n_vocab_vars);
    // W' = W − lr·grad_W → W-claim (SGD) + grad_W-claim.
    let (w_sgd_claim, grad_w_claim, sgd) = prove_sgd_update_ext(wit.grad_w, wit.lr, wprime_claim, transcript);
    // grad_W = xᵀ·grad_logits → x-claim + grad_logits-claim.
    let (x_claim_a, grad_logits_claim, backward) =
        prove_backward_matmul_ext(wit.xt, wit.grad_logits, ns, &grad_w_claim, transcript);
    // grad_logits = softmax(logits) − onehot → logits-claim (real, softmax input).
    let (logits_real_claim, ce) = prove_ce_grad_ext(
        &grad_logits_claim, wit.token_ids, wit.logits_real, wit.exp_int, wit.sum_exp_int, wit.sum_exp_field,
        wit.softmax_frac, wit.tables, ns, nv, transcript,
    );
    // logits_real·2^s_w = the fp8-product logits the forward matmul discharges.
    let logits_fp8_claim = unscale_ext(logits_real_claim, wit.s_w);
    // logits = x·W → x-claim (opens committed W).
    let (x_claim_b, forward) = crate::stark::mlp::ext::prove_chained_matmul_ext(
        pcs, wit.x, wit.w, wit.w_prover, &logits_fp8_claim, transcript,
    );
    // Fuse the two x-claims → one x anchor.
    let (x_claim, x_batch) = prove_batch_n_ext(&wit.x.evals, ns + nm, &[x_claim_a, x_claim_b], transcript);

    (x_claim, w_sgd_claim.clone(), TrainStepProofExt { sgd, backward, ce, forward, x_batch, w_sgd_at: w_sgd_claim.value })
}



// ---------------------------------------------------------------------------
// PROVEN SGD TRAINING STEP with fp32 MASTER WEIGHTS (linear head + CE). The
// underflow-safe version of `prove_linear_ce_sgd_step_ext`: the weight lives as a
// fine-grid MASTER `W_m` (committed); the forward uses `W_fp8 = fp8(W_m)` but the
// matmul treats it as VIRTUAL (both operands virtual), so `W_fp8` is NOT committed
// — it reduces (via the rounding cast) to the master. The SGD update
// `W_m' = W_m − lr·grad_W` is EXACT on the fine grid (no underflow). The step
// opens ONLY x + master (fully commit-nothing weight side):
//   W_m'-claim  --[SGD split]-->  W_m #2 + grad_W
//   grad_W = xᵀ·grad_logits  -->  x #a + grad_logits
//   grad_logits --[CE]--> logits_real --[·2^s_w]--> logits_fp8
//   logits_fp8 = x·W_fp8  (VIRTUAL matmul)  -->  x #b + W_fp8
//   W_fp8 --[cast: W_fp8 = fp8(W_m)]-->  W_m #1
//   batch W_m #1,#2 → master anchor ;  batch x #a,#b → x anchor
// The proven training-step milestone WITH the fp32-master-weight fidelity fix.
// ---------------------------------------------------------------------------


#[allow(clippy::too_many_arguments)]
pub struct MasterTrainStepWitness<'a> {
    pub x: &'a Matrix<B>,
    pub xt: &'a Matrix<B>,
    pub w_master: &'a [B], // committed master weights (dyadics at master_frac)
    pub master_frac: u32,
    pub w_fp8: &'a [Fp8],       // W_fp8 = fp8(W_m)
    pub w_fp8_mat: &'a Matrix<B>, // fp8 field values (for the virtual matmul)
    pub grad_w: &'a [B],       // dm×V (= xᵀ·grad_logits)
    pub grad_logits: &'a Matrix<B>,
    pub logits_real: &'a [B],
    pub exp_int: &'a [i128],
    pub sum_exp_int: &'a [u128],
    pub sum_exp_field: &'a [B],
    /// The PUBLIC per-row cross-entropy targets. The one-hot indicator is
    /// DERIVED from these (`public_onehot_eval`), never supplied — see
    /// `prove_ce_grad_ext`'s header and VERIFIER-BOUNDARY finding #1.
    pub token_ids: &'a [usize],
    pub softmax_frac: u32,
    pub s_w: i32,
    /// See [`MasterTrainStepVerify::s_a`] — the activation operand's own fp8
    /// exponent, 0 when `x` is a real activation. Prover and verifier must pass
    /// the SAME value, and the witness `grad_w` must already carry `2^-s_a`.
    pub s_a: i32,
    pub lr: B,
    pub tables: &'a WideExpTables<B>,
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_vocab_vars: usize,
}

/// Prover: reduce a master `W_m'` claim to the committed x + master anchors (the
/// step is correct iff both open). Returns (x-claim, master-claim, proof).
pub fn prove_master_linear_ce_sgd_step_ext(
    wit: &MasterTrainStepWitness<'_>,
    wmaster_prime_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> (EvalClaim<E>, EvalClaim<E>, MasterTrainStepProofExt) {
    let (ns, nm, nv) = (wit.n_s_vars, wit.n_model_vars, wit.n_vocab_vars);
    // W_m' = W_m − lr·grad_W → W_m #2 + grad_W (exact on the master grid).
    let (master_c2, grad_w_claim, sgd) = prove_sgd_update_ext(wit.grad_w, wit.lr, wmaster_prime_claim, transcript);
    // grad_W = xᵀ·grad_logits → x #a + grad_logits.
    // T12: if `x` is an fp8 CODE operand the witness `grad_w` carries its
    // `2^-s_a`, so the claim is scaled back up for the argument, which proves the
    // CODE contraction. `s_a = 0` (a real `x`) is the identity.
    let (x_a, grad_logits_claim, backward) =
        prove_backward_matmul_ext(wit.xt, wit.grad_logits, ns, &operand_unscaled_claim(&grad_w_claim, wit.s_a), transcript);
    // grad_logits = softmax(logits) − onehot → logits (real, softmax input).
    let (logits_real_claim, ce) = prove_ce_grad_ext(
        &grad_logits_claim, wit.token_ids, wit.logits_real, wit.exp_int, wit.sum_exp_int, wit.sum_exp_field,
        wit.softmax_frac, wit.tables, ns, nv, transcript,
    );
    let logits_fp8_claim = unscale_ext(logits_real_claim, wit.s_w);
    // logits = x·W_fp8 (VIRTUAL: W_fp8 uncommitted) → x #b + W_fp8.
    let (x_b, w_fp8_claim, forward) =
        prove_matmul_virtual_ext(wit.x, wit.w_fp8_mat, &logits_fp8_claim, transcript);
    // W_fp8 = fp8(W_m) → W_m #1 (ties the virtual fp8 weight to the master).
    let (master_c1, cast) =
        prove_chained_ext::<Fp8>(wit.w_master, wit.w_fp8, nm + nv, wit.master_frac, &w_fp8_claim, transcript);
    // Fuse the two master claims + the two x claims.
    let (master_anchor, master_batch) = prove_batch_two_ext(
        wit.w_master, nm + nv, &master_c1.point, master_c1.value, &master_c2.point, master_c2.value, transcript,
    );
    let (x_claim, x_batch) = prove_batch_n_ext(&wit.x.evals, ns + nm, &[x_a, x_b], transcript);

    (x_claim, master_anchor, MasterTrainStepProofExt { sgd, backward, ce, forward, cast, master_batch, x_batch })
}



#[cfg(test)]
mod tests;
