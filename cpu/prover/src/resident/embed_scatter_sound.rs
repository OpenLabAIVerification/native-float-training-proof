//! T13 — the sound resident EMBEDDING-GRADIENT SCATTER (`TRAINING_SOUNDNESS_PLAN.md` §T13).
//!
//! The bottom of the training diamond binds the embedding update to the batch.
//!
//! The forward embedding is a GATHER — `x0 = onehot · E`, each position picking
//! its token's row out of the embedding table `E` (Vocab×dm). Its backward
//! SCATTERS the residual-stream gradient back into the rows that were touched,
//! and SGD then moves the master:
//!
//! ```text
//!   grad_E = onehotᵀ · grad_x0                (Vocab×dm)
//!   E'     = E − lr·grad_E
//! ```
//!
//! This unit is DRIVEN from a claim on the updated master `E'` (the thing the
//! caller commits and opens) and reduces it, on device-resident buffers and one
//! Fiat–Shamir transcript, to
//!
//! ```text
//!   E'-claim --sgd_reduce--> E #master-anchor + grad_E-claim
//!   grad_E   --outer_reduce(onehotᵀ, grad_x0)--> onehot-claim + grad_x0-claim
//! ```
//!
//! **Why it matters.** The produced `grad_x0` claim is exactly the gradient the
//! backward spine is driven from. Wiring the scatter BELOW the spine is what
//! makes `grad_x0` commit-nothing: it never has to be committed, because it is
//! pinned to the committed embedding master through this reduction.
//!
//! **Why `sgd_reduce` alone would prove nothing here.** Read
//! [`crate::resident::reduce::sgd_reduce`]'s doc: `grad_w_at` is a single free
//! scalar and the SGD verifier is a pure affine rearrangement of it, so a prover
//! holding the master can back-solve `grad_w_at := (E(ρ) − E'(ρ))·lr⁻¹` and make
//! the master anchor accept for an ARBITRARY `E'`. The binding lives entirely in
//! the grad-claim, and this module is what discharges it — the `outer_reduce`
//! sum-check then has to be about the TRUE `grad_E`, which is what
//! [`tests::embed_scatter_adaptive_sgd_forgery_is_caught_by_the_scatter`]
//! executes.
//!
//! ## The soundness crux: the onehot side is PUBLIC and UNCOMMITTED
//!
//! Token ids are public inputs, so nothing on the onehot side is committed —
//! there is no PCS opening to discharge the onehot claim `outer_reduce` returns.
//! **The verifier must therefore recompute the onehot MLE itself** and compare.
//! If it merely accepts the prover's scalar, the prover chooses the training
//! batch AFTER seeing the transcript: it scatters `grad_x0` to whatever token
//! rows it likes, updates the master accordingly, and every other anchor in the
//! proof still accepts (the master anchor lands on the true `E`, the `grad_x0`
//! claim is the true `grad_x0` MLE). That attack is executed in
//! [`tests::forged_onehot_claim_rejects_and_is_the_only_thing_catching_it`],
//! together with its mutation control: with the check removed the forged step
//! VERIFIES.
//!
//! The check is [`public_onehot_eval`], which evaluates the one-hot MLE in
//! `O(S·(log S + log V))` from the token ids instead of the host's `O(S·V)` dense
//! [`crate::sumcheck_ext::eval_base_at_ext`] over a materialized `S×Vocab`
//! matrix (`stark::model::backward_ext::verify_model_embed_scatter_ext`); the two
//! are gated equal in [`tests::public_onehot_eval_matches_the_dense_mle`].
//!
//! ## Fiat–Shamir
//!
//! No new transcript discipline: `sgd_reduce` absorbs its one revealed scalar
//! before anything is squeezed, `outer_reduce` is a plain product sum-check, and
//! neither emits a claim after a reveal (so `cast::post_reveal_point` does not
//! apply). The incoming `E'` claim's point must have been derived from this
//! transcript by the CALLER — this unit does not re-derive it, exactly as the
//! host `prove_model_embed_scatter_ext` does not.
//!
//! The emitted proof is the HOST [`ModelEmbedScatterProofExt`] and is
//! bit-identical to the host prover's, so `verify_model_embed_scatter_ext`
//! accepts it verbatim (gated below) — no new soundness surface.

use crate::goldilocks::{Goldilocks, Goldilocks2};
use crate::gpu_pipeline::{DeviceResident, GpuPipeline};

// **MOVED to `zkml_reduction::embed_scatter`** — `public_onehot_eval` (and the
// `eq_at_index` it is built from) is the PUBLIC one-hot MLE the verifier
// derives from the token ids. It crossed with `stark::train::ext::
// verify_ce_grad_ext`, its only auditor-side caller. Re-exported.
pub use zkml_reduction::embed_scatter::public_onehot_eval;
use crate::matmul::EvalClaim;
use crate::resident::reduce as reduce;
use crate::stark::model::backward_ext::ModelEmbedScatterProofExt;
use crate::transcript::Transcript;
use ark_ff::{One, Zero};

type B = Goldilocks;
type E = Goldilocks2;

// ---------------------------------------------------------------------------
// The PUBLIC one-hot side. Token ids are public inputs; both layouts below are
// built from them without reading a single device byte.
// ---------------------------------------------------------------------------

/// The dense `S × Vocab` one-hot selector (row-major), `S = ids.len()`.
pub fn onehot_rows(ids: &[usize], n_vocab_vars: usize) -> Vec<B> {
    let vocab = 1usize << n_vocab_vars;
    let mut m = vec![B::zero(); ids.len() * vocab];
    for (i, &tok) in ids.iter().enumerate() {
        assert!(tok < vocab, "token id {tok} out of vocab 2^{n_vocab_vars}");
        m[i * vocab + tok] = B::one();
    }
    m
}

/// The dense `Vocab × S` transpose of [`onehot_rows`]. Built from the public ids
/// directly — never by transposing a resident buffer, which is the O(2ⁿ) copy
/// [`crate::resident::reduce::outer_reduce`] exists to avoid.
pub fn onehot_cols(ids: &[usize], n_s_vars: usize, n_vocab_vars: usize) -> Vec<B> {
    let (s, vocab) = (1usize << n_s_vars, 1usize << n_vocab_vars);
    assert_eq!(ids.len(), s, "onehot_cols: ids must be 2^n_s_vars long");
    let mut m = vec![B::zero(); vocab * s];
    for (i, &tok) in ids.iter().enumerate() {
        assert!(tok < vocab, "token id {tok} out of vocab 2^{n_vocab_vars}");
        m[tok * s + i] = B::one();
    }
    m
}



// ---------------------------------------------------------------------------
// The witness.
// ---------------------------------------------------------------------------

/// Build the scatter witness `grad_E = onehotᵀ·grad_x0` (Vocab×dm) RESIDENT.
///
/// `onehotᵀ` is public, so it is materialized from the ids and uploaded; the
/// gradient never leaves the device (no `materialize`, so this is safe under the
/// lazy-mirror / no-oracle mode — the `absent` discipline of
/// [`GpuPipeline::witness_gemm`] is inherited unchanged).
///
/// **Known inefficiency, deliberately not fixed here.** This is a dense
/// `V×S·dm` GEMM for a result with at most `S` non-zero rows, and `grad_E`
/// itself is a dense `V×dm` buffer (2^17·2048 = 268 M elements at 1B dims). The
/// host does exactly the same, and the sum-check the reduction runs is over the
/// dense object either way, so exploiting the sparsity is a change to the
/// ARGUMENT (a gather-shaped reduction), not to this witness. Recorded in the
/// T13 findings.
pub fn scatter_grad_emb(
    p: &mut GpuPipeline,
    grad_x0: &DeviceResident<B>,
    ids: &[usize],
    n_s_vars: usize,
    n_model_vars: usize,
    n_vocab_vars: usize,
) -> DeviceResident<B> {
    assert_eq!(grad_x0.len(), 1usize << (n_s_vars + n_model_vars), "scatter_grad_emb: grad_x0 shape (S × dm)");
    let oh_t = p.upload_base(&onehot_cols(ids, n_s_vars, n_vocab_vars));
    p.witness_gemm(&oh_t, grad_x0, n_vocab_vars, n_s_vars, n_model_vars)
}

// ---------------------------------------------------------------------------
// The chain.
// ---------------------------------------------------------------------------

/// Prover: reduce an updated-embedding-master `E'` claim to the committed `E`
/// master anchor, the driving `grad_x0` claim, and the (public) onehot claim.
///
/// Returns `(E master, grad_x0, onehot, proof)` — the host's return order.
/// `emb_prime_claim.point` is `[dm cols ‖ vocab rows]`.
#[allow(clippy::too_many_arguments)]
pub fn prove_embed_scatter_sound(
    p: &mut GpuPipeline,
    onehot: &DeviceResident<B>,   // S × Vocab (public selector, resident)
    grad_x0: &DeviceResident<B>,  // S × dm
    grad_emb: &DeviceResident<B>, // Vocab × dm
    lr: B,
    n_s_vars: usize,
    n_model_vars: usize,
    n_vocab_vars: usize,
    emb_prime_claim: &EvalClaim<E>,
    t: &mut Transcript,
) -> (EvalClaim<E>, EvalClaim<E>, EvalClaim<E>, ModelEmbedScatterProofExt) {
    assert_eq!(onehot.len(), 1usize << (n_s_vars + n_vocab_vars), "prove_embed_scatter_sound: onehot shape");
    assert_eq!(grad_x0.len(), 1usize << (n_s_vars + n_model_vars), "prove_embed_scatter_sound: grad_x0 shape");
    assert_eq!(grad_emb.len(), 1usize << (n_vocab_vars + n_model_vars), "prove_embed_scatter_sound: grad_E shape");
    assert_eq!(
        emb_prime_claim.point.len(),
        n_model_vars + n_vocab_vars,
        "prove_embed_scatter_sound: E' claim layout [dm cols ‖ vocab rows]"
    );
    // 1. SGD split: E' → E #master + grad_E, both at the incoming point.
    let (emb_master, grad_emb_claim, sgd) =
        reduce::sgd_reduce(p, grad_emb, lr, n_vocab_vars, n_model_vars, emb_prime_claim, t);
    // 2. weight-grad: grad_E = onehotᵀ·grad_x0 → onehot claim + grad_x0 claim.
    //    A = onehot (S×Vocab), G = grad_x0 (S×dm), contracted over S.
    let (onehot_claim, grad_x0_claim, bwd) =
        reduce::outer_reduce(p, onehot, grad_x0, n_s_vars, n_vocab_vars, n_model_vars, &grad_emb_claim, t);
    (emb_master, grad_x0_claim, onehot_claim, ModelEmbedScatterProofExt { sgd, bwd })
}

/// Verifier: returns `(E master anchor, grad_x0 claim)`. The onehot claim is
/// checked INTERNALLY against the public MLE and never returned — see the module
/// doc for why accepting it instead would make the embedding update unconstrained.
///
/// Note the asymmetry the caller must respect: `None` here means the sum-check
/// or the public-onehot check failed. A wrong `E'` does NOT come back as `None`
/// — it comes back as a master claim that misses the true master, and is
/// rejected by the caller's Ligero opening of the committed `E`.
#[allow(clippy::too_many_arguments)]
pub fn verify_embed_scatter_sound(
    ids: &[usize], // PUBLIC token ids
    lr: B,
    n_s_vars: usize,
    n_model_vars: usize,
    n_vocab_vars: usize,
    emb_prime_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &ModelEmbedScatterProofExt,
) -> Option<(EvalClaim<E>, EvalClaim<E>)> {
    verify_inner(ids, lr, n_s_vars, n_model_vars, n_vocab_vars, emb_prime_claim, t, proof, true)
}

/// The verifier body, with the public-onehot check switchable so the tamper gate
/// can MUTATION-TEST it (a gate that passes for an incidental reason is worse
/// than no gate). Private: no caller outside this module can pass `false`.
#[allow(clippy::too_many_arguments)]
fn verify_inner(
    ids: &[usize],
    lr: B,
    n_s_vars: usize,
    n_model_vars: usize,
    n_vocab_vars: usize,
    emb_prime_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &ModelEmbedScatterProofExt,
    check_onehot: bool,
) -> Option<(EvalClaim<E>, EvalClaim<E>)> {
    if emb_prime_claim.point.len() != n_model_vars + n_vocab_vars {
        return None;
    }
    let (emb_master, grad_emb_claim) = reduce::verify_sgd_reduce(lr, emb_prime_claim, t, &proof.sgd);
    let (onehot_claim, grad_x0_claim) =
        reduce::verify_outer_reduce(n_s_vars, n_vocab_vars, n_model_vars, &grad_emb_claim, t, &proof.bwd)?;
    // THE CRUX: nothing commits the onehot side, so the verifier recomputes it.
    if check_onehot
        && onehot_claim.value != public_onehot_eval(ids, n_s_vars, n_vocab_vars, &onehot_claim.point)
    {
        return None;
    }
    Some((emb_master, grad_x0_claim))
}

#[cfg(test)]
mod tests;
