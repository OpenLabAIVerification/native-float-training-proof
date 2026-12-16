//! T12 — the sound resident HEAD BACKWARD-SGD (`TRAINING_SOUNDNESS_PLAN.md` §T12).
//!
//! The adjoint of [`crate::resident::head::sound`]. Where that module reduces a
//! Fiat–Shamir *logits* claim down to the committed `x_final`, this one reduces
//! the pair
//!
//! ```text
//!   grad_x_final-claim   +   W_unemb'-claim
//! ```
//!
//! to the committed `x_final` anchor and a **`W_unemb` master-claim list**, with
//! the loss closed back onto the model. It is
//! `stark::model::backward_ext::prove_model_head_bwd_sgd_ext` transcribed op-for-op
//! onto [`crate::resident::reduce`], so `W_unemb` never has to be committed: only
//! the fp32 MASTER is (§4.1's commit-nothing weight side).
//!
//! ```text
//!   grad_x_final --drmsnorm_reduce-->       grad_nf + x_final#1
//!   grad_nf      --matmul_reduce_bt(W)-->   grad_logits_prod#bwd + W_fp8#1
//!   W_unemb'     --sgd_reduce-->            master#sgd + grad_W_unemb
//!   grad_W_unemb --outer_reduce(nf,glp)-->  nf#wg + grad_logits_prod#wg
//!   batch{#bwd,#wg} --·2^s_w--> grad_logits --CE grad--> logits_real
//!   logits_real  --·2^s_w--> logits_prod --matmul_reduce(nf,W)--> nf#fwd + W_fp8#2
//!   batch{nf#fwd, nf#wg} --rowscale_reduce(r)--> x_final#2
//!   batch{x_final#1, x_final#2} -->          x_final ANCHOR ✅
//!   fused cast tie {W_fp8#1, W_fp8#2} + master#sgd --> W_unemb master list ✅
//! ```
//!
//! **Reveal-based sub-arguments are the HOST provers, called verbatim.**
//! `stark::train::ext::prove_ce_grad_ext` (wide-exp + softmax requant) is invoked
//! unchanged: its interior already forces the O(2ⁿ) tensor host-side, so
//! computing the induced claim there costs no extra bus traffic and the HOST
//! verifier accepts — the identical argument
//! [`crate::resident::attn::sound`] makes for `prove_wide_exp_matrix_ext`. The
//! fp32-master↔fp8 tie is `cast::prove_chained_multi_ext` verbatim (one
//! point-independent reveal converts BOTH fp8-view claims into master claims at
//! one post-reveal point ρ — the #19 fuse, no batch sum-check).
//!
//! # Gap #12: the CE head can never be proven over a placeholder
//!
//! Today's harness (`resident::model::faithful::head_ce_grad`) proves the CE-grad
//! claim over `vec![B::zero(); s·voc]` under `ZKML_TIMING_ONLY`. Here the CE head
//! is fed a RESIDENT `logits_real` buffer and three independent things pin it to
//! the truth:
//!
//! 1. The prover **derives `exp_int` from the materialized logits itself** —
//!    there is no `exp_int` input to substitute. It reads the buffer through
//!    [`GpuPipeline::materialize`], so a lazy-absent buffer pays a real D→H and
//!    a timing-only empty mirror is refused outright (`skip_oracle` is asserted
//!    off at entry: the sound path must never take a placeholder-fed device
//!    branch).
//! 2. `verify_ce_grad_ext`'s **normalizer binding** (`row_sums[i] ==
//!    sum_exp_field[i]`) forces the wide-exp argument's own per-row sums to equal
//!    the PUBLIC denominators, so a placeholder's `Σexp` cannot masquerade as the
//!    real one.
//! 3. The emitted `logits_real` claim is discharged by the FORWARD
//!    `matmul_reduce(nf, W_unemb_fp8)` against the same resident buffers the
//!    backward half used — a placeholder's claim simply does not sit on
//!    `nf·W_unemb`.
//!
//! The gate `head_bwd_sgd_rejects_placeholder_logits` executes the attack.
//!
//! # The forward row scale is the CERTIFIED one
//!
//! [`crate::resident::head::sound`] takes the RMSNorm row scalars `rf` as a trusted
//! public parameter (its module doc says so explicitly). Here they are not
//! trusted: `drmsnorm_reduce` reveals `sum_sq`, binds it to `x_final` by the (a)
//! row-RLC, and publicly rsqrt-checks `r` against it. This module therefore
//! DERIVES the forward `rowscale_reduce`'s row weights from
//! `proof.drms.r_magnitude` ([`certified_rf`]) instead of taking them from the
//! caller — so the RMSNorm the head's forward closure re-proves is the same one
//! its backward differentiated. Gated by
//! `head_bwd_sgd_rejects_uncertified_forward_row_scale`.
//!
//! ⚠ **Scope of that tie, stated honestly.** It binds forward-`rf` TO
//! backward-`r`; it does NOT by itself bind `r` to `x_final`. That last step is
//! `reduce::check_rsqrt_approx`, called inside
//! `verify_drmsnorm_matrix_chained_ext`, and an adversarial audit has flagged
//! that predicate as TOTAL over Goldilocks (it accepts any row scale) with a fix
//! in flight in `src/reduce.rs` / `src/stark/norm.rs`. Until that lands, a prover
//! that recomputes its WHOLE head with a bogus-but-self-consistent `r` is not
//! caught here. The tie in this module is orthogonal to the fix and composes with
//! it: once `check_rsqrt_approx` pins `r` to `sum_sq` (and hence to `x_final`),
//! [`certified_rf`] propagates that pin to the forward closure for free.
//!
//! # What this does NOT bind
//!
//! * The SGD split is vacuous on its own (`resident::reduce::sgd_reduce`'s note):
//!   its whole binding is the `grad_W_unemb` claim, which is discharged here by
//!   `outer_reduce` against `nf` and `grad_logits_prod`. A tampered `W_unemb'`
//!   claim is therefore NOT rejected by this verifier — it is rejected by the
//!   caller's MASTER OPENING, and the tamper gate asserts exactly that.
//! * `sum_exp_int` / `sum_exp_field` / `tables` are PUBLIC parameters, exactly as
//!   in the host verifier struct. `token_ids` is public too — and unlike the
//!   `onehot` vector it replaced, the thing the argument consumes is DERIVED from
//!   it rather than handed over (VERIFIER-BOUNDARY finding #1).
//! * Nothing here says `grad_x_final` is the true loss adjoint; that is the
//!   spine's job (T14).

use crate::fp8::Fp8;
use crate::goldilocks::Goldilocks;
use crate::gpu_pipeline::{DeviceResident, GpuPipeline};
use crate::matmul::EvalClaim;
use crate::resident::reduce as reduce;
use crate::stark::norm::RmsNormParams;
use crate::stark::train::ext::{
    prove_ce_grad_ext, verify_ce_grad_ext, BackwardMatmulProofExt, CeGradProofExt,
    DrmsNormMatrixProofExt, SgdUpdateProofExt,
};
use crate::transcript::Transcript;
use crate::wide_exp::WideExpTables;
use crate::stark::norm::RmsNormProve;

type B = Goldilocks;
type E = crate::goldilocks::Ext;

/// Log2 dims of the LM head.
#[derive(Clone, Copy, Debug)]
pub struct HeadBwdDims {
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_vocab_vars: usize,
}

/// PUBLIC parameters — the resident twin of
/// `stark::model::backward_ext::ModelHeadBwdSgdVerify`. Prover and verifier take
/// the identical struct, so nothing can drift between them.
///
/// Note there is deliberately NO `rf` field: the forward row scale is derived
/// from the d-RMSNorm certificate (see the module doc and [`certified_rf`]).
pub struct HeadBwdPublic<'a> {
    pub dims: HeadBwdDims,
    pub rms: RmsNormParams,
    pub lr: B,
    /// `logits_real = logits_prod · 2^-s_w` (the fp8 per-tensor unembed scale).
    pub s_w: i32,
    /// Fractional bits of the fp32 master.
    pub master_frac: u32,
    /// The PUBLIC per-row CROSS-ENTROPY TARGETS (`S` of them, each `< 2^nv`).
    ///
    /// **VERIFIER-BOUNDARY finding #1.** This used to be `onehot: &'a [B]`, the
    /// dense `S×V` indicator, supplied by the caller and bound only to ITSELF.
    /// A prover could therefore attest a training step taken against labels that
    /// were not the declared tokens — executed, and now gated, at
    /// `resident::model::train_sound::tests::a_step_trained_on_targets_that_are_not_the_declared_tokens_rejects`.
    /// The indicator is now DERIVED from these ids on both sides
    /// ([`crate::resident::embed_scatter_sound::public_onehot_eval`]), so the
    /// unbound object cannot be passed at all.
    pub token_ids: &'a [usize],
    pub sum_exp_int: &'a [u128],
    pub sum_exp_field: &'a [B],
    pub softmax_frac: u32,
    pub tables: &'a WideExpTables<B>,
    /// Pay the fused master tie (step 9) HERE, or hand the fp8 view claims back
    /// to the caller unfused?
    ///
    /// `true` is the standalone unit's behaviour and the default. A composition
    /// that raises a THIRD view of this same shadow must set it `false`: the
    /// whole point of T8's `#19` fuse is that ONE reveal carries every view, and
    /// a second tie would re-reveal the largest object in the step (20.81 GiB at
    /// 1B dims) as well as producing a second, different `ρ`.
    ///
    /// The concrete caller is [`crate::resident::model::train_sound`]: its
    /// `x0 = gather(E_fp8)` view only exists at the END of the forward chain
    /// (pass C), long after this unit runs (pass B), so the tie must be deferred
    /// to pass D. This mirrors what that module already does for T8's and T11's
    /// weights — see its "Why the ties moved up (and are still paid ONCE)".
    ///
    /// When `false`, [`HeadBwdSgdProof::cast`] is `None` and
    /// [`HeadBwdOutcome::master_claims`] carries ONLY the SGD split; the two fp8
    /// view claims come back in [`HeadBwdOutcome::fp8_views`] and the caller owes
    /// them a tie. Nothing here can enforce that debt — the caller's own
    /// composition gates must (see
    /// `resident::model::train_sound::tests::a_forged_x0_that_is_not_the_embedding_gather_rejects`).
    pub fuse_tie: bool,
}

/// The RESIDENT witness. Every O(2ⁿ) object is a device handle; the only host
/// slice is the fp8 shadow's dyadic values, which the cast reveal forces
/// host-side anyway.
pub struct HeadBwdWitness<'a> {
    /// `S × dm` — the committed final residual activation (the anchor).
    pub x_final: &'a DeviceResident<B>,
    /// `S × dm` — `diag(r)·x_final`, the RMSNorm output the unembed consumed.
    pub nf: &'a DeviceResident<B>,
    /// `S × dm` — the gradient w.r.t. `nf`.
    pub grad_nf: &'a DeviceResident<B>,
    /// `S × V` — the gradient w.r.t. the unembed matmul output.
    pub grad_logits_prod: &'a DeviceResident<B>,
    /// `dm × V` — the fp8 shadow's FIELD view (stays virtual, never committed).
    pub wunemb_fp8: &'a DeviceResident<B>,
    /// `dm × V` — the same shadow's dyadic values (the cast reveal's target side).
    pub wunemb_fp8_vals: &'a [Fp8],
    /// `dm × V` — the committed fp32 master.
    pub master_unemb: &'a DeviceResident<B>,
    /// `dm × V` — `nfᵀ·grad_logits_prod`.
    pub grad_w_unemb: &'a DeviceResident<B>,
    /// `S × V` — the TRUE logits (`logits_prod · 2^-s_w`). See gap #12 above.
    pub logits_real: &'a DeviceResident<B>,
}

pub struct HeadBwdSgdProof {
    pub drms: DrmsNormMatrixProofExt,
    pub mm_bwd: reduce::MatmulBtReduceProof,
    pub sgd: SgdUpdateProofExt,
    pub bwd_wg: BackwardMatmulProofExt,
    pub glp_batch: reduce::BatchClaimsProof,
    pub ce: CeGradProofExt,
    pub mm_fwd: reduce::MatmulReduceProof,
    pub nf_batch: reduce::BatchClaimsProof,
    pub fwd_norm: reduce::RowscaleReduceProof,
    pub x_batch: reduce::BatchClaimsProof,
    /// The fused master tie — `None` exactly when `HeadBwdPublic::fuse_tie` is
    /// false, i.e. when the caller took the views and owes the tie itself.
    pub cast: Option<crate::cast::CastProof<B, Fp8>>,
    /// Bytes this unit's reveal-based sub-arguments move D→H. Accounted, not
    /// ledgered — same convention as `resident::attn::sound` / `resident::mlp::sound`.
    pub reveal_bytes: usize,
}

/// What the head backward-SGD reduces to.
pub struct HeadBwdOutcome {
    /// The committed final-activation anchor.
    pub x_final_claim: EvalClaim<E>,
    /// The `W_unemb` master-claim LIST: the fused tie's claims at ρ (one per fp8
    /// view, replicated) plus the SGD split's claim at the `W_unemb'` point. The
    /// caller opens the ONE committed master at every one of them.
    ///
    /// Under `fuse_tie = false` this is ONLY the SGD split — the fused-tie claims
    /// do not exist yet, because the caller has not paid the tie.
    pub master_claims: Vec<EvalClaim<E>>,
    /// The fp8 shadow view claims this unit raised, in a FIXED order
    /// (`{backward matmul, forward matmul}`), returned unfused when
    /// `HeadBwdPublic::fuse_tie` is false and EMPTY when it is true (they were
    /// spent on the tie). The caller must carry every one of them into its own
    /// fused tie; dropping one leaves this unit multiplying by an untied matrix
    /// with every other check still passing.
    pub fp8_views: Vec<EvalClaim<E>>,
    /// The claim the CE gradient closes the loss onto — discharged by the forward
    /// matmul, and the gap-#12 witness that no placeholder was proven.
    pub logits_real_claim: EvalClaim<E>,
    pub proof: HeadBwdSgdProof,
}

/// Verifier output — the same items, re-derived.
pub struct HeadBwdVerified {
    pub x_final_claim: EvalClaim<E>,
    pub master_claims: Vec<EvalClaim<E>>,
    /// See [`HeadBwdOutcome::fp8_views`].
    pub fp8_views: Vec<EvalClaim<E>>,
    pub logits_real_claim: EvalClaim<E>,
}

/// Multiply a claim by the public `2^s` (undo a forward `2^-s` unscale) — the
/// resident copy of `stark::model::backward_ext::unscale_ext`, which is private.
#[inline]
fn unscale(c: EvalClaim<E>, s: i32) -> EvalClaim<E> {
    EvalClaim { value: c.value * crate::goldilocks::lift(crate::wide::pow2::<B>(s)), point: c.point }
}

/// The per-row RMSNorm row scale the d-RMSNorm proof CERTIFIES against
/// `x_final`: `verify_drmsnorm_matrix_chained_ext` rsqrt-checks `r_magnitude`
/// against the revealed `sum_sq`, and the (a) row-RLC binds `sum_sq` to the
/// `x_final` buffer itself. Deriving the forward row-scale operand from it is
/// what ties the head's forward closure to the same normalization its backward
/// differentiated — see the module doc.
///
/// # `None` on an inadmissible `rms` — `archive:verifier-boundary` §5.6 row 3
///
/// `rms.r_frac` is a raw `u32` off the wire and this is `pow2(-(r_frac as i32))`
/// once per row, which **panics in RELEASE** at `r_frac >= 1024`. Nothing bounded
/// it: `SoundInferenceStatement::shape_ok` does not reach `RmsNormParams` and
/// `check_geometry_bound_to` has no `r_frac` row — and two of the call sites are
/// INSIDE `validate_exponent_rows`' own preamble, i.e. inside the validator that
/// was supposed to be the screen. The screen is now on the struct
/// ([`RmsNormParams::is_admissible`]), so this is total on its own and the six
/// verifier-side callers propagate the refusal instead of aborting the auditor.
pub fn certified_rf(drms: &DrmsNormMatrixProofExt, rms: &RmsNormParams) -> Option<Vec<B>> {
    if !rms.is_admissible() {
        return None;
    }
    Some(
        drms.r_magnitude
            .iter()
            .map(|&m| crate::wide::fixed_point_to_field::<B>(false, m, rms.r_frac))
            .collect(),
    )
}

/// Per-row `Σexp` reveal (`u128`) + per-element requant `(q, rem)` reveal.
const CE_DENOM_BYTES: usize = 16;

/// Prove the resident head backward-SGD soundly.
///
/// Consumes a `grad_x_final` claim (from the spine below) and a `W_unemb'` claim
/// (from the committed post-update weight), emits the `x_final` anchor, the
/// `W_unemb` master-claim list, and the `logits_real` claim the CE gradient
/// closed the loss onto.
pub fn prove_head_bwd_sgd_sound(
    p: &mut GpuPipeline,
    wit: &HeadBwdWitness<'_>,
    pubp: &HeadBwdPublic<'_>,
    grad_x_final_claim: &EvalClaim<E>,
    wunemb_prime: &EvalClaim<E>,
    t: &mut Transcript,
) -> HeadBwdOutcome {
    let d = pubp.dims;
    let (ns, nm, nv) = (d.n_s_vars, d.n_model_vars, d.n_vocab_vars);
    let (s, dm, voc) = (1usize << ns, 1usize << nm, 1usize << nv);
    // The sound path must never run on a no-oracle placeholder: under
    // `ZKML_TIMING_ONLY` every O(2ⁿ) mirror is empty, so the CE head would be
    // proven over nothing (gap #12). Lazy-mirror mode IS supported — every host
    // read below goes through `materialize`.
    assert!(
        !p.is_timing_only(),
        "the sound resident head backward-SGD cannot run under ZKML_TIMING_ONLY: its \
         CE head would be proven over an empty placeholder (gap #12)"
    );
    assert_eq!(pubp.rms.n_col, nm, "the head RMSNorm's row width is d_model");
    assert_eq!(wit.x_final.len(), s * dm, "x_final shape (S×dm)");
    assert_eq!(wit.nf.len(), s * dm, "nf shape (S×dm)");
    assert_eq!(wit.grad_nf.len(), s * dm, "grad_nf shape (S×dm)");
    assert_eq!(wit.grad_logits_prod.len(), s * voc, "grad_logits_prod shape (S×V)");
    assert_eq!(wit.wunemb_fp8.len(), dm * voc, "W_unemb fp8 shape (dm×V)");
    assert_eq!(wit.wunemb_fp8_vals.len(), dm * voc, "W_unemb fp8 value shape");
    assert_eq!(wit.master_unemb.len(), dm * voc, "W_unemb master shape (dm×V)");
    assert_eq!(wit.grad_w_unemb.len(), dm * voc, "grad_W_unemb shape (dm×V)");
    assert_eq!(wit.logits_real.len(), s * voc, "logits shape (S×V)");
    assert_eq!(pubp.token_ids.len(), s, "one CE target per row");
    assert!(pubp.token_ids.iter().all(|&t| t < voc), "CE target out of vocab");
    assert_eq!(pubp.sum_exp_int.len(), s, "one Σexp per row");
    assert_eq!(pubp.sum_exp_field.len(), s, "one Σexp field element per row");
    // The unembedding scale leads the argument (RESIDENT twin of the host
    // `stark::model::backward_ext` fix): `s_w` multiplies the CE claim on both
    // sides and is derived from the weight quantization, so it belongs in the
    // transcript, not in a shared assumption.
    crate::stark::model::backward_ext::absorb_head_scale(t, pubp.s_w);

    let mut reveal_bytes = 0usize;

    // I5: the `[GRAD-CAP]` reading (`TRAIN_PORT_PLAN.md` R2). OFF unless
    // `ZKML_GRAD_CAP=1`; reads only, squeezes and absorbs nothing. Taken BEFORE
    // the first reduction, because these are the buffers the reductions are
    // about. `grad_w_unemb` is the widest gradient in the step (`dm × V`), so it
    // is the one a real-dims run most needs a margin for.
    if crate::grad_trace::enabled() {
        crate::grad_trace::report_dev(p, "head.bwd", "grad_nf", wit.grad_nf);
        crate::grad_trace::report_dev(p, "head.bwd", "grad_logits_prod", wit.grad_logits_prod);
        crate::grad_trace::report_dev(p, "head.bwd", "grad_w_unemb", wit.grad_w_unemb);
    }

    // 1. d-RMSNorm VJP: grad_x_final → grad_nf + x_final #1. This is also what
    //    CERTIFIES the per-row scale `r` against `x_final`.
    let (grad_nf_claim, x_final_1, drms) = crate::profile::timed("head.bwd.drmsnorm", || {
        reduce::drmsnorm_reduce(p, wit.grad_nf, wit.x_final, &pubp.rms, ns, grad_x_final_claim, t)
    });
    reveal_bytes += s * crate::resident::mlp::sound::DRMSNORM_ROW_BYTES
        + crate::gpu_pipeline::EXT_ELEM_BYTES; // + t1

    // 2. Backward-input matmul, W VIRTUAL: grad_nf = grad_logits_prod·W_unembᵀ.
    //    No transpose is materialized — `matmul_reduce_bt` folds W's COLUMN axis
    //    on the device, which is exactly the `Wᵀ` the host prover needs handed to
    //    it (`resident::reduce`'s module doc).
    let (glp_bwd, wunemb_fp8_1, mm_bwd) = crate::profile::timed("head.bwd.mm_bwd", || {
        reduce::matmul_reduce_bt(p, wit.grad_logits_prod, wit.wunemb_fp8, ns, nv, nm, &grad_nf_claim, t)
    });

    // 3. SGD split: W_unemb' → master#sgd + grad_W_unemb. Vacuous alone; bound by
    //    step 4 (see the module doc).
    let (master_sgd, gw, sgd) = reduce::sgd_reduce(p, wit.grad_w_unemb, pubp.lr, nm, nv, wunemb_prime, t);

    // 4. Weight gradient: grad_W_unemb = nfᵀ·grad_logits_prod → nf#wg + glp#wg.
    let (nf_wg, glp_wg, bwd_wg) = crate::profile::timed("head.bwd.outer", || {
        reduce::outer_reduce(p, wit.nf, wit.grad_logits_prod, ns, nm, nv, &gw, t)
    });

    // 5. The two grad_logits_prod claims (backward path, weight-grad path) fuse.
    let (glp_claim, glp_batch) =
        reduce::batch_claims(p, wit.grad_logits_prod, ns + nv, &[glp_bwd, glp_wg], t);

    // 6. grad_logits = grad_logits_prod · 2^s_w; CE gradient → logits_real.
    //    HOST PROVER VERBATIM. `exp_int` is DERIVED here from the materialized
    //    logits — there is no exp witness to substitute (gap #12, point 1).
    let grad_logits = unscale(glp_claim, pubp.s_w);
    let logits_h = p.materialize(wit.logits_real);
    assert_eq!(logits_h.len(), s * voc, "materialized logits shape");
    let exp_int = head_exp_from_logits(&logits_h, pubp.tables, s, voc);
    let (logits_real_claim, ce) = crate::profile::timed("head.bwd.ce", || {
        prove_ce_grad_ext(
            &grad_logits, pubp.token_ids, &logits_h, &exp_int, pubp.sum_exp_int, pubp.sum_exp_field,
            pubp.softmax_frac, pubp.tables, ns, nv, t,
        )
    });
    reveal_bytes += s * CE_DENOM_BYTES                                    // Σexp per row
        + s * voc * 2 * crate::gpu_pipeline::BASE_ELEM_BYTES              // requant q + rem
        + s * voc * crate::gpu_pipeline::BASE_ELEM_BYTES; // wide-exp scores

    // 7. logits_prod = logits_real · 2^s_w; the FORWARD unembed matmul closes the
    //    loss back onto `nf` and the SAME virtual W_unemb the backward used.
    let logits_prod = unscale(logits_real_claim.clone(), pubp.s_w);
    let (nf_fwd, wunemb_fp8_2, mm_fwd) = crate::profile::timed("head.bwd.mm_fwd", || {
        reduce::matmul_reduce(p, wit.nf, wit.wunemb_fp8, ns, nm, nv, &logits_prod, t)
    });

    // 8. Fuse the two nf claims, push through the forward RMSNorm row-scale with
    //    the CERTIFIED r, then fuse the two x_final claims into the anchor.
    let (nf_claim, nf_batch) = reduce::batch_claims(p, wit.nf, ns + nm, &[nf_fwd, nf_wg], t);
    // PROVER side: its own statement is not hostile input, so an inadmissible
    // `rms` here is a bug in this process and must be LOUD, not a silent Vec.
    let rf = certified_rf(&drms, &pubp.rms)
        .expect("prover's own RmsNormParams must be admissible");
    let (x_final_2, fwd_norm) = reduce::rowscale_reduce(p, wit.x_final, &rf, ns, nm, &nf_claim, t);
    let (x_final_claim, x_batch) =
        reduce::batch_claims(p, wit.x_final, ns + nm, &[x_final_1, x_final_2], t);

    // 9. The FUSED master tie (#19): ONE point-independent cast reveal converts
    //    both fp8-view claims into master claims at the post-reveal point ρ; the
    //    SGD split's master claim joins the list. HOST PROVER VERBATIM.
    //    Under `fuse_tie = false` the views go back to the caller INSTEAD, which
    //    pays one tie over them plus its own — see `HeadBwdPublic::fuse_tie`.
    let (mut master_claims, cast, fp8_views) = if pubp.fuse_tie {
        let master_h = p.materialize(wit.master_unemb);
        let (list, cast) = crate::profile::timed("head.bwd.master_tie", || {
            crate::cast::prove_chained_multi_ext::<Fp8>(
                &master_h,
                wit.wunemb_fp8_vals,
                nm + nv,
                pubp.master_frac,
                &[wunemb_fp8_1, wunemb_fp8_2],
                t,
            )
        });
        reveal_bytes += (dm * voc) * crate::cast::reveal_record_len::<Fp8>();
        (list, Some(cast), Vec::new())
    } else {
        (Vec::new(), None, vec![wunemb_fp8_1, wunemb_fp8_2])
    };
    master_claims.push(master_sgd);

    HeadBwdOutcome {
        x_final_claim,
        master_claims,
        fp8_views,
        logits_real_claim,
        proof: HeadBwdSgdProof {
            drms, mm_bwd, sgd, bwd_wg, glp_batch, ce, mm_fwd, nf_batch, fwd_norm, x_batch, cast,
            reveal_bytes,
        },
    }
}

/// The softmax numerators of the LM head, derived from the logits THEMSELVES.
///
/// The whole point (gap #12): `exp_int` is not an input the caller can swap for a
/// placeholder-consistent vector — it is a deterministic public function of the
/// tensor the forward matmul is about to be held to.
fn head_exp_from_logits(logits: &[B], tables: &WideExpTables<B>, s: usize, voc: usize) -> Vec<i128> {
    let mut exp_int = vec![0i128; s * voc];
    for i in 0..s {
        let (_max, digits) = crate::wide_exp::score_digits(&logits[i * voc..(i + 1) * voc], &tables.cfg);
        for j in 0..voc {
            exp_int[i * voc + j] = tables.exp_fixed_from_digits(&digits[j]) as i128;
        }
    }
    exp_int
}

/// Verify the resident head backward-SGD. Returns the `x_final` anchor, the
/// `W_unemb` master-claim list, and the `logits_real` claim — or `None`.
///
/// Standalone: it re-derives every challenge from the same transcript and takes
/// nothing from the prover but [`HeadBwdSgdProof`]. Note (module doc) that a
/// tampered `W_unemb'` claim is NOT rejected here; it is rejected by the caller's
/// master opening.
pub fn verify_head_bwd_sgd_sound(
    pubp: &HeadBwdPublic<'_>,
    grad_x_final_claim: &EvalClaim<E>,
    wunemb_prime: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &HeadBwdSgdProof,
) -> Option<HeadBwdVerified> {
    let d = pubp.dims;
    let (ns, nm, nv) = (d.n_s_vars, d.n_model_vars, d.n_vocab_vars);
    let s = 1usize << ns;
    if pubp.rms.n_col != nm
        || pubp.token_ids.len() != s
        || pubp.sum_exp_int.len() != s
        || pubp.sum_exp_field.len() != s
    {
        return None;
    }
    crate::stark::model::backward_ext::absorb_head_scale(t, pubp.s_w);

    let (grad_nf_claim, x_final_1) =
        reduce::verify_drmsnorm_reduce(&pubp.rms, ns, grad_x_final_claim, t, &proof.drms)?;
    // The forward row-scale operand is the CERTIFIED one, never a caller input.
    if proof.drms.r_magnitude.len() != s {
        return None;
    }
    let rf = certified_rf(&proof.drms, &pubp.rms)?;

    let (glp_bwd, wunemb_fp8_1) =
        reduce::verify_matmul_reduce_bt(ns, nv, nm, &grad_nf_claim, t, &proof.mm_bwd)?;
    let (master_sgd, gw) = reduce::verify_sgd_reduce(pubp.lr, wunemb_prime, t, &proof.sgd);
    let (nf_wg, glp_wg) = reduce::verify_outer_reduce(ns, nm, nv, &gw, t, &proof.bwd_wg)?;
    let glp_claim = reduce::verify_batch_claims(ns + nv, &[glp_bwd, glp_wg], t, &proof.glp_batch)?;

    let grad_logits = unscale(glp_claim, pubp.s_w);
    let logits_real_claim = verify_ce_grad_ext(
        pubp.token_ids, pubp.sum_exp_int, pubp.sum_exp_field, pubp.softmax_frac, pubp.tables, ns, nv,
        &grad_logits, t, &proof.ce,
    )?;

    let logits_prod = unscale(logits_real_claim.clone(), pubp.s_w);
    let (nf_fwd, wunemb_fp8_2) =
        reduce::verify_matmul_reduce(ns, nm, nv, &logits_prod, t, &proof.mm_fwd)?;
    let nf_claim = reduce::verify_batch_claims(ns + nm, &[nf_fwd, nf_wg], t, &proof.nf_batch)?;
    let x_final_2 = reduce::verify_rowscale_reduce(&rf, ns, nm, &nf_claim, t, &proof.fwd_norm)?;
    let x_final_claim =
        reduce::verify_batch_claims(ns + nm, &[x_final_1, x_final_2], t, &proof.x_batch)?;

    // The tie, or the deferral. The `cast` proof's PRESENCE must agree with the
    // public `fuse_tie` — a proof that ships a tie under a policy that says the
    // caller owes one (or vice versa) is rejected rather than quietly resolved,
    // so the two sides cannot disagree about who paid.
    let (mut master_claims, fp8_views) = match (pubp.fuse_tie, &proof.cast) {
        (true, Some(cast)) => (
            crate::cast::verify_chained_multi_ext::<Fp8>(
                &[wunemb_fp8_1, wunemb_fp8_2], nm + nv, pubp.master_frac, t, cast,
            )
            .ok()?,
            Vec::new(),
        ),
        (false, None) => (Vec::new(), vec![wunemb_fp8_1, wunemb_fp8_2]),
        _ => return None,
    };
    master_claims.push(master_sgd);

    Some(HeadBwdVerified { x_final_claim, master_claims, fp8_views, logits_real_claim })
}

#[cfg(test)]
mod tests;
