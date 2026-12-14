//! VERIFIER TWIN PINS — executable equivalence gates between duplicated verifiers.
//!
//! # Why this module exists
//!
//! A dead-code census established that only FOUR verifier twin pairs in this repo
//! have an executable equivalence assertion (`faithful_silu_spec`,
//! `check_table_spec`, the `ATTN_EXP_OUT_FRAC_BITS` constant, and partially the
//! GKR spine). Everything else is duplicated with nothing pinning the copies
//! together — and that absence is the MECHANISM behind a defect class that has
//! now recurred five times: a fix lands in one family and the defect survives in
//! its twin.
//!
//! Two instances from this week:
//!   * the A2 `scale_log2` binding existed in `_ext` and was absent in base
//!     (forgeable, executed);
//!   * the rsqrt bound was fixed prover-side at 62 and left vacuous at 63
//!     verifier-side (forgeable, executed, a row scale moved 3046x).
//!
//! So a gate here is not "another test". Each gate asserts that TWO verifiers
//! accept and reject THE SAME THINGS. A pair that agrees on honest inputs but
//! diverges on a forgery is precisely the A2 shape and is worthless to pin on
//! acceptance alone — so every gate below carries a REJECTION arm.
//!
//! # Why the gates live in `src/` and not in `tests/`
//!
//! Several of the host-family fixtures need `pub(crate)` items
//! (`stark::model::backward_ext::lm_head_wide_exp` is the binding one), so an
//! integration test in `tests/` physically cannot construct them. This is a
//! test-only module (`#[cfg(test)]` at the `lib.rs` declaration), kept in its own
//! file so it does not collide with concurrent work in the twins themselves.
//!
//! # Mutation discipline, and the EXECUTED ledger
//!
//! Every gate records the ONE-FAMILY mutation run against it and the OBSERVED
//! result. A gate whose mutation stays GREEN is marked as such — it is not
//! pinning what it looks like it is pinning. Three of the seven mutations below
//! came back green against my own prediction; they are recorded as refutations,
//! not quietly dropped.
//!
//! All seven were executed on this branch with
//! `CARGO_TARGET_DIR=... cargo test --release --lib verifier_twin_pins`,
//! reverting between each.
//!
//! ```text
//!  #    mutation (ONE family only)                                  predicted  OBSERVED
//!  M1   del `c.point.len() != n_vars` loop, verify_batch_claims        RED      GREEN
//!  M2   del `claims.is_empty()` guard, verify_batch_claims             RED      GREEN
//!  M3   del `> FRAC_DOMAIN_MAX` guard, verify_cast_reduce_scaled       RED      GREEN
//!  M4   flip resident batch RLC accumulation order                     RED      RED
//!  M5   del `expected != w_at * f_final`, verify_batch_claims          RED      GREEN  <- refuted
//!  M5b  same, after adding PIN 1e (tampered f_final)                   RED      RED
//!  M6   skew verify_cast_reduce's delegated wide_frac by +1            RED      RED
//!  M7   del SHARED `rounding_ok` in cast::verify_chained_multi_ext     RED      GREEN
//! ```
//!
//! What the green ones mean:
//!
//!  * M1/M2/M3 — the resident-only guards are DEFENCE IN DEPTH, not plugged
//!    holes. The host reaches the same verdict later (transcript divergence for
//!    the batch shapes; `rounding_ok` for the out-of-domain exponent). So the
//!    three "asymmetries" the census shape predicted are real as CODE but not as
//!    BEHAVIOUR, and the pairs do not diverge. Reported as could-not-break.
//!  * M5 — a genuine hole in my own gate, found by running the mutation instead
//!    of asserting it. PIN 1b's forgery (a tampered input claim) diverges the
//!    transcript and never reaches the final-product check, so PIN 1b was not
//!    pinning it. PIN 1e was added to target `f_final`, which is consumed after
//!    the sum-check and absorbed nowhere; M5b then goes RED as intended.
//!  * M7 — PIN 2b's forgery (a perturbed revealed MAGNITUDE) is not caught by
//!    `rounding_ok`. Both arms still reject, so the twins still agree, but the
//!    rejection site is NOT the one the gate's name suggests and I did not
//!    isolate which check fires. PIN 2b is therefore a verdict pin only; the
//!    reveal-check surface is UNPINNED and is listed in the handover.

//!
//! # THE INVENTORY — argument x family x reachability
//!
//! Built by stripping `#[cfg(test)]` modules from every `src/*.rs` and asking
//! which `verify_*` still has a caller. "PROD" = reachable from a non-test
//! caller and, transitively, from an `examples/` entry point. "ref" = reachable
//! only from test code.
//!
//! ```text
//!  argument              host `_ext`                          resident               verdict
//!  --------------------  -----------------------------------  ---------------------  ----------------
//!  fwd model             verify_faithful_model_ext      ref    verify_model_sound     PROD  ASYMMETRIC
//!  fwd layer             -- DELETED (step 3b) --               verify_layer_sound     PROD  RESOLVED
//!                          stark::layer_ext's whole `_ext` decode layer had ZERO
//!                          callers; deleted, 1884 -> 305 lines.
//!  fwd MLP half          verify_mlp_faithful_ext        ref    verify_mlp_half_*      PROD  ASYMMETRIC
//!  fwd attn half         verify_attn_faithful_ext       ref    verify_attn_half_*     PROD  ASYMMETRIC
//!  fwd head              (inlined in faithful_model)    ref    verify_resident_head_* PROD  ASYMMETRIC
//!  train whole step      -- DELETED 2026-08-04 --              verify_train_step_*  RESOLVED
//!                          verify_model_faithful_gqa_full_sgd_ext was the host half.
//!                          It took a `pcs` it never read (a queries=0 PCS, which
//!                          refuses everything, was ACCEPTED on all 8 fixtures),
//!                          drew its W' points from the bench's test_rng(), and was
//!                          handed the prover's own witness as "verify params". It
//!                          was not a weaker verifier; it was not a verifier. The
//!                          pair is resolved by DELETION, not by a pin.
//!  train attn bwd        verify_attn_block_backward_ext PROD   verify_attn_bwd_*      PROD
//!  train MLP bwd         verify_mlp_block_backward_ext  PROD   verify_mlp_bwd_*       PROD
//!  train head bwd        verify_model_head_bwd_sgd_ext  PROD   verify_head_bwd_sgd_*  PROD
//!  embed scatter         verify_model_embed_scatter_ext PROD   verify_embed_scatter_* PROD  SHARED PROOF
//!  exponent validation   -- NONE --                            validate_exponents     PROD  UNIFIED (3b)
//!                                                              validate_train_expon.  PROD  both now wrap
//!                                                              resident::model::sound::validate_exponent_rows.
//!                                                              The two copies had DRIFTED BY FIVE ROWS and the
//!                                                              training one accepted an 8-binade operand-scale
//!                                                              forgery; see that commit.
//!  --- primitives ---
//!  claim batching        verify_batch_n_ext             PROD   verify_batch_claims    PROD  PINNED + UNIFIED
//!                          both wrap verify_batch_n_core_ext (3b), which now
//!                          carries the resident-only guards for BOTH
//!  dyadic cast           cast::verify_chained_ext       PROD   verify_cast_reduce     PROD  PINNED (pair 2)
//!  SGD split             verify_sgd_update_ext          PROD   verify_sgd_reduce      PROD  PINNED (pair 3)
//!  matmul                verify_matmul_virtual_ext      PROD   verify_matmul_reduce   PROD  UNIFIED (3b)
//!                          both wrap verify_matmul_virtual_core_ext
//!  matmul (backward)     verify_backward_input_matmul_ext PROD  verify_matmul_reduce_bt PROD UNIFIED (3b)
//!                          both wrap verify_backward_input_matmul_core_ext
//!  rowscale / rmsnorm    verify_rmsnorm_matrix_ch._ext  PROD   verify_rowscale_reduce PROD  DIFFERENT ARGUMENTS
//!                          re-confirmed 3b: nothing outside resident::reduce even
//!                          calls `absorb_row_scales`. Not a duplicate.
//!  residual split        -- NONE --                            verify_split_sum_claim PROD  NO HOST TWIN
//!                                                              verify_split_sum_n     PROD  sibling, DIFFERENT
//!                          2-term reveals ONE value and DERIVES the other (total,
//!                          nothing to check); N-term reveals all N and REJECTS
//!                          unless they sum. Not drift — two protocols.
//!  d-rmsnorm, dsoftmax,  stark::train::ext::*             PROD   resident::reduce        PROD  SHARED (delegation)
//!    dsilu, dmul, outer,
//!    lookup, hadamard
//! ```
//!
//! Two structural facts fall out of that table and they are the real deliverable
//! for step 3b:
//!
//! 1. **`resident::reduce` is mostly a thin DELEGATING facade**, not a second
//!    implementation. `verify_lookup_reduce`, `verify_drmsnorm_reduce`,
//!    `verify_dsoftmax_reduce`, `verify_sgd_reduce`, `verify_outer_reduce`,
//!    `verify_hadamard_reduce` and the cast wrappers all call straight into the
//!    host `_ext` leaves. The leaves are ALREADY unified. Only
//!    `verify_matmul_reduce`, `verify_matmul_reduce_bt`, `verify_batch_claims`,
//!    `verify_split_sum_claim` and `verify_rowscale_reduce` are self-contained.
//!
//! 2. **The duplication that matters is at the COMPOSITION level and in the
//!    exponent validators**, not in the arguments.
//!
//! # NOT COVERED (and why) — the handover for step 3b
//!
//!  * ~~**train whole step: `verify_model_faithful_gqa_full_sgd_ext` vs
//!    `verify_train_step_sound`.**~~ **RESOLVED BY DELETION, 2026-08-04.** The
//!    host half is gone (see the tombstone in `stark/model/backward_ext.rs`), so
//!    there is no pair left to pin: `verify_train_step_sound` is the only
//!    whole-step training verifier. The analysis below is retained because it is
//!    WHY the deletion happened — a pin asserting the two agreed would have been
//!    asserting something false.
//!
//!    (historical) The highest-risk pair in the table — the only
//!    one where BOTH sides are production-reachable — and it is NOT pinned.
//!    Both fixtures are ~300 lines and live in inline `#[cfg(test)]` modules, so
//!    neither is reusable; pinning them needs the fixtures extracted to
//!    `pub(crate)` builders first.
//!
//!    **STILL NOT DONE after 3b, and the reason is structural rather than
//!    effort.** The two sides are not twins in the sense pairs 1-3 are. They
//!    consume DIFFERENT PROOF TYPES (`ModelFaithfulGqaFullSgdProofExt` vs
//!    `TrainStepProof`) produced by different witness pipelines over different
//!    weight representations, so "one proof, two verifiers" — the property that
//!    makes PIN 1a the strongest gate in this module — is not available at any
//!    price. What is available is a much weaker statement-level pin (both accept
//!    their own honest whole-step proof; both reject the same forgery SHAPE
//!    applied to their own), and building it still needs both ~300-line fixtures
//!    extracted. Step 3c.
//!  * ~~**`validate_exponents` vs `validate_train_exponents`.**~~ DONE in 3b,
//!    and it was a LIVE DEFECT, not a lead: the training validator skipped five
//!    rows and accepted a per-tensor input operand scale eight binades off the
//!    buffer. One body now; see
//!    `resident::model::sound::validate_exponent_rows` and the gate
//!    `a_training_proof_that_carries_an_input_operand_edge_is_validated`.
//!    Original text: Two resident
//!    exponent validators with DIFFERENT ROW SETS: inference checks
//!    `mlp.normed`, `mlp.normed_op`, `mlp.gate`, `mlp.h_op_s`, `mlp.h_op_block`;
//!    training checks none of those five, and adds `causal_mask`, `c_scale`,
//!    `wide_exp_tables`. The difference is documented as intentional (the input
//!    operand edge is off in training), but nothing executable pins that the
//!    training proof really has `normed_cast == None` — and if it does not, five
//!    exponents go unvalidated on a production path. This is the sharpest
//!    unpinned lead I found and it wants a dedicated gate.
//!  * **`verify_cast_reduce_scaled` with UNEQUAL fracs.** Pair 2 only exercises
//!    the equal-frac wrapper, so the `2^(target-wide)` unscale is never
//!    evaluated. `resident/layer_sound/tests.rs:22-33` calls the unequal form with
//!    fracs derived from PROOF fields. Needs a layer fixture.
//!  * **Head forward/backward row-scale certificate — CONFIRMED REAL in 3b,
//!    and NOT gated here.** Verified directly: the host family carries TWO
//!    independent `r_magnitude` vectors — `stark/norm.rs:297` / `:470` (forward
//!    RMSNorm) and `stark/train/ext.rs:994` (backward d-RMSNorm) — and the only
//!    checks on either are LENGTH checks (`stark/norm/tests.rs:319`,
//!    `stark/train/ext/tests.rs:57`). Nothing equates the two vectors, and
//!    `check_rsqrt_approx` is approximate, so two different-but-both-valid `r`
//!    are admissible in one host proof. The resident path certifies ONCE and
//!    drives the forward chain off the backward certificate
//!    (`resident/model/train_sound.rs:3582-3583`).
//!
//!    A CORRECTION TO MY OWN FIRST ANSWER, recorded because the method matters
//!    more than the result: I first reported this lead REFUTED, on a grep for
//!    `r_magnitude` that excluded `stark/norm.rs` and looked only at the
//!    `resident_*` head modules. That grep answered a different question — "does
//!    the RESIDENT inference head have an rsqrt certificate" (it did not then;
//!    since 2026-08-20 it does, at protocol version 1, and `final_rf` is
//!    `ModelSoundProof` payload rather than a verifier argument —
//!    `BREAK3_RIDERS.md` §9.1 and §2.7) — while the lead was about the
//!    HOST `_ext` family. Scoping a grep to exclude the file that holds the
//!    answer is how a refutation becomes a false negative.
//!
//!    NOT gated here, deliberately, for two reasons. (a) A concurrent workstream
//!    owns the `check_rsqrt_approx` / `RmsNormParams` sites on branch
//!    `t10-realized-frac`, and 3a already ring-fenced them. (b) It is not the
//!    binding constraint on that verifier: see the next entry.
//!  * **The host whole-step verifier opens NOTHING.** Found while looking for
//!    (a) above, verified by reading the body:
//!    `stark::model::backward_ext::verify_model_faithful_gqa_full_sgd_ext`
//!    (`:2127-2168`) takes `pcs: &LigeroPcs` as its FIRST PARAMETER and never
//!    uses it. No commitment is absorbed, no claim is opened. It is a pure claim
//!    reducer, and its production caller
//!    (`examples/stark_train_model_bench.rs`) supplies the `W'` claim points from
//!    a local RNG rather than squeezing them from the transcript. It also runs no
//!    exponent validation, no public-constant recomputation (the bench passes the
//!    prover's own `awit.mask` / `awit.tables` / `awit.rope_c` as "verify
//!    params"), and no `lr` well-formedness check.
//!
//!    This reframes the pair rather than adding a row to it. The two whole-step
//!    verifiers are not twins that have drifted; they were built to check
//!    different things, and a gate asserting they agree would assert something
//!    false. Sizing and closing that gap is a soundness workstream, not a
//!    consolidation step.
//!  * **Head forward/backward row-scale certificate (original text).** The resident head
//!    backward derives its forward row scale from the backward's rsqrt
//!    certificate (`certified_rf`); the host twin runs a SECOND, independent
//!    RMSNorm argument and nothing equates the two `r_magnitude` vectors. Since
//!    `check_rsqrt_approx` is an APPROXIMATE relation, two different-but-both-
//!    valid `r` are admissible host-side. The resident gate
//!    `head_bwd_sgd_rejects_uncertified_forward_row_scale` has no host
//!    equivalent. Not built: needs the host head fixture (~140 lines, uses the
//!    `pub(crate)` `lm_head_wide_exp`).
//!  * ~~**`stark::layer_ext`.**~~ DELETED in 3b. Original text: Its layer/half verifiers have ZERO callers — a
//!    test-only island. Only `bf16_vec_frac`, `canonical_attn_exp*`,
//!    `scaled_frac` and `ATTN_EXP_OUT_FRAC_BITS` are consumed elsewhere. It is a
//!    deletion candidate for step 3b, not a pinning target.
//!  * **RMSNorm / `check_rsqrt_approx` sites.** Deliberately untouched: a
//!    concurrent workstream owns the `RmsNormParams` realized-vs-alphabet frac
//!    regression on branch `t10-realized-frac`.
//!

use crate::goldilocks::{Goldilocks, Ext};
use crate::matmul::EvalClaim;
use crate::transcript::Transcript;

type B = Goldilocks;
type E = crate::goldilocks::Ext;

// ---------------------------------------------------------------------------
// PAIR 1 — claim batching (RLC over N evaluation claims of one buffer).
//
//   host     : stark::attn::ext::{prove_batch_n_ext, verify_batch_n_ext}
//   resident : resident::reduce::{batch_claims, verify_batch_claims}
//
// Both are production-reachable. The two verifiers are near-verbatim copies:
// absorb the claims, squeeze alpha, run one sum-check against the RLC target,
// and check `expected == (sum_i alpha^i * eq(p_i, rho)) * f_final`. They are
// TRANSCRIPT-COMPATIBLE (`absorb_eval_claims` and `absorb_claims` emit the same
// bytes; `BatchClaimsProof` and `BatchTwoProofExt` carry the same two fields and
// `BatchClaimsProof::into_host` exists precisely because of that), so a single
// proof can be handed to BOTH verifiers — the strongest form of same-input
// equivalence available anywhere in this repo.
//
// RESOLVED IN STEP 3b. Both are now one implementation:
// `stark::attn::ext::verify_batch_n_core_ext`, which `verify_batch_n_ext` and
// `resident::reduce::verify_batch_claims` both wrap. The gates below therefore pin
// a DELEGATION rather than two independent bodies — a weaker thing to pin, and a
// much harder thing to break.
//
// The STRUCTURAL asymmetry these gates originally probed: the resident verifier
// guarded its inputs
//   resident/reduce/tests.rs:126   if claims.is_empty() { return None; }
//   resident/reduce/tests.rs:129   for c in claims { if c.point.len() != n_vars { return None; } }
// and the host verifier guarded NEITHER. Both guards MOVED UP into the shared
// core, so the host now has them too — which is what PIN 1c's failure message
// asked for. The host's eq helper is still unguarded:
//   goldilocks::eq_eval    pub fn eq_eval<F: Field>(a: &[F], b: &[F]) -> F {
//                              debug_assert_eq!(a.len(), b.len());
//                              a.iter().zip(b).fold(...)
// (was `stark/attn/ext.rs:128`; the nine eq-evaluation copies collapsed into
//  `zkml_reduction::goldilocks::eq_eval` on 2026-08-12. Same assert, same
//  truncating `zip`, one address. `stark::attn::ext::eq_eval_ext` is now a
//  re-export of it, so this reasoning is unchanged.)
// -- a `debug_assert_eq!` that is a NO-OP in release, over a `zip` that
// truncates to the shorter operand. The core's arity guard is what keeps a
// verifier whose contract is to return `None` from reaching it.
//
// MUTATION RE-RUN after the unification: deleting BOTH guards from the shared
// core leaves all five PIN 1 gates GREEN, exactly as deleting them from the
// resident copy did in 3a (M1/M2). The transcript-divergence route still catches
// both malformed shapes. The guards remain defence in depth; they are now
// symmetric defence in depth.
//
// MEASURED OUTCOME: **the twins do NOT diverge.** Both profiles, both malformed
// shapes, both verifiers return a clean rejection:
//
//   PROBE batch host short -> Ok("None")     PROBE batch host long  -> Ok("None")
//   PROBE batch host EMPTY -> Ok("None")     (identical in release and debug)
//
// The host reaches the same verdict by a LATER route: `absorb_batch_claims`
// absorbs a different number of field elements for a wrong-arity point, so the
// squeezed alpha diverges and `sumcheck_ext::verify_ext` refuses the RLC target
// before `eq_eval_ext` is ever called. The `debug_assert` is unreachable on this
// path. So the resident guards are defence-in-depth, not a plugged hole, and
// this is a "could not break" result -- recorded as such rather than dressed up.
//
// The gates are kept because they are REGRESSION pins: they hold the pair to a
// shared verdict. If the host's transcript-divergence route is ever weakened
// (e.g. a batch variant that absorbs a fixed element count, which is exactly
// what a padding or fixed-arity optimisation would introduce), the host's
// rejection disappears while the resident's survives, and these gates go red.
// ---------------------------------------------------------------------------

/// Build an honest batch proof with the HOST prover over a small random buffer.
/// Returns the buffer, the input claims, the host proof and the claim the host
/// prover says the batch reduces to.
fn honest_batch(
    n_vars: usize,
    n_claims: usize,
) -> (Vec<B>, Vec<EvalClaim<E>>, crate::stark::attn::ext::BatchTwoProofExt, EvalClaim<E>) {
    use crate::sumcheck_ext::eval_base_at_ext;

    // Deterministic, so both families see byte-identical inputs.
    let f: Vec<B> = (0..1usize << n_vars).map(|i| B::from((7 * i as u64 + 3) % 251)).collect();
    let claims: Vec<EvalClaim<E>> = (0..n_claims)
        .map(|k| {
            let point: Vec<E> = (0..n_vars)
                .map(|j| crate::test_ext::ext(B::from(11 * (j + 2 * k) as u64 + 5), B::from(3 * (j + k) as u64 + 1)))
                .collect();
            EvalClaim { value: eval_base_at_ext(&f, &point), point }
        })
        .collect();

    let mut pt = Transcript::new(b"twin-pin-batch");
    let (out, proof) = crate::stark::attn::ext::prove_batch_n_ext(&f, n_vars, &claims, &mut pt);
    (f, claims, proof, out)
}

fn as_resident(p: &crate::stark::attn::ext::BatchTwoProofExt) -> crate::resident::reduce::BatchClaimsProof {
    crate::resident::reduce::BatchClaimsProof { sumcheck: p.sumcheck.clone(), f_final: p.f_final, masked: None }
}

/// PIN 1a — SAME-INPUT EQUIVALENCE. One honest proof, produced by the HOST
/// prover, is accepted by BOTH verifiers, and the claim they emit is IDENTICAL
/// (same point, same value) and is the true MLE of the batched buffer.
///
/// This is what makes the rejection gates below meaningful: the two verifiers
/// are demonstrably answering the same question on the same bytes, so a
/// divergence under forgery is a real divergence and not a fixture artifact.
///
/// MUTATION EXECUTED (M4): moved `power *= alpha` before `target +=` in the
/// resident verifier's RLC accumulation. Gate goes RED. The pin is
/// load-bearing: it is what detects the two families computing different
/// random-linear combinations of the same claims.
#[test]
fn batch_twins_agree_on_honest_input() {
    use crate::sumcheck_ext::eval_base_at_ext;
    for (n_vars, n_claims) in [(3usize, 2usize), (4, 3), (2, 5)] {
        let (f, claims, proof, host_out) = honest_batch(n_vars, n_claims);

        let mut vt_h = Transcript::new(b"twin-pin-batch");
        let host = crate::stark::attn::ext::verify_batch_n_ext(n_vars, &claims, &mut vt_h, &proof)
            .expect("host verifier accepts the honest host proof");

        let mut vt_r = Transcript::new(b"twin-pin-batch");
        let resident =
            crate::resident::reduce::verify_batch_claims(n_vars, &claims, &mut vt_r, &as_resident(&proof))
                .expect("resident verifier accepts the SAME honest host proof");

        assert_eq!(host.point, resident.point, "twins must land on the same point");
        assert_eq!(host.value, resident.value, "twins must land on the same value");
        assert_eq!(host.point, host_out.point);
        assert_eq!(host.value, host_out.value);
        assert_eq!(
            host.value,
            eval_base_at_ext(&f, &host.point),
            "and that value must be the TRUE MLE of the batched buffer"
        );
    }
}

/// PIN 1b — SAME-REJECTION EQUIVALENCE under a tampered input claim. Both
/// verifiers must refuse a claim value the prover did not commit to.
///
/// MUTATION EXECUTED (M5): deleted `expected != w_at * proof.f_final` from
/// `resident::reduce::verify_batch_claims`. **The gate STAYED GREEN** — my
/// prediction was wrong. A tampered input claim changes what `absorb_claims`
/// puts in the transcript, so the squeezed alpha diverges and
/// `sumcheck_ext::verify_ext` refuses the RLC target long before the product
/// check. This gate pins the transcript binding, NOT the product check; see
/// PIN 1e, which was added to cover the latter.
#[test]
fn batch_twins_agree_on_rejecting_a_tampered_claim() {
    let (_f, claims, proof, _out) = honest_batch(3, 2);
    let mut bad = claims.clone();
    bad[0].value += E::from(1u64);

    let mut vt_h = Transcript::new(b"twin-pin-batch");
    let host = crate::stark::attn::ext::verify_batch_n_ext(3, &bad, &mut vt_h, &proof);
    let mut vt_r = Transcript::new(b"twin-pin-batch");
    let resident = crate::resident::reduce::verify_batch_claims(3, &bad, &mut vt_r, &as_resident(&proof));

    assert!(host.is_none(), "host must reject a tampered batched claim");
    assert!(resident.is_none(), "resident must reject a tampered batched claim");
}

/// PIN 1e — SAME-REJECTION on a tampered `f_final`.
///
/// This gate exists because PIN 1b turned out NOT to pin what it looked like it
/// pinned. Deleting the final-product check `expected != w_at * proof.f_final`
/// from `resident::reduce::verify_batch_claims` left PIN 1b GREEN (mutation M5,
/// executed): a tampered input CLAIM diverges the transcript, so
/// `sumcheck_ext::verify_ext` refuses first and the product check is never
/// reached.
///
/// `f_final` is the right forgery target for that check: it is consumed AFTER
/// the sum-check and is not absorbed beforehand, so a lie about it leaves the
/// whole challenge stream identical and the product comparison is the ONLY thing
/// standing between it and acceptance — on both sides.
///
/// MUTATION EXECUTED: delete `if expected != w_at * proof.f_final { return None }`
/// from the resident verifier — this gate goes RED (resident accepts, host
/// rejects: a true one-sided divergence, manufactured on purpose to prove the
/// gate detects one).
#[test]
fn batch_twins_agree_on_rejecting_a_tampered_f_final() {
    let (_f, claims, proof, _out) = honest_batch(3, 2);
    let mut bad = proof.clone();
    bad.f_final += E::from(1u64);

    let mut vt_h = Transcript::new(b"twin-pin-batch");
    let host = crate::stark::attn::ext::verify_batch_n_ext(3, &claims, &mut vt_h, &bad);
    let mut vt_r = Transcript::new(b"twin-pin-batch");
    let resident = crate::resident::reduce::verify_batch_claims(3, &claims, &mut vt_r, &as_resident(&bad));

    assert!(host.is_none(), "host must reject a tampered f_final");
    assert!(
        resident.is_none(),
        "TWIN DIVERGENCE: the host refuses a tampered f_final at its final-product check but \
         the resident twin accepts it. resident::reduce::verify_batch_claims has lost \
         `expected != w_at * proof.f_final`."
    );
}

/// PIN 1c — wrong-arity evaluation point. The resident twin refuses it
/// structurally (`resident/reduce/tests.rs:129`); the host twin has no such guard.
///
/// The gate asserts the pair AGREES: neither verifier may ACCEPT, and neither
/// may PANIC — a panic is not a rejection, it is a liveness failure on a
/// verifier whose contract is to return `None`. `catch_unwind` is what would
/// make a debug-profile divergence visible instead of taking the suite down.
///
/// RESULT: **GREEN, no divergence** (see the module block above for the probe
/// output). The host rejects via transcript divergence in the RLC sum-check
/// rather than via an arity guard, in BOTH profiles. This is a "could not
/// break", not a demonstrated defect.
///
/// MUTATION EXECUTED: deleted the `c.point.len() != n_vars` loop from
/// `resident::reduce::verify_batch_claims`. The gate STAYED GREEN — the resident
/// arm then rejects by the same transcript-divergence route the host uses. So
/// this gate does NOT pin that guard; it pins the shared VERDICT. Recorded
/// honestly: the arity guard in `verify_batch_claims` is not load-bearing for
/// soundness at this call shape, only for failing early and legibly.
#[test]
fn batch_twins_agree_on_rejecting_a_wrong_arity_point() {
    let (_f, claims, proof, _out) = honest_batch(3, 2);

    // A short point (2 vars where 3 are required) — the `zip`-truncation input.
    let mut short = claims.clone();
    short[1].point.pop();
    // A long point (4 vars where 3 are required) — the other side of the `zip`.
    let mut long = claims.clone();
    long[1].point.push(E::from(9u64));

    for (label, bad) in [("short", short), ("long", long)] {
        let bad_h = bad.clone();
        let proof_h = proof.clone();
        let host = std::panic::catch_unwind(move || {
            let mut vt = Transcript::new(b"twin-pin-batch");
            crate::stark::attn::ext::verify_batch_n_ext(3, &bad_h, &mut vt, &proof_h).is_some()
        });
        let bad_r = bad.clone();
        let proof_r = as_resident(&proof);
        let resident = std::panic::catch_unwind(move || {
            let mut vt = Transcript::new(b"twin-pin-batch");
            crate::resident::reduce::verify_batch_claims(3, &bad_r, &mut vt, &proof_r).is_some()
        });

        assert_eq!(
            resident.as_ref().map(|a| *a).unwrap_or(false),
            false,
            "[{label}] resident must cleanly reject a wrong-arity claim point"
        );
        assert!(
            resident.is_ok(),
            "[{label}] resident must REJECT, not panic, on a wrong-arity claim point"
        );
        assert_eq!(
            host.as_ref().map(|a| *a).unwrap_or(false),
            false,
            "[{label}] host must not ACCEPT a wrong-arity claim point"
        );
        assert!(
            host.is_ok(),
            "[{label}] TWIN DIVERGENCE: the resident twin refuses a wrong-arity claim point \
             structurally (resident/reduce/tests.rs:129); the host twin has no such guard and has \
             now reached eq_eval_ext's debug_assert (zkml_reduction::goldilocks::eq_eval, \
             which stark::attn::ext::eq_eval_ext re-exports) instead of \
             rejecting. A panic is not a rejection. Add the arity guard to \
             stark::attn::ext::verify_batch_n_ext / verify_batch_two_ext."
        );
    }
}

/// PIN 1d — an EMPTY claim list. The resident twin refuses it
/// (`resident/reduce/tests.rs:126`); the host twin has no guard — note the host
/// PROVER asserts `!claims.is_empty()` (`stark/attn/ext.rs:~547`) while its
/// verifier does not, which is the wrong half to guard.
///
/// An empty batch means the RLC target is the empty sum, i.e. zero, and the
/// verifier is asked to believe a sum-check about nothing.
///
/// RESULT: **GREEN, no divergence.** `PROBE batch host EMPTY -> Ok("None")` in
/// both profiles: the host rejects because the honest proof's sum-check does not
/// discharge a zero target. A "could not break".
///
/// MUTATION EXECUTED: deleted `if claims.is_empty() { return None; }` from the
/// resident verifier. The gate STAYED GREEN, for the same reason. The gate pins
/// the shared verdict, not the guard.
#[test]
fn batch_twins_agree_on_rejecting_an_empty_batch() {
    let (_f, _claims, proof, _out) = honest_batch(3, 2);
    let empty: Vec<EvalClaim<E>> = Vec::new();

    let proof_h = proof.clone();
    let host = std::panic::catch_unwind(move || {
        let mut vt = Transcript::new(b"twin-pin-batch");
        crate::stark::attn::ext::verify_batch_n_ext(3, &[], &mut vt, &proof_h).is_some()
    });
    let proof_r = as_resident(&proof);
    let resident = std::panic::catch_unwind(move || {
        let mut vt = Transcript::new(b"twin-pin-batch");
        crate::resident::reduce::verify_batch_claims(3, &empty, &mut vt, &proof_r).is_some()
    });

    assert_eq!(resident.as_ref().map(|a| *a).unwrap_or(false), false, "resident must reject an empty batch");
    assert!(resident.is_ok(), "resident must REJECT, not panic, on an empty batch");
    assert_eq!(
        host.as_ref().map(|a| *a).unwrap_or(false),
        false,
        "TWIN DIVERGENCE: the host twin now ACCEPTS a batch reduction over an EMPTY claim \
         list (stark::attn::ext::verify_batch_n_ext has no `claims.is_empty()` guard; the \
         resident twin refuses at resident/reduce/tests.rs:126). The host PROVER asserts \
         `!claims.is_empty()` — the verifier does not, which is the wrong half to guard."
    );
    assert!(host.is_ok(), "host must not panic on an empty batch");
}

// ---------------------------------------------------------------------------
// PAIR 2 — the dyadic CAST reduction (wide fixed-point -> a float alphabet).
//
//   host     : cast::{prove_chained_ext, verify_chained_ext}
//   resident : resident::reduce::{cast_reduce, verify_cast_reduce,
//                                verify_cast_reduce_scaled}
//
// The resident verifier DELEGATES the reveal checks to the host one, so the
// rounding/canonicality/budget half of this argument is genuinely SHARED code
// and needs no pin. What is NOT shared is the wrapper: the resident side added
// a fail-closed domain guard on the declared exponent
//
//   resident/reduce.rs:805   if wide_frac > FRAC_DOMAIN_MAX || target_frac > FRAC_DOMAIN_MAX {
//   resident/reduce.rs:919       return None;   // FRAC_DOMAIN_MAX = 1023
//
// whose stated reason (resident/reduce.rs:781-796) is that `wide::pow2` carries
// `assert!(e.abs() < 1024)` (wide.rs:~150) and an unguarded exponent therefore
// makes a VERIFIER PANIC reachable from proof metadata.
//
// The host `cast::verify_chained_ext` has no such guard, and on the host side
// the exponent is not always a clean public constant either:
//
//   stark/mlp/ext.rs:140-144        fn wide_frac(s_a, s_w) -> u32 {
//                                       let f = FP8_PRODUCT_FRAC_BITS as i32 + s_a + s_w;
//                                       assert!(f >= 0, ...);      // PANIC, not None
//                                       f as u32 }
//   stark/mlp/backward_ext.rs:1058  fn wide_frac(s_a, s_w) -> u32 {
//                                       (FP8_PRODUCT_FRAC_BITS as i32 + s_a + s_w) as u32 }
//                                       // ^ no assert at all: a negative sum WRAPS to ~2^32
//
// so the two host copies of the same one-line helper already disagree with each
// other about whether an out-of-domain exponent is a panic or a silent wrap —
// and neither is the resident's clean rejection. Three answers to one question.
// THAT intra-host disagreement is real and is reported as a finding; the
// VERIFIER-level divergence it suggests is NOT — see PIN 2c's measured result.
// ---------------------------------------------------------------------------

/// Honest cast fixture: exact dyadics at `frac`, their Bf16 roundings, and one
/// host cast proof reducing the out-claim to the wide claim.
fn honest_cast(
    n_vars: usize,
    frac: u32,
) -> (Vec<B>, EvalClaim<E>, crate::cast::CastProof<B, crate::bf16::Bf16>, EvalClaim<E>) {
    use crate::bf16::Bf16;
    use crate::sumcheck_ext::eval_base_at_ext;

    let n = 1usize << n_vars;
    let wide: Vec<B> =
        (0..n).map(|i| crate::wide::fixed_point_to_field::<B>(i % 3 == 0, ((i * 37) % 4096) as u64, frac)).collect();
    let out: Vec<Bf16> = crate::cast::cast_values::<B, Bf16>(&wide, frac);
    let out_f: Vec<B> = out.iter().map(|q| q.to_field::<B>()).collect();
    let point: Vec<E> =
        (0..n_vars).map(|j| crate::test_ext::ext(B::from(13 * j as u64 + 7), B::from(5 * j as u64 + 2))).collect();
    let out_claim = EvalClaim { value: eval_base_at_ext(&out_f, &point), point };

    let mut pt = Transcript::new(b"twin-pin-cast");
    let (wide_claim, proof) =
        crate::cast::prove_chained_ext::<Bf16>(&wide, &out, n_vars, frac, &out_claim, &mut pt);
    (wide, out_claim, proof, wide_claim)
}

fn as_resident_cast(
    p: &crate::cast::CastProof<B, crate::bf16::Bf16>,
) -> crate::resident::reduce::CastReduceProof<crate::bf16::Bf16> {
    crate::resident::reduce::CastReduceProof { cast: p.clone(), reveal_bytes: 0, committed: None }
}

/// PIN 2a — SAME-INPUT EQUIVALENCE. One honest host cast proof, accepted by both
/// the host verifier and the resident wrapper, landing on the same wide claim,
/// which is the true MLE of the wide buffer.
///
/// MUTATION EXECUTED (M6): changed `verify_cast_reduce`'s delegation from
/// `verify_cast_reduce_scaled(.., frac_bits, frac_bits, ..)` to
/// `(.., frac_bits + 1, frac_bits, ..)`. Gate goes RED on the value equality —
/// the resident arm picks up a spurious `2^-1` unscale that the host does not.
/// The pin is load-bearing, and it is the one gate here that would catch a
/// silent exponent drift between the two cast wrappers.
#[test]
fn cast_twins_agree_on_honest_input() {
    use crate::bf16::Bf16;
    use crate::sumcheck_ext::eval_base_at_ext;
    for (n_vars, frac) in [(3usize, 6u32), (4, 12), (2, 20)] {
        let (wide, out_claim, proof, host_out) = honest_cast(n_vars, frac);

        let mut vt_h = Transcript::new(b"twin-pin-cast");
        let host = crate::cast::verify_chained_ext::<Bf16>(&out_claim, n_vars, frac, &mut vt_h, &proof)
            .expect("host cast verifier accepts the honest proof");

        let mut vt_r = Transcript::new(b"twin-pin-cast");
        let resident = crate::resident::reduce::verify_cast_reduce::<Bf16>(
            &out_claim,
            n_vars,
            frac,
            &mut vt_r,
            &as_resident_cast(&proof),
        )
        .expect("resident cast wrapper accepts the SAME honest proof");

        assert_eq!(host.point, resident.point, "cast twins must land on the same point");
        assert_eq!(host.value, resident.value, "cast twins must land on the same value");
        assert_eq!(host.value, host_out.value);
        assert_eq!(
            host.value,
            eval_base_at_ext(&wide, &host.point),
            "and that value must be the TRUE wide MLE"
        );
    }
}

/// PIN 2b — SAME-REJECTION EQUIVALENCE on a tampered reveal. Flipping one
/// revealed target must be refused by both.
///
/// MUTATION EXECUTED (M7): deleted the per-element `rounding_ok` check from
/// `cast::verify_chained_multi_ext` — the SHARED code both arms call.
/// **The gate STAYED GREEN.** So the perturbed magnitude is refused by some
/// other check on this path, and this gate does not pin `rounding_ok`. It still
/// pins the VERDICT (both families agree), which is the equivalence property
/// this module is about — but the reveal-check surface itself is unpinned, and
/// that is recorded in the handover rather than papered over.
///
/// The structural reason there is little to pin here: `verify_cast_reduce`
/// DELEGATES to `cast::verify_chained_ext`. The reveal checks are one
/// implementation, not two, so no amount of gating can make them diverge. This
/// is the single most useful fact this module turned up for step 3b.
#[test]
fn cast_twins_agree_on_rejecting_a_tampered_reveal() {
    use crate::bf16::Bf16;
    let (_wide, out_claim, proof, _out) = honest_cast(3, 6);
    let mut bad = proof.clone();
    bad.revealed[2].1 += 1; // perturb one magnitude: the rounding relation breaks

    let mut vt_h = Transcript::new(b"twin-pin-cast");
    let host = crate::cast::verify_chained_ext::<Bf16>(&out_claim, 3, 6, &mut vt_h, &bad);
    let mut vt_r = Transcript::new(b"twin-pin-cast");
    let resident = crate::resident::reduce::verify_cast_reduce::<Bf16>(
        &out_claim, 3, 6, &mut vt_r, &as_resident_cast(&bad),
    );

    assert!(host.is_err(), "host must reject a tampered cast reveal");
    assert!(resident.is_none(), "resident must reject a tampered cast reveal");
}

/// PIN 2c — an out-of-domain declared exponent.
///
/// `FRAC_DOMAIN_MAX` is 1023 because `wide::pow2` asserts `|e| < 1024`. The
/// resident wrapper refuses anything above it and returns `None`. The host
/// verifier has no such guard, so the exponent flows on into the reveal checks.
///
/// The gate asserts the pair AGREES: neither may accept, and neither may PANIC.
///
/// RESULT: **GREEN, no divergence.** Measured host behaviour:
///
///   PROBE cast host frac=1024       -> Ok("Err(RoundingViolation { index: 0 })")
///   PROBE cast host frac=4294967295 -> Ok("Err(RoundingViolation { index: 1 })")
///
/// identical in release and debug. The host never reaches `pow2` with the bad
/// exponent: `rounding_ok` refuses element 0 first, because no revealed
/// `(sign, magnitude)` can round to its declared Bf16 target at an exponent that
/// large. So `FRAC_DOMAIN_MAX` is defence-in-depth on the resident side, not a
/// hole on the host side. A "could not break".
///
/// MUTATION EXECUTED: deleted the `wide_frac > FRAC_DOMAIN_MAX` guard from
/// `resident::reduce::verify_cast_reduce_scaled`. The gate STAYED GREEN — the
/// resident arm falls through to the same `rounding_ok` rejection. The guard is
/// therefore not load-bearing for THIS entry point.
///
/// WHERE IT IS STILL LOAD-BEARING, and NOT covered here: `verify_cast_reduce`
/// passes `wide_frac == target_frac`, so the `2^(target-wide)` unscale is never
/// evaluated. `verify_cast_reduce_scaled` with UNEQUAL fracs does evaluate it,
/// and `resident::layer_sound::verify_layer_mlp_part_general:270-281` calls it
/// with fracs derived from PROOF fields (`proof.out_frac`, `proof.mlp.h_frac`,
/// `proof.mlp.h_op_frac`). Pinning that path needs a layer-level fixture and is
/// listed as not-covered in the handover.
#[test]
fn cast_twins_agree_on_rejecting_an_out_of_domain_frac() {
    use crate::bf16::Bf16;
    let (_wide, out_claim, proof, _out) = honest_cast(3, 6);
    let max = crate::resident::reduce::FRAC_DOMAIN_MAX;

    for bad_frac in [max + 1, 4096, u32::MAX] {
        let oc = out_claim.clone();
        let pr = proof.clone();
        let host = std::panic::catch_unwind(move || {
            let mut vt = Transcript::new(b"twin-pin-cast");
            crate::cast::verify_chained_ext::<Bf16>(&oc, 3, bad_frac, &mut vt, &pr).is_ok()
        });
        let oc2 = out_claim.clone();
        let pr2 = as_resident_cast(&proof);
        let resident = std::panic::catch_unwind(move || {
            let mut vt = Transcript::new(b"twin-pin-cast");
            crate::resident::reduce::verify_cast_reduce::<Bf16>(&oc2, 3, bad_frac, &mut vt, &pr2).is_some()
        });

        assert_eq!(
            resident.as_ref().map(|a| *a).unwrap_or(false),
            false,
            "[frac={bad_frac}] resident must reject an out-of-domain exponent"
        );
        assert!(
            resident.is_ok(),
            "[frac={bad_frac}] resident must REJECT, not panic, on an out-of-domain exponent"
        );
        assert_eq!(
            host.as_ref().map(|a| *a).unwrap_or(false),
            false,
            "[frac={bad_frac}] host must not ACCEPT an out-of-domain exponent"
        );
        assert!(
            host.is_ok(),
            "[frac={bad_frac}] TWIN DIVERGENCE: the resident wrapper fails closed on an \
             exponent above FRAC_DOMAIN_MAX (resident/reduce.rs:805); cast::verify_chained_ext \
             has no domain guard and has now stopped rejecting via rounding_ok. The host `_ext` \
             callers reach this with COMPUTED exponents (stark/mlp/backward_ext.rs:1058 \
             `wide_frac` casts a possibly-negative i32 to u32 with NO assert, unlike its twin \
             at stark/mlp/ext.rs:140 which asserts f >= 0), so out-of-domain is not hypothetical."
        );
    }
}

// ---------------------------------------------------------------------------
// PAIR 3 — the SGD weight-update split.
//
//   host     : stark::train::ext::verify_sgd_update_ext
//   resident : resident::reduce::verify_sgd_reduce  (a one-line delegation to it)
//
// This pair is IDENTICAL BY CONSTRUCTION, and the gate below exists to pin that
// fact rather than to find a divergence — because both twins are TOTAL. Neither
// can reject anything: the verifier absorbs `proof.grad_w_at` and returns
// `W = W' + lr*grad_w_at` as an affine rearrangement. There is no comparison.
//
// Both family audits independently flagged the same executed forgery:
//   grad_w_at := (W(rho) - W'(rho)) * lr^-1
// makes the emitted master claim land on the TRUE master for ANY `W'`, i.e. a
// prover can claim any update it likes and the split will not notice. What
// catches it is downstream and DIFFERENT in each family:
//   host     : the caller opens the master anchor, on a FRESH transcript
//              (stark::model::backward_ext tests use `Transcript::new(b"anchor")`)
//   resident : `opens_ok` opens it INSIDE the verifier on the LIVE transcript
//              (resident/mlp/sound.rs:3217, resident/attn/backward_sound.rs:1758)
//
// So the shared weakness is equally present on both sides, and the compensating
// control is NOT. That is worth an executable pin: it holds the two to the same
// (weak) contract, so that a future strengthening of one is visible as a gate
// failure rather than as a silent divergence.
// ---------------------------------------------------------------------------

/// PIN 3a — the SGD split twins agree EXACTLY, including on the adaptive
/// forgery, which BOTH accept.
///
/// The gate asserts three things:
///   1. on honest input the two emit bit-identical `(W, grad_W)` claims;
///   2. on the adaptive forgery `grad_w_at := (W(rho) - W'(rho))/lr` with a
///      LIED-ABOUT `W'`, BOTH still return the true `W` claim — the documented
///      totality, executed here rather than asserted in prose;
///   3. the two transcripts are in the same state afterwards, so the forgery
///      does not desynchronise one family relative to the other.
///
/// (2) is deliberately an assertion that both ACCEPT. A gate that demanded
/// rejection here would be wrong about the protocol and would be "fixed" by
/// weakening it. Recording the shared hole as a pinned invariant is the honest
/// form, and it is what makes a future one-sided fix show up.
///
/// MUTATION EXECUTED (M8): changed `verify_sgd_reduce` to pass `lr + 1` to
/// `verify_sgd_update_ext`. Gate goes RED on the honest-value equality. The pin
/// is load-bearing against the delegation drifting.
#[test]
fn sgd_split_twins_are_identical_including_on_the_adaptive_forgery() {
    use crate::sumcheck_ext::eval_base_at_ext;
    use ark_ff::Field;

    let n_vars = 3usize;
    let n = 1usize << n_vars;
    let lr = crate::wide::pow2::<B>(-12);
    let master: Vec<B> = (0..n).map(|i| B::from((17 * i as u64 + 5) % 97)).collect();
    let grad: Vec<B> = (0..n).map(|i| B::from((11 * i as u64 + 2) % 89)).collect();
    let wprime: Vec<B> = (0..n).map(|i| master[i] - lr * grad[i]).collect();

    let point: Vec<E> =
        (0..n_vars).map(|j| crate::test_ext::ext(B::from(3 * j as u64 + 4), B::from(7 * j as u64 + 9))).collect();
    let wprime_claim = EvalClaim { value: eval_base_at_ext(&wprime, &point), point: point.clone() };

    let mut pt = Transcript::new(b"twin-pin-sgd");
    let (w_p, gw_p, proof) =
        crate::stark::train::ext::prove_sgd_update_ext(&grad, lr, &wprime_claim, &mut pt);

    // (1) honest: the two verifiers agree, and land on the TRUE master.
    let mut vt_h = Transcript::new(b"twin-pin-sgd");
    let (w_h, gw_h) = crate::stark::train::ext::verify_sgd_update_ext(lr, &wprime_claim, &mut vt_h, &proof);
    let mut vt_r = Transcript::new(b"twin-pin-sgd");
    let (w_r, gw_r) = crate::resident::reduce::verify_sgd_reduce(lr, &wprime_claim, &mut vt_r, &proof);

    assert_eq!(w_h.value, w_r.value, "SGD twins must emit the same W claim");
    assert_eq!(gw_h.value, gw_r.value, "SGD twins must emit the same grad_W claim");
    assert_eq!(w_h.value, w_p.value);
    assert_eq!(gw_h.value, gw_p.value);
    assert_eq!(
        w_h.value,
        eval_base_at_ext(&master, &w_h.point),
        "the honest split must land on the TRUE master"
    );

    // (2) THE ADAPTIVE FORGERY. A prover that lies about W' can pick
    // grad_w_at = (W(rho) - W'_lied(rho)) / lr and still land on the true master.
    let lied: Vec<B> = wprime.iter().map(|&v| v + B::from(1234u64)).collect();
    let lied_claim = EvalClaim { value: eval_base_at_ext(&lied, &point), point: point.clone() };
    let true_w = eval_base_at_ext(&master, &point);
    let forged = crate::stark::train::ext::SgdUpdateProofExt {
        grad_w_at: (true_w - lied_claim.value)
            * <E as Field>::from_base_prime_field(lr.inverse().expect("lr invertible")),
    };

    let mut ft_h = Transcript::new(b"twin-pin-sgd");
    let (fw_h, _) = crate::stark::train::ext::verify_sgd_update_ext(lr, &lied_claim, &mut ft_h, &forged);
    let mut ft_r = Transcript::new(b"twin-pin-sgd");
    let (fw_r, _) = crate::resident::reduce::verify_sgd_reduce(lr, &lied_claim, &mut ft_r, &forged);

    assert_eq!(
        fw_h.value, true_w,
        "documented totality: the HOST split accepts a lied-about W' and still lands on the \
         true master. If this ever fails the host gained a check the resident twin needs too."
    );
    assert_eq!(
        fw_r.value, true_w,
        "documented totality: the RESIDENT split accepts the same forgery. If this ever fails \
         the resident twin gained a check the host needs too — the exact one-sided-fix shape \
         this module exists to catch."
    );
    assert_eq!(fw_h.value, fw_r.value, "and the two must agree on the forgery, not just honestly");

    // (3) the transcripts must be in the same state, or the two families would
    // desynchronise downstream on identical inputs.
    let mut c_h = ft_h;
    let mut c_r = ft_r;
    assert_eq!(
        crate::goldilocks::challenge_goldilocks2(&mut c_h),
        crate::goldilocks::challenge_goldilocks2(&mut c_r),
        "SGD twins must leave the transcript in the same state"
    );
}

// ---------------------------------------------------------------------------
// PAIR 4 — the TRAIN WHOLE STEP. Step 3a's top-risk pair, HALF pinned, and the
// other half reported as structurally unavailable rather than left as a TODO.
//
//   host     : stark::model::backward_ext::verify_model_faithful_gqa_full_sgd_ext
//              PROD via examples/stark_train_model_bench.rs
//   resident : resident::model::train_sound::verify_train_step_sound
//              PROD via examples/resident_sound_train_bench.rs, tests/grad_cap.rs
//
// # Why there is no PIN 4a in the shape PIN 1a has
//
// Pairs 1-3 are pinned by SAME-INPUT equivalence: one honest proof, produced by
// one prover, handed to BOTH verifiers, which must land on the same claim. That
// is available there because the two families' proof structs are
// transcript-compatible and field-identical (`BatchClaimsProof::into_host` exists
// precisely because of it).
//
// It is NOT available here, at any price. The two verifiers consume DIFFERENT
// PROOF TYPES — `ModelFaithfulGqaFullSgdProofExt` (a streamed embed/layers/head
// triple over `Matrix<B>` witnesses with per-leg fused weight commitments) versus
// `TrainStepProof` (a resident capture-driven step with a forward join policy, a
// reveal-based forward chain and an exponent ledger) — produced by different
// witness pipelines over different weight representations. There is no proof one
// can hand to both, so a divergence-under-forgery gate of the PIN 1b/1e shape
// cannot be written.
//
// What IS available is a STATEMENT-level pin: each side accepts its own honest
// whole-step proof, and each rejects the same forgery SHAPE applied to its own.
// That is strictly weaker — it cannot catch the two families disagreeing about a
// specific proof, only about a kind of lie — and it is what step 3c should
// finish. This module gates the RESIDENT half of it now, off the `pub(crate)`
// builder step 3b extracted; the host half still needs its ~360-line inline
// `run_faithful_gqa_full_sgd` split into build/prove and assert halves, which is
// the extraction 3a asked for and 3b did not do.
//
// # And a finding that reframes the pair
//
// "Both production-reachable" turned out to understate the risk in one direction
// and overstate it in another. See STEP_3B's report: the two whole-step verifiers
// do NOT verify the same statement to the same strength, and the gap is not a
// drift between twins but a difference in what each protocol was built to check.
// A pin that asserted they agree would be asserting something false.
// ---------------------------------------------------------------------------

/// PIN 4a (resident half) — the whole-model resident SGD step accepts its honest
/// proof and REFUSES a tampered published post-update weight, driven through the
/// `pub(crate)` builder rather than through a 300-line inline fixture.
///
/// The point of putting it HERE rather than leaving it in
/// `resident::model::train_sound`'s own gates (where both arms already exist) is
/// that it proves the EXTRACTION is real: another module can now build a proven
/// whole-model SGD step and interrogate its verifier. That is the prerequisite
/// step 3a named, and it is now discharged on the resident side.
///
/// MUTATION EXECUTED: `Forge::wprime`'s delta set to `E::from(0)` (i.e. no
/// forgery at all) turns the rejection arm RED, confirming the arm is driven by
/// the tamper and not by a fixture artifact.
#[test]
fn train_whole_step_resident_accepts_honest_and_refuses_a_tampered_wprime() {
    use crate::resident::model::train_sound::tests as tr;

    let honest = tr::proven_train_step(2, 2, 1);
    assert_eq!(honest.n_layers(), 2, "the fixture must be a MULTI-layer step");
    assert_eq!(
        honest.n_layer_master_groups(),
        2,
        "…and every layer must carry its master claims, or this is not a whole-model step"
    );
    assert!(honest.verifies(), "the honest whole-model resident SGD step must verify");

    // THE DIFFERENTIAL, which is what makes the rejection arm mean anything: the
    // SAME forging harness at δ = 0 must VERIFY. Without it a rejection could be
    // an artifact of the harness rather than of the tamper.
    let d0 = tr::proven_train_step_tampered_wprime(0).expect("δ = 0 ships");
    assert!(d0.verifies(), "differential: the same forging harness at δ = 0 must verify");

    // …and at δ = 5 it must not. `None` = the lying prover refused its own
    // forgery before shipping (the DEBUG profile's dataflow assert), which is a
    // stronger outcome than a verifier rejection, not a skip of one.
    if let Some(tampered) = tr::proven_train_step_tampered_wprime(5) {
        assert!(
            !tampered.verifies(),
            "a published post-update Wq the step did not produce must be refused"
        );
    }
}
