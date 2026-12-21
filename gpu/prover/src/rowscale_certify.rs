//! **The `sum_sq` reduction — the certificate the INFERENCE RMSNorm row scale
//! has never had.**
//!
//! `archive:verifier-boundary` finding #4 and `archive:soundness` (2026-08-04) §1–§4. The
//! three inference row-scale vectors (`attn_r`, `mlp_rf`, `final_rf`) are
//! FS-bound, arity-checked and — since 2026-08-04 — screened for positivity and
//! dyadicity. Nothing anywhere establishes
//!
//! ```text
//!   r_i = 1 / sqrt( mean_c x[i][c]^2 + eps )
//! ```
//!
//! because the inference forward carries no `sum_sq` reduction for
//! [`crate::reduce::check_rsqrt_approx`] to check against, so the proven
//! statement is *"the forward of this model on this input WITH THESE ROW
//! SCALES"*. This module is that missing reduction, extracted as a standalone
//! argument so it can be attached to a row-scale site without rewriting the
//! site's own claim plumbing.
//!
//! # What it is, op for op
//!
//! Exactly clause (a) of `resident::reduce::drmsnorm_reduce_with_dot` — which the
//! TRAINING path already runs at every RMSNorm — lifted out of the VJP it is
//! currently welded to:
//!
//! 1. `sum_sq = p.rowdot(x, x, rows, cols)` — a device fold. `rows` field
//!    elements leave the device; `x` itself does not.
//! 2. absorb `sum_sq` (tagged, length-framed) BEFORE the challenge that binds it.
//! 3. per row, host math at `O(rows)`: `s = sum_sq[r]/N + eps`, then
//!    [`crate::reduce::check_rsqrt_approx`] against the row scale's own integer
//!    magnitude. Challenge-free and total.
//! 4. bind `sum_sq` to `x`: a degree-3 sum-check
//!    `Σ_r eq(τ_a, r)·sum_sq_r = Σ_i eq(τ_a)_row · x_i · x_i` at a FRESH `τ_a`.
//!    Schwartz–Zippel at a fresh point pins the WHOLE revealed vector, not one
//!    combination of it.
//!
//! # The one deviation from `archive:soundness` §2, and why it is a strengthening
//!
//! §2's op list has the prover REVEAL `r_magnitude` alongside `sum_sq`, because
//! that is what the training proof does (`DrmsNormMatrixProofExt::r_magnitude`).
//! Here it is **DERIVED from the row scale the reduction is already about**:
//! `r_i` is a public positive dyadic, so its integer magnitude at `r_frac` is
//! `wide::decompose_exact_dyadic(r_i, r_frac, LEAF_MAG_MAX)`. Three consequences,
//! all in the right direction:
//!
//! * the reveal shrinks to `sum_sq` alone (8 B/row, i.e. the +256 B/site
//!   §3 costs — the `r_magnitude` half was double-counted there);
//! * there is no way for the certificate to be discharged against a DIFFERENT
//!   `r` than the one the rowscale sum-check rebuilds its operand from, which is
//!   a joint-consistency hole the training shape has to close by other means;
//! * `r_frac` stops being a declaration: the caller is expected to pass
//!   `scale::leaf_frac(rf)`, which is a function of the public vector.
//!
//! # What it does NOT buy — stated, because the parameters it takes are the
//! # subject of finding #7
//!
//! [`crate::stark::norm::RmsNormParams`]'s `accuracy_bits` and `eps_magnitude`
//! are public parameters, and `in_frac` is the exponent of the buffer being
//! normalized. Attaching this certificate makes the accuracy clause LOAD-BEARING
//! where today it is merely absorbed, which raises the priority of finding #7
//! rather than lowering it — `check_geometry_bound_to`'s own note that clause (4)
//! is one-sided at `accuracy_bits = 0` applies here verbatim. The certificate
//! pins `r` to an accuracy BAND, not to a unique value; that is the same residual
//! the training path already carries, and it is very much smaller than "any
//! positive dyadic".
//!
//! It also does not, on its own, say that `x` is the buffer the site normalized.
//! Like every reduction in `resident::reduce` it MOVES a claim: the caller must
//! discharge the returned `x` claim through the rest of the chain — in practice
//! by batching it with the claim the site's own `rowscale_reduce` emits
//! (`resident::reduce::batch_claims`, one extra claim on the same buffer).
//!
//! # Status: BUILT AND GATED, NOT WIRED — and the price is 1.35x BETTER than priced
//!
//! MEASURED by [`tests::the_certificate_costs_what_soundness_md_priced_it_at`] at
//! the headline shape (`(n_row_vars, n_col_vars) = (5, 11)` = seq 32 x d_model
//! 2048 — every one of the 33 sites is over `d_model`, the MLP's included,
//! because RMSNorm normalizes the residual stream and not `d_ff`), 22-core
//! laptop, mean of 20 after warmup:
//!
//! | | measured | `archive:soundness` §3's estimate |
//! |---|---|---|
//! | `rowscale_reduce` today | 0.343 ms | 0.24 ms |
//! | certificate, steps 1–4 | **6.60 ms** | — |
//! | step 5 (the extra claim in `batch_claims`) | **6.48 ms** | — |
//! | **per-site total** | **13.08 ms** | 17.71 ms |
//! | ratio to the site's current cost | **38.1x** | 73x |
//! | 33 sites | **+0.432 s prove** | +0.58 s |
//! | reveal | **+256 B/site = +8.25 KiB/step** | +256 B/site = +8.25 KiB/step |
//!
//! §3 was an op-list ESTIMATE and this is the argument as written; the reveal
//! figure lands exactly and the time is about 1.35x cheaper. Against the box's
//! `PROVE 6.69 s` for the real L=16 checkpoint that is roughly **+6.5%
//! prove-only** rather than +9% — still an order, not a headline, because it is
//! laptop-vs-box. Note that step 5 is HALF the cost and is not the certificate's
//! at all: it is what the site pays to carry one extra claim on a buffer it is
//! already batching.
//!
//! # What actually blocks the wiring, and it is not the milliseconds
//!
//! **The honest row scale becomes a PRECONDITION of every inference proof**, and
//! most of the inference fixture estate runs `r = 1` — RMSNorm as the IDENTITY,
//! which is what `scale::rmsnorm_row_scales` returns at `target_bits = 0` and
//! what `resident::model::sound::tests::sound_fx_inputs` (the shared fixture behind
//! the boundary gates, the `proof_wire` serialization gates and the
//! out-of-process gates) uses. Those runs are not "honest runs with a cheap row
//! scale": under this certificate their row scale is WRONG, and they are refused.
//! [`tests::the_identity_row_scale_most_inference_fixtures_use_is_refused`]
//! asserts that rather than leaving it to be discovered.
//!
//! So wiring is a fixture migration first and a protocol change second. The
//! remaining work, in order:
//!
//! 1. `SoundHeadProof` gains the certificate, `prove/verify_resident_head_sound`
//!    gain the `RmsNormParams`, and the emitted claim batches with the one
//!    `rowscale_reduce` already returns (4 call sites).
//! 2. `in_frac` must be DERIVED, not declared, or the T1 attack reappears at this
//!    site: over-declaring it raises `ms_frac` and certifies `r` against a mean
//!    square `2^(2Δ)` too small. The derivation exists — `x_final` IS the last
//!    layer's `x3`, so it is that reveal's realized frac, which is exactly the
//!    `head.rms_in` EQUALITY row the TRAINING validator already runs
//!    (`resident/model/sound.rs`). `validate_exponents_declared` would have to
//!    return it instead of dropping it at the last iteration.
//! 3. `r_frac` needs no statement field (`scale::leaf_frac(rf)`), `eps_magnitude`
//!    is 0 by the derivation's own definition, and `accuracy_bits` wants to be a
//!    protocol constant rather than a declared one — see finding #7.
//! 4. `proof_wire` gains the certificate's three fields.
//! 5. The same five steps at the 2L attention/MLP sites, where the input
//!    exponents are already validated by EQUALITY rows.

use crate::goldilocks::{challenge_goldilocks2, Goldilocks};
use crate::gpu_pipeline::{DeviceResident, GpuPipeline};
use crate::matmul::EvalClaim;
use crate::resident::reduce::{eq_at, eq_weights_ext, lift};
use crate::stark::norm::RmsNormParams;
use crate::sumcheck_ext::{verify3_ext, Sumcheck3ExtProof};
use crate::transcript::Transcript;

// `BREAK3_RIDERS.md` rider 1's VERIFIER half moved to `zkml-reduction` so the
// three production verifiers can name it — the same cut
// `COMMITTED_CAST_BUILD.md` §11.1 made for Design L. Re-exported verbatim, so
// every call site keeps its spelling and no transcript byte moves.
pub use zkml_reduction::rowscale_certify::{
    absorb_sum_sq, row_selector_eval, rowscale_cert_version, site_params,
    verify_rowscale_certificate, RowScaleCertProof, CERT_ACCURACY_BITS, CERT_EPS_MAGNITUDE,
    SUMSQ_TAG,
};
#[cfg(any(test, feature = "test-support"))]
pub use zkml_reduction::rowscale_certify::RowScaleCertOverride;

type B = Goldilocks;
type E = crate::goldilocks::Ext;

/// **Prove that a site's public row scale is the reciprocal square root of the
/// buffer it normalizes.**
///
/// `x` is the RESIDENT buffer the site normalizes (`rows × cols`, row-major,
/// `rows = 2^n_row_vars`, `cols = 2^rms.n_col`). `rms` carries the site's public
/// geometry; `rms.r_frac` must be the row scale's own leaf exponent
/// (`scale::leaf_frac`), because the verifier reads the row magnitudes off the
/// public vector at that exponent.
///
/// Returns the induced `x` claim — which the caller MUST discharge — and the
/// certificate.
pub fn prove_rowscale_certificate(
    p: &mut GpuPipeline,
    x: &DeviceResident<B>,
    rms: &RmsNormParams,
    n_row_vars: usize,
    t: &mut Transcript,
) -> (EvalClaim<E>, RowScaleCertProof) {
    let (rows, cols) = (1usize << n_row_vars, 1usize << rms.n_col);
    assert_eq!(x.len(), rows * cols, "rowscale certificate shape");

    // (1) the device fold. Only the per-row scalars cross D->H. This is the ONLY
    // correct source for `sum_sq` — see [`prove_rowscale_certificate_with_sum_sq`].
    let sum_sq = p.rowdot(x, x, rows, cols);
    prove_rowscale_certificate_with_sum_sq(p, x, rms, n_row_vars, sum_sq, t)
}

/// [`prove_rowscale_certificate`] with the per-row `sum_sq` supplied by the
/// caller.
///
/// **PRIVATE ON PURPOSE**, exactly as `resident::reduce::drmsnorm_reduce_with_dot`
/// is, and for the same reason: two callers want it and neither should be able to
/// reach it from outside this module — the public wrapper above (which computes
/// `sum_sq` with `p.rowdot`, the only correct source), and the tamper gate, which
/// plays a LYING PROVER that reveals the mean square a forged row scale needs and
/// then runs an honest sum-check over the real `x`.
///
/// That attack is the ONLY way to test the (a) RLC, and a post-hoc edit of
/// [`RowScaleCertProof::sum_sq`] cannot simulate it: `sum_sq` is absorbed BEFORE
/// `τ_a` is squeezed, so bumping it merely re-randomizes every later challenge
/// and the proof dies at the round-0 target with nothing isolated. Feeding the
/// lie in HERE keeps the rsqrt certificate discharging honestly against it — the
/// gate asserts exactly that, clause by clause — and leaves the RLC as the one
/// check that can reject.
///
/// Exposing it publicly would let a production caller hand in a `sum_sq` from
/// some other buffer and get a proof that only the RLC rejects; a caller that
/// already holds the row sums should pay the second fold rather than take that
/// footgun.
fn prove_rowscale_certificate_with_sum_sq(
    p: &mut GpuPipeline,
    x: &DeviceResident<B>,
    rms: &RmsNormParams,
    n_row_vars: usize,
    sum_sq: Vec<B>,
    t: &mut Transcript,
) -> (EvalClaim<E>, RowScaleCertProof) {
    let (rows, cols) = (1usize << n_row_vars, 1usize << rms.n_col);
    assert_eq!(x.len(), rows * cols, "rowscale certificate shape");
    assert_eq!(sum_sq.len(), rows, "one sum of squares per row");
    let _g = crate::profile::scope("rowscale.certify");

    // (2) the reveal enters the transcript before the challenge that binds it.
    absorb_sum_sq(t, &sum_sq);

    // (4) bind `sum_sq` to `x` by an RLC over rows at a FRESH point.
    let tau_a: Vec<E> = (0..n_row_vars).map(|_| challenge_goldilocks2(t)).collect();
    let eq_tau_a = eq_weights_ext(&tau_a);
    // The public row selector, as a resident ext operand. This is the tensor
    // product `eq(τ_a) ⊗ 1`, and it is formed on the host and uploaded for the
    // reason `resident::reduce::tensor_ext_operand` states: `GpuPipeline` has no
    // kernel that expands `rows + cols` scalars into the product on-device.
    let a_host: Vec<E> = (0..rows * cols).map(|i| eq_tau_a[i / cols]).collect();
    let a_dev = p.upload_ext(&a_host);
    let xe = p.lift_ext_resident(x);
    let rs = p.sumcheck3_resident(&a_dev, &xe, &xe, t);
    // COMPLETENESS, in debug only: the sum-check must discharge the RLC of `x`'s
    // TRUE row sums of squares.
    //
    // It is stated against a re-fold and NOT against the `sum_sq` argument, and
    // the difference is not pedantry — it was a REAL debug-only failure. Comparing
    // to the argument makes the assertion "the prover told the truth", which is
    // exactly what the lying-prover gate is built to violate: the whole suite was
    // green in release and this one test panicked in debug. The property that
    // actually belongs here is about the sum-check, and it holds for the honest
    // and the lying caller alike.
    #[cfg(debug_assertions)]
    {
        let truth = p.rowdot(x, x, rows, cols);
        debug_assert_eq!(
            rs.claimed_sum,
            (0..rows).map(|r| eq_tau_a[r] * lift(truth[r])).sum::<E>(),
            "the (a) sum-check must discharge the RLC of x's TRUE row sums of squares"
        );
    }

    (
        EvalClaim { point: rs.point.clone(), value: rs.g_final },
        RowScaleCertProof { sum_sq, sumsq3: rs.proof, x_final: rs.g_final },
    )
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::scale::Frac;
    use crate::sumcheck_ext::{eval_base_at_ext, eval_ext_mle};
    use ark_ff::Zero;

    /// A row-scale site with a REAL derived row scale.
    ///
    /// Every entry of `x` has an EVEN integer magnitude at `in_frac`, so every
    /// `sum_sq[r]` is divisible by 4. That is not cosmetic: it is what lets
    /// [`a_forged_row_scale_with_an_invented_sum_sq_dies_at_the_rlc`] halve the
    /// mean square EXACTLY, and so exhibit a forgery that passes the whole rsqrt
    /// certificate and can only be caught by the binding sum-check.
    struct Site {
        n_row_vars: usize,
        rms: RmsNormParams,
        x: Vec<B>,
        rf: Vec<B>,
    }

    fn site() -> Site {
        let (n_row_vars, n_col) = (2usize, 3usize);
        let (rows, cols) = (1usize << n_row_vars, 1usize << n_col);
        let in_frac = 6u32;
        // Even magnitudes, and a genuine spread of row norms (a fixture whose
        // rows all have the same RMS would let a single wrong `k` pass).
        let x: Vec<B> = (0..rows * cols)
            .map(|i| {
                let m = 2 * (((i * 7 + 3) % 13) as u64 + 1) * (1 + (i / cols) as u64);
                crate::wide::fixed_point_to_field::<B>(false, m, in_frac)
            })
            .collect();
        let (rf, k) = crate::scale::rmsnorm_row_scales(&x, Frac(in_frac), rows, cols, 20);
        Site {
            n_row_vars,
            rms: RmsNormParams {
                n_col,
                in_frac,
                r_frac: k.get(),
                // eps = 0: `scale::rmsnorm_row_scales` — the derivation the
                // inference forward actually uses — is a plain `1/rms` with no
                // epsilon, so a nonzero one here would certify against a quantity
                // the prover did not compute.
                eps_magnitude: 0,
                accuracy_bits: 12,
            },
            x,
            rf,
        }
    }

    impl Site {
        fn prove(&self, sum_sq_lie: Option<Vec<B>>) -> (EvalClaim<E>, RowScaleCertProof, Vec<E>) {
            let mut p = GpuPipeline::new();
            let dev = p.upload_base(&self.x);
            let mut t = Transcript::new(b"rowscale-certify-gate");
            let (claim, proof) = match sum_sq_lie {
                None => prove_rowscale_certificate(&mut p, &dev, &self.rms, self.n_row_vars, &mut t),
                Some(l) => prove_rowscale_certificate_with_sum_sq(
                    &mut p, &dev, &self.rms, self.n_row_vars, l, &mut t,
                ),
            };
            (claim, proof, Vec::new())
        }
        fn verify(&self, rf: &[B], proof: &RowScaleCertProof) -> Option<EvalClaim<E>> {
            let mut t = Transcript::new(b"rowscale-certify-gate");
            verify_rowscale_certificate(&self.rms, rf, self.n_row_vars, &mut t, proof)
        }
    }

    /// **§5.6 ROW 4 — the doc said "never a panic" and the first line was a
    /// shift.** `verify_rowscale_certificate`'s header claims totality verbatim;
    /// until this gate it ran `1usize << rms.n_col` (debug panic at 64) and
    /// `pow2(-(rms.n_col as i32))` (**RELEASE** panic at 1024) before anything
    /// constrained `n_col`, and its three callers all happened to build `rms`
    /// with `site_params(n_model_vars, …)`.
    ///
    /// The proof here is the HONEST one; only the wire statement is hostile. Not
    /// `#[cfg(debug_assertions)]`, deliberately: the release arm is the one that
    /// panicked at 1024, so a debug-only gate would have missed exactly the
    /// worse half.
    #[test]
    fn the_rowscale_certificate_refuses_a_hostile_n_col_instead_of_panicking() {
        let s = site();
        let (_, proof, _) = s.prove(None);
        assert!(s.verify(&s.rf, &proof).is_some(), "liveness: the honest site verifies");
        for (n_col, what) in
            [(64usize, "the shift width"), (1024, "pow2's half-range"), (usize::MAX, "the type's edge")]
        {
            let hostile = Site { rms: RmsNormParams { n_col, ..s.rms }, ..site() };
            assert!(
                hostile.verify(&s.rf, &proof).is_none(),
                "n_col at {what} must be a REFUSAL, in BOTH profiles"
            );
        }
        // `r_frac` reaches `decompose_exact_dyadic`'s own `pow2` the same way.
        for r_frac in [1024u32, u32::MAX] {
            let hostile = Site { rms: RmsNormParams { r_frac, ..s.rms }, ..site() };
            assert!(hostile.verify(&s.rf, &proof).is_none(), "r_frac = {r_frac} must be a REFUSAL");
        }
    }

    /// The `O(rows)` row-selector evaluation must equal the `O(2^n)` one the
    /// training twin uses. A convention slip here (column vars in the HIGH
    /// positions instead of the low) would make the verifier check a different
    /// polynomial than the prover summed, and the honest proof would simply
    /// fail — a liveness bug that looks like a soundness one.
    #[test]
    fn the_row_selector_evaluates_the_same_as_the_materialized_operand() {
        let (n_row_vars, n_col_vars) = (3usize, 4usize);
        let (rows, cols) = (1usize << n_row_vars, 1usize << n_col_vars);
        let mk = |seed: u64| crate::test_ext::ext(B::from(seed * 7 + 1), B::from(seed * 13 + 5));
        let tau: Vec<E> = (0..n_row_vars).map(|i| mk(i as u64 + 1)).collect();
        let pt: Vec<E> = (0..n_row_vars + n_col_vars).map(|i| mk(i as u64 + 100)).collect();
        let eq_tau = eq_weights_ext(&tau);
        let materialized: Vec<E> = (0..rows * cols).map(|i| eq_tau[i / cols]).collect();
        assert_eq!(
            row_selector_eval(&tau, &pt, n_col_vars),
            eval_ext_mle(&materialized, &pt),
            "the O(rows) row-selector evaluation disagrees with the materialized \
             operand: the row/column variable split is wrong"
        );
    }

    /// CONTROL, and the completeness of the emitted claim. The certificate must
    /// accept the honest row scale, and the `x` claim it hands the caller must be
    /// the TRUE evaluation of `x` — a reduction that emits a claim the caller
    /// then cannot discharge is worse than no reduction.
    #[test]
    fn an_honest_row_scale_certifies_and_the_emitted_claim_is_true() {
        let s = site();
        let (claim, proof, _) = s.prove(None);
        let got = s.verify(&s.rf, &proof).expect("the honest row scale must certify");
        assert_eq!(got.point, claim.point, "prover and verifier must land on one point");
        assert_eq!(got.value, claim.value);
        assert_eq!(
            eval_base_at_ext(&s.x, &got.point),
            got.value,
            "the emitted x claim must be x's true MLE at the point, or the caller \
             cannot discharge it against the chain"
        );
        // The reveal is what archive:soundness §3 costs it at: 8 B per row, and
        // nothing else leaves the device.
        assert_eq!(proof.sum_sq.len(), 1usize << s.n_row_vars);
    }

    /// **THE BINDING — the thing the head cannot do today.**
    ///
    /// A row scale that is a perfectly admissible positive dyadic but is NOT the
    /// reciprocal square root. `resident::attn::sound::row_scales_are_positive_dyadics`
    /// — the ONLY screen any inference row-scale site has — accepts it, which is
    /// asserted here so the gate is about the certificate and not about the
    /// screen. The certificate refuses it.
    ///
    /// This is `archive:verifier-boundary` finding #4's remaining half, exhibited.
    ///
    /// # …and the residual, MEASURED rather than asserted away
    ///
    /// The first draft of this gate expected `r_mag ± 2` to be refused. It is
    /// NOT, and that is correct: the certificate pins `r` to an accuracy BAND of
    /// `accuracy_bits` relative bits, not to a unique value, exactly as the module
    /// docs and `archive:soundness` §2 say. At this fixture `r_mag >= 2^19`, so `±2` is
    /// a relative move of about `2^-18` — three binades inside a `2^-12` band.
    /// Pretending otherwise would have been a gate that passed for the wrong
    /// reason. So the band's EDGE is what is asserted: accepted well inside it,
    /// refused well outside, which is the property that makes `accuracy_bits`
    /// load-bearing (finding #7).
    #[test]
    fn an_admissible_row_scale_that_is_not_the_rsqrt_is_refused() {
        let s = site();
        let (_, proof, _) = s.prove(None);
        assert!(s.verify(&s.rf, &proof).is_some(), "control");

        let m0 = {
            let (_, m) = crate::wide::decompose_exact_dyadic::<B>(
                s.rf[0], s.rms.r_frac, crate::scale::LEAF_MAG_MAX,
            )
            .expect("the honest row scale is a bounded dyadic");
            m
        };
        let with_row0 = |m: u64| {
            let mut rf = s.rf.clone();
            rf[0] = crate::wide::fixed_point_to_field::<B>(false, m, s.rms.r_frac);
            rf
        };
        let acc = s.rms.accuracy_bits;

        // GROSS forgeries — the ones a prover would actually want, since a move
        // inside the band changes no answer materially.
        for (tag, m) in [("x3", m0 * 3), ("x2", m0 * 2), ("half", m0 / 2), ("one", 1)] {
            let rf = with_row0(m);
            assert_ne!(rf[0], s.rf[0], "{tag}: the forgery must move the row scale");
            // TODAY'S ONLY SCREEN ACCEPTS IT. Both vectors are positive exact
            // dyadics at a common leaf, which is the entire content of the check
            // every inference row-scale site runs.
            assert!(
                crate::resident::attn::sound::row_scales_are_positive_dyadics(&rf),
                "{tag}: the forged row scale must still pass the positivity/dyadic \
                 screen, or this gate measures the screen instead of the certificate"
            );
            assert!(
                s.verify(&rf, &proof).is_none(),
                "{tag}: a row scale that is not 1/sqrt(mean x^2) was CERTIFIED"
            );
        }

        // THE BAND'S EDGE. `check_rsqrt_approx` bounds `|r^2*s - 1|` by
        // `2^-accuracy_bits`, and `r^2` moves at twice `r`'s relative rate, so the
        // transition sits near a relative perturbation of `2^-(acc+1)`. Assert a
        // binade either side of it rather than the exact crossing, so the gate
        // does not become a rounding oracle.
        let inside = m0 + (m0 >> (acc + 4));
        let outside = m0 + (m0 >> (acc - 2));
        assert!(inside > m0 && outside > inside, "the fixture's r_mag must resolve both probes");
        assert!(
            s.verify(&with_row0(inside), &proof).is_some(),
            "a row scale {} relative bits from the truth was REFUSED; the band is \
             tighter than `accuracy_bits` claims and an honest prover's rounding \
             would be rejected",
            acc + 4
        );
        assert!(
            s.verify(&with_row0(outside), &proof).is_none(),
            "a row scale {} relative bits from the truth was ACCEPTED; the band is \
             wider than `accuracy_bits` claims, i.e. the accuracy parameter is not \
             load-bearing",
            acc - 2
        );
    }

    /// **CLAUSE (2) OF THE FOUR, REACHED AND KILLED DIRECTLY.**
    ///
    /// `verify_rowscale_certificate`'s `if sign || r_mag == 0` had no killer
    /// anywhere in the tree, unit or model: nothing HANDS the function a
    /// negative or zero `r`, because `resident::attn::sound::row_scales_are_positive_dyadics`
    /// screens the vector at every site first. A clause with no killer is a
    /// clause nobody knows is load-bearing, and the module doc's own claim —
    /// "the same refusal, arrived at INDEPENDENTLY, so this certificate does not
    /// depend on that screen having run" — is exactly the claim that needs one.
    ///
    /// The negation is the real killer, and it is a killer because clause (3)
    /// cannot see it: `check_rsqrt_at` is handed `r_mag`, the MAGNITUDE, so a
    /// negated row scale passes the rsqrt band unchanged and clause (2) is the
    /// only thing between it and an accept. MEASURED by deleting the clause: the
    /// negated arm ACCEPTS without it (the zero arm does not — `r_mag = 0` fails
    /// clause (3)'s band as well, so it is refused twice and is kept here as the
    /// second half of the stated predicate rather than as a second killer).
    ///
    /// Why it matters that this is a REFUSAL and not an `assert!`: `r` is a
    /// public statement input on a path an auditor runs, this function is
    /// documented "every malformed or hostile input is a `None`, never a panic",
    /// and the independence claim above is only true if the clause survives a
    /// caller that skipped the screen.
    #[test]
    fn a_negative_or_zero_row_scale_is_refused_by_the_certificate_itself() {
        let s = site();
        let (_, proof, _) = s.prove(None);
        assert!(s.verify(&s.rf, &proof).is_some(), "CONTROL: the honest certificate verifies");

        let mut neg = s.rf.clone();
        neg[0] = -neg[0];
        assert_ne!(neg[0], s.rf[0], "the fixture's row scale must be nonzero to negate");
        assert!(
            !crate::resident::attn::sound::row_scales_are_positive_dyadics(&neg),
            "the site screen would also refuse this — which is the point: the \
             certificate must refuse it WITHOUT the screen having run"
        );
        assert!(
            s.verify(&neg, &proof).is_none(),
            "a NEGATIVE row scale was CERTIFIED: clause (3) only ever sees |r|, so \
             deleting clause (2) accepts the sign flip"
        );

        let mut zero = s.rf.clone();
        zero[0] = B::from(0u64);
        assert!(
            s.verify(&zero, &proof).is_none(),
            "a ZERO row scale was CERTIFIED — r = 0 deletes the normalization"
        );
    }

    /// **THE FIXTURE ESTATE'S ROW SCALE IS NOT AN HONEST ONE.**
    ///
    /// `r = 1` — `scale::rmsnorm_row_scales` at `target_bits = 0`, i.e. RMSNorm as
    /// the IDENTITY — is what most of the inference suite runs, including the
    /// shared `resident::model::sound::tests::sound_fx_inputs`. Under this
    /// certificate those runs are not "honest runs with a cheap row scale"; they
    /// are runs whose row scale is wrong, and they are refused.
    ///
    /// That is the real cost of wiring, and it is recorded as an assertion rather
    /// than a warning because it is the single fact that decides how large the
    /// wiring change is. See the module docs.
    #[test]
    fn the_identity_row_scale_most_inference_fixtures_use_is_refused() {
        let s = site();
        let (_, proof, _) = s.prove(None);
        let ones = vec![B::from(1u64); 1usize << s.n_row_vars];
        assert!(
            crate::resident::attn::sound::row_scales_are_positive_dyadics(&ones),
            "r = 1 passes every screen the inference path has today"
        );
        assert!(
            s.verify(&ones, &proof).is_none(),
            "the identity row scale certified against a buffer whose rows are not \
             unit-RMS. Every `r = 1` fixture in the tree becomes a REFUSED run the \
             day this certificate is wired, which is the wiring's true cost."
        );
    }

    /// **THE LIVENESS WALL: does the PRODUCTION row-scale grid clear the rsqrt
    /// accuracy floor?**
    ///
    /// The certificate's strength is `accuracy_bits`, floored at
    /// [`crate::reduce::MIN_RSQRT_ACCURACY_BITS`] = 8 inside the primitive (a
    /// floor, not a caller's choice — under-declaring is the attack). The
    /// accuracy an HONEST prover can reach is set by `r`'s own grid: production
    /// inference derives `r` at [`crate::scale::ROW_SCALE_TARGET_BITS`] = 6
    /// significant bits, which bounds `|r²s − 1|` at roughly `2^(1−6)`.
    ///
    /// If that is right, then wiring the certificate at the production grid is
    /// not merely a fixture migration — the SHIPPING derivation fails its own
    /// certificate, and `ROW_SCALE_TARGET_BITS` has to rise. This prints the
    /// largest `accuracy_bits` each grid actually sustains rather than leaving
    /// the arithmetic to a comment.
    #[test]
    #[ignore = "design probe; prints a table"]
    fn what_accuracy_band_each_row_scale_grid_sustains() {
        let (n_row_vars, n_col) = (5usize, 11usize);
        let (rows, cols) = (1usize << n_row_vars, 1usize << n_col);
        let in_frac = 6u32;
        // A spread of row norms, as `site()` has: a fixture whose rows share one
        // RMS would flatter the coarse grids.
        let x: Vec<B> = (0..rows * cols)
            .map(|i| {
                let m = 2 * (((i * 7 + 3) % 13) as u64 + 1) * (1 + (i / cols) as u64);
                crate::wide::fixed_point_to_field::<B>(false, m, in_frac)
            })
            .collect();
        eprintln!("[ROWSCALE-BAND] target_bits -> r_frac k, max accuracy_bits sustained");
        for target_bits in [4u32, 6, 8, 10, 12, 16, 20, 24] {
            let (rf, k) = crate::scale::rmsnorm_row_scales(&x, Frac(in_frac), rows, cols, target_bits);
            let mut best = None;
            for acc in (0u32..=32).rev() {
                let rms = RmsNormParams {
                    n_col,
                    in_frac,
                    r_frac: k.get(),
                    eps_magnitude: 0,
                    accuracy_bits: acc,
                };
                let ms_frac = rms.ms_frac();
                let inv_n = crate::wide::pow2::<B>(-(n_col as i32));
                let ok = (0..rows).all(|r| {
                    let ss: B = x[r * cols..(r + 1) * cols].iter().map(|&v| v * v).sum();
                    let (sign, r_mag) = match crate::wide::decompose_exact_dyadic::<B>(
                        rf[r],
                        rms.r_frac,
                        crate::scale::LEAF_MAG_MAX,
                    ) {
                        Some(v) => v,
                        None => return false,
                    };
                    !sign && r_mag != 0 && rms.check_rsqrt_at::<B>(ss * inv_n, r_mag, ms_frac)
                });
                if ok {
                    best = Some(acc);
                    break;
                }
            }
            eprintln!(
                "[ROWSCALE-BAND] target_bits={target_bits:2}  k={:2}  max accuracy_bits={:?}  \
                 clears MIN={}: {}",
                k.get(),
                best,
                crate::reduce::MIN_RSQRT_ACCURACY_BITS,
                best.is_some_and(|b| b >= crate::reduce::MIN_RSQRT_ACCURACY_BITS),
            );
        }
    }

    /// **THE (a) RLC IS THE LOAD-BEARING CLAUSE, and this is the only attack that
    /// reaches it.**
    ///
    /// A prover that wants a forged `r` must supply the `sum_sq` that justifies
    /// it. Editing `proof.sum_sq` after the fact cannot test the RLC: `sum_sq` is
    /// absorbed BEFORE `τ_a` is squeezed, so the edit merely re-randomizes every
    /// later challenge and the proof dies at the sum-check's round-0 target with
    /// nothing having been isolated. The lie has to be fed to the PROVER, which is
    /// what `prove_rowscale_certificate_with_sum_sq` is for — the same reasoning,
    /// and the same private-on-purpose shape, as
    /// `resident::reduce::drmsnorm_reduce_with_dot`.
    ///
    /// The forgery here is EXACT, not approximate: `rf' = 2·rf` claims every row's
    /// RMS is half its true value, and `sum_sq' = sum_sq/4` is the mean square
    /// that makes that claim self-consistent. The division is exact because the
    /// fixture's magnitudes are even. So the whole rsqrt certificate — clauses
    /// (1)–(4) of `check_rsqrt_approx` — PASSES on the lie, which is asserted
    /// below, and only the binding sum-check can reject.
    ///
    /// # MUTATION: which arm covers which LINK
    ///
    /// The (a) RLC is not one check but a chain of two, and each is gated by a
    /// different arm of this module — the same (i)/(ii) split
    /// `resident::reduce::drmsnorm_reduce_with_dot` documents:
    ///
    /// ```text
    ///   M8  link (i), the ROUND-0 TARGET: verify with `claimed` taken from the
    ///       prover's own round-0 polynomial instead of from the revealed sum_sq
    ///                                                   KILLED — by THIS test, alone
    ///   M7  link (ii), the TERMINAL: the
    ///       `expected == a(pt)*x_final^2` comparison deleted
    ///                                                   KILLED — by the tamper
    ///                                                   sweep's `x_final` arm, alone
    ///   M6  the per-row rsqrt certificate deleted        KILLED — by the two
    ///                                                   row-scale arms
    /// ```
    ///
    /// So this test is NOT redundant with the tamper sweep, and the tamper sweep
    /// is not redundant with it: neither mutant is caught by both.
    #[test]
    fn a_forged_row_scale_with_an_invented_sum_sq_dies_at_the_rlc() {
        let s = site();
        let rows = 1usize << s.n_row_vars;

        // The honest run, to get the true sum_sq.
        let (_, honest, _) = s.prove(None);
        assert!(s.verify(&s.rf, &honest).is_some(), "control");

        // The forgery: every row scale doubled, every mean square quartered.
        let quarter = crate::wide::pow2::<B>(-2);
        let lie: Vec<B> = honest.sum_sq.iter().map(|&v| v * quarter).collect();
        let rf2: Vec<B> = s
            .rf
            .iter()
            .map(|&v| {
                let (_, m) = crate::wide::decompose_exact_dyadic::<B>(
                    v, s.rms.r_frac, crate::scale::LEAF_MAG_MAX,
                )
                .expect("dyadic");
                crate::wide::fixed_point_to_field::<B>(false, 2 * m, s.rms.r_frac)
            })
            .collect();

        // THE RSQRT CERTIFICATE ACCEPTS THE LIE. Asserted so the rejection below
        // is attributable to the RLC and to nothing else.
        let inv_n = crate::wide::pow2::<B>(-(s.rms.n_col as i32));
        for r in 0..rows {
            let (_, m) = crate::wide::decompose_exact_dyadic::<B>(
                rf2[r], s.rms.r_frac, crate::scale::LEAF_MAG_MAX,
            )
            .expect("the forged scale is still a bounded dyadic");
            assert!(
                s.rms.check_rsqrt_at::<B>(lie[r] * inv_n, m, s.rms.ms_frac()),
                "row {r}: the forged (r, sum_sq) pair must satisfy the rsqrt \
                 certificate, or this gate is not testing the RLC"
            );
        }

        // …and the lying prover, which absorbs the lie and then runs an HONEST
        // sum-check over the real `x`, is refused. Only the (a) RLC can do this.
        let (_, forged, _) = s.prove(Some(lie.clone()));
        assert_eq!(forged.sum_sq, lie, "the lying prover must actually ship the lie");
        assert!(
            s.verify(&rf2, &forged).is_none(),
            "a forged row scale, backed by an invented sum_sq that satisfies the \
             rsqrt certificate exactly, was ACCEPTED. The (a) RLC is the only thing \
             standing between this argument and a prover who invents the mean square."
        );
    }

    /// Every tamper of the certificate itself is a `None`, never a panic. Includes
    /// the arities, which are what stop a truncating `zip`.
    #[test]
    fn every_tamper_of_the_certificate_is_refused_and_never_panics() {
        let s = site();
        let rows = 1usize << s.n_row_vars;
        let (_, honest, _) = s.prove(None);
        assert!(s.verify(&s.rf, &honest).is_some(), "control");

        let mut bumped = honest.clone();
        bumped.sum_sq[0] += B::from(1u64);
        assert!(s.verify(&s.rf, &bumped).is_none(), "a bumped sum_sq must be refused");

        let mut short = honest.clone();
        short.sum_sq.pop();
        assert!(s.verify(&s.rf, &short).is_none(), "a short sum_sq must be refused");

        let mut long = honest.clone();
        long.sum_sq.push(B::zero());
        assert!(s.verify(&s.rf, &long).is_none(), "a long sum_sq must be refused");

        let mut bad_final = honest.clone();
        bad_final.x_final += E::from(1u64);
        assert!(s.verify(&s.rf, &bad_final).is_none(), "a bumped x claim must be refused");

        let mut truncated = honest.clone();
        truncated.sumsq3.round_polys.pop();
        assert!(s.verify(&s.rf, &truncated).is_none(), "a short sum-check must be refused");

        let mut zeroed = honest.clone();
        zeroed.sum_sq = vec![B::zero(); rows];
        assert!(s.verify(&s.rf, &zeroed).is_none(), "an all-zero sum_sq must be refused");

        // A short PUBLIC row scale, which is the caller's input rather than the
        // proof's — the arity guard that stops a truncating zip.
        let mut short_rf = s.rf.clone();
        short_rf.pop();
        assert!(s.verify(&short_rf, &honest).is_none(), "a short row scale must be refused");
    }

    /// **THE PRICE, reproduced.** `archive:soundness` (2026-08-04) §3 measured the
    /// certificate at 17.71 ms per site against `rowscale_reduce`'s 0.24 ms at the
    /// headline shape (`(n_row_vars, n_col_vars) = (5, 11)`, i.e. seq 32 x
    /// d_model 2048). That number was an ESTIMATE built from the op list; this
    /// runs the argument that was actually written.
    ///
    /// `#[ignore]`d because it is a measurement, not a property — and because at
    /// 2^16 elements a debug build is minutes rather than milliseconds. Run it as
    /// `cargo test --release -- --ignored the_certificate_costs`.
    #[test]
    #[ignore = "measurement; release only"]
    fn the_certificate_costs_what_soundness_md_priced_it_at() {
        // Shape and rep count are env-driven so ONE release build serves the
        // whole sequence sweep: `archive:soundness` §3 priced the certificate at
        // seq 32 only, and the product's reference shape is seq 4096
        // (`n_row_vars = 12`). The defaults ARE the headline shape, so an
        // unparameterized run reproduces §3 verbatim.
        let ev = |k: &str, d: usize| -> usize {
            std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
        };
        let (n_row_vars, n_col) = (ev("ZKML_CERT_ROW_VARS", 5), ev("ZKML_CERT_COL_VARS", 11));
        let (rows, cols) = (1usize << n_row_vars, 1usize << n_col);
        let in_frac = 6u32;
        let x: Vec<B> = (0..rows * cols)
            .map(|i| {
                crate::wide::fixed_point_to_field::<B>(false, 2 * ((i % 29) as u64 + 1), in_frac)
            })
            .collect();
        let (rf, k) = crate::scale::rmsnorm_row_scales(&x, Frac(in_frac), rows, cols, 20);
        let rms = RmsNormParams {
            n_col,
            in_frac,
            r_frac: k.get(),
            eps_magnitude: 0,
            accuracy_bits: 12,
        };

        let mut p = GpuPipeline::new();
        let dev = p.upload_base(&x);
        let claim_pt: Vec<E> = (0..n_row_vars + n_col)
            .map(|i| crate::test_ext::ext(B::from(i as u64 + 3), B::from(i as u64 + 11)))
            .collect();

        let iters = ev("ZKML_CERT_ITERS", 20);
        // Warmup, then the two timings, in the same process and on the same buffer.
        for _ in 0..3 {
            let mut t = Transcript::new(b"bench");
            let _ = prove_rowscale_certificate(&mut p, &dev, &rms, n_row_vars, &mut t);
        }
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            let mut t = Transcript::new(b"bench");
            let _ = prove_rowscale_certificate(&mut p, &dev, &rms, n_row_vars, &mut t);
        }
        let cert_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

        let n_claim = EvalClaim { point: claim_pt, value: E::zero() };
        for _ in 0..3 {
            let mut t = Transcript::new(b"bench");
            let _ = crate::resident::reduce::rowscale_reduce(
                &mut p, &dev, &rf, n_row_vars, n_col, &n_claim, &mut t,
            );
        }
        let t1 = std::time::Instant::now();
        for _ in 0..iters {
            let mut t = Transcript::new(b"bench");
            let _ = crate::resident::reduce::rowscale_reduce(
                &mut p, &dev, &rf, n_row_vars, n_col, &n_claim, &mut t,
            );
        }
        let base_ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;

        // STEP 5 of `archive:soundness` §2, which the certificate itself does NOT pay:
        // the emitted `x` claim has to be batched with the one `rowscale_reduce`
        // already emits. The site's marginal cost is the difference between a
        // one-claim and a two-claim `batch_claims` on the same buffer, and
        // omitting it would undercount the wiring.
        let n_vars = n_row_vars + n_col;
        let c = |seed: u64| EvalClaim {
            point: (0..n_vars)
                .map(|i| crate::test_ext::ext(B::from(i as u64 + seed), B::from(i as u64 + seed + 7)))
                .collect(),
            value: E::zero(),
        };
        let mut batch = |claims: &[EvalClaim<E>], p: &mut GpuPipeline| -> f64 {
            for _ in 0..3 {
                let mut t = Transcript::new(b"bench");
                let _ = crate::resident::reduce::batch_claims(p, &dev, n_vars, claims, &mut t);
            }
            let t = std::time::Instant::now();
            for _ in 0..iters {
                let mut tr = Transcript::new(b"bench");
                let _ = crate::resident::reduce::batch_claims(p, &dev, n_vars, claims, &mut tr);
            }
            t.elapsed().as_secs_f64() * 1000.0 / iters as f64
        };
        // A/B/A/B, minima. MEASURED artefact at (9,11): a single A-then-B pass
        // read `one` = 610 ms against `two` = 77 ms — an 8x INVERSION, i.e. a
        // negative marginal, produced by whatever the first large-buffer
        // `batch_claims` in the process pays (allocation + first touch of the
        // ext lift) and the three warmups did not absorb. Interleaving and
        // taking minima is the repo's standing answer to a leaf whose first rep
        // is not its steady state (`SERIAL_LOOP_IN_PARALLEL_CODE`).
        let one_a = batch(&[c(3)], &mut p);
        let two_a = batch(&[c(3), c(41)], &mut p);
        let one_b = batch(&[c(3)], &mut p);
        let two_b = batch(&[c(3), c(41)], &mut p);
        let (one, two) = (one_a.min(one_b), two_a.min(two_b));
        let batch_delta = two - one;
        let site_ms = cert_ms + batch_delta;

        eprintln!(
            "[ROWSCALE-CERT] shape=({n_row_vars},{n_col})  rowscale_reduce={base_ms:.3} ms\n\
             [ROWSCALE-CERT]   certificate (steps 1-4)     = {cert_ms:.3} ms\n\
             [ROWSCALE-CERT]   batch_claims 1 claim        = {one:.3} ms\n\
             [ROWSCALE-CERT]   batch_claims 2 claims       = {two:.3} ms\n\
             [ROWSCALE-CERT]   step 5 marginal             = {batch_delta:.3} ms\n\
             [ROWSCALE-CERT]   PER-SITE TOTAL              = {site_ms:.3} ms  \
             ({:.1}x rowscale_reduce)\n\
             [ROWSCALE-CERT]   33 sites                    = +{:.3} s prove\n\
             [ROWSCALE-CERT]   reveal                      = +{} B/site = +{:.2} KiB/step",
            site_ms / base_ms,
            33.0 * site_ms / 1000.0,
            rows * 8,
            33.0 * (rows * 8) as f64 / 1024.0,
        );
    }

    /// **§2.9 GATE 4, THE LIVENESS GATE** — the probe above, promoted to an
    /// assertion, in BOTH directions.
    ///
    /// `BREAK3_RIDERS.md` §2.4 records this as "the single most likely way to
    /// lose an afternoon on this rider", so it is a gate rather than a table:
    ///
    /// * **THE WALL** — the SHIPPING derivation
    ///   (`scale::rmsnorm_row_scales` at `scale::ROW_SCALE_TARGET_BITS = 6`,
    ///   which is what `derive_inference_row_scales` still calls) produces a row
    ///   scale that its own certificate REFUSES at the primitive's floor. The
    ///   day the certificate is wired, that derivation refuses honest runs.
    /// * **THE FIX** — `resident::model::faithful_inference::certified_row_scale_rule`,
    ///   backed by the training path's searching `rms_site_at`, produces one the
    ///   certificate ACCEPTS at the same floor, at the same `target_bits`, on the
    ///   same buffer.
    ///
    /// Both arms are needed. The wall alone would pass against a broken checker;
    /// the fix alone would pass against a checker that accepts everything.
    #[test]
    fn the_shipping_row_scale_grid_fails_its_own_certificate_and_the_searched_one_does_not() {
        let (n_row_vars, n_col) = (5usize, 11usize);
        let (rows, cols) = (1usize << n_row_vars, 1usize << n_col);
        let in_frac = 6u32;
        // A genuine SPREAD of row norms. A fixture whose rows share one RMS
        // flatters a coarse grid, which is how a wall this size stays invisible.
        let x: Vec<B> = (0..rows * cols)
            .map(|i| {
                let m = 2 * (((i * 7 + 3) % 13) as u64 + 1) * (1 + (i / cols) as u64);
                crate::wide::fixed_point_to_field::<B>(false, m, in_frac)
            })
            .collect();
        let target = crate::scale::ROW_SCALE_TARGET_BITS;
        let acc = crate::reduce::MIN_RSQRT_ACCURACY_BITS;

        // Does every row of this `(rf, r_frac)` clear the certificate at `acc`?
        let certifies = |rf: &[B], r_frac: u32, in_frac: u32| -> bool {
            let rms = RmsNormParams { n_col, in_frac, r_frac, eps_magnitude: 0, accuracy_bits: acc };
            let ms_frac = rms.ms_frac();
            let inv_n = crate::wide::pow2::<B>(-(n_col as i32));
            (0..rows).all(|r| {
                let ss: B = x[r * cols..(r + 1) * cols].iter().map(|&v| v * v).sum();
                match crate::wide::decompose_exact_dyadic::<B>(rf[r], r_frac, crate::scale::LEAF_MAG_MAX) {
                    Some((false, m)) if m != 0 => rms.check_rsqrt_at::<B>(ss * inv_n, m, ms_frac),
                    _ => false,
                }
            })
        };

        let (rf_pinned, k_pinned) =
            crate::scale::rmsnorm_row_scales(&x, Frac(in_frac), rows, cols, target);
        assert!(
            !certifies(&rf_pinned, k_pinned.get(), in_frac),
            "ROW_SCALE_TARGET_BITS = {target} was expected to FAIL the certificate at              accuracy_bits = {acc} (BREAK3_RIDERS §2.4's measured table: a grid sustains              about target_bits - 1). If this now passes, the grid or the floor moved and              §2.4's whole X is stale — re-derive it before trusting either."
        );

        let (rf_cert, k_cert) = crate::resident::model::faithful_inference::certified_row_scale_rule(
            &x,
            Frac(in_frac),
            rows,
            cols,
            target,
        );
        // `rms_site_at` DERIVES `in_frac` rather than taking the declared one, so
        // the certificate must be checked at the derived value — checking it at
        // the declared one would be the over-declaration the rule exists to stop.
        let derived_in = crate::resident::model::train_sound::activation_frac(&x);
        assert!(
            certifies(&rf_cert, k_cert.get(), derived_in),
            "the SEARCHED derivation must satisfy its own certificate by construction              (k={}, derived in_frac={derived_in}); if it does not, `rms_site_at`'s probe              and the certificate's clause have drifted apart",
            k_cert.get()
        );
        assert!(
            k_cert.get() > k_pinned.get(),
            "the fix is that `k` RISES: pinned k={}, searched k={}",
            k_pinned.get(),
            k_cert.get()
        );
        // The identity contract is shared by every rule, or `target_bits == 0`
        // means two different things depending on which one a fixture called.
        let (id, id_k) =
            crate::resident::model::faithful_inference::certified_row_scale_rule(&x, Frac(in_frac), rows, cols, 0);
        assert_eq!(id_k, Frac::ZERO);
        assert!(id.iter().all(|&v| v == B::from(1u64)));
    }
}
