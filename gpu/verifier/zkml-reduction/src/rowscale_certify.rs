//! **The row-scale certificate — VERIFIER half.** `BREAK3_RIDERS.md` rider 1.
//!
//! The prover half (`prove_rowscale_certificate`, which needs a `GpuPipeline`)
//! stays in `zkml_proto::rowscale_certify` and re-exports everything here, the
//! same cut `COMMITTED_CAST_BUILD.md` §11.1 made for Design L and `hash_pcs`
//! made before that. Read the prover module for the design; this file is the
//! four clauses an auditor runs.

use crate::goldilocks::{challenge_goldilocks2, Goldilocks};
use crate::matmul::EvalClaim;
use crate::resident::reduce::{eq_at, eq_weights_ext, lift};
use crate::stark::norm::RmsNormParams;
use crate::sumcheck_ext::{verify3_ext, Sumcheck3ExtProof};
use crate::transcript::Transcript;

type B = Goldilocks;
type E = crate::goldilocks::Ext;



/// Domain tag for the per-row sum-of-squares reveal. Distinct from
/// `resident::reduce::ROWSCALE_TAG`: the two vectors are absorbed at the same
/// site, in the same transcript, and a shared tag would let one be read as the
/// other under a length-only framing.
pub const SUMSQ_TAG: &[u8] = b"zkml/rowscale-sumsq/v1";

/// The certificate. `sum_sq` is the only reveal; everything else is a sum-check
/// transcript or a value the verifier recomputes.
#[derive(Clone, Debug)]
pub struct RowScaleCertProof {
    /// Per-row `Σ_c x[r][c]^2`, revealed. `rows` field elements, 8 B each.
    pub sum_sq: Vec<B>,
    /// The degree-3 RLC binding `sum_sq` to `x` at a fresh `τ_a`.
    pub sumsq3: Sumcheck3ExtProof,
    /// `x`'s MLE at that sum-check's point — the claim the caller must discharge.
    pub x_final: E,
}

/// Bind the per-row sum-of-squares reveal into the transcript BEFORE the
/// challenge that binds it. Tagged and length-framed, exactly as
/// `resident::reduce::absorb_row_scales` is.
///
/// # MUTATION: **GREEN**, and the reason is worth stating — `GATE_DISCIPLINE.md` §1
///
/// Moving this call to AFTER the `τ_a` challenge, on BOTH sides so the two
/// transcripts stay in sync, SURVIVES every gate in this module (measured, M9).
/// It survives because all of them use a NON-ADAPTIVE prover: the lying prover in
/// [`tests::a_forged_row_scale_with_an_invented_sum_sq_dies_at_the_rlc`] fixes its
/// lie before it sees anything, so it does not care whether `τ_a` depends on it.
///
/// The ordering defends against the prover this suite cannot express: one that
/// reads `τ_a` first and then SOLVES for a `sum_sq` satisfying
/// `Σ_r eq(τ_a,r)·sum_sq_r = <the sum-check's own answer>` — one linear equation
/// in `rows` unknowns, trivially satisfiable, and it would carry a forged row
/// scale with it. Same shape as the `stark::requant_ext` / `stark::wide_exp_ext`
/// reveal-after-the-point defects (`archive:soundness` 2026-07-25), and the reason the
/// repo treats transcript order as a DISCIPLINE rather than a check: it cannot be
/// gated from inside a fixture, only obeyed and reviewed. Registered here so a
/// sweep does not re-report it as an unexplained survivor.
pub fn absorb_sum_sq(t: &mut Transcript, sum_sq: &[B]) {
    t.absorb_bytes(SUMSQ_TAG);
    t.absorb_u64s(&[sum_sq.len() as u64]);
    t.absorb_field_elements(sum_sq);
}

/// The public operand `a[i] = eq(τ_a)_row(i)` of the (a) RLC, evaluated at the
/// sum-check's point WITHOUT materializing it.
///
/// `a` depends only on the ROW half of the index, and this codebase's row-major
/// MLE convention puts the column variables in the LOW positions
/// (`i = row·cols + col`, and `sumcheck_ext::fold_ext` folds the low variable
/// first). So the MLE of `a` at `pt` is `eq(τ_a, pt[n_col_vars..])` — an
/// `O(rows)` evaluation where the training twin
/// (`stark::train::ext::verify_drmsnorm_matrix_chained_ext`) rebuilds the whole
/// `rows·cols` vector and calls `eval_ext_mle` on it.
///
/// Pulled out as a named function so the equivalence is TESTABLE against that
/// `O(2^n)` form rather than argued in a comment; see
/// `the_row_selector_evaluates_the_same_as_the_materialized_operand`.
pub fn row_selector_eval(tau_a: &[E], pt: &[E], n_col_vars: usize) -> E {
    eq_at(tau_a, &pt[n_col_vars..])
}

/// **Verify the row-scale certificate.** Total: every malformed or hostile input
/// is a `None`, never a panic.
///
/// `rf` is the site's PUBLIC row scale — the same vector the site's
/// `rowscale_reduce` rebuilds its operand from. Returns the `x` claim the caller
/// must discharge, or `None`.
///
/// # The totality claim above was FALSE until §5.6 row 4
///
/// This doc said "never a panic" verbatim while the first statement of the body
/// was `1usize << rms.n_col` (debug panic at 64) and the fourth was
/// `pow2(-(rms.n_col as i32))` (**release** panic at 1024) — both on a wire field
/// that nothing here constrained, and `n_row_vars + rms.n_col` could wrap. The
/// three callers all happen to build `rms` with `site_params(n_model_vars, …)`,
/// which is a property of today's callers and not of this function. Where a doc
/// claims totality the code does not have, the code is what moves.
pub fn verify_rowscale_certificate(
    rms: &RmsNormParams,
    rf: &[B],
    n_row_vars: usize,
    t: &mut Transcript,
    proof: &RowScaleCertProof,
) -> Option<EvalClaim<E>> {
    if !rms.is_admissible() || n_row_vars > zkml_verifier::sound_inference::MAX_LOG2_DIM {
        return None;
    }
    let rows = 1usize << n_row_vars;
    let n_vars = n_row_vars + rms.n_col;
    if proof.sum_sq.len() != rows || rf.len() != rows {
        return None;
    }
    let ms_frac = rms.ms_frac();
    let eps_field: B = crate::wide::fixed_point_to_field(false, rms.eps_magnitude, ms_frac);
    let inv_n = crate::wide::pow2::<B>(-(rms.n_col as i32));

    // (3) the per-row rsqrt certificate, challenge-free.
    //
    // The row magnitude is DERIVED from the public row scale rather than
    // revealed: `r_i` is an exact positive dyadic at `rms.r_frac` (which is
    // itself `scale::leaf_frac(rf)` on every honest call), so its integer form
    // is a function of the vector every other part of the site already uses. A
    // row that is not such a dyadic is refused here — the same refusal
    // `resident::attn::sound::row_scales_are_positive_dyadics` makes, arrived at
    // independently, so this certificate does not depend on that screen having
    // run.
    for r in 0..rows {
        let (sign, r_mag) =
            crate::wide::decompose_exact_dyadic::<B>(rf[r], rms.r_frac, crate::scale::LEAF_MAG_MAX)?;
        if sign || r_mag == 0 {
            return None;
        }
        let s_field = proof.sum_sq[r] * inv_n + eps_field;
        if !rms.check_rsqrt_at::<B>(s_field, r_mag, ms_frac) {
            return None;
        }
    }

    // (2) the same absorb, at the same point in the stream.
    absorb_sum_sq(t, &proof.sum_sq);

    // (4) the RLC. `claimed` is built from the REVEALED vector, so the sum-check
    // is what forces that vector to be `x`'s true row sums of squares.
    let tau_a: Vec<E> = (0..n_row_vars).map(|_| challenge_goldilocks2(t)).collect();
    let eq_tau_a = eq_weights_ext(&tau_a);
    let claimed: E = (0..rows).map(|r| eq_tau_a[r] * lift(proof.sum_sq[r])).sum();
    let (pt, expected) = verify3_ext(claimed, n_vars, &proof.sumsq3, t)?;
    if expected != row_selector_eval(&tau_a, &pt, rms.n_col) * proof.x_final * proof.x_final {
        return None;
    }
    Some(EvalClaim { point: pt, value: proof.x_final })
}

// ---------------------------------------------------------------------------
// THE SITE GATE AND THE DERIVED PARAMETERS. `BREAK3_RIDERS.md` §2.3.
// ---------------------------------------------------------------------------

/// Env knob: which row-scale protocol VERSION this process speaks.
/// `ZKML_ROWSCALE_CERT`, **default 0 = no certificate**, i.e. exactly what
/// ships today.
///
/// The same shape as `cast::committed_cast_version` and for the same reason: it
/// is a protocol-VERSION selector, absorbed nowhere and read by both parties, so
/// a prover and a verifier on different versions produce different proof SHAPES
/// and the site's mismatch arms refuse them. It is NOT a per-site choice — there
/// is no per-site choice to make, because every RMSNorm site takes the
/// certificate at version 1.
///
/// **Panics on an unrecognised value.** Silently reading an unknown string as
/// "off" would let a deployment believe it is running a protocol it is not.
///
/// # Why the certificate ships behind a knob at all
///
/// `BREAK3_RIDERS.md` §2.8 counts the cost: **the day this is on by default,
/// every `r = 1` fixture in the tree is REFUSED** — correctly, because under the
/// certificate their row scale is wrong. §2.8 wants that migration to land as
/// its own commit first. But §2.8's migration target is
/// `derive_inference_row_scales` backed by §2.4's SEARCH, and §2.4 is explicit
/// that switching to the search **is a model change** that has never been run
/// against the fidelity oracle. So the migration and the model change are the
/// SAME change, and both are gated on a run neither this branch nor a laptop can
/// do. The knob is what lets the argument land, be exercised at all three sites,
/// and wait for that run instead of being blocked behind it.
/// The row-scale protocol version of a statement-version-4 proof: no
/// certificate (what ships). A constant of the statement, not of the process.
pub const V4_ROWSCALE_CERT: u32 = 0;

/// Name of the refusal when the environment's `ZKML_ROWSCALE_CERT` differs from
/// [`V4_ROWSCALE_CERT`] at statement version 4.
pub const NAME_V4_CERT_ENV: &str = "ZKML_ROWSCALE_CERT differs from the statement's row-scale protocol version";

/// The screen of `ZKML_ROWSCALE_CERT` (`env` is its value, if set) at statement
/// version 4: unset, empty or the statement's version pass; anything else is
/// refused by name, an unknown value included (no panic: the refusal is the
/// answer), before any event.
pub fn v4_cert_env_screen(env: Option<&str>) -> Result<(), &'static str> {
    match env.map(str::trim) {
        None | Some("") => Ok(()),
        Some(v) if v.parse::<u32>().is_ok_and(|n| n == V4_ROWSCALE_CERT) => Ok(()),
        Some(_) => Err(NAME_V4_CERT_ENV),
    }
}

/// [`v4_cert_env_screen`] on the process environment.
pub fn v4_cert_env_check() -> Result<(), &'static str> {
    v4_cert_env_screen(std::env::var("ZKML_ROWSCALE_CERT").ok().as_deref())
}

pub fn rowscale_cert_version() -> u32 {
    #[cfg(any(test, feature = "test-support"))]
    if let Some(v) = RowScaleCertOverride::get() {
        return v;
    }
    // Statement version 4: a statement constant, never the environment's.
    if crate::skel::v4port::active() {
        return V4_ROWSCALE_CERT;
    }
    match std::env::var("ZKML_ROWSCALE_CERT") {
        Err(_) => 0,
        Ok(v) => match v.trim() {
            "" | "0" => 0,
            "1" => 1,
            other => panic!(
                "ZKML_ROWSCALE_CERT={other:?} is not a known row-scale protocol version \
                 (expected 0 or 1)"
            ),
        },
    }
}

/// The protocol's `accuracy_bits`, pinned at the primitive's FLOOR.
///
/// `BREAK3_RIDERS.md` §2.4's second bullet: pin it at
/// [`crate::rsqrt::MIN_RSQRT_ACCURACY_BITS`] — which the measured table shows
/// every grid from `target_bits = 10` up clears with margin — rather than at the
/// tightest derivable value. `rsqrt.rs:79-87` names the tighter statement
/// (`accuracy_bits >= r_frac − ⌈log2(√s)⌉`) and calls it "the remaining
/// tightening, NOT implemented here"; it is `archive:verifier-boundary` finding #7
/// and has its own gates. Do not attempt it inside break #3.
pub const CERT_ACCURACY_BITS: u32 = crate::rsqrt::MIN_RSQRT_ACCURACY_BITS;

/// The protocol's `eps_magnitude`: `1` at `ms_frac`, matching `rms_site_at`'s
/// own derivation (`resident/model/train_sound.rs:1080`).
pub const CERT_EPS_MAGNITUDE: u64 = 1;

/// **THE SITE'S `RmsNormParams`, DERIVED — the statement gains ZERO fields.**
/// `BREAK3_RIDERS.md` §2.3, and this function is the whole of its table.
///
/// | field | source |
/// |---|---|
/// | `n_col` | `dims.n_model_vars`, already in `Dims` |
/// | `in_frac` | the site's PUBLIC exponent for the buffer it normalizes — `AttnPublic::x_frac`, the MLP's `x2_frac` (`xc` is a Bf16 cast of an already-bf16 `x2`, so the two are equal), the head's `x_final_frac`. Each is already a verifier argument and already carries an EQUALITY row in `resident::model::sound::validate_exponent_rows` |
/// | `r_frac` | [`crate::scale::leaf_frac`] of the PUBLIC row-scale vector |
/// | `eps_magnitude` | [`CERT_EPS_MAGNITUDE`], a protocol constant |
/// | `accuracy_bits` | [`CERT_ACCURACY_BITS`], a protocol constant |
///
/// So the certificate makes the statement STRICTLY SMALLER, never larger —
/// §2.3's best property. Contrast `LayerLeafFracs`, the guardrail this repo
/// learned from: an unbound value moved into the statement and called bound.
///
/// `None` when `rf` is not a vector of exact positive dyadics, which is the same
/// refusal `resident::attn::sound::row_scales_are_positive_dyadics` makes, arrived
/// at independently — so the certificate does not depend on that screen running.
pub fn site_params(n_model_vars: usize, in_frac: u32, rf: &[B]) -> Option<RmsNormParams> {
    Some(RmsNormParams {
        n_col: n_model_vars,
        in_frac,
        r_frac: crate::scale::leaf_frac(rf)?.get(),
        eps_magnitude: CERT_EPS_MAGNITUDE,
        accuracy_bits: CERT_ACCURACY_BITS,
    })
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static CERT_OVERRIDE: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// **TEST-ONLY, THREAD-LOCAL** override of [`rowscale_cert_version`]. RAII.
///
/// Thread-local and not the environment, for the reason
/// `cast::CommittedCastOverride` documents at length: `libtest` runs tests in
/// parallel and `set_var` is `unsafe` in edition 2024, so a process-global knob
/// would make `the_version_knob_defaults_off_...` flake against any test that
/// turned it on. Compiled out unless `test-support`, which only `zkml-proto`'s
/// `[dev-dependencies]` enables.
#[cfg(any(test, feature = "test-support"))]
pub struct RowScaleCertOverride(Option<u32>);

#[cfg(any(test, feature = "test-support"))]
impl RowScaleCertOverride {
    pub fn on() -> Self {
        Self(CERT_OVERRIDE.with(|c| c.replace(Some(1))))
    }
    pub fn get() -> Option<u32> {
        CERT_OVERRIDE.with(|c| c.get())
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for RowScaleCertOverride {
    fn drop(&mut self) {
        CERT_OVERRIDE.with(|c| c.set(self.0));
    }
}

#[cfg(test)]
mod v4_cert_tests {
    use super::*;

    #[test]
    fn at_version_4_the_cert_version_is_the_statements_and_an_env_that_differs_is_refused() {
        // unset, empty and the statement's own value pass
        for ok in [None, Some(""), Some(" 0 "), Some("0")] {
            assert_eq!(v4_cert_env_screen(ok), Ok(()), "{ok:?}");
        }
        // a different value, or one that is not a version at all, is refused by name
        for bad in ["1", "2", "on", "-1", "0x0"] {
            assert_eq!(v4_cert_env_screen(Some(bad)), Err(NAME_V4_CERT_ENV), "{bad}");
        }
        // the version itself does not read the environment at statement version 4
        crate::skel::v4port::force(Some(true));
        assert_eq!(rowscale_cert_version(), V4_ROWSCALE_CERT);
        crate::skel::v4port::force(None);
    }
}
