//! **The rsqrt ACCURACY BAND** — `reduce`'s verifier-side rsqrt certificate,
//! TCB_SPLIT_MAP.md §5.2 step 3's real prerequisite.
//!
//! `stark::norm`'s seven verifiers had exactly ONE unresolved out-edge,
//! `reduce::check_rsqrt_approx`, and `stark::norm` in turn blocks ~24 of the 45
//! `verify_*` in the four `stark_*_backward_ext` / `_faithful_ext` files plus
//! `stark::train::ext::verify_drmsnorm_matrix_chained_ext` and
//! `resident::reduce::verify_drmsnorm_reduce`. So this eight-item module is the
//! gate on the whole remainder of stratum 1.
//!
//! It is also the THIRD instance of §8.3's finding: the last thing standing
//! between a family and the auditor's crate is the code that makes the argument
//! sound. `check_rsqrt_approx` IS the RMSNorm row-scale soundness argument —
//! the u128-integer discharge that closed the 3046x row-scale forgery of
//! `REDTEAM_SWEEP_TWINS.md` §T1 — and it belongs on the auditor's side on its
//! merits, not merely by call graph.
//!
//! WHAT STAYED with the prover, deliberately: `rsqrt_magnitude`,
//! `prove_rsqrt_approx` and `prove_rsqrt_normalized`. They are witness
//! builders that need `f64` square roots; every line here is a line of the
//! auditor's TCB, so the honest-prover liveness asserts do not cross.
//! `prove_rsqrt_approx` still calls `check_rsqrt_approx` — across the arrow, in
//! the legal direction.
//!
//! Bodies are UNEDITED. `crate::` paths resolve to this crate's own `wide` and
//! `cast`, both of which moved in earlier passes, so they are the same
//! functions on the same bytes.

use ark_ff::PrimeField;

/// `s` must be nonzero. Verification is the single exact identity `r*s=1`
/// -- no lookup table needed, since field inverses are field-native.
pub fn reciprocal<F: PrimeField>(s: F) -> F {
    s.inverse().expect("reciprocal of zero is undefined")
}

pub fn check_reciprocal<F: PrimeField>(s: F, r: F) -> bool {
    r * s == F::one()
}

/// fail-closed inside [`check_rsqrt_approx`] and [`check_rsqrt_normalized`]
/// rather than at their call sites.
///
/// # Why the floor is in the primitive and not in each statement
///
/// `accuracy_bits` is the certificate's own strength, and UNDER-declaring is the
/// attack: clause (4) admits `|r²s − 1| < 2^-accuracy_bits`, so a smaller
/// declaration is a wider band. At the degenerate `accuracy_bits = 0` the cap
/// `2^(rfb − 0)` EQUALS the target `2^rfb`, the band becomes the ONE-SIDED
/// `r²·s_mag ∈ (0, 2^(rfb+1))`, and an arbitrarily SMALL `r` is admitted —
/// MEASURED (`stark::norm::tests::rmsnorm_matrix_refuses_a_degenerate_accuracy_band`):
/// a whole site's row scales forged down to `r_magnitude = 1` against an honest
/// `264714`, with a self-consistent transcript, honest sum-checks and the TRUE
/// x-claim, i.e. the "normalized" output is the input scaled by `2^-16` instead
/// of by `1/rms(x)`, and nothing else in the argument can notice.
///
/// Six live verifiers ride `check_rsqrt_approx` (`stark::norm`'s three,
/// `stark::train::ext::verify_drmsnorm_matrix_chained_ext`, `rmsnorm::verify_rows`,
/// `resident::reduce::verify_drmsnorm_dot_unbound`) and three of the six had NO
/// validation of this field at all — the host `_ext` family does not even absorb
/// it, and `TrainStepPublic` has nothing to state an equality against
/// (`RmsNormParams::check_geometry_bound_to`'s doc). A per-caller row would
/// therefore have had to be added six times and could be forgotten a seventh;
/// the primitive is the one place all six already agree on, and a floor there
/// cannot be undone by a caller. That is also the only reason this is a FLOOR
/// (`>=`) rather than an equality: over-declaring is monotonically SAFER (a
/// strictly narrower band), so the four honest sites that run 12/14/16 need no
/// exception.
///
/// # Why 8
///
/// It is the value every production RMSNorm statement in the repo already
/// declares, so the floor costs nothing in liveness, and it caps the residual
/// freedom at `|r²s − 1| < 2^-8`, i.e. a row scale pinned to ±0.2%. The three
/// fixtures that ran `0` (`resident::model::train_sound`'s `fixture_setup`,
/// `tests/train_profile_residue.rs`, `tests/grad_cap.rs`) move to `8`;
/// `resident::model::train_sound::rms_site` SEARCHES `r_frac`, so they absorb the
/// change by picking a finer grid rather than by failing.
///
/// # What this does NOT claim
///
/// A floor is not the tightest available statement. The accuracy an honest
/// prover can reach is set by `r`'s own grid: `r = round(2^rf/√s)·2^-rf` gives
/// `|r²s − 1| <= 2^-rf·√s`, so the derivable requirement is
/// `accuracy_bits >= rf − ⌈log2(√s)⌉`, which at the production `r_frac = 16` is
/// ~16 rather than 8. That derivation needs no new reveal (`r_frac` is public
/// and `s_mag` is pinned by clause (2)) and is the remaining tightening; it is
/// NOT implemented here, and the gap it leaves is the factor-of-2^8 window
/// between the floor and the grid.
pub const MIN_RSQRT_ACCURACY_BITS: u32 = 8;

/// Verifier for [`prove_rsqrt_approx`]: certifies `|r*r*s - 1| < 2^-accuracy_bits`
/// where `r = r_magnitude·2^-r_frac_bits` and `s` is an exact dyadic at the
/// PUBLIC `s_frac_bits`.
///
/// The whole accuracy argument runs in the **u128 integer domain**, exactly as
/// [`check_rsqrt_normalized`]'s part (A) does, and NOT as "a field identity plus
/// the hope that the claimed magnitude is small". Over Goldilocks the latter
/// certifies nothing (`p < 2^64`, so every field element has a u64
/// representative and every `(sign, magnitude)` pair is legal); the residual has
/// to be pinned as an actual integer or it is not pinned at all. Concretely:
///
///  1. `r_magnitude` must be CANONICAL: `(false, m)` and `(true, p−m)` denote
///     the same field element, and `m ∈ [p, 2^64)` aliases onto `m − p`.
///  2. `s` is pinned to an integer `s_mag` by `decompose_exact_dyadic` at the
///     public `s_frac_bits` (and must be strictly positive — it is a
///     mean-square plus eps). This is the ONLY place the field element enters.
///     The width it is pinned UNDER is the caller's `s_max_magnitude_bits`, and
///     the clause FAILS CLOSED unless that width can actually reject something
///     over `F` (`wide::magnitude_bound_is_effective`). The old literal `63` was
///     written for BN254 and is a no-op over Goldilocks; see the clause-(2a)
///     comment in the body and `REDTEAM_SWEEP_TWINS.md` §T1 for the executed
///     forgery it permitted.
///
///     **What the caller owes.** `s_max_magnitude_bits` is an ANALYTIC budget on
///     the integer mean-square, not a formality. Where the analytic budget is
///     wider than the field's own ceiling — which it is at real Llama-3.2-1B
///     dims, where the honest `s_mag` already sits within a bit or two of `2^62`
///     — the bound degrades to the statistical net
///     `wide::effective_magnitude_bound_ceiling`, and the thing that actually
///     stops a prover from SEARCHING `in_frac` for an alias is the separate
///     obligation that `in_frac` be derived by EQUALITY from the frac of the
///     buffer being normalized (`RmsNormParams::check_bound_to`, and
///     `resident::model::train_sound::validate_train_exponents`'s `attn.rms_in` /
///     `mlp.rms_in` rows). Clause (2) and that equality are one fix in two
///     halves; neither is sufficient alone.
///  3. The residual scale is ANALYTIC: if `s` is an exact dyadic at `s_frac`
///     then `r²s − 1` is an exact dyadic at exactly `2·r_frac + s_frac`. The
///     verifier COMPUTES it (`residual_frac_bits`), so there is nothing to
///     declare and nothing to mis-declare.
///  4. The residual itself is then plain u128 integer arithmetic with NO modular
///     wraparound and NO reveal:
///     `residual = |r_mag²·s_mag − 2^residual_frac|`, required
///     `< 2^(residual_frac − accuracy_bits)`.
///
/// **REMOVED: the `(residual_sign, residual_magnitude, residual_frac_bits)`
/// certificate.** It was three prover-supplied numbers that carried ZERO
/// information — given `r_mag` and `s_mag` (both pinned above) the residual is a
/// function, and the old clause 1 existed solely to defend against the prover
/// mis-declaring the scale of that function's output. Worse, the reveal was a
/// u64, and at real Llama-3.2-1B magnitudes the final RMSNorm runs at
/// `residual_frac_bits = 2·16 + (2·19 + 11) = 81` with an honest residual of
/// ~1.48e20 ≈ 2^67 — EIGHT TIMES too large for a u64, and larger than Goldilocks'
/// modulus, so the honest prover could not produce a certificate at all while a
/// wrapped, wrong-but-small representative sailed through
/// `decompose_exact_dyadic`. The `#[ignore]`d `real_llama_faithful_argmax_and_proof`
/// gate failed on exactly this (`final_norm`). Deleting the reveal removes both
/// the representation limit (u128 covers every `residual_frac_bits < 127`, which
/// clause 3 already bounds) and the attack surface. See
/// `rsqrt_residual_exceeds_u64_at_real_llama_final_norm_scale`.
///
/// # Call sites (this repo carries parallel families; all four were swept)
///
///  * `stark::norm::verify_rmsnorm_chained` — LIVE (base-generic forward RMSNorm).
///  * `stark::norm::verify_rmsnorm_chained_ext` — Goldilocks/GF(p²) single row.
///    Its only consumer was `stark_model_ext`'s `final_norm`, deleted
///    2026-08-04; the live single-row users are the `_ext` layer tests.
///  * `stark::norm::verify_rmsnorm_matrix_chained_ext` — LIVE, and the site the
///    real checkpoint failed at (`stark::model::faithful_ext` / `_decode_ext`
///    `final_norm`, every layer's rms1/rms2).
///  * `stark::train::ext::verify_drmsnorm_matrix_chained_ext` — LIVE (the RMSNorm
///    BACKWARD; also what `resident::reduce::drmsnorm_reduce` emits into).
///  * `rmsnorm::verify_rows` — LATENT: the BN254 curve/Hyrax family, still tested
///    but off the STARK path. Over BN254 the u64 reveal WAS a genuine cap, so it
///    never hit this bug; it is swept anyway because a fix that misses a twin has
///    bitten this repo four times.
///  * `resident::reduce::verify_drmsnorm_dot_unbound` — LATENT (a deliberate
///    mutation-control copy of the host verifier, pinned against drift by
///    `drmsnorm_reduce_chains_and_verifies`).
///
/// Sibling sweep for the same SHAPE (a revealed exact-dyadic at a frac that is a
/// SUM of scales, where the honest integer can outgrow u64/p): a grep of all 113
/// `decompose_exact_dyadic` call sites found only this residual and
/// [`RsqrtNorm`]'s `rem_frac`. The unrelated "frac + magnitude vs a 62-bit
/// uniqueness budget" wall on wide product buffers is tracked separately in
/// RESULTS_TRAINING.md.
pub fn check_rsqrt_approx<F: PrimeField>(
    s: F,
    r_magnitude: u64,
    r_frac_bits: u32,
    s_frac_bits: u32,
    accuracy_bits: u32,
    s_max_magnitude_bits: u32,
) -> bool {
    // (4a) The accuracy band must be capable of REJECTING — the same fail-closed
    // shape as clause (2a), and for the same reason. At `accuracy_bits = 0`
    // clause (4)'s cap `2^(rfb − acc)` equals its target `2^rfb`, so the band is
    // one-sided (`prod ∈ (0, 2·target)`) and every `r` below the honest one is
    // admitted. See [`MIN_RSQRT_ACCURACY_BITS`] for the executed forgery, why the
    // floor lives here rather than at the six call sites, and why it is a `>=`.
    if accuracy_bits < MIN_RSQRT_ACCURACY_BITS {
        if crate::runtime::flag("ZKML_RSQRT_TRACE") {
            eprintln!("[RSQRT] clause4a accuracy_bits={accuracy_bits} < {MIN_RSQRT_ACCURACY_BITS}");
        }
        return false;
    }
    // (3) The residual scale is computed, never declared. `< 127` keeps
    // `1u128 << residual_frac_bits` (and the honest `prod`, which is within a
    // hair of it) inside u128.
    let residual_frac_bits = 2 * r_frac_bits + s_frac_bits;
    if residual_frac_bits >= 127 {
        if crate::runtime::flag("ZKML_RSQRT_TRACE") {
            eprintln!("[RSQRT] clause3 rfb={residual_frac_bits} r_frac={r_frac_bits} s_frac={s_frac_bits}");
        }
        return false;
    }
    // (1) No sign/modulus aliasing in the revealed magnitude.
    if !crate::cast::magnitude_is_canonical::<F>(r_magnitude) {
        if crate::runtime::flag("ZKML_RSQRT_TRACE") { eprintln!("[RSQRT] clause1 non-canonical r={r_magnitude}"); }
        return false;
    }
    // (2a) The caller's magnitude bound must be capable of REJECTING over `F`.
    //
    // This clause used to read `decompose_exact_dyadic(s, s_frac_bits, 63)`, a
    // literal written when the only field was BN254. Over Goldilocks
    // (`p = 2^64 − 2^32 + 1`) the centered representative is at most
    // `(p−1)/2 = 2^63 − 2^31`, so a 63-bit cap is above everything the decode can
    // emit and clause (2) — the clause whose own doc calls it "the binding" —
    // accepted EVERY field element. MEASURED before the fix: 0/20000 non-dyadic
    // inputs refused over Goldilocks against 20000/20000 over BN254, and a whole
    // 16-row RMSNorm site's row scales forged on top of a TRUE, sum-check-bound
    // `sum_sq` by re-declaring `in_frac` (row 0's scale moved 3046×; the honest
    // integer was 436281·p). See `REDTEAM_SWEEP_TWINS.md` §T1.
    //
    // The bound is now the CALLER'S, and it is FAIL-CLOSED against vacuity by
    // asking the field what it can enforce rather than by hard-coding a width:
    // `magnitude_bound_is_effective` is false for anything a field swap would
    // turn into a no-op. Tightening `63 → 62` and calling it done would NOT have
    // been the fix — the repo law is that the bound is discharged as an INTEGER
    // against an analytic budget, and a bound that merely happens to be one bit
    // under the field's ceiling is a coin flip per row, not a binding.
    if !crate::wide::magnitude_bound_is_effective::<F>(s_max_magnitude_bits) {
        if crate::runtime::flag("ZKML_RSQRT_TRACE") {
            eprintln!("[RSQRT] clause2a vacuous bound {s_max_magnitude_bits} over this field");
        }
        return false;
    }
    // (2b) Pin `s` to its integer form at the public scale, under that bound.
    let (s_sign, s_mag) = match crate::wide::decompose_exact_dyadic(s, s_frac_bits, s_max_magnitude_bits) {
        Some(v) => v,
        None => { if crate::runtime::flag("ZKML_RSQRT_TRACE") { eprintln!("[RSQRT] clause2b decompose failed s_frac={s_frac_bits} bound={s_max_magnitude_bits}"); } return false; }
    };
    if s_sign || s_mag == 0 {
        return false; // s = mean-square + eps is strictly positive
    }
    // (2c) Re-discharge the bound in the u128 INTEGER domain. Not redundant with
    // (2b): it is the clause that does not depend on `decompose_exact_dyadic`
    // having been given a width it can act on, so a future regression there
    // cannot silently re-open this. `s_mag` from here on is a genuine integer
    // `< 2^s_max_magnitude_bits`, and the caller's obligation is that the honest
    // integer mean-square really is under that budget.
    if (s_mag as u128) >= (1u128 << s_max_magnitude_bits) {
        if crate::runtime::flag("ZKML_RSQRT_TRACE") {
            eprintln!("[RSQRT] clause2c s_mag={s_mag} >= 2^{s_max_magnitude_bits}");
        }
        return false;
    }
    // (4) The residual, computed in u128; no wraparound available.
    let prod = match (r_magnitude as u128).checked_mul(r_magnitude as u128).and_then(|v| v.checked_mul(s_mag as u128)) {
        Some(v) => v,
        None => { if crate::runtime::flag("ZKML_RSQRT_TRACE") { eprintln!("[RSQRT] clause4 u128 overflow r={r_magnitude} s_mag={s_mag}"); } return false; }
    };
    let target = 1u128 << residual_frac_bits;
    let residual = prod.abs_diff(target);
    let max_magnitude_bits = residual_frac_bits.saturating_sub(accuracy_bits);
    let ok = residual < (1u128 << max_magnitude_bits);
    if !ok && crate::runtime::flag("ZKML_RSQRT_TRACE") {
        eprintln!("[RSQRT] accuracy res={residual} >= 2^{max_magnitude_bits} (rfb={residual_frac_bits} acc={accuracy_bits})");
    }
    ok
}

/// `2^e` in the field for any (possibly negative) integer exponent.
fn pow2<F: PrimeField>(e: i32) -> F {
    crate::wide::pow2(e)
}

/// SCALE-NORMALIZED rsqrt: proves `r ~ 1/sqrt(s)` for `s` of ANY magnitude,
/// unlike `prove_rsqrt_approx` whose fixed `r_frac` breaks for large `s`
/// (the multiply-through LayerNorm variance `s = a^2*var` reaches 2^40+ for
/// GPT-2's residual stream, and the direct residual `r*r*s-1` at frac
/// `2*r_frac+s_frac` then overflows u64 no matter how `r_frac` is chosen).
///
/// The fix factors out the magnitude. Reveal integer `e` with
/// `s_norm = s / 2^(2e) in [1,4)`; approximate the normalized problem at
/// bounded precision, so the residual never depends on `s`'s magnitude:
///   * `s_norm ~ sn * 2^-sn_frac`  (sn a ~(sn_frac+2)-bit integer),
///   * `r_norm ~ 1/sqrt(s_norm) ~ r_norm_mag * 2^-base_r_frac`  (in (0.5,1]),
///   * the returned `r = r_norm * 2^-e` has effective frac `base_r_frac + e`.
/// Two bounds certify it:
///   (A) normalized residual: `|r_norm^2 * sn - 2^(2*base_r_frac+sn_frac)|`
///       small -- a pure u128 integer check, magnitude independent of `s`;
///   (B) reconstruction: `s = sn*2^(2e-sn_frac) + rem` with `|rem|` under one
///       `sn`-ulp -- a field check binding `sn` to the real `s`.
/// Together: `r ~ 1/sqrt(sn*2^2e) ~ 1/sqrt(s)`.
///
/// # NOT the fix for the Goldilocks RMSNorm overflow — audited 2026-07-27
///
/// The real-checkpoint `final_norm` failure (`residual_frac_bits = 81`, honest
/// residual ~1.6e20 > u64) looks exactly like the failure mode this struct's
/// first paragraph describes, and it is NOT the tool for it, for two reasons:
///
///  1. **Part (B) does not hold over Goldilocks.** The reconstruction bound is a
///     field identity whose slack is capped only by `rem_mag` being a u64, which
///     says nothing where `p < 2^64`. [`check_rsqrt_normalized`] fail-closes
///     there (`u64_magnitude_is_a_real_cap`) rather than pretending, so pointing
///     the STARK RMSNorm at it would reject every proof. Its only live caller is
///     `layernorm.rs` over BN254. Making it usable would mean rebuilding (B) in
///     the integer domain — a bigger change than the one that was needed.
///  2. **The motivation is gone.** The direct residual overflowed only because it
///     was REVEALED as a u64. [`check_rsqrt_approx`] now recomputes it in u128,
///     which covers every `2*r_frac + s_frac < 127` — a bound on PUBLIC
///     parameters, not on `s`'s magnitude. So the direct check is already
///     magnitude-independent in the sense that mattered, without a revealed
///     exponent to bind.
///
/// For the record, the `e` binding was audited rather than assumed, since a
/// prover-supplied exponent is the shape of defect this repo keeps finding: `e`
/// IS bound over BN254. (B) pins `sn*2^(2e-sn_frac)` to `s` within one `sn`-ulp
/// and the range check pins `sn` to `[2^sn_frac, 2^(sn_frac+2))`, so the pair
/// `(e, sn)` is determined by `s`; and the `bound_bits >= 64` fall-through is not
/// a hole, because ENTERING it requires `rem_frac >= 64 + sn_frac - 2e`, which
/// makes the u64 cap `2^(64-rem_frac) <= 2^(2e-sn_frac)` — exactly the tight
/// one-ulp bound the other branch enforces.
#[derive(Clone, Debug)]
pub struct RsqrtNorm {
    pub e: i32,
    pub base_r_frac: u32,
    pub r_norm_mag: u64,
    pub sn: u64,
    pub sn_frac: u32,
    pub resid_sign: bool,
    pub resid_mag: u128,
    pub rem_sign: bool,
    pub rem_mag: u64,
    pub rem_frac: u32,
}

impl RsqrtNorm {
    /// Effective frac bits of the returned `r` (`r = r_norm_mag * 2^-r_frac_eff`).
    /// May be negative for small `s` (large `r`); callers build the field `r`
    /// via `r_field`.
    pub fn r_frac_eff(&self) -> i32 {
        self.base_r_frac as i32 + self.e
    }
    /// The field element `r ~ 1/sqrt(s)`.
    pub fn r_field<F: PrimeField>(&self) -> F {
        F::from(self.r_norm_mag) * pow2::<F>(-self.r_frac_eff())
    }
}

/// Whether a u64 magnitude is a GENUINE cap on `|value|` in this field, i.e.
/// whether `p` is large enough that "the claimed magnitude is a u64" says
/// anything at all. Over a <= 64-bit prime (Goldilocks) it says nothing: every
/// field element has a u64 canonical representative. Mirrors the first branch of
/// [`crate::cast::magnitude_is_canonical`].
fn u64_magnitude_is_a_real_cap<F: PrimeField>() -> bool {
    let limbs = F::MODULUS_MINUS_ONE_DIV_TWO;
    let limbs = limbs.as_ref();
    limbs.len() > 1 && limbs[1..].iter().any(|&l| l != 0)
}

/// Verifier side: checks the range, normalized-residual accuracy, and
/// reconstruction bounds. `accuracy_bits` bounds the normalized relative
/// error `|r_norm^2*sn_real - 1| < 2^-accuracy_bits`.
///
/// Part (A) (the accuracy bound) is already a pure u128 integer argument and so
/// is immune to the field-wraparound break that hit [`check_rsqrt_approx`].
/// Part (B) (the reconstruction remainder) is a field identity whose bound rests
/// on `rem_mag` being a u64 — which caps `|rem|` only where `p >> 2^64`. Its
/// only instantiation today is `layernorm.rs` over BN254, where that holds (and
/// where the prover-chosen `rem_frac` buys nothing: inflating it shrinks
/// `2^-rem_frac` and grows the allowed `rem_mag` by the same factor, so the
/// certified `|rem|` bound is scale-invariant). Over a <= 64-bit field the
/// argument collapses, so this now REJECTS rather than silently falling
/// through.
pub fn check_rsqrt_normalized<F: PrimeField>(s: F, p: &RsqrtNorm, accuracy_bits: u32) -> bool {
    let (base_r_frac, sn_frac) = (p.base_r_frac, p.sn_frac);
    // Prover-supplied scales: reject anything that would make the shifts below
    // meaningless (or, in release, silently wrap).
    //
    // The `e` bound is a LIVENESS bound, and it must be tighter than it looks.
    // Part (B) below evaluates `pow2(2e - sn_frac)`, and `pow2` ASSERTS its
    // exponent is inside the cached range `(-1024, 1024)`. With `sn_frac <= 61`
    // (guarded on the same line) `2e - sn_frac` stays in range iff
    // `-1024 < 2e - sn_frac`, i.e. `e >= -481`, and `2e < 1024`, i.e.
    // `e <= 511`; so `|e| <= 480` is the widest provably safe symmetric bound.
    // The old `4096` was ~8x past it and turned every `|e| >= 527` proof into a
    // verifier ABORT instead of a rejection. `MAX_E = 400` sits inside the safe
    // window with margin and still leaves ~8x headroom over anything a witness
    // can produce: `e = floor(log2(s)/2)`, and the `rem_frac < 127` guard on
    // this very line already pins honest `e` to roughly `[-48, +32]`
    // (`rsqrt_normalized_scale_guard_admits_every_honest_exponent`).
    const MAX_E: u32 = 400;
    if sn_frac >= 62 || 2 * base_r_frac + sn_frac >= 127 || p.rem_frac >= 127 || p.e.unsigned_abs() > MAX_E {
        return false;
    }
    // SIBLING of `check_rsqrt_approx`'s clause (4a), found by the sweep and
    // carrying the SAME defect: `acc_shift = (2·base_r_frac + sn_frac) − acc`, so
    // at `accuracy_bits = 0` part (A)'s cap equals its own target, `resid_mag <
    // target` is one-sided, and `r_norm_mag` may be driven to 0 (`sn` is pinned
    // to `[1,4)` by the clause below, but nothing pins `r_norm_mag` from below).
    // No caller declares `0` today (`layernorm` runs 12, `gpt2_loader` 14,
    // `block` 16), so this is a LATENT twin — fixed anyway, because a fix that
    // misses a twin has bitten this repo four times.
    if accuracy_bits < MIN_RSQRT_ACCURACY_BITS {
        return false;
    }
    // `rem` is rebuilt as a field element, so its magnitude must be canonical
    // ((false, m) and (true, p-m) alias, and m in [p, 2^64) aliases onto m-p).
    if !crate::cast::magnitude_is_canonical::<F>(p.rem_mag) {
        return false;
    }
    // s_norm = sn*2^-sn_frac in [1,4)  =>  sn in [2^sn_frac, 2^(sn_frac+2)).
    if p.sn < (1u64 << sn_frac) || p.sn >= (1u64 << (sn_frac + 2)) {
        return false;
    }
    // (A) residual consistency + accuracy bound (u128 integer).
    let prod = (p.r_norm_mag as u128) * (p.r_norm_mag as u128) * (p.sn as u128);
    let target = 1u128 << (2 * base_r_frac + sn_frac);
    let expected = if p.resid_sign { target.checked_sub(p.resid_mag) } else { target.checked_add(p.resid_mag) };
    if expected != Some(prod) {
        return false;
    }
    let acc_shift = (2 * base_r_frac + sn_frac).saturating_sub(accuracy_bits);
    if acc_shift < 128 && p.resid_mag >= (1u128 << acc_shift) {
        return false;
    }
    // (B) reconstruction: s == sn*2^(2e-sn_frac) + rem, with |rem| < one sn-ulp.
    let recon: F = F::from(p.sn) * pow2::<F>(2 * p.e - sn_frac as i32);
    let rem: F = crate::wide::fixed_point_to_field(p.rem_sign, p.rem_mag, p.rem_frac);
    if s != recon + rem {
        return false;
    }
    // |rem| <= 2^(2e - sn_frac): rem_mag <= 2^(2e - sn_frac + rem_frac).
    let bound_bits = 2 * p.e - sn_frac as i32 + p.rem_frac as i32;
    if bound_bits < 0 {
        return p.rem_mag == 0;
    }
    if bound_bits >= 64 {
        // The bound is then discharged solely by `rem_mag` being a u64, which is
        // only an argument where the field is much larger than 2^64.
        return u64_magnitude_is_a_real_cap::<F>();
    }
    if p.rem_mag > (1u64 << bound_bits) {
        return false;
    }
    true
}
