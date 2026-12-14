//! **The verifier half of the softmax division-requant** (TCB_SPLIT_MAP.md §5.2
//! step 2): `attn = round(N·2^f / D)` reduced to a claim on the numerator `N`,
//! for one shared denominator and for per-query-row denominators.
//!
//! This module is where the split's `S`/`V` distinction is at its sharpest,
//! because almost everything the verifier calls is a BOUND and every bound here
//! closes a real forgery class:
//!
//! * [`denominators_ok`] — `D` is two independent inputs (`u128` and field
//!   element) and they must be the same number.
//! * [`derive_quotients`] — the reveal is the RECOMBINATION `z = q·D + rem`, so
//!   the verifier divides rather than being handed the pair. Its one surviving
//!   per-element check is the quotient magnitude cap.
//! * [`q_ok`] — the **uniqueness cap** `2·|q|·D + D < p`. It is no longer a
//!   verifier bound: `z` and `z + k·p` are ONE field element, so the alias it
//!   refused has no encoding. It survives as the PROVER's completeness assert
//!   (the honest integer recombination must not wrap) and its diagnosis.
//! * `MAX_OUT_FRAC` — `out_frac` is public but PROVER-SUPPLIED; unbounded, the
//!   quotient cap saturates at `MAX_MAG_BITS` and stops constraining `q` at all.
//! * [`absorb`] and [`post_reveal_point`] — the challenge point is squeezed
//!   AFTER the reveal, over everything the reconstruction depends on. A second
//!   copy of either is a transcript that can drift.
//!
//! What it does NOT bind is unchanged and still the caller's obligation: that
//! `D` is the true softmax denominator. The reconstruction is exact for any
//! `D > 0`; `stark::attn::faithful_ext` / `resident::attn::sound` tie it to `Σexp`.
//!
//! `round_div_i128` MOVED HERE with the recombination reveal: the division is
//! now the verifier's own, and the tie direction is part of the protocol rather
//! than a prover convention. Both `prove_*` and the whole `[CAP]` diagnostic
//! apparatus (`uniqueness_cap_diagnosis`, `worst_uniqueness_cell`,
//! `maybe_report_uniqueness_margin`, `report_live_exp_fraction`) stayed in
//! `zkml_proto::stark::requant_ext`, which re-exports this module. The
//! diagnostics are called only from the provers and they format strings for a
//! human; they are not part of the reduction.
//!
//! # A note on visibility
//!
//! Several items below were file-private and are `pub` here so the prover half
//! left behind can still call them through the re-export. That is a visibility
//! widening, not a behaviour change — and it is the honest spelling: they were
//! always shared between the two halves, the module boundary just used to hide
//! that.

use crate::goldilocks::{challenge_goldilocks2, Goldilocks};
use crate::matmul::EvalClaim;
use crate::sumcheck_ext::eval_base_at_ext;
use crate::transcript::Transcript;
use crate::wide;
use ark_ff::{BigInteger, PrimeField};
use rayon::prelude::*;

type B = Goldilocks;
type E = crate::goldilocks::Ext;

/// Below this many elements rayon's fork/join costs more than the work. The
/// per-element bodies below are all index-pure, so the parallel and serial
/// paths produce bit-identical vectors either way — this is purely a cost knob.
pub const PAR_MIN: usize = 1 << 12;

#[derive(Clone, Debug)]
pub struct SoftmaxRequantProofExt {
    /// **The revealed RECOMBINATION** `zᵢ = qᵢ·D_row + remᵢ`, i.e. the scaled
    /// numerator `Nᵢ·2^up` embedded in the field. ONE field element per element.
    ///
    /// The quotient and the remainder are no longer revealed: `D_row` is public,
    /// so round-to-nearest division by it is a BIJECTION between `z` and the pair
    /// `(q, rem)` constrained by `2|rem| ≤ D_row`, and both parties derive that
    /// pair with [`derive_quotients`] / [`round_div_i128`]. Two obligations
    /// become UNREPRESENTABLE rather than checked:
    ///
    /// * `2|rem| ≤ D_row` — round-to-nearest divmod cannot emit a larger
    ///   remainder, so an off-by-one rounding has no encoding;
    /// * the `k·p` `(q,rem)` alias — one field element has one centred
    ///   representative and one divmod. `q_ok`'s uniqueness cap survives as a
    ///   PROVER-SIDE COMPLETENESS assert (`|z| < p/2`, so the honest integer
    ///   recombination does not wrap), not a verifier check.
    ///
    /// What the verifier still checks is the derived quotient's magnitude,
    /// `|q| < 2^(out_frac + Q_INT_BITS)` — the check that refuses the
    /// unconstrained-reveal linear-system forgery.
    pub z: Vec<B>,
}

/// Bits of INTEGER part allowed in a revealed quotient on top of the output's
/// fractional scale: `|q| < 2^(out_frac + Q_INT_BITS)`. The quotient IS the
/// requantized output at `out_frac`, so this caps the output's magnitude at 2^24
/// — orders of magnitude above any attention output / softmax probability, while
/// still rejecting the pseudo-random field elements a linear-system forgery
/// produces.
pub const Q_INT_BITS: u32 = 24;
crate::field_bound! {
    /// Hard cap on any revealed magnitude, so every product below stays far from
    /// the modulus (and matches the `d_int < 2^62` contract of the device requant
    /// kernel, `gpu_ntt::softmax_requant_gpu`).
    ///
    /// **`max_admitted_fraction` is 0.51 — deliberately, and it is the honest
    /// number.** 62 is the widest bound Goldilocks can enforce at all, and at that
    /// width it admits ~half the field: this cap alone is a coin flip per element,
    /// exactly as [`MAX_OUT_FRAC`]'s doc says. What carries the argument here is
    /// the `2·|q|·D + D < p` UNIQUENESS cap (`q_ok`), which is `D`-proportional and
    /// far tighter; `MAX_MAG_BITS` is the outer sanity net, and the generated
    /// `bound_admits_a_small_enough_fraction` gate now says so in machine-checked
    /// form instead of prose.
    name: max_mag,
    bits: 62,
    fields: [crate::goldilocks::Goldilocks],
    max_admitted_fraction: 0.51,
    const_bits_ident: MAX_MAG_BITS,
    predicate_ident: max_mag_admits,
    test_mod_ident: max_mag_field_bound,
}
/// Hard bound on the prover-supplied public `out_frac`. `out_frac` feeds the
/// quotient magnitude cap `|q| < 2^(out_frac + Q_INT_BITS)`; unbounded, that cap
/// saturates at [`MAX_MAG_BITS`] and stops constraining `q` at all (2^62 accepts
/// about half the field — the unconstrained-`q` class again). This is the largest
/// `out_frac` at which the cap is still strictly below the saturation point, so
/// the check never degenerates. Every deployed caller is far below it (the
/// attention requant's `out_frac` is `attn.avn` ~18–30 — under
/// `ZKML_REQUANT_HEAD_DOMAIN`, DEFAULT ON, the residual's `attn_frac` is
/// `avn + max_h frac(Wo_h)` and is NOT this cap's subject —
/// `HEAD_SOFTMAX_FRAC = 20`, backward `p_frac = 16`).
pub const MAX_OUT_FRAC: u32 = MAX_MAG_BITS - Q_INT_BITS - 1; // 37

/// REQUANT DOMAIN LEVER (`REQUANT_REVEAL.md` §8) — the extra fractional bits the
/// `av`-domain requant gets on top of the `U`-domain `attn_frac` it replaces.
///
/// In the `U` domain the rounding is the LAST op of the head, so the error at
/// `attn_h` is one half-ulp at `attn_frac`. In the `av` domain the rounding
/// happens BEFORE `Wo`, so each of the `d_head` half-ulps is amplified by its
/// `Wo` entry and they sum: the worst-case error at `attn_h` grows by
/// `‖Wo_col‖₁`. This constant buys that back.
///
/// It is a PUBLIC statement constant, not a knob: the verifier recomputes
/// `attn.avn` with it (`resident::model::sound::validate_exponent_rows`), so
/// changing it moves the fingerprint.
///
/// `0` is the default. `‖Wo_col‖₁` over `d_head = 64` fp8 entries at real 1B is
/// ≈1, so the worst case is within a bit of the `U` domain and the RMS error is
/// `√d_head`-better; every bit added here is a bit taken off the
/// `2|q|D + D < p` uniqueness cap, which is the constraint that has actually
/// killed a box session. Raise it only with a `q_caps_ok` margin report in hand.
pub const REQUANT_HEAD_EXTRA_FRAC: u32 = 0;

/// The Goldilocks modulus `p = 2^64 − 2^32 + 1`, as a `u128` for the uniqueness
/// arithmetic below (products `2·|q|·D` reach ~2^124).
pub const P_U128: u128 = 18_446_744_069_414_584_321u128;

#[inline]
pub fn q_mag_bits(out_frac: u32) -> u32 {
    debug_assert!(out_frac <= MAX_OUT_FRAC);
    out_frac + Q_INT_BITS
}

/// Is `v` a canonical signed integer of magnitude `< 2^bits`? (`decompose_exact_dyadic`
/// at frac 0 recovers the centered representative and bounds it.)
#[inline]
pub fn is_small_signed_int(v: B, bits: u32) -> bool {
    crate::wide::decompose_exact_dyadic::<B>(v, 0, bits).is_some()
}

/// The **uniqueness cap**: a revealed quotient must satisfy `2·|q|·D + D < p`
/// (equivalently `|q|·D + D/2 < p/2`, i.e. `|q| < (p−D)/(2·D)`) *in addition to*
/// the output-magnitude cap `|q| < 2^bits`.
///
/// Without it the field identity `q·D + rem ≡ N·2^up` has ~`2^(bits+1)·D/p`
/// integer solutions per element — the `k·p` aliases of module-doc check 5 — and
/// the prover picks which one becomes the output. With it, any two accepted
/// `(q,rem)` pairs congruent mod `p` differ by `Δ = (q−q')D + (rem−rem')` with
/// `|Δ| ≤ (|q|+|q'|)·D + D < (p−D) + D = p`, forcing `Δ = 0`.
///
/// It is a bound on `|q|·D ≈ |N·2^up|`, the SCALED NUMERATOR — so it does not
/// tighten as `D` grows (honest `q` shrinks in step). Rejects a `v` that is not a
/// canonical small signed integer at all.
#[inline]
pub fn q_ok(v: B, bits: u32, d_int: u128) -> bool {
    match crate::wide::decompose_exact_dyadic::<B>(v, 0, bits) {
        // bits ≤ 61 and d_int < 2^62 ⇒ the product is < 2^124, no u128 overflow.
        Some((_sign, mag)) => 2 * (mag as u128) * d_int + d_int < P_U128,
        None => false,
    }
}

/// The revealed-then-challenged evaluation point: squeezed from the transcript
/// AFTER the quotient/remainder reveal is absorbed, so the reconstruction is a
/// statement about the whole numerator VECTOR (Schwartz–Zippel) and not about one
/// point the prover already knew. Prover and verifier derive it identically.
pub fn post_reveal_point(transcript: &mut Transcript, n_vars: usize) -> Vec<E> {
    (0..n_vars).map(|_| challenge_goldilocks2(transcript)).collect()
}

/// The widest denominator ceiling this module will accept — `2^62 − 1`, i.e. the
/// old unconditional [`MAX_MAG_BITS`] cap.
///
/// **A caller that passes this is saying "I have no tighter bound", and that is
/// a near-vacuous statement**: it admits about half the field, so it constrains
/// `D` only enough to keep the `u128` products below finite. Every softmax
/// caller *does* have a tighter bound — `D = Σ_c exp_c` over `cols` columns with
/// `exp_c ≤ 2^out_frac_bits`, so `D ≤ cols·2^out_frac_bits`
/// ([`crate::stark::wide_exp_ext::denominator_ceiling`]) — which at the reference
/// attention shape is `2^12·2^20 = 2^32`, thirty bits tighter than this.
///
/// Grep for it to find the sites that still have not named their bound.
pub const D_MAX_LOOSE: u128 = (1u128 << MAX_MAG_BITS) - 1;

/// Denominator well-formedness: positive, **inside a ceiling the caller derives**,
/// and the field form is the integer form (they are independent inputs).
///
/// # Why the ceiling is an argument (2026-08-27)
///
/// The bound used to be the unconditional `d < 2^62`, and `2^62` admits roughly
/// half of Goldilocks. That is enough to make "integer row sum == field row sum"
/// hold, and nothing else — in particular it does **not** refuse a denominator no
/// softmax over this shape could produce. The class it leaves open has been live
/// twice: `stark::train::ext::verify_ce_grad_ext` documents an EXECUTED forgery
/// that proves with `D = 2^61` in place of the true `Σexp` and comes out with
/// every softmax probability forced to zero, and `resident::attn::sound` had the
/// same hole on the attention softmax. Both are closed today by *tying* `D` to
/// the exp values the wide-exp argument bound — one equality loop, and the
/// residency port once dropped it outright.
///
/// `max_d` is the second, independent net: `D ≤ cols·2^out_frac_bits` is a
/// property of the SHAPE, derivable by the verifier without the tie, and it
/// refuses `D = 2^61` at the requant itself. Pass
/// [`crate::stark::wide_exp_ext::denominator_ceiling`] wherever the denominator is
/// a softmax row sum; pass [`D_MAX_LOOSE`] only where no tighter bound is known,
/// and expect that to be read as a TODO.
///
/// A `max_d` at or above `2^62` is refused outright rather than clamped — a
/// caller cannot opt out of the bound by passing `u128::MAX`.
pub fn denominators_ok(d_int: &[u128], d_field: &[B], max_d: u128) -> bool {
    max_d > 0
        && max_d < (1u128 << MAX_MAG_BITS)
        && d_int.len() == d_field.len()
        && d_int
            .iter()
            .zip(d_field)
            .all(|(&d, &f)| d > 0 && d <= max_d && f == B::from(d as u64))
}

/// Absorb the reveal **and every public input of the reconstruction it
/// authorises**. The post-reveal point [`post_reveal_point`] is squeezed right
/// after this, and it should be a function of everything the reconstruction
/// `N = (q·D + rem)·2^-out_frac` depends on — not just `(q, rem)`. `d_int` is
/// absorbed in its INTEGER form (`< 2^62`, so the embedding is injective and
/// equals the checked `d_field`); `out_frac` and `n_vars` fix the scale and the
/// arity.
pub fn absorb(
    transcript: &mut Transcript,
    p: &SoftmaxRequantProofExt,
    d_int: &[u128],
    out_frac: u32,
    n_vars: usize,
) {
    let params: Vec<B> = d_int
        .iter()
        .map(|&d| B::from(d as u64))
        .chain([B::from(u64::from(out_frac)), B::from(n_vars as u64)])
        .collect();
    transcript.absorb_field_elements(&params);
    // `z`, in the SAME canonical little-endian encoding
    // `Transcript::absorb_field_element` emits, written into one buffer and
    // absorbed with a single `absorb_bytes`. Sha256 is a streaming hash — a
    // sequence of `update`s is indistinguishable from one `update` over their
    // concatenation — so this is the per-element loop's image, pinned against a
    // hand-rolled concatenation by `absorb_matches_the_hand_rolled_image`.
    //
    // It was `q ‖ rem_sign ‖ rem_mag`, THREE field elements per element (the
    // remainder's sign cost a whole 8-byte element to carry one bit), and the
    // absorb was 59.6% of the leaf. One element per element is 3x on the image
    // and a measured 2.4-2.9x on the hashing.
    let n = p.z.len();
    let mut bytes = vec![0u8; n * FE_BYTES];
    let body = |(out, e): (&mut [u8], &B)| encode_fe(e, out);
    if n >= PAR_MIN {
        bytes.par_chunks_mut(FE_BYTES).zip(p.z.par_iter()).for_each(body);
    } else {
        bytes.chunks_mut(FE_BYTES).zip(p.z.iter()).for_each(body);
    }
    transcript.absorb_bytes(&bytes);
}

/// Width of one base-field element in the transcript's canonical encoding.
pub const FE_BYTES: usize = 8 * <<B as PrimeField>::BigInt as BigInteger>::NUM_LIMBS;

/// The exact byte image `Transcript::absorb_field_element` produces for `e`
/// (canonical little-endian limbs), written into a pre-sized slice instead of a
/// freshly heap-allocated `Vec`.
#[inline]
pub fn encode_fe(e: &B, out: &mut [u8]) {
    debug_assert_eq!(out.len(), FE_BYTES);
    for (limb, dst) in e.into_bigint().as_ref().iter().zip(out.chunks_exact_mut(8)) {
        dst.copy_from_slice(&limb.to_le_bytes());
    }
}


/// Verifier: range-check every remainder `< D`, bind the revealed quotient to the
/// `attn` claim, and return the reduced numerator claim `N(point)=q(point)·D+rem(point)`.
pub fn verify_softmax_requant_ext(
    d_int: u128,
    d_field: B,
    max_d: u128,
    out_frac: u32,
    n_vars: usize,
    attn_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &SoftmaxRequantProofExt,
) -> Option<EvalClaim<E>> {
    let n = 1usize << n_vars;
    if proof.z.len() != n {
        return None;
    }
    // (1) The denominator must be a positive integer inside the caller's derived
    // ceiling, whose field form is that same integer (the two are independent
    // inputs — see the module doc). `out_frac` is public but prover-supplied:
    // bound it, or the quotient cap in (3) saturates and stops constraining `q`
    // (module doc check 6).
    if !denominators_ok(&[d_int], &[d_field], max_d) || out_frac > MAX_OUT_FRAC {
        return None;
    }
    // (2)+(5) are UNREPRESENTABLE: the verifier DERIVES `(q, rem)` from `z` by
    // round-to-nearest division, so `2|rem| ≤ D` holds by construction and `z`
    // and `z + k·p` are one field element with one decomposition.
    // (3) The derived quotient must still be a small signed integer — with an
    // unconstrained reveal, a linear system solves for any target claim.
    let q_bits = q_mag_bits(out_frac);
    let q = derive_quotients(&proof.z, q_bits, &[d_int], n.max(1))?;
    let _ = d_field; // the reconstruction is `z` itself; `d_field` is still tied to `d_int` above
    absorb(transcript, proof, &[d_int], out_frac, n_vars);
    // (4) Post-reveal challenge point.
    let rho = post_reveal_point(transcript, n_vars);

    let inv_f = lift(wide::pow2::<B>(-(out_frac as i32)));
    let q_at = eval_base_at_ext(&q, &attn_claim.point);
    if q_at * inv_f != attn_claim.value {
        return None; // the requantized output must be q·2^-f
    }
    // N = z·2^-out_frac, and the MLE is linear, so this is ONE scalar multiply
    // where the old form materialised the whole reconstruction vector first.
    let value = eval_base_at_ext(&proof.z, &rho) * inv_f;
    Some(EvalClaim { point: rho, value })
}

pub use crate::goldilocks::lift;


/// Round `n/d` (d>0) to the nearest integer, **ties toward zero** (`2r == ±d`
/// keeps the truncated quotient), without the ≤52-bit precision loss
/// `f64::round` suffers once `|n|` exceeds 2^52 (true of real-dim attention
/// numerators).
///
/// **This is protocol, not a helper.** The deployed forward, the requant prover
/// and now the VERIFIER (via [`derive_quotients`]) must all produce the same
/// quotient bit-for-bit; the device kernel (`cuda/resident_attn_ops.cu`,
/// `round_div_i128_dev`) is the same integer arithmetic. The tie direction is a
/// free choice — the old `2|rem| ≤ D` check accepted either — but under the
/// recombination reveal it is the verifier's *definition* of the decomposition,
/// so it must be the SAME choice everywhere. It lived in the prover half until
/// the reveal moved the division to the verifier.
pub fn round_div_i128(n: i128, d: i128) -> i128 {
    debug_assert!(d > 0, "denominator must be positive");
    let q = n / d; // truncates toward zero
    let r = n - q * d; // sign(r) == sign(n), |r| < d
    let two_r = 2 * r; // |2r| < 2d; callers keep d < 2^62 so this cannot overflow
    if two_r > d {
        q + 1
    } else if two_r < -d {
        q - 1
    } else {
        q
    }
}

/// The centred integer representative of a field element: the unique `x` with
/// `|x| ≤ (p−1)/2` and `x ≡ v (mod p)`. TOTAL over Goldilocks — the decode's own
/// cap is `(p−1)/2 = 2^63 − 2^31 < 2^63` — but the `Option` is kept rather than
/// unwrapped, so a field swap fails closed instead of panicking a verifier.
#[inline]
pub fn centred_i128(v: B) -> Option<i128> {
    crate::wide::decompose_exact_dyadic::<B>(v, 0, 63)
        .map(|(sign, mag)| if sign { -(mag as i128) } else { mag as i128 })
}

/// Inverse of [`centred_i128`] on `|x| < 2^64`: the field element a centred
/// integer denotes. (`x as u64` truncates above that, so a caller that can
/// reach it must bound `x` first — see the requant prover's uniqueness assert.)
#[inline]
pub fn embed_i128(x: i128) -> B {
    if x >= 0 {
        B::from(x as u64)
    } else {
        -B::from((-x) as u64)
    }
}


/// CONTROL SWITCH (`#[cfg(test)]` of this crate only; never in a
/// proof or verifier build): the derived-quotient magnitude cap of
/// [`derive_quotients`]. Default ON; only a control test turns it off, per
/// thread, and the guard restores it on exit.
#[cfg(test)]
pub mod test_switch {
    use std::cell::Cell;
    thread_local! { static CAP_OFF: Cell<bool> = const { Cell::new(false) }; }
    pub fn quotient_cap_off() -> bool {
        CAP_OFF.with(|c| c.get())
    }
    pub fn with_cap_off<R>(f: impl FnOnce() -> R) -> R {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                CAP_OFF.with(|c| c.set(false));
            }
        }
        CAP_OFF.with(|c| c.set(true));
        let _r = Reset;
        f()
    }
}


/// **Derive the quotient vector the reveal denotes**, and bound it.
///
/// `q[i] = round_div(centre(z[i]), D_row)`; the remainder is
/// `centre(z[i]) − q[i]·D_row` and never needs to be materialised, because the
/// numerator claim is a statement about `z` itself.
///
/// Returns `None` if any element fails the quotient magnitude cap
/// `|q| < 2^q_bits` — the one per-element check that survives the recombination
/// reveal, and the one that refuses the unconstrained-reveal forgery (a
/// pseudo-random `z` centres to ~2^62 and divides to a quotient far outside the
/// cap). The bound is taken in the i128 domain on the DERIVED integer, which is
/// exactly [`is_small_signed_int`] on its field form without a second decompose.
///
/// The `k·p` alias and the remainder range are not checked here because they are
/// not representable: `z` and `z + k·p` are one field element, and a
/// round-to-nearest divmod has one output.
pub fn derive_quotients(z: &[B], q_bits: u32, d_int: &[u128], cols: usize) -> Option<Vec<B>> {
    debug_assert!(q_bits < 64);
    let cap = 1i128 << q_bits;
    #[cfg(test)]
    let cap = if test_switch::quotient_cap_off() { i128::MAX } else { cap };
    let cell = |i: usize| -> Option<B> {
        let zi = centred_i128(z[i])?;
        let q = round_div_i128(zi, d_int[i / cols] as i128);
        (q.abs() < cap).then(|| embed_i128(q))
    };
    if z.len() >= PAR_MIN {
        (0..z.len()).into_par_iter().map(cell).collect()
    } else {
        (0..z.len()).map(cell).collect()
    }
}

/// Both per-element quotient caps in ONE pass: `(magnitude cap holds for all,
/// uniqueness cap holds for all)`. `q_ok` subsumes `is_small_signed_int`'s
/// decomposition, so running them as two `all()` scans decomposed every element
/// twice. Returned as a pair (rather than short-circuiting) so callers can keep
/// reporting the magnitude failure first.
pub fn q_caps_ok(q: &[B], q_bits: u32, d_int: &[u128], cols: usize) -> (bool, bool) {
    let cell = |i: usize| -> (bool, bool) {
        match crate::wide::decompose_exact_dyadic::<B>(q[i], 0, q_bits) {
            // bits ≤ 61 and d_int < 2^62 ⇒ the product is < 2^124, no u128 overflow.
            Some((_sign, mag)) => {
                let d = d_int[i / cols];
                (true, 2 * (mag as u128) * d + d < P_U128)
            }
            None => (false, false),
        }
    };
    let join = |a: (bool, bool), b: (bool, bool)| (a.0 && b.0, a.1 && b.1);
    if q.len() >= PAR_MIN {
        (0..q.len()).into_par_iter().map(cell).reduce(|| (true, true), join)
    } else {
        (0..q.len()).map(cell).fold((true, true), join)
    }
}

// `reconstruct_numerator` is GONE. It built `N[i] = (q[i]·D_row + rem[i])·2^-f`
// as a whole vector so the emitted claim could be its MLE at ρ; the reveal now
// IS that vector's pre-scale form, so the claim is `eval(z, ρ)·2^-f` — one
// scalar multiply, at both parties. It was 7.1% of the prove leaf.

/// Verifier for `prove_softmax_requant_matrix_ext`.
#[allow(clippy::too_many_arguments)]
pub fn verify_softmax_requant_matrix_ext(
    d_int: &[u128],
    d_field: &[B],
    max_d: u128,
    out_frac: u32,
    n_row_vars: usize,
    n_col_vars: usize,
    attn_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &SoftmaxRequantProofExt,
) -> Option<EvalClaim<E>> {
    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col_vars);
    if proof.z.len() != rows * cols {
        return None;
    }
    if d_int.len() != rows || d_field.len() != rows {
        return None;
    }
    // (1) Denominators: positive, inside the caller's derived ceiling, field form
    // == integer form; and `out_frac` (prover-supplied public) bounded so (3)'s
    // cap cannot saturate.
    if !denominators_ok(d_int, d_field, max_d) || out_frac > MAX_OUT_FRAC {
        return None;
    }
    // (2) the remainder range and (5) the per-row `k·p` uniqueness cap are both
    // UNREPRESENTABLE under the recombination reveal — see [`derive_quotients`].
    // (3) The DERIVED quotients must be small signed integers.
    let q_bits = q_mag_bits(out_frac);
    let q = derive_quotients(&proof.z, q_bits, d_int, cols)?;
    let _ = d_field; // tied to `d_int` by (1); the reconstruction is `z` itself
    absorb(transcript, proof, d_int, out_frac, n_row_vars + n_col_vars);
    // (4) Post-reveal challenge point for the emitted numerator claim.
    let rho = post_reveal_point(transcript, n_row_vars + n_col_vars);

    let inv_f = lift(wide::pow2::<B>(-(out_frac as i32)));
    let q_at = eval_base_at_ext(&q, &attn_claim.point);
    if q_at * inv_f != attn_claim.value {
        return None;
    }
    // N = z·2^-out_frac; the MLE is linear, so one scalar multiply replaces the
    // whole `reconstruct_numerator` vector.
    let value = eval_base_at_ext(&proof.z, &rho) * inv_f;
    Some(EvalClaim { point: rho, value })
}
/// CONTROL for the root-crate test
/// `softmax_requant_rejects_unconstrained_q_forgery` (K3FIX). The switch lives
/// under `#[cfg(test)]` of this crate only. A `z` shifted by pseudo-random
/// field elements times the row denominator (the forgery's form, all
/// `EXT_DEGREE` coordinates per row) is refused by the derived-quotient cap
/// alone: `None` with the cap, `Some` with it off.
#[cfg(test)]
mod cap_control {
    use super::*;
    use crate::goldilocks::EXT_DEGREE as K;
    use ark_ff::UniformRand;
    use ark_std::test_rng;

    #[test]
    fn the_quotient_cap_alone_refuses_a_shifted_z() {
        let (cols, rows) = (4usize, 2usize);
        let d_int: Vec<u128> = vec![900, 1300];
        let q_bits = q_mag_bits(0);
        // Honest: z = q * D with small q.
        let mut z: Vec<B> = (0..rows * cols)
            .map(|i| B::from((i as u64 + 1) * d_int[i / cols] as u64))
            .collect();
        assert!(derive_quotients(&z, q_bits, &d_int, cols).is_some(), "honest z passes the cap");
        let mut rng = test_rng();
        for r in 0..rows {
            for j in 0..K {
                z[r * cols + j] += B::rand(&mut rng) * B::from(d_int[r] as u64);
            }
        }
        assert!(
            derive_quotients(&z, q_bits, &d_int, cols).is_none(),
            "REFUSED by derive_quotients: the derived quotient exceeds the cap 2^{q_bits}"
        );
        let off = test_switch::with_cap_off(|| derive_quotients(&z, q_bits, &d_int, cols));
        assert!(off.is_some(), "CONTROL: with the cap off the shifted z passes derive_quotients");
    }
}
