//! `field_bound!` — a range check that CANNOT be silently vacuous.
//!
//! # The incident this exists for
//!
//! Four verifier-side magnitude caps in this repo were written as a literal
//! `63` or `64` while the code ran over BN254 (`p ≈ 2^254`). The field was later
//! swapped to Goldilocks (`p = 2^64 − 2^32 + 1`). Over Goldilocks every field
//! element has a u64 canonical representative and the centered representative
//! caps at `(p−1)/2 = 2^63 − 2^31`, so a `< 63` or `< 64` cap is a TOTAL
//! predicate: it accepts everything the decoder can emit. **Tightening all four
//! left the test suite byte-identical** — nothing in 934 tests could tell a
//! working range check from one that ranged over nothing.
//!
//! The lesson is not "be careful with constants". It is that a bound needs a
//! test that is DERIVED FROM THE BOUND, so that writing a vacuous one is a
//! compile-or-test failure rather than a discovery 200 commits later.
//!
//! # The pattern this macro encodes
//!
//! Established by [`crate::wide`]'s
//! `{magnitude_bound_is_effective, max_emittable_magnitude,
//! effective_magnitude_bound_ceiling, CONST_EFFECTIVE_MAGNITUDE_BOUND}`:
//!
//! 1. Take the caller's **ANALYTIC** bound — the width the surrounding argument
//!    actually needs — not the widest thing the field happens to permit.
//! 2. **Fail closed** unless the field can enforce it
//!    (`magnitude_bound_is_effective`). A bound the field cannot express must
//!    REJECT, never fall through.
//! 3. **Discharge in u128.** A comparison performed on field elements is a
//!    comparison modulo `p`; the integer domain is the only place the bound
//!    means what it says.
//! 4. Close the **alias**: `(false, m)` and `(true, p−m)` denote the same field
//!    element, and `m ∈ [p, 2^64)` aliases onto `m − p`, so canonicity
//!    ([`crate::cast::magnitude_is_canonical`]) is part of the bound, not a
//!    separate concern.
//!
//! # The measured subtlety: EFFECTIVE is not the same as STRONG
//!
//! Clamping to the field ceiling was **not** sufficient. Over Goldilocks the
//! ceiling is 62 (see [`crate::wide::CONST_EFFECTIVE_MAGNITUDE_BOUND`]) — one
//! bit under `(p−1)/2` — so a 62-bit cap still admits
//!
//! ```text
//!   2 · 2^62 / p  ≈  0.500
//! ```
//!
//! of uniformly-random field elements once the sign alias is counted. The R9
//! forgery went through as **a coin flip per row**, which for a 64-element
//! buffer is `2^-64` but for a single scalar is nothing at all. So an effective
//! bound is a *precondition*, not a *guarantee*: the macro additionally MEASURES
//! the admitted fraction and makes the caller declare a ceiling on it.
//!
//! # Usage
//!
//! ```ignore
//! field_bound! {
//!     /// One line on what the magnitude MEANS, then where the analytic width
//!     /// comes from.
//!     name: ATTN_EXP_MAG,
//!     bits: 54,
//!     fields: [Goldilocks, Fr],
//!     max_admitted_fraction: 1e-2,
//! }
//! ```
//!
//! which emits
//!
//! * `pub const ATTN_EXP_MAG_BITS: u32 = 54;` — the same name the call sites
//!   already use, so conversion is a declaration-site edit only;
//! * `pub fn attn_exp_mag_admits::<F>(mag: u64) -> bool` — fail-closed,
//!   canonicity-closed, discharged in u128;
//! * a `#[cfg(test)] mod` with **four generated gates**, one of which
//!   (`..._is_not_vacuous`) fails by construction if the bound is total over any
//!   declared field, and one of which (`..._admits_a_small_enough_fraction`)
//!   fails if the bound is effective-but-weak.
//!
//! The generated tests are ordinary `#[test]`s: they run in BOTH profiles, they
//! appear in the census, and they cost microseconds.

use ark_ff::PrimeField;

/// The number of `u64` magnitudes a `bits`-wide cap admits, as an exact integer.
///
/// `bits >= 64` saturates at `2^64` rather than overflowing — which is the point:
/// a caller asking for a 64-bit "cap" is asking for the whole u64 domain.
pub fn admitted_magnitudes(bits: u32) -> u128 {
    if bits >= 64 { 1u128 << 64 } else { 1u128 << bits }
}

/// The fraction of uniformly-random elements of `F` that a `bits`-wide magnitude
/// cap admits, counting the `(false, m)` / `(true, p−m)` sign alias.
///
/// This is the number the R9 break turned on. It is NOT `magnitude_bound_is_effective`:
/// over Goldilocks the widest EFFECTIVE bound (62) still scores ≈ 0.500 here.
///
/// Returns a value in `[0, 1]`. For fields far larger than `2^64` it is
/// astronomically small and the bound's strength comes from elsewhere.
pub fn admitted_fraction<F: PrimeField>(bits: u32) -> f64 {
    // |{v : |centered(v)| < 2^bits}| = 2*2^bits - 1, over p elements.
    let admitted = admitted_magnitudes(bits);
    let modulus = F::MODULUS;
    let limbs = modulus.as_ref();
    // p as f64 (lossy is fine; we only need a ratio to a few digits).
    let mut p = 0.0f64;
    for (i, &l) in limbs.iter().enumerate() {
        p += (l as f64) * (2f64).powi(64 * i as i32);
    }
    let num = 2.0 * (admitted as f64) - 1.0;
    (num / p).min(1.0)
}

/// The shared body every `field_bound!` predicate expands to.
///
/// Kept as a real function (not macro-inlined) so that a mutation of THIS is a
/// mutation of every bound in the repo at once — the fail-closed step in
/// particular. `field_bound_predicate_is_fail_closed` and
/// `field_bound_predicate_rejects_the_sign_alias` below are its own gates.
#[inline]
pub fn bound_admits<F: PrimeField>(bits: u32, mag: u64) -> bool {
    // (2) fail closed: a bound the field cannot enforce is not a bound.
    if !crate::wide::magnitude_bound_is_effective::<F>(bits) {
        return false;
    }
    // (4) close the alias: a non-canonical magnitude denotes a different, and
    // generally much smaller, real number than it appears to.
    if !crate::cast::magnitude_is_canonical::<F>(mag) {
        return false;
    }
    // (3) discharge in u128.
    (mag as u128) < admitted_magnitudes(bits)
}

/// Declare a verifier-side magnitude bound together with the tests that prove it
/// is a bound. See the module doc.
#[macro_export]
macro_rules! field_bound {
    (
        $(#[$meta:meta])*
        name: $name:ident,
        bits: $bits:expr,
        fields: [$($field:ty),+ $(,)?],
        max_admitted_fraction: $frac:expr,
        const_bits_ident: $bits_ident:ident,
        predicate_ident: $pred_ident:ident,
        test_mod_ident: $test_mod:ident $(,)?
    ) => {
        $(#[$meta])*
        ///
        /// Declared with [`field_bound!`]; the generated gates live in the
        /// sibling `#[cfg(test)]` module and fail if this width is vacuous or
        /// merely-effective over any field listed at the declaration site.
        pub const $bits_ident: u32 = $bits;

        #[doc = concat!("Verifier-side predicate for [`", stringify!($bits_ident), "`].")]
        ///
        /// Fail-closed, canonicity-closed, discharged in u128 — see
        /// [`crate::field_bound`].
        ///
        /// `dead_code`-allowed on purpose: several conversion sites use the
        /// CONSTANT (feeding it to `decompose_exact_dyadic`) and never call the
        /// predicate. The generated tests still run, which is the point — the
        /// gates attach to the DECLARATION, not to a call site that may not
        /// exist yet.
        #[allow(dead_code)]
        #[inline]
        pub fn $pred_ident<F: ark_ff::PrimeField>(mag: u64) -> bool {
            $crate::field_bound::bound_admits::<F>($bits_ident, mag)
        }

        #[cfg(test)]
        mod $test_mod {
            use super::*;
            #[allow(unused_imports)]
            use ark_ff::{BigInteger, PrimeField};

            /// THE GATE. A vacuous bound is a FAILING TEST, not a discovery.
            ///
            /// `magnitude_bound_is_effective` asks the FIELD whether the width
            /// can reject anything the decoder could emit. Over Goldilocks it is
            /// false for 63 and 64 — the two literals the four historical
            /// defects carried.
            #[test]
            fn bound_is_not_vacuous() {
                $(
                    assert!(
                        $crate::wide::magnitude_bound_is_effective::<$field>($bits_ident),
                        "{} = {} is VACUOUS over {}: the widest magnitude the decoder \
                         can emit is {}, which is already inside the cap, so this \
                         'range check' ranges over nothing. Pass an analytic width \
                         (or at most {}) — see src/field_bound.rs.",
                        stringify!($bits_ident),
                        $bits_ident,
                        stringify!($field),
                        $crate::wide::max_emittable_magnitude::<$field>(),
                        $crate::wide::effective_magnitude_bound_ceiling::<$field>(),
                    );
                )+
            }

            /// EFFECTIVE is not STRONG: the field ceiling (62 over Goldilocks)
            /// still admits ≈ half of all elements, which is what let the R9
            /// forgery through as a coin flip per row.
            #[test]
            fn bound_admits_a_small_enough_fraction() {
                $(
                    let f = $crate::field_bound::admitted_fraction::<$field>($bits_ident);
                    assert!(
                        f <= $frac,
                        "{} = {} admits {:.4} of uniformly-random {} elements, over the \
                         declared ceiling {:.4}. An effective-but-weak bound is a \
                         per-element coin flip; a forgery of n elements survives with \
                         probability {:.4}^n. Either tighten the analytic width or \
                         raise `max_admitted_fraction` DELIBERATELY, stating what \
                         else carries the argument.",
                        stringify!($bits_ident),
                        $bits_ident,
                        f,
                        stringify!($field),
                        $frac as f64,
                        f,
                    );
                )+
            }

            /// Feed FIELD-WRAPPING inputs: the exact boundary, the first
            /// rejected magnitude, the `(true, p−m)` sign alias, and (where the
            /// field is under `2^64`) the `m ∈ [p, 2^64)` wrap.
            #[test]
            fn bound_rejects_the_wrapping_inputs() {
                $(
                    let bits = $bits_ident;
                    assert!(bits < 64, "a 64-bit 'cap' is the whole u64 domain");
                    let last_ok = (1u64 << bits) - 1;
                    let first_bad = 1u64 << bits;

                    assert!(
                        $pred_ident::<$field>(0),
                        "{}: zero must be admitted over {}", stringify!($bits_ident), stringify!($field)
                    );
                    assert!(
                        $pred_ident::<$field>(last_ok),
                        "{}: 2^{}-1 is inside the analytic domain and must be admitted over {}",
                        stringify!($bits_ident), bits, stringify!($field)
                    );
                    assert!(
                        !$pred_ident::<$field>(first_bad),
                        "{}: 2^{} is OUTSIDE the analytic domain and must be rejected over {} \
                         (if this fires the comparison wrapped — discharge it in u128)",
                        stringify!($bits_ident), bits, stringify!($field)
                    );

                    // The sign alias: (true, m) and (false, p-m) are the same
                    // element. A verifier that skips canonicity accepts the
                    // large representative and reads a tiny real number as a
                    // huge one (or vice versa).
                    let half = <$field as PrimeField>::MODULUS_MINUS_ONE_DIV_TWO;
                    let half_limbs = half.as_ref();
                    let field_fits_u64 =
                        half_limbs.len() == 1 || half_limbs[1..].iter().all(|&l| l == 0);
                    if field_fits_u64 {
                        let alias = half_limbs[0].wrapping_add(1); // (p+1)/2 -> the negative half
                        assert!(
                            !$pred_ident::<$field>(alias),
                            "{}: the non-canonical magnitude {} (the (true, p-m) alias) must be \
                             REJECTED over {}; accepting it is the R9 encoding break",
                            stringify!($bits_ident), alias, stringify!($field)
                        );
                        assert!(
                            !$pred_ident::<$field>(u64::MAX),
                            "{}: u64::MAX is >= p over {} and aliases onto a small element; reject it",
                            stringify!($bits_ident), stringify!($field)
                        );
                    }
                )+
            }

            /// The bound must not depend on which field it is asked about
            /// SILENTLY: widening past what the field can enforce has to reject,
            /// not fall through. This is the fail-closed step, exercised at the
            /// declaration's own width.
            #[test]
            fn widening_past_the_field_ceiling_fails_closed() {
                $(
                    let ceiling = $crate::wide::effective_magnitude_bound_ceiling::<$field>();
                    // One past the ceiling is un-enforceable; the predicate body
                    // must refuse every input rather than accept every input.
                    assert!(
                        !$crate::field_bound::bound_admits::<$field>(ceiling + 1, 0),
                        "bound_admits must FAIL CLOSED at width {} over {} — a bound the field \
                         cannot express must reject, never fall through",
                        ceiling + 1, stringify!($field)
                    );
                    assert!(
                        $crate::field_bound::bound_admits::<$field>(ceiling, 0),
                        "the ceiling itself ({}) is enforceable over {} and must still admit 0",
                        ceiling, stringify!($field)
                    );
                )+
            }
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::goldilocks::Goldilocks;
    use ark_bn254::Fr;

    /// The measured subtlety, pinned: 62 is EFFECTIVE over Goldilocks and still
    /// a coin flip. This number is why `max_admitted_fraction` exists.
    #[test]
    fn the_goldilocks_field_ceiling_is_still_a_coin_flip() {
        assert!(crate::wide::magnitude_bound_is_effective::<Goldilocks>(62));
        let f = admitted_fraction::<Goldilocks>(62);
        assert!(
            (0.49..=0.51).contains(&f),
            "the field ceiling 62 admits {f} of Goldilocks — expected ~0.500, the coin flip that \
             let the R9 reveal forgery through per row"
        );
        // And one bit tighter halves it, as it must.
        let f61 = admitted_fraction::<Goldilocks>(61);
        assert!((f61 - f / 2.0).abs() < 1e-9, "61 admits {f61}, expected half of {f}");
    }

    /// The historical defect values, pinned as vacuous so nobody re-introduces
    /// them believing they are bounds.
    #[test]
    fn sixty_three_and_sixty_four_are_vacuous_over_goldilocks() {
        assert!(!crate::wide::magnitude_bound_is_effective::<Goldilocks>(63));
        assert!(!crate::wide::magnitude_bound_is_effective::<Goldilocks>(64));
        // Over BN254 63 was a genuine bound, which is exactly why the literals
        // read as correct when they were written.
        assert!(crate::wide::magnitude_bound_is_effective::<Fr>(63));
        assert!(!crate::wide::magnitude_bound_is_effective::<Fr>(64));
    }

    /// Fail-closed, executed rather than asserted-about: at a width Goldilocks
    /// cannot enforce, EVERY input is refused — including the ones a vacuous
    /// bound would wave through.
    #[test]
    fn bound_admits_fails_closed_over_goldilocks_at_63() {
        for mag in [0u64, 1, 1 << 20, (1u64 << 62) - 1, u64::MAX] {
            assert!(
                !bound_admits::<Goldilocks>(63, mag),
                "63 is un-enforceable over Goldilocks; bound_admits({mag}) must reject"
            );
        }
        // The same width over BN254 is a real bound and behaves normally.
        assert!(bound_admits::<Fr>(63, (1u64 << 62) - 1));
        assert!(!bound_admits::<Fr>(63, u64::MAX));
    }

    /// The alias closure is part of the bound. Without it a 30-bit cap accepts
    /// `p − 5` as "magnitude 5"'s twin.
    #[test]
    fn bound_admits_rejects_the_non_canonical_alias() {
        let p_minus_5 = u64::MAX - (1u64 << 32) + 1 - 5 + 1; // Goldilocks p - 5
        assert!(!crate::cast::magnitude_is_canonical::<Goldilocks>(p_minus_5));
        assert!(!bound_admits::<Goldilocks>(30, p_minus_5));
        assert!(bound_admits::<Goldilocks>(30, 5));
    }

    #[test]
    fn admitted_magnitudes_saturates_rather_than_overflowing() {
        assert_eq!(admitted_magnitudes(0), 1);
        assert_eq!(admitted_magnitudes(62), 1u128 << 62);
        assert_eq!(admitted_magnitudes(64), 1u128 << 64);
        assert_eq!(admitted_magnitudes(200), 1u128 << 64);
    }

    /// Over a field far larger than 2^64 the admitted fraction is
    /// astronomically small — which is exactly why the literal `63` read as a
    /// bound for as long as the repo was on BN254.
    #[test]
    fn admitted_fraction_is_negligible_over_bn254() {
        assert!(admitted_fraction::<Fr>(63) < 1e-57);
    }
}
