//! Fixed-point representation and bit-decomposition for wide-precision
//! values (e.g. exact field-accumulated matmul outputs, or layernorm's
//! variance) that are too wide an alphabet for the FP8 table-lookup trick
//! from M2. A value is `sign * magnitude * 2^-frac_bits` for an integer
//! magnitude `< 2^total_bits`.
//!
//! Per this prototype's established "sound but not hiding" model (the PCS
//! is non-hiding; `lookup.rs`'s `perm` is revealed outright), bit/digit
//! decomposition here is a *reveal-and-recompute* primitive, not a
//! zero-knowledge circuit: the prover reveals the bits/digits, and the
//! verifier directly checks (a) each is a valid bit/digit and (b) they
//! reconstruct the already-known scalar. No new sumcheck machinery is
//! needed for this, because -- unlike `lookup.rs`'s `values`/`outputs`,
//! which stay hidden behind a commitment -- the scalar being decomposed
//! here (e.g. a softmax denominator, a layernorm variance) is already a
//! revealed, previously-bound value by the time we get here.

use ark_ff::{Field, PrimeField};
use std::any::TypeId;

/// Signed powers of two, cached per field type. The naive form
/// (`two.inverse().unwrap().pow(...)`) costs a field INVERSION per call
/// and shows up per-element in every requantize/cast/attention witness
/// and verify path -- this table makes it a lookup. The cache is a
/// lock-free registry, not a mutex-guarded map: this runs once per
/// ELEMENT under rayon, and a shared lock on the read path serializes
/// every worker on one cache line.
pub fn pow2<F: PrimeField>(e: i32) -> F {
    const HALF: i32 = 1024;
    assert!(e.abs() < HALF, "pow2 exponent {e} outside cached range");
    static TABLES: crate::registry::Registry = crate::registry::Registry::new();
    let entry: &'static Vec<F> = TABLES.get_or_build((TypeId::of::<F>(), TypeId::of::<F>()), || {
        let mut table = vec![F::one(); (2 * HALF) as usize];
        let two = F::from(2u64);
        let inv2 = two.inverse().expect("2 invertible in a prime field");
        for k in 1..HALF {
            table[(HALF + k) as usize] = table[(HALF + k - 1) as usize] * two;
            table[(HALF - k) as usize] = table[(HALF - k + 1) as usize] * inv2;
        }
        table
    });
    entry[(HALF + e) as usize]
}

/// Decomposes `magnitude` (must be `< 2^total_bits`) into `total_bits /
/// digit_bits` little-endian digits, each `< 2^digit_bits`.
pub fn decompose_digits(magnitude: u64, total_bits: usize, digit_bits: usize) -> Vec<u64> {
    assert_eq!(total_bits % digit_bits, 0, "total_bits must be a multiple of digit_bits");
    assert!(total_bits >= 64 || magnitude < (1u64 << total_bits), "magnitude out of range");
    let num_digits = total_bits / digit_bits;
    let mask = (1u64 << digit_bits) - 1;
    (0..num_digits).map(|d| (magnitude >> (d * digit_bits)) & mask).collect()
}

pub fn recompose_digits(digits: &[u64], digit_bits: usize) -> u64 {
    digits.iter().enumerate().fold(0u64, |acc, (d, v)| acc + (v << (d * digit_bits)))
}

/// Converts a signed fixed-point value to its exact field embedding:
/// `sign * magnitude * 2^-frac_bits`.
pub fn fixed_point_to_field<F: PrimeField>(sign: bool, magnitude: u64, frac_bits: u32) -> F {
    let value = F::from(magnitude) * pow2::<F>(-(frac_bits as i32));
    if sign { -value } else { value }
}

/// Whether `x`'s canonical bigint representative lies in the centered
/// "non-negative" half. SAFE ONLY for values already known to be plain
/// small integers (e.g. after clearing any fractional/inverse scaling) --
/// NOT safe for arbitrary fractional field elements. A genuinely small
/// positive fraction like 12345/65536, once reduced mod p via a field
/// inverse, becomes an arbitrary-looking large bigint with no relation to
/// its true sign: dividing scrambles bigint ordering completely. This is
/// exactly why naive field `.sqrt()`-based rsqrt (picking between {r,-r}
/// via this check) is unsound for fractional values -- see
/// `reduce::prove_rsqrt_approx` for the correct approach.
pub fn is_centered_nonnegative<F: PrimeField>(x: F) -> bool {
    x.into_bigint() <= F::MODULUS_MINUS_ONE_DIV_TWO
}

/// Decomposes an EXACT dyadic field element into (sign, magnitude) at a
/// given fixed-point scale: requires `x == +/- magnitude * 2^-frac_bits`
/// exactly (not merely close). This is safe where `field_sign_and_abs`
/// (removed) was not: we first clear the fractional scaling by
/// multiplying by `2^frac_bits`, which turns a true small-magnitude value
/// into an actual small integer (or its negation) before ever consulting
/// centered-representation -- sign recovery on a genuine small integer is
/// valid; sign recovery on a still-fractional value is not (see above).
/// Returns `None` if the scaled value isn't small enough to plausibly be
/// the intended integer (catches a wrong/too-small `frac_bits` choice
/// rather than silently returning a garbage magnitude).
///
/// # WARNING: `max_magnitude_bits >= 64` is a NO-OP over Goldilocks
///
/// Both range tests below are u64-shaped: the `limbs[1..]` test asks whether
/// the value exceeds one 64-bit limb, and the explicit cap is guarded by
/// `max_magnitude_bits < 64`. Over a `<= 64`-bit prime (`p = 2^64 − 2^32 + 1`)
/// EVERY field element has a single-limb canonical representative, so at
/// `max_magnitude_bits >= 64` neither test can fire and
/// `decompose_exact_dyadic(x, f, 64)` ALWAYS returns `Some` — for any `x`,
/// including one that is not remotely an exact dyadic at scale `f`. Over
/// BN254 (`p ~ 2^254`) both tests are real, which is why the vacuity is easy
/// to miss.
///
/// **`63` is vacuous too.** This function returns the CENTERED
/// representative, so its magnitude is at most `(p−1)/2 = 2^63 − 2^31`; a
/// `63`-bit cap is already above every value it can emit, and `62` is the
/// first width that can reject anything over Goldilocks. Both facts are
/// pinned by `a_u64_magnitude_bounds_nothing_over_goldilocks` and
/// `decompose_exact_dyadic_cap_is_vacuous_up_to_63_bits_over_goldilocks`.
///
/// This is a PROVER-side footgun, not a soundness hole: every Goldilocks call
/// site with a `64` argument uses the result as a decode and never as a range
/// check (verifier-side range checks go through `cast::magnitude_is_canonical`
/// or an explicit `< 64` cap). But a scale bug that would surface as a clean
/// `None` over BN254 instead silently yields a pseudo-random ~2^63 magnitude
/// that then propagates. **If you want a bound over Goldilocks, pass `62` or
/// less** (or a real analytic width); if you only want the decode, say so at
/// the call site.
pub fn decompose_exact_dyadic<F: PrimeField>(x: F, frac_bits: u32, max_magnitude_bits: u32) -> Option<(bool, u64)> {
    decompose_exact_dyadic_at(x, pow2::<F>(frac_bits as i32), max_magnitude_bits)
}

/// [`decompose_exact_dyadic`] with the scaling constant `2^frac_bits` SUPPLIED
/// instead of looked up.
///
/// This is the whole body; [`decompose_exact_dyadic`] is the one-line wrapper
/// that looks the constant up, so the two cannot drift and "hoisting is
/// bit-identical" is structural rather than an argument.
///
/// # Why this exists
///
/// [`pow2`] reads a lock-free [`crate::registry::Registry`]: an ACQUIRE atomic
/// load, a walk of the entry list, an `Any::type_id` virtual call inside
/// `downcast_ref`, then the table index. All of it is loop-invariant when the
/// frac is — but LLVM **may not hoist an atomic load out of a loop**, so in a
/// per-element cast over a whole tensor it is paid once per element and cannot
/// be optimised away. MEASURED on the `master_from_shadow` cast at `2^24`
/// (min of 15 interleaved reps): 0.277 s -> 0.185 s serial and 0.062 s ->
/// 0.039 s at six threads, i.e. the lookup was a third of the pass.
///
/// Pass `pow2::<F>(frac_bits as i32)`, computed once outside the loop. Nothing
/// else about the decode changes.
pub fn decompose_exact_dyadic_at<F: PrimeField>(x: F, pow2_frac: F, max_magnitude_bits: u32) -> Option<(bool, u64)> {
    let scaled = x * pow2_frac;
    let (sign, abs_bigint) =
        if is_centered_nonnegative(scaled) { (false, scaled.into_bigint()) } else { (true, (-scaled).into_bigint()) };
    let limbs = abs_bigint.as_ref();
    // Must fit in a u64 and within the caller's declared bound.
    if limbs[1..].iter().any(|&limb| limb != 0) {
        return None;
    }
    let magnitude = limbs[0];
    if max_magnitude_bits < 64 && magnitude >= (1u64 << max_magnitude_bits) {
        return None;
    }
    Some((sign, magnitude))
}

/// The largest magnitude [`decompose_exact_dyadic`] can EMIT over `F`.
///
/// Two things cap it: the `limbs[1..]` test (so at most `u64::MAX`) and the
/// centered representation (so at most `(p−1)/2`). Over Goldilocks that is
/// `2^63 − 2^31`; over BN254 it is `u64::MAX`.
///
/// This exists so a range check can ask the FIELD what it is capable of
/// enforcing instead of hard-coding a constant that a field swap silently
/// invalidates — the `u64-bounds-vacuous-over-Goldilocks` regression class, whose
/// instances (`check_rsqrt_approx` clause 2, the three `faithful_*` table specs)
/// were all a literal `63` written for BN254 and left in place under a 64-bit
/// prime.
///
/// MUTATION: `max_emittable_magnitude_is_what_the_decode_can_actually_emit`
/// kills every viable mutant of this body. It did not always: 5 of this file's
/// 86 mutants survived the whole suite, ALL FIVE on one line — a
/// `limbs.len() > 1 &&` guard that used to precede the `any`. Three of those
/// were a missing test and are now dead. **The other two were EQUIVALENT
/// mutants, and the clause is why**: an arkworks `BigInt<N>` always has
/// `N >= 1`, and `limbs[1..]` on a one-limb slice is an EMPTY slice rather than
/// a panic, so `limbs.len() > 1` could not change the result for any field —
/// which is exactly what `>` -> `>=` and `&&` -> `||` surviving was telling us.
/// A surviving mutant sometimes means the test is missing and sometimes means
/// the clause does nothing; here it was both, so the clause is deleted rather
/// than tested. (The `else` arm indexes `limbs[0]` unconditionally anyway, so
/// nothing was ever being protected from a zero-limb field.)
pub fn max_emittable_magnitude<F: PrimeField>() -> u64 {
    let half = F::MODULUS_MINUS_ONE_DIV_TWO;
    let limbs = half.as_ref();
    if limbs[1..].iter().any(|&limb| limb != 0) { u64::MAX } else { limbs[0] }
}

/// Whether `max_magnitude_bits` can REJECT anything [`decompose_exact_dyadic`]
/// could emit over `F` — i.e. whether the bound is a bound at all.
///
/// A verifier that passes a bound this returns `false` for has written a TOTAL
/// predicate: the decode succeeds for every field element, so the "range check"
/// ranges over nothing. Every verifier-reachable magnitude bound in this repo is
/// required to be effective, and to FAIL CLOSED when it is not — see
/// [`crate::reduce::check_rsqrt_approx`] clause (2a).
pub fn magnitude_bound_is_effective<F: PrimeField>(max_magnitude_bits: u32) -> bool {
    max_magnitude_bits < 64 && max_emittable_magnitude::<F>() >= (1u64 << max_magnitude_bits)
}

/// The widest magnitude bound that is EFFECTIVE over every field this repo
/// builds over, usable in a `const` context (where `PrimeField` generics are
/// not).
///
/// Goldilocks is the tightest: its centered representative caps at
/// `2^63 − 2^31`, so `62` is the first width that can reject. A compile-time
/// `assert!(BITS < 64)` does NOT express this — it permits `63`, which is
/// exactly the value the three `faithful_*` table specs carried, and MEASURED
/// 0/50000 out-of-domain inputs reached their `SPEC_OUT_OF_DOMAIN` sentinel
/// while the correctly-sized sibling in the same file reached it 49957/50000.
/// Assert against this, or better against
/// [`MAX_EXACT_F64_MAGNITUDE_BITS`] where the spec converts the magnitude to
/// `f64`.
pub const CONST_EFFECTIVE_MAGNITUDE_BOUND: u32 = 62;

/// The widest magnitude for which `m as f64` is EXACT (f64 has a 53-bit
/// significand). A spec that decodes to a magnitude and then does
/// `magnitude as f64` states a domain no wider than this whether it says so or
/// not: past 53 bits the conversion rounds and the "independent decode" stops
/// being independent of the rounding.
pub const MAX_EXACT_F64_MAGNITUDE_BITS: u32 = 53;

/// The LOOSEST bound that is still effective over `F` (62 over Goldilocks, 63
/// over BN254).
///
/// Use it where the analytic bound is genuinely wider than what the field can
/// enforce, so that the call site says "this is the tightest net the field
/// gives me" instead of quietly writing a constant that stopped biting.
pub fn effective_magnitude_bound_ceiling<F: PrimeField>() -> u32 {
    let max_emit = max_emittable_magnitude::<F>();
    debug_assert!(max_emit > 0);
    63 - max_emit.leading_zeros()
}

// REMOVED: `verify_fixed_point_reconstruction(sign, magnitude, total_bits,
// frac_bits, claimed_value)`. It had the classic vacuous-guard shape —
// `total_bits < 64 &&` in front of the range check, then a field identity —
// so over Goldilocks (`p < 2^64`, every field element has a u64 canonical
// representative) it was a TOTAL predicate at `total_bits >= 64`: the range
// check it existed to perform was skipped, and the identity could be satisfied
// for ANY `claimed_value` by reading off that element's own representative.
// A repo-wide grep found no caller anywhere (src, examples, benches, cuda,
// docs) — its only references were its own unit test — so it was deleted
// rather than hardened: an unused verifier primitive that silently degrades to
// `true` is a trap waiting for its first caller. If a real range check is ever
// needed here, `cast::magnitude_is_canonical` / `reduce`'s
// `u64_magnitude_is_a_real_cap` are the fail-closed patterns to copy.

#[cfg(test)]
mod tests {
    use super::*;
    use ark_bn254::Fr;
    use ark_ff::{Field, PrimeField};
    use ark_std::rand::Rng;
    use ark_std::test_rng;

    #[test]
    fn digit_decompose_and_recompose_round_trip() {
        let mut rng = test_rng();
        for _ in 0..100 {
            let magnitude: u64 = rng.gen_range(0..(1u64 << 32));
            let digits = decompose_digits(magnitude, 32, 8);
            assert_eq!(digits.len(), 4);
            assert!(digits.iter().all(|d| *d < 256));
            assert_eq!(recompose_digits(&digits, 8), magnitude);
        }
    }

    // ── GPU-residency gate: the kernel-shaped decompose / recompose ────────
    //
    // The device kernels (`cuda/wide_decompose.cu`, FFI `decompose_digits_gpu` /
    // `recompose_digits_gpu`) are pure shifts + masks — no float, no field
    // arithmetic — so they port bit-exact by construction. `decompose` runs one
    // thread per (element, digit): out[e*num_digits + d] = (mag[e] >> (d*digit_bits))
    // & mask. `recompose` runs one thread per element, folding the digits back.
    // These models ARE those per-thread computations over the flat layouts the
    // kernels consume; the gate pins them to `decompose_digits` / `recompose_digits`
    // byte-for-byte over edge cases (0, u64::MAX, per-position boundaries).
    fn decompose_kernel_model(mags: &[u64], total_bits: usize, digit_bits: usize) -> Vec<u64> {
        let num_digits = total_bits / digit_bits;
        // Device masks with (digit_bits < 64 ? (1<<digit_bits)-1 : ~0) to match the
        // CPU (1u64<<digit_bits)-1 without UB at digit_bits==64.
        let mask: u64 = if digit_bits >= 64 { u64::MAX } else { (1u64 << digit_bits) - 1 };
        let mut out = vec![0u64; mags.len() * num_digits];
        for (e, &m) in mags.iter().enumerate() {
            for d in 0..num_digits {
                let sh = d * digit_bits;
                out[e * num_digits + d] = if sh >= 64 { 0 } else { (m >> sh) & mask };
            }
        }
        out
    }

    fn recompose_kernel_model(digits_flat: &[u64], num_digits: usize, digit_bits: usize) -> Vec<u64> {
        let n = digits_flat.len() / num_digits;
        (0..n)
            .map(|e| {
                let mut acc = 0u64;
                for d in 0..num_digits {
                    let sh = d * digit_bits;
                    if sh < 64 {
                        acc = acc.wrapping_add(digits_flat[e * num_digits + d] << sh);
                    }
                }
                acc
            })
            .collect()
    }

    #[test]
    fn decompose_recompose_kernel_model_matches_cpu_bit_for_bit() {
        // (total_bits, digit_bits) shapes used across the witness paths.
        for &(total_bits, digit_bits) in &[(32usize, 8usize), (64, 8), (64, 16), (48, 12)] {
            let num_digits = total_bits / digit_bits;
            // Edge cases plus a deterministic spread.
            let mut mags: Vec<u64> = vec![
                0,
                1,
                if total_bits >= 64 { u64::MAX } else { (1u64 << total_bits) - 1 },
            ];
            for k in 0..num_digits {
                // A single digit-position boundary set to its max.
                let hi = if digit_bits >= 64 { u64::MAX } else { (1u64 << digit_bits) - 1 };
                let sh = k * digit_bits;
                if sh < 64 {
                    mags.push(hi.checked_shl(sh as u32).unwrap_or(0));
                }
            }
            for s in 0..29u64 {
                let v = s.wrapping_mul(0x9E37_79B9_7F4A_7C15);
                mags.push(if total_bits >= 64 { v } else { v & ((1u64 << total_bits) - 1) });
            }

            // Oracle: per-element decompose_digits / recompose_digits.
            let oracle_flat: Vec<u64> = mags.iter().flat_map(|&m| decompose_digits(m, total_bits, digit_bits)).collect();
            let model_flat = decompose_kernel_model(&mags, total_bits, digit_bits);
            assert_eq!(model_flat, oracle_flat, "kernel decompose must equal decompose_digits (total={total_bits}, dig={digit_bits})");

            // Recompose round-trips back to the (masked) magnitudes.
            let recomposed = recompose_kernel_model(&model_flat, num_digits, digit_bits);
            let oracle_recompose: Vec<u64> = mags
                .iter()
                .map(|&m| recompose_digits(&decompose_digits(m, total_bits, digit_bits), digit_bits))
                .collect();
            assert_eq!(recomposed, oracle_recompose, "kernel recompose must equal recompose_digits");
        }
    }

    #[test]
    fn fixed_point_to_field_reconstructs_exactly() {
        let frac_bits = 16u32;
        let magnitude: u64 = 12345;
        let value: Fr = fixed_point_to_field(false, magnitude, frac_bits);
        let neg_value: Fr = fixed_point_to_field(true, magnitude, frac_bits);

        // Undo the scaling algebraically (multiply by 2^frac_bits) and
        // confirm it exactly recovers the integer magnitude -- no
        // floating point comparison, matching the exactness claims made
        // throughout this prototype (see fp8.rs's to_field tests).
        let two = Fr::from(2u64);
        let unscale = two.pow([frac_bits as u64]);
        assert_eq!(value * unscale, Fr::from(magnitude));
        assert_eq!(neg_value * unscale, -Fr::from(magnitude));
    }

    #[test]
    fn decompose_exact_dyadic_recovers_sign_and_magnitude() {
        let frac_bits = 16u32;
        let magnitude: u64 = 12345;
        let value: Fr = fixed_point_to_field(false, magnitude, frac_bits);
        let neg_value: Fr = fixed_point_to_field(true, magnitude, frac_bits);

        assert_eq!(decompose_exact_dyadic(value, frac_bits, 32), Some((false, magnitude)));
        assert_eq!(decompose_exact_dyadic(neg_value, frac_bits, 32), Some((true, magnitude)));
    }

    #[test]
    fn decompose_exact_dyadic_rejects_magnitude_over_declared_bound() {
        let frac_bits = 16u32;
        let magnitude: u64 = 500;
        let value: Fr = fixed_point_to_field(false, magnitude, frac_bits);
        // 500 doesn't fit in 8 bits (max 255).
        assert_eq!(decompose_exact_dyadic(value, frac_bits, 8), None);
        assert_eq!(decompose_exact_dyadic(value, frac_bits, 16), Some((false, magnitude)));
    }

    #[test]
    fn naive_centered_sign_check_on_a_still_fractional_value_is_unreliable() {
        // The bug this module's design specifically avoids: a genuinely
        // small POSITIVE fraction, left un-scaled (i.e. still carrying its
        // 2^-frac_bits factor), does NOT reliably land in the
        // "centered-non-negative" half of the field -- dividing scrambles
        // bigint ordering. This is exactly why `is_centered_nonnegative`
        // is private and only ever called internally *after* clearing the
        // fractional scale in `decompose_exact_dyadic`.
        let frac_bits = 16u32;
        let value: Fr = fixed_point_to_field(false, 12345, frac_bits); // a small positive fraction
        let naive_bigint_check = value.into_bigint() <= Fr::MODULUS_MINUS_ONE_DIV_TWO;
        // We don't assert a specific outcome (it depends on the field's
        // modulus) -- the point is this raw bigint comparison is NOT a
        // trustworthy sign check for a fractional value, unlike
        // `decompose_exact_dyadic`'s scaled-first approach, which always
        // correctly reports non-negative here:
        let _ = naive_bigint_check;
        assert_eq!(decompose_exact_dyadic(value, frac_bits, 32), Some((false, 12345)));
    }

    #[test]
    fn cached_pow2_matches_naive_computation() {
        use ark_ff::Field;
        let two = Fr::from(2u64);
        let inv2 = two.inverse().unwrap();
        for e in [-1023i32, -100, -9, -1, 0, 1, 9, 48, 100, 1023] {
            let naive = if e >= 0 { two.pow([e as u64]) } else { inv2.pow([(-e) as u64]) };
            assert_eq!(pow2::<Fr>(e), naive, "e={e}");
        }
    }

    /// Why `verify_fixed_point_reconstruction` was DELETED rather than
    /// hardened, pinned as a standalone field fact so nobody re-derives the
    /// same shape by hand and believes the bound: over Goldilocks a u64
    /// magnitude caps nothing, because every field element already has one.
    /// The removed predicate skipped its range check at `total_bits >= 64`
    /// and then accepted the bare reconstruction identity, which any element
    /// satisfies against its own representative.
    ///
    /// The identical fact is what makes [`decompose_exact_dyadic`]'s
    /// `max_magnitude_bits = 64` a no-op — see its doc warning.
    #[test]
    fn a_u64_magnitude_bounds_nothing_over_goldilocks() {
        use crate::goldilocks::Goldilocks as Gl;
        let frac_bits = 16u32;
        // An arbitrary "huge" field element — nothing like a 16.16 fixed point.
        let claimed: Gl = Gl::from(0xDEAD_BEEF_CAFE_1234u64);
        let (sign, mag) = decompose_exact_dyadic::<Gl>(claimed, frac_bits, 64)
            .expect("the 64-bit cap is vacuous over Goldilocks: this ALWAYS returns Some");
        // The reconstruction identity holds — and certifies nothing, because
        // the "bounded" magnitude is field-sized.
        assert_eq!(fixed_point_to_field::<Gl>(sign, mag, frac_bits), claimed);
        assert!(mag > (1u64 << 62), "the 'bounded' magnitude is field-sized: {mag}");

        // Contrast: over BN254 a u64 magnitude IS a real cap, so an element
        // that is not an exact 16.16 dyadic is correctly REJECTED.
        assert_eq!(decompose_exact_dyadic::<Fr>(Fr::from(0xDEAD_BEEF_CAFE_1234u64), frac_bits, 64), None);
    }

    /// Where the cap starts biting over Goldilocks — and it is NOT at 63.
    /// `decompose_exact_dyadic` returns the CENTERED representative, whose
    /// magnitude is at most `(p−1)/2 = 2^63 − 2^31`; a `63`-bit cap is
    /// therefore just as vacuous as a `64`-bit one, and `62` is the first
    /// width that can reject anything. Several call sites pass `63` in the
    /// belief that it bounds something — it does not.
    #[test]
    fn decompose_exact_dyadic_cap_is_vacuous_up_to_63_bits_over_goldilocks() {
        use crate::goldilocks::Goldilocks as Gl;
        use ark_ff::PrimeField;
        let frac_bits = 16u32;
        let claimed: Gl = Gl::from(0xDEAD_BEEF_CAFE_1234u64);
        // Every centered magnitude is < 2^63, so a 63-bit cap can never fire.
        let half = <Gl as PrimeField>::MODULUS_MINUS_ONE_DIV_TWO.0[0];
        assert!(half < (1u64 << 63), "(p-1)/2 = {half} is already under a 63-bit cap");
        assert!(decompose_exact_dyadic::<Gl>(claimed, frac_bits, 63).is_some());
        // 62 is the first width that bites for this element (|mag| ~ 2^62.02).
        assert_eq!(decompose_exact_dyadic::<Gl>(claimed, frac_bits, 62), None);
        // And an honest small value at the same cap round-trips.
        let honest: Gl = fixed_point_to_field(true, 12345, frac_bits);
        assert_eq!(decompose_exact_dyadic::<Gl>(honest, frac_bits, 62), Some((true, 12345)));
    }

    /// **`max_emittable_magnitude` must return what the decode can ACTUALLY
    /// emit — over each field, and not one bit more or less.**
    ///
    /// This is the gate for the five survivors of this file's first mutation
    /// run (86 mutants, 81 caught), all of them in that one function. Nothing in
    /// the suite named it: `magnitude_bound_is_effective`, its only tested
    /// caller, compares the result against `1 << bits` and so cannot see the
    /// difference between `u64::MAX` and any other value at or above the bound
    /// being asked about. That is why an INEQUALITY test is not enough and this
    /// one pins the value.
    ///
    /// It is written as a round trip rather than as two constants because the
    /// function's whole reason to exist is that a hard-coded constant does not
    /// survive a field swap (GATE_DISCIPLINE.md §2). So each field asserts
    /// three things: the value, that the decode REACHES it, and — the part a
    /// constant cannot state — that nothing exceeds it.
    #[test]
    fn max_emittable_magnitude_is_what_the_decode_can_actually_emit() {
        use crate::goldilocks::Goldilocks as Gl;

        // ── Goldilocks: one limb, so the cap is the CENTERED representative.
        let gl_max = max_emittable_magnitude::<Gl>();
        assert_eq!(gl_max, (1u64 << 63) - (1u64 << 31), "(p-1)/2 over Goldilocks");
        // REACHED: the element (p-1)/2 is the largest centered-nonnegative one,
        // and its negation is the largest centered-negative one.
        assert_eq!(decompose_exact_dyadic::<Gl>(Gl::from(gl_max), 0, 64), Some((false, gl_max)));
        assert_eq!(decompose_exact_dyadic::<Gl>(-Gl::from(gl_max), 0, 64), Some((true, gl_max)));
        // NOT EXCEEDED: a cap of exactly `gl_max.ilog2() + 1` bits admits every
        // element of the field, which is the vacuity `magnitude_bound_is_effective`
        // exists to report. If `max_emittable_magnitude` ever returned something
        // LARGER than the truth, this pair would flip.
        assert!(!magnitude_bound_is_effective::<Gl>(63), "2^63 > (p-1)/2, so 63 bites nothing");
        assert!(magnitude_bound_is_effective::<Gl>(62), "62 is the first width that can reject");

        // ── BN254: four limbs, and the cap is the `limbs[1..]` test rather than
        // the field. THIS ARM IS THE ONE THAT DISCRIMINATES. Every mutant that
        // makes the multi-limb branch fall through to `limbs[0]` returns
        // 0xA1F0FAC9F8000000 here, which is a perfectly plausible-looking u64
        // and is not `u64::MAX`.
        assert_eq!(max_emittable_magnitude::<Fr>(), u64::MAX, "a u64 magnitude is the binding cap over BN254");
        // REACHED, and by the same round trip: `u64::MAX` decodes, and it is the
        // widest thing that does, because the next value up needs a second limb.
        assert_eq!(decompose_exact_dyadic::<Fr>(Fr::from(u64::MAX), 0, 64), Some((false, u64::MAX)));
        assert_eq!(decompose_exact_dyadic::<Fr>(Fr::from(u64::MAX) + Fr::from(1u64), 0, 64), None);
        // And the guard the whole thing feeds agrees at the boundary.
        assert!(magnitude_bound_is_effective::<Fr>(63));
        assert!(!magnitude_bound_is_effective::<Fr>(64), "64 cannot reject: the decode's own cap is 64 bits");
    }
}
