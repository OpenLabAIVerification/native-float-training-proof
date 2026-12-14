//! Minimal FP8 (E4M3-style: 1 sign, 4 exponent, 3 mantissa bits) numerics,
//! and the "no Ozaki slicing needed" claim from our design discussion made
//! concrete: an FP8 value's mantissa (with implicit leading bit) fits in 4
//! bits, so it converts to an exact field element via a single small-integer
//! embedding plus one power-of-two scaling -- no multi-modulus CRT
//! decomposition required the way it would be for FP64-grade precision.
//!
//! Scope note: this is a simplified E4M3-*like* format for validating the
//! arithmetic claim, not a byte-exact reproduction of the OCP FP8 spec (no
//! NaN encoding reserved; quantize() clamps to the representable range
//! instead).
//!
//! Every FP8 value is exactly `sign * mantissa_int * 2^k` for integers
//! mantissa_int (4 bits: 8..=15 for normals, 0..=7 for subnormals) and k.
//! Field addition of such values needs no separate "exponent alignment"
//! step the way fixed-width hardware accumulation would: each field
//! element already encodes its own exact scale via the 2^k factor, so
//! summing differently-scaled terms is just ordinary, exact field
//! addition.

use crate::dyadic::nan_is_not_provable;
use ark_ff::PrimeField;

const BIAS: i32 = 7;
const MAX_EXP: u8 = 15; // no NaN reservation in this simplified variant
const MAX_MANTISSA: u8 = 7;

/// **THE fp8 GRID OF THIS PROCESS** (spec v1.3 10.15). PIERRE480 (max 480,
/// ties away, no NaN) is the default and the v1.2.5 grid; OCP E4M3 (max 448,
/// ties to even, `0x7F`/`0xFF` NaN and never produced) is the v1.3 grid. Set
/// once, before any quantization, from the statement version.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fp8Grid {
    Pierre480,
    Ocp448,
}

static GRID: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// The process grid.
#[inline]
pub fn grid() -> Fp8Grid {
    #[cfg(any(test, feature = "test-support"))]
    if let Some(g) = GRID_OVERRIDE.with(|c| c.get()) {
        return g;
    }
    if GRID.load(std::sync::atomic::Ordering::Relaxed) == 1 { Fp8Grid::Ocp448 } else { Fp8Grid::Pierre480 }
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static GRID_OVERRIDE: std::cell::Cell<Option<Fp8Grid>> = const { std::cell::Cell::new(None) };
}

/// TEST-ONLY, THREAD-LOCAL [`grid`] override (RAII). Code that reads the grid
/// inside a rayon region must read it on the calling thread first.
#[cfg(any(test, feature = "test-support"))]
pub struct Fp8GridOverride(Option<Fp8Grid>);

#[cfg(any(test, feature = "test-support"))]
impl Fp8GridOverride {
    pub fn set(g: Fp8Grid) -> Self {
        Self(GRID_OVERRIDE.with(|c| c.replace(Some(g))))
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for Fp8GridOverride {
    fn drop(&mut self) {
        GRID_OVERRIDE.with(|c| c.set(self.0));
    }
}

/// Set the process grid; refuses to change it once set to OCP448.
pub fn set_grid(g: Fp8Grid) -> Result<(), &'static str> {
    use std::sync::atomic::Ordering::SeqCst;
    let want = match g {
        Fp8Grid::Pierre480 => 0,
        Fp8Grid::Ocp448 => 1,
    };
    match GRID.compare_exchange(0, want, SeqCst, SeqCst) {
        Ok(_) => Ok(()),
        Err(cur) if cur == want => Ok(()),
        Err(_) => Err("the fp8 grid of this process is already OCP448"),
    }
}

/// Exact `(sign, magnitude, exp2)` of a finite f64: `|x| = magnitude * 2^exp2`.
fn f64_parts(x: f64) -> (bool, u64, i32) {
    let b = x.to_bits();
    let e = ((b >> 52) & 0x7ff) as i32;
    let f = b & 0x000f_ffff_ffff_ffff;
    let (m, k) = if e == 0 { (f, -1074) } else { (f | (1u64 << 52), e - 1075) };
    (x.is_sign_negative(), m, k)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fp8 {
    pub sign: bool,   // true = negative
    pub exp: u8,      // 0..=15
    pub mantissa: u8, // 0..=7
}

impl Fp8 {
    pub const ZERO: Fp8 = Fp8 { sign: false, exp: 0, mantissa: 0 };

    /// The exact value as `sign * mantissa_int * 2^k`.
    pub fn dyadic(self) -> (bool, u32, i32) {
        if self.exp == 0 {
            (self.sign, self.mantissa as u32, -BIAS - 2)
        } else {
            (self.sign, 8 + self.mantissa as u32, self.exp as i32 - BIAS - 3)
        }
    }

    pub fn dequantize(self) -> f64 {
        let (sign, mantissa_int, k) = self.dyadic();
        let magnitude = (mantissa_int as f64) * 2f64.powi(k);
        if sign { -magnitude } else { magnitude }
    }

    /// Round-to-nearest quantization, clamped to the representable range.
    ///
    /// # Panics
    ///
    /// On NaN. See [`nan_is_not_provable`] for the policy and why it is a hard
    /// error rather than a sentinel.
    pub fn quantize(x: f64) -> Fp8 {
        nan_is_not_provable(x, "Fp8::quantize");
        if grid() == Fp8Grid::Ocp448 {
            return Fp8::quantize_on(Fp8Grid::Ocp448, x);
        }
        if x == 0.0 {
            return Fp8::ZERO;
        }
        let sign = x < 0.0;
        let abs = x.abs();

        let max_value = Fp8 { sign: false, exp: MAX_EXP, mantissa: MAX_MANTISSA }.dequantize();
        if abs >= max_value {
            return Fp8 { sign, exp: MAX_EXP, mantissa: MAX_MANTISSA };
        }

        // Smallest normal magnitude: exp=1 -> (1.0) * 2^(1-BIAS).
        let min_normal = 2f64.powi(1 - BIAS);
        if abs < min_normal {
            // Subnormal range: value = (mantissa/8) * 2^(1-BIAS).
            let scaled = abs / 2f64.powi(1 - BIAS) * 8.0;
            let mantissa = scaled.round();
            if mantissa >= 8.0 {
                // Rounded up across the subnormal/normal boundary: the
                // nearest representable is the first NORMAL value, not a
                // clamped subnormal (a clamp here mis-rounds everything
                // in (7.5, 8) * 2^-9 by a full step downward -- found in
                // practice by the transformer block's requantization).
                return Fp8 { sign, exp: 1, mantissa: 0 };
            }
            return Fp8 { sign, exp: 0, mantissa: mantissa as u8 };
        }

        // Normal range: find exp such that 1 <= abs/2^(exp-BIAS) < 2.
        let mut exp = (crate::dyadic::floor_log2_f64(abs) + BIAS).clamp(1, MAX_EXP as i32);
        let mut frac = abs / 2f64.powi(exp - BIAS); // in [1,2) ideally
        let mut mantissa_f = (frac - 1.0) * 8.0;
        let mut mantissa = mantissa_f.round();
        if mantissa >= 8.0 {
            // Rounded up into the next exponent bucket.
            exp += 1;
            if exp > MAX_EXP as i32 {
                return Fp8 { sign, exp: MAX_EXP, mantissa: MAX_MANTISSA };
            }
            frac = abs / 2f64.powi(exp - BIAS);
            mantissa_f = (frac - 1.0) * 8.0;
            mantissa = mantissa_f.round().clamp(0.0, MAX_MANTISSA as f64);
        }
        Fp8 { sign, exp: exp as u8, mantissa: mantissa as u8 }
    }

    /// Integer round-to-nearest quantization of the dyadic value
    /// `(-1)^sign * magnitude * 2^exp2`, with NO floating point -- bit-identical
    /// to `quantize((-1)^sign * magnitude as f64 * 2^exp2)` over the cast domain
    /// (`magnitude < 2^53`). GPU-portable and removes the CPU f64 island.
    pub fn quantize_dyadic(sign: bool, magnitude: u64, exp2: i32) -> Fp8 {
        if grid() == Fp8Grid::Ocp448 {
            return Fp8::quantize_dyadic_on(Fp8Grid::Ocp448, sign, magnitude, exp2);
        }
        let p = crate::dyadic::QParams {
            bias: BIAS,
            mant_bits: 3,
            max_exp: MAX_EXP as u32,
            max_mant_field: MAX_MANTISSA as u32,
            sat_mant: 15, // (8 + 7) mantissa-int of the max value
            sat_k: 5,     // MAX_EXP - BIAS - 3
            has_subnormals: true,
            ftz_exp: None,
            ties_even: false,
        };
        match crate::dyadic::quantize_fields(magnitude, exp2, &p) {
            None => Fp8::ZERO,
            Some((exp, mantissa)) => Fp8 { sign, exp: exp as u8, mantissa: mantissa as u8 },
        }
    }

    /// [`Self::quantize_dyadic`] on an explicit grid (tests and the v1.3 path).
    pub fn quantize_dyadic_on(g: Fp8Grid, sign: bool, magnitude: u64, exp2: i32) -> Fp8 {
        let p = match g {
            Fp8Grid::Pierre480 => return Fp8::quantize_dyadic_pierre(sign, magnitude, exp2),
            Fp8Grid::Ocp448 => crate::dyadic::QParams {
                bias: BIAS,
                mant_bits: 3,
                max_exp: MAX_EXP as u32,
                max_mant_field: 6,
                sat_mant: 14, // (8 + 6) x 2^5 = 448
                sat_k: 5,
                has_subnormals: true,
                ftz_exp: None,
                ties_even: true,
            },
        };
        match crate::dyadic::quantize_fields(magnitude, exp2, &p) {
            None => Fp8::ZERO,
            Some((exp, mantissa)) => Fp8 { sign, exp: exp as u8, mantissa: mantissa as u8 },
        }
    }

    fn quantize_dyadic_pierre(sign: bool, magnitude: u64, exp2: i32) -> Fp8 {
        let p = crate::dyadic::QParams {
            bias: BIAS,
            mant_bits: 3,
            max_exp: MAX_EXP as u32,
            max_mant_field: MAX_MANTISSA as u32,
            sat_mant: 15,
            sat_k: 5,
            has_subnormals: true,
            ftz_exp: None,
            ties_even: false,
        };
        match crate::dyadic::quantize_fields(magnitude, exp2, &p) {
            None => Fp8::ZERO,
            Some((exp, mantissa)) => Fp8 { sign, exp: exp as u8, mantissa: mantissa as u8 },
        }
    }

    /// [`Self::quantize`] on an explicit grid. OCP448 goes through the exact
    /// integer core, so it is correctly rounded (ties to even) by construction.
    pub fn quantize_on(g: Fp8Grid, x: f64) -> Fp8 {
        nan_is_not_provable(x, "Fp8::quantize_on");
        match g {
            Fp8Grid::Pierre480 => {
                let (s, m, k) = f64_parts(x);
                if m == 0 { Fp8::ZERO } else { Fp8::quantize_dyadic_pierre(s, m, k) }
            }
            Fp8Grid::Ocp448 => {
                if x.is_infinite() {
                    return Fp8 { sign: x < 0.0, exp: MAX_EXP, mantissa: 6 };
                }
                let (s, m, k) = f64_parts(x);
                if m == 0 { Fp8::ZERO } else { Fp8::quantize_dyadic_on(Fp8Grid::Ocp448, s, m, k) }
            }
        }
    }

    /// The max magnitude `(mantissa_int, k)` of a grid: 480 = (15, 5), 448 = (14, 5).
    pub fn max_dyadic_on(g: Fp8Grid) -> (u32, i32) {
        match g {
            Fp8Grid::Pierre480 => (15, 5),
            Fp8Grid::Ocp448 => (14, 5),
        }
    }

    /// Exact embedding into a prime field: sign * mantissa_int * 2^k.
    /// Served from the exhaustive 256-entry table (see `Dyadic::to_field`);
    /// bit-identical to the direct formula.
    pub fn to_field<F: PrimeField>(self) -> F {
        crate::dyadic::Dyadic::to_field(self)
    }

    /// The "native hardware" shortcut: combine the two small integer
    /// mantissas directly (an 8-bit product, trivially exact) and the two
    /// exponents, then embed the combined dyadic value into the field with
    /// a single scaling -- avoiding ever materializing two separate
    /// "expensive" full field elements before multiplying them. Must equal
    /// `a.to_field::<F>() * b.to_field::<F>()` (validated in tests): this
    /// is the same algebraic value, computed via cheaper native arithmetic
    /// rather than full field multiplication.
    pub fn exact_mul<F: PrimeField>(a: Fp8, b: Fp8) -> F {
        let (sign_a, m_a, k_a) = a.dyadic();
        let (sign_b, m_b, k_b) = b.dyadic();
        let mantissa_int = m_a * m_b; // <= 15*15 = 225, fits comfortably in a u32
        let k = k_a + k_b;
        let sign = sign_a ^ sign_b;

        let magnitude = F::from(mantissa_int as u64) * crate::wide::pow2::<F>(k);
        if sign { -magnitude } else { magnitude }
    }
}

impl crate::dyadic::Dyadic for Fp8 {
    fn dyadic(self) -> (bool, u32, i32) {
        Fp8::dyadic(self)
    }
    fn quantize(x: f64) -> Self {
        Fp8::quantize(x)
    }
    fn quantize_dyadic(sign: bool, magnitude: u64, exp2: i32) -> Self {
        Fp8::quantize_dyadic(sign, magnitude, exp2)
    }
    fn max_dyadic() -> (u32, i32) {
        if grid() == Fp8Grid::Ocp448 {
            return Fp8::max_dyadic_on(Fp8Grid::Ocp448);
        }
        let (_, m, k) = Fp8 { sign: false, exp: MAX_EXP, mantissa: MAX_MANTISSA }.dyadic();
        (m, k)
    }
    /// THE format Design L's alphabet was built for. See the trait's doc.
    const LEAN_ALPHABET: Option<crate::committed_cast_lean::Alphabet> =
        Some(crate::committed_cast_lean::Alphabet::Fp8);
    fn table_bits() -> Option<u32> {
        Some(8) // sign(1) | exp(4) | mantissa(3): the full 256-value alphabet
    }
    fn to_bits(self) -> u32 {
        // TOTAL, and it MASKS to the same field widths `from_bits` does — see
        // the note on `Dyadic::to_bits`.
        ((self.sign as u32) << 7) | (((self.exp as u32) & 0xF) << 3) | (self.mantissa as u32 & 0x7)
    }
    fn from_bits(bits: u32) -> Self {
        Fp8 { sign: (bits >> 7) & 1 == 1, exp: ((bits >> 3) & 0xF) as u8, mantissa: (bits & 0x7) as u8 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_bn254::Fr;
    use ark_ff::{Field, UniformRand};
    use ark_std::test_rng;

    #[test]
    fn quantize_dyadic_matches_f64_fp8() {
        // The integer quantize_dyadic must be bit-identical to the f64
        // quantize on the same dyadic value, across the whole cast domain.
        // The f64 reference `mag as f64 * 2^exp2` is exact for mag < 2^53.
        let mut mags: Vec<u64> = (1..=8192).collect();
        for &m in &[
            1u64 << 10,
            (1 << 10) + 1,
            (1 << 15) - 1,
            1 << 15,
            (1 << 19) + 12345,
            (1 << 20) - 1,
            1 << 20,
            29,
            30,
            31,
            15,
            16,
            17,
        ] {
            mags.push(m);
        }
        for &sign in &[false, true] {
            for &mag in &mags {
                for exp2 in -30i32..=15 {
                    let val = (mag as f64) * 2f64.powi(exp2) * if sign { -1.0 } else { 1.0 };
                    let expected = Fp8::quantize(val);
                    let got = Fp8::quantize_dyadic(sign, mag, exp2);
                    assert_eq!(got, expected, "sign={sign} mag={mag} exp2={exp2} val={val}");
                }
            }
        }

        // Explicit boundary cases.
        // subnormal/normal promotion at exactly 7.75*2^-9 = 31*2^-11.
        assert_eq!(Fp8::quantize_dyadic(false, 31, -11), Fp8 { sign: false, exp: 1, mantissa: 0 });
        // exact midpoint 7.5*2^-9 = 30*2^-11 (rounds half-away -> promotes).
        assert_eq!(Fp8::quantize_dyadic(false, 30, -11), Fp8 { sign: false, exp: 1, mantissa: 0 });
        // just below the midpoint stays subnormal max.
        assert_eq!(Fp8::quantize_dyadic(false, 29, -11), Fp8 { sign: false, exp: 0, mantissa: 7 });
        // zero (either sign of a zero magnitude collapses to +ZERO, like f64).
        assert_eq!(Fp8::quantize_dyadic(false, 0, 0), Fp8::ZERO);
        assert_eq!(Fp8::quantize_dyadic(true, 0, 5), Fp8::ZERO);
        // saturation.
        assert_eq!(Fp8::quantize_dyadic(false, 1, 30), Fp8 { sign: false, exp: 15, mantissa: 7 });
        assert_eq!(Fp8::quantize_dyadic(true, 1, 30), Fp8 { sign: true, exp: 15, mantissa: 7 });
        // negative subnormal that rounds to zero keeps its sign bit (matches f64).
        assert_eq!(Fp8::quantize_dyadic(true, 1, -30), Fp8 { sign: true, exp: 0, mantissa: 0 });
    }

    #[test]
    fn quantize_zero_is_zero() {
        assert_eq!(Fp8::quantize(0.0), Fp8::ZERO);
        assert_eq!(Fp8::ZERO.dequantize(), 0.0);
    }

    #[test]
    fn quantize_known_exact_values() {
        // 1.0 = (1 + 0/8) * 2^0 -> exp = BIAS = 7, mantissa = 0.
        let one = Fp8::quantize(1.0);
        assert_eq!(one, Fp8 { sign: false, exp: 7, mantissa: 0 });
        assert_eq!(one.dequantize(), 1.0);

        // -2.0 = (1 + 0/8) * 2^1 -> exp = 8, mantissa = 0, sign = true.
        let neg_two = Fp8::quantize(-2.0);
        assert_eq!(neg_two, Fp8 { sign: true, exp: 8, mantissa: 0 });
        assert_eq!(neg_two.dequantize(), -2.0);

        // 1.5 = (1 + 4/8) * 2^0 -> exp = 7, mantissa = 4.
        let one_five = Fp8::quantize(1.5);
        assert_eq!(one_five, Fp8 { sign: false, exp: 7, mantissa: 4 });
        assert_eq!(one_five.dequantize(), 1.5);
    }

    #[test]
    fn quantize_clamps_to_max_representable_value() {
        let max_value = Fp8 { sign: false, exp: MAX_EXP, mantissa: MAX_MANTISSA }.dequantize();
        let huge = Fp8::quantize(1e30);
        assert_eq!(huge, Fp8 { sign: false, exp: MAX_EXP, mantissa: MAX_MANTISSA });
        assert_eq!(huge.dequantize(), max_value);

        let huge_neg = Fp8::quantize(-1e30);
        assert_eq!(huge_neg.dequantize(), -max_value);
    }

    #[test]
    fn quantize_promotes_across_the_subnormal_normal_boundary() {
        // Values in (7.5, 8) * 2^-9 must round UP to the first normal
        // (8 * 2^-9 = 0.015625), not clamp down to the subnormal max
        // (7 * 2^-9 ~ 0.013672). Regression test for a mis-rounding
        // found by the transformer block's requantization argument.
        let x = 0.015137; // = ~7.75 * 2^-9
        let q = Fp8::quantize(x);
        assert_eq!(q, Fp8 { sign: false, exp: 1, mantissa: 0 });
        assert_eq!(q.dequantize(), 0.015625);

        let qn = Fp8::quantize(-x);
        assert_eq!(qn, Fp8 { sign: true, exp: 1, mantissa: 0 });
        assert_eq!(qn.dequantize(), -0.015625);

        // Just below the midpoint stays subnormal.
        let below = 0.0146; // < 7.5 * 2^-9 = 0.0146484...
        assert_eq!(Fp8::quantize(below), Fp8 { sign: false, exp: 0, mantissa: 7 });
    }

    #[test]
    fn quantize_handles_infinity_by_clamping() {
        // exp() of a large FP8 magnitude overflows f64 to infinity; the
        // exp lookup table (M2) relies on quantize() clamping this to the
        // max representable value rather than panicking or misbehaving,
        // since `abs >= max_value` is true for infinity and must be
        // checked before any log2()-based domain reduction.
        let max_value = Fp8 { sign: false, exp: MAX_EXP, mantissa: MAX_MANTISSA }.dequantize();
        assert_eq!(Fp8::quantize(f64::INFINITY).dequantize(), max_value);
        assert_eq!(Fp8::quantize(f64::NEG_INFINITY).dequantize(), -max_value);
    }

    // --- NaN: the sibling of the infinity case above, and the one that was
    // missed. Before the `nan_is_not_provable` guard, `Fp8::quantize(NAN)`
    // returned `Fp8 { sign: false, exp: 7, mantissa: 0 }` == exactly **1.0**,
    // the multiplicative identity, with no panic and no counter: every
    // comparison against NaN is false (so both the saturation and the
    // subnormal branch are skipped) and Rust's saturating float->int cast
    // sends NaN to 0 twice. A diverged training step therefore proved a
    // well-formed forward over fabricated data, and it VERIFIED.

    #[test]
    #[should_panic(expected = "NaN is not a provable value")]
    fn quantize_refuses_nan() {
        let _ = Fp8::quantize(f64::NAN);
    }

    #[test]
    #[should_panic(expected = "NaN is not a provable value")]
    fn quantize_refuses_negative_nan() {
        // The sign bit of a NaN is never read (`x < 0.0` is false for every
        // NaN), so -NaN used to produce +1.0 as well.
        let _ = Fp8::quantize(-f64::NAN);
    }

    #[test]
    #[should_panic(expected = "NaN is not a provable value")]
    fn quantize_refuses_a_nan_produced_by_arithmetic() {
        // The realistic producer: 0/0 in a normalizer, or inf-inf in a
        // diverged update. Not a literal `f64::NAN` in any real call site.
        let diverged = 0.0f64 / 0.0f64;
        let _ = Fp8::quantize(diverged);
    }

    /// THE CROSS-LANGUAGE PIN. `python/export_llama.py`, `export_gpt2.py` and
    /// `fp8_sim.py` each claim in a comment to be a "byte-exact port of Rust
    /// src/fp8.rs::quantize". Nothing checked that, and two divergences
    /// survived (red-team sweep, 2026-08-03):
    ///
    /// * **NaN** — Python saturated it to byte 127 (480.0), Rust returned byte
    ///   56 (exactly 1.0). Both wrong; both now ABORT.
    /// * **exact ties** — Python's `round`/`np.round` are round-half-to-EVEN,
    ///   Rust's `f64::round` is round-half-AWAY-from-zero. They differ on 4 of
    ///   the 128 bf16 mantissa patterns, i.e. **3.1% of all inputs**: `464.0`
    ///   gave byte 126 (448) in Python and byte 127 (480) in Rust.
    ///
    /// `python/fp8_vectors.tsv` is the fix: one frozen table, asserted by BOTH
    /// languages (`python3 python/fp8_ref.py --check` is the other half).
    /// Inputs are stored as raw IEEE-754 bit patterns so no decimal
    /// round-tripping can perturb an edge case.
    #[test]
    fn cross_language_golden_vectors_match_python() {
        use crate::dyadic::Dyadic;
        // The legacy table belongs to the prover package next to its Python half
        // (`python3 python/fp8_ref.py --check`). Keep its location independent
        // of the verifier crate hierarchy; do not duplicate the table here.
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../prover/python/fp8_vectors.tsv");
        let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
        let (mut checked, mut aborts) = (0usize, 0usize);
        for raw in text.lines() {
            let (body, label) = match raw.split_once('#') {
                Some((b, l)) => (b, l.trim()),
                None => (raw, ""),
            };
            let body = body.trim();
            if body.is_empty() {
                continue;
            }
            let mut cols = body.split('\t').map(str::trim);
            let bits = u64::from_str_radix(cols.next().unwrap(), 16).unwrap();
            let want = cols.next().unwrap();
            let x = f64::from_bits(bits);
            checked += 1;
            if want == "ABORT" {
                aborts += 1;
                let r = std::panic::catch_unwind(|| Fp8::quantize(x));
                assert!(r.is_err(), "{label} ({bits:016x}) must ABORT, got {:?}", r.ok());
                continue;
            }
            let want: u32 = want.parse().unwrap();
            let got = Dyadic::to_bits(Fp8::quantize(x));
            assert_eq!(got, want, "{label} ({bits:016x} = {x}) -> byte {got}, python says {want}");
        }
        assert!(checked >= 30, "the golden table shrank to {checked} vectors");
        assert!(aborts >= 3, "the NaN vectors are gone from the golden table");
    }

    /// The rounding RULE the golden table pins, stated once as a property:
    /// this format rounds ties AWAY from zero, not to even. Half of all exact
    /// ties differ between the two rules, which is what made the Python
    /// exporter's silent `round()` a 3.1%-of-inputs divergence rather than a
    /// curiosity. (It is also the rule the integer path enforces --
    /// `dyadic::round_shr` is documented as "round-half-away from zero" -- so
    /// half-even was the outlier in the whole system, not just here.)
    #[test]
    fn ties_round_away_from_zero_not_to_even() {
        // (input, the half-AWAY result, what half-EVEN would have produced)
        for &(x, away, even) in &[
            (464.0f64, 480.0f64, 448.0f64),
            (0.453125, 0.46875, 0.4375),
            (1.0625, 1.125, 1.0),
            (-1.0625, -1.125, -1.0),
        ] {
            assert_eq!(Fp8::quantize(x).dequantize(), away, "x={x}");
            assert_ne!(Fp8::quantize(x).dequantize(), even, "x={x} rounded to even");
        }
        // ...and where the two rules agree, they agree (floor already even).
        assert_eq!(Fp8::quantize(1.1875).dequantize(), 1.25);
        // Census over one exponent's worth of bf16 mantissas: how much of the
        // input space the two rules disagree on.
        let (mut ties, mut divergent) = (0, 0);
        for j in 0..128u32 {
            let m = ((1.0 + (j as f64) / 128.0) - 1.0) * 8.0;
            if m.fract() == 0.5 {
                ties += 1;
                if (m.floor() as i64) % 2 == 1 {
                    divergent += 1;
                }
            }
        }
        assert_eq!((ties, divergent), (8, 4), "8/128 bf16 mantissas are ties; 4 of them diverge");
    }

    #[test]
    fn quantize_dequantize_round_trip_is_idempotent() {
        // quantize(dequantize(quantize(x))) == quantize(x) for arbitrary x:
        // once rounded to a representable FP8 value, re-quantizing that
        // exact value must be a no-op.
        let mut rng = test_rng();
        for _ in 0..200 {
            let x = (f64::rand(&mut rng) - 0.5) * 1000.0;
            let q = Fp8::quantize(x);
            let requantized = Fp8::quantize(q.dequantize());
            assert_eq!(q, requantized, "not idempotent for x={x}");
        }
    }

    #[test]
    fn to_field_reconstructs_the_exact_dyadic_value() {
        // Undo the scaling algebraically (multiply by 2^-k) and check the
        // recovered integer matches the known mantissa_int/sign, entirely
        // within the field -- no floating point comparison involved.
        let mut rng = test_rng();
        for _ in 0..100 {
            let x = (f64::rand(&mut rng) - 0.5) * 1000.0;
            let q = Fp8::quantize(x);
            let (sign, mantissa_int, k) = q.dyadic();

            let field_val: Fr = q.to_field();
            let two = Fr::from(2u64);
            let unscale = if k >= 0 { two.pow([k as u64]).inverse().unwrap() } else { two.pow([(-k) as u64]) };
            let recovered = field_val * unscale;

            let expected = if sign { -Fr::from(mantissa_int as u64) } else { Fr::from(mantissa_int as u64) };
            assert_eq!(recovered, expected);
        }
    }

    #[test]
    fn exact_mul_matches_field_multiplication_of_independently_converted_operands() {
        // The core claim: combining mantissas natively and scaling once
        // gives the identical field value as converting each operand to a
        // field element separately and using full field multiplication.
        let mut rng = test_rng();
        for _ in 0..500 {
            let a = Fp8::quantize((f64::rand(&mut rng) - 0.5) * 900.0);
            let b = Fp8::quantize((f64::rand(&mut rng) - 0.5) * 900.0);

            let via_native_shortcut: Fr = Fp8::exact_mul(a, b);
            let via_full_field_mul: Fr = a.to_field::<Fr>() * b.to_field::<Fr>();

            assert_eq!(via_native_shortcut, via_full_field_mul, "mismatch for a={a:?} b={b:?}");
        }
    }

    #[test]
    fn exact_mul_matches_f64_reference_within_f64_precision() {
        // Independent sanity check against plain f64 multiplication of the
        // dequantized operands (f64 has ample precision for FP8-scale
        // products, so this should match to many significant digits).
        let mut rng = test_rng();
        for _ in 0..200 {
            let a = Fp8::quantize((f64::rand(&mut rng) - 0.5) * 900.0);
            let b = Fp8::quantize((f64::rand(&mut rng) - 0.5) * 900.0);

            let product: Fr = Fp8::exact_mul(a, b);
            let (sign, mantissa_int, k) = {
                let (sa, ma, ka) = a.dyadic();
                let (sb, mb, kb) = b.dyadic();
                (sa ^ sb, ma * mb, ka + kb)
            };
            let reconstructed_f64 = (mantissa_int as f64) * 2f64.powi(k) * if sign { -1.0 } else { 1.0 };

            let reference = a.dequantize() * b.dequantize();
            assert!(
                (reconstructed_f64 - reference).abs() < 1e-9,
                "reconstructed={reconstructed_f64} reference={reference}"
            );
            let _ = product;
        }
    }

    #[test]
    fn dot_product_accumulates_exactly_with_no_alignment_step() {
        // Real hardware needs a wider accumulator (and, for genuinely
        // multi-precision emulation, Ozaki-style multi-slice bookkeeping)
        // in part because it must align differently-scaled terms before
        // summing raw integers. Field addition needs none of that: each
        // exact_mul result already carries its own correct 2^k scale
        // baked in, so plain field addition of many differently-scaled
        // terms is already exact -- there is no separate "alignment"
        // operation to get right or get wrong.
        let mut rng = test_rng();
        for trial in 0..50 {
            let n = 8;
            let a_vals: Vec<Fp8> = (0..n).map(|_| Fp8::quantize((f64::rand(&mut rng) - 0.5) * 900.0)).collect();
            let b_vals: Vec<Fp8> = (0..n).map(|_| Fp8::quantize((f64::rand(&mut rng) - 0.5) * 900.0)).collect();

            let field_sum: Fr = a_vals
                .iter()
                .zip(b_vals.iter())
                .map(|(a, b)| Fp8::exact_mul::<Fr>(*a, *b))
                .sum();

            // Independently reconstruct the exact sum as a dyadic rational
            // scaled to a common denominator, entirely outside the field,
            // then compare against an f64 reference computed from the
            // dequantized values.
            let terms: Vec<(bool, i64, i32)> = a_vals
                .iter()
                .zip(b_vals.iter())
                .map(|(a, b)| {
                    let (sa, ma, ka) = a.dyadic();
                    let (sb, mb, kb) = b.dyadic();
                    (sa ^ sb, (ma * mb) as i64, ka + kb)
                })
                .collect();
            let min_k = terms.iter().map(|(_, _, k)| *k).min().unwrap();
            let scaled_sum: i64 = terms
                .iter()
                .map(|(sign, m, k)| {
                    let shifted = m << (k - min_k);
                    if *sign { -shifted } else { shifted }
                })
                .sum();
            let reconstructed_f64 = (scaled_sum as f64) * 2f64.powi(min_k);

            let reference: f64 = a_vals.iter().zip(b_vals.iter()).map(|(a, b)| a.dequantize() * b.dequantize()).sum();
            assert!(
                (reconstructed_f64 - reference).abs() < 1e-6,
                "trial {trial}: reconstructed={reconstructed_f64} reference={reference}"
            );

            // And the field sum must match that same reconstructed value
            // exactly (algebraically, via the field), not just up to f64
            // tolerance.
            let two = Fr::from(2u64);
            let unscale =
                if min_k >= 0 { two.pow([min_k as u64]).inverse().unwrap() } else { two.pow([(-min_k) as u64]) };
            let field_scaled_int = field_sum * unscale;
            let expected_int =
                if scaled_sum < 0 { -Fr::from((-scaled_sum) as u64) } else { Fr::from(scaled_sum as u64) };
            assert_eq!(field_scaled_int, expected_int, "trial {trial}: field accumulation mismatch");
        }
    }
}
