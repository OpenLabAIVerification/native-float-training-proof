//! Minimal bfloat16 (1 sign / 8 exponent / 7 mantissa) numerics, the
//! activation/residual precision for the industry-standard mixed-precision
//! forward pass (BF16 master stream, FP8 only inside matmuls -- see
//! `stark::layer_ext`; the original worked example, `gpt2_block`, was deleted
//! with the BN254-era family on 2026-08-06). Like `Fp8`, a BF16 value is exactly
//! `sign * mantissa_int * 2^k` for an 8-bit mantissa integer (128..=255 for
//! normals, 0..=127 for subnormals) and integer k, so it embeds into the
//! field via one small-integer embedding plus a power-of-two scaling -- no
//! multi-modulus decomposition, identical trick to FP8, just a wider mantissa
//! and exponent.
//!
//! Scope note (matches `fp8`): simplified, no NaN/Inf encoding reserved;
//! `quantize` clamps to the representable range. Round-to-nearest matches
//! `torch.bfloat16` rounding, so the Rust proven stream reproduces the
//! Python `fp8_sim.py --mode mixed` parity target.

use crate::dyadic::Dyadic;
use ark_ff::PrimeField;

const BIAS: i32 = 127;
const MAX_EXP: u8 = 254; // 255 reserved (Inf/NaN) in real bf16; we clamp instead
const MAX_MANTISSA: u8 = 127;

/// Flush-to-zero floor of the proven BF16 stream: `quantize` maps
/// |x| < 2^FTZ_EXP to exact zero (hardware-DAZ/FTZ-style semantics).
///
/// Without a floor, the stream's finest dyadic frac is data-dependent and
/// unbounded (BF16 subnormals reach 2^-133): a single near-zero trained
/// embedding entry, or silu(gate) for a large-negative gate, pushed the
/// frac budget of downstream cast arguments past the 64-bit magnitude
/// limit of `wide::decompose_exact_dyadic` (observed on the real
/// Llama-3.2-1B checkpoint: residual_add at frac 63). With the floor,
/// every nonzero stream value is a normal with k >= FTZ_EXP - 7 = -21,
/// so residual adds need frac <= 21 and the SwiGLU product frac <= 42,
/// leaving 22 integer bits of headroom. Numerically free: values below
/// 2^-14 are already below the resolution of the FP8 operand casts that
/// consume every stream.
pub const FTZ_EXP: i32 = -14;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bf16 {
    pub sign: bool,
    pub exp: u8,      // 0..=254
    pub mantissa: u8, // 0..=127
}

impl Bf16 {
    pub const ZERO: Bf16 = Bf16 { sign: false, exp: 0, mantissa: 0 };

    pub fn dequantize(self) -> f64 {
        let (sign, mantissa_int, k) = self.dyadic();
        let magnitude = (mantissa_int as f64) * 2f64.powi(k);
        if sign { -magnitude } else { magnitude }
    }

    /// Round-to-nearest-even? No -- round half away from zero via f64::round,
    /// which matches the reference cross-check; ties are below BF16-vs-f64
    /// resolution for our values. Clamped to the representable range, and
    /// flushed to zero below 2^FTZ_EXP (see FTZ_EXP for why).
    ///
    /// # Panics
    ///
    /// On NaN. See [`crate::dyadic::nan_is_not_provable`] for the policy and why
    /// it is a hard error rather than a sentinel.
    pub fn quantize(x: f64) -> Bf16 {
        crate::dyadic::nan_is_not_provable(x, "Bf16::quantize");
        let sign = x < 0.0;
        let abs = x.abs();
        if abs < 2f64.powi(FTZ_EXP) {
            return Bf16::ZERO;
        }

        let max_value = Bf16 { sign: false, exp: MAX_EXP, mantissa: MAX_MANTISSA }.dequantize();
        if abs >= max_value {
            return Bf16 { sign, exp: MAX_EXP, mantissa: MAX_MANTISSA };
        }

        let mut exp = (crate::dyadic::floor_log2_f64(abs) + BIAS).clamp(1, MAX_EXP as i32);
        let mut frac = abs / 2f64.powi(exp - BIAS); // ~[1,2)
        let mut mantissa = ((frac - 1.0) * 128.0).round();
        if mantissa >= 128.0 {
            exp += 1;
            if exp > MAX_EXP as i32 {
                // UNREACHABLE, and said so rather than left as mystery defensive
                // code: the `abs >= max_value` early return above fires first for
                // every input that could carry here, so no value reaches this line.
                // Executed (sweep mutation M9): replacing this return with `panic!`
                // in all four quantizers left all 934 tests green, and a dedicated
                // 2.05M-input adversarial probe (dense sweep of the normal range,
                // 10 000 ULP steps below `max_value`, every binade boundary
                // approached from below) never reached it either. Kept as a
                // backstop because the fall-through would write `MAX_EXP + 1` into
                // the exponent field; pinned by
                // `dyadic::tests::the_quantizer_carry_backstop_is_unreachable_because_saturation_fires_first`.
                return Bf16 { sign, exp: MAX_EXP, mantissa: MAX_MANTISSA };
            }
            frac = abs / 2f64.powi(exp - BIAS);
            mantissa = ((frac - 1.0) * 128.0).round().clamp(0.0, MAX_MANTISSA as f64);
        }
        Bf16 { sign, exp: exp as u8, mantissa: mantissa as u8 }
    }

    /// Integer round-to-nearest quantization of `(-1)^sign * magnitude * 2^exp2`
    /// with NO floating point -- bit-identical to the f64 `quantize` over the
    /// cast domain (`magnitude < 2^53`), including the flush-to-zero floor.
    pub fn quantize_dyadic(sign: bool, magnitude: u64, exp2: i32) -> Bf16 {
        let p = crate::dyadic::QParams {
            bias: BIAS,
            mant_bits: 7,
            max_exp: MAX_EXP as u32,
            max_mant_field: MAX_MANTISSA as u32,
            sat_mant: 255, // (128 + 127) mantissa-int of the max value
            sat_k: 120,    // MAX_EXP - BIAS - 7
            has_subnormals: false,
            ftz_exp: Some(FTZ_EXP),
            ties_even: false,
        };
        match crate::dyadic::quantize_fields(magnitude, exp2, &p) {
            None => Bf16::ZERO,
            Some((exp, mantissa)) => Bf16 { sign, exp: exp as u8, mantissa: mantissa as u8 },
        }
    }

    pub fn to_field<F: PrimeField>(self) -> F {
        Dyadic::to_field(self)
    }

    /// Re-applies the stream's flush-to-zero policy to a raw imported
    /// value (checkpoint loaders build `Bf16` straight from bit patterns,
    /// bypassing `quantize`). Post-flush, every nonzero value is a normal
    /// with k >= FTZ_EXP - 7.
    pub fn ftz(self) -> Bf16 {
        // Integer form of |value| < 2^FTZ_EXP (exact; subnormals and zero too).
        if (self.exp as i32) < FTZ_EXP + BIAS {
            Bf16::ZERO
        } else {
            self
        }
    }
}

impl Dyadic for Bf16 {
    fn dyadic(self) -> (bool, u32, i32) {
        if self.exp == 0 && self.mantissa == 0 {
            // Zero's exponent is a free choice (m = 0), but it sets the
            // cast argument's half-ulp acceptance window around zero:
            // k = FTZ_EXP + 1 makes "|wide| <= 2^FTZ_EXP rounds to zero"
            // verify, matching quantize's flush-to-zero policy.
            (self.sign, 0, FTZ_EXP + 1)
        } else if self.exp == 0 {
            (self.sign, self.mantissa as u32, -BIAS - 6)
        } else {
            (self.sign, 128 + self.mantissa as u32, self.exp as i32 - BIAS - 7)
        }
    }
    /// The bf16 grid at the site's frac, FTZ floor included — see
    /// `committed_cast_lean::Alphabet::Bf16`. `FTZ_EXP` is what makes it finite:
    /// every nonzero target has `k >= FTZ_EXP - 7`, so the alphabet at frac `f`
    /// is the integers with at most 8 significant bits and `|a| >= 2^(f-14)`.
    const LEAN_ALPHABET: Option<crate::committed_cast_lean::Alphabet> =
        Some(crate::committed_cast_lean::Alphabet::Bf16);
    fn quantize(x: f64) -> Self {
        Bf16::quantize(x)
    }
    fn quantize_dyadic(sign: bool, magnitude: u64, exp2: i32) -> Self {
        Bf16::quantize_dyadic(sign, magnitude, exp2)
    }
    fn max_dyadic() -> (u32, i32) {
        let (_, m, k) = Bf16 { sign: false, exp: MAX_EXP, mantissa: MAX_MANTISSA }.dyadic();
        (m, k)
    }
    fn table_bits() -> Option<u32> {
        Some(16) // sign(1) | exp(8) | mantissa(7): the raw bf16 bit layout
    }
    fn to_bits(self) -> u32 {
        // TOTAL, and it MASKS to the same field widths `from_bits` does — see
        // the note on `Dyadic::to_bits`.
        ((self.sign as u32) << 15) | ((self.exp as u32) << 7) | (self.mantissa as u32 & 0x7F)
    }
    fn from_bits(bits: u32) -> Self {
        Bf16 { sign: (bits >> 15) & 1 == 1, exp: ((bits >> 7) & 0xFF) as u8, mantissa: (bits & 0x7F) as u8 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_bn254::Fr;
    use ark_ff::{Field, UniformRand};
    use ark_std::test_rng;

    #[test]
    fn quantize_dyadic_matches_f64_bf16() {
        // Integer quantize_dyadic must be bit-identical to the f64 quantize
        // (BF16 has no subnormals; it flushes to zero below 2^FTZ_EXP).
        let mut mags: Vec<u64> = (1..=8192).collect();
        for &m in &[1u64 << 10, (1 << 15) - 1, 1 << 15, (1 << 20) - 1, 1 << 20, 127, 128, 129, 255, 256] {
            mags.push(m);
        }
        for &sign in &[false, true] {
            for &mag in &mags {
                for exp2 in -30i32..=10 {
                    let val = (mag as f64) * 2f64.powi(exp2) * if sign { -1.0 } else { 1.0 };
                    let expected = Bf16::quantize(val);
                    let got = Bf16::quantize_dyadic(sign, mag, exp2);
                    assert_eq!(got, expected, "sign={sign} mag={mag} exp2={exp2} val={val}");
                }
            }
        }
        // FTZ boundary: exactly 2^FTZ_EXP survives, just below flushes.
        assert_eq!(Bf16::quantize_dyadic(false, 1, FTZ_EXP), Bf16::quantize(2f64.powi(FTZ_EXP)));
        assert_eq!(Bf16::quantize_dyadic(true, 1, FTZ_EXP - 1), Bf16::ZERO);
        assert_eq!(Bf16::quantize_dyadic(false, 0, 3), Bf16::ZERO);
        // Saturation at the far end of the exponent range.
        assert_eq!(Bf16::quantize_dyadic(false, 1, 130), Bf16 { sign: false, exp: 254, mantissa: 127 });
        assert_eq!(Bf16::quantize_dyadic(true, 200, 130), Bf16 { sign: true, exp: 254, mantissa: 127 });
    }

    #[test]
    fn quantize_known_exact_values() {
        // 1.0 = (1 + 0/128) * 2^0 -> exp = BIAS = 127, mantissa = 0.
        assert_eq!(Bf16::quantize(1.0), Bf16 { sign: false, exp: 127, mantissa: 0 });
        assert_eq!(Bf16::quantize(1.0).dequantize(), 1.0);
        // -2.0 -> exp 128, mantissa 0, sign.
        assert_eq!(Bf16::quantize(-2.0), Bf16 { sign: true, exp: 128, mantissa: 0 });
        // 1 + 1/128 = 1.0078125 exactly representable.
        let v = 1.0 + 1.0 / 128.0;
        assert_eq!(Bf16::quantize(v).dequantize(), v);
    }

    #[test]
    fn quantize_matches_torch_bf16_semantics_on_reference_points() {
        // BF16 keeps 8 significant bits; 0.1 rounds to the nearest multiple of
        // 2^-7 at its exponent. Nearest bf16 to 0.1 is 0.1000976...(0x3DCD).
        let q = Bf16::quantize(0.1).dequantize();
        assert!((q - 0.100098).abs() < 1e-5, "bf16(0.1)={q}");
        // Big value keeps range (unlike FP8 which would clamp at 480).
        assert!((Bf16::quantize(1000.0).dequantize() - 1000.0).abs() < 4.0);
    }

    // --- NaN. The sibling of the Fp8 hole: before the `nan_is_not_provable`
    // guard, `Bf16::quantize(NAN)` returned `{ sign: false, exp: 127,
    // mantissa: 0 }` == exactly **1.0**. The FTZ floor did not catch it
    // (`NaN < 2^FTZ_EXP` is false) and neither did the saturation branch.

    #[test]
    #[should_panic(expected = "NaN is not a provable value")]
    fn quantize_refuses_nan() {
        let _ = Bf16::quantize(f64::NAN);
    }

    #[test]
    #[should_panic(expected = "NaN is not a provable value")]
    fn quantize_refuses_negative_nan() {
        let _ = Bf16::quantize(-f64::NAN);
    }

    #[test]
    #[should_panic(expected = "NaN is not a provable value")]
    fn quantize_refuses_a_nan_produced_by_arithmetic() {
        let diverged = f64::INFINITY - f64::INFINITY;
        let _ = Bf16::quantize(diverged);
    }

    #[test]
    fn to_field_reconstructs_exact_dyadic() {
        let mut rng = test_rng();
        for _ in 0..200 {
            let x = (f64::rand(&mut rng) - 0.5) * 1000.0;
            let q = Bf16::quantize(x);
            let (sign, mantissa_int, k) = q.dyadic();
            let field_val: Fr = q.to_field();
            let two = Fr::from(2u64);
            let unscale = if k >= 0 { two.pow([k as u64]).inverse().unwrap() } else { two.pow([(-k) as u64]) };
            let recovered = field_val * unscale;
            let expected =
                if sign { -Fr::from(mantissa_int as u64) } else { Fr::from(mantissa_int as u64) };
            assert_eq!(recovered, expected);
        }
    }

    #[test]
    fn dequantize_is_within_bf16_relative_resolution() {
        // Every quantization is within 2^-8 relative (7 mantissa bits +
        // implicit), except below the FTZ floor where the error is the
        // (flushed) value itself.
        let mut rng = test_rng();
        for _ in 0..500 {
            let x = (f64::rand(&mut rng) - 0.5) * 200.0;
            if x.abs() < 2f64.powi(FTZ_EXP) {
                continue;
            }
            let q = Bf16::quantize(x).dequantize();
            assert!((q - x).abs() <= 2f64.powi(-7) * x.abs(), "x={x} q={q}");
        }
    }

    #[test]
    fn quantize_flushes_below_ftz_floor_and_zero_ulp_matches() {
        // The stream policy: |x| < 2^FTZ_EXP quantizes to exact zero...
        assert_eq!(Bf16::quantize(2f64.powi(FTZ_EXP - 1)), Bf16::ZERO);
        assert_eq!(Bf16::quantize(-1e-9), Bf16::ZERO);
        assert_eq!(Bf16::quantize(0.9 * 2f64.powi(FTZ_EXP)), Bf16::ZERO);
        // ...values at/above the floor stay nonzero and exact-dyadic with
        // k >= FTZ_EXP - 7 (so stream frac budgets are bounded by 21)...
        for x in [2f64.powi(FTZ_EXP), 1.7 * 2f64.powi(FTZ_EXP), 6.2e-5] {
            let (_, m, k) = Bf16::quantize(x).dyadic();
            assert!(m != 0, "x={x} must survive the flush");
            assert!(k >= FTZ_EXP - 7, "x={x} k={k}");
        }
        // ...and zero's dyadic ulp encodes the acceptance window the cast
        // verifier uses: half-ulp = 2^(k-1) = 2^FTZ_EXP.
        let (_, m, k) = Bf16::ZERO.dyadic();
        assert_eq!((m, k), (0, FTZ_EXP + 1));
        // Raw imported bits (subnormals, tiny normals) flush via ftz().
        let tiny = Bf16 { sign: false, exp: 3, mantissa: 5 }; // ~2^-124
        assert_eq!(tiny.ftz(), Bf16::ZERO);
        assert_eq!(Bf16::quantize(1.0).ftz(), Bf16::quantize(1.0));
    }

    /// The integer `ftz` equals the f64 predicate on all 65,536 bit patterns.
    #[test]
    fn ftz_integer_form_matches_the_f64_form_on_every_bit_pattern() {
        for u in 0..=u16::MAX {
            let b = Bf16 { sign: (u >> 15) & 1 == 1, exp: ((u >> 7) & 0xFF) as u8, mantissa: (u & 0x7F) as u8 };
            let old = if b.dequantize().abs() < 2f64.powi(FTZ_EXP) { Bf16::ZERO } else { b };
            assert_eq!(b.ftz(), old, "bits {u:#06x}");
        }
    }

    #[test]
    fn round_trip_idempotent() {
        let mut rng = test_rng();
        for _ in 0..200 {
            let x = (f64::rand(&mut rng) - 0.5) * 1000.0;
            let q = Bf16::quantize(x);
            assert_eq!(q, Bf16::quantize(q.dequantize()), "not idempotent for {x}");
        }
    }
}
