//! Fixed-point dyadic format `m * 2^-FRAC` (signed magnitude), used only as
//! the LayerNorm's INTERNAL input representation. The activation/residual
//! stream is BF16 (floating), but the multiply-through LayerNorm variance
//! `s = a*Sum(x^2) - Sum(x)^2` must be an exact dyadic with a u64 magnitude
//! (see `wide::decompose_exact_dyadic`), and BF16's dynamic range overflows
//! that. Quantizing the LayerNorm input to a bounded fixed-point grid (frac
//! 12) keeps `s` inside u64 for realistic GPT-2 residual magnitudes while
//! preserving >= BF16's ~8 significant bits across the meaningful range --
//! mirroring how real FP8 pipelines compute LayerNorm at bounded precision.
//!
//! Being a `Dyadic`, the BF16 -> Fixed12 quantization is proven by the same
//! `cast::prove_rescale` (scale 0) used for BF16 -> FP8 operands.

use crate::dyadic::Dyadic;

/// Frac bits of the LayerNorm-input fixed-point grid. Kept LOW (8) so the
/// variance `s = a*Sum(x^2) - Sum(x)^2` lives at frac 2*8 = 16: the
/// multiply-through form inflates `s` by a^2 (a ~ 768), so for GPT-2's large
/// residual-stream magnitudes `s` reaches ~2^31+, and `1/sqrt(s)` needs many
/// r_frac bits for accuracy -- a small s_frac is what leaves room in the u64
/// residual budget (2*r_frac + s_frac - accuracy <= 63). 8 fractional bits is
/// ample for the LayerNorm statistic given activations are O(1)-O(100).
pub const LN_FRAC: u32 = 8;
/// Magnitude cap (bits) for a single fixed-point value: |x| < 2^(CAP-LN_FRAC)
/// ~ 2^28, far above any activation.
const CAP_BITS: u32 = 40;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fixed12 {
    pub sign: bool,
    pub mag: u64, // value = (-1)^sign * mag * 2^-LN_FRAC
}

impl Fixed12 {
    pub fn dequantize(self) -> f64 {
        (self.mag as f64) * 2f64.powi(-(LN_FRAC as i32)) * if self.sign { -1.0 } else { 1.0 }
    }
}

impl Dyadic for Fixed12 {
    fn dyadic(self) -> (bool, u32, i32) {
        // Not necessarily normalized, but exact: mag * 2^-LN_FRAC. mag fits
        // u32 for our range (< 2^28), which Dyadic's mantissa field requires.
        debug_assert!(self.mag < (1u64 << 32), "Fixed12 magnitude exceeds u32");
        (self.sign, self.mag as u32, -(LN_FRAC as i32))
    }
    /// # Panics
    ///
    /// On NaN -- see [`crate::dyadic::nan_is_not_provable`]. Without the guard
    /// `f64::min` returns the non-NaN operand, so NaN silently saturated to the
    /// `CAP_BITS` magnitude with a POSITIVE sign.
    fn quantize(x: f64) -> Self {
        crate::dyadic::nan_is_not_provable(x, "Fixed12::quantize");
        let sign = x < 0.0;
        let scaled = (x.abs() * 2f64.powi(LN_FRAC as i32)).round();
        let cap = ((1u64 << CAP_BITS) - 1) as f64;
        let mag = scaled.min(cap) as u64;
        Fixed12 { sign, mag }
    }
    fn max_dyadic() -> (u32, i32) {
        // Cap chosen < 2^32 so it fits the u32 mantissa; saturation here is
        // never hit by real activations.
        (u32::MAX, -(LN_FRAC as i32))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bf16::Bf16;
    use ark_bn254::Fr;

    #[test]
    fn fixed12_round_trips_within_grid() {
        for &x in &[0.0, 1.0, -1.0, 3.14159, -42.5, 0.001, 123.75] {
            let q = Fixed12::quantize(x);
            assert!((q.dequantize() - x).abs() <= 2f64.powi(-(LN_FRAC as i32)), "x={x}");
        }
    }

    #[test]
    fn fixed12_to_field_is_exact_dyadic() {
        use crate::wide;
        let q = Fixed12::quantize(3.5);
        let f: Fr = q.to_field();
        // 3.5 * 2^LN_FRAC exactly.
        let expected = (3.5 * 2f64.powi(LN_FRAC as i32)) as u64;
        assert_eq!(wide::decompose_exact_dyadic::<Fr>(f, LN_FRAC, 40), Some((false, expected)));
    }

    #[test]
    fn bf16_value_quantizes_into_fixed12_grid() {
        // A BF16 value re-quantized to Fixed12 stays close.
        let b = Bf16::quantize(2.7183);
        let q = Fixed12::quantize(b.dequantize());
        assert!((q.dequantize() - b.dequantize()).abs() <= 2f64.powi(-(LN_FRAC as i32)));
    }
}
