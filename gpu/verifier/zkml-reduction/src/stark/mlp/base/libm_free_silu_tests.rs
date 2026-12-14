#![cfg(test)]
use super::silu_ref;
use crate::bf16::Bf16;
use crate::fp8::Fp8;
use crate::stark::train::ext::silu_prime_ref;

fn probe() -> Vec<f64> {
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    let mut v: Vec<f64> = vec![0.0, -0.0, 1.0, -1.0, 44.9, 45.0, 45.1, -45.0, -1e6, 1e6];
    for _ in 0..50_000 {
        x = x.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(1);
        v.push(((x >> 11) as f64 / (1u64 << 53) as f64) * 256.0 - 128.0);
    }
    v
}

/// **The rearranged, libm-free SiLU moves NO TABLE ENTRY.** What a verifier
/// compares is `outputs[j] == spec(inputs[j])` over QUANTIZED values
/// (`check_table_spec`), so that — not the f64 bit pattern — is the thing
/// that must not move, and this asserts it in both formats for the value and
/// the derivative.
///
/// The f64 results agree with the libm form to `2^-48 · max(|value|, 1)` — one or
/// two units in the last place, since `exp_neg` and glibc's `exp` are two
/// different correctly-ish-rounded exponentials. That is far inside the
/// 8-bit (bf16) and 4-bit (fp8) mantissas the values are then rounded to,
/// which is why the quantized assertion is the honest one AND is the strict
/// one: 50 000 probes, no format, no entry moves.
#[test]
fn the_libm_free_silu_moves_no_table_entry() {
    for v in probe() {
        let libm_silu = v / (1.0 + (-v).exp());
        let sig = 1.0 / (1.0 + (-v).exp());
        let libm_prime = sig + v * sig * (1.0 - sig);
        for (got, want, what) in [
            (silu_ref(v), libm_silu, "silu"),
            (silu_prime_ref(v), libm_prime, "silu'"),
        ] {
            assert_eq!(Fp8::quantize(got), Fp8::quantize(want), "{what}({v}) moved in fp8");
            assert_eq!(Bf16::quantize(got), Bf16::quantize(want), "{what}({v}) moved in bf16");
            // Mixed absolute/relative: `silu'` cancels catastrophically at
            // its root (x ≈ -1.278), where a relative bound says nothing.
            assert!(
                (got - want).abs() <= 2f64.powi(-48) * want.abs().max(1.0),
                "{what}({v}) = {got} vs libm {want}"
            );
        }
    }
}

/// …and the two PUBLIC tables an auditor recomputes are element-identical.
#[test]
fn the_public_silu_tables_are_unmoved() {
    for (i, e) in crate::resident::mlp::sound::silu_public_table::<Bf16>().iter().enumerate() {
        let x = crate::resident::mlp::sound::fp8_of_rank(i).dequantize();
        assert_eq!(*e, Bf16::quantize(x / (1.0 + (-x).exp())).to_field(), "bf16 rank {i}");
    }
    for (i, e) in crate::resident::mlp::sound::silu_public_table::<Fp8>().iter().enumerate() {
        let x = crate::resident::mlp::sound::fp8_of_rank(i).dequantize();
        assert_eq!(*e, Fp8::quantize(x / (1.0 + (-x).exp())).to_field(), "fp8 rank {i}");
    }
}
