//! STARK bet, WS3: Goldilocks numeric audit. Measures the MAX witness integer
//! magnitude that each per-token op must embed in the field, at real Llama-3.2-1B
//! dims, and reports headroom against Goldilocks (p = 2^64-2^32+1, log2 p ~ 64).
//!
//! A value is safe iff its exact integer numerator (at the op's declared frac
//! scale) stays < p, so field arithmetic equals integer arithmetic (no wrap).
//! The tight ops are the ones with a SUM or a SQUARE: RMSNorm sum-of-squares and
//! the softmax wide-exp delta. This probe pins down which need only Goldilocks
//! base and which force the degree-2 extension.
//!
//!   cargo run --release --example stark_field_audit

use ark_ff::{PrimeField, UniformRand};
use ark_std::test_rng;
use zkml_proto::bf16::Bf16;
use zkml_proto::cast;
use zkml_proto::fp8::Fp8;
use zkml_proto::goldilocks::Goldilocks;
use zkml_proto::matmul::Matrix;
use zkml_proto::mixed::{self, CastOperand, ProjectionConfig, RESCALE_TARGET};
use zkml_proto::wide;

const LOG2_P: f64 = 63.9999999996641; // log2(2^64 - 2^32 + 1)

fn report(name: &str, max_mag_log2: f64, note: &str) {
    let headroom = LOG2_P - max_mag_log2;
    let flag = if max_mag_log2 >= LOG2_P {
        "OVERFLOW"
    } else if headroom < 8.0 {
        "TIGHT"
    } else {
        "ok"
    };
    println!("  {name:<34} max|int| ~ 2^{max_mag_log2:>5.1}   headroom {headroom:>5.1} bits   [{flag}]  {note}");
}

/// Max integer magnitude (log2) of a projection's wide product, decomposed at
/// its own frac (exactly as `cast::prove_chained` does), over random realistic
/// FP8 operands/weights. Returns (max_log2, frac).
fn mlp_wide_max<F: PrimeField>(nm: usize, nff: usize, seed_tag: u64) -> (f64, u32) {
    let mut rng = test_rng();
    for _ in 0..seed_tag {
        let _ = F::rand(&mut rng); // vary the stream per call
    }
    let (dmodel, dff) = (1usize << nm, 1usize << nff);
    let a_bf16: Vec<Bf16> = (0..dmodel).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
    let (s_a, a_fp8): (i32, Vec<Fp8>) = cast::rescale_values(&a_bf16, RESCALE_TARGET);
    let a_evals: Vec<F> = a_fp8.iter().map(|q| q.to_field::<F>()).collect();
    let operand = CastOperand { s_a, fp8: a_fp8, mat: Matrix::new(a_evals, 0, nm) };

    let real: Vec<f64> = (0..dmodel * dff).map(|_| (f64::rand(&mut rng) - 0.5) * 0.1).collect();
    let max = real.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let s_w = if max == 0.0 { 0 } else { (RESCALE_TARGET / max).log2().floor() as i32 };
    let w: Vec<Fp8> = real.iter().map(|v| Fp8::quantize(*v * 2f64.powi(s_w))).collect();

    let cfg = ProjectionConfig { n_row_vars: 0, n_k_vars: nm, n_out_vars: nff, s_w };
    let wit = mixed::projection_witness::<F, Bf16>(&cfg, &operand, &w, None);
    let frac = wit.frac;
    let mut max_mag = 0u64;
    for v in &wit.wide_evals {
        if let Some((_, mag)) = wide::decompose_exact_dyadic::<F>(*v, frac, 64) {
            max_mag = max_mag.max(mag);
        } else {
            return (64.0, frac); // did not fit 64 bits
        }
    }
    ((max_mag.max(1) as f64).log2(), frac)
}

/// Max integer magnitude of the RMSNorm sum-of-squares numerator: sum_i x_int^2,
/// x_int = x * 2^in_frac. `worst` fills the row with the FP8 max magnitude.
fn rmsnorm_sumsq_max(dmodel: usize, in_frac: u32, worst: bool) -> f64 {
    let mut rng = test_rng();
    let fp8_max = Fp8 { sign: false, exp: 15, mantissa: 7 }.dequantize();
    let scale = 2f64.powi(in_frac as i32);
    let mut sumsq: i128 = 0;
    for _ in 0..dmodel {
        let x = if worst { fp8_max } else { (f64::rand(&mut rng) - 0.5) * 2.0 * fp8_max };
        let xi = (x * scale).round() as i128;
        sumsq += xi * xi;
    }
    (sumsq.max(1) as f64).log2()
}

/// Max softmax wide-exp delta integer magnitude, over a synthetic head at the
/// real per-head shape. delta = (s_max - s_ij) at frac = 18 + n_dim/2. Returns
/// (delta_log2, sum_exp_log2, frac). seq kept moderate; delta grows ~+1 bit per
/// 2x seq, so we extrapolate to the real context in the writeup.
fn softmax_delta_max(seq: usize, head_dim: usize) -> (f64, f64, u32) {
    let mut rng = test_rng();
    let n_dim_vars = (head_dim as f64).log2() as u32;
    let scaled_frac = 18u32 + n_dim_vars / 2; // FP8_PRODUCT_FRAC_BITS + n_dim/2
    let inv_sqrt = 2f64.powi(-((n_dim_vars / 2) as i32));

    // One query row against `seq` keys, FP8 operands rescaled to target.
    let q: Vec<f64> = (0..head_dim).map(|_| (f64::rand(&mut rng) - 0.5) * 2.0).collect();
    let (sq, q8): (i32, Vec<Fp8>) = cast::rescale_values(
        &q.iter().map(|v| Bf16::quantize(*v)).collect::<Vec<_>>(),
        RESCALE_TARGET,
    );
    let scores: Vec<f64> = (0..seq)
        .map(|_| {
            let k: Vec<Fp8> = (0..head_dim)
                .map(|_| {
                    let (_, k8) = cast::rescale_values(&[Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)], RESCALE_TARGET);
                    k8[0]
                })
                .collect();
            // raw score = sum q8*k8 (fp8 product frac 18 already baked into values)
            let raw: f64 = (0..head_dim).map(|d| q8[d].dequantize() * k[d].dequantize()).sum();
            raw * inv_sqrt / 2f64.powi(sq) // unscale operand scale, apply 1/sqrt(d)
        })
        .collect();
    let s_max = scores.iter().cloned().fold(f64::MIN, f64::max);
    let frac_scale = 2f64.powi(scaled_frac as i32);
    let max_delta_int = scores
        .iter()
        .map(|s| ((s_max - s) * frac_scale).round().abs() as u64)
        .max()
        .unwrap_or(0);
    // sum of exp outputs at out_frac 30 (each <= 1 after max-subtraction).
    let sum_exp: f64 = scores.iter().map(|s| (s - s_max).exp()).sum();
    let sum_exp_int = (sum_exp * 2f64.powi(30)).round() as u64;
    ((max_delta_int.max(1) as f64).log2(), (sum_exp_int.max(1) as f64).log2(), scaled_frac)
}

fn main() {
    println!("STARK WS3: Goldilocks numeric audit (p = 2^64-2^32+1, log2 p = {LOG2_P:.4})\n");
    println!("Safe iff the exact integer numerator stays < p. TIGHT = <8 bits headroom.\n");

    println!("MLP wide products (unscaled matmul output, decomposed at its frac):");
    let (g, gf) = mlp_wide_max::<Goldilocks>(10, 12, 0);
    report("gate/up wide (dmodel1024,dff4096)", g, &format!("frac={gf}; real (2048,8192) ~ +1 bit"));
    let (d, df) = mlp_wide_max::<Goldilocks>(12, 10, 1);
    report("down wide  (dff4096,dmodel1024)", d, &format!("frac={df}; real ~ +1 bit"));

    println!("\nRMSNorm sum-of-squares (numerator sum_i x_int^2, in_frac=9):");
    report("dmodel=2048, random FP8 residual", rmsnorm_sumsq_max(2048, 9, false), "");
    report("dmodel=2048, ALL FP8-max (worst)", rmsnorm_sumsq_max(2048, 9, true), "adversarial upper bound");

    println!("\nSoftmax wide-exp (delta = s_max - s_ij at frac=18+n_dim/2; head_dim=64):");
    let (del, se, sf) = softmax_delta_max(1024, 64);
    report("unmasked max delta @seq=1024", del, &format!("frac={sf}"));
    report("sum_exp  @seq=1024", se, "at out_frac=30");
    // The causal mask adds a public -2^CAUSAL_MASK_MAGNITUDE_LOG2 (=14) at value
    // scale, so masked deltas reach (14 + scaled_frac) bits -- the true worst.
    let masked = (14 + sf) as f64;
    report("causal-masked delta (14+frac)", masked, "the real worst-case delta");
    println!(
        "\n  wide-exp digit budget: currently 8 digits x 8 bits = 64 bits. On Goldilocks a\n  \
         NEGATIVE delta d wraps to p+d ~ 2^64, which FITS a 64-bit budget -> the >=0 range\n  \
         check (the s_max-is-the-max soundness) would NOT reject it. FIX (config, not an\n  \
         extension): tighten to ~5-6 digits ({}-bit budget) so a wrapped delta (~2^64) far\n  \
         exceeds the budget while legit deltas (~2^{:.0}) still fit.",
        6 * 8,
        masked
    );

    println!("\nNote: witness fit is one axis. SOUNDNESS also needs Fiat-Shamir challenges");
    println!("in a degree-2 extension (~2^128): a 64-bit field gives only ~64-bit");
    println!("Schwartz-Zippel security per challenge. Witness lives in base; challenges");
    println!("in the extension (Plonky2-style). That is a sumcheck/transcript change, not");
    println!("a witness-magnitude issue -- flagged for WS4.");
}
