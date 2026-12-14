//! STARK bet, PROVEN TRAINING increment 0 — the numeric SGD training-step DE-RISK
//! (no proof), the training analogue of `stark::forward`.
//!
//! Before building the backward-pass argument primitives, confirm the training
//! numerics survive the SMALL Goldilocks field (p ≈ 2^64) and the bf16/fp8 grid:
//!   * backward matmul products (grad_W = xᵀ·grad_logits, grad_x = grad_logits·Wᵀ)
//!     must not overflow the field (the training analogue of the wide-exp risk);
//!   * the SGD update `W' = W − lr·grad_W` must be representable on the weight grid
//!     (lr·grad is tiny — does it underflow, and how much precision survives?).
//! We run a linear head + cross-entropy loss, compute the exact backward in f64
//! (autograd reference) AND in-field, and check they agree + report magnitudes.
//! This is the choice-independent foundation for full-fine-tune + SGD proven
//! training; activation/norm/attention VJPs extend it.

use crate::bf16::Bf16;
use crate::fp8::Fp8;
use crate::goldilocks::Goldilocks;
use crate::matmul::{matmul, Matrix};
use crate::transpose::transpose_evals;
use crate::wide::{decompose_exact_dyadic, pow2};

type B = Goldilocks;

/// Result of one numeric SGD step + the de-risk diagnostics.
pub struct TrainStep {
    pub loss: f64,
    /// max |grad_W| and max |grad_x| (f64 reference).
    pub max_grad_w: f64,
    pub max_grad_x: f64,
    /// max |lr·grad_W| — the per-step weight delta (underflow check).
    pub max_update: f64,
    /// max abs error between the in-field grad_W and the f64 reference (bounded by
    /// the grad_logits fixed-point quantization, here 2^-24).
    pub grad_w_field_err: f64,
    /// bit-width of the largest grad_W integer mantissa `|grad_W·2^frac|` (the
    /// backward matmul product must fit ≤ 63 bits to embed in Goldilocks; the
    /// margin to 63 is the headroom before the field would wrap).
    pub grad_w_int_bits: u32,
    /// fraction of W' entries whose SGD update rounded to a NO-OP on the bf16 grid
    /// (lr·grad underflowed the mantissa) — the multi-step precision warning.
    pub update_underflow_frac: f64,
}

/// Numeric SGD step for a linear head `logits = x·W` + softmax cross-entropy against
/// `target` (one token per row). `x` is BF16 (S×dm), `W` is FP8 (dm×V) at scale
/// `s_w`, `lr` the learning rate. Returns the step + diagnostics.
pub fn linear_ce_sgd_step(
    x_bf16: &[Bf16],
    w_fp8: &[Fp8],
    s_w: i32,
    target: &[usize],
    lr: f64,
    n_s_vars: usize,
    n_model_vars: usize,
    n_vocab_vars: usize,
) -> TrainStep {
    let (s, dm, v) = (1usize << n_s_vars, 1usize << n_model_vars, 1usize << n_vocab_vars);
    assert_eq!(x_bf16.len(), s * dm);
    assert_eq!(w_fp8.len(), dm * v);
    assert_eq!(target.len(), s);

    // Real values (the reference grid).
    let x_real: Vec<f64> = x_bf16.iter().map(|q| q.dequantize()).collect();
    let w_real: Vec<f64> = w_fp8.iter().map(|q| q.dequantize() * 2f64.powi(-s_w)).collect();

    // Forward (f64): logits = x·W (S×V).
    let mut logits = vec![0.0f64; s * v];
    for i in 0..s {
        for j in 0..v {
            logits[i * v + j] = (0..dm).map(|k| x_real[i * dm + k] * w_real[k * v + j]).sum();
        }
    }

    // Softmax + cross-entropy loss + dL/dlogits = softmax − onehot (per row).
    let mut grad_logits = vec![0.0f64; s * v];
    let mut loss = 0.0f64;
    for i in 0..s {
        let row = &logits[i * v..(i + 1) * v];
        let mx = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = row.iter().map(|&z| (z - mx).exp()).collect();
        let denom: f64 = exps.iter().sum();
        loss += -(exps[target[i]] / denom).ln();
        for j in 0..v {
            grad_logits[i * v + j] = exps[j] / denom - if j == target[i] { 1.0 } else { 0.0 };
        }
    }
    loss /= s as f64;
    // Average the loss over rows → scale the gradient likewise.
    for g in grad_logits.iter_mut() {
        *g /= s as f64;
    }

    // Backward (f64 reference): grad_W = xᵀ·grad_logits (dm×V); grad_x = grad_logits·Wᵀ (S×dm).
    let mut grad_w = vec![0.0f64; dm * v];
    for k in 0..dm {
        for j in 0..v {
            grad_w[k * v + j] = (0..s).map(|i| x_real[i * dm + k] * grad_logits[i * v + j]).sum();
        }
    }
    let mut grad_x = vec![0.0f64; s * dm];
    for i in 0..s {
        for k in 0..dm {
            grad_x[i * dm + k] = (0..v).map(|j| grad_logits[i * v + j] * w_real[k * v + j]).sum();
        }
    }
    let max_grad_w = grad_w.iter().fold(0.0f64, |a, &g| a.max(g.abs()));
    let max_grad_x = grad_x.iter().fold(0.0f64, |a, &g| a.max(g.abs()));

    // In-field backward: grad_W = xᵀ·grad_logits computed over Goldilocks. x is BF16
    // (exact, frac x_frac); grad_logits quantized to a fixed frac gl_frac; the
    // product frac is x_frac+gl_frac. Verify it matches the f64 reference and fits.
    let x_frac = bf16_frac(x_bf16);
    let gl_frac = 24u32; // fixed-point grad_logits (softmax−onehot ∈ [−1,1])
    let gl_field: Vec<B> = grad_logits.iter().map(|&g| fixed(g, gl_frac)).collect();
    let x_field = Matrix::new(x_bf16.iter().map(|q| q.to_field::<B>()).collect(), n_s_vars, n_model_vars);
    let xt_field = Matrix::new(transpose_evals(&x_field.evals, n_s_vars, n_model_vars), n_model_vars, n_s_vars);
    let gl_mat = Matrix::new(gl_field, n_s_vars, n_vocab_vars);
    let grad_w_field = matmul(&xt_field, &gl_mat); // dm×V, frac x_frac+gl_frac
    let gw_frac = x_frac + gl_frac;
    let mut grad_w_field_err = 0.0f64;
    let mut max_int: u64 = 0;
    for (idx, &f) in grad_w_field.evals.iter().enumerate() {
        // Recover the integer mantissa G with |grad_W·2^frac| = |G| (fails if the
        // product doesn't fit 63 bits → would signal a Goldilocks overflow).
        let (sign, mag) = decompose_exact_dyadic::<B>(f, gw_frac, 63).expect("grad_W fits Goldilocks (≤63 bits)");
        let got = (if sign { -(mag as f64) } else { mag as f64 }) * 2f64.powi(-(gw_frac as i32));
        grad_w_field_err = grad_w_field_err.max((got - grad_w[idx]).abs());
        max_int = max_int.max(mag);
    }
    let grad_w_int_bits = 64 - max_int.max(1).leading_zeros();

    // SGD update W' = W − lr·grad_W on the BF16 weight grid (full-precision master
    // would be fp32; bf16 here surfaces the per-step underflow).
    let mut max_update = 0.0f64;
    let mut underflow = 0usize;
    for k in 0..dm * v {
        let delta = lr * grad_w[k];
        max_update = max_update.max(delta.abs());
        let w_new = Bf16::quantize(w_real[k] - delta);
        if w_new.dequantize() == Bf16::quantize(w_real[k]).dequantize() && delta != 0.0 {
            underflow += 1;
        }
    }
    let update_underflow_frac = underflow as f64 / (dm * v) as f64;

    TrainStep {
        loss,
        max_grad_w,
        max_grad_x,
        max_update,
        grad_w_field_err,
        grad_w_int_bits,
        update_underflow_frac,
    }
}

fn bf16_frac(v: &[Bf16]) -> u32 {
    use crate::dyadic::Dyadic;
    v.iter().map(|b| { let (_, m, k) = b.dyadic(); if m != 0 && k < 0 { (-k) as u32 } else { 0 } }).max().unwrap_or(0)
}
fn fixed(x: f64, frac: u32) -> B {
    let m = (x.abs() * 2f64.powi(frac as i32)).round() as u64;
    let f = B::from(m) * pow2::<B>(-(frac as i32));
    if x < 0.0 { -f } else { f }
}

#[cfg(test)]
mod tests;
