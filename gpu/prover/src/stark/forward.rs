//! STARK bet, chatbot increment 4a: a **faithful numeric Llama forward** over
//! Goldilocks that consumes the real `StarkLlama` checkpoint (`stark::weights`)
//! and produces logits — NO proof yet.
//!
//! Purpose: de-risk the real-weights integration before wiring the commit-nothing
//! proof. It confirms (a) the weight decode is numerically correct, (b) the
//! mixed-precision Llama numerics survive the port to the *small* Goldilocks
//! field (p ≈ 2^64) at real weight magnitudes across all 16 real layers — the
//! frac-budget / wide-exp overflow risk that bit the multi-layer stack before —
//! and (c) the resulting next-token argmax matches HF (`ref_argmax`). It also
//! produces the golden per-op trace the proof path will later have to reproduce.
//!
//! Faithfulness: this follows the **real** numerics (bf16 residual
//! stream, fp8 operand casts, Wk/Wv projection, RoPE on Q/K, real wide-exp
//! softmax, GQA, fp8 unembed), NOT the synthetic `stark_model_ext::build_layer`
//! (which invented K/V, skipped RoPE, and used a rank-based fake exp — that
//! module was deleted as production-dead on 2026-08-04, and its unique tamper
//! gates were ported to `tests/tranche2_ported_tamper.rs`). Every step
//! reuses the same primitives the proven Hyrax path uses, so the numerics are
//! shared, not re-derived.

use crate::attention::{self, AttentionConfig, FP8_PRODUCT_FRAC_BITS};
use crate::bf16::Bf16;
use crate::cast::{cast_values, rescale_values};
use crate::dyadic::Dyadic;
use crate::fixed::{Fixed12, LN_FRAC};
use crate::fp8::Fp8;
use crate::goldilocks::Goldilocks;
use crate::hadamard::hadamard;
use crate::stark::mlp::base::silu_ref;
use crate::matmul::{matmul_fp8_weight_witness, Matrix};
use crate::mixed::{projection_witness, CastOperand, ProjectionConfig, RESCALE_TARGET};
use crate::reduce::prove_rsqrt_approx;
use crate::rope::{self, RopeConfig};
use crate::stark::weights::{StarkLlama, StarkLlamaLayer};
use crate::transpose::transpose_evals;
use crate::wide::{decompose_exact_dyadic, fixed_point_to_field, pow2};
use crate::wide_exp::WideExpTables;
use ark_ff::Field;
use ark_ff::PrimeField;

type B = Goldilocks;

// ---------------------------------------------------------------------------
// THE RMSNORM CONFIG. LLaMA-style per-row normalization,
// `y_i = x_i / sqrt(mean(x_i^2) + eps)`, with the learned elementwise gain
// folded into the following weight matrix (an exact inference-time transform),
// so no Hadamard-product argument is needed.
//
// This lived in `src/rmsnorm.rs` until 2026-08-12. That module had already lost
// its BN254/Hyrax RMSNorm ARGUMENT on 2026-08-06 (`DEAD_CODE_CENSUS.md` §3
// measured 17/17 of its entry points unreachable); what was left was the CONFIG
// and its two gates, whose ONLY consumer is this file. A module for two items
// with one caller is a file to open, not a boundary, so it moved here.
//
// WHERE THE ARGUMENT LIVES: `stark::norm::verify_rmsnorm_chained_ext` /
// `verify_rmsnorm_matrix_chained_ext` (Goldilocks, both PCS backends),
// `resident::reduce::verify_drmsnorm_reduce` (resident), and the rsqrt
// soundness battery in `reduce`.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
pub struct RmsNormConfig {
    pub n_row_vars: usize,
    pub n_col_vars: usize,
    /// The input matrix entries' exact dyadic frac bits (9 for a pure
    /// FP8 residual stream).
    pub in_frac_bits: u32,
    /// Epsilon's integer magnitude at the mean-square's own frac scale
    /// (2*in_frac_bits + n_col_vars).
    pub eps_magnitude: u64,
    pub r_frac_bits: u32,
    pub rsqrt_accuracy_bits: u32,
}

impl RmsNormConfig {
    /// Frac scale of the MEAN-SQUARE: squaring doubles the input's frac bits
    /// and the row sum (not average) adds `log2(n_col)` more. `eps_magnitude`
    /// is stated at THIS scale, not the input's -- the relation the two
    /// numbers have to keep, and the reason `bf16_config` writes its epsilon
    /// as `1 << (2*LN_FRAC + n_col_vars - 10)`.
    pub fn ms_frac_bits(&self) -> u32 {
        2 * self.in_frac_bits + self.n_col_vars as u32
    }
    /// `eps` as a field element at [`Self::ms_frac_bits`].
    pub fn eps_field<F: PrimeField>(&self) -> F {
        crate::wide::fixed_point_to_field(false, self.eps_magnitude, self.ms_frac_bits())
    }
    /// Normalized values' frac bits: input scale times the r scale.
    pub fn out_frac_bits(&self) -> u32 {
        self.in_frac_bits + self.r_frac_bits
    }
}

/// The BF16-residual-stream config: input at [`LN_FRAC`], eps ~ 2^-10 at the
/// mean-square scale, r at 24 frac bits with a 16-bit rsqrt accuracy band.
pub fn bf16_config(n_row_vars: usize, n_col_vars: usize) -> RmsNormConfig {
    RmsNormConfig {
        n_row_vars,
        n_col_vars,
        in_frac_bits: LN_FRAC,
        // eps ~ 2^-10 at the mean-square scale (2*LN_FRAC + n_col_vars).
        eps_magnitude: 1u64 << (2 * LN_FRAC + n_col_vars as u32 - 10),
        r_frac_bits: 24,
        rsqrt_accuracy_bits: 16,
    }
}

/// Finest (most negative) frac bits needed to hold a BF16 vector exactly.
fn finest_frac(v: &[Bf16]) -> u32 {
    v.iter()
        .map(|b| {
            let (_, m, k) = b.dyadic();
            if m != 0 && k < 0 { (-k) as u32 } else { 0 }
        })
        .max()
        .unwrap_or(0)
}

/// BF16 RMSNorm, bit-identical to the numeric core of the deleted
/// `rmsnorm::prove_bf16` (see the config block above):
/// quantize the BF16 stream onto the Fixed12 grid, per-row sum-of-squares →
/// mean-square + eps → fixed-point rsqrt (same `prove_rsqrt_approx`) → scale →
/// cast the normalized wide values back to BF16. Gains are folded into the
/// following weights at export, so there is no per-channel gain here.
fn rmsnorm_bf16(cfg: &RmsNormConfig, x_bf16: &[Bf16]) -> Vec<Bf16> {
    let rows = 1usize << cfg.n_row_vars;
    let cols = 1usize << cfg.n_col_vars;
    assert_eq!(x_bf16.len(), rows * cols);
    let inv_n = B::from(cols as u64).inverse().unwrap();
    let ms_frac = 2 * cfg.in_frac_bits + cfg.n_col_vars as u32;
    let eps_field: B = fixed_point_to_field(false, cfg.eps_magnitude, ms_frac);

    let x_fe: Vec<B> = x_bf16.iter().map(|b| Fixed12::quantize(b.dequantize()).to_field::<B>()).collect();
    let mut normalized = Vec::with_capacity(rows * cols);
    for i in 0..rows {
        let row = &x_fe[i * cols..(i + 1) * cols];
        let sum_sq: B = row.iter().map(|&v| v * v).sum();
        let ms = sum_sq * inv_n;
        let s = ms + eps_field;
        let (s_sign, s_mag) =
            decompose_exact_dyadic(s, ms_frac, 64).expect("mean-square + eps is an exact dyadic");
        assert!(!s_sign, "mean-square + eps is non-negative");
        let s_real = (s_mag as f64) * 2f64.powi(-(ms_frac as i32));
        let rsqrt_mag = prove_rsqrt_approx::<B>(
            s, s_real, cfg.r_frac_bits, ms_frac, cfg.rsqrt_accuracy_bits,
            crate::wide::effective_magnitude_bound_ceiling::<B>(),
        );
        let r: B = fixed_point_to_field(false, rsqrt_mag, cfg.r_frac_bits);
        for &v in row {
            normalized.push(v * r);
        }
    }
    cast_values(&normalized, cfg.out_frac_bits())
}

/// Cast a BF16 matrix to the shared FP8 operand grid (per-tensor pow2 scale),
/// as every projection consuming this input does (`mixed::prove_operand`).
fn operand(x_bf16: &[Bf16], n_row_vars: usize, n_k_vars: usize) -> CastOperand<B> {
    let (s_a, fp8): (i32, Vec<Fp8>) = rescale_values(x_bf16, RESCALE_TARGET);
    let evals: Vec<B> = fp8.iter().map(|q| q.to_field::<B>()).collect();
    CastOperand { s_a, fp8, mat: Matrix::new(evals, n_row_vars, n_k_vars) }
}

/// Projection → RoPE → FP8 cast (the Q/K path), returning the roped FP8 field
/// matrix. Was `llama_mixed::roped_fp8_witness`'s mirror; that module was
/// deleted with the BN254-era family on 2026-08-06, so THIS is now the only
/// in-tree definition of the RoPE'd-fp8 projection witness and the
/// `*_faithful_ext` modules' cited numeric reference.
fn roped_fp8(proj_cfg: &ProjectionConfig, rope_cfg: &RopeConfig, op: &CastOperand<B>, w: &[Fp8]) -> Matrix<B> {
    let (nr, nc) = (proj_cfg.n_row_vars, proj_cfg.n_out_vars);
    let proj = projection_witness::<B, Fp8>(proj_cfg, op, w, None);
    let p8_mat = Matrix::new(proj.out.iter().map(|q| q.to_field::<B>()).collect(), nr, nc);
    let roped = rope::rope_apply(rope_cfg, &p8_mat);
    let rope_out_frac = 9 + rope_cfg.table_frac_bits();
    let out_fp8: Vec<Fp8> = cast_values(&roped.evals, rope_out_frac);
    Matrix::new(out_fp8.iter().map(|q| q.to_field::<B>()).collect(), nr, nc)
}

/// A BF16 projection (gate/up/down/unembed): FP8 matmul → unscale → BF16.
fn project_bf16(proj_cfg: &ProjectionConfig, op: &CastOperand<B>, w: &[Fp8]) -> Vec<Bf16> {
    projection_witness::<B, Bf16>(proj_cfg, op, w, None).out
}

/// Exact BF16 residual add: `out = bf16(a + b)` (both operands are exact-dyadic
/// BF16, the sum is exact, then rounded to the BF16 grid).
fn residual_bf16(a: &[Bf16], b: &[Bf16]) -> Vec<Bf16> {
    a.iter().zip(b).map(|(x, y)| Bf16::quantize(x.dequantize() + y.dequantize())).collect()
}

/// One decode layer, full-sequence causal path (real Llama numerics).
#[allow(clippy::too_many_arguments)]
fn block_forward(
    m: &StarkLlama,
    layer: &StarkLlamaLayer,
    x_bf16: &[Bf16],
    n_seq_vars: usize,
    rope_cfg: &RopeConfig,
    attn_cfg: &AttentionConfig,
    tables: &WideExpTables<B>,
) -> Vec<Bf16> {
    let (nm, nh, nff, ns) = (m.n_model_vars, m.n_head_vars, m.n_ff_vars, n_seq_vars);
    let (seq, dm) = (1usize << ns, 1usize << nm);
    let rms_cfg = bf16_config(ns, nm);
    let group = m.n_q_heads / m.n_kv_heads;
    let qkv = |s_w: i32| ProjectionConfig { n_row_vars: ns, n_k_vars: nm, n_out_vars: nh, s_w };

    // n1 = RMSNorm(x); one shared FP8 operand cast for all q/k/v projections.
    let n1 = rmsnorm_bf16(&rms_cfg, x_bf16);
    let n1_op = operand(&n1, ns, nm);

    // K/V per kv head: projection (+ RoPE for K) → FP8 cache rows.
    let mut kts = Vec::with_capacity(m.n_kv_heads);
    let mut vs = Vec::with_capacity(m.n_kv_heads);
    for g in 0..m.n_kv_heads {
        let k8 = roped_fp8(&qkv(layer.s_wk), rope_cfg, &n1_op, &layer.wk[g]);
        let kt = Matrix::new(transpose_evals(&k8.evals, ns, nh), nh, ns);
        let v8 = projection_witness::<B, Fp8>(&qkv(layer.s_wv), &n1_op, &layer.wv[g], None);
        let v8_mat = Matrix::new(v8.out.iter().map(|q| q.to_field::<B>()).collect(), ns, nh);
        kts.push(kt);
        vs.push(v8_mat);
    }

    // Q per query head → attention (real wide-exp softmax) → O8 → Z_h = O8·Wo_h,
    // accumulated across heads (GQA: head h reads kv head h/group).
    let mut z_acc = vec![B::from(0u64); seq * dm];
    for h in 0..m.n_q_heads {
        let g = h / group;
        let q8 = roped_fp8(&qkv(layer.s_wq), rope_cfg, &n1_op, &layer.wq[h]);
        let aw = attention::witness(attn_cfg, tables, &q8, &kts[g], &vs[g]);
        let o8 = Matrix::new(aw.o8_evals.clone(), ns, nh);
        let z_h = matmul_fp8_weight_witness(&o8, &layer.wo[h], nh, nm);
        for (a, b) in z_acc.iter_mut().zip(z_h.evals.iter()) {
            *a += *b;
        }
    }

    // attn = bf16(Σ Z_h · 2^-s_wo); x2 = bf16(x + attn).
    let inv = pow2::<B>(-layer.s_wo);
    let attn_frac = (FP8_PRODUCT_FRAC_BITS as i32 + layer.s_wo) as u32;
    let attn_wide: Vec<B> = z_acc.iter().map(|&z| z * inv).collect();
    let attn_bf16: Vec<Bf16> = cast_values(&attn_wide, attn_frac);
    let x2 = residual_bf16(x_bf16, &attn_bf16);

    // MLP: n2 = RMSNorm(x2); SwiGLU; x3 = bf16(x2 + M).
    let n2 = rmsnorm_bf16(&rms_cfg, &x2);
    let n2_op = operand(&n2, ns, nm);
    let gate_cfg = |s_w: i32| ProjectionConfig { n_row_vars: ns, n_k_vars: nm, n_out_vars: nff, s_w };
    let g_bf16 = project_bf16(&gate_cfg(layer.s_gate), &n2_op, &layer.w_gate);
    let u_bf16 = project_bf16(&gate_cfg(layer.s_up), &n2_op, &layer.w_up);
    let s_bf16: Vec<Bf16> = g_bf16.iter().map(|gv| Bf16::quantize(silu_ref(gv.dequantize()))).collect();
    let s_mat = Matrix::new(s_bf16.iter().map(|q| q.to_field::<B>()).collect(), ns, nff);
    let u_mat = Matrix::new(u_bf16.iter().map(|q| q.to_field::<B>()).collect(), ns, nff);
    let prod = hadamard(&s_mat, &u_mat);
    let prod_frac = finest_frac(&s_bf16) + finest_frac(&u_bf16);
    let p_bf16: Vec<Bf16> = cast_values(&prod.evals, prod_frac);
    let prod_op = operand(&p_bf16, ns, nff);
    let down_cfg = ProjectionConfig { n_row_vars: ns, n_k_vars: nff, n_out_vars: nm, s_w: layer.s_down };
    let m_bf16 = project_bf16(&down_cfg, &prod_op, &layer.w_down);
    residual_bf16(&x2, &m_bf16)
}

/// Run the full prompt forward (causal, capacity `2^n_seq_vars` ≥ `real_len`)
/// and return the active-vocab logits (as f64) at the last real position — the
/// row whose argmax is the predicted next token.
pub fn forward_logits(m: &StarkLlama, n_seq_vars: usize) -> Vec<f64> {
    let (nm, dm) = (m.n_model_vars, 1usize << m.n_model_vars);
    let seq = 1usize << n_seq_vars;
    assert!(m.real_len <= seq, "cache capacity {seq} < real_len {}", m.real_len);
    let vocab_pad = 1usize << m.n_vocab_vars;

    // Token embedding rows (padding positions past real_len hold token 0; the
    // causal mask keeps them from affecting the last real position anyway).
    let mut x: Vec<Bf16> = Vec::with_capacity(seq * dm);
    for p in 0..seq {
        let t = m.tokens.get(p).copied().unwrap_or(0);
        assert!(t < vocab_pad, "token {t} out of range");
        x.extend_from_slice(&m.tok_emb[t * dm..(t + 1) * dm]);
    }

    let rope_cfg = RopeConfig {
        theta_base: m.rope_theta,
        llama3_scaling: m.rope_scaling,
        ..RopeConfig::llama_bf16(n_seq_vars, m.n_head_vars, 0)
    };
    let attn_cfg = AttentionConfig::with_causal(n_seq_vars, m.n_head_vars, true);
    let tables = WideExpTables::<B>::new(attn_cfg.exp_cfg);

    for layer in &m.layers {
        x = block_forward(m, layer, &x, n_seq_vars, &rope_cfg, &attn_cfg, &tables);
    }

    // Final RMSNorm + FP8 unembed (logits = bf16 projection of nf through W_unemb).
    let rms_cfg = bf16_config(n_seq_vars, nm);
    let nf = rmsnorm_bf16(&rms_cfg, &x);
    let nf_op = operand(&nf, n_seq_vars, nm);
    let unemb_cfg =
        ProjectionConfig { n_row_vars: n_seq_vars, n_k_vars: nm, n_out_vars: m.n_vocab_vars, s_w: m.s_unemb };
    let logits = project_bf16(&unemb_cfg, &nf_op, &m.w_unemb);

    let row = m.real_len - 1;
    logits[row * vocab_pad..row * vocab_pad + m.active_vocab].iter().map(|b| b.dequantize()).collect()
}

/// Greedy next-token argmax over the active vocabulary at the last real position.
pub fn forward_argmax(m: &StarkLlama, n_seq_vars: usize) -> usize {
    let logits = forward_logits(m, n_seq_vars);
    let mut best = 0usize;
    let mut best_v = f64::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best = i;
        }
    }
    best
}

#[cfg(test)]
mod tests;
