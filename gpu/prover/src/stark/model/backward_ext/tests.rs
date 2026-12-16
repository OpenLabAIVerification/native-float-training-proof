#![cfg(test)]
// TEST-ONLY IMPORTS, and they live HERE rather than in the file's top
// import block: a column-0 `#[cfg(test)]` used to truncate
// `tcb_scan::production_half` to the header and blind every source scan on
// this file. `production_half` no longer truncates, but a test-only import
// at file scope is still the wrong place for one.
use crate::hash_pcs::MultilinearPcsExt;
use crate::hash_pcs::MultilinearPcsProve;
use super::*;
use crate::bf16::Bf16;
use crate::dyadic::Dyadic;
use crate::hash_pcs::MultilinearPcs;
use crate::matmul::matmul;
use crate::sumcheck_ext::eval_base_at_ext;
use crate::wide::fixed_point_to_field;
use ark_ff::UniformRand;
use ark_std::test_rng;

fn commit(pcs: &LigeroPcs, m: &Matrix<B>) -> (LigeroProverState<B>, LigeroCommitment) {
    MultilinearPcs::<B>::commit(pcs, &m.evals, m.n_row_vars + m.n_col_vars)
}

/// Model head backward: a `grad_x_final` claim reduces up through the final
/// RMSNorm + unembed to the CE gradient and closes to the committed logits,
/// opening x_final + W_unemb. The returned x_final claim matches the committed
/// MLE + opens; a tampered `grad_x_final` claim is rejected.
fn run(n_s_vars: usize) {
    let (nm, nv) = (2usize, 3usize); // dm=4, V=8
    let (s, dm, v) = (1usize << n_s_vars, 1usize << nm, 1usize << nv);
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();
    let softmax_frac = 20u32;

    // x_final (bf16 residual) + per-row RMSNorm params.
    let x_bf16: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
    let x_final: Vec<B> = x_bf16.iter().map(|q| q.to_field::<B>()).collect();
    let x_final_real: Vec<f64> = x_bf16.iter().map(|q| q.dequantize()).collect();
    let inf = x_bf16
        .iter()
        .map(|b| { let (_, m, k) = b.dyadic(); if m != 0 && k < 0 { (-k) as u32 } else { 0 } })
        .max()
        .unwrap_or(0)
        .max(1);
    let rms = RmsNormParams { n_col: nm, in_frac: inf, r_frac: 16, eps_magnitude: 1, accuracy_bits: 8 };

    // nf = RMSNorm(x_final) (field + real), matching the block backwards' rsqrt.
    let ms_frac = 2 * inf + nm as u32;
    let eps_field: B = fixed_point_to_field(false, 1, ms_frac);
    let inv_n = pow2::<B>(-(nm as i32));
    let mut nf = vec![B::from(0u64); s * dm];
    let mut nf_real = vec![0.0f64; s * dm];
    for r in 0..s {
        let row = &x_final[r * dm..(r + 1) * dm];
        let ss: B = row.iter().map(|&val| val * val).sum();
        let s_field = ss * inv_n + eps_field;
        let rr = &x_final_real[r * dm..(r + 1) * dm];
        let s_real = rr.iter().map(|val| val * val).sum::<f64>() / dm as f64 + 1.0 / 2f64.powi(ms_frac as i32);
        let rmv = rms.prove_rsqrt_at(s_field, s_real, ms_frac);
        let rf: B = fixed_point_to_field(false, rmv, rms.r_frac);
        let rf_real = rmv as f64 / 2f64.powi(rms.r_frac as i32);
        for c in 0..dm {
            nf[r * dm + c] = x_final[r * dm + c] * rf;
            nf_real[r * dm + c] = x_final_real[r * dm + c] * rf_real;
        }
    }
    let nf_mat = Matrix::new(nf.clone(), n_s_vars, nm);

    // W_unemb: small reals → fp8, per-tensor scale s_unemb (dm×V).
    let real: Vec<f64> = (0..dm * v).map(|_| (f64::rand(&mut rng) - 0.5) * 0.4).collect();
    let mxw = real.iter().fold(0.0f64, |a, x| a.max(x.abs()));
    let s_unemb = (256.0 / mxw).log2().floor() as i32;
    let w_unemb_fp8: Vec<crate::fp8::Fp8> =
        real.iter().map(|&val| crate::fp8::Fp8::quantize(val * 2f64.powi(s_unemb))).collect();
    let w_unemb: Vec<B> = w_unemb_fp8.iter().map(|q| q.to_field::<B>()).collect();
    let w_unemb_mat = Matrix::new(w_unemb.clone(), nm, nv);
    let (wup, wuc) = commit(&pcs, &w_unemb_mat);

    // logits_prod = nf·W_unemb; logits_real = logits_prod·2^-s_w is the REAL
    // logit vector the softmax is taken of.
    //
    // `nf` and `W_unemb` are field embeddings of VALUES (`Dyadic::to_field`),
    // not of their fixed-point integers, so the only value scale-up in the
    // product is the fp8 per-tensor scale `s_unemb`. Dividing by the nf frac
    // as well (the old `inf + r_frac + s_unemb`) drove `logits_real` to a
    // ~2^-40 dyadic with a >64-bit numerator — not representable at ANY
    // frac, which is what made the wide-exp digits pseudo-random and the
    // proven softmax degenerate.
    let logits_prod = matmul(&nf_mat, &w_unemb_mat); // S×V
    let s_w = s_unemb; // undo the fp8 per-tensor scale → real logit
    let inv_sw = pow2::<B>(-s_w);
    let logits_real: Vec<B> = logits_prod.evals.iter().map(|&z| z * inv_sw).collect();

    // exp / Σexp / softmax / grad_logits, all consistent with the requant.
    // The wide-exp cfg is sized from the logits' OWN dyadic scale.
    let (_exp_cfg, tables, exp_int, sum_exp_int) = lm_head_wide_exp(&logits_real, s, v);
    let sum_exp_field: Vec<B> = sum_exp_int.iter().map(|&d| B::from(d as u64)).collect();
    let target: Vec<usize> = (0..s).map(|_| (u16::rand(&mut rng) as usize) % v).collect();
    let two_f = 1i128 << softmax_frac;
    let inv = pow2::<B>(-(softmax_frac as i32));
    let mut grad_logits = vec![B::from(0u64); s * v];
    for i in 0..s {
        let d = sum_exp_int[i] as i128;
        for j in 0..v {
            let q = crate::stark::requant_ext::round_div_i128(exp_int[i * v + j] * two_f, d);
            let sm = B::from(q as u64) * inv;
            let oh = if j == target[i] { B::from(1u64) } else { B::from(0u64) };
            grad_logits[i * v + j] = sm - oh;
        }
    }
    let onehot: Vec<B> =
        (0..s * v).map(|i| if i % v == target[i / v] { B::from(1u64) } else { B::from(0u64) }).collect();

    // grad_logits_prod = grad_logits · 2^-s_w (grad w.r.t. the matmul output).
    let grad_logits_prod: Vec<B> = grad_logits.iter().map(|&g| g * inv_sw).collect();
    let glp_mat = Matrix::new(grad_logits_prod.clone(), n_s_vars, nv);

    // grad_nf = grad_logits_prod · W_unembᵀ (S×dm).
    let mut grad_nf = vec![B::from(0u64); s * dm];
    for i in 0..s {
        for k in 0..dm {
            grad_nf[i * dm + k] = (0..v).map(|j| grad_logits_prod[i * v + j] * w_unemb[k * v + j]).sum();
        }
    }

    // grad_x_final = d-RMSNorm VJP of grad_nf.
    let mut grad_x_final = vec![B::from(0u64); s * dm];
    for r in 0..s {
        let row = &x_final[r * dm..(r + 1) * dm];
        let ss: B = row.iter().map(|&val| val * val).sum();
        let s_field = ss * inv_n + eps_field;
        let rr = &x_final_real[r * dm..(r + 1) * dm];
        let s_real = rr.iter().map(|val| val * val).sum::<f64>() / dm as f64 + 1.0 / 2f64.powi(ms_frac as i32);
        let rmv = rms.prove_rsqrt_at(s_field, s_real, ms_frac);
        let rf: B = fixed_point_to_field(false, rmv, rms.r_frac);
        let dot: B = (0..dm).map(|c| grad_nf[r * dm + c] * x_final[r * dm + c]).sum();
        let cr = rf * rf * rf * inv_n * dot;
        for c in 0..dm {
            grad_x_final[r * dm + c] = rf * grad_nf[r * dm + c] - cr * x_final[r * dm + c];
        }
    }

    let (xp, xc) = commit(&pcs, &Matrix::new(x_final.clone(), n_s_vars, nm));
    let point: Vec<E> = (0..n_s_vars + nm).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let grad_x_final_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&grad_x_final, &point) };

    let wit = ModelHeadBwdWitness {
        n_s_vars, n_model_vars: nm, n_vocab_vars: nv, rms, x_final: &x_final, x_final_real: &x_final_real,
        nf: &nf_mat, grad_nf: &grad_nf, grad_logits_prod: &glp_mat, w_unemb: &w_unemb_mat, wunemb_prover: &wup,
        s_w, logits_real: &logits_real, exp_int: &exp_int, sum_exp_int: &sum_exp_int, sum_exp_field: &sum_exp_field,
        token_ids: &target, softmax_frac, tables: &tables,
    };
    let mut pt = Transcript::new(b"model-head-bwd");
    let (x_claim, proof) = prove_model_head_backward_ext(&pcs, &wit, &grad_x_final_claim, &mut pt);
    assert_eq!(x_claim.value, eval_base_at_ext(&x_final, &x_claim.point), "x_final == committed x_final MLE");

    let vp = ModelHeadBwdVerify {
        rms, wunemb_c: &wuc, s_w, token_ids: &target, sum_exp_int: &sum_exp_int, sum_exp_field: &sum_exp_field,
        softmax_frac, tables: &tables, n_s_vars, n_model_vars: nm, n_vocab_vars: nv,
    };
    let mut vt = Transcript::new(b"model-head-bwd");
    let xv = verify_model_head_backward_ext(&pcs, &vp, &grad_x_final_claim, &mut vt, &proof).expect("honest verifies");
    assert_eq!((xv.point.clone(), xv.value), (x_claim.point.clone(), x_claim.value));

    // x_final opens against its commitment.
    let mut ot = Transcript::new(b"anchor");
    let (val, op) = pcs.open_ext(&xp, &xv.point, &mut ot);
    assert_eq!(val, xv.value);
    let mut avt = Transcript::new(b"anchor");
    assert!(pcs.verify_ext(&xc, &xv.point, xv.value, &op, n_s_vars + nm, &mut avt), "x_final opens");

    // Tampered grad_x_final claim must break the x_final anchor.
    let bad = EvalClaim { point, value: grad_x_final_claim.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"model-head-bwd");
    let broke = match verify_model_head_backward_ext(&pcs, &vp, &bad, &mut vt2, &proof) {
        None => true,
        Some(xb) => xb.value != eval_base_at_ext(&x_final, &xb.point),
    };
    assert!(broke, "tampered grad_x_final must break the reduction");

    // `s_w` is a CALLER-SUPPLIED scalar derived from the unembedding's
    // quantization, and it multiplies the CE claim on both sides
    // (`unscale_ext`, twice). See `absorb_head_scale` (M0_REVIEW claim 6,
    // sibling sweep).
    //
    // HONEST STATUS: this gate is a REGRESSION GUARD, not a mutation-sensitive
    // one. Emptying `absorb_head_scale` leaves it passing, because scaling the
    // claim by 2^s_w already changes its VALUE and the CE / wide-exp checks
    // below reject the mismatch — i.e. `s_w` was effectively bound by the
    // claim arithmetic all along. The absorb is kept because it makes the
    // scale part of the transcript-committed STATEMENT (the same reason as
    // `WideExpConfig::absorb`), which the value-level rejection does not: two
    // parties who both take `s_w` from the prover's struct agree on a wrong
    // scale silently either way, and only the transcript records which one
    // the proof was made under.
    for delta in [-3i32, -1, 1, 5] {
        let vp_bad = ModelHeadBwdVerify { s_w: s_w + delta, ..vp };
        let mut vt3 = Transcript::new(b"model-head-bwd");
        match verify_model_head_backward_ext(&pcs, &vp_bad, &grad_x_final_claim, &mut vt3, &proof) {
            None => {}
            Some(xb) => assert_ne!(
                xb.point, x_claim.point,
                "a verifier at s_w={} for a proof at s_w={s_w} reproduced the prover's anchor \
                 point: the head scale is not in the transcript",
                s_w + delta
            ),
        }
    }
}

#[test]
fn model_head_backward_single_row_verifies_and_rejects() {
    run(1);
}

#[test]
fn model_head_backward_multi_row_verifies_and_rejects() {
    run(2);
}

// ---- layer backward (increment 2) helpers + test ----

fn fld(v: i64) -> B {
    if v < 0 { -B::from((-v) as u64) } else { B::from(v as u64) }
}
fn sig<R: ark_std::rand::Rng>(rng: &mut R) -> B {
    fld(i64::from(u16::rand(rng) % 8) - 4)
}

/// RMSNorm forward (field + real), matching the block backwards' rsqrt.
fn rmsnorm(x: &[B], x_real: &[f64], rms: &RmsNormParams, s: usize, dm: usize, nm: usize) -> (Vec<B>, Vec<f64>) {
    let ms_frac = 2 * rms.in_frac + nm as u32;
    let eps_field: B = fixed_point_to_field(false, 1, ms_frac);
    let inv_n = pow2::<B>(-(nm as i32));
    let mut n = vec![B::from(0u64); s * dm];
    let mut n_real = vec![0.0f64; s * dm];
    for r in 0..s {
        let row = &x[r * dm..(r + 1) * dm];
        let ss: B = row.iter().map(|&v| v * v).sum();
        let s_field = ss * inv_n + eps_field;
        let rr = &x_real[r * dm..(r + 1) * dm];
        let s_real = rr.iter().map(|v| v * v).sum::<f64>() / dm as f64 + 1.0 / 2f64.powi(ms_frac as i32);
        let rmv = rms.prove_rsqrt_at(s_field, s_real, ms_frac);
        let rf: B = fixed_point_to_field(false, rmv, rms.r_frac);
        let rf_real = rmv as f64 / 2f64.powi(rms.r_frac as i32);
        for c in 0..dm {
            n[r * dm + c] = x[r * dm + c] * rf;
            n_real[r * dm + c] = x_real[r * dm + c] * rf_real;
        }
    }
    (n, n_real)
}

/// d-RMSNorm VJP: grad_x = drmsnorm(grad_normed, x).
fn drmsnorm(grad_normed: &[B], x: &[B], x_real: &[f64], rms: &RmsNormParams, s: usize, dm: usize, nm: usize) -> Vec<B> {
    let ms_frac = 2 * rms.in_frac + nm as u32;
    let eps_field: B = fixed_point_to_field(false, 1, ms_frac);
    let inv_n = pow2::<B>(-(nm as i32));
    let mut grad_x = vec![B::from(0u64); s * dm];
    for r in 0..s {
        let row = &x[r * dm..(r + 1) * dm];
        let ss: B = row.iter().map(|&v| v * v).sum();
        let s_field = ss * inv_n + eps_field;
        let rr = &x_real[r * dm..(r + 1) * dm];
        let s_real = rr.iter().map(|v| v * v).sum::<f64>() / dm as f64 + 1.0 / 2f64.powi(ms_frac as i32);
        let rmv = rms.prove_rsqrt_at(s_field, s_real, ms_frac);
        let rf: B = fixed_point_to_field(false, rmv, rms.r_frac);
        let dot: B = (0..dm).map(|c| grad_normed[r * dm + c] * x[r * dm + c]).sum();
        let cr = rf * rf * rf * inv_n * dot;
        for c in 0..dm {
            grad_x[r * dm + c] = rf * grad_normed[r * dm + c] - cr * x[r * dm + c];
        }
    }
    grad_x
}

fn bf16_inf(x_bf16: &[Bf16]) -> u32 {
    x_bf16
        .iter()
        .map(|b| { let (_, m, k) = b.dyadic(); if m != 0 && k < 0 { (-k) as u32 } else { 0 } })
        .max()
        .unwrap_or(0)
        .max(1)
}

/// Full-layer backward: a `grad_a` (= dL/da) claim reduces up through the MLP +
/// attention block backwards with the two residual gradient accumulations to the
/// `grad_x3` (= dL/dx3) claim, opening a/x2/Q/K/V/P + all seven weights. The
/// produced grad_x3 matches the arbitrary output grad; all anchors open; a
/// tampered grad_a is rejected.
#[allow(clippy::too_many_arguments)]
fn run_layer(n_s_vars: usize) {
    use crate::lookup::Table;
    use crate::stark::mlp::base::silu_ref;
    use crate::stark::train::ext::silu_prime_ref;
    use crate::transpose::transpose_evals;
    let (ns, nm, nd, nf) = (n_s_vars, 2usize, 1usize, 3usize); // dm=4, d=2, dff=8
    let (s, dm, d, dff) = (1usize << ns, 1usize << nm, 1usize << nd, 1usize << nf);
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();

    // Layer input a + interior x2, both bf16 committed (clean level: x2 is an
    // independent committed activation, not tied to a via a real residual).
    let a_bf16: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
    let a: Vec<B> = a_bf16.iter().map(|q| q.to_field::<B>()).collect();
    let a_real: Vec<f64> = a_bf16.iter().map(|q| q.dequantize()).collect();
    let rms_a = RmsNormParams { n_col: nm, in_frac: bf16_inf(&a_bf16), r_frac: 16, eps_magnitude: 1, accuracy_bits: 8 };
    let x2_bf16: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
    let x2: Vec<B> = x2_bf16.iter().map(|q| q.to_field::<B>()).collect();
    let x2_real: Vec<f64> = x2_bf16.iter().map(|q| q.dequantize()).collect();
    let rms_x2 = RmsNormParams { n_col: nm, in_frac: bf16_inf(&x2_bf16), r_frac: 16, eps_magnitude: 1, accuracy_bits: 8 };

    // Weights (small ints) + attention activations Q/K/V/P (small ints).
    let wq: Vec<B> = (0..dm * d).map(|_| sig(&mut rng)).collect();
    let wk: Vec<B> = (0..dm * d).map(|_| sig(&mut rng)).collect();
    let wv: Vec<B> = (0..dm * d).map(|_| sig(&mut rng)).collect();
    let wo: Vec<B> = (0..d * dm).map(|_| sig(&mut rng)).collect();
    let q: Vec<B> = (0..s * d).map(|_| sig(&mut rng)).collect();
    let k: Vec<B> = (0..s * d).map(|_| sig(&mut rng)).collect();
    let vv: Vec<B> = (0..s * d).map(|_| sig(&mut rng)).collect();
    let p: Vec<B> = (0..s * s).map(|_| sig(&mut rng)).collect();
    let wgate_i: Vec<i64> = (0..dm * dff).map(|_| i64::from(u16::rand(&mut rng) % 8) - 4).collect();
    let wup_i: Vec<i64> = (0..dm * dff).map(|_| i64::from(u16::rand(&mut rng) % 8) - 4).collect();
    let wdown_i: Vec<i64> = (0..dff * dm).map(|_| i64::from(u16::rand(&mut rng) % 8) - 4).collect();
    let wgate: Vec<B> = wgate_i.iter().map(|&v| fld(v)).collect();
    let wup: Vec<B> = wup_i.iter().map(|&v| fld(v)).collect();
    let wdown: Vec<B> = wdown_i.iter().map(|&v| fld(v)).collect();

    // The layer's output gradient dL/dx3 (arbitrary small).
    let grad_x3: Vec<B> = (0..s * dm).map(|_| sig(&mut rng)).collect();

    // ---- MLP block backward reference (input x2, grad_out = dL/dx3) ----
    let (normed, normed_real) = rmsnorm(&x2, &x2_real, &rms_x2, s, dm, nm);
    let normed_mat = Matrix::new(normed.clone(), ns, nm);
    let wgate_mat = Matrix::new(wgate.clone(), nm, nf);
    let wup_mat = Matrix::new(wup.clone(), nm, nf);
    let wdown_mat = Matrix::new(wdown.clone(), nf, nm);
    let gate_field = matmul(&normed_mat, &wgate_mat).evals;
    let up: Vec<B> = matmul(&normed_mat, &wup_mat).evals;
    let mut gate_real = vec![0.0f64; s * dff];
    for i in 0..s {
        for j in 0..dff {
            gate_real[i * dff + j] = (0..dm).map(|kk| normed_real[i * dm + kk] * wgate_i[kk * dff + j] as f64).sum();
        }
    }
    let out_frac = 24u32;
    let qf = |x: f64| fixed_point_to_field::<B>(x < 0.0, (x.abs() * 2f64.powi(out_frac as i32)).round() as u64, out_frac);
    let silu: Vec<B> = gate_real.iter().map(|&g| qf(silu_ref(g))).collect();
    let silu_prime: Vec<B> = gate_real.iter().map(|&g| qf(silu_prime_ref(g))).collect();
    let mut idx: Vec<usize> = (0..s * dff).collect();
    use ark_ff::{BigInteger, PrimeField};
    idx.sort_by(|&a, &b| gate_field[a].into_bigint().cmp(&gate_field[b].into_bigint()));
    idx.dedup_by(|&mut a, &mut b| gate_field[a] == gate_field[b]);
    let silu_table = Table { inputs: idx.iter().map(|&i| gate_field[i]).collect(), outputs: idx.iter().map(|&i| silu[i]).collect() };
    let table_deriv = Table { inputs: idx.iter().map(|&i| gate_field[i]).collect(), outputs: idx.iter().map(|&i| silu_prime[i]).collect() };
    // backward acts.
    let mut grad_h = vec![B::from(0u64); s * dff];
    for i in 0..s {
        for kff in 0..dff {
            grad_h[i * dff + kff] = (0..dm).map(|jdm| grad_x3[i * dm + jdm] * wdown[kff * dm + jdm]).sum();
        }
    }
    let grad_silu: Vec<B> = (0..s * dff).map(|i| grad_h[i] * up[i]).collect();
    let grad_up: Vec<B> = (0..s * dff).map(|i| grad_h[i] * silu[i]).collect();
    let grad_gate: Vec<B> = (0..s * dff).map(|i| grad_silu[i] * silu_prime[i]).collect();
    let mut grad_normed_g_m = vec![B::from(0u64); s * dm];
    let mut grad_normed_u_m = vec![B::from(0u64); s * dm];
    for i in 0..s {
        for kdm in 0..dm {
            grad_normed_g_m[i * dm + kdm] = (0..dff).map(|jff| grad_gate[i * dff + jff] * wgate[kdm * dff + jff]).sum();
            grad_normed_u_m[i * dm + kdm] = (0..dff).map(|jff| grad_up[i * dff + jff] * wup[kdm * dff + jff]).sum();
        }
    }
    let grad_normed_mlp: Vec<B> = (0..s * dm).map(|i| grad_normed_g_m[i] + grad_normed_u_m[i]).collect();
    let grad_x_mlp = drmsnorm(&grad_normed_mlp, &x2, &x2_real, &rms_x2, s, dm, nm);

    // dL/dx2 = dL/dx3 + grad_x_mlp (residual accumulation).
    let grad_x2: Vec<B> = (0..s * dm).map(|i| grad_x3[i] + grad_x_mlp[i]).collect();

    // ---- attention block backward reference (input a, grad_out = dL/dx2) ----
    let mut grad_av = vec![B::from(0u64); s * d];
    for i in 0..s { for c in 0..d { grad_av[i * d + c] = (0..dm).map(|j| grad_x2[i * dm + j] * wo[c * dm + j]).sum(); } }
    let mut grad_p = vec![B::from(0u64); s * s];
    for i in 0..s { for j in 0..s { grad_p[i * s + j] = (0..d).map(|c| grad_av[i * d + c] * vv[j * d + c]).sum(); } }
    let mut grad_v = vec![B::from(0u64); s * d];
    for j in 0..s { for c in 0..d { grad_v[j * d + c] = (0..s).map(|i| p[i * s + j] * grad_av[i * d + c]).sum(); } }
    let mut grad_scores = vec![B::from(0u64); s * s];
    for i in 0..s {
        let dot: B = (0..s).map(|j| p[i * s + j] * grad_p[i * s + j]).sum();
        for j in 0..s { grad_scores[i * s + j] = p[i * s + j] * grad_p[i * s + j] - p[i * s + j] * dot; }
    }
    let mut grad_q = vec![B::from(0u64); s * d];
    for i in 0..s { for c in 0..d { grad_q[i * d + c] = (0..s).map(|j| grad_scores[i * s + j] * k[j * d + c]).sum(); } }
    let mut grad_k = vec![B::from(0u64); s * d];
    for j in 0..s { for c in 0..d { grad_k[j * d + c] = (0..s).map(|i| grad_scores[i * s + j] * q[i * d + c]).sum(); } }
    let bwd_in = |grad: &[B], w: &[B]| -> Vec<B> {
        let mut out = vec![B::from(0u64); s * dm];
        for i in 0..s { for c in 0..dm { out[i * dm + c] = (0..d).map(|j| grad[i * d + j] * w[c * d + j]).sum(); } }
        out
    };
    let grad_normed_q = bwd_in(&grad_q, &wq);
    let grad_normed_k = bwd_in(&grad_k, &wk);
    let grad_normed_v = bwd_in(&grad_v, &wv);
    let grad_normed_attn: Vec<B> = (0..s * dm).map(|i| grad_normed_q[i] + grad_normed_k[i] + grad_normed_v[i]).collect();
    let grad_x_attn = drmsnorm(&grad_normed_attn, &a, &a_real, &rms_a, s, dm, nm);

    // dL/da = dL/dx2 + grad_x_attn (residual accumulation) = the driver.
    let grad_a: Vec<B> = (0..s * dm).map(|i| grad_x2[i] + grad_x_attn[i]).collect();

    // ---- matrices + commits ----
    let q_mat = Matrix::new(q.clone(), ns, nd);
    let k_mat = Matrix::new(k.clone(), ns, nd);
    let v_mat = Matrix::new(vv.clone(), ns, nd);
    let p_mat = Matrix::new(p.clone(), ns, ns);
    let p_t = Matrix::new(transpose_evals(&p, ns, ns), ns, ns);
    let v_t = Matrix::new(transpose_evals(&vv, ns, nd), nd, ns);
    let grad_scores_mat = Matrix::new(grad_scores.clone(), ns, ns);
    let grad_scores_t = Matrix::new(transpose_evals(&grad_scores, ns, ns), ns, ns);
    let grad_av_mat = Matrix::new(grad_av.clone(), ns, nd);
    let grad_q_mat = Matrix::new(grad_q.clone(), ns, nd);
    let grad_k_mat = Matrix::new(grad_k.clone(), ns, nd);
    let grad_v_mat = Matrix::new(grad_v.clone(), ns, nd);
    let grad_x2_mat = Matrix::new(grad_x2.clone(), ns, nm);
    let grad_x3_mat = Matrix::new(grad_x3.clone(), ns, nm);
    let wq_mat = Matrix::new(wq.clone(), nm, nd);
    let wk_mat = Matrix::new(wk.clone(), nm, nd);
    let wv_mat = Matrix::new(wv.clone(), nm, nd);
    let wo_mat = Matrix::new(wo.clone(), nd, nm);
    let grad_gate_mat = Matrix::new(grad_gate.clone(), ns, nf);
    let grad_up_mat = Matrix::new(grad_up.clone(), ns, nf);
    let grad_silu_mat = Matrix::new(grad_silu.clone(), ns, nf);
    let silu_prime_mat = Matrix::new(silu_prime.clone(), ns, nf);
    let silu_mat = Matrix::new(silu.clone(), ns, nf);
    let up_mat = Matrix::new(up.clone(), ns, nf);
    let grad_h_mat = Matrix::new(grad_h.clone(), ns, nf);

    let (ap, ac) = commit(&pcs, &Matrix::new(a.clone(), ns, nm));
    let (x2p, x2c) = commit(&pcs, &Matrix::new(x2.clone(), ns, nm));
    let (wqp, wqc) = commit(&pcs, &wq_mat);
    let (wkp, wkc) = commit(&pcs, &wk_mat);
    let (wvp, wvc) = commit(&pcs, &wv_mat);
    let (wop, woc) = commit(&pcs, &wo_mat);
    let (qp, qc) = commit(&pcs, &q_mat);
    let (kp, kc) = commit(&pcs, &k_mat);
    let (vp_, vc) = commit(&pcs, &v_mat);
    let (pp, pc) = commit(&pcs, &p_mat);
    let (wgp, wgc) = commit(&pcs, &wgate_mat);
    let (wupp, wuc) = commit(&pcs, &wup_mat);
    let (wdp, wdc) = commit(&pcs, &wdown_mat);

    let attn_wit = AttnBlockBwdWitness {
        n_s_vars: ns, n_model_vars: nm, n_dim_vars: nd, rms: rms_a, x: &a, x_real: &a_real,
        grad_normed: &grad_normed_attn, grad_normed_q: &grad_normed_q, grad_normed_k: &grad_normed_k,
        grad_q: &grad_q_mat, grad_k: &grad_k_mat, grad_v: &grad_v_mat, q: &q_mat, k: &k_mat, v_t: &v_t, p: &p_mat,
        p_t: &p_t, grad_p: &grad_p, grad_scores: &grad_scores_mat, grad_scores_t: &grad_scores_t,
        grad_av: &grad_av_mat, grad_out: &grad_x2_mat,
    };
    let mlp_wit = MlpBlockBwdWitness {
        n_s_vars: ns, n_model_vars: nm, n_ff_vars: nf, rms: rms_x2, x: &x2, x_real: &x2_real, normed: &normed_mat,
        grad_normed: &grad_normed_mlp, grad_normed_g: &grad_normed_g_m, grad_gate: &grad_gate_mat, grad_up: &grad_up_mat,
        grad_silu: &grad_silu_mat, silu_prime: &silu_prime_mat, gate_field: &gate_field, silu: &silu_mat, up: &up_mat,
        grad_h: &grad_h_mat, grad_out: &grad_x3_mat, silu_table: &silu_table, table_deriv: &table_deriv,
    };
    let wit = LayerBwdWitness {
        n_s_vars: ns, n_model_vars: nm, attn: &attn_wit, mlp: &mlp_wit, grad_x_attn: &grad_x_attn, grad_x2: &grad_x2,
        grad_x_mlp: &grad_x_mlp, grad_x3: &grad_x3,
    };
    let attn_w = AttnBlockBwdWeights {
        wq: &wq_mat, wq_prover: &wqp, wk: &wk_mat, wk_prover: &wkp, wv: &wv_mat, wv_prover: &wvp, wo: &wo_mat,
        wo_prover: &wop,
    };
    let mlp_w = BwdWeights {
        w_gate: &wgate_mat, wgate_prover: &wgp, w_up: &wup_mat, wup_prover: &wupp, w_down: &wdown_mat,
        wdown_prover: &wdp,
    };

    let point: Vec<E> = (0..ns + nm).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let grad_a_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&grad_a, &point) };

    let mut pt = Transcript::new(b"layer-bwd");
    let (claims, proof) = prove_layer_backward_ext(&pcs, &wit, &attn_w, &mlp_w, &grad_a_claim, &mut pt);
    assert_eq!(claims.grad_x3.value, eval_base_at_ext(&grad_x3, &claims.grad_x3.point), "grad_x3 == arbitrary output grad");
    assert_eq!(claims.a.value, eval_base_at_ext(&a, &claims.a.point), "a anchor");
    assert_eq!(claims.x2.value, eval_base_at_ext(&x2, &claims.x2.point), "x2 anchor");

    let attn_vw = AttnBlockBwdVerifyWeights { wq_c: &wqc, wk_c: &wkc, wv_c: &wvc, wo_c: &woc };
    let mlp_bvw = crate::stark::mlp::backward_ext::BwdVerifyWeights { wgate_c: &wgc, wup_c: &wuc, wdown_c: &wdc };
    let mlp_vp = MlpBlockBwdVerify {
        weights: &mlp_bvw, silu_table: &silu_table, table_deriv: &table_deriv,
        // A5: the PUBLIC pointwise spec of the two activation tables. The
        // gate is `normed·Wgate` with integer weights, so it decodes at the
        // normed frac; the tables are written at `out_frac`.
        gate_frac: rms_x2.in_frac + rms_x2.r_frac, act_out_frac: out_frac,
        rms: rms_x2, n_s_vars: ns,
        n_model_vars: nm, n_ff_vars: nf,
    };
    let vp = LayerBwdVerify { n_s_vars: ns, n_model_vars: nm, n_dim_vars: nd, rms_a, attn_weights: &attn_vw, mlp: &mlp_vp };
    let mut vt = Transcript::new(b"layer-bwd");
    let out = verify_layer_backward_ext(&pcs, &vp, &grad_a_claim, &mut vt, &proof).expect("honest layer verifies");
    assert_eq!((out.grad_x3.point.clone(), out.grad_x3.value), (claims.grad_x3.point.clone(), claims.grad_x3.value));

    // Every anchor opens against its commitment.
    for (name, prover, comm, claim, arity) in [
        ("a", &ap, &ac, &out.a, ns + nm),
        ("x2", &x2p, &x2c, &out.x2, ns + nm),
        ("q", &qp, &qc, &out.q, ns + nd),
        ("k", &kp, &kc, &out.k, ns + nd),
        ("v", &vp_, &vc, &out.v, ns + nd),
        ("p", &pp, &pc, &out.p, 2 * ns),
    ] {
        let mut ot = Transcript::new(b"anchor");
        let (val, op) = pcs.open_ext(prover, &claim.point, &mut ot);
        assert_eq!(val, claim.value, "{name} open value");
        let mut avt = Transcript::new(b"anchor");
        assert!(pcs.verify_ext(comm, &claim.point, claim.value, &op, arity, &mut avt), "{name} opens");
    }

    // Tampered grad_a must break the reduction.
    let bad = EvalClaim { point, value: grad_a_claim.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"layer-bwd");
    let broke = match verify_layer_backward_ext(&pcs, &vp, &bad, &mut vt2, &proof) {
        None => true,
        Some(c) => c.grad_x3.value != eval_base_at_ext(&grad_x3, &c.grad_x3.point) || c.a.value != eval_base_at_ext(&a, &c.a.point),
    };
    assert!(broke, "tampered grad_a must break the layer reduction");
}

#[test]
fn layer_backward_single_row_verifies_and_rejects() {
    run_layer(1);
}

#[test]
fn layer_backward_multi_row_verifies_and_rejects() {
    run_layer(2);
}

// ---- full-model spine (increment 3): owning per-layer store + end-to-end test ----

/// All owned data + committed anchors for ONE layer's backward (so a `Vec` of
/// these can back a `Vec<LayerBwdWitness>` across the spine loop).
struct OwnedLayer {
    ns: usize,
    nm: usize,
    nd: usize,
    nf: usize,
    rms_a: RmsNormParams,
    rms_x2: RmsNormParams,
    a: Vec<B>,
    a_real: Vec<f64>,
    x2: Vec<B>,
    x2_real: Vec<f64>,
    // mlp
    normed_mat: Matrix<B>,
    gate_field: Vec<B>,
    up_mat: Matrix<B>,
    silu_mat: Matrix<B>,
    silu_prime_mat: Matrix<B>,
    grad_gate_mat: Matrix<B>,
    grad_up_mat: Matrix<B>,
    grad_silu_mat: Matrix<B>,
    grad_h_mat: Matrix<B>,
    grad_normed_mlp: Vec<B>,
    grad_normed_g_m: Vec<B>,
    silu_table: crate::lookup::Table<B>,
    table_deriv: crate::lookup::Table<B>,
    // attn
    q_mat: Matrix<B>,
    k_mat: Matrix<B>,
    v_mat: Matrix<B>,
    p_mat: Matrix<B>,
    p_t: Matrix<B>,
    v_t: Matrix<B>,
    grad_scores_mat: Matrix<B>,
    grad_scores_t: Matrix<B>,
    grad_av_mat: Matrix<B>,
    grad_q_mat: Matrix<B>,
    grad_k_mat: Matrix<B>,
    grad_v_mat: Matrix<B>,
    grad_normed_attn: Vec<B>,
    grad_normed_q: Vec<B>,
    grad_normed_k: Vec<B>,
    grad_p: Vec<B>,
    // residual grads
    grad_x_attn: Vec<B>,
    grad_x2: Vec<B>,
    grad_x_mlp: Vec<B>,
    grad_x3: Vec<B>,
    grad_a: Vec<B>,
    grad_x2_mat: Matrix<B>,
    grad_x3_mat: Matrix<B>,
    // weights
    wq_mat: Matrix<B>,
    wk_mat: Matrix<B>,
    wv_mat: Matrix<B>,
    wo_mat: Matrix<B>,
    wgate_mat: Matrix<B>,
    wup_mat: Matrix<B>,
    wdown_mat: Matrix<B>,
    // provers + commitments
    ap: LigeroProverState<B>,
    ac: LigeroCommitment,
    x2p: LigeroProverState<B>,
    x2c: LigeroCommitment,
    qp: LigeroProverState<B>,
    qc: LigeroCommitment,
    kp: LigeroProverState<B>,
    kc: LigeroCommitment,
    vp: LigeroProverState<B>,
    vc: LigeroCommitment,
    pp: LigeroProverState<B>,
    pc: LigeroCommitment,
    wqp: LigeroProverState<B>,
    wqc: LigeroCommitment,
    wkp: LigeroProverState<B>,
    wkc: LigeroCommitment,
    wvp: LigeroProverState<B>,
    wvc: LigeroCommitment,
    wop: LigeroProverState<B>,
    woc: LigeroCommitment,
    wgp: LigeroProverState<B>,
    wgc: LigeroCommitment,
    wupp: LigeroProverState<B>,
    wuc: LigeroCommitment,
    wdp: LigeroProverState<B>,
    wdc: LigeroCommitment,
}

impl OwnedLayer {
    fn attn_wit(&self) -> AttnBlockBwdWitness<'_> {
        AttnBlockBwdWitness {
            n_s_vars: self.ns, n_model_vars: self.nm, n_dim_vars: self.nd, rms: self.rms_a, x: &self.a,
            x_real: &self.a_real, grad_normed: &self.grad_normed_attn, grad_normed_q: &self.grad_normed_q,
            grad_normed_k: &self.grad_normed_k, grad_q: &self.grad_q_mat, grad_k: &self.grad_k_mat,
            grad_v: &self.grad_v_mat, q: &self.q_mat, k: &self.k_mat, v_t: &self.v_t, p: &self.p_mat, p_t: &self.p_t,
            grad_p: &self.grad_p, grad_scores: &self.grad_scores_mat, grad_scores_t: &self.grad_scores_t,
            grad_av: &self.grad_av_mat, grad_out: &self.grad_x2_mat,
        }
    }
    fn mlp_wit(&self) -> MlpBlockBwdWitness<'_> {
        MlpBlockBwdWitness {
            n_s_vars: self.ns, n_model_vars: self.nm, n_ff_vars: self.nf, rms: self.rms_x2, x: &self.x2,
            x_real: &self.x2_real, normed: &self.normed_mat, grad_normed: &self.grad_normed_mlp,
            grad_normed_g: &self.grad_normed_g_m, grad_gate: &self.grad_gate_mat, grad_up: &self.grad_up_mat,
            grad_silu: &self.grad_silu_mat, silu_prime: &self.silu_prime_mat, gate_field: &self.gate_field,
            silu: &self.silu_mat, up: &self.up_mat, grad_h: &self.grad_h_mat, grad_out: &self.grad_x3_mat,
            silu_table: &self.silu_table, table_deriv: &self.table_deriv,
        }
    }
    fn attn_w(&self) -> AttnBlockBwdWeights<'_> {
        AttnBlockBwdWeights {
            wq: &self.wq_mat, wq_prover: &self.wqp, wk: &self.wk_mat, wk_prover: &self.wkp, wv: &self.wv_mat,
            wv_prover: &self.wvp, wo: &self.wo_mat, wo_prover: &self.wop,
        }
    }
    fn mlp_w(&self) -> BwdWeights<'_> {
        BwdWeights {
            w_gate: &self.wgate_mat, wgate_prover: &self.wgp, w_up: &self.wup_mat, wup_prover: &self.wupp,
            w_down: &self.wdown_mat, wdown_prover: &self.wdp,
        }
    }
}

/// Build one layer's full backward reference for a GIVEN output gradient
/// `grad_x3` (dL/dx3). Returns the owned layer (its `grad_a` is the layer input
/// gradient = the previous layer's `grad_x3`).
fn build_owned_layer<R: ark_std::rand::Rng>(pcs: &LigeroPcs, ns: usize, grad_x3: Vec<B>, rng: &mut R) -> OwnedLayer {
    use crate::stark::mlp::base::silu_ref;
    use crate::stark::train::ext::silu_prime_ref;
    use crate::transpose::transpose_evals;
    use ark_ff::{BigInteger, PrimeField};
    let (nm, nd, nf) = (2usize, 1usize, 3usize);
    let (s, dm, d, dff) = (1usize << ns, 1usize << nm, 1usize << nd, 1usize << nf);

    let a_bf16: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(rng) - 0.5) * 2.0)).collect();
    let a: Vec<B> = a_bf16.iter().map(|q| q.to_field::<B>()).collect();
    let a_real: Vec<f64> = a_bf16.iter().map(|q| q.dequantize()).collect();
    let rms_a = RmsNormParams { n_col: nm, in_frac: bf16_inf(&a_bf16), r_frac: 16, eps_magnitude: 1, accuracy_bits: 8 };
    let x2_bf16: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(rng) - 0.5) * 2.0)).collect();
    let x2: Vec<B> = x2_bf16.iter().map(|q| q.to_field::<B>()).collect();
    let x2_real: Vec<f64> = x2_bf16.iter().map(|q| q.dequantize()).collect();
    let rms_x2 = RmsNormParams { n_col: nm, in_frac: bf16_inf(&x2_bf16), r_frac: 16, eps_magnitude: 1, accuracy_bits: 8 };

    let wq: Vec<B> = (0..dm * d).map(|_| sig(rng)).collect();
    let wk: Vec<B> = (0..dm * d).map(|_| sig(rng)).collect();
    let wv: Vec<B> = (0..dm * d).map(|_| sig(rng)).collect();
    let wo: Vec<B> = (0..d * dm).map(|_| sig(rng)).collect();
    let q: Vec<B> = (0..s * d).map(|_| sig(rng)).collect();
    let k: Vec<B> = (0..s * d).map(|_| sig(rng)).collect();
    let vv: Vec<B> = (0..s * d).map(|_| sig(rng)).collect();
    let p: Vec<B> = (0..s * s).map(|_| sig(rng)).collect();
    let wgate_i: Vec<i64> = (0..dm * dff).map(|_| i64::from(u16::rand(rng) % 8) - 4).collect();
    let wup_i: Vec<i64> = (0..dm * dff).map(|_| i64::from(u16::rand(rng) % 8) - 4).collect();
    let wdown_i: Vec<i64> = (0..dff * dm).map(|_| i64::from(u16::rand(rng) % 8) - 4).collect();
    let wgate: Vec<B> = wgate_i.iter().map(|&v| fld(v)).collect();
    let wup: Vec<B> = wup_i.iter().map(|&v| fld(v)).collect();
    let wdown: Vec<B> = wdown_i.iter().map(|&v| fld(v)).collect();

    // MLP block backward reference (input x2, grad_out = grad_x3).
    let (normed, normed_real) = rmsnorm(&x2, &x2_real, &rms_x2, s, dm, nm);
    let normed_mat = Matrix::new(normed.clone(), ns, nm);
    let wgate_mat = Matrix::new(wgate.clone(), nm, nf);
    let wup_mat = Matrix::new(wup.clone(), nm, nf);
    let wdown_mat = Matrix::new(wdown.clone(), nf, nm);
    let gate_field = matmul(&normed_mat, &wgate_mat).evals;
    let up: Vec<B> = matmul(&normed_mat, &wup_mat).evals;
    let mut gate_real = vec![0.0f64; s * dff];
    for i in 0..s {
        for j in 0..dff {
            gate_real[i * dff + j] = (0..dm).map(|kk| normed_real[i * dm + kk] * wgate_i[kk * dff + j] as f64).sum();
        }
    }
    let out_frac = 24u32;
    let qf = |x: f64| fixed_point_to_field::<B>(x < 0.0, (x.abs() * 2f64.powi(out_frac as i32)).round() as u64, out_frac);
    let silu: Vec<B> = gate_real.iter().map(|&g| qf(silu_ref(g))).collect();
    let silu_prime: Vec<B> = gate_real.iter().map(|&g| qf(silu_prime_ref(g))).collect();
    let mut idx: Vec<usize> = (0..s * dff).collect();
    idx.sort_by(|&aa, &bb| gate_field[aa].into_bigint().cmp(&gate_field[bb].into_bigint()));
    idx.dedup_by(|&mut aa, &mut bb| gate_field[aa] == gate_field[bb]);
    let silu_table = crate::lookup::Table { inputs: idx.iter().map(|&i| gate_field[i]).collect(), outputs: idx.iter().map(|&i| silu[i]).collect() };
    let table_deriv = crate::lookup::Table { inputs: idx.iter().map(|&i| gate_field[i]).collect(), outputs: idx.iter().map(|&i| silu_prime[i]).collect() };
    let mut grad_h = vec![B::from(0u64); s * dff];
    for i in 0..s { for kff in 0..dff { grad_h[i * dff + kff] = (0..dm).map(|jdm| grad_x3[i * dm + jdm] * wdown[kff * dm + jdm]).sum(); } }
    let grad_silu: Vec<B> = (0..s * dff).map(|i| grad_h[i] * up[i]).collect();
    let grad_up: Vec<B> = (0..s * dff).map(|i| grad_h[i] * silu[i]).collect();
    let grad_gate: Vec<B> = (0..s * dff).map(|i| grad_silu[i] * silu_prime[i]).collect();
    let mut grad_normed_g_m = vec![B::from(0u64); s * dm];
    let mut grad_normed_u_m = vec![B::from(0u64); s * dm];
    for i in 0..s {
        for kdm in 0..dm {
            grad_normed_g_m[i * dm + kdm] = (0..dff).map(|jff| grad_gate[i * dff + jff] * wgate[kdm * dff + jff]).sum();
            grad_normed_u_m[i * dm + kdm] = (0..dff).map(|jff| grad_up[i * dff + jff] * wup[kdm * dff + jff]).sum();
        }
    }
    let grad_normed_mlp: Vec<B> = (0..s * dm).map(|i| grad_normed_g_m[i] + grad_normed_u_m[i]).collect();
    let grad_x_mlp = drmsnorm(&grad_normed_mlp, &x2, &x2_real, &rms_x2, s, dm, nm);
    let grad_x2: Vec<B> = (0..s * dm).map(|i| grad_x3[i] + grad_x_mlp[i]).collect();

    // Attn block backward reference (input a, grad_out = grad_x2).
    let mut grad_av = vec![B::from(0u64); s * d];
    for i in 0..s { for c in 0..d { grad_av[i * d + c] = (0..dm).map(|j| grad_x2[i * dm + j] * wo[c * dm + j]).sum(); } }
    let mut grad_p = vec![B::from(0u64); s * s];
    for i in 0..s { for j in 0..s { grad_p[i * s + j] = (0..d).map(|c| grad_av[i * d + c] * vv[j * d + c]).sum(); } }
    let mut grad_v = vec![B::from(0u64); s * d];
    for j in 0..s { for c in 0..d { grad_v[j * d + c] = (0..s).map(|i| p[i * s + j] * grad_av[i * d + c]).sum(); } }
    let mut grad_scores = vec![B::from(0u64); s * s];
    for i in 0..s {
        let dot: B = (0..s).map(|j| p[i * s + j] * grad_p[i * s + j]).sum();
        for j in 0..s { grad_scores[i * s + j] = p[i * s + j] * grad_p[i * s + j] - p[i * s + j] * dot; }
    }
    let mut grad_q = vec![B::from(0u64); s * d];
    for i in 0..s { for c in 0..d { grad_q[i * d + c] = (0..s).map(|j| grad_scores[i * s + j] * k[j * d + c]).sum(); } }
    let mut grad_k = vec![B::from(0u64); s * d];
    for j in 0..s { for c in 0..d { grad_k[j * d + c] = (0..s).map(|i| grad_scores[i * s + j] * q[i * d + c]).sum(); } }
    let bwd_in = |grad: &[B], w: &[B]| -> Vec<B> {
        let mut out = vec![B::from(0u64); s * dm];
        for i in 0..s { for c in 0..dm { out[i * dm + c] = (0..d).map(|j| grad[i * d + j] * w[c * d + j]).sum(); } }
        out
    };
    let grad_normed_q = bwd_in(&grad_q, &wq);
    let grad_normed_k = bwd_in(&grad_k, &wk);
    let grad_normed_v = bwd_in(&grad_v, &wv);
    let grad_normed_attn: Vec<B> = (0..s * dm).map(|i| grad_normed_q[i] + grad_normed_k[i] + grad_normed_v[i]).collect();
    let grad_x_attn = drmsnorm(&grad_normed_attn, &a, &a_real, &rms_a, s, dm, nm);
    let grad_a: Vec<B> = (0..s * dm).map(|i| grad_x2[i] + grad_x_attn[i]).collect();

    let q_mat = Matrix::new(q.clone(), ns, nd);
    let k_mat = Matrix::new(k.clone(), ns, nd);
    let v_mat = Matrix::new(vv.clone(), ns, nd);
    let p_mat = Matrix::new(p.clone(), ns, ns);
    let p_t = Matrix::new(transpose_evals(&p, ns, ns), ns, ns);
    let v_t = Matrix::new(transpose_evals(&vv, ns, nd), nd, ns);
    let wq_mat = Matrix::new(wq.clone(), nm, nd);
    let wk_mat = Matrix::new(wk.clone(), nm, nd);
    let wv_mat = Matrix::new(wv.clone(), nm, nd);
    let wo_mat = Matrix::new(wo.clone(), nd, nm);
    let (ap, ac) = commit(pcs, &Matrix::new(a.clone(), ns, nm));
    let (x2p, x2c) = commit(pcs, &Matrix::new(x2.clone(), ns, nm));
    let (qp, qc) = commit(pcs, &q_mat);
    let (kp, kc) = commit(pcs, &k_mat);
    let (vp, vc) = commit(pcs, &v_mat);
    let (pp, pc) = commit(pcs, &p_mat);
    let (wqp, wqc) = commit(pcs, &wq_mat);
    let (wkp, wkc) = commit(pcs, &wk_mat);
    let (wvp, wvc) = commit(pcs, &wv_mat);
    let (wop, woc) = commit(pcs, &wo_mat);
    let (wgp, wgc) = commit(pcs, &wgate_mat);
    let (wupp, wuc) = commit(pcs, &wup_mat);
    let (wdp, wdc) = commit(pcs, &wdown_mat);

    OwnedLayer {
        ns, nm, nd, nf, rms_a, rms_x2, a, a_real, x2, x2_real, normed_mat, gate_field,
        up_mat: Matrix::new(up, ns, nf), silu_mat: Matrix::new(silu, ns, nf),
        silu_prime_mat: Matrix::new(silu_prime, ns, nf), grad_gate_mat: Matrix::new(grad_gate, ns, nf),
        grad_up_mat: Matrix::new(grad_up, ns, nf), grad_silu_mat: Matrix::new(grad_silu, ns, nf),
        grad_h_mat: Matrix::new(grad_h, ns, nf), grad_normed_mlp, grad_normed_g_m, silu_table, table_deriv,
        q_mat, k_mat, v_mat, p_mat, p_t, v_t, grad_scores_mat: Matrix::new(grad_scores.clone(), ns, ns),
        grad_scores_t: Matrix::new(transpose_evals(&grad_scores, ns, ns), ns, ns),
        grad_av_mat: Matrix::new(grad_av, ns, nd), grad_q_mat: Matrix::new(grad_q, ns, nd),
        grad_k_mat: Matrix::new(grad_k, ns, nd), grad_v_mat: Matrix::new(grad_v, ns, nd), grad_normed_attn,
        grad_normed_q, grad_normed_k, grad_p, grad_x_attn, grad_x2: grad_x2.clone(), grad_x_mlp,
        grad_x3: grad_x3.clone(), grad_a, grad_x2_mat: Matrix::new(grad_x2, ns, nm),
        grad_x3_mat: Matrix::new(grad_x3, ns, nm), wq_mat, wk_mat, wv_mat, wo_mat, wgate_mat, wup_mat, wdown_mat,
        ap, ac, x2p, x2c, qp, qc, kp, kc, vp, vc, pp, pc, wqp, wqc, wkp, wkc, wvp, wvc, wop, woc, wgp, wgc, wupp,
        wuc, wdp, wdc,
    }
}

/// THE full-model backward spine, end-to-end: build an `n_layers`-layer clean
/// model + head, drive the spine from a `grad_x0` claim, verify it reduces up
/// through every layer + the head, and open x0 (layer-0 `a`) + x_final +
/// W_unemb + every layer weight/activation. A tampered `grad_x0` is rejected.
fn run_model(ns: usize, n_layers: usize) {
    let (nm, nv) = (2usize, 3usize); // dm=4, V=8
    let (s, dm, v) = (1usize << ns, 1usize << nm, 1usize << nv);
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();
    let softmax_frac = 20u32;

    // ---- head reference: x_final committed; grad_x_final drives the top layer ----
    let xf_bf16: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
    let x_final: Vec<B> = xf_bf16.iter().map(|q| q.to_field::<B>()).collect();
    let x_final_real: Vec<f64> = xf_bf16.iter().map(|q| q.dequantize()).collect();
    let inf = bf16_inf(&xf_bf16);
    let rms_f = RmsNormParams { n_col: nm, in_frac: inf, r_frac: 16, eps_magnitude: 1, accuracy_bits: 8 };
    let (nf, _nf_real) = rmsnorm(&x_final, &x_final_real, &rms_f, s, dm, nm);
    let nf_mat = Matrix::new(nf.clone(), ns, nm);
    let real: Vec<f64> = (0..dm * v).map(|_| (f64::rand(&mut rng) - 0.5) * 0.4).collect();
    let mxw = real.iter().fold(0.0f64, |a, x| a.max(x.abs()));
    let s_unemb = (256.0 / mxw).log2().floor() as i32;
    let w_unemb_fp8: Vec<crate::fp8::Fp8> = real.iter().map(|&val| crate::fp8::Fp8::quantize(val * 2f64.powi(s_unemb))).collect();
    let w_unemb: Vec<B> = w_unemb_fp8.iter().map(|q| q.to_field::<B>()).collect();
    let w_unemb_mat = Matrix::new(w_unemb.clone(), nm, nv);
    let (wup_h, wuc_h) = commit(&pcs, &w_unemb_mat);
    let logits_prod = matmul(&nf_mat, &w_unemb_mat);
    let s_w = s_unemb; // undo the fp8 per-tensor scale → real logit (see `run`)
    let inv_sw = pow2::<B>(-s_w);
    let logits_real: Vec<B> = logits_prod.evals.iter().map(|&z| z * inv_sw).collect();
    let (_exp_cfg, tables, exp_int, sum_exp_int) = lm_head_wide_exp(&logits_real, s, v);
    let sum_exp_field: Vec<B> = sum_exp_int.iter().map(|&d| B::from(d as u64)).collect();
    let target: Vec<usize> = (0..s).map(|_| (u16::rand(&mut rng) as usize) % v).collect();
    let two_f = 1i128 << softmax_frac;
    let inv = pow2::<B>(-(softmax_frac as i32));
    let mut grad_logits = vec![B::from(0u64); s * v];
    for i in 0..s {
        let d = sum_exp_int[i] as i128;
        for j in 0..v {
            let qd = crate::stark::requant_ext::round_div_i128(exp_int[i * v + j] * two_f, d);
            let sm = B::from(qd as u64) * inv;
            let oh = if j == target[i] { B::from(1u64) } else { B::from(0u64) };
            grad_logits[i * v + j] = sm - oh;
        }
    }
    let onehot: Vec<B> = (0..s * v).map(|i| if i % v == target[i / v] { B::from(1u64) } else { B::from(0u64) }).collect();
    let grad_logits_prod: Vec<B> = grad_logits.iter().map(|&g| g * inv_sw).collect();
    let glp_mat = Matrix::new(grad_logits_prod.clone(), ns, nv);
    let mut grad_nf = vec![B::from(0u64); s * dm];
    for i in 0..s { for k in 0..dm { grad_nf[i * dm + k] = (0..v).map(|j| grad_logits_prod[i * v + j] * w_unemb[k * v + j]).sum(); } }
    let grad_x_final = drmsnorm(&grad_nf, &x_final, &x_final_real, &rms_f, s, dm, nm);
    let (xfp, xfc) = commit(&pcs, &Matrix::new(x_final.clone(), ns, nm));

    // ---- layers (top-down): top layer's grad_x3 = grad_x_final ----
    let mut layers: Vec<OwnedLayer> = Vec::with_capacity(n_layers);
    let mut next_out = grad_x_final.clone(); // grad_x3 of the current (topmost unbuilt) layer
    for _ in 0..n_layers {
        let l = build_owned_layer(&pcs, ns, next_out.clone(), &mut rng);
        next_out = l.grad_a.clone(); // this layer's input grad = next-lower layer's grad_x3
        layers.push(l);
    }
    layers.reverse(); // now forward order (layer 0 first); layer 0's grad_a = grad_x0.
    let grad_x0 = layers[0].grad_a.clone();

    // Witnesses/weights in forward order.
    let attn_wits: Vec<_> = layers.iter().map(|l| l.attn_wit()).collect();
    let mlp_wits: Vec<_> = layers.iter().map(|l| l.mlp_wit()).collect();
    let layer_wits: Vec<LayerBwdWitness> = layers
        .iter()
        .enumerate()
        .map(|(i, l)| LayerBwdWitness {
            n_s_vars: ns, n_model_vars: nm, attn: &attn_wits[i], mlp: &mlp_wits[i], grad_x_attn: &l.grad_x_attn,
            grad_x2: &l.grad_x2, grad_x_mlp: &l.grad_x_mlp, grad_x3: &l.grad_x3,
        })
        .collect();
    let attn_ws: Vec<_> = layers.iter().map(|l| l.attn_w()).collect();
    let mlp_ws: Vec<_> = layers.iter().map(|l| l.mlp_w()).collect();

    let head_wit = ModelHeadBwdWitness {
        n_s_vars: ns, n_model_vars: nm, n_vocab_vars: nv, rms: rms_f, x_final: &x_final, x_final_real: &x_final_real,
        nf: &nf_mat, grad_nf: &grad_nf, grad_logits_prod: &glp_mat, w_unemb: &w_unemb_mat, wunemb_prover: &wup_h,
        s_w, logits_real: &logits_real, exp_int: &exp_int, sum_exp_int: &sum_exp_int, sum_exp_field: &sum_exp_field,
        token_ids: &target, softmax_frac, tables: &tables,
    };

    let point: Vec<E> = (0..ns + nm).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let grad_x0_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&grad_x0, &point) };

    let mut pt = Transcript::new(b"model-bwd");
    let (claims, proof) =
        prove_model_backward_ext(&pcs, &layer_wits, &attn_ws, &mlp_ws, &head_wit, &grad_x0_claim, &mut pt);
    assert_eq!(claims.layers[0].a.value, eval_base_at_ext(&layers[0].a, &claims.layers[0].a.point), "x0 = layer0 a");
    assert_eq!(claims.x_final.value, eval_base_at_ext(&x_final, &claims.x_final.point), "x_final anchor");

    // Verify params (forward order).
    let attn_vws: Vec<_> = layers
        .iter()
        .map(|l| AttnBlockBwdVerifyWeights { wq_c: &l.wqc, wk_c: &l.wkc, wv_c: &l.wvc, wo_c: &l.woc })
        .collect();
    let mlp_bvws: Vec<_> = layers
        .iter()
        .map(|l| crate::stark::mlp::backward_ext::BwdVerifyWeights { wgate_c: &l.wgc, wup_c: &l.wuc, wdown_c: &l.wdc })
        .collect();
    let mlp_vps: Vec<_> = layers
        .iter()
        .enumerate()
        .map(|(i, l)| MlpBlockBwdVerify {
            weights: &mlp_bvws[i], silu_table: &l.silu_table, table_deriv: &l.table_deriv,
            gate_frac: l.rms_x2.in_frac + l.rms_x2.r_frac, act_out_frac: 24,
            rms: l.rms_x2,
            n_s_vars: ns, n_model_vars: nm, n_ff_vars: l.nf,
        })
        .collect();
    let layer_vps: Vec<LayerBwdVerify> = layers
        .iter()
        .enumerate()
        .map(|(i, l)| LayerBwdVerify {
            n_s_vars: ns, n_model_vars: nm, n_dim_vars: l.nd, rms_a: l.rms_a, attn_weights: &attn_vws[i],
            mlp: &mlp_vps[i],
        })
        .collect();
    let head_vp = ModelHeadBwdVerify {
        rms: rms_f, wunemb_c: &wuc_h, s_w, token_ids: &target, sum_exp_int: &sum_exp_int, sum_exp_field: &sum_exp_field,
        softmax_frac, tables: &tables, n_s_vars: ns, n_model_vars: nm, n_vocab_vars: nv,
    };

    let mut vt = Transcript::new(b"model-bwd");
    let out = verify_model_backward_ext(&pcs, &layer_vps, &head_vp, &grad_x0_claim, &mut vt, &proof)
        .expect("honest model backward verifies");
    assert_eq!((out.x_final.point.clone(), out.x_final.value), (claims.x_final.point.clone(), claims.x_final.value));

    // x0 (layer-0 a) + x_final open against their commitments.
    for (prover, comm, claim) in
        [(&layers[0].ap, &layers[0].ac, &out.layers[0].a), (&xfp, &xfc, &out.x_final)]
    {
        let mut ot = Transcript::new(b"anchor");
        let (val, op) = pcs.open_ext(prover, &claim.point, &mut ot);
        assert_eq!(val, claim.value);
        let mut avt = Transcript::new(b"anchor");
        assert!(pcs.verify_ext(comm, &claim.point, claim.value, &op, ns + nm, &mut avt), "anchor opens");
    }

    // Tampered grad_x0 must break the spine.
    let bad = EvalClaim { point, value: grad_x0_claim.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"model-bwd");
    let broke = match verify_model_backward_ext(&pcs, &layer_vps, &head_vp, &bad, &mut vt2, &proof) {
        None => true,
        Some(c) => c.x_final.value != eval_base_at_ext(&x_final, &c.x_final.point),
    };
    assert!(broke, "tampered grad_x0 must break the model backward spine");
}

#[test]
fn model_backward_single_layer_verifies_and_rejects() {
    run_model(1, 1);
}

#[test]
fn model_backward_two_layer_verifies_and_rejects() {
    run_model(1, 2);
}

#[test]
fn model_backward_multi_row_multi_layer_verifies_and_rejects() {
    run_model(2, 2);
}

/// MODEL-HEAD master SGD (task #4): faithful head (final RMSNorm + fp8 unembed +
/// CE) weight update. Drives from W_unemb' + the CE softmax witness; reduces to
/// x_final + the W_unemb master. Both anchors open; a tampered W_unemb' rejected.
///
/// `scale_gate` runs the A2 scale-binding tail instead and RETURNS its
/// verdict (see `head_master_sgd_rejects_the_compensating_scale_shift`).
/// GATE (T12, the SIXTH twin): the model head's `grad_W_unemb` IS the
/// derivative of the unembedding the forward ran.
///
/// # Why this one hid the longest
///
/// `prove_model_head_master_sgd_step_ext` passes `x = nf_op` — the fp8 CODE of
/// the final norm — into the GENERIC `prove_master_linear_ce_sgd_step_ext`,
/// and sets that primitive's `s_w = s_a_nf + s_unemb`. So the forward is
/// `logits_real = (nf_op·W)·2^-(s_a_nf + s_unemb)`, the `mixed::projection_witness`
/// shape exactly, and the true gradient owes the activation operand's
/// `2^-s_a_nf`. But the contraction happens inside a SHARED primitive, not at
/// any site named like a weight gradient, so grepping the weight-gradient
/// sites did not reach it. Its own fixture rebuilt the same unpaid
/// contraction, so prover, verifier and test agreed and the proof verified —
/// the exact mechanism by which the other five twins survived their fixes.
///
/// The generic primitive is NOT wrong in general: its own fixture passes a
/// real bf16 `x` and `s_a = 0`. The scale is now an explicit per-caller
/// parameter, `MasterTrainStepWitness::s_a`.
///
/// # The oracle
///
/// `W_unemb` enters the forward once and LINEARLY, upstream of the softmax,
/// so the difference quotient is EXACT for an arbitrarily large perturbation
/// — no step size, no truncation error. The gate runs the forward's own
/// arithmetic twice and reads the shipped contraction; it calls no backward
/// reference, so there is nothing for it to share a convention with:
///
/// ```text
///   ⟨grad_logits, logits_real(W+Δ) − logits_real(W)⟩ == ⟨grad_W, Δ·2^-s_unemb⟩
/// ```
///
/// `Δ·2^-s_unemb` is the delta in the REAL weight space — the space this
/// repo's weight gradients are gradients with respect to, fixed by the
/// `grad_Wo` gate (which needs no operand term at all, because its operand is
/// already real) and used identically by the attention probe's `fd_delta_real`.
/// `grad_logits` is held at the BASE point: it is the incoming adjoint at the
/// logits node, not a function to be re-differentiated.
///
/// The MUTATION — re-inject the omission (`claimed · 2^s_a_nf`) — is executed
/// here, behind an `s_a_nf > 0` non-vacuity guard.
#[test]
fn head_wgrad_matches_an_exact_finite_difference_of_the_unembedding() {
    use crate::transpose::transpose_evals;
    use crate::wide::fixed_point_to_field;
    let (n_s_vars, nm, nv) = (2usize, 2usize, 3usize);
    let (s, dm, v) = (1usize << n_s_vars, 1usize << nm, 1usize << nv);
    let mut rng = test_rng();
    let mf = 20u32;

    let xf_bf16: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
    let x_final: Vec<B> = xf_bf16.iter().map(|q| q.to_field::<B>()).collect();
    let x_final_real: Vec<f64> = xf_bf16.iter().map(|q| q.dequantize()).collect();
    let inf = xf_bf16.iter().map(|b| { let (_, m, k) = b.dyadic(); if m != 0 && k < 0 { (-k) as u32 } else { 0 } }).max().unwrap_or(0).max(1);
    let rms = RmsNormParams { n_col: nm, in_frac: inf, r_frac: 16, eps_magnitude: 1, accuracy_bits: 8 };
    let (nf_wide, _) = rmsnorm(&x_final, &x_final_real, &rms, s, dm, nm);
    let nf_bf16: Vec<Bf16> = crate::cast::cast_values(&nf_wide, inf + rms.r_frac);
    let (s_a_nf, nf_op_fp8): (i32, Vec<Fp8>) = crate::cast::rescale_values(&nf_bf16, crate::mixed::RESCALE_TARGET);
    assert!(s_a_nf > 0, "the fixture's operand scale is trivial, so the mutation cannot discriminate");
    let nf_op: Vec<B> = nf_op_fp8.iter().map(|q| q.to_field::<B>()).collect();
    let nf_op_mat = Matrix::new(nf_op.clone(), n_s_vars, nm);
    let nf_op_t = Matrix::new(transpose_evals(&nf_op, n_s_vars, nm), nm, n_s_vars);

    let real: Vec<f64> = (0..dm * v).map(|_| (f64::rand(&mut rng) - 0.5) * 0.4).collect();
    let mxw = real.iter().fold(0.0f64, |a, x| a.max(x.abs()));
    let s_unemb = (crate::mixed::RESCALE_TARGET / mxw).log2().floor() as i32;
    let w_fp8: Vec<Fp8> = real
        .iter()
        .map(|r| {
            let scaled = r * 2f64.powi(s_unemb);
            let sign = scaled < 0.0;
            let mag = (scaled.abs() * 2f64.powi(mf as i32)).round() as u64;
            let _ = fixed_point_to_field::<B>(sign, mag, mf);
            Fp8::quantize(if sign { -(mag as f64) } else { mag as f64 } * 2f64.powi(-(mf as i32)))
        })
        .collect();
    // `q -> -q/2` is EXACT on fp8, so Δ is a value the format represents
    // rather than a re-quantization, and it is never zero for a nonzero entry.
    let w_pert: Vec<Fp8> = w_fp8
        .iter()
        .map(|q| {
            let (sign, mag, k) = q.dyadic();
            let val = if sign { -(mag as f64) } else { mag as f64 } * 2f64.powi(k);
            Fp8::quantize(-0.5 * val)
        })
        .collect();

    let inv_sw = pow2::<B>(-(s_a_nf + s_unemb));
    let logits_real = |w: &[Fp8]| -> Vec<B> {
        let wm = Matrix::new(w.iter().map(|q| q.to_field::<B>()).collect(), nm, nv);
        crate::matmul::matmul(&nf_op_mat, &wm).evals.iter().map(|&z| z * inv_sw).collect()
    };
    let base = logits_real(&w_fp8);
    let pert = logits_real(&w_pert);

    let grad_logits: Vec<B> = (0..s * v).map(|i| B::from(((i * 7) % 11 + 1) as u64)).collect();
    let gl_mat = Matrix::new(grad_logits.clone(), n_s_vars, nv);

    // THE SHIPPED CONTRACTION, exactly as the head builds it.
    let inv_nf = pow2::<B>(-s_a_nf);
    let grad_w: Vec<B> =
        crate::matmul::matmul(&nf_op_t, &gl_mat).evals.iter().map(|&e| e * inv_nf).collect();

    let inv_wu = pow2::<B>(-s_unemb);
    let delta: Vec<B> =
        w_fp8.iter().zip(&w_pert).map(|(a, b)| (b.to_field::<B>() - a.to_field::<B>()) * inv_wu).collect();
    assert!(delta.iter().any(|&d| d != B::from(0u64)), "the perturbation is a no-op");

    let fd: B = (0..s * v).map(|i| grad_logits[i] * (pert[i] - base[i])).sum();
    assert_ne!(fd, B::from(0u64), "the probe carries no signal — a verdict here would be vacuous");
    let claimed: B = grad_w.iter().zip(&delta).map(|(&g, &d)| g * d).sum();

    assert_eq!(fd, claimed, "grad_W_unemb is not the derivative of the unembedding the forward ran");
    assert_ne!(fd, claimed * pow2::<B>(s_a_nf),
        "re-injecting the operand-scale omission (x 2^{s_a_nf}) must break the finite-difference \
         identity, but it survived — the gate has stopped discriminating");
}

fn run_head_master_sgd(n_s_vars: usize) {
    run_head_master_sgd_with_scale_gate(n_s_vars, false);
}

fn run_head_master_sgd_with_scale_gate(n_s_vars: usize, scale_gate: bool) -> bool {
    use crate::transpose::transpose_evals;
    use crate::wide::fixed_point_to_field;
    let (nm, nv) = (2usize, 3usize); // dm=4, V=8
    let (s, dm, v) = (1usize << n_s_vars, 1usize << nm, 1usize << nv);
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();
    let softmax_frac = 20u32;
    let lr = pow2::<B>(-12);
    let mf = 20u32;

    // x_final (bf16) → nf = RMSNorm → nf_bf16 → nf_op = fp8(nf).
    let xf_bf16: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
    let x_final: Vec<B> = xf_bf16.iter().map(|q| q.to_field::<B>()).collect();
    let x_final_real: Vec<f64> = xf_bf16.iter().map(|q| q.dequantize()).collect();
    let inf = xf_bf16.iter().map(|b| { let (_, m, k) = b.dyadic(); if m != 0 && k < 0 { (-k) as u32 } else { 0 } }).max().unwrap_or(0).max(1);
    let rms = RmsNormParams { n_col: nm, in_frac: inf, r_frac: 16, eps_magnitude: 1, accuracy_bits: 8 };
    let (nf_wide, _) = rmsnorm(&x_final, &x_final_real, &rms, s, dm, nm);
    let frac_wide = inf + rms.r_frac;
    let nf_bf16: Vec<Bf16> = crate::cast::cast_values(&nf_wide, frac_wide);
    let (s_a_nf, nf_op_fp8): (i32, Vec<Fp8>) = crate::cast::rescale_values(&nf_bf16, crate::mixed::RESCALE_TARGET);
    let nf_op: Vec<B> = nf_op_fp8.iter().map(|q| q.to_field::<B>()).collect();
    let nf_op_mat = Matrix::new(nf_op.clone(), n_s_vars, nm);
    let nf_op_t = Matrix::new(transpose_evals(&nf_op, n_s_vars, nm), nm, n_s_vars);

    // W_unemb master + fp8, scale s_unemb.
    let real: Vec<f64> = (0..dm * v).map(|_| (f64::rand(&mut rng) - 0.5) * 0.4).collect();
    let mxw = real.iter().fold(0.0f64, |a, x| a.max(x.abs()));
    let s_unemb = (crate::mixed::RESCALE_TARGET / mxw).log2().floor() as i32;
    let mut w_master = vec![B::from(0u64); dm * v];
    let mut w_fp8 = Vec::with_capacity(dm * v);
    for i in 0..dm * v {
        let scaled = real[i] * 2f64.powi(s_unemb);
        let sign = scaled < 0.0;
        let mag = (scaled.abs() * 2f64.powi(mf as i32)).round() as u64;
        w_master[i] = fixed_point_to_field(sign, mag, mf);
        let val = if sign { -(mag as f64) } else { mag as f64 } * 2f64.powi(-(mf as i32));
        w_fp8.push(Fp8::quantize(val));
    }
    let w_fp8_mat = Matrix::new(w_fp8.iter().map(|q| q.to_field::<B>()).collect(), nm, nv);

    // logits_fp8 = nf_op·W_unemb; logits_real = logits_fp8·2^-s_w.
    let logits_fp8 = crate::matmul::matmul(&nf_op_mat, &w_fp8_mat);
    let s_w = s_a_nf + s_unemb;
    let inv_sw = pow2::<B>(-s_w);
    let logits_real: Vec<B> = logits_fp8.evals.iter().map(|&z| z * inv_sw).collect();

    let (_exp_cfg, tables, exp_int, sum_exp_int) = lm_head_wide_exp(&logits_real, s, v);
    let sum_exp_field: Vec<B> = sum_exp_int.iter().map(|&d| B::from(d as u64)).collect();
    let target: Vec<usize> = (0..s).map(|_| (u16::rand(&mut rng) as usize) % v).collect();
    let two_f = 1i128 << softmax_frac;
    let inv = pow2::<B>(-(softmax_frac as i32));
    let mut grad_logits = vec![B::from(0u64); s * v];
    for i in 0..s {
        let d = sum_exp_int[i] as i128;
        for j in 0..v {
            let q = crate::stark::requant_ext::round_div_i128(exp_int[i * v + j] * two_f, d);
            let oh = if j == target[i] { B::from(1u64) } else { B::from(0u64) };
            grad_logits[i * v + j] = B::from(q as u64) * inv - oh;
        }
    }
    let onehot: Vec<B> = (0..s * v).map(|i| if i % v == target[i / v] { B::from(1u64) } else { B::from(0u64) }).collect();
    let gl_mat = Matrix::new(grad_logits.clone(), n_s_vars, nv);

    // grad_W_unemb = nf_opᵀ·grad_logits; W_unemb' = master − lr·grad_W.
    // T12: the fixture reproduces the SHIPPED convention — `nf_op` is the fp8
    // CODE operand, so the true gradient carries the operand's `2^-s_a_nf`.
    let grad_w_raw = crate::matmul::matmul(&nf_op_t, &gl_mat);
    let inv_nf = pow2::<B>(-s_a_nf);
    let grad_w = Matrix::new(grad_w_raw.evals.iter().map(|&e| e * inv_nf).collect(), nm, nv);
    let wprime: Vec<B> = (0..dm * v).map(|i| w_master[i] - lr * grad_w.evals[i]).collect();

    let commit = |m: &Matrix<B>| crate::hash_pcs::MultilinearPcs::<B>::commit(&pcs, &m.evals, m.n_row_vars + m.n_col_vars);
    let (xfp, xfc) = commit(&Matrix::new(x_final.clone(), n_s_vars, nm));
    let (mp, mc) = commit(&Matrix::new(w_master.clone(), nm, nv));
    let point: Vec<E> = (0..nm + nv).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let wprime_claim = EvalClaim { value: eval_base_at_ext(&wprime, &point), point: point.clone() };

    let train = MasterTrainStepWitness {
        // T12: `x` is `nf_op`, the fp8 CODE of the final norm, and `s_w`
        // already carries `s_a_nf` — so the weight gradient owes `2^-s_a_nf`.
        s_a: s_a_nf,
        x: &nf_op_mat, xt: &nf_op_t, w_master: &w_master, master_frac: mf, w_fp8: &w_fp8, w_fp8_mat: &w_fp8_mat,
        grad_w: &grad_w.evals, grad_logits: &gl_mat, logits_real: &logits_real, exp_int: &exp_int,
        sum_exp_int: &sum_exp_int, sum_exp_field: &sum_exp_field, token_ids: &target, softmax_frac, s_w, lr,
        tables: &tables, n_s_vars, n_model_vars: nm, n_vocab_vars: nv,
    };
    let wit = ModelHeadMasterSgdWitness {
        train, s_a_nf, nf_bf16: &nf_bf16, nf_op_fp8: &nf_op_fp8, nf_wide: &nf_wide, frac_wide, x_final: &x_final,
        x_final_real: &x_final_real, rms,
    };
    let mut pt = Transcript::new(b"model-head-master-sgd");
    let (x_claim, master, proof) = prove_model_head_master_sgd_step_ext(&wit, &wprime_claim, &mut pt);
    assert_eq!(x_claim.value, eval_base_at_ext(&x_final, &x_claim.point), "x_final");
    assert_eq!(master.value, eval_base_at_ext(&w_master, &master.point), "W_unemb master");

    let vp = ModelHeadMasterSgdVerify {
        train: MasterTrainStepVerify {
            s_a: s_a_nf,
            master_frac: mf, token_ids: &target, sum_exp_int: &sum_exp_int, sum_exp_field: &sum_exp_field, softmax_frac,
            s_w, lr, tables: &tables, n_s_vars, n_model_vars: nm, n_vocab_vars: nv,
        },
        s_a_nf, frac_wide, rms,
    };
    let mut vt = Transcript::new(b"model-head-master-sgd");
    let (xv, mv) = verify_model_head_master_sgd_step_ext(&vp, &wprime_claim, &mut vt, &proof).expect("honest head SGD verifies");
    assert_eq!((xv.point.clone(), xv.value), (x_claim.point.clone(), x_claim.value));
    assert_eq!((mv.point.clone(), mv.value), (master.point.clone(), master.value));

    for (prover, comm, claim, arity) in [(&xfp, &xfc, &xv, n_s_vars + nm), (&mp, &mc, &mv, nm + nv)] {
        let mut ot = Transcript::new(b"anchor");
        let (val, op) = pcs.open_ext(prover, &claim.point, &mut ot);
        assert_eq!(val, claim.value);
        let mut avt = Transcript::new(b"anchor");
        assert!(pcs.verify_ext(comm, &claim.point, claim.value, &op, arity, &mut avt), "anchor opens");
    }

    let bad = EvalClaim { point, value: wprime_claim.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"model-head-master-sgd");
    let broke = match verify_model_head_master_sgd_step_ext(&vp, &bad, &mut vt2, &proof) {
        None => true,
        Some((xb, mb)) => xb.value != eval_base_at_ext(&x_final, &xb.point) || mb.value != eval_base_at_ext(&w_master, &mb.point),
    };
    assert!(broke, "tampered W_unemb' must break the head SGD step");

    // A2 gate — the final-norm operand cast must be at the PUBLIC
    // `vp.s_a_nf` (see `cast::verify_rescale_chained_ext_at_scale`). This
    // verifier spends the scale ONLY through the linear-CE step's public
    // `s_w = s_a_nf + s_unemb`, so `vp.s_a_nf` was a completely UNUSED
    // parameter and the cast exponent was read out of the proof: ANY
    // declared `s_a_nf` used to be accepted against the same proof.
    if !scale_gate {
        return false;
    }
    let vp_shift = ModelHeadMasterSgdVerify { s_a_nf: s_a_nf + 3, ..vp };
    let mut vt3 = Transcript::new(b"model-head-master-sgd");
    verify_model_head_master_sgd_step_ext(&vp_shift, &wprime_claim, &mut vt3, &proof).is_none()
}

/// A2 SCALE-BINDING GATE (extracted from `run_head_master_sgd`, same shapes,
/// same assertion). `s_a_nf` reaches this verifier ONLY baked into the
/// linear-CE step's public `s_w = s_a_nf + s_unemb`, so before the binding it
/// was a completely unused parameter and ANY declared value verified. Only
/// `cast::verify_rescale_chained_ext_at_scale`'s comparison rejects the shift.
#[test]
fn head_master_sgd_rejects_the_compensating_scale_shift() {
    for n_s_vars in [1usize, 2usize] {
        assert!(
            run_head_master_sgd_with_scale_gate(n_s_vars, true),
            "final-norm cast at a scale other than the public s_a_nf must be rejected \
             (n_s_vars={n_s_vars})"
        );
    }
}

#[test]
fn model_head_master_sgd_single_row_verifies_and_rejects() {
    run_head_master_sgd(1);
}

#[test]
fn model_head_master_sgd_multi_row_verifies_and_rejects() {
    run_head_master_sgd(2);
}

/// MODEL-HEAD block-backward SGD (spine unit): grad_x_final-DRIVEN head that
/// ALSO updates W_unemb. Extends the clean head backward (`run`) by making the
/// two unembed matmuls VIRTUAL (fp8 from a master) + a weight-grad
/// (grad_W_unemb = nfᵀ·grad_logits_prod) + SGD split + master tie. Drives from
/// grad_x_final + W_unemb'; reduces to x_final + the W_unemb master. Both anchors
/// open; a tampered grad_x_final is rejected.
fn run_head_bwd_sgd(n_s_vars: usize) {
    use crate::transpose::transpose_evals;
    use crate::wide::fixed_point_to_field;
    let (nm, nv) = (2usize, 3usize); // dm=4, V=8
    let (s, dm, v) = (1usize << n_s_vars, 1usize << nm, 1usize << nv);
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();
    let softmax_frac = 20u32;
    let lr = pow2::<B>(-12);
    let mf = 20u32;

    // x_final (bf16 residual) + per-row RMSNorm params.
    let x_bf16: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
    let x_final: Vec<B> = x_bf16.iter().map(|q| q.to_field::<B>()).collect();
    let x_final_real: Vec<f64> = x_bf16.iter().map(|q| q.dequantize()).collect();
    let inf = bf16_inf(&x_bf16);
    let rms = RmsNormParams { n_col: nm, in_frac: inf, r_frac: 16, eps_magnitude: 1, accuracy_bits: 8 };

    // nf = RMSNorm(x_final) (field + real).
    let (nf, _nf_real) = rmsnorm(&x_final, &x_final_real, &rms, s, dm, nm);
    let nf_mat = Matrix::new(nf.clone(), n_s_vars, nm);
    let nf_t_mat = Matrix::new(transpose_evals(&nf, n_s_vars, nm), nm, n_s_vars);

    // W_unemb master (mf frac) + fp8, per-tensor scale s_unemb (dm×V).
    let real: Vec<f64> = (0..dm * v).map(|_| (f64::rand(&mut rng) - 0.5) * 0.4).collect();
    let mxw = real.iter().fold(0.0f64, |a, x| a.max(x.abs()));
    let s_unemb = (256.0 / mxw).log2().floor() as i32;
    let mut master_unemb = vec![B::from(0u64); dm * v];
    let mut w_unemb_fp8: Vec<crate::fp8::Fp8> = Vec::with_capacity(dm * v);
    for i in 0..dm * v {
        let scaled = real[i] * 2f64.powi(s_unemb);
        let sign = scaled < 0.0;
        let mag = (scaled.abs() * 2f64.powi(mf as i32)).round() as u64;
        master_unemb[i] = fixed_point_to_field(sign, mag, mf);
        let val = if sign { -(mag as f64) } else { mag as f64 } * 2f64.powi(-(mf as i32));
        w_unemb_fp8.push(crate::fp8::Fp8::quantize(val));
    }
    let w_unemb: Vec<B> = w_unemb_fp8.iter().map(|q| q.to_field::<B>()).collect();
    let w_unemb_mat = Matrix::new(w_unemb.clone(), nm, nv);
    let w_unemb_t_mat = Matrix::new(transpose_evals(&w_unemb, nm, nv), nv, nm);

    // logits_prod = nf·W_unemb; logits_real = logits_prod·2^-s_w.
    let logits_prod = matmul(&nf_mat, &w_unemb_mat); // S×V
    let s_w = s_unemb; // undo the fp8 per-tensor scale → real logit (see `run`)
    let inv_sw = pow2::<B>(-s_w);
    let logits_real: Vec<B> = logits_prod.evals.iter().map(|&z| z * inv_sw).collect();

    // exp / Σexp / softmax / grad_logits, consistent with the requant.
    let (_exp_cfg, tables, exp_int, sum_exp_int) = lm_head_wide_exp(&logits_real, s, v);
    let sum_exp_field: Vec<B> = sum_exp_int.iter().map(|&d| B::from(d as u64)).collect();
    let target: Vec<usize> = (0..s).map(|_| (u16::rand(&mut rng) as usize) % v).collect();
    let two_f = 1i128 << softmax_frac;
    let inv = pow2::<B>(-(softmax_frac as i32));
    let mut grad_logits = vec![B::from(0u64); s * v];
    for i in 0..s {
        let d = sum_exp_int[i] as i128;
        for j in 0..v {
            let q = crate::stark::requant_ext::round_div_i128(exp_int[i * v + j] * two_f, d);
            let sm = B::from(q as u64) * inv;
            let oh = if j == target[i] { B::from(1u64) } else { B::from(0u64) };
            grad_logits[i * v + j] = sm - oh;
        }
    }
    let onehot: Vec<B> =
        (0..s * v).map(|i| if i % v == target[i / v] { B::from(1u64) } else { B::from(0u64) }).collect();

    // grad_logits_prod = grad_logits · 2^-s_w.
    let grad_logits_prod: Vec<B> = grad_logits.iter().map(|&g| g * inv_sw).collect();
    let glp_mat = Matrix::new(grad_logits_prod.clone(), n_s_vars, nv);

    // grad_nf = grad_logits_prod · W_unembᵀ (S×dm).
    let mut grad_nf = vec![B::from(0u64); s * dm];
    for i in 0..s {
        for k in 0..dm {
            grad_nf[i * dm + k] = (0..v).map(|j| grad_logits_prod[i * v + j] * w_unemb[k * v + j]).sum();
        }
    }
    // grad_x_final = d-RMSNorm VJP of grad_nf.
    let grad_x_final = drmsnorm(&grad_nf, &x_final, &x_final_real, &rms, s, dm, nm);

    // grad_W_unemb = nfᵀ·grad_logits_prod (dm×V); W_unemb' = master − lr·grad_W.
    let grad_w_unemb = matmul(&nf_t_mat, &glp_mat); // dm×V
    let wprime: Vec<B> = (0..dm * v).map(|i| master_unemb[i] - lr * grad_w_unemb.evals[i]).collect();

    let commit = |m: &Matrix<B>| crate::hash_pcs::MultilinearPcs::<B>::commit(&pcs, &m.evals, m.n_row_vars + m.n_col_vars);
    let (xfp, xfc) = commit(&Matrix::new(x_final.clone(), n_s_vars, nm));
    let (mp, mc) = commit(&Matrix::new(master_unemb.clone(), nm, nv));
    let point: Vec<E> = (0..nm + nv).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let wprime_claim = EvalClaim { value: eval_base_at_ext(&wprime, &point), point: point.clone() };

    let gxf_point: Vec<E> = (0..n_s_vars + nm).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let grad_x_final_claim =
        EvalClaim { point: gxf_point.clone(), value: eval_base_at_ext(&grad_x_final, &gxf_point) };

    let wit = ModelHeadBwdSgdWitness {
        n_s_vars, n_model_vars: nm, n_vocab_vars: nv, rms, lr, x_final: &x_final, x_final_real: &x_final_real,
        nf: &nf_mat, nf_t: &nf_t_mat, grad_nf: &grad_nf, grad_logits_prod: &glp_mat, wunemb_fp8_mat: &w_unemb_mat,
        wunemb_t_mat: &w_unemb_t_mat, wunemb_fp8: &w_unemb_fp8, master_unemb: &master_unemb, s_w, master_frac: mf,
        logits_real: &logits_real, exp_int: &exp_int, sum_exp_int: &sum_exp_int, sum_exp_field: &sum_exp_field,
        token_ids: &target, softmax_frac, tables: &tables, grad_w_unemb: &grad_w_unemb.evals,
    };
    let mut pt = Transcript::new(b"model-head-bwd-sgd");
    let (x_claim, master, proof) = prove_model_head_bwd_sgd_ext(&wit, &grad_x_final_claim, &wprime_claim, &mut pt);
    assert_eq!(x_claim.value, eval_base_at_ext(&x_final, &x_claim.point), "x_final anchor");
    for c in master.iter() {
        assert_eq!(c.value, eval_base_at_ext(&master_unemb, &c.point), "W_unemb master anchor (every fused point)");
    }

    let vp = ModelHeadBwdSgdVerify {
        rms, lr, s_w, master_frac: mf, token_ids: &target, sum_exp_int: &sum_exp_int, sum_exp_field: &sum_exp_field,
        softmax_frac, tables: &tables, n_s_vars, n_model_vars: nm, n_vocab_vars: nv,
    };
    let mut vt = Transcript::new(b"model-head-bwd-sgd");
    let (xv, mv) =
        verify_model_head_bwd_sgd_ext(&vp, &grad_x_final_claim, &wprime_claim, &mut vt, &proof).expect("honest verifies");
    assert_eq!((xv.point.clone(), xv.value), (x_claim.point.clone(), x_claim.value));
    assert_eq!(mv.len(), master.len());
    for (a, b) in mv.iter().zip(master.iter()) {
        assert_eq!((a.point.clone(), a.value), (b.point.clone(), b.value));
    }

    let mut to_open: Vec<(_, _, &EvalClaim<E>, usize)> = vec![(&xfp, &xfc, &xv, n_s_vars + nm)];
    to_open.extend(mv.iter().map(|c| (&mp, &mc, c, nm + nv)));
    for (prover, comm, claim, arity) in to_open {
        let mut ot = Transcript::new(b"anchor");
        let (val, op) = pcs.open_ext(prover, &claim.point, &mut ot);
        assert_eq!(val, claim.value);
        let mut avt = Transcript::new(b"anchor");
        assert!(pcs.verify_ext(comm, &claim.point, claim.value, &op, arity, &mut avt), "anchor opens");
    }

    // Tampered grad_x_final must break the reduction.
    let bad = EvalClaim { point: gxf_point, value: grad_x_final_claim.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"model-head-bwd-sgd");
    let broke = match verify_model_head_bwd_sgd_ext(&vp, &bad, &wprime_claim, &mut vt2, &proof) {
        None => true,
        Some((xb, _)) => xb.value != eval_base_at_ext(&x_final, &xb.point),
    };
    assert!(broke, "tampered grad_x_final must break the head bwd SGD step");
}

#[test]
fn model_head_bwd_sgd_single_row_verifies_and_rejects() {
    run_head_bwd_sgd(1);
}

#[test]
fn model_head_bwd_sgd_multi_row_verifies_and_rejects() {
    run_head_bwd_sgd(2);
}

/// BATCHED head over B sequences: the 2^28-analog unembedding cast + W_unemb
/// update paid ONCE; each sequence runs its own CE/unembedding-backward chain
/// against the shared fp8 unembedding. Per-seq x_final claims match; the shared
/// W_unemb master opens at every fused point; verifier passes; tampered W'
/// breaks the shared master.
fn run_head_bwd_sgd_batched(n_s_vars: usize, bsz: usize) {
    use crate::transpose::transpose_evals;
    use crate::wide::fixed_point_to_field;
    let (nm, nv) = (2usize, 3usize);
    let (s, dm, v) = (1usize << n_s_vars, 1usize << nm, 1usize << nv);
    let mut rng = test_rng();
    let softmax_frac = 20u32;
    let lr = pow2::<B>(-12);
    let mf = 20u32;

    // Shared W_unemb master + fp8 (dm×V).
    let real: Vec<f64> = (0..dm * v).map(|_| (f64::rand(&mut rng) - 0.5) * 0.4).collect();
    let mxw = real.iter().fold(0.0f64, |a, x| a.max(x.abs()));
    let s_unemb = (256.0 / mxw).log2().floor() as i32;
    let mut master_unemb = vec![B::from(0u64); dm * v];
    let mut w_unemb_fp8: Vec<crate::fp8::Fp8> = Vec::with_capacity(dm * v);
    for i in 0..dm * v {
        let scaled = real[i] * 2f64.powi(s_unemb);
        let sign = scaled < 0.0;
        let mag = (scaled.abs() * 2f64.powi(mf as i32)).round() as u64;
        master_unemb[i] = fixed_point_to_field(sign, mag, mf);
        let val = if sign { -(mag as f64) } else { mag as f64 } * 2f64.powi(-(mf as i32));
        w_unemb_fp8.push(crate::fp8::Fp8::quantize(val));
    }
    let w_unemb: Vec<B> = w_unemb_fp8.iter().map(|q| q.to_field::<B>()).collect();
    let w_unemb_mat = Matrix::new(w_unemb.clone(), nm, nv);
    let w_unemb_t_mat = Matrix::new(transpose_evals(&w_unemb, nm, nv), nv, nm);

    // Per-sequence forward + CE backward.
    struct Seq {
        x_final: Vec<B>, x_final_real: Vec<f64>, rms: RmsNormParams, nf_mat: Matrix<B>, nf_t_mat: Matrix<B>,
        grad_nf: Vec<B>, glp_mat: Matrix<B>, logits_real: Vec<B>, exp_int: Vec<i128>, sum_exp_int: Vec<u128>,
        sum_exp_field: Vec<B>, target: Vec<usize>, grad_w_unemb: Vec<B>, grad_x_final: Vec<B>, s_w: i32,
        // Per-sequence: each sequence's logits have their own dyadic scale.
        tables: WideExpTables<B>,
    }
    let mut seqs = Vec::with_capacity(bsz);
    for _ in 0..bsz {
        let x_bf16: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
        let x_final: Vec<B> = x_bf16.iter().map(|q| q.to_field::<B>()).collect();
        let x_final_real: Vec<f64> = x_bf16.iter().map(|q| q.dequantize()).collect();
        let inf = bf16_inf(&x_bf16);
        let rms = RmsNormParams { n_col: nm, in_frac: inf, r_frac: 16, eps_magnitude: 1, accuracy_bits: 8 };
        let (nf, _) = rmsnorm(&x_final, &x_final_real, &rms, s, dm, nm);
        let nf_mat = Matrix::new(nf.clone(), n_s_vars, nm);
        let nf_t_mat = Matrix::new(transpose_evals(&nf, n_s_vars, nm), nm, n_s_vars);
        let logits_prod = matmul(&nf_mat, &w_unemb_mat);
        let s_w = s_unemb; // undo the fp8 per-tensor scale → real logit (see `run`)
        let inv_sw = pow2::<B>(-s_w);
        let logits_real: Vec<B> = logits_prod.evals.iter().map(|&z| z * inv_sw).collect();
        let (_exp_cfg, tables, exp_int, sum_exp_int) = lm_head_wide_exp(&logits_real, s, v);
        let sum_exp_field: Vec<B> = sum_exp_int.iter().map(|&d| B::from(d as u64)).collect();
        let target: Vec<usize> = (0..s).map(|_| (u16::rand(&mut rng) as usize) % v).collect();
        let two_f = 1i128 << softmax_frac;
        let inv = pow2::<B>(-(softmax_frac as i32));
        let mut grad_logits = vec![B::from(0u64); s * v];
        for i in 0..s {
            let d = sum_exp_int[i] as i128;
            for j in 0..v {
                let q = crate::stark::requant_ext::round_div_i128(exp_int[i * v + j] * two_f, d);
                let oh = if j == target[i] { B::from(1u64) } else { B::from(0u64) };
                grad_logits[i * v + j] = B::from(q as u64) * inv - oh;
            }
        }
        let onehot: Vec<B> = (0..s * v).map(|i| if i % v == target[i / v] { B::from(1u64) } else { B::from(0u64) }).collect();
        let grad_logits_prod: Vec<B> = grad_logits.iter().map(|&g| g * inv_sw).collect();
        let glp_mat = Matrix::new(grad_logits_prod.clone(), n_s_vars, nv);
        let mut grad_nf = vec![B::from(0u64); s * dm];
        for i in 0..s { for k in 0..dm { grad_nf[i * dm + k] = (0..v).map(|j| grad_logits_prod[i * v + j] * w_unemb[k * v + j]).sum(); } }
        let grad_x_final = drmsnorm(&grad_nf, &x_final, &x_final_real, &rms, s, dm, nm);
        let grad_w_unemb = matmul(&nf_t_mat, &glp_mat).evals;
        seqs.push(Seq { x_final, x_final_real, rms, nf_mat, nf_t_mat, grad_nf, glp_mat, logits_real, exp_int, sum_exp_int, sum_exp_field, target, grad_w_unemb, grad_x_final, s_w, tables });
    }
    // W_unemb' = master − lr·Σ_b grad_b.
    let wprime: Vec<B> = (0..dm * v).map(|i| master_unemb[i] - lr * seqs.iter().map(|q| q.grad_w_unemb[i]).sum::<B>()).collect();
    let point: Vec<E> = (0..nm + nv).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let wprime_claim = EvalClaim { value: eval_base_at_ext(&wprime, &point), point: point.clone() };
    let grad_x_final_claims: Vec<EvalClaim<E>> = (0..bsz).map(|i| {
        let pt: Vec<E> = (0..n_s_vars + nm).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
        EvalClaim { value: eval_base_at_ext(&seqs[i].grad_x_final, &pt), point: pt }
    }).collect();

    let wits: Vec<ModelHeadBwdSgdWitness> = (0..bsz).map(|i| ModelHeadBwdSgdWitness {
        n_s_vars, n_model_vars: nm, n_vocab_vars: nv, rms: seqs[i].rms, lr, x_final: &seqs[i].x_final, x_final_real: &seqs[i].x_final_real,
        nf: &seqs[i].nf_mat, nf_t: &seqs[i].nf_t_mat, grad_nf: &seqs[i].grad_nf, grad_logits_prod: &seqs[i].glp_mat, wunemb_fp8_mat: &w_unemb_mat,
        wunemb_t_mat: &w_unemb_t_mat, wunemb_fp8: &w_unemb_fp8, master_unemb: &master_unemb, s_w: seqs[i].s_w, master_frac: mf,
        logits_real: &seqs[i].logits_real, exp_int: &seqs[i].exp_int, sum_exp_int: &seqs[i].sum_exp_int, sum_exp_field: &seqs[i].sum_exp_field,
        token_ids: &seqs[i].target, softmax_frac, tables: &seqs[i].tables, grad_w_unemb: &seqs[i].grad_w_unemb,
    }).collect();
    let mut pt = Transcript::new(b"head-batched");
    let (x_finals, master, proof) = prove_model_head_bwd_sgd_batched_ext(&wits, &grad_x_final_claims, &wprime_claim, &mut pt);
    for i in 0..bsz { assert_eq!(x_finals[i].value, eval_base_at_ext(&seqs[i].x_final, &x_finals[i].point), "x_final seq {i}"); }
    for c in master.iter() { assert_eq!(c.value, eval_base_at_ext(&master_unemb, &c.point), "W_unemb master (every fused point)"); }
    assert_eq!(master.len(), 2 * bsz + 1);

    let vps: Vec<ModelHeadBwdSgdVerify> = (0..bsz).map(|i| ModelHeadBwdSgdVerify {
        rms: seqs[i].rms, lr, s_w: seqs[i].s_w, master_frac: mf, token_ids: &seqs[i].target, sum_exp_int: &seqs[i].sum_exp_int,
        sum_exp_field: &seqs[i].sum_exp_field, softmax_frac, tables: &seqs[i].tables, n_s_vars, n_model_vars: nm, n_vocab_vars: nv,
    }).collect();
    let mut vt = Transcript::new(b"head-batched");
    let (xv, mv) = verify_model_head_bwd_sgd_batched_ext(&vps, &grad_x_final_claims, &wprime_claim, &mut vt, &proof).expect("batched verifies");
    for i in 0..bsz { assert_eq!(xv[i].value, x_finals[i].value); }
    assert_eq!(mv.len(), master.len());

    let bad = EvalClaim { point, value: wprime_claim.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"head-batched");
    let broke = match verify_model_head_bwd_sgd_batched_ext(&vps, &grad_x_final_claims, &bad, &mut vt2, &proof) {
        None => true,
        Some((_, mb)) => mb.iter().any(|c| c.value != eval_base_at_ext(&master_unemb, &c.point)),
    };
    assert!(broke, "tampered W' breaks the batched head master");
}

#[test]
fn model_head_bwd_sgd_batched_b1() { run_head_bwd_sgd_batched(1, 1); }
#[test]
fn model_head_bwd_sgd_batched_b3() { run_head_bwd_sgd_batched(2, 3); }

/// EMBEDDING-GRADIENT SCATTER (spine bottom): a grad_x0-consuming embedding
/// weight update. Drives from E'; reduces to the E master anchor + the grad_x0
/// claim (the spine's driving gradient) + the public onehot check. The E master
/// opens, the produced grad_x0 claim matches the committed grad_x0, and a
/// tampered E' is rejected.
fn run_embed_scatter(n_s_vars: usize) {
    use crate::transpose::transpose_evals;
    use crate::wide::fixed_point_to_field;
    let (nm, nvoc) = (2usize, 2usize); // dm=4, Vocab=4
    let (s, dm, voc) = (1usize << n_s_vars, 1usize << nm, 1usize << nvoc);
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();
    let lr = pow2::<B>(-12);
    let mf = 20u32;

    // Embedding master E (Vocab×dm) on the fine grid.
    let real: Vec<f64> = (0..voc * dm).map(|_| (f64::rand(&mut rng) - 0.5) * 2.0).collect();
    let emb_master: Vec<B> = real
        .iter()
        .map(|&x| { let sign = x < 0.0; let mag = (x.abs() * 2f64.powi(mf as i32)).round() as u64; fixed_point_to_field(sign, mag, mf) })
        .collect();

    // grad_x0 (S×dm) — arbitrary field gradients (as the spine would produce).
    let grad_x0: Vec<B> = (0..s * dm).map(|_| sig(&mut rng)).collect();
    let grad_x0_mat = Matrix::new(grad_x0.clone(), n_s_vars, nm);

    // onehot (S×Vocab): each position selects a token row.
    let target: Vec<usize> = (0..s).map(|_| (u16::rand(&mut rng) as usize) % voc).collect();
    let onehot: Vec<B> =
        (0..s * voc).map(|i| if i % voc == target[i / voc] { B::from(1u64) } else { B::from(0u64) }).collect();
    let onehot_t = Matrix::new(transpose_evals(&onehot, n_s_vars, nvoc), nvoc, n_s_vars); // Vocab×S

    // grad_E = onehotᵀ·grad_x0 (Vocab×dm); E' = E − lr·grad_E.
    let grad_emb = matmul(&onehot_t, &grad_x0_mat); // Vocab×dm
    let emb_prime: Vec<B> = (0..voc * dm).map(|i| emb_master[i] - lr * grad_emb.evals[i]).collect();

    let commit = |m: &Matrix<B>| crate::hash_pcs::MultilinearPcs::<B>::commit(&pcs, &m.evals, m.n_row_vars + m.n_col_vars);
    let (ep, ec) = commit(&Matrix::new(emb_master.clone(), nvoc, nm));
    let (gp, gc) = commit(&grad_x0_mat);
    let point: Vec<E> = (0..nvoc + nm).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let emb_prime_claim = EvalClaim { value: eval_base_at_ext(&emb_prime, &point), point: point.clone() };

    let wit = ModelEmbedScatterWitness {
        n_s_vars, n_model_vars: nm, n_vocab_vars: nvoc, lr, onehot_t: &onehot_t, grad_x0: &grad_x0_mat,
        grad_emb: &grad_emb.evals,
    };
    let mut pt = Transcript::new(b"embed-scatter");
    let (emb_m, gx0, _oh, proof) = prove_model_embed_scatter_ext(&wit, &emb_prime_claim, &mut pt);
    assert_eq!(emb_m.value, eval_base_at_ext(&emb_master, &emb_m.point), "E master anchor");
    assert_eq!(gx0.value, eval_base_at_ext(&grad_x0, &gx0.point), "grad_x0 claim matches committed grad_x0");

    let vp = ModelEmbedScatterVerify { n_s_vars, n_model_vars: nm, n_vocab_vars: nvoc, lr, token_ids: &target };
    let mut vt = Transcript::new(b"embed-scatter");
    let (emb_mv, gx0v) = verify_model_embed_scatter_ext(&vp, &emb_prime_claim, &mut vt, &proof).expect("honest verifies");
    assert_eq!((emb_mv.point.clone(), emb_mv.value), (emb_m.point.clone(), emb_m.value));
    assert_eq!((gx0v.point.clone(), gx0v.value), (gx0.point.clone(), gx0.value));

    for (prover, comm, claim, arity) in [(&ep, &ec, &emb_mv, nvoc + nm), (&gp, &gc, &gx0v, n_s_vars + nm)] {
        let mut ot = Transcript::new(b"anchor");
        let (val, op) = pcs.open_ext(prover, &claim.point, &mut ot);
        assert_eq!(val, claim.value);
        let mut avt = Transcript::new(b"anchor");
        assert!(pcs.verify_ext(comm, &claim.point, claim.value, &op, arity, &mut avt), "anchor opens");
    }

    // Tampered E' must break the reduction: the revealed grad is fixed by the
    // proof, so the shift lands on the E master anchor (it no longer opens).
    let bad = EvalClaim { point, value: emb_prime_claim.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"embed-scatter");
    let broke = match verify_model_embed_scatter_ext(&vp, &bad, &mut vt2, &proof) {
        None => true,
        Some((mb, _)) => mb.value != eval_base_at_ext(&emb_master, &mb.point),
    };
    assert!(broke, "tampered E' must break the embed scatter");
}

#[test]
fn model_embed_scatter_single_row_verifies_and_rejects() {
    run_embed_scatter(1);
}

#[test]
fn model_embed_scatter_multi_row_verifies_and_rejects() {
    run_embed_scatter(2);
}

/// RED TEAM ROUND 11 — the embedding scatter's SELECTOR was the prover's.
///
/// Before the fix, `ModelEmbedScatterVerify` carried `onehot: &[B]` and the
/// verifier checked the sum-check's one-hot claim against THAT array — the
/// prover's own object, bound to nothing else. The forgery runs at the TOP of
/// the prover (the whole witness — `onehot_t`, `grad_emb`, `E'` — is built
/// from the evil selector), so the proof is internally consistent and no
/// downstream tie can notice. Two selectors, BOTH ACCEPTED pre-fix:
///
/// * MISLABELLED — a one-hot of `(tok + 1) % Vocab`. Every position's
///   gradient is scattered into the WRONG embedding row: the attested step
///   trains the embedding of a token the statement never mentions.
/// * NULL — the all-zero matrix, which is not a one-hot at all. `grad_E = 0`,
///   so `E' = E`: the proof attests an SGD step in which the embedding table
///   provably did not move, while the auditor reads it as a trained step.
///
/// Post-fix the struct takes `token_ids` and derives the MLE, so the array
/// cannot be passed and both are refused. The honest one-hot of the declared
/// ids is carried in the same body as a CONTROL, so a fixture that stopped
/// proving anything fails there first.
fn run_embed_scatter_forged_selector(n_s_vars: usize) {
    use crate::transpose::transpose_evals;
    use crate::wide::fixed_point_to_field;
    let (nm, nvoc) = (2usize, 2usize);
    let (s, dm, voc) = (1usize << n_s_vars, 1usize << nm, 1usize << nvoc);
    let mut rng = test_rng();
    let lr = pow2::<B>(-12);
    let mf = 20u32;
    let mut sig = |r: &mut dyn ark_std::rand::RngCore| -> B {
        let m = (u16::rand(r) as u64) % 4096;
        if bool::rand(r) { -B::from(m) } else { B::from(m) }
    };
    let real: Vec<f64> = (0..voc * dm).map(|_| (f64::rand(&mut rng) - 0.5) * 2.0).collect();
    let emb_master: Vec<B> = real
        .iter()
        .map(|&x| { let sign = x < 0.0; let mag = (x.abs() * 2f64.powi(mf as i32)).round() as u64; fixed_point_to_field(sign, mag, mf) })
        .collect();
    let grad_x0: Vec<B> = (0..s * dm).map(|_| sig(&mut rng)).collect();
    let grad_x0_mat = Matrix::new(grad_x0.clone(), n_s_vars, nm);
    let ids: Vec<usize> = (0..s).map(|_| (u16::rand(&mut rng) as usize) % voc).collect();
    // A RANDOM incoming claim point. Not a constant one: with every
    // coordinate equal, `eq(r_v, ·)` collapses over bit-swapped vocab
    // indices (1 and 2 evaluate identically), and the mislabelled forgery
    // then "fails" for a reason that has nothing to do with the fix. Cost
    // this cheap mistake once, here, rather than in a future round's
    // conclusion.
    let claim_point: Vec<E> =
        (0..nvoc + nm).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();

    let attempt = |sel: &[B]| -> bool {
        let sel_t = Matrix::new(transpose_evals(sel, n_s_vars, nvoc), nvoc, n_s_vars);
        let grad_emb = matmul(&sel_t, &grad_x0_mat);
        let emb_prime: Vec<B> = (0..voc * dm).map(|i| emb_master[i] - lr * grad_emb.evals[i]).collect();
        let emb_prime_claim =
            EvalClaim { value: eval_base_at_ext(&emb_prime, &claim_point), point: claim_point.clone() };
        let wit = ModelEmbedScatterWitness {
            n_s_vars, n_model_vars: nm, n_vocab_vars: nvoc, lr, onehot_t: &sel_t,
            grad_x0: &grad_x0_mat, grad_emb: &grad_emb.evals,
        };
        let mut pt = Transcript::new(b"embed-scatter");
        let (_m, _g, oh, proof) = prove_model_embed_scatter_ext(&wit, &emb_prime_claim, &mut pt);
        // THE DEFECT, EXECUTED AND KEPT EXECUTED: the pre-fix verifier's
        // whole binding was `onehot_claim.value == eval_base_at_ext(vp.onehot, pt)`
        // against the array the caller handed in. It passes for EVERY `sel`,
        // including the two forgeries below — the proof is internally
        // consistent because the prover built its witness from the same
        // selector. Asserting it here means the finding stays reproducible
        // after the field it exploited is gone.
        assert_eq!(
            oh.value,
            eval_base_at_ext(sel, &oh.point),
            "the pre-fix check (claim vs. the prover's OWN selector) passes for any selector"
        );
        // The fix: the verifier holds the DECLARED ids and DERIVES the
        // selector. The prover's `sel` cannot reach it — there is no field.
        let vp = ModelEmbedScatterVerify { n_s_vars, n_model_vars: nm, n_vocab_vars: nvoc, lr, token_ids: &ids };
        let mut vt = Transcript::new(b"embed-scatter");
        verify_model_embed_scatter_ext(&vp, &emb_prime_claim, &mut vt, &proof).is_some()
    };

    let honest: Vec<B> =
        (0..s * voc).map(|i| if i % voc == ids[i / voc] { B::from(1u64) } else { B::from(0u64) }).collect();
    assert!(attempt(&honest), "control: the declared ids' own one-hot must verify");
    let evil: Vec<usize> = ids.iter().map(|&t| (t + 1) % voc).collect();
    assert_ne!(evil, ids, "the scattered rows and the declared tokens must differ");
    let mislabelled: Vec<B> =
        (0..s * voc).map(|i| if i % voc == evil[i / voc] { B::from(1u64) } else { B::from(0u64) }).collect();
    assert!(
        !attempt(&mislabelled),
        "THE VERIFIER ACCEPTS AN EMBEDDING SCATTER INTO ROWS THE DECLARED TOKENS DO NOT NAME."
    );
    let null = vec![B::from(0u64); s * voc];
    assert!(
        !attempt(&null),
        "THE VERIFIER ACCEPTS A TRAINING STEP IN WHICH THE EMBEDDING PROVABLY DID NOT MOVE."
    );
}

#[test]
fn the_embed_scatter_verifier_refuses_a_selector_that_is_not_the_declared_tokens_single() {
    run_embed_scatter_forged_selector(1);
}

#[test]
fn the_embed_scatter_verifier_refuses_a_selector_that_is_not_the_declared_tokens_multi() {
    run_embed_scatter_forged_selector(2);
}

/// BATCHED embedding scatter over B sequences: shared E updated ONCE from the
/// summed grad; each sequence's scatter produces its own grad_x0 claim + a
/// per-seq public-onehot check. E master opens at the shared point; per-seq
/// grad_x0 claims match; verifier passes; tampered E' breaks the shared master.
fn run_embed_scatter_batched(n_s_vars: usize, bsz: usize) {
    use crate::transpose::transpose_evals;
    use crate::wide::fixed_point_to_field;
    let (nm, nvoc) = (2usize, 2usize);
    let (s, dm, voc) = (1usize << n_s_vars, 1usize << nm, 1usize << nvoc);
    let mut rng = test_rng();
    let lr = pow2::<B>(-12);
    let mf = 20u32;

    // Shared embedding master E (Vocab×dm).
    let real: Vec<f64> = (0..voc * dm).map(|_| (f64::rand(&mut rng) - 0.5) * 2.0).collect();
    let emb_master: Vec<B> = real
        .iter()
        .map(|&x| { let sign = x < 0.0; let mag = (x.abs() * 2f64.powi(mf as i32)).round() as u64; fixed_point_to_field(sign, mag, mf) })
        .collect();

    // Per-sequence grad_x0 + onehot; grad_E_b = onehot_bᵀ·grad_x0_b.
    let mut grad_x0s = Vec::with_capacity(bsz);
    let mut grad_x0_mats = Vec::with_capacity(bsz);
    let mut onehots = Vec::with_capacity(bsz);
    let mut onehot_ts = Vec::with_capacity(bsz);
    let mut targets: Vec<Vec<usize>> = Vec::with_capacity(bsz);
    let mut grad_embs = Vec::with_capacity(bsz);
    for _ in 0..bsz {
        let grad_x0: Vec<B> = (0..s * dm).map(|_| sig(&mut rng)).collect();
        let grad_x0_mat = Matrix::new(grad_x0.clone(), n_s_vars, nm);
        let target: Vec<usize> = (0..s).map(|_| (u16::rand(&mut rng) as usize) % voc).collect();
        let onehot: Vec<B> = (0..s * voc).map(|i| if i % voc == target[i / voc] { B::from(1u64) } else { B::from(0u64) }).collect();
        let onehot_t = Matrix::new(transpose_evals(&onehot, n_s_vars, nvoc), nvoc, n_s_vars);
        let grad_emb = matmul(&onehot_t, &grad_x0_mat).evals;
        grad_x0s.push(grad_x0);
        grad_x0_mats.push(grad_x0_mat);
        targets.push(target);
        onehots.push(onehot);
        onehot_ts.push(onehot_t);
        grad_embs.push(grad_emb);
    }
    // E' = E − lr·Σ_b grad_E_b.
    let emb_prime: Vec<B> = (0..voc * dm).map(|i| emb_master[i] - lr * grad_embs.iter().map(|g| g[i]).sum::<B>()).collect();
    let point: Vec<E> = (0..nvoc + nm).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let emb_prime_claim = EvalClaim { value: eval_base_at_ext(&emb_prime, &point), point: point.clone() };

    let wits: Vec<ModelEmbedScatterWitness> = (0..bsz).map(|i| ModelEmbedScatterWitness {
        n_s_vars, n_model_vars: nm, n_vocab_vars: nvoc, lr, onehot_t: &onehot_ts[i], grad_x0: &grad_x0_mats[i], grad_emb: &grad_embs[i],
    }).collect();
    let mut pt = Transcript::new(b"embed-batched");
    let (emb_m, gx0s, _ohs, proof) = prove_model_embed_scatter_batched_ext(&wits, &emb_prime_claim, lr, &mut pt);
    assert_eq!(emb_m.value, eval_base_at_ext(&emb_master, &emb_m.point), "shared E master anchor");
    for i in 0..bsz {
        assert_eq!(gx0s[i].value, eval_base_at_ext(&grad_x0s[i], &gx0s[i].point), "grad_x0 seq {i}");
    }
    let vp = ModelEmbedScatterVerify { n_s_vars, n_model_vars: nm, n_vocab_vars: nvoc, lr, token_ids: &targets[0] };
    let oh_refs: Vec<&[usize]> = targets.iter().map(|t| t.as_slice()).collect();
    let mut vt = Transcript::new(b"embed-batched");
    let (emb_mv, gx0v) = verify_model_embed_scatter_batched_ext(&vp, &oh_refs, &emb_prime_claim, lr, &mut vt, &proof).expect("batched verifies");
    assert_eq!(emb_mv.value, emb_m.value);
    for i in 0..bsz { assert_eq!(gx0v[i].value, gx0s[i].value); }

    let bad = EvalClaim { point, value: emb_prime_claim.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"embed-batched");
    let broke = match verify_model_embed_scatter_batched_ext(&vp, &oh_refs, &bad, lr, &mut vt2, &proof) {
        None => true,
        Some((mb, _)) => mb.value != eval_base_at_ext(&emb_master, &mb.point),
    };
    assert!(broke, "tampered E' breaks the batched embed scatter");
}

#[test]
fn model_embed_scatter_batched_b1() { run_embed_scatter_batched(1, 1); }
#[test]
fn model_embed_scatter_batched_b3() { run_embed_scatter_batched(2, 3); }

// ---- full-model SGD spine (the culmination): end-to-end whole-model SGD step ----

/// THE full-model proven SGD step (1 layer, single head, clean-diamond,
/// weight-only-quant / fp32-master). Builds a consistent head + attn + MLP
/// backward reference, drives the spine from grad_x0 + all seven W_m' claims,
/// verifies it reduces up through the layer + head, and opens x0 (layer `a`) +
/// x_final + every layer master. A tampered grad_x0 is rejected.
fn run_sgd_spine(n_s_vars: usize) {
    use crate::fp8::Fp8;
    use crate::stark::mlp::base::silu_ref;
    use crate::lookup::Table;
    use crate::matmul::matmul;
    use crate::stark::train::ext::silu_prime_ref;
    use crate::transpose::transpose_evals;
    use crate::wide::fixed_point_to_field;
    use ark_ff::{BigInteger, PrimeField};
    let (ns, nm, nd, nf, nv) = (n_s_vars, 2usize, 1usize, 3usize, 3usize); // dm=4,d=2,dff=8,V=8
    let (s, dm, d, dff, v) = (1usize << ns, 1usize << nm, 1usize << nd, 1usize << nf, 1usize << nv);
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();
    let lr = pow2::<B>(-10);
    let mf = 20u32;
    let softmax_frac = 20u32;

    let mk_bf16 = |n: usize, rng: &mut dyn ark_std::rand::RngCore| -> (Vec<Bf16>, Vec<B>, Vec<f64>, RmsNormParams) {
        let bf: Vec<Bf16> = (0..n).map(|_| Bf16::quantize((f64::rand(rng) - 0.5) * 2.0)).collect();
        let f: Vec<B> = bf.iter().map(|q| q.to_field::<B>()).collect();
        let r: Vec<f64> = bf.iter().map(|q| q.dequantize()).collect();
        let rms = RmsNormParams { n_col: nm, in_frac: bf16_inf(&bf), r_frac: 16, eps_magnitude: 1, accuracy_bits: 8 };
        (bf, f, r, rms)
    };
    // Clean-diamond master weight: master ≈ real (fine grid), fp8 = fp8(master).
    let mk_w = |n: usize, rng: &mut dyn ark_std::rand::RngCore| -> (Vec<B>, Vec<Fp8>) {
        let mut master = Vec::with_capacity(n); let mut fp8 = Vec::with_capacity(n);
        for _ in 0..n {
            let real = (f64::rand(rng) - 0.5) * 0.4; let sign = real < 0.0;
            let mag = (real.abs() * 2f64.powi(mf as i32)).round() as u64;
            master.push(fixed_point_to_field(sign, mag, mf));
            let val = if sign { -(mag as f64) } else { mag as f64 } * 2f64.powi(-(mf as i32));
            fp8.push(Fp8::quantize(val));
        }
        (master, fp8)
    };
    let ff = |x: &[Fp8]| -> Vec<B> { x.iter().map(|q| q.to_field::<B>()).collect() };
    let m = |e: &[B], nr: usize, nc: usize| Matrix::new(e.to_vec(), nr, nc);
    let out_frac = 24u32;
    let qf = |x: f64| fixed_point_to_field::<B>(x < 0.0, (x.abs() * 2f64.powi(out_frac as i32)).round() as u64, out_frac);

    // ===== HEAD: x_final → nf → logits → CE → grad_x_final =====
    let (xf_bf, x_final, x_final_real, rms_f) = mk_bf16(s * dm, &mut rng);
    let (nf_wide, _) = rmsnorm(&x_final, &x_final_real, &rms_f, s, dm, nm);
    let nf_mat = m(&nf_wide, ns, nm);
    let real_u: Vec<f64> = (0..dm * v).map(|_| (f64::rand(&mut rng) - 0.5) * 0.4).collect();
    let mxw = real_u.iter().fold(0.0f64, |a, x| a.max(x.abs()));
    let s_unemb = (crate::mixed::RESCALE_TARGET / mxw).log2().floor() as i32;
    let w_unemb_fp8: Vec<Fp8> = real_u.iter().map(|&val| Fp8::quantize(val * 2f64.powi(s_unemb))).collect();
    let w_unemb: Vec<B> = ff(&w_unemb_fp8);
    let w_unemb_mat = m(&w_unemb, nm, nv);
    let (wup_h, wuc_h) = commit(&pcs, &w_unemb_mat);
    let logits_prod = matmul(&nf_mat, &w_unemb_mat);
    let s_w = s_unemb; // undo the fp8 per-tensor scale → real logit (see `run`)
    let inv_sw = pow2::<B>(-s_w);
    let logits_real: Vec<B> = logits_prod.evals.iter().map(|&z| z * inv_sw).collect();
    let (_exp_cfg, tables, exp_int, sum_exp_int) = lm_head_wide_exp(&logits_real, s, v);
    let sum_exp_field: Vec<B> = sum_exp_int.iter().map(|&x| B::from(x as u64)).collect();
    let target: Vec<usize> = (0..s).map(|_| (u16::rand(&mut rng) as usize) % v).collect();
    let two_f = 1i128 << softmax_frac; let inv = pow2::<B>(-(softmax_frac as i32));
    let mut grad_logits = vec![B::from(0u64); s * v];
    for i in 0..s { let dd = sum_exp_int[i] as i128; for j in 0..v {
        let q = crate::stark::requant_ext::round_div_i128(exp_int[i * v + j] * two_f, dd);
        let oh = if j == target[i] { B::from(1u64) } else { B::from(0u64) };
        grad_logits[i * v + j] = B::from(q as u64) * inv - oh;
    } }
    let onehot: Vec<B> = (0..s * v).map(|i| if i % v == target[i / v] { B::from(1u64) } else { B::from(0u64) }).collect();
    let grad_logits_prod: Vec<B> = grad_logits.iter().map(|&g| g * inv_sw).collect();
    let glp_mat = m(&grad_logits_prod, ns, nv);
    let mut grad_nf = vec![B::from(0u64); s * dm];
    for i in 0..s { for c in 0..dm { grad_nf[i * dm + c] = (0..v).map(|j| grad_logits_prod[i * v + j] * w_unemb[c * v + j]).sum(); } }
    let grad_x_final = drmsnorm(&grad_nf, &x_final, &x_final_real, &rms_f, s, dm, nm);
    let head_wit = ModelHeadBwdWitness {
        n_s_vars: ns, n_model_vars: nm, n_vocab_vars: nv, rms: rms_f, x_final: &x_final, x_final_real: &x_final_real,
        nf: &nf_mat, grad_nf: &grad_nf, grad_logits_prod: &glp_mat, w_unemb: &w_unemb_mat, wunemb_prover: &wup_h,
        s_w, logits_real: &logits_real, exp_int: &exp_int, sum_exp_int: &sum_exp_int, sum_exp_field: &sum_exp_field,
        token_ids: &target, softmax_frac, tables: &tables,
    };
    let (xfp, xfc) = commit(&pcs, &m(&x_final, ns, nm));

    // ===== MLP block (input x2), grad_out = grad_x_final =====
    let (_x2_bf, x2, x2_real, rms2) = mk_bf16(s * dm, &mut rng);
    let (master_gate, wgate_fp8) = mk_w(dm * dff, &mut rng);
    let (master_up, wup_fp8) = mk_w(dm * dff, &mut rng);
    let (master_down, wdown_fp8) = mk_w(dff * dm, &mut rng);
    let (normed2, normed2_real) = rmsnorm(&x2, &x2_real, &rms2, s, dm, nm);
    let normed2_mat = m(&normed2, ns, nm);
    let gate: Vec<B> = matmul(&normed2_mat, &m(&ff(&wgate_fp8), nm, nf)).evals;
    let up: Vec<B> = matmul(&normed2_mat, &m(&ff(&wup_fp8), nm, nf)).evals;
    let wgate_real: Vec<f64> = wgate_fp8.iter().map(|q| q.dequantize()).collect();
    // A5: the PUBLIC frac the gate buffer decodes at — normed's frac plus the
    // finest frac the FP8 gate weights carry. Stated, never read off the table.
    let mlp_gate_frac = rms2.in_frac
        + rms2.r_frac
        + wgate_fp8
            .iter()
            .map(|q| { let (_, mm, k) = crate::dyadic::Dyadic::dyadic(*q); if mm != 0 && k < 0 { (-k) as u32 } else { 0 } })
            .max()
            .unwrap_or(0);
    let mut gate_real = vec![0.0f64; s * dff];
    for i in 0..s { for j in 0..dff { gate_real[i * dff + j] = (0..dm).map(|k| normed2_real[i * dm + k] * wgate_real[k * dff + j]).sum(); } }
    let silu: Vec<B> = gate_real.iter().map(|&g| qf(silu_ref(g))).collect();
    let silu_prime_m: Vec<B> = gate_real.iter().map(|&g| qf(silu_prime_ref(g))).collect();
    let mut idxm: Vec<usize> = (0..s * dff).collect();
    idxm.sort_by(|&a, &b| gate[a].into_bigint().cmp(&gate[b].into_bigint()));
    idxm.dedup_by(|&mut a, &mut b| gate[a] == gate[b]);
    let silu_table = Table { inputs: idxm.iter().map(|&i| gate[i]).collect(), outputs: idxm.iter().map(|&i| silu[i]).collect() };
    let table_deriv = Table { inputs: idxm.iter().map(|&i| gate[i]).collect(), outputs: idxm.iter().map(|&i| silu_prime_m[i]).collect() };
    let h: Vec<B> = (0..s * dff).map(|i| silu[i] * up[i]).collect();
    let grad_out_mlp = &grad_x_final; // dL/dx3
    let wdf = ff(&wdown_fp8);
    let mut grad_h = vec![B::from(0u64); s * dff];
    for i in 0..s { for kff in 0..dff { grad_h[i * dff + kff] = (0..dm).map(|j| grad_out_mlp[i * dm + j] * wdf[kff * dm + j]).sum(); } }
    let grad_silu: Vec<B> = (0..s * dff).map(|i| grad_h[i] * up[i]).collect();
    let grad_up: Vec<B> = (0..s * dff).map(|i| grad_h[i] * silu[i]).collect();
    let grad_gate: Vec<B> = (0..s * dff).map(|i| grad_silu[i] * silu_prime_m[i]).collect();
    let wgf = ff(&wgate_fp8); let wuf2 = ff(&wup_fp8);
    let mut gn_g = vec![B::from(0u64); s * dm]; let mut gn_u = vec![B::from(0u64); s * dm];
    for i in 0..s { for c in 0..dm {
        gn_g[i * dm + c] = (0..dff).map(|k| grad_gate[i * dff + k] * wgf[c * dff + k]).sum();
        gn_u[i * dm + c] = (0..dff).map(|k| grad_up[i * dff + k] * wuf2[c * dff + k]).sum();
    } }
    let gn_mlp: Vec<B> = (0..s * dm).map(|i| gn_g[i] + gn_u[i]).collect();
    let grad_x_mlp = drmsnorm(&gn_mlp, &x2, &x2_real, &rms2, s, dm, nm);
    let h_t = Matrix::new(transpose_evals(&h, ns, nf), nf, ns);
    let normed2_t = Matrix::new(transpose_evals(&normed2, ns, nm), nm, ns);
    let gw_down = matmul(&h_t, &m(grad_out_mlp, ns, nm)).evals;
    let gw_gate = matmul(&normed2_t, &m(&grad_gate, ns, nf)).evals;
    let gw_up = matmul(&normed2_t, &m(&grad_up, ns, nf)).evals;

    // ===== dL/dx2 = dL/dx3 + grad_x_mlp =====
    let grad_x2: Vec<B> = (0..s * dm).map(|i| grad_x_final[i] + grad_x_mlp[i]).collect();

    // ===== Attn block (input a = x0), grad_out = dL/dx2 =====
    let (a_bf, a, a_real, rms_a) = mk_bf16(s * dm, &mut rng);
    let (master_q, wq_fp8) = mk_w(dm * d, &mut rng);
    let (master_k, wk_fp8) = mk_w(dm * d, &mut rng);
    let (master_v, wv_fp8) = mk_w(dm * d, &mut rng);
    let (master_o, wo_fp8) = mk_w(d * dm, &mut rng);
    let _ = &a_bf;
    let (normed, _) = rmsnorm(&a, &a_real, &rms_a, s, dm, nm);
    let normed_mat = m(&normed, ns, nm);
    let proj = |wf: &[B]| matmul(&normed_mat, &m(wf, nm, nd)).evals;
    let q = proj(&ff(&wq_fp8)); let k = proj(&ff(&wk_fp8)); let vv = proj(&ff(&wv_fp8));
    let p: Vec<B> = (0..s * s).map(|_| sig(&mut rng)).collect();
    let mut av = vec![B::from(0u64); s * d];
    for i in 0..s { for c in 0..d { av[i * d + c] = (0..s).map(|j| p[i * s + j] * vv[j * d + c]).sum(); } }
    let wof = ff(&wo_fp8);
    let mut grad_av = vec![B::from(0u64); s * d];
    for i in 0..s { for c in 0..d { grad_av[i * d + c] = (0..dm).map(|j| grad_x2[i * dm + j] * wof[c * dm + j]).sum(); } }
    let mut grad_p = vec![B::from(0u64); s * s];
    for i in 0..s { for j in 0..s { grad_p[i * s + j] = (0..d).map(|c| grad_av[i * d + c] * vv[j * d + c]).sum(); } }
    let mut grad_v = vec![B::from(0u64); s * d];
    for j in 0..s { for c in 0..d { grad_v[j * d + c] = (0..s).map(|i| p[i * s + j] * grad_av[i * d + c]).sum(); } }
    let mut grad_scores = vec![B::from(0u64); s * s];
    for i in 0..s { let dot: B = (0..s).map(|j| p[i * s + j] * grad_p[i * s + j]).sum(); for j in 0..s { grad_scores[i * s + j] = p[i * s + j] * grad_p[i * s + j] - p[i * s + j] * dot; } }
    let mut grad_q = vec![B::from(0u64); s * d];
    for i in 0..s { for c in 0..d { grad_q[i * d + c] = (0..s).map(|j| grad_scores[i * s + j] * k[j * d + c]).sum(); } }
    let mut grad_k = vec![B::from(0u64); s * d];
    for j in 0..s { for c in 0..d { grad_k[j * d + c] = (0..s).map(|i| grad_scores[i * s + j] * q[i * d + c]).sum(); } }
    let bwd_in = |grad: &[B], wf: &[B]| -> Vec<B> { let mut o = vec![B::from(0u64); s * dm]; for i in 0..s { for c in 0..dm { o[i * dm + c] = (0..d).map(|j| grad[i * d + j] * wf[c * d + j]).sum(); } } o };
    let gnq = bwd_in(&grad_q, &ff(&wq_fp8)); let gnk = bwd_in(&grad_k, &ff(&wk_fp8)); let gnv = bwd_in(&grad_v, &ff(&wv_fp8));
    let gn_attn: Vec<B> = (0..s * dm).map(|i| gnq[i] + gnk[i] + gnv[i]).collect();
    let grad_x_attn = drmsnorm(&gn_attn, &a, &a_real, &rms_a, s, dm, nm);
    let av_t = Matrix::new(transpose_evals(&av, ns, nd), nd, ns);
    let normed_t = Matrix::new(transpose_evals(&normed, ns, nm), nm, ns);
    let gw_o = matmul(&av_t, &m(&grad_x2, ns, nm)).evals;
    let gw_q = matmul(&normed_t, &m(&grad_q, ns, nd)).evals;
    let gw_k = matmul(&normed_t, &m(&grad_k, ns, nd)).evals;
    let gw_v = matmul(&normed_t, &m(&grad_v, ns, nd)).evals;

    // ===== grad_x0 = dL/dx2 + grad_x_attn =====
    let grad_x0: Vec<B> = (0..s * dm).map(|i| grad_x2[i] + grad_x_attn[i]).collect();

    // W' claims + commits.
    let wprime = |wm: &[B], gw: &[B]| -> Vec<B> { (0..wm.len()).map(|i| wm[i] - lr * gw[i]).collect() };
    let rp = |n: usize, rng: &mut dyn ark_std::rand::RngCore| -> Vec<E> { (0..n).map(|_| crate::test_ext::ext_draw(|| B::rand(rng))).collect() };
    let mkc = |we: Vec<B>, nvv: usize, rng: &mut dyn ark_std::rand::RngCore| -> EvalClaim<E> { let pt = rp(nvv, rng); EvalClaim { value: eval_base_at_ext(&we, &pt), point: pt } };
    let wq_p = mkc(wprime(&master_q, &gw_q), nm + nd, &mut rng);
    let wk_p = mkc(wprime(&master_k, &gw_k), nm + nd, &mut rng);
    let wv_p = mkc(wprime(&master_v, &gw_v), nm + nd, &mut rng);
    let wo_p = mkc(wprime(&master_o, &gw_o), nd + nm, &mut rng);
    let wgate_p = mkc(wprime(&master_gate, &gw_gate), nm + nf, &mut rng);
    let wup_p = mkc(wprime(&master_up, &gw_up), nm + nf, &mut rng);
    let wdown_p = mkc(wprime(&master_down, &gw_down), nf + nm, &mut rng);
    let (ap, ac) = commit(&pcs, &m(&a, ns, nm));
    let (mqp, mqc) = commit(&pcs, &m(&master_q, nm, nd));
    let (mdp, mdc) = commit(&pcs, &m(&master_down, nf, nm));

    // transposes for the units.
    let wq_t = Matrix::new(transpose_evals(&ff(&wq_fp8), nm, nd), nd, nm);
    let wk_t = Matrix::new(transpose_evals(&ff(&wk_fp8), nm, nd), nd, nm);
    let wv_t = Matrix::new(transpose_evals(&ff(&wv_fp8), nm, nd), nd, nm);
    let wo_t = Matrix::new(transpose_evals(&wof, nd, nm), nm, nd);
    let wgate_t = Matrix::new(transpose_evals(&ff(&wgate_fp8), nm, nf), nf, nm);
    let wup_t = Matrix::new(transpose_evals(&ff(&wup_fp8), nm, nf), nf, nm);
    let wdown_t = Matrix::new(transpose_evals(&wdf, nf, nm), nm, nf);
    let v_t = Matrix::new(transpose_evals(&vv, ns, nd), nd, ns);
    let p_t = Matrix::new(transpose_evals(&p, ns, ns), ns, ns);
    let gs_t = Matrix::new(transpose_evals(&grad_scores, ns, ns), ns, ns);

    let attn_wit = AttnBwdSgdWitness {
        n_s_vars: ns, n_model_vars: nm, n_dim_vars: nd, rms: rms_a, lr, x: &a, x_real: &a_real, normed: &normed_mat, normed_t: &normed_t,
        q: &m(&q, ns, nd), k: &m(&k, ns, nd), v: &m(&vv, ns, nd), v_t: &v_t, p: &m(&p, ns, ns), p_t: &p_t, av: &m(&av, ns, nd), av_t: &av_t,
        grad_out: &m(&grad_x2, ns, nm), grad_av: &m(&grad_av, ns, nd), grad_p: &grad_p, grad_scores: &m(&grad_scores, ns, ns),
        grad_scores_t: &gs_t, grad_q: &m(&grad_q, ns, nd), grad_k: &m(&grad_k, ns, nd), grad_v: &m(&grad_v, ns, nd),
        grad_normed: &gn_attn, grad_normed_q: &gnq, grad_normed_k: &gnk, grad_w_q: &gw_q, grad_w_k: &gw_k, grad_w_v: &gw_v, grad_w_o: &gw_o,
    };
    let attn_w = AttnBwdSgdWeights {
        wq_fp8_mat: &m(&ff(&wq_fp8), nm, nd), wq_t_mat: &wq_t, wq_fp8: &wq_fp8, master_q: &master_q,
        wk_fp8_mat: &m(&ff(&wk_fp8), nm, nd), wk_t_mat: &wk_t, wk_fp8: &wk_fp8, master_k: &master_k,
        wv_fp8_mat: &m(&ff(&wv_fp8), nm, nd), wv_t_mat: &wv_t, wv_fp8: &wv_fp8, master_v: &master_v,
        wo_fp8: &wo_fp8, master_o: &master_o, wo_t_mat: &wo_t, master_frac: mf,
    };
    let mlp_wit = MlpBwdSgdWitness {
        n_s_vars: ns, n_model_vars: nm, n_ff_vars: nf, rms: rms2, lr, x: &x2, x_real: &x2_real, normed: &normed2_mat, normed_t: &normed2_t,
        gate_field: &gate, silu: &m(&silu, ns, nf), silu_prime: &m(&silu_prime_m, ns, nf), up: &m(&up, ns, nf), h: &m(&h, ns, nf), h_t: &h_t,
        grad_out: &m(grad_out_mlp, ns, nm), grad_h: &m(&grad_h, ns, nf), grad_silu: &m(&grad_silu, ns, nf), grad_up: &m(&grad_up, ns, nf),
        grad_gate: &m(&grad_gate, ns, nf), grad_normed: &gn_mlp, grad_normed_g: &gn_g, grad_w_gate: &gw_gate, grad_w_up: &gw_up, grad_w_down: &gw_down,
        silu_table: &silu_table, table_deriv: &table_deriv,
    };
    let mlp_w = MlpBwdSgdWeights {
        wgate_fp8_mat: &m(&ff(&wgate_fp8), nm, nf), wgate_t_mat: &wgate_t, wgate_fp8: &wgate_fp8, master_gate: &master_gate,
        wup_fp8_mat: &m(&ff(&wup_fp8), nm, nf), wup_t_mat: &wup_t, wup_fp8: &wup_fp8, master_up: &master_up,
        wdown_fp8: &wdown_fp8, master_down: &master_down, wdown_t_mat: &wdown_t, master_frac: mf,
    };
    let layer_wit = SgdLayerWitness { n_s_vars: ns, n_model_vars: nm, attn: &attn_wit, mlp: &mlp_wit, grad_x_attn: &grad_x_attn, grad_x2: &grad_x2, grad_x_mlp: &grad_x_mlp, grad_x3: &grad_x_final };
    let layer_ws = SgdLayerWeights { attn: &attn_w, mlp: &mlp_w };
    let layer_prime = SgdLayerPrime { wq: &wq_p, wk: &wk_p, wv: &wv_p, wo: &wo_p, wgate: &wgate_p, wup: &wup_p, wdown: &wdown_p };

    let point: Vec<E> = (0..ns + nm).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let grad_x0_claim = EvalClaim { value: eval_base_at_ext(&grad_x0, &point), point: point.clone() };

    let mut pt = Transcript::new(b"model-sgd-spine");
    let (claims, proof) = prove_model_sgd_spine_ext(&pcs, &[layer_wit], &[layer_ws], &[layer_prime], &head_wit, &grad_x0_claim, &mut pt);
    assert_eq!(claims.layers[0].a.value, eval_base_at_ext(&a, &claims.layers[0].a.point), "x0 = layer a");
    assert_eq!(claims.x_final.value, eval_base_at_ext(&x_final, &claims.x_final.point), "x_final");
    assert_eq!(claims.layers[0].attn_masters[0].value, eval_base_at_ext(&master_q, &claims.layers[0].attn_masters[0].point), "master_q");
    assert_eq!(claims.layers[0].mlp_masters[2].value, eval_base_at_ext(&master_down, &claims.layers[0].mlp_masters[2].point), "master_down");

    let attn_vp = AttnBwdSgdVerify { rms: rms_a, lr, master_frac: mf, n_s_vars: ns, n_model_vars: nm, n_dim_vars: nd };
    let mlp_vp = MlpBwdSgdVerify { silu_table: &silu_table, table_deriv: &table_deriv, gate_frac: mlp_gate_frac, act_out_frac: out_frac, rms: rms2, lr, master_frac: mf, n_s_vars: ns, n_model_vars: nm, n_ff_vars: nf };
    let layer_vp = SgdLayerVerify { n_s_vars: ns, n_model_vars: nm, attn: attn_vp, mlp: mlp_vp };
    let head_vp = ModelHeadBwdVerify { rms: rms_f, wunemb_c: &wuc_h, s_w, token_ids: &target, sum_exp_int: &sum_exp_int, sum_exp_field: &sum_exp_field, softmax_frac, tables: &tables, n_s_vars: ns, n_model_vars: nm, n_vocab_vars: nv };
    let mut vt = Transcript::new(b"model-sgd-spine");
    let out = verify_model_sgd_spine_ext(&pcs, &[layer_vp], &[layer_prime], &head_vp, &grad_x0_claim, &mut vt, &proof).expect("honest spine verifies");
    assert_eq!(out.x_final.value, claims.x_final.value);

    // open x0 (layer a) + x_final + master_q + master_down.
    for (pr, c, claim) in [(&ap, &ac, &out.layers[0].a), (&xfp, &xfc, &out.x_final), (&mqp, &mqc, &out.layers[0].attn_masters[0]), (&mdp, &mdc, &out.layers[0].mlp_masters[2])] {
        let arity = claim.point.len();
        let mut ot = Transcript::new(b"a"); let (val, op) = pcs.open_ext(pr, &claim.point, &mut ot); assert_eq!(val, claim.value);
        let mut avt = Transcript::new(b"a"); assert!(pcs.verify_ext(c, &claim.point, claim.value, &op, arity, &mut avt), "anchor opens");
    }

    let bad = EvalClaim { point, value: grad_x0_claim.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"model-sgd-spine");
    let broke = match verify_model_sgd_spine_ext(&pcs, &[SgdLayerVerify { n_s_vars: ns, n_model_vars: nm, attn: AttnBwdSgdVerify { rms: rms_a, lr, master_frac: mf, n_s_vars: ns, n_model_vars: nm, n_dim_vars: nd }, mlp: MlpBwdSgdVerify { silu_table: &silu_table, table_deriv: &table_deriv, gate_frac: mlp_gate_frac, act_out_frac: out_frac, rms: rms2, lr, master_frac: mf, n_s_vars: ns, n_model_vars: nm, n_ff_vars: nf } }], &[SgdLayerPrime { wq: &wq_p, wk: &wk_p, wv: &wv_p, wo: &wo_p, wgate: &wgate_p, wup: &wup_p, wdown: &wdown_p }], &head_vp, &bad, &mut vt2, &proof) {
        None => true, Some(c) => c.x_final.value != eval_base_at_ext(&x_final, &c.x_final.point),
    };
    assert!(broke, "tampered grad_x0 must break the full-model SGD spine");
}

#[test]
fn model_sgd_spine_single_row_verifies_and_rejects() { run_sgd_spine(1); }
#[test]
fn model_sgd_spine_multi_row_verifies_and_rejects() { run_sgd_spine(2); }

/// THE WHOLE-MODEL proven SGD step (embedding + layer + head all updated).
/// Wraps the spine with the embedding-gradient scatter (below) and the
/// head-backward-SGD (above): drives from E' + every layer W' + W_unemb'; the
/// embed scatter PRODUCES grad_x0 (commit-nothing), the layer chain reduces it
/// to grad_x_final, the head closes it to the CE gradient + updates W_unemb.
/// Opens the E master, x0 (layer a), x_final, W_unemb master, and layer masters;
/// a tampered E' breaks the embedding master anchor.
fn run_full_sgd(n_s_vars: usize) {
    use crate::fp8::Fp8;
    use crate::stark::mlp::base::silu_ref;
    use crate::lookup::Table;
    use crate::matmul::matmul;
    use crate::stark::train::ext::silu_prime_ref;
    use crate::transpose::transpose_evals;
    use crate::wide::fixed_point_to_field;
    use ark_ff::{BigInteger, PrimeField};
    let (ns, nm, nd, nf, nv, nvoc) = (n_s_vars, 2usize, 1usize, 3usize, 3usize, 3usize); // dm=4,d=2,dff=8,V=8,Vocab=8
    let (s, dm, d, dff, v, voc) = (1usize << ns, 1usize << nm, 1usize << nd, 1usize << nf, 1usize << nv, 1usize << nvoc);
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();
    let lr = pow2::<B>(-10);
    let mf = 20u32;
    let softmax_frac = 20u32;

    let mk_bf16 = |n: usize, rng: &mut dyn ark_std::rand::RngCore| -> (Vec<Bf16>, Vec<B>, Vec<f64>, RmsNormParams) {
        let bf: Vec<Bf16> = (0..n).map(|_| Bf16::quantize((f64::rand(rng) - 0.5) * 2.0)).collect();
        let f: Vec<B> = bf.iter().map(|q| q.to_field::<B>()).collect();
        let r: Vec<f64> = bf.iter().map(|q| q.dequantize()).collect();
        let rms = RmsNormParams { n_col: nm, in_frac: bf16_inf(&bf), r_frac: 16, eps_magnitude: 1, accuracy_bits: 8 };
        (bf, f, r, rms)
    };
    let mk_w = |n: usize, rng: &mut dyn ark_std::rand::RngCore| -> (Vec<B>, Vec<Fp8>) {
        let mut master = Vec::with_capacity(n); let mut fp8 = Vec::with_capacity(n);
        for _ in 0..n {
            let real = (f64::rand(rng) - 0.5) * 0.4; let sign = real < 0.0;
            let mag = (real.abs() * 2f64.powi(mf as i32)).round() as u64;
            master.push(fixed_point_to_field(sign, mag, mf));
            let val = if sign { -(mag as f64) } else { mag as f64 } * 2f64.powi(-(mf as i32));
            fp8.push(Fp8::quantize(val));
        }
        (master, fp8)
    };
    let ff = |x: &[Fp8]| -> Vec<B> { x.iter().map(|q| q.to_field::<B>()).collect() };
    let m = |e: &[B], nr: usize, nc: usize| Matrix::new(e.to_vec(), nr, nc);
    let out_frac = 24u32;
    let qf = |x: f64| fixed_point_to_field::<B>(x < 0.0, (x.abs() * 2f64.powi(out_frac as i32)).round() as u64, out_frac);

    // ===== HEAD (head-backward-SGD): x_final → nf → logits (VIRTUAL W_unemb) → CE =====
    let (_xf_bf, x_final, x_final_real, rms_f) = mk_bf16(s * dm, &mut rng);
    let (nf_wide, _) = rmsnorm(&x_final, &x_final_real, &rms_f, s, dm, nm);
    let nf_mat = m(&nf_wide, ns, nm);
    let nf_t_mat = Matrix::new(transpose_evals(&nf_wide, ns, nm), nm, ns);
    let real_u: Vec<f64> = (0..dm * v).map(|_| (f64::rand(&mut rng) - 0.5) * 0.4).collect();
    let mxw = real_u.iter().fold(0.0f64, |a, x| a.max(x.abs()));
    let s_unemb = (256.0 / mxw).log2().floor() as i32;
    let mut master_unemb = vec![B::from(0u64); dm * v];
    let mut w_unemb_fp8: Vec<Fp8> = Vec::with_capacity(dm * v);
    for i in 0..dm * v {
        let scaled = real_u[i] * 2f64.powi(s_unemb);
        let sign = scaled < 0.0;
        let mag = (scaled.abs() * 2f64.powi(mf as i32)).round() as u64;
        master_unemb[i] = fixed_point_to_field(sign, mag, mf);
        let val = if sign { -(mag as f64) } else { mag as f64 } * 2f64.powi(-(mf as i32));
        w_unemb_fp8.push(Fp8::quantize(val));
    }
    let w_unemb: Vec<B> = ff(&w_unemb_fp8);
    let w_unemb_mat = m(&w_unemb, nm, nv);
    let w_unemb_t_mat = Matrix::new(transpose_evals(&w_unemb, nm, nv), nv, nm);
    let logits_prod = matmul(&nf_mat, &w_unemb_mat);
    let s_w = s_unemb; // undo the fp8 per-tensor scale → real logit (see `run`)
    let inv_sw = pow2::<B>(-s_w);
    let logits_real: Vec<B> = logits_prod.evals.iter().map(|&z| z * inv_sw).collect();
    let (_exp_cfg, tables, exp_int, sum_exp_int) = lm_head_wide_exp(&logits_real, s, v);
    let sum_exp_field: Vec<B> = sum_exp_int.iter().map(|&x| B::from(x as u64)).collect();
    let target: Vec<usize> = (0..s).map(|_| (u16::rand(&mut rng) as usize) % v).collect();
    let two_f = 1i128 << softmax_frac; let inv = pow2::<B>(-(softmax_frac as i32));
    let mut grad_logits = vec![B::from(0u64); s * v];
    for i in 0..s { let dd = sum_exp_int[i] as i128; for j in 0..v {
        let q = crate::stark::requant_ext::round_div_i128(exp_int[i * v + j] * two_f, dd);
        let oh = if j == target[i] { B::from(1u64) } else { B::from(0u64) };
        grad_logits[i * v + j] = B::from(q as u64) * inv - oh;
    } }
    let onehot: Vec<B> = (0..s * v).map(|i| if i % v == target[i / v] { B::from(1u64) } else { B::from(0u64) }).collect();
    let grad_logits_prod: Vec<B> = grad_logits.iter().map(|&g| g * inv_sw).collect();
    let glp_mat = m(&grad_logits_prod, ns, nv);
    let mut grad_nf = vec![B::from(0u64); s * dm];
    for i in 0..s { for c in 0..dm { grad_nf[i * dm + c] = (0..v).map(|j| grad_logits_prod[i * v + j] * w_unemb[c * v + j]).sum(); } }
    let grad_x_final = drmsnorm(&grad_nf, &x_final, &x_final_real, &rms_f, s, dm, nm);
    let grad_w_unemb = matmul(&nf_t_mat, &glp_mat); // dm×V
    let wunemb_prime: Vec<B> = (0..dm * v).map(|i| master_unemb[i] - lr * grad_w_unemb.evals[i]).collect();
    let head_wit = ModelHeadBwdSgdWitness {
        n_s_vars: ns, n_model_vars: nm, n_vocab_vars: nv, rms: rms_f, lr, x_final: &x_final, x_final_real: &x_final_real,
        nf: &nf_mat, nf_t: &nf_t_mat, grad_nf: &grad_nf, grad_logits_prod: &glp_mat, wunemb_fp8_mat: &w_unemb_mat,
        wunemb_t_mat: &w_unemb_t_mat, wunemb_fp8: &w_unemb_fp8, master_unemb: &master_unemb, s_w, master_frac: mf,
        logits_real: &logits_real, exp_int: &exp_int, sum_exp_int: &sum_exp_int, sum_exp_field: &sum_exp_field,
        token_ids: &target, softmax_frac, tables: &tables, grad_w_unemb: &grad_w_unemb.evals,
    };
    let (xfp, xfc) = commit(&pcs, &m(&x_final, ns, nm));
    let (mup, muc) = commit(&pcs, &m(&master_unemb, nm, nv));

    // ===== MLP block (input x2), grad_out = grad_x_final =====
    let (_x2_bf, x2, x2_real, rms2) = mk_bf16(s * dm, &mut rng);
    let (master_gate, wgate_fp8) = mk_w(dm * dff, &mut rng);
    let (master_up, wup_fp8) = mk_w(dm * dff, &mut rng);
    let (master_down, wdown_fp8) = mk_w(dff * dm, &mut rng);
    let (normed2, normed2_real) = rmsnorm(&x2, &x2_real, &rms2, s, dm, nm);
    let normed2_mat = m(&normed2, ns, nm);
    let gate: Vec<B> = matmul(&normed2_mat, &m(&ff(&wgate_fp8), nm, nf)).evals;
    let up: Vec<B> = matmul(&normed2_mat, &m(&ff(&wup_fp8), nm, nf)).evals;
    let wgate_real: Vec<f64> = wgate_fp8.iter().map(|q| q.dequantize()).collect();
    // A5: the PUBLIC frac the gate buffer decodes at — normed's frac plus the
    // finest frac the FP8 gate weights carry. Stated, never read off the table.
    let mlp_gate_frac = rms2.in_frac
        + rms2.r_frac
        + wgate_fp8
            .iter()
            .map(|q| { let (_, mm, k) = crate::dyadic::Dyadic::dyadic(*q); if mm != 0 && k < 0 { (-k) as u32 } else { 0 } })
            .max()
            .unwrap_or(0);
    let mut gate_real = vec![0.0f64; s * dff];
    for i in 0..s { for j in 0..dff { gate_real[i * dff + j] = (0..dm).map(|k| normed2_real[i * dm + k] * wgate_real[k * dff + j]).sum(); } }
    let silu: Vec<B> = gate_real.iter().map(|&g| qf(silu_ref(g))).collect();
    let silu_prime_m: Vec<B> = gate_real.iter().map(|&g| qf(silu_prime_ref(g))).collect();
    let mut idxm: Vec<usize> = (0..s * dff).collect();
    idxm.sort_by(|&a, &b| gate[a].into_bigint().cmp(&gate[b].into_bigint()));
    idxm.dedup_by(|&mut a, &mut b| gate[a] == gate[b]);
    let silu_table = Table { inputs: idxm.iter().map(|&i| gate[i]).collect(), outputs: idxm.iter().map(|&i| silu[i]).collect() };
    let table_deriv = Table { inputs: idxm.iter().map(|&i| gate[i]).collect(), outputs: idxm.iter().map(|&i| silu_prime_m[i]).collect() };
    let h: Vec<B> = (0..s * dff).map(|i| silu[i] * up[i]).collect();
    let grad_out_mlp = &grad_x_final;
    let wdf = ff(&wdown_fp8);
    let mut grad_h = vec![B::from(0u64); s * dff];
    for i in 0..s { for kff in 0..dff { grad_h[i * dff + kff] = (0..dm).map(|j| grad_out_mlp[i * dm + j] * wdf[kff * dm + j]).sum(); } }
    let grad_silu: Vec<B> = (0..s * dff).map(|i| grad_h[i] * up[i]).collect();
    let grad_up: Vec<B> = (0..s * dff).map(|i| grad_h[i] * silu[i]).collect();
    let grad_gate: Vec<B> = (0..s * dff).map(|i| grad_silu[i] * silu_prime_m[i]).collect();
    let wgf = ff(&wgate_fp8); let wuf2 = ff(&wup_fp8);
    let mut gn_g = vec![B::from(0u64); s * dm]; let mut gn_u = vec![B::from(0u64); s * dm];
    for i in 0..s { for c in 0..dm {
        gn_g[i * dm + c] = (0..dff).map(|k| grad_gate[i * dff + k] * wgf[c * dff + k]).sum();
        gn_u[i * dm + c] = (0..dff).map(|k| grad_up[i * dff + k] * wuf2[c * dff + k]).sum();
    } }
    let gn_mlp: Vec<B> = (0..s * dm).map(|i| gn_g[i] + gn_u[i]).collect();
    let grad_x_mlp = drmsnorm(&gn_mlp, &x2, &x2_real, &rms2, s, dm, nm);
    let h_t = Matrix::new(transpose_evals(&h, ns, nf), nf, ns);
    let normed2_t = Matrix::new(transpose_evals(&normed2, ns, nm), nm, ns);
    let gw_down = matmul(&h_t, &m(grad_out_mlp, ns, nm)).evals;
    let gw_gate = matmul(&normed2_t, &m(&grad_gate, ns, nf)).evals;
    let gw_up = matmul(&normed2_t, &m(&grad_up, ns, nf)).evals;
    let grad_x2: Vec<B> = (0..s * dm).map(|i| grad_x_final[i] + grad_x_mlp[i]).collect();

    // ===== Attn block (input a = x0), grad_out = dL/dx2 =====
    let (_a_bf, a, a_real, rms_a) = mk_bf16(s * dm, &mut rng);
    let (master_q, wq_fp8) = mk_w(dm * d, &mut rng);
    let (master_k, wk_fp8) = mk_w(dm * d, &mut rng);
    let (master_v, wv_fp8) = mk_w(dm * d, &mut rng);
    let (master_o, wo_fp8) = mk_w(d * dm, &mut rng);
    let (normed, _) = rmsnorm(&a, &a_real, &rms_a, s, dm, nm);
    let normed_mat = m(&normed, ns, nm);
    let proj = |wf: &[B]| matmul(&normed_mat, &m(wf, nm, nd)).evals;
    let q = proj(&ff(&wq_fp8)); let k = proj(&ff(&wk_fp8)); let vv = proj(&ff(&wv_fp8));
    let p: Vec<B> = (0..s * s).map(|_| sig(&mut rng)).collect();
    let mut av = vec![B::from(0u64); s * d];
    for i in 0..s { for c in 0..d { av[i * d + c] = (0..s).map(|j| p[i * s + j] * vv[j * d + c]).sum(); } }
    let wof = ff(&wo_fp8);
    let mut grad_av = vec![B::from(0u64); s * d];
    for i in 0..s { for c in 0..d { grad_av[i * d + c] = (0..dm).map(|j| grad_x2[i * dm + j] * wof[c * dm + j]).sum(); } }
    let mut grad_p = vec![B::from(0u64); s * s];
    for i in 0..s { for j in 0..s { grad_p[i * s + j] = (0..d).map(|c| grad_av[i * d + c] * vv[j * d + c]).sum(); } }
    let mut grad_v = vec![B::from(0u64); s * d];
    for j in 0..s { for c in 0..d { grad_v[j * d + c] = (0..s).map(|i| p[i * s + j] * grad_av[i * d + c]).sum(); } }
    let mut grad_scores = vec![B::from(0u64); s * s];
    for i in 0..s { let dot: B = (0..s).map(|j| p[i * s + j] * grad_p[i * s + j]).sum(); for j in 0..s { grad_scores[i * s + j] = p[i * s + j] * grad_p[i * s + j] - p[i * s + j] * dot; } }
    let mut grad_q = vec![B::from(0u64); s * d];
    for i in 0..s { for c in 0..d { grad_q[i * d + c] = (0..s).map(|j| grad_scores[i * s + j] * k[j * d + c]).sum(); } }
    let mut grad_k = vec![B::from(0u64); s * d];
    for j in 0..s { for c in 0..d { grad_k[j * d + c] = (0..s).map(|i| grad_scores[i * s + j] * q[i * d + c]).sum(); } }
    let bwd_in = |grad: &[B], wf: &[B]| -> Vec<B> { let mut o = vec![B::from(0u64); s * dm]; for i in 0..s { for c in 0..dm { o[i * dm + c] = (0..d).map(|j| grad[i * d + j] * wf[c * d + j]).sum(); } } o };
    let gnq = bwd_in(&grad_q, &ff(&wq_fp8)); let gnk = bwd_in(&grad_k, &ff(&wk_fp8)); let gnv = bwd_in(&grad_v, &ff(&wv_fp8));
    let gn_attn: Vec<B> = (0..s * dm).map(|i| gnq[i] + gnk[i] + gnv[i]).collect();
    let grad_x_attn = drmsnorm(&gn_attn, &a, &a_real, &rms_a, s, dm, nm);
    let av_t = Matrix::new(transpose_evals(&av, ns, nd), nd, ns);
    let normed_t = Matrix::new(transpose_evals(&normed, ns, nm), nm, ns);
    let gw_o = matmul(&av_t, &m(&grad_x2, ns, nm)).evals;
    let gw_q = matmul(&normed_t, &m(&grad_q, ns, nd)).evals;
    let gw_k = matmul(&normed_t, &m(&grad_k, ns, nd)).evals;
    let gw_v = matmul(&normed_t, &m(&grad_v, ns, nd)).evals;

    // ===== grad_x0 = dL/dx2 + grad_x_attn (the embed scatter's input) =====
    let grad_x0: Vec<B> = (0..s * dm).map(|i| grad_x2[i] + grad_x_attn[i]).collect();
    let grad_x0_mat = m(&grad_x0, ns, nm);

    // ===== EMBEDDING scatter: E (Vocab×dm) master, onehot input, grad_E, E' =====
    let real_e: Vec<f64> = (0..voc * dm).map(|_| (f64::rand(&mut rng) - 0.5) * 2.0).collect();
    let emb_master: Vec<B> = real_e.iter().map(|&x| { let sign = x < 0.0; let mag = (x.abs() * 2f64.powi(mf as i32)).round() as u64; fixed_point_to_field(sign, mag, mf) }).collect();
    // ROUND 11: the embedding scatter's tokens ARE the head's CE tokens; a
    // whole-model verify now refuses a step where they differ. This line
    // used to draw an INDEPENDENT vector and verified regardless.
    let target_e: Vec<usize> = target.clone();
    let onehot_e: Vec<B> = (0..s * voc).map(|i| if i % voc == target_e[i / voc] { B::from(1u64) } else { B::from(0u64) }).collect();
    let onehot_e_t = Matrix::new(transpose_evals(&onehot_e, ns, nvoc), nvoc, ns); // Vocab×S
    let grad_emb = matmul(&onehot_e_t, &grad_x0_mat); // Vocab×dm
    let emb_prime: Vec<B> = (0..voc * dm).map(|i| emb_master[i] - lr * grad_emb.evals[i]).collect();
    let (ep, ec) = commit(&pcs, &m(&emb_master, nvoc, nm));
    let embed_wit = ModelEmbedScatterWitness {
        n_s_vars: ns, n_model_vars: nm, n_vocab_vars: nvoc, lr, onehot_t: &onehot_e_t, grad_x0: &grad_x0_mat, grad_emb: &grad_emb.evals,
    };

    // W' claims + commits.
    let wprime = |wm: &[B], gw: &[B]| -> Vec<B> { (0..wm.len()).map(|i| wm[i] - lr * gw[i]).collect() };
    let rp = |n: usize, rng: &mut dyn ark_std::rand::RngCore| -> Vec<E> { (0..n).map(|_| crate::test_ext::ext_draw(|| B::rand(rng))).collect() };
    let mkc = |we: Vec<B>, nvv: usize, rng: &mut dyn ark_std::rand::RngCore| -> EvalClaim<E> { let pt = rp(nvv, rng); EvalClaim { value: eval_base_at_ext(&we, &pt), point: pt } };
    let wq_p = mkc(wprime(&master_q, &gw_q), nm + nd, &mut rng);
    let wk_p = mkc(wprime(&master_k, &gw_k), nm + nd, &mut rng);
    let wv_p = mkc(wprime(&master_v, &gw_v), nm + nd, &mut rng);
    let wo_p = mkc(wprime(&master_o, &gw_o), nd + nm, &mut rng);
    let wgate_p = mkc(wprime(&master_gate, &gw_gate), nm + nf, &mut rng);
    let wup_p = mkc(wprime(&master_up, &gw_up), nm + nf, &mut rng);
    let wdown_p = mkc(wprime(&master_down, &gw_down), nf + nm, &mut rng);
    let wunemb_p = mkc(wunemb_prime.clone(), nm + nv, &mut rng);
    let emb_p = mkc(emb_prime.clone(), nvoc + nm, &mut rng);
    let (ap, ac) = commit(&pcs, &m(&a, ns, nm));
    let (mqp, mqc) = commit(&pcs, &m(&master_q, nm, nd));
    let (mdp, mdc) = commit(&pcs, &m(&master_down, nf, nm));

    // transposes for the units.
    let wq_t = Matrix::new(transpose_evals(&ff(&wq_fp8), nm, nd), nd, nm);
    let wk_t = Matrix::new(transpose_evals(&ff(&wk_fp8), nm, nd), nd, nm);
    let wv_t = Matrix::new(transpose_evals(&ff(&wv_fp8), nm, nd), nd, nm);
    let wo_t = Matrix::new(transpose_evals(&wof, nd, nm), nm, nd);
    let wgate_t = Matrix::new(transpose_evals(&ff(&wgate_fp8), nm, nf), nf, nm);
    let wup_t = Matrix::new(transpose_evals(&ff(&wup_fp8), nm, nf), nf, nm);
    let wdown_t = Matrix::new(transpose_evals(&wdf, nf, nm), nm, nf);
    let v_t = Matrix::new(transpose_evals(&vv, ns, nd), nd, ns);
    let p_t = Matrix::new(transpose_evals(&p, ns, ns), ns, ns);
    let gs_t = Matrix::new(transpose_evals(&grad_scores, ns, ns), ns, ns);

    let attn_wit = AttnBwdSgdWitness {
        n_s_vars: ns, n_model_vars: nm, n_dim_vars: nd, rms: rms_a, lr, x: &a, x_real: &a_real, normed: &normed_mat, normed_t: &normed_t,
        q: &m(&q, ns, nd), k: &m(&k, ns, nd), v: &m(&vv, ns, nd), v_t: &v_t, p: &m(&p, ns, ns), p_t: &p_t, av: &m(&av, ns, nd), av_t: &av_t,
        grad_out: &m(&grad_x2, ns, nm), grad_av: &m(&grad_av, ns, nd), grad_p: &grad_p, grad_scores: &m(&grad_scores, ns, ns),
        grad_scores_t: &gs_t, grad_q: &m(&grad_q, ns, nd), grad_k: &m(&grad_k, ns, nd), grad_v: &m(&grad_v, ns, nd),
        grad_normed: &gn_attn, grad_normed_q: &gnq, grad_normed_k: &gnk, grad_w_q: &gw_q, grad_w_k: &gw_k, grad_w_v: &gw_v, grad_w_o: &gw_o,
    };
    let attn_w = AttnBwdSgdWeights {
        wq_fp8_mat: &m(&ff(&wq_fp8), nm, nd), wq_t_mat: &wq_t, wq_fp8: &wq_fp8, master_q: &master_q,
        wk_fp8_mat: &m(&ff(&wk_fp8), nm, nd), wk_t_mat: &wk_t, wk_fp8: &wk_fp8, master_k: &master_k,
        wv_fp8_mat: &m(&ff(&wv_fp8), nm, nd), wv_t_mat: &wv_t, wv_fp8: &wv_fp8, master_v: &master_v,
        wo_fp8: &wo_fp8, master_o: &master_o, wo_t_mat: &wo_t, master_frac: mf,
    };
    let mlp_wit = MlpBwdSgdWitness {
        n_s_vars: ns, n_model_vars: nm, n_ff_vars: nf, rms: rms2, lr, x: &x2, x_real: &x2_real, normed: &normed2_mat, normed_t: &normed2_t,
        gate_field: &gate, silu: &m(&silu, ns, nf), silu_prime: &m(&silu_prime_m, ns, nf), up: &m(&up, ns, nf), h: &m(&h, ns, nf), h_t: &h_t,
        grad_out: &m(grad_out_mlp, ns, nm), grad_h: &m(&grad_h, ns, nf), grad_silu: &m(&grad_silu, ns, nf), grad_up: &m(&grad_up, ns, nf),
        grad_gate: &m(&grad_gate, ns, nf), grad_normed: &gn_mlp, grad_normed_g: &gn_g, grad_w_gate: &gw_gate, grad_w_up: &gw_up, grad_w_down: &gw_down,
        silu_table: &silu_table, table_deriv: &table_deriv,
    };
    let mlp_w = MlpBwdSgdWeights {
        wgate_fp8_mat: &m(&ff(&wgate_fp8), nm, nf), wgate_t_mat: &wgate_t, wgate_fp8: &wgate_fp8, master_gate: &master_gate,
        wup_fp8_mat: &m(&ff(&wup_fp8), nm, nf), wup_t_mat: &wup_t, wup_fp8: &wup_fp8, master_up: &master_up,
        wdown_fp8: &wdown_fp8, master_down: &master_down, wdown_t_mat: &wdown_t, master_frac: mf,
    };
    let layer_wit = SgdLayerWitness { n_s_vars: ns, n_model_vars: nm, attn: &attn_wit, mlp: &mlp_wit, grad_x_attn: &grad_x_attn, grad_x2: &grad_x2, grad_x_mlp: &grad_x_mlp, grad_x3: &grad_x_final };
    let layer_ws = SgdLayerWeights { attn: &attn_w, mlp: &mlp_w };
    let layer_prime = SgdLayerPrime { wq: &wq_p, wk: &wk_p, wv: &wv_p, wo: &wo_p, wgate: &wgate_p, wup: &wup_p, wdown: &wdown_p };

    let mut pt = Transcript::new(b"model-full-sgd");
    // Route through the Tier-1 STREAMING prover (peak-bounded): the sink
    // observes each layer proof exactly once, in order, and we reassemble the
    // identical proof so every downstream check exercises the streamed output.
    let mut streamed_layers = Vec::new();
    let mut seen = 0usize;
    // Hoist the single-element arrays so the same witnesses can be reproved
    // (batched-reveal equivalence gate below) without moving them.
    let lw = [layer_wit];
    let lws = [layer_ws];
    let lp = [layer_prime];
    let (claims, s_embed, s_head) = prove_model_full_sgd_ext_streaming(
        &pcs, &embed_wit, &emb_p, &lw, &lws, &lp, &head_wit, &wunemb_p, &mut pt,
        &mut |i, lp| {
            assert_eq!(i, seen, "layers emitted in order");
            seen += 1;
            streamed_layers.push(lp);
        },
    );
    assert_eq!(seen, streamed_layers.len(), "sink saw every layer exactly once");
    let proof = ModelFullSgdProofExt { embed: s_embed, layers: streamed_layers, head: s_head };
    assert_eq!(claims.emb_master.value, eval_base_at_ext(&emb_master, &claims.emb_master.point), "E master");
    assert_eq!(claims.layers[0].a.value, eval_base_at_ext(&a, &claims.layers[0].a.point), "x0 = layer a");
    assert_eq!(claims.x_final.value, eval_base_at_ext(&x_final, &claims.x_final.point), "x_final");
    for c in claims.wunemb_master.iter() {
        assert_eq!(c.value, eval_base_at_ext(&master_unemb, &c.point), "W_unemb master (every fused point)");
    }
    assert_eq!(claims.layers[0].attn_masters[0].value, eval_base_at_ext(&master_q, &claims.layers[0].attn_masters[0].point), "master_q");
    assert_eq!(claims.layers[0].mlp_masters[2].value, eval_base_at_ext(&master_down, &claims.layers[0].mlp_masters[2].point), "master_down");

    let embed_vp = ModelEmbedScatterVerify { n_s_vars: ns, n_model_vars: nm, n_vocab_vars: nvoc, lr, token_ids: &target_e };
    let attn_vp = AttnBwdSgdVerify { rms: rms_a, lr, master_frac: mf, n_s_vars: ns, n_model_vars: nm, n_dim_vars: nd };
    let mlp_vp = MlpBwdSgdVerify { silu_table: &silu_table, table_deriv: &table_deriv, gate_frac: mlp_gate_frac, act_out_frac: out_frac, rms: rms2, lr, master_frac: mf, n_s_vars: ns, n_model_vars: nm, n_ff_vars: nf };
    let layer_vp = SgdLayerVerify { n_s_vars: ns, n_model_vars: nm, attn: attn_vp, mlp: mlp_vp };
    let head_vp = ModelHeadBwdSgdVerify { rms: rms_f, lr, s_w, master_frac: mf, token_ids: &target, sum_exp_int: &sum_exp_int, sum_exp_field: &sum_exp_field, softmax_frac, tables: &tables, n_s_vars: ns, n_model_vars: nm, n_vocab_vars: nv };
    let lvp = [layer_vp]; // hoisted so the batched proof can re-verify (below)
    let mut vt = Transcript::new(b"model-full-sgd");
    let out = verify_model_full_sgd_ext(&pcs, &embed_vp, &emb_p, &lvp, &lp, &head_vp, &wunemb_p, &mut vt, &proof).expect("honest full SGD verifies");
    assert_eq!(out.x_final.value, claims.x_final.value);
    assert_eq!(out.emb_master.value, claims.emb_master.value);
    for (a, b) in out.wunemb_master.iter().zip(claims.wunemb_master.iter()) {
        assert_eq!(a.value, b.value);
    }

    // open E master + x0 (layer a) + x_final + W_unemb master (every fused
    // point, #19) + master_q + master_down.
    let mut to_open = vec![
        (&ep, &ec, &out.emb_master), (&ap, &ac, &out.layers[0].a), (&xfp, &xfc, &out.x_final),
        (&mqp, &mqc, &out.layers[0].attn_masters[0]), (&mdp, &mdc, &out.layers[0].mlp_masters[2]),
    ];
    to_open.extend(out.wunemb_master.iter().map(|c| (&mup, &muc, c)));
    for (pr, c, claim) in to_open {
        let arity = claim.point.len();
        let mut ot = Transcript::new(b"a"); let (val, op) = pcs.open_ext(pr, &claim.point, &mut ot); assert_eq!(val, claim.value);
        let mut avt = Transcript::new(b"a"); assert!(pcs.verify_ext(c, &claim.point, claim.value, &op, arity, &mut avt), "anchor opens");
    }

    // Tampered E' must break: the revealed grad is fixed, so the E master anchor breaks.
    let bad = EvalClaim { point: emb_p.point.clone(), value: emb_p.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"model-full-sgd");
    let broke = match verify_model_full_sgd_ext(&pcs, &embed_vp, &bad, &[SgdLayerVerify { n_s_vars: ns, n_model_vars: nm, attn: AttnBwdSgdVerify { rms: rms_a, lr, master_frac: mf, n_s_vars: ns, n_model_vars: nm, n_dim_vars: nd }, mlp: MlpBwdSgdVerify { silu_table: &silu_table, table_deriv: &table_deriv, gate_frac: mlp_gate_frac, act_out_frac: out_frac, rms: rms2, lr, master_frac: mf, n_s_vars: ns, n_model_vars: nm, n_ff_vars: nf } }], &[SgdLayerPrime { wq: &wq_p, wk: &wk_p, wv: &wv_p, wo: &wo_p, wgate: &wgate_p, wup: &wup_p, wdown: &wdown_p }], &head_vp, &wunemb_p, &mut vt2, &proof) {
        None => true,
        Some(c) => c.emb_master.value != eval_base_at_ext(&emb_master, &c.emb_master.point),
    };
    assert!(broke, "tampered E' must break the full-model SGD step");

    // ================= Task #6: batched-reveal equivalence gate =================
    // Prove the WHOLE-MODEL SGD step three ways and pin them byte-identical
    // (via the squeezed post-prove challenge, which hashes the entire
    // transcript) + verifying:
    //   (1) plain inline prove             — the reference,
    //   (2) recording prove                — must not perturb the transcript,
    //   (3) batched-reveal prove           — one precomputed digest batch,
    //                                        harvested in prove-order from (2).
    // This validates the batch mechanism against the REAL prover without
    // hand-tracing the dozens of interleaved cast sites.
    use crate::resident;

    // (1) plain reference.
    let mut t_plain = Transcript::new(b"model-full-sgd");
    let (_pc, _pp) = prove_model_full_sgd_ext(&pcs, &embed_wit, &emb_p, &lw, &lws, &lp, &head_wit, &wunemb_p, &mut t_plain);
    let c_plain: B = t_plain.challenge_field_element();

    // (2) recording prove — captures each cast's reveal in prove-order.
    resident::spine::reveal::start_recording();
    let mut t_rec = Transcript::new(b"model-full-sgd");
    let (_rc, _rp) = prove_model_full_sgd_ext(&pcs, &embed_wit, &emb_p, &lw, &lws, &lp, &head_wit, &wunemb_p, &mut t_rec);
    let recorded = resident::spine::reveal::stop_recording().expect("recording was active");
    let c_rec: B = t_rec.challenge_field_element();
    assert!(!recorded.is_empty(), "harvest captured at least one cast reveal");
    assert_eq!(c_plain, c_rec, "recording pass must not perturb the transcript");

    // (3) batched prove — install one precomputed batch, re-prove.
    assert!(!resident::spine::reveal::batch_installed(), "no batch should leak in");
    resident::spine::reveal::install_batch(resident::spine::reveal::batch_from_recorded(&recorded));
    let mut t_batch = Transcript::new(b"model-full-sgd");
    let (_bc, batch_proof) = prove_model_full_sgd_ext(&pcs, &embed_wit, &emb_p, &lw, &lws, &lp, &head_wit, &wunemb_p, &mut t_batch);
    let batch = resident::spine::reveal::take_batch().expect("batch still installed");
    assert!(batch.is_exhausted(), "every harvested cast popped exactly once");
    let c_batch: B = t_batch.challenge_field_element();
    assert_eq!(c_plain, c_batch, "batched-reveal prove must be byte-identical to inline prove");

    // The batched proof must still verify against the ordinary (inline) verifier.
    let mut t_bv = Transcript::new(b"model-full-sgd");
    verify_model_full_sgd_ext(&pcs, &embed_vp, &emb_p, &lvp, &lp, &head_vp, &wunemb_p, &mut t_bv, &batch_proof)
        .expect("batched-reveal proof must verify with the ordinary verifier");
}

#[test]
fn model_full_sgd_single_row_verifies_and_rejects() { run_full_sgd(1); }
#[test]
fn model_full_sgd_multi_row_verifies_and_rejects() { run_full_sgd(2); }

/// The FAITHFUL + GQA whole-model SGD step (#12): embed scatter → one faithful+GQA
/// layer (attn #11 + MLP #10 units) → head-backward-SGD, driven by E' + every
/// per-head/group W' + W_unemb'. Every weight opens as an anchor against its true
/// MLE and opens under the PCS; a tampered E' is rejected. The head + embed are
/// the (precision-agnostic) model boundary and are reused from the clean spine.
fn run_faithful_gqa_full_sgd(n_s_vars: usize, n_q_heads: usize, n_kv_heads: usize) {
    use crate::fp8::Fp8;
    use crate::lookup::Table;
    use crate::matmul::matmul;
    use crate::mixed::RESCALE_TARGET;
    use crate::rope::RopeConfig;
    use crate::stark::attn::faithful_ext as attnf;
    use crate::stark::mlp::faithful_ext as mlpf;
    use crate::stark::train::ext::silu_prime_ref;
    use crate::transpose::transpose_evals;
    use crate::wide::fixed_point_to_field;
    use ark_ff::{BigInteger, PrimeField};
    crate::ozaki_int8::reset_stats(); // A2: clean per-run slice-count capture (ZKML_OZAKI_STATS)
    let (ns, nm, nd, nf, nv, nvoc) = (n_s_vars, 2usize, 2usize, 3usize, 3usize, 3usize); // dm=4,dh=4,dff=8,V=8,Vocab=8
    let (nq, nkv) = (n_q_heads, n_kv_heads);
    let group = nq / nkv;
    let (s, dm, dh, dff, v, voc) = (1usize << ns, 1usize << nm, 1usize << nd, 1usize << nf, 1usize << nv, 1usize << nvoc);
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();
    let lr = pow2::<B>(-12);
    let mf = 20u32;
    let softmax_frac = 20u32;
    let ff = |x: &[Fp8]| -> Vec<B> { x.iter().map(|q| q.to_field::<B>()).collect() };
    let m = |e: &[B], nr: usize, nc: usize| Matrix::new(e.to_vec(), nr, nc);
    let mk_bf16 = |n: usize, rng: &mut dyn ark_std::rand::RngCore| -> (Vec<Bf16>, Vec<B>, Vec<f64>, RmsNormParams) {
        let bf: Vec<Bf16> = (0..n).map(|_| Bf16::quantize((f64::rand(rng) - 0.5) * 2.0)).collect();
        let f: Vec<B> = bf.iter().map(|q| q.to_field::<B>()).collect();
        let r: Vec<f64> = bf.iter().map(|q| q.dequantize()).collect();
        let rms = RmsNormParams { n_col: nm, in_frac: bf16_inf(&bf), r_frac: 16, eps_magnitude: 1, accuracy_bits: 8 };
        (bf, f, r, rms)
    };
    let rp = |n: usize, rng: &mut dyn ark_std::rand::RngCore| -> Vec<E> { (0..n).map(|_| crate::test_ext::ext_draw(|| B::rand(rng))).collect() };
    let mkc = |we: Vec<B>, nvv: usize, rng: &mut dyn ark_std::rand::RngCore| -> EvalClaim<E> { let pt = rp(nvv, rng); EvalClaim { value: eval_base_at_ext(&we, &pt), point: pt } };
    let wprime = |w: &[B], gw: &[B]| -> Vec<B> { (0..w.len()).map(|i| w[i] - lr * gw[i]).collect() };

    // ===== HEAD (head-backward-SGD): x_final → nf → logits (VIRTUAL W_unemb) → CE =====
    let (_xf_bf, x_final, x_final_real, rms_f) = mk_bf16(s * dm, &mut rng);
    let (nf_wide, _) = rmsnorm(&x_final, &x_final_real, &rms_f, s, dm, nm);
    let nf_mat = m(&nf_wide, ns, nm);
    let nf_t_mat = Matrix::new(transpose_evals(&nf_wide, ns, nm), nm, ns);
    let real_u: Vec<f64> = (0..dm * v).map(|_| (f64::rand(&mut rng) - 0.5) * 0.4).collect();
    let mxw = real_u.iter().fold(0.0f64, |a, x| a.max(x.abs()));
    let s_unemb = (256.0 / mxw).log2().floor() as i32;
    let mut master_unemb = vec![B::from(0u64); dm * v];
    let mut w_unemb_fp8: Vec<Fp8> = Vec::with_capacity(dm * v);
    for i in 0..dm * v {
        let scaled = real_u[i] * 2f64.powi(s_unemb);
        let sign = scaled < 0.0;
        let mag = (scaled.abs() * 2f64.powi(mf as i32)).round() as u64;
        master_unemb[i] = fixed_point_to_field(sign, mag, mf);
        let val = if sign { -(mag as f64) } else { mag as f64 } * 2f64.powi(-(mf as i32));
        w_unemb_fp8.push(Fp8::quantize(val));
    }
    let w_unemb: Vec<B> = ff(&w_unemb_fp8);
    let w_unemb_mat = m(&w_unemb, nm, nv);
    let w_unemb_t_mat = Matrix::new(transpose_evals(&w_unemb, nm, nv), nv, nm);
    let logits_prod = matmul(&nf_mat, &w_unemb_mat);
    let s_w = s_unemb; // undo the fp8 per-tensor scale → real logit (see `run`)
    let inv_sw = pow2::<B>(-s_w);
    let logits_real: Vec<B> = logits_prod.evals.iter().map(|&z| z * inv_sw).collect();
    let (_exp_cfg, tables, exp_int, sum_exp_int) = lm_head_wide_exp(&logits_real, s, v);
    let sum_exp_field: Vec<B> = sum_exp_int.iter().map(|&x| B::from(x as u64)).collect();
    let target: Vec<usize> = (0..s).map(|_| (u16::rand(&mut rng) as usize) % v).collect();
    let two_f = 1i128 << softmax_frac; let inv = pow2::<B>(-(softmax_frac as i32));
    let mut grad_logits = vec![B::from(0u64); s * v];
    for i in 0..s { let dd = sum_exp_int[i] as i128; for j in 0..v {
        let q = crate::stark::requant_ext::round_div_i128(exp_int[i * v + j] * two_f, dd);
        let oh = if j == target[i] { B::from(1u64) } else { B::from(0u64) };
        grad_logits[i * v + j] = B::from(q as u64) * inv - oh;
    } }
    let onehot: Vec<B> = (0..s * v).map(|i| if i % v == target[i / v] { B::from(1u64) } else { B::from(0u64) }).collect();
    let grad_logits_prod: Vec<B> = grad_logits.iter().map(|&g| g * inv_sw).collect();
    let glp_mat = m(&grad_logits_prod, ns, nv);
    let mut grad_nf = vec![B::from(0u64); s * dm];
    for i in 0..s { for c in 0..dm { grad_nf[i * dm + c] = (0..v).map(|j| grad_logits_prod[i * v + j] * w_unemb[c * v + j]).sum(); } }
    let grad_x_final = drmsnorm(&grad_nf, &x_final, &x_final_real, &rms_f, s, dm, nm);
    let grad_w_unemb = matmul(&nf_t_mat, &glp_mat); // dm×V
    let wunemb_prime: Vec<B> = (0..dm * v).map(|i| master_unemb[i] - lr * grad_w_unemb.evals[i]).collect();
    let head_wit = ModelHeadBwdSgdWitness {
        n_s_vars: ns, n_model_vars: nm, n_vocab_vars: nv, rms: rms_f, lr, x_final: &x_final, x_final_real: &x_final_real,
        nf: &nf_mat, nf_t: &nf_t_mat, grad_nf: &grad_nf, grad_logits_prod: &glp_mat, wunemb_fp8_mat: &w_unemb_mat,
        wunemb_t_mat: &w_unemb_t_mat, wunemb_fp8: &w_unemb_fp8, master_unemb: &master_unemb, s_w, master_frac: mf,
        logits_real: &logits_real, exp_int: &exp_int, sum_exp_int: &sum_exp_int, sum_exp_field: &sum_exp_field,
        token_ids: &target, softmax_frac, tables: &tables, grad_w_unemb: &grad_w_unemb.evals,
    };
    let (xfp, xfc) = commit(&pcs, &m(&x_final, ns, nm));
    let (mup, muc) = commit(&pcs, &m(&master_unemb, nm, nv));

    // ===== MLP faithful block (grad_out = grad_x_final = layer grad_x3) =====
    let mk_wf = |rows: usize, cols: usize, rng: &mut dyn ark_std::rand::RngCore| -> (i32, Vec<B>, Vec<Fp8>) {
        let real: Vec<f64> = (0..rows * cols).map(|_| (f64::rand(rng) - 0.5) * 0.2).collect();
        let mx = real.iter().fold(0.0f64, |a, val| a.max(val.abs()));
        let sc = if mx == 0.0 { 0 } else { (RESCALE_TARGET / mx).log2().floor() as i32 };
        let (mut master, mut fp8) = (Vec::with_capacity(rows * cols), Vec::with_capacity(rows * cols));
        for &r in &real {
            let scaled = r * 2f64.powi(sc); let sign = scaled < 0.0;
            let mag = (scaled.abs() * 2f64.powi(mf as i32)).round() as u64;
            master.push(fixed_point_to_field(sign, mag, mf));
            let val = if sign { -(mag as f64) } else { mag as f64 } * 2f64.powi(-(mf as i32));
            fp8.push(Fp8::quantize(val));
        }
        (sc, master, fp8)
    };
    let (s_gate, master_gate, wgate_fp8) = mk_wf(dm, dff, &mut rng);
    let (s_up, master_up, wup_fp8) = mk_wf(dm, dff, &mut rng);
    let (s_down, master_down, wdown_fp8) = mk_wf(dff, dm, &mut rng);
    let x2_bf16: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
    let w_fp8_mlp = mlpf::MlpFp8Weights { gate: &wgate_fp8, s_gate, up: &wup_fp8, s_up, down: &wdown_fp8, s_down };
    let mwit = mlpf::forward(&x2_bf16, &w_fp8_mlp, ns, nm, nf);
    let sp_bf16: Vec<Bf16> = mwit.g_bf16.iter().map(|g| Bf16::quantize(silu_prime_ref(g.dequantize()))).collect();
    let silu_prime = Matrix::new(sp_bf16.iter().map(|q| q.to_field::<B>()).collect(), ns, nf);
    let mut idx: Vec<usize> = (0..s * dff).collect();
    idx.sort_by(|&a, &b| mwit.g_field[a].into_bigint().cmp(&mwit.g_field[b].into_bigint()));
    idx.dedup_by(|&mut a, &mut b| mwit.g_field[a] == mwit.g_field[b]);
    let table_deriv = Table { inputs: idx.iter().map(|&i| mwit.g_field[i]).collect(), outputs: idx.iter().map(|&i| sp_bf16[i].to_field()).collect() };
    let inv_p = |sc: i32| pow2::<B>(-sc);
    let wdown_t = transpose_evals(&ff(&wdown_fp8), nf, nm);
    let (silu_f, up_f) = (&mwit.silu_mat.evals, &mwit.up_mat.evals);
    let mut grad_prod = vec![B::from(0u64); s * dff];
    for i in 0..s { for fi in 0..dff { grad_prod[i * dff + fi] = (0..dm).map(|c| grad_x_final[i * dm + c] * wdown_t[c * dff + fi]).sum::<B>() * inv_p(s_down); } }
    let grad_silu: Vec<B> = (0..s * dff).map(|i| grad_prod[i] * up_f[i]).collect();
    let grad_up: Vec<B> = (0..s * dff).map(|i| grad_prod[i] * silu_f[i]).collect();
    let grad_gate: Vec<B> = (0..s * dff).map(|i| grad_silu[i] * silu_prime.evals[i]).collect();
    let wgate_t = transpose_evals(&ff(&wgate_fp8), nm, nf);
    let wup_t = transpose_evals(&ff(&wup_fp8), nm, nf);
    let (mut grad_n2_g, mut grad_n2_u) = (vec![B::from(0u64); s * dm], vec![B::from(0u64); s * dm]);
    for i in 0..s { for c in 0..dm {
        grad_n2_g[i * dm + c] = (0..dff).map(|fi| grad_gate[i * dff + fi] * wgate_t[fi * dm + c]).sum::<B>() * inv_p(s_gate);
        grad_n2_u[i * dm + c] = (0..dff).map(|fi| grad_up[i * dff + fi] * wup_t[fi * dm + c]).sum::<B>() * inv_p(s_up);
    } }
    let grad_n2: Vec<B> = (0..s * dm).map(|i| grad_n2_g[i] + grad_n2_u[i]).collect();
    let grad_x_mlp = drmsnorm(&grad_n2, &mwit.x2_evals, &mwit.x2_real, &mwit.rms2, s, dm, nm);
    let grad_x2: Vec<B> = (0..s * dm).map(|i| grad_x_final[i] + grad_x_mlp[i]).collect();
    let n2_op_t = Matrix::new(transpose_evals(&ff(&mwit.n2_op_fp8), ns, nm), nm, ns);
    let prod_op_t = Matrix::new(transpose_evals(&ff(&mwit.prod_op_fp8), ns, nf), nf, ns);
    let wgm = |a_t: &[B], a_rows: usize, grad: &[B], g_cols: usize| -> Vec<B> {
        let mut o = vec![B::from(0u64); a_rows * g_cols];
        for r in 0..a_rows { for c in 0..g_cols { o[r * g_cols + c] = (0..s).map(|i| a_t[r * s + i] * grad[i * g_cols + c]).sum(); } }
        o
    };
    // T12: the fixture must reproduce the SHIPPED convention — all three legs
    // pay their fp8 operand's own `2^-s_a` (`MlpFaithfulBwd::new`).
    let (inv_n2, inv_prod) = (pow2::<B>(-mwit.s_a_n2), pow2::<B>(-mwit.s_a_prod));
    let sc = |v: Vec<B>, c: B| -> Vec<B> { v.into_iter().map(|e| e * c).collect() };
    let grad_w_gate = sc(wgm(&n2_op_t.evals, dm, &grad_gate, dff), inv_n2);
    let grad_w_up = sc(wgm(&n2_op_t.evals, dm, &grad_up, dff), inv_n2);
    let grad_w_down = sc(wgm(&prod_op_t.evals, dff, &grad_x_final, dm), inv_prod);
    let (wgate_fp8_mat, wup_fp8_mat) = (m(&ff(&wgate_fp8), nm, nf), m(&ff(&wup_fp8), nm, nf));
    let (wgate_t_mat, wup_t_mat, wdown_t_mat) = (m(&wgate_t, nf, nm), m(&wup_t, nf, nm), m(&wdown_t, nm, nf));
    let mlp_wit = MlpFaithfulBwdSgdWitness {
        n_s_vars: ns, n_model_vars: nm, n_ff_vars: nf, rms2: mwit.rms2, lr, s_a_n2: mwit.s_a_n2, s_a_prod: mwit.s_a_prod,
        frac_wide: mwit.frac_wide, prod_frac: mwit.prod_frac, x2: &mwit.x2_evals, x2_real: &mwit.x2_real,
        n2_wide: &mwit.n2_wide, n2_bf16: &mwit.n2_bf16, n2_op_fp8: &mwit.n2_op_fp8, n2_op_mat: &mwit.n2_op_mat,
        n2_op_t: &n2_op_t, gate_wide: &mwit.gate_wide, g_bf16: &mwit.g_bf16, gate_field: &mwit.g_field,
        up_wide: &mwit.up_wide, u_bf16: &mwit.u_bf16, silu: &mwit.silu_mat, up_mat: &mwit.up_mat, silu_prime: &silu_prime,
        silu_table: &mwit.table, table_deriv: &table_deriv, prod: &mwit.prod, p_bf16: &mwit.p_bf16,
        prod_op_fp8: &mwit.prod_op_fp8, prod_op_t: &prod_op_t, grad_n2: &grad_n2, grad_n2_g: &grad_n2_g,
        grad_gate: &m(&grad_gate, ns, nf), grad_up: &m(&grad_up, ns, nf), grad_silu: &m(&grad_silu, ns, nf),
        grad_prod: &m(&grad_prod, ns, nf), grad_out: &m(&grad_x_final, ns, nm), grad_w_gate: &grad_w_gate,
        grad_w_up: &grad_w_up, grad_w_down: &grad_w_down,
    };
    let mlp_w = MlpFaithfulBwdSgdWeights {
        wgate_fp8_mat: &wgate_fp8_mat, wgate_t_mat: &wgate_t_mat, wgate_fp8: &wgate_fp8, master_gate: &master_gate,
        s_gate, wup_fp8_mat: &wup_fp8_mat, wup_t_mat: &wup_t_mat, wup_fp8: &wup_fp8, master_up: &master_up, s_up,
        wdown_fp8: &wdown_fp8, master_down: &master_down, wdown_t_mat: &wdown_t_mat, s_down, master_frac: mf,
    };

    // ===== Attn faithful GQA block (grad_out = grad_x2) =====
    let mk_wa = |n_heads: usize, rows: usize, cols: usize, n_r: usize, n_c: usize, rng: &mut dyn ark_std::rand::RngCore|
     -> (i32, Vec<Vec<B>>, Vec<Vec<Fp8>>, Vec<Matrix<B>>) {
        let reals: Vec<Vec<f64>> = (0..n_heads).map(|_| (0..rows * cols).map(|_| (f64::rand(rng) - 0.5) * 0.2).collect()).collect();
        let mx = reals.iter().flatten().fold(0.0f64, |a, val| a.max(val.abs()));
        let sc = if mx == 0.0 { 0 } else { (RESCALE_TARGET / mx).log2().floor() as i32 };
        let (mut masters, mut fp8s, mut mats) = (Vec::new(), Vec::new(), Vec::new());
        for r in &reals {
            let (mut master, mut fp8) = (Vec::with_capacity(rows * cols), Vec::with_capacity(rows * cols));
            for &val in r {
                let scaled = val * 2f64.powi(sc); let sign = scaled < 0.0;
                let mag = (scaled.abs() * 2f64.powi(mf as i32)).round() as u64;
                master.push(fixed_point_to_field(sign, mag, mf));
                let dv = if sign { -(mag as f64) } else { mag as f64 } * 2f64.powi(-(mf as i32));
                fp8.push(Fp8::quantize(dv));
            }
            mats.push(Matrix::new(fp8.iter().map(|q| q.to_field::<B>()).collect(), n_r, n_c));
            masters.push(master); fp8s.push(fp8);
        }
        (sc, masters, fp8s, mats)
    };
    let (s_wq, master_q, wq_fp8, wq_mats) = mk_wa(nq, dm, dh, nm, nd, &mut rng);
    let (s_wo, master_o, wo_fp8, wo_mats) = mk_wa(nq, dh, dm, nd, nm, &mut rng);
    let (s_wk, master_k, wk_fp8, wk_mats) = mk_wa(nkv, dm, dh, nm, nd, &mut rng);
    let (s_wv, master_v, wv_fp8, wv_mats) = mk_wa(nkv, dm, dh, nm, nd, &mut rng);
    let x_attn_bf16: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
    let heads_fp8: Vec<attnf::HeadFp8> = (0..nq).map(|h| attnf::HeadFp8 { wq: &wq_fp8[h], s_wq, wo: &wo_fp8[h], s_wo }).collect();
    let kv_fp8: Vec<attnf::KvFp8> = (0..nkv).map(|g| attnf::KvFp8 { wk: &wk_fp8[g], s_wk, wv: &wv_fp8[g], s_wv }).collect();
    let w_fp8_attn = attnf::AttnFp8Weights { heads: &heads_fp8, kv: &kv_fp8 };
    let rope_cfg = RopeConfig::llama_bf16(ns, nd, 0);
    let awit = attnf::forward(&x_attn_bf16, &w_fp8_attn, &rope_cfg, ns, nm, nd, nq, nkv);
    let fuse = |mats: &[Matrix<B>], sc: i32| {
        let ev: Vec<B> = mats.iter().flat_map(|mm| mm.evals.iter().copied()).collect();
        let nhv = (usize::BITS - 1 - mats.len().leading_zeros()) as usize;
        let (p, c) = MultilinearPcs::<B>::commit(&pcs, &ev, nhv + mats[0].n_row_vars + mats[0].n_col_vars);
        (p, c, nhv, sc)
    };
    let (wqp, wqc, wq_nhv, _) = fuse(&wq_mats, s_wq);
    let (wop, woc, wo_nhv, _) = fuse(&wo_mats, s_wo);
    let (wkp, wkc, wk_nhv, _) = fuse(&wk_mats, s_wk);
    let (wvp, wvc, wv_nhv, _) = fuse(&wv_mats, s_wv);
    let weights_attn = attnf::AttnWeights {
        wq: attnf::FusedW { heads: &wq_mats, prover: &wqp, c: &wqc, s: s_wq, n_head_vars: wq_nhv },
        wo: attnf::FusedW { heads: &wo_mats, prover: &wop, c: &woc, s: s_wo, n_head_vars: wo_nhv },
        wk: attnf::FusedW { heads: &wk_mats, prover: &wkp, c: &wkc, s: s_wk, n_head_vars: wk_nhv },
        wv: attnf::FusedW { heads: &wv_mats, prover: &wvp, c: &wvc, s: s_wv, n_head_vars: wv_nhv },
    };
    let grad_x2_mat = m(&grad_x2, ns, nm);
    let bw = attnf::AttnBlockBwdGqaWitness::new(&awit, &weights_attn, &grad_x2);
    let grad_x_attn = bw.grad_x.clone();
    let grad_x0: Vec<B> = (0..s * dm).map(|i| grad_x2[i] + grad_x_attn[i]).collect();
    // attn SGD-witness support: n1_op_t, av_norm = P_h·V_g, per-leg weight grads.
    let n1_op: Vec<B> = awit.n1_op_fp8.iter().map(|q| q.to_field::<B>()).collect();
    let n1_op_t = Matrix::new(transpose_evals(&n1_op, ns, nm), nm, ns);
    let (mut av_norm, mut av_norm_t) = (Vec::new(), Vec::new());
    for h in 0..nq {
        let g = h / group;
        let vg = &awit.kv[g].v.evals;
        let mut an = vec![B::from(0u64); s * dh];
        for i in 0..s { for c in 0..dh { an[i * dh + c] = (0..s).map(|j| bw.p[h].evals[i * s + j] * vg[j * dh + c]).sum(); } }
        av_norm_t.push(Matrix::new(transpose_evals(&an, ns, nd), nd, ns));
        av_norm.push(Matrix::new(an, ns, nd));
    }
    let grad_w_o: Vec<Vec<B>> = (0..nq).map(|h| wgm(&av_norm_t[h].evals, dh, &grad_x2, dm)).collect();
    // T12: the fixture must reproduce the SHIPPED convention — the three
    // `n1_op` legs pay the operand's own `2^-s_a_n1`
    // (`AttnFaithfulGqaBwd::new`); `grad_w_o` contracts the already-real
    // `av_norm` and takes none.

    let op_inv = pow2::<B>(-awit.s_a_n1);
    let grad_w_q: Vec<Vec<B>> = (0..nq).map(|h| wgm(&n1_op_t.evals, dm, &bw.grad_q_pre[h].evals, dh).into_iter().map(|e| e * op_inv).collect()).collect();
    let grad_w_k: Vec<Vec<B>> = (0..nkv).map(|g| wgm(&n1_op_t.evals, dm, &bw.grad_k_pre[g].evals, dh).into_iter().map(|e| e * op_inv).collect()).collect();
    let grad_w_v: Vec<Vec<B>> = (0..nkv).map(|g| wgm(&n1_op_t.evals, dm, &bw.grad_v[g].evals, dh).into_iter().map(|e| e * op_inv).collect()).collect();
    let wo_t_mat: Vec<Matrix<B>> = (0..nq).map(|h| Matrix::new(transpose_evals(&wo_mats[h].evals, nd, nm), nm, nd)).collect();
    let (s_wq_v, s_wo_v, s_wk_v, s_wv_v) = (vec![s_wq; nq], vec![s_wo; nq], vec![s_wk; nkv], vec![s_wv; nkv]);
    let attn_wit = AttnFaithfulGqaMasterSgdWitness {
        wit: &awit, bw: &bw, grad_out: &grad_x2_mat, av_norm: &av_norm, av_norm_t: &av_norm_t, n1_op_t: &n1_op_t,
        grad_w_q: &grad_w_q, grad_w_o: &grad_w_o, grad_w_k: &grad_w_k, grad_w_v: &grad_w_v, lr,
    };
    let attn_w = AttnFaithfulGqaMasterWeights {
        wq_fp8_mat: &wq_mats, wq_fp8: &wq_fp8, master_q: &master_q, s_wq: &s_wq_v, wo_fp8: &wo_fp8, master_o: &master_o,
        wo_t_mat: &wo_t_mat, s_wo: &s_wo_v, wk_fp8_mat: &wk_mats, wk_fp8: &wk_fp8, master_k: &master_k, s_wk: &s_wk_v,
        wv_fp8_mat: &wv_mats, wv_fp8: &wv_fp8, master_v: &master_v, s_wv: &s_wv_v, master_frac: mf,
    };

    // ===== #13: the FaithfulLayerBwd generator reproduces this layer's inline
    // backward field-for-field. Since the inline mlp_wit/attn_wit are already
    // accepted by the whole-model prover below, exact equality proves the
    // generator (MlpFaithfulBwd::new + AttnFaithfulGqaBwd::new + residual accum)
    // produces a prover-compatible witness — the core of the real-1B generator. =====
    {
        let lb = FaithfulLayerBwd::new(&awit, &weights_attn, &mwit, &wgate_fp8, s_gate, &wup_fp8, s_up, &wdown_fp8, s_down, &grad_x_final);
        assert_eq!(lb.grad_x2, grad_x2, "gen grad_x2");
        assert_eq!(lb.grad_x, grad_x0, "gen grad_x (layer input grad = grad_x0)");
        assert_eq!(lb.mlp.grad_x, grad_x_mlp, "gen grad_x_mlp");
        assert_eq!(lb.attn.bw.grad_x, grad_x_attn, "gen grad_x_attn");
        assert_eq!(lb.mlp.grad_w_gate, grad_w_gate, "gen grad_w_gate");
        assert_eq!(lb.mlp.grad_w_up, grad_w_up, "gen grad_w_up");
        assert_eq!(lb.mlp.grad_w_down, grad_w_down, "gen grad_w_down");
        for h in 0..nq { assert_eq!(lb.attn.grad_w_q[h], grad_w_q[h], "gen grad_w_q[{h}]"); assert_eq!(lb.attn.grad_w_o[h], grad_w_o[h], "gen grad_w_o[{h}]"); }
        for g in 0..nkv { assert_eq!(lb.attn.grad_w_k[g], grad_w_k[g], "gen grad_w_k[{g}]"); assert_eq!(lb.attn.grad_w_v[g], grad_w_v[g], "gen grad_w_v[{g}]"); }
        let m_sgd = lb.mlp.witness(&mwit, lr);
        let a_sgd = lb.attn.witness(&awit, lr);
        assert_eq!(m_sgd.grad_n2, mlp_wit.grad_n2, "gen mlp witness grad_n2");
        assert_eq!(a_sgd.av_norm[0].evals, attn_wit.av_norm[0].evals, "gen attn witness av_norm");
    }

    // ===== EMBEDDING scatter: E (Vocab×dm) master, onehot input, grad_E, E' =====
    let real_e: Vec<f64> = (0..voc * dm).map(|_| (f64::rand(&mut rng) - 0.5) * 2.0).collect();
    let emb_master: Vec<B> = real_e.iter().map(|&x| { let sign = x < 0.0; let mag = (x.abs() * 2f64.powi(mf as i32)).round() as u64; fixed_point_to_field(sign, mag, mf) }).collect();
    // ROUND 11: the embedding scatter's tokens ARE the head's CE tokens; a
    // whole-model verify now refuses a step where they differ. This line
    // used to draw an INDEPENDENT vector and verified regardless.
    let target_e: Vec<usize> = target.clone();
    let onehot_e: Vec<B> = (0..s * voc).map(|i| if i % voc == target_e[i / voc] { B::from(1u64) } else { B::from(0u64) }).collect();
    let onehot_e_t = Matrix::new(transpose_evals(&onehot_e, ns, nvoc), nvoc, ns);
    let grad_x0_mat = m(&grad_x0, ns, nm);
    let grad_emb = matmul(&onehot_e_t, &grad_x0_mat);
    let emb_prime: Vec<B> = (0..voc * dm).map(|i| emb_master[i] - lr * grad_emb.evals[i]).collect();
    let (ep, ec) = commit(&pcs, &m(&emb_master, nvoc, nm));
    let embed_wit = ModelEmbedScatterWitness {
        n_s_vars: ns, n_model_vars: nm, n_vocab_vars: nvoc, lr, onehot_t: &onehot_e_t, grad_x0: &grad_x0_mat, grad_emb: &grad_emb.evals,
    };

    // W' claims + a few commits for opening.
    let wq_p: Vec<_> = (0..nq).map(|h| mkc(wprime(&master_q[h], &grad_w_q[h]), nm + nd, &mut rng)).collect();
    let wo_p: Vec<_> = (0..nq).map(|h| mkc(wprime(&master_o[h], &grad_w_o[h]), nd + nm, &mut rng)).collect();
    let wk_p: Vec<_> = (0..nkv).map(|g| mkc(wprime(&master_k[g], &grad_w_k[g]), nm + nd, &mut rng)).collect();
    let wv_p: Vec<_> = (0..nkv).map(|g| mkc(wprime(&master_v[g], &grad_w_v[g]), nm + nd, &mut rng)).collect();
    let wgate_p = mkc(wprime(&master_gate, &grad_w_gate), nm + nf, &mut rng);
    let wup_p = mkc(wprime(&master_up, &grad_w_up), nm + nf, &mut rng);
    let wdown_p = mkc(wprime(&master_down, &grad_w_down), nf + nm, &mut rng);
    let wunemb_p = mkc(wunemb_prime.clone(), nm + nv, &mut rng);
    let emb_p = mkc(emb_prime.clone(), nvoc + nm, &mut rng);
    let (mqp, mqc) = commit(&pcs, &m(&master_q[0], nm, nd));
    let (mdp, mdc) = commit(&pcs, &m(&master_down, nf, nm));
    let (mkp, mkc_) = commit(&pcs, &m(&master_k[0], nm, nd));

    let layer_wit = FaithfulSgdLayerWitness {
        n_s_vars: ns, n_model_vars: nm, attn: &attn_wit, mlp: &mlp_wit,
        grad_x_attn: &grad_x_attn, grad_x2: &grad_x2, grad_x_mlp: &grad_x_mlp, grad_x3: &grad_x_final,
    };
    let layer_ws = FaithfulSgdLayerWeights { attn: &attn_w, mlp: &mlp_w };
    let layer_prime = FaithfulSgdLayerPrime { wq: &wq_p, wo: &wo_p, wk: &wk_p, wv: &wv_p, wgate: &wgate_p, wup: &wup_p, wdown: &wdown_p };

    let mut pt = Transcript::new(b"model-faithful-gqa-full-sgd");
    // Route through the Tier-1 STREAMING prover (peak-bounded): sink observes
    // each layer proof once, in order; reassemble the identical proof so all
    // downstream checks exercise the streamed output.
    let mut streamed_layers = Vec::new();
    let mut seen = 0usize;
    let (claims, s_embed, s_head) = prove_model_faithful_gqa_full_sgd_ext_streaming(
        &embed_wit, &emb_p, &[layer_wit], &[layer_ws], &[layer_prime], &head_wit, &wunemb_p, &mut pt,
        &mut |i, lp| {
            assert_eq!(i, seen, "layers emitted in order");
            seen += 1;
            streamed_layers.push(lp);
        },
    );
    assert_eq!(seen, streamed_layers.len(), "sink saw every layer exactly once");
    // The streaming sink must still assemble into the whole-step proof struct.
    // No verifier consumes it any more (see the tombstone at the deleted
    // `verify_model_faithful_gqa_full_sgd_ext`), so the assertion is structural.
    let proof = ModelFaithfulGqaFullSgdProofExt { embed: s_embed, layers: streamed_layers, head: s_head };
    assert_eq!(proof.layers.len(), 1, "one layer proof was streamed and collected");
    assert_eq!(claims.emb_master.value, eval_base_at_ext(&emb_master, &claims.emb_master.point), "E master");
    assert_eq!(claims.x_final.value, eval_base_at_ext(&x_final, &claims.x_final.point), "x_final");
    for c in claims.wunemb_master.iter() {
        assert_eq!(c.value, eval_base_at_ext(&master_unemb, &c.point), "W_unemb master (every fused point)");
    }
    for c in claims.layers[0].attn_master_q[0].iter() {
        assert_eq!(c.value, eval_base_at_ext(&master_q[0], &c.point), "master_q[0] (every fused point)");
    }
    for c in claims.layers[0].attn_master_k[0].iter() {
        assert_eq!(c.value, eval_base_at_ext(&master_k[0], &c.point), "master_k[0] (every fused point)");
    }
    for c in claims.layers[0].mlp_masters[2].iter() {
        assert_eq!(c.value, eval_base_at_ext(&master_down, &c.point), "master_down (every fused point)");
    }

    // ------------------------------------------------------------------
    // THE PCS ANCHOR — the only part of this fixture that ever checked a
    // COMMITMENT. It never went through the (now deleted) whole-step
    // verifier: it opens each committed master directly, at every point in
    // the prover's #19-fused claim list, and re-verifies the opening.
    //
    // The claim POINTS come from `claims` (the prover's output) rather than
    // from a verifier's return value. That is not a weakening: the asserts
    // above pin every one of those claim VALUES against the true MLE of the
    // witness (`eval_base_at_ext`), which is a stronger statement than the
    // deleted verifier's `out.value == claims.value` self-comparison.
    let to_open = vec![(&ep, &ec, &claims.emb_master, nvoc + nm), (&xfp, &xfc, &claims.x_final, ns + nm)];
    let mut to_open_extra: Vec<_> = claims.layers[0].mlp_masters[2].iter().map(|c| (&mdp, &mdc, c, nf + nm)).collect();
    to_open_extra.extend(claims.layers[0].attn_master_q[0].iter().map(|c| (&mqp, &mqc, c, nm + nd)));
    to_open_extra.extend(claims.layers[0].attn_master_k[0].iter().map(|c| (&mkp, &mkc_, c, nm + nd)));
    to_open_extra.extend(claims.wunemb_master.iter().map(|c| (&mup, &muc, c, nm + nv)));
    for (pr, c, claim, arity) in to_open.into_iter().chain(to_open_extra) {
        let mut ot = Transcript::new(b"a"); let (val, op) = pcs.open_ext(pr, &claim.point, &mut ot); assert_eq!(val, claim.value);
        let mut avt = Transcript::new(b"a"); assert!(pcs.verify_ext(c, &claim.point, claim.value, &op, arity, &mut avt), "anchor opens");
    }

    // ------------------------------------------------------------------
    // WHAT USED TO BE HERE, and where it went (DELETED 2026-08-04).
    //
    // `verify_model_faithful_gqa_full_sgd_ext` was called three times from
    // this fixture: an honest arm, a tampered-E' arm, and an EXECUTED
    // blind-PCS demonstration (`LigeroPcs { queries: 0 }` — a scheme that
    // refuses everything — was ACCEPTED, proving the `pcs` parameter was
    // dead and the whole step anchored to no commitment). The function is
    // gone; see the tombstone at its former site for the full evidence.
    //
    // Coverage disposition:
    //   * honest arm  -> the prove-side `eval_base_at_ext` asserts above
    //     (stronger: witness-grounded, not prover-self-consistent) plus the
    //     PCS anchor opens directly above.
    //   * tampered E' -> `model_embed_scatter_{single,multi}_row_verifies_
    //     and_rejects` at unit level, and `run_faithful_gqa_full_sgd_batched`
    //     at whole-model level (twice: reveal and LogUp discharge).
    //   * blind PCS   -> moot. `archive:verifier-boundary` §3 keeps the result.
    // A2 dynamic path: when ZKML_OZAKI_STATS is set, dump the per-operand
    // slice-count distribution recorded across this full forward+backward+SGD
    // step (captures backward stacked-scale gradients, not just fp8 forward).
    crate::ozaki_int8::dump_stats();
}

/// PROBE (#8 feasibility): does an EVOLVED master survive the fp8 recast that
/// the next step's forward cast-proof requires? The faithful prover proves
/// `fp8 = cast(master)` each step, so a real T-step loop must recompute
/// `fp8_{t+1} = cast(master_{t+1})` with `master_{t+1} = master_t − lr·grad_t`.
/// `cast::cast_values` needs `master` to be an EXACT dyadic on the 2^-mf grid;
/// this checks a real MLP-backward `grad_w_gate` keeps `master − lr·grad` on
/// that grid (i.e. lr·grad does not underflow mf). Decisive for whether the
/// outer loop is numerically viable without extra grad-to-grid quantization.
#[test]
fn probe_evolved_master_recast_survives() {
    use crate::cast;
    use crate::fp8::Fp8;
    use crate::mixed::RESCALE_TARGET;
    use crate::stark::mlp::faithful_ext as mlpf;
    use crate::transpose::transpose_evals;
    use crate::wide::{decompose_exact_dyadic, fixed_point_to_field};
    let (ns, nm, nf) = (1usize, 2usize, 3usize);
    let (s, dm, dff) = (1usize << ns, 1usize << nm, 1usize << nf);
    let mut rng = test_rng();
    let lr = pow2::<B>(-12);
    let mf = 20u32;
    let ff = |x: &[Fp8]| -> Vec<B> { x.iter().map(|q| q.to_field::<B>()).collect() };
    // gate/up/down masters + fp8 (same construction as run_faithful_gqa_full_sgd).
    let mk_wf = |rows: usize, cols: usize, rng: &mut dyn ark_std::rand::RngCore| -> (i32, Vec<B>, Vec<Fp8>) {
        let real: Vec<f64> = (0..rows * cols).map(|_| (f64::rand(rng) - 0.5) * 0.2).collect();
        let mx = real.iter().fold(0.0f64, |a, val| a.max(val.abs()));
        let sc = if mx == 0.0 { 0 } else { (RESCALE_TARGET / mx).log2().floor() as i32 };
        let (mut master, mut fp8) = (Vec::new(), Vec::new());
        for &r in &real {
            let scaled = r * 2f64.powi(sc);
            let sign = scaled < 0.0;
            let mag = (scaled.abs() * 2f64.powi(mf as i32)).round() as u64;
            master.push(fixed_point_to_field(sign, mag, mf));
            let val = if sign { -(mag as f64) } else { mag as f64 } * 2f64.powi(-(mf as i32));
            fp8.push(Fp8::quantize(val));
        }
        (sc, master, fp8)
    };
    let (s_gate, master_gate, wgate_fp8) = mk_wf(dm, dff, &mut rng);
    let (s_up, _mu, wup_fp8) = mk_wf(dm, dff, &mut rng);
    let (s_down, _md, wdown_fp8) = mk_wf(dff, dm, &mut rng);
    // Sanity: at step 0 recast(master) == original fp8 (idempotent).
    let recast0: Vec<Fp8> = cast::cast_values::<B, Fp8>(&master_gate, mf);
    assert_eq!(recast0, wgate_fp8, "step-0 recast(master) must equal the checkpoint fp8");
    // Real MLP forward + a real grad_w_gate (the block-backward formula).
    let x2_bf16: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
    let w_fp8 = mlpf::MlpFp8Weights { gate: &wgate_fp8, s_gate, up: &wup_fp8, s_up, down: &wdown_fp8, s_down };
    let mwit = mlpf::forward(&x2_bf16, &w_fp8, ns, nm, nf);
    let grad_x_final: Vec<B> = (0..s * dm).map(|_| { let (bf, _) = (Bf16::quantize((f64::rand(&mut rng) - 0.5) * 0.1), 0); bf.to_field::<B>() }).collect();
    let inv_p = |sc: i32| pow2::<B>(-sc);
    let wdown_t = transpose_evals(&ff(&wdown_fp8), nf, nm);
    let (silu_f, up_f) = (&mwit.silu_mat.evals, &mwit.up_mat.evals);
    let mut grad_prod = vec![B::from(0u64); s * dff];
    for i in 0..s { for fi in 0..dff { grad_prod[i * dff + fi] = (0..dm).map(|c| grad_x_final[i * dm + c] * wdown_t[c * dff + fi]).sum::<B>() * inv_p(s_down); } }
    let grad_silu: Vec<B> = (0..s * dff).map(|i| grad_prod[i] * up_f[i]).collect();
    let sp_bf16: Vec<Bf16> = mwit.g_bf16.iter().map(|g| Bf16::quantize(crate::stark::train::ext::silu_prime_ref(g.dequantize()))).collect();
    let silu_prime: Vec<B> = sp_bf16.iter().map(|q| q.to_field::<B>()).collect();
    let grad_gate: Vec<B> = (0..s * dff).map(|i| grad_silu[i] * silu_prime[i]).collect();
    let n2_op_t = transpose_evals(&ff(&mwit.n2_op_fp8), ns, nm);
    let mut grad_w_gate = vec![B::from(0u64); dm * dff];
    for r in 0..dm { for c in 0..dff { grad_w_gate[r * dff + c] = (0..s).map(|i| n2_op_t[r * s + i] * grad_gate[i * dff + c]).sum(); } }
    // Evolve master by ONE real step and try to recast.
    let master1: Vec<B> = (0..dm * dff).map(|i| master_gate[i] - lr * grad_w_gate[i]).collect();
    let off_grid = master1.iter().filter(|&&v| decompose_exact_dyadic(v, mf, 64).is_none()).count();
    eprintln!("PROBE recast: {}/{} evolved master entries OFF the 2^-{} grid", off_grid, master1.len(), mf);
    assert_eq!(off_grid, 0, "evolved master must stay on the 2^-mf grid for the fp8 recast to be provable");
}

/// #8 END-TO-END: run the REAL faithful whole-model SGD prover for T steps over
/// EVOLVING witnesses, then reduce every step's master claims to the ONE committed
/// master_0 and open it there. Each step recasts `fp8 = cast(master_t)` (the
/// forward's cast proof), proves a genuine `ModelFaithfulGqaFullSgdClaims` about
/// master_t, records the real gradient, and evolves `master_{t+1} = master_t −
/// lr·grad_t`. The collected per-step claims + grad histories drive the prefix-
/// chain amortization so the run commits each master ONCE (W commits, not W·T) —
/// this is the outer loop the seam comment (`prove_model_sgd_chain_prefix_ext`)
/// flagged as the remaining integration. Uses a FIXED synthetic batch so grads
/// change only via the evolving weights. Verifies the amortization AND that the
/// single committed master_0 opens at every reduced point (deployable proof).
fn run_faithful_multistep_real(nq: usize, nkv: usize, t_steps: usize) {
    use crate::cast;
    use crate::fp8::Fp8;
    use crate::lookup::Table;
    use crate::matmul::matmul;
    use crate::mixed::RESCALE_TARGET;
    use crate::rope::RopeConfig;
    use crate::stark::attn::faithful_ext as attnf;
    use crate::stark::mlp::faithful_ext as mlpf;
    use crate::stark::train::ext::silu_prime_ref;
    use crate::transpose::transpose_evals;
    use crate::wide::fixed_point_to_field;
    use ark_ff::{BigInteger, PrimeField};
    let (ns, nm, nd, nf, nv, nvoc) = (1usize, 2usize, 2usize, 3usize, 3usize, 3usize);
    let group = nq / nkv;
    let (s, dm, dh, dff, v, voc) =
        (1usize << ns, 1usize << nm, 1usize << nd, 1usize << nf, 1usize << nv, 1usize << nvoc);
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();
    let lr = pow2::<B>(-12);
    let mf = 20u32;
    let softmax_frac = 20u32;
    let rope_cfg = RopeConfig::llama_bf16(ns, nd, 0);
    let ff = |x: &[Fp8]| -> Vec<B> { x.iter().map(|q| q.to_field::<B>()).collect() };
    let m = |e: &[B], nr: usize, nc: usize| Matrix::new(e.to_vec(), nr, nc);
    let rp = |n: usize, rng: &mut dyn ark_std::rand::RngCore| -> Vec<E> {
        (0..n).map(|_| crate::test_ext::ext_draw(|| B::rand(rng))).collect()
    };
    let mkc = |we: &[B], nvv: usize, rng: &mut dyn ark_std::rand::RngCore| -> EvalClaim<E> {
        let pt = rp(nvv, rng);
        EvalClaim { value: eval_base_at_ext(we, &pt), point: pt }
    };
    let wprime = |w: &[B], gw: &[B]| -> Vec<B> { (0..w.len()).map(|i| w[i] - lr * gw[i]).collect() };
    let wgm = |a_t: &[B], a_rows: usize, grad: &[B], g_cols: usize| -> Vec<B> {
        let mut o = vec![B::from(0u64); a_rows * g_cols];
        for r in 0..a_rows {
            for c in 0..g_cols {
                o[r * g_cols + c] = (0..s).map(|i| a_t[r * s + i] * grad[i * g_cols + c]).sum();
            }
        }
        o
    };
    // Build an on-grid master vector from random reals + a scale (returns scale, master).
    let mk_master = |n: usize, rng: &mut dyn ark_std::rand::RngCore| -> (i32, Vec<B>) {
        let real: Vec<f64> = (0..n).map(|_| (f64::rand(rng) - 0.5) * 0.2).collect();
        let mx = real.iter().fold(0.0f64, |a, x| a.max(x.abs()));
        let sc = if mx == 0.0 { 0 } else { (RESCALE_TARGET / mx).log2().floor() as i32 };
        let master: Vec<B> = real
            .iter()
            .map(|&r| {
                let scaled = r * 2f64.powi(sc);
                let sign = scaled < 0.0;
                let mag = (scaled.abs() * 2f64.powi(mf as i32)).round() as u64;
                fixed_point_to_field(sign, mag, mf)
            })
            .collect();
        (sc, master)
    };

    // ---- FIXED synthetic batch (same inputs every step) ----
    let mk_bf16v = |n: usize, rng: &mut dyn ark_std::rand::RngCore| -> Vec<Bf16> {
        (0..n).map(|_| Bf16::quantize((f64::rand(rng) - 0.5) * 2.0)).collect()
    };
    let xf_bf: Vec<Bf16> = mk_bf16v(s * dm, &mut rng);
    let x_final: Vec<B> = xf_bf.iter().map(|q| q.to_field::<B>()).collect();
    let x_final_real: Vec<f64> = xf_bf.iter().map(|q| q.dequantize()).collect();
    let rms_f = RmsNormParams { n_col: nm, in_frac: bf16_inf(&xf_bf), r_frac: 16, eps_magnitude: 1, accuracy_bits: 8 };
    let x2_bf16: Vec<Bf16> = mk_bf16v(s * dm, &mut rng);
    let x_attn_bf16: Vec<Bf16> = mk_bf16v(s * dm, &mut rng);
    let target: Vec<usize> = (0..s).map(|_| (u16::rand(&mut rng) as usize) % v).collect();
    let onehot: Vec<B> = (0..s * v).map(|i| if i % v == target[i / v] { B::from(1u64) } else { B::from(0u64) }).collect();
    // ROUND 11: the embedding scatter's tokens ARE the head's CE tokens; a
    // whole-model verify now refuses a step where they differ. This line
    // used to draw an INDEPENDENT vector and verified regardless.
    let target_e: Vec<usize> = target.clone();
    let onehot_e: Vec<B> = (0..s * voc).map(|i| if i % voc == target_e[i / voc] { B::from(1u64) } else { B::from(0u64) }).collect();
    let onehot_e_t = Matrix::new(transpose_evals(&onehot_e, ns, nvoc), nvoc, ns);

    // ---- INITIAL masters + fixed scales ----
    let (s_wq, mut cur_q): (i32, Vec<Vec<B>>) = {
        let mut sc = 0;
        let ms = (0..nq).map(|_| { let (c, mm) = mk_master(dm * dh, &mut rng); sc = c; mm }).collect();
        (sc, ms)
    };
    let (s_wo, mut cur_o): (i32, Vec<Vec<B>>) = {
        let mut sc = 0;
        let ms = (0..nq).map(|_| { let (c, mm) = mk_master(dh * dm, &mut rng); sc = c; mm }).collect();
        (sc, ms)
    };
    let (s_wk, mut cur_k): (i32, Vec<Vec<B>>) = {
        let mut sc = 0;
        let ms = (0..nkv).map(|_| { let (c, mm) = mk_master(dm * dh, &mut rng); sc = c; mm }).collect();
        (sc, ms)
    };
    let (s_wv, mut cur_v): (i32, Vec<Vec<B>>) = {
        let mut sc = 0;
        let ms = (0..nkv).map(|_| { let (c, mm) = mk_master(dm * dh, &mut rng); sc = c; mm }).collect();
        (sc, ms)
    };
    let (s_gate, mut cur_gate) = mk_master(dm * dff, &mut rng);
    let (s_up, mut cur_up) = mk_master(dm * dff, &mut rng);
    let (s_down, mut cur_down) = mk_master(dff * dm, &mut rng);
    let (s_unemb, mut cur_unemb) = mk_master(dm * v, &mut rng);
    let mut cur_emb = mk_master(voc * dm, &mut rng).1; // embedding: no fp8, evolves on the fine grid

    // master_0 snapshots (committed ONCE at the end) in flatten order.
    let m0_q = cur_q.clone();
    let m0_o = cur_o.clone();
    let m0_k = cur_k.clone();
    let m0_v = cur_v.clone();
    let (m0_gate, m0_up, m0_down) = (cur_gate.clone(), cur_up.clone(), cur_down.clone());
    let m0_unemb = cur_unemb.clone();
    let m0_emb = cur_emb.clone();

    let per_layer = nq + nq + nkv + nkv + 3;
    let w_count = 1 + per_layer + 1;
    let mut grad_hist: Vec<Vec<Vec<B>>> = (0..w_count).map(|_| Vec::with_capacity(t_steps)).collect();
    let mut step_claims: Vec<ModelFaithfulGqaFullSgdClaims> = Vec::with_capacity(t_steps);

    for _t in 0..t_steps {
        // ---- recast fp8 = cast(master_t) for every fp8 weight ----
        let wq_fp8: Vec<Vec<Fp8>> = cur_q.iter().map(|mm| cast::cast_values::<B, Fp8>(mm, mf)).collect();
        let wo_fp8: Vec<Vec<Fp8>> = cur_o.iter().map(|mm| cast::cast_values::<B, Fp8>(mm, mf)).collect();
        let wk_fp8: Vec<Vec<Fp8>> = cur_k.iter().map(|mm| cast::cast_values::<B, Fp8>(mm, mf)).collect();
        let wv_fp8: Vec<Vec<Fp8>> = cur_v.iter().map(|mm| cast::cast_values::<B, Fp8>(mm, mf)).collect();
        let wgate_fp8 = cast::cast_values::<B, Fp8>(&cur_gate, mf);
        let wup_fp8 = cast::cast_values::<B, Fp8>(&cur_up, mf);
        let wdown_fp8 = cast::cast_values::<B, Fp8>(&cur_down, mf);
        let w_unemb_fp8 = cast::cast_values::<B, Fp8>(&cur_unemb, mf);

        // ---- HEAD: x_final → nf → logits (virtual W_unemb) → CE ----
        let (nf_wide, _) = rmsnorm(&x_final, &x_final_real, &rms_f, s, dm, nm);
        let nf_mat = m(&nf_wide, ns, nm);
        let nf_t_mat = Matrix::new(transpose_evals(&nf_wide, ns, nm), nm, ns);
        let w_unemb: Vec<B> = ff(&w_unemb_fp8);
        let w_unemb_mat = m(&w_unemb, nm, nv);
        let w_unemb_t_mat = Matrix::new(transpose_evals(&w_unemb, nm, nv), nv, nm);
        let logits_prod = matmul(&nf_mat, &w_unemb_mat);
        let s_w = s_unemb; // undo the fp8 per-tensor scale → real logit (see `run`)
        let inv_sw = pow2::<B>(-s_w);
        let logits_real: Vec<B> = logits_prod.evals.iter().map(|&z| z * inv_sw).collect();
        // Per STEP: the evolving masters move the logits' dyadic scale.
        let (_exp_cfg, tables, exp_int, sum_exp_int) = lm_head_wide_exp(&logits_real, s, v);
        let sum_exp_field: Vec<B> = sum_exp_int.iter().map(|&x| B::from(x as u64)).collect();
        let two_f = 1i128 << softmax_frac;
        let inv = pow2::<B>(-(softmax_frac as i32));
        let mut grad_logits = vec![B::from(0u64); s * v];
        for i in 0..s {
            let dd = sum_exp_int[i] as i128;
            for j in 0..v {
                let q = crate::stark::requant_ext::round_div_i128(exp_int[i * v + j] * two_f, dd);
                let oh = if j == target[i] { B::from(1u64) } else { B::from(0u64) };
                grad_logits[i * v + j] = B::from(q as u64) * inv - oh;
            }
        }
        let grad_logits_prod: Vec<B> = grad_logits.iter().map(|&g| g * inv_sw).collect();
        let glp_mat = m(&grad_logits_prod, ns, nv);
        let mut grad_nf = vec![B::from(0u64); s * dm];
        for i in 0..s {
            for c in 0..dm {
                grad_nf[i * dm + c] = (0..v).map(|j| grad_logits_prod[i * v + j] * w_unemb[c * v + j]).sum();
            }
        }
        let grad_x_final = drmsnorm(&grad_nf, &x_final, &x_final_real, &rms_f, s, dm, nm);
        let grad_w_unemb = matmul(&nf_t_mat, &glp_mat);
        let head_wit = ModelHeadBwdSgdWitness {
            n_s_vars: ns, n_model_vars: nm, n_vocab_vars: nv, rms: rms_f, lr, x_final: &x_final,
            x_final_real: &x_final_real, nf: &nf_mat, nf_t: &nf_t_mat, grad_nf: &grad_nf,
            grad_logits_prod: &glp_mat, wunemb_fp8_mat: &w_unemb_mat, wunemb_t_mat: &w_unemb_t_mat,
            wunemb_fp8: &w_unemb_fp8, master_unemb: &cur_unemb, s_w, master_frac: mf, logits_real: &logits_real,
            exp_int: &exp_int, sum_exp_int: &sum_exp_int, sum_exp_field: &sum_exp_field, token_ids: &target,
            softmax_frac, tables: &tables, grad_w_unemb: &grad_w_unemb.evals,
        };

        // ---- MLP faithful block (grad_out = grad_x_final) ----
        let w_fp8_mlp = mlpf::MlpFp8Weights { gate: &wgate_fp8, s_gate, up: &wup_fp8, s_up, down: &wdown_fp8, s_down };
        let mwit = mlpf::forward(&x2_bf16, &w_fp8_mlp, ns, nm, nf);
        let sp_bf16: Vec<Bf16> = mwit.g_bf16.iter().map(|g| Bf16::quantize(silu_prime_ref(g.dequantize()))).collect();
        let silu_prime = Matrix::new(sp_bf16.iter().map(|q| q.to_field::<B>()).collect(), ns, nf);
        let mut idx: Vec<usize> = (0..s * dff).collect();
        idx.sort_by(|&a, &b| mwit.g_field[a].into_bigint().cmp(&mwit.g_field[b].into_bigint()));
        idx.dedup_by(|&mut a, &mut b| mwit.g_field[a] == mwit.g_field[b]);
        let table_deriv = Table {
            inputs: idx.iter().map(|&i| mwit.g_field[i]).collect(),
            outputs: idx.iter().map(|&i| sp_bf16[i].to_field()).collect(),
        };
        let inv_p = |sc: i32| pow2::<B>(-sc);
        let wdown_t = transpose_evals(&ff(&wdown_fp8), nf, nm);
        let (silu_f, up_f) = (&mwit.silu_mat.evals, &mwit.up_mat.evals);
        let mut grad_prod = vec![B::from(0u64); s * dff];
        for i in 0..s {
            for fi in 0..dff {
                grad_prod[i * dff + fi] =
                    (0..dm).map(|c| grad_x_final[i * dm + c] * wdown_t[c * dff + fi]).sum::<B>() * inv_p(s_down);
            }
        }
        let grad_silu: Vec<B> = (0..s * dff).map(|i| grad_prod[i] * up_f[i]).collect();
        let grad_up: Vec<B> = (0..s * dff).map(|i| grad_prod[i] * silu_f[i]).collect();
        let grad_gate: Vec<B> = (0..s * dff).map(|i| grad_silu[i] * silu_prime.evals[i]).collect();
        let wgate_t = transpose_evals(&ff(&wgate_fp8), nm, nf);
        let wup_t = transpose_evals(&ff(&wup_fp8), nm, nf);
        let (mut grad_n2_g, mut grad_n2_u) = (vec![B::from(0u64); s * dm], vec![B::from(0u64); s * dm]);
        for i in 0..s {
            for c in 0..dm {
                grad_n2_g[i * dm + c] =
                    (0..dff).map(|fi| grad_gate[i * dff + fi] * wgate_t[fi * dm + c]).sum::<B>() * inv_p(s_gate);
                grad_n2_u[i * dm + c] =
                    (0..dff).map(|fi| grad_up[i * dff + fi] * wup_t[fi * dm + c]).sum::<B>() * inv_p(s_up);
            }
        }
        let grad_n2: Vec<B> = (0..s * dm).map(|i| grad_n2_g[i] + grad_n2_u[i]).collect();
        let grad_x_mlp = drmsnorm(&grad_n2, &mwit.x2_evals, &mwit.x2_real, &mwit.rms2, s, dm, nm);
        let grad_x2: Vec<B> = (0..s * dm).map(|i| grad_x_final[i] + grad_x_mlp[i]).collect();
        let n2_op_t = Matrix::new(transpose_evals(&ff(&mwit.n2_op_fp8), ns, nm), nm, ns);
        let prod_op_t = Matrix::new(transpose_evals(&ff(&mwit.prod_op_fp8), ns, nf), nf, ns);
        // T12: the fixture must reproduce the SHIPPED convention — all three legs
        // pay their fp8 operand's own `2^-s_a` (`MlpFaithfulBwd::new`).
        let (inv_n2, inv_prod) = (pow2::<B>(-mwit.s_a_n2), pow2::<B>(-mwit.s_a_prod));
        let sc = |v: Vec<B>, c: B| -> Vec<B> { v.into_iter().map(|e| e * c).collect() };
        let grad_w_gate = sc(wgm(&n2_op_t.evals, dm, &grad_gate, dff), inv_n2);
        let grad_w_up = sc(wgm(&n2_op_t.evals, dm, &grad_up, dff), inv_n2);
        let grad_w_down = sc(wgm(&prod_op_t.evals, dff, &grad_x_final, dm), inv_prod);
        let (wgate_fp8_mat, wup_fp8_mat) = (m(&ff(&wgate_fp8), nm, nf), m(&ff(&wup_fp8), nm, nf));
        let (wgate_t_mat, wup_t_mat, wdown_t_mat) = (m(&wgate_t, nf, nm), m(&wup_t, nf, nm), m(&wdown_t, nm, nf));
        let mlp_wit = MlpFaithfulBwdSgdWitness {
            n_s_vars: ns, n_model_vars: nm, n_ff_vars: nf, rms2: mwit.rms2, lr, s_a_n2: mwit.s_a_n2,
            s_a_prod: mwit.s_a_prod, frac_wide: mwit.frac_wide, prod_frac: mwit.prod_frac, x2: &mwit.x2_evals,
            x2_real: &mwit.x2_real, n2_wide: &mwit.n2_wide, n2_bf16: &mwit.n2_bf16, n2_op_fp8: &mwit.n2_op_fp8,
            n2_op_mat: &mwit.n2_op_mat, n2_op_t: &n2_op_t, gate_wide: &mwit.gate_wide, g_bf16: &mwit.g_bf16,
            gate_field: &mwit.g_field, up_wide: &mwit.up_wide, u_bf16: &mwit.u_bf16, silu: &mwit.silu_mat,
            up_mat: &mwit.up_mat, silu_prime: &silu_prime, silu_table: &mwit.table, table_deriv: &table_deriv,
            prod: &mwit.prod, p_bf16: &mwit.p_bf16, prod_op_fp8: &mwit.prod_op_fp8, prod_op_t: &prod_op_t,
            grad_n2: &grad_n2, grad_n2_g: &grad_n2_g, grad_gate: &m(&grad_gate, ns, nf),
            grad_up: &m(&grad_up, ns, nf), grad_silu: &m(&grad_silu, ns, nf), grad_prod: &m(&grad_prod, ns, nf),
            grad_out: &m(&grad_x_final, ns, nm), grad_w_gate: &grad_w_gate, grad_w_up: &grad_w_up,
            grad_w_down: &grad_w_down,
        };
        let mlp_w = MlpFaithfulBwdSgdWeights {
            wgate_fp8_mat: &wgate_fp8_mat, wgate_t_mat: &wgate_t_mat, wgate_fp8: &wgate_fp8,
            master_gate: &cur_gate, s_gate, wup_fp8_mat: &wup_fp8_mat, wup_t_mat: &wup_t_mat, wup_fp8: &wup_fp8,
            master_up: &cur_up, s_up, wdown_fp8: &wdown_fp8, master_down: &cur_down, wdown_t_mat: &wdown_t_mat,
            s_down, master_frac: mf,
        };

        // ---- Attn faithful GQA block (grad_out = grad_x2) ----
        let mats_of = |fp8s: &[Vec<Fp8>], n_r: usize, n_c: usize| -> Vec<Matrix<B>> {
            fp8s.iter().map(|f| Matrix::new(ff(f), n_r, n_c)).collect()
        };
        let wq_mats = mats_of(&wq_fp8, nm, nd);
        let wo_mats = mats_of(&wo_fp8, nd, nm);
        let wk_mats = mats_of(&wk_fp8, nm, nd);
        let wv_mats = mats_of(&wv_fp8, nm, nd);
        let heads_fp8: Vec<attnf::HeadFp8> = (0..nq).map(|h| attnf::HeadFp8 { wq: &wq_fp8[h], s_wq, wo: &wo_fp8[h], s_wo }).collect();
        let kv_fp8: Vec<attnf::KvFp8> = (0..nkv).map(|g| attnf::KvFp8 { wk: &wk_fp8[g], s_wk, wv: &wv_fp8[g], s_wv }).collect();
        let w_fp8_attn = attnf::AttnFp8Weights { heads: &heads_fp8, kv: &kv_fp8 };
        let awit = attnf::forward(&x_attn_bf16, &w_fp8_attn, &rope_cfg, ns, nm, nd, nq, nkv);
        let fuse = |mats: &[Matrix<B>]| {
            let ev: Vec<B> = mats.iter().flat_map(|mm| mm.evals.iter().copied()).collect();
            let nhv = (usize::BITS - 1 - mats.len().leading_zeros()) as usize;
            let (p, c) = MultilinearPcs::<B>::commit(&pcs, &ev, nhv + mats[0].n_row_vars + mats[0].n_col_vars);
            (p, c, nhv)
        };
        let (wqp, wqc, wq_nhv) = fuse(&wq_mats);
        let (wop, woc, wo_nhv) = fuse(&wo_mats);
        let (wkp, wkc, wk_nhv) = fuse(&wk_mats);
        let (wvp, wvc, wv_nhv) = fuse(&wv_mats);
        let weights_attn = attnf::AttnWeights {
            wq: attnf::FusedW { heads: &wq_mats, prover: &wqp, c: &wqc, s: s_wq, n_head_vars: wq_nhv },
            wo: attnf::FusedW { heads: &wo_mats, prover: &wop, c: &woc, s: s_wo, n_head_vars: wo_nhv },
            wk: attnf::FusedW { heads: &wk_mats, prover: &wkp, c: &wkc, s: s_wk, n_head_vars: wk_nhv },
            wv: attnf::FusedW { heads: &wv_mats, prover: &wvp, c: &wvc, s: s_wv, n_head_vars: wv_nhv },
        };
        let grad_x2_mat = m(&grad_x2, ns, nm);
        let bw = attnf::AttnBlockBwdGqaWitness::new(&awit, &weights_attn, &grad_x2);
        let grad_x_attn = bw.grad_x.clone();
        let grad_x0: Vec<B> = (0..s * dm).map(|i| grad_x2[i] + grad_x_attn[i]).collect();
        let n1_op: Vec<B> = awit.n1_op_fp8.iter().map(|q| q.to_field::<B>()).collect();
        let n1_op_t = Matrix::new(transpose_evals(&n1_op, ns, nm), nm, ns);
        let (mut av_norm, mut av_norm_t) = (Vec::new(), Vec::new());
        for h in 0..nq {
            let g = h / group;
            let vg = &awit.kv[g].v.evals;
            let mut an = vec![B::from(0u64); s * dh];
            for i in 0..s {
                for c in 0..dh {
                    an[i * dh + c] = (0..s).map(|j| bw.p[h].evals[i * s + j] * vg[j * dh + c]).sum();
                }
            }
            av_norm_t.push(Matrix::new(transpose_evals(&an, ns, nd), nd, ns));
            av_norm.push(Matrix::new(an, ns, nd));
        }
        let grad_w_o: Vec<Vec<B>> = (0..nq).map(|h| wgm(&av_norm_t[h].evals, dh, &grad_x2, dm)).collect();
        // T12: the fixture must reproduce the SHIPPED convention — the three
        // `n1_op` legs pay the operand's own `2^-s_a_n1`
        // (`AttnFaithfulGqaBwd::new`); `grad_w_o` contracts the already-real
        // `av_norm` and takes none.

        let op_inv = pow2::<B>(-awit.s_a_n1);
        let grad_w_q: Vec<Vec<B>> = (0..nq).map(|h| wgm(&n1_op_t.evals, dm, &bw.grad_q_pre[h].evals, dh).into_iter().map(|e| e * op_inv).collect()).collect();
        let grad_w_k: Vec<Vec<B>> = (0..nkv).map(|g| wgm(&n1_op_t.evals, dm, &bw.grad_k_pre[g].evals, dh).into_iter().map(|e| e * op_inv).collect()).collect();
        let grad_w_v: Vec<Vec<B>> = (0..nkv).map(|g| wgm(&n1_op_t.evals, dm, &bw.grad_v[g].evals, dh).into_iter().map(|e| e * op_inv).collect()).collect();
        let wo_t_mat: Vec<Matrix<B>> =
            (0..nq).map(|h| Matrix::new(transpose_evals(&wo_mats[h].evals, nd, nm), nm, nd)).collect();
        let (s_wq_v, s_wo_v, s_wk_v, s_wv_v) = (vec![s_wq; nq], vec![s_wo; nq], vec![s_wk; nkv], vec![s_wv; nkv]);
        let attn_wit = AttnFaithfulGqaMasterSgdWitness {
            wit: &awit, bw: &bw, grad_out: &grad_x2_mat, av_norm: &av_norm, av_norm_t: &av_norm_t,
            n1_op_t: &n1_op_t, grad_w_q: &grad_w_q, grad_w_o: &grad_w_o, grad_w_k: &grad_w_k, grad_w_v: &grad_w_v, lr,
        };
        let attn_w = AttnFaithfulGqaMasterWeights {
            wq_fp8_mat: &wq_mats, wq_fp8: &wq_fp8, master_q: &cur_q, s_wq: &s_wq_v, wo_fp8: &wo_fp8,
            master_o: &cur_o, wo_t_mat: &wo_t_mat, s_wo: &s_wo_v, wk_fp8_mat: &wk_mats, wk_fp8: &wk_fp8,
            master_k: &cur_k, s_wk: &s_wk_v, wv_fp8_mat: &wv_mats, wv_fp8: &wv_fp8, master_v: &cur_v,
            s_wv: &s_wv_v, master_frac: mf,
        };

        // ---- EMBEDDING scatter (grad_x0 → grad_E) ----
        let grad_x0_mat = m(&grad_x0, ns, nm);
        let grad_emb = matmul(&onehot_e_t, &grad_x0_mat);
        let embed_wit = ModelEmbedScatterWitness {
            n_s_vars: ns, n_model_vars: nm, n_vocab_vars: nvoc, lr, onehot_t: &onehot_e_t,
            grad_x0: &grad_x0_mat, grad_emb: &grad_emb.evals,
        };

        // ---- W' primes (statement at fresh random points each step) ----
        let wq_p: Vec<_> = (0..nq).map(|h| mkc(&wprime(&cur_q[h], &grad_w_q[h]), nm + nd, &mut rng)).collect();
        let wo_p: Vec<_> = (0..nq).map(|h| mkc(&wprime(&cur_o[h], &grad_w_o[h]), nd + nm, &mut rng)).collect();
        let wk_p: Vec<_> = (0..nkv).map(|g| mkc(&wprime(&cur_k[g], &grad_w_k[g]), nm + nd, &mut rng)).collect();
        let wv_p: Vec<_> = (0..nkv).map(|g| mkc(&wprime(&cur_v[g], &grad_w_v[g]), nm + nd, &mut rng)).collect();
        let wgate_p = mkc(&wprime(&cur_gate, &grad_w_gate), nm + nf, &mut rng);
        let wup_p = mkc(&wprime(&cur_up, &grad_w_up), nm + nf, &mut rng);
        let wdown_p = mkc(&wprime(&cur_down, &grad_w_down), nf + nm, &mut rng);
        let wunemb_p = mkc(&wprime(&cur_unemb, &grad_w_unemb.evals), nm + nv, &mut rng);
        let emb_p = mkc(&wprime(&cur_emb, &grad_emb.evals), nvoc + nm, &mut rng);

        let layer_wit = FaithfulSgdLayerWitness {
            n_s_vars: ns, n_model_vars: nm, attn: &attn_wit, mlp: &mlp_wit, grad_x_attn: &grad_x_attn,
            grad_x2: &grad_x2, grad_x_mlp: &grad_x_mlp, grad_x3: &grad_x_final,
        };
        let layer_ws = FaithfulSgdLayerWeights { attn: &attn_w, mlp: &mlp_w };
        let layer_prime = FaithfulSgdLayerPrime {
            wq: &wq_p, wo: &wo_p, wk: &wk_p, wv: &wv_p, wgate: &wgate_p, wup: &wup_p, wdown: &wdown_p,
        };

        // ---- PROVE this step (streaming, discard the proof — we keep the CLAIMS) ----
        let mut pt = Transcript::new(b"model-faithful-gqa-full-sgd-multistep");
        let (claims, _e, _h) = prove_model_faithful_gqa_full_sgd_ext_streaming(
            &embed_wit, &emb_p, &[layer_wit], &[layer_ws], &[layer_prime], &head_wit, &wunemb_p, &mut pt,
            &mut |_i, _lp| {},
        );
        // The real prover consumed master_t: its claims open the CURRENT master.
        assert_eq!(claims.emb_master.value, eval_base_at_ext(&cur_emb, &claims.emb_master.point), "step E master_t");
        for c in claims.wunemb_master.iter() {
            assert_eq!(c.value, eval_base_at_ext(&cur_unemb, &c.point), "step W_unemb master_t");
        }
        for c in claims.layers[0].attn_master_q[0].iter() {
            assert_eq!(c.value, eval_base_at_ext(&cur_q[0], &c.point), "step master_q[0] master_t");
        }

        // ---- record grads (flatten order) + evolve masters ----
        grad_hist[0].push(grad_emb.evals.clone());
        let mut w = 1;
        for h in 0..nq { grad_hist[w].push(grad_w_q[h].clone()); w += 1; }
        for h in 0..nq { grad_hist[w].push(grad_w_o[h].clone()); w += 1; }
        for g in 0..nkv { grad_hist[w].push(grad_w_k[g].clone()); w += 1; }
        for g in 0..nkv { grad_hist[w].push(grad_w_v[g].clone()); w += 1; }
        grad_hist[w].push(grad_w_gate.clone()); w += 1;
        grad_hist[w].push(grad_w_up.clone()); w += 1;
        grad_hist[w].push(grad_w_down.clone()); w += 1;
        grad_hist[w].push(grad_w_unemb.evals.clone());
        step_claims.push(claims);

        // master_{t+1} = master_t − lr·grad_t (borrows of cur_* above are released post-prove).
        let evolve = |mm: &mut Vec<B>, g: &[B]| { for i in 0..mm.len() { mm[i] -= lr * g[i]; } };
        for h in 0..nq { evolve(&mut cur_q[h], &grad_w_q[h]); }
        for h in 0..nq { evolve(&mut cur_o[h], &grad_w_o[h]); }
        for g in 0..nkv { evolve(&mut cur_k[g], &grad_w_k[g]); }
        for g in 0..nkv { evolve(&mut cur_v[g], &grad_w_v[g]); }
        evolve(&mut cur_gate, &grad_w_gate);
        evolve(&mut cur_up, &grad_w_up);
        evolve(&mut cur_down, &grad_w_down);
        evolve(&mut cur_unemb, &grad_w_unemb.evals);
        evolve(&mut cur_emb, &grad_emb.evals);
    }

    // ---- AMORTIZATION: reduce every step's master_t claims to the ONE master_0 ----
    let grad_refs: Vec<Vec<&[B]>> = grad_hist.iter().map(|wg| wg.iter().map(|g| g.as_slice()).collect()).collect();
    let mut pt = Transcript::new(b"faithful-multistep-real");
    let (m0, proof) = prove_model_faithful_multistep_amortized_ext(&step_claims, &grad_refs, lr, &mut pt);
    let mut vt = Transcript::new(b"faithful-multistep-real");
    let v_m0 =
        verify_model_faithful_multistep_amortized_ext(&step_claims, w_count, lr, &mut vt, &proof).expect("verify");

    // ---- commit each master_0 ONCE, open at every reduced point ----
    // master_0 vectors in flatten order (embed + [q,o,k,v,gate,up,down] + unembed).
    let masters0: Vec<(Vec<B>, usize)> = {
        let mut out: Vec<(Vec<B>, usize)> = Vec::with_capacity(w_count);
        out.push((m0_emb.clone(), nvoc + nm));
        for h in 0..nq { out.push((m0_q[h].clone(), nm + nd)); }
        for h in 0..nq { out.push((m0_o[h].clone(), nd + nm)); }
        for g in 0..nkv { out.push((m0_k[g].clone(), nm + nd)); }
        for g in 0..nkv { out.push((m0_v[g].clone(), nm + nd)); }
        out.push((m0_gate.clone(), nm + nf));
        out.push((m0_up.clone(), nm + nf));
        out.push((m0_down.clone(), nf + nm));
        out.push((m0_unemb.clone(), nm + nv));
        out
    };
    assert_eq!(masters0.len(), w_count, "one master_0 per weight");
    let committed: Vec<(LigeroProverState<B>, LigeroCommitment)> =
        masters0.iter().map(|(w, nvv)| MultilinearPcs::<B>::commit(&pcs, w, *nvv)).collect(); // ← W commits, ONCE

    for w in 0..w_count {
        // ONE OPEN PER (step, fused) ANCHOR against ONE commitment — the
        // amortization this test exists to demonstrate is exactly what the
        // opening meter counts. 9 at `t3` (3 claims x 3 steps), and it grows
        // with the chain: `stark::train::ext::EXEMPT_FROM_K_RULE`, row 3.
        crate::stark::train::ext::exempt_the_parked_training_family(&committed[w].0);
        let (w0, nvv) = &masters0[w];
        for t in 0..v_m0[w].len() {
            for f in 0..v_m0[w][t].len() {
                let claim = &v_m0[w][t][f];
                assert_eq!(m0[w][t][f].value, claim.value, "prover/verifier m0 agree");
                // every (step, fused) claim reduces to THIS committed master_0
                assert_eq!(claim.value, eval_base_at_ext(w0, &claim.point), "w{w} step{t} fused{f} → master_0");
                let mut ot = Transcript::new(b"open");
                let (val, op) = pcs.open_ext(&committed[w].0, &claim.point, &mut ot);
                assert_eq!(val, claim.value, "committed master_0 opens to the reduced value");
                let mut avt = Transcript::new(b"open");
                assert!(
                    pcs.verify_ext(&committed[w].1, &claim.point, claim.value, &op, *nvv, &mut avt),
                    "w{w} step{t} fused{f} anchor opens against the single commitment"
                );
            }
        }
    }
}

#[test]
fn faithful_multistep_real_prover_mha_t2() { run_faithful_multistep_real(2, 2, 2); }
#[test]
fn faithful_multistep_real_prover_grouped_t3() { run_faithful_multistep_real(4, 2, 3); }

#[test]
#[ignore]
fn cast_cost_histogram_probe() {
    // Counts scale with n_q_heads / n_kv_heads / n_layers (per-head casts
    // dominate); tensor SIZES here are toy (dims hardcoded small) — the real
    // 1B cast sizes are derived analytically in the #3 cast-cost writeup.
    let nq: usize = std::env::var("ZKML_PROBE_NQ").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
    let nkv: usize = std::env::var("ZKML_PROBE_NKV").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
    crate::profile::set_enabled(true);
    crate::profile::reset();
    run_faithful_gqa_full_sgd(1, nq, nkv);
    crate::profile::print_hist("faithful GQA full SGD (L=1)");
    crate::profile::print_claim_batch_sites("faithful GQA full SGD (L=1)");
    crate::profile::print_report("cast stages", std::time::Duration::from_secs(1));
    crate::profile::set_enabled(false);
}

#[test]
fn model_faithful_gqa_full_sgd_mha_verifies_and_rejects() { run_faithful_gqa_full_sgd(1, 2, 2); }
#[test]
fn model_faithful_gqa_full_sgd_grouped_verifies_and_rejects() { run_faithful_gqa_full_sgd(1, 4, 2); }

// GQA SHAPE COVERAGE. Added after adversarial review of the claim-plumbing
// fusion pointed out that the whole-model faithful path was only ever run at
// group = nq/nkv ∈ {1, 2}. The fusion rewrote loops that index by head AND by
// kv-group (`kg_from_h`/`vg_from_h` are pushed to from four places), and a
// prover/verifier ordering mismatch in that indexing is exactly the kind of
// bug that hides when group is small. group = 4 and nkv = 1 are the cheap
// shapes that would expose it.
#[test]
fn model_faithful_gqa_full_sgd_group4_verifies_and_rejects() { run_faithful_gqa_full_sgd(1, 8, 2); }
#[test]
fn model_faithful_gqa_full_sgd_single_kv_group_verifies_and_rejects() { run_faithful_gqa_full_sgd(1, 4, 1); }
#[test]
fn model_faithful_gqa_full_sgd_multirow_grouped_verifies_and_rejects() { run_faithful_gqa_full_sgd(2, 8, 2); }

/// THE CLAIM-PLUMBING FUSION GATE — a ratchet on the WALK COUNT of the
/// headline prove path (the whole-model faithful GQA SGD step that
/// `examples/stark_train_model_bench` drives).
///
/// COST_MODEL.md §9.2 diagnoses `bkt.claimbatch` — 30.7 % of the whole
/// proving pass, K = 644 single-thread against the matmul sum-checks' 17 —
/// as PER-CALL bound: 3670 separate walks over 1–8 k-element payloads. So
/// the lever is measured in WALKS, and this gate asserts on the counter
/// rather than on wall time (tiny-dim timing is noise, and the box A/B is
/// where seconds get measured).
///
/// Two properties, and the second is the one that matters:
///
/// 1. **Claims are CONSERVED.** Fusion is call-graph restructuring: the same
///    eval-claims are reduced by the same RLC, just in fewer walks. If a
///    refactor ever changes WHAT is proven, the claim count moves and this
///    fails — which is the guard against "optimising" by dropping a claim.
///
/// 2. **Walks no longer scale with the head count.** Doubling nq doubles the
///    claims but must add only a handful of walks. Before the fusion, six
///    sites ran once per q-head (three in the faithful GQA backward chain,
///    plus d-softmax's two, plus the forward-closure Q batch), so walks grew
///    ~linearly in nq. An exact-count ratchet alone would be brittle; this
///    growth ratio is the structural claim.
#[test]
fn claim_plumbing_walks_do_not_scale_with_the_head_count() {
    // PER-THREAD counters. `cargo test` runs tests in parallel by default and
    // several other tests prove things that go through the claim-plumbing
    // primitives (the resident training path's `resident::reduce::batch_claims`
    // among them), so the process-global counters are polluted by whatever is
    // running alongside: this gate read 541 walks / 2084 claims for the
    // 31 / 117 case before it was made hermetic.
    let measure = |nq: usize, nkv: usize| {
        crate::profile::reset_claim_batch_thread();
        run_faithful_gqa_full_sgd(1, nq, nkv);
        crate::profile::claim_batch_totals_thread()
    };
    let (w2, c2) = measure(2, 2);
    let (w4, c4) = measure(4, 2);
    println!(
        "claim-plumbing walks: nq=2 -> {w2} walks / {c2} claims;  nq=4 -> {w4} walks / {c4} claims"
    );

    // Doubling the q-heads really does add claims (the measurement is live).
    assert!(c4 > c2, "nq=4 must fuse more claims than nq=2 ({c4} vs {c2})");

    // …but must NOT add a comparable number of walks. Pre-fusion, six
    // per-q-head sites made walks grow with nq; post-fusion the per-head
    // growth is gone and only genuinely per-head-arity work remains.
    let dw = w4 - w2;
    let dc = c4 - c2;
    assert!(
        dw * 8 <= dc,
        "claim-plumbing walks are scaling with the head count again: +{dw} walks for +{dc} \
         claims when nq went 2 -> 4. A per-head `prove_batch_two_ext`/`prove_batch_n_ext` has \
         been reintroduced inside a `for h in 0..nq` loop — fuse it through \
         `prove_batch_n_multi_ext` instead (COST_MODEL.md §9.2)."
    );

    // Ratchet: the measured post-fusion counts, pinned EXACTLY (not `<=`).
    // Equality is deliberate and does double duty — an increase is the lever
    // going backwards, and a DECREASE means the thread-local instrument has
    // started undercounting because a call site moved inside a rayon region.
    // Change these only with a recorded derivation.
    // Measured before this lever: 43 walks (nq=2) / 55 walks (nq=4).
    assert_eq!(w2, 31, "nq=2 walk ratchet: {w2} != 31 (was 43 pre-fusion)");
    assert_eq!(w4, 33, "nq=4 walk ratchet: {w4} != 33 (was 55 pre-fusion)");
    // The claim totals are the "same proof" invariant — fusion moves WALKS,
    // never CLAIMS. If these move, something changed what is proven (or a
    // call site left the counted path) and the walk numbers above are
    // measuring the wrong thing.
    assert_eq!(c2, 117, "nq=2 fused-claim invariant: {c2} != 117");
    assert_eq!(c4, 165, "nq=4 fused-claim invariant: {c4} != 165");

    // The ONLY remaining per-q-head walk is the one INSIDE
    // `prove_dsoftmax_matrix_ext` (already fused 2 -> 1 there). Collapsing it
    // across heads means batching the whole d-softmax primitive — its two
    // `prove3_ext` walks and its `prove_ext` walk move too — which is a
    // rearchitecture, not a call-graph edit. Left as follow-up; the `dw * 8`
    // bound above is exactly what that one remaining site costs.
}

/// BATCHED whole-model SGD step over B sequences (data-parallel): shared
/// masters cast/updated ONCE, B per-seq forward/backward chains, summed-grad
/// update. Built with the tested generators (FaithfulLayerBwd::new + .witness,
/// the bench pattern). Asserts per-seq x_final + every shared master open true
/// MLEs, the batched verifier passes, and a tampered E' breaks the shared
/// embedding master. B=1 confirms the batched spine wiring end-to-end.
fn run_faithful_gqa_full_sgd_batched(ns: usize, nq: usize, nkv: usize, bsz: usize) {
    use crate::fp8::Fp8;
    use crate::lookup::Table;
    use crate::matmul::matmul;
    use crate::mixed::RESCALE_TARGET;
    use crate::rope::RopeConfig;
    use crate::stark::attn::faithful_ext as attnf;
    use crate::stark::mlp::faithful_ext as mlpf;
    use crate::stark::train::ext::silu_prime_ref;
    use crate::transpose::transpose_evals;
    use crate::wide::fixed_point_to_field;
    use ark_ff::{BigInteger, PrimeField};
    let (nm, nd, nf, nv, nvoc) = (2usize, 2usize, 3usize, 3usize, 3usize);
    let (s, dm, dh, dff, v, voc) = (1usize << ns, 1usize << nm, 1usize << nd, 1usize << nf, 1usize << nv, 1usize << nvoc);
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();
    let lr = pow2::<B>(-12);
    let mf = 20u32;
    let softmax_frac = 20u32;
    let ff = |x: &[Fp8]| -> Vec<B> { x.iter().map(|q| q.to_field::<B>()).collect() };
    let m = |e: &[B], nr: usize, nc: usize| Matrix::new(e.to_vec(), nr, nc);
    let rp = |n: usize, rng: &mut dyn ark_std::rand::RngCore| -> Vec<E> { (0..n).map(|_| crate::test_ext::ext_draw(|| B::rand(rng))).collect() };
    let mkc = |we: Vec<B>, nvv: usize, rng: &mut dyn ark_std::rand::RngCore| -> EvalClaim<E> { let pt = rp(nvv, rng); EvalClaim { value: eval_base_at_ext(&we, &pt), point: pt } };

    // ===== SHARED weights (masters/fp8/mats), built ONCE =====
    let mk_wf = |rows: usize, cols: usize, rng: &mut dyn ark_std::rand::RngCore| -> (i32, Vec<B>, Vec<Fp8>) {
        let real: Vec<f64> = (0..rows * cols).map(|_| (f64::rand(rng) - 0.5) * 0.2).collect();
        let mx = real.iter().fold(0.0f64, |a, val| a.max(val.abs()));
        let sc = if mx == 0.0 { 0 } else { (RESCALE_TARGET / mx).log2().floor() as i32 };
        let (mut master, mut fp8) = (Vec::new(), Vec::new());
        for &r in &real { let scaled = r * 2f64.powi(sc); let sign = scaled < 0.0; let mag = (scaled.abs() * 2f64.powi(mf as i32)).round() as u64; master.push(fixed_point_to_field(sign, mag, mf)); let dv = if sign { -(mag as f64) } else { mag as f64 } * 2f64.powi(-(mf as i32)); fp8.push(Fp8::quantize(dv)); }
        (sc, master, fp8)
    };
    let mk_wa = |n_heads: usize, rows: usize, cols: usize, n_r: usize, n_c: usize, rng: &mut dyn ark_std::rand::RngCore|
     -> (i32, Vec<Vec<B>>, Vec<Vec<Fp8>>, Vec<Matrix<B>>) {
        let reals: Vec<Vec<f64>> = (0..n_heads).map(|_| (0..rows * cols).map(|_| (f64::rand(rng) - 0.5) * 0.2).collect()).collect();
        let mx = reals.iter().flatten().fold(0.0f64, |a, val| a.max(val.abs()));
        let sc = if mx == 0.0 { 0 } else { (RESCALE_TARGET / mx).log2().floor() as i32 };
        let (mut masters, mut fp8s, mut mats) = (Vec::new(), Vec::new(), Vec::new());
        for r in &reals { let (mut master, mut fp8) = (Vec::new(), Vec::new()); for &val in r { let scaled = val * 2f64.powi(sc); let sign = scaled < 0.0; let mag = (scaled.abs() * 2f64.powi(mf as i32)).round() as u64; master.push(fixed_point_to_field(sign, mag, mf)); let dv = if sign { -(mag as f64) } else { mag as f64 } * 2f64.powi(-(mf as i32)); fp8.push(Fp8::quantize(dv)); } mats.push(Matrix::new(fp8.iter().map(|q| q.to_field::<B>()).collect(), n_r, n_c)); masters.push(master); fp8s.push(fp8); }
        (sc, masters, fp8s, mats)
    };
    let (s_gate, master_gate, wgate_fp8) = mk_wf(dm, dff, &mut rng);
    let (s_up, master_up, wup_fp8) = mk_wf(dm, dff, &mut rng);
    let (s_down, master_down, wdown_fp8) = mk_wf(dff, dm, &mut rng);
    let (s_wq, master_q, wq_fp8, wq_mats) = mk_wa(nq, dm, dh, nm, nd, &mut rng);
    let (s_wo, master_o, wo_fp8, wo_mats) = mk_wa(nq, dh, dm, nd, nm, &mut rng);
    let (s_wk, master_k, wk_fp8, wk_mats) = mk_wa(nkv, dm, dh, nm, nd, &mut rng);
    let (s_wv, master_v, wv_fp8, wv_mats) = mk_wa(nkv, dm, dh, nm, nd, &mut rng);
    // unembed (shared) + s_unemb.
    let real_u: Vec<f64> = (0..dm * v).map(|_| (f64::rand(&mut rng) - 0.5) * 0.4).collect();
    let mxw = real_u.iter().fold(0.0f64, |a, x| a.max(x.abs()));
    let s_unemb = (256.0 / mxw).log2().floor() as i32;
    let (mut master_unemb, mut w_unemb_fp8) = (vec![B::from(0u64); dm * v], Vec::with_capacity(dm * v));
    for i in 0..dm * v { let scaled = real_u[i] * 2f64.powi(s_unemb); let sign = scaled < 0.0; let mag = (scaled.abs() * 2f64.powi(mf as i32)).round() as u64; master_unemb[i] = fixed_point_to_field(sign, mag, mf); let val = if sign { -(mag as f64) } else { mag as f64 } * 2f64.powi(-(mf as i32)); w_unemb_fp8.push(Fp8::quantize(val)); }
    let w_unemb: Vec<B> = ff(&w_unemb_fp8);
    let w_unemb_mat = m(&w_unemb, nm, nv);
    let w_unemb_t_mat = Matrix::new(transpose_evals(&w_unemb, nm, nv), nv, nm);
    // emb master (shared).
    let real_e: Vec<f64> = (0..voc * dm).map(|_| (f64::rand(&mut rng) - 0.5) * 2.0).collect();
    let emb_master: Vec<B> = real_e.iter().map(|&x| { let sign = x < 0.0; let mag = (x.abs() * 2f64.powi(mf as i32)).round() as u64; fixed_point_to_field(sign, mag, mf) }).collect();

    // shared transposes + SGD weight structs + AttnWeights (dummy commits) for the generator.
    let (wgate_fp8_mat, wup_fp8_mat) = (m(&ff(&wgate_fp8), nm, nf), m(&ff(&wup_fp8), nm, nf));
    let (wgate_t_mat, wup_t_mat, wdown_t_mat) = (Matrix::new(transpose_evals(&ff(&wgate_fp8), nm, nf), nf, nm), Matrix::new(transpose_evals(&ff(&wup_fp8), nm, nf), nf, nm), Matrix::new(transpose_evals(&ff(&wdown_fp8), nf, nm), nm, nf));
    let wo_t_mat: Vec<Matrix<B>> = (0..nq).map(|h| Matrix::new(transpose_evals(&wo_mats[h].evals, nd, nm), nm, nd)).collect();
    let (s_wq_v, s_wo_v, s_wk_v, s_wv_v) = (vec![s_wq; nq], vec![s_wo; nq], vec![s_wk; nkv], vec![s_wv; nkv]);
    let (dummy_p, dummy_c) = MultilinearPcs::<B>::commit(&pcs, &[B::from(0u64), B::from(0u64)], 1);
    let nhv = |n: usize| (usize::BITS - 1 - (n as u32).leading_zeros()) as usize;
    let weights_attn = attnf::AttnWeights {
        wq: attnf::FusedW { heads: &wq_mats, prover: &dummy_p, c: &dummy_c, s: s_wq, n_head_vars: nhv(nq) },
        wo: attnf::FusedW { heads: &wo_mats, prover: &dummy_p, c: &dummy_c, s: s_wo, n_head_vars: nhv(nq) },
        wk: attnf::FusedW { heads: &wk_mats, prover: &dummy_p, c: &dummy_c, s: s_wk, n_head_vars: nhv(nkv) },
        wv: attnf::FusedW { heads: &wv_mats, prover: &dummy_p, c: &dummy_c, s: s_wv, n_head_vars: nhv(nkv) },
    };
    let rope_cfg = RopeConfig::llama_bf16(ns, nd, 0);
    let heads_fp8: Vec<attnf::HeadFp8> = (0..nq).map(|h| attnf::HeadFp8 { wq: &wq_fp8[h], s_wq, wo: &wo_fp8[h], s_wo }).collect();
    let kv_fp8: Vec<attnf::KvFp8> = (0..nkv).map(|g| attnf::KvFp8 { wk: &wk_fp8[g], s_wk, wv: &wv_fp8[g], s_wv }).collect();
    let w_fp8_attn = attnf::AttnFp8Weights { heads: &heads_fp8, kv: &kv_fp8 };
    let w_fp8_mlp = mlpf::MlpFp8Weights { gate: &wgate_fp8, s_gate, up: &wup_fp8, s_up, down: &wdown_fp8, s_down };

    // ===== per-sequence construction (parallel Vecs) =====
    // `tables` is PER SEQUENCE: each sequence's logits have their own dyadic scale.
    struct HeadO { x_final: Vec<B>, x_final_real: Vec<f64>, rms_f: RmsNormParams, nf_mat: Matrix<B>, nf_t_mat: Matrix<B>, grad_nf: Vec<B>, glp_mat: Matrix<B>, logits_real: Vec<B>, exp_int: Vec<i128>, sum_exp_int: Vec<u128>, sum_exp_field: Vec<B>, target: Vec<usize>, grad_w_unemb: Vec<B>, s_w: i32, grad_x_final: Vec<B>, tables: WideExpTables<B> }
    struct EmbO { target_e: Vec<usize>, onehot_e: Vec<B>, onehot_e_t: Matrix<B>, grad_x0_mat: Matrix<B>, grad_emb: Vec<B> }
    let mut heads: Vec<HeadO> = Vec::with_capacity(bsz);
    let mut awits: Vec<attnf::AttnFaithfulWitness> = Vec::with_capacity(bsz);
    let mut mwits: Vec<mlpf::MlpFaithfulWitness> = Vec::with_capacity(bsz);
    let mut lbs: Vec<FaithfulLayerBwd> = Vec::with_capacity(bsz);
    let mut embs: Vec<EmbO> = Vec::with_capacity(bsz);
    for _ in 0..bsz {
        // head.
        let xbf: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
        let x_final: Vec<B> = xbf.iter().map(|q| q.to_field::<B>()).collect();
        let x_final_real: Vec<f64> = xbf.iter().map(|q| q.dequantize()).collect();
        let rms_f = RmsNormParams { n_col: nm, in_frac: bf16_inf(&xbf), r_frac: 16, eps_magnitude: 1, accuracy_bits: 8 };
        let (nf_wide, _) = rmsnorm(&x_final, &x_final_real, &rms_f, s, dm, nm);
        let nf_mat = m(&nf_wide, ns, nm);
        let nf_t_mat = Matrix::new(transpose_evals(&nf_wide, ns, nm), nm, ns);
        let logits_prod = matmul(&nf_mat, &w_unemb_mat);
        let s_w = s_unemb; // undo the fp8 per-tensor scale → real logit (see `run`)
        let inv_sw = pow2::<B>(-s_w);
        let logits_real: Vec<B> = logits_prod.evals.iter().map(|&z| z * inv_sw).collect();
        let (_exp_cfg, tables, exp_int, sum_exp_int) = lm_head_wide_exp(&logits_real, s, v);
        let sum_exp_field: Vec<B> = sum_exp_int.iter().map(|&x| B::from(x as u64)).collect();
        let target: Vec<usize> = (0..s).map(|_| (u16::rand(&mut rng) as usize) % v).collect();
        let two_f = 1i128 << softmax_frac; let inv = pow2::<B>(-(softmax_frac as i32));
        let mut grad_logits = vec![B::from(0u64); s * v];
        for i in 0..s { let dd = sum_exp_int[i] as i128; for j in 0..v { let q = crate::stark::requant_ext::round_div_i128(exp_int[i * v + j] * two_f, dd); let oh = if j == target[i] { B::from(1u64) } else { B::from(0u64) }; grad_logits[i * v + j] = B::from(q as u64) * inv - oh; } }
        let onehot: Vec<B> = (0..s * v).map(|i| if i % v == target[i / v] { B::from(1u64) } else { B::from(0u64) }).collect();
        let glp: Vec<B> = grad_logits.iter().map(|&g| g * inv_sw).collect();
        let glp_mat = m(&glp, ns, nv);
        let mut grad_nf = vec![B::from(0u64); s * dm];
        for i in 0..s { for c in 0..dm { grad_nf[i * dm + c] = (0..v).map(|j| glp[i * v + j] * w_unemb[c * v + j]).sum(); } }
        let grad_x_final = drmsnorm(&grad_nf, &x_final, &x_final_real, &rms_f, s, dm, nm);
        let grad_w_unemb = matmul(&nf_t_mat, &glp_mat).evals;
        heads.push(HeadO { x_final, x_final_real, rms_f, nf_mat, nf_t_mat, grad_nf, glp_mat, logits_real, exp_int, sum_exp_int, sum_exp_field, target, grad_w_unemb, s_w, grad_x_final, tables });
        // layer forward + backward (grad_x3 = this seq's grad_x_final).
        let x2_bf16: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
        let x_attn_bf16: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
        let awit = attnf::forward(&x_attn_bf16, &w_fp8_attn, &rope_cfg, ns, nm, nd, nq, nkv);
        let mwit = mlpf::forward(&x2_bf16, &w_fp8_mlp, ns, nm, nf);
        let lb = FaithfulLayerBwd::new(&awit, &weights_attn, &mwit, &wgate_fp8, s_gate, &wup_fp8, s_up, &wdown_fp8, s_down, &heads.last().unwrap().grad_x_final);
        // embed (grad_x0 = layer input grad).
        let grad_x0 = lb.grad_x.clone();
        // ROUND 11: the scatter's tokens ARE the head's tokens. This fixture
        // used to draw an INDEPENDENT `target_e` here and verify happily —
        // which is the whole finding: nothing tied the two ends together.
        let target_e: Vec<usize> = heads.last().unwrap().target.clone();
        let onehot_e: Vec<B> = (0..s * voc).map(|i| if i % voc == target_e[i / voc] { B::from(1u64) } else { B::from(0u64) }).collect();
        let onehot_e_t = Matrix::new(transpose_evals(&onehot_e, ns, nvoc), nvoc, ns);
        let grad_x0_mat = m(&grad_x0, ns, nm);
        let grad_emb = matmul(&onehot_e_t, &grad_x0_mat).evals;
        embs.push(EmbO { target_e, onehot_e, onehot_e_t, grad_x0_mat, grad_emb });
        awits.push(awit); mwits.push(mwit); lbs.push(lb);
    }

    // ===== summed-grad W' primes (shared) =====
    let sumc = |f: &dyn Fn(usize) -> Vec<B>| -> Vec<B> {
        let cols: Vec<Vec<B>> = (0..bsz).map(f).collect();
        let n = cols[0].len();
        (0..n).map(|k| cols.iter().map(|c| c[k]).sum::<B>()).collect()
    };
    let wprime = |w: &[B], g: &[B]| -> Vec<B> { (0..w.len()).map(|i| w[i] - lr * g[i]).collect() };
    let wq_p: Vec<_> = (0..nq).map(|h| mkc(wprime(&master_q[h], &sumc(&|b| lbs[b].attn.grad_w_q[h].clone())), nm + nd, &mut rng)).collect();
    let wo_p: Vec<_> = (0..nq).map(|h| mkc(wprime(&master_o[h], &sumc(&|b| lbs[b].attn.grad_w_o[h].clone())), nd + nm, &mut rng)).collect();
    let wk_p: Vec<_> = (0..nkv).map(|g| mkc(wprime(&master_k[g], &sumc(&|b| lbs[b].attn.grad_w_k[g].clone())), nm + nd, &mut rng)).collect();
    let wv_p: Vec<_> = (0..nkv).map(|g| mkc(wprime(&master_v[g], &sumc(&|b| lbs[b].attn.grad_w_v[g].clone())), nm + nd, &mut rng)).collect();
    let wgate_p = mkc(wprime(&master_gate, &sumc(&|b| lbs[b].mlp.grad_w_gate.clone())), nm + nf, &mut rng);
    let wup_p = mkc(wprime(&master_up, &sumc(&|b| lbs[b].mlp.grad_w_up.clone())), nm + nf, &mut rng);
    let wdown_p = mkc(wprime(&master_down, &sumc(&|b| lbs[b].mlp.grad_w_down.clone())), nf + nm, &mut rng);
    let wunemb_p = mkc(wprime(&master_unemb, &sumc(&|b| heads[b].grad_w_unemb.clone())), nm + nv, &mut rng);
    let emb_p = mkc(wprime(&emb_master, &sumc(&|b| embs[b].grad_emb.clone())), nvoc + nm, &mut rng);

    // ===== assemble batched witnesses =====
    let attn_sgd: Vec<_> = (0..bsz).map(|b| lbs[b].attn.witness(&awits[b], lr)).collect();
    let mlp_sgd: Vec<_> = (0..bsz).map(|b| lbs[b].mlp.witness(&mwits[b], lr)).collect();
    let gxa: Vec<&[B]> = (0..bsz).map(|b| lbs[b].attn.bw.grad_x.as_slice()).collect();
    let gx2: Vec<&[B]> = (0..bsz).map(|b| lbs[b].grad_x2.as_slice()).collect();
    let gxm: Vec<&[B]> = (0..bsz).map(|b| lbs[b].mlp.grad_x.as_slice()).collect();
    let gx3: Vec<&[B]> = (0..bsz).map(|b| lbs[b].grad_x3.as_slice()).collect();
    let attn_w = AttnFaithfulGqaMasterWeights {
        wq_fp8_mat: &wq_mats, wq_fp8: &wq_fp8, master_q: &master_q, s_wq: &s_wq_v, wo_fp8: &wo_fp8, master_o: &master_o,
        wo_t_mat: &wo_t_mat, s_wo: &s_wo_v, wk_fp8_mat: &wk_mats, wk_fp8: &wk_fp8, master_k: &master_k, s_wk: &s_wk_v,
        wv_fp8_mat: &wv_mats, wv_fp8: &wv_fp8, master_v: &master_v, s_wv: &s_wv_v, master_frac: mf,
    };
    let mlp_w = MlpFaithfulBwdSgdWeights {
        wgate_fp8_mat: &wgate_fp8_mat, wgate_t_mat: &wgate_t_mat, wgate_fp8: &wgate_fp8, master_gate: &master_gate, s_gate,
        wup_fp8_mat: &wup_fp8_mat, wup_t_mat: &wup_t_mat, wup_fp8: &wup_fp8, master_up: &master_up, s_up,
        wdown_fp8: &wdown_fp8, master_down: &master_down, wdown_t_mat: &wdown_t_mat, s_down, master_frac: mf,
    };
    let layer_wit = FaithfulSgdLayerBatchedWitness { n_s_vars: ns, n_model_vars: nm, attn: &attn_sgd, mlp: &mlp_sgd, grad_x_attn: &gxa, grad_x2: &gx2, grad_x_mlp: &gxm, grad_x3: &gx3 };
    let layer_ws = FaithfulSgdLayerWeights { attn: &attn_w, mlp: &mlp_w };
    let layer_prime = FaithfulSgdLayerPrime { wq: &wq_p, wo: &wo_p, wk: &wk_p, wv: &wv_p, wgate: &wgate_p, wup: &wup_p, wdown: &wdown_p };
    let embed_wits: Vec<_> = (0..bsz).map(|b| ModelEmbedScatterWitness { n_s_vars: ns, n_model_vars: nm, n_vocab_vars: nvoc, lr, onehot_t: &embs[b].onehot_e_t, grad_x0: &embs[b].grad_x0_mat, grad_emb: &embs[b].grad_emb }).collect();
    let head_wits: Vec<_> = (0..bsz).map(|b| ModelHeadBwdSgdWitness {
        n_s_vars: ns, n_model_vars: nm, n_vocab_vars: nv, rms: heads[b].rms_f, lr, x_final: &heads[b].x_final, x_final_real: &heads[b].x_final_real,
        nf: &heads[b].nf_mat, nf_t: &heads[b].nf_t_mat, grad_nf: &heads[b].grad_nf, grad_logits_prod: &heads[b].glp_mat, wunemb_fp8_mat: &w_unemb_mat,
        wunemb_t_mat: &w_unemb_t_mat, wunemb_fp8: &w_unemb_fp8, master_unemb: &master_unemb, s_w: heads[b].s_w, master_frac: mf,
        logits_real: &heads[b].logits_real, exp_int: &heads[b].exp_int, sum_exp_int: &heads[b].sum_exp_int, sum_exp_field: &heads[b].sum_exp_field,
        token_ids: &heads[b].target, softmax_frac, tables: &heads[b].tables, grad_w_unemb: &heads[b].grad_w_unemb,
    }).collect();

    // ===== PROVE + VERIFY =====
    let primes_v = [layer_prime];
    // Hoisted so the same witnesses can be reproved for the batched-reveal
    // equivalence gate at the end of this test.
    let lw = [layer_wit];
    let lws = [layer_ws];
    let mut pt = Transcript::new(b"model-faithful-gqa-batched");
    let (claims, mut proof) = prove_model_faithful_gqa_full_sgd_batched_ext(
        &embed_wits, &emb_p, lr, &lw, &lws, &primes_v, &head_wits, &wunemb_p, &mut pt,
    );
    assert_eq!(claims.x_final.len(), bsz);
    assert_eq!(claims.emb_master.value, eval_base_at_ext(&emb_master, &claims.emb_master.point), "E master");
    for b in 0..bsz { assert_eq!(claims.x_final[b].value, eval_base_at_ext(&heads[b].x_final, &claims.x_final[b].point), "x_final seq {b}"); }
    for c in claims.wunemb_master.iter() { assert_eq!(c.value, eval_base_at_ext(&master_unemb, &c.point), "W_unemb master"); }
    for c in claims.layers[0].attn_master_q[0].iter() { assert_eq!(c.value, eval_base_at_ext(&master_q[0], &c.point), "master_q[0]"); }
    for c in claims.layers[0].mlp_masters[2].iter() { assert_eq!(c.value, eval_base_at_ext(&master_down, &c.point), "master_down"); }
    assert_eq!(claims.layers[0].attn_master_q[0].len(), 2 * bsz + 1);

    // verify params (per-seq slices).
    let qfq: Vec<Vec<u32>> = (0..bsz).map(|b| (0..nq).map(|h| awits[b].heads[h].qk_proj_frac_q).collect()).collect();
    let qfk: Vec<Vec<u32>> = (0..bsz).map(|b| (0..nkv).map(|g| awits[b].kv[g].qk_proj_frac_k).collect()).collect();
    let vfr: Vec<Vec<u32>> = (0..bsz).map(|b| (0..nkv).map(|g| awits[b].kv[g].v_proj_frac).collect()).collect();
    let se_int: Vec<Vec<Vec<u128>>> = (0..bsz).map(|b| (0..nq).map(|h| lbs[b].attn.bw.sum_exp_int[h].clone()).collect()).collect();
    let se_field: Vec<Vec<Vec<B>>> = (0..bsz).map(|b| (0..nq).map(|h| lbs[b].attn.bw.sum_exp_field[h].clone()).collect()).collect();
    let mut mlp_table_derivs: Vec<Table<B>> = Vec::with_capacity(bsz);
    for b in 0..bsz {
        let sp: Vec<Bf16> = mwits[b].g_bf16.iter().map(|g| Bf16::quantize(silu_prime_ref(g.dequantize()))).collect();
        let mut idx: Vec<usize> = (0..s * dff).collect();
        idx.sort_by(|&a, &c| mwits[b].g_field[a].into_bigint().cmp(&mwits[b].g_field[c].into_bigint()));
        idx.dedup_by(|&mut a, &mut c| mwits[b].g_field[a] == mwits[b].g_field[c]);
        mlp_table_derivs.push(Table { inputs: idx.iter().map(|&i| mwits[b].g_field[i]).collect(), outputs: idx.iter().map(|&i| sp[i].to_field()).collect() });
    }
    let attn_vps: Vec<_> = (0..bsz).map(|b| AttnFaithfulGqaMasterSgdVerify {
        rms: awits[b].rms, lr, master_frac: mf, s_a_n1: awits[b].s_a_n1, s_wq: &s_wq_v, s_wo: &s_wo_v, s_wk: &s_wk_v, s_wv: &s_wv_v,
        n_s_vars: ns, n_model_vars: nm, n_dim_vars: nd, n_q_heads: nq, n_kv_heads: nkv, frac_wide: awits[b].frac_wide,
        qk_proj_frac_q: &qfq[b], qk_proj_frac_k: &qfk[b], v_proj_frac: &vfr[b],
        rope_cfg: &rope_cfg, sum_exp_int: &se_int[b], sum_exp_field: &se_field[b],
    }).collect();
    let mlp_vps: Vec<_> = (0..bsz).map(|b| MlpFaithfulBwdSgdVerify {
        silu_table: &mwits[b].table, table_deriv: &mlp_table_derivs[b], rms2: mwits[b].rms2, lr, master_frac: mf, s_a_n2: mwits[b].s_a_n2,
        s_a_prod: mwits[b].s_a_prod, s_gate, s_up, s_down, frac_wide: mwits[b].frac_wide, prod_frac: mwits[b].prod_frac, n_s_vars: ns, n_model_vars: nm, n_ff_vars: nf,
    }).collect();
    let layers_vp = [FaithfulSgdLayerBatchedVerify { n_s_vars: ns, n_model_vars: nm, attn: &attn_vps, mlp: &mlp_vps }];
    let head_vps: Vec<_> = (0..bsz).map(|b| ModelHeadBwdSgdVerify { rms: heads[b].rms_f, lr, s_w: heads[b].s_w, master_frac: mf, token_ids: &heads[b].target, sum_exp_int: &heads[b].sum_exp_int, sum_exp_field: &heads[b].sum_exp_field, softmax_frac, tables: &heads[b].tables, n_s_vars: ns, n_model_vars: nm, n_vocab_vars: nv }).collect();
    let embed_vp = ModelEmbedScatterVerify { n_s_vars: ns, n_model_vars: nm, n_vocab_vars: nvoc, lr, token_ids: &embs[0].target_e };
    let oh_refs: Vec<&[usize]> = (0..bsz).map(|b| embs[b].target_e.as_slice()).collect();

    let mut vt = Transcript::new(b"model-faithful-gqa-batched");
    let out = verify_model_faithful_gqa_full_sgd_batched_ext(&embed_vp, &emb_p, lr, &layers_vp, &primes_v, &head_vps, &wunemb_p, &mut vt, &proof).expect("batched whole-model verifies");
    for b in 0..bsz { assert_eq!(out.x_final[b].value, claims.x_final[b].value); }
    assert_eq!(out.emb_master.value, claims.emb_master.value);

    // Tampered E' breaks the shared embedding master.
    let bad_emb = EvalClaim { point: emb_p.point.clone(), value: emb_p.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"model-faithful-gqa-batched");
    let broke = match verify_model_faithful_gqa_full_sgd_batched_ext(&embed_vp, &bad_emb, lr, &layers_vp, &primes_v, &head_vps, &wunemb_p, &mut vt2, &proof) {
        None => true,
        Some(c) => c.emb_master.value != eval_base_at_ext(&emb_master, &c.emb_master.point),
    };
    assert!(broke, "tampered E' must break the batched whole-model SGD step");

    // RT8 TRUNCATED-PROOF ATTACK. Only `attn_reveal` was arity-checked
    // against `bsz`; the three other per-sequence PROOF vectors this
    // verifier indexes — x2_batch, mlp_reveal, x3_batch — were not, and the
    // attention sub-verifier runs to completion FIRST, so the index panic
    // landed deep inside an otherwise-successful verification. Both
    // immediate siblings (`verify_attn_faithful_gqa_bwd_sgd_batched_ext`,
    // `verify_mlp_faithful_bwd_sgd_batched_ext`) guard every per-batch
    // vector, which is what made this one the outlier. The proof is
    // restored after each probe — the equivalence gate below reuses it.
    {
        macro_rules! truncation_refused {
            ($field:ident) => {{
                let saved = std::mem::take(&mut proof.layers[0].$field);
                let mut vt = Transcript::new(b"model-faithful-gqa-batched");
                let got = verify_model_faithful_gqa_full_sgd_batched_ext(
                    &embed_vp, &emb_p, lr, &layers_vp, &primes_v, &head_vps, &wunemb_p, &mut vt, &proof,
                );
                proof.layers[0].$field = saved;
                assert!(
                    got.is_none(),
                    concat!("a batched proof with an EMPTY `", stringify!($field), "` must be REFUSED, not indexed"),
                );
            }};
        }
        truncation_refused!(x2_batch);
        truncation_refused!(mlp_reveal);
        truncation_refused!(x3_batch);
    }

    // ============ Task #6: batched-reveal equivalence gate (production path) ============
    // The 1B path is this faithful+GQA BATCHED prover. Prove it three ways and
    // pin them byte-identical (squeezed post-prove challenge) + verifying:
    //   (1) plain inline, (2) recording (must not perturb), (3) batched-reveal
    // (one precomputed digest batch harvested in prove-order from (2)).
    use crate::resident;

    // (1) plain reference.
    let mut t_plain = Transcript::new(b"model-faithful-gqa-batched");
    let (_pc, _pp) = prove_model_faithful_gqa_full_sgd_batched_ext(&embed_wits, &emb_p, lr, &lw, &lws, &primes_v, &head_wits, &wunemb_p, &mut t_plain);
    let c_plain: B = t_plain.challenge_field_element();

    // (2) recording prove — captures each cast's reveal in prove-order.
    resident::spine::reveal::start_recording();
    let mut t_rec = Transcript::new(b"model-faithful-gqa-batched");
    let (_rc, _rp) = prove_model_faithful_gqa_full_sgd_batched_ext(&embed_wits, &emb_p, lr, &lw, &lws, &primes_v, &head_wits, &wunemb_p, &mut t_rec);
    let recorded = resident::spine::reveal::stop_recording().expect("recording was active");
    let c_rec: B = t_rec.challenge_field_element();
    assert!(!recorded.is_empty(), "harvest captured at least one cast reveal");
    assert_eq!(c_plain, c_rec, "recording pass must not perturb the transcript");

    // (2b) CHEAP WITNESS-WALK harvest — the PRODUCTION mechanism (no double
    // prove). It must emit byte-identical reveals in the identical order as
    // the recording harvest (the correctness anchor for the hand-mirrored walk).
    let walked = harvest_faithful_gqa_full_sgd_batched(&lw, &lws, &head_wits);
    assert_eq!(walked.len(), recorded.len(), "witness-walk harvest cast count must match the prove");
    for (i, (wk, rc)) in walked.iter().zip(&recorded).enumerate() {
        assert_eq!(wk.1, rc.1, "witness-walk cast {i}: n_records must match the prove");
        assert_eq!(wk.0, rc.0, "witness-walk cast {i}: reveal bytes must be byte-identical to the prove");
    }

    // (3) batched prove — install one precomputed batch built FROM THE
    // WITNESS-WALK (the production path), re-prove.
    assert!(!resident::spine::reveal::batch_installed(), "no batch should leak in");
    resident::spine::reveal::install_batch(resident::spine::reveal::batch_from_recorded(&walked));
    let mut t_batch = Transcript::new(b"model-faithful-gqa-batched");
    let (_bc, batch_proof) = prove_model_faithful_gqa_full_sgd_batched_ext(&embed_wits, &emb_p, lr, &lw, &lws, &primes_v, &head_wits, &wunemb_p, &mut t_batch);
    let batch = resident::spine::reveal::take_batch().expect("batch still installed");
    assert!(batch.is_exhausted(), "every harvested cast popped exactly once");
    let c_batch: B = t_batch.challenge_field_element();
    assert_eq!(c_plain, c_batch, "batched-reveal prove must be byte-identical to inline prove");

    // The batched proof must still verify with the ordinary verifier.
    let mut t_bv = Transcript::new(b"model-faithful-gqa-batched");
    verify_model_faithful_gqa_full_sgd_batched_ext(&embed_vp, &emb_p, lr, &layers_vp, &primes_v, &head_vps, &wunemb_p, &mut t_bv, &batch_proof)
        .expect("batched-reveal proof must verify with the ordinary verifier");

    // (4) SELF-INSTALL path — the box lever (ZKML_BATCH_REVEAL). With the flag
    // forced on for this thread, the prover self-harvests+installs its own
    // batch, so a caller does nothing special. Must still be byte-identical +
    // verify. (Per-thread override, not env, so no parallel-test race.)
    resident::spine::reveal::set_batch_reveal_for_thread(true);
    let mut t_self = Transcript::new(b"model-faithful-gqa-batched");
    let (_sc, self_proof) = prove_model_faithful_gqa_full_sgd_batched_ext(&embed_wits, &emb_p, lr, &lw, &lws, &primes_v, &head_wits, &wunemb_p, &mut t_self);
    resident::spine::reveal::clear_batch_reveal_for_thread();
    assert!(!resident::spine::reveal::batch_installed(), "self-install must clear its batch at prove end");
    let c_self: B = t_self.challenge_field_element();
    assert_eq!(c_plain, c_self, "self-install (ZKML_BATCH_REVEAL) prove must be byte-identical to inline prove");
    let mut t_sv = Transcript::new(b"model-faithful-gqa-batched");
    verify_model_faithful_gqa_full_sgd_batched_ext(&embed_vp, &emb_p, lr, &layers_vp, &primes_v, &head_vps, &wunemb_p, &mut t_sv, &self_proof)
        .expect("self-install batched-reveal proof must verify");

    // ============ ZKML_LOGUP_CAST A/B gate (production whole-model path) ============
    // Force the committed-LogUp discharge ON (thread-local, no env race). The
    // COVERED activation operand casts (attn n1, mlp n2+prod — BF16→FP8 rescale)
    // now discharge via committed LogUp; the master wide→fp8 casts + softmax
    // reveals stay reveal (uncovered). The proof carries the discharge KIND per
    // cast so the ORDINARY verifier dispatches and ACCEPTS, and a tampered
    // embedding still rejects. The committed lookup absorbs different transcript
    // bytes than the reveal (a commitment vs. the revealed entries), so the
    // post-prove challenge DIFFERS from the reveal path and downstream FS points
    // legitimately diverge — proof that LogUp actually fired (not a silent reveal
    // fallback). The cast-boundary bit-identity to the reveal path is anchored by
    // cast.rs's `logup_cast_flag_*` unit tests; here we assert the discharge KIND,
    // that the whole proof VERIFIES, is self-consistent, and rejects a tamper.
    use crate::cast::RescaleChainedDischarge;
    // Reference (flag off): the covered casts must be on the reveal path.
    assert!(matches!(proof.layers[0].attn.chains[0].rescale, RescaleChainedDischarge::Reveal(_)), "flag off: attn n1 cast is reveal");
    assert!(matches!(proof.layers[0].mlp.chains[0].prod_operand, RescaleChainedDischarge::Reveal(_)), "flag off: mlp prod cast is reveal");
    assert!(matches!(proof.layers[0].mlp.chains[0].rescale, RescaleChainedDischarge::Reveal(_)), "flag off: mlp n2 cast is reveal");

    crate::cast::set_logup_cast_for_thread(true);
    let mut t_lu = Transcript::new(b"model-faithful-gqa-batched");
    let (lu_claims, lu_proof) = prove_model_faithful_gqa_full_sgd_batched_ext(
        &embed_wits, &emb_p, lr, &lw, &lws, &primes_v, &head_wits, &wunemb_p, &mut t_lu,
    );
    let c_logup: B = t_lu.challenge_field_element();
    assert_ne!(c_plain, c_logup, "ZKML_LOGUP_CAST must change the transcript (LogUp discharge fired, not a silent reveal fallback)");
    // COVERAGE: every covered activation cast (per sequence, all layers) is now
    // LogUp-discharged; the master wide→fp8 casts stay reveal (their proof fields
    // are plain `CastProof`, unchanged type — nothing to route).
    for lp in &lu_proof.layers {
        for ch in &lp.attn.chains {
            assert!(matches!(ch.rescale, RescaleChainedDischarge::LogupFloat(_)), "flag on: attn n1 cast is LogUp-discharged");
        }
        for ch in &lp.mlp.chains {
            assert!(matches!(ch.prod_operand, RescaleChainedDischarge::LogupFloat(_)), "flag on: mlp prod cast is LogUp-discharged");
            assert!(matches!(ch.rescale, RescaleChainedDischarge::LogupFloat(_)), "flag on: mlp n2 cast is LogUp-discharged");
        }
    }
    // The LogUp-discharged proof verifies with the ORDINARY verifier and the
    // returned claims are self-consistent with the prover's.
    let mut t_luv = Transcript::new(b"model-faithful-gqa-batched");
    let lu_out = verify_model_faithful_gqa_full_sgd_batched_ext(&embed_vp, &emb_p, lr, &layers_vp, &primes_v, &head_vps, &wunemb_p, &mut t_luv, &lu_proof)
        .expect("LogUp-discharged whole-model proof must verify with the ordinary verifier");
    for b in 0..bsz {
        assert_eq!(lu_out.x_final[b].value, lu_claims.x_final[b].value, "LogUp: verify x_final matches prove");
        assert_eq!(lu_out.x_final[b].value, eval_base_at_ext(&heads[b].x_final, &lu_out.x_final[b].point), "LogUp: x_final is the true MLE at the (diverged) point");
    }
    assert_eq!(lu_out.emb_master.value, lu_claims.emb_master.value, "LogUp: verify E master matches prove");
    // Tampered E' still rejects under the LogUp discharge.
    let mut t_lub = Transcript::new(b"model-faithful-gqa-batched");
    let lu_broke = match verify_model_faithful_gqa_full_sgd_batched_ext(&embed_vp, &bad_emb, lr, &layers_vp, &primes_v, &head_vps, &wunemb_p, &mut t_lub, &lu_proof) {
        None => true,
        Some(c) => c.emb_master.value != eval_base_at_ext(&emb_master, &c.emb_master.point),
    };
    assert!(lu_broke, "tampered E' must break the LogUp-discharged whole-model SGD step");
    crate::cast::clear_logup_cast_for_thread();
}

#[test]
fn model_faithful_gqa_full_sgd_batched_b1() { run_faithful_gqa_full_sgd_batched(1, 2, 2, 1); }
#[test]
fn model_faithful_gqa_full_sgd_batched_grouped_b2() { run_faithful_gqa_full_sgd_batched(1, 4, 2, 2); }
#[test]
fn model_faithful_gqa_full_sgd_batched_multirow_b3() { run_faithful_gqa_full_sgd_batched(2, 2, 2, 3); }

/// #4 amortization seam: a T-step run's per-step whole-model claims flatten
/// into the prefix-chain reducer's [weight][step][fused] shape and reduce every
/// master claim to the ONE committed master_0 — so the run commits each master
/// ONCE (W commits, not W·T). Builds synthetic but faithful-SHAPED whole-model
/// claims (L=1, nq=2, nkv=1) across T=3 steps with per-step-versioned masters
/// master_t = master_0 − lr·Σ_{s<t} grad_s, drives the amortization prover, and
/// checks every reduced claim lands on master_0. A tampered grad breaks the
/// later-step claims that traverse it.
#[test]
fn faithful_multistep_amortized_commits_each_master_once() {
    use crate::wide::pow2;
    let mut rng = test_rng();
    let (nq, nkv, n_layers) = (2usize, 1usize, 1usize);
    let nvars = 4usize; // uniform tiny master size (the reduction is semantics-agnostic)
    let n = 1usize << nvars;
    let (t_steps, fused) = (3usize, 2usize);
    let lr = pow2::<B>(-10);
    let dummy = || EvalClaim { point: vec![], value: crate::goldilocks::lift(B::from(0u64)) };

    // Canonical flatten order: embed + [q0,q1,o0,o1,k0,v0,gate,up,down] + unembed.
    let per_layer = nq + nq + nkv + nkv + 3;
    let w_count = 1 + n_layers * per_layer + 1;
    let master0: Vec<Vec<B>> = (0..w_count).map(|_| (0..n).map(|_| B::rand(&mut rng)).collect()).collect();
    let grads: Vec<Vec<Vec<B>>> =
        (0..w_count).map(|_| (0..t_steps).map(|_| (0..n).map(|_| B::rand(&mut rng)).collect()).collect()).collect();
    let master_ver = |w: usize, t: usize| -> Vec<B> {
        (0..n).map(|i| master0[w][i] - lr * (0..t).fold(B::from(0u64), |s, gi| s + grads[w][gi][i])).collect()
    };

    // Build each step's whole-model claims. RNG is threaded so points are distinct.
    let mut step_claims: Vec<ModelFaithfulGqaFullSgdClaims> = Vec::with_capacity(t_steps);
    for t in 0..t_steps {
        // fused list for weight w at step t: `nf` claims about master_t at random points.
        let mut w_lists: Vec<Vec<EvalClaim<E>>> = Vec::with_capacity(w_count);
        for w in 0..w_count {
            let nf = if w == 0 { 1 } else { fused }; // embed is a single fused claim
            let mt = master_ver(w, t);
            let list = (0..nf)
                .map(|_| {
                    let p: Vec<E> = (0..nvars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
                    EvalClaim { value: eval_base_at_ext(&mt, &p), point: p }
                })
                .collect();
            w_lists.push(list);
        }
        let layer = FaithfulSgdLayerClaims {
            grad_x3: dummy(), a: dummy(), x2: dummy(), p: vec![],
            attn_master_q: vec![w_lists[1].clone(), w_lists[2].clone()],
            attn_master_o: vec![w_lists[3].clone(), w_lists[4].clone()],
            attn_master_k: vec![w_lists[5].clone()],
            attn_master_v: vec![w_lists[6].clone()],
            mlp_masters: [w_lists[7].clone(), w_lists[8].clone(), w_lists[9].clone()],
        };
        step_claims.push(ModelFaithfulGqaFullSgdClaims {
            emb_master: w_lists[0][0].clone(),
            layers: vec![layer],
            x_final: dummy(),
            wunemb_master: w_lists[10].clone(),
        });
    }
    // Sanity: flatten yields exactly w_count weights in canonical order.
    assert_eq!(flatten_faithful_master_claims(&step_claims[0]).len(), w_count);

    let grad_refs: Vec<Vec<&[B]>> = grads.iter().map(|wg| wg.iter().map(|g| g.as_slice()).collect()).collect();
    let mut pt = Transcript::new(b"faithful-multistep-amortized");
    let (m0, proof) = prove_model_faithful_multistep_amortized_ext(&step_claims, &grad_refs, lr, &mut pt);
    let mut vt = Transcript::new(b"faithful-multistep-amortized");
    let v_m0 = verify_model_faithful_multistep_amortized_ext(&step_claims, w_count, lr, &mut vt, &proof).expect("verify");

    // Every (weight, step, fused) claim reduces to the ONE committed master_0.
    for w in 0..w_count {
        for t in 0..v_m0[w].len() {
            for f in 0..v_m0[w][t].len() {
                assert_eq!(m0[w][t][f].value, v_m0[w][t][f].value);
                assert_eq!(
                    v_m0[w][t][f].value,
                    eval_base_at_ext(&master0[w], &v_m0[w][t][f].point),
                    "w{w} step{t} fused{f} → master_0"
                );
            }
        }
    }
    // Tamper weight 3's step-1 grad link → a step-2 claim that traverses it breaks;
    // a step-0 claim (empty prefix) does not.
    let mut bad = proof;
    bad.chain.weights[3][2][0].steps[1].grad_w_at += crate::goldilocks::lift(B::from(1u64));
    let mut bvt = Transcript::new(b"faithful-multistep-amortized");
    let bad_m0 = verify_model_faithful_multistep_amortized_ext(&step_claims, w_count, lr, &mut bvt, &bad).expect("runs");
    assert_ne!(bad_m0[3][2][0].value, eval_base_at_ext(&master0[3], &bad_m0[3][2][0].point), "tampered grad breaks step-2 claim");
    assert_eq!(bad_m0[3][0][0].value, eval_base_at_ext(&master0[3], &bad_m0[3][0][0].point), "step-0 claim (empty prefix) unaffected");
}
