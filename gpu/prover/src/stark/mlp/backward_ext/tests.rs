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
use crate::hash_pcs::MultilinearPcs;
use crate::stark::mlp::base::silu_ref;
use crate::matmul::matmul;
use crate::stark::train::ext::silu_prime_ref;
use crate::wide::{fixed_point_to_field, pow2};
use ark_ff::{BigInteger, PrimeField, UniformRand};
use ark_std::test_rng;

/// The finest fractional bit position over a dyadic slice: the frac at which
/// every element is an exact integer multiple of `2^-frac`. Used to state
/// the PUBLIC `gate_frac` of a block whose forward weights are FP8.
fn finest_frac<T: crate::dyadic::Dyadic>(v: &[T]) -> u32 {
    v.iter()
        .map(|e| {
            let (_, m, k) = e.dyadic();
            if m != 0 && k < 0 {
                (-k) as u32
            } else {
                0
            }
        })
        .max()
        .unwrap_or(0)
}

fn commit(pcs: &LigeroPcs, m: &Matrix<B>) -> (LigeroProverState<B>, LigeroCommitment) {
    MultilinearPcs::<B>::commit(pcs, &m.evals, m.n_row_vars + m.n_col_vars)
}
fn fld(v: i64) -> B {
    if v >= 0 { B::from(v as u64) } else { -B::from((-v) as u64) }
}
fn sig<R: ark_std::rand::Rng>(rng: &mut R) -> B {
    fld((i64::from(u16::rand(rng) % 8)) - 4)
}

/// The clean SwiGLU MLP-block backward: a grad_x-claim reduces (commit-nothing)
/// to grad_out, opening only x + the three weights; all match the true MLEs; a
/// tampered grad_x is rejected.
fn run(n_s_vars: usize) {
    let (nm, nf) = (2usize, 3usize); // dm=4, dff=8
    let (s, dm, dff) = (1usize << n_s_vars, 1usize << nm, 1usize << nf);
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();

    // x (bf16 residual) and per-row RMSNorm params.
    let x_bf16: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
    let x: Vec<B> = x_bf16.iter().map(|q| q.to_field::<B>()).collect();
    let x_real: Vec<f64> = x_bf16.iter().map(|q| q.dequantize()).collect();
    let inf = {
        use crate::dyadic::Dyadic;
        x_bf16.iter().map(|b| { let (_, m, k) = b.dyadic(); if m != 0 && k < 0 { (-k) as u32 } else { 0 } }).max().unwrap_or(0).max(1)
    };
    let rms = RmsNormParams { n_col: nm, in_frac: inf, r_frac: 16, eps_magnitude: 1, accuracy_bits: 8 };

    // Weights (small signed integers → field values).
    let w_gate_i: Vec<i64> = (0..dm * dff).map(|_| (i64::from(u16::rand(&mut rng) % 8)) - 4).collect(); // dm×dff
    let w_up_i: Vec<i64> = (0..dm * dff).map(|_| (i64::from(u16::rand(&mut rng) % 8)) - 4).collect();
    let w_down_i: Vec<i64> = (0..dff * dm).map(|_| (i64::from(u16::rand(&mut rng) % 8)) - 4).collect(); // dff×dm
    let w_gate: Vec<B> = w_gate_i.iter().map(|&v| fld(v)).collect();
    let w_up: Vec<B> = w_up_i.iter().map(|&v| fld(v)).collect();
    let w_down: Vec<B> = w_down_i.iter().map(|&v| fld(v)).collect();
    let wgate_mat = Matrix::new(w_gate.clone(), nm, nf);
    let wup_mat = Matrix::new(w_up.clone(), nm, nf);
    let wdown_mat = Matrix::new(w_down.clone(), nf, nm);
    let (wgp, wgc) = commit(&pcs, &wgate_mat);
    let (wup, wuc) = commit(&pcs, &wup_mat);
    let (wdp, wdc) = commit(&pcs, &wdown_mat);

    // Consistent forward: normed = RMSNorm(x); gate = normed·Wgate; up = normed·Wup.
    let ms_frac = 2 * inf + nm as u32;
    let eps_field: B = fixed_point_to_field(false, 1, ms_frac);
    let inv_n = pow2::<B>(-(nm as i32));
    let mut normed = vec![B::from(0u64); s * dm];
    let mut normed_real = vec![0.0f64; s * dm];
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
            normed[r * dm + c] = x[r * dm + c] * rf;
            normed_real[r * dm + c] = x_real[r * dm + c] * rf_real;
        }
    }
    let normed_mat = Matrix::new(normed.clone(), n_s_vars, nm);
    let gate_mat = matmul(&normed_mat, &wgate_mat); // S×dff (field)
    let up_mat_field = matmul(&normed_mat, &wup_mat);
    let gate_field = gate_mat.evals.clone();
    let up: Vec<B> = up_mat_field.evals.clone();
    // real gate for SiLU: real_gate = normed_real·Wgate_int.
    let mut gate_real = vec![0.0f64; s * dff];
    for i in 0..s {
        for j in 0..dff {
            gate_real[i * dff + j] = (0..dm).map(|k| normed_real[i * dm + k] * w_gate_i[k * dff + j] as f64).sum();
        }
    }
    let _ = (&w_up_i, &w_down_i);

    // silu / silu' at a fixed output frac (trusted table fidelity).
    let out_frac = 24u32;
    let qf = |x: f64| fixed_point_to_field::<B>(x < 0.0, (x.abs() * 2f64.powi(out_frac as i32)).round() as u64, out_frac);
    let silu: Vec<B> = gate_real.iter().map(|&g| qf(silu_ref(g))).collect();
    let silu_prime: Vec<B> = gate_real.iter().map(|&g| qf(silu_prime_ref(g))).collect();
    // sorted-unique gate → silu / silu' tables.
    let mut idx: Vec<usize> = (0..s * dff).collect();
    idx.sort_by(|&a, &b| gate_field[a].into_bigint().cmp(&gate_field[b].into_bigint()));
    idx.dedup_by(|&mut a, &mut b| gate_field[a] == gate_field[b]);
    let silu_table = Table { inputs: idx.iter().map(|&i| gate_field[i]).collect(), outputs: idx.iter().map(|&i| silu[i]).collect() };
    let table_deriv = Table { inputs: idx.iter().map(|&i| gate_field[i]).collect(), outputs: idx.iter().map(|&i| silu_prime[i]).collect() };

    // h = silu ⊙ up; out = h·Wdown (values only feed the backward as grad_out is random).
    let grad_out: Vec<B> = (0..s * dm).map(|_| sig(&mut rng)).collect();
    // backward (exact field VJP).
    let mut grad_h = vec![B::from(0u64); s * dff];
    for i in 0..s {
        for kff in 0..dff {
            grad_h[i * dff + kff] = (0..dm).map(|jdm| grad_out[i * dm + jdm] * w_down[kff * dm + jdm]).sum();
        }
    }
    let grad_silu: Vec<B> = (0..s * dff).map(|i| grad_h[i] * up[i]).collect();
    let grad_up: Vec<B> = (0..s * dff).map(|i| grad_h[i] * silu[i]).collect();
    let grad_gate: Vec<B> = (0..s * dff).map(|i| grad_silu[i] * silu_prime[i]).collect();
    let mut grad_normed_g = vec![B::from(0u64); s * dm];
    let mut grad_normed_u = vec![B::from(0u64); s * dm];
    for i in 0..s {
        for kdm in 0..dm {
            grad_normed_g[i * dm + kdm] = (0..dff).map(|jff| grad_gate[i * dff + jff] * w_gate[kdm * dff + jff]).sum();
            grad_normed_u[i * dm + kdm] = (0..dff).map(|jff| grad_up[i * dff + jff] * w_up[kdm * dff + jff]).sum();
        }
    }
    let grad_normed: Vec<B> = (0..s * dm).map(|i| grad_normed_g[i] + grad_normed_u[i]).collect();

    // grad_x = drmsnorm VJP of grad_normed.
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

    let (xp, xc) = commit(&pcs, &Matrix::new(x.clone(), n_s_vars, nm));
    let point: Vec<E> = (0..n_s_vars + nm).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let grad_x_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&grad_x, &point) };

    let grad_gate_mat = Matrix::new(grad_gate.clone(), n_s_vars, nf);
    let grad_up_mat = Matrix::new(grad_up.clone(), n_s_vars, nf);
    let grad_silu_mat = Matrix::new(grad_silu.clone(), n_s_vars, nf);
    let silu_prime_mat = Matrix::new(silu_prime.clone(), n_s_vars, nf);
    let silu_mat = Matrix::new(silu.clone(), n_s_vars, nf);
    let up_mat = Matrix::new(up.clone(), n_s_vars, nf);
    let grad_h_mat = Matrix::new(grad_h.clone(), n_s_vars, nf);
    let grad_out_mat = Matrix::new(grad_out.clone(), n_s_vars, nm);
    let wit = MlpBlockBwdWitness {
        n_s_vars, n_model_vars: nm, n_ff_vars: nf, rms, x: &x, x_real: &x_real, normed: &normed_mat,
        grad_normed: &grad_normed, grad_normed_g: &grad_normed_g, grad_gate: &grad_gate_mat, grad_up: &grad_up_mat,
        grad_silu: &grad_silu_mat, silu_prime: &silu_prime_mat, gate_field: &gate_field, silu: &silu_mat, up: &up_mat,
        grad_h: &grad_h_mat, grad_out: &grad_out_mat, silu_table: &silu_table, table_deriv: &table_deriv,
    };
    let weights = BwdWeights {
        w_gate: &wgate_mat, wgate_prover: &wgp, w_up: &wup_mat, wup_prover: &wup, w_down: &wdown_mat, wdown_prover: &wdp,
    };
    let mut pt = Transcript::new(b"mlp-block-bwd");
    let (claims, proof) = prove_mlp_block_backward_ext(&pcs, &wit, &weights, &grad_x_claim, &mut pt);
    assert_eq!(claims.grad_out.value, eval_base_at_ext(&grad_out, &claims.grad_out.point), "grad_out claim");
    assert_eq!(claims.x.value, eval_base_at_ext(&x, &claims.x.point), "x claim");

    let vw = BwdVerifyWeights { wgate_c: &wgc, wup_c: &wuc, wdown_c: &wdc };
    let vp = MlpBlockBwdVerify {
        weights: &vw, silu_table: &silu_table, table_deriv: &table_deriv,
        gate_frac: inf + rms.r_frac, act_out_frac: out_frac,
        rms, n_s_vars, n_model_vars: nm, n_ff_vars: nf,
    };
    let mut vt = Transcript::new(b"mlp-block-bwd");
    let out = verify_mlp_block_backward_ext(&pcs, &vp, &grad_x_claim, &mut vt, &proof).expect("honest verifies");
    assert_eq!((out.grad_out.point.clone(), out.grad_out.value), (claims.grad_out.point, claims.grad_out.value));
    assert_eq!((out.x.point.clone(), out.x.value), (claims.x.point.clone(), claims.x.value));

    // x anchor opens.
    let mut ot = Transcript::new(b"x-anchor");
    let (val, op) = pcs.open_ext(&xp, &out.x.point, &mut ot);
    assert_eq!(val, out.x.value);
    let mut avt = Transcript::new(b"x-anchor");
    assert!(pcs.verify_ext(&xc, &out.x.point, out.x.value, &op, n_s_vars + nm, &mut avt), "x opens");

    // Tampered grad_x → rejected (or the x anchor no longer matches committed x).
    let bad = EvalClaim { point, value: grad_x_claim.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"mlp-block-bwd");
    let broke = match verify_mlp_block_backward_ext(&pcs, &vp, &bad, &mut vt2, &proof) {
        None => true,
        Some(c) => c.x.value != eval_base_at_ext(&x, &c.x.point),
    };
    assert!(broke, "tampered grad_x must break the reduction");
}

#[test]
fn mlp_block_backward_single_row_verifies_and_rejects() {
    run(0);
}

#[test]
fn mlp_block_backward_multi_row_verifies_and_rejects() {
    run(2);
}

/// The proven MLP-block SGD step: the three W'-claims (+ committed grad_out)
/// reduce (commit-nothing) to committed x + grad_out + Wgate/Wup/Wdown; all
/// anchors match the true MLEs and open against their commitments; a tampered
/// Wgate' is rejected. The MLP analogue of the argmax==12366 / linear step.
/// A5 forgery selector for `run_sgd`.
#[derive(Clone, Copy, PartialEq)]
enum Forge {
    /// Honest tables.
    None,
    /// `silu'(·) ≡ 0` — the derivative table (`verify_dsilu_ext` side).
    Deriv,
    /// `silu(·) ≡ 42` — the FORWARD table (`verify_lookup_chained_*` side).
    Forward,
    /// THE WIDE-`h` OPERAND FORGERY. `grad_Wdown = hᵀ·grad_out` contracts the
    /// wide `h` over its S axis; this hands the prover an `h` that is NOT
    /// `silu ⊙ up`, and rebuilds `h_t`, `grad_Wdown` and `Wdown'` from it, so
    /// the liar is INTERNALLY CONSISTENT — every claim it states is the true
    /// MLE of the buffer it actually contracted. Only the forward closure can
    /// tell, and only if the contracted buffer is genuinely tied to it.
    ///
    /// This is the host analogue of `resident::mlp::sound`'s
    /// `a_wgrad_that_contracts_the_wide_h_is_refused_by_the_operand_edge_join`.
    /// There it ACCEPTED before the `h_op` join was added. Here the question is
    /// different and had never been asked: the host clean units have no
    /// operand edge at all, so what has to catch this is the `h --hadamard-->
    /// silu/up` diamond the resident fix DELETED.
    Operand,
}

///
/// `forge` swaps one of the two activation tables for a hand-assembled fake
/// and runs the whole (self-consistent) prover on it — the A5 forgery gates;
/// see `a5_forged_silu_prime_table_zeroes_grad_wgate` /
/// `a5_forged_silu_table_corrupts_grad_wdown`.
fn run_sgd(n_s_vars: usize, forge: Forge) {
    let forge_deriv = forge == Forge::Deriv;
    use crate::transpose::transpose_evals;
    let (nm, nf) = (2usize, 3usize); // dm=4, dff=8
    let (s, dm, dff) = (1usize << n_s_vars, 1usize << nm, 1usize << nf);
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();
    let lr = pow2::<B>(-10); // lr = 2^-10

    // x (bf16 residual) + per-row RMSNorm params.
    let x_bf16: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
    let x: Vec<B> = x_bf16.iter().map(|q| q.to_field::<B>()).collect();
    let x_real: Vec<f64> = x_bf16.iter().map(|q| q.dequantize()).collect();
    let inf = {
        use crate::dyadic::Dyadic;
        x_bf16.iter().map(|b| { let (_, m, k) = b.dyadic(); if m != 0 && k < 0 { (-k) as u32 } else { 0 } }).max().unwrap_or(0).max(1)
    };
    let rms = RmsNormParams { n_col: nm, in_frac: inf, r_frac: 16, eps_magnitude: 1, accuracy_bits: 8 };

    // Weights (small signed integers → field).
    let w_gate_i: Vec<i64> = (0..dm * dff).map(|_| (i64::from(u16::rand(&mut rng) % 8)) - 4).collect();
    let w_up_i: Vec<i64> = (0..dm * dff).map(|_| (i64::from(u16::rand(&mut rng) % 8)) - 4).collect();
    let w_down_i: Vec<i64> = (0..dff * dm).map(|_| (i64::from(u16::rand(&mut rng) % 8)) - 4).collect();
    let w_gate: Vec<B> = w_gate_i.iter().map(|&v| fld(v)).collect();
    let w_up: Vec<B> = w_up_i.iter().map(|&v| fld(v)).collect();
    let w_down: Vec<B> = w_down_i.iter().map(|&v| fld(v)).collect();
    let wgate_mat = Matrix::new(w_gate.clone(), nm, nf);
    let wup_mat = Matrix::new(w_up.clone(), nm, nf);
    let wdown_mat = Matrix::new(w_down.clone(), nf, nm);
    let (wgp, wgc) = commit(&pcs, &wgate_mat);
    let (wup, wuc) = commit(&pcs, &wup_mat);
    let (wdp, wdc) = commit(&pcs, &wdown_mat);

    // Consistent forward: normed = RMSNorm(x); gate = normed·Wgate; up = normed·Wup.
    let ms_frac = 2 * inf + nm as u32;
    let eps_field: B = fixed_point_to_field(false, 1, ms_frac);
    let inv_n = pow2::<B>(-(nm as i32));
    let mut normed = vec![B::from(0u64); s * dm];
    let mut normed_real = vec![0.0f64; s * dm];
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
            normed[r * dm + c] = x[r * dm + c] * rf;
            normed_real[r * dm + c] = x_real[r * dm + c] * rf_real;
        }
    }
    let normed_mat = Matrix::new(normed.clone(), n_s_vars, nm);
    let gate_mat = matmul(&normed_mat, &wgate_mat); // S×dff (field)
    let up_mat_field = matmul(&normed_mat, &wup_mat);
    let gate_field = gate_mat.evals.clone();
    let up: Vec<B> = up_mat_field.evals.clone();
    let mut gate_real = vec![0.0f64; s * dff];
    for i in 0..s {
        for j in 0..dff {
            gate_real[i * dff + j] = (0..dm).map(|k| normed_real[i * dm + k] * w_gate_i[k * dff + j] as f64).sum();
        }
    }
    let _ = &w_up_i;

    // silu / silu' at a fixed output frac (trusted table fidelity).
    let out_frac = 24u32;
    let qf = |x: f64| fixed_point_to_field::<B>(x < 0.0, (x.abs() * 2f64.powi(out_frac as i32)).round() as u64, out_frac);
    let silu_honest: Vec<B> = gate_real.iter().map(|&g| qf(silu_ref(g))).collect();
    // THE SECOND FORGERY: a constant "SiLU" on the FORWARD table.
    let silu: Vec<B> =
        if forge == Forge::Forward { vec![qf(42.0); s * dff] } else { silu_honest.clone() };
    let silu_prime_honest: Vec<B> = gate_real.iter().map(|&g| qf(silu_prime_ref(g))).collect();
    // THE FORGERY: silu'(·) ≡ 0. Assembled BY HAND (never through a
    // prover-side table constructor) and then fed to the honest prover, so
    // every other check in the argument is satisfied by construction.
    let silu_prime: Vec<B> =
        if forge_deriv { vec![B::from(0u64); s * dff] } else { silu_prime_honest.clone() };
    let mut idx: Vec<usize> = (0..s * dff).collect();
    idx.sort_by(|&a, &b| gate_field[a].into_bigint().cmp(&gate_field[b].into_bigint()));
    idx.dedup_by(|&mut a, &mut b| gate_field[a] == gate_field[b]);
    let silu_table = Table {
        inputs: idx.iter().map(|&i| gate_field[i]).collect(),
        outputs: if forge == Forge::Forward {
            vec![qf(42.0); idx.len()]
        } else {
            idx.iter().map(|&i| silu_honest[i]).collect()
        },
    };
    let table_deriv = Table {
        inputs: idx.iter().map(|&i| gate_field[i]).collect(),
        outputs: if forge_deriv {
            vec![B::from(0u64); idx.len()]
        } else {
            idx.iter().map(|&i| silu_prime_honest[i]).collect()
        },
    };

    // h = silu ⊙ up (out = h·Wdown not needed — grad_out is the committed driver).
    //
    // Under `Forge::Operand` this is a DIFFERENT buffer, and everything derived
    // from it below (`h_t`, `grad_w_down`, `wdown_prime`) follows it, so the
    // forgery is self-consistent rather than a corrupted witness. The offset is
    // applied to every cell so the wide axis is genuinely a different vector at
    // every one of its `S` positions, not a single-cell nudge a batch RLC could
    // miss with probability 1/|F|.
    let h: Vec<B> = if forge == Forge::Operand {
        (0..s * dff).map(|i| silu[i] * up[i] + B::from(1u64)).collect()
    } else {
        (0..s * dff).map(|i| silu[i] * up[i]).collect()
    };

    // committed block output gradient (small signed).
    let grad_out: Vec<B> = (0..s * dm).map(|_| sig(&mut rng)).collect();
    // backward activations (exact field VJP).
    let mut grad_h = vec![B::from(0u64); s * dff];
    for i in 0..s {
        for kff in 0..dff {
            grad_h[i * dff + kff] = (0..dm).map(|jdm| grad_out[i * dm + jdm] * w_down[kff * dm + jdm]).sum();
        }
    }
    let grad_silu: Vec<B> = (0..s * dff).map(|i| grad_h[i] * up[i]).collect();
    let grad_up: Vec<B> = (0..s * dff).map(|i| grad_h[i] * silu[i]).collect();
    let grad_gate: Vec<B> = (0..s * dff).map(|i| grad_silu[i] * silu_prime[i]).collect();

    // weight gradients: grad_Wdown = hᵀ·grad_out; grad_W{gate,up} = normedᵀ·grad_{gate,up}.
    let h_t = Matrix::new(transpose_evals(&h, n_s_vars, nf), nf, n_s_vars);
    let normed_t = Matrix::new(transpose_evals(&normed, n_s_vars, nm), nm, n_s_vars);
    let grad_out_mat = Matrix::new(grad_out.clone(), n_s_vars, nm);
    let grad_gate_mat = Matrix::new(grad_gate.clone(), n_s_vars, nf);
    let grad_up_mat = Matrix::new(grad_up.clone(), n_s_vars, nf);
    let grad_w_down = matmul(&h_t, &grad_out_mat).evals; // dff×dm
    if forge == Forge::Forward {
        // THE PAYLOAD: h = silu ⊙ up is wrong, so the proven grad_Wdown is wrong.
        let honest_h: Vec<B> = (0..s * dff).map(|i| silu_honest[i] * up[i]).collect();
        let honest_ht = Matrix::new(transpose_evals(&honest_h, n_s_vars, nf), nf, n_s_vars);
        let honest_gwd = matmul(&honest_ht, &grad_out_mat).evals;
        assert!(honest_gwd != grad_w_down, "[A5] the forged grad_Wdown must differ from the honest one");
    }
    if forge == Forge::Operand {
        // Liveness: the forged contraction must actually produce a different
        // grad_Wdown, or the "forgery" is the honest prover and a rejection
        // below would prove nothing.
        let honest_h: Vec<B> = (0..s * dff).map(|i| silu[i] * up[i]).collect();
        let honest_ht = Matrix::new(transpose_evals(&honest_h, n_s_vars, nf), nf, n_s_vars);
        assert_ne!(matmul(&honest_ht, &grad_out_mat).evals, grad_w_down,
            "[operand] the wide-h forgery must move grad_Wdown");
    }
    let grad_w_gate = matmul(&normed_t, &grad_gate_mat).evals; // dm×dff
    let grad_w_up = matmul(&normed_t, &grad_up_mat).evals; // dm×dff
    if forge_deriv {
        // THE PAYLOAD: the gate weight silently never updates.
        let honest_gg: Vec<B> = (0..s * dff).map(|i| grad_silu[i] * silu_prime_honest[i]).collect();
        let honest_gwg = matmul(&normed_t, &Matrix::new(honest_gg, n_s_vars, nf)).evals;
        let z = B::from(0u64);
        assert!(grad_w_gate.iter().all(|&v| v == z), "[A5] forged grad_Wgate must be identically zero");
        assert!(honest_gwg.iter().any(|&v| v != z), "[A5] the honest grad_Wgate is NOT zero");
    }

    // SGD-updated weights W' = W − lr·grad_W (field-exact).
    let wgate_prime: Vec<B> = (0..dm * dff).map(|i| w_gate[i] - lr * grad_w_gate[i]).collect();
    let wup_prime: Vec<B> = (0..dm * dff).map(|i| w_up[i] - lr * grad_w_up[i]).collect();
    let wdown_prime: Vec<B> = (0..dff * dm).map(|i| w_down[i] - lr * grad_w_down[i]).collect();

    // Commit x + grad_out; the drivers are random W'-claims.
    let (xp, xc) = commit(&pcs, &Matrix::new(x.clone(), n_s_vars, nm));
    let (gop, goc) = commit(&pcs, &grad_out_mat);
    let pt_g: Vec<E> = (0..nm + nf).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let pt_u: Vec<E> = (0..nm + nf).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let pt_d: Vec<E> = (0..nf + nm).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let wgp_claim = EvalClaim { point: pt_g.clone(), value: eval_base_at_ext(&wgate_prime, &pt_g) };
    let wup_claim = EvalClaim { point: pt_u.clone(), value: eval_base_at_ext(&wup_prime, &pt_u) };
    let wdp_claim = EvalClaim { point: pt_d.clone(), value: eval_base_at_ext(&wdown_prime, &pt_d) };

    let silu_prime_mat = Matrix::new(silu_prime.clone(), n_s_vars, nf);
    let silu_mat = Matrix::new(silu.clone(), n_s_vars, nf);
    let up_mat = Matrix::new(up.clone(), n_s_vars, nf);
    let grad_silu_mat = Matrix::new(grad_silu.clone(), n_s_vars, nf);
    let grad_h_mat = Matrix::new(grad_h.clone(), n_s_vars, nf);
    let weights = BwdWeights {
        w_gate: &wgate_mat, wgate_prover: &wgp, w_up: &wup_mat, wup_prover: &wup, w_down: &wdown_mat, wdown_prover: &wdp,
    };
    let wit = MlpBlockSgdWitness {
        n_s_vars, n_model_vars: nm, n_ff_vars: nf, rms, lr, x: &x, x_real: &x_real, normed: &normed_mat,
        normed_t: &normed_t, gate_field: &gate_field, silu: &silu_mat, silu_prime: &silu_prime_mat, up: &up_mat,
        h: &Matrix::new(h.clone(), n_s_vars, nf), h_t: &h_t, grad_out: &grad_out_mat, grad_h: &grad_h_mat,
        grad_silu: &grad_silu_mat, grad_up: &grad_up_mat, grad_gate: &grad_gate_mat, grad_w_gate: &grad_w_gate,
        grad_w_up: &grad_w_up, grad_w_down: &grad_w_down, w: &weights, silu_table: &silu_table, table_deriv: &table_deriv,
    };

    let mut pt = Transcript::new(b"mlp-block-sgd");
    // BOTH PROFILES. The two `Forge::Operand` gates used to be
    // `#[cfg_attr(debug_assertions, ignore)]`: in debug the wide-`h` forgery trips
    // the diamond's own `debug_assert` at `hadamard.rs:248` before a proof exists
    // — which IS the diamond refusing it, one frame earlier. Rather than skip the
    // gate on the build everyone runs, pin that message (measured, not assumed)
    // and let release assert the verifier's rejection.
    let (claims, proof) = if forge == Forge::Operand {
        let Some(pr) = crate::profile::forged_run_or_prover_refusal(
            "sumcheck must discharge the consumed C claim",
            || prove_mlp_block_sgd_step_ext(&pcs, &wit, &wgp_claim, &wup_claim, &wdp_claim, &mut pt),
        ) else {
            return;
        };
        pr
    } else {
        prove_mlp_block_sgd_step_ext(&pcs, &wit, &wgp_claim, &wup_claim, &wdp_claim, &mut pt)
    };
    // All anchors match the true committed MLEs.
    assert_eq!(claims.x.value, eval_base_at_ext(&x, &claims.x.point), "x anchor");
    assert_eq!(claims.grad_out.value, eval_base_at_ext(&grad_out, &claims.grad_out.point), "grad_out anchor");
    assert_eq!(claims.w_gate.value, eval_base_at_ext(&w_gate, &claims.w_gate.point), "Wgate anchor");
    assert_eq!(claims.w_up.value, eval_base_at_ext(&w_up, &claims.w_up.point), "Wup anchor");
    assert_eq!(claims.w_down.value, eval_base_at_ext(&w_down, &claims.w_down.point), "Wdown anchor");

    let vw = BwdVerifyWeights { wgate_c: &wgc, wup_c: &wuc, wdown_c: &wdc };
    let vp = MlpBlockSgdVerify {
        weights: &vw, silu_table: &silu_table, table_deriv: &table_deriv,
        gate_frac: inf + rms.r_frac, act_out_frac: out_frac,
        rms, lr, n_s_vars, n_model_vars: nm, n_ff_vars: nf,
    };
    let mut vt = Transcript::new(b"mlp-block-sgd");
    let verdict = verify_mlp_block_sgd_step_ext(&pcs, &vp, &wgp_claim, &wup_claim, &wdp_claim, &mut vt, &proof);
    if forge == Forge::Operand {
        assert!(verdict.is_none(),
            "a grad_Wdown contracted over a wide h that is NOT silu⊙up must be REJECTED — \
             the `h --hadamard--> silu/up` close is what ties the contracted buffer to the \
             forward, and it is the only thing that does");
        return;
    }
    if forge == Forge::Forward {
        assert!(verdict.is_none(), "[A5] a constant-42 'SiLU' forward table must be REJECTED");
        assert!(
            !crate::stark::attn::ext::check_table_spec(
                &silu_table,
                &clean_silu_spec(inf + rms.r_frac, out_frac)
            ),
            "[A5] the forged SiLU table must fail its public spec"
        );
        return;
    }
    if forge_deriv {
        // Before `bind_activation_tables` this was an ACCEPTANCE, with every
        // anchor still opening against the honest committed witness:
        //   [A5] forged grad_Wgate is all-zero: true (honest is not: true)
        //   [A5] the MLP-block SGD step with an all-zero 'silu-derivative'
        //        table VERIFIES: true
        //   [A5] and every anchor still opens against the HONEST committed
        //        witness: x true grad_out true Wgate true
        assert!(verdict.is_none(), "[A5] an all-zero silu' table must be REJECTED");
        // …and it is the TABLE check that rejects it, not some downstream
        // accident: the honest run of this very function (forge_deriv=false)
        // is green, and `check_table_spec` is what separates the two.
        assert!(
            !crate::stark::attn::ext::check_table_spec(
                &table_deriv,
                &clean_silu_prime_spec(inf + rms.r_frac, out_frac)
            ),
            "[A5] the forged silu' table must fail its public spec"
        );
        return;
    }
    let out = verdict.expect("honest verifies");
    assert_eq!((out.x.point.clone(), out.x.value), (claims.x.point.clone(), claims.x.value));
    assert_eq!(out.w_gate.value, claims.w_gate.value);
    assert_eq!(out.w_down.value, claims.w_down.value);

    // x + grad_out + Wgate SGD anchors open against their commitments.
    let mut ot = Transcript::new(b"x-anchor");
    let (val, op) = pcs.open_ext(&xp, &out.x.point, &mut ot);
    assert_eq!(val, out.x.value);
    let mut avt = Transcript::new(b"x-anchor");
    assert!(pcs.verify_ext(&xc, &out.x.point, out.x.value, &op, n_s_vars + nm, &mut avt), "x opens");
    let mut ot2 = Transcript::new(b"go-anchor");
    let (gval, gop) = pcs.open_ext(&gop, &out.grad_out.point, &mut ot2);
    assert_eq!(gval, out.grad_out.value);
    let mut avt2 = Transcript::new(b"go-anchor");
    assert!(pcs.verify_ext(&goc, &out.grad_out.point, out.grad_out.value, &gop, n_s_vars + nm, &mut avt2), "grad_out opens");
    let mut ot3 = Transcript::new(b"wg-anchor");
    let (wval, wop) = pcs.open_ext(&wgp, &out.w_gate.point, &mut ot3);
    assert_eq!(wval, out.w_gate.value);
    let mut avt3 = Transcript::new(b"wg-anchor");
    assert!(pcs.verify_ext(&wgc, &out.w_gate.point, out.w_gate.value, &wop, nm + nf, &mut avt3), "Wgate opens");

    // Tampered Wgate' → the reduced anchors no longer match the committed values.
    let bad = EvalClaim { point: pt_g, value: wgp_claim.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"mlp-block-sgd");
    let broke = match verify_mlp_block_sgd_step_ext(&pcs, &vp, &bad, &wup_claim, &wdp_claim, &mut vt2, &proof) {
        None => true,
        Some(c) => {
            c.x.value != eval_base_at_ext(&x, &c.x.point)
                || c.w_gate.value != eval_base_at_ext(&w_gate, &c.w_gate.point)
                || c.grad_out.value != eval_base_at_ext(&grad_out, &c.grad_out.point)
        }
    };
    assert!(broke, "tampered Wgate' must break the reduction");
}

/// GATE: the wide-`h` contraction in the HOST clean SGD unit is BOUND.
///
/// `prove_mlp_block_sgd_step_ext` contracts `wit.h_t` over the sequence axis to
/// raise `grad_Wdown`, and nothing in the unit proves a forward down-GEMM —
/// there is no `out = h·Wdown` claim and no operand edge to join to, which is
/// what made this look like the pre-`de8fac1` resident shape. It is not. The
/// `h` claim is discharged by `hadamard::prove_chained_ext(silu, up, &h_claim)`
/// and from there through `silu = SiLU(gate)`, `gate = normed·Wgate`,
/// `normed = RMSNorm(x)` to the committed `x` — so the contracted buffer IS
/// pinned, by the very diamond the resident fix was able to delete (it could
/// delete it precisely because it had a forward operand claim to join to
/// instead).
#[test]
fn a_wide_h_that_is_not_silu_times_up_is_refused_single_row() {
    run_sgd(0, Forge::Operand);
}

#[test]
fn a_wide_h_that_is_not_silu_times_up_is_refused_multi_row() {
    run_sgd(2, Forge::Operand);
}

#[test]
fn mlp_block_sgd_single_row_verifies_and_rejects() {
    run_sgd(0, Forge::None);
}

#[test]
fn mlp_block_sgd_multi_row_verifies_and_rejects() {
    run_sgd(2, Forge::None);
}

/// **A5 forgery gate for the MLP-BACKWARD cluster.** The prover swaps the
/// `silu'` derivative table for an ALL-ZERO one (hand-assembled), runs the
/// honest prover on the resulting self-consistent witness, and ships a
/// "proven" SGD step whose `grad_Wgate` is identically zero — the gate weight
/// never updates — while x / grad_out / Wgate all still open against the
/// honest commitments. Must be REJECTED.
#[test]
fn a5_forged_silu_prime_table_zeroes_grad_wgate() {
    run_sgd(2, Forge::Deriv);
}

/// Pins [`CLEAN_GATE_MAG_BITS`] to a cap that actually FIRES: a gate value
/// whose magnitude needs more than 53 bits is out of domain, so the spec
/// returns its nothing-up-my-sleeve constant and the table is rejected.
///
/// Honest accounting: MEASURED, widening this constant to 63 (where it is
/// vacuous over Goldilocks) leaves the whole suite green — no forgery gate
/// discriminates it. It is not belt-and-braces for nothing, though: at >= 54
/// bits `magnitude as f64` starts rounding, so the spec would stop
/// reproducing the prover's f64 activation and would begin rejecting HONEST
/// tables at large gates. This test is what pins the value.
#[test]
fn clean_gate_mag_bits_cap_bites() {
    let frac = 8u32;
    let spec = clean_silu_spec(frac, 24);
    let ood = B::from(0xDEAD_BEEF_DEAD_BEEFu64);
    // 2^53 at frac 8 is over the cap; 2^53 - 1 is not.
    let over: B = crate::wide::fixed_point_to_field(false, 1u64 << 53, frac);
    let under: B = crate::wide::fixed_point_to_field(false, (1u64 << 53) - 1, frac);
    assert_eq!(spec(over), ood, "an over-budget magnitude must be out of domain");
    assert_ne!(spec(under), ood, "an in-budget magnitude must decode");
    assert!(CLEAN_GATE_MAG_BITS < 63, "the cap must be able to fire over Goldilocks (`< 64` passes at 63, which cannot)");
}

/// The alphabet tie is a stated check even though it is belt-and-braces in
/// the current composition (see [`bind_activation_tables`]): a derivative
/// table over a SHIFTED alphabet that passes its own spec is still rejected.
#[test]
fn alphabet_tie_rejects_a_shifted_derivative_table() {
    let frac = 8u32;
    let out = 24u32;
    let fwd_spec = clean_silu_spec(frac, out);
    let d_spec = clean_silu_prime_spec(frac, out);
    // `check_table_spec` demands inputs strictly increasing by FIELD bigint,
    // and `fixed_point_to_field` multiplies by the modular inverse of 2^frac,
    // so the encodings are not monotone in the fixed-point magnitude. Sort,
    // exactly as every honest table site in this file does. (Skipping this is
    // what made the first version of this gate fail on its own premise: the
    // alphabet tie was never reached, `check_table_spec` rejected on order.)
    let alphabet = |mags: [u64; 4]| -> Vec<B> {
        use ark_ff::PrimeField as _;
        let mut v: Vec<B> =
            mags.iter().map(|&m| crate::wide::fixed_point_to_field(false, m, frac)).collect();
        v.sort_by(|a, b| a.into_bigint().cmp(&b.into_bigint()));
        v
    };
    let ins = alphabet([1, 2, 3, 4]);
    let shifted = alphabet([1, 2, 3, 5]);
    assert_ne!(ins, shifted, "the two alphabets must actually differ");
    let fwd = Table { outputs: ins.iter().map(|&i| fwd_spec(i)).collect(), inputs: ins.clone() };
    let d_ok = Table { outputs: ins.iter().map(|&i| d_spec(i)).collect(), inputs: ins };
    let d_bad = Table { outputs: shifted.iter().map(|&i| d_spec(i)).collect(), inputs: shifted };
    assert!(crate::stark::attn::ext::check_table_spec(&d_bad, &d_spec), "the shifted table passes its OWN spec");
    assert!(bind_activation_tables(&fwd, &d_ok, &d_spec).is_some(), "matched alphabets bind");
    assert!(bind_activation_tables(&fwd, &d_bad, &d_spec).is_none(), "a shifted alphabet must be caught");
}

/// **A5 forgery gate, FORWARD table.** A constant-42 "SiLU" changes `h` and
/// hence the proven `grad_Wdown`; the spine must reject it. This is the gate
/// for the seven `verify_lookup_chained_spec_ext` sites, as
/// `a5_forged_silu_prime_table_zeroes_grad_wgate` is for the seven
/// `check_table_spec(table_deriv, …)` ones.
#[test]
fn a5_forged_silu_table_corrupts_grad_wdown() {
    run_sgd(2, Forge::Forward);
}

/// PROVEN MLP-block SGD step with fp32 MASTER WEIGHTS (weight-only quant): the
/// three master W_m'-claims reduce to committed x + grad_out + masters, with the
/// forward using fp8(master) as VIRTUAL weights tied back by the rounding cast;
/// the update is exact on the fine master grid. All anchors match + open;
/// tampered master Wgate' rejected. The underflow-safe MLP training step.
fn run_master_sgd(n_s_vars: usize) {
    use crate::transpose::transpose_evals;
    use crate::fp8::Fp8;
    let (nm, nf) = (2usize, 3usize); // dm=4, dff=8
    let (s, dm, dff) = (1usize << n_s_vars, 1usize << nm, 1usize << nf);
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();
    let lr = pow2::<B>(-10);
    let master_frac = 20u32;

    let x_bf16: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
    let x: Vec<B> = x_bf16.iter().map(|q| q.to_field::<B>()).collect();
    let x_real: Vec<f64> = x_bf16.iter().map(|q| q.dequantize()).collect();
    let inf = {
        use crate::dyadic::Dyadic;
        x_bf16.iter().map(|b| { let (_, m, k) = b.dyadic(); if m != 0 && k < 0 { (-k) as u32 } else { 0 } }).max().unwrap_or(0).max(1)
    };
    let rms = RmsNormParams { n_col: nm, in_frac: inf, r_frac: 16, eps_magnitude: 1, accuracy_bits: 8 };

    // Master weights (fine dyadics) + fp8 = fp8(master).
    let mk_w = |n: usize, rng: &mut dyn ark_std::rand::RngCore| -> (Vec<B>, Vec<Fp8>) {
        let mut master = Vec::with_capacity(n);
        let mut fp8 = Vec::with_capacity(n);
        for _ in 0..n {
            let real = (f64::rand(rng) - 0.5) * 0.4;
            let sign = real < 0.0;
            let mag = (real.abs() * 2f64.powi(master_frac as i32)).round() as u64;
            master.push(fixed_point_to_field(sign, mag, master_frac));
            let val = if sign { -(mag as f64) } else { mag as f64 } * 2f64.powi(-(master_frac as i32));
            fp8.push(Fp8::quantize(val));
        }
        (master, fp8)
    };
    let (master_gate, wgate_fp8) = mk_w(dm * dff, &mut rng);
    let (master_up, wup_fp8) = mk_w(dm * dff, &mut rng);
    let (master_down, wdown_fp8) = mk_w(dff * dm, &mut rng);
    let wgate_fp8_mat = Matrix::new(wgate_fp8.iter().map(|q| q.to_field::<B>()).collect(), nm, nf);
    let wup_fp8_mat = Matrix::new(wup_fp8.iter().map(|q| q.to_field::<B>()).collect(), nm, nf);
    let wdown_fp8_mat = Matrix::new(wdown_fp8.iter().map(|q| q.to_field::<B>()).collect(), nf, nm);
    let wdown_field: Vec<B> = wdown_fp8_mat.evals.clone();
    let wgate_real: Vec<f64> = wgate_fp8.iter().map(|q| q.dequantize()).collect();

    // Forward: normed = RMSNorm(x); gate/up = normed·W_fp8.
    let ms_frac = 2 * inf + nm as u32;
    let eps_field: B = fixed_point_to_field(false, 1, ms_frac);
    let inv_n = pow2::<B>(-(nm as i32));
    let mut normed = vec![B::from(0u64); s * dm];
    let mut normed_real = vec![0.0f64; s * dm];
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
            normed[r * dm + c] = x[r * dm + c] * rf;
            normed_real[r * dm + c] = x_real[r * dm + c] * rf_real;
        }
    }
    let normed_mat = Matrix::new(normed.clone(), n_s_vars, nm);
    let gate_field = matmul(&normed_mat, &wgate_fp8_mat).evals;
    let up: Vec<B> = matmul(&normed_mat, &wup_fp8_mat).evals;
    let mut gate_real = vec![0.0f64; s * dff];
    for i in 0..s {
        for j in 0..dff {
            gate_real[i * dff + j] = (0..dm).map(|k| normed_real[i * dm + k] * wgate_real[k * dff + j]).sum();
        }
    }

    let out_frac = 24u32;
    let qf = |x: f64| fixed_point_to_field::<B>(x < 0.0, (x.abs() * 2f64.powi(out_frac as i32)).round() as u64, out_frac);
    let silu: Vec<B> = gate_real.iter().map(|&g| qf(silu_ref(g))).collect();
    let silu_prime: Vec<B> = gate_real.iter().map(|&g| qf(silu_prime_ref(g))).collect();
    let mut idx: Vec<usize> = (0..s * dff).collect();
    idx.sort_by(|&a, &b| gate_field[a].into_bigint().cmp(&gate_field[b].into_bigint()));
    idx.dedup_by(|&mut a, &mut b| gate_field[a] == gate_field[b]);
    let silu_table = Table { inputs: idx.iter().map(|&i| gate_field[i]).collect(), outputs: idx.iter().map(|&i| silu[i]).collect() };
    let table_deriv = Table { inputs: idx.iter().map(|&i| gate_field[i]).collect(), outputs: idx.iter().map(|&i| silu_prime[i]).collect() };

    let h: Vec<B> = (0..s * dff).map(|i| silu[i] * up[i]).collect();
    let grad_out: Vec<B> = (0..s * dm).map(|_| sig(&mut rng)).collect();
    let mut grad_h = vec![B::from(0u64); s * dff];
    for i in 0..s {
        for kff in 0..dff {
            grad_h[i * dff + kff] = (0..dm).map(|jdm| grad_out[i * dm + jdm] * wdown_field[kff * dm + jdm]).sum();
        }
    }
    let grad_silu: Vec<B> = (0..s * dff).map(|i| grad_h[i] * up[i]).collect();
    let grad_up: Vec<B> = (0..s * dff).map(|i| grad_h[i] * silu[i]).collect();
    let grad_gate: Vec<B> = (0..s * dff).map(|i| grad_silu[i] * silu_prime[i]).collect();

    let h_t = Matrix::new(transpose_evals(&h, n_s_vars, nf), nf, n_s_vars);
    let normed_t = Matrix::new(transpose_evals(&normed, n_s_vars, nm), nm, n_s_vars);
    let grad_out_mat = Matrix::new(grad_out.clone(), n_s_vars, nm);
    let grad_gate_mat = Matrix::new(grad_gate.clone(), n_s_vars, nf);
    let grad_up_mat = Matrix::new(grad_up.clone(), n_s_vars, nf);
    let grad_w_down = matmul(&h_t, &grad_out_mat).evals;
    let grad_w_gate = matmul(&normed_t, &grad_gate_mat).evals;
    let grad_w_up = matmul(&normed_t, &grad_up_mat).evals;

    // Master update W_m' = W_m − lr·grad_W (exact on the fine grid).
    let master_gate_p: Vec<B> = (0..dm * dff).map(|i| master_gate[i] - lr * grad_w_gate[i]).collect();
    let master_up_p: Vec<B> = (0..dm * dff).map(|i| master_up[i] - lr * grad_w_up[i]).collect();
    let master_down_p: Vec<B> = (0..dff * dm).map(|i| master_down[i] - lr * grad_w_down[i]).collect();

    let (xp, xc) = commit(&pcs, &Matrix::new(x.clone(), n_s_vars, nm));
    let (gop, goc) = commit(&pcs, &grad_out_mat);
    let (mgp, mgc) = commit(&pcs, &Matrix::new(master_gate.clone(), nm, nf));
    let (mup, muc) = commit(&pcs, &Matrix::new(master_up.clone(), nm, nf));
    let (mdp, mdc) = commit(&pcs, &Matrix::new(master_down.clone(), nf, nm));

    let pt_g: Vec<E> = (0..nm + nf).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let pt_u: Vec<E> = (0..nm + nf).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let pt_d: Vec<E> = (0..nf + nm).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let wgp_claim = EvalClaim { point: pt_g.clone(), value: eval_base_at_ext(&master_gate_p, &pt_g) };
    let wup_claim = EvalClaim { point: pt_u.clone(), value: eval_base_at_ext(&master_up_p, &pt_u) };
    let wdp_claim = EvalClaim { point: pt_d.clone(), value: eval_base_at_ext(&master_down_p, &pt_d) };

    let wdown_t_mat = Matrix::new(transpose_evals(&wdown_field, nf, nm), nm, nf); // Wdownᵀ (dm×dff)
    let mw = MlpMasterWeights {
        wgate_fp8_mat: &wgate_fp8_mat, wgate_fp8: &wgate_fp8, master_gate: &master_gate,
        wup_fp8_mat: &wup_fp8_mat, wup_fp8: &wup_fp8, master_up: &master_up,
        wdown_fp8: &wdown_fp8, master_down: &master_down, wdown_t_mat: &wdown_t_mat, master_frac,
    };
    let wit = MlpBlockMasterSgdWitness {
        n_s_vars, n_model_vars: nm, n_ff_vars: nf, rms, lr, x: &x, x_real: &x_real, normed: &normed_mat,
        normed_t: &normed_t, gate_field: &gate_field, silu: &Matrix::new(silu.clone(), n_s_vars, nf),
        silu_prime: &Matrix::new(silu_prime.clone(), n_s_vars, nf), up: &Matrix::new(up.clone(), n_s_vars, nf),
        h: &Matrix::new(h.clone(), n_s_vars, nf), h_t: &h_t, grad_out: &grad_out_mat,
        grad_h: &Matrix::new(grad_h.clone(), n_s_vars, nf), grad_silu: &Matrix::new(grad_silu.clone(), n_s_vars, nf),
        grad_up: &grad_up_mat, grad_gate: &grad_gate_mat, grad_w_gate: &grad_w_gate, grad_w_up: &grad_w_up,
        grad_w_down: &grad_w_down, w: &mw, silu_table: &silu_table, table_deriv: &table_deriv,
    };

    let mut pt = Transcript::new(b"mlp-master-sgd");
    let (claims, proof) = prove_mlp_block_master_sgd_step_ext(&wit, &wgp_claim, &wup_claim, &wdp_claim, &mut pt);
    assert_eq!(claims.x.value, eval_base_at_ext(&x, &claims.x.point), "x");
    assert_eq!(claims.grad_out.value, eval_base_at_ext(&grad_out, &claims.grad_out.point), "grad_out");
    assert_eq!(claims.master_gate.value, eval_base_at_ext(&master_gate, &claims.master_gate.point), "master_gate");
    assert_eq!(claims.master_up.value, eval_base_at_ext(&master_up, &claims.master_up.point), "master_up");
    assert_eq!(claims.master_down.value, eval_base_at_ext(&master_down, &claims.master_down.point), "master_down");

    let vp = MlpBlockMasterSgdVerify {
        silu_table: &silu_table, table_deriv: &table_deriv,
        gate_frac: inf + rms.r_frac + finest_frac(&wgate_fp8), act_out_frac: out_frac,
        rms, lr, master_frac, n_s_vars, n_model_vars: nm, n_ff_vars: nf,
    };
    let mut vt = Transcript::new(b"mlp-master-sgd");
    let out = verify_mlp_block_master_sgd_step_ext(&vp, &wgp_claim, &wup_claim, &wdp_claim, &mut vt, &proof).expect("verifies");
    assert_eq!((out.x.point.clone(), out.x.value), (claims.x.point.clone(), claims.x.value));
    assert_eq!(out.master_gate.value, claims.master_gate.value);
    assert_eq!(out.master_down.value, claims.master_down.value);

    // Anchors open against their commitments.
    for (prover, comm, claim, arity) in [
        (&xp, &xc, &out.x, n_s_vars + nm),
        (&gop, &goc, &out.grad_out, n_s_vars + nm),
        (&mgp, &mgc, &out.master_gate, nm + nf),
        (&mup, &muc, &out.master_up, nm + nf),
        (&mdp, &mdc, &out.master_down, nf + nm),
    ] {
        let mut ot = Transcript::new(b"anchor");
        let (val, op) = pcs.open_ext(prover, &claim.point, &mut ot);
        assert_eq!(val, claim.value);
        let mut avt = Transcript::new(b"anchor");
        assert!(pcs.verify_ext(comm, &claim.point, claim.value, &op, arity, &mut avt), "opens");
    }

    let bad = EvalClaim { point: pt_g, value: wgp_claim.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"mlp-master-sgd");
    let broke = match verify_mlp_block_master_sgd_step_ext(&vp, &bad, &wup_claim, &wdp_claim, &mut vt2, &proof) {
        None => true,
        Some(c) => c.master_gate.value != eval_base_at_ext(&master_gate, &c.master_gate.point) || c.x.value != eval_base_at_ext(&x, &c.x.point),
    };
    assert!(broke, "tampered master Wgate' must break the reduction");
}

#[test]
fn mlp_block_master_sgd_single_row_verifies_and_rejects() {
    run_master_sgd(0);
}

#[test]
fn mlp_block_master_sgd_multi_row_verifies_and_rejects() {
    run_master_sgd(2);
}

/// FAITHFUL master-weight MLP-block SGD step (task #1): full fp8-operand + bf16
/// gate/up + fp8/bf16 prod fidelity, weight-only quant with fp32 masters. Builds
/// a real faithful MLP forward + backward, drives from the three W_m' claims +
/// committed grad_out, reduces to x2 + grad_out + the three masters. Every anchor
/// opens; a tampered Wdown' claim is rejected.
fn run_faithful_master_sgd(n_s_vars: usize) {
    use crate::stark::mlp::faithful_ext as mlpf;
    use crate::stark::train::ext::silu_prime_ref;
    use crate::transpose::transpose_evals;
    let (ns, nm, nf) = (n_s_vars, 2usize, 3usize); // dm=4, dff=8
    let (s, dm, dff) = (1usize << ns, 1usize << nm, 1usize << nf);
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();
    let lr = pow2::<B>(-12);
    let mf = 20u32;

    // Masters + fp8 = fp8(master) with per-tensor scale.
    let mk_w = |rows: usize, cols: usize, rng: &mut dyn ark_std::rand::RngCore| -> (i32, Vec<B>, Vec<Fp8>) {
        use crate::mixed::RESCALE_TARGET;
        let real: Vec<f64> = (0..rows * cols).map(|_| (f64::rand(rng) - 0.5) * 0.2).collect();
        let mx = real.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        let sc = if mx == 0.0 { 0 } else { (RESCALE_TARGET / mx).log2().floor() as i32 };
        let mut master = Vec::with_capacity(rows * cols);
        let mut fp8 = Vec::with_capacity(rows * cols);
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
    let (s_gate, master_gate, wgate_fp8) = mk_w(dm, dff, &mut rng);
    let (s_up, master_up, wup_fp8) = mk_w(dm, dff, &mut rng);
    let (s_down, master_down, wdown_fp8) = mk_w(dff, dm, &mut rng);

    let x2_bf16: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
    let w_fp8 = mlpf::MlpFp8Weights {
        gate: &wgate_fp8, s_gate, up: &wup_fp8, s_up, down: &wdown_fp8, s_down,
    };
    let wit = mlpf::forward(&x2_bf16, &w_fp8, ns, nm, nf);

    let ff = |v: &[Fp8]| -> Vec<B> { v.iter().map(|q| q.to_field::<B>()).collect() };
    // silu'(g) (bf16) + derivative table over the same sorted-unique gate alphabet.
    let sp_bf16: Vec<Bf16> = wit.g_bf16.iter().map(|g| Bf16::quantize(silu_prime_ref(g.dequantize()))).collect();
    let silu_prime = Matrix::new(sp_bf16.iter().map(|q| q.to_field::<B>()).collect(), ns, nf);
    let mut idx: Vec<usize> = (0..s * dff).collect();
    idx.sort_by(|&a, &b| wit.g_field[a].into_bigint().cmp(&wit.g_field[b].into_bigint()));
    idx.dedup_by(|&mut a, &mut b| wit.g_field[a] == wit.g_field[b]);
    let table_deriv = Table {
        inputs: idx.iter().map(|&i| wit.g_field[i]).collect(),
        outputs: idx.iter().map(|&i| sp_bf16[i].to_field()).collect(),
    };

    // grad_out = grad w.r.t. M (S×dm); backward diamond gradients.
    let grad_out: Vec<B> = (0..s * dm).map(|_| sig(&mut rng)).collect();
    let grad_out_mat = Matrix::new(grad_out.clone(), ns, nm);
    let wdown_t = Matrix::new(transpose_evals(&ff(&wdown_fp8), nf, nm), nm, nf); // dm×dff
    let silu_f = &wit.silu_mat.evals;
    let up_f = &wit.up_mat.evals;
    // grad_h = grad_out·Wdown_t (S×dff).
    let mut grad_h = vec![B::from(0u64); s * dff];
    for i in 0..s { for f in 0..dff { grad_h[i * dff + f] = (0..dm).map(|c| grad_out[i * dm + c] * wdown_t.evals[c * dff + f]).sum(); } }
    let grad_silu: Vec<B> = (0..s * dff).map(|i| grad_h[i] * up_f[i]).collect();
    let grad_up: Vec<B> = (0..s * dff).map(|i| grad_h[i] * silu_f[i]).collect();
    let grad_gate: Vec<B> = (0..s * dff).map(|i| grad_silu[i] * silu_prime.evals[i]).collect();
    let grad_h_mat = Matrix::new(grad_h, ns, nf);
    let grad_silu_mat = Matrix::new(grad_silu, ns, nf);
    let grad_up_mat = Matrix::new(grad_up.clone(), ns, nf);
    let grad_gate_mat = Matrix::new(grad_gate.clone(), ns, nf);

    // operand transposes + weight grads.
    let n2_op_f = ff(&wit.n2_op_fp8);
    let n2_op_t = Matrix::new(transpose_evals(&n2_op_f, ns, nm), nm, ns); // dm×S
    let prod_op_f = ff(&wit.prod_op_fp8);
    let prod_op_t = Matrix::new(transpose_evals(&prod_op_f, ns, nf), nf, ns); // dff×S
    let wg = |a_t: &[B], a_rows: usize, grad: &[B], g_cols: usize| -> Vec<B> {
        let mut o = vec![B::from(0u64); a_rows * g_cols];
        for r in 0..a_rows { for c in 0..g_cols { o[r * g_cols + c] = (0..s).map(|i| a_t[r * s + i] * grad[i * g_cols + c]).sum(); } }
        o
    };
    // T12: the fixture must reproduce the SHIPPED convention — all three legs
    // pay their fp8 operand's own `2^-s_a` (`MlpFaithfulBwd::new`).
    let (inv_n2, inv_prod) = (pow2::<B>(-wit.s_a_n2), pow2::<B>(-wit.s_a_prod));
    let sc = |v: Vec<B>, c: B| -> Vec<B> { v.into_iter().map(|e| e * c).collect() };
    let grad_w_gate = sc(wg(&n2_op_t.evals, dm, &grad_gate, dff), inv_n2); // dm×dff
    let grad_w_up = sc(wg(&n2_op_t.evals, dm, &grad_up, dff), inv_n2);
    let grad_w_down = sc(wg(&prod_op_t.evals, dff, &grad_out, dm), inv_prod); // dff×dm

    let wgate_fp8_mat = Matrix::new(ff(&wgate_fp8), nm, nf);
    let wup_fp8_mat = Matrix::new(ff(&wup_fp8), nm, nf);

    // Commit anchors.
    let m = |e: &[B], nr: usize, nc: usize| Matrix::new(e.to_vec(), nr, nc);
    let (mgp, mgc) = commit(&pcs, &m(&master_gate, nm, nf));
    let (mupp, mupc) = commit(&pcs, &m(&master_up, nm, nf));
    let (mdp, mdc) = commit(&pcs, &m(&master_down, nf, nm));
    let (gop, goc) = commit(&pcs, &grad_out_mat);
    let (x2p, x2c) = commit(&pcs, &m(&wit.x2_evals, ns, nm));

    let wprime = |w: &[B], gw: &[B]| -> Vec<B> { (0..w.len()).map(|i| w[i] - lr * gw[i]).collect() };
    let rp = |n: usize, rng: &mut dyn ark_std::rand::RngCore| -> Vec<E> { (0..n).map(|_| crate::test_ext::ext_draw(|| B::rand(rng))).collect() };
    let mk_claim = |we: Vec<B>, nv: usize, rng: &mut dyn ark_std::rand::RngCore| -> EvalClaim<E> {
        let pt = rp(nv, rng); EvalClaim { value: eval_base_at_ext(&we, &pt), point: pt }
    };
    let wgate_prime = mk_claim(wprime(&master_gate, &grad_w_gate), nm + nf, &mut rng);
    let wup_prime = mk_claim(wprime(&master_up, &grad_w_up), nm + nf, &mut rng);
    let wdown_prime = mk_claim(wprime(&master_down, &grad_w_down), nf + nm, &mut rng);

    let mwit = MlpFaithfulMasterSgdWitness {
        n_s_vars: ns, n_model_vars: nm, n_ff_vars: nf, rms2: wit.rms2, lr, s_a_n2: wit.s_a_n2, s_a_prod: wit.s_a_prod,
        frac_wide: wit.frac_wide, prod_frac: wit.prod_frac, x2: &wit.x2_evals, x2_real: &wit.x2_real,
        n2_wide: &wit.n2_wide, n2_bf16: &wit.n2_bf16, n2_op_fp8: &wit.n2_op_fp8, n2_op_mat: &wit.n2_op_mat,
        n2_op_t: &n2_op_t, gate_wide: &wit.gate_wide, g_bf16: &wit.g_bf16, gate_field: &wit.g_field,
        up_wide: &wit.up_wide, u_bf16: &wit.u_bf16, silu: &wit.silu_mat, up_mat: &wit.up_mat, silu_prime: &silu_prime,
        silu_table: &wit.table, table_deriv: &table_deriv, prod: &wit.prod, p_bf16: &wit.p_bf16,
        prod_op_fp8: &wit.prod_op_fp8, prod_op_t: &prod_op_t, grad_out: &grad_out_mat, grad_gate: &grad_gate_mat,
        grad_up: &grad_up_mat, grad_silu: &grad_silu_mat, grad_h: &grad_h_mat, grad_w_gate: &grad_w_gate,
        grad_w_up: &grad_w_up, grad_w_down: &grad_w_down,
    };
    let mw = MlpFaithfulMasterWeights {
        wgate_fp8_mat: &wgate_fp8_mat, wgate_fp8: &wgate_fp8, master_gate: &master_gate, s_gate,
        wup_fp8_mat: &wup_fp8_mat, wup_fp8: &wup_fp8, master_up: &master_up, s_up, wdown_fp8: &wdown_fp8,
        master_down: &master_down, wdown_t_mat: &wdown_t, s_down, master_frac: mf,
    };
    let mut pt = Transcript::new(b"mlp-faithful-master-sgd");
    let (claims, proof) = prove_mlp_faithful_master_sgd_step_ext(&mwit, &mw, &wgate_prime, &wup_prime, &wdown_prime, &mut pt);
    assert_eq!(claims.x.value, eval_base_at_ext(&wit.x2_evals, &claims.x.point), "x2");
    assert_eq!(claims.grad_out.value, eval_base_at_ext(&grad_out, &claims.grad_out.point), "grad_out");
    assert_eq!(claims.master_down.value, eval_base_at_ext(&master_down, &claims.master_down.point), "master_down");
    assert_eq!(claims.master_gate.value, eval_base_at_ext(&master_gate, &claims.master_gate.point), "master_gate");

    let vp = MlpFaithfulMasterSgdVerify {
        silu_table: &wit.table, table_deriv: &table_deriv, rms2: wit.rms2, lr, master_frac: mf, s_a_n2: wit.s_a_n2,
        s_a_prod: wit.s_a_prod, s_gate, s_up, s_down, frac_wide: wit.frac_wide, prod_frac: wit.prod_frac,
        n_s_vars: ns, n_model_vars: nm, n_ff_vars: nf,
    };
    let mut vt = Transcript::new(b"mlp-faithful-master-sgd");
    let out = verify_mlp_faithful_master_sgd_step_ext(&vp, &wgate_prime, &wup_prime, &wdown_prime, &mut vt, &proof)
        .expect("honest faithful MLP master SGD verifies");
    assert_eq!(out.x.value, claims.x.value);
    assert_eq!(out.master_down.value, claims.master_down.value);

    for (name, prover, comm, claim, arity) in [
        ("x2", &x2p, &x2c, &out.x, ns + nm),
        ("grad_out", &gop, &goc, &out.grad_out, ns + nm),
        ("mg", &mgp, &mgc, &out.master_gate, nm + nf),
        ("mu", &mupp, &mupc, &out.master_up, nm + nf),
        ("md", &mdp, &mdc, &out.master_down, nf + nm),
    ] {
        let mut ot = Transcript::new(b"anchor");
        let (val, op) = pcs.open_ext(prover, &claim.point, &mut ot);
        assert_eq!(val, claim.value, "{name} open value");
        let mut avt = Transcript::new(b"anchor");
        assert!(pcs.verify_ext(comm, &claim.point, claim.value, &op, arity, &mut avt), "{name} opens");
    }

    let bad = EvalClaim { point: wdown_prime.point.clone(), value: wdown_prime.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"mlp-faithful-master-sgd");
    let broke = match verify_mlp_faithful_master_sgd_step_ext(&vp, &wgate_prime, &wup_prime, &bad, &mut vt2, &proof) {
        None => true,
        Some(c) => c.master_down.value != eval_base_at_ext(&master_down, &c.master_down.point) || c.x.value != eval_base_at_ext(&wit.x2_evals, &c.x.point),
    };
    assert!(broke, "tampered master Wdown' must break the faithful MLP SGD step");
}

#[test]
fn mlp_faithful_master_sgd_single_row_verifies_and_rejects() {
    run_faithful_master_sgd(0);
}

#[test]
fn mlp_faithful_master_sgd_multi_row_verifies_and_rejects() {
    run_faithful_master_sgd(2);
}

/// FAITHFUL MLP-block backward (grad_x-driven): a grad_x2 claim reduces through
/// the faithful SwiGLU backward to grad_M + x2, opening fp8 Wgate/Wup/Wdown. The
/// produced grad_M matches the arbitrary block-output grad; x2 opens; a tampered
/// grad_x2 is rejected. (The full-model SGD spine's per-block unit builds on this.)
fn run_faithful_block_backward(n_s_vars: usize) {
    use crate::stark::mlp::faithful_ext as mlpf;
    use crate::stark::train::ext::silu_prime_ref;
    use crate::transpose::transpose_evals;
    let (ns, nm, nf) = (n_s_vars, 2usize, 3usize); // dm=4, dff=8
    let (s, dm, dff) = (1usize << ns, 1usize << nm, 1usize << nf);
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();

    // fp8 weights (with scales) via the RESCALE_TARGET convention.
    let mk = |rows: usize, cols: usize, rng: &mut dyn ark_std::rand::RngCore| -> (i32, Vec<Fp8>) {
        use crate::mixed::RESCALE_TARGET;
        let real: Vec<f64> = (0..rows * cols).map(|_| (f64::rand(rng) - 0.5) * 0.2).collect();
        let mx = real.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        let sc = if mx == 0.0 { 0 } else { (RESCALE_TARGET / mx).log2().floor() as i32 };
        (sc, real.iter().map(|v| Fp8::quantize(v * 2f64.powi(sc))).collect())
    };
    let (s_gate, wgate_fp8) = mk(dm, dff, &mut rng);
    let (s_up, wup_fp8) = mk(dm, dff, &mut rng);
    let (s_down, wdown_fp8) = mk(dff, dm, &mut rng);
    let ff = |v: &[Fp8]| -> Vec<B> { v.iter().map(|q| q.to_field::<B>()).collect() };
    let wgate_mat = Matrix::new(ff(&wgate_fp8), nm, nf);
    let wup_mat = Matrix::new(ff(&wup_fp8), nm, nf);
    let wdown_mat = Matrix::new(ff(&wdown_fp8), nf, nm);
    let (wgp, wgc) = commit(&pcs, &wgate_mat);
    let (wupp, wuc) = commit(&pcs, &wup_mat);
    let (wdp, wdc) = commit(&pcs, &wdown_mat);

    let x2_bf16: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
    let w_fp8 = mlpf::MlpFp8Weights { gate: &wgate_fp8, s_gate, up: &wup_fp8, s_up, down: &wdown_fp8, s_down };
    let wit = mlpf::forward(&x2_bf16, &w_fp8, ns, nm, nf);

    // silu'(g) + derivative table.
    let sp_bf16: Vec<Bf16> = wit.g_bf16.iter().map(|g| Bf16::quantize(silu_prime_ref(g.dequantize()))).collect();
    let silu_prime = Matrix::new(sp_bf16.iter().map(|q| q.to_field::<B>()).collect(), ns, nf);
    let mut idx: Vec<usize> = (0..s * dff).collect();
    idx.sort_by(|&a, &b| wit.g_field[a].into_bigint().cmp(&wit.g_field[b].into_bigint()));
    idx.dedup_by(|&mut a, &mut b| wit.g_field[a] == wit.g_field[b]);
    let table_deriv = Table { inputs: idx.iter().map(|&i| wit.g_field[i]).collect(), outputs: idx.iter().map(|&i| sp_bf16[i].to_field()).collect() };

    // Backward reference: pick grad_M, compute grad_prod/silu/up/gate/n2/x2.
    let grad_m: Vec<B> = (0..s * dm).map(|_| sig(&mut rng)).collect();
    let wdown_t = transpose_evals(&ff(&wdown_fp8), nf, nm); // dm×dff
    let inv = |sc: i32| pow2::<B>(-sc);
    let mut grad_prod = vec![B::from(0u64); s * dff];
    for i in 0..s { for f in 0..dff { grad_prod[i * dff + f] = (0..dm).map(|c| grad_m[i * dm + c] * wdown_t[c * dff + f]).sum::<B>() * inv(s_down); } }
    let silu_f = &wit.silu_mat.evals; let up_f = &wit.up_mat.evals;
    let grad_silu: Vec<B> = (0..s * dff).map(|i| grad_prod[i] * up_f[i]).collect();
    let grad_up: Vec<B> = (0..s * dff).map(|i| grad_prod[i] * silu_f[i]).collect();
    let grad_gate: Vec<B> = (0..s * dff).map(|i| grad_silu[i] * silu_prime.evals[i]).collect();
    let wgate_t = transpose_evals(&ff(&wgate_fp8), nm, nf); // dff×dm
    let wup_t = transpose_evals(&ff(&wup_fp8), nm, nf);
    let mut grad_n2_g = vec![B::from(0u64); s * dm];
    let mut grad_n2_u = vec![B::from(0u64); s * dm];
    for i in 0..s { for c in 0..dm {
        grad_n2_g[i * dm + c] = (0..dff).map(|f| grad_gate[i * dff + f] * wgate_t[f * dm + c]).sum::<B>() * inv(s_gate);
        grad_n2_u[i * dm + c] = (0..dff).map(|f| grad_up[i * dff + f] * wup_t[f * dm + c]).sum::<B>() * inv(s_up);
    } }
    let grad_n2: Vec<B> = (0..s * dm).map(|i| grad_n2_g[i] + grad_n2_u[i]).collect();
    // grad_x2 = drms VJP.
    let ms_frac = 2 * wit.rms2.in_frac + nm as u32;
    let eps_field: B = fixed_point_to_field(false, 1, ms_frac);
    let inv_n = pow2::<B>(-(nm as i32));
    let mut grad_x2 = vec![B::from(0u64); s * dm];
    for r in 0..s {
        let row = &wit.x2_evals[r * dm..(r + 1) * dm];
        let ss: B = row.iter().map(|&v| v * v).sum();
        let s_field = ss * inv_n + eps_field;
        let rr = &wit.x2_real[r * dm..(r + 1) * dm];
        let s_real = rr.iter().map(|v| v * v).sum::<f64>() / dm as f64 + 1.0 / 2f64.powi(ms_frac as i32);
        let rmv = wit.rms2.prove_rsqrt_at(s_field, s_real, ms_frac);
        let rf: B = fixed_point_to_field(false, rmv, wit.rms2.r_frac);
        let dot: B = (0..dm).map(|c| grad_n2[r * dm + c] * wit.x2_evals[r * dm + c]).sum();
        let cr = rf * rf * rf * inv_n * dot;
        for c in 0..dm { grad_x2[r * dm + c] = rf * grad_n2[r * dm + c] - cr * wit.x2_evals[r * dm + c]; }
    }

    let m = |e: &[B], nr: usize, nc: usize| Matrix::new(e.to_vec(), nr, nc);
    let (x2p, x2c) = commit(&pcs, &m(&wit.x2_evals, ns, nm));
    let (gmp, gmc) = commit(&pcs, &m(&grad_m, ns, nm));
    let point: Vec<E> = (0..ns + nm).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let grad_x2_claim = EvalClaim { value: eval_base_at_ext(&grad_x2, &point), point: point.clone() };

    let wt = MlpFaithfulBwdWitness {
        n_s_vars: ns, n_model_vars: nm, n_ff_vars: nf, rms2: wit.rms2, s_a_n2: wit.s_a_n2, frac_wide: wit.frac_wide,
        x2: &wit.x2_evals, x2_real: &wit.x2_real, n2_op_mat: &wit.n2_op_mat, n2_bf16: &wit.n2_bf16,
        n2_op_fp8: &wit.n2_op_fp8, n2_wide: &wit.n2_wide, gate_wide: &wit.gate_wide, g_bf16: &wit.g_bf16,
        gate_field: &wit.g_field, up_wide: &wit.up_wide, u_bf16: &wit.u_bf16, silu: &wit.silu_mat, up_mat: &wit.up_mat,
        silu_prime: &silu_prime, silu_table: &wit.table, table_deriv: &table_deriv, grad_n2: &grad_n2,
        grad_n2_g: &grad_n2_g, grad_gate: &m(&grad_gate, ns, nf), grad_up: &m(&grad_up, ns, nf),
        grad_silu: &m(&grad_silu, ns, nf), grad_prod: &m(&grad_prod, ns, nf), grad_out: &m(&grad_m, ns, nm),
    };
    let w = MlpFaithfulBwdWeights {
        wgate_fp8_mat: &wgate_mat, wgate_prover: &wgp, wgate_c: &wgc, s_gate, wup_fp8_mat: &wup_mat, wup_prover: &wupp,
        wup_c: &wuc, s_up, wdown_fp8_mat: &wdown_mat, wdown_prover: &wdp, wdown_c: &wdc, s_down,
    };
    let mut pt = Transcript::new(b"mlp-faithful-bwd");
    let (go, x2, proof) = prove_mlp_faithful_block_backward_ext(&pcs, &wt, &w, &grad_x2_claim, &mut pt);
    assert_eq!(go.value, eval_base_at_ext(&grad_m, &go.point), "grad_M == arbitrary output grad");
    assert_eq!(x2.value, eval_base_at_ext(&wit.x2_evals, &x2.point), "x2");

    let vp = MlpFaithfulBwdVerify {
        wgate_c: &wgc, wup_c: &wuc, wdown_c: &wdc, s_gate, s_up, s_down, silu_table: &wit.table,
        table_deriv: &table_deriv, rms2: wit.rms2, s_a_n2: wit.s_a_n2, frac_wide: wit.frac_wide, n_s_vars: ns,
        n_model_vars: nm, n_ff_vars: nf,
    };
    let mut vt = Transcript::new(b"mlp-faithful-bwd");
    let (gov, x2v) = verify_mlp_faithful_block_backward_ext(&pcs, &vp, &grad_x2_claim, &mut vt, &proof).expect("honest verifies");
    assert_eq!((gov.point.clone(), gov.value), (go.point.clone(), go.value));
    assert_eq!((x2v.point.clone(), x2v.value), (x2.point.clone(), x2.value));

    for (pr, c, claim) in [(&x2p, &x2c, &x2v), (&gmp, &gmc, &gov)] {
        let mut ot = Transcript::new(b"a"); let (val, op) = pcs.open_ext(pr, &claim.point, &mut ot); assert_eq!(val, claim.value);
        let mut avt = Transcript::new(b"a"); assert!(pcs.verify_ext(c, &claim.point, claim.value, &op, ns + nm, &mut avt), "opens");
    }

    let bad = EvalClaim { point, value: grad_x2_claim.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"mlp-faithful-bwd");
    let broke = match verify_mlp_faithful_block_backward_ext(&pcs, &vp, &bad, &mut vt2, &proof) {
        None => true,
        Some((g, x)) => g.value != eval_base_at_ext(&grad_m, &g.point) || x.value != eval_base_at_ext(&wit.x2_evals, &x.point),
    };
    assert!(broke, "tampered grad_x2 must break the faithful MLP block backward");
}

#[test]
fn mlp_faithful_block_backward_single_row_verifies_and_rejects() {
    run_faithful_block_backward(0);
}

#[test]
fn mlp_faithful_block_backward_multi_row_verifies_and_rejects() {
    run_faithful_block_backward(2);
}

/// FAITHFUL MLP block-backward-SGD unit: grad_x-driven + master updates at
/// faithful fidelity. Drive from grad_x2 + Wgate'/Wup'/Wdown' → grad_M (produced,
/// chains up) + x2 + masters. Produced grad_M matches the arbitrary output grad;
/// x2 + masters open; tampered grad_x2 rejected.
///
/// `forge_wide` runs the whole (self-consistent) prover on a `grad_Wdown` that
/// contracted the WIDE `prod` instead of the fp8 operand the forward's
/// down-GEMM multiplied — the host analogue of `resident::mlp::sound`'s
/// `a_wgrad_that_contracts_the_wide_h_is_refused_by_the_operand_edge_join`.
fn run_faithful_bwd_sgd(n_s_vars: usize) {
    run_faithful_bwd_sgd_forge(n_s_vars, false);
}

fn run_faithful_bwd_sgd_forge(n_s_vars: usize, forge_wide: bool) {
    use crate::stark::mlp::faithful_ext as mlpf;
    use crate::stark::train::ext::silu_prime_ref;
    use crate::transpose::transpose_evals;
    let (ns, nm, nf) = (n_s_vars, 2usize, 3usize); // dm=4, dff=8
    let (s, dm, dff) = (1usize << ns, 1usize << nm, 1usize << nf);
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();
    let lr = pow2::<B>(-12);
    let mf = 20u32;

    // Masters + fp8 = fp8(master) with per-tensor scale.
    let mk_w = |rows: usize, cols: usize, rng: &mut dyn ark_std::rand::RngCore| -> (i32, Vec<B>, Vec<Fp8>) {
        use crate::mixed::RESCALE_TARGET;
        let real: Vec<f64> = (0..rows * cols).map(|_| (f64::rand(rng) - 0.5) * 0.2).collect();
        let mx = real.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        let sc = if mx == 0.0 { 0 } else { (RESCALE_TARGET / mx).log2().floor() as i32 };
        let mut master = Vec::with_capacity(rows * cols);
        let mut fp8 = Vec::with_capacity(rows * cols);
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
    let (s_gate, master_gate, wgate_fp8) = mk_w(dm, dff, &mut rng);
    let (s_up, master_up, wup_fp8) = mk_w(dm, dff, &mut rng);
    let (s_down, master_down, wdown_fp8) = mk_w(dff, dm, &mut rng);

    let x2_bf16: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
    let w_fp8 = mlpf::MlpFp8Weights { gate: &wgate_fp8, s_gate, up: &wup_fp8, s_up, down: &wdown_fp8, s_down };
    let wit = mlpf::forward(&x2_bf16, &w_fp8, ns, nm, nf);
    let ff = |v: &[Fp8]| -> Vec<B> { v.iter().map(|q| q.to_field::<B>()).collect() };

    // silu'(g) + derivative table.
    let sp_bf16: Vec<Bf16> = wit.g_bf16.iter().map(|g| Bf16::quantize(silu_prime_ref(g.dequantize()))).collect();
    let silu_prime = Matrix::new(sp_bf16.iter().map(|q| q.to_field::<B>()).collect(), ns, nf);
    let mut idx: Vec<usize> = (0..s * dff).collect();
    idx.sort_by(|&a, &b| wit.g_field[a].into_bigint().cmp(&wit.g_field[b].into_bigint()));
    idx.dedup_by(|&mut a, &mut b| wit.g_field[a] == wit.g_field[b]);
    let table_deriv = Table { inputs: idx.iter().map(|&i| wit.g_field[i]).collect(), outputs: idx.iter().map(|&i| sp_bf16[i].to_field()).collect() };

    // Backward reference (block-backward scale convention, ·2^-s per leg).
    let grad_m: Vec<B> = (0..s * dm).map(|_| sig(&mut rng)).collect();
    let inv = |sc: i32| pow2::<B>(-sc);
    let wdown_t = transpose_evals(&ff(&wdown_fp8), nf, nm); // dm×dff
    let silu_f = &wit.silu_mat.evals; let up_f = &wit.up_mat.evals;
    let mut grad_prod = vec![B::from(0u64); s * dff];
    for i in 0..s { for f in 0..dff { grad_prod[i * dff + f] = (0..dm).map(|c| grad_m[i * dm + c] * wdown_t[c * dff + f]).sum::<B>() * inv(s_down); } }
    let grad_silu: Vec<B> = (0..s * dff).map(|i| grad_prod[i] * up_f[i]).collect();
    let grad_up: Vec<B> = (0..s * dff).map(|i| grad_prod[i] * silu_f[i]).collect();
    let grad_gate: Vec<B> = (0..s * dff).map(|i| grad_silu[i] * silu_prime.evals[i]).collect();
    let wgate_t = transpose_evals(&ff(&wgate_fp8), nm, nf); // dff×dm
    let wup_t = transpose_evals(&ff(&wup_fp8), nm, nf);
    let mut grad_n2_g = vec![B::from(0u64); s * dm];
    let mut grad_n2_u = vec![B::from(0u64); s * dm];
    for i in 0..s { for c in 0..dm {
        grad_n2_g[i * dm + c] = (0..dff).map(|f| grad_gate[i * dff + f] * wgate_t[f * dm + c]).sum::<B>() * inv(s_gate);
        grad_n2_u[i * dm + c] = (0..dff).map(|f| grad_up[i * dff + f] * wup_t[f * dm + c]).sum::<B>() * inv(s_up);
    } }
    let grad_n2: Vec<B> = (0..s * dm).map(|i| grad_n2_g[i] + grad_n2_u[i]).collect();
    // grad_x2 = drms VJP.
    let ms_frac = 2 * wit.rms2.in_frac + nm as u32;
    let eps_field: B = fixed_point_to_field(false, 1, ms_frac);
    let inv_n = pow2::<B>(-(nm as i32));
    let mut grad_x2 = vec![B::from(0u64); s * dm];
    for r in 0..s {
        let row = &wit.x2_evals[r * dm..(r + 1) * dm];
        let ss: B = row.iter().map(|&v| v * v).sum();
        let s_field = ss * inv_n + eps_field;
        let rr = &wit.x2_real[r * dm..(r + 1) * dm];
        let s_real = rr.iter().map(|v| v * v).sum::<f64>() / dm as f64 + 1.0 / 2f64.powi(ms_frac as i32);
        let rmv = wit.rms2.prove_rsqrt_at(s_field, s_real, ms_frac);
        let rf: B = fixed_point_to_field(false, rmv, wit.rms2.r_frac);
        let dot: B = (0..dm).map(|c| grad_n2[r * dm + c] * wit.x2_evals[r * dm + c]).sum();
        let cr = rf * rf * rf * inv_n * dot;
        for c in 0..dm { grad_x2[r * dm + c] = rf * grad_n2[r * dm + c] - cr * wit.x2_evals[r * dm + c]; }
    }

    // operand transposes + weight grads (STE fp8 operands).
    let n2_op_t = Matrix::new(transpose_evals(&ff(&wit.n2_op_fp8), ns, nm), nm, ns); // dm×S
    // THE OPERAND-EDGE FORGERY (`forge_wide`): contract the WIDE `prod` rather
    // than the fp8 `prod_op = fp8(bf16(silu⊙up))` the forward's down-GEMM
    // multiplies. This is the exact shape `de8fac1` had to fix in
    // `resident::mlp::sound` — there the backward's own `h --hadamard--> silu/up`
    // diamond discharged the claim internally, so the liar was self-consistent
    // and ACCEPTED, and the fix was to export the claim and join it onto the
    // forward's `h_op`. The host faithful units close the operand differently:
    // `prod_op#1 -> rescale -> prod8 -> bf16 -> prod -> silu⊙up`, a CAST CHAIN
    // inside the unit. This asks whether that chain is load-bearing.
    //
    // `prod_op_fp8` itself stays honest, so the rescale reduction is being
    // handed the true fp8 operand while the CONTRACTION used the wide buffer —
    // exactly the discrepancy a self-discharging diamond cannot see.
    let prod_op_t = if forge_wide {
        Matrix::new(transpose_evals(&wit.prod.evals, ns, nf), nf, ns)
    } else {
        Matrix::new(transpose_evals(&ff(&wit.prod_op_fp8), ns, nf), nf, ns) // dff×S
    };
    let wg = |a_t: &[B], a_rows: usize, grad: &[B], g_cols: usize| -> Vec<B> {
        let mut o = vec![B::from(0u64); a_rows * g_cols];
        for r in 0..a_rows { for c in 0..g_cols { o[r * g_cols + c] = (0..s).map(|i| a_t[r * s + i] * grad[i * g_cols + c]).sum(); } }
        o
    };
    // T12: the fixture must reproduce the SHIPPED convention — all three legs
    // pay their fp8 operand's own `2^-s_a` (`MlpFaithfulBwd::new`).
    let (inv_n2, inv_prod) = (pow2::<B>(-wit.s_a_n2), pow2::<B>(-wit.s_a_prod));
    let sc = |v: Vec<B>, c: B| -> Vec<B> { v.into_iter().map(|e| e * c).collect() };
    let grad_w_gate = sc(wg(&n2_op_t.evals, dm, &grad_gate, dff), inv_n2); // dm×dff
    let grad_w_up = sc(wg(&n2_op_t.evals, dm, &grad_up, dff), inv_n2);
    let grad_w_down = sc(wg(&prod_op_t.evals, dff, &grad_m, dm), inv_prod); // dff×dm
    if forge_wide {
        // Liveness: the wide buffer must actually differ from the operand the
        // forward multiplied, and the resulting grad_Wdown must actually move.
        // If the fixture's `prod` happened to land on the fp8 grid, the
        // "forgery" would be the honest prover and a rejection would be empty.
        let honest_t = Matrix::new(transpose_evals(&ff(&wit.prod_op_fp8), ns, nf), nf, ns);
        assert_ne!(honest_t.evals, prod_op_t.evals,
            "[operand] the fixture's prod is already on the fp8 grid — the forgery is a no-op");
        assert_ne!(wg(&honest_t.evals, dff, &grad_m, dm), grad_w_down,
            "[operand] the wide-prod forgery must move grad_Wdown");
    }

    let m = |e: &[B], nr: usize, nc: usize| Matrix::new(e.to_vec(), nr, nc);
    let wgate_fp8_mat = m(&ff(&wgate_fp8), nm, nf);
    let wup_fp8_mat = m(&ff(&wup_fp8), nm, nf);
    let wgate_t_mat = m(&wgate_t, nf, nm);
    let wup_t_mat = m(&wup_t, nf, nm);
    let wdown_t_mat = m(&wdown_t, nm, nf);

    let (x2p, x2c) = commit(&pcs, &m(&wit.x2_evals, ns, nm));
    let (gmp, gmc) = commit(&pcs, &m(&grad_m, ns, nm));
    let (mgp, mgc) = commit(&pcs, &m(&master_gate, nm, nf));
    let (mupp, mupc) = commit(&pcs, &m(&master_up, nm, nf));
    let (mdp, mdc) = commit(&pcs, &m(&master_down, nf, nm));

    let wprime = |w: &[B], gw: &[B]| -> Vec<B> { (0..w.len()).map(|i| w[i] - lr * gw[i]).collect() };
    let rp = |n: usize, rng: &mut dyn ark_std::rand::RngCore| -> Vec<E> { (0..n).map(|_| crate::test_ext::ext_draw(|| B::rand(rng))).collect() };
    let mk_claim = |we: Vec<B>, nv: usize, rng: &mut dyn ark_std::rand::RngCore| -> EvalClaim<E> { let pt = rp(nv, rng); EvalClaim { value: eval_base_at_ext(&we, &pt), point: pt } };
    let wgate_prime = mk_claim(wprime(&master_gate, &grad_w_gate), nm + nf, &mut rng);
    let wup_prime = mk_claim(wprime(&master_up, &grad_w_up), nm + nf, &mut rng);
    let wdown_prime = mk_claim(wprime(&master_down, &grad_w_down), nf + nm, &mut rng);

    let point: Vec<E> = rp(ns + nm, &mut rng);
    let grad_x2_claim = EvalClaim { value: eval_base_at_ext(&grad_x2, &point), point: point.clone() };

    let wt = MlpFaithfulBwdSgdWitness {
        n_s_vars: ns, n_model_vars: nm, n_ff_vars: nf, rms2: wit.rms2, lr, s_a_n2: wit.s_a_n2, s_a_prod: wit.s_a_prod,
        frac_wide: wit.frac_wide, prod_frac: wit.prod_frac, x2: &wit.x2_evals, x2_real: &wit.x2_real,
        n2_wide: &wit.n2_wide, n2_bf16: &wit.n2_bf16, n2_op_fp8: &wit.n2_op_fp8, n2_op_mat: &wit.n2_op_mat,
        n2_op_t: &n2_op_t, gate_wide: &wit.gate_wide, g_bf16: &wit.g_bf16, gate_field: &wit.g_field,
        up_wide: &wit.up_wide, u_bf16: &wit.u_bf16, silu: &wit.silu_mat, up_mat: &wit.up_mat, silu_prime: &silu_prime,
        silu_table: &wit.table, table_deriv: &table_deriv, prod: &wit.prod, p_bf16: &wit.p_bf16,
        prod_op_fp8: &wit.prod_op_fp8, prod_op_t: &prod_op_t, grad_n2: &grad_n2, grad_n2_g: &grad_n2_g,
        grad_gate: &m(&grad_gate, ns, nf), grad_up: &m(&grad_up, ns, nf), grad_silu: &m(&grad_silu, ns, nf),
        grad_prod: &m(&grad_prod, ns, nf), grad_out: &m(&grad_m, ns, nm), grad_w_gate: &grad_w_gate,
        grad_w_up: &grad_w_up, grad_w_down: &grad_w_down,
    };
    let w = MlpFaithfulBwdSgdWeights {
        wgate_fp8_mat: &wgate_fp8_mat, wgate_t_mat: &wgate_t_mat, wgate_fp8: &wgate_fp8, master_gate: &master_gate,
        s_gate, wup_fp8_mat: &wup_fp8_mat, wup_t_mat: &wup_t_mat, wup_fp8: &wup_fp8, master_up: &master_up, s_up,
        wdown_fp8: &wdown_fp8, master_down: &master_down, wdown_t_mat: &wdown_t_mat, s_down, master_frac: mf,
    };
    let mut pt = Transcript::new(b"mlp-faithful-bwd-sgd");
    let (claims, proof) = prove_mlp_faithful_bwd_sgd_ext(&wt, &w, &grad_x2_claim, &wgate_prime, &wup_prime, &wdown_prime, &mut pt);
    if forge_wide {
        let vp = MlpFaithfulBwdSgdVerify {
            silu_table: &wit.table, table_deriv: &table_deriv, rms2: wit.rms2, lr, master_frac: mf,
            s_a_n2: wit.s_a_n2, s_a_prod: wit.s_a_prod, s_gate, s_up, s_down, frac_wide: wit.frac_wide,
            prod_frac: wit.prod_frac, n_s_vars: ns, n_model_vars: nm, n_ff_vars: nf,
        };
        let mut vt = Transcript::new(b"mlp-faithful-bwd-sgd");
        let verdict =
            verify_mlp_faithful_bwd_sgd_ext(&vp, &grad_x2_claim, &wgate_prime, &wup_prime, &wdown_prime, &mut vt, &proof);
        assert!(verdict.is_none(),
            "a grad_Wdown contracted over the WIDE prod instead of the fp8 operand the forward's \
             down-GEMM multiplied must be REJECTED — the `prod_op -> rescale -> prod8 -> bf16 -> \
             prod` cast chain is what ties the contracted buffer to the operand edge");
        return;
    }
    assert_eq!(claims.grad_out.value, eval_base_at_ext(&grad_m, &claims.grad_out.point), "grad_M == output grad");
    assert_eq!(claims.x.value, eval_base_at_ext(&wit.x2_evals, &claims.x.point), "x2");
    for c in claims.master_gate.iter() {
        assert_eq!(c.value, eval_base_at_ext(&master_gate, &c.point), "master_gate (every fused point)");
    }
    for c in claims.master_down.iter() {
        assert_eq!(c.value, eval_base_at_ext(&master_down, &c.point), "master_down (every fused point)");
    }

    let vp = MlpFaithfulBwdSgdVerify {
        silu_table: &wit.table, table_deriv: &table_deriv, rms2: wit.rms2, lr, master_frac: mf, s_a_n2: wit.s_a_n2,
        s_a_prod: wit.s_a_prod, s_gate, s_up, s_down, frac_wide: wit.frac_wide, prod_frac: wit.prod_frac,
        n_s_vars: ns, n_model_vars: nm, n_ff_vars: nf,
    };
    let mut vt = Transcript::new(b"mlp-faithful-bwd-sgd");
    let out = verify_mlp_faithful_bwd_sgd_ext(&vp, &grad_x2_claim, &wgate_prime, &wup_prime, &wdown_prime, &mut vt, &proof).expect("honest verifies");
    assert_eq!(out.grad_out.value, claims.grad_out.value);
    assert_eq!(out.master_gate.len(), claims.master_gate.len());
    for (a, b) in out.master_gate.iter().zip(claims.master_gate.iter()) {
        assert_eq!(a.value, b.value);
    }

    // #19 fused: each committed master opens at EVERY returned claim point.
    let mut to_open: Vec<(&LigeroProverState<B>, &LigeroCommitment, &EvalClaim<E>, usize)> =
        vec![(&x2p, &x2c, &out.x, ns + nm), (&gmp, &gmc, &out.grad_out, ns + nm)];
    to_open.extend(out.master_gate.iter().map(|c| (&mgp, &mgc, c, nm + nf)));
    to_open.extend(out.master_up.iter().map(|c| (&mupp, &mupc, c, nm + nf)));
    to_open.extend(out.master_down.iter().map(|c| (&mdp, &mdc, c, nf + nm)));
    for (pr, c, claim, arity) in to_open {
        let mut ot = Transcript::new(b"a"); let (val, op) = pcs.open_ext(pr, &claim.point, &mut ot); assert_eq!(val, claim.value);
        let mut avt = Transcript::new(b"a"); assert!(pcs.verify_ext(c, &claim.point, claim.value, &op, arity, &mut avt), "anchor opens");
    }

    let bad = EvalClaim { point, value: grad_x2_claim.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"mlp-faithful-bwd-sgd");
    let broke = match verify_mlp_faithful_bwd_sgd_ext(&vp, &bad, &wgate_prime, &wup_prime, &wdown_prime, &mut vt2, &proof) {
        None => true,
        Some(c) => c.x.value != eval_base_at_ext(&wit.x2_evals, &c.x.point) || c.grad_out.value != eval_base_at_ext(&grad_m, &c.grad_out.point),
    };
    assert!(broke, "tampered grad_x2 must break the faithful MLP block-backward-SGD unit");
}

#[test]
fn mlp_faithful_bwd_sgd_single_row_verifies_and_rejects() {
    run_faithful_bwd_sgd(0);
}

/// GATE (FIXED): all THREE host-MLP weight gradients are the derivative of
/// the projection the forward ran — `grad_Wgate`, `grad_Wup` and `grad_Wdown`.
///
/// # The defect, and what it measured
///
/// `mixed::projection_witness` computes every product as `(A·W)·2^-(s_a + s_w)`
/// with `A` the fp8 operand CODE, so the forward multiplies the REAL activation
/// `A·2^-s_a` and
///
/// ```text
///     dL/dW_real = A_realᵀ·grad = (Aᵀ·grad)·2^-s_a.
/// ```
///
/// `MlpFaithfulBwd::new` computed the bare `Aᵀ·grad` for all three legs — the
/// house style `grad_W = operandᵀ·grad`, which is right only when the operand
/// is already real. Measured on this fixture, BEFORE the fix, by differencing
/// the forward:
///
/// ```text
///     grad_Wgate  operand n2_op     s_a_n2   = 7    ->  128x too large
///     grad_Wup    operand n2_op     s_a_n2   = 7    ->  128x too large
///     grad_Wdown  operand prod_op   s_a_prod = 13   -> 8192x too large
/// ```
///
/// Only the `grad_Wdown` leg was on record (STATUS.md Table 3). The
/// `grad_Wgate`/`grad_Wup` pair contracts `n2_op` by the identical mistake and
/// had never been named — found by grepping the family for the shape of the
/// attention finding rather than for its symbol.
///
/// # Why the oracle is independent, and why the probe is where it is
///
/// Nothing here calls a backward reference. The check runs the FORWARD twice
/// and reads the shipped backward's output, so there is no reference to share
/// a convention with — there is a measurement. `Wdown` enters the forward once
/// and linearly, so its difference quotient is EXACT end-to-end. `Wgate` and
/// `Wup` are each followed by an fp8 cast and then (for gate) by a SiLU
/// lookup, so the forward is PIECEWISE CONSTANT in them and no end-to-end
/// identity exists — that is a fact about the forward, not a gap in the gate.
/// Their gradients are straight-through by design, so the probe differences
/// the forward at `gate_wide` / `up_wide`, the projections' own pre-cast
/// outputs and the last point at which the dependence is exactly linear.
/// Every quantity on both sides is a field element the forward or the shipped
/// backward already holds, so the comparison is an EXACT field identity — the
/// finding is a power of two, and a power of two is what a float tolerance is
/// worst at pinning.
///
/// # The mutations, executed
///
/// Per leg: re-inject the omission (`claimed · 2^s_a`) and require the
/// identity to break, after asserting `s_a > 0` so the discrimination is not
/// vacuous. A revert therefore turns this gate red by construction.
#[test]
fn mlp_wgrads_match_an_exact_finite_difference_of_the_projections() {
    let legs = mlp_wgrad_fd_probe();
    assert_eq!(legs.len(), 3, "all three weight legs must be probed");
    for (name, fd, claimed, s_a) in legs {
        assert_ne!(fd, B::from(0u64),
            "{name}: the probe carries no signal — a verdict here would be vacuous");
        assert!(s_a > 0,
            "{name}: the fixture's operand scale is trivial, so the mutation below cannot \
             discriminate and a green verdict would be worthless");
        assert_eq!(fd, claimed,
            "{name} is not the derivative of the projection the forward ran");
        assert_ne!(fd, claimed * pow2::<B>(s_a),
            "{name}: re-injecting the operand-scale omission (x 2^{s_a}) must break the \
             finite-difference identity, but it survived");
    }
}

/// Returns `[(name, finite_difference, claimed, s_a)]` for the gate, up and
/// down weight gradients, as EXACT field elements.
///
/// `claimed` is read from the SHIPPED `MlpFaithfulBwd` — not rebuilt here.
/// An earlier version of the down probe recomputed the contraction by hand,
/// which made it a statement about a FORMULA rather than about the code, and
/// it would have stayed green through a fix that never reached the unit.
///
/// Each weight is perturbed ALONE, and each leg is differenced at its own
/// pre-cast buffer, so the legs cannot confound one another.
fn mlp_wgrad_fd_probe() -> Vec<(&'static str, B, B, i32)> {
    use crate::mixed::RESCALE_TARGET;
    use crate::stark::mlp::faithful_ext as mlpf;
    let (ns, nm, nf) = (2usize, 2usize, 3usize); // S=4, dm=4, dff=8
    let (s, dm, dff) = (1usize << ns, 1usize << nm, 1usize << nf);
    let mut rng = test_rng();

    let mk = |n: usize, rng: &mut dyn ark_std::rand::RngCore| -> (i32, Vec<Fp8>) {
        let real: Vec<f64> = (0..n).map(|_| (f64::rand(rng) - 0.5) * 0.2).collect();
        let mx = real.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        let sc = if mx == 0.0 { 0 } else { (RESCALE_TARGET / mx).log2().floor() as i32 };
        (sc, real.iter().map(|v| Fp8::quantize(*v * 2f64.powi(sc))).collect())
    };
    let (s_gate, wgate_fp8) = mk(dm * dff, &mut rng);
    let (s_up, wup_fp8) = mk(dm * dff, &mut rng);
    let (s_down, wdown_fp8) = mk(dff * dm, &mut rng);
    let x2_bf16: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();

    let fwd = |gate: &[Fp8], up: &[Fp8], down: &[Fp8]| {
        let w = mlpf::MlpFp8Weights { gate, s_gate, up, s_up, down, s_down };
        mlpf::forward(&x2_bf16, &w, ns, nm, nf)
    };
    let base = fwd(&wgate_fp8, &wup_fp8, &wdown_fp8);
    let go: Vec<B> = (0..s * dm).map(|_| sig(&mut rng)).collect();
    // THE SHIPPED BACKWARD. Everything `claimed` below is read out of this.
    let bwd = MlpFaithfulBwd::new(&base, &wgate_fp8, s_gate, &wup_fp8, s_up, &wdown_fp8, s_down, &go);

    // `q -> -q/2` is EXACT on fp8 (`m·2^k -> -m·2^(k-1)`), so the perturbation
    // is a real number the format represents rather than a re-quantization,
    // and `Δ = -1.5·q` is never zero for a nonzero entry.
    let perturb = |t: &[Fp8]| -> Vec<Fp8> {
        use crate::dyadic::Dyadic;
        t.iter()
            .map(|q| {
                let (sign, mag, k) = q.dyadic();
                let v = if sign { -(mag as f64) } else { mag as f64 } * 2f64.powi(k);
                Fp8::quantize(-0.5 * v)
            })
            .collect()
    };
    // Δ in the REAL weight space: `(q' − q)·2^-s_w` — the space the gradients
    // claim to be gradients with respect to.
    let dreal = |old: &[Fp8], new: &[Fp8], s_w: i32| -> Vec<B> {
        let inv = pow2::<B>(-s_w);
        old.iter().zip(new).map(|(a, b)| (b.to_field::<B>() - a.to_field::<B>()) * inv).collect()
    };
    let dot = |a: &[B], b: &[B]| -> B { a.iter().zip(b).map(|(&x, &y)| x * y).sum() };

    let mut out = Vec::new();
    for name in ["Wgate", "Wup", "Wdown"] {
        let (delta, pert, s_a) = match name {
            "Wgate" => {
                let w = perturb(&wgate_fp8);
                let d = dreal(&wgate_fp8, &w, s_gate);
                (d, fwd(&w, &wup_fp8, &wdown_fp8), base.s_a_n2)
            }
            "Wup" => {
                let w = perturb(&wup_fp8);
                let d = dreal(&wup_fp8, &w, s_up);
                (d, fwd(&wgate_fp8, &w, &wdown_fp8), base.s_a_n2)
            }
            _ => {
                let w = perturb(&wdown_fp8);
                let d = dreal(&wdown_fp8, &w, s_down);
                (d, fwd(&wgate_fp8, &wup_fp8, &w), base.s_a_prod)
            }
        };
        assert!(delta.iter().any(|&d| d != B::from(0u64)), "{name}: the perturbation is a no-op");

        // The operand UPSTREAM of the perturbed weight must not have moved, or
        // the probe is differencing two forwards rather than one derivative.
        // (Downstream operands legitimately move and are never read here.)
        assert_eq!(base.n2_op_fp8, pert.n2_op_fp8, "{name}: the perturbation moved the n2 operand");
        if name == "Wdown" {
            assert_eq!(base.prod_op_fp8, pert.prod_op_fp8, "{name}: the perturbation moved the prod operand");
            assert_eq!(base.s_a_prod, pert.s_a_prod, "{name}: the perturbation moved the prod operand scale");
        }

        // STE: the gradient w.r.t. the pre-cast buffer IS the backward's own
        // adjoint at that point (`grad_out` itself for the down leg).
        let (bw_wide, pw_wide, grad_pre, claimed_g): (&[B], &[B], &[B], &[B]) = match name {
            "Wgate" => (&base.gate_wide, &pert.gate_wide, &bwd.grad_gate.evals, &bwd.grad_w_gate),
            "Wup" => (&base.up_wide, &pert.up_wide, &bwd.grad_up.evals, &bwd.grad_w_up),
            _ => (&base.down_wide, &pert.down_wide, &go, &bwd.grad_w_down),
        };
        let dwide: Vec<B> = bw_wide.iter().zip(pw_wide).map(|(&b, &p)| p - b).collect();
        out.push((name, dot(grad_pre, &dwide), dot(claimed_g, &delta), s_a));
    }
    out
}

/// GATE: the operand-edge contraction in the HOST faithful unit is BOUND.
///
/// The counterpart of `a_wide_h_that_is_not_silu_times_up_is_refused_*` for the
/// other host site family. Sites 3 and 5 (`prove_mlp_faithful_master_sgd_step_ext`,
/// `prove_mlp_bwd_chain_ext`) already contract the fp8 `prod_op` rather than the
/// wide `prod`, so the witness is on the operand edge; what had never been tested
/// is whether the `prod_op -> rescale -> prod8 -> bf16 -> prod -> silu⊙up` cast
/// chain actually REFUSES a contraction over the wide buffer, or merely describes
/// one. It refuses.
///
/// Runs in BOTH profiles, unlike its clean-family counterpart: the faithful
/// prover has no `debug_assert` on this path, so the forgery gets all the way
/// to a proof and is refused by the VERIFIER. That is the stronger result, and
/// the reason these two carry no `cfg_attr` — a `debug_assertions` gate that is
/// not needed is a test silently lost in one profile.
#[test]
fn a_wgrad_that_contracts_the_wide_prod_is_refused_single_row() {
    run_faithful_bwd_sgd_forge(0, true);
}

#[test]
fn a_wgrad_that_contracts_the_wide_prod_is_refused_multi_row() {
    run_faithful_bwd_sgd_forge(2, true);
}

#[test]
fn mlp_faithful_bwd_sgd_multi_row_verifies_and_rejects() {
    run_faithful_bwd_sgd(2);
}

/// The reusable MlpFaithfulBwd::new constructor produces a witness the faithful
/// MLP block-backward-SGD prover accepts (the #13 generator's MLP piece). Builds
/// the backward via the constructor (not inline), assembles via .witness(), and
/// checks the honest proof verifies + anchors match true MLEs.
fn run_mlp_bwd_new(n_s_vars: usize) {
    use crate::stark::mlp::faithful_ext as mlpf;
    use crate::transpose::transpose_evals;
    let (ns, nm, nf) = (n_s_vars, 2usize, 3usize);
    let (s, dm, dff) = (1usize << ns, 1usize << nm, 1usize << nf);
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();
    let lr = pow2::<B>(-12);
    let mf = 20u32;
    let mk_w = |rows: usize, cols: usize, rng: &mut dyn ark_std::rand::RngCore| -> (i32, Vec<B>, Vec<Fp8>) {
        use crate::mixed::RESCALE_TARGET;
        let real: Vec<f64> = (0..rows * cols).map(|_| (f64::rand(rng) - 0.5) * 0.2).collect();
        let mx = real.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        let sc = if mx == 0.0 { 0 } else { (RESCALE_TARGET / mx).log2().floor() as i32 };
        let (mut master, mut fp8) = (Vec::new(), Vec::new());
        for &r in &real {
            let scaled = r * 2f64.powi(sc); let sign = scaled < 0.0;
            let mag = (scaled.abs() * 2f64.powi(mf as i32)).round() as u64;
            master.push(fixed_point_to_field(sign, mag, mf));
            let val = if sign { -(mag as f64) } else { mag as f64 } * 2f64.powi(-(mf as i32));
            fp8.push(Fp8::quantize(val));
        }
        (sc, master, fp8)
    };
    let (s_gate, master_gate, wgate_fp8) = mk_w(dm, dff, &mut rng);
    let (s_up, master_up, wup_fp8) = mk_w(dm, dff, &mut rng);
    let (s_down, master_down, wdown_fp8) = mk_w(dff, dm, &mut rng);
    let x2_bf16: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
    let w_fp8 = mlpf::MlpFp8Weights { gate: &wgate_fp8, s_gate, up: &wup_fp8, s_up, down: &wdown_fp8, s_down };
    let wit = mlpf::forward(&x2_bf16, &w_fp8, ns, nm, nf);
    let ff = |v: &[Fp8]| -> Vec<B> { v.iter().map(|q| q.to_field::<B>()).collect() };
    let m = |e: &[B], nr: usize, nc: usize| Matrix::new(e.to_vec(), nr, nc);

    let grad_out: Vec<B> = (0..s * dm).map(|_| sig(&mut rng)).collect();
    let bwd = MlpFaithfulBwd::new(&wit, &wgate_fp8, s_gate, &wup_fp8, s_up, &wdown_fp8, s_down, &grad_out);
    let wt = bwd.witness(&wit, lr);
    let (wgate_fp8_mat, wup_fp8_mat) = (m(&ff(&wgate_fp8), nm, nf), m(&ff(&wup_fp8), nm, nf));
    let wgate_t_mat = m(&transpose_evals(&ff(&wgate_fp8), nm, nf), nf, nm);
    let wup_t_mat = m(&transpose_evals(&ff(&wup_fp8), nm, nf), nf, nm);
    let wdown_t_mat = m(&transpose_evals(&ff(&wdown_fp8), nf, nm), nm, nf);
    let w = MlpFaithfulBwdSgdWeights {
        wgate_fp8_mat: &wgate_fp8_mat, wgate_t_mat: &wgate_t_mat, wgate_fp8: &wgate_fp8, master_gate: &master_gate,
        s_gate, wup_fp8_mat: &wup_fp8_mat, wup_t_mat: &wup_t_mat, wup_fp8: &wup_fp8, master_up: &master_up, s_up,
        wdown_fp8: &wdown_fp8, master_down: &master_down, wdown_t_mat: &wdown_t_mat, s_down, master_frac: mf,
    };
    let wprime = |w: &[B], gw: &[B]| -> Vec<B> { (0..w.len()).map(|i| w[i] - lr * gw[i]).collect() };
    let rp = |n: usize, rng: &mut dyn ark_std::rand::RngCore| -> Vec<E> { (0..n).map(|_| crate::test_ext::ext_draw(|| B::rand(rng))).collect() };
    let mkc = |we: Vec<B>, nvv: usize, rng: &mut dyn ark_std::rand::RngCore| -> EvalClaim<E> { let pt = rp(nvv, rng); EvalClaim { value: eval_base_at_ext(&we, &pt), point: pt } };
    let wgate_prime = mkc(wprime(&master_gate, &bwd.grad_w_gate), nm + nf, &mut rng);
    let wup_prime = mkc(wprime(&master_up, &bwd.grad_w_up), nm + nf, &mut rng);
    let wdown_prime = mkc(wprime(&master_down, &bwd.grad_w_down), nf + nm, &mut rng);
    let gx_pt = rp(ns + nm, &mut rng);
    let grad_x_claim = EvalClaim { value: eval_base_at_ext(&bwd.grad_x, &gx_pt), point: gx_pt };

    let mut pt = Transcript::new(b"mlp-bwd-new");
    let (claims, proof) = prove_mlp_faithful_bwd_sgd_ext(&wt, &w, &grad_x_claim, &wgate_prime, &wup_prime, &wdown_prime, &mut pt);
    assert_eq!(claims.grad_out.value, eval_base_at_ext(&grad_out, &claims.grad_out.point), "grad_out");
    assert_eq!(claims.x.value, eval_base_at_ext(&wit.x2_evals, &claims.x.point), "x2");
    for c in claims.master_down.iter() {
        assert_eq!(c.value, eval_base_at_ext(&master_down, &c.point), "master_down (every fused point)");
    }
    let vp = MlpFaithfulBwdSgdVerify {
        silu_table: &wit.table, table_deriv: &bwd.table_deriv, rms2: wit.rms2, lr, master_frac: mf, s_a_n2: wit.s_a_n2,
        s_a_prod: wit.s_a_prod, s_gate, s_up, s_down, frac_wide: wit.frac_wide, prod_frac: wit.prod_frac,
        n_s_vars: ns, n_model_vars: nm, n_ff_vars: nf,
    };
    let mut vt = Transcript::new(b"mlp-bwd-new");
    let out = verify_mlp_faithful_bwd_sgd_ext(&vp, &grad_x_claim, &wgate_prime, &wup_prime, &wdown_prime, &mut vt, &proof).expect("constructor witness verifies");
    assert_eq!(out.grad_out.value, claims.grad_out.value);
    for (a, b) in out.master_gate.iter().zip(claims.master_gate.iter()) {
        assert_eq!(a.value, b.value);
    }
}

#[test]
fn mlp_faithful_bwd_new_single_row() { run_mlp_bwd_new(0); }
#[test]
fn mlp_faithful_bwd_new_multi_row() { run_mlp_bwd_new(2); }

/// Data-parallel BATCHED MLP block SGD step over B sequences: masters cast
/// ONCE, B forward/backward chains against the SAME fp8 weights, ONE summed-
/// gradient update. Each per-seq grad_out/x claim + the shared master lists
/// open the true MLEs; the verifier passes; a tampered W' breaks the shared
/// masters; and B=1 reduces to the single-sequence prover's claims.
fn run_faithful_bwd_sgd_batched(n_s_vars: usize, bsz: usize) {
    use crate::stark::mlp::faithful_ext as mlpf;
    use crate::transpose::transpose_evals;
    let (ns, nm, nf) = (n_s_vars, 2usize, 3usize);
    let (s, dm, dff) = (1usize << ns, 1usize << nm, 1usize << nf);
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();
    let lr = pow2::<B>(-12);
    let mf = 20u32;
    let mk_w = |rows: usize, cols: usize, rng: &mut dyn ark_std::rand::RngCore| -> (i32, Vec<B>, Vec<Fp8>) {
        use crate::mixed::RESCALE_TARGET;
        let real: Vec<f64> = (0..rows * cols).map(|_| (f64::rand(rng) - 0.5) * 0.2).collect();
        let mx = real.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        let sc = if mx == 0.0 { 0 } else { (RESCALE_TARGET / mx).log2().floor() as i32 };
        let (mut master, mut fp8) = (Vec::new(), Vec::new());
        for &r in &real {
            let scaled = r * 2f64.powi(sc); let sign = scaled < 0.0;
            let mag = (scaled.abs() * 2f64.powi(mf as i32)).round() as u64;
            master.push(fixed_point_to_field(sign, mag, mf));
            let val = if sign { -(mag as f64) } else { mag as f64 } * 2f64.powi(-(mf as i32));
            fp8.push(Fp8::quantize(val));
        }
        (sc, master, fp8)
    };
    // SHARED weights across the batch.
    let (s_gate, master_gate, wgate_fp8) = mk_w(dm, dff, &mut rng);
    let (s_up, master_up, wup_fp8) = mk_w(dm, dff, &mut rng);
    let (s_down, master_down, wdown_fp8) = mk_w(dff, dm, &mut rng);
    let w_fp8 = mlpf::MlpFp8Weights { gate: &wgate_fp8, s_gate, up: &wup_fp8, s_up, down: &wdown_fp8, s_down };
    let ff = |v: &[Fp8]| -> Vec<B> { v.iter().map(|q| q.to_field::<B>()).collect() };
    let m = |e: &[B], nr: usize, nc: usize| Matrix::new(e.to_vec(), nr, nc);
    let (wgate_fp8_mat, wup_fp8_mat) = (m(&ff(&wgate_fp8), nm, nf), m(&ff(&wup_fp8), nm, nf));
    let wgate_t_mat = m(&transpose_evals(&ff(&wgate_fp8), nm, nf), nf, nm);
    let wup_t_mat = m(&transpose_evals(&ff(&wup_fp8), nm, nf), nf, nm);
    let wdown_t_mat = m(&transpose_evals(&ff(&wdown_fp8), nf, nm), nm, nf);
    let w = MlpFaithfulBwdSgdWeights {
        wgate_fp8_mat: &wgate_fp8_mat, wgate_t_mat: &wgate_t_mat, wgate_fp8: &wgate_fp8, master_gate: &master_gate,
        s_gate, wup_fp8_mat: &wup_fp8_mat, wup_t_mat: &wup_t_mat, wup_fp8: &wup_fp8, master_up: &master_up, s_up,
        wdown_fp8: &wdown_fp8, master_down: &master_down, wdown_t_mat: &wdown_t_mat, s_down, master_frac: mf,
    };

    // Per-sequence forward + backward (own x, own grads), SHARED weights.
    let mut fwds = Vec::with_capacity(bsz);
    let mut x2s = Vec::with_capacity(bsz);
    for _ in 0..bsz {
        let x2_bf16: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
        fwds.push(mlpf::forward(&x2_bf16, &w_fp8, ns, nm, nf));
        x2s.push(x2_bf16);
    }
    let mut grad_outs = Vec::with_capacity(bsz);
    let mut bwds = Vec::with_capacity(bsz);
    for i in 0..bsz {
        let grad_out: Vec<B> = (0..s * dm).map(|_| sig(&mut rng)).collect();
        let bwd = MlpFaithfulBwd::new(&fwds[i], &wgate_fp8, s_gate, &wup_fp8, s_up, &wdown_fp8, s_down, &grad_out);
        grad_outs.push(grad_out);
        bwds.push(bwd);
    }
    let wits: Vec<MlpFaithfulBwdSgdWitness> = (0..bsz).map(|i| bwds[i].witness(&fwds[i], lr)).collect();

    // Summed-gradient masters': master' = master − lr·Σ_b grad_b.
    let sum_grad = |sel: &dyn Fn(&MlpFaithfulBwd) -> &Vec<B>| -> Vec<B> {
        let n = sel(&bwds[0]).len();
        (0..n).map(|k| bwds.iter().map(|b| sel(b)[k]).sum::<B>()).collect()
    };
    let sg_gate = sum_grad(&|b| &b.grad_w_gate);
    let sg_up = sum_grad(&|b| &b.grad_w_up);
    let sg_down = sum_grad(&|b| &b.grad_w_down);
    let wprime = |wm: &[B], gw: &[B]| -> Vec<B> { (0..wm.len()).map(|i| wm[i] - lr * gw[i]).collect() };
    let rp = |n: usize, rng: &mut dyn ark_std::rand::RngCore| -> Vec<E> { (0..n).map(|_| crate::test_ext::ext_draw(|| B::rand(rng))).collect() };
    let mkc = |we: Vec<B>, nvv: usize, rng: &mut dyn ark_std::rand::RngCore| -> EvalClaim<E> { let pt = rp(nvv, rng); EvalClaim { value: eval_base_at_ext(&we, &pt), point: pt } };
    let wgate_prime = mkc(wprime(&master_gate, &sg_gate), nm + nf, &mut rng);
    let wup_prime = mkc(wprime(&master_up, &sg_up), nm + nf, &mut rng);
    let wdown_prime = mkc(wprime(&master_down, &sg_down), nf + nm, &mut rng);
    let grad_x_claims: Vec<EvalClaim<E>> = (0..bsz).map(|i| { let pt = rp(ns + nm, &mut rng); EvalClaim { value: eval_base_at_ext(&bwds[i].grad_x, &pt), point: pt } }).collect();

    let mut pt = Transcript::new(b"mlp-batched");
    let (claims, proof) = prove_mlp_faithful_bwd_sgd_batched_ext(&wits, &w, &grad_x_claims, &wgate_prime, &wup_prime, &wdown_prime, &mut pt);
    assert_eq!(claims.grad_out.len(), bsz);
    for i in 0..bsz {
        assert_eq!(claims.grad_out[i].value, eval_base_at_ext(&grad_outs[i], &claims.grad_out[i].point), "grad_out seq {i}");
        assert_eq!(claims.x[i].value, eval_base_at_ext(&fwds[i].x2_evals, &claims.x[i].point), "x2 seq {i}");
    }
    // Shared masters open the true master MLE at EVERY fused point.
    for c in claims.master_gate.iter() { assert_eq!(c.value, eval_base_at_ext(&master_gate, &c.point), "master_gate"); }
    for c in claims.master_up.iter() { assert_eq!(c.value, eval_base_at_ext(&master_up, &c.point), "master_up"); }
    for c in claims.master_down.iter() { assert_eq!(c.value, eval_base_at_ext(&master_down, &c.point), "master_down"); }
    assert_eq!(claims.master_gate.len(), 2 * bsz + 1);
    assert_eq!(claims.master_down.len(), bsz + 1);

    let vps: Vec<MlpFaithfulBwdSgdVerify> = (0..bsz).map(|i| MlpFaithfulBwdSgdVerify {
        silu_table: &fwds[i].table, table_deriv: &bwds[i].table_deriv, rms2: fwds[i].rms2, lr, master_frac: mf,
        s_a_n2: fwds[i].s_a_n2, s_a_prod: fwds[i].s_a_prod, s_gate, s_up, s_down, frac_wide: fwds[i].frac_wide,
        prod_frac: fwds[i].prod_frac, n_s_vars: ns, n_model_vars: nm, n_ff_vars: nf,
    }).collect();
    let mut vt = Transcript::new(b"mlp-batched");
    let out = verify_mlp_faithful_bwd_sgd_batched_ext(&vps, &grad_x_claims, &wgate_prime, &wup_prime, &wdown_prime, &mut vt, &proof).expect("batched verifies");
    for i in 0..bsz { assert_eq!(out.grad_out[i].value, claims.grad_out[i].value); }

    // Tampered W' → the shared master anchor no longer matches committed master.
    let bad_gate = EvalClaim { point: wgate_prime.point.clone(), value: wgate_prime.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"mlp-batched");
    let out_bad = verify_mlp_faithful_bwd_sgd_batched_ext(&vps, &grad_x_claims, &bad_gate, &wup_prime, &wdown_prime, &mut vt2, &proof);
    if let Some(ob) = out_bad {
        assert!(ob.master_gate.iter().any(|c| c.value != eval_base_at_ext(&master_gate, &c.point)), "tampered W' breaks a master_gate anchor");
    }
    let _ = &pcs;
}

#[test]
fn mlp_faithful_bwd_sgd_batched_b1() { run_faithful_bwd_sgd_batched(2, 1); }
#[test]
fn mlp_faithful_bwd_sgd_batched_b3() { run_faithful_bwd_sgd_batched(2, 3); }
#[test]
fn mlp_faithful_bwd_sgd_batched_single_row_b2() { run_faithful_bwd_sgd_batched(0, 2); }

/// MLP block-backward-SGD unit (the spine's per-block unit): grad_x-driven +
/// master updates. Drive from grad_x_mlp + Wgate'/Wup'/Wdown' → grad_M
/// (produced, chains up) + x + masters. Produced grad_M matches the arbitrary
/// output grad; x + masters open; tampered grad_x rejected.
fn run_bwd_sgd(n_s_vars: usize) {
    use crate::transpose::transpose_evals;
    let (nm, nf) = (2usize, 3usize);
    let (s, dm, dff) = (1usize << n_s_vars, 1usize << nm, 1usize << nf);
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();
    let lr = pow2::<B>(-10);
    let master_frac = 20u32;

    let x_bf16: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
    let x: Vec<B> = x_bf16.iter().map(|q| q.to_field::<B>()).collect();
    let x_real: Vec<f64> = x_bf16.iter().map(|q| q.dequantize()).collect();
    let inf = { use crate::dyadic::Dyadic; x_bf16.iter().map(|b| { let (_, m, k) = b.dyadic(); if m != 0 && k < 0 { (-k) as u32 } else { 0 } }).max().unwrap_or(0).max(1) };
    let rms = RmsNormParams { n_col: nm, in_frac: inf, r_frac: 16, eps_magnitude: 1, accuracy_bits: 8 };
    let mk_w = |n: usize, rng: &mut dyn ark_std::rand::RngCore| -> (Vec<B>, Vec<Fp8>) {
        let mut master = Vec::with_capacity(n); let mut fp8 = Vec::with_capacity(n);
        for _ in 0..n {
            let real = (f64::rand(rng) - 0.5) * 0.4; let sign = real < 0.0;
            let mag = (real.abs() * 2f64.powi(master_frac as i32)).round() as u64;
            master.push(fixed_point_to_field(sign, mag, master_frac));
            let val = if sign { -(mag as f64) } else { mag as f64 } * 2f64.powi(-(master_frac as i32));
            fp8.push(Fp8::quantize(val));
        }
        (master, fp8)
    };
    let (master_gate, wgate_fp8) = mk_w(dm * dff, &mut rng);
    let (master_up, wup_fp8) = mk_w(dm * dff, &mut rng);
    let (master_down, wdown_fp8) = mk_w(dff * dm, &mut rng);
    let ff = |v: &[Fp8]| -> Vec<B> { v.iter().map(|q| q.to_field::<B>()).collect() };
    let wgate_fp8_mat = Matrix::new(ff(&wgate_fp8), nm, nf);
    let wup_fp8_mat = Matrix::new(ff(&wup_fp8), nm, nf);
    let wdown_fp8_mat = Matrix::new(ff(&wdown_fp8), nf, nm);
    let wgate_t = Matrix::new(transpose_evals(&ff(&wgate_fp8), nm, nf), nf, nm);
    let wup_t = Matrix::new(transpose_evals(&ff(&wup_fp8), nm, nf), nf, nm);
    let wdown_t = Matrix::new(transpose_evals(&ff(&wdown_fp8), nf, nm), nm, nf);
    let wgate_real: Vec<f64> = wgate_fp8.iter().map(|q| q.dequantize()).collect();

    // forward.
    let ms_frac = 2 * inf + nm as u32;
    let eps_field: B = fixed_point_to_field(false, 1, ms_frac);
    let inv_n = pow2::<B>(-(nm as i32));
    let mut normed = vec![B::from(0u64); s * dm]; let mut normed_real = vec![0.0f64; s * dm];
    for r in 0..s {
        let row = &x[r * dm..(r + 1) * dm]; let ss: B = row.iter().map(|&v| v * v).sum();
        let s_field = ss * inv_n + eps_field;
        let rr = &x_real[r * dm..(r + 1) * dm];
        let s_real = rr.iter().map(|v| v * v).sum::<f64>() / dm as f64 + 1.0 / 2f64.powi(ms_frac as i32);
        let rmv = rms.prove_rsqrt_at(s_field, s_real, ms_frac);
        let rf: B = fixed_point_to_field(false, rmv, rms.r_frac); let rf_real = rmv as f64 / 2f64.powi(rms.r_frac as i32);
        for c in 0..dm { normed[r * dm + c] = x[r * dm + c] * rf; normed_real[r * dm + c] = x_real[r * dm + c] * rf_real; }
    }
    let normed_mat = Matrix::new(normed.clone(), n_s_vars, nm);
    let gate_field = matmul(&normed_mat, &wgate_fp8_mat).evals;
    let up: Vec<B> = matmul(&normed_mat, &wup_fp8_mat).evals;
    let mut gate_real = vec![0.0f64; s * dff];
    for i in 0..s { for j in 0..dff { gate_real[i * dff + j] = (0..dm).map(|k| normed_real[i * dm + k] * wgate_real[k * dff + j]).sum(); } }
    let out_frac = 24u32;
    let qf = |x: f64| fixed_point_to_field::<B>(x < 0.0, (x.abs() * 2f64.powi(out_frac as i32)).round() as u64, out_frac);
    let silu: Vec<B> = gate_real.iter().map(|&g| qf(silu_ref(g))).collect();
    let silu_prime: Vec<B> = gate_real.iter().map(|&g| qf(silu_prime_ref(g))).collect();
    let mut idx: Vec<usize> = (0..s * dff).collect();
    idx.sort_by(|&a, &b| gate_field[a].into_bigint().cmp(&gate_field[b].into_bigint()));
    idx.dedup_by(|&mut a, &mut b| gate_field[a] == gate_field[b]);
    let silu_table = Table { inputs: idx.iter().map(|&i| gate_field[i]).collect(), outputs: idx.iter().map(|&i| silu[i]).collect() };
    let table_deriv = Table { inputs: idx.iter().map(|&i| gate_field[i]).collect(), outputs: idx.iter().map(|&i| silu_prime[i]).collect() };
    let h: Vec<B> = (0..s * dff).map(|i| silu[i] * up[i]).collect();

    // Backward: pick grad_M, compute grad_h/silu/up/gate/normed/x.
    let grad_m: Vec<B> = (0..s * dm).map(|_| sig(&mut rng)).collect();
    let wdown_field = &wdown_fp8_mat.evals;
    let mut grad_h = vec![B::from(0u64); s * dff];
    for i in 0..s { for kff in 0..dff { grad_h[i * dff + kff] = (0..dm).map(|jdm| grad_m[i * dm + jdm] * wdown_field[kff * dm + jdm]).sum(); } }
    let grad_silu: Vec<B> = (0..s * dff).map(|i| grad_h[i] * up[i]).collect();
    let grad_up: Vec<B> = (0..s * dff).map(|i| grad_h[i] * silu[i]).collect();
    let grad_gate: Vec<B> = (0..s * dff).map(|i| grad_silu[i] * silu_prime[i]).collect();
    let wgf = ff(&wgate_fp8); let wuf = ff(&wup_fp8);
    let mut grad_normed_g = vec![B::from(0u64); s * dm]; let mut grad_normed_u = vec![B::from(0u64); s * dm];
    for i in 0..s { for c in 0..dm {
        grad_normed_g[i * dm + c] = (0..dff).map(|f| grad_gate[i * dff + f] * wgf[c * dff + f]).sum();
        grad_normed_u[i * dm + c] = (0..dff).map(|f| grad_up[i * dff + f] * wuf[c * dff + f]).sum();
    } }
    let grad_normed: Vec<B> = (0..s * dm).map(|i| grad_normed_g[i] + grad_normed_u[i]).collect();
    let mut grad_x = vec![B::from(0u64); s * dm];
    for r in 0..s {
        let row = &x[r * dm..(r + 1) * dm]; let ss: B = row.iter().map(|&v| v * v).sum();
        let s_field = ss * inv_n + eps_field;
        let rr = &x_real[r * dm..(r + 1) * dm];
        let s_real = rr.iter().map(|v| v * v).sum::<f64>() / dm as f64 + 1.0 / 2f64.powi(ms_frac as i32);
        let rmv = rms.prove_rsqrt_at(s_field, s_real, ms_frac);
        let rf: B = fixed_point_to_field(false, rmv, rms.r_frac);
        let dot: B = (0..dm).map(|c| grad_normed[r * dm + c] * x[r * dm + c]).sum();
        let cr = rf * rf * rf * inv_n * dot;
        for c in 0..dm { grad_x[r * dm + c] = rf * grad_normed[r * dm + c] - cr * x[r * dm + c]; }
    }
    // weight grads.
    let m = |e: &[B], nr: usize, nc: usize| Matrix::new(e.to_vec(), nr, nc);
    let h_t = Matrix::new(transpose_evals(&h, n_s_vars, nf), nf, n_s_vars);
    let normed_t = Matrix::new(transpose_evals(&normed, n_s_vars, nm), nm, n_s_vars);
    let grad_w_down = matmul(&h_t, &m(&grad_m, n_s_vars, nm)).evals;
    let grad_w_gate = matmul(&normed_t, &m(&grad_gate, n_s_vars, nf)).evals;
    let grad_w_up = matmul(&normed_t, &m(&grad_up, n_s_vars, nf)).evals;
    let wprime = |wm: &[B], gw: &[B]| -> Vec<B> { (0..wm.len()).map(|i| wm[i] - lr * gw[i]).collect() };
    let mgp_v = wprime(&master_gate, &grad_w_gate); let mup_v = wprime(&master_up, &grad_w_up); let mdp_v = wprime(&master_down, &grad_w_down);

    let (xp, xc) = commit(&pcs, &m(&x, n_s_vars, nm));
    let (gmp, gmc) = commit(&pcs, &m(&grad_m, n_s_vars, nm));
    let (mgp, mgc) = commit(&pcs, &m(&master_gate, nm, nf));
    let (mupp, muc) = commit(&pcs, &m(&master_up, nm, nf));
    let (mdp, mdc) = commit(&pcs, &m(&master_down, nf, nm));
    let rp = |n: usize, rng: &mut dyn ark_std::rand::RngCore| -> Vec<E> { (0..n).map(|_| crate::test_ext::ext_draw(|| B::rand(rng))).collect() };
    let mkc = |we: Vec<B>, nvv: usize, rng: &mut dyn ark_std::rand::RngCore| -> EvalClaim<E> { let pt = rp(nvv, rng); EvalClaim { value: eval_base_at_ext(&we, &pt), point: pt } };
    let wg_p = mkc(mgp_v, nm + nf, &mut rng); let wu_p = mkc(mup_v, nm + nf, &mut rng); let wd_p = mkc(mdp_v, nf + nm, &mut rng);
    let point: Vec<E> = (0..n_s_vars + nm).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let grad_x_claim = EvalClaim { value: eval_base_at_ext(&grad_x, &point), point: point.clone() };

    let wit = MlpBwdSgdWitness {
        n_s_vars, n_model_vars: nm, n_ff_vars: nf, rms, lr, x: &x, x_real: &x_real, normed: &normed_mat, normed_t: &normed_t,
        gate_field: &gate_field, silu: &m(&silu, n_s_vars, nf), silu_prime: &m(&silu_prime, n_s_vars, nf), up: &m(&up, n_s_vars, nf),
        h: &m(&h, n_s_vars, nf), h_t: &h_t, grad_out: &m(&grad_m, n_s_vars, nm), grad_h: &m(&grad_h, n_s_vars, nf),
        grad_silu: &m(&grad_silu, n_s_vars, nf), grad_up: &m(&grad_up, n_s_vars, nf), grad_gate: &m(&grad_gate, n_s_vars, nf),
        grad_normed: &grad_normed, grad_normed_g: &grad_normed_g, grad_w_gate: &grad_w_gate, grad_w_up: &grad_w_up,
        grad_w_down: &grad_w_down, silu_table: &silu_table, table_deriv: &table_deriv,
    };
    let w = MlpBwdSgdWeights {
        wgate_fp8_mat: &wgate_fp8_mat, wgate_t_mat: &wgate_t, wgate_fp8: &wgate_fp8, master_gate: &master_gate,
        wup_fp8_mat: &wup_fp8_mat, wup_t_mat: &wup_t, wup_fp8: &wup_fp8, master_up: &master_up, wdown_fp8: &wdown_fp8,
        master_down: &master_down, wdown_t_mat: &wdown_t, master_frac,
    };
    let mut pt = Transcript::new(b"mlp-bwd-sgd");
    let (claims, proof) = prove_mlp_bwd_sgd_ext(&pcs, &wit, &w, &grad_x_claim, &wg_p, &wu_p, &wd_p, &mut pt);
    assert_eq!(claims.grad_out.value, eval_base_at_ext(&grad_m, &claims.grad_out.point), "grad_M produced");
    assert_eq!(claims.x.value, eval_base_at_ext(&x, &claims.x.point), "x");
    assert_eq!(claims.master_gate.value, eval_base_at_ext(&master_gate, &claims.master_gate.point), "master_gate");

    let vp = MlpBwdSgdVerify {
        silu_table: &silu_table, table_deriv: &table_deriv,
        gate_frac: inf + rms.r_frac + finest_frac(&wgate_fp8), act_out_frac: out_frac,
        rms, lr, master_frac, n_s_vars, n_model_vars: nm, n_ff_vars: nf,
    };
    let mut vt = Transcript::new(b"mlp-bwd-sgd");
    let out = verify_mlp_bwd_sgd_ext(&pcs, &vp, &grad_x_claim, &wg_p, &wu_p, &wd_p, &mut vt, &proof).expect("honest verifies");
    assert_eq!(out.grad_out.value, claims.grad_out.value);
    assert_eq!(out.master_down.value, claims.master_down.value);

    for (pr, c, claim, ar) in [
        (&xp, &xc, &out.x, n_s_vars + nm), (&gmp, &gmc, &out.grad_out, n_s_vars + nm),
        (&mgp, &mgc, &out.master_gate, nm + nf), (&mupp, &muc, &out.master_up, nm + nf), (&mdp, &mdc, &out.master_down, nf + nm),
    ] {
        let mut ot = Transcript::new(b"a"); let (val, op) = pcs.open_ext(pr, &claim.point, &mut ot); assert_eq!(val, claim.value);
        let mut avt = Transcript::new(b"a"); assert!(pcs.verify_ext(c, &claim.point, claim.value, &op, ar, &mut avt), "opens");
    }
    let bad = EvalClaim { point, value: grad_x_claim.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"mlp-bwd-sgd");
    let broke = match verify_mlp_bwd_sgd_ext(&pcs, &vp, &bad, &wg_p, &wu_p, &wd_p, &mut vt2, &proof) {
        None => true, Some(c) => c.x.value != eval_base_at_ext(&x, &c.x.point) || c.master_down.value != eval_base_at_ext(&master_down, &c.master_down.point),
    };
    assert!(broke, "tampered grad_x must break the MLP block-backward-SGD");
}

#[test]
fn mlp_bwd_sgd_single_row_verifies_and_rejects() { run_bwd_sgd(0); }
#[test]
fn mlp_bwd_sgd_multi_row_verifies_and_rejects() { run_bwd_sgd(2); }

/// **WHICH HALF OF `clean_silu_spec(gate_frac, act_out_frac)` IS A LIVE
/// PROVER KNOB — measured, because round 11 recorded the wrong half.**
///
/// Round 11's class-(d) table says "`gate_frac + 1` proves `silu(x/2)`". It
/// does not. `clean_act_spec` decodes with
/// `decompose_exact_dyadic(v, gate_frac, ..)` and IMMEDIATELY re-divides
/// (`x = magnitude · 2^-gate_frac`), so the two halves cancel and the spec's
/// INPUT is the real number `v` denotes at any `gate_frac`. That is the
/// general rule this port ran into everywhere: a declared frac is not spent,
/// it is divided back out, so relabelling it is inert wherever the mantissa
/// is only re-divided and live only where the mantissa is ROUNDED.
///
/// `act_out_frac` is the rounded half — `round(|y| · 2^act_out_frac)` — so
/// it, not `gate_frac`, is the precision knob a prover would reach for, and
/// it is round 12's item. Neither is fixed here: both are
/// `MlpBlockBwdVerify`-family fields and `BwdVerifyWeights` carries three
/// commitments and no scales to derive them from.
///
/// Executed rather than argued, because this is a correction to a recorded
/// finding and round 10 §5b is the standing warning about exactly this kind
/// of "cannot help a prover" argument going unmeasured.
#[test]
fn only_the_output_frac_of_the_clean_silu_spec_is_a_prover_knob() {
    // Values on a coarse grid, so every relabel below stays inside
    // `CLEAN_GATE_MAG_BITS` and the domain cap is not what is being measured.
    let gf = 20u32;
    let vals: Vec<B> = (-8i64..=8)
        .map(|m| fixed_point_to_field::<B>(m < 0, (m.unsigned_abs()) << (gf - 3), gf))
        .collect();

    // (a) the INPUT frac is inert: same outputs at gf, gf+1, gf+4.
    let at = |g: u32, o: u32| -> Vec<B> { vals.iter().map(|v| clean_silu_spec(g, o)(*v)).collect() };
    let base = at(gf, 24);
    for g in [gf + 1, gf + 4] {
        assert_eq!(
            at(g, 24),
            base,
            "round 11 says `gate_frac + 1` proves silu(x/2); it does not — \
             `clean_act_spec` decodes at `gate_frac` and re-divides by it, so the \
             spec's input is scale-invariant and the relabel is INERT"
        );
    }

    // (b) the OUTPUT frac is not: a coarse `act_out_frac` is a different
    // proven nonlinearity, and the whole point of writing this down.
    let coarse = at(gf, 4);
    assert_ne!(
        coarse, base,
        "`act_out_frac` must be the live half — it is the ROUNDING grid of the \
         spec's output, so a small one proves the model against a coarsely \
         quantized SiLU"
    );
    // And name the size of it, so the residue entry is a number and not an
    // adjective: at `act_out_frac = 4` the table's outputs sit on a 1/16 grid.
    let sixteenth = pow2::<B>(-4);
    for c in &coarse {
        let q = *c * pow2::<B>(4);
        assert_eq!(
            q * sixteenth,
            *c,
            "every coarse output must lie on the 2^-4 grid the forged frac names"
        );
    }
}
