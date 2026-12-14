#![cfg(test)]
// TEST-ONLY IMPORTS, and they live HERE rather than in the file's top
// import block: a column-0 `#[cfg(test)]` used to truncate
// `tcb_scan::production_half` to the header and blind every source scan on
// this file. `production_half` no longer truncates, but a test-only import
// at file scope is still the wrong place for one.
use crate::hash_pcs::MultilinearPcsExt;
use crate::hash_pcs::MultilinearPcsProve;
use super::*;
use crate::hash_pcs::{LigeroPcs, LigeroProverState, MultilinearPcs};
use crate::hash_pcs::LigeroCommitment;
use crate::sumcheck_ext::eval_base_at_ext;
use crate::transpose::transpose_evals;
use ark_ff::UniformRand;
use ark_std::test_rng;

fn commit(pcs: &LigeroPcs, m: &Matrix<B>) -> (LigeroProverState<B>, LigeroCommitment) {
    MultilinearPcs::<B>::commit(pcs, &m.evals, m.n_row_vars + m.n_col_vars)
}
fn sig<R: ark_std::rand::Rng>(rng: &mut R) -> B {
    let v = (i64::from(u16::rand(rng) % 8)) - 4;
    if v >= 0 { B::from(v as u64) } else { -B::from((-v) as u64) }
}

/// The attention-core backward: driver gradient claims (grad_Q/grad_K/grad_V)
/// reduce (commit-nothing) to grad_av + Q/K/V/P; all anchors match the true
/// committed MLEs and open; a tampered grad_Q is rejected.
fn run(n_s_vars: usize) {
    let (ns, nd) = (n_s_vars, 1usize); // S=2^ns, d=2
    let (s, d) = (1usize << ns, 1usize << nd);
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();

    // Q/K/V (S×d), P (S×S softmax weights — arbitrary here; the P=softmax
    // closure layers on in the full block), grad_av (S×d, committed).
    let q: Vec<B> = (0..s * d).map(|_| sig(&mut rng)).collect();
    let k: Vec<B> = (0..s * d).map(|_| sig(&mut rng)).collect();
    let v: Vec<B> = (0..s * d).map(|_| sig(&mut rng)).collect();
    let p: Vec<B> = (0..s * s).map(|_| sig(&mut rng)).collect();
    let grad_av: Vec<B> = (0..s * d).map(|_| sig(&mut rng)).collect();

    // Exact field VJP.
    // grad_P = grad_av·Vᵀ: grad_P[i,j] = Σ_c grad_av[i,c]·V[j,c].
    let mut grad_p = vec![B::from(0u64); s * s];
    for i in 0..s {
        for j in 0..s {
            grad_p[i * s + j] = (0..d).map(|c| grad_av[i * d + c] * v[j * d + c]).sum();
        }
    }
    // grad_scores = d-softmax VJP: grad_scores[i,j] = P[i,j]·(grad_P[i,j] − dot_i).
    let mut grad_scores = vec![B::from(0u64); s * s];
    for i in 0..s {
        let dot: B = (0..s).map(|j| p[i * s + j] * grad_p[i * s + j]).sum();
        for j in 0..s {
            grad_scores[i * s + j] = p[i * s + j] * grad_p[i * s + j] - p[i * s + j] * dot;
        }
    }
    // grad_Q = grad_scores·K: grad_Q[i,c] = Σ_j grad_scores[i,j]·K[j,c].
    let mut grad_q = vec![B::from(0u64); s * d];
    for i in 0..s {
        for c in 0..d {
            grad_q[i * d + c] = (0..s).map(|j| grad_scores[i * s + j] * k[j * d + c]).sum();
        }
    }
    // grad_K = grad_scoresᵀ·Q: grad_K[j,c] = Σ_i grad_scores[i,j]·Q[i,c].
    let mut grad_k = vec![B::from(0u64); s * d];
    for j in 0..s {
        for c in 0..d {
            grad_k[j * d + c] = (0..s).map(|i| grad_scores[i * s + j] * q[i * d + c]).sum();
        }
    }
    // grad_V = Pᵀ·grad_av: grad_V[j,c] = Σ_i P[i,j]·grad_av[i,c].
    let mut grad_v = vec![B::from(0u64); s * d];
    for j in 0..s {
        for c in 0..d {
            grad_v[j * d + c] = (0..s).map(|i| p[i * s + j] * grad_av[i * d + c]).sum();
        }
    }

    // Matrices + transposes the prover consumes.
    let q_mat = Matrix::new(q.clone(), ns, nd);
    let k_mat = Matrix::new(k.clone(), ns, nd);
    let p_mat = Matrix::new(p.clone(), ns, ns);
    let p_t = Matrix::new(transpose_evals(&p, ns, ns), ns, ns);
    let v_t = Matrix::new(transpose_evals(&v, ns, nd), nd, ns);
    let grad_scores_mat = Matrix::new(grad_scores.clone(), ns, ns);
    let grad_scores_t = Matrix::new(transpose_evals(&grad_scores, ns, ns), ns, ns);
    let grad_av_mat = Matrix::new(grad_av.clone(), ns, nd);

    // Commit anchors.
    let (qp, qc) = commit(&pcs, &q_mat);
    let (kp, kc) = commit(&pcs, &k_mat);
    let (vp, vc) = commit(&pcs, &Matrix::new(v.clone(), ns, nd));
    let (pp, pc) = commit(&pcs, &p_mat);
    let (gavp, gavc) = commit(&pcs, &grad_av_mat);
    let _ = (&qp, &kp, &vp, &pp);

    // Driver gradient claims at random points.
    let pt_q: Vec<E> = (0..ns + nd).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let pt_k: Vec<E> = (0..ns + nd).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let pt_v: Vec<E> = (0..ns + nd).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let gq_claim = EvalClaim { point: pt_q.clone(), value: eval_base_at_ext(&grad_q, &pt_q) };
    let gk_claim = EvalClaim { point: pt_k.clone(), value: eval_base_at_ext(&grad_k, &pt_k) };
    let gv_claim = EvalClaim { point: pt_v.clone(), value: eval_base_at_ext(&grad_v, &pt_v) };

    let wit = AttnCoreBwdWitness {
        n_s_vars: ns, n_dim_vars: nd, q: &q_mat, k: &k_mat, v_t: &v_t, p: &p_mat, p_t: &p_t, grad_p: &grad_p,
        grad_scores: &grad_scores_mat, grad_scores_t: &grad_scores_t, grad_av: &grad_av_mat,
    };
    let mut pt = Transcript::new(b"attn-core-bwd");
    let (claims, proof) = prove_attn_core_backward_ext(&wit, 0, &gq_claim, &gk_claim, &gv_claim, &mut pt);
    // Reduced anchors match the true committed MLEs.
    assert_eq!(claims.grad_av.value, eval_base_at_ext(&grad_av, &claims.grad_av.point), "grad_av anchor");
    assert_eq!(claims.q.value, eval_base_at_ext(&q, &claims.q.point), "Q anchor");
    assert_eq!(claims.k.value, eval_base_at_ext(&k, &claims.k.point), "K anchor");
    assert_eq!(claims.v.value, eval_base_at_ext(&v, &claims.v.point), "V anchor");
    assert_eq!(claims.p.value, eval_base_at_ext(&p, &claims.p.point), "P anchor");

    let mut vt = Transcript::new(b"attn-core-bwd");
    let out = verify_attn_core_backward_ext(ns, nd, 0, &gq_claim, &gk_claim, &gv_claim, &mut vt, &proof)
        .expect("honest verifies");
    assert_eq!((out.grad_av.point.clone(), out.grad_av.value), (claims.grad_av.point, claims.grad_av.value));
    assert_eq!(out.q.value, claims.q.value);
    assert_eq!(out.v.value, claims.v.value);

    // Anchors open against their commitments.
    for (name, prover, comm, claim, arity) in [
        ("q", &qp, &qc, &out.q, ns + nd),
        ("k", &kp, &kc, &out.k, ns + nd),
        ("v", &vp, &vc, &out.v, ns + nd),
        ("p", &pp, &pc, &out.p, 2 * ns),
        ("gav", &gavp, &gavc, &out.grad_av, ns + nd),
    ] {
        let mut ot = Transcript::new(b"anchor");
        let (val, op) = pcs.open_ext(prover, &claim.point, &mut ot);
        assert_eq!(val, claim.value, "{name} open value");
        let mut avt = Transcript::new(b"anchor");
        assert!(pcs.verify_ext(comm, &claim.point, claim.value, &op, arity, &mut avt), "{name} opens");
    }

    // Tampered grad_Q → the reduced anchors no longer match / verify fails.
    let bad = EvalClaim { point: pt_q, value: gq_claim.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"attn-core-bwd");
    let broke = match verify_attn_core_backward_ext(ns, nd, 0, &bad, &gk_claim, &gv_claim, &mut vt2, &proof) {
        None => true,
        Some(c) => {
            c.k.value != eval_base_at_ext(&k, &c.k.point) || c.grad_av.value != eval_base_at_ext(&grad_av, &c.grad_av.point)
        }
    };
    assert!(broke, "tampered grad_Q must break the reduction");
}

#[test]
fn attn_core_backward_verifies_and_rejects() {
    run(2);
}

#[test]
fn attn_core_backward_single_row_verifies_and_rejects() {
    run(1);
}

/// The attention projections backward: grad_x reduces to grad_Q/grad_K/grad_V
/// (matching their true MLEs) + x, opening x + Wq/Wk/Wv; tampered grad_x
/// rejected. Its grad_Q/grad_K/grad_V outputs are the core backward's drivers.
fn run_proj(n_s_vars: usize) {
    use crate::bf16::Bf16;
    use crate::wide::{fixed_point_to_field, pow2};
    let (ns, nm, nd) = (n_s_vars, 2usize, 1usize); // dm=4, d=2
    let (s, dm, d) = (1usize << ns, 1usize << nm, 1usize << nd);
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();

    let x_bf16: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
    let x: Vec<B> = x_bf16.iter().map(|q| q.to_field::<B>()).collect();
    let x_real: Vec<f64> = x_bf16.iter().map(|q| q.dequantize()).collect();
    let inf = {
        use crate::dyadic::Dyadic;
        x_bf16.iter().map(|b| { let (_, m, k) = b.dyadic(); if m != 0 && k < 0 { (-k) as u32 } else { 0 } }).max().unwrap_or(0).max(1)
    };
    let rms = RmsNormParams { n_col: nm, in_frac: inf, r_frac: 16, eps_magnitude: 1, accuracy_bits: 8 };

    // Wq/Wk/Wv (dm×d) small signed.
    let wq: Vec<B> = (0..dm * d).map(|_| sig(&mut rng)).collect();
    let wk: Vec<B> = (0..dm * d).map(|_| sig(&mut rng)).collect();
    let wv: Vec<B> = (0..dm * d).map(|_| sig(&mut rng)).collect();
    let wq_mat = Matrix::new(wq.clone(), nm, nd);
    let wk_mat = Matrix::new(wk.clone(), nm, nd);
    let wv_mat = Matrix::new(wv.clone(), nm, nd);
    let (wqp, wqc) = commit(&pcs, &wq_mat);
    let (wkp, wkc) = commit(&pcs, &wk_mat);
    let (wvp, wvc) = commit(&pcs, &wv_mat);

    // grad_Q/grad_K/grad_V (S×d) — the produced claims (checked against true MLE).
    let grad_q: Vec<B> = (0..s * d).map(|_| sig(&mut rng)).collect();
    let grad_k: Vec<B> = (0..s * d).map(|_| sig(&mut rng)).collect();
    let grad_v: Vec<B> = (0..s * d).map(|_| sig(&mut rng)).collect();
    // grad_normed_path[i,c] = Σ_j grad_path[i,j]·W[c,j]  (= grad_path·Wᵀ).
    let bwd_in = |grad: &[B], w: &[B]| -> Vec<B> {
        let mut out = vec![B::from(0u64); s * dm];
        for i in 0..s {
            for c in 0..dm {
                out[i * dm + c] = (0..d).map(|j| grad[i * d + j] * w[c * d + j]).sum();
            }
        }
        out
    };
    let grad_normed_q = bwd_in(&grad_q, &wq);
    let grad_normed_k = bwd_in(&grad_k, &wk);
    let grad_normed_v = bwd_in(&grad_v, &wv);
    let grad_normed: Vec<B> = (0..s * dm).map(|i| grad_normed_q[i] + grad_normed_k[i] + grad_normed_v[i]).collect();

    // grad_x = d-RMSNorm VJP of grad_normed.
    let ms_frac = 2 * inf + nm as u32;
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

    let (xp, xc) = commit(&pcs, &Matrix::new(x.clone(), ns, nm));
    let point: Vec<E> = (0..ns + nm).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let grad_x_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&grad_x, &point) };

    let grad_q_mat = Matrix::new(grad_q.clone(), ns, nd);
    let grad_k_mat = Matrix::new(grad_k.clone(), ns, nd);
    let grad_v_mat = Matrix::new(grad_v.clone(), ns, nd);
    let wit = AttnProjBwdWitness {
        n_s_vars: ns, n_model_vars: nm, n_dim_vars: nd, rms, x: &x, x_real: &x_real, grad_normed: &grad_normed,
        grad_normed_q: &grad_normed_q, grad_normed_k: &grad_normed_k, grad_q: &grad_q_mat, grad_k: &grad_k_mat,
        grad_v: &grad_v_mat,
    };
    let weights = AttnProjBwdWeights {
        wq: &wq_mat, wq_prover: &wqp, wk: &wk_mat, wk_prover: &wkp, wv: &wv_mat, wv_prover: &wvp,
    };
    let mut pt = Transcript::new(b"attn-proj-bwd");
    let (claims, proof) = prove_attn_proj_backward_ext(&pcs, &wit, &weights, &grad_x_claim, &mut pt);
    assert_eq!(claims.grad_q.value, eval_base_at_ext(&grad_q, &claims.grad_q.point), "grad_Q");
    assert_eq!(claims.grad_k.value, eval_base_at_ext(&grad_k, &claims.grad_k.point), "grad_K");
    assert_eq!(claims.grad_v.value, eval_base_at_ext(&grad_v, &claims.grad_v.point), "grad_V");
    assert_eq!(claims.x.value, eval_base_at_ext(&x, &claims.x.point), "x");

    let vw = AttnProjBwdVerifyWeights { wq_c: &wqc, wk_c: &wkc, wv_c: &wvc };
    let mut vt = Transcript::new(b"attn-proj-bwd");
    let out = verify_attn_proj_backward_ext(&pcs, ns, nm, nd, &rms, &vw, &grad_x_claim, &mut vt, &proof)
        .expect("honest verifies");
    assert_eq!(out.grad_q.value, claims.grad_q.value);
    assert_eq!(out.grad_v.value, claims.grad_v.value);

    // x + Wq anchors open.
    let mut ot = Transcript::new(b"x-anchor");
    let (val, op) = pcs.open_ext(&xp, &out.x.point, &mut ot);
    assert_eq!(val, out.x.value);
    let mut avt = Transcript::new(b"x-anchor");
    assert!(pcs.verify_ext(&xc, &out.x.point, out.x.value, &op, ns + nm, &mut avt), "x opens");

    // Tampered grad_x → the reduced anchors no longer match.
    let bad = EvalClaim { point, value: grad_x_claim.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"attn-proj-bwd");
    let broke = match verify_attn_proj_backward_ext(&pcs, ns, nm, nd, &rms, &vw, &bad, &mut vt2, &proof) {
        None => true,
        Some(c) => {
            c.x.value != eval_base_at_ext(&x, &c.x.point) || c.grad_q.value != eval_base_at_ext(&grad_q, &c.grad_q.point)
        }
    };
    assert!(broke, "tampered grad_x must break the reduction");
}

#[test]
fn attn_proj_backward_verifies_and_rejects() {
    run_proj(2);
}

#[test]
fn attn_proj_backward_single_row_verifies_and_rejects() {
    run_proj(0);
}

/// The attention Wo (output projection) backward: the core's grad_av claim
/// reduces to the committed grad_out anchor (matching its true MLE) + opens
/// Wo; a tampered grad_av is rejected. grad_av's `[d ++ S]` layout is exactly
/// what the core backward emits, so this chains core→Wo.
fn run_wo(n_s_vars: usize) {
    let (ns, nd, nm) = (n_s_vars, 1usize, 2usize); // d=2, dm=4
    let (s, d, dm) = (1usize << ns, 1usize << nd, 1usize << nm);
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();

    // Wo (d×dm), grad_out (S×dm, committed block output gradient).
    // grad_av = grad_out·Woᵀ:  grad_av[i,c] = Σ_j grad_out[i,j]·Wo[c,j].
    let wo: Vec<B> = (0..d * dm).map(|_| sig(&mut rng)).collect();
    let grad_out: Vec<B> = (0..s * dm).map(|_| sig(&mut rng)).collect();
    let mut grad_av = vec![B::from(0u64); s * d];
    for i in 0..s {
        for c in 0..d {
            grad_av[i * d + c] = (0..dm).map(|j| grad_out[i * dm + j] * wo[c * dm + j]).sum();
        }
    }
    let wo_mat = Matrix::new(wo.clone(), nd, nm);
    let grad_out_mat = Matrix::new(grad_out.clone(), ns, nm);
    let (wop, woc) = commit(&pcs, &wo_mat);
    let (gop, goc) = commit(&pcs, &grad_out_mat);

    // Driver grad_av claim at a random point, layout [d cols ++ S rows].
    let point: Vec<E> = (0..nd + ns).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let grad_av_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&grad_av, &point) };

    let mut pt = Transcript::new(b"attn-wo-bwd");
    let (claim, proof) = prove_attn_wo_backward_ext(&pcs, &grad_out_mat, &wo_mat, &wop, &grad_av_claim, &mut pt);
    assert_eq!(claim.value, eval_base_at_ext(&grad_out, &claim.point), "grad_out anchor");

    let mut vt = Transcript::new(b"attn-wo-bwd");
    let out = verify_attn_wo_backward_ext(&pcs, ns, nm, nd, &woc, &grad_av_claim, &mut vt, &proof)
        .expect("honest verifies");
    assert_eq!(out.value, claim.value);
    assert_eq!(out.point, claim.point);

    // The grad_out anchor opens against its commitment.
    let mut ot = Transcript::new(b"go-anchor");
    let (val, op) = pcs.open_ext(&gop, &out.point, &mut ot);
    assert_eq!(val, out.value);
    let mut avt = Transcript::new(b"go-anchor");
    assert!(pcs.verify_ext(&goc, &out.point, out.value, &op, ns + nm, &mut avt), "grad_out opens");

    // Tampered grad_av → the produced grad_out anchor no longer matches / fails.
    let bad = EvalClaim { point, value: grad_av_claim.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"attn-wo-bwd");
    let broke = match verify_attn_wo_backward_ext(&pcs, ns, nm, nd, &woc, &bad, &mut vt2, &proof) {
        None => true,
        Some(c) => c.value != eval_base_at_ext(&grad_out, &c.point),
    };
    assert!(broke, "tampered grad_av must break the reduction");
}

#[test]
fn attn_wo_backward_verifies_and_rejects() {
    run_wo(2);
}

#[test]
fn attn_wo_backward_single_row_verifies_and_rejects() {
    run_wo(0);
}

/// The RoPE backward: a pre-RoPE gradient claim (grad_X) reduces to the roped
/// gradient claim (grad_Y, matching its true MLE) via the (C, swap(S)) tables;
/// tampered grad_X rejected. grad_Y is the core backward's grad_Q/grad_K driver.
fn run_rope(n_s_vars: usize) {
    let (ns, nd) = (n_s_vars, 2usize); // d=4 (rope acts on adjacent pairs)
    let n = (1usize << ns) * (1usize << nd);
    let mut rng = test_rng();

    // Public rope tables C/S (S×d) + grad_Y (roped gradient, the witness).
    let c: Vec<B> = (0..n).map(|_| sig(&mut rng)).collect();
    let s_tab: Vec<B> = (0..n).map(|_| sig(&mut rng)).collect();
    let grad_y: Vec<B> = (0..n).map(|_| sig(&mut rng)).collect();
    // grad_X_j = C_j·grad_Y_j + S_{j^1}·grad_Y_{j^1}.
    let mut grad_x = vec![B::from(0u64); n];
    for j in 0..n {
        grad_x[j] = c[j] * grad_y[j] + s_tab[j ^ 1] * grad_y[j ^ 1];
    }
    let grad_y_mat = Matrix::new(grad_y.clone(), ns, nd);

    let point: Vec<E> = (0..ns + nd).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let grad_x_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&grad_x, &point) };

    let mut pt = Transcript::new(b"attn-rope-bwd");
    let (claim, proof) = prove_attn_rope_backward_ext(&grad_y_mat, &c, &s_tab, &grad_x_claim, &mut pt);
    assert_eq!(claim.value, eval_base_at_ext(&grad_y, &claim.point), "grad_Y anchor");

    let mut vt = Transcript::new(b"attn-rope-bwd");
    let out = verify_attn_rope_backward_ext(ns + nd, &c, &s_tab, &grad_x_claim, &mut vt, &proof)
        .expect("honest verifies");
    assert_eq!(out.value, claim.value);
    assert_eq!(out.point, claim.point);

    // Tampered grad_X → the produced grad_Y anchor no longer matches / fails.
    let bad = EvalClaim { point, value: grad_x_claim.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"attn-rope-bwd");
    let broke = match verify_attn_rope_backward_ext(ns + nd, &c, &s_tab, &bad, &mut vt2, &proof) {
        None => true,
        Some(c2) => c2.value != eval_base_at_ext(&grad_y, &c2.point),
    };
    assert!(broke, "tampered grad_X must break the reduction");
}

#[test]
fn attn_rope_backward_verifies_and_rejects() {
    run_rope(2);
}

#[test]
fn attn_rope_backward_single_row_verifies_and_rejects() {
    run_rope(0);
}

/// The RoPE-inserted projections backward: a grad_x claim reduces to roped
/// grad_Q/grad_K + grad_V (matching their true MLEs) + x, opening x + Wq/Wk/Wv;
/// the RoPE VJP sits between each projection matmul and the core. Tampered
/// grad_x rejected.
fn run_proj_rope(n_s_vars: usize) {
    use crate::bf16::Bf16;
    use crate::wide::{fixed_point_to_field, pow2};
    let (ns, nm, nd) = (n_s_vars, 2usize, 2usize); // dm=4, d=4 (rope on adjacent pairs)
    let (s, dm, d) = (1usize << ns, 1usize << nm, 1usize << nd);
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();

    let x_bf16: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
    let x: Vec<B> = x_bf16.iter().map(|q| q.to_field::<B>()).collect();
    let x_real: Vec<f64> = x_bf16.iter().map(|q| q.dequantize()).collect();
    let inf = {
        use crate::dyadic::Dyadic;
        x_bf16.iter().map(|b| { let (_, m, k) = b.dyadic(); if m != 0 && k < 0 { (-k) as u32 } else { 0 } }).max().unwrap_or(0).max(1)
    };
    let rms = RmsNormParams { n_col: nm, in_frac: inf, r_frac: 16, eps_magnitude: 1, accuracy_bits: 8 };

    let wq: Vec<B> = (0..dm * d).map(|_| sig(&mut rng)).collect();
    let wk: Vec<B> = (0..dm * d).map(|_| sig(&mut rng)).collect();
    let wv: Vec<B> = (0..dm * d).map(|_| sig(&mut rng)).collect();
    let wq_mat = Matrix::new(wq.clone(), nm, nd);
    let wk_mat = Matrix::new(wk.clone(), nm, nd);
    let wv_mat = Matrix::new(wv.clone(), nm, nd);
    let (wqp, wqc) = commit(&pcs, &wq_mat);
    let (wkp, wkc) = commit(&pcs, &wk_mat);
    let (wvp, wvc) = commit(&pcs, &wv_mat);

    // Public rope tables (arbitrary — the argument proves the linear map).
    let rope_c: Vec<B> = (0..s * d).map(|_| sig(&mut rng)).collect();
    let rope_s: Vec<B> = (0..s * d).map(|_| sig(&mut rng)).collect();

    // Roped Q/K gradients (core drivers) + V gradient (produced claims).
    let grad_q_roped: Vec<B> = (0..s * d).map(|_| sig(&mut rng)).collect();
    let grad_k_roped: Vec<B> = (0..s * d).map(|_| sig(&mut rng)).collect();
    let grad_v: Vec<B> = (0..s * d).map(|_| sig(&mut rng)).collect();
    // Pre-RoPE gradient = Rᵀ·roped: grad_pre[j] = c[j]·g[j] + s[j^1]·g[j^1].
    let rope_bwd = |g: &[B]| -> Vec<B> {
        (0..s * d).map(|j| rope_c[j] * g[j] + rope_s[j ^ 1] * g[j ^ 1]).collect()
    };
    let grad_q_pre = rope_bwd(&grad_q_roped);
    let grad_k_pre = rope_bwd(&grad_k_roped);
    // grad_normed_path = grad_pre·Wᵀ (V uses grad_v directly).
    let bwd_in = |grad: &[B], w: &[B]| -> Vec<B> {
        let mut out = vec![B::from(0u64); s * dm];
        for i in 0..s { for c in 0..dm { out[i * dm + c] = (0..d).map(|j| grad[i * d + j] * w[c * d + j]).sum(); } }
        out
    };
    // Faithful fp8 weight scales: the real grad_normed leg = grad_pre·Wᵀ·2^-s_w.
    // The witness legs are the REAL (scaled-down) contributions so the residual
    // split sums to grad_normed; the argument scales each back by 2^s_w.
    let scales = ProjWeightScales { s_wq: 2, s_wk: 1, s_wv: 3 };
    let scaledown = |v: &[B], s: i32| -> Vec<B> { v.iter().map(|&x| x * pow2::<B>(-s)).collect() };
    let grad_normed_q = scaledown(&bwd_in(&grad_q_pre, &wq), scales.s_wq);
    let grad_normed_k = scaledown(&bwd_in(&grad_k_pre, &wk), scales.s_wk);
    let grad_normed_v = scaledown(&bwd_in(&grad_v, &wv), scales.s_wv);
    let grad_normed: Vec<B> = (0..s * dm).map(|i| grad_normed_q[i] + grad_normed_k[i] + grad_normed_v[i]).collect();

    // grad_x = d-RMSNorm VJP of grad_normed.
    let ms_frac = 2 * inf + nm as u32;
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
        for c in 0..dm { grad_x[r * dm + c] = rf * grad_normed[r * dm + c] - cr * x[r * dm + c]; }
    }

    let point: Vec<E> = (0..ns + nm).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let grad_x_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&grad_x, &point) };

    let grad_q_pre_mat = Matrix::new(grad_q_pre.clone(), ns, nd);
    let grad_k_pre_mat = Matrix::new(grad_k_pre.clone(), ns, nd);
    let grad_v_mat = Matrix::new(grad_v.clone(), ns, nd);
    let grad_q_roped_mat = Matrix::new(grad_q_roped.clone(), ns, nd);
    let grad_k_roped_mat = Matrix::new(grad_k_roped.clone(), ns, nd);
    let wit = AttnProjBwdRopeWitness {
        n_s_vars: ns, n_model_vars: nm, n_dim_vars: nd, rms, x: &x, x_real: &x_real, grad_normed: &grad_normed,
        grad_normed_q: &grad_normed_q, grad_normed_k: &grad_normed_k, grad_q_pre: &grad_q_pre_mat,
        grad_k_pre: &grad_k_pre_mat, grad_v: &grad_v_mat, grad_q_roped: &grad_q_roped_mat,
        grad_k_roped: &grad_k_roped_mat, rope_c: &rope_c, rope_s: &rope_s,
    };
    let weights = AttnProjBwdWeights {
        wq: &wq_mat, wq_prover: &wqp, wk: &wk_mat, wk_prover: &wkp, wv: &wv_mat, wv_prover: &wvp,
    };
    let mut pt = Transcript::new(b"attn-proj-rope-bwd");
    let (claims, proof) = prove_attn_proj_backward_rope_ext(&pcs, &wit, &weights, scales, &grad_x_claim, &mut pt);
    assert_eq!(claims.grad_q.value, eval_base_at_ext(&grad_q_roped, &claims.grad_q.point), "grad_Q roped");
    assert_eq!(claims.grad_k.value, eval_base_at_ext(&grad_k_roped, &claims.grad_k.point), "grad_K roped");
    assert_eq!(claims.grad_v.value, eval_base_at_ext(&grad_v, &claims.grad_v.point), "grad_V");
    assert_eq!(claims.x.value, eval_base_at_ext(&x, &claims.x.point), "x");

    let vw = AttnProjBwdVerifyWeights { wq_c: &wqc, wk_c: &wkc, wv_c: &wvc };
    let mut vt = Transcript::new(b"attn-proj-rope-bwd");
    let out = verify_attn_proj_backward_rope_ext(&pcs, ns, nm, nd, &rms, &vw, scales, &rope_c, &rope_s, &grad_x_claim, &mut vt, &proof)
        .expect("honest verifies");
    assert_eq!(out.grad_q.value, claims.grad_q.value);
    assert_eq!(out.grad_k.value, claims.grad_k.value);
    assert_eq!(out.grad_v.value, claims.grad_v.value);

    // Tampered grad_x → the reduced anchors no longer match.
    let bad = EvalClaim { point, value: grad_x_claim.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"attn-proj-rope-bwd");
    let broke = match verify_attn_proj_backward_rope_ext(&pcs, ns, nm, nd, &rms, &vw, scales, &rope_c, &rope_s, &bad, &mut vt2, &proof) {
        None => true,
        Some(c) => c.x.value != eval_base_at_ext(&x, &c.x.point) || c.grad_q.value != eval_base_at_ext(&grad_q_roped, &c.grad_q.point),
    };
    assert!(broke, "tampered grad_x must break the reduction");
}

#[test]
fn attn_proj_backward_rope_verifies_and_rejects() {
    run_proj_rope(2);
}

#[test]
fn attn_proj_backward_rope_single_row_verifies_and_rejects() {
    run_proj_rope(0);
}

/// The clean attention-block backward spine: a block grad_x claim reduces
/// (commit-nothing interior) to the grad_out anchor + x, opening Wq/Wk/Wv/Wo,
/// with Q/K/V/P committed. Drives the whole projections→core→Wo chain from a
/// single grad_x claim (full backward pass computed exactly in the field);
/// all six anchors match their true committed MLEs and open; tampered grad_x
/// rejected.
fn run_block(n_s_vars: usize) {
    use crate::bf16::Bf16;
    use crate::wide::{fixed_point_to_field, pow2};
    let (ns, nm, nd) = (n_s_vars, 2usize, 1usize); // dm=4, d=2
    let (s, dm, d) = (1usize << ns, 1usize << nm, 1usize << nd);
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();

    // Committed block input x (S×dm, bf16) + RMSNorm params.
    let x_bf16: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
    let x: Vec<B> = x_bf16.iter().map(|q| q.to_field::<B>()).collect();
    let x_real: Vec<f64> = x_bf16.iter().map(|q| q.dequantize()).collect();
    let inf = {
        use crate::dyadic::Dyadic;
        x_bf16.iter().map(|b| { let (_, m, k) = b.dyadic(); if m != 0 && k < 0 { (-k) as u32 } else { 0 } }).max().unwrap_or(0).max(1)
    };
    let rms = RmsNormParams { n_col: nm, in_frac: inf, r_frac: 16, eps_magnitude: 1, accuracy_bits: 8 };

    // Committed weights Wq/Wk/Wv (dm×d), Wo (d×dm) + activations Q/K/V (S×d),
    // P (S×S), grad_out (S×dm) — arbitrary signed (clean, no forward closure).
    let wq: Vec<B> = (0..dm * d).map(|_| sig(&mut rng)).collect();
    let wk: Vec<B> = (0..dm * d).map(|_| sig(&mut rng)).collect();
    let wv: Vec<B> = (0..dm * d).map(|_| sig(&mut rng)).collect();
    let wo: Vec<B> = (0..d * dm).map(|_| sig(&mut rng)).collect();
    let q: Vec<B> = (0..s * d).map(|_| sig(&mut rng)).collect();
    let k: Vec<B> = (0..s * d).map(|_| sig(&mut rng)).collect();
    let v: Vec<B> = (0..s * d).map(|_| sig(&mut rng)).collect();
    let p: Vec<B> = (0..s * s).map(|_| sig(&mut rng)).collect();
    let grad_out: Vec<B> = (0..s * dm).map(|_| sig(&mut rng)).collect();

    // ---- full backward pass, data flow output→input ----
    // grad_av = grad_out·Woᵀ.
    let mut grad_av = vec![B::from(0u64); s * d];
    for i in 0..s { for c in 0..d { grad_av[i * d + c] = (0..dm).map(|j| grad_out[i * dm + j] * wo[c * dm + j]).sum(); } }
    // grad_P = grad_av·Vᵀ.
    let mut grad_p = vec![B::from(0u64); s * s];
    for i in 0..s { for j in 0..s { grad_p[i * s + j] = (0..d).map(|c| grad_av[i * d + c] * v[j * d + c]).sum(); } }
    // grad_V = Pᵀ·grad_av.
    let mut grad_v = vec![B::from(0u64); s * d];
    for j in 0..s { for c in 0..d { grad_v[j * d + c] = (0..s).map(|i| p[i * s + j] * grad_av[i * d + c]).sum(); } }
    // grad_scores = d-softmax(P, grad_P).
    let mut grad_scores = vec![B::from(0u64); s * s];
    for i in 0..s {
        let dot: B = (0..s).map(|j| p[i * s + j] * grad_p[i * s + j]).sum();
        for j in 0..s { grad_scores[i * s + j] = p[i * s + j] * grad_p[i * s + j] - p[i * s + j] * dot; }
    }
    // grad_Q = grad_scores·K; grad_K = grad_scoresᵀ·Q.
    let mut grad_q = vec![B::from(0u64); s * d];
    for i in 0..s { for c in 0..d { grad_q[i * d + c] = (0..s).map(|j| grad_scores[i * s + j] * k[j * d + c]).sum(); } }
    let mut grad_k = vec![B::from(0u64); s * d];
    for j in 0..s { for c in 0..d { grad_k[j * d + c] = (0..s).map(|i| grad_scores[i * s + j] * q[i * d + c]).sum(); } }
    // grad_normed_{q,k,v} = grad_{Q,K,V}·W{q,k,v}ᵀ; grad_normed = sum.
    let bwd_in = |grad: &[B], w: &[B]| -> Vec<B> {
        let mut out = vec![B::from(0u64); s * dm];
        for i in 0..s { for c in 0..dm { out[i * dm + c] = (0..d).map(|j| grad[i * d + j] * w[c * d + j]).sum(); } }
        out
    };
    let grad_normed_q = bwd_in(&grad_q, &wq);
    let grad_normed_k = bwd_in(&grad_k, &wk);
    let grad_normed_v = bwd_in(&grad_v, &wv);
    let grad_normed: Vec<B> = (0..s * dm).map(|i| grad_normed_q[i] + grad_normed_k[i] + grad_normed_v[i]).collect();
    // grad_x = d-RMSNorm(x, grad_normed).
    let ms_frac = 2 * inf + nm as u32;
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
        for c in 0..dm { grad_x[r * dm + c] = rf * grad_normed[r * dm + c] - cr * x[r * dm + c]; }
    }

    // Matrices + transposes.
    let q_mat = Matrix::new(q.clone(), ns, nd);
    let k_mat = Matrix::new(k.clone(), ns, nd);
    let v_mat = Matrix::new(v.clone(), ns, nd);
    let p_mat = Matrix::new(p.clone(), ns, ns);
    let p_t = Matrix::new(transpose_evals(&p, ns, ns), ns, ns);
    let v_t = Matrix::new(transpose_evals(&v, ns, nd), nd, ns);
    let grad_scores_mat = Matrix::new(grad_scores.clone(), ns, ns);
    let grad_scores_t = Matrix::new(transpose_evals(&grad_scores, ns, ns), ns, ns);
    let grad_av_mat = Matrix::new(grad_av.clone(), ns, nd);
    let grad_q_mat = Matrix::new(grad_q.clone(), ns, nd);
    let grad_k_mat = Matrix::new(grad_k.clone(), ns, nd);
    let grad_v_mat = Matrix::new(grad_v.clone(), ns, nd);
    let grad_out_mat = Matrix::new(grad_out.clone(), ns, nm);
    let wq_mat = Matrix::new(wq.clone(), nm, nd);
    let wk_mat = Matrix::new(wk.clone(), nm, nd);
    let wv_mat = Matrix::new(wv.clone(), nm, nd);
    let wo_mat = Matrix::new(wo.clone(), nd, nm);

    // Commit anchors.
    let (xp, xc) = commit(&pcs, &Matrix::new(x.clone(), ns, nm));
    let (wqp, wqc) = commit(&pcs, &wq_mat);
    let (wkp, wkc) = commit(&pcs, &wk_mat);
    let (wvp, wvc) = commit(&pcs, &wv_mat);
    let (wop, woc) = commit(&pcs, &wo_mat);
    let (qp, qc) = commit(&pcs, &q_mat);
    let (kp, kc) = commit(&pcs, &k_mat);
    let (vp, vc) = commit(&pcs, &v_mat);
    let (pp, pc) = commit(&pcs, &p_mat);
    let (gop, goc) = commit(&pcs, &grad_out_mat);

    let point: Vec<E> = (0..ns + nm).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let grad_x_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&grad_x, &point) };

    let wit = AttnBlockBwdWitness {
        n_s_vars: ns, n_model_vars: nm, n_dim_vars: nd, rms, x: &x, x_real: &x_real, grad_normed: &grad_normed,
        grad_normed_q: &grad_normed_q, grad_normed_k: &grad_normed_k, grad_q: &grad_q_mat, grad_k: &grad_k_mat,
        grad_v: &grad_v_mat, q: &q_mat, k: &k_mat, v_t: &v_t, p: &p_mat, p_t: &p_t, grad_p: &grad_p,
        grad_scores: &grad_scores_mat, grad_scores_t: &grad_scores_t, grad_av: &grad_av_mat, grad_out: &grad_out_mat,
    };
    let weights = AttnBlockBwdWeights {
        wq: &wq_mat, wq_prover: &wqp, wk: &wk_mat, wk_prover: &wkp, wv: &wv_mat, wv_prover: &wvp, wo: &wo_mat,
        wo_prover: &wop,
    };
    let mut pt = Transcript::new(b"attn-block-bwd");
    let (claims, proof) = prove_attn_block_backward_ext(&pcs, &wit, &weights, &grad_x_claim, &mut pt);
    assert_eq!(claims.grad_out.value, eval_base_at_ext(&grad_out, &claims.grad_out.point), "grad_out");
    assert_eq!(claims.x.value, eval_base_at_ext(&x, &claims.x.point), "x");
    assert_eq!(claims.q.value, eval_base_at_ext(&q, &claims.q.point), "Q");
    assert_eq!(claims.k.value, eval_base_at_ext(&k, &claims.k.point), "K");
    assert_eq!(claims.v.value, eval_base_at_ext(&v, &claims.v.point), "V");
    assert_eq!(claims.p.value, eval_base_at_ext(&p, &claims.p.point), "P");

    let vw = AttnBlockBwdVerifyWeights { wq_c: &wqc, wk_c: &wkc, wv_c: &wvc, wo_c: &woc };
    let mut vt = Transcript::new(b"attn-block-bwd");
    let out = verify_attn_block_backward_ext(&pcs, ns, nm, nd, &rms, &vw, &grad_x_claim, &mut vt, &proof)
        .expect("honest verifies");
    assert_eq!(out.grad_out.value, claims.grad_out.value);
    assert_eq!(out.x.value, claims.x.value);
    assert_eq!(out.p.value, claims.p.value);

    // Anchors open against their commitments.
    for (name, prover, comm, claim, arity) in [
        ("x", &xp, &xc, &out.x, ns + nm),
        ("q", &qp, &qc, &out.q, ns + nd),
        ("k", &kp, &kc, &out.k, ns + nd),
        ("v", &vp, &vc, &out.v, ns + nd),
        ("p", &pp, &pc, &out.p, 2 * ns),
        ("grad_out", &gop, &goc, &out.grad_out, ns + nm),
    ] {
        let mut ot = Transcript::new(b"anchor");
        let (val, op) = pcs.open_ext(prover, &claim.point, &mut ot);
        assert_eq!(val, claim.value, "{name} open value");
        let mut avt = Transcript::new(b"anchor");
        assert!(pcs.verify_ext(comm, &claim.point, claim.value, &op, arity, &mut avt), "{name} opens");
    }

    // Tampered grad_x → the reduced anchors no longer match / verify fails.
    let bad = EvalClaim { point, value: grad_x_claim.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"attn-block-bwd");
    let broke = match verify_attn_block_backward_ext(&pcs, ns, nm, nd, &rms, &vw, &bad, &mut vt2, &proof) {
        None => true,
        Some(c) => {
            c.grad_out.value != eval_base_at_ext(&grad_out, &c.grad_out.point)
                || c.x.value != eval_base_at_ext(&x, &c.x.point)
        }
    };
    assert!(broke, "tampered grad_x must break the reduction");
}

#[test]
fn attn_block_backward_verifies_and_rejects() {
    run_block(2);
}

#[test]
fn attn_block_backward_two_row_verifies_and_rejects() {
    run_block(1);
}

/// The softmax/P forward-closure: from a consistent faithful forward (scores =
/// Q·Kᵀ, scaled, unnormalized exp, per-row Σexp, P = round(exp·2^pf/Σexp)), a P
/// claim reduces to Q + Kᵀ claims matching their true committed MLEs; the honest
/// closure verifies (binding Σexp to the wide-exp reveal); a tampered P is
/// rejected. This is the piece that makes the attention block fully
/// commit-nothing (P need not be committed).
fn run_softmax_close(n_s_vars: usize) {
    use crate::attention::AttentionConfig;
    use crate::matmul::matmul;
    let (ns, nd) = (n_s_vars, 2usize); // S=2^ns, d=4
    let (s, d) = (1usize << ns, 1usize << nd);
    let mut rng = test_rng();

    // Small signed Q (S×d) and Kᵀ (d×S) → integer scores (stand-ins for the
    // post-RoPE-cast operands; their fp8/rope closure is a separate piece).
    let q: Vec<B> = (0..s * d).map(|_| sig(&mut rng)).collect();
    let kt: Vec<B> = (0..d * s).map(|_| sig(&mut rng)).collect();
    let q_mat = Matrix::new(q.clone(), ns, nd);
    let kt_mat = Matrix::new(kt.clone(), nd, ns);
    let scores = matmul(&q_mat, &kt_mat); // S×S

    let half = (nd as u32) / 2;
    let attn_cfg = AttentionConfig::with_causal(ns, nd, true);
    let tables = WideExpTables::<B>::new(attn_cfg.exp_cfg);
    let mask_off = pow2::<B>(crate::attention::CAUSAL_MASK_MAGNITUDE_LOG2 as i32);
    let mut mask = vec![B::from(0u64); s * s];
    for i in 0..s {
        for j in 0..s {
            mask[i * s + j] = if j > i { -mask_off } else { B::from(0u64) };
        }
    }
    // scaled = scores·2^-½ + causal_mask.
    let mut scaled = vec![B::from(0u64); s * s];
    for i in 0..s {
        for j in 0..s {
            scaled[i * s + j] = scores.evals[i * s + j] * pow2::<B>(-(half as i32)) + mask[i * s + j];
        }
    }
    // Unnormalized exp + per-row Σexp (the Goldilocks-safe rescale chain).
    let mut exp_int = vec![0i128; s * s];
    let mut sum_exp_int = vec![0u128; s];
    for i in 0..s {
        let (_m, digits) = crate::wide_exp::score_digits(&scaled[i * s..(i + 1) * s], &attn_cfg.exp_cfg);
        for j in 0..s {
            let e = tables.exp_fixed_from_digits(&digits[j]);
            exp_int[i * s + j] = e as i128;
            sum_exp_int[i] += e as u128;
        }
    }
    let sum_exp_field: Vec<B> = sum_exp_int.iter().map(|&d| B::from(d as u64)).collect();

    // P = round(exp·2^pf / Σexp)·2^-pf (the materialized softmax weights).
    let p_frac = 16u32;
    let inv = pow2::<B>(-(p_frac as i32));
    let mut p = vec![B::from(0u64); s * s];
    for i in 0..s {
        let dd = sum_exp_int[i] as i128;
        for j in 0..s {
            let qv = crate::stark::requant_ext::round_div_i128(exp_int[i * s + j] << p_frac, dd);
            p[i * s + j] = if qv >= 0 { B::from(qv as u64) * inv } else { -B::from((-qv) as u64) * inv };
        }
    }

    let point: Vec<E> = (0..2 * ns).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let p_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&p, &point) };

    let wit = AttnSoftmaxFwdCloseWitness {
        n_s_vars: ns, n_dim_vars: nd, exp_int: &exp_int, sum_exp_int: &sum_exp_int,
        sum_exp_field: &sum_exp_field, p_frac, scaled: &scaled, q: &q_mat, kt: &kt_mat,
    };
    let mut pt = Transcript::new(b"attn-softmax-close");
    let (q_claim, kt_claim, proof) =
        prove_attn_softmax_forward_close_ext(&wit, &tables, &mask, half, &p_claim, &mut pt);
    assert_eq!(q_claim.value, eval_base_at_ext(&q, &q_claim.point), "Q anchor");
    assert_eq!(kt_claim.value, eval_base_at_ext(&kt, &kt_claim.point), "Kᵀ anchor");

    let mut vt = Transcript::new(b"attn-softmax-close");
    let (vq, vk) = verify_attn_softmax_forward_close_ext(
        ns, nd, &tables, half, p_frac, &p_claim, &mut vt, &proof,
    )
    .expect("honest closure verifies");
    assert_eq!(vq.value, q_claim.value);
    assert_eq!(vk.value, kt_claim.value);

    // Tampered P → the reduced Q/Kᵀ anchors no longer match / verify fails.
    let bad = EvalClaim { point, value: p_claim.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"attn-softmax-close");
    let broke = match verify_attn_softmax_forward_close_ext(
        ns, nd, &tables, half, p_frac, &bad, &mut vt2, &proof,
    ) {
        None => true,
        Some((cq, ck)) => {
            cq.value != eval_base_at_ext(&q, &cq.point) || ck.value != eval_base_at_ext(&kt, &ck.point)
        }
    };
    assert!(broke, "tampered P must break the closure");
}

/// The clean attention-block SGD step: from Wq'/Wk'/Wv'/Wo' + committed
/// grad_out, reduce to x/grad_out/P/Wq/Wk/Wv/Wo anchors (SGD splits +
/// weight-grad matmuls + gradient diamond + forward closure). All seven anchors
/// match their committed MLEs and open; a tampered Wo' claim is rejected. THE
/// attention-block training analogue of the MLP SGD step.
fn run_sgd(n_s_vars: usize) {
    use crate::bf16::Bf16;
    use crate::transpose::transpose_evals;
    use crate::wide::{fixed_point_to_field, pow2};
    let (ns, nm, nd) = (n_s_vars, 2usize, 1usize); // dm=4, d=2
    let (s, dm, d) = (1usize << ns, 1usize << nm, 1usize << nd);
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();
    let lr = pow2::<B>(-10);

    // x (bf16) + RMSNorm params + normed = RMSNorm(x).
    let x_bf16: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
    let x: Vec<B> = x_bf16.iter().map(|q| q.to_field::<B>()).collect();
    let x_real: Vec<f64> = x_bf16.iter().map(|q| q.dequantize()).collect();
    let inf = {
        use crate::dyadic::Dyadic;
        x_bf16.iter().map(|b| { let (_, m, k) = b.dyadic(); if m != 0 && k < 0 { (-k) as u32 } else { 0 } }).max().unwrap_or(0).max(1)
    };
    let rms = RmsNormParams { n_col: nm, in_frac: inf, r_frac: 16, eps_magnitude: 1, accuracy_bits: 8 };
    let ms_frac = 2 * inf + nm as u32;
    let eps_field: B = fixed_point_to_field(false, 1, ms_frac);
    let inv_n = pow2::<B>(-(nm as i32));
    let mut normed = vec![B::from(0u64); s * dm];
    for r in 0..s {
        let ss: B = x[r * dm..(r + 1) * dm].iter().map(|&v| v * v).sum();
        let s_field = ss * inv_n + eps_field;
        let rr = &x_real[r * dm..(r + 1) * dm];
        let s_real = rr.iter().map(|v| v * v).sum::<f64>() / dm as f64 + 1.0 / 2f64.powi(ms_frac as i32);
        let rmv = rms.prove_rsqrt_at(s_field, s_real, ms_frac);
        let rf: B = fixed_point_to_field(false, rmv, rms.r_frac);
        for c in 0..dm { normed[r * dm + c] = x[r * dm + c] * rf; }
    }

    // Weights (committed): Wq/Wk/Wv (dm×d), Wo (d×dm). P committed arbitrary.
    let wq: Vec<B> = (0..dm * d).map(|_| sig(&mut rng)).collect();
    let wk: Vec<B> = (0..dm * d).map(|_| sig(&mut rng)).collect();
    let wv: Vec<B> = (0..dm * d).map(|_| sig(&mut rng)).collect();
    let wo: Vec<B> = (0..d * dm).map(|_| sig(&mut rng)).collect();
    let p: Vec<B> = (0..s * s).map(|_| sig(&mut rng)).collect();
    // Forward: Q/K/V = normed·W; av = P·V; (out = av·Wo, not needed explicitly).
    let proj = |w: &[B]| -> Vec<B> {
        let mut o = vec![B::from(0u64); s * d];
        for i in 0..s { for c in 0..d { o[i * d + c] = (0..dm).map(|a| normed[i * dm + a] * w[a * d + c]).sum(); } }
        o
    };
    let q = proj(&wq);
    let k = proj(&wk);
    let v = proj(&wv);
    let mut av = vec![B::from(0u64); s * d];
    for i in 0..s { for c in 0..d { av[i * d + c] = (0..s).map(|j| p[i * s + j] * v[j * d + c]).sum(); } }

    // grad_out (committed) → full backward.
    let grad_out: Vec<B> = (0..s * dm).map(|_| sig(&mut rng)).collect();
    let mut grad_av = vec![B::from(0u64); s * d];
    for i in 0..s { for c in 0..d { grad_av[i * d + c] = (0..dm).map(|j| grad_out[i * dm + j] * wo[c * dm + j]).sum(); } }
    let mut grad_p = vec![B::from(0u64); s * s];
    for i in 0..s { for j in 0..s { grad_p[i * s + j] = (0..d).map(|c| grad_av[i * d + c] * v[j * d + c]).sum(); } }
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
    // weight grads.
    let wgrad_in = |grad: &[B]| -> Vec<B> { // normedᵀ·grad : dm×d
        let mut o = vec![B::from(0u64); dm * d];
        for a in 0..dm { for c in 0..d { o[a * d + c] = (0..s).map(|i| normed[i * dm + a] * grad[i * d + c]).sum(); } }
        o
    };
    let grad_w_q = wgrad_in(&grad_q);
    let grad_w_k = wgrad_in(&grad_k);
    let grad_w_v = wgrad_in(&grad_v);
    let mut grad_w_o = vec![B::from(0u64); d * dm]; // avᵀ·grad_out : d×dm
    for c in 0..d { for j in 0..dm { grad_w_o[c * dm + j] = (0..s).map(|i| av[i * d + c] * grad_out[i * dm + j]).sum(); } }

    // Matrices + transposes.
    let m = |e: &[B], nr: usize, nc: usize| Matrix::new(e.to_vec(), nr, nc);
    let normed_m = m(&normed, ns, nm);
    let normed_t = Matrix::new(transpose_evals(&normed, ns, nm), nm, ns);
    let (q_m, k_m, v_m) = (m(&q, ns, nd), m(&k, ns, nd), m(&v, ns, nd));
    let v_t = Matrix::new(transpose_evals(&v, ns, nd), nd, ns);
    let p_m = m(&p, ns, ns);
    let p_t = Matrix::new(transpose_evals(&p, ns, ns), ns, ns);
    let av_m = m(&av, ns, nd);
    let av_t = Matrix::new(transpose_evals(&av, ns, nd), nd, ns);
    let grad_out_m = m(&grad_out, ns, nm);
    let grad_av_m = m(&grad_av, ns, nd);
    let gs_m = m(&grad_scores, ns, ns);
    let gs_t = Matrix::new(transpose_evals(&grad_scores, ns, ns), ns, ns);
    let (gq_m, gk_m, gv_m) = (m(&grad_q, ns, nd), m(&grad_k, ns, nd), m(&grad_v, ns, nd));
    let (wq_m, wk_m, wv_m, wo_m) = (m(&wq, nm, nd), m(&wk, nm, nd), m(&wv, nm, nd), m(&wo, nd, nm));

    // Commit anchors (original weights, grad_out, P, x).
    let (wqp, wqc) = commit(&pcs, &wq_m);
    let (wkp, wkc) = commit(&pcs, &wk_m);
    let (wvp, wvc) = commit(&pcs, &wv_m);
    let (wop, woc) = commit(&pcs, &wo_m);
    let (gop, goc) = commit(&pcs, &grad_out_m);
    let (ppp, ppc) = commit(&pcs, &p_m);
    let (xp, xc) = commit(&pcs, &Matrix::new(x.clone(), ns, nm));

    // W' = W − lr·grad_W; W'-claims at random points.
    let wprime = |w: &[B], gw: &[B]| -> Vec<B> { (0..w.len()).map(|i| w[i] - lr * gw[i]).collect() };
    let (wqp_e, wkp_e, wvp_e) = (wprime(&wq, &grad_w_q), wprime(&wk, &grad_w_k), wprime(&wv, &grad_w_v));
    let wop_e = wprime(&wo, &grad_w_o);
    let rp = |n: usize, rng: &mut dyn ark_std::rand::RngCore| -> Vec<E> { (0..n).map(|_| crate::test_ext::ext_draw(|| B::rand(rng))).collect() };
    let ptq = rp(nm + nd, &mut rng); let ptk = rp(nm + nd, &mut rng); let ptv = rp(nm + nd, &mut rng); let pto = rp(nd + nm, &mut rng);
    let wq_prime = EvalClaim { value: eval_base_at_ext(&wqp_e, &ptq), point: ptq };
    let wk_prime = EvalClaim { value: eval_base_at_ext(&wkp_e, &ptk), point: ptk };
    let wv_prime = EvalClaim { value: eval_base_at_ext(&wvp_e, &ptv), point: ptv };
    let wo_prime = EvalClaim { value: eval_base_at_ext(&wop_e, &pto), point: pto.clone() };

    let bw = AttnBlockBwdWeights {
        wq: &wq_m, wq_prover: &wqp, wk: &wk_m, wk_prover: &wkp, wv: &wv_m, wv_prover: &wvp, wo: &wo_m, wo_prover: &wop,
    };
    let wit = AttnBlockSgdWitness {
        n_s_vars: ns, n_model_vars: nm, n_dim_vars: nd, rms, lr, x: &x, x_real: &x_real, normed: &normed_m,
        normed_t: &normed_t, q: &q_m, k: &k_m, v: &v_m, v_t: &v_t, p: &p_m, p_t: &p_t, av: &av_m, av_t: &av_t,
        grad_out: &grad_out_m, grad_av: &grad_av_m, grad_p: &grad_p, grad_scores: &gs_m, grad_scores_t: &gs_t,
        grad_q: &gq_m, grad_k: &gk_m, grad_v: &gv_m, grad_w_q: &grad_w_q, grad_w_k: &grad_w_k, grad_w_v: &grad_w_v,
        grad_w_o: &grad_w_o, w: &bw,
    };
    let mut pt = Transcript::new(b"attn-sgd");
    let (claims, proof) =
        prove_attn_block_sgd_step_ext(&pcs, &wit, &wq_prime, &wk_prime, &wv_prime, &wo_prime, &mut pt);
    // All anchors match their committed MLEs.
    assert_eq!(claims.x.value, eval_base_at_ext(&x, &claims.x.point), "x");
    assert_eq!(claims.grad_out.value, eval_base_at_ext(&grad_out, &claims.grad_out.point), "grad_out");
    assert_eq!(claims.p.value, eval_base_at_ext(&p, &claims.p.point), "P");
    assert_eq!(claims.wq.value, eval_base_at_ext(&wq, &claims.wq.point), "Wq");
    assert_eq!(claims.wo.value, eval_base_at_ext(&wo, &claims.wo.point), "Wo");

    let vw = AttnBlockBwdVerifyWeights { wq_c: &wqc, wk_c: &wkc, wv_c: &wvc, wo_c: &woc };
    let vp = AttnBlockSgdVerify { weights: &vw, rms, lr, n_s_vars: ns, n_model_vars: nm, n_dim_vars: nd };
    let mut vt = Transcript::new(b"attn-sgd");
    let out = verify_attn_block_sgd_step_ext(&pcs, &vp, &wq_prime, &wk_prime, &wv_prime, &wo_prime, &mut vt, &proof)
        .expect("honest SGD step verifies");
    assert_eq!(out.x.value, claims.x.value);
    assert_eq!(out.wo.value, claims.wo.value);

    // Anchors open against their commitments.
    for (name, prover, comm, claim, arity) in [
        ("x", &xp, &xc, &out.x, ns + nm),
        ("grad_out", &gop, &goc, &out.grad_out, ns + nm),
        ("p", &ppp, &ppc, &out.p, 2 * ns),
        ("wq", &wqp, &wqc, &out.wq, nm + nd),
        ("wk", &wkp, &wkc, &out.wk, nm + nd),
        ("wv", &wvp, &wvc, &out.wv, nm + nd),
        ("wo", &wop, &woc, &out.wo, nd + nm),
    ] {
        let mut ot = Transcript::new(b"anchor");
        let (val, op) = pcs.open_ext(prover, &claim.point, &mut ot);
        assert_eq!(val, claim.value, "{name} open value");
        let mut avt = Transcript::new(b"anchor");
        assert!(pcs.verify_ext(comm, &claim.point, claim.value, &op, arity, &mut avt), "{name} opens");
    }

    // Tampered Wo' claim → anchors no longer match / verify fails.
    let bad = EvalClaim { point: pto, value: wo_prime.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"attn-sgd");
    let broke = match verify_attn_block_sgd_step_ext(&pcs, &vp, &wq_prime, &wk_prime, &wv_prime, &bad, &mut vt2, &proof) {
        None => true,
        Some(c) => c.wo.value != eval_base_at_ext(&wo, &c.wo.point) || c.x.value != eval_base_at_ext(&x, &c.x.point),
    };
    assert!(broke, "tampered Wo' must break the SGD step");
}

#[test]
fn attn_block_sgd_step_verifies_and_rejects() {
    run_sgd(2);
}

#[test]
fn attn_block_sgd_step_single_row_verifies_and_rejects() {
    run_sgd(1);
}

/// PROVEN attention-block SGD step with fp32 MASTER WEIGHTS (weight-only quant,
/// clean diamond): the four master W_m'-claims reduce to committed x + grad_out
/// + P + masters, with the forward using fp8(master) as VIRTUAL weights tied
/// back by rounding casts; updates exact on the fine master grid. All anchors
/// match + open; tampered master Wo' rejected. Underflow-safe attention step.
fn run_master_sgd(n_s_vars: usize) {
    use crate::bf16::Bf16;
    use crate::transpose::transpose_evals;
    use crate::wide::{fixed_point_to_field, pow2};
    let (ns, nm, nd) = (n_s_vars, 2usize, 1usize); // dm=4, d=2
    let (s, dm, d) = (1usize << ns, 1usize << nm, 1usize << nd);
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
    let ms_frac = 2 * inf + nm as u32;
    let eps_field: B = fixed_point_to_field(false, 1, ms_frac);
    let inv_n = pow2::<B>(-(nm as i32));
    let mut normed = vec![B::from(0u64); s * dm];
    for r in 0..s {
        let ss: B = x[r * dm..(r + 1) * dm].iter().map(|&v| v * v).sum();
        let s_field = ss * inv_n + eps_field;
        let rr = &x_real[r * dm..(r + 1) * dm];
        let s_real = rr.iter().map(|v| v * v).sum::<f64>() / dm as f64 + 1.0 / 2f64.powi(ms_frac as i32);
        let rmv = rms.prove_rsqrt_at(s_field, s_real, ms_frac);
        let rf: B = fixed_point_to_field(false, rmv, rms.r_frac);
        for c in 0..dm { normed[r * dm + c] = x[r * dm + c] * rf; }
    }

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
    let (master_q, wq_fp8) = mk_w(dm * d, &mut rng);
    let (master_k, wk_fp8) = mk_w(dm * d, &mut rng);
    let (master_v, wv_fp8) = mk_w(dm * d, &mut rng);
    let (master_o, wo_fp8) = mk_w(d * dm, &mut rng);
    let ff = |v: &[Fp8]| -> Vec<B> { v.iter().map(|q| q.to_field::<B>()).collect() };
    let (wqf, wkf, wvf, wof) = (ff(&wq_fp8), ff(&wk_fp8), ff(&wv_fp8), ff(&wo_fp8));
    let p: Vec<B> = (0..s * s).map(|_| sig(&mut rng)).collect();

    let proj = |w: &[B]| -> Vec<B> {
        let mut o = vec![B::from(0u64); s * d];
        for i in 0..s { for c in 0..d { o[i * d + c] = (0..dm).map(|a| normed[i * dm + a] * w[a * d + c]).sum(); } }
        o
    };
    let q = proj(&wqf);
    let k = proj(&wkf);
    let v = proj(&wvf);
    let mut av = vec![B::from(0u64); s * d];
    for i in 0..s { for c in 0..d { av[i * d + c] = (0..s).map(|j| p[i * s + j] * v[j * d + c]).sum(); } }

    let grad_out: Vec<B> = (0..s * dm).map(|_| sig(&mut rng)).collect();
    let mut grad_av = vec![B::from(0u64); s * d];
    for i in 0..s { for c in 0..d { grad_av[i * d + c] = (0..dm).map(|j| grad_out[i * dm + j] * wof[c * dm + j]).sum(); } }
    let mut grad_p = vec![B::from(0u64); s * s];
    for i in 0..s { for j in 0..s { grad_p[i * s + j] = (0..d).map(|c| grad_av[i * d + c] * v[j * d + c]).sum(); } }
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
    let wgrad_in = |grad: &[B]| -> Vec<B> {
        let mut o = vec![B::from(0u64); dm * d];
        for a in 0..dm { for c in 0..d { o[a * d + c] = (0..s).map(|i| normed[i * dm + a] * grad[i * d + c]).sum(); } }
        o
    };
    let grad_w_q = wgrad_in(&grad_q);
    let grad_w_k = wgrad_in(&grad_k);
    let grad_w_v = wgrad_in(&grad_v);
    let mut grad_w_o = vec![B::from(0u64); d * dm];
    for c in 0..d { for j in 0..dm { grad_w_o[c * dm + j] = (0..s).map(|i| av[i * d + c] * grad_out[i * dm + j]).sum(); } }

    let m = |e: &[B], nr: usize, nc: usize| Matrix::new(e.to_vec(), nr, nc);
    let normed_m = m(&normed, ns, nm);
    let normed_t = Matrix::new(transpose_evals(&normed, ns, nm), nm, ns);
    let (q_m, k_m, v_m) = (m(&q, ns, nd), m(&k, ns, nd), m(&v, ns, nd));
    let v_t = Matrix::new(transpose_evals(&v, ns, nd), nd, ns);
    let p_m = m(&p, ns, ns);
    let p_t = Matrix::new(transpose_evals(&p, ns, ns), ns, ns);
    let av_m = m(&av, ns, nd);
    let av_t = Matrix::new(transpose_evals(&av, ns, nd), nd, ns);
    let grad_out_m = m(&grad_out, ns, nm);
    let grad_av_m = m(&grad_av, ns, nd);
    let gs_m = m(&grad_scores, ns, ns);
    let gs_t = Matrix::new(transpose_evals(&grad_scores, ns, ns), ns, ns);
    let (gq_m, gk_m, gv_m) = (m(&grad_q, ns, nd), m(&grad_k, ns, nd), m(&grad_v, ns, nd));
    let wq_fp8_mat = m(&wqf, nm, nd);
    let wk_fp8_mat = m(&wkf, nm, nd);
    let wv_fp8_mat = m(&wvf, nm, nd);
    let wo_t_mat = Matrix::new(transpose_evals(&wof, nd, nm), nm, nd); // Woᵀ (dm×d)

    // Commit anchors: masters, grad_out, P, x.
    let (mqp, mqc) = commit(&pcs, &m(&master_q, nm, nd));
    let (mkp, mkc) = commit(&pcs, &m(&master_k, nm, nd));
    let (mvp, mvc) = commit(&pcs, &m(&master_v, nm, nd));
    let (mop, moc) = commit(&pcs, &m(&master_o, nd, nm));
    let (gop, goc) = commit(&pcs, &grad_out_m);
    let (ppp, ppc) = commit(&pcs, &p_m);
    let (xp, xc) = commit(&pcs, &Matrix::new(x.clone(), ns, nm));

    // master' = master − lr·grad_W; claims at random points.
    let wprime = |w: &[B], gw: &[B]| -> Vec<B> { (0..w.len()).map(|i| w[i] - lr * gw[i]).collect() };
    let (mqe, mke, mve) = (wprime(&master_q, &grad_w_q), wprime(&master_k, &grad_w_k), wprime(&master_v, &grad_w_v));
    let moe = wprime(&master_o, &grad_w_o);
    let rp = |n: usize, rng: &mut dyn ark_std::rand::RngCore| -> Vec<E> { (0..n).map(|_| crate::test_ext::ext_draw(|| B::rand(rng))).collect() };
    let ptq = rp(nm + nd, &mut rng); let ptk = rp(nm + nd, &mut rng); let ptv = rp(nm + nd, &mut rng); let pto = rp(nd + nm, &mut rng);
    let wq_prime = EvalClaim { value: eval_base_at_ext(&mqe, &ptq), point: ptq };
    let wk_prime = EvalClaim { value: eval_base_at_ext(&mke, &ptk), point: ptk };
    let wv_prime = EvalClaim { value: eval_base_at_ext(&mve, &ptv), point: ptv };
    let wo_prime = EvalClaim { value: eval_base_at_ext(&moe, &pto), point: pto.clone() };

    // Dummy `w` for the witness struct (unused by the master prover; the master
    // weights come from `mw`). Point it at the committed master matrices.
    let (master_q_m, master_o_m) = (m(&master_q, nm, nd), m(&master_o, nd, nm));
    let bw = AttnBlockBwdWeights {
        wq: &master_q_m, wq_prover: &mqp, wk: &master_q_m, wk_prover: &mqp, wv: &master_q_m, wv_prover: &mqp,
        wo: &master_o_m, wo_prover: &mop,
    };
    let wit = AttnBlockSgdWitness {
        n_s_vars: ns, n_model_vars: nm, n_dim_vars: nd, rms, lr, x: &x, x_real: &x_real, normed: &normed_m,
        normed_t: &normed_t, q: &q_m, k: &k_m, v: &v_m, v_t: &v_t, p: &p_m, p_t: &p_t, av: &av_m, av_t: &av_t,
        grad_out: &grad_out_m, grad_av: &grad_av_m, grad_p: &grad_p, grad_scores: &gs_m, grad_scores_t: &gs_t,
        grad_q: &gq_m, grad_k: &gk_m, grad_v: &gv_m, grad_w_q: &grad_w_q, grad_w_k: &grad_w_k, grad_w_v: &grad_w_v,
        grad_w_o: &grad_w_o, w: &bw,
    };
    let mw = AttnMasterWeights {
        wq_fp8_mat: &wq_fp8_mat, wq_fp8: &wq_fp8, master_q: &master_q, wk_fp8_mat: &wk_fp8_mat, wk_fp8: &wk_fp8,
        master_k: &master_k, wv_fp8_mat: &wv_fp8_mat, wv_fp8: &wv_fp8, master_v: &master_v, wo_fp8: &wo_fp8,
        master_o: &master_o, wo_t_mat: &wo_t_mat, master_frac,
    };
    let mut pt = Transcript::new(b"attn-master-sgd");
    let (claims, proof) =
        prove_attn_block_master_sgd_step_ext(&wit, &mw, &wq_prime, &wk_prime, &wv_prime, &wo_prime, &mut pt);
    assert_eq!(claims.x.value, eval_base_at_ext(&x, &claims.x.point), "x");
    assert_eq!(claims.grad_out.value, eval_base_at_ext(&grad_out, &claims.grad_out.point), "grad_out");
    assert_eq!(claims.p.value, eval_base_at_ext(&p, &claims.p.point), "P");
    assert_eq!(claims.master_q.value, eval_base_at_ext(&master_q, &claims.master_q.point), "master_q");
    assert_eq!(claims.master_o.value, eval_base_at_ext(&master_o, &claims.master_o.point), "master_o");

    let vp = AttnBlockMasterSgdVerify { rms, lr, master_frac, n_s_vars: ns, n_model_vars: nm, n_dim_vars: nd };
    let mut vt = Transcript::new(b"attn-master-sgd");
    let out = verify_attn_block_master_sgd_step_ext(&vp, &wq_prime, &wk_prime, &wv_prime, &wo_prime, &mut vt, &proof)
        .expect("honest verifies");
    assert_eq!(out.x.value, claims.x.value);
    assert_eq!(out.master_o.value, claims.master_o.value);

    for (name, prover, comm, claim, arity) in [
        ("x", &xp, &xc, &out.x, ns + nm),
        ("grad_out", &gop, &goc, &out.grad_out, ns + nm),
        ("p", &ppp, &ppc, &out.p, 2 * ns),
        ("mq", &mqp, &mqc, &out.master_q, nm + nd),
        ("mk", &mkp, &mkc, &out.master_k, nm + nd),
        ("mv", &mvp, &mvc, &out.master_v, nm + nd),
        ("mo", &mop, &moc, &out.master_o, nd + nm),
    ] {
        let mut ot = Transcript::new(b"anchor");
        let (val, op) = pcs.open_ext(prover, &claim.point, &mut ot);
        assert_eq!(val, claim.value, "{name} open value");
        let mut avt = Transcript::new(b"anchor");
        assert!(pcs.verify_ext(comm, &claim.point, claim.value, &op, arity, &mut avt), "{name} opens");
    }

    let bad = EvalClaim { point: pto, value: wo_prime.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"attn-master-sgd");
    let broke = match verify_attn_block_master_sgd_step_ext(&vp, &wq_prime, &wk_prime, &wv_prime, &bad, &mut vt2, &proof) {
        None => true,
        Some(c) => c.master_o.value != eval_base_at_ext(&master_o, &c.master_o.point) || c.x.value != eval_base_at_ext(&x, &c.x.point),
    };
    assert!(broke, "tampered master Wo' must break the SGD step");
}

#[test]
fn attn_block_master_sgd_verifies_and_rejects() {
    run_master_sgd(2);
}

#[test]
fn attn_block_master_sgd_single_row_verifies_and_rejects() {
    run_master_sgd(1);
}

#[test]
fn attn_softmax_forward_close_verifies_and_rejects() {
    run_softmax_close(2);
}

#[test]
fn attn_softmax_forward_close_single_row_verifies_and_rejects() {
    run_softmax_close(1);
}

/// GQA master-weight attention-block SGD step: n_q q-heads over n_kv kv-groups,
/// clean diamond, weight-only quant with fp32 masters (per head/group). Drives
/// from the per-head/group W_m' claims + committed grad_out; reduces to x,
/// grad_out, per-head P, and every per-head/group MASTER anchor (opened). Shared
/// K/V gradients are summed over each group (decomposition reveals). A tampered
/// Wo' claim is rejected. group=1 (MHA) + group=2 (GQA) both exercised.
fn run_gqa_master_sgd(n_s_vars: usize, n_q_heads: usize, n_kv_heads: usize) {
    use crate::bf16::Bf16;
    use crate::transpose::transpose_evals;
    use crate::wide::{fixed_point_to_field, pow2};
    let (ns, nm, nd) = (n_s_vars, 2usize, 1usize); // dm=4, d=2
    let (s, dm, d) = (1usize << ns, 1usize << nm, 1usize << nd);
    let (nq, nkv) = (n_q_heads, n_kv_heads);
    let group = nq / nkv;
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
    let ms_frac = 2 * inf + nm as u32;
    let eps_field: B = fixed_point_to_field(false, 1, ms_frac);
    let inv_n = pow2::<B>(-(nm as i32));
    let mut normed = vec![B::from(0u64); s * dm];
    for r in 0..s {
        let ss: B = x[r * dm..(r + 1) * dm].iter().map(|&v| v * v).sum();
        let s_field = ss * inv_n + eps_field;
        let rr = &x_real[r * dm..(r + 1) * dm];
        let s_real = rr.iter().map(|v| v * v).sum::<f64>() / dm as f64 + 1.0 / 2f64.powi(ms_frac as i32);
        let rmv = rms.prove_rsqrt_at(s_field, s_real, ms_frac);
        let rf: B = fixed_point_to_field(false, rmv, rms.r_frac);
        for c in 0..dm { normed[r * dm + c] = x[r * dm + c] * rf; }
    }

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
    let ff = |v: &[Fp8]| -> Vec<B> { v.iter().map(|q| q.to_field::<B>()).collect() };
    let proj = |w: &[B]| -> Vec<B> {
        let mut o = vec![B::from(0u64); s * d];
        for i in 0..s { for c in 0..d { o[i * d + c] = (0..dm).map(|a| normed[i * dm + a] * w[a * d + c]).sum(); } }
        o
    };

    // Per kv-group weights + K/V.
    let mut master_k = Vec::new(); let mut wk_fp8 = Vec::new(); let mut master_v = Vec::new(); let mut wv_fp8 = Vec::new();
    let mut k = Vec::new(); let mut v = Vec::new();
    for _ in 0..nkv {
        let (mk, wk) = mk_w(dm * d, &mut rng); let (mv, wv) = mk_w(dm * d, &mut rng);
        k.push(proj(&ff(&wk))); v.push(proj(&ff(&wv)));
        master_k.push(mk); wk_fp8.push(wk); master_v.push(mv); wv_fp8.push(wv);
    }
    // Per q-head weights + Q/P/av.
    let mut master_q = Vec::new(); let mut wq_fp8 = Vec::new(); let mut master_o = Vec::new(); let mut wo_fp8 = Vec::new();
    let mut q = Vec::new(); let mut p = Vec::new(); let mut av = Vec::new();
    for h in 0..nq {
        let g = h / group;
        let (mq, wq) = mk_w(dm * d, &mut rng); let (mo, wo) = mk_w(d * dm, &mut rng);
        q.push(proj(&ff(&wq)));
        let p_h: Vec<B> = (0..s * s).map(|_| sig(&mut rng)).collect();
        let mut av_h = vec![B::from(0u64); s * d];
        for i in 0..s { for c in 0..d { av_h[i * d + c] = (0..s).map(|j| p_h[i * s + j] * v[g][j * d + c]).sum(); } }
        p.push(p_h); av.push(av_h);
        master_q.push(mq); wq_fp8.push(wq); master_o.push(mo); wo_fp8.push(wo);
    }

    let grad_out: Vec<B> = (0..s * dm).map(|_| sig(&mut rng)).collect();

    // Per-q-head backward gradients + contributions.
    let mut grad_av = Vec::new(); let mut grad_p = Vec::new(); let mut grad_scores = Vec::new();
    let mut grad_q = Vec::new(); let mut grad_k_contribution = Vec::new(); let mut grad_v_contribution = Vec::new();
    let mut grad_w_q = Vec::new(); let mut grad_w_o = Vec::new();
    for h in 0..nq {
        let g = h / group;
        let wof = ff(&wo_fp8[h]);
        let mut gav = vec![B::from(0u64); s * d];
        for i in 0..s { for c in 0..d { gav[i * d + c] = (0..dm).map(|j| grad_out[i * dm + j] * wof[c * dm + j]).sum(); } }
        let mut gp = vec![B::from(0u64); s * s];
        for i in 0..s { for j in 0..s { gp[i * s + j] = (0..d).map(|c| gav[i * d + c] * v[g][j * d + c]).sum(); } }
        let mut gs = vec![B::from(0u64); s * s];
        for i in 0..s {
            let dot: B = (0..s).map(|j| p[h][i * s + j] * gp[i * s + j]).sum();
            for j in 0..s { gs[i * s + j] = p[h][i * s + j] * gp[i * s + j] - p[h][i * s + j] * dot; }
        }
        let mut gq = vec![B::from(0u64); s * d];
        for i in 0..s { for c in 0..d { gq[i * d + c] = (0..s).map(|j| gs[i * s + j] * k[g][j * d + c]).sum(); } }
        // contributions to grad_K_g / grad_V_g.
        let mut gk_c = vec![B::from(0u64); s * d]; // grad_scoresᵀ·Q_h (S×d)
        for j in 0..s { for c in 0..d { gk_c[j * d + c] = (0..s).map(|i| gs[i * s + j] * q[h][i * d + c]).sum(); } }
        let mut gv_c = vec![B::from(0u64); s * d]; // P_hᵀ·grad_av_h (S×d)
        for j in 0..s { for c in 0..d { gv_c[j * d + c] = (0..s).map(|i| p[h][i * s + j] * gav[i * d + c]).sum(); } }
        // weight grads for this head.
        let mut gwq = vec![B::from(0u64); dm * d];
        for a in 0..dm { for c in 0..d { gwq[a * d + c] = (0..s).map(|i| normed[i * dm + a] * gq[i * d + c]).sum(); } }
        let mut gwo = vec![B::from(0u64); d * dm];
        for c in 0..d { for j in 0..dm { gwo[c * dm + j] = (0..s).map(|i| av[h][i * d + c] * grad_out[i * dm + j]).sum(); } }
        grad_av.push(gav); grad_p.push(gp); grad_scores.push(gs); grad_q.push(gq);
        grad_k_contribution.push(gk_c); grad_v_contribution.push(gv_c); grad_w_q.push(gwq); grad_w_o.push(gwo);
    }
    // Per-group grad_K_g/grad_V_g = Σ over group + their weight grads.
    let mut grad_k = Vec::new(); let mut grad_v = Vec::new(); let mut grad_w_k = Vec::new(); let mut grad_w_v = Vec::new();
    for g in 0..nkv {
        let mut gk = vec![B::from(0u64); s * d]; let mut gv = vec![B::from(0u64); s * d];
        for h in 0..nq { if h / group == g {
            for i in 0..s * d { gk[i] += grad_k_contribution[h][i]; gv[i] += grad_v_contribution[h][i]; }
        }}
        let mut gwk = vec![B::from(0u64); dm * d]; let mut gwv = vec![B::from(0u64); dm * d];
        for a in 0..dm { for c in 0..d {
            gwk[a * d + c] = (0..s).map(|i| normed[i * dm + a] * gk[i * d + c]).sum();
            gwv[a * d + c] = (0..s).map(|i| normed[i * dm + a] * gv[i * d + c]).sum();
        }}
        grad_k.push(gk); grad_v.push(gv); grad_w_k.push(gwk); grad_w_v.push(gwv);
    }

    // Matrices.
    let m = |e: &[B], nr: usize, nc: usize| Matrix::new(e.to_vec(), nr, nc);
    let normed_m = m(&normed, ns, nm);
    let normed_t = Matrix::new(transpose_evals(&normed, ns, nm), nm, ns);
    let grad_out_m = m(&grad_out, ns, nm);
    let q_m: Vec<_> = q.iter().map(|e| m(e, ns, nd)).collect();
    let p_m: Vec<_> = p.iter().map(|e| m(e, ns, ns)).collect();
    let p_t: Vec<_> = p.iter().map(|e| Matrix::new(transpose_evals(e, ns, ns), ns, ns)).collect();
    let av_m: Vec<_> = av.iter().map(|e| m(e, ns, nd)).collect();
    let av_t: Vec<_> = av.iter().map(|e| Matrix::new(transpose_evals(e, ns, nd), nd, ns)).collect();
    let grad_av_m: Vec<_> = grad_av.iter().map(|e| m(e, ns, nd)).collect();
    let gs_m: Vec<_> = grad_scores.iter().map(|e| m(e, ns, ns)).collect();
    let gs_t: Vec<_> = grad_scores.iter().map(|e| Matrix::new(transpose_evals(e, ns, ns), ns, ns)).collect();
    let gq_m: Vec<_> = grad_q.iter().map(|e| m(e, ns, nd)).collect();
    let k_m: Vec<_> = k.iter().map(|e| m(e, ns, nd)).collect();
    let v_m: Vec<_> = v.iter().map(|e| m(e, ns, nd)).collect();
    let v_t: Vec<_> = v.iter().map(|e| Matrix::new(transpose_evals(e, ns, nd), nd, ns)).collect();
    let gk_m: Vec<_> = grad_k.iter().map(|e| m(e, ns, nd)).collect();
    let gv_m: Vec<_> = grad_v.iter().map(|e| m(e, ns, nd)).collect();
    let wq_fp8_mat: Vec<_> = wq_fp8.iter().map(|w| m(&ff(w), nm, nd)).collect();
    let wk_fp8_mat: Vec<_> = wk_fp8.iter().map(|w| m(&ff(w), nm, nd)).collect();
    let wv_fp8_mat: Vec<_> = wv_fp8.iter().map(|w| m(&ff(w), nm, nd)).collect();
    let wo_t_mat: Vec<_> = wo_fp8.iter().map(|w| Matrix::new(transpose_evals(&ff(w), nd, nm), nm, nd)).collect();

    // Commit anchors.
    let commit_vec = |ms: &[Vec<B>], nr: usize, nc: usize, pcs: &LigeroPcs| -> (Vec<LigeroProverState<B>>, Vec<LigeroCommitment>) {
        let mut ps = Vec::new(); let mut cs = Vec::new();
        for e in ms { let (pp, cc) = commit(pcs, &Matrix::new(e.clone(), nr, nc)); ps.push(pp); cs.push(cc); }
        (ps, cs)
    };
    let (mqp, mqc) = commit_vec(&master_q, nm, nd, &pcs);
    let (mkp, mkc) = commit_vec(&master_k, nm, nd, &pcs);
    let (mvp, mvc) = commit_vec(&master_v, nm, nd, &pcs);
    let (mop, moc) = commit_vec(&master_o, nd, nm, &pcs);
    let (gop, goc) = commit(&pcs, &grad_out_m);
    let (ppp, ppc) = commit_vec(&p, ns, ns, &pcs);
    let (xp, xc) = commit(&pcs, &Matrix::new(x.clone(), ns, nm));

    // W' claims at random points.
    let wprime = |w: &[B], gw: &[B]| -> Vec<B> { (0..w.len()).map(|i| w[i] - lr * gw[i]).collect() };
    let rp = |n: usize, rng: &mut dyn ark_std::rand::RngCore| -> Vec<E> { (0..n).map(|_| crate::test_ext::ext_draw(|| B::rand(rng))).collect() };
    let mk_claim = |we: Vec<B>, nvars: usize, rng: &mut dyn ark_std::rand::RngCore| -> EvalClaim<E> {
        let pt = rp(nvars, rng); EvalClaim { value: eval_base_at_ext(&we, &pt), point: pt }
    };
    let wq_prime: Vec<_> = (0..nq).map(|h| mk_claim(wprime(&master_q[h], &grad_w_q[h]), nm + nd, &mut rng)).collect();
    let wo_prime: Vec<_> = (0..nq).map(|h| mk_claim(wprime(&master_o[h], &grad_w_o[h]), nd + nm, &mut rng)).collect();
    let wk_prime: Vec<_> = (0..nkv).map(|g| mk_claim(wprime(&master_k[g], &grad_w_k[g]), nm + nd, &mut rng)).collect();
    let wv_prime: Vec<_> = (0..nkv).map(|g| mk_claim(wprime(&master_v[g], &grad_w_v[g]), nm + nd, &mut rng)).collect();

    let wit = AttnGqaMasterSgdWitness {
        n_s_vars: ns, n_model_vars: nm, n_dim_vars: nd, n_q_heads: nq, n_kv_heads: nkv, rms, lr, x: &x,
        x_real: &x_real, normed: &normed_m, normed_t: &normed_t, grad_out: &grad_out_m, q: &q_m, p: &p_m, p_t: &p_t,
        av: &av_m, av_t: &av_t, grad_av: &grad_av_m, grad_p: &grad_p, grad_scores: &gs_m, grad_scores_t: &gs_t,
        grad_q: &gq_m, grad_k_contribution: &grad_k_contribution, grad_v_contribution: &grad_v_contribution,
        grad_w_q: &grad_w_q, grad_w_o: &grad_w_o, k: &k_m, v: &v_m, v_t: &v_t, grad_k: &gk_m, grad_v: &gv_m,
        grad_w_k: &grad_w_k, grad_w_v: &grad_w_v,
    };
    let mw = AttnGqaMasterWeights {
        wq_fp8_mat: &wq_fp8_mat, wq_fp8: &wq_fp8, master_q: &master_q, wo_fp8: &wo_fp8, master_o: &master_o,
        wo_t_mat: &wo_t_mat, wk_fp8_mat: &wk_fp8_mat, wk_fp8: &wk_fp8, master_k: &master_k, wv_fp8_mat: &wv_fp8_mat,
        wv_fp8: &wv_fp8, master_v: &master_v, master_frac,
    };
    let mut pt = Transcript::new(b"attn-gqa-master-sgd");
    let (claims, proof) = prove_attn_gqa_master_sgd_step_ext(&wit, &mw, &wq_prime, &wo_prime, &wk_prime, &wv_prime, &mut pt);
    assert_eq!(claims.x.value, eval_base_at_ext(&x, &claims.x.point), "x");
    assert_eq!(claims.grad_out.value, eval_base_at_ext(&grad_out, &claims.grad_out.point), "grad_out");
    for h in 0..nq {
        assert_eq!(claims.p[h].value, eval_base_at_ext(&p[h], &claims.p[h].point), "P[{h}]");
        assert_eq!(claims.master_q[h].value, eval_base_at_ext(&master_q[h], &claims.master_q[h].point), "master_q[{h}]");
        assert_eq!(claims.master_o[h].value, eval_base_at_ext(&master_o[h], &claims.master_o[h].point), "master_o[{h}]");
    }
    for g in 0..nkv {
        assert_eq!(claims.master_k[g].value, eval_base_at_ext(&master_k[g], &claims.master_k[g].point), "master_k[{g}]");
        assert_eq!(claims.master_v[g].value, eval_base_at_ext(&master_v[g], &claims.master_v[g].point), "master_v[{g}]");
    }

    let vp = AttnGqaMasterSgdVerify { rms, lr, master_frac, n_s_vars: ns, n_model_vars: nm, n_dim_vars: nd, n_q_heads: nq, n_kv_heads: nkv };
    let mut vt = Transcript::new(b"attn-gqa-master-sgd");
    let out = verify_attn_gqa_master_sgd_step_ext(&vp, &wq_prime, &wo_prime, &wk_prime, &wv_prime, &mut vt, &proof)
        .expect("honest GQA master SGD verifies");
    assert_eq!(out.x.value, claims.x.value);
    assert_eq!(out.grad_out.value, claims.grad_out.value);

    // Open every anchor.
    {
        let mut ot = Transcript::new(b"anchor");
        let (val, op) = pcs.open_ext(&xp, &out.x.point, &mut ot);
        assert_eq!(val, out.x.value);
        let mut avt = Transcript::new(b"anchor");
        assert!(pcs.verify_ext(&xc, &out.x.point, out.x.value, &op, ns + nm, &mut avt), "x opens");
        let mut ot2 = Transcript::new(b"anchor");
        let (val2, op2) = pcs.open_ext(&gop, &out.grad_out.point, &mut ot2);
        assert_eq!(val2, out.grad_out.value);
        let mut avt2 = Transcript::new(b"anchor");
        assert!(pcs.verify_ext(&goc, &out.grad_out.point, out.grad_out.value, &op2, ns + nm, &mut avt2), "grad_out opens");
    }
    for h in 0..nq {
        for (prover, comm, claim, arity) in [
            (&ppp[h], &ppc[h], &out.p[h], 2 * ns),
            (&mqp[h], &mqc[h], &out.master_q[h], nm + nd),
            (&mop[h], &moc[h], &out.master_o[h], nd + nm),
        ] {
            let mut ot = Transcript::new(b"anchor");
            let (val, op) = pcs.open_ext(prover, &claim.point, &mut ot);
            assert_eq!(val, claim.value);
            let mut avt = Transcript::new(b"anchor");
            assert!(pcs.verify_ext(comm, &claim.point, claim.value, &op, arity, &mut avt), "head {h} anchor opens");
        }
    }
    for g in 0..nkv {
        for (prover, comm, claim) in [(&mkp[g], &mkc[g], &out.master_k[g]), (&mvp[g], &mvc[g], &out.master_v[g])] {
            let mut ot = Transcript::new(b"anchor");
            let (val, op) = pcs.open_ext(prover, &claim.point, &mut ot);
            assert_eq!(val, claim.value);
            let mut avt = Transcript::new(b"anchor");
            assert!(pcs.verify_ext(comm, &claim.point, claim.value, &op, nm + nd, &mut avt), "group {g} anchor opens");
        }
    }

    // Tampered Wo'[0] must break the step.
    let mut bad = wo_prime.clone();
    bad[0] = EvalClaim { point: bad[0].point.clone(), value: bad[0].value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"attn-gqa-master-sgd");
    let broke = match verify_attn_gqa_master_sgd_step_ext(&vp, &wq_prime, &bad, &wk_prime, &wv_prime, &mut vt2, &proof) {
        None => true,
        Some(c) => c.master_o[0].value != eval_base_at_ext(&master_o[0], &c.master_o[0].point) || c.x.value != eval_base_at_ext(&x, &c.x.point),
    };
    assert!(broke, "tampered master Wo'[0] must break the GQA SGD step");
}

#[test]
fn attn_gqa_master_sgd_mha_verifies_and_rejects() {
    run_gqa_master_sgd(1, 2, 2); // group=1 (independent heads)
}

#[test]
fn attn_gqa_master_sgd_grouped_verifies_and_rejects() {
    run_gqa_master_sgd(1, 4, 2); // group=2 (shared K/V)
}

#[test]
fn attn_gqa_master_sgd_grouped_multirow_verifies_and_rejects() {
    run_gqa_master_sgd(2, 4, 2);
}

/// Attention block-backward-SGD unit (the spine's per-block attn unit):
/// grad_x-driven + master updates. Drive from grad_x + Wq'/Wk'/Wv'/Wo' →
/// grad_out (produced, chains up) + x + P + masters. Produced grad_out matches
/// the arbitrary output grad; x/P/masters open; tampered grad_x rejected.
fn run_attn_bwd_sgd(n_s_vars: usize) {
    use crate::bf16::Bf16;
    use crate::matmul::matmul;
    use crate::transpose::transpose_evals;
    use crate::wide::{fixed_point_to_field, pow2};
    let (ns, nm, nd) = (n_s_vars, 2usize, 1usize); // dm=4, d=2
    let (s, dm, d) = (1usize << ns, 1usize << nm, 1usize << nd);
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();
    let lr = pow2::<B>(-10);
    let master_frac = 20u32;

    let x_bf16: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
    let x: Vec<B> = x_bf16.iter().map(|q| q.to_field::<B>()).collect();
    let x_real: Vec<f64> = x_bf16.iter().map(|q| q.dequantize()).collect();
    let inf = { use crate::dyadic::Dyadic; x_bf16.iter().map(|b| { let (_, m, k) = b.dyadic(); if m != 0 && k < 0 { (-k) as u32 } else { 0 } }).max().unwrap_or(0).max(1) };
    let rms = RmsNormParams { n_col: nm, in_frac: inf, r_frac: 16, eps_magnitude: 1, accuracy_bits: 8 };
    let ms_frac = 2 * inf + nm as u32;
    let eps_field: B = fixed_point_to_field(false, 1, ms_frac);
    let inv_n = pow2::<B>(-(nm as i32));
    let mut normed = vec![B::from(0u64); s * dm];
    for r in 0..s {
        let ss: B = x[r * dm..(r + 1) * dm].iter().map(|&v| v * v).sum();
        let s_field = ss * inv_n + eps_field;
        let rr = &x_real[r * dm..(r + 1) * dm];
        let s_real = rr.iter().map(|v| v * v).sum::<f64>() / dm as f64 + 1.0 / 2f64.powi(ms_frac as i32);
        let rmv = rms.prove_rsqrt_at(s_field, s_real, ms_frac);
        let rf: B = fixed_point_to_field(false, rmv, rms.r_frac);
        for c in 0..dm { normed[r * dm + c] = x[r * dm + c] * rf; }
    }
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
    let (master_q, wq_fp8) = mk_w(dm * d, &mut rng);
    let (master_k, wk_fp8) = mk_w(dm * d, &mut rng);
    let (master_v, wv_fp8) = mk_w(dm * d, &mut rng);
    let (master_o, wo_fp8) = mk_w(d * dm, &mut rng);
    let ff = |v: &[Fp8]| -> Vec<B> { v.iter().map(|q| q.to_field::<B>()).collect() };
    let (wqf, wkf, wvf, wof) = (ff(&wq_fp8), ff(&wk_fp8), ff(&wv_fp8), ff(&wo_fp8));
    let p: Vec<B> = (0..s * s).map(|_| sig(&mut rng)).collect();
    let m = |e: &[B], nr: usize, nc: usize| Matrix::new(e.to_vec(), nr, nc);
    let normed_mat = m(&normed, ns, nm);
    let proj = |wf: &[B]| matmul(&normed_mat, &m(wf, nm, nd)).evals;
    let q = proj(&wqf); let k = proj(&wkf); let v = proj(&wvf);
    let mut av = vec![B::from(0u64); s * d];
    for i in 0..s { for c in 0..d { av[i * d + c] = (0..s).map(|j| p[i * s + j] * v[j * d + c]).sum(); } }

    // Backward from arbitrary grad_out (grad w.r.t. attn output).
    let grad_out: Vec<B> = (0..s * dm).map(|_| sig(&mut rng)).collect();
    let mut grad_av = vec![B::from(0u64); s * d];
    for i in 0..s { for c in 0..d { grad_av[i * d + c] = (0..dm).map(|j| grad_out[i * dm + j] * wof[c * dm + j]).sum(); } }
    let mut grad_p = vec![B::from(0u64); s * s];
    for i in 0..s { for j in 0..s { grad_p[i * s + j] = (0..d).map(|c| grad_av[i * d + c] * v[j * d + c]).sum(); } }
    let mut grad_v = vec![B::from(0u64); s * d];
    for j in 0..s { for c in 0..d { grad_v[j * d + c] = (0..s).map(|i| p[i * s + j] * grad_av[i * d + c]).sum(); } }
    let mut grad_scores = vec![B::from(0u64); s * s];
    for i in 0..s { let dot: B = (0..s).map(|j| p[i * s + j] * grad_p[i * s + j]).sum(); for j in 0..s { grad_scores[i * s + j] = p[i * s + j] * grad_p[i * s + j] - p[i * s + j] * dot; } }
    let mut grad_q = vec![B::from(0u64); s * d];
    for i in 0..s { for c in 0..d { grad_q[i * d + c] = (0..s).map(|j| grad_scores[i * s + j] * k[j * d + c]).sum(); } }
    let mut grad_k = vec![B::from(0u64); s * d];
    for j in 0..s { for c in 0..d { grad_k[j * d + c] = (0..s).map(|i| grad_scores[i * s + j] * q[i * d + c]).sum(); } }
    let bwd_in = |grad: &[B], wf: &[B]| -> Vec<B> {
        let mut o = vec![B::from(0u64); s * dm];
        for i in 0..s { for c in 0..dm { o[i * dm + c] = (0..d).map(|j| grad[i * d + j] * wf[c * d + j]).sum(); } }
        o
    };
    let grad_normed_q = bwd_in(&grad_q, &wqf); let grad_normed_k = bwd_in(&grad_k, &wkf); let grad_normed_v = bwd_in(&grad_v, &wvf);
    let grad_normed: Vec<B> = (0..s * dm).map(|i| grad_normed_q[i] + grad_normed_k[i] + grad_normed_v[i]).collect();
    let mut grad_x = vec![B::from(0u64); s * dm];
    for r in 0..s {
        let ss: B = x[r * dm..(r + 1) * dm].iter().map(|&v| v * v).sum();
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
    let av_t = Matrix::new(transpose_evals(&av, ns, nd), nd, ns);
    let normed_t = Matrix::new(transpose_evals(&normed, ns, nm), nm, ns);
    let grad_w_o = matmul(&av_t, &m(&grad_out, ns, nm)).evals;
    let grad_w_q = matmul(&normed_t, &m(&grad_q, ns, nd)).evals;
    let grad_w_k = matmul(&normed_t, &m(&grad_k, ns, nd)).evals;
    let grad_w_v = matmul(&normed_t, &m(&grad_v, ns, nd)).evals;
    let wprime = |wm: &[B], gw: &[B]| -> Vec<B> { (0..wm.len()).map(|i| wm[i] - lr * gw[i]).collect() };

    let (xp, xc) = commit(&pcs, &m(&x, ns, nm));
    let (gop, goc) = commit(&pcs, &m(&grad_out, ns, nm));
    let (ppp, ppc) = commit(&pcs, &m(&p, ns, ns));
    let (mqp, mqc) = commit(&pcs, &m(&master_q, nm, nd));
    let (mkp, mkc) = commit(&pcs, &m(&master_k, nm, nd));
    let (mvp, mvc) = commit(&pcs, &m(&master_v, nm, nd));
    let (mop, moc) = commit(&pcs, &m(&master_o, nd, nm));
    let rp = |n: usize, rng: &mut dyn ark_std::rand::RngCore| -> Vec<E> { (0..n).map(|_| crate::test_ext::ext_draw(|| B::rand(rng))).collect() };
    let mkc_ = |we: Vec<B>, nvv: usize, rng: &mut dyn ark_std::rand::RngCore| -> EvalClaim<E> { let pt = rp(nvv, rng); EvalClaim { value: eval_base_at_ext(&we, &pt), point: pt } };
    let wq_p = mkc_(wprime(&master_q, &grad_w_q), nm + nd, &mut rng);
    let wk_p = mkc_(wprime(&master_k, &grad_w_k), nm + nd, &mut rng);
    let wv_p = mkc_(wprime(&master_v, &grad_w_v), nm + nd, &mut rng);
    let wo_p = mkc_(wprime(&master_o, &grad_w_o), nd + nm, &mut rng);
    let point: Vec<E> = (0..ns + nm).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let grad_x_claim = EvalClaim { value: eval_base_at_ext(&grad_x, &point), point: point.clone() };

    let v_t = Matrix::new(transpose_evals(&v, ns, nd), nd, ns);
    let p_t = Matrix::new(transpose_evals(&p, ns, ns), ns, ns);
    let gs_t = Matrix::new(transpose_evals(&grad_scores, ns, ns), ns, ns);
    let wq_t = Matrix::new(transpose_evals(&wqf, nm, nd), nd, nm);
    let wk_t = Matrix::new(transpose_evals(&wkf, nm, nd), nd, nm);
    let wv_t = Matrix::new(transpose_evals(&wvf, nm, nd), nd, nm);
    let wo_t = Matrix::new(transpose_evals(&wof, nd, nm), nm, nd);
    let wit = AttnBwdSgdWitness {
        n_s_vars: ns, n_model_vars: nm, n_dim_vars: nd, rms, lr, x: &x, x_real: &x_real, normed: &normed_mat, normed_t: &normed_t,
        q: &m(&q, ns, nd), k: &m(&k, ns, nd), v: &m(&v, ns, nd), v_t: &v_t, p: &m(&p, ns, ns), p_t: &p_t, av: &m(&av, ns, nd), av_t: &av_t,
        grad_out: &m(&grad_out, ns, nm), grad_av: &m(&grad_av, ns, nd), grad_p: &grad_p, grad_scores: &m(&grad_scores, ns, ns),
        grad_scores_t: &gs_t, grad_q: &m(&grad_q, ns, nd), grad_k: &m(&grad_k, ns, nd), grad_v: &m(&grad_v, ns, nd),
        grad_normed: &grad_normed, grad_normed_q: &grad_normed_q, grad_normed_k: &grad_normed_k,
        grad_w_q: &grad_w_q, grad_w_k: &grad_w_k, grad_w_v: &grad_w_v, grad_w_o: &grad_w_o,
    };
    let w = AttnBwdSgdWeights {
        wq_fp8_mat: &m(&wqf, nm, nd), wq_t_mat: &wq_t, wq_fp8: &wq_fp8, master_q: &master_q,
        wk_fp8_mat: &m(&wkf, nm, nd), wk_t_mat: &wk_t, wk_fp8: &wk_fp8, master_k: &master_k,
        wv_fp8_mat: &m(&wvf, nm, nd), wv_t_mat: &wv_t, wv_fp8: &wv_fp8, master_v: &master_v,
        wo_fp8: &wo_fp8, master_o: &master_o, wo_t_mat: &wo_t, master_frac,
    };
    let mut pt = Transcript::new(b"attn-bwd-sgd");
    let (claims, proof) = prove_attn_bwd_sgd_ext(&wit, &w, &grad_x_claim, &wq_p, &wk_p, &wv_p, &wo_p, &mut pt);
    assert_eq!(claims.grad_out.value, eval_base_at_ext(&grad_out, &claims.grad_out.point), "grad_out produced");
    assert_eq!(claims.x.value, eval_base_at_ext(&x, &claims.x.point), "x");
    assert_eq!(claims.master_o.value, eval_base_at_ext(&master_o, &claims.master_o.point), "master_o");

    let vp = AttnBwdSgdVerify { rms, lr, master_frac, n_s_vars: ns, n_model_vars: nm, n_dim_vars: nd };
    let mut vt = Transcript::new(b"attn-bwd-sgd");
    let out = verify_attn_bwd_sgd_ext(&vp, &grad_x_claim, &wq_p, &wk_p, &wv_p, &wo_p, &mut vt, &proof).expect("honest verifies");
    assert_eq!(out.grad_out.value, claims.grad_out.value);
    assert_eq!(out.master_q.value, claims.master_q.value);

    for (pr, c, claim, ar) in [
        (&xp, &xc, &out.x, ns + nm), (&gop, &goc, &out.grad_out, ns + nm), (&ppp, &ppc, &out.p, 2 * ns),
        (&mqp, &mqc, &out.master_q, nm + nd), (&mkp, &mkc, &out.master_k, nm + nd), (&mvp, &mvc, &out.master_v, nm + nd), (&mop, &moc, &out.master_o, nd + nm),
    ] {
        let mut ot = Transcript::new(b"a"); let (val, op) = pcs.open_ext(pr, &claim.point, &mut ot); assert_eq!(val, claim.value);
        let mut avt = Transcript::new(b"a"); assert!(pcs.verify_ext(c, &claim.point, claim.value, &op, ar, &mut avt), "opens");
    }
    let bad = EvalClaim { point, value: grad_x_claim.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"attn-bwd-sgd");
    let broke = match verify_attn_bwd_sgd_ext(&vp, &bad, &wq_p, &wk_p, &wv_p, &wo_p, &mut vt2, &proof) {
        None => true, Some(c) => c.x.value != eval_base_at_ext(&x, &c.x.point) || c.master_o.value != eval_base_at_ext(&master_o, &c.master_o.point),
    };
    assert!(broke, "tampered grad_x must break the attn block-backward-SGD");
}

#[test]
fn attn_bwd_sgd_verifies_and_rejects() { run_attn_bwd_sgd(2); }
#[test]
fn attn_bwd_sgd_two_row_verifies_and_rejects() { run_attn_bwd_sgd(1); }
