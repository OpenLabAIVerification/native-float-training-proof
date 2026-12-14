#![cfg(test)]
// The GF(p²) verify seam. Test-only here, so it is imported HERE and not at
// file scope: a top-level `#[cfg(test)]` truncates `tcb_scan::production_half`
// and blinds every source scan on this file (it cost the `gpu_dispatch`
// exemption pin one marker before this was moved).
use crate::hash_pcs::MultilinearPcsExt;
use super::*;
use crate::sumcheck_ext::eval_base_at_ext;
use ark_ff::{BigInteger, PrimeField, UniformRand};
use ark_std::test_rng;

/// Build the real decode MLP witness (as `mixed::projection_witness`
/// produces it) and prove+verify the whole spine on EXTENSION challenges
/// under Ligero/Goldilocks, opening the n2 anchor at its GF(p²) claim
/// points via `open_ext`. `tamper` corrupts the m-claim.
/// `scale_gate` swaps the honest tail for the A2 scale-binding gate and
/// RETURNS its verdict (see
/// `mixed_mlp_spine_ext_rejects_the_compensating_scale_shift`).
fn build_and_run(n_model_vars: usize, n_ff_vars: usize, tamper: bool, scale_gate: bool) -> bool {
    use crate::dyadic::Dyadic;
    use crate::mixed::{self, CastOperand, ProjectionConfig, RESCALE_TARGET};

    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();
    let (dmodel, dff) = (1usize << n_model_vars, 1usize << n_ff_vars);

    let n2_bf16: Vec<Bf16> = (0..dmodel).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
    let qw = |n: usize, rng: &mut _| -> (i32, Vec<Fp8>) {
        let real: Vec<f64> = (0..n).map(|_| (f64::rand(rng) - 0.5) * 0.1).collect();
        let max = real.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        let s = if max == 0.0 { 0 } else { (RESCALE_TARGET / max).log2().floor() as i32 };
        (s, real.iter().map(|v| Fp8::quantize(*v * 2f64.powi(s))).collect())
    };
    let (s_gate, w_gate) = qw(dmodel * dff, &mut rng);
    let (s_up, w_up) = qw(dmodel * dff, &mut rng);
    let (s_down, w_down) = qw(dff * dmodel, &mut rng);

    let (s_a_n2, n2_op_fp8): (i32, Vec<Fp8>) = cast::rescale_values(&n2_bf16, RESCALE_TARGET);
    let n2_op_evals: Vec<B> = n2_op_fp8.iter().map(|q| q.to_field::<B>()).collect();
    let n2_op = CastOperand { s_a: s_a_n2, fp8: n2_op_fp8.clone(), mat: Matrix::new(n2_op_evals, 0, n_model_vars) };

    let gate_cfg = ProjectionConfig { n_row_vars: 0, n_k_vars: n_model_vars, n_out_vars: n_ff_vars, s_w: s_gate };
    let up_cfg = ProjectionConfig { n_row_vars: 0, n_k_vars: n_model_vars, n_out_vars: n_ff_vars, s_w: s_up };
    let gate_wit = mixed::projection_witness::<B, Bf16>(&gate_cfg, &n2_op, &w_gate, None);
    let up_wit = mixed::projection_witness::<B, Bf16>(&up_cfg, &n2_op, &w_up, None);
    let g_bf16 = gate_wit.out.clone();
    let u_bf16 = up_wit.out.clone();

    let g_field: Vec<B> = g_bf16.iter().map(|q| q.to_field()).collect();
    let s_bf16: Vec<Bf16> =
        g_bf16.iter().map(|gv| Bf16::quantize(crate::stark::mlp::base::silu_ref(gv.dequantize()))).collect();
    let mut idx: Vec<usize> = (0..dff).collect();
    idx.sort_by(|&a, &b| g_field[a].into_bigint().cmp(&g_field[b].into_bigint()));
    idx.dedup_by(|&mut a, &mut b| g_field[a] == g_field[b]);
    let table = Table {
        inputs: idx.iter().map(|&i| g_field[i]).collect(),
        outputs: idx.iter().map(|&i| s_bf16[i].to_field()).collect(),
    };
    let s_field: Vec<B> = s_bf16.iter().map(|q| q.to_field()).collect();
    let silu_mat = Matrix::new(s_field, 0, n_ff_vars);
    let u_field: Vec<B> = u_bf16.iter().map(|q| q.to_field()).collect();
    let up_mat = Matrix::new(u_field, 0, n_ff_vars);

    let prod = crate::hadamard::hadamard(&silu_mat, &up_mat);
    let prod_frac = {
        let f = |v: &[Bf16]| {
            v.iter().map(|b| { let (_, m, k) = b.dyadic(); if m != 0 && k < 0 { (-k) as u32 } else { 0 } }).max().unwrap_or(0)
        };
        f(&s_bf16) + f(&u_bf16)
    };
    let p_bf16: Vec<Bf16> = cast::cast_values(&prod.evals, prod_frac);

    let (s_a_prod, prod_op_fp8): (i32, Vec<Fp8>) = cast::rescale_values(&p_bf16, RESCALE_TARGET);
    let prod_op_evals: Vec<B> = prod_op_fp8.iter().map(|q| q.to_field::<B>()).collect();
    let prod_op = CastOperand { s_a: s_a_prod, fp8: prod_op_fp8.clone(), mat: Matrix::new(prod_op_evals, 0, n_ff_vars) };
    let down_cfg = ProjectionConfig { n_row_vars: 0, n_k_vars: n_ff_vars, n_out_vars: n_model_vars, s_w: s_down };
    let down_wit = mixed::projection_witness::<B, Bf16>(&down_cfg, &prod_op, &w_down, None);
    let m_bf16 = down_wit.out.clone();
    let m_field: Vec<B> = m_bf16.iter().map(|q| q.to_field()).collect();

    let w_gate_mat = Matrix::new(w_gate.iter().map(|q| q.to_field::<B>()).collect(), n_model_vars, n_ff_vars);
    let w_up_mat = Matrix::new(w_up.iter().map(|q| q.to_field::<B>()).collect(), n_model_vars, n_ff_vars);
    let w_down_mat = Matrix::new(w_down.iter().map(|q| q.to_field::<B>()).collect(), n_ff_vars, n_model_vars);
    let (wgate_prover, wgate_c) = MultilinearPcs::<B>::commit(&pcs, &w_gate_mat.evals, n_model_vars + n_ff_vars);
    let (wup_prover, wup_c) = MultilinearPcs::<B>::commit(&pcs, &w_up_mat.evals, n_model_vars + n_ff_vars);
    let (wdown_prover, wdown_c) = MultilinearPcs::<B>::commit(&pcs, &w_down_mat.evals, n_ff_vars + n_model_vars);
    let (n2_prover, n2_c) = MultilinearPcs::<B>::commit(&pcs, &n2_op.mat.evals, n_model_vars);

    let sw = MlpSpineWitness {
        n2_op: &n2_op.mat, s_a_n2, gate_wide: &gate_wit.wide_evals, gate_out: &g_bf16,
        up_wide: &up_wit.wide_evals, up_out: &u_bf16, gate_field: &g_field, silu: &silu_mat, up_mat: &up_mat,
        prod: &prod, prod_frac, prod8: &p_bf16, prod_op: &prod_op.mat, prod_op_fp8: &prod_op_fp8, s_a_prod,
        down_wide: &down_wit.wide_evals, down_out: &m_bf16,
    };
    let ww = MlpSpineWeightsExt {
        w_gate: &w_gate_mat, wgate_prover: &wgate_prover, wgate_c: &wgate_c, s_gate,
        w_up: &w_up_mat, wup_prover: &wup_prover, wup_c: &wup_c, s_up,
        w_down: &w_down_mat, wdown_prover: &wdown_prover, wdown_c: &wdown_c, s_down,
    };

    // m_claim at an EXTENSION point (as the residual consumer would supply).
    let m_point: Vec<E> = (0..n_model_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let m_value = eval_base_at_ext(&m_field, &m_point);
    let m_claim = EvalClaim { point: m_point.clone(), value: m_value };

    let mut pt = Transcript::new(b"stark-mlp-spine-mixed-ext");
    let ((n2_a, n2_b), proof) =
        prove_mlp_spine_mixed_ext(&pcs, &sw, &ww, &table, 0, n_model_vars, n_ff_vars, &m_claim, &mut pt);

    let vw = MlpSpineVerifyWeightsExt {
        wgate_c: &wgate_c, s_gate, wup_c: &wup_c, s_up, wdown_c: &wdown_c, s_down, s_a_n2,
    };
    let verify_m = if tamper {
        EvalClaim { point: m_point, value: m_value + E::one() }
    } else {
        m_claim.clone()
    };
    let mut vt = Transcript::new(b"stark-mlp-spine-mixed-ext");
    // CONVENTION: the PUBLIC per-tensor scale, NOT `proof.prod_operand.scale_log2`
    // — see the note on `verify_mlp_spine_mixed_ext`.
    let out = verify_mlp_spine_mixed_ext(
        &pcs, &vw, &table, 0, n_model_vars, n_ff_vars, prod_frac, s_a_prod, &verify_m, &mut vt,
        &proof, &faithful_silu_spec,
    );

    if tamper {
        return out.is_none();
    }
    let (n2_a_v, n2_b_v) = match out {
        Some(x) => x,
        None => return false,
    };
    if (n2_a_v.point.clone(), n2_a_v.value) != (n2_a.point, n2_a.value) {
        return false;
    }
    if (n2_b_v.point.clone(), n2_b_v.value) != (n2_b.point, n2_b.value) {
        return false;
    }
    // Commit-nothing anchor: the base-committed FP8 operand opens (via
    // open_ext) to BOTH branch claims at their GF(p²) points.
    for claim in [&n2_a_v, &n2_b_v] {
        let mut ot = Transcript::new(b"stark-mlp-spine-ext-anchor");
        let (val, op) = pcs.open_ext(&n2_prover, &claim.point, &mut ot);
        if val != claim.value {
            return false;
        }
        let mut avt = Transcript::new(b"stark-mlp-spine-ext-anchor");
        if !pcs.verify_ext(&n2_c, &claim.point, claim.value, &op, n_model_vars, &mut avt) {
            return false;
        }
    }

    if scale_gate {
        // A2 gate (the 14th `scale_log2` site) — the prod operand cast must be
        // at the PUBLIC `s_a_prod`. It is spent only against `s_down`, and both
        // `wide_frac(s_a, s_w)` and `unscale_ext(.., s_a, s_w)` depend on the
        // SUM alone, so declaring `s_a_prod + k` with `s_down` absorbing `-k`
        // is claim-for-claim IDENTICAL arithmetic. Unbound, the exponent came
        // out of the proof and this ACCEPTED — a prover-chosen FP8
        // quantization of the down-projection operand.
        let k = 3i32;
        let vw_shift = MlpSpineVerifyWeightsExt {
            wgate_c: &wgate_c, s_gate, wup_c: &wup_c, s_up, wdown_c: &wdown_c, s_down: s_down - k, s_a_n2,
        };
        let mut vt_s = Transcript::new(b"stark-mlp-spine-mixed-ext");
        return verify_mlp_spine_mixed_ext(
            &pcs, &vw_shift, &table, 0, n_model_vars, n_ff_vars, prod_frac, s_a_prod + k, &m_claim, &mut vt_s,
            &proof, &faithful_silu_spec,
        )
        .is_none();
    }

    // A5 gate — the SiLU table ships with the proof; a table that is not the
    // public spec must reject. (`silu_out` is the SAME honest proof, checked
    // against a map the shipped table does not implement.)
    let not_silu = |v: B| -> B { v + B::from(1u64) };
    let mut vt_a5 = Transcript::new(b"stark-mlp-spine-mixed-ext");
    if verify_mlp_spine_mixed_ext(
        &pcs, &vw, &table, 0, n_model_vars, n_ff_vars, prod_frac, s_a_prod, &m_claim, &mut vt_a5,
        &proof, &not_silu,
    )
    .is_some()
    {
        return false; // a lookup table that is not the public SiLU spec
    }
    true
}

#[test]
fn mixed_mlp_spine_ext_verifies_and_rejects_under_ligero_goldilocks() {
    assert!(build_and_run(4, 3, false, false), "ligero/gl ext honest");
    assert!(build_and_run(4, 3, true, false), "ligero/gl ext tampered rejected");
}

/// A2 SCALE-BINDING GATE (extracted from `build_and_run`, same shape, same
/// assertion) — the 14th and last `scale_log2` site. `s_a_prod` is spent only
/// against `s_down`, and both `wide_frac(s_a, s_w)` and
/// `unscale_ext(.., s_a, s_w)` depend on the SUM alone, so `s_a_prod + k` with
/// `s_down` absorbing `-k` is claim-for-claim IDENTICAL arithmetic; only
/// `cast::verify_rescale_chained_ext_at_scale`'s comparison rejects it.
#[test]
fn mixed_mlp_spine_ext_rejects_the_compensating_scale_shift() {
    assert!(
        build_and_run(4, 3, false, true),
        "prod operand cast at a scale other than the public s_a_prod must be rejected"
    );
}

/// Column-slice (fused) weight matmul: several heads' Wq committed as ONE fused
/// matrix; each head's matmul opens its slice via the head-index prefix. Honest
/// head verifies; opening with the WRONG head prefix is rejected.
#[test]
fn fused_matmul_column_slice_verifies_and_rejects() {
    use crate::sumcheck_ext::eval_base_at_ext;
    use ark_ff::UniformRand;
    let (n_head_vars, n_model_vars, n_dim_vars) = (1usize, 2usize, 2usize); // 2 heads, dm=4, dh=4
    let (n_heads, dm, dh) = (1usize << n_head_vars, 1usize << n_model_vars, 1usize << n_dim_vars);
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();

    // Per-head weights (dm×dh) + the fused stack fused[h*weight_len + i] = Wq_h[i].
    let heads: Vec<Matrix<B>> = (0..n_heads)
        .map(|_| Matrix::new((0..dm * dh).map(|_| B::rand(&mut rng)).collect(), n_model_vars, n_dim_vars))
        .collect();
    let fused_evals: Vec<B> = heads.iter().flat_map(|m| m.evals.iter().copied()).collect();
    let (fused_prover, fused_c) = MultilinearPcs::<B>::commit(&pcs, &fused_evals, n_head_vars + n_model_vars + n_dim_vars);

    // Operand a (1 row × dm) and the product c = a·Wq_h for head h.
    let h = 1usize;
    let a = Matrix::new((0..dm).map(|_| B::rand(&mut rng)).collect(), 0, n_model_vars);
    let c = crate::matmul::matmul(&a, &heads[h]); // 1×dh
    let point: Vec<E> = (0..n_dim_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let c_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&c.evals, &point) };

    let prefix: Vec<E> = (0..n_head_vars).map(|i| if (h >> i) & 1 == 1 { E::one() } else { E::zero() }).collect();
    let mut pt = Transcript::new(b"fused-mm");
    let (a_claim, proof) = prove_chained_matmul_fused_ext(&pcs, &a, &heads[h], &fused_prover, &prefix, &c_claim, &mut pt);
    assert_eq!(a_claim.value, eval_base_at_ext(&a.evals, &a_claim.point), "reduced a claim == a MLE");

    let mut vt = Transcript::new(b"fused-mm");
    let out = verify_chained_matmul_fused_ext(&pcs, 0, n_model_vars, n_dim_vars, &fused_c, &prefix, &c_claim, &mut vt, &proof);
    assert!(out.is_some(), "honest fused head verifies");
    assert_eq!(out.unwrap().value, a_claim.value);

    // Wrong head prefix opens a different slice of the fused commitment → reject.
    let wrong: Vec<E> = (0..n_head_vars).map(|i| if ((h ^ 1) >> i) & 1 == 1 { E::one() } else { E::zero() }).collect();
    let mut vt2 = Transcript::new(b"fused-mm");
    assert!(
        verify_chained_matmul_fused_ext(&pcs, 0, n_model_vars, n_dim_vars, &fused_c, &wrong, &c_claim, &mut vt2, &proof).is_none(),
        "wrong head prefix rejected"
    );
}
