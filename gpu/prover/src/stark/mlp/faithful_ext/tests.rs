#![cfg(test)]
// TEST-ONLY IMPORTS, and they live HERE rather than in the file's top
// import block: a column-0 `#[cfg(test)]` used to truncate
// `tcb_scan::production_half` to the header and blind every source scan on
// this file. `production_half` no longer truncates, but a test-only import
// at file scope is still the wrong place for one.
use crate::hash_pcs::MultilinearPcsExt;
use crate::hash_pcs::MultilinearPcsProve;
use super::*;
use crate::hash_pcs::MultilinearPcs;
use ark_ff::UniformRand;
use ark_std::test_rng;

fn commit(pcs: &LigeroPcs, m: &Matrix<B>) -> (LigeroProverState<B>, LigeroCommitment) {
    let nv = m.n_row_vars + m.n_col_vars;
    MultilinearPcs::<B>::commit(pcs, &m.evals, nv)
}

struct Owned {
    s: i32,
    fp8: Vec<Fp8>,
    mat: Matrix<B>,
    prover: LigeroProverState<B>,
    c: LigeroCommitment,
}
fn own(pcs: &LigeroPcs, rows: usize, cols: usize, n_r: usize, n_c: usize, rng: &mut impl ark_std::rand::Rng) -> Owned {
    let real: Vec<f64> = (0..rows * cols).map(|_| (f64::rand(rng) - 0.5) * 0.1).collect();
    let mx = real.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    let s = if mx == 0.0 { 0 } else { (RESCALE_TARGET / mx).log2().floor() as i32 };
    let fp8: Vec<Fp8> = real.iter().map(|v| Fp8::quantize(*v * 2f64.powi(s))).collect();
    let mat = Matrix::new(fp8.iter().map(|q| q.to_field::<B>()).collect(), n_r, n_c);
    let (prover, c) = commit(pcs, &mat);
    Owned { s, fp8, mat, prover, c }
}

/// Faithful multi-row MLP half: the x3→x2 reduction reproduces the real
/// forward, verifies, opens the x2 anchor, rejects a tampered x3.
/// The `n_s_vars` shapes the `run`-driven tests cover; shared with the A2
/// gate below so it runs on exactly the same fixtures.
const RUN_SHAPES: [usize; 2] = [0, 2];

fn run(n_s_vars: usize) {
    run_with_scale_gate(n_s_vars, false);
}

/// [`run`], plus (when `scale_gate`) the A2 scale-binding gate as the tail,
/// whose verdict is RETURNED — so the named test that asks for it cannot be
/// satisfied by a body that no longer performs the shift. Returns `false`
/// when `scale_gate` is off (the gate did not run).
fn run_with_scale_gate(n_s_vars: usize, scale_gate: bool) -> bool {
    let (n_model_vars, n_ff_vars) = (2usize, 3usize); // dm=4, dff=8
    let (s, dm, dff) = (1usize << n_s_vars, 1usize << n_model_vars, 1usize << n_ff_vars);
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();

    let x2_bf16: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
    let gate = own(&pcs, dm, dff, n_model_vars, n_ff_vars, &mut rng);
    let up = own(&pcs, dm, dff, n_model_vars, n_ff_vars, &mut rng);
    let down = own(&pcs, dff, dm, n_ff_vars, n_model_vars, &mut rng);

    let w_fp8 = MlpFp8Weights {
        gate: &gate.fp8, s_gate: gate.s, up: &up.fp8, s_up: up.s, down: &down.fp8, s_down: down.s,
    };
    let wit = forward(&x2_bf16, &w_fp8, n_s_vars, n_model_vars, n_ff_vars);

    let gate_cw = Cw { mat: &gate.mat, prover: &gate.prover, c: &gate.c, s: gate.s };
    let up_cw = Cw { mat: &up.mat, prover: &up.prover, c: &up.c, s: up.s };
    let down_cw = Cw { mat: &down.mat, prover: &down.prover, c: &down.c, s: down.s };
    let weights = MlpWeights { gate: &gate_cw, up: &up_cw, down: &down_cw };

    // commit x2 (the residual anchor).
    let x2_mat = Matrix::new(wit.x2_evals.clone(), n_s_vars, n_model_vars);
    let (xp, xc) = commit(&pcs, &x2_mat);

    // x3 claim at a random extension point.
    let point: Vec<E> = (0..n_s_vars + n_model_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let x3_evals: Vec<B> = wit.x3_out.iter().map(|q| q.to_field::<B>()).collect();
    let x3_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&x3_evals, &point) };

    let mut pt = Transcript::new(b"mlp-faithful");
    let (x2_claim, proof) = prove_mlp_faithful_ext(&pcs, &wit, &weights, &x3_claim, &mut pt);

    let mlp_vw = MlpSpineVerifyWeightsExt {
        wgate_c: &gate.c, s_gate: gate.s, wup_c: &up.c, s_up: up.s, wdown_c: &down.c, s_down: down.s,
        s_a_n2: wit.s_a_n2,
    };
    let vp = MlpFaithfulVerify {
        mlp_vw: &mlp_vw, table: &wit.table, n_s_vars, n_model_vars, n_ff_vars, prod_frac: wit.prod_frac,
        s_a_prod: wit.s_a_prod, frac_wide: wit.frac_wide, x3_frac: wit.x3_frac, rms2: wit.rms2,
    };
    let mut vt = Transcript::new(b"mlp-faithful");
    let out = verify_mlp_faithful_ext(&pcs, &vp, &x3_claim, &mut vt, &proof).expect("honest mlp half verifies");
    assert_eq!((out.point.clone(), out.value), (x2_claim.point.clone(), x2_claim.value));
    assert_eq!(out.value, eval_base_at_ext(&wit.x2_evals, &out.point), "x2 claim matches committed x2 MLE");
    let mut ot = Transcript::new(b"mlp-x2");
    let (val, op) = pcs.open_ext(&xp, &out.point, &mut ot);
    assert_eq!(val, out.value);
    let mut avt = Transcript::new(b"mlp-x2");
    assert!(pcs.verify_ext(&xc, &out.point, out.value, &op, n_s_vars + n_model_vars, &mut avt), "x2 open verifies");

    // Tampered x3 claim must reject.
    let bad = EvalClaim { point, value: x3_claim.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"mlp-faithful");
    assert!(verify_mlp_faithful_ext(&pcs, &vp, &bad, &mut vt2, &proof).is_none(), "tampered x3 rejected");

    // A2 gate — the n2 operand cast must be at the PUBLIC `s_a_n2` (see
    // `cast::verify_rescale_chained_ext_at_scale`). `s_a_n2` is otherwise
    // spent only in the gate/up legs, and BOTH `wide_frac(s_a, s_w)` and
    // `unscale_ext(.., s_a, s_w)` depend on the SUM alone — so declaring
    // `s_a_n2 + k` with the gate/up weight scales absorbing `-k` produces
    // claim-for-claim identical arithmetic. Unbound, the cast exponent came
    // out of the proof and this ACCEPTED: a free `2^(s'−s)` on n2.
    if !scale_gate {
        return false;
    }
    let k = 3i32;
    let mlp_vw_shift = MlpSpineVerifyWeightsExt {
        wgate_c: &gate.c, s_gate: gate.s - k, wup_c: &up.c, s_up: up.s - k, wdown_c: &down.c, s_down: down.s,
        s_a_n2: wit.s_a_n2 + k,
    };
    let vp_shift = MlpFaithfulVerify { mlp_vw: &mlp_vw_shift, ..vp };
    let mut vt3 = Transcript::new(b"mlp-faithful");
    verify_mlp_faithful_ext(&pcs, &vp_shift, &x3_claim, &mut vt3, &proof).is_none()
}

/// A2 SCALE-BINDING GATE (extracted from `run`, same shapes, same assertion).
///
/// Both `wide_frac(s_a, s_w)` and `unscale_ext(.., s_a, s_w)` depend on the
/// SUM `s_a + s_w`, so `s_a_n2 + k` with the gate/up weight scales absorbing
/// `-k` is claim-for-claim identical arithmetic. Only
/// `cast::verify_rescale_chained_ext_at_scale`'s comparison against the public
/// `s_a_n2` can reject it.
#[test]
fn mlp_faithful_rejects_the_compensating_scale_shift() {
    for n_s_vars in RUN_SHAPES {
        assert!(
            run_with_scale_gate(n_s_vars, true),
            "n2 operand cast at a scale other than the public s_a_n2 must be rejected \
             (n_s_vars={n_s_vars})"
        );
    }
}

/// Single-row (decode) MLP half.
#[test]
fn mlp_faithful_single_row_verifies_and_rejects() {
    run(0);
}

/// Multi-row (S=4 prompt) MLP half.
#[test]
fn mlp_faithful_multi_row_verifies_and_rejects() {
    run(2);
}

/// **ATTACK (round 10), REFUTED: the faithful path's SiLU table IS
/// validated.** Round 9 §7c recorded the opposite —
///
/// > The SiLU lookup `table` on `MlpFaithfulVerify` has the same shape ...
/// > and this family does not compare it against `silu_public_table`.
///
/// — and that is wrong. `verify_mlp_faithful_ext` passes
/// `stark::mlp::ext::faithful_silu_spec` down to
/// `verify_mlp_spine_mixed_ext`, which routes through
/// `verify_lookup_chained_SPEC_ext`; `check_table_spec` then demands
/// strictly increasing inputs and `spec(input) == output` for EVERY entry.
/// Round 9 looked for an equality against `silu_public_table` and did not
/// find one, because the check is pointwise against the closed form instead
/// — which is strictly stronger for a sparse gather table.
///
/// Executed with the only forgery that isolates the check. Appending one
/// (input, output) pair the proof never gathers is invisible to everything
/// else: `verify_lookup_chained_ext` absorbs `perm` and NOT the table, so
/// the transcript is byte-identical, and `outputs_recomp`/`values_recomp`
/// only ever read the rows `perm` names, so the arithmetic is identical
/// too. Nothing but `check_table_spec` can refuse it — and it does.
///
/// Keeping this executed matters more than the average refutation: the
/// non-absorbed table means a future switch back to the bare
/// `verify_lookup_chained_ext` at this site would restore a
/// choose-your-own-nonlinearity forgery with NO other symptom.
#[test]
fn the_faithful_mlp_verifier_refuses_a_table_entry_that_is_not_the_silu() {
    use crate::stark::mlp::ext::faithful_silu_spec;
    let (n_s_vars, n_model_vars, n_ff_vars) = (2usize, 2usize, 3usize);
    let (s, dm, dff) = (1usize << n_s_vars, 1usize << n_model_vars, 1usize << n_ff_vars);
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();

    let x2_bf16: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
    let gate = own(&pcs, dm, dff, n_model_vars, n_ff_vars, &mut rng);
    let up = own(&pcs, dm, dff, n_model_vars, n_ff_vars, &mut rng);
    let down = own(&pcs, dff, dm, n_ff_vars, n_model_vars, &mut rng);
    let w_fp8 = MlpFp8Weights {
        gate: &gate.fp8, s_gate: gate.s, up: &up.fp8, s_up: up.s, down: &down.fp8, s_down: down.s,
    };
    let wit = forward(&x2_bf16, &w_fp8, n_s_vars, n_model_vars, n_ff_vars);
    let gate_cw = Cw { mat: &gate.mat, prover: &gate.prover, c: &gate.c, s: gate.s };
    let up_cw = Cw { mat: &up.mat, prover: &up.prover, c: &up.c, s: up.s };
    let down_cw = Cw { mat: &down.mat, prover: &down.prover, c: &down.c, s: down.s };
    let weights = MlpWeights { gate: &gate_cw, up: &up_cw, down: &down_cw };

    let point: Vec<E> =
        (0..n_s_vars + n_model_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let x3_evals: Vec<B> = wit.x3_out.iter().map(|q| q.to_field::<B>()).collect();
    let x3_claim = EvalClaim { value: eval_base_at_ext(&x3_evals, &point), point };
    let mut pt = Transcript::new(b"rt10-silu");
    let (_x2_claim, proof) = prove_mlp_faithful_ext(&pcs, &wit, &weights, &x3_claim, &mut pt);

    let mlp_vw = MlpSpineVerifyWeightsExt {
        wgate_c: &gate.c, s_gate: gate.s, wup_c: &up.c, s_up: up.s, wdown_c: &down.c, s_down: down.s,
        s_a_n2: wit.s_a_n2,
    };
    let verdict = |table: &crate::lookup::Table<B>| {
        let vp = MlpFaithfulVerify {
            mlp_vw: &mlp_vw, table, n_s_vars, n_model_vars, n_ff_vars, prod_frac: wit.prod_frac,
            s_a_prod: wit.s_a_prod, frac_wide: wit.frac_wide, x3_frac: wit.x3_frac, rms2: wit.rms2,
        };
        let mut vt = Transcript::new(b"rt10-silu");
        verify_mlp_faithful_ext(&pcs, &vp, &x3_claim, &mut vt, &proof).is_some()
    };
    assert!(verdict(&wit.table), "control: the honest SiLU table verifies");

    // One appended row, strictly above every real input so the ordering
    // check still passes, whose output is NOT the SiLU of its input. No
    // `perm` index reaches it and the table is not absorbed, so the only
    // thing in the tree that can see it is `check_table_spec`.
    let mut forged = wit.table.clone();
    let hi = *forged.inputs.last().expect("non-empty table") + B::from(1u64 << 40);
    assert_ne!(faithful_silu_spec(hi), B::from(0u64), "pick an input whose SiLU is not zero");
    forged.inputs.push(hi);
    forged.outputs.push(B::from(0u64));
    assert!(
        !verdict(&forged),
        "THE FAITHFUL MLP VERIFIER ACCEPTS A NON-SiLU TABLE ENTRY. If this fires, the spine \
         has been switched back to the bare `verify_lookup_chained_ext` and the nonlinearity \
         is the prover's to choose."
    );
}
