#![cfg(test)]
// TEST-ONLY IMPORTS, and they live HERE rather than in the file's top
// import block: a column-0 `#[cfg(test)]` used to truncate
// `tcb_scan::production_half` to the header and blind every source scan on
// this file. `production_half` no longer truncates, but a test-only import
// at file scope is still the wrong place for one.
use crate::hash_pcs::MultilinearPcsExt;
use crate::hash_pcs::MultilinearPcsProve;
use super::*;
use crate::hash_pcs::{LigeroPcs, MultilinearPcs};
use ark_ff::UniformRand;
use ark_std::test_rng;

fn commit(pcs: &LigeroPcs, m: &Matrix<B>) -> (LigeroProverState<B>, LigeroCommitment) {
    let nv = m.n_row_vars + m.n_col_vars;
    MultilinearPcs::<B>::commit(pcs, &m.evals, nv)
}

/// EVERY ROW of [`attn_faithful_rows_ok`], one perturbation each.
///
/// The whole-model gate
/// (`stark::model::faithful_ext::tests::the_prefill_verifier_refuses_declared_
/// exponents_that_are_not_the_derived_ones`) drives a real malicious prover
/// end to end, which is the strong direction — but it can only reach the rows
/// an honest prover can still BUILD a proof for. Two of these it cannot:
///
///   * the `attn_frac` FLOOR. Round 11 tried and recorded why: the forward's
///     pass 2 computes `up = attn_frac − num_frac` as a `u32` and UNDERFLOWS
///     before it can emit a coarse requant, so no consistent prover exists to
///     run through the model gate. That underflow is a data property of the
///     honest prover and NOT a verifier check — the reason this row is
///     stated at all.
///   * the ARITY/TOTALITY rows, which are unreachable through a builder that
///     always fills the slices from the same witness. They are here because
///     round 11 §4/§5 found two reachable verifier ABORTS through exactly
///     this kind of unstated shape assumption, and an abort is not a
///     rejection.
///
/// So this gate tests the predicate directly. It is the cheap half of the
/// pair, not a substitute for it.
#[test]
fn the_attention_preamble_refuses_every_row_it_states() {
    let pcs = LigeroPcs { queries: 4 };
    let mat = Matrix::new(vec![B::from(3u64); 4], 1, 1);
    let (_pv, c) = commit(&pcs, &mat);

    /// The rows' inputs, so a case is one field moved.
    #[derive(Clone)]
    struct Rows {
        nq: usize,
        nkv: usize,
        s_a_n1: i32,
        s_w: i32,
        in_frac: u32,
        r_frac: u32,
        frac_wide: u32,
        attn_frac: u32,
        x2_frac: u32,
        qf: Vec<u32>,
        kf: Vec<u32>,
        vf: Vec<u32>,
        n_model_vars: usize,
        n_col: usize,
    }
    let (s_a_n1, s_w) = (4i32, 2i32);
    let honest_proj = (crate::attention::FP8_PRODUCT_FRAC_BITS as i32 + s_a_n1 + s_w) as u32;
    let base = Rows {
        nq: 4,
        nkv: 2,
        s_a_n1,
        s_w,
        in_frac: 9,
        r_frac: 16,
        frac_wide: 25,
        attn_frac: 18,
        x2_frac: 18,
        qf: vec![honest_proj; 4],
        kf: vec![honest_proj; 2],
        vf: vec![honest_proj; 2],
        n_model_vars: 3,
        n_col: 3,
    };
    let judge = |r: &Rows| -> bool {
        let cw = |s: i32| CwV { c: &c, s, n_head_vars: 1 };
        let rope_cfg = RopeConfig::llama_bf16(1, 2, 0);
        let sum_i: Vec<Vec<u128>> = vec![vec![1u128]; r.nq];
        let sum_f: Vec<Vec<B>> = vec![vec![B::from(1u64)]; r.nq];
        let vp = AttnFaithfulVerify {
            wq: cw(r.s_w),
            wo: cw(r.s_w),
            wk: cw(r.s_w),
            wv: cw(r.s_w),
            s_a_n1: r.s_a_n1,
            rms: RmsNormParams {
                n_col: r.n_col,
                in_frac: r.in_frac,
                r_frac: r.r_frac,
                eps_magnitude: 1,
                accuracy_bits: 8,
            },
            n_s_vars: 1,
            n_model_vars: r.n_model_vars,
            n_dim_vars: 2,
            n_q_heads: r.nq,
            n_kv_heads: r.nkv,
            x2_frac: r.x2_frac,
            frac_wide: r.frac_wide,
            qk_proj_frac_q: &r.qf,
            qk_proj_frac_k: &r.kf,
            v_proj_frac: &r.vf,
            rope_cfg: &rope_cfg,
            sum_exp_int: &sum_i,
            sum_exp_field: &sum_f,
            attn_frac: r.attn_frac,
        };
        attn_faithful_rows_ok(&vp)
    };
    assert!(judge(&base), "control: the honest parameter set passes every row");

    let cases: [(&str, fn(&mut Rows)); 12] = [
        ("n_col is not the model width", |r| r.n_col += 1),
        ("frac_wide is not in_frac + r_frac", |r| r.frac_wide += 1),
        ("frac_wide below r_frac (the u32 underflow this row must not take)", |r| {
            r.frac_wide = 3
        }),
        ("a Q-projection frac off the operand+weight scales", |r| r.qf[2] += 1),
        ("a K-projection frac off the operand+weight scales", |r| r.kf[1] -= 1),
        ("a V-projection frac off the operand+weight scales", |r| r.vf[0] += 4),
        ("the residual cast off the attention output's grid", |r| r.x2_frac += 1),
        ("attn_frac below the residual's own frac (the softmax-precision floor)", |r| {
            r.attn_frac = r.in_frac - 1;
            r.x2_frac = r.in_frac - 1;
        }),
        ("a short per-head projection-frac vector", |r| {
            r.qf.pop();
        }),
        ("a short per-group projection-frac vector", |r| {
            r.vf.pop();
        }),
        ("a short per-head denominator vector", |r| r.nq = 8),
        ("zero kv heads", |r| r.nkv = 0),
    ];
    for (what, mutate) in cases {
        let mut r = base.clone();
        mutate(&mut r);
        assert!(!judge(&r), "the attention preamble accepted: {what}");
    }
}

/// A random fp8 weight matrix (rows×cols) + its pow2 scale + field Matrix.
fn rand_w<R: ark_std::rand::Rng>(
    rows: usize,
    cols: usize,
    n_r: usize,
    n_c: usize,
    rng: &mut R,
) -> (i32, Vec<Fp8>, Matrix<B>) {
    let real: Vec<f64> = (0..rows * cols).map(|_| (f64::rand(rng) - 0.5) * 0.2).collect();
    let mx = real.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    let s = if mx == 0.0 { 0 } else { (RESCALE_TARGET / mx).log2().floor() as i32 };
    let fp8: Vec<Fp8> = real.iter().map(|v| Fp8::quantize(*v * 2f64.powi(s))).collect();
    let mat = Matrix::new(fp8.iter().map(|q| q.to_field::<B>()).collect(), n_r, n_c);
    (s, fp8, mat)
}

/// A FUSED weight-type for a test: `n_heads` matrices sharing ONE pow2 scale
/// (as real Llama's per-layer per-type scale), stacked and committed ONCE.
struct FusedOwned {
    s: i32,
    fp8: Vec<Vec<Fp8>>,    // per head
    mats: Vec<Matrix<B>>,  // per head (field, for the sumcheck)
    prover: LigeroProverState<B>,
    c: LigeroCommitment,
    n_head_vars: usize,
}
fn fused_own(
    pcs: &LigeroPcs,
    n_heads: usize,
    rows: usize,
    cols: usize,
    n_r: usize,
    n_c: usize,
    rng: &mut impl ark_std::rand::Rng,
) -> FusedOwned {
    let reals: Vec<Vec<f64>> =
        (0..n_heads).map(|_| (0..rows * cols).map(|_| (f64::rand(rng) - 0.5) * 0.2).collect()).collect();
    let mx = reals.iter().flatten().fold(0.0f64, |a, v| a.max(v.abs()));
    let s = if mx == 0.0 { 0 } else { (RESCALE_TARGET / mx).log2().floor() as i32 };
    let fp8: Vec<Vec<Fp8>> =
        reals.iter().map(|r| r.iter().map(|v| Fp8::quantize(*v * 2f64.powi(s))).collect()).collect();
    let mats: Vec<Matrix<B>> =
        fp8.iter().map(|f| Matrix::new(f.iter().map(|q| q.to_field::<B>()).collect(), n_r, n_c)).collect();
    let fused_evals: Vec<B> = mats.iter().flat_map(|m| m.evals.iter().copied()).collect();
    let n_head_vars = (usize::BITS - 1 - n_heads.leading_zeros()) as usize;
    let (prover, c) = MultilinearPcs::<B>::commit(pcs, &fused_evals, n_head_vars + n_r + n_c);
    FusedOwned { s, fp8, mats, prover, c, n_head_vars }
}

/// Run the faithful GQA attention half at the given head layout; the x2->x
/// reduction reproduces the real forward, verifies, opens the x anchor; a
/// tampered x2 claim is rejected.
/// The head layouts every `run`/`run_batched` test covers; shared with the A2
/// scale-binding gates below so they run on exactly the same fixtures.
const RUN_SHAPES: [(usize, usize); 3] = [(1, 1), (2, 1), (4, 2)];

fn run(n_q_heads: usize, n_kv_heads: usize) {
    run_with_scale_gate(n_q_heads, n_kv_heads, false);
}

/// [`run`], plus (when `scale_gate`) the A2 scale-binding gate as the tail,
/// whose verdict is RETURNED. Returns `false` when the gate did not run.
fn run_with_scale_gate(n_q_heads: usize, n_kv_heads: usize, scale_gate: bool) -> bool {
    let (n_s_vars, n_model_vars, n_dim_vars) = (1usize, 2usize, 2usize); // S=2, dm=4, dh=4
    let (s, dm, dh) = (1usize << n_s_vars, 1usize << n_model_vars, 1usize << n_dim_vars);
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();

    let x_bf16: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
    let wq = fused_own(&pcs, n_q_heads, dm, dh, n_model_vars, n_dim_vars, &mut rng);
    let wo = fused_own(&pcs, n_q_heads, dh, dm, n_dim_vars, n_model_vars, &mut rng);
    let wk = fused_own(&pcs, n_kv_heads, dm, dh, n_model_vars, n_dim_vars, &mut rng);
    let wv = fused_own(&pcs, n_kv_heads, dm, dh, n_model_vars, n_dim_vars, &mut rng);

    let heads_fp8: Vec<HeadFp8> =
        (0..n_q_heads).map(|h| HeadFp8 { wq: &wq.fp8[h], s_wq: wq.s, wo: &wo.fp8[h], s_wo: wo.s }).collect();
    let kv_fp8: Vec<KvFp8> =
        (0..n_kv_heads).map(|g| KvFp8 { wk: &wk.fp8[g], s_wk: wk.s, wv: &wv.fp8[g], s_wv: wv.s }).collect();
    let w_fp8 = AttnFp8Weights { heads: &heads_fp8, kv: &kv_fp8 };

    let rope_cfg = RopeConfig::llama_bf16(n_s_vars, n_dim_vars, 0);
    let wit = forward(&x_bf16, &w_fp8, &rope_cfg, n_s_vars, n_model_vars, n_dim_vars, n_q_heads, n_kv_heads);

    let weights = AttnWeights {
        wq: FusedW { heads: &wq.mats, prover: &wq.prover, c: &wq.c, s: wq.s, n_head_vars: wq.n_head_vars },
        wo: FusedW { heads: &wo.mats, prover: &wo.prover, c: &wo.c, s: wo.s, n_head_vars: wo.n_head_vars },
        wk: FusedW { heads: &wk.mats, prover: &wk.prover, c: &wk.c, s: wk.s, n_head_vars: wk.n_head_vars },
        wv: FusedW { heads: &wv.mats, prover: &wv.prover, c: &wv.c, s: wv.s, n_head_vars: wv.n_head_vars },
    };

    // commit x (the residual anchor).
    let x_mat = Matrix::new(wit.x_evals.clone(), n_s_vars, n_model_vars);
    let (xp, xc) = commit(&pcs, &x_mat);

    // x2 claim at a random extension point.
    let point: Vec<E> = (0..n_s_vars + n_model_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let x2_evals: Vec<B> = wit.x2_out.iter().map(|q| q.to_field::<B>()).collect();
    let x2_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&x2_evals, &point) };

    let mut pt = Transcript::new(b"attn-faithful");
    let (x_claim, proof) = prove_attn_faithful_ext(&pcs, &wit, &weights, &x2_claim, &mut pt);

    let qk_proj_frac_q: Vec<u32> = wit.heads.iter().map(|h| h.qk_proj_frac_q).collect();
    let qk_proj_frac_k: Vec<u32> = wit.kv.iter().map(|k| k.qk_proj_frac_k).collect();
    let v_proj_frac: Vec<u32> = wit.kv.iter().map(|k| k.v_proj_frac).collect();
    let sum_exp_int: Vec<Vec<u128>> = wit.heads.iter().map(|h| h.sum_exp_int.clone()).collect();
    let sum_exp_field: Vec<Vec<B>> = wit.heads.iter().map(|h| h.sum_exp_field.clone()).collect();
    let vp = AttnFaithfulVerify {
        wq: CwV { c: &wq.c, s: wq.s, n_head_vars: wq.n_head_vars },
        wo: CwV { c: &wo.c, s: wo.s, n_head_vars: wo.n_head_vars },
        wk: CwV { c: &wk.c, s: wk.s, n_head_vars: wk.n_head_vars },
        wv: CwV { c: &wv.c, s: wv.s, n_head_vars: wv.n_head_vars },
        s_a_n1: wit.s_a_n1, rms: wit.rms,
        n_s_vars, n_model_vars, n_dim_vars, n_q_heads, n_kv_heads, x2_frac: wit.x2_frac, frac_wide: wit.frac_wide,
        qk_proj_frac_q: &qk_proj_frac_q, qk_proj_frac_k: &qk_proj_frac_k, v_proj_frac: &v_proj_frac,
        rope_cfg: &rope_cfg, sum_exp_int: &sum_exp_int, sum_exp_field: &sum_exp_field,
        attn_frac: wit.attn_frac,
    };
    let mut vt = Transcript::new(b"attn-faithful");
    let out = verify_attn_faithful_ext(&pcs, &vp, &x2_claim, &mut vt, &proof).expect("honest attn half verifies");
    assert_eq!((out.point.clone(), out.value), (x_claim.point.clone(), x_claim.value));
    // x anchor opens to the reduced claim.
    assert_eq!(out.value, eval_base_at_ext(&wit.x_evals, &out.point), "x claim matches committed x MLE");
    let mut ot = Transcript::new(b"attn-x");
    let (val, op) = pcs.open_ext(&xp, &out.point, &mut ot);
    assert_eq!(val, out.value);
    let mut avt = Transcript::new(b"attn-x");
    assert!(pcs.verify_ext(&xc, &out.point, out.value, &op, n_s_vars + n_model_vars, &mut avt), "x open verifies");

    // Tampered x2 claim must reject.
    let bad = EvalClaim { point, value: x2_claim.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"attn-faithful");
    assert!(verify_attn_faithful_ext(&pcs, &vp, &bad, &mut vt2, &proof).is_none(), "tampered x2 rejected");

    // A2 gate — the operand cast's exponent must be BOUND to the public
    // `s_a_n1` (see `cast::verify_rescale_chained_ext_at_scale`). `s_a_n1`
    // reaches this verifier only through the rounding relation of
    // `proof.rescale` (which, unbound, took the exponent out of the PROOF)
    // and through the `s_a_n1 + w.s` unscale sums, so declaring an operand
    // scale `k` too large with the Q/K/V weight scales absorbing the same
    // `k` is claim-for-claim IDENTICAL arithmetic. Since the weight scales
    // are fixed public model data in deployment, the surviving freedom is a
    // free `2^(s'−s)` factor on the activation entering Q/K/V.
    if !scale_gate {
        return false;
    }
    let k = 3i32;
    let vp_shift = AttnFaithfulVerify {
        wq: CwV { c: &wq.c, s: wq.s - k, n_head_vars: wq.n_head_vars },
        wk: CwV { c: &wk.c, s: wk.s - k, n_head_vars: wk.n_head_vars },
        wv: CwV { c: &wv.c, s: wv.s - k, n_head_vars: wv.n_head_vars },
        s_a_n1: wit.s_a_n1 + k,
        ..vp
    };
    let mut vt3 = Transcript::new(b"attn-faithful");
    verify_attn_faithful_ext(&pcs, &vp_shift, &x2_claim, &mut vt3, &proof).is_none()
}

/// A2 SCALE-BINDING GATE for the serial faithful attention half (extracted
/// from `run`, same shapes, same assertion). `s_a_n1` reaches the verifier
/// only through `proof.rescale`'s rounding relation and the `s_a_n1 + w.s`
/// unscale sums, so `+k` here against `-k` on the Q/K/V weight scales is
/// claim-for-claim identical arithmetic; only
/// `cast::verify_rescale_chained_ext_at_scale`'s comparison rejects it.
#[test]
fn attn_faithful_rejects_the_compensating_scale_shift() {
    for (n_q_heads, n_kv_heads) in RUN_SHAPES {
        assert!(
            run_with_scale_gate(n_q_heads, n_kv_heads, true),
            "operand cast at a scale other than the public s_a_n1 must be rejected \
             (q={n_q_heads}, kv={n_kv_heads})"
        );
    }
}

/// Single-head (1q/1kv): the historical faithful attention half.
#[test]
fn attn_faithful_single_head_verifies_and_rejects() {
    run(1, 1);
}

/// GQA with a shared kv head (2 q heads reading 1 kv head).
#[test]
fn attn_faithful_gqa_shared_kv_verifies_and_rejects() {
    run(2, 1);
}

/// GQA with grouping (4 q heads over 2 kv heads, group size 2).
#[test]
fn attn_faithful_gqa_grouped_verifies_and_rejects() {
    run(4, 2);
}

/// Same as `run`, but exercises the RLC-BATCHED forward faithful prover
/// (`prove_attn_faithful_batched_ext`), which collapses the per-q-head
/// `av = exp·V` and `scores = Q·Kᵀ` virtual-matmul sum-checks into ONE
/// batched RLC sum-check each (via `prove_matmul_virtual_batch_ext`). It must
/// (a) verify, (b) reduce x2 → the true `x` residual MLE (soundness), and
/// (c) reject a tampered x2 claim. This is the #5b attention-batching lever;
/// the un-batched `prove_attn_faithful_ext` stays the bit-exact oracle.
fn run_batched(n_q_heads: usize, n_kv_heads: usize) {
    run_batched_with_scale_gate(n_q_heads, n_kv_heads, false);
}

/// [`run_batched`], plus (when `scale_gate`) the A2 scale-binding gate as the
/// tail, whose verdict is RETURNED. Returns `false` when the gate did not run.
fn run_batched_with_scale_gate(n_q_heads: usize, n_kv_heads: usize, scale_gate: bool) -> bool {
    let (n_s_vars, n_model_vars, n_dim_vars) = (1usize, 2usize, 2usize);
    let (s, dm, dh) = (1usize << n_s_vars, 1usize << n_model_vars, 1usize << n_dim_vars);
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();

    let x_bf16: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
    let wq = fused_own(&pcs, n_q_heads, dm, dh, n_model_vars, n_dim_vars, &mut rng);
    let wo = fused_own(&pcs, n_q_heads, dh, dm, n_dim_vars, n_model_vars, &mut rng);
    let wk = fused_own(&pcs, n_kv_heads, dm, dh, n_model_vars, n_dim_vars, &mut rng);
    let wv = fused_own(&pcs, n_kv_heads, dm, dh, n_model_vars, n_dim_vars, &mut rng);

    let heads_fp8: Vec<HeadFp8> =
        (0..n_q_heads).map(|h| HeadFp8 { wq: &wq.fp8[h], s_wq: wq.s, wo: &wo.fp8[h], s_wo: wo.s }).collect();
    let kv_fp8: Vec<KvFp8> =
        (0..n_kv_heads).map(|g| KvFp8 { wk: &wk.fp8[g], s_wk: wk.s, wv: &wv.fp8[g], s_wv: wv.s }).collect();
    let w_fp8 = AttnFp8Weights { heads: &heads_fp8, kv: &kv_fp8 };

    let rope_cfg = RopeConfig::llama_bf16(n_s_vars, n_dim_vars, 0);
    let wit = forward(&x_bf16, &w_fp8, &rope_cfg, n_s_vars, n_model_vars, n_dim_vars, n_q_heads, n_kv_heads);

    let weights = AttnWeights {
        wq: FusedW { heads: &wq.mats, prover: &wq.prover, c: &wq.c, s: wq.s, n_head_vars: wq.n_head_vars },
        wo: FusedW { heads: &wo.mats, prover: &wo.prover, c: &wo.c, s: wo.s, n_head_vars: wo.n_head_vars },
        wk: FusedW { heads: &wk.mats, prover: &wk.prover, c: &wk.c, s: wk.s, n_head_vars: wk.n_head_vars },
        wv: FusedW { heads: &wv.mats, prover: &wv.prover, c: &wv.c, s: wv.s, n_head_vars: wv.n_head_vars },
    };

    let x_mat = Matrix::new(wit.x_evals.clone(), n_s_vars, n_model_vars);
    let (xp, xc) = commit(&pcs, &x_mat);

    let point: Vec<E> = (0..n_s_vars + n_model_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let x2_evals: Vec<B> = wit.x2_out.iter().map(|q| q.to_field::<B>()).collect();
    let x2_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&x2_evals, &point) };

    let mut pt = Transcript::new(b"attn-faithful-batched");
    let (x_claim, proof) = prove_attn_faithful_batched_ext(&pcs, &wit, &weights, &x2_claim, &mut pt);

    let qk_proj_frac_q: Vec<u32> = wit.heads.iter().map(|h| h.qk_proj_frac_q).collect();
    let qk_proj_frac_k: Vec<u32> = wit.kv.iter().map(|k| k.qk_proj_frac_k).collect();
    let v_proj_frac: Vec<u32> = wit.kv.iter().map(|k| k.v_proj_frac).collect();
    let sum_exp_int: Vec<Vec<u128>> = wit.heads.iter().map(|h| h.sum_exp_int.clone()).collect();
    let sum_exp_field: Vec<Vec<B>> = wit.heads.iter().map(|h| h.sum_exp_field.clone()).collect();
    let vp = AttnFaithfulVerify {
        wq: CwV { c: &wq.c, s: wq.s, n_head_vars: wq.n_head_vars },
        wo: CwV { c: &wo.c, s: wo.s, n_head_vars: wo.n_head_vars },
        wk: CwV { c: &wk.c, s: wk.s, n_head_vars: wk.n_head_vars },
        wv: CwV { c: &wv.c, s: wv.s, n_head_vars: wv.n_head_vars },
        s_a_n1: wit.s_a_n1, rms: wit.rms,
        n_s_vars, n_model_vars, n_dim_vars, n_q_heads, n_kv_heads, x2_frac: wit.x2_frac, frac_wide: wit.frac_wide,
        qk_proj_frac_q: &qk_proj_frac_q, qk_proj_frac_k: &qk_proj_frac_k, v_proj_frac: &v_proj_frac,
        rope_cfg: &rope_cfg, sum_exp_int: &sum_exp_int, sum_exp_field: &sum_exp_field,
        attn_frac: wit.attn_frac,
    };
    let mut vt = Transcript::new(b"attn-faithful-batched");
    let out =
        verify_attn_faithful_batched_ext(&pcs, &vp, &x2_claim, &mut vt, &proof).expect("batched attn verifies");
    assert_eq!((out.point.clone(), out.value), (x_claim.point.clone(), x_claim.value));
    assert_eq!(out.value, eval_base_at_ext(&wit.x_evals, &out.point), "x claim matches committed x MLE");
    let mut ot = Transcript::new(b"attn-x");
    let (val, op) = pcs.open_ext(&xp, &out.point, &mut ot);
    assert_eq!(val, out.value);
    let mut avt = Transcript::new(b"attn-x");
    assert!(pcs.verify_ext(&xc, &out.point, out.value, &op, n_s_vars + n_model_vars, &mut avt), "x open verifies");

    let bad = EvalClaim { point, value: x2_claim.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"attn-faithful-batched");
    assert!(verify_attn_faithful_batched_ext(&pcs, &vp, &bad, &mut vt2, &proof).is_none(), "tampered x2 rejected");

    // A2 gate (see the serial twin above): an operand cast at `s_a_n1 + k`
    // with the Q/K/V weight scales absorbing `-k` is claim-identical, so it
    // ACCEPTED before `verify_rescale_chained_ext_at_scale`.
    if !scale_gate {
        return false;
    }
    let k = 3i32;
    let vp_shift = AttnFaithfulVerify {
        wq: CwV { c: &wq.c, s: wq.s - k, n_head_vars: wq.n_head_vars },
        wk: CwV { c: &wk.c, s: wk.s - k, n_head_vars: wk.n_head_vars },
        wv: CwV { c: &wv.c, s: wv.s - k, n_head_vars: wv.n_head_vars },
        s_a_n1: wit.s_a_n1 + k,
        ..vp
    };
    let mut vt3 = Transcript::new(b"attn-faithful-batched");
    verify_attn_faithful_batched_ext(&pcs, &vp_shift, &x2_claim, &mut vt3, &proof).is_none()
}

/// A2 SCALE-BINDING GATE for the RLC-BATCHED faithful attention half
/// (extracted from `run_batched`, same shapes, same assertion).
#[test]
fn attn_faithful_batched_rejects_the_compensating_scale_shift() {
    for (n_q_heads, n_kv_heads) in RUN_SHAPES {
        assert!(
            run_batched_with_scale_gate(n_q_heads, n_kv_heads, true),
            "batched: operand cast at a scale other than the public s_a_n1 must be rejected \
             (q={n_q_heads}, kv={n_kv_heads})"
        );
    }
}

#[test]
fn attn_faithful_batched_single_head_verifies_and_rejects() {
    run_batched(1, 1);
}

#[test]
fn attn_faithful_batched_gqa_shared_kv_verifies_and_rejects() {
    run_batched(2, 1);
}

#[test]
fn attn_faithful_batched_gqa_grouped_verifies_and_rejects() {
    run_batched(4, 2);
}

/// ALIGNMENT FIDELITY (#34c, CPU): the faithful softmax arithmetic — the
/// PROVEN path (unnormalized `exp_fixed_from_digits` + per-row division-requant,
/// no o8 fp8 renormalization) — must reproduce an independent f64 reference
/// softmax attention computed from the SAME fp8 Q/K/V/Wo operands. This is what
/// makes it sound to swap the deployed softmax for the proof's; the real
/// argmax==ref_argmax fidelity (box) follows from correct numerics + margin.
#[test]
fn attn_faithful_matches_f64_softmax() {
    let (n_s_vars, n_model_vars, n_dim_vars) = (2usize, 2usize, 2usize); // S=4, dm=4, dh=4
    let (s, dm, dh) = (1usize << n_s_vars, 1usize << n_model_vars, 1usize << n_dim_vars);
    let mut rng = test_rng();

    let x_bf16: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
    let (s_wq, wq_fp8, _) = rand_w(dm, dh, n_model_vars, n_dim_vars, &mut rng);
    let (s_wk, wk_fp8, _) = rand_w(dm, dh, n_model_vars, n_dim_vars, &mut rng);
    let (s_wv, wv_fp8, _) = rand_w(dm, dh, n_model_vars, n_dim_vars, &mut rng);
    let (s_wo, wo_fp8, _) = rand_w(dh, dm, n_dim_vars, n_model_vars, &mut rng);
    let heads = [HeadFp8 { wq: &wq_fp8, s_wq, wo: &wo_fp8, s_wo }];
    let kv = [KvFp8 { wk: &wk_fp8, s_wk, wv: &wv_fp8, s_wv }];
    let w_fp8 = AttnFp8Weights { heads: &heads, kv: &kv };
    let rope_cfg = RopeConfig::llama_bf16(n_s_vars, n_dim_vars, 0);
    let wit = forward(&x_bf16, &w_fp8, &rope_cfg, n_s_vars, n_model_vars, n_dim_vars, 1, 1);

    // f64 reference from the SAME fp8 operands the faithful path used.
    let q: Vec<f64> = wit.heads[0].q_fp8.iter().map(|q| q.dequantize()).collect();
    let k: Vec<f64> = wit.kv[0].k_fp8.iter().map(|q| q.dequantize()).collect();
    let v: Vec<f64> = wit.kv[0].v_fp8.iter().map(|q| q.dequantize()).collect();
    let wo: Vec<f64> = wo_fp8.iter().map(|q| q.dequantize()).collect(); // = Wo_true·2^s_wo
    let scale = 2f64.powi(-((n_dim_vars as i32) / 2)); // 1/√d as 2^-half
    let inv_wo = 2f64.powi(-s_wo);
    let mut attn_ref = vec![0.0f64; s * dm];
    for i in 0..s {
        // scores + causal mask, then softmax over j ≤ i.
        let mut sc = vec![f64::NEG_INFINITY; s];
        for j in 0..=i {
            let dot: f64 = (0..dh).map(|d| q[i * dh + d] * k[j * dh + d]).sum();
            sc[j] = dot * scale;
        }
        let mx = sc[..=i].iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = (0..s).map(|j| if j <= i { (sc[j] - mx).exp() } else { 0.0 }).collect();
        let denom: f64 = exps.iter().sum();
        // av[d] = Σ_j p·V; attn[c] = Σ_d av·Wo_true = (Σ_d av·wo)·2^-s_wo.
        let av: Vec<f64> = (0..dh).map(|d| (0..s).map(|j| exps[j] * v[j * dh + d]).sum::<f64>() / denom).collect();
        for c in 0..dm {
            attn_ref[i * dm + c] = (0..dh).map(|d| av[d] * wo[d * dm + c]).sum::<f64>() * inv_wo;
        }
    }

    // Faithful output, dequantized (integer·2^-attn_frac).
    let inv_af = 2f64.powi(-(wit.attn_frac as i32));
    let mut max_abs_err = 0.0f64;
    let mut ref_norm = 0.0f64;
    for i in 0..s * dm {
        let got = dyadic_int(wit.attn[i], wit.attn_frac) as f64 * inv_af;
        max_abs_err = max_abs_err.max((got - attn_ref[i]).abs());
        ref_norm = ref_norm.max(attn_ref[i].abs());
    }
    // The fp8 exp lookup + requant rounding introduce a small error; it must
    // track the f64 softmax closely (well within the argmax margin).
    assert!(
        max_abs_err <= 0.05 * ref_norm.max(1e-6),
        "faithful attn deviates from f64 softmax: max_abs_err={max_abs_err}, ref_norm={ref_norm}"
    );
}

/// The activation forward-closure: Q/K/V/P anchor claims (from a real faithful
/// forward) reduce to the `x` residual, opening Wq/Wk/Wv; the reduced x matches
/// the committed x MLE and opens; a tampered P claim is rejected. This is the
/// piece that lets the attention BLOCK BACKWARD leave Q/K/V/P uncommitted.
#[test]
fn attn_activation_close_verifies_and_rejects() {
    attn_activation_close_run(false);
}

/// A2 SCALE-BINDING GATE for the forward-closure half (extracted from
/// `attn_activation_close_verifies_and_rejects`, same fixture, same
/// assertion). `s_a_n1` appears in this verifier only in the `s_a_n1 + w.s`
/// unscales and — unbound — inside `proof.rescale`, so shifting it against the
/// Q/K/V weight scales is claim-identical arithmetic and used to ACCEPT.
#[test]
fn attn_activation_close_rejects_the_compensating_scale_shift() {
    assert!(
        attn_activation_close_run(true),
        "operand cast at a scale other than the public s_a_n1 must be rejected"
    );
}

/// The body of the two tests above. With `scale_gate` it runs the A2 tail and
/// RETURNS its verdict; otherwise it runs the honest/tamper tail and returns
/// `false`.
fn attn_activation_close_run(scale_gate: bool) -> bool {
    let (n_s_vars, n_model_vars, n_dim_vars) = (1usize, 2usize, 2usize); // S=2, dm=4, dh=4
    let (s, dm, dh) = (1usize << n_s_vars, 1usize << n_model_vars, 1usize << n_dim_vars);
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();

    let x_bf16: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
    let wq = fused_own(&pcs, 1, dm, dh, n_model_vars, n_dim_vars, &mut rng);
    let wo = fused_own(&pcs, 1, dh, dm, n_dim_vars, n_model_vars, &mut rng);
    let wk = fused_own(&pcs, 1, dm, dh, n_model_vars, n_dim_vars, &mut rng);
    let wv = fused_own(&pcs, 1, dm, dh, n_model_vars, n_dim_vars, &mut rng);
    let heads_fp8 = [HeadFp8 { wq: &wq.fp8[0], s_wq: wq.s, wo: &wo.fp8[0], s_wo: wo.s }];
    let kv_fp8 = [KvFp8 { wk: &wk.fp8[0], s_wk: wk.s, wv: &wv.fp8[0], s_wv: wv.s }];
    let w_fp8 = AttnFp8Weights { heads: &heads_fp8, kv: &kv_fp8 };
    let rope_cfg = RopeConfig::llama_bf16(n_s_vars, n_dim_vars, 0);
    let wit = forward(&x_bf16, &w_fp8, &rope_cfg, n_s_vars, n_model_vars, n_dim_vars, 1, 1);

    let weights = AttnWeights {
        wq: FusedW { heads: &wq.mats, prover: &wq.prover, c: &wq.c, s: wq.s, n_head_vars: wq.n_head_vars },
        wo: FusedW { heads: &wo.mats, prover: &wo.prover, c: &wo.c, s: wo.s, n_head_vars: wo.n_head_vars },
        wk: FusedW { heads: &wk.mats, prover: &wk.prover, c: &wk.c, s: wk.s, n_head_vars: wk.n_head_vars },
        wv: FusedW { heads: &wv.mats, prover: &wv.prover, c: &wv.c, s: wv.s, n_head_vars: wv.n_head_vars },
    };

    let x_mat = Matrix::new(wit.x_evals.clone(), n_s_vars, n_model_vars);
    let (xp, xc) = commit(&pcs, &x_mat);

    // Q/K/V/P anchor claims from the true forward activations (P materialized).
    let hw = &wit.heads[0];
    let kvw = &wit.kv[0];
    let (exp_int, sum_exp_int, sum_exp_field) = recompute_exp(&hw.scaled, n_s_vars, &wit.tables);
    let p_frac = ATTN_P_FRAC;
    let inv = pow2::<B>(-(p_frac as i32));
    let mut p = vec![B::from(0u64); s * s];
    for i in 0..s {
        let dd = sum_exp_int[i] as i128;
        for j in 0..s {
            let qv = crate::stark::requant_ext::round_div_i128(exp_int[i * s + j] << p_frac, dd);
            p[i * s + j] = if qv >= 0 { B::from(qv as u64) * inv } else { -B::from((-qv) as u64) * inv };
        }
    }
    let rand_pt = |n: usize, rng: &mut dyn ark_std::rand::RngCore| -> Vec<E> {
        (0..n).map(|_| crate::test_ext::ext_draw(|| B::rand(rng))).collect()
    };
    let (rp, rk, rv) = (rand_pt(n_s_vars + n_dim_vars, &mut rng), rand_pt(n_s_vars + n_dim_vars, &mut rng), rand_pt(n_s_vars + n_dim_vars, &mut rng));
    let rpp = rand_pt(2 * n_s_vars, &mut rng);
    let q_claim = EvalClaim { point: rp.clone(), value: eval_base_at_ext(&hw.q.evals, &rp) };
    let k_claim = EvalClaim { point: rk.clone(), value: eval_base_at_ext(&kvw.k.evals, &rk) };
    let v_claim = EvalClaim { point: rv.clone(), value: eval_base_at_ext(&kvw.v.evals, &rv) };
    let p_claim = EvalClaim { point: rpp.clone(), value: eval_base_at_ext(&p, &rpp) };

    let mut pt = Transcript::new(b"attn-act-close");
    let (x_claim, proof) =
        prove_attn_activation_close_ext(&pcs, &wit, &weights, &q_claim, &k_claim, &v_claim, &p_claim, &mut pt);
    assert_eq!(x_claim.value, eval_base_at_ext(&wit.x_evals, &x_claim.point), "x anchor matches committed x");

    let vp = AttnActivationCloseVerify {
        wq: CwV { c: &wq.c, s: wq.s, n_head_vars: wq.n_head_vars },
        wk: CwV { c: &wk.c, s: wk.s, n_head_vars: wk.n_head_vars },
        wv: CwV { c: &wv.c, s: wv.s, n_head_vars: wv.n_head_vars },
        s_a_n1: wit.s_a_n1, rms: wit.rms, n_s_vars, n_model_vars, n_dim_vars, frac_wide: wit.frac_wide,
        qk_proj_frac_q: hw.qk_proj_frac_q, qk_proj_frac_k: kvw.qk_proj_frac_k, v_proj_frac: kvw.v_proj_frac,
        rope_cfg: &rope_cfg, p_frac, sum_exp_int: &sum_exp_int, sum_exp_field: &sum_exp_field,
    };
    let mut vt = Transcript::new(b"attn-act-close");
    let out = verify_attn_activation_close_ext(&pcs, &vp, &q_claim, &k_claim, &v_claim, &p_claim, &mut vt, &proof)
        .expect("honest activation closure verifies");
    assert_eq!((out.point.clone(), out.value), (x_claim.point.clone(), x_claim.value));
    let mut ot = Transcript::new(b"x");
    let (val, op) = pcs.open_ext(&xp, &out.point, &mut ot);
    assert_eq!(val, out.value);
    let mut avt = Transcript::new(b"x");
    assert!(pcs.verify_ext(&xc, &out.point, out.value, &op, n_s_vars + n_model_vars, &mut avt), "x opens");

    // Tampered P claim → the reduced x no longer matches / verify fails.
    let bad_p = EvalClaim { point: rpp, value: p_claim.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"attn-act-close");
    let broke = match verify_attn_activation_close_ext(&pcs, &vp, &q_claim, &k_claim, &v_claim, &bad_p, &mut vt2, &proof) {
        None => true,
        Some(c) => c.value != eval_base_at_ext(&wit.x_evals, &c.point),
    };
    assert!(broke, "tampered P must break the activation closure");

    // A2 gate: `s_a_n1` appears here only in the `s_a_n1 + w.s` unscales and
    // (unbound) inside `proof.rescale`, so shifting it by `k` against the
    // Q/K/V weight scales is claim-identical and used to ACCEPT.
    if !scale_gate {
        return false;
    }
    let k = 3i32;
    let vp_shift = AttnActivationCloseVerify {
        wq: CwV { c: &wq.c, s: wq.s - k, n_head_vars: wq.n_head_vars },
        wk: CwV { c: &wk.c, s: wk.s - k, n_head_vars: wk.n_head_vars },
        wv: CwV { c: &wv.c, s: wv.s - k, n_head_vars: wv.n_head_vars },
        s_a_n1: wit.s_a_n1 + k,
        ..vp
    };
    let mut vt3 = Transcript::new(b"attn-act-close");
    verify_attn_activation_close_ext(&pcs, &vp_shift, &q_claim, &k_claim, &v_claim, &p_claim, &mut vt3, &proof)
        .is_none()
}

/// The GQA attention core backward (4q/2kv): driver grad_Q (per q-head) +
/// grad_K/grad_V (per kv-group) reduce to grad_out + Q_h/K_g/V_g/P_h, with the
/// shared K/V gradients handled by decomposition reveals and the shared grad_out
/// batched across heads' Wo backward. All anchors match true MLEs; tamper-reject.
#[test]
fn attn_core_backward_gqa_verifies_and_rejects() {
    use crate::transpose::transpose_evals;
    let (n_s_vars, n_model_vars, n_dim_vars) = (1usize, 2usize, 1usize); // S=2, dm=4, d=2
    let (n_q_heads, n_kv_heads) = (4usize, 2usize);
    let group = n_q_heads / n_kv_heads;
    let (s, dm, d) = (1usize << n_s_vars, 1usize << n_model_vars, 1usize << n_dim_vars);
    let half = (n_dim_vars as u32) / 2;
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();
    let sig = |rng: &mut dyn ark_std::rand::RngCore| -> B {
        let v = (i64::from(u16::rand(rng) % 8)) - 4;
        if v >= 0 { B::from(v as u64) } else { -B::from((-v) as u64) }
    };

    // Committed activations: Q_h/P_h per q-head, K_g/V_g per kv-group; grad_out shared.
    let q: Vec<Vec<B>> = (0..n_q_heads).map(|_| (0..s * d).map(|_| sig(&mut rng)).collect()).collect();
    let p: Vec<Vec<B>> = (0..n_q_heads).map(|_| (0..s * s).map(|_| sig(&mut rng)).collect()).collect();
    let k: Vec<Vec<B>> = (0..n_kv_heads).map(|_| (0..s * d).map(|_| sig(&mut rng)).collect()).collect();
    let v: Vec<Vec<B>> = (0..n_kv_heads).map(|_| (0..s * d).map(|_| sig(&mut rng)).collect()).collect();
    let grad_out: Vec<B> = (0..s * dm).map(|_| sig(&mut rng)).collect();
    let wo = fused_own(&pcs, n_q_heads, d, dm, n_dim_vars, n_model_vars, &mut rng);
    let s_wo = wo.s;
    let inv_wo = pow2::<B>(-s_wo);
    let inv_half = pow2::<B>(-(half as i32));

    // Backward pass (field-exact).
    let mut grad_av = vec![vec![B::from(0u64); s * d]; n_q_heads];
    let mut grad_p = vec![vec![B::from(0u64); s * s]; n_q_heads];
    let mut grad_v_contrib = vec![vec![B::from(0u64); s * d]; n_q_heads];
    let mut grad_scores = vec![vec![B::from(0u64); s * s]; n_q_heads];
    let mut grad_k_contrib = vec![vec![B::from(0u64); s * d]; n_q_heads];
    let mut grad_q = vec![vec![B::from(0u64); s * d]; n_q_heads];
    for h in 0..n_q_heads {
        let g = h / group;
        let wo_h = &wo.mats[h].evals; // d×dm
        for i in 0..s {
            for c in 0..d {
                grad_av[h][i * d + c] = (0..dm).map(|j| grad_out[i * dm + j] * wo_h[c * dm + j]).sum::<B>() * inv_wo;
            }
        }
        for i in 0..s {
            for kk in 0..s {
                grad_p[h][i * s + kk] = (0..d).map(|c| grad_av[h][i * d + c] * v[g][kk * d + c]).sum();
            }
        }
        for kk in 0..s {
            for c in 0..d {
                grad_v_contrib[h][kk * d + c] = (0..s).map(|i| p[h][i * s + kk] * grad_av[h][i * d + c]).sum();
            }
        }
        for i in 0..s {
            let dot: B = (0..s).map(|m| p[h][i * s + m] * grad_p[h][i * s + m]).sum();
            for kk in 0..s {
                grad_scores[h][i * s + kk] = (p[h][i * s + kk] * grad_p[h][i * s + kk] - p[h][i * s + kk] * dot) * inv_half;
            }
        }
        for kk in 0..s {
            for c in 0..d {
                grad_k_contrib[h][kk * d + c] = (0..s).map(|i| grad_scores[h][i * s + kk] * q[h][i * d + c]).sum();
            }
        }
        for i in 0..s {
            for c in 0..d {
                grad_q[h][i * d + c] = (0..s).map(|kk| grad_scores[h][i * s + kk] * k[g][kk * d + c]).sum();
            }
        }
    }
    let mut grad_k = vec![vec![B::from(0u64); s * d]; n_kv_heads];
    let mut grad_v = vec![vec![B::from(0u64); s * d]; n_kv_heads];
    for g in 0..n_kv_heads {
        for h in (0..n_q_heads).filter(|h| h / group == g) {
            for i in 0..s * d {
                grad_k[g][i] += grad_k_contrib[h][i];
                grad_v[g][i] += grad_v_contrib[h][i];
            }
        }
    }

    // Matrices + transposes.
    let q_m: Vec<Matrix<B>> = q.iter().map(|x| Matrix::new(x.clone(), n_s_vars, n_dim_vars)).collect();
    let p_m: Vec<Matrix<B>> = p.iter().map(|x| Matrix::new(x.clone(), n_s_vars, n_s_vars)).collect();
    let p_t: Vec<Matrix<B>> = p.iter().map(|x| Matrix::new(transpose_evals(x, n_s_vars, n_s_vars), n_s_vars, n_s_vars)).collect();
    let gs_m: Vec<Matrix<B>> = grad_scores.iter().map(|x| Matrix::new(x.clone(), n_s_vars, n_s_vars)).collect();
    let gs_t: Vec<Matrix<B>> = grad_scores.iter().map(|x| Matrix::new(transpose_evals(x, n_s_vars, n_s_vars), n_s_vars, n_s_vars)).collect();
    let gav_m: Vec<Matrix<B>> = grad_av.iter().map(|x| Matrix::new(x.clone(), n_s_vars, n_dim_vars)).collect();
    let k_m: Vec<Matrix<B>> = k.iter().map(|x| Matrix::new(x.clone(), n_s_vars, n_dim_vars)).collect();
    let vt_m: Vec<Matrix<B>> = v.iter().map(|x| Matrix::new(transpose_evals(x, n_s_vars, n_dim_vars), n_dim_vars, n_s_vars)).collect();
    let grad_out_m = Matrix::new(grad_out.clone(), n_s_vars, n_model_vars);

    let wit = AttnCoreBwdGqaWitness {
        n_s_vars, n_dim_vars, n_model_vars, n_q_heads, n_kv_heads, half, q: &q_m, p: &p_m, p_t: &p_t,
        grad_p: &grad_p, grad_scores: &gs_m, grad_scores_t: &gs_t, grad_av: &gav_m,
        grad_k_contribution: &grad_k_contrib, grad_v_contribution: &grad_v_contrib, k: &k_m, v_t: &vt_m,
        grad_out: &grad_out_m,
    };
    let wo_fused = FusedW { heads: &wo.mats, prover: &wo.prover, c: &wo.c, s: wo.s, n_head_vars: wo.n_head_vars };

    // Driver claims at random points.
    let rq = |n: usize, rng: &mut dyn ark_std::rand::RngCore| -> Vec<E> { (0..n).map(|_| crate::test_ext::ext_draw(|| B::rand(rng))).collect() };
    let gq_claims: Vec<EvalClaim<E>> = (0..n_q_heads).map(|h| { let pt = rq(n_s_vars + n_dim_vars, &mut rng); EvalClaim { value: eval_base_at_ext(&grad_q[h], &pt), point: pt } }).collect();
    let gk_claims: Vec<EvalClaim<E>> = (0..n_kv_heads).map(|g| { let pt = rq(n_s_vars + n_dim_vars, &mut rng); EvalClaim { value: eval_base_at_ext(&grad_k[g], &pt), point: pt } }).collect();
    let gv_claims: Vec<EvalClaim<E>> = (0..n_kv_heads).map(|g| { let pt = rq(n_s_vars + n_dim_vars, &mut rng); EvalClaim { value: eval_base_at_ext(&grad_v[g], &pt), point: pt } }).collect();

    let mut pt = Transcript::new(b"attn-core-gqa");
    let (claims, proof) = prove_attn_core_backward_gqa_ext(&pcs, &wit, &wo_fused, s_wo, &gq_claims, &gk_claims, &gv_claims, &mut pt);
    assert_eq!(claims.grad_out.value, eval_base_at_ext(&grad_out, &claims.grad_out.point), "grad_out");
    for h in 0..n_q_heads {
        assert_eq!(claims.q[h].value, eval_base_at_ext(&q[h], &claims.q[h].point), "Q head {h}");
        assert_eq!(claims.p[h].value, eval_base_at_ext(&p[h], &claims.p[h].point), "P head {h}");
    }
    for g in 0..n_kv_heads {
        assert_eq!(claims.k[g].value, eval_base_at_ext(&k[g], &claims.k[g].point), "K grp {g}");
        assert_eq!(claims.v[g].value, eval_base_at_ext(&v[g], &claims.v[g].point), "V grp {g}");
    }

    let mut vt = Transcript::new(b"attn-core-gqa");
    let out = verify_attn_core_backward_gqa_ext(
        &pcs, n_s_vars, n_dim_vars, n_model_vars, n_q_heads, n_kv_heads, half, &wo.c, wo.n_head_vars, s_wo,
        &gq_claims, &gk_claims, &gv_claims, &mut vt, &proof,
    )
    .expect("honest GQA core verifies");
    assert_eq!((out.grad_out.point.clone(), out.grad_out.value), (claims.grad_out.point.clone(), claims.grad_out.value));

    // Tampered grad_Q[0] → reduced anchors no longer match / fails.
    let mut bad = gq_claims.clone();
    bad[0] = EvalClaim { point: bad[0].point.clone(), value: bad[0].value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"attn-core-gqa");
    let broke = match verify_attn_core_backward_gqa_ext(
        &pcs, n_s_vars, n_dim_vars, n_model_vars, n_q_heads, n_kv_heads, half, &wo.c, wo.n_head_vars, s_wo, &bad,
        &gk_claims, &gv_claims, &mut vt2, &proof,
    ) {
        None => true,
        Some(c) => c.grad_out.value != eval_base_at_ext(&grad_out, &c.grad_out.point),
    };
    assert!(broke, "tampered grad_Q must break the GQA core");
}

/// The GQA multi-head projections backward: a grad_x claim reduces to
/// per-q-head grad_Q + per-kv-group grad_K/grad_V (matching their true MLEs) +
/// x, opening the fused Wq/Wk/Wv head slices, with RoPE on the Q/K legs. The
/// (n_q + 2·n_kv)-way residual split sums to grad_normed. Tampered grad_x
/// rejected. Exercises the head-sliced backward-input matmul in a 4q/2kv layout.
#[test]
fn attn_proj_backward_gqa_verifies_and_rejects() {
    let (n_s_vars, n_model_vars, n_dim_vars) = (1usize, 2usize, 2usize); // S=2, dm=4, dh=4
    let (n_q_heads, n_kv_heads) = (4usize, 2usize);
    let (s, dm, d) = (1usize << n_s_vars, 1usize << n_model_vars, 1usize << n_dim_vars);
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();

    let x_bf16: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
    let wq = fused_own(&pcs, n_q_heads, dm, d, n_model_vars, n_dim_vars, &mut rng);
    let wo = fused_own(&pcs, n_q_heads, d, dm, n_dim_vars, n_model_vars, &mut rng);
    let wk = fused_own(&pcs, n_kv_heads, dm, d, n_model_vars, n_dim_vars, &mut rng);
    let wv = fused_own(&pcs, n_kv_heads, dm, d, n_model_vars, n_dim_vars, &mut rng);
    let heads_fp8: Vec<HeadFp8> =
        (0..n_q_heads).map(|h| HeadFp8 { wq: &wq.fp8[h], s_wq: wq.s, wo: &wo.fp8[h], s_wo: wo.s }).collect();
    let kv_fp8: Vec<KvFp8> =
        (0..n_kv_heads).map(|g| KvFp8 { wk: &wk.fp8[g], s_wk: wk.s, wv: &wv.fp8[g], s_wv: wv.s }).collect();
    let w_fp8 = AttnFp8Weights { heads: &heads_fp8, kv: &kv_fp8 };
    let rope_cfg = RopeConfig::llama_bf16(n_s_vars, n_dim_vars, 0);
    let wit = forward(&x_bf16, &w_fp8, &rope_cfg, n_s_vars, n_model_vars, n_dim_vars, n_q_heads, n_kv_heads);

    let weights = AttnWeights {
        wq: FusedW { heads: &wq.mats, prover: &wq.prover, c: &wq.c, s: wq.s, n_head_vars: wq.n_head_vars },
        wo: FusedW { heads: &wo.mats, prover: &wo.prover, c: &wo.c, s: wo.s, n_head_vars: wo.n_head_vars },
        wk: FusedW { heads: &wk.mats, prover: &wk.prover, c: &wk.c, s: wk.s, n_head_vars: wk.n_head_vars },
        wv: FusedW { heads: &wv.mats, prover: &wv.prover, c: &wv.c, s: wv.s, n_head_vars: wv.n_head_vars },
    };

    let sig = |rng: &mut dyn ark_std::rand::RngCore| -> B {
        let v = (i64::from(u16::rand(rng) % 8)) - 4;
        if v >= 0 { B::from(v as u64) } else { -B::from((-v) as u64) }
    };
    let rope_bwd = |g: &[B]| -> Vec<B> {
        (0..s * d).map(|j| wit.rope_c[j] * g[j] + wit.rope_s[j ^ 1] * g[j ^ 1]).collect()
    };
    let leg = |grad: &[B], wf: &[B], s_w: i32| -> Vec<B> {
        let inv = pow2::<B>(-s_w);
        let mut out = vec![B::from(0u64); s * dm];
        for i in 0..s {
            for c in 0..dm {
                out[i * dm + c] = (0..d).map(|j| grad[i * d + j] * wf[c * d + j]).sum::<B>() * inv;
            }
        }
        out
    };

    // Arbitrary roped gradients per head/group; derive pre, legs, grad_normed.
    let grad_q_roped: Vec<Vec<B>> = (0..n_q_heads).map(|_| (0..s * d).map(|_| sig(&mut rng)).collect()).collect();
    let grad_k_roped: Vec<Vec<B>> = (0..n_kv_heads).map(|_| (0..s * d).map(|_| sig(&mut rng)).collect()).collect();
    let grad_v: Vec<Vec<B>> = (0..n_kv_heads).map(|_| (0..s * d).map(|_| sig(&mut rng)).collect()).collect();
    let grad_q_pre: Vec<Vec<B>> = grad_q_roped.iter().map(|g| rope_bwd(g)).collect();
    let grad_k_pre: Vec<Vec<B>> = grad_k_roped.iter().map(|g| rope_bwd(g)).collect();
    let grad_normed_q: Vec<Vec<B>> = (0..n_q_heads).map(|h| leg(&grad_q_pre[h], &wq.mats[h].evals, wq.s)).collect();
    let grad_normed_k: Vec<Vec<B>> = (0..n_kv_heads).map(|g| leg(&grad_k_pre[g], &wk.mats[g].evals, wk.s)).collect();
    let grad_normed_v: Vec<Vec<B>> = (0..n_kv_heads).map(|g| leg(&grad_v[g], &wv.mats[g].evals, wv.s)).collect();
    let mut grad_normed = vec![B::from(0u64); s * dm];
    for leg in grad_normed_q.iter().chain(&grad_normed_k).chain(&grad_normed_v) {
        for i in 0..s * dm { grad_normed[i] += leg[i]; }
    }
    // grad_x = d-RMSNorm VJP.
    let ms_frac = 2 * wit.rms.in_frac + n_model_vars as u32;
    let eps_field: B = crate::wide::fixed_point_to_field(false, 1, ms_frac);
    let inv_n = pow2::<B>(-(n_model_vars as i32));
    let mut grad_x = vec![B::from(0u64); s * dm];
    for r in 0..s {
        let row = &wit.x_evals[r * dm..(r + 1) * dm];
        let ss: B = row.iter().map(|&v| v * v).sum();
        let s_field = ss * inv_n + eps_field;
        let rr = &wit.x_real[r * dm..(r + 1) * dm];
        let s_real = rr.iter().map(|v| v * v).sum::<f64>() / dm as f64 + 1.0 / 2f64.powi(ms_frac as i32);
        let rmv = wit.rms.prove_rsqrt_at(s_field, s_real, ms_frac);
        let rf: B = crate::wide::fixed_point_to_field(false, rmv, wit.rms.r_frac);
        let dot: B = (0..dm).map(|c| grad_normed[r * dm + c] * wit.x_evals[r * dm + c]).sum();
        let cr = rf * rf * rf * inv_n * dot;
        for c in 0..dm { grad_x[r * dm + c] = rf * grad_normed[r * dm + c] - cr * wit.x_evals[r * dm + c]; }
    }

    let m = |v: &[Vec<B>]| -> Vec<Matrix<B>> { v.iter().map(|x| Matrix::new(x.clone(), n_s_vars, n_dim_vars)).collect() };
    let (gqp_m, gkp_m, gv_m, gqr_m, gkr_m) =
        (m(&grad_q_pre), m(&grad_k_pre), m(&grad_v), m(&grad_q_roped), m(&grad_k_roped));
    let gwit = AttnProjBwdGqaWitness {
        n_s_vars, n_model_vars, n_dim_vars, n_q_heads, n_kv_heads, rms: wit.rms, x: &wit.x_evals,
        x_real: &wit.x_real, grad_normed: &grad_normed, grad_normed_q: &grad_normed_q, grad_normed_k: &grad_normed_k,
        grad_normed_v: &grad_normed_v, grad_q_pre: &gqp_m, grad_k_pre: &gkp_m, grad_v: &gv_m, grad_q_roped: &gqr_m,
        grad_k_roped: &gkr_m, rope_c: &wit.rope_c, rope_s: &wit.rope_s,
    };

    let point: Vec<E> = (0..n_s_vars + n_model_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let grad_x_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&grad_x, &point) };

    let mut pt = Transcript::new(b"attn-proj-gqa");
    let (claims, proof) = prove_attn_proj_backward_gqa_ext(&pcs, &gwit, &weights, &grad_x_claim, &mut pt);
    for h in 0..n_q_heads {
        assert_eq!(claims.grad_q[h].value, eval_base_at_ext(&grad_q_roped[h], &claims.grad_q[h].point), "grad_Q head {h}");
    }
    for g in 0..n_kv_heads {
        assert_eq!(claims.grad_k[g].value, eval_base_at_ext(&grad_k_roped[g], &claims.grad_k[g].point), "grad_K grp {g}");
        assert_eq!(claims.grad_v[g].value, eval_base_at_ext(&grad_v[g], &claims.grad_v[g].point), "grad_V grp {g}");
    }
    assert_eq!(claims.x.value, eval_base_at_ext(&wit.x_evals, &claims.x.point), "x");

    let vp = AttnActivationCloseVerify {
        wq: CwV { c: &wq.c, s: wq.s, n_head_vars: wq.n_head_vars },
        wk: CwV { c: &wk.c, s: wk.s, n_head_vars: wk.n_head_vars },
        wv: CwV { c: &wv.c, s: wv.s, n_head_vars: wv.n_head_vars },
        s_a_n1: wit.s_a_n1, rms: wit.rms, n_s_vars, n_model_vars, n_dim_vars, frac_wide: wit.frac_wide,
        qk_proj_frac_q: 0, qk_proj_frac_k: 0, v_proj_frac: 0, rope_cfg: &rope_cfg,
         p_frac: ATTN_P_FRAC,
        sum_exp_int: &[], sum_exp_field: &[],
    };
    let mut vt = Transcript::new(b"attn-proj-gqa");
    let out = verify_attn_proj_backward_gqa_ext(&pcs, &vp, n_q_heads, n_kv_heads, &grad_x_claim, &mut vt, &proof)
        .expect("honest GQA proj backward verifies");
    assert_eq!(out.grad_q[0].value, claims.grad_q[0].value);
    assert_eq!(out.grad_v[n_kv_heads - 1].value, claims.grad_v[n_kv_heads - 1].value);

    // Tampered grad_x → reduced anchors no longer match / verify fails.
    let bad = EvalClaim { point, value: grad_x_claim.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"attn-proj-gqa");
    let broke = match verify_attn_proj_backward_gqa_ext(&pcs, &vp, n_q_heads, n_kv_heads, &bad, &mut vt2, &proof) {
        None => true,
        Some(c) => c.grad_q[0].value != eval_base_at_ext(&grad_q_roped[0], &c.grad_q[0].point),
    };
    assert!(broke, "tampered grad_x must break the GQA proj backward");

    // RT8 TRUNCATED-PROOF ATTACK. `gn_q_at`/`gn_k_at`/`gn_v_at` are arity
    // checked at the top of this verifier; the five per-head/per-group PROOF
    // vectors it then INDEXES — mm_q, q_rope, mm_k, k_rope, mm_v — were not.
    // A prover that keeps the three checked vectors honest and empties any
    // one of the five index-PANICKED the verifier: denial of service against
    // the auditor, reachable in production through
    // `verify_attn_block_backward_gqa_ext`.
    for (name, mutate) in [
        ("mm_q", (|p: &mut AttnProjBwdGqaProofExt| p.mm_q.clear()) as fn(&mut AttnProjBwdGqaProofExt)),
        ("q_rope", |p: &mut AttnProjBwdGqaProofExt| p.q_rope.clear()),
        ("mm_k", |p: &mut AttnProjBwdGqaProofExt| p.mm_k.clear()),
        ("k_rope", |p: &mut AttnProjBwdGqaProofExt| p.k_rope.clear()),
        ("mm_v", |p: &mut AttnProjBwdGqaProofExt| p.mm_v.clear()),
    ] {
        let mut pt = Transcript::new(b"attn-proj-gqa");
        let (_c, mut truncated) = prove_attn_proj_backward_gqa_ext(&pcs, &gwit, &weights, &grad_x_claim, &mut pt);
        mutate(&mut truncated);
        let mut vt = Transcript::new(b"attn-proj-gqa");
        assert!(
            verify_attn_proj_backward_gqa_ext(
                &pcs, &vp, n_q_heads, n_kv_heads, &grad_x_claim, &mut vt, &truncated
            )
            .is_none(),
            "a proof with an EMPTY `{name}` must be REFUSED, not indexed"
        );
    }
}

/// The FULL faithful attention block backward (single head/kv): a grad_x claim
/// reduces (fully commit-nothing) to grad_out + x, opening Wq/Wk/Wv/Wo, with
/// Q/K/V/P forward-closed. Drives the whole projections(+RoPE)→core→Wo gradient
/// chain + the activation forward-closure from one grad_x claim (backward pass
/// computed exactly in the field); grad_out + x match their committed MLEs and
/// open; a tampered grad_x is rejected. THE #17 milestone.
#[test]
fn attn_block_backward_faithful_verifies_and_rejects() {
    let (n_s_vars, n_model_vars, n_dim_vars) = (1usize, 2usize, 2usize); // S=2, dm=4, dh=4
    let (s, dm, dh) = (1usize << n_s_vars, 1usize << n_model_vars, 1usize << n_dim_vars);
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();

    let x_bf16: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
    let wq = fused_own(&pcs, 1, dm, dh, n_model_vars, n_dim_vars, &mut rng);
    let wo = fused_own(&pcs, 1, dh, dm, n_dim_vars, n_model_vars, &mut rng);
    let wk = fused_own(&pcs, 1, dm, dh, n_model_vars, n_dim_vars, &mut rng);
    let wv = fused_own(&pcs, 1, dm, dh, n_model_vars, n_dim_vars, &mut rng);
    let heads_fp8 = [HeadFp8 { wq: &wq.fp8[0], s_wq: wq.s, wo: &wo.fp8[0], s_wo: wo.s }];
    let kv_fp8 = [KvFp8 { wk: &wk.fp8[0], s_wk: wk.s, wv: &wv.fp8[0], s_wv: wv.s }];
    let w_fp8 = AttnFp8Weights { heads: &heads_fp8, kv: &kv_fp8 };
    let rope_cfg = RopeConfig::llama_bf16(n_s_vars, n_dim_vars, 0);
    let wit = forward(&x_bf16, &w_fp8, &rope_cfg, n_s_vars, n_model_vars, n_dim_vars, 1, 1);

    let weights = AttnWeights {
        wq: FusedW { heads: &wq.mats, prover: &wq.prover, c: &wq.c, s: wq.s, n_head_vars: wq.n_head_vars },
        wo: FusedW { heads: &wo.mats, prover: &wo.prover, c: &wo.c, s: wo.s, n_head_vars: wo.n_head_vars },
        wk: FusedW { heads: &wk.mats, prover: &wk.prover, c: &wk.c, s: wk.s, n_head_vars: wk.n_head_vars },
        wv: FusedW { heads: &wv.mats, prover: &wv.prover, c: &wv.c, s: wv.s, n_head_vars: wv.n_head_vars },
    };

    // Upstream block output-gradient grad_out (S×dm), small signed.
    let grad_out: Vec<B> = (0..s * dm)
        .map(|_| { let v = (i64::from(u16::rand(&mut rng) % 8)) - 4; if v >= 0 { B::from(v as u64) } else { -B::from((-v) as u64) } })
        .collect();
    let grad_out_mat = Matrix::new(grad_out.clone(), n_s_vars, n_model_vars);

    let bw = AttnBlockBwdFaithfulWitness::new(&wit, &weights, &grad_out);

    // commit anchors + grad_x claim from the computed backward.
    let x_mat = Matrix::new(wit.x_evals.clone(), n_s_vars, n_model_vars);
    let (xp, xc) = commit(&pcs, &x_mat);
    let (gop, goc) = commit(&pcs, &grad_out_mat);
    let point: Vec<E> = (0..n_s_vars + n_model_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let grad_x_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&bw.grad_x, &point) };

    let mut pt = Transcript::new(b"attn-block-bwd-faithful");
    let (grad_out_claim, x_claim, proof) =
        prove_attn_block_backward_faithful_ext(&pcs, &wit, &bw, &weights, &grad_out_mat, &grad_x_claim, &mut pt);
    assert_eq!(grad_out_claim.value, eval_base_at_ext(&grad_out, &grad_out_claim.point), "grad_out anchor");
    assert_eq!(x_claim.value, eval_base_at_ext(&wit.x_evals, &x_claim.point), "x anchor");

    let vp = AttnActivationCloseVerify {
        wq: CwV { c: &wq.c, s: wq.s, n_head_vars: wq.n_head_vars },
        wk: CwV { c: &wk.c, s: wk.s, n_head_vars: wk.n_head_vars },
        wv: CwV { c: &wv.c, s: wv.s, n_head_vars: wv.n_head_vars },
        s_a_n1: wit.s_a_n1, rms: wit.rms, n_s_vars, n_model_vars, n_dim_vars, frac_wide: wit.frac_wide,
        qk_proj_frac_q: wit.heads[0].qk_proj_frac_q, qk_proj_frac_k: wit.kv[0].qk_proj_frac_k,
        v_proj_frac: wit.kv[0].v_proj_frac, rope_cfg: &rope_cfg,
         p_frac: ATTN_P_FRAC,
        sum_exp_int: &bw.sum_exp_int, sum_exp_field: &bw.sum_exp_field,
    };
    let mut vt = Transcript::new(b"attn-block-bwd-faithful");
    let (out_go, out_x) =
        verify_attn_block_backward_faithful_ext(&pcs, &vp, &wo.c, wo.s, &grad_x_claim, &mut vt, &proof)
            .expect("honest faithful block backward verifies");
    assert_eq!((out_go.point.clone(), out_go.value), (grad_out_claim.point.clone(), grad_out_claim.value));
    assert_eq!((out_x.point.clone(), out_x.value), (x_claim.point.clone(), x_claim.value));

    // grad_out + x anchors open.
    for (prover, comm, claim) in [(&xp, &xc, &out_x), (&gop, &goc, &out_go)] {
        let mut ot = Transcript::new(b"anchor");
        let (val, op) = pcs.open_ext(prover, &claim.point, &mut ot);
        assert_eq!(val, claim.value);
        let mut avt = Transcript::new(b"anchor");
        assert!(pcs.verify_ext(comm, &claim.point, claim.value, &op, n_s_vars + n_model_vars, &mut avt), "opens");
    }

    // Tampered grad_x → reduced anchors no longer match / verify fails.
    let bad = EvalClaim { point, value: grad_x_claim.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"attn-block-bwd-faithful");
    let broke = match verify_attn_block_backward_faithful_ext(&pcs, &vp, &wo.c, wo.s, &bad, &mut vt2, &proof) {
        None => true,
        Some((go, x)) => {
            go.value != eval_base_at_ext(&grad_out, &go.point) || x.value != eval_base_at_ext(&wit.x_evals, &x.point)
        }
    };
    assert!(broke, "tampered grad_x must break the faithful block backward");
}

/// The FULL GQA attention block backward (4q/2kv): a grad_x claim reduces
/// (fully commit-nothing) to grad_out + x, opening the fused Wq/Wk/Wv/Wo, with
/// Q/K/V/P forward-closed. Drives proj(+RoPE, multi-head)→core(decomposition)→
/// activation-closure from one grad_x claim; grad_out + x match committed MLEs +
/// open; tampered grad_x rejected. THE completed #17 milestone (GQA).
#[test]
fn attn_block_backward_gqa_verifies_and_rejects() {
    attn_block_backward_gqa_run(false);
}

/// A2 SCALE-BINDING GATE for the GQA block backward's forward-closure half
/// (extracted from `attn_block_backward_gqa_verifies_and_rejects`, same
/// fixture, same assertion). `act_vp.s_a_n1` is spent only in the
/// `s_a_n1 + w.s` unscales and — unbound — inside `proof.act.rescale`, so
/// shifting it against `act_vp`'s Q/K/V weight scales ALONE leaves the
/// closure's arithmetic identical; only
/// `cast::verify_rescale_chained_ext_at_scale` rejects it.
#[test]
fn attn_block_backward_gqa_rejects_the_compensating_scale_shift() {
    assert!(
        attn_block_backward_gqa_run(true),
        "GQA activation-closure cast at a scale other than the public s_a_n1 must be rejected"
    );
}

/// The body of the two tests above. With `scale_gate` it runs the A2 tail and
/// RETURNS its verdict; otherwise it runs the honest/tamper tail and returns
/// `false`.
fn attn_block_backward_gqa_run(scale_gate: bool) -> bool {
    let (n_s_vars, n_model_vars, n_dim_vars) = (1usize, 2usize, 2usize); // S=2, dm=4, dh=4
    let (n_q_heads, n_kv_heads) = (4usize, 2usize);
    let (s, dm, dh) = (1usize << n_s_vars, 1usize << n_model_vars, 1usize << n_dim_vars);
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();

    let x_bf16: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
    let wq = fused_own(&pcs, n_q_heads, dm, dh, n_model_vars, n_dim_vars, &mut rng);
    let wo = fused_own(&pcs, n_q_heads, dh, dm, n_dim_vars, n_model_vars, &mut rng);
    let wk = fused_own(&pcs, n_kv_heads, dm, dh, n_model_vars, n_dim_vars, &mut rng);
    let wv = fused_own(&pcs, n_kv_heads, dm, dh, n_model_vars, n_dim_vars, &mut rng);
    let heads_fp8: Vec<HeadFp8> =
        (0..n_q_heads).map(|h| HeadFp8 { wq: &wq.fp8[h], s_wq: wq.s, wo: &wo.fp8[h], s_wo: wo.s }).collect();
    let kv_fp8: Vec<KvFp8> =
        (0..n_kv_heads).map(|g| KvFp8 { wk: &wk.fp8[g], s_wk: wk.s, wv: &wv.fp8[g], s_wv: wv.s }).collect();
    let w_fp8 = AttnFp8Weights { heads: &heads_fp8, kv: &kv_fp8 };
    let rope_cfg = RopeConfig::llama_bf16(n_s_vars, n_dim_vars, 0);
    let wit = forward(&x_bf16, &w_fp8, &rope_cfg, n_s_vars, n_model_vars, n_dim_vars, n_q_heads, n_kv_heads);

    let weights = AttnWeights {
        wq: FusedW { heads: &wq.mats, prover: &wq.prover, c: &wq.c, s: wq.s, n_head_vars: wq.n_head_vars },
        wo: FusedW { heads: &wo.mats, prover: &wo.prover, c: &wo.c, s: wo.s, n_head_vars: wo.n_head_vars },
        wk: FusedW { heads: &wk.mats, prover: &wk.prover, c: &wk.c, s: wk.s, n_head_vars: wk.n_head_vars },
        wv: FusedW { heads: &wv.mats, prover: &wv.prover, c: &wv.c, s: wv.s, n_head_vars: wv.n_head_vars },
    };

    let grad_out: Vec<B> = (0..s * dm)
        .map(|_| { let v = (i64::from(u16::rand(&mut rng) % 8)) - 4; if v >= 0 { B::from(v as u64) } else { -B::from((-v) as u64) } })
        .collect();
    let grad_out_mat = Matrix::new(grad_out.clone(), n_s_vars, n_model_vars);
    let bw = AttnBlockBwdGqaWitness::new(&wit, &weights, &grad_out);

    let x_mat = Matrix::new(wit.x_evals.clone(), n_s_vars, n_model_vars);
    let (xp, xc) = commit(&pcs, &x_mat);
    let (gop, goc) = commit(&pcs, &grad_out_mat);
    let point: Vec<E> = (0..n_s_vars + n_model_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let grad_x_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&bw.grad_x, &point) };

    let mut pt = Transcript::new(b"attn-block-bwd-gqa");
    let (grad_out_claim, x_claim, proof) =
        prove_attn_block_backward_gqa_ext(&pcs, &wit, &bw, &weights, &grad_x_claim, &mut pt);
    assert_eq!(grad_out_claim.value, eval_base_at_ext(&grad_out, &grad_out_claim.point), "grad_out");
    assert_eq!(x_claim.value, eval_base_at_ext(&wit.x_evals, &x_claim.point), "x");

    let dummy_se: Vec<u128> = vec![];
    let dummy_sef: Vec<B> = vec![];
    let proj_vp = AttnActivationCloseVerify {
        wq: CwV { c: &wq.c, s: wq.s, n_head_vars: wq.n_head_vars },
        wk: CwV { c: &wk.c, s: wk.s, n_head_vars: wk.n_head_vars },
        wv: CwV { c: &wv.c, s: wv.s, n_head_vars: wv.n_head_vars },
        s_a_n1: wit.s_a_n1, rms: wit.rms, n_s_vars, n_model_vars, n_dim_vars, frac_wide: wit.frac_wide,
        qk_proj_frac_q: 0, qk_proj_frac_k: 0, v_proj_frac: 0, rope_cfg: &rope_cfg,
         p_frac: ATTN_P_FRAC,
        sum_exp_int: &dummy_se, sum_exp_field: &dummy_sef,
    };
    let qfq: Vec<u32> = (0..n_q_heads).map(|h| wit.heads[h].qk_proj_frac_q).collect();
    let qfk: Vec<u32> = (0..n_kv_heads).map(|g| wit.kv[g].qk_proj_frac_k).collect();
    let vf: Vec<u32> = (0..n_kv_heads).map(|g| wit.kv[g].v_proj_frac).collect();
    let act_vp = AttnActivationCloseGqaVerify {
        wq: CwV { c: &wq.c, s: wq.s, n_head_vars: wq.n_head_vars },
        wk: CwV { c: &wk.c, s: wk.s, n_head_vars: wk.n_head_vars },
        wv: CwV { c: &wv.c, s: wv.s, n_head_vars: wv.n_head_vars },
        s_a_n1: wit.s_a_n1, rms: wit.rms, n_s_vars, n_model_vars, n_dim_vars, n_q_heads, n_kv_heads,
        frac_wide: wit.frac_wide, qk_proj_frac_q: &qfq, qk_proj_frac_k: &qfk, v_proj_frac: &vf,
        rope_cfg: &rope_cfg, p_frac: ATTN_P_FRAC, sum_exp_int: &bw.sum_exp_int,
        sum_exp_field: &bw.sum_exp_field,
    };
    let mut vt = Transcript::new(b"attn-block-bwd-gqa");
    let (out_go, out_x) = verify_attn_block_backward_gqa_ext(
        &pcs, &proj_vp, &act_vp, n_q_heads, n_kv_heads, &wo.c, wo.n_head_vars, wo.s, wit.half, &grad_x_claim,
        &mut vt, &proof,
    )
    .expect("honest GQA block backward verifies");
    assert_eq!((out_go.point.clone(), out_go.value), (grad_out_claim.point.clone(), grad_out_claim.value));
    assert_eq!((out_x.point.clone(), out_x.value), (x_claim.point.clone(), x_claim.value));

    for (prover, comm, claim) in [(&xp, &xc, &out_x), (&gop, &goc, &out_go)] {
        let mut ot = Transcript::new(b"anchor");
        let (val, op) = pcs.open_ext(prover, &claim.point, &mut ot);
        assert_eq!(val, claim.value);
        let mut avt = Transcript::new(b"anchor");
        assert!(pcs.verify_ext(comm, &claim.point, claim.value, &op, n_s_vars + n_model_vars, &mut avt), "opens");
    }

    let bad = EvalClaim { point, value: grad_x_claim.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"attn-block-bwd-gqa");
    let broke = match verify_attn_block_backward_gqa_ext(
        &pcs, &proj_vp, &act_vp, n_q_heads, n_kv_heads, &wo.c, wo.n_head_vars, wo.s, wit.half, &bad, &mut vt2, &proof,
    ) {
        None => true,
        Some((go, x)) => go.value != eval_base_at_ext(&grad_out, &go.point) || x.value != eval_base_at_ext(&wit.x_evals, &x.point),
    };
    assert!(broke, "tampered grad_x must break the GQA block backward");

    // A2 gate on the FORWARD-closure half (`verify_attn_activation_close_gqa_ext`):
    // its `s_a_n1` is spent only in the `s_a_n1 + w.s` unscales and, unbound,
    // inside `proof.act.rescale`. Shift it by `k` against the Q/K/V weight
    // scales of `act_vp` ALONE (the backward `proj_vp` is untouched) and the
    // closure's arithmetic is identical — it used to ACCEPT.
    if !scale_gate {
        return false;
    }
    let k = 3i32;
    let act_vp_shift = AttnActivationCloseGqaVerify {
        wq: CwV { c: &wq.c, s: wq.s - k, n_head_vars: wq.n_head_vars },
        wk: CwV { c: &wk.c, s: wk.s - k, n_head_vars: wk.n_head_vars },
        wv: CwV { c: &wv.c, s: wv.s - k, n_head_vars: wv.n_head_vars },
        s_a_n1: wit.s_a_n1 + k,
        ..act_vp
    };
    let mut vt3 = Transcript::new(b"attn-block-bwd-gqa");
    verify_attn_block_backward_gqa_ext(
        &pcs, &proj_vp, &act_vp_shift, n_q_heads, n_kv_heads, &wo.c, wo.n_head_vars, wo.s, wit.half,
        &grad_x_claim, &mut vt3, &proof,
    )
    .is_none()
}

/// SOUNDNESS (Σexp binding): a SHADOW attention that normalizes by a wrong
/// denominator D' = 2·Σexp is fully self-consistent through requant + Wo + av
/// (N stays = av·Wo regardless of D'), but must be REJECTED because the verifier
/// recomputes Σexp from the wide-exp reveal and binds D to it.
#[test]
fn attn_faithful_binds_softmax_denominator() {
    let (n_s_vars, n_model_vars, n_dim_vars) = (1usize, 2usize, 2usize);
    let (s, dm, dh) = (1usize << n_s_vars, 1usize << n_model_vars, 1usize << n_dim_vars);
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();

    let x_bf16: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
    let wq = fused_own(&pcs, 1, dm, dh, n_model_vars, n_dim_vars, &mut rng);
    let wo = fused_own(&pcs, 1, dh, dm, n_dim_vars, n_model_vars, &mut rng);
    let wk = fused_own(&pcs, 1, dm, dh, n_model_vars, n_dim_vars, &mut rng);
    let wv = fused_own(&pcs, 1, dm, dh, n_model_vars, n_dim_vars, &mut rng);
    let heads_fp8 = [HeadFp8 { wq: &wq.fp8[0], s_wq: wq.s, wo: &wo.fp8[0], s_wo: wo.s }];
    let kv_fp8 = [KvFp8 { wk: &wk.fp8[0], s_wk: wk.s, wv: &wv.fp8[0], s_wv: wv.s }];
    let w_fp8 = AttnFp8Weights { heads: &heads_fp8, kv: &kv_fp8 };
    let rope_cfg = RopeConfig::llama_bf16(n_s_vars, n_dim_vars, 0);
    let mut wit = forward(&x_bf16, &w_fp8, &rope_cfg, n_s_vars, n_model_vars, n_dim_vars, 1, 1);

    // Forge a shadow: double the softmax denominator and recompute attn/x2
    // consistently (so requant/Wo/av all still discharge).
    let af = wit.attn_frac;
    let inv2 = pow2::<B>(-(af as i32));
    let up = af - wit.heads[0].num_frac;
    for d in wit.heads[0].sum_exp_int.iter_mut() {
        *d *= 2;
    }
    wit.heads[0].sum_exp_field = wit.heads[0].sum_exp_int.iter().map(|&d| B::from(d as u64)).collect();
    let mut attn_fixed = vec![B::from(0u64); s * dm];
    for i in 0..s {
        let d = wit.heads[0].sum_exp_int[i] as i128;
        for c in 0..dm {
            let qv = crate::stark::requant_ext::round_div_i128(wit.heads[0].u_int[i * dm + c] << up, d);
            attn_fixed[i * dm + c] = if qv >= 0 { B::from(qv as u64) * inv2 } else { -B::from((-qv) as u64) * inv2 };
        }
    }
    wit.heads[0].attn_fixed = attn_fixed.clone();
    wit.attn = attn_fixed;
    wit.x2_wide = (0..s * dm).map(|i| wit.x_evals[i] + wit.attn[i]).collect();
    wit.x2_out = cast::cast_values(&wit.x2_wide, wit.x2_frac);

    let weights = AttnWeights {
        wq: FusedW { heads: &wq.mats, prover: &wq.prover, c: &wq.c, s: wq.s, n_head_vars: 0 },
        wo: FusedW { heads: &wo.mats, prover: &wo.prover, c: &wo.c, s: wo.s, n_head_vars: 0 },
        wk: FusedW { heads: &wk.mats, prover: &wk.prover, c: &wk.c, s: wk.s, n_head_vars: 0 },
        wv: FusedW { heads: &wv.mats, prover: &wv.prover, c: &wv.c, s: wv.s, n_head_vars: 0 },
    };
    let point: Vec<E> = (0..n_s_vars + n_model_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let x2_evals: Vec<B> = wit.x2_out.iter().map(|q| q.to_field::<B>()).collect();
    let x2_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&x2_evals, &point) };
    let mut pt = Transcript::new(b"attn-faithful");
    let (_x, proof) = prove_attn_faithful_ext(&pcs, &wit, &weights, &x2_claim, &mut pt);

    let sum_exp_int: Vec<Vec<u128>> = wit.heads.iter().map(|h| h.sum_exp_int.clone()).collect();
    let sum_exp_field: Vec<Vec<B>> = wit.heads.iter().map(|h| h.sum_exp_field.clone()).collect();
    let vp = AttnFaithfulVerify {
        wq: CwV { c: &wq.c, s: wq.s, n_head_vars: 0 }, wo: CwV { c: &wo.c, s: wo.s, n_head_vars: 0 },
        wk: CwV { c: &wk.c, s: wk.s, n_head_vars: 0 }, wv: CwV { c: &wv.c, s: wv.s, n_head_vars: 0 },
        s_a_n1: wit.s_a_n1, rms: wit.rms, n_s_vars, n_model_vars, n_dim_vars, n_q_heads: 1, n_kv_heads: 1,
        x2_frac: wit.x2_frac, frac_wide: wit.frac_wide, qk_proj_frac_q: &[wit.heads[0].qk_proj_frac_q],
        qk_proj_frac_k: &[wit.kv[0].qk_proj_frac_k], v_proj_frac: &[wit.kv[0].v_proj_frac],
        rope_cfg: &rope_cfg, sum_exp_int: &sum_exp_int, sum_exp_field: &sum_exp_field,
        attn_frac: wit.attn_frac,
    };
    let mut vt = Transcript::new(b"attn-faithful");
    assert!(
        verify_attn_faithful_ext(&pcs, &vp, &x2_claim, &mut vt, &proof).is_none(),
        "shadow softmax denominator (D=2Σexp) must be rejected by the Σexp binding"
    );
}

/// FAITHFUL master-weight attention-block SGD step (task 3, single head/kv):
/// full fp8-operand + RoPE + √d + s_wo fidelity, weight-only quant with fp32
/// masters. Builds a real faithful forward + backward, drives from the four
/// W_m' claims + committed grad_out, and reduces to x + grad_out + P + the four
/// masters (fully commit-nothing weight side). Every anchor opens; a tampered
/// Wo' claim is rejected.
fn run_faithful_master_sgd(n_s_vars: usize) {
    run_faithful_master_sgd_with_scale_gate(n_s_vars, false);
}

/// [`run_faithful_master_sgd`], plus (when `scale_gate`) the A2 scale-binding
/// gate as the tail, whose verdict is RETURNED.
fn run_faithful_master_sgd_with_scale_gate(n_s_vars: usize, scale_gate: bool) -> bool {
    use crate::transpose::transpose_evals;
    use crate::wide::{fixed_point_to_field, pow2};
    let (nm, nd) = (2usize, 2usize); // dm=4, dh=4
    let (s, dm, dh) = (1usize << n_s_vars, 1usize << nm, 1usize << nd);
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();
    let lr = pow2::<B>(-12);
    let mf = 20u32;

    // Master weights (fine dyadics) + fp8 = fp8(master), with per-tensor scale.
    let mk_w = |rows: usize, cols: usize, rng: &mut dyn ark_std::rand::RngCore| -> (i32, Vec<B>, Vec<Fp8>) {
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
    let (s_wq, master_q, wq_fp8) = mk_w(dm, dh, &mut rng);
    let (s_wk, master_k, wk_fp8) = mk_w(dm, dh, &mut rng);
    let (s_wv, master_v, wv_fp8) = mk_w(dm, dh, &mut rng);
    let (s_wo, master_o, wo_fp8) = mk_w(dh, dm, &mut rng);

    let x_bf16: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
    let heads_fp8 = [HeadFp8 { wq: &wq_fp8, s_wq, wo: &wo_fp8, s_wo }];
    let kv_fp8 = [KvFp8 { wk: &wk_fp8, s_wk, wv: &wv_fp8, s_wv }];
    let w_fp8 = AttnFp8Weights { heads: &heads_fp8, kv: &kv_fp8 };
    let rope_cfg = RopeConfig::llama_bf16(n_s_vars, nd, 0);
    let wit = forward(&x_bf16, &w_fp8, &rope_cfg, n_s_vars, nm, nd, 1, 1);

    // Committed fp8 matrices (for bw::new; the SGD keeps the fp8 weights virtual).
    let ff = |v: &[Fp8]| -> Vec<B> { v.iter().map(|q| q.to_field::<B>()).collect() };
    let mk_fused = |fp8: &[Fp8], n_r: usize, n_c: usize, pcs: &LigeroPcs| {
        let mat = Matrix::new(ff(fp8), n_r, n_c);
        let (prover, c) = commit(pcs, &mat);
        (vec![mat], prover, c)
    };
    let (wqm, wqp, wqc) = mk_fused(&wq_fp8, nm, nd, &pcs);
    let (wom, wop, woc) = mk_fused(&wo_fp8, nd, nm, &pcs);
    let (wkm, wkp, wkc) = mk_fused(&wk_fp8, nm, nd, &pcs);
    let (wvm, wvp, wvc) = mk_fused(&wv_fp8, nm, nd, &pcs);
    let _ = (&wqc, &wkc, &wvc, &woc);
    let weights = AttnWeights {
        wq: FusedW { heads: &wqm, prover: &wqp, c: &wqc, s: s_wq, n_head_vars: 0 },
        wo: FusedW { heads: &wom, prover: &wop, c: &woc, s: s_wo, n_head_vars: 0 },
        wk: FusedW { heads: &wkm, prover: &wkp, c: &wkc, s: s_wk, n_head_vars: 0 },
        wv: FusedW { heads: &wvm, prover: &wvp, c: &wvc, s: s_wv, n_head_vars: 0 },
    };

    let grad_out: Vec<B> = (0..s * dm)
        .map(|_| { let v = i64::from(u16::rand(&mut rng) % 8) - 4; if v >= 0 { B::from(v as u64) } else { -B::from((-v) as u64) } })
        .collect();
    let grad_out_mat = Matrix::new(grad_out.clone(), n_s_vars, nm);
    let bw = AttnBlockBwdFaithfulWitness::new(&wit, &weights, &grad_out);

    // n1_op (fp8 operand) field matrix + av_norm = P·V (materialized).
    let n1_op: Vec<B> = wit.n1_op_fp8.iter().map(|q| q.to_field::<B>()).collect();
    let n1_op_t = Matrix::new(transpose_evals(&n1_op, n_s_vars, nm), nm, n_s_vars);
    let v_evals = &wit.kv[0].v.evals;
    let mut av_norm = vec![B::from(0u64); s * dh];
    for i in 0..s { for c in 0..dh { av_norm[i * dh + c] = (0..s).map(|j| bw.p[i * s + j] * v_evals[j * dh + c]).sum(); } }
    let av_norm_mat = Matrix::new(av_norm.clone(), n_s_vars, nd);
    let av_norm_t = Matrix::new(transpose_evals(&av_norm, n_s_vars, nd), nd, n_s_vars);

    // Weight gradients (whatever the matmuls produce; W' = master − lr·grad_W).
    let wgrad = |a_t: &[B], a_rows: usize, grad: &[B], g_cols: usize| -> Vec<B> {
        // a_t is (a_rows × S), grad is (S × g_cols) → out (a_rows × g_cols).
        let mut o = vec![B::from(0u64); a_rows * g_cols];
        for r in 0..a_rows { for c in 0..g_cols { o[r * g_cols + c] = (0..s).map(|i| a_t[r * s + i] * grad[i * g_cols + c]).sum(); } }
        o
    };
    let grad_w_o = wgrad(&av_norm_t.evals, dh, &grad_out, dm); // d×dm
    // T12: the fixture must reproduce the SHIPPED convention — the three
    // `n1_op` legs pay the operand's own `2^-s_a_n1`
    // (`AttnFaithfulGqaBwd::new`); `grad_w_o` contracts the already-real
    // `av_norm` and takes none.

    let op_inv = pow2::<B>(-wit.s_a_n1);
    let grad_w_q = wgrad(&n1_op_t.evals, dm, &bw.grad_q_pre.evals, dh).into_iter().map(|e| e * op_inv).collect::<Vec<B>>(); // dm×d
    let grad_w_k = wgrad(&n1_op_t.evals, dm, &bw.grad_k_pre.evals, dh).into_iter().map(|e| e * op_inv).collect::<Vec<B>>();
    let grad_w_v = wgrad(&n1_op_t.evals, dm, &bw.grad_v.evals, dh).into_iter().map(|e| e * op_inv).collect::<Vec<B>>();

    let wo_t_mat = Matrix::new(transpose_evals(&ff(&wo_fp8), nd, nm), nm, nd); // Woᵀ (dm×d)
    let wq_fp8_mat = Matrix::new(ff(&wq_fp8), nm, nd);
    let wk_fp8_mat = Matrix::new(ff(&wk_fp8), nm, nd);
    let wv_fp8_mat = Matrix::new(ff(&wv_fp8), nm, nd);

    // Commit anchors: masters, grad_out, P, x.
    let (mqp, mqc) = commit(&pcs, &Matrix::new(master_q.clone(), nm, nd));
    let (mkp, mkc) = commit(&pcs, &Matrix::new(master_k.clone(), nm, nd));
    let (mvp, mvc) = commit(&pcs, &Matrix::new(master_v.clone(), nm, nd));
    let (mop, moc) = commit(&pcs, &Matrix::new(master_o.clone(), nd, nm));
    let (gop, goc) = commit(&pcs, &grad_out_mat);
    let (ppp, ppc) = commit(&pcs, &Matrix::new(bw.p.clone(), n_s_vars, n_s_vars));
    let (xp, xc) = commit(&pcs, &Matrix::new(wit.x_evals.clone(), n_s_vars, nm));

    // W' = master − lr·grad_W; claims at random points.
    let wprime = |w: &[B], gw: &[B]| -> Vec<B> { (0..w.len()).map(|i| w[i] - lr * gw[i]).collect() };
    let rp = |n: usize, rng: &mut dyn ark_std::rand::RngCore| -> Vec<E> { (0..n).map(|_| crate::test_ext::ext_draw(|| B::rand(rng))).collect() };
    let mk_claim = |we: Vec<B>, nv: usize, rng: &mut dyn ark_std::rand::RngCore| -> EvalClaim<E> {
        let pt = rp(nv, rng); EvalClaim { value: eval_base_at_ext(&we, &pt), point: pt }
    };
    let wq_prime = mk_claim(wprime(&master_q, &grad_w_q), nm + nd, &mut rng);
    let wk_prime = mk_claim(wprime(&master_k, &grad_w_k), nm + nd, &mut rng);
    let wv_prime = mk_claim(wprime(&master_v, &grad_w_v), nm + nd, &mut rng);
    let wo_prime = mk_claim(wprime(&master_o, &grad_w_o), nd + nm, &mut rng);

    let mw = AttnFaithfulMasterWeights {
        wq_fp8_mat: &wq_fp8_mat, wq_fp8: &wq_fp8, master_q: &master_q, s_wq, wk_fp8_mat: &wk_fp8_mat, wk_fp8: &wk_fp8,
        master_k: &master_k, s_wk, wv_fp8_mat: &wv_fp8_mat, wv_fp8: &wv_fp8, master_v: &master_v, s_wv, wo_fp8: &wo_fp8,
        master_o: &master_o, wo_t_mat: &wo_t_mat, s_wo, master_frac: mf,
    };
    let _ = &av_norm_mat;
    let mut pt = Transcript::new(b"attn-faithful-master-sgd");
    let (claims, proof) = prove_attn_faithful_master_sgd_step_ext(
        &wit, &bw, &mw, &grad_out_mat, &av_norm_mat, &av_norm_t, &n1_op_t, &grad_w_q, &grad_w_k, &grad_w_v, &grad_w_o,
        lr, &wq_prime, &wk_prime, &wv_prime, &wo_prime, &mut pt,
    );
    assert_eq!(claims.x.value, eval_base_at_ext(&wit.x_evals, &claims.x.point), "x");
    assert_eq!(claims.grad_out.value, eval_base_at_ext(&grad_out, &claims.grad_out.point), "grad_out");
    assert_eq!(claims.p.value, eval_base_at_ext(&bw.p, &claims.p.point), "P");
    assert_eq!(claims.master_q.value, eval_base_at_ext(&master_q, &claims.master_q.point), "master_q");
    assert_eq!(claims.master_o.value, eval_base_at_ext(&master_o, &claims.master_o.point), "master_o");

    let vp = AttnFaithfulMasterSgdVerify {
        rms: wit.rms, lr, master_frac: mf, s_a_n1: wit.s_a_n1, s_wq, s_wk, s_wv, s_wo, n_s_vars, n_model_vars: nm,
        n_dim_vars: nd, frac_wide: wit.frac_wide, qk_proj_frac_q: wit.heads[0].qk_proj_frac_q,
        qk_proj_frac_k: wit.kv[0].qk_proj_frac_k, v_proj_frac: wit.kv[0].v_proj_frac, 
        rope_cfg: &rope_cfg, sum_exp_int: &bw.sum_exp_int, sum_exp_field: &bw.sum_exp_field,
    };
    let mut vt = Transcript::new(b"attn-faithful-master-sgd");
    let out = verify_attn_faithful_master_sgd_step_ext(&vp, &wq_prime, &wk_prime, &wv_prime, &wo_prime, &mut vt, &proof)
        .expect("honest faithful master SGD verifies");
    assert_eq!(out.x.value, claims.x.value);
    assert_eq!(out.master_o.value, claims.master_o.value);

    for (name, prover, comm, claim, arity) in [
        ("x", &xp, &xc, &out.x, n_s_vars + nm),
        ("grad_out", &gop, &goc, &out.grad_out, n_s_vars + nm),
        ("p", &ppp, &ppc, &out.p, 2 * n_s_vars),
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

    let bad = EvalClaim { point: wo_prime.point.clone(), value: wo_prime.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"attn-faithful-master-sgd");
    let broke = match verify_attn_faithful_master_sgd_step_ext(&vp, &wq_prime, &wk_prime, &wv_prime, &bad, &mut vt2, &proof) {
        None => true,
        Some(c) => c.master_o.value != eval_base_at_ext(&master_o, &c.master_o.point) || c.x.value != eval_base_at_ext(&wit.x_evals, &c.x.point),
    };
    assert!(broke, "tampered master Wo' must break the faithful SGD step");

    // A2 gate: in this verifier `s_wq/s_wk/s_wv` occur ONLY in the
    // `s_a_n1 + s_w*` unscales, so `s_a_n1 + k` against `s_w* - k` leaves
    // every claim identical — and the operand cast's exponent came out of
    // the proof, so it used to ACCEPT.
    if !scale_gate {
        return false;
    }
    let k = 3i32;
    let vp_shift = AttnFaithfulMasterSgdVerify {
        s_a_n1: wit.s_a_n1 + k, s_wq: s_wq - k, s_wk: s_wk - k, s_wv: s_wv - k, ..vp
    };
    let mut vt3 = Transcript::new(b"attn-faithful-master-sgd");
    verify_attn_faithful_master_sgd_step_ext(&vp_shift, &wq_prime, &wk_prime, &wv_prime, &wo_prime, &mut vt3, &proof)
        .is_none()
}

/// A2 SCALE-BINDING GATE for the single-head faithful master SGD step
/// (extracted from `run_faithful_master_sgd`, same shapes, same assertion).
/// `s_wq/s_wk/s_wv` occur in this verifier ONLY inside the `s_a_n1 + s_w*`
/// unscales, so `+k` / `-k` leaves every claim identical.
#[test]
fn attn_faithful_master_sgd_rejects_the_compensating_scale_shift() {
    for n_s_vars in [1usize, 2usize] {
        assert!(
            run_faithful_master_sgd_with_scale_gate(n_s_vars, true),
            "operand cast at a scale other than the public s_a_n1 must be rejected \
             (n_s_vars={n_s_vars})"
        );
    }
}

#[test]
fn attn_faithful_master_sgd_verifies_and_rejects() {
    run_faithful_master_sgd(1);
}

#[test]
fn attn_faithful_master_sgd_multirow_verifies_and_rejects() {
    run_faithful_master_sgd(2);
}

/// FAITHFUL GQA master-weight attention SGD step (task #2): n_q q-heads over
/// n_kv kv-groups, full fp8-operand/RoPE/√d/s_wo fidelity, weight-only quant
/// with fp32 masters (per head/group). Builds a real faithful GQA forward +
/// backward, drives from the per-head/group W_m' claims + committed grad_out,
/// reduces to x + grad_out + per-head P + every master. Anchors open; a tampered
/// Wo'[0] is rejected. group=1 (MHA) + group=2 (GQA) both exercised.
fn run_faithful_gqa_master_sgd(n_s_vars: usize, n_q_heads: usize, n_kv_heads: usize) {
    run_faithful_gqa_master_sgd_with_scale_gate(n_s_vars, n_q_heads, n_kv_heads, false);
}

/// [`run_faithful_gqa_master_sgd`], plus (when `scale_gate`) the A2
/// scale-binding gate as the tail, whose verdict is RETURNED.
fn run_faithful_gqa_master_sgd_with_scale_gate(
    n_s_vars: usize,
    n_q_heads: usize,
    n_kv_heads: usize,
    scale_gate: bool,
) -> bool {
    use crate::transpose::transpose_evals;
    use crate::wide::{fixed_point_to_field, pow2};
    let (nm, nd) = (2usize, 2usize); // dm=4, dh=4
    let (s, dm, dh) = (1usize << n_s_vars, 1usize << nm, 1usize << nd);
    let (nq, nkv) = (n_q_heads, n_kv_heads);
    let group = nq / nkv;
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();
    let lr = pow2::<B>(-12);
    let mf = 20u32;

    // A uniform-scale fused weight type: per-head masters + fp8 (= fp8(master)).
    let mk = |n_heads: usize, rows: usize, cols: usize, n_r: usize, n_c: usize, rng: &mut dyn ark_std::rand::RngCore|
     -> (i32, Vec<Vec<B>>, Vec<Vec<Fp8>>, Vec<Matrix<B>>) {
        let reals: Vec<Vec<f64>> = (0..n_heads).map(|_| (0..rows * cols).map(|_| (f64::rand(rng) - 0.5) * 0.2).collect()).collect();
        let mx = reals.iter().flatten().fold(0.0f64, |a, v| a.max(v.abs()));
        let sc = if mx == 0.0 { 0 } else { (RESCALE_TARGET / mx).log2().floor() as i32 };
        let mut masters = Vec::new(); let mut fp8s = Vec::new(); let mut mats = Vec::new();
        for r in &reals {
            let mut master = Vec::with_capacity(rows * cols);
            let mut fp8 = Vec::with_capacity(rows * cols);
            for &val in r {
                let scaled = val * 2f64.powi(sc);
                let sign = scaled < 0.0;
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
    let (s_wq, master_q, wq_fp8, wq_mats) = mk(nq, dm, dh, nm, nd, &mut rng);
    let (s_wo, master_o, wo_fp8, wo_mats) = mk(nq, dh, dm, nd, nm, &mut rng);
    let (s_wk, master_k, wk_fp8, wk_mats) = mk(nkv, dm, dh, nm, nd, &mut rng);
    let (s_wv, master_v, wv_fp8, wv_mats) = mk(nkv, dm, dh, nm, nd, &mut rng);

    let x_bf16: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
    let heads_fp8: Vec<HeadFp8> = (0..nq).map(|h| HeadFp8 { wq: &wq_fp8[h], s_wq, wo: &wo_fp8[h], s_wo }).collect();
    let kv_fp8: Vec<KvFp8> = (0..nkv).map(|g| KvFp8 { wk: &wk_fp8[g], s_wk, wv: &wv_fp8[g], s_wv }).collect();
    let w_fp8 = AttnFp8Weights { heads: &heads_fp8, kv: &kv_fp8 };
    let rope_cfg = RopeConfig::llama_bf16(n_s_vars, nd, 0);
    let wit = forward(&x_bf16, &w_fp8, &rope_cfg, n_s_vars, nm, nd, nq, nkv);

    // Committed fused weights (for bw::new; the SGD keeps fp8 virtual).
    let fuse = |mats: &[Matrix<B>], sc: i32| {
        let ev: Vec<B> = mats.iter().flat_map(|m| m.evals.iter().copied()).collect();
        let nhv = (usize::BITS - 1 - mats.len().leading_zeros()) as usize;
        let (p, c) = MultilinearPcs::<B>::commit(&pcs, &ev, nhv + mats[0].n_row_vars + mats[0].n_col_vars);
        (p, c, nhv, sc)
    };
    let (wqp, wqc, wq_nhv, _) = fuse(&wq_mats, s_wq);
    let (wop, woc, wo_nhv, _) = fuse(&wo_mats, s_wo);
    let (wkp, wkc, wk_nhv, _) = fuse(&wk_mats, s_wk);
    let (wvp, wvc, wv_nhv, _) = fuse(&wv_mats, s_wv);
    let weights = AttnWeights {
        wq: FusedW { heads: &wq_mats, prover: &wqp, c: &wqc, s: s_wq, n_head_vars: wq_nhv },
        wo: FusedW { heads: &wo_mats, prover: &wop, c: &woc, s: s_wo, n_head_vars: wo_nhv },
        wk: FusedW { heads: &wk_mats, prover: &wkp, c: &wkc, s: s_wk, n_head_vars: wk_nhv },
        wv: FusedW { heads: &wv_mats, prover: &wvp, c: &wvc, s: s_wv, n_head_vars: wv_nhv },
    };

    let grad_out: Vec<B> = (0..s * dm).map(|_| { let v = i64::from(u16::rand(&mut rng) % 8) - 4; if v >= 0 { B::from(v as u64) } else { -B::from((-v) as u64) } }).collect();
    let grad_out_mat = Matrix::new(grad_out.clone(), n_s_vars, nm);
    let bw = AttnBlockBwdGqaWitness::new(&wit, &weights, &grad_out);

    // n1_op + per-q-head av_norm = P_h·V_g + transposes.
    let n1_op: Vec<B> = wit.n1_op_fp8.iter().map(|q| q.to_field::<B>()).collect();
    let n1_op_t = Matrix::new(transpose_evals(&n1_op, n_s_vars, nm), nm, n_s_vars);
    let mut av_norm = Vec::new(); let mut av_norm_t = Vec::new();
    for h in 0..nq {
        let g = h / group;
        let vg = &wit.kv[g].v.evals;
        let mut an = vec![B::from(0u64); s * dh];
        for i in 0..s { for c in 0..dh { an[i * dh + c] = (0..s).map(|j| bw.p[h].evals[i * s + j] * vg[j * dh + c]).sum(); } }
        av_norm_t.push(Matrix::new(transpose_evals(&an, n_s_vars, nd), nd, n_s_vars));
        av_norm.push(Matrix::new(an, n_s_vars, nd));
    }
    // weight grads.
    let wg = |a_t: &[B], a_rows: usize, grad: &[B], g_cols: usize| -> Vec<B> {
        let mut o = vec![B::from(0u64); a_rows * g_cols];
        for r in 0..a_rows { for c in 0..g_cols { o[r * g_cols + c] = (0..s).map(|i| a_t[r * s + i] * grad[i * g_cols + c]).sum(); } }
        o
    };
    let grad_w_o: Vec<Vec<B>> = (0..nq).map(|h| wg(&av_norm_t[h].evals, dh, &grad_out, dm)).collect(); // d×dm
    // T12: the fixture must reproduce the SHIPPED convention — the three
    // `n1_op` legs pay the operand's own `2^-s_a_n1`
    // (`AttnFaithfulGqaBwd::new`); `grad_w_o` contracts the already-real
    // `av_norm` and takes none.

    let op_inv = pow2::<B>(-wit.s_a_n1);
    let grad_w_q: Vec<Vec<B>> = (0..nq).map(|h| wg(&n1_op_t.evals, dm, &bw.grad_q_pre[h].evals, dh).into_iter().map(|e| e * op_inv).collect()).collect(); // dm×d
    let grad_w_k: Vec<Vec<B>> = (0..nkv).map(|g| wg(&n1_op_t.evals, dm, &bw.grad_k_pre[g].evals, dh).into_iter().map(|e| e * op_inv).collect()).collect();
    let grad_w_v: Vec<Vec<B>> = (0..nkv).map(|g| wg(&n1_op_t.evals, dm, &bw.grad_v[g].evals, dh).into_iter().map(|e| e * op_inv).collect()).collect();

    let wo_t_mat: Vec<Matrix<B>> = (0..nq).map(|h| Matrix::new(transpose_evals(&wo_mats[h].evals, nd, nm), nm, nd)).collect();

    // Commit anchors.
    let commit = |e: &[B], nr: usize, nc: usize| MultilinearPcs::<B>::commit(&pcs, e, nr + nc);
    let cq: Vec<_> = (0..nq).map(|h| commit(&master_q[h], nm, nd)).collect();
    let co: Vec<_> = (0..nq).map(|h| commit(&master_o[h], nd, nm)).collect();
    let ck: Vec<_> = (0..nkv).map(|g| commit(&master_k[g], nm, nd)).collect();
    let cv: Vec<_> = (0..nkv).map(|g| commit(&master_v[g], nm, nd)).collect();
    let (gop, goc) = commit(&grad_out, n_s_vars, nm);
    let cp: Vec<_> = (0..nq).map(|h| commit(&bw.p[h].evals, n_s_vars, n_s_vars)).collect();
    let (xp, xc) = commit(&wit.x_evals, n_s_vars, nm);

    // W' claims at random points.
    let wprime = |w: &[B], gw: &[B]| -> Vec<B> { (0..w.len()).map(|i| w[i] - lr * gw[i]).collect() };
    let rp = |n: usize, rng: &mut dyn ark_std::rand::RngCore| -> Vec<E> { (0..n).map(|_| crate::test_ext::ext_draw(|| B::rand(rng))).collect() };
    let mkc = |we: Vec<B>, nvv: usize, rng: &mut dyn ark_std::rand::RngCore| -> EvalClaim<E> { let pt = rp(nvv, rng); EvalClaim { value: eval_base_at_ext(&we, &pt), point: pt } };
    let wq_prime: Vec<_> = (0..nq).map(|h| mkc(wprime(&master_q[h], &grad_w_q[h]), nm + nd, &mut rng)).collect();
    let wo_prime: Vec<_> = (0..nq).map(|h| mkc(wprime(&master_o[h], &grad_w_o[h]), nd + nm, &mut rng)).collect();
    let wk_prime: Vec<_> = (0..nkv).map(|g| mkc(wprime(&master_k[g], &grad_w_k[g]), nm + nd, &mut rng)).collect();
    let wv_prime: Vec<_> = (0..nkv).map(|g| mkc(wprime(&master_v[g], &grad_w_v[g]), nm + nd, &mut rng)).collect();

    let s_wq_v = vec![s_wq; nq]; let s_wo_v = vec![s_wo; nq]; let s_wk_v = vec![s_wk; nkv]; let s_wv_v = vec![s_wv; nkv];
    let mwit = AttnFaithfulGqaMasterSgdWitness {
        wit: &wit, bw: &bw, grad_out: &grad_out_mat, av_norm: &av_norm, av_norm_t: &av_norm_t, n1_op_t: &n1_op_t,
        grad_w_q: &grad_w_q, grad_w_o: &grad_w_o, grad_w_k: &grad_w_k, grad_w_v: &grad_w_v, lr,
    };
    let mw = AttnFaithfulGqaMasterWeights {
        wq_fp8_mat: &wq_mats, wq_fp8: &wq_fp8, master_q: &master_q, s_wq: &s_wq_v, wo_fp8: &wo_fp8, master_o: &master_o,
        wo_t_mat: &wo_t_mat, s_wo: &s_wo_v, wk_fp8_mat: &wk_mats, wk_fp8: &wk_fp8, master_k: &master_k, s_wk: &s_wk_v,
        wv_fp8_mat: &wv_mats, wv_fp8: &wv_fp8, master_v: &master_v, s_wv: &s_wv_v, master_frac: mf,
    };
    let mut pt = Transcript::new(b"attn-faithful-gqa-master-sgd");
    let (claims, proof) = prove_attn_faithful_gqa_master_sgd_step_ext(&mwit, &mw, &wq_prime, &wo_prime, &wk_prime, &wv_prime, &mut pt);
    assert_eq!(claims.x.value, eval_base_at_ext(&wit.x_evals, &claims.x.point), "x");
    assert_eq!(claims.grad_out.value, eval_base_at_ext(&grad_out, &claims.grad_out.point), "grad_out");
    for h in 0..nq {
        assert_eq!(claims.p[h].value, eval_base_at_ext(&bw.p[h].evals, &claims.p[h].point), "P[{h}]");
        for c in claims.master_q[h].iter() {
            assert_eq!(c.value, eval_base_at_ext(&master_q[h], &c.point), "mq[{h}] (every fused point)");
        }
    }

    let qfq: Vec<u32> = (0..nq).map(|h| wit.heads[h].qk_proj_frac_q).collect();
    let qfk: Vec<u32> = (0..nkv).map(|g| wit.kv[g].qk_proj_frac_k).collect();
    let vf: Vec<u32> = (0..nkv).map(|g| wit.kv[g].v_proj_frac).collect();
    let se_int: Vec<Vec<u128>> = (0..nq).map(|h| bw.sum_exp_int[h].clone()).collect();
    let se_field: Vec<Vec<B>> = (0..nq).map(|h| bw.sum_exp_field[h].clone()).collect();
    let vp = AttnFaithfulGqaMasterSgdVerify {
        rms: wit.rms, lr, master_frac: mf, s_a_n1: wit.s_a_n1, s_wq: &s_wq_v, s_wo: &s_wo_v, s_wk: &s_wk_v, s_wv: &s_wv_v,
        n_s_vars, n_model_vars: nm, n_dim_vars: nd, n_q_heads: nq, n_kv_heads: nkv, frac_wide: wit.frac_wide,
         qk_proj_frac_q: &qfq, qk_proj_frac_k: &qfk, v_proj_frac: &vf,
        rope_cfg: &rope_cfg, sum_exp_int: &se_int, sum_exp_field: &se_field,
    };
    let mut vt = Transcript::new(b"attn-faithful-gqa-master-sgd");
    let out = verify_attn_faithful_gqa_master_sgd_step_ext(&vp, &wq_prime, &wo_prime, &wk_prime, &wv_prime, &mut vt, &proof)
        .expect("honest faithful GQA master SGD verifies");
    assert_eq!(out.x.value, claims.x.value);
    assert_eq!(out.grad_out.value, claims.grad_out.value);

    // open anchors.
    {
        let mut ot = Transcript::new(b"a"); let (val, op) = pcs.open_ext(&xp, &out.x.point, &mut ot); assert_eq!(val, out.x.value);
        let mut avt = Transcript::new(b"a"); assert!(pcs.verify_ext(&xc, &out.x.point, out.x.value, &op, n_s_vars + nm, &mut avt), "x opens");
        let mut ot2 = Transcript::new(b"a"); let (v2, op2) = pcs.open_ext(&gop, &out.grad_out.point, &mut ot2); assert_eq!(v2, out.grad_out.value);
        let mut avt2 = Transcript::new(b"a"); assert!(pcs.verify_ext(&goc, &out.grad_out.point, out.grad_out.value, &op2, n_s_vars + nm, &mut avt2), "grad_out opens");
    }
    for h in 0..nq {
        // #19 fused: masters open at EVERY returned claim point.
        let mut per_head: Vec<(_, _, &EvalClaim<E>, usize)> = vec![(&cp[h].0, &cp[h].1, &out.p[h], 2 * n_s_vars)];
        per_head.extend(out.master_q[h].iter().map(|c| (&cq[h].0, &cq[h].1, c, nm + nd)));
        per_head.extend(out.master_o[h].iter().map(|c| (&co[h].0, &co[h].1, c, nd + nm)));
        for (pr, c, claim, ar) in per_head {
            let mut ot = Transcript::new(b"a"); let (val, op) = pcs.open_ext(pr, &claim.point, &mut ot); assert_eq!(val, claim.value);
            let mut avt = Transcript::new(b"a"); assert!(pcs.verify_ext(c, &claim.point, claim.value, &op, ar, &mut avt), "head {h} opens");
        }
    }
    for g in 0..nkv {
        let mut per_group: Vec<(_, _, &EvalClaim<E>)> = vec![];
        per_group.extend(out.master_k[g].iter().map(|c| (&ck[g].0, &ck[g].1, c)));
        per_group.extend(out.master_v[g].iter().map(|c| (&cv[g].0, &cv[g].1, c)));
        for (pr, c, claim) in per_group {
            let mut ot = Transcript::new(b"a"); let (val, op) = pcs.open_ext(pr, &claim.point, &mut ot); assert_eq!(val, claim.value);
            let mut avt = Transcript::new(b"a"); assert!(pcs.verify_ext(c, &claim.point, claim.value, &op, nm + nd, &mut avt), "group {g} opens");
        }
    }

    // Tampered Wo'[0] must break.
    let mut bad = wo_prime.clone();
    bad[0] = EvalClaim { point: bad[0].point.clone(), value: bad[0].value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"attn-faithful-gqa-master-sgd");
    let broke = match verify_attn_faithful_gqa_master_sgd_step_ext(&vp, &wq_prime, &bad, &wk_prime, &wv_prime, &mut vt2, &proof) {
        None => true,
        Some(c) => c.master_o[0].iter().any(|cl| cl.value != eval_base_at_ext(&master_o[0], &cl.point)) || c.x.value != eval_base_at_ext(&wit.x_evals, &c.x.point),
    };
    assert!(broke, "tampered Wo'[0] must break the faithful GQA SGD step");

    // A2 gate (GQA twin): `s_wq[h]/s_wk[g]/s_wv[g]` occur ONLY in the
    // `s_a_n1 + s_w*` unscales, so shifting every one of them by `-k` while
    // declaring `s_a_n1 + k` is claim-identical and used to ACCEPT.
    if !scale_gate {
        return false;
    }
    let k = 3i32;
    let (s_wq_s, s_wk_s, s_wv_s): (Vec<i32>, Vec<i32>, Vec<i32>) = (
        s_wq_v.iter().map(|s| s - k).collect(),
        s_wk_v.iter().map(|s| s - k).collect(),
        s_wv_v.iter().map(|s| s - k).collect(),
    );
    let vp_shift = AttnFaithfulGqaMasterSgdVerify {
        s_a_n1: wit.s_a_n1 + k, s_wq: &s_wq_s, s_wk: &s_wk_s, s_wv: &s_wv_s, ..vp
    };
    let mut vt3 = Transcript::new(b"attn-faithful-gqa-master-sgd");
    verify_attn_faithful_gqa_master_sgd_step_ext(&vp_shift, &wq_prime, &wo_prime, &wk_prime, &wv_prime, &mut vt3, &proof)
        .is_none()
}

/// A2 SCALE-BINDING GATE for the GQA faithful master SGD step (extracted from
/// `run_faithful_gqa_master_sgd`, same shapes, same assertion): every
/// `s_wq[h]/s_wk[g]/s_wv[g]` occurs ONLY in an `s_a_n1 + s_w*` unscale, so
/// shifting them all by `-k` while declaring `s_a_n1 + k` is claim-identical.
#[test]
fn attn_faithful_gqa_master_sgd_rejects_the_compensating_scale_shift() {
    for (n_s_vars, n_q_heads, n_kv_heads) in [(1usize, 2usize, 2usize), (1, 4, 2)] {
        assert!(
            run_faithful_gqa_master_sgd_with_scale_gate(n_s_vars, n_q_heads, n_kv_heads, true),
            "operand cast at a scale other than the public s_a_n1 must be rejected \
             (q={n_q_heads}, kv={n_kv_heads})"
        );
    }
}

#[test]
fn attn_faithful_gqa_master_sgd_mha_verifies_and_rejects() {
    run_faithful_gqa_master_sgd(1, 2, 2);
}

#[test]
fn attn_faithful_gqa_master_sgd_grouped_verifies_and_rejects() {
    run_faithful_gqa_master_sgd(1, 4, 2);
}

/// The faithful GQA attention BLOCK-BACKWARD-SGD unit (#11): grad_x-DRIVEN. An
/// incoming grad_x claim reduces through the drms TOP + reconciled projection
/// backward + diamond + forward closure to grad_out + x + per-head P + every
/// per-head/group master (commit-nothing weight side). All anchors match true
/// MLEs and open; a tampered grad_x is rejected.
fn run_faithful_gqa_bwd_sgd(n_s_vars: usize, n_q_heads: usize, n_kv_heads: usize) {
    use crate::transpose::transpose_evals;
    use crate::wide::{fixed_point_to_field, pow2};
    let (nm, nd) = (2usize, 2usize); // dm=4, dh=4
    let (s, dm, dh) = (1usize << n_s_vars, 1usize << nm, 1usize << nd);
    let (nq, nkv) = (n_q_heads, n_kv_heads);
    let group = nq / nkv;
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();
    let lr = pow2::<B>(-12);
    let mf = 20u32;

    let mk = |n_heads: usize, rows: usize, cols: usize, n_r: usize, n_c: usize, rng: &mut dyn ark_std::rand::RngCore|
     -> (i32, Vec<Vec<B>>, Vec<Vec<Fp8>>, Vec<Matrix<B>>) {
        let reals: Vec<Vec<f64>> = (0..n_heads).map(|_| (0..rows * cols).map(|_| (f64::rand(rng) - 0.5) * 0.2).collect()).collect();
        let mx = reals.iter().flatten().fold(0.0f64, |a, v| a.max(v.abs()));
        let sc = if mx == 0.0 { 0 } else { (RESCALE_TARGET / mx).log2().floor() as i32 };
        let mut masters = Vec::new(); let mut fp8s = Vec::new(); let mut mats = Vec::new();
        for r in &reals {
            let mut master = Vec::with_capacity(rows * cols);
            let mut fp8 = Vec::with_capacity(rows * cols);
            for &val in r {
                let scaled = val * 2f64.powi(sc);
                let sign = scaled < 0.0;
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
    let (s_wq, master_q, wq_fp8, wq_mats) = mk(nq, dm, dh, nm, nd, &mut rng);
    let (s_wo, master_o, wo_fp8, wo_mats) = mk(nq, dh, dm, nd, nm, &mut rng);
    let (s_wk, master_k, wk_fp8, wk_mats) = mk(nkv, dm, dh, nm, nd, &mut rng);
    let (s_wv, master_v, wv_fp8, wv_mats) = mk(nkv, dm, dh, nm, nd, &mut rng);

    let x_bf16: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
    let heads_fp8: Vec<HeadFp8> = (0..nq).map(|h| HeadFp8 { wq: &wq_fp8[h], s_wq, wo: &wo_fp8[h], s_wo }).collect();
    let kv_fp8: Vec<KvFp8> = (0..nkv).map(|g| KvFp8 { wk: &wk_fp8[g], s_wk, wv: &wv_fp8[g], s_wv }).collect();
    let w_fp8 = AttnFp8Weights { heads: &heads_fp8, kv: &kv_fp8 };
    let rope_cfg = RopeConfig::llama_bf16(n_s_vars, nd, 0);
    let wit = forward(&x_bf16, &w_fp8, &rope_cfg, n_s_vars, nm, nd, nq, nkv);

    let fuse = |mats: &[Matrix<B>], sc: i32| {
        let ev: Vec<B> = mats.iter().flat_map(|m| m.evals.iter().copied()).collect();
        let nhv = (usize::BITS - 1 - mats.len().leading_zeros()) as usize;
        let (p, c) = MultilinearPcs::<B>::commit(&pcs, &ev, nhv + mats[0].n_row_vars + mats[0].n_col_vars);
        (p, c, nhv, sc)
    };
    let (wqp, wqc, wq_nhv, _) = fuse(&wq_mats, s_wq);
    let (wop, woc, wo_nhv, _) = fuse(&wo_mats, s_wo);
    let (wkp, wkc, wk_nhv, _) = fuse(&wk_mats, s_wk);
    let (wvp, wvc, wv_nhv, _) = fuse(&wv_mats, s_wv);
    let weights = AttnWeights {
        wq: FusedW { heads: &wq_mats, prover: &wqp, c: &wqc, s: s_wq, n_head_vars: wq_nhv },
        wo: FusedW { heads: &wo_mats, prover: &wop, c: &woc, s: s_wo, n_head_vars: wo_nhv },
        wk: FusedW { heads: &wk_mats, prover: &wkp, c: &wkc, s: s_wk, n_head_vars: wk_nhv },
        wv: FusedW { heads: &wv_mats, prover: &wvp, c: &wvc, s: s_wv, n_head_vars: wv_nhv },
    };

    let grad_out: Vec<B> = (0..s * dm).map(|_| { let v = i64::from(u16::rand(&mut rng) % 8) - 4; if v >= 0 { B::from(v as u64) } else { -B::from((-v) as u64) } }).collect();
    let grad_out_mat = Matrix::new(grad_out.clone(), n_s_vars, nm);
    let bw = AttnBlockBwdGqaWitness::new(&wit, &weights, &grad_out);

    let n1_op: Vec<B> = wit.n1_op_fp8.iter().map(|q| q.to_field::<B>()).collect();
    let n1_op_t = Matrix::new(transpose_evals(&n1_op, n_s_vars, nm), nm, n_s_vars);
    let mut av_norm = Vec::new(); let mut av_norm_t = Vec::new();
    for h in 0..nq {
        let g = h / group;
        let vg = &wit.kv[g].v.evals;
        let mut an = vec![B::from(0u64); s * dh];
        for i in 0..s { for c in 0..dh { an[i * dh + c] = (0..s).map(|j| bw.p[h].evals[i * s + j] * vg[j * dh + c]).sum(); } }
        av_norm_t.push(Matrix::new(transpose_evals(&an, n_s_vars, nd), nd, n_s_vars));
        av_norm.push(Matrix::new(an, n_s_vars, nd));
    }
    let wg = |a_t: &[B], a_rows: usize, grad: &[B], g_cols: usize| -> Vec<B> {
        let mut o = vec![B::from(0u64); a_rows * g_cols];
        for r in 0..a_rows { for c in 0..g_cols { o[r * g_cols + c] = (0..s).map(|i| a_t[r * s + i] * grad[i * g_cols + c]).sum(); } }
        o
    };
    let grad_w_o: Vec<Vec<B>> = (0..nq).map(|h| wg(&av_norm_t[h].evals, dh, &grad_out, dm)).collect();
    // T12: the fixture must reproduce the SHIPPED convention — the three
    // `n1_op` legs pay the operand's own `2^-s_a_n1`
    // (`AttnFaithfulGqaBwd::new`); `grad_w_o` contracts the already-real
    // `av_norm` and takes none.

    let op_inv = pow2::<B>(-wit.s_a_n1);
    let grad_w_q: Vec<Vec<B>> = (0..nq).map(|h| wg(&n1_op_t.evals, dm, &bw.grad_q_pre[h].evals, dh).into_iter().map(|e| e * op_inv).collect()).collect();
    let grad_w_k: Vec<Vec<B>> = (0..nkv).map(|g| wg(&n1_op_t.evals, dm, &bw.grad_k_pre[g].evals, dh).into_iter().map(|e| e * op_inv).collect()).collect();
    let grad_w_v: Vec<Vec<B>> = (0..nkv).map(|g| wg(&n1_op_t.evals, dm, &bw.grad_v[g].evals, dh).into_iter().map(|e| e * op_inv).collect()).collect();
    let wo_t_mat: Vec<Matrix<B>> = (0..nq).map(|h| Matrix::new(transpose_evals(&wo_mats[h].evals, nd, nm), nm, nd)).collect();

    let commit = |e: &[B], nr: usize, nc: usize| MultilinearPcs::<B>::commit(&pcs, e, nr + nc);
    let cq: Vec<_> = (0..nq).map(|h| commit(&master_q[h], nm, nd)).collect();
    let co: Vec<_> = (0..nq).map(|h| commit(&master_o[h], nd, nm)).collect();
    let ck: Vec<_> = (0..nkv).map(|g| commit(&master_k[g], nm, nd)).collect();
    let cv: Vec<_> = (0..nkv).map(|g| commit(&master_v[g], nm, nd)).collect();
    let (gop, goc) = commit(&grad_out, n_s_vars, nm);
    let cp: Vec<_> = (0..nq).map(|h| commit(&bw.p[h].evals, n_s_vars, n_s_vars)).collect();
    let (xp, xc) = commit(&wit.x_evals, n_s_vars, nm);

    let wprime = |w: &[B], gw: &[B]| -> Vec<B> { (0..w.len()).map(|i| w[i] - lr * gw[i]).collect() };
    let rp = |n: usize, rng: &mut dyn ark_std::rand::RngCore| -> Vec<E> { (0..n).map(|_| crate::test_ext::ext_draw(|| B::rand(rng))).collect() };
    let mkc = |we: Vec<B>, nvv: usize, rng: &mut dyn ark_std::rand::RngCore| -> EvalClaim<E> { let pt = rp(nvv, rng); EvalClaim { value: eval_base_at_ext(&we, &pt), point: pt } };
    let wq_prime: Vec<_> = (0..nq).map(|h| mkc(wprime(&master_q[h], &grad_w_q[h]), nm + nd, &mut rng)).collect();
    let wo_prime: Vec<_> = (0..nq).map(|h| mkc(wprime(&master_o[h], &grad_w_o[h]), nd + nm, &mut rng)).collect();
    let wk_prime: Vec<_> = (0..nkv).map(|g| mkc(wprime(&master_k[g], &grad_w_k[g]), nm + nd, &mut rng)).collect();
    let wv_prime: Vec<_> = (0..nkv).map(|g| mkc(wprime(&master_v[g], &grad_w_v[g]), nm + nd, &mut rng)).collect();

    // Incoming grad_x claim (the block's driver, from the block above).
    let gx_pt = rp(n_s_vars + nm, &mut rng);
    let grad_x_claim = EvalClaim { value: eval_base_at_ext(&bw.grad_x, &gx_pt), point: gx_pt };

    let s_wq_v = vec![s_wq; nq]; let s_wo_v = vec![s_wo; nq]; let s_wk_v = vec![s_wk; nkv]; let s_wv_v = vec![s_wv; nkv];
    let mwit = AttnFaithfulGqaMasterSgdWitness {
        wit: &wit, bw: &bw, grad_out: &grad_out_mat, av_norm: &av_norm, av_norm_t: &av_norm_t, n1_op_t: &n1_op_t,
        grad_w_q: &grad_w_q, grad_w_o: &grad_w_o, grad_w_k: &grad_w_k, grad_w_v: &grad_w_v, lr,
    };
    let mw = AttnFaithfulGqaMasterWeights {
        wq_fp8_mat: &wq_mats, wq_fp8: &wq_fp8, master_q: &master_q, s_wq: &s_wq_v, wo_fp8: &wo_fp8, master_o: &master_o,
        wo_t_mat: &wo_t_mat, s_wo: &s_wo_v, wk_fp8_mat: &wk_mats, wk_fp8: &wk_fp8, master_k: &master_k, s_wk: &s_wk_v,
        wv_fp8_mat: &wv_mats, wv_fp8: &wv_fp8, master_v: &master_v, s_wv: &s_wv_v, master_frac: mf,
    };
    let mut pt = Transcript::new(b"attn-faithful-gqa-bwd-sgd");
    let (claims, proof) = prove_attn_faithful_gqa_bwd_sgd_ext(&mwit, &mw, &grad_x_claim, &wq_prime, &wo_prime, &wk_prime, &wv_prime, &mut pt);
    assert_eq!(claims.x.value, eval_base_at_ext(&wit.x_evals, &claims.x.point), "x");
    assert_eq!(claims.grad_out.value, eval_base_at_ext(&grad_out, &claims.grad_out.point), "grad_out");
    for h in 0..nq {
        assert_eq!(claims.p[h].value, eval_base_at_ext(&bw.p[h].evals, &claims.p[h].point), "P[{h}]");
        for c in claims.master_q[h].iter() {
            assert_eq!(c.value, eval_base_at_ext(&master_q[h], &c.point), "mq[{h}] (every fused point)");
        }
        for c in claims.master_o[h].iter() {
            assert_eq!(c.value, eval_base_at_ext(&master_o[h], &c.point), "mo[{h}] (every fused point)");
        }
    }
    for g in 0..nkv {
        for c in claims.master_k[g].iter() {
            assert_eq!(c.value, eval_base_at_ext(&master_k[g], &c.point), "mk[{g}] (every fused point)");
        }
        for c in claims.master_v[g].iter() {
            assert_eq!(c.value, eval_base_at_ext(&master_v[g], &c.point), "mv[{g}] (every fused point)");
        }
    }

    let qfq: Vec<u32> = (0..nq).map(|h| wit.heads[h].qk_proj_frac_q).collect();
    let qfk: Vec<u32> = (0..nkv).map(|g| wit.kv[g].qk_proj_frac_k).collect();
    let vf: Vec<u32> = (0..nkv).map(|g| wit.kv[g].v_proj_frac).collect();
    let se_int: Vec<Vec<u128>> = (0..nq).map(|h| bw.sum_exp_int[h].clone()).collect();
    let se_field: Vec<Vec<B>> = (0..nq).map(|h| bw.sum_exp_field[h].clone()).collect();
    let vp = AttnFaithfulGqaMasterSgdVerify {
        rms: wit.rms, lr, master_frac: mf, s_a_n1: wit.s_a_n1, s_wq: &s_wq_v, s_wo: &s_wo_v, s_wk: &s_wk_v, s_wv: &s_wv_v,
        n_s_vars, n_model_vars: nm, n_dim_vars: nd, n_q_heads: nq, n_kv_heads: nkv, frac_wide: wit.frac_wide,
         qk_proj_frac_q: &qfq, qk_proj_frac_k: &qfk, v_proj_frac: &vf,
        rope_cfg: &rope_cfg, sum_exp_int: &se_int, sum_exp_field: &se_field,
    };
    let mut vt = Transcript::new(b"attn-faithful-gqa-bwd-sgd");
    let out = verify_attn_faithful_gqa_bwd_sgd_ext(&vp, &grad_x_claim, &wq_prime, &wo_prime, &wk_prime, &wv_prime, &mut vt, &proof)
        .expect("honest faithful GQA block-backward-SGD verifies");
    assert_eq!(out.x.value, claims.x.value);
    assert_eq!(out.grad_out.value, claims.grad_out.value);

    {
        let mut ot = Transcript::new(b"a"); let (val, op) = pcs.open_ext(&xp, &out.x.point, &mut ot); assert_eq!(val, out.x.value);
        let mut avt = Transcript::new(b"a"); assert!(pcs.verify_ext(&xc, &out.x.point, out.x.value, &op, n_s_vars + nm, &mut avt), "x opens");
        let mut ot2 = Transcript::new(b"a"); let (v2, op2) = pcs.open_ext(&gop, &out.grad_out.point, &mut ot2); assert_eq!(v2, out.grad_out.value);
        let mut avt2 = Transcript::new(b"a"); assert!(pcs.verify_ext(&goc, &out.grad_out.point, out.grad_out.value, &op2, n_s_vars + nm, &mut avt2), "grad_out opens");
    }
    for h in 0..nq {
        // #19 fused: masters open at EVERY returned claim point.
        let mut per_head: Vec<(_, _, &EvalClaim<E>, usize)> = vec![(&cp[h].0, &cp[h].1, &out.p[h], 2 * n_s_vars)];
        per_head.extend(out.master_q[h].iter().map(|c| (&cq[h].0, &cq[h].1, c, nm + nd)));
        per_head.extend(out.master_o[h].iter().map(|c| (&co[h].0, &co[h].1, c, nd + nm)));
        for (pr, c, claim, ar) in per_head {
            let mut ot = Transcript::new(b"a"); let (val, op) = pcs.open_ext(pr, &claim.point, &mut ot); assert_eq!(val, claim.value);
            let mut avt = Transcript::new(b"a"); assert!(pcs.verify_ext(c, &claim.point, claim.value, &op, ar, &mut avt), "head {h} opens");
        }
    }
    for g in 0..nkv {
        let mut per_group: Vec<(_, _, &EvalClaim<E>)> = vec![];
        per_group.extend(out.master_k[g].iter().map(|c| (&ck[g].0, &ck[g].1, c)));
        per_group.extend(out.master_v[g].iter().map(|c| (&cv[g].0, &cv[g].1, c)));
        for (pr, c, claim) in per_group {
            let mut ot = Transcript::new(b"a"); let (val, op) = pcs.open_ext(pr, &claim.point, &mut ot); assert_eq!(val, claim.value);
            let mut avt = Transcript::new(b"a"); assert!(pcs.verify_ext(c, &claim.point, claim.value, &op, nm + nd, &mut avt), "group {g} opens");
        }
    }

    // Tampered grad_x must break (drives the whole reduction).
    let bad_gx = EvalClaim { point: grad_x_claim.point.clone(), value: grad_x_claim.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"attn-faithful-gqa-bwd-sgd");
    let broke = match verify_attn_faithful_gqa_bwd_sgd_ext(&vp, &bad_gx, &wq_prime, &wo_prime, &wk_prime, &wv_prime, &mut vt2, &proof) {
        None => true,
        Some(c) => c.x.value != eval_base_at_ext(&wit.x_evals, &c.x.point),
    };
    assert!(broke, "tampered grad_x must break the faithful GQA block-backward-SGD step");
}

#[test]
fn attn_faithful_gqa_bwd_sgd_mha_verifies_and_rejects() {
    run_faithful_gqa_bwd_sgd(1, 2, 2);
}

#[test]
fn attn_faithful_gqa_bwd_sgd_grouped_verifies_and_rejects() {
    run_faithful_gqa_bwd_sgd(1, 4, 2);
}

/// Data-parallel BATCHED faithful GQA attention block SGD step over B
/// sequences: masters cast ONCE per weight, B backward chains against the SAME
/// fp8 weights, ONE summed-gradient update per head/group. Each per-seq
/// grad_out/x/P + the shared master lists open the true MLEs; the verifier
/// passes; a tampered W' (one head) breaks that master; and B=1 reduces to the
/// single-seq prover's claims bit-for-bit (same transcript seed).
fn run_attn_faithful_gqa_bwd_sgd_batched(n_s_vars: usize, n_q_heads: usize, n_kv_heads: usize, bsz: usize) {
    use crate::transpose::transpose_evals;
    use crate::wide::{fixed_point_to_field, pow2};
    let (nm, nd) = (2usize, 2usize);
    let (s, dm, dh) = (1usize << n_s_vars, 1usize << nm, 1usize << nd);
    let (nq, nkv) = (n_q_heads, n_kv_heads);
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();
    let lr = pow2::<B>(-12);
    let mf = 20u32;

    let mk = |n_heads: usize, rows: usize, cols: usize, n_r: usize, n_c: usize, rng: &mut dyn ark_std::rand::RngCore|
     -> (i32, Vec<Vec<B>>, Vec<Vec<Fp8>>, Vec<Matrix<B>>) {
        let reals: Vec<Vec<f64>> = (0..n_heads).map(|_| (0..rows * cols).map(|_| (f64::rand(rng) - 0.5) * 0.2).collect()).collect();
        let mx = reals.iter().flatten().fold(0.0f64, |a, v| a.max(v.abs()));
        let sc = if mx == 0.0 { 0 } else { (RESCALE_TARGET / mx).log2().floor() as i32 };
        let mut masters = Vec::new(); let mut fp8s = Vec::new(); let mut mats = Vec::new();
        for r in &reals {
            let mut master = Vec::with_capacity(rows * cols);
            let mut fp8 = Vec::with_capacity(rows * cols);
            for &val in r {
                let scaled = val * 2f64.powi(sc);
                let sign = scaled < 0.0;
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
    // SHARED weights across the batch.
    let (s_wq, master_q, wq_fp8, wq_mats) = mk(nq, dm, dh, nm, nd, &mut rng);
    let (s_wo, master_o, wo_fp8, wo_mats) = mk(nq, dh, dm, nd, nm, &mut rng);
    let (s_wk, master_k, wk_fp8, wk_mats) = mk(nkv, dm, dh, nm, nd, &mut rng);
    let (s_wv, master_v, wv_fp8, wv_mats) = mk(nkv, dm, dh, nm, nd, &mut rng);

    let heads_fp8: Vec<HeadFp8> = (0..nq).map(|h| HeadFp8 { wq: &wq_fp8[h], s_wq, wo: &wo_fp8[h], s_wo }).collect();
    let kv_fp8: Vec<KvFp8> = (0..nkv).map(|g| KvFp8 { wk: &wk_fp8[g], s_wk, wv: &wv_fp8[g], s_wv }).collect();
    let w_fp8 = AttnFp8Weights { heads: &heads_fp8, kv: &kv_fp8 };
    let rope_cfg = RopeConfig::llama_bf16(n_s_vars, nd, 0);

    let fuse = |mats: &[Matrix<B>], sc: i32| {
        let ev: Vec<B> = mats.iter().flat_map(|m| m.evals.iter().copied()).collect();
        let nhv = (usize::BITS - 1 - mats.len().leading_zeros()) as usize;
        let (p, c) = MultilinearPcs::<B>::commit(&pcs, &ev, nhv + mats[0].n_row_vars + mats[0].n_col_vars);
        (p, c, nhv, sc)
    };
    let (wqp, wqc, wq_nhv, _) = fuse(&wq_mats, s_wq);
    let (wop, woc, wo_nhv, _) = fuse(&wo_mats, s_wo);
    let (wkp, wkc, wk_nhv, _) = fuse(&wk_mats, s_wk);
    let (wvp, wvc, wv_nhv, _) = fuse(&wv_mats, s_wv);
    let weights = AttnWeights {
        wq: FusedW { heads: &wq_mats, prover: &wqp, c: &wqc, s: s_wq, n_head_vars: wq_nhv },
        wo: FusedW { heads: &wo_mats, prover: &wop, c: &woc, s: s_wo, n_head_vars: wo_nhv },
        wk: FusedW { heads: &wk_mats, prover: &wkp, c: &wkc, s: s_wk, n_head_vars: wk_nhv },
        wv: FusedW { heads: &wv_mats, prover: &wvp, c: &wvc, s: s_wv, n_head_vars: wv_nhv },
    };
    let wo_t_mat: Vec<Matrix<B>> = (0..nq).map(|h| Matrix::new(transpose_evals(&wo_mats[h].evals, nd, nm), nm, nd)).collect();
    let s_wq_v = vec![s_wq; nq]; let s_wo_v = vec![s_wo; nq]; let s_wk_v = vec![s_wk; nkv]; let s_wv_v = vec![s_wv; nkv];
    let mw = AttnFaithfulGqaMasterWeights {
        wq_fp8_mat: &wq_mats, wq_fp8: &wq_fp8, master_q: &master_q, s_wq: &s_wq_v, wo_fp8: &wo_fp8, master_o: &master_o,
        wo_t_mat: &wo_t_mat, s_wo: &s_wo_v, wk_fp8_mat: &wk_mats, wk_fp8: &wk_fp8, master_k: &master_k, s_wk: &s_wk_v,
        wv_fp8_mat: &wv_mats, wv_fp8: &wv_fp8, master_v: &master_v, s_wv: &s_wv_v, master_frac: mf,
    };

    // Per-sequence forward + backward (own x, own grad_out), SHARED weights.
    let sig = |rng: &mut dyn ark_std::rand::RngCore| -> B { let v = i64::from(u16::rand(rng) % 8) - 4; if v >= 0 { B::from(v as u64) } else { -B::from((-v) as u64) } };
    let mut fwds = Vec::with_capacity(bsz);
    let mut grad_outs_w = Vec::with_capacity(bsz);
    for _ in 0..bsz {
        let x_bf16: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
        fwds.push(forward(&x_bf16, &w_fp8, &rope_cfg, n_s_vars, nm, nd, nq, nkv));
        grad_outs_w.push((0..s * dm).map(|_| sig(&mut rng)).collect::<Vec<B>>());
    }
    let bwds: Vec<AttnFaithfulGqaBwd> = (0..bsz).map(|b| AttnFaithfulGqaBwd::new(&fwds[b], &weights, &grad_outs_w[b])).collect();
    let wits: Vec<AttnFaithfulGqaMasterSgdWitness> = (0..bsz).map(|b| bwds[b].witness(&fwds[b], lr)).collect();

    // Summed-gradient masters': master' = master − lr·Σ_b grad_b.
    let sum_grad = |per_head: &dyn Fn(&AttnFaithfulGqaBwd) -> &Vec<Vec<B>>, i: usize| -> Vec<B> {
        let n = per_head(&bwds[0])[i].len();
        (0..n).map(|k| bwds.iter().map(|b| per_head(b)[i][k]).sum::<B>()).collect()
    };
    let wprime = |w: &[B], gw: &[B]| -> Vec<B> { (0..w.len()).map(|i| w[i] - lr * gw[i]).collect() };
    let rp = |n: usize, rng: &mut dyn ark_std::rand::RngCore| -> Vec<E> { (0..n).map(|_| crate::test_ext::ext_draw(|| B::rand(rng))).collect() };
    let mkc = |we: Vec<B>, nvv: usize, rng: &mut dyn ark_std::rand::RngCore| -> EvalClaim<E> { let pt = rp(nvv, rng); EvalClaim { value: eval_base_at_ext(&we, &pt), point: pt } };
    let wq_prime: Vec<_> = (0..nq).map(|h| mkc(wprime(&master_q[h], &sum_grad(&|b| &b.grad_w_q, h)), nm + nd, &mut rng)).collect();
    let wo_prime: Vec<_> = (0..nq).map(|h| mkc(wprime(&master_o[h], &sum_grad(&|b| &b.grad_w_o, h)), nd + nm, &mut rng)).collect();
    let wk_prime: Vec<_> = (0..nkv).map(|g| mkc(wprime(&master_k[g], &sum_grad(&|b| &b.grad_w_k, g)), nm + nd, &mut rng)).collect();
    let wv_prime: Vec<_> = (0..nkv).map(|g| mkc(wprime(&master_v[g], &sum_grad(&|b| &b.grad_w_v, g)), nm + nd, &mut rng)).collect();

    let grad_x_claims: Vec<EvalClaim<E>> = (0..bsz).map(|b| { let pt = rp(n_s_vars + nm, &mut rng); EvalClaim { value: eval_base_at_ext(&bwds[b].bw.grad_x, &pt), point: pt } }).collect();

    let mut pt = Transcript::new(b"attn-faithful-gqa-bwd-sgd-batched");
    let (claims, proof) = prove_attn_faithful_gqa_bwd_sgd_batched_ext(&wits, &mw, &grad_x_claims, &wq_prime, &wo_prime, &wk_prime, &wv_prime, &mut pt);
    assert_eq!(claims.x.len(), bsz);
    for b in 0..bsz {
        assert_eq!(claims.x[b].value, eval_base_at_ext(&fwds[b].x_evals, &claims.x[b].point), "x seq {b}");
        assert_eq!(claims.grad_out[b].value, eval_base_at_ext(&grad_outs_w[b], &claims.grad_out[b].point), "grad_out seq {b}");
        for h in 0..nq {
            assert_eq!(claims.p[b][h].value, eval_base_at_ext(&bwds[b].bw.p[h].evals, &claims.p[b][h].point), "P seq {b} head {h}");
        }
    }
    // Shared masters open the true master MLE at EVERY fused point over the batch.
    for h in 0..nq {
        assert_eq!(claims.master_q[h].len(), 2 * bsz + 1, "master_q list len");
        assert_eq!(claims.master_o[h].len(), bsz + 1, "master_o list len");
        for c in claims.master_q[h].iter() { assert_eq!(c.value, eval_base_at_ext(&master_q[h], &c.point), "master_q[{h}]"); }
        for c in claims.master_o[h].iter() { assert_eq!(c.value, eval_base_at_ext(&master_o[h], &c.point), "master_o[{h}]"); }
    }
    for g in 0..nkv {
        assert_eq!(claims.master_k[g].len(), 2 * bsz + 1, "master_k list len");
        assert_eq!(claims.master_v[g].len(), 2 * bsz + 1, "master_v list len");
        for c in claims.master_k[g].iter() { assert_eq!(c.value, eval_base_at_ext(&master_k[g], &c.point), "master_k[{g}]"); }
        for c in claims.master_v[g].iter() { assert_eq!(c.value, eval_base_at_ext(&master_v[g], &c.point), "master_v[{g}]"); }
    }

    // Verify params — per-seq (data-dependent fp8-activation scales).
    let qfq_all: Vec<Vec<u32>> = (0..bsz).map(|b| (0..nq).map(|h| fwds[b].heads[h].qk_proj_frac_q).collect()).collect();
    let qfk_all: Vec<Vec<u32>> = (0..bsz).map(|b| (0..nkv).map(|g| fwds[b].kv[g].qk_proj_frac_k).collect()).collect();
    let vf_all: Vec<Vec<u32>> = (0..bsz).map(|b| (0..nkv).map(|g| fwds[b].kv[g].v_proj_frac).collect()).collect();
    let se_int_all: Vec<Vec<Vec<u128>>> = (0..bsz).map(|b| (0..nq).map(|h| bwds[b].bw.sum_exp_int[h].clone()).collect()).collect();
    let se_field_all: Vec<Vec<Vec<B>>> = (0..bsz).map(|b| (0..nq).map(|h| bwds[b].bw.sum_exp_field[h].clone()).collect()).collect();
    let vps: Vec<AttnFaithfulGqaMasterSgdVerify> = (0..bsz).map(|b| AttnFaithfulGqaMasterSgdVerify {
        rms: fwds[b].rms, lr, master_frac: mf, s_a_n1: fwds[b].s_a_n1, s_wq: &s_wq_v, s_wo: &s_wo_v, s_wk: &s_wk_v, s_wv: &s_wv_v,
        n_s_vars, n_model_vars: nm, n_dim_vars: nd, n_q_heads: nq, n_kv_heads: nkv, frac_wide: fwds[b].frac_wide,
         qk_proj_frac_q: &qfq_all[b], qk_proj_frac_k: &qfk_all[b],
        v_proj_frac: &vf_all[b], rope_cfg: &rope_cfg, sum_exp_int: &se_int_all[b], sum_exp_field: &se_field_all[b],
    }).collect();
    let mut vt = Transcript::new(b"attn-faithful-gqa-bwd-sgd-batched");
    let out = verify_attn_faithful_gqa_bwd_sgd_batched_ext(&vps, &grad_x_claims, &wq_prime, &wo_prime, &wk_prime, &wv_prime, &mut vt, &proof)
        .expect("batched faithful GQA block-backward-SGD verifies");
    for b in 0..bsz {
        assert_eq!(out.x[b].value, claims.x[b].value);
        assert_eq!(out.grad_out[b].value, claims.grad_out[b].value);
    }

    // Tampered W' (one q-head) → the shared master_q anchor no longer matches.
    let bad_wq: Vec<EvalClaim<E>> = (0..nq).map(|h| if h == 0 { EvalClaim { point: wq_prime[0].point.clone(), value: wq_prime[0].value + crate::goldilocks::lift(B::from(1u64)) } } else { wq_prime[h].clone() }).collect();
    let mut vt2 = Transcript::new(b"attn-faithful-gqa-bwd-sgd-batched");
    let out_bad = verify_attn_faithful_gqa_bwd_sgd_batched_ext(&vps, &grad_x_claims, &bad_wq, &wo_prime, &wk_prime, &wv_prime, &mut vt2, &proof);
    if let Some(ob) = out_bad {
        assert!(ob.master_q[0].iter().any(|c| c.value != eval_base_at_ext(&master_q[0], &c.point)), "tampered W' breaks a master_q anchor");
    }

    // B=1 reduces to the single-seq prover bit-for-bit (same transcript seed).
    if bsz == 1 {
        let mut pt_s = Transcript::new(b"attn-faithful-gqa-bwd-sgd-batched");
        let (single, _) = prove_attn_faithful_gqa_bwd_sgd_ext(&wits[0], &mw, &grad_x_claims[0], &wq_prime, &wo_prime, &wk_prime, &wv_prime, &mut pt_s);
        assert_eq!(single.x.value, claims.x[0].value, "B=1 x bit-identical");
        assert_eq!(single.grad_out.value, claims.grad_out[0].value, "B=1 grad_out bit-identical");
        for h in 0..nq {
            assert_eq!(single.p[h].value, claims.p[0][h].value, "B=1 P bit-identical");
            for (a, c) in single.master_q[h].iter().zip(claims.master_q[h].iter()) { assert_eq!(a.value, c.value, "B=1 master_q bit-identical"); }
            for (a, c) in single.master_o[h].iter().zip(claims.master_o[h].iter()) { assert_eq!(a.value, c.value, "B=1 master_o bit-identical"); }
        }
        for g in 0..nkv {
            for (a, c) in single.master_k[g].iter().zip(claims.master_k[g].iter()) { assert_eq!(a.value, c.value, "B=1 master_k bit-identical"); }
            for (a, c) in single.master_v[g].iter().zip(claims.master_v[g].iter()) { assert_eq!(a.value, c.value, "B=1 master_v bit-identical"); }
        }
    }
    let _ = &pcs;
}

#[test]
fn attn_faithful_gqa_bwd_sgd_batched_b1_mha() { run_attn_faithful_gqa_bwd_sgd_batched(1, 2, 2, 1); }
#[test]
fn attn_faithful_gqa_bwd_sgd_batched_b3_mha() { run_attn_faithful_gqa_bwd_sgd_batched(1, 2, 2, 3); }
#[test]
fn attn_faithful_gqa_bwd_sgd_batched_b2_grouped_multirow() { run_attn_faithful_gqa_bwd_sgd_batched(2, 4, 2, 2); }
#[test]
fn attn_faithful_gqa_bwd_sgd_batched_b1_grouped() { run_attn_faithful_gqa_bwd_sgd_batched(1, 4, 2, 1); }

// =======================================================================
// T12 — THE FINITE-DIFFERENCE ADJUDICATION OF THE ATTENTION BACKWARD
//
// Every gate the attention backward had before this one compares one
// adjoint against ANOTHER ADJOINT: `resident_attn_bwd_faithful_matches_
// host_witness` (T9) checks the resident faithful backward against
// `AttnFaithfulGqaBwd` here, and `attn_bwd_chains_to_grad_x_and_verifies`
// (T11) checks the sound reduction against the same. Two independent
// implementations agreeing is real evidence — it is what caught the T9
// omissions — but it is evidence about TRANSCRIPTION, not about calculus.
// A shared misreading of the forward passes both, which is exactly how
// `resident_attn_block_backward` and its own mirroring reference stayed
// green for months while discarding grad_Wo/grad_Wk/grad_Wv.
//
// These gates close that hole the way `mlp_wgrad_contracts_the_operand_
// the_forward_proved` closed it for the MLP: by DIFFERENCING THE FORWARD.
// The forward is the only artefact both adjoints are supposed to be the
// derivative OF, and it is not consulted by either of them, so a
// difference quotient taken from it is independent of both.
//
// WHAT IS AND IS NOT FINITE-DIFFERENCEABLE HERE, and why the four weight
// matrices need three different probes:
//
//   * `Wo` is the ONLY weight downstream of every fp8 cast. It enters the
//     forward exactly once, linearly, in the integer numerator
//     `U = Σ_d av_int·wo_int`, and it moves neither `P`, nor `V`, nor the
//     softmax denominator. So an EXACT end-to-end difference quotient
//     exists — `fd_wo_dot` below — and it is exact for an ARBITRARILY
//     LARGE perturbation, because linear means linear. That gate sees the
//     whole chain: P's normalization, V, the q-head → kv-group map, Wo's
//     own 2^-s_wo, and the grad_out contraction.
//
//   * `Wq`, `Wk` and `Wv` are each followed IMMEDIATELY by an fp8 cast
//     (`mixed::projection_witness` returns `Vec<Fp8>`). The real forward is
//     therefore PIECEWISE CONSTANT in them: at fp8's ~4 mantissa bits any
//     perturbation small enough to linearize is small enough to be rounded
//     away, and any perturbation big enough to move the cast has jumped a
//     whole ulp. NO end-to-end finite-difference identity exists for them
//     against the proven forward, and that is a fact about the forward,
//     not a gap in the test. Their gradients are STRAIGHT-THROUGH by
//     design (`stark/attn/backward_ext.rs:448`), so the probe differences
//     the forward at the last point before the cast — `q_pre_wide`, the
//     projection's own pre-cast output — where the dependence IS exactly
//     linear and the difference is exact in the field.
//
//   * RoPE is linear, so its VJP is checkable against the FORWARD rope
//     itself by the adjoint identity, with no differencing at all.
// =======================================================================

/// The real number a field element carries, recovered EXACTLY: the smallest
/// `frac` at which it is a small dyadic. Fails loudly rather than returning a
/// wrong f64 — every value these gates touch is a dyadic by construction, and
/// one that is not is a finding, not a rounding.
/// The 52-bit magnitude budget is a SOUNDNESS bound on this reader, not a
/// convenience. Over Goldilocks every element has a u64 representative, so
/// "`v·2^f` has a small representative" is satisfied by chance for a fraction
/// `2^(bound-64)` of elements at every `f` — scanning upward from `f = 0` with
/// a loose bound returns the FIRST coincidence rather than the value. At 52
/// bits that chance is 2^-12 per step and the scan stops at the true minimal
/// `f`; anything genuinely wider than 52 bits of mantissa is not f64-exact
/// either, so it panics instead of being read approximately.
fn fd_f64(v: B) -> f64 {
    for f in 0..=52u32 {
        if let Some((sign, mag)) = crate::wide::decompose_exact_dyadic::<B>(v, f, 52) {
            let x = mag as f64 / 2f64.powi(f as i32);
            return if sign { -x } else { x };
        }
    }
    panic!("field value is not a small dyadic — cannot be read as a real");
}

fn fd_dot_field(a: &[B], b: &[B]) -> B {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

/// Re-run the faithful forward on a different set of fp8 weight tables. The
/// pow2 scales are held FIXED across the perturbation: the probe is a
/// derivative with respect to the weight, not with respect to the encoding.
#[allow(clippy::too_many_arguments)]
fn fd_forward(
    x_bf16: &[Bf16], rope_cfg: &RopeConfig, ns: usize, nm: usize, nd: usize, nq: usize, nkv: usize,
    fq: &[Vec<Fp8>], s_wq: i32, fo: &[Vec<Fp8>], s_wo: i32,
    fk: &[Vec<Fp8>], s_wk: i32, fv: &[Vec<Fp8>], s_wv: i32,
) -> AttnFaithfulWitness {
    let heads: Vec<HeadFp8> = (0..nq).map(|h| HeadFp8 { wq: &fq[h], s_wq, wo: &fo[h], s_wo }).collect();
    let kv: Vec<KvFp8> = (0..nkv).map(|g| KvFp8 { wk: &fk[g], s_wk, wv: &fv[g], s_wv }).collect();
    forward(x_bf16, &AttnFp8Weights { heads: &heads, kv: &kv }, rope_cfg, ns, nm, nd, nq, nkv)
}

/// [`fused_own`] with the weight magnitude as a parameter.
///
/// The shared fixture draws every weight from ±0.1. Through RMSNorm and a
/// dh = 4 head that leaves SCORES of order 1e-2, so `exp(score) ~ 1 + 1e-2`
/// and every query row's softmax is within about a percent of UNIFORM — which
/// means every HEAD's `P` is within about a percent of every other head's. A
/// gate that swaps one head's `av_norm` for another's then cannot tell them
/// apart, and reads green for a reason that has nothing to do with the
/// adjoint. These gates need heads that actually attend differently.
fn fd_fused_own(
    pcs: &LigeroPcs, n_heads: usize, rows: usize, cols: usize, n_r: usize, n_c: usize,
    spread: f64, rng: &mut impl ark_std::rand::Rng,
) -> FusedOwned {
    let reals: Vec<Vec<f64>> =
        (0..n_heads).map(|_| (0..rows * cols).map(|_| (f64::rand(rng) - 0.5) * spread).collect()).collect();
    let mx = reals.iter().flatten().fold(0.0f64, |a, v| a.max(v.abs()));
    let s = if mx == 0.0 { 0 } else { (RESCALE_TARGET / mx).log2().floor() as i32 };
    let fp8: Vec<Vec<Fp8>> =
        reals.iter().map(|r| r.iter().map(|v| Fp8::quantize(*v * 2f64.powi(s))).collect()).collect();
    let mats: Vec<Matrix<B>> =
        fp8.iter().map(|f| Matrix::new(f.iter().map(|q| q.to_field::<B>()).collect(), n_r, n_c)).collect();
    let fused_evals: Vec<B> = mats.iter().flat_map(|m| m.evals.iter().copied()).collect();
    let n_head_vars = (usize::BITS - 1 - n_heads.leading_zeros()) as usize;
    let (prover, c) = MultilinearPcs::<B>::commit(pcs, &fused_evals, n_head_vars + n_r + n_c);
    FusedOwned { s, fp8, mats, prover, c, n_head_vars }
}

/// Perturb an fp8 table entrywise by `q -> -q/2`. Negation and halving are
/// EXACT on fp8 (`m·2^k -> -m·2^(k-1)`), so the perturbation is a real number
/// the format represents rather than a re-quantization, and `Δ = -1.5·q` is
/// never zero for a nonzero entry — the fixture cannot go quietly vacuous.
fn fd_perturb(t: &[Fp8]) -> Vec<Fp8> {
    t.iter().map(|q| Fp8::quantize(-0.5 * fd_f64(q.to_field::<B>()))).collect()
}

/// The real-space delta of a perturbed fp8 weight table: `(q' − q)·2^-s_w`.
/// `2^-s_w` is what turns the stored CODE into the weight the forward
/// multiplies (`mixed::projection_witness` divides the product by
/// `2^(s_a + s_w)`), so this is a delta in the same space the weight
/// gradients are gradients with respect to.
fn fd_delta_real(old: &[Fp8], new: &[Fp8], s_w: i32) -> Vec<f64> {
    let inv = 2f64.powi(-s_w);
    old.iter()
        .zip(new)
        .map(|(a, b)| (fd_f64(b.to_field::<B>()) - fd_f64(a.to_field::<B>())) * inv)
        .collect()
}

/// `⟨grad_out, out(Wo') − out(Wo)⟩` on the EXACT rational block output
/// `Σ_h U_h / D_h` — the forward's own integer numerator over its own integer
/// denominator, read BEFORE `round_div_i128` requantizes it. Reading the
/// output here is what makes the quotient exact; `attn_fixed` has already been
/// rounded onto the `attn_frac` grid and would put a floor under the
/// agreement that has nothing to do with the adjoint.
///
/// The denominator invariance is ASSERTED, not assumed: `Wo` is downstream of
/// the softmax, so a perturbation that moved `sum_exp_int` would mean the
/// probe is differencing something other than what it claims to.
fn fd_wo_dot(base: &AttnFaithfulWitness, pert: &AttnFaithfulWitness, grad_out: &[B]) -> f64 {
    let (s, dm) = (1usize << base.n_s_vars, 1usize << base.n_model_vars);
    let mut acc = 0.0f64;
    for h in 0..base.n_q_heads {
        let (b, p) = (&base.heads[h], &pert.heads[h]);
        assert_eq!(b.sum_exp_int, p.sum_exp_int, "a Wo perturbation must not move the softmax denominator");
        let (fb, fp) = (2f64.powi(-(b.num_frac as i32)), 2f64.powi(-(p.num_frac as i32)));
        for i in 0..s {
            let d = b.sum_exp_int[i] as f64;
            for c in 0..dm {
                let (ub, up) = (b.u_int[i * dm + c], p.u_int[i * dm + c]);
                assert!(ub.unsigned_abs() < (1u128 << 52) && up.unsigned_abs() < (1u128 << 52),
                    "numerator outside f64's exact range — widen the fixture, do not loosen the gate");
                acc += fd_f64(grad_out[i * dm + c]) * ((up as f64) * fp - (ub as f64) * fb) / d;
            }
        }
    }
    acc
}

fn fd_rel(a: f64, b: f64) -> f64 {
    let scale = a.abs().max(b.abs()).max(f64::MIN_POSITIVE);
    (a - b).abs() / scale
}

/// GATE (T12a): `grad_Wo` IS the derivative of the forward that was proven.
///
/// `Wo` enters the proven forward once and linearly, so
/// `⟨grad_out, out(Wo+Δ) − out(Wo)⟩ == ⟨grad_Wo, Δ⟩` is an identity, exactly,
/// for any Δ — no step size to tune and no truncation error to tolerate. The
/// only inexactness on the analytic side is that `av_norm = P·V` uses `P`
/// rounded to `ATTN_P_FRAC` = 2^-16 while the forward's ratio uses the exact
/// one, which is a ~1e-5 relative effect at these dims; the gate is set at
/// 1e-3, two orders tighter than the smallest structural break below.
///
/// The three MUTATIONS are the omissions this repo has actually shipped
/// (`resident/attn/block.rs:762`), re-injected into the analytic side:
/// dropping Wo's own `2^-s_wo`, contracting the UNNORMALIZED `exp` instead of
/// `P`, and mis-mapping the q-head to its kv-group. Each must blow the gate.
#[test]
fn attn_wgrad_wo_matches_an_exact_finite_difference_of_the_proven_forward() {
    for &(nq, nkv) in &[(2usize, 1usize), (4, 2)] {
        // S = 4, not 2. At S = 2 the causal mask makes query row 0 attend to
        // exactly one key, so `av_norm[0] = V[0]` for EVERY head, and at
        // nkv = 1 the heads share that V — the two heads' `av_norm` then agree
        // on half their rows and the wrong-head mutation below survives. The
        // gate would still be sound, but it would be weaker than it reads.
        let (ns, nm, nd) = (2usize, 2usize, 2usize);
        let (s, dm, dh) = (1usize << ns, 1usize << nm, 1usize << nd);
        let pcs = LigeroPcs { queries: 40 };
        let mut rng = test_rng();

        let x_bf16: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
        // Wq/Wk get the wide spread so the softmax is genuinely non-uniform
        // and the heads attend differently; Wo/Wv stay at the shared scale.
        let wq = fd_fused_own(&pcs, nq, dm, dh, nm, nd, 3.0, &mut rng);
        let wo = fd_fused_own(&pcs, nq, dh, dm, nd, nm, 0.2, &mut rng);
        let wk = fd_fused_own(&pcs, nkv, dm, dh, nm, nd, 3.0, &mut rng);
        let wv = fd_fused_own(&pcs, nkv, dm, dh, nm, nd, 0.2, &mut rng);
        let rope_cfg = RopeConfig::llama_bf16(ns, nd, 0);

        let base = fd_forward(&x_bf16, &rope_cfg, ns, nm, nd, nq, nkv,
            &wq.fp8, wq.s, &wo.fp8, wo.s, &wk.fp8, wk.s, &wv.fp8, wv.s);
        let weights = AttnWeights {
            wq: FusedW { heads: &wq.mats, prover: &wq.prover, c: &wq.c, s: wq.s, n_head_vars: wq.n_head_vars },
            wo: FusedW { heads: &wo.mats, prover: &wo.prover, c: &wo.c, s: wo.s, n_head_vars: wo.n_head_vars },
            wk: FusedW { heads: &wk.mats, prover: &wk.prover, c: &wk.c, s: wk.s, n_head_vars: wk.n_head_vars },
            wv: FusedW { heads: &wv.mats, prover: &wv.prover, c: &wv.c, s: wv.s, n_head_vars: wv.n_head_vars },
        };
        let grad_out: Vec<B> = (0..s * dm).map(|i| B::from(((i * 7) % 11 + 1) as u64)).collect();
        let bw = AttnFaithfulGqaBwd::new(&base, &weights, &grad_out);

        for h in 0..nq {
            let mut fo = wo.fp8.clone();
            fo[h] = fd_perturb(&wo.fp8[h]);
            let delta = fd_delta_real(&wo.fp8[h], &fo[h], wo.s);
            assert!(delta.iter().any(|d| *d != 0.0), "fixture went vacuous: the Wo perturbation is a no-op");

            let pert = fd_forward(&x_bf16, &rope_cfg, ns, nm, nd, nq, nkv,
                &wq.fp8, wq.s, &fo, wo.s, &wk.fp8, wk.s, &wv.fp8, wv.s);
            let fd = fd_wo_dot(&base, &pert, &grad_out);
            let analytic: f64 = bw.grad_w_o[h].iter().zip(&delta).map(|(&g, d)| fd_f64(g) * d).sum();

            assert!(fd.abs() > 1e-12, "the probe carries no signal at head {h} — a passing gate would be vacuous");
            assert!(fd_rel(fd, analytic) < 1e-3,
                "grad_Wo is not the derivative of the proven forward at head {h} \
                 (nq={nq}, nkv={nkv}): finite difference {fd:e} vs claimed {analytic:e}");

            // MUTATION 1 — drop Wo's own fp8 pow2 scale, the third omission
            // the T9 commit mutation-tested (`2^-s_wo -> 1`).
            let m1: f64 = bw.grad_w_o[h].iter().zip(&delta).map(|(&g, d)| fd_f64(g) * d * 2f64.powi(wo.s)).sum();
            assert!(fd_rel(fd, m1) > 1e-2,
                "MUTATION 1 (drop 2^-s_wo) must break the finite-difference identity, but it survived");

            // MUTATION 2 — contract the UNNORMALIZED exp instead of the
            // normalized P: the still-open prerequisite (1) of T11
            // (`resident/attn/backward_sound.rs:117`). `av = exp·V` is the
            // forward's own unnormalized product, so this is the gradient a
            // backward that never divided by Σexp would report.
            let g = h / (nq / nkv);
            let av_un = crate::matmul::matmul(&base.heads[h].exp_mat, &base.kv[g].v).evals;
            let m2: f64 = (0..dh * dm)
                .map(|e| {
                    let (d_row, c) = (e / dm, e % dm);
                    let gw: f64 = (0..s).map(|i| fd_f64(av_un[i * dh + d_row]) * fd_f64(grad_out[i * dm + c])).sum();
                    gw * delta[e]
                })
                .sum();
            assert!(fd_rel(fd, m2) > 1e-2,
                "MUTATION 2 (unnormalized exp for P) must break the finite-difference identity, but it survived");

            // MUTATION 3 — read another q-head's av_norm, i.e. lose the
            // head -> kv-group map. Only meaningful with more than one head.
            if nq > 1 {
                let other = (h + 1) % nq;
                let m3: f64 = bw.grad_w_o[other].iter().zip(&delta).map(|(&g, d)| fd_f64(g) * d).sum();
                assert!(fd_rel(fd, m3) > 1e-2,
                    "MUTATION 3 (wrong head's av_norm) must break the finite-difference identity, but it survived");
            }
        }
    }
}

/// The Q/K/V projection-leg probe, shared by the gate and its diagnostic twin.
///
/// Returns, per perturbed leg, `(name, finite_difference, claimed, s_a_n1)`
/// with both quantities as EXACT FIELD elements — no f64, no tolerance:
///
///   * `finite_difference` = `⟨grad_pre, q_pre_wide(W+Δ) − q_pre_wide(W)⟩`,
///     the directional derivative of the projection read at `wide_evals` —
///     the last point before the fp8 cast, and the last point at which the
///     forward is a differentiable function of the weight at all.
///     `mixed::projection_witness` sets `wide_evals = (A·W)·2^-(s_a+s_w)`, so
///     the difference is exactly `n1_real·Δ_real` with nothing rounded.
///   * `claimed` = `⟨grad_W, Δ_real⟩`, the weight gradient the backward
///     reports, contracted with the same real-space delta
///     (`Δ_real = Δcode·2^-s_w`).
///
/// Both sides are sums of products of field elements the forward and backward
/// already hold, so the comparison is an EXACT field identity. That matters:
/// the whole finding below is a power-of-two factor, and a power of two is
/// precisely what a tolerance-based float gate is worst at pinning.
///
/// `Δ` is applied to ONE head/group at a time, so only that leg's pre-cast
/// buffer moves and the probe cannot be confounded by the other heads.
#[allow(clippy::type_complexity)]
fn fd_projection_legs(nq: usize, nkv: usize) -> Vec<(&'static str, B, B, i32)> {
    let (ns, nm, nd) = (2usize, 2usize, 2usize);
    let (s, dm, dh) = (1usize << ns, 1usize << nm, 1usize << nd);
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();

    let x_bf16: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
    let wq = fd_fused_own(&pcs, nq, dm, dh, nm, nd, 3.0, &mut rng);
    let wo = fd_fused_own(&pcs, nq, dh, dm, nd, nm, 0.2, &mut rng);
    let wk = fd_fused_own(&pcs, nkv, dm, dh, nm, nd, 3.0, &mut rng);
    let wv = fd_fused_own(&pcs, nkv, dm, dh, nm, nd, 0.2, &mut rng);
    let rope_cfg = RopeConfig::llama_bf16(ns, nd, 0);

    let base = fd_forward(&x_bf16, &rope_cfg, ns, nm, nd, nq, nkv,
        &wq.fp8, wq.s, &wo.fp8, wo.s, &wk.fp8, wk.s, &wv.fp8, wv.s);
    let weights = AttnWeights {
        wq: FusedW { heads: &wq.mats, prover: &wq.prover, c: &wq.c, s: wq.s, n_head_vars: wq.n_head_vars },
        wo: FusedW { heads: &wo.mats, prover: &wo.prover, c: &wo.c, s: wo.s, n_head_vars: wo.n_head_vars },
        wk: FusedW { heads: &wk.mats, prover: &wk.prover, c: &wk.c, s: wk.s, n_head_vars: wk.n_head_vars },
        wv: FusedW { heads: &wv.mats, prover: &wv.prover, c: &wv.c, s: wv.s, n_head_vars: wv.n_head_vars },
    };
    let grad_out: Vec<B> = (0..s * dm).map(|i| B::from(((i * 7) % 11 + 1) as u64)).collect();
    let bw = AttnFaithfulGqaBwd::new(&base, &weights, &grad_out);
    let s_a = base.s_a_n1;
    let mut out = Vec::new();

    // Δ in the REAL weight space, as a field vector: `(q' − q)·2^-s_w`.
    // `2^-s_w` is what turns the stored CODE into the weight the forward
    // multiplies (`projection_witness` divides the product by `2^(s_a+s_w)`),
    // so this is a delta in the same space the gradients claim to be
    // gradients with respect to.
    let dreal = |old: &[Fp8], new: &[Fp8], s_w: i32| -> Vec<B> {
        let inv = pow2::<B>(-s_w);
        old.iter().zip(new).map(|(a, b)| (b.to_field::<B>() - a.to_field::<B>()) * inv).collect()
    };

    for h in 0..nq {
        let mut f = wq.fp8.clone();
        f[h] = fd_perturb(&wq.fp8[h]);
        let delta = dreal(&wq.fp8[h], &f[h], wq.s);
        let pert = fd_forward(&x_bf16, &rope_cfg, ns, nm, nd, nq, nkv,
            &f, wq.s, &wo.fp8, wo.s, &wk.fp8, wk.s, &wv.fp8, wv.s);
        let dwide: Vec<B> = (0..s * dh)
            .map(|i| pert.heads[h].q_pre_wide[i] - base.heads[h].q_pre_wide[i])
            .collect();
        let fd = fd_dot_field(&bw.bw.grad_q_pre[h].evals, &dwide);
        out.push(("Wq", fd, fd_dot_field(&bw.grad_w_q[h], &delta), s_a));
    }
    for g in 0..nkv {
        let mut f = wk.fp8.clone();
        f[g] = fd_perturb(&wk.fp8[g]);
        let delta = dreal(&wk.fp8[g], &f[g], wk.s);
        let pert = fd_forward(&x_bf16, &rope_cfg, ns, nm, nd, nq, nkv,
            &wq.fp8, wq.s, &wo.fp8, wo.s, &f, wk.s, &wv.fp8, wv.s);
        let dwide: Vec<B> = (0..s * dh).map(|i| pert.kv[g].k_pre_wide[i] - base.kv[g].k_pre_wide[i]).collect();
        let fd = fd_dot_field(&bw.bw.grad_k_pre[g].evals, &dwide);
        out.push(("Wk", fd, fd_dot_field(&bw.grad_w_k[g], &delta), s_a));

        let mut f = wv.fp8.clone();
        f[g] = fd_perturb(&wv.fp8[g]);
        let delta = dreal(&wv.fp8[g], &f[g], wv.s);
        let pert = fd_forward(&x_bf16, &rope_cfg, ns, nm, nd, nq, nkv,
            &wq.fp8, wq.s, &wo.fp8, wo.s, &wk.fp8, wk.s, &f, wv.s);
        let dwide: Vec<B> = (0..s * dh).map(|i| pert.kv[g].v_wide[i] - base.kv[g].v_wide[i]).collect();
        let fd = fd_dot_field(&bw.bw.grad_v[g].evals, &dwide);
        out.push(("Wv", fd, fd_dot_field(&bw.grad_w_v[g], &delta), s_a));
    }
    out
}

/// GATE (T12c/T12d, FIXED): `grad_Wq`, `grad_Wk` and `grad_Wv` ARE the
/// derivative of the projection the forward ran — the same statement T12a
/// proves for `grad_Wo`, now true for all four.
///
/// # What was wrong, and what the measurement was
///
/// `mixed::projection_witness` computes `q_pre = (A·W)·2^-(s_a + s_w)` where
/// `A` is the fp8 operand CODE. The weight the forward multiplies is therefore
/// `W_real = W·2^-s_w` against the activation `n1_real = A·2^-s_a`, so
///
/// ```text
///     dL/dW_real = n1_realᵀ·grad_q_pre = (Aᵀ·grad_q_pre)·2^-s_a
/// ```
///
/// `AttnFaithfulGqaBwd::new` used to compute `grad_w_q = n1_op_tᵀ·grad_q_pre`
/// — the CODE contraction, with the operand's own `2^-s_a` never paid — making
/// all three legs EXACTLY `2^s_a_n1` too large. Measured on this fixture:
/// `s_a_n1 = 7`, so **128x**, identically on all 12 legs of both shapes. `Wo`
/// never had the term, because its left operand `av_norm = P·V` is already
/// real; that asymmetry is what made the defect legible.
///
/// With ONE shared `lr` across the four legs (`prove_sgd_update_ext` at
/// `:3469-3477` and `:4722-4730`) that was a 128x-too-large SGD step on Q/K/V
/// relative to O — not a rounding.
///
/// # Why every previous gate was blind to it
///
/// All of them compared one adjoint against ANOTHER ADJOINT, and both sides
/// contracted `n1_op`: the host generator, the resident faithful backward
/// (`resident/attn/block.rs`), and every in-test harness that rebuilt
/// `grad_w_q` with `wg(&n1_op_t, ..)` before feeding it to the argument. The
/// argument then proved, correctly, the contraction it was handed. Only
/// differencing the FORWARD — which no adjoint consults — could see it.
///
/// # The mutation, executed
///
/// Re-injecting the omission (`claimed · 2^s_a_n1`) must break the identity,
/// and the fixture must have a non-trivial `s_a_n1` for that to mean anything.
/// Both are asserted, so a revert turns this gate RED by construction rather
/// than by a comment.
#[test]
fn attn_wgrad_qkv_match_an_exact_finite_difference_of_the_projection() {
    for &(nq, nkv) in &[(2usize, 1usize), (4, 2)] {
        let legs = fd_projection_legs(nq, nkv);
        assert!(!legs.is_empty());
        for (name, fd, claimed, s_a) in legs {
            assert_ne!(fd, B::from(0u64),
                "{name}: the probe carries no signal — a verdict here would be vacuous");
            assert!(s_a > 0,
                "{name}: the fixture's operand scale is trivial, so the mutation below \
                 cannot discriminate and a green verdict would be worthless");
            // THE IDENTITY, as an EXACT field equality — no tolerance. The whole
            // finding is a power of two, and a power of two is precisely what a
            // float gate is worst at pinning.
            assert_eq!(fd, claimed,
                "{name} (nq={nq}, nkv={nkv}) is not the derivative of the projection the forward ran");
            // MUTATION — drop the operand's `2^-s_a_n1` again (the shipped defect,
            // measured at 128x). It must break the identity.
            assert_ne!(fd, claimed * pow2::<B>(s_a),
                "{name}: re-injecting the operand-scale omission (x 2^{s_a}) must break the \
                 finite-difference identity, but it survived — the gate has stopped discriminating");
        }
    }
}

/// GATE (T12b): the RoPE VJP is the adjoint of the FORWARD rope.
///
/// RoPE is linear, so `⟨g, R·δ⟩ == ⟨Rᵀ·g, δ⟩` holds exactly for every `δ` and
/// needs no differencing. The point of the gate is WHICH `R` — it applies
/// `rope::rope_apply`, the forward's own operator, so the backward's
/// `rope_c[j]·g[j] + rope_s[j^1]·g[j^1]` is checked against the rotation the
/// proven forward actually performed. The `sin[j^1] -> sin[j]` mutation is the
/// one the T9 commit records; it survives an adjoint-vs-adjoint gate whenever
/// both sides copy the same index expression.
#[test]
fn attn_rope_vjp_is_the_adjoint_of_the_forward_rope() {
    let (ns, nd) = (2usize, 2usize);
    let (s, dh) = (1usize << ns, 1usize << nd);
    let mut rng = test_rng();
    let rope_cfg = RopeConfig::llama_bf16(ns, nd, 0);
    let (rope_c, rope_s) = {
        let (c, sn) = rope_cfg.tables::<B>();
        (c.evals, sn.evals)
    };
    // The backward's VJP, verbatim from `AttnBlockBwdGqaWitness::new`.
    let rope_bwd = |g: &[B]| -> Vec<B> {
        (0..s * dh).map(|j| rope_c[j] * g[j] + rope_s[j ^ 1] * g[j ^ 1]).collect()
    };
    for _ in 0..4 {
        let delta: Vec<B> = (0..s * dh).map(|_| B::from((u64::rand(&mut rng) % 97) + 1)).collect();
        let g: Vec<B> = (0..s * dh).map(|_| B::from((u64::rand(&mut rng) % 89) + 1)).collect();
        let r_delta = rope::rope_apply(&rope_cfg, &Matrix::new(delta.clone(), ns, nd)).evals;

        let lhs: B = g.iter().zip(&r_delta).map(|(&a, &b)| a * b).sum();
        let rhs: B = rope_bwd(&g).iter().zip(&delta).map(|(&a, &b)| a * b).sum();
        assert_eq!(lhs, rhs, "the RoPE VJP is not the adjoint of the forward rope");

        // MUTATION — the index swap the T9 commit names: sin[j^1] -> sin[j].
        let bad: Vec<B> = (0..s * dh).map(|j| rope_c[j] * g[j] + rope_s[j] * g[j ^ 1]).collect();
        let bad_rhs: B = bad.iter().zip(&delta).map(|(&a, &b)| a * b).sum();
        assert_ne!(lhs, bad_rhs, "MUTATION (sin[j^1] -> sin[j]) must break the adjoint identity");
    }
}

// -----------------------------------------------------------------------
// RED TEAM ROUND 10 — THE PUBLIC TABLES THE VERIFIER IS HANDED
// -----------------------------------------------------------------------

/// A whole PREFILL attention half under public block constants of the
/// attacker's choosing: run the forward with `(rope_c, rope_s,
/// rope_out_frac)` and with `(half, exp_cfg)`, hand the verifier whatever
/// `AttnFaithfulVerify` asks for, report whether it accepted. `None` is the
/// honest choice, i.e. the control.
///
/// The rotation goes in at the TOP of the forward, so Q, K, the scores, the
/// softmax and the residual are all internally consistent with it. Patching
/// a finished witness would test the wrong direction — it makes the PROVER
/// inconsistent, not the verifier.
fn prefill_under_rotation(forge: Option<(Matrix<B>, Matrix<B>, u32)>) -> bool {
    prefill_under_constants(forge, None)
}

fn prefill_under_constants(
    forge: Option<(Matrix<B>, Matrix<B>, u32)>,
    softmax_forge: Option<(u32, crate::wide_exp::WideExpConfig)>,
) -> bool {
    let (n_s_vars, n_model_vars, n_dim_vars) = (1usize, 2usize, 2usize);
    let (s, dm, dh) = (1usize << n_s_vars, 1usize << n_model_vars, 1usize << n_dim_vars);
    let (n_q_heads, n_kv_heads) = (2usize, 1usize);
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();

    let x_bf16: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
    let wq = fused_own(&pcs, n_q_heads, dm, dh, n_model_vars, n_dim_vars, &mut rng);
    let wo = fused_own(&pcs, n_q_heads, dh, dm, n_dim_vars, n_model_vars, &mut rng);
    let wk = fused_own(&pcs, n_kv_heads, dm, dh, n_model_vars, n_dim_vars, &mut rng);
    let wv = fused_own(&pcs, n_kv_heads, dm, dh, n_model_vars, n_dim_vars, &mut rng);
    let heads_fp8: Vec<HeadFp8> =
        (0..n_q_heads).map(|h| HeadFp8 { wq: &wq.fp8[h], s_wq: wq.s, wo: &wo.fp8[h], s_wo: wo.s }).collect();
    let kv_fp8: Vec<KvFp8> =
        (0..n_kv_heads).map(|g| KvFp8 { wk: &wk.fp8[g], s_wk: wk.s, wv: &wv.fp8[g], s_wv: wv.s }).collect();
    let w_fp8 = AttnFp8Weights { heads: &heads_fp8, kv: &kv_fp8 };

    let rope_cfg = RopeConfig::llama_bf16(n_s_vars, n_dim_vars, 0);
    let (hc, hs) = rope_cfg.tables::<B>();
    let (rc, rs, rof) = forge.unwrap_or((hc, hs, 9 + rope_cfg.table_frac_bits()));
    let wit = forward_with_rope_tables(
        &x_bf16, &w_fp8, &rc, &rs, rof, n_s_vars, n_model_vars, n_dim_vars, n_q_heads, n_kv_heads, softmax_forge,
    );

    let weights = AttnWeights {
        wq: FusedW { heads: &wq.mats, prover: &wq.prover, c: &wq.c, s: wq.s, n_head_vars: wq.n_head_vars },
        wo: FusedW { heads: &wo.mats, prover: &wo.prover, c: &wo.c, s: wo.s, n_head_vars: wo.n_head_vars },
        wk: FusedW { heads: &wk.mats, prover: &wk.prover, c: &wk.c, s: wk.s, n_head_vars: wk.n_head_vars },
        wv: FusedW { heads: &wv.mats, prover: &wv.prover, c: &wv.c, s: wv.s, n_head_vars: wv.n_head_vars },
    };
    let x2_evals: Vec<B> = wit.x2_out.iter().map(|q| q.to_field::<B>()).collect();
    let point: Vec<E> =
        (0..n_s_vars + n_model_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let x2_claim = EvalClaim { value: eval_base_at_ext(&x2_evals, &point), point };
    let mut pt = Transcript::new(b"rt10-prefill-rope");
    let (_x_claim, proof) = prove_attn_faithful_ext(&pcs, &wit, &weights, &x2_claim, &mut pt);

    let qk_proj_frac_q: Vec<u32> = wit.heads.iter().map(|h| h.qk_proj_frac_q).collect();
    let qk_proj_frac_k: Vec<u32> = wit.kv.iter().map(|k| k.qk_proj_frac_k).collect();
    let v_proj_frac: Vec<u32> = wit.kv.iter().map(|k| k.v_proj_frac).collect();
    let sum_exp_int: Vec<Vec<u128>> = wit.heads.iter().map(|h| h.sum_exp_int.clone()).collect();
    let sum_exp_field: Vec<Vec<B>> = wit.heads.iter().map(|h| h.sum_exp_field.clone()).collect();
    let vp = AttnFaithfulVerify {
        wq: CwV { c: &wq.c, s: wq.s, n_head_vars: wq.n_head_vars },
        wo: CwV { c: &wo.c, s: wo.s, n_head_vars: wo.n_head_vars },
        wk: CwV { c: &wk.c, s: wk.s, n_head_vars: wk.n_head_vars },
        wv: CwV { c: &wv.c, s: wv.s, n_head_vars: wv.n_head_vars },
        s_a_n1: wit.s_a_n1, rms: wit.rms,
        n_s_vars, n_model_vars, n_dim_vars, n_q_heads, n_kv_heads, x2_frac: wit.x2_frac,
        frac_wide: wit.frac_wide, qk_proj_frac_q: &qk_proj_frac_q, qk_proj_frac_k: &qk_proj_frac_k,
        v_proj_frac: &v_proj_frac,
        rope_cfg: &rope_cfg,
        sum_exp_int: &sum_exp_int, sum_exp_field: &sum_exp_field,
        attn_frac: wit.attn_frac,
    };
    let mut vt = Transcript::new(b"rt10-prefill-rope");
    verify_attn_faithful_ext(&pcs, &vp, &x2_claim, &mut vt, &proof).is_some()
}

/// **ATTACK (round 10): the PREFILL verifier reads the prover's RoPE tables
/// too — the sibling the decode fix must not miss AGAIN.**
///
/// Round 9 fixed the causal mask in the decode family and the identical
/// defect survived in the prefill family, which was the fourth recorded
/// instance of `fix one, grep for siblings`. This is the same site one round
/// later: `AttnFaithfulVerify::rope_c` / `rope_s` / `rope_out_frac` come
/// from `layer.attn_wit`, the prover's own witness.
///
/// Forged with the IDENTITY rotation (`C ≡ 1`, `S ≡ 0`): RoPE switched off,
/// which is not the table of ANY `RopeConfig` at `n_s_vars ≥ 1` — row 1 is
/// rotated by a nonzero angle under every config. A prefill proven under it
/// is a POSITION-BLIND transformer presented as the positional one.
#[test]
fn the_prefill_verifier_refuses_a_rotation_that_is_not_the_public_rope() {
    assert!(prefill_under_rotation(None), "control: the honest rotation verifies");

    let (ns, nd) = (1usize, 2usize);
    let n = (1usize << ns) << nd;
    let ident_c = Matrix::new(vec![B::from(1u64); n], ns, nd);
    let ident_s = Matrix::new(vec![B::from(0u64); n], ns, nd);
    let (hc, hs) = RopeConfig::llama_bf16(ns, nd, 0).tables::<B>();
    assert!(hc.evals != ident_c.evals || hs.evals != ident_s.evals, "the forgery must differ from the spec");
    assert!(
        !prefill_under_rotation(Some((ident_c, ident_s, 9))),
        "THE PREFILL VERIFIER ACCEPTS A PROVER-CHOSEN ROTATION. The rotation IS the tables —              there is no downstream check that could catch it, which is the same structural              reason the causal-mask attack worked. Derive them from the declared `RopeConfig`."
    );
}

/// **ROUND 11: `q_base` — round 10 §8's cheap partial, taken.**
///
/// Honest scope first: this is a SCOPE NOTE, not a live forgery, and the
/// gate says so. RoPE scores depend on RELATIVE position, so a uniform
/// shift of every row's angle is close to a no-op on the model's behaviour;
/// and since round 10 the verifier DERIVES `(C, S)` from the declared
/// config, so a shifted base forces the prover to actually run that
/// rotation rather than handing over a free table. Attacker gain is ~0.
///
/// It is closed anyway, for the two reasons round 10 §8 gave and the
/// enumeration confirmed. `q_base` is nonzero at exactly ONE production
/// site in the tree — `stark::attn::decode_ext::decode_rope_cfg(pos, nd)`,
/// where it IS the pinned acting `pos` — and every prefill and
/// training-faithful construction passes `0` (17 in this file alone, 60+
/// across the repo). The prefill window starts at 0 and attends no cache,
/// so a nonzero base is a position this statement's own causal mask
/// (`causal_mask_ss`, which never reads `q_base`) does not describe and
/// nothing else can corroborate. And it moves `DerivedRope::out_frac`,
/// because `table_frac_bits` is angle-dependent — a declared-and-derived
/// exponent that then feeds a cast reduction.
///
/// So the position is now derived on BOTH families: from the pinned `pos`
/// on decode, and as 0 by construction on prefill. What remains declared is
/// `theta_base` / `llama3_scaling`, which vary per checkpoint — round 10
/// §8's residual, still open and still a model-card question.
#[test]
fn the_prefill_rope_derivation_refuses_a_position_base_the_window_does_not_have() {
    let (ns, nd) = (2usize, 2usize);
    // Control: the shape the whole family actually constructs.
    let honest = RopeConfig::llama_bf16(ns, nd, 0);
    let d = derive_rope(&honest, ns, nd).expect("control: q_base = 0 derives");

    for q_base in [1usize, 7, 4096] {
        let shifted = RopeConfig { q_base, ..RopeConfig::llama_bf16(ns, nd, 0) };
        // The clause is only worth anything if the knob is real: a shifted
        // base must produce a DIFFERENT rotation, otherwise refusing it
        // proves nothing.
        let (c, _s) = shifted.tables::<B>();
        assert_ne!(c.evals, d.c, "q_base = {q_base} must actually move the rotation");
        assert!(
            derive_rope(&shifted, ns, nd).is_none(),
            "the prefill rope derivation accepts q_base = {q_base}, a position the window \
             does not have and the causal mask does not describe"
        );
    }
}

/// **ATTACK (round 10): `half` is the softmax TEMPERATURE and the prover
/// picks it.**
///
/// `AttnFaithfulVerify::half` is the `2^-⌊d_head_log2/2⌋` score scale — the
/// `1/sqrt(d)` of scaled dot-product attention — read out of the prover's
/// witness. `resident::attn::sound` pins its twin as `c_scale_spec` and names
/// exactly this: "a prover choosing it scales every score". This family did
/// not.
///
/// The verifier recovers `scores = (scaled − mask)·2^half` from the same
/// `half` the forward divided by, so the pair is self-consistent at ANY
/// value: what moves is the temperature, i.e. how peaked the attention is.
///
/// The asymmetry measured here is worth recording because it is the only
/// thing that was ever limiting the attack. `scaled` is an exact dyadic at
/// `FP8_PRODUCT_FRAC_BITS + half`, and the wide-exp digit decomposition is
/// exact only at `cfg.frac_bits = FP8_PRODUCT_FRAC_BITS + n_dim_vars/2`, so
/// a LARGER `half` makes `scaled` finer than the digit grid and the
/// reduction fails. A SMALLER one does not: it is coarser, decomposes
/// exactly, and verifies — a strictly sharper softmax proven as the model's.
///
/// Fixed by deriving `half` from `n_dim_vars`, which is where it always came
/// from; the field is gone.
#[test]
fn the_prefill_verifier_refuses_a_score_scale_that_is_not_half_the_head_dim() {
    let nd = 2usize;
    let honest = (nd as u32) / 2;
    let cfg = zkml_reduction::stark::layer_ext::attn_exp_cfg(nd);
    assert!(prefill_under_constants(None, None), "control: the honest score scale verifies");
    assert!(
        !prefill_under_constants(None, Some((honest - 1, cfg))),
        "THE PREFILL VERIFIER ACCEPTS A PROVER-CHOSEN SOFTMAX TEMPERATURE. `half` is a pure \
         function of `n_dim_vars` and is read out of the witness instead. Derive it."
    );
}

/// **ATTACK (round 10): the wide-exp `WideExpConfig` is the prover's too,
/// and it MOVES THE ANSWER.**
///
/// `tables: &WideExpTables<B>` was prover-supplied on this family.
/// `WideExpTables::matches_spec` (RT7, 2026-08-03) ties the table CONTENTS
/// to their own `cfg` and every wide-exp verifier calls it — but nothing
/// tied the `cfg`, which is where `resident::attn::sound` pins its twin
/// against `wide_exp_tables_spec(dims)`. The recorded finding "the head's
/// `WideExpConfig` is UNBOUND", audited and re-ranked down, is CONFIRMED
/// here at the attention site.
///
/// I predicted this would be a scope note and I was wrong, which is worth
/// recording because the wrong argument is a plausible one: the verifier
/// recomputes both the exp numerators and the score vector from the same
/// digits and the same `frac_bits`, so I expected `exp(−(s_max − scaled))`
/// to be invariant and a coarser grid to break the exactness of the digit
/// decomposition. Measured: a prefill run at `frac_bits − 1` VERIFIED. The
/// softmax is then evaluated on a coarser quantization of the scores than
/// the model's, and both sides agree because both read the prover's `cfg`.
///
/// Fixed by deriving the tables from `n_dim_vars` — `wide_exp_tables_for`,
/// which is `AttentionConfig::with_causal`'s own `exp_cfg` — so the field is
/// gone. Both directions are now refused.
#[test]
fn the_prefill_verifier_refuses_a_wide_exp_grid_that_is_not_the_public_one() {
    let nd = 2usize;
    let honest = (nd as u32) / 2;
    let cfg = zkml_reduction::stark::layer_ext::attn_exp_cfg(nd);
    assert!(prefill_under_constants(None, Some((honest, cfg))), "control: the public grid verifies");
    for (what, forged) in [
        ("coarser", crate::wide_exp::WideExpConfig { frac_bits: cfg.frac_bits - 1, ..cfg }),
        ("finer", crate::wide_exp::WideExpConfig { frac_bits: cfg.frac_bits + 1, ..cfg }),
        ("fewer digits", crate::wide_exp::WideExpConfig { num_digits: cfg.num_digits - 1, ..cfg }),
    ] {
        assert!(
            !prefill_under_constants(None, Some((honest, forged))),
            "THE PREFILL VERIFIER ACCEPTS A PROVER-CHOSEN WIDE-EXP GRID ({what}). \
             `matches_spec` binds the table contents to the cfg and nothing binds the cfg. \
             Derive it from `n_dim_vars`."
        );
    }
}
