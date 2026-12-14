#![cfg(test)]
use super::*;
use ark_ff::UniformRand;
use ark_std::test_rng;

fn commit(pcs: &LigeroPcs, m: &Matrix<B>) -> (LigeroProverState<B>, LigeroCommitment) {
    MultilinearPcs::<B>::commit(pcs, &m.evals, m.n_row_vars + m.n_col_vars)
}
fn rand_fp8<R: ark_std::rand::Rng>(n: usize, mag: f64, rng: &mut R) -> (i32, Vec<Fp8>) {
    let real: Vec<f64> = (0..n).map(|_| (f64::rand(rng) - 0.5) * mag).collect();
    let mx = real.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    let s = if mx == 0.0 { 0 } else { (RESCALE_TARGET / mx).log2().floor() as i32 };
    (s, real.iter().map(|v| Fp8::quantize(*v * 2f64.powi(s))).collect())
}
struct Owned {
    s: i32,
    fp8: Vec<Fp8>,
    mat: Matrix<B>,
    prover: LigeroProverState<B>,
    c: LigeroCommitment,
}
fn own(pcs: &LigeroPcs, n: usize, mag: f64, n_r: usize, n_c: usize, rng: &mut impl ark_std::rand::Rng) -> Owned {
    let (s, fp8) = rand_fp8(n, mag, rng);
    let mat = Matrix::new(fp8.iter().map(|q| q.to_field::<B>()).collect(), n_r, n_c);
    let (prover, c) = commit(pcs, &mat);
    Owned { s, fp8, mat, prover, c }
}
fn ocw(o: &Owned) -> Cw<'_> {
    Cw { mat: &o.mat, prover: &o.prover, c: &o.c, s: o.s }
}
/// Commit an already-quantized fp8 tensor at scale 0 (a cache, not a weight).
fn own_fp8(pcs: &LigeroPcs, fp8: Vec<Fp8>, n_r: usize, n_c: usize) -> Owned {
    let mat = Matrix::new(fp8.iter().map(|q| q.to_field::<B>()).collect(), n_r, n_c);
    let (prover, c) = commit(pcs, &mat);
    Owned { s: 0, fp8, mat, prover, c }
}
/// A fused weight-type: `n_heads` matrices sharing ONE scale, committed once.
struct FusedOwned {
    s: i32,
    fp8: Vec<Vec<Fp8>>,
    mats: Vec<Matrix<B>>,
    prover: LigeroProverState<B>,
    c: LigeroCommitment,
    n_head_vars: usize,
}
fn fused_own(pcs: &LigeroPcs, n_heads: usize, n: usize, mag: f64, n_r: usize, n_c: usize, rng: &mut impl ark_std::rand::Rng) -> FusedOwned {
    let reals: Vec<Vec<f64>> = (0..n_heads).map(|_| (0..n).map(|_| (f64::rand(rng) - 0.5) * mag).collect()).collect();
    let mx = reals.iter().flatten().fold(0.0f64, |a, v| a.max(v.abs()));
    let s = if mx == 0.0 { 0 } else { (RESCALE_TARGET / mx).log2().floor() as i32 };
    let fp8: Vec<Vec<Fp8>> = reals.iter().map(|r| r.iter().map(|v| Fp8::quantize(*v * 2f64.powi(s))).collect()).collect();
    let mats: Vec<Matrix<B>> = fp8.iter().map(|f| Matrix::new(f.iter().map(|q| q.to_field::<B>()).collect(), n_r, n_c)).collect();
    let fused: Vec<B> = mats.iter().flat_map(|m| m.evals.iter().copied()).collect();
    let n_head_vars = (usize::BITS - 1 - n_heads.leading_zeros()) as usize;
    let (prover, c) = MultilinearPcs::<B>::commit(pcs, &fused, n_head_vars + n_r + n_c);
    FusedOwned { s, fp8, mats, prover, c, n_head_vars }
}
fn fw(o: &FusedOwned) -> FusedW<'_> {
    FusedW { heads: &o.mats, prover: &o.prover, c: &o.c, s: o.s, n_head_vars: o.n_head_vars }
}
fn fwv(o: &FusedOwned) -> FusedWV<'_> {
    FusedWV { c: &o.c, s: o.s, n_head_vars: o.n_head_vars }
}

/// GQA decode step at the given head layout: 1 query row per q-head over
/// per-group committed caches, fresh row bound to Wk/Wv. Honest verifies +
/// opens x; tampered x2 rejected.
/// The head layouts the `run`-driven tests cover; shared with the A2 gate
/// below so it runs on exactly the same fixtures.
const RUN_SHAPES: [(usize, usize); 3] = [(1, 1), (2, 1), (4, 2)];

fn run(n_q_heads: usize, n_kv_heads: usize) {
    run_with_scale_gate(n_q_heads, n_kv_heads, false);
}

/// [`run`], plus (when `scale_gate`) the A2 scale-binding gate as the tail,
/// whose verdict is RETURNED — so the named test that asks for it cannot be
/// satisfied by a body that no longer performs the shift. Returns `false`
/// when `scale_gate` is off (the gate did not run).
fn run_with_scale_gate(n_q_heads: usize, n_kv_heads: usize, scale_gate: bool) -> bool {
    let (n_model_vars, n_dim_vars, n_cache_vars) = (2usize, 2usize, 2usize);
    let (dm, dh, sc) = (1usize << n_model_vars, 1usize << n_dim_vars, 1usize << n_cache_vars);
    let pos = 2usize;
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();

    let x_bf16: Vec<Bf16> = (0..dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
    let wq = fused_own(&pcs, n_q_heads, dm * dh, 0.2, n_model_vars, n_dim_vars, &mut rng);
    let wo = fused_own(&pcs, n_q_heads, dh * dm, 0.2, n_dim_vars, n_model_vars, &mut rng);
    let wk = fused_own(&pcs, n_kv_heads, dm * dh, 0.2, n_model_vars, n_dim_vars, &mut rng);
    let wv = fused_own(&pcs, n_kv_heads, dm * dh, 0.2, n_model_vars, n_dim_vars, &mut rng);
    // past caches (row/col pos gets overwritten by the fresh projection).
    let past_kt: Vec<Vec<Fp8>> = (0..n_kv_heads).map(|_| (0..dh * sc).map(|_| Fp8::quantize((f64::rand(&mut rng) - 0.5) * 0.5)).collect()).collect();
    let past_v: Vec<Vec<Fp8>> = (0..n_kv_heads).map(|_| (0..sc * dh).map(|_| Fp8::quantize((f64::rand(&mut rng) - 0.5) * 0.5)).collect()).collect();

    let heads_fp8: Vec<HeadFp8> = (0..n_q_heads).map(|h| HeadFp8 { wq: &wq.fp8[h], s_wq: wq.s, wo: &wo.fp8[h], s_wo: wo.s }).collect();
    let kv_fp8: Vec<KvFp8> = (0..n_kv_heads).map(|g| KvFp8 { wk: &wk.fp8[g], s_wk: wk.s, wv: &wv.fp8[g], s_wv: wv.s, past_kt: &past_kt[g], past_v: &past_v[g] }).collect();
    let w_fp8 = DecodeFp8Weights { heads: &heads_fp8, kv: &kv_fp8 };
    let wit = forward(&x_bf16, &w_fp8, pos, n_model_vars, n_dim_vars, n_cache_vars, n_q_heads, n_kv_heads);

    // commit the spliced caches.
    let kt_o: Vec<Owned> = (0..n_kv_heads).map(|g| {
        let mat = Matrix::new(wit.kv[g].kt_c_fp8.iter().map(|q| q.to_field::<B>()).collect(), n_dim_vars, n_cache_vars);
        let (prover, c) = commit(&pcs, &mat);
        Owned { s: 0, fp8: wit.kv[g].kt_c_fp8.clone(), mat, prover, c }
    }).collect();
    let v_o: Vec<Owned> = (0..n_kv_heads).map(|g| {
        let mat = Matrix::new(wit.kv[g].v_c_fp8.iter().map(|q| q.to_field::<B>()).collect(), n_cache_vars, n_dim_vars);
        let (prover, c) = commit(&pcs, &mat);
        Owned { s: 0, fp8: wit.kv[g].v_c_fp8.clone(), mat, prover, c }
    }).collect();

    // The INHERITED caches: the same `past_*` the forward was handed, before
    // the fresh row was spliced over slot `pos`.
    let kt_i: Vec<Owned> = (0..n_kv_heads).map(|g| own_fp8(&pcs, past_kt[g].clone(), n_dim_vars, n_cache_vars)).collect();
    let v_i: Vec<Owned> = (0..n_kv_heads).map(|g| own_fp8(&pcs, past_v[g].clone(), n_cache_vars, n_dim_vars)).collect();

    let kt_cw: Vec<Cw> = kt_o.iter().map(ocw).collect();
    let v_cw: Vec<Cw> = v_o.iter().map(ocw).collect();
    let kt_iw: Vec<Cw> = kt_i.iter().map(ocw).collect();
    let v_iw: Vec<Cw> = v_i.iter().map(ocw).collect();
    let w = DecodeAttn {
        wq: fw(&wq), wo: fw(&wo), wk: fw(&wk), wv: fw(&wv),
        kt_c: &kt_cw, v_c: &v_cw, kt_in: &kt_iw, v_in: &v_iw,
    };

    let x_mat = Matrix::new(wit.x_evals.clone(), 0, n_model_vars);
    let (xp, xc) = commit(&pcs, &x_mat);
    let point: Vec<E> = (0..n_model_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let x2_evals: Vec<B> = wit.x2_out.iter().map(|q| q.to_field::<B>()).collect();
    let x2_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&x2_evals, &point) };

    let mut pt = Transcript::new(b"decode-attn");
    let (x_claim, proof) = prove_decode_attn_ext(&pcs, &wit, &w, &x2_claim, &mut pt);

    let kt_cc: Vec<&LigeroCommitment> = kt_o.iter().map(|o| &o.c).collect();
    let v_cc: Vec<&LigeroCommitment> = v_o.iter().map(|o| &o.c).collect();
    let qk_proj_frac_q: Vec<u32> = wit.heads.iter().map(|h| h.qk_proj_frac_q).collect();
    let v_proj_frac: Vec<u32> = wit.kv.iter().map(|k| k.v_proj_frac).collect();
    let k_proj_frac: Vec<u32> = wit.kv.iter().map(|k| k.k_proj_frac).collect();
    let sum_exp_int: Vec<Vec<u128>> = wit.heads.iter().map(|h| h.sum_exp_int.clone()).collect();
    let sum_exp_field: Vec<Vec<B>> = wit.heads.iter().map(|h| h.sum_exp_field.clone()).collect();
    let kt_ic: Vec<&LigeroCommitment> = kt_i.iter().map(|o| &o.c).collect();
    let v_ic: Vec<&LigeroCommitment> = v_i.iter().map(|o| &o.c).collect();
    let vp = DecodeAttnVerify {
        wq: fwv(&wq), wo: fwv(&wo), wk: fwv(&wk), wv: fwv(&wv), kt_c: &kt_cc, v_c: &v_cc,
        kt_in: &kt_ic, v_in: &v_ic, require_cache_splice: true,
        s_a_n1: wit.s_a_n1, rms: wit.rms, pos, n_model_vars, n_dim_vars, n_cache_vars, n_q_heads,
        n_kv_heads, x2_frac: wit.x2_frac, frac_wide: wit.frac_wide, qk_proj_frac_q: &qk_proj_frac_q,
        v_proj_frac: &v_proj_frac, k_proj_frac: &k_proj_frac,
        sum_exp_int: &sum_exp_int,
        sum_exp_field: &sum_exp_field, attn_frac: wit.attn_frac,
    };
    let mut vt = Transcript::new(b"decode-attn");
    let out = verify_decode_attn_ext(&pcs, &vp, &x2_claim, &mut vt, &proof).expect("honest GQA decode verifies");
    assert_eq!(out.value, eval_base_at_ext(&wit.x_evals, &out.point), "x claim matches committed x MLE");
    assert_eq!((out.point.clone(), out.value), (x_claim.point.clone(), x_claim.value));
    let mut ot = Transcript::new(b"decode-x");
    let (val, op) = pcs.open_ext(&xp, &out.point, &mut ot);
    assert_eq!(val, out.value);
    let mut avt = Transcript::new(b"decode-x");
    assert!(pcs.verify_ext(&xc, &out.point, out.value, &op, n_model_vars, &mut avt), "x open verifies");

    let bad = EvalClaim { point, value: x2_claim.value + crate::goldilocks::lift(B::from(1u64)) };
    let mut vt2 = Transcript::new(b"decode-attn");
    assert!(verify_decode_attn_ext(&pcs, &vp, &bad, &mut vt2, &proof).is_none(), "tampered x2 rejected");

    // A2 gate — the operand cast's exponent must be BOUND to the public
    // `s_a_n1` (see `cast::verify_rescale_chained_ext_at_scale`).
    //
    // `s_a_n1` reaches this verifier in exactly two ways: the rounding
    // relation of `proof.rescale` (which, unbound, took the exponent out of
    // the PROOF), and the `s_a_n1 + w.s` unscale sums. So a verifier that
    // declares an operand scale `k` too large, with the Q/K/V weight scales
    // absorbing the same `k`, produces claim-for-claim IDENTICAL arithmetic
    // and used to ACCEPT a proof whose cast was at a different exponent.
    // In deployment the weight scales are fixed public model data, so that
    // surviving degree of freedom is a free `2^(s'−s)` factor on the
    // activation tensor entering Q/K/V. Binding removes it outright.
    if !scale_gate {
        return false;
    }
    let k = 3i32;
    let vp_shift = DecodeAttnVerify {
        wq: FusedWV { c: &wq.c, s: wq.s - k, n_head_vars: wq.n_head_vars },
        wk: FusedWV { c: &wk.c, s: wk.s - k, n_head_vars: wk.n_head_vars },
        wv: FusedWV { c: &wv.c, s: wv.s - k, n_head_vars: wv.n_head_vars },
        s_a_n1: wit.s_a_n1 + k,
        ..vp
    };
    //
    // OBSERVED before the fix: all three head layouts ACCEPTED here.
    let mut vt3 = Transcript::new(b"decode-attn");
    verify_decode_attn_ext(&pcs, &vp_shift, &x2_claim, &mut vt3, &proof).is_none()
}

#[test]
fn decode_single_head_verifies_and_rejects() {
    run(1, 1);
}
#[test]
fn decode_gqa_shared_kv_verifies_and_rejects() {
    run(2, 1);
}
#[test]
fn decode_gqa_grouped_verifies_and_rejects() {
    run(4, 2);
}

/// A2 SCALE-BINDING GATE (extracted from `run`, same shapes, same assertion).
///
/// `s_a_n1` reaches the verifier only through the rounding relation of
/// `proof.rescale` and the `s_a_n1 + w.s` unscale sums, so declaring it `k`
/// too large while the Q/K/V weight scales absorb the same `k` is
/// claim-for-claim identical arithmetic — it ACCEPTED at all three head
/// layouts before the binding landed. Only
/// `cast::verify_rescale_chained_ext_at_scale`'s comparison rejects it.
#[test]
fn decode_attn_rejects_the_compensating_scale_shift() {
    for (n_q_heads, n_kv_heads) in RUN_SHAPES {
        assert!(
            run_with_scale_gate(n_q_heads, n_kv_heads, true),
            "operand cast at a scale other than the public s_a_n1 must be rejected \
             (q={n_q_heads}, kv={n_kv_heads})"
        );
    }
}

// -----------------------------------------------------------------------
// RED TEAM ROUND 10 — THE PUBLIC TABLES THE VERIFIER IS HANDED
// -----------------------------------------------------------------------

/// A whole decode step under a rotation of the attacker's choosing: run the
/// forward with `(rope_c, rope_s, rope_out_frac)`, hand the verifier
/// whatever `DecodeAttnVerify` asks for, and report whether it accepted.
///
/// `None` is the honest rotation, i.e. the control. Nothing here is a
/// post-hoc patch of a finished witness: the rotation goes in at the top of
/// the forward, so the whole run — Q, the fresh K row spliced into the cache
/// at `pos`, the scores, the softmax, the residual — is internally
/// consistent with it. That is what a malicious prover does.
fn decode_under_rotation(forge: Option<(Matrix<B>, Matrix<B>, u32)>) -> bool {
    let (n_model_vars, n_dim_vars, n_cache_vars) = (2usize, 2usize, 2usize);
    let (dm, dh, sc) = (1usize << n_model_vars, 1usize << n_dim_vars, 1usize << n_cache_vars);
    let (n_q_heads, n_kv_heads) = (2usize, 1usize);
    let pos = 2usize;
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();

    let x_bf16: Vec<Bf16> = (0..dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
    let wq = fused_own(&pcs, n_q_heads, dm * dh, 0.2, n_model_vars, n_dim_vars, &mut rng);
    let wo = fused_own(&pcs, n_q_heads, dh * dm, 0.2, n_dim_vars, n_model_vars, &mut rng);
    let wk = fused_own(&pcs, n_kv_heads, dm * dh, 0.2, n_model_vars, n_dim_vars, &mut rng);
    let wv = fused_own(&pcs, n_kv_heads, dm * dh, 0.2, n_model_vars, n_dim_vars, &mut rng);
    let past_kt: Vec<Vec<Fp8>> = (0..n_kv_heads)
        .map(|_| (0..dh * sc).map(|_| Fp8::quantize((f64::rand(&mut rng) - 0.5) * 0.5)).collect())
        .collect();
    let past_v: Vec<Vec<Fp8>> = (0..n_kv_heads)
        .map(|_| (0..sc * dh).map(|_| Fp8::quantize((f64::rand(&mut rng) - 0.5) * 0.5)).collect())
        .collect();

    let heads_fp8: Vec<HeadFp8> =
        (0..n_q_heads).map(|h| HeadFp8 { wq: &wq.fp8[h], s_wq: wq.s, wo: &wo.fp8[h], s_wo: wo.s }).collect();
    let kv_fp8: Vec<KvFp8> = (0..n_kv_heads)
        .map(|g| KvFp8 {
            wk: &wk.fp8[g], s_wk: wk.s, wv: &wv.fp8[g], s_wv: wv.s, past_kt: &past_kt[g], past_v: &past_v[g],
        })
        .collect();
    let w_fp8 = DecodeFp8Weights { heads: &heads_fp8, kv: &kv_fp8 };
    let honest = decode_rope_cfg(pos, n_dim_vars);
    let (hc, hs) = honest.tables::<B>();
    let (rc, rs, rof) = forge.unwrap_or((hc, hs, 9 + honest.table_frac_bits()));
    let wit = forward_with_rope_tables(
        &x_bf16, &w_fp8, pos, n_model_vars, n_dim_vars, n_cache_vars, n_q_heads, n_kv_heads, None, &rc, &rs, rof,
    );

    let kt_o: Vec<Owned> = (0..n_kv_heads)
        .map(|g| {
            let mat = Matrix::new(
                wit.kv[g].kt_c_fp8.iter().map(|q| q.to_field::<B>()).collect(), n_dim_vars, n_cache_vars,
            );
            let (prover, c) = commit(&pcs, &mat);
            Owned { s: 0, fp8: wit.kv[g].kt_c_fp8.clone(), mat, prover, c }
        })
        .collect();
    let v_o: Vec<Owned> = (0..n_kv_heads)
        .map(|g| {
            let mat = Matrix::new(
                wit.kv[g].v_c_fp8.iter().map(|q| q.to_field::<B>()).collect(), n_cache_vars, n_dim_vars,
            );
            let (prover, c) = commit(&pcs, &mat);
            Owned { s: 0, fp8: wit.kv[g].v_c_fp8.clone(), mat, prover, c }
        })
        .collect();
    let kt_i: Vec<Owned> = (0..n_kv_heads).map(|g| own_fp8(&pcs, past_kt[g].clone(), n_dim_vars, n_cache_vars)).collect();
    let v_i: Vec<Owned> = (0..n_kv_heads).map(|g| own_fp8(&pcs, past_v[g].clone(), n_cache_vars, n_dim_vars)).collect();
    let kt_cw: Vec<Cw> = kt_o.iter().map(ocw).collect();
    let v_cw: Vec<Cw> = v_o.iter().map(ocw).collect();
    let kt_iw: Vec<Cw> = kt_i.iter().map(ocw).collect();
    let v_iw: Vec<Cw> = v_i.iter().map(ocw).collect();
    let w = DecodeAttn {
        wq: fw(&wq), wo: fw(&wo), wk: fw(&wk), wv: fw(&wv),
        kt_c: &kt_cw, v_c: &v_cw, kt_in: &kt_iw, v_in: &v_iw,
    };

    let point: Vec<E> = (0..n_model_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let x2_evals: Vec<B> = wit.x2_out.iter().map(|q| q.to_field::<B>()).collect();
    let x2_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&x2_evals, &point) };
    let mut pt = Transcript::new(b"rt10-rope");
    let (_x_claim, proof) = prove_decode_attn_ext(&pcs, &wit, &w, &x2_claim, &mut pt);

    let kt_cc: Vec<&LigeroCommitment> = kt_o.iter().map(|o| &o.c).collect();
    let v_cc: Vec<&LigeroCommitment> = v_o.iter().map(|o| &o.c).collect();
    let qk_proj_frac_q: Vec<u32> = wit.heads.iter().map(|h| h.qk_proj_frac_q).collect();
    let v_proj_frac: Vec<u32> = wit.kv.iter().map(|k| k.v_proj_frac).collect();
    let k_proj_frac: Vec<u32> = wit.kv.iter().map(|k| k.k_proj_frac).collect();
    let sum_exp_int: Vec<Vec<u128>> = wit.heads.iter().map(|h| h.sum_exp_int.clone()).collect();
    let sum_exp_field: Vec<Vec<B>> = wit.heads.iter().map(|h| h.sum_exp_field.clone()).collect();
    let kt_ic: Vec<&LigeroCommitment> = kt_i.iter().map(|o| &o.c).collect();
    let v_ic: Vec<&LigeroCommitment> = v_i.iter().map(|o| &o.c).collect();
    let vp = DecodeAttnVerify {
        wq: fwv(&wq), wo: fwv(&wo), wk: fwv(&wk), wv: fwv(&wv), kt_c: &kt_cc, v_c: &v_cc,
        kt_in: &kt_ic, v_in: &v_ic, require_cache_splice: true,
        s_a_n1: wit.s_a_n1, rms: wit.rms, pos, n_model_vars, n_dim_vars, n_cache_vars, n_q_heads,
        n_kv_heads, x2_frac: wit.x2_frac, frac_wide: wit.frac_wide, qk_proj_frac_q: &qk_proj_frac_q,
        v_proj_frac: &v_proj_frac, k_proj_frac: &k_proj_frac,
        sum_exp_int: &sum_exp_int,
        sum_exp_field: &sum_exp_field, attn_frac: wit.attn_frac,
    };
    let mut vt = Transcript::new(b"rt10-rope");
    verify_decode_attn_ext(&pcs, &vp, &x2_claim, &mut vt, &proof).is_some()
}

/// **ATTACK (round 10): the decode verifier read the prover's RoPE tables.**
///
/// Round 9 derived the causal mask from `pos` because "a malicious PROVER
/// never has to swap anything, because it hands the verifier the mask it ran
/// the forward with", and named the sequel itself: the position ALSO enters
/// through the RoPE tables, and `DecodeAttnVerify::rope_c` / `rope_s` /
/// `rope_out_frac` were filled from `wit.rope_c` — the prover's own witness —
/// with nothing comparing them to anything.
///
/// The forgery here is the sharpest one available: the IDENTITY rotation,
/// `C ≡ 1`, `S ≡ 0`, which is RoPE switched off. A decode step run under it
/// writes an UNROTATED K row into the cache at slot `pos` and scores it
/// against a cache of rows rotated for their own positions, so the proven
/// model is not the positional one — and the identity pair is not the table
/// of ANY `RopeConfig` at `pos != 0`, so this is not "a different rope", it
/// is no rope at all.
///
/// Fixed the way the mask was: `verify_decode_attn_ext` derives the tables
/// from `decode_rope_cfg(p.pos, p.n_dim_vars)` and the three fields are gone
/// from `DecodeAttnVerify`, so the attack is unrepresentable rather than
/// detected.
#[test]
fn the_decode_verifier_refuses_a_rotation_that_is_not_the_public_rope() {
    assert!(decode_under_rotation(None), "control: the honest rotation verifies");

    let (nd, sc_rows) = (2usize, 1usize); // decode ropes ONE row
    let n = sc_rows << nd;
    let ident_c = Matrix::new(vec![B::from(1u64); n], 0, nd);
    let ident_s = Matrix::new(vec![B::from(0u64); n], 0, nd);
    // Not the table of any config: at `pos = 2` every honest cos/sin pair is
    // a rotation by a nonzero angle.
    let (hc, hs) = decode_rope_cfg(2, nd).tables::<B>();
    assert!(hc.evals != ident_c.evals || hs.evals != ident_s.evals, "the forgery must differ from the spec");
    assert!(
        !decode_under_rotation(Some((ident_c, ident_s, 9))),
        "THE DECODE VERIFIER ACCEPTS A PROVER-CHOSEN ROTATION. It read `rope_c`/`rope_s`/\
         `rope_out_frac` out of `wit`, so a prover hands over the tables it ran its own \
         forward with — the same attack `acf14dc` made unrepresentable for the causal mask, \
         surviving in the OTHER carrier of the position. Derive them from \
         `decode_rope_cfg(pos, n_dim_vars)`."
    );
}
