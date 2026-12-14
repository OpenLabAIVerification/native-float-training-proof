#![cfg(test)]
use super::*;

/// GATE — the softmax-numerator decode REFUSES a non-dyadic buffer and names
/// its site and both levers. **UNGATED, on the CPU** (`a cuda-gated test is
/// not a test`): the production call sites are inside the resident attention
/// forward, so without this the fix only exists on paper.
///
/// # What it pins
///
/// The cap here was **63, which is VACUOUS over Goldilocks** — the centred
/// representative is at most `2^63 − 2^31`, so `decompose_exact_dyadic` was a
/// total function and a non-dyadic value came back ALIASED rather than
/// refused. This is the `u64-bound-vacuous-over-goldilocks` class, at a
/// SIBLING of the site that was already fixed
/// (`resident::model::faithful_inference::dyadic_ints`) —
/// `fix-one-grep-for-siblings`, fifth occurrence.
///
/// MUTATION CHECK — RUN: with the cap back at `63` the `catch_unwind` returns
/// `Ok`, i.e. `1/7` decodes "successfully" as an arbitrary 63-bit integer and
/// `expect_err` fails. That is the defect, reproduced.
#[test]
fn the_attn_numerator_decode_refuses_a_non_dyadic_and_names_both_levers() {
    use ark_ff::Field;
    // A genuine field inverse: not an exact dyadic at any small frac.
    let vals = vec![B::from(7u64).inverse().expect("7 is invertible"), B::from(2u64)];
    let err = std::panic::catch_unwind(|| {
        dyadic_ints(&vals, 5, "attn head num (AV·Wo) — softmax numerator reveal")
    })
    .expect_err("a non-dyadic buffer must be refused, not silently aliased at cap 63");
    let msg = err
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| err.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_default();
    for want in [
        "attn head num (AV·Wo)",   // the SITE
        "declared frac 5",         // the DECLARATION
        "mantissa bits against",   // the buffer-wide RANGE vs the budget
        "offgrid",                 // the tell that separates (A) from (B)
        "REPRESENTATION WALL",     // lever (A)
        "WRONG UPSTREAM EXPONENT", // lever (B)
        "vacuous over Goldilocks",
    ] {
        assert!(msg.contains(want), "the diagnosis must mention {want:?}; got:\n{msg}");
    }
}

/// Small deterministic fp8 weights: small integers (exactly fp8-representable)
/// so the whole fp8 chain is exact and the requant numerator fits i128.
fn mk_fp8(n: usize, seed: usize) -> Vec<Fp8> {
    (0..n).map(|i| Fp8::quantize(((i + seed) % 3) as f64 * 0.5)).collect()
}

fn small_block(
    dims: AttnDims,
) -> (Vec<B>, u32, Vec<B>, Vec<Vec<Fp8>>, Vec<Vec<Fp8>>, Vec<Vec<Fp8>>, Vec<Vec<Fp8>>, RopeConfig, Vec<E>, Vec<E>) {
    let (s, dm, dh) = (dims.s(), dims.dm(), dims.dh());
    let x_frac = 4u32;
    let x: Vec<B> = (0..s * dm).map(|i| B::from((i % 3) as u64)).collect();
    let r = vec![B::from(1u64); s];
    let wqs: Vec<Vec<Fp8>> = (0..dims.n_q_heads).map(|h| mk_fp8(dm * dh, h + 1)).collect();
    let wos: Vec<Vec<Fp8>> = (0..dims.n_q_heads).map(|h| mk_fp8(dh * dm, h + 2)).collect();
    let wks: Vec<Vec<Fp8>> = (0..dims.n_kv_heads).map(|g| mk_fp8(dm * dh, g + 3)).collect();
    let wvs: Vec<Vec<Fp8>> = (0..dims.n_kv_heads).map(|g| mk_fp8(dm * dh, g + 4)).collect();
    let rope_cfg = RopeConfig::llama(dims.n_s_vars, dims.n_dim_vars, 0);
    let eq_f: Vec<E> = (0..s).map(|i| E::from((i as u64) + 1)).collect();
    let eq_g: Vec<E> = (0..s).map(|i| E::from((i as u64) + 5)).collect();
    (x, x_frac, r, wqs, wos, wks, wvs, rope_cfg, eq_f, eq_g)
}

/// GATE (CORRECTNESS): the resident faithful GQA attention forward produces
/// `attn`/`x2` bit-for-bit identical to an INDEPENDENT naive reference of the
/// same op chain (naive GEMMs + the same wide_exp / RoPE / requant), and the
/// proven `attn` claim VERIFIES with the ordinary `verify_ext` and equals the
/// reference claim. Covers GQA sharing: 2 q-heads over 1 kv-group AND 2/2.
#[test]
fn resident_attn_forward_bitexact_and_verifies() {
    for &(nq, nkv) in &[(2usize, 1usize), (2, 2), (4, 2)] {
        let dims = AttnDims { n_s_vars: 2, n_model_vars: 2, n_dim_vars: 2, n_q_heads: nq, n_kv_heads: nkv };
        let (x, xf, r, wqs, wos, wks, wvs, rope_cfg, eq_f, eq_g) = small_block(dims);
        let heads: Vec<HeadW> = (0..nq).map(|h| HeadW { wq: &wqs[h], wo: &wos[h] }).collect();
        let kv: Vec<KvW> = (0..nkv).map(|g| KvW { wk: &wks[g], wv: &wvs[g] }).collect();

        let out = resident_attn_block_forward(&x, xf, &r, &heads, &kv, &rope_cfg, dims, &eq_f, &eq_g, b"attn-fwd-gate");
        let (attn_ref, x2_ref, claim_ref) =
            // `false`: `resident_attn_block_forward` (the harness block) has no
            // head-domain arm — the F1 lever lives only in the INFERENCE forward.
            attn_block_forward_reference(&x, xf, &r, &heads, &kv, &rope_cfg, dims, false, &eq_f, &eq_g);

        assert_eq!(out.attn, attn_ref, "attn mismatch (nq={nq} nkv={nkv})");
        assert_eq!(out.x2, x2_ref, "x2 mismatch (nq={nq} nkv={nkv})");
        assert!(out.verified, "attn claim must verify (nq={nq} nkv={nkv})");
        assert_eq!(out.rs.claimed_sum, claim_ref, "attn claim != reference (nq={nq} nkv={nkv})");
    }
}

/// GATE (RESIDENCY LEDGER): the resident forward moves ONLY one-time uploads
/// H→D (x + all q/kv weights) — NO activation (n1, Q/K/V, scores, scaled, exp,
/// av, num, attn) is ever re-uploaded — and D→H is EXACTLY the sum-check
/// round-polys + the small eq-vectors' challenges; the softmax reveals
/// (denominators + requant q/rem) are accounted SEPARATELY as transcript
/// reveals, not residency round-trips. This is the arch INVARIANT.
#[test]
fn resident_attn_forward_ledger_only_scalars_and_reveals_cross() {
    let dims = AttnDims { n_s_vars: 2, n_model_vars: 2, n_dim_vars: 2, n_q_heads: 2, n_kv_heads: 1 };
    let (x, xf, r, wqs, wos, wks, wvs, rope_cfg, eq_f, eq_g) = small_block(dims);
    let heads: Vec<HeadW> = (0..dims.n_q_heads).map(|h| HeadW { wq: &wqs[h], wo: &wos[h] }).collect();
    let kv: Vec<KvW> = (0..dims.n_kv_heads).map(|g| KvW { wk: &wks[g], wv: &wvs[g] }).collect();

    let out = resident_attn_block_forward(&x, xf, &r, &heads, &kv, &rope_cfg, dims, &eq_f, &eq_g, b"attn-fwd-ledger");
    let (s, dm, dh) = (dims.s(), dims.dm(), dims.dh());

    // H→D = x (base) + per-head Wq + Wo + per-group Wk + Wv (base) +
    //       eq_f + eq_g (s ext each) + the n_model_vars sum-check challenges.
    //       (r is the sanctioned host rsqrt scalar — not an O(2ⁿ) buffer.)
    let w_elems = dims.n_q_heads * (dm * dh + dh * dm) + dims.n_kv_heads * (dm * dh + dm * dh);
    let expected_h2d = (s * dm + w_elems) * BASE_ELEM_BYTES
        + (2 * s) * EXT_ELEM_BYTES
        + dims.n_model_vars * EXT_ELEM_BYTES;
    assert_eq!(out.ledger.h2d_bytes, expected_h2d, "H→D must be one-time weights/x + eq + challenges only");

    // D→H = ONLY the n_model_vars round-polys (3 GF(p²) each). The softmax
    // reveals are accounted separately (reveal_d2h_bytes) and are NON-zero.
    assert_eq!(
        out.ledger.d2h_bytes,
        dims.n_model_vars * 3 * EXT_ELEM_BYTES,
        "D→H protocol traffic must be only the sum-check round-polys"
    );
    assert!(out.reveal_d2h_bytes > 0, "softmax denominators + requant q/rem are revealed");
}

/// GATE (tamper): a corrupted `attn` claimed sum must be REJECTED — the
/// residency model preserves soundness, it doesn't just echo "accept".
#[test]
fn resident_attn_forward_rejects_tampered_claim() {
    let dims = AttnDims { n_s_vars: 2, n_model_vars: 2, n_dim_vars: 2, n_q_heads: 2, n_kv_heads: 1 };
    let (x, xf, r, wqs, wos, wks, wvs, rope_cfg, eq_f, eq_g) = small_block(dims);
    let heads: Vec<HeadW> = (0..dims.n_q_heads).map(|h| HeadW { wq: &wqs[h], wo: &wos[h] }).collect();
    let kv: Vec<KvW> = (0..dims.n_kv_heads).map(|g| KvW { wk: &wks[g], wv: &wvs[g] }).collect();
    let out = resident_attn_block_forward(&x, xf, &r, &heads, &kv, &rope_cfg, dims, &eq_f, &eq_g, b"attn-fwd-tamper");
    let mut vt = Transcript::new(b"attn-fwd-tamper");
    let tampered = out.rs.claimed_sum + E::from(1u64);
    let bad = verify_ext(tampered, dims.n_model_vars, &out.rs.proof, &mut vt);
    assert!(
        bad.is_none() || bad.map(|(_, e)| e != out.rs.f_final * out.rs.g_final).unwrap_or(true),
        "tampered attn claim must not verify"
    );
}

/// Build the saved forward activations for one head (via the naive reference
/// path) so the backward gate has consistent inputs.
#[allow(clippy::type_complexity)]
fn head_saved(
    dims: AttnDims,
) -> (Vec<B>, Vec<B>, Vec<B>, Vec<B>, Vec<B>, Vec<B>, Vec<B>, Vec<B>, Vec<B>) {
    let (s, dm, dh) = (dims.s(), dims.dm(), dims.dh());
    let x_frac = 4u32;
    let x: Vec<B> = (0..s * dm).map(|i| B::from((i % 3) as u64)).collect();
    let r = vec![B::from(1u64); s];
    let wq = mk_fp8(dm * dh, 1);
    let wo = mk_fp8(dh * dm, 2);
    let wk = mk_fp8(dm * dh, 3);
    let wv = mk_fp8(dm * dh, 4);
    let rope_cfg = RopeConfig::llama(dims.n_s_vars, dims.n_dim_vars, 0);
    let attn_cfg = AttentionConfig::with_causal(dims.n_s_vars, dims.n_dim_vars, true);
    let tables = WideExpTables::<B>::new(attn_cfg.exp_cfg);
    let rope_out_frac = 9 + rope_cfg.table_frac_bits();
    let half = (dims.n_dim_vars as u32) / 2;
    let c_scale = pow2::<B>(-(half as i32));
    let mut mask = vec![B::from(0u64); s * s];
    for i in 0..s {
        for j in 0..s {
            if j > i {
                mask[i * s + j] = -pow2::<B>(crate::attention::CAUSAL_MASK_MAGNITUDE_LOG2 as i32);
            }
        }
    }
    let n1_wide: Vec<B> = (0..s).flat_map(|row| (0..dm).map(move |c| (row, c))).map(|(row, c)| x[row * dm + c] * r[row]).collect();
    let n1_fp8: Vec<Fp8> = crate::cast::cast_values::<B, Fp8>(&n1_wide, x_frac);
    let n1: Vec<B> = n1_fp8.iter().map(|q| q.to_field::<B>()).collect();
    let k_pre = naive_gemm(&n1, &fp8_field(&wk), s, dm, dh);
    let k_roped = rope_apply(&rope_cfg, &Matrix::new(k_pre, dims.n_s_vars, dims.n_dim_vars)).evals;
    let k: Vec<B> = crate::cast::cast_values::<B, Fp8>(&k_roped, rope_out_frac).iter().map(|q| q.to_field::<B>()).collect();
    let kt = transpose(&k, s, dh);
    let v_pre = naive_gemm(&n1, &fp8_field(&wv), s, dm, dh);
    let v: Vec<B> = crate::cast::cast_values::<B, Fp8>(&v_pre, x_frac).iter().map(|q| q.to_field::<B>()).collect();
    let q_pre = naive_gemm(&n1, &fp8_field(&wq), s, dm, dh);
    let q_roped = rope_apply(&rope_cfg, &Matrix::new(q_pre, dims.n_s_vars, dims.n_dim_vars)).evals;
    let q: Vec<B> = crate::cast::cast_values::<B, Fp8>(&q_roped, rope_out_frac).iter().map(|qq| qq.to_field::<B>()).collect();
    let scores = naive_gemm(&q, &kt, s, dh, s);
    let scaled = gl_affine_model(&scores, c_scale, &mask);
    let mut exp_int = vec![0u64; s * s];
    for i in 0..s {
        let (_m, digits) = score_digits(&scaled[i * s..(i + 1) * s], &attn_cfg.exp_cfg);
        for j in 0..s {
            exp_int[i * s + j] = tables.exp_fixed_from_digits(&digits[j]);
        }
    }
    let pmat: Vec<B> = exp_int.iter().map(|&e| B::from(e)).collect();
    let av = naive_gemm(&pmat, &v, s, s, dh);
    let wqf = fp8_field(&wq);
    let wof = fp8_field(&wo);
    (n1, q, kt, k, v, pmat, av, wqf, wof)
}

/// GATE (CORRECTNESS, backward): the resident attention-core backward (incl.
/// the softmax VJP `⟨P,grad_P⟩` via gl_rowdot) produces grad_Wq / W' / grad_n1
/// bit-for-bit vs an independent naive reference of the same adjoint chain, its
/// grad_Wq claim VERIFIES, and equals the reference claim.
#[test]
fn resident_attn_backward_bitexact_and_verifies() {
    let dims = AttnDims { n_s_vars: 2, n_model_vars: 2, n_dim_vars: 2, n_q_heads: 1, n_kv_heads: 1 };
    let (s, dm, dh) = (dims.s(), dims.dm(), dims.dh());
    let (n1, q, kt, k, v, pmat, av, wq, wo) = head_saved(dims);
    let saved = HeadFwdSaved { n1_op: &n1, q: &q, kt: &kt, k: &k, v: &v, p: &pmat, av: &av, wq: &wq, wo: &wo };
    let grad_attn: Vec<B> = (0..s * dm).map(|i| B::from((i % 5 + 1) as u64)).collect();
    let eq_f: Vec<E> = (0..dm).map(|i| E::from((i as u64) + 1)).collect();
    let eq_g: Vec<E> = (0..dm).map(|i| E::from((i as u64) + 3)).collect();
    let lr = B::from(3u64);

    let out = resident_attn_block_backward(&grad_attn, &saved, dims, &eq_f, &eq_g, lr, b"attn-bwd-gate");
    let (gwq_ref, wqn_ref, gn1_ref, claim_ref) =
        attn_block_backward_reference(&grad_attn, &saved, dims, &eq_f, &eq_g, lr);

    assert_eq!(out.grad_wq, gwq_ref, "grad_Wq mismatch");
    assert_eq!(out.wq_new, wqn_ref, "Wq master update mismatch");
    assert_eq!(out.grad_n1, gn1_ref, "grad_n1 mismatch");
    assert!(out.verified, "grad_Wq claim must verify");
    assert_eq!(out.rs.claimed_sum, claim_ref, "grad_Wq claim != reference");
    let _ = dh;
}

/// GATE (RESIDENCY LEDGER, backward): H→D is ONLY the one-time saved-activation
/// + weight uploads + eq + challenges (no adjoint re-uploaded), D→H is ONLY the
/// grad_Wq round-polys; the dsoftmax per-row dots are revealed separately.
#[test]
fn resident_attn_backward_ledger_clean() {
    let dims = AttnDims { n_s_vars: 2, n_model_vars: 2, n_dim_vars: 2, n_q_heads: 1, n_kv_heads: 1 };
    let (s, dm, dh) = (dims.s(), dims.dm(), dims.dh());
    let (n1, q, kt, k, v, pmat, av, wq, wo) = head_saved(dims);
    let saved = HeadFwdSaved { n1_op: &n1, q: &q, kt: &kt, k: &k, v: &v, p: &pmat, av: &av, wq: &wq, wo: &wo };
    let grad_attn: Vec<B> = (0..s * dm).map(|i| B::from((i % 5 + 1) as u64)).collect();
    let eq_f: Vec<E> = (0..dm).map(|i| E::from((i as u64) + 1)).collect();
    let eq_g: Vec<E> = (0..dm).map(|i| E::from((i as u64) + 3)).collect();

    let out = resident_attn_block_backward(&grad_attn, &saved, dims, &eq_f, &eq_g, B::from(3u64), b"attn-bwd-ledger");

    // One-time base uploads: grad_attn (s×dm) + n1 (s×dm) + q (s×dh) + kt (dh×s)
    // + k (s×dh) + v (s×dh) + p (s×s) + av (s×dh) + wq (dm×dh) + wo (dh×dm).
    let base_elems =
        s * dm + s * dm + s * dh + dh * s + s * dh + s * dh + s * s + s * dh + dm * dh + dh * dm;
    let expected_h2d =
        base_elems * BASE_ELEM_BYTES + (2 * dm) * EXT_ELEM_BYTES + dims.n_dim_vars * EXT_ELEM_BYTES;
    assert_eq!(out.ledger.h2d_bytes, expected_h2d, "H→D = one-time saved acts/weights + eq + challenges");
    assert_eq!(
        out.ledger.d2h_bytes,
        dims.n_dim_vars * 3 * EXT_ELEM_BYTES,
        "D→H protocol traffic = only grad_Wq round-polys"
    );
    assert!(out.reveal_d2h_bytes > 0, "dsoftmax per-row dots are revealed");
}

// -----------------------------------------------------------------------
// T9 GATE: the FAITHFUL backward against the HOST faithful-GQA witness.
//
// The reference is NOT another naive re-derivation living in this file — a
// re-derivation written from the same mental model reproduces the same blind
// spots (which is exactly what `attn_block_backward_reference` does above).
// It is `stark::attn::faithful_ext::AttnFaithfulGqaBwd`, the adjoint the CPU
// STARK prover has been proving whole-model SGD steps with: written years of
// increments earlier, against the same forward, by a different route (fused
// per-type weights, `Matrix`/`matmul_t` integer engine, per-group loops).
// Both sides are fed the SAME forward witness, so any difference is a
// difference in the ADJOINT, which is what T9 is about.
// -----------------------------------------------------------------------

/// A fused weight type (all heads share ONE pow2 scale, as real Llama does),
/// committed once — the shape `AttnWeights` wants.
struct FusedOwned {
    s: i32,
    fp8: Vec<Vec<Fp8>>,
    mats: Vec<crate::matmul::Matrix<B>>,
    prover: crate::hash_pcs::LigeroProverState<B>,
    c: crate::hash_pcs::LigeroCommitment,
    n_head_vars: usize,
}

fn fused_own(
    pcs: &crate::hash_pcs::LigeroPcs,
    n_heads: usize,
    rows: usize,
    cols: usize,
    n_r: usize,
    n_c: usize,
    rng: &mut impl ark_std::rand::Rng,
) -> FusedOwned {
    use ark_ff::UniformRand;
    use crate::hash_pcs::MultilinearPcs;
    let reals: Vec<Vec<f64>> =
        (0..n_heads).map(|_| (0..rows * cols).map(|_| (f64::rand(rng) - 0.5) * 0.2).collect()).collect();
    let mx = reals.iter().flatten().fold(0.0f64, |a, v| a.max(v.abs()));
    let s = if mx == 0.0 { 0 } else { (crate::mixed::RESCALE_TARGET / mx).log2().floor() as i32 };
    let fp8: Vec<Vec<Fp8>> =
        reals.iter().map(|r| r.iter().map(|v| Fp8::quantize(*v * 2f64.powi(s))).collect()).collect();
    let mats: Vec<crate::matmul::Matrix<B>> =
        fp8.iter().map(|f| Matrix::new(f.iter().map(|q| q.to_field::<B>()).collect(), n_r, n_c)).collect();
    let fused: Vec<B> = mats.iter().flat_map(|m| m.evals.iter().copied()).collect();
    let n_head_vars = (usize::BITS - 1 - n_heads.leading_zeros()) as usize;
    let (prover, c) = MultilinearPcs::<B>::commit(pcs, &fused, n_head_vars + n_r + n_c);
    FusedOwned { s, fp8, mats, prover, c, n_head_vars }
}

/// The per-row RMSNorm rsqrt `rf` the host backward recomputes internally
/// (`stark::attn::faithful_ext:2720-2731`) — the same sanctioned O(seq) host
/// scalar the resident FORWARD already takes as its `r` argument, so it is an
/// INPUT to both sides, not a result either side is trusted to produce.
fn rms_rf(wit: &crate::stark::attn::faithful_ext::AttnFaithfulWitness) -> Vec<B> {
    let (s, dm) = (1usize << wit.n_s_vars, 1usize << wit.n_model_vars);
    let nm = wit.n_model_vars;
    let ms_frac = 2 * wit.rms.in_frac + nm as u32;
    let eps_field: B = crate::wide::fixed_point_to_field(false, 1, ms_frac);
    let inv_n = pow2::<B>(-(nm as i32));
    (0..s)
        .map(|r| {
            let row = &wit.x_evals[r * dm..(r + 1) * dm];
            let ss: B = row.iter().map(|&v| v * v).sum();
            let s_field = ss * inv_n + eps_field;
            let rr = &wit.x_real[r * dm..(r + 1) * dm];
            let s_real = rr.iter().map(|v| v * v).sum::<f64>() / dm as f64 + 1.0 / 2f64.powi(ms_frac as i32);
            let rmv = wit.rms.prove_rsqrt_at(s_field, s_real, ms_frac);
            crate::wide::fixed_point_to_field(false, rmv, wit.rms.r_frac)
        })
        .collect()
}

/// GATE (T9): the resident FAITHFUL GQA attention backward reproduces the HOST
/// faithful-GQA backward witness BIT-EXACTLY — every `grad_Wq`/`grad_Wo` (per
/// q-head), every `grad_Wk`/`grad_Wv` (per kv-group, accumulated over the
/// group's q-heads), the projection-leg adjoints, and `grad_x` — at the four
/// GQA shapes, including `n_kv_heads > 1` with `group > 1` (the shape a wrong
/// K/V accumulation survives at `nkv = 1` but not here).
#[test]
fn resident_attn_bwd_faithful_matches_host_witness() {
    use crate::stark::attn::faithful_ext::{
        forward, AttnFaithfulGqaBwd, AttnFp8Weights, AttnWeights, FusedW, HeadFp8, KvFp8,
    };
    use ark_ff::UniformRand;

    for &(nq, nkv) in &[(2usize, 1usize), (2, 2), (4, 2), (4, 1)] {
        let (n_s_vars, n_model_vars, n_dim_vars) = (1usize, 2usize, 2usize);
        let dims = AttnDims { n_s_vars, n_model_vars, n_dim_vars, n_q_heads: nq, n_kv_heads: nkv };
        let (s, dm, dh) = (dims.s(), dims.dm(), dims.dh());
        let pcs = crate::hash_pcs::LigeroPcs { queries: 40 };
        let mut rng = ark_std::test_rng();

        let x_bf16: Vec<crate::bf16::Bf16> =
            (0..s * dm).map(|_| crate::bf16::Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
        let wq = fused_own(&pcs, nq, dm, dh, n_model_vars, n_dim_vars, &mut rng);
        let wo = fused_own(&pcs, nq, dh, dm, n_dim_vars, n_model_vars, &mut rng);
        let wk = fused_own(&pcs, nkv, dm, dh, n_model_vars, n_dim_vars, &mut rng);
        let wv = fused_own(&pcs, nkv, dm, dh, n_model_vars, n_dim_vars, &mut rng);

        let heads_fp8: Vec<HeadFp8> =
            (0..nq).map(|h| HeadFp8 { wq: &wq.fp8[h], s_wq: wq.s, wo: &wo.fp8[h], s_wo: wo.s }).collect();
        let kv_fp8: Vec<KvFp8> =
            (0..nkv).map(|g| KvFp8 { wk: &wk.fp8[g], s_wk: wk.s, wv: &wv.fp8[g], s_wv: wv.s }).collect();
        let w_fp8 = AttnFp8Weights { heads: &heads_fp8, kv: &kv_fp8 };
        let rope_cfg = RopeConfig::llama_bf16(n_s_vars, n_dim_vars, 0);
        let wit = forward(&x_bf16, &w_fp8, &rope_cfg, n_s_vars, n_model_vars, n_dim_vars, nq, nkv);
        let weights = AttnWeights {
            wq: FusedW { heads: &wq.mats, prover: &wq.prover, c: &wq.c, s: wq.s, n_head_vars: wq.n_head_vars },
            wo: FusedW { heads: &wo.mats, prover: &wo.prover, c: &wo.c, s: wo.s, n_head_vars: wo.n_head_vars },
            wk: FusedW { heads: &wk.mats, prover: &wk.prover, c: &wk.c, s: wk.s, n_head_vars: wk.n_head_vars },
            wv: FusedW { heads: &wv.mats, prover: &wv.prover, c: &wv.c, s: wv.s, n_head_vars: wv.n_head_vars },
        };

        // The incoming gradient on the attention output (s × dm).
        let grad_attn: Vec<B> = (0..s * dm).map(|i| B::from(((i * 7) % 11 + 1) as u64)).collect();
        let host = AttnFaithfulGqaBwd::new(&wit, &weights, &grad_attn);

        // Same forward witness into the resident side (P is the host's
        // NORMALIZED softmax matrix — a FORWARD quantity, saved not derived).
        let n1_op: Vec<B> = wit.n1_op_fp8.iter().map(|q| q.to_field::<B>()).collect();
        let q_h: Vec<Vec<B>> = (0..nq).map(|h| wit.heads[h].q.evals.clone()).collect();
        let p_h: Vec<Vec<B>> = (0..nq).map(|h| host.bw.p[h].evals.clone()).collect();
        let k_g: Vec<Vec<B>> = (0..nkv).map(|g| wit.kv[g].k.evals.clone()).collect();
        let v_g: Vec<Vec<B>> = (0..nkv).map(|g| wit.kv[g].v.evals.clone()).collect();
        let wq_f: Vec<Vec<B>> = (0..nq).map(|h| wq.mats[h].evals.clone()).collect();
        let wo_f: Vec<Vec<B>> = (0..nq).map(|h| wo.mats[h].evals.clone()).collect();
        let wk_f: Vec<Vec<B>> = (0..nkv).map(|g| wk.mats[g].evals.clone()).collect();
        let wv_f: Vec<Vec<B>> = (0..nkv).map(|g| wv.mats[g].evals.clone()).collect();
        let rf = rms_rf(&wit);
        let saved = AttnBwdSaved {
            x: &wit.x_evals,
            rf: &rf,
            n1_op: &n1_op,
            q: &q_h,
            p: &p_h,
            wq: &wq_f,
            wo: &wo_f,
            k: &k_g,
            v: &v_g,
            wk: &wk_f,
            wv: &wv_f,
            s_wq: wq.s,
            s_wo: wo.s,
            s_wk: wk.s,
            s_wv: wv.s,
            s_a_n1: wit.s_a_n1,
            rope_cfg: &rope_cfg,
        };
        let out = resident_attn_block_backward_faithful(&grad_attn, &saved, dims);
        let tag = format!("nq={nq} nkv={nkv}");

        // Projection-leg adjoints first — they localize a failure to the core
        // (RoPE VJP / dsoftmax / GQA accumulation) before the weight side.
        for h in 0..nq {
            assert_eq!(out.grad_q_pre[h], host.bw.grad_q_pre[h].evals, "grad_q_pre head {h} ({tag})");
        }
        for g in 0..nkv {
            assert_eq!(out.grad_k_pre[g], host.bw.grad_k_pre[g].evals, "grad_k_pre group {g} ({tag})");
            assert_eq!(out.grad_v[g], host.bw.grad_v[g].evals, "grad_v group {g} ({tag})");
        }
        // Every weight gradient, all heads / all groups.
        for h in 0..nq {
            assert_eq!(out.grad_wq[h], host.grad_w_q[h], "grad_Wq head {h} ({tag})");
            assert_eq!(out.grad_wo[h], host.grad_w_o[h], "grad_Wo head {h} ({tag})");
        }
        for g in 0..nkv {
            assert_eq!(out.grad_wk[g], host.grad_w_k[g], "grad_Wk group {g} ({tag})");
            assert_eq!(out.grad_wv[g], host.grad_w_v[g], "grad_Wv group {g} ({tag})");
        }
        assert_eq!(out.grad_x, host.bw.grad_x, "grad_x ({tag})");
        assert_eq!(out.grad_wq.len(), nq, "one grad_Wq per q-head ({tag})");
        assert_eq!(out.grad_wk.len(), nkv, "one grad_Wk per kv-group ({tag})");
        assert!(out.reveal_d2h_bytes >= nq * s * BASE_ELEM_BYTES, "one dsoftmax row-dot reveal per head ({tag})");
        let _ = dh;
    }
}

/// The production-dim hook runs end-to-end device-to-device and its `attn`
/// claim verifies — the bench can call it to time the ~63%-of-prove cost.
/// (Sequence length kept tiny here; the bench passes real n_s_vars.)
#[test]
fn resident_attn_block_prod_hook_runs() {
    let out = resident_attn_block(1); // s = 2 for a fast test
    assert!(out.verified, "production-dim hook attn claim must verify");
    assert!(out.reveal_d2h_bytes > 0);
}
