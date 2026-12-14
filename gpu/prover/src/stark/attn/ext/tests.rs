#![cfg(test)]
// TEST-ONLY IMPORTS, and they live HERE rather than in the file's top
// import block: a column-0 `#[cfg(test)]` used to truncate
// `tcb_scan::production_half` to the header and blind every source scan on
// this file. `production_half` no longer truncates, but a test-only import
// at file scope is still the wrong place for one.
use crate::hash_pcs::{MultilinearPcsExt, MultilinearPcsProve};
use super::*;
// §5.6 row 6: the bare verifier is `pub(crate)` in `zkml-reduction`; the
// forgery gates below reach it through its test-only door.
use zkml_reduction::stark::attn::ext::verify_lookup_chained_ext_unbound_for_test as verify_lookup_chained_ext;
use crate::hash_pcs::{LigeroPcs, MultilinearPcs};
use ark_ff::{Field, UniformRand};
use ark_std::test_rng;

/// General per-row RoPE reduction: Y = rope_apply(cfg, X) over a MULTI-ROW X
/// (each row at its own position) reduces a Y-claim to the correct X-claim,
/// and a tampered X eval is rejected.
#[test]
fn gen_rope_reduction_verifies_and_rejects() {
    use crate::rope::{self, RopeConfig};
    let (n_row_vars, n_dim_vars) = (2usize, 2usize); // 4 positions x head_dim 4
    let n_vars = n_row_vars + n_dim_vars;
    let mut rng = test_rng();
    let fld = |x: i64| if x >= 0 { B::from(x as u64) } else { -B::from((-x) as u64) };
    let x = Matrix::new(
        (0..(1usize << n_vars)).map(|_| fld((i64::from(u16::rand(&mut rng) % 9)) - 4)).collect(),
        n_row_vars,
        n_dim_vars,
    );
    let cfg = RopeConfig::llama_bf16(n_row_vars, n_dim_vars, 0);
    let (c_mat, s_mat) = cfg.tables::<B>();
    let y = rope::rope_apply(&cfg, &x);
    let point: Vec<E> = (0..n_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let y_claim = EvalClaim { point: point.clone(), value: eval_base_at_ext(&y.evals, &point) };

    let mut pt = Transcript::new(b"gen-rope");
    let (x_claim, proof) = prove_gen_rope_chained_ext(&x, &c_mat.evals, &s_mat.evals, &y_claim, &mut pt);
    assert_eq!(x_claim.value, eval_base_at_ext(&x.evals, &x_claim.point), "X claim matches the base X MLE");

    let mut vt = Transcript::new(b"gen-rope");
    let out = verify_gen_rope_chained_ext(n_vars, &c_mat.evals, &s_mat.evals, &y_claim, &mut vt, &proof)
        .expect("honest gen-rope verifies");
    assert_eq!((out.point, out.value), (x_claim.point, x_claim.value));

    let mut bad = proof;
    bad.x_final += crate::goldilocks::lift(B::from(1u64));
    let mut vt2 = Transcript::new(b"gen-rope");
    assert!(verify_gen_rope_chained_ext(n_vars, &c_mat.evals, &s_mat.evals, &y_claim, &mut vt2, &bad).is_none());
}

/// #2 integration primitive: N virtual matmuls batched into one sum-check
/// must reduce every instance to its true operand MLE at the (shared-k)
/// point the same way N separate `prove_matmul_virtual_ext` would, and
/// reject a tampered C-claim. All instances share the contraction arity.
#[test]
fn matmul_virtual_batch_reduces_all_instances() {
    let mut rng = test_rng();
    let (a_rv, k_v, b_cv) = (1usize, 3usize, 2usize); // 2×8 · 8×4
    let (a_rows, n_k, b_cols) = (1 << a_rv, 1 << k_v, 1 << b_cv);
    let m = 4usize;
    let mut a_mats = Vec::new();
    let mut b_mats = Vec::new();
    let mut c_claims = Vec::new();
    for _ in 0..m {
        let a = Matrix::new((0..a_rows * n_k).map(|_| B::rand(&mut rng)).collect(), a_rv, k_v);
        let b = Matrix::new((0..n_k * b_cols).map(|_| B::rand(&mut rng)).collect(), k_v, b_cv);
        // C[i][j] = Σ_k A[i][k]·B[k][j], row-major (b_cols cols).
        let mut c = vec![B::zero(); a_rows * b_cols];
        for i in 0..a_rows {
            for j in 0..b_cols {
                c[j + i * b_cols] = (0..n_k).fold(B::zero(), |s, k| s + a.get(i, k) * b.get(k, j));
            }
        }
        let point: Vec<E> = (0..b_cv + a_rv).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
        let value = eval_base_at_ext(&c, &point);
        a_mats.push(a);
        b_mats.push(b);
        c_claims.push(EvalClaim { point, value });
    }
    let instances: Vec<(&Matrix<B>, &Matrix<B>, &EvalClaim<E>)> =
        (0..m).map(|h| (&a_mats[h], &b_mats[h], &c_claims[h])).collect();

    let mut pt = Transcript::new(b"mmv-batch");
    let (claims, proof) = prove_matmul_virtual_batch_ext(&instances, &mut pt);
    for h in 0..m {
        assert_eq!(claims[h].0.value, eval_base_at_ext(&a_mats[h].evals, &claims[h].0.point), "A_{h} claim");
        assert_eq!(claims[h].1.value, eval_base_at_ext(&b_mats[h].evals, &claims[h].1.point), "B_{h} claim");
    }

    let shapes: Vec<(usize, usize, usize)> = (0..m).map(|_| (a_rv, k_v, b_cv)).collect();
    let mut vt = Transcript::new(b"mmv-batch");
    let out = verify_matmul_virtual_batch_ext(&shapes, &c_claims, &mut vt, &proof).expect("batched verify");
    for h in 0..m {
        assert_eq!((out[h].0.point.clone(), out[h].0.value), (claims[h].0.point.clone(), claims[h].0.value));
        assert_eq!((out[h].1.point.clone(), out[h].1.value), (claims[h].1.point.clone(), claims[h].1.value));
    }

    // Tampered C-claim → reject.
    let mut bad = c_claims.clone();
    bad[2].value += E::one();
    let mut vt2 = Transcript::new(b"mmv-batch");
    assert!(verify_matmul_virtual_batch_ext(&shapes, &bad, &mut vt2, &proof).is_none());
}

/// GPU-FREE gate for the ZKML_GPU_RESIDENT fused seam's Fiat–Shamir contract.
/// `gpu_ntt::restrict2_batched_prove_ext_gpu` must absorb the per-instance
/// claimed sums before squeezing α (the claims-binding fix), but its restricted
/// operands are device-resident and never reach the host, so it cannot
/// recompute them the way `prove_batch_instances_ext` does — it takes the
/// caller's incoming C-claim VALUES instead. This pins the two facts that makes
/// legitimate:
///   1. `Σ_x f_h(x)·g_h(x) == c_claim_h.value` EXACTLY (the restriction
///      identity `Σ_x f·g = Σ_{i,j} eq_i·eq_j·C[i][j] = C̃(point)`), so the
///      absorbed bytes are the same on both paths — and they are also exactly
///      what `verify_matmul_virtual_batch_ext` absorbs;
///   2. feeding those values to the seam's transcript model therefore
///      reproduces the CPU `prove_batch_instances_ext` proof bit-for-bit from
///      the same bare transcript.
/// The hardware twin is `gpu_ntt::tests::restrict2_batched_prove_ext_gpu_matches_cpu`.
#[test]
fn resident_seam_claimed_sums_are_the_restricted_inner_products() {
    let mut rng = test_rng();
    let (a_rv, k_v, b_cv) = (2usize, 3usize, 1usize); // 4×8 · 8×2
    let (a_rows, n_k, b_cols) = (1 << a_rv, 1 << k_v, 1 << b_cv);
    let m = 3usize;
    let (mut a_mats, mut b_mats, mut c_claims) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..m {
        let a = Matrix::new((0..a_rows * n_k).map(|_| B::rand(&mut rng)).collect(), a_rv, k_v);
        let b = Matrix::new((0..n_k * b_cols).map(|_| B::rand(&mut rng)).collect(), k_v, b_cv);
        let mut c = vec![B::zero(); a_rows * b_cols];
        for i in 0..a_rows {
            for j in 0..b_cols {
                c[j + i * b_cols] = (0..n_k).fold(B::zero(), |s, k| s + a.get(i, k) * b.get(k, j));
            }
        }
        let point: Vec<E> = (0..b_cv + a_rv).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
        let value = eval_base_at_ext(&c, &point);
        a_mats.push(a);
        b_mats.push(b);
        c_claims.push(EvalClaim { point, value });
    }

    // The seam's operand geometry, exactly as prove_matmul_virtual_batch_ext
    // builds it (transcript-free), restricted on the CPU here.
    let (mut fs, mut gs) = (Vec::new(), Vec::new());
    for h in 0..m {
        let (r_j, r_i) = c_claims[h].point.split_at(b_cv);
        fs.push(sumcheck_ext::restrict_base_by_ext(&a_mats[h].evals, &eq_weights_ext(r_i), a_rows, n_k, true));
        gs.push(sumcheck_ext::restrict_base_by_ext(&b_mats[h].evals, &eq_weights_ext(r_j), n_k, b_cols, false));
    }

    // 1. the values the driver absorbs ARE the sum-check's claimed sums.
    for h in 0..m {
        let inner = (0..n_k).fold(E::zero(), |s, x| s + fs[h][x] * gs[h][x]);
        assert_eq!(inner, c_claims[h].value, "Σ f_{h}·g_{h} must equal the C claim value");
    }

    // 2. so the seam's transcript model == the CPU prover, from a bare transcript.
    let sums: Vec<E> = c_claims.iter().map(|c| c.value).collect();
    let mut t_seam = Transcript::new(b"resident-seam-fs");
    let (pt_s, rps_s, ff_s, gf_s) =
        crate::gpu_ref_models::restrict2_batched_driver_model(&fs, &gs, &sums, &mut t_seam);
    let mut t_cpu = Transcript::new(b"resident-seam-fs");
    let (pt_c, proof_c) = sumcheck_ext::prove_batch_instances_ext(&fs, &gs, &mut t_cpu);
    assert_eq!(pt_s, pt_c, "seam and CPU prover must share the sum-check point");
    assert_eq!(rps_s, proof_c.round_polys, "seam and CPU prover must share the round polys");
    assert_eq!(ff_s, proof_c.f_finals, "f finals");
    assert_eq!(gf_s, proof_c.g_finals, "g finals");
}

/// Build a small one-head decode attention (1 query, S keys, head_dim d)
/// with a base witness, run the inner spine on EXTENSION challenges, and
/// check the returned (q,kᵀ,v) claims against the base witness MLE at the
/// extension point (what an extension PCS open would certify). `tamper`
/// corrupts the O claim the verifier sees.
fn run(n_dim_vars: usize, n_s_vars: usize, tamper: bool) -> bool {
    let mut rng = test_rng();
    let (d, s) = (1usize << n_dim_vars, 1usize << n_s_vars);
    let half = (n_dim_vars as u32) / 2;

    let ri = |lo: i64, hi: i64, rng: &mut _| -> i64 {
        (lo + (u64::from(u16::rand(rng)) % (hi - lo + 1) as u64) as i64) as i64
    };
    let fld = |x: i64| if x >= 0 { B::from(x as u64) } else { -B::from((-x) as u64) };

    let q_int: Vec<i64> = (0..d).map(|_| ri(-2, 2, &mut rng)).collect();
    let k_int: Vec<i64> = (0..s * d).map(|_| ri(-2, 2, &mut rng)).collect();
    let v_int: Vec<i64> = (0..s * d).map(|_| ri(-2, 2, &mut rng)).collect();

    let scores_int: Vec<i64> = (0..s).map(|j| (0..d).map(|c| q_int[c] * k_int[j * d + c]).sum()).collect();
    let scaled: Vec<B> = scores_int.iter().map(|&sc| fld(sc) * pow2::<B>(-(half as i32))).collect();

    let mut uniq: Vec<i64> = scores_int.clone();
    uniq.sort_unstable();
    uniq.dedup();
    // The exp table is BOUND to the canonical exponential by
    // `verify_softmax_chained_ext`, so this fixture ships the real thing.
    // It used to ship the arbitrary map `sc -> sc.rem_euclid(5) + 1`, which
    // is precisely the freedom the gate
    // `attention_inner_ext_exp_table_must_be_the_exponential` exploits.
    let exp_evals: Vec<B> = crate::stark::layer_ext::canonical_attn_exp(&scaled).expect("canonical exp");
    let exp_of = |sc: i64| exp_evals[scores_int.iter().position(|&x| x == sc).expect("score present")];
    let table = Table {
        inputs: uniq.iter().map(|&sc| fld(sc) * pow2::<B>(-(half as i32))).collect(),
        outputs: uniq.iter().map(|&sc| exp_of(sc)).collect(),
    };
    let sum: B = exp_evals.iter().copied().sum();
    let r = sum.inverse().unwrap();
    let p_evals: Vec<B> = exp_evals.iter().map(|&e| e * r).collect();
    let o_evals: Vec<B> = (0..d)
        .map(|c| (0..s).fold(B::zero(), |acc, j| acc + p_evals[j] * fld(v_int[j * d + c])))
        .collect();

    let q = Matrix::new(q_int.iter().map(|&x| fld(x)).collect(), 0, n_dim_vars);
    let kt_evals: Vec<B> =
        (0..d * s).map(|idx| { let c = idx / s; let j = idx % s; fld(k_int[j * d + c]) }).collect();
    let kt = Matrix::new(kt_evals, n_dim_vars, n_s_vars);
    let v = Matrix::new(v_int.iter().map(|&x| fld(x)).collect(), n_s_vars, n_dim_vars);
    let p = Matrix::new(p_evals.clone(), 0, n_s_vars);

    // Downstream O claim at an EXTENSION point (as it would arrive from a
    // downstream extension-challenge reduction).
    let o_point: Vec<E> = (0..n_dim_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let o_value = eval_base_at_ext(&o_evals, &o_point);
    let o_claim = EvalClaim { point: o_point.clone(), value: o_value };

    let scaled_scores_evals = scaled;
    let wit = AttnInnerWitness {
        q: &q, kt: &kt, v: &v, p: &p, exp_evals: &exp_evals, scaled_scores_evals: &scaled_scores_evals, r, sum,
    };

    let mut pt = Transcript::new(b"stark-attn-inner-ext");
    let ((q_claim, kt_claim, v_claim), proof) =
        prove_attention_inner_ext(&wit, &table, n_dim_vars, n_s_vars, half, &o_claim, &mut pt);

    let verify_o = if tamper {
        EvalClaim { point: o_point, value: o_value + E::one() }
    } else {
        o_claim.clone()
    };
    let mut vt = Transcript::new(b"stark-attn-inner-ext");
    let out = verify_attention_inner_ext(&table, n_dim_vars, n_s_vars, half, &verify_o, &mut vt, &proof);
    if tamper {
        return out.is_none();
    }
    let (q_v, kt_v, v_v) = match out {
        Some(x) => x,
        None => return false,
    };
    // Prover/verifier agree on the reduced claims.
    if (q_v.point.clone(), q_v.value) != (q_claim.point, q_claim.value) {
        return false;
    }
    if (kt_v.point.clone(), kt_v.value) != (kt_claim.point, kt_claim.value) {
        return false;
    }
    if (v_v.point.clone(), v_v.value) != (v_claim.point, v_claim.value) {
        return false;
    }
    // The challenges genuinely live in the extension.
    if q_v.point.iter().all(crate::goldilocks::ext_is_base) {
        return false;
    }
    // Each reduced claim = base witness MLE at the (extension) point — the
    // check an extension PCS open would perform against the committed anchor.
    if eval_base_at_ext(&q.evals, &q_v.point) != q_v.value {
        return false;
    }
    if eval_base_at_ext(&kt.evals, &kt_v.point) != kt_v.value {
        return false;
    }
    if eval_base_at_ext(&v.evals, &v_v.point) != v_v.value {
        return false;
    }
    // The real anchor check: commit each anchor in BASE Goldilocks and open
    // it at its GF(p²) claim point via the extension Ligero open. This is the
    // full commit-nothing story — PCS-free spine, extension anchor opens.
    let pcs = LigeroPcs { queries: 40 };
    let anchors: [(&EvalClaim<E>, &[B], usize); 3] = [
        (&q_v, &q.evals, n_dim_vars),
        (&kt_v, &kt.evals, n_dim_vars + n_s_vars),
        (&v_v, &v.evals, n_s_vars + n_dim_vars),
    ];
    for (claim, evals, nv) in anchors {
        let (prover, comm) = MultilinearPcs::<B>::commit(&pcs, evals, nv);
        let mut ot = Transcript::new(b"stark-attn-ext-anchor");
        let (val, op) = pcs.open_ext(&prover, &claim.point, &mut ot);
        if val != claim.value {
            return false;
        }
        let mut avt = Transcript::new(b"stark-attn-ext-anchor");
        if !pcs.verify_ext(&comm, &claim.point, claim.value, &op, nv, &mut avt) {
            return false;
        }
    }
    true
}

#[test]
fn attention_inner_ext_verifies_and_rejects() {
    assert!(run(2, 3, false), "honest spine verifies on extension challenges");
    assert!(run(2, 3, true), "tampered O claim rejected");
}

/// Outcome of one inner-spine run: did the whole argument (reduction +
/// anchor opens against the TRUE committed q/Kᵀ/V) accept, and what softmax
/// numerators / attention output did it prove?
struct SoftmaxRun {
    accepted: bool,
    exp: Vec<B>,
    o: Vec<B>,
}

/// One inner-spine run over a FIXED committed witness (q, Kᵀ, V identical in
/// both branches), with the softmax exp table either the canonical
/// exponential or a forgery.
///
/// The forged branch is fully self-consistent: `exp`, `Σexp`, `r`, `P` and
/// the output `O` the reduction is run against are ALL rebuilt from the fake
/// table, so nothing downstream is inconsistent — which is exactly why an
/// unbound table is a forgery and not a broken proof. The table itself is
/// assembled here by hand (dedupe + gather), deliberately NOT through
/// `stark::layer_ext::canonical_attn_exp_table`, so the gate never routes
/// through the prover's own constructor.
fn softmax_table_run(forge: bool) -> SoftmaxRun {
    use ark_ff::PrimeField as _;
    let mut rng = test_rng();
    let (n_dim_vars, n_s_vars) = (2usize, 3usize);
    let (d, s) = (1usize << n_dim_vars, 1usize << n_s_vars);
    let half = (n_dim_vars as u32) / 2;
    let ri = |lo: i64, hi: i64, rng: &mut _| -> i64 {
        (lo + (u64::from(u16::rand(rng)) % (hi - lo + 1) as u64) as i64) as i64
    };
    let fld = |x: i64| if x >= 0 { B::from(x as u64) } else { -B::from((-x) as u64) };

    let q_int: Vec<i64> = (0..d).map(|_| ri(-2, 2, &mut rng)).collect();
    let k_int: Vec<i64> = (0..s * d).map(|_| ri(-2, 2, &mut rng)).collect();
    let v_int: Vec<i64> = (0..s * d).map(|_| ri(-2, 2, &mut rng)).collect();
    let scores_int: Vec<i64> = (0..s).map(|j| (0..d).map(|c| q_int[c] * k_int[j * d + c]).sum()).collect();
    let scaled: Vec<B> = scores_int.iter().map(|&sc| fld(sc) * pow2::<B>(-(half as i32))).collect();

    // Honest = the canonical exponential. Forged = ALL the attention mass on
    // the LOWEST-scoring key (an inverted softmax): weight 2^20 there, 0
    // everywhere else. Both are functions of the score VALUE, so they stay
    // well defined on a table with deduped inputs.
    let min_sc = *scores_int.iter().min().expect("non-empty");
    let exp_evals: Vec<B> = if forge {
        scores_int.iter().map(|&sc| if sc == min_sc { B::from(1u64 << 20) } else { B::zero() }).collect()
    } else {
        crate::stark::layer_ext::canonical_attn_exp(&scaled).expect("canonical exp")
    };

    let mut order: Vec<usize> = (0..s).collect();
    order.sort_by(|&a, &b| scaled[a].into_bigint().cmp(&scaled[b].into_bigint()));
    let (mut inputs, mut outputs) = (Vec::<B>::new(), Vec::<B>::new());
    for &i in &order {
        if inputs.last() != Some(&scaled[i]) {
            inputs.push(scaled[i]);
            outputs.push(exp_evals[i]);
        }
    }
    let table = Table { inputs, outputs };

    let sum: B = exp_evals.iter().copied().sum();
    let r = sum.inverse().expect("Σexp invertible");
    let p_evals: Vec<B> = exp_evals.iter().map(|&e| e * r).collect();
    let o_evals: Vec<B> =
        (0..d).map(|c| (0..s).fold(B::zero(), |acc, j| acc + p_evals[j] * fld(v_int[j * d + c]))).collect();

    let q = Matrix::new(q_int.iter().map(|&x| fld(x)).collect(), 0, n_dim_vars);
    let kt_evals: Vec<B> =
        (0..d * s).map(|idx| { let c = idx / s; let j = idx % s; fld(k_int[j * d + c]) }).collect();
    let kt = Matrix::new(kt_evals, n_dim_vars, n_s_vars);
    let v = Matrix::new(v_int.iter().map(|&x| fld(x)).collect(), n_s_vars, n_dim_vars);
    let p = Matrix::new(p_evals, 0, n_s_vars);

    let o_point: Vec<E> = (0..n_dim_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let o_value = eval_base_at_ext(&o_evals, &o_point);
    let o_claim = EvalClaim { point: o_point, value: o_value };

    let wit = AttnInnerWitness {
        q: &q, kt: &kt, v: &v, p: &p, exp_evals: &exp_evals, scaled_scores_evals: &scaled, r, sum,
    };
    let mut pt = Transcript::new(b"stark-attn-inner-ext");
    let ((_q_c, _kt_c, _v_c), proof) =
        prove_attention_inner_ext(&wit, &table, n_dim_vars, n_s_vars, half, &o_claim, &mut pt);
    let mut vt = Transcript::new(b"stark-attn-inner-ext");
    let out = verify_attention_inner_ext(&table, n_dim_vars, n_s_vars, half, &o_claim, &mut vt, &proof);

    // The anchors are the HONEST q/Kᵀ/V, committed in base and opened at the
    // returned GF(p²) points: the forgery changes nothing the prover is
    // committed to, only the softmax it is trusted on.
    let accepted = match out {
        None => false,
        Some((q_v, kt_v, v_v)) => {
            let pcs = LigeroPcs { queries: 40 };
            let anchors: [(&EvalClaim<E>, &[B], usize); 3] = [
                (&q_v, &q.evals, n_dim_vars),
                (&kt_v, &kt.evals, n_dim_vars + n_s_vars),
                (&v_v, &v.evals, n_s_vars + n_dim_vars),
            ];
            anchors.iter().all(|(claim, evals, nv)| {
                let (prover, comm) = MultilinearPcs::<B>::commit(&pcs, evals, *nv);
                let mut ot = Transcript::new(b"stark-attn-ext-anchor");
                let (val, op) = pcs.open_ext(&prover, &claim.point, &mut ot);
                let mut avt = Transcript::new(b"stark-attn-ext-anchor");
                val == claim.value && pcs.verify_ext(&comm, &claim.point, claim.value, &op, *nv, &mut avt)
            })
        }
    };
    SoftmaxRun { accepted, exp: exp_evals, o: o_evals }
}

/// GATE. The attention exp table on THIS spine
/// (`verify_softmax_chained_ext`, reached from `stark_block_ext`) is
/// prover-supplied, and until the `canonical_attn_exp` recompute nothing
/// forced `outputs = exp(inputs)`: every other check — the `Σexp` sum-check,
/// the reciprocal identity `r·Σexp = 1`, the two-point batch, the perm
/// reveal — is satisfied by WHATEVER table it is, because they are all
/// recomputed from that same table.
///
/// Executed 2026-07-27 against the pre-fix verifier: ACCEPTED. Sibling of
/// `stark::layer_ext`'s `attn_half_ext_exp_table_must_be_the_exponential`,
/// which is the same forgery on the other attention path.
#[test]
fn attention_inner_ext_exp_table_must_be_the_exponential() {
    let honest = softmax_table_run(false);
    let forged = softmax_table_run(true);

    // The honest run is the control: the fixture must be provable at all.
    assert!(honest.accepted, "honest canonical-exp run must verify");
    // PAYLOAD: the forgery is not a no-op — different softmax numerators AND
    // a different proven attention output.
    assert_ne!(honest.exp, forged.exp, "forged exp table must differ from the exponential");
    assert_ne!(honest.o, forged.o, "the inverted softmax must change the attention output");

    assert!(
        !forged.accepted,
        "verify_softmax_chained_ext accepted an exp table that is not the exponential — \
         the softmax is unconstrained and the prover picks the attention weights"
    );
}

#[test]
fn matmul_virtual_ext_reduces_both_operands() {
    let mut rng = test_rng();
    let (la, lk, lb) = (2usize, 3usize, 2usize);
    let a = Matrix::new((0..1 << (la + lk)).map(|_| B::rand(&mut rng)).collect(), la, lk);
    let b = Matrix::new((0..1 << (lk + lb)).map(|_| B::rand(&mut rng)).collect(), lk, lb);
    let c = crate::matmul::matmul(&a, &b);
    let point: Vec<E> = (0..la + lb).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let value = sumcheck_ext::eval_base_at_ext(&c.evals, &point);
    let claim = EvalClaim { point, value };

    let mut pt = Transcript::new(b"mmv-ext");
    let (a_claim, b_claim, proof) = prove_matmul_virtual_ext(&a, &b, &claim, &mut pt);
    let mut vt = Transcript::new(b"mmv-ext");
    let (a_v, b_v) = verify_matmul_virtual_ext(la, lk, lb, &claim, &mut vt, &proof).expect("verify");
    assert_eq!(eval_base_at_ext(&a.evals, &a_v.point), a_v.value);
    assert_eq!(eval_base_at_ext(&b.evals, &b_v.point), b_v.value);
    assert_eq!((a_v.value, b_v.value), (a_claim.value, b_claim.value));
}

#[test]
fn batch_two_ext_fuses_claims() {
    let mut rng = test_rng();
    let n = 4;
    let f: Vec<B> = (0..1 << n).map(|_| B::rand(&mut rng)).collect();
    let p1: Vec<E> = (0..n).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let p2: Vec<E> = (0..n).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let y1 = eval_base_at_ext(&f, &p1);
    let y2 = eval_base_at_ext(&f, &p2);
    let mut pt = Transcript::new(b"b2-ext");
    let (claim, proof) = prove_batch_two_ext(&f, n, &p1, y1, &p2, y2, &mut pt);
    let mut vt = Transcript::new(b"b2-ext");
    let claim_v = verify_batch_two_ext(n, &p1, y1, &p2, y2, &mut vt, &proof).expect("verify");
    assert_eq!(eval_base_at_ext(&f, &claim_v.point), claim_v.value);
    assert_eq!(claim.value, claim_v.value);
    let mut vt2 = Transcript::new(b"b2-ext");
    assert!(verify_batch_two_ext(n, &p1, y1, &p2, y2 + E::one(), &mut vt2, &proof).is_none());
}

/// Batched two-claim fusion over m instances (lever #5): one sum-check walk
/// reduces every instance's two claims to its f_h(point). Verifies, the reduced
/// claims equal the true evaluations, and tampering a target or a returned
/// final is rejected (the public-w pinning + batched product check).
#[test]
fn batch_two_multi_ext_fuses_all_instances() {
    let mut rng = test_rng();
    let (m, n) = (6usize, 5usize);
    let fs: Vec<Vec<B>> = (0..m).map(|_| (0..1 << n).map(|_| B::rand(&mut rng)).collect()).collect();
    let p1s: Vec<Vec<E>> = (0..m).map(|_| (0..n).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect()).collect();
    let p2s: Vec<Vec<E>> = (0..m).map(|_| (0..n).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect()).collect();
    let y1s: Vec<E> = (0..m).map(|h| eval_base_at_ext(&fs[h], &p1s[h])).collect();
    let y2s: Vec<E> = (0..m).map(|h| eval_base_at_ext(&fs[h], &p2s[h])).collect();
    let f_refs: Vec<&[B]> = fs.iter().map(|f| f.as_slice()).collect();
    let claims: Vec<((&[E], E), (&[E], E))> =
        (0..m).map(|h| ((p1s[h].as_slice(), y1s[h]), (p2s[h].as_slice(), y2s[h]))).collect();

    let mut pt = Transcript::new(b"b2-multi");
    let (out, proof) = prove_batch_two_multi_ext(&f_refs, n, &claims, &mut pt);
    let mut vt = Transcript::new(b"b2-multi");
    let out_v = verify_batch_two_multi_ext(n, &claims, &mut vt, &proof).expect("verify");
    assert_eq!(out_v.len(), m);
    for h in 0..m {
        assert_eq!(out[h].value, out_v[h].value);
        // Every instance reduced to the true f_h at the shared point.
        assert_eq!(out_v[h].value, eval_base_at_ext(&fs[h], &out_v[h].point), "instance {h}");
        // Shared point across all instances (one walk).
        assert_eq!(out_v[h].point, out_v[0].point, "instance {h} shares the point");
    }
    // Tamper one instance's target → reject.
    let mut bad_claims = claims.clone();
    bad_claims[2] = ((p1s[2].as_slice(), y1s[2] + E::one()), (p2s[2].as_slice(), y2s[2]));
    let mut vt2 = Transcript::new(b"b2-multi");
    assert!(verify_batch_two_multi_ext(n, &bad_claims, &mut vt2, &proof).is_none(), "tampered target rejected");
    // Tamper a returned g_final (the reduced claim) → the product/pin check fails.
    let mut bad_proof = proof.clone();
    bad_proof.batch.g_finals[1] += E::one();
    let mut vt3 = Transcript::new(b"b2-multi");
    assert!(verify_batch_two_multi_ext(n, &claims, &mut vt3, &bad_proof).is_none(), "tampered final rejected");
}

/// The general fusion primitive: `m` instances with DIFFERENT claim counts
/// (1, 2, 3, 4) all reduced through one walk. Honest verify, true reduced
/// evaluations, one shared point, and both tamper directions rejected.
#[test]
fn batch_n_multi_ext_fuses_instances_with_ragged_claim_counts() {
    let mut rng = test_rng();
    let n = 5usize;
    let counts = [1usize, 2, 3, 4];
    let m = counts.len();
    let fs: Vec<Vec<B>> = (0..m).map(|_| (0..1 << n).map(|_| B::rand(&mut rng)).collect()).collect();
    let per: Vec<Vec<EvalClaim<E>>> = (0..m)
        .map(|h| {
            (0..counts[h])
                .map(|_| {
                    let p: Vec<E> = (0..n).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
                    let v = eval_base_at_ext(&fs[h], &p);
                    EvalClaim { point: p, value: v }
                })
                .collect()
        })
        .collect();
    let f_refs: Vec<&[B]> = fs.iter().map(|f| f.as_slice()).collect();
    let claims: Vec<&[EvalClaim<E>]> = per.iter().map(|c| c.as_slice()).collect();

    // PER-THREAD counters, not the process-global ones: `cargo test` runs
    // tests in parallel by default, and any concurrently-running test that
    // proves something adds to the globals mid-measurement.
    let (walks0, _) = crate::profile::claim_batch_totals_thread();
    let mut pt = Transcript::new(b"bn-multi");
    let (out, proof) = prove_batch_n_multi_ext(&f_refs, n, &claims, &mut pt);
    let (walks1, _) = crate::profile::claim_batch_totals_thread();
    assert_eq!(walks1 - walks0, 1, "all {m} instances share ONE claim-plumbing walk");

    let mut vt = Transcript::new(b"bn-multi");
    let out_v = verify_batch_n_multi_ext(n, &claims, &mut vt, &proof).expect("verify");
    assert_eq!(out_v.len(), m);
    for h in 0..m {
        assert_eq!(out[h].value, out_v[h].value);
        assert_eq!(out_v[h].value, eval_base_at_ext(&fs[h], &out_v[h].point), "instance {h} true eval");
        assert_eq!(out_v[h].point, out_v[0].point, "instance {h} shares the point");
    }
    // Tamper one claim value → reject.
    let mut bad = per.clone();
    bad[2][1].value += E::one();
    let bad_refs: Vec<&[EvalClaim<E>]> = bad.iter().map(|c| c.as_slice()).collect();
    let mut vt2 = Transcript::new(b"bn-multi");
    assert!(verify_batch_n_multi_ext(n, &bad_refs, &mut vt2, &proof).is_none(), "tampered claim rejected");
    // Tamper a reduced final → the public-w pin / product check fails.
    let mut bad_proof = proof.clone();
    bad_proof.batch.g_finals[0] += E::one();
    let mut vt3 = Transcript::new(b"bn-multi");
    assert!(verify_batch_n_multi_ext(n, &claims, &mut vt3, &bad_proof).is_none(), "tampered final rejected");
}

/// FS-ORDERING GATE for the new fusion primitive — this repo's standing
/// defect class (see the fs-ordering history and the batch-RLC fixes).
///
/// `prove_batch_n_multi_ext` absorbs an instance's WHOLE claim list before
/// squeezing that instance's `α`. Were `α` squeezed first, the RLC target
/// `Σ_j α^j·y_j` would be ONE linear equation in the claim values, and a
/// prover that reads `α` off the transcript can shift value between two
/// claims for free — `y_0' = y_0 + α·δ`, `y_1' = y_1 − δ` — leaving the
/// target BIT-IDENTICAL and the `w` polynomial untouched (the points do not
/// move), so a challenge-first verifier would accept a pair of claims that
/// are both false. We build exactly that forgery against the honest `α`,
/// assert it really does preserve the target, and require rejection.
#[test]
fn batch_n_multi_claim_swap_after_the_challenge_is_rejected() {
    let mut rng = test_rng();
    let n = 4usize;
    let f: Vec<B> = (0..1 << n).map(|_| B::rand(&mut rng)).collect();
    let pts: Vec<Vec<E>> = (0..2)
        .map(|_| (0..n).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect())
        .collect();
    let honest: Vec<EvalClaim<E>> =
        pts.iter().map(|p| EvalClaim { point: p.clone(), value: eval_base_at_ext(&f, p) }).collect();
    let f_refs: Vec<&[B]> = vec![f.as_slice()];
    let claims: Vec<&[EvalClaim<E>]> = vec![honest.as_slice()];

    let mut pt = Transcript::new(b"bn-multi-fs");
    let (_out, proof) = prove_batch_n_multi_ext(&f_refs, n, &claims, &mut pt);

    // Replay the prover's FS prefix to recover the HONEST α it used.
    let mut replay = Transcript::new(b"bn-multi-fs");
    absorb_eval_claims(&mut replay, &honest);
    let alpha = challenge_goldilocks2(&mut replay);

    // The forgery: move δ between the two claims, target-preserving under α.
    let delta = crate::test_ext::ext(B::from(7u64), B::from(11u64));
    let forged = vec![
        EvalClaim { point: pts[0].clone(), value: honest[0].value + alpha * delta },
        EvalClaim { point: pts[1].clone(), value: honest[1].value - delta },
    ];
    assert_ne!(forged[0].value, honest[0].value, "the forgery must actually lie");
    assert_ne!(forged[1].value, honest[1].value, "the forgery must actually lie");
    assert_eq!(
        forged[0].value + alpha * forged[1].value,
        honest[0].value + alpha * honest[1].value,
        "the attack is real: under a challenge-FIRST protocol this target is unchanged, \
         so the sum-check and the public-w pin would both pass on two FALSE claims"
    );

    // Absorb-first makes α a function of the claims, so the forgery misses.
    let forged_refs: Vec<&[EvalClaim<E>]> = vec![forged.as_slice()];
    let mut vt = Transcript::new(b"bn-multi-fs");
    assert!(
        verify_batch_n_multi_ext(n, &forged_refs, &mut vt, &proof).is_none(),
        "target-preserving claim swap after the challenge MUST be rejected"
    );

    // Reordering the same two claims also moves α (the absorb is ordered).
    let swapped = vec![honest[1].clone(), honest[0].clone()];
    let swapped_refs: Vec<&[EvalClaim<E>]> = vec![swapped.as_slice()];
    let mut vt2 = Transcript::new(b"bn-multi-fs");
    assert!(
        verify_batch_n_multi_ext(n, &swapped_refs, &mut vt2, &proof).is_none(),
        "claim reordering must be rejected"
    );
}

/// RED-TEAM GATE — the multi-instance walk's EMITTED finals must be bound.
///
/// Found by adversarial review of this lever. A single-instance claim batch
/// pins its output uniquely (`expected == w(point)·f_final`, `w` public). A
/// multi-instance walk does not: `verify_batch_instances_ext` checks only
/// `Σ_h α^h·f_h·g_h == expected`, and with every public `f_h` pinned that is
/// still ONE equation in `m` unknown `g_h`. So an honest proof can be
/// perturbed by `g_0 += δ`, `g_1 -= δ·f_0/(α·f_1)` and the walk still
/// verifies while BOTH emitted claims are false.
///
/// This test executes exactly that perturbation. It asserts the two things
/// that are actually true and that matter:
///
/// 1. the walk itself still accepts (so nobody mistakes the reduction for
///    something that pins its outputs — it does not, and cannot: the
///    outputs are new CLAIMS, discharged downstream), and
/// 2. the perturbation is NOT transcript-invisible — the transcript state
///    after verification differs, so every downstream challenge is
///    re-randomised.
///
/// (2) is the property `absorb_batch_finals` exists to provide. Without it
/// a prover could hold the whole remaining proof's challenges fixed and
/// SOLVE for a cancelling δ, which is this repo's Fiat–Shamir defect class.
#[test]
fn batch_n_multi_emitted_finals_are_transcript_bound() {
    let mut rng = test_rng();
    let n = 4usize;
    let m = 2usize;
    let fs: Vec<Vec<B>> = (0..m).map(|_| (0..1 << n).map(|_| B::rand(&mut rng)).collect()).collect();
    let per: Vec<Vec<EvalClaim<E>>> = (0..m)
        .map(|h| {
            (0..2)
                .map(|_| {
                    let p: Vec<E> = (0..n).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
                    let v = eval_base_at_ext(&fs[h], &p);
                    EvalClaim { point: p, value: v }
                })
                .collect()
        })
        .collect();
    let f_refs: Vec<&[B]> = fs.iter().map(|f| f.as_slice()).collect();
    let claims: Vec<&[EvalClaim<E>]> = per.iter().map(|c| c.as_slice()).collect();

    let mut pt = Transcript::new(b"bnm-bind");
    let (_out, proof) = prove_batch_n_multi_ext(&f_refs, n, &claims, &mut pt);

    // Honest verification, and the transcript state it leaves behind.
    let mut vt = Transcript::new(b"bnm-bind");
    let honest = verify_batch_n_multi_ext(n, &claims, &mut vt, &proof).expect("honest verifies");
    let honest_next = challenge_goldilocks2(&mut vt);

    // Recover the cross-instance β the batched walk used, by replaying the
    // verifier's prefix: the per-instance αs, then the claimed sums, then β.
    let mut replay = Transcript::new(b"bnm-bind");
    let mut targets = Vec::with_capacity(m);
    for cs in &claims {
        absorb_eval_claims(&mut replay, cs);
        let alpha = challenge_goldilocks2(&mut replay);
        let mut power = E::one();
        let mut target = E::zero();
        for c in cs.iter() {
            target += power * c.value;
            power *= alpha;
        }
        targets.push(target);
    }
    for v in &targets {
        replay.absorb_field_elements(&crate::goldilocks::ext_coords(&v));
    }
    let beta = challenge_goldilocks2(&mut replay);

    // The shift: move δ from instance 0 to instance 1, target-preserving
    // under β·f₁ so `Σ_h β^h·f_h·g_h` is bit-identical.
    let delta = crate::test_ext::ext(B::from(5u64), B::from(3u64));
    let mut shifted = proof.clone();
    shifted.batch.g_finals[0] += delta;
    shifted.batch.g_finals[1] -=
        delta * proof.batch.f_finals[0] * (beta * proof.batch.f_finals[1]).inverse().unwrap();

    let mut vt2 = Transcript::new(b"bnm-bind");
    let shifted_out = verify_batch_n_multi_ext(n, &claims, &mut vt2, &shifted)
        .expect("the shift preserves the walk's own equation — it is the DOWNSTREAM that must catch it");
    let shifted_next = challenge_goldilocks2(&mut vt2);

    // The emitted claims really are false now — this is a live attack, not a
    // no-op perturbation.
    assert_ne!(shifted_out[0].value, honest[0].value, "instance 0 claim was shifted");
    assert_ne!(shifted_out[1].value, honest[1].value, "instance 1 claim was shifted");
    assert_ne!(
        shifted_out[0].value,
        eval_base_at_ext(&fs[0], &shifted_out[0].point),
        "instance 0's emitted claim is FALSE"
    );

    // …and the walk BINDS them, so the whole downstream transcript diverges.
    assert_ne!(
        honest_next, shifted_next,
        "the emitted finals are NOT transcript-bound: a value shift between instances leaves \
         every downstream challenge byte-identical, so a prover can hold the rest of the proof \
         fixed and solve for a cancelling delta. Restore `absorb_batch_finals`."
    );
}

/// Static twin of the gate above: the absorb must LEXICALLY precede the
/// squeeze in `prove_batch_n_multi_ext`'s body. An executed attack only
/// proves today's code is safe; this one fails the moment someone hoists
/// the challenge out of the per-instance loop as an "optimisation".
/// **§5.6 ROW 6 — the door is CLOSED, not just labelled.**
///
/// `verify_lookup_chained_ext`'s header has said "UNSOUND FOR A
/// PROVER-SUPPLIED TABLE" since 2026-07-26 and delegated the entire
/// precondition to the caller in prose. Row 1 of the same class
/// (`verify_wide_exp_matrix_given_exp_ext`) was closed by taking the symbol
/// off the crate boundary; the identical remedy was never applied here, and
/// the executed payload is an all-zero `silu'` table that verifies with
/// `grad_Wgate` silently zero.
///
/// The COMPILER is the real gate — a fourth caller outside `zkml-reduction`
/// no longer resolves. This test is the anti-regression on someone widening
/// it back, and it reads the source textually for the same reason
/// `batch_n_multi_absorbs_claims_before_squeezing_alpha` does.
#[test]
fn the_unbound_lookup_verifier_is_not_on_the_crate_boundary() {
    const VSRC: &str = include_str!("../../../../../verifier/zkml-reduction/src/stark/attn/ext.rs");
    assert!(
        VSRC.contains("pub(crate) fn verify_lookup_chained_ext("),
        "the bare lookup verifier must stay `pub(crate)` — its precondition is prose, \
         so a caller outside the crate must be a COMPILE error and not a review one"
    );
    assert!(
        !VSRC.contains("\npub fn verify_lookup_chained_ext("),
        "…and must not also be re-declared `pub`"
    );
    // The test-only door is what keeps the forgery gates in this file
    // executable, and it must stay behind the feature, never plain `pub`.
    let door = VSRC
        .find("pub fn verify_lookup_chained_ext_unbound_for_test(")
        .expect("the test-only door must exist — the forgery gates run through it");
    assert!(
        VSRC[..door].ends_with("#[cfg(any(test, feature = \"test-support\"))]\n"),
        "the door must be immediately behind `test-support`, which only zkml-proto's \
         [dev-dependencies] enables"
    );
}

#[test]
fn batch_n_multi_absorbs_claims_before_squeezing_alpha() {
    // The PROVER half is in this file; the VERIFIER half crossed into
    // `zkml-reduction` with the TCB split, so the gate reads both sources.
    // Reading the moved file textually is the point: this test exists to
    // catch a LEXICAL reordering, and it must keep catching one on either
    // side of the crate boundary.
    const SRC: &str = include_str!("../ext.rs");
    const VSRC: &str = include_str!("../../../../../verifier/zkml-reduction/src/stark/attn/ext.rs");
    let start = SRC.find("pub fn prove_batch_n_multi_ext(").expect("prover must exist");
    let body = &SRC[start..];
    let body = &body[..body.find("/// Fuse N extension eval-claims").expect("function end")];
    let absorb = body.find("absorb_eval_claims(transcript, cs)").expect("claims absorb");
    let squeeze = body.find("challenge_goldilocks2(transcript)").expect("alpha squeeze");
    assert!(
        absorb < squeeze,
        "prove_batch_n_multi_ext squeezes α at byte {squeeze} BEFORE absorbing the claims at \
         byte {absorb}. The RLC target is then one linear equation in the claim values that a \
         prover solves after seeing α — see \
         batch_n_multi_claim_swap_after_the_challenge_is_rejected for the executed forgery."
    );
    // The verifier must mirror it.
    let vstart = VSRC.find("pub fn verify_batch_n_multi_ext(").expect("verifier must exist");
    let vbody = &VSRC[vstart..];
    let vbody = &vbody[..vbody.find("pub fn verify_batch_n_ext(").expect("verifier end")];
    let vabsorb = vbody.find("absorb_eval_claims(transcript, cs)").expect("verifier claims absorb");
    let vsqueeze = vbody.find("challenge_goldilocks2(transcript)").expect("verifier alpha squeeze");
    assert!(vabsorb < vsqueeze, "verify_batch_n_multi_ext must mirror the prover's FS order");
}

// -----------------------------------------------------------------------
// The prover-supplied lookup TABLE (see the module header). Everything in
// this block builds its tables BY HAND — literal alphabets, literal outputs
// — and never calls `resident::mlp::sound::silu_table_for` or any other
// constructor the prover uses. A forged-table gate that compares against a
// reference produced by the code under test proves nothing.
// -----------------------------------------------------------------------

/// Four-symbol alphabet, written out. `values` is a 16-long vector over it.
fn alphabet_and_values() -> (Vec<B>, Vec<B>) {
    let alphabet: Vec<B> = [1u64, 3, 5, 7].iter().map(|&v| B::from(v)).collect();
    // Deliberately NOT in table order, and with repeats — a real gather.
    let pattern = [3usize, 0, 1, 1, 2, 3, 0, 2, 2, 2, 1, 0, 3, 1, 0, 3];
    let values: Vec<B> = pattern.iter().map(|&k| alphabet[k]).collect();
    (alphabet, values)
}

/// The honest SiLU-stand-in table: `spec(v) = v² + 3` over {1,3,5,7}, i.e.
/// {4, 12, 28, 52} — computed by hand, not by any table constructor.
fn honest_forward_table() -> Table<B> {
    Table {
        inputs: [1u64, 3, 5, 7].iter().map(|&v| B::from(v)).collect(),
        outputs: [4u64, 12, 28, 52].iter().map(|&v| B::from(v)).collect(),
    }
}
fn forward_spec(v: B) -> B {
    v * v + B::from(3u64)
}

/// The honest derivative-stand-in table: `spec'(v) = 2v + 5` over {1,3,5,7},
/// i.e. {7, 11, 15, 19} — again by hand.
fn honest_deriv_table() -> Table<B> {
    Table {
        inputs: [1u64, 3, 5, 7].iter().map(|&v| B::from(v)).collect(),
        outputs: [7u64, 11, 15, 19].iter().map(|&v| B::from(v)).collect(),
    }
}
fn deriv_spec(v: B) -> B {
    v + v + B::from(5u64)
}

/// Gather `table[values]` the way the forward's device gather does.
fn gather(values: &[B], table: &Table<B>) -> Vec<B> {
    let perm = lookup::table_perm(values, table);
    perm.iter().map(|&p| table.outputs[p]).collect()
}

/// GATE (the forgery). The auditor's A5, at the primitive the whole class
/// flows through: for each forged table, the prover states the claim its own
/// (lying) gather produces, `verify_lookup_chained_ext` ACCEPTS, and
/// `verify_lookup_chained_spec_ext` REJECTS.
///
/// The two forgeries are the executed ones: the constant-42 "SiLU" that
/// takes the forward MLP half, and the all-zero "SiLU derivative" that makes
/// `grad_Wgate` identically zero and still lets a "proven" SGD step verify.
#[test]
fn a_forged_lookup_table_is_accepted_unsound_and_rejected_with_the_spec() {
    let mut rng = test_rng();
    let n_vars = 4usize;
    let (_alpha, values) = alphabet_and_values();
    assert_eq!(values.len(), 1 << n_vars);

    let cases: Vec<(&str, Table<B>, &dyn Fn(B) -> B, Table<B>)> = vec![
        (
            "constant-42 'SiLU'",
            Table {
                inputs: [1u64, 3, 5, 7].iter().map(|&v| B::from(v)).collect(),
                outputs: vec![B::from(42u64); 4],
            },
            &forward_spec,
            honest_forward_table(),
        ),
        (
            "all-zero 'SiLU derivative'",
            Table {
                inputs: [1u64, 3, 5, 7].iter().map(|&v| B::from(v)).collect(),
                outputs: vec![B::zero(); 4],
            },
            &deriv_spec,
            honest_deriv_table(),
        ),
        (
            "one perturbed derivative entry",
            Table {
                inputs: [1u64, 3, 5, 7].iter().map(|&v| B::from(v)).collect(),
                outputs: [7u64, 11, 16, 19].iter().map(|&v| B::from(v)).collect(),
            },
            &deriv_spec,
            honest_deriv_table(),
        ),
    ];

    for (what, forged, spec, honest) in cases {
        // The table really is a forgery: the vector it gathers differs.
        let forged_out = gather(&values, &forged);
        assert_ne!(forged_out, gather(&values, &honest), "{what}: not actually a forgery");

        // The prover states the claim ITS OWN gather produces — the whole
        // point is that every downstream check is consistent with it.
        let point: Vec<E> = (0..n_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
        let out_claim = EvalClaim { value: eval_base_at_ext(&forged_out, &point), point };
        let mut pt = Transcript::new(b"lookup-spec");
        let (v_claim, proof) = prove_lookup_chained_ext(&values, n_vars, &forged, &out_claim, &mut pt);

        // TODAY: accepted, and it even hands back the true `values` claim,
        // so nothing downstream notices either.
        let mut vt = Transcript::new(b"lookup-spec");
        let unsound = verify_lookup_chained_ext(&out_claim, n_vars, &forged, &mut vt, &proof)
            .unwrap_or_else(|| panic!("{what}: expected the UNSOUND verifier to accept the forgery"));
        assert_eq!((unsound.point, unsound.value), (v_claim.point.clone(), v_claim.value));

        // WITH THE SPEC: rejected.
        let mut vt2 = Transcript::new(b"lookup-spec");
        assert!(
            verify_lookup_chained_spec_ext(&out_claim, n_vars, &forged, spec, &mut vt2, &proof).is_none(),
            "{what}: the spec verifier must reject a table that is not the public map"
        );
        assert!(!check_table_spec(&forged, spec), "{what}: check_table_spec must reject");
        assert!(check_table_spec(&honest, spec), "{what}: the honest table must pass");
    }
}

/// The spec verifier is a DROP-IN: on an honest table it accepts, returns
/// exactly what the old entry point returns (the true `values` MLE), and
/// leaves the transcript in the identical state — so no prover changes.
#[test]
fn the_spec_verifier_is_transcript_identical_on_an_honest_table() {
    let mut rng = test_rng();
    let n_vars = 4usize;
    let (_a, values) = alphabet_and_values();
    for (table, spec) in
        [(honest_forward_table(), &forward_spec as &dyn Fn(B) -> B), (honest_deriv_table(), &deriv_spec)]
    {
        let out = gather(&values, &table);
        let point: Vec<E> = (0..n_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
        let out_claim = EvalClaim { value: eval_base_at_ext(&out, &point), point };
        let mut pt = Transcript::new(b"lookup-spec");
        let (v_claim, proof) = prove_lookup_chained_ext(&values, n_vars, &table, &out_claim, &mut pt);
        assert_eq!(v_claim.value, eval_base_at_ext(&values, &v_claim.point));

        let mut vt_old = Transcript::new(b"lookup-spec");
        let old = verify_lookup_chained_ext(&out_claim, n_vars, &table, &mut vt_old, &proof).expect("old accepts");
        let mut vt_new = Transcript::new(b"lookup-spec");
        let new = verify_lookup_chained_spec_ext(&out_claim, n_vars, &table, spec, &mut vt_new, &proof)
            .expect("spec verifier accepts an honest table");
        assert_eq!((&old.point, old.value), (&new.point, new.value));
        assert_eq!(new.value, eval_base_at_ext(&values, &new.point), "the true values MLE");
        assert_eq!(
            challenge_goldilocks2(&mut vt_old),
            challenge_goldilocks2(&mut vt_new),
            "the table check must absorb nothing"
        );
    }
}

/// A spec-CONSISTENT but malformed table is rejected on well-formedness:
/// duplicate inputs (two indices for one symbol) and a descending alphabet.
/// Both satisfy `outputs[j] == spec(inputs[j])`, so the monotonicity check
/// is the only thing standing between them and acceptance.
#[test]
fn the_spec_verifier_rejects_a_malformed_alphabet() {
    let f = |v: u64| B::from(v * v + 3);
    let dup = Table {
        inputs: [1u64, 3, 3, 5, 7].iter().map(|&v| B::from(v)).collect(),
        outputs: [1u64, 3, 3, 5, 7].iter().map(|&v| f(v)).collect(),
    };
    let desc = Table {
        inputs: [7u64, 5, 3, 1].iter().map(|&v| B::from(v)).collect(),
        outputs: [7u64, 5, 3, 1].iter().map(|&v| f(v)).collect(),
    };
    let ragged = Table {
        inputs: [1u64, 3, 5, 7].iter().map(|&v| B::from(v)).collect(),
        outputs: [1u64, 3, 5].iter().map(|&v| f(v)).collect(),
    };
    let empty = Table::<B> { inputs: vec![], outputs: vec![] };
    for (what, t) in [("duplicate inputs", dup), ("descending", desc), ("ragged", ragged), ("empty", empty)] {
        // Each of these DOES satisfy the pointwise spec where it is defined.
        assert!(!check_table_spec(&t, &forward_spec), "{what} must be rejected as malformed");
    }
}

/// GATE for the secondary hole `lookup.rs`'s post-reveal fix left open: a
/// table that is NOT A FUNCTION. One input row appears twice with two
/// DIFFERENT outputs, so the prover chooses per occurrence which output the
/// gather returns — and because the gathered INPUT vector is the honest one
/// either way, the emitted values-claim is honest at EVERY point, ρ
/// included. The point move is blind to it; strict monotonicity is not.
#[test]
fn a_non_functional_table_two_outputs_for_one_input_is_rejected() {
    let mut rng = test_rng();
    let n_vars = 4usize;
    let (_a, values) = alphabet_and_values();
    // {1, 3, 3, 5, 7} with silu(3) offered as both 12 and 999.
    let non_fn = Table {
        inputs: [1u64, 3, 3, 5, 7].iter().map(|&v| B::from(v)).collect(),
        outputs: [4u64, 12, 999, 28, 52].iter().map(|&v| B::from(v)).collect(),
    };
    // The two gathers a prover can choose between really do differ: index 1
    // for every 3 (what `table_perm` picks) vs index 2 for every 3.
    let perm_lo = lookup::table_perm(&values, &non_fn);
    let out_lo: Vec<B> = perm_lo.iter().map(|&p| non_fn.outputs[p]).collect();
    let out_hi: Vec<B> = perm_lo.iter().map(|&p| non_fn.outputs[if p == 1 { 2 } else { p }]).collect();
    assert_ne!(out_lo, out_hi, "the two outputs must actually be reachable");
    // ...while the INPUT vector, hence the emitted claim at ANY point, is
    // identical for both — which is why ρ cannot separate them.
    let inp_lo: Vec<B> = perm_lo.iter().map(|&p| non_fn.inputs[p]).collect();
    let inp_hi: Vec<B> = perm_lo.iter().map(|&p| non_fn.inputs[if p == 1 { 2 } else { p }]).collect();
    assert_eq!(inp_lo, inp_hi, "the input side is honest either way — the point move is blind");

    assert!(!check_table_spec(&non_fn, &forward_spec), "a non-functional table must be rejected");
    let point: Vec<E> = (0..n_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
    let out_claim = EvalClaim { value: eval_base_at_ext(&out_lo, &point), point };
    let mut pt = Transcript::new(b"lookup-spec");
    let (_c, proof) = prove_lookup_chained_ext(&values, n_vars, &non_fn, &out_claim, &mut pt);
    let mut vt = Transcript::new(b"lookup-spec");
    assert!(
        verify_lookup_chained_ext(&out_claim, n_vars, &non_fn, &mut vt, &proof).is_some(),
        "the post-reveal point alone accepts a non-functional table"
    );
    let mut vt2 = Transcript::new(b"lookup-spec");
    assert!(
        verify_lookup_chained_spec_ext(&out_claim, n_vars, &non_fn, &forward_spec, &mut vt2, &proof).is_none(),
        "the spec verifier must reject a non-functional table"
    );
}

/// A forward table and its backward derivative table must index the SAME
/// alphabet. Each passes its own spec check in isolation, so nothing else
/// catches a derivative table built over a different (here: truncated)
/// alphabet — which lets the prover choose which gate symbols get a
/// derivative at all.
#[test]
fn a_derivative_table_over_a_different_alphabet_is_caught() {
    let fwd = honest_forward_table();
    let deriv_ok = honest_deriv_table();
    let deriv_short = Table {
        inputs: [1u64, 3].iter().map(|&v| B::from(v)).collect(),
        outputs: [7u64, 11].iter().map(|&v| B::from(v)).collect(),
    };
    let deriv_shifted = Table {
        inputs: [1u64, 3, 5, 9].iter().map(|&v| B::from(v)).collect(),
        outputs: [7u64, 11, 15, 23].iter().map(|&v| B::from(v)).collect(),
    };
    // Every one of them is a perfectly valid table on its own terms.
    assert!(check_table_spec(&fwd, &forward_spec));
    for t in [&deriv_ok, &deriv_short, &deriv_shifted] {
        assert!(check_table_spec(t, &deriv_spec), "each derivative table passes its own spec");
    }
    assert!(tables_share_alphabet(&fwd, &deriv_ok));
    assert!(!tables_share_alphabet(&fwd, &deriv_short), "a truncated alphabet must be caught");
    assert!(!tables_share_alphabet(&fwd, &deriv_shifted), "a shifted alphabet must be caught");
}

#[test]
fn sum_virtual_ext_binds_the_sum() {
    let mut rng = test_rng();
    let n = 4;
    let f: Vec<B> = (0..1 << n).map(|_| B::rand(&mut rng)).collect();
    let true_sum: B = f.iter().sum();
    let mut pt = Transcript::new(b"sv-ext");
    let (sum, claim, proof) = prove_sum_virtual_ext(&f, n, &mut pt);
    assert_eq!(sum, true_sum);
    let mut vt = Transcript::new(b"sv-ext");
    let claim_v = verify_sum_virtual_ext(sum, n, &mut vt, &proof).expect("verify");
    assert_eq!(eval_base_at_ext(&f, &claim_v.point), claim_v.value);
    assert_eq!(claim.value, claim_v.value);
    let mut vt2 = Transcript::new(b"sv-ext");
    assert!(verify_sum_virtual_ext(sum + B::one(), n, &mut vt2, &proof).is_none());
}

/// GATE (batchmem-0923): the STREAMED host batching weight is bit-identical to
/// the materialised fold `prove_batch_n_ext` / `prove_batch_n_multi_ext`
/// carried until 2026-09-23 — one `eq` table per claim, all live, folded per
/// index from zero. The reference below IS that old body, verbatim; it exists
/// only to be compared against. `1` and `2` claims are the common sites, `7` is
/// past every fixed-arity shortcut a future edit might add.
#[test]
fn rlc_eq_weights_ext_streams_and_matches_the_materialized_fold() {
    fn materialized_reference(claims: &[EvalClaim<E>], alpha: E, n: usize) -> Vec<E> {
        let eqs: Vec<Vec<E>> = claims.iter().map(|c| eq_weights_ext(&c.point)).collect();
        let mut powers = Vec::with_capacity(claims.len());
        let mut power = E::one();
        for _ in claims {
            powers.push(power);
            power *= alpha;
        }
        (0..n)
            .into_par_iter()
            .map(|j| powers.iter().zip(&eqs).fold(E::zero(), |s, (&p, eq)| s + p * eq[j]))
            .collect()
    }
    let mut rng = test_rng();
    // 2^13 > rayon's split threshold, so the parallel zip is actually split.
    let n_vars = 13usize;
    for n_claims in [1usize, 2, 7] {
        let claims: Vec<EvalClaim<E>> = (0..n_claims)
            .map(|_| EvalClaim {
                point: (0..n_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect(),
                value: E::zero(),
            })
            .collect();
        let alpha = crate::test_ext::ext_draw(|| B::rand(&mut rng));
        assert_eq!(
            rlc_eq_weights_ext(&claims, alpha, 1 << n_vars),
            materialized_reference(&claims, alpha, 1 << n_vars),
            "streamed host weight != the materialised fold ({n_claims} claims)"
        );
    }
}

/// GATE (subeq-0925): the twin `prove_batch_slots_ext`'s doc has asserted since
/// it was written and **nothing checked** — the name was grepped across both
/// crates and the only occurrence was the doc comment claiming it, on a
/// function carrying 44.5 % of the prove wall (#69).
///
/// On a boolean-slot batch the slot prover and the general `prove_batch_n_ext`
/// must agree BYTE FOR BYTE, not merely on a final scalar: the same `w` is
/// reached by scatter instead of by `2^n_vars`-wide `eq` tables, so a `w` that
/// differed anywhere off the reduced point would still leave `f_final` looking
/// plausible. Hence the whole prover output is compared — every round poly,
/// the emitted claim, and the post-call transcript state — and the shared
/// verifier is asked to accept both without being told which ran.
///
/// The claim layout REPEATS EACH PREFIX CONTIGUOUSLY over several slots, which
/// is `committed_wide_exp::fused_col_claims`' shape (it only `resize`s, never
/// reorders) and the input the one-entry prefix cache inside the loop is for.
#[test]
fn the_slot_batch_prover_is_the_general_one_on_a_boolean_batch() {
    let mut rng = test_rng();
    let (n_vars, n_slot_vars) = (7usize, 3usize);
    let f: Vec<B> = (0..1usize << n_vars).map(|_| B::rand(&mut rng)).collect();
    let prefixes: Vec<Vec<E>> = (0..3)
        .map(|_| {
            (0..n_vars - n_slot_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect()
        })
        .collect();
    // (prefix, slot): 4 then 2 then 1 — a run of repeats, a shorter run, a singleton.
    let layout = [(0usize, 0usize), (0, 1), (0, 2), (0, 3), (1, 4), (1, 5), (2, 6)];
    let claims: Vec<EvalClaim<E>> = layout
        .iter()
        .map(|&(p, slot)| {
            let mut point = prefixes[p].clone();
            point.extend(
                (0..n_slot_vars)
                    .map(|j| if (slot >> j) & 1 == 1 { E::one() } else { E::zero() }),
            );
            let value = eval_base_at_ext(&f, &point);
            EvalClaim { point, value }
        })
        .collect();

    let mut t_gen = Transcript::new(b"slot-twin");
    let (c_gen, pf_gen) = prove_batch_n_ext(&f, n_vars, &claims, &mut t_gen);
    let mut t_slot = Transcript::new(b"slot-twin");
    let (c_slot, pf_slot) = prove_batch_slots_ext(&f, n_vars, n_slot_vars, &claims, &mut t_slot);

    assert_eq!(pf_gen.sumcheck.round_polys, pf_slot.sumcheck.round_polys, "round polys differ");
    assert_eq!(pf_gen.f_final, pf_slot.f_final, "f_final differs");
    assert_eq!(c_gen.point, c_slot.point, "emitted point differs");
    assert_eq!(c_gen.value, c_slot.value, "emitted value differs");
    // Same transcript state on exit — a divergence in what was absorbed would
    // otherwise only surface at the next squeeze, far downstream.
    assert_eq!(
        challenge_goldilocks2(&mut t_gen),
        challenge_goldilocks2(&mut t_slot),
        "transcripts diverged"
    );
    // The emitted claim is the honest one, and the shared verifier takes it.
    assert_eq!(c_slot.value, eval_base_at_ext(&f, &c_slot.point), "emitted claim is not f(point)");
    let mut t_v = Transcript::new(b"slot-twin");
    let v = verify_batch_n_core_ext(n_vars, &claims, &pf_slot.sumcheck, pf_slot.f_final, &mut t_v)
        .expect("verifier rejected the slot prover's proof");
    assert_eq!((v.point, v.value), (c_slot.point, c_slot.value), "verifier reduced elsewhere");
}

// ---------------------------------------------------------------------------
// #109 P2 — THE SLOT-COLLAPSED FUSED BATCH (wire v32)
// ---------------------------------------------------------------------------

mod slot_collapse {
    use super::*;
    use zkml_reduction::stark::attn::ext::{slot_collapse, slot_layout};

    fn re(rng: &mut impl ark_std::rand::RngCore) -> E {
        crate::test_ext::ext_draw(|| B::rand(rng))
    }

    /// `ns` columns of `2^n` (fewer than `2^nsv` = zero filler), their fused
    /// message zero-padded to `2^nv`, and a claim list in the wexp shape: some
    /// points with every slot, some with a few — the holes the wire carries.
    /// `base_pt` makes one point's coordinates lifted BASE elements.
    struct Fx {
        n: usize,
        nsv: usize,
        nv: usize,
        cols: Vec<Vec<B>>,
        msg: Vec<B>,
        claims: Vec<EvalClaim<E>>,
    }

    fn fixture(n: usize, nsv: usize, pad: usize, n_cols: usize, seed: u64) -> Fx {
        use ark_std::rand::SeedableRng;
        let rng = &mut ark_std::rand::rngs::StdRng::seed_from_u64(seed);
        let nv = n + nsv + pad;
        let cols: Vec<Vec<B>> =
            (0..n_cols).map(|_| (0..1usize << n).map(|_| B::rand(rng)).collect()).collect();
        let mut msg: Vec<B> = cols.concat();
        msg.resize(1usize << nv, B::zero());
        let ns = 1usize << nsv;
        let slot_sets: Vec<Vec<usize>> = vec![
            (0..ns).collect(),
            vec![ns - 1, 1 % ns],
            vec![0],
            (0..ns).collect(),
            vec![1 % ns, 0, ns - 1],
        ];
        let mut claims = Vec::new();
        for (k, ss) in slot_sets.iter().enumerate() {
            let z: Vec<E> = if k == 2 {
                (0..n).map(|_| lift(B::rand(rng))).collect()
            } else {
                (0..n).map(|_| re(rng)).collect()
            };
            for &s in ss {
                let mut point = z.clone();
                point.extend(zkml_reduction::committed_rowscale::slot_bits(s, nsv));
                point.resize(nv, E::zero());
                let value = eval_base_at_ext(&msg, &point);
                claims.push(EvalClaim { point, value });
            }
        }
        Fx { n, nsv, nv, cols, msg, claims }
    }

    fn col_refs(fx: &Fx) -> Vec<&[B]> {
        fx.cols.iter().map(|c| c.as_slice()).collect()
    }

    /// The PCS opening the caller makes at the emitted point, as an oracle: the
    /// committed multilinear's value there.
    fn opening_holds(fx: &Fx, c: &EvalClaim<E>) -> bool {
        eval_base_at_ext(&fx.msg, &c.point) == c.value
    }

    fn verify(fx: &Fx, claims: &[EvalClaim<E>], extra: &[E], pf: &BatchTwoProofExt) -> Option<EvalClaim<E>> {
        let mut t = Transcript::new(b"slot-collapse");
        verify_batch_slots_collapsed_ext(fx.n, fx.nsv, fx.cols.len(), fx.nv, claims, extra, &pf.sumcheck, pf.f_final, &mut t)
    }

    /// GATE (ii): **the collapsed batch emits a TRUE claim on the SAME fused
    /// multilinear the old batch reduced** — at `r ‖ ρ ‖ 0^pad`, the value
    /// `f̃(r ‖ ρ ‖ 0)` the old batch's final claim would carry at that point —
    /// and the identity under it, `Σ_s eq(ρ,s)·f̃_s(z) = f̃(z ‖ ρ ‖ 0)`, holds at
    /// random `ρ` over GF(p²) and over lifted GF(p). Shapes: the wexp block's
    /// 3 slot vars with and without the hiding pad, a 2-slot-var list with a
    /// filler slot. The holes are the true slot values, and the old body still
    /// accepts the same claims (it is the row-arity batch's prover).
    #[test]
    fn the_collapsed_claim_is_the_fused_multilinear_at_the_collapsed_point() {
        for (i, &(n, nsv, pad, n_cols)) in [(6, 3, 0, 8), (5, 3, 2, 8), (4, 2, 1, 3), (1, 3, 0, 8)]
            .iter()
            .enumerate()
        {
            let fx = fixture(n, nsv, pad, n_cols, 0x5107_C011 + i as u64);
            let mut tp = Transcript::new(b"slot-collapse");
            let (c, pf, extra) =
                prove_batch_slots_collapsed_ext(&col_refs(&fx), n, nsv, fx.nv, &fx.claims, &mut tp);
            assert!(opening_holds(&fx, &c), "{i}: the emitted claim is f̃ at the emitted point");
            assert_eq!(c.point[n..n + nsv].len(), nsv);
            assert!(c.point[n + nsv..].iter().all(|x| x.is_zero()), "{i}: pad coordinates stay zero");
            let v = verify(&fx, &fx.claims, &extra, &pf).expect("the honest collapsed batch verifies");
            assert_eq!((v.point.clone(), v.value), (c.point.clone(), c.value), "{i}: verifier reduced elsewhere");
            // Same transcript state on exit, prover and verifier.
            let mut tv = Transcript::new(b"slot-collapse");
            verify_batch_slots_collapsed_ext(n, nsv, fx.cols.len(), fx.nv, &fx.claims, &extra, &pf.sumcheck, pf.f_final, &mut tv)
                .unwrap();
            assert_eq!(challenge_goldilocks2(&mut tp), challenge_goldilocks2(&mut tv), "{i}: transcripts diverged");

            // The holes are the true slot values, in row-major (point, slot) order.
            let layout = slot_layout(n, nsv, fx.cols.len(), fx.nv, &fx.claims).unwrap();
            let mut holes = extra.iter();
            for (k, z) in layout.points.iter().enumerate() {
                for s in 0..1usize << nsv {
                    let truth = fx.cols.get(s).map_or(E::zero(), |c| eval_base_at_ext(c, z));
                    match layout.known[(k << nsv) | s] {
                        Some(y) => assert_eq!(y, truth),
                        None => assert_eq!(*holes.next().unwrap(), truth, "{i}: hole ({k},{s})"),
                    }
                }
            }
            assert!(holes.next().is_none());

            // The identity, at random ρ in both fields.
            let rng = &mut test_rng();
            for rho in [
                (0..nsv).map(|_| re(rng)).collect::<Vec<E>>(),
                (0..nsv).map(|_| lift(B::rand(rng))).collect(),
            ] {
                let er = eq_weights_ext(&rho);
                for z in &layout.points {
                    let lhs = (0..1usize << nsv).fold(E::zero(), |a, s| {
                        a + er[s] * fx.cols.get(s).map_or(E::zero(), |c| eval_base_at_ext(c, z))
                    });
                    let rhs = eval_base_at_ext(&fx.msg, &zkml_reduction::stark::attn::ext::slot_collapsed_point(z, &rho, fx.nv));
                    assert_eq!(lhs, rhs, "{i}: Σ_s eq(ρ,s)·f_s(z) = f̃(z ‖ ρ ‖ 0)");
                }
            }

            // The OLD body on the same claims: still a true claim on the same
            // multilinear, and the old verifier takes it — the two reductions
            // discharge one statement.
            let mut to = Transcript::new(b"slot-collapse-old");
            let (co, pfo) = prove_batch_slots_ext(&fx.msg, fx.nv, fx.nv - n, &fx.claims, &mut to);
            assert!(opening_holds(&fx, &co));
            let mut tov = Transcript::new(b"slot-collapse-old");
            verify_batch_n_core_ext(fx.nv, &fx.claims, &pfo.sumcheck, pfo.f_final, &mut tov)
                .expect("the old batch accepts the same claims");
        }
    }

    /// A forging prover. Every claim is honest EXCEPT `(k*, s*)`, shifted by
    /// `δ` — a list the OLD per-slot batch refuses only through its own RLC.
    /// It predicts `ρ̂` by squeezing a replay of the transcript at `predict`
    /// (0: before anything is absorbed; 1: after the claims; 2: after the
    /// claims and the domain tag — every position short of the holes), and fixes one hole at `k*` so that
    /// `Σ_s eq(ρ̂,s)·Y[k*][s]` is the honest value. Then it runs the protocol's
    /// own [`slot_collapse`] and an honest batch over `g` at whatever `ρ` that
    /// returns — so a mutation that moves the squeeze to the predicted position
    /// is followed by prover, verifier and forger alike.
    fn forge(fx: &Fx, predict: u8) -> (Vec<EvalClaim<E>>, Vec<E>, BatchTwoProofExt) {
        let (n, nsv) = (fx.n, fx.nsv);
        let ns = 1usize << nsv;
        let mut claims = fx.claims.clone();
        let layout0 = slot_layout(n, nsv, fx.cols.len(), fx.nv, &claims).unwrap();
        // k* = the first point with a hole; s* = a slot it DOES claim.
        let ks = (0..layout0.points.len())
            .find(|&k| (0..ns).any(|s| layout0.known[k * ns + s].is_none()))
            .unwrap();
        let s_star = (0..ns).find(|&s| layout0.known[ks * ns + s].is_some()).unwrap();
        let s_hole = (0..ns).find(|&s| layout0.known[ks * ns + s].is_none()).unwrap();
        let delta = crate::test_ext::ext(B::from(7u64), B::from(3u64));
        let zks = layout0.points[ks].clone();
        for c in claims.iter_mut() {
            if c.point[..n] == zks[..] && slot_of(&c.point[n..n + nsv]) == s_star {
                c.value += delta;
            }
        }
        let layout = slot_layout(n, nsv, fx.cols.len(), fx.nv, &claims).unwrap();
        let mut t = Transcript::new(b"slot-collapse");
        let mut tc = Transcript::new(b"slot-collapse");
        if predict >= 1 {
            absorb_eval_claims(&mut tc, &claims);
        }
        if predict >= 2 {
            tc.absorb_bytes(b"zkml/claimbatch/slot-collapse/v1");
        }
        let rho_hat: Vec<E> = (0..nsv).map(|_| challenge_goldilocks2(&mut tc)).collect();
        let er = eq_weights_ext(&rho_hat);
        // The honest holes, then the compensation at (k*, s_hole).
        let mut extra = Vec::new();
        for (k, z) in layout.points.iter().enumerate() {
            for s in 0..ns {
                if layout.known[k * ns + s].is_none() {
                    let mut y = fx.cols.get(s).map_or(E::zero(), |c| eval_base_at_ext(c, z));
                    if k == ks && s == s_hole {
                        y -= delta * er[s_star] * er[s_hole].inverse().unwrap();
                    }
                    extra.push(y);
                }
            }
        }
        let (rho, collapsed) = slot_collapse(&mut t, &claims, &layout, nsv, &extra).unwrap();
        let er = eq_weights_ext(&rho);
        let g: Vec<E> = (0..1usize << n)
            .map(|i| fx.cols.iter().zip(&er).fold(E::zero(), |a, (c, &e)| a + e * lift(c[i])))
            .collect();
        absorb_eval_claims(&mut t, &collapsed);
        let alpha = challenge_goldilocks2(&mut t);
        let mut w = vec![E::zero(); 1usize << n];
        let mut pw = E::one();
        for c in &collapsed {
            for (d, e) in w.iter_mut().zip(eq_weights_ext(&c.point)) {
                *d += pw * e;
            }
            pw *= alpha;
        }
        let (_s, sumcheck, _p, _wf, f_final) = sumcheck_ext::prove_ext(&w, &g, &mut t);
        (claims, extra, BatchTwoProofExt { sumcheck, f_final })
    }

    fn slot_of(bits: &[E]) -> usize {
        bits.iter().enumerate().fold(0, |s, (j, b)| if b.is_one() { s | 1 << j } else { s })
    }

    /// GATE (i) + the ORDERING gate (red team, `fs-ordering-defect-class`).
    /// **A prover that lies about one claimed slot and repairs the slot
    /// combination with a hole is REFUSED, wherever it guesses `ρ` was
    /// squeezed.** Every earlier position is attacked: before the claims,
    /// between the claims and the tag, between the tag and the holes. Moving
    /// the squeeze in [`slot_collapse`] to any of them, or not absorbing the
    /// holes at all, turns this test red (mutation-run
    /// at the landing, `docs/findings/softmax-argument-floor-2026-10-02.md` §8).
    #[test]
    fn the_slot_point_follows_every_value_it_weighs() {
        for (i, &(n, pad)) in [(6usize, 0usize), (5, 2)].iter().enumerate() {
            let fx = fixture(n, 3, pad, 8, 0xF0_96E + i as u64);
            for predict in 0..3u8 {
                let (claims, extra, pf) = forge(&fx, predict);
                assert!(claims.iter().zip(&fx.claims).any(|(a, b)| a.value != b.value), "the forgery lies about a claim");
                assert!(
                    verify(&fx, &claims, &extra, &pf).is_none(),
                    "{i}: a forged slot repaired at a PREDICTED ρ (position {predict}) was accepted"
                );
            }
        }
    }

    /// NEGATIVE CONTROL for the gate above: **the forgery is real.** Against a
    /// verifier that squeezes `ρ` BEFORE the holes (a test-local copy of the
    /// shipped body with that one line moved) the same forger is ACCEPTED, and
    /// its emitted claim even passes the opening. So the gate's refusal is the
    /// ordering's, not an artefact of a forger that could never have worked.
    #[test]
    fn negative_control_an_early_slot_point_admits_the_forgery() {
        let fx = fixture(6, 3, 0, 8, 0xF0_96E);
        let (claims, extra, _pf) = forge(&fx, 1);
        let layout = slot_layout(fx.n, fx.nsv, fx.cols.len(), fx.nv, &claims).unwrap();
        // The mutant's transcript: claims, ρ, THEN tag + holes. Run twice (the
        // forger's copy, the verifier's), since a transcript does not clone.
        let mutant = || {
            let mut t = Transcript::new(b"slot-collapse");
            absorb_eval_claims(&mut t, &claims);
            let rho: Vec<E> = (0..fx.nsv).map(|_| challenge_goldilocks2(&mut t)).collect();
            t.absorb_bytes(b"zkml/claimbatch/slot-collapse/v1");
            for v in &extra {
                t.absorb_field_elements(&crate::goldilocks::ext_coords(&v));
            }
            let er = eq_weights_ext(&rho);
            let ns = 1usize << fx.nsv;
            let mut holes = extra.iter();
            let collapsed: Vec<EvalClaim<E>> = layout
                .points
                .iter()
                .enumerate()
                .map(|(k, z)| EvalClaim {
                    point: z.clone(),
                    value: (0..ns).fold(E::zero(), |a, s| {
                        a + er[s] * layout.known[k * ns + s].unwrap_or_else(|| *holes.next().unwrap())
                    }),
                })
                .collect();
            (t, rho, collapsed)
        };
        // The forger, run against the mutant's schedule: honest g at that ρ.
        let (mut tp, rho, collapsed) = mutant();
        let er = eq_weights_ext(&rho);
        let g: Vec<E> = (0..1usize << fx.n)
            .map(|i| fx.cols.iter().zip(&er).fold(E::zero(), |a, (c, &e)| a + e * lift(c[i])))
            .collect();
        absorb_eval_claims(&mut tp, &collapsed);
        let alpha = challenge_goldilocks2(&mut tp);
        let mut w = vec![E::zero(); 1usize << fx.n];
        let mut pw = E::one();
        for c in &collapsed {
            for (d, e) in w.iter_mut().zip(eq_weights_ext(&c.point)) {
                *d += pw * e;
            }
            pw *= alpha;
        }
        let (_s, sumcheck, _p, _wf, f_final) = sumcheck_ext::prove_ext(&w, &g, &mut tp);
        let (mut t, _, collapsed) = mutant();
        let c = verify_batch_n_core_ext(fx.n, &collapsed, &sumcheck, f_final, &mut t)
            .expect("CONTROL: the mutant verifier accepts the forgery");
        let pt = zkml_reduction::stark::attn::ext::slot_collapsed_point(&c.point, &rho, fx.nv);
        assert!(opening_holds(&fx, &EvalClaim { point: pt, value: c.value }), "…and the opening holds");
    }

    /// GATE (i), the other half: **a prover whose per-slot claims are ALL
    /// honest — the OLD batch accepts them — but who cheats on the slot
    /// combination itself** (one hole off by one; or an honest list with the
    /// batch run over a forged `g'` that hits the collapsed target) is refused.
    /// The second is refused ONLY by the opening at `r ‖ ρ ‖ 0`, so this is also
    /// the negative control for that tie: the batch verifier alone accepts it.
    #[test]
    fn a_cheat_on_the_slot_combination_is_refused_and_the_opening_is_the_tie() {
        let fx = fixture(6, 3, 0, 8, 0xC0_4B1);
        let mut tp = Transcript::new(b"slot-collapse");
        let (_c, pf, extra) =
            prove_batch_slots_collapsed_ext(&col_refs(&fx), fx.n, fx.nsv, fx.nv, &fx.claims, &mut tp);
        // The old batch takes the claims (they are honest).
        let mut to = Transcript::new(b"o");
        let (_, pfo) = prove_batch_slots_ext(&fx.msg, fx.nv, fx.nv - fx.n, &fx.claims, &mut to);
        let mut tov = Transcript::new(b"o");
        assert!(verify_batch_n_core_ext(fx.nv, &fx.claims, &pfo.sumcheck, pfo.f_final, &mut tov).is_some());

        // (a) one hole off by one: refused by the batch.
        let mut bad = extra.clone();
        bad[0] += E::one();
        assert!(verify(&fx, &fx.claims, &bad, &pf).is_none(), "a forged hole was accepted");
        // …and a hole too many / too few is a shape refusal.
        assert!(verify(&fx, &fx.claims, &extra[1..], &pf).is_none());
        assert!(verify(&fx, &fx.claims, &[extra.clone(), vec![E::one()]].concat(), &pf).is_none());

        // (b) honest claims and holes, a forged `g' = g + c·e_j` carrying the
        // collapsed target: the batch verifier ACCEPTS — it has nothing to bind
        // `g'` to — and the opening refuses.
        let layout = slot_layout(fx.n, fx.nsv, fx.cols.len(), fx.nv, &fx.claims).unwrap();
        let mut t = Transcript::new(b"slot-collapse");
        let (rho, collapsed) = slot_collapse(&mut t, &fx.claims, &layout, fx.nsv, &extra).unwrap();
        let er = eq_weights_ext(&rho);
        let mut g: Vec<E> = (0..1usize << fx.n)
            .map(|i| fx.cols.iter().zip(&er).fold(E::zero(), |a, (c, &e)| a + e * lift(c[i])))
            .collect();
        absorb_eval_claims(&mut t, &collapsed);
        let alpha = challenge_goldilocks2(&mut t);
        let mut w = vec![E::zero(); 1usize << fx.n];
        let mut pw = E::one();
        for c in &collapsed {
            for (d, e) in w.iter_mut().zip(eq_weights_ext(&c.point)) {
                *d += pw * e;
            }
            pw *= alpha;
        }
        // A g' with the same weighted sum: move mass between two indices.
        let (a, b) = (3usize, 5usize);
        let bump = crate::test_ext::ext(B::from(11u64), B::from(2u64));
        g[a] += bump;
        g[b] -= bump * w[a] * w[b].inverse().unwrap();
        let (_s, sumcheck, _p, _wf, f_final) = sumcheck_ext::prove_ext(&w, &g, &mut t);
        let forged = BatchTwoProofExt { sumcheck, f_final };
        let c = verify(&fx, &fx.claims, &extra, &forged)
            .expect("CONTROL: the batch alone cannot see a forged g' — the opening is the tie");
        assert!(!opening_holds(&fx, &c), "the opening at r ‖ ρ ‖ 0 must refuse the forged g'");
    }

    /// A malformed list is a refusal, never a panic: a non-boolean slot bit, a
    /// non-zero pad bit, and one `(point, slot)` claimed at two values.
    #[test]
    fn a_list_that_is_not_a_fused_layout_is_refused() {
        let fx = fixture(4, 3, 1, 8, 0xBAD);
        let mut tp = Transcript::new(b"slot-collapse");
        let (_c, pf, extra) =
            prove_batch_slots_collapsed_ext(&col_refs(&fx), fx.n, fx.nsv, fx.nv, &fx.claims, &mut tp);
        for j in [fx.n, fx.nv - 1] {
            let mut cl = fx.claims.clone();
            cl[0].point[j] = crate::goldilocks::lift(B::from(2u64));
            assert!(verify(&fx, &cl, &extra, &pf).is_none(), "coordinate {j} must be boolean/zero");
        }
        let mut cl = fx.claims.clone();
        let mut dup = cl[0].clone();
        dup.value += E::one();
        cl.push(dup);
        assert!(slot_layout(fx.n, fx.nsv, fx.cols.len(), fx.nv, &cl).is_none(), "a slot claimed at two values");
    }
}
