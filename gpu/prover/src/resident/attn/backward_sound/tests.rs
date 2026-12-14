#![cfg(test)]
use super::*;
use crate::bf16::Bf16;
use crate::cast;
use crate::resident::attn::block::resident_attn_block_backward_faithful;
use crate::resident::attn::block::AttnBwdSaved;
use crate::resident::mlp::sound::DRMSNORM_ROW_BYTES;
use crate::rope::RopeConfig;
use crate::stark::attn::faithful_ext::{
    forward, AttnFaithfulGqaBwd, AttnFaithfulWitness, AttnFp8Weights, AttnWeights, FusedW,
    HeadFp8, KvFp8,
};
use crate::sumcheck_ext::eval_base_at_ext as ev;
use ark_ff::UniformRand;
use ark_std::test_rng;

fn rand_point(n: usize, rng: &mut impl ark_std::rand::Rng) -> Vec<E> {
    (0..n).map(|_| E::rand(rng)).collect()
}

/// One weight TYPE (Wq / Wo / Wk / Wv) over its heads or groups: the fp8
/// shadows the matmuls use, the fp32 MASTERS that are the only committed
/// objects, and the FUSED commitment the host witness generator wants.
///
/// Each master is `to_field(fp8) + 2^-master_frac` — deliberately NOT
/// fp8-representable, so "the returned claim is the TRUE MASTER MLE" is a real
/// assertion and not a tautology about the shadow, while `round_fp8(master)`
/// is still exactly the shadow (asserted), so the numerics are unchanged. The
/// fp8 exponents span a wide range, which is why the fixed LogUp declines.
struct OwnedW {
    s: i32,
    fp8: Vec<Vec<Fp8>>,
    mats: Vec<Matrix<B>>,
    master: Vec<Vec<B>>,
    prover: Vec<LigeroProverState<B>>,
    c: Vec<LigeroCommitment>,
    fused_prover: LigeroProverState<B>,
    fused_c: LigeroCommitment,
    n_head_vars: usize,
}

#[allow(clippy::too_many_arguments)]
fn owned_w(
    pcs: &LigeroPcs,
    n_heads: usize,
    rows: usize,
    cols: usize,
    n_r: usize,
    n_c: usize,
    master_frac: u32,
    rng: &mut impl ark_std::rand::Rng,
) -> OwnedW {
    let reals: Vec<Vec<f64>> = (0..n_heads)
        .map(|_| (0..rows * cols).map(|_| (f64::rand(rng) - 0.5) * 0.2).collect())
        .collect();
    let mx = reals.iter().flatten().fold(0.0f64, |a, v| a.max(v.abs()));
    let s = if mx == 0.0 { 0 } else { (crate::mixed::RESCALE_TARGET / mx).log2().floor() as i32 };
    let fp8: Vec<Vec<Fp8>> =
        reals.iter().map(|r| r.iter().map(|v| Fp8::quantize(*v * 2f64.powi(s))).collect()).collect();
    let mats: Vec<Matrix<B>> = fp8
        .iter()
        .map(|f| Matrix::new(f.iter().map(|q| q.to_field::<B>()).collect(), n_r, n_c))
        .collect();
    // master = shadow + one ulp at master_frac (never enough to re-round).
    let tiny = crate::wide::fixed_point_to_field::<B>(false, 1, master_frac);
    let master: Vec<Vec<B>> =
        mats.iter().map(|m| m.evals.iter().map(|&v| v + tiny).collect()).collect();
    for h in 0..n_heads {
        assert_eq!(
            cast::cast_values::<B, Fp8>(&master[h], master_frac),
            fp8[h],
            "the fp8 shadow must be the ROUNDED master, or the tie proves the wrong thing"
        );
        assert_ne!(master[h], mats[h].evals, "master ≠ shadow, or the master MLE claim is vacuous");
    }
    let (mut prover, mut c) = (Vec::new(), Vec::new());
    for m in &master {
        let (pr, cc) = commit_master(pcs, m, n_r + n_c);
        prover.push(pr);
        c.push(cc);
    }
    let fused: Vec<B> = mats.iter().flat_map(|m| m.evals.iter().copied()).collect();
    let n_head_vars = (usize::BITS - 1 - n_heads.leading_zeros()) as usize;
    let (fused_prover, fused_c) =
        MultilinearPcs::<B>::commit(pcs, &fused, n_head_vars + n_r + n_c);
    OwnedW { s, fp8, mats, master, prover, c, fused_prover, fused_c, n_head_vars }
}

/// The per-row RMSNorm rsqrt the host backward recomputes internally
/// (`stark::attn::faithful_ext:2720-2731`) — an INPUT to both adjoints, not a
/// result either is trusted to produce. Copied from T9's gate so both sides
/// are fed the identical scalars.
fn rms_rf(wit: &AttnFaithfulWitness) -> Vec<B> {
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
            let s_real =
                rr.iter().map(|v| v * v).sum::<f64>() / dm as f64 + 1.0 / 2f64.powi(ms_frac as i32);
            let rmv = wit.rms.prove_rsqrt_at(s_field, s_real, ms_frac);
            crate::wide::fixed_point_to_field(false, rmv, wit.rms.r_frac)
        })
        .collect()
}

/// GATE (increment T11): the sound resident ATTENTION-BACKWARD half, at the
/// four GQA shapes.
///
/// An incoming claim on `grad_x` — the gradient the attention half PRODUCES at
/// the block input — reduces, over resident buffers and ONE transcript, to a
/// claim that is the TRUE `grad_attn` MLE (the gradient it CONSUMED), plus
/// TRUE-MLE claims on every forward activation it touched and a LIST of master
/// claims per weight that the ONE committed master opens at. (The plan's
/// §T11 prose names the two ends the other way round; see the module doc.)
///
/// The witness is T9's faithful resident backward, and it is re-checked here
/// against the HOST faithful-GQA adjoint — an independently-written reference,
/// not a re-derivation sharing this file's mental model. Every "TRUE MLE"
/// assertion is computed with `eval_base_at_ext` from the test's OWN vectors,
/// never from anything the prover returned.
#[test]
fn attn_bwd_chains_to_grad_x_and_verifies() {
    for &(nq, nkv) in &[(2usize, 1usize), (2, 2), (4, 2), (4, 1)] {
        let (ns, nm, nd) = (1usize, 2usize, 2usize);
        let dims = AttnDims { n_s_vars: ns, n_model_vars: nm, n_dim_vars: nd, n_q_heads: nq, n_kv_heads: nkv };
        let (s, dm, dh) = (dims.s(), dims.dm(), dims.dh());
        let group = dims.group();
        let tag = format!("nq={nq} nkv={nkv}");
        let pcs = LigeroPcs { queries: 40 };
        let mut rng = test_rng();
        let master_frac = 20u32;
        let lr = B::from(7u64);

        // ---- weights: fp8 shadows + fp32 masters (commit-nothing on fp8) ----
        let wq = owned_w(&pcs, nq, dm, dh, nm, nd, master_frac, &mut rng);
        let wo = owned_w(&pcs, nq, dh, dm, nd, nm, master_frac, &mut rng);
        let wk = owned_w(&pcs, nkv, dm, dh, nm, nd, master_frac, &mut rng);
        let wv = owned_w(&pcs, nkv, dm, dh, nm, nd, master_frac, &mut rng);

        // ---- the HOST faithful forward + the HOST faithful GQA backward ----
        let x_bf16: Vec<Bf16> =
            (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
        let heads_fp8: Vec<HeadFp8> = (0..nq)
            .map(|h| HeadFp8 { wq: &wq.fp8[h], s_wq: wq.s, wo: &wo.fp8[h], s_wo: wo.s })
            .collect();
        let kv_fp8: Vec<KvFp8> = (0..nkv)
            .map(|g| KvFp8 { wk: &wk.fp8[g], s_wk: wk.s, wv: &wv.fp8[g], s_wv: wv.s })
            .collect();
        let w_fp8 = AttnFp8Weights { heads: &heads_fp8, kv: &kv_fp8 };
        let rope_cfg = RopeConfig::llama_bf16(ns, nd, 0);
        let wit = forward(&x_bf16, &w_fp8, &rope_cfg, ns, nm, nd, nq, nkv);
        let host_w = AttnWeights {
            wq: FusedW { heads: &wq.mats, prover: &wq.fused_prover, c: &wq.fused_c, s: wq.s, n_head_vars: wq.n_head_vars },
            wo: FusedW { heads: &wo.mats, prover: &wo.fused_prover, c: &wo.fused_c, s: wo.s, n_head_vars: wo.n_head_vars },
            wk: FusedW { heads: &wk.mats, prover: &wk.fused_prover, c: &wk.fused_c, s: wk.s, n_head_vars: wk.n_head_vars },
            wv: FusedW { heads: &wv.mats, prover: &wv.fused_prover, c: &wv.fused_c, s: wv.s, n_head_vars: wv.n_head_vars },
        };
        let grad_attn: Vec<B> = (0..s * dm).map(|i| B::from(((i * 7) % 11 + 1) as u64)).collect();
        let host = AttnFaithfulGqaBwd::new(&wit, &host_w, &grad_attn);

        // ---- T9's FAITHFUL resident backward, re-anchored to the host ------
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
            x: &wit.x_evals, rf: &rf, n1_op: &n1_op, q: &q_h, p: &p_h, wq: &wq_f, wo: &wo_f,
            k: &k_g, v: &v_g, wk: &wk_f, wv: &wv_f,
            s_wq: wq.s, s_wo: wo.s, s_wk: wk.s, s_wv: wv.s, s_a_n1: wit.s_a_n1, rope_cfg: &rope_cfg,
        };
        let out = resident_attn_block_backward_faithful(&grad_attn, &saved, dims);
        for h in 0..nq {
            assert_eq!(out.grad_wq[h], host.grad_w_q[h], "grad_Wq head {h} ({tag})");
            assert_eq!(out.grad_wo[h], host.grad_w_o[h], "grad_Wo head {h} ({tag})");
        }
        for g in 0..nkv {
            assert_eq!(out.grad_wk[g], host.grad_w_k[g], "grad_Wk group {g} ({tag})");
            assert_eq!(out.grad_wv[g], host.grad_w_v[g], "grad_Wv group {g} ({tag})");
        }
        assert_eq!(out.grad_x, host.bw.grad_x, "grad_x ({tag})");

        // ---- re-home the witness + the forward activations into ONE pipeline
        let mut p = GpuPipeline::new();
        let bwd = adopt_bwd_capture(&mut p, &out.capture);
        let x_dev = p.upload_base(&wit.x_evals);
        let n1_dev = p.upload_base(&n1_op);
        let q_dev: Vec<DeviceResident<B>> = q_h.iter().map(|v| p.upload_base(v)).collect();
        let p_dev: Vec<DeviceResident<B>> = p_h.iter().map(|v| p.upload_base(v)).collect();
        let k_dev: Vec<DeviceResident<B>> = k_g.iter().map(|v| p.upload_base(v)).collect();
        let v_dev: Vec<DeviceResident<B>> = v_g.iter().map(|v| p.upload_base(v)).collect();
        // The weight operands are registry handles in production; this unit
        // has no model to key them by, so it wraps its own.
        let arc = |p: &mut GpuPipeline, v: &[B]| std::sync::Arc::new(p.upload_base(v));
        let wq_dev: Vec<_> = wq_f.iter().map(|v| arc(&mut p, v)).collect();
        let wo_dev: Vec<_> = wo_f.iter().map(|v| arc(&mut p, v)).collect();
        let wk_dev: Vec<_> = wk_f.iter().map(|v| arc(&mut p, v)).collect();
        let wv_dev: Vec<_> = wv_f.iter().map(|v| arc(&mut p, v)).collect();
        let ga_dev = p.upload_base(&grad_attn);
        let fwd = AttnBwdFwdActs {
            x: &x_dev, n1: &n1_dev, q: &q_dev, p: &p_dev, k: &k_dev, v: &v_dev,
        };
        let wv_virt = AttnWeightsVirtual { wq: &wq_dev, wo: &wo_dev, wk: &wk_dev, wv: &wv_dev };
        let pubp = AttnBwdPublic {
            dims, rms: &wit.rms, rope_c: &wit.rope_c, rope_s: &wit.rope_s, half: wit.half,
            s_wq: wq.s, s_wo: wo.s, s_wk: wk.s, s_wv: wv.s, s_a_n1: wit.s_a_n1,
        };

        // ---- the incoming claims -------------------------------------------
        let gx_pt = rand_point(ns + nm, &mut rng);
        let grad_x_claim = EvalClaim { value: ev(&out.grad_x, &gx_pt), point: gx_pt };
        let step = |m: &[B], g: &[B]| -> Vec<B> {
            m.iter().zip(g).map(|(&a, &b)| a - lr * b).collect::<Vec<B>>()
        };
        let mut mk_wprime = |mst: &[Vec<B>], gs: &[Vec<B>]| -> Vec<EvalClaim<E>> {
            (0..mst.len())
                .map(|i| {
                    let wp = step(&mst[i], &gs[i]);
                    let pt = rand_point(nm + nd, &mut rng);
                    EvalClaim { value: ev(&wp, &pt), point: pt }
                })
                .collect::<Vec<_>>()
        };
        let wprime = AttnWPrimeClaims {
            wq: mk_wprime(&wq.master, &out.grad_wq),
            wo: mk_wprime(&wo.master, &out.grad_wo),
            wk: mk_wprime(&wk.master, &out.grad_wk),
            wv: mk_wprime(&wv.master, &out.grad_wv),
        };

        // ---- the FORWARD chain's fp8-view claims, raised on the SAME
        // transcript BEFORE the unit, so each master's tie really does fuse
        // {#bwd, #fwd} as the plan specifies. Stand-ins for the forward half's
        // projection matmuls (`n1·Wq`, `n1·Wk`, `n1·Wv`, `av·Wo`).
        let fwd_pts: Vec<Vec<E>> =
            (0..2 * nq + 2 * nkv).map(|_| rand_point(ns + nd, &mut rng)).collect();
        let fwd_pts_o: Vec<Vec<E>> = (0..nq).map(|_| rand_point(ns + nm, &mut rng)).collect();
        let mut pt = Transcript::new(b"attn-bwd-sgd");
        let mut view_wq = Vec::new();
        let mut view_wo = Vec::new();
        let mut mm_fwd_q = Vec::new();
        let mut mm_fwd_o = Vec::new();
        for h in 0..nq {
            let (v1, _, c1, pr1) = reduce::matmul_reduce_top(
                &mut p, &n1_dev, &wq_dev[h], ns, nm, nd, &fwd_pts[h], &mut pt,
            );
            let (v2, _, c2, pr2) = reduce::matmul_reduce_top(
                &mut p, &bwd.heads[h].av_norm, &wo_dev[h], ns, nd, nm, &fwd_pts_o[h], &mut pt,
            );
            view_wq.push(c1);
            view_wo.push(c2);
            mm_fwd_q.push((fwd_pts[h].clone(), v1, pr1));
            mm_fwd_o.push((fwd_pts_o[h].clone(), v2, pr2));
        }
        let mut view_wk = Vec::new();
        let mut view_wv = Vec::new();
        let mut mm_fwd_k = Vec::new();
        let mut mm_fwd_v = Vec::new();
        for g in 0..nkv {
            let pk = fwd_pts[nq + g].clone();
            let pv = fwd_pts[nq + nkv + g].clone();
            let (v1, _, c1, pr1) =
                reduce::matmul_reduce_top(&mut p, &n1_dev, &wk_dev[g], ns, nm, nd, &pk, &mut pt);
            let (v2, _, c2, pr2) =
                reduce::matmul_reduce_top(&mut p, &n1_dev, &wv_dev[g], ns, nm, nd, &pv, &mut pt);
            view_wk.push(c1);
            view_wv.push(c2);
            mm_fwd_k.push((pk, v1, pr1));
            mm_fwd_v.push((pv, v2, pr2));
        }
        for h in 0..nq {
            assert_eq!(view_wq[h].value, ev(&wq_f[h], &view_wq[h].point), "fwd Wq view is a true shadow claim");
            assert_eq!(view_wo[h].value, ev(&wo_f[h], &view_wo[h].point), "fwd Wo view is a true shadow claim");
        }

        fn mk_masters<'z>(
            o: &'z OwnedW,
            views: &'z [EvalClaim<E>],
        ) -> Vec<AttnMasterWeight<'z>> {
            (0..o.master.len())
                .map(|i| AttnMasterWeight {
                    wide: &o.master[i],
                    fp8: &o.fp8[i],
                    prover: &o.prover[i],
                    fwd_views: std::slice::from_ref(&views[i]),
                })
                .collect()
        }
        let m_wq = mk_masters(&wq, &view_wq);
        let m_wo = mk_masters(&wo, &view_wo);
        let m_wk = mk_masters(&wk, &view_wk);
        let m_wv = mk_masters(&wv, &view_wv);
        let masters =
            AttnMasters { wq: &m_wq, wo: &m_wo, wk: &m_wk, wv: &m_wv, frac: master_frac, lr };

        let (claims, proof) = prove_attn_bwd_sgd_sound(
            &mut p, &pcs, &fwd, &bwd, &wv_virt, &ga_dev, &pubp, &masters, &grad_x_claim,
            &wprime, &mut pt,
        );

        // ---- EVERY emitted claim is the TRUE MLE of its buffer -------------
        let a = &claims.adjoint;
        assert_eq!(
            a.grad_attn.value, ev(&grad_attn, &a.grad_attn.point),
            "the spine must land on the TRUE grad_attn MLE ({tag})"
        );
        assert_eq!(a.x.value, ev(&wit.x_evals, &a.x.point), "x claim ({tag})");
        assert_eq!(a.n1.value, ev(&n1_op, &a.n1.point), "n1 claim ({tag})");
        for h in 0..nq {
            assert_eq!(a.q[h].value, ev(&q_h[h], &a.q[h].point), "Q claim head {h} ({tag})");
            assert_eq!(a.p[h].value, ev(&p_h[h], &a.p[h].point), "P anchor head {h} ({tag})");
            assert_eq!(a.wq[h].value, ev(&wq_f[h], &a.wq[h].point), "Wq fp8 view {h} ({tag})");
            assert_eq!(a.wo[h].value, ev(&wo_f[h], &a.wo[h].point), "Wo fp8 view {h} ({tag})");
        }
        for g in 0..nkv {
            assert_eq!(a.k[g].value, ev(&k_g[g], &a.k[g].point), "K claim group {g} ({tag})");
            assert_eq!(a.v[g].value, ev(&v_g[g], &a.v[g].point), "V claim group {g} ({tag})");
            assert_eq!(a.wk[g].value, ev(&wk_f[g], &a.wk[g].point), "Wk fp8 view {g} ({tag})");
            assert_eq!(a.wv[g].value, ev(&wv_f[g], &a.wv[g].point), "Wv fp8 view {g} ({tag})");
        }

        // ---- every master claim is the TRUE MASTER MLE, at its own point ---
        for (lists, o, wp, what) in [
            (&claims.master_wq, &wq, &wprime.wq, "Wq"),
            (&claims.master_wo, &wo, &wprime.wo, "Wo"),
            (&claims.master_wk, &wk, &wprime.wk, "Wk"),
            (&claims.master_wv, &wv, &wprime.wv, "Wv"),
        ] {
            for (i, list) in lists.iter().enumerate() {
                assert_eq!(list.len(), 2, "{what}[{i}]: tie point + SGD point ({tag})");
                assert_ne!(&list[0].point, &wp[i].point, "{what}[{i}]: the tie has its own point");
                assert_eq!(&list[1].point, &wp[i].point, "{what}[{i}]: SGD keeps the W' point");
                for (j, c) in list.iter().enumerate() {
                    assert_eq!(
                        c.value, ev(&o.master[i], &c.point),
                        "{what}[{i}] master claim #{j} must be the TRUE master MLE ({tag})"
                    );
                }
            }
        }

        // ---- the GQA join really is per GROUP ------------------------------
        for g in 0..nkv {
            assert_eq!(
                proof.adjoint.groups[g].kd_ats.len(), group,
                "the K fan-in must be over exactly this group's heads ({tag})"
            );
            assert_eq!(proof.adjoint.groups[g].vd_ats.len(), group, "V fan-in arity ({tag})");
            assert_eq!(
                proof.adjoint.groups[g].k_batch.is_some(), group > 1,
                "a single-claim K group must not pay a batch sum-check ({tag})"
            );
            // V always collects two claims per head (bwd matmul + av close).
            assert!(proof.adjoint.groups[g].v_batch.is_some(), "V always joins ({tag})");
        }

        // ---- the verifier ---------------------------------------------------
        type FwdViewSets = (
            Vec<EvalClaim<E>>,
            Vec<EvalClaim<E>>,
            Vec<EvalClaim<E>>,
            Vec<EvalClaim<E>>,
        );
        let replay = |t: &mut Transcript| -> FwdViewSets {
            let (mut a, mut b, mut c, mut d) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for h in 0..nq {
                let (pt1, v1, pr1) = &mm_fwd_q[h];
                let cl = EvalClaim { point: pt1.clone(), value: *v1 };
                let (_, w1) = reduce::verify_matmul_reduce(ns, nm, nd, &cl, t, pr1).unwrap();
                let (pt2, v2, pr2) = &mm_fwd_o[h];
                let cl2 = EvalClaim { point: pt2.clone(), value: *v2 };
                let (_, w2) = reduce::verify_matmul_reduce(ns, nd, nm, &cl2, t, pr2).unwrap();
                a.push(w1);
                b.push(w2);
            }
            for g in 0..nkv {
                let (pt1, v1, pr1) = &mm_fwd_k[g];
                let cl = EvalClaim { point: pt1.clone(), value: *v1 };
                let (_, w1) = reduce::verify_matmul_reduce(ns, nm, nd, &cl, t, pr1).unwrap();
                let (pt2, v2, pr2) = &mm_fwd_v[g];
                let cl2 = EvalClaim { point: pt2.clone(), value: *v2 };
                let (_, w2) = reduce::verify_matmul_reduce(ns, nm, nd, &cl2, t, pr2).unwrap();
                c.push(w1);
                d.push(w2);
            }
            (a, b, c, d)
        };
        let mc = AttnMasterCommitments { wq: &wq.c, wo: &wo.c, wk: &wk.c, wv: &wv.c };
        let mut vt = Transcript::new(b"attn-bwd-sgd");
        let (vq, vo, vk, vv) = replay(&mut vt);
        fn sl(v: &[EvalClaim<E>]) -> Vec<&[EvalClaim<E>]> {
            v.iter().map(std::slice::from_ref).collect()
        }
        let (sq, so, sk, sv) = (sl(&vq), sl(&vo), sl(&vk), sl(&vv));
        let views = AttnFwdViews { wq: &sq, wo: &so, wk: &sk, wv: &sv };
        let v = verify_attn_bwd_sgd_sound(
            &pcs, &mc, &views, &pubp, lr, master_frac, &grad_x_claim, &wprime, &mut vt, &proof,
        )
        .unwrap_or_else(|| panic!("the honest attention backward-SGD step must verify ({tag})"));
        assert_eq!(
            (&v.adjoint.grad_attn.point, v.adjoint.grad_attn.value),
            (&a.grad_attn.point, a.grad_attn.value),
            "verifier reproduces the grad_attn claim ({tag})"
        );
        for (x, y, what) in [
            (&v.master_wq, &claims.master_wq, "Wq"),
            (&v.master_wo, &claims.master_wo, "Wo"),
            (&v.master_wk, &claims.master_wk, "Wk"),
            (&v.master_wv, &claims.master_wv, "Wv"),
        ] {
            assert_eq!(x.len(), y.len(), "{what} master list count ({tag})");
            for (l1, l2) in x.iter().zip(y) {
                assert_eq!(l1.len(), l2.len(), "{what} master list arity ({tag})");
                for (c1, c2) in l1.iter().zip(l2) {
                    assert_eq!((&c1.point, c1.value), (&c2.point, c2.value), "{what} master claim");
                }
            }
        }

        // ---- reveal accounting, MEASURED off the emitted proof --------------
        let n_masters = 2 * nq + 2 * nkv;
        assert_eq!(
            proof.master_tie_bytes,
            n_masters * dm * dh * cast_proof_bytes_per_elem(),
            "one reveal record per master PARAMETER, per master ({tag})"
        );
        assert_eq!(
            proof.reveal_bytes,
            attn_bwd_sgd_reveal_bytes(dims, DRMSNORM_ROW_BYTES),
            "measured reveal volume vs the shape projection ({tag})"
        );
        assert!(
            proof.master_tie_bytes > proof.reveal_bytes - proof.master_tie_bytes,
            "the master tie is the dominant reveal of a training step ({tag})"
        );
        assert_eq!(
            proof.adjoint.rope_host_bytes,
            (nq + nkv) * s * dh * crate::gpu_pipeline::BASE_ELEM_BYTES,
            "the RoPE VJPs force one adjoint per head/group across the bus ({tag})"
        );

        // ---- TAMPER GATES ---------------------------------------------------
        // Each re-runs the VERIFIER against the HONEST proof, so the failure is
        // the check under test rather than a transcript divergence.

        // TAMPER 1: a bumped incoming grad_x claim. The d-RMSNorm's Term2
        // sum-check targets `t1 − grad_x(ρ)`, so it no longer discharges.
        {
            let mut vt = Transcript::new(b"attn-bwd-sgd");
            let (a1, b1, c1, d1) = replay(&mut vt);
            let (s1, s2, s3, s4) = (sl(&a1), sl(&b1), sl(&c1), sl(&d1));
            let views = AttnFwdViews { wq: &s1, wo: &s2, wk: &s3, wv: &s4 };
            let bad = EvalClaim {
                point: grad_x_claim.point.clone(),
                value: grad_x_claim.value + E::from(1u64),
            };
            assert!(
                verify_attn_bwd_sgd_sound(
                    &pcs, &mc, &views, &pubp, lr, master_frac, &bad, &wprime, &mut vt, &proof,
                )
                .is_none(),
                "a tampered incoming grad_x claim must reject ({tag})"
            );
        }

        // TAMPER 2 (the T11 gate): a tampered `Wo'` claim. `verify_sgd_update_ext`
        // is TOTAL — it rearranges any W' into a master claim — so the rejection
        // must happen at the master OPENING, and does.
        for kind in 0..4 {
            let mut bad = wprime.clone();
            match kind {
                0 => bad.wo[0].value += E::from(1u64),
                1 => bad.wq[0].value += E::from(1u64),
                2 => bad.wk[0].value += E::from(1u64),
                _ => bad.wv[0].value += E::from(1u64),
            }
            let what = ["Wo", "Wq", "Wk", "Wv"][kind];
            let mut vt = Transcript::new(b"attn-bwd-sgd");
            let (a1, b1, c1, d1) = replay(&mut vt);
            let (s1, s2, s3, s4) = (sl(&a1), sl(&b1), sl(&c1), sl(&d1));
            let views = AttnFwdViews { wq: &s1, wo: &s2, wk: &s3, wv: &s4 };
            assert!(
                verify_attn_bwd_sgd_sound(
                    &pcs, &mc, &views, &pubp, lr, master_frac, &grad_x_claim, &bad, &mut vt,
                    &proof,
                )
                .is_none(),
                "a tampered {what}' claim must break the {what} master anchor ({tag})"
            );
        }

        // TAMPER 3: the wrong committed master (Wq[0] ↔ Wk[0]) — the anchor is
        // a SPECIFIC commitment, not "some" commitment.
        {
            let mut swapped: Vec<LigeroCommitment> = wq.c.clone();
            swapped[0] = wk.c[0].clone();
            let mc_bad =
                AttnMasterCommitments { wq: &swapped, wo: &wo.c, wk: &wk.c, wv: &wv.c };
            let mut vt = Transcript::new(b"attn-bwd-sgd");
            let (a1, b1, c1, d1) = replay(&mut vt);
            let (s1, s2, s3, s4) = (sl(&a1), sl(&b1), sl(&c1), sl(&d1));
            let views = AttnFwdViews { wq: &s1, wo: &s2, wk: &s3, wv: &s4 };
            assert!(
                verify_attn_bwd_sgd_sound(
                    &pcs, &mc_bad, &views, &pubp, lr, master_frac, &grad_x_claim, &wprime,
                    &mut vt, &proof,
                )
                .is_none(),
                "the master anchor must be the WEIGHT's own commitment ({tag})"
            );
        }

        // TAMPER 4: a forged FORWARD fp8-view claim — the fused tie checks
        // EVERY out-claim against the revealed shadow at its own point.
        {
            let mut vt = Transcript::new(b"attn-bwd-sgd");
            let (mut a1, b1, c1, d1) = replay(&mut vt);
            a1[0].value += E::from(1u64);
            let (s1, s2, s3, s4) = (sl(&a1), sl(&b1), sl(&c1), sl(&d1));
            let views = AttnFwdViews { wq: &s1, wo: &s2, wk: &s3, wv: &s4 };
            assert!(
                verify_attn_bwd_sgd_sound(
                    &pcs, &mc, &views, &pubp, lr, master_frac, &grad_x_claim, &wprime, &mut vt,
                    &proof,
                )
                .is_none(),
                "a forged forward fp8-view claim must reject at the master tie ({tag})"
            );
        }

        // TAMPER 5 (the GQA-specific one): a LYING PROVER that reveals each
        // group's per-head contributions in the WRONG head order. Its reveals
        // still sum to the group's gradient, every sub-proof is internally
        // consistent, and the ONLY thing wrong is which head each revealed
        // contribution belongs to — the fan-IN binding. Run at the adjoint
        // level (the weight side is irrelevant to it) with honest incoming
        // weight-gradient claims.
        {
            let mk_gw = |gs: &[Vec<B>], rng: &mut dyn ark_std::rand::RngCore| {
                gs.iter()
                    .map(|g| {
                        let pt: Vec<E> = (0..nm + nd).map(|_| E::rand(rng)).collect();
                        EvalClaim { value: ev(g, &pt), point: pt }
                    })
                    .collect::<Vec<_>>()
            };
            let grad_w = AttnGradWClaims {
                wq: mk_gw(&out.grad_wq, &mut rng),
                wo: mk_gw(&out.grad_wo, &mut rng),
                wk: mk_gw(&out.grad_wk, &mut rng),
                wv: mk_gw(&out.grad_wv, &mut rng),
            };
            // CONTROL: the honest adjoint-only chain verifies, so a rejection
            // below is the skew and not this path being broken.
            let mut ht = Transcript::new(b"attn-bwd-adjoint");
            let (hc, hp) = prove_attn_bwd_adjoint_sound(
                &mut p, &fwd, &bwd, &wv_virt, &ga_dev, &pubp, &grad_x_claim, &grad_w, &mut ht,
            );
            let mut hvt = Transcript::new(b"attn-bwd-adjoint");
            let hv = verify_attn_bwd_adjoint_sound(&pubp, &grad_x_claim, &grad_w, &mut hvt, &hp)
                .unwrap_or_else(|| panic!("the honest adjoint-only chain must verify ({tag})"));
            assert_eq!(
                (&hv.grad_attn.point, hv.grad_attn.value),
                (&hc.grad_attn.point, hc.grad_attn.value),
                "adjoint control ({tag})"
            );

            let mut st = Transcript::new(b"attn-bwd-adjoint");
            let (_sc, sp) = prove_attn_bwd_adjoint_core(
                &mut p, &fwd, &bwd, &wv_virt, &ga_dev, &pubp, &grad_x_claim, &grad_w, true,
                &mut st,
            );
            let mut svt = Transcript::new(b"attn-bwd-adjoint");
            let skewed =
                verify_attn_bwd_adjoint_sound(&pubp, &grad_x_claim, &grad_w, &mut svt, &sp);
            if group > 1 {
                assert!(
                    skewed.is_none(),
                    "a mis-attributed GQA fan-in must reject at the head's outer product ({tag})"
                );
            } else {
                assert!(
                    skewed.is_some(),
                    "with one head per group the reversal is a no-op, so this must still verify ({tag})"
                );
            }
        }
    }
}
