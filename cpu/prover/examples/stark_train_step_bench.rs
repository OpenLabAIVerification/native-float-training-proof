//! Proven-training per-phase timing harness (#16, the proven-side numerator).
//!
//! Times the two faithful+GQA block-backward-SGD units — attention
//! (`prove_attn_faithful_gqa_bwd_sgd_ext`) and MLP (`prove_mlp_faithful_bwd_sgd_ext`)
//! — at REAL Llama-3.2-1B per-layer dimensions, with the `profile` per-phase
//! breakdown enabled. Prove time is DIMENSION-bound (op count fixed by the
//! architecture), not weight-VALUE-bound, so synthetic weights at real dims give
//! the same timing as the real checkpoint — the real weights matter only for
//! argmax fidelity (already proven at the chatbot level), not for the overhead
//! ratio. So this is the honest per-layer proven-training cost; the whole-model
//! step ≈ 16 × (attn + mlp) + head + embed.
//!
//!   cargo run --release --example stark_train_step_bench            # real 1B per-layer dims
//!   cargo run --release --example stark_train_step_bench -- small   # quick CPU smoke
//!
//! For overhead comparisons, use native FP8 SGD timings at the same model
//! shape and sequence length. Reports each block's prove/verify time and the
//! train.*/ext.* phase split (ZKML_PROFILE forced on here).

use ark_ff::UniformRand;
use ark_std::test_rng;
use std::time::{Duration, Instant};
use zkml_proto::bf16::Bf16;
use zkml_proto::fp8::Fp8;
use zkml_proto::goldilocks::{Goldilocks, Goldilocks2};
use zkml_proto::hash_pcs::{LigeroPcs, MultilinearPcs};
use zkml_proto::matmul::{EvalClaim, Matrix};
use zkml_proto::mixed::RESCALE_TARGET;
use zkml_proto::rope::RopeConfig;
use zkml_proto::sumcheck_ext::eval_base_at_ext;
use zkml_proto::transcript::Transcript;
use zkml_proto::wide::{fixed_point_to_field, pow2};
use zkml_proto::{profile, stark::attn::faithful_ext as attnf, stark::mlp::backward_ext as mlpb, stark::mlp::faithful_ext as mlpf};

type B = Goldilocks;
type E = Goldilocks2;

fn rp(n: usize, rng: &mut impl ark_std::rand::Rng) -> Vec<E> {
    (0..n).map(|_| E::new(B::rand(rng), B::rand(rng))).collect()
}
fn mkc(we: &[B], nvv: usize, rng: &mut impl ark_std::rand::Rng) -> EvalClaim<E> {
    let pt = rp(nvv, rng);
    EvalClaim { value: eval_base_at_ext(we, &pt), point: pt }
}
fn wprime(w: &[B], gw: &[B], lr: B) -> Vec<B> {
    (0..w.len()).map(|i| w[i] - lr * gw[i]).collect()
}
/// per-tensor master (fine grid) + fp8 = fp8(master) + field Matrix, one scale.
fn mk_w(n_heads: usize, rows: usize, cols: usize, n_r: usize, n_c: usize, mf: u32, rng: &mut impl ark_std::rand::Rng)
    -> (i32, Vec<Vec<B>>, Vec<Vec<Fp8>>, Vec<Matrix<B>>) {
    let reals: Vec<Vec<f64>> = (0..n_heads).map(|_| (0..rows * cols).map(|_| (f64::rand(rng) - 0.5) * 0.2).collect()).collect();
    let mx = reals.iter().flatten().fold(0.0f64, |a, v| a.max(v.abs()));
    let sc = if mx == 0.0 { 0 } else { (RESCALE_TARGET / mx).log2().floor() as i32 };
    let (mut masters, mut fp8s, mut mats) = (vec![], vec![], vec![]);
    for r in &reals {
        let (mut master, mut fp8) = (Vec::with_capacity(rows * cols), Vec::with_capacity(rows * cols));
        for &v in r {
            let scaled = v * 2f64.powi(sc);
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
}
fn sig(rng: &mut impl ark_std::rand::Rng) -> B {
    let v = i64::from(u16::rand(rng) % 8) - 4;
    if v >= 0 { B::from(v as u64) } else { -B::from((-v) as u64) }
}
fn commit(pcs: &LigeroPcs, e: &[B], nv: usize) -> zkml_proto::hash_pcs::LigeroProverState<B> {
    MultilinearPcs::<B>::commit(pcs, e, nv).0
}

fn main() {
    // Entry point: rayon pool from the cgroup quota, not `nproc`. See src/runtime.rs.
    zkml_proto::runtime::init_rayon_pool();
    // Real Llama-3.2-1B per-layer dims: dm 2048, head_dim 64, d_ff 8192, GQA 32q/8kv.
    // seq 32 (the proven pipeline's padded prompt length).
    let small = std::env::args().any(|a| a == "small");
    let (ns, nm, nd, nf, nq, nkv) = if small { (1, 2, 2, 3, 2, 2) } else { (5, 11, 6, 13, 32, 8) };
    let (s, dm, dh, dff) = (1usize << ns, 1usize << nm, 1usize << nd, 1usize << nf);
    let group = nq / nkv;
    let pcs = LigeroPcs { queries: 40 };
    let mut rng = test_rng();
    let lr = pow2::<B>(-12);
    let mf = 20u32;
    profile::set_enabled(true);
    println!(
        "proven-training per-layer bench: seq {s}, d_model {dm}, head_dim {dh}, d_ff {dff}, {nq}q/{nkv}kv{}",
        if small { "  [SMALL smoke]" } else { "  [REAL 1B per-layer]" }
    );

    // ================= Attention block-backward-SGD =================
    let (s_wq, master_q, wq_fp8, wq_mats) = mk_w(nq, dm, dh, nm, nd, mf, &mut rng);
    let (s_wo, master_o, wo_fp8, wo_mats) = mk_w(nq, dh, dm, nd, nm, mf, &mut rng);
    let (s_wk, master_k, wk_fp8, wk_mats) = mk_w(nkv, dm, dh, nm, nd, mf, &mut rng);
    let (s_wv, master_v, wv_fp8, wv_mats) = mk_w(nkv, dm, dh, nm, nd, mf, &mut rng);
    let x_bf16: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
    let heads_fp8: Vec<attnf::HeadFp8> = (0..nq).map(|h| attnf::HeadFp8 { wq: &wq_fp8[h], s_wq, wo: &wo_fp8[h], s_wo }).collect();
    let kv_fp8: Vec<attnf::KvFp8> = (0..nkv).map(|g| attnf::KvFp8 { wk: &wk_fp8[g], s_wk, wv: &wv_fp8[g], s_wv }).collect();
    let w_fp8_attn = attnf::AttnFp8Weights { heads: &heads_fp8, kv: &kv_fp8 };
    let rope_cfg = RopeConfig::llama_bf16(ns, nd, 0);

    let t = Instant::now();
    let awit = attnf::forward(&x_bf16, &w_fp8_attn, &rope_cfg, ns, nm, nd, nq, nkv);
    let attn_fwd_wit = t.elapsed();
    // committed weights (for the block backward's grad computation).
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
    let weights_attn = attnf::AttnWeights {
        wq: attnf::FusedW { heads: &wq_mats, prover: &wqp, c: &wqc, s: s_wq, n_head_vars: wq_nhv },
        wo: attnf::FusedW { heads: &wo_mats, prover: &wop, c: &woc, s: s_wo, n_head_vars: wo_nhv },
        wk: attnf::FusedW { heads: &wk_mats, prover: &wkp, c: &wkc, s: s_wk, n_head_vars: wk_nhv },
        wv: attnf::FusedW { heads: &wv_mats, prover: &wvp, c: &wvc, s: s_wv, n_head_vars: wv_nhv },
    };
    let grad_out_attn: Vec<B> = (0..s * dm).map(|_| sig(&mut rng)).collect();
    let t = Instant::now();
    let abwd = attnf::AttnFaithfulGqaBwd::new(&awit, &weights_attn, &grad_out_attn);
    let attn_bwd_wit = t.elapsed();
    let attn_sgd_wit = abwd.witness(&awit, lr);
    let wo_t_mat: Vec<Matrix<B>> = (0..nq).map(|h| Matrix::new(zkml_proto::transpose::transpose_evals(&wo_mats[h].evals, nd, nm), nm, nd)).collect();
    let (s_wq_v, s_wo_v, s_wk_v, s_wv_v) = (vec![s_wq; nq], vec![s_wo; nq], vec![s_wk; nkv], vec![s_wv; nkv]);
    let attn_w = attnf::AttnFaithfulGqaMasterWeights {
        wq_fp8_mat: &wq_mats, wq_fp8: &wq_fp8, master_q: &master_q, s_wq: &s_wq_v, wo_fp8: &wo_fp8, master_o: &master_o,
        wo_t_mat: &wo_t_mat, s_wo: &s_wo_v, wk_fp8_mat: &wk_mats, wk_fp8: &wk_fp8, master_k: &master_k, s_wk: &s_wk_v,
        wv_fp8_mat: &wv_mats, wv_fp8: &wv_fp8, master_v: &master_v, s_wv: &s_wv_v, master_frac: mf,
    };
    let wq_p: Vec<_> = (0..nq).map(|h| mkc(&wprime(&master_q[h], &abwd.grad_w_q[h], lr), nm + nd, &mut rng)).collect();
    let wo_p: Vec<_> = (0..nq).map(|h| mkc(&wprime(&master_o[h], &abwd.grad_w_o[h], lr), nd + nm, &mut rng)).collect();
    let wk_p: Vec<_> = (0..nkv).map(|g| mkc(&wprime(&master_k[g], &abwd.grad_w_k[g], lr), nm + nd, &mut rng)).collect();
    let wv_p: Vec<_> = (0..nkv).map(|g| mkc(&wprime(&master_v[g], &abwd.grad_w_v[g], lr), nm + nd, &mut rng)).collect();
    let gx = mkc(&abwd.bw.grad_x, ns + nm, &mut rng);

    profile::reset();
    let t = Instant::now();
    let (_claims, aproof) = attnf::prove_attn_faithful_gqa_bwd_sgd_ext(&attn_sgd_wit, &attn_w, &gx, &wq_p, &wo_p, &wk_p, &wv_p, &mut Transcript::new(b"bench-attn"));
    let attn_prove = t.elapsed();
    let attn_profile = profile::report();
    let _ = &aproof;

    // ================= MLP block-backward-SGD =================
    let (s_gate, mg, wgate_fp8, wgate_mats) = mk_w(1, dm, dff, nm, nf, mf, &mut rng);
    let (s_up, mu, wup_fp8, wup_mats) = mk_w(1, dm, dff, nm, nf, mf, &mut rng);
    let (s_down, md, wdown_fp8, wdown_mats) = mk_w(1, dff, dm, nf, nm, mf, &mut rng);
    let (master_gate, master_up, master_down) = (&mg[0], &mu[0], &md[0]);
    let (wgate_fp8, wup_fp8, wdown_fp8) = (&wgate_fp8[0], &wup_fp8[0], &wdown_fp8[0]);
    let x2_bf16: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
    let w_fp8_mlp = mlpf::MlpFp8Weights { gate: wgate_fp8, s_gate, up: wup_fp8, s_up, down: wdown_fp8, s_down };
    profile::reset();
    let t = Instant::now();
    let mwit = mlpf::forward(&x2_bf16, &w_fp8_mlp, ns, nm, nf);
    let mlp_fwd_wit = t.elapsed();
    let grad_out_mlp: Vec<B> = (0..s * dm).map(|_| sig(&mut rng)).collect();
    let t = Instant::now();
    let mbwd = mlpb::MlpFaithfulBwd::new(&mwit, wgate_fp8, s_gate, wup_fp8, s_up, wdown_fp8, s_down, &grad_out_mlp);
    let mlp_bwd_wit = t.elapsed();
    let mlp_wit_profile = profile::report();
    let mwt = mbwd.witness(&mwit, lr);
    let te = zkml_proto::transpose::transpose_evals;
    let wgate_t_mat = Matrix::new(te(&wgate_mats[0].evals, nm, nf), nf, nm);
    let wup_t_mat = Matrix::new(te(&wup_mats[0].evals, nm, nf), nf, nm);
    let wdown_t_mat = Matrix::new(te(&wdown_mats[0].evals, nf, nm), nm, nf);
    let mlp_w = mlpb::MlpFaithfulBwdSgdWeights {
        wgate_fp8_mat: &wgate_mats[0], wgate_t_mat: &wgate_t_mat, wgate_fp8, master_gate, s_gate,
        wup_fp8_mat: &wup_mats[0], wup_t_mat: &wup_t_mat, wup_fp8, master_up, s_up,
        wdown_fp8, master_down, wdown_t_mat: &wdown_t_mat, s_down, master_frac: mf,
    };
    let wgate_p = mkc(&wprime(master_gate, &mbwd.grad_w_gate, lr), nm + nf, &mut rng);
    let wup_p = mkc(&wprime(master_up, &mbwd.grad_w_up, lr), nm + nf, &mut rng);
    let wdown_p = mkc(&wprime(master_down, &mbwd.grad_w_down, lr), nf + nm, &mut rng);
    let gxm = mkc(&mbwd.grad_x, ns + nm, &mut rng);

    profile::reset();
    let t = Instant::now();
    let (_mc, mproof) = mlpb::prove_mlp_faithful_bwd_sgd_ext(&mwt, &mlp_w, &gxm, &wgate_p, &wup_p, &wdown_p, &mut Transcript::new(b"bench-mlp"));
    let mlp_prove = t.elapsed();
    let mlp_profile = profile::report();
    let _ = (&mproof, commit(&pcs, &awit.x_evals, ns + nm));

    // ================= report =================
    let ms = |d: Duration| d.as_secs_f64() * 1e3;
    println!("\n--- attention block-backward-SGD ---");
    println!("  fwd witness   {:>9.1} ms", ms(attn_fwd_wit));
    println!("  bwd witness   {:>9.1} ms", ms(attn_bwd_wit));
    println!("  PROVE         {:>9.1} ms", ms(attn_prove));
    for (stage, d, calls) in &attn_profile {
        println!("      {:>7.1} ms  {:>5} calls  {}", ms(*d), calls, stage);
    }
    println!("\n--- MLP block-backward-SGD ---");
    println!("  fwd witness   {:>9.1} ms", ms(mlp_fwd_wit));
    println!("  bwd witness   {:>9.1} ms", ms(mlp_bwd_wit));
    for (stage, d, calls) in &mlp_wit_profile {
        println!("      {:>7.1} ms  {:>5} calls  {}", ms(*d), calls, stage);
    }
    println!("  PROVE         {:>9.1} ms", ms(mlp_prove));
    for (stage, d, calls) in &mlp_profile {
        println!("      {:>7.1} ms  {:>5} calls  {}", ms(*d), calls, stage);
    }

    let per_layer_prove = attn_prove + mlp_prove;
    let per_layer_wit = attn_fwd_wit + attn_bwd_wit + mlp_fwd_wit + mlp_bwd_wit;
    let n_layers = 16.0;
    println!("\n--- whole-model extrapolation (16 layers + head + embed ≈ 16×block) ---");
    println!("  per-layer prove        {:>9.1} ms  (attn {:.1} + mlp {:.1})", ms(per_layer_prove), ms(attn_prove), ms(mlp_prove));
    println!("  per-layer witness-gen  {:>9.1} ms", ms(per_layer_wit));
    println!("  ~whole-model prove     {:>9.2} s   (16 × per-layer, head+embed extra)", ms(per_layer_prove) * n_layers / 1e3);
    println!("\nCompare against native FP8 SGD at the same model shape and sequence length.");
}
