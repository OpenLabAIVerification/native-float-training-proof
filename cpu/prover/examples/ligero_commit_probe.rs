//! Commit-phase probe for the sound resident prover: the commit-size INVENTORY
//! plus a per-size A/B of one-launch-per-commit vs the batched
//! [`LigeroPcs::commit_many_gpu`].
//!
//! WHY. A box run of `resident_sound_inference_bench` at real Llama-3.2-1B dims
//! (L=16) spends 56.7 s of an 86.9 s wall in `setup.commit` over 1330 calls
//! (~43 ms each). Weight commits are amortized away for INFERENCE, but they are
//! RE-PAID on every optimizer step for TRAINING, so that 56.7 s is a per-step
//! tax on the next arc of the project. This probe answers the two questions that
//! decide what to do about it:
//!
//!   1. WHERE does the work sit — a few huge commits, or a swarm of tiny ones?
//!      (`INVENTORY` below; derived exactly from the dims, no GPU needed.)
//!   2. Is the per-commit cost SIZE-PROPORTIONAL or a FIXED overhead?
//!      (`A/B` below: ns per element at each size, separate vs batched. A fixed
//!      per-commit cost shows up as ns/element exploding at the small sizes and
//!      as a large batched speedup there; a throughput wall shows up as a flat
//!      ns/element and a batched speedup near 1.)
//!
//! Run (GPU box):
//!   ZKML_PROFILE=1 cargo run --release --example ligero_commit_probe \
//!       --features cuda_kernels
//! The `ZKML_PROFILE=1` report additionally splits each commit into
//! `commit.pad` / `commit.gpu.encode` / `commit.finish` / `commit.register`,
//! which is the attribution of the 43 ms.
//!
//! Dims come from the same env knobs as the resident benches; the defaults ARE
//! the real 1B shape (L=16).

use std::time::Instant;
use zkml_proto::goldilocks::Goldilocks as B;
use zkml_proto::hash_pcs::{MultilinearPcsProve, LigeroPcs, MultilinearPcs};

fn env_usize(k: &str, d: usize) -> usize {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

/// One row of the commit inventory: `count` commits of `n_vars` variables.
struct Row {
    n_vars: usize,
    count: usize,
    /// How many of them the prover commits in ONE batch (the A/B group size).
    group: usize,
    what: &'static str,
}

fn main() {
    // Entry point: rayon pool from the cgroup quota, not `nproc`. See src/runtime.rs.
    zkml_proto::runtime::init_rayon_pool();
    let n_layers = env_usize("ZKML_LAYERS", 16);
    let ns = env_usize("ZKML_SEQ_VARS", 5);
    let nm = env_usize("ZKML_D_MODEL_VARS", 11);
    let nf = env_usize("ZKML_D_FF_VARS", 13);
    let nd = env_usize("ZKML_HEAD_VARS", 6);
    let nq = env_usize("ZKML_Q_HEADS", 32);
    let nkv = env_usize("ZKML_KV_HEADS", 8);
    let nv = env_usize("ZKML_VOCAB_VARS", 17);

    // Exactly the commits `resident::model::sound::prove_model_sound` issues, in
    // its canonical order: x0, W_unemb, then per layer Wq/Wo (n_q_heads each),
    // Wk/Wv (n_kv_heads each), gate/up/down.
    let rows = vec![
        Row { n_vars: ns + nm, count: 1, group: 1, what: "x0 (embedded input)" },
        Row { n_vars: nm + nv, count: 1, group: 1, what: "W_unemb" },
        Row {
            n_vars: nm + nd,
            count: n_layers * 2 * (nq + nkv),
            group: 2 * (nq + nkv),
            what: "Wq/Wo/Wk/Wv (per head)",
        },
        Row { n_vars: nm + nf, count: n_layers * 3, group: 3, what: "gate/up/down" },
    ];
    let total_calls: usize = rows.iter().map(|r| r.count).sum();
    let total_elems: u128 = rows.iter().map(|r| r.count as u128 * (1u128 << r.n_vars)).sum();

    println!(
        "INVENTORY  L={n_layers} s=2^{ns} d_model=2^{nm} d_ff=2^{nf} d_head=2^{nd} \
         {nq}q/{nkv}kv vocab=2^{nv}"
    );
    println!(
        "{:<26} {:>8} {:>7} {:>14} {:>16} {:>8} {:>8}",
        "what", "n_vars", "count", "elems each", "elems total", "%calls", "%data"
    );
    let mut by_vars: Vec<(usize, usize, usize)> = Vec::new();
    for r in &rows {
        let each = 1u128 << r.n_vars;
        let tot = each * r.count as u128;
        println!(
            "{:<26} {:>8} {:>7} {:>14} {:>16} {:>7.1}% {:>7.1}%",
            r.what,
            r.n_vars,
            r.count,
            each,
            tot,
            100.0 * r.count as f64 / total_calls as f64,
            100.0 * tot as f64 / total_elems as f64,
        );
        match by_vars.iter_mut().find(|(v, _, _)| *v == r.n_vars) {
            Some((_, c, g)) => {
                *c += r.count;
                *g = (*g).max(r.group);
            }
            None => by_vars.push((r.n_vars, r.count, r.group)),
        }
    }
    println!("{:<26} {:>8} {:>7} {:>14} {:>16}", "TOTAL", "", total_calls, "", total_elems);
    println!(
        "  (if setup.commit were 56.73 s over {total_calls} calls: {:.1} ms/call, \
         {:.1} ns/element)",
        56.73e3 / total_calls as f64,
        56.73e9 / total_elems as f64,
    );

    // ---- A/B: separate vs batched, per distinct size ----
    let max_vars = env_usize("ZKML_PROBE_MAX_VARS", 24);
    // Cap the sample so each arm's transient state stays around a GiB.
    let elem_budget: u128 = 1u128 << env_usize("ZKML_PROBE_ELEM_VARS", 27);
    let pcs = LigeroPcs { queries: 40 };
    by_vars.sort();

    println!("\nA/B  separate (one launch per commit) vs batched (one launch per group)");
    println!("     group = the batch size the prover actually uses (per LAYER, not per model)");
    println!(
        "{:>7} {:>7} {:>12} {:>12} {:>11} {:>11} {:>8} {:>12}",
        "n_vars", "sample", "separate", "batched", "ns/elt sep", "ns/elt bat", "speedup", "model saving"
    );
    for (n_vars, count, group) in &by_vars {
        if *n_vars > max_vars {
            println!("{n_vars:>7} {:>7} {:>12}", count, "SKIPPED (> ZKML_PROBE_MAX_VARS)");
            continue;
        }
        let n = 1usize << n_vars;
        let sample = (*group).min(((elem_budget / n as u128) as usize).max(1));
        // Distinct, dyadic-looking data (the values do not affect commit cost).
        let polys: Vec<Vec<B>> = (0..sample)
            .map(|k| (0..n).map(|i| B::from(((i as u64 + 1).wrapping_mul(k as u64 + 3)) % 251)).collect())
            .collect();
        let refs: Vec<&[B]> = polys.iter().map(|p| p.as_slice()).collect();

        // warm (device tables, allocator)
        let _ = commit_one(&pcs, refs[0], *n_vars);

        let t = Instant::now();
        let sep: Vec<_> = refs.iter().map(|p| commit_one(&pcs, p, *n_vars)).collect();
        let t_sep = t.elapsed();

        let t = Instant::now();
        let bat = commit_batch(&pcs, &refs, *n_vars);
        let t_bat = t.elapsed();

        // Bit-exactness is the whole premise: batching must not change a root.
        for (i, ((_, bc), (_, sc))) in bat.iter().zip(&sep).enumerate() {
            assert_eq!(bc.root, sc.root, "n_vars={n_vars} poly {i}: batched root != separate root");
        }

        let elems = (sample as f64) * (n as f64);
        // Extrapolate the saving to the whole inventory row.
        let scale = *count as f64 / sample as f64;
        println!(
            "{:>7} {:>7} {:>12.3?} {:>12.3?} {:>11.1} {:>11.1} {:>7.2}x {:>11.2}s",
            n_vars,
            sample,
            t_sep,
            t_bat,
            t_sep.as_secs_f64() * 1e9 / elems,
            t_bat.as_secs_f64() * 1e9 / elems,
            t_sep.as_secs_f64() / t_bat.as_secs_f64(),
            (t_sep.as_secs_f64() - t_bat.as_secs_f64()) * scale,
        );
    }

    if let Some(rss) = zkml_proto::profile::peak_rss_bytes() {
        println!("\npeak RSS {:.2} GiB", rss as f64 / (1024.0 * 1024.0 * 1024.0));
    }
    if zkml_proto::runtime::flag("ZKML_PROFILE") {
        zkml_proto::profile::print_report("ligero commit probe", std::time::Duration::ZERO);
    }
}

type Committed = (zkml_proto::hash_pcs::LigeroProverState<B>, zkml_proto::hash_pcs::LigeroCommitment);

fn commit_one(pcs: &LigeroPcs, evals: &[B], n_vars: usize) -> Committed {
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    {
        pcs.commit_gpu(evals, n_vars, false)
    }
    #[cfg(not(any(feature = "cuda", feature = "cuda_kernels")))]
    {
        MultilinearPcs::<B>::commit(pcs, evals, n_vars)
    }
}

fn commit_batch(pcs: &LigeroPcs, polys: &[&[B]], n_vars: usize) -> Vec<Committed> {
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    {
        pcs.commit_many_gpu(polys, n_vars, false)
    }
    #[cfg(not(any(feature = "cuda", feature = "cuda_kernels")))]
    {
        pcs.commit_many(polys, n_vars, false)
    }
}
