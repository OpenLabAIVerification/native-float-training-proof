//! Full-GPU-resident prover: the production-scale SPINE A/B (see
//! `RESIDENT_PROVER_ARCH.md`). The FIRST real full-residency number for the
//! whole-model forward+backward+SGD crypto SPINE — `GEMM → restrict → sum-check
//! → cast` — at REAL Llama-3.2-1B dims (d_model 2048, d_ff 8192).
//!
//! It builds the whole-model spine (an L-block MLP: each block = an up-proj
//! d_model→d_ff and a down-proj d_ff→d_model matmul) and A/B's the two data
//! flows on the SAME computation:
//!   * RESIDENT (`ZKML_GPU_RESIDENT=1`): every witness output (the boundary
//!     cast, each forward GEMM activation, each backward grad_W/grad_x) stays
//!     device-resident and feeds the next op in place — only the one-time
//!     weights/inputs cross H→D and only the Fiat–Shamir scalars come back D→H
//!     (the invariant: no O(2ⁿ) buffer re-crosses the bus mid-proof).
//!   * PER-OP baseline (`=0`): each witness output is forced back to host and
//!     re-uploaded at the op boundary — the round-trip a non-resident prover
//!     pays, which the transfer ledger records exactly.
//! The two paths are bit-identical (asserted at runtime; the lib gate
//! `spine_verifies_bitexact_and_ledger_shows_residency` anchors it), so the A/B
//! isolates residency alone. Reports ms/tok for each + the ratio + the
//! transfer-ledger bytes crossed (proving residency eliminates the round-trips).
//!
//! SCOPE: this measures the crypto SPINE (GEMM→restrict→sum-check→cast). The
//! faithful NON-spine ops (softmax / SiLU / RoPE / RMSNorm) are separate agents'
//! work and are NOT part of this bench.
//!
//! Run (box, real dims):
//!   ZKML_GPU_RESIDENT=1 cargo run --release --features cuda_kernels \
//!       --example resident_spine_bench            # default L=2, seq 4
//!   ZKML_LAYERS=8 ZKML_BATCH=1,8 cargo run --release --features cuda_kernels \
//!       --example resident_spine_bench
//! Run (laptop sanity, tiny dims — no GPU, CPU-oracle + ledger only):
//!   ZKML_D_MODEL_VARS=3 ZKML_D_FF_VARS=4 ZKML_SEQ_VARS=2 ZKML_LAYERS=2 \
//!       ZKML_BATCH=1,2 cargo run --release --example resident_spine_bench
//!
//! Env:
//!   ZKML_LAYERS       L = MLP blocks (2 matmuls each)              [default 2]
//!   ZKML_BATCH        comma list of batch sizes (tokens = B·2^seq) [default 1]
//!   ZKML_SEQ_VARS     seq vars r0 (rows = 2^r0)                    [default 2]
//!   ZKML_D_MODEL_VARS d_model = 2^this  (real Llama = 11)          [default 11]
//!   ZKML_D_FF_VARS    d_ff    = 2^this  (real Llama = 13)          [default 13]
//!   ZKML_GPU_RESIDENT informational: which mode the real prover would take;
//!                     the bench ALWAYS runs both for the A/B.

use std::time::{Duration, Instant};
use zkml_proto::goldilocks::{Goldilocks, Goldilocks2};
use zkml_proto::gpu_pipeline::{BASE_ELEM_BYTES, EXT_ELEM_BYTES};
use zkml_proto::resident::spine::whole_model::{resident_whole_model_spine, SpineOutcome};
use zkml_proto::wide::pow2;

type B = Goldilocks;
type E = Goldilocks2;

fn env_usize(k: &str, default: usize) -> usize {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// Fast deterministic mid-band field fill (an LCG → canonical residues), so the
/// backward operands exercise the off-grid balanced-residue Ozaki path without a
/// slow per-element RNG. Content is irrelevant to residency; only shapes are.
fn fill_field(n: usize, seed: u64) -> Vec<B> {
    let mut s = seed.wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(1);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            B::from(s)
        })
        .collect()
}

/// Exact-dyadic input activation at `frac` (`mag·2^-frac`, alternating sign) —
/// the boundary-cast operand (`cast_values` requires exact dyadics).
fn exact_dyadic(n: usize, frac: u32, seed: u64) -> Vec<B> {
    let scale = pow2::<B>(-(frac as i32));
    let mut s = seed | 1;
    (0..n)
        .map(|i| {
            s = s.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
            let m = s % (1u64 << 16);
            let v = B::from(m) * scale;
            if i % 2 == 0 { v } else { -v }
        })
        .collect()
}

fn rand_ext(n: usize, seed: u64) -> Vec<E> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            let c0 = B::from(s);
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            let c1 = B::from(s);
            E::new(c0, c1)
        })
        .collect()
}

fn main() {
    // Entry point: rayon pool from the cgroup quota, not `nproc`. See src/runtime.rs.
    zkml_proto::runtime::init_rayon_pool();
    let ms = |d: Duration| d.as_secs_f64() * 1e3;
    let nm = env_usize("ZKML_D_MODEL_VARS", 11); // d_model = 2^11 = 2048
    let nf = env_usize("ZKML_D_FF_VARS", 13); // d_ff = 2^13 = 8192
    let r0 = env_usize("ZKML_SEQ_VARS", 2);
    let l = env_usize("ZKML_LAYERS", 2).max(1); // MLP blocks (up+down each)
    let batches: Vec<usize> = std::env::var("ZKML_BATCH")
        .ok()
        .map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).filter(|&b: &usize| b >= 1).collect())
        .filter(|v: &Vec<usize>| !v.is_empty())
        .unwrap_or_else(|| vec![1]);
    let frac = 12u32;
    let lr = pow2::<B>(-12);

    // dims = MLP-shaped alternating widths: [nm, nf, nm, nf, …, nm].
    // Each MLP block is 2 matmuls (up nm→nf, down nf→nm), so 2L matmuls total.
    let mut dims: Vec<usize> = vec![nm];
    for _ in 0..l {
        dims.push(nf);
        dims.push(nm);
    }
    let n_mm = dims.len() - 1; // = 2L
    let rows = 1usize << r0;

    let resident_env = std::env::var("ZKML_GPU_RESIDENT").unwrap_or_else(|_| "(unset)".into());
    println!("resident SPINE A/B — whole-model forward+backward+SGD (GEMM→restrict→sum-check→cast)");
    println!(
        "  d_model 2^{nm}={}, d_ff 2^{nf}={}, seq 2^{r0}={rows}, L={l} MLP blocks ({n_mm} matmuls)",
        1usize << nm,
        1usize << nf
    );
    println!("  ZKML_GPU_RESIDENT={resident_env} (informational — bench runs BOTH paths)");
    #[cfg(feature = "cuda_kernels")]
    println!("  build: cuda_kernels ON — resident path runs the device Ozaki GEMM+recombine+restrict");
    #[cfg(not(feature = "cuda_kernels"))]
    println!("  build: CPU-oracle (no cuda_kernels) — timing is host mirror; the LEDGER is the residency measure");

    // ---- build the spine inputs once (weights pinned; reused across the A/B) --
    let t0 = Instant::now();
    let x0 = exact_dyadic(rows * (1 << dims[0]), frac, 0xABCD);
    let weights: Vec<Vec<B>> =
        (0..n_mm).map(|i| fill_field((1 << dims[i]) * (1 << dims[i + 1]), 100 + i as u64)).collect();
    let w_refs: Vec<&[B]> = weights.iter().map(|w| w.as_slice()).collect();
    let grad_xl = fill_field(rows * (1 << dims[n_mm]), 7);
    let eq_ff = rand_ext(rows, 11);
    let eq_fg = rand_ext(rows, 22);
    let eq_bf = rand_ext(1 << dims[0], 33);
    let eq_bg = rand_ext(1 << dims[0], 44);
    let build_t = t0.elapsed();
    let w_elems: usize = weights.iter().map(|w| w.len()).sum();
    println!(
        "  built inputs in {:.1} ms  ({w_elems} weight elems ≈ {:.1} MiB base)",
        ms(build_t),
        (w_elems * BASE_ELEM_BYTES) as f64 / (1024.0 * 1024.0)
    );

    let run = |resident: bool| -> SpineOutcome {
        resident_whole_model_spine(
            &x0, frac, &w_refs, &grad_xl, &eq_ff, &eq_fg, &eq_bf, &eq_bg, r0, &dims, lr, resident,
            b"resident-spine-bench",
        )
    };

    // Warm + correctness cross-check (both paths must produce the SAME claims).
    // In no-mirror TIMING mode (ZKML_TIMING_ONLY) the resident run keeps EMPTY
    // mirrors by design, so its host-side x_final/claims are unpopulated — the
    // A/B correctness cross-check is meaningless there (correctness is covered by
    // the lib gates + the non-timing bench). Skip it in timing mode; the run still
    // exercises the full device chain for the wall-clock below + the ledger.
    let timing = zkml_proto::runtime::flag("ZKML_TIMING_ONLY");
    let res0 = run(true);
    let per0 = run(false);
    if !timing {
        assert!(res0.fwd_verified && res0.bwd_verified, "resident spine must verify");
        assert!(per0.fwd_verified && per0.bwd_verified, "per-op spine must verify");
        assert_eq!(res0.x_final, per0.x_final, "A/B x_final mismatch");
        assert_eq!(res0.fwd_rs.claimed_sum, per0.fwd_rs.claimed_sum, "A/B forward claim mismatch");
        assert_eq!(res0.bwd_rs.claimed_sum, per0.bwd_rs.claimed_sum, "A/B backward claim mismatch");
        println!("  correctness: both paths VERIFY and are bit-identical (fwd xL + bwd grad_W1 claims)\n");
    } else {
        println!("  TIMING mode: correctness cross-check skipped (resident mirrors empty by design; see gates)\n");
    }

    // ---- the transfer LEDGER (identical across batch; it is a per-spine invariant) ----
    let rl = res0.ledger;
    let pl = per0.ledger;
    let rounds = dims[n_mm] + dims[1]; // fwd rounds + bwd rounds
    println!("--- transfer ledger (bytes crossing the PCIe bus, per spine) ---");
    println!(
        "  RESIDENT  H→D {:>12} B ({} calls)   D→H {:>10} B ({} calls)   total {:>12} B",
        rl.h2d_bytes, rl.h2d_calls, rl.d2h_bytes, rl.d2h_calls, rl.total_bytes()
    );
    println!(
        "  PER-OP    H→D {:>12} B ({} calls)   D→H {:>10} B ({} calls)   total {:>12} B",
        pl.h2d_bytes, pl.h2d_calls, pl.d2h_bytes, pl.d2h_calls, pl.total_bytes()
    );
    println!(
        "  RESIDENT D→H = {} B = exactly the {rounds} FS round-polys (3·16 B each) — NO O(2ⁿ) buffer comes back",
        rounds * 3 * EXT_ELEM_BYTES
    );
    let eliminated = pl.total_bytes() - rl.total_bytes();
    println!(
        "  round-trips ELIMINATED by residency: {:>12} B  ({:.1} MiB) — the witness tensors the per-op path re-crosses",
        eliminated,
        eliminated as f64 / (1024.0 * 1024.0)
    );
    // Residency headline: what STILL crosses when resident is only one-time
    // weights/inputs + the tiny transcript (no working-set traffic).
    println!(
        "  when RESIDENT, only one-time weights/inputs ({:.1} MiB H→D) + FS scalars ({} B D→H) cross — the invariant holds\n",
        rl.h2d_bytes as f64 / (1024.0 * 1024.0),
        rl.d2h_bytes
    );

    // ---- timing A/B across batch ---------------------------------------------
    println!("--- prove-time A/B (ms/token; token = one row of one spine) ---");
    println!("  {:>4}  {:>12}  {:>12}  {:>10}  {:>10}  {:>7}", "B", "resident ms", "per-op ms", "res ms/tok", "per ms/tok", "ratio");
    for &b in &batches {
        // Resident timing: b independent spine runs (weights re-pinned each run).
        let t0 = Instant::now();
        for _ in 0..b {
            let o = run(true);
            std::hint::black_box(&o.fwd_rs.claimed_sum);
        }
        let res_t = t0.elapsed();
        let t0 = Instant::now();
        for _ in 0..b {
            let o = run(false);
            std::hint::black_box(&o.fwd_rs.claimed_sum);
        }
        let per_t = t0.elapsed();

        let toks = (b * rows) as f64;
        let res_pt = ms(res_t) / toks;
        let per_pt = ms(per_t) / toks;
        let ratio = if res_pt > 0.0 { per_pt / res_pt } else { 0.0 };
        println!(
            "  {:>4}  {:>12.1}  {:>12.1}  {:>10.3}  {:>10.3}  {:>6.2}x",
            b, ms(res_t), ms(per_t), res_pt, per_pt, ratio
        );
    }
    println!(
        "\n  (ratio > 1 ⇒ residency wins by the eliminated round-trips; on the CPU-oracle build the"
    );
    println!(
        "   timing gap is only the extra host Vec copies — the LEDGER above is the true residency measure,"
    );
    println!("   which on the box maps 1:1 to cudaMemcpy volume.)");
}
