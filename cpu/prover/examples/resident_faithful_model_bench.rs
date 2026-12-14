//! Full-GPU-resident FAITHFUL WHOLE-MODEL prove — the Stage-5 overhead harness
//! (see `RESIDENT_PROVER_ARCH.md` §4 assembly + §5 measure). Runs the whole
//! transformer resident faithful prove — `embed → L × (attention block, MLP
//! block) → head`, forward + backward + SGD through ONE `GpuPipeline` — at REAL
//! Llama-3.2-1B dims (d_model 2048, d_ff 8192, d_head 64, 32 q-heads / 8 kv-groups)
//! and reports:
//!   * the TRANSFER LEDGER (H↔D bytes + the round-trips residency eliminates) —
//!     the AUTHORITATIVE residency measure;
//!   * ms/tok (RESIDENT vs PER-OP A/B) — PROVISIONAL / mirror-inflated (see below);
//!   * OVERHEAD = resident ms/tok ÷ native-fp8 ms/tok.
//!
//! ⚠️ HONESTY — the ms/tok is PROVISIONAL. The resident blocks currently chain
//! device-to-device IN THE CPU MODEL; the physical device-pointer flip (no host
//! mirror rebuild) is a SEPARATE in-flight change. So the wall-clock is
//! mirror-inflated until that threading lands. The LEDGER is the authoritative
//! residency measure (on the box it maps 1:1 to cudaMemcpy volume). This bench is
//! structured so the SAME code yields the faithful number once the threading
//! lands — no rework.
//!
//! Native-fp8 denominator: reuse the `stark_train_model_bench` GPU-native fp8
//! constant (0.0736 ms/tok @ L=16 B=64 seq32), or override with ZKML_NATIVE_MS.
//!
//! Run (box, real dims):
//!   ZKML_GPU_RESIDENT=1 ZKML_LAYERS=16 ZKML_BATCH=1,8,64 \
//!     cargo run --release --features cuda_kernels --example resident_faithful_model_bench
//! Run (laptop sanity, tiny — no GPU, CPU-oracle + ledger only):
//!   ZKML_LAYERS=2 ZKML_SEQ_VARS=2 ZKML_D_MODEL_VARS=3 ZKML_D_FF_VARS=4 \
//!   ZKML_D_HEAD_VARS=2 ZKML_Q_HEADS=2 ZKML_KV_HEADS=1 ZKML_VOCAB_VARS=2 \
//!   ZKML_BATCH=1,2 cargo run --release --example resident_faithful_model_bench
//!
//! Env:
//!   ZKML_LAYERS        L transformer layers                          [default 16]
//!   ZKML_BATCH         comma list of batch sizes (tokens = B·2^seq)  [default 1]
//!   ZKML_SEQ_VARS      seq vars (rows = 2^this)                      [default 5 (=32)]
//!   ZKML_D_MODEL_VARS  d_model = 2^this  (real = 11 = 2048)          [default 11]
//!   ZKML_D_FF_VARS     d_ff    = 2^this  (real = 13 = 8192)          [default 13]
//!   ZKML_D_HEAD_VARS   d_head  = 2^this  (real = 6 = 64)             [default 6]
//!   ZKML_Q_HEADS       q-heads (real = 32)                           [default 32]
//!   ZKML_KV_HEADS      kv-groups (real = 8)                          [default 8]
//!   ZKML_VOCAB_VARS    vocab   = 2^this  (kept small for the harness) [default 7]
//!   ZKML_NATIVE_MS     native-fp8 ms/tok denominator override
//!   ZKML_GPU_RESIDENT  informational; the bench ALWAYS runs both paths for the A/B.

use std::time::{Duration, Instant};
use zkml_proto::resident::model::faithful::{
    build_faithful_model, resident_faithful_model, resident_faithful_model_batched, FaithfulModelOutcome, ModelRandom,
};

fn env_usize(k: &str, default: usize) -> usize {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn main() {
    // Entry point: rayon pool from the cgroup quota, not `nproc`. See src/runtime.rs.
    zkml_proto::runtime::init_rayon_pool();
    let ms = |d: Duration| d.as_secs_f64() * 1e3;
    let l = env_usize("ZKML_LAYERS", 16).max(1);
    let ns = env_usize("ZKML_SEQ_VARS", 5);
    let nm = env_usize("ZKML_D_MODEL_VARS", 11);
    let nf = env_usize("ZKML_D_FF_VARS", 13);
    let nd = env_usize("ZKML_D_HEAD_VARS", 6);
    let nq = env_usize("ZKML_Q_HEADS", 32);
    let nkv = env_usize("ZKML_KV_HEADS", 8);
    let nvoc = env_usize("ZKML_VOCAB_VARS", 7);
    let batches: Vec<usize> = std::env::var("ZKML_BATCH")
        .ok()
        .map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).filter(|&b: &usize| b >= 1).collect())
        .filter(|v: &Vec<usize>| !v.is_empty())
        .unwrap_or_else(|| vec![1]);
    let rows = 1usize << ns;

    // GPU-native fp8 denominator (from stark_train_model_bench: 0.0736 ms/tok @
    // L=16 B=64 seq32), or override.
    // ONE read decides both the denominator and the label naming its source. It
    // used to be two, and they disagreed whenever the value did not parse:
    // `ZKML_NATIVE_MS=fast` printed `native=ZKML_NATIVE_MS` over the BUILT-IN
    // 0.0736. A denominator is a number, so `0` is not special-cased.
    let native_override = std::env::var("ZKML_NATIVE_MS").ok().and_then(|v| v.parse::<f64>().ok());
    let native_ms = native_override.unwrap_or(0.0736);
    let native_src = if native_override.is_some() { "ZKML_NATIVE_MS" } else { "fp8 @L16 B64 seq32" };

    let resident_env = std::env::var("ZKML_GPU_RESIDENT").unwrap_or_else(|_| "(unset)".into());
    println!("resident FAITHFUL WHOLE-MODEL prove — embed -> L x (attn block, mlp block) -> head");
    println!(
        "  d_model 2^{nm}={}, d_ff 2^{nf}={}, d_head 2^{nd}={}, {nq}q/{nkv}kv, seq 2^{ns}={rows}, vocab 2^{nvoc}={}, L={l}",
        1usize << nm, 1usize << nf, 1usize << nd, 1usize << nvoc
    );
    println!("  ZKML_GPU_RESIDENT={resident_env} (informational — bench runs BOTH paths for the A/B)");
    #[cfg(feature = "cuda_kernels")]
    println!("  build: cuda_kernels ON — resident ops run the device kernels");
    #[cfg(not(feature = "cuda_kernels"))]
    println!("  build: CPU-oracle (no cuda_kernels) — ms/tok is host-mirror PROVISIONAL; the LEDGER is authoritative");
    println!("  ⚠️  ms/tok is PROVISIONAL (mirror-inflated) until the device-pointer flip lands; LEDGER is authoritative\n");

    let t0 = Instant::now();
    let model = build_faithful_model(l, ns, nm, nd, nf, nq, nkv, nvoc);
    let rnd = ModelRandom::new(&model, 0xA55E);
    println!("  built model in {:.1} ms\n", ms(t0.elapsed()));

    let run = |resident: bool| -> FaithfulModelOutcome { resident_faithful_model(&model, &rnd, resident, b"faithful-model-bench") };

    // Warm + correctness cross-check (both paths must produce the SAME claims).
    // Under no-mirror TIMING (ZKML_TIMING_ONLY) the resident run keeps EMPTY mirrors
    // by design, so its host-side logits/grad/claims are unpopulated — skip the A/B
    // cross-check there (correctness is covered by the lib gates + non-timing bench).
    let timing = zkml_proto::runtime::flag("ZKML_TIMING_ONLY");
    let res0 = run(true);
    // The per-op (CPU-mirror) arm is prohibitive at real vocab (2^17 unembed on
    // CPU) and is NOT needed for the overhead-÷-native number — skip it entirely
    // under timing (correctness is the lib gates + the non-timing bench).
    let per0 = if timing { None } else { Some(run(false)) };
    if !timing {
        let per0 = per0.as_ref().unwrap();
        assert!(res0.all_verified, "resident faithful model must verify");
        assert!(per0.all_verified, "per-op faithful model must verify");
        assert_eq!(res0.logits, per0.logits, "A/B logits mismatch");
        assert_eq!(res0.grad_x0, per0.grad_x0, "A/B grad_x0 mismatch");
        for (a, b) in res0.claims.iter().zip(&per0.claims) {
            assert_eq!(a.claimed_sum, b.claimed_sum, "A/B claim mismatch");
        }
        println!(
            "  correctness: both paths VERIFY ({} block claims) and are bit-identical\n",
            res0.claims.len()
        );
    } else {
        println!("  TIMING mode: correctness + per-op arm skipped (resident mirrors empty by design; see gates)\n");
    }

    // ---- the transfer LEDGER (the authoritative residency measure) -----------
    let rl = res0.ledger;
    let pl = per0.as_ref().map(|p| p.ledger).unwrap_or_default();
    let mib = |b: usize| b as f64 / (1024.0 * 1024.0);
    println!("--- transfer ledger (bytes crossing PCIe, whole model) — AUTHORITATIVE ---");
    println!(
        "  RESIDENT  H->D {:>13} B ({} calls)  D->H {:>9} B ({} calls)  total {:>13} B ({:.2} MiB)",
        rl.h2d_bytes, rl.h2d_calls, rl.d2h_bytes, rl.d2h_calls, rl.total_bytes(), mib(rl.total_bytes())
    );
    if !timing {
        println!(
            "  PER-OP    H->D {:>13} B ({} calls)  D->H {:>9} B ({} calls)  total {:>13} B ({:.2} MiB)",
            pl.h2d_bytes, pl.h2d_calls, pl.d2h_bytes, pl.d2h_calls, pl.total_bytes(), mib(pl.total_bytes())
        );
    }
    println!(
        "  RESIDENT D->H = {} B = exactly the {} sum-check round-polys (3x16 B each) — NO O(2^n) buffer returns",
        rl.d2h_bytes, res0.total_rounds
    );
    println!(
        "  softmax REVEALS (denominators + requant q/rem + dsoftmax dots) = {} B ({:.2} MiB) — absorbed into the",
        res0.reveal_d2h_bytes, mib(res0.reveal_d2h_bytes)
    );
    println!("    transcript, accounted SEPARATELY (NOT a residency round-trip)");
    if !timing {
        let eliminated = pl.total_bytes() - rl.total_bytes();
        println!(
            "  round-trips ELIMINATED by inter-layer residency: {:>13} B ({:.2} MiB) — the activations/adjoints the",
            eliminated, mib(eliminated)
        );
        println!("    per-op path re-crosses between layers/blocks (H->D + D->H each)");
    }
    println!(
        "  when RESIDENT, only one-time weights/inputs ({:.2} MiB H->D) + FS scalars ({} B D->H) cross\n",
        mib(rl.h2d_bytes), rl.d2h_bytes
    );

    // ---- timing A/B across batch — REAL batch (weight side amortized) --------
    // Each B is a REAL data-parallel batch of B DISTINCT token sequences sharing
    // ONE set of weights (uploaded + master-cast ONCE), summed weight-grads, ONE
    // SGD update — NOT B repeats of a single-sequence prove. So the weight-side
    // work is paid once regardless of B and ms/tok should DROP as B grows (exactly
    // the amortization a native data-parallel prover captures). Only the per-seq
    // ACTIVATION sum-checks repeat B times.
    let voc = 1usize << nvoc;
    let make_batch = |b: usize| -> Vec<Vec<usize>> {
        (0..b).map(|i| (0..rows).map(|pos| (pos + 2 * i + 1) % voc).collect()).collect()
    };
    println!("--- prove-time A/B (ms/token; token = one row of one model pass) — REAL BATCH, PROVISIONAL wall-clock ---");
    println!(
        "  {:>4}  {:>13}  {:>13}  {:>11}  {:>11}  {:>7}  {:>10}",
        "B", "resident ms", "per-op ms", "res ms/tok", "per ms/tok", "ratio", "OVERHEAD"
    );
    for &b in &batches {
        let tokens_batch = make_batch(b);
        zkml_proto::profile::reset();
        let t0 = Instant::now();
        let bo = resident_faithful_model_batched(&model, &tokens_batch, &rnd, true, b"faithful-model-bench");
        std::hint::black_box(&bo.logits);
        let res_t = t0.elapsed();
        // ZKML_PROFILE=1: dump the per-stage bucket breakdown for this B so the
        // dominant cost (activation sum-checks vs witness GEMMs vs reveals) is
        // visible — the data that sizes the batch-B sum-check-batching lever.
        if zkml_proto::runtime::flag("ZKML_PROFILE") {
            zkml_proto::profile::print_report(&format!("resident batched B={b}"), res_t);
            // M0: 63% of this path's wall was UNKEYED. `res.*` (device ops / CPU
            // models) and `hst.*` (host glue between them) are the leaf keys; the
            // residue is the acceptance criterion for the breakdown.
            zkml_proto::profile::print_residue(res_t, zkml_proto::profile::RESIDENT_LEAF_PREFIXES);
        }
        // Per-op (round-tripped hand-offs) arm — same real batch, residency OFF.
        // Skipped under timing (prohibitive at real vocab; not needed for the
        // overhead-÷-native number).
        let per_t = if timing {
            Duration::ZERO
        } else {
            let t0 = Instant::now();
            let bo = resident_faithful_model_batched(&model, &tokens_batch, &rnd, false, b"faithful-model-bench");
            std::hint::black_box(&bo.logits);
            t0.elapsed()
        };

        let toks = (b * rows) as f64;
        let res_pt = ms(res_t) / toks;
        let per_pt = ms(per_t) / toks;
        let ratio = if res_pt > 0.0 { per_pt / res_pt } else { 0.0 };
        let overhead = res_pt / native_ms;
        println!(
            "  {:>4}  {:>13.1}  {:>13.1}  {:>11.4}  {:>11.4}  {:>6.2}x  {:>9.0}x",
            b, ms(res_t), ms(per_t), res_pt, per_pt, ratio, overhead
        );
    }
    println!(
        "\n  OVERHEAD = resident ms/tok / {native_ms:.4} ms/tok native-fp8 ({native_src})."
    );
    println!("  REAL BATCH: weights uploaded + master-cast ONCE, weight-grads summed, ONE SGD — so ms/tok");
    println!("  falls with B (weight side amortized), matching native data-parallel economy. Per-seq");
    println!("  activation sum-checks stay per-token. The ms/tok (hence OVERHEAD) is PROVISIONAL");
    println!("  (mirror-inflated) until the device-only threading lands under these same GpuPipeline ops;");
    println!("  the LEDGER above is the authoritative residency measure (1:1 with cudaMemcpy on the box).");
}
