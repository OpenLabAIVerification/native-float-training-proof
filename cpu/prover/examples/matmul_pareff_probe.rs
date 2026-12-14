//! LEAF PROBE for `matmul.rs::matmul_field` — the `res.witness_gemm` hot path.
//!
//! Measured 2026-08-18: `res.witness_gemm` is **88.4% of the witness phase** and
//! the witness phase is **79% of the run** at L=2 / seq 512 / real 1B widths, so
//! it alone is ~81% of prove+witness. A whole-bench 1-thread arm costs ~20 min a
//! rep and is polluted by whatever else shares the laptop; this probe runs the
//! same function at the same shapes in seconds, so the 1-vs-22-thread ratio can
//! be taken back-to-back inside one quiet window.
//!
//! Shapes are the real forward's, from `resident::model::faithful_inference`:
//!   qkvo    (s x 2048) x (2048 x 2048)   a_row_vars = n_s_vars
//!   mlp_up  (s x 2048) x (2048 x 8192)
//!   mlp_dn  (s x 8192) x (8192 x 2048)
//!   unemb   (s x 2048) x (2048 x 131072)
//!   attn_qk (s x   64) x (  64 x s)
//!
//! `ZKML_PROBE_SEQ_VARS` (default 9) picks the sequence length; every call site
//! in the forward passes `dims.n_s_vars` as `a_row_vars`, which is what makes
//! this the axis the GEMM's rayon split runs over.
use std::time::Instant;
use zkml_proto::goldilocks::Goldilocks as B;

fn main() {
    zkml_proto::runtime::init_rayon_pool();
    let sv: usize = std::env::var("ZKML_PROBE_SEQ_VARS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(9);
    let reps: usize = std::env::var("ZKML_PROBE_REPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3);
    // Same deterministic hash-derived fixture the sound bench uses, so the
    // operands are dense and zero-mean (a sparse fixture would let the
    // `a_ik.is_zero()` skip in `matmul_field` fake a speedup).
    let mk = |n: usize, seed: u64| -> Vec<B> {
        (0..n as u64)
            .map(|i| B::from((i.wrapping_add(seed).wrapping_mul(2654435761) >> 11) % 4096 + 1))
            .collect()
    };

    // THE DISCRIMINATOR IS `B`'s FOOTPRINT, not the shape's size. `matmul_field`
    // parallelises over rows of `A` and keeps `k` as the MIDDLE loop, so for each
    // output row it re-streams the whole of `B`. Whether that is free or fatal
    // depends on where `B` lives:
    //
    //   attn_qk  B =   64 x 512 x 8 B =  256 KiB  -> fits L2 (18 MiB)  COMPUTE-bound
    //   qkvo     B = 2048 x2048 x 8 B =   32 MiB  -> just past L3 (24 MiB)
    //   mlp_up   B = 2048 x8192 x 8 B =  128 MiB  -> DRAM             BANDWIDTH-bound
    //
    // So `attn_qk`'s scaling curve IS this machine's achievable ceiling for
    // Goldilocks arithmetic (which on a hybrid 6P+8E+2LP part is nowhere near
    // 22x), and `mlp_up`'s shortfall BELOW that curve is the bandwidth wall.
    // Ratio, not absolute speedup, is the measurement.
    //
    // `mlp_dn` is the same 128 MiB class as `mlp_up`, and `unemb` is 16x an MLP
    // GEMM (137 G muls, ~5 min a rep single-threaded), so the default list omits
    // them and a full 1..22 thread sweep fits in a quiet window.
    //
    // BUT `unemb` IS THE DOMINANT SHAPE BY WORK — 512 x 2048 x 131072 = 137 G of
    // the run's ~202 G multiplies, i.e. 68% of all GEMM work in the forward — and
    // its `B` is 2048 x 131072 x 8 B = **2 GiB**, 16x past the largest footprint
    // in the default list. Extrapolating the bandwidth verdict onto it would be
    // exactly the reusable error in [[wire-vs-transcript-economics]]: applying an
    // aggregate figure to a leaf without checking the leaf is where the aggregate
    // lives. `ZKML_PROBE_BIG=1` measures it instead.
    let big = zkml_proto::runtime::flag("ZKML_PROBE_BIG");
    let cases: &[(&str, usize, usize, usize)] = if big {
        &[("unemb  ", 9, 11, 17)]
    } else {
        &[("attn_qk", sv, 6, sv), ("qkvo   ", sv, 11, 11), ("mlp_up ", sv, 11, 13)]
    };

    let threads = rayon::current_num_threads();
    println!("matmul_field leaf probe: seq_vars={sv} threads={threads} reps={reps}");
    println!("{:8} {:>10} {:>14} {:>12}", "case", "elems_out", "min_wall_s", "Gmul/s");
    for &(name, rv, kv, cv) in cases {
        let a = zkml_proto::matmul::Matrix::new(mk(1 << (rv + kv), 1), rv, kv);
        let b = zkml_proto::matmul::Matrix::new(mk(1 << (kv + cv), 2), kv, cv);
        let mut best = f64::INFINITY;
        let mut guard = B::from(0u64);
        for _ in 0..reps {
            let t = Instant::now();
            let c = zkml_proto::matmul::matmul_field(&a, &b);
            let dt = t.elapsed().as_secs_f64();
            // Consume the result so nothing is optimized away.
            guard += c.evals[0] + c.evals[c.evals.len() - 1];
            best = best.min(dt);
        }
        let muls = (1u128 << (rv + kv + cv)) as f64;
        println!(
            "{name} {:>10} {:>14.4} {:>12.3}",
            1usize << (rv + cv),
            best,
            muls / best / 1e9
        );
        std::hint::black_box(guard);
    }
}
