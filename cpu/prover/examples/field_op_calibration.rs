//! M0-A calibration: what ONE "field op" costs on this machine.
//!
//! The cost model in `CODESIGN_ARCHITECTURE.md` §1/§6 is denominated in
//! **field-op equivalents per activation element**:
//!
//! ```text
//!   K = core-seconds(line item) * (field-ops / core-second) / elements
//! ```
//!
//! so the whole budget hangs off one measured constant: the single-thread
//! Goldilocks multiply-add rate. This example measures it (plus the extension
//! field, the Fiat-Shamir hash, and a memory-bandwidth reference, because
//! several prover buckets are bandwidth-bound rather than ALU-bound), so the
//! conversion is a MEASURED number and not a datasheet guess.
//!
//! Instrumentation only — no prover semantics anywhere in this file.
//!
//!   cargo run --release --example field_op_calibration
//!   RAYON_NUM_THREADS=22 cargo run --release --example field_op_calibration

use ark_ff::UniformRand;
use ark_std::test_rng;
use rayon::prelude::*;
use sha2::{Digest, Sha256};
use std::hint::black_box;
use std::time::Instant;
use zkml_proto::goldilocks::{Goldilocks, Goldilocks2};

type B = Goldilocks;
type E = Goldilocks2;

/// Independent accumulator chains, so the loop measures THROUGHPUT (what a
/// prover kernel over a big array gets) rather than the dependent-chain
/// LATENCY of a single multiplier.
const LANES: usize = 8;

/// Repeats of each micro-loop; the BEST is reported. This machine runs
/// `powersave` + EPP=`power` on a hybrid 6P/10E part, so a single sample
/// measures whichever core and clock the scheduler happened to hand out.
const REPS: usize = 5;

fn best(reps: usize, mut f: impl FnMut() -> f64) -> f64 {
    (0..reps).map(|_| f()).fold(0.0f64, f64::max)
}

fn bench_base_muladd(iters: usize) -> f64 {
    let mut rng = test_rng();
    let mut acc: Vec<B> = (0..LANES).map(|_| B::rand(&mut rng)).collect();
    let m: Vec<B> = (0..LANES).map(|_| B::rand(&mut rng)).collect();
    let a: Vec<B> = (0..LANES).map(|_| B::rand(&mut rng)).collect();
    let t0 = Instant::now();
    for _ in 0..iters {
        for l in 0..LANES {
            acc[l] = acc[l] * m[l] + a[l];
        }
    }
    let dt = t0.elapsed().as_secs_f64();
    black_box(&acc);
    (iters * LANES) as f64 / dt
}

fn bench_base_mul(iters: usize) -> f64 {
    let mut rng = test_rng();
    let mut acc: Vec<B> = (0..LANES).map(|_| B::rand(&mut rng)).collect();
    let m: Vec<B> = (0..LANES).map(|_| B::rand(&mut rng)).collect();
    let t0 = Instant::now();
    for _ in 0..iters {
        for l in 0..LANES {
            acc[l] *= m[l];
        }
    }
    let dt = t0.elapsed().as_secs_f64();
    black_box(&acc);
    (iters * LANES) as f64 / dt
}

fn bench_ext_muladd(iters: usize) -> f64 {
    let mut rng = test_rng();
    let mut acc: Vec<E> = (0..LANES).map(|_| E::rand(&mut rng)).collect();
    let m: Vec<E> = (0..LANES).map(|_| E::rand(&mut rng)).collect();
    let a: Vec<E> = (0..LANES).map(|_| E::rand(&mut rng)).collect();
    let t0 = Instant::now();
    for _ in 0..iters {
        for l in 0..LANES {
            acc[l] = acc[l] * m[l] + a[l];
        }
    }
    let dt = t0.elapsed().as_secs_f64();
    black_box(&acc);
    (iters * LANES) as f64 / dt
}

/// base × ext multiply-accumulate: the actual inner op of a sumcheck fold /
/// MLE restriction (a base-field witness value times an extension challenge).
fn bench_base_by_ext(iters: usize) -> f64 {
    let mut rng = test_rng();
    let mut acc: Vec<E> = (0..LANES).map(|_| E::rand(&mut rng)).collect();
    let m: Vec<E> = (0..LANES).map(|_| E::rand(&mut rng)).collect();
    let b: Vec<B> = (0..LANES).map(|_| B::rand(&mut rng)).collect();
    let t0 = Instant::now();
    for _ in 0..iters {
        for l in 0..LANES {
            acc[l] += E::new(m[l].c0 * b[l], m[l].c1 * b[l]);
        }
    }
    let dt = t0.elapsed().as_secs_f64();
    black_box(&acc);
    (iters * LANES) as f64 / dt
}

/// Streaming multiply-add over an out-of-cache array: the rate a real prover
/// kernel sees when it is DRAM-bandwidth bound rather than ALU bound.
fn bench_streaming_muladd(n: usize) -> (f64, f64) {
    let mut rng = test_rng();
    let x: Vec<B> = (0..n).map(|_| B::rand(&mut rng)).collect();
    let y: Vec<B> = (0..n).map(|_| B::rand(&mut rng)).collect();
    let mut out = vec![B::from(0u64); n];
    let c = B::rand(&mut rng);
    // warm
    for i in 0..n {
        out[i] = x[i] * c + y[i];
    }
    let t0 = Instant::now();
    for i in 0..n {
        out[i] = x[i] * c + y[i];
    }
    let dt = t0.elapsed().as_secs_f64();
    black_box(&out);
    let gbs = (3.0 * 8.0 * n as f64) / dt / 1e9;
    (n as f64 / dt, gbs)
}

fn bench_sha256(bytes: usize) -> f64 {
    let buf = vec![0u8; bytes];
    let t0 = Instant::now();
    let mut h = Sha256::new();
    h.update(&buf);
    let d = h.finalize();
    let dt = t0.elapsed().as_secs_f64();
    black_box(d);
    bytes as f64 / dt
}

fn main() {
    let threads = rayon::current_num_threads();
    println!("--- M0-A field-op calibration (single thread unless noted) ---");
    println!("rayon threads available: {threads}");

    // Warm the CPU up out of any idle clock state before the timed loops.
    let _ = bench_base_mul(1 << 22);

    let iters = 1 << 23;
    let mul = best(REPS, || bench_base_mul(iters));
    let muladd = best(REPS, || bench_base_muladd(iters));
    let extma = best(REPS, || bench_ext_muladd(iters));
    let bxe = best(REPS, || bench_base_by_ext(iters));
    println!("goldilocks base  mul       {:>10.2} Mops/s  ({:.3} ns/op)", mul / 1e6, 1e9 / mul);
    println!("goldilocks base  mul+add   {:>10.2} Mops/s  ({:.3} ns/op)   <== THE UNIT: 1 field op", muladd / 1e6, 1e9 / muladd);
    println!("goldilocks2 ext  mul+add   {:>10.2} Mops/s  ({:.3} ns/op)   ({:.2} base-op equiv)", extma / 1e6, 1e9 / extma, muladd / extma);
    println!("base x ext  mul-acc        {:>10.2} Mops/s  ({:.3} ns/op)   ({:.2} base-op equiv)", bxe / 1e6, 1e9 / bxe, muladd / bxe);

    for &lg in &[16usize, 20, 24, 26] {
        let n = 1usize << lg;
        let (rate, gbs) = {
            let mut r = (0.0, 0.0);
            for _ in 0..REPS {
                let x = bench_streaming_muladd(n);
                if x.0 > r.0 {
                    r = x;
                }
            }
            r
        };
        println!(
            "streaming mul+add 2^{lg:<2}      {:>10.2} Mops/s  ({:.3} ns/elem)  {:.1} GB/s  ({:.2} base-op equiv)",
            rate / 1e6,
            1e9 / rate,
            gbs,
            muladd / rate
        );
    }

    // Multi-thread aggregate: how many field ops/second the whole box delivers,
    // for the core-seconds <-> wall-clock conversion.
    let per_thread = 1usize << 22;
    let t0 = Instant::now();
    let sums: Vec<u64> = (0..threads)
        .into_par_iter()
        .map(|_| {
            let mut rng = test_rng();
            let mut acc: Vec<B> = (0..LANES).map(|_| B::rand(&mut rng)).collect();
            let m: Vec<B> = (0..LANES).map(|_| B::rand(&mut rng)).collect();
            let a: Vec<B> = (0..LANES).map(|_| B::rand(&mut rng)).collect();
            for _ in 0..per_thread {
                for l in 0..LANES {
                    acc[l] = acc[l] * m[l] + a[l];
                }
            }
            black_box(&acc);
            1
        })
        .collect();
    let dt = t0.elapsed().as_secs_f64();
    black_box(sums);
    let agg = (threads * per_thread * LANES) as f64 / dt;
    println!(
        "aggregate mul+add x{threads:<3}      {:>10.2} Mops/s  (scaling {:.1}x of 1 thread)",
        agg / 1e6,
        agg / muladd
    );

    for &lg in &[10usize, 20, 26] {
        let r = best(REPS, || bench_sha256(1usize << lg));
        println!(
            "sha256 over 2^{lg:<2} bytes     {:>10.2} MB/s   ({:.2} base-op equiv per 8-byte field elem)",
            r / 1e6,
            muladd * 8.0 / r
        );
    }
}
