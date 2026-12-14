//! M0 review correction #4: the CPU calibration arm must use the PRODUCTION
//! field type, not a hand-written C mirror of the reduction.
//!
//! The historical `full_zkp_training@5a96b5bc:cpu/scripts/m0_gpu/cpu_field_bench.c`
//! times a plonky2-style reduction written to mirror `cuda/goldilocks.cuh`.
//! The prover does not run that code — it runs
//! `zkml_proto::goldilocks::Goldilocks` (an ark-ff Montgomery `Fp64`). Dividing a
//! measured prover time by the C arm's rate therefore mis-states every K by the
//! ratio between the two. This bench measures BOTH in one process, single
//! threaded, so the ratio is machine-independent.
//!
//!   cargo run --release --example m0_field_calib

use ark_ff::{Field, UniformRand};
use ark_std::test_rng;
use std::time::Instant;
use zkml_proto::goldilocks::Goldilocks as B;

const GL_P: u64 = 0xFFFF_FFFF_0000_0001;
const GL_EPS: u64 = 0xFFFF_FFFF;

#[inline(always)]
fn raw_reduce128(x: u128) -> u64 {
    let lo = x as u64;
    let hi = (x >> 64) as u64;
    let hi_hi = hi >> 32;
    let hi_lo = hi & 0xFFFF_FFFF;
    let (mut t0, b) = lo.overflowing_sub(hi_hi);
    if b {
        t0 = t0.wrapping_sub(GL_EPS);
    }
    let t1 = hi_lo.wrapping_mul(GL_EPS);
    let (mut res, c) = t0.overflowing_add(t1);
    if c {
        res = res.wrapping_add(GL_EPS);
    }
    if res >= GL_P {
        res -= GL_P;
    }
    res
}

#[inline(always)]
fn raw_mul(a: u64, b: u64) -> u64 {
    raw_reduce128((a as u128) * (b as u128))
}

const U: usize = 8;

fn main() {
    let iters: u64 = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(20_000_000);
    let mut rng = test_rng();

    // ---- production type: ark-ff Fp64 Montgomery ----
    let mut a: [B; U] = [B::from(0u64); U];
    for (i, x) in a.iter_mut().enumerate() {
        *x = B::rand(&mut rng) + B::from(i as u64);
    }
    let m = B::rand(&mut rng);
    let t0 = Instant::now();
    for _ in 0..iters {
        for x in a.iter_mut() {
            *x *= m;
        }
    }
    let el = t0.elapsed().as_secs_f64();
    let prod_rate = iters as f64 * U as f64 / el / 1e9;
    let sink: B = a.iter().copied().reduce(|p, q| p + q).unwrap();
    println!("ark-ff Goldilocks (PRODUCTION) 1-thread: {prod_rate:.4} G mul/s  ({el:.3} s, sink={sink})");

    // ---- the C calibration arm's reduction, same shape ----
    let mut r: [u64; U] = [0; U];
    for (i, x) in r.iter_mut().enumerate() {
        *x = 0x1234_5678_9u64 + i as u64 * 7919;
    }
    let rm = 0x0123_4567_89AB_CDEFu64;
    let t0 = Instant::now();
    for _ in 0..iters {
        for x in r.iter_mut() {
            *x = raw_mul(*x, rm);
        }
    }
    let el2 = t0.elapsed().as_secs_f64();
    let raw_rate = iters as f64 * U as f64 / el2 / 1e9;
    println!(
        "plonky2-style raw u64 (the C arm)      1-thread: {raw_rate:.4} G mul/s  ({el2:.3} s, sink={})",
        r.iter().fold(0u64, |p, q| p ^ q)
    );
    println!(
        "ratio production/raw = {:.3}x  -> every K derived from the raw arm must be scaled by this",
        prod_rate / raw_rate
    );

    // ---- ILP sweep: a dependent chain measures LATENCY, a real prover has
    // abundant independent work, so the throughput-bound rate is the honest one.
    for w in [1usize, 4, 8, 16, 32, 64] {
        let mut v: Vec<B> = (0..w).map(|_| B::rand(&mut rng)).collect();
        let it = (iters * U as u64) / w as u64;
        let t = Instant::now();
        for _ in 0..it {
            for x in v.iter_mut() {
                *x *= m;
            }
        }
        let e = t.elapsed().as_secs_f64();
        let s: B = v.iter().copied().reduce(|p, q| p + q).unwrap();
        println!(
            "  ark-ff ILP={w:3}: {:.4} G mul/s   (sink={})",
            it as f64 * w as f64 / e / 1e9,
            if s == B::from(0u64) { 0u8 } else { 1u8 }
        );
    }

    // Same sweep for the raw arm, so the comparison is at matched ILP.
    for w in [1usize, 8, 32] {
        let mut v: Vec<u64> = (0..w).map(|i| 0x1234_5678_9u64 + i as u64 * 7919).collect();
        let it = (iters * U as u64) / w as u64;
        let t = Instant::now();
        for _ in 0..it {
            for x in v.iter_mut() {
                *x = raw_mul(*x, rm);
            }
        }
        let e = t.elapsed().as_secs_f64();
        println!(
            "  raw    ILP={w:3}: {:.4} G mul/s   (sink={})",
            it as f64 * w as f64 / e / 1e9,
            v.iter().fold(0u64, |p, q| p ^ q) & 1
        );
    }
}
