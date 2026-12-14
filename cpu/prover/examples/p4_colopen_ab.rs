//! Issue #109 P4 — A/B for the fused arm's element-arity evaluations. Bench only.
//! In-process, alternating (order flips every rep), min-of-N, one witness.
//!
//! One fused wide-exp block, 8 columns of `2^n`, the real shared-arm claim list
//! (32 evaluations at 7 points, the same slot map as `slotcollapse_ab`).
//!
//! * OLD — what `ProverSink::col` ran at `7933791e`: one `eval_base_at_ext`
//!   fold per (column, point). Split as the profile keyed it: OLD28 = the 28
//!   inside `cwexp.col_open` (two lookup points × 8, D1 × 4, zero-check × 8),
//!   OLD32 = those plus `e_at` (1) and `out_at` (3), which sat outside the key.
//! * NEW — `ProverSink::resolve`: `eval_base_at_ext_points` once per column,
//!   all 32 values (8 passes).
//! * PERPT — the brief's other arm, one pass per POINT: the new kernel called
//!   with a single point, 32 times. Same kernel as NEW, same pass count as OLD,
//!   so OLD/PERPT is the kernel and PERPT/NEW is the pass count.
//!
//! Rep 0 checks NEW against OLD32 position for position.
//!
//!   cargo run --release --example p4_colopen_ab -- <n_vars> <reps>
use ark_ff::UniformRand;
use ark_std::test_rng;
use std::time::Instant;
use zkml_proto::goldilocks::{Goldilocks as B, Goldilocks2 as E};
use zkml_proto::sumcheck_ext::{eval_base_at_ext, eval_base_at_ext_points};

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

fn main() {
    let a: Vec<usize> = std::env::args().skip(1).filter_map(|s| s.parse().ok()).collect();
    let n = *a.first().unwrap_or(&21);
    let reps = *a.get(1).unwrap_or(&5);
    let rng = &mut test_rng();
    let cols: Vec<Vec<B>> =
        (0..8).map(|_| (0..1usize << n).map(|_| B::from(u64::rand(rng) >> 40)).collect()).collect();
    let pts: Vec<Vec<E>> = (0..7).map(|_| (0..n).map(|_| E::rand(rng)).collect()).collect();
    // Raise order: lk₁, lk₂, D1@τ, D1@row, zero-check, e_at, out_at. The first
    // five groups are the 28 inside `cwexp.col_open`.
    let all: [usize; 8] = [0, 1, 2, 3, 4, 5, 6, 7];
    let slots: [&[usize]; 7] = [&all, &all, &[5, 3], &[6, 5], &all, &[5], &[0, 1, 7]];
    let claims: Vec<(usize, usize)> =
        slots.iter().enumerate().flat_map(|(k, ss)| ss.iter().map(move |&s| (s, k))).collect();
    assert_eq!(claims.len(), 32);
    let old = |range: std::ops::Range<usize>| -> Vec<E> {
        claims[range].iter().map(|&(s, k)| eval_base_at_ext(&cols[s], &pts[k])).collect()
    };
    let new = || -> Vec<E> {
        let mut vals = vec![E::from(0u64); claims.len()];
        for (c, evals) in cols.iter().enumerate() {
            let idx: Vec<usize> = (0..claims.len()).filter(|&i| claims[i].0 == c).collect();
            let ps: Vec<&[E]> = idx.iter().map(|&i| pts[claims[i].1].as_slice()).collect();
            for (i, v) in idx.into_iter().zip(eval_base_at_ext_points(evals, &ps)) {
                vals[i] = v;
            }
        }
        vals
    };
    let perpt = || -> Vec<E> {
        claims.iter().map(|&(s, k)| eval_base_at_ext_points(&cols[s], &[pts[k].as_slice()])[0]).collect()
    };
    println!("p4_colopen_ab n_vars={n} rayon={} reps={reps}", rayon::current_num_threads());
    let (mut b28, mut b4, mut bn, mut bp) = (f64::MAX, f64::MAX, f64::MAX, f64::MAX);
    for rep in 0..reps {
        let mut run_old = || {
            let t = Instant::now();
            let mut v = old(0..28);
            let e28 = ms(t);
            let t = Instant::now();
            v.extend(old(28..32));
            let e4 = ms(t);
            b28 = b28.min(e28);
            b4 = b4.min(e4);
            v
        };
        let mut run_new = || {
            let t = Instant::now();
            let v = new();
            bn = bn.min(ms(t));
            v
        };
        let (vo, vn) = if rep % 2 == 0 {
            let o = run_old();
            (o, run_new())
        } else {
            let nn = run_new();
            (run_old(), nn)
        };
        let t = Instant::now();
        let vp = perpt();
        bp = bp.min(ms(t));
        if rep == 0 {
            assert_eq!(vo, vn, "NEW must equal OLD32 position for position");
            assert_eq!(vo, vp, "PERPT must equal OLD32 position for position");
        }
    }
    let b32 = b28 + b4;
    println!(
        "n={n} OLD28 {b28:.2} ms  OLD32 {b32:.2} ms  PERPT {bp:.2} ms  NEW {bn:.2} ms  | OLD28/NEW {:.2}x  OLD32/NEW {:.2}x  PERPT/NEW {:.2}x (>1 = NEW faster)",
        b28 / bn,
        b32 / bn,
        bp / bn
    );
}
