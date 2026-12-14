//! WHY IS `cast_values` ONLY 2.38x PARALLEL? — the dissection probe.
//!
//! The parallel-factor sweep (`0e897f4`) measured each converted leaf as one
//! whole-step run at `RAYON_NUM_THREADS=1` against one at 6, and read the
//! per-leaf buckets out of `crate::profile`. That tells you a leaf is short of
//! the band; it does not tell you which part of the leaf is short, nor whether
//! the shortfall is a property of the CODE or of the SIZE it ran at.
//!
//! Two sections, both A/B interleaved and min-of-`ZKML_PROBE_REPS` (default 3),
//! because other work shares this laptop.
//!
//! **Section 1 — WHICH PIECE.** Splits `cast_values`' per-element body into its
//! named pieces at one fixed size and sweeps the thread count. A curve that
//! keeps climbing when a piece is REMOVED names that piece as the limiter.
//!
//! **Section 2 — WHICH SIZE.** Replays the whole `master_from_shadow` prelude —
//! the same four leaves, in the same order, with the same fresh allocations —
//! over a size sweep at 1 thread and at `ZKML_PROBE_T` (default 6). This is the
//! instrument that can distinguish "the body does not parallelise" from "the
//! body parallelises fine and something about the real size does not", because
//! it measures both arms in ONE process, back to back, at each size.
//!
//! `ZKML_PROBE_VARS` (default 24) sets n for section 1.
//! `ZKML_PROBE_THREADS` is section 1's comma-separated thread sweep.
//! `ZKML_PROBE_SIZES` is section 2's comma-separated `log2(n)` sweep.

use rayon::prelude::*;
use std::time::Instant;

use zkml_proto::fp8::Fp8;
use zkml_proto::goldilocks::Goldilocks as B;
use zkml_proto::wide;

fn env_usize(k: &str, d: usize) -> usize {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

fn env_list(k: &str, d: &str) -> Vec<usize> {
    std::env::var(k)
        .unwrap_or_else(|_| d.to_string())
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect()
}

/// Min-of-reps wall time of `f`, in seconds.
fn best<T>(reps: usize, mut f: impl FnMut() -> T) -> f64 {
    let mut b = f64::INFINITY;
    for _ in 0..reps {
        let t = Instant::now();
        let out = f();
        let e = t.elapsed().as_secs_f64();
        std::hint::black_box(&out);
        drop(out);
        b = b.min(e);
    }
    b
}

/// The weight law both sections use, so the two instruments agree.
fn make_fp8(n: usize, exp2: i32) -> Vec<Fp8> {
    (0..n).map(|i| Fp8::quantize_dyadic(i % 3 == 0, 1u64 << 4, exp2)).collect()
}

fn main() {
    let reps = env_usize("ZKML_PROBE_REPS", 3);
    let master_frac: u32 = env_usize("ZKML_PROBE_FRAC", 8) as u32;
    let exp2 = -(master_frac as i32);

    if env_usize("ZKML_PROBE_S1", 1) == 1 {
        section1(reps, master_frac, exp2);
    }
    if env_usize("ZKML_PROBE_S2", 1) == 1 {
        section2(reps, master_frac, exp2);
    }
}

// ---------------------------------------------------------------------------
// Section 1: which PIECE of the body is short of the band.
// ---------------------------------------------------------------------------
fn section1(reps: usize, master_frac: u32, exp2: i32) {
    let n_vars = env_usize("ZKML_PROBE_VARS", 24);
    let n = 1usize << n_vars;
    let threads = env_list("ZKML_PROBE_THREADS", "1,2,4,6,12,22");

    println!("--- S1 cast_values BODY DISSECTION  n_vars={n_vars} ({n} elems)  reps={reps} ---");

    let fp8 = make_fp8(n, exp2);
    let tiny = wide::fixed_point_to_field::<B>(false, 1, master_frac);
    let wide_buf: Vec<B> = fp8.iter().map(|q| q.to_field::<B>() + tiny).collect();

    // The pow2 table is built on first use; force it now so no arm pays for it.
    let pow2v: B = wide::pow2::<B>(master_frac as i32);

    // Reference output — every arm must reproduce it byte for byte.
    let want: Vec<Fp8> = zkml_proto::cast::cast_values::<B, Fp8>(&wide_buf, master_frac);

    // A: `cast::cast_values` AS IT STOOD BEFORE THE POW2 HOIST, written out
    // verbatim — the same `par_iter().map()`, the same per-element
    // `decompose_exact_dyadic` (which looks `2^frac` up inside), the same
    // `[CAST-CENSUS]` hook afterwards. A against J is therefore exactly the
    // patch, measured in one process microseconds apart.
    let a_full = |w: &[B]| -> Vec<Fp8> {
        let out: Vec<Fp8> = w
            .par_iter()
            .map(|v| {
                let (s, m) = wide::decompose_exact_dyadic(*v, master_frac, 64).expect("dyadic");
                Fp8::quantize_dyadic(s, m, exp2)
            })
            .collect();
        zkml_proto::cast_census::observe_frac_at(
            std::panic::Location::caller(),
            "cast_values",
            w,
            master_frac,
            master_frac,
            &out,
        );
        out
    };
    // B: identical, but `pow2` is HOISTED out of the per-element body. Isolates
    // the per-element `Registry` lookup (atomic load + list walk + `downcast_ref`
    // virtual call) that `decompose_exact_dyadic` performs for every element.
    let b_hoisted = |w: &[B]| -> Vec<Fp8> {
        w.par_iter()
            .map(|v| {
                let (s, m) = decompose_with_pow2(*v, pow2v);
                Fp8::quantize_dyadic(s, m, exp2)
            })
            .collect()
    };
    // C: hoisted body, written into a PRE-ALLOCATED buffer instead of `collect`.
    // Isolates the allocation + first-touch page faults of the output.
    let mut out_buf: Vec<Fp8> = vec![Fp8::ZERO; n];
    // D: the DECOMPOSE alone (quantize dropped), hoisted pow2 — isolates the
    // field half of the body from the integer half.
    let d_decompose =
        |w: &[B]| -> Vec<u64> { w.par_iter().map(|v| decompose_with_pow2(*v, pow2v).1).collect() };
    // E: the QUANTIZE alone, over the already-decomposed magnitudes — the pure
    // integer half, no field arithmetic.
    let mags: Vec<u64> = wide_buf
        .iter()
        .map(|v| wide::decompose_exact_dyadic(*v, master_frac, 64).unwrap().1)
        .collect();
    let e_quantize = |m: &[u64]| -> Vec<Fp8> {
        m.par_iter().map(|&m| Fp8::quantize_dyadic(false, m, exp2)).collect()
    };
    // F: `add_ulp`, a converted control from the same sweep — same length.
    let f_add_ulp = |w: &[B]| -> Vec<B> { w.par_iter().map(|&v| v + tiny).collect() };
    // G: `to_field`, the other converted control from the same sweep.
    let g_to_field = |q: &[Fp8]| -> Vec<B> { q.par_iter().map(|q| q.to_field::<B>()).collect() };
    // J: the PRODUCTION entry point `cast::cast_values` as it stands now, with
    // `2^frac` hoisted out of the per-element body. J against A is the patch;
    // J against B is what the hoist leaves on the table (`decompose_exact_dyadic`
    // also runs the vacuous `limbs[1..]` and cap tests that B skips).
    let j_prod = |w: &[B]| -> Vec<Fp8> { zkml_proto::cast::cast_values::<B, Fp8>(w, master_frac) };

    // ---- THE TWO CALIBRATION ARMS -----------------------------------------
    // These touch none of the code under investigation. They exist to measure
    // THE MACHINE'S TWO CEILINGS, in the same process, at the same moment, at
    // the same length, so a leaf's factor can be read against the ceiling its
    // own instruction mix is subject to rather than against a single "band".
    //
    // H: PURE ALU, zero memory traffic — a dependent chain of Goldilocks
    // multiply-adds over an index range. Nothing is loaded or stored, so its
    // factor is the ceiling for work whose cost is CLOCK CYCLES.
    let h_alu = |n: usize| -> B {
        (0..n as u64)
            .into_par_iter()
            .fold(|| B::from(3u64), |acc, i| acc * B::from(5u64) + B::from(i))
            .reduce(|| B::from(0u64), |a, b| a + b)
    };
    // I: PURE STREAM, near-zero ALU — one 8-byte load per element and an add.
    // Its factor is the ceiling for work whose cost is MEMORY BANDWIDTH.
    let i_stream = |w: &[B]| -> u64 {
        w.par_iter().fold(|| 0u64, |a, v| a ^ v.0 .0[0]).reduce(|| 0u64, |a, b| a ^ b)
    };

    assert!(a_full(&wide_buf) == want, "arm A must be bit-identical");
    assert!(b_hoisted(&wide_buf) == want, "hoisting pow2 must be bit-identical");

    // THE THREAD COUNT IS THE INNERMOST LOOP, deliberately. Timing every arm at
    // t=1 and then every arm at t=6 puts minutes between the two halves of each
    // ratio, and on a laptop another agent is also building on, the contention
    // moves by more than the effect over that interval — an earlier version of
    // this probe reported a 16.6x speedup on six threads that way. Here an arm's
    // t=1 and t=6 samples are microseconds apart, so a contention excursion hits
    // both arms of the ratio and largely cancels.
    let pools: Vec<rayon::ThreadPool> = threads
        .iter()
        .map(|&t| rayon::ThreadPoolBuilder::new().num_threads(t).build().unwrap())
        .collect();
    let mut samples: Vec<Vec<Vec<f64>>> = vec![vec![Vec::new(); threads.len()]; 10];
    for _ in 0..reps {
        for (ti, pool) in pools.iter().enumerate() {
            let mut t1 = |ai: usize, s: f64| samples[ai][ti].push(s);
            pool.install(|| {
                t1(0, best(1, || a_full(&wide_buf)));
                t1(1, best(1, || b_hoisted(&wide_buf)));
                t1(2, best(1, || {
                    out_buf.par_iter_mut().zip(wide_buf.par_iter()).for_each(|(o, v)| {
                        let (s, m) = decompose_with_pow2(*v, pow2v);
                        *o = Fp8::quantize_dyadic(s, m, exp2);
                    });
                }));
                t1(3, best(1, || d_decompose(&wide_buf)));
                t1(4, best(1, || e_quantize(&mags)));
                t1(5, best(1, || f_add_ulp(&wide_buf)));
                t1(6, best(1, || g_to_field(&fp8)));
                t1(7, best(1, || h_alu(n)));
                t1(8, best(1, || i_stream(&wide_buf)));
                t1(9, best(1, || j_prod(&wide_buf)));
            });
        }
    }
    assert!(out_buf == want, "the pre-allocated arm must be bit-identical too");

    let names = [
        "A cast_values PRE-hoist",
        "B  + pow2 hoisted",
        "C  + no alloc",
        "D decompose only",
        "E quantize only",
        "F add_ulp (ctrl)",
        "G to_field (ctrl)",
        "H CEILING: pure ALU",
        "I CEILING: pure stream",
        "J cast_values POST-hoist",
    ];
    // Each rep yields ONE PAIRED ratio per arm — its t=1 and its t=T sample were
    // taken microseconds apart, so the pair shares a contention state. Reporting
    // the min/median/max of those paired ratios says how much of a single-sample
    // "parallel factor" is the code and how much is the laptop.
    let med = |v: &mut Vec<f64>| {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };
    print!("{:<22} {:>9}", "arm", "min t=1");
    for t in &threads[1..] {
        print!("  {:>9} {:>24}", format!("min t={t}"), format!("paired x (min/med/max) t={t}"));
    }
    println!();
    for (name, ss) in names.iter().zip(&samples) {
        let m0 = ss[0].iter().cloned().fold(f64::INFINITY, f64::min);
        print!("{name:<22} {m0:>9.3}");
        for ti in 1..threads.len() {
            let mt = ss[ti].iter().cloned().fold(f64::INFINITY, f64::min);
            let mut r: Vec<f64> =
                ss[0].iter().zip(&ss[ti]).map(|(a, b)| a / b.max(1e-9)).collect();
            let (lo, hi) = (
                r.iter().cloned().fold(f64::INFINITY, f64::min),
                r.iter().cloned().fold(0.0f64, f64::max),
            );
            print!("  {:>9.3} {:>10.2}x {:>6.2}x {:>6.2}x", mt, lo, med(&mut r), hi);
        }
        println!();
    }
}

// ---------------------------------------------------------------------------
// Section 2: the real call site's four leaves, over a SIZE sweep.
// ---------------------------------------------------------------------------
fn section2(reps: usize, master_frac: u32, exp2: i32) {
    let sizes = env_list("ZKML_PROBE_SIZES", "20,22,24,26");
    let tpar = env_usize("ZKML_PROBE_T", 6);
    println!("\n--- S2 master_from_shadow PRELUDE, 1 thread vs {tpar}, per SIZE  reps={reps} ---");
    println!(
        "{:<7} {:>24} {:>24} {:>24} {:>24}",
        "n_vars", "to_field", "add_ulp", "cast_values(prod)", "cast+pow2 hoisted"
    );

    let pools: Vec<rayon::ThreadPool> = [1usize, tpar]
        .iter()
        .map(|&t| rayon::ThreadPoolBuilder::new().num_threads(t).build().unwrap())
        .collect();

    for &nv in &sizes {
        let n = 1usize << nv;
        let fp8 = make_fp8(n, exp2);
        let tiny = wide::fixed_point_to_field::<B>(false, 1, master_frac);
        let pow2v: B = wide::pow2::<B>(master_frac as i32);

        // Three real leaves plus the hoisted-pow2 variant of the third, each
        // timed on its own, exactly as `master_from_shadow` does them — fresh
        // allocations every rep, same order, same operands.
        let mut leaf: Vec<Vec<f64>> = vec![Vec::new(); 4];
        for pool in &pools {
            pool.install(|| {
                let field: Vec<B> = fp8.par_iter().map(|q| q.to_field::<B>()).collect();
                let wide_buf: Vec<B> = field.par_iter().map(|&v| v + tiny).collect();
                leaf[0].push(best(reps, || -> Vec<B> {
                    fp8.par_iter().map(|q| q.to_field::<B>()).collect()
                }));
                leaf[1].push(best(reps, || -> Vec<B> {
                    field.par_iter().map(|&v| v + tiny).collect()
                }));
                leaf[2].push(best(reps, || {
                    zkml_proto::cast::cast_values::<B, Fp8>(&wide_buf, master_frac)
                }));
                leaf[3].push(best(reps, || -> Vec<Fp8> {
                    wide_buf
                        .par_iter()
                        .map(|v| {
                            let (s, m) = decompose_with_pow2(*v, pow2v);
                            Fp8::quantize_dyadic(s, m, exp2)
                        })
                        .collect()
                }));
            });
        }
        print!("{nv:<7}");
        for l in &leaf {
            print!(" {:>7.3}s {:>7.3}s {:>5.2}x", l[0], l[1], l[0] / l[1].max(1e-9));
        }
        println!();
    }
}

/// `decompose_exact_dyadic` with the `pow2` table lookup hoisted out. Bit-identical
/// by construction: it is the same three lines with the same constant.
#[inline]
fn decompose_with_pow2(x: B, pow2v: B) -> (bool, u64) {
    use ark_ff::{BigInteger, PrimeField};
    let scaled = x * pow2v;
    let (sign, abs_bigint) = if scaled.into_bigint() <= B::MODULUS_MINUS_ONE_DIV_TWO {
        (false, scaled.into_bigint())
    } else {
        (true, (-scaled).into_bigint())
    };
    (sign, abs_bigint.as_ref()[0])
}
