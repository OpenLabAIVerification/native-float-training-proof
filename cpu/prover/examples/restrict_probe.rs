//! A/B micro-probe for `sumcheck_ext::restrict_base_by_ext` — the base×ext GEMV
//! that builds every matmul sum-check operand, and (before `OPERAND_PLUMBING.md`)
//! 37% of the inference PROVE phase.
//!
//! Runs the production function against the VERBATIM pre-change fold at the
//! shapes the real prover issues, asserts byte equality on every rep, and prints
//! the ratio. Also prints two floors from the same traversal — an add-only pass
//! and a one-base-multiply dot product — because the interesting question about
//! this loop was never "is it parallel" but "how much of it is field arithmetic
//! it does not need to do".
//!
//! `REPS=n` (default 3); min per arm. Run it single-threaded too
//! (`RAYON_NUM_THREADS=1`), the ratio is much less contention-sensitive there.

use ark_ff::{UniformRand, Zero};
use ark_std::test_rng;
use rayon::prelude::*;
use zkml_proto::sumcheck_ext::restrict_base_by_ext;
use zkml_reduction::goldilocks::{lift, Goldilocks as B, Goldilocks2 as E};

/// The pre-change body, verbatim — one full `GF(p²)` multiply and one Montgomery
/// reduction per element. This is the bit-identity reference.
fn verbatim(m: &[B], eq: &[E], rows: usize, cols: usize, collapse_rows: bool) -> Vec<E> {
    if collapse_rows {
        (0..cols)
            .into_par_iter()
            .map(|c| (0..rows).fold(E::zero(), |s, r| s + eq[r] * lift(m[r * cols + c])))
            .collect()
    } else {
        (0..rows)
            .into_par_iter()
            .map(|r| (0..cols).fold(E::zero(), |s, c| s + eq[c] * lift(m[r * cols + c])))
            .collect()
    }
}

/// FLOOR: the same traversal with one base-field add per element.
fn floor_add(m: &[B], rows: usize, cols: usize) -> B {
    (0..rows)
        .into_par_iter()
        .map(|r| m[r * cols..(r + 1) * cols].iter().fold(B::zero(), |s, &x| s + x))
        .reduce(B::zero, |a, b| a + b)
}

/// FLOOR: the same traversal with one base-field multiply-add per element.
fn floor_mul(m: &[B], eq0: &[B], rows: usize, cols: usize) -> B {
    (0..rows)
        .into_par_iter()
        .map(|r| {
            let mut s = B::zero();
            for (&e, &x) in eq0.iter().zip(&m[r * cols..(r + 1) * cols]) {
                s += e * x;
            }
            s
        })
        .reduce(B::zero, |a, b| a + b)
}

fn min_of(reps: usize, mut f: impl FnMut()) -> f64 {
    let mut best = f64::MAX;
    for _ in 0..reps {
        let t = std::time::Instant::now();
        f();
        best = best.min(t.elapsed().as_secs_f64());
    }
    best
}

fn main() {
    let reps: usize = std::env::var("REPS").ok().and_then(|s| s.parse().ok()).unwrap_or(3);
    // The shapes `res.restrict` is actually called at, from a census of the
    // real-1B inference bench (`OPERAND_PLUMBING.md` §2).
    let shapes: [(usize, usize, bool); 5] = [
        (2048, 131072, false), // the unembedding fold — 73% of the leaf
        (2048, 8192, false),   // W_gate / W_up
        (8192, 2048, false),   // W_down
        (32, 2048, true),      // an activation fold
        (2048, 64, false),
    ];
    let only_big = std::env::var("BIG").is_ok();
    let mut rng = test_rng();
    for (rows, cols, cr) in shapes {
        if only_big && rows * cols < (1 << 24) {
            continue;
        }
        let m: Vec<B> = (0..rows * cols).map(|_| B::rand(&mut rng)).collect();
        let eq: Vec<E> = (0..if cr { rows } else { cols })
            .map(|_| E::new(B::rand(&mut rng), B::rand(&mut rng)))
            .collect();
        let want = verbatim(&m, &eq, rows, cols, cr);
        assert_eq!(
            restrict_base_by_ext(&m, &eq, rows, cols, cr),
            want,
            "restrict_base_by_ext is NOT byte-equal to the verbatim fold at {rows}x{cols}"
        );
        let tv = min_of(reps, || {
            assert_eq!(verbatim(&m, &eq, rows, cols, cr), want);
        });
        let tp = min_of(reps, || {
            assert_eq!(restrict_base_by_ext(&m, &eq, rows, cols, cr), want);
        });
        println!(
            "{rows:>6} x {cols:<7} collapse={cr:<5}  verbatim {tv:>8.4}s  production {tp:>8.4}s  {:>6.2}x",
            tv / tp
        );
        if !cr {
            let eq0: Vec<B> = eq.iter().map(|e| e.c0).collect();
            let ta = min_of(reps, || {
                std::hint::black_box(floor_add(&m, rows, cols));
            });
            let tm = min_of(reps, || {
                std::hint::black_box(floor_mul(&m, &eq0, rows, cols));
            });
            println!("        FLOOR  add-only {ta:>8.4}s   one-base-mul dot {tm:>8.4}s");
        }
    }
}
