//! **The implementation-independent floor for COMMITTED discharge**, measured
//! as primitives rather than as an argument.
//!
//! The question this exists to answer: is committed discharge ~100× the
//! plaintext reveal because of *what it must do*, or because of *how we built
//! it*? An argument-level A/B (`examples/cwexp_ab`) cannot separate those. This
//! measures the four primitives any committed discharge on this stack must pay,
//! each on its own, on the same box in the same process:
//!
//! 1. `commit`  — Ligero column commit, ns per committed BASE-field element,
//!                swept over column length. The published 23.4 ns/column-element
//!                anchor is a 2^24 figure; the committed wide-exp runs at 2^12–2^17.
//! 2. `logup`   — one `prove_logup_virtual` instance, ns per SLOT-element, swept
//!                over TABLE SIZE at fixed witness size. This is the axis the
//!                2-position form trades slots for, and nobody had measured it.
//! 3. `floor`   — one bare `prove3_ext` pass over N extension elements: the
//!                "floor unit" every sum-check in the stack is a multiple of.
//! 4. `reveal`  — `prove_wide_exp_block_ext`, the incumbent, at the same shapes.
//!
//! Everything is min-of-`reps`, arms ALTERNATING inside one process, because
//! stored wall clock in this repo has drifted 2.3× at one nominal shape.
//!
//! ```text
//! cargo run --release --example discharge_floor -- [reps]
//! ```
//!
//! Read-only: it is an example, it ships nothing, and it mutates no state.

use std::time::Instant;
use zkml_proto::committed_cast::prove_logup_virtual;
use zkml_proto::committed_cast_lean::eq_weights_ext;
use zkml_proto::committed_wide_exp::{live_delta_bits, TabExp};
use zkml_proto::goldilocks::{Goldilocks as B, Goldilocks2 as E};
use zkml_proto::hash_pcs::{LigeroPcs, MultilinearPcs};
use zkml_proto::resident::attn::sound::{block_mask, causal_blocks};
use zkml_proto::attention::CAUSAL_MASK_MAGNITUDE_LOG2;
use zkml_reduction::stark::layer_ext::attn_exp_cfg;
use zkml_proto::stark::wide_exp_ext::{is_masked, prove_wide_exp_block_ext};
use zkml_proto::sumcheck_ext::prove3_ext;
use zkml_proto::transcript::Transcript;
use zkml_proto::wide;
use zkml_proto::wide_exp::{WideExpConfig, WideExpTables};

fn xs(st: &mut u64) -> u64 {
    *st ^= *st << 13;
    *st ^= *st >> 7;
    *st ^= *st << 17;
    *st
}

fn best<T>(reps: usize, mut f: impl FnMut() -> T) -> f64 {
    let mut b = f64::MAX;
    for _ in 0..reps {
        let s = Instant::now();
        let v = f();
        b = b.min(s.elapsed().as_secs_f64());
        std::hint::black_box(v);
    }
    b
}

/// 1. Ligero column commit, ns per committed base-field element vs column length.
fn commit_rate(reps: usize) {
    println!("\n## 1. LIGERO COLUMN COMMIT  (T is irrelevant: commit does not query)");
    println!("log_n,n,ms,ns_per_element");
    let pcs = LigeroPcs::shipped();
    let mut st = 0xC0FFEEu64;
    for logn in [10usize, 12, 14, 16, 18, 20, 22, 24] {
        let n = 1usize << logn;
        let col: Vec<B> = (0..n).map(|_| B::from(xs(&mut st) >> 11)).collect();
        let t = best(reps, || MultilinearPcs::<B>::commit(&pcs, &col, logn));
        println!("{logn},{n},{:.3},{:.2}", t * 1e3, t * 1e9 / n as f64);
    }
}

/// 3. The floor unit: one bare degree-3 sum-check pass over N ext elements.
fn sumcheck_floor(reps: usize) {
    println!("\n## 3. BARE prove3_ext — the floor unit every sum-check is a multiple of");
    println!("log_n,n,ms,ns_per_element");
    let mut st = 0xBEEFu64;
    for logn in [16usize, 20, 22, 24] {
        let n = 1usize << logn;
        let mk = |st: &mut u64| -> Vec<E> {
            (0..n).map(|_| E::new(B::from(xs(st) >> 11), B::from(xs(st) >> 11))).collect()
        };
        let (f, g, h) = (mk(&mut st), mk(&mut st), mk(&mut st));
        let t = best(reps, || {
            let mut tr = Transcript::new(b"floor");
            prove3_ext(&f, &g, &h, &mut tr)
        });
        println!("{logn},{n},{:.3},{:.2}", t * 1e3, t * 1e9 / n as f64);
    }
}

/// 2. One LogUp instance, ns per slot-element, swept over TABLE SIZE.
///
/// Witness length is FIXED so the only moving part is the table. The witness is
/// drawn uniformly from the table, which is the worst case for the multiplicity
/// index (a real wide-exp witness is concentrated in a ~2^16 band and would be
/// kinder); the concentrated case is measured too, tagged `hot`.
fn logup_vs_table(reps: usize, log_w: usize) {
    println!("\n## 2. prove_logup_virtual — ns per SLOT-element vs TABLE SIZE  (witness 2^{log_w})");
    println!("log_table,table,dist,ms,ns_per_slot_element");
    let pcs = LigeroPcs::shipped();
    let n = 1usize << log_w;
    let mut st = 0xD15EA5Eu64;
    for log_t in [8usize, 12, 16, 20, 22, 25] {
        let tn = 1usize << log_t;
        let table: Vec<B> = (0..tn as u64).map(B::from).collect();
        for (dist, hot_bits) in [("uniform", log_t), ("hot16", log_t.min(16))] {
            let hot = 1u64 << hot_bits;
            let w: Vec<B> = (0..n).map(|_| B::from(xs(&mut st) % hot)).collect();
            let t = best(reps, || {
                let mut tr = Transcript::new(b"logup-floor");
                prove_logup_virtual(&w, &table, &pcs, &mut tr).expect("in table")
            });
            println!("{log_t},{tn},{dist},{:.3},{:.2}", t * 1e3, t * 1e9 / n as f64);
        }
    }
}

/// 4. The incumbent: the reveal prover, on the real causal cover.
fn reveal_rate(reps: usize) {
    println!("\n## 4. REVEAL — prove_wide_exp_block_ext on the real causal cover");
    let cfg = attn_exp_cfg(6);
    let tables = WideExpTables::<B>::new(cfg);
    println!("n_s_vars,positions,ms,ns_per_position");
    let mut prev: Option<(usize, f64)> = None;
    for n_s_vars in [8usize, 9, 10] {
        let blocks = causal_blocks(n_s_vars, 6);
        let mut tot = 0.0;
        let mut pos = 0usize;
        for &(nrv, ncv, row_lo) in &blocks {
            let mask = block_mask(6, row_lo);
            let (rows, cols) = (1usize << nrv, 1usize << ncv);
            let term = (1i64 << CAUSAL_MASK_MAGNITUDE_LOG2) << cfg.frac_bits;
            let mut st = 0x5eed + row_lo as u64 + 1;
            let mut scaled = Vec::with_capacity(rows * cols);
            for r in 0..rows {
                let base = (xs(&mut st) % (1u64 << (cfg.frac_bits + 2))) as i64;
                for c in 0..cols {
                    let spread = if xs(&mut st) % 8 == 0 { 1u64 << 24 } else { 1u64 << 16 };
                    let mut v = base - (xs(&mut st) % spread) as i64;
                    if is_masked(mask, r, c) {
                        v -= term;
                    }
                    scaled.push(wide::fixed_point_to_field::<B>(
                        v < 0,
                        v.unsigned_abs(),
                        cfg.frac_bits,
                    ));
                }
            }
            tot += best(reps, || {
                let mut tr = Transcript::new(b"reveal-floor");
                prove_wide_exp_block_ext(&scaled, nrv, ncv, mask, &tables, &mut tr)
            });
            pos += rows * cols;
        }
        println!("{n_s_vars},{pos},{:.3},{:.2}", tot * 1e3, tot * 1e9 / pos as f64);
        if let Some((p0, t0)) = prev {
            println!(
                "  MARGINAL vs previous: {:.2} ns/position",
                (tot - t0) * 1e9 / (pos - p0) as f64
            );
        }
        prev = Some((pos, tot));
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let reps: usize = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(3);
    let log_w: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(20);
    let cfg: WideExpConfig = attn_exp_cfg(6);
    println!(
        "threads {}  T {}  cfg {cfg:?}  live_delta_bits {:?}",
        rayon::current_num_threads(),
        LigeroPcs::shipped().queries,
        live_delta_bits(&cfg)
    );
    // Prove the tabulated table is buildable at the production shape (it is what
    // makes the LogUp table 2^25 and therefore what the sweep in §2 is about).
    let tab = TabExp::new(cfg).expect("production config is tabulable");
    println!("TabExp live entries {}", tab.t.len());

    reveal_rate(reps);
    commit_rate(reps);
    sumcheck_floor(reps);
    logup_vs_table(reps, log_w);
}
