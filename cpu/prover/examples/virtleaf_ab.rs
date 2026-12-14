//! **A/B: issue #109 P5 — the virtual leaf layer.** In-process, ALTERNATING,
//! min-of-`reps`, on ONE staged head-layer (the causal cover's blocks).
//!
//! Per block, the work P5 touches in `prove_wexp_shared_lookup`: the
//! multiplicity pass over both sides, then `SHARED_ALPHA_INSTANCES` × (element
//! side + row side). MAT = the pre-P5 body (`lookup_witness_elem` / `_row`
//! materialised, then `prove_ftree_side_at` / `multiplicities_into`); VIRT = the
//! shipped body (`prove_ftree_side_folded` / `multiplicities_into_at`). The
//! table, its index and everything P1/P2 touch are outside the timed region and
//! identical in both arms. Peak RSS is `VmHWM` reset (`/proc/self/clear_refs`
//! = 5) before each block-arm, minus `VmRSS` at that instant.
//!
//! ```text
//! cargo run --release --example virtleaf_ab -- <n_s_vars> <n_dim_vars> <reps>
//! #   reference head-layer (blocks 2^18, 2^19, 2^21, 2^23):  12 6 5
//! ```

use std::time::Instant;
use zkml_proto::committed_wide_exp::{
    hi_bits, lookup_witness_elem, lookup_witness_row, merged_table, rho_span_bits, TabExp, WexpParams,
    C_HI, C_LO, C_T0, SM_HI, SM_LO, SM_T0,
};
use zkml_proto::goldilocks::{Goldilocks as B, Goldilocks2 as E};
use zkml_proto::logup_ftree::{folded_leaf, prove_ftree_side_at, prove_ftree_side_folded, FTreeGpu};
use zkml_proto::profile;
use zkml_proto::resident::attn::sound::{block_mask, causal_blocks};
use zkml_proto::transcript::Transcript;
use zkml_reduction::committed_cast_logup::ExtTableIndex;
use zkml_reduction::logup_ftree_verify::SHARED_ALPHA_INSTANCES;

fn scaled_block(cfg: &zkml_proto::wide_exp::WideExpConfig, p: &WexpParams, seed: u64) -> Vec<B> {
    let (rows, cols) = (p.rows(), p.cols());
    let mut st = seed | 1;
    let mut next = move || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        st
    };
    let term = (1i64 << zkml_proto::attention::CAUSAL_MASK_MAGNITUDE_LOG2) << cfg.frac_bits;
    let mut out = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        let base = (next() % (1u64 << (cfg.frac_bits + 2))) as i64;
        for c in 0..cols {
            let spread = if next() % 8 == 0 { 1u64 << 24 } else { 1u64 << 16 };
            let mut v = base - (next() % spread) as i64;
            if zkml_proto::stark::wide_exp_ext::is_masked(p.mask, r, c) {
                v -= term;
            }
            out.push(zkml_proto::wide::fixed_point_to_field::<B>(v < 0, v.unsigned_abs(), cfg.frac_bits));
        }
    }
    out
}

fn status_kb(key: &str) -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| s.lines().find(|l| l.starts_with(key)).and_then(|l| l.split_whitespace().nth(1)?.parse().ok()))
        .unwrap_or(0)
}

/// Arm 2 only: `lookup_witness_{elem,row}`'s body with the two maps made
/// `par_iter` — the cheap alternative to P5 (keep the vector, build it in
/// parallel). Same values (asserted once in `main`).
fn par_mat(lo: &[B], t0: &[B], hi: &[B], lambda: E, mu: E) -> Vec<E> {
    use rayon::prelude::*;
    let lift = |b: B| E::new(b, B::from(0u64));
    let mut w: Vec<E> = lo.par_iter().zip(t0).map(|(&l, &t)| lift(l) + lambda * lift(t)).collect();
    w.par_extend(hi.par_iter().map(|&h| lift(h) + mu));
    w
}

fn key(name: &str) -> f64 {
    profile::report().into_iter().filter(|(k, _, _)| *k == name).map(|(_, d, _)| d.as_secs_f64()).sum()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let ns: usize = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(12);
    let nd: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(6);
    let reps: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(5);
    profile::set_enabled(true);
    let gpu = FTreeGpu::from_env();

    let cfg = zkml_reduction::stark::layer_ext::attn_exp_cfg(nd);
    let tab = TabExp::new(cfg).expect("tabulable");
    let hib = hi_bits(tab.live_bits, rho_span_bits(nd, cfg.frac_bits)).expect("two positions");
    let blocks = causal_blocks(ns, nd);
    println!(
        "n_s_vars {ns} n_dim_vars {nd} reps {reps} threads {} gpu {gpu:?}  cover {blocks:?}",
        rayon::current_num_threads()
    );
    let wits: Vec<_> = blocks
        .iter()
        .enumerate()
        .map(|(bi, &(nrv, ncv, row_lo))| {
            let p = WexpParams { n_row_vars: nrv, n_col_vars: ncv, mask: block_mask(nd, row_lo), n_dim_vars: nd, cfg };
            let sc = scaled_block(&cfg, &p, 0x1EAF_0000 + bi as u64);
            let (s_max, rho) = zkml_proto::stark::wide_exp_ext::block_witness(&sc, nrv, ncv, p.mask, &cfg);
            (p.n_vars(), zkml_proto::committed_wide_exp::build_witness(&p, &tab, &s_max, &rho).expect("honest"))
        })
        .collect();

    let lambda = E::new(B::from(0x51u64), B::from(0x77u64));
    let mu = E::new(B::from(0x13u64), B::from(0x99u64));
    let alphas: Vec<E> = (0..SHARED_ALPHA_INSTANCES as u64).map(|i| E::new(B::from(0xA1 + i), B::from(0xF3u64))).collect();
    let table = merged_table(&tab, hib, lambda, mu);
    let idx = ExtTableIndex::new(&table);

    // [block][arm] -> min (total, mat, build, wit_side, mult, peak RSS delta GB)
    let nb = wits.len();
    for (_, w) in &wits {
        let (c, s) = (&w.cols, &w.sm);
        assert_eq!(par_mat(&c[C_LO], &c[C_T0], &c[C_HI], lambda, mu), lookup_witness_elem(c, lambda, mu));
        assert_eq!(par_mat(&s[SM_LO], &s[SM_T0], &s[SM_HI], lambda, mu), lookup_witness_row(s, lambda, mu));
    }
    const ARMS: [&str; 3] = ["MAT", "VIRT", "MAT-PAR"];
    let mut best = vec![[[f64::MAX; 6]; 3]; nb];
    let mut layer = [f64::MAX; 3];
    for rep in 0..reps {
        for arm in [[0, 1, 2], [1, 2, 0], [2, 0, 1]][rep % 3] {
            let mut layer_s = 0.0;
            for (bi, (_nv, wit)) in wits.iter().enumerate() {
                let (c, s) = (&wit.cols, &wit.sm);
                let _ = std::fs::write("/proc/self/clear_refs", "5");
                let rss0 = status_kb("VmRSS:");
                profile::reset();
                let mut m = vec![0u64; table.len()];
                let mut t = Transcript::new(b"virtleaf-ab");
                let t0 = Instant::now();
                let par = arm == 2;
                let mat_e = || {
                    if par { par_mat(&c[C_LO], &c[C_T0], &c[C_HI], lambda, mu) } else { lookup_witness_elem(c, lambda, mu) }
                };
                let mat_r = || {
                    if par { par_mat(&s[SM_LO], &s[SM_T0], &s[SM_HI], lambda, mu) } else { lookup_witness_row(s, lambda, mu) }
                };
                if arm != 1 {
                    profile::timed("p5.mult", || {
                        let we = profile::timed("p5.mat", mat_e);
                        idx.multiplicities_into(&we, &mut m).expect("in table");
                        drop(we);
                        let wr = profile::timed("p5.mat", mat_r);
                        idx.multiplicities_into(&wr, &mut m).expect("in table");
                    });
                    for &al in &alphas {
                        let we = profile::timed("p5.mat", mat_e);
                        prove_ftree_side_at(&we, None, al, &mut t, gpu).expect("side");
                        drop(we);
                        let wr = profile::timed("p5.mat", mat_r);
                        prove_ftree_side_at(&wr, None, al, &mut t, gpu).expect("side");
                    }
                } else {
                    profile::timed("p5.mult", || {
                        for (lo, t0, hi) in [(&c[C_LO], &c[C_T0], &c[C_HI]), (&s[SM_LO], &s[SM_T0], &s[SM_HI])] {
                            idx.multiplicities_into_at(2 * lo.len(), folded_leaf(lo, t0, hi, lambda, mu), &mut m)
                                .expect("in table");
                        }
                    });
                    for &al in &alphas {
                        prove_ftree_side_folded(&c[C_LO], &c[C_T0], &c[C_HI], lambda, mu, al, &mut t, gpu)
                            .expect("side");
                        prove_ftree_side_folded(&s[SM_LO], &s[SM_T0], &s[SM_HI], lambda, mu, al, &mut t, gpu)
                            .expect("side");
                    }
                }
                let wall = t0.elapsed().as_secs_f64();
                let peak = status_kb("VmHWM:").saturating_sub(rss0) as f64 / (1 << 20) as f64;
                std::hint::black_box((&m, t.digest()));
                layer_s += wall;
                let v = [wall, key("p5.mat"), key("arg.ftree.build"), key("ftree.wit_side"), key("p5.mult"), peak];
                for (b, x) in best[bi][arm].iter_mut().zip(v) {
                    *b = b.min(x);
                }
            }
            layer[arm] = layer[arm].min(layer_s);
            println!("rep {rep} {} head-layer {layer_s:.4} s", ARMS[arm]);
        }
    }
    println!(
        "\n| block | arm | total s | materialise s | arg.ftree.build s | ftree.wit_side s | mult pass s | peak RSS Δ GB |"
    );
    println!("|---|---|---:|---:|---:|---:|---:|---:|");
    for (bi, (nv, _)) in wits.iter().enumerate() {
        for arm in 0..3 {
            let b = &best[bi][arm];
            println!(
                "| 2^{nv} | {} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.3} |",
                ARMS[arm],
                b[0],
                b[1],
                b[2],
                b[3],
                b[4],
                b[5]
            );
        }
        for arm in 1..3 {
            let (o, n) = (best[bi][0][0], best[bi][arm][0]);
            println!(
                "| 2^{nv} | Δ {} vs MAT | {:+.4} ({:.3}x {}, MAT÷{}) | | | | | {:+.3} |",
                ARMS[arm],
                n - o,
                if n < o { o / n } else { n / o },
                if n < o { "faster" } else { "slower" },
                ARMS[arm],
                best[bi][arm][5] - best[bi][0][5]
            );
        }
    }
    for arm in 1..3 {
        let (o, n) = (layer[0], layer[arm]);
        println!(
            "HEAD-LAYER min-of-{reps}: MAT {o:.4} s -> {} {n:.4} s  Δ {:+.4} s ({:.3}x {}, MAT÷{})",
            ARMS[arm],
            n - o,
            if n < o { o / n } else { n / o },
            if n < o { "faster" } else { "slower" },
            ARMS[arm]
        );
    }
}
