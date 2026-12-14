//! FUSED_CAST_COSTING probe — the two currencies, measured on one machine.
//!
//! The fused-cast costing trades COMMITTED COLUMNS against SUM-CHECK DEGREE.
//! `COMMITTED_CAST_DESIGN.md` §6.4 prices a column (one Ligero commit,
//! 39.4 ns/elem CPU at 2^21) but nothing in this repo prices a *degree*.
//! This binary measures both in ns per element of the argument's domain so the
//! design note can say "one extra degree costs N columns" with a number.
//!
//! Run: `cargo run --release --bin fused_cast_probe`

use ark_ff::UniformRand;
use std::time::Instant;

use zkml_proto::goldilocks::{Goldilocks as B, Goldilocks2 as E};
use zkml_proto::hash_pcs::{LigeroPcs, MultilinearPcs};
use zkml_proto::sumcheck_ext::{prove3_ext, prove_ext};
use zkml_proto::transcript::Transcript;

fn main() {
    let reps: usize = std::env::var("REPS").ok().and_then(|s| s.parse().ok()).unwrap_or(3);
    let mut rng = ark_std::test_rng();

    println!("# fused-cast probe — ns per element of the argument domain");
    println!("# reps = {reps} (best of)");
    println!();
    println!("| n_vars |      N | deg2 sumcheck ns/el | deg3 sumcheck ns/el | deg3-deg2 ns/el | ligero commit ns/el |");
    println!("|--------|--------|---------------------|---------------------|-----------------|---------------------|");

    for &nv in &[16usize, 18, 20] {
        let n = 1usize << nv;
        let f: Vec<E> = (0..n).map(|_| E::rand(&mut rng)).collect();
        let g: Vec<E> = (0..n).map(|_| E::rand(&mut rng)).collect();
        let h: Vec<E> = (0..n).map(|_| E::rand(&mut rng)).collect();
        let base: Vec<B> = (0..n).map(|_| B::rand(&mut rng)).collect();

        let mut d2 = f64::MAX;
        let mut d3 = f64::MAX;
        let mut cm = f64::MAX;
        for _ in 0..reps {
            let mut t = Transcript::new(b"probe-d2");
            let s = Instant::now();
            let _ = prove_ext(&f, &g, &mut t);
            d2 = d2.min(s.elapsed().as_secs_f64());

            let mut t = Transcript::new(b"probe-d3");
            let s = Instant::now();
            let _ = prove3_ext(&f, &g, &h, &mut t);
            d3 = d3.min(s.elapsed().as_secs_f64());

            let pcs = LigeroPcs { queries: 40 };
            let s = Instant::now();
            let _ = pcs.commit(&base, nv);
            cm = cm.min(s.elapsed().as_secs_f64());
        }
        let per = |t: f64| t * 1e9 / n as f64;
        println!(
            "| {:>6} | {:>6} | {:>19.2} | {:>19.2} | {:>15.2} | {:>19.2} |",
            nv,
            n,
            per(d2),
            per(d3),
            per(d3) - per(d2),
            per(cm)
        );
    }

    println!();
    println!("# deg2 = prove_ext:  2 extension tables, round polys at 3 points");
    println!("# deg3 = prove3_ext: 3 extension tables, round polys at 4 points");
    println!("# commit = LigeroPcs::commit on a BASE-field column, 40 queries, rate 1/2");
}
