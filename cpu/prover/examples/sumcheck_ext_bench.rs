//! STARK bet, WS4: measured prover cost of moving Fiat–Shamir challenges from
//! the base field to the degree-2 extension (the soundness upgrade in
//! archive:soundness). Same base-field witness both sides; the only difference is the
//! challenge field (Goldilocks vs GF(p²)), so the ratio is the *pure* price of
//! cryptographic soundness for one product sum-check. Round 0 stays in base in
//! both, so the ratio reflects the ~half of work that moves to the extension.
//!
//!   cargo run --release --example sumcheck_ext_bench

use ark_ff::UniformRand;
use ark_std::test_rng;
use std::time::Instant;
use zkml_proto::backend;
use zkml_proto::goldilocks::Goldilocks;
use zkml_proto::sumcheck;
use zkml_proto::sumcheck_ext;
use zkml_proto::transcript::Transcript;
use ark_poly::DenseMultilinearExtension;

fn main() {
    // Entry point: rayon pool from the cgroup quota, not `nproc`. See src/runtime.rs.
    zkml_proto::runtime::init_rayon_pool();
    backend::ensure_parallel_pool();
    println!("STARK WS4: base-challenge vs extension-challenge product sum-check (Goldilocks witness)");
    println!("(same witness; base draws challenges in Goldilocks, ext in GF(p^2))\n");
    println!("{:>6} {:>12} {:>12} {:>10}", "nvars", "base (ms)", "ext (ms)", "ext/base");

    let mut rng = test_rng();
    for n in [12usize, 16, 18, 20] {
        let f: Vec<Goldilocks> = (0..1 << n).map(|_| Goldilocks::rand(&mut rng)).collect();
        let g: Vec<Goldilocks> = (0..1 << n).map(|_| Goldilocks::rand(&mut rng)).collect();

        // Base: the existing sum-check, challenges in Goldilocks.
        let f_mle = DenseMultilinearExtension::from_evaluations_vec(n, f.clone());
        let g_mle = DenseMultilinearExtension::from_evaluations_vec(n, g.clone());
        let t = Instant::now();
        let mut bt = Transcript::new(b"base");
        let _ = sumcheck::prove(&f_mle, &g_mle, &mut bt);
        let base_ms = t.elapsed().as_secs_f64() * 1e3;

        // Extension: base witness, challenges in GF(p^2).
        let t = Instant::now();
        let mut et = Transcript::new(b"ext");
        let _ = sumcheck_ext::prove(&f, &g, &mut et);
        let ext_ms = t.elapsed().as_secs_f64() * 1e3;

        println!(
            "{:>6} {:>12.2} {:>12.2} {:>9.2}x",
            n, base_ms, ext_ms, if base_ms > 0.0 { ext_ms / base_ms } else { 0.0 }
        );
    }

    println!("\nBoth compute round 0 in base (the dominant full-2^n pass, identical); the extension");
    println!("pays GF(p^2) arithmetic only from round 1 on (half-size, shrinking). Serial (small n)");
    println!("shows ~2.5x pure-arithmetic overhead; parallel wall-clock at realistic n is ~1.06-1.5x");
    println!("(round 0 shared + ext rounds parallelize). The price of ~2^-127 vs ~2^-63 SZ soundness.");
}
