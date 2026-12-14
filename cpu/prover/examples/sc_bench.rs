//! Microbenchmark for the matmul sumcheck rounds (`sumcheck::prove`), the
//! CPU hot path inside `mm.rounds`. Characterizes where time goes
//! (claimed_sum vs round-poly eval vs fold) and total per-token cost at
//! representative Llama-3.2-1B decode shapes, so we can measure the
//! eprint-2026/587 delayed-reduction / small-value optimizations in
//! isolation before an end-to-end GPU run.
//!
//! Run: cargo run --release --example sc_bench

use ark_bn254::Fr;
use ark_ff::{PrimeField, UniformRand, Zero};
use ark_poly::DenseMultilinearExtension;
use ark_std::test_rng;
use std::time::Instant;
use zkml_proto::fp8::Fp8;
use zkml_proto::sumcheck;
use zkml_proto::transcript::Transcript;

fn rand_field_mle(n: usize) -> DenseMultilinearExtension<Fr> {
    let mut rng = test_rng();
    let evals: Vec<Fr> = (0..(1usize << n)).map(|_| Fr::rand(&mut rng)).collect();
    DenseMultilinearExtension::from_evaluations_vec(n, evals)
}

// FP8-dyadic-sourced values: small in spirit, full-width in the field
// (0.5 -> inverse-of-two mod p). This is the actual decode `f` (activation)
// representation.
fn fp8_mle(n: usize) -> DenseMultilinearExtension<Fr> {
    let mut rng = test_rng();
    let evals: Vec<Fr> = (0..(1usize << n))
        .map(|_| Fp8::quantize((f64::rand(&mut rng) - 0.5) * 8.0).to_field::<Fr>())
        .collect();
    DenseMultilinearExtension::from_evaluations_vec(n, evals)
}

fn time_prove(f: &DenseMultilinearExtension<Fr>, g: &DenseMultilinearExtension<Fr>, iters: usize) -> f64 {
    // Warmup.
    {
        let mut t = Transcript::new(b"bench");
        let _ = sumcheck::prove(f, g, &mut t);
    }
    let start = Instant::now();
    for _ in 0..iters {
        let mut t = Transcript::new(b"bench");
        let out = sumcheck::prove(f, g, &mut t);
        std::hint::black_box(out.0);
    }
    start.elapsed().as_secs_f64() / iters as f64
}

// Hand-instrumented phase breakdown mirroring sumcheck::prove exactly, so we
// can see the claimed_sum / round-poly / fold split without touching the lib.
fn phase_breakdown(f: &DenseMultilinearExtension<Fr>, g: &DenseMultilinearExtension<Fr>, iters: usize) {
    use rayon::prelude::*;
    let mut t_sum = 0.0;
    let mut t_round = 0.0;
    let mut t_fold = 0.0;
    for _ in 0..iters {
        let s = Instant::now();
        let _claimed: Fr = f.evaluations.par_iter().zip(g.evaluations.par_iter()).map(|(a, b)| *a * b).sum();
        t_sum += s.elapsed().as_secs_f64();

        let mut fc = f.clone();
        let mut gc = g.clone();
        for _ in 0..f.num_vars {
            let half = fc.evaluations.len() / 2;
            let s = Instant::now();
            let (s0, s1, s2) = (0..half)
                .into_par_iter()
                .fold(|| (Fr::zero(), Fr::zero(), Fr::zero()), |(a0, a1, a2), k| {
                    let f0 = fc.evaluations[2 * k];
                    let f1 = fc.evaluations[2 * k + 1];
                    let g0 = gc.evaluations[2 * k];
                    let g1 = gc.evaluations[2 * k + 1];
                    let f2 = f1 + f1 - f0;
                    let g2 = g1 + g1 - g0;
                    (a0 + f0 * g0, a1 + f1 * g1, a2 + f2 * g2)
                })
                .reduce(|| (Fr::zero(), Fr::zero(), Fr::zero()), |(x0, x1, x2), (y0, y1, y2)| (x0 + y0, x1 + y1, x2 + y2));
            std::hint::black_box((s0, s1, s2));
            t_round += s.elapsed().as_secs_f64();

            let r = Fr::from(7u64);
            let s = Instant::now();
            let fe: Vec<Fr> = fc.evaluations.par_chunks_exact(2).map(|p| p[0] + r * (p[1] - p[0])).collect();
            let ge: Vec<Fr> = gc.evaluations.par_chunks_exact(2).map(|p| p[0] + r * (p[1] - p[0])).collect();
            t_fold += s.elapsed().as_secs_f64();
            fc = DenseMultilinearExtension::from_evaluations_vec(fc.num_vars - 1, fe);
            gc = DenseMultilinearExtension::from_evaluations_vec(gc.num_vars - 1, ge);
        }
    }
    let n = iters as f64;
    let (a, b, c) = (t_sum / n * 1e6, t_round / n * 1e6, t_fold / n * 1e6);
    println!("    phases (us/call): claimed_sum {:.1} | round_poly {:.1} | fold {:.1} | sum {:.1}", a, b, c, a + b + c);
}

// A representative per-token weight-matmul mix for Llama-3.2-1B decode
// (contraction dim = n_k_vars). GQA: k/v proj also contract over d_model.
// (n_k_vars, count_per_token)
const MIX: &[(usize, usize)] = &[
    (11, 16 * 4), // q,k,v,o proj: contract 2048  (k/v smaller out, same k)
    (11, 16 * 2), // gate, up: contract 2048
    (13, 16 * 1), // down: contract 8192
    (11, 1),      // lm_head: contract 2048
];

// Serial vs parallel crossover for a degree-2 round-poly map-reduce, to
// pick PAR_MIN_PAIRS. Prints us/call at each `half` so we can see where the
// parallel dispatch overhead stops dominating the reduction work.
fn crossover() {
    use rayon::prelude::*;
    let mut rng = test_rng();
    println!("\n--- round-poly serial-vs-parallel crossover (us/call) ---");
    for pow in 10..=17 {
        let half = 1usize << pow;
        let f: Vec<Fr> = (0..2 * half).map(|_| Fr::rand(&mut rng)).collect();
        let g: Vec<Fr> = (0..2 * half).map(|_| Fr::rand(&mut rng)).collect();
        let body = |k: usize| {
            let (f0, f1) = (f[2 * k], f[2 * k + 1]);
            let (g0, g1) = (g[2 * k], g[2 * k + 1]);
            let f2 = f1 + f1 - f0;
            let g2 = g1 + g1 - g0;
            (f0 * g0, f1 * g1, f2 * g2)
        };
        let iters = 2000usize.max(1 << 22 >> pow);
        let s = std::time::Instant::now();
        for _ in 0..iters {
            let mut acc = (Fr::zero(), Fr::zero(), Fr::zero());
            for k in 0..half { let p = body(k); acc = (acc.0 + p.0, acc.1 + p.1, acc.2 + p.2); }
            std::hint::black_box(acc);
        }
        let ser = s.elapsed().as_secs_f64() / iters as f64 * 1e6;
        let s = std::time::Instant::now();
        for _ in 0..iters {
            let acc = (0..half).into_par_iter()
                .fold(|| (Fr::zero(), Fr::zero(), Fr::zero()), |a, k| { let p = body(k); (a.0 + p.0, a.1 + p.1, a.2 + p.2) })
                .reduce(|| (Fr::zero(), Fr::zero(), Fr::zero()), |x, y| (x.0 + y.0, x.1 + y.1, x.2 + y.2));
            std::hint::black_box(acc);
        }
        let par = s.elapsed().as_secs_f64() / iters as f64 * 1e6;
        println!("  half=2^{:<2} ({:>6}): serial {:>8.2} | parallel {:>8.2}  {}", pow, half, ser, par,
            if par < ser { "<- parallel wins" } else { "" });
    }
}

fn main() {
    // Entry point: rayon pool from the cgroup quota, not `nproc`. See src/runtime.rs.
    zkml_proto::runtime::init_rayon_pool();
    zkml_proto::backend::ensure_parallel_pool();
    println!("threads: {}", rayon::current_num_threads());
    crossover();

    for &n in &[11usize, 13] {
        let f_rand = rand_field_mle(n);
        let g_rand = rand_field_mle(n);
        let f_fp8 = fp8_mle(n);
        let iters = if n <= 11 { 400 } else { 120 };
        let t_rand = time_prove(&f_rand, &g_rand, iters);
        let t_mixed = time_prove(&f_fp8, &g_rand, iters);
        println!(
            "n_k={:2} ({} elems): prove full-width {:.1} us | fp8-f x rand-g {:.1} us",
            n, 1usize << n, t_rand * 1e6, t_mixed * 1e6
        );
        phase_breakdown(&f_rand, &g_rand, iters.min(80));
    }

    // Estimated per-token mm.rounds from the representative mix.
    let mut per_token = 0.0;
    for &(n, count) in MIX {
        let f = rand_field_mle(n);
        let g = rand_field_mle(n);
        let t = time_prove(&f, &g, if n <= 11 { 200 } else { 80 });
        per_token += t * count as f64;
    }
    println!("\nestimated per-token mm.rounds (weight matmuls only): {:.1} ms", per_token * 1e3);
}
