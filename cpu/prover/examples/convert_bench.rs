//! Microbenchmark for the quantized-value -> field-element conversion that
//! dominates weight load (fp8_to_field over 1.24B Llama weights) and feeds
//! every per-token operand cast. Compares the table-served `to_field`
//! against the direct two-multiplication formula it replaced.
//!
//! Usage: convert_bench [n_elements]   (default 200_000_000)

use ark_bn254::Fr;
use ark_ff::PrimeField;
use rayon::prelude::*;
use std::time::Instant;
use zkml_proto::bf16::Bf16;
use zkml_proto::dyadic::Dyadic;
use zkml_proto::fp8::Fp8;

fn formula<T: Dyadic, F: PrimeField>(v: T) -> F {
    let (sign, mantissa_int, k) = v.dyadic();
    let magnitude = F::from(mantissa_int as u64) * zkml_proto::wide::pow2::<F>(k);
    if sign { -magnitude } else { magnitude }
}

/// The pre-change hot path: pow2 served through a shared Mutex<HashMap>
/// on every call (what the 564s Llama weight load actually ran).
fn formula_mutex_pow2<T: Dyadic, F: PrimeField>(v: T, table: &std::sync::Mutex<Vec<F>>) -> F {
    const HALF: i32 = 1024;
    let (sign, mantissa_int, k) = v.dyadic();
    let p2 = table.lock().unwrap()[(HALF + k) as usize];
    let magnitude = F::from(mantissa_int as u64) * p2;
    if sign { -magnitude } else { magnitude }
}

fn bench<T: Dyadic + Send + Sync>(name: &str, vals: &[T]) {
    // Warm the tables outside the timed region.
    let _: Fr = vals[0].to_field();
    let _: Fr = formula(vals[0]);

    let mutex_table: std::sync::Mutex<Vec<Fr>> =
        std::sync::Mutex::new((-1024i32..1024).map(|e| zkml_proto::wide::pow2::<Fr>(e.clamp(-1023, 1023))).collect());
    let t = Instant::now();
    let s_mutex: Fr = vals.par_iter().map(|v| formula_mutex_pow2::<T, Fr>(*v, &mutex_table)).sum();
    let d_mutex = t.elapsed();
    println!(
        "{name}: old (mutex pow2) {:.3}s ({:.1} ns/elt)",
        d_mutex.as_secs_f64(),
        d_mutex.as_secs_f64() * 1e9 / vals.len() as f64
    );
    let _ = s_mutex;

    let t = Instant::now();
    let s_formula: Fr = vals.par_iter().map(|v| formula::<T, Fr>(*v)).sum();
    let d_formula = t.elapsed();

    let t = Instant::now();
    let s_table: Fr = vals.par_iter().map(|v| v.to_field::<Fr>()).sum();
    let d_table = t.elapsed();

    assert_eq!(s_table, s_formula, "table and formula disagree");
    let n = vals.len() as f64;
    println!(
        "{name}: n={} formula {:.3}s ({:.1} ns/elt)  table {:.3}s ({:.1} ns/elt)  speedup {:.1}x",
        vals.len(),
        d_formula.as_secs_f64(),
        d_formula.as_secs_f64() * 1e9 / n,
        d_table.as_secs_f64(),
        d_table.as_secs_f64() * 1e9 / n,
        d_formula.as_secs_f64() / d_table.as_secs_f64(),
    );
}

fn main() {
    // Entry point: rayon pool from the cgroup quota, not `nproc`. Must precede
    // the `current_num_threads()` below, which would otherwise instantiate the
    // host-sized default pool. See src/runtime.rs.
    zkml_proto::runtime::init_rayon_pool();
    let n: usize = std::env::args().nth(1).and_then(|a| a.parse().ok()).unwrap_or(200_000_000);
    println!("threads: {}", rayon::current_num_threads());

    // Cycle through the full alphabet so the branch/table access pattern is
    // realistic (weights hit all 256 FP8 patterns).
    let fp8: Vec<Fp8> = (0..n).map(|i| Fp8::from_bits((i % 256) as u32)).collect();
    bench("fp8 ", &fp8);
    drop(fp8);

    let bf16: Vec<Bf16> = (0..n / 2).map(|i| Bf16::from_bits((i % 65536) as u32).ftz()).collect();
    bench("bf16", &bf16);
}
