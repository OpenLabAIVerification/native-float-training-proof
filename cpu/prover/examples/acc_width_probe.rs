//! LEAF PROBE for the witness-GEMM ACCUMULATOR WIDTH.
//!
//! The default witness GEMM is the INTEGER engine, not the field one:
//! `matmul_fp8_weight_t_witness_inner`, `matmul_fp8_weight_witness_inner`,
//! `matmul_t_inner` and `matmul_int` (all in `src/matmul.rs`) accumulate in
//! **i128**, guarded only against `2^126`. At real Llama-3.2-1B forward widths
//! the true bound is `a_max * w_max * K <= 2^18 * 2^18 * 2^13 = 2^49` — i.e.
//! i128 is carrying 77 spare bits and blocking every SIMD form.
//!
//! This probe times the SAME dot-product at the SAME shapes in four widths:
//!   i128 acc / i64 ops   -- what ships today
//!   i64  acc / i64 ops   -- the format-INDEPENDENT narrowing (fp8 unchanged)
//!   i64  acc / i32 ops   -- fp8's 18-bit integer image still fits i32
//!   i32  acc / i8  ops   -- the int8 proposal's ceiling
//!
//! `ZKML_ACC_REPS` (default 3), `ZKML_ACC_SEQ` rows (default 128).
use std::time::Instant;

fn main() {
    zkml_proto::runtime::init_rayon_pool();
    use rayon::prelude::*;
    let reps: usize = std::env::var("ZKML_ACC_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(3);
    let rows: usize = std::env::var("ZKML_ACC_SEQ").ok().and_then(|v| v.parse().ok()).unwrap_or(128);

    // (name, k_dim, out_dim) -- the real 1B forward projection shapes.
    let cases: &[(&str, usize, usize)] =
        &[("qkvo   ", 2048, 2048), ("mlp_up ", 2048, 8192), ("mlp_dn ", 8192, 2048)];

    // Dense, zero-mean-ish operands on the 2^-9 grid: |a| < 2^18 (fp8's integer
    // image), |w| < 2^18. A sparse fixture would let the `av != 0` skip lie.
    let h = |i: usize, s: u64| ((i as u64).wrapping_add(s).wrapping_mul(2654435761) >> 11);
    let mk_a = |n: usize, s: u64| -> Vec<i64> { (0..n).map(|i| (h(i, s) % (1 << 19)) as i64 - (1 << 18)).collect() };

    println!("acc-width probe: rows={rows} threads={} reps={reps}", rayon::current_num_threads());
    println!("{:8} {:>12} {:>10} {:>10} {:>10} {:>10}", "case", "GMAC", "i128/i64", "i64/i64", "i64/i32", "i32/i8");
    for &(name, k, out) in cases {
        let a = mk_a(rows * k, 1);
        let w = mk_a(out * k, 2); // (out x k) row-major: the _t_witness layout
        let a32: Vec<i32> = a.iter().map(|&v| v as i32).collect();
        let w32: Vec<i32> = w.iter().map(|&v| v as i32).collect();
        let a8: Vec<i8> = a.iter().map(|&v| (v >> 11) as i8).collect();
        let w8: Vec<i8> = w.iter().map(|&v| (v >> 11) as i8).collect();

        // Each arm returns the raw integer accumulators; the (identical, format-
        // independent) field-conversion tail is excluded on purpose so the number
        // is the accumulator's own cost.
        let t128 = time(reps, || {
            (0..rows * out).into_par_iter().map(|idx| {
                let (i, f) = (idx / out, idx % out);
                let (ar, wr) = (&a[i * k..(i + 1) * k], &w[f * k..(f + 1) * k]);
                let mut acc = 0i128;
                for (av, wv) in ar.iter().zip(wr) { acc += (*av as i128) * (*wv as i128); }
                acc as i64
            }).sum::<i64>()
        });
        let t64 = time(reps, || {
            (0..rows * out).into_par_iter().map(|idx| {
                let (i, f) = (idx / out, idx % out);
                let (ar, wr) = (&a[i * k..(i + 1) * k], &w[f * k..(f + 1) * k]);
                let mut acc = 0i64;
                for (av, wv) in ar.iter().zip(wr) { acc = acc.wrapping_add(av.wrapping_mul(*wv)); }
                acc
            }).sum::<i64>()
        });
        let t32 = time(reps, || {
            (0..rows * out).into_par_iter().map(|idx| {
                let (i, f) = (idx / out, idx % out);
                let (ar, wr) = (&a32[i * k..(i + 1) * k], &w32[f * k..(f + 1) * k]);
                let mut acc = 0i64;
                for (av, wv) in ar.iter().zip(wr) { acc = acc.wrapping_add((*av as i64) * (*wv as i64)); }
                acc
            }).sum::<i64>()
        });
        let t8 = time(reps, || {
            (0..rows * out).into_par_iter().map(|idx| {
                let (i, f) = (idx / out, idx % out);
                let (ar, wr) = (&a8[i * k..(i + 1) * k], &w8[f * k..(f + 1) * k]);
                let mut acc = 0i32;
                for (av, wv) in ar.iter().zip(wr) { acc = acc.wrapping_add((*av as i32) * (*wv as i32)); }
                acc as i64
            }).sum::<i64>()
        });
        let g = (rows * k * out) as f64 / 1e9;
        println!("{name} {g:>12.3} {:>10.4} {:>10.4} {:>10.4} {:>10.4}", t128, t64, t32, t8);
        println!("{:8} {:>12} {:>10.2} {:>10.2} {:>10.2} {:>10.2}", "  GMAC/s", "", g / t128, g / t64, g / t32, g / t8);
    }

    // ---- THE PRODUCTION ARMS -------------------------------------------------
    // `gpu_pipeline.rs:1756` (`witness_gemm_scaled`) USED to run `matmul_field`
    // — the FIELD engine, one Goldilocks Montgomery mul per MAC — as the host
    // witness GEMM; it now tries the INTEGER engine `matmul_int` first, which is
    // bit-identical on the grid, and `ZKML_WITNESS_FIELD_GEMM=1` restores the old
    // arm. This is the interleaved, in-process, min-of-reps A/B that sizes that
    // swap independently of machine load: both arms take real fp8-grid field
    // operands, so the integer arm PAYS its `to_small_ints` grid scan (which the
    // raw-int arms above do not).
    use zkml_proto::fp8::Fp8;
    use zkml_proto::goldilocks::Goldilocks as B;
    use zkml_proto::matmul::Matrix;
    println!("\n{:8} {:>12} {:>12} {:>12} {:>8} {:>8}", "case", "GMAC", "field_s", "integer_s", "fld G/s", "int G/s");
    for &(name, k, out) in cases {
        let mkf = |n: usize, s: u64| -> Vec<B> {
            (0..n)
                .map(|i| Fp8::quantize(((h(i, s) % 2048) as f64 / 2048.0 - 0.5) * 0.0625).to_field::<B>())
                .collect()
        };
        let a = Matrix::new(mkf(rows * k, 3), rows.trailing_zeros() as usize, k.trailing_zeros() as usize);
        let b = Matrix::new(mkf(k * out, 4), k.trailing_zeros() as usize, out.trailing_zeros() as usize);
        let mut guard = B::from(0u64);
        let mut tf = f64::INFINITY;
        let mut ti = f64::INFINITY;
        for _ in 0..reps {
            let t = Instant::now();
            let c = zkml_proto::matmul::matmul_field(&a, &b);
            tf = tf.min(t.elapsed().as_secs_f64());
            guard += c.evals[0];
            let t = Instant::now();
            let d = zkml_proto::matmul::matmul(&a, &b);
            ti = ti.min(t.elapsed().as_secs_f64());
            assert_eq!(c.evals, d.evals, "{name}: integer engine must be bit-identical");
            guard += d.evals[0];
        }
        std::hint::black_box(guard);
        let g = (rows * k * out) as f64 / 1e9;
        println!("{name} {g:>12.3} {tf:>12.4} {ti:>12.4} {:>8.2} {:>8.2}", g / tf, g / ti);
    }
}

fn time(reps: usize, f: impl Fn() -> i64) -> f64 {
    let mut best = f64::INFINITY;
    let mut guard = 0i64;
    for _ in 0..reps {
        let t = Instant::now();
        guard = guard.wrapping_add(f());
        best = best.min(t.elapsed().as_secs_f64());
    }
    std::hint::black_box(guard);
    best
}
