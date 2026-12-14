//! Stage microbenchmarks of the verifier at production sizes (`#[ignore]`: run with `--ignored --nocapture`).
//!
//! They time the PUBLIC-TABLE stages of `zkml_verify_file`, which depend on the statement and not on the proof bytes:
//!   S1 `tab_exp` + `tab_exp_b` (the 2^25-entry TabExp: build, field mirror, small-word registration),
//!   S2 16 evaluations of `table_mle` on that table at fresh GF(p^3) points (one per layer, `tab_ip`),
//!   S3 640 `rope_weights_at` calls (40 per layer) on a 2^17-entry fixed-point cos/sin pair,
//!      with the exact table compare of every call.
//! Each prints one `STAGE <name> s=<seconds> check=<value>` line; `check` is a value that must be equal at every
//! pool size and in every build (it is how the speedup is shown to change no value).
//! Pool size: `ZKML_BENCH_THREADS=N` (default 1).

use std::time::Instant;
use zkml_reduction::cast_exact_ref::exp::ExpCfg;
use zkml_reduction::fasr_next::field::{canon, table_mle};
use zkml_reduction::goldilocks::{from_canon, Goldilocks, Goldilocks3};

fn xs(x: &mut u64) -> u64 {
    *x ^= *x << 13;
    *x ^= *x >> 7;
    *x ^= *x << 17;
    *x
}

fn rnd3(x: &mut u64) -> Goldilocks3 {
    Goldilocks3::new(from_canon(xs(x) % 0xFFFF_FFFF_0000_0001), from_canon(xs(x) % 0xFFFF_FFFF_0000_0001), from_canon(xs(x) % 0xFFFF_FFFF_0000_0001))
}

fn pool() -> rayon::ThreadPool {
    let n = std::env::var("ZKML_BENCH_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(1usize);
    rayon::ThreadPoolBuilder::new().num_threads(n).build().expect("pool")
}

fn h3(v: &Goldilocks3) -> u64 {
    [v.c0, v.c1, v.c2].iter().fold(0u64, |a, c| a.rotate_left(17) ^ canon(*c))
}

/// A fixed-point value `round(x 2^14) / 2^14` as a field element (the form of the production rope tables, which
/// carry `frac_bits` fractional bits, so the `Scaled` path of `rope_contract` is the one that runs).
fn bf16_field(x: f64) -> Goldilocks {
    use ark_ff::Field;
    let m = (x * 16384.0).round() as i64;
    let v = from_canon(m.unsigned_abs()) * from_canon(1u64 << 14).inverse().expect("2^14");
    if m < 0 { -v } else { v }
}

#[test]
#[ignore = "bench: production-size stages, prints STAGE lines"]
fn stage_bench() {
    let pool = pool();
    pool.install(|| {
        let mut x = 0x1234_ABCD_9876_5432u64;
        // S1
        let c = ExpCfg::attention(6).expect("head dim 2^6");
        let t0 = Instant::now();
        let tab = zkml_reduction::skel::tab_exp(c).expect("TabExp");
        let s_build = t0.elapsed().as_secs_f64();
        let t1 = Instant::now();
        let b = zkml_reduction::skel::tab_exp_b(c).expect("TabExp as base elements");
        let s_mirror = t1.elapsed().as_secs_f64();
        let chk = tab.t.iter().step_by(4099).fold(0u64, |a, v| a.rotate_left(5) ^ v);
        println!("STAGE S1a_tab_exp_build s={s_build:.4} check={chk:016x} lb={} entries={}", tab.lb, tab.t.len());
        println!("STAGE S1b_tab_exp_b_mirror s={s_mirror:.4} check={:016x}", canon(b[b.len() / 3]));
        // S2
        let rhos: Vec<Vec<Goldilocks3>> = (0..16).map(|_| (0..tab.lb).map(|_| rnd3(&mut x)).collect()).collect();
        let t2 = Instant::now();
        let mut acc = 0u64;
        for rho in &rhos {
            let v = table_mle::<Goldilocks3>(&b, rho).expect("table_mle");
            acc = acc.rotate_left(3) ^ h3(&v);
        }
        println!("STAGE S2_table_mle_x16 s={:.4} check={acc:016x}", t2.elapsed().as_secs_f64());
        // S3
        let n = 17usize;
        let (h, lo) = (1usize << (n - 8), 1usize << 8);
        let mut cs = Vec::with_capacity(1 << n);
        let mut ss = Vec::with_capacity(1 << n);
        for i in 0..(1usize << n) {
            let (pos, j) = ((i >> 5) as f64, (i & 31) as f64);
            let ang = pos * 500_000f64.powf(-j / 32.0);
            cs.push(bf16_field(ang.cos()));
            ss.push(bf16_field(ang.sin()));
        }
        let rho: Vec<Goldilocks3> = (0..n).map(|_| rnd3(&mut x)).collect();
        let ks: Vec<Vec<Goldilocks3>> = (0..640).map(|_| (0..n).map(|_| rnd3(&mut x)).collect()).collect();
        let t3 = Instant::now();
        let mut acc3 = 0u64;
        for k in &ks {
            let v = zkml_reduction::stark::attn::ext::rope_weights_at(&rho, k, &cs, &ss).expect("rope");
            acc3 = acc3.rotate_left(3) ^ h3(&v);
        }
        println!("STAGE S3_rope_x640 s={:.4} check={acc3:016x} h={h} lo={lo}", t3.elapsed().as_secs_f64());
        // S3b: the same 640 calls as the verifier makes them: 16 layers x 40 calls, a RopeScope per layer
        let t4 = Instant::now();
        let mut acc4 = 0u64;
        for layer in ks.chunks(40) {
            let _scope = zkml_reduction::goldilocks::rope_scope(&cs, &ss);
            for k in layer {
                let v = zkml_reduction::stark::attn::ext::rope_weights_at(&rho, k, &cs, &ss).expect("rope");
                acc4 = acc4.rotate_left(3) ^ h3(&v);
            }
        }
        println!("STAGE S3b_rope_x640_scoped s={:.4} check={acc4:016x} h={h} lo={lo}", t4.elapsed().as_secs_f64());
        assert_eq!(acc3, acc4, "the scoped calls must give the same values");
    });
}

#[test]
#[ignore = "bench: GF(p^3) product, ark operator against mul3_lazy"]
fn ext3_mul_bench() {
    let mut x = 0xABCD_1234_5678_9999u64;
    let ys: Vec<Goldilocks3> = (0..1024).map(|_| rnd3(&mut x)).collect();
    let n = 20_000_000usize;
    let t0 = Instant::now();
    let mut a = rnd3(&mut x);
    for i in 0..n {
        a = a * ys[i & 1023];
    }
    let s_ark = t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    let mut b = rnd3(&mut x);
    let mut x2 = 0xABCD_1234_5678_9999u64;
    let _ = rnd3(&mut x2);
    let _ = (0..1024).map(|_| rnd3(&mut x2)).count();
    for i in 0..n {
        b = zkml_reduction::goldilocks::mul3_lazy(&b, &ys[i & 1023]);
    }
    let s_lazy = t1.elapsed().as_secs_f64();
    println!("STAGE E3MUL ark s={s_ark:.4} ns/op={:.2} lazy s={s_lazy:.4} ns/op={:.2} chk_ark={:016x} chk_lazy={:016x}", s_ark / n as f64 * 1e9, s_lazy / n as f64 * 1e9, h3(&a), h3(&b));
}
