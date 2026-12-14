//! Issue #109 P3 — A/B for the fused zero-check round 0. Bench only.
//! In-process, alternating, min-of-N, one witness per shape.
//!
//! Arm M (materialised, the pre-P3 body): `zc_columns_materialized` then
//! `prove3_ext`. Arm F (fused, shipped): `zc_rows` then `prove3_ext_stacked`.
//! Both arms include `eq(τ,·)` (P1's parallel body in both). Every rep asserts
//! the two proofs, finals and post-proof transcript states are identical.
//! Peak RSS per arm: `/proc/self/clear_refs` ← 5 resets VmHWM, then
//! `VmHWM − VmRSS(before)`.
//!
//!   cargo run --release --example p3_zcfuse_ab -- wexp <n_vars> <reps> [threads]
//!   cargo run --release --example p3_zcfuse_ab -- creq <n_vars> <reps> [threads]
use ark_ff::UniformRand;
use ark_std::test_rng;
use std::time::Instant;
use zkml_proto::goldilocks::{challenge_goldilocks2, Goldilocks as B, Goldilocks2 as E};
use zkml_proto::sumcheck_ext::{prove3_ext, prove3_ext_stacked};
use zkml_proto::transcript::Transcript;

fn status_kb(key: &str) -> u64 {
    let s = std::fs::read_to_string("/proc/self/status").unwrap();
    let l = s.lines().find(|l| l.starts_with(key)).unwrap();
    l.split_whitespace().nth(1).unwrap().parse().unwrap()
}

/// (seconds, peak RSS above the pre-arm RSS in MiB, result fingerprint).
fn arm<T>(f: impl FnOnce() -> T) -> (f64, f64, T) {
    std::fs::write("/proc/self/clear_refs", "5").unwrap();
    let base = status_kb("VmRSS:");
    let t = Instant::now();
    let out = f();
    let s = t.elapsed().as_secs_f64();
    (s, (status_kb("VmHWM:").saturating_sub(base)) as f64 / 1024.0, out)
}

type Fp = (E, Vec<[E; 4]>, Vec<E>, E, E, E, E);

fn fingerprint(r: (E, zkml_proto::sumcheck_ext::Sumcheck3ExtProof, Vec<E>, E, E, E), mut t: Transcript) -> Fp {
    (r.0, r.1.round_polys, r.2, r.3, r.4, r.5, challenge_goldilocks2(&mut t))
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let which = a[1].as_str();
    let nv: usize = a[2].parse().unwrap();
    let reps: usize = a[3].parse().unwrap();
    let threads: usize = a.get(4).map_or(0, |s| s.parse().unwrap());
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
    let mut rng = test_rng();
    let n = 1usize << nv;
    let tau: Vec<E> = (0..nv).map(|_| E::rand(&mut rng)).collect();

    let (mut best_m, mut best_f) = ((f64::MAX, 0.0), (f64::MAX, 0.0));
    let mut run = |m: &(dyn Fn() -> Fp + Sync), f: &(dyn Fn() -> Fp + Sync)| {
        for rep in 0..reps {
            // Alternate which arm goes first.
            let (rm, rf) = if rep % 2 == 0 {
                let x = pool.install(|| arm(m));
                (x, pool.install(|| arm(f)))
            } else {
                let y = pool.install(|| arm(f));
                (pool.install(|| arm(m)), y)
            };
            assert!(rm.2 == rf.2, "fused proof != materialised proof at rep {rep}");
            println!("  rep {rep}: M {:.1} ms ({:.0} MiB)  F {:.1} ms ({:.0} MiB)", rm.0 * 1e3, rm.1, rf.0 * 1e3, rf.1);
            if rm.0 < best_m.0 { best_m = (rm.0, rm.1) }
            if rf.0 < best_f.0 { best_f = (rf.0, rf.1) }
        }
    };

    match which {
        "wexp" => {
            use zkml_proto::committed_wide_exp::{zc_columns_materialized, zc_rows, TabExp, WexpParams, N_COLS};
            let cfg = zkml_reduction::stark::layer_ext::attn_exp_cfg(6);
            let p = WexpParams { n_row_vars: nv / 2, n_col_vars: nv - nv / 2, mask: None, n_dim_vars: 6, cfg };
            let tab = TabExp::new(cfg).expect("tabulable");
            let cols: Vec<Vec<B>> = (0..N_COLS).map(|_| (0..n).map(|_| B::rand(&mut rng)).collect()).collect();
            let mm: Vec<B> = (0..n).map(|_| B::rand(&mut rng)).collect();
            let nu: [E; 8] = std::array::from_fn(|_| E::rand(&mut rng));
            run(
                &|| {
                    let mut t = Transcript::new(b"p3-ab");
                    let (w, f, g) = zc_columns_materialized(&p, &tab, &cols, &mm, &nu, &tau);
                    let r = prove3_ext(&w, &f, &g, &mut t);
                    fingerprint(r, t)
                },
                &|| {
                    let mut t = Transcript::new(b"p3-ab");
                    let (live, at) = zc_rows(&tab, &cols, &mm, &nu, &tau);
                    let r = prove3_ext_stacked(n, live, &at, &mut t);
                    fingerprint(r, t)
                },
            );
        }
        "creq" => {
            use zkml_proto::committed_requant::{arg_layout, zc_columns_materialized, zc_rows, DEPLOYED};
            let p = DEPLOYED;
            let lay = arg_layout(&p);
            let ncv = nv - nv / 2;
            let cols: Vec<Vec<B>> = (0..lay.n_cols).map(|_| (0..n).map(|_| B::rand(&mut rng)).collect()).collect();
            let d_int: Vec<u128> = (0..n >> ncv).map(|k| k as u128 + 1).collect();
            let nu: [E; 10] = std::array::from_fn(|_| E::rand(&mut rng));
            run(
                &|| {
                    let mut t = Transcript::new(b"p3-ab");
                    let (w, f, g) = zc_columns_materialized(&p, &lay, &cols, ncv, &d_int, &nu, &tau);
                    let r = prove3_ext(&w, &f, &g, &mut t);
                    fingerprint(r, t)
                },
                &|| {
                    let mut t = Transcript::new(b"p3-ab");
                    let (live, at) = zc_rows(&lay, &cols, ncv, &d_int, &nu, &tau);
                    let r = prove3_ext_stacked(n, live, &at, &mut t);
                    fingerprint(r, t)
                },
            );
        }
        "phases" => {
            // Fused wide-exp only: where the fused arm's wall goes.
            use zkml_proto::committed_wide_exp::{zc_rows, TabExp, N_COLS};
            let tab = TabExp::new(zkml_reduction::stark::layer_ext::attn_exp_cfg(6)).expect("tabulable");
            let cols: Vec<Vec<B>> = (0..N_COLS).map(|_| (0..n).map(|_| B::rand(&mut rng)).collect()).collect();
            let mm: Vec<B> = (0..n).map(|_| B::rand(&mut rng)).collect();
            let nu: [E; 8] = std::array::from_fn(|_| E::rand(&mut rng));
            for _ in 0..reps {
                pool.install(|| {
                    let t0 = Instant::now();
                    let (live, at) = zc_rows(&tab, &cols, &mm, &nu, &tau);
                    let t1 = Instant::now();
                    let mut t = Transcript::new(b"p3-ab");
                    let (rp, r, f) = zkml_proto::sumcheck_ext::stacked_round0(n, live, &at, &mut t);
                    let t2 = Instant::now();
                    let x = zkml_proto::sumcheck_ext::prove3_ext(&f[0], &f[1], &f[2], &mut t);
                    let t3 = Instant::now();
                    std::hint::black_box((rp, r, x.0));
                    println!(
                        "  eq {:.1} ms, round0 (2 passes) {:.1} ms, tail ~{:.1} ms",
                        (t1 - t0).as_secs_f64() * 1e3,
                        (t2 - t1).as_secs_f64() * 1e3,
                        (t3 - t2).as_secs_f64() * 1e3
                    );
                });
            }
            return;
        }
        _ => panic!("wexp | creq | phases"),
    }
    println!(
        "{which} n_vars={nv} threads={} min-of-{reps}: materialised {:.1} ms / {:.0} MiB peak, fused {:.1} ms / {:.0} MiB peak -> fused is {:.2}x faster, {:.0} MiB less peak",
        pool.current_num_threads(), best_m.0 * 1e3, best_m.1, best_f.0 * 1e3, best_f.1, best_m.0 / best_f.0, best_m.1 - best_f.1
    );
}
