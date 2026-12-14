//! Issue #109 P1 — A/B for the parallel `goldilocks::eq_weights`. Bench only.
//! In-process, alternating, min-of-N, one witness. Adapted from
//! `softmax_floor_probe.rs` (PR #110).
//!
//! 1. `eq` alone at 2^18 / 2^21 / 2^23: the serial body (`eq_weights_serial`, the
//!    pre-#109 body verbatim) against the shipped parallel arm (tensor split,
//!    indexed `map`+`collect`) and three candidates it was chosen over. Every arm
//!    is asserted equal to the serial vector. Then a 1-thread rayon pool control.
//! 2. `batch`: the shipped `prove_batch_slots_ext` on one fused wide-exp block
//!    (8 slots, the real 32-claim / 7-point list) against the pre-#109 body
//!    verbatim (serial eq). The two must leave the transcript in the same state
//!    and emit the same claim — asserted every rep.
//!
//!   cargo run --release --example eqpar_ab -- eq <reps>
//!   cargo run --release --example eqpar_ab -- batch <n_vars> <reps>
use ark_ff::{Field, One, UniformRand, Zero};
use ark_std::test_rng;
use rayon::prelude::*;
use std::time::Instant;
use zkml_proto::goldilocks::{
    challenge_goldilocks2, eq_weights, eq_weights_serial, Goldilocks as B, Goldilocks2 as E,
};
use zkml_proto::matmul::EvalClaim;
use zkml_proto::stark::attn::ext::prove_batch_slots_ext;
use zkml_proto::sumcheck_ext::prove_ext;
use zkml_proto::transcript::Transcript;
use zkml_reduction::stark::attn::ext::absorb_eval_claims;

fn lift(b: B) -> E {
    E::new(b, B::zero())
}

/// Candidate: the probe's / `GpuPipeline::eq_host`'s split, `vec![0]` + `par_chunks_mut`.
fn eq_chunks(z: &[E]) -> Vec<E> {
    let h = z.len() / 2;
    let (lo, hi) = (eq_weights_serial(&z[..h]), eq_weights_serial(&z[h..]));
    let mut out = vec![E::zero(); 1usize << z.len()];
    out.par_chunks_mut(lo.len()).zip(hi.par_iter()).for_each(|(c, &b)| {
        for (o, &a) in c.iter_mut().zip(&lo) {
            *o = a * b;
        }
    });
    out
}

/// Candidate: direct per-index product, `map`+`collect`.
fn eq_product(z: &[E]) -> Vec<E> {
    let om: Vec<E> = z.iter().map(|&x| E::ONE - x).collect();
    (0..1usize << z.len())
        .into_par_iter()
        .map(|i| {
            let mut acc = E::ONE;
            for k in 0..z.len() {
                acc *= if (i >> k) & 1 == 1 { z[k] } else { om[k] };
            }
            acc
        })
        .collect()
}

/// Candidate: the doubling, each level a parallel elementwise pass above 2^12.
fn eq_levels(z: &[E]) -> Vec<E> {
    let mut v = vec![E::ONE; 1usize << z.len()];
    let mut n = 1usize;
    for &zi in z {
        let om = E::ONE - zi;
        let (lo, hi) = v[..2 * n].split_at_mut(n);
        if n >= 1 << 12 {
            lo.par_iter_mut().zip(hi.par_iter_mut()).for_each(|(l, h)| {
                *h = *l * zi;
                *l *= om;
            });
        } else {
            for (l, h) in lo.iter_mut().zip(hi.iter_mut()) {
                *h = *l * zi;
                *l *= om;
            }
        }
        n *= 2;
    }
    v
}

/// `prove_batch_slots_ext` as of `83521db`, verbatim (serial eq), minus the
/// profile keys and the asserts. CPU build: `prove_ext_dispatch` IS `prove_ext`.
fn batch_old(f: &[B], n_vars: usize, n_slot_vars: usize, claims: &[EvalClaim<E>], transcript: &mut Transcript) -> (EvalClaim<E>, E) {
    absorb_eval_claims(transcript, claims);
    let alpha = challenge_goldilocks2(transcript);
    let slot_len = 1usize << (n_vars - n_slot_vars);
    let mut w = vec![E::zero(); 1usize << n_vars];
    let mut power = E::one();
    let mut cached: Option<(&[E], Vec<E>)> = None;
    for c in claims {
        let mut slot = 0usize;
        for (j, z) in c.point[n_vars - n_slot_vars..].iter().enumerate() {
            if z.is_one() {
                slot |= 1 << j;
            }
        }
        let prefix = &c.point[..n_vars - n_slot_vars];
        if cached.as_ref().map_or(true, |&(p, _)| p != prefix) {
            cached = Some((prefix, eq_weights_serial(prefix)));
        }
        let eq = &cached.as_ref().unwrap().1;
        w[slot * slot_len..(slot + 1) * slot_len]
            .par_iter_mut()
            .zip(eq.par_iter())
            .for_each(|(dst, &e)| *dst += power * e);
        power *= alpha;
    }
    let fe: Vec<E> = f.par_iter().map(|&x| lift(x)).collect();
    let (_sum, _sc, p, _w_final, f_final) = prove_ext(&w, &fe, transcript);
    (EvalClaim { point: p, value: f_final }, f_final)
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

fn bench_eq(reps: usize) {
    let rng = &mut test_rng();
    type Arm = fn(&[E]) -> Vec<E>;
    let arms: [(&str, Arm); 5] = [
        ("serial", eq_weights_serial::<E>),
        ("SHIPPED split+collect", eq_weights::<E>),
        ("split+par_chunks_mut", eq_chunks),
        ("per-index product", eq_product),
        ("level-parallel doubling", eq_levels),
    ];
    for n in [18usize, 21, 23] {
        let z: Vec<E> = (0..n).map(|_| E::rand(rng)).collect();
        let want = eq_weights_serial(&z);
        for (name, f) in &arms {
            assert!(f(&z) == want, "{name} differs from the serial vector at n={n}");
        }
        let mut best = [f64::MAX; 5];
        for _ in 0..reps {
            for (k, (_, f)) in arms.iter().enumerate() {
                let t = Instant::now();
                std::hint::black_box(f(&z));
                best[k] = best[k].min(ms(t));
            }
        }
        println!("eq n={n} rayon={} min-of-{reps}:", rayon::current_num_threads());
        for (k, (name, _)) in arms.iter().enumerate() {
            let r = best[0] / best[k];
            let (r, dir) = if r >= 1.0 { (r, "faster") } else { (1.0 / r, "slower") };
            println!("  {name:<26} {:>9.2} ms  ({r:.2}x {dir} than serial)", best[k]);
        }
        // 1-thread control: the shipped arm vs serial on ONE worker.
        let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let (mut s1, mut p1) = (f64::MAX, f64::MAX);
        pool.install(|| {
            for _ in 0..reps {
                let t = Instant::now();
                std::hint::black_box(eq_weights_serial(&z));
                s1 = s1.min(ms(t));
                let t = Instant::now();
                std::hint::black_box(eq_weights(&z));
                p1 = p1.min(ms(t));
            }
        });
        println!("  1-thread control: serial {s1:.2} ms, shipped {p1:.2} ms (shipped/serial = {:.3})", p1 / s1);
    }
}

fn bench_batch(n: usize, reps: usize) {
    let nsv = 3;
    let nv = n + nsv;
    let rng = &mut test_rng();
    let f: Vec<B> = (0..1usize << nv).map(|_| B::from(u64::rand(rng) >> 40)).collect();
    let pts: Vec<Vec<E>> = (0..7).map(|_| (0..n).map(|_| E::rand(rng)).collect()).collect();
    // The real claim list of one block (see softmax_floor_probe): 32 claims, 7 prefixes.
    let slots: [&[usize]; 7] = [
        &[0, 1, 2, 3, 4, 5, 6, 7],
        &[0, 1, 2, 3, 4, 5, 6, 7],
        &[5, 3],
        &[6, 5],
        &[0, 1, 2, 3, 4, 5, 6, 7],
        &[5],
        &[0, 1, 7],
    ];
    let mut claims = Vec::new();
    for (p, ss) in pts.iter().zip(slots) {
        for &s in ss {
            let mut pt = p.clone();
            pt.extend((0..nsv).map(|j| if (s >> j) & 1 == 1 { E::one() } else { E::zero() }));
            claims.push(EvalClaim { point: pt, value: E::zero() });
        }
    }
    println!("batch n_vars={n} (fused 2^{nv}) rayon={} reps={reps}", rayon::current_num_threads());
    let (mut b0, mut b1) = (f64::MAX, f64::MAX);
    for rep in 0..reps {
        let mut t0 = Transcript::new(b"eqpar");
        let t = Instant::now();
        let (c0, _) = batch_old(&f, nv, nsv, &claims, &mut t0);
        let e0 = ms(t);
        let mut t1 = Transcript::new(b"eqpar");
        let t = Instant::now();
        let (c1, _) = prove_batch_slots_ext(&f, nv, nsv, &claims, &mut t1);
        let e1 = ms(t);
        assert!(c0.point == c1.point && c0.value == c1.value, "claim differs");
        let (x0, x1): (E, E) = (challenge_goldilocks2(&mut t0), challenge_goldilocks2(&mut t1));
        assert_eq!(x0, x1, "transcript state differs after the batch");
        b0 = b0.min(e0);
        b1 = b1.min(e1);
        println!("  rep {rep}: old (serial eq) {e0:.1} ms | shipped (parallel eq) {e1:.1} ms");
    }
    println!("MIN batch n={n}: old {b0:.1} ms / shipped {b1:.1} ms = {:.2}x faster", b0 / b1);
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let num = |i: usize, d: usize| a.get(i).and_then(|s| s.parse().ok()).unwrap_or(d);
    match a.first().map(String::as_str) {
        Some("batch") => bench_batch(num(1, 21), num(2, 5)),
        _ => bench_eq(num(1, 5)),
    }
}
