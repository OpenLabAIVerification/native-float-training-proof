//! Issue #109 — pricing probe for the two claim-batch levers in
//! `full_zkp_training@8ce4b36f:cpu/docs/findings/softmax-argument-floor-2026-10-02.md`. Bench only; touches no
//! product code. Alternating, min-of-N, one process, one witness.
//!
//! 1. `eq`: `goldilocks::eq_weights` (serial — the `sub.eq` body inside
//!    `prove_batch_slots_ext`) against a tensor-split rayon build of the same
//!    vector (asserted equal).
//! 2. `batch`: the shipped `prove_batch_slots_ext` on one fused wide-exp block
//!    (8 slots, the real 32-claim / 7-point list), against
//!    (b) the same body with the parallel eq, and
//!    (c) SLOT-COLLAPSE: one random slot point `r`, `g = Σ_s eq(r,s)·f_s` in one
//!        pass, then a 7-claim batch over `n` instead of `8n`.
//!    (c) is a protocol change (the verifier needs every slot's value at every
//!    point); this prices its prover side only.
//!
//!   cargo run --release --example softmax_floor_probe -- <n_vars> <reps>
use ark_ff::{Field, One, UniformRand, Zero};
use ark_std::test_rng;
use rayon::prelude::*;
use std::time::Instant;
use zkml_proto::goldilocks::{challenge_goldilocks2, eq_weights, Goldilocks as B, Goldilocks2 as E};
use zkml_proto::matmul::EvalClaim;
use zkml_proto::stark::attn::ext::prove_batch_slots_ext;
use zkml_proto::sumcheck_ext::prove_ext;
use zkml_proto::transcript::Transcript;

fn lift(b: B) -> E {
    E::new(b, B::zero())
}

/// eq(z) = eq(z_lo) ⊗ eq(z_hi): `out[h·2^lo + l] = eh[h]·el[l]`, the same
/// little-endian layout `eq_weights` produces.
fn eq_par(z: &[E]) -> Vec<E> {
    let lo = z.len() / 2;
    let el = eq_weights(&z[..lo]);
    let eh = eq_weights(&z[lo..]);
    let mut out = vec![E::zero(); 1usize << z.len()];
    out.par_chunks_mut(el.len()).zip(eh.par_iter()).for_each(|(c, &h)| {
        for (o, &l) in c.iter_mut().zip(&el) {
            *o = h * l;
        }
    });
    out
}

/// `prove_batch_slots_ext`'s body, verbatim except the eq builder is a parameter.
fn batch_with(f: &[B], nv: usize, nsv: usize, claims: &[EvalClaim<E>], par: bool) -> E {
    let mut t = Transcript::new(b"probe");
    let alpha = challenge_goldilocks2(&mut t);
    let slot_len = 1usize << (nv - nsv);
    let mut w = vec![E::zero(); 1usize << nv];
    let mut power = E::one();
    let mut cached: Option<(&[E], Vec<E>)> = None;
    for c in claims {
        let mut slot = 0usize;
        for (j, z) in c.point[nv - nsv..].iter().enumerate() {
            if z.is_one() {
                slot |= 1 << j;
            }
        }
        let prefix = &c.point[..nv - nsv];
        if cached.as_ref().map_or(true, |&(p, _)| p != prefix) {
            cached = Some((prefix, if par { eq_par(prefix) } else { eq_weights(prefix) }));
        }
        let eq = &cached.as_ref().unwrap().1;
        w[slot * slot_len..(slot + 1) * slot_len]
            .par_iter_mut()
            .zip(eq.par_iter())
            .for_each(|(d, &e)| *d += power * e);
        power *= alpha;
    }
    let fe: Vec<E> = f.par_iter().map(|&x| lift(x)).collect();
    prove_ext(&w, &fe, &mut t).0
}

/// Slot-collapse: g = Σ_s eq(r,s)·f_s, then Σ_k α^k eq(z_k,·) against g over n.
fn batch_collapsed(f: &[B], n: usize, nsv: usize, points: &[Vec<E>]) -> E {
    let mut t = Transcript::new(b"probe");
    let r: Vec<E> = (0..nsv).map(|_| challenge_goldilocks2(&mut t)).collect();
    let er = eq_weights(&r);
    let len = 1usize << n;
    let mut g = vec![E::zero(); len];
    g.par_iter_mut().enumerate().for_each(|(i, gi)| {
        let mut acc = E::zero();
        for (s, &e) in er.iter().enumerate() {
            acc += e * lift(f[s * len + i]);
        }
        *gi = acc;
    });
    let alpha = challenge_goldilocks2(&mut t);
    let mut w = vec![E::zero(); len];
    let mut power = E::one();
    for z in points {
        let eq = eq_par(z);
        w.par_iter_mut().zip(eq.par_iter()).for_each(|(d, &e)| *d += power * e);
        power *= alpha;
    }
    prove_ext(&w, &g, &mut t).0
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

fn main() {
    let a: Vec<usize> = std::env::args().skip(1).filter_map(|s| s.parse().ok()).collect();
    let n = *a.first().unwrap_or(&21);
    let reps = *a.get(1).unwrap_or(&3);
    let nsv = 3;
    let nv = n + nsv;
    let rng = &mut test_rng();
    let f: Vec<B> = (0..1usize << nv).map(|_| B::from(u64::rand(rng) >> 40)).collect();
    let rp = |rng: &mut _| -> Vec<E> { (0..n).map(|_| E::rand(rng)).collect() };
    // The real claim list of one block: 8 slots at lk0, lk1, zc; (E,ZM)@tau;
    // (ATT,E)@row; E@exp; (LO,HI,MM)@pt_s — 32 claims, 7 distinct prefixes.
    let pts: Vec<Vec<E>> = (0..7).map(|_| rp(rng)).collect();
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
    let z = &pts[0];
    assert_eq!(eq_weights(z), eq_par(z), "parallel eq must be the same vector");
    let threads = rayon::current_num_threads();
    println!("n_vars={n} (fused 2^{nv}) reps={reps} rayon={threads}");
    let mut best = [f64::MAX; 5];
    for rep in 0..reps {
        let t = Instant::now();
        std::hint::black_box(eq_weights(z));
        let e0 = ms(t);
        let t = Instant::now();
        std::hint::black_box(eq_par(z));
        let e1 = ms(t);
        let t = Instant::now();
        let mut tr = Transcript::new(b"probe");
        std::hint::black_box(prove_batch_slots_ext(&f, nv, nsv, &claims, &mut tr));
        let b0 = ms(t);
        let t = Instant::now();
        std::hint::black_box(batch_with(&f, nv, nsv, &claims, true));
        let b1 = ms(t);
        let t = Instant::now();
        std::hint::black_box(batch_collapsed(&f, n, nsv, &pts));
        let b2 = ms(t);
        for (b, v) in best.iter_mut().zip([e0, e1, b0, b1, b2]) {
            *b = b.min(v);
        }
        println!(
            "rep {rep}: eq serial {e0:.1} ms | eq par {e1:.1} ms | batch shipped {b0:.1} ms | \
             batch par-eq {b1:.1} ms | batch slot-collapse {b2:.1} ms"
        );
    }
    let [e0, e1, b0, b1, b2] = best;
    println!(
        "MIN: eq serial {e0:.1} / par {e1:.1} ms ({:.2}x) | batch shipped {b0:.1} / par-eq {b1:.1} ({:.2}x) / \
         slot-collapse {b2:.1} ms ({:.2}x vs shipped)",
        e0 / e1,
        b0 / b1,
        b0 / b2
    );
    println!("eq ns/element serial {:.2} par {:.2}", e0 * 1e6 / (1u64 << n) as f64, e1 * 1e6 / (1u64 << n) as f64);
    let _ = B::ONE;
}
