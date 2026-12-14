// Shared by the P4A round-form tests. The verifier here is written from spec
// 11.9b (b) and shares no code with any crate verifier.
#![allow(dead_code)]

use ark_ff::{Field, One, Zero};
use ark_std::rand::{rngs::StdRng, SeedableRng};
use ark_std::UniformRand;
use zkml_reduction::goldilocks::{challenge_goldilocks2, lift, Ext, Goldilocks};
use zkml_reduction::transcript::Transcript;

pub type E = Ext;

pub fn rng(seed: u64) -> StdRng {
    StdRng::seed_from_u64(seed)
}

pub fn rand_vec(n: usize, r: &mut StdRng) -> Vec<E> {
    (0..n).map(|_| E::rand(r)).collect()
}

/// Lagrange interpolation on the nodes 0..vals.len().
pub fn lagrange(vals: &[E], x: E) -> E {
    let mut acc = E::zero();
    for (i, &v) in vals.iter().enumerate() {
        let mut num = E::one();
        let mut den = E::one();
        for j in 0..vals.len() {
            if i != j {
                num *= x - lift(Goldilocks::from(j as u64));
                den *= lift(Goldilocks::from(i as u64)) - lift(Goldilocks::from(j as u64));
            }
        }
        acc += v * num * den.inverse().unwrap();
    }
    acc
}

/// What the prover writes in a round at degree `d`: form (b) is `s(0)` then
/// `s(2..=d)`; form (a) is every value `s(0..=d)`. Indexing is explicit.
pub fn written(rp: &[E], form_b: bool) -> Vec<E> {
    if form_b {
        let mut w = vec![rp[0]];
        w.extend_from_slice(&rp[2..]);
        w
    } else {
        rp.to_vec()
    }
}

/// Verify rounds given only the written values. Form (b): `s(1) = claim -
/// s(0)`; form (a): all values sent and `s(0) + s(1) = claim`. The transcript
/// absorbs exactly the written values. Returns the point and the final claim.
pub fn verify_rounds(
    claim: E,
    rounds: &[Vec<E>],
    d: usize,
    form_b: bool,
    t: &mut Transcript,
) -> Option<(Vec<E>, E)> {
    let mut claim = claim;
    let mut point = Vec::new();
    for w in rounds {
        let vals: Vec<E> = if form_b {
            if w.len() != d {
                return None;
            }
            let mut v = vec![w[0], claim - w[0]];
            v.extend_from_slice(&w[1..]);
            v
        } else {
            if w.len() != d + 1 || w[0] + w[1] != claim {
                return None;
            }
            w.clone()
        };
        t.absorb_ext_slice(w);
        let r = challenge_goldilocks2(t);
        claim = lagrange(&vals, r);
        point.push(r);
    }
    Some((point, claim))
}

pub fn mle(evals: &[E], point: &[E]) -> E {
    zkml_reduction::sumcheck_ext::eval_ext_mle(evals, point)
}

pub fn mle_base(evals: &[Goldilocks], point: &[E]) -> E {
    zkml_reduction::sumcheck_ext::eval_base_at_ext(evals, point)
}
