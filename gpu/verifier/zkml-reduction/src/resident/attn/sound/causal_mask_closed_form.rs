#![cfg(test)]
//! The gate on [`causal_mask_mle`], the production replacement for the
//! `O(s²)` host MLE evaluation of the causal mask (`H·L = 512` calls per
//! model on the prover, the same again on the auditor). Bit-exactness against
//! the dense evaluation is what makes it a fingerprint-NEUTRAL change: the
//! emitted claim value is identical, so no transcript byte moves.
use super::*;
use crate::sumcheck_ext::eval_base_at_ext;
use ark_std::{rand::SeedableRng, UniformRand};

#[test]
fn closed_form_matches_the_dense_mask_mle() {
    let mut rng = ark_std::rand::rngs::StdRng::seed_from_u64(20260818);
    for n in 1..=7usize {
        let mask = causal_mask_ss(n);
        for _ in 0..4 {
            let pt: Vec<E> = (0..2 * n).map(|_| E::rand(&mut rng)).collect();
            assert_eq!(
                causal_mask_mle(n, &pt),
                eval_base_at_ext(&mask, &pt),
                "closed form diverges from the dense mask MLE at n_s_vars={n}"
            );
        }
    }
}

/// The closed form must agree on the BOOLEAN hypercube too — that is where
/// it is the indicator itself, so a sign or an index-convention slip that a
/// random point happens to survive shows up here.
#[test]
fn closed_form_matches_the_mask_on_the_hypercube() {
    for n in 1..=4usize {
        let s = 1usize << n;
        let mask = causal_mask_ss(n);
        for i in 0..s {
            for j in 0..s {
                // point[k] = bit k of j, point[n+k] = bit k of i.
                let pt: Vec<E> = (0..n)
                    .map(|k| E::from(((j >> k) & 1) as u64))
                    .chain((0..n).map(|k| E::from(((i >> k) & 1) as u64)))
                    .collect();
                assert_eq!(
                    causal_mask_mle(n, &pt),
                    crate::goldilocks::lift(mask[i * s + j]),
                    "closed form wrong at (i={i}, j={j}), n_s_vars={n}"
                );
            }
        }
    }
}
