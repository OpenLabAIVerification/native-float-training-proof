//! Evaluate the public one-hot selector directly from training token IDs.
//!
//! The embedding gradient scatter uses the selector evaluation to bind the
//! updated rows to the batch. The closed form avoids materializing the dense
//! matrix and requires work proportional to the sequence length and the bit
//! widths of the position and vocabulary indices.

use crate::goldilocks::Goldilocks2;
use ark_ff::{One, Zero};

type E = Goldilocks2;

/// `eq(z, idx) = Π_j [bit_j(idx) ? z_j : 1−z_j]` — the multilinear eq kernel at a
/// point and a fixed BOOLEAN index (little-endian, matching
/// `resident::reduce::eq_weights_ext`).
pub fn eq_at_index(z: &[E], idx: usize) -> E {
    let mut acc = E::one();
    for (j, &zj) in z.iter().enumerate() {
        acc *= if (idx >> j) & 1 == 1 { zj } else { E::one() - zj };
    }
    acc
}

/// The **public** one-hot MLE, evaluated straight from the token ids:
///
/// ```text
///   onehot(r_v ‖ r_s) = Σ_i eq(r_s, i) · eq(r_v, ids[i])
/// ```
///
/// (`point` is `[r_v (vocab cols) ‖ r_s (S rows)]`, the codebase's
/// `[c_vars ‖ r_vars]` layout for an `S×Vocab` row-major matrix.)
///
/// This IS the verifier's check — see the module doc. It costs
/// `O(S·(log S + log V))`, versus `O(S·V)` for a dense `eval_base_at_ext`, which
/// matters at real dims (`S·V = 32·2^17 = 4.2 M` per step for Llama-3.2-1B).
pub fn public_onehot_eval(ids: &[usize], n_s_vars: usize, n_vocab_vars: usize, point: &[E]) -> E {
    assert_eq!(ids.len(), 1usize << n_s_vars, "public_onehot_eval: ids length");
    assert_eq!(point.len(), n_vocab_vars + n_s_vars, "public_onehot_eval: point arity [vocab ‖ s]");
    let (r_v, r_s) = point.split_at(n_vocab_vars);
    let mut acc = E::zero();
    for (i, &tok) in ids.iter().enumerate() {
        assert!(tok < 1usize << n_vocab_vars, "token id {tok} out of vocab");
        acc += eq_at_index(r_s, i) * eq_at_index(r_v, tok);
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ff::UniformRand;
    use ark_std::test_rng;

    /// Dense reference: build the `S × 2^V` one-hot matrix and evaluate its MLE
    /// the `O(S·V)` way the closed form above replaces.
    ///
    /// It computes the eq kernel by TENSOR-DOUBLING rather than by calling
    /// `eq_at_index`, and that independence is load-bearing: with a shared
    /// helper, inverting the bit test inside `eq_at_index` mutates both sides of
    /// the assertion and the mutant survives. (Measured — it did.)
    fn dense_onehot_eval(ids: &[usize], n_s_vars: usize, n_vocab_vars: usize, point: &[E]) -> E {
        /// `eq_table(r)[i] = Π_j (bit_j(i) ? r_j : 1−r_j)`, built by doubling.
        fn eq_table(r: &[E]) -> Vec<E> {
            let mut t = vec![E::one()];
            for &rj in r {
                let mut next = Vec::with_capacity(t.len() * 2);
                next.extend(t.iter().map(|&e| e * (E::one() - rj))); // bit 0
                next.extend(t.iter().map(|&e| e * rj)); // bit 1
                t = next;
            }
            t
        }
        let (v, s) = (1usize << n_vocab_vars, 1usize << n_s_vars);
        let mut evals = vec![E::zero(); s * v];
        for (i, &tok) in ids.iter().enumerate() {
            evals[i * v + tok] = E::one();
        }
        // [c_vars ‖ r_vars] little-endian: index = row*V + col, col from point[..V].
        let (r_v, r_s) = point.split_at(n_vocab_vars);
        let (tv, ts) = (eq_table(r_v), eq_table(r_s));
        let mut acc = E::zero();
        for row in 0..s {
            for col in 0..v {
                acc += evals[row * v + col] * ts[row] * tv[col];
            }
        }
        acc
    }

    /// `eq_at_index` at a BOOLEAN point is the Kronecker delta. Pins the bit
    /// test itself, independently of any caller that might cancel an error in
    /// it against the same error elsewhere.
    #[test]
    fn eq_at_index_is_the_kronecker_delta_on_the_hypercube() {
        for n in 1usize..=4 {
            for a in 0..(1usize << n) {
                let z: Vec<E> = (0..n).map(|j| if (a >> j) & 1 == 1 { E::one() } else { E::zero() }).collect();
                for b in 0..(1usize << n) {
                    let want = if a == b { E::one() } else { E::zero() };
                    assert_eq!(eq_at_index(&z, b), want, "eq_at_index(z={a:b}, idx={b:b}) at n={n}");
                }
            }
        }
    }

    fn rand_point(n: usize) -> Vec<E> {
        let mut rng = test_rng();
        (0..n).map(|_| E::rand(&mut rng)).collect()
    }

    /// The closed form must equal the dense one it exists to avoid. Without this
    /// the module's whole justification ("cheaper AND the same") is unchecked.
    #[test]
    fn closed_form_matches_the_dense_onehot_mle() {
        for (n_s_vars, n_vocab_vars) in [(1usize, 2usize), (2, 3), (3, 4)] {
            let s = 1usize << n_s_vars;
            let v = 1usize << n_vocab_vars;
            let ids: Vec<usize> = (0..s).map(|i| (i * 5 + 1) % v).collect();
            let point = rand_point(n_vocab_vars + n_s_vars);
            assert_eq!(
                public_onehot_eval(&ids, n_s_vars, n_vocab_vars, &point),
                dense_onehot_eval(&ids, n_s_vars, n_vocab_vars, &point),
                "closed form diverged from the dense MLE at S=2^{n_s_vars}, V=2^{n_vocab_vars}"
            );
        }
    }

    /// Positive control for the two `should_panic` gates below: the same shape
    /// with an IN-range id does not panic, so those two are refusing the id and
    /// not something incidental about the fixture.
    #[test]
    fn the_largest_in_range_token_id_is_accepted() {
        let (n_s_vars, n_vocab_vars) = (2usize, 3usize);
        let mut ids = vec![0usize; 1 << n_s_vars];
        ids[1] = (1 << n_vocab_vars) - 1; // 7, the last valid id
        let point = rand_point(n_vocab_vars + n_s_vars);
        let got = public_onehot_eval(&ids, n_s_vars, n_vocab_vars, &point);
        assert_eq!(got, dense_onehot_eval(&ids, n_s_vars, n_vocab_vars, &point));
    }

    /// **PORTED from `zkml_proto::model::tests::out_of_range_token_is_rejected`**,
    /// deleted with the BN254-era whole-model spine. That was the tree's ONLY
    /// gate on "a token id outside the vocabulary is refused"; this module
    /// enforces it at line 49 and had no tests at all.
    ///
    /// This is the range check on public token IDs in the training scatter.
    #[test]
    #[should_panic(expected = "out of vocab")]
    fn a_token_id_at_the_vocab_boundary_is_refused() {
        let (n_s_vars, n_vocab_vars) = (2usize, 3usize);
        let mut ids = vec![0usize; 1 << n_s_vars];
        ids[1] = 1 << n_vocab_vars; // 8: one past the last valid id
        public_onehot_eval(&ids, n_s_vars, n_vocab_vars, &rand_point(n_vocab_vars + n_s_vars));
    }

    /// The same refusal well past the boundary — an id that would index a wholly
    /// different row of the embedding table.
    #[test]
    #[should_panic(expected = "out of vocab")]
    fn a_token_id_far_outside_the_vocab_is_refused() {
        let (n_s_vars, n_vocab_vars) = (2usize, 3usize);
        let mut ids = vec![0usize; 1 << n_s_vars];
        ids[3] = 12_366; // the ' Paris' id, against a vocab of 8
        public_onehot_eval(&ids, n_s_vars, n_vocab_vars, &rand_point(n_vocab_vars + n_s_vars));
    }

    /// Permuting batch tokens must move the evaluation: this is the arithmetic reason
    /// `resident::model::train_sound::a_step_that_declares_token_ids_it_did_not_train_on_rejects`
    /// can reject a reversed batch at all.
    #[test]
    fn permuting_the_ids_changes_the_evaluation() {
        let (n_s_vars, n_vocab_vars) = (2usize, 3usize);
        let ids = vec![1usize, 2, 5, 7];
        let rev: Vec<usize> = ids.iter().rev().copied().collect();
        let point = rand_point(n_vocab_vars + n_s_vars);
        assert_ne!(
            public_onehot_eval(&ids, n_s_vars, n_vocab_vars, &point),
            public_onehot_eval(&rev, n_s_vars, n_vocab_vars, &point),
            "the one-hot MLE must distinguish a batch from its reversal"
        );
    }
}
