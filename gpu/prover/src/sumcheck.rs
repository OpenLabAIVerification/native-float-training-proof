//! Sumcheck protocol for a claim of the form
//!   sum_{x in {0,1}^n} f(x) * g(x) = claimed_sum
//! where f, g are multilinear extensions with the same number of variables.
//!
//! This is the generic engine; binding the final (f(r), g(r)) claim to
//! actual committed data (a matmul, a lookup, etc.) happens in the modules
//! that use this one.

use crate::transcript::Transcript;
use ark_ff::PrimeField;
use ark_poly::{DenseMultilinearExtension, MultilinearExtension};
use rayon::prelude::*;

// **The VERIFIER half of this module lives in `zkml_reduction::sumcheck`**
// (TCB_SPLIT_MAP.md §5.2 step 2), on the same rule `sumcheck_ext` was split by:
// `verify`, `verify3`, the two proof structs on the wire, `SumcheckError`, and
// the two Lagrange interpolations — the `S` items that DEFINE what a round
// message means, and where a second copy could silently accept a different
// protocol. Re-exported, so `crate::sumcheck::verify3` and friends still
// resolve everywhere and no transcript byte moves.
//
// What remains below is prover-only: `prove`, `prove3`, the round-poly builders,
// the fold, and the rayon crossover.
pub use zkml_reduction::sumcheck::*;

/// Below this many output pairs, run a round's map-reduce and its fold
/// serially: at decode matmul sizes (2^11-2^13 elements) rayon's per-round
/// dispatch and the per-round Vec allocation dominate the trivial fold
/// arithmetic (microbench: `fold` was ~56% of `prove`, almost all overhead,
/// not multiplies). Above it, parallel work amortizes the dispatch + one
/// allocation.
///
/// Default 1<<12 (4096 pairs). The `round_poly` map-reduce alone crosses
/// over to parallel earlier (~2^10-2^11 in an isolated sweep), but the FOLD
/// on the parallel branch ALLOCATES a fresh Vec, so its true crossover is
/// higher; since both share this threshold and fold is the larger cost, the
/// fold crossover governs. End-to-end sc_bench on the 10-thread proving box
/// confirmed 1<<12 (decode-size rounds all serial) beat both a lower
/// thread-scaled threshold and the old all-parallel path. Overridable via
/// ZKML_SC_PAR_MIN for per-box tuning without a rebuild. Cached: the round
/// hot loop calls this per matmul.
fn par_min_pairs() -> usize {
    use std::sync::OnceLock;
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("ZKML_SC_PAR_MIN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(1 << 12)
    })
}

/// One sumcheck fold, bind the current free (low-order) variable to `r`,
/// halving the evaluation vector: new[k] = e[2k] + r*(e[2k+1] - e[2k]).
/// Small operands fold IN PLACE (no allocation): writing position k after
/// reading 2k, 2k+1 (both >= k, not yet overwritten) is safe ascending.
/// Large operands keep the allocating parallel map, where the work dwarfs
/// the single allocation. Bit-identical either way (same formula, and field
/// addition is associative so reduction order is irrelevant).
fn fold_in_place<F: PrimeField>(e: &mut Vec<F>, r: F) {
    let half = e.len() / 2;
    if half >= par_min_pairs() {
        let folded: Vec<F> = e.par_chunks_exact(2).map(|p| p[0] + r * (p[1] - p[0])).collect();
        *e = folded;
    } else {
        for k in 0..half {
            e[k] = e[2 * k] + r * (e[2 * k + 1] - e[2 * k]);
        }
        e.truncate(half);
    }
}

/// Degree-<=2 round polynomial for sum(f*g): evaluations at X=0,1,2 as
/// (s0,s1,s2). Serial below the parallel threshold (dispatch overhead
/// dominates the tiny map-reduce at decode sizes); field addition is
/// associative so the serial and parallel sums are bit-identical.
fn round_poly2<F: PrimeField>(f: &[F], g: &[F], half: usize) -> (F, F, F) {
    let body = |k: usize| {
        let f0 = f[2 * k];
        let f1 = f[2 * k + 1];
        let g0 = g[2 * k];
        let g1 = g[2 * k + 1];
        let f_at2 = f1 + f1 - f0; // f0 + 2*(f1-f0)
        let g_at2 = g1 + g1 - g0;
        (f0 * g0, f1 * g1, f_at2 * g_at2)
    };
    if half >= par_min_pairs() {
        (0..half)
            .into_par_iter()
            .fold(|| (F::zero(), F::zero(), F::zero()), |(a0, a1, a2), k| {
                let (p0, p1, p2) = body(k);
                (a0 + p0, a1 + p1, a2 + p2)
            })
            .reduce(|| (F::zero(), F::zero(), F::zero()), |(x0, x1, x2), (y0, y1, y2)| (x0 + y0, x1 + y1, x2 + y2))
    } else {
        let (mut s0, mut s1, mut s2) = (F::zero(), F::zero(), F::zero());
        for k in 0..half {
            let (p0, p1, p2) = body(k);
            s0 += p0;
            s1 += p1;
            s2 += p2;
        }
        (s0, s1, s2)
    }
}

/// Degree-<=3 round polynomial for sum(f*g*h): evaluations at X=0,1,2,3.
fn round_poly3<F: PrimeField>(f: &[F], g: &[F], h: &[F], half: usize) -> (F, F, F, F) {
    let body = |k: usize| {
        let (f0, f1) = (f[2 * k], f[2 * k + 1]);
        let (g0, g1) = (g[2 * k], g[2 * k + 1]);
        let (h0, h1) = (h[2 * k], h[2 * k + 1]);
        let (fd, gd, hd) = (f1 - f0, g1 - g0, h1 - h0);
        let (f2, g2, h2) = (f1 + fd, g1 + gd, h1 + hd);
        let (f3, g3, h3) = (f2 + fd, g2 + gd, h2 + hd);
        (f0 * g0 * h0, f1 * g1 * h1, f2 * g2 * h2, f3 * g3 * h3)
    };
    if half >= par_min_pairs() {
        (0..half)
            .into_par_iter()
            .fold(|| (F::zero(), F::zero(), F::zero(), F::zero()), |(a0, a1, a2, a3), k| {
                let (p0, p1, p2, p3) = body(k);
                (a0 + p0, a1 + p1, a2 + p2, a3 + p3)
            })
            .reduce(|| (F::zero(), F::zero(), F::zero(), F::zero()), |(x0, x1, x2, x3), (y0, y1, y2, y3)| {
                (x0 + y0, x1 + y1, x2 + y2, x3 + y3)
            })
    } else {
        let (mut s0, mut s1, mut s2, mut s3) = (F::zero(), F::zero(), F::zero(), F::zero());
        for k in 0..half {
            let (p0, p1, p2, p3) = body(k);
            s0 += p0;
            s1 += p1;
            s2 += p2;
            s3 += p3;
        }
        (s0, s1, s2, s3)
    }
}

/// Runs the prover side of sumcheck for sum(f * g) over the boolean
/// hypercube. Returns the claimed sum, the proof, the final random
/// evaluation point, and (f(point), g(point)) at that point -- the caller
/// is responsible for checking those two final evaluations are authentic
/// (e.g. via direct evaluation for a known witness, or a PCS opening).
pub fn prove<F: PrimeField>(
    f: &DenseMultilinearExtension<F>,
    g: &DenseMultilinearExtension<F>,
    transcript: &mut Transcript,
) -> (F, SumcheckProof<F>, Vec<F>, F, F) {
    assert_eq!(f.num_vars, g.num_vars, "f and g must share num_vars");
    crate::backend::ensure_parallel_pool();
    let num_vars = f.num_vars;

    let mut f_cur = f.evaluations.clone();
    let mut g_cur = g.evaluations.clone();
    let mut round_polys = Vec::with_capacity(num_vars);
    let mut point = Vec::with_capacity(num_vars);
    // claimed_sum = sum over the hypercube of f*g = s0 + s1 of round 0
    // (even pairs cover f(0,.)g(0,.), odd pairs f(1,.)g(1,.)); deriving it
    // here saves a full extra O(2^n) product pass, and the verifier's
    // round-0 consistency check (round_poly[0]+round_poly[1] == claimed)
    // pins it exactly as before.
    let mut claimed_sum = F::zero();

    for round in 0..num_vars {
        let half = f_cur.len() / 2;
        // For each pair (eval[2k], eval[2k+1]) the current free variable
        // is bit0 (little-endian): value at X=0 is eval[2k], at X=1 is
        // eval[2k+1]. f(X, k) = eval[2k] + X*(eval[2k+1]-eval[2k]).
        let (s0, s1, s2) = round_poly2(&f_cur, &g_cur, half);
        if round == 0 {
            claimed_sum = s0 + s1;
        }
        let round_poly: RoundPoly<F> = [s0, s1, s2];

        transcript.absorb_field_elements(&round_poly);
        let r: F = transcript.challenge_field_element();

        fold_in_place(&mut f_cur, r);
        fold_in_place(&mut g_cur, r);
        round_polys.push(round_poly);
        point.push(r);
    }

    let f_final = f_cur[0];
    let g_final = g_cur[0];

    (claimed_sum, SumcheckProof { round_polys }, point, f_final, g_final)
}

/// Prover for the TRIPLE product: sum_{x} f(x) * g(x) * h(x). Same
/// contract as `prove`, with three final evaluations to bind. This is
/// the engine behind Hadamard-product claims (eq * a * b), and hence
/// SwiGLU's gate (x) up.
pub fn prove3<F: PrimeField>(
    f: &DenseMultilinearExtension<F>,
    g: &DenseMultilinearExtension<F>,
    h: &DenseMultilinearExtension<F>,
    transcript: &mut Transcript,
) -> (F, Sumcheck3Proof<F>, Vec<F>, F, F, F) {
    assert_eq!(f.num_vars, g.num_vars, "f and g must share num_vars");
    assert_eq!(f.num_vars, h.num_vars, "f and h must share num_vars");
    crate::backend::ensure_parallel_pool();
    let num_vars = f.num_vars;

    let mut f_cur = f.evaluations.clone();
    let mut g_cur = g.evaluations.clone();
    let mut h_cur = h.evaluations.clone();
    let mut round_polys = Vec::with_capacity(num_vars);
    let mut point = Vec::with_capacity(num_vars);
    let mut claimed_sum = F::zero();

    for round in 0..num_vars {
        let half = f_cur.len() / 2;
        // Each factor is multilinear in the free variable X (bit0):
        // v(X) = v0 + X*(v1 - v0), so v(2) = 2*v1 - v0, v(3) = 3*v1 - 2*v0.
        let (s0, s1, s2, s3) = round_poly3(&f_cur, &g_cur, &h_cur, half);
        if round == 0 {
            claimed_sum = s0 + s1;
        }
        let round_poly: RoundPoly3<F> = [s0, s1, s2, s3];

        transcript.absorb_field_elements(&round_poly);
        let r: F = transcript.challenge_field_element();

        fold_in_place(&mut f_cur, r);
        fold_in_place(&mut g_cur, r);
        fold_in_place(&mut h_cur, r);
        round_polys.push(round_poly);
        point.push(r);
    }

    (
        claimed_sum,
        Sumcheck3Proof { round_polys },
        point,
        f_cur[0],
        g_cur[0],
        h_cur[0],
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_poly::Polynomial;
    use crate::transcript::Transcript;
    use ark_bn254::Fr;
    use ark_std::test_rng;

    fn honest_instance(num_vars: usize) -> (DenseMultilinearExtension<Fr>, DenseMultilinearExtension<Fr>) {
        let mut rng = test_rng();
        let f = DenseMultilinearExtension::<Fr>::rand(num_vars, &mut rng);
        let g = DenseMultilinearExtension::<Fr>::rand(num_vars, &mut rng);
        (f, g)
    }

    #[test]
    fn honest_proof_verifies_and_matches_direct_evaluation() {
        let num_vars = 4;
        let (f, g) = honest_instance(num_vars);

        let mut prover_transcript = Transcript::new(b"sumcheck-test");
        let (claimed_sum, proof, point, f_at_point, g_at_point) =
            prove(&f, &g, &mut prover_transcript);

        // Sanity: claimed sum matches a brute-force sum over the hypercube.
        let brute_force_sum: Fr = f
            .evaluations
            .iter()
            .zip(g.evaluations.iter())
            .map(|(a, b)| *a * b)
            .sum();
        assert_eq!(claimed_sum, brute_force_sum);

        let mut verifier_transcript = Transcript::new(b"sumcheck-test");
        let (v_point, expected) =
            verify(claimed_sum, num_vars, &proof, &mut verifier_transcript).expect("honest proof must verify");

        assert_eq!(v_point, point, "verifier must derive the same challenge point as the prover");

        // The verifier's final `expected` must equal f(point) * g(point) --
        // this is the piece the caller (e.g. a matmul/PCS layer) still has
        // to bind to real committed data.
        assert_eq!(expected, f_at_point * g_at_point);
        assert_eq!(f.evaluate(&point), f_at_point);
        assert_eq!(g.evaluate(&point), g_at_point);
    }

    #[test]
    fn wrong_claimed_sum_is_rejected() {
        let num_vars = 4;
        let (f, g) = honest_instance(num_vars);

        let mut prover_transcript = Transcript::new(b"sumcheck-test");
        let (claimed_sum, proof, _point, _f_at_point, _g_at_point) =
            prove(&f, &g, &mut prover_transcript);

        let lied_sum = claimed_sum + Fr::from(1u64);

        let mut verifier_transcript = Transcript::new(b"sumcheck-test");
        let result = verify(lied_sum, num_vars, &proof, &mut verifier_transcript);
        assert_eq!(result, Err(SumcheckError::RoundConsistencyFailed { round: 0 }));
    }

    #[test]
    fn tampered_round_polynomial_is_rejected() {
        let num_vars = 4;
        let (f, g) = honest_instance(num_vars);

        let mut prover_transcript = Transcript::new(b"sumcheck-test");
        let (claimed_sum, mut proof, _point, _f_at_point, _g_at_point) =
            prove(&f, &g, &mut prover_transcript);

        // Tamper with a middle round's polynomial after the fact.
        let tamper_round = num_vars / 2;
        proof.round_polys[tamper_round][0] += Fr::from(1u64);

        let mut verifier_transcript = Transcript::new(b"sumcheck-test");
        let result = verify(claimed_sum, num_vars, &proof, &mut verifier_transcript);
        assert!(result.is_err(), "tampered proof must be rejected somewhere");
    }

    #[test]
    fn honest_triple_product_proof_verifies_and_matches_direct_evaluation() {
        let num_vars = 4;
        let mut rng = test_rng();
        let f = DenseMultilinearExtension::<Fr>::rand(num_vars, &mut rng);
        let g = DenseMultilinearExtension::<Fr>::rand(num_vars, &mut rng);
        let h = DenseMultilinearExtension::<Fr>::rand(num_vars, &mut rng);

        let mut prover_transcript = Transcript::new(b"sumcheck3-test");
        let (claimed_sum, proof, point, f_at, g_at, h_at) = prove3(&f, &g, &h, &mut prover_transcript);

        let brute_force: Fr = f
            .evaluations
            .iter()
            .zip(g.evaluations.iter())
            .zip(h.evaluations.iter())
            .map(|((a, b), c)| *a * b * c)
            .sum();
        assert_eq!(claimed_sum, brute_force);

        let mut verifier_transcript = Transcript::new(b"sumcheck3-test");
        let (v_point, expected) =
            verify3(claimed_sum, num_vars, &proof, &mut verifier_transcript).expect("honest proof must verify");
        assert_eq!(v_point, point);
        assert_eq!(expected, f_at * g_at * h_at);
        assert_eq!(f.evaluate(&point), f_at);
        assert_eq!(g.evaluate(&point), g_at);
        assert_eq!(h.evaluate(&point), h_at);
    }

    #[test]
    fn triple_product_wrong_sum_and_tampered_round_are_rejected() {
        let num_vars = 3;
        let mut rng = test_rng();
        let f = DenseMultilinearExtension::<Fr>::rand(num_vars, &mut rng);
        let g = DenseMultilinearExtension::<Fr>::rand(num_vars, &mut rng);
        let h = DenseMultilinearExtension::<Fr>::rand(num_vars, &mut rng);

        let mut prover_transcript = Transcript::new(b"sumcheck3-test");
        let (claimed_sum, proof, _, _, _, _) = prove3(&f, &g, &h, &mut prover_transcript);

        let mut t1 = Transcript::new(b"sumcheck3-test");
        assert_eq!(
            verify3(claimed_sum + Fr::from(1u64), num_vars, &proof, &mut t1),
            Err(SumcheckError::RoundConsistencyFailed { round: 0 })
        );

        let mut tampered = proof.clone();
        tampered.round_polys[1][2] += Fr::from(1u64);
        let mut t2 = Transcript::new(b"sumcheck3-test");
        assert!(verify3(claimed_sum, num_vars, &tampered, &mut t2).is_err());
    }

    #[test]
    fn wrong_num_vars_is_rejected() {
        let num_vars = 4;
        let (f, g) = honest_instance(num_vars);

        let mut prover_transcript = Transcript::new(b"sumcheck-test");
        let (claimed_sum, proof, _point, _f_at_point, _g_at_point) =
            prove(&f, &g, &mut prover_transcript);

        let mut verifier_transcript = Transcript::new(b"sumcheck-test");
        let result = verify(claimed_sum, num_vars + 1, &proof, &mut verifier_transcript);
        assert_eq!(result, Err(SumcheckError::WrongNumVars));
    }

    #[test]
    fn transcripts_must_match_or_challenges_diverge_and_proof_fails() {
        // If the verifier uses a different transcript label (different
        // "statement"/context), the derived challenges diverge from the
        // prover's and the proof should fail -- this guards against a
        // prover reusing a proof for a different claim without binding it
        // via Fiat-Shamir.
        let num_vars = 3;
        let (f, g) = honest_instance(num_vars);

        let mut prover_transcript = Transcript::new(b"context-a");
        let (claimed_sum, proof, _point, _f_at_point, _g_at_point) =
            prove(&f, &g, &mut prover_transcript);

        let mut verifier_transcript = Transcript::new(b"context-b");
        let result = verify(claimed_sum, num_vars, &proof, &mut verifier_transcript);
        assert!(result.is_err());
    }
}
