//! Transposition argument: proves a committed `ct` is the transpose of
//! a committed `c`. Needed because K is produced row-major (seq x dim)
//! by its projection matmul, but attention consumes Kt (dim x seq).
//!
//! With multilinear commitments this is one dual opening: viewing C's
//! MLE over (col vars x, row vars y) and Ct's over (col vars y', row
//! vars x'), `Ct = C^T` holds iff C(x,y) = Ct(y,x) as polynomials --
//! two multilinear polynomials in the same variables. Both sides are
//! opened at one transcript-drawn point (a,b) and compared; by
//! Schwartz-Zippel a forged transpose escapes with probability
//! <= (num_vars)/|F|.

use crate::pcs::{self, EvalProof, MatrixCommitment, PcsError, PcsParams};
use crate::transcript::Transcript;
use ark_ec::CurveGroup;
use ark_ff::PrimeField;

#[derive(Clone, Debug)]
pub struct TransposeProof<F: PrimeField> {
    pub value: F,
    pub c_open: EvalProof<F>,
    pub ct_open: EvalProof<F>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum TransposeError {
    ShapeMismatch,
    CPcs(PcsError),
    CtPcs(PcsError),
}

/// `c`: n_row_vars x n_col_vars (evals row-major); `ct` must be its
/// transpose (n_col_vars x n_row_vars). Both commitments are absorbed
/// before the challenge point is drawn.
pub fn prove<F: PrimeField, G: CurveGroup<ScalarField = F>>(
    c_evals: &[F],
    ct_evals: &[F],
    n_row_vars: usize,
    n_col_vars: usize,
    c_commitment: &MatrixCommitment<G>,
    ct_commitment: &MatrixCommitment<G>,
    transcript: &mut Transcript,
) -> TransposeProof<F> {
    pcs::absorb_commitment(transcript, c_commitment);
    pcs::absorb_commitment(transcript, ct_commitment);

    let a: Vec<F> = (0..n_col_vars).map(|_| transcript.challenge_field_element()).collect();
    let b: Vec<F> = (0..n_row_vars).map(|_| transcript.challenge_field_element()).collect();

    // C opened at point [a (cols) ++ b (rows)].
    let c_point: Vec<F> = a.iter().chain(b.iter()).cloned().collect();
    let (v1, c_open) = pcs::open(c_evals, n_row_vars, n_col_vars, &c_point);

    // Ct opened at the swapped point [b (its cols) ++ a (its rows)].
    let ct_point: Vec<F> = b.iter().chain(a.iter()).cloned().collect();
    let (v2, ct_open) = pcs::open(ct_evals, n_col_vars, n_row_vars, &ct_point);
    debug_assert_eq!(v1, v2, "honest transpose must agree at the dual point");

    TransposeProof { value: v1, c_open, ct_open }
}

pub fn verify<G: CurveGroup>(
    c_commitment: &MatrixCommitment<G>,
    c_params: &PcsParams<G>,
    ct_commitment: &MatrixCommitment<G>,
    ct_params: &PcsParams<G>,
    transcript: &mut Transcript,
    proof: &TransposeProof<G::ScalarField>,
) -> Result<(), TransposeError> {
    let (n_row_vars, n_col_vars) = (c_commitment.n_row, c_commitment.n_col);
    if ct_commitment.n_row != n_col_vars || ct_commitment.n_col != n_row_vars {
        return Err(TransposeError::ShapeMismatch);
    }

    pcs::absorb_commitment(transcript, c_commitment);
    pcs::absorb_commitment(transcript, ct_commitment);

    let a: Vec<G::ScalarField> = (0..n_col_vars).map(|_| transcript.challenge_field_element()).collect();
    let b: Vec<G::ScalarField> = (0..n_row_vars).map(|_| transcript.challenge_field_element()).collect();

    let c_point: Vec<G::ScalarField> = a.iter().chain(b.iter()).cloned().collect();
    pcs::verify(c_params, c_commitment, &c_point, proof.value, &proof.c_open).map_err(TransposeError::CPcs)?;

    let ct_point: Vec<G::ScalarField> = b.iter().chain(a.iter()).cloned().collect();
    pcs::verify(ct_params, ct_commitment, &ct_point, proof.value, &proof.ct_open).map_err(TransposeError::CtPcs)?;

    Ok(())
}

/// Witness-side helper: materialize the transpose's evaluation vector.
pub fn transpose_evals<F: Copy>(evals: &[F], n_row_vars: usize, n_col_vars: usize) -> Vec<F> {
    let rows = 1usize << n_row_vars;
    let cols = 1usize << n_col_vars;
    let mut out = Vec::with_capacity(evals.len());
    for c in 0..cols {
        for r in 0..rows {
            out.push(evals[c + r * cols]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pcs::setup;
    use ark_bn254::{Fr, G1Projective};
    use ark_ff::UniformRand;
    use ark_std::test_rng;

    struct Setup {
        c_evals: Vec<Fr>,
        ct_evals: Vec<Fr>,
        c_commitment: MatrixCommitment<G1Projective>,
        ct_commitment: MatrixCommitment<G1Projective>,
        c_params: PcsParams<G1Projective>,
        ct_params: PcsParams<G1Projective>,
    }

    // 2^2 x 2^3 matrix (asymmetric on purpose).
    const R: usize = 2;
    const W: usize = 3;

    fn build() -> Setup {
        let mut rng = test_rng();
        let c_evals: Vec<Fr> = (0..(1usize << (R + W))).map(|_| Fr::rand(&mut rng)).collect();
        let ct_evals = transpose_evals(&c_evals, R, W);
        let c_params = setup::<G1Projective, _>(W, &mut rng);
        let ct_params = setup::<G1Projective, _>(R, &mut rng);
        let c_commitment = pcs::commit(&c_params, &c_evals, R, W);
        let ct_commitment = pcs::commit(&ct_params, &ct_evals, W, R);
        Setup { c_evals, ct_evals, c_commitment, ct_commitment, c_params, ct_params }
    }

    #[test]
    fn transpose_evals_is_an_actual_transpose() {
        let s = build();
        for r in 0..(1 << R) {
            for c in 0..(1 << W) {
                assert_eq!(s.c_evals[c + r * (1 << W)], s.ct_evals[r + c * (1 << R)]);
            }
        }
    }

    #[test]
    fn honest_transpose_verifies() {
        let s = build();
        let mut prover_transcript = Transcript::new(b"transpose-test");
        let proof = prove(
            &s.c_evals,
            &s.ct_evals,
            R,
            W,
            &s.c_commitment,
            &s.ct_commitment,
            &mut prover_transcript,
        );

        let mut verifier_transcript = Transcript::new(b"transpose-test");
        let result = verify(
            &s.c_commitment,
            &s.c_params,
            &s.ct_commitment,
            &s.ct_params,
            &mut verifier_transcript,
            &proof,
        );
        assert!(result.is_ok(), "{result:?}");
    }

    #[test]
    fn forged_transpose_is_rejected() {
        let s = build();
        // Commit to a NON-transpose (one entry perturbed) and assemble
        // the proof the way a cheater would (bypassing prove()'s honest-
        // prover assertion): open both matrices honestly and claim C's
        // value for both.
        let mut forged = s.ct_evals.clone();
        forged[5] += Fr::from(1u64);
        let forged_commitment = pcs::commit(&s.ct_params, &forged, W, R);

        let mut cheat_transcript = Transcript::new(b"transpose-test");
        pcs::absorb_commitment(&mut cheat_transcript, &s.c_commitment);
        pcs::absorb_commitment(&mut cheat_transcript, &forged_commitment);
        let a: Vec<Fr> = (0..W).map(|_| cheat_transcript.challenge_field_element()).collect();
        let b: Vec<Fr> = (0..R).map(|_| cheat_transcript.challenge_field_element()).collect();
        let c_point: Vec<Fr> = a.iter().chain(b.iter()).cloned().collect();
        let (v1, c_open) = pcs::open(&s.c_evals, R, W, &c_point);
        let ct_point: Vec<Fr> = b.iter().chain(a.iter()).cloned().collect();
        let (_v2, ct_open) = pcs::open(&forged, W, R, &ct_point);
        let proof = TransposeProof { value: v1, c_open, ct_open };

        let mut verifier_transcript = Transcript::new(b"transpose-test");
        let result = verify(
            &s.c_commitment,
            &s.c_params,
            &forged_commitment,
            &s.ct_params,
            &mut verifier_transcript,
            &proof,
        );
        assert!(result.is_err(), "forged transpose must be rejected");
    }

    #[test]
    fn shape_mismatch_is_rejected() {
        let s = build();
        let mut prover_transcript = Transcript::new(b"transpose-test");
        let proof = prove(
            &s.c_evals,
            &s.ct_evals,
            R,
            W,
            &s.c_commitment,
            &s.ct_commitment,
            &mut prover_transcript,
        );

        // Present Ct with a lied-about shape.
        let mut bad_shape = s.ct_commitment.clone();
        bad_shape.n_row = R;
        bad_shape.n_col = W;
        let mut verifier_transcript = Transcript::new(b"transpose-test");
        let result =
            verify(&s.c_commitment, &s.c_params, &bad_shape, &s.ct_params, &mut verifier_transcript, &proof);
        assert_eq!(result, Err(TransposeError::ShapeMismatch));
    }
}
