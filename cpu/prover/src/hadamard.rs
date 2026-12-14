//! Hadamard (elementwise) product argument: proves C = A (x) B for three
//! committed same-shape matrices, without revealing them.
//!
//! Reduction: C = A (x) B iff for random tau,
//!   C(tau) = sum_{x in {0,1}^n} eq(tau, x) * A(x) * B(x)
//! (the right side is the MLE of the elementwise product evaluated at
//! tau). That sum is a triple-product sumcheck (degree-3 rounds); the
//! final claim binds to PCS openings of A and B at the sumcheck point
//! and of C at tau. eq(tau, r) the verifier computes itself in O(n).
//!
//! This is the missing piece SwiGLU needs (gate (x) up), and the engine
//! behind any future elementwise-mul interception in the torch bridge.

use crate::matmul::Matrix;
use crate::pcs::{self, EvalProof, MatrixCommitment, PcsError, PcsParams};
use crate::sumcheck::{self, Sumcheck3Proof, SumcheckError};
use crate::transcript::Transcript;
use ark_ec::CurveGroup;
use ark_ff::PrimeField;
use ark_poly::DenseMultilinearExtension;
use rayon::prelude::*;

// **The VERIFIER half of this module lives in `zkml_reduction::hadamard`**
// (TCB_SPLIT_MAP.md §5.2 step 2): `verify_chained`, `verify_chained_ext`, the
// two chained proof structs on the wire, `HadamardError`, and the two `eq`
// evaluations — the public factor the verifier must compute rather than read.
// Re-exported, so every call site is unchanged and no transcript byte moves.
//
// This module measures ZERO out-edges and still could not move until now:
// `HadamardError` wraps `pcs::PcsError` and `sumcheck::SumcheckError`, and TYPE
// CLOSURE is a separate obligation from the import graph. Both crossed in the
// same commit.
//
// What remains below is prover-only, plus the BN254-era committed `verify` —
// which stays because its `MatrixCommitment`/`PcsParams` arguments would put
// `ark-ec` on the auditor's dependency allowlist.
pub use zkml_reduction::hadamard::*;

/// Plain (unproven) elementwise product, for witness generation and tests.
pub fn hadamard<F: PrimeField>(a: &Matrix<F>, b: &Matrix<F>) -> Matrix<F> {
    assert_eq!(a.n_row_vars, b.n_row_vars, "shape mismatch");
    assert_eq!(a.n_col_vars, b.n_col_vars, "shape mismatch");
    let evals: Vec<F> = a.evals.par_iter().zip(b.evals.par_iter()).map(|(x, y)| *x * y).collect();
    Matrix::new(evals, a.n_row_vars, a.n_col_vars)
}

#[derive(Clone, Debug)]
pub struct HadamardProof<F: PrimeField> {
    pub sumcheck_proof: Sumcheck3Proof<F>,
    pub c_eval: F,
    pub c_eval_proof: EvalProof<F>,
    pub a_final_eval: F,
    pub b_final_eval: F,
    pub a_eval_proof: EvalProof<F>,
    pub b_eval_proof: EvalProof<F>,
}

/// Absorbs the three commitments (binding tau to everything the prover
/// could adaptively choose), draws tau, and proves C = A (x) B.
pub fn prove<F: PrimeField, G: CurveGroup<ScalarField = F>>(
    a: &Matrix<F>,
    b: &Matrix<F>,
    c: &Matrix<F>,
    a_commitment: &MatrixCommitment<G>,
    b_commitment: &MatrixCommitment<G>,
    c_commitment: &MatrixCommitment<G>,
    transcript: &mut Transcript,
) -> HadamardProof<F> {
    assert_eq!((a.n_row_vars, a.n_col_vars), (b.n_row_vars, b.n_col_vars), "shape mismatch");
    assert_eq!((a.n_row_vars, a.n_col_vars), (c.n_row_vars, c.n_col_vars), "shape mismatch");
    let num_vars = a.n_row_vars + a.n_col_vars;

    pcs::absorb_commitment(transcript, a_commitment);
    pcs::absorb_commitment(transcript, b_commitment);
    pcs::absorb_commitment(transcript, c_commitment);

    let tau: Vec<F> = (0..num_vars).map(|_| transcript.challenge_field_element()).collect();

    let eq_mle = DenseMultilinearExtension::from_evaluations_vec(num_vars, pcs::eq_evals(&tau));
    let (sumcheck_sum, sumcheck_proof, r, _eq_final, a_final_eval, b_final_eval) =
        sumcheck::prove3(&eq_mle, &a.mle(), &b.mle(), transcript);

    let (c_eval, c_eval_proof) = pcs::open(&c.evals, c.n_row_vars, c.n_col_vars, &tau);
    debug_assert_eq!(sumcheck_sum, c_eval, "C must actually equal A (x) B for an honest prover");

    let (a_check, a_eval_proof) = pcs::open(&a.evals, a.n_row_vars, a.n_col_vars, &r);
    debug_assert_eq!(a_check, a_final_eval);
    let (b_check, b_eval_proof) = pcs::open(&b.evals, b.n_row_vars, b.n_col_vars, &r);
    debug_assert_eq!(b_check, b_final_eval);

    HadamardProof { sumcheck_proof, c_eval, c_eval_proof, a_final_eval, b_final_eval, a_eval_proof, b_eval_proof }
}

/// All three matrices share one shape, hence one generator set.
pub fn verify<G: CurveGroup>(
    a_commitment: &MatrixCommitment<G>,
    b_commitment: &MatrixCommitment<G>,
    c_commitment: &MatrixCommitment<G>,
    params: &PcsParams<G>,
    transcript: &mut Transcript,
    proof: &HadamardProof<G::ScalarField>,
) -> Result<(), HadamardError> {
    let num_vars = c_commitment.n_row + c_commitment.n_col;

    pcs::absorb_commitment(transcript, a_commitment);
    pcs::absorb_commitment(transcript, b_commitment);
    pcs::absorb_commitment(transcript, c_commitment);

    let tau: Vec<G::ScalarField> = (0..num_vars).map(|_| transcript.challenge_field_element()).collect();

    let (r, expected_final) = sumcheck::verify3(proof.c_eval, num_vars, &proof.sumcheck_proof, transcript)
        .map_err(HadamardError::Sumcheck)?;

    // The eq factor is public: the verifier evaluates it directly instead
    // of trusting a prover-supplied value.
    if expected_final != eq_at(&tau, &r) * proof.a_final_eval * proof.b_final_eval {
        return Err(HadamardError::FinalEvalMismatch);
    }

    pcs::verify(params, c_commitment, &tau, proof.c_eval, &proof.c_eval_proof).map_err(HadamardError::CPcs)?;
    pcs::verify(params, a_commitment, &r, proof.a_final_eval, &proof.a_eval_proof).map_err(HadamardError::APcs)?;
    pcs::verify(params, b_commitment, &r, proof.b_final_eval, &proof.b_eval_proof).map_err(HadamardError::BPcs)?;

    Ok(())
}

// --- commit-nothing chaining (COMMIT_NOTHING_GKR_DESIGN.md phase 1) ---
//
// In the MLP spine C = silu(gate) (x) up, BOTH operands are virtual (silu
// chains to the lookup, up chains to its matmul) and so is C (it feeds the
// down-proj matmul). So the chained hadamard has NOTHING to open: it consumes
// C's claim at tau and returns the two input claims at the shared sumcheck
// point r. The verifier evaluates the public eq(tau,r) itself. This is the
// design's EASY case.

use crate::matmul::EvalClaim;

/// Consume C's claim `(tau, c_value)`; return `(A-claim, B-claim)` at the
/// shared sumcheck point. A, B, C are all virtual -- no commitments, no opens.
pub fn prove_chained<F: PrimeField>(
    a: &Matrix<F>,
    b: &Matrix<F>,
    c_claim: &EvalClaim<F>,
    transcript: &mut Transcript,
) -> (EvalClaim<F>, EvalClaim<F>, ChainedHadamardProof<F>) {
    assert_eq!((a.n_row_vars, a.n_col_vars), (b.n_row_vars, b.n_col_vars), "shape mismatch");
    let num_vars = a.n_row_vars + a.n_col_vars;
    assert_eq!(c_claim.point.len(), num_vars, "C claim arity mismatch");

    let eq_mle = DenseMultilinearExtension::from_evaluations_vec(num_vars, pcs::eq_evals(&c_claim.point));
    let (sumcheck_sum, sumcheck_proof, r, _eq_final, a_final_eval, b_final_eval) =
        sumcheck::prove3(&eq_mle, &a.mle(), &b.mle(), transcript);
    debug_assert_eq!(sumcheck_sum, c_claim.value, "sumcheck must discharge the consumed C claim");

    (
        EvalClaim { point: r.clone(), value: a_final_eval },
        EvalClaim { point: r, value: b_final_eval },
        ChainedHadamardProof { sumcheck_proof, a_final_eval, b_final_eval },
    )
}

// --- STARK bet, WS4: chained hadamard on EXTENSION challenges ---
//
// Same reduction (C(tau)=Σ_x eq(tau,x)·A(x)·B(x)) but the claim point tau is in
// GF(p²), so eq(tau,·) is extension and the degree-3 sum-check runs in the
// extension (`sumcheck_ext::prove3_ext`). A, B are the base witness, lifted.
// The verifier recomputes the public eq(tau,r) in GF(p²) itself.

use crate::goldilocks::{Goldilocks, Goldilocks2};
use crate::sumcheck_ext::{self, Sumcheck3ExtProof};

use crate::goldilocks::lift as lift2;

/// eq(r, ·) tensor over GF(p²), r[0] = LSB (mirrors `pcs::eq_evals`).
use crate::goldilocks::eq_weights as eq_evals_ext;

/// Extension-challenge `prove_chained` (base witness A/B, GF(p²) claim).
pub fn prove_chained_ext(
    a: &Matrix<Goldilocks>,
    b: &Matrix<Goldilocks>,
    c_claim: &EvalClaim<Goldilocks2>,
    transcript: &mut Transcript,
) -> (EvalClaim<Goldilocks2>, EvalClaim<Goldilocks2>, ChainedHadamardProofExt) {
    assert_eq!((a.n_row_vars, a.n_col_vars), (b.n_row_vars, b.n_col_vars), "shape mismatch");
    let num_vars = a.n_row_vars + a.n_col_vars;
    assert_eq!(c_claim.point.len(), num_vars, "C claim arity mismatch");
    // M0-A budget bucket: elementwise (Hadamard) products.
    let _bkt = crate::profile::scope_cpu("bkt.elementwise");
    crate::profile::hist("bkt.elementwise.elems", num_vars as u64, 1u128 << num_vars);

    let eq = eq_evals_ext(&c_claim.point);
    let a_ext: Vec<Goldilocks2> = a.mle().evaluations.iter().map(|&x| lift2(x)).collect();
    let b_ext: Vec<Goldilocks2> = b.mle().evaluations.iter().map(|&x| lift2(x)).collect();
    let (sum, sumcheck_proof, r, _eq_final, a_final_eval, b_final_eval) =
        crate::profile::timed("ext.hadamard", || sumcheck_ext::prove3_ext(&eq, &a_ext, &b_ext, transcript));
    debug_assert_eq!(sum, c_claim.value, "sumcheck must discharge the consumed C claim");

    (
        EvalClaim { point: r.clone(), value: a_final_eval },
        EvalClaim { point: r, value: b_final_eval },
        ChainedHadamardProofExt { sumcheck_proof, a_final_eval, b_final_eval },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pcs::setup;
    use ark_bn254::{Fr, G1Projective};
    use ark_ff::UniformRand;
    use ark_poly::Polynomial;
    use ark_std::test_rng;

    struct Instance {
        a: Matrix<Fr>,
        b: Matrix<Fr>,
        c: Matrix<Fr>,
        params: PcsParams<G1Projective>,
        a_commitment: MatrixCommitment<G1Projective>,
        b_commitment: MatrixCommitment<G1Projective>,
        c_commitment: MatrixCommitment<G1Projective>,
    }

    fn build_instance(n_row: usize, n_col: usize) -> Instance {
        let mut rng = test_rng();
        let len = 1usize << (n_row + n_col);
        let a = Matrix::new((0..len).map(|_| Fr::rand(&mut rng)).collect(), n_row, n_col);
        let b = Matrix::new((0..len).map(|_| Fr::rand(&mut rng)).collect(), n_row, n_col);
        let c = hadamard(&a, &b);
        let params = setup::<G1Projective, _>(n_col, &mut rng);
        let a_commitment = pcs::commit(&params, &a.evals, n_row, n_col);
        let b_commitment = pcs::commit(&params, &b.evals, n_row, n_col);
        let c_commitment = pcs::commit(&params, &c.evals, n_row, n_col);
        Instance { a, b, c, params, a_commitment, b_commitment, c_commitment }
    }

    fn prove_instance(inst: &Instance) -> HadamardProof<Fr> {
        let mut t = Transcript::new(b"hadamard-test");
        prove(&inst.a, &inst.b, &inst.c, &inst.a_commitment, &inst.b_commitment, &inst.c_commitment, &mut t)
    }

    #[test]
    fn honest_hadamard_proof_verifies() {
        let inst = build_instance(2, 3);
        let proof = prove_instance(&inst);
        let mut t = Transcript::new(b"hadamard-test");
        assert!(verify(&inst.a_commitment, &inst.b_commitment, &inst.c_commitment, &inst.params, &mut t, &proof)
            .is_ok());
    }

    #[test]
    fn wrong_product_is_rejected() {
        // A prover claiming a C that differs from A (x) B in ONE entry:
        // the claimed commitment is to the wrong C, while the proof data
        // necessarily comes from the real product (the prover can't open
        // the wrong commitment at the honest evaluations). Must not
        // verify. (Tampering inst.c itself would trip the prover's own
        // debug_assert witness sanity checks in debug builds -- the
        // adversarial object is the claimed COMMITMENT.)
        let mut inst = build_instance(2, 3);
        let mut wrong_c = inst.c.evals.clone();
        wrong_c[5] += Fr::from(1u64);
        inst.c_commitment = pcs::commit(&inst.params, &wrong_c, inst.c.n_row_vars, inst.c.n_col_vars);
        let proof = prove_instance(&inst);
        let mut t = Transcript::new(b"hadamard-test");
        let result = verify(&inst.a_commitment, &inst.b_commitment, &inst.c_commitment, &inst.params, &mut t, &proof);
        assert!(result.is_err(), "C != A(x)B must be rejected");
    }

    #[test]
    fn forged_final_evals_are_rejected() {
        let inst = build_instance(2, 2);
        let mut proof = prove_instance(&inst);
        proof.a_final_eval += Fr::from(1u64);
        let mut t = Transcript::new(b"hadamard-test");
        let result = verify(&inst.a_commitment, &inst.b_commitment, &inst.c_commitment, &inst.params, &mut t, &proof);
        assert!(result.is_err());
    }

    #[test]
    fn chained_hadamard_reduces_c_claim_to_two_input_claims() {
        // C = A (x) B with A, B, C all virtual. Consume a C claim, chain to
        // (A, B) claims at the shared point, and confirm they match committed
        // A and B (the anchors upstream would provide).
        let mut rng = test_rng();
        let (n_row, n_col) = (0usize, 3usize); // decode: single row
        let len = 1usize << (n_row + n_col);
        let a = Matrix::new((0..len).map(|_| Fr::rand(&mut rng)).collect::<Vec<Fr>>(), n_row, n_col);
        let b = Matrix::new((0..len).map(|_| Fr::rand(&mut rng)).collect::<Vec<Fr>>(), n_row, n_col);
        let c = hadamard(&a, &b);
        let num_vars = n_row + n_col;

        let params = setup::<G1Projective, _>(n_col, &mut rng);
        let a_commitment = pcs::commit(&params, &a.evals, n_row, n_col);
        let b_commitment = pcs::commit(&params, &b.evals, n_row, n_col);

        let c_point: Vec<Fr> = (0..num_vars).map(|_| Fr::rand(&mut rng)).collect();
        let claim_c = EvalClaim { point: c_point.clone(), value: c.mle().evaluate(&c_point) };

        let mut pt = Transcript::new(b"chained-hadamard");
        let (a_claim, b_claim, proof) = prove_chained(&a, &b, &claim_c, &mut pt);

        let mut vt = Transcript::new(b"chained-hadamard");
        let (a_v, b_v) = verify_chained(&claim_c, num_vars, &mut vt, &proof).expect("chained hadamard must verify");
        assert_eq!((a_v.point.clone(), a_v.value), (a_claim.point, a_claim.value));
        assert_eq!((b_v.point.clone(), b_v.value), (b_claim.point, b_claim.value));

        // Anchor: committed A and B open to the chained claims at r.
        let (ac, ap) = pcs::open(&a.evals, n_row, n_col, &a_v.point);
        assert_eq!(ac, a_v.value);
        pcs::verify(&params, &a_commitment, &a_v.point, a_v.value, &ap).expect("A anchor");
        let (bc, bp) = pcs::open(&b.evals, n_row, n_col, &b_v.point);
        assert_eq!(bc, b_v.value);
        pcs::verify(&params, &b_commitment, &b_v.point, b_v.value, &bp).expect("B anchor");
    }

    #[test]
    fn swapped_operand_commitments_are_rejected() {
        // Verifying against the wrong operand commitment must fail at the
        // PCS layer (the openings don't match the swapped commitment).
        let inst = build_instance(2, 2);
        let other = {
            let mut rng = test_rng();
            let len = 1usize << 4;
            // Continue the rng past build_instance's draws so this differs.
            let _: Vec<Fr> = (0..3 * len).map(|_| Fr::rand(&mut rng)).collect();
            let evals: Vec<Fr> = (0..len).map(|_| Fr::rand(&mut rng)).collect();
            pcs::commit(&inst.params, &evals, 2, 2)
        };
        let proof = prove_instance(&inst);
        let mut t = Transcript::new(b"hadamard-test");
        let result = verify(&other, &inst.b_commitment, &inst.c_commitment, &inst.params, &mut t, &proof);
        assert!(result.is_err());
    }
}
