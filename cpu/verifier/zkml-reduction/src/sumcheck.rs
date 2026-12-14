//! **The verifier half of the base-field sum-check** (TCB_SPLIT_MAP.md §5.2
//! step 2), split from `zkml_proto::sumcheck` item by item on the same rule as
//! [`crate::sumcheck_ext`]: the `verify_*` entry points, the proof structs on
//! the wire, and the `S` items both parties must evaluate IDENTICALLY.
//!
//! The two Lagrange interpolations are the load-bearing `S`. They are how the
//! verifier turns a round message into next round's expected sum, so a second
//! copy that disagreed in a single coefficient would silently accept a
//! different protocol. They are private here for the same reason they were
//! private there — only `verify`/`verify3` may evaluate a round polynomial.
//!
//! The prover half — `prove`, `prove3`, `fold_in_place`, `round_poly2`,
//! `round_poly3` and the rayon crossover — stayed in `zkml_proto::sumcheck`,
//! which re-exports this module so every call site is unchanged.
//!
//! Note what is NOT here: nothing binds a final claim to committed data. That
//! is the caller's obligation in this design and it always was; see the
//! `zkml_proto::sumcheck` module doc.

use crate::transcript::Transcript;
use ark_ff::PrimeField;

/// A single round's message: evaluations of the round polynomial s_i(X)
/// (degree <= 2) at X = 0, 1, 2. Three points uniquely determine it.
pub type RoundPoly<F> = [F; 3];

#[derive(Clone, Debug)]
pub struct SumcheckProof<F: PrimeField> {
    pub round_polys: Vec<RoundPoly<F>>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum SumcheckError {
    RoundConsistencyFailed { round: usize },
    WrongNumVars,
}

/// Lagrange-interpolate the unique degree <=2 polynomial through
/// (0, evals[0]), (1, evals[1]), (2, evals[2]) and evaluate it at `r`.
fn interpolate_at<F: PrimeField>(evals: &RoundPoly<F>, r: F) -> F {
    let two = F::from(2u64);
    let l0 = (r - F::one()) * (r - two) * two.inverse().unwrap();
    let l1 = -(r * (r - two));
    let l2 = r * (r - F::one()) * two.inverse().unwrap();
    evals[0] * l0 + evals[1] * l1 + evals[2] * l2
}

/// A degree-<=3 round polynomial: evaluations at X = 0, 1, 2, 3.
pub type RoundPoly3<F> = [F; 4];

#[derive(Clone, Debug)]
pub struct Sumcheck3Proof<F: PrimeField> {
    pub round_polys: Vec<RoundPoly3<F>>,
}

/// Lagrange-interpolate the unique degree <=3 polynomial through
/// (i, evals[i]) for i = 0..4 and evaluate it at `r`.
fn interpolate3_at<F: PrimeField>(evals: &RoundPoly3<F>, r: F) -> F {
    let (one, two, three) = (F::one(), F::from(2u64), F::from(3u64));
    let six_inv = F::from(6u64).inverse().unwrap();
    let two_inv = two.inverse().unwrap();
    let l0 = -(r - one) * (r - two) * (r - three) * six_inv;
    let l1 = r * (r - two) * (r - three) * two_inv;
    let l2 = -r * (r - one) * (r - three) * two_inv;
    let l3 = r * (r - one) * (r - two) * six_inv;
    evals[0] * l0 + evals[1] * l1 + evals[2] * l2 + evals[3] * l3
}

/// Verifier for the triple product. Returns the final point and the
/// expected f(point)*g(point)*h(point) the caller must bind.
pub fn verify3<F: PrimeField>(
    claimed_sum: F,
    num_vars: usize,
    proof: &Sumcheck3Proof<F>,
    transcript: &mut Transcript,
) -> Result<(Vec<F>, F), SumcheckError> {
    if proof.round_polys.len() != num_vars {
        return Err(SumcheckError::WrongNumVars);
    }

    let mut expected = claimed_sum;
    let mut point = Vec::with_capacity(num_vars);

    for (round, round_poly) in proof.round_polys.iter().enumerate() {
        if round_poly[0] + round_poly[1] != expected {
            return Err(SumcheckError::RoundConsistencyFailed { round });
        }
        transcript.absorb_field_elements(round_poly);
        let r: F = transcript.challenge_field_element();
        expected = interpolate3_at(round_poly, r);
        point.push(r);
    }

    Ok((point, expected))
}

/// Runs the verifier side. Returns the final random point and the
/// expected value of f(point)*g(point) implied by the transcript, which
/// the caller must independently check.
pub fn verify<F: PrimeField>(
    claimed_sum: F,
    num_vars: usize,
    proof: &SumcheckProof<F>,
    transcript: &mut Transcript,
) -> Result<(Vec<F>, F), SumcheckError> {
    if proof.round_polys.len() != num_vars {
        return Err(SumcheckError::WrongNumVars);
    }

    let mut expected = claimed_sum;
    let mut point = Vec::with_capacity(num_vars);

    for (round, round_poly) in proof.round_polys.iter().enumerate() {
        if round_poly[0] + round_poly[1] != expected {
            return Err(SumcheckError::RoundConsistencyFailed { round });
        }
        transcript.absorb_field_elements(round_poly);
        let r: F = transcript.challenge_field_element();
        expected = interpolate_at(round_poly, r);
        point.push(r);
    }

    Ok((point, expected))
}
