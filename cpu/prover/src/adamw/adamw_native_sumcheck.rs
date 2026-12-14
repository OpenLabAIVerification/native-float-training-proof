//! Bounded native generic-degree sumcheck correctness reference, NOT ZK.
//! Callback enumeration is exponential and is not a scaled AdamW prover.
use crate::goldilocks::{Goldilocks, Goldilocks2, challenge_goldilocks2};
use crate::transcript::Transcript;
use ark_ff::Zero;
pub use zkml_reduction::adamw_native_sumcheck::*;

#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
#[path = "adamw_native_sumcheck/cuda_verify.rs"]
mod cuda_verify;
#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
pub(crate) use cuda_verify::verify_rounds_cuda;

pub const MAX_CALLBACK_VARIABLES: usize = 16;
pub const MAX_CALLBACK_EVALUATIONS: usize = 1 << 20;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProverError {
    Reduction(Error),
    WorkLimit,
    ClaimMismatch,
    DegreeMismatch,
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    Device,
}
impl From<Error> for ProverError {
    fn from(e: Error) -> Self {
        Self::Reduction(e)
    }
}

fn work_bound(p: Parameters) -> Result<usize, ProverError> {
    p.validate()?;
    if p.variables > MAX_CALLBACK_VARIABLES {
        return Err(ProverError::WorkLimit);
    }
    let cube = 1usize
        .checked_shl(p.variables as u32)
        .ok_or(ProverError::WorkLimit)?;
    let calls = cube
        .checked_mul(p.degree + 2)
        .and_then(|v| v.checked_add(1))
        .ok_or(ProverError::WorkLimit)?;
    if calls > MAX_CALLBACK_EVALUATIONS {
        return Err(ProverError::WorkLimit);
    }
    Ok(cube)
}

pub fn cube_sum<F>(p: Parameters, mut evaluate: F) -> Result<Goldilocks2, ProverError>
where
    F: FnMut(&[Goldilocks2]) -> Goldilocks2,
{
    let cube = work_bound(p)?;
    let mut point = vec![Goldilocks2::zero(); p.variables];
    let mut sum = Goldilocks2::zero();
    for index in 0..cube {
        for (i, x) in point.iter_mut().enumerate() {
            *x = crate::goldilocks::lift(Goldilocks::from(((index >> i) & 1) as u64));
        }
        sum += evaluate(&point);
    }
    Ok(sum)
}

/// The pure callback and its degree must be approved independently by the verifier.
/// The final host check does not authenticate callback semantics to the verifier.
pub fn prove_claimed_callback<F>(
    sum: Goldilocks2,
    p: Parameters,
    context: &[u8],
    t: &mut Transcript,
    mut evaluate: F,
) -> Result<(Proof, TerminalClaim), ProverError>
where
    F: FnMut(&[Goldilocks2]) -> Goldilocks2,
{
    work_bound(p)?;
    bind_statement(t, p, context, sum)?;
    let mut assignment = vec![Goldilocks2::zero(); p.variables];
    let mut point = Vec::with_capacity(p.variables);
    let mut rounds = Vec::with_capacity(p.variables);
    let mut expected = sum;
    for round in 0..p.variables {
        let remaining = p.variables - round - 1;
        let mut evaluations = vec![Goldilocks2::zero(); p.degree + 1];
        for (sample, value) in evaluations.iter_mut().enumerate() {
            assignment[round] = crate::goldilocks::lift(Goldilocks::from(sample as u64));
            for tail in 0..(1usize << remaining) {
                for j in 0..remaining {
                    assignment[round + 1 + j] =
                        crate::goldilocks::lift(Goldilocks::from(((tail >> j) & 1) as u64));
                }
                *value += evaluate(&assignment);
            }
        }
        let at_one = if p.degree == 0 {
            evaluations[0]
        } else {
            evaluations[1]
        };
        if evaluations[0] + at_one != expected {
            return Err(ProverError::ClaimMismatch);
        }
        absorb_round(t, p, round, &evaluations)?;
        let challenge = challenge_goldilocks2(t);
        expected = interpolate(&evaluations, challenge)?;
        assignment[round] = challenge;
        point.push(challenge);
        rounds.push(evaluations);
    }
    if expected != evaluate(&point) {
        return Err(ProverError::DegreeMismatch);
    }
    Ok((
        Proof { rounds },
        TerminalClaim {
            point,
            value: expected,
        },
    ))
}

pub fn prove_callback<F>(
    p: Parameters,
    context: &[u8],
    t: &mut Transcript,
    mut evaluate: F,
) -> Result<(Goldilocks2, Proof, TerminalClaim), ProverError>
where
    F: FnMut(&[Goldilocks2]) -> Goldilocks2,
{
    let sum = cube_sum(p, &mut evaluate)?;
    let (proof, terminal) = prove_claimed_callback(sum, p, context, t, evaluate)?;
    Ok((sum, proof, terminal))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ff::{Field, One};
    fn e(a: u64, b: u64) -> Goldilocks2 {
        Goldilocks2::new(Goldilocks::from(a), Goldilocks::from(b))
    }
    fn polynomial(x: &[Goldilocks2]) -> Goldilocks2 {
        e(7, 3)
            + e(2, 5) * x[0].pow([9]) * x[1].pow([4])
            + x[0] * x[2].pow([7])
            + e(11, 0) * x[1] * x[2]
    }
    fn fixture() -> (Parameters, Goldilocks2, Proof, TerminalClaim) {
        let p = Parameters {
            variables: 3,
            degree: 9,
        };
        let (sum, proof, terminal) = prove_callback(
            p,
            b"approved-shape/run-7",
            &mut Transcript::new(b"outer"),
            polynomial,
        )
        .unwrap();
        (p, sum, proof, terminal)
    }
    fn accepts(p: Parameters, sum: Goldilocks2, context: &[u8], proof: &Proof) -> bool {
        verify(sum, p, context, proof, &mut Transcript::new(b"outer"))
            .map(|t| t.value == polynomial(&t.point))
            .unwrap_or(false)
    }
    #[test]
    fn degree_nine_matches_independent_cube_and_terminal() {
        let (p, sum, proof, terminal) = fixture();
        // On Boolean inputs every positive power equals the input bit.
        let expected = e(7, 3) * e(8, 0) + e(2, 5) * e(2, 0) + e(2, 0) + e(11, 0) * e(2, 0);
        assert_eq!(sum, expected);
        let checked = verify(
            sum,
            p,
            b"approved-shape/run-7",
            &proof,
            &mut Transcript::new(b"outer"),
        )
        .unwrap();
        assert_eq!(checked, terminal);
        assert_eq!(checked.value, polynomial(&checked.point));
        assert!(checked.point.iter().any(|x| !x.c1.is_zero()));
    }
    #[test]
    fn altered_round_claim_context_degree_and_count_reject() {
        let (p, sum, proof, _) = fixture();
        assert!(accepts(p, sum, b"approved-shape/run-7", &proof));
        for (round, sample) in [(0, 0), (0, 9), (1, 4), (2, 1)] {
            let mut changed = proof.clone();
            changed.rounds[round][sample] += Goldilocks2::one();
            assert!(!accepts(p, sum, b"approved-shape/run-7", &changed));
        }
        assert!(!accepts(
            p,
            sum + Goldilocks2::one(),
            b"approved-shape/run-7",
            &proof
        ));
        assert!(!accepts(p, sum, b"different-approved-shape", &proof));
        assert!(!accepts(
            Parameters { degree: 8, ..p },
            sum,
            b"approved-shape/run-7",
            &proof
        ));
        let mut missing = proof.clone();
        missing.rounds.pop();
        assert!(!accepts(p, sum, b"approved-shape/run-7", &missing));
        let mut extra = proof.clone();
        extra.rounds.push(proof.rounds[0].clone());
        assert!(!accepts(p, sum, b"approved-shape/run-7", &extra));
    }
    #[test]
    fn constants_zero_arity_and_bad_degree() {
        for variables in [0, 1, 3] {
            let p = Parameters {
                variables,
                degree: 0,
            };
            let (sum, proof, terminal) =
                prove_callback(p, b"constant", &mut Transcript::new(b"outer"), |_| e(5, 9))
                    .unwrap();
            assert_eq!(sum, e(5, 9) * e(1 << variables, 0));
            assert_eq!(
                verify(sum, p, b"constant", &proof, &mut Transcript::new(b"outer")).unwrap(),
                terminal
            );
        }
        let p = Parameters {
            variables: 1,
            degree: 1,
        };
        assert_eq!(
            prove_claimed_callback(e(1, 0), p, b"degree", &mut Transcript::new(b"outer"), |x| x
                [0]
                * x[0]),
            Err(ProverError::DegreeMismatch)
        );
        assert_eq!(
            prove_claimed_callback(e(2, 0), p, b"claim", &mut Transcript::new(b"outer"), |x| x
                [0]),
            Err(ProverError::ClaimMismatch)
        );
    }
    #[test]
    fn terminal_authentication_is_mandatory() {
        let p = Parameters {
            variables: 2,
            degree: 2,
        };
        let forged = Proof {
            rounds: vec![vec![Goldilocks2::zero(); 3]; 2],
        };
        let terminal = verify(
            Goldilocks2::zero(),
            p,
            b"approved-one",
            &forged,
            &mut Transcript::new(b"outer"),
        )
        .unwrap();
        // Consistent messages do not establish the approved polynomial f=1.
        assert_ne!(terminal.value, Goldilocks2::one());
    }
    #[test]
    fn callback_work_is_bounded_before_calling() {
        let p = Parameters {
            variables: MAX_CALLBACK_VARIABLES + 1,
            degree: 9,
        };
        let mut called = false;
        assert_eq!(
            cube_sum(p, |_| {
                called = true;
                e(0, 0)
            }),
            Err(ProverError::WorkLimit)
        );
        assert!(!called);
    }
}
