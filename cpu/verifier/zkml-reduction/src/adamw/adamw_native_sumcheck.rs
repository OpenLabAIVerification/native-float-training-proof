//! Generic-degree native AdamW sumcheck reduction. NOT zero knowledge.
//! The caller must authenticate the returned terminal claim against its approved
//! polynomial. Round and terminal messages alone can disclose private values.
use crate::goldilocks::{Goldilocks, Goldilocks2, challenge_goldilocks2};
use crate::transcript::Transcript;
use ark_ff::{Field, One, Zero};

pub type Extension = Goldilocks2;
pub const MAX_DEGREE: usize = 9;
pub const MAX_VARIABLES: usize = 64;
pub const MAX_CONTEXT_BYTES: usize = 4096;
const DOMAIN: &[u8] = b"OP3-NATIVE-GENERIC-SUMCHECK-v1\0";

/// Verifier-owned bounds, not an unchecked declaration from a proof packet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Parameters {
    pub variables: usize,
    pub degree: usize,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Proof {
    pub rounds: Vec<Vec<Extension>>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TerminalClaim {
    pub point: Vec<Extension>,
    pub value: Extension,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Parameters,
    Context,
    RoundCount,
    RoundWidth,
    RoundConsistency,
    Interpolation,
}

impl Parameters {
    pub fn validate(self) -> Result<(), Error> {
        if self.variables > MAX_VARIABLES || self.degree > MAX_DEGREE {
            return Err(Error::Parameters);
        }
        Ok(())
    }
}

/// Fixed distinct interpolation grid, including exact hits without inversion.
pub fn interpolate(evaluations: &[Extension], point: Extension) -> Result<Extension, Error> {
    if evaluations.is_empty() || evaluations.len() > MAX_DEGREE + 1 {
        return Err(Error::RoundWidth);
    }
    let grid: Vec<Extension> = (0..evaluations.len())
        .map(|i| crate::goldilocks::lift(Goldilocks::from(i as u64)))
        .collect();
    if let Some(i) = grid.iter().position(|&x| x == point) {
        return Ok(evaluations[i]);
    }
    let mut result = Extension::zero();
    for (i, &value) in evaluations.iter().enumerate() {
        let mut numerator = Extension::one();
        let mut denominator = Extension::one();
        for (j, &x) in grid.iter().enumerate() {
            if i != j {
                numerator *= point - x;
                denominator *= grid[i] - x;
            }
        }
        result += value * numerator * denominator.inverse().ok_or(Error::Interpolation)?;
    }
    Ok(result)
}

pub fn bind_statement(
    t: &mut Transcript,
    p: Parameters,
    context: &[u8],
    sum: Extension,
) -> Result<(), Error> {
    p.validate()?;
    if context.len() > MAX_CONTEXT_BYTES {
        return Err(Error::Context);
    }
    t.absorb_bytes(DOMAIN);
    t.absorb_bytes(&(context.len() as u64).to_le_bytes());
    t.absorb_bytes(context);
    t.absorb_bytes(&(p.variables as u64).to_le_bytes());
    t.absorb_bytes(&(p.degree as u64).to_le_bytes());
    t.absorb_ext_slice(&[sum]);
    Ok(())
}

pub fn absorb_round(
    t: &mut Transcript,
    p: Parameters,
    round: usize,
    evaluations: &[Extension],
) -> Result<(), Error> {
    p.validate()?;
    if round >= p.variables {
        return Err(Error::RoundCount);
    }
    if evaluations.len() != p.degree + 1 {
        return Err(Error::RoundWidth);
    }
    t.absorb_bytes(&(round as u64).to_le_bytes());
    t.absorb_bytes(&(evaluations.len() as u64).to_le_bytes());
    t.absorb_ext_slice(evaluations);
    Ok(())
}

/// Reduction only: acceptance without authenticating its endpoint is unsound.
pub fn verify(
    sum: Extension,
    p: Parameters,
    context: &[u8],
    proof: &Proof,
    t: &mut Transcript,
) -> Result<TerminalClaim, Error> {
    p.validate()?;
    if proof.rounds.len() != p.variables {
        return Err(Error::RoundCount);
    }
    if proof.rounds.iter().any(|r| r.len() != p.degree + 1) {
        return Err(Error::RoundWidth);
    }
    bind_statement(t, p, context, sum)?;
    let mut expected = sum;
    let mut point = Vec::with_capacity(p.variables);
    for (i, r) in proof.rounds.iter().enumerate() {
        let at_one = if p.degree == 0 { r[0] } else { r[1] };
        if r[0] + at_one != expected {
            return Err(Error::RoundConsistency);
        }
        absorb_round(t, p, i, r)?;
        let challenge = challenge_goldilocks2(t);
        expected = interpolate(r, challenge)?;
        point.push(challenge);
    }
    Ok(TerminalClaim {
        point,
        value: expected,
    })
}

/// Evaluates all round polynomials at their transcript challenges, checks
/// every consistency equation, and returns the last evaluation.
pub type RoundEvaluator = fn(Extension, Parameters, &Proof, &[Extension]) -> Result<Extension, Error>;

/// The transcript stays on the host. Round challenges depend only on the
/// received messages, so entries can be checked together by a device.
pub fn verify_with_round_evaluator(
    sum: Extension,
    p: Parameters,
    context: &[u8],
    proof: &Proof,
    t: &mut Transcript,
    evaluate: Option<RoundEvaluator>,
) -> Result<TerminalClaim, Error> {
    let Some(evaluate) = evaluate else {
        return verify(sum, p, context, proof, t);
    };
    p.validate()?;
    if proof.rounds.len() != p.variables {
        return Err(Error::RoundCount);
    }
    bind_statement(t, p, context, sum)?;
    let mut point = Vec::with_capacity(p.variables);
    for (i, round) in proof.rounds.iter().enumerate() {
        absorb_round(t, p, i, round)?;
        point.push(challenge_goldilocks2(t));
    }
    let value = evaluate(sum, p, proof, &point)?;
    Ok(TerminalClaim { point, value })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn e(a: u64, b: u64) -> Extension {
        Extension::new(Goldilocks::from(a), Goldilocks::from(b))
    }
    fn horner(c: &[Extension], x: Extension) -> Extension {
        c.iter().rev().fold(Extension::zero(), |v, &a| v * x + a)
    }
    #[test]
    fn interpolation_all_degrees_and_grid_hits() {
        for d in 0..=MAX_DEGREE {
            let c: Vec<_> = (0..=d).map(|i| e(3 + i as u64, 7 * i as u64)).collect();
            let ys: Vec<_> = (0..=d).map(|i| horner(&c, e(i as u64, 0))).collect();
            for x in [e(0, 0), e(1, 0), e(d as u64, 0), e(37, 11)] {
                assert_eq!(interpolate(&ys, x).unwrap(), horner(&c, x));
            }
        }
        assert_eq!(interpolate(&[], e(2, 3)), Err(Error::RoundWidth));
        assert_eq!(
            interpolate(&vec![e(0, 0); 11], e(2, 3)),
            Err(Error::RoundWidth)
        );
    }
    #[test]
    fn verifier_owned_bounds_and_strict_round_shape() {
        let p = Parameters {
            variables: 1,
            degree: 2,
        };
        for (proof, error) in [
            (Proof { rounds: vec![] }, Error::RoundCount),
            (
                Proof {
                    rounds: vec![vec![e(0, 0); 2]],
                },
                Error::RoundWidth,
            ),
            (
                Proof {
                    rounds: vec![vec![e(0, 0); 4]],
                },
                Error::RoundWidth,
            ),
        ] {
            assert_eq!(
                verify(e(0, 0), p, b"shape", &proof, &mut Transcript::new(b"test")),
                Err(error)
            );
        }
        assert_eq!(
            Parameters {
                variables: MAX_VARIABLES + 1,
                degree: 1
            }
            .validate(),
            Err(Error::Parameters)
        );
        assert_eq!(
            Parameters {
                variables: 1,
                degree: MAX_DEGREE + 1
            }
            .validate(),
            Err(Error::Parameters)
        );
        assert_eq!(
            bind_statement(
                &mut Transcript::new(b"test"),
                p,
                &vec![0; MAX_CONTEXT_BYTES + 1],
                e(0, 0)
            ),
            Err(Error::Context)
        );
    }
    #[test]
    fn accelerated_rounds_share_transcript_and_reject_without_fallback() {
        fn evaluate(
            sum: Extension,
            p: Parameters,
            proof: &Proof,
            points: &[Extension],
        ) -> Result<Extension, Error> {
            let mut expected = sum;
            for (round, &point) in proof.rounds.iter().zip(points) {
                if round[0] + round[usize::from(p.degree > 0)] != expected {
                    return Err(Error::RoundConsistency);
                }
                expected = interpolate(round, point)?;
            }
            Ok(expected)
        }

        let context = b"rounds";
        let p = Parameters {
            variables: 2,
            degree: 2,
        };
        let mut t = Transcript::new(b"outer");
        let first = vec![e(1, 2), e(3, 4), e(5, 6)];
        let sum = first[0] + first[1];
        bind_statement(&mut t, p, context, sum).unwrap();
        absorb_round(&mut t, p, 0, &first).unwrap();
        let r = challenge_goldilocks2(&mut t);
        let expected = interpolate(&first, r).unwrap();
        let mut proof = Proof {
            rounds: vec![first, vec![e(0, 0), expected, e(6, 5)]],
        };
        let mut reference = Transcript::new(b"outer");
        let mut accelerated = Transcript::new(b"outer");
        assert_eq!(
            verify_with_round_evaluator(sum, p, context, &proof, &mut accelerated, Some(evaluate)),
            verify(sum, p, context, &proof, &mut reference)
        );
        assert_eq!(
            challenge_goldilocks2(&mut accelerated),
            challenge_goldilocks2(&mut reference)
        );

        let result = verify_with_round_evaluator(
            sum,
            p,
            context,
            &proof,
            &mut Transcript::new(b"outer"),
            Some(|_, _, _, _| Err(Error::Interpolation)),
        );
        assert_eq!(result, Err(Error::Interpolation));

        proof.rounds[1][0] = e(3, 1);
        assert_eq!(
            verify_with_round_evaluator(
                sum,
                p,
                context,
                &proof,
                &mut Transcript::new(b"outer"),
                Some(evaluate)
            ),
            Err(Error::RoundConsistency)
        );
    }
    #[test]
    fn statement_binds_claim_context_arity_and_degree() {
        let p = Parameters {
            variables: 3,
            degree: 4,
        };
        let challenge = |p, context: &[u8], sum| {
            let mut t = Transcript::new(b"outer");
            bind_statement(&mut t, p, context, sum).unwrap();
            challenge_goldilocks2(&mut t)
        };
        let original = challenge(p, b"run-a", e(2, 9));
        assert_ne!(original, challenge(p, b"run-b", e(2, 9)));
        assert_ne!(original, challenge(p, b"run-a", e(3, 9)));
        assert_ne!(
            original,
            challenge(Parameters { variables: 2, ..p }, b"run-a", e(2, 9))
        );
        assert_ne!(
            original,
            challenge(Parameters { degree: 3, ..p }, b"run-a", e(2, 9))
        );
    }
}
