//! Folded-table sumcheck for native masked relations. Algebra/prover helper;
//! commitments, fresh mask entropy and terminal authentication are separate.
use crate::adamw_native_sumcheck::{
    Parameters, Proof, ProverError, TerminalClaim, absorb_round, bind_statement, interpolate,
};
use crate::goldilocks::{Goldilocks2 as E, challenge_goldilocks2};
use crate::transcript::Transcript;
use ark_ff::{One, Zero};
use rayon::prelude::*;
pub const MAX_FOLDED_VARIABLES: usize = 23;
pub const MAX_FOLDED_TABLES: usize = 16;
#[path = "adamw_native_private_sumcheck/inverse.rs"]
pub mod inverse;
#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
#[path = "adamw_native_private_sumcheck/cuda.rs"]
pub(crate) mod cuda;
#[path = "adamw_native_private_sumcheck/logup.rs"]
mod logup;
#[cfg(test)]
pub(crate) use logup::{LOGUP_PARALLEL_MIN_HALF, logup_trial_counts, reset_logup_trial_counts};
pub(crate) use logup::{LogupEvaluator, prove_logup_folded};
#[cfg(test)]
#[path = "adamw_native_private_sumcheck/logup_trial_tests.rs"]
mod logup_trial_tests;
fn bad_shape() -> ProverError {
    ProverError::Reduction(zkml_reduction::adamw_native_sumcheck::Error::Parameters)
}
fn pow_two(n: usize) -> E {
    E::from(1u64 << n)
}
fn horner(c: &[E], x: E) -> E {
    c.iter().rev().fold(E::zero(), |v, c| v * x + c)
}
fn fold_tables(tables: &mut [Vec<E>], half: usize, challenge: E) {
    let fold = |table: &mut Vec<E>| {
        for i in 0..half {
            let lo = table[2 * i];
            table[i] = lo + challenge * (table[2 * i + 1] - lo);
        }
        table.truncate(half);
    };
    if half >= 256 && tables.len() > 1 {
        tables.par_iter_mut().for_each(fold);
    } else {
        tables.iter_mut().for_each(fold);
    }
}

/// The first-variable operand masks are constant across all cells in a trial.
/// Cache their offsets without changing the generic FnMut sumcheck interface.
pub(crate) struct OperandMaskCache<const N: usize> {
    coefficients: [[E; 3]; N],
    point: Option<E>,
    offsets: [E; N],
}
impl<const N: usize> OperandMaskCache<N> {
    pub(crate) fn new(coefficients: &[E]) -> Option<Self> {
        if coefficients.len() != 3 * N {
            return None;
        }
        Some(Self {
            coefficients: std::array::from_fn(|i| {
                [
                    coefficients[3 * i],
                    coefficients[3 * i + 1],
                    coefficients[3 * i + 2],
                ]
            }),
            point: None,
            offsets: [E::zero(); N],
        })
    }
    pub(crate) fn at(&mut self, x: E) -> [E; N] {
        if x.is_zero() || x.is_one() {
            return [E::zero(); N];
        }
        if self.point != Some(x) {
            let z = x * (x - E::one());
            self.offsets = std::array::from_fn(|i| {
                let c = &self.coefficients[i];
                z * (c[0] + x * (c[1] + x * c[2]))
            });
            self.point = Some(x);
        }
        self.offsets
    }
}
#[derive(Clone, Debug)]
pub struct AdditiveMask {
    pub constant: E,
    pub coefficients: Vec<Vec<E>>,
}
impl AdditiveMask {
    pub fn zero(variables: usize) -> Result<Self, ProverError> {
        if variables > MAX_FOLDED_VARIABLES {
            return Err(bad_shape());
        }
        Ok(Self {
            constant: E::zero(),
            coefficients: vec![Vec::new(); variables],
        })
    }
    fn validate(&self, variables: usize, degree: usize) -> Result<(), ProverError> {
        if variables > MAX_FOLDED_VARIABLES
            || degree > 9
            || self.coefficients.len() != variables
            || self.coefficients.iter().any(|c| c.len() > degree + 1)
        {
            return Err(bad_shape());
        }
        Ok(())
    }
    pub fn evaluate(&self, point: &[E]) -> Result<E, ProverError> {
        self.validate(point.len(), 9)?;
        Ok(self.constant
            + self
                .coefficients
                .iter()
                .zip(point)
                .map(|(c, x)| horner(c, *x))
                .sum::<E>())
    }
    pub fn boolean_cube_sum(&self) -> Result<E, ProverError> {
        let n = self.coefficients.len();
        self.validate(n, 9)?;
        if n == 0 {
            return Ok(self.constant);
        }
        let each = self
            .coefficients
            .iter()
            .map(|c| horner(c, E::zero()) + horner(c, E::one()))
            .sum::<E>();
        Ok(self.constant * pow_two(n) + each * pow_two(n - 1))
    }
    pub fn partial_sum(&self, prefix: &[E], trial: E, remaining: usize) -> Result<E, ProverError> {
        let n = self.coefficients.len();
        self.validate(n, 9)?;
        let used = prefix.len().checked_add(1).ok_or_else(bad_shape)?;
        if used.checked_add(remaining) != Some(n) {
            return Err(bad_shape());
        }
        let fixed = self.constant
            + self.coefficients[..prefix.len()]
                .iter()
                .zip(prefix)
                .map(|(c, x)| horner(c, *x))
                .sum::<E>()
            + horner(&self.coefficients[prefix.len()], trial);
        if remaining == 0 {
            return Ok(fixed);
        }
        let tail = self.coefficients[used..]
            .iter()
            .map(|c| horner(c, E::zero()) + horner(c, E::one()))
            .sum::<E>();
        Ok(fixed * pow_two(remaining) + tail * pow_two(remaining - 1))
    }
    fn round_polynomial(&self, prefix: &[E], remaining: usize) -> Result<Vec<E>, ProverError> {
        let n = self.coefficients.len();
        self.validate(n, 9)?;
        let used = prefix.len().checked_add(1).ok_or_else(bad_shape)?;
        if used.checked_add(remaining) != Some(n) {
            return Err(bad_shape());
        }
        let weight = pow_two(remaining);
        let fixed = self.constant
            + self.coefficients[..prefix.len()]
                .iter()
                .zip(prefix)
                .map(|(c, x)| horner(c, *x))
                .sum::<E>();
        let mut coefficients: Vec<_> = self.coefficients[prefix.len()]
            .iter()
            .map(|c| *c * weight)
            .collect();
        if coefficients.is_empty() {
            coefficients.push(E::zero());
        }
        coefficients[0] += fixed * weight;
        if remaining != 0 {
            let tail = self.coefficients[used..]
                .iter()
                .map(|c| horner(c, E::zero()) + horner(c, E::one()))
                .sum::<E>();
            coefficients[0] += tail * pow_two(remaining - 1);
        }
        Ok(coefficients)
    }
}
fn initial_sum<F>(
    tables: &[Vec<E>],
    n: usize,
    mask: &AdditiveMask,
    evaluate: &mut F,
) -> Result<E, ProverError>
where
    F: FnMut(&[E], E, E) -> E,
{
    let mut values = vec![E::zero(); tables.len()];
    let mut sum = mask.boolean_cube_sum()?;
    for cell in 0..tables[0].len() {
        for (v, table) in values.iter_mut().zip(tables) {
            *v = table[cell];
        }
        let first = E::from((cell & 1) as u64);
        let last = if n == 0 {
            E::zero()
        } else {
            E::from(((cell >> (n - 1)) & 1) as u64)
        };
        sum += evaluate(&values, first, last);
    }
    Ok(sum)
}
/// O(degree*N) folding; unlike the callback reference, this never enumerates an
/// MLE separately for every Boolean cell. Tables are consumed, not cloned.
pub fn prove_folded<F>(
    claim: E,
    p: Parameters,
    context: &[u8],
    t: &mut Transcript,
    mut tables: Vec<Vec<E>>,
    mask: &AdditiveMask,
    mut evaluate: F,
) -> Result<(Proof, TerminalClaim), ProverError>
where
    F: FnMut(&[E], E, E) -> E,
{
    p.validate()?;
    if p.variables > MAX_FOLDED_VARIABLES || tables.is_empty() || tables.len() > MAX_FOLDED_TABLES {
        return Err(bad_shape());
    }
    if context.len() > 4096 {
        return Err(ProverError::Reduction(
            zkml_reduction::adamw_native_sumcheck::Error::Context,
        ));
    }
    let length = 1usize << p.variables;
    if tables.iter().any(|v| v.len() != length) {
        return Err(bad_shape());
    }
    mask.validate(p.variables, p.degree)?;
    if initial_sum(&tables, p.variables, mask, &mut evaluate)? != claim {
        return Err(ProverError::ClaimMismatch);
    }
    bind_statement(t, p, context, claim)?;
    let mut point = Vec::with_capacity(p.variables);
    let mut rounds = Vec::with_capacity(p.variables);
    let mut expected = claim;
    let mut values = vec![E::zero(); tables.len()];
    for round in 0..p.variables {
        let remaining = p.variables - round - 1;
        let half = tables[0].len() / 2;
        let mut evaluations = vec![E::zero(); p.degree + 1];
        let mask_round = mask.round_polynomial(&point, remaining)?;
        for (sample, total) in evaluations.iter_mut().enumerate() {
            let trial = E::from(sample as u64);
            *total = horner(&mask_round, trial);
            let first = point.first().copied().unwrap_or(trial);
            for tail in 0..half {
                for (value, table) in values.iter_mut().zip(&tables) {
                    let lo = table[2 * tail];
                    *value = lo + trial * (table[2 * tail + 1] - lo);
                }
                let last = if remaining == 0 {
                    trial
                } else {
                    E::from(((tail >> (remaining - 1)) & 1) as u64)
                };
                *total += evaluate(&values, first, last);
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
        fold_tables(&mut tables, half, challenge);
        point.push(challenge);
        rounds.push(evaluations);
    }
    for (value, table) in values.iter_mut().zip(&tables) {
        *value = table[0];
    }
    let first = point.first().copied().unwrap_or_else(E::zero);
    let last = point.last().copied().unwrap_or_else(E::zero);
    if expected != evaluate(&values, first, last) + mask.evaluate(&point)? {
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
#[cfg(test)]
mod tests {
    use super::*;
    use crate::adamw_native_sumcheck::{prove_claimed_callback, verify};
    use crate::goldilocks::Goldilocks as B;
    use ark_ff::Field;
    fn e(a: u64, b: u64) -> E {
        E::new(B::from(a), B::from(b))
    }
    fn booleans(n: usize, i: usize) -> Vec<E> {
        (0..n).map(|j| E::from(((i >> j) & 1) as u64)).collect()
    }
    fn mask(n: usize) -> AdditiveMask {
        AdditiveMask {
            constant: e(3, 5),
            coefficients: (0..n)
                .map(|i| vec![e(i as u64 + 2, 7), e(11, i as u64 + 13), e(17, 19)])
                .collect(),
        }
    }
    #[test]
    fn operand_mask_cache_matches_uncached_offsets_and_boolean_zeros() {
        fn check<const N: usize>() {
            let coefficients: Vec<_> = (0..3 * N)
                .map(|i| e(i as u64 * 7 + 3, i as u64 * 11 + 5))
                .collect();
            let mut cache = OperandMaskCache::<N>::new(&coefficients).unwrap();
            let a = e(13, 17);
            let b = e(19, 23);
            for x in [E::zero(), E::one(), a, a, b, E::zero(), b, E::one(), a] {
                let expected: [E; N] = std::array::from_fn(|i| {
                    let c = &coefficients[3 * i..3 * i + 3];
                    x * (x - E::one()) * (c[0] + x * (c[1] + x * c[2]))
                });
                assert_eq!(cache.at(x), expected);
            }
            assert!(OperandMaskCache::<N>::new(&coefficients[..coefficients.len() - 1]).is_none());
        }
        check::<4>();
        check::<6>();
    }
    #[test]
    fn precomputed_additive_round_polynomial_matches_partial_sum() {
        for n in 1..=6 {
            let masks = [
                mask(n),
                AdditiveMask::zero(n).unwrap(),
                AdditiveMask {
                    constant: e(31, 37),
                    coefficients: (0..n)
                        .map(|i| {
                            if i % 2 == 0 {
                                vec![]
                            } else {
                                (0..=9)
                                    .map(|j| e((i + j + 2) as u64, (3 * i + 5 * j + 7) as u64))
                                    .collect()
                            }
                        })
                        .collect(),
                },
            ];
            for mask in masks {
                for used in 0..n {
                    let prefix: Vec<_> = (0..used).map(|i| e(i as u64 + 41, 43)).collect();
                    let remaining = n - used - 1;
                    let coefficients = mask.round_polynomial(&prefix, remaining).unwrap();
                    for trial in [E::zero(), E::one(), E::from(9u64), e(47, 53)] {
                        assert_eq!(
                            horner(&coefficients, trial),
                            mask.partial_sum(&prefix, trial, remaining).unwrap()
                        );
                    }
                }
            }
        }
    }
    #[test]
    fn deterministic_folded_rounds_match_between_one_and_four_workers() {
        let p = Parameters {
            variables: 4,
            degree: 9,
        };
        let tables: Vec<Vec<E>> = (0..6)
            .map(|j| {
                (0..16)
                    .map(|i| e((i * i + 3 * i + j + 2) as u64, (5 * i + 7 * j + 11) as u64))
                    .collect()
            })
            .collect();
        let m = mask(p.variables);
        let poly = |v: &[E], first: E, last: E| {
            v[0] * v[1] + first.pow([4]) * (v[2] + last.pow([3])) + v[3] * v[4] * v[5]
        };
        let naive = |x: &[E]| {
            let v: Vec<_> = tables
                .iter()
                .map(|t| crate::sumcheck_ext::eval_ext_mle(t, x))
                .collect();
            poly(&v, x[0], x[p.variables - 1]) + m.evaluate(x).unwrap()
        };
        let claim = (0..1usize << p.variables)
            .map(|i| naive(&booleans(p.variables, i)))
            .sum::<E>();
        let run = |workers| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap();
            pool.install(|| {
                prove_folded(
                    claim,
                    p,
                    b"worker-equivalence",
                    &mut Transcript::new(b"worker-equivalence-root"),
                    tables.clone(),
                    &m,
                    poly,
                )
                .unwrap()
            })
        };
        let serial = run(1);
        let parallel = run(4);
        assert_eq!(serial, parallel);
        let reference = prove_claimed_callback(
            claim,
            p,
            b"worker-equivalence",
            &mut Transcript::new(b"worker-equivalence-root"),
            naive,
        )
        .unwrap();
        assert_eq!(parallel, reference);
    }
    #[test]
    fn deterministic_parallel_table_folds_match_serial_reference() {
        let tables: Vec<Vec<E>> = (0..6)
            .map(|j| {
                (0..2048)
                    .map(|i| e((i * 3 + j + 2) as u64, (5 * i + 7 * j + 11) as u64))
                    .collect()
            })
            .collect();
        for half in [1024, 128, 1] {
            let inputs: Vec<Vec<_>> = tables.iter().map(|v| v[..2 * half].to_vec()).collect();
            for challenge in [E::zero(), E::one(), e(59, 61)] {
                let expected: Vec<Vec<_>> = inputs
                    .iter()
                    .map(|table| {
                        table
                            .chunks_exact(2)
                            .map(|pair| pair[0] + challenge * (pair[1] - pair[0]))
                            .collect()
                    })
                    .collect();
                for workers in [1, 4] {
                    let pool = rayon::ThreadPoolBuilder::new()
                        .num_threads(workers)
                        .build()
                        .unwrap();
                    let mut actual = inputs.clone();
                    pool.install(|| fold_tables(&mut actual, half, challenge));
                    assert_eq!(actual, expected);
                }
            }
        }
    }
    #[test]
    fn additive_mask_sums_match_boolean_enumeration() {
        for n in 0..=4 {
            let m = mask(n);
            let cube = (0..1usize << n)
                .map(|i| m.evaluate(&booleans(n, i)).unwrap())
                .sum::<E>();
            assert_eq!(m.boolean_cube_sum().unwrap(), cube);
            for r in 0..n {
                let prefix: Vec<_> = (0..r).map(|i| e(i as u64 + 23, 29)).collect();
                let trial = e(31, 37);
                let remaining = n - r - 1;
                let direct = (0..1usize << remaining)
                    .map(|tail| {
                        let mut p = prefix.clone();
                        p.push(trial);
                        p.extend(booleans(remaining, tail));
                        m.evaluate(&p).unwrap()
                    })
                    .sum::<E>();
                assert_eq!(m.partial_sum(&prefix, trial, remaining).unwrap(), direct);
            }
        }
    }
    #[test]
    fn folded_rounds_match_naive_polynomial_sumcheck() {
        let p = Parameters {
            variables: 3,
            degree: 9,
        };
        let tables: Vec<Vec<E>> = (0..3)
            .map(|j| {
                (0..8)
                    .map(|i| e((i * i + 3 * i + j + 2) as u64, (5 * i + 7 * j + 11) as u64))
                    .collect()
            })
            .collect();
        let m = mask(3);
        let poly =
            |v: &[E], first: E, last: E| v[0] * v[1] + first.pow([4]) * (v[2] + last.pow([3]));
        let naive = |x: &[E]| {
            let v: Vec<_> = tables
                .iter()
                .map(|t| crate::sumcheck_ext::eval_ext_mle(t, x))
                .collect();
            poly(&v, x[0], x[2]) + m.evaluate(x).unwrap()
        };
        let claim = (0..8).map(|i| naive(&booleans(3, i))).sum::<E>();
        let (proof, last) = prove_folded(
            claim,
            p,
            b"same",
            &mut Transcript::new(b"root"),
            tables.clone(),
            &m,
            poly,
        )
        .unwrap();
        let (other, otherlast) =
            prove_claimed_callback(claim, p, b"same", &mut Transcript::new(b"root"), naive)
                .unwrap();
        assert_eq!(proof, other);
        assert_eq!(last, otherlast);
        assert_eq!(
            verify(claim, p, b"same", &proof, &mut Transcript::new(b"root"))
                .unwrap()
                .value,
            naive(&last.point)
        );
    }
    #[test]
    fn wrong_degree_claim_and_shape_reject() {
        let p = Parameters {
            variables: 1,
            degree: 1,
        };
        let m = AdditiveMask::zero(1).unwrap();
        let table = vec![vec![E::zero(), E::one()]];
        assert_eq!(
            prove_folded(
                E::from(2u64),
                p,
                b"claim",
                &mut Transcript::new(b"root"),
                table.clone(),
                &m,
                |v, _, _| v[0]
            )
            .err(),
            Some(ProverError::ClaimMismatch)
        );
        assert_eq!(
            prove_folded(
                E::one(),
                p,
                b"degree",
                &mut Transcript::new(b"root"),
                table,
                &m,
                |v, _, _| v[0] * v[0]
            )
            .err(),
            Some(ProverError::DegreeMismatch)
        );
        assert!(AdditiveMask::zero(24).is_err());
        assert!(
            prove_folded(
                E::zero(),
                p,
                b"shape",
                &mut Transcript::new(b"root"),
                vec![],
                &m,
                |_, _, _| panic!()
            )
            .is_err()
        );
    }
}
