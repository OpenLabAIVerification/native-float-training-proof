//! Prover-only prepared trials for committed-inverse sumchecks.
//!
//! The retained generic prover is the same-executable reference. Preparation
//! moves only immutable, cell-independent work out of a trial's serial scan;
//! independent trials may run together before their ordered message is bound.
use super::*;

pub(crate) const INVERSE_PARALLEL_MIN_HALF: usize = 256;
const INVERSE_DEGREE: usize = 9;

/// Execution choice only: this is never a statement, proof or protocol tag.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum InverseProverExecution {
    Generic,
    #[default]
    Prepared,
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    Cuda,
}

/// A pure relation evaluator with immutable preparation for the first variable.
/// `last` retains the generic evaluator's last-variable semantics per cell.
pub(crate) trait PreparedEvaluator<const TABLES: usize>: Sync {
    type Trial;
    fn prepare(&self, first: E) -> Self::Trial;
    fn evaluate(&self, values: &[E; TABLES], trial: &Self::Trial, last: E) -> E;
}

fn parallel_trials(half: usize) -> bool {
    half >= INVERSE_PARALLEL_MIN_HALF && rayon::current_num_threads() > 1
}

/// Reusable immutable evaluator version of `prove_folded`. Each individual
/// total starts with the same additive-mask value and visits tails in precisely
/// the generic serial order; parallel work never touches the transcript.
pub(crate) fn prove_prepared_folded<const TABLES: usize, F: PreparedEvaluator<TABLES>>(
    claim: E,
    p: Parameters,
    context: &[u8],
    t: &mut Transcript,
    mut tables: Vec<Vec<E>>,
    mask: &AdditiveMask,
    evaluator: &F,
) -> Result<(Proof, TerminalClaim), ProverError> {
    p.validate()?;
    if p.variables > MAX_FOLDED_VARIABLES
        || TABLES == 0
        || TABLES > MAX_FOLDED_TABLES
        || tables.len() != TABLES
    {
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
    let boolean_trials = [evaluator.prepare(E::zero()), evaluator.prepare(E::one())];
    let mut values = [E::zero(); TABLES];
    let mut sum = mask.boolean_cube_sum()?;
    for cell in 0..length {
        for (value, table) in values.iter_mut().zip(&tables) {
            *value = table[cell];
        }
        let last = if p.variables == 0 {
            E::zero()
        } else {
            E::from(((cell >> (p.variables - 1)) & 1) as u64)
        };
        sum += evaluator.evaluate(&values, &boolean_trials[cell & 1], last);
    }
    if sum != claim {
        return Err(ProverError::ClaimMismatch);
    }
    bind_statement(t, p, context, claim)?;
    let mut point = Vec::with_capacity(p.variables);
    let mut rounds = Vec::with_capacity(p.variables);
    let mut expected = claim;
    for round in 0..p.variables {
        let remaining = p.variables - round - 1;
        let half = tables[0].len() / 2;
        let mut evaluations = vec![E::zero(); p.degree + 1];
        let mask_round = mask.round_polynomial(&point, remaining)?;
        let evaluate_trial = |(sample, total): (usize, &mut E)| {
            let trial = E::from(sample as u64);
            *total = horner(&mask_round, trial);
            let first = point.first().copied().unwrap_or(trial);
            let prepared = evaluator.prepare(first);
            let mut values = [E::zero(); TABLES];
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
                *total += evaluator.evaluate(&values, &prepared, last);
            }
        };
        if parallel_trials(half) {
            evaluations
                .par_iter_mut()
                .enumerate()
                .for_each(evaluate_trial);
        } else {
            evaluations.iter_mut().enumerate().for_each(evaluate_trial);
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
    if expected
        != evaluator.evaluate(&values, &evaluator.prepare(first), last) + mask.evaluate(&point)?
    {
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

struct OperandMasks {
    coefficients: [[E; 3]; 2],
}
impl OperandMasks {
    fn new(coefficients: &[E]) -> Result<Self, ProverError> {
        if coefficients.len() != 6 {
            return Err(bad_shape());
        }
        Ok(Self {
            coefficients: std::array::from_fn(|i| {
                [
                    coefficients[3 * i],
                    coefficients[3 * i + 1],
                    coefficients[3 * i + 2],
                ]
            }),
        })
    }
    fn at(&self, x: E) -> [E; 2] {
        if x.is_zero() || x.is_one() {
            return [E::zero(); 2];
        }
        let z = x * (x - E::one());
        std::array::from_fn(|i| {
            let c = &self.coefficients[i];
            z * (c[0] + x * (c[1] + x * c[2]))
        })
    }
}
struct ByteInverseEvaluator {
    alpha: E,
    masks: OperandMasks,
}
impl PreparedEvaluator<3> for ByteInverseEvaluator {
    type Trial = [E; 2];
    fn prepare(&self, first: E) -> Self::Trial {
        self.masks.at(first)
    }
    fn evaluate(&self, v: &[E; 3], offsets: &Self::Trial, _: E) -> E {
        let q = v[0] + offsets[0];
        let i = v[1] + offsets[1];
        v[2] * ((self.alpha - q) * i - E::one())
    }
}
struct IndexedInverseEvaluator {
    alpha: E,
    rho: E,
    masks: OperandMasks,
}
impl PreparedEvaluator<5> for IndexedInverseEvaluator {
    type Trial = [E; 2];
    fn prepare(&self, first: E) -> Self::Trial {
        self.masks.at(first)
    }
    fn evaluate(&self, v: &[E; 5], offsets: &Self::Trial, _: E) -> E {
        let q = v[0] + offsets[0];
        let i = v[1] + offsets[1];
        v[2] * ((self.alpha - self.rho * v[3] - q) * i - v[4])
    }
}
fn coefficient(a: &[E], slot: usize, x: E) -> E {
    a[3 * slot] + x * (a[3 * slot + 1] + x * a[3 * slot + 2])
}

pub(crate) fn prove_byte_inverse_folded(
    execution: InverseProverExecution,
    claim: E,
    p: Parameters,
    context: &[u8],
    t: &mut Transcript,
    tables: Vec<Vec<E>>,
    mask: &AdditiveMask,
    alpha: E,
    a: &[E],
) -> Result<(Proof, TerminalClaim), ProverError> {
    let masks = OperandMasks::new(a)?;
    if p.degree != INVERSE_DEGREE || tables.len() != 3 {
        return Err(bad_shape());
    }
    match execution {
        InverseProverExecution::Generic => {
            prove_folded(claim, p, context, t, tables, mask, |v, x, _| {
                let q = v[0] + zkml_reduction::adamw_gkr_masking::z(x) * coefficient(a, 0, x);
                let i = v[1] + zkml_reduction::adamw_gkr_masking::z(x) * coefficient(a, 1, x);
                v[2] * ((alpha - q) * i - E::one())
            })
        }
        InverseProverExecution::Prepared => prove_prepared_folded(
            claim,
            p,
            context,
            t,
            tables,
            mask,
            &ByteInverseEvaluator { alpha, masks },
        ),
        #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
        InverseProverExecution::Cuda => {
            let (proof, terminal, _) = super::cuda::prove(
                claim,
                p,
                context,
                t,
                tables,
                mask,
                super::cuda::Relation::ByteInverse { alpha },
                a,
            )?;
            Ok((proof, terminal))
        }
    }
}

pub(crate) fn prove_indexed_inverse_folded(
    execution: InverseProverExecution,
    claim: E,
    p: Parameters,
    context: &[u8],
    t: &mut Transcript,
    tables: Vec<Vec<E>>,
    mask: &AdditiveMask,
    alpha: E,
    rho: E,
    a: &[E],
) -> Result<(Proof, TerminalClaim), ProverError> {
    let masks = OperandMasks::new(a)?;
    if p.degree != INVERSE_DEGREE || tables.len() != 5 {
        return Err(bad_shape());
    }
    match execution {
        InverseProverExecution::Generic => {
            prove_folded(claim, p, context, t, tables, mask, |v, x, _| {
                let q = v[0] + zkml_reduction::adamw_gkr_masking::z(x) * coefficient(a, 0, x);
                let i = v[1] + zkml_reduction::adamw_gkr_masking::z(x) * coefficient(a, 1, x);
                v[2] * ((alpha - rho * v[3] - q) * i - v[4])
            })
        }
        InverseProverExecution::Prepared => prove_prepared_folded(
            claim,
            p,
            context,
            t,
            tables,
            mask,
            &IndexedInverseEvaluator { alpha, rho, masks },
        ),
        #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
        InverseProverExecution::Cuda => {
            let (proof, terminal, _) = super::cuda::prove(
                claim,
                p,
                context,
                t,
                tables,
                mask,
                super::cuda::Relation::IndexedInverse { alpha, rho },
                a,
            )?;
            Ok((proof, terminal))
        }
    }
}

#[cfg(test)]
#[path = "inverse_trial_tests.rs"]
mod tests;
