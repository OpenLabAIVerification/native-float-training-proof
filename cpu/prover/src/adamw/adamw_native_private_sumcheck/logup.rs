//! Exact-message fast path for the verifier-owned LogUp relation only.
//!
//! The generic mutable-callback prover is intentionally left unchanged. This
//! concrete evaluator has no callback, entropy source or mutable shared state.
use super::*;
use zkml_reduction::adamw::adamw_logup_gkr::{self as shared, Relation};

pub(crate) const LOGUP_PARALLEL_MIN_HALF: usize = 256;
const LOGUP_TABLES: usize = 7;

/// Immutable inputs to the existing six-operand verifier-owned polynomial.
pub(crate) struct LogupEvaluator<'a> {
    relation: &'a Relation,
    lambda: E,
    coefficients: [[E; 3]; 6],
}
impl<'a> LogupEvaluator<'a> {
    pub(crate) fn new(relation: &'a Relation, lambda: E, coefficients: &[E]) -> Option<Self> {
        if coefficients.len() != shared::ALGEBRA_COEFFICIENTS {
            return None;
        }
        Some(Self {
            relation,
            lambda,
            coefficients: std::array::from_fn(|i| {
                [
                    coefficients[3 * i],
                    coefficients[3 * i + 1],
                    coefficients[3 * i + 2],
                ]
            }),
        })
    }
    fn offsets(&self, first: E) -> [E; 6] {
        if first.is_zero() || first.is_one() {
            return [E::zero(); 6];
        }
        let z = first * (first - E::one());
        std::array::from_fn(|i| {
            let c = &self.coefficients[i];
            z * (c[0] + first * (c[1] + first * c[2]))
        })
    }
    fn evaluate(&self, values: &[E], offsets: &[E; 6]) -> E {
        let masked = std::array::from_fn(|i| values[i] + offsets[i]);
        values[6] * self.relation.evaluate(&masked, self.lambda)
    }
}

#[cfg(test)]
std::thread_local! {
    static TRIAL_ROUNDS: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
}
#[cfg(test)]
pub(crate) fn reset_logup_trial_counts() {
    TRIAL_ROUNDS.with(|counts| counts.set((0, 0)));
}
#[cfg(test)]
pub(crate) fn logup_trial_counts() -> (usize, usize) {
    TRIAL_ROUNDS.with(std::cell::Cell::get)
}

/// The ten trial totals are independent until their ordered vector is absorbed.
/// Each trial borrows the source tables and retains its original serial tail
/// order; only the independent trial axis may run in parallel.
pub(crate) fn prove_logup_folded(
    claim: E,
    p: Parameters,
    context: &[u8],
    t: &mut Transcript,
    mut tables: Vec<Vec<E>>,
    mask: &AdditiveMask,
    evaluator: &LogupEvaluator<'_>,
) -> Result<(Proof, TerminalClaim), ProverError> {
    p.validate()?;
    if p.variables > MAX_FOLDED_VARIABLES
        || p.variables != evaluator.relation.variables()
        || p.degree != shared::DEGREE
        || tables.len() != LOGUP_TABLES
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
    if initial_sum(&tables, p.variables, mask, &mut |values, first, _| {
        evaluator.evaluate(values, &evaluator.offsets(first))
    })? != claim
    {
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
            let offsets = evaluator.offsets(first);
            let mut values = [E::zero(); LOGUP_TABLES];
            for tail in 0..half {
                for (value, table) in values.iter_mut().zip(&tables) {
                    let lo = table[2 * tail];
                    *value = lo + trial * (table[2 * tail + 1] - lo);
                }
                *total += evaluator.evaluate(&values, &offsets);
            }
        };
        let parallel = half >= LOGUP_PARALLEL_MIN_HALF && rayon::current_num_threads() > 1;
        #[cfg(test)]
        TRIAL_ROUNDS.with(|counts| {
            let (p, s) = counts.get();
            counts.set(if parallel { (p + 1, s) } else { (p, s + 1) });
        });
        if parallel {
            evaluations
                .par_iter_mut()
                .enumerate()
                .for_each(evaluate_trial);
        } else {
            evaluations.iter_mut().enumerate().for_each(evaluate_trial);
        }
        if evaluations[0] + evaluations[1] != expected {
            return Err(ProverError::ClaimMismatch);
        }
        absorb_round(t, p, round, &evaluations)?;
        let challenge = challenge_goldilocks2(t);
        expected = interpolate(&evaluations, challenge)?;
        fold_tables(&mut tables, half, challenge);
        point.push(challenge);
        rounds.push(evaluations);
    }
    let values: Vec<_> = tables.iter().map(|table| table[0]).collect();
    let first = point.first().copied().unwrap_or_else(E::zero);
    if expected != evaluator.evaluate(&values, &evaluator.offsets(first)) + mask.evaluate(&point)? {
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
