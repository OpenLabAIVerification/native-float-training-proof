//! Explicit CUDA execution of the native degree-nine masked sumcheck.
//! Bulk tables are uploaded once and only round evaluations and terminals come
//! back. The transcript, additive mask and final equation use the existing code.
use super::*;
use crate::goldilocks::Goldilocks as B;
use ark_ff::PrimeField;
use std::ffi::c_void;
use std::ptr::NonNull;
use zkml_reduction::adamw_ssa_gkr::{self as ssa, Family};

const DEGREE: usize = 9;
const TRIALS: usize = DEGREE + 1;
const MAX_MASKS: usize = 4;

unsafe extern "C" {
    fn zkml_gl2_native_sc_init(words: *const u64, length: usize, columns: u32) -> *mut c_void;
    fn zkml_gl2_native_sc_round(
        state: *mut c_void,
        half: u32,
        relation: u32,
        offsets: *const u64,
        challenges: *const u64,
        output: *mut u64,
    ) -> i32;
    fn zkml_gl2_native_sc_fold(state: *mut c_void, half: u32, r0: u64, r1: u64) -> i32;
    fn zkml_gl2_native_sc_final(state: *mut c_void, output: *mut u64) -> i32;
    fn zkml_gl2_native_sc_free(state: *mut c_void);
}

struct State(NonNull<c_void>);
impl Drop for State {
    fn drop(&mut self) {
        unsafe { zkml_gl2_native_sc_free(self.0.as_ptr()) };
    }
}

fn encode(x: E) -> [u64; 2] {
    [x.c0.into_bigint().0[0], x.c1.into_bigint().0[0]]
}

fn decode([c0, c1]: [u64; 2]) -> E {
    E::new(B::from(c0), B::from(c1))
}

#[derive(Clone, Copy)]
pub(crate) enum Relation {
    Arithmetic(Family),
    ByteInverse { alpha: E },
    IndexedInverse { alpha: E, rho: E },
}

impl Relation {
    fn setup(self) -> (u32, usize, usize, E, E) {
        let zero = E::zero();
        match self {
            Self::Arithmetic(Family::Linear) => (0, 8, 4, zero, zero),
            Self::Arithmetic(Family::Mul) => (1, 8, 4, zero, zero),
            Self::ByteInverse { alpha } => (2, 3, 2, alpha, zero),
            Self::IndexedInverse { alpha, rho } => (3, 5, 2, alpha, rho),
        }
    }

    fn offsets(coefficients: &[E], first: E) -> [E; MAX_MASKS] {
        let z = zkml_reduction::adamw_gkr_masking::z(first);
        let mut offsets = [E::zero(); MAX_MASKS];
        for (offset, c) in offsets.iter_mut().zip(coefficients.chunks_exact(3)) {
            *offset = z * horner(c, first);
        }
        offsets
    }

    fn evaluate(self, mut values: Vec<E>, coefficients: &[E], first: E) -> E {
        for (value, offset) in values.iter_mut().zip(Self::offsets(coefficients, first)) {
            *value += offset;
        }
        match self {
            Self::Arithmetic(family) => {
                let masked = [values[0], values[1], values[2], values[3]];
                let coefficients = [values[4], values[5], values[6]];
                values[7] * ssa::evaluate(family, &masked, &coefficients)
            }
            Self::ByteInverse { alpha } => values[2] * ((alpha - values[0]) * values[1] - E::one()),
            Self::IndexedInverse { alpha, rho } => {
                values[2] * ((alpha - rho * values[3] - values[0]) * values[1] - values[4])
            }
        }
    }
}

pub(crate) fn prove(
    claim: E,
    p: Parameters,
    context: &[u8],
    t: &mut Transcript,
    tables: Vec<Vec<E>>,
    mask: &AdditiveMask,
    relation: Relation,
    coefficients: &[E],
) -> Result<(Proof, TerminalClaim, Vec<E>), ProverError> {
    p.validate()?;
    let (tag, columns, masks, alpha, rho) = relation.setup();
    if p.variables == 0
        || p.variables > MAX_FOLDED_VARIABLES
        || p.degree != DEGREE
        || tables.len() != columns
        || coefficients.len() != 3 * masks
    {
        return Err(bad_shape());
    }
    let length = 1usize << p.variables;
    if tables.iter().any(|table| table.len() != length) {
        return Err(bad_shape());
    }
    mask.validate(p.variables, p.degree)?;
    let words: Vec<_> = tables.into_iter().flatten().flat_map(encode).collect();
    let state = State(
        NonNull::new(unsafe { zkml_gl2_native_sc_init(words.as_ptr(), length, columns as u32) })
            .ok_or(ProverError::Device)?,
    );
    drop(words);
    let [a0, a1] = encode(alpha);
    let [rho0, rho1] = encode(rho);
    let challenges = [a0, a1, rho0, rho1];
    bind_statement(t, p, context, claim)?;
    let mut point: Vec<E> = Vec::with_capacity(p.variables);
    let mut rounds = Vec::with_capacity(p.variables);
    let mut expected = claim;
    for round in 0..p.variables {
        let remaining = p.variables - round - 1;
        let half = 1u32 << remaining;
        let mask_round = mask.round_polynomial(&point, remaining)?;
        let offsets: [[[u64; 2]; MAX_MASKS]; TRIALS] = std::array::from_fn(|sample| {
            let first = point.first().copied().unwrap_or(E::from(sample as u64));
            Relation::offsets(coefficients, first).map(encode)
        });
        let mut aggregate = [[0u64; 2]; TRIALS];
        if unsafe {
            zkml_gl2_native_sc_round(
                state.0.as_ptr(),
                half,
                tag,
                offsets.as_ptr().cast(),
                challenges.as_ptr(),
                aggregate.as_mut_ptr().cast(),
            )
        } != 0
        {
            return Err(ProverError::Device);
        }
        let evaluations: Vec<E> = aggregate
            .into_iter()
            .enumerate()
            .map(|(sample, words)| decode(words) + horner(&mask_round, E::from(sample as u64)))
            .collect();
        if evaluations[0] + evaluations[1] != expected {
            return Err(ProverError::ClaimMismatch);
        }
        absorb_round(t, p, round, &evaluations)?;
        let challenge = challenge_goldilocks2(t);
        expected = interpolate(&evaluations, challenge)?;
        let [r0, r1] = encode(challenge);
        if unsafe { zkml_gl2_native_sc_fold(state.0.as_ptr(), half, r0, r1) } != 0 {
            return Err(ProverError::Device);
        }
        point.push(challenge);
        rounds.push(evaluations);
    }
    let mut raw = vec![[0u64; 2]; columns];
    if unsafe { zkml_gl2_native_sc_final(state.0.as_ptr(), raw.as_mut_ptr().cast()) } != 0 {
        return Err(ProverError::Device);
    }
    let values: Vec<_> = raw.into_iter().map(decode).collect();
    if expected
        != relation.evaluate(values.clone(), coefficients, point[0]) + mask.evaluate(&point)?
    {
        return Err(ProverError::DegreeMismatch);
    }
    Ok((
        Proof { rounds },
        TerminalClaim {
            point,
            value: expected,
        },
        values,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires CUDA hardware"]
    fn native_sumcheck_cuda_matches_cpu_rounds_and_terminal() {
        let params = Parameters {
            variables: 10,
            degree: DEGREE,
        };
        let length = 1 << params.variables;
        let extension =
            |value: usize| E::new(B::from(value as u64), B::from((value * 17 + 1) as u64));
        let mask = AdditiveMask {
            constant: extension(2),
            coefficients: (0..params.variables)
                .map(|i| (0..TRIALS).map(|j| extension(i + j + 3)).collect())
                .collect(),
        };
        for relation in [
            Relation::Arithmetic(Family::Linear),
            Relation::Arithmetic(Family::Mul),
            Relation::ByteInverse {
                alpha: extension(11),
            },
            Relation::IndexedInverse {
                alpha: extension(21),
                rho: extension(31),
            },
        ] {
            let (_, columns, masks, _, _) = relation.setup();
            let coefficients: Vec<_> = (0..3 * masks).map(|i| extension(i + 41)).collect();
            let tables: Vec<Vec<_>> = (0..columns)
                .map(|i| {
                    (0..length)
                        .map(|j| extension(i * length + j * j + 11))
                        .collect()
                })
                .collect();
            let mut evaluate =
                |values: &[E], first, _| relation.evaluate(values.to_vec(), &coefficients, first);
            let claim = initial_sum(&tables, params.variables, &mask, &mut evaluate).unwrap();
            let context = b"native-sumcheck-device-parity";
            let mut reference = Transcript::new(context);
            let (cpu, cpu_terminal) = prove_folded(
                claim,
                params,
                context,
                &mut reference,
                tables.clone(),
                &mask,
                evaluate,
            )
            .unwrap();
            let mut device = Transcript::new(context);
            let (gpu, gpu_terminal, values) = prove(
                claim,
                params,
                context,
                &mut device,
                tables.clone(),
                &mask,
                relation,
                &coefficients,
            )
            .unwrap();
            assert_eq!(cpu.rounds, gpu.rounds);
            assert_eq!(cpu_terminal, gpu_terminal);
            for (table, value) in tables.iter().zip(values) {
                assert_eq!(
                    crate::sumcheck_ext::eval_ext_mle(table, &cpu_terminal.point),
                    value
                );
            }
        }
    }
}
