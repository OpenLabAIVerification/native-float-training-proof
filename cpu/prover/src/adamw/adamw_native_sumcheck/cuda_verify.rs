//! CUDA arithmetic for verifying the generic Goldilocks sumcheck rounds.
use crate::gpu_ntt::to_u64;
use ark_ff::{BigInt, Field, PrimeField};
use zkml_reduction::{
    adamw_native_sumcheck::{self as sumcheck, Parameters},
    goldilocks::{Goldilocks as B, Goldilocks2 as E},
};

unsafe extern "C" {
    fn zkml_gl2_native_verify_rounds(
        rounds: *const u64,
        points: *const u64,
        inverse_denominators: *const u64,
        variables: usize,
        width: usize,
        sum: *const u64,
        output: *mut u64,
    ) -> i32;
}

pub(crate) fn verify_rounds_cuda(
    sum: E,
    parameters: Parameters,
    proof: &sumcheck::Proof,
    point: &[E],
) -> Result<E, sumcheck::Error> {
    parameters.validate()?;
    if proof.rounds.len() != parameters.variables || point.len() != parameters.variables {
        return Err(sumcheck::Error::RoundCount);
    }
    if parameters.variables == 0 {
        return Ok(sum);
    }

    let width = parameters.degree + 1;
    if proof.rounds.iter().any(|round| round.len() != width) {
        return Err(sumcheck::Error::RoundWidth);
    }
    let mut inverse_denominators = Vec::with_capacity(width);
    for i in 0..width {
        let denominator = (0..width)
            .filter(|&j| j != i)
            .map(|j| B::from(i as u64) - B::from(j as u64))
            .product::<B>();
        let inverse = denominator.inverse().ok_or(sumcheck::Error::Interpolation)?;
        inverse_denominators.push(to_u64(inverse));
    }

    let rounds: Vec<u64> = proof.rounds.iter().flatten().flat_map(field_words).collect();
    let points: Vec<u64> = point.iter().flat_map(field_words).collect();
    let mut output = [0; 2];
    // All buffers have the checked round shape and live through the device copies.
    let status = unsafe {
        zkml_gl2_native_verify_rounds(
            rounds.as_ptr(),
            points.as_ptr(),
            inverse_denominators.as_ptr(),
            parameters.variables,
            width,
            field_words(&sum).as_ptr(),
            output.as_mut_ptr(),
        )
    };
    match status {
        0 => {
            let c0 = B::from_bigint(BigInt([output[0]])).ok_or(sumcheck::Error::Interpolation)?;
            let c1 = B::from_bigint(BigInt([output[1]])).ok_or(sumcheck::Error::Interpolation)?;
            Ok(E::new(c0, c1))
        }
        -2 => Err(sumcheck::Error::RoundConsistency),
        _ => Err(sumcheck::Error::Interpolation),
    }
}

fn field_words(value: &E) -> [u64; 2] {
    [to_u64(value.c0), to_u64(value.c1)]
}
