//! Native prover for a masked inner product; no new backend or raw evaluations.
//! Fresh extension-field algebra and additive masks are mandatory per proof.
//! Privacy inherits the experimental native PCS composition assumptions.
use crate::adamw_native_private_pcs::{self as pcs, FreshCommitment};
use crate::adamw_native_private_sumcheck::{AdditiveMask, prove_folded};
use crate::goldilocks::Goldilocks2 as E;
use ark_ff::{One, UniformRand, Zero};
use ark_std::rand::SeedableRng;
use zkml_reduction::adamw_gkr_encoding::extension_coefficients as packed;
use zkml_reduction::adamw_gkr_masking as native;
use zkml_reduction::adamw_native_private_pcs as shared_pcs;
use zkml_reduction::adamw_native_sumcheck::Parameters;
use zkml_reduction::private_training::masked_inner_product::{
    self as shared, Error, Proof, Statement,
};
fn opening_error(error: shared_pcs::Error) -> Error {
    if error == shared_pcs::Error::OpeningBudget {
        Error::OpeningBudget
    } else {
        Error::Opening
    }
}
fn fresh_rng() -> Result<ark_std::rand::rngs::StdRng, Error> {
    let mut seed = [0u8; 32];
    getrandom::getrandom(&mut seed).map_err(|_| Error::Entropy)?;
    Ok(ark_std::rand::rngs::StdRng::from_seed(seed))
}
fn commit_coefficients(values: &[E]) -> Result<FreshCommitment, Error> {
    let message =
        packed::pack(values, 1 << (shared_pcs::MIN_VARIABLES - 1)).map_err(|_| Error::Shape)?;
    FreshCommitment::commit(&message).map_err(|_| Error::Commitment)
}
fn polynomial_coefficients(values: &[E; 9], index: usize) -> [E; 3] {
    std::array::from_fn(|j| values[3 * index + j])
}
/// The three borrowed native allocations retain their original root and
/// lifetime opening counters. Caller-provided tables are authenticated by the
/// terminal opening against the public tensor restrictions in `st`.
pub fn prove(
    st: &Statement,
    a_values: &[E],
    b_values: &[E],
    c_value: E,
    a_state: &FreshCommitment,
    b_state: &FreshCommitment,
    c_state: &FreshCommitment,
) -> Result<(Proof, Vec<E>), Error> {
    st.validate()?;
    let length = 1usize << st.variables;
    if a_values.len() != length || b_values.len() != length {
        return Err(Error::Shape);
    }
    if !shared::same_root(&st.a.root, &a_state.public_root())
        || !shared::same_root(&st.b.root, &b_state.public_root())
        || !shared::same_root(&st.c, &c_state.public_root())
    {
        return Err(Error::Commitment);
    }
    if a_values
        .iter()
        .zip(b_values)
        .map(|(a, b)| *a * b)
        .sum::<E>()
        != c_value
    {
        return Err(Error::Unsatisfied);
    }
    let mut rng = fresh_rng()?;
    let coefficients: [E; shared::MASK_COEFFICIENTS] = std::array::from_fn(|_| E::rand(&mut rng));
    let algebra = commit_coefficients(&coefficients)?;
    let additive = AdditiveMask {
        constant: E::rand(&mut rng),
        coefficients: (0..st.variables)
            .map(|_| (0..=shared::DEGREE).map(|_| E::rand(&mut rng)).collect())
            .collect(),
    };
    let flattened: Vec<E> = std::iter::once(additive.constant)
        .chain(additive.coefficients.iter().flatten().copied())
        .collect();
    let additive_state = commit_coefficients(&flattened)?;
    let algebra_root = algebra.public_root();
    let additive_root = additive_state.public_root();
    let mut transcript = shared::seed(st, &algebra_root, &additive_root)?;
    let sum_form = shared::mask_sum_form(st, &additive_root)?;
    let (mask_sum, mask_sum_open) = pcs::prove(
        &[&additive_state],
        &[sum_form],
        shared::MASK_SUM_CONTEXT,
        &mut transcript,
    )
    .map_err(opening_error)?;
    if mask_sum != additive.boolean_cube_sum().map_err(|_| Error::Shape)? {
        return Err(Error::Terminal);
    }
    let rho = native::nonzero_challenge(&mut transcript);
    let scaled = AdditiveMask {
        constant: rho * additive.constant,
        coefficients: additive
            .coefficients
            .iter()
            .map(|coeffs| coeffs.iter().map(|x| rho * *x).collect())
            .collect(),
    };
    let mut delta = vec![E::zero(); length];
    delta[0] = E::one();
    let masks: [[E; 3]; 3] = std::array::from_fn(|i| polynomial_coefficients(&coefficients, i));
    let (sumcheck, end) = prove_folded(
        rho * mask_sum,
        Parameters {
            variables: st.variables,
            degree: shared::DEGREE,
        },
        shared::SUMCHECK_CONTEXT,
        &mut transcript,
        vec![a_values.to_vec(), b_values.to_vec(), delta],
        &scaled,
        |values, first, _| {
            let a = shared::masked_value(values[0], &masks[0], first);
            let b = shared::masked_value(values[1], &masks[1], first);
            let c = shared::masked_value(c_value, &masks[2], first);
            a * b - values[2] * c
        },
    )
    .map_err(|_| Error::Sumcheck)?;
    if native::z(end.point[0]).is_zero() {
        return Err(Error::DegenerateChallenge);
    }
    let masked = [
        shared::masked_value(
            crate::sumcheck_ext::eval_ext_mle(a_values, &end.point),
            &masks[0],
            end.point[0],
        ),
        shared::masked_value(
            crate::sumcheck_ext::eval_ext_mle(b_values, &end.point),
            &masks[1],
            end.point[0],
        ),
        shared::masked_value(c_value, &masks[2], end.point[0]),
    ];
    let mask_at = additive.evaluate(&end.point).map_err(|_| Error::Shape)?;
    native::absorb_claims(
        &mut transcript,
        b"inner-product-terminal",
        &[masked[0], masked[1], masked[2], mask_at],
    );
    let kappa = native::nonzero_challenge(&mut transcript);
    let (_, forms) = shared::terminal_forms(st, &algebra_root, &additive_root, &end.point, kappa)?;
    let (aggregate, terminal_open) = pcs::prove(
        &[a_state, b_state, c_state, &algebra, &additive_state],
        &forms,
        shared::TERMINAL_CONTEXT,
        &mut transcript,
    )
    .map_err(opening_error)?;
    if aggregate
        != masked[0]
            + kappa * masked[1]
            + kappa * kappa * masked[2]
            + kappa * kappa * kappa * mask_at
    {
        return Err(Error::Terminal);
    }
    Ok((
        Proof {
            algebra: algebra_root,
            additive: additive_root,
            mask_sum,
            mask_sum_open,
            sumcheck,
            masked,
            mask_at,
            terminal_open,
        },
        end.point,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::goldilocks::Goldilocks as B;
    #[test]
    fn folded_masked_inner_product_algebra_matches_terminal() {
        // Algebra-only regression, not a complete PCS proof or ZK experiment.
        for n in [1usize, 3] {
            let e = |a: usize, b: usize| E::new(B::from(a as u64), B::from(b as u64));
            let av: Vec<_> = (0..1usize << n).map(|i| e(i + 2, 3 * i + 5)).collect();
            let bv: Vec<_> = (0..1usize << n).map(|i| e(7 * i + 11, i + 13)).collect();
            let c: E = av.iter().zip(&bv).map(|(a, b)| *a * b).sum();
            let masks: [[E; 3]; 3] = std::array::from_fn(|i| {
                std::array::from_fn(|j| e(17 * i + j + 19, i + 23 * j + 29))
            });
            let additive = AdditiveMask {
                constant: e(31, 37),
                coefficients: (0..n)
                    .map(|i| {
                        (0..=shared::DEGREE)
                            .map(|j| e(41 + i + 3 * j, 43 + 5 * i + j))
                            .collect()
                    })
                    .collect(),
            };
            let mut delta = vec![E::zero(); 1 << n];
            delta[0] = E::one();
            let context = b"masked-inner-product-algebra-test";
            let parameters = Parameters {
                variables: n,
                degree: shared::DEGREE,
            };
            let mut prover_t = crate::transcript::Transcript::new(b"inner-product-algebra");
            let claim = additive.boolean_cube_sum().unwrap();
            let (proof, end) = prove_folded(
                claim,
                parameters,
                context,
                &mut prover_t,
                vec![av.clone(), bv.clone(), delta.clone()],
                &additive,
                |v, x, _| {
                    shared::masked_value(v[0], &masks[0], x)
                        * shared::masked_value(v[1], &masks[1], x)
                        - v[2] * shared::masked_value(c, &masks[2], x)
                },
            )
            .unwrap();
            let verified = zkml_reduction::adamw_native_sumcheck::verify(
                claim,
                parameters,
                context,
                &proof,
                &mut crate::transcript::Transcript::new(b"inner-product-algebra"),
            )
            .unwrap();
            assert_eq!(verified.point, end.point);
            let a = shared::masked_value(
                crate::sumcheck_ext::eval_ext_mle(&av, &end.point),
                &masks[0],
                end.point[0],
            );
            let b = shared::masked_value(
                crate::sumcheck_ext::eval_ext_mle(&bv, &end.point),
                &masks[1],
                end.point[0],
            );
            let cm = shared::masked_value(c, &masks[2], end.point[0]);
            let delta_at: E = end.point.iter().map(|x| E::one() - x).product();
            assert_eq!(
                verified.value,
                a * b - delta_at * cm + additive.evaluate(&end.point).unwrap()
            );
            assert!(
                prove_folded(
                    claim,
                    parameters,
                    context,
                    &mut crate::transcript::Transcript::new(b"inner-product-algebra"),
                    vec![av, bv, delta],
                    &additive,
                    |v, x, _| {
                        shared::masked_value(v[0], &masks[0], x)
                            * shared::masked_value(v[1], &masks[1], x)
                            - v[2] * shared::masked_value(c + E::one(), &masks[2], x)
                    },
                )
                .is_err()
            );
        }
    }
    #[test]
    fn coefficient_partition_preserves_full_extension_values() {
        let coefficients =
            std::array::from_fn(|i| E::new(B::from((i + 1) as u64), B::from((i + 31) as u64)));
        for i in 0..3 {
            let mask = polynomial_coefficients(&coefficients, i);
            assert_eq!(
                mask,
                [
                    coefficients[3 * i],
                    coefficients[3 * i + 1],
                    coefficients[3 * i + 2]
                ]
            );
        }
    }
}
