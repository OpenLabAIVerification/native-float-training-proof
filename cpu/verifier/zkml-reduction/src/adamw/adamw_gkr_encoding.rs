//! Extension-field coefficient encoding for native private GKR arguments.
//!
//! Packs E coefficients into the existing base-field PCS message and supplies
//! equivalent aggregate functionals. This is algebraic encoding only: it adds
//! no arithmetic proof, hiding entropy or lifetime-budget refresh.
use crate::goldilocks::{Goldilocks as B, Goldilocks2 as E};

// Preserve the original admitted base-message size and encoding byte order.
pub const MAX_LIFTED_TABLE_LEN: usize = 1 << 23;
/// E coefficients in one base-field PCS message and one combined functional.
/// Opening the base halves separately discloses more than the intended claim.
pub mod extension_coefficients {
    use super::{B, E, MAX_LIFTED_TABLE_LEN, MaskEncodingError};
    use ark_ff::{One, Zero};
    pub const MAX_EXTENSION_COEFFICIENTS: usize = MAX_LIFTED_TABLE_LEN / 2;
    fn half_len(count: usize, minimum: usize) -> Result<usize, MaskEncodingError> {
        if count == 0 || minimum == 0 || !minimum.is_power_of_two() {
            return Err(MaskEncodingError::LogicalShape);
        }
        if count > MAX_EXTENSION_COEFFICIENTS || minimum > MAX_EXTENSION_COEFFICIENTS {
            return Err(MaskEncodingError::TooLarge);
        }
        Ok(count.next_power_of_two().max(minimum))
    }
    /// `[a_j, a_j+b_j]`, with a high selector bit. Storage padding is zero;
    /// the native PCS hiding pad is additional independent secret randomness.
    pub fn pack(coefficients: &[E], minimum: usize) -> Result<Vec<B>, MaskEncodingError> {
        let n = half_len(coefficients.len(), minimum)?;
        let mut message = vec![B::zero(); 2 * n];
        for (j, c) in coefficients.iter().enumerate() {
            message[j] = c.c0;
            message[n + j] = c.c0 + c.c1;
        }
        Ok(message)
    }
    pub fn linear_weights(functional: &[E], minimum: usize) -> Result<Vec<E>, MaskEncodingError> {
        let n = half_len(functional.len(), minimum)?;
        let u = E::new(B::zero(), B::one());
        let mut weights = vec![E::zero(); 2 * n];
        for (j, lambda) in functional.iter().enumerate() {
            weights[j] = (E::one() - u) * lambda;
            weights[n + j] = u * lambda;
        }
        Ok(weights)
    }
    pub fn tensor_len(degrees: &[usize]) -> Result<usize, MaskEncodingError> {
        if degrees.len() > 23 || degrees.iter().any(|d| *d > 9) {
            return Err(MaskEncodingError::LogicalShape);
        }
        let mut n = 1usize;
        for d in degrees {
            n = n.checked_mul(d + 1).ok_or(MaskEncodingError::TooLarge)?;
            if n > MAX_EXTENSION_COEFFICIENTS {
                return Err(MaskEncodingError::TooLarge);
            }
        }
        Ok(n)
    }
    pub fn evaluation_basis(degrees: &[usize], point: &[E]) -> Result<Vec<E>, MaskEncodingError> {
        tensor_len(degrees)?;
        if degrees.len() != point.len() {
            return Err(MaskEncodingError::PointArity);
        }
        let mut basis = vec![E::one()];
        for (&d, &x) in degrees.iter().zip(point) {
            let old = basis;
            let mut next = Vec::with_capacity(old.len() * (d + 1));
            let mut power = E::one();
            for _ in 0..=d {
                next.extend(old.iter().map(|v| *v * power));
                power *= x;
            }
            basis = next;
        }
        Ok(basis)
    }
    pub fn boolean_cube_sum_basis(degrees: &[usize]) -> Result<Vec<E>, MaskEncodingError> {
        tensor_len(degrees)?;
        let mut basis = vec![E::one()];
        for &d in degrees {
            let old = basis;
            let mut next = Vec::with_capacity(old.len() * (d + 1));
            for exponent in 0..=d {
                let factor = if exponent == 0 {
                    E::from(2u64)
                } else {
                    E::one()
                };
                next.extend(old.iter().map(|v| *v * factor));
            }
            basis = next;
        }
        Ok(basis)
    }
    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::goldilocks::lift;
        fn e(a: u64, b: u64) -> E {
            E::new(B::from(a), B::from(b))
        }
        fn dot(a: &[E], b: &[E]) -> E {
            a.iter().zip(b).map(|(x, y)| *x * y).sum()
        }
        fn packed_dot(a: &[B], b: &[E]) -> E {
            a.iter().zip(b).map(|(x, y)| lift(*x) * y).sum()
        }
        #[test]
        fn mixed_extension_single_functional() {
            let c = [e(2, 3), e(5, 7), e(11, 13)];
            let f = [e(17, 19), e(23, 29), e(31, 37)];
            for n in [1, 8, 4096] {
                let p = pack(&c, n).unwrap();
                let w = linear_weights(&f, n).unwrap();
                assert_eq!(p.len(), 2 * 4usize.max(n));
                assert_eq!(packed_dot(&p, &w), dot(&c, &f));
            }
        }
        #[test]
        fn tensor_and_cube_functionals() {
            let c = [e(2, 3), e(5, 7), e(11, 13), e(17, 19), e(23, 29), e(31, 37)];
            let [x, y] = [e(41, 43), e(47, 53)];
            let f = evaluation_basis(&[2, 1], &[x, y]).unwrap();
            assert_eq!(
                dot(&c, &f),
                c[0] + c[1] * x + c[2] * x * x + y * (c[3] + c[4] * x + c[5] * x * x)
            );
            let brute: [E; 4] = std::array::from_fn(|i| {
                dot(
                    &c,
                    &evaluation_basis(
                        &[2, 1],
                        &[E::from((i & 1) as u64), E::from((i >> 1) as u64)],
                    )
                    .unwrap(),
                )
            });
            assert_eq!(
                dot(&c, &boolean_cube_sum_basis(&[2, 1]).unwrap()),
                brute.into_iter().sum()
            );
        }
        #[test]
        fn bad_shapes_bounded() {
            for n in [0, 3, 6] {
                assert!(pack(&[E::one()], n).is_err());
            }
            assert!(pack(&[], 1).is_err());
            assert!(linear_weights(&[], 1).is_err());
            assert!(tensor_len(&[10]).is_err());
            assert!(tensor_len(&[9; 8]).is_err());
            assert!(evaluation_basis(&[2, 1], &[E::one()]).is_err());
            assert_eq!(evaluation_basis(&[], &[]).unwrap(), vec![E::one()]);
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaskEncodingError {
    LogicalShape,
    PointArity,
    TooLarge,
}
