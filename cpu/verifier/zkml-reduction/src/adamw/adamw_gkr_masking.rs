//! Utility-only masking and functional construction for native GKR arguments.
//! This module has no arithmetic circuit, constraint matrix or R1CS dependency.
use crate::adamw_native_private_pcs::{self as pcs, Functional, Root};
use crate::goldilocks::{Goldilocks as B, Goldilocks2 as E, challenge_goldilocks2};
use crate::transcript::Transcript;
use ark_ff::{One, Zero};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Shape,
    Commitment,
    Opening,
}
pub fn z(x: E) -> E {
    x * (x - E::one())
}
pub fn nonzero_challenge(t: &mut Transcript) -> E {
    loop {
        let x = challenge_goldilocks2(t);
        if !x.is_zero() {
            return x;
        }
    }
}
pub fn mle_form(root: &Root, point: &[E], scale: E) -> Result<Functional, Error> {
    if point.len() > root.variables {
        return Err(Error::Shape);
    }
    let mut p = point.to_vec();
    p.resize(root.variables, E::zero());
    let mut f = pcs::mle_functional(root, &p).map_err(|_| Error::Opening)?;
    for v in &mut f.column {
        *v *= scale;
    }
    Ok(f)
}
/// Functional for the extension coefficient encoding [a ; a+b]. Only the
/// canonical minimum two-row geometry is accepted; no silent re-layout.
pub fn coefficient_form(root: &Root, weights: &[E]) -> Result<Functional, Error> {
    let (rows, columns, _, _) = pcs::geometry(root).map_err(|_| Error::Commitment)?;
    if rows != 2
        || columns != 1 << (pcs::MIN_VARIABLES - 1)
        || weights.is_empty()
        || weights.len() > columns
    {
        return Err(Error::Shape);
    }
    let u = E::new(B::zero(), B::one());
    let mut column = weights.to_vec();
    column.resize(columns, E::zero());
    Ok(Functional {
        row: vec![E::one() - u, u],
        column,
    })
}
/// Global constant followed by each variable's ascending powers 0..degree.
/// None evaluates the exact Boolean-cube sum of those basis functions.
pub fn additive_basis(n: usize, degree: usize, p: Option<&[E]>) -> Result<Vec<E>, Error> {
    if n == 0 || n > 23 || degree > 9 || p.is_some_and(|r| r.len() != n) {
        return Err(Error::Shape);
    }
    let count = E::from(1u64 << n);
    let mut out = vec![if p.is_some() { E::one() } else { count }];
    for i in 0..n {
        let mut power = E::one();
        for k in 0..=degree {
            out.push(match p {
                Some(_) => power,
                None => {
                    if k == 0 {
                        count
                    } else {
                        E::from(1u64 << (n - 1))
                    }
                }
            });
            if let Some(r) = p {
                power *= r[i];
            }
        }
    }
    Ok(out)
}
pub fn absorb_claims(t: &mut Transcript, label: &[u8], claims: &[E]) {
    t.absorb_bytes(&(label.len() as u64).to_le_bytes());
    t.absorb_bytes(label);
    t.absorb_bytes(&(claims.len() as u64).to_le_bytes());
    t.absorb_ext_slice(claims);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn boolean_mask_and_basis_sums() {
        assert!(z(E::zero()).is_zero());
        assert!(z(E::one()).is_zero());
        let sum = additive_basis(2, 2, None).unwrap();
        let mut expected = vec![E::zero(); sum.len()];
        for x in 0..4 {
            let p = [E::from((x & 1) as u64), E::from((x >> 1) as u64)];
            for (a, b) in expected
                .iter_mut()
                .zip(additive_basis(2, 2, Some(&p)).unwrap())
            {
                *a += b;
            }
        }
        assert_eq!(sum, expected);
    }
}
