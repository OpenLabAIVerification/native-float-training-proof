//! Closing terms of a mask block, written from the text (spec 11.6 (c),
//! (e); d0 D13 rows 3 and 4..7). Weight of cell i = e + 2^ne t is g^e X^t.
//! Term form: e bit i uses x_i = g^(2^i), point x_i/(1+x_i), factor 1+x_i;
//! t bits use X and X^2. An e bit with 1 + x_i = 0 splits to the Boolean
//! points b in {0,1} with factor x_i^b (the t bits are never exceptional).
use super::E;
use crate::goldilocks::Goldilocks;
use ark_ff::{Field, One, PrimeField, Zero};

pub const NAME_BLOCK_SIZE: &str = "mask block size off the table";
pub const NAME_BLOCK_EXPANSION: &str = "mask block terms do not expand to the cell weights";

#[cfg(feature = "field_k3")]
pub fn gen_x() -> E {
    crate::goldilocks::Goldilocks3::new(Goldilocks::from(0u64), Goldilocks::from(1u64), Goldilocks::from(0u64))
}
#[cfg(not(feature = "field_k3"))]
pub fn gen_x() -> E {
    crate::goldilocks::Goldilocks2::new(Goldilocks::from(0u64), Goldilocks::from(1u64))
}

/// (ne, ncells) by d': 16 cells (ne 2) for d' <= 3, 32 cells (ne 3) for 4..=7.
pub fn block_shape(dprime: usize) -> Result<(usize, usize), &'static str> {
    match dprime {
        1..=3 => Ok((2, 16)),
        4..=7 => Ok((3, 32)),
        _ => Err(NAME_BLOCK_SIZE),
    }
}

pub type Term = (Vec<E>, E);

fn enc(x: &E) -> [u8; 24] {
    let mut o = [0u8; 24];
    for (i, c) in crate::goldilocks::ext_coords(x).iter().enumerate() {
        o[8 * i..8 * i + 8].copy_from_slice(&c.into_bigint().0[0].to_le_bytes());
    }
    o
}

fn key(t: &Term) -> Vec<u8> {
    let mut k = Vec::new();
    for p in &t.0 {
        k.extend_from_slice(&enc(p));
    }
    k.extend_from_slice(&enc(&t.1));
    k
}

/// The terms of the block at `g`, ascending by the encoded bytes.
pub fn block_terms(g: E, ne: usize) -> Vec<Term> {
    let x = gen_x();
    let mut terms: Vec<Term> = vec![(vec![], E::one())];
    for i in 0..ne {
        let xi = (0..i).fold(g, |a, _| a * a);
        let one_p = E::one() + xi;
        // the inverse is the same for every term of the level: once per level
        let inv_one_p = if one_p.is_zero() { None } else { Some(one_p.inverse().unwrap()) };
        let mut next = Vec::new();
        for (p, c) in &terms {
            match inv_one_p {
                None => {
                    for bit in 0..2u64 {
                        let mut q = p.clone();
                        q.push(crate::goldilocks::lift(Goldilocks::from(bit)));
                        next.push((q, if bit == 0 { *c } else { *c * xi }));
                    }
                }
                Some(inv) => {
                    let mut q = p.clone();
                    q.push(xi * inv);
                    next.push((q, *c * one_p));
                }
            }
        }
        terms = next;
    }
    let x2 = x * x;
    let (o1, o2) = (E::one() + x, E::one() + x2);
    let (t1, t2) = (x * o1.inverse().unwrap(), x2 * o2.inverse().unwrap());
    for (p, c) in terms.iter_mut() {
        p.push(t1);
        p.push(t2);
        *c = *c * o1 * o2;
    }
    terms.sort_by_cached_key(key);
    terms
}

/// Weight of cell i of the block at g, direct: g^e X^t.
pub fn cell_weight(g: E, ne: usize, i: usize) -> E {
    let (e, t) = (i & ((1 << ne) - 1), i >> ne);
    let x = gen_x();
    (0..e).fold(E::one(), |a, _| a * g) * (0..t).fold(E::one(), |a, _| a * x)
}

fn eq_at(p: &[E], i: usize) -> E {
    p.iter().enumerate().fold(E::one(), |a, (b, z)| {
        a * if (i >> b) & 1 == 1 { *z } else { E::one() - *z }
    })
}

/// sum_k coef_k eq(point_k, i) for each cell i: the expansion of the terms.
/// A term whose point has `log2(ncells)` coordinates is expanded as its eq
/// table scaled by the coefficient, built by doubling (1 product per cell);
/// any other term cell by cell, as `eq_at` defines it. The sum per cell is the
/// same field element either way.
pub fn expand(terms: &[Term], ncells: usize) -> Vec<E> {
    let mut out: Vec<E> = (0..ncells).map(|_| E::zero()).collect();
    for (p, c) in terms {
        if ncells.is_power_of_two() && ncells.trailing_zeros() as usize == p.len() {
            let mut v: Vec<E> = vec![*c];
            for z in p {
                let hi: Vec<E> = v.iter().map(|t| *t * *z).collect();
                v.iter_mut().zip(&hi).for_each(|(t, h)| *t -= *h);
                v.extend(hi);
            }
            out.iter_mut().zip(&v).for_each(|(o, t)| *o += *t);
        } else {
            out.iter_mut().enumerate().for_each(|(i, o)| *o += *c * eq_at(p, i));
        }
    }
    out
}

/// Check that `terms` are the closing terms of the block at g (d' class).
pub fn check_block_terms(g: E, dprime: usize, terms: &[Term]) -> Result<usize, &'static str> {
    let (ne, nc) = block_shape(dprime)?;
    if terms.iter().any(|(p, _)| p.len() != ne + 2) {
        return Err(NAME_BLOCK_EXPANSION);
    }
    let w = expand(terms, nc);
    for (i, wi) in w.iter().enumerate() {
        if *wi != cell_weight(g, ne, i) {
            return Err(NAME_BLOCK_EXPANSION);
        }
    }
    Ok(nc)
}

#[cfg(all(test, feature = "field_k3"))]
mod kat;
#[cfg(all(test, feature = "field_k3"))]
mod zkclose_cc25_reader;
