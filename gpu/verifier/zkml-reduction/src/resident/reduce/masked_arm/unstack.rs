//! Un-stack linear claims of a masked FT stack, written from the text
//! (spec 11.9b (a) 4; d0 v3 D14, D20). Per half H in {P, Q}:
//! value = H_masked - public_half - pads; terms = 1 leaf term
//! eq(zeta_tree, t) per private tree (little-endian bits), then 2 mask terms
//! at (X/(1+X), X^2/(1+X^2)) with coef w_j kappa_m (1+X)(1+X^2), w_0 = 1-xi,
//! w_1 = xi; H_masked = H_true + kappa_m (w_0 u_H0 + w_1 u_H1).
use super::block::gen_x;
use super::E;
use ark_ff::{Field, One, Zero};

pub const NAME_UNSTACK: &str = "un-stack claim does not match the masked bottom";
pub const NAME_UNSTACK_TERMS: &str = "un-stack claim terms off the table";

#[derive(Clone)]
pub enum Kind {
    Leaf(usize),
    Mask(usize),
}

#[derive(Clone)]
pub struct Term {
    pub kind: Kind,
    pub point: Vec<E>,
    pub coef: E,
}

#[derive(Clone)]
pub struct HalfClaim {
    pub public_half: E,
    pub pads: E,
    pub value: E,
    pub terms: Vec<Term>,
}

#[derive(Clone)]
pub struct Inst {
    pub kinds: String,
    pub zeta_tree: Vec<E>,
    pub zeta_leaf: Vec<E>,
    pub true_pq: [E; 2],
    pub kids: [E; 4], // a0 a1 b0 b1
    pub kappa_m: E,
    pub u: [E; 4], // u_a0 u_a1 u_b0 u_b1
    pub masked_pq: [E; 2],
    pub halves: [HalfClaim; 2], // P then Q
}

fn eq_bits(z: &[E], t: usize) -> E {
    let mut r = E::one();
    for (i, zi) in z.iter().enumerate() {
        r *= if (t >> i) & 1 == 1 { *zi } else { E::one() - *zi };
    }
    r
}

/// Ok(number of equalities checked). Never Ok(0).
pub fn check_unstack(i: &Inst) -> Result<usize, &'static str> {
    let x = gen_x();
    let one = E::one();
    let cf = (one + x) * (one + x * x);
    let pt = vec![x * (one + x).inverse().ok_or(NAME_UNSTACK)?, x * x * (one + x * x).inverse().ok_or(NAME_UNSTACK)?];
    let [a0, a1, b0, b1] = i.kids;
    let da = a1 - a0;
    let db = b1 - b0;
    if da.is_zero() || db.is_zero() {
        return Err(NAME_UNSTACK);
    }
    let xi = (i.true_pq[0] - a0) * da.inverse().unwrap();
    let mut n = 0;
    if (i.true_pq[1] - b0) * db.inverse().unwrap() != xi {
        return Err(NAME_UNSTACK);
    }
    n += 1;
    let w = [one - xi, xi];
    for h in 0..2 {
        let mrow = if h == 0 { (i.true_pq[0], i.u[0], i.u[1]) } else { (i.true_pq[1], i.u[2], i.u[3]) };
        if i.masked_pq[h] != mrow.0 + i.kappa_m * (w[0] * mrow.1 + w[1] * mrow.2) {
            return Err(NAME_UNSTACK);
        }
        n += 1;
        let c = &i.halves[h];
        if c.value != i.masked_pq[h] - c.public_half - c.pads {
            return Err(NAME_UNSTACK);
        }
        n += 1;
        // private trees: P half has trees with a public denominator ('D')
        let want = if h == 0 { 'D' } else { 'N' };
        let leaves: Vec<usize> = i.kinds.chars().enumerate().filter(|(_, k)| *k == want).map(|(t, _)| t).collect();
        if c.terms.len() != leaves.len() + 2 {
            return Err(NAME_UNSTACK_TERMS);
        }
        for (k, t) in c.terms.iter().enumerate() {
            match (&t.kind, k < leaves.len()) {
                (Kind::Leaf(tr), true) => {
                    if *tr != leaves[k] || t.point != i.zeta_leaf || t.coef != eq_bits(&i.zeta_tree, *tr) {
                        return Err(NAME_UNSTACK);
                    }
                }
                (Kind::Mask(j), false) => {
                    if *j != k - leaves.len() || t.point != pt || t.coef != w[*j] * i.kappa_m * cf {
                        return Err(NAME_UNSTACK);
                    }
                }
                _ => return Err(NAME_UNSTACK_TERMS),
            }
            n += 1;
        }
    }
    Ok(n)
}

#[cfg(all(test, feature = "field_k3"))]
mod kat;
