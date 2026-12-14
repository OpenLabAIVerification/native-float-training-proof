//! MV2 (ZB-07): masked sum-check core for the port units, from d0 D23/D24
//! and spec 11.6 (d) M1..M5. Written from text; no prover code read.
//! Wire order per unit: mu_t, eps, k rounds (form (b), d'_j values), finals.
//! The closing is returned as `sigma`: the residual the caller claims as
//! 1 linear claim in the home opening (MC-3, MC-4, D20).
use crate::goldilocks::{lift, Goldilocks};
use ark_ff::{Field, One, Zero};

type E = crate::goldilocks::Ext;

pub const NAME_NO_MU_T: &str = "masked port unit without mu_t";
pub const NAME_BOOLEAN_T: &str = "masked final at a Boolean coordinate";
pub const NAME_LEN_OFF_TABLE: &str = "masked round length off the table";
pub const NAME_UNMASKED: &str = "unmasked sum-check in a masked statement";
pub const NAME_CLEAR_FINAL: &str = "clear final in a masked unit";
pub const NAME_T_NOT_FRESH: &str = "masked coordinate not a fresh challenge";
pub const NAME_ROUND_COUNT: &str = "masked unit round count";
pub const NAME_SHARED_T: &str = "masked groups of a unit share a coordinate";
pub const NAME_FINAL_RELATION: &str = "masked unit final relation";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaskRefusal {
    NoMuT,
    BooleanT,
    LenOffTable,
    Unmasked,
    ClearFinal,
    TNotFresh,
    RoundCount,
    FinalRelation,
    SharedT,
}

impl MaskRefusal {
    pub fn name(self) -> &'static str {
        match self {
            Self::NoMuT => NAME_NO_MU_T,
            Self::BooleanT => NAME_BOOLEAN_T,
            Self::LenOffTable => NAME_LEN_OFF_TABLE,
            Self::Unmasked => NAME_UNMASKED,
            Self::ClearFinal => NAME_CLEAR_FINAL,
            Self::TNotFresh => NAME_T_NOT_FRESH,
            Self::RoundCount => NAME_ROUND_COUNT,
            Self::FinalRelation => NAME_FINAL_RELATION,
            Self::SharedT => NAME_SHARED_T,
        }
    }
}

/// Transcript events of D23 (2) to (4). Framing (E-11 TView) is OWED.
pub trait MaskFs {
    fn absorb_mu_t(&mut self, mu_t: E);
    fn squeeze_eps(&mut self) -> E;
    fn absorb_round(&mut self, vals: &[E]);
    fn squeeze_round(&mut self) -> E;
}

/// What the prover sends for one masked unit (D23 (2), (4), (5)).
pub struct MaskedUnit<'a> {
    pub mu_t: Option<E>,
    pub rounds: &'a [Vec<E>],
    pub finals: &'a [E],
}

pub struct MaskedOut {
    pub eps: E,
    pub point: Vec<E>,
    /// v = h_k(g_k) (M4).
    pub v: E,
    /// v - eps * Phi(point, finals): the claim on the mask sub-slots (M5 c1).
    pub sigma: E,
    /// kappa(g_t_i) per masked atom (D10 v3 atom order): the c_claim of the
    /// scalar group of that atom (D14).
    pub kappas: Vec<E>,
    /// Number of round and relation checks run (R-295 count).
    pub checked: usize,
}

pub fn kappa(y: E) -> E {
    y * (E::one() - y)
}

/// Lagrange interpolation of the values at nodes 0..=d at `r`.
pub fn interp_nodes(vals: &[E], r: E) -> E {
    let n = vals.len();
    if n > 32 {
        return interp_nodes_ref(vals, r);
    }
    // The denominators are integers: their inverses are cached base elements (`lagrange_inv`), and
    // `r - j` is formed once per node. The same field element as `interp_nodes_ref`.
    let inv = crate::fasr_next::field::lagrange_inv(n);
    let rj: Vec<E> = (0..n).map(|j| r - lift(Goldilocks::from(j as u64))).collect();
    let mut acc = E::zero();
    for i in 0..n {
        let mut num = E::one();
        for (j, x) in rj.iter().enumerate() {
            if j != i {
                num = crate::goldilocks::ext_mul(&num, x);
            }
        }
        acc += crate::goldilocks::ext_mul_base(&crate::goldilocks::ext_mul(&vals[i], &num), &inv[i]);
    }
    acc
}

/// The reference form of [`interp_nodes`] (one extension inverse per node); the fallback above 32 nodes.
pub fn interp_nodes_ref(vals: &[E], r: E) -> E {
    let n = vals.len();
    let node = |i: usize| lift(Goldilocks::from(i as u64));
    let mut acc = E::zero();
    for i in 0..n {
        let mut num = E::one();
        let mut den = E::one();
        for j in 0..n {
            if j != i {
                num *= r - node(j);
                den *= node(i) - node(j);
            }
        }
        acc += vals[i] * num * den.inverse().expect("distinct integer nodes");
    }
    acc
}

/// Site gate: a masked statement refuses a sum-check with no mu_t.
pub fn require_masked(masked_statement: bool, mu_t: Option<E>) -> Result<E, MaskRefusal> {
    match (masked_statement, mu_t) {
        (true, Some(m)) => Ok(m),
        (true, None) => Err(MaskRefusal::NoMuT),
        (false, Some(_)) => Err(MaskRefusal::Unmasked),
        (false, None) => Err(MaskRefusal::Unmasked),
    }
}

/// Verify one masked unit. `degs[j]` = d'_j (D10); `ts` = the raised rounds, 1 per GROUP (D10 v4: the atoms of 1
/// group share t, e.g. FT p and q, E-1 scalars of 1 atom; groups differ);
/// `phi` = the public final relation on the
/// masked finals (the unit's own, e.g. eq * A_a * A_b).
pub fn verify_masked_unit<F: MaskFs>(
    fs: &mut F,
    claim: E,
    degs: &[usize],
    ts: &[usize],
    unit: &MaskedUnit,
    phi: impl Fn(&[E], &[E]) -> E,
) -> Result<MaskedOut, MaskRefusal> {
    let mu_t = unit.mu_t.ok_or(MaskRefusal::NoMuT)?;
    if unit.rounds.len() != degs.len() || ts.iter().any(|&t| t >= degs.len()) {
        return Err(MaskRefusal::RoundCount);
    }
    if (0..ts.len()).any(|i| ts[..i].contains(&ts[i])) {
        return Err(MaskRefusal::SharedT);
    }
    fs.absorb_mu_t(mu_t);
    let eps = fs.squeeze_eps();
    let mut expected = eps * claim + mu_t;
    let mut point = Vec::with_capacity(degs.len());
    let mut checked = 0usize;
    for (msg, &d) in unit.rounds.iter().zip(degs) {
        if msg.len() != d || d == 0 {
            return Err(MaskRefusal::LenOffTable);
        }
        // form (b): s(0), s(2), .., s(d) sent; s(1) from the running claim.
        let mut evals = Vec::with_capacity(d + 1);
        evals.push(msg[0]);
        evals.push(expected - msg[0]);
        evals.extend_from_slice(&msg[1..]);
        fs.absorb_round(msg);
        let r = fs.squeeze_round();
        expected = interp_nodes(&evals, r);
        point.push(r);
        checked += 1;
    }
    let kappas: Vec<E> = ts.iter().map(|&t| kappa(point[t])).collect();
    if kappas.iter().any(|k| k.is_zero()) {
        return Err(MaskRefusal::BooleanT);
    }
    let sigma = expected - eps * phi(&point, unit.finals);
    checked += 1;
    Ok(MaskedOut { eps, point, v: expected, sigma, kappas, checked })
}

pub mod block;
pub mod unstack;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod interp_nodes_tests {
    use super::*;
    use ark_ff::UniformRand;
    use ark_std::rand::SeedableRng;

    /// The cached-inverse form equals the per-node-inverse reference, for 0..=33 nodes (33 takes the fallback).
    #[test]
    fn interp_nodes_equals_the_reference() {
        let mut rng = ark_std::rand::rngs::StdRng::seed_from_u64(0x6C47);
        for n in 0..=33usize {
            for _ in 0..4 {
                let vals: Vec<E> = (0..n).map(|_| E::rand(&mut rng)).collect();
                let r = E::rand(&mut rng);
                assert_eq!(interp_nodes(&vals, r), interp_nodes_ref(&vals, r), "n={n}");
            }
            // r on a node
            let vals: Vec<E> = (0..n).map(|_| E::rand(&mut rng)).collect();
            for j in 0..n {
                let r = lift(Goldilocks::from(j as u64));
                assert_eq!(interp_nodes(&vals, r), interp_nodes_ref(&vals, r));
                assert_eq!(interp_nodes(&vals, r), vals[j]);
            }
        }
    }
}
