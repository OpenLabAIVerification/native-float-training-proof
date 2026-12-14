//! `mlp.h` form B1 at statement version 4 (v1.4.4: RSND/p_b1_hpay.txt
//! rev 2, rows B1-T1 to B1-T16; the spec of record v1.4.3 has none of it).
//!
//! * [`screen_hfrac_range`]: the 3 P1 ledger screens (new site
//!   `MlpHFracOrder`).
//! * [`verify_b1_ds`]: the 11 B1 terms of the `mlp.h` cast DS in round form
//!   (b) (`s(1)` dropped), so the round-sum check is implicit and the first
//!   refusal of a false term is the final check (`CastFinal`). The cast's own
//!   `delta_t` terms are not in this slice.

use super::field::{ChallengeField, eq_eval, interp_at};
use super::fs::{FsChain, absorb_ext};
use super::site::{self, Site, check, reject};
use super::tags::{CAST_HB1, SC_CH, SC_FINALS, SC_ROUND};
use ark_ff::{Field, One, Zero};

/// `F` and `F_lo` live in `[10, 53]` (spec 10.18 (c2)).
pub const FRAC_MIN: u32 = 10;
pub const FRAC_MAX: u32 = 53;
/// Goldilocks modulus `p`.
pub const P_GOLDILOCKS: u128 = 0xFFFF_FFFF_0000_0001;
/// The exact wrap line `p - (2^62 - 1)` of the `mlp.out` field sum.
pub const WRAP_LINE: u128 = P_GOLDILOCKS - ((1u128 << 62) - 1);
/// Public statement constant of form B1 at frac 9 (M-FS4): the registered
/// bound on `A_down = max_j sum_k |W_down[j,k]|`, in the statement digest.
pub const A_CAP_B1: u64 = 1 << 27;

/// M-FS3: true when `448 * 2^(9 + delta) * a_cap < p - (2^62 - 1)`; an
/// overflow of the product reads as not below.
pub fn mlp_out_sum_below_wrap(delta: u32, a_cap: u64) -> bool {
    let t = 9u32.checked_add(delta).and_then(|s| 1u128.checked_shl(s)).and_then(|x| x.checked_mul(448)).and_then(|x| x.checked_mul(a_cap as u128));
    t.is_some_and(below_wrap_line)
}

/// The strict compare: a product equal to the line is refused.
pub fn below_wrap_line(v: u128) -> bool {
    v < WRAP_LINE
}
/// The B1 terms of 11.3 (e5): `lambda_1 .. lambda_11`.
pub const N_TERMS: usize = 11;
/// Values per round message in form (b) at degree 3: `s(0), s(2), s(3)`.
pub const B1_MSG: usize = 3;
/// Atoms at the final: `OH`, `w`, then `sig, v, t, l0, l1, l2, P_hi, P_lo`.
pub const N_ATOMS: usize = 10;

/// P1 ledger screens of form B1 (11.3 (e1)), after P1 and before the first
/// P2 event, each by its name.
pub fn screen_hfrac_range(f_lo: u32, f: u32) -> Option<()> {
    screen_hfrac_range_cap(f_lo, f, site::a_cap_b1())
}

/// [`screen_hfrac_range`] with the registered `A_cap` named by the caller.
pub fn screen_hfrac_range_cap(f_lo: u32, f: u32, a_cap: u64) -> Option<()> {
    check(Site::MlpHBlockFrac, f_lo >= FRAC_MIN)?;
    check(Site::MlpHFracF, (FRAC_MIN..=FRAC_MAX).contains(&f))?;
    check(Site::MlpHFracOrder, f_lo <= f)?;
    // inverted range: no spread, refused here when MlpHFracOrder is off
    check(Site::MlpHSpread, f.checked_sub(f_lo).is_some_and(|d| mlp_out_sum_below_wrap(d, a_cap)))
}

/// The statement of the DS: public values only.
pub struct B1Stmt<C> {
    /// Cell variables (block size `2^n_c`).
    pub n_c: usize,
    /// `zeta_R(n_h)`, `n_h = n_c + n_b` coordinates.
    pub zeta: Vec<C>,
    pub f: u32,
    pub f_lo: u32,
}

/// What the proof sends: rounds (`n_h` messages of [`B1_MSG`] values) and
/// the finals in the order of [`N_ATOMS`].
#[derive(Clone, Debug)]
pub struct B1DsProof<C> {
    pub rounds: Vec<Vec<C>>,
    pub finals: Vec<C>,
}

pub fn pow2<C: ChallengeField>(n: u32) -> C {
    (0..n).fold(C::one(), |a, _| a + a)
}

/// The 11 squeezes of `cast/hb1`, each its own squeeze. A term-level mutant
/// (tests) takes 1 of them as 0 after the squeeze, so the transcript stays.
pub fn squeeze_lambdas<C: ChallengeField, F: FsChain>(ch: &mut F) -> [C; N_TERMS] {
    let mut l = [C::zero(); N_TERMS];
    for x in l.iter_mut() {
        *x = C::challenge(ch, CAST_HB1);
    }
    let off = site::b1_term_off() as usize;
    if (1..=N_TERMS).contains(&off) {
        l[off - 1] = C::zero();
    }
    l
}

/// The claimed sum: `lambda_8 + lambda_9 2^F + lambda_10 + lambda_11 2^F_lo`.
pub fn claim_of<C: ChallengeField>(l: &[C; N_TERMS], f: u32, f_lo: u32) -> C {
    l[7] + l[8] * pow2::<C>(f) + l[9] + l[10] * pow2::<C>(f_lo)
}

/// The summand `G` at 1 point from `e1 = eq(zeta, x)`, `e2 = eq(zeta_hi,
/// x_hi)` and the atom values `a` (`c = 2^-n_c`).
pub fn summand<C: ChallengeField>(l: &[C; N_TERMS], c: C, e1: C, e2: C, a: &[C]) -> C {
    let (oh, w, sig, v, t) = (a[0], a[1], a[2], a[3], a[4]);
    let (l0, l1, l2, ph, pl) = (a[5], a[6], a[7], a[8], a[9]);
    let one = C::one();
    let two = one + one;
    let (k24, k48) = (pow2::<C>(24), pow2::<C>(48));
    let k224 = C::from_base(super::field::B::from(224u64));
    let z5 = (one - two * sig) * v - k224 * t - one - l0 - k24 * l1 - k48 * l2;
    e1 * l[0] * oh * (oh - one)
        + e2 * (l[1] * (oh - c)
            + l[2] * (oh * w - c * v)
            + c * (l[3] * sig * (sig - one) + l[4] * z5 + l[5] * ph * (ph - one) + l[6] * pl * (pl - one)))
        + c * (l[7] * ph + l[8] * ph * t + l[9] * pl + l[10] * pl * t)
}

/// `2^-n_c`.
pub fn c_of<C: ChallengeField>(n_c: usize) -> Option<C> {
    match super::field::inv_pow2_base(n_c as u64) {
        Some(b) => Some(C::from_base(b)),
        None => pow2::<C>(n_c as u32).inverse(),
    }
}

/// `n` rounds of degree 3 in form (b): each message is `s(0), s(2), s(3)`,
/// `s(1)` comes from the running claim, so there is no round-sum check.
pub fn verify_rounds_b<C: ChallengeField, F: FsChain>(
    claim: C,
    n: usize,
    rounds: &[Vec<C>],
    ch: &mut F,
) -> Option<(Vec<C>, C)> {
    if rounds.len() != n || rounds.iter().any(|r| r.len() != B1_MSG) {
        return reject(Site::ProofShape);
    }
    let mut expected = claim;
    let mut rho = Vec::with_capacity(n);
    for rp in rounds {
        absorb_ext(ch, SC_ROUND, rp);
        let evals = [rp[0], expected - rp[0], rp[1], rp[2]];
        let r = C::challenge(ch, SC_CH);
        expected = interp_at(&evals, r)?;
        rho.push(r);
    }
    Some((rho, expected))
}

/// `POW~(z) = 2^F_lo prod_{k<8} (1 - z_(8+k) + z_(8+k) 2^(2^k))` over the 16
/// table variables (spec 11.3 (e2)); `None` on another arity.
pub fn pow_mle<C: ChallengeField>(f_lo: u32, z: &[C]) -> Option<C> {
    if z.len() != 16 {
        return None;
    }
    let mut acc = pow2::<C>(f_lo);
    for k in 0..8 {
        let zk = z[8 + k];
        acc *= C::one() - zk + zk * pow2::<C>(1 << k);
    }
    Some(acc)
}

/// The 3 limb widths of `l0, l1, l2` (spec 11.3 (e4) RG).
pub const LIMB_W: [u32; 3] = [24, 24, 14];

/// The DS of the 11 B1 terms in form (b), up to and including the final
/// check. The finals are the openings the caller binds elsewhere.
pub fn verify_b1_ds<C: ChallengeField, F: FsChain>(
    st: &B1Stmt<C>,
    pr: &B1DsProof<C>,
    ch: &mut F,
) -> Option<()> {
    let n_h = st.zeta.len();
    if st.n_c > n_h
        || pr.rounds.len() != n_h
        || pr.rounds.iter().any(|r| r.len() != B1_MSG)
        || pr.finals.len() != N_ATOMS
    {
        return reject(Site::ProofShape);
    }
    screen_hfrac_range(st.f_lo, st.f)?;
    let lam = squeeze_lambdas::<C, F>(ch);
    let (rho, expected) = verify_rounds_b(claim_of(&lam, st.f, st.f_lo), n_h, &pr.rounds, ch)?;
    absorb_ext(ch, SC_FINALS, &pr.finals);
    let c = c_of::<C>(st.n_c)?;
    let e1 = eq_eval(&st.zeta, &rho)?;
    let e2 = eq_eval(&st.zeta[st.n_c..], &rho[st.n_c..])?;
    check(Site::CastFinal, summand(&lam, c, e1, e2, &pr.finals) == expected)
}

#[cfg(test)]
mod tests;
