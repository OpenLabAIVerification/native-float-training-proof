//! The `mlp.h` cast DS at statement version 4, form B1 (spec v1.4.4 1.6.4
//! C3 with 11.3 (e5)): the cast terms `sum_t delta_t ell_t` and the 11 B1
//! terms in 1 sum-check of degree 3, round form (b) (`s(1)` not sent). It
//! composes D2's pieces (`b1::summand`, `claim_of`, `squeeze_lambdas`, the
//! screens; `cast_exact::legs_of`, `limbs_of`) and adds no term of its own.

use crate::fasr_next::b1::{self, B1_MSG};
use crate::fasr_next::cast_exact::{legs_of, limbs_of};
use crate::fasr_next::cast_table::r_bits;
use crate::fasr_next::field::{eq_eval, interp_at, ChallengeField};
use crate::fasr_next::fs::{absorb_ext, challenges, FsChain};
use crate::fasr_next::mlph::ocp_nonsat;
use crate::fasr_next::range::{limb_widths, RT};
use crate::fasr_next::site::{check, reject, Site};
use crate::fasr_next::tags::{CAST_BATCH, SC_CH, SC_FINALS, SC_ROUND};

/// Final atoms (lead ruling 9 Nov, v1.4.5 errata 6 and 7): `OH, w, L, H`,
/// the committed limbs of `g1`, then of `g2`, then the 8 block columns.
pub const HEAD_ATOMS: [&str; 4] = ["OH", "w", "L", "H"];
pub const BLOCK_ATOMS: [&str; 8] = ["sig", "v", "t", "l0", "l1", "l2", "P_hi", "P_lo"];

/// Limbs per leg at frac `F` (1.6.5: `R = F + 6`, limbs of `RT` bits).
pub fn limbs_per_leg(f: u32) -> usize {
    limb_widths(r_bits(&ocp_nonsat(f)), RT).len()
}

/// Final atoms at frac `F`.
pub fn n_finals(f: u32) -> usize {
    HEAD_ATOMS.len() + 2 * (limbs_per_leg(f) - 1) + BLOCK_ATOMS.len()
}

/// Public inputs: `zeta = zeta_R(n_h)`, `F`, `F_lo` (P1 rows) and the
/// `2k` range-tree values `lambda_t` (1.6.4 C2), `g1` limbs first.
pub struct MlphV4Stmt<C> {
    pub n_c: usize,
    pub zeta: Vec<C>,
    pub f: u32,
    pub f_lo: u32,
    pub lambda_t: Vec<C>,
}

pub struct MlphV4Proof<C> {
    pub rounds: Vec<Vec<C>>,
    pub finals: Vec<C>,
}

/// The DS point and the finals the callers turn into claims (C6 on `h`,
/// the main and `Y1` claims of 11.3 (e6)).
pub struct MlphV4Out<C> {
    pub rho: Vec<C>,
    pub finals: Vec<C>,
}

/// C3 at the version-4 `mlp.h` instance, from `cast/batch` on: `2k`
/// squeezes `cast/batch`, 11 `cast/hb1`, the rounds, `sc/finals`, the
/// final check (`CastFinal`).
pub fn verify_mlph_v4_ds<C: ChallengeField, F: FsChain>(
    st: &MlphV4Stmt<C>,
    pr: &MlphV4Proof<C>,
    ch: &mut F,
) -> Option<MlphV4Out<C>> {
    let n_h = st.zeta.len();
    b1::screen_hfrac_range(st.f_lo, st.f)?;
    let k = limbs_per_leg(st.f);
    if st.n_c > n_h || st.lambda_t.len() != 2 * k {
        return reject(Site::Statement);
    }
    if pr.rounds.len() != n_h || pr.rounds.iter().any(|r| r.len() != B1_MSG) || pr.finals.len() != n_finals(st.f) {
        return reject(Site::ProofShape);
    }
    let delta: Vec<C> = challenges(ch, CAST_BATCH, 2 * k);
    let lam = b1::squeeze_lambdas::<C, F>(ch);
    let cast_claim = delta.iter().zip(&st.lambda_t).fold(C::zero(), |a, (d, l)| a + *d * *l);
    let mut expected = cast_claim + b1::claim_of(&lam, st.f, st.f_lo);
    let mut rho = Vec::with_capacity(n_h);
    for rp in &pr.rounds {
        absorb_ext(ch, SC_ROUND, rp);
        let evals = [rp[0], expected - rp[0], rp[1], rp[2]];
        let r = C::challenge(ch, SC_CH);
        expected = interp_at(&evals, r)?;
        rho.push(r);
    }
    absorb_ext(ch, SC_FINALS, &pr.finals);
    let a = &pr.finals;
    let (oh, w, l, h) = (a[0], a[1], a[2], a[3]);
    let gs = legs_of(false, w, l, h, C::zero(), C::zero());
    let c1 = HEAD_ATOMS.len();
    let mut ells = limbs_of(gs[0], &a[c1..c1 + k - 1], RT);
    ells.extend(limbs_of(gs[1], &a[c1 + k - 1..c1 + 2 * (k - 1)], RT));
    let blk = &a[c1 + 2 * (k - 1)..];
    let b1a: Vec<C> = [oh, w].into_iter().chain(blk.iter().copied()).collect();
    let e1 = eq_eval(&st.zeta, &rho)?;
    let e2 = eq_eval(&st.zeta[st.n_c..], &rho[st.n_c..])?;
    let c = b1::c_of::<C>(st.n_c)?;
    let cast = delta.iter().zip(&ells).fold(C::zero(), |acc, (d, e)| acc + *d * *e);
    check(Site::CastFinal, b1::summand(&lam, c, e1, e2, &b1a) + e1 * cast == expected)?;
    Some(MlphV4Out { rho, finals: pr.finals.clone() })
}
