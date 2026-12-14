//! FT: batched fraction-tree GKR, verifier side (spec v1.2.1 1.5.3).
//!
//! Children `(p0, q0, p1, q1)` = `p(0,y), q(0,y), p(1,y), q(1,y)`; the layer
//! challenge `xi_j` becomes variable 0 of the next point.

use super::field::{ChallengeField, eq_eval};
use super::fs::{FsChain, absorb_ext};
use super::site::{Site, check, reject};
use super::sumcheck::verify_rounds;
use super::tags::{FT_BATCH, FT_CHILDREN, FT_LAYER, FT_ROOTS};

/// Layer degree: `eq * p * q`.
pub const FT_DEGREE: usize = 3;

#[derive(Clone, Debug)]
pub struct FtLayer<C> {
    pub rounds: Vec<Vec<C>>,
    pub children: Vec<[C; 4]>,
}

#[derive(Clone, Debug)]
pub struct FtBatchProof<C> {
    /// `(P_t, Q_t)` per tree in B-1 order.
    pub roots: Vec<[C; 2]>,
    /// Layer `j = 0 .. depth - 1`, root first.
    pub layers: Vec<FtLayer<C>>,
}

/// The end point `zeta` and the leaf claims `(p_t~(zeta), q_t~(zeta))`.
#[derive(Clone, Debug)]
pub struct FtOut<C> {
    pub zeta: Vec<C>,
    pub leaves: Vec<[C; 2]>,
}

pub fn verify_ft_batch<C: ChallengeField, F: FsChain>(
    n_trees: usize,
    depth: usize,
    pr: &FtBatchProof<C>,
    ch: &mut F,
) -> Option<FtOut<C>> {
    if n_trees == 0
        || pr.roots.len() != n_trees
        || pr.layers.len() != depth
        || pr.layers.iter().any(|l| l.children.len() != n_trees)
    {
        return reject(Site::ProofShape);
    }
    let flat: Vec<C> = pr.roots.iter().flat_map(|r| r.iter().copied()).collect();
    absorb_ext(ch, FT_ROOTS, &flat);
    check(Site::FtRootZero, pr.roots.iter().all(|r| !r[1].is_zero()))?;
    let mut cur: Vec<[C; 2]> = pr.roots.clone();
    let mut z: Vec<C> = Vec::new();
    for (j, layer) in pr.layers.iter().enumerate() {
        let eta: Vec<[C; 2]> = (0..n_trees)
            .map(|_| [C::challenge(ch, FT_BATCH), C::challenge(ch, FT_BATCH)])
            .collect();
        let claim = cur
            .iter()
            .zip(&eta)
            .fold(C::zero(), |a, (pq, e)| a + e[0] * pq[0] + e[1] * pq[1]);
        let (y, fin) = verify_rounds(claim, j, FT_DEGREE, &layer.rounds, ch)?;
        let flat: Vec<C> = layer
            .children
            .iter()
            .flat_map(|c| c.iter().copied())
            .collect();
        absorb_ext(ch, FT_CHILDREN, &flat);
        let sum = layer
            .children
            .iter()
            .zip(&eta)
            .fold(C::zero(), |a, (c, e)| {
                let [p0, q0, p1, q1] = *c;
                a + e[0] * (p0 * q1 + p1 * q0) + e[1] * (q0 * q1)
            });
        check(Site::FtLayerRelation, fin == eq_eval(&z, &y)? * sum)?;
        let xi = C::challenge(ch, FT_LAYER);
        for (pq, c) in cur.iter_mut().zip(&layer.children) {
            let [p0, q0, p1, q1] = *c;
            *pq = [p0 + xi * (p1 - p0), q0 + xi * (q1 - q0)];
        }
        let mut zn = Vec::with_capacity(j + 1);
        zn.push(xi);
        zn.extend_from_slice(&y);
        z = zn;
    }
    Some(FtOut {
        zeta: z,
        leaves: cur,
    })
}

pub use masked::{
    FtmClaim, FtmDeepOut, FtmGeom, FtmLayer, FtmRefusal, MaskShift, ftm_degs, ftm_first_round, verify_ft_masked,
};

/// Masked FT deep layers, Form (b) (K-C2 design 5.1 and 5.2 item 2). Layer
/// `j` of `n` variables is 1 masked unit (degrees `[3; n - 1] ++ [5]`, the
/// last round raised); its children are `V(r) + kappa(r_(n-1)) u_h` with
/// `u_h` the R-F group `(level, h)`, `h = p0, p1, q0, q1`. The incoming claim
/// carries a [`MaskShift`] on the groups above; the prover spreads it as
/// `2^-n shift` over the cube, so each layer closes in 1 linear claim on the
/// slot: `sum_i s_i(r_i) + eps 2^-n shift = sigma`. No clear value is read.
pub mod masked {
    use super::super::field::{B, ChallengeField, inv_pow2_base};
    use super::super::fs::{FsChain, Tag, absorb_ext};
    use super::super::msc::{LinClaim, LinTerm};
    use super::super::tags::{MSC_EPS, MSC_MU_T, SC_CH, SC_ROUND};
    use crate::goldilocks::Ext as E;
    use crate::resident::reduce::masked_arm::{self as marm, MaskFs, MaskedOut, MaskedUnit};
    use crate::resident::reduce::masked_port::round_block;
    use ark_ff::{One, Zero};

    pub const FTM_LAM: Tag = Tag::new(b"ftm/lam");
    pub const FTM_CHILDREN: Tag = Tag::new(b"ftm/children");
    pub const FTM_XI: Tag = Tag::new(b"ftm/xi");

    pub const NAME_FTM_FIELD: &str = "masked FT outside GF(p^3)";
    pub const NAME_FTM_SHAPE: &str = "masked FT proof shape";
    pub const NAME_FTM_UNIT: &str = "masked FT layer unit";
    pub const NAME_FTM_CLOSING: &str = "masked FT closing terms";
    pub const NAME_FTM_GEOM: &str = "masked FT slot geometry";
    pub const NAME_FTM_COIN: &str = "masked FT challenge at a degenerate value";

    /// Round degree of a deep layer, `eq * p * q`, and of its raised last round.
    pub const FTM_DEG: usize = 3;
    pub const FTM_DEG_RAISED: usize = 5;
    /// Cells per R-B round frame, per R-F level frame, per R-F group.
    pub const FTM_ROUND_FRAME: u64 = 32;
    pub const FTM_LEVEL_CELLS: u64 = 16;
    pub const FTM_GROUP_CELLS: u64 = 4;
    /// R-C cells per stack bit position (c and d, 3 coordinates each), then 2 home groups.
    pub const FTM_RC_UNIT_CELLS: u64 = 6;
    pub const FTM_RC_HOMES: u64 = 2;
    /// Variables of a stacked FT, at most.
    pub const FTM_MAX_VARS: usize = 40;

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct FtmRefusal {
        pub name: &'static str,
        pub why: String,
    }

    pub(crate) fn refuse<T>(name: &'static str, why: impl Into<String>) -> Result<T, FtmRefusal> {
        Err(FtmRefusal { name, why: why.into() })
    }

    /// Refuses a zero challenge `x` (a zero `eps` or `lam` drops a term).
    pub(crate) fn nonzero(x: E, what: &str) -> Result<E, FtmRefusal> {
        if x.is_zero() { refuse(NAME_FTM_COIN, format!("{what} = 0")) } else { Ok(x) }
    }

    /// Cells of the arm. On `oracle`: R-B round frame 0 at `rb`, R-F level
    /// frame 0 at `rf` (the layouts of `k_msc_scatter`, `k_ftsc_scatter`). On
    /// `rc_oracle` (`O_tail` in K-C2 design 5.3 (a), or `oracle`): the R-C
    /// frame at `rc`, `6 * 2^k` blind cells (`k_ftbl_scatter`), then the home
    /// groups of the level A `d` atom and the level B `c` atom.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct FtmGeom {
        pub oracle: u32,
        pub rb: u64,
        pub rf: u64,
        pub rc_oracle: u32,
        pub rc: u64,
    }

    impl FtmGeom {
        /// R-B, R-F and R-C on 1 oracle.
        pub fn single(oracle: u32, rb: u64, rf: u64, rc: u64) -> Self {
            FtmGeom { oracle, rb, rf, rc_oracle: oracle, rc }
        }
        pub fn round_cell(&self, g: u64) -> u64 {
            self.rb + FTM_ROUND_FRAME * g
        }
        pub fn group_cell(&self, level: u64, h: u64) -> u64 {
            self.rf + FTM_LEVEL_CELLS * level + FTM_GROUP_CELLS * h
        }
        /// R-C cell of unit `u`, `w = 0` for c, 1 for d, coordinate `t`.
        pub fn rc_cell(&self, k: usize, u: u64, w: u64, t: u64) -> u64 {
            self.rc + u + (1u64 << k) * (w + 2 * t)
        }
        /// R-C home group `v` (0: level A `d`, 1: level B `c`).
        pub fn rc_group_cell(&self, k: usize, v: u64) -> u64 {
            self.rc + FTM_RC_UNIT_CELLS * (1u64 << k) + FTM_GROUP_CELLS * v
        }
        /// The same cells with R-B frame 0 moved to frame `g`.
        pub fn shifted(&self, g: u64) -> Option<Self> {
            let rb = FTM_ROUND_FRAME.checked_mul(g).and_then(|o| self.rb.checked_add(o))?;
            Some(FtmGeom { rb, ..*self })
        }
        /// Before any transcript event: alignment, `u64` bounds and pairwise
        /// disjointness of `frames` R-B frames, R-F levels `levels.0 ..
        /// levels.0 + levels.1` and, for `Some(k)`, the R-C frame of `2^k` units.
        pub fn check(&self, frames: u64, levels: (u64, u64), k: Option<usize>) -> Result<(), FtmRefusal> {
            fn span(at: u64, per: u64, n: u64) -> Option<(u64, u64)> {
                Some((at, at.checked_add(per.checked_mul(n)?)?))
            }
            let apart = |a: (u64, u64), b: (u64, u64)| a.0 == a.1 || b.0 == b.1 || a.1 <= b.0 || b.1 <= a.0;
            let bad = |why: &str| refuse::<()>(NAME_FTM_GEOM, why);
            if self.rb % FTM_ROUND_FRAME != 0 {
                return bad("R-B frame 0 off a 32-cell boundary");
            }
            if self.rf % FTM_GROUP_CELLS != 0 {
                return bad("R-F frame 0 off a 4-cell boundary");
            }
            let Some(rb) = span(self.rb, FTM_ROUND_FRAME, frames) else { return bad("R-B frames past 2^64") };
            let rf0 = FTM_LEVEL_CELLS.checked_mul(levels.0).and_then(|o| self.rf.checked_add(o));
            let Some(rf) = rf0.and_then(|a| span(a, FTM_LEVEL_CELLS, levels.1)) else {
                return bad("R-F levels past 2^64");
            };
            if !apart(rb, rf) {
                return bad("R-B and R-F overlap");
            }
            if let Some(k) = k {
                let Some(n) = 1u64.checked_shl(k as u32) else { return bad("R-C frame of 2^k units past 2^64") };
                if self.rc % n != 0 || self.rc % FTM_GROUP_CELLS != 0 {
                    return bad("R-C frame off its 2^k and 4-cell boundaries");
                }
                let cells = n.checked_mul(FTM_RC_UNIT_CELLS).and_then(|c| c.checked_add(FTM_GROUP_CELLS * FTM_RC_HOMES));
                let Some(rc) = cells.and_then(|c| span(self.rc, 1, c)) else { return bad("R-C frame past 2^64") };
                if self.rc_oracle == self.oracle && !(apart(rc, rb) && apart(rc, rf)) {
                    return bad("R-C overlaps R-B or R-F");
                }
            }
            Ok(())
        }
    }

    /// `sum_j w_j m(group at cell_j)`: a masked offset on R-F groups.
    #[derive(Clone, Debug, Default, PartialEq)]
    pub struct MaskShift {
        pub cells: Vec<(u64, E)>,
    }

    impl MaskShift {
        pub fn scaled(&self, s: E) -> Self {
            MaskShift { cells: self.cells.iter().map(|&(c, w)| (c, w * s)).collect() }
        }
        pub fn join(mut self, o: &Self) -> Self {
            self.cells.extend_from_slice(&o.cells);
            self
        }
        pub fn terms(&self, oracle: u32) -> Result<Vec<LinTerm<E>>, FtmRefusal> {
            self.cells
                .iter()
                .map(|&(c, w)| {
                    crate::skel::v4v::bwd::home_term(oracle, c, w)
                        .map_err(|r| FtmRefusal { name: NAME_FTM_CLOSING, why: r.why })
                })
                .collect()
        }
    }

    /// 1 masked deep layer on the wire: `mu_t`, `n` form (b) messages
    /// (`h(0), h(2..=d)`), the 4 masked children `(a0, b0, a1, b1)`.
    #[derive(Clone, Debug, PartialEq)]
    pub struct FtmLayer {
        pub mu_t: E,
        pub rounds: Vec<Vec<E>>,
        pub children: [E; 4],
    }

    /// A masked claim `p + shift_p`, `q + shift_q` on the layer of `z`.
    #[derive(Clone, Debug, PartialEq)]
    pub struct FtmClaim {
        pub z: Vec<E>,
        pub p: E,
        pub q: E,
        pub dp: MaskShift,
        pub dq: MaskShift,
    }

    #[derive(Clone, Debug)]
    pub struct FtmDeepOut {
        /// The masked claim on the leaf layer.
        pub bottom: FtmClaim,
        /// 1 closing per layer, canonical.
        pub claims: Vec<LinClaim<E>>,
        pub checked: usize,
    }

    pub fn ftm_degs(n: usize) -> Vec<usize> {
        let mut d = vec![FTM_DEG; n];
        if let Some(l) = d.last_mut() {
            *l = FTM_DEG_RAISED;
        }
        d
    }

    /// R-B round index of round 0 of deep layer `j` when layer 0 has `k` variables.
    pub fn ftm_first_round(k: usize, j: usize) -> u64 {
        (j * k + j * j.saturating_sub(1) / 2) as u64
    }

    struct FtmFs<'a, F: FsChain>(&'a mut F);

    impl<F: FsChain> MaskFs for FtmFs<'_, F> {
        fn absorb_mu_t(&mut self, mu_t: E) {
            absorb_ext(&mut *self.0, MSC_MU_T, &[mu_t]);
        }
        fn squeeze_eps(&mut self) -> E {
            E::challenge(&mut *self.0, MSC_EPS)
        }
        fn absorb_round(&mut self, vals: &[E]) {
            absorb_ext(&mut *self.0, SC_ROUND, vals);
        }
        fn squeeze_round(&mut self) -> E {
            E::challenge(&mut *self.0, SC_CH)
        }
    }

    pub(crate) fn eq_pt(a: &[E], b: &[E]) -> E {
        a.iter().zip(b).fold(E::one(), |acc, (&x, &y)| acc * (x * y + (E::one() - x) * (E::one() - y)))
    }

    /// 1 masked unit of `n = rounds.len()` variables, round `i` in R-B frame
    /// `g0 + i`: the Form (b) rounds against `claim`, `eps != 0`, the children
    /// absorbed, and its closing `sum_i s_i(r_i) + eps 2^-n delta = sigma`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn unit_closing<F: FsChain>(
        geom: &FtmGeom,
        g0: u64,
        claim: E,
        (mu_t, rounds, children): (E, &[Vec<E>], &[E]),
        delta: &MaskShift,
        phi: impl Fn(&[E], &[E]) -> E,
        what: &str,
        ch: &mut F,
    ) -> Result<(MaskedOut, LinClaim<E>), FtmRefusal> {
        let n = rounds.len();
        if n == 0 {
            return refuse(NAME_FTM_SHAPE, format!("{what}: no round"));
        }
        let degs = ftm_degs(n);
        let unit = MaskedUnit { mu_t: Some(mu_t), rounds, finals: children };
        let out = marm::verify_masked_unit(&mut FtmFs(&mut *ch), claim, &degs, &[n - 1], &unit, phi)
            .map_err(|r| FtmRefusal { name: NAME_FTM_UNIT, why: format!("{what}: {}", r.name()) })?;
        nonzero(out.eps, &format!("{what} eps"))?;
        absorb_ext(ch, FTM_CHILDREN, children);
        let mut terms = Vec::with_capacity(4 * n + delta.cells.len());
        for (i, (&ri, &d)) in out.point.iter().zip(&degs).enumerate() {
            let blk = round_block(ri, d, geom.round_cell(g0 + i as u64))
                .map_err(|w| FtmRefusal { name: NAME_FTM_CLOSING, why: format!("{what} round {i}: {w}") })?;
            terms.extend(blk.into_iter().map(|t| LinTerm { oracle: geom.oracle, ..t }));
        }
        let inv: B = inv_pow2_base(n as u64).ok_or_else(|| FtmRefusal { name: NAME_FTM_SHAPE, why: "2^-n".into() })?;
        terms.extend(delta.scaled(out.eps * E::from_base(inv)).terms(geom.oracle)?);
        if terms.len() == 1 {
            let t = terms.pop().expect("1 term");
            terms.extend(halves(t)?);
        }
        let value = out.sigma;
        Ok((out, LinClaim { terms, value }.canonical()))
    }

    /// `t` as its 2 half blocks on its top variable (a closing needs 2 terms).
    fn halves(t: LinTerm<E>) -> Result<[LinTerm<E>; 2], FtmRefusal> {
        let Some(&top) = t.point.last() else { return refuse(NAME_FTM_CLOSING, "1-cell closing") };
        let lg = t.log_size - 1;
        let pt = t.point[..lg as usize].to_vec();
        let half = |offset: u64, point: Vec<E>, coef: E| LinTerm { oracle: t.oracle, offset, log_size: lg, point, coef };
        Ok([half(t.offset, pt.clone(), t.coef * (E::one() - top)), half(t.offset + (1u64 << lg), pt, t.coef * top)])
    }

    /// Deep layers `j = 0 .. depth - 1` (`depth >= 1`) from the masked claim
    /// `input` on the layer of `k = input.z.len()` variables. Layer `j` reads
    /// R-F level `first_level + j` and R-B rounds from `ftm_first_round(k, j)` on.
    pub fn verify_ft_masked<F: FsChain>(
        geom: &FtmGeom,
        first_level: u64,
        depth: usize,
        input: FtmClaim,
        layers: &[FtmLayer],
        ch: &mut F,
    ) -> Result<FtmDeepOut, FtmRefusal> {
        if E::DEGREE != 3 {
            return refuse(NAME_FTM_FIELD, format!("degree {}", E::DEGREE));
        }
        let k = input.z.len();
        if k == 0 || depth == 0 || k + depth > FTM_MAX_VARS || layers.len() != depth {
            return refuse(NAME_FTM_SHAPE, format!("k {k}, depth {depth}, {} layers", layers.len()));
        }
        for (j, l) in layers.iter().enumerate() {
            let degs = ftm_degs(k + j);
            if l.rounds.len() != degs.len() || l.rounds.iter().zip(&degs).any(|(m, &d)| m.len() != d) {
                return refuse(NAME_FTM_SHAPE, format!("layer {j} rounds"));
            }
        }
        geom.check(ftm_first_round(k, depth), (first_level, depth as u64), None)?;
        let FtmClaim { mut z, mut p, mut q, mut dp, mut dq } = input;
        let mut claims = Vec::with_capacity(depth);
        let mut checked = 0usize;
        for (j, layer) in layers.iter().enumerate() {
            let what = format!("layer {j}");
            let lam = nonzero(E::challenge(ch, FTM_LAM), &format!("{what} lam"))?;
            let shift = dp.join(&dq.scaled(lam));
            let zz = &z;
            let phi = |r: &[E], f: &[E]| eq_pt(zz, r) * (f[0] * f[3] + f[2] * f[1] + lam * f[1] * f[3]);
            let parts = (layer.mu_t, layer.rounds.as_slice(), layer.children.as_slice());
            let (out, closing) = unit_closing(geom, ftm_first_round(k, j), p + lam * q, parts, &shift, phi, &what, ch)?;
            claims.push(closing);
            checked += out.checked + 1;
            let kap = out.kappas[0];
            let xi = E::challenge(ch, FTM_XI);
            if xi.is_zero() || xi.is_one() {
                return refuse(NAME_FTM_COIN, format!("{what} xi in {{0, 1}}"));
            }
            let [a0, b0, a1, b1] = layer.children;
            p = a0 + xi * (a1 - a0);
            q = b0 + xi * (b1 - b0);
            let lv = first_level + j as u64;
            let (w0, w1) = (kap * (E::one() - xi), kap * xi);
            dp = MaskShift { cells: vec![(geom.group_cell(lv, 0), w0), (geom.group_cell(lv, 1), w1)] };
            dq = MaskShift { cells: vec![(geom.group_cell(lv, 2), w0), (geom.group_cell(lv, 3), w1)] };
            let mut zn = Vec::with_capacity(out.point.len() + 1);
            zn.push(xi);
            zn.extend_from_slice(&out.point);
            z = zn;
        }
        Ok(FtmDeepOut { bottom: FtmClaim { z, p, q, dp, dq }, claims, checked })
    }
}
