//! FT stacked batch and compressed rounds at statement version 4
//! (v1.4.4: RSND/p_b2_ftstack.txt rev 2, spec rows S-T1 to S-T11,
//! 11.9b (a)). The spec of record v1.4.3 has none of it.
//!
//! Layer sum-checks use round form (a): the message is `t(0), t(2)`; `t(1)`
//! comes from the running claim, so the round-sum check is implicit and the
//! layer final check (`FtLayerRelation`) and the un-stack equation
//! (`FtUnstack`) carry the soundness.

use super::field::{ChallengeField, eq_eval, interp_at};
use super::fs::{FsChain, absorb_ext};
use super::ft::FtOut;
use super::site::{Site, check, reject};
use super::tags::{FT_CHILDREN, FT_LAYER, FT_ROOTS, FT_STACK, FT_STACK_LAM, FT_UNSTACK, SC_CH, SC_ROUND};
use ark_ff::{Field, One, Zero};

/// Values per round message in form (a) at degree 3: `t(0), t(2)`.
pub const ROUND_A: usize = 2;

#[derive(Clone, Debug)]
pub struct StackLayer<C> {
    /// `j` messages `[t(0), t(2)]` for the layer of `j` variables.
    pub rounds: Vec<Vec<C>>,
    /// `(a0, b0, a1, b1)` = `(p0, q0, p1, q1)`.
    pub children: [C; 4],
}

#[derive(Clone, Debug)]
pub struct StackProof<C> {
    /// `(P_t, Q_t)` per tree, `T` pairs.
    pub roots: Vec<[C; 2]>,
    /// Layers `j = k .. N - 1`.
    pub layers: Vec<StackLayer<C>>,
    /// Per tree the 1 leaf value the verifier cannot compute.
    pub unstack: Vec<C>,
}

/// The half of a leaf pair the verifier computes itself, per tree.
#[derive(Clone, Copy, Debug)]
pub enum Public<C> {
    /// Numerator `p~(zeta_leaf)` is public; `q~` is sent.
    Num(C),
    /// Denominator `q~(zeta_leaf)` is public; `p~` is sent.
    Den(C),
}

/// `k = ceil(log2 T)`, 0 at `T = 1`.
pub fn stack_k(t: usize) -> usize {
    if t <= 1 { 0 } else { (usize::BITS - (t - 1).leading_zeros()) as usize }
}

pub fn bits_of<C: ChallengeField>(t: usize, k: usize) -> Vec<C> {
    (0..k).map(|b| if (t >> b) & 1 == 1 { C::one() } else { C::zero() }).collect()
}

/// `n_trees` trees of depth `depth` (B-1 order); `public(t, zeta_leaf)` is
/// the verifier's own half of tree `t` at the end point.
pub fn verify_ft_stacked<C: ChallengeField, F: FsChain>(
    n_trees: usize,
    depth: usize,
    pr: &StackProof<C>,
    public: &dyn Fn(usize, &[C]) -> Public<C>,
    ch: &mut F,
) -> Option<FtOut<C>> {
    let k = stack_k(n_trees);
    if n_trees == 0
        || depth == 0
        || k > 20
        || pr.roots.len() != n_trees
        || pr.layers.len() != depth
        || pr.unstack.len() != n_trees
        || pr.layers.iter().enumerate().any(|(i, l)| {
            l.rounds.len() != k + i || l.rounds.iter().any(|r| r.len() != ROUND_A)
        })
    {
        return reject(Site::ProofShape);
    }
    let flat: Vec<C> = pr.roots.iter().flat_map(|r| r.iter().copied()).collect();
    absorb_ext(ch, FT_ROOTS, &flat);
    check(Site::FtRootZero, pr.roots.iter().all(|r| !r[1].is_zero()))?;
    let zk: Vec<C> = (0..k).map(|_| C::challenge(ch, FT_STACK)).collect();
    let (mut p, mut q) = (C::zero(), C::zero());
    for (t, r) in pr.roots.iter().enumerate() {
        let e = eq_eval(&zk, &bits_of::<C>(t, k))?;
        p += e * r[0];
        q += e * r[1];
    }
    for t in n_trees..1usize << k {
        q += eq_eval(&zk, &bits_of::<C>(t, k))?;
    }
    let mut z = zk;
    for layer in &pr.layers {
        let lam = C::challenge(ch, FT_STACK_LAM);
        let mut chat = p + lam * q;
        let mut y = Vec::with_capacity(z.len());
        for (i, rp) in layer.rounds.iter().enumerate() {
            absorb_ext(ch, SC_ROUND, rp);
            let zi = z[i];
            check(Site::ScRoundSum, !zi.is_zero())?;
            let t1 = (chat - (C::one() - zi) * rp[0]) * zi.inverse()?;
            let r = C::challenge(ch, SC_CH);
            chat = interp_at(&[rp[0], t1, rp[1]], r)?;
            y.push(r);
        }
        absorb_ext(ch, FT_CHILDREN, &layer.children);
        let [a0, b0, a1, b1] = layer.children;
        check(Site::FtLayerRelation, a0 * b1 + a1 * b0 + lam * b0 * b1 == chat)?;
        let xi = C::challenge(ch, FT_LAYER);
        p = a0 + xi * (a1 - a0);
        q = b0 + xi * (b1 - b0);
        let mut zn = Vec::with_capacity(y.len() + 1);
        zn.push(xi);
        zn.extend_from_slice(&y);
        z = zn;
    }
    let (leaf, tree) = z.split_at(depth);
    absorb_ext(ch, FT_UNSTACK, &pr.unstack);
    let (mut sp, mut sq) = (C::zero(), C::zero());
    let mut leaves = Vec::with_capacity(n_trees);
    for t in 0..n_trees {
        let (lp, lq) = match public(t, leaf) {
            Public::Num(v) => (v, pr.unstack[t]),
            Public::Den(v) => (pr.unstack[t], v),
        };
        let e = eq_eval(tree, &bits_of::<C>(t, k))?;
        sp += e * lp;
        sq += e * lq;
        leaves.push([lp, lq]);
    }
    for t in n_trees..1usize << k {
        sq += eq_eval(tree, &bits_of::<C>(t, k))?;
    }
    check(Site::FtUnstack, sp == p && sq == q)?;
    Some(FtOut { zeta: leaf.to_vec(), leaves })
}

#[cfg(test)]
mod tests;
#[cfg(test)]
pub(crate) mod tests_kat;

pub use masked::{FtmLeaf, FtmLevel, FtmStackOut, FtmStackProof, ftm_c_sum_terms, ftm_k, verify_ft_stack_masked};

/// Masked stacked FT (K-C2 design 5.1 to 5.3). The wire holds `T` blinded
/// roots `((P + c Q) d, Q d)` with `c, d` in the R-C frame. Level A proves
/// them against `X = P + c Q, Y = Q, Z = d`; level B un-stacks the roots into
/// `(P~, Q~)(rho_A)` with `Z = c`. Both levels are Form (b) masked units
/// (degrees `[3; k - 1] ++ [5]`, R-B frames `0 .. 2k`), so no round value is
/// a clear function of the roots. Then the Form (b) deep layers of
/// [`super::ft::verify_ft_masked`] (R-B frames from `2k`) and 2 masked
/// un-stack claims (P, Q). Every closing is a linear claim on the slot, the
/// R-C frame (on `rc_oracle`) and the leaf columns; `sum_u c_u = 0` over all
/// stacks goes to the caller with [`ftm_c_sum_terms`] (design 5.3 OC3).
pub mod masked {
    use super::super::field::{B, ChallengeField};
    use super::super::fs::{FsChain, Tag, absorb_ext};
    use super::super::ft::masked::{
        FTM_LAM, FTM_MAX_VARS, FtmClaim, FtmGeom, FtmLayer, FtmRefusal, MaskShift, NAME_FTM_CLOSING,
        NAME_FTM_FIELD, NAME_FTM_GEOM, NAME_FTM_SHAPE, eq_pt, ftm_degs, ftm_first_round, nonzero, refuse,
        unit_closing, verify_ft_masked,
    };
    use super::super::msc::{LinClaim, LinTerm};
    use super::{Public, stack_k};
    use crate::goldilocks::Ext as E;
    use ark_ff::{Field, One, Zero};
    use std::collections::HashMap;

    pub const FTM_ROOTS: Tag = Tag::new(b"ftm/roots");
    pub const FTM_ZETA: Tag = Tag::new(b"ftm/zeta");

    pub const NAME_FTM_ROOT_ZERO: &str = "masked FT blinded root with a zero denominator";

    /// Stack bits of the masked arm, at most.
    pub const FTM_RAG_KMAX: usize = 10;
    /// Claim order of [`FtmStackOut::claims`]: level A closing and d, level B
    /// closing and c, deep layers, then un-stack P and Q.
    pub const CLAIM_A_SIGMA: usize = 0;
    pub const CLAIM_A_D: usize = 1;
    pub const CLAIM_B_SIGMA: usize = 2;
    pub const CLAIM_B_C: usize = 3;
    pub const CLAIM_DEEP0: usize = 4;

    pub fn claim_unstack(depth: usize, h: usize) -> usize {
        CLAIM_DEEP0 + depth + h
    }

    /// Stack bits of the masked arm: `ceil(log2 T)`, at least 1.
    pub fn ftm_k(n_trees: usize) -> usize {
        stack_k(n_trees).max(1)
    }

    /// R-B frames of 1 stack: levels A and B, then the deep layers.
    pub fn ftm_frames(k: usize, depth: usize) -> u64 {
        2 * k as u64 + ftm_first_round(k, depth)
    }

    /// 1 ragged level on the wire: `mu_t`, `k` form (b) messages, children `(X, Y, Z)` masked.
    #[derive(Clone, Debug, PartialEq)]
    pub struct FtmLevel {
        pub mu_t: E,
        pub rounds: Vec<Vec<E>>,
        pub children: [E; 3],
    }

    #[derive(Clone, Debug, PartialEq)]
    pub struct FtmStackProof {
        pub broots: Vec<[E; 2]>,
        pub level_a: FtmLevel,
        pub level_b: FtmLevel,
        pub layers: Vec<FtmLayer>,
    }

    /// Tree `t` at the leaf point: the verifier's half, and the other half as
    /// `private_const + sum private_terms` (terms at the leaf point).
    #[derive(Clone, Debug)]
    pub struct FtmLeaf {
        pub public: Public<E>,
        pub private_const: E,
        pub private_terms: Vec<LinTerm<E>>,
    }

    #[derive(Clone, Debug)]
    pub struct FtmStackOut {
        pub zeta: Vec<E>,
        pub zeta_tree: Vec<E>,
        /// `sum_(u < T) P'_u / Q'_u` = the stack sum plus `sum_u c_u`.
        pub blinded_sum: E,
        pub claims: Vec<LinClaim<E>>,
        pub checked: usize,
    }

    /// `eq(z, i)` for `i < 2^len(z)`, bit `b` of `i` against `z[b]`.
    pub fn eq_table(z: &[E]) -> Vec<E> {
        let mut t = Vec::with_capacity(1usize << z.len());
        t.push(E::one());
        for &zi in z {
            let n = t.len();
            for m in 0..n {
                let v = t[m];
                t.push(v * zi);
                t[m] = v - v * zi;
            }
        }
        t
    }

    fn single(geom: &FtmGeom, level: u64, h: u64, w: E) -> MaskShift {
        MaskShift { cells: vec![(geom.group_cell(level, h), w)] }
    }

    fn home(oracle: u32, cell: u64, w: E) -> Result<LinTerm<E>, FtmRefusal> {
        crate::skel::v4v::bwd::home_term(oracle, cell, w).map_err(|r| FtmRefusal { name: NAME_FTM_CLOSING, why: r.why })
    }

    /// R-C terms of `w` (0 c, 1 d) over units `[0, T)` at `rho` in aligned
    /// blocks on `rc_oracle`, and `sum_(u < T) eq(rho, u)`.
    fn rc_terms(geom: &FtmGeom, k: usize, n_trees: usize, w: u64, rho: &[E]) -> (Vec<LinTerm<E>>, E) {
        let x = E::basis(1);
        let xt = [E::one(), x, x * x];
        let (mut terms, mut inside, mut base) = (Vec::new(), E::zero(), 0usize);
        for b in (0..=k).rev() {
            if n_trees & (1usize << b) == 0 {
                continue;
            }
            let hi = base >> b;
            let e = rho[b..]
                .iter()
                .enumerate()
                .fold(E::one(), |a, (i, &r)| a * if (hi >> i) & 1 == 1 { r } else { E::one() - r });
            inside += e;
            for (t, &xp) in xt.iter().enumerate() {
                terms.push(LinTerm {
                    oracle: geom.rc_oracle,
                    offset: geom.rc_cell(k, base as u64, w, t as u64),
                    log_size: b as u32,
                    point: rho[..b].to_vec(),
                    coef: xp * e,
                });
            }
            base += 1usize << b;
        }
        (terms, inside)
    }

    /// Terms of `sum_(u < T) c_u` of 1 stack on `rc_oracle`. The caller joins
    /// every stack of the step into 1 claim of value 0 (design 5.3 (a)).
    pub fn ftm_c_sum_terms(geom: &FtmGeom, n_trees: usize) -> Vec<LinTerm<E>> {
        let k = ftm_k(n_trees);
        let half = E::from_base(B::from(2u64)).inverse().unwrap_or_else(E::zero);
        let scale = E::from_base(B::from(1u64 << k));
        let (terms, _) = rc_terms(geom, k, n_trees, 0, &vec![half; k]);
        terms.into_iter().map(|t| LinTerm { coef: t.coef * scale, ..t }).collect()
    }

    /// 1 term per `(oracle, offset, log_size, point)`: coefficients summed, zero sums dropped.
    pub(crate) fn coalesce(terms: Vec<LinTerm<E>>) -> Vec<LinTerm<E>> {
        let mut at: HashMap<(u32, u64, u32), Vec<usize>> = HashMap::new();
        let mut out: Vec<LinTerm<E>> = Vec::with_capacity(terms.len());
        for t in terms {
            let ids = at.entry((t.oracle, t.offset, t.log_size)).or_default();
            if let Some(&i) = ids.iter().find(|&&i| out[i].point == t.point) {
                out[i].coef += t.coef;
            } else {
                ids.push(out.len());
                out.push(t);
            }
        }
        out.retain(|t| !t.coef.is_zero());
        out
    }

    /// `n_trees` trees of depth `depth`; `leaf(t, zeta_leaf)` gives tree `t`
    /// at the end point. Claims in the order of `CLAIM_*`, canonical.
    pub fn verify_ft_stack_masked<F: FsChain>(
        n_trees: usize,
        depth: usize,
        geom: &FtmGeom,
        pr: &FtmStackProof,
        leaf: &dyn Fn(usize, &[E]) -> FtmLeaf,
        ch: &mut F,
    ) -> Result<FtmStackOut, FtmRefusal> {
        if E::DEGREE != 3 {
            return refuse(NAME_FTM_FIELD, format!("degree {}", E::DEGREE));
        }
        let k = ftm_k(n_trees);
        let degs = ftm_degs(k);
        let lv_ok = |l: &FtmLevel| l.rounds.len() == k && l.rounds.iter().zip(&degs).all(|(m, &w)| m.len() == w);
        let deep_ok = pr.layers.len() == depth
            && pr.layers.iter().enumerate().all(|(j, l)| {
                let d = ftm_degs(k + j);
                l.rounds.len() == d.len() && l.rounds.iter().zip(&d).all(|(m, &w)| m.len() == w)
            });
        if n_trees == 0
            || depth == 0
            || k > FTM_RAG_KMAX
            || k + depth > FTM_MAX_VARS
            || pr.broots.len() != n_trees
            || !lv_ok(&pr.level_a)
            || !lv_ok(&pr.level_b)
            || !deep_ok
        {
            return refuse(NAME_FTM_SHAPE, format!("T {n_trees}, depth {depth}"));
        }
        geom.check(ftm_frames(k, depth), (0, 2 + depth as u64), Some(k))?;
        let deep_geom = geom
            .shifted(2 * k as u64)
            .ok_or_else(|| FtmRefusal { name: NAME_FTM_GEOM, why: "deep R-B frames past 2^64".into() })?;
        let flat: Vec<E> = pr.broots.iter().flat_map(|r| r.iter().copied()).collect();
        absorb_ext(ch, FTM_ROOTS, &flat);
        if let Some(u) = pr.broots.iter().position(|r| r[1].is_zero()) {
            return refuse(NAME_FTM_ROOT_ZERO, format!("unit {u}"));
        }
        let zeta: Vec<E> = (0..k).map(|_| E::challenge(ch, FTM_ZETA)).collect();
        let lam_a = nonzero(E::challenge(ch, FTM_LAM), "level A lam")?;
        let ez = eq_table(&zeta);
        let (mut claim_a, mut e_in) = (E::zero(), E::zero());
        for (r, &e) in pr.broots.iter().zip(&ez) {
            claim_a += e * (r[0] + lam_a * r[1]);
            e_in += e;
        }
        claim_a += lam_a * (E::one() - e_in);
        let la = &pr.level_a;
        let phi_a = |r: &[E], f: &[E]| eq_pt(&zeta, r) * (f[0] + lam_a * f[1]) * f[2];
        let parts = (la.mu_t, la.rounds.as_slice(), la.children.as_slice());
        let (oa, sig_a) = unit_closing(geom, 0, claim_a, parts, &MaskShift::default(), phi_a, "level A", ch)?;
        let (rho_a, kap_a) = (oa.point.clone(), oa.kappas[0]);
        let [xa, ya, za] = la.children;
        let (mut terms, in_a) = rc_terms(geom, k, n_trees, 1, &rho_a);
        terms.push(home(geom.rc_oracle, geom.rc_group_cell(k, 0), kap_a)?);
        let a_d = LinClaim { terms, value: za - (E::one() - in_a) }.canonical();

        let lam_b = nonzero(E::challenge(ch, FTM_LAM), "level B lam")?;
        let off = single(geom, 0, 0, kap_a).join(&single(geom, 0, 1, kap_a * lam_b));
        let lb = &pr.level_b;
        let phi_b = |r: &[E], f: &[E]| eq_pt(&rho_a, r) * (f[0] + (f[2] + lam_b) * f[1]);
        let parts = (lb.mu_t, lb.rounds.as_slice(), lb.children.as_slice());
        let (ob, sig_b) = unit_closing(geom, k as u64, xa + lam_b * ya, parts, &off, phi_b, "level B", ch)?;
        let (rho_b, kap_b) = (ob.point.clone(), ob.kappas[0]);
        let [xb, yb, zb] = lb.children;
        let (mut terms, _) = rc_terms(geom, k, n_trees, 0, &rho_b);
        terms.push(home(geom.rc_oracle, geom.rc_group_cell(k, 1), kap_b)?);
        let b_c = LinClaim { terms, value: zb }.canonical();
        let mut claims = Vec::with_capacity(depth + 6);
        claims.extend([sig_a, a_d, sig_b, b_c]);

        let input =
            FtmClaim { z: rho_b, p: xb, q: yb, dp: single(geom, 1, 0, kap_b), dq: single(geom, 1, 1, kap_b) };
        let deep = verify_ft_masked(&deep_geom, 2, depth, input, &pr.layers, ch)?;
        claims.extend(deep.claims);
        let b = deep.bottom;
        let (leaf_pt, tree_pt) = b.z.split_at(depth);
        let et = eq_table(tree_pt);
        let (mut pubh, mut cst) = ([E::zero(); 2], [E::zero(); 2]);
        let mut lt: [Vec<LinTerm<E>>; 2] = [Vec::new(), Vec::new()];
        let mut t_in = E::zero();
        for (t, &e) in et.iter().enumerate().take(n_trees) {
            t_in += e;
            let lf = leaf(t, leaf_pt);
            let h = match lf.public {
                Public::Num(v) => {
                    pubh[0] += e * v;
                    1
                }
                Public::Den(v) => {
                    pubh[1] += e * v;
                    0
                }
            };
            cst[h] += e * lf.private_const;
            lt[h].extend(lf.private_terms.into_iter().map(|x| LinTerm { coef: x.coef * e, ..x }));
        }
        let [mut tp, mut tq] = lt;
        tp.extend(b.dp.terms(geom.oracle)?);
        tq.extend(b.dq.terms(geom.oracle)?);
        claims.push(LinClaim { terms: coalesce(tp), value: b.p - pubh[0] - cst[0] }.canonical());
        claims.push(LinClaim { terms: coalesce(tq), value: b.q - pubh[1] - cst[1] - (E::one() - t_in) }.canonical());
        let mut blinded_sum = E::zero();
        for (u, r) in pr.broots.iter().enumerate() {
            let Some(inv) = r[1].inverse() else {
                return refuse(NAME_FTM_ROOT_ZERO, format!("unit {u}"));
            };
            blinded_sum += r[0] * inv;
        }
        let checked = oa.checked + ob.checked + deep.checked + claims.len();
        Ok(FtmStackOut { zeta: leaf_pt.to_vec(), zeta_tree: tree_pt.to_vec(), blinded_sum, claims, checked })
    }
}

/// CPU reference prover of the masked stacked FT (the twin of
/// `zkml_e1ft_prove_masked`), and its tests on the composed verifier:
/// `verify_ft_stack_masked`, the form checks, and the opening of every claim.
#[cfg(all(test, feature = "field_k3"))]
pub(crate) mod masked_tests {
    use super::super::field::{B, ChallengeField, canon};
    use super::super::fs::{Blake3Chain, Event, FsChain, KIND_ABSORB, RecordingChain, absorb_ext, ext_bytes};
    use super::super::ft::masked::*;
    use super::super::msc::{CellSource, LinClaim, LinTerm, OpeningKind, check_forms_in, check_rows};
    use super::super::site::{Site, last_reject};
    use super::super::tags::{MSC_EPS, MSC_MU_T, SC_CH, SC_ROUND};
    use super::Public;
    use super::masked::*;
    use crate::goldilocks::Ext as E;
    use crate::resident::reduce::masked_arm::unstack;
    use crate::skel::mask_slot::{LAYER_SLOT_CELLS, R_B_START, R_C_START, R_F_START, slot_base};
    use crate::skel::msc_prove::{block_cells, cell_in_block, eff_from_block_d};
    use ark_ff::{Field, One, Zero};
    use std::collections::HashSet;

    const P: u64 = 0xFFFF_FFFF_0000_0001;
    const ORACLE_SLOT: u32 = 1;
    const ORACLE_COLS: u32 = 2;
    const ORACLE_TAIL: u32 = 3;
    /// Cells of 1 stack's R-C frame on `O_tail` in the 2-oracle tests.
    const TAIL_CELLS: u64 = 1 << 14;
    /// Offset of a tree that reads another tree's column: `q = gamma - S + v`.
    const SHARE_S: u64 = 1 << 21;
    const KAT_LABEL: &[u8] = b"ftm-kat-v1";
    const KAT_MINOR: u32 = 2;
    const KAT_WSEED: u64 = 0x4654_4D4B_4154_3031;
    const KAT_MSEED: u64 = KAT_WSEED ^ 0x5A5A_5A5A_5A5A_5A5A;

    /// The `SplitMix` of `ft_gpu.cu`.
    struct SplitMix(u64);

    impl SplitMix {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn base(&mut self) -> u64 {
            self.next() % P
        }
        fn ext(&mut self) -> E {
            let a = self.base();
            let b = self.base();
            let c = self.base();
            ext_of([a, b, c])
        }
    }

    fn ext_of(c: [u64; 3]) -> E {
        E::from_coords(&[B::from(c[0]), B::from(c[1]), B::from(c[2])]).expect("3 coordinates")
    }
    fn words(x: E) -> [u64; 3] {
        let c = x.coords();
        [canon(c[0]), canon(c[1]), canon(c[2])]
    }
    fn eb(v: u64) -> E {
        E::from_base(B::from(v))
    }
    fn kap(x: E) -> E {
        x * (E::one() - x)
    }
    fn lerp(lo: E, hi: E, x: E) -> E {
        lo + x * (hi - lo)
    }
    fn combine(a: [E; 2], b: [E; 2]) -> [E; 2] {
        [a[0] * b[1] + b[0] * a[1], a[1] * b[1]]
    }
    fn chain() -> Blake3Chain {
        Blake3Chain::with_minor(KAT_MINOR, KAT_LABEL, 0, E::FIELD_ID, &[0u8; 32])
    }
    fn bump(v: u64) -> u64 {
        (v + 1) % P
    }
    fn poly(c: &[E], x: E) -> E {
        c.iter().rev().fold(E::zero(), |a, &v| a * x + v)
    }
    /// Power-basis coefficients of the polynomial with `vals[x]` at `X = x`.
    fn coefs_of(vals: &[E]) -> Vec<E> {
        let n = vals.len();
        let mut out = vec![E::zero(); n];
        for (j, &y) in vals.iter().enumerate() {
            let (mut num, mut den) = (vec![E::one()], E::one());
            for m in (0..n).filter(|&m| m != j) {
                let mut nx = vec![E::zero(); num.len() + 1];
                for (e, &c) in num.iter().enumerate() {
                    nx[e + 1] += c;
                    nx[e] -= eb(m as u64) * c;
                }
                num = nx;
                den *= eb(j as u64) - eb(m as u64);
            }
            let s = y * den.inverse().expect("distinct nodes");
            for (e, &c) in num.iter().enumerate() {
                out[e] += s * c;
            }
        }
        out
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Mode {
        /// `N` trees `(1, gamma - v)`, `D` trees `(m, gamma - i)`, gamma in GF(p^3).
        LogUp,
        /// The private half is the committed column itself (gamma in the base field).
        Direct,
    }

    /// Witness and layout options of [`Sim::build`].
    #[derive(Clone, Copy, Debug, Default)]
    struct Opts {
        /// Every tree is `N`.
        all_n: bool,
        /// Tree `2m + 1` repeats tree `2m`, so `Q_(2m) = Q_(2m+1)` (with `all_n`).
        pairs: bool,
        /// `(a, b)`, `a < b`: tree `b` (`C`) has `q = gamma - S + v_a` on tree `a`'s column.
        share: Option<(usize, usize)>,
        /// The R-C frame on `O_tail` at this cell (else on the slot).
        tail: Option<u64>,
    }

    /// 1 stack: leaves, committed leaf columns (oracle 2), the slot (oracle 1,
    /// from `base`) and, with a tail, its R-C frame (oracle 3) after the slot.
    #[derive(Clone)]
    struct Sim {
        t: usize,
        k: usize,
        depth: usize,
        mode: Mode,
        gamma: E,
        kinds: Vec<u8>,
        cols: Vec<u64>,
        leaves: Vec<[E; 2]>,
        slot: Vec<u64>,
        base: u64,
        tail: Option<u64>,
        share: Option<(usize, usize)>,
        geom: FtmGeom,
    }

    impl Sim {
        fn new(wseed: u64, mseed: u64, t: usize, depth: usize, base: u64, mode: Mode) -> Sim {
            Sim::build(wseed, mseed, t, depth, base, mode, Opts::default())
        }

        fn build(wseed: u64, mseed: u64, t: usize, depth: usize, base: u64, mode: Mode, o: Opts) -> Sim {
            assert!(!o.pairs || o.all_n, "equal pairs need N trees");
            let k = ftm_k(t);
            let nl = 1usize << depth;
            let mut rng = SplitMix(wseed);
            let gamma = if mode == Mode::LogUp { rng.ext() } else { eb(rng.base()) };
            let mut kinds = Vec::with_capacity(t);
            let mut cols = vec![0u64; t * nl];
            let mut leaves = vec![[E::zero(), E::one()]; nl << k];
            for tr in 0..t {
                let kind = match o.share {
                    Some((_, b)) if b == tr => b'C',
                    _ if o.all_n || tr % 3 != 1 => b'N',
                    _ => b'D',
                };
                kinds.push(kind);
                if o.pairs && tr % 2 == 1 {
                    for x in 0..nl {
                        leaves[x + nl * tr] = leaves[x + nl * (tr - 1)];
                        cols[x + nl * tr] = cols[x + nl * (tr - 1)];
                    }
                    continue;
                }
                for x in 0..nl {
                    let i = x + nl * tr;
                    leaves[i] = match kind {
                        b'D' => {
                            let m = rng.next() % 1000;
                            cols[i] = m;
                            [eb(m), gamma - eb(i as u64)]
                        }
                        b'C' => {
                            let a = o.share.expect("share").0;
                            [E::one(), gamma - eb(SHARE_S) + eb(cols[x + nl * a])]
                        }
                        _ => {
                            let v = rng.next() % (1 << 20);
                            match mode {
                                Mode::LogUp => {
                                    cols[i] = v;
                                    [E::one(), gamma - eb(v)]
                                }
                                Mode::Direct => {
                                    cols[i] = v + 1;
                                    [E::one(), eb(v + 1)]
                                }
                            }
                        }
                    };
                }
            }
            let (rc_oracle, rc) = match o.tail {
                Some(c) => (ORACLE_TAIL, c),
                None => (ORACLE_SLOT, base + R_C_START),
            };
            let geom = FtmGeom { oracle: ORACLE_SLOT, rb: base + R_B_START, rf: base + R_F_START, rc_oracle, rc };
            let cells = LAYER_SLOT_CELLS + if o.tail.is_some() { TAIL_CELLS } else { 0 };
            let mut sim = Sim {
                t,
                k,
                depth,
                mode,
                gamma,
                kinds,
                cols,
                leaves,
                slot: vec![0; cells as usize],
                base,
                tail: o.tail,
                share: o.share,
                geom,
            };
            sim.fill_slot(mseed);
            sim
        }

        fn rel(&self, cell: u64) -> usize {
            (cell - self.base) as usize
        }

        /// Index in `slot` of an R-C frame cell.
        fn at_rc(&self, cell: u64) -> usize {
            match self.tail {
                Some(tb) => (LAYER_SLOT_CELLS + cell - tb) as usize,
                None => self.rel(cell),
            }
        }

        /// Degrees of the R-B frames: level A, level B, then the deep layers.
        fn frame_degs(&self) -> Vec<usize> {
            let mut d = ftm_degs(self.k);
            d.extend(ftm_degs(self.k));
            for j in 0..self.depth {
                d.extend(ftm_degs(self.k + j));
            }
            d
        }

        /// R-B blocks of every round, R-F groups of every level, R-C cells of every real unit, R-C homes.
        fn fill_slot(&mut self, mseed: u64) {
            let mut rng = SplitMix(mseed);
            for (g, d) in self.frame_degs().into_iter().enumerate() {
                let at = self.rel(self.geom.round_cell(g as u64));
                for e in 0..=d {
                    for t in 0..3 {
                        self.slot[at + cell_in_block(d, e, t).expect("block cell")] = rng.base();
                    }
                }
            }
            for v in 0..(2 + self.depth) as u64 {
                for h in 0..if v < 2 { 2 } else { 4 } {
                    let at = self.rel(self.geom.group_cell(v, h));
                    for t in 0..3 {
                        self.slot[at + t] = rng.base();
                    }
                }
            }
            for u in 0..self.t as u64 {
                for w in 0..2 {
                    for t in 0..3 {
                        let at = self.at_rc(self.geom.rc_cell(self.k, u, w, t));
                        self.slot[at] = rng.base();
                    }
                }
            }
            for v in 0..2 {
                for t in 0..3 {
                    let at = self.at_rc(self.geom.rc_group_cell(self.k, v) + t);
                    self.slot[at] = rng.base();
                }
            }
        }

        fn ext_at(slot: &[u64], at: usize) -> E {
            ext_of([slot[at], slot[at + 1], slot[at + 2]])
        }
        fn group(&self, slot: &[u64], v: u64, h: u64) -> E {
            Sim::ext_at(slot, self.rel(self.geom.group_cell(v, h)))
        }
        fn rc_group(&self, slot: &[u64], v: u64) -> E {
            Sim::ext_at(slot, self.at_rc(self.geom.rc_group_cell(self.k, v)))
        }
        fn rc(&self, slot: &[u64], u: usize, w: u64) -> E {
            let at = |t: u64| slot[self.at_rc(self.geom.rc_cell(self.k, u as u64, w, t))];
            ext_of([at(0), at(1), at(2)])
        }
        fn set_rc(&mut self, u: usize, w: u64, x: E) {
            for (t, v) in words(x).into_iter().enumerate() {
                let at = self.at_rc(self.geom.rc_cell(self.k, u as u64, w, t as u64));
                self.slot[at] = v;
            }
        }

        fn leaf(&self, t: usize, zl: &[E]) -> FtmLeaf {
            let nl = 1usize << self.depth;
            let term = |col: usize, coef: E| LinTerm {
                oracle: ORACLE_COLS,
                offset: (col * nl) as u64,
                log_size: self.depth as u32,
                point: zl.to_vec(),
                coef,
            };
            match self.kinds[t] {
                b'D' => {
                    let id = zl.iter().enumerate().fold(E::zero(), |a, (i, &z)| a + z * eb(1u64 << i));
                    FtmLeaf {
                        public: Public::Den(self.gamma - id - eb((nl * t) as u64)),
                        private_const: E::zero(),
                        private_terms: vec![term(t, E::one())],
                    }
                }
                b'C' => FtmLeaf {
                    public: Public::Num(E::one()),
                    private_const: self.gamma - eb(SHARE_S),
                    private_terms: vec![term(self.share.expect("share").0, E::one())],
                },
                _ => match self.mode {
                    Mode::LogUp => FtmLeaf {
                        public: Public::Num(E::one()),
                        private_const: self.gamma,
                        private_terms: vec![term(t, -E::one())],
                    },
                    Mode::Direct => FtmLeaf {
                        public: Public::Num(E::one()),
                        private_const: E::zero(),
                        private_terms: vec![term(t, E::one())],
                    },
                },
            }
        }

        fn tail_cell(&self, idx: u64) -> Option<u64> {
            let tb = self.tail?;
            let r = idx.checked_sub(tb).filter(|&r| r < TAIL_CELLS)?;
            self.slot.get((LAYER_SLOT_CELLS + r) as usize).copied()
        }
    }

    impl CellSource for Sim {
        fn cell(&self, oracle: u32, idx: u64) -> B {
            let v = match oracle {
                ORACLE_SLOT => idx
                    .checked_sub(self.base)
                    .filter(|&r| r < LAYER_SLOT_CELLS)
                    .and_then(|r| self.slot.get(r as usize))
                    .copied(),
                ORACLE_TAIL => self.tail_cell(idx),
                ORACLE_COLS => self.cols.get(idx as usize).copied(),
                _ => None,
            };
            B::from(v.unwrap_or(0))
        }
    }

    /// `O_tail` of several stacks (their R-C frames at distinct cells).
    struct Tails<'a>(&'a [&'a Sim]);

    impl CellSource for Tails<'_> {
        fn cell(&self, oracle: u32, idx: u64) -> B {
            let v = if oracle == ORACLE_TAIL { self.0.iter().find_map(|s| s.tail_cell(idx)) } else { None };
            B::from(v.unwrap_or(0))
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Cheat {
        None,
        /// `P_u += Q_u` on root `u` (its fraction + 1), the forged root kept through levels A and B.
        RootPlusOne(usize),
        /// +1 on child `h` of ragged level `v` (0 A, 1 B).
        LevelChild(usize, usize),
        /// +1 on value `x` of round `i` of ragged level `v`.
        LevelRound(usize, usize, usize),
        /// +1 on child `c` of deep layer `j`.
        DeepChild(usize, usize),
        /// +1 on value `x` of round `i` of deep layer `j`.
        RoundValue(usize, usize, usize),
    }

    /// Forgeries inside 1 unit: `(round, value)` and child.
    #[derive(Clone, Copy, Debug, Default)]
    struct Forge {
        round: Option<(usize, usize)>,
        child: Option<usize>,
    }

    impl Cheat {
        fn level(self, v: usize) -> Forge {
            match self {
                Cheat::LevelChild(lv, h) if lv == v => Forge { child: Some(h), ..Forge::default() },
                Cheat::LevelRound(lv, i, x) if lv == v => Forge { round: Some((i, x)), ..Forge::default() },
                _ => Forge::default(),
            }
        }
        fn deep(self, j: usize) -> Forge {
            match self {
                Cheat::DeepChild(cj, c) if cj == j => Forge { child: Some(c), ..Forge::default() },
                Cheat::RoundValue(rj, i, x) if rj == j => Forge { round: Some((i, x)), ..Forge::default() },
                _ => Forge::default(),
            }
        }
    }

    /// The public coins of 1 unit of a run.
    #[derive(Clone, Debug)]
    struct UnitRec {
        z: Vec<E>,
        lam: E,
        eps: E,
        point: Vec<E>,
        kr: E,
        xi: Option<E>,
    }

    struct Proved {
        pr: FtmStackProof,
        /// Values a clear arm would send: roots, children, layer claims, clear round sums, un-stack values.
        clear: Vec<E>,
        roots: Vec<[E; 2]>,
        sum_c: E,
        bottom: [E; 2],
        /// True children `(a0, a1, b0, b1)` of the last layer, its kappa and R-F groups.
        last_kids: [E; 4],
        last_kappa: E,
        last_u: [E; 4],
        /// Level A, level B, deep layers.
        units: Vec<UnitRec>,
    }

    /// 1 Form (b) unit: atoms `tabs` on the cube of `z`, `g` on the atoms,
    /// masks `u` (`+ kappa(X) u` on the last round), incoming shift `delta`,
    /// R-B frames from `g0`.
    struct Unit<'a> {
        tabs: Vec<Vec<E>>,
        z: &'a [E],
        g: &'a dyn Fn(&[E]) -> E,
        u: Vec<E>,
        delta: E,
        g0: u64,
    }

    struct UnitOut {
        mu_t: E,
        rounds: Vec<Vec<E>>,
        children: Vec<E>,
        point: Vec<E>,
        truth: Vec<E>,
        kr: E,
        eps: E,
    }

    fn frame_coefs(sim: &Sim, pslot: &[u64], g: u64, d: usize) -> Vec<E> {
        let at = sim.rel(sim.geom.round_cell(g));
        let cells: Vec<B> = (0..block_cells(d).expect("degree")).map(|c| B::from(pslot[at + c])).collect();
        eff_from_block_d::<E>(d, &cells).expect("block coefficients")
    }

    /// The prover of `unit_closing`: `h_i(X) = eps (cpre eq1(z_i, X) G_i(X) +
    /// 2^-(i+1) delta) + 2^(n-1-i) (P_i + s_i(X) + tail_i / 2)`.
    fn unit_prove<F: FsChain>(sim: &Sim, pslot: &[u64], un: Unit, f: Forge, clear: &mut Vec<E>, ch: &mut F) -> UnitOut {
        let Unit { mut tabs, z, g, u, delta, g0 } = un;
        let n = z.len();
        let degs = ftm_degs(n);
        let s: Vec<Vec<E>> = degs.iter().enumerate().map(|(i, &d)| frame_coefs(sim, pslot, g0 + i as u64, d)).collect();
        let e_l: Vec<E> = s.iter().map(|c| poly(c, E::zero()) + poly(c, E::one())).collect();
        let mu_t = eb(1u64 << (n - 1)) * e_l.iter().copied().sum::<E>();
        absorb_ext(ch, MSC_MU_T, &[mu_t]);
        let eps = E::challenge(ch, MSC_EPS);
        let inv2 = eb(2).inverse().expect("2");
        let (mut cpre, mut pre, mut inv_pow) = (E::one(), E::zero(), inv2);
        let (mut rounds, mut point) = (Vec::with_capacity(n), Vec::with_capacity(n));
        let mut at = vec![E::zero(); tabs.len()];
        for i in 0..n {
            let half = tabs[0].len() / 2;
            let w = eq_table(&z[i + 1..]);
            let last = i + 1 == n;
            let xs: &[u64] = if last { &[0, 2, 3, 4, 5] } else { &[0, 2, 3] };
            let tail: E = e_l[i + 1..].iter().copied().sum();
            let scale = eb(1u64 << (n - 1 - i));
            let mut msg = Vec::with_capacity(xs.len());
            for &x in xs {
                let (xe, ka) = (eb(x), kap(eb(x)));
                let gs = (0..half).fold(E::zero(), |acc, m| {
                    for (h, tb) in tabs.iter().enumerate() {
                        let v = lerp(tb[2 * m], tb[2 * m + 1], xe);
                        at[h] = if last { v + ka * u[h] } else { v };
                    }
                    acc + w[m] * g(&at)
                });
                if !last && x != 3 {
                    clear.push(gs);
                }
                let eq1 = (E::one() - z[i]) * (E::one() - xe) + z[i] * xe;
                msg.push(eps * (cpre * eq1 * gs + inv_pow * delta) + scale * (pre + poly(&s[i], xe) + tail * inv2));
            }
            if let Some((fi, fx)) = f.round {
                if fi == i {
                    msg[fx] += E::one();
                }
            }
            absorb_ext(ch, SC_ROUND, &msg);
            let r = E::challenge(ch, SC_CH);
            cpre *= (E::one() - z[i]) * (E::one() - r) + z[i] * r;
            pre += poly(&s[i], r);
            inv_pow *= inv2;
            for tb in tabs.iter_mut() {
                *tb = (0..half).map(|m| lerp(tb[2 * m], tb[2 * m + 1], r)).collect();
            }
            rounds.push(msg);
            point.push(r);
        }
        let truth: Vec<E> = tabs.iter().map(|tb| tb[0]).collect();
        let kr = kap(point[n - 1]);
        let mut children: Vec<E> = truth.iter().zip(&u).map(|(&v, &m)| v + kr * m).collect();
        if let Some(c) = f.child {
            children[c] += E::one();
        }
        absorb_ext(ch, FTM_CHILDREN, &children);
        UnitOut { mu_t, rounds, children, point, truth, kr, eps }
    }

    fn tree_levels(sim: &Sim) -> Vec<Vec<[E; 2]>> {
        let (k, depth) = (sim.k, sim.depth);
        let mut levels: Vec<Vec<[E; 2]>> = vec![Vec::new(); k + depth + 1];
        levels[k + depth] = sim.leaves.clone();
        for n in (k..k + depth).rev() {
            let up: Vec<[E; 2]> = (0..1usize << n).map(|y| combine(levels[n + 1][2 * y], levels[n + 1][2 * y + 1])).collect();
            levels[n] = up;
        }
        levels
    }

    /// Atoms of unit `idx` (0 level A, 1 level B, `2 + j` deep layer `j`).
    fn unit_tabs(sim: &Sim, pslot: &[u64], levels: &[Vec<[E; 2]>], roots: &[[E; 2]], idx: usize) -> Vec<Vec<E>> {
        let (k, t) = (sim.k, sim.t);
        let nk = 1usize << k;
        let c: Vec<E> = (0..nk).map(|u| if u < t { sim.rc(pslot, u, 0) } else { E::zero() }).collect();
        let d: Vec<E> = (0..nk).map(|u| if u < t { sim.rc(pslot, u, 1) } else { E::one() }).collect();
        match idx {
            0 => vec![(0..nk).map(|u| roots[u][0] + c[u] * roots[u][1]).collect(), (0..nk).map(|u| roots[u][1]).collect(), d],
            1 => vec![(0..nk).map(|u| roots[u][0]).collect(), (0..nk).map(|u| roots[u][1]).collect(), c],
            _ => {
                let n = k + idx - 2;
                let below = &levels[n + 1];
                (0..4)
                    .map(|cc| {
                        let (side, h) = (cc & 1, cc >> 1);
                        (0..1usize << n).map(|y| below[2 * y + h][side]).collect()
                    })
                    .collect()
            }
        }
    }

    fn unit_g(idx: usize, lam: E) -> Box<dyn Fn(&[E]) -> E> {
        match idx {
            0 => Box::new(move |a: &[E]| (a[0] + lam * a[1]) * a[2]),
            1 => Box::new(move |a: &[E]| a[0] + (a[2] + lam) * a[1]),
            _ => Box::new(move |a: &[E]| a[0] * a[3] + a[2] * a[1] + lam * a[1] * a[3]),
        }
    }

    /// Slot indices of the mask groups of unit `idx`, in atom order.
    fn mask_cells(sim: &Sim, idx: usize) -> Vec<usize> {
        let (k, g) = (sim.k, &sim.geom);
        match idx {
            0 => vec![sim.rel(g.group_cell(0, 0)), sim.rel(g.group_cell(0, 1)), sim.at_rc(g.rc_group_cell(k, 0))],
            1 => vec![sim.rel(g.group_cell(1, 0)), sim.rel(g.group_cell(1, 1)), sim.at_rc(g.rc_group_cell(k, 1))],
            _ => {
                let lv = idx as u64;
                [0, 2, 1, 3].iter().map(|&h| sim.rel(g.group_cell(lv, h))).collect()
            }
        }
    }

    fn frame0(k: usize, idx: usize) -> u64 {
        match idx {
            0 => 0,
            1 => k as u64,
            _ => 2 * k as u64 + ftm_first_round(k, idx - 2),
        }
    }

    /// The incoming shift of unit `idx` from the masks of unit `idx - 1` in `slot`.
    fn delta_of(sim: &Sim, slot: &[u64], recs: &[UnitRec], idx: usize) -> E {
        if idx == 0 {
            return E::zero();
        }
        let m: Vec<E> = mask_cells(sim, idx - 1).iter().map(|&c| Sim::ext_at(slot, c)).collect();
        let (prev, lam) = (&recs[idx - 1], recs[idx].lam);
        if idx <= 2 {
            return prev.kr * (m[0] + lam * m[1]);
        }
        let xi = prev.xi.expect("deep layer xi");
        let dp = prev.kr * ((E::one() - xi) * m[0] + xi * m[2]);
        let dq = prev.kr * ((E::one() - xi) * m[1] + xi * m[3]);
        dp + lam * dq
    }

    fn prove<F: FsChain>(sim: &Sim, pslot: &[u64], cheat: Cheat, ch: &mut F) -> Proved {
        let (k, t, depth) = (sim.k, sim.t, sim.depth);
        let levels = tree_levels(sim);
        let mut roots = levels[k].clone();
        if let Cheat::RootPlusOne(u) = cheat {
            let den = roots[u][1];
            roots[u][0] += den;
        }
        let mut clear: Vec<E> = roots[..t].iter().flat_map(|r| [r[0], r[1]]).collect();
        let (c, d): (Vec<E>, Vec<E>) = (0..t).map(|u| (sim.rc(pslot, u, 0), sim.rc(pslot, u, 1))).unzip();
        let broots: Vec<[E; 2]> =
            (0..t).map(|u| [(roots[u][0] + c[u] * roots[u][1]) * d[u], roots[u][1] * d[u]]).collect();
        let flat: Vec<E> = broots.iter().flat_map(|r| [r[0], r[1]]).collect();
        absorb_ext(ch, FTM_ROOTS, &flat);
        let zeta: Vec<E> = (0..k).map(|_| E::challenge(ch, FTM_ZETA)).collect();
        let mut units = Vec::with_capacity(depth + 2);
        let mut kids: Vec<Vec<E>> = Vec::with_capacity(2);
        let mut lv_out: Vec<(E, Vec<Vec<E>>)> = Vec::with_capacity(2);
        let mut z = zeta;
        for v in 0..2 {
            let lam = E::challenge(ch, FTM_LAM);
            units.push(UnitRec { z: z.clone(), lam, eps: E::zero(), point: Vec::new(), kr: E::zero(), xi: None });
            let u: Vec<E> = mask_cells(sim, v).iter().map(|&cc| Sim::ext_at(pslot, cc)).collect();
            let g = unit_g(v, lam);
            let delta = delta_of(sim, pslot, &units, v);
            let un = Unit { tabs: unit_tabs(sim, pslot, &levels, &roots, v), z: &z, g: &*g, u, delta, g0: frame0(k, v) };
            let o = unit_prove(sim, pslot, un, cheat.level(v), &mut clear, ch);
            clear.extend(o.truth.iter().copied());
            let rec = units.last_mut().expect("unit");
            (rec.eps, rec.point, rec.kr) = (o.eps, o.point.clone(), o.kr);
            z = o.point;
            kids.push(o.children);
            lv_out.push((o.mu_t, o.rounds));
        }
        let mut layers = Vec::with_capacity(depth);
        let (mut last_kids, mut last_kappa, mut last_u) = ([E::zero(); 4], E::zero(), [E::zero(); 4]);
        for j in 0..depth {
            let idx = 2 + j;
            let lam = E::challenge(ch, FTM_LAM);
            units.push(UnitRec { z: z.clone(), lam, eps: E::zero(), point: Vec::new(), kr: E::zero(), xi: None });
            let u: Vec<E> = mask_cells(sim, idx).iter().map(|&cc| Sim::ext_at(pslot, cc)).collect();
            let g = unit_g(idx, lam);
            let delta = delta_of(sim, pslot, &units, idx);
            let un = Unit { tabs: unit_tabs(sim, pslot, &levels, &roots, idx), z: &z, g: &*g, u: u.clone(), delta, g0: frame0(k, idx) };
            let o = unit_prove(sim, pslot, un, cheat.deep(j), &mut clear, ch);
            clear.extend(o.truth.iter().copied());
            let xi = E::challenge(ch, FTM_XI);
            let tr = &o.truth;
            clear.push(tr[0] + xi * (tr[2] - tr[0]));
            clear.push(tr[1] + xi * (tr[3] - tr[1]));
            last_kids = [tr[0], tr[2], tr[1], tr[3]];
            (last_kappa, last_u) = (o.kr, [u[0], u[2], u[1], u[3]]);
            let rec = units.last_mut().expect("unit");
            (rec.eps, rec.point, rec.kr, rec.xi) = (o.eps, o.point.clone(), o.kr, Some(xi));
            let mut zn = Vec::with_capacity(o.point.len() + 1);
            zn.push(xi);
            zn.extend_from_slice(&o.point);
            z = zn;
            layers.push(FtmLayer { mu_t: o.mu_t, rounds: o.rounds, children: [o.children[0], o.children[1], o.children[2], o.children[3]] });
        }
        let ez = eq_table(&z);
        let bottom = ez.iter().zip(&sim.leaves).fold([E::zero(); 2], |a, (&e, l)| [a[0] + e * l[0], a[1] + e * l[1]]);
        let el = eq_table(&z[..depth]);
        let nl = 1usize << depth;
        for tr in 0..t {
            let v = (0..nl).fold([E::zero(); 2], |a, x| {
                let l = sim.leaves[x + nl * tr];
                [a[0] + el[x] * l[0], a[1] + el[x] * l[1]]
            });
            clear.extend(v);
        }
        let lv = |v: usize| FtmLevel {
            mu_t: lv_out[v].0,
            rounds: lv_out[v].1.clone(),
            children: [kids[v][0], kids[v][1], kids[v][2]],
        };
        Proved {
            pr: FtmStackProof { broots, level_a: lv(0), level_b: lv(1), layers },
            clear,
            roots: roots[..t].to_vec(),
            sum_c: c.iter().copied().sum(),
            bottom,
            last_kids,
            last_kappa,
            last_u,
            units,
        }
    }

    /// A caller-owned one-tree layout for checking producer/reader composition
    /// on CPU with real masked sumchecks and a separately committed slot.
    pub(crate) struct SingleTreeFixture(Sim);

    impl SingleTreeFixture {
        pub(crate) fn new(depth: usize, geom: FtmGeom, seed: u64, center: E) -> Self {
            assert_eq!(geom.oracle, geom.rc_oracle);
            let k = ftm_k(1);
            let base = geom.rb;
            let end = geom.rc_group_cell(k, 1) + FTM_GROUP_CELLS;
            let mut sim = Sim {
                t: 1, k, depth, mode: Mode::LogUp, gamma: E::zero(), kinds: Vec::new(),
                cols: Vec::new(), leaves: vec![[E::zero(), E::one()]; 1 << (depth + k)],
                slot: vec![0; (end - base) as usize], base, tail: None, share: None, geom,
            };
            sim.fill_slot(seed);
            sim.set_rc(0, 0, center);
            Self(sim)
        }

        pub(crate) fn cells(&self) -> (u64, Vec<B>) {
            (self.0.base, self.0.slot.iter().copied().map(B::from).collect())
        }

        pub(crate) fn prove(mut self, leaves: &[[E; 2]], ch: &mut impl FsChain) -> FtmStackProof {
            assert_eq!(leaves.len(), 1 << self.0.depth);
            self.0.leaves[..leaves.len()].copy_from_slice(leaves);
            prove(&self.0, &self.0.slot, Cheat::None, ch).pr
        }
    }

    /// The composed verifier: the arm, then the form checks and the opening of every claim.
    fn composed(sim: &Sim, pr: &FtmStackProof) -> Result<(FtmStackOut, [u8; 32]), String> {
        let mut ch = chain();
        let out = verify_ft_stack_masked(sim.t, sim.depth, &sim.geom, pr, &|t, z| sim.leaf(t, z), &mut ch)
            .map_err(|r| format!("refused {}: {}", r.name, r.why))?;
        for (i, c) in out.claims.iter().enumerate() {
            let one = std::slice::from_ref(c);
            if check_forms_in(OpeningKind::Layer, one).is_none() {
                return Err(format!("claim {i} form {:?}", last_reject()));
            }
            if check_rows(sim, one).is_none() {
                return Err(format!("claim {i} opens false"));
            }
        }
        Ok((out, ch.digest()))
    }

    fn honest(t: usize, depth: usize, seed: u64, mode: Mode) -> (Sim, Proved, FtmStackOut) {
        let sim = Sim::new(seed, seed ^ 0xA5A5_A5A5, t, depth, slot_base(24), mode);
        let mut ch = chain();
        let pv = prove(&sim, &sim.slot, Cheat::None, &mut ch);
        let (out, dg) = composed(&sim, &pv.pr).unwrap_or_else(|e| panic!("honest T {t} depth {depth}: {e}"));
        assert_eq!(dg, ch.digest(), "prover and verifier transcripts end equal");
        (sim, pv, out)
    }

    fn hex(b: &[u8]) -> String {
        b.iter().map(|x| format!("{x:02x}")).collect()
    }

    /// 1 line per transcript event (`A` absorb, `S` squeeze: tag, bytes), then the digest.
    fn log_of(ev: &[Event], digest: &[u8; 32]) -> String {
        let mut s = String::new();
        for e in ev {
            let kind = if e.kind == KIND_ABSORB { 'A' } else { 'S' };
            s.push_str(&format!("{kind} {} {}\n", String::from_utf8_lossy(e.tag), hex(&e.bytes)));
        }
        s.push_str(&format!("D {}\n", hex(digest)));
        s
    }

    #[test]
    fn ftm_honest_stacks_k6_k8_k10_pass_with_exact_closings() {
        let mut runs = 0;
        for &(t, depth) in &[(47usize, 4usize), (64, 3), (234, 3), (1000, 2), (1, 3), (2, 2)] {
            let (sim, pv, out) = honest(t, depth, 0x51 + t as u64, Mode::LogUp);
            assert_eq!(out.claims.len(), 6 + depth);
            assert_eq!((out.zeta.len(), out.zeta_tree.len()), (depth, sim.k));
            assert!(out.checked > 2 * sim.k + depth);
            let truth: E = pv.roots.iter().map(|r| r[0] * r[1].inverse().expect("den")).sum();
            assert_eq!(out.blinded_sum - pv.sum_c, truth, "blinded sum = stack sum + sum c");
            let mut bad = sim.clone();
            let at = bad.at_rc(bad.geom.rc_cell(bad.k, 0, 1, 0));
            bad.slot[at] = bump(bad.slot[at]);
            assert_eq!(composed(&bad, &pv.pr).err(), Some(format!("claim {CLAIM_A_D} opens false")));
            runs += 1;
        }
        assert_eq!(runs, 6);
    }

    #[test]
    fn ftm_zk_sanity_fresh_masks_give_distinct_wires_and_no_clear_value() {
        let (t, depth) = (234, 3);
        let s1 = Sim::new(0x2C, 0x1001, t, depth, slot_base(24), Mode::LogUp);
        let s2 = Sim::new(0x2C, 0x2002, t, depth, slot_base(24), Mode::LogUp);
        assert_eq!(s1.leaves, s2.leaves, "1 witness, 2 mask draws");
        let run = |s: &Sim| {
            let mut ch = RecordingChain::new(chain());
            let pv = prove(s, &s.slot, Cheat::None, &mut ch);
            composed(s, &pv.pr).expect("honest run passes");
            (pv, ch.events)
        };
        let ((p1, e1), (p2, e2)) = (run(&s1), run(&s2));
        let allowed: [&[u8]; 4] = [b"ftm/roots", b"sc/round", b"ftm/children", b"msc/mu_t"];
        let wire = |ev: &[Event]| -> Vec<[u8; 24]> {
            ev.iter()
                .filter(|e| e.kind == KIND_ABSORB)
                .inspect(|e| assert!(allowed.contains(&e.tag), "absorb tag {:?}", String::from_utf8_lossy(e.tag)))
                .flat_map(|e| e.bytes.chunks_exact(24).map(|c| <[u8; 24]>::try_from(c).expect("24")))
                .collect()
        };
        let (w1, w2) = (wire(&e1), wire(&e2));
        assert_eq!(w1.len(), w2.len());
        assert_ne!(w1, w2);
        let (set1, set2): (HashSet<[u8; 24]>, HashSet<[u8; 24]>) = (w1.iter().copied().collect(), w2.iter().copied().collect());
        assert!(set1.is_disjoint(&set2), "no wire value repeats across 2 mask draws");
        let enc = |x: &E| <[u8; 24]>::try_from(ext_bytes(&[*x]).as_slice()).expect("24");
        let mut n = 0;
        for c in p1.clear.iter().chain(&p2.clear) {
            assert!(!set1.contains(&enc(c)) && !set2.contains(&enc(c)), "a clear value is on the wire");
            n += 1;
        }
        assert!(n > 2 * t, "clear values checked: {n}");
        eprintln!("ftm zk: {} wire values per run, {n} clear values absent", w1.len());
    }

    fn fold_all(mut tabs: Vec<Vec<E>>, r: &[E]) -> Vec<E> {
        for &ri in r {
            for tb in tabs.iter_mut() {
                let half = tb.len() / 2;
                *tb = (0..half).map(|m| lerp(tb[2 * m], tb[2 * m + 1], ri)).collect();
            }
        }
        tabs.iter().map(|tb| tb[0]).collect()
    }

    /// Clear round sums `G_i(X)`, `X = 0 ..= d_i`, at the challenges `r`.
    fn unit_sums(mut tabs: Vec<Vec<E>>, z: &[E], g: &dyn Fn(&[E]) -> E, u: &[E], r: &[E]) -> Vec<Vec<E>> {
        let n = z.len();
        let degs = ftm_degs(n);
        let mut at = vec![E::zero(); tabs.len()];
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let half = tabs[0].len() / 2;
            let w = eq_table(&z[i + 1..]);
            let last = i + 1 == n;
            let row: Vec<E> = (0..=degs[i] as u64)
                .map(|x| {
                    let (xe, ka) = (eb(x), kap(eb(x)));
                    (0..half).fold(E::zero(), |acc, m| {
                        for (h, tb) in tabs.iter().enumerate() {
                            let v = lerp(tb[2 * m], tb[2 * m + 1], xe);
                            at[h] = if last { v + ka * u[h] } else { v };
                        }
                        acc + w[m] * g(&at)
                    })
                })
                .collect();
            out.push(row);
            for tb in tabs.iter_mut() {
                *tb = (0..half).map(|m| lerp(tb[2 * m], tb[2 * m + 1], r[i])).collect();
            }
        }
        out
    }

    /// Node values of `D_i` with `s2 = s1 + D`: `D_0 = a_0 - C`, `D_i = a_i`,
    /// `a_i(X) = eps (cpre eq1(z_i, X) (G1 - G2)(X) + 2^-(i+1) dd) / 2^(n-1-i)`,
    /// `C = sum_l (a_l(0) + a_l(1)) / 2`, so `mu_t` and every message stay equal.
    fn mask_delta(g1: &[Vec<E>], g2: &[Vec<E>], z: &[E], r: &[E], eps: E, dd: E) -> Vec<Vec<E>> {
        let n = z.len();
        let inv2 = eb(2).inverse().expect("2");
        let (mut cpre, mut inv_pow) = (E::one(), inv2);
        let mut a: Vec<Vec<E>> = Vec::with_capacity(n);
        for i in 0..n {
            let iscale = eb(1u64 << (n - 1 - i)).inverse().expect("2^j");
            let row: Vec<E> = (0..g1[i].len())
                .map(|x| {
                    let xe = eb(x as u64);
                    let eq1 = (E::one() - z[i]) * (E::one() - xe) + z[i] * xe;
                    eps * (cpre * eq1 * (g1[i][x] - g2[i][x]) + inv_pow * dd) * iscale
                })
                .collect();
            a.push(row);
            cpre *= (E::one() - z[i]) * (E::one() - r[i]) + z[i] * r[i];
            inv_pow *= inv2;
        }
        let c = a.iter().map(|v| v[0] + v[1]).sum::<E>() * inv2;
        for v in a[0].iter_mut() {
            *v -= c;
        }
        a
    }

    /// The simulator of K-C2 design 5.2: masks of `s2` re-solved from the run
    /// `p1` on `s1` so that `s2`'s witness sends the same wire. Blinds c, d
    /// keep the blinded roots; per unit the masks absorb the child change,
    /// then the round polynomials absorb the round-sum change.
    fn resolve(s1: &Sim, p1: &Proved, s2: &mut Sim) -> usize {
        let k = s1.k;
        let (l1, l2) = (tree_levels(s1), tree_levels(s2));
        for u in 0..s1.t {
            let [bp, bq] = p1.pr.broots[u];
            let [p2, q2] = l2[k][u];
            let qi = q2.inverse().expect("Q != 0");
            let d2 = bq * qi;
            let c2 = (bp * d2.inverse().expect("d != 0") - p2) * qi;
            s2.set_rc(u, 0, c2);
            s2.set_rc(u, 1, d2);
        }
        let mut changed = 0;
        for (idx, rec) in p1.units.iter().enumerate() {
            let tabs1 = unit_tabs(s1, &s1.slot, &l1, &l1[k], idx);
            let tabs2 = unit_tabs(s2, &s2.slot, &l2, &l2[k], idx);
            let g = unit_g(idx, rec.lam);
            let cells = mask_cells(s1, idx);
            let u1: Vec<E> = cells.iter().map(|&c| Sim::ext_at(&s1.slot, c)).collect();
            let (f1, f2) = (fold_all(tabs1.clone(), &rec.point), fold_all(tabs2.clone(), &rec.point));
            let kinv = rec.kr.inverse().expect("kappa != 0");
            let u2: Vec<E> = (0..u1.len()).map(|h| u1[h] + (f1[h] - f2[h]) * kinv).collect();
            for (&c, &x) in cells.iter().zip(&u2) {
                s2.slot[c..c + 3].copy_from_slice(&words(x));
            }
            let dd = delta_of(s1, &s1.slot, &p1.units, idx) - delta_of(s2, &s2.slot, &p1.units, idx);
            let g1 = unit_sums(tabs1, &rec.z, &*g, &u1, &rec.point);
            let g2 = unit_sums(tabs2, &rec.z, &*g, &u2, &rec.point);
            let g0 = frame0(k, idx);
            for (i, dv) in mask_delta(&g1, &g2, &rec.z, &rec.point, rec.eps, dd).iter().enumerate() {
                let d = dv.len() - 1;
                let (s1c, dc) = (frame_coefs(s1, &s1.slot, g0 + i as u64, d), coefs_of(dv));
                changed += dc.iter().filter(|x| !x.is_zero()).count();
                let at = s1.rel(s1.geom.round_cell(g0 + i as u64));
                for e in 0..=d {
                    for (t, w) in words(s1c[e] + dc[e]).into_iter().enumerate() {
                        s2.slot[at + cell_in_block(d, e, t).expect("block cell")] = w;
                    }
                }
            }
        }
        changed
    }

    #[test]
    fn ftm_zk_simulator_t1_and_equal_root_pairs_give_1_wire_for_2_witnesses() {
        let mut cases = 0;
        for &(t, depth) in &[(1usize, 3usize), (4, 2), (8, 2)] {
            let base = slot_base(24);
            let o1 = Opts { all_n: true, pairs: t > 1, ..Opts::default() };
            let s1 = Sim::build(0xE1 + t as u64, 0xE2, t, depth, base, Mode::LogUp, o1);
            let o2 = Opts { all_n: true, ..Opts::default() };
            let mut s2 = Sim::build(0xE7 + t as u64, 0xE8, t, depth, base, Mode::LogUp, o2);
            let k = s1.k;
            let (l1, l2) = (tree_levels(&s1), tree_levels(&s2));
            for m in (0..t / 2).map(|m| 2 * m) {
                assert_eq!(l1[k][m][1], l1[k][m + 1][1], "W1: Q_2m = Q_2m+1");
                assert_ne!(l2[k][m][1], l2[k][m + 1][1], "W2: Q_2m != Q_2m+1");
            }
            assert_ne!(l1[k][0], l2[k][0], "2 witnesses, root 0 differs");

            let mut c1 = RecordingChain::new(chain());
            let p1 = prove(&s1, &s1.slot, Cheat::None, &mut c1);
            composed(&s1, &p1.pr).expect("W1 passes");
            let mut own = RecordingChain::new(chain());
            let p2_own = prove(&s2, &s2.slot, Cheat::None, &mut own);
            assert_ne!(p2_own.pr, p1.pr, "control: W2 on its own masks sends another wire");
            let changed = resolve(&s1, &p1, &mut s2);
            assert!(changed > 0, "the re-solve moves the round masks");
            let mut c2 = RecordingChain::new(chain());
            let p2 = prove(&s2, &s2.slot, Cheat::None, &mut c2);
            assert_eq!(p2.pr, p1.pr, "T {t}: W2 on re-solved masks sends W1's wire");
            assert_eq!(c2.events.len(), c1.events.len());
            assert!(c1.events.iter().zip(&c2.events).all(|(a, b)| a.kind == b.kind && a.tag == b.tag && a.bytes == b.bytes));
            assert_eq!(c1.digest(), c2.digest());
            composed(&s2, &p2.pr).expect("W2 on re-solved masks passes the composed verifier");

            // Controls: the clear round sums tell W1 from W2; the masked wire does not.
            let clear_sums = |s: &Sim, l: &[Vec<[E; 2]>], idx: usize| {
                let rec = &p1.units[idx];
                let u: Vec<E> = mask_cells(s, idx).iter().map(|&c| Sim::ext_at(&s.slot, c)).collect();
                unit_sums(unit_tabs(s, &s.slot, l, &l[k], idx), &rec.z, &*unit_g(idx, rec.lam), &u, &rec.point)
            };
            let (ga1, ga2) = (clear_sums(&s1, &l1, 0), clear_sums(&s2, &l2, 0));
            let (gb1, gb2) = (clear_sums(&s1, &l1, 1), clear_sums(&s2, &l2, 1));
            assert_ne!(ga1[0], ga2[0], "clear level A round 0 differs");
            let rho: Vec<E> = p1.pr.broots.iter().map(|r| r[0] * r[1].inverse().expect("den")).collect();
            let (lam_a, lam_b) = (p1.units[0].lam, p1.units[1].lam);
            let wa = &p1.pr.level_a.rounds[0];
            if t == 1 {
                let est = |g: &[E]| (g[0] - g[1] + lam_b) * (rho[0] + lam_b).inverse().expect("rho + lam");
                assert_eq!(est(&gb1[0]), l1[k][0][1], "clear level B gives Q_0 of W1");
                assert_eq!(est(&gb2[0]), l2[k][0][1], "clear level B gives Q_0 of W2");
                let wb = &p1.pr.level_b.rounds[0];
                let expect = p1.units[1].eps * (p1.pr.level_a.children[0] + lam_b * p1.pr.level_a.children[1]) + p1.pr.level_b.mu_t;
                let wire_est = est(&[wb[0], expect - wb[0]]);
                assert!(wire_est != l1[k][0][1] && wire_est != l2[k][0][1], "the masked wire gives neither Q_0");
            } else {
                let zh = eq_table(&p1.units[0].z[1..]);
                let pred: E = (0..t / 2)
                    .map(|m| {
                        let (lo, hi) = (2 * m, 2 * m + 1);
                        let q = |u: usize| p1.pr.broots[u][1];
                        zh[m] * (eb(2) * rho[hi] - rho[lo] + lam_a) * (eb(2) * q(hi) - q(lo))
                    })
                    .sum();
                assert_eq!(ga1[0][2], pred, "W1: clear G_A0(2) is the public predictor");
                assert_ne!(ga2[0][2], pred, "W2: the predictor fails");
                assert_ne!(wa[1], pred, "the masked h_A0(2) is not the predictor");
                let dd2 = |g: &[E]| g[2] - eb(2) * g[1] + g[0];
                assert!(dd2(&gb1[0]).is_zero(), "W1: clear level B second difference 0");
                assert!(!dd2(&gb2[0]).is_zero(), "W2: clear level B second difference not 0");
            }
            cases += 1;
            eprintln!("ftm zk simulator T {t}: {} events equal, {changed} mask coefficients moved", c1.events.len());
        }
        assert_eq!(cases, 3);
    }

    #[test]
    fn ftm_2_oracle_tail_holds_rc_claims_and_sum_c_is_0_across_stacks() {
        let (ta, tb) = (47usize, 13usize);
        let oa = Opts { tail: Some(0), ..Opts::default() };
        let ob = Opts { tail: Some(TAIL_CELLS), ..Opts::default() };
        let sa = Sim::build(0x7A, 0x7B, ta, 3, slot_base(24), Mode::LogUp, oa);
        let mut sb = Sim::build(0x7C, 0x7D, tb, 2, slot_base(25), Mode::LogUp, ob);
        assert_eq!((sa.geom.rc_oracle, sb.geom.rc_oracle), (ORACLE_TAIL, ORACLE_TAIL));
        let rest: E = (0..ta).map(|u| sa.rc(&sa.slot, u, 0)).sum::<E>() + (1..tb).map(|u| sb.rc(&sb.slot, u, 0)).sum::<E>();
        sb.set_rc(0, 0, -rest);
        let mut outs = Vec::new();
        for s in [&sa, &sb] {
            let pv = prove(s, &s.slot, Cheat::None, &mut chain());
            let (out, _) = composed(s, &pv.pr).expect("2-oracle stack passes");
            for c in [CLAIM_A_D, CLAIM_B_C] {
                assert!(out.claims[c].terms.iter().all(|x| x.oracle == ORACLE_TAIL), "claim {c} wholly on O_tail");
            }
            assert!(out.claims[CLAIM_A_SIGMA].terms.iter().all(|x| x.oracle == ORACLE_SLOT));
            let truth: E = pv.roots.iter().map(|r| r[0] * r[1].inverse().expect("den")).sum();
            outs.push((out.blinded_sum, truth));
        }
        let mut terms = ftm_c_sum_terms(&sa.geom, ta);
        terms.extend(ftm_c_sum_terms(&sb.geom, tb));
        let sum_c = LinClaim { terms, value: E::zero() }.canonical();
        assert!(sum_c.terms.iter().all(|x| x.oracle == ORACLE_TAIL));
        let both = [&sa, &sb];
        let one = std::slice::from_ref(&sum_c);
        assert!(check_forms_in(OpeningKind::Layer, one).is_some(), "sum c claim form");
        assert!(check_rows(&Tails(&both), one).is_some(), "sum c = 0 opens true");
        assert_eq!(outs[0].0 + outs[1].0, outs[0].1 + outs[1].1, "blinded sums add to the true sums");
        let mut bad = sb.clone();
        let at = bad.at_rc(bad.geom.rc_cell(bad.k, 3, 0, 1));
        bad.slot[at] = bump(bad.slot[at]);
        let both_bad = [&sa, &bad];
        assert!(check_rows(&Tails(&both_bad), one).is_none(), "control: 1 c cell off is refused");
        let single = Sim::new(0x7E, 0x7F, 9, 2, slot_base(24), Mode::LogUp);
        let sc: E = (0..9).map(|u| single.rc(&single.slot, u, 0)).sum();
        let c1 = LinClaim { terms: ftm_c_sum_terms(&single.geom, 9), value: sc }.canonical();
        assert!(check_rows(&single, std::slice::from_ref(&c1)).is_some(), "control: the terms open to sum c");
    }

    #[test]
    fn ftm_unstack_coalesces_a_column_shared_by_2_trees() {
        let o = Opts { share: Some((0, 2)), ..Opts::default() };
        let sim = Sim::build(0xC0, 0xC1, 5, 3, slot_base(24), Mode::LogUp, o);
        assert_eq!((sim.kinds[0], sim.kinds[2]), (b'N', b'C'));
        let pv = prove(&sim, &sim.slot, Cheat::None, &mut chain());
        let (out, _) = composed(&sim, &pv.pr).expect("shared column passes the composed verifier");
        let q = &out.claims[claim_unstack(sim.depth, 1)];
        let shared: Vec<&LinTerm<E>> = q.terms.iter().filter(|x| x.oracle == ORACLE_COLS && x.offset == 0).collect();
        assert_eq!(shared.len(), 1, "1 term for the shared column");
        let et = eq_table(&out.zeta_tree);
        assert_eq!(shared[0].coef, et[2] - et[0], "coefficients summed");
        let mut raw = q.clone();
        let i = raw.terms.iter().position(|x| x.oracle == ORACLE_COLS && x.offset == 0).expect("term");
        raw.terms[i].coef = -et[0];
        raw.terms.push(LinTerm { coef: et[2], ..raw.terms[i].clone() });
        let raw = raw.canonical();
        assert!(check_rows(&sim, std::slice::from_ref(&raw)).is_some(), "the split claim has the same value");
        assert!(check_forms_in(OpeningKind::Layer, std::slice::from_ref(&raw)).is_none());
        assert_eq!(last_reject(), Some(Site::LinRepeat), "control: without coalescing the key repeats");
        let cancel = vec![
            LinTerm { coef: E::one(), ..shared[0].clone() },
            LinTerm { coef: -E::one(), ..shared[0].clone() },
            LinTerm { coef: eb(3), offset: 8, ..shared[0].clone() },
        ];
        let kept = coalesce(cancel);
        assert_eq!((kept.len(), kept[0].offset), (1, 8), "zero sums dropped");
    }

    #[test]
    fn ftm_eight_forgery_classes_are_refused_on_the_composed_verifier() {
        let (t, depth) = (47, 4);
        let sim = Sim::new(0xF0, 0xF1, t, depth, slot_base(24), Mode::LogUp);
        let k = sim.k;
        let run = |s: &Sim, pslot: &[u64], cheat: Cheat| composed(s, &prove(s, pslot, cheat, &mut chain()).pr).err();
        assert_eq!(run(&sim, &sim.slot, Cheat::None), None, "honest control");
        let at = |c: usize| Some(format!("claim {c} opens false"));
        let bumped = |cell: usize| {
            let mut ps = sim.slot.clone();
            ps[cell] = bump(ps[cell]);
            ps
        };
        let rb_cell = |g: u64| sim.rel(sim.geom.round_cell(g)) + cell_in_block(3, 1, 0).expect("cell");
        let d0 = CLAIM_DEEP0;
        let mut caught = 0;
        // (1) wrong sum at a root: tree 5's fraction + 1
        assert_eq!(run(&sim, &sim.slot, Cheat::RootPlusOne(5)), at(d0));
        caught += 1;
        // (2) forged child at deep layer 1
        assert_eq!(run(&sim, &sim.slot, Cheat::DeepChild(1, 2)), at(d0 + 1));
        caught += 1;
        // (3) forged un-stack: a leaf off its committed column
        let mut bad = sim.clone();
        bad.leaves[3][1] += E::one();
        assert_eq!(run(&bad, &bad.slot, Cheat::None), at(claim_unstack(depth, 1)));
        caught += 1;
        // (4) tampered deep round coefficient: h(2) of deep layer 2, round 1
        assert_eq!(run(&sim, &sim.slot, Cheat::RoundValue(2, 1, 1)), at(d0 + 2));
        caught += 1;
        // (5) wrong deep mask word: R-F (layer 0 u_p1), R-B (layer 3 round 0)
        assert_eq!(run(&sim, &bumped(sim.rel(sim.geom.group_cell(2, 1))), Cheat::None), at(d0 + 1));
        assert_eq!(run(&sim, &bumped(rb_cell(frame0(k, 5))), Cheat::None), at(d0 + 3));
        caught += 1;
        // (6) tampered ragged round: level A round 0 h(2), level B last round h(4)
        assert_eq!(run(&sim, &sim.slot, Cheat::LevelRound(0, 0, 1)), at(CLAIM_A_SIGMA));
        assert_eq!(run(&sim, &sim.slot, Cheat::LevelRound(1, k - 1, 3)), at(CLAIM_B_SIGMA));
        caught += 1;
        // (7) forged ragged child: level A Z, level B X
        assert_eq!(run(&sim, &sim.slot, Cheat::LevelChild(0, 2)), at(CLAIM_A_SIGMA));
        assert_eq!(run(&sim, &sim.slot, Cheat::LevelChild(1, 0)), at(CLAIM_B_SIGMA));
        caught += 1;
        // (8) wrong ragged mask word: R-C d of unit 0, R-C home of level B c, R-F level A X, R-B level B round 0
        assert_eq!(run(&sim, &bumped(sim.at_rc(sim.geom.rc_cell(k, 0, 1, 0))), Cheat::None), at(CLAIM_A_D));
        assert_eq!(run(&sim, &bumped(sim.at_rc(sim.geom.rc_group_cell(k, 1))), Cheat::None), at(CLAIM_B_C));
        assert_eq!(run(&sim, &bumped(sim.rel(sim.geom.group_cell(0, 0))), Cheat::None), at(CLAIM_B_SIGMA));
        assert_eq!(run(&sim, &bumped(rb_cell(k as u64)), Cheat::None), at(CLAIM_B_SIGMA));
        caught += 1;
        assert_eq!(caught, 8);
    }

    #[test]
    fn ftm_unstack_claims_match_the_separate_unstack_checker() {
        let (sim, pv, out) = honest(234, 3, 0x77, Mode::Direct);
        let depth = sim.depth;
        let nl = 1u64 << depth;
        let last = 1 + depth as u64;
        let et = eq_table(&out.zeta_tree);
        let mut halves = Vec::with_capacity(2);
        for h in 0..2 {
            let c = &out.claims[claim_unstack(depth, h)];
            let (mut leaves, mut masks) = (Vec::new(), Vec::new());
            for tm in &c.terms {
                if tm.oracle == ORACLE_COLS {
                    leaves.push(((tm.offset / nl) as usize, tm.point.clone(), tm.coef));
                } else {
                    let j = (0..4).position(|g| sim.geom.group_cell(last, g) == tm.offset).expect("last layer group") % 2;
                    masks.push((j, tm.point.clone(), tm.coef));
                }
            }
            leaves.sort_by_key(|l| l.0);
            masks.sort_by_key(|m| m.0);
            let mut terms: Vec<unstack::Term> = leaves
                .into_iter()
                .map(|(t, point, coef)| unstack::Term { kind: unstack::Kind::Leaf(t), point, coef })
                .collect();
            terms.extend(masks.into_iter().map(|(j, point, coef)| unstack::Term { kind: unstack::Kind::Mask(j), point, coef }));
            let mut public_half = E::zero();
            for t in 0..sim.t {
                match (h, sim.leaf(t, &out.zeta).public) {
                    (0, Public::Num(v)) | (1, Public::Den(v)) => public_half += et[t] * v,
                    _ => {}
                }
            }
            let pads = if h == 1 { E::one() - et[..sim.t].iter().copied().sum::<E>() } else { E::zero() };
            halves.push(unstack::HalfClaim { public_half, pads, value: c.value, terms });
        }
        let lc = pv.pr.layers[depth - 1].children;
        let xi = out.zeta[0];
        let masked_pq = [lc[0] + xi * (lc[2] - lc[0]), lc[1] + xi * (lc[3] - lc[1])];
        let mut inst = unstack::Inst {
            kinds: sim.kinds.iter().map(|&b| b as char).collect(),
            zeta_tree: out.zeta_tree.clone(),
            zeta_leaf: out.zeta.clone(),
            true_pq: pv.bottom,
            kids: pv.last_kids,
            kappa_m: pv.last_kappa,
            u: pv.last_u,
            masked_pq,
            halves: [halves[0].clone(), halves[1].clone()],
        };
        let n = unstack::check_unstack(&inst).expect("the separate checker accepts both un-stack claims");
        assert!(n > sim.t, "equalities checked: {n}");
        inst.halves[1].terms[0].coef += E::one();
        assert!(unstack::check_unstack(&inst).is_err(), "control: an off coefficient is refused");
    }

    #[test]
    fn ftm_shapes_geometry_and_named_refusals() {
        let (sim, pv, _) = honest(47, 3, 0x91, Mode::LogUp);
        let vg = |g: &FtmGeom, depth: usize, pr: &FtmStackProof| {
            verify_ft_stack_masked(sim.t, depth, g, pr, &|t, z| sim.leaf(t, z), &mut chain()).err().map(|r| r.name)
        };
        let v = |pr: &FtmStackProof| vg(&sim.geom, sim.depth, pr);
        assert_eq!(v(&pv.pr), None, "control");
        let cases: Vec<(&str, Box<dyn Fn(&mut FtmStackProof)>, &str)> = vec![
            ("clear deep round", Box::new(|p| p.layers[0].rounds[0].truncate(2)), NAME_FTM_SHAPE),
            ("unraised last deep round", Box::new(|p| p.layers[1].rounds[6].truncate(3)), NAME_FTM_SHAPE),
            ("dropped blinded root", Box::new(|p| p.broots.truncate(46)), NAME_FTM_SHAPE),
            ("unraised ragged round", Box::new(|p| p.level_b.rounds[5].truncate(3)), NAME_FTM_SHAPE),
            ("form (a) ragged round", Box::new(|p| p.level_a.rounds[0].truncate(2)), NAME_FTM_SHAPE),
            ("missing deep layer", Box::new(|p| p.layers.truncate(2)), NAME_FTM_SHAPE),
            ("zero blinded denominator", Box::new(|p| p.broots[5][1] = E::zero()), NAME_FTM_ROOT_ZERO),
            ("raised round with an extra value", Box::new(|p| p.layers[2].rounds[7].push(E::one())), NAME_FTM_SHAPE),
        ];
        for (what, f, want) in &cases {
            let mut p = pv.pr.clone();
            f(&mut p);
            assert_eq!(v(&p), Some(*want), "{what}");
        }
        let g = sim.geom;
        let geoms: Vec<(&str, FtmGeom, Option<&str>)> = vec![
            ("R-B off 32", FtmGeom { rb: g.rb + 1, ..g }, Some(NAME_FTM_GEOM)),
            ("R-F off 4", FtmGeom { rf: g.rf + 2, ..g }, Some(NAME_FTM_GEOM)),
            ("R-C off 2^k", FtmGeom { rc: g.rc + 4, ..g }, Some(NAME_FTM_GEOM)),
            ("R-C on R-F", FtmGeom { rc: g.rf, ..g }, Some(NAME_FTM_GEOM)),
            ("R-F in R-B", FtmGeom { rf: g.rb + 32, ..g }, Some(NAME_FTM_GEOM)),
            ("R-B past 2^64", FtmGeom { rb: u64::MAX - 31, ..g }, Some(NAME_FTM_GEOM)),
            ("R-C on R-F of another oracle", FtmGeom { rc: g.rf, rc_oracle: ORACLE_TAIL, ..g }, None),
        ];
        for (what, gg, want) in &geoms {
            assert_eq!(vg(gg, sim.depth, &pv.pr), *want, "{what}");
        }
        let mut p0 = pv.pr.clone();
        p0.layers.clear();
        assert_eq!(vg(&g, 0, &p0), Some(NAME_FTM_SHAPE), "depth 0");
        let input = FtmClaim { z: vec![E::one()], p: E::zero(), q: E::one(), dp: MaskShift::default(), dq: MaskShift::default() };
        let deep0 = verify_ft_masked(&g, 2, 0, input, &[], &mut chain()).err().map(|r| r.name);
        assert_eq!(deep0, Some(NAME_FTM_SHAPE), "deep arm at depth 0");
        assert_eq!(cases.len() + geoms.len() + 2, 17);
    }

    fn kat(t: usize, depth: usize) -> (String, usize) {
        let sim = Sim::new(KAT_WSEED, KAT_MSEED, t, depth, 0, Mode::LogUp);
        let mut ch = RecordingChain::new(chain());
        let pv = prove(&sim, &sim.slot, Cheat::None, &mut ch);
        let dg = ch.digest();
        let (out, vd) = composed(&sim, &pv.pr).expect("KAT proof passes the composed verifier");
        assert_eq!(dg, vd);
        let log = log_of(&ch.events, &dg);
        let name = format!("ftm_kat_k{}_t{t}.txt", sim.k + depth);
        if let Ok(dir) = std::env::var("FTM_KAT_DIR") {
            std::fs::write(format!("{dir}/{name}"), &log).expect("KAT file");
        }
        eprintln!("{name}: {} events, {} claims, digest {}", ch.events.len(), out.claims.len(), hex(&dg));
        (log, ch.events.len())
    }

    #[test]
    fn ftm_cpu_kat_k14_replays_on_the_composed_verifier() {
        let (log, n) = kat(13, 10);
        assert!(n > 0 && log.ends_with('\n'));
    }

    #[test]
    #[ignore = "2^20 leaves: run by name for the GPU parity KAT"]
    fn ftm_cpu_kat_k20_replays_on_the_composed_verifier() {
        for (t, depth) in [(234, 12), (256, 12)] {
            let (log, n) = kat(t, depth);
            assert!(n > 0 && log.ends_with('\n'));
        }
    }

    #[test]
    #[ignore = "2^26 and 2^27 leaves: run by name for the GPU parity KAT"]
    fn ftm_cpu_kat_nv26_nv27_replays_on_the_composed_verifier() {
        for (t, depth) in [(1, 25), (234, 19)] {
            let (log, n) = kat(t, depth);
            assert!(n > 0 && log.ends_with('\n'));
        }
    }
}
