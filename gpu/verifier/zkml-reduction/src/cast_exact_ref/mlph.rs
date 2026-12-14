//! The full `mlp.h` cast DS at statement version 4 (spec v1.4.4 1.6.4 C3 and
//! 11.3 (e5)): the cast `delta_t` terms plus the 11 B1 terms under 1 lambda.
//! Not wired in. Generic over the challenge field (`E2` k = 2, `E3` k = 3).
//!
//! Summand: `eq(zeta, x) sum_t delta_t ell_t(x)` + the B1 summand of `b1.rs`.
//! The 2 parts add, so each round message is `s_b1(X) + s_cast(X)`.
//! Legs at `mlp.h`: `g1 = w - L`, `g2 = H - w`, width `R = F + 6`, `k =
//! ceil(R / 24)` limbs each; limbs `0 .. k-2` are committed columns, the top
//! limb is virtual (1.5.5). `ell_t` runs over g1 limbs, then g2 limbs.
//! Finals order: `OH, w, L, H, g1 limbs, g2 limbs, sig, v, t, l0, l1, l2,
//! P_hi, P_lo` (OH before w, lead ruling 9 Nov); only committed limbs appear.

use super::b1::*;
use super::fs::Chain;
use super::*;

pub const TAG_BATCH: &str = "cast/batch";

// ---------------------------------------------------------------------------
// The cast columns of the honest witness.

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CastCols {
    pub n_h: usize,
    /// Leg width `F + 6`.
    pub r: u32,
    /// Limbs per leg.
    pub k: usize,
    /// `L`, `H`: the table integers at `I(x)`, as signed integers.
    pub lo: Vec<i64>,
    pub hi: Vec<i64>,
    /// `g1 = w - L`, `g2 = H - w` (integers below `2^R`).
    pub g1: Vec<u64>,
    pub g2: Vec<u64>,
    /// `ell_t` per cell, `t = leg k + limb` (committed limbs, then the top).
    pub ell: Vec<Vec<u64>>,
}

/// The columns are functions of `mlp.h` (private weights): zeroed on drop,
/// also on a panic unwind (R-SC3).
impl Drop for CastCols {
    fn drop(&mut self) {
        use crate::wipe::scrub_vec;
        scrub_vec(&mut self.lo);
        scrub_vec(&mut self.hi);
        scrub_vec(&mut self.g1);
        scrub_vec(&mut self.g2);
        self.ell.iter_mut().for_each(scrub_vec);
    }
}

impl CastCols {
    pub fn n_trees(&self) -> usize {
        2 * self.k
    }
}

pub fn limbs_per_leg(f: u32) -> usize {
    limbs(f + 6).0 as usize
}

/// The cast columns from the B1 witness and the table `[F_lo, F]` (the row
/// of cell `x` is `I(x)`).
pub fn cast_cols(spec: CastSpec, wit: &B1Wit) -> CastCols {
    let c = &wit.cols;
    let tab = h_table(spec, c.f_lo, c.f);
    let n = wit.wi.len();
    let r = c.f + 6;
    let k = limbs_per_leg(c.f);
    // Filled in place: a refusal below unwinds through the scrubbing drop.
    let mut cc = CastCols {
        n_h: c.n_c + c.n_b,
        r,
        k,
        lo: vec![0i64; n],
        hi: vec![0i64; n],
        g1: vec![0u64; n],
        g2: vec![0u64; n],
        ell: vec![vec![0u64; n]; 2 * k],
    };
    for x in 0..n {
        let row = tab.rows[wit.idx[x] as usize];
        (cc.lo[x], cc.hi[x]) = (row.lo, row.hi);
        let (a, b) = (wit.wi[x] - row.lo as i128, row.hi as i128 - wit.wi[x]);
        assert!(a >= 0 && b >= 0, "w outside its fiber at cell {x}");
        assert!(a < 1i128 << r && b < 1i128 << r, "leg above 2^R at cell {x}");
        (cc.g1[x], cc.g2[x]) = (a as u64, b as u64);
        for (leg, g) in [(0usize, cc.g1[x]), (1, cc.g2[x])] {
            for (i, l) in limb_split(g, r).into_iter().enumerate() {
                cc.ell[leg * k + i][x] = l;
            }
        }
    }
    cc
}

/// [`cast_cols`] on the rayon workers, same columns (test
/// `cast_cols_par_equals_cast_cols`).
pub fn cast_cols_par(spec: CastSpec, wit: &B1Wit) -> CastCols {
    use rayon::prelude::*;
    const CH: usize = 1 << 12;
    let c = &wit.cols;
    let tab = h_table(spec, c.f_lo, c.f);
    let n = wit.wi.len();
    let r = c.f + 6;
    let k = limbs_per_leg(c.f);
    let mut cc = CastCols {
        n_h: c.n_c + c.n_b,
        r,
        k,
        lo: vec![0i64; n],
        hi: vec![0i64; n],
        g1: vec![0u64; n],
        g2: vec![0u64; n],
        ell: vec![vec![0u64; n]; 2 * k],
    };
    let CastCols { lo, hi, g1, g2, ell, .. } = &mut cc;
    lo.par_chunks_mut(CH)
        .zip(hi.par_chunks_mut(CH))
        .zip(g1.par_chunks_mut(CH))
        .zip(g2.par_chunks_mut(CH))
        .enumerate()
        .for_each(|(ci, (((lo, hi), g1), g2))| {
            for j in 0..lo.len() {
                let x = ci * CH + j;
                let row = tab.rows[wit.idx[x] as usize];
                (lo[j], hi[j]) = (row.lo, row.hi);
                let (a, b) = (wit.wi[x] - row.lo as i128, row.hi as i128 - wit.wi[x]);
                assert!(a >= 0 && b >= 0, "w outside its fiber at cell {x}");
                assert!(a < 1i128 << r && b < 1i128 << r, "leg above 2^R at cell {x}");
                (g1[j], g2[j]) = (a as u64, b as u64);
            }
        });
    for (leg, g) in [(0usize, &*g1), (1, &*g2)] {
        for i in 0..k {
            ell[leg * k + i].par_iter_mut().zip(g.par_iter()).for_each(|(e, &v)| *e = limb_at(v, r, i as u32));
        }
    }
    cc
}

/// The atoms of the cast part: `w, L, H`, g1 committed limbs, g2 committed
/// limbs, each a column of `2^n_h` cells.
pub fn cast_atom_cols(c: &B1Cols, cc: &CastCols) -> Vec<Vec<u64>> {
    let k = cc.k;
    let mut v = vec![c.w.clone(), cc.lo.iter().map(|&x| to_field(x as i128)).collect(), cc.hi.iter().map(|&x| to_field(x as i128)).collect()];
    for leg in 0..2 {
        for i in 0..k - 1 {
            v.push(cc.ell[leg * k + i].clone());
        }
    }
    v
}

pub fn n_cast_atoms(k: usize) -> usize {
    3 + 2 * (k - 1)
}

pub fn atom_names(k: usize) -> Vec<String> {
    let mut v: Vec<String> = ["OH", "w", "L", "H"].iter().map(|s| s.to_string()).collect();
    for leg in 1..=2 {
        for i in 0..k - 1 {
            v.push(format!("g{leg}_l{i}"));
        }
    }
    v.extend(["sig", "v", "t", "l0", "l1", "l2", "P_hi", "P_lo"].iter().map(|s| s.to_string()));
    v
}

/// `ell_t` for `t = 0 .. 2k-1` from the cast atoms `[w, L, H, limbs]`; the
/// top limbs are the virtual expressions of 1.5.5.
pub fn ell_of<E: Ext>(k: usize, a: &[E]) -> Vec<E> {
    let (w, l, h) = (a[0], a[1], a[2]);
    let inv = inv_mod(pow2(24 * (k as u32 - 1)));
    let mut out = Vec::with_capacity(2 * k);
    for leg in 0..2 {
        let mut rest = if leg == 0 { w.sub(l) } else { h.sub(w) };
        let lim = &a[3 + leg * (k - 1)..3 + (leg + 1) * (k - 1)];
        for (i, &x) in lim.iter().enumerate() {
            rest = rest.sub(x.scale(pow2(24 * i as u32)));
        }
        out.extend_from_slice(lim);
        out.push(rest.scale(inv));
    }
    out
}

/// `sum_t delta_t ell_t`; `mt = Some(t)`: `ell_t + 1` (term-level mutant).
pub fn cast_summand<E: Ext>(delta: &[E], k: usize, a: &[E], mt: Option<usize>) -> E {
    let ell = ell_of(k, a);
    (0..2 * k).fold(E::zero(), |s, t| {
        let e = if mt == Some(t) { ell[t].add(E::one()) } else { ell[t] };
        s.add(delta[t].mul(e))
    })
}

// ---------------------------------------------------------------------------
// The statement and the verifier.

#[derive(Clone, Debug)]
pub struct FullPub<E> {
    pub b1: B1Pub<E>,
    pub k: usize,
    /// `cast/batch`: `delta_t`, g1 limbs then g2 limbs.
    pub delta: Vec<E>,
    /// The range-derived `lambda_t` (1.6.4 C2), one per limb tree.
    pub lam_t: Vec<E>,
}

pub fn full_claim<E: Ext>(p: &FullPub<E>, lam: &[E; N_TERMS]) -> E {
    let cast = (0..2 * p.k).fold(E::zero(), |s, t| s.add(p.delta[t].mul(p.lam_t[t])));
    claim_of(lam, p.b1.f, p.b1.f_lo).add(cast)
}

/// `lambda_t = ell_t~(zeta)` of the honest columns.
pub fn honest_lambda_t<E: Ext>(cc: &CastCols, zeta: &[E]) -> Vec<E> {
    cc.ell.iter().map(|col| mle_base(col, zeta)).collect()
}

/// Full finals order from the B1 atoms and the cast atoms.
pub fn assemble_finals<E: Ext>(b1: &[E; N_ATOMS], cast: &[E]) -> Vec<E> {
    assert_eq!(b1[1], cast[0], "w final of the 2 parts");
    let mut v = vec![b1[0], b1[1]];
    v.extend_from_slice(&cast[1..]);
    v.extend_from_slice(&b1[2..]);
    v
}

pub fn split_finals<E: Ext>(f: &[E], k: usize) -> ([E; N_ATOMS], Vec<E>) {
    let nc = n_cast_atoms(k);
    assert_eq!(f.len(), N_ATOMS + nc - 1);
    let mut b1 = [E::zero(); N_ATOMS];
    b1[0] = f[0];
    b1[1] = f[1];
    b1[2..].copy_from_slice(&f[1 + nc..]);
    let mut cast = vec![f[1]];
    cast.extend_from_slice(&f[2..1 + nc]);
    (b1, cast)
}

pub fn ds_verify_full<E: Ext>(
    p: &FullPub<E>,
    lam: &[E; N_TERMS],
    sent: &[[E; 3]],
    rho: &[E],
    finals: &[E],
) -> Result<(), DsFail> {
    let n_h = p.b1.zeta.len();
    if p.b1.n_c > n_h || sent.len() != n_h || rho.len() != n_h || finals.len() != N_ATOMS + n_cast_atoms(p.k) - 1 {
        return Err(DsFail::Shape);
    }
    let mut exp = full_claim(p, lam);
    for j in 0..n_h {
        let s = [sent[j][0], exp.sub(sent[j][0]), sent[j][1], sent[j][2]];
        exp = interp3(&s, rho[j]);
    }
    let (b1, cast) = split_finals(finals, p.k);
    let e1 = eq_point(&p.b1.zeta, rho);
    let e2 = eq_point(&p.b1.zeta[p.b1.n_c..], &rho[p.b1.n_c..]);
    let v = summand(lam, c_of(p.b1.n_c), e1, e2, &b1, None).add(e1.mul(cast_summand(&p.delta, p.k, &cast, None)));
    if v == exp { Ok(()) } else { Err(DsFail::Final) }
}

// ---------------------------------------------------------------------------
// The provers.

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FullProof<E> {
    pub claim: E,
    pub evals: Vec<[E; 4]>,
    pub rho: Vec<E>,
    /// In `atom_names` order.
    pub finals: Vec<E>,
}

impl<E: Ext> FullProof<E> {
    pub fn sent(&self, j: usize) -> [E; 3] {
        let s = self.evals[j];
        [s[0], s[2], s[3]]
    }
}

fn lin3<E: Ext>(a0: E, a1: E) -> [E; 4] {
    let d = a1.sub(a0);
    [a0, a1, a1.add(d), a1.add(d).add(d)]
}

fn fold<E: Ext>(t: &[E], r: E) -> Vec<E> {
    (0..t.len() / 2).map(|i| t[2 * i].add(r.mul(t[2 * i + 1].sub(t[2 * i])))).collect()
}

/// The cast part as a round hook: `sum_x eq(zeta, x) sum_t delta_t ell_t(x)`
/// on full tables of `2^n_h` entries.
pub struct CastHook<E> {
    eq: Vec<E>,
    at: Vec<Vec<E>>,
    delta: Vec<E>,
    k: usize,
    mt: Option<usize>,
}

impl<E: Ext> CastHook<E> {
    pub fn new(p: &FullPub<E>, c: &B1Cols, cc: &CastCols, mt: Option<usize>) -> Self {
        let at = cast_atom_cols(c, cc).iter().map(|col| col.iter().map(|&x| E::from_base(x)).collect()).collect();
        CastHook { eq: eq_table(&p.b1.zeta), at, delta: p.delta.clone(), k: p.k, mt }
    }

    /// The cast atom finals once every round has folded.
    pub fn finals(&self) -> Vec<E> {
        assert_eq!(self.eq.len(), 1, "finals before the last round");
        self.at.iter().map(|t| t[0]).collect()
    }
}

impl<E: Ext> RoundHook<E> for CastHook<E> {
    fn round(&mut self) -> [E; 4] {
        let mut s = [E::zero(); 4];
        for m in 0..self.eq.len() / 2 {
            let e = lin3(self.eq[2 * m], self.eq[2 * m + 1]);
            let a: Vec<[E; 4]> = self.at.iter().map(|t| lin3(t[2 * m], t[2 * m + 1])).collect();
            for x in 0..4 {
                let atoms: Vec<E> = a.iter().map(|v| v[x]).collect();
                s[x] = s[x].add(e[x].mul(cast_summand(&self.delta, self.k, &atoms, self.mt)));
            }
        }
        s
    }

    fn fold(&mut self, r: E) {
        self.eq = fold(&self.eq, r);
        self.at = self.at.iter().map(|t| fold(t, r)).collect();
    }
}

/// The structured prover: the B1 structured prover with the cast hook.
pub fn ds_prove_full<E: Ext>(
    p: &FullPub<E>,
    cols: &B1Cols,
    cc: &CastCols,
    lam: &[E; N_TERMS],
    mt_cast: Option<usize>,
    ch: &mut dyn FnMut(&[E; 3]) -> E,
) -> FullProof<E> {
    let mut hook = CastHook::new(p, cols, cc, mt_cast);
    let b = ds_prove_hooked(&p.b1, cols, lam, &mut hook, ch);
    FullProof { claim: full_claim(p, lam), evals: b.evals, rho: b.rho, finals: assemble_finals(&b.finals, &hook.finals()) }
}

/// The direct prover over all `2^n_h` cells: small shapes, term-level
/// mutants of both parts (`mt_b1` in `summand`, `mt_cast` in `cast_summand`).
pub fn ds_prove_full_naive<E: Ext>(
    p: &FullPub<E>,
    cols: &B1Cols,
    cc: &CastCols,
    lam: &[E; N_TERMS],
    mt_b1: Option<usize>,
    mt_cast: Option<usize>,
    ch: &mut dyn FnMut(&[E; 3]) -> E,
) -> FullProof<E> {
    let n_h = p.b1.zeta.len();
    let (nc, c) = (p.b1.n_c, c_of(p.b1.n_c));
    let ex = |v: &[u64]| -> Vec<E> { (0..1usize << n_h).map(|x| E::from_base(v[x >> nc])).collect() };
    let to_e = |v: &[u64]| -> Vec<E> { v.iter().map(|&x| E::from_base(x)).collect() };
    let mut eq1 = eq_table(&p.b1.zeta);
    let mut eq2: Vec<E> = {
        let h = eq_table(&p.b1.zeta[nc..]);
        (0..1usize << n_h).map(|x| h[x >> nc]).collect()
    };
    let mut at: Vec<Vec<E>> = vec![
        to_e(&cols.oh),
        to_e(&cols.w),
        ex(&cols.sig),
        ex(&cols.v),
        ex(&cols.t),
        ex(&cols.l0),
        ex(&cols.l1),
        ex(&cols.l2),
        ex(&cols.p_hi),
        ex(&cols.p_lo),
    ];
    let nb1 = at.len();
    at.extend(cast_atom_cols(cols, cc).iter().map(|col| to_e(col)));
    let (mut evals, mut rho) = (Vec::new(), Vec::new());
    for _ in 0..n_h {
        let half = eq1.len() / 2;
        let mut s = [E::zero(); 4];
        for m in 0..half {
            let (a1, a2) = (lin3(eq1[2 * m], eq1[2 * m + 1]), lin3(eq2[2 * m], eq2[2 * m + 1]));
            let a: Vec<[E; 4]> = at.iter().map(|t| lin3(t[2 * m], t[2 * m + 1])).collect();
            for x in 0..4 {
                let b1: [E; N_ATOMS] = std::array::from_fn(|k| a[k][x]);
                let ca: Vec<E> = (nb1..a.len()).map(|k| a[k][x]).collect();
                let v = summand(lam, c, a1[x], a2[x], &b1, mt_b1).add(a1[x].mul(cast_summand(&p.delta, p.k, &ca, mt_cast)));
                s[x] = s[x].add(v);
            }
        }
        let r = ch(&[s[0], s[2], s[3]]);
        evals.push(s);
        rho.push(r);
        eq1 = fold(&eq1, r);
        eq2 = fold(&eq2, r);
        at = at.iter().map(|t| fold(t, r)).collect();
    }
    let b1: [E; N_ATOMS] = std::array::from_fn(|k| at[k][0]);
    let cast: Vec<E> = (nb1..at.len()).map(|k| at[k][0]).collect();
    FullProof { claim: full_claim(p, lam), evals, rho, finals: assemble_finals(&b1, &cast) }
}

// ---------------------------------------------------------------------------
// The transcript of the KAT.

pub const TAG_ZETA: &str = "d1/zeta";
pub const TAG_HB1: &str = "cast/hb1";
pub const TAG_ROUND: &str = "sc/round";
pub const TAG_CH: &str = "sc/ch";
pub const TAG_FINALS: &str = "sc/finals";

fn ext_bytes<E: Ext>(xs: &[E]) -> Vec<u8> {
    xs.iter().flat_map(|x| x.coords()).flat_map(|c| c.to_le_bytes()).collect()
}

fn squeeze_e<E: Ext>(ch: &mut Chain, tag: &str) -> E {
    E::from_coords(&ch.squeeze_coords(tag, E::K as u32).unwrap())
}

#[derive(Clone, Debug)]
pub struct FullScripted<E> {
    pub pubs: FullPub<E>,
    pub lam: [E; N_TERMS],
    pub proof: FullProof<E>,
    pub digest: [u8; 32],
}

/// The whole DS on a chain seeded by `label`: `zeta` (tag `d1/zeta`, test
/// only), `cast/batch` x 2k (`delta_t`), `cast/hb1` x 11, per round absorb
/// `sc/round` of `[s(0), s(2), s(3)]` and squeeze `sc/ch`, then absorb
/// `sc/finals` of all finals. `mt_cast`: a cast term mutant in the prover.
pub fn run_full_scripted<E: Ext>(label: &str, cols: &B1Cols, cc: &CastCols, mt_cast: Option<usize>) -> FullScripted<E> {
    let mut chain = Chain::init(label.as_bytes(), 0, E::FIELD_ID, &[0u8; 32]);
    let n_h = cols.n_c + cols.n_b;
    let zeta: Vec<E> = (0..n_h).map(|_| squeeze_e::<E>(&mut chain, TAG_ZETA)).collect();
    let delta: Vec<E> = (0..cc.n_trees()).map(|_| squeeze_e::<E>(&mut chain, TAG_BATCH)).collect();
    let lam: [E; N_TERMS] = std::array::from_fn(|_| squeeze_e::<E>(&mut chain, TAG_HB1));
    let lam_t = honest_lambda_t(cc, &zeta);
    let b1 = B1Pub { n_c: cols.n_c, n_b: cols.n_b, zeta, f: cols.f, f_lo: cols.f_lo };
    let pubs = FullPub { b1, k: cc.k, delta, lam_t };
    let proof = {
        let mut f = |s: &[E; 3]| {
            chain.absorb(TAG_ROUND, &ext_bytes(s)).unwrap();
            squeeze_e::<E>(&mut chain, TAG_CH)
        };
        ds_prove_full(&pubs, cols, cc, &lam, mt_cast, &mut f)
    };
    chain.absorb(TAG_FINALS, &ext_bytes(&proof.finals)).unwrap();
    FullScripted { pubs, lam, proof, digest: chain.digest() }
}
