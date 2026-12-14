//! `mlp.h` form B1 at statement version 4: the prover-side CPU reference.
//! Spec v1.4.4 rows B1-T1..T16 (11.3 (e)), lemma RSND/p_b1_hpay.txt rev 2.
//! Not wired in. Generic over the challenge field (`E2` k = 2, `E3` k = 3).
//!
//! Scope of the DS here: the 11 B1 terms only (11.3 (e5)). The cast's own
//! `delta_t` terms share the DS and add linearly, so a full message is the
//! sum of the 2 parts. Round form (b): each round sends `s(0), s(2), s(3)`.

use super::epilogue::E2;
use super::fs::{Chain, FIELD_ID_GL2, FIELD_ID_GL3};
use super::v14::{HTable, E3};
use super::*;
use crate::wipe::SecretVec;

// ---------------------------------------------------------------------------
// The challenge field.

pub trait Ext: Copy + PartialEq + std::fmt::Debug {
    const K: usize;
    const FIELD_ID: u32;
    fn zero() -> Self;
    fn one() -> Self;
    fn from_base(b: u64) -> Self;
    fn add(self, o: Self) -> Self;
    fn sub(self, o: Self) -> Self;
    fn mul(self, o: Self) -> Self;
    fn scale(self, s: u64) -> Self;
    fn coords(self) -> Vec<u64>;
    fn from_coords(c: &[u64]) -> Self;
}

impl Ext for E2 {
    const K: usize = 2;
    const FIELD_ID: u32 = FIELD_ID_GL2;
    fn zero() -> Self {
        E2::ZERO
    }
    fn one() -> Self {
        E2::ONE
    }
    fn from_base(b: u64) -> Self {
        E2([b, 0])
    }
    fn add(self, o: Self) -> Self {
        E2::add(self, o)
    }
    fn sub(self, o: Self) -> Self {
        E2::sub(self, o)
    }
    fn mul(self, o: Self) -> Self {
        E2::mul(self, o)
    }
    fn scale(self, s: u64) -> Self {
        E2::scale(self, s)
    }
    fn coords(self) -> Vec<u64> {
        self.0.to_vec()
    }
    fn from_coords(c: &[u64]) -> Self {
        E2([c[0], c[1]])
    }
}

impl Ext for E3 {
    const K: usize = 3;
    const FIELD_ID: u32 = FIELD_ID_GL3;
    fn zero() -> Self {
        E3::ZERO
    }
    fn one() -> Self {
        E3::ONE
    }
    fn from_base(b: u64) -> Self {
        E3([b, 0, 0])
    }
    fn add(self, o: Self) -> Self {
        E3::add(self, o)
    }
    fn sub(self, o: Self) -> Self {
        E3::sub(self, o)
    }
    fn mul(self, o: Self) -> Self {
        E3::mul(self, o)
    }
    fn scale(self, s: u64) -> Self {
        E3::scale(self, s)
    }
    fn coords(self) -> Vec<u64> {
        self.0.to_vec()
    }
    fn from_coords(c: &[u64]) -> Self {
        E3([c[0], c[1], c[2]])
    }
}

/// `eq(r, x)` for every `x`; variable 0 is the lowest index bit.
pub fn eq_table<E: Ext>(r: &[E]) -> Vec<E> {
    let mut e = vec![E::one()];
    for (i, &ri) in r.iter().enumerate() {
        let mut next = vec![E::zero(); e.len() * 2];
        for (x, &v) in e.iter().enumerate() {
            next[x] = v.mul(E::one().sub(ri));
            next[x | (1 << i)] = v.mul(ri);
        }
        e = next;
    }
    e
}

/// `eq(a, b)` of 2 points of equal length.
pub fn eq_point<E: Ext>(a: &[E], b: &[E]) -> E {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(E::one(), |acc, (&x, &y)| {
        acc.mul(x.mul(y).add(E::one().sub(x).mul(E::one().sub(y))))
    })
}

/// MLE of a base-field column at a point.
pub fn mle_base<E: Ext>(t: &[u64], r: &[E]) -> E {
    assert_eq!(t.len(), 1 << r.len());
    eq_table(r).iter().zip(t).fold(E::zero(), |a, (e, &v)| a.add(e.scale(v)))
}

fn pow_mod(mut b: u64, mut e: u32) -> u64 {
    let mut acc = 1u64;
    while e > 0 {
        if e & 1 == 1 {
            acc = mul_mod(acc, b);
        }
        b = mul_mod(b, b);
        e >>= 1;
    }
    acc
}

pub fn pow2(n: u32) -> u64 {
    pow_mod(2, n)
}

// ---------------------------------------------------------------------------
// Public values, screens and refusals (11.3 (e1)).

pub const NAME_BLOCK_LOW: &str = "mlp.h block frac below 10";
pub const NAME_F_OUT: &str = "mlp.h frac F outside [10, 53]";
pub const NAME_ORDER: &str = "mlp.h frac range inverted";

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum B1Refuse {
    /// `F_lo < 10`: the first block with `f_b < 10` (an all-zero block too).
    BlockFracBelow10 { block: usize },
    /// `F` outside `[10, 53]`.
    FracOutside,
    /// `F_lo > F`.
    RangeInverted,
}

impl B1Refuse {
    pub fn name(&self) -> &'static str {
        match self {
            B1Refuse::BlockFracBelow10 { .. } => NAME_BLOCK_LOW,
            B1Refuse::FracOutside => NAME_F_OUT,
            B1Refuse::RangeInverted => NAME_ORDER,
        }
    }
}

/// The 3 P1 screens in their order; the first failing one is the refusal.
pub fn screen(f_lo: u32, f: u32) -> Result<(), B1Refuse> {
    if f_lo < F_MIN {
        return Err(B1Refuse::BlockFracBelow10 { block: 0 });
    }
    if !(F_MIN..=F_MAX).contains(&f) {
        return Err(B1Refuse::FracOutside);
    }
    if f_lo > f {
        return Err(B1Refuse::RangeInverted);
    }
    Ok(())
}

/// Least `f >= 0` with `m <= 448 << f` (`m` an absolute value).
pub fn opf(m: u128) -> u32 {
    let mut f = 0;
    while m > 448u128 << f {
        f += 1;
    }
    f
}

// ---------------------------------------------------------------------------
// The witness (11.3 (e3)).

/// The committed columns as base-field residues. `oh` and `w` have `2^n_h`
/// cells (block `b`, in-block cell `i` at `b * 2^n_c + i`); the others have
/// `2^n_b` entries.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct B1Cols {
    pub n_c: usize,
    pub n_b: usize,
    pub f: u32,
    pub f_lo: u32,
    pub w: Vec<u64>,
    pub oh: Vec<u64>,
    pub sig: Vec<u64>,
    pub v: Vec<u64>,
    pub t: Vec<u64>,
    pub l0: Vec<u64>,
    pub l1: Vec<u64>,
    pub l2: Vec<u64>,
    pub p_hi: Vec<u64>,
    pub p_lo: Vec<u64>,
}

#[derive(Clone, Debug, Default)]
pub struct B1Wit {
    pub cols: B1Cols,
    /// The integer tensor `W` (the cast's virtual input).
    pub wi: Vec<i128>,
    pub fb: Vec<u32>,
    /// In-block cell of `x*_b` (the first maximum of `|W|`).
    pub xstar: Vec<usize>,
    /// fp8 code of every cell at its block frac.
    pub codes: Vec<u8>,
    /// `I(x) = 256 (f_b - F_lo) + c(x)`.
    pub idx: Vec<u32>,
}

/// Every column is a function of `mlp.h` (private weights): zeroed on drop,
/// also on a panic unwind (R-SC3).
impl Drop for B1Cols {
    fn drop(&mut self) {
        use crate::wipe::scrub_vec;
        for v in [
            &mut self.w, &mut self.oh, &mut self.sig, &mut self.v, &mut self.t, &mut self.l0, &mut self.l1,
            &mut self.l2, &mut self.p_hi, &mut self.p_lo,
        ] {
            scrub_vec(v);
        }
    }
}

/// As [`B1Cols`]: `wi`, the block argmax, the codes and the index are private.
impl Drop for B1Wit {
    fn drop(&mut self) {
        use crate::wipe::scrub_vec;
        scrub_vec(&mut self.wi);
        scrub_vec(&mut self.fb);
        scrub_vec(&mut self.xstar);
        scrub_vec(&mut self.codes);
        scrub_vec(&mut self.idx);
    }
}

pub const LIMB_W: [u32; 3] = [24, 24, 14];

pub fn leg_limbs(leg: u64) -> [u64; 3] {
    assert!(leg < 1u64 << 62, "leg above 62 bits");
    [leg & ((1 << 24) - 1), (leg >> 24) & ((1 << 24) - 1), leg >> 48]
}

/// The honest witness of one layer from its `mlp.h` integer tensor `wi`
/// (`2^(n_c + n_b)` cells). Ties of `|W|` inside a block: the first cell.
pub fn build(spec: CastSpec, n_c: usize, wi: &[i128]) -> Result<B1Wit, B1Refuse> {
    assert!(wi.len().is_power_of_two() && wi.len() >= 1 << n_c);
    let nb_cells = 1usize << n_c;
    let nblocks = wi.len() / nb_cells;
    let n_b = nblocks.trailing_zeros() as usize;
    let mut fb = Vec::with_capacity(nblocks);
    let mut xstar = SecretVec::with_capacity(nblocks);
    for b in 0..nblocks {
        let blk = &wi[b * nb_cells..(b + 1) * nb_cells];
        let mut best = 0usize;
        for (i, x) in blk.iter().enumerate() {
            if x.unsigned_abs() > blk[best].unsigned_abs() {
                best = i;
            }
        }
        xstar.push(best);
        fb.push(opf(blk[best].unsigned_abs()));
    }
    if let Some(block) = fb.iter().position(|&f| f < F_MIN) {
        return Err(B1Refuse::BlockFracBelow10 { block });
    }
    let (f_lo, f) = (*fb.iter().min().unwrap(), *fb.iter().max().unwrap());
    screen(f_lo, f)?;
    let mut c = B1Cols {
        n_c,
        n_b,
        f,
        f_lo,
        w: wi.iter().map(|&x| to_field(x)).collect(),
        oh: vec![0; wi.len()],
        sig: vec![0; nblocks],
        v: vec![0; nblocks],
        t: vec![0; nblocks],
        l0: vec![0; nblocks],
        l1: vec![0; nblocks],
        l2: vec![0; nblocks],
        p_hi: vec![0; nblocks],
        p_lo: vec![0; nblocks],
    };
    let mut codes = SecretVec::new(vec![0u8; wi.len()]);
    let mut idx = SecretVec::new(vec![0u32; wi.len()]);
    for b in 0..nblocks {
        let xs = xstar[b];
        let m = wi[b * nb_cells + xs];
        c.oh[b * nb_cells + xs] = 1;
        c.sig[b] = (m < 0) as u64;
        c.v[b] = to_field(m);
        c.t[b] = pow2(fb[b]);
        let leg = m.unsigned_abs() - (224u128 << fb[b]) - 1;
        let l = leg_limbs(leg as u64);
        (c.l0[b], c.l1[b], c.l2[b]) = (l[0], l[1], l[2]);
        for i in 0..nb_cells {
            let x = b * nb_cells + i;
            let code = v14::cast_fp8(spec, fb[b], false, wi[x]).expect("|W| <= 448 << f_b");
            codes[x] = code;
            idx[x] = 256 * (fb[b] - f_lo) + code as u32;
        }
    }
    c.p_hi[fb.iter().position(|&x| x == f).unwrap()] = 1;
    c.p_lo[fb.iter().position(|&x| x == f_lo).unwrap()] = 1;
    Ok(B1Wit { cols: c, wi: wi.to_vec(), fb, xstar: xstar.into_inner(), codes: codes.into_inner(), idx: idx.into_inner() })
}


/// [`build`] on the rayon workers, same witness (test `build_fast_equals_build`);
/// `keep_wi = false` leaves `B1Wit::wi` empty (only `cast_cols` and the host
/// relation checks read it). The prover's staging path; `build` stays the
/// serial reference.
pub fn build_fast(spec: CastSpec, n_c: usize, wi: &[i128], keep_wi: bool) -> Result<B1Wit, B1Refuse> {
    use rayon::prelude::*;
    assert!(wi.len().is_power_of_two() && wi.len() >= 1 << n_c);
    let nb_cells = 1usize << n_c;
    let nblocks = wi.len() / nb_cells;
    let n_b = nblocks.trailing_zeros() as usize;
    let (xstar, fb): (Vec<usize>, Vec<u32>) = wi
        .par_chunks(nb_cells)
        .map(|blk| {
            let mut best = 0usize;
            for (i, x) in blk.iter().enumerate() {
                if x.unsigned_abs() > blk[best].unsigned_abs() {
                    best = i;
                }
            }
            (best, opf(blk[best].unsigned_abs()))
        })
        .unzip();
    let xstar = SecretVec::new(xstar);
    if let Some(block) = fb.iter().position(|&f| f < F_MIN) {
        return Err(B1Refuse::BlockFracBelow10 { block });
    }
    let (f_lo, f) = (*fb.iter().min().unwrap(), *fb.iter().max().unwrap());
    screen(f_lo, f)?;
    let mut c = B1Cols {
        n_c,
        n_b,
        f,
        f_lo,
        w: wi.par_iter().map(|&x| to_field(x)).collect(),
        oh: vec![0; wi.len()],
        sig: vec![0; nblocks],
        v: vec![0; nblocks],
        t: vec![0; nblocks],
        l0: vec![0; nblocks],
        l1: vec![0; nblocks],
        l2: vec![0; nblocks],
        p_hi: vec![0; nblocks],
        p_lo: vec![0; nblocks],
    };
    let mut codes = SecretVec::new(vec![0u8; wi.len()]);
    let mut idx = SecretVec::new(vec![0u32; wi.len()]);
    codes
        .par_chunks_mut(nb_cells)
        .zip(idx.par_chunks_mut(nb_cells))
        .zip(wi.par_chunks(nb_cells))
        .enumerate()
        .for_each(|(b, ((cb, ib), wb))| {
            for i in 0..nb_cells {
                let code = v14::cast_fp8(spec, fb[b], false, wb[i]).expect("|W| <= 448 << f_b");
                cb[i] = code;
                ib[i] = 256 * (fb[b] - f_lo) + code as u32;
            }
        });
    for b in 0..nblocks {
        let xs = xstar[b];
        let m = wi[b * nb_cells + xs];
        c.oh[b * nb_cells + xs] = 1;
        c.sig[b] = (m < 0) as u64;
        c.v[b] = to_field(m);
        c.t[b] = pow2(fb[b]);
        let leg = m.unsigned_abs() - (224u128 << fb[b]) - 1;
        let l = leg_limbs(leg as u64);
        (c.l0[b], c.l1[b], c.l2[b]) = (l[0], l[1], l[2]);
    }
    c.p_hi[fb.iter().position(|&x| x == f).unwrap()] = 1;
    c.p_lo[fb.iter().position(|&x| x == f_lo).unwrap()] = 1;
    let wi = if keep_wi { wi.to_vec() } else { Vec::new() };
    Ok(B1Wit { cols: c, wi, fb, xstar: xstar.into_inner(), codes: codes.into_inner(), idx: idx.into_inner() })
}


// ---------------------------------------------------------------------------
// The relation R-B1 at the field level (Z1..Z6, S1..S4, RG) and the POW tie.

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RelFail {
    Z1 { cell: usize },
    Z2 { block: usize },
    Z3 { block: usize },
    Z4 { block: usize },
    Z5 { block: usize },
    Z6Hi { block: usize },
    Z6Lo { block: usize },
    S1,
    S2,
    S3,
    S4,
    Range { limb: usize, block: usize },
    Pow { cell: usize },
}

/// `Z5` of one block: `(1 - 2 sig) v - 224 t - 1 - l0 - 2^24 l1 - 2^48 l2`.
pub fn z5_of(sig: u64, v: u64, t: u64, l0: u64, l1: u64, l2: u64) -> u64 {
    let s = sub_mod(1, mul_mod(2, sig));
    let x = sub_mod(mul_mod(s, v), mul_mod(224, t));
    let x = sub_mod(x, 1);
    let x = sub_mod(x, l0);
    let x = sub_mod(x, mul_mod(1 << 24, l1));
    sub_mod(x, mul_mod(pow2(48), l2))
}

/// The relation on the committed columns (every term of 11.3 (e4) except
/// the LS tie, which `check_pow` covers). First failure in the listed order.
pub fn check_relation(c: &B1Cols) -> Result<(), RelFail> {
    let (nc, nbk) = (1usize << c.n_c, 1usize << c.n_b);
    for (x, &o) in c.oh.iter().enumerate() {
        if mul_mod(o, sub_mod(o, 1)) != 0 {
            return Err(RelFail::Z1 { cell: x });
        }
    }
    for b in 0..nbk {
        let blk = b * nc..(b + 1) * nc;
        let s = c.oh[blk.clone()].iter().fold(0, |a, &o| add_mod(a, o));
        if s != 1 {
            return Err(RelFail::Z2 { block: b });
        }
        let sw = blk.clone().fold(0, |a, x| add_mod(a, mul_mod(c.oh[x], c.w[x])));
        if sw != c.v[b] {
            return Err(RelFail::Z3 { block: b });
        }
        if mul_mod(c.sig[b], sub_mod(c.sig[b], 1)) != 0 {
            return Err(RelFail::Z4 { block: b });
        }
        if z5_of(c.sig[b], c.v[b], c.t[b], c.l0[b], c.l1[b], c.l2[b]) != 0 {
            return Err(RelFail::Z5 { block: b });
        }
        if mul_mod(c.p_hi[b], sub_mod(c.p_hi[b], 1)) != 0 {
            return Err(RelFail::Z6Hi { block: b });
        }
        if mul_mod(c.p_lo[b], sub_mod(c.p_lo[b], 1)) != 0 {
            return Err(RelFail::Z6Lo { block: b });
        }
    }
    let sum = |v: &[u64]| v.iter().fold(0, |a, &x| add_mod(a, x));
    let dot = |p: &[u64]| p.iter().zip(&c.t).fold(0, |a, (&x, &y)| add_mod(a, mul_mod(x, y)));
    if sum(&c.p_hi) != 1 {
        return Err(RelFail::S1);
    }
    if dot(&c.p_hi) != pow2(c.f) {
        return Err(RelFail::S2);
    }
    if sum(&c.p_lo) != 1 {
        return Err(RelFail::S3);
    }
    if dot(&c.p_lo) != pow2(c.f_lo) {
        return Err(RelFail::S4);
    }
    for b in 0..nbk {
        for (limb, v, w) in [(0, c.l0[b], 24), (1, c.l1[b], 24), (2, c.l2[b], 14)] {
            if v >= 1u64 << w {
                return Err(RelFail::Range { limb, block: b });
            }
        }
    }
    Ok(())
}

/// `POW[I(x)] = t_(b(x))` at every cell (the LS tie, spelled cell by cell).
pub fn check_pow(c: &B1Cols, idx: &[u32]) -> Result<(), RelFail> {
    for (x, &i) in idx.iter().enumerate() {
        if pow_row(c.f_lo, i as usize) != c.t[x >> c.n_c] {
            return Err(RelFail::Pow { cell: x });
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The table column POW (11.3 (e2)).

/// `POW[i] = 2^(F_lo + (i >> 8)) mod p`, on every row of the 2^16 table.
pub fn pow_row(f_lo: u32, i: usize) -> u64 {
    pow2(f_lo + (i >> 8) as u32)
}

pub fn pow_mle_direct<E: Ext>(f_lo: u32, z: &[E]) -> E {
    assert_eq!(z.len(), 16);
    let col: Vec<u64> = (0..1usize << 16).map(|i| pow_row(f_lo, i)).collect();
    mle_base(&col, z)
}

/// `2^F_lo prod_{k<8} (1 - z_(8+k) + z_(8+k) 2^(2^k))`.
pub fn pow_mle_closed<E: Ext>(f_lo: u32, z: &[E]) -> E {
    assert_eq!(z.len(), 16);
    (0..8).fold(E::from_base(pow2(f_lo)), |a, k| {
        let zk = z[8 + k];
        a.mul(E::one().sub(zk).add(zk.scale(pow_mod(2, 1 << k))))
    })
}

/// The contiguous table `[F_lo, F]` (VAL, LO, HI rows; POW by `pow_row`).
pub fn h_table(spec: CastSpec, f_lo: u32, f: u32) -> HTable {
    let fs: Vec<u32> = (f_lo..=f).collect();
    HTable::build(spec, &fs).expect("fracs in [10, 53]")
}

// ---------------------------------------------------------------------------
// The DS terms (11.3 (e5)).

pub const N_TERMS: usize = 11;
pub const N_ATOMS: usize = 10;
/// Atom order of the finals: `OH, w, sig, v, t, l0, l1, l2, P_hi, P_lo`.
pub const ATOM_NAMES: [&str; N_ATOMS] = ["OH", "w", "sig", "v", "t", "l0", "l1", "l2", "P_hi", "P_lo"];

#[derive(Clone, Debug)]
pub struct B1Pub<E> {
    pub n_c: usize,
    pub n_b: usize,
    /// `zeta_R(n_h)`, low variables first.
    pub zeta: Vec<E>,
    pub f: u32,
    pub f_lo: u32,
}

/// The claim: `l8 + l9 2^F + l10 + l11 2^F_lo` (terms 1-based).
pub fn claim_of<E: Ext>(l: &[E; N_TERMS], f: u32, f_lo: u32) -> E {
    l[7].add(l[8].scale(pow2(f))).add(l[9]).add(l[10].scale(pow2(f_lo)))
}

pub fn c_of(n_c: usize) -> u64 {
    inv_mod(1 << n_c)
}

/// The summand at one point. `e1 = eq(zeta, x)`, `e2 = eq(zeta_hi, x_hi)`,
/// atoms in `ATOM_NAMES` order. `mt = Some(i)`: a term-level mutant, the
/// inner polynomial of term `i + 1` plus 1.
pub fn summand<E: Ext>(l: &[E; N_TERMS], c: u64, e1: E, e2: E, a: &[E; N_ATOMS], mt: Option<usize>) -> E {
    let [oh, w, sig, v, t, l0, l1, l2, ph, pl] = *a;
    let (one, zero) = (E::one(), E::zero());
    let m = |i: usize| if mt == Some(i) { one } else { zero };
    let z5 = one
        .sub(sig.scale(2))
        .mul(v)
        .sub(t.scale(224))
        .sub(one)
        .sub(l0)
        .sub(l1.scale(1 << 24))
        .sub(l2.scale(pow2(48)));
    let t1 = oh.mul(oh.sub(one)).add(m(0));
    let t2 = oh.sub(E::from_base(c)).add(m(1));
    let t3 = oh.mul(w).sub(v.scale(c)).add(m(2));
    let t4 = sig.mul(sig.sub(one)).add(m(3));
    let t5 = z5.add(m(4));
    let t6 = ph.mul(ph.sub(one)).add(m(5));
    let t7 = pl.mul(pl.sub(one)).add(m(6));
    let t8 = ph.add(m(7));
    let t9 = ph.mul(t).add(m(8));
    let t10 = pl.add(m(9));
    let t11 = pl.mul(t).add(m(10));
    let blk = l[3].mul(t4).add(l[4].mul(t5)).add(l[5].mul(t6)).add(l[6].mul(t7));
    let sel = l[1].mul(t2).add(l[2].mul(t3)).add(blk.scale(c));
    let pt = l[7].mul(t8).add(l[8].mul(t9)).add(l[9].mul(t10)).add(l[10].mul(t11));
    e1.mul(l[0]).mul(t1).add(e2.mul(sel)).add(pt.scale(c))
}

/// The honest-or-not DS transcript: per round `s(0..=3)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DsProof<E> {
    pub claim: E,
    pub evals: Vec<[E; 4]>,
    pub rho: Vec<E>,
    /// In `ATOM_NAMES` order: `OH` and `w` at `rho`; block columns at `rho_hi`.
    pub finals: [E; N_ATOMS],
}

impl<E: Ext> DsProof<E> {
    /// The 3 values sent in round `j` (form (b): `s(1)` dropped).
    pub fn sent(&self, j: usize) -> [E; 3] {
        let s = self.evals[j];
        [s[0], s[2], s[3]]
    }

    /// First round with `s(0) + s(1) != claim_j` (form (a) check).
    pub fn first_bad_round(&self) -> Option<usize> {
        let mut exp = self.claim;
        for j in 0..self.evals.len() {
            if self.evals[j][0].add(self.evals[j][1]) != exp {
                return Some(j);
            }
            exp = interp3(&self.evals[j], self.rho[j]);
        }
        None
    }
}

/// Degree-3 Lagrange value from `s(0), s(1), s(2), s(3)` at `r`.
pub fn interp3<E: Ext>(s: &[E; 4], r: E) -> E {
    let node = |j: u64| r.sub(E::from_base(j));
    let (inv6, inv2) = (inv_mod(6), inv_mod(2));
    let n0 = node(1).mul(node(2)).mul(node(3));
    let n1 = node(0).mul(node(2)).mul(node(3));
    let n2 = node(0).mul(node(1)).mul(node(3));
    let n3 = node(0).mul(node(1)).mul(node(2));
    s[0].mul(n0).scale(sub_mod(0, inv6))
        .add(s[1].mul(n1).scale(inv2))
        .add(s[2].mul(n2).scale(sub_mod(0, inv2)))
        .add(s[3].mul(n3).scale(inv6))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DsFail {
    Shape,
    /// The final check (`CastFinal`).
    Final,
}

/// The verifier side of the B1 terms in form (b): replay the sent values,
/// then the final check on the finals.
pub fn ds_verify<E: Ext>(
    p: &B1Pub<E>,
    lam: &[E; N_TERMS],
    sent: &[[E; 3]],
    rho: &[E],
    finals: &[E; N_ATOMS],
) -> Result<(), DsFail> {
    let n_h = p.zeta.len();
    if p.n_c > n_h || sent.len() != n_h || rho.len() != n_h {
        return Err(DsFail::Shape);
    }
    let mut exp = claim_of(lam, p.f, p.f_lo);
    for j in 0..n_h {
        let s = [sent[j][0], exp.sub(sent[j][0]), sent[j][1], sent[j][2]];
        exp = interp3(&s, rho[j]);
    }
    let e1 = eq_point(&p.zeta, rho);
    let e2 = eq_point(&p.zeta[p.n_c..], &rho[p.n_c..]);
    if summand(lam, c_of(p.n_c), e1, e2, finals, None) == exp { Ok(()) } else { Err(DsFail::Final) }
}

fn lin3<E: Ext>(a0: E, a1: E) -> [E; 4] {
    let d = a1.sub(a0);
    [a0, a1, a1.add(d), a1.add(d).add(d)]
}

fn fold<E: Ext>(t: &[E], r: E) -> Vec<E> {
    (0..t.len() / 2).map(|i| t[2 * i].add(r.mul(t[2 * i + 1].sub(t[2 * i])))).collect()
}

fn to_e<E: Ext>(v: &[u64]) -> Vec<E> {
    v.iter().map(|&x| E::from_base(x)).collect()
}

/// Direct prover over all `2^n_h` cells (block columns repeated): small
/// shapes, term-level mutants. `ch` maps the 3 sent values to the challenge.
pub fn ds_prove_naive<E: Ext>(
    p: &B1Pub<E>,
    cols: &B1Cols,
    lam: &[E; N_TERMS],
    mt: Option<usize>,
    ch: &mut dyn FnMut(&[E; 3]) -> E,
) -> DsProof<E> {
    let n_h = p.zeta.len();
    let (nc, c) = (p.n_c, c_of(p.n_c));
    let ex = |v: &[u64]| -> Vec<E> { (0..1usize << n_h).map(|x| E::from_base(v[x >> nc])).collect() };
    let mut eq1 = eq_table(&p.zeta);
    let mut eq2: Vec<E> = {
        let h = eq_table(&p.zeta[nc..]);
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
    let claim = claim_of(lam, p.f, p.f_lo);
    let (mut evals, mut rho) = (Vec::new(), Vec::new());
    for _ in 0..n_h {
        let half = eq1.len() / 2;
        let mut s = [E::zero(); 4];
        for m in 0..half {
            let (a1, a2) = (lin3(eq1[2 * m], eq1[2 * m + 1]), lin3(eq2[2 * m], eq2[2 * m + 1]));
            let a: Vec<[E; 4]> = at.iter().map(|t| lin3(t[2 * m], t[2 * m + 1])).collect();
            for x in 0..4 {
                let atoms: [E; N_ATOMS] = std::array::from_fn(|k| a[k][x]);
                s[x] = s[x].add(summand(lam, c, a1[x], a2[x], &atoms, mt));
            }
        }
        let r = ch(&[s[0], s[2], s[3]]);
        evals.push(s);
        rho.push(r);
        eq1 = fold(&eq1, r);
        eq2 = fold(&eq2, r);
        at = at.iter().map(|t| fold(t, r)).collect();
    }
    let finals = std::array::from_fn(|k| at[k][0]);
    DsProof { claim, evals, rho, finals }
}

/// The structured prover: the `n_c` cell rounds sum each block's cells
/// (`O(2^n_h)` work, per-block columns are constant there), then the `n_b`
/// block rounds run on tables of `2^n_b`. Same messages as the naive one.
pub fn ds_prove<E: Ext>(
    p: &B1Pub<E>,
    cols: &B1Cols,
    lam: &[E; N_TERMS],
    ch: &mut dyn FnMut(&[E; 3]) -> E,
) -> DsProof<E> {
    ds_prove_hooked(p, cols, lam, &mut NoHook, ch)
}

/// Extra summands of the same DS (the cast `delta_t` terms, mlph.rs): the
/// hook adds `s(0..=3)` of its own part each round and folds on the challenge.
pub trait RoundHook<E> {
    fn round(&mut self) -> [E; 4];
    fn fold(&mut self, r: E);
}

pub struct NoHook;

impl<E: Ext> RoundHook<E> for NoHook {
    fn round(&mut self) -> [E; 4] {
        [E::zero(); 4]
    }
    fn fold(&mut self, _r: E) {}
}

pub fn ds_prove_hooked<E: Ext>(
    p: &B1Pub<E>,
    cols: &B1Cols,
    lam: &[E; N_TERMS],
    hook: &mut dyn RoundHook<E>,
    ch: &mut dyn FnMut(&[E; 3]) -> E,
) -> DsProof<E> {
    let (nc, nb) = (p.n_c, p.n_b);
    let n_h = nc + nb;
    assert_eq!(p.zeta.len(), n_h);
    let (nbk, c) = (1usize << nb, c_of(nc));
    let eqhi = eq_table(&p.zeta[nc..]);
    let claim = claim_of(lam, p.f, p.f_lo);
    // sum over blocks of eq_hi c BP + c B2 (the part with no cell atom)
    let mut c0 = E::zero();
    for b in 0..nbk {
        let (sg, v, t) = (cols.sig[b], cols.v[b], cols.t[b]);
        let z5 = z5_of(sg, v, t, cols.l0[b], cols.l1[b], cols.l2[b]);
        let bp = lam[3].scale(mul_mod(sg, sub_mod(sg, 1)))
            .add(lam[4].scale(z5))
            .add(lam[5].scale(mul_mod(cols.p_hi[b], sub_mod(cols.p_hi[b], 1))))
            .add(lam[6].scale(mul_mod(cols.p_lo[b], sub_mod(cols.p_lo[b], 1))));
        let b2 = lam[7].scale(cols.p_hi[b])
            .add(lam[8].scale(mul_mod(cols.p_hi[b], t)))
            .add(lam[9].scale(cols.p_lo[b]))
            .add(lam[10].scale(mul_mod(cols.p_lo[b], t)));
        c0 = c0.add(eqhi[b].mul(bp).scale(c)).add(b2.scale(c));
    }
    let (mut evals, mut rho) = (Vec::new(), Vec::new());
    let (mut oh, mut w) = (to_e::<E>(&cols.oh), to_e::<E>(&cols.w));
    let mut scal = E::one();
    for j in 0..nc {
        let r = nc - j;
        let half = 1usize << (r - 1);
        let eqrest = eq_table(&p.zeta[j + 1..nc]);
        let zj = p.zeta[j];
        let eqz = |x: u64| E::one().sub(zj).mul(E::one().sub(E::from_base(x))).add(zj.mul(E::from_base(x)));
        let eqzx: [E; 4] = std::array::from_fn(|x| eqz(x as u64));
        let mut s = [E::zero(); 4];
        for b in 0..nbk {
            let (mut a1, mut a2, mut a3) = ([E::zero(); 4], [E::zero(); 4], [E::zero(); 4]);
            for rest in 0..half {
                let k = (b << r) + 2 * rest;
                let (ox, wx) = (lin3(oh[k], oh[k + 1]), lin3(w[k], w[k + 1]));
                for x in 0..4 {
                    let o = ox[x];
                    a1[x] = a1[x].add(eqrest[rest].mul(o).mul(o.sub(E::one())));
                    a2[x] = a2[x].add(o);
                    a3[x] = a3[x].add(o.mul(wx[x]));
                }
            }
            let cnt = half as u64;
            let ccnt = mul_mod(c, cnt);
            let vb = E::from_base(cols.v[b]);
            for x in 0..4 {
                let t1 = lam[0].mul(scal).mul(eqzx[x]).mul(eqhi[b]).mul(a1[x]);
                let t2 = lam[1].mul(a2[x].sub(E::from_base(ccnt)));
                let t3 = lam[2].mul(a3[x].sub(vb.scale(ccnt)));
                s[x] = s[x].add(t1).add(eqhi[b].mul(t2.add(t3)));
            }
        }
        for x in 0..4 {
            s[x] = s[x].add(c0.scale(half as u64));
        }
        let hs = hook.round();
        for x in 0..4 {
            s[x] = s[x].add(hs[x]);
        }
        let rj = ch(&[s[0], s[2], s[3]]);
        hook.fold(rj);
        evals.push(s);
        rho.push(rj);
        scal = scal.mul(eqz_at(zj, rj));
        oh = fold_blocks(&oh, rj);
        w = fold_blocks(&w, rj);
    }
    // block rounds: every atom is a table of 2^n_b
    let mut eq1: Vec<E> = eqhi.iter().map(|&e| e.mul(scal)).collect();
    let mut eq2 = eqhi;
    let mut at: Vec<Vec<E>> = vec![
        oh,
        w,
        to_e(&cols.sig),
        to_e(&cols.v),
        to_e(&cols.t),
        to_e(&cols.l0),
        to_e(&cols.l1),
        to_e(&cols.l2),
        to_e(&cols.p_hi),
        to_e(&cols.p_lo),
    ];
    for _ in 0..nb {
        let half = eq1.len() / 2;
        let mut s = [E::zero(); 4];
        for m in 0..half {
            let (a1, a2) = (lin3(eq1[2 * m], eq1[2 * m + 1]), lin3(eq2[2 * m], eq2[2 * m + 1]));
            let a: Vec<[E; 4]> = at.iter().map(|t| lin3(t[2 * m], t[2 * m + 1])).collect();
            for x in 0..4 {
                let atoms: [E; N_ATOMS] = std::array::from_fn(|k| a[k][x]);
                s[x] = s[x].add(summand(lam, c, a1[x], a2[x], &atoms, None));
            }
        }
        let hs = hook.round();
        for x in 0..4 {
            s[x] = s[x].add(hs[x]);
        }
        let rj = ch(&[s[0], s[2], s[3]]);
        hook.fold(rj);
        evals.push(s);
        rho.push(rj);
        eq1 = fold(&eq1, rj);
        eq2 = fold(&eq2, rj);
        at = at.iter().map(|t| fold(t, rj)).collect();
    }
    let finals = std::array::from_fn(|k| at[k][0]);
    DsProof { claim, evals, rho, finals }
}

fn eqz_at<E: Ext>(z: E, x: E) -> E {
    E::one().sub(z).mul(E::one().sub(x)).add(z.mul(x))
}

/// Fold the lowest variable of every block (`2^r` entries each).
fn fold_blocks<E: Ext>(t: &[E], r: E) -> Vec<E> {
    fold(t, r)
}

// ---------------------------------------------------------------------------
// The transcript of the KAT (spec 2 chain, D1's `fs.rs`).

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
pub struct Scripted<E> {
    pub pubs: B1Pub<E>,
    pub lam: [E; N_TERMS],
    pub proof: DsProof<E>,
    pub digest: [u8; 32],
}

/// Run the whole B1 DS on a chain seeded by `label`: `zeta` (test only, tag
/// `d1/zeta`), the 11 `cast/hb1` squeezes, per round absorb `sc/round` of
/// `[s(0), s(2), s(3)]` then squeeze `sc/ch`, then absorb `sc/finals`.
pub fn run_scripted<E: Ext>(label: &str, cols: &B1Cols, term_off: Option<usize>) -> Scripted<E> {
    let mut chain = Chain::init(label.as_bytes(), 0, E::FIELD_ID, &[0u8; 32]);
    let n_h = cols.n_c + cols.n_b;
    let zeta: Vec<E> = (0..n_h).map(|_| squeeze_e::<E>(&mut chain, TAG_ZETA)).collect();
    let mut lam: [E; N_TERMS] = std::array::from_fn(|_| squeeze_e::<E>(&mut chain, TAG_HB1));
    if let Some(i) = term_off {
        lam[i] = E::zero();
    }
    let pubs = B1Pub { n_c: cols.n_c, n_b: cols.n_b, zeta, f: cols.f, f_lo: cols.f_lo };
    let proof = {
        let mut f = |s: &[E; 3]| {
            chain.absorb(TAG_ROUND, &ext_bytes(s)).unwrap();
            squeeze_e::<E>(&mut chain, TAG_CH)
        };
        ds_prove(&pubs, cols, &lam, &mut f)
    };
    chain.absorb(TAG_FINALS, &ext_bytes(&proof.finals)).unwrap();
    Scripted { pubs, lam, proof, digest: chain.digest() }
}
