//! Stage B.3 non-negative rounded division (`TV_STAGE_B3_E4M3_BWD_SPEC.md`
//! v2.6 section 4.2), verifier side, and the affine LogUp leaf kit
//! ([`leaf`]) that the B.3 arguments share. Author: Deepak Buddha.
//!
//! Relation, per element `x` of `2^k` (row `s = x >> (k - row_bits)`):
//! `p = floor((2^24 e + floor(D/2)) / D)` with `p in [0, 2^24]`, from
//!
//! * `r_val = 2^25 e + D - 2 p D` and `s_val = 2 D - 1 - r_val`, both in
//!   `[0, 2^(24 + d_top))` (limbs `lo` of 24 bits and `hi` of `d_top` bits);
//! * `p_one (1 - p_one) = 0` and `p - p_one in [0, 2^24)`.
//!
//! Form [`DenomForm::Private`] (`ce_probs`, `D` a committed row atom):
//! committed `r_lo, r_hi, s_lo, p_one` and `D_inv` per row; zero-check gates
//! `p_one` bit, `r_lo + 2^24 r_hi - r_val = 0` (degree 2) and
//! `D D_inv - 1 = 0`; `s_hi` is affine. Form [`DenomForm::Public`] (`P_h`,
//! `D` public per row): committed `r_lo, s_lo, p_one`; `r_hi` and `s_hi`
//! are affine with per-row public coefficients ([`leaf::Term::Scaled`]).
//!
//! No wrap over `Z`: `p <= 2^24`, `D <= 2^(23 + d_top)` and the limb bounds
//! keep every term below `2^59`, so `r_val + s_val = 2 D - 1` holds over `Z`
//! and pins `p` (spec 4.2 item 5). Preconditions owed by the caller: `e` in
//! `[0, 2^16]` (head, Patch 2C) or `[0, D]` (attention), `D` in
//! `[1, 2^(23 + d_top)]` (head: the `ce_denom` D-s; public form: screened
//! here).
//!
//! Narrow ranges: a value `x` in `[0, 2^w)`, `w < 24`, is 2 width-24 leaves,
//! `x` and `2^(24 - w) x` ([`leaf::Lookup::narrow`]); 1 scaled leaf alone
//! would admit field elements `y 2^(w - 24)`.
#![forbid(unsafe_code)]

use self::leaf::{ArgOut, Affine, Lookup};
use crate::fasr_next::field::{ChallengeField, B};
use crate::fasr_next::fs::{FsChain, Tag};
use crate::goldilocks::Ext as E;
use crate::skel::v4v::{Refused, V4Site};
use crate::tv::deg5_zc::{verify_deg5_zc, AtomSpec, Gate, MaskPlan, ZcProof, ZcStatement};
use ark_ff::{Field, One, Zero};
use std::sync::Arc;

pub const DIV_STMT: Tag = Tag::new(b"b3/div_stmt");
pub const NAME_DIV_SHAPE: &str = "nonneg div: layout";
pub const NAME_DIV_WIRE: &str = "nonneg div: proof wire";
/// Gate names, in gate order of [`NonnegDivLayout::statement`].
pub const GATE_P_ONE_BIT: &str = "QuotientOneBit";
pub const GATE_REMAINDER: &str = "NonNegDivFinal: r_lo + 2^24 r_hi = r_val";
pub const GATE_DENOM: &str = "DenomNonZero";
/// Lookup names.
pub const LU_QUOTIENT: &str = "QuotientRangeLogUp";
pub const LU_R_LO: &str = "NonNegDivFinal: r_lo";
pub const LU_R_HI: &str = "NonNegDivFinal: r_hi";
pub const LU_S_LO: &str = "NonNegDivFinal: s_lo";
pub const LU_S_HI: &str = "NonNegDivFinal: s_hi";
/// First word of [`NonnegDivProof::encode`].
pub const DIV_WIRE_MAGIC: u64 = u64::from_le_bytes(*b"B3DIVPF1");

/// `2^n` as a field element.
pub fn p2(n: u32) -> E {
    (0..n).fold(E::one(), |a, _| a + a)
}

/// `2^-n`.
pub fn p2_inv(n: u32) -> E {
    p2(n).inverse().unwrap_or_else(E::zero)
}

/// A signed integer in the field.
pub fn fe(v: i128) -> E {
    if v >= 0 {
        E::from_base(B::from(v as u128))
    } else {
        -E::from_base(B::from(v.unsigned_abs()))
    }
}

/// The affine LogUp leaves of the B.3 arguments: range and tuple lookups as
/// affine forms of committed cells, their production masked-FT leaves, the
/// shared zero-check wire codec and (test-support) the exact fraction balance.
pub mod leaf {
    use super::{fe, p2};
    use crate::fasr_next::field::{canon, ChallengeField, B};
    use crate::fasr_next::fs::{FsChain, Tag};
    use crate::fasr_next::ft_stack::{FtmLeaf, Public};
    use crate::fasr_next::msc::{CellSource, LinTerm};
    use crate::goldilocks::{lift, Ext as E};
    use crate::tv::deg5_zc::{AtomSpec, ZcOut, ZcProof};
    use ark_ff::{One, Zero};
    use std::sync::Arc;

    pub const LU_GAMMA: Tag = Tag::new(b"b3/lu_gamma");
    pub const LU_MU: Tag = Tag::new(b"b3/lu_mu");
    pub const LU_BETA: Tag = Tag::new(b"b3/lu_beta");
    /// Table tag of the width-24 range table: key `t + 24 mu` (the opt19 form).
    pub const TAG_RANGE24: u64 = 24;
    pub const RANGE_BITS: u32 = 24;
    pub const NAME_LEAF: &str = "b3 LogUp leaf";
    pub const NAME_BALANCE: &str = "b3 LogUp: multiplicities off the lookups";
    pub const ZC_WIRE_MAGIC: u64 = u64::from_le_bytes(*b"B3ZCPRF1");

    /// The LogUp challenges, squeezed after every root the leaves read.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct LuChal {
        pub gamma: E,
        pub mu: E,
        pub beta: E,
    }

    impl LuChal {
        pub fn squeeze<F: FsChain>(ch: &mut F) -> Self {
            let gamma = E::challenge(ch, LU_GAMMA);
            let mu = E::challenge(ch, LU_MU);
            let beta = E::challenge(ch, LU_BETA);
            LuChal { gamma, mu, beta }
        }

        /// `gamma - mu tag - sum_i beta^i parts_i`.
        pub fn den(&self, tag: u64, parts: &[E]) -> E {
            let mut acc = self.gamma - self.mu * E::from_base(B::from(tag));
            let mut bp = E::one();
            for &v in parts {
                acc -= bp * v;
                bp *= self.beta;
            }
            acc
        }
    }

    /// `eq(z, g)`, bit `i` of `g` against `z[i]`.
    pub fn eq_idx(z: &[E], g: u64) -> E {
        z.iter().enumerate().fold(E::one(), |a, (i, &zi)| a * if (g >> i) & 1 == 1 { zi } else { E::one() - zi })
    }

    /// `eq(z, g)` for every `g < 2^len(z)`.
    pub fn eq_all(z: &[E]) -> Vec<E> {
        let mut t = vec![E::one()];
        for &zi in z {
            let hi: Vec<E> = t.iter().map(|&v| v * zi).collect();
            t.iter_mut().zip(&hi).for_each(|(v, h)| *v -= *h);
            t.extend(hi);
        }
        t
    }

    /// 1 term of an affine row form over `2^k` rows.
    #[derive(Clone, Debug, PartialEq)]
    pub enum Term {
        /// `coef atom(x)`.
        Atom(AtomSpec, E),
        /// A public value per tile of `2^(k - top)` rows: `vals[x >> (k - top)]`.
        Public { top: u32, vals: Arc<Vec<E>> },
        /// `coefs[x >> (k - top)] col(x)`, `col` a column of `2^k` cells.
        Scaled { col: AtomSpec, top: u32, coefs: Arc<Vec<E>> },
    }

    /// `c + sum terms` per row.
    #[derive(Clone, Debug, Default, PartialEq)]
    pub struct Affine {
        pub c: E,
        pub terms: Vec<Term>,
    }

    impl Affine {
        pub fn konst(c: E) -> Self {
            Affine { c, terms: Vec::new() }
        }
        pub fn atom(a: AtomSpec) -> Self {
            Affine::konst(E::zero()).plus(E::one(), a)
        }
        pub fn plus(mut self, coef: E, a: AtomSpec) -> Self {
            self.terms.push(Term::Atom(a, coef));
            self
        }
        pub fn add_const(mut self, c: E) -> Self {
            self.c += c;
            self
        }
        pub fn with(mut self, t: Term) -> Self {
            self.terms.push(t);
            self
        }
        pub fn scale(self, s: E) -> Self {
            let terms = self
                .terms
                .into_iter()
                .map(|t| match t {
                    Term::Atom(a, c) => Term::Atom(a, c * s),
                    Term::Public { top, vals } => Term::Public { top, vals: Arc::new(vals.iter().map(|&v| v * s).collect()) },
                    Term::Scaled { col, top, coefs } => {
                        Term::Scaled { col, top, coefs: Arc::new(coefs.iter().map(|&v| v * s).collect()) }
                    }
                })
                .collect();
            Affine { c: self.c * s, terms }
        }

        /// Every atom inside `2^k` rows, every public table of its size.
        pub fn check(&self, k: usize) -> Result<(), String> {
            for t in &self.terms {
                let ok = match t {
                    Term::Atom(a, _) => a.log_size as usize <= k,
                    Term::Public { top, vals } => *top as usize <= k && vals.len() == 1usize << top,
                    Term::Scaled { col, top, coefs } => {
                        col.log_size as usize == k && *top as usize <= k && coefs.len() == 1usize << top
                    }
                };
                if !ok {
                    return Err(format!("{NAME_LEAF}: term {t:?} off {k} variables"));
                }
            }
            Ok(())
        }

        /// The value at row `x` of `2^k` rows.
        pub fn at(&self, src: &dyn CellSource, k: usize, x: usize) -> E {
            self.terms.iter().fold(self.c, |acc, t| {
                acc + match t {
                    Term::Atom(a, c) => *c * lift(src.cell(a.oracle, a.offset + a.cell_of(k, x) as u64)),
                    Term::Public { top, vals } => vals[x >> (k - *top as usize)],
                    Term::Scaled { col, top, coefs } => {
                        coefs[x >> (k - *top as usize)] * lift(src.cell(col.oracle, col.offset + x as u64))
                    }
                }
            })
        }

        /// The MLE at `zeta` (`k` coordinates): its public part and its terms.
        pub fn mle(&self, k: usize, zeta: &[E]) -> Result<(E, Vec<LinTerm<E>>), String> {
            if zeta.len() != k {
                return Err(format!("{NAME_LEAF}: point of {} coordinates for {k}", zeta.len()));
            }
            self.check(k)?;
            let (mut c, mut out) = (self.c, Vec::new());
            for t in &self.terms {
                match t {
                    Term::Atom(a, coef) => out.push(LinTerm {
                        oracle: a.oracle,
                        offset: a.offset,
                        log_size: a.log_size,
                        point: a.point_of(zeta),
                        coef: *coef,
                    }),
                    Term::Public { top, vals } => {
                        let e = eq_all(&zeta[k - *top as usize..]);
                        c += e.iter().zip(vals.iter()).fold(E::zero(), |a, (&w, &v)| a + w * v);
                    }
                    Term::Scaled { col, top, coefs } => {
                        let lo = k - *top as usize;
                        let e = eq_all(&zeta[lo..]);
                        for (g, (&w, &cf)) in e.iter().zip(coefs.iter()).enumerate() {
                            if cf.is_zero() {
                                continue;
                            }
                            out.push(LinTerm {
                                oracle: col.oracle,
                                offset: col.offset + ((g as u64) << lo),
                                log_size: lo as u32,
                                point: zeta[..lo].to_vec(),
                                coef: cf * w,
                            });
                        }
                    }
                }
            }
            Ok((c, out))
        }
    }

    /// The rows of a lookup table.
    #[derive(Clone, Debug, PartialEq)]
    pub enum Table {
        /// `2^log_rows` rows (`log_rows >= 24`), row `t` holds `t mod 2^24`.
        Range24 { log_rows: u32 },
        /// Public tuples of `width` parts, `2^log_rows` rows.
        Tuple { log_rows: u32, width: usize, rows: Arc<Vec<Vec<i128>>> },
    }

    /// 1 table: its tag, rows and committed multiplicity column.
    #[derive(Clone, Debug, PartialEq)]
    pub struct TableSpec {
        pub name: &'static str,
        pub tag: u64,
        pub table: Table,
        pub mult: AtomSpec,
    }

    impl TableSpec {
        pub fn range24(mult: AtomSpec) -> Self {
            TableSpec { name: "range table Mr", tag: TAG_RANGE24, table: Table::Range24 { log_rows: mult.log_size }, mult }
        }

        pub fn tuple(name: &'static str, tag: u64, width: usize, rows: Vec<Vec<i128>>, mult: AtomSpec) -> Self {
            let log_rows = mult.log_size;
            TableSpec { name, tag, table: Table::Tuple { log_rows, width, rows: Arc::new(rows) }, mult }
        }

        pub fn log_rows(&self) -> usize {
            match &self.table {
                Table::Range24 { log_rows } | Table::Tuple { log_rows, .. } => *log_rows as usize,
            }
        }

        pub fn width(&self) -> usize {
            match &self.table {
                Table::Range24 { .. } => 1,
                Table::Tuple { width, .. } => *width,
            }
        }

        pub fn check(&self) -> Result<(), String> {
            let ok = match &self.table {
                Table::Range24 { log_rows } => *log_rows >= RANGE_BITS && self.tag == TAG_RANGE24,
                Table::Tuple { log_rows, width, rows } => {
                    rows.len() == 1usize << log_rows && rows.iter().all(|r| r.len() == *width) && self.tag != TAG_RANGE24
                }
            };
            if ok && self.mult.log_size as usize == self.log_rows() {
                Ok(())
            } else {
                Err(format!("{NAME_LEAF}: table {} off its form", self.name))
            }
        }

        /// The tuple of row `t` (canonical words).
        pub fn row(&self, t: usize) -> Vec<u64> {
            match &self.table {
                Table::Range24 { .. } => vec![(t as u64) & ((1 << RANGE_BITS) - 1)],
                Table::Tuple { rows, .. } => rows[t].iter().map(|&v| canon(fe(v).coords()[0])).collect(),
            }
        }

        /// The public denominator MLE `gamma - mu tag - sum_i beta^i T_i~(zeta)`.
        pub fn public_den(&self, lc: &LuChal, zeta: &[E]) -> Result<E, String> {
            if zeta.len() != self.log_rows() {
                return Err(format!("{NAME_LEAF}: table {} point of {} coordinates", self.name, zeta.len()));
            }
            match &self.table {
                Table::Range24 { .. } => {
                    let key = zeta[..RANGE_BITS as usize].iter().enumerate().fold(E::zero(), |a, (j, &z)| a + p2(j as u32) * z);
                    Ok(lc.den(self.tag, &[key]))
                }
                Table::Tuple { width, rows, .. } => {
                    let e = eq_all(zeta);
                    let mut parts = vec![E::zero(); *width];
                    for (w, r) in e.iter().zip(rows.iter()) {
                        for (p, &v) in parts.iter_mut().zip(r) {
                            *p += *w * fe(v);
                        }
                    }
                    Ok(lc.den(self.tag, &parts))
                }
            }
        }

        /// The production leaf: public `q`, private `p = -mult`.
        pub fn ftm_leaf(&self, lc: &LuChal, zeta: &[E]) -> Result<FtmLeaf, String> {
            let q = self.public_den(lc, zeta)?;
            let m = &self.mult;
            // coef -1: lookup leaves (+1) and table leaves (-mult) sum to 0
            let t = LinTerm { oracle: m.oracle, offset: m.offset, log_size: m.log_size, point: zeta.to_vec(), coef: -E::one() };
            Ok(FtmLeaf { public: Public::Den(q), private_const: E::zero(), private_terms: vec![t] })
        }
    }

    /// 1 lookup: `2^k` rows, the tuple of each row (affine parts) in the
    /// table of tag `tag`.
    #[derive(Clone, Debug, PartialEq)]
    pub struct Lookup {
        pub name: &'static str,
        pub k: usize,
        pub tag: u64,
        pub parts: Vec<Affine>,
    }

    impl Lookup {
        pub fn range(name: &'static str, k: usize, x: Affine) -> Self {
            Lookup { name, k, tag: TAG_RANGE24, parts: vec![x] }
        }

        /// `x in [0, 2^bits)` as `x` and `2^(24 - bits) x` in `[0, 2^24)`.
        pub fn narrow(name: &'static str, k: usize, x: Affine, bits: u32) -> Vec<Self> {
            if bits >= RANGE_BITS {
                return vec![Lookup::range(name, k, x)];
            }
            let s = p2(RANGE_BITS - bits);
            vec![Lookup::range(name, k, x.clone()), Lookup::range(name, k, x.scale(s))]
        }

        pub fn tuple(name: &'static str, k: usize, tag: u64, parts: Vec<Affine>) -> Self {
            Lookup { name, k, tag, parts }
        }

        pub fn check(&self) -> Result<(), String> {
            if self.parts.is_empty() || (self.tag == TAG_RANGE24 && self.parts.len() != 1) {
                return Err(format!("{NAME_LEAF}: lookup {} of {} parts", self.name, self.parts.len()));
            }
            self.parts.iter().try_for_each(|a| a.check(self.k))
        }

        /// The production leaf: `p = 1` public, `q = gamma - mu tag - fold` private.
        pub fn ftm_leaf(&self, lc: &LuChal, zeta: &[E]) -> Result<FtmLeaf, String> {
            let (mut cst, mut terms, mut bp) = (lc.gamma - lc.mu * E::from_base(B::from(self.tag)), Vec::new(), E::one());
            for a in &self.parts {
                let (c, ts) = a.mle(self.k, zeta)?;
                cst -= bp * c;
                terms.extend(ts.into_iter().map(|t| LinTerm { coef: -(bp * t.coef), ..t }));
                bp *= lc.beta;
            }
            Ok(FtmLeaf { public: Public::Num(E::one()), private_const: cst, private_terms: terms })
        }

        /// The tuple at row `x`.
        pub fn row_at(&self, src: &dyn CellSource, x: usize) -> Vec<E> {
            self.parts.iter().map(|a| a.at(src, self.k, x)).collect()
        }
    }

    /// What 1 argument's verifier arm hands to the composed verifier: its
    /// zero-check closings and its lookups (the FT stack runs once per proof).
    #[derive(Clone, Debug)]
    pub struct ArgOut {
        pub zc: ZcOut,
        pub lookups: Vec<Lookup>,
    }

    /// LE wire form of a zero-check proof: magic, `mu_t`, the rounds (each
    /// after its length), the finals after their count.
    pub fn encode_zc(pf: &ZcProof) -> Vec<u8> {
        let mut o = ZC_WIRE_MAGIC.to_le_bytes().to_vec();
        put_e(&mut o, &pf.mu_t);
        o.extend_from_slice(&(pf.rounds.len() as u32).to_le_bytes());
        for r in &pf.rounds {
            o.extend_from_slice(&(r.len() as u32).to_le_bytes());
            r.iter().for_each(|v| put_e(&mut o, v));
        }
        o.extend_from_slice(&(pf.finals.len() as u32).to_le_bytes());
        pf.finals.iter().for_each(|v| put_e(&mut o, v));
        o
    }

    pub fn put_e(o: &mut Vec<u8>, v: &E) {
        let n = o.len();
        o.resize(n + 8 * E::DEGREE, 0);
        v.write_le(&mut o[n..]);
    }

    /// A bounded LE reader: every read refuses past the end, a limb `>= p`
    /// refuses.
    pub struct Rd<'a> {
        pub b: &'a [u8],
        pub at: usize,
    }

    impl<'a> Rd<'a> {
        pub fn new(b: &'a [u8]) -> Self {
            Rd { b, at: 0 }
        }
        pub fn take(&mut self, n: usize) -> Option<&'a [u8]> {
            let end = self.at.checked_add(n)?;
            let s = self.b.get(self.at..end)?;
            self.at = end;
            Some(s)
        }
        pub fn u32(&mut self) -> Option<u32> {
            Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
        }
        pub fn u64(&mut self) -> Option<u64> {
            Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
        }
        pub fn e(&mut self) -> Option<E> {
            E::read_le(self.take(8 * E::DEGREE)?)
        }
        /// `n` field elements, `n` capped by the bytes left.
        pub fn es(&mut self, n: usize) -> Option<Vec<E>> {
            if n.checked_mul(8 * E::DEGREE)? > self.b.len() - self.at {
                return None;
            }
            (0..n).map(|_| self.e()).collect()
        }
        pub fn done(&self) -> bool {
            self.at == self.b.len()
        }
    }

    /// Inverse of [`encode_zc`] on a reader; `None` on any malformed byte.
    pub fn read_zc(r: &mut Rd<'_>) -> Option<ZcProof> {
        if r.u64()? != ZC_WIRE_MAGIC {
            return None;
        }
        let mu_t = r.e()?;
        let nr = r.u32()? as usize;
        if nr > 64 {
            return None;
        }
        let mut rounds = Vec::with_capacity(nr);
        for _ in 0..nr {
            let w = r.u32()? as usize;
            if w > 16 {
                return None;
            }
            rounds.push(r.es(w)?);
        }
        let nf = r.u32()? as usize;
        let finals = r.es(nf)?;
        Some(ZcProof { mu_t, rounds, finals })
    }

    pub fn decode_zc(b: &[u8]) -> Option<ZcProof> {
        let mut r = Rd::new(b);
        let pf = read_zc(&mut r)?;
        r.done().then_some(pf)
    }

    /// The canonical `u64` of a field element in the base field, `None` off it.
    pub fn base_word(v: E) -> Option<u64> {
        let c = v.coords();
        (c[1..].iter().all(|x| canon(*x) == 0)).then(|| canon(c[0]))
    }

    /// Test-support cells, the exact LogUp balance and the honest multiplicities.
    #[cfg(any(test, feature = "test-support"))]
    pub mod check {
        use super::*;
        use crate::fasr_next::field::P;
        use ark_ff::Field;
        use std::collections::{BTreeMap, HashMap};

        /// Opened cells of any oracle, 0 where none is set.
        #[derive(Clone, Debug, Default)]
        pub struct SparseCells {
            pub map: BTreeMap<(u32, u64), B>,
        }

        impl SparseCells {
            pub fn put(&mut self, oracle: u32, at: u64, xs: &[B]) {
                for (i, &v) in xs.iter().enumerate() {
                    if v.is_zero() {
                        self.map.remove(&(oracle, at + i as u64));
                    } else {
                        self.map.insert((oracle, at + i as u64), v);
                    }
                }
            }
            pub fn put_spec(&mut self, a: &AtomSpec, xs: &[B]) {
                self.put(a.oracle, a.offset, xs);
            }
            pub fn get(&self, oracle: u32, idx: u64) -> B {
                self.map.get(&(oracle, idx)).copied().unwrap_or_else(B::zero)
            }
            /// The nonzero cells of `[lo, lo + n)` on `oracle`, offsets from `lo`.
            pub fn nonzero_in(&self, oracle: u32, lo: u64, n: u64) -> Vec<(u64, B)> {
                self.map.range((oracle, lo)..(oracle, lo + n)).map(|(&(_, i), &v)| (i - lo, v)).collect()
            }
            /// BLAKE3 of every set cell in order: the root a test chain absorbs.
            pub fn root(&self) -> [u8; 32] {
                let mut h = blake3::Hasher::new();
                for (&(o, i), &v) in &self.map {
                    h.update(&o.to_le_bytes());
                    h.update(&i.to_le_bytes());
                    h.update(&canon(v).to_le_bytes());
                }
                *h.finalize().as_bytes()
            }
            pub fn merge(&mut self, cells: &[(u32, Vec<B>)]) {
                for (o, v) in cells {
                    for (i, &c) in v.iter().enumerate() {
                        if !c.is_zero() {
                            self.map.insert((*o, i as u64), c);
                        }
                    }
                }
            }
        }

        impl CellSource for SparseCells {
            fn cell(&self, oracle: u32, idx: u64) -> B {
                self.get(oracle, idx)
            }
        }

        fn words(row: &[E]) -> Option<Vec<u64>> {
            row.iter().map(|&v| base_word(v)).collect()
        }

        /// The table row index of `row`, if any.
        fn index_in(t: &TableSpec, row: &[E], idx: &HashMap<Vec<u64>, usize>) -> Option<usize> {
            let w = words(row)?;
            match t.table {
                Table::Range24 { .. } => (w.len() == 1 && w[0] < (1 << RANGE_BITS)).then(|| w[0] as usize),
                Table::Tuple { .. } => idx.get(&w).copied(),
            }
        }

        fn row_index(t: &TableSpec) -> HashMap<Vec<u64>, usize> {
            let mut m = HashMap::new();
            if let Table::Tuple { rows, .. } = &t.table {
                for i in (0..rows.len()).rev() {
                    m.insert(t.row(i), i);
                }
            }
            m
        }

        /// The honest multiplicities of every table: `(table, row, count)`.
        pub fn multiplicities(src: &SparseCells, lookups: &[Lookup], tables: &[TableSpec]) -> Result<Vec<(usize, usize, u64)>, String> {
            let idx: Vec<_> = tables.iter().map(row_index).collect();
            let mut cnt: BTreeMap<(usize, usize), u64> = BTreeMap::new();
            for l in lookups {
                let ti = tables.iter().position(|t| t.tag == l.tag).ok_or_else(|| format!("{}: no table of tag {}", l.name, l.tag))?;
                for x in 0..1usize << l.k {
                    let row = l.row_at(src, x);
                    let t = index_in(&tables[ti], &row, &idx[ti]).ok_or_else(|| format!("{}: key off its table at row {x}", l.name))?;
                    *cnt.entry((ti, t)).or_default() += 1;
                }
            }
            Ok(cnt.into_iter().map(|((a, b), c)| (a, b, c)).collect())
        }

        /// Writes the honest multiplicities into `src`.
        pub fn put_multiplicities(src: &mut SparseCells, lookups: &[Lookup], tables: &[TableSpec]) -> Result<(), String> {
            for t in tables {
                let n = 1u64 << t.log_rows();
                for (i, _) in src.nonzero_in(t.mult.oracle, t.mult.offset, n) {
                    src.put(t.mult.oracle, t.mult.offset + i, &[B::zero()]);
                }
            }
            for (ti, row, c) in multiplicities(src, lookups, tables)? {
                let m = &tables[ti].mult;
                src.put(m.oracle, m.offset + row as u64, &[B::from(c)]);
            }
            Ok(())
        }

        /// The exact LogUp identity on the opened cells:
        /// `sum_lookups 1/den(row) = sum_tables mult/den(row)`. A key in no
        /// table is refused by its lookup's name; a balance off 0 by
        /// [`NAME_BALANCE`]. Returns the lookup rows checked.
        pub fn balance(src: &SparseCells, lookups: &[Lookup], tables: &[TableSpec], lc: &LuChal) -> Result<usize, String> {
            let idx: Vec<_> = tables.iter().map(row_index).collect();
            let (mut sum, mut rows) = (E::zero(), 0usize);
            for l in lookups {
                l.check()?;
                let ti = tables.iter().position(|t| t.tag == l.tag).ok_or_else(|| format!("{}: no table of tag {}", l.name, l.tag))?;
                let t = &tables[ti];
                if t.width() != l.parts.len() {
                    return Err(format!("{}: {} parts for a table of width {}", l.name, l.parts.len(), t.width()));
                }
                for x in 0..1usize << l.k {
                    let row = l.row_at(src, x);
                    if index_in(t, &row, &idx[ti]).is_none() {
                        return Err(format!("{}: key off its table at row {x}", l.name));
                    }
                    let d = lc.den(l.tag, &row);
                    sum += d.inverse().ok_or_else(|| format!("{}: zero denominator at row {x}", l.name))?;
                    rows += 1;
                }
            }
            for t in tables {
                t.check()?;
                for (i, m) in src.nonzero_in(t.mult.oracle, t.mult.offset, 1u64 << t.log_rows()) {
                    let row: Vec<E> = t.row(i as usize).into_iter().map(|w| E::from_base(B::from(w))).collect();
                    let d = lc.den(t.tag, &row);
                    sum -= lift(m) * d.inverse().ok_or_else(|| format!("{}: zero denominator at row {i}", t.name))?;
                }
            }
            if sum.is_zero() { Ok(rows) } else { Err(NAME_BALANCE.to_string()) }
        }

        /// The canonical word of `v mod p` for a signed integer.
        pub fn word(v: i128) -> u64 {
            (v.rem_euclid(P as i128)) as u64
        }
    }
}

/// How the denominator enters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenomForm {
    /// `D` a committed row atom, `D_inv` committed (head `ce_probs`).
    Private,
    /// `D` public per row (attention `P_h`).
    Public,
}

/// The shape of 1 division site: `2^k` elements, rows on the top
/// `row_bits` bits, top limbs of `d_top` bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DivShape {
    pub k: usize,
    pub row_bits: u32,
    pub d_top: u32,
    pub form: DenomForm,
}

impl DivShape {
    /// `H1 ce_probs_div`: `256 x 4096`, `D <= 2^28`.
    pub const HEAD_CE_PROBS: DivShape = DivShape { k: 20, row_bits: 8, d_top: 5, form: DenomForm::Private };
    /// `L12 P_h_div`: `4 x 256 x 256`, `D <= 2^32` public.
    pub const LAYER_P_H: DivShape = DivShape { k: 18, row_bits: 10, d_top: 9, form: DenomForm::Public };

    /// The largest `D`: `2 D <= 2^(24 + d_top)`.
    pub fn d_max(&self) -> u64 {
        1u64 << (23 + self.d_top)
    }

    /// The committed columns of the form, in [`DivCol`] order.
    pub fn cols(&self) -> &'static [DivCol] {
        match self.form {
            DenomForm::Private => &[DivCol::RLo, DivCol::RHi, DivCol::SLo, DivCol::POne, DivCol::DInv],
            DenomForm::Public => &[DivCol::RLo, DivCol::SLo, DivCol::POne],
        }
    }

    pub fn check(&self) -> Result<(), String> {
        let ok = (2..=26).contains(&self.k) && self.row_bits as usize <= self.k && (1..=9).contains(&self.d_top);
        if ok { Ok(()) } else { Err(format!("{NAME_DIV_SHAPE}: shape {self:?}")) }
    }

    /// Cells of the committed columns.
    pub fn cells(&self) -> u64 {
        self.cols().iter().map(|c| 1u64 << c.log_size(self)).sum()
    }
}

/// A committed column of the division.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum DivCol {
    RLo,
    RHi,
    SLo,
    POne,
    DInv,
}

impl DivCol {
    pub fn log_size(self, s: &DivShape) -> u32 {
        match self {
            DivCol::DInv => s.row_bits,
            _ => s.k as u32,
        }
    }
}

/// The denominator of the statement.
#[derive(Clone, Debug, PartialEq)]
pub enum DenomSrc {
    /// The `2^row_bits` cells of `D` (top slice).
    Atom(AtomSpec),
    /// `D` per row, public.
    Public(Arc<Vec<u64>>),
}

/// Where every cell of 1 division sits: its own columns on `oracle`, the
/// inputs `e`, `p` (columns of `2^k`) and `D`, the mask from `mask_base` on
/// `mask_oracle`.
#[derive(Clone, Debug, PartialEq)]
pub struct NonnegDivLayout {
    pub shape: DivShape,
    pub oracle: u32,
    pub cols: Vec<(DivCol, u64)>,
    pub e: AtomSpec,
    pub p: AtomSpec,
    pub d: DenomSrc,
    pub mask_oracle: u32,
    pub mask_base: u64,
}

impl NonnegDivLayout {
    /// Cell 0 of a committed column.
    pub fn col_offset(&self, c: DivCol) -> Option<u64> {
        self.cols.iter().find(|e| e.0 == c).map(|e| e.1)
    }

    pub fn col_spec(&self, c: DivCol) -> Option<AtomSpec> {
        let at = self.col_offset(c)?;
        Some(AtomSpec { oracle: self.oracle, offset: at, log_size: c.log_size(&self.shape) })
    }

    fn need(&self, c: DivCol) -> Result<AtomSpec, String> {
        self.col_spec(c).ok_or_else(|| format!("{NAME_DIV_SHAPE}: no column {c:?}"))
    }

    /// The form's columns, the input sizes and the public `D` bounds.
    pub fn check(&self) -> Result<(), String> {
        let s = &self.shape;
        s.check()?;
        let mut want: Vec<DivCol> = s.cols().to_vec();
        let mut have: Vec<DivCol> = self.cols.iter().map(|e| e.0).collect();
        want.sort();
        have.sort();
        if want != have {
            return Err(format!("{NAME_DIV_SHAPE}: columns {have:?}, owed {want:?}"));
        }
        if self.e.log_size as usize != s.k || self.p.log_size as usize != s.k {
            return Err(format!("{NAME_DIV_SHAPE}: e or p not a column of 2^{}", s.k));
        }
        match (&self.d, s.form) {
            (DenomSrc::Atom(a), DenomForm::Private) if a.log_size == s.row_bits => Ok(()),
            (DenomSrc::Public(v), DenomForm::Public) => {
                if v.len() != 1usize << s.row_bits || v.iter().any(|&d| d == 0 || d > s.d_max()) {
                    return Err(format!("{NAME_DIV_SHAPE}: public D off [1, {}]", s.d_max()));
                }
                Ok(())
            }
            _ => Err(format!("{NAME_DIV_SHAPE}: denominator off its form")),
        }
    }

    /// LE words of every public choice (the statement bytes).
    pub fn encode(&self) -> Vec<u8> {
        let mut o = Vec::new();
        let s = &self.shape;
        for w in [s.k as u64, u64::from(s.row_bits), u64::from(s.d_top), s.form as u64, u64::from(self.oracle)] {
            o.extend_from_slice(&w.to_le_bytes());
        }
        for (c, at) in &self.cols {
            o.extend_from_slice(&(*c as u64).to_le_bytes());
            o.extend_from_slice(&at.to_le_bytes());
        }
        for a in [&self.e, &self.p] {
            o.extend_from_slice(&u64::from(a.oracle).to_le_bytes());
            o.extend_from_slice(&a.offset.to_le_bytes());
            o.extend_from_slice(&u64::from(a.log_size).to_le_bytes());
        }
        match &self.d {
            DenomSrc::Atom(a) => {
                o.extend_from_slice(&1u64.to_le_bytes());
                o.extend_from_slice(&u64::from(a.oracle).to_le_bytes());
                o.extend_from_slice(&a.offset.to_le_bytes());
            }
            DenomSrc::Public(v) => {
                o.extend_from_slice(&2u64.to_le_bytes());
                o.extend_from_slice(blake3::hash(&v.iter().flat_map(|d| d.to_le_bytes()).collect::<Vec<u8>>()).as_bytes());
            }
        }
        o.extend_from_slice(&u64::from(self.mask_oracle).to_le_bytes());
        o.extend_from_slice(&self.mask_base.to_le_bytes());
        o
    }

    /// The zero-check atoms in order: Private `p_one, r_lo, r_hi, e, p, D,
    /// D_inv`; Public `p_one`.
    pub fn atoms(&self) -> Result<Vec<AtomSpec>, String> {
        let p_one = self.need(DivCol::POne)?;
        match (&self.d, self.shape.form) {
            (DenomSrc::Atom(d), DenomForm::Private) => {
                Ok(vec![p_one, self.need(DivCol::RLo)?, self.need(DivCol::RHi)?, self.e, self.p, *d, self.need(DivCol::DInv)?])
            }
            _ => Ok(vec![p_one]),
        }
    }

    /// The gates and their names (spec 4.2 items 2 to 4).
    pub fn gates(&self) -> (Vec<Gate>, Vec<&'static str>) {
        let one = E::one();
        match self.shape.form {
            DenomForm::Private => {
                let remainder = Gate::new()
                    .term(one, &[(1, 1)])
                    .term(p2(24), &[(2, 1)])
                    .term(-p2(25), &[(3, 1)])
                    .term(-one, &[(5, 1)])
                    .term(fe(2), &[(4, 1), (5, 1)]);
                let denom = Gate::new().term(one, &[(5, 1), (6, 1)]).term(-one, &[]);
                (vec![Gate::bit(0), remainder, denom], vec![GATE_P_ONE_BIT, GATE_REMAINDER, GATE_DENOM])
            }
            DenomForm::Public => (vec![Gate::bit(0)], vec![GATE_P_ONE_BIT]),
        }
    }

    pub fn statement(&self) -> Result<ZcStatement, String> {
        self.check()?;
        let (gates, _) = self.gates();
        ZcStatement::with_atoms(self.mask_oracle, self.mask_base, self.shape.k, self.atoms()?, gates, MaskPlan::Auto)
    }

    /// The lookups (spec 4.2 items 3 and 4), every leaf affine.
    pub fn lookups(&self) -> Result<Vec<Lookup>, String> {
        self.check()?;
        let (s, k) = (&self.shape, self.shape.k);
        let one = E::one();
        let (r_lo, s_lo, p_one) = (self.need(DivCol::RLo)?, self.need(DivCol::SLo)?, self.need(DivCol::POne)?);
        let i24 = p2_inv(24);
        let mut out = vec![
            Lookup::range(LU_QUOTIENT, k, Affine::atom(self.p).plus(-one, p_one)),
            Lookup::range(LU_R_LO, k, Affine::atom(r_lo)),
            Lookup::range(LU_S_LO, k, Affine::atom(s_lo)),
        ];
        let (r_hi, s_hi) = match &self.d {
            DenomSrc::Atom(d) => {
                let r_hi = self.need(DivCol::RHi)?;
                let s_hi = Affine::konst(-one)
                    .plus(fe(2), *d)
                    .plus(-one, r_lo)
                    .plus(-p2(24), r_hi)
                    .plus(-one, s_lo)
                    .scale(i24);
                (Affine::atom(r_hi), s_hi)
            }
            DenomSrc::Public(dv) => {
                let top = s.row_bits;
                let de: Vec<E> = dv.iter().map(|&d| E::from_base(B::from(d))).collect();
                let dpub = Arc::new(de.iter().map(|&d| d * i24).collect::<Vec<E>>());
                let two_d = Arc::new(de.iter().map(|&d| fe(2) * d * i24).collect::<Vec<E>>());
                let neg_two_d = Arc::new(two_d.iter().map(|&v| -v).collect::<Vec<E>>());
                // r_hi = 2^-24 (2^25 e + D - 2 p D - r_lo)
                let r_hi = Affine::konst(E::zero())
                    .plus(fe(2), self.e)
                    .with(leaf::Term::Public { top, vals: dpub.clone() })
                    .with(leaf::Term::Scaled { col: self.p, top, coefs: neg_two_d })
                    .plus(-i24, r_lo);
                // s_hi = 2^-24 (D - 1 - 2^25 e + 2 p D - s_lo)
                let s_hi = Affine::konst(-i24)
                    .plus(-fe(2), self.e)
                    .with(leaf::Term::Public { top, vals: dpub })
                    .with(leaf::Term::Scaled { col: self.p, top, coefs: two_d })
                    .plus(-i24, s_lo);
                (r_hi, s_hi)
            }
        };
        out.extend(Lookup::narrow(LU_R_HI, k, r_hi, s.d_top));
        out.extend(Lookup::narrow(LU_S_HI, k, s_hi, s.d_top));
        Ok(out)
    }
}

/// The division's wire: its zero-check proof.
#[derive(Clone, Debug, PartialEq)]
pub struct NonnegDivProof {
    pub zc: ZcProof,
}

impl NonnegDivProof {
    pub fn encode(&self) -> Vec<u8> {
        let mut o = DIV_WIRE_MAGIC.to_le_bytes().to_vec();
        o.extend(leaf::encode_zc(&self.zc));
        o
    }

    pub fn read(r: &mut leaf::Rd<'_>) -> Option<Self> {
        if r.u64()? != DIV_WIRE_MAGIC {
            return None;
        }
        Some(NonnegDivProof { zc: leaf::read_zc(r)? })
    }

    pub fn decode(b: &[u8]) -> Result<Self, Refused> {
        let mut r = leaf::Rd::new(b);
        match Self::read(&mut r) {
            Some(p) if r.done() => Ok(p),
            _ => Err(Refused { site: V4Site::Shape, why: NAME_DIV_WIRE.to_string() }),
        }
    }
}

fn shape_refused(why: String) -> Refused {
    Refused { site: V4Site::Shape, why }
}

/// The verifier arm of 1 division: the layout absorbed under
/// [`DIV_STMT`], the masked zero-check, then the lookups for the composed
/// LogUp. No event before the layout checks pass.
pub fn verify_nonneg_div<F: FsChain>(ch: &mut F, lay: &NonnegDivLayout, pf: &NonnegDivProof) -> Result<ArgOut, Refused> {
    let st = lay.statement().map_err(shape_refused)?;
    let lookups = lay.lookups().map_err(shape_refused)?;
    ch.absorb(DIV_STMT, &lay.encode());
    let zc = verify_deg5_zc(ch, &st, &pf.zc)?;
    Ok(ArgOut { zc, lookups })
}

/// The exact integer reference of 1 element (separate from the gates).
pub mod reference {
    /// 1 honest element: the quotient and the limbs.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct DivRow {
        pub p: u64,
        pub p_one: u64,
        pub r_lo: u64,
        pub r_hi: u64,
        pub s_lo: u64,
        pub s_hi: u64,
    }

    /// `p = floor((2^24 e + floor(D/2)) / D)`; `None` if `D = 0`, `p > 2^24`
    /// or a top limb leaves `d_top` bits.
    pub fn div_row(e: u64, d: u64, d_top: u32) -> Option<DivRow> {
        if d == 0 {
            return None;
        }
        let (e, d) = (u128::from(e), u128::from(d));
        let p = ((e << 24) + d / 2) / d;
        if p > 1 << 24 {
            return None;
        }
        let r_val = (e << 25) + d - 2 * p * d;
        let s_val = (2 * d - 1).checked_sub(r_val)?;
        let lo = |v: u128| (v & 0xFF_FFFF) as u64;
        let hi = |v: u128| (v >> 24) as u64;
        if hi(r_val) >> d_top != 0 || hi(s_val) >> d_top != 0 {
            return None;
        }
        Some(DivRow { p: p as u64, p_one: u64::from(p == 1 << 24), r_lo: lo(r_val), r_hi: hi(r_val), s_lo: lo(s_val), s_hi: hi(s_val) })
    }
}

/// Honest witness and proof of 1 division (test-support builds).
#[cfg(any(test, feature = "test-support"))]
pub mod prover {
    use super::leaf::check::SparseCells;
    use super::*;
    use crate::fasr_next::field::P;
    use crate::tv::deg5_zc::prover::{oracle_cell_map, prove_deg5_zc_with, ZcMasks};

    /// Every committed cell of 1 division: the own columns and `p`, plus
    /// `e` and `D` as given (the caller owns them).
    #[derive(Clone, Debug)]
    pub struct DivWitness {
        pub cols: Vec<(AtomSpec, Vec<B>)>,
    }

    impl DivWitness {
        pub fn col(&self, a: &AtomSpec) -> Option<&Vec<B>> {
            self.cols.iter().find(|c| c.0 == *a).map(|c| &c.1)
        }
        pub fn col_mut(&mut self, a: &AtomSpec) -> Option<&mut Vec<B>> {
            self.cols.iter_mut().find(|c| c.0 == *a).map(|c| &mut c.1)
        }
        pub fn to_cells(&self, cells: &mut SparseCells) {
            for (a, v) in &self.cols {
                cells.put_spec(a, v);
            }
        }
    }

    fn bw(v: u64) -> B {
        B::from(v)
    }

    /// The honest witness from `e` (per element) and `D` (per row).
    pub fn witness(lay: &NonnegDivLayout, e: &[u64], d_rows: &[u64]) -> Result<DivWitness, String> {
        lay.check()?;
        let s = lay.shape;
        let (n, rows) = (1usize << s.k, 1usize << s.row_bits);
        if e.len() != n || d_rows.len() != rows {
            return Err(format!("{NAME_DIV_SHAPE}: witness sizes"));
        }
        let mut c: Vec<Vec<B>> = vec![vec![B::zero(); n]; 5];
        let mut p = vec![B::zero(); n];
        for x in 0..n {
            let d = d_rows[x >> (s.k - s.row_bits as usize)];
            let r = reference::div_row(e[x], d, s.d_top).ok_or_else(|| format!("no honest row at {x}"))?;
            p[x] = bw(r.p);
            c[0][x] = bw(r.r_lo);
            c[1][x] = bw(r.r_hi);
            c[2][x] = bw(r.s_lo);
            c[3][x] = bw(r.p_one);
        }
        let d_inv: Vec<B> = d_rows.iter().map(|&d| bw(d).inverse().unwrap_or_else(B::zero)).collect();
        let mut cols = vec![(lay.e, e.iter().map(|&v| bw(v)).collect::<Vec<B>>()), (lay.p, p)];
        if let DenomSrc::Atom(a) = &lay.d {
            cols.push((*a, d_rows.iter().map(|&d| bw(d)).collect()));
        }
        for (i, dc) in [DivCol::RLo, DivCol::RHi, DivCol::SLo, DivCol::POne].into_iter().enumerate() {
            if let Some(a) = lay.col_spec(dc) {
                cols.push((a, c[i].clone()));
            }
        }
        if let Some(a) = lay.col_spec(DivCol::DInv) {
            cols.push((a, d_inv));
        }
        Ok(DivWitness { cols })
    }

    /// The zero-check columns in atom order.
    pub fn zc_cols(lay: &NonnegDivLayout, w: &DivWitness) -> Result<Vec<Vec<B>>, String> {
        lay.atoms()?.iter().map(|a| w.col(a).cloned().ok_or_else(|| format!("{NAME_DIV_SHAPE}: no cells for {a:?}"))).collect()
    }

    /// The mask cells and every cell the closings read, into `cells`.
    pub fn commit(lay: &NonnegDivLayout, w: &DivWitness, masks: &ZcMasks, cells: &mut SparseCells) -> Result<(), String> {
        w.to_cells(cells);
        let st = lay.statement()?;
        cells.merge(&oracle_cell_map(&st, &zc_cols(lay, w)?, masks)?);
        Ok(())
    }

    pub fn masks(lay: &NonnegDivLayout, seed: u64) -> Result<ZcMasks, String> {
        let st = lay.statement()?;
        let plan = st.resolve().map_err(|r| r.why)?;
        let mut r = crate::tv::SplitMix(seed);
        ZcMasks::from_fn(&plan, st.nf, || B::from(r.next_u64() % P))
    }

    /// The prover in the verifier's event order (the layout absorb first).
    pub fn prove<F: FsChain>(ch: &mut F, lay: &NonnegDivLayout, w: &DivWitness, masks: &ZcMasks) -> Result<NonnegDivProof, String> {
        let st = lay.statement()?;
        ch.absorb(DIV_STMT, &lay.encode());
        let noop = &mut |_: usize, _: E, _: E, _: &mut [E]| {};
        Ok(NonnegDivProof { zc: prove_deg5_zc_with(ch, &st, &zc_cols(lay, w)?, masks, E::zero(), noop)? })
    }
}

#[cfg(test)]
mod tests {
    use super::leaf::check::{balance, put_multiplicities, SparseCells};
    use super::leaf::{LuChal, TableSpec};
    use super::prover::*;
    use super::reference::div_row;
    use super::*;
    use crate::fasr_next::field::{canon, P};
    use crate::fasr_next::fs::Blake3Chain;
    use crate::fasr_next::ft_stack::Public;
    use crate::fasr_next::msc::eval_term;
    use crate::goldilocks::lift;
    use crate::tv::deg5_zc::prover::{check_closings, oracle_cell_map, prove_deg5_zc, ZcMasks, NAME_ZC_CLOSE};
    use crate::tv::SplitMix;

    const DATA: u32 = 11;
    const ROOT: Tag = Tag::new(b"b3/test_root");

    fn chain(cells: &SparseCells) -> Blake3Chain {
        let mut ch = Blake3Chain::new(b"b3-div-test", 7, E::FIELD_ID, &[0u8; 32]);
        ch.absorb(ROOT, &cells.root());
        ch
    }

    /// `k = 4`, 4 rows of 4: columns of 16 at `16 i`, `D` and `D_inv` from
    /// 256, the range multiplicities at `2^24`, the mask from 4096.
    fn layout(form: DenomForm, d_pub: Option<Vec<u64>>) -> NonnegDivLayout {
        let shape = DivShape { k: 4, row_bits: 2, d_top: 5, form };
        let col = |i: u64| AtomSpec { oracle: DATA, offset: 16 * i, log_size: 4 };
        let cols = match form {
            DenomForm::Private => vec![(DivCol::RLo, 0), (DivCol::RHi, 16), (DivCol::SLo, 32), (DivCol::POne, 48), (DivCol::DInv, 256)],
            DenomForm::Public => vec![(DivCol::RLo, 0), (DivCol::SLo, 32), (DivCol::POne, 48)],
        };
        let d = match d_pub {
            Some(v) => DenomSrc::Public(Arc::new(v)),
            None => DenomSrc::Atom(AtomSpec { oracle: DATA, offset: 260, log_size: 2 }),
        };
        NonnegDivLayout { shape, oracle: DATA, cols, e: col(4), p: col(5), d, mask_oracle: DATA, mask_base: 4096 }
    }

    fn table() -> TableSpec {
        TableSpec::range24(AtomSpec { oracle: DATA, offset: 1 << 24, log_size: 24 })
    }

    /// `e` in `[0, 2^16]`, row 3 `[2^16, 0, 0, 0]` (`p = 2^24`); `D` the row
    /// sums (the `ce_denom` D-s).
    fn inputs(seed: u64) -> (Vec<u64>, Vec<u64>) {
        let mut r = SplitMix(seed);
        let mut e: Vec<u64> = (0..16).map(|_| r.below((1 << 16) + 1)).collect();
        e[9] = 40_000;
        e[12..16].copy_from_slice(&[1 << 16, 0, 0, 0]);
        let d = (0..4).map(|s| e[4 * s..4 * s + 4].iter().sum::<u64>().max(1)).collect();
        (e, d)
    }

    fn honest(form: DenomForm, seed: u64) -> (NonnegDivLayout, DivWitness) {
        let (e, d) = inputs(seed);
        let lay = layout(form, (form == DenomForm::Public).then(|| d.clone()));
        let w = witness(&lay, &e, &d).unwrap();
        (lay, w)
    }

    /// The composed check on `w` (cells, prove, verify, every closing, the
    /// LogUp balance), with an optional mutant: 1 gate or some lookups dropped.
    fn verdict(lay: &NonnegDivLayout, w: &DivWitness, drop_gate: Option<&str>, drop_lu: &[&str]) -> Result<(usize, usize), String> {
        verdict_keep(lay, w, drop_gate, &|l: &Lookup| !drop_lu.contains(&l.name))
    }

    /// [`verdict`] on the lookups `keep` holds (mutants).
    fn verdict_keep(lay: &NonnegDivLayout, w: &DivWitness, drop_gate: Option<&str>, keep: &dyn Fn(&Lookup) -> bool) -> Result<(usize, usize), String> {
        let (gates, names) = lay.gates();
        let kept: Vec<Gate> = gates.into_iter().zip(names).filter(|(_, n)| Some(*n) != drop_gate).map(|(g, _)| g).collect();
        let st = match drop_gate {
            None => lay.statement()?,
            Some(_) => ZcStatement::with_atoms(lay.mask_oracle, lay.mask_base, lay.shape.k, lay.atoms()?, kept, MaskPlan::Auto)?,
        };
        let plan = st.resolve().map_err(|r| r.why)?;
        let mut r = SplitMix(0x6D61_736B);
        let masks = ZcMasks::from_fn(&plan, st.nf, || B::from(r.next_u64() % P))?;
        let cols = zc_cols(lay, w)?;
        let mut cells = SparseCells::default();
        w.to_cells(&mut cells);
        cells.merge(&oracle_cell_map(&st, &cols, &masks)?);
        let tables = [table()];
        let lus: Vec<Lookup> = lay.lookups()?.into_iter().filter(|l| keep(l)).collect();
        // a key off its table leaves every multiplicity 0; the balance names it
        let _ = put_multiplicities(&mut cells, &lus, &tables);
        let mut vch = chain(&cells);
        let zc = match drop_gate {
            None => {
                let pf = prove(&mut chain(&cells), lay, w, &masks)?;
                verify_nonneg_div(&mut vch, lay, &pf).map_err(|r| format!("verifier: {}", r.why))?.zc
            }
            Some(_) => {
                let pf = prove_deg5_zc(&mut chain(&cells), &st, &cols, &masks)?;
                verify_deg5_zc(&mut vch, &st, &pf).map_err(|r| format!("verifier: {}", r.why))?
            }
        };
        let lc = LuChal::squeeze(&mut vch);
        let n = check_closings(&cells, &zc)?;
        Ok((n, balance(&cells, &lus, &tables, &lc)?))
    }

    fn set(w: &mut DivWitness, a: &AtomSpec, x: usize, v: B) {
        w.col_mut(a).unwrap()[x] = v;
    }

    /// The gates `w` breaks, by name, with their row counts.
    fn gate_violations(lay: &NonnegDivLayout, w: &DivWitness) -> Vec<(&'static str, usize)> {
        let (gates, names) = lay.gates();
        let (atoms, cols, k) = (lay.atoms().unwrap(), zc_cols(lay, w).unwrap(), lay.shape.k);
        let mut out = Vec::new();
        for (g, n) in gates.iter().zip(names) {
            let c = (0..1usize << k)
                .filter(|&x| {
                    let row: Vec<E> = atoms.iter().zip(&cols).map(|(a, c)| lift(c[a.cell_of(k, x)])).collect();
                    !g.eval(&row).is_zero()
                })
                .count();
            if c > 0 {
                out.push((n, c));
            }
        }
        out
    }

    /// (author: Deepak Buddha) The reference pins the spec 4.2 edges (`p =
    /// 2^24` with `p_one`, `D = 2` and 3) and rounds half up on 2,144 pairs.
    #[test]
    fn nonneg_div_reference_pins_the_edges() {
        assert_eq!(div_row(1 << 16, 1 << 16, 5).map(|r| (r.p, r.p_one)), Some((1 << 24, 1)));
        assert_eq!(div_row(0, 1 << 16, 5).map(|r| (r.p, r.p_one)), Some((0, 0)));
        assert_eq!(div_row(1, 3, 5).map(|r| r.p), Some(5_592_405));
        assert_eq!(div_row(1, 2, 5).map(|r| r.p), Some(1 << 23));
        assert_eq!(div_row(1, 0, 5), None);
        let mut n = 0;
        for d in 1..=64u64 {
            for e in 0..=d {
                let r = div_row(e, d, 5).unwrap();
                let twice = 2 * (u128::from(e) << 24);
                let (lo, hi) = (u128::from(2 * r.p - 1) * u128::from(d), u128::from(2 * r.p + 1) * u128::from(d));
                assert!((r.p == 0 || lo <= twice) && twice < hi, "e {e} d {d}");
                n += 1;
            }
        }
        assert_eq!(n, 2144);
    }

    /// (author: Deepak Buddha) Both forms: an honest division proves,
    /// verifies, closes on the opened cells and balances its 7 lookups.
    #[test]
    fn nonneg_div_honest_round_trip_both_forms() {
        for (i, form) in [DenomForm::Private, DenomForm::Public].into_iter().enumerate() {
            let (lay, w) = honest(form, 0xD100 + i as u64);
            assert!(gate_violations(&lay, &w).is_empty());
            let nf = lay.atoms().unwrap().len();
            assert_eq!(verdict(&lay, &w, None, &[]).unwrap(), (1 + nf, 7 * 16), "{form:?}");
            let p1 = w.col(&lay.col_spec(DivCol::POne).unwrap()).unwrap()[12];
            assert_eq!(canon(p1), 1, "{form:?}: the p = 2^24 row");
        }
    }

    /// (author: Deepak Buddha) `F-div-bwd` (1): at `D = 2^24 + 1`, `e = 0`,
    /// `p_fake = (D - 1) (2D)^-1 mod p` meets every gate and every limb; the
    /// quotient leaf refuses it by name, the mutant without it accepts.
    #[test]
    fn f_div_bwd_p_fake_quotient_wrap_is_refused_by_name() {
        for form in [DenomForm::Private, DenomForm::Public] {
            let (mut e, mut d) = inputs(0xD200);
            let dd = (1u64 << 24) + 1;
            d[1] = dd;
            e[4..8].iter_mut().for_each(|v| *v = 0);
            let lay = layout(form, (form == DenomForm::Public).then(|| d.clone()));
            let mut w = witness(&lay, &e, &d).unwrap();
            let fake = canon(B::from(dd - 1) * B::from(2 * dd).inverse().unwrap());
            assert_eq!(fake, 13_834_987_958_198_861_761);
            let x = 6;
            set(&mut w, &lay.p, x, B::from(fake));
            set(&mut w, &lay.col_spec(DivCol::RLo).unwrap(), x, B::from(1u64));
            if let Some(a) = lay.col_spec(DivCol::RHi) {
                set(&mut w, &a, x, B::zero());
            }
            set(&mut w, &lay.col_spec(DivCol::SLo).unwrap(), x, B::zero());
            assert!(gate_violations(&lay, &w).is_empty(), "{form:?}: p_fake meets every gate");
            let err = verdict(&lay, &w, None, &[]).unwrap_err();
            assert_eq!(err, format!("{LU_QUOTIENT}: key off its table at row {x}"), "{form:?}");
            assert!(verdict(&lay, &w, None, &[LU_QUOTIENT]).is_ok(), "{form:?}: mutant without the quotient leaf");
        }
    }

    /// (author: Deepak Buddha) `F-div-bwd` (2): `p + 1` leaves `r_val < 0`
    /// (refused at `r_hi`), `p - 1` leaves `s_val < 0` (refused at `s_hi`);
    /// the mutant without the `s` limbs accepts `p - 1`.
    #[test]
    fn f_div_bwd_one_ulp_quotient_tamper_is_refused_by_name() {
        let (lay, w0) = honest(DenomForm::Private, 0xD300);
        let (rl, rh, sl) = (lay.col_spec(DivCol::RLo).unwrap(), lay.col_spec(DivCol::RHi).unwrap(), lay.col_spec(DivCol::SLo).unwrap());
        let x = 9;
        let (e, d) = inputs(0xD300);
        let dx = i128::from(d[x >> 2]);
        let p0 = i128::from(div_row(e[x], d[x >> 2], 5).unwrap().p);
        assert!(p0 > 0);
        let tamper = |dp: i128| {
            let mut w = w0.clone();
            let p = p0 + dp;
            let r_val = (i128::from(e[x]) << 25) + dx - 2 * p * dx;
            let s_val = 2 * dx - 1 - r_val;
            let (r_lo, s_lo) = (r_val.rem_euclid(1 << 24), s_val.rem_euclid(1 << 24));
            set(&mut w, &lay.p, x, B::from(p as u64));
            set(&mut w, &rl, x, B::from(r_lo as u64));
            set(&mut w, &rh, x, fe((r_val - r_lo) >> 24).coords()[0]);
            set(&mut w, &sl, x, B::from(s_lo as u64));
            w
        };
        for (dp, name) in [(1i128, LU_R_HI), (-1i128, LU_S_HI)] {
            let w = tamper(dp);
            assert!(gate_violations(&lay, &w).is_empty(), "p {dp:+} meets every gate");
            assert_eq!(verdict(&lay, &w, None, &[]).unwrap_err(), format!("{name}: key off its table at row {x}"), "p {dp:+}");
        }
        assert!(verdict(&lay, &tamper(-1), None, &[LU_S_HI]).is_ok(), "mutant without the s_hi limb");
        assert!(verdict(&lay, &tamper(1), None, &[LU_R_HI]).is_ok(), "mutant without the r_hi limb");
    }

    /// (author: Deepak Buddha) `P2-4`, the narrow high bit: `D = 2^28 + 2^25`
    /// (above `d_max`) at `e = 7` gives `r_val = 2^29`, so `r_hi = 2^d_top`
    /// with every gate met; the scaled leaf `2^19 r_hi = 2^24` refuses it, the
    /// mutant without the scaled leaf accepts it.
    #[test]
    fn f_div_bwd_narrow_r_hi_high_bit_is_refused() {
        let (mut e, mut d) = inputs(0xD800);
        e[4..8].copy_from_slice(&[7, 0, 0, 0]);
        d[1] = 7;
        let lay = layout(DenomForm::Private, None);
        let mut w = witness(&lay, &e, &d).unwrap();
        let dd = (1u64 << 28) + (1 << 25);
        assert!(dd > lay.shape.d_max());
        let DenomSrc::Atom(da) = lay.d.clone() else { unreachable!() };
        set(&mut w, &da, 1, B::from(dd));
        set(&mut w, &lay.col_spec(DivCol::DInv).unwrap(), 1, B::from(dd).inverse().unwrap());
        let (rl, rh, sl, po) =
            (lay.col_spec(DivCol::RLo).unwrap(), lay.col_spec(DivCol::RHi).unwrap(), lay.col_spec(DivCol::SLo).unwrap(), lay.col_spec(DivCol::POne).unwrap());
        for x in 4..8 {
            let (ex, dx) = (u128::from(e[x]), u128::from(dd));
            let p = ((ex << 24) + dx / 2) / dx;
            let r_val = (ex << 25) + dx - 2 * p * dx;
            let s_val = 2 * dx - 1 - r_val;
            set(&mut w, &lay.p, x, B::from(p as u64));
            set(&mut w, &po, x, B::from(u64::from(p == 1 << 24)));
            set(&mut w, &rl, x, B::from((r_val & 0xFF_FFFF) as u64));
            set(&mut w, &rh, x, B::from((r_val >> 24) as u64));
            set(&mut w, &sl, x, B::from((s_val & 0xFF_FFFF) as u64));
        }
        assert_eq!(canon(w.col(&rh).unwrap()[4]), 1 << lay.shape.d_top);
        assert!(gate_violations(&lay, &w).is_empty());
        assert_eq!(verdict(&lay, &w, None, &[]).unwrap_err(), format!("{LU_R_HI}: key off its table at row 4"));
        let plain = Affine::atom(rh);
        let one_leaf = |l: &Lookup| l.name != LU_R_HI || l.parts[0] == plain;
        assert!(verdict_keep(&lay, &w, None, &one_leaf).is_ok(), "mutant without the scaled r_hi leaf");
    }

    /// (author: Deepak Buddha) `F-div-bwd` (3): `D = 0` breaks
    /// `DenomNonZero` (refused at the sigma closing); without that gate the
    /// `s_hi` limb still refuses (`s_val = -1`); without both it passes.
    #[test]
    fn f_div_bwd_zero_denominator_is_refused() {
        let (lay, mut w) = honest(DenomForm::Private, 0xD400);
        let DenomSrc::Atom(da) = lay.d.clone() else { unreachable!() };
        set(&mut w, &da, 2, B::zero());
        for x in 8..12 {
            for a in [lay.e, lay.p, lay.col_spec(DivCol::RLo).unwrap(), lay.col_spec(DivCol::RHi).unwrap()] {
                set(&mut w, &a, x, B::zero());
            }
        }
        assert_eq!(gate_violations(&lay, &w), vec![(GATE_DENOM, 4)]);
        assert_eq!(verdict(&lay, &w, None, &[]).unwrap_err(), format!("{NAME_ZC_CLOSE}: sigma"));
        assert_eq!(verdict(&lay, &w, Some(GATE_DENOM), &[]).unwrap_err(), format!("{LU_S_HI}: key off its table at row 8"));
        assert!(verdict(&lay, &w, Some(GATE_DENOM), &[LU_S_HI]).is_ok(), "mutant without both checks");
    }

    /// (author: Deepak Buddha) A `p_one` of 2 breaks the bit gate (sigma
    /// refusal; the mutant without the gate passes the zero-check); a public
    /// `D` off `[1, 2^28]` is refused before any event.
    #[test]
    fn nonneg_div_bit_gate_and_public_bound() {
        let (lay, mut w) = honest(DenomForm::Private, 0xD500);
        let po = lay.col_spec(DivCol::POne).unwrap();
        set(&mut w, &po, 3, B::from(2u64));
        assert_eq!(gate_violations(&lay, &w), vec![(GATE_P_ONE_BIT, 1)]);
        assert_eq!(verdict(&lay, &w, None, &[]).unwrap_err(), format!("{NAME_ZC_CLOSE}: sigma"));
        for bad in [0u64, (1 << 28) + 1] {
            let (_, mut d) = inputs(1);
            d[2] = bad;
            let lay = layout(DenomForm::Public, Some(d));
            let pf = NonnegDivProof { zc: ZcProof { mu_t: E::zero(), rounds: vec![], finals: vec![] } };
            let mut ch = Blake3Chain::new(b"b3-div-test", 7, E::FIELD_ID, &[0u8; 32]);
            let before = ch.digest();
            let r = verify_nonneg_div(&mut ch, &lay, &pf).unwrap_err();
            assert!(r.why.starts_with(NAME_DIV_SHAPE) && r.site == V4Site::Shape, "{}", r.why);
            assert_eq!(ch.digest(), before, "no event before the layout check");
        }
    }

    /// (author: Deepak Buddha) The wire codec round-trips and refuses a cut,
    /// a trailing byte and a limb at `p`; `col_offset` is the layout's map.
    #[test]
    fn nonneg_div_wire_codec_and_col_offsets() {
        let (lay, w) = honest(DenomForm::Private, 0xD600);
        let st = lay.statement().unwrap();
        let plan = st.resolve().unwrap();
        let mut r = SplitMix(5);
        let masks = ZcMasks::from_fn(&plan, st.nf, || B::from(r.next_u64() % P)).unwrap();
        let mut cells = SparseCells::default();
        commit(&lay, &w, &masks, &mut cells).unwrap();
        let pf = prove(&mut chain(&cells), &lay, &w, &masks).unwrap();
        let bytes = pf.encode();
        assert_eq!(NonnegDivProof::decode(&bytes).unwrap(), pf);
        assert!(NonnegDivProof::decode(&bytes[..bytes.len() - 1]).is_err());
        let mut long = bytes.clone();
        long.push(0);
        assert!(NonnegDivProof::decode(&long).is_err());
        let mut bad = bytes;
        bad[16..24].copy_from_slice(&P.to_le_bytes());
        assert!(NonnegDivProof::decode(&bad).is_err());
        assert_eq!(lay.col_offset(DivCol::DInv), Some(256));
        assert_eq!(layout(DenomForm::Public, Some(vec![1; 4])).col_offset(DivCol::RHi), None);
        assert_eq!(DivShape::HEAD_CE_PROBS.cells(), 4 * (1 << 20) + 256);
        assert_eq!(DivShape::LAYER_P_H.cells(), 3 * (1 << 18));
        assert_eq!((DivShape::HEAD_CE_PROBS.d_max(), DivShape::LAYER_P_H.d_max()), (1 << 28, 1 << 32));
    }

    /// (author: Deepak Buddha) The production leaves equal the brute-force
    /// MLE of each lookup's private half at a random point, both forms; the
    /// table leaf equals the brute-force MLE of its public half.
    #[test]
    fn nonneg_div_ftm_leaves_equal_the_brute_force_mle() {
        let mut checked = 0;
        for form in [DenomForm::Private, DenomForm::Public] {
            let (lay, w) = honest(form, 0xD700);
            let mut cells = SparseCells::default();
            w.to_cells(&mut cells);
            let mut ch = chain(&cells);
            let lc = LuChal::squeeze(&mut ch);
            let zeta: Vec<E> = (0..4).map(|_| E::challenge(&mut ch, ROOT)).collect();
            let eqz = leaf::eq_all(&zeta);
            for l in lay.lookups().unwrap() {
                let lf = l.ftm_leaf(&lc, &zeta).unwrap();
                assert!(matches!(lf.public, Public::Num(v) if v == E::one()));
                let got = lf.private_terms.iter().fold(lf.private_const, |a, t| a + eval_term(&cells, t).unwrap());
                let want = (0..16).fold(E::zero(), |a, x| a + eqz[x] * lc.den(l.tag, &l.row_at(&cells, x)));
                assert_eq!(got, want, "{form:?} {}", l.name);
                checked += 1;
            }
        }
        let rows = vec![vec![0i128, 1], vec![1, 2], vec![2, -4], vec![3, 8]];
        let t = TableSpec::tuple("toy", 99, 2, rows.clone(), AtomSpec { oracle: DATA, offset: 0, log_size: 2 });
        let mut ch = Blake3Chain::new(b"b3-div-test", 7, E::FIELD_ID, &[0u8; 32]);
        let lc = LuChal::squeeze(&mut ch);
        let zeta: Vec<E> = (0..2).map(|_| E::challenge(&mut ch, ROOT)).collect();
        let eqz = leaf::eq_all(&zeta);
        let want = (0..4).fold(E::zero(), |a, i| a + eqz[i] * lc.den(99, &[fe(rows[i][0]), fe(rows[i][1])]));
        assert_eq!(t.public_den(&lc, &zeta).unwrap(), want);
        assert_eq!(checked, 14);
    }
}
