//! Stage B.3 factored 8-bit `TYPE_FP8` Form-B1-K17 E4M3 cast
//! (`TV_STAGE_B3_E4M3_BWD_SPEC.md` v2.6 section 3.1), verifier side, and the
//! low-weight zero-check [`bzc`] that its block and row sums use. Author:
//! Deepak Buddha.
//!
//! Tile-major `x = (row i, tile t, element u)`: `n_c` low bits `u`, `bk`
//! bits `t`, `rbits` bits `i`. Per element: input `w` (an atom of `2^k`
//! cells, `|w| <= 2^24` 1-limb incl. `L13` 25-bit unsigned, `|w| <= 2^48 +
//! 2^30` 2-limb: bounds owed by the producer), code `c`, argmax bit `oh`,
//! the bracket `lo = LO(c, t_b)` (+ `hi = HI(c, t_b)` 2-limb; 1-limb `hi =
//! lo + l_top + h_top`), the limbs of `l = s_w w - lo`, `h = hi - s_w w`,
//! and `m_0 = m_0(c)` on the `2^-9` grid (the matmul operand).
//! Per tile, in spec order: `sig, v_b, t_b, s_w, e_b, nz, tile_mul, rmo, af,
//! am, l0, de, lb_en, abs_vb, fs, inv_vb` (+ `l1, ineg` 2-limb).
//! Per row: `e_floor, row_nz`. Grid `g` per tile (a constant or an atom).
//! The gates read `w` through a [`bzc::AtomRead`] (a public scale times a
//! rotation of the cell index, a transpose, plus a public sparse addend),
//! so `H2` and `H3` read `dlogits = mant (ce_p - 2^24 onehot)` (`H3`
//! transposed) with 0 committed cells.
//!
//! Gates (degree <= 3, 1 zero-check per site, plan `Last`):
//!
//! * element: `oh` bit; `(1 - nz) (w | c | oh) = 0`; the bracket limbs
//!   `l_top - s_w w + lo` (1-limb), the collapsed
//!   `l_lo + 2^24 (1 - ineg) l_top - s_w w + lo`, `h_lo + 2^24 h_top + s_w w
//!   - hi` and the wrap-kill `ineg (l_top - w - 2^23)` (2-limb); the tile
//!   sums `sum_u oh = nz`, `sum_u oh w = v_b` (weight `Low(n_c)`).
//! * tile: bits `nz, sig, af, am, rmo` (+ `ineg`); `lb_en = nz (1 - af) (1
//!   - am)`; `abs_vb = (1 - 2 sig) v_b`; the A17 lower bracket `lb_en (s_w
//!   abs_vb - 224 2^10 t_b - 1 - l0 - 2^24 l1) = 0`; `af fs = 0`; `am (e_b +
//!   126) = 0`;
//!   `fs = nz (e_b - e_floor)`; `(1 - nz) (v_b | e_b | tile_mul | inv_vb) =
//!   0`; the non-zero witness `abs_vb inv_vb - nz = 0` (on the tile's `nz`,
//!   never `row_nz`); the sentinel `(1 - nz) (de - 63) = 0` and key `nz (de -
//!   e_b + g - 8) = 0`; `rmo (1 - nz) = 0`, `rmo (fs - 6) = 0`.
//! * row: `row_nz` bit, `(1 - row_nz) nz = 0`, `(1 - row_nz) e_floor = 0`,
//!   `sum_t rmo = row_nz` (weight `Low(n_c + bk)`).
//!
//! Lookups (affine leaves): `(c, t_b, lo, hi)` in the bracket table (every
//! valid code at every `t_b` of the class, plus the inactive row `(0, 0, 0,
//! 0)`), `(c, m_0)` in the 256-row `TYPE_FP8` table, the limbs in `[0,
//! 2^24)`, `(de, nz, s_w, t_b[, ineg])` in `ShiftPair` (keys `0 ..= 24` or
//! `0 ..= 48` at `nz = 1`, the sentinel `(63, 0, 0, 0)` padding 64 rows),
//! `l0 [, l1]` in `[0, 2^24)`, `e_b + 126` and `126 - e_b` in `[0, 2^24)`
//! (so `e_b in [-126, 126]`), `(fs, nz, tile_mul)` in the 8-row power table
//! (`fs in [0, 6]`, `tile_mul = 2^fs` active, `(0, 0, 0)` inactive).
//!
//! Deviations from the spec text, each for an argument the spec leaves
//! open: `nz` in the `ShiftPair` key (at `g = e_b - 55` the key gate gives
//! `de = 63` on an active tile, whose sentinel `s_w = t_b = 0` casts any
//! `w` to code 0); `lo` (+ `hi` 2-limb) per element (LogUp* needs a commit
//! after its challenge, the v2.6 `O_head_bwd` form).
#![forbid(unsafe_code)]

use self::bzc::{verify_bzc, AtomRead, BzcStatement, Weight};
use crate::fasr_next::fs::{FsChain, Tag};
use crate::fasr_next::nonneg_div::leaf::{self, Affine, ArgOut, Lookup, TableSpec};
use crate::fasr_next::nonneg_div::{fe, p2, p2_inv};
use crate::goldilocks::Ext as E;
use crate::skel::v4v::{Refused, V4Site};
use crate::tv::deg5_zc::{AtomSpec, Gate, MaskPlan, ZcProof, ZcStatement};
use ark_ff::One;

/// Masked zero-check with per-gate weights `eq(tau, x)` or `eq(tau[m..],
/// x[m..])`: a `Low(m)` gate sums over the low `m` bits, so `a - 2^-m b`
/// with `b` a top slice proves `sum_{x_lo} a = b` per tile. The masked unit,
/// layout, closings and wire are those of [`crate::tv::deg5_zc`]; the
/// statement and its tags are its own.
pub mod bzc {
    use crate::fasr_next::field::ChallengeField;
    use crate::fasr_next::fs::{absorb_ext, challenges, FsChain, Tag};
    use crate::fasr_next::msc::{LinClaim, LinTerm};
    use crate::fasr_next::site::{self, Site};
    use crate::fasr_next::tags::SC_FINALS;
    use crate::goldilocks::Ext as E;
    use crate::resident::reduce::masked_port as mp;
    use crate::skel::v4v::bwd::home_term;
    use crate::skel::v4v::masked_arm::{verify_unit, MaskedUnit};
    use crate::skel::v4v::{Refused, V4Site};
    use crate::fasr_next::nonneg_div::fe;
    use crate::fasr_next::nonneg_div::leaf::eq_idx;
    use crate::tv::deg5_zc::{ZcOut, ZcProof, ZcStatement, NAME_ZC_SHAPE, NAME_ZC_ZERO};
    use ark_ff::{One, Zero};
    use std::sync::Arc;

    pub const BZC_STMT: Tag = Tag::new(b"b3/bzc_stmt");
    pub const BZC_TAU: Tag = Tag::new(b"b3/bzc_tau");
    pub const BZC_ALPHA: Tag = Tag::new(b"b3/bzc_alpha");
    pub const BZC_MAGIC: u64 = u64::from_le_bytes(*b"B3BZCv01");
    pub const NAME_BZC: &str = "b3 block zero-check";

    /// The weight of 1 gate.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Weight {
        /// `eq(tau, x)`, times the gate's selector if it has one.
        Eq,
        /// `eq(tau[m..], x[m..])`: the gate sums over the low `m` bits.
        Low(u32),
    }

    /// How row `x` of `2^k` rows reads a column atom: `scale` times the cell
    /// `x` with its low `rot` bits moved to the top (a transpose; `rot = 0`
    /// reads cell `x`), plus the public sparse addend `add` (`(row, value)`,
    /// rows strictly rising). Its MLE at `p` is `scale` times the column's
    /// at [`Self::point`] plus the addend's at `p`: 0 cells, 0 rounds, the
    /// gate degrees unchanged (`scale` is the closing term's coefficient).
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct AtomRead {
        pub rot: u32,
        pub add: Arc<Vec<(u64, i128)>>,
        /// Public, nonzero in the field.
        pub scale: i128,
    }

    impl Default for AtomRead {
        fn default() -> Self {
            AtomRead { rot: 0, add: Arc::default(), scale: 1 }
        }
    }

    impl AtomRead {
        pub fn is_identity(&self) -> bool {
            self.rot == 0 && self.add.is_empty() && self.scale == 1
        }

        /// The closing coefficient of the column: `scale` in the field.
        pub fn coef(&self) -> E {
            fe(self.scale)
        }

        /// The cell that row `x` of `2^k` rows reads.
        pub fn cell(&self, k: usize, x: usize) -> usize {
            let r = self.rot as usize;
            (x >> r) | ((x & ((1usize << r) - 1)) << (k - r))
        }

        /// The point of the column's cells for the row point `p`.
        pub fn point(&self, p: &[E]) -> Vec<E> {
            let r = (self.rot as usize).min(p.len());
            p[r..].iter().chain(&p[..r]).copied().collect()
        }

        /// The addend at row `x`.
        pub fn add_at(&self, x: u64) -> i128 {
            self.add.binary_search_by_key(&x, |e| e.0).map_or(0, |i| self.add[i].1)
        }

        /// The addend's MLE at the row point `p`.
        pub fn add_mle(&self, p: &[E]) -> E {
            self.add.iter().fold(E::zero(), |a, &(x, v)| a + fe(v) * eq_idx(p, x))
        }

        /// `rot < k`, the addend rows strictly rising below `2^k`, `scale`
        /// nonzero in the field.
        pub fn check(&self, k: usize) -> Result<(), String> {
            let rising = self.add.windows(2).all(|w| w[0].0 < w[1].0);
            let inside = self.add.last().map_or(true, |e| u128::from(e.0) < (1u128 << k));
            if (self.rot as usize) < k && rising && inside && !self.coef().is_zero() {
                Ok(())
            } else {
                Err(format!("{NAME_BZC}: read rot {} scale {} with {} addend rows off {k} variables", self.rot, self.scale, self.add.len()))
            }
        }

        /// LE words: `rot`, `scale` (16 bytes), the addend count, then per
        /// row `row` and `value` (16 bytes).
        pub fn encode_to(&self, o: &mut Vec<u8>) {
            o.extend_from_slice(&u64::from(self.rot).to_le_bytes());
            o.extend_from_slice(&self.scale.to_le_bytes());
            o.extend_from_slice(&(self.add.len() as u64).to_le_bytes());
            for &(x, v) in self.add.iter() {
                o.extend_from_slice(&x.to_le_bytes());
                o.extend_from_slice(&v.to_le_bytes());
            }
        }
    }

    #[derive(Clone, Debug, PartialEq)]
    pub struct BzcStatement {
        pub zc: ZcStatement,
        pub weights: Vec<Weight>,
        /// The non-identity reads by atom, atoms strictly rising.
        pub reads: Vec<(usize, AtomRead)>,
    }

    /// `eq(a, b)` over equal lengths.
    pub fn eq_pts(a: &[E], b: &[E]) -> E {
        a.iter().zip(b).fold(E::one(), |acc, (&x, &y)| acc * (x * y + (E::one() - x) * (E::one() - y)))
    }

    impl BzcStatement {
        pub fn new(zc: ZcStatement, weights: Vec<Weight>) -> Result<Self, String> {
            Self::with_reads(zc, weights, Vec::new())
        }

        pub fn with_reads(zc: ZcStatement, weights: Vec<Weight>, reads: Vec<(usize, AtomRead)>) -> Result<Self, String> {
            let st = BzcStatement { zc, weights, reads };
            st.check()?;
            Ok(st)
        }

        /// The read of atom `a`, if it is not the identity.
        pub fn read(&self, a: usize) -> Option<&AtomRead> {
            self.reads.iter().find(|r| r.0 == a).map(|r| &r.1)
        }

        /// 1 weight per gate; `Low(m)` with `1 <= m <= k` and no selector;
        /// every read on a column atom, not the identity, atoms rising.
        pub fn check(&self) -> Result<(), String> {
            if self.weights.len() != self.zc.gates.len() {
                return Err(format!("{NAME_BZC}: {} weights for {} gates", self.weights.len(), self.zc.gates.len()));
            }
            for (g, w) in self.zc.gates.iter().zip(&self.weights) {
                if let Weight::Low(m) = w {
                    if *m == 0 || *m as usize > self.zc.k || g.sel.is_some() {
                        return Err(format!("{NAME_BZC}: weight Low({m}) on {} variables", self.zc.k));
                    }
                }
            }
            let specs = self.zc.layout.atom_specs(self.zc.k);
            let mut last: Option<usize> = None;
            for (a, r) in &self.reads {
                let column = specs.get(*a).is_some_and(|s| s.log_size as usize == self.zc.k);
                if !column || last.is_some_and(|l| l >= *a) || r.is_identity() {
                    return Err(format!("{NAME_BZC}: read of atom {a} off a column, the identity or out of order"));
                }
                r.check(self.zc.k)?;
                last = Some(*a);
            }
            Ok(())
        }

        /// Magic, the zero-check statement after its length, 1 word per
        /// weight, then the read count and per read its atom and words.
        pub fn encode(&self) -> Vec<u8> {
            let mut o = BZC_MAGIC.to_le_bytes().to_vec();
            let z = self.zc.encode();
            o.extend_from_slice(&(z.len() as u64).to_le_bytes());
            o.extend(z);
            o.extend_from_slice(&(self.weights.len() as u64).to_le_bytes());
            for w in &self.weights {
                let v = match w {
                    Weight::Eq => 0u64,
                    Weight::Low(m) => 1 + u64::from(*m),
                };
                o.extend_from_slice(&v.to_le_bytes());
            }
            o.extend_from_slice(&(self.reads.len() as u64).to_le_bytes());
            for (a, r) in &self.reads {
                o.extend_from_slice(&(*a as u64).to_le_bytes());
                r.encode_to(&mut o);
            }
            o
        }

        /// `W_g(p)`.
        pub fn weight(&self, g: usize, tau: &[E], p: &[E]) -> E {
            match self.weights[g] {
                Weight::Eq => match &self.zc.gates[g].sel {
                    None => eq_pts(tau, p),
                    Some(s) => s.weight(tau, p),
                },
                Weight::Low(m) => eq_pts(&tau[m as usize..], &p[m as usize..]),
            }
        }
    }

    fn shape(why: String) -> Refused {
        Refused { site: V4Site::Shape, why }
    }

    fn live(what: &str, x: E) -> Result<(), Refused> {
        match site::check(Site::DsWeight, !x.is_zero()) {
            Some(()) => Ok(()),
            None => Err(Refused { site: V4Site::Input, why: format!("{NAME_ZC_ZERO}: {what}") }),
        }
    }

    /// Verify 1 masked zero-check of `st` on `ch` and build its closings.
    /// Shape refusals come before any event.
    pub fn verify_bzc<F: FsChain>(ch: &mut F, st: &BzcStatement, pf: &ZcProof) -> Result<ZcOut, Refused> {
        st.check().map_err(shape)?;
        let zc = &st.zc;
        let plan = zc.resolve()?;
        let widths: Vec<usize> = pf.rounds.iter().map(Vec::len).collect();
        if widths != plan.degs || pf.finals.len() != zc.nf {
            return Err(shape(format!("{NAME_ZC_SHAPE}: round widths {widths:?}, owed {:?}; {} finals, owed {}", plan.degs, pf.finals.len(), zc.nf)));
        }
        ch.absorb(BZC_STMT, &st.encode());
        let tau: Vec<E> = challenges(ch, BZC_TAU, zc.k);
        let alpha = E::challenge(ch, BZC_ALPHA);
        if zc.gates.len() > 1 {
            live("alpha", alpha)?;
        }
        let unit = MaskedUnit { mu_t: Some(pf.mu_t), rounds: &pf.rounds, finals: &pf.finals };
        let phi = |p: &[E], f: &[E]| {
            let mut fr = f.to_vec();
            for (a, r) in &st.reads {
                if let Some(v) = fr.get_mut(*a) {
                    *v += r.add_mle(p);
                }
            }
            let (mut acc, mut ap) = (E::zero(), E::one());
            for (g, gate) in zc.gates.iter().enumerate() {
                acc += ap * st.weight(g, &tau, p) * gate.eval(&fr);
                ap *= alpha;
            }
            acc
        };
        let out = verify_unit(ch, true, E::zero(), &plan.degs, &plan.ts, &unit, phi)?;
        live("eps", out.eps)?;
        absorb_ext(ch, SC_FINALS, &pf.finals);
        let lay = &zc.layout;
        let mut kc = None;
        let mut terms = Vec::new();
        for (j, &r) in out.point.iter().enumerate() {
            let bt = mp::round_block_with(&mut kc, r, plan.degs[j], lay.blocks[j]).map_err(|why| Refused { site: V4Site::Input, why })?;
            terms.extend(bt.into_iter().map(|t| LinTerm { oracle: lay.oracle, ..t }));
        }
        let sigma_claim = LinClaim { terms, value: out.sigma }.canonical();
        let mut atom_claims = Vec::with_capacity(zc.nf);
        for ((a, &fin), s) in pf.finals.iter().enumerate().zip(lay.atom_specs(zc.k)) {
            let (point, coef) = st.read(a).map_or_else(|| (s.point_of(&out.point), E::one()), |r| (r.point(&out.point), r.coef()));
            let data = LinTerm { oracle: s.oracle, offset: s.offset, log_size: s.log_size, point, coef };
            let home = home_term(lay.oracle, lay.homes[a], out.kappas[plan.group_of[a]])?;
            atom_claims.push(LinClaim { terms: vec![data, home], value: fin }.canonical());
        }
        Ok(ZcOut { tau, alpha, eps: out.eps, point: out.point, sigma: out.sigma, kappas: out.kappas, plan, sigma_claim, atom_claims })
    }

    /// The CPU prover of [`verify_bzc`] (test-support builds).
    #[cfg(any(test, feature = "test-support"))]
    pub mod prover {
        use super::*;
        use crate::fasr_next::field::B;
        use crate::fasr_next::tags::{MSC_EPS, MSC_MU_T, SC_CH, SC_ROUND};
        use crate::goldilocks::{lift, Goldilocks};
        use crate::resident::reduce::masked_arm::{block, kappa};
        use crate::tv::deg5_zc::prover::{block_value, home_value, ZcMasks};
        use crate::tv::deg5_zc::{eq_table, fold, Selector};

        fn table(st: &BzcStatement, g: usize, tau: &[E], k: usize) -> Vec<E> {
            match st.weights[g] {
                Weight::Eq => {
                    let e = eq_table(tau);
                    match &st.zc.gates[g].sel {
                        None => e,
                        Some(s) => e.iter().zip(s.values(k)).map(|(&a, b)| a * b).collect(),
                    }
                }
                Weight::Low(m) => {
                    let hi = eq_table(&tau[m as usize..]);
                    (0..1usize << k).map(|x| hi[x >> m]).collect()
                }
            }
        }

        /// The value of every atom on every row, through its read.
        pub fn row_tables(st: &BzcStatement, cols: &[Vec<B>]) -> Vec<Vec<E>> {
            let k = st.zc.k;
            let specs = st.zc.layout.atom_specs(k);
            let rows = 1usize << k;
            let mut tabs: Vec<Vec<E>> = Vec::with_capacity(cols.len());
            for (a, (c, s)) in cols.iter().zip(&specs).enumerate() {
                let t = match st.read(a) {
                    None => (0..rows).map(|x| lift(c[s.cell_of(k, x)])).collect(),
                    Some(r) => {
                        let sc = r.coef();
                        let mut t: Vec<E> = (0..rows).map(|x| sc * lift(c[r.cell(k, x)])).collect();
                        for &(x, v) in r.add.iter() {
                            t[x as usize] += fe(v);
                        }
                        t
                    }
                };
                tabs.push(t);
            }
            tabs
        }

        /// The honest prover in the verifier's event order; `hook(j, msg)` may
        /// change round `j`'s message before its absorb.
        pub fn prove_bzc_with<F: FsChain>(
            ch: &mut F,
            st: &BzcStatement,
            cols: &[Vec<B>],
            masks: &ZcMasks,
            hook: &mut dyn FnMut(usize, &mut [E]),
        ) -> Result<ZcProof, String> {
            st.check()?;
            let zc = &st.zc;
            let plan = zc.resolve().map_err(|r| r.why)?;
            let (k, nf) = (zc.k, zc.nf);
            let specs = zc.layout.atom_specs(k);
            let cols_ok = cols.len() == nf && cols.iter().zip(&specs).all(|(c, s)| c.len() == 1usize << s.log_size);
            if !cols_ok || masks.homes.len() != nf || masks.blocks.len() != plan.degs.len() {
                return Err(format!("{NAME_BZC}: witness or mask cells"));
            }
            let nes: Vec<usize> = plan.degs.iter().map(|&d| block::block_shape(d).map(|s| s.0)).collect::<Result<_, _>>()?;
            let s_at = |j: usize, y: E| block_value(&masks.blocks[j], nes[j], y);
            let pow2 = |n: usize| lift(Goldilocks::from(1u64 << n));
            ch.absorb(BZC_STMT, &st.encode());
            let tau: Vec<E> = challenges(ch, BZC_TAU, k);
            let alpha = E::challenge(ch, BZC_ALPHA);
            let m: Vec<E> = masks.homes.iter().map(home_value).collect();
            let mut suffix = vec![E::zero(); k + 1];
            for j in (0..k).rev() {
                suffix[j] = suffix[j + 1] + s_at(j, E::zero()) + s_at(j, E::one());
            }
            let mu_t = pow2(k - 1) * suffix[0];
            absorb_ext(ch, MSC_MU_T, &[mu_t]);
            let eps = E::challenge(ch, MSC_EPS);
            let mut tabs = row_tables(st, cols);
            let mut wts: Vec<Vec<E>> = Vec::new();
            let mut keys: Vec<(Weight, Option<Selector>)> = Vec::new();
            let mut widx = Vec::with_capacity(zc.gates.len());
            for (g, gate) in zc.gates.iter().enumerate() {
                let key = (st.weights[g], gate.sel.clone());
                match keys.iter().position(|u| *u == key) {
                    Some(i) => widx.push(i),
                    None => {
                        wts.push(table(st, g, &tau, k));
                        keys.push(key);
                        widx.push(wts.len() - 1);
                    }
                }
            }
            let t_of: Vec<usize> = (0..nf).map(|a| plan.t_of(a)).collect();
            let mut kap = vec![E::zero(); nf];
            let mut fixed = E::zero();
            let mut rounds = Vec::with_capacity(k);
            let mut pt = Vec::with_capacity(k);
            let mut atoms = vec![E::zero(); nf];
            for j in 0..k {
                let d = plan.degs[j];
                let half = wts[0].len() / 2;
                let later = if j + 1 < k { pow2(k - 2 - j) * suffix[j + 1] } else { E::zero() };
                let mut h = Vec::with_capacity(d + 1);
                for x in 0..=d {
                    let xe = lift(Goldilocks::from(x as u64));
                    let kx = kappa(xe);
                    let mut g = E::zero();
                    for i in 0..half {
                        for (a, v) in atoms.iter_mut().enumerate() {
                            let (lo, hi) = (tabs[a][2 * i], tabs[a][2 * i + 1]);
                            *v = lo + xe * (hi - lo) + m[a] * if t_of[a] == j { kx } else { kap[a] };
                        }
                        let mut ap = E::one();
                        for (gate, &wi) in zc.gates.iter().zip(&widx) {
                            let w = wts[wi][2 * i] + xe * (wts[wi][2 * i + 1] - wts[wi][2 * i]);
                            g += ap * w * gate.eval(&atoms);
                            ap *= alpha;
                        }
                    }
                    h.push(eps * g + pow2(k - 1 - j) * (fixed + s_at(j, xe)) + later);
                }
                let mut msg: Vec<E> = std::iter::once(h[0]).chain(h[2..].iter().copied()).collect();
                hook(j, &mut msg);
                absorb_ext(ch, SC_ROUND, &msg);
                let r = E::challenge(ch, SC_CH);
                tabs.iter_mut().for_each(|t| fold(t, r));
                wts.iter_mut().for_each(|t| fold(t, r));
                fixed += s_at(j, r);
                for a in (0..nf).filter(|&a| t_of[a] == j) {
                    kap[a] = kappa(r);
                }
                pt.push(r);
                rounds.push(msg);
            }
            let finals: Vec<E> = (0..nf).map(|a| tabs[a][0] - st.read(a).map_or(E::zero(), |r| r.add_mle(&pt)) + m[a] * kap[a]).collect();
            absorb_ext(ch, SC_FINALS, &finals);
            Ok(ZcProof { mu_t, rounds, finals })
        }

        pub fn prove_bzc<F: FsChain>(ch: &mut F, st: &BzcStatement, cols: &[Vec<B>], masks: &ZcMasks) -> Result<ZcProof, String> {
            prove_bzc_with(ch, st, cols, masks, &mut |_: usize, _: &mut [E]| {})
        }

        /// The gates `cols` breaks, by name: an `Eq` gate per row, a `Low(m)`
        /// gate per tile of `2^m` rows.
        pub fn violations(st: &BzcStatement, names: &[&'static str], cols: &[Vec<B>]) -> Vec<&'static str> {
            let k = st.zc.k;
            let tabs = row_tables(st, cols);
            let rows: Vec<Vec<E>> = (0..1usize << k).map(|x| tabs.iter().map(|t| t[x]).collect()).collect();
            let mut out = Vec::new();
            for ((g, w), n) in st.zc.gates.iter().zip(&st.weights).zip(names) {
                let m = match w {
                    Weight::Eq => 0,
                    Weight::Low(m) => *m as usize,
                };
                let bad = (0..1usize << (k - m)).any(|t| !(0..1usize << m).fold(E::zero(), |a, u| a + g.eval(&rows[(t << m) | u])).is_zero());
                if bad {
                    out.push(*n);
                }
            }
            out
        }
    }
}

pub const CAST_STMT: Tag = Tag::new(b"b3/cast_stmt");
pub const NAME_CAST_SHAPE: &str = "b1 k17 cast: layout";
pub const NAME_CAST_WIRE: &str = "b1 k17 cast: proof wire";
pub const CAST_WIRE_MAGIC: u64 = u64::from_le_bytes(*b"B3K17PF1");
pub const SHIFT_PAIR_SENTINEL: u64 = 63;
pub const SHIFT_PAIR_LOG_ROWS: u32 = 6;
pub const POW_LOG_ROWS: u32 = 3;
pub const DELTA_MIN: i64 = -8;
/// `448 * 2^10` and `224 * 2^10` on the `2^-10` half-ulp grid.
pub const E4M3_TOP10: i64 = 458_752;
pub const TIGHT10: i64 = 229_376;
pub const FLOOR_BINADES: i64 = 6;
pub const TAG_SHIFT_1L: u64 = 0x5301;
pub const TAG_SHIFT_2L: u64 = 0x5302;
pub const TAG_BRACKET_1L: u64 = 0x5303;
pub const TAG_BRACKET_2L: u64 = 0x5304;
pub const TAG_POW: u64 = 0x5305;
pub const TAG_TYPE_FP8: u64 = 0x5306;
pub const TYPE_FP8_LOG_ROWS: u32 = 8;

/// Lookup names (spec section 5 refusals).
pub const LU_CAST_FINAL: &str = "CastFinal";
pub const LU_TYPE_FP8: &str = "TypeFp8Lookup";
pub const LU_RANGE_L: &str = "RangeLogUp: l";
pub const LU_RANGE_H: &str = "RangeLogUp: h";
pub const LU_NEG_DELTA: &str = "NegDeltaRange";
pub const LU_SHIFT_PAIR: &str = "ShiftPairLookup";
pub const LU_TIGHT: &str = "CastLowerBracket";
pub const LU_UE8M0: &str = "A17_UE8M0_RANGE";
pub const LU_FLOOR: &str = "A17_CLAMP_FLOOR";

/// Gate names.
pub const G_BIT_OH: &str = "CastBit: oh";
pub const G_IZ_W: &str = "InactiveTileZero: w";
pub const G_IZ_CODE: &str = "InactiveTileZero: code";
pub const G_IZ_OH: &str = "InactiveTileZero: oh";
pub const G_L_BRACKET: &str = "CastFinal: l bracket";
pub const G_H_BRACKET: &str = "CastFinal: h bracket";
pub const G_WRAP_KILL: &str = "NegDeltaRange: wrap-kill";
pub const G_OH_COUNT: &str = "CastMax: sum oh = nz";
pub const G_VB: &str = "CastMax: sum oh w = v_b";
pub const G_BIT_NZ: &str = "CastBit: nz";
pub const G_BIT_SIG: &str = "CastBit: sig";
pub const G_BIT_AF: &str = "CastBit: at_floor";
pub const G_BIT_AM: &str = "CastBit: at_min126";
pub const G_BIT_RMO: &str = "CastBit: row_max_oh";
pub const G_BIT_INEG: &str = "CastBit: is_neg_delta";
pub const G_LB_EN: &str = "CastLowerBracket: lb_en";
pub const G_ABS_VB: &str = "CastLowerBracket: abs_vb";
pub const G_LOWER: &str = "CastLowerBracket: bracket";
pub const G_AT_FLOOR: &str = "A17_CLAMP_FLOOR: at_floor";
pub const G_AT_MIN: &str = "A17_UE8M0_RANGE: at_min126";
pub const G_FLOOR_SLACK: &str = "A17_CLAMP_FLOOR: floor slack";
pub const G_IZ_VB: &str = "InactiveTileZero: v_b";
pub const G_IZ_EB: &str = "InactiveTileZero: e_b";
pub const G_IZ_TMUL: &str = "InactiveTileZero: tile_mul";
pub const G_IZ_INV_VB: &str = "InactiveTileZero: inv_vb";
pub const G_INV_VB: &str = "CastTileNonZero: abs_vb inv_vb = nz";
pub const G_SENTINEL: &str = "ShiftPairSentinel";
pub const G_SHIFT_KEY: &str = "ShiftPairKey";
pub const G_RMO_ACTIVE: &str = "RowMaxAttained: active";
pub const G_RMO_MAX: &str = "RowMaxAttained: e_b = e_floor + 6";
pub const G_BIT_ROWNZ: &str = "RowMaxAttained: row_nz bit";
pub const G_ROW_INACTIVE: &str = "RowMaxAttained: inactive row";
pub const G_ROW_FLOOR0: &str = "RowMaxAttained: zero row floor";
pub const G_ROW_SUM: &str = "RowMaxAttained: sum_t row_max_oh = row_nz";

/// `value * 2^10` of an E4M3FN code; `None` for the NaN codes and `0x80`
/// (empty under the single zero).
pub fn e4m3_v10(code: u8) -> Option<i64> {
    if code & 0x7F == 0x7F || code == 0x80 {
        return None;
    }
    let (e, m) = (i64::from((code >> 3) & 0xF), i64::from(code & 7));
    let mag = if e == 0 { 2 * m } else { (8 + m) << e };
    Some(if code & 0x80 != 0 { -mag } else { mag })
}

/// The RNE fiber `(M_lo, M_hi, lo_adj, hi_adj)` of a code at `t_b = 1`: the
/// midpoints to its neighbours, an adjustment 1 at an interior midpoint
/// next to an odd code (the tie goes to the even neighbour).
pub fn fiber10(code: u8) -> Option<(i64, i64, i64, i64)> {
    let v = e4m3_v10(code)?;
    let mag = code & 0x7F;
    let (lo, hi, la, ha) = if mag == 0 {
        (-1, 1, 0, 0)
    } else {
        let g = v.abs();
        let odd = i64::from(mag & 1);
        let lo = (g + e4m3_v10(mag - 1)?) / 2;
        let (hi, ha) = if mag == 0x7E { (g, 0) } else { ((g + e4m3_v10(mag + 1)?) / 2, odd) };
        (lo, hi, odd, ha)
    };
    Some(if code & 0x80 != 0 { (-hi, -lo, ha, la) } else { (lo, hi, la, ha) })
}

/// `(LO, HI)` of `code` at `t_b`, with or without the tie adjustments.
pub fn bracket(code: u8, t_b: i128, adj: bool) -> Option<(i128, i128)> {
    let (lo, hi, la, ha) = fiber10(code)?;
    let (la, ha) = if adj { (la, ha) } else { (0, 0) };
    Some((i128::from(lo) * t_b + i128::from(la), i128::from(hi) * t_b - i128::from(ha)))
}

/// `(s_w, t_b, is_neg_delta)` of `delta`.
pub fn shift_pair(delta: i64) -> (i128, i128, i128) {
    (1i128 << (10 - delta).max(0), 1i128 << (delta - 10).max(0), i128::from(delta < 0))
}

/// Limb class of a cast site.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Limbs {
    /// `|w| <= 2^24`, `delta in [-8, 16]`, `t_b <= 64`.
    One,
    /// `|w| <= 2^48 + 2^30`, `delta in [-8, 40]`, `t_b <= 2^30`.
    Two,
}

impl Limbs {
    pub fn delta_max(self) -> i64 {
        match self {
            Limbs::One => 16,
            Limbs::Two => 40,
        }
    }
    pub fn key_max(self) -> u64 {
        (self.delta_max() - DELTA_MIN) as u64
    }
    pub fn shift_tag(self) -> u64 {
        match self {
            Limbs::One => TAG_SHIFT_1L,
            Limbs::Two => TAG_SHIFT_2L,
        }
    }
    pub fn bracket_tag(self) -> u64 {
        match self {
            Limbs::One => TAG_BRACKET_1L,
            Limbs::Two => TAG_BRACKET_2L,
        }
    }
    pub fn bracket_log_rows(self) -> u32 {
        match self {
            Limbs::One => 11,
            Limbs::Two => 13,
        }
    }
    /// The `t_b` values of an active tile.
    pub fn t_b_values(self) -> Vec<i128> {
        (0..=self.delta_max() - 10).map(|e| 1i128 << e).collect()
    }
    /// `ShiftPair` width: `(de, nz, s_w, t_b[, ineg])`.
    pub fn shift_width(self) -> usize {
        if self == Limbs::Two { 5 } else { 4 }
    }
}

/// `ShiftPair` rows: keys `0 ..= key_max` at `nz = 1`, then the inactive
/// sentinel `(63, 0, 0, 0[, 0])` to 64 rows.
pub fn shift_rows(limbs: Limbs) -> Vec<Vec<i128>> {
    let width = limbs.shift_width();
    let mut rows: Vec<Vec<i128>> = (0..=limbs.key_max())
        .map(|de| {
            let (s, t, n) = shift_pair(de as i64 + DELTA_MIN);
            let mut r = vec![de as i128, 1, s, t, n];
            r.truncate(width);
            r
        })
        .collect();
    let mut sentinel = vec![SHIFT_PAIR_SENTINEL as i128, 0, 0, 0, 0];
    sentinel.truncate(width);
    rows.resize(1 << SHIFT_PAIR_LOG_ROWS, sentinel);
    rows
}

/// `TYPE_FP8` rows `(c, m_0(c))`, `m_0 = v10 / 2` on the `2^-9` grid; the 3
/// codes without a value (`0x7F, 0x80, 0xFF`) hold `(0, 0)`.
pub fn type_fp8_rows() -> Vec<Vec<i128>> {
    (0..=255u8)
        .map(|c| match e4m3_v10(c) {
            Some(v) => vec![i128::from(c), i128::from(v / 2)],
            None => vec![0, 0],
        })
        .collect()
}

/// `m_0(c)` (`0` for a code without a value).
pub fn m0_of(code: u8) -> i128 {
    e4m3_v10(code).map_or(0, |v| i128::from(v / 2))
}

/// Bracket rows `(c, t_b, LO, HI)`: the inactive row, then every valid
/// code at every `t_b` of the class, padded with the inactive row.
pub fn bracket_rows(limbs: Limbs, adj: bool) -> Vec<Vec<i128>> {
    let mut rows = vec![vec![0, 0, 0, 0]];
    for t in limbs.t_b_values() {
        for code in 0..=255u8 {
            if let Some((lo, hi)) = bracket(code, t, adj) {
                rows.push(vec![i128::from(code), t, lo, hi]);
            }
        }
    }
    rows.resize(1 << limbs.bracket_log_rows(), vec![0, 0, 0, 0]);
    rows
}

/// Power rows `(fs, 1, 2^fs)` for `fs in [0, 6]` and the inactive `(0, 0, 0)`.
pub fn pow_rows() -> Vec<Vec<i128>> {
    let mut rows: Vec<Vec<i128>> = (0..=FLOOR_BINADES as i128).map(|f| vec![f, 1, 1 << f]).collect();
    rows.push(vec![0, 0, 0]);
    rows
}

pub fn shift_table(limbs: Limbs, mult: AtomSpec) -> TableSpec {
    TableSpec::tuple("ShiftPair", limbs.shift_tag(), limbs.shift_width(), shift_rows(limbs), mult)
}

pub fn type_fp8_table(mult: AtomSpec) -> TableSpec {
    TableSpec::tuple("TYPE_FP8", TAG_TYPE_FP8, 2, type_fp8_rows(), mult)
}

pub fn bracket_table(limbs: Limbs, mult: AtomSpec) -> TableSpec {
    TableSpec::tuple("bracket", limbs.bracket_tag(), 4, bracket_rows(limbs, true), mult)
}

pub fn pow_table(mult: AtomSpec) -> TableSpec {
    TableSpec::tuple("pow", TAG_POW, 3, pow_rows(), mult)
}

/// A committed column of 1 cast site.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum CastCol {
    Code,
    Oh,
    Lo,
    Hi,
    LLo,
    LTop,
    HLo,
    HTop,
    Sig,
    Vb,
    Tb,
    Sw,
    Eb,
    Nz,
    Fs,
    TileMul,
    Rmo,
    Af,
    Am,
    L0,
    L1,
    Ineg,
    De,
    LbEn,
    AbsVb,
    EFloor,
    RowNz,
    M0,
    InvVb,
}

/// The level of a column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    Elem,
    Tile,
    Row,
}

impl CastCol {
    pub const ELEM_1L: [CastCol; 6] = [CastCol::Code, CastCol::Oh, CastCol::Lo, CastCol::LTop, CastCol::HTop, CastCol::M0];
    pub const ELEM_2L: [CastCol; 9] =
        [CastCol::Code, CastCol::Oh, CastCol::Lo, CastCol::Hi, CastCol::LLo, CastCol::LTop, CastCol::HLo, CastCol::HTop, CastCol::M0];
    pub const TILE_1L: [CastCol; 16] = [
        CastCol::Sig,
        CastCol::Vb,
        CastCol::Tb,
        CastCol::Sw,
        CastCol::Eb,
        CastCol::Nz,
        CastCol::TileMul,
        CastCol::Rmo,
        CastCol::Af,
        CastCol::Am,
        CastCol::L0,
        CastCol::De,
        CastCol::LbEn,
        CastCol::AbsVb,
        CastCol::Fs,
        CastCol::InvVb,
    ];
    pub const TILE_2L_EXTRA: [CastCol; 2] = [CastCol::L1, CastCol::Ineg];
    pub const ROW: [CastCol; 2] = [CastCol::EFloor, CastCol::RowNz];

    pub fn level(self) -> Level {
        use CastCol::*;
        match self {
            Code | Oh | Lo | Hi | LLo | LTop | HLo | HTop | M0 => Level::Elem,
            EFloor | RowNz => Level::Row,
            _ => Level::Tile,
        }
    }

    pub fn log_size(self, s: &CastShape) -> u32 {
        match self.level() {
            Level::Elem => s.k() as u32,
            Level::Tile => s.kb() as u32,
            Level::Row => s.rbits,
        }
    }
}

/// The shape of 1 cast site.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CastShape {
    pub n_c: u32,
    pub bk: u32,
    pub rbits: u32,
    pub limbs: Limbs,
}

impl CastShape {
    /// `H2` (`dlogits`, `256 x 4096`, `1 x 128` tiles), 2-limb; `H3`
    /// (`dlogits^T`) is `4096 x 256` with 2 tiles per row.
    pub const H2: CastShape = CastShape { n_c: 7, bk: 5, rbits: 8, limbs: Limbs::Two };
    /// `H4` / `H6` (`256 x 256`, 2 tiles of 128 per row), 1-limb.
    pub const H4: CastShape = CastShape { n_c: 7, bk: 1, rbits: 8, limbs: Limbs::One };

    pub fn k(&self) -> usize {
        (self.n_c + self.bk + self.rbits) as usize
    }
    pub fn kb(&self) -> usize {
        (self.bk + self.rbits) as usize
    }

    pub fn check(&self) -> Result<(), String> {
        let ok = self.n_c >= 1 && self.bk >= 1 && self.rbits >= 1 && (3..=24).contains(&self.k());
        if ok { Ok(()) } else { Err(format!("{NAME_CAST_SHAPE}: shape {self:?}")) }
    }

    /// The committed columns, element then tile then row.
    pub fn cols(&self) -> Vec<CastCol> {
        let mut v: Vec<CastCol> = match self.limbs {
            Limbs::One => CastCol::ELEM_1L.to_vec(),
            Limbs::Two => CastCol::ELEM_2L.to_vec(),
        };
        v.extend(CastCol::TILE_1L);
        if self.limbs == Limbs::Two {
            v.extend(CastCol::TILE_2L_EXTRA);
        }
        v.extend(CastCol::ROW);
        v
    }

    /// Cells of the committed columns (no input, no table).
    pub fn cells(&self) -> u64 {
        self.cols().iter().map(|c| 1u64 << c.log_size(self)).sum()
    }
}

/// The tile grid exponent `g`: a constant, or an atom (a top slice of at
/// most `kb` bits) plus a constant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GridSrc {
    Const(i64),
    Atom(AtomSpec, i64),
}

/// An atom of the zero-check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AtomKey {
    W,
    G,
    Col(CastCol),
}

/// Where every cell of 1 cast site sits. The gates read `w` through
/// `w_read`: `w(x) = scale * cell rot(x) of the column w + add[x]`.
#[derive(Clone, Debug, PartialEq)]
pub struct B1K17Layout {
    pub shape: CastShape,
    pub oracle: u32,
    pub cols: Vec<(CastCol, u64)>,
    pub w: AtomSpec,
    pub w_read: AtomRead,
    pub grid: GridSrc,
    pub mask_oracle: u32,
    pub mask_base: u64,
}

impl B1K17Layout {
    /// Cell 0 of a committed column.
    pub fn col_offset(&self, c: CastCol) -> Option<u64> {
        self.cols.iter().find(|e| e.0 == c).map(|e| e.1)
    }

    pub fn col_spec(&self, c: CastCol) -> Option<AtomSpec> {
        Some(AtomSpec { oracle: self.oracle, offset: self.col_offset(c)?, log_size: c.log_size(&self.shape) })
    }

    fn need(&self, c: CastCol) -> Result<AtomSpec, String> {
        self.col_spec(c).ok_or_else(|| format!("{NAME_CAST_SHAPE}: no column {c:?}"))
    }

    pub fn check(&self) -> Result<(), String> {
        let s = &self.shape;
        s.check()?;
        let mut want = s.cols();
        let mut have: Vec<CastCol> = self.cols.iter().map(|e| e.0).collect();
        want.sort();
        have.sort();
        if want != have {
            return Err(format!("{NAME_CAST_SHAPE}: columns {have:?}, owed {want:?}"));
        }
        if self.w.log_size as usize != s.k() {
            return Err(format!("{NAME_CAST_SHAPE}: input not a column of 2^{}", s.k()));
        }
        self.w_read.check(s.k()).map_err(|e| format!("{NAME_CAST_SHAPE}: {e}"))?;
        if let GridSrc::Atom(a, _) = self.grid {
            if a.log_size as usize > s.kb() {
                return Err(format!("{NAME_CAST_SHAPE}: grid atom of {} bits above {}", a.log_size, s.kb()));
            }
        }
        Ok(())
    }

    /// LE words of every public choice.
    pub fn encode(&self) -> Vec<u8> {
        let mut o = Vec::new();
        let s = &self.shape;
        let limbs = if s.limbs == Limbs::Two { 2u64 } else { 1 };
        for w in [u64::from(s.n_c), u64::from(s.bk), u64::from(s.rbits), limbs, u64::from(self.oracle)] {
            o.extend_from_slice(&w.to_le_bytes());
        }
        for (c, at) in &self.cols {
            o.extend_from_slice(&(*c as u64).to_le_bytes());
            o.extend_from_slice(&at.to_le_bytes());
        }
        let spec = |o: &mut Vec<u8>, a: &AtomSpec| {
            o.extend_from_slice(&u64::from(a.oracle).to_le_bytes());
            o.extend_from_slice(&a.offset.to_le_bytes());
            o.extend_from_slice(&u64::from(a.log_size).to_le_bytes());
        };
        spec(&mut o, &self.w);
        self.w_read.encode_to(&mut o);
        match self.grid {
            GridSrc::Const(g) => {
                o.extend_from_slice(&1u64.to_le_bytes());
                o.extend_from_slice(&g.to_le_bytes());
            }
            GridSrc::Atom(a, g) => {
                o.extend_from_slice(&2u64.to_le_bytes());
                spec(&mut o, &a);
                o.extend_from_slice(&g.to_le_bytes());
            }
        }
        o.extend_from_slice(&u64::from(self.mask_oracle).to_le_bytes());
        o.extend_from_slice(&self.mask_base.to_le_bytes());
        o
    }

    /// The zero-check atoms: `w`, the columns in [`CastShape::cols`] order,
    /// then `g` if it is an atom.
    pub fn atoms(&self) -> Result<Vec<(AtomKey, AtomSpec)>, String> {
        let mut v = vec![(AtomKey::W, self.w)];
        for c in self.shape.cols() {
            v.push((AtomKey::Col(c), self.need(c)?));
        }
        if let GridSrc::Atom(a, _) = self.grid {
            v.push((AtomKey::G, a));
        }
        Ok(v)
    }

    /// The gates, their weights and names (module doc).
    pub fn gates(&self) -> Result<Vec<(&'static str, Weight, Gate)>, String> {
        let atoms = self.atoms()?;
        let ix = |k: AtomKey| atoms.iter().position(|a| a.0 == k).ok_or_else(|| format!("{NAME_CAST_SHAPE}: no atom {k:?}"));
        let c = |col: CastCol| ix(AtomKey::Col(col));
        let s = &self.shape;
        let (one, p24) = (E::one(), p2(24));
        let (w, code, oh, lo) = (ix(AtomKey::W)?, c(CastCol::Code)?, c(CastCol::Oh)?, c(CastCol::Lo)?);
        let lt = c(CastCol::LTop)?;
        let (sig, vb, avb, tb, sw, eb, nz) = (c(CastCol::Sig)?, c(CastCol::Vb)?, c(CastCol::AbsVb)?, c(CastCol::Tb)?, c(CastCol::Sw)?, c(CastCol::Eb)?, c(CastCol::Nz)?);
        let (fs, tmul, rmo, af, am, on, l0, de) =
            (c(CastCol::Fs)?, c(CastCol::TileMul)?, c(CastCol::Rmo)?, c(CastCol::Af)?, c(CastCol::Am)?, c(CastCol::LbEn)?, c(CastCol::L0)?, c(CastCol::De)?);
        let (ef, rnz) = (c(CastCol::EFloor)?, c(CastCol::RowNz)?);
        let off = |x: usize| Gate::new().term(one, &[(x, 1)]).term(-one, &[(nz, 1), (x, 1)]);
        let mut gs: Vec<(&'static str, Weight, Gate)> = vec![(G_BIT_OH, Weight::Eq, Gate::bit(oh))];
        for (n, x) in [(G_IZ_W, w), (G_IZ_CODE, code), (G_IZ_OH, oh)] {
            gs.push((n, Weight::Eq, off(x)));
        }
        match s.limbs {
            Limbs::One => {
                gs.push((G_L_BRACKET, Weight::Eq, Gate::new().term(one, &[(lt, 1)]).term(-one, &[(sw, 1), (w, 1)]).term(one, &[(lo, 1)])));
            }
            Limbs::Two => {
                let (llo, hlo, ineg) = (c(CastCol::LLo)?, c(CastCol::HLo)?, c(CastCol::Ineg)?);
                let (hi, ht) = (c(CastCol::Hi)?, c(CastCol::HTop)?);
                let l = Gate::new()
                    .term(one, &[(llo, 1)])
                    .term(p24, &[(lt, 1)])
                    .term(-p24, &[(ineg, 1), (lt, 1)])
                    .term(-one, &[(sw, 1), (w, 1)])
                    .term(one, &[(lo, 1)]);
                gs.push((G_L_BRACKET, Weight::Eq, l));
                let h = Gate::new().term(one, &[(hlo, 1)]).term(p24, &[(ht, 1)]).term(one, &[(sw, 1), (w, 1)]).term(-one, &[(hi, 1)]);
                gs.push((G_H_BRACKET, Weight::Eq, h));
                let kill = Gate::new().term(one, &[(ineg, 1), (lt, 1)]).term(-one, &[(ineg, 1), (w, 1)]).term(-p2(23), &[(ineg, 1)]);
                gs.push((G_WRAP_KILL, Weight::Eq, kill));
            }
        }
        let low_c = Weight::Low(s.n_c);
        gs.push((G_OH_COUNT, low_c, Gate::new().term(one, &[(oh, 1)]).term(-p2_inv(s.n_c), &[(nz, 1)])));
        gs.push((G_VB, low_c, Gate::new().term(one, &[(oh, 1), (w, 1)]).term(-p2_inv(s.n_c), &[(vb, 1)])));
        let mut bits = vec![(G_BIT_NZ, nz), (G_BIT_SIG, sig), (G_BIT_AF, af), (G_BIT_AM, am), (G_BIT_RMO, rmo)];
        if s.limbs == Limbs::Two {
            bits.push((G_BIT_INEG, c(CastCol::Ineg)?));
        }
        for (n, x) in bits {
            gs.push((n, Weight::Eq, Gate::bit(x)));
        }
        let on_g = Gate::new()
            .term(one, &[(on, 1)])
            .term(-one, &[(nz, 1)])
            .term(one, &[(nz, 1), (af, 1)])
            .term(one, &[(nz, 1), (am, 1)])
            .term(-one, &[(nz, 1), (af, 1), (am, 1)]);
        gs.push((G_LB_EN, Weight::Eq, on_g));
        gs.push((G_ABS_VB, Weight::Eq, Gate::new().term(one, &[(avb, 1)]).term(-one, &[(vb, 1)]).term(fe(2), &[(sig, 1), (vb, 1)])));
        let mut lower = Gate::new()
            .term(one, &[(on, 1), (sw, 1), (avb, 1)])
            .term(-fe(i128::from(TIGHT10)), &[(on, 1), (tb, 1)])
            .term(-one, &[(on, 1)])
            .term(-one, &[(on, 1), (l0, 1)]);
        if s.limbs == Limbs::Two {
            lower = lower.term(-p24, &[(on, 1), (c(CastCol::L1)?, 1)]);
        }
        gs.push((G_LOWER, Weight::Eq, lower));
        gs.push((G_AT_FLOOR, Weight::Eq, Gate::new().term(one, &[(af, 1), (fs, 1)])));
        gs.push((G_AT_MIN, Weight::Eq, Gate::new().term(one, &[(am, 1), (eb, 1)]).term(fe(126), &[(am, 1)])));
        gs.push((G_FLOOR_SLACK, Weight::Eq, Gate::new().term(one, &[(fs, 1)]).term(-one, &[(nz, 1), (eb, 1)]).term(one, &[(nz, 1), (ef, 1)])));
        let inv = c(CastCol::InvVb)?;
        for (n, x) in [(G_IZ_VB, vb), (G_IZ_EB, eb), (G_IZ_TMUL, tmul), (G_IZ_INV_VB, inv)] {
            gs.push((n, Weight::Eq, off(x)));
        }
        gs.push((G_INV_VB, Weight::Eq, Gate::new().term(one, &[(avb, 1), (inv, 1)]).term(-one, &[(nz, 1)])));
        let sent = fe(SHIFT_PAIR_SENTINEL as i128);
        gs.push((G_SENTINEL, Weight::Eq, Gate::new().term(one, &[(de, 1)]).term(-sent, &[]).term(-one, &[(nz, 1), (de, 1)]).term(sent, &[(nz, 1)])));
        let key = Gate::new().term(one, &[(nz, 1), (de, 1)]).term(-one, &[(nz, 1), (eb, 1)]);
        let key = match self.grid {
            GridSrc::Const(g) => key.term(fe(i128::from(g) - 8), &[(nz, 1)]),
            GridSrc::Atom(_, g) => key.term(one, &[(nz, 1), (ix(AtomKey::G)?, 1)]).term(fe(i128::from(g) - 8), &[(nz, 1)]),
        };
        gs.push((G_SHIFT_KEY, Weight::Eq, key));
        gs.push((G_RMO_ACTIVE, Weight::Eq, Gate::new().term(one, &[(rmo, 1)]).term(-one, &[(rmo, 1), (nz, 1)])));
        gs.push((G_RMO_MAX, Weight::Eq, Gate::new().term(one, &[(rmo, 1), (fs, 1)]).term(-fe(FLOOR_BINADES as i128), &[(rmo, 1)])));
        gs.push((G_BIT_ROWNZ, Weight::Eq, Gate::bit(rnz)));
        gs.push((G_ROW_INACTIVE, Weight::Eq, Gate::new().term(one, &[(nz, 1)]).term(-one, &[(rnz, 1), (nz, 1)])));
        gs.push((G_ROW_FLOOR0, Weight::Eq, Gate::new().term(one, &[(ef, 1)]).term(-one, &[(rnz, 1), (ef, 1)])));
        gs.push((G_ROW_SUM, Weight::Low(s.n_c + s.bk), Gate::new().term(one, &[(rmo, 1)]).term(-p2_inv(s.bk), &[(rnz, 1)])));
        Ok(gs)
    }

    /// The statement with `skip` gates left out (mutant tests only).
    pub fn statement_without(&self, skip: &[&str]) -> Result<(BzcStatement, Vec<&'static str>), String> {
        self.check()?;
        let atoms: Vec<AtomSpec> = self.atoms()?.into_iter().map(|a| a.1).collect();
        let gs: Vec<_> = self.gates()?.into_iter().filter(|g| !skip.contains(&g.0)).collect();
        let names = gs.iter().map(|g| g.0).collect();
        let weights = gs.iter().map(|g| g.1).collect();
        let gates = gs.into_iter().map(|g| g.2).collect();
        let zc = ZcStatement::with_atoms(self.mask_oracle, self.mask_base, self.shape.k(), atoms, gates, MaskPlan::Last)?;
        let reads = if self.w_read.is_identity() { Vec::new() } else { vec![(0, self.w_read.clone())] };
        Ok((BzcStatement::with_reads(zc, weights, reads)?, names))
    }

    pub fn statement(&self) -> Result<BzcStatement, String> {
        Ok(self.statement_without(&[])?.0)
    }

    /// The lookups: element ones on `k` variables, tile ones on `kb`.
    pub fn lookups(&self) -> Result<Vec<Lookup>, String> {
        self.check()?;
        let s = &self.shape;
        let (k, kb) = (s.k(), s.kb());
        let a = |c: CastCol| self.need(c).map(Affine::atom);
        let hi = match s.limbs {
            Limbs::One => a(CastCol::Lo)?.plus(E::one(), self.need(CastCol::LTop)?).plus(E::one(), self.need(CastCol::HTop)?),
            Limbs::Two => a(CastCol::Hi)?,
        };
        let mut out = vec![
            Lookup::tuple(LU_CAST_FINAL, k, s.limbs.bracket_tag(), vec![a(CastCol::Code)?, a(CastCol::Tb)?, a(CastCol::Lo)?, hi]),
            Lookup::tuple(LU_TYPE_FP8, k, TAG_TYPE_FP8, vec![a(CastCol::Code)?, a(CastCol::M0)?]),
        ];
        match s.limbs {
            Limbs::One => {
                out.push(Lookup::range(LU_RANGE_L, k, a(CastCol::LTop)?));
                out.push(Lookup::range(LU_RANGE_H, k, a(CastCol::HTop)?));
            }
            Limbs::Two => {
                out.push(Lookup::range(LU_RANGE_L, k, a(CastCol::LLo)?));
                out.push(Lookup::range(LU_NEG_DELTA, k, a(CastCol::LTop)?));
                out.push(Lookup::range(LU_RANGE_H, k, a(CastCol::HLo)?));
                out.push(Lookup::range(LU_RANGE_H, k, a(CastCol::HTop)?));
            }
        }
        let mut shift = vec![a(CastCol::De)?, a(CastCol::Nz)?, a(CastCol::Sw)?, a(CastCol::Tb)?];
        if s.limbs == Limbs::Two {
            shift.push(a(CastCol::Ineg)?);
        }
        out.push(Lookup::tuple(LU_SHIFT_PAIR, kb, s.limbs.shift_tag(), shift));
        out.push(Lookup::range(LU_TIGHT, kb, a(CastCol::L0)?));
        if s.limbs == Limbs::Two {
            out.push(Lookup::range(LU_TIGHT, kb, a(CastCol::L1)?));
        }
        let eb = self.need(CastCol::Eb)?;
        out.push(Lookup::range(LU_UE8M0, kb, Affine::atom(eb).add_const(fe(126))));
        out.push(Lookup::range(LU_UE8M0, kb, Affine::konst(fe(126)).plus(-E::one(), eb)));
        out.push(Lookup::tuple(LU_FLOOR, kb, TAG_POW, vec![a(CastCol::Fs)?, a(CastCol::Nz)?, a(CastCol::TileMul)?]));
        Ok(out)
    }
}

/// The cast's wire: its zero-check proof.
#[derive(Clone, Debug, PartialEq)]
pub struct B1K17Proof {
    pub zc: ZcProof,
}

impl B1K17Proof {
    pub fn encode(&self) -> Vec<u8> {
        let mut o = CAST_WIRE_MAGIC.to_le_bytes().to_vec();
        o.extend(leaf::encode_zc(&self.zc));
        o
    }

    pub fn read(r: &mut leaf::Rd<'_>) -> Option<Self> {
        if r.u64()? != CAST_WIRE_MAGIC {
            return None;
        }
        Some(B1K17Proof { zc: leaf::read_zc(r)? })
    }

    pub fn decode(b: &[u8]) -> Result<Self, Refused> {
        let mut r = leaf::Rd::new(b);
        match Self::read(&mut r) {
            Some(p) if r.done() => Ok(p),
            _ => Err(Refused { site: V4Site::Shape, why: NAME_CAST_WIRE.to_string() }),
        }
    }
}

fn shape_refused(why: String) -> Refused {
    Refused { site: V4Site::Shape, why }
}

/// The verifier arm of 1 cast site: the layout under [`CAST_STMT`], the
/// masked zero-check, then the lookups for the composed LogUp.
pub fn verify_b1_k17<F: FsChain>(ch: &mut F, lay: &B1K17Layout, pf: &B1K17Proof) -> Result<ArgOut, Refused> {
    let st = lay.statement().map_err(shape_refused)?;
    let lookups = lay.lookups().map_err(shape_refused)?;
    ch.absorb(CAST_STMT, &lay.encode());
    let zc = verify_bzc(ch, &st, &pf.zc)?;
    Ok(ArgOut { zc, lookups })
}

/// The honest integer plan of 1 cast site and the derivation a prover
/// (honest or not) uses to fill the dependent cells (test-support builds).
#[cfg(any(test, feature = "test-support"))]
pub mod reference {
    use super::*;

    #[derive(Clone, Debug, Default, PartialEq)]
    pub struct Tile {
        pub nz: i128,
        pub sig: i128,
        pub e_b: i128,
        pub de: i128,
        pub s_w: i128,
        pub t_b: i128,
        pub ineg: i128,
        pub af: i128,
        pub am: i128,
        pub rmo: i128,
        pub v_b: i128,
        pub abs_vb: i128,
        pub fs: i128,
        pub tile_mul: i128,
        pub lb_en: i128,
        pub l0: i128,
    }

    #[derive(Clone, Debug, Default, PartialEq)]
    pub struct Elem {
        pub w: i128,
        pub c: u8,
        pub oh: i128,
        pub lo: i128,
        pub hi: i128,
        pub l: i128,
        pub h: i128,
        pub m0: i128,
    }

    #[derive(Clone, Debug, Default, PartialEq)]
    pub struct Row {
        pub e_floor: i128,
        pub row_nz: i128,
    }

    #[derive(Clone, Debug, PartialEq)]
    pub struct CastPlan {
        pub shape: CastShape,
        /// Grid exponent per tile.
        pub g: Vec<i64>,
        pub elems: Vec<Elem>,
        pub tiles: Vec<Tile>,
        pub rows: Vec<Row>,
    }

    /// The code whose bracket at `t_b` holds `x` (`0` for `x = 0` at `t_b = 0`).
    pub fn code_of(x: i128, t_b: i128) -> Option<u8> {
        if t_b == 0 {
            return (x == 0).then_some(0);
        }
        (0..=255u8).find(|&c| bracket(c, t_b, true).is_some_and(|(lo, hi)| lo <= x && x <= hi))
    }

    /// The smallest `delta >= -60` with `s_w v <= 448 2^10 t_b` (`v >= 1`).
    pub fn tight_delta(v: i128) -> i64 {
        (-60..).find(|&d| {
            let (s, t, _) = shift_pair(d);
            v * s <= i128::from(E4M3_TOP10) * t
        })
        .unwrap_or(0)
    }

    impl CastPlan {
        pub fn tile_of(&self, x: usize) -> usize {
            x >> self.shape.n_c
        }
        pub fn row_of_tile(&self, t: usize) -> usize {
            t >> self.shape.bk
        }
        pub fn elems_of(&self, t: usize) -> std::ops::Range<usize> {
            let n = 1usize << self.shape.n_c;
            t * n..(t + 1) * n
        }
        pub fn tiles_of(&self, r: usize) -> std::ops::Range<usize> {
            let n = 1usize << self.shape.bk;
            r * n..(r + 1) * n
        }

        /// An inactive tile: the sentinel key, every value 0.
        pub fn set_inactive(&mut self, t: usize) {
            self.tiles[t] = Tile { de: SHIFT_PAIR_SENTINEL as i128, ..Tile::default() };
            for x in self.elems_of(t) {
                self.elems[x].c = 0;
                self.elems[x].oh = 0;
            }
        }

        /// Tile `t` at exponent `e_b` (an active tile): its key, shift pair
        /// and codes.
        pub fn set_exponent(&mut self, t: usize, e_b: i64) {
            let delta = e_b - self.g[t];
            let (s, tb, n) = shift_pair(delta);
            let tl = &mut self.tiles[t];
            tl.e_b = i128::from(e_b);
            tl.de = i128::from(delta - DELTA_MIN);
            tl.s_w = s;
            tl.t_b = tb;
            tl.ineg = if self.shape.limbs == Limbs::Two { n } else { 0 };
            for x in self.elems_of(t) {
                let el = &mut self.elems[x];
                el.c = code_of(s * el.w, tb).unwrap_or(0);
            }
        }

        /// Fill every dependent value from the primary ones.
        pub fn derive(&mut self, adj: bool) {
            for t in 0..self.tiles.len() {
                let (s_w, t_b) = (self.tiles[t].s_w, self.tiles[t].t_b);
                let mut v_b = 0;
                for x in self.elems_of(t) {
                    let el = &mut self.elems[x];
                    let (lo, hi) = if t_b == 0 && el.c == 0 { (0, 0) } else { bracket(el.c, t_b, adj).unwrap_or((0, 0)) };
                    el.lo = lo;
                    el.hi = hi;
                    el.l = s_w * el.w - lo;
                    el.h = hi - s_w * el.w;
                    el.m0 = m0_of(el.c);
                    v_b += el.oh * el.w;
                }
                let e_floor = self.rows[self.row_of_tile(t)].e_floor;
                let tl = &mut self.tiles[t];
                tl.v_b = v_b;
                tl.abs_vb = (1 - 2 * tl.sig) * v_b;
                tl.lb_en = tl.nz * (1 - tl.af) * (1 - tl.am);
                tl.fs = tl.nz * (tl.e_b - e_floor);
                tl.tile_mul = if tl.nz == 1 && (0..=6).contains(&tl.fs) { 1 << tl.fs } else { 0 };
                tl.l0 = tl.lb_en * (s_w * tl.abs_vb - i128::from(TIGHT10) * tl.t_b - 1);
            }
        }
    }

    /// The honest plan of `w` (tile-major) on the grid `g` (per tile), by the
    /// A17 rule (`e_raw` clamped to `[-126, 126]`, then the row floor); `Err`
    /// if a tile needs `e_raw > 126` or leaves its key range.
    pub fn plan(shape: CastShape, w: &[i128], g: &[i64]) -> Result<CastPlan, String> {
        shape.check()?;
        let (n, nt, nr) = (1usize << shape.k(), 1usize << shape.kb(), 1usize << shape.rbits);
        if w.len() != n || g.len() != nt {
            return Err(format!("{NAME_CAST_SHAPE}: plan sizes"));
        }
        let elems = w.iter().map(|&w| Elem { w, ..Elem::default() }).collect();
        let mut p = CastPlan { shape, g: g.to_vec(), elems, tiles: vec![Tile::default(); nt], rows: vec![Row::default(); nr] };
        let amax: Vec<i128> = (0..nt).map(|t| p.elems_of(t).map(|x| w[x].abs()).max().unwrap_or(0)).collect();
        let e_raw: Vec<i64> = (0..nt).map(|t| if amax[t] > 0 { g[t] + tight_delta(amax[t]) } else { 0 }).collect();
        if let Some(t) = (0..nt).find(|&t| e_raw[t] > 126) {
            return Err(format!("tile {t}: e_raw {} above the A17 clamp", e_raw[t]));
        }
        let e_cl: Vec<i64> = e_raw.iter().map(|&e| e.clamp(-126, 126)).collect();
        for r in 0..nr {
            let act: Vec<usize> = p.tiles_of(r).filter(|&t| amax[t] > 0).collect();
            for t in p.tiles_of(r) {
                p.set_inactive(t);
            }
            let Some(e_max) = act.iter().map(|&t| e_cl[t]).max() else {
                continue;
            };
            let e_floor = e_max - FLOOR_BINADES;
            p.rows[r] = Row { e_floor: i128::from(e_floor), row_nz: 1 };
            let mut max_seen = false;
            for &t in &act {
                let e_b = e_cl[t].max(e_floor).clamp(-126, 126);
                let delta = e_b - g[t];
                if !(DELTA_MIN..=shape.limbs.delta_max()).contains(&delta) {
                    return Err(format!("tile {t}: delta {delta} off its keys"));
                }
                p.tiles[t].nz = 1;
                p.set_exponent(t, e_b);
                let tl = &mut p.tiles[t];
                tl.af = i128::from(e_b > e_raw[t] && e_b == e_floor);
                tl.am = i128::from(e_b > e_raw[t] && e_b == -126 && e_b != e_floor);
                if !max_seen && e_b == e_max && e_b == e_cl[t] {
                    tl.rmo = 1;
                    max_seen = true;
                }
                let arg = p.elems_of(t).find(|&x| w[x].abs() == amax[t]).unwrap_or(0);
                p.elems[arg].oh = 1;
                p.tiles[t].sig = i128::from(w[arg] < 0);
            }
        }
        p.derive(true);
        Ok(p)
    }
}

/// Honest cells and proof of 1 cast site (test-support builds).
#[cfg(any(test, feature = "test-support"))]
pub mod prover {
    use super::bzc::prover::prove_bzc;
    use super::reference::CastPlan;
    use super::*;
    use crate::fasr_next::field::{ChallengeField, B, P};
    use crate::fasr_next::nonneg_div::leaf::check::SparseCells;
    use crate::tv::deg5_zc::prover::{oracle_cell_map, ZcMasks};
    use ark_ff::{Field, Zero};

    /// Every cell of 1 cast site by atom: `w`, the columns, `g` if an atom.
    #[derive(Clone, Debug)]
    pub struct CastWitness {
        pub cols: Vec<(AtomKey, AtomSpec, Vec<B>)>,
    }

    impl CastWitness {
        pub fn col_mut(&mut self, k: AtomKey) -> &mut Vec<B> {
            &mut self.cols.iter_mut().find(|c| c.0 == k).expect("atom").2
        }
        pub fn zc_cols(&self) -> Vec<Vec<B>> {
            self.cols.iter().map(|c| c.2.clone()).collect()
        }
    }

    fn split(v: i128) -> (B, B) {
        let c = v.rem_euclid(P as i128) as u64;
        (B::from(c & 0xFF_FFFF), B::from(c >> 24))
    }

    fn b(v: i128) -> B {
        fe(v).coords()[0]
    }

    /// The cells of `plan` (the 2-limb `l_top` is `w + 2^23` where `ineg`);
    /// the `w` column holds `(w - add) / scale` at the cells `w_read` names.
    pub fn witness(lay: &B1K17Layout, plan: &CastPlan) -> Result<CastWitness, String> {
        let s = lay.shape;
        let mut cols = Vec::new();
        for (key, spec) in lay.atoms()? {
            let v: Vec<B> = match key {
                AtomKey::W => {
                    let r = &lay.w_read;
                    let mut v = vec![B::zero(); plan.elems.len()];
                    for (x, e) in plan.elems.iter().enumerate() {
                        let d = e.w - r.add_at(x as u64);
                        if r.scale == 0 || d % r.scale != 0 {
                            return Err(format!("{NAME_CAST_SHAPE}: w - add at {x} not a multiple of the scale {}", r.scale));
                        }
                        v[r.cell(s.k(), x)] = b(d / r.scale);
                    }
                    v
                }
                AtomKey::G => {
                    let GridSrc::Atom(a, off) = lay.grid else { unreachable!() };
                    let per = s.kb() - a.log_size as usize;
                    (0..1usize << a.log_size).map(|i| b(i128::from(plan.g[i << per] - off))).collect()
                }
                AtomKey::Col(c) => {
                    let el = |f: &dyn Fn(&reference::Elem, &reference::Tile) -> B| -> Vec<B> {
                        plan.elems.iter().enumerate().map(|(x, e)| f(e, &plan.tiles[plan.tile_of(x)])).collect()
                    };
                    let tl = |f: &dyn Fn(&reference::Tile) -> B| -> Vec<B> { plan.tiles.iter().map(f).collect() };
                    let two = s.limbs == Limbs::Two;
                    match c {
                        CastCol::Code => el(&|e, _| B::from(u64::from(e.c))),
                        CastCol::Oh => el(&|e, _| b(e.oh)),
                        CastCol::Lo => el(&|e, _| b(e.lo)),
                        CastCol::Hi => el(&|e, _| b(e.hi)),
                        CastCol::LTop if !two => el(&|e, _| b(e.l)),
                        CastCol::HTop if !two => el(&|e, _| b(e.h)),
                        CastCol::LLo => el(&|e, t| if t.ineg == 1 { b(e.l) } else { split(e.l).0 }),
                        CastCol::LTop => el(&|e, t| if t.ineg == 1 { b(e.w + (1 << 23)) } else { split(e.l).1 }),
                        CastCol::HLo => el(&|e, _| split(e.h).0),
                        CastCol::HTop => el(&|e, _| split(e.h).1),
                        CastCol::Sig => tl(&|t| b(t.sig)),
                        CastCol::Vb => tl(&|t| b(t.v_b)),
                        CastCol::AbsVb => tl(&|t| b(t.abs_vb)),
                        CastCol::Tb => tl(&|t| b(t.t_b)),
                        CastCol::Sw => tl(&|t| b(t.s_w)),
                        CastCol::Eb => tl(&|t| b(t.e_b)),
                        CastCol::Nz => tl(&|t| b(t.nz)),
                        CastCol::Fs => tl(&|t| b(t.fs)),
                        CastCol::TileMul => tl(&|t| b(t.tile_mul)),
                        CastCol::Rmo => tl(&|t| b(t.rmo)),
                        CastCol::Af => tl(&|t| b(t.af)),
                        CastCol::Am => tl(&|t| b(t.am)),
                        CastCol::LbEn => tl(&|t| b(t.lb_en)),
                        CastCol::L0 if !two => tl(&|t| b(t.l0)),
                        CastCol::L0 => tl(&|t| split(t.l0).0),
                        CastCol::L1 => tl(&|t| split(t.l0).1),
                        CastCol::Ineg => tl(&|t| b(t.ineg)),
                        CastCol::De => tl(&|t| b(t.de)),
                        CastCol::M0 => el(&|e, _| b(e.m0)),
                        CastCol::InvVb => tl(&|t| if t.nz == 1 { b(t.abs_vb).inverse().unwrap_or_else(B::zero) } else { B::zero() }),
                        CastCol::EFloor => plan.rows.iter().map(|r| b(r.e_floor)).collect(),
                        CastCol::RowNz => plan.rows.iter().map(|r| b(r.row_nz)).collect(),
                    }
                }
            };
            if v.len() != 1usize << spec.log_size {
                return Err(format!("{NAME_CAST_SHAPE}: {key:?} of {} cells", v.len()));
            }
            cols.push((key, spec, v));
        }
        Ok(CastWitness { cols })
    }

    pub fn masks(st: &BzcStatement, seed: u64) -> Result<ZcMasks, String> {
        let plan = st.zc.resolve().map_err(|r| r.why)?;
        let mut r = crate::tv::SplitMix(seed);
        ZcMasks::from_fn(&plan, st.zc.nf, || B::from(r.next_u64() % P))
    }

    /// The witness and mask cells into `cells`.
    pub fn commit(st: &BzcStatement, w: &CastWitness, masks: &ZcMasks, cells: &mut SparseCells) -> Result<(), String> {
        for (_, spec, v) in &w.cols {
            cells.put_spec(spec, v);
        }
        cells.merge(&oracle_cell_map(&st.zc, &w.zc_cols(), masks)?);
        Ok(())
    }

    /// The prover in the verifier's event order (the layout absorb first).
    pub fn prove<F: FsChain>(ch: &mut F, lay: &B1K17Layout, st: &BzcStatement, w: &CastWitness, masks: &ZcMasks) -> Result<B1K17Proof, String> {
        ch.absorb(CAST_STMT, &lay.encode());
        Ok(B1K17Proof { zc: prove_bzc(ch, st, &w.zc_cols(), masks)? })
    }
}

#[cfg(test)]
mod tests {
    use super::bzc::prover::{prove_bzc, violations};
    use super::prover::*;
    use super::reference::{code_of, plan, tight_delta, CastPlan};
    use super::*;
    use crate::fasr_next::field::{canon, ChallengeField, B, P};
    use crate::fasr_next::fs::Blake3Chain;
    use crate::fasr_next::nonneg_div::leaf::check::{balance, put_multiplicities, SparseCells};
    use crate::fasr_next::nonneg_div::leaf::LuChal;
    use crate::tv::bwd_e4m3_ref::{e4m3_fiber, e4m3_quantize};
    use crate::tv::deg5_zc::prover::{check_closings, NAME_ZC_CLOSE};
    use ark_ff::Zero;
    use std::sync::Arc;

    const DATA: u32 = 11;
    const ROOT: Tag = Tag::new(b"b3/test_root");

    fn chain(cells: &SparseCells) -> Blake3Chain {
        let mut ch = Blake3Chain::new(b"b3-cast-test", 7, E::FIELD_ID, &[0u8; 32]);
        ch.absorb(ROOT, &cells.root());
        ch
    }

    /// Columns packed by level from 0, `w` at `2^14`, the grid at `2^15`,
    /// the mask from `2^16`.
    fn layout(shape: CastShape, grid_atom: Option<i64>) -> B1K17Layout {
        let mut cols = Vec::new();
        let mut at = 0u64;
        for c in shape.cols() {
            let n = 1u64 << c.log_size(&shape);
            at = at.div_ceil(n) * n;
            cols.push((c, at));
            at += n;
        }
        assert!(at <= 1 << 14);
        let w = AtomSpec { oracle: DATA, offset: 1 << 14, log_size: shape.k() as u32 };
        let grid = match grid_atom {
            Some(off) => GridSrc::Atom(AtomSpec { oracle: DATA, offset: 1 << 15, log_size: shape.rbits }, off),
            None => GridSrc::Const(-20),
        };
        B1K17Layout { shape, oracle: DATA, cols, w, w_read: AtomRead::default(), grid, mask_oracle: DATA, mask_base: 1 << 16 }
    }

    /// Range at `2^24`, the shift, bracket, power and `TYPE_FP8` tables from
    /// `2^20`.
    fn tables(limbs: Limbs, adj: bool, shift: Option<Vec<Vec<i128>>>) -> Vec<TableSpec> {
        let m = |at: u64, log: u32| AtomSpec { oracle: DATA, offset: at, log_size: log };
        let mut br = bracket_table(limbs, m(1 << 20, limbs.bracket_log_rows()));
        if !adj {
            br = TableSpec::tuple("bracket", limbs.bracket_tag(), 4, bracket_rows(limbs, false), br.mult);
        }
        let mut sh = shift_table(limbs, m((1 << 20) + (1 << 14), SHIFT_PAIR_LOG_ROWS));
        if let Some(rows) = shift {
            sh = TableSpec::tuple("ShiftPair", limbs.shift_tag(), rows[0].len(), rows, sh.mult);
        }
        let fp8 = type_fp8_table(m((1 << 20) + (1 << 16), TYPE_FP8_LOG_ROWS));
        vec![TableSpec::range24(m(1 << 24, 24)), sh, br, pow_table(m((1 << 20) + (1 << 15), POW_LOG_ROWS)), fp8]
    }

    /// The `ShiftPair` key and table without `nz` (the v2.6 spec text).
    fn no_nz_key(p: &CastPlan) -> (Vec<Lookup>, Vec<TableSpec>) {
        let mut lus = lay_of(p).lookups().unwrap();
        for l in lus.iter_mut().filter(|l| l.name == LU_SHIFT_PAIR) {
            l.parts.remove(1);
        }
        let rows = shift_rows(p.shape.limbs).into_iter().map(|mut r| {
            r.remove(1);
            r
        });
        (lus, tables(p.shape.limbs, true, Some(rows.collect())))
    }

    /// 1-limb: 4 rows of 4 tiles of 4, grid per row (`-10, -24, 0, -10`).
    /// Row 0: a max tile, a tile at `fs = 3` with a tie value, a clamped
    /// tile, an inactive tile; row 1: the `L13` `2^24` tile; row 2: inactive;
    /// row 3: 1 large tile.
    fn plan_1l() -> CastPlan {
        let shape = CastShape { n_c: 2, bk: 2, rbits: 2, limbs: Limbs::One };
        let mut w = vec![0i128; 64];
        w[0..4].copy_from_slice(&[300, -120, 17, 0]);
        w[4..8].copy_from_slice(&[40, 3, -2, 1]);
        w[8..12].copy_from_slice(&[1, 0, 0, 1]);
        w[16..20].copy_from_slice(&[1 << 24, 0, 5, 0]);
        w[48..52].copy_from_slice(&[300_000, 0, -7, 0]);
        let grow = [-10i64, -24, 0, -10];
        let g: Vec<i64> = (0..16).map(|t| grow[t >> 2]).collect();
        plan(shape, &w, &g).unwrap()
    }

    /// 2-limb: 2 rows of 4 tiles of 4, grid `-20`. Row 0: `t_b = 2^12`,
    /// `fs = 2`, clamped, inactive; row 1: 1 tile at `delta = -8` (`ineg`).
    fn plan_2l() -> CastPlan {
        let shape = CastShape { n_c: 2, bk: 2, rbits: 1, limbs: Limbs::Two };
        let mut w = vec![0i128; 32];
        w[0..4].copy_from_slice(&[(1 << 30) + 12_345, -5, 0, 77]);
        w[4..8].copy_from_slice(&[1 << 26, 9, -9, 0]);
        w[8..12].copy_from_slice(&[5, 0, 0, 0]);
        w[16..20].copy_from_slice(&[1, -1, 0, 1]);
        plan(shape, &w, &[-20; 8]).unwrap()
    }

    fn lay_of(p: &CastPlan) -> B1K17Layout {
        match p.shape.limbs {
            Limbs::One => layout(p.shape, Some(0)),
            Limbs::Two => layout(p.shape, None),
        }
    }

    /// The composed check of a plan: cells, prove, verify, every closing and
    /// the LogUp balance; `skip` drops gates, `drop` lookups (mutants).
    fn verdict_cells(lay: &B1K17Layout, w: &CastWitness, skip: &[&str], drop: &[&str], tabs: &[TableSpec]) -> Result<(usize, usize), String> {
        let lus: Vec<Lookup> = lay.lookups()?.into_iter().filter(|l| !drop.contains(&l.name)).collect();
        verdict_lus(lay, w, skip, &lus, tabs)
    }

    /// [`verdict_cells`] on explicit lookups (mutant keys).
    fn verdict_lus(lay: &B1K17Layout, w: &CastWitness, skip: &[&str], lus: &[Lookup], tabs: &[TableSpec]) -> Result<(usize, usize), String> {
        let (st, _) = lay.statement_without(skip)?;
        let masks = masks(&st, 0x6D61_736B)?;
        let mut cells = SparseCells::default();
        commit(&st, w, &masks, &mut cells)?;
        let _ = put_multiplicities(&mut cells, lus, tabs);
        let pf = prove(&mut chain(&cells), lay, &st, w, &masks)?;
        let mut vch = chain(&cells);
        let zc = if skip.is_empty() {
            verify_b1_k17(&mut vch, lay, &pf).map_err(|r| format!("verifier: {}", r.why))?.zc
        } else {
            vch.absorb(CAST_STMT, &lay.encode());
            verify_bzc(&mut vch, &st, &pf.zc).map_err(|r| format!("verifier: {}", r.why))?
        };
        let lc = LuChal::squeeze(&mut vch);
        let n = check_closings(&cells, &zc)?;
        Ok((n, balance(&cells, lus, tabs, &lc)?))
    }

    fn verdict(p: &CastPlan, skip: &[&str], drop: &[&str], tabs: &[TableSpec]) -> Result<(usize, usize), String> {
        let lay = lay_of(p);
        verdict_cells(&lay, &witness(&lay, p)?, skip, drop, tabs)
    }

    fn broken(p: &CastPlan) -> Vec<&'static str> {
        let lay = lay_of(p);
        let (st, names) = lay.statement_without(&[]).unwrap();
        violations(&st, &names, &witness(&lay, p).unwrap().zc_cols())
    }

    fn off_table(name: &str) -> String {
        format!("{name}: key off its table at row ")
    }

    /// (author: Deepak Buddha) The grid, fibers and tables equal the
    /// separate E4M3 reference on every code and on 40,000 values, and the
    /// table sizes are the census ones.
    #[test]
    fn b1_k17_tables_equal_the_separate_e4m3_reference() {
        let mut n = 0;
        for c in 0..=255u8 {
            let want = e4m3_fiber(c);
            assert_eq!(fiber10(c), want, "code {c:#04x}");
            n += usize::from(want.is_some());
        }
        assert_eq!(n, 253);
        let mut r = crate::tv::SplitMix(0xB1);
        for _ in 0..40_000 {
            let delta = DELTA_MIN + r.below(49) as i64;
            let (s_w, t_b, _) = shift_pair(delta);
            let w = r.signed(1 << 20) as i128;
            if (s_w * w).abs() > i128::from(E4M3_TOP10) * t_b {
                continue;
            }
            assert_eq!(code_of(s_w * w, t_b), e4m3_quantize(w, 9 - delta as i32), "w {w} delta {delta}");
        }
        assert_eq!(bracket_rows(Limbs::One, true).len(), 2048);
        assert_eq!(bracket_rows(Limbs::Two, true).len(), 8192);
        assert_eq!(1 + 7 * 253, 1772);
        let sr = shift_rows(Limbs::Two);
        assert_eq!((sr.len(), sr[0].clone(), sr[48].clone(), sr[63].clone()), (64, vec![0, 1, 1 << 18, 1, 1], vec![48, 1, 1, 1 << 30, 0], vec![63, 0, 0, 0, 0]));
        assert_eq!((shift_rows(Limbs::One)[24].clone(), shift_rows(Limbs::One)[25].clone()), (vec![24, 1, 1, 64], vec![63, 0, 0, 0]));
        let fp = type_fp8_rows();
        assert_eq!((fp.len(), fp[0x01].clone(), fp[0x38].clone(), fp[0x7E].clone(), fp[0xFE].clone()), (256, vec![1, 1], vec![0x38, 512], vec![0x7E, 229_376], vec![0xFE, -229_376]));
        assert!([0x00, 0x7F, 0x80, 0xFF].iter().all(|&c| fp[c] == vec![0, 0]));
        assert_eq!(fp.iter().filter(|r| r[1] != 0).count(), 252);
        assert_eq!(pow_rows(), vec![vec![0, 1, 1], vec![1, 1, 2], vec![2, 1, 4], vec![3, 1, 8], vec![4, 1, 16], vec![5, 1, 32], vec![6, 1, 64], vec![0, 0, 0]]);
        assert_eq!((tight_delta(1 << 24), tight_delta(300), tight_delta(1)), (16, 0, -8));
    }

    /// (author: Deepak Buddha) Both limb classes: an honest plan meets every
    /// gate, proves, verifies, closes and balances; `col_offset` and the
    /// census cells.
    #[test]
    fn b1_k17_honest_round_trip_both_limb_classes() {
        for p in [plan_1l(), plan_2l()] {
            assert!(broken(&p).is_empty(), "{:?}: {:?}", p.shape.limbs, broken(&p));
            let tabs = tables(p.shape.limbs, true, None);
            let (n, rows) = verdict(&p, &[], &[], &tabs).unwrap();
            let lay = lay_of(&p);
            assert_eq!(n, 1 + lay.atoms().unwrap().len());
            let nlu = lay.lookups().unwrap().iter().map(|l| 1usize << l.k).sum::<usize>();
            assert_eq!(rows, nlu);
        }
        let p = plan_2l();
        assert_eq!((p.tiles[0].t_b, p.tiles[1].fs, p.tiles[2].af, p.tiles[3].nz, p.tiles[4].ineg), (1 << 12, 2, 1, 0, 1));
        assert!(p.tiles[0].l0 >= 1 << 24, "the 2-limb tight limb");
        assert_eq!(CastShape::H2.cells(), 9 * (1 << 20) + 18 * (1 << 13) + 2 * (1 << 8));
        assert_eq!(CastShape::H4.cells(), 6 * (1 << 16) + 16 * (1 << 9) + 2 * (1 << 8));
        let lay = lay_of(&plan_1l());
        assert_eq!(lay.col_offset(CastCol::Code), Some(0));
        assert_eq!(lay.col_offset(CastCol::L1), None);
    }

    /// (author: Deepak Buddha) `F-cast-bwd` (5): `L13` `w = 2^24` at `g =
    /// -24` takes `delta = 16`, code `0x78`, `l_top = 524,288`, `h_top =
    /// 1,048,576`, `l0 = 2,097,151`; its `u24` truncation (`w = 0`, same code)
    /// zeroes the tile max, so `abs_vb inv_vb = nz` refuses it; the mutant
    /// without that gate is refused at the `l` limb.
    #[test]
    fn f_cast_bwd_l13_25_bit_input_is_kept_and_truncation_refused() {
        let mut p = plan_1l();
        let (t, x) = (4, 16);
        assert_eq!((p.tiles[t].de, p.tiles[t].s_w, p.tiles[t].t_b, p.elems[x].c), (24, 1, 64, 0x78));
        assert_eq!((p.elems[x].l, p.elems[x].h, p.tiles[t].l0), (524_288, 1_048_576, 2_097_151));
        assert_eq!((p.elems[x].oh, p.tiles[t].abs_vb), (1, 1 << 24));
        p.elems[x].w = 0;
        p.derive(true);
        assert_eq!(broken(&p), vec![G_INV_VB]);
        let tabs = tables(Limbs::One, true, None);
        assert_eq!(verdict(&p, &[], &[], &tabs).unwrap_err(), format!("{NAME_ZC_CLOSE}: sigma"));
        let err = verdict(&p, &[G_INV_VB], &[], &tabs).unwrap_err();
        assert!(err.starts_with(&off_table(LU_RANGE_L)), "{err}");
    }

    /// (author: Deepak Buddha) `F-cast-bwd` (1) and (2): the odd code on an
    /// RNE tie (`17` at `delta = 0`: `0x59` for `0x58`) and a code 1 ulp up
    /// are refused at the `l` limb; the mutant table without the tie
    /// adjustments accepts the odd code.
    #[test]
    fn f_cast_bwd_tie_flip_and_ulp_shift_are_refused() {
        let base = plan_1l();
        assert_eq!(base.elems[2].c, 0x58);
        let mut p = base.clone();
        p.elems[2].c = 0x59;
        p.derive(true);
        assert!(broken(&p).is_empty());
        let err = verdict(&p, &[], &[], &tables(Limbs::One, true, None)).unwrap_err();
        assert_eq!(err, format!("{}2", off_table(LU_RANGE_L)));
        let mut m = base.clone();
        m.elems[2].c = 0x59;
        m.derive(false);
        assert!(verdict(&m, &[], &[], &tables(Limbs::One, false, None)).is_ok(), "mutant without the tie adjustments");
        let mut u = base;
        u.elems[0].c += 1;
        u.derive(true);
        let err = verdict(&u, &[], &[], &tables(Limbs::One, true, None)).unwrap_err();
        assert_eq!(err, format!("{}0", off_table(LU_RANGE_L)));
    }

    /// (author: Deepak Buddha) `F-cast-bwd` (3): `delta = -86` keys `s_w =
    /// 2^96 = -1 mod p`, so the codes encode `-w` (a sign flip) and every gate
    /// holds; `ShiftPairLookup` refuses it, a table widened by that row accepts.
    #[test]
    fn f_cast_bwd_out_of_range_delta_wrap_is_refused() {
        let mut p = plan_1l();
        let t = 12;
        let e_b = p.g[t] - 86;
        let tl = &mut p.tiles[t];
        tl.e_b = i128::from(e_b);
        tl.de = -78;
        tl.s_w = -1;
        tl.t_b = 1;
        tl.sig = 1;
        p.rows[3].e_floor = i128::from(e_b) - 6;
        for x in p.elems_of(t) {
            p.elems[x].c = code_of(-p.elems[x].w, 1).unwrap();
        }
        p.derive(true);
        assert_eq!(fe(-1), p2(96));
        assert!(broken(&p).is_empty(), "{:?}", broken(&p));
        let err = verdict(&p, &[], &[], &tables(Limbs::One, true, None)).unwrap_err();
        assert_eq!(err, format!("{}{t}", off_table(LU_SHIFT_PAIR)));
        let mut rows = shift_rows(Limbs::One);
        rows[40] = vec![-78, 1, -1, 1];
        assert!(verdict(&p, &[], &[], &tables(Limbs::One, true, Some(rows))).is_ok(), "mutant widened ShiftPair");
    }

    /// (author: Deepak Buddha) `F-cast-bwd` (4): `w_attack = (p - 1) / 2^18`
    /// at `delta = -8` reads as code 0 (`2^18 w = -1`) and meets every gate;
    /// `NegDeltaRange` refuses its `l_top = w + 2^23`; the mutant without the
    /// wrap-kill gate (and `l_top = 0`) accepts it.
    #[test]
    fn f_cast_bwd_two_limb_s_w_wrap_attack_is_refused() {
        let w_attack = (i128::from(P) - 1) / (1 << 18);
        assert_eq!(w_attack, 70_368_744_161_280);
        let mut p = plan_2l();
        let x = 18;
        assert_eq!((p.tiles[4].s_w, p.tiles[4].ineg, p.elems[x].w), (1 << 18, 1, 0));
        p.elems[x].w = w_attack;
        p.derive(true);
        assert!(broken(&p).is_empty(), "{:?}", broken(&p));
        let err = verdict(&p, &[], &[], &tables(Limbs::Two, true, None)).unwrap_err();
        assert_eq!(err, format!("{}{x}", off_table(LU_NEG_DELTA)));
        assert_eq!(canon(fe(w_attack + (1 << 23)).coords()[0]), 70_368_752_549_888);
        let lay = lay_of(&p);
        let mut w = witness(&lay, &p).unwrap();
        w.col_mut(AtomKey::Col(CastCol::LTop))[x] = B::zero();
        assert!(verdict_cells(&lay, &w, &[G_WRAP_KILL], &[], &tables(Limbs::Two, true, None)).is_ok(), "mutant without the wrap-kill");
        assert!(verdict_cells(&lay, &w, &[], &[], &tables(Limbs::Two, true, None)).is_err());
    }

    /// (author: Deepak Buddha) `F-cast-bwd` (6): a non-zero tile behind `nz
    /// = 0` breaks `InactiveTileZero: w`; an inactive tile keyed off the
    /// sentinel breaks `ShiftPairSentinel` and, with `nz` in the key, misses
    /// `ShiftPair`; each mutant without its checks accepts.
    #[test]
    fn f_cast_bwd_inactive_tile_forgeries_are_refused() {
        let mut p = plan_1l();
        p.set_inactive(1);
        p.derive(true);
        assert_eq!(broken(&p), vec![G_IZ_W]);
        let tabs = tables(Limbs::One, true, None);
        assert_eq!(verdict(&p, &[], &[], &tabs).unwrap_err(), format!("{NAME_ZC_CLOSE}: sigma"));
        assert!(verdict(&p, &[G_IZ_W], &[], &tabs).is_ok(), "mutant without (1 - nz) w");
        let mut q = plan_1l();
        let (s, t, _) = shift_pair(-5);
        q.tiles[3].de = 3;
        q.tiles[3].s_w = s;
        q.tiles[3].t_b = t;
        q.derive(true);
        assert_eq!(broken(&q), vec![G_SENTINEL]);
        assert_eq!(verdict(&q, &[], &[], &tabs).unwrap_err(), format!("{NAME_ZC_CLOSE}: sigma"));
        assert_eq!(verdict(&q, &[G_SENTINEL], &[], &tabs).unwrap_err(), format!("{}3", off_table(LU_SHIFT_PAIR)));
        let (lus, mt) = no_nz_key(&q);
        let lay = lay_of(&q);
        assert!(verdict_lus(&lay, &witness(&lay, &q).unwrap(), &[G_SENTINEL], &lus, &mt).is_ok(), "mutant without the sentinel gate and nz");
    }

    /// Row 2 of [`plan_1l`] (all zero) on grid `g` with tile 8 forced active
    /// at `e_b = -126`, `am = 1`, `rmo = 1`, `fs = 6`, `w[32] = w32`; a key
    /// at the sentinel takes its row (`s_w = t_b = 0`, code 0).
    fn forced_min_tile(g: i64, w32: i128) -> CastPlan {
        let mut p = plan_1l();
        for t in 8..12 {
            p.g[t] = g;
        }
        p.elems[32].w = w32;
        p.rows[2] = reference::Row { e_floor: -132, row_nz: 1 };
        p.tiles[8].nz = 1;
        p.set_exponent(8, -126);
        if p.tiles[8].de == SHIFT_PAIR_SENTINEL as i128 {
            (p.tiles[8].s_w, p.tiles[8].t_b) = (0, 0);
            for x in p.elems_of(8) {
                p.elems[x].c = 0;
            }
        }
        let tl = &mut p.tiles[8];
        (tl.am, tl.rmo, tl.sig) = (1, 1, 0);
        p.elems[32].oh = 1;
        p.derive(true);
        p
    }

    /// (author: Deepak Buddha) `P0-2`: at `g = -181`, `e_b = -126`, `am = 1`,
    /// `nz = 1` the key gate gives `de = 63`, whose sentinel `s_w = t_b = 0`
    /// casts `w = 5` to code 0 with every gate met; `ShiftPairLookup` refuses
    /// the key `(63, 1, 0, 0)`, the mutant key without `nz` accepts it.
    #[test]
    fn f_cast_bwd_sentinel_key_on_an_active_tile_is_refused() {
        let p = forced_min_tile(-181, 5);
        let tl = &p.tiles[8];
        assert_eq!((tl.de, tl.s_w, tl.t_b, tl.fs, tl.lb_en, tl.v_b, p.elems[32].c), (63, 0, 0, 6, 0, 5, 0));
        assert!(broken(&p).is_empty(), "{:?}", broken(&p));
        let tabs = tables(Limbs::One, true, None);
        assert_eq!(verdict(&p, &[], &[], &tabs).unwrap_err(), format!("{}8", off_table(LU_SHIFT_PAIR)));
        let (lus, mt) = no_nz_key(&p);
        let lay = lay_of(&p);
        assert!(verdict_lus(&lay, &witness(&lay, &p).unwrap(), &[], &lus, &mt).is_ok(), "mutant ShiftPair key without nz");
    }

    /// (author: Deepak Buddha) `B3-OC1` (`F-scale-bwd` (2)(f)): an all-zero
    /// tile marked active at `e_b = -126`, `am = 1`, `lb_en = 0` (`v_b = 0`)
    /// breaks `abs_vb inv_vb = nz`; the mutant without it accepts. A non-zero
    /// `inv_vb` on an inactive tile breaks `InactiveTileZero: inv_vb`, and
    /// the honest inactive tile of an active row (`e_floor != 0`) is accepted.
    #[test]
    fn f_cast_bwd_all_zero_active_tile_is_refused_by_inv_vb() {
        let p = forced_min_tile(-130, 0);
        let tl = &p.tiles[8];
        assert_eq!((tl.nz, tl.e_b, tl.am, tl.lb_en, tl.v_b, tl.de), (1, -126, 1, 0, 0, 12));
        assert_eq!(broken(&p), vec![G_INV_VB]);
        let tabs = tables(Limbs::One, true, None);
        assert_eq!(verdict(&p, &[], &[], &tabs).unwrap_err(), format!("{NAME_ZC_CLOSE}: sigma"));
        assert!(verdict(&p, &[G_INV_VB], &[], &tabs).is_ok(), "mutant without abs_vb inv_vb = nz");
        let h = plan_1l();
        assert_eq!((h.tiles[3].nz, h.rows[0].row_nz), (0, 1));
        assert_ne!(h.rows[0].e_floor, 0);
        assert!(verdict(&h, &[], &[], &tabs).is_ok(), "inactive tile of an active row");
        let lay = lay_of(&h);
        let mut w = witness(&lay, &h).unwrap();
        w.col_mut(AtomKey::Col(CastCol::InvVb))[3] = B::from(7u64);
        assert_eq!(verdict_cells(&lay, &w, &[], &[], &tabs).unwrap_err(), format!("{NAME_ZC_CLOSE}: sigma"));
        assert!(verdict_cells(&lay, &w, &[G_IZ_INV_VB], &[], &tabs).is_ok(), "mutant without (1 - nz) inv_vb");
    }

    /// (author: Deepak Buddha) `m_0` is bound to its code: `m_0 + 1` on an
    /// active element meets every gate and is refused at `TypeFp8Lookup`;
    /// the mutant without that lookup accepts it.
    #[test]
    fn f_cast_bwd_forged_m0_is_refused() {
        let mut p = plan_1l();
        assert_eq!(p.elems[0].m0, m0_of(p.elems[0].c));
        assert_ne!(p.elems[0].m0, 0);
        p.elems[0].m0 += 1;
        assert!(broken(&p).is_empty());
        let tabs = tables(Limbs::One, true, None);
        assert_eq!(verdict(&p, &[], &[], &tabs).unwrap_err(), format!("{}0", off_table(LU_TYPE_FP8)));
        assert!(verdict(&p, &[], &[LU_TYPE_FP8], &tabs).is_ok(), "mutant without the TYPE_FP8 lookup");
    }

    /// (author: Deepak Buddha) `P2-1`, the A17 clamp: a row whose only tile
    /// has `e_raw = -130` takes `e_b = -126` (`am = 1`) and `row_max_oh` on
    /// it, and is accepted; `e_raw > 126` is refused at plan time.
    #[test]
    fn b1_k17_clamped_row_max_is_complete() {
        let shape = CastShape { n_c: 2, bk: 2, rbits: 2, limbs: Limbs::One };
        let mut w = vec![0i128; 64];
        w[32] = 300;
        let mut g = vec![-10i64; 16];
        g[8..12].iter_mut().for_each(|v| *v = -130);
        let p = plan(shape, &w, &g).unwrap();
        let tl = &p.tiles[8];
        assert_eq!((tl.e_b, tl.am, tl.af, tl.rmo, tl.fs, p.rows[2].e_floor), (-126, 1, 0, 1, 6, -132));
        assert!(verdict(&p, &[], &[], &tables(Limbs::One, true, None)).is_ok());
        g[8..12].iter_mut().for_each(|v| *v = 127);
        assert!(plan(shape, &w, &g).unwrap_err().contains("above the A17 clamp"));
    }

    /// (author: Deepak Buddha) `F-scale-bwd` (1): the floor lifted by 1 with
    /// the low tiles lifted onto it leaves the max tile at `fs = 5`; that
    /// breaks `rmo (fs - 6) = 0`, and the mutant without it accepts.
    #[test]
    fn f_scale_bwd_floor_plus_one_is_refused() {
        let mut p = plan_1l();
        let f = p.rows[0].e_floor + 1;
        p.rows[0].e_floor = f;
        for t in 0..4 {
            if p.tiles[t].nz == 1 && p.tiles[t].e_b < f {
                p.set_exponent(t, f as i64);
                p.tiles[t].af = 1;
            }
        }
        p.derive(true);
        assert_eq!(broken(&p), vec![G_RMO_MAX]);
        let tabs = tables(Limbs::One, true, None);
        assert_eq!(verdict(&p, &[], &[], &tabs).unwrap_err(), format!("{NAME_ZC_CLOSE}: sigma"));
        assert!(verdict(&p, &[G_RMO_MAX], &[], &tabs).is_ok(), "mutant without rmo (fs - 6)");
    }

    /// (author: Deepak Buddha) `F-cast-bwd` (7): `e_b + 1` on an active tile
    /// off the floor leaves `l0 < 0` (refused at `CastLowerBracket`); the
    /// same lift with `lb_en = 0` breaks the `lb_en` gate, and the mutant
    /// without that gate accepts it. The v2.4 degree-6 inline bracket is
    /// refused at plan time.
    #[test]
    fn f_cast_bwd_lower_bracket_lift_is_refused() {
        let mut p = plan_1l();
        let t = 1;
        assert_eq!((p.tiles[t].nz, p.tiles[t].af, p.tiles[t].am, p.tiles[t].fs), (1, 0, 0, 3));
        let e_b = i64::try_from(p.tiles[t].e_b).unwrap() + 1;
        p.set_exponent(t, e_b);
        p.derive(true);
        assert!(p.tiles[t].l0 < 0);
        assert!(broken(&p).is_empty(), "{:?}", broken(&p));
        let tabs = tables(Limbs::One, true, None);
        assert_eq!(verdict(&p, &[], &[], &tabs).unwrap_err(), format!("{}{t}", off_table(LU_TIGHT)));
        p.tiles[t].lb_en = 0;
        p.tiles[t].l0 = 0;
        assert_eq!(broken(&p), vec![G_LB_EN]);
        assert_eq!(verdict(&p, &[], &[], &tabs).unwrap_err(), format!("{NAME_ZC_CLOSE}: sigma"));
        assert!(verdict(&p, &[G_LB_EN], &[], &tabs).is_ok(), "mutant without the lb_en gate");
        let lay = lay_of(&p);
        let atoms: Vec<AtomSpec> = lay.atoms().unwrap().into_iter().map(|a| a.1).collect();
        let ix = |c: CastCol| lay.atoms().unwrap().iter().position(|a| a.0 == AtomKey::Col(c)).unwrap();
        let (af, am, nz, sig, sw, vb) = (ix(CastCol::Af), ix(CastCol::Am), ix(CastCol::Nz), ix(CastCol::Sig), ix(CastCol::Sw), ix(CastCol::Vb));
        let one = E::one();
        let mut deg6 = Gate::new();
        for (c, pows) in [(one, vec![]), (-one, vec![af]), (-one, vec![am]), (one, vec![af, am])] {
            let base: Vec<(usize, u32)> = pows.iter().map(|&a| (a, 1)).chain([(nz, 1), (sw, 1), (vb, 1)]).collect();
            deg6 = deg6.term(c, &base);
            let mut sg = base.clone();
            sg.push((sig, 1));
            deg6 = deg6.term(-fe(2) * c, &sg);
        }
        assert_eq!(deg6.degree(), 6);
        let err = ZcStatement::with_atoms(DATA, 1 << 16, lay.shape.k(), atoms, vec![deg6], MaskPlan::Last).unwrap_err();
        assert!(!err.is_empty());
    }

    /// (author: Deepak Buddha) The low-weight sums are load-bearing: a
    /// second `oh` in a tile breaks `sum oh = nz`, a row with 2 `rmo` breaks
    /// the row sum; bzc closes a false sum at sigma and the codec round-trips.
    #[test]
    fn b1_k17_tile_and_row_sums_and_wire_codec() {
        let mut p = plan_1l();
        p.elems[1].oh = 1;
        p.derive(true);
        assert!(broken(&p).contains(&G_OH_COUNT));
        assert!(verdict(&p, &[], &[], &tables(Limbs::One, true, None)).is_err());
        let mut q = plan_1l();
        q.tiles[1].rmo = 1;
        q.derive(true);
        assert!(broken(&q).contains(&G_ROW_SUM) && broken(&q).contains(&G_RMO_MAX));
        let p = plan_1l();
        let lay = lay_of(&p);
        let st = lay.statement().unwrap();
        let w = witness(&lay, &p).unwrap();
        let m = masks(&st, 3).unwrap();
        let mut cells = SparseCells::default();
        commit(&st, &w, &m, &mut cells).unwrap();
        let pf = B1K17Proof { zc: prove_bzc(&mut chain(&cells), &st, &w.zc_cols(), &m).unwrap() };
        let bytes = pf.encode();
        assert_eq!(B1K17Proof::decode(&bytes).unwrap(), pf);
        assert!(B1K17Proof::decode(&bytes[..bytes.len() - 1]).is_err());
        let mut bad = bytes.clone();
        bad[16..24].copy_from_slice(&P.to_le_bytes());
        assert!(B1K17Proof::decode(&bad).is_err());
        let mut long = bytes;
        long.push(1);
        assert!(B1K17Proof::decode(&long).is_err());
        let mut lay2 = lay.clone();
        lay2.cols.pop();
        let mut ch = Blake3Chain::new(b"b3-cast-test", 7, E::FIELD_ID, &[0u8; 32]);
        let before = ch.digest();
        assert!(verify_b1_k17(&mut ch, &lay2, &pf).unwrap_err().why.starts_with(NAME_CAST_SHAPE));
        assert_eq!(ch.digest(), before);
    }

    /// (author: Deepak Buddha) The virtual input `w(x) = 3 c[rot(x)] +
    /// add[x]` (`rot = 2` on `k = 5`, 2 addend rows of `-3 * 2^24`): the
    /// column holds `(w - add) / 3` transposed (a `w` off that multiple has
    /// no witness), its claim opens at the rotated point with coefficient
    /// 3, the honest site verifies. `w + 1` at an addend row (the onehot 1
    /// ulp off) and `w + c` (the scale 1 ulp off) on the same column are
    /// refused at the closing; the mutants reading those ulps accept. The
    /// identity rotation of the rotated column is refused, and so are reads
    /// off a column, unsorted, past `2^k`, of scale 0 mod `p`, the identity.
    #[test]
    fn f_cast_bwd_virtual_w_transpose_and_onehot_ulp_is_refused() {
        let base = plan_2l();
        let k = base.shape.k();
        let tabs = tables(Limbs::Two, true, None);
        let bv = |v: i128| fe(v).coords()[0];
        let oh = -3 * (1i128 << 24);
        let mut lay = lay_of(&base);
        let r = AtomRead { rot: 2, add: Arc::new(vec![(3, oh), (17, oh)]), scale: 3 };
        lay.w_read = r.clone();
        assert_eq!((r.cell(k, 3), r.cell(k, 17), r.cell(k, 4), r.add_at(17), r.add_at(4)), (24, 12, 1, oh, 0));
        let c: Vec<i128> = base.elems.iter().map(|e| e.w).collect();
        let read = |rd: &AtomRead| -> Vec<i128> { c.iter().enumerate().map(|(x, &v)| rd.scale * v + rd.add_at(x as u64)).collect() };
        let p = plan(base.shape, &read(&r), &base.g).unwrap();
        let w = witness(&lay, &p).unwrap();
        let wc = w.cols.iter().find(|c| c.0 == AtomKey::W).unwrap().2.clone();
        assert_eq!((wc[24], wc[12], wc[1]), (bv(77), bv(-1), bv(1 << 26)));
        let st = lay.statement().unwrap();
        assert_eq!(st.reads, vec![(0, r.clone())]);
        let (n, rows) = verdict_cells(&lay, &w, &[], &[], &tabs).unwrap();
        assert!(n > 0 && rows > 0, "{n} closings, {rows} rows");
        let mut off = read(&r);
        off[3] += 1;
        assert!(witness(&lay, &plan(p.shape, &off, &p.g).unwrap()).unwrap_err().contains("not a multiple of the scale 3"));
        let forged = [("onehot", AtomRead { add: Arc::new(vec![(3, oh + 1), (17, oh)]), ..r.clone() }), ("scale", AtomRead { scale: 4, ..r.clone() })];
        for (what, rd) in forged {
            let mut ml = lay.clone();
            ml.w_read = rd.clone();
            let wf = witness(&ml, &plan(p.shape, &read(&rd), &p.g).unwrap()).unwrap();
            assert_eq!(wf.cols.iter().find(|c| c.0 == AtomKey::W).unwrap().2, wc, "{what}: the same column");
            assert_eq!(verdict_cells(&lay, &wf, &[], &[], &tabs).unwrap_err(), format!("{NAME_ZC_CLOSE}: sigma"), "{what}");
            assert_ne!(ml.statement().unwrap().encode(), st.encode(), "{what}: the read is bound");
            assert_ne!(ml.encode(), lay.encode(), "{what}: the read is bound");
            assert!(verdict_cells(&ml, &wf, &[], &[], &tabs).is_ok(), "{what}: mutant reading the ulp");
        }
        let mut r0 = lay.clone();
        r0.w_read.rot = 0;
        assert_eq!(verdict_cells(&r0, &w, &[], &[], &tabs).unwrap_err(), format!("{NAME_ZC_CLOSE}: sigma"));
        let bad = |rd: AtomRead| {
            let mut l = lay.clone();
            l.w_read = rd;
            l.check().unwrap_err()
        };
        assert!(bad(AtomRead { rot: 5, ..r.clone() }).contains("read rot 5"));
        assert!(bad(AtomRead { add: Arc::new(vec![(4, 1), (3, 1)]), ..r.clone() }).contains("addend rows"));
        assert!(bad(AtomRead { add: Arc::new(vec![(32, 1)]), ..r.clone() }).contains("addend rows"));
        for s in [0, i128::from(P), -i128::from(P)] {
            assert!(bad(AtomRead { scale: s, ..r.clone() }).contains(&format!("scale {s}")), "scale {s}");
        }
        let with = |reads: Vec<(usize, AtomRead)>| BzcStatement::with_reads(st.zc.clone(), st.weights.clone(), reads);
        assert!(with(vec![(0, AtomRead { scale: 3, ..AtomRead::default() })]).is_ok(), "a scale alone is a read");
        let tile = lay.atoms().unwrap().iter().position(|a| a.0 == AtomKey::Col(CastCol::Sig)).unwrap();
        for reads in [vec![(tile, r.clone())], vec![(0, AtomRead::default())], vec![(1, r.clone()), (0, r.clone())]] {
            assert!(with(reads).unwrap_err().contains("off a column"));
        }
    }
}
