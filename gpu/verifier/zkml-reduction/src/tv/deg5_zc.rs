//! Stage C.2 form (b) masked zero-check: the verifier arm and its CPU prover
//! reference (test-support builds). Author: Deepak Buddha.
//!
//! Relation: `sum_{x in {0,1}^k} sum_g alpha^g W_g(x) P_g(F_0(x), ..) = 0`
//! over public gates `P_g` of total degree at most 4, `W_g = eq(tau, .)` or
//! `eq(tau, .) sel_g` under a public [`Selector`] (rows of weight 0 drop out;
//! `W_g` stays multilinear, so the round degrees do not move). Atom `F_a`
//! sits at its [`AtomSpec`] on any oracle: `2^m` cells, `0 <= m <= k`, row
//! `x` reading cell `x >> (k - m)` (variable `j` is bit `j` of the row). So
//! `m = k` is a column, `m = 0` 1 scalar cell read on every row, and `0 < m
//! < k` a top slice: 1 cell per tile of `2^(k - m)` rows, constant on rounds
//! `0 .. k - m - 1`, closed at the top point `r[k - m ..]`.
//!
//! Masking: atom `a` enters the sum-check as `F_a + m_a kappa(x_t)`,
//! `kappa(y) = y (1 - y)`, with `m_a` in its own 4-cell home group, so it
//! equals `F_a` on the cube. The mask `S(x) = sum_j s_j(x_j)` has 1 round
//! block per round. Atoms sit in mask groups, group `g` on round `k - 1 - g`
//! ([`MaskPlan`]). Round `j` has degree `1 + max over monomials of (degree +
//! exponents of the atoms masked on j)`, at least 3, and every round must
//! take a block form (`2..=7`, 16 cells up to 3, else 32).
//!
//! Transcript, after the caller has absorbed the oracle roots: the statement
//! ([`ZcBind`]), `k` squeezes of `tv/zc_tau`, `tv/zc_alpha`, the masked unit
//! (`msc/mu_t`, `msc/eps`, then `sc/round` and `sc/ch` per round), then
//! `sc/finals`.
//!
//! Statement binding. [`ZcBind::Full`] absorbs [`ZcStatement::encode`] under
//! `tv/zc_stmt`. [`ZcBind::Kc2`], the frame of the `kc2` GPU prover, absorbs
//! under `tv/kc2_stmt` the 88 bytes of [`ZcStatement::kc2_frame`]: the LE
//! `u64` words `"TVK2CZv1"`, `k`, `nf`, `ngates`, `nmono`, `nsel`, `plan`,
//! then `BLAKE3(enc)` (32 bytes). `enc` ([`ZcStatement::kc2_encode`]) is LE
//! `u64` words in this order:
//!
//! 1. `"TVK2CZv1"`, `k`, `nf`, `plan`, `ngates`, `nmono`, `nfac`, `nsel`;
//! 2. per gate: its selector index (`0xFFFF_FFFF` for none) and its monomial
//!    count, then per monomial the 3 canonical coordinates of its
//!    coefficient, its factor count, and `atom`, `exponent` per factor;
//! 3. per atom: `oracle`, `offset`, `log_size` (its top bits `m`) and its
//!    mask round;
//! 4. per selector: its 32-byte id ([`Selector::kc2_id`]), raw bytes;
//! 5. the mask oracle, the `k` round block cells, the `nf` home cells.
//!
//! `plan` is the resolved plan (1 Last, 2 Staggered); `nmono` and `nfac` are
//! totals over the gates; the selectors are the distinct ids in first-use
//! gate order. A selector id is `BLAKE3` of LE `u64` words: `"TVK2SLv1"`,
//! then `3, lo, hi, complement` (0 or 1) for an interval (a prefix `n` is the
//! interval `[0, n)`), or `2, 2^k` and the 3 canonical coordinates of each
//! row value for a table. So the digest binds every gate, atom slice and
//! selector predicate, and a 2^19-row interval selector costs 32 bytes.
//!
//! Closing ([`ZcOut`]): 1 linear claim on the round blocks (mask oracle)
//! with value `sigma = v - eps sum_g alpha^g W_g(r) P_g(A)`, and per atom
//! `F_a(r) + kappa(r_t) m_a = A_a` on the atom's own oracle and its home
//! group on the mask oracle. The wire holds no clear `F_a(r)`.
use crate::fasr_next::field::ChallengeField;
use crate::fasr_next::fs::{absorb_ext, challenges, FsChain, Tag};
use crate::fasr_next::msc::{LinClaim, LinTerm};
use crate::fasr_next::site::{self, Site};
use crate::fasr_next::tags::SC_FINALS;
use crate::goldilocks::Ext as E;
use crate::resident::reduce::masked_arm::block;
use crate::resident::reduce::masked_port as mp;
use crate::skel::v4v::bwd::home_term;
use crate::skel::v4v::masked_arm::{verify_unit, MaskedUnit};
use crate::skel::v4v::{Refused, V4Site};
use ark_ff::{Field, One, Zero};

pub const ZC_STMT: Tag = Tag::new(b"tv/zc_stmt");
pub const KC2_STMT: Tag = Tag::new(b"tv/kc2_stmt");
pub const ZC_TAU: Tag = Tag::new(b"tv/zc_tau");
pub const ZC_ALPHA: Tag = Tag::new(b"tv/zc_alpha");
/// First word of the statement extension (per-atom layout, selectors).
pub const ZC_EXT: u64 = u64::from_le_bytes(*b"zc_ext01");
/// First word of the `kc2` frame and of its encoding.
pub const KC2_MAGIC: u64 = u64::from_le_bytes(*b"TVK2CZv1");
/// First word of a `kc2` selector descriptor.
pub const KC2_SEL_MAGIC: u64 = u64::from_le_bytes(*b"TVK2SLv1");
/// Selector index of a gate with no selector in the `kc2` encoding.
pub const KC2_NO_SEL: u64 = 0xFFFF_FFFF;
pub const KC2_FRAME_BYTES: usize = 88;

/// Most total degree of 1 gate: an unmasked round has degree at most 5.
pub const GATE_DEGREE_MAX: u32 = 4;
/// A degree-2 round would take the form D block, whose layout moves with a site switch.
pub const ROUND_DEGREE_MIN: usize = 3;
/// Most variables of 1 column term (the cap of `msc::eval_term`).
pub const ZC_MAX_VARS: usize = 26;

pub const NAME_ZC_VARS: &str = "deg5 zero-check: variable count off 2..=26";
pub const NAME_ZC_GATE: &str = "deg5 zero-check: gate off its form";
pub const NAME_ZC_PLAN: &str = "deg5 zero-check: no mask plan keeps every round degree in 2..=7";
pub const NAME_ZC_LAYOUT: &str = "deg5 zero-check: layout";
pub const NAME_ZC_SHAPE: &str = "deg5 zero-check: proof shape";
pub const NAME_ZC_ZERO: &str = "deg5 zero-check: a batching challenge is 0";

fn shape(why: String) -> Refused {
    Refused { site: V4Site::Shape, why }
}

/// A batching challenge of 0 drops a term of the relation: refused by name.
fn live(what: &str, x: E) -> Result<(), Refused> {
    match site::check(Site::DsWeight, !x.is_zero()) {
        Some(()) => Ok(()),
        None => Err(Refused { site: V4Site::Input, why: format!("{NAME_ZC_ZERO}: {what}") }),
    }
}

/// 1 monomial `coef prod atom^exp` of a gate.
#[derive(Clone, Debug, PartialEq)]
pub struct Mono {
    pub coef: E,
    pub pows: Vec<(usize, u32)>,
}

impl Mono {
    /// Total degree, saturating at `u32::MAX`.
    pub fn degree(&self) -> u32 {
        self.pows.iter().fold(0u32, |s, p| s.saturating_add(p.1))
    }

    /// Sum of the exponents of the atoms `inside` holds, saturating.
    fn degree_in(&self, inside: impl Fn(usize) -> bool) -> u32 {
        self.pows.iter().filter(|p| inside(p.0)).fold(0u32, |s, p| s.saturating_add(p.1))
    }

    fn eval(&self, atoms: &[E]) -> E {
        self.pows.iter().fold(self.coef, |acc, &(a, e)| acc * atoms[a].pow([u64::from(e)]))
    }
}

/// A public polynomial gate over the atoms: the zero-check proves it is 0 on
/// every row its selector keeps (every row with no selector).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Gate {
    pub terms: Vec<Mono>,
    pub sel: Option<Selector>,
}

impl Gate {
    pub fn new() -> Self {
        Gate::default()
    }

    pub fn term(mut self, coef: E, pows: &[(usize, u32)]) -> Self {
        self.terms.push(Mono { coef, pows: pows.to_vec() });
        self
    }

    /// The gate on the rows `sel` keeps.
    pub fn select(mut self, sel: Selector) -> Self {
        self.sel = Some(sel);
        self
    }

    /// `s (1 - s)`: atom `s` is a bit.
    pub fn bit(s: usize) -> Self {
        Gate::new().term(E::one(), &[(s, 1)]).term(-E::one(), &[(s, 2)])
    }

    pub fn degree(&self) -> u32 {
        self.terms.iter().map(Mono::degree).max().unwrap_or(0)
    }

    pub fn eval(&self, atoms: &[E]) -> E {
        self.terms.iter().fold(E::zero(), |acc, m| acc + m.eval(atoms))
    }

    fn check(&self, nf: usize) -> Result<(), String> {
        if self.terms.is_empty() {
            return Err(format!("{NAME_ZC_GATE}: no monomial"));
        }
        for m in &self.terms {
            let mut seen = Vec::with_capacity(m.pows.len());
            for &(a, e) in &m.pows {
                if a >= nf || e == 0 || e > GATE_DEGREE_MAX || seen.contains(&a) {
                    return Err(format!("{NAME_ZC_GATE}: power ({a}, {e}) over {nf} atoms"));
                }
                seen.push(a);
            }
        }
        let d = self.degree();
        if d > GATE_DEGREE_MAX {
            return Err(format!("{NAME_ZC_GATE}: degree {d} above {GATE_DEGREE_MAX}"));
        }
        Ok(())
    }
}

/// `sum_g alpha^g P_g(atoms)`.
pub fn batch_eval(gates: &[Gate], alpha: E, atoms: &[E]) -> E {
    gates.iter().rev().fold(E::zero(), |acc, g| acc * alpha + g.eval(atoms))
}

fn eq_eval(a: &[E], b: &[E]) -> E {
    a.iter().zip(b).fold(E::one(), |acc, (&x, &y)| acc * (x * y + (E::one() - x) * (E::one() - y)))
}

/// `eq(tau, x)` for every row `x`, bit `i` of `x` against `tau_i`.
pub fn eq_table(tau: &[E]) -> Vec<E> {
    let mut v = vec![E::one()];
    for &z in tau {
        let hi: Vec<E> = v.iter().map(|&x| x * z).collect();
        v.iter_mut().zip(&hi).for_each(|(x, h)| *x -= *h);
        v.extend(hi);
    }
    v
}

/// Bind the low variable of `t` to `r`.
pub fn fold(t: &mut Vec<E>, r: E) {
    let half = t.len() / 2;
    for i in 0..half {
        t[i] = t[2 * i] + r * (t[2 * i + 1] - t[2 * i]);
    }
    t.truncate(half);
}

/// Public row weights of 1 gate. The gate binds the rows of nonzero weight;
/// rows of weight 0 (padding, boundaries) drop out of the relation.
#[derive(Clone, Debug, PartialEq)]
pub enum Selector {
    /// 1 on the rows `x < n`, 0 on the rest.
    Prefix(u64),
    /// 1 public value per row.
    Table(Vec<E>),
    /// 1 on the rows `lo <= x < hi`, 0 on the rest; `complement` swaps them.
    Interval { lo: u64, hi: u64, complement: bool },
}

fn put_u64(o: &mut Vec<u8>, x: u64) {
    o.extend_from_slice(&x.to_le_bytes());
}

impl Selector {
    /// A prefix of `1..=2^k` rows, a table of `2^k` values not all 0, or an
    /// interval `lo < hi <= 2^k` that keeps a row.
    fn check(&self, k: usize) -> Result<(), String> {
        let rows = 1u64 << k;
        match self {
            Selector::Prefix(n) if (1..=rows).contains(n) => Ok(()),
            Selector::Table(v) if v.len() as u64 == rows && v.iter().any(|w| !w.is_zero()) => Ok(()),
            Selector::Interval { lo, hi, complement } if lo < hi && *hi <= rows && !(*complement && *lo == 0 && *hi == rows) => {
                Ok(())
            }
            Selector::Prefix(n) => Err(format!("{NAME_ZC_GATE}: prefix selector {n} off 1..={rows}")),
            Selector::Table(v) => Err(format!("{NAME_ZC_GATE}: table selector of {} values for {rows} rows, or all 0", v.len())),
            Selector::Interval { lo, hi, complement } => {
                Err(format!("{NAME_ZC_GATE}: interval selector [{lo}, {hi}) complement {complement} for {rows} rows"))
            }
        }
    }

    /// Whether row `x` has weight 1 (a table row: weight nonzero).
    pub fn keeps(&self, x: u64) -> bool {
        match self {
            Selector::Prefix(n) => x < *n,
            Selector::Table(v) => usize::try_from(x).ok().and_then(|i| v.get(i)).is_some_and(|w| !w.is_zero()),
            Selector::Interval { lo, hi, complement } => (*lo..*hi).contains(&x) != *complement,
        }
    }

    /// The weight of every row.
    pub fn values(&self, k: usize) -> Vec<E> {
        match self {
            Selector::Table(v) => v.clone(),
            _ => (0..1u64 << k).map(|x| if self.keeps(x) { E::one() } else { E::zero() }).collect(),
        }
    }

    /// `W(p) = sum_x eq(p, x) eq(tau, x) sel(x)`: `O(k)` for a prefix or an
    /// interval, `O(2^k)` for a table.
    pub fn weight(&self, tau: &[E], p: &[E]) -> E {
        match self {
            Selector::Prefix(n) => prefix_weight(tau, p, *n),
            Selector::Interval { lo, hi, complement } => {
                let w = prefix_weight(tau, p, *hi) - prefix_weight(tau, p, *lo);
                if *complement { eq_eval(tau, p) - w } else { w }
            }
            Selector::Table(v) => {
                let mut t = eq_table(tau);
                t.iter_mut().zip(v).for_each(|(w, s)| *w *= *s);
                p.iter().for_each(|&z| fold(&mut t, z));
                t[0]
            }
        }
    }

    /// The canonical descriptor the `kc2` id hashes (module doc): a prefix
    /// `n` is the interval `[0, n)`.
    pub fn kc2_descriptor(&self) -> Vec<u8> {
        let mut o = Vec::new();
        put_u64(&mut o, KC2_SEL_MAGIC);
        match self {
            Selector::Prefix(n) => [3, 0, *n, 0].into_iter().for_each(|x| put_u64(&mut o, x)),
            Selector::Interval { lo, hi, complement } => {
                [3, *lo, *hi, u64::from(*complement)].into_iter().for_each(|x| put_u64(&mut o, x))
            }
            Selector::Table(v) => {
                put_u64(&mut o, 2);
                put_u64(&mut o, v.len() as u64);
                let mut cb = vec![0u8; 8 * E::DEGREE];
                for w in v {
                    w.write_le(&mut cb);
                    o.extend_from_slice(&cb);
                }
            }
        }
        o
    }

    /// `BLAKE3` of [`Self::kc2_descriptor`].
    pub fn kc2_id(&self) -> [u8; 32] {
        *blake3::hash(&self.kc2_descriptor()).as_bytes()
    }
}

/// `sum_{x < n} eq(p, x) eq(tau, x)`, from the top bit of `n` down.
fn prefix_weight(tau: &[E], p: &[E], n: u64) -> E {
    let (k, one) = (tau.len(), E::one());
    let e0: Vec<E> = tau.iter().zip(p).map(|(&t, &z)| (one - t) * (one - z)).collect();
    let e1: Vec<E> = tau.iter().zip(p).map(|(&t, &z)| t * z).collect();
    let mut low = vec![one; k + 1];
    for j in 0..k {
        low[j + 1] = low[j] * (e0[j] + e1[j]);
    }
    if (n >> k) != 0 {
        return low[k];
    }
    let (mut acc, mut hi) = (E::zero(), one);
    for j in (0..k).rev() {
        if (n >> j) & 1 == 1 {
            acc += hi * e0[j] * low[j];
            hi *= e1[j];
        } else {
            hi *= e0[j];
        }
    }
    acc
}

/// `sum_g alpha^g W_g(p) P_g(f)`; `W_g(p) = eq(tau, p)` with no selector.
/// Each distinct selector weighs once.
fn weighted_eval(gates: &[Gate], alpha: E, tau: &[E], p: &[E], f: &[E]) -> E {
    let eq = eq_eval(tau, p);
    let mut seen: Vec<(&Selector, E)> = Vec::new();
    let (mut acc, mut ap) = (E::zero(), E::one());
    for g in gates {
        let w = match &g.sel {
            None => eq,
            Some(s) => match seen.iter().find(|e| e.0 == s) {
                Some(e) => e.1,
                None => {
                    let w = s.weight(tau, p);
                    seen.push((s, w));
                    w
                }
            },
        };
        acc += ap * w * g.eval(f);
        ap *= alpha;
    }
    acc
}

/// Which round masks which atom: mask group `g` sits on round `k - 1 - g`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaskPlan {
    /// `Last` when every round fits, else `Staggered`.
    Auto = 0,
    /// 1 group of every atom on round `k - 1`.
    Last = 1,
    /// Atom `a` alone on round `k - 1 - a` (needs `k >= nf`).
    Staggered = 2,
}

/// The round degrees and mask rounds of a statement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ZcPlan {
    pub degs: Vec<usize>,
    /// Mask round of each group.
    pub ts: Vec<usize>,
    /// Mask group of each atom.
    pub group_of: Vec<usize>,
}

impl ZcPlan {
    pub fn max_degree(&self) -> usize {
        self.degs.iter().copied().max().unwrap_or(0)
    }

    /// Mask round of atom `a`.
    pub fn t_of(&self, a: usize) -> usize {
        self.ts[self.group_of[a]]
    }
}

/// Degree of a round whose mask group holds the atoms `inside` holds.
fn round_degree(gates: &[Gate], inside: impl Fn(usize) -> bool) -> usize {
    let top = gates.iter().flat_map(|g| &g.terms).map(|m| m.degree().saturating_add(m.degree_in(&inside))).max().unwrap_or(0);
    (top as usize).saturating_add(1).max(ROUND_DEGREE_MIN)
}

fn plan_groups(gates: &[Gate], k: usize, nf: usize, groups: &[Vec<usize>], what: &str) -> Result<ZcPlan, String> {
    if groups.len() > k {
        return Err(format!("{NAME_ZC_PLAN}: {what} needs {} mask rounds, k is {k}", groups.len()));
    }
    let mut group_of = vec![0; nf];
    for (g, atoms) in groups.iter().enumerate() {
        for &a in atoms {
            group_of[a] = g;
        }
    }
    let ts: Vec<usize> = (0..groups.len()).map(|g| k - 1 - g).collect();
    let mut degs = vec![round_degree(gates, |_| false); k];
    for (g, &t) in ts.iter().enumerate() {
        degs[t] = round_degree(gates, |a| group_of.get(a) == Some(&g));
    }
    mp::check_mask_degrees(&degs).map_err(|w| format!("{NAME_ZC_PLAN}: {what}: {w}"))?;
    Ok(ZcPlan { degs, ts, group_of })
}

/// The plan of `gates` over `nf` atoms and `k` rounds; refused by name when a
/// round leaves `2..=7`.
pub fn mask_plan(gates: &[Gate], k: usize, nf: usize, plan: MaskPlan) -> Result<ZcPlan, String> {
    let last = || plan_groups(gates, k, nf, &[(0..nf).collect::<Vec<_>>()], "last");
    let stag = || plan_groups(gates, k, nf, &(0..nf).map(|a| vec![a]).collect::<Vec<_>>(), "staggered");
    match plan {
        MaskPlan::Last => last(),
        MaskPlan::Staggered => stag(),
        MaskPlan::Auto => last().or_else(|l| stag().map_err(|s| format!("{l}; {s}"))),
    }
}

/// The variable count, the gate forms and the mask plan of a statement.
pub fn resolve_plan(k: usize, nf: usize, gates: &[Gate], plan: MaskPlan) -> Result<ZcPlan, String> {
    if !(2..=ZC_MAX_VARS).contains(&k) {
        return Err(format!("{NAME_ZC_VARS}: {k}"));
    }
    if nf == 0 || gates.is_empty() {
        return Err(format!("{NAME_ZC_GATE}: {nf} atoms, {} gates", gates.len()));
    }
    for g in gates {
        g.check(nf)?;
        if let Some(s) = &g.sel {
            s.check(k)?;
        }
    }
    mask_plan(gates, k, nf, plan)
}

fn block_cells(d: usize) -> Result<u64, String> {
    block::block_shape(d).map(|s| s.1 as u64).map_err(|w| format!("{NAME_ZC_LAYOUT}: {w}"))
}

/// Where 1 atom sits: `2^log_size` cells from `offset` on `oracle`, row `x`
/// reading cell `x >> (k - log_size)`. A column has `log_size = k`; a scalar
/// (`log_size = 0`) is 1 cell read on every row; between them, a top slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AtomSpec {
    pub oracle: u32,
    pub offset: u64,
    pub log_size: u32,
}

impl AtomSpec {
    pub fn column(oracle: u32, offset: u64, k: usize) -> Self {
        AtomSpec { oracle, offset, log_size: k as u32 }
    }

    pub fn scalar(oracle: u32, offset: u64) -> Self {
        AtomSpec { oracle, offset, log_size: 0 }
    }

    /// `2^top_bits` cells read by the top row bits `x_{k - top_bits} ..
    /// x_{k - 1}`: 1 cell per tile of `2^(k - top_bits)` rows. `top_bits` 0
    /// is [`Self::scalar`], `k` is [`Self::column`].
    pub fn top_slice(oracle: u32, offset: u64, top_bits: u32) -> Self {
        AtomSpec { oracle, offset, log_size: top_bits }
    }

    /// The point of the atom's cells: the top `log_size` coordinates of `p`.
    pub fn point_of<C: Copy>(&self, p: &[C]) -> Vec<C> {
        p[p.len().saturating_sub(self.log_size as usize)..].to_vec()
    }

    /// The cell that row `x` of `2^k` rows reads (`log_size <= k`).
    pub fn cell_of(&self, k: usize, x: usize) -> usize {
        x >> (k - self.log_size as usize)
    }
}

/// From cell `cur`: the round blocks, each aligned to its size, then the homes.
fn pack_masks(mut cur: u64, nf: usize, degs: &[usize]) -> Result<(Vec<u64>, Vec<u64>), String> {
    let mut blocks = Vec::with_capacity(degs.len());
    for &d in degs {
        let n = block_cells(d)?;
        let at = cur.div_ceil(n) * n;
        blocks.push(at);
        cur = at + n;
    }
    let home0 = cur.div_ceil(4) * 4;
    Ok((blocks, (0..nf as u64).map(|a| home0 + 4 * a).collect()))
}

/// Cell 0 of every region the closings read, from the statement, never from
/// the proof: the round blocks and 4-cell home groups on the mask oracle
/// `oracle`, and the atoms. Uniform form ([`Self::packed`]): atom `a` is the
/// column of `2^k` cells at `cols[a]` on `oracle`, `atoms` is empty.
/// Per-atom form ([`Self::with_atoms`]): `atoms[a]` places atom `a`, `cols`
/// is empty.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ZcLayout {
    pub oracle: u32,
    pub cols: Vec<u64>,
    pub blocks: Vec<u64>,
    pub homes: Vec<u64>,
    pub atoms: Vec<AtomSpec>,
}

impl ZcLayout {
    /// Columns at `a 2^k`, then the round blocks, each aligned to its size, then the homes.
    pub fn packed(oracle: u32, k: usize, nf: usize, degs: &[usize]) -> Result<Self, String> {
        let col = 1u64 << k;
        let cols = (0..nf as u64).map(|a| a * col).collect();
        let (blocks, homes) = pack_masks(nf as u64 * col, nf, degs)?;
        Ok(ZcLayout { oracle, cols, blocks, homes, atoms: Vec::new() })
    }

    /// The per-atom form: the atoms where `atoms` says, the round blocks
    /// then the home groups packed on the mask oracle `oracle` from `base`.
    pub fn with_atoms(oracle: u32, base: u64, atoms: Vec<AtomSpec>, degs: &[usize]) -> Result<Self, String> {
        let (blocks, homes) = pack_masks(base, atoms.len(), degs)?;
        Ok(ZcLayout { oracle, cols: Vec::new(), blocks, homes, atoms })
    }

    /// The cells of every atom, in either form.
    pub fn atom_specs(&self, k: usize) -> Vec<AtomSpec> {
        if self.atoms.is_empty() {
            self.cols.iter().map(|&c| AtomSpec::column(self.oracle, c, k)).collect()
        } else {
            self.atoms.clone()
        }
    }

    /// 1 form, every atom `2^m` cells with `m <= k`, every region aligned to
    /// its size, no 2 regions of 1 oracle overlapping.
    pub fn check(&self, k: usize, nf: usize, degs: &[usize]) -> Result<(), String> {
        if !self.atoms.is_empty() && !self.cols.is_empty() {
            return Err(format!("{NAME_ZC_LAYOUT}: {} columns and {} atom specs, 1 form only", self.cols.len(), self.atoms.len()));
        }
        let specs = self.atom_specs(k);
        if specs.len() != nf || self.homes.len() != nf || self.blocks.len() != degs.len() {
            return Err(format!(
                "{NAME_ZC_LAYOUT}: {} atoms, {} blocks, {} homes for {nf} atoms and {} rounds",
                specs.len(),
                self.blocks.len(),
                self.homes.len(),
                degs.len()
            ));
        }
        let mut spans = Vec::with_capacity(2 * nf + degs.len());
        let mut put = |o: u32, at: u64, n: u64, what: &str| -> Result<(), String> {
            if at % n != 0 {
                return Err(format!("{NAME_ZC_LAYOUT}: {what} at {at} not aligned to {n}"));
            }
            let end = at.checked_add(n).ok_or_else(|| format!("{NAME_ZC_LAYOUT}: {what} at {at} past 2^64"))?;
            spans.push((o, at, end));
            Ok(())
        };
        for s in &specs {
            if s.log_size as usize > k {
                return Err(format!("{NAME_ZC_LAYOUT}: atom log size {} above k = {k}", s.log_size));
            }
            let what = match s.log_size {
                0 => "scalar",
                m if m as usize == k => "column",
                _ => "top slice",
            };
            put(s.oracle, s.offset, 1u64 << s.log_size, what)?;
        }
        for (&b, &d) in self.blocks.iter().zip(degs) {
            put(self.oracle, b, block_cells(d)?, "round block")?;
        }
        for &h in &self.homes {
            put(self.oracle, h, 4, "home group")?;
        }
        spans.sort_unstable();
        if let Some(w) = spans.windows(2).find(|w| w[0].0 == w[1].0 && w[1].1 < w[0].2) {
            return Err(format!("{NAME_ZC_LAYOUT}: oracle {} [{}, {}) overlaps [{}, {})", w[0].0, w[0].1, w[0].2, w[1].1, w[1].2));
        }
        Ok(())
    }
}

/// How a statement enters the transcript (module doc).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ZcBind {
    /// [`ZcStatement::encode`] under `tv/zc_stmt` (the twin rows).
    #[default]
    Full,
    /// The 88-byte [`ZcStatement::kc2_frame`] under `tv/kc2_stmt`.
    Kc2,
}

/// The public statement of 1 zero-check.
#[derive(Clone, Debug, PartialEq)]
pub struct ZcStatement {
    pub k: usize,
    pub nf: usize,
    pub gates: Vec<Gate>,
    pub plan: MaskPlan,
    pub layout: ZcLayout,
    pub bind: ZcBind,
}

impl ZcStatement {
    /// A statement on the [`ZcLayout::packed`] layout of its own plan.
    pub fn packed(oracle: u32, k: usize, nf: usize, gates: Vec<Gate>, plan: MaskPlan) -> Result<Self, String> {
        let p = resolve_plan(k, nf, &gates, plan)?;
        let layout = ZcLayout::packed(oracle, k, nf, &p.degs)?;
        Ok(ZcStatement { k, nf, gates, plan, layout, bind: ZcBind::Full })
    }

    /// A statement in the per-atom form: atom `a` at `atoms[a]`, the round
    /// blocks and home groups packed on the mask oracle `oracle` from `base`.
    pub fn with_atoms(oracle: u32, base: u64, k: usize, atoms: Vec<AtomSpec>, gates: Vec<Gate>, plan: MaskPlan) -> Result<Self, String> {
        let nf = atoms.len();
        let p = resolve_plan(k, nf, &gates, plan)?;
        let layout = ZcLayout::with_atoms(oracle, base, atoms, &p.degs)?;
        layout.check(k, nf, &p.degs)?;
        Ok(ZcStatement { k, nf, gates, plan, layout, bind: ZcBind::Full })
    }

    /// The statement bound by its `kc2` frame.
    pub fn kc2(mut self) -> Self {
        self.bind = ZcBind::Kc2;
        self
    }

    /// A per-atom layout or a selector: the encoding carries the extension.
    fn extended(&self) -> bool {
        !self.layout.atoms.is_empty() || self.gates.iter().any(|g| g.sel.is_some())
    }

    /// The plan, after the gate forms and the layout pass.
    pub fn resolve(&self) -> Result<ZcPlan, Refused> {
        let p = resolve_plan(self.k, self.nf, &self.gates, self.plan).map_err(shape)?;
        self.layout.check(self.k, self.nf, &p.degs).map_err(shape)?;
        Ok(p)
    }

    /// LE `u64` words and `E` coordinates, every list after its length. An
    /// extended statement appends [`ZC_EXT`], its atom specs and 1 selector
    /// per gate; the words before it are self-delimiting, so the uniform
    /// encoding is unchanged and no 2 statements share bytes.
    pub fn encode(&self) -> Vec<u8> {
        fn put(o: &mut Vec<u8>, x: u64) {
            o.extend_from_slice(&x.to_le_bytes());
        }
        let mut o = Vec::new();
        put(&mut o, self.k as u64);
        put(&mut o, self.nf as u64);
        put(&mut o, self.plan as u64);
        put(&mut o, self.gates.len() as u64);
        let mut cb = vec![0u8; 8 * E::DEGREE];
        for g in &self.gates {
            put(&mut o, g.terms.len() as u64);
            for m in &g.terms {
                m.coef.write_le(&mut cb);
                o.extend_from_slice(&cb);
                put(&mut o, m.pows.len() as u64);
                for &(a, e) in &m.pows {
                    put(&mut o, a as u64);
                    put(&mut o, u64::from(e));
                }
            }
        }
        let lay = &self.layout;
        put(&mut o, u64::from(lay.oracle));
        for v in [&lay.cols, &lay.blocks, &lay.homes] {
            put(&mut o, v.len() as u64);
            for &c in v.iter() {
                put(&mut o, c);
            }
        }
        if self.extended() {
            put(&mut o, ZC_EXT);
            put(&mut o, lay.atoms.len() as u64);
            for s in &lay.atoms {
                put(&mut o, u64::from(s.oracle));
                put(&mut o, s.offset);
                put(&mut o, u64::from(s.log_size));
            }
            for g in &self.gates {
                match &g.sel {
                    None => put(&mut o, 0),
                    Some(Selector::Prefix(n)) => {
                        put(&mut o, 1);
                        put(&mut o, *n);
                    }
                    Some(Selector::Table(v)) => {
                        put(&mut o, 2);
                        put(&mut o, v.len() as u64);
                        for w in v {
                            w.write_le(&mut cb);
                            o.extend_from_slice(&cb);
                        }
                    }
                    Some(Selector::Interval { lo, hi, complement }) => {
                        for x in [3, *lo, *hi, u64::from(*complement)] {
                            put(&mut o, x);
                        }
                    }
                }
            }
        }
        o
    }

    /// The resolved plan word of the `kc2` frame: 1 Last, 2 Staggered.
    pub fn kc2_plan_word(&self) -> u64 {
        match self.plan {
            MaskPlan::Last => 1,
            MaskPlan::Staggered => 2,
            MaskPlan::Auto if mask_plan(&self.gates, self.k, self.nf, MaskPlan::Last).is_ok() => 1,
            MaskPlan::Auto => 2,
        }
    }

    /// Each gate's selector index ([`KC2_NO_SEL`] for none) and the distinct
    /// selector ids in first-use gate order.
    pub fn kc2_selectors(&self) -> (Vec<u64>, Vec<[u8; 32]>) {
        let mut ids: Vec<[u8; 32]> = Vec::new();
        let mut idx = Vec::with_capacity(self.gates.len());
        for g in &self.gates {
            let Some(s) = &g.sel else {
                idx.push(KC2_NO_SEL);
                continue;
            };
            let id = s.kc2_id();
            let at = match ids.iter().position(|u| *u == id) {
                Some(i) => i,
                None => {
                    ids.push(id);
                    ids.len() - 1
                }
            };
            idx.push(at as u64);
        }
        (idx, ids)
    }

    fn kc2_counts(&self) -> (u64, u64) {
        let nmono: usize = self.gates.iter().map(|g| g.terms.len()).sum();
        let nfac: usize = self.gates.iter().flat_map(|g| &g.terms).map(|m| m.pows.len()).sum();
        (nmono as u64, nfac as u64)
    }

    /// The `kc2` encoding `enc` of the module doc under the resolved `plan`.
    pub fn kc2_encode(&self, plan: &ZcPlan) -> Vec<u8> {
        self.kc2_encode_with(plan, &self.kc2_selectors())
    }

    fn kc2_encode_with(&self, plan: &ZcPlan, (gsel, ids): &(Vec<u64>, Vec<[u8; 32]>)) -> Vec<u8> {
        let (nmono, nfac) = self.kc2_counts();
        let (k, nf, ng) = (self.k as u64, self.nf as u64, self.gates.len() as u64);
        let mut o = Vec::new();
        for x in [KC2_MAGIC, k, nf, self.kc2_plan_word(), ng, nmono, nfac, ids.len() as u64] {
            put_u64(&mut o, x);
        }
        let mut cb = vec![0u8; 8 * E::DEGREE];
        for (g, &s) in self.gates.iter().zip(gsel) {
            put_u64(&mut o, s);
            put_u64(&mut o, g.terms.len() as u64);
            for m in &g.terms {
                m.coef.write_le(&mut cb);
                o.extend_from_slice(&cb);
                put_u64(&mut o, m.pows.len() as u64);
                for &(a, e) in &m.pows {
                    put_u64(&mut o, a as u64);
                    put_u64(&mut o, u64::from(e));
                }
            }
        }
        for (a, s) in self.layout.atom_specs(self.k).iter().enumerate() {
            for x in [u64::from(s.oracle), s.offset, u64::from(s.log_size), plan.t_of(a) as u64] {
                put_u64(&mut o, x);
            }
        }
        ids.iter().for_each(|id| o.extend_from_slice(id));
        let lay = &self.layout;
        put_u64(&mut o, u64::from(lay.oracle));
        lay.blocks.iter().chain(&lay.homes).for_each(|&c| put_u64(&mut o, c));
        o
    }

    /// The 88-byte `kc2` frame: 7 LE words, then `BLAKE3` of [`Self::kc2_encode`].
    pub fn kc2_frame(&self, plan: &ZcPlan) -> [u8; KC2_FRAME_BYTES] {
        let sels = self.kc2_selectors();
        let digest = blake3::hash(&self.kc2_encode_with(plan, &sels));
        let (nmono, _) = self.kc2_counts();
        let nsel = sels.1.len() as u64;
        let words = [KC2_MAGIC, self.k as u64, self.nf as u64, self.gates.len() as u64, nmono, nsel, self.kc2_plan_word()];
        let mut f = [0u8; KC2_FRAME_BYTES];
        for (i, w) in words.iter().enumerate() {
            f[8 * i..8 * i + 8].copy_from_slice(&w.to_le_bytes());
        }
        f[56..].copy_from_slice(digest.as_bytes());
        f
    }

    fn bind<F: FsChain>(&self, ch: &mut F, plan: &ZcPlan) {
        match self.bind {
            ZcBind::Full => ch.absorb(ZC_STMT, &self.encode()),
            ZcBind::Kc2 => ch.absorb(KC2_STMT, &self.kc2_frame(plan)),
        }
    }
}

/// What the prover sends: `mu_t`, the form (b) rounds (`d_j` values each:
/// `h(0), h(2), .., h(d_j)`), and the masked finals in atom order.
#[derive(Clone, Debug, PartialEq)]
pub struct ZcProof {
    pub mu_t: E,
    pub rounds: Vec<Vec<E>>,
    pub finals: Vec<E>,
}

/// A verified zero-check: its challenges and the closing claims owed to the
/// openings of the mask oracle `layout.oracle` and of the atom oracles (an
/// atom of `2^m` cells at the top point `point[k - m ..]`).
#[derive(Clone, Debug)]
pub struct ZcOut {
    pub tau: Vec<E>,
    pub alpha: E,
    pub eps: E,
    pub point: Vec<E>,
    pub sigma: E,
    /// `kappa(r_t)` of each mask group.
    pub kappas: Vec<E>,
    pub plan: ZcPlan,
    /// The round blocks at the point equal `sigma`.
    pub sigma_claim: LinClaim<E>,
    /// `F_a(point) + kappa m_a = A_a`, 1 per atom: its data term on the
    /// atom's oracle at its top point, its home term on the mask oracle.
    pub atom_claims: Vec<LinClaim<E>>,
}

/// Verify 1 masked zero-check on `ch` and build its closing claims. Shape and
/// layout refusals come before any event; a 0 `alpha` (2 gates or more) or
/// `eps` is refused by name.
pub fn verify_deg5_zc<F: FsChain>(ch: &mut F, st: &ZcStatement, pf: &ZcProof) -> Result<ZcOut, Refused> {
    let plan = st.resolve()?;
    let widths: Vec<usize> = pf.rounds.iter().map(Vec::len).collect();
    if widths != plan.degs || pf.finals.len() != st.nf {
        return Err(shape(format!(
            "{NAME_ZC_SHAPE}: round widths {widths:?}, owed {:?}; {} finals, owed {}",
            plan.degs,
            pf.finals.len(),
            st.nf
        )));
    }
    st.bind(ch, &plan);
    let tau: Vec<E> = challenges(ch, ZC_TAU, st.k);
    let alpha = E::challenge(ch, ZC_ALPHA);
    if st.gates.len() > 1 {
        live("alpha", alpha)?;
    }
    let unit = MaskedUnit { mu_t: Some(pf.mu_t), rounds: &pf.rounds, finals: &pf.finals };
    let phi = |p: &[E], f: &[E]| weighted_eval(&st.gates, alpha, &tau, p, f);
    let out = verify_unit(ch, true, E::zero(), &plan.degs, &plan.ts, &unit, phi)?;
    live("eps", out.eps)?;
    absorb_ext(ch, SC_FINALS, &pf.finals);
    let lay = &st.layout;
    let mut kc = None;
    let mut terms = Vec::new();
    for (j, &r) in out.point.iter().enumerate() {
        let bt = mp::round_block_with(&mut kc, r, plan.degs[j], lay.blocks[j]).map_err(|why| Refused { site: V4Site::Input, why })?;
        terms.extend(bt.into_iter().map(|t| LinTerm { oracle: lay.oracle, ..t }));
    }
    let sigma_claim = LinClaim { terms, value: out.sigma }.canonical();
    let mut atom_claims = Vec::with_capacity(st.nf);
    for ((a, &fin), s) in pf.finals.iter().enumerate().zip(lay.atom_specs(st.k)) {
        let data = LinTerm { oracle: s.oracle, offset: s.offset, log_size: s.log_size, point: s.point_of(&out.point), coef: E::one() };
        let home = home_term(lay.oracle, lay.homes[a], out.kappas[plan.group_of[a]])?;
        atom_claims.push(LinClaim { terms: vec![data, home], value: fin }.canonical());
    }
    Ok(ZcOut { tau, alpha, eps: out.eps, point: out.point, sigma: out.sigma, kappas: out.kappas, plan, sigma_claim, atom_claims })
}

/// The CPU prover reference and an opened-cell stand-in for the closing
/// claims (test-support builds only). Author: Deepak Buddha.
#[cfg(any(test, feature = "test-support"))]
pub mod prover {
    use super::*;
    use crate::fasr_next::field::B;
    use crate::fasr_next::msc::{eval_term, CellSource};
    use crate::fasr_next::tags::{MSC_EPS, MSC_MU_T, SC_CH, SC_ROUND};
    use crate::goldilocks::{lift, Goldilocks};
    use crate::resident::reduce::masked_arm::kappa;

    pub const NAME_ZC_CLOSE: &str = "deg5 zero-check: closing claim off the opened cells";

    /// The mask cells of 1 proof: 1 block per round, 1 home group per atom.
    #[derive(Clone, Debug, PartialEq)]
    pub struct ZcMasks {
        pub blocks: Vec<Vec<B>>,
        pub homes: Vec<[B; 4]>,
    }

    impl ZcMasks {
        /// Cells from `draw`; a block cell whose power is above its round degree stays 0.
        pub fn from_fn(plan: &ZcPlan, nf: usize, mut draw: impl FnMut() -> B) -> Result<Self, String> {
            let mut blocks = Vec::with_capacity(plan.degs.len());
            for &d in &plan.degs {
                let (ne, n) = block::block_shape(d)?;
                blocks.push((0..n).map(|i| if i % (1 << ne) <= d { draw() } else { B::zero() }).collect());
            }
            let homes = (0..nf).map(|_| [draw(), draw(), draw(), draw()]).collect();
            Ok(ZcMasks { blocks, homes })
        }
    }

    /// `s_j(y)` of a round block: cell `e + 2^ne t` weighs `y^e X^t`.
    pub fn block_value(cells: &[B], ne: usize, y: E) -> E {
        cells.iter().enumerate().fold(E::zero(), |acc, (i, &c)| acc + block::cell_weight(y, ne, i).mul_base(c))
    }

    /// `m = c_0 + c_1 X + c_2 X^2 + c_3 X^3` of a home group.
    pub fn home_value(h: &[B; 4]) -> E {
        let x = <E as ChallengeField>::basis(1);
        h.iter().rev().fold(E::zero(), |acc, &c| acc * x + lift(c))
    }

    /// `cols[a]` holds the `2^log_size` cells of atom `a`.
    fn check_witness(st: &ZcStatement, plan: &ZcPlan, cols: &[Vec<B>], masks: &ZcMasks) -> Result<(), String> {
        let specs = st.layout.atom_specs(st.k);
        let blocks_ok = masks.blocks.len() == plan.degs.len()
            && masks.blocks.iter().zip(&plan.degs).all(|(b, &d)| block::block_shape(d).is_ok_and(|s| s.1 == b.len()));
        let cols_ok = cols.len() == st.nf && specs.len() == st.nf && cols.iter().zip(&specs).all(|(c, s)| c.len() == 1usize << s.log_size);
        if !cols_ok || masks.homes.len() != st.nf || !blocks_ok {
            return Err(format!("{NAME_ZC_SHAPE}: witness or mask cells"));
        }
        Ok(())
    }

    /// The cells the closings read, per oracle in ascending order: the atoms
    /// and the mask cells at their layout cells, 0 elsewhere.
    pub fn oracle_cell_map(st: &ZcStatement, cols: &[Vec<B>], masks: &ZcMasks) -> Result<Vec<(u32, Vec<B>)>, String> {
        let plan = st.resolve().map_err(|r| r.why)?;
        check_witness(st, &plan, cols, masks)?;
        let mut out: Vec<(u32, Vec<B>)> = Vec::new();
        let mut put = |o: u32, at: u64, xs: &[B]| {
            let found = out.iter().position(|e| e.0 == o);
            let i = match found {
                Some(i) => i,
                None => {
                    out.push((o, Vec::new()));
                    out.len() - 1
                }
            };
            let (v, at) = (&mut out[i].1, at as usize);
            if v.len() < at + xs.len() {
                v.resize(at + xs.len(), B::zero());
            }
            v[at..at + xs.len()].copy_from_slice(xs);
        };
        let lay = &st.layout;
        for (c, s) in cols.iter().zip(lay.atom_specs(st.k)) {
            put(s.oracle, s.offset, c);
        }
        for (b, &at) in masks.blocks.iter().zip(&lay.blocks) {
            put(lay.oracle, at, b);
        }
        for (h, &at) in masks.homes.iter().zip(&lay.homes) {
            put(lay.oracle, at, &h[..]);
        }
        out.sort_by_key(|e| e.0);
        Ok(out)
    }

    /// [`oracle_cell_map`] of a layout on 1 oracle: that oracle's cells.
    pub fn oracle_cells(st: &ZcStatement, cols: &[Vec<B>], masks: &ZcMasks) -> Result<Vec<B>, String> {
        let mut m = oracle_cell_map(st, cols, masks)?;
        if m.len() != 1 {
            return Err(format!("{NAME_ZC_SHAPE}: cells on {} oracles", m.len()));
        }
        Ok(m.remove(0).1)
    }

    /// `sum_g alpha^g w(i_g) P_g(atoms)`, `w(i)` the value of weight table `i`.
    fn weighted_row(gates: &[Gate], alpha: E, widx: &[usize], w: impl Fn(usize) -> E, atoms: &[E]) -> E {
        let (mut acc, mut ap) = (E::zero(), E::one());
        for (g, &i) in gates.iter().zip(widx) {
            acc += ap * w(i) * g.eval(atoms);
            ap *= alpha;
        }
        acc
    }

    /// The honest prover on `ch`, in the verifier's event order.
    pub fn prove_deg5_zc<F: FsChain>(ch: &mut F, st: &ZcStatement, cols: &[Vec<B>], masks: &ZcMasks) -> Result<ZcProof, String> {
        prove_deg5_zc_with(ch, st, cols, masks, E::zero(), &mut |_: usize, _: E, _: E, _: &mut [E]| {})
    }

    /// [`prove_deg5_zc`] with 2 forgery seams: `mu_shift` is added to `mu_t`
    /// before its absorb, and `hook(j, eps, c, msg)` may change round `j`'s
    /// message before its absorb (`c`: the gate sum `sum_x sum_g alpha^g W_g(x) P_g(F(x))`).
    pub fn prove_deg5_zc_with<F: FsChain>(
        ch: &mut F,
        st: &ZcStatement,
        cols: &[Vec<B>],
        masks: &ZcMasks,
        mu_shift: E,
        hook: &mut dyn FnMut(usize, E, E, &mut [E]),
    ) -> Result<ZcProof, String> {
        let plan = st.resolve().map_err(|r| r.why)?;
        check_witness(st, &plan, cols, masks)?;
        let (k, nf) = (st.k, st.nf);
        let nes: Vec<usize> = plan.degs.iter().map(|&d| block::block_shape(d).map(|s| s.0)).collect::<Result<_, _>>()?;
        let s_at = |j: usize, y: E| block_value(&masks.blocks[j], nes[j], y);
        let pow2 = |n: usize| lift(Goldilocks::from(1u64 << n));
        st.bind(ch, &plan);
        let tau: Vec<E> = challenges(ch, ZC_TAU, k);
        let alpha = E::challenge(ch, ZC_ALPHA);
        let m: Vec<E> = masks.homes.iter().map(home_value).collect();
        let mut suffix = vec![E::zero(); k + 1];
        for j in (0..k).rev() {
            suffix[j] = suffix[j + 1] + s_at(j, E::zero()) + s_at(j, E::one());
        }
        let mu_t = pow2(k - 1) * suffix[0] + mu_shift;
        absorb_ext(ch, MSC_MU_T, &[mu_t]);
        let eps = E::challenge(ch, MSC_EPS);
        let rows = 1usize << k;
        let specs = st.layout.atom_specs(k);
        let mut tabs: Vec<Vec<E>> = cols
            .iter()
            .zip(&specs)
            .map(|(c, s)| (0..rows).map(|x| lift(c[s.cell_of(k, x)])).collect())
            .collect();
        // table 0 is eq(tau, .); each distinct selector gets eq(tau, .) sel
        let mut wts = vec![eq_table(&tau)];
        let mut seen: Vec<&Selector> = Vec::new();
        let mut widx = Vec::with_capacity(st.gates.len());
        for g in &st.gates {
            match &g.sel {
                None => widx.push(0),
                Some(s) => match seen.iter().position(|u| *u == s) {
                    Some(i) => widx.push(i + 1),
                    None => {
                        let t: Vec<E> = wts[0].iter().zip(s.values(k)).map(|(&e, v)| e * v).collect();
                        wts.push(t);
                        seen.push(s);
                        widx.push(wts.len() - 1);
                    }
                },
            }
        }
        let mut atoms = vec![E::zero(); nf];
        let mut gate_sum = E::zero();
        for x in 0..rows {
            atoms.iter_mut().zip(&tabs).for_each(|(v, t)| *v = t[x]);
            gate_sum += weighted_row(&st.gates, alpha, &widx, |w| wts[w][x], &atoms);
        }
        let t_of: Vec<usize> = (0..nf).map(|a| plan.t_of(a)).collect();
        // kappa(r_t) once round t is bound; before that x_t is Boolean and kappa is 0
        let mut kap = vec![E::zero(); nf];
        let mut fixed = E::zero();
        let mut rounds = Vec::with_capacity(k);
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
                    let wt = |t: usize| wts[t][2 * i] + xe * (wts[t][2 * i + 1] - wts[t][2 * i]);
                    g += weighted_row(&st.gates, alpha, &widx, wt, &atoms);
                }
                h.push(eps * g + pow2(k - 1 - j) * (fixed + s_at(j, xe)) + later);
            }
            let mut msg: Vec<E> = std::iter::once(h[0]).chain(h[2..].iter().copied()).collect();
            hook(j, eps, gate_sum, &mut msg);
            absorb_ext(ch, SC_ROUND, &msg);
            let r = E::challenge(ch, SC_CH);
            tabs.iter_mut().for_each(|t| fold(t, r));
            wts.iter_mut().for_each(|t| fold(t, r));
            fixed += s_at(j, r);
            for a in (0..nf).filter(|&a| t_of[a] == j) {
                kap[a] = kappa(r);
            }
            rounds.push(msg);
        }
        let finals: Vec<E> = (0..nf).map(|a| tabs[a][0] + m[a] * kap[a]).collect();
        absorb_ext(ch, SC_FINALS, &finals);
        Ok(ZcProof { mu_t, rounds, finals })
    }

    /// Opened cells of 1 oracle, 0 past the end.
    pub struct Opened<'a> {
        pub oracle: u32,
        pub cells: &'a [B],
    }

    impl CellSource for Opened<'_> {
        fn cell(&self, oracle: u32, idx: u64) -> B {
            match usize::try_from(idx).ok().and_then(|i| self.cells.get(i)) {
                Some(&c) if oracle == self.oracle => c,
                _ => B::zero(),
            }
        }
    }

    /// Opened cells of several oracles ([`oracle_cell_map`]), 0 off them.
    pub struct OpenedAll<'a> {
        pub oracles: &'a [(u32, Vec<B>)],
    }

    impl CellSource for OpenedAll<'_> {
        fn cell(&self, oracle: u32, idx: u64) -> B {
            let at = usize::try_from(idx).ok();
            self.oracles.iter().find(|e| e.0 == oracle).and_then(|e| at.and_then(|i| e.1.get(i))).copied().unwrap_or(B::zero())
        }
    }

    /// Every closing claim of `out` on the opened cells; the failing ones by name.
    pub fn check_closings(src: &dyn CellSource, out: &ZcOut) -> Result<usize, String> {
        let holds = |c: &LinClaim<E>| {
            c.terms.iter().try_fold(E::zero(), |acc, t| eval_term(src, t).map(|v| acc + v)) == Some(c.value)
        };
        let mut bad = Vec::new();
        if !holds(&out.sigma_claim) {
            bad.push("sigma".to_string());
        }
        for (a, c) in out.atom_claims.iter().enumerate() {
            if !holds(c) {
                bad.push(format!("atom {a}"));
            }
        }
        if bad.is_empty() { Ok(1 + out.atom_claims.len()) } else { Err(format!("{NAME_ZC_CLOSE}: {}", bad.join(", "))) }
    }
}

#[cfg(test)]
mod tests {
    use super::prover::*;
    use super::*;
    use crate::fasr_next::field::{canon, B};
    use crate::fasr_next::fs::Blake3Chain;
    use crate::fasr_next::msc::{check_forms_in, eval_term, OpeningKind, TieKind};
    use crate::goldilocks::lift;
    use crate::resident::reduce::masked_arm::interp_nodes;
    use ark_ff::{Field, UniformRand};
    use ark_std::rand::{rngs::StdRng, RngCore, SeedableRng};

    const ORACLE: u32 = mp::ORACLE_LAYER_MAIN;
    const ROOT: Tag = Tag::new(b"tv/zc_test_root");

    type Wit = fn(usize, &mut StdRng) -> Vec<Vec<B>>;
    type Brk = fn(&mut [Vec<B>], usize);

    struct Form {
        name: &'static str,
        nf: usize,
        gates: Vec<Gate>,
        wit: Wit,
        breaks: Vec<(&'static str, Brk)>,
    }

    fn rand_col(n: usize, r: &mut StdRng) -> Vec<B> {
        (0..n).map(|_| B::rand(r)).collect()
    }

    fn bit_col(n: usize, r: &mut StdRng) -> Vec<B> {
        (0..n).map(|_| B::from(r.next_u64() & 1)).collect()
    }

    fn wit_bit(k: usize, r: &mut StdRng) -> Vec<Vec<B>> {
        vec![bit_col(1 << k, r)]
    }

    fn wit_abcd(k: usize, r: &mut StdRng) -> Vec<Vec<B>> {
        let n = 1 << k;
        let mut c: Vec<Vec<B>> = (0..4).map(|_| rand_col(n, r)).collect();
        let e = (0..n).map(|x| c[0][x] * c[1][x] * c[2][x] * c[3][x]).collect();
        c.push(e);
        c
    }

    /// Atoms s, a, b, c, d, h, e: s and h bits, d = a b + c.
    fn wit_rne(k: usize, r: &mut StdRng) -> Vec<Vec<B>> {
        let n = 1 << k;
        let s = bit_col(n, r);
        let (a, b, c) = (rand_col(n, r), rand_col(n, r), rand_col(n, r));
        let d = (0..n).map(|x| a[x] * b[x] + c[x]).collect();
        let (h, e) = (bit_col(n, r), rand_col(n, r));
        vec![s, a, b, c, d, h, e]
    }

    fn brk_s2(c: &mut [Vec<B>], x: usize) {
        c[0][x] = B::from(2u64);
    }
    fn brk_e1(c: &mut [Vec<B>], x: usize) {
        c[4][x] += B::one();
    }
    fn brk_s3(c: &mut [Vec<B>], x: usize) {
        c[0][x] = B::from(3u64);
    }
    fn brk_d1(c: &mut [Vec<B>], x: usize) {
        c[4][x] += B::one();
    }
    fn brk_h2(c: &mut [Vec<B>], x: usize) {
        c[5][x] = B::from(2u64);
        c[6][x] = B::from(5u64);
    }

    /// (a) the bit gate, (b) `a b c d - e`, (c) the batched RNE-style gates
    /// `s (1 - s)`, `a b + c - d`, `h (1 - h) e`.
    fn forms() -> Vec<Form> {
        let (one, neg) = (E::one(), -E::one());
        vec![
            Form { name: "s(1-s)", nf: 1, gates: vec![Gate::bit(0)], wit: wit_bit, breaks: vec![("s = 2", brk_s2 as Brk)] },
            Form {
                name: "abcd-e",
                nf: 5,
                gates: vec![Gate::new().term(one, &[(0, 1), (1, 1), (2, 1), (3, 1)]).term(neg, &[(4, 1)])],
                wit: wit_abcd,
                breaks: vec![("e + 1", brk_e1 as Brk)],
            },
            Form {
                name: "rne batch",
                nf: 7,
                gates: vec![
                    Gate::bit(0),
                    Gate::new().term(one, &[(1, 1), (2, 1)]).term(one, &[(3, 1)]).term(neg, &[(4, 1)]),
                    Gate::new().term(one, &[(5, 1), (6, 1)]).term(neg, &[(5, 2), (6, 1)]),
                ],
                wit: wit_rne,
                breaks: vec![("s = 3", brk_s3 as Brk), ("d + 1", brk_d1 as Brk), ("h = 2, e = 5", brk_h2 as Brk)],
            },
        ]
    }

    struct Run {
        st: ZcStatement,
        plan: ZcPlan,
        cols: Vec<Vec<B>>,
        masks: ZcMasks,
        cells: Vec<B>,
        pf: ZcProof,
    }

    fn root_of(cells: &[B]) -> [u8; 32] {
        let bytes: Vec<u8> = cells.iter().flat_map(|&c| canon(c).to_le_bytes()).collect();
        *blake3::hash(&bytes).as_bytes()
    }

    fn chain(root: &[u8; 32]) -> Blake3Chain {
        let mut ch = Blake3Chain::new(b"tv-deg5-zc-test", 7, <E as ChallengeField>::FIELD_ID, &[0u8; 32]);
        ch.absorb(ROOT, root);
        ch
    }

    fn masks_of(plan: &ZcPlan, nf: usize, seed: u64) -> ZcMasks {
        let mut r = StdRng::seed_from_u64(seed);
        ZcMasks::from_fn(plan, nf, || B::rand(&mut r)).unwrap()
    }

    fn noop() -> impl FnMut(usize, E, E, &mut [E]) {
        |_: usize, _: E, _: E, _: &mut [E]| {}
    }

    /// The prover on `cols` and `masks`, its chain rooted at the cells `root`.
    fn prove_at(root: &[B], st: &ZcStatement, cols: &[Vec<B>], masks: &ZcMasks, mu: E, hook: &mut dyn FnMut(usize, E, E, &mut [E])) -> ZcProof {
        prove_deg5_zc_with(&mut chain(&root_of(root)), st, cols, masks, mu, hook).unwrap()
    }

    fn honest(f: &Form, k: usize, plan: MaskPlan, seed: u64) -> Option<Run> {
        let st = ZcStatement::packed(ORACLE, k, f.nf, f.gates.clone(), plan).ok()?;
        let p = st.resolve().unwrap();
        let cols = (f.wit)(k, &mut StdRng::seed_from_u64(seed));
        let masks = masks_of(&p, f.nf, seed ^ 0x6D61_736B);
        let cells = oracle_cells(&st, &cols, &masks).unwrap();
        let pf = prove_at(&cells, &st, &cols, &masks, E::zero(), &mut noop());
        Some(Run { st, plan: p, cols, masks, cells, pf })
    }

    /// The composed check: the verifier arm, then every closing claim on the opened cells.
    fn verdict(st: &ZcStatement, cells: &[B], pf: &ZcProof) -> Result<usize, String> {
        let out = verify_deg5_zc(&mut chain(&root_of(cells)), st, pf).map_err(|e| format!("verifier: {}", e.why))?;
        check_closings(&Opened { oracle: st.layout.oracle, cells }, &out)
    }

    fn sig() -> String {
        format!("{NAME_ZC_CLOSE}: sigma")
    }

    /// A proof edited after the fact moves every later challenge, so the
    /// finals miss the new point: sigma and every atom claim are off.
    fn moved(nf: usize) -> String {
        (0..nf).fold(sig(), |s, a| format!("{s}, atom {a}"))
    }

    fn row(cols: &[Vec<B>], x: usize) -> Vec<E> {
        cols.iter().map(|c| lift(c[x])).collect()
    }

    fn violations(gates: &[Gate], cols: &[Vec<B>]) -> usize {
        (0..cols[0].len()).filter(|&x| gates.iter().any(|g| !g.eval(&row(cols, x)).is_zero())).count()
    }

    fn mle(col: &[B], r: &[E]) -> E {
        let mut t: Vec<E> = col.iter().map(|&x| lift(x)).collect();
        for &z in r {
            fold(&mut t, z);
        }
        t[0]
    }

    fn gate_sum(gates: &[Gate], cols: &[Vec<B>], tau: &[E], alpha: E) -> E {
        let eq = eq_table(tau);
        (0..cols[0].len()).fold(E::zero(), |s, x| s + eq[x] * batch_eval(gates, alpha, &row(cols, x)))
    }

    fn hex(b: &[u8]) -> String {
        b.iter().map(|x| format!("{x:02x}")).collect()
    }

    /// The cells of several oracles, hashed in oracle order.
    fn root_of_map(m: &[(u32, Vec<B>)]) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        for (o, cells) in m {
            h.update(&o.to_le_bytes());
            h.update(&(cells.len() as u64).to_le_bytes());
            for &c in cells {
                h.update(&canon(c).to_le_bytes());
            }
        }
        *h.finalize().as_bytes()
    }

    fn prove_map(cells: &[(u32, Vec<B>)], st: &ZcStatement, cols: &[Vec<B>], masks: &ZcMasks) -> ZcProof {
        prove_deg5_zc(&mut chain(&root_of_map(cells)), st, cols, masks).unwrap()
    }

    /// [`verdict`] on the cells of several oracles.
    fn verdict_map(st: &ZcStatement, cells: &[(u32, Vec<B>)], pf: &ZcProof) -> Result<usize, String> {
        let out = verify_deg5_zc(&mut chain(&root_of_map(cells)), st, pf).map_err(|e| format!("verifier: {}", e.why))?;
        check_closings(&OpenedAll { oracles: cells }, &out)
    }

    fn set_cell(m: &mut [(u32, Vec<B>)], oracle: u32, idx: usize, v: B) {
        m.iter_mut().find(|e| e.0 == oracle).unwrap().1[idx] = v;
    }

    /// (author: Deepak Buddha) Each plan gives the exact round degrees: the
    /// bit gate 3 and 5 on its mask round, `a b c d - e` 5 and 6 on each
    /// staggered round (9 on 1 shared round, refused), the batch 4 and 7 on
    /// round `k - 1`; every degree in `2..=7`, the top 7.
    #[test]
    fn mask_plans_give_the_exact_round_degrees() {
        let f = forms();
        let plan = |i: usize, k: usize, p: MaskPlan| mask_plan(&f[i].gates, k, f[i].nf, p);
        let (mut n, mut top) = (0, 0);
        for k in [6usize, 8, 10] {
            for p in [MaskPlan::Auto, MaskPlan::Last, MaskPlan::Staggered] {
                let z = plan(0, k, p).unwrap();
                let want: Vec<usize> = (0..k).map(|j| if j == k - 1 { 5 } else { 3 }).collect();
                assert_eq!((z.degs, z.ts), (want, vec![k - 1]), "bit {p:?}");
                n += 1;
            }
            let e = plan(1, k, MaskPlan::Last).unwrap_err();
            assert!(e.starts_with(NAME_ZC_PLAN) && e.contains("degree 9"), "{e}");
            for p in [MaskPlan::Auto, MaskPlan::Staggered] {
                let z = plan(1, k, p).unwrap();
                let want: Vec<usize> = (0..k).map(|j| if j + 4 >= k { 6 } else { 5 }).collect();
                assert_eq!((z.degs, z.ts), (want, vec![k - 1, k - 2, k - 3, k - 4, k - 5]), "abcd-e {p:?}");
                n += 1;
            }
            for p in [MaskPlan::Auto, MaskPlan::Last] {
                let z = plan(2, k, p).unwrap();
                let want: Vec<usize> = (0..k).map(|j| if j == k - 1 { 7 } else { 4 }).collect();
                top = top.max(z.max_degree());
                assert_eq!((z.degs, z.ts, z.group_of), (want, vec![k - 1], vec![0; 7]), "batch {p:?}");
                n += 1;
            }
            match plan(2, k, MaskPlan::Staggered) {
                Err(e) => assert!(k == 6 && e.contains("needs 7 mask rounds, k is 6"), "{e}"),
                Ok(z) => {
                    let mut want = vec![4; k];
                    for (atom, d) in [(0, 5), (1, 4), (2, 4), (3, 4), (4, 4), (5, 6), (6, 5)] {
                        want[k - 1 - atom] = d;
                    }
                    assert_eq!(z.degs, want, "batch staggered k {k}");
                    n += 1;
                }
            }
        }
        assert_eq!((n, top), (3 * 3 + 3 * 2 + 3 * 2 + 2, 7));
        let (one, neg) = (E::one(), -E::one());
        let k = 8;
        let degs = |gates: Vec<Gate>, nf: usize, p: MaskPlan| resolve_plan(k, nf, &gates, p).map(|z| z.degs);
        let tail = |u: usize, t: Vec<usize>| -> Vec<usize> { vec![u; k - t.len()].into_iter().chain(t).collect() };
        let a2b2 = Gate::new().term(one, &[(0, 2), (1, 2)]).term(neg, &[(2, 1)]);
        assert_eq!(degs(vec![a2b2.clone()], 3, MaskPlan::Auto), Ok(tail(5, vec![5, 7, 7])), "individual degree 2: 7 when staggered");
        assert!(degs(vec![a2b2], 3, MaskPlan::Last).unwrap_err().contains("degree 9"));
        let abc = Gate::new().term(one, &[(0, 1), (1, 1)]).term(neg, &[(2, 1)]);
        assert_eq!(degs(vec![abc], 3, MaskPlan::Last), Ok(tail(3, vec![5])), "cell * cell on 1 raised round: 5");
        let lin = Gate::new().term(one, &[(0, 1)]).term(neg, &[(1, 1)]);
        assert_eq!(degs(vec![lin], 2, MaskPlan::Auto), Ok(vec![3; k]), "a linear gate takes the floor 3");
        let cube = Gate::new().term(one, &[(0, 3)]).term(neg, &[(0, 1)]);
        assert_eq!(degs(vec![cube], 1, MaskPlan::Auto), Ok(tail(4, vec![7])));
        let quart = Gate::new().term(one, &[(0, 4)]).term(neg, &[(0, 1)]);
        assert!(degs(vec![quart], 1, MaskPlan::Auto).unwrap_err().starts_with(NAME_ZC_PLAN));
        let five = Gate::new().term(one, &[(0, 1), (1, 1), (2, 1), (3, 1), (4, 1)]);
        for (gates, nf, name) in [
            (vec![five], 5, NAME_ZC_GATE),
            (vec![Gate::new()], 1, NAME_ZC_GATE),
            (vec![], 1, NAME_ZC_GATE),
            (vec![Gate::bit(1)], 1, NAME_ZC_GATE),
            (vec![Gate::new().term(one, &[(0, 0)])], 1, NAME_ZC_GATE),
            (vec![Gate::new().term(one, &[(0, 1), (0, 1)])], 1, NAME_ZC_GATE),
        ] {
            assert!(degs(gates, nf, MaskPlan::Auto).unwrap_err().starts_with(name));
        }
        for k in [0usize, 1, 27] {
            assert!(resolve_plan(k, 1, &[Gate::bit(0)], MaskPlan::Auto).unwrap_err().starts_with(NAME_ZC_VARS));
        }
    }

    /// (author: Deepak Buddha) The closing terms of a round block of degree
    /// 3 to 7 read on its cells give the mask polynomial the prover sends,
    /// and that polynomial has degree at most `d`; a cell above the degree
    /// breaks the bound (control).
    #[test]
    fn round_blocks_close_to_the_mask_polynomial_the_prover_sends() {
        let mut r = StdRng::seed_from_u64(0xB10C);
        let (mut n, mut ctl) = (0, 0);
        for d in 3..=7usize {
            let (ne, nc) = block::block_shape(d).unwrap();
            assert_eq!(nc, if d == 3 { 16 } else { 32 });
            assert_eq!(mp::round_tie_kind(d), if d == 3 { TieKind::Block } else { TieKind::Block32 });
            let plan = ZcPlan { degs: vec![d], ts: vec![0], group_of: vec![0] };
            let cells = ZcMasks::from_fn(&plan, 1, || B::rand(&mut r)).unwrap().blocks.remove(0);
            let at = 3 * nc;
            let mut oracle = vec![B::zero(); at + nc];
            oracle[at..].copy_from_slice(&cells);
            let src = Opened { oracle: ORACLE, cells: &oracle };
            let nodes = |c: &[B]| -> Vec<E> { (0..=d).map(|x| block_value(c, ne, lift(B::from(x as u64)))).collect() };
            for _ in 0..4 {
                let g = E::rand(&mut r);
                let terms = mp::round_block_with(&mut None, g, d, at as u64).unwrap();
                let closed = terms.iter().fold(E::zero(), |s, t| s + eval_term(&src, t).unwrap());
                assert_eq!(closed, block_value(&cells, ne, g), "degree {d}");
                assert_eq!(interp_nodes(&nodes(&cells), g), closed, "degree {d} at most d");
                n += 1;
            }
            if d + 1 < (1 << ne) {
                let mut high = cells.clone();
                high[d + 1] = B::one();
                let g = E::rand(&mut r);
                assert_ne!(interp_nodes(&nodes(&high), g), block_value(&high, ne, g));
                ctl += 1;
            }
        }
        assert_eq!((n, ctl), (20, 3));
    }

    /// (author: Deepak Buddha) Honest runs of the 3 gate forms at k = 6, 8, 10
    /// under every plan that fits: the arm accepts, the prover and verifier
    /// chains end equal, and the sigma claim and every atom claim hold on the
    /// committed cells. Plans that do not fit are refused by name.
    #[test]
    fn honest_zero_checks_verify_and_every_closing_holds_on_the_committed_cells() {
        let (mut n, mut refused, mut top, mut claims) = (0, 0, 0, 0);
        for (fi, f) in forms().iter().enumerate() {
            for k in [6usize, 8, 10] {
                for plan in [MaskPlan::Auto, MaskPlan::Last, MaskPlan::Staggered] {
                    let seed = 0x2C00 + (fi * 100 + k * 10) as u64 + plan as u64;
                    let Some(run) = honest(f, k, plan, seed) else {
                        let e = ZcStatement::packed(ORACLE, k, f.nf, f.gates.clone(), plan).unwrap_err();
                        assert!(e.starts_with(NAME_ZC_PLAN), "{e}");
                        refused += 1;
                        continue;
                    };
                    let what = format!("{} k {k} {plan:?}", f.name);
                    assert_eq!(violations(&f.gates, &run.cols), 0, "{what}: witness");
                    let mut pch = chain(&root_of(&run.cells));
                    let pf = prove_deg5_zc(&mut pch, &run.st, &run.cols, &run.masks).unwrap();
                    assert_eq!(pf, run.pf, "{what}: deterministic");
                    let mut vch = chain(&root_of(&run.cells));
                    let out = verify_deg5_zc(&mut vch, &run.st, &run.pf).unwrap_or_else(|e| panic!("{what}: {}", e.why));
                    assert_eq!(vch.digest(), pch.digest(), "{what}: chains in lockstep");
                    assert_eq!(out.plan, run.plan);
                    let src = Opened { oracle: ORACLE, cells: &run.cells };
                    assert_eq!(check_closings(&src, &out), Ok(1 + f.nf), "{what}");
                    assert_eq!(out.sigma_claim.terms.len(), k, "{what}: 1 term per block");
                    assert!(out.sigma_claim.terms.iter().all(|t| t.oracle == ORACLE && run.st.layout.blocks.contains(&t.offset)));
                    for (a, c) in out.atom_claims.iter().enumerate() {
                        assert_eq!(c.terms.len(), 2);
                        assert_ne!(c.value, mle(&run.cols[a], &out.point), "{what}: final {a} masked");
                    }
                    for c in std::iter::once(&out.sigma_claim).chain(&out.atom_claims) {
                        assert!(check_forms_in(OpeningKind::Layer, std::slice::from_ref(c)).is_some(), "{what}: claim form");
                    }
                    top = top.max(out.plan.max_degree());
                    claims += 1 + f.nf;
                    n += 1;
                }
            }
        }
        assert_eq!((n, refused, claims, top), (23, 4, 118, 7));
        println!("[deg5_zc] honest runs {n}, plans refused by name {refused}, closing claims held {claims}, max round degree {top}");
    }

    /// (author: Deepak Buddha) Forgery 1: the gate fails on 1 row. The honest
    /// prover on that witness and a prover that shifts every round by
    /// `eps C / 2^(j+1)` (so every round is consistent with claim 0) are both
    /// refused at the sigma claim; the shift leaves exactly `eps C / 2^k`.
    #[test]
    fn forgery_1_a_gate_violation_at_one_row_is_refused_at_the_sigma_claim() {
        let inv2 = lift(B::from(2u64)).inverse().unwrap();
        let mut n = 0;
        for (fi, f) in forms().iter().enumerate() {
            for k in [6usize, 8, 10] {
                let run = honest(f, k, MaskPlan::Auto, 0xF100 + (fi * 16 + k) as u64).unwrap();
                assert_eq!(verdict(&run.st, &run.cells, &run.pf), Ok(1 + f.nf), "control");
                let rows = 1usize << k;
                for &(what, brk) in &f.breaks {
                    for x in [0, rows - 1, (0x9E37 * (k + fi + 1)) % rows] {
                        let mut cols = run.cols.clone();
                        brk(&mut cols, x);
                        assert_eq!(violations(&f.gates, &cols), 1, "{what}");
                        let cells = oracle_cells(&run.st, &cols, &run.masks).unwrap();
                        let naive = prove_at(&cells, &run.st, &cols, &run.masks, E::zero(), &mut noop());
                        assert_eq!(verdict(&run.st, &cells, &naive), Err(sig()), "{} {what} k {k} row {x}", f.name);
                        let mut shift = |j: usize, eps: E, c: E, msg: &mut [E]| {
                            let s = eps * c * inv2.pow([(j + 1) as u64]);
                            msg.iter_mut().for_each(|v| *v -= s);
                        };
                        let shifted = prove_at(&cells, &run.st, &cols, &run.masks, E::zero(), &mut shift);
                        assert_eq!(verdict(&run.st, &cells, &shifted), Err(sig()), "{} {what} shifted", f.name);
                        let out = verify_deg5_zc(&mut chain(&root_of(&cells)), &run.st, &shifted).unwrap();
                        let src = Opened { oracle: ORACLE, cells: &cells };
                        let opened = out.sigma_claim.terms.iter().fold(E::zero(), |s, t| s + eval_term(&src, t).unwrap());
                        let c = gate_sum(&f.gates, &cols, &out.tau, out.alpha);
                        assert!(!c.is_zero());
                        assert_eq!(opened - out.sigma, out.eps * c * inv2.pow([k as u64]), "residual eps C / 2^k");
                        n += 2;
                    }
                }
            }
        }
        assert_eq!(n, 2 * 3 * 3 * 5);
    }

    /// (author: Deepak Buddha) Forgery 2: a round value plus 1, at the first
    /// round, the mask rounds and the last round. On a finished proof sigma
    /// and every atom claim are refused; a prover that goes on honestly from
    /// the new challenge is refused at sigma alone.
    #[test]
    fn forgery_2_a_round_value_plus_one_is_refused_at_the_sigma_claim() {
        let mut n = 0;
        for (fi, f) in forms().iter().enumerate() {
            for k in [6usize, 8, 10] {
                let run = honest(f, k, MaskPlan::Auto, 0xF200 + (fi * 16 + k) as u64).unwrap();
                assert_eq!(verdict(&run.st, &run.cells, &run.pf), Ok(1 + f.nf), "control");
                let mut js = vec![0, run.plan.ts[0], *run.plan.ts.last().unwrap(), k - 1];
                js.sort_unstable();
                js.dedup();
                for &j in &js {
                    for i in 0..run.plan.degs[j] {
                        let mut stale = run.pf.clone();
                        stale.rounds[j][i] += E::one();
                        assert_eq!(verdict(&run.st, &run.cells, &stale), Err(moved(f.nf)), "{} round {j} value {i}", f.name);
                        let mut plus = |jj: usize, _: E, _: E, msg: &mut [E]| {
                            if jj == j {
                                msg[i] += E::one();
                            }
                        };
                        let online = prove_at(&run.cells, &run.st, &run.cols, &run.masks, E::zero(), &mut plus);
                        assert_ne!(online.rounds[j], run.pf.rounds[j]);
                        assert_eq!(verdict(&run.st, &run.cells, &online), Err(sig()), "{} round {j} value {i} online", f.name);
                        n += 2;
                    }
                }
            }
        }
        assert_eq!(n, 3 * 2 * (8 + 16 + 11));
    }

    /// (author: Deepak Buddha) Forgery 3: `mu_t` plus 1. On a finished proof
    /// sigma and every atom claim are refused; a prover that goes on honestly
    /// from the new `eps` is refused at sigma alone.
    #[test]
    fn forgery_3_a_wrong_mu_t_is_refused_at_the_sigma_claim() {
        let mut n = 0;
        for (fi, f) in forms().iter().enumerate() {
            for k in [6usize, 8, 10] {
                let run = honest(f, k, MaskPlan::Auto, 0xF300 + (fi * 16 + k) as u64).unwrap();
                assert_eq!(verdict(&run.st, &run.cells, &run.pf), Ok(1 + f.nf), "control");
                let mut stale = run.pf.clone();
                stale.mu_t += E::one();
                assert_eq!(verdict(&run.st, &run.cells, &stale), Err(moved(f.nf)), "{} k {k}", f.name);
                let online = prove_at(&run.cells, &run.st, &run.cols, &run.masks, E::one(), &mut noop());
                assert_eq!(online.mu_t, run.pf.mu_t + E::one());
                assert_eq!(verdict(&run.st, &run.cells, &online), Err(sig()), "{} k {k} online", f.name);
                n += 2;
            }
        }
        assert_eq!(n, 18);
    }

    /// (author: Deepak Buddha) Forgery 4: masked final `A_a + 1`, for every
    /// atom: refused at that atom's claim (and at no other atom's).
    #[test]
    fn forgery_4_a_masked_final_plus_one_is_refused_at_its_atom_claim() {
        let mut n = 0;
        for (fi, f) in forms().iter().enumerate() {
            for k in [6usize, 8, 10] {
                let run = honest(f, k, MaskPlan::Auto, 0xF400 + (fi * 16 + k) as u64).unwrap();
                assert_eq!(verdict(&run.st, &run.cells, &run.pf), Ok(1 + f.nf), "control");
                for a in 0..f.nf {
                    let mut bad = run.pf.clone();
                    bad.finals[a] += E::one();
                    let e = verdict(&run.st, &run.cells, &bad).unwrap_err();
                    let failing: Vec<String> = e.strip_prefix(&format!("{NAME_ZC_CLOSE}: ")).unwrap_or_else(|| panic!("{e}")).split(", ").map(str::to_string).collect();
                    let mine = format!("atom {a}");
                    assert!(failing.contains(&mine), "{} k {k}: {e}", f.name);
                    assert!(failing.iter().all(|w| *w == mine || w == "sigma"), "{} k {k}: {e}", f.name);
                    n += 1;
                }
            }
        }
        assert_eq!(n, 3 * (1 + 5 + 7));
    }

    /// (author: Deepak Buddha) Forgery 5: 1 word of a committed 32-cell round
    /// block differs from the mask the rounds were made with (power 0, the top
    /// power, the first power above the degree, coordinate 3): refused at the
    /// sigma claim, every atom claim still holds.
    #[test]
    fn forgery_5_a_wrong_mask_word_in_a_block32_is_refused_at_the_sigma_claim() {
        let mut n = 0;
        for (fi, f) in forms().iter().enumerate() {
            for k in [6usize, 8, 10] {
                let run = honest(f, k, MaskPlan::Auto, 0xF500 + (fi * 16 + k) as u64).unwrap();
                assert_eq!(verdict(&run.st, &run.cells, &run.pf), Ok(1 + f.nf), "control");
                let mut js = vec![run.plan.ts[0]];
                if run.plan.degs[0] >= 4 {
                    js.push(0);
                }
                for &j in &js {
                    let d = run.plan.degs[j];
                    assert_eq!(block::block_shape(d), Ok((3, 32)), "Block32 at round {j}");
                    let mut words = vec![0, 8 + d, 24 + 1];
                    if d < 7 {
                        words.push(d + 1);
                    }
                    for &w in &words {
                        let mut cells = run.cells.clone();
                        cells[run.st.layout.blocks[j] as usize + w] += B::one();
                        let pf = prove_at(&cells, &run.st, &run.cols, &run.masks, E::zero(), &mut noop());
                        assert_eq!(verdict(&run.st, &cells, &pf), Err(sig()), "{} k {k} round {j} word {w}", f.name);
                        n += 1;
                    }
                }
            }
        }
        assert_eq!(n, 3 * (4 + 8 + 7));
    }

    /// (author: Deepak Buddha) A wrong round count, a raised round with 1
    /// value fewer, a wide round, an extra final, an overlapping or misaligned
    /// layout, an unfit plan and a degree-5 gate are refused by name before
    /// any event. The plan byte is bound: the same resolved plan under another
    /// byte moves every challenge, so sigma and every atom claim are refused.
    #[test]
    fn shape_layout_and_statement_refusals() {
        let f = &forms()[1];
        let run = honest(f, 8, MaskPlan::Auto, 0x5A9E).unwrap();
        let root = root_of(&run.cells);
        let fresh = chain(&root).digest();
        let mut n = 0;
        let mut refuse = |st: &ZcStatement, pf: &ZcProof, name: &str| {
            let mut ch = chain(&root);
            let e = verify_deg5_zc(&mut ch, st, pf).unwrap_err();
            assert!(e.why.starts_with(name), "{}", e.why);
            assert_eq!(ch.digest(), fresh, "no event before the refusal: {}", e.why);
            n += 1;
        };
        let t = run.plan.ts[0];
        let mut p = run.pf.clone();
        p.rounds.pop();
        refuse(&run.st, &p, NAME_ZC_SHAPE);
        let mut p = run.pf.clone();
        p.rounds[t].pop();
        refuse(&run.st, &p, NAME_ZC_SHAPE);
        let mut p = run.pf.clone();
        p.rounds[0].push(E::one());
        refuse(&run.st, &p, NAME_ZC_SHAPE);
        let mut p = run.pf.clone();
        p.finals.push(E::one());
        refuse(&run.st, &p, NAME_ZC_SHAPE);
        let mut st = run.st.clone();
        st.layout.homes[0] = st.layout.blocks[0];
        refuse(&st, &run.pf, NAME_ZC_LAYOUT);
        let mut st = run.st.clone();
        st.layout.blocks[1] += 16;
        refuse(&st, &run.pf, NAME_ZC_LAYOUT);
        let mut st = run.st.clone();
        st.layout.cols[1] = st.layout.cols[0];
        refuse(&st, &run.pf, NAME_ZC_LAYOUT);
        let mut st = run.st.clone();
        st.plan = MaskPlan::Last;
        refuse(&st, &run.pf, NAME_ZC_PLAN);
        let mut st = run.st.clone();
        st.gates[0] = st.gates[0].clone().term(E::one(), &[(0, 1), (1, 1), (2, 1), (3, 1), (4, 1)]);
        refuse(&st, &run.pf, NAME_ZC_GATE);
        assert_eq!(n, 9);
        let mut stag = run.st.clone();
        stag.plan = MaskPlan::Staggered;
        assert_eq!(stag.resolve().unwrap(), run.plan, "the same resolved plan");
        assert_eq!(verdict(&stag, &run.cells, &run.pf), Err(moved(f.nf)), "the plan byte is bound");
        let pf = prove_at(&run.cells, &stag, &run.cols, &run.masks, E::zero(), &mut noop());
        assert_eq!(verdict(&stag, &run.cells, &pf), Ok(1 + f.nf), "control");
    }

    /// (author: Deepak Buddha) ZK sanity: 2 honest runs on 1 witness and 1
    /// root with fresh masks share tau but differ in every wire value and in
    /// the transcript; no wire value is a clear `F_a(point)`, and each final
    /// is `F_a(point) + kappa m_a` with a nonzero pad. Zero masks put every
    /// clear `F_a(point)` on the wire (control).
    #[test]
    fn zero_knowledge_sanity_fresh_masks_move_every_wire_value_and_no_clear_atom_value_is_sent() {
        let f = &forms()[2];
        let k = 8;
        let st = ZcStatement::packed(ORACLE, k, f.nf, f.gates.clone(), MaskPlan::Auto).unwrap();
        let plan = st.resolve().unwrap();
        let cols = (f.wit)(k, &mut StdRng::seed_from_u64(0x2E40));
        let root = [0x5A; 32];
        let run = |masks: &ZcMasks| {
            let cells = oracle_cells(&st, &cols, masks).unwrap();
            let mut pch = chain(&root);
            let pf = prove_deg5_zc(&mut pch, &st, &cols, masks).unwrap();
            let out = verify_deg5_zc(&mut chain(&root), &st, &pf).unwrap();
            let held = check_closings(&Opened { oracle: ORACLE, cells: &cells }, &out);
            (pf, out, pch.digest(), held)
        };
        let clear_on_wire = |pf: &ZcProof, out: &ZcOut| -> usize {
            let clear: Vec<E> = cols.iter().map(|c| mle(c, &out.point)).collect();
            std::iter::once(&pf.mu_t).chain(pf.rounds.iter().flatten()).chain(&pf.finals).filter(|w| clear.contains(*w)).count()
        };
        let (m1, m2) = (masks_of(&plan, f.nf, 1), masks_of(&plan, f.nf, 2));
        let (p1, o1, d1, h1) = run(&m1);
        let (p2, o2, d2, h2) = run(&m2);
        assert_eq!((h1, h2), (Ok(1 + f.nf), Ok(1 + f.nf)));
        assert_eq!(o1.tau, o2.tau, "1 root, 1 tau: only the masks differ");
        assert_ne!(d1, d2, "distinct transcripts");
        assert_ne!(p1.mu_t, p2.mu_t);
        assert!(p1.rounds.iter().flatten().zip(p2.rounds.iter().flatten()).all(|(a, b)| a != b), "every round value moves");
        assert!(p1.finals.iter().zip(&p2.finals).all(|(a, b)| a != b), "every final moves");
        let wire = 1 + plan.degs.iter().sum::<usize>() + f.nf;
        for (pf, out, m) in [(&p1, &o1, &m1), (&p2, &o2, &m2)] {
            assert_eq!(clear_on_wire(pf, out), 0, "no clear F_a(point) on the wire");
            for a in 0..f.nf {
                let pad = pf.finals[a] - mle(&cols[a], &out.point);
                assert_eq!(pad, out.kappas[plan.group_of[a]] * home_value(&m.homes[a]));
                assert!(!pad.is_zero());
            }
        }
        let zero = ZcMasks::from_fn(&plan, f.nf, B::zero).unwrap();
        let (p0, o0, _, h0) = run(&zero);
        assert_eq!(h0, Ok(1 + f.nf));
        assert_eq!(clear_on_wire(&p0, &o0), f.nf, "control: unmasked finals are the clear values");
        println!("[deg5_zc] ZK sanity: {wire} wire values per run, 0 clear atom values; zero-mask control leaks {}", f.nf);
    }

    /// The twin's pinned `st.encode()` of the k = 10 Auto statements of [`forms`].
    const STMT10: [&str; 3] = [
        concat!(
            "0a0000000000000001000000000000000000000000000000010000000000000002000000000000000100000000000000",
            "0000000000000000000000000000000001000000000000000000000000000000010000000000000000000000ffffffff",
            "000000000000000000000000000000000100000000000000000000000000000002000000000000000100000000000000",
            "010000000000000000000000000000000a00000000000000000400000000000010040000000000002004000000000000",
            "300400000000000040040000000000005004000000000000600400000000000070040000000000008004000000000000",
            "a0040000000000000100000000000000c004000000000000",
        ),
        concat!(
            "0a0000000000000005000000000000000000000000000000010000000000000002000000000000000100000000000000",
            "000000000000000000000000000000000400000000000000000000000000000001000000000000000100000000000000",
            "0100000000000000020000000000000001000000000000000300000000000000010000000000000000000000ffffffff",
            "000000000000000000000000000000000100000000000000040000000000000001000000000000000100000000000000",
            "0500000000000000000000000000000000040000000000000008000000000000000c0000000000000010000000000000",
            "0a0000000000000000140000000000002014000000000000401400000000000060140000000000008014000000000000",
            "a014000000000000c014000000000000e014000000000000001500000000000020150000000000000500000000000000",
            "4015000000000000441500000000000048150000000000004c150000000000005015000000000000",
        ),
        concat!(
            "0a0000000000000007000000000000000000000000000000030000000000000002000000000000000100000000000000",
            "0000000000000000000000000000000001000000000000000000000000000000010000000000000000000000ffffffff",
            "000000000000000000000000000000000100000000000000000000000000000002000000000000000300000000000000",
            "010000000000000000000000000000000000000000000000020000000000000001000000000000000100000000000000",
            "020000000000000001000000000000000100000000000000000000000000000000000000000000000100000000000000",
            "0300000000000000010000000000000000000000ffffffff000000000000000000000000000000000100000000000000",
            "040000000000000001000000000000000200000000000000010000000000000000000000000000000000000000000000",
            "0200000000000000050000000000000001000000000000000600000000000000010000000000000000000000ffffffff",
            "000000000000000000000000000000000200000000000000050000000000000002000000000000000600000000000000",
            "010000000000000001000000000000000700000000000000000000000000000000040000000000000008000000000000",
            "000c0000000000000010000000000000001400000000000000180000000000000a00000000000000001c000000000000",
            "201c000000000000401c000000000000601c000000000000801c000000000000a01c000000000000c01c000000000000",
            "e01c000000000000001d000000000000201d0000000000000700000000000000401d000000000000441d000000000000",
            "481d0000000000004c1d000000000000501d000000000000541d000000000000581d000000000000",
        ),
    ];

    /// (author: Deepak Buddha) The uniform statements encode byte for byte as
    /// the twin's pinned rows (k = 10, Auto). A selector appends the
    /// extension after those bytes; the per-atom form of the same layout
    /// resolves and encodes apart.
    #[test]
    fn uniform_statements_encode_as_the_pinned_twin_rows_and_extensions_append() {
        for (fi, f) in forms().iter().enumerate() {
            let st = ZcStatement::packed(ORACLE, 10, f.nf, f.gates.clone(), MaskPlan::Auto).unwrap();
            let base = st.encode();
            assert!(!st.extended());
            assert_eq!(hex(&base), STMT10[fi], "{}", f.name);
            let mut sel = st.clone();
            sel.gates[0].sel = Some(Selector::Prefix(1000));
            let ext = sel.encode();
            assert_eq!(ext[..base.len()], base[..], "{}", f.name);
            assert_eq!(ext[base.len()..base.len() + 8], ZC_EXT.to_le_bytes(), "{}", f.name);
            let mut per = st.clone();
            per.layout.atoms = per.layout.atom_specs(10);
            per.layout.cols.clear();
            assert_eq!(per.resolve().map(|p| p.degs), Ok(st.resolve().unwrap().degs), "{}", f.name);
            assert_ne!(per.encode(), base, "{}", f.name);
        }
    }

    /// (author: Deepak Buddha) An exponent past the gate degree, `u32::MAX`
    /// among them, is refused by name before any event; degrees saturate,
    /// so 2 exponents of `2^31` do not wrap to a total of 0.
    #[test]
    fn an_exponent_past_the_gate_degree_is_refused_by_name_before_any_event() {
        let one = E::one();
        let huge = Gate::new().term(one, &[(0, u32::MAX), (1, 1)]);
        let wraps = Gate::new().term(one, &[(0, 1 << 31), (1, 1 << 31)]);
        let five = Gate::new().term(one, &[(0, 5)]);
        assert_eq!((huge.degree(), wraps.degree(), five.degree()), (u32::MAX, u32::MAX, 5));
        let f = &forms()[1];
        let run = honest(f, 8, MaskPlan::Auto, 0x0E7F).unwrap();
        let root = root_of(&run.cells);
        let fresh = chain(&root).digest();
        let mut n = 0;
        for g in [huge, wraps, five] {
            let e = resolve_plan(8, 2, std::slice::from_ref(&g), MaskPlan::Auto).unwrap_err();
            assert!(e.starts_with(NAME_ZC_GATE) && e.contains("power (0, "), "{e}");
            let e = mask_plan(std::slice::from_ref(&g), 8, 2, MaskPlan::Auto).unwrap_err();
            assert!(e.starts_with(NAME_ZC_PLAN), "{e}");
            let mut st = run.st.clone();
            st.gates[0] = g;
            let mut ch = chain(&root);
            let e = verify_deg5_zc(&mut ch, &st, &run.pf).unwrap_err();
            assert!(e.why.starts_with(NAME_ZC_GATE) && e.why.contains("power (0, "), "{}", e.why);
            assert_eq!((e.site, ch.digest()), (V4Site::Shape, fresh), "no event before the refusal");
            assert!(prove_deg5_zc(&mut chain(&root), &st, &run.cols, &run.masks).unwrap_err().starts_with(NAME_ZC_GATE));
            n += 1;
        }
        assert_eq!(n, 3);
        let stray = mask_plan(&[Gate::bit(9)], 8, 2, MaskPlan::Last).map(|z| z.degs);
        assert_eq!(stray, Ok(vec![3; 8]), "an atom past nf in an unchecked gate does not index the plan");
        assert_eq!(verdict(&run.st, &run.cells, &run.pf), Ok(1 + f.nf), "control");
    }

    /// (author: Deepak Buddha) A 0 `eps` or `alpha` is refused by name at the
    /// D-s weight site; a nonzero one passes.
    #[test]
    fn a_zero_eps_or_alpha_is_refused_by_name() {
        for what in ["eps", "alpha"] {
            site::clear_reject();
            let e = live(what, E::zero()).unwrap_err();
            assert_eq!((e.site, e.why), (V4Site::Input, format!("{NAME_ZC_ZERO}: {what}")));
            assert_eq!(site::last_reject(), Some(Site::DsWeight));
            assert_eq!(live(what, E::one()), Ok(()));
        }
    }

    /// (author: Deepak Buddha) Each selector weight equals its sum over the
    /// cube, `sum_x eq(p, x) eq(tau, x) sel(x)`; the full prefix gives
    /// `eq(tau, p)`, an interval and its complement sum to it, and `[0, n)`
    /// weighs as the prefix `n`; a selector off its form is refused by name.
    #[test]
    fn selector_weights_equal_their_sum_over_the_cube() {
        let mut r = StdRng::seed_from_u64(0x5E1);
        let mut n = 0;
        for k in [2usize, 5, 8] {
            let rows = 1u64 << k;
            let tau: Vec<E> = (0..k).map(|_| E::rand(&mut r)).collect();
            let p: Vec<E> = (0..k).map(|_| E::rand(&mut r)).collect();
            let (et, ep) = (eq_table(&tau), eq_table(&p));
            let brute = |v: &[E]| (0..rows as usize).fold(E::zero(), |s, x| s + ep[x] * et[x] * v[x]);
            let mut sels = vec![Selector::Table((0..rows).map(|_| E::rand(&mut r)).collect())];
            sels.extend([1, 2, rows / 2 + 1, rows - 1, rows, 0x9E37 % rows + 1].map(Selector::Prefix));
            let ends = [(0, 1), (1, rows), (rows / 4, rows / 2 + 1), (rows - 1, rows), (0x51 % rows, rows), (0, rows)];
            for (i, &(lo, hi)) in ends.iter().enumerate() {
                sels.push(Selector::Interval { lo, hi, complement: false });
                if i + 1 < ends.len() {
                    sels.push(Selector::Interval { lo, hi, complement: true });
                }
                let (w, c) = (Selector::Interval { lo, hi, complement: false }, Selector::Interval { lo, hi, complement: true });
                assert_eq!(w.weight(&tau, &p) + c.weight(&tau, &p), eq_eval(&tau, &p), "k {k} [{lo}, {hi})");
                assert_eq!((0..rows).filter(|&x| w.keeps(x) != c.keeps(x)).count() as u64, rows);
            }
            for s in &sels {
                assert_eq!(s.check(k), Ok(()));
                assert_eq!(s.weight(&tau, &p), brute(&s.values(k)), "k {k} {s:?}");
                n += 1;
            }
            assert_eq!(Selector::Prefix(rows).weight(&tau, &p), eq_eval(&tau, &p));
            let iv = Selector::Interval { lo: 0, hi: rows / 2 + 1, complement: false };
            assert_eq!(iv.weight(&tau, &p), Selector::Prefix(rows / 2 + 1).weight(&tau, &p));
        }
        assert_eq!(n, 3 * (7 + 11));
        let iv = |lo, hi, complement| Selector::Interval { lo, hi, complement };
        let bad = [
            Selector::Prefix(0),
            Selector::Prefix(17),
            Selector::Table(vec![E::one(); 15]),
            Selector::Table(vec![E::zero(); 16]),
            iv(3, 3, false),
            iv(5, 4, false),
            iv(0, 17, false),
            iv(0, 16, true),
        ];
        for s in bad {
            assert!(s.check(4).unwrap_err().starts_with(NAME_ZC_GATE), "{s:?}");
        }
    }

    /// (author: Deepak Buddha) The T6 forms: atoms on 4 data oracles, 2 of
    /// them scalars read on every row (`lr`, `b`); `y = lr x + b` under a
    /// prefix selector (the padding rows past `n` hold garbage), a bit gate,
    /// and `z = x^2` under a table selector. Honest runs verify and every
    /// claim closes on its own oracle. A gate stripped of its selector is
    /// refused at sigma; a violation on a kept row is refused at sigma, one
    /// on a dropped row is not. A 1-bit scalar forgery (rows made with
    /// `lr ^ 1` against the committed `lr`, or a committed `b ^ 1`) is
    /// refused at that scalar's claim alone. Atom specs and selectors are
    /// bound, and their off forms are refused by name before any event.
    #[test]
    fn multi_oracle_atoms_scalars_and_selectors_verify_and_a_one_bit_scalar_forgery_is_refused() {
        const OX: u32 = 2;
        const OY: u32 = 3;
        const OLR: u32 = 5;
        const OB: u32 = 6;
        let (one, neg) = (E::one(), -E::one());
        let flip = |v: B| B::from(canon(v) ^ 1);
        let mut n = 0;
        for k in [6usize, 8] {
            let rows = 1usize << k;
            let valid = rows as u64 - 5;
            let mut r = StdRng::seed_from_u64(0x7E60 + k as u64);
            let table: Vec<E> = (0..rows).map(|_| lift(B::from(r.next_u64() & 1))).collect();
            let atoms = vec![
                AtomSpec::column(OX, 0, k),
                AtomSpec::column(OY, 0, k),
                AtomSpec::scalar(OLR, 3),
                AtomSpec::scalar(OB, 0),
                AtomSpec::column(OX, rows as u64, k),
                AtomSpec::column(OY, rows as u64, k),
            ];
            let gates = vec![
                Gate::new().term(one, &[(1, 1)]).term(neg, &[(2, 1), (0, 1)]).term(neg, &[(3, 1)]).select(Selector::Prefix(valid)),
                Gate::bit(4),
                Gate::new().term(one, &[(5, 1)]).term(neg, &[(0, 2)]).select(Selector::Table(table.clone())),
            ];
            let st = ZcStatement::with_atoms(ORACLE, 0, k, atoms, gates, MaskPlan::Auto).unwrap();
            let plan = st.resolve().unwrap();
            let want: Vec<usize> = (0..k).map(|j| if j == k - 1 { 5 } else { 3 }).collect();
            assert_eq!(plan.degs, want, "selectors and scalars leave the round degrees");
            let wit = |lr: B, b: B, seed: u64| -> Vec<Vec<B>> {
                let r = &mut StdRng::seed_from_u64(seed);
                let x = rand_col(rows, r);
                let y = (0..rows).map(|i| if (i as u64) < valid { lr * x[i] + b } else { B::rand(r) }).collect();
                let s = bit_col(rows, r);
                let z = (0..rows).map(|i| if table[i].is_one() { x[i] * x[i] } else { B::rand(r) }).collect();
                vec![x, y, vec![lr], vec![b], s, z]
            };
            let (lr, b) = (B::from(r.next_u64() >> 8), B::from(r.next_u64() >> 8));
            let seed = r.next_u64();
            let cols = wit(lr, b, seed);
            let masks = masks_of(&plan, 6, seed ^ 0x6D61_736B);
            let cells = oracle_cell_map(&st, &cols, &masks).unwrap();
            assert_eq!(cells.iter().map(|e| e.0).collect::<Vec<_>>(), vec![ORACLE, OX, OY, OLR, OB]);
            let root = root_of_map(&cells);
            let mut pch = chain(&root);
            let pf = prove_deg5_zc(&mut pch, &st, &cols, &masks).unwrap();
            let mut vch = chain(&root);
            let out = verify_deg5_zc(&mut vch, &st, &pf).unwrap_or_else(|e| panic!("k {k}: {}", e.why));
            assert_eq!(vch.digest(), pch.digest(), "k {k}: chains in lockstep");
            assert_eq!(check_closings(&OpenedAll { oracles: &cells }, &out), Ok(7), "k {k}");
            assert!(out.sigma_claim.terms.iter().all(|t| t.oracle == ORACLE));
            for (a, (c, s)) in out.atom_claims.iter().zip(st.layout.atom_specs(k)).enumerate() {
                let data: Vec<&LinTerm<E>> = c.terms.iter().filter(|t| t.oracle != ORACLE).collect();
                assert_eq!(data.len(), 1, "k {k} atom {a}");
                let d = data[0];
                assert_eq!((d.oracle, d.offset, d.log_size, d.point.len()), (s.oracle, s.offset, s.log_size, s.log_size as usize), "k {k} atom {a}");
                assert!(c.terms.iter().any(|t| t.oracle == ORACLE && t.offset == st.layout.homes[a]), "k {k} atom {a}: home");
                let clear = if s.log_size == 0 { lift(cols[a][0]) } else { mle(&cols[a], &out.point) };
                assert_ne!(c.value, clear, "k {k} atom {a}: masked");
            }
            n += 1;
            for g in [0usize, 2] {
                let mut bare = st.clone();
                bare.gates[g].sel = None;
                let pf = prove_map(&cells, &bare, &cols, &masks);
                assert_eq!(verdict_map(&bare, &cells, &pf), Err(sig()), "k {k}: gate {g} with no selector");
                n += 1;
            }
            let on = (0..rows).find(|&i| table[i].is_one()).unwrap();
            let off = (0..rows).find(|&i| table[i].is_zero()).unwrap();
            for (atom, row, kept) in [(1usize, valid as usize - 1, true), (5, on, true), (1, valid as usize, false), (5, off, false)] {
                let mut bad = cols.clone();
                bad[atom][row] += B::one();
                let cells = oracle_cell_map(&st, &bad, &masks).unwrap();
                let pf = prove_map(&cells, &st, &bad, &masks);
                let want = if kept { Err(sig()) } else { Ok(7) };
                assert_eq!(verdict_map(&st, &cells, &pf), want, "k {k}: atom {atom} row {row}");
                n += 1;
            }
            let forged = wit(flip(lr), b, seed);
            let mut cells_lr = oracle_cell_map(&st, &forged, &masks).unwrap();
            let pf_lr = prove_map(&cells_lr, &st, &forged, &masks);
            assert_eq!(verdict_map(&st, &cells_lr, &pf_lr), Ok(7), "k {k}: control, lr ^ 1 committed");
            set_cell(&mut cells_lr, OLR, 3, lr);
            let pf_lr = prove_map(&cells_lr, &st, &forged, &masks);
            assert_eq!(verdict_map(&st, &cells_lr, &pf_lr), Err(format!("{NAME_ZC_CLOSE}: atom 2")), "k {k}: rows of lr ^ 1");
            let mut cells_b = cells.clone();
            set_cell(&mut cells_b, OB, 0, flip(b));
            let pf_b = prove_map(&cells_b, &st, &cols, &masks);
            assert_eq!(verdict_map(&st, &cells_b, &pf_b), Err(format!("{NAME_ZC_CLOSE}: atom 3")), "k {k}: committed b ^ 1");
            n += 3;
            let mut bound = Vec::new();
            let mut t = st.clone();
            t.layout.atoms[2].offset ^= 1;
            bound.push(t);
            let mut t = st.clone();
            t.layout.atoms[0].oracle = 7;
            bound.push(t);
            let mut t = st.clone();
            t.gates[0].sel = Some(Selector::Prefix(valid - 1));
            bound.push(t);
            let mut t = st.clone();
            t.layout.atoms[0].log_size = 3;
            bound.push(t);
            for t in &bound {
                assert_eq!(verdict_map(t, &cells, &pf), Err(moved(6)), "k {k}: bound");
                n += 1;
            }
            let fresh = chain(&root).digest();
            let mut off_form: Vec<(ZcStatement, &str)> = Vec::new();
            let mut t = st.clone();
            t.layout.atoms[0].log_size = k as u32 + 1;
            off_form.push((t, NAME_ZC_LAYOUT));
            let mut t = st.clone();
            t.layout.cols = vec![0];
            off_form.push((t, NAME_ZC_LAYOUT));
            let mut t = st.clone();
            t.layout.atoms.pop();
            off_form.push((t, NAME_ZC_LAYOUT));
            let mut t = st.clone();
            t.layout.atoms[4].offset = 0;
            off_form.push((t, NAME_ZC_LAYOUT));
            let mut t = st.clone();
            t.layout.atoms[2] = AtomSpec::scalar(ORACLE, t.layout.blocks[0]);
            off_form.push((t, NAME_ZC_LAYOUT));
            let mut t = st.clone();
            t.layout.atoms[1].offset = 1;
            off_form.push((t, NAME_ZC_LAYOUT));
            let mut t = st.clone();
            t.gates[0].sel = Some(Selector::Prefix(0));
            off_form.push((t, NAME_ZC_GATE));
            let mut t = st.clone();
            t.gates[2].sel = Some(Selector::Table(vec![one; rows - 1]));
            off_form.push((t, NAME_ZC_GATE));
            for (t, name) in &off_form {
                let mut ch = chain(&root);
                let e = verify_deg5_zc(&mut ch, t, &pf).unwrap_err();
                assert!(e.why.starts_with(*name), "k {k}: {}", e.why);
                assert_eq!(ch.digest(), fresh, "k {k}: no event before {}", e.why);
                n += 1;
            }
        }
        assert_eq!(n, 2 * (1 + 2 + 4 + 3 + 4 + 8));
        println!("[deg5_zc] multi-oracle: {n} checks, scalar and selector atoms closed on their own oracles");
    }

    /// `y = s x` with `s` a top slice of `m` bits: `x`, `y` columns on 2
    /// oracles, `s` on a third; the witness and the committed cells.
    fn tile_run(k: usize, m: u32, seed: u64) -> (ZcStatement, Vec<Vec<B>>, ZcMasks) {
        let (ox, oy, os) = (2u32, 3u32, 5u32);
        let atoms = vec![AtomSpec::column(ox, 0, k), AtomSpec::top_slice(os, 0, m), AtomSpec::column(oy, 0, k)];
        let gates = vec![Gate::new().term(E::one(), &[(2, 1)]).term(-E::one(), &[(1, 1), (0, 1)])];
        let st = ZcStatement::with_atoms(ORACLE, 0, k, atoms, gates, MaskPlan::Auto).unwrap();
        let r = &mut StdRng::seed_from_u64(seed);
        let x = rand_col(1 << k, r);
        let s = rand_col(1 << m, r);
        let y = (0..1usize << k).map(|i| s[i >> (k - m as usize)] * x[i]).collect();
        let masks = masks_of(&st.resolve().unwrap(), 3, seed ^ 0x6D61_736B);
        (st, vec![x, s, y], masks)
    }

    /// (author: Deepak Buddha) A top slice of `m` bits is read by the top row
    /// bits: 1 cell per tile of `2^(k - m)` rows, closed on its own oracle at
    /// `point[k - m ..]` with `log_size = m`, its MLE there the MLE of the
    /// expanded column at `point`. `m = 0` is the scalar form and `m = k` the
    /// column form. A 1-tile witness tamper is refused at sigma, a 1-tile
    /// committed-cell tamper at the slice's claim alone; a misaligned slice
    /// and `m > k` are refused by name.
    #[test]
    fn top_slice_atoms_close_at_the_top_point_and_a_one_tile_tamper_is_refused() {
        let os = 5u32;
        let mut n = 0;
        for k in [6usize, 8] {
            for m in [0u32, 1, 3, k as u32 - 1, k as u32] {
                let (st, cols, masks) = tile_run(k, m, 0x711E + 16 * k as u64 + u64::from(m));
                let cells = oracle_cell_map(&st, &cols, &masks).unwrap();
                let pf = prove_map(&cells, &st, &cols, &masks);
                let out = verify_deg5_zc(&mut chain(&root_of_map(&cells)), &st, &pf).unwrap_or_else(|e| panic!("k {k} m {m}: {}", e.why));
                assert_eq!(check_closings(&OpenedAll { oracles: &cells }, &out), Ok(4), "k {k} m {m}");
                let d = out.atom_claims[1].terms.iter().find(|t| t.oracle == os).unwrap();
                let top = &out.point[k - m as usize..];
                assert_eq!((d.offset, d.log_size, d.point.as_slice()), (0, m, top), "k {k} m {m}");
                let wide: Vec<B> = (0..1usize << k).map(|i| cols[1][i >> (k - m as usize)]).collect();
                assert_eq!(mle(&cols[1], top), mle(&wide, &out.point), "k {k} m {m}");
                n += 1;
                let all: Vec<usize> = (0..1usize << m).collect();
                let tiles = if m <= 3 { all } else { vec![0, 1, (1 << m) / 2 + 1, (1 << m) - 1] };
                for &t in &tiles {
                    let mut bad = cols.clone();
                    bad[1][t] += B::one();
                    let bc = oracle_cell_map(&st, &bad, &masks).unwrap();
                    let pf = prove_map(&bc, &st, &bad, &masks);
                    assert_eq!(verdict_map(&st, &bc, &pf), Err(sig()), "k {k} m {m}: witness tile {t}");
                    let mut cc = cells.clone();
                    set_cell(&mut cc, os, t, cols[1][t] + B::one());
                    let pf = prove_map(&cc, &st, &cols, &masks);
                    assert_eq!(verdict_map(&st, &cc, &pf), Err(format!("{NAME_ZC_CLOSE}: atom 1")), "k {k} m {m}: committed tile {t}");
                    n += 2;
                }
            }
            assert_eq!(AtomSpec::top_slice(os, 4, 0), AtomSpec::scalar(os, 4));
            assert_eq!(AtomSpec::top_slice(os, 0, k as u32), AtomSpec::column(os, 0, k));
            n += 2;
            let (st, _, _) = tile_run(k, 3, 1);
            for (off, m) in [(4u64, 3u32), (0, k as u32 + 1)] {
                let mut atoms = st.layout.atoms.clone();
                atoms[1] = AtomSpec::top_slice(os, off, m);
                let e = ZcStatement::with_atoms(ORACLE, 0, k, atoms, st.gates.clone(), MaskPlan::Auto).unwrap_err();
                assert!(e.starts_with(NAME_ZC_LAYOUT), "k {k} offset {off} m {m}: {e}");
                n += 1;
            }
        }
        assert_eq!(n, 2 * (5 + 2 * 19 + 4));
        println!("[deg5_zc] top slices: {n} checks, every 1-tile tamper refused");
    }

    /// The `kc2` encoding written out from the module doc, apart from the code.
    fn kc2_literal(st: &ZcStatement, plan: &ZcPlan, plan_word: u64) -> Vec<u8> {
        let mut w: Vec<u64> = Vec::new();
        let mut ids: Vec<[u8; 32]> = Vec::new();
        let mut gsel = Vec::new();
        for g in &st.gates {
            gsel.push(match &g.sel {
                None => 0xFFFF_FFFF,
                Some(s) => {
                    let mut d: Vec<u64> = vec![u64::from_le_bytes(*b"TVK2SLv1")];
                    match s {
                        Selector::Prefix(n) => d.extend([3, 0, *n, 0]),
                        Selector::Interval { lo, hi, complement } => d.extend([3, *lo, *hi, *complement as u64]),
                        Selector::Table(v) => {
                            d.extend([2, v.len() as u64]);
                            v.iter().for_each(|x| d.extend(x.coords().into_iter().map(canon)));
                        }
                    }
                    let bytes: Vec<u8> = d.iter().flat_map(|x| x.to_le_bytes()).collect();
                    let id = *blake3::hash(&bytes).as_bytes();
                    if !ids.contains(&id) {
                        ids.push(id);
                    }
                    ids.iter().position(|u| *u == id).unwrap() as u64
                }
            });
        }
        let nmono = st.gates.iter().map(|g| g.terms.len()).sum::<usize>() as u64;
        let nfac = st.gates.iter().flat_map(|g| g.terms.iter()).map(|m| m.pows.len()).sum::<usize>() as u64;
        w.extend([u64::from_le_bytes(*b"TVK2CZv1"), st.k as u64, st.nf as u64, plan_word]);
        w.extend([st.gates.len() as u64, nmono, nfac, ids.len() as u64]);
        for (g, s) in st.gates.iter().zip(gsel) {
            w.extend([s, g.terms.len() as u64]);
            for m in &g.terms {
                w.extend(m.coef.coords().into_iter().map(canon));
                w.push(m.pows.len() as u64);
                m.pows.iter().for_each(|&(a, e)| w.extend([a as u64, e as u64]));
            }
        }
        for (a, s) in st.layout.atoms.iter().enumerate() {
            w.extend([s.oracle as u64, s.offset, s.log_size as u64, plan.t_of(a) as u64]);
        }
        let mut o: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        ids.iter().for_each(|id| o.extend_from_slice(id));
        let mut tail = vec![st.layout.oracle as u64];
        tail.extend(&st.layout.blocks);
        tail.extend(&st.layout.homes);
        o.extend(tail.iter().flat_map(|x| x.to_le_bytes()));
        o
    }

    /// The `kc2` frame of [`kc2_statement`], hex: a known answer for the GPU twin.
    const KC2_FRAME_PIN: &str = concat!(
        "54564b32435a7631060000000000000004000000000000000400000000000000",
        "0800000000000000030000000000000001000000000000003f3c4c65b792c429",
        "52a8a1ea59964cf31ffbd4bf2bd887f51b8f80ddb8d87428"
    );

    /// `y = s x` with `s` a 2-bit top slice, under an interval; a bit gate
    /// under its complement and under the same interval; `y = s x` again
    /// under a table: 4 gates, 3 distinct selectors.
    fn kc2_statement() -> (ZcStatement, Vec<Vec<B>>, ZcMasks) {
        let (k, ox, oy, os) = (6usize, 2u32, 3u32, 5u32);
        let rows = 1usize << k;
        let r = &mut StdRng::seed_from_u64(0x4B43_3253);
        let table: Vec<E> = (0..rows).map(|_| lift(B::from(r.next_u64() & 1))).collect();
        let atoms =
            vec![AtomSpec::column(ox, 0, k), AtomSpec::top_slice(os, 0, 2), AtomSpec::column(oy, 0, k), AtomSpec::column(ox, rows as u64, k)];
        let ys = |g: Gate| g.term(E::one(), &[(2, 1)]).term(-E::one(), &[(1, 1), (0, 1)]);
        let inner = Selector::Interval { lo: 8, hi: 40, complement: false };
        let gates = vec![
            ys(Gate::new()).select(inner.clone()),
            Gate::bit(3).select(Selector::Interval { lo: 8, hi: 40, complement: true }),
            Gate::bit(3).select(inner),
            ys(Gate::new()).select(Selector::Table(table)),
        ];
        let st = ZcStatement::with_atoms(ORACLE, 0, k, atoms, gates, MaskPlan::Auto).unwrap().kc2();
        let x = rand_col(rows, r);
        let s = rand_col(4, r);
        let y = (0..rows).map(|i| s[i >> (k - 2)] * x[i]).collect();
        let masks = masks_of(&st.resolve().unwrap(), 4, 0x6D61_736B);
        (st, vec![x, s, y, bit_col(rows, r)], masks)
    }

    /// (author: Deepak Buddha) The `kc2` frame is 88 bytes: the 7 words of
    /// the module doc and `BLAKE3` of the encoding, which a literal encoder
    /// of the module doc reproduces. Repeated selectors share 1 id; a prefix
    /// `n` and the interval `[0, n)` give 1 frame. A `kc2` proof verifies; a
    /// full-mode proof is refused under the `kc2` statement and back; each
    /// change of an interval end, a complement, a table cell, top bits or an
    /// atom offset moves every claim.
    #[test]
    fn kc2_frame_binds_the_statement_in_88_bytes() {
        let (st, cols, masks) = kc2_statement();
        let plan = st.resolve().unwrap();
        let mut n = 0;
        let enc = st.kc2_encode(&plan);
        assert_eq!(enc, kc2_literal(&st, &plan, 1), "the literal encoder");
        let f = st.kc2_frame(&plan);
        let word = |i: usize| u64::from_le_bytes(f[8 * i..8 * i + 8].try_into().unwrap());
        assert_eq!((0..7).map(word).collect::<Vec<_>>(), vec![KC2_MAGIC, 6, 4, 4, 8, 3, 1]);
        assert_eq!(&f[56..], blake3::hash(&enc).as_bytes());
        assert_eq!(st.kc2_selectors().0, vec![0, 1, 0, 2]);
        println!("[deg5_zc] kc2 frame {}", hex(&f));
        if !KC2_FRAME_PIN.is_empty() {
            assert_eq!(hex(&f), KC2_FRAME_PIN, "the pinned frame");
            n += 1;
        }
        n += 4;
        let mut pre = st.clone();
        pre.gates[0].sel = Some(Selector::Prefix(40));
        let mut low = st.clone();
        low.gates[0].sel = Some(Selector::Interval { lo: 0, hi: 40, complement: false });
        assert_eq!(pre.kc2_frame(&plan), low.kc2_frame(&plan), "a prefix is its interval");
        assert_ne!(pre.encode(), low.encode(), "the full form keeps the kinds");
        n += 2;
        let cells = oracle_cell_map(&st, &cols, &masks).unwrap();
        let pf = prove_map(&cells, &st, &cols, &masks);
        assert_eq!(verdict_map(&st, &cells, &pf), Ok(5), "kc2 proof");
        let mut full = st.clone();
        full.bind = ZcBind::Full;
        let pf_full = prove_map(&cells, &full, &cols, &masks);
        assert_eq!(verdict_map(&full, &cells, &pf_full), Ok(5), "full proof");
        assert_eq!(verdict_map(&st, &cells, &pf_full), Err(moved(4)), "full proof, kc2 statement");
        assert_eq!(verdict_map(&full, &cells, &pf), Err(moved(4)), "kc2 proof, full statement");
        n += 4;
        let mut ch = chain(&root_of_map(&cells));
        ch.absorb(KC2_STMT, &f);
        let tau: Vec<E> = challenges(&mut ch, ZC_TAU, 6);
        let out = verify_deg5_zc(&mut chain(&root_of_map(&cells)), &st, &pf).unwrap();
        assert_eq!(out.tau, tau, "tau follows the 88 bytes under tv/kc2_stmt");
        n += 1;
        let mut bound = Vec::new();
        for (lo, hi, c) in [(9u64, 40u64, false), (8, 41, false), (8, 40, true)] {
            let mut t = st.clone();
            t.gates[0].sel = Some(Selector::Interval { lo, hi, complement: c });
            bound.push(t);
        }
        let mut t = st.clone();
        t.gates[1].sel = Some(Selector::Interval { lo: 8, hi: 40, complement: false });
        bound.push(t);
        let mut t = st.clone();
        if let Some(Selector::Table(v)) = &mut t.gates[3].sel {
            v[17] = E::one() - v[17];
        }
        bound.push(t);
        let mut t = st.clone();
        t.layout.atoms[1].log_size = 3;
        bound.push(t);
        let mut t = st.clone();
        t.layout.atoms[3].offset = 128;
        bound.push(t);
        for t in &bound {
            assert_ne!(t.kc2_frame(&plan), f);
            assert_eq!(verdict_map(t, &cells, &pf), Err(moved(4)), "bound: {:?}", t.layout.atoms);
            n += 1;
        }
        assert_eq!(n, 11 + 7 + usize::from(!KC2_FRAME_PIN.is_empty()));
        println!("[deg5_zc] kc2: {n} checks, frame of 88 bytes, {} byte encoding", enc.len());
    }
}
