//! A1B edge set: the multiplicity count (H18), the claim fold (H19) and the
//! fused messages (H17). The deltas leaf is `edges::a1b_deltas`. Oracles are
//! pin functions, never a hook: the count is `ExtTableIndex::new(&table)` with
//! `multiplicities_into_at(2n, folded_leaf(..))` per side
//! (`src/committed_wide_exp.rs:445-460`); the fold is
//! `eval_base_at_ext_points`; the messages are `fused_col_message` and
//! `fused_sm_message`. A twin may return the host body (outer `None`) at any
//! time; if it returns a value it must equal the pin. When the merged table has
//! a duplicate row (`must_fall_back`) the twin must return the host body.
#![allow(dead_code)]
use super::*;
use crate::wide_exp::WideExpConfig;
use std::sync::OnceLock;
use zkml_reduction::committed_wide_exp::{hi_bits, merged_table, rho_span_bits, TabExp};

// ---- the wide-exp table ----

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cfg {
    /// `committed_wide_exp::tests::CFG` (`src/committed_wide_exp/tests.rs:22`), `n_dim_vars = 0`.
    Small,
    /// `attn_exp_cfg(6)`, `n_dim_vars = 6`: the deployed table (`2^live_bits` rows), box only.
    Deployed,
}
static SMALL: OnceLock<TabExp> = OnceLock::new();
static DEPLOYED: OnceLock<TabExp> = OnceLock::new();
impl Cfg {
    pub fn cfg(self) -> WideExpConfig {
        match self {
            Cfg::Small => WideExpConfig { digit_bits: 4, num_digits: 4, frac_bits: 6, out_frac_bits: 8 },
            Cfg::Deployed => zkml_reduction::stark::layer_ext::attn_exp_cfg(6),
        }
    }
    pub fn n_dim_vars(self) -> usize {
        match self {
            Cfg::Small => 0,
            Cfg::Deployed => 6,
        }
    }
    pub fn tab(self) -> &'static TabExp {
        let (cell, c) = match self {
            Cfg::Small => (&SMALL, self.cfg()),
            Cfg::Deployed => (&DEPLOYED, self.cfg()),
        };
        cell.get_or_init(|| TabExp::new(c).expect("an admissible wide-exp config"))
    }
    pub fn span(self) -> u32 {
        rho_span_bits(self.n_dim_vars(), self.cfg().frac_bits)
    }
    /// Bits of the high (range) position.
    pub fn hib(self) -> u32 {
        hi_bits(self.tab().live_bits, self.span()).expect("a second position")
    }
    /// Rows of the merged table: `2^live_bits` pair rows, then `2^hib` range rows.
    pub fn table_len(self) -> usize {
        (1usize << self.tab().live_bits) + (1usize << self.hib())
    }
}

// ---- multiplicity (H18) ----

/// Position of a leaf's `lo` (a pair row `v`) or `hi` (a range row `u`). `AtLen` is the first value
/// outside the position range; `Pm1` is `p - 1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pos {
    Zero,
    One,
    /// `2^live_bits - 1` for `lo`, `2^hib - 1` for `hi`.
    Last,
    /// `i mod len`: every row hit (n a multiple of len: equally often).
    Cycle,
    Const(u64),
    Rand,
    AtLen,
    Pm1,
    /// Causal block: even `i` give `Zero` (masked residual) and odd `i` give `Rand`; for `hi` even
    /// `i` give the mask offset `2^(span - live_bits)`.
    Masked,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum T0 {
    /// `t0 = t[lo]` (0 when `lo` is out of range).
    Valid,
    /// `t0 = t[lo] + 1` at every position.
    Wrong,
    /// `t0` wrong at this index only (taken mod n).
    WrongAt(usize),
}

/// One side `(lo, t0, hi)` of equal length `n`; the twin counts `2n` leaves of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SideSpec {
    pub n: usize,
    pub lo: Pos,
    pub hi: Pos,
    pub t0: T0,
    pub seed: u64,
}

fn pos_value(p: Pos, i: usize, len: u64, mask_hi: u64, is_hi: bool, r: &mut Sm64) -> u64 {
    match p {
        Pos::Zero => 0,
        Pos::One => 1,
        Pos::Last => len - 1,
        Pos::Cycle => (i as u64) % len,
        Pos::Const(v) => v,
        Pos::Rand => r.below(len),
        Pos::AtLen => len,
        Pos::Pm1 => P - 1,
        Pos::Masked => {
            let v = r.below(len);
            if i % 2 == 0 {
                if is_hi { mask_hi } else { 0 }
            } else {
                v
            }
        }
    }
}

impl SideSpec {
    /// The side `(lo, t0, hi)` as pin columns.
    pub fn build(&self, c: Cfg) -> (Vec<B>, Vec<B>, Vec<B>) {
        let tab = c.tab();
        let (len, hlen) = (1u64 << tab.live_bits, 1u64 << c.hib());
        let mask_hi = 1u64 << (c.span() - tab.live_bits);
        let mut r = Sm64(self.seed ^ (self.n as u64).wrapping_mul(0x9E37_79B9));
        let (mut lo, mut t0, mut hi) = (Vec::with_capacity(self.n), Vec::with_capacity(self.n), Vec::with_capacity(self.n));
        for i in 0..self.n {
            let l = pos_value(self.lo, i, len, mask_hi, false, &mut r);
            let h = pos_value(self.hi, i, hlen, mask_hi, true, &mut r);
            let t = if l < len { tab.t[l as usize] } else { 0 };
            let wrong = match self.t0 {
                T0::Valid => false,
                T0::Wrong => true,
                T0::WrongAt(k) => i == k % self.n,
            };
            lo.push(b_of(l));
            hi.push(b_of(h));
            t0.push(b_of(if wrong { (t + 1) % P } else { t }));
        }
        (lo, t0, hi)
    }
}

/// How `lambda` and `mu` are drawn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ch {
    Rand,
    /// `lambda.c1 = 0` (the twin's screen).
    LambdaC1Zero,
    /// `lambda = mu = 0`: every range row equals a pair row.
    BothZero,
    /// `mu.c1 = lambda.c1 * t[v]` and `mu.c0` such that range row 0 equals pair row `v`.
    PlantMu { v: u64 },
    /// `mu.c1 = 0`, `lambda` random.
    MuC1Zero,
    /// Both `(p-1, p-1)`.
    PMinus1,
}
impl Ch {
    pub fn draw(self, c: Cfg, seed: u64) -> (E, E) {
        let mut r = Sm64(seed ^ 0xC4A1);
        let (l, m) = (r.next_e(), r.next_e());
        let (l, m) = match self {
            Ch::Rand => (l, m),
            Ch::LambdaC1Zero => ([l[0], 0], m),
            Ch::BothZero => ([0, 0], [0, 0]),
            Ch::MuC1Zero => (l, [m[0], 0]),
            Ch::PMinus1 => ([P - 1, P - 1], [P - 1, P - 1]),
            Ch::PlantMu { v } => {
                let t = b_of(c.tab().t[v as usize]);
                let m1 = b_of(l[1]) * t;
                // range row 0 = pair row v
                let m0 = b_of(v) + b_of(l[0]) * t;
                (l, [raw_b(m0), raw_b(m1)])
            }
        };
        (e_of(l), e_of(m))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TableMod {
    None,
    /// `table[to] = table[from]`: a duplicate row the challenges did not make.
    DupRow { from: usize, to: usize },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MultCase {
    pub name: String,
    pub cfg: Cfg,
    pub ch: Ch,
    pub tmod: TableMod,
    /// The sides in the order the pin visits them: block 0 element, block 0 row, block 1 element, ...
    pub sides: Vec<SideSpec>,
    /// The pin returns `Some(m)` (every leaf is a table row) or `None`.
    pub pin_some: bool,
    pub seed: u64,
}

pub struct BuiltMult {
    pub table: Vec<E>,
    pub lambda: E,
    pub mu: E,
    pub sides: Vec<(Vec<B>, Vec<B>, Vec<B>)>,
}

impl MultCase {
    pub fn build(&self) -> BuiltMult {
        let (lambda, mu) = self.ch.draw(self.cfg, self.seed);
        let mut table = merged_table(self.cfg.tab(), self.cfg.hib(), lambda, mu);
        if let TableMod::DupRow { from, to } = self.tmod {
            table[to] = table[from];
        }
        let sides = self.sides.iter().map(|s| s.build(self.cfg)).collect();
        BuiltMult { table, lambda, mu, sides }
    }
    /// Leaves the twin counts: `2n` per side.
    pub fn leaves(&self) -> usize {
        self.sides.iter().map(|s| 2 * s.n).sum()
    }
    pub fn big(&self) -> bool {
        self.sides.iter().any(|s| super::big(s.n)) || self.cfg == Cfg::Deployed
    }
}

impl BuiltMult {
    /// The pin count (`src/committed_wide_exp.rs:445-460`), as an A1b-off body.
    pub fn pin_m(&self) -> Option<Vec<u64>> {
        use crate::logup_ftree::folded_leaf;
        let idx = zkml_reduction::committed_cast_logup::ExtTableIndex::new(&self.table);
        let mut m = vec![0u64; self.table.len()];
        for (lo, t0, hi) in &self.sides {
            idx.multiplicities_into_at(2 * lo.len(), folded_leaf(lo, t0, hi, self.lambda, self.mu), &mut m)?;
        }
        Some(m)
    }
    /// A repeated row in the table (the pin keeps the LAST position, so a direct position is wrong).
    pub fn has_dup(&self) -> bool {
        let mut seen = std::collections::HashSet::with_capacity(self.table.len());
        self.table.iter().any(|&e| !seen.insert(raw_e(e)))
    }
    /// The twin must return the host body (outer `None`) when the table has a duplicate row.
    pub fn must_fall_back(&self) -> bool {
        self.has_dup()
    }
}

fn side(n: usize, lo: Pos, hi: Pos, t0: T0, seed: u64) -> SideSpec {
    SideSpec { n, lo, hi, t0, seed }
}

fn mc(name: String, cfg: Cfg, ch: Ch, tmod: TableMod, sides: Vec<SideSpec>, pin_some: bool, seed: u64) -> MultCase {
    MultCase { name: format!("a1b/mult/{name}"), cfg, ch, tmod, sides, pin_some, seed }
}

/// The count cases on the small table.
pub fn mult_cases() -> Vec<MultCase> {
    let mut out = Vec::new();
    let s = SEEDS[0];
    // positions: 0, 1, 2^live_bits - 1, every row, random; hi likewise
    let pairs = [
        (Pos::Zero, Pos::Zero),
        (Pos::One, Pos::One),
        (Pos::Last, Pos::Last),
        (Pos::Cycle, Pos::Cycle),
        (Pos::Rand, Pos::Rand),
        (Pos::Const(7), Pos::Const(3)),
        (Pos::Masked, Pos::Masked),
    ];
    for (lo, hi) in pairs {
        for n in [1usize, 2, 3, 255, 256, 257, 4097] {
            let sd = side(n, lo, hi, T0::Valid, s);
            out.push(mc(format!("pos/{lo:?}/{hi:?}/n{n}"), Cfg::Small, Ch::Rand, TableMod::None, vec![sd], true, s));
        }
    }
    // count limits
    for n in [4097usize, (1 << 20) + 3] {
        let sd = side(n, Pos::Const(5), Pos::Const(2), T0::Valid, s);
        out.push(mc(format!("hot/n{n}"), Cfg::Small, Ch::Rand, TableMod::None, vec![sd], true, s));
    }
    out.push(mc(
        "hot/64sides_n65537".into(),
        Cfg::Small,
        Ch::Rand,
        TableMod::None,
        vec![side(65537, Pos::Last, Pos::Last, T0::Valid, s); 64],
        true,
        s,
    ));
    out.push(mc(
        "hot/lo_all_zero_hi_cycle".into(),
        Cfg::Small,
        Ch::Rand,
        TableMod::None,
        vec![side(1 << 12, Pos::Zero, Pos::Cycle, T0::Valid, s)],
        true,
        s,
    ));
    // every pair row once
    let lb = Cfg::Small.tab().live_bits;
    out.push(mc(
        "once/pair_rows".into(),
        Cfg::Small,
        Ch::Rand,
        TableMod::None,
        vec![side(1 << lb, Pos::Cycle, Pos::Cycle, T0::Valid, s)],
        true,
        s,
    ));
    // blocks of different n_vars, causal
    out.push(mc(
        "blocks/two_n_vars".into(),
        Cfg::Small,
        Ch::Rand,
        TableMod::None,
        vec![
            side(1 << 9, Pos::Rand, Pos::Rand, T0::Valid, s),
            side(1 << 3, Pos::Rand, Pos::Rand, T0::Valid, s ^ 1),
            side(1 << 12, Pos::Masked, Pos::Masked, T0::Valid, s ^ 2),
            side(1 << 5, Pos::Rand, Pos::Rand, T0::Valid, s ^ 3),
        ],
        true,
        s,
    ));
    // refusals (the pin gives None): out of position range, p - 1, wrong t0
    for (name, lo, hi, t0) in [
        ("lo_at_len", Pos::AtLen, Pos::Rand, T0::Valid),
        ("lo_pm1", Pos::Pm1, Pos::Rand, T0::Valid),
        ("hi_at_len", Pos::Rand, Pos::AtLen, T0::Valid),
        ("hi_pm1", Pos::Rand, Pos::Pm1, T0::Valid),
        ("t0_wrong_all", Pos::Rand, Pos::Rand, T0::Wrong),
        ("t0_wrong_first", Pos::Rand, Pos::Rand, T0::WrongAt(0)),
        ("t0_wrong_last", Pos::Rand, Pos::Rand, T0::WrongAt(usize::MAX)),
    ] {
        for n in [1usize, 2, 257] {
            let sd = side(n, lo, hi, t0, s);
            out.push(mc(format!("refuse/{name}/n{n}"), Cfg::Small, Ch::Rand, TableMod::None, vec![sd], false, s));
        }
    }
    // one bad leaf in a later side
    out.push(mc(
        "refuse/bad_in_second_side".into(),
        Cfg::Small,
        Ch::Rand,
        TableMod::None,
        vec![side(300, Pos::Rand, Pos::Rand, T0::Valid, s), side(300, Pos::Rand, Pos::AtLen, T0::Valid, s)],
        false,
        s,
    ));
    // challenge classes (duplicate rows or screens)
    for (name, ch, pin_some) in [
        ("lambda_c1_zero", Ch::LambdaC1Zero, true),
        ("both_zero", Ch::BothZero, true),
        ("mu_c1_zero", Ch::MuC1Zero, true),
        ("pm1", Ch::PMinus1, true),
        ("plant_v0", Ch::PlantMu { v: 0 }, true),
        ("plant_v1", Ch::PlantMu { v: 1 }, true),
        ("plant_last", Ch::PlantMu { v: (1 << lb) - 1 }, true),
    ] {
        for (lo, hi) in [(Pos::Rand, Pos::Rand), (Pos::Zero, Pos::Zero), (Pos::Cycle, Pos::Cycle)] {
            let sd = side(1 << 10, lo, hi, T0::Valid, s);
            out.push(mc(format!("ch/{name}/{lo:?}/{hi:?}"), Cfg::Small, ch, TableMod::None, vec![sd], pin_some, s));
        }
    }
    // duplicate row not made by the challenges
    let tl = Cfg::Small.table_len();
    // (name, from, to, lo, hi); the leaves avoid row `to`
    let dups = [
        ("pair_to_pair", 3usize, 9usize, 3u64, 5u64),
        ("first_to_last", 0, tl - 1, 0, 1),
        ("pair_to_range", 11, (1 << lb) + 5, 11, 2),
    ];
    for (name, from, to, l, h) in dups {
        let sd = side(1 << 10, Pos::Const(l), Pos::Const(h), T0::Valid, s);
        out.push(mc(
            format!("dup/{name}"),
            Cfg::Small,
            Ch::Rand,
            TableMod::DupRow { from, to },
            vec![sd],
            true,
            s,
        ));
    }
    out
}

/// Box only: the count limits at the large shapes and the deployed 2^25 table.
pub fn mult_big_cases() -> Vec<MultCase> {
    let s = SEEDS[0];
    let mut out = Vec::new();
    out.push(mc(
        "hot/n2p24p3".into(),
        Cfg::Small,
        Ch::Rand,
        TableMod::None,
        vec![side((1 << 24) + 3, Pos::Const(5), Pos::Const(2), T0::Valid, s)],
        true,
        s,
    ));
    // 2^30 leaves in one bucket: 24 GiB of columns
    out.push(mc(
        "hot/n2p30".into(),
        Cfg::Small,
        Ch::Rand,
        TableMod::None,
        vec![side(1 << 30, Pos::Const(5), Pos::Const(2), T0::Valid, s)],
        true,
        s,
    ));
    out.push(mc(
        "deployed/rand_2p18".into(),
        Cfg::Deployed,
        Ch::Rand,
        TableMod::None,
        vec![side(1 << 18, Pos::Rand, Pos::Rand, T0::Valid, s), side(1 << 7, Pos::Rand, Pos::Rand, T0::Valid, s ^ 1)],
        true,
        s,
    ));
    out.push(mc(
        "deployed/last_rows".into(),
        Cfg::Deployed,
        Ch::Rand,
        TableMod::None,
        vec![side(1 << 12, Pos::Last, Pos::Last, T0::Valid, s)],
        true,
        s,
    ));
    out.push(mc(
        "deployed/refuse_lo_at_len".into(),
        Cfg::Deployed,
        Ch::Rand,
        TableMod::None,
        vec![side(1 << 12, Pos::AtLen, Pos::Rand, T0::Valid, s)],
        false,
        s,
    ));
    out
}

// ---- claim fold (H19) ----

/// How a point coordinate is drawn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pt {
    /// Every coordinate 0 or 1 (a boolean point), from the seed.
    Boolean,
    /// `c1 = 0` everywhere (the base subfield).
    Base,
    Rand,
    /// The same point as the previous one (the first point is random).
    Repeat,
    AllZero,
    AllOne,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FoldCase {
    pub n: u32,
    /// Number of points.
    pub k: usize,
    pub pt: Pt,
    pub col: Fill,
    pub seed: u64,
}
impl FoldCase {
    pub fn name(&self) -> String {
        format!("a1b/fold/n{}/k{}/{:?}/{}", self.n, self.k, self.pt, fill_name(self.col))
    }
    /// The base column (`2^n` values).
    pub fn column(&self) -> Vec<B> {
        fill_b(self.col, 1usize << self.n, self.seed)
    }
    pub fn points(&self) -> Vec<Vec<E>> {
        let n = self.n as usize;
        let mut r = Sm64(self.seed ^ 0xF01D ^ (self.k as u64));
        let mut out: Vec<Vec<E>> = Vec::new();
        for j in 0..self.k {
            let pt: Vec<E> = match self.pt {
                Pt::Boolean => (0..n).map(|_| e_of([r.below(2), 0])).collect(),
                Pt::Base => (0..n).map(|_| e_of([r.next_b(), 0])).collect(),
                Pt::Rand => (0..n).map(|_| e_of(r.next_e())).collect(),
                Pt::Repeat => {
                    if j == 0 {
                        (0..n).map(|_| e_of(r.next_e())).collect()
                    } else {
                        out[j - 1].clone()
                    }
                }
                Pt::AllZero => vec![e_of([0, 0]); n],
                Pt::AllOne => vec![e_of([1, 0]); n],
            };
            out.push(pt);
        }
        out
    }
    /// The pin: `eval_base_at_ext_points` (`src/sumcheck_ext.rs:605`).
    pub fn pin(&self) -> Vec<E> {
        let col = self.column();
        let pts = self.points();
        let refs: Vec<&[E]> = pts.iter().map(|z| z.as_slice()).collect();
        crate::sumcheck_ext::eval_base_at_ext_points(&col, &refs)
    }
    pub fn big(&self) -> bool {
        super::big(1usize << self.n)
    }
}

pub fn fold_cases() -> Vec<FoldCase> {
    let mut out = Vec::new();
    for n in [0u32, 1, 2, 9, 10, 11, 17] {
        for k in [1usize, 7] {
            for pt in [Pt::Boolean, Pt::Base, Pt::Rand, Pt::Repeat, Pt::AllZero, Pt::AllOne] {
                if matches!(pt, Pt::Repeat) && k == 1 {
                    continue;
                }
                for col in [Fill::Rand, Fill::PMinus1] {
                    // n = 17: same path as n = 11, fewer classes
                    if n == 17 && !matches!(pt, Pt::Rand | Pt::Boolean) {
                        continue;
                    }
                    out.push(FoldCase { n, k, pt, col, seed: SEEDS[0] });
                }
            }
        }
    }
    // zero column, a single non-zero entry at each end, a Const edge value
    for n in [1u32, 10, 11] {
        for col in [Fill::Zero, Fill::OneAtFirst, Fill::OneAtLast, Fill::Const(1u64 << 63), Fill::Edges] {
            out.push(FoldCase { n, k: 7, pt: Pt::Rand, col, seed: SEEDS[1] });
        }
    }
    out
}

/// Box only: `n = 22` (the 2^22 element columns of a 1x2048 block).
pub fn fold_big_cases() -> Vec<FoldCase> {
    [1usize, 7]
        .iter()
        .map(|&k| FoldCase { n: 22, k, pt: Pt::Rand, col: Fill::Rand, seed: SEEDS[0] })
        .collect()
}

// ---- columns (H17) ----

/// One block's fused messages: 7 element columns of `2^(nrv+ncv)` and 3 limb columns of `2^nrv`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColsCase {
    pub n_row_vars: usize,
    pub n_col_vars: usize,
    /// The run is private (the limb columns grow to `sm_n_vars`).
    pub private: bool,
    /// `private && activations` (the element message grows to `fused_col_n_vars_at(.., true)`).
    pub hide_col: bool,
    pub col: Fill,
    pub seed: u64,
}
impl ColsCase {
    pub fn name(&self) -> String {
        format!(
            "a1b/cols/r{}c{}/priv{}/hide{}/{}",
            self.n_row_vars,
            self.n_col_vars,
            self.private as u8,
            self.hide_col as u8,
            fill_name(self.col)
        )
    }
    pub fn params(&self) -> zkml_reduction::committed_wide_exp::WexpParams {
        zkml_reduction::committed_wide_exp::WexpParams {
            n_row_vars: self.n_row_vars,
            n_col_vars: self.n_col_vars,
            mask: None,
            n_dim_vars: 0,
            cfg: Cfg::Small.cfg(),
        }
    }
    /// The committed width of the element message.
    pub fn cnv(&self) -> usize {
        zkml_reduction::committed_wide_exp::fused_col_n_vars_at(&self.params(), self.hide_col)
    }
    /// `sm_n_vars(n_row_vars, private)`: the zero-extended limb width.
    pub fn sm_nv(&self) -> usize {
        zkml_reduction::committed_wide_exp::sm_n_vars(self.n_row_vars, self.private)
    }
    /// The 7 element columns.
    pub fn cols(&self) -> Vec<Vec<B>> {
        let n = 1usize << (self.n_row_vars + self.n_col_vars);
        (0..zkml_reduction::committed_wide_exp::N_COLS)
            .map(|j| fill_b(self.col, n, self.seed ^ (j as u64) << 8))
            .collect()
    }
    /// The 3 limb columns.
    pub fn sm(&self) -> Vec<Vec<B>> {
        let n = 1usize << self.n_row_vars;
        (0..zkml_reduction::committed_wide_exp::N_SM_COLS)
            .map(|j| fill_b(self.col, n, self.seed ^ 0x5300 ^ (j as u64)))
            .collect()
    }
    /// The pin element message (before the caller's resize to `2^cnv`).
    pub fn pin_col_message(&self) -> Vec<B> {
        crate::committed_wide_exp::fused_col_message(&self.cols(), self.cnv())
    }
    /// The pin row message: 4 slots of `2^sm_nv`.
    pub fn pin_sm_message(&self) -> Vec<B> {
        crate::committed_wide_exp::fused_sm_message(&self.sm(), self.sm_nv())
    }
}

pub fn cols_cases() -> Vec<ColsCase> {
    let mut out = Vec::new();
    // narrow and wide splits
    for (nrv, ncv) in [(0usize, 1usize), (1, 0), (1, 1), (3, 4), (7, 10), (5, 12)] {
        for (private, hide_col) in [(false, false), (true, false), (true, true)] {
            for col in [Fill::Rand, Fill::PMinus1, Fill::Zero] {
                out.push(ColsCase { n_row_vars: nrv, n_col_vars: ncv, private, hide_col, col, seed: SEEDS[0] });
            }
        }
    }
    out
}

pub fn cols_big_cases() -> Vec<ColsCase> {
    vec![ColsCase { n_row_vars: 12, n_col_vars: 12, private: true, hide_col: true, col: Fill::Rand, seed: SEEDS[0] }]
}

// ---- all cases ----

#[derive(Clone, Debug, PartialEq)]
pub enum Kind {
    Mult(MultCase),
    Fold(FoldCase),
    Cols(ColsCase),
}
#[derive(Clone, Debug, PartialEq)]
pub struct Case {
    pub name: String,
    pub class: &'static str,
    pub kind: Kind,
}

pub fn cases() -> Vec<Case> {
    let mut out = Vec::new();
    for c in mult_cases() {
        out.push(Case { name: c.name.clone(), class: "mult", kind: Kind::Mult(c) });
    }
    for c in fold_cases() {
        out.push(Case { name: c.name(), class: "fold", kind: Kind::Fold(c) });
    }
    for c in cols_cases() {
        out.push(Case { name: c.name(), class: "cols", kind: Kind::Cols(c) });
    }
    out
}

pub fn big_cases() -> Vec<Case> {
    let mut out = Vec::new();
    for c in mult_big_cases() {
        out.push(Case { name: c.name.clone(), class: "mult", kind: Kind::Mult(c) });
    }
    for c in fold_big_cases() {
        out.push(Case { name: c.name(), class: "fold", kind: Kind::Fold(c) });
    }
    for c in cols_big_cases() {
        out.push(Case { name: c.name(), class: "cols", kind: Kind::Cols(c) });
    }
    out
}

#[cfg(test)]
mod selftest {
    use super::*;
    use ark_ff::Zero;

    #[test]
    fn non_empty_deterministic_unique() {
        let c = cases();
        assert!(c.len() > 250, "{}", c.len());
        assert_eq!(c, cases());
        let mut names: Vec<String> = c.iter().map(|x| x.name.clone()).collect();
        names.extend(big_cases().iter().map(|x| x.name.clone()));
        assert!(first_dup(&names).is_none(), "{:?}", first_dup(&names));
    }

    #[test]
    fn the_small_table_has_two_positions() {
        let c = Cfg::Small;
        eprintln!("A1B_SMALL live_bits {} hib {} span {} len {}", c.tab().live_bits, c.hib(), c.span(), c.table_len());
        assert!(c.tab().live_bits >= 2 && c.hib() >= 2);
        assert_eq!(c.table_len(), c.tab().t.len() + (1usize << c.hib()));
    }

    /// Direct positions (the rule of the twin): the model count for a case without a duplicate row.
    fn direct_m(b: &BuiltMult, c: &MultCase) -> Option<Vec<u64>> {
        let lb = c.cfg.tab().live_bits;
        let (len, hlen) = (1u64 << lb, 1u64 << c.cfg.hib());
        let mut m = vec![0u64; b.table.len()];
        for (lo, t0, hi) in &b.sides {
            for i in 0..lo.len() {
                let (l, h) = (raw_b(lo[i]), raw_b(hi[i]));
                if l >= len || h >= hlen || raw_b(t0[i]) != c.cfg.tab().t[l as usize] {
                    return None;
                }
                m[l as usize] += 1;
                m[(len + h) as usize] += 1;
            }
        }
        Some(m)
    }

    #[test]
    fn the_pin_count_is_as_each_class_says() {
        let (mut some, mut none, mut dups, mut fallback_pin_some) = (0, 0, 0, 0);
        for c in mult_cases() {
            let b = c.build();
            let pin = b.pin_m();
            assert_eq!(pin.is_some(), c.pin_some, "{}", c.name);
            let dup = b.has_dup();
            if dup {
                dups += 1;
            }
            match &pin {
                Some(m) => {
                    some += 1;
                    assert_eq!(m.iter().sum::<u64>(), c.leaves() as u64, "{}: sum", c.name);
                    if dup {
                        fallback_pin_some += 1;
                    } else {
                        // no duplicate: direct position = pin
                        assert_eq!(direct_m(&b, &c).as_ref(), Some(m), "{}: direct", c.name);
                    }
                }
                None => none += 1,
            }
        }
        eprintln!("A1B_MULT some {some} none {none} dup {dups} dup_and_pin_some {fallback_pin_some}");
        assert!(some > 70 && none >= 21);
        assert!(dups >= 15, "{dups}");
    }

    #[test]
    fn duplicate_classes_have_a_duplicate_and_a_wrong_direct_position() {
        for c in mult_cases() {
            let dup = matches!(c.ch, Ch::BothZero | Ch::PlantMu { .. }) || matches!(c.tmod, TableMod::DupRow { .. });
            let b = c.build();
            if dup {
                assert!(b.has_dup() && b.must_fall_back(), "{}", c.name);
            }
            if matches!(c.ch, Ch::Rand) && matches!(c.tmod, TableMod::None) {
                assert!(!b.has_dup(), "{}", c.name);
            }
        }
        // duplicate row: direct position != pin
        for nm in ["pair_to_pair", "first_to_last", "pair_to_range"] {
            let c = mult_cases().into_iter().find(|c| c.name == format!("a1b/mult/dup/{nm}")).expect("case");
            let b = c.build();
            let m = b.pin_m().expect("pin count");
            assert_ne!(direct_m(&b, &c).as_ref(), Some(&m), "{nm}");
        }
        // planted mu: the later range row wins
        let c = mult_cases().into_iter().find(|c| c.name == "a1b/mult/ch/plant_v1/Cycle/Cycle").expect("case");
        let b = c.build();
        let lb = c.cfg.tab().live_bits;
        assert_eq!(raw_e(b.table[1]), raw_e(b.table[1usize << lb]));
        let m = b.pin_m().expect("pin count");
        assert_eq!(m[1], 0);
        assert_ne!(direct_m(&b, &c).as_ref(), Some(&m));
    }

    #[test]
    fn hot_key_puts_every_count_in_one_bucket() {
        let c = mult_cases().into_iter().find(|c| c.name == "a1b/mult/hot/n4097").expect("case");
        let m = c.build().pin_m().expect("pin count");
        assert_eq!(*m.iter().max().expect("max"), 4097);
        assert_eq!(m.iter().filter(|&&x| x > 0).count(), 2);
        let c = mult_cases().into_iter().find(|c| c.name == "a1b/mult/hot/64sides_n65537").expect("case");
        let m = c.build().pin_m().expect("pin count");
        assert_eq!(*m.iter().max().expect("max"), 64 * 65537);
        let c = mult_cases().into_iter().find(|c| c.name == "a1b/mult/once/pair_rows").expect("case");
        let m = c.build().pin_m().expect("pin count");
        let lb = c.cfg.tab().live_bits;
        assert!(m[..1usize << lb].iter().all(|&x| x == 1));
    }

    /// Naive `sum_i eq(z, i) f[i]`, index bit j = z[j].
    fn naive(f: &[B], z: &[E]) -> E {
        let mut acc = E::zero();
        for (i, &x) in f.iter().enumerate() {
            let mut w = E::new(b_of(1), b_of(0));
            for (j, &zj) in z.iter().enumerate() {
                let one = E::new(b_of(1), b_of(0));
                w = w * if (i >> j) & 1 == 1 { zj } else { one - zj };
            }
            acc += w * E::new(x, b_of(0));
        }
        acc
    }

    #[test]
    fn the_pin_fold_is_the_plain_eq_sum() {
        for c in fold_cases() {
            if c.n > 11 {
                continue;
            }
            let (col, pts, got) = (c.column(), c.points(), c.pin());
            assert_eq!(got.len(), c.k, "{}", c.name());
            for (z, g) in pts.iter().zip(&got) {
                assert_eq!(raw_e(naive(&col, z)), raw_e(*g), "{}", c.name());
            }
        }
        // n = 17 on a few points
        for c in fold_cases().into_iter().filter(|c| c.n == 17).take(4) {
            let (col, pts, got) = (c.column(), c.points(), c.pin());
            assert_eq!(raw_e(naive(&col, &pts[0])), raw_e(got[0]), "{}", c.name());
        }
    }

    #[test]
    fn repeated_points_give_repeated_values() {
        let c = fold_cases().into_iter().find(|c| c.pt == Pt::Repeat && c.k == 7 && c.n == 10).expect("case");
        let v = c.pin();
        assert!(v.iter().all(|x| raw_e(*x) == raw_e(v[0])));
        let c = fold_cases().into_iter().find(|c| c.pt == Pt::AllZero && c.n == 9 && c.col == Fill::Rand).expect("case");
        // eq(0, i) is 1 at i = 0 only: the value is f[0]
        assert_eq!(raw_e(c.pin()[0]), [raw_b(c.column()[0]), 0]);
    }

    #[test]
    fn the_pin_messages_have_the_committed_shape() {
        for c in cols_cases() {
            let (cnv, sm_nv) = (c.cnv(), c.sm_nv());
            let msg = c.pin_col_message();
            // 7 columns slot-major; the caller resizes the rest with zeros
            assert_eq!(msg.len(), 7usize << (c.n_row_vars + c.n_col_vars), "{}", c.name());
            assert!(msg.len() <= 1usize << cnv, "{}", c.name());
            let sm = c.pin_sm_message();
            assert_eq!(sm.len(), 4usize << sm_nv, "{}", c.name());
            // slot s starts at s * 2^sm_nv; tails are zero
            let sm_cols = c.sm();
            for (s, col) in sm_cols.iter().enumerate() {
                assert_eq!(&sm[s << sm_nv..(s << sm_nv) + col.len()], &col[..], "{}", c.name());
                assert!(sm[(s << sm_nv) + col.len()..(s + 1) << sm_nv].iter().all(|x| x.is_zero()));
            }
            assert!(sm[3usize << sm_nv..].iter().all(|x| x.is_zero()));
            if !c.hide_col {
                assert_eq!(cnv, c.n_row_vars + c.n_col_vars + 3, "{}", c.name());
            }
            if !c.private {
                assert_eq!(sm_nv, c.n_row_vars, "{}", c.name());
            }
        }
        // the hiding classes really add pad variables on some shape
        assert!(cols_cases().iter().any(|c| c.hide_col && c.cnv() > c.n_row_vars + c.n_col_vars + 3));
        assert!(cols_cases().iter().any(|c| c.private && c.sm_nv() > c.n_row_vars));
    }

    /// Box only: the big mult cases (not the 2^30 one, 24 GiB of columns), the n = 22 fold and the wide cols.
    #[test]
    #[ignore = "box only: the big mult cases, the n = 22 fold and the wide cols"]
    fn box_big_cases_follow_the_classes() {
        for c in mult_big_cases() {
            if c.sides.iter().any(|s| s.n >= 1 << 30) {
                continue;
            }
            let b = c.build();
            let t0 = std::time::Instant::now();
            let pin = b.pin_m();
            eprintln!("A1B_BOX {} some {} dup {} in {:?}", c.name, pin.is_some(), b.has_dup(), t0.elapsed());
            assert_eq!(pin.is_some(), c.pin_some, "{}", c.name);
            if let Some(m) = pin {
                assert_eq!(m.iter().sum::<u64>(), c.leaves() as u64, "{}", c.name);
            }
        }
        for c in fold_big_cases() {
            assert_eq!(c.pin().len(), c.k, "{}", c.name());
        }
        for c in cols_big_cases() {
            assert_eq!(c.pin_col_message().len(), 7usize << (c.n_row_vars + c.n_col_vars));
            assert_eq!(c.pin_sm_message().len(), 4usize << c.sm_nv());
        }
    }
}
