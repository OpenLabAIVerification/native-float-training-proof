//! LogUp* wide-exp CPU reference (spec v1.2.1, 1.8): the exp chain table
//! `TabExp`, the committed index split `u = lo + 2^LB hi`, the causal block
//! cover, the block columns `lo, hi, att`, the pushforwards `Y_lo`, `Y_hi`
//! and the honest witness of one head.
//!
//! Second author: the digit tables come from an exact fixed-point `exp`, not
//! from the deployed f64 code; the deployed code is only a test oracle.

use super::epilogue::{eq_ext, mle, E2};
use super::{add_mod, mul_mod, sub_mod, to_field, P};
use std::collections::BTreeMap;

/// fp8 product frac of a score before the `1/sqrt(d_h)` scale.
pub const FP8_PRODUCT_FRAC: u32 = 18;
/// Output frac of every attention exp digit table.
pub const ATTN_OUT_FRAC: u32 = 20;
/// The causal mask magnitude, in value units (`2^26`).
pub const MASK_LOG2: u32 = 26;
/// `CAUSAL_BLOCK_DEPTH` (9.2 row 11).
pub const BLOCK_DEPTH: usize = 3;
/// Largest `TabExp` (and digit table set) in entries.
pub const MAX_ENTRIES: u64 = 1 << 25;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpRefuse {
    BadConfig,
    /// The nonzero entries of a digit table are not a prefix.
    NotPrefix,
    TooWide,
    /// The span does not exceed `LB`, so there is no high position.
    NoHigh,
    /// The exact `exp` is too close to a rounding boundary to decide.
    AmbiguousRound,
    /// The mask does not dominate the scores at this head dim.
    MaskNotBinding,
    BadCover,
    BadShape,
    /// A score is outside the reachable range (completeness bound).
    ScoreRange,
    /// `u` is outside `[0, 2^(LB + HB))`.
    Span,
    NoAttained,
    DenomOverflow,
    /// A committed index is outside its table.
    IndexRange,
    AttNotBit,
    AttOnNonzero,
    AttOnMasked,
    AttRowSum,
    DenomMismatch,
    MaskMismatch,
    ZeroDenominator,
}

/// The 4 `WideExpConfig` fields (9.2 row 9 order).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpCfg {
    pub digit_bits: u32,
    pub num_digits: u32,
    pub frac_bits: u32,
    pub out_frac_bits: u32,
}

impl ExpCfg {
    /// The attention config at head dim `2^nd` (`nd` even).
    pub fn attention(nd: usize) -> Result<ExpCfg, ExpRefuse> {
        if nd % 2 != 0 || !mask_dominates(nd) {
            return Err(ExpRefuse::MaskNotBinding);
        }
        let frac_bits = FP8_PRODUCT_FRAC + nd as u32 / 2;
        Ok(ExpCfg { digit_bits: 8, num_digits: 8, frac_bits, out_frac_bits: ATTN_OUT_FRAC })
    }

    /// Ranges every table size and shift below stays inside.
    pub fn check(&self) -> Result<(), ExpRefuse> {
        let ok = (1..=63).contains(&self.digit_bits)
            && (1..=64).contains(&self.num_digits)
            && self.frac_bits <= 62
            && (1..=62).contains(&self.out_frac_bits)
            && (self.num_digits as u128) << self.digit_bits <= MAX_ENTRIES as u128;
        ok.then_some(()).ok_or(ExpRefuse::BadConfig)
    }

    /// 9.2 row 9 without `LB`, `HB`: 4 x u32 LE.
    pub fn bytes(&self) -> [u8; 16] {
        let mut b = [0u8; 16];
        let v = [self.digit_bits, self.num_digits, self.frac_bits, self.out_frac_bits];
        for (i, x) in v.iter().enumerate() {
            b[4 * i..4 * i + 4].copy_from_slice(&x.to_le_bytes());
        }
        b
    }
}

// ---------------------------------------------------------------------------
// Exact exp in u128 fixed point at 2^-FX.

const FX: u32 = 120;
const ONE_FX: u128 = 1 << FX;
/// Bound on the absolute error of `exp_neg_fx`, in units of 2^-FX.
const ERR_FX: u128 = 1 << 16;

/// The full 256-bit product `a * b` as `(hi, lo)`.
fn mul_wide(a: u128, b: u128) -> (u128, u128) {
    let m = u64::MAX as u128;
    let (a0, a1, b0, b1) = (a & m, a >> 64, b & m, b >> 64);
    let (p00, p01, p10, p11) = (a0 * b0, a0 * b1, a1 * b0, a1 * b1);
    let mid = (p00 >> 64) + (p01 & m) + (p10 & m);
    let lo = (p00 & m) | ((mid & m) << 64);
    let hi = p11 + (p01 >> 64) + (p10 >> 64) + (mid >> 64);
    (hi, lo)
}

/// `floor(a * b / 2^FX)`; needs `a * b < 2^(128 + FX)`.
fn mul_fx(a: u128, b: u128) -> u128 {
    let (hi, lo) = mul_wide(a, b);
    assert!(hi >> FX == 0, "fixed-point product overflow");
    (hi << (128 - FX)) | (lo >> FX)
}

/// `exp(-y)` for `0 <= y <= 1` by the alternating Taylor series.
fn series_fx(y: u128) -> u128 {
    assert!(y <= ONE_FX);
    let (mut pos, mut neg, mut t, mut k) = (ONE_FX, 0u128, ONE_FX, 1u128);
    while t != 0 {
        t = mul_fx(t, y) / k;
        if k % 2 == 1 {
            neg += t;
        } else {
            pos += t;
        }
        k += 1;
    }
    pos - neg
}

/// `exp(-x)` for `0 <= x < 64`, both at 2^-FX; error below `ERR_FX`.
fn exp_neg_fx(x: u128) -> u128 {
    assert!(x < 64 << FX);
    let (n, fr) = (x >> FX, x & (ONE_FX - 1));
    let e1 = series_fx(ONE_FX);
    let mut acc = ONE_FX;
    for _ in 0..n {
        acc = mul_fx(acc, e1);
    }
    mul_fx(acc, series_fx(fr))
}

/// `round(exp(-d 2^s) 2^out)`, half away from zero, for `out <= 62`.
pub fn exp_entry(d: u64, s: i64, out: u32) -> Result<u64, ExpRefuse> {
    if out == 0 || out > 62 || !(-62..=126).contains(&s) {
        return Err(ExpRefuse::BadConfig);
    }
    if d == 0 {
        return Ok(1u64 << out);
    }
    // exp(-64) 2^62 < 2^-30, so every x >= 64 rounds to 0.
    let x = if s >= 0 {
        if s >= 7 || (d as u128) << s >= 64 {
            return Ok(0);
        }
        ((d as u128) << s) << FX
    } else {
        if d as u128 >= 64u128 << (-s) {
            return Ok(0);
        }
        (d as u128) << (FX as i64 + s)
    };
    let v = exp_neg_fx(x);
    let sh = FX - out;
    let (q, rem, half) = (v >> sh, v & ((1u128 << sh) - 1), 1u128 << (sh - 1));
    if rem.abs_diff(half) <= ERR_FX {
        return Err(ExpRefuse::AmbiguousRound);
    }
    Ok((q + u128::from(rem > half)) as u64)
}

// ---------------------------------------------------------------------------
// Digit tables, the chain and TabExp.

/// The digit tables `T_j[d] = round(exp(-d 2^(j db - frac)) 2^out)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpTables {
    pub cfg: ExpCfg,
    pub digits: Vec<Vec<u64>>,
}

impl ExpTables {
    pub fn build(cfg: ExpCfg) -> Result<ExpTables, ExpRefuse> {
        cfg.check()?;
        let mut digits = Vec::with_capacity(cfg.num_digits as usize);
        for j in 0..cfg.num_digits {
            let s = j as i64 * cfg.digit_bits as i64 - cfg.frac_bits as i64;
            let t: Result<Vec<u64>, _> = (0..1u64 << cfg.digit_bits)
                .map(|d| if s > 126 { Ok(u64::from(d == 0) << cfg.out_frac_bits) } else {
                    exp_entry(d, s, cfg.out_frac_bits)
                })
                .collect();
            digits.push(t?);
        }
        Ok(ExpTables { cfg, digits })
    }

    /// The chain: `acc = 2^out`, then `acc = (acc T_j[d_j]) >> out`, j = 0 up.
    pub fn chain(&self, delta: u64) -> u64 {
        let (db, out) = (self.cfg.digit_bits, self.cfg.out_frac_bits);
        let mut acc: u128 = 1u128 << out;
        for (j, t) in self.digits.iter().enumerate() {
            let sh = j as u32 * db;
            let d = if sh >= 64 { 0 } else { (delta >> sh) & ((1u64 << db) - 1) };
            acc = (acc * t[d as usize] as u128) >> out;
        }
        acc as u64
    }

    /// `LB`: bit length of `sum_j (c_j - 1) 2^(j db)`, `c_j` = nonzero prefix.
    pub fn live_bits(&self) -> Result<u32, ExpRefuse> {
        let mut max_live: u128 = 0;
        for (j, t) in self.digits.iter().enumerate() {
            let c = t.iter().take_while(|&&e| e != 0).count();
            if c == 0 || t[c..].iter().any(|&e| e != 0) {
                return Err(ExpRefuse::NotPrefix);
            }
            let sh = j as u32 * self.cfg.digit_bits;
            if sh >= 128 {
                return Err(ExpRefuse::TooWide);
            }
            let term = ((c as u128) - 1).checked_shl(sh).ok_or(ExpRefuse::TooWide)?;
            if sh > 0 && term >> sh != (c as u128) - 1 {
                return Err(ExpRefuse::TooWide);
            }
            max_live = max_live.checked_add(term).ok_or(ExpRefuse::TooWide)?;
        }
        let bits = 128 - max_live.leading_zeros();
        (bits <= 63 && (1u128 << bits) <= MAX_ENTRIES as u128)
            .then_some(bits)
            .ok_or(ExpRefuse::TooWide)
    }

    /// `c_j` per digit table.
    pub fn prefix_lens(&self) -> Vec<usize> {
        self.digits.iter().map(|t| t.iter().take_while(|&&e| e != 0).count()).collect()
    }
}

/// `TabExp[d] = chain(d)` for `d < 2^LB`.
#[derive(Clone, Debug)]
pub struct TabExp {
    pub cfg: ExpCfg,
    pub lb: u32,
    pub t: Vec<u64>,
}

impl TabExp {
    /// The table by digit prefixes shared (see [`shared_table`]); every entry
    /// equals `tables.chain(d)`. Tables the prefix form does not cover take
    /// [`TabExp::build_by_chain`].
    pub fn build(tables: &ExpTables) -> Result<TabExp, ExpRefuse> {
        let lb = tables.live_bits()?;
        match shared_table(tables, lb) {
            Some(t) => Ok(TabExp { cfg: tables.cfg, lb, t }),
            None => Self::build_by_chain(tables),
        }
    }

    /// The reference form: `chain(d)` for each `d`, one entry at a time.
    pub fn build_by_chain(tables: &ExpTables) -> Result<TabExp, ExpRefuse> {
        let lb = tables.live_bits()?;
        use rayon::prelude::*;
        // An indexed parallel collect keeps the entry order: the same table.
        let t = (0..1u64 << lb).into_par_iter().map(|d| tables.chain(d)).collect();
        Ok(TabExp { cfg: tables.cfg, lb, t })
    }

    /// 9.2 row 10.
    pub fn digest(&self) -> [u8; 32] {
        super::fs::tabexp_digest(self.lb, &self.t).expect("entries are below 2^62")
    }
}

/// `TabExp[d] = chain(d)` for every `d < 2^lb`, with the digit prefixes shared.
/// `chain` folds the digits from the lowest: `acc_j = (acc_(j-1) T_j[d_j]) >> out`.
/// So the entries with digit `j` equal to `v >= 1` sit at `v 2^(j db) + i` and are
/// `(prefix[i] T_j[v]) >> out`, `prefix` being the table of the digits below
/// `j`: one product per entry and digit, not one per digit of every entry. A
/// digit value 0 (every digit at or above bit `lb` included) multiplies by
/// `T_j[0]`, which is `2^out` in every table the exp tables make: the prefix
/// is kept as it is. `None` (the caller takes the reference form) unless every
/// `T_j[0]` is `2^out` and every other entry is at most `2^out`: then no
/// partial product leaves `u64`, as with `chain`'s `u128` value.
pub(crate) fn shared_table(tables: &ExpTables, lb: u32) -> Option<Vec<u64>> {
    use rayon::prelude::*;
    const CH: usize = 1 << 12;
    let (db, out) = (tables.cfg.digit_bits, tables.cfg.out_frac_bits);
    let one = 1u64.checked_shl(out)?;
    if tables.digits.iter().flatten().any(|&e| e > one) || tables.digits.iter().any(|t| t.first() != Some(&one)) {
        return None;
    }
    let step = |x: u64, e: u64| -> u64 { u128::from(x).wrapping_mul(u128::from(e)).checked_shr(out).unwrap_or(0) as u64 };
    let n = 1usize.checked_shl(lb)?;
    let mut t = vec![0u64; n];
    *t.first_mut()? = one;
    // `t[..live]` is the table of the digits below `j`; `live` is 2^(j db) while `j db < lb`
    let mut live = 1usize;
    for (j, tj) in tables.digits.iter().enumerate() {
        let sh = u32::try_from(j).ok()?.checked_mul(db)?;
        if sh < lb {
            let w = 1usize.checked_shl(db.min(lb - sh))?;
            let full = live.checked_mul(w)?;
            let (front, rest) = t.get_mut(..full)?.split_at_mut_checked(live)?;
            for (v, blk) in rest.chunks_exact_mut(live).enumerate() {
                let e = *tj.get(v + 1)?;
                blk.par_chunks_mut(CH).zip(front.par_chunks(CH)).for_each(|(d, s)| {
                    d.iter_mut().zip(s).for_each(|(d, &s)| *d = step(s, e));
                });
            }
            live = full;
        }
    }
    (live == n).then_some(t)
}

// ---------------------------------------------------------------------------
// Shape: spans, offset, high bits, cover.

/// `ceil(log2)` of the largest `|c Q K^T|` at head dim `2^nd`, fp8 operands.
pub fn reachable_log2(nd: usize) -> u32 {
    18 + nd.div_ceil(2) as u32
}

pub fn mask_dominates(nd: usize) -> bool {
    MASK_LOG2 >= reachable_log2(nd) + 2
}

/// Everything 1.8 derives from `(cfg, nd)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpShape {
    pub cfg: ExpCfg,
    pub nd: usize,
    pub lb: u32,
    pub hb: u32,
    /// `|rho| < 2^span`; `OFF = 2^span`.
    pub span: u32,
}

impl ExpShape {
    pub fn new(cfg: ExpCfg, nd: usize, lb: u32) -> Result<ExpShape, ExpRefuse> {
        let span = reachable_log2(nd) + cfg.frac_bits + 1;
        if span + 1 <= lb {
            return Err(ExpRefuse::NoHigh);
        }
        if span + 1 > 62 {
            return Err(ExpRefuse::TooWide);
        }
        Ok(ExpShape { cfg, nd, lb, hb: span + 1 - lb, span })
    }

    pub fn off(&self) -> i64 {
        1i64 << self.span
    }

    /// 9.2 row 9: `LB, HB` then the config, 6 x u32 LE.
    pub fn pd_row9(&self) -> [u8; 24] {
        let mut b = [0u8; 24];
        b[0..4].copy_from_slice(&self.lb.to_le_bytes());
        b[4..8].copy_from_slice(&self.hb.to_le_bytes());
        b[8..24].copy_from_slice(&self.cfg.bytes());
        b
    }
}

/// One causal block: rows `[row_lo, row_lo + 2^nr)`, cols `[0, 2^nc)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Block {
    pub nr: usize,
    pub nc: usize,
    pub row_lo: usize,
}

impl Block {
    pub fn n(&self) -> usize {
        self.nr + self.nc
    }
    /// Block-local index `x = r 2^nc + c`: the col bits are variables first.
    pub fn x(&self, r: usize, c: usize) -> usize {
        (r << self.nc) | c
    }
    pub fn masked(&self, r: usize, c: usize) -> bool {
        c > self.row_lo + r
    }
}

/// The staircase cover: block 0 = `[0, 2^base)^2`, block k doubles the rows.
pub fn cover(ns: usize, nd: usize) -> Result<Vec<Block>, ExpRefuse> {
    if ns == 0 || ns > 31 {
        return Err(ExpRefuse::BadShape);
    }
    if !mask_dominates(nd) {
        return Err(ExpRefuse::MaskNotBinding);
    }
    let d = BLOCK_DEPTH.min(ns - 1);
    let base = ns - d;
    let mut v = vec![Block { nr: base, nc: base, row_lo: 0 }];
    for k in 1..=d {
        let nr = base + k - 1;
        v.push(Block { nr, nc: nr + 1, row_lo: 1 << nr });
    }
    check_cover(ns, &v)?;
    Ok(v)
}

/// Aligned row starts, a row partition of `[0, S)`, every causal pair covered.
pub fn check_cover(ns: usize, blocks: &[Block]) -> Result<(), ExpRefuse> {
    let s = 1usize << ns;
    let mut next = 0usize;
    for b in blocks {
        let ok = b.nr <= ns
            && b.nc <= ns
            && b.row_lo % (1 << b.nr) == 0
            && b.row_lo == next
            && b.row_lo + (1 << b.nr) <= (1 << b.nc);
        if !ok {
            return Err(ExpRefuse::BadCover);
        }
        next += 1 << b.nr;
    }
    (next == s).then_some(()).ok_or(ExpRefuse::BadCover)
}

// ---------------------------------------------------------------------------
// The honest witness of one head.

/// The columns of one block (index `x` of [`Block::x`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockWitness {
    pub blk: Block,
    pub lo: Vec<u64>,
    pub hi: Vec<u64>,
    pub att: Vec<u64>,
    /// Public mask; never committed.
    pub mm: Vec<u64>,
    /// Virtual `e = (1 - mm) TabExp[lo] Z0[hi]`.
    pub e: Vec<u64>,
    /// `D_b[r]`, revealed.
    pub denom: Vec<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeadWitness {
    pub ns: usize,
    /// Row max over the causal keys, integer at `frac`.
    pub smax: Vec<i64>,
    pub blocks: Vec<BlockWitness>,
}

/// Honest witness from raw scores `score[i 2^ns + j]` at `frac`, no mask.
pub fn build_head(
    sh: &ExpShape,
    tab: &TabExp,
    ns: usize,
    score: &[i64],
) -> Result<HeadWitness, ExpRefuse> {
    let s = 1usize << ns;
    if score.len() != s * s || tab.lb != sh.lb || tab.cfg != sh.cfg {
        return Err(ExpRefuse::BadShape);
    }
    let lim = 1i64 << (sh.span - 1);
    if score.iter().any(|&v| v <= -lim || v >= lim) {
        return Err(ExpRefuse::ScoreRange);
    }
    let smax: Vec<i64> =
        (0..s).map(|i| *score[i * s..i * s + i + 1].iter().max().unwrap()).collect();
    let blocks = cover(ns, sh.nd)?
        .into_iter()
        .map(|b| build_block(sh, tab, ns, &b, score, &smax))
        .collect::<Result<_, _>>()?;
    Ok(HeadWitness { ns, smax, blocks })
}

fn build_block(
    sh: &ExpShape,
    tab: &TabExp,
    ns: usize,
    b: &Block,
    score: &[i64],
    smax: &[i64],
) -> Result<BlockWitness, ExpRefuse> {
    let s = 1usize << ns;
    let (rows, cols) = (1usize << b.nr, 1usize << b.nc);
    let n = rows * cols;
    let mut w = BlockWitness {
        blk: *b,
        lo: vec![0; n],
        hi: vec![0; n],
        att: vec![0; n],
        mm: vec![0; n],
        e: vec![0; n],
        denom: Vec::with_capacity(rows),
    };
    let lmask = (1u64 << sh.lb) - 1;
    for r in 0..rows {
        let i = b.row_lo + r;
        let mut attained = false;
        let mut d: u128 = 0;
        for c in 0..cols {
            let x = b.x(r, c);
            let m = b.masked(r, c);
            let rho = smax[i] - score[i * s + c];
            let u = rho + if m { sh.off() } else { 0 };
            if u < 0 || u >= 1i64 << (sh.lb + sh.hb) {
                return Err(ExpRefuse::Span);
            }
            let (lo, hi) = (u as u64 & lmask, u as u64 >> sh.lb);
            let e = if !m && hi == 0 { tab.t[lo as usize] } else { 0 };
            // The first attained position of the row carries `att`.
            let att = !m && u == 0 && !attained;
            attained |= att;
            w.lo[x] = lo;
            w.hi[x] = hi;
            w.att[x] = u64::from(att);
            w.mm[x] = u64::from(m);
            w.e[x] = e;
            d += e as u128;
        }
        if !attained {
            return Err(ExpRefuse::NoAttained);
        }
        if d >= P as u128 {
            return Err(ExpRefuse::DenomOverflow);
        }
        w.denom.push(d as u64);
    }
    Ok(w)
}

/// The block stack in slot order `lo, hi, att, 0` (slot bits highest).
pub fn block_stack(w: &BlockWitness) -> Vec<u64> {
    let n = w.lo.len();
    let mut v = Vec::with_capacity(4 * n);
    v.extend_from_slice(&w.lo);
    v.extend_from_slice(&w.hi);
    v.extend_from_slice(&w.att);
    v.resize(4 * n, 0);
    v
}

/// The layer's one `smax` column, index `row + S h`, centred map.
pub fn smax_column(heads: &[HeadWitness]) -> Vec<u64> {
    heads.iter().flat_map(|h| h.smax.iter().map(|&m| to_field(m as i128))).collect()
}

/// `smax_b(r) = smax(row_lo_b + r + S h)`, the block's sub-cube of the column.
pub fn smax_block(col: &[u64], ns: usize, h: usize, b: &Block) -> Vec<u64> {
    let o = b.row_lo + (h << ns);
    col[o..o + (1 << b.nr)].to_vec()
}

/// `exp/denom` payload (9.4): `u16 layer`, then `D_b[r]` per head and block.
pub fn denom_payload(layer: u16, heads: &[HeadWitness]) -> Vec<u8> {
    let mut v = layer.to_le_bytes().to_vec();
    for h in heads {
        for b in &h.blocks {
            b.denom.iter().for_each(|d| v.extend_from_slice(&d.to_le_bytes()));
        }
    }
    v
}

/// The raw score from the committed index: `smax - u + OFF mm`.
pub fn score_from_index(sh: &ExpShape, w: &BlockWitness, smax_b: &[i64]) -> Vec<i64> {
    let cols = 1usize << w.blk.nc;
    (0..w.lo.len())
        .map(|x| {
            let u = w.lo[x] as i64 + ((w.hi[x] as i64) << sh.lb);
            smax_b[x / cols] - u + if w.mm[x] == 1 { sh.off() } else { 0 }
        })
        .collect()
}

/// The 1.8.1 constraints on one block over the field, plus the LS ranges.
pub fn check_block(sh: &ExpShape, tab: &TabExp, w: &BlockWitness) -> Result<(), ExpRefuse> {
    let b = w.blk;
    let (rows, cols) = (1usize << b.nr, 1usize << b.nc);
    let n = rows * cols;
    let lens = [w.lo.len(), w.hi.len(), w.att.len(), w.mm.len(), w.e.len()];
    if lens.iter().any(|&l| l != n) || w.denom.len() != rows {
        return Err(ExpRefuse::BadShape);
    }
    let two_lb = 1u64 << sh.lb;
    for r in 0..rows {
        let (mut sa, mut se) = (0u64, 0u64);
        for c in 0..cols {
            let x = b.x(r, c);
            if w.mm[x] != u64::from(b.masked(r, c)) {
                return Err(ExpRefuse::MaskMismatch);
            }
            if w.lo[x] >= two_lb || w.hi[x] >= 1u64 << sh.hb {
                return Err(ExpRefuse::IndexRange);
            }
            let (att, mm) = (w.att[x] % P, w.mm[x]);
            let u = add_mod(w.lo[x], mul_mod(two_lb, w.hi[x]));
            if mul_mod(att, sub_mod(att, 1)) != 0 {
                return Err(ExpRefuse::AttNotBit);
            }
            if mul_mod(att, u) != 0 {
                return Err(ExpRefuse::AttOnNonzero);
            }
            if mul_mod(att, mm) != 0 {
                return Err(ExpRefuse::AttOnMasked);
            }
            let z0 = u64::from(w.hi[x] == 0);
            let e = mul_mod(sub_mod(1, mm), mul_mod(tab.t[w.lo[x] as usize], z0));
            sa = add_mod(sa, att);
            se = add_mod(se, e);
        }
        if sa != 1 {
            return Err(ExpRefuse::AttRowSum);
        }
        if se != w.denom[r] % P {
            return Err(ExpRefuse::DenomMismatch);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Pushforwards (1.5.4 pre-combined form, 1.8.3 X3) and the table side.

/// A sparse `E` vector: the absent entries are 0.
pub type Sparse = BTreeMap<u64, E2>;

/// `Y[j] += beta sum_{x : I(x) = j} eq(rho, x)`.
pub fn push_into(y: &mut Sparse, index: &[u64], rho: &[E2], beta: E2) -> Result<(), ExpRefuse> {
    if index.len() != 1 << rho.len() {
        return Err(ExpRefuse::BadShape);
    }
    for (x, e) in eq_ext(rho).into_iter().enumerate() {
        let v = y.entry(index[x]).or_insert(E2::ZERO);
        *v = v.add(beta.mul(e));
    }
    y.retain(|_, v| *v != E2::ZERO);
    Ok(())
}

/// One exp block's LS inputs: block, point `rho_b`, `beta_lo_b`, `beta_hi_b`.
pub struct LsBlock<'a> {
    pub w: &'a BlockWitness,
    pub rho: &'a [E2],
    pub beta_lo: E2,
    pub beta_hi: E2,
}

/// `Y_lo = sum_b beta_lo_b lo_b*(eq_rho_b)`; refuses an index `>= 2^LB`.
pub fn y_lo(sh: &ExpShape, bs: &[LsBlock]) -> Result<Sparse, ExpRefuse> {
    let mut y = Sparse::new();
    for b in bs {
        if b.w.lo.iter().any(|&i| i >= 1u64 << sh.lb) {
            return Err(ExpRefuse::IndexRange);
        }
        push_into(&mut y, &b.w.lo, b.rho, b.beta_lo)?;
    }
    Ok(y)
}

/// `Y_hi = sum_b beta_hi_b hi_b*(eq_rho_b)`; refuses an index `>= 2^HB`.
pub fn y_hi(sh: &ExpShape, bs: &[LsBlock]) -> Result<Sparse, ExpRefuse> {
    let mut y = Sparse::new();
    for b in bs {
        if b.w.hi.iter().any(|&i| i >= 1u64 << sh.hb) {
            return Err(ExpRefuse::IndexRange);
        }
        push_into(&mut y, &b.w.hi, b.rho, b.beta_hi)?;
    }
    Ok(y)
}

pub fn dense(y: &Sparse, bits: u32) -> Vec<E2> {
    let mut v = vec![E2::ZERO; 1 << bits];
    y.iter().for_each(|(&j, &e)| v[j as usize] = e);
    v
}

/// `<T, Y>` over the nonzero entries of `Y`.
pub fn inner_sparse(t: &[u64], y: &Sparse) -> E2 {
    y.iter().fold(E2::ZERO, |a, (&j, e)| a.add(e.scale(t[j as usize])))
}

/// `A_b~(rho_b) = sum_x eq(rho_b, x) TabExp[lo_b(x)]` (the E6 claim).
pub fn a_claim(tab: &TabExp, w: &BlockWitness, rho: &[E2]) -> E2 {
    let a: Vec<E2> = w.lo.iter().map(|&i| E2::base(tab.t[i as usize])).collect();
    mle(&a, rho)
}

/// `Bz_b~(rho_b) = sum_x eq(rho_b, x) Z0[hi_b(x)]`.
pub fn bz_claim(w: &BlockWitness, rho: &[E2]) -> E2 {
    let z: Vec<E2> = w.hi.iter().map(|&i| E2::base(u64::from(i == 0))).collect();
    mle(&z, rho)
}

/// `sum p/q` as one fraction; refuses a zero denominator.
fn frac_sum(it: impl Iterator<Item = (E2, E2)>) -> Result<(E2, E2), ExpRefuse> {
    let mut acc = (E2::ZERO, E2::ONE);
    for (p, q) in it {
        if q == E2::ZERO {
            return Err(ExpRefuse::ZeroDenominator);
        }
        acc = (acc.0.mul(q).add(p.mul(acc.1)), acc.1.mul(q));
    }
    Ok(acc)
}

/// 1.5.4 step 4, pre-combined: sum beta eq / (gamma - I) = sum Y / (gamma - j).
pub fn ls_identity(
    cols: &[(&[u64], &[E2], E2)],
    y: &Sparse,
    gamma: E2,
) -> Result<bool, ExpRefuse> {
    let mut wl = Vec::new();
    for &(index, rho, beta) in cols {
        if index.len() != 1 << rho.len() {
            return Err(ExpRefuse::BadShape);
        }
        for (x, e) in eq_ext(rho).into_iter().enumerate() {
            wl.push((beta.mul(e), gamma.sub(E2::base(index[x]))));
        }
    }
    let (pw, qw) = frac_sum(wl.into_iter())?;
    let (pt, qt) = frac_sum(y.iter().map(|(&j, &v)| (v, gamma.sub(E2::base(j)))))?;
    Ok(pw.mul(qt) == pt.mul(qw))
}

// ---------------------------------------------------------------------------
// E3 and E5 of 1.8.2 on an honest witness (consistency of the spec formulas).

/// E3 challenges of one block.
pub struct E3Coeffs {
    pub theta: Vec<E2>,
    pub tau: Vec<E2>,
    pub beta_a: E2,
    pub beta_d: E2,
    pub beta_att: E2,
    pub nu: [E2; 3],
}

/// `W_b(x) = eq(r_e, pos_b(x))`; `r_e` is key bits first, then query bits.
pub fn w_block(ns: usize, b: &Block, r_e: &[E2]) -> Vec<E2> {
    let full = eq_ext(r_e);
    let (rows, cols) = (1usize << b.nr, 1usize << b.nc);
    let mut v = vec![E2::ZERO; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            v[b.x(r, c)] = full[c | ((b.row_lo + r) << ns)];
        }
    }
    v
}

/// `v_b = sum_x W_b(x) e(x)`, the block part of the dense exp claim (E1).
pub fn v_block(ns: usize, w: &BlockWitness, r_e: &[E2]) -> E2 {
    let wb = w_block(ns, &w.blk, r_e);
    wb.iter().zip(&w.e).fold(E2::ZERO, |a, (x, &e)| a.add(x.scale(e)))
}

/// Left side of E3, summed over the block cube.
pub fn e3_lhs(sh: &ExpShape, tab: &TabExp, ns: usize, w: &BlockWitness, r_e: &[E2], k: &E3Coeffs) -> E2 {
    let b = w.blk;
    let wb = w_block(ns, &b, r_e);
    let eq_t = eq_ext(&k.theta);
    let eq_z = eq_ext(&k.tau);
    let two_lb = E2::base(1u64 << sh.lb);
    let mut acc = E2::ZERO;
    for x in 0..w.lo.len() {
        let row = x >> b.nc;
        let (mm, att) = (E2::base(w.mm[x]), E2::base(w.att[x]));
        let a = E2::base(tab.t[w.lo[x] as usize]);
        let bz = E2::base(u64::from(w.hi[x] == 0));
        let u = E2::base(w.lo[x]).add(two_lb.mul(E2::base(w.hi[x])));
        let main = k.beta_a.mul(wb[x]).add(k.beta_d.mul(eq_t[row]));
        let mut t = main.mul(E2::ONE.sub(mm)).mul(a).mul(bz);
        t = t.add(k.beta_att.mul(eq_t[row]).mul(att));
        let zc = k.nu[0].mul(att).mul(u).add(k.nu[1].mul(att).mul(mm));
        let zc = zc.add(k.nu[2].mul(att.mul(att).sub(att)));
        acc = acc.add(t.add(eq_z[x].mul(zc)));
    }
    acc
}

/// E3 right side: `beta_a v_b + beta_d sum_r eq(theta, r) D_b[r] + beta_att`.
pub fn e3_rhs(v_b: E2, w: &BlockWitness, k: &E3Coeffs) -> E2 {
    let eq_t = eq_ext(&k.theta);
    let sd = eq_t.iter().zip(&w.denom).fold(E2::ZERO, |a, (e, &d)| a.add(e.scale(d)));
    k.beta_a.mul(v_b).add(k.beta_d.mul(sd)).add(k.beta_att)
}

/// E5 in the deployed claim scale: `(smax - u + OFF mm) 2^-f - 2^26 mm`.
pub fn e5_scaled_value(sh: &ExpShape, smax_at: E2, lo_at: E2, hi_at: E2, mm_at: E2) -> E2 {
    let u = lo_at.add(hi_at.scale(1u64 << sh.lb));
    let s = smax_at.sub(u).add(mm_at.scale(sh.off() as u64));
    let inv = super::inv_mod(1u64 << sh.cfg.frac_bits);
    s.scale(inv).sub(mm_at.scale(1u64 << MASK_LOG2))
}
