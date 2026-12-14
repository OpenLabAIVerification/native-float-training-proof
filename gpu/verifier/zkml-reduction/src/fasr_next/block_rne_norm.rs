//! Stage B.3 per-128-token-block RNE normalizer (`TV_STAGE_B3_E4M3_BWD_SPEC.md`
//! v2.6 sections 2.3 and 2.4), verifier side: the active-row-only block
//! exponent with the Option (a) tightness witness and the Option (b)
//! cross-block floor, and the fixed-shift sites. Author: Deepak Buddha.
//!
//! `x = (block b, row-in-block s, column j)`: `nj` low bits `j`, `rib` bits
//! `s`, `nb` bits `b`. Inputs (atoms owed by the producer, with their bounds):
//! `N` per element (`|N| < 2^62`; `|N| <= 2^23` on `Res1`), `e_in` per row
//! (an atom plus a constant), `row_nz_in` per row. Output `q` on the grid
//! `2^e_blk[b]`.
//!
//! Modes: `Res1` (`N5`/`N16` passthrough, `sh in [1, 23]`, `sh >= 24` flushes
//! exactly), `L2` (`sh in [0, 47]`), `L3` (`sh in [0, 59]`, 12-bit top limbs),
//! `Fixed24` (`N8`: `sh = 24`, `Qcap = 2^23 + 64`, `r_one`, `s_one`; no row or
//! block meta), `FixedShift { sh, qcap }` (`HN0` and the VJP Step A: public
//! `sh in [0, 23]`, `S = 2^sh`, `S_half = 2^(sh - 1)` or `0` at `sh = 0`,
//! `is_sh0 = [sh = 0]`, `is_zero_row = 0`, even `Qcap in [2, 2^24 - 2]`;
//! columns `q, q_lsb, r_lo`, `s` affine; no row or block meta).
//!
//! `HN0` ([`NormShape::hn0`]): `x_op_final = RNE(normed_final / 2^sh0)` with
//! `sh0 = max(F - 12, 0)`, `Qcap0 = 2^(min(F, 12) + 5)`, `F in [5, 35]`
//! ([`NAME_HEAD_OP_FRAC`]); an input with no witness is [`NAME_HEAD_OP_RANGE`].
//!
//! Gates (degree <= 3, 1 zero-check per site, plan `Last`):
//!
//! * row: `is_far` bit, `is_far (1 - rnz)`, `(1 - rnz) (sh - 63)`, `is_far
//!   (sh - 63)`, `rnz (1 - is_far) (sh - e_blk + e_in)`, `far_ex = is_far
//!   (e_blk - e_in - 64)`; `rnz` bit, `(1 - blk_nz) rnz`; the active-row
//!   witness `t_row` bit, `t_row (1 - rnz)`, `a_on t_row izr`, `sum_s t_row =
//!   blk_nz`; Case 1 `tis0 t_row (1 - is_sh0)` (`Res1`: `tis0 t_row (sh - 1)`).
//! * element: `izr (q | q_lsb | limbs) = 0`, `(1 - rnz) N = 0`, `q_lsb` bit,
//!   `qle = q_lsb (1 - is_sh0)`, `(1 - izr) N - q S + S_half - qle - r_val =
//!   0`; the witness one-hot `t_oh` bit, `t_oh (1 - t_row)`, `t_oh (q - tq |
//!   r_val - trv | S - tS | S_half - tSh) = 0`, `sum_{x in b} t_oh = c2_en`.
//! * block: bits `blk_nz, tis0, edge, tsig, xfl, bmo`; `(1 - blk_nz) e_blk`;
//!   `c2_en = a_on (1 - tis0)` with `a_on = blk_nz - xfl`; `absq = (1 - 2
//!   tsig) tq`; `tslack = c2_en (1 - edge) (absq - 2^(W-1) - 1)`; `c2_en edge
//!   (absq - 2^(W-1))`; `rem = (1 - 2 tsig) (trv - tSh)`; `edge_slack = c2_en
//!   edge (4 rem - tS - 1)` (limbs); `xfl tis0`; Option (b): `(1 - any)
//!   blk_nz`, `bmo (1 - blk_nz)`, `xfl (1 - blk_nz)`, `fl = blk_nz (e_blk -
//!   e_max + 6)`, `bmo (fl - 6)`, `xfl fl`, `xfl bmo`.
//! * site: `any` bit, `(1 - any) e_max`, `sum_b bmo = any`.
//!
//! Lookups (affine leaves): `2^-1 (q + Qcap - q_lsb)` and `2^-1 (Qcap - q_lsb
//! - q)` in `[0, 2^24)`; the `r` limbs and the `s` limbs of `s_val = S - 2 qle
//! - is_sh0 - r_val` (top limb affine); `(sh, S, S_half, Qcap, is_sh0, izr)`
//! in the 64-row `NormShift` table; `far_ex in [0, 2^10)`; `tslack`, the
//! `edge_slack` limbs, `fl` and `6 - fl` in `[0, 2^24)`.
//!
//! Deviations from the spec census, each for an argument 1 commit cannot
//! carry: `qle` per element (`s_val` with `q_lsb (1 - is_sh0)` is degree 2,
//! not affine); the witness one-hot `t_oh` per element in place of
//! `tight_col_oh[b, j]` (a `(b, j)` atom is not a top slice of `x`); the
//! `edge_slack` limbs per block (it is degree 3). Multi-leg groups
//! (`leg_sel`) and block-constant row meta are not built here.
//! In Layer O1, `B3-L` drops `qle` and strides `tight_col_oh` to fit.
#![forbid(unsafe_code)]

use crate::fasr_next::b1_k17::bzc::{verify_bzc, BzcStatement, Weight};
use crate::fasr_next::fs::{FsChain, Tag};
use crate::fasr_next::nonneg_div::leaf::{self, Affine, ArgOut, Lookup, TableSpec};
use crate::fasr_next::nonneg_div::{fe, p2, p2_inv};
use crate::goldilocks::Ext as E;
use crate::skel::v4v::{Refused, V4Site};
use crate::tv::deg5_zc::{AtomSpec, Gate, MaskPlan, ZcProof, ZcStatement};
use ark_ff::One;

pub const NORM_STMT: Tag = Tag::new(b"b3/norm_stmt");
pub const NORM_WIRE_MAGIC: u64 = u64::from_le_bytes(*b"B3NRMPF1");
pub const NAME_NORM_SHAPE: &str = "block rne norm: layout";
pub const NAME_NORM_WIRE: &str = "block rne norm: proof wire";
/// The sentinel `sh_cap` of an inactive or far row.
pub const SH_SENTINEL: i64 = 63;
/// `Qcap(N8) = 2^23 + 64`, the `N8` quotient bound.
pub const QCAP_N8: i64 = (1 << 23) + 64;
/// Option (b): every active block sits in `[e_max - 6, e_max]`.
pub const FLOOR_SPAN: i64 = 6;
/// The largest even `Qcap` of the 1-limb `q_half` form (VJP Step A).
pub const QCAP_STEP_A: i64 = (1 << 24) - 2;
/// `HN0` statement refusal: `F` outside `[5, 35]`.
pub const NAME_HEAD_OP_FRAC: &str = "HeadOpFrac";
/// Fixed-shift plan refusal: an input whose `|q|` passes `Qcap`.
pub const NAME_HEAD_OP_RANGE: &str = "HeadOpRange";
pub const HEAD_OP_F_MIN: u32 = 5;
pub const HEAD_OP_F_MAX: u32 = 35;

pub const LU_QCAP: &str = "NormQcapRange: q_half";
pub const LU_QCAP_TOP: &str = "NormQcapRange: Qcap - q_lsb - q_half";
pub const LU_R: &str = "NormRemainder: r";
pub const LU_R_ONE: &str = "NormRemainder: r_val - r_one";
pub const LU_S: &str = "NormShift0Uniq: s";
pub const LU_S_ONE: &str = "NormShift0Uniq: s_val - s_one";
pub const LU_SHIFT: &str = "NormShiftLookup";
pub const LU_FAR: &str = "NormFarRange";
pub const LU_TSLACK: &str = "BlockTightEdge: tight_slack";
pub const LU_EDGE: &str = "BlockTightEdge: edge_slack";
pub const LU_FL: &str = "BlockXFloor: fl";
pub const LU_FL_TOP: &str = "BlockXFloor: 6 - fl";

pub const G_FAR_BIT: &str = "NormFarRange: is_far bit";
pub const G_FAR_ACTIVE: &str = "NormFarRange: is_far active";
pub const G_SENT_INACTIVE: &str = "NormShiftLookup: inactive row sentinel";
pub const G_SENT_FAR: &str = "NormShiftLookup: far row sentinel";
pub const G_SH_KEY: &str = "NormShiftLookup: sh = e_blk - e_in";
pub const G_FAR_EX: &str = "NormFarRange: far_excess";
pub const G_RNZ_BIT: &str = "BlockActiveRow: row_nz bit";
pub const G_BLK_ROW: &str = "BlockActiveRow: (1 - blk_nz) row_nz";
pub const G_TROW_BIT: &str = "BlockActiveRow: tight_row_oh bit";
pub const G_TROW_ACTIVE: &str = "BlockActiveRow: tight_row_oh (1 - row_nz)";
pub const G_TROW_ZERO: &str = "BlockActiveRow: a_on tight_row_oh is_zero_row";
pub const G_TROW_SUM: &str = "BlockActiveRow: sum tight_row_oh = blk_nz";
pub const G_CASE1: &str = "BlockTightEdge: case 1 shift floor";
pub const G_IZR: &str = "NormZeroRow: is_zero_row";
pub const G_INACTIVE_N: &str = "NormZeroRow: (1 - row_nz) N";
pub const G_QLSB_BIT: &str = "NormQcapRange: q_lsb bit";
pub const G_QLE: &str = "NormShift0Uniq: q_lsb_eff";
pub const G_RNE: &str = "NormRne: remainder";
pub const G_ONE_BIT: &str = "NormRemainder: r_one s_one bit";
pub const G_TOH_BIT: &str = "BlockTightEdge: tight_oh bit";
pub const G_TOH_ROW: &str = "BlockTightEdge: tight_oh in the witness row";
pub const G_TOH_PICK: &str = "BlockTightEdge: tight values";
pub const G_TOH_SUM: &str = "BlockTightEdge: sum tight_oh = c2_en";
pub const G_BLK_BIT: &str = "BlockActiveRow: blk_nz bit";
pub const G_TIS0_BIT: &str = "BlockTightEdge: tight_is_sh0 bit";
pub const G_EDGE_BIT: &str = "BlockTightEdge: is_edge_q bit";
pub const G_TSIG_BIT: &str = "TightSigBool";
pub const G_XFL_BIT: &str = "BlockXFloor: xfl bit";
pub const G_BMO_BIT: &str = "BlockMaxAttained: blk_max_oh bit";
pub const G_EBLK_ZERO: &str = "BlockActiveRow: (1 - blk_nz) e_blk";
pub const G_C2EN: &str = "BlockTightEdge: c2_en";
pub const G_ABSQ: &str = "TightSigBool: abs_tight_q";
pub const G_TSLACK: &str = "BlockTightEdge: tight_slack";
pub const G_EDGE_Q: &str = "BlockTightEdge: edge q";
pub const G_REM: &str = "BlockTightEdge: rem_signed";
pub const G_EDGE_SLACK: &str = "BlockTightEdge: edge_slack";
pub const G_XFL_SH0: &str = "BlockXFloor: xfl tight_is_sh0";
pub const G_ANY_BLK: &str = "BlockMaxAttained: (1 - any) blk_nz";
pub const G_BMO_ACTIVE: &str = "BlockMaxAttained: blk_max_oh (1 - blk_nz)";
pub const G_XFL_ACTIVE: &str = "BlockXFloor: xfl (1 - blk_nz)";
pub const G_FL: &str = "BlockXFloor: fl";
pub const G_BMO_MAX: &str = "BlockMaxAttained: blk_max_oh (fl - 6)";
pub const G_XFL_FL: &str = "BlockXFloor: xfl fl";
pub const G_XFL_BMO: &str = "BlockXFloor: xfl blk_max_oh";
pub const G_ANY_BIT: &str = "BlockMaxAttained: any_nz bit";
pub const G_ANY_EMAX: &str = "BlockMaxAttained: (1 - any) e_max";
pub const G_BMO_SUM: &str = "BlockMaxAttained: sum blk_max_oh = any_nz";

/// The normalizer class of 1 site.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormMode {
    Res1,
    L2,
    L3,
    Fixed24,
    /// A public shift `sh` and an even public `Qcap` (`HN0`, VJP Step A).
    FixedShift { sh: u32, qcap: i64 },
}

impl NormMode {
    fn id(self) -> u64 {
        match self {
            NormMode::Res1 => 1,
            NormMode::L2 => 2,
            NormMode::L3 => 3,
            NormMode::Fixed24 => 4,
            NormMode::FixedShift { .. } => 5,
        }
    }
    /// The mode id, then `sh, Qcap` for a fixed-shift site.
    pub fn words(self) -> Vec<u64> {
        match self {
            NormMode::FixedShift { sh, qcap } => vec![self.id(), u64::from(sh), qcap as u64],
            _ => vec![self.id()],
        }
    }
    /// A site with no row or block meta.
    pub fn is_fixed(self) -> bool {
        matches!(self, NormMode::Fixed24 | NormMode::FixedShift { .. })
    }
    /// The largest active `sh_cap` (`Res1`: keys `1 ..= 23`).
    pub fn sh_max(self) -> i64 {
        match self {
            NormMode::Res1 => 23,
            NormMode::L2 => 47,
            NormMode::L3 => 59,
            NormMode::Fixed24 => 24,
            NormMode::FixedShift { sh, .. } => i64::from(sh),
        }
    }
    /// The shift floor `sh_min` (`1` on passthrough legs).
    pub fn sh_min(self) -> i64 {
        if self == NormMode::Res1 { 1 } else { 0 }
    }
    /// `r` and `s` limbs (the top one 12 bits on `L3`).
    pub fn limbs(self) -> usize {
        match self {
            NormMode::Res1 | NormMode::Fixed24 | NormMode::FixedShift { .. } => 1,
            NormMode::L2 => 2,
            NormMode::L3 => 3,
        }
    }
}

/// `(S, S_half, is_sh0)` of a public shift.
pub fn fixed_consts(sh: u32) -> (i128, i128, i128) {
    let s = 1i128 << sh;
    (s, s >> 1, i128::from(sh == 0))
}

/// The `NormShift` row of `sh_cap` (`None` where the table has no key):
/// `(sh, S, S_half, Qcap, is_sh0, is_zero_row)`. `Qcap = 2^min(W_q, 62 -
/// sh)` takes `RNE(N / 2^sh)` of every `|N| < 2^62` at each `sh` from its
/// minimum shift on, and keeps `Qcap S <= 2^62`, so with `r_val <= S <=
/// 2^59` the remainder equation stays below `2^62 + 2^59 < (p - 1) / 2`.
pub fn norm_shift_row(mode: NormMode, w_q: u32, sh: i64) -> Option<[i128; 6]> {
    if !(0..64).contains(&sh) || mode.is_fixed() || (mode == NormMode::Res1 && sh == 0) {
        return None;
    }
    if sh > mode.sh_max() {
        return Some([i128::from(sh), 0, 0, 0, 0, 1]);
    }
    let s = 1i128 << sh;
    let qcap = 1i128 << i64::from(w_q).min((62 - sh).max(0));
    Some([i128::from(sh), s, s >> 1, qcap, i128::from(sh == 0), 0])
}

/// The 64 `NormShift` rows (`Res1` pads key 0 with a copy of row 63).
pub fn norm_shift_rows(mode: NormMode, w_q: u32) -> Vec<Vec<i128>> {
    if mode.is_fixed() {
        return Vec::new();
    }
    (0..64).map(|sh| norm_shift_row(mode, w_q, sh).or_else(|| norm_shift_row(mode, w_q, SH_SENTINEL)).unwrap().to_vec()).collect()
}

pub fn norm_shift_tag(mode: NormMode, w_q: u32) -> u64 {
    0x5400 + 64 * mode.id() + u64::from(w_q)
}

pub fn norm_shift_table(mode: NormMode, w_q: u32, mult: AtomSpec) -> TableSpec {
    TableSpec::tuple("NormShift", norm_shift_tag(mode, w_q), 6, norm_shift_rows(mode, w_q), mult)
}

/// A committed column of 1 normalizer site.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum NormCol {
    Q,
    QLsb,
    Qle,
    RLo,
    RMid,
    RHi,
    SLo,
    SMid,
    ROne,
    SOne,
    TOh,
    ShCap,
    IsFar,
    FarEx,
    S,
    SHalf,
    Qcap,
    IsSh0,
    Izr,
    TRow,
    EBlk,
    BlkNz,
    Tis0,
    Edge,
    TSig,
    Tq,
    Trv,
    TS,
    TSh,
    AbsQ,
    C2En,
    TSlack,
    Rem,
    EsLo,
    EsMid,
    EsHi,
    Xfl,
    Bmo,
    Fl,
    EMax,
    Any,
}

/// The level of a column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormLevel {
    Elem,
    Row,
    Block,
    Site,
}

impl NormCol {
    pub const ROW: [NormCol; 9] =
        [NormCol::ShCap, NormCol::IsFar, NormCol::FarEx, NormCol::S, NormCol::SHalf, NormCol::Qcap, NormCol::IsSh0, NormCol::Izr, NormCol::TRow];
    pub const BLOCK: [NormCol; 16] = [
        NormCol::EBlk,
        NormCol::BlkNz,
        NormCol::Tis0,
        NormCol::Edge,
        NormCol::TSig,
        NormCol::Tq,
        NormCol::Trv,
        NormCol::TS,
        NormCol::TSh,
        NormCol::AbsQ,
        NormCol::C2En,
        NormCol::TSlack,
        NormCol::Rem,
        NormCol::Xfl,
        NormCol::Bmo,
        NormCol::Fl,
    ];
    pub const SITE: [NormCol; 2] = [NormCol::EMax, NormCol::Any];

    pub fn level(self) -> NormLevel {
        use NormCol::*;
        match self {
            Q | QLsb | Qle | RLo | RMid | RHi | SLo | SMid | ROne | SOne | TOh => NormLevel::Elem,
            ShCap | IsFar | FarEx | S | SHalf | Qcap | IsSh0 | Izr | TRow => NormLevel::Row,
            EMax | Any => NormLevel::Site,
            _ => NormLevel::Block,
        }
    }

    pub fn log_size(self, s: &NormShape) -> u32 {
        match self.level() {
            NormLevel::Elem => s.k() as u32,
            NormLevel::Row => s.nb + s.rib,
            NormLevel::Block => s.nb,
            NormLevel::Site => 0,
        }
    }
}

/// The shape of 1 normalizer site.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NormShape {
    pub mode: NormMode,
    pub nb: u32,
    pub rib: u32,
    pub nj: u32,
    pub w_q: u32,
}

impl NormShape {
    /// `HN1` (`gnf`, `256 x 256`, `3L`, `W_q = 23`).
    pub const HN1: NormShape = NormShape { mode: NormMode::L3, nb: 1, rib: 7, nj: 8, w_q: 23 };
    /// `HN2` (`grad_x_L`, `256 x 256`, `2L`, `W_q = 23`).
    pub const HN2: NormShape = NormShape { mode: NormMode::L2, nb: 1, rib: 7, nj: 8, w_q: 23 };

    /// A fixed-shift site of `2^nj` elements.
    pub fn fixed_shift(sh: u32, qcap: i64, nj: u32) -> Result<NormShape, String> {
        let s = NormShape { mode: NormMode::FixedShift { sh, qcap }, nb: 0, rib: 0, nj, w_q: 0 };
        s.check()?;
        Ok(s)
    }

    /// `HN0` of `F` on `2^nj` elements (`H4`'s element order).
    pub fn hn0_at(f: u32, nj: u32) -> Result<NormShape, String> {
        if !(HEAD_OP_F_MIN..=HEAD_OP_F_MAX).contains(&f) {
            return Err(format!("{NAME_HEAD_OP_FRAC}: F = {f} outside [{HEAD_OP_F_MIN}, {HEAD_OP_F_MAX}]"));
        }
        NormShape::fixed_shift(f.saturating_sub(12), 1i64 << (f.min(12) + 5), nj)
    }

    /// `HN0` of `F` on `256 x 256` (`3 x 2^16 = 196,608` cells).
    pub fn hn0(f: u32) -> Result<NormShape, String> {
        NormShape::hn0_at(f, 16)
    }

    /// VJP Step A at `op_frac in [5, 15]`: `sh_d = 8 + op_frac`, `Qcap_A`.
    pub fn step_a(op_frac: u32, nj: u32) -> Result<NormShape, String> {
        if !(5..=15).contains(&op_frac) {
            return Err(format!("{NAME_NORM_SHAPE}: Step A op_frac {op_frac} outside [5, 15]"));
        }
        NormShape::fixed_shift(8 + op_frac, QCAP_STEP_A, nj)
    }

    pub fn k(&self) -> usize {
        (self.nb + self.rib + self.nj) as usize
    }

    pub fn check(&self) -> Result<(), String> {
        let flat = self.nb == 0 && self.rib == 0 && (1..=24).contains(&self.nj);
        let ok = match self.mode {
            NormMode::Fixed24 => flat,
            NormMode::FixedShift { sh, qcap } => flat && self.w_q == 0 && sh <= 23 && qcap % 2 == 0 && (2..=QCAP_STEP_A).contains(&qcap),
            _ => self.nb >= 1 && self.rib >= 1 && self.nj >= 1 && self.k() <= 24 && (2..=23).contains(&self.w_q),
        };
        if ok { Ok(()) } else { Err(format!("{NAME_NORM_SHAPE}: shape {self:?}")) }
    }

    /// The committed columns: element, row, block, site.
    pub fn cols(&self) -> Vec<NormCol> {
        use NormCol::*;
        let mut v = match self.mode {
            NormMode::Res1 => vec![Q, QLsb, RLo, TOh],
            NormMode::L2 => vec![Q, QLsb, Qle, RLo, RHi, SLo, TOh],
            NormMode::L3 => vec![Q, QLsb, Qle, RLo, RMid, RHi, SLo, SMid, TOh],
            NormMode::Fixed24 => return vec![Q, QLsb, RLo, ROne, SOne],
            NormMode::FixedShift { .. } => return vec![Q, QLsb, RLo],
        };
        v.extend(NormCol::ROW);
        v.extend(NormCol::BLOCK);
        v.extend(match self.mode {
            NormMode::L2 => vec![EsLo, EsHi],
            NormMode::L3 => vec![EsLo, EsMid, EsHi],
            _ => vec![EsLo],
        });
        v.extend(NormCol::SITE);
        v
    }

    /// Cells of the committed columns (no input, no table).
    pub fn cells(&self) -> u64 {
        self.cols().iter().map(|c| 1u64 << c.log_size(self)).sum()
    }
}

/// An atom of the zero-check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormAtom {
    N,
    Ein,
    Rnz,
    Col(NormCol),
}

/// Where every cell of 1 normalizer site sits; `e_in = atom + const`.
#[derive(Clone, Debug, PartialEq)]
pub struct BlockNormLayout {
    pub shape: NormShape,
    pub oracle: u32,
    pub cols: Vec<(NormCol, u64)>,
    pub n: AtomSpec,
    pub e_in: Option<(AtomSpec, i64)>,
    pub row_nz: Option<AtomSpec>,
    pub mask_oracle: u32,
    pub mask_base: u64,
}

fn shape_refused(why: String) -> Refused {
    Refused { site: V4Site::Shape, why }
}

impl BlockNormLayout {
    /// Cell 0 of a committed column.
    pub fn col_offset(&self, c: NormCol) -> Option<u64> {
        self.cols.iter().find(|e| e.0 == c).map(|e| e.1)
    }

    pub fn col_spec(&self, c: NormCol) -> Option<AtomSpec> {
        Some(AtomSpec { oracle: self.oracle, offset: self.col_offset(c)?, log_size: c.log_size(&self.shape) })
    }

    fn need(&self, c: NormCol) -> Result<AtomSpec, String> {
        self.col_spec(c).ok_or_else(|| format!("{NAME_NORM_SHAPE}: no column {c:?}"))
    }

    pub fn check(&self) -> Result<(), String> {
        let s = &self.shape;
        s.check()?;
        let mut want = s.cols();
        let mut have: Vec<NormCol> = self.cols.iter().map(|e| e.0).collect();
        want.sort();
        have.sort();
        if want != have {
            return Err(format!("{NAME_NORM_SHAPE}: columns {have:?}, owed {want:?}"));
        }
        if self.n.log_size as usize != s.k() {
            return Err(format!("{NAME_NORM_SHAPE}: input not a column of 2^{}", s.k()));
        }
        let rb = s.nb + s.rib;
        let fixed = s.mode.is_fixed();
        match (&self.e_in, &self.row_nz) {
            (None, None) if fixed => Ok(()),
            (Some((e, _)), Some(r)) if !fixed && e.log_size <= rb && r.log_size <= rb => Ok(()),
            _ => Err(format!("{NAME_NORM_SHAPE}: row inputs off the {:?} form", s.mode)),
        }
    }

    /// LE words of every public choice.
    pub fn encode(&self) -> Vec<u8> {
        let mut o = Vec::new();
        let s = &self.shape;
        for w in s.mode.words().into_iter().chain([u64::from(s.nb), u64::from(s.rib), u64::from(s.nj), u64::from(s.w_q), u64::from(self.oracle)]) {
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
        spec(&mut o, &self.n);
        if let (Some((e, off)), Some(r)) = (&self.e_in, &self.row_nz) {
            spec(&mut o, e);
            o.extend_from_slice(&off.to_le_bytes());
            spec(&mut o, r);
        }
        o.extend_from_slice(&u64::from(self.mask_oracle).to_le_bytes());
        o.extend_from_slice(&self.mask_base.to_le_bytes());
        o
    }

    /// The zero-check atoms: `N`, `e_in`, `row_nz` (block modes), then the
    /// columns in [`NormShape::cols`] order.
    pub fn atoms(&self) -> Result<Vec<(NormAtom, AtomSpec)>, String> {
        let mut v = vec![(NormAtom::N, self.n)];
        if let (Some((e, _)), Some(r)) = (&self.e_in, &self.row_nz) {
            v.push((NormAtom::Ein, *e));
            v.push((NormAtom::Rnz, *r));
        }
        for c in self.shape.cols() {
            v.push((NormAtom::Col(c), self.need(c)?));
        }
        Ok(v)
    }

    /// The gates, their weights and names (module doc).
    pub fn gates(&self) -> Result<Vec<(&'static str, Weight, Gate)>, String> {
        let atoms = self.atoms()?;
        let ix = |k: NormAtom| atoms.iter().position(|a| a.0 == k).ok_or_else(|| format!("{NAME_NORM_SHAPE}: no atom {k:?}"));
        let c = |col: NormCol| ix(NormAtom::Col(col));
        let s = &self.shape;
        let one = E::one();
        let p24 = p2(24);
        let (n, q, qlsb, rlo) = (ix(NormAtom::N)?, c(NormCol::Q)?, c(NormCol::QLsb)?, c(NormCol::RLo)?);
        let bit = |name: &'static str, a: usize| (name, Weight::Eq, Gate::bit(a));
        if s.mode == NormMode::Fixed24 {
            let (ro, so) = (c(NormCol::ROne)?, c(NormCol::SOne)?);
            let rne = Gate::new().term(one, &[(n, 1)]).term(-p24, &[(q, 1)]).term(p2(23), &[]).term(-one, &[(qlsb, 1)]).term(-one, &[(rlo, 1)]);
            return Ok(vec![bit(G_QLSB_BIT, qlsb), bit(G_ONE_BIT, ro), bit(G_ONE_BIT, so), (G_RNE, Weight::Eq, rne)]);
        }
        if let NormMode::FixedShift { sh, .. } = s.mode {
            let (sv, shalf, is0) = fixed_consts(sh);
            let mut rne = Gate::new().term(one, &[(n, 1)]).term(-fe(sv), &[(q, 1)]).term(-one, &[(rlo, 1)]);
            if shalf != 0 {
                rne = rne.term(fe(shalf), &[]);
            }
            if is0 == 0 {
                rne = rne.term(-one, &[(qlsb, 1)]);
            }
            return Ok(vec![bit(G_QLSB_BIT, qlsb), (G_RNE, Weight::Eq, rne)]);
        }
        let (ein, rnz) = (ix(NormAtom::Ein)?, ix(NormAtom::Rnz)?);
        let off = self.e_in.as_ref().map(|e| e.1).unwrap_or(0);
        let (sh, far, fex, sv, shalf, izr, is0, trow) =
            (c(NormCol::ShCap)?, c(NormCol::IsFar)?, c(NormCol::FarEx)?, c(NormCol::S)?, c(NormCol::SHalf)?, c(NormCol::Izr)?, c(NormCol::IsSh0)?, c(NormCol::TRow)?);
        let (eblk, bnz, tis0, edge, tsig, tq, trv, ts, tsh) =
            (c(NormCol::EBlk)?, c(NormCol::BlkNz)?, c(NormCol::Tis0)?, c(NormCol::Edge)?, c(NormCol::TSig)?, c(NormCol::Tq)?, c(NormCol::Trv)?, c(NormCol::TS)?, c(NormCol::TSh)?);
        let (absq, c2, tsl, rem, xfl, bmo, fl, emax, any) =
            (c(NormCol::AbsQ)?, c(NormCol::C2En)?, c(NormCol::TSlack)?, c(NormCol::Rem)?, c(NormCol::Xfl)?, c(NormCol::Bmo)?, c(NormCol::Fl)?, c(NormCol::EMax)?, c(NormCol::Any)?);
        let toh = c(NormCol::TOh)?;
        let sent = fe(i128::from(SH_SENTINEL));
        let fo = fe(i128::from(off));
        // `(1 - g) a = 0`
        let off_when = |g: usize, a: usize| Gate::new().term(one, &[(a, 1)]).term(-one, &[(g, 1), (a, 1)]);
        let mut gs = vec![bit(G_FAR_BIT, far), (G_FAR_ACTIVE, Weight::Eq, off_when(rnz, far))];
        gs.push((G_SENT_INACTIVE, Weight::Eq, Gate::new().term(one, &[(sh, 1)]).term(-sent, &[]).term(-one, &[(rnz, 1), (sh, 1)]).term(sent, &[(rnz, 1)])));
        gs.push((G_SENT_FAR, Weight::Eq, Gate::new().term(one, &[(far, 1), (sh, 1)]).term(-sent, &[(far, 1)])));
        let key = Gate::new()
            .term(one, &[(rnz, 1), (sh, 1)])
            .term(-one, &[(rnz, 1), (eblk, 1)])
            .term(one, &[(rnz, 1), (ein, 1)])
            .term(fo, &[(rnz, 1)])
            .term(-one, &[(far, 1), (rnz, 1), (sh, 1)])
            .term(one, &[(far, 1), (rnz, 1), (eblk, 1)])
            .term(-one, &[(far, 1), (rnz, 1), (ein, 1)])
            .term(-fo, &[(far, 1), (rnz, 1)]);
        gs.push((G_SH_KEY, Weight::Eq, key));
        let fex_g = Gate::new().term(one, &[(fex, 1)]).term(-one, &[(far, 1), (eblk, 1)]).term(one, &[(far, 1), (ein, 1)]).term(fo + fe(64), &[(far, 1)]);
        gs.push((G_FAR_EX, Weight::Eq, fex_g));
        gs.push(bit(G_RNZ_BIT, rnz));
        gs.push((G_BLK_ROW, Weight::Eq, off_when(bnz, rnz)));
        gs.push(bit(G_TROW_BIT, trow));
        gs.push((G_TROW_ACTIVE, Weight::Eq, off_when(rnz, trow)));
        gs.push((G_TROW_ZERO, Weight::Eq, Gate::new().term(one, &[(bnz, 1), (trow, 1), (izr, 1)]).term(-one, &[(xfl, 1), (trow, 1), (izr, 1)])));
        let in_blk = s.rib + s.nj;
        gs.push((G_TROW_SUM, Weight::Low(in_blk), Gate::new().term(p2_inv(s.nj), &[(trow, 1)]).term(-p2_inv(in_blk), &[(bnz, 1)])));
        let case1 = match s.mode {
            NormMode::Res1 => Gate::new().term(one, &[(tis0, 1), (trow, 1), (sh, 1)]).term(-one, &[(tis0, 1), (trow, 1)]),
            _ => Gate::new().term(one, &[(tis0, 1), (trow, 1)]).term(-one, &[(tis0, 1), (trow, 1), (is0, 1)]),
        };
        gs.push((G_CASE1, Weight::Eq, case1));
        // element
        let (rlimbs, slimbs, qle): (Vec<usize>, Vec<usize>, usize) = match s.mode {
            NormMode::Res1 => (vec![rlo], vec![], qlsb),
            NormMode::L2 => (vec![rlo, c(NormCol::RHi)?], vec![c(NormCol::SLo)?], c(NormCol::Qle)?),
            _ => (vec![rlo, c(NormCol::RMid)?, c(NormCol::RHi)?], vec![c(NormCol::SLo)?, c(NormCol::SMid)?], c(NormCol::Qle)?),
        };
        let mut zeroed = vec![q, qlsb];
        if qle != qlsb {
            zeroed.push(qle);
        }
        zeroed.extend(&rlimbs);
        zeroed.extend(&slimbs);
        for a in zeroed {
            gs.push((G_IZR, Weight::Eq, Gate::new().term(one, &[(izr, 1), (a, 1)])));
        }
        gs.push((G_INACTIVE_N, Weight::Eq, off_when(rnz, n)));
        gs.push(bit(G_QLSB_BIT, qlsb));
        if qle != qlsb {
            gs.push((G_QLE, Weight::Eq, Gate::new().term(one, &[(qle, 1)]).term(-one, &[(qlsb, 1)]).term(one, &[(qlsb, 1), (is0, 1)])));
        }
        let rval = |g: Gate, coef: E, extra: &[(usize, u32)]| -> Gate {
            rlimbs.iter().enumerate().fold(g, |g, (i, &r)| {
                let mut pw = extra.to_vec();
                pw.push((r, 1));
                g.term(coef * p2(24 * i as u32), &pw)
            })
        };
        let rne = Gate::new().term(one, &[(n, 1)]).term(-one, &[(izr, 1), (n, 1)]).term(-one, &[(q, 1), (sv, 1)]).term(one, &[(shalf, 1)]).term(-one, &[(qle, 1)]);
        gs.push((G_RNE, Weight::Eq, rval(rne, -one, &[])));
        gs.push(bit(G_TOH_BIT, toh));
        gs.push((G_TOH_ROW, Weight::Eq, off_when(trow, toh)));
        gs.push((G_TOH_PICK, Weight::Eq, Gate::new().term(one, &[(toh, 1), (q, 1)]).term(-one, &[(toh, 1), (tq, 1)])));
        gs.push((G_TOH_PICK, Weight::Eq, rval(Gate::new().term(-one, &[(toh, 1), (trv, 1)]), one, &[(toh, 1)])));
        gs.push((G_TOH_PICK, Weight::Eq, Gate::new().term(one, &[(toh, 1), (sv, 1)]).term(-one, &[(toh, 1), (ts, 1)])));
        gs.push((G_TOH_PICK, Weight::Eq, Gate::new().term(one, &[(toh, 1), (shalf, 1)]).term(-one, &[(toh, 1), (tsh, 1)])));
        gs.push((G_TOH_SUM, Weight::Low(in_blk), Gate::new().term(one, &[(toh, 1)]).term(-p2_inv(in_blk), &[(c2, 1)])));
        // block
        for (nm, a) in [(G_BLK_BIT, bnz), (G_TIS0_BIT, tis0), (G_EDGE_BIT, edge), (G_TSIG_BIT, tsig), (G_XFL_BIT, xfl), (G_BMO_BIT, bmo)] {
            gs.push(bit(nm, a));
        }
        gs.push((G_EBLK_ZERO, Weight::Eq, off_when(bnz, eblk)));
        let c2g = Gate::new().term(one, &[(c2, 1)]).term(-one, &[(bnz, 1)]).term(one, &[(bnz, 1), (tis0, 1)]).term(one, &[(xfl, 1)]).term(-one, &[(xfl, 1), (tis0, 1)]);
        gs.push((G_C2EN, Weight::Eq, c2g));
        gs.push((G_ABSQ, Weight::Eq, Gate::new().term(one, &[(absq, 1)]).term(-one, &[(tq, 1)]).term(fe(2), &[(tsig, 1), (tq, 1)])));
        let half = fe(1i128 << (s.w_q - 1));
        let h1 = half + one;
        let tslack = Gate::new()
            .term(one, &[(tsl, 1)])
            .term(-one, &[(c2, 1), (absq, 1)])
            .term(h1, &[(c2, 1)])
            .term(one, &[(c2, 1), (edge, 1), (absq, 1)])
            .term(-h1, &[(c2, 1), (edge, 1)]);
        gs.push((G_TSLACK, Weight::Eq, tslack));
        gs.push((G_EDGE_Q, Weight::Eq, Gate::new().term(one, &[(c2, 1), (edge, 1), (absq, 1)]).term(-half, &[(c2, 1), (edge, 1)])));
        let remg = Gate::new().term(one, &[(rem, 1)]).term(-one, &[(trv, 1)]).term(one, &[(tsh, 1)]).term(fe(2), &[(tsig, 1), (trv, 1)]).term(-fe(2), &[(tsig, 1), (tsh, 1)]);
        gs.push((G_REM, Weight::Eq, remg));
        let es: Vec<usize> = match s.mode {
            NormMode::L2 => vec![c(NormCol::EsLo)?, c(NormCol::EsHi)?],
            NormMode::L3 => vec![c(NormCol::EsLo)?, c(NormCol::EsMid)?, c(NormCol::EsHi)?],
            _ => vec![c(NormCol::EsLo)?],
        };
        let mut esg = Gate::new().term(-fe(4), &[(c2, 1), (edge, 1), (rem, 1)]).term(one, &[(c2, 1), (edge, 1), (ts, 1)]).term(one, &[(c2, 1), (edge, 1)]);
        for (i, &a) in es.iter().enumerate() {
            esg = esg.term(p2(24 * i as u32), &[(a, 1)]);
        }
        gs.push((G_EDGE_SLACK, Weight::Eq, esg));
        gs.push((G_XFL_SH0, Weight::Eq, Gate::new().term(one, &[(xfl, 1), (tis0, 1)])));
        gs.push((G_ANY_BLK, Weight::Eq, off_when(any, bnz)));
        gs.push((G_BMO_ACTIVE, Weight::Eq, off_when(bnz, bmo)));
        gs.push((G_XFL_ACTIVE, Weight::Eq, off_when(bnz, xfl)));
        let span = fe(i128::from(FLOOR_SPAN));
        gs.push((G_FL, Weight::Eq, Gate::new().term(one, &[(fl, 1)]).term(-one, &[(bnz, 1), (eblk, 1)]).term(one, &[(bnz, 1), (emax, 1)]).term(-span, &[(bnz, 1)])));
        gs.push((G_BMO_MAX, Weight::Eq, Gate::new().term(one, &[(bmo, 1), (fl, 1)]).term(-span, &[(bmo, 1)])));
        gs.push((G_XFL_FL, Weight::Eq, Gate::new().term(one, &[(xfl, 1), (fl, 1)])));
        gs.push((G_XFL_BMO, Weight::Eq, Gate::new().term(one, &[(xfl, 1), (bmo, 1)])));
        // site
        gs.push(bit(G_ANY_BIT, any));
        gs.push((G_ANY_EMAX, Weight::Eq, off_when(any, emax)));
        let k = s.k() as u32;
        gs.push((G_BMO_SUM, Weight::Low(k), Gate::new().term(p2_inv(in_blk), &[(bmo, 1)]).term(-p2_inv(k), &[(any, 1)])));
        Ok(gs)
    }

    /// The statement of `gates` (plan `Last`).
    pub fn statement_of(&self, gates: Vec<(&'static str, Weight, Gate)>) -> Result<BzcStatement, String> {
        self.check()?;
        let atoms: Vec<AtomSpec> = self.atoms()?.into_iter().map(|a| a.1).collect();
        let weights = gates.iter().map(|g| g.1).collect();
        let zc = ZcStatement::with_atoms(self.mask_oracle, self.mask_base, self.shape.k(), atoms, gates.into_iter().map(|g| g.2).collect(), MaskPlan::Last)?;
        BzcStatement::new(zc, weights)
    }

    pub fn statement(&self) -> Result<BzcStatement, String> {
        self.statement_of(self.gates()?)
    }

    /// The lookups: element on `k`, row on `nb + rib`, block on `nb`.
    pub fn lookups(&self) -> Result<Vec<Lookup>, String> {
        self.check()?;
        let s = &self.shape;
        let (k, rb, nb) = (s.k(), (s.nb + s.rib) as usize, s.nb as usize);
        let one = E::one();
        let a = |c: NormCol| self.need(c).map(Affine::atom);
        let (q, qlsb, rlo) = (self.need(NormCol::Q)?, self.need(NormCol::QLsb)?, self.need(NormCol::RLo)?);
        let qcap = match s.mode {
            NormMode::Fixed24 => Affine::konst(fe(i128::from(QCAP_N8))),
            NormMode::FixedShift { qcap, .. } => Affine::konst(fe(i128::from(qcap))),
            _ => a(NormCol::Qcap)?,
        };
        let h = p2_inv(1);
        let mut out = vec![
            Lookup::range(LU_QCAP, k, qcap.clone().plus(one, q).plus(-one, qlsb).scale(h)),
            Lookup::range(LU_QCAP_TOP, k, qcap.plus(-one, qlsb).plus(-one, q).scale(h)),
        ];
        if let NormMode::FixedShift { sh, .. } = s.mode {
            let (sv, _, is0) = fixed_consts(sh);
            out.push(Lookup::range(LU_R, k, Affine::atom(rlo)));
            let mut s_val = Affine::konst(fe(sv - is0)).plus(-one, rlo);
            if is0 == 0 {
                s_val = s_val.plus(-fe(2), qlsb);
            }
            out.push(Lookup::range(LU_S, k, s_val));
            return Ok(out);
        }
        if s.mode == NormMode::Fixed24 {
            let (ro, so) = (self.need(NormCol::ROne)?, self.need(NormCol::SOne)?);
            out.push(Lookup::range(LU_R_ONE, k, Affine::atom(rlo).plus(-one, ro)));
            let sv = Affine::konst(p2(24)).plus(-fe(2), qlsb).plus(-one, rlo).plus(-one, so);
            out.push(Lookup::range(LU_S_ONE, k, sv));
            return Ok(out);
        }
        let (sv, is0) = (self.need(NormCol::S)?, self.need(NormCol::IsSh0)?);
        let qle = if s.mode == NormMode::Res1 { qlsb } else { self.need(NormCol::Qle)? };
        let rl: Vec<AtomSpec> = match s.mode {
            NormMode::Res1 => vec![rlo],
            NormMode::L2 => vec![rlo, self.need(NormCol::RHi)?],
            _ => vec![rlo, self.need(NormCol::RMid)?, self.need(NormCol::RHi)?],
        };
        let sl: Vec<AtomSpec> = match s.mode {
            NormMode::Res1 => vec![],
            NormMode::L2 => vec![self.need(NormCol::SLo)?],
            _ => vec![self.need(NormCol::SLo)?, self.need(NormCol::SMid)?],
        };
        // `s_val - sum_i 2^(24 i) s_i`, scaled to the top limb
        let mut s_top = Affine::atom(sv).plus(-fe(2), qle).plus(-one, is0);
        for (i, &r) in rl.iter().enumerate() {
            s_top = s_top.plus(-p2(24 * i as u32), r);
        }
        for (i, &x) in sl.iter().enumerate() {
            s_top = s_top.plus(-p2(24 * i as u32), x);
        }
        let s_top = s_top.scale(p2_inv(24 * sl.len() as u32));
        let top_bits = if s.mode == NormMode::L3 { 12 } else { 24 };
        for (i, &r) in rl.iter().enumerate() {
            if i + 1 == rl.len() {
                out.extend(Lookup::narrow(LU_R, k, Affine::atom(r), top_bits));
            } else {
                out.push(Lookup::range(LU_R, k, Affine::atom(r)));
            }
        }
        for &x in &sl {
            out.push(Lookup::range(LU_S, k, Affine::atom(x)));
        }
        out.extend(Lookup::narrow(LU_S, k, s_top, top_bits));
        let tag = norm_shift_tag(s.mode, s.w_q);
        let shift = [NormCol::ShCap, NormCol::S, NormCol::SHalf, NormCol::Qcap, NormCol::IsSh0, NormCol::Izr].iter().map(|&c| a(c)).collect::<Result<_, _>>()?;
        out.push(Lookup::tuple(LU_SHIFT, rb, tag, shift));
        out.extend(Lookup::narrow(LU_FAR, rb, a(NormCol::FarEx)?, 10));
        out.push(Lookup::range(LU_TSLACK, nb, a(NormCol::TSlack)?));
        let es: Vec<NormCol> = match s.mode {
            NormMode::L2 => vec![NormCol::EsLo, NormCol::EsHi],
            NormMode::L3 => vec![NormCol::EsLo, NormCol::EsMid, NormCol::EsHi],
            _ => vec![NormCol::EsLo],
        };
        for (i, &e) in es.iter().enumerate() {
            if i + 1 == es.len() {
                out.extend(Lookup::narrow(LU_EDGE, nb, a(e)?, top_bits));
            } else {
                out.push(Lookup::range(LU_EDGE, nb, a(e)?));
            }
        }
        let fl = self.need(NormCol::Fl)?;
        out.push(Lookup::range(LU_FL, nb, Affine::atom(fl)));
        out.push(Lookup::range(LU_FL_TOP, nb, Affine::konst(fe(i128::from(FLOOR_SPAN))).plus(-one, fl)));
        Ok(out)
    }
}

/// The normalizer's wire: its zero-check proof.
#[derive(Clone, Debug, PartialEq)]
pub struct BlockNormProof {
    pub zc: ZcProof,
}

impl BlockNormProof {
    pub fn encode(&self) -> Vec<u8> {
        let mut o = NORM_WIRE_MAGIC.to_le_bytes().to_vec();
        o.extend(leaf::encode_zc(&self.zc));
        o
    }

    pub fn read(r: &mut leaf::Rd<'_>) -> Option<Self> {
        if r.u64()? != NORM_WIRE_MAGIC {
            return None;
        }
        Some(BlockNormProof { zc: leaf::read_zc(r)? })
    }

    pub fn decode(b: &[u8]) -> Result<Self, Refused> {
        let mut r = leaf::Rd::new(b);
        match Self::read(&mut r) {
            Some(p) if r.done() => Ok(p),
            _ => Err(shape_refused(NAME_NORM_WIRE.to_string())),
        }
    }
}

/// The verifier arm of 1 normalizer site: the layout under [`NORM_STMT`],
/// the masked zero-check, then the lookups for the composed LogUp.
pub fn verify_block_norm<F: FsChain>(ch: &mut F, lay: &BlockNormLayout, pf: &BlockNormProof) -> Result<ArgOut, Refused> {
    let st = lay.statement().map_err(shape_refused)?;
    let lookups = lay.lookups().map_err(shape_refused)?;
    ch.absorb(NORM_STMT, &lay.encode());
    let zc = verify_bzc(ch, &st, &pf.zc)?;
    Ok(ArgOut { zc, lookups })
}

/// The honest integer plan of 1 normalizer site (test-support builds).
#[cfg(any(test, feature = "test-support"))]
pub mod reference {
    use super::*;

    /// `RNE(n / 2^sh)`, ties to even.
    pub fn rne(n: i128, sh: i64) -> i128 {
        if sh <= 0 {
            return n << (-sh);
        }
        let s = 1i128 << sh;
        let (d, r) = (n.div_euclid(s), n.rem_euclid(s));
        match (2 * r).cmp(&s) {
            std::cmp::Ordering::Greater => d + 1,
            std::cmp::Ordering::Less => d,
            std::cmp::Ordering::Equal => d + (d & 1),
        }
    }

    #[derive(Clone, Debug, Default, PartialEq)]
    pub struct NRow {
        pub e_in: i64,
        pub rnz: i128,
        pub sh: i128,
        pub is_far: i128,
        pub far_ex: i128,
        pub s: i128,
        pub s_half: i128,
        pub qcap: i128,
        pub is_sh0: i128,
        pub izr: i128,
        pub t_row: i128,
    }

    #[derive(Clone, Debug, Default, PartialEq)]
    pub struct NElem {
        pub n: i128,
        pub q: i128,
        pub q_lsb: i128,
        pub qle: i128,
        pub r_val: i128,
        pub r_one: i128,
        pub s_one: i128,
        pub t_oh: i128,
    }

    #[derive(Clone, Debug, Default, PartialEq)]
    pub struct NBlock {
        pub e_blk: i128,
        pub blk_nz: i128,
        pub tis0: i128,
        pub edge: i128,
        pub tsig: i128,
        pub tq: i128,
        pub trv: i128,
        pub ts: i128,
        pub tsh: i128,
        pub absq: i128,
        pub c2en: i128,
        pub tslack: i128,
        pub rem: i128,
        pub es: i128,
        pub xfl: i128,
        pub bmo: i128,
        pub fl: i128,
    }

    #[derive(Clone, Debug, PartialEq)]
    pub struct NormPlan {
        pub shape: NormShape,
        pub rows: Vec<NRow>,
        pub elems: Vec<NElem>,
        pub blocks: Vec<NBlock>,
        pub e_max: i128,
        pub any: i128,
    }

    impl NormPlan {
        pub fn rows_of(&self, b: usize) -> std::ops::Range<usize> {
            let n = 1usize << self.shape.rib;
            b * n..(b + 1) * n
        }
        pub fn elems_of_row(&self, r: usize) -> std::ops::Range<usize> {
            let n = 1usize << self.shape.nj;
            r * n..(r + 1) * n
        }

        /// Rows and elements of block `b` at `e_blk` (`sh >= 64` is far).
        pub fn set_block(&mut self, b: usize, e_blk: i128) -> Result<(), String> {
            let s = self.shape;
            self.blocks[b].e_blk = e_blk;
            for r in self.rows_of(b) {
                let row = &mut self.rows[r];
                let (sh, far) = if row.rnz == 0 {
                    (SH_SENTINEL, 0)
                } else {
                    let d = i64::try_from(e_blk).map_err(|e| e.to_string())? - row.e_in;
                    if d >= 64 { (SH_SENTINEL, 1) } else { (d, 0) }
                };
                let t = norm_shift_row(s.mode, s.w_q, sh).ok_or_else(|| format!("{LU_SHIFT}: no key {sh} at row {r}"))?;
                row.sh = t[0];
                row.is_far = far;
                row.far_ex = if far == 1 { e_blk - i128::from(row.e_in) - 64 } else { 0 };
                (row.s, row.s_half, row.qcap, row.is_sh0, row.izr) = (t[1], t[2], t[3], t[4], t[5]);
                let row = row.clone();
                for x in self.elems_of_row(r) {
                    let el = &mut self.elems[x];
                    el.q = if row.izr == 1 { 0 } else { rne(el.n, i64::try_from(row.sh).unwrap()) };
                    el.q_lsb = el.q.rem_euclid(2);
                    el.qle = el.q_lsb * (1 - row.is_sh0);
                    el.r_val = (1 - row.izr) * el.n - el.q * row.s + row.s_half - el.qle;
                }
            }
            Ok(())
        }

        fn floor(&self, b: usize) -> Option<i128> {
            let m = self.shape.mode.sh_min();
            self.rows_of(b).filter(|&r| self.rows[r].rnz == 1).map(|r| i128::from(self.rows[r].e_in + m)).max()
        }

        fn fits(&self, b: usize) -> bool {
            self.rows_of(b).all(|r| self.elems_of_row(r).all(|x| self.elems[x].q.abs() <= self.rows[r].qcap))
        }

        /// The tight witness of block `b` the prover picks: lifted, Case 1 at
        /// the shift floor, else the first element above `2^(W-1)` (interior)
        /// or at it with `4 rem > S` (edge), else the largest `|q|`.
        pub fn pick_tight(&mut self, b: usize) {
            let w = self.shape.w_q;
            let half = 1i128 << (w - 1);
            let rows: Vec<usize> = self.rows_of(b).collect();
            for &r in &rows {
                self.rows[r].t_row = 0;
                for x in self.elems_of_row(r) {
                    self.elems[x].t_oh = 0;
                }
            }
            let floor = self.floor(b);
            let blk = &mut self.blocks[b];
            (blk.tis0, blk.edge, blk.tsig, blk.tq, blk.trv, blk.ts, blk.tsh) = (0, 0, 0, 0, 0, 0, 0);
            if blk.blk_nz == 0 {
                self.finish(b);
                return;
            }
            let first_active = rows.iter().copied().find(|&r| self.rows[r].rnz == 1).unwrap_or(rows[0]);
            if self.blocks[b].xfl == 1 {
                self.rows[first_active].t_row = 1;
            } else if Some(self.blocks[b].e_blk) == floor {
                let m = i128::from(self.shape.mode.sh_min());
                let r = rows.iter().copied().find(|&r| self.rows[r].rnz == 1 && self.rows[r].is_far == 0 && self.rows[r].sh == m).unwrap_or(first_active);
                self.rows[r].t_row = 1;
                self.blocks[b].tis0 = 1;
            } else {
                let live: Vec<(usize, usize)> =
                    rows.iter().filter(|&&r| self.rows[r].rnz == 1 && self.rows[r].izr == 0).flat_map(|&r| self.elems_of_row(r).map(move |x| (r, x))).collect();
                let rem_of = |p: &NormPlan, r: usize, x: usize| {
                    let e = &p.elems[x];
                    (1 - 2 * i128::from(e.q < 0)) * (e.r_val - p.rows[r].s_half)
                };
                let pick = live
                    .iter()
                    .copied()
                    .find(|&(_, x)| self.elems[x].q.abs() > half)
                    .or_else(|| live.iter().copied().find(|&(r, x)| self.elems[x].q.abs() == half && 4 * rem_of(self, r, x) > self.rows[r].s))
                    .or_else(|| live.iter().copied().max_by_key(|&(_, x)| self.elems[x].q.abs()))
                    .unwrap_or((first_active, self.elems_of_row(first_active).start));
                let (r, x) = pick;
                self.rows[r].t_row = 1;
                self.elems[x].t_oh = 1;
                let (q, rv, sv, svh) = (self.elems[x].q, self.elems[x].r_val, self.rows[r].s, self.rows[r].s_half);
                let blk = &mut self.blocks[b];
                (blk.tq, blk.trv, blk.ts, blk.tsh, blk.tsig) = (q, rv, sv, svh, i128::from(q < 0));
                blk.edge = i128::from(q.abs() == half);
            }
            self.finish(b);
        }

        /// The block values that follow from the picked witness.
        pub fn finish(&mut self, b: usize) {
            let half = 1i128 << (self.shape.w_q - 1);
            let e_max = self.e_max;
            let blk = &mut self.blocks[b];
            blk.c2en = (blk.blk_nz - blk.xfl) * (1 - blk.tis0);
            blk.absq = (1 - 2 * blk.tsig) * blk.tq;
            blk.tslack = blk.c2en * (1 - blk.edge) * (blk.absq - half - 1);
            blk.rem = (1 - 2 * blk.tsig) * (blk.trv - blk.tsh);
            blk.es = blk.c2en * blk.edge * (4 * blk.rem - blk.ts - 1);
            blk.fl = blk.blk_nz * (blk.e_blk - e_max + i128::from(FLOOR_SPAN));
        }
    }

    /// The honest plan of `n` (element-major), `e_in` and `rnz` per row;
    /// `force[b]` replaces block `b`'s Option (a) exponent (forgery tests).
    pub fn plan(shape: NormShape, n: &[i128], e_in: &[i64], rnz: &[i128], force: &[Option<i64>]) -> Result<NormPlan, String> {
        shape.check()?;
        let ne = 1usize << shape.k();
        if n.len() != ne {
            return Err(format!("{NAME_NORM_SHAPE}: {} inputs", n.len()));
        }
        let elems: Vec<NElem> = n.iter().map(|&v| NElem { n: v, ..NElem::default() }).collect();
        if shape.mode == NormMode::Fixed24 {
            let mut p = NormPlan { shape, rows: vec![], elems, blocks: vec![], e_max: 0, any: 0 };
            for el in &mut p.elems {
                el.q = rne(el.n, 24);
                el.q_lsb = el.q.rem_euclid(2);
                el.qle = el.q_lsb;
                el.r_val = el.n - (el.q << 24) + (1 << 23) - el.q_lsb;
                el.r_one = i128::from(el.r_val == 1 << 24);
                el.s_one = i128::from((1i128 << 24) - 2 * el.q_lsb - el.r_val == 1 << 24);
            }
            return Ok(p);
        }
        if let NormMode::FixedShift { sh, qcap } = shape.mode {
            let (sv, shalf, is0) = fixed_consts(sh);
            let mut p = NormPlan { shape, rows: vec![], elems, blocks: vec![], e_max: 0, any: 0 };
            for (x, el) in p.elems.iter_mut().enumerate() {
                el.q = rne(el.n, i64::from(sh));
                if el.q.abs() > i128::from(qcap) {
                    return Err(format!("{NAME_HEAD_OP_RANGE}: |q| = {} above Qcap {qcap} at element {x}", el.q.abs()));
                }
                el.q_lsb = el.q.rem_euclid(2);
                el.qle = el.q_lsb * (1 - is0);
                el.r_val = el.n - el.q * sv + shalf - el.qle;
            }
            return Ok(p);
        }
        let nr = 1usize << (shape.nb + shape.rib);
        let nblk = 1usize << shape.nb;
        if e_in.len() != nr || rnz.len() != nr || force.len() != nblk {
            return Err(format!("{NAME_NORM_SHAPE}: row inputs"));
        }
        let rows = (0..nr).map(|r| NRow { e_in: e_in[r], rnz: rnz[r], ..NRow::default() }).collect();
        let mut p = NormPlan { shape, rows, elems, blocks: vec![NBlock::default(); nblk], e_max: 0, any: 0 };
        let mut e_a = vec![None; nblk];
        for b in 0..nblk {
            let Some(fl) = p.floor(b) else { continue };
            p.blocks[b].blk_nz = 1;
            e_a[b] = match force[b] {
                Some(e) => Some(i128::from(e)),
                None => {
                    let mut e = fl;
                    loop {
                        p.set_block(b, e)?;
                        if p.fits(b) {
                            break Some(e);
                        }
                        e += 1;
                        if e > fl + 200 {
                            return Err(format!("{NAME_NORM_SHAPE}: block {b} has no exponent"));
                        }
                    }
                }
            };
        }
        let e_max = e_a.iter().flatten().copied().max();
        p.any = i128::from(e_max.is_some());
        p.e_max = e_max.unwrap_or(0);
        let mut max_seen = false;
        for b in 0..nblk {
            match e_a[b] {
                None => p.set_block(b, 0)?,
                Some(e) => {
                    let lifted = e < p.e_max - i128::from(FLOOR_SPAN);
                    p.set_block(b, if lifted { p.e_max - i128::from(FLOOR_SPAN) } else { e })?;
                    p.blocks[b].xfl = i128::from(lifted);
                    if !max_seen && e == p.e_max {
                        p.blocks[b].bmo = 1;
                        max_seen = true;
                    }
                }
            }
            p.pick_tight(b);
        }
        Ok(p)
    }
}

/// The honest prover: the witness cells and the proof (test-support builds).
#[cfg(any(test, feature = "test-support"))]
pub mod prover {
    use super::reference::NormPlan;
    use super::*;
    use crate::fasr_next::b1_k17::bzc::prover::prove_bzc;
    use crate::fasr_next::field::{ChallengeField, B, P};
    use crate::fasr_next::nonneg_div::leaf::check::SparseCells;
    use crate::tv::deg5_zc::prover::{oracle_cell_map, ZcMasks};

    /// The cells of every atom, in [`BlockNormLayout::atoms`] order.
    #[derive(Clone, Debug, PartialEq)]
    pub struct NormWitness {
        pub cols: Vec<(NormAtom, AtomSpec, Vec<B>)>,
    }

    impl NormWitness {
        pub fn col_mut(&mut self, k: NormAtom) -> Option<&mut Vec<B>> {
            self.cols.iter_mut().find(|c| c.0 == k).map(|c| &mut c.2)
        }
        pub fn zc_cols(&self) -> Vec<Vec<B>> {
            self.cols.iter().map(|c| c.2.clone()).collect()
        }
    }

    pub fn b(v: i128) -> B {
        fe(v).coords()[0]
    }

    /// `n` limbs of 24 bits, the top one the rest (any sign).
    pub fn limbs(v: i128, n: usize) -> Vec<i128> {
        let mut out = Vec::with_capacity(n);
        let mut rest = v;
        for _ in 0..n - 1 {
            let lo = rest.rem_euclid(1 << 24);
            out.push(lo);
            rest = (rest - lo) >> 24;
        }
        out.push(rest);
        out
    }

    /// The cells of `plan` on `lay` (`e_in` cells hold `e_in - off`).
    pub fn witness(lay: &BlockNormLayout, plan: &NormPlan) -> Result<NormWitness, String> {
        let s = lay.shape;
        let mut cols = Vec::new();
        let lim = s.mode.limbs();
        for (key, spec) in lay.atoms()? {
            let per_row = |log: u32, f: &dyn Fn(&reference::NRow) -> i128| -> Vec<B> {
                let per = (s.nb + s.rib - log) as usize;
                (0..1usize << log).map(|i| b(f(&plan.rows[i << per]))).collect()
            };
            let el = |f: &dyn Fn(&reference::NElem) -> i128| -> Vec<B> { plan.elems.iter().map(|e| b(f(e))).collect() };
            let blk = |f: &dyn Fn(&reference::NBlock) -> i128| -> Vec<B> { plan.blocks.iter().map(|e| b(f(e))).collect() };
            let s_val = |e: &reference::NElem, r: &reference::NRow| r.s - 2 * e.qle - r.is_sh0 - e.r_val;
            let rows_of_el = |f: &dyn Fn(&reference::NElem, &reference::NRow) -> i128| -> Vec<B> {
                plan.elems.iter().enumerate().map(|(x, e)| b(f(e, &plan.rows[x >> s.nj]))).collect()
            };
            let v: Vec<B> = match key {
                NormAtom::N => el(&|e| e.n),
                NormAtom::Ein => {
                    let off = lay.e_in.as_ref().map(|e| e.1).unwrap_or(0);
                    per_row(spec.log_size, &|r| i128::from(r.e_in - off))
                }
                NormAtom::Rnz => per_row(spec.log_size, &|r| r.rnz),
                NormAtom::Col(c) => {
                    use NormCol::*;
                    match c {
                        Q => el(&|e| e.q),
                        QLsb => el(&|e| e.q_lsb),
                        Qle => el(&|e| e.qle),
                        RLo if s.mode == NormMode::Fixed24 || lim == 1 => el(&|e| e.r_val),
                        RLo => el(&|e| limbs(e.r_val, lim)[0]),
                        RMid => el(&|e| limbs(e.r_val, lim)[1]),
                        RHi => el(&|e| limbs(e.r_val, lim)[lim - 1]),
                        SLo => rows_of_el(&|e, r| limbs(s_val(e, r), lim)[0]),
                        SMid => rows_of_el(&|e, r| limbs(s_val(e, r), lim)[1]),
                        ROne => el(&|e| e.r_one),
                        SOne => el(&|e| e.s_one),
                        TOh => el(&|e| e.t_oh),
                        ShCap => per_row(spec.log_size, &|r| r.sh),
                        IsFar => per_row(spec.log_size, &|r| r.is_far),
                        FarEx => per_row(spec.log_size, &|r| r.far_ex),
                        S => per_row(spec.log_size, &|r| r.s),
                        SHalf => per_row(spec.log_size, &|r| r.s_half),
                        Qcap => per_row(spec.log_size, &|r| r.qcap),
                        IsSh0 => per_row(spec.log_size, &|r| r.is_sh0),
                        Izr => per_row(spec.log_size, &|r| r.izr),
                        TRow => per_row(spec.log_size, &|r| r.t_row),
                        EBlk => blk(&|k| k.e_blk),
                        BlkNz => blk(&|k| k.blk_nz),
                        Tis0 => blk(&|k| k.tis0),
                        Edge => blk(&|k| k.edge),
                        TSig => blk(&|k| k.tsig),
                        Tq => blk(&|k| k.tq),
                        Trv => blk(&|k| k.trv),
                        TS => blk(&|k| k.ts),
                        TSh => blk(&|k| k.tsh),
                        AbsQ => blk(&|k| k.absq),
                        C2En => blk(&|k| k.c2en),
                        TSlack => blk(&|k| k.tslack),
                        Rem => blk(&|k| k.rem),
                        EsLo if lim == 1 => blk(&|k| k.es),
                        EsLo => blk(&|k| limbs(k.es, lim)[0]),
                        EsMid => blk(&|k| limbs(k.es, lim)[1]),
                        EsHi => blk(&|k| limbs(k.es, lim)[lim - 1]),
                        Xfl => blk(&|k| k.xfl),
                        Bmo => blk(&|k| k.bmo),
                        Fl => blk(&|k| k.fl),
                        EMax => vec![b(plan.e_max)],
                        Any => vec![b(plan.any)],
                    }
                }
            };
            if v.len() != 1usize << spec.log_size {
                return Err(format!("{NAME_NORM_SHAPE}: {key:?} of {} cells", v.len()));
            }
            cols.push((key, spec, v));
        }
        Ok(NormWitness { cols })
    }

    pub fn masks(st: &BzcStatement, seed: u64) -> Result<ZcMasks, String> {
        let plan = st.zc.resolve().map_err(|r| r.why)?;
        let mut r = crate::tv::SplitMix(seed);
        ZcMasks::from_fn(&plan, st.zc.nf, || B::from(r.next_u64() % P))
    }

    /// The witness and mask cells into `cells`.
    pub fn commit(st: &BzcStatement, w: &NormWitness, masks: &ZcMasks, cells: &mut SparseCells) -> Result<(), String> {
        for (_, spec, v) in &w.cols {
            cells.put_spec(spec, v);
        }
        cells.merge(&oracle_cell_map(&st.zc, &w.zc_cols(), masks)?);
        Ok(())
    }

    /// The prover in the verifier's event order (the layout absorb first).
    pub fn prove<F: FsChain>(ch: &mut F, lay: &BlockNormLayout, st: &BzcStatement, w: &NormWitness, masks: &ZcMasks) -> Result<BlockNormProof, String> {
        ch.absorb(NORM_STMT, &lay.encode());
        Ok(BlockNormProof { zc: prove_bzc(ch, st, &w.zc_cols(), masks)? })
    }
}

#[cfg(test)]
mod tests {
    use super::prover::*;
    use super::reference::{plan, rne, NormPlan};
    use super::*;
    use crate::fasr_next::b1_k17::bzc::prover::violations;
    use crate::fasr_next::field::ChallengeField;
    use crate::fasr_next::fs::Blake3Chain;
    use crate::fasr_next::nonneg_div::leaf::check::{balance, put_multiplicities, SparseCells};
    use crate::fasr_next::nonneg_div::leaf::{LuChal, Term};
    use crate::tv::deg5_zc::prover::{check_closings, NAME_ZC_CLOSE};
    use ark_ff::Field;

    const DATA: u32 = 11;
    const ROOT: Tag = Tag::new(b"b3/test_root");

    fn chain(cells: &SparseCells) -> Blake3Chain {
        let mut ch = Blake3Chain::new(b"b3-norm-test", 7, E::FIELD_ID, &[0u8; 32]);
        ch.absorb(ROOT, &cells.root());
        ch
    }

    /// Columns packed from 0, `N` at `2^14`, `e_in` at `2^15`, `row_nz` at
    /// `2^15 + 2^10`, the mask from `2^16`.
    fn layout(shape: NormShape) -> BlockNormLayout {
        let mut cols = Vec::new();
        let mut at = 0u64;
        for c in shape.cols() {
            let n = 1u64 << c.log_size(&shape);
            at = at.div_ceil(n) * n;
            cols.push((c, at));
            at += n;
        }
        assert!(at <= 1 << 14);
        let n = AtomSpec { oracle: DATA, offset: 1 << 14, log_size: shape.k() as u32 };
        let rb = shape.nb + shape.rib;
        let (e_in, row_nz) = if shape.mode.is_fixed() {
            (None, None)
        } else {
            (Some((AtomSpec { oracle: DATA, offset: 1 << 15, log_size: rb }, -3)), Some(AtomSpec { oracle: DATA, offset: (1 << 15) + (1 << 10), log_size: rb }))
        };
        BlockNormLayout { shape, oracle: DATA, cols, n, e_in, row_nz, mask_oracle: DATA, mask_base: 1 << 16 }
    }

    /// Range at `2^24`, `NormShift` at `2^20`.
    fn tables(shape: NormShape, rows: Option<Vec<Vec<i128>>>) -> Vec<TableSpec> {
        let m = |at: u64, log: u32| AtomSpec { oracle: DATA, offset: at, log_size: log };
        let mut t = vec![TableSpec::range24(m(1 << 24, 24))];
        if !shape.mode.is_fixed() {
            let mut sh = norm_shift_table(shape.mode, shape.w_q, m(1 << 20, 6));
            if let Some(r) = rows {
                sh = TableSpec::tuple("NormShift", norm_shift_tag(shape.mode, shape.w_q), 6, r, sh.mult);
            }
            t.push(sh);
        }
        t
    }

    type Edit<'a> = &'a dyn Fn(&mut Vec<(&'static str, Weight, Gate)>, &mut Vec<Lookup>);

    fn no_edit(_: &mut Vec<(&'static str, Weight, Gate)>, _: &mut Vec<Lookup>) {}

    /// The composed check: cells, prove, verify, every closing and the LogUp
    /// balance; `edit` changes the gates or lookups (mutants).
    fn verdict_w(lay: &BlockNormLayout, w: &NormWitness, edit: Edit, tabs: &[TableSpec]) -> Result<(usize, usize), String> {
        let (mut gates, mut lus) = (lay.gates()?, lay.lookups()?);
        edit(&mut gates, &mut lus);
        let st = lay.statement_of(gates)?;
        let mutant = st.encode() != lay.statement()?.encode();
        let masks = masks(&st, 0x6E6F_726D)?;
        let mut cells = SparseCells::default();
        commit(&st, w, &masks, &mut cells)?;
        let _ = put_multiplicities(&mut cells, &lus, tabs);
        let pf = prove(&mut chain(&cells), lay, &st, w, &masks)?;
        let mut vch = chain(&cells);
        let zc = if mutant {
            vch.absorb(NORM_STMT, &lay.encode());
            verify_bzc(&mut vch, &st, &pf.zc).map_err(|r| format!("verifier: {}", r.why))?
        } else {
            verify_block_norm(&mut vch, lay, &pf).map_err(|r| format!("verifier: {}", r.why))?.zc
        };
        let lc = LuChal::squeeze(&mut vch);
        let n = check_closings(&cells, &zc)?;
        Ok((n, balance(&cells, &lus, tabs, &lc)?))
    }

    fn verdict(p: &NormPlan, edit: Edit, tabs: &[TableSpec]) -> Result<(usize, usize), String> {
        let lay = layout(p.shape);
        verdict_w(&lay, &witness(&lay, p)?, edit, tabs)
    }

    fn broken_w(lay: &BlockNormLayout, w: &NormWitness) -> Vec<&'static str> {
        let gs = lay.gates().unwrap();
        let names: Vec<&'static str> = gs.iter().map(|g| g.0).collect();
        let st = lay.statement_of(gs).unwrap();
        let mut v = violations(&st, &names, &w.zc_cols());
        v.dedup();
        v
    }

    fn broken(p: &NormPlan) -> Vec<&'static str> {
        let lay = layout(p.shape);
        broken_w(&lay, &witness(&lay, p).unwrap())
    }

    fn off_table(name: &str) -> String {
        format!("{name}: key off its table at row ")
    }

    fn drop_gate(name: &'static str) -> impl Fn(&mut Vec<(&'static str, Weight, Gate)>, &mut Vec<Lookup>) {
        move |g, _| g.retain(|x| x.0 != name)
    }

    fn drop_lookup(name: &'static str) -> impl Fn(&mut Vec<(&'static str, Weight, Gate)>, &mut Vec<Lookup>) {
        move |_, l| l.retain(|x| x.name != name)
    }

    const L2T: NormShape = NormShape { mode: NormMode::L2, nb: 2, rib: 2, nj: 2, w_q: 23 };
    const L3T: NormShape = NormShape { mode: NormMode::L3, nb: 1, rib: 2, nj: 2, w_q: 23 };
    const R1T: NormShape = NormShape { mode: NormMode::Res1, nb: 1, rib: 2, nj: 2, w_q: 22 };
    const F24T: NormShape = NormShape { mode: NormMode::Fixed24, nb: 0, rib: 0, nj: 3, w_q: 23 };

    /// 4 blocks of 4 rows of 4. Block 0: Case 2 interior at `e = 18` (row 0),
    /// a far row, an inactive row, a flushed row (`sh = 53`); block 1: Case
    /// 1 (`e = 15`); block 2: lifted from `0` to `12`; block 3: Case 2 edge at
    /// `e = 14` (`N = 2^40 + 2^16 + 1` at `e_in = -4`).
    fn plan_l2() -> NormPlan {
        let mut n = vec![0i128; 64];
        n[0..4].copy_from_slice(&[(1 << 40) + 3 * (1 << 30), 5, -7, 0]);
        n[4..8].copy_from_slice(&[1, -1, 0, 3]);
        n[12..16].copy_from_slice(&[1 << 30, 0, 0, 1]);
        n[16..20].copy_from_slice(&[1 << 20, -3, 9, 0]);
        n[20..24].copy_from_slice(&[77, 0, 0, -1]);
        n[32..36].copy_from_slice(&[100, -3, 0, 7]);
        n[48..52].copy_from_slice(&[(1 << 40) + (1 << 16) + 1, 3, -(1 << 20), 0]);
        n[52..56].copy_from_slice(&[12, 0, 0, 5]);
        let e_in = [0, -60, 5, -35, 15, 13, 12, 14, 0, 0, 0, 0, -4, -4, -4, -4];
        let rnz = [1, 1, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0];
        plan(L2T, &n, &e_in, &rnz, &[None; 4]).unwrap()
    }

    /// Block 0: Case 1 at `e = 55` (row 0, `sh = 0`) with rows at `sh = 55`;
    /// block 1: Case 2 interior at `e = 55` (`sh = 25`).
    fn plan_l3() -> NormPlan {
        let mut n = vec![0i128; 32];
        n[0..4].copy_from_slice(&[1 << 23, -5, 3, 0]);
        n[4..8].copy_from_slice(&[1 << 60, (1 << 59) + 12_345, -(1 << 58), 7]);
        n[8..12].copy_from_slice(&[1 << 24, 0, -1, 0]);
        n[16..20].copy_from_slice(&[(1 << 47) + 5 * (1 << 30), 9, 0, -2]);
        let e_in = [55, 0, 0, 0, 30, 30, 30, 30];
        let rnz = [1, 1, 1, 0, 1, 0, 0, 0];
        plan(L3T, &n, &e_in, &rnz, &[None; 2]).unwrap()
    }

    /// Block 0: Case 1 at `sh = 1` (`e_in = 3`); block 1: lifted to `sh = 24`
    /// (flushed exactly).
    fn plan_res1() -> NormPlan {
        let mut n = vec![0i128; 32];
        n[0..4].copy_from_slice(&[1 << 23, -(1 << 22), 5, 0]);
        n[4..8].copy_from_slice(&[3, 0, 0, -1]);
        n[16..20].copy_from_slice(&[1 << 23, -(1 << 23), 1, 0]);
        let e_in = [3, 3, 3, 3, -26, -26, -26, -26];
        let rnz = [1, 1, 0, 0, 1, 0, 0, 0];
        plan(R1T, &n, &e_in, &rnz, &[None; 2]).unwrap()
    }

    fn plan_f24() -> NormPlan {
        let t24 = 1i128 << 24;
        let n = [2 * t24 + (1 << 23), 2 * t24 - (1 << 23), i128::from(QCAP_N8) * t24, -i128::from(QCAP_N8) * t24, 12_345, -1, 0, (1i128 << 47) + (1 << 23) + 1];
        plan(F24T, &n, &[], &[], &[]).unwrap()
    }

    /// 16 inputs of a fixed-shift site (`nj = 4`): `+-Qcap` exact, ties of
    /// both signs, 1 ulp each side of 0, and values just under a tie.
    fn plan_fixed(s: NormShape) -> NormPlan {
        let NormMode::FixedShift { sh, qcap } = s.mode else { unreachable!() };
        let (sv, half, _) = fixed_consts(sh);
        let qc = i128::from(qcap);
        let n = [
            qc * sv,
            -qc * sv,
            0,
            1,
            -1,
            3 * sv + half,
            5 * sv + half,
            -(3 * sv + half),
            7 * sv - 1,
            (qc - 1) * sv + half - 1,
            (qc / 3) * sv + 17,
            -(qc / 5) * sv - 3,
            sv,
            -sv,
            2 * sv + 1,
            half,
        ];
        plan(s, &n, &[], &[], &[]).unwrap()
    }

    /// (author: Deepak Buddha) `RNE` ties, the `NormShift` rows of every mode
    /// and the census cells of `HN1` and `HN2`.
    #[test]
    fn block_rne_norm_tables_and_census() {
        assert_eq!((rne(5, 1), rne(7, 1), rne(-5, 1), rne(6, 2), rne(10, 2), rne(-7, 0)), (2, 4, -2, 2, 2, -7));
        assert_eq!(norm_shift_row(NormMode::L2, 23, 0), Some([0, 1, 0, 1 << 23, 1, 0]));
        assert_eq!(norm_shift_row(NormMode::L2, 23, 39), Some([39, 1 << 39, 1 << 38, 1 << 23, 0, 0]));
        assert_eq!(norm_shift_row(NormMode::L2, 23, 47), Some([47, 1 << 47, 1 << 46, 1 << 15, 0, 0]));
        assert_eq!(norm_shift_row(NormMode::L2, 23, 48), Some([48, 0, 0, 0, 0, 1]));
        assert_eq!(norm_shift_row(NormMode::L3, 23, 55), Some([55, 1 << 55, 1 << 54, 128, 0, 0]));
        let half_p = (1i128 << 63) - (1 << 31);
        for mode in [NormMode::L2, NormMode::L3] {
            for sh in 0..=mode.sh_max() {
                let t = norm_shift_row(mode, 23, sh).unwrap();
                assert!(t[3] * t[1] <= 1 << 62 && t[3] * t[1] + t[1] < half_p, "{mode:?} sh {sh}: no wrap");
                if sh >= 62 - 23 {
                    assert!(rne((1 << 62) - 1, sh) <= t[3], "{mode:?} sh {sh}: |N| < 2^62 fits Qcap");
                }
            }
        }
        assert_eq!(norm_shift_row(NormMode::Res1, 22, 0), None);
        assert_eq!(norm_shift_row(NormMode::Res1, 22, 24), Some([24, 0, 0, 0, 0, 1]));
        let r = norm_shift_rows(NormMode::Res1, 22);
        assert_eq!((r.len(), r[0].clone(), r[23][3]), (64, vec![63, 0, 0, 0, 0, 1], 1 << 22));
        assert_eq!(NormShape::HN1.cells(), 9 * (1 << 16) + 9 * (1 << 8) + 19 * 2 + 2);
        assert_eq!(NormShape::HN2.cells(), 7 * (1 << 16) + 9 * (1 << 8) + 18 * 2 + 2);
    }

    /// (author: Deepak Buddha) Every mode: the honest plan meets every gate,
    /// proves, verifies, closes and balances; the `L2` plan covers both
    /// Option (a) cases, the edge case, a lifted block, a far, an inactive
    /// and a flushed row.
    #[test]
    fn block_rne_norm_honest_round_trip_every_mode() {
        let p = plan_l2();
        let blk: Vec<(i128, i128, i128, i128, i128)> = p.blocks.iter().map(|b| (b.e_blk, b.tis0, b.edge, b.xfl, b.bmo)).collect();
        assert_eq!(blk, vec![(18, 0, 0, 0, 1), (15, 1, 0, 0, 0), (12, 0, 0, 1, 0), (14, 0, 1, 0, 0)]);
        assert_eq!((p.rows[1].is_far, p.rows[1].far_ex, p.rows[3].izr, p.rows[2].sh, p.blocks[3].es), (1, 14, 1, 63, 3));
        for p in [plan_l2(), plan_l3(), plan_res1(), plan_f24()] {
            assert!(broken(&p).is_empty(), "{:?}: {:?}", p.shape.mode, broken(&p));
            let (n, rows) = verdict(&p, &no_edit, &tables(p.shape, None)).unwrap_or_else(|e| panic!("{:?}: {e}", p.shape.mode));
            let lay = layout(p.shape);
            assert_eq!(n, 1 + lay.atoms().unwrap().len());
            assert_eq!(rows, lay.lookups().unwrap().iter().map(|l| 1usize << l.k).sum::<usize>());
        }
    }

    /// (author: Deepak Buddha) `F-wrap-bwd` (3): at `sh = 55` (`Qcap = 128`),
    /// `q + 2^9` wraps `2^9 2^55 = 2^32 - 1 mod p` into `r_val` and meets every
    /// gate; `NormQcapRange` refuses it, the mutant without the `Qcap - q_lsb
    /// - q_half` leaf accepts it.
    #[test]
    fn f_wrap_bwd_qcap_wrap_at_sh_55_is_refused() {
        let mut p = plan_l3();
        let x = 4;
        assert_eq!((p.rows[1].sh, p.rows[1].qcap, p.elems[x].q), (55, 128, 32));
        let el = &mut p.elems[x];
        el.q += 1 << 9;
        el.r_val -= (1i128 << 32) - 1;
        assert!(el.r_val >= 0);
        assert!(broken(&p).is_empty(), "{:?}", broken(&p));
        let tabs = tables(L3T, None);
        assert_eq!(verdict(&p, &no_edit, &tabs).unwrap_err(), format!("{}{x}", off_table(LU_QCAP_TOP)));
        assert!(verdict(&p, &drop_lookup(LU_QCAP_TOP), &tabs).is_ok(), "mutant without the Qcap - q_lsb - q_half leaf");
    }

    /// (author: Deepak Buddha) `F-wrap-bwd` (4): at `sh = 0`, `q = N - 1`
    /// gives `r_val = 1`, `s_val = -1`, refused at the `s` top limb
    /// (`NormShift0Uniq`); the mutant whose `s_val` drops `- is_sh0` accepts.
    #[test]
    fn f_wrap_bwd_shift_zero_forgery_is_refused() {
        let mut p = plan_l2();
        let x = 16;
        assert_eq!((p.rows[4].sh, p.rows[4].is_sh0, p.elems[x].q), (0, 1, 1 << 20));
        let el = &mut p.elems[x];
        el.q -= 1;
        el.q_lsb = el.q.rem_euclid(2);
        el.r_val = 1;
        assert!(broken(&p).is_empty(), "{:?}", broken(&p));
        let tabs = tables(L2T, None);
        assert_eq!(verdict(&p, &no_edit, &tabs).unwrap_err(), format!("{}{x}", off_table(LU_S)));
        let lay = layout(L2T);
        let is0 = lay.col_spec(NormCol::IsSh0).unwrap();
        let no_sh0 = move |_: &mut Vec<(&'static str, Weight, Gate)>, l: &mut Vec<Lookup>| {
            for lu in l.iter_mut().filter(|lu| lu.name == LU_S) {
                for part in &mut lu.parts {
                    part.terms.retain(|t| !matches!(t, Term::Atom(a, _) if *a == is0));
                }
            }
        };
        let mut w = witness(&lay, &p).unwrap();
        let slo = w.col_mut(NormAtom::Col(NormCol::SLo)).unwrap();
        for y in p.elems_of_row(4) {
            let e = &p.elems[y];
            slo[y] = b(limbs(1 - 2 * e.qle - e.r_val, 2)[0]);
        }
        assert!(verdict_w(&lay, &w, &no_sh0, &tabs).is_ok(), "mutant without - is_sh0");
    }

    /// (author: Deepak Buddha) `F-wrap-bwd` (5): the honest `N8` ties
    /// (`r_val = 2^24`, `s_val = 2^24`) and `Qcap = 2^23 + 64` are accepted,
    /// the mutant without `r_one` refuses the `r` tie; the honest `Res1` rows
    /// at `sh = 24` are accepted, the mutant table with the cutoff at
    /// `sh >= 25` refuses them.
    #[test]
    fn f_wrap_bwd_sh_24_ties_are_accepted() {
        let p = plan_f24();
        assert_eq!((p.elems[0].r_val, p.elems[0].r_one, p.elems[1].s_one, p.elems[2].q), (1 << 24, 1, 1, i128::from(QCAP_N8)));
        let tabs = tables(F24T, None);
        assert!(verdict(&p, &no_edit, &tabs).is_ok());
        let lay = layout(F24T);
        let ro = lay.col_spec(NormCol::ROne).unwrap();
        let no_r_one = move |_: &mut Vec<(&'static str, Weight, Gate)>, l: &mut Vec<Lookup>| {
            for lu in l.iter_mut().filter(|lu| lu.name == LU_R_ONE) {
                lu.parts[0].terms.retain(|t| !matches!(t, Term::Atom(a, _) if *a == ro));
            }
        };
        assert_eq!(verdict(&p, &no_r_one, &tabs).unwrap_err(), format!("{}0", off_table(LU_R_ONE)));
        let r = plan_res1();
        assert_eq!((r.blocks[1].xfl, r.rows[4].sh, r.rows[4].izr, r.elems[16].q), (1, 24, 1, 0));
        assert!(verdict(&r, &no_edit, &tables(R1T, None)).is_ok());
        let mut rows = norm_shift_rows(NormMode::Res1, 22);
        rows[24] = vec![24, 1 << 24, 1 << 23, 1 << 22, 0, 0];
        assert_eq!(verdict(&r, &no_edit, &tables(R1T, Some(rows))).unwrap_err(), format!("{}4", off_table(LU_SHIFT)));
    }

    /// (author: Deepak Buddha) `F-scale-bwd` (2a): `is_zero_row = 1` on an
    /// active row at `sh = 13` is refused by `NormShiftLookup`; a fake
    /// `is_far = 1` at `sh = 13` by `NormFarRange`, which the mutant without
    /// the `far_excess` leaves accepts.
    #[test]
    fn f_scale_bwd_false_zero_row_is_refused() {
        let base = plan_l2();
        let r = 7;
        assert_eq!((base.rows[r].sh, base.rows[r].t_row), (1, 0));
        let tabs = tables(L2T, None);
        let zero_row = |p: &mut NormPlan, far: i128| {
            let row = &mut p.rows[r];
            (row.s, row.s_half, row.qcap, row.is_sh0, row.izr) = (0, 0, 0, 0, 1);
            if far == 1 {
                (row.sh, row.is_far, row.far_ex) = (i128::from(SH_SENTINEL), 1, 15 - i128::from(row.e_in) - 64);
            }
            for x in p.elems_of_row(r) {
                let el = &mut p.elems[x];
                (el.q, el.q_lsb, el.qle, el.r_val) = (0, 0, 0, 0);
            }
        };
        let mut p = base.clone();
        zero_row(&mut p, 0);
        assert!(broken(&p).is_empty(), "{:?}", broken(&p));
        assert_eq!(verdict(&p, &no_edit, &tabs).unwrap_err(), format!("{}{r}", off_table(LU_SHIFT)));
        let mut f = base;
        zero_row(&mut f, 1);
        assert!(broken(&f).is_empty(), "{:?}", broken(&f));
        assert_eq!(verdict(&f, &no_edit, &tabs).unwrap_err(), format!("{}{r}", off_table(LU_FAR)));
        assert!(verdict(&f, &drop_lookup(LU_FAR), &tabs).is_ok(), "mutant without far_excess");
    }

    /// The single-row boundary site of `F-scale-bwd` (2b): `N` at element 0,
    /// `e_in = 0`, block 1 empty, block 0's exponent forced to `e`.
    fn boundary(n0: i128, e: i64) -> NormPlan {
        let mut n = vec![0i128; 32];
        n[0] = n0;
        n[1] = 3;
        let rnz = [1, 0, 0, 0, 0, 0, 0, 0];
        plan(L3T.with_mode(NormMode::L2), &n, &[0; 8], &rnz, &[Some(e), None]).unwrap()
    }

    impl NormShape {
        fn with_mode(mut self, m: NormMode) -> Self {
            self.mode = m;
            self
        }
    }

    /// (author: Deepak Buddha) `F-scale-bwd` (2b), the `|N| = 2^40`, `W_q =
    /// 23` boundary: `+-2^40` and `2^40 + 2^16` take `e = 17` and refuse `e =
    /// 18` at `edge_slack`; `2^40 + 2^16 + 1` refuses `e = 17` at
    /// `NormQcapRange` and takes `e = 18`; the mutant without the
    /// `edge_slack` leaves accepts `e = 18` on `2^40`.
    #[test]
    fn f_scale_bwd_two_pow_40_boundary_kat() {
        let s = L3T.with_mode(NormMode::L2);
        let tabs = tables(s, None);
        let t40 = 1i128 << 40;
        for (n0, good, bad, why) in [(t40, 17, 18, LU_EDGE), (-t40, 17, 18, LU_EDGE), (t40 + (1 << 16), 17, 18, LU_EDGE), (t40 + (1 << 16) + 1, 18, 17, LU_QCAP_TOP)] {
            let ok = boundary(n0, good);
            assert!(broken(&ok).is_empty(), "{n0} at {good}: {:?}", broken(&ok));
            assert!(verdict(&ok, &no_edit, &tabs).is_ok(), "{n0} at {good}");
            let no = boundary(n0, bad);
            let err = verdict(&no, &no_edit, &tabs).unwrap_err();
            assert!(err.starts_with(&off_table(why)), "{n0} at {bad}: {err}");
        }
        let no = boundary(t40, 18);
        assert_eq!((no.blocks[0].edge, no.blocks[0].es), (1, -(1 << 18) - 1));
        assert!(verdict(&no, &drop_lookup(LU_EDGE), &tabs).is_ok(), "mutant without edge_slack");
    }

    /// (author: Deepak Buddha) `F-scale-bwd` (2c): at `e = 18` on `2^40`
    /// (`|q| = 2^22`), `tight_sig = (1 - A / q) / 2` with `A = 2^22 + 1` makes
    /// `abs_tight_q = A` and `tight_slack = 0`; only `TightSigBool` refuses
    /// it, the mutant without that gate accepts it.
    #[test]
    fn f_scale_bwd_non_boolean_tight_sig_is_refused() {
        let s = L3T.with_mode(NormMode::L2);
        let mut p = boundary(1 << 40, 18);
        let blk = &mut p.blocks[0];
        (blk.edge, blk.es) = (0, 0);
        let lay = layout(s);
        let mut w = witness(&lay, &p).unwrap();
        let tq = fe(p.blocks[0].tq);
        let a = fe((1 << 22) + 1);
        let tsig = (E::one() - a * tq.inverse().unwrap()) * p2_inv(1);
        let rem = (E::one() - fe(2) * tsig) * (fe(p.blocks[0].trv) - fe(p.blocks[0].tsh));
        for (c, v) in [(NormCol::TSig, tsig), (NormCol::AbsQ, a), (NormCol::TSlack, fe(0)), (NormCol::Rem, rem)] {
            w.col_mut(NormAtom::Col(c)).unwrap()[0] = v.coords()[0];
        }
        assert_eq!(broken_w(&lay, &w), vec![G_TSIG_BIT]);
        let tabs = tables(s, None);
        assert_eq!(verdict_w(&lay, &w, &no_edit, &tabs).unwrap_err(), format!("{NAME_ZC_CLOSE}: sigma"));
        assert!(verdict_w(&lay, &w, &drop_gate(G_TSIG_BIT), &tabs).is_ok(), "mutant without TightSigBool");
    }

    /// (author: Deepak Buddha) `F-scale-bwd` (2d): block 3 lifted to `e + 1`
    /// through a false `xfl = 1` breaks `xfl fl = 0`, which the mutant drops;
    /// `blk_max_oh` moved to a non-max block breaks `blk_max_oh (fl - 6)`.
    #[test]
    fn f_scale_bwd_option_b_attacks_are_refused() {
        let base = plan_l2();
        let tabs = tables(L2T, None);
        let mut p = base.clone();
        p.set_block(3, 15).unwrap();
        p.blocks[3].xfl = 1;
        p.pick_tight(3);
        assert_eq!((p.blocks[3].fl, p.blocks[3].c2en), (3, 0));
        assert_eq!(broken(&p), vec![G_XFL_FL]);
        assert_eq!(verdict(&p, &no_edit, &tabs).unwrap_err(), format!("{NAME_ZC_CLOSE}: sigma"));
        assert!(verdict(&p, &drop_gate(G_XFL_FL), &tabs).is_ok(), "mutant without xfl fl");
        let mut m = base;
        (m.blocks[0].bmo, m.blocks[1].bmo) = (0, 1);
        assert_eq!(broken(&m), vec![G_BMO_MAX]);
        assert!(verdict(&m, &drop_gate(G_BMO_MAX), &tabs).is_ok(), "mutant without blk_max_oh (fl - 6)");
    }

    /// (author: Deepak Buddha) `F-scale-bwd` (2e): an all-zero block (block
    /// 2 of the `L3` plan's twin with block 1 empty) set to `blk_nz = 1`,
    /// `xfl = 1`, `e_blk = e_max - 6`, `fl = 0` has no active witness row:
    /// refused at the row sum (no `t_row`) or at `t_row (1 - row_nz)`; the
    /// v2.4 mutant summing `t_row` to `a_on` accepts the first, the mutant
    /// without `t_row (1 - row_nz)` the second.
    #[test]
    fn f_scale_bwd_all_zero_block_is_refused() {
        let base = plan_l2();
        let b = 2;
        let mut p = base.clone();
        for r in p.rows_of(b) {
            p.rows[r].rnz = 0;
        }
        for x in 32..48 {
            p.elems[x].n = 0;
        }
        let e = p.e_max - i128::from(FLOOR_SPAN);
        p.set_block(b, e).unwrap();
        let blk = &mut p.blocks[b];
        (blk.blk_nz, blk.xfl, blk.tis0) = (1, 1, 0);
        p.finish(b);
        for r in p.rows_of(b) {
            p.rows[r].t_row = 0;
        }
        assert_eq!((p.blocks[b].fl, p.blocks[b].e_blk), (0, 12));
        assert_eq!(broken(&p), vec![G_TROW_SUM]);
        let tabs = tables(L2T, None);
        assert_eq!(verdict(&p, &no_edit, &tabs).unwrap_err(), format!("{NAME_ZC_CLOSE}: sigma"));
        let lay = layout(L2T);
        let (bnz, xfl, trow) = {
            let at = lay.atoms().unwrap();
            let ix = |c: NormCol| at.iter().position(|a| a.0 == NormAtom::Col(c)).unwrap();
            (ix(NormCol::BlkNz), ix(NormCol::Xfl), ix(NormCol::TRow))
        };
        let in_blk = L2T.rib + L2T.nj;
        let v24 = move |g: &mut Vec<(&'static str, Weight, Gate)>, _: &mut Vec<Lookup>| {
            for x in g.iter_mut().filter(|x| x.0 == G_TROW_SUM) {
                x.2 = Gate::new().term(p2_inv(L2T.nj), &[(trow, 1)]).term(-p2_inv(in_blk), &[(bnz, 1)]).term(p2_inv(in_blk), &[(xfl, 1)]);
            }
        };
        assert!(verdict(&p, &v24, &tabs).is_ok(), "v2.4 mutant: sum t_row = a_on");
        let first = p.rows_of(b).start;
        p.rows[first].t_row = 1;
        assert_eq!(broken(&p), vec![G_TROW_ACTIVE]);
        assert!(verdict(&p, &drop_gate(G_TROW_ACTIVE), &tabs).is_ok(), "mutant without t_row (1 - row_nz)");
    }

    /// (author: Deepak Buddha) The wire codec, `col_offset`, and a layout
    /// off its form refused before any event.
    #[test]
    fn block_rne_norm_wire_codec_and_layout_check() {
        let p = plan_l3();
        let lay = layout(L3T);
        let w = witness(&lay, &p).unwrap();
        let st = lay.statement().unwrap();
        let masks = masks(&st, 5).unwrap();
        let mut cells = SparseCells::default();
        commit(&st, &w, &masks, &mut cells).unwrap();
        let pf = prove(&mut chain(&cells), &lay, &st, &w, &masks).unwrap();
        let bytes = pf.encode();
        assert_eq!(BlockNormProof::decode(&bytes).unwrap(), pf);
        assert!(BlockNormProof::decode(&bytes[..bytes.len() - 1]).is_err());
        let mut bad = bytes.clone();
        bad[0] ^= 1;
        assert!(BlockNormProof::decode(&bad).is_err());
        assert_eq!(lay.col_offset(NormCol::Q), Some(0));
        assert_eq!(lay.col_offset(NormCol::ROne), None);
        let mut lay2 = lay.clone();
        lay2.row_nz = None;
        let mut ch = chain(&cells);
        let before = ch.digest();
        let r = verify_block_norm(&mut ch, &lay2, &pf).unwrap_err();
        assert!(r.why.starts_with(NAME_NORM_SHAPE) && r.site == V4Site::Shape, "{}", r.why);
        assert_eq!(ch.digest(), before, "no event before the layout check");
    }

    /// (author: Deepak Buddha) `HN0` at `F = 5, 12, 13, 35` and VJP Step A
    /// at `+-Qcap_A` meet every gate, prove, verify, close and balance;
    /// `F = 4, 36` are `HeadOpFrac`, Step A `op_frac = 4, 16` is refused
    /// (`F-wrap-bwd` (7)); `HN0` is `3 x 2^16` cells; the layout binds `sh`
    /// and `Qcap`.
    #[test]
    fn hn0_fixed_shift_every_f_bound_round_trip() {
        for (f, sh, qcap) in [(5, 0, 1 << 10), (12, 0, 1 << 17), (13, 1, 1 << 17), (35, 23, 1 << 17)] {
            let s = NormShape::hn0_at(f, 4).unwrap();
            assert_eq!(s.mode, NormMode::FixedShift { sh, qcap });
            let p = plan_fixed(s);
            assert!(broken(&p).is_empty(), "F = {f}: {:?}", broken(&p));
            let (n, rows) = verdict(&p, &no_edit, &tables(s, None)).unwrap_or_else(|e| panic!("F = {f}: {e}"));
            assert_eq!((n, rows), (1 + layout(s).atoms().unwrap().len(), 4 << 4));
        }
        for f in [4, 36] {
            let e = NormShape::hn0(f).unwrap_err();
            assert!(e.starts_with(NAME_HEAD_OP_FRAC), "{e}");
        }
        let h = NormShape::hn0(20).unwrap();
        let fixed = NormMode::FixedShift { sh: 8, qcap: 1 << 17 };
        assert_eq!((h.mode, h.k(), h.cols(), h.cells()), (fixed, 16, vec![NormCol::Q, NormCol::QLsb, NormCol::RLo], 196_608));
        let enc = |f: u32| layout(NormShape::hn0_at(f, 4).unwrap()).encode();
        assert!(enc(20) != enc(21) && enc(5) != enc(6), "sh and Qcap are bound");
        let a = NormShape::step_a(12, 4).unwrap();
        assert_eq!(a.mode, NormMode::FixedShift { sh: 20, qcap: QCAP_STEP_A });
        let p = plan_fixed(a);
        assert_eq!((p.elems[0].q, p.elems[1].q), (i128::from(QCAP_STEP_A), -i128::from(QCAP_STEP_A)));
        assert!(broken(&p).is_empty(), "{:?}", broken(&p));
        assert!(verdict(&p, &no_edit, &tables(a, None)).is_ok());
        assert!(NormShape::step_a(4, 4).is_err() && NormShape::step_a(16, 4).is_err());
        for (sh, qcap) in [(8, 3), (24, 2), (8, 0), (8, 1 << 24)] {
            assert!(NormShape::fixed_shift(sh, qcap, 4).is_err(), "sh {sh}, Qcap {qcap}");
        }
    }

    /// (author: Deepak Buddha) `F-wrap-bwd` (8): an `HN0` input past `Qcap0`
    /// has no honest plan (`HeadOpRange`); the forged `q = Qcap0 + 2`, `-(Qcap0
    /// + 2)` and `2^40` meet every gate and are refused by `NormQcapRange`
    /// (the mutant without the refusing leaves accepts); Step A refuses `q =
    /// 2^24` the same way.
    #[test]
    fn f_wrap_bwd_hn0_q_past_qcap0_is_refused() {
        for (s, qc) in [(NormShape::hn0_at(20, 4).unwrap(), 1i128 << 17), (NormShape::step_a(12, 4).unwrap(), i128::from(QCAP_STEP_A))] {
            let NormMode::FixedShift { sh, .. } = s.mode else { unreachable!() };
            let (sv, half, _) = fixed_consts(sh);
            let base = plan_fixed(s);
            let mut n: Vec<i128> = base.elems.iter().map(|e| e.n).collect();
            n[0] = (qc + 2) * sv;
            let e = plan(s, &n, &[], &[], &[]).unwrap_err();
            assert!(e.starts_with(NAME_HEAD_OP_RANGE), "{e}");
            let tabs = tables(s, None);
            let cases: [(usize, i128, &str, &'static [&'static str]); 3] =
                [(0, qc + 2, LU_QCAP_TOP, &[LU_QCAP_TOP]), (1, -(qc + 2), LU_QCAP, &[LU_QCAP]), (2, 1 << 40, LU_QCAP, &[LU_QCAP, LU_QCAP_TOP])];
            for (x, q, lu, cut) in cases {
                let mut p = base.clone();
                let el = &mut p.elems[x];
                (el.n, el.q, el.q_lsb, el.qle, el.r_val) = (q * sv, q, 0, 0, half);
                assert!(broken(&p).is_empty(), "{q}: {:?}", broken(&p));
                assert_eq!(verdict(&p, &no_edit, &tabs).unwrap_err(), format!("{}{x}", off_table(lu)), "q = {q}");
                let mutant = move |_: &mut Vec<(&'static str, Weight, Gate)>, l: &mut Vec<Lookup>| l.retain(|y| !cut.contains(&y.name));
                assert!(verdict(&p, &mutant, &tabs).is_ok(), "mutant without {cut:?} at q = {q}");
            }
        }
    }

    /// (author: Deepak Buddha) `F-wrap-bwd` (8): `x_op_final` 1 ulp above the
    /// RNE `q` leaves `r_val < 0` (`NormRemainder`), 1 ulp below leaves
    /// `s_val < 0` (`NormShift0Uniq`), at `sh0 = 8` and at `sh0 = 0`; each
    /// mutant without its leaf accepts.
    #[test]
    fn f_wrap_bwd_hn0_one_ulp_off_rne_is_refused() {
        let x = 5;
        for f in [20, 12] {
            let s = NormShape::hn0_at(f, 4).unwrap();
            let NormMode::FixedShift { sh, .. } = s.mode else { unreachable!() };
            let (sv, half, is0) = fixed_consts(sh);
            let tabs = tables(s, None);
            let base = plan_fixed(s);
            assert_eq!(base.elems[x].q, if sh == 0 { 3 } else { 4 });
            for (d, lu) in [(1i128, LU_R), (-1, LU_S)] {
                let mut p = base.clone();
                let el = &mut p.elems[x];
                el.q += d;
                el.q_lsb = el.q.rem_euclid(2);
                el.qle = el.q_lsb * (1 - is0);
                el.r_val = el.n - el.q * sv + half - el.qle;
                assert!(broken(&p).is_empty(), "F = {f}, {d}: {:?}", broken(&p));
                assert_eq!(verdict(&p, &no_edit, &tabs).unwrap_err(), format!("{}{x}", off_table(lu)), "F = {f}, {d}");
                assert!(verdict(&p, &drop_lookup(lu), &tabs).is_ok(), "F = {f}: mutant without {lu}");
            }
        }
    }
}
