//! Stage B.3 `O_head_bwd (26, 6)` (`TV_STAGE_B3_E4M3_BWD_SPEC.md` v2.6
//! sections 3.4 and 6.1), verifier side: the cell map of oracle 11, the
//! head statement and the composed verifier of the 8 head arms (the
//! `ce_probs` division, the casts `H2, H3, H4, H6`, the block normalizers
//! `HN1, HN2`, the fixed-shift `HN0`) under frozen `gamma = 1`. Author:
//! Deepak Buddha.
//!
//! Oracle 11 (domain `0xC200_000B`, `(26, 6)`, `ell = 20`): data in `[0,
//! 66,060,288)`, the mask slot `[66,060,288, 66,584,576)`: `R-B` (`393,216`
//! cells; the 8 arm zero-check masks first, `2^11` cells each, free from
//! [`HEAD_RB_FREE_BASE`]), `R-S` (`65,536`), `R-F` (`32,768`), `R-C`
//! (`32,768`). Oracle 12 (domain `0xC200_020C`, `(21, 1)`, tails
//! `0xC201_0200 | i`) is the mode-7 mask of the standalone C2' opening
//! (layer field `0x0002_0000`, data `{11}`, mask `{12}`); no arm claim and
//! no input reads it. PRF space `5,200..=5,299`: `5,200` the core, `5,201 +
//! i` arm `i` of [`HeadArm::ALL`].
//!
//! Transcript: the head statement ([`OHeadBwdLayout::encode`]), the arms in
//! [`HeadArm::ALL`] order (each absorbs its own layout), then 1 set of LogUp
//! challenges for all arms. Every arm, its mask and every input sit on
//! oracle 11, refused before any event otherwise ([`NAME_HEAD_SHAPE`]); the
//! only opening scope is `{11}`, and [`NAME_HEAD_OPEN`] refuses a claim, a
//! leaf or a table outside it. The verifier returns every closing claim
//! (they fold into the standalone opening) and every LogUp leaf (they go to
//! the FT stack with [`OHeadBwdLayout::tables`]; opening and FT stack are
//! not built here).
//!
//! FT stack contract for `B3-H`: `verify_ft_stack_masked` takes 1 stack per
//! tree depth, so the leaves and tables group by depth; each stack's
//! `blinded_sum` is its sum plus its `sum c_u`; the caller sums every
//! stack's `blinded_sum` to 0 and joins the `c_u` terms with
//! `ftm_c_sum_terms` into 1 claim of value 0. Signs: a lookup leaf has `p =
//! +1`, a table leaf `p = -mult` (`TableSpec::ftm_leaf`, coefficient -1).
//!
//! Boundary inputs: `normed_final` (from `O6`, the `HN0` input) and
//! `grad_x_0` (from Layer 0 `O1`, the `H6` input) are mirrored on oracle 11
//! ([`HeadMap::with_mirror`]); `B3-H` ties each mirror to its source by a
//! direct masked 2-claim linear tie (0 rounds). `ce_e` is `Patch 2C` cell 0;
//! the `H4` input is the `HN0` output `x_op_final` (`HN0` runs in `H4`'s
//! element order, on the grid `2^-min(F, 12)`). `H2` and `H3` read
//! `dlogits = mant (ce_p - 2^24 onehot(targets))` through an [`AtomRead`]
//! (public target token ids and `mant = cs.mant`; `H3` transposed by `rot
//! = row_bits`): 0 committed cells, bound by
//! [`OHeadBwdLayout::check_dlogits`]. A loss-masked row is 0 by its inputs
//! (see [`dlogits_read`]).
//!
//! Cell map ([`HeadMap`]): every slot placed by size, largest first (ties in
//! census order), each aligned to its size. Reserved for other lanes: `Mr`
//! (`2^25`; the range multiplicities sit in its first `2^24`), `Patch 2C`
//! (`3 x 2^20 + 2^16 + 2^10 + 2^8`), `g_emb_scat` (`2^20`). `FLOOR_HEAD`
//! holds the row floors of `H3, H4, H6`; `head_cast_row_meta` the `row_nz`
//! of the 4 casts and the `H2` floors; `head_norm_meta` the row, block and
//! site columns of `HN1, HN2`; `head_lu_mults` the table multiplicities;
//! `head_inputs` the mirrors. The inputs are atoms the caller places
//! ([`HeadInputs`]) anywhere in the oracle-11 data region.
#![forbid(unsafe_code)]

use ark_ff::{One, Zero};
use crate::fasr_next::b1_k17::bzc::AtomRead;
use crate::fasr_next::b1_k17::{
    bracket_table, pow_table, shift_table, type_fp8_table, verify_b1_k17, B1K17Layout, B1K17Proof, CastCol, CastShape, GridSrc,
    Level, Limbs, POW_LOG_ROWS, SHIFT_PAIR_LOG_ROWS, TAG_POW, TAG_TYPE_FP8, TYPE_FP8_LOG_ROWS,
};
use crate::fasr_next::block_rne_norm::{
    norm_shift_table, norm_shift_tag, verify_block_norm, BlockNormLayout, BlockNormProof, NormCol, NormLevel, NormMode, NormShape,
};
use crate::fasr_next::field::{embed_i128, ChallengeField, B};
use crate::fasr_next::fs::{FsChain, Tag};
use crate::fasr_next::msc::{LinClaim, LinTerm};
use crate::fasr_next::nonneg_div::leaf::{ArgOut, Lookup, LuChal, Rd, TableSpec, Term, RANGE_BITS};
use crate::fasr_next::nonneg_div::{verify_nonneg_div, DenomForm, DenomSrc, DivCol, DivShape, NonnegDivLayout, NonnegDivProof};
use crate::goldilocks::{lift, Ext as E};
use crate::skel::v4v::bwd::home_term;
use crate::skel::v4v::{Refused, V4Site};
use crate::tv::deg5_zc::{eq_table, AtomSpec, ZcLayout};
use std::cmp::Reverse;
use std::sync::Arc;

pub const ORACLE_HEAD_BWD: u32 = 11;
pub const ORACLE_HEAD_MASK: u32 = 12;
pub const HEAD_DOMAIN: u32 = 0xC200_000B;
pub const HEAD_MASK_DOMAIN: u32 = 0xC200_020C;
pub const HEAD_LOG_N: u32 = 26;
pub const HEAD_LOG_M: u32 = 6;
pub const HEAD_MASK_LOG_N: u32 = 21;
pub const HEAD_MASK_LOG_M: u32 = 1;
pub const HEAD_ELL: u32 = 20;
pub const HEAD_DATA_CEIL: u64 = 66_060_288;
pub const HEAD_SLOT_BASE: u64 = HEAD_DATA_CEIL;
pub const HEAD_SLOT_LOG: u32 = 19;
/// `2,048` cells per arm mask, `16,384` for the 8 arms (head of `R-B`).
pub const HEAD_ARM_MASK_LOG: u32 = 11;
/// The first `R-B` cell after the 8 arm masks.
pub const HEAD_RB_FREE_BASE: u64 = HEAD_SLOT_BASE + 16_384;
pub const HEAD_RS_BASE: u64 = HEAD_SLOT_BASE + 393_216;
/// 4-cell mask home on oracle 11 `R-S` for the `H6` `CastGrid` tie.
pub const HEAD_H6_GRID_TIE_HOME: u64 = HEAD_RS_BASE + 4;
pub const HEAD_RF_BASE: u64 = HEAD_SLOT_BASE + 458_752;
pub const HEAD_RC_BASE: u64 = HEAD_SLOT_BASE + 491_520;
/// Head tail tree domains are `HEAD_TAIL_DOMAIN_BASE | i` (opening index 2).
pub const HEAD_TAIL_DOMAIN_BASE: u32 = 0xC201_0200;
/// The layer field of the head-backward opening kind.
pub const HEAD_OPEN_LAYER_FIELD: u32 = 0x0002_0000;
pub const HEAD_PRF_CORE: u32 = 5_200;
pub const HEAD_PRF_LAST: u32 = 5_299;
pub const HEAD_STMT: Tag = Tag::new(b"b3/head_stmt");
pub const H6_GRID_TIE_PT: Tag = Tag::new(b"b3/h6_grid_tie_pt");
pub const H6_GRID_TIE_KAPPA: Tag = Tag::new(b"b3/h6_grid_tie_kappa");
pub const HEAD_WIRE_MAGIC: u64 = u64::from_le_bytes(*b"B3HEADP1");
pub const NAME_HEAD_SHAPE: &str = "O_head_bwd: layout";
pub const NAME_HEAD_WIRE: &str = "O_head_bwd: proof wire";
pub const NAME_HEAD_OPEN: &str = "HeadBwdOpen";
pub const NAME_H6_GRID_TIE: &str = "O_head_bwd: H6 CastGrid tie";
/// `log2` sizes of the reserved `Patch 2C` pieces.
pub const PATCH_2C_LOGS: [u32; 6] = [20, 20, 20, 16, 10, 8];
pub const META_LOG: u32 = 13;
pub const LU_MULTS_LOG: u32 = 14;
/// The `Mr` range multiplicities: 1 per `RT = 24` table row.
pub const RANGE_MULT_LOG: u32 = RANGE_BITS;
pub const G_EMB_SCAT_LOG: u32 = 20;

/// The v2.6 section 3.4 census of `O_head_bwd`, in cells.
pub const SPEC_CENSUS: [(&str, u64); 7] = [
    ("Mr", 33_554_432),
    ("Patch 2C", 3_212_544),
    ("ce_probs div", 4_194_560),
    ("4 head casts", 19_972_096),
    ("3 head norms", 983_040),
    ("g_emb_scat", 1_048_576),
    ("FLOOR_HEAD + 2 meta + LogUp mults", 46_368),
];
pub const SPEC_CENSUS_TOTAL: u64 = 63_011_616;

/// `H3` (`dlogits^T`, `4,096 x 256`, `128x1` tiles, 2-limb).
pub const H3_SHAPE: CastShape = CastShape { n_c: 7, bk: 1, rbits: 12, limbs: Limbs::Two };

/// The 8 head arms, in transcript order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum HeadArm {
    Div,
    H2,
    H3,
    H4,
    H6,
    Hn1,
    Hn2,
    Hn0,
}

impl HeadArm {
    pub const ALL: [HeadArm; 8] = [HeadArm::Div, HeadArm::H2, HeadArm::H3, HeadArm::H4, HeadArm::H6, HeadArm::Hn1, HeadArm::Hn2, HeadArm::Hn0];
    pub const CASTS: [HeadArm; 4] = [HeadArm::H2, HeadArm::H3, HeadArm::H4, HeadArm::H6];
    pub const NORMS: [HeadArm; 3] = [HeadArm::Hn1, HeadArm::Hn2, HeadArm::Hn0];

    pub fn prf_id(self) -> u32 {
        HEAD_PRF_CORE + 1 + self as u32
    }

    /// Cell 0 of the arm's mask slot on oracle 11.
    pub fn mask_base(self) -> u64 {
        HEAD_SLOT_BASE + ((self as u64) << HEAD_ARM_MASK_LOG)
    }
}

/// The shapes of the head arms; `head_op_f` is the statement's `F`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadShapes {
    pub div: DivShape,
    pub casts: [CastShape; 4],
    pub norms: [NormShape; 3],
    pub head_op_f: u32,
}

impl HeadShapes {
    /// Llama Nano 8M at `F`: `ce_probs` `256 x 4096`, `H2` `dlogits`, `H3`
    /// `dlogits^T`, `H4` `x_op_final^T`, `H6` `grad_x_0`, `HN1`, `HN2`, `HN0`.
    pub fn nano(f: u32) -> Result<HeadShapes, String> {
        let s = HeadShapes {
            div: DivShape::HEAD_CE_PROBS,
            casts: [CastShape::H2, H3_SHAPE, CastShape::H4, CastShape::H4],
            norms: [NormShape::HN1, NormShape::HN2, NormShape::hn0(f)?],
            head_op_f: f,
        };
        s.check()?;
        Ok(s)
    }

    /// The `H4` grid exponent `-min(F, 12)`.
    pub fn h4_grid(&self) -> i64 {
        -i64::from(self.head_op_f.min(12))
    }

    pub fn check(&self) -> Result<(), String> {
        self.div.check()?;
        if self.div.form != DenomForm::Private {
            return Err(format!("{NAME_HEAD_SHAPE}: ce_probs takes the private-D form"));
        }
        for c in &self.casts {
            c.check()?;
        }
        if self.casts[2].limbs != Limbs::One {
            return Err(format!("{NAME_HEAD_SHAPE}: H4 is 1-limb"));
        }
        let (dk, rb) = (self.div.k, self.div.row_bits as usize);
        let (h2, h3) = (self.casts[0], self.casts[1]);
        if h2.k() != dk || h2.rbits as usize != rb || h3.k() != dk || h3.rbits as usize != dk - rb {
            return Err(format!("{NAME_HEAD_SHAPE}: H2 and H3 off ce_probs ({rb} row bits of {dk})"));
        }
        for n in &self.norms {
            n.check()?;
        }
        if self.norms[..2].iter().any(|n| n.mode.is_fixed()) {
            return Err(format!("{NAME_HEAD_SHAPE}: HN1 and HN2 take a block exponent"));
        }
        if self.norms[2] != NormShape::hn0_at(self.head_op_f, self.casts[2].k() as u32)? {
            return Err(format!("{NAME_HEAD_SHAPE}: HN0 off the F = {} form on H4", self.head_op_f));
        }
        Ok(())
    }

    /// The tuple tables of the arms, each once.
    pub fn tables(&self) -> Vec<HeadTable> {
        let mut v = Vec::new();
        let mut want = Vec::new();
        for c in &self.casts {
            want.push(HeadTable::Bracket(c.limbs));
            want.push(HeadTable::Shift(c.limbs));
        }
        want.push(HeadTable::TypeFp8);
        want.push(HeadTable::Pow);
        want.extend(self.norms.iter().filter(|n| !n.mode.is_fixed()).map(|n| HeadTable::NormShift(n.mode, n.w_q)));
        for t in want {
            if !v.contains(&t) {
                v.push(t);
            }
        }
        v
    }
}

/// A tuple table whose multiplicities sit in `head_lu_mults`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeadTable {
    Bracket(Limbs),
    Shift(Limbs),
    TypeFp8,
    Pow,
    NormShift(NormMode, u32),
}

impl HeadTable {
    pub fn tag(self) -> u64 {
        match self {
            HeadTable::Bracket(l) => l.bracket_tag(),
            HeadTable::Shift(l) => l.shift_tag(),
            HeadTable::TypeFp8 => TAG_TYPE_FP8,
            HeadTable::Pow => TAG_POW,
            HeadTable::NormShift(m, w) => norm_shift_tag(m, w),
        }
    }

    pub fn log_rows(self) -> u32 {
        match self {
            HeadTable::Bracket(l) => l.bracket_log_rows(),
            HeadTable::Shift(_) => SHIFT_PAIR_LOG_ROWS,
            HeadTable::TypeFp8 => TYPE_FP8_LOG_ROWS,
            HeadTable::Pow => POW_LOG_ROWS,
            HeadTable::NormShift(..) => 6,
        }
    }

    pub fn spec(self, mult: AtomSpec) -> TableSpec {
        match self {
            HeadTable::Bracket(l) => bracket_table(l, mult),
            HeadTable::Shift(l) => shift_table(l, mult),
            HeadTable::TypeFp8 => type_fp8_table(mult),
            HeadTable::Pow => pow_table(mult),
            HeadTable::NormShift(m, w) => norm_shift_table(m, w, mult),
        }
    }
}

/// An arm input the map can mirror on oracle 11.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum HeadInput {
    CeE,
    CeP,
    CeD,
    CastW(HeadArm),
    CastGrid(HeadArm),
    NormN(HeadArm),
    NormEIn(HeadArm),
    NormRnz(HeadArm),
}

impl HeadInput {
    fn code(self) -> [u64; 2] {
        match self {
            HeadInput::CeE => [0, 0],
            HeadInput::CeP => [1, 0],
            HeadInput::CeD => [2, 0],
            HeadInput::CastW(a) => [3, a as u64],
            HeadInput::CastGrid(a) => [4, a as u64],
            HeadInput::NormN(a) => [5, a as u64],
            HeadInput::NormEIn(a) => [6, a as u64],
            HeadInput::NormRnz(a) => [7, a as u64],
        }
    }

    /// `log2` cells of the input on `s` (`None`: the arm takes no such atom).
    pub fn log_size(self, s: &HeadShapes) -> Option<u32> {
        let cast = |a: HeadArm| HeadArm::CASTS.iter().position(|&c| c == a).map(|i| s.casts[i]);
        let norm = |a: HeadArm| HeadArm::NORMS.iter().position(|&c| c == a).map(|i| s.norms[i]);
        match self {
            HeadInput::CeE | HeadInput::CeP => Some(s.div.k as u32),
            HeadInput::CeD => Some(s.div.row_bits),
            HeadInput::CastW(a) => cast(a).filter(|_| !matches!(a, HeadArm::H2 | HeadArm::H3)).map(|c| c.k() as u32),
            HeadInput::CastGrid(a) => cast(a).filter(|c| c.limbs == Limbs::One).map(|c| c.kb() as u32),
            HeadInput::NormN(a) => norm(a).map(|n| n.k() as u32),
            HeadInput::NormEIn(a) | HeadInput::NormRnz(a) => norm(a).filter(|n| !n.mode.is_fixed()).map(|n| n.nb + n.rib),
        }
    }
}

/// A named cell range of oracle 11.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeadSlot {
    /// The `RT = 24` range multiplicities (first `2^24` cells of `Mr`).
    RangeMult,
    Patch2C(u8),
    Div(DivCol),
    Cast(HeadArm, CastCol),
    Norm(HeadArm, NormCol),
    GEmbScat,
    /// The multiplicities of the table with this tag.
    Mult(u64),
    /// A mirrored arm input.
    Input(HeadInput),
}

impl HeadSlot {
    fn code(self) -> [u64; 3] {
        match self {
            HeadSlot::RangeMult => [0, 0, 0],
            HeadSlot::Patch2C(i) => [1, u64::from(i), 0],
            HeadSlot::Div(c) => [2, 0, c as u64],
            HeadSlot::Cast(a, c) => [3, a as u64, c as u64],
            HeadSlot::Norm(a, c) => [4, a as u64, c as u64],
            HeadSlot::GEmbScat => [5, 0, 0],
            HeadSlot::Mult(t) => [6, t, 0],
            HeadSlot::Input(i) => {
                let [k, a] = i.code();
                [7, k, a]
            }
        }
    }
}

/// A census row of the map.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeadGroup {
    Mr,
    Patch2C,
    CeDiv,
    CastElem,
    CastTile,
    NormElem,
    GEmbScat,
    FloorHead,
    CastRowMeta,
    NormMeta,
    LuMults,
    Inputs,
}

struct Item {
    group: HeadGroup,
    cap: u32,
    leaves: Vec<(HeadSlot, u32)>,
}

fn one(group: HeadGroup, slot: HeadSlot, log: u32) -> Item {
    Item { group, cap: log, leaves: vec![(slot, log)] }
}

fn cap_of(base: u32, leaves: &[(HeadSlot, u32)]) -> u32 {
    let n: u64 = leaves.iter().map(|l| 1u64 << l.1).sum();
    base.max(n.next_power_of_two().trailing_zeros())
}

/// The exact cell map of oracle 11 for 1 set of shapes.
#[derive(Clone, Debug, PartialEq)]
pub struct HeadMap {
    pub shapes: HeadShapes,
    /// `(group, cell 0, log2 cells)` per placed item.
    pub groups: Vec<(HeadGroup, u64, u32)>,
    /// `(slot, cell 0, log2 cells)`.
    pub slots: Vec<(HeadSlot, u64, u32)>,
}

impl HeadMap {
    pub fn new(shapes: HeadShapes) -> Result<Self, String> {
        HeadMap::with_mirror(shapes, &[])
    }

    /// The map with a slot of its own for each input in `mirror`.
    pub fn with_mirror(shapes: HeadShapes, mirror: &[HeadInput]) -> Result<Self, String> {
        shapes.check()?;
        let mut items = vec![Item { group: HeadGroup::Mr, cap: 25, leaves: vec![(HeadSlot::RangeMult, RANGE_MULT_LOG)] }];
        for (i, &log) in PATCH_2C_LOGS.iter().enumerate() {
            items.push(one(HeadGroup::Patch2C, HeadSlot::Patch2C(i as u8), log));
        }
        for &c in shapes.div.cols() {
            items.push(one(HeadGroup::CeDiv, HeadSlot::Div(c), c.log_size(&shapes.div)));
        }
        let (mut floor, mut row_meta, mut norm_meta) = (Vec::new(), Vec::new(), Vec::new());
        for (&arm, s) in HeadArm::CASTS.iter().zip(&shapes.casts) {
            for c in s.cols() {
                let (slot, log) = (HeadSlot::Cast(arm, c), c.log_size(s));
                match c.level() {
                    Level::Elem => items.push(one(HeadGroup::CastElem, slot, log)),
                    Level::Tile => items.push(one(HeadGroup::CastTile, slot, log)),
                    Level::Row if c == CastCol::EFloor && arm != HeadArm::H2 => floor.push((slot, log)),
                    Level::Row => row_meta.push((slot, log)),
                }
            }
        }
        for (&arm, s) in HeadArm::NORMS.iter().zip(&shapes.norms) {
            for c in s.cols() {
                let (slot, log) = (HeadSlot::Norm(arm, c), c.log_size(s));
                match c.level() {
                    NormLevel::Elem => items.push(one(HeadGroup::NormElem, slot, log)),
                    _ => norm_meta.push((slot, log)),
                }
            }
        }
        items.push(one(HeadGroup::GEmbScat, HeadSlot::GEmbScat, G_EMB_SCAT_LOG));
        for &i in mirror {
            let log = i.log_size(&shapes).ok_or_else(|| format!("{NAME_HEAD_SHAPE}: no input {i:?} to mirror"))?;
            items.push(one(HeadGroup::Inputs, HeadSlot::Input(i), log));
        }
        let mults: Vec<(HeadSlot, u32)> = shapes.tables().iter().map(|t| (HeadSlot::Mult(t.tag()), t.log_rows())).collect();
        for (group, base, leaves) in [
            (HeadGroup::FloorHead, META_LOG, floor),
            (HeadGroup::CastRowMeta, META_LOG, row_meta),
            (HeadGroup::NormMeta, META_LOG, norm_meta),
            (HeadGroup::LuMults, LU_MULTS_LOG, mults),
        ] {
            items.push(Item { group, cap: cap_of(base, &leaves), leaves });
        }
        items.sort_by_key(|it| Reverse(it.cap));
        let (mut at, mut groups, mut slots) = (0u64, Vec::new(), Vec::new());
        for mut it in items {
            let n = 1u64 << it.cap;
            at = at.div_ceil(n) * n;
            groups.push((it.group, at, it.cap));
            it.leaves.sort_by_key(|l| Reverse(l.1));
            let mut cur = at;
            for (s, log) in it.leaves {
                let m = 1u64 << log;
                cur = cur.div_ceil(m) * m;
                slots.push((s, cur, log));
                cur += m;
            }
            if cur > at + n {
                return Err(format!("{NAME_HEAD_SHAPE}: {:?} overflows its 2^{}", it.group, it.cap));
            }
            at += n;
        }
        let map = HeadMap { shapes, groups, slots };
        map.check()?;
        Ok(map)
    }

    /// The shapes hold; every group and slot is aligned to its size and
    /// ends below `2^64`; no 2 groups and no 2 slots overlap; every slot
    /// has the size its shapes give, sits in a group and is named once; the
    /// data ends at or below the ceiling.
    pub fn check(&self) -> Result<(), String> {
        self.shapes.check()?;
        let span = |at: u64, log: u32| 1u64.checked_shl(log).filter(|n| at % n == 0).and_then(|n| Some((at, at.checked_add(n)?)));
        let spans = |v: &[(u64, u32)]| {
            v.iter()
                .map(|&(at, log)| span(at, log).ok_or_else(|| format!("{NAME_HEAD_SHAPE}: 2^{log} at {at} unaligned or past 2^64")))
                .collect::<Result<Vec<_>, String>>()
        };
        let disjoint = |mut v: Vec<(u64, u64)>| {
            v.sort_unstable();
            v.windows(2).all(|w| w[0].1 <= w[1].0)
        };
        let groups = spans(&self.groups.iter().map(|g| (g.1, g.2)).collect::<Vec<_>>())?;
        let slots = spans(&self.slots.iter().map(|s| (s.1, s.2)).collect::<Vec<_>>())?;
        if !disjoint(groups.clone()) || !disjoint(slots.clone()) {
            return Err(format!("{NAME_HEAD_SHAPE}: 2 slots overlap"));
        }
        for (i, ((s, _, log), (lo, hi))) in self.slots.iter().zip(&slots).enumerate() {
            let want = self.slot_log(*s);
            if want != Some(*log) {
                return Err(format!("{NAME_HEAD_SHAPE}: slot {s:?} of 2^{log}, owed {want:?}"));
            }
            if self.slots[..i].iter().any(|o| o.0 == *s) || !groups.iter().any(|g| g.0 <= *lo && *hi <= g.1) {
                return Err(format!("{NAME_HEAD_SHAPE}: slot {s:?} named twice or outside its group"));
            }
        }
        if self.end() > HEAD_DATA_CEIL {
            return Err(format!("{NAME_HEAD_SHAPE}: data end {} above {HEAD_DATA_CEIL}", self.end()));
        }
        Ok(())
    }

    /// The `log2` size the shapes give slot `s` (`None`: no such slot).
    pub fn slot_log(&self, s: HeadSlot) -> Option<u32> {
        let sh = &self.shapes;
        let cast = |a: HeadArm| HeadArm::CASTS.iter().position(|&c| c == a).map(|i| sh.casts[i]);
        let norm = |a: HeadArm| HeadArm::NORMS.iter().position(|&c| c == a).map(|i| sh.norms[i]);
        match s {
            HeadSlot::RangeMult => Some(RANGE_MULT_LOG),
            HeadSlot::Patch2C(i) => PATCH_2C_LOGS.get(usize::from(i)).copied(),
            HeadSlot::Div(c) => sh.div.cols().contains(&c).then(|| c.log_size(&sh.div)),
            HeadSlot::Cast(a, c) => cast(a).filter(|x| x.cols().contains(&c)).map(|x| c.log_size(&x)),
            HeadSlot::Norm(a, c) => norm(a).filter(|x| x.cols().contains(&c)).map(|x| c.log_size(&x)),
            HeadSlot::GEmbScat => Some(G_EMB_SCAT_LOG),
            HeadSlot::Mult(t) => sh.tables().into_iter().find(|h| h.tag() == t).map(HeadTable::log_rows),
            HeadSlot::Input(i) => i.log_size(sh),
        }
    }

    /// The first cell after the last group (`u64::MAX` past `2^64`).
    pub fn end(&self) -> u64 {
        self.groups.iter().map(|g| 1u64.checked_shl(g.2).and_then(|n| g.1.checked_add(n)).unwrap_or(u64::MAX)).max().unwrap_or(0)
    }

    pub fn col_offset(&self, s: HeadSlot) -> Option<u64> {
        self.slots.iter().find(|e| e.0 == s).map(|e| e.1)
    }

    pub fn spec(&self, s: HeadSlot) -> Option<AtomSpec> {
        self.slots.iter().find(|e| e.0 == s).map(|e| AtomSpec { oracle: ORACLE_HEAD_BWD, offset: e.1, log_size: e.2 })
    }

    /// The mirror slot of input `i`.
    pub fn input_spec(&self, i: HeadInput) -> Option<AtomSpec> {
        self.spec(HeadSlot::Input(i))
    }

    /// Cells reserved by the items of group `g`.
    pub fn group_cells(&self, g: HeadGroup) -> u64 {
        self.groups.iter().filter(|e| e.0 == g).map(|e| 1u64 << e.2).sum()
    }

    /// Cells of the slots inside the items of group `g`.
    pub fn group_used(&self, g: HeadGroup) -> u64 {
        let inside = |at: u64| self.groups.iter().any(|e| e.0 == g && (e.1..e.1 + (1u64 << e.2)).contains(&at));
        self.slots.iter().filter(|s| inside(s.1)).map(|s| 1u64 << s.2).sum()
    }

    /// LE words: the oracle frame, then every slot.
    pub fn encode(&self) -> Vec<u8> {
        let mut o = Vec::new();
        let frame = [
            u64::from(ORACLE_HEAD_BWD),
            u64::from(HEAD_DOMAIN),
            u64::from(HEAD_LOG_N),
            u64::from(HEAD_LOG_M),
            u64::from(HEAD_ELL),
            u64::from(ORACLE_HEAD_MASK),
            u64::from(HEAD_MASK_DOMAIN),
            u64::from(HEAD_MASK_LOG_N),
            u64::from(HEAD_MASK_LOG_M),
            HEAD_DATA_CEIL,
            HEAD_SLOT_BASE,
            u64::from(HEAD_SLOT_LOG),
            u64::from(HEAD_ARM_MASK_LOG),
            HEAD_RB_FREE_BASE,
            HEAD_RS_BASE,
            HEAD_RF_BASE,
            HEAD_RC_BASE,
            u64::from(HEAD_TAIL_DOMAIN_BASE),
            u64::from(HEAD_OPEN_LAYER_FIELD),
            u64::from(HEAD_PRF_CORE),
            u64::from(HEAD_PRF_LAST),
            u64::from(self.shapes.head_op_f),
            self.slots.len() as u64,
        ];
        for w in frame {
            o.extend_from_slice(&w.to_le_bytes());
        }
        for (s, at, log) in &self.slots {
            for w in s.code().into_iter().chain([*at, u64::from(*log)]) {
                o.extend_from_slice(&w.to_le_bytes());
            }
        }
        o
    }
}

/// The input atoms of the arms (placed by the producers on oracle 11), the
/// public target token ids (1 per `ce_probs` row) and the public `dlogits`
/// scale `mant` (`cs.mant`).
#[derive(Clone, Debug, PartialEq)]
pub struct HeadInputs {
    pub ce_e: AtomSpec,
    pub ce_p: AtomSpec,
    pub ce_d: AtomSpec,
    pub cast_w: [AtomSpec; 4],
    pub cast_grid: [GridSrc; 4],
    pub norm_n: [AtomSpec; 3],
    pub norm_e_in: [Option<(AtomSpec, i64)>; 3],
    pub norm_rnz: [Option<AtomSpec>; 3],
    pub targets: Arc<Vec<u32>>,
    pub dlogits_scale: i128,
}

/// `cs.mant` of Llama Nano 8M (`n_tgt = 255`; `H2`, `H3` on `2^-55`).
pub const NANO_DLOGITS_SCALE: i128 = 8_421_505;

/// The read of `dlogits = mant (ce_p - 2^24 onehot(targets))`, `0 < mant
/// < 2^32`: `scale = mant`, `-mant 2^24` at the targets; `H2` in `ce_p`'s
/// `(s, v)` row order (`rot = 0`), `H3` in `(v, s)` order (`rot =
/// row_bits`, the transpose).
/// Masked-out row s: ce_e[s, v] = [v = 0], ce_d[s] = 1, targets[s] = 0: w = 0.
pub fn dlogits_read(div: DivShape, targets: &[u32], mant: i128, transpose: bool) -> Result<AtomRead, String> {
    let rb = div.row_bits;
    let vb = div.k as u32 - rb;
    if targets.len() != 1usize << rb || targets.iter().any(|&t| u64::from(t) >> vb != 0) {
        return Err(format!("{NAME_HEAD_SHAPE}: {} targets for 2^{rb} rows of 2^{vb} tokens", targets.len()));
    }
    if !(1..1i128 << 32).contains(&mant) {
        return Err(format!("{NAME_HEAD_SHAPE}: dlogits scale {mant} off (0, 2^32)"));
    }
    let oh = -(mant << 24);
    let mut add: Vec<(u64, i128)> = Vec::with_capacity(targets.len());
    for (s, &t) in targets.iter().enumerate() {
        let (s, t) = (s as u64, u64::from(t));
        add.push((if transpose { (t << rb) | s } else { (s << vb) | t }, oh));
    }
    add.sort_unstable();
    Ok(AtomRead { rot: if transpose { rb } else { 0 }, add: Arc::new(add), scale: mant })
}

impl HeadInputs {
    /// Every input atom (grid atoms, `e_in` and `row_nz` included).
    pub fn atoms(&self) -> Vec<AtomSpec> {
        let mut v = vec![self.ce_e, self.ce_p, self.ce_d];
        v.extend(self.cast_w);
        v.extend(self.cast_grid.iter().filter_map(|g| match g {
            GridSrc::Atom(a, _) => Some(*a),
            GridSrc::Const(_) => None,
        }));
        v.extend(self.norm_n);
        v.extend(self.norm_e_in.iter().flatten().map(|a| a.0));
        v.extend(self.norm_rnz.iter().flatten());
        v
    }
}

/// The head statement: the map, the inputs and the 8 arm layouts.
#[derive(Clone, Debug, PartialEq)]
pub struct OHeadBwdLayout {
    pub map: HeadMap,
    pub inputs: HeadInputs,
    pub div: NonnegDivLayout,
    pub casts: Vec<B1K17Layout>,
    pub norms: Vec<BlockNormLayout>,
}

impl OHeadBwdLayout {
    pub fn new(map: HeadMap, inputs: HeadInputs) -> Result<Self, String> {
        let shapes = map.shapes;
        let need = |s: HeadSlot| map.col_offset(s).ok_or_else(|| format!("{NAME_HEAD_SHAPE}: no slot {s:?}"));
        let div = NonnegDivLayout {
            shape: shapes.div,
            oracle: ORACLE_HEAD_BWD,
            cols: shapes.div.cols().iter().map(|&c| Ok((c, need(HeadSlot::Div(c))?))).collect::<Result<_, String>>()?,
            e: inputs.ce_e,
            p: inputs.ce_p,
            d: DenomSrc::Atom(inputs.ce_d),
            mask_oracle: ORACLE_HEAD_BWD,
            mask_base: HeadArm::Div.mask_base(),
        };
        let mut casts = Vec::with_capacity(4);
        for (i, &arm) in HeadArm::CASTS.iter().enumerate() {
            let s = shapes.casts[i];
            let w_read = match arm {
                HeadArm::H2 | HeadArm::H3 => dlogits_read(shapes.div, &inputs.targets, inputs.dlogits_scale, arm == HeadArm::H3)?,
                _ => AtomRead::default(),
            };
            casts.push(B1K17Layout {
                shape: s,
                oracle: ORACLE_HEAD_BWD,
                cols: s.cols().into_iter().map(|c| Ok((c, need(HeadSlot::Cast(arm, c))?))).collect::<Result<_, String>>()?,
                w: inputs.cast_w[i],
                w_read,
                grid: inputs.cast_grid[i],
                mask_oracle: ORACLE_HEAD_BWD,
                mask_base: arm.mask_base(),
            });
        }
        let mut norms = Vec::with_capacity(3);
        for (i, &arm) in HeadArm::NORMS.iter().enumerate() {
            let s = shapes.norms[i];
            norms.push(BlockNormLayout {
                shape: s,
                oracle: ORACLE_HEAD_BWD,
                cols: s.cols().into_iter().map(|c| Ok((c, need(HeadSlot::Norm(arm, c))?))).collect::<Result<_, String>>()?,
                n: inputs.norm_n[i],
                e_in: inputs.norm_e_in[i],
                row_nz: inputs.norm_rnz[i],
                mask_oracle: ORACLE_HEAD_BWD,
                mask_base: arm.mask_base(),
            });
        }
        let lay = OHeadBwdLayout { map, inputs, div, casts, norms };
        lay.check()?;
        Ok(lay)
    }

    pub fn col_offset(&self, s: HeadSlot) -> Option<u64> {
        self.map.col_offset(s)
    }

    /// [`Self::check_layout`], [`Self::check_oracles`],
    /// [`Self::check_dlogits`], then [`Self::tables`].
    pub fn check(&self) -> Result<(), String> {
        self.checked_tables().map(|_| ())
    }

    /// [`Self::check`], returning the tables.
    pub fn checked_tables(&self) -> Result<Vec<TableSpec>, String> {
        self.check_layout()?;
        self.check_oracles()?;
        self.check_dlogits()?;
        self.tables()
    }

    /// `H2` and `H3` read `dlogits = mant (ce_p - 2^24 onehot(targets))`
    /// (`H3` transposed) with 0 committed cells; `H4` and `H6` read their
    /// input.
    pub fn check_dlogits(&self) -> Result<(), String> {
        let (s, i) = (&self.map.shapes, &self.inputs);
        for (k, (&arm, l)) in HeadArm::CASTS.iter().zip(&self.casts).enumerate() {
            let dl = matches!(arm, HeadArm::H2 | HeadArm::H3);
            let want = if dl { dlogits_read(s.div, &i.targets, i.dlogits_scale, arm == HeadArm::H3)? } else { AtomRead::default() };
            if l.w_read != want || (dl && (i.cast_w[k] != i.ce_p || l.w != i.ce_p)) {
                let owed = if dl { "dlogits = mant (ce_p - 2^24 onehot(targets))" } else { "its input" };
                let r = &l.w_read;
                return Err(format!("{NAME_HEAD_SHAPE}: {arm:?} reads {:?} at rot {} scale {} with {} addend rows, owed {owed}", l.w, r.rot, r.scale, r.add.len()));
            }
        }
        Ok(())
    }

    /// Every arm and its mask on oracle 11, every input atom on oracle 11
    /// inside the data region (no input on oracle 12 or any other).
    pub fn check_oracles(&self) -> Result<(), String> {
        let mut arms = vec![(HeadArm::Div, self.div.oracle, self.div.mask_oracle)];
        arms.extend(HeadArm::CASTS.iter().zip(&self.casts).map(|(&a, l)| (a, l.oracle, l.mask_oracle)));
        arms.extend(HeadArm::NORMS.iter().zip(&self.norms).map(|(&a, l)| (a, l.oracle, l.mask_oracle)));
        for (arm, o, mo) in arms {
            if o != ORACLE_HEAD_BWD || mo != ORACLE_HEAD_BWD {
                return Err(format!("{NAME_HEAD_SHAPE}: {arm:?} on oracle {o}, its mask on {mo}, not {ORACLE_HEAD_BWD}"));
            }
        }
        for a in self.inputs.atoms() {
            let end = 1u64.checked_shl(a.log_size).and_then(|n| a.offset.checked_add(n));
            if a.oracle != ORACLE_HEAD_BWD || end.map_or(true, |e| e > HEAD_DATA_CEIL) {
                return Err(format!("{NAME_HEAD_SHAPE}: input {a:?} off the oracle-11 data region"));
            }
        }
        Ok(())
    }

    /// The map, every arm, every own column at its map slot (oracle, cell
    /// 0 and size), the inputs equal to the arms' ones, the `H4` input and
    /// grid bound to `HN0` and `F`, every arm mask inside its `2^11` slot.
    pub fn check_layout(&self) -> Result<(), String> {
        self.map.check()?;
        let s = &self.map.shapes;
        let bad = |what: String| Err(format!("{NAME_HEAD_SHAPE}: {what}"));
        let at_slot = |slot: HeadSlot, at: u64, log: u32| self.map.spec(slot) == Some(AtomSpec { oracle: ORACLE_HEAD_BWD, offset: at, log_size: log });
        if self.casts.len() != 4 || self.norms.len() != 3 {
            return bad("4 casts and 3 norms owed".into());
        }
        let x_op = self.map.spec(HeadSlot::Norm(HeadArm::Hn0, NormCol::Q));
        if Some(self.inputs.cast_w[2]) != x_op || self.inputs.cast_grid[2] != GridSrc::Const(s.h4_grid()) {
            return bad(format!("H4 reads {:?} on {:?}, owed x_op_final {x_op:?} on 2^{}", self.inputs.cast_w[2], self.inputs.cast_grid[2], s.h4_grid()));
        }
        let i = &self.inputs;
        if self.div.shape != s.div || self.div.e != i.ce_e || self.div.p != i.ce_p || self.div.d != DenomSrc::Atom(i.ce_d) {
            return bad("ce_probs div off its shape or inputs".into());
        }
        self.div.check()?;
        for (c, at) in &self.div.cols {
            if !at_slot(HeadSlot::Div(*c), *at, c.log_size(&s.div)) {
                return bad(format!("Div {c:?} not at its map slot"));
            }
        }
        let mut masks: Vec<(HeadArm, u64, ZcLayout)> = vec![(HeadArm::Div, self.div.mask_base, self.div.statement()?.layout)];
        for (k, (&arm, l)) in HeadArm::CASTS.iter().zip(&self.casts).enumerate() {
            if l.shape != s.casts[k] || l.w != i.cast_w[k] || l.grid != i.cast_grid[k] {
                return bad(format!("{arm:?} off its shape or inputs"));
            }
            l.check()?;
            for (c, at) in &l.cols {
                if !at_slot(HeadSlot::Cast(arm, *c), *at, c.log_size(&s.casts[k])) {
                    return bad(format!("{arm:?} {c:?} not at its map slot"));
                }
            }
            masks.push((arm, l.mask_base, l.statement()?.zc.layout));
        }
        for (k, (&arm, l)) in HeadArm::NORMS.iter().zip(&self.norms).enumerate() {
            if l.shape != s.norms[k] || l.n != i.norm_n[k] || l.e_in != i.norm_e_in[k] || l.row_nz != i.norm_rnz[k] {
                return bad(format!("{arm:?} off its shape or inputs"));
            }
            l.check()?;
            for (c, at) in &l.cols {
                if !at_slot(HeadSlot::Norm(arm, *c), *at, c.log_size(&s.norms[k])) {
                    return bad(format!("{arm:?} {c:?} not at its map slot"));
                }
            }
            masks.push((arm, l.mask_base, l.statement()?.zc.layout));
        }
        for (arm, base, zl) in masks {
            let end = zl.homes.last().map_or(base, |h| h + 4);
            if base != arm.mask_base() || end > base + (1u64 << HEAD_ARM_MASK_LOG) {
                return bad(format!("{arm:?} mask [{base}, {end}) outside its slot at {}", arm.mask_base()));
            }
        }
        Ok(())
    }

    /// The tables of every arm: the range table on `Mr`, the tuple tables
    /// on `head_lu_mults`; each of its form, `2^RT` or its own rows, its
    /// multiplicities aligned on oracle 11.
    pub fn tables(&self) -> Result<Vec<TableSpec>, String> {
        let need = |s: HeadSlot| self.map.spec(s).ok_or_else(|| format!("{NAME_HEAD_SHAPE}: no slot {s:?}"));
        let mut v = vec![(TableSpec::range24(need(HeadSlot::RangeMult)?), RANGE_BITS)];
        for t in self.map.shapes.tables() {
            v.push((t.spec(need(HeadSlot::Mult(t.tag()))?), t.log_rows()));
        }
        for (t, log) in &v {
            t.check()?;
            let m = t.mult;
            if t.log_rows() != *log as usize || m.oracle != ORACLE_HEAD_BWD || 1u64.checked_shl(m.log_size).map_or(true, |n| m.offset % n != 0) {
                return Err(format!("{NAME_HEAD_SHAPE}: table {} of 2^{} rows at {m:?}, owed 2^{log}", t.name, t.log_rows()));
            }
        }
        Ok(v.into_iter().map(|t| t.0).collect())
    }

    /// The lookups of every arm, in transcript order.
    pub fn lookups(&self) -> Result<Vec<Lookup>, String> {
        let mut v = self.div.lookups()?;
        for c in &self.casts {
            v.extend(c.lookups()?);
        }
        for n in &self.norms {
            v.extend(n.lookups()?);
        }
        Ok(v)
    }

    /// The oracles a head claim, leaf or table may read: oracle 11 only.
    pub fn scope(&self) -> Vec<u32> {
        vec![ORACLE_HEAD_BWD]
    }

    /// LE words of every public choice: the map, the arms, the tables.
    pub fn encode(&self) -> Vec<u8> {
        let mut o = self.map.encode();
        o.extend(self.div.encode());
        for c in &self.casts {
            o.extend(c.encode());
        }
        for n in &self.norms {
            o.extend(n.encode());
        }
        for t in self.map.shapes.tables() {
            let at = self.map.col_offset(HeadSlot::Mult(t.tag())).unwrap_or(u64::MAX);
            for w in [t.tag(), u64::from(t.log_rows()), at] {
                o.extend_from_slice(&w.to_le_bytes());
            }
        }
        o
    }
}

/// The wire form of the head: the 8 arm proofs in transcript order.
#[derive(Clone, Debug, PartialEq)]
pub struct OHeadBwdProof {
    pub div: NonnegDivProof,
    pub casts: Vec<B1K17Proof>,
    pub norms: Vec<BlockNormProof>,
}

impl OHeadBwdProof {
    pub fn encode(&self) -> Vec<u8> {
        let mut o = HEAD_WIRE_MAGIC.to_le_bytes().to_vec();
        o.extend(self.div.encode());
        for c in &self.casts {
            o.extend(c.encode());
        }
        for n in &self.norms {
            o.extend(n.encode());
        }
        o
    }

    pub fn read(r: &mut Rd<'_>) -> Option<Self> {
        if r.u64()? != HEAD_WIRE_MAGIC {
            return None;
        }
        let div = NonnegDivProof::read(r)?;
        let casts = (0..4).map(|_| B1K17Proof::read(r)).collect::<Option<Vec<_>>>()?;
        let norms = (0..3).map(|_| BlockNormProof::read(r)).collect::<Option<Vec<_>>>()?;
        Some(OHeadBwdProof { div, casts, norms })
    }

    pub fn decode(b: &[u8]) -> Result<Self, Refused> {
        let mut r = Rd::new(b);
        match Self::read(&mut r) {
            Some(p) if r.done() => Ok(p),
            _ => Err(Refused { site: V4Site::Shape, why: NAME_HEAD_WIRE.to_string() }),
        }
    }
}

/// What the head verifier hands on: each arm's closings and leaves, the
/// LogUp challenges, and the count of claim terms, leaf atoms and table
/// multiplicities it scoped.
pub struct HeadOut {
    pub args: Vec<(HeadArm, ArgOut)>,
    pub lu: LuChal,
    pub scoped: usize,
}

impl HeadOut {
    pub fn lookups(&self) -> Vec<Lookup> {
        self.args.iter().flat_map(|(_, a)| a.lookups.iter().cloned()).collect()
    }

    /// Every closing claim with its arm.
    pub fn claims(&self) -> Vec<(HeadArm, &LinClaim<E>)> {
        let mut v = Vec::new();
        for (arm, a) in &self.args {
            v.push((*arm, &a.zc.sigma_claim));
            v.extend(a.zc.atom_claims.iter().map(|c| (*arm, c)));
        }
        v
    }
}

fn open_refused(arm: HeadArm, what: &str, oracle: u32, scope: &[u32]) -> Refused {
    Refused { site: V4Site::Input, why: format!("{NAME_HEAD_OPEN}: {arm:?} {what} on oracle {oracle}, outside the scope {scope:?}") }
}

fn shape_refused(why: String) -> Refused {
    Refused { site: V4Site::Shape, why }
}

/// Every claim term, every leaf atom and every table multiplicity on a
/// scope oracle.
fn check_scope(args: &[(HeadArm, ArgOut)], tables: &[TableSpec], scope: &[u32]) -> Result<usize, Refused> {
    let mut n = 0;
    for (arm, a) in args {
        for c in std::iter::once(&a.zc.sigma_claim).chain(&a.zc.atom_claims) {
            for t in &c.terms {
                if !scope.contains(&t.oracle) {
                    return Err(open_refused(*arm, "claim", t.oracle, scope));
                }
                n += 1;
            }
        }
        for l in &a.lookups {
            for t in l.parts.iter().flat_map(|p| &p.terms) {
                let o = match t {
                    Term::Atom(s, _) => s.oracle,
                    Term::Scaled { col, .. } => col.oracle,
                    Term::Public { .. } => continue,
                };
                if !scope.contains(&o) {
                    return Err(open_refused(*arm, "leaf", o, scope));
                }
                n += 1;
            }
        }
    }
    for t in tables {
        if !scope.contains(&t.mult.oracle) {
            return Err(Refused { site: V4Site::Input, why: format!("{NAME_HEAD_OPEN}: table {} on oracle {}, outside the scope {scope:?}", t.name, t.mult.oracle) });
        }
        n += 1;
    }
    Ok(n)
}

/// Verify the head on `ch`: layout and oracle refusals before any event,
/// then the arms in order, the LogUp challenges and the scope of every
/// claim, leaf and table.
pub fn verify_head_bwd<F: FsChain>(ch: &mut F, lay: &OHeadBwdLayout, pf: &OHeadBwdProof) -> Result<HeadOut, Refused> {
    verify_head_bwd_scoped(ch, lay, pf, &lay.scope())
}

/// [`verify_head_bwd`] on an explicit opening scope, a subset of `{11}`.
pub fn verify_head_bwd_scoped<F: FsChain>(ch: &mut F, lay: &OHeadBwdLayout, pf: &OHeadBwdProof, scope: &[u32]) -> Result<HeadOut, Refused> {
    if let Some(o) = scope.iter().find(|&&o| o != ORACLE_HEAD_BWD) {
        return Err(Refused { site: V4Site::Input, why: format!("{NAME_HEAD_OPEN}: scope oracle {o}, only {ORACLE_HEAD_BWD} opens here") });
    }
    let tables = lay.checked_tables().map_err(shape_refused)?;
    let (args, lu) = verify_arms(ch, lay, pf)?;
    let scoped = check_scope(&args, &tables, scope)?;
    Ok(HeadOut { args, lu, scoped })
}

/// The transcript part: the head statement, the arms, the LogUp challenges.
fn verify_arms<F: FsChain>(ch: &mut F, lay: &OHeadBwdLayout, pf: &OHeadBwdProof) -> Result<(Vec<(HeadArm, ArgOut)>, LuChal), Refused> {
    if pf.casts.len() != lay.casts.len() || pf.norms.len() != lay.norms.len() {
        return Err(shape_refused(NAME_HEAD_WIRE.to_string()));
    }
    ch.absorb(HEAD_STMT, &lay.encode());
    let mut args = Vec::with_capacity(HeadArm::ALL.len());
    args.push((HeadArm::Div, verify_nonneg_div(ch, &lay.div, &pf.div)?));
    for ((&arm, l), p) in HeadArm::CASTS.iter().zip(&lay.casts).zip(&pf.casts) {
        args.push((arm, verify_b1_k17(ch, l, p)?));
    }
    for ((&arm, l), p) in HeadArm::NORMS.iter().zip(&lay.norms).zip(&pf.norms) {
        args.push((arm, verify_block_norm(ch, l, p)?));
    }
    Ok((args, LuChal::squeeze(ch)))
}

/// Committed cross-section tie binding oracle-11 `CastGrid(H6)` to Layer 0 `O1`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeadH6GridTie {
    /// Fiat-Shamir point `r_h6 = [r_b (bk), r_row (rbits)]` (`9` in Nano).
    pub r_h6: Vec<E>,
    /// Nonzero mask weight blinding `CastGrid(H6)~(r_h6)`.
    pub kappa: E,
    /// Masked evaluation `CastGrid(H6)~(r_h6) + kappa * m_h6`.
    pub value: E,
    /// 4-cell mask home on oracle 11 `R-S` (default [`HEAD_H6_GRID_TIE_HOME`]).
    pub head_home_cell: u64,
}

/// Paired C2' opening claims tying `CastGrid(H6)` to Layer 0 `O1` `gx0.e_blk`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeadH6GridTieClaims {
    /// Opening claim on oracle 11 (`CastGrid(H6)~(r_h6) + kappa * m_11 = value`).
    pub h6_grid_claim: LinClaim<E>,
    /// Opening claim on Layer 0 `O1` (`gx0.e_blk~(r_b) + kappa * m_l0 = value + off`).
    pub layer0_gx0_eblk_claim: LinClaim<E>,
    /// Number of structural checks executed (strictly nonzero).
    pub checked: usize,
}

fn h6_tie_refused(site: V4Site, msg: impl std::fmt::Display) -> Refused {
    Refused {
        site,
        why: format!("{NAME_H6_GRID_TIE}: {msg}"),
    }
}

fn h6_grid_atom(lay: &OHeadBwdLayout) -> Result<(AtomSpec, i64, usize), Refused> {
    let h6 = lay
        .casts
        .get(3)
        .ok_or_else(|| h6_tie_refused(V4Site::Shape, "missing H6 cast layout"))?;
    let kb = h6.shape.kb();
    let GridSrc::Atom(atom, off) = h6.grid else {
        return Err(h6_tie_refused(V4Site::Shape, "H6 grid must be a committed atom"));
    };
    if lay.inputs.cast_grid[3] != GridSrc::Atom(atom, off) {
        return Err(h6_tie_refused(V4Site::Shape, "H6 grid disagrees with HeadInputs"));
    }
    if atom.oracle != ORACLE_HEAD_BWD || atom.log_size as usize != kb {
        return Err(h6_tie_refused(
            V4Site::Shape,
            format!("H6 grid atom oracle {} 2^{}, owed {ORACLE_HEAD_BWD} 2^{kb}", atom.oracle, atom.log_size),
        ));
    }
    let end = atom.offset.checked_add(1u64 << atom.log_size);
    if atom.offset % (1u64 << atom.log_size) != 0 || end.is_none_or(|e| e > HEAD_DATA_CEIL) {
        return Err(h6_tie_refused(V4Site::Shape, "H6 grid atom off oracle-11 data region"));
    }
    Ok((atom, off, h6.shape.bk as usize))
}

/// Evaluates `CastGrid(H6)~(r_h6) + kappa * home_value(home_words)`.
pub fn eval_h6_grid_tie_value(
    grid_cells: &[B],
    r_h6: &[E],
    kappa: E,
    home_words: &[B; 4],
) -> Result<E, String> {
    if grid_cells.len() != 1usize << r_h6.len() {
        return Err(format!(
            "{NAME_H6_GRID_TIE}: {} grid cells for {} coordinates",
            grid_cells.len(),
            r_h6.len()
        ));
    }
    if kappa.is_zero() {
        return Err(format!("{NAME_H6_GRID_TIE}: zero mask weight kappa"));
    }
    let eq = eq_table(r_h6);
    let raw = eq
        .iter()
        .zip(grid_cells)
        .fold(E::zero(), |acc, (&w, &c)| acc + w.mul_base(c));
    let x = <E as ChallengeField>::basis(1);
    let m = home_words.iter().rev().fold(E::zero(), |acc, &c| acc * x + lift(c));
    Ok(raw + kappa * m)
}

/// Draws `(r_h6, kappa)` on `ch` for the `H6` `CastGrid` <-> Layer 0 `O1` tie.
pub fn draw_h6_grid_tie_challenges<F: FsChain>(
    ch: &mut F,
    lay: &OHeadBwdLayout,
) -> Result<(Vec<E>, E), Refused> {
    let (atom, _, _) = h6_grid_atom(lay)?;
    let r_h6: Vec<E> = (0..atom.log_size)
        .map(|_| E::challenge(ch, H6_GRID_TIE_PT))
        .collect();
    let kappa = E::challenge(ch, H6_GRID_TIE_KAPPA);
    if kappa.is_zero() {
        return Err(h6_tie_refused(V4Site::Input, "zero challenge kappa"));
    }
    Ok((r_h6, kappa))
}

/// Builds the oracle-11 `LinClaim` opening `CastGrid(H6)` at `tie.r_h6`.
pub fn h6_grid_claim(lay: &OHeadBwdLayout, tie: &HeadH6GridTie) -> Result<LinClaim<E>, Refused> {
    let (atom, _, _) = h6_grid_atom(lay)?;
    if tie.r_h6.len() != atom.log_size as usize {
        return Err(h6_tie_refused(
            V4Site::Input,
            format!("r_h6 len {}, owed {}", tie.r_h6.len(), atom.log_size),
        ));
    }
    if tie.kappa.is_zero() {
        return Err(h6_tie_refused(V4Site::Input, "zero mask weight kappa"));
    }
    let home_end = tie.head_home_cell.checked_add(4);
    if tie.head_home_cell < HEAD_H6_GRID_TIE_HOME
        || home_end.is_none_or(|e| e > HEAD_RF_BASE)
        || tie.head_home_cell % 4 != 0
    {
        return Err(h6_tie_refused(
            V4Site::Shape,
            format!("head home {} outside R-S [{HEAD_H6_GRID_TIE_HOME}, {HEAD_RF_BASE})", tie.head_home_cell),
        ));
    }
    let grid_term = LinTerm {
        oracle: ORACLE_HEAD_BWD,
        offset: atom.offset,
        log_size: atom.log_size,
        point: tie.r_h6.clone(),
        coef: E::one(),
    };
    let mask_term = home_term(ORACLE_HEAD_BWD, tie.head_home_cell, tie.kappa)?;
    Ok(LinClaim {
        terms: vec![grid_term, mask_term],
        value: tie.value,
    }
    .canonical())
}

/// Builds both C2' opening claims binding `CastGrid(H6)` to Layer 0 `gx0.e_blk`.
pub fn verify_h6_grid_tie(
    lay: &OHeadBwdLayout,
    tie: &HeadH6GridTie,
    gx0_eblk: AtomSpec,
    layer0_home_oracle: u32,
    layer0_home_cell: u64,
) -> Result<HeadH6GridTieClaims, Refused> {
    let (_, off, bk) = h6_grid_atom(lay)?;
    let head_claim = h6_grid_claim(lay, tie)?;
    if gx0_eblk.log_size as usize != bk {
        return Err(h6_tie_refused(
            V4Site::Shape,
            format!("gx0.e_blk log_size {}, owed bk {bk}", gx0_eblk.log_size),
        ));
    }
    if gx0_eblk.oracle == ORACLE_HEAD_BWD || gx0_eblk.oracle == ORACLE_HEAD_MASK {
        return Err(h6_tie_refused(
            V4Site::Shape,
            format!("gx0.e_blk oracle {} must be Layer 0 O1, not head", gx0_eblk.oracle),
        ));
    }
    if gx0_eblk.offset % (1u64 << gx0_eblk.log_size) != 0 {
        return Err(h6_tie_refused(V4Site::Shape, "gx0.e_blk unaligned"));
    }
    if layer0_home_oracle != gx0_eblk.oracle || layer0_home_cell % 4 != 0 {
        return Err(h6_tie_refused(V4Site::Shape, "Layer 0 tie home off oracle or alignment"));
    }
    let l0_grid = LinTerm {
        oracle: gx0_eblk.oracle,
        offset: gx0_eblk.offset,
        log_size: gx0_eblk.log_size,
        point: tie.r_h6[..bk].to_vec(),
        coef: E::one(),
    };
    let l0_mask = home_term(layer0_home_oracle, layer0_home_cell, tie.kappa)?;
    let l0_val = tie.value + lift(embed_i128(i128::from(off)));
    let layer0_claim = LinClaim {
        terms: vec![l0_grid, l0_mask],
        value: l0_val,
    }
    .canonical();
    Ok(HeadH6GridTieClaims {
        h6_grid_claim: head_claim,
        layer0_gx0_eblk_claim: layer0_claim,
        checked: 7,
    })
}

/// Paired mutant of [`verify_h6_grid_tie`]: omits `h6_grid_claim` on oracle 11.
#[cfg(any(test, feature = "test-support"))]
pub fn verify_h6_grid_tie_skip_head_claim(
    lay: &OHeadBwdLayout,
    tie: &HeadH6GridTie,
    gx0_eblk: AtomSpec,
    layer0_home_oracle: u32,
    layer0_home_cell: u64,
) -> Result<Vec<LinClaim<E>>, Refused> {
    let claims = verify_h6_grid_tie(lay, tie, gx0_eblk, layer0_home_oracle, layer0_home_cell)?;
    Ok(vec![claims.layer0_gx0_eblk_claim])
}

/// Honest witness, masks and proof of the head (test-support builds).
#[cfg(any(test, feature = "test-support"))]
pub mod prover {
    use super::*;
    use crate::fasr_next::b1_k17::prover::{self as cast, CastWitness};
    use crate::fasr_next::b1_k17::reference::CastPlan;
    use crate::fasr_next::block_rne_norm::prover::{self as norm, NormWitness};
    use crate::fasr_next::block_rne_norm::reference::NormPlan;
    use crate::fasr_next::nonneg_div::leaf::check::SparseCells;
    use crate::fasr_next::nonneg_div::prover::{self as div, DivWitness};
    use crate::tv::deg5_zc::prover::ZcMasks;

    pub struct HeadWitness {
        pub div: DivWitness,
        pub casts: Vec<CastWitness>,
        pub norms: Vec<NormWitness>,
    }

    pub struct HeadMasks {
        pub div: ZcMasks,
        pub casts: Vec<ZcMasks>,
        pub norms: Vec<ZcMasks>,
    }

    /// The honest witness from the division inputs and the arm plans.
    pub fn witness(lay: &OHeadBwdLayout, e: &[u64], d_rows: &[u64], casts: &[CastPlan], norms: &[NormPlan]) -> Result<HeadWitness, String> {
        Ok(HeadWitness {
            div: div::witness(&lay.div, e, d_rows)?,
            casts: lay.casts.iter().zip(casts).map(|(l, p)| cast::witness(l, p)).collect::<Result<_, _>>()?,
            norms: lay.norms.iter().zip(norms).map(|(l, p)| norm::witness(l, p)).collect::<Result<_, _>>()?,
        })
    }

    /// The masks of every arm, each seeded by its PRF id.
    pub fn masks(lay: &OHeadBwdLayout) -> Result<HeadMasks, String> {
        let seed = |a: HeadArm| u64::from(a.prf_id());
        Ok(HeadMasks {
            div: div::masks(&lay.div, seed(HeadArm::Div))?,
            casts: lay.casts.iter().zip(HeadArm::CASTS).map(|(l, a)| cast::masks(&l.statement()?, seed(a))).collect::<Result<_, String>>()?,
            norms: lay.norms.iter().zip(HeadArm::NORMS).map(|(l, a)| norm::masks(&l.statement()?, seed(a))).collect::<Result<_, String>>()?,
        })
    }

    /// Every arm's committed and mask cells into `cells`.
    pub fn commit(lay: &OHeadBwdLayout, w: &HeadWitness, m: &HeadMasks, cells: &mut SparseCells) -> Result<(), String> {
        div::commit(&lay.div, &w.div, &m.div, cells)?;
        for ((l, cw), cm) in lay.casts.iter().zip(&w.casts).zip(&m.casts) {
            cast::commit(&l.statement()?, cw, cm, cells)?;
        }
        for ((l, nw), nm) in lay.norms.iter().zip(&w.norms).zip(&m.norms) {
            norm::commit(&l.statement()?, nw, nm, cells)?;
        }
        Ok(())
    }

    /// The prover in the verifier's event order (the oracle check is the
    /// verifier's, so forgery tests can prove an off-oracle layout).
    pub fn prove<F: FsChain>(ch: &mut F, lay: &OHeadBwdLayout, w: &HeadWitness, m: &HeadMasks) -> Result<OHeadBwdProof, String> {
        lay.check_layout()?;
        ch.absorb(HEAD_STMT, &lay.encode());
        let div = div::prove(ch, &lay.div, &w.div, &m.div)?;
        let mut casts = Vec::with_capacity(4);
        for ((l, cw), cm) in lay.casts.iter().zip(&w.casts).zip(&m.casts) {
            casts.push(cast::prove(ch, l, &l.statement()?, cw, cm)?);
        }
        let mut norms = Vec::with_capacity(3);
        for ((l, nw), nm) in lay.norms.iter().zip(&w.norms).zip(&m.norms) {
            norms.push(norm::prove(ch, l, &l.statement()?, nw, nm)?);
        }
        Ok(OHeadBwdProof { div, casts, norms })
    }
}

#[cfg(test)]
mod tests {
    use super::prover::*;
    use super::*;
    use crate::fasr_next::b1_k17::reference::{plan as cast_plan, CastPlan};
    use crate::fasr_next::b1_k17::{AtomKey, LU_RANGE_L};
    use crate::fasr_next::block_rne_norm::reference::{plan as norm_plan, NormPlan};
    use crate::fasr_next::block_rne_norm::{LU_EDGE, LU_QCAP_TOP, LU_R, NAME_HEAD_OP_FRAC};
    use crate::fasr_next::field::{canon, ChallengeField, B};
    use crate::fasr_next::fs::Blake3Chain;
    use crate::fasr_next::nonneg_div::leaf::check::{balance, put_multiplicities, SparseCells};
    use crate::fasr_next::nonneg_div::reference::div_row;
    use crate::fasr_next::nonneg_div::LU_QUOTIENT;
    use crate::tv::deg5_zc::prover::{check_closings, NAME_ZC_CLOSE};
    use crate::tv::SplitMix;
    use ark_ff::{Field, Zero};

    const ROOT: Tag = Tag::new(b"b3/test_root");
    const C2L: CastShape = CastShape { n_c: 2, bk: 2, rbits: 1, limbs: Limbs::Two };
    /// Toy `H2`: `dlogits`, 4 tokens x 8.
    const C3L: CastShape = CastShape { n_c: 2, bk: 1, rbits: 2, limbs: Limbs::Two };
    /// Toy `H3`: `dlogits^T`, 8 x 4 tokens.
    const C3T: CastShape = CastShape { n_c: 1, bk: 1, rbits: 3, limbs: Limbs::Two };
    const C1L: CastShape = CastShape { n_c: 2, bk: 2, rbits: 2, limbs: Limbs::One };
    const N3: NormShape = NormShape { mode: NormMode::L3, nb: 1, rib: 2, nj: 2, w_q: 23 };
    const N2: NormShape = NormShape { mode: NormMode::L2, nb: 1, rib: 2, nj: 2, w_q: 23 };
    /// `HN0` at `F = 20` on `H4`'s 64 elements: `sh0 = 8`, `Qcap0 = 2^17`.
    const N0: NormShape = NormShape { mode: NormMode::FixedShift { sh: 8, qcap: 1 << 17 }, nb: 0, rib: 0, nj: 6, w_q: 0 };
    const TOY: HeadShapes = HeadShapes {
        div: DivShape { k: 5, row_bits: 2, d_top: 5, form: DenomForm::Private },
        casts: [C3L, C3T, C1L, C1L],
        norms: [N3, N2, N0],
        head_op_f: 20,
    };
    /// Token 1 targets a row of `p = 0` (`dlogits = -mant 2^24` there);
    /// token 3 is loss-masked (`e = [v = 0]`, `D = 1`, target 0).
    const TOY_TARGETS: [u32; 4] = [5, 0, 7, 0];
    /// `H2`, `H3` at the Nano `cs.mant` on `2^(-24 - cs.shift) = 2^-55`.
    const MANT: i128 = NANO_DLOGITS_SCALE;
    const G_DL: i64 = -55;
    const TOY_MIRROR: [HeadInput; 12] = [
        HeadInput::CeE,
        HeadInput::CeP,
        HeadInput::CeD,
        HeadInput::CastW(HeadArm::H6),
        HeadInput::CastGrid(HeadArm::H6),
        HeadInput::NormN(HeadArm::Hn1),
        HeadInput::NormEIn(HeadArm::Hn1),
        HeadInput::NormRnz(HeadArm::Hn1),
        HeadInput::NormN(HeadArm::Hn2),
        HeadInput::NormEIn(HeadArm::Hn2),
        HeadInput::NormRnz(HeadArm::Hn2),
        HeadInput::NormN(HeadArm::Hn0),
    ];

    fn chain(cells: &SparseCells) -> Blake3Chain {
        let mut ch = Blake3Chain::new(b"b3-head-test", 7, E::FIELD_ID, &[0u8; 32]);
        ch.absorb(ROOT, &cells.root());
        ch
    }

    /// The inputs on `map`'s mirrors: `ce_e` falls back to `Patch 2C` cell
    /// 0, `H2` and `H3` read `ce_p` (`dlogits` is virtual) on `2^-55`; `H4`
    /// reads `x_op_final`; the 2-limb `H6` grid is `2^-20`, the norms read
    /// `e_in - 3`.
    fn inputs_of(map: &HeadMap, targets: &[u32], mant: i128) -> HeadInputs {
        let m = |i: HeadInput| map.input_spec(i).unwrap_or_else(|| panic!("no mirror {i:?}"));
        let ce_p = m(HeadInput::CeP);
        let s = &map.shapes;
        let grid = |a: HeadArm, l: Limbs| match l {
            Limbs::One => GridSrc::Atom(m(HeadInput::CastGrid(a)), 0),
            Limbs::Two if matches!(a, HeadArm::H2 | HeadArm::H3) => GridSrc::Const(G_DL),
            Limbs::Two => GridSrc::Const(-20),
        };
        let x_op = map.spec(HeadSlot::Norm(HeadArm::Hn0, NormCol::Q)).unwrap();
        let e_in = |a: HeadArm| Some((m(HeadInput::NormEIn(a)), -3));
        let rnz = |a: HeadArm| Some(m(HeadInput::NormRnz(a)));
        HeadInputs {
            ce_e: map.input_spec(HeadInput::CeE).or_else(|| map.spec(HeadSlot::Patch2C(0))).unwrap(),
            ce_p,
            ce_d: m(HeadInput::CeD),
            cast_w: [ce_p, ce_p, x_op, m(HeadInput::CastW(HeadArm::H6))],
            cast_grid: [grid(HeadArm::H2, s.casts[0].limbs), grid(HeadArm::H3, s.casts[1].limbs), GridSrc::Const(s.h4_grid()), grid(HeadArm::H6, s.casts[3].limbs)],
            norm_n: [m(HeadInput::NormN(HeadArm::Hn1)), m(HeadInput::NormN(HeadArm::Hn2)), m(HeadInput::NormN(HeadArm::Hn0))],
            norm_e_in: [e_in(HeadArm::Hn1), e_in(HeadArm::Hn2), None],
            norm_rnz: [rnz(HeadArm::Hn1), rnz(HeadArm::Hn2), None],
            targets: Arc::new(targets.to_vec()),
            dlogits_scale: mant,
        }
    }

    fn toy_layout() -> OHeadBwdLayout {
        let map = HeadMap::with_mirror(TOY, &TOY_MIRROR).unwrap();
        let inputs = inputs_of(&map, &TOY_TARGETS, MANT);
        OHeadBwdLayout::new(map, inputs).unwrap()
    }

    /// 4 rows of 8; row 1 holds `D = 2^24 + 1` over `e = 0` (the `p_fake`
    /// row), row 3 the loss-masked `e = [v = 0]`, `D = 1`.
    fn div_inputs() -> (Vec<u64>, Vec<u64>) {
        let mut r = SplitMix(0xD100);
        let mut e: Vec<u64> = (0..32).map(|_| r.below((1 << 16) + 1)).collect();
        e[8..16].iter_mut().for_each(|v| *v = 0);
        e[24..32].iter_mut().enumerate().for_each(|(v, x)| *x = u64::from(v == 0));
        let mut d: Vec<u64> = (0..4).map(|s| e[8 * s..8 * s + 8].iter().sum::<u64>().max(1)).collect();
        d[1] = (1 << 24) + 1;
        (e, d)
    }

    /// The toy `dlogits = mant (p - 2^24 onehot)` by its own formula, at
    /// `mant`: `(s, v)` rows for `H2`, `(v, s)` rows for `H3`.
    fn dlogits_at(mant: i128, transpose: bool) -> Vec<i128> {
        let (e, d) = div_inputs();
        let at = |s: usize, v: usize| {
            let p = i128::from(div_row(e[8 * s + v], d[s], TOY.div.d_top).unwrap().p);
            mant * (p - if TOY_TARGETS[s] as usize == v { 1 << 24 } else { 0 })
        };
        (0..32).map(|x| if transpose { at(x % 4, x / 4) } else { at(x / 8, x % 8) }).collect()
    }

    fn dlogits(transpose: bool) -> Vec<i128> {
        dlogits_at(MANT, transpose)
    }

    fn dl_plan(shape: CastShape, w: &[i128]) -> CastPlan {
        cast_plan(shape, w, &vec![G_DL; 1 << shape.kb()]).unwrap()
    }

    fn cast_1l() -> CastPlan {
        let mut w = vec![0i128; 64];
        w[0..4].copy_from_slice(&[300, -120, 17, 0]);
        w[4..8].copy_from_slice(&[40, 3, -2, 1]);
        w[8..12].copy_from_slice(&[1, 0, 0, 1]);
        w[16..20].copy_from_slice(&[1 << 24, 0, 5, 0]);
        w[48..52].copy_from_slice(&[300_000, 0, -7, 0]);
        let grow = [-10i64, -24, 0, -10];
        let g: Vec<i64> = (0..16).map(|t| grow[t >> 2]).collect();
        cast_plan(C1L, &w, &g).unwrap()
    }

    /// Block 0: Case 1 at `e = 55` with rows at `sh = 55`; block 1: Case 2.
    fn norm_l3() -> NormPlan {
        let mut n = vec![0i128; 32];
        n[0..4].copy_from_slice(&[1 << 23, -5, 3, 0]);
        n[4..8].copy_from_slice(&[1 << 60, (1 << 59) + 12_345, -(1 << 58), 7]);
        n[8..12].copy_from_slice(&[1 << 24, 0, -1, 0]);
        n[16..20].copy_from_slice(&[(1 << 47) + 5 * (1 << 30), 9, 0, -2]);
        norm_plan(N3, &n, &[55, 0, 0, 0, 30, 30, 30, 30], &[1, 1, 1, 0, 1, 0, 0, 0], &[None; 2]).unwrap()
    }

    /// The `|N| = 2^40` boundary block (`e = 17` unique), block 1 inactive.
    fn norm_l2(force: Option<i64>) -> NormPlan {
        let mut n = vec![0i128; 32];
        n[0] = 1 << 40;
        n[1] = 3;
        norm_plan(N2, &n, &[0; 8], &[1, 0, 0, 0, 0, 0, 0, 0], &[force, None]).unwrap()
    }

    /// The toy `x_op_final` (`H4`'s data), `|q| <= Qcap0 = 2^17`.
    fn x_op() -> Vec<i128> {
        let mut q = vec![0i128; 64];
        q[0..4].copy_from_slice(&[300, -120, 17, 0]);
        q[4..8].copy_from_slice(&[40, 3, -2, 1]);
        q[8..12].copy_from_slice(&[1, 0, 0, 1]);
        q[16..20].copy_from_slice(&[1 << 17, 0, 5, 0]);
        q[48..52].copy_from_slice(&[100_000, 0, -7, -(1 << 17)]);
        q
    }

    /// `HN0` on `normed_final = 2^8 q + d` with `|d| <= 3`: `RNE` gives `q`.
    fn norm_hn0() -> NormPlan {
        let n: Vec<i128> = x_op().iter().enumerate().map(|(x, &q)| (q << 8) + (x as i128 % 7) - 3).collect();
        let p = norm_plan(N0, &n, &[], &[], &[]).unwrap();
        assert_eq!(p.elems.iter().map(|e| e.q).collect::<Vec<_>>(), x_op());
        p
    }

    struct Toy {
        e: Vec<u64>,
        d: Vec<u64>,
        casts: Vec<CastPlan>,
        norms: Vec<NormPlan>,
    }

    fn toy() -> Toy {
        let (e, d) = div_inputs();
        let h4 = cast_plan(C1L, &x_op(), &[TOY.h4_grid(); 16]).unwrap();
        let casts = vec![dl_plan(C3L, &dlogits(false)), dl_plan(C3T, &dlogits(true)), h4, cast_1l()];
        Toy { e, d, casts, norms: vec![norm_l3(), norm_l2(None), norm_hn0()] }
    }

    fn wit(lay: &OHeadBwdLayout, t: &Toy) -> HeadWitness {
        witness(lay, &t.e, &t.d, &t.casts, &t.norms).unwrap()
    }

    type Verify<'a> = &'a dyn Fn(&mut Blake3Chain, &OHeadBwdLayout, &OHeadBwdProof) -> Result<HeadOut, Refused>;

    /// The mutant verifier without [`OHeadBwdLayout::check_oracles`] and
    /// without the `{11}` scope rule, on `scope`.
    fn no_oracle_check(scope: Vec<u32>) -> impl Fn(&mut Blake3Chain, &OHeadBwdLayout, &OHeadBwdProof) -> Result<HeadOut, Refused> {
        move |ch: &mut Blake3Chain, lay: &OHeadBwdLayout, pf: &OHeadBwdProof| {
            lay.check_layout().map_err(shape_refused)?;
            let tables = lay.tables().map_err(shape_refused)?;
            let (args, lu) = verify_arms(ch, lay, pf)?;
            let scoped = check_scope(&args, &tables, &scope)?;
            Ok(HeadOut { args, lu, scoped })
        }
    }

    fn run(lay: &OHeadBwdLayout, w: &HeadWitness, drop: &[&str]) -> Result<(usize, usize, usize), String> {
        run_with(lay, w, drop, &|ch, l, p| verify_head_bwd(ch, l, p))
    }

    /// The mutant verifier without [`OHeadBwdLayout::check_dlogits`].
    fn no_dlogits_check(ch: &mut Blake3Chain, lay: &OHeadBwdLayout, pf: &OHeadBwdProof) -> Result<HeadOut, Refused> {
        lay.check_layout().map_err(shape_refused)?;
        lay.check_oracles().map_err(shape_refused)?;
        let tables = lay.tables().map_err(shape_refused)?;
        let (args, lu) = verify_arms(ch, lay, pf)?;
        let scoped = check_scope(&args, &tables, &lay.scope())?;
        Ok(HeadOut { args, lu, scoped })
    }

    /// The composed check: cells, multiplicities, prove, wire round trip,
    /// verify, every closing, the LogUp balance of all arms at once; `drop`
    /// takes lookups off both sides (mutants), `verify` is the verifier.
    fn run_with(lay: &OHeadBwdLayout, w: &HeadWitness, drop: &[&str], verify: Verify) -> Result<(usize, usize, usize), String> {
        let (closings, bal, scoped) = run_parts(lay, w, drop, verify)?;
        let mut n = 0;
        for (_, c) in closings {
            n += c?;
        }
        Ok((n, bal?, scoped))
    }

    type Closings = Vec<(HeadArm, Result<usize, String>)>;

    /// [`run_with`] without the stop at the first refusal: the verdict of
    /// each arm's closings, then of the LogUp balance.
    fn run_parts(lay: &OHeadBwdLayout, w: &HeadWitness, drop: &[&str], verify: Verify) -> Result<(Closings, Result<usize, String>, usize), String> {
        let m = masks(lay)?;
        let mut cells = SparseCells::default();
        commit(lay, w, &m, &mut cells)?;
        let tabs = lay.tables()?;
        let lus: Vec<Lookup> = lay.lookups()?.into_iter().filter(|l| !drop.contains(&l.name)).collect();
        // a key off its table leaves every multiplicity 0; the balance names it
        let _ = put_multiplicities(&mut cells, &lus, &tabs);
        let wire = prove(&mut chain(&cells), lay, w, &m)?.encode();
        let pf = OHeadBwdProof::decode(&wire).map_err(|r| r.why)?;
        assert_eq!(pf.encode(), wire, "wire round trip");
        let mut vch = chain(&cells);
        let out = verify(&mut vch, lay, &pf).map_err(|r| format!("verifier: {}", r.why))?;
        assert_eq!(out.args.iter().map(|a| a.0).collect::<Vec<_>>(), HeadArm::ALL.to_vec());
        let closings = out.args.iter().map(|(arm, a)| (*arm, check_closings(&cells, &a.zc))).collect();
        let lus: Vec<Lookup> = out.lookups().into_iter().filter(|l| !drop.contains(&l.name)).collect();
        Ok((closings, balance(&cells, &lus, &tabs, &out.lu), out.scoped))
    }

    fn off(name: &str, x: usize) -> String {
        format!("{name}: key off its table at row {x}")
    }

    /// (author: Deepak Buddha) The v2.6 census sums to `63,011,616`; the
    /// built Nano map ends at `63,268,352` (`HN1`, `HN2` commit `qle` and
    /// `t_oh`, `+262,144`; the meta and mult groups pack `5,408` tighter),
    /// `64,579,328` with the 6 boundary mirrors, `64,580,608` with every
    /// row input mirrored too, all `<= 66,060,288`; the 8 arm masks fit
    /// their `2^11` slots in front of `R-B`; ids, domains, the tail domain,
    /// the opening layer field and PRF ids are the locked ones; the Nano
    /// layout reads oracle 11 only; `H2` and `H3` read `ce_p` with the 256
    /// public targets (`rot` 0 and 8), so `dlogits` adds 0 cells.
    #[test]
    fn o_head_bwd_nano_census_and_cell_map() {
        assert_eq!(SPEC_CENSUS.iter().map(|c| c.1).sum::<u64>(), SPEC_CENSUS_TOTAL);
        assert_eq!(HEAD_DATA_CEIL - SPEC_CENSUS_TOTAL, 3_048_672);
        let nano = HeadShapes::nano(20).unwrap();
        let map = HeadMap::new(nano).unwrap();
        assert_eq!(map.end(), 63_268_352);
        let rows = [
            (HeadGroup::Mr, 33_554_432, 1 << 24),
            (HeadGroup::Patch2C, 3_212_544, 0),
            (HeadGroup::CeDiv, 4_194_560, 4_194_560),
            (HeadGroup::CastElem, 19_660_800, 19_660_800),
            (HeadGroup::CastTile, 311_296, 311_296),
            (HeadGroup::NormElem, 1_245_184, 1_245_184),
            (HeadGroup::GEmbScat, 1_048_576, 0),
            (HeadGroup::FloorHead, 8_192, 4_608),
            (HeadGroup::CastRowMeta, 8_192, 5_120),
            (HeadGroup::NormMeta, 8_192, 4_686),
            (HeadGroup::LuMults, 16_384, 10_760),
        ];
        for (g, cells, used) in rows {
            assert_eq!(map.group_cells(g), cells, "{g:?} cells");
            if used > 0 {
                assert_eq!(map.group_used(g), used, "{g:?} used");
            }
        }
        assert_eq!(rows.iter().map(|r| r.1).sum::<u64>(), map.end());
        assert_eq!(map.end() - SPEC_CENSUS_TOTAL, 4 * (1 << 16) - (46_368 - 3 * 8_192 - 16_384));
        use HeadInput::{CastGrid, CastW, CeD, CeP, NormEIn, NormN, NormRnz};
        let six = [CeP, CeD, NormN(HeadArm::Hn0), CastW(HeadArm::H6), NormN(HeadArm::Hn1), NormN(HeadArm::Hn2)];
        let mirrored = HeadMap::with_mirror(nano, &six).unwrap();
        assert_eq!((mirrored.end(), HEAD_DATA_CEIL - mirrored.end()), (64_579_328, 1_480_960));
        let mut all = six.to_vec();
        all.extend([CastGrid(HeadArm::H6), NormEIn(HeadArm::Hn1), NormRnz(HeadArm::Hn1), NormEIn(HeadArm::Hn2), NormRnz(HeadArm::Hn2)]);
        let full = HeadMap::with_mirror(nano, &all).unwrap();
        // The H6 grid is per tile (2^9 cells), not per row.
        assert_eq!((full.end(), HEAD_DATA_CEIL - full.end()), (64_580_864, 1_479_424));
        assert_eq!(full.group_cells(HeadGroup::Inputs), (1 << 20) + 4 * (1 << 16) + 5 * (1 << 8) + (1 << 9));
        assert!(HeadMap::with_mirror(nano, &[NormEIn(HeadArm::Hn0)]).unwrap_err().contains("no input"));
        assert!(HeadMap::with_mirror(nano, &[CeP, CeP]).unwrap_err().contains("named twice"));
        assert_eq!(map.col_offset(HeadSlot::RangeMult), Some(0));
        assert_eq!(map.col_offset(HeadSlot::Patch2C(0)), Some(33_554_432));
        assert_eq!(map.col_offset(HeadSlot::Div(DivCol::RLo)), Some(36_700_160));
        assert_eq!(map.col_offset(HeadSlot::GEmbScat), Some(59_768_832));
        let fh = map.groups.iter().find(|g| g.0 == HeadGroup::FloorHead).unwrap().1;
        assert_eq!(map.col_offset(HeadSlot::Cast(HeadArm::H3, CastCol::EFloor)), Some(fh));
        assert_eq!(map.col_offset(HeadSlot::Cast(HeadArm::H4, CastCol::EFloor)), Some(fh + 4_096));
        assert_eq!(map.col_offset(HeadSlot::Cast(HeadArm::H6, CastCol::EFloor)), Some(fh + 4_352));
        assert_eq!(HEAD_SLOT_BASE + (1 << HEAD_SLOT_LOG), 66_584_576);
        assert_eq!(HeadArm::Hn0.mask_base() + (1 << HEAD_ARM_MASK_LOG), HEAD_RB_FREE_BASE);
        let regions = (HEAD_RS_BASE - HEAD_SLOT_BASE, HEAD_RF_BASE - HEAD_RS_BASE, HEAD_RC_BASE - HEAD_RF_BASE, HEAD_SLOT_BASE + (1 << HEAD_SLOT_LOG) - HEAD_RC_BASE);
        assert_eq!(regions, (393_216, 65_536, 32_768, 32_768), "R-B, R-S, R-F, R-C");
        assert!(HEAD_SLOT_BASE + (1 << HEAD_SLOT_LOG) <= (1u64 << HEAD_LOG_N) - (2_048 << HEAD_LOG_M));
        let ids: Vec<u32> = HeadArm::ALL.iter().map(|a| a.prf_id()).collect();
        assert_eq!(ids, (5_201..=5_208).collect::<Vec<u32>>());
        assert!(ids.iter().all(|i| (HEAD_PRF_CORE..=HEAD_PRF_LAST).contains(i)));
        assert_eq!((ORACLE_HEAD_BWD, ORACLE_HEAD_MASK, HEAD_DOMAIN, HEAD_MASK_DOMAIN), (11, 12, 0xC200_000B, 0xC200_020C));
        assert_eq!((HEAD_TAIL_DOMAIN_BASE, HEAD_OPEN_LAYER_FIELD), (0xC201_0200, 0x0002_0000));
        let enc = map.encode();
        for w in [HEAD_RB_FREE_BASE, HEAD_RS_BASE, HEAD_RF_BASE, HEAD_RC_BASE, u64::from(HEAD_TAIL_DOMAIN_BASE), u64::from(HEAD_OPEN_LAYER_FIELD)] {
            assert!(enc.chunks(8).any(|c| c == &w.to_le_bytes()[..]), "{w:#x} in the frame");
        }
        assert_ne!(HeadMap::new(HeadShapes::nano(21).unwrap()).unwrap().encode(), enc, "F is bound");
        assert!(HeadShapes::nano(4).unwrap_err().starts_with(NAME_HEAD_OP_FRAC));
        assert!(HeadShapes::nano(36).unwrap_err().starts_with(NAME_HEAD_OP_FRAC));
        let targets: Vec<u32> = (0..256u32).map(|s| (37 * s + 5) % 4_096).collect();
        let lay = OHeadBwdLayout::new(full.clone(), inputs_of(&full, &targets, NANO_DLOGITS_SCALE)).unwrap();
        let ffh = full.groups.iter().find(|g| g.0 == HeadGroup::FloorHead).unwrap().1;
        assert_eq!((lay.casts[1].col_offset(CastCol::EFloor), ffh - fh), (Some(ffh), (1 << 20) + 4 * (1 << 16)));
        assert_eq!((lay.scope(), lay.inputs.ce_e, lay.casts[2].w), (vec![ORACLE_HEAD_BWD], full.spec(HeadSlot::Patch2C(0)).unwrap(), full.spec(HeadSlot::Norm(HeadArm::Hn0, NormCol::Q)).unwrap()));
        assert!(lay.inputs.atoms().iter().all(|a| a.oracle == ORACLE_HEAD_BWD && a.offset + (1 << a.log_size) <= full.end()));
        assert_eq!(lay.casts[2].grid, GridSrc::Const(-12));
        let (ce_p, oh) = (lay.inputs.ce_p, -8_421_505 * (1i128 << 24));
        let (r2, r3) = (&lay.casts[0].w_read, &lay.casts[1].w_read);
        assert_eq!((lay.casts[0].w, lay.casts[1].w, r2.rot, r3.rot), (ce_p, ce_p, 0, 8));
        assert_eq!((r2.scale, r3.scale, lay.inputs.dlogits_scale), (8_421_505, 8_421_505, 8_421_505));
        assert!([r2, r3].iter().all(|r| r.add.len() == 256 && r.add.iter().all(|a| a.1 == oh)));
        assert_eq!((r2.add_at(5), r2.add_at(6), r3.add_at(5 << 8), r3.add_at(5)), (oh, 0, oh, 0));
        assert_eq!((targets[255], r2.add_at((255 << 12) | 1_248), r3.add_at((1_248 << 8) | 255)), (1_248, oh, oh));
        assert!(lay.casts[2..].iter().all(|c| c.w_read.is_identity()));
        assert!(lay.check_dlogits().is_ok());
        assert!(HeadMap::with_mirror(nano, &[CastW(HeadArm::H2)]).unwrap_err().contains("no input"));
        assert!(HeadMap::with_mirror(nano, &[CastW(HeadArm::H3)]).unwrap_err().contains("no input"));
        let m = NANO_DLOGITS_SCALE;
        assert!(dlogits_read(nano.div, &targets[1..], m, false).unwrap_err().contains("255 targets"));
        assert!(dlogits_read(nano.div, &[4_096; 256], m, true).unwrap_err().contains("targets"));
        for bad in [0, -m, 1 << 32] {
            assert!(dlogits_read(nano.div, &targets, bad, false).unwrap_err().contains("dlogits scale"), "{bad}");
        }
    }

    /// (author: Deepak Buddha) The 8 arms prove and verify on 1 transcript
    /// over 1 cell set with every input on oracle 11: every closing holds,
    /// the composed LogUp balance holds, every claim term, leaf atom and
    /// table lies in the scope `{11}`.
    #[test]
    fn o_head_bwd_honest_round_trip_verifies_end_to_end() {
        let lay = toy_layout();
        assert_eq!(lay.scope(), vec![ORACLE_HEAD_BWD]);
        assert!(lay.inputs.atoms().iter().all(|a| a.oracle == ORACLE_HEAD_BWD));
        let (n, leaves, scoped) = run(&lay, &wit(&lay, &toy()), &[]).unwrap();
        assert!(n > 0 && leaves > 0 && scoped > 0, "{n} closings, {leaves} leaves, {scoped} scoped");
        assert_eq!(leaves, lay.lookups().unwrap().iter().map(|l| 1usize << l.k).sum::<usize>());
    }

    /// (author: Deepak Buddha) `F-div-bwd` (1) in the head: `p_fake = (D -
    /// 1) (2D)^-1 mod p` at `e = 0`, `D = 2^24 + 1`, on the 1 committed
    /// `ce_p`, meets the division gates and is refused at
    /// `QuotientRangeLogUp`; the mutant without that leaf clears the
    /// balance, and the `H2`, `H3` casts of `dlogits` still refuse it.
    #[test]
    fn f_div_bwd_p_fake_is_refused_in_the_head() {
        let lay = toy_layout();
        let t = toy();
        let mut w = wit(&lay, &t);
        let dd = t.d[1];
        let fake = canon(B::from(dd - 1) * B::from(2 * dd).inverse().unwrap());
        let x = 12;
        let mut set = |a: AtomSpec, v: B| w.div.col_mut(&a).unwrap()[x] = v;
        set(lay.div.p, B::from(fake));
        set(lay.div.col_spec(DivCol::RLo).unwrap(), B::from(1u64));
        set(lay.div.col_spec(DivCol::RHi).unwrap(), B::zero());
        set(lay.div.col_spec(DivCol::SLo).unwrap(), B::zero());
        for c in &mut w.casts[..2] {
            c.col_mut(AtomKey::W)[x] = B::from(fake);
        }
        let verify = |ch: &mut Blake3Chain, l: &OHeadBwdLayout, p: &OHeadBwdProof| verify_head_bwd(ch, l, p);
        for drop in [vec![], vec![LU_QUOTIENT]] {
            let (closings, bal, _) = run_parts(&lay, &w, &drop, &verify).unwrap();
            for (arm, c) in closings {
                match arm {
                    HeadArm::H2 | HeadArm::H3 => assert_eq!(c.unwrap_err(), format!("{NAME_ZC_CLOSE}: sigma"), "{arm:?}"),
                    _ => assert!(c.is_ok(), "{arm:?}"),
                }
            }
            match drop.is_empty() {
                true => assert_eq!(bal.unwrap_err(), off(LU_QUOTIENT, x)),
                false => assert!(bal.is_ok(), "mutant without the quotient leaf"),
            }
        }
    }

    /// (author: Deepak Buddha) `H2` and `H3` read `dlogits = mant (ce_p -
    /// 2^24 onehot)` at the Nano `mant = 8,421,505` (`H3` transposed); the
    /// loss-masked row reads 0. On the committed `ce_p`, a cast of `dlogits
    /// + 1` at a target cell (the onehot 1 ulp off) or of `dlogits` at
    /// `mant + 1` (the scale 1 ulp off) is refused at its closing; a layout
    /// reading that ulp is refused before any event, and the mutant
    /// verifier without that binding accepts the forgery.
    #[test]
    fn f_cast_bwd_dlogits_onehot_ulp_is_refused_in_the_head() {
        let lay = toy_layout();
        assert_eq!((MANT, div_row(1, 1, TOY.div.d_top).unwrap().p), (8_421_505, 1 << 24));
        assert!(dlogits(false)[24..].iter().all(|&w| w == 0) && (0..8).all(|v| dlogits(true)[4 * v + 3] == 0), "the masked row");
        let honest = wit(&lay, &toy());
        let m = masks(&lay).unwrap();
        let mut cells = SparseCells::default();
        commit(&lay, &honest, &m, &mut cells).unwrap();
        let pf = prove(&mut chain(&cells), &lay, &honest, &m).unwrap();
        let s = 2;
        let v = TOY_TARGETS[s] as usize;
        for (i, transpose, shape, x) in [(0, false, C3L, 8 * s + v), (1, true, C3T, 4 * v + s)] {
            let wcol = |w: &HeadWitness| w.casts[i].cols.iter().find(|c| c.0 == AtomKey::W).unwrap().2.clone();
            let mut q_oh = dlogits(transpose);
            assert!(q_oh[x] < 0, "the target cell");
            q_oh[x] += 1;
            let mut ml_oh = lay.clone();
            let add: Vec<(u64, i128)> = lay.casts[i].w_read.add.iter().map(|&(r, a)| (r, if r == x as u64 { a + 1 } else { a })).collect();
            assert_eq!(add.iter().filter(|a| a.1 != -(MANT << 24)).count(), 1);
            ml_oh.casts[i].w_read.add = Arc::new(add);
            let mut ml_sc = lay.clone();
            ml_sc.casts[i].w_read = dlogits_read(TOY.div, &TOY_TARGETS, MANT + 1, transpose).unwrap();
            for (what, ml, q) in [("onehot", ml_oh, q_oh), ("scale", ml_sc, dlogits_at(MANT + 1, transpose))] {
                let mut f = toy();
                f.casts[i] = dl_plan(shape, &q);
                let wf = wit(&ml, &f);
                assert_eq!(wcol(&wf), wcol(&honest), "{what} {i}: the committed ce_p");
                assert_eq!(run(&lay, &wf, &[]).unwrap_err(), format!("{NAME_ZC_CLOSE}: sigma"), "{what} {i}");
                let mut ch = chain(&cells);
                let before = ch.digest();
                let err = verify_head_bwd(&mut ch, &ml, &pf).err().unwrap();
                assert!(err.why.starts_with(NAME_HEAD_SHAPE) && err.why.contains("owed dlogits") && ch.digest() == before, "{}", err.why);
                assert!(run_with(&ml, &wf, &[], &no_dlogits_check).is_ok(), "{what} {i}: mutant without the dlogits binding");
            }
        }
    }

    /// (author: Deepak Buddha) `F-cast-bwd` in the head: an `H6` code 1 ulp
    /// up is refused at the `l` limb; the mutant without it accepts.
    #[test]
    fn f_cast_bwd_ulp_shift_is_refused_in_the_head() {
        let lay = toy_layout();
        let mut t = toy();
        t.casts[3].elems[0].c += 1;
        t.casts[3].derive(true);
        let w = wit(&lay, &t);
        assert_eq!(run(&lay, &w, &[]).unwrap_err(), off(LU_RANGE_L, 0));
        assert!(run(&lay, &w, &[LU_RANGE_L]).is_ok(), "mutant without the l limb");
    }

    /// (author: Deepak Buddha) `F-wrap-bwd` in the head: on `HN1` at `sh =
    /// 55`, `q + 512` with `r_val - (2^32 - 1)` meets the RNE gate mod `p`
    /// (`512 * 2^55 = 2^64`); `NormQcapRange` refuses it, its mutant accepts.
    #[test]
    fn f_wrap_bwd_qcap_wrap_is_refused_in_the_head() {
        let lay = toy_layout();
        let mut t = toy();
        assert_eq!((t.norms[0].rows[1].sh, t.norms[0].elems[4].q), (55, 32));
        let el = &mut t.norms[0].elems[4];
        el.q += 512;
        el.r_val -= (1i128 << 32) - 1;
        let w = wit(&lay, &t);
        assert_eq!(run(&lay, &w, &[]).unwrap_err(), off(LU_QCAP_TOP, 4));
        assert!(run(&lay, &w, &[LU_QCAP_TOP]).is_ok(), "mutant without the Qcap top leaf");
    }

    /// (author: Deepak Buddha) `F-scale-bwd` (2b) in the head: `HN2` lifted
    /// from the unique `e = 17` to `e = 18` on `|N| = 2^40` is refused at
    /// `edge_slack`; the mutant without those leaves accepts.
    #[test]
    fn f_scale_bwd_boundary_lift_is_refused_in_the_head() {
        let lay = toy_layout();
        let mut t = toy();
        assert_eq!(t.norms[1].blocks[0].e_blk, 17);
        t.norms[1] = norm_l2(Some(18));
        let w = wit(&lay, &t);
        assert_eq!(run(&lay, &w, &[]).unwrap_err(), off(LU_EDGE, 0));
        assert!(run(&lay, &w, &[LU_EDGE]).is_ok(), "mutant without the edge_slack leaves");
    }

    /// (author: Deepak Buddha) `F-wrap-bwd` (8) in the head: `x_op_final`
    /// 1 ulp above `RNE(normed_final / 2^8)` in both `HN0` and `H4` leaves
    /// `r_val < 0`, refused at `NormRemainder`; its mutant accepts.
    #[test]
    fn f_wrap_bwd_x_op_final_ulp_is_refused_in_the_head() {
        let lay = toy_layout();
        let mut t = toy();
        let x = 0;
        let el = &mut t.norms[2].elems[x];
        el.q += 1;
        el.q_lsb = el.q.rem_euclid(2);
        el.qle = el.q_lsb;
        el.r_val = el.n - el.q * 256 + 128 - el.qle;
        assert!(el.r_val < 0);
        let mut q = x_op();
        q[x] += 1;
        t.casts[2] = cast_plan(C1L, &q, &[TOY.h4_grid(); 16]).unwrap();
        let w = wit(&lay, &t);
        assert_eq!(run(&lay, &w, &[]).unwrap_err(), off(LU_R, x));
        assert!(run(&lay, &w, &[LU_R]).is_ok(), "mutant without the r leaf");
    }

    /// (author: Deepak Buddha) `F-tie-bwd` in the head, every refusal before
    /// any event: `HN2` moved to oracle 10 (`O_tail`, opened in `O_end`), an
    /// arm mask moved to oracle 12, an input on oracle 12 or in the mask
    /// slot; then the scope: `{}` is refused at `HeadBwdOpen` after the
    /// arms, `{11, 12}` before any event. The mutant verifier without the
    /// oracle check still refuses `HN2` at `HeadBwdOpen` on `{11}` and
    /// accepts it on `{10, 11}`.
    #[test]
    fn f_tie_bwd_off_oracle_arm_or_input_is_refused() {
        let lay = toy_layout();
        let t = toy();
        let w = wit(&lay, &t);
        let m = masks(&lay).unwrap();
        let mut cells = SparseCells::default();
        commit(&lay, &w, &m, &mut cells).unwrap();
        let pf = prove(&mut chain(&cells), &lay, &w, &m).unwrap();
        let mut moved = lay.clone();
        moved.norms[1].oracle = 10;
        let mut mask = lay.clone();
        mask.casts[0].mask_oracle = ORACLE_HEAD_MASK;
        let mut in12 = lay.clone();
        in12.norms[2].n.oracle = ORACLE_HEAD_MASK;
        in12.inputs.norm_n[2].oracle = ORACLE_HEAD_MASK;
        let mut in_slot = lay.clone();
        in_slot.norms[0].n.offset = HEAD_SLOT_BASE;
        in_slot.inputs.norm_n[0].offset = HEAD_SLOT_BASE;
        let cases = [(moved.clone(), "Hn2 on oracle 10"), (mask, "H2 on oracle 11, its mask on 12"), (in12, "off the oracle-11 data region"), (in_slot, "off the oracle-11 data region")];
        for (bad, want) in cases {
            let mut ch = chain(&cells);
            let before = ch.digest();
            let err = verify_head_bwd(&mut ch, &bad, &pf).err().unwrap();
            assert!(err.site == V4Site::Shape && err.why.starts_with(NAME_HEAD_SHAPE) && err.why.contains(want), "{}", err.why);
            assert_eq!(ch.digest(), before, "{want}: no event before the oracle check");
        }
        assert!(verify_head_bwd(&mut chain(&cells), &lay, &pf).is_ok(), "control");
        let err = verify_head_bwd_scoped(&mut chain(&cells), &lay, &pf, &[]).err().unwrap();
        assert!(err.why.starts_with(&format!("{NAME_HEAD_OPEN}: Div claim on oracle 11")), "{}", err.why);
        let mut ch = chain(&cells);
        let before = ch.digest();
        let err = verify_head_bwd_scoped(&mut ch, &lay, &pf, &[ORACLE_HEAD_BWD, ORACLE_HEAD_MASK]).err().unwrap();
        assert!(err.why.starts_with(&format!("{NAME_HEAD_OPEN}: scope oracle 12")) && ch.digest() == before, "{}", err.why);
        let w10 = wit(&moved, &t);
        let err = run_with(&moved, &w10, &[], &no_oracle_check(vec![ORACLE_HEAD_BWD])).unwrap_err();
        assert!(err.starts_with(&format!("verifier: {NAME_HEAD_OPEN}: Hn2 claim on oracle 10")), "{err}");
        assert!(run_with(&moved, &w10, &[], &no_oracle_check(vec![10, ORACLE_HEAD_BWD])).is_ok(), "mutant without the oracle check");
    }

    /// (author: Deepak Buddha) The wire refuses a cut or padded proof by
    /// name; the layout refuses a moved column, a moved mask, a changed
    /// input, a missing arm, an `H4` input or grid off `x_op_final` on
    /// `2^-min(F, 12)`, an `H2` or `H3` read off `dlogits` (no addend, no
    /// transpose, other targets, scale 1 ulp off, input scale 1 ulp off), a
    /// map `F` or `HN0` off the `F` form, a range or tuple multiplicity
    /// slot shrunk to `2^0` (the tables alone refuse it too), an unaligned
    /// slot, a group of `2^64` or past `2^64` (`end` saturates), all before
    /// any event; the shapes refuse `F` off `HN0`, a 2-limb `H4`, `H2` and
    /// `H3` off the `ce_probs` geometry, a fixed `HN1`; `col_offset` is the
    /// map's.
    #[test]
    fn o_head_bwd_wire_codec_and_layout_check() {
        let lay = toy_layout();
        let w = wit(&lay, &toy());
        let m = masks(&lay).unwrap();
        let mut cells = SparseCells::default();
        commit(&lay, &w, &m, &mut cells).unwrap();
        let wire = prove(&mut chain(&cells), &lay, &w, &m).unwrap().encode();
        for bad in [wire[..wire.len() - 1].to_vec(), [wire.clone(), vec![0]].concat(), [vec![0u8; 8], wire[8..].to_vec()].concat()] {
            assert_eq!(OHeadBwdProof::decode(&bad).unwrap_err().why, NAME_HEAD_WIRE);
        }
        let pf = OHeadBwdProof::decode(&wire).unwrap();
        let mut moved = lay.clone();
        moved.casts[0].cols[0].1 += 1;
        let mut mask = lay.clone();
        mask.norms[0].mask_base += 1 << 4;
        let mut input = lay.clone();
        input.casts[2].w.offset += 1 << 10;
        let mut short = lay.clone();
        short.norms.pop();
        let mut h4w = lay.clone();
        h4w.inputs.cast_w[2].offset += 64;
        h4w.casts[2].w.offset += 64;
        let mut h4g = lay.clone();
        h4g.inputs.cast_grid[2] = GridSrc::Const(-11);
        h4g.casts[2].grid = GridSrc::Const(-11);
        let mut dl = lay.clone();
        dl.casts[0].w_read = AtomRead::default();
        let mut dt = lay.clone();
        dt.casts[1].w_read.rot = 0;
        let mut tg = lay.clone();
        tg.inputs.targets = Arc::new(vec![1, 0, 7, 2]);
        let mut sc = lay.clone();
        sc.casts[0].w_read.scale += 1;
        let mut ms = lay.clone();
        ms.inputs.dlogits_scale += 1;
        let mut f21 = lay.clone();
        f21.map.shapes.head_op_f = 21;
        let mut hn0 = lay.clone();
        hn0.map.shapes.norms[2] = NormShape::hn0_at(21, 6).unwrap();
        hn0.norms[2].shape = hn0.map.shapes.norms[2];
        let slot = |l: &OHeadBwdLayout, f: &dyn Fn(HeadSlot) -> bool| l.map.slots.iter().position(|s| f(s.0)).unwrap();
        let mut rm = lay.clone();
        rm.map.slots[slot(&lay, &|s| s == HeadSlot::RangeMult)].2 = 0;
        let mut mt = lay.clone();
        mt.map.slots[slot(&lay, &|s| matches!(s, HeadSlot::Mult(_)))].2 = 0;
        assert!(rm.tables().is_err() && mt.tables().is_err(), "the tables refuse a shrunk multiplicity alone");
        let mut ua = lay.clone();
        ua.map.slots[slot(&lay, &|s| s == HeadSlot::RangeMult)].1 += 1;
        let mut big = lay.clone();
        big.map.groups[0].2 = 64;
        assert_eq!(big.map.end(), u64::MAX);
        let mut ov = lay.clone();
        let g = ov.map.groups.len() - 1;
        ov.map.groups[g].1 = 0u64.wrapping_sub(1 << ov.map.groups[g].2);
        let cases = [
            (moved, "not at its map slot"),
            (mask, "outside its slot"),
            (input, "off its shape or inputs"),
            (short, "4 casts and 3 norms owed"),
            (h4w, "H4 reads"),
            (h4g, "H4 reads"),
            (dl, "H2 reads"),
            (dt, "H3 reads"),
            (tg, "H2 reads"),
            (sc, "H2 reads"),
            (ms, "H2 reads"),
            (f21, "HN0 off the F = 21 form"),
            (hn0, "HN0 off the F = 20 form"),
            (rm, "slot RangeMult of 2^0, owed Some(24)"),
            (mt, "of 2^0, owed Some("),
            (ua, "unaligned or past 2^64"),
            (big, "unaligned or past 2^64"),
            (ov, "unaligned or past 2^64"),
        ];
        for (bad, want) in cases {
            let mut ch = chain(&cells);
            let before = ch.digest();
            let err = verify_head_bwd(&mut ch, &bad, &pf).err().unwrap();
            assert!(err.why.starts_with(NAME_HEAD_SHAPE) && err.why.contains(want), "{}", err.why);
            assert_eq!(ch.digest(), before, "{want}: no event before the layout check");
        }
        assert_eq!(lay.col_offset(HeadSlot::Cast(HeadArm::H2, CastCol::Code)), lay.casts[0].col_offset(CastCol::Code));
        assert_eq!(lay.col_offset(HeadSlot::Norm(HeadArm::Hn1, NormCol::Q)), lay.norms[0].col_offset(NormCol::Q));
        assert_eq!(lay.col_offset(HeadSlot::Div(DivCol::DInv)), lay.div.col_offset(DivCol::DInv));
        let refused = |s: HeadShapes, want: &str| assert!(matches!(s.check(), Err(e) if e.contains(want)), "{want}");
        refused(HeadShapes { div: DivShape::LAYER_P_H, ..TOY }, "private-D");
        refused(HeadShapes { head_op_f: 21, ..TOY }, "HN0 off the F = 21 form");
        refused(HeadShapes { head_op_f: 4, ..TOY }, NAME_HEAD_OP_FRAC);
        refused(HeadShapes { casts: [C2L, C3L, C2L, C1L], ..TOY }, "H4 is 1-limb");
        refused(HeadShapes { casts: [C3T, C3L, C1L, C1L], ..TOY }, "H2 and H3 off ce_probs");
        refused(HeadShapes { norms: [N0, N2, N0], ..TOY }, "HN1 and HN2 take a block exponent");
    }

    #[test]
    fn h6_grid_tie_binds_cast_grid_and_refuses_forged_shift() {
        use crate::fasr_next::msc::check_rows;

        let lay = toy_layout();
        let GridSrc::Atom(h6_atom, h6_off) = lay.casts[3].grid else {
            panic!("toy H6 must use committed grid atom");
        };
        let bk = lay.casts[3].shape.bk as usize;
        let kb = lay.casts[3].shape.kb();
        assert_eq!((bk, kb, h6_off), (2, 4, 0));

        // Block-constant gx0.e_blk (4 blocks) expanded across 4 H6 rows (16 tiles).
        let gx0_eblk_vals = [-19i64, -17, -18, -16];
        let mut h6_grid_vals = vec![0i64; 1usize << kb];
        for r in 0..(1usize << lay.casts[3].shape.rbits) {
            for b in 0..(1usize << bk) {
                h6_grid_vals[(r << bk) | b] = gx0_eblk_vals[b];
            }
        }
        let mut t = toy();
        let w6_in: Vec<i128> = t.casts[3].elems.iter().map(|e| e.w).collect();
        t.casts[3] = cast_plan(C1L, &w6_in, &h6_grid_vals).unwrap();
        let w = wit(&lay, &t);
        let m = masks(&lay).unwrap();
        let mut cells = SparseCells::default();
        commit(&lay, &w, &m, &mut cells).unwrap();

        // Commit Layer 0 O1 gx0.e_blk and shared 4-word mask home on oracle 1 & 11.
        const L0_ORACLE: u32 = 1;
        let gx0_atom = AtomSpec { oracle: L0_ORACLE, offset: 4096, log_size: bk as u32 };
        let l0_home_cell = 8192u64;
        let home_words = [B::from(11u64), B::from(29u64), B::from(43u64), B::from(71u64)];
        let gx0_b: Vec<B> = gx0_eblk_vals.iter().map(|&g| embed_i128(i128::from(g))).collect();
        cells.put(gx0_atom.oracle, gx0_atom.offset, &gx0_b);
        cells.put(L0_ORACLE, l0_home_cell, &home_words);
        cells.put(ORACLE_HEAD_BWD, HEAD_H6_GRID_TIE_HOME, &home_words);

        let mut ch_p = chain(&cells);
        let pf = prove(&mut ch_p, &lay, &w, &m).unwrap();
        let mut ch_v = chain(&cells);
        let _out = verify_head_bwd(&mut ch_v, &lay, &pf).unwrap();
        let (r_h6, kappa) = draw_h6_grid_tie_challenges(&mut ch_v, &lay).unwrap();
        assert_eq!(r_h6.len(), kb);
        let h6_b: Vec<B> = h6_grid_vals.iter().map(|&g| embed_i128(i128::from(g))).collect();
        let val = eval_h6_grid_tie_value(&h6_b, &r_h6, kappa, &home_words).unwrap();
        let tie = HeadH6GridTie {
            r_h6: r_h6.clone(),
            kappa,
            value: val,
            head_home_cell: HEAD_H6_GRID_TIE_HOME,
        };
        let tie_claims = verify_h6_grid_tie(&lay, &tie, gx0_atom, L0_ORACLE, l0_home_cell).unwrap();
        assert!(tie_claims.checked > 0);
        assert!(tie_claims.h6_grid_claim.terms.iter().any(|tm| {
            tm.oracle == ORACLE_HEAD_BWD && tm.offset == h6_atom.offset && tm.log_size == h6_atom.log_size
        }));
        assert!(tie_claims.h6_grid_claim.terms.iter().any(|tm| {
            tm.oracle == ORACLE_HEAD_BWD && tm.offset == HEAD_H6_GRID_TIE_HOME && tm.log_size == 2
        }));
        assert!(tie_claims.layer0_gx0_eblk_claim.terms.iter().any(|tm| {
            tm.oracle == L0_ORACLE && tm.offset == gx0_atom.offset && tm.log_size == gx0_atom.log_size
        }));
        assert!(tie_claims.layer0_gx0_eblk_claim.terms.iter().any(|tm| {
            tm.oracle == L0_ORACLE && tm.offset == l0_home_cell && tm.log_size == 2
        }));
        assert!(
            check_rows(&cells, &[tie_claims.h6_grid_claim.clone(), tie_claims.layer0_gx0_eblk_claim.clone()]).is_some(),
            "honest H6 CastGrid tie claims must hold on oracle 11 and Layer 0 O1"
        );

        // Positive refusal: forge 1 per-tile shift on H6 and re-prove H6 cleanly!
        let mut forged_grid = h6_grid_vals.clone();
        forged_grid[9] += 1;
        let mut t_bad = t;
        t_bad.casts[3] = cast_plan(C1L, &w6_in, &forged_grid).unwrap();
        let w_bad = wit(&lay, &t_bad);
        let mut bad_cells = SparseCells::default();
        commit(&lay, &w_bad, &m, &mut bad_cells).unwrap();
        bad_cells.put(gx0_atom.oracle, gx0_atom.offset, &gx0_b);
        bad_cells.put(L0_ORACLE, l0_home_cell, &home_words);
        bad_cells.put(ORACLE_HEAD_BWD, HEAD_H6_GRID_TIE_HOME, &home_words);
        let mut ch_bp = chain(&bad_cells);
        let pf_bad = prove(&mut ch_bp, &lay, &w_bad, &m).unwrap();
        let mut ch_bv = chain(&bad_cells);
        // Without the H6 CastGrid tie, verify_head_bwd alone accepts the forged shift!
        assert!(verify_head_bwd(&mut ch_bv, &lay, &pf_bad).is_ok());
        let (r_bad, k_bad) = draw_h6_grid_tie_challenges(&mut ch_bv, &lay).unwrap();

        // Strategy A: prover reports Layer 0 gx0.e_blk value -> h6_grid_claim refuses!
        let val_l0 = eval_h6_grid_tie_value(&h6_b, &r_bad, k_bad, &home_words).unwrap();
        let tie_a = HeadH6GridTie { r_h6: r_bad.clone(), kappa: k_bad, value: val_l0, head_home_cell: HEAD_H6_GRID_TIE_HOME };
        let ca = verify_h6_grid_tie(&lay, &tie_a, gx0_atom, L0_ORACLE, l0_home_cell).unwrap();
        assert!(
            check_rows(&bad_cells, &[ca.h6_grid_claim.clone(), ca.layer0_gx0_eblk_claim.clone()]).is_none(),
            "forged CastGrid(H6) shift must fail composed H6 grid tie (strategy A)"
        );
        // Paired mutant skipping h6_grid_claim ACCEPTS strategy A!
        let mut_ca = verify_h6_grid_tie_skip_head_claim(&lay, &tie_a, gx0_atom, L0_ORACLE, l0_home_cell).unwrap();
        assert!(
            check_rows(&bad_cells, &mut_ca).is_some(),
            "paired mutant skipping h6_grid_claim must accept forged CastGrid(H6) shift"
        );

        // Strategy B: prover reports forged CastGrid(H6) value -> layer0_gx0_eblk_claim refuses!
        let forged_b: Vec<B> = forged_grid.iter().map(|&g| embed_i128(i128::from(g))).collect();
        let val_h6 = eval_h6_grid_tie_value(&forged_b, &r_bad, k_bad, &home_words).unwrap();
        let tie_b = HeadH6GridTie { r_h6: r_bad, kappa: k_bad, value: val_h6, head_home_cell: HEAD_H6_GRID_TIE_HOME };
        let cb = verify_h6_grid_tie(&lay, &tie_b, gx0_atom, L0_ORACLE, l0_home_cell).unwrap();
        assert!(
            check_rows(&bad_cells, &[cb.h6_grid_claim, cb.layer0_gx0_eblk_claim]).is_none(),
            "forged CastGrid(H6) shift must fail composed H6 grid tie (strategy B)"
        );

        // Structural negative controls refused by NAME_H6_GRID_TIE.
        let mut bad_zero = tie.clone();
        bad_zero.kappa = E::zero();
        assert!(h6_grid_claim(&lay, &bad_zero).unwrap_err().why.contains(NAME_H6_GRID_TIE));
        let mut bad_home = tie.clone();
        bad_home.head_home_cell = HEAD_RS_BASE;
        assert!(h6_grid_claim(&lay, &bad_home).unwrap_err().why.contains(NAME_H6_GRID_TIE));
        let bad_gx0 = AtomSpec { oracle: ORACLE_HEAD_BWD, offset: 4096, log_size: bk as u32 };
        assert!(verify_h6_grid_tie(&lay, &tie, bad_gx0, ORACLE_HEAD_BWD, l0_home_cell).unwrap_err().why.contains(NAME_H6_GRID_TIE));
    }
}
