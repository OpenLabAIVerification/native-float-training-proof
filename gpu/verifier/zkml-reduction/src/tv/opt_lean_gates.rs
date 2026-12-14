//! Stage C.2 gate compiler: the lean packed optimizer record as public gates
//! for `deg5_zc` and the GPU `kc2` prover, and as affine RG lookup leaves.
//! Author: Deepak Buddha.
//!
//! [`build_opt_lean_circuit`] states each gate and leaf of the lean record (the
//! `opt_lean_ref` CPU reference of test-support builds), in its order, as a
//! polynomial in the atoms of 1 chunk: the [`N_CELLS`] record cells, the
//! [`N_BRIDGE`] bridge words (columns on their home oracles) and the
//! [`N_SCALAR`] O_tail scalars `c`, `c_e`, `c_f`, `s_T`. The public AdamW words
//! are coefficients, so each gate has degree <= 2 in the atoms (round degree 5
//! under `MaskPlan::Last`) and each leaf is affine in them. `s_T` is a top
//! slice of [`OptLeanPlacement::st_top_bits`] bits (1 scale per tile of rows;
//! 0 bits is 1 scale per chunk), so per-tile scales add no column and no gate
//! degree.
//!
//! Chunk 16 mixes decayed weights and undecayed norm gains.
//! [`DecayMode::MixedDecay`] splits the 3 W1 gates that read `fac` into a copy
//! under the public row set `dmask` (`fac = wdfac`) and a copy under its
//! complement (`fac = 1`); the 1 W1 leaf that reads `fac` takes a `dmask` row
//! term. A [`RowSet`] interval states as an `O(k)` interval selector, so the
//! chunk-16 statement stays small. [`build_gain_dyadic_spec`] ties MR14 on
//! the gain rows to the FP32 dyadic value of the input `w`, and
//! [`OtailChecks::for_placement`] bounds the O_tail scalars at their record
//! homes. Outside its tests this module reads no reference code.
//!
//! The B.3 forms ([`OptForm`]) read `g` as an exact integer `|N| < 2^62` on
//! `2^e_G`: CastIn replaces UnpG ([`build_opt_b3_dense_circuit`]); on the
//! tied embedding a second CastIn reads the scatter leg [`BR_G_SCAT`] and a
//! signed add joins the 2 legs ([`build_opt_b3_embed_circuit`]). Each B.3
//! record also holds 1 node of the A10 square-sum heap. The heap tie between
//! rows, the tie of the `e_G` cell to the backward's exponent column and the
//! gain tie of B.3 chunks are not stated here.

use super::deg5_zc::{AtomSpec, Gate, MaskPlan, Mono, Selector, ZcStatement, ZC_MAX_VARS};
use super::recast_a11_ref::{A11_MAX_SCALE, A11_MIN_SCALE_SAFE};
use crate::fasr_next::field::{canon, ChallengeField, B};
use crate::goldilocks::{lift, Ext as E};
use ark_ff::{Field, One, Zero};
use std::collections::BTreeMap;
use std::ops::{Add, Mul, Sub};

/// Committed cells of 1 record (`opt_lean_ref::CELLS_PER_PARAM`).
pub const N_CELLS: usize = 402;
/// RG lookup leaves of 1 record (`opt_lean_ref::LOOKUPS_PER_PARAM`).
pub const N_LOOKUPS: usize = 194;
/// Gates of 1 record in the reference order.
pub const N_GATES: usize = 391;
/// Bridge words: `w m v g` in, `w2 m1 v1` out, `g_sq`, the A11 code and value.
pub const N_BRIDGE: usize = 10;
/// O_tail scalars read on every row: `c`, `c_e`, `c_f`, `s_T`.
pub const N_SCALAR: usize = 4;
pub const N_ATOMS: usize = N_CELLS + N_BRIDGE + N_SCALAR;
/// W1 gates and leaves that read `fac` (the ones `MixedDecay` splits).
pub const N_FAC_GATES: usize = 3;
pub const N_FAC_LOOKUPS: usize = 1;
/// Gadgets of 1 record.
pub const N_OPS: usize = 21;
/// The B.3 dense record (`opt_lean_ref::B3_DENSE_*`): CastIn for UnpG, then
/// 1 A10 heap node after Sq.
pub const N_CELLS_B3_DENSE: usize = 461;
pub const N_LOOKUPS_B3_DENSE: usize = 220;
pub const N_GATES_B3_DENSE: usize = 437;
pub const N_OPS_B3_DENSE: usize = 22;
/// The B.3 tied-embedding record: CastIn of each leg and their signed add.
pub const N_CELLS_B3_EMBED: usize = 529;
pub const N_LOOKUPS_B3_EMBED: usize = 251;
pub const N_GATES_B3_EMBED: usize = 497;
pub const N_OPS_B3_EMBED: usize = 24;
/// `(cells, gates, leaves)` of the cast-in gadget and of the heap node.
pub const CI_SHAPE: (usize, usize, usize) = (30, 26, 16);
pub const TREE_SHAPE: (usize, usize, usize) = (33, 24, 13);
/// The cast-in exponent `eraw = e_G + 150 + CI_ZOFF zN`.
pub const CI_ZOFF: i64 = 320;
const _: () = assert!(
    N_CELLS_B3_DENSE == N_CELLS - 4 + CI_SHAPE.0 + TREE_SHAPE.0
        && N_GATES_B3_DENSE == N_GATES - 4 + CI_SHAPE.1 + TREE_SHAPE.1
        && N_LOOKUPS_B3_DENSE == N_LOOKUPS - 3 + CI_SHAPE.2 + TREE_SHAPE.2
        && N_CELLS_B3_DENSE <= 510
        && N_LOOKUPS_B3_DENSE <= 222
        && N_CELLS_B3_EMBED <= 1020
);

pub const BR_W: usize = 0;
pub const BR_M: usize = 1;
pub const BR_V: usize = 2;
pub const BR_G: usize = 3;
pub const BR_W_NEXT: usize = 4;
pub const BR_M_NEXT: usize = 5;
pub const BR_V_NEXT: usize = 6;
pub const BR_G_SQ: usize = 7;
pub const BR_W8_CODE: usize = 8;
pub const BR_W8_FIELD: usize = 9;
/// The scatter-leg integer of the tied embedding (the B.3 embed form only).
pub const BR_G_SCAT: usize = 10;

pub const SC_C: usize = 0;
pub const SC_CE: usize = 1;
pub const SC_CF: usize = 2;
pub const SC_ST: usize = 3;

/// Atom index of bridge word `b`.
pub const fn bridge_atom(b: usize) -> usize {
    N_CELLS + b
}

/// Atom index of O_tail scalar `s`.
pub const fn scalar_atom(s: usize) -> usize {
    N_CELLS + N_BRIDGE + s
}

/// The record form: T7 reads the FP32 word of `g`; B.3 dense casts in an
/// exact integer `g`; B.3 embed casts in 2 integer legs and adds them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OptForm {
    T7,
    B3Dense,
    B3Embed,
}

impl OptForm {
    pub const fn n_cells(self) -> usize {
        match self {
            OptForm::T7 => N_CELLS,
            OptForm::B3Dense => N_CELLS_B3_DENSE,
            OptForm::B3Embed => N_CELLS_B3_EMBED,
        }
    }

    pub const fn n_gates(self) -> usize {
        match self {
            OptForm::T7 => N_GATES,
            OptForm::B3Dense => N_GATES_B3_DENSE,
            OptForm::B3Embed => N_GATES_B3_EMBED,
        }
    }

    pub const fn n_lookups(self) -> usize {
        match self {
            OptForm::T7 => N_LOOKUPS,
            OptForm::B3Dense => N_LOOKUPS_B3_DENSE,
            OptForm::B3Embed => N_LOOKUPS_B3_EMBED,
        }
    }

    pub const fn n_ops(self) -> usize {
        match self {
            OptForm::T7 => N_OPS,
            OptForm::B3Dense => N_OPS_B3_DENSE,
            OptForm::B3Embed => N_OPS_B3_EMBED,
        }
    }

    /// The bridge words: [`BR_G_SCAT`] after the 10 of T7 on the embedding.
    pub const fn n_bridge(self) -> usize {
        if matches!(self, OptForm::B3Embed) { N_BRIDGE + 1 } else { N_BRIDGE }
    }

    pub const fn n_atoms(self) -> usize {
        self.n_cells() + self.n_bridge() + N_SCALAR
    }

    /// Atom index of bridge word `b` in this form.
    pub const fn bridge_atom(self, b: usize) -> usize {
        self.n_cells() + b
    }

    /// Atom index of O_tail scalar `s` in this form.
    pub const fn scalar_atom(self, s: usize) -> usize {
        self.n_cells() + self.n_bridge() + s
    }
}

const _: () = assert!(OptForm::B3Embed.n_atoms() <= KC2_NF_MAX && N_GATES_B3_EMBED <= KC2_G_MAX);

/// UnpW is the first gadget: cells `s e f h` of the input `w`.
pub const UNPW_S: usize = 0;
pub const UNPW_E: usize = 1;
pub const UNPW_F: usize = 2;
pub const UNPW_H: usize = 3;

/// The gain cells `gsm = (1 - 2 s) M` and `gpe = 2^(E - 150)`, after the atoms.
pub const GAIN_SM_ATOM: usize = N_ATOMS;
pub const GAIN_PE_ATOM: usize = N_ATOMS + 1;
pub const N_GAIN_CELLS: usize = 2;

/// O_tail check atoms: `c_e c_f s_T` and the helpers `top = [c_e = 127]`, `inv`.
pub const OT_CE: usize = 0;
pub const OT_CF: usize = 1;
pub const OT_ST: usize = 2;
pub const OT_TOP: usize = 3;
pub const OT_INV: usize = 4;
pub const N_OTAIL_ATOMS: usize = 5;

/// `gate_sel` of a gate with no selector.
pub const KC2_NONE: u32 = u32::MAX;
/// The statement limits of the `kc2` prover in `cuda/tv/deg5_zc.cu`.
pub const KC2_NF_MAX: usize = 1000;
pub const KC2_G_MAX: usize = 1024;
pub const KC2_M_MAX: usize = 8192;
pub const KC2_F_MAX: usize = 32768;
pub const KC2_S_MAX: usize = 64;
pub const KC2_FAC_PER_MONO: usize = 4;

/// The A11 scale range `s_T in [-9, 126]`.
pub const ST_MIN: i64 = A11_MIN_SCALE_SAFE as i64;
pub const ST_MAX: i64 = A11_MAX_SCALE as i64;
/// `kappa = e8 + 1 - h - 10 - s_T` spans `[-9 - ST_MAX, 5 - ST_MIN]`.
pub const DEC8_LO: i64 = -9 - ST_MAX;
pub const DEC8_HI: i64 = 5 - ST_MIN;
const _: () = assert!(DEC8_LO == -135 && DEC8_HI == 14 && ST_MAX - ST_MIN < 256);

/// Top bits of the per-tile `s_T` slice at `k = 19`: 32 tiles in chunks 0
/// to 15; 64 in chunk 16 (32 K/V tiles, then 32 dummy tiles that hold 0).
pub const ST_TOP_BITS: u32 = 5;
pub const ST_TOP_BITS_C16: u32 = 6;
/// Chunk 16 of Llama Nano 8M: 16 K/V matrices of `2^14` rows on `[0, 2^18)`,
/// then 17 norm gains of `2^8` rows; the rest is padding.
pub const C16_KV_ROWS: u64 = 1 << 18;
pub const C16_GAIN_ROWS: u64 = 17 << 8;
/// The B.3 dense `GainFrozen` gates (gain rows) and padding gates.
pub const N_GAIN_FROZEN_GATES: usize = 7;
pub const N_PAD_GATES: usize = 4;
const _: () = assert!(N_GATES_B3_DENSE + N_FAC_GATES + N_GAIN_FROZEN_GATES + N_PAD_GATES <= KC2_G_MAX);

pub const NAME_OL_PUBS: &str = "opt lean gates: public word outside the lean domain";
pub const NAME_OL_MODE: &str = "opt lean gates: decay or gain table off its form";
pub const NAME_OL_BUILD: &str = "opt lean gates: compiled form off the reference shape";
pub const NAME_OL_OTAIL: &str = "opt lean gates: O_tail atom outside its domain";
pub const NAME_OL_TIE: &str = "opt lean gates: O_tail atom off its record home";

const GL_P: u64 = 0xFFFF_FFFF_0000_0001;
const INV2: u64 = 0x7FFF_FFFF_8000_0001;
const ONE_WORD: u32 = 0x3F80_0000;
/// A `fac` word whose `M` and `E` both differ from those of `ONE_WORD`.
const PROBE_FAC: u32 = 0x3F00_0001;

fn fi(v: i64) -> B {
    if v >= 0 { B::from(v as u64) } else { -B::from(v.unsigned_abs()) }
}

/// `2^k mod p` for any `k`.
fn p2(k: i32) -> B {
    let two = if k >= 0 { B::from(2u64) } else { B::from(INV2) };
    two.pow([u64::from(k.unsigned_abs())])
}

/// The centered value in `[-(p-1)/2, (p-1)/2]`.
fn centered(b: B) -> i64 {
    let a = canon(b);
    if a <= (GL_P - 1) / 2 { a as i64 } else { -((GL_P - a) as i64) }
}

// ---- Gadgets, families and leaf kinds (the reference names, in its order)

/// The T7 gadgets in column order, the gain and O_tail checks, then the B.3
/// gadgets (numbers equal to those of `opt_lean_ref::OpId`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LeanOp {
    UnpW,
    UnpM,
    UnpV,
    UnpG,
    Sq,
    G1,
    W1,
    T1,
    T2,
    M1,
    Gg,
    T3,
    T4,
    V1,
    Sv,
    Dd,
    Den,
    U,
    T5,
    W2,
    A11,
    Gain,
    OTail,
    /// The cast-in of `g` (of the `dU` leg on the tied embedding).
    CastIn,
    /// The cast-in of the scatter leg of the tied embedding.
    CastInS,
    /// The signed add of the 2 legs of the tied embedding.
    GAdd,
    /// The A10 heap node of the row.
    Tree,
}

/// A gate family; `Domain` marks the O_tail gates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum GateFam {
    Unpack,
    Link,
    Front,
    Sign,
    Split,
    Norm,
    Bool,
    Sticky,
    Round,
    Carry,
    Exp,
    Sat,
    Decode,
    Domain,
}

/// The power-of-2 tuple blocks of region 1 of the RG table; `Pow2E` is the
/// 254-entry gain block `E -> 2^(E - 150) mod p`, `E` in `1..=254`; `D63` is
/// the block of the cast-in core, in the B.3 tables only.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RgTag {
    D49,
    D28,
    D27,
    D25,
    Lsh,
    Dc,
    SqK,
    DivD,
    Dec8,
    Pow2E,
    D63,
}

impl RgTag {
    pub const ALL: [RgTag; 10] =
        [RgTag::D49, RgTag::D28, RgTag::D27, RgTag::D25, RgTag::Lsh, RgTag::Dc, RgTag::SqK, RgTag::DivD, RgTag::Dec8, RgTag::Pow2E];
    /// [`Self::ALL`], then the D63 block of the B.3 records.
    pub const ALL_B3: [RgTag; 11] = [
        RgTag::D49,
        RgTag::D28,
        RgTag::D27,
        RgTag::D25,
        RgTag::Lsh,
        RgTag::Dc,
        RgTag::SqK,
        RgTag::DivD,
        RgTag::Dec8,
        RgTag::Pow2E,
        RgTag::D63,
    ];

    /// The key range of the block.
    pub fn keys(self) -> std::ops::RangeInclusive<i64> {
        match self {
            RgTag::D49 => 0..=49,
            RgTag::D28 => 0..=28,
            RgTag::D27 => 0..=27,
            RgTag::D25 => 0..=25,
            RgTag::Lsh => 0..=24,
            RgTag::Dc => 0..=27,
            RgTag::SqK => 0..=52,
            RgTag::DivD => 2..=49,
            RgTag::Dec8 => DEC8_LO..=DEC8_HI,
            RgTag::Pow2E => 1..=254,
            RgTag::D63 => 0..=63,
        }
    }

    /// Key offset of the reported value (the leaf index in the block).
    pub fn key_offset(self) -> i64 {
        if self == RgTag::Dec8 { -DEC8_LO } else { 0 }
    }
}

/// Where a lookup leaf goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RgKind {
    /// The key is in `[0, 2^b)`.
    Range(u8),
    /// The wrap guard `Qcap - 1 - q` in `[0, 2^24)`.
    QBound,
    /// The key and the value columns are an entry of the block.
    Tuple(RgTag),
}

impl RgKind {
    /// The table tag of the folded leaf: the width of a range block (24 for
    /// `QBound`), 25 and up for the tuple blocks in [`RgTag::ALL_B3`] order.
    pub fn table_tag(self) -> u64 {
        match self {
            RgKind::Range(b) => u64::from(b),
            RgKind::QBound => 24,
            RgKind::Tuple(t) => 25 + t as u64,
        }
    }
}

/// The value columns of a tuple block entry, `None` off the block.
pub fn rg_tuple_entry(tag: RgTag, key: i64) -> Option<[u64; 3]> {
    if !tag.keys().contains(&key) {
        return None;
    }
    let pow = |k: i64| canon(p2(k as i32));
    let dtab = |qc: bool| {
        let hfm1 = if key == 0 { 0 } else { (1u64 << (key - 1)) - 1 };
        let qcap = if qc { 1u64 << (62 - key).clamp(0, 24) } else { 0 };
        [hfm1, (key != 0) as u64, qcap]
    };
    Some(match tag {
        RgTag::D49 | RgTag::D63 => dtab(true),
        RgTag::D28 | RgTag::D27 | RgTag::D25 => dtab(false),
        RgTag::Lsh | RgTag::Dc | RgTag::Dec8 => [pow(key), 0, 0],
        RgTag::SqK => [pow(key), 1u64 << (53 - key).min(24), 0],
        RgTag::DivD => [pow(key), 1u64 << (51 - key).min(24), 0],
        RgTag::Pow2E => [pow(key - 150), 0, 0],
    })
}

/// `(member, reported value)` of 1 leaf: the key of a range leaf, the key
/// plus [`RgTag::key_offset`] of a tuple leaf, the key on a refusal.
pub fn rg_check(kind: RgKind, key: B, vals: [B; 3]) -> (bool, u64) {
    let k = canon(key);
    match kind {
        RgKind::Range(b) => (b < 64 && k < 1u64 << b, k),
        RgKind::QBound => (k < 1u64 << 24, k),
        RgKind::Tuple(tag) => {
            let s = centered(key);
            match rg_tuple_entry(tag, s) {
                Some(e) if e == [canon(vals[0]), canon(vals[1]), canon(vals[2])] => {
                    (true, (s + tag.key_offset()) as u64)
                }
                _ => (false, k),
            }
        }
    }
}

/// The range widths of the shared RG table: 24 is region 0 (`QBound` folds
/// there too), the rest are the aligned range blocks of region 1.
pub const RG_RANGE_WIDTHS: &[u8] = &[24, 23, 22, 14, 13, 10, 8, 7, 4, 3, 2];
/// Entries of the 1 tuple block of region 1.
pub const RG_TUPLE_BLOCK: u64 = 1 << 10;

const fn rg_region1() -> u64 {
    let (mut i, mut s) = (1, RG_TUPLE_BLOCK);
    while i < RG_RANGE_WIDTHS.len() {
        s += 1u64 << RG_RANGE_WIDTHS[i];
        i += 1;
    }
    s
}

/// Region 1 of the shared table: the range blocks and the tuple block.
pub const RG_REGION1_ENTRIES: u64 = rg_region1();
const _: () = assert!(RG_RANGE_WIDTHS[0] == 24 && RG_REGION1_ENTRIES == 12_609_948 && RG_REGION1_ENTRIES <= 1 << 24);

/// 1 entry of a tuple block: `cols = [v0, v1, v2, v3]` canonical, `v0` the
/// leaf key as a field element (`fi(key)`), not the reported value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RgTupleEntry {
    pub tag: RgTag,
    pub key: i64,
    pub table_tag: u64,
    pub cols: [u64; 4],
}

/// Every tuple entry of the shared table in [`RgTag::ALL`] then key order
/// (691 entries). Dec8 `kappa = -135` has `v0 = p - 135`.
pub fn rg_tuple_table_entries() -> Vec<RgTupleEntry> {
    tuple_entries_of(&RgTag::ALL)
}

/// The tuple block of the B.3 tables: [`rg_tuple_table_entries`], then the 64
/// D63 entries (755 entries).
pub fn rg_tuple_table_entries_b3() -> Vec<RgTupleEntry> {
    tuple_entries_of(&RgTag::ALL_B3)
}

fn tuple_entries_of(tags: &[RgTag]) -> Vec<RgTupleEntry> {
    tags.iter()
        .flat_map(|&tag| {
            tag.keys().filter_map(move |key| {
                let [v1, v2, v3] = rg_tuple_entry(tag, key)?;
                Some(RgTupleEntry { tag, key, table_tag: RgKind::Tuple(tag).table_tag(), cols: [canon(fi(key)), v1, v2, v3] })
            })
        })
        .collect()
}

/// The folded value `v0 + beta_1 v1 + beta_2 v2 + beta_3 v3 + mu tag`.
pub fn rg_fold(table_tag: u64, cols: [B; 4], beta: [E; 3], mu: E) -> E {
    let v = |i: usize| lift(cols[i]);
    v(0) + beta[0] * v(1) + beta[1] * v(2) + beta[2] * v(3) + mu * lift(B::from(table_tag))
}

// ---- Symbolic polynomials of degree <= 2

/// A monomial of degree <= 2: 1, `a`, or `a b` (`a <= b`; `a a` is `a^2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MonoKey {
    One,
    Lin(u16),
    Quad(u16, u16),
}

impl MonoKey {
    pub fn degree(self) -> u32 {
        match self {
            MonoKey::One => 0,
            MonoKey::Lin(_) => 1,
            MonoKey::Quad(..) => 2,
        }
    }

    /// `(atom, exponent)` factors, atoms ascending and distinct.
    pub fn factors(self) -> Vec<(usize, u32)> {
        match self {
            MonoKey::One => Vec::new(),
            MonoKey::Lin(a) => vec![(a as usize, 1)],
            MonoKey::Quad(a, b) if a == b => vec![(a as usize, 2)],
            MonoKey::Quad(a, b) => vec![(a as usize, 1), (b as usize, 1)],
        }
    }

    fn times(self, o: MonoKey) -> Option<MonoKey> {
        match (self, o) {
            (MonoKey::One, x) | (x, MonoKey::One) => Some(x),
            (MonoKey::Lin(a), MonoKey::Lin(b)) => Some(MonoKey::Quad(a.min(b), a.max(b))),
            _ => None,
        }
    }

    fn eval(self, atom: &dyn Fn(usize) -> B) -> B {
        match self {
            MonoKey::One => B::one(),
            MonoKey::Lin(a) => atom(a as usize),
            MonoKey::Quad(a, b) => atom(a as usize) * atom(b as usize),
        }
    }
}

/// A polynomial of degree <= 2 in the atoms: monomials ascending, no zero
/// coefficient.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct QuadPoly {
    pub terms: Vec<(MonoKey, B)>,
}

impl QuadPoly {
    pub fn degree(&self) -> u32 {
        self.terms.iter().map(|t| t.0.degree()).max().unwrap_or(0)
    }

    pub fn reads(&self, a: usize) -> bool {
        self.terms.iter().any(|t| t.0.factors().iter().any(|f| f.0 == a))
    }

    pub fn eval(&self, atom: &dyn Fn(usize) -> B) -> B {
        self.terms.iter().fold(B::zero(), |s, &(k, c)| s + c * k.eval(atom))
    }

    pub fn eval_ext(&self, atom: &dyn Fn(usize) -> E) -> E {
        self.terms.iter().fold(E::zero(), |s, &(k, c)| {
            s + k.factors().iter().fold(lift(c), |acc, &(a, e)| acc * atom(a).pow([u64::from(e)]))
        })
    }

    pub fn monos(&self) -> Vec<Mono> {
        self.terms.iter().map(|&(k, c)| Mono { coef: lift(c), pows: k.factors() }).collect()
    }
}

/// An affine leaf column `sum c_a atom_a + const_offset + dmask_coef dmask(x)`;
/// `dmask_coef` is 0 except on the W1 leaf of a `MixedDecay` chunk.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct AffineForm {
    pub terms: Vec<(u16, B)>,
    pub const_offset: B,
    pub dmask_coef: B,
}

impl AffineForm {
    pub fn eval(&self, atom: &dyn Fn(usize) -> B, dmask: bool) -> B {
        let c = if dmask { self.const_offset + self.dmask_coef } else { self.const_offset };
        self.terms.iter().fold(c, |s, &(a, k)| s + k * atom(a as usize))
    }
}

/// The working form of a polynomial; `over` marks a product past degree 2.
#[derive(Clone, Debug, Default)]
struct Px {
    m: BTreeMap<MonoKey, B>,
    over: bool,
}

impl Px {
    fn zero() -> Px {
        Px::default()
    }

    fn c(v: B) -> Px {
        let mut p = Px::zero();
        p.put(MonoKey::One, v);
        p
    }

    fn atom(a: usize) -> Px {
        let mut p = Px::zero();
        p.over = a >= usize::from(u16::MAX);
        p.put(MonoKey::Lin(a as u16), B::one());
        p
    }

    fn put(&mut self, k: MonoKey, v: B) {
        let s = self.m.get(&k).copied().unwrap_or_else(B::zero) + v;
        if s.is_zero() {
            self.m.remove(&k);
        } else {
            self.m.insert(k, s);
        }
    }

    fn poly(self) -> Option<QuadPoly> {
        (!self.over).then(|| QuadPoly { terms: self.m.into_iter().collect() })
    }

    fn affine(self) -> Option<AffineForm> {
        if self.over {
            return None;
        }
        let mut f = AffineForm::default();
        for (k, c) in self.m {
            match k {
                MonoKey::One => f.const_offset = c,
                MonoKey::Lin(a) => f.terms.push((a, c)),
                MonoKey::Quad(..) => return None,
            }
        }
        Some(f)
    }
}

fn px_add(a: &Px, b: &Px) -> Px {
    let mut r = a.clone();
    r.over |= b.over;
    for (&k, &v) in &b.m {
        r.put(k, v);
    }
    r
}

fn px_sub(a: &Px, b: &Px) -> Px {
    let mut r = a.clone();
    r.over |= b.over;
    for (&k, &v) in &b.m {
        r.put(k, -v);
    }
    r
}

fn px_mul(a: &Px, b: &Px) -> Px {
    let mut r = Px { m: BTreeMap::new(), over: a.over || b.over };
    for (&ka, &ca) in &a.m {
        for (&kb, &cb) in &b.m {
            match ka.times(kb) {
                Some(k) => r.put(k, ca * cb),
                None => r.over = true,
            }
        }
    }
    r
}

macro_rules! px_op {
    ($tr:ident, $m:ident, $f:ident) => {
        impl $tr<Px> for Px {
            type Output = Px;
            fn $m(self, o: Px) -> Px {
                $f(&self, &o)
            }
        }
        impl<'a> $tr<&'a Px> for Px {
            type Output = Px;
            fn $m(self, o: &'a Px) -> Px {
                $f(&self, o)
            }
        }
        impl<'a> $tr<Px> for &'a Px {
            type Output = Px;
            fn $m(self, o: Px) -> Px {
                $f(self, &o)
            }
        }
        impl<'a, 'b> $tr<&'b Px> for &'a Px {
            type Output = Px;
            fn $m(self, o: &'b Px) -> Px {
                $f(self, o)
            }
        }
    };
}

px_op!(Add, add, px_add);
px_op!(Sub, sub, px_sub);
px_op!(Mul, mul, px_mul);

fn kk(v: i64) -> Px {
    Px::c(fi(v))
}

fn pw(k: i32) -> Px {
    Px::c(p2(k))
}

fn one() -> Px {
    kk(1)
}

fn z3() -> [Px; 3] {
    [Px::zero(), Px::zero(), Px::zero()]
}

fn xor(a: &Px, b: &Px) -> Px {
    a + b - kk(2) * a * b
}

// ---- Gates, leaves and the check order

/// Which rows a gate binds: every row, or a public table selector.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum GateSel {
    All,
    Dmask,
    NotDmask,
    Gain,
    NotGain,
    Pad,
}

/// 1 gate: its gadget, family, index in the reference gate order (in its own
/// spec for the gain and O_tail gates), selector and polynomial.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GateSpec {
    pub op: LeanOp,
    pub fam: GateFam,
    pub ref_index: u16,
    pub sel: GateSel,
    pub poly: QuadPoly,
}

/// 1 RG leaf: its gadget, index in the reference leaf order, kind, key and
/// the 3 value columns (0 off a tuple block).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RgLookupSpec {
    pub op: LeanOp,
    pub ref_index: u16,
    pub kind: RgKind,
    pub key: AffineForm,
    pub vals: [AffineForm; 3],
}

impl RgLookupSpec {
    pub fn eval(&self, atom: &dyn Fn(usize) -> B, dmask: bool) -> (B, [B; 3]) {
        let v = |i: usize| self.vals[i].eval(atom, dmask);
        (self.key.eval(atom, dmask), [v(0), v(1), v(2)])
    }

    pub fn check(&self, atom: &dyn Fn(usize) -> B, dmask: bool) -> (bool, u64) {
        let (k, v) = self.eval(atom, dmask);
        rg_check(self.kind, k, v)
    }

    /// The folded leaf `key + beta_1 v1 + beta_2 v2 + beta_3 v3 + mu tag`.
    pub fn fold(&self, atom: &dyn Fn(usize) -> B, dmask: bool, beta: [E; 3], mu: E) -> E {
        let (k, v) = self.eval(atom, dmask);
        rg_fold(self.kind.table_tag(), [k, v[0], v[1], v[2]], beta, mu)
    }
}

/// 1 item of the check order: a gate or a leaf (positions in their lists).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CheckItem {
    Gate(usize),
    Lookup(usize),
}

/// Where a row check refused (the reference site names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowSite {
    Gate(GateFam),
    Range(u8),
    QBound,
    Tuple(RgTag),
}

/// The first refusal on 1 row: gadget, site, reference index, value (the
/// gate value, or the leaf key).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowRefusal {
    pub op: LeanOp,
    pub site: RowSite,
    pub ref_index: u16,
    pub value: u64,
}

fn run_checks(
    gates: &[GateSpec],
    lookups: &[RgLookupSpec],
    order: &[CheckItem],
    on: &dyn Fn(GateSel) -> bool,
    dmask: bool,
    atom: &dyn Fn(usize) -> B,
) -> Result<usize, RowRefusal> {
    for item in order {
        match *item {
            CheckItem::Gate(i) => {
                let g = &gates[i];
                if !on(g.sel) {
                    continue;
                }
                let v = g.poly.eval(atom);
                if !v.is_zero() {
                    return Err(RowRefusal { op: g.op, site: RowSite::Gate(g.fam), ref_index: g.ref_index, value: canon(v) });
                }
            }
            CheckItem::Lookup(j) => {
                let l = &lookups[j];
                let (ok, _) = l.check(atom, dmask);
                if !ok {
                    let site = match l.kind {
                        RgKind::Range(b) => RowSite::Range(b),
                        RgKind::QBound => RowSite::QBound,
                        RgKind::Tuple(t) => RowSite::Tuple(t),
                    };
                    let value = canon(l.key.eval(atom, dmask));
                    return Err(RowRefusal { op: l.op, site, ref_index: l.ref_index, value });
                }
            }
        }
    }
    Ok(order.len())
}

// ---- The symbolic record

#[derive(Clone, Copy)]
struct CoreCfg {
    tag: RgTag,
    mw: u32,
    dmax: u32,
    cl: bool,
    qc: bool,
    ls: bool,
    /// `N_lo` is a front cell (its range leaf there), not a core cell.
    nlo_ext: bool,
    ex: bool,
    eu: bool,
    zesc: bool,
    elook: bool,
    rbits: u32,
}

const CM: CoreCfg = CoreCfg {
    tag: RgTag::D49,
    mw: 24,
    dmax: 49,
    cl: true,
    qc: true,
    ls: false,
    nlo_ext: false,
    ex: false,
    eu: false,
    zesc: false,
    elook: true,
    rbits: 48,
};
const CA: CoreCfg = CoreCfg {
    tag: RgTag::D28,
    mw: 24,
    dmax: 28,
    cl: false,
    qc: false,
    ls: true,
    nlo_ext: false,
    ex: false,
    eu: false,
    zesc: true,
    elook: true,
    rbits: 27,
};
const CN: CoreCfg = CoreCfg { ls: false, zesc: false, ..CA };
const CD: CoreCfg = CoreCfg {
    tag: RgTag::D27,
    mw: 24,
    dmax: 27,
    cl: true,
    qc: false,
    ls: false,
    nlo_ext: false,
    ex: true,
    eu: true,
    zesc: false,
    elook: true,
    rbits: 26,
};
const C8: CoreCfg = CoreCfg {
    tag: RgTag::D25,
    mw: 4,
    dmax: 25,
    cl: true,
    qc: false,
    ls: false,
    nlo_ext: false,
    ex: false,
    eu: false,
    zesc: false,
    elook: false,
    rbits: 24,
};
/// The cast-in core: `|N| < 2^62`, `D <= 63` with the D63 Qcap column.
const CC: CoreCfg = CoreCfg {
    tag: RgTag::D63,
    mw: 24,
    dmax: 63,
    cl: true,
    qc: true,
    ls: true,
    nlo_ext: true,
    ex: false,
    eu: false,
    zesc: true,
    elook: true,
    rbits: 62,
};

struct CoreIn {
    n: Px,
    eraw: Px,
    ex: Px,
    zesc: Px,
    zx: Px,
    nlo: Px,
}

impl CoreIn {
    fn of(n: Px, eraw: Px) -> CoreIn {
        CoreIn { n, eraw, ex: Px::zero(), zesc: Px::zero(), zx: Px::zero(), nlo: Px::zero() }
    }
}

struct CoreOut {
    e: Px,
    f: Px,
    h: Px,
    dpos: Px,
    q: Px,
}

/// An FP32 value as cells: `M = f + 2^23 h`, `E = e + 1 - h`.
#[derive(Clone)]
struct Fv {
    s: Px,
    e: Px,
    f: Px,
    h: Px,
}

impl Fv {
    fn public(w: u32) -> Fv {
        let e = (w >> 23) & 0xFF;
        Fv { s: kk(i64::from(w >> 31)), e: kk(i64::from(e)), f: kk(i64::from(w & 0x7F_FFFF)), h: kk((e != 0) as i64) }
    }
    fn m(&self) -> Px {
        &self.f + &self.h * pw(23)
    }
    fn ee(&self) -> Px {
        &self.e + one() - &self.h
    }
    fn key(&self) -> Px {
        &self.e * pw(23) + &self.f
    }
    fn word(&self) -> Px {
        &self.s * pw(31) + self.key()
    }
}

/// The fixed-shift core `D = 2`: `lsb q1 G rb S t_sl carry e f`.
struct C2 {
    lsb: Px,
    q1: Px,
    g: Px,
    rb: Px,
    s: Px,
    tsl: Px,
    carry: Px,
    e: Px,
    f: Px,
}

impl C2 {
    fn q(&self, zx: &Px) -> Px {
        &self.lsb + &self.q1 + &self.q1 + pw(23) * (one() - zx)
    }
    fn qop(&self, zx: &Px) -> Px {
        kk(4) * self.q(zx) + &self.g + &self.g + &self.rb
    }
}

#[derive(Default)]
struct Build {
    cur: usize,
    gates: Vec<GateSpec>,
    looks: Vec<RgLookupSpec>,
    order: Vec<CheckItem>,
    marks: Vec<(LeanOp, usize)>,
    err: Option<String>,
}

impl Build {
    fn cell(&mut self) -> Px {
        let a = self.cur;
        self.cur += 1;
        Px::atom(a)
    }

    fn mark(&mut self, op: LeanOp) {
        self.marks.push((op, self.cur));
    }

    fn fail(&mut self, why: String) {
        if self.err.is_none() {
            self.err = Some(why);
        }
    }

    fn gate(&mut self, op: LeanOp, fam: GateFam, v: Px) {
        let i = self.gates.len();
        match v.poly() {
            Some(poly) if !poly.terms.is_empty() => {
                self.order.push(CheckItem::Gate(i));
                self.gates.push(GateSpec { op, fam, ref_index: i as u16, sel: GateSel::All, poly });
            }
            _ => self.fail(format!("{NAME_OL_BUILD}: gate {i} of {op:?} is 0 or of degree above 2")),
        }
    }

    fn look(&mut self, op: LeanOp, kind: RgKind, key: Px, vals: [Px; 3]) {
        let j = self.looks.len();
        let [v0, v1, v2] = vals;
        match (key.affine(), v0.affine(), v1.affine(), v2.affine()) {
            (Some(key), Some(a), Some(b), Some(c)) => {
                self.order.push(CheckItem::Lookup(j));
                self.looks.push(RgLookupSpec { op, ref_index: j as u16, kind, key, vals: [a, b, c] });
            }
            _ => self.fail(format!("{NAME_OL_BUILD}: leaf {j} of {op:?} is not affine")),
        }
    }

    /// The lean core. Cells: `Dpos HfM1 nz [Qcap] [Lsh P_L [N_lo]] [E_u] lsb q1
    /// hq G r0 [r1 [r2] s0 [s1]] Sr invr [S] t_sl [cl] carry e f h`.
    fn core(&mut self, cfg: CoreCfg, op: LeanOp, inp: CoreIn) -> CoreOut {
        use GateFam::*;
        let o = one();
        let dpos = self.cell();
        let hfm1 = self.cell();
        let nz = self.cell();
        let qcap = if cfg.qc { self.cell() } else { Px::zero() };
        let (mut lsh, mut pl, mut nlo) = (Px::zero(), one(), Px::zero());
        if cfg.ls {
            lsh = self.cell();
            pl = self.cell();
            nlo = if cfg.nlo_ext { inp.nlo.clone() } else { self.cell() };
        }
        let er = if cfg.eu { self.cell() } else { inp.eraw.clone() };
        let lsb = self.cell();
        let q1 = self.cell();
        let hq = self.cell();
        let gb = self.cell();
        let r0 = self.cell();
        let (mut r1, mut r2, mut s0, mut s1) = (Px::zero(), Px::zero(), Px::zero(), Px::zero());
        if cfg.rbits > 24 {
            r1 = self.cell();
            if cfg.rbits > 48 {
                r2 = self.cell();
            }
            s0 = self.cell();
            if cfg.rbits > 48 {
                s1 = self.cell();
            }
        }
        let sr = self.cell();
        let invr = self.cell();
        let s = if cfg.ex { self.cell() } else { sr.clone() };
        let tsl = self.cell();
        let cl = if cfg.cl { self.cell() } else { Px::zero() };
        let carry = self.cell();
        let e = self.cell();
        let f = self.cell();
        let h = self.cell();
        let half = pw(cfg.mw as i32 - 1);
        let q = &lsb + &q1 + &q1 + &half * &hq;
        let hf = &hfm1 + &nz;
        let pd = &hf + &hf + &o - &nz;
        let rlo = &r0 + pw(24) * &r1 + pw(48) * &r2;
        let d = &dpos - &lsh;
        let g = &d - &o + &er;
        let esc = if cfg.zesc { inp.zesc.clone() } else { Px::zero() };

        if cfg.eu {
            self.gate(op, Front, &er - &inp.eraw - &inp.zx * (&o - &inp.eraw));
        }
        self.gate(op, Split, &inp.n * &pl - (&q * &pd + &gb * &hf + &rlo));
        self.gate(op, Split, &gb * (&o - &nz));
        for x in [&lsb, &hq, &gb, &sr, &h] {
            self.gate(op, Bool, x * (&o - x));
        }
        if cfg.ls {
            self.gate(op, Norm, &lsh * &dpos);
            self.gate(op, Norm, &lsh * (&inp.n - &nlo));
        }
        self.gate(op, Norm, &g * (&o - &hq - &cl - &esc));
        if cfg.cl {
            self.gate(op, Bool, &cl * (&o - &cl));
            self.gate(op, Norm, &cl * &hq);
            self.gate(op, Norm, &cl * (&dpos - kk(i64::from(cfg.dmax))));
        }
        self.gate(op, Sticky, &rlo * &invr - &sr);
        self.gate(op, Sticky, &rlo * (&o - &sr));
        if cfg.ex {
            self.gate(op, Sticky, &s - (&sr + &inp.ex - &sr * &inp.ex));
        }
        self.gate(op, Round, &tsl - &s * &lsb);
        self.gate(op, Round, &f + &half * &h - (&q + &gb * (&s + &lsb - &tsl) - &half * &carry));
        self.gate(op, Carry, &carry * (&o - &carry));
        self.gate(op, Carry, &carry * &f);
        self.gate(op, Carry, &carry * (&o - &h));
        self.gate(op, Exp, &e - &h * (&er + &d + &carry));

        self.look(op, RgKind::Tuple(cfg.tag), dpos.clone(), [hfm1.clone(), nz, qcap.clone()]);
        if cfg.qc {
            self.look(op, RgKind::QBound, &qcap - &o - &q, z3());
        }
        if cfg.ls {
            self.look(op, RgKind::Tuple(RgTag::Lsh), lsh, [pl, Px::zero(), Px::zero()]);
            if !cfg.nlo_ext {
                self.look(op, RgKind::Range(24), nlo, z3());
            }
        }
        self.look(op, RgKind::Range((cfg.mw - 2) as u8), q1, z3());
        if cfg.rbits > 48 {
            let top = (cfg.rbits - 48) as u8;
            self.look(op, RgKind::Range(24), r0, z3());
            self.look(op, RgKind::Range(24), r1, z3());
            self.look(op, RgKind::Range(top), r2, z3());
            self.look(op, RgKind::Range(24), s0.clone(), z3());
            self.look(op, RgKind::Range(24), s1.clone(), z3());
            self.look(op, RgKind::Range(top), (&hfm1 - &rlo - &s0 - pw(24) * &s1) * pw(-48), z3());
        } else if cfg.rbits > 24 {
            let top = (cfg.rbits - 24) as u8;
            self.look(op, RgKind::Range(24), r0, z3());
            self.look(op, RgKind::Range(top), r1, z3());
            self.look(op, RgKind::Range(24), s0.clone(), z3());
            self.look(op, RgKind::Range(top), (&hfm1 - &rlo - &s0) * pw(-24), z3());
        } else {
            self.look(op, RgKind::Range(24), r0, z3());
            self.look(op, RgKind::Range(24), &hfm1 - &rlo, z3());
        }
        self.look(op, RgKind::Range((cfg.mw - 1) as u8), f.clone(), z3());
        if cfg.elook {
            self.look(op, RgKind::Range(8), kk(254) - &e, z3());
        }
        self.look(op, RgKind::Range(10), &g + kk(1024) * &cl, z3());
        CoreOut { e, f, h, dpos, q }
    }

    /// Unpack: `[s] e f h`; the bridge to the word atom.
    fn unp(&mut self, op: LeanOp, signed: bool, atom: Px) -> Fv {
        self.mark(op);
        let s = if signed { self.cell() } else { Px::zero() };
        let e = self.cell();
        let f = self.cell();
        let h = self.cell();
        let x = Fv { s, e, f, h };
        let o = one();
        if signed {
            self.gate(op, GateFam::Bool, &x.s * (&o - &x.s));
        }
        self.gate(op, GateFam::Bool, &x.h * (&o - &x.h));
        self.gate(op, GateFam::Unpack, &x.e * (&o - &x.h));
        self.gate(op, GateFam::Link, atom - x.word());
        self.look(op, RgKind::Range(23), x.f.clone(), z3());
        self.look(op, RgKind::Range(8), kk(254) - &x.e, z3());
        self.look(op, RgKind::Range(8), &x.e - &x.h, z3());
        x
    }

    /// Cast-in of the field atom `G` (a signed `|N| < 2^62`) times `2^e_G`.
    /// Cells: `e_G neg mag m0 m1 zN invN`, then the D63 core; zero is `+0`.
    fn castin(&mut self, op: LeanOp, gatom: Px) -> Fv {
        use GateFam::*;
        self.mark(op);
        let eg = self.cell();
        let neg = self.cell();
        let mag = self.cell();
        let m0 = self.cell();
        let m1 = self.cell();
        let zn = self.cell();
        let invn = self.cell();
        let o = one();
        self.gate(op, Bool, &neg * (&o - &neg));
        self.gate(op, Link, &mag - gatom * (&o - &neg - &neg));
        self.gate(op, Front, &mag * &invn - (&o - &zn));
        self.gate(op, Front, &mag * &zn);
        self.gate(op, Sign, &neg * &zn);
        self.look(op, RgKind::Range(24), m0.clone(), z3());
        self.look(op, RgKind::Range(24), m1.clone(), z3());
        self.look(op, RgKind::Range(14), (&mag - &m0 - pw(24) * &m1) * pw(-48), z3());
        let eraw = &eg + kk(150) + kk(CI_ZOFF) * &zn;
        let c = self.core(CC, op, CoreIn { zesc: zn, nlo: m0, ..CoreIn::of(mag, eraw) });
        Fv { s: neg, e: c.e, f: c.f, h: c.h }
    }

    /// `x y` with an affine output sign.
    fn mul(&mut self, op: LeanOp, x: &Fv, y: &Fv, s: Px) -> Fv {
        self.mark(op);
        let o = self.core(CM, op, CoreIn::of(x.m() * y.m(), x.ee() + y.ee() - kk(150)));
        Fv { s, e: o.e, f: o.f, h: o.h }
    }

    /// Signed add. Front: `w d0 d1 sa Ea Ma sub big dc P_dc nzMb invMb Mbp N
    /// zN invN t_zs s`.
    fn add_s(&mut self, op: LeanOp, x: &Fv, y: &Fv) -> Fv {
        use GateFam::*;
        self.mark(op);
        let w = self.cell();
        let d0 = self.cell();
        let d1 = self.cell();
        let sa = self.cell();
        let ea = self.cell();
        let ma = self.cell();
        let sub = self.cell();
        let big = self.cell();
        let dc = self.cell();
        let pdc = self.cell();
        let nzb = self.cell();
        let invb = self.cell();
        let mbp = self.cell();
        let n = self.cell();
        let zn = self.cell();
        let invn = self.cell();
        let tzs = self.cell();
        let s = self.cell();
        let o = one();
        let eb = x.ee() + y.ee() - &ea;
        let mb = x.m() + y.m() - &ma;
        let d = &ea - &eb;
        self.gate(op, Bool, &w * (&o - &w));
        self.gate(op, Front, &d0 + pw(24) * &d1 - ((&w + &w - &o) * (y.key() - x.key()) - &w));
        self.gate(op, Sign, &sa - (&x.s + &w * (&y.s - &x.s)));
        self.gate(op, Front, &ea - (x.ee() + &w * (y.ee() - x.ee())));
        self.gate(op, Front, &ma - (x.m() + &w * (y.m() - x.m())));
        self.gate(op, Sign, &sub - xor(&x.s, &y.s));
        self.gate(op, Bool, &big * (&o - &big));
        self.gate(op, Front, &dc - (&d + &big * (kk(27) - &d)));
        self.gate(op, Front, &mb * &invb - &nzb);
        self.gate(op, Front, &mb * (&o - &nzb));
        self.gate(op, Front, &mbp - (&mb + &big * (&nzb - &mb)));
        self.gate(op, Front, &n - (&ma * &pdc + (&o - &sub - &sub) * &mbp));
        self.gate(op, Front, &n * &invn - (&o - &zn));
        self.gate(op, Front, &n * &zn);
        self.gate(op, Sign, &tzs - &zn * &sub);
        self.gate(op, Sign, &s - &sa * (&o - &tzs));
        self.look(op, RgKind::Range(24), d0, z3());
        self.look(op, RgKind::Range(7), d1, z3());
        self.look(op, RgKind::Range(8), &d - kk(28) + kk(256) * (&o - &big), z3());
        self.look(op, RgKind::Tuple(RgTag::Dc), dc.clone(), [pdc, Px::zero(), Px::zero()]);
        let c = self.core(CA, op, CoreIn { zesc: zn, ..CoreIn::of(n, &ea - &dc) });
        Fv { s, e: c.e, f: c.f, h: c.h }
    }

    /// Add of 2 values of sign 0. Front: `w d0 d1 Ea Ma big dc P_dc nzMb invMb`.
    fn add_n(&mut self, op: LeanOp, x: &Fv, y: &Fv) -> Fv {
        self.mark(op);
        self.add_n_body(op, x, y)
    }

    /// A10 heap node: the copies `l_e l_f l_h r_e r_f r_h` of its 2 children
    /// (sign 0; a heap tie outside the record binds them), then the add.
    fn tree(&mut self, op: LeanOp) -> Fv {
        self.mark(op);
        let k: Vec<Px> = (0..6).map(|_| self.cell()).collect();
        let l = Fv { s: Px::zero(), e: k[0].clone(), f: k[1].clone(), h: k[2].clone() };
        let r = Fv { s: Px::zero(), e: k[3].clone(), f: k[4].clone(), h: k[5].clone() };
        self.add_n_body(op, &l, &r)
    }

    fn add_n_body(&mut self, op: LeanOp, x: &Fv, y: &Fv) -> Fv {
        use GateFam::*;
        let w = self.cell();
        let d0 = self.cell();
        let d1 = self.cell();
        let ea = self.cell();
        let ma = self.cell();
        let big = self.cell();
        let dc = self.cell();
        let pdc = self.cell();
        let nzb = self.cell();
        let invb = self.cell();
        let o = one();
        let mb = x.m() + y.m() - &ma;
        let n = &ma * &pdc + &mb + &big * (&nzb - &mb);
        let d = &ea - (x.ee() + y.ee() - &ea);
        self.gate(op, Bool, &w * (&o - &w));
        self.gate(op, Front, &d0 + pw(24) * &d1 - ((&w + &w - &o) * (y.key() - x.key()) - &w));
        self.gate(op, Front, &ea - (x.ee() + &w * (y.ee() - x.ee())));
        self.gate(op, Front, &ma - (x.m() + &w * (y.m() - x.m())));
        self.gate(op, Bool, &big * (&o - &big));
        self.gate(op, Front, &dc - (&d + &big * (kk(27) - &d)));
        self.gate(op, Front, &mb * &invb - &nzb);
        self.gate(op, Front, &mb * (&o - &nzb));
        self.look(op, RgKind::Range(24), d0, z3());
        self.look(op, RgKind::Range(7), d1, z3());
        self.look(op, RgKind::Range(8), &d - kk(28) + kk(256) * (&o - &big), z3());
        self.look(op, RgKind::Tuple(RgTag::Dc), dc.clone(), [pdc, Px::zero(), Px::zero()]);
        let c = self.core(CN, op, CoreIn::of(n, &ea - &dc));
        Fv { s: Px::zero(), e: c.e, f: c.f, h: c.h }
    }

    fn c2_read(&mut self) -> C2 {
        C2 {
            lsb: self.cell(),
            q1: self.cell(),
            g: self.cell(),
            rb: self.cell(),
            s: self.cell(),
            tsl: self.cell(),
            carry: self.cell(),
            e: self.cell(),
            f: self.cell(),
        }
    }

    fn c2(&mut self, op: LeanOp, c: &C2, zx: &Px, ex: &Px, eraw: Px) {
        use GateFam::*;
        let o = one();
        let h = &o - zx;
        let half = pw(23);
        for x in [&c.lsb, &c.g, &c.rb] {
            self.gate(op, Bool, x * (&o - x));
        }
        self.gate(op, Sticky, &c.s - (&c.rb + ex - &c.rb * ex));
        self.gate(op, Round, &c.tsl - &c.s * &c.lsb);
        self.gate(op, Round, &c.f + &half * &h - (c.q(zx) + &c.g * (&c.s + &c.lsb - &c.tsl) - &half * &c.carry));
        self.gate(op, Carry, &c.carry * (&o - &c.carry));
        self.gate(op, Carry, &c.carry * &c.f);
        self.gate(op, Carry, &c.carry * zx);
        self.gate(op, Exp, &c.e - &h * (eraw + kk(2) + &c.carry));
        self.look(op, RgKind::Range(22), c.q1.clone(), z3());
        self.look(op, RgKind::Range(23), c.f.clone(), z3());
        self.look(op, RgKind::Range(8), kk(254) - &c.e, z3());
    }

    /// `sqrt x`. Front: `k P_k Xcap zx invMx a0 a1 b0 ex invRem`, then C2.
    fn sqrt(&mut self, op: LeanOp, x: &Fv) -> (Fv, Px) {
        use GateFam::*;
        self.mark(op);
        let k = self.cell();
        let pk = self.cell();
        let xcap = self.cell();
        let zx = self.cell();
        let invx = self.cell();
        let a0 = self.cell();
        let a1 = self.cell();
        let b0 = self.cell();
        let ex = self.cell();
        let invr = self.cell();
        let c = self.c2_read();
        let o = one();
        let out = Fv { s: Px::zero(), e: c.e.clone(), f: c.f.clone(), h: &o - &zx };
        let mx = x.m();
        let qop = c.qop(&zx);
        let rem = &a0 + pw(24) * &a1;
        self.gate(op, Front, &mx * &invx - (&o - &zx));
        self.gate(op, Front, &mx * &zx);
        self.gate(op, Front, &mx * &pk - (&qop * &qop + &rem));
        self.gate(op, Front, &rem * &invr - &ex);
        self.gate(op, Front, &rem * (&o - &ex));
        self.look(op, RgKind::Tuple(RgTag::SqK), k.clone(), [pk, xcap.clone(), Px::zero()]);
        self.look(op, RgKind::Range(24), &xcap - &o - &mx, z3());
        self.look(op, RgKind::Range(24), a0, z3());
        self.look(op, RgKind::Range(3), a1, z3());
        self.look(op, RgKind::Range(24), b0.clone(), z3());
        self.look(op, RgKind::Range(3), (&qop + &qop - &rem - &b0) * pw(-24), z3());
        let eraw = (x.ee() - &k) * pw(-1) + kk(75);
        self.c2(op, &c, &zx, &ex, eraw);
        (out, zx)
    }

    /// `x / y`, `y` public. Front: `dsel rem ex invRem`, then C2.
    fn divk(&mut self, op: LeanOp, x: &Fv, zx: &Px, y: &Fv) -> Fv {
        use GateFam::*;
        self.mark(op);
        let dsel = self.cell();
        let rem = self.cell();
        let ex = self.cell();
        let invr = self.cell();
        let c = self.c2_read();
        let o = one();
        let out = Fv { s: Px::zero(), e: c.e.clone(), f: c.f.clone(), h: &o - zx };
        self.gate(op, Bool, &dsel * (&o - &dsel));
        self.gate(op, Front, x.m() * pw(25) * (&o + &dsel) - (c.qop(zx) * y.m() + &rem));
        self.gate(op, Front, &rem * &invr - &ex);
        self.gate(op, Front, &rem * (&o - &ex));
        self.look(op, RgKind::Range(24), rem.clone(), z3());
        self.look(op, RgKind::Range(24), y.m() - &o - &rem, z3());
        let eraw = x.ee() - y.ee() - kk(25) - &dsel + kk(150);
        self.c2(op, &c, zx, &ex, eraw);
        out
    }

    /// `x / y`, `y` of sign 0. Front: `d P_d Xcap qa qb rem ex invRem zx invMx`.
    fn divs(&mut self, op: LeanOp, x: &Fv, y: &Fv) -> Fv {
        use GateFam::*;
        self.mark(op);
        let d = self.cell();
        let pd = self.cell();
        let xcap = self.cell();
        let qa = self.cell();
        let qb = self.cell();
        let rem = self.cell();
        let ex = self.cell();
        let invr = self.cell();
        let zx = self.cell();
        let invx = self.cell();
        let o = one();
        let (mx, my) = (x.m(), y.m());
        let qop = &qa + pw(24) * (&qb + kk(2) * (&o - &zx));
        self.gate(op, Front, &mx * &invx - (&o - &zx));
        self.gate(op, Front, &mx * &zx);
        self.gate(op, Bool, &qb * (&o - &qb));
        self.gate(op, Front, &mx * &pd - (&qop * &my + &rem));
        self.gate(op, Front, &rem * &invr - &ex);
        self.gate(op, Front, &rem * (&o - &ex));
        self.look(op, RgKind::Tuple(RgTag::DivD), d.clone(), [pd, xcap.clone(), Px::zero()]);
        self.look(op, RgKind::Range(24), &xcap - &o - &mx, z3());
        self.look(op, RgKind::Range(24), qa, z3());
        self.look(op, RgKind::Range(24), rem.clone(), z3());
        self.look(op, RgKind::Range(24), &my - &o - &rem, z3());
        let eraw = x.ee() - y.ee() - &d + kk(150);
        let c = self.core(CD, op, CoreIn { ex, zx, ..CoreIn::of(qop, eraw) });
        Fv { s: x.s.clone(), e: c.e, f: c.f, h: c.h }
    }

    /// A11: the E4M3 core of `w 2^s_T`, then `sat e8 m8 nzW invW s8 sM8 P_E`.
    fn cast8(&mut self, op: LeanOp, w: &Fv, st: &Px, code: Px, field: Px) {
        use GateFam::*;
        self.mark(op);
        let eraw = w.ee() + st - kk(140);
        let c = self.core(C8, op, CoreIn::of(w.m(), eraw.clone()));
        let sat = self.cell();
        let e8 = self.cell();
        let m8 = self.cell();
        let nzw = self.cell();
        let invw = self.cell();
        let s8 = self.cell();
        let sm8 = self.cell();
        let pe = self.cell();
        let o = one();
        self.gate(op, Bool, &sat * (&o - &sat));
        self.gate(op, Sat, &e8 - (&c.e + &sat * (kk(15) - &c.e)));
        self.gate(op, Sat, &m8 - (&c.f + &sat * (kk(6) - &c.f)));
        self.gate(op, Front, w.m() * &invw - &nzw);
        self.gate(op, Front, w.m() * (&o - &nzw));
        self.gate(op, Sign, &s8 - &w.s * &nzw);
        self.gate(op, Decode, &sm8 - (&o - &s8 - &s8) * (&m8 + kk(8) * &c.h));
        self.gate(op, Link, code - (kk(128) * &s8 + kk(8) * &e8 + &m8));
        self.gate(op, Link, field - &sm8 * &pe);
        let kq = kk(16) * (&eraw + &c.dpos) + &c.q;
        self.look(op, RgKind::Range(13), kq - kk(254) + pw(13) * (&o - &sat), z3());
        let kappa = &e8 + &o - &c.h - kk(10) - st;
        self.look(op, RgKind::Tuple(RgTag::Dec8), kappa, [pe, Px::zero(), Px::zero()]);
    }

    /// Every gate and leaf of 1 record of `form` in the reference order, `fac`
    /// public.
    fn record(&mut self, form: OptForm, p: &TvOptLeanPubs, fac: u32) {
        use LeanOp::*;
        let br = |b: usize| Px::atom(form.bridge_atom(b));
        let sc = |s: usize| Px::atom(form.scalar_atom(s));
        let w = self.unp(UnpW, true, br(BR_W));
        let m = self.unp(UnpM, true, br(BR_M));
        let v = self.unp(UnpV, false, br(BR_V));
        let g = match form {
            OptForm::T7 => self.unp(UnpG, true, br(BR_G)),
            OptForm::B3Dense => self.castin(CastIn, br(BR_G)),
            OptForm::B3Embed => {
                let du = self.castin(CastIn, br(BR_G));
                let scat = self.castin(CastInS, br(BR_G_SCAT));
                self.add_s(GAdd, &du, &scat)
            }
        };
        let c = Fv { s: Px::zero(), e: sc(SC_CE), f: sc(SC_CF), h: one() };
        let sq = self.mul(Sq, &g, &g, Px::zero());
        self.gate(Sq, GateFam::Link, br(BR_G_SQ) - sq.word());
        if form != OptForm::T7 {
            self.tree(Tree);
        }
        let g1 = self.mul(G1, &g, &c, g.s.clone());
        self.gate(G1, GateFam::Link, sc(SC_C) - c.word());
        let fac = Fv::public(fac);
        let w1 = self.mul(W1, &fac, &w, xor(&fac.s, &w.s));
        let b1 = Fv::public(p.b1);
        let t1 = self.mul(T1, &b1, &m, xor(&b1.s, &m.s));
        let omb1 = Fv::public(p.omb1);
        let t2 = self.mul(T2, &omb1, &g1, xor(&omb1.s, &g1.s));
        let m1 = self.add_s(M1, &t1, &t2);
        self.gate(M1, GateFam::Link, br(BR_M_NEXT) - m1.word());
        let gg = self.mul(Gg, &g1, &g1, Px::zero());
        let b2 = Fv::public(p.b2);
        let t3 = self.mul(T3, &b2, &v, xor(&b2.s, &v.s));
        let omb2 = Fv::public(p.omb2);
        let t4 = self.mul(T4, &omb2, &gg, xor(&omb2.s, &gg.s));
        let v1 = self.add_n(V1, &t3, &t4);
        self.gate(V1, GateFam::Link, br(BR_V_NEXT) - v1.word());
        let (sv, zsv) = self.sqrt(Sv, &v1);
        let dd = self.divk(Dd, &sv, &zsv, &Fv::public(p.bc2s));
        let den = self.add_n(Den, &dd, &Fv::public(p.eps));
        let u = self.divs(U, &m1, &den);
        let ns = Fv::public(p.negstep);
        let t5 = self.mul(T5, &ns, &u, xor(&ns.s, &u.s));
        let w2 = self.add_s(W2, &w1, &t5);
        self.gate(W2, GateFam::Link, br(BR_W_NEXT) - w2.word());
        self.cast8(A11, &w, &sc(SC_ST), br(BR_W8_CODE), br(BR_W8_FIELD));
    }

    /// The record of `form` at `fac`, checked against the reference shape.
    fn compile(form: OptForm, p: &TvOptLeanPubs, fac: u32) -> Result<Build, String> {
        let mut b = Build::default();
        b.record(form, p, fac);
        if let Some(e) = b.err {
            return Err(e);
        }
        let got = (b.cur, b.gates.len(), b.looks.len(), b.marks.len());
        if got != (form.n_cells(), form.n_gates(), form.n_lookups(), form.n_ops()) {
            return Err(format!("{NAME_OL_BUILD}: {form:?} (cells, gates, leaves, ops) = {got:?}"));
        }
        Ok(b)
    }
}

// ---- Public words

/// The public AdamW words of 1 step that the record reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TvOptLeanPubs {
    pub wdfac: u32,
    pub b1: u32,
    pub omb1: u32,
    pub b2: u32,
    pub omb2: u32,
    pub bc2s: u32,
    pub eps: u32,
    pub negstep: u32,
}

impl TvOptLeanPubs {
    /// From the hyper words of `tv_adam_hyper_kernel` (the first 8, in order).
    pub fn from_device_words(w: &[u32]) -> Option<Self> {
        match *w {
            [wdfac, b1, omb1, b2, omb2, bc2s, eps, negstep, ..] => {
                Some(TvOptLeanPubs { wdfac, b1, omb1, b2, omb2, bc2s, eps, negstep })
            }
            _ => None,
        }
    }
}

fn exp_of(w: u32) -> u32 {
    (w >> 23) & 0xFF
}

/// The lean domain: `wdfac` and the beta words positive normals with an
/// exponent field <= 150, `negstep` normal with exponent field <= 150, `bc2s`
/// a normal in (0, 1], `eps` finite and above 0.
pub fn validate_pubs(p: &TvOptLeanPubs) -> Result<(), &'static str> {
    let le150 = |x: u32| (1..=150).contains(&exp_of(x));
    let posn = |x: u32| x >> 31 == 0 && le150(x);
    if !posn(p.wdfac) {
        return Err("wdfac must be a positive normal with exponent field <= 150");
    }
    if !(posn(p.b1) && posn(p.omb1) && posn(p.b2) && posn(p.omb2)) {
        return Err("beta words must be positive normals");
    }
    if !le150(p.negstep) {
        return Err("negstep must be normal with exponent field <= 150");
    }
    if !(p.bc2s >> 31 == 0 && exp_of(p.bc2s) >= 1 && p.bc2s <= ONE_WORD) {
        return Err("bc2s must be a normal in (0, 1]");
    }
    if !(p.eps >> 31 == 0 && p.eps != 0 && exp_of(p.eps) != 255) {
        return Err("eps must be finite and above 0");
    }
    Ok(())
}

// ---- Placement and the circuit

/// A public set of rows: an interval `[lo, hi)` or a table of `2^k` bits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RowSet {
    Interval { lo: u64, hi: u64 },
    Table(Vec<bool>),
}

impl RowSet {
    pub fn contains(&self, x: usize) -> bool {
        match self {
            RowSet::Interval { lo, hi } => (*lo..*hi).contains(&(x as u64)),
            RowSet::Table(t) => t.get(x).copied().unwrap_or(false),
        }
    }

    /// Whether the set is of `2^k` rows and holds rows of both values.
    pub fn mixed(&self, k: usize) -> bool {
        let rows = 1u64 << k;
        match self {
            RowSet::Interval { lo, hi } => lo < hi && *hi <= rows && !(*lo == 0 && *hi == rows),
            RowSet::Table(t) => t.len() as u64 == rows && t.iter().any(|&b| b) && !t.iter().all(|&b| b),
        }
    }

    /// The `deg5_zc` selector of the set, or of its complement.
    pub fn selector(&self, complement: bool) -> Selector {
        match self {
            RowSet::Interval { lo, hi } => Selector::Interval { lo: *lo, hi: *hi, complement },
            RowSet::Table(t) => Selector::Table(t.iter().map(|&b| if b != complement { E::one() } else { E::zero() }).collect()),
        }
    }
}

/// The decay set `[0, 2^18)` and the gain set `[2^18, 2^18 + 4352)` of chunk 16.
pub fn chunk16_sets() -> (RowSet, RowSet) {
    let gain = RowSet::Interval { lo: C16_KV_ROWS, hi: C16_KV_ROWS + C16_GAIN_ROWS };
    (RowSet::Interval { lo: 0, hi: C16_KV_ROWS }, gain)
}

/// The decay of a chunk: 1 public bit for every row (chunks 0 to 15), or a
/// public `dmask` row set with both values (chunk 16).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DecayMode {
    UniformDecay(bool),
    MixedDecay(RowSet),
}

/// The home of 1 atom (a column starts there, a scalar is that cell).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AtomHome {
    pub oracle: u32,
    pub offset: u64,
}

/// Where the atoms of 1 chunk live and where its mask cells start.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OptLeanPlacement {
    pub mask_oracle: u32,
    pub mask_base: u64,
    /// Record cell `j` is the column at `cells.offset + j 2^k`.
    pub cells: AtomHome,
    pub bridges: [AtomHome; N_BRIDGE],
    /// The first cell of each O_tail scalar; `s_T` holds `2^st_top_bits`.
    pub scalars: [AtomHome; N_SCALAR],
    /// `s_T` cell `t` scales the rows `t 2^(k - st_top_bits) ..`.
    pub st_top_bits: u32,
}

impl OptLeanPlacement {
    /// The stand-in: the record columns, the bridge columns, then the 4
    /// scalars and 2 gain columns, all on `data`; the masks from 0 on `mask`
    /// (after the atoms when `mask == data`). 1 `s_T` per chunk.
    pub fn stand_in(k: usize, data: u32, mask: u32) -> Self {
        Self::stand_in_tiled(k, data, mask, 0)
    }

    /// [`Self::stand_in`] with `2^st_top_bits` tiles of `s_T`; past 0 bits the
    /// `s_T` slice is the free column after the gain columns.
    pub fn stand_in_tiled(k: usize, data: u32, mask: u32, st_top_bits: u32) -> Self {
        Self::stand_in_form(OptForm::T7, k, data, mask, st_top_bits)
    }

    /// [`Self::stand_in_tiled`] for the record of `form`; on the tied
    /// embedding the scatter column ([`Self::stand_in_scat_home`]) follows the
    /// 10 bridge columns.
    pub fn stand_in_form(form: OptForm, k: usize, data: u32, mask: u32, st_top_bits: u32) -> Self {
        let col = |j: usize| (j as u64) << k;
        let (nc, nb) = (form.n_cells(), form.n_bridge());
        let scalar0 = col(nc + nb);
        let st_home = if st_top_bits == 0 { scalar0 + SC_ST as u64 } else { col(nc + nb + 1 + N_GAIN_CELLS) };
        OptLeanPlacement {
            mask_oracle: mask,
            mask_base: if mask == data { col(form.n_atoms() + N_GAIN_CELLS) } else { 0 },
            cells: AtomHome { oracle: data, offset: 0 },
            bridges: std::array::from_fn(|b| AtomHome { oracle: data, offset: col(nc + b) }),
            scalars: std::array::from_fn(|s| AtomHome { oracle: data, offset: if s == SC_ST { st_home } else { scalar0 + s as u64 } }),
            st_top_bits,
        }
    }

    /// The home of the 2 gain columns in [`Self::stand_in`].
    pub fn stand_in_gain_home(k: usize, data: u32) -> AtomHome {
        AtomHome { oracle: data, offset: ((N_CELLS + N_BRIDGE + 1) as u64) << k }
    }

    /// The scatter column of [`Self::stand_in_form`] on the tied embedding.
    pub fn stand_in_scat_home(k: usize, data: u32) -> AtomHome {
        AtomHome { oracle: data, offset: (OptForm::B3Embed.bridge_atom(BR_G_SCAT) as u64) << k }
    }

    /// The atom spec of O_tail scalar `s`: `s_T` a top slice, the rest scalars.
    pub fn scalar_spec(&self, s: usize) -> AtomSpec {
        let h = self.scalars[s];
        if s == SC_ST { AtomSpec::top_slice(h.oracle, h.offset, self.st_top_bits) } else { AtomSpec::scalar(h.oracle, h.offset) }
    }

    /// The atoms of `form`: its cells, the bridges (then `scat`), the scalars.
    fn atoms_form(&self, form: OptForm, k: usize, scat: Option<AtomHome>) -> Vec<AtomSpec> {
        let cell = |j: usize| AtomSpec::column(self.cells.oracle, self.cells.offset + ((j as u64) << k), k);
        let mut a: Vec<AtomSpec> = (0..form.n_cells()).map(cell).collect();
        a.extend(self.bridges.iter().chain(scat.iter()).map(|h| AtomSpec::column(h.oracle, h.offset, k)));
        a.extend((0..N_SCALAR).map(|s| self.scalar_spec(s)));
        a
    }
}

/// The compiled chunk: atoms, gates, leaves and their reference check order.
#[derive(Clone, Debug)]
pub struct OptLeanCircuit {
    pub form: OptForm,
    pub k: usize,
    pub pubs: TvOptLeanPubs,
    pub mode: DecayMode,
    pub gain: Option<RowSet>,
    /// The padding rows of [`Self::attach_gain_frozen`].
    pub pad: Option<RowSet>,
    pub place: OptLeanPlacement,
    pub atoms: Vec<AtomSpec>,
    pub gates: Vec<GateSpec>,
    pub lookups: Vec<RgLookupSpec>,
    pub order: Vec<CheckItem>,
    /// `(op, first cell column, cell count)` of the gadgets of the form.
    pub spans: Vec<(LeanOp, usize, usize)>,
    /// Reference indices of the W1 gates and the W1 leaf that read `fac`.
    pub fac_gates: Vec<u16>,
    pub fac_lookups: Vec<u16>,
}

/// Compile 1 chunk of `2^k` records at the public words `pubs`.
pub fn build_opt_lean_circuit(
    pubs: &TvOptLeanPubs,
    mode: &DecayMode,
    k: usize,
    place: &OptLeanPlacement,
) -> Result<OptLeanCircuit, String> {
    build_form(OptForm::T7, pubs, mode, k, place, None)
}

/// Compile 1 chunk of `2^k` B.3 dense records: the integer `g` at `BR_G`.
pub fn build_opt_b3_dense_circuit(
    pubs: &TvOptLeanPubs,
    mode: &DecayMode,
    k: usize,
    place: &OptLeanPlacement,
) -> Result<OptLeanCircuit, String> {
    build_form(OptForm::B3Dense, pubs, mode, k, place, None)
}

/// Compile 1 chunk of `2^k` B.3 tied-embedding records: the `dU` leg at
/// `BR_G`, the scatter leg ([`BR_G_SCAT`]) the column at `scat`.
pub fn build_opt_b3_embed_circuit(
    pubs: &TvOptLeanPubs,
    mode: &DecayMode,
    k: usize,
    place: &OptLeanPlacement,
    scat: AtomHome,
) -> Result<OptLeanCircuit, String> {
    build_form(OptForm::B3Embed, pubs, mode, k, place, Some(scat))
}

fn build_form(
    form: OptForm,
    pubs: &TvOptLeanPubs,
    mode: &DecayMode,
    k: usize,
    place: &OptLeanPlacement,
    scat: Option<AtomHome>,
) -> Result<OptLeanCircuit, String> {
    validate_pubs(pubs).map_err(|why| format!("{NAME_OL_PUBS}: {why}"))?;
    if !(2..=ZC_MAX_VARS).contains(&k) {
        return Err(format!("{NAME_OL_MODE}: k = {k} off 2..={ZC_MAX_VARS}"));
    }
    if let DecayMode::MixedDecay(t) = mode && !t.mixed(k) {
        return Err(format!("{NAME_OL_MODE}: a mixed dmask set holds 2^k rows of both values"));
    }
    if place.st_top_bits as usize > k {
        return Err(format!("{NAME_OL_MODE}: s_T top bits {} above k = {k}", place.st_top_bits));
    }
    let (pa, pb) = (Build::compile(form, pubs, ONE_WORD)?, Build::compile(form, pubs, PROBE_FAC)?);
    let fac_g: Vec<usize> = (0..form.n_gates()).filter(|&i| pa.gates[i] != pb.gates[i]).collect();
    let fac_l: Vec<usize> = (0..form.n_lookups()).filter(|&j| pa.looks[j] != pb.looks[j]).collect();
    let on_w1 = fac_g.iter().all(|&i| pa.gates[i].op == LeanOp::W1) && fac_l.iter().all(|&j| pa.looks[j].op == LeanOp::W1);
    if fac_g.len() != N_FAC_GATES || fac_l.len() != N_FAC_LOOKUPS || !on_w1 {
        return Err(format!("{NAME_OL_BUILD}: fac gates {fac_g:?}, fac leaves {fac_l:?}"));
    }
    let (gates, lookups, order, marks) = match mode {
        DecayMode::UniformDecay(dm) => {
            let b = Build::compile(form, pubs, if *dm { pubs.wdfac } else { ONE_WORD })?;
            (b.gates, b.looks, b.order, b.marks)
        }
        DecayMode::MixedDecay(_) => {
            let (wd, no) = (Build::compile(form, pubs, pubs.wdfac)?, Build::compile(form, pubs, ONE_WORD)?);
            let mut gates = Vec::with_capacity(form.n_gates() + N_FAC_GATES);
            let mut lookups = Vec::with_capacity(form.n_lookups());
            let mut order = Vec::with_capacity(no.order.len() + N_FAC_GATES);
            for item in &no.order {
                match *item {
                    CheckItem::Gate(i) if fac_g.contains(&i) => {
                        order.push(CheckItem::Gate(gates.len()));
                        gates.push(GateSpec { sel: GateSel::Dmask, ..wd.gates[i].clone() });
                        order.push(CheckItem::Gate(gates.len()));
                        gates.push(GateSpec { sel: GateSel::NotDmask, ..no.gates[i].clone() });
                    }
                    CheckItem::Gate(i) => {
                        if wd.gates[i] != no.gates[i] {
                            return Err(format!("{NAME_OL_BUILD}: gate {i} moves with fac"));
                        }
                        order.push(CheckItem::Gate(gates.len()));
                        gates.push(no.gates[i].clone());
                    }
                    CheckItem::Lookup(j) => {
                        let (a, mut l) = (&wd.looks[j], no.looks[j].clone());
                        if fac_l.contains(&j) {
                            if a.key.terms != l.key.terms || a.vals != l.vals {
                                return Err(format!("{NAME_OL_BUILD}: leaf {j} moves past its offset"));
                            }
                            l.key.dmask_coef = a.key.const_offset - l.key.const_offset;
                        } else if *a != l {
                            return Err(format!("{NAME_OL_BUILD}: leaf {j} moves with fac"));
                        }
                        order.push(CheckItem::Lookup(lookups.len()));
                        lookups.push(l);
                    }
                }
            }
            (gates, lookups, order, no.marks)
        }
    };
    let spans = marks
        .iter()
        .enumerate()
        .map(|(i, &(op, at))| (op, at, marks.get(i + 1).map_or(form.n_cells(), |m| m.1) - at))
        .collect();
    Ok(OptLeanCircuit {
        form,
        k,
        pubs: *pubs,
        mode: mode.clone(),
        gain: None,
        pad: None,
        place: place.clone(),
        atoms: place.atoms_form(form, k, scat),
        gates,
        lookups,
        order,
        spans,
        fac_gates: fac_g.iter().map(|&i| i as u16).collect(),
        fac_lookups: fac_l.iter().map(|&j| j as u16).collect(),
    })
}

impl OptLeanCircuit {
    pub fn nf(&self) -> usize {
        self.atoms.len()
    }

    pub fn rows(&self) -> usize {
        1 << self.k
    }

    /// `(first cell column, cell count)` of gadget `op`.
    pub fn op_span(&self, op: LeanOp) -> Option<(usize, usize)> {
        self.spans.iter().find(|s| s.0 == op).map(|s| (s.1, s.2))
    }

    pub fn row_dmask(&self, x: usize) -> bool {
        match &self.mode {
            DecayMode::UniformDecay(b) => *b,
            DecayMode::MixedDecay(t) => t.contains(x),
        }
    }

    /// Whether selector `s` keeps row `x`.
    pub fn sel_on(&self, s: GateSel, x: usize) -> bool {
        let gain = self.gain.as_ref().is_some_and(|t| t.contains(x));
        match s {
            GateSel::All => true,
            GateSel::Dmask => self.row_dmask(x),
            GateSel::NotDmask => !self.row_dmask(x),
            GateSel::Gain => gain,
            GateSel::NotGain => !gain,
            GateSel::Pad => self.pad.as_ref().is_some_and(|t| t.contains(x)),
        }
    }

    /// The public 0/1 column of selector `s`.
    pub fn sel_column(&self, s: GateSel) -> Vec<B> {
        (0..self.rows()).map(|x| if self.sel_on(s, x) { B::one() } else { B::zero() }).collect()
    }

    pub fn max_secret_degree(&self) -> u32 {
        self.gates.iter().map(|g| g.poly.degree()).max().unwrap_or(0)
    }

    /// The `deg5_zc` selector of `s`: the row set's interval or table, its
    /// complement for `NotDmask` and `NotGain`; a table with no row set.
    pub fn selector(&self, s: GateSel) -> Option<Selector> {
        let set = match s {
            GateSel::All => return None,
            GateSel::Dmask | GateSel::NotDmask => match &self.mode {
                DecayMode::MixedDecay(t) => Some(t),
                DecayMode::UniformDecay(_) => None,
            },
            GateSel::Gain | GateSel::NotGain => self.gain.as_ref(),
            GateSel::Pad => self.pad.as_ref(),
        };
        let complement = matches!(s, GateSel::NotDmask | GateSel::NotGain);
        Some(match set {
            Some(t) => t.selector(complement),
            None => Selector::Table(self.sel_column(s).into_iter().map(lift).collect()),
        })
    }

    /// The gates in the `deg5_zc` form.
    pub fn zc_gates(&self) -> Vec<Gate> {
        self.gates.iter().map(|g| Gate { terms: g.poly.monos(), sel: self.selector(g.sel) }).collect()
    }

    /// The `deg5_zc` statement of the chunk in the per-atom form.
    pub fn statement(&self, plan: MaskPlan) -> Result<ZcStatement, String> {
        ZcStatement::with_atoms(self.place.mask_oracle, self.place.mask_base, self.k, self.atoms.clone(), self.zc_gates(), plan)
    }

    /// [`Self::statement`] bound by its 88-byte `kc2` frame.
    pub fn kc2_statement(&self, plan: MaskPlan) -> Result<ZcStatement, String> {
        self.statement(plan).map(ZcStatement::kc2)
    }

    pub fn csr(&self) -> OptLeanCsr {
        csr_of(&self.gates, self.nf(), self.k, &|s| self.selector(s))
    }

    /// The O_tail checks at this chunk's record homes, the helpers at `helpers`.
    pub fn otail_checks(&self, helpers: [AtomHome; 2]) -> OtailChecks {
        OtailChecks::for_placement(&self.place, helpers)
    }

    /// Every gate (on the rows its selector keeps) and leaf of row `x`, in the
    /// reference order: the count checked, or the first refusal.
    pub fn check_row(&self, x: usize, atom: &dyn Fn(usize) -> B) -> Result<usize, RowRefusal> {
        run_checks(&self.gates, &self.lookups, &self.order, &|s| self.sel_on(s, x), self.row_dmask(x), atom)
    }

    /// `(member, reported value)` of every leaf of row `x`, in leaf order.
    pub fn row_leaves(&self, x: usize, atom: &dyn Fn(usize) -> B) -> Vec<(bool, u64)> {
        self.lookups.iter().map(|l| l.check(atom, self.row_dmask(x))).collect()
    }

    /// Add the gain tie of [`build_gain_dyadic_spec`]: its 2 columns, 2 gates
    /// and 1 leaf; the A11 field bridge then binds the off-gain rows only.
    /// On gain and padding rows the A11 core and code link stay in force on
    /// the tile's `s_T` (a dummy tile holds 0, inside the domain), so those
    /// rows carry an honest A11 code that consumers of `BR_W8_CODE` ignore.
    pub fn attach_gain(&mut self, spec: GainDyadicSpec) -> Result<(), String> {
        let rows = self.rows();
        if self.form != OptForm::T7 {
            return Err(format!("{NAME_OL_MODE}: the gain tie is built for the T7 form only"));
        }
        if self.gain.is_some() || self.atoms.len() != N_ATOMS || !spec.gain.mixed(self.k) {
            return Err(format!("{NAME_OL_MODE}: 1 gain set of 2^k rows per chunk"));
        }
        if (0..rows).any(|x| spec.gain.contains(x) && self.row_dmask(x)) {
            return Err(format!("{NAME_OL_MODE}: a gain row is decayed"));
        }
        let field = bridge_atom(BR_W8_FIELD);
        let link: Vec<usize> = (0..self.gates.len())
            .filter(|&i| {
                let g = &self.gates[i];
                g.op == LeanOp::A11 && g.fam == GateFam::Link && g.poly.reads(field)
            })
            .collect();
        let [i] = link[..] else {
            return Err(format!("{NAME_OL_BUILD}: A11 field bridges {link:?}"));
        };
        self.gates[i].sel = GateSel::NotGain;
        self.atoms.extend(spec.atoms);
        for g in spec.gates {
            self.order.push(CheckItem::Gate(self.gates.len()));
            self.gates.push(g);
        }
        for l in spec.lookups {
            self.order.push(CheckItem::Lookup(self.lookups.len()));
            self.lookups.push(l);
        }
        self.gain = Some(spec.gain);
        Ok(())
    }

    /// Add `GainFrozen` and the padding guard to a B.3 dense chunk: on the
    /// rows of `gain_set` the record holds `N = 0`, `w = w2 = 1.0` and `m = v
    /// = m1 = v1 = 0` (7 gates); on the rows of `pad_set` it holds `N = w = m
    /// = v = 0` (4 gates). Every gate is of degree 1 on a public selector, so
    /// the round degrees and the atoms stay; no frozen row is decayed.
    pub fn attach_gain_frozen(&mut self, gain_set: RowSet, pad_set: RowSet) -> Result<(), String> {
        let (rows, form) = (self.rows(), self.form);
        if form != OptForm::B3Dense {
            return Err(format!("{NAME_OL_MODE}: GainFrozen is built for the B.3 dense form only"));
        }
        if self.gain.is_some() || self.pad.is_some() || !gain_set.mixed(self.k) || !pad_set.mixed(self.k) {
            return Err(format!("{NAME_OL_MODE}: 1 gain set and 1 padding set of 2^k rows per chunk"));
        }
        if let Some(x) = (0..rows).find(|&x| (gain_set.contains(x) || pad_set.contains(x)) && self.row_dmask(x)) {
            return Err(format!("{NAME_OL_MODE}: frozen row {x} is decayed"));
        }
        if let Some(x) = (0..rows).find(|&x| gain_set.contains(x) && pad_set.contains(x)) {
            return Err(format!("{NAME_OL_MODE}: row {x} is both a gain and a padding row"));
        }
        let at = |b: usize| Px::atom(form.bridge_atom(b));
        let w1 = kk(i64::from(ONE_WORD));
        let mut b = Build::default();
        let frozen = [at(BR_G), at(BR_W) - &w1, at(BR_M), at(BR_V), at(BR_W_NEXT) - &w1, at(BR_M_NEXT), at(BR_V_NEXT)];
        for v in frozen.into_iter().chain([BR_G, BR_W, BR_M, BR_V].map(at)) {
            b.gate(LeanOp::Gain, GateFam::Link, v);
        }
        if let Some(why) = b.err {
            return Err(why);
        }
        if b.gates.len() != N_GAIN_FROZEN_GATES + N_PAD_GATES || b.gates.iter().any(|g| g.poly.degree() != 1) {
            return Err(format!("{NAME_OL_BUILD}: GainFrozen gates off 7 + 4 of degree 1"));
        }
        for (i, mut g) in b.gates.into_iter().enumerate() {
            g.sel = if i < N_GAIN_FROZEN_GATES { GateSel::Gain } else { GateSel::Pad };
            self.order.push(CheckItem::Gate(self.gates.len()));
            self.gates.push(g);
        }
        self.gain = Some(gain_set);
        self.pad = Some(pad_set);
        Ok(())
    }
}

// ---- The CSR form of the GPU prover

/// 1 distinct selector of the CSR: its gate kind, its `deg5_zc` form and its
/// `kc2` id (`Selector::kc2_id`).
#[derive(Clone, Debug, PartialEq)]
pub struct CsrSel {
    pub kind: GateSel,
    pub sel: Selector,
    pub id: [u8; 32],
}

/// The gates in the CSR form of `ZkmlTvKc2Statement`: gate `g` owns monomials
/// `g_ptr[g] .. g_ptr[g + 1]`, monomial `m` owns factors `t_ptr[m] ..
/// t_ptr[m + 1]`, factor `f` is `a_idx[f]^a_exp[f]`; `gate_sel[g]` indexes
/// `sels` or is [`KC2_NONE`]. `sels` holds the distinct ids in first-use
/// gate order, as `ZcStatement::kc2_selectors` does.
#[derive(Clone, Debug, PartialEq)]
pub struct OptLeanCsr {
    pub nf: usize,
    pub k: usize,
    pub g_ptr: Vec<u32>,
    pub t_ptr: Vec<u32>,
    pub a_idx: Vec<u16>,
    pub a_exp: Vec<u8>,
    pub coeff: Vec<B>,
    pub gate_sel: Vec<u32>,
    pub sels: Vec<CsrSel>,
}

fn csr_of(gates: &[GateSpec], nf: usize, k: usize, sel: &dyn Fn(GateSel) -> Option<Selector>) -> OptLeanCsr {
    let mut c = OptLeanCsr {
        nf,
        k,
        g_ptr: vec![0],
        t_ptr: vec![0],
        a_idx: Vec::new(),
        a_exp: Vec::new(),
        coeff: Vec::new(),
        gate_sel: Vec::with_capacity(gates.len()),
        sels: Vec::new(),
    };
    let mut by_kind: Vec<(GateSel, u32)> = Vec::new();
    for g in gates {
        for &(key, coef) in &g.poly.terms {
            for (a, e) in key.factors() {
                c.a_idx.push(a as u16);
                c.a_exp.push(e as u8);
            }
            c.coeff.push(coef);
            c.t_ptr.push(c.a_idx.len() as u32);
        }
        c.g_ptr.push(c.coeff.len() as u32);
        let q = match by_kind.iter().find(|e| e.0 == g.sel) {
            Some(e) => e.1,
            None => {
                let q = match sel(g.sel) {
                    None => KC2_NONE,
                    Some(s) => {
                        let id = s.kc2_id();
                        match c.sels.iter().position(|u| u.id == id) {
                            Some(i) => i as u32,
                            None => {
                                c.sels.push(CsrSel { kind: g.sel, sel: s, id });
                                c.sels.len() as u32 - 1
                            }
                        }
                    }
                };
                by_kind.push((g.sel, q));
                q
            }
        };
        c.gate_sel.push(q);
    }
    c
}

/// [`csr_of`] with 1 selector per gate (`None`: every row); `kind` is `All`.
pub fn csr_with_sels(gates: &[GateSpec], nf: usize, k: usize, sels: &[Option<Selector>]) -> Result<OptLeanCsr, String> {
    if sels.len() != gates.len() {
        return Err(format!("{NAME_OL_BUILD}: {} selectors for {} gates", sels.len(), gates.len()));
    }
    let mut c = csr_of(gates, nf, k, &|_| None);
    for (g, s) in sels.iter().enumerate() {
        let Some(s) = s else { continue };
        let id = s.kc2_id();
        let q = match c.sels.iter().position(|u| u.id == id) {
            Some(i) => i,
            None => {
                c.sels.push(CsrSel { kind: GateSel::All, sel: s.clone(), id });
                c.sels.len() - 1
            }
        };
        c.gate_sel[g] = q as u32;
    }
    Ok(c)
}

impl OptLeanCsr {
    pub fn ngates(&self) -> usize {
        self.gate_sel.len()
    }

    pub fn nmono(&self) -> usize {
        self.coeff.len()
    }

    pub fn nfac(&self) -> usize {
        self.a_idx.len()
    }

    pub fn coeff_canon(&self) -> Vec<u64> {
        self.coeff.iter().map(|&c| canon(c)).collect()
    }

    /// The arkworks Montgomery limbs of the coefficients.
    pub fn coeff_mont(&self) -> Vec<u64> {
        self.coeff.iter().map(|c| c.0 .0[0]).collect()
    }

    /// `mono_coef` of the GPU statement: 3 canonical `E` coordinates each.
    pub fn mono_coef_e3(&self) -> Vec<u64> {
        self.coeff.iter().flat_map(|&c| [canon(c), 0, 0]).collect()
    }

    pub fn fac_atom_u32(&self) -> Vec<u32> {
        self.a_idx.iter().map(|&a| u32::from(a)).collect()
    }

    pub fn fac_exp_u32(&self) -> Vec<u32> {
        self.a_exp.iter().map(|&e| u32::from(e)).collect()
    }

    /// The canonical row values of selector `q` (0 or 1), `2^k` of them.
    pub fn sel_canon(&self, q: usize) -> Vec<u64> {
        self.sels[q].sel.values(self.k).iter().map(|v| canon(v.coords()[0])).collect()
    }

    /// The `kc2` ids of the selectors, in `gate_sel` index order.
    pub fn sel_ids(&self) -> Vec<[u8; 32]> {
        self.sels.iter().map(|s| s.id).collect()
    }

    /// The CSR checks and statement limits of the `kc2` prover.
    pub fn check_gpu_limits(&self) -> Result<(), String> {
        let (ng, nm, nfa) = (self.ngates(), self.nmono(), self.nfac());
        let ptr_ok = |p: &[u32], n: usize, end: usize| {
            p.len() == n + 1 && p[0] == 0 && p[n] as usize == end && p.windows(2).all(|w| w[0] <= w[1])
        };
        let sizes = self.nf <= KC2_NF_MAX
            && ng <= KC2_G_MAX
            && nm <= KC2_M_MAX
            && nfa <= KC2_F_MAX
            && self.sels.len() <= KC2_S_MAX
            && self.a_exp.len() == nfa
            && ptr_ok(&self.g_ptr, ng, nm)
            && ptr_ok(&self.t_ptr, nm, nfa);
        if !sizes {
            return Err(format!("{NAME_OL_BUILD}: CSR sizes (nf {}, g {ng}, m {nm}, f {nfa})", self.nf));
        }
        for g in 0..ng {
            let (m0, m1) = (self.g_ptr[g] as usize, self.g_ptr[g + 1] as usize);
            let sel_ok = self.gate_sel[g] == KC2_NONE || (self.gate_sel[g] as usize) < self.sels.len();
            if m1 == m0 || !sel_ok {
                return Err(format!("{NAME_OL_BUILD}: CSR gate {g}"));
            }
            for m in m0..m1 {
                let (f0, f1) = (self.t_ptr[m] as usize, self.t_ptr[m + 1] as usize);
                let atoms = &self.a_idx[f0..f1];
                let distinct = atoms.iter().enumerate().all(|(i, a)| !atoms[..i].contains(a));
                let exps = self.a_exp[f0..f1].iter().all(|&e| (1..=4).contains(&e));
                let deg: u32 = self.a_exp[f0..f1].iter().map(|&e| u32::from(e)).sum();
                let inside = atoms.iter().all(|&a| usize::from(a) < self.nf);
                if f1 - f0 > KC2_FAC_PER_MONO || !distinct || !exps || deg > 4 || !inside {
                    return Err(format!("{NAME_OL_BUILD}: CSR monomial {m}"));
                }
            }
        }
        Ok(())
    }
}

/// Gate `g` of the CSR at the atom values of 1 row (no selector).
pub fn eval_csr_gate_at_row(csr: &OptLeanCsr, g: usize, atom: &dyn Fn(usize) -> B) -> B {
    let (m0, m1) = (csr.g_ptr[g] as usize, csr.g_ptr[g + 1] as usize);
    (m0..m1).fold(B::zero(), |s, m| {
        let (f0, f1) = (csr.t_ptr[m] as usize, csr.t_ptr[m + 1] as usize);
        let t = (f0..f1).fold(csr.coeff[m], |acc, f| acc * atom(usize::from(csr.a_idx[f])).pow([u64::from(csr.a_exp[f])]));
        s + t
    })
}

// ---- The chunk-16 gain tie (MR14)

/// The gain tie: on the rows of `gain`, MR14 holds the FP32 dyadic value
/// `(-1)^s M 2^(E - 150)` of the input `w` (cells of UnpW), not its A11 cast.
#[derive(Clone, Debug)]
pub struct GainDyadicSpec {
    pub gain: RowSet,
    /// The columns `gsm` and `gpe`.
    pub atoms: Vec<AtomSpec>,
    /// `gsm - (1 - 2 s)(f + 2^23 h)` on every row; `field - gsm gpe` on gain rows.
    pub gates: Vec<GateSpec>,
    /// `Tuple(Pow2E)`: key `E = e + 1 - h`, value `gpe`.
    pub lookups: Vec<RgLookupSpec>,
}

/// The gain tie of 1 chunk of `2^k` rows; its columns at `home` and
/// `home + 2^k`. `gain` must hold both values.
pub fn build_gain_dyadic_spec(k: usize, gain: RowSet, home: AtomHome) -> Result<GainDyadicSpec, String> {
    if !(2..=ZC_MAX_VARS).contains(&k) || !gain.mixed(k) {
        return Err(format!("{NAME_OL_MODE}: a gain set holds 2^k rows of both values"));
    }
    let (s, e, f, h) = (Px::atom(UNPW_S), Px::atom(UNPW_E), Px::atom(UNPW_F), Px::atom(UNPW_H));
    let (sm, pe) = (Px::atom(GAIN_SM_ATOM), Px::atom(GAIN_PE_ATOM));
    let mut b = Build::default();
    b.gate(LeanOp::Gain, GateFam::Decode, &sm - (one() - kk(2) * &s) * (&f + pw(23) * &h));
    b.gate(LeanOp::Gain, GateFam::Link, Px::atom(bridge_atom(BR_W8_FIELD)) - &sm * &pe);
    b.look(LeanOp::Gain, RgKind::Tuple(RgTag::Pow2E), &e + one() - &h, [pe, Px::zero(), Px::zero()]);
    if let Some(why) = b.err {
        return Err(why);
    }
    b.gates[1].sel = GateSel::Gain;
    let atoms = (0..N_GAIN_CELLS as u64).map(|j| AtomSpec::column(home.oracle, home.offset + (j << k), k)).collect();
    Ok(GainDyadicSpec { gain, atoms, gates: b.gates, lookups: b.looks })
}

/// The gain cells `[gsm, gpe]` of the input word `w` (canonical).
pub fn gain_cells(w: u32) -> [u64; 2] {
    let e = exp_of(w);
    let m = u64::from(w & 0x7F_FFFF) + (u64::from(e != 0) << 23);
    let sm = if w >> 31 == 1 { -B::from(m) } else { B::from(m) };
    [canon(sm), canon(p2(e.max(1) as i32 - 150))]
}

/// The dyadic field value `(-1)^s M 2^(E - 150) mod p` of `w`.
pub fn gain_field(w: u32) -> u64 {
    let [sm, pe] = gain_cells(w);
    canon(B::from(sm) * B::from(pe))
}

// ---- The O_tail checks

/// The domain of the O_tail scalars: `c_e in [1, 127]`, `c_f < 2^23`, `c_e =
/// 127 => c_f = 0` (so `c` is a normal in (0, 1]) and `s_T in [-9, 126]`.
/// Atoms `c_e c_f s_T top inv`; 5 range leaves, then 4 gates.
#[derive(Clone, Debug)]
pub struct OtailChecks {
    pub atoms: Vec<AtomSpec>,
    pub gates: Vec<GateSpec>,
    pub lookups: Vec<RgLookupSpec>,
    pub order: Vec<CheckItem>,
}

/// The O_tail checks with every atom a scalar at its `home`.
pub fn build_otail_atom_checks(home: &[AtomHome; N_OTAIL_ATOMS]) -> OtailChecks {
    otail_checks_on(home.iter().map(|h| AtomSpec::scalar(h.oracle, h.offset)).collect())
}

fn otail_checks_on(atoms: Vec<AtomSpec>) -> OtailChecks {
    use GateFam::*;
    let a = |i: usize| Px::atom(i);
    let (ce, cf, st, top, inv) = (a(OT_CE), a(OT_CF), a(OT_ST), a(OT_TOP), a(OT_INV));
    let o = one();
    let top_gap = kk(127) - &ce;
    let mut b = Build::default();
    b.look(LeanOp::OTail, RgKind::Range(7), &ce - &o, z3());
    b.look(LeanOp::OTail, RgKind::Range(7), top_gap.clone(), z3());
    b.look(LeanOp::OTail, RgKind::Range(23), cf.clone(), z3());
    b.look(LeanOp::OTail, RgKind::Range(8), &st - kk(ST_MIN), z3());
    b.look(LeanOp::OTail, RgKind::Range(8), kk(ST_MAX) - &st, z3());
    b.gate(LeanOp::OTail, Domain, &top_gap * &inv - (&o - &top));
    b.gate(LeanOp::OTail, Domain, &top_gap * &top);
    b.gate(LeanOp::OTail, Bool, &top * (&o - &top));
    b.gate(LeanOp::OTail, Domain, &top * &cf);
    OtailChecks { atoms, gates: b.gates, lookups: b.looks, order: b.order }
}

/// The helper scalars `[top, inv]` of a canonical `c_e`.
pub fn otail_helpers(c_e: u64) -> Result<[u64; 2], String> {
    if c_e >= GL_P {
        return Err(format!("{NAME_OL_OTAIL}: c_e = {c_e:#x} not canonical"));
    }
    let gap = B::from(127u64) - B::from(c_e);
    Ok([u64::from(gap.is_zero()), gap.inverse().map_or(0, canon)])
}

impl OtailChecks {
    /// The checks on the record homes of `place`: `c_e`, `c_f` its scalars,
    /// `s_T` its top slice of `st_top_bits`; `top`, `inv` scalars at `helpers`.
    pub fn for_placement(place: &OptLeanPlacement, helpers: [AtomHome; 2]) -> OtailChecks {
        let mut atoms = vec![place.scalar_spec(SC_CE), place.scalar_spec(SC_CF), place.scalar_spec(SC_ST)];
        atoms.extend(helpers.iter().map(|h| AtomSpec::scalar(h.oracle, h.offset)));
        otail_checks_on(atoms)
    }

    /// Whether the `c_e`, `c_f`, `s_T` atoms are the record homes of `place`.
    pub fn tied_to(&self, place: &OptLeanPlacement) -> Result<(), String> {
        for (ot, sc) in [(OT_CE, SC_CE), (OT_CF, SC_CF), (OT_ST, SC_ST)] {
            if self.atoms.get(ot) != Some(&place.scalar_spec(sc)) {
                return Err(format!("{NAME_OL_TIE}: atom {ot} {:?}", self.atoms.get(ot)));
            }
        }
        Ok(())
    }

    /// Leaves then gates on the scalar values `v` (in atom order).
    pub fn check(&self, v: &[B]) -> Result<usize, RowRefusal> {
        run_checks(&self.gates, &self.lookups, &self.order, &|_| true, false, &|a| v[a])
    }

    /// [`Self::check`] with gate `i` in force only where `live(i)`.
    pub fn check_live(&self, v: &[B], live: &dyn Fn(usize) -> bool) -> Result<usize, RowRefusal> {
        let mut n = 0;
        for &item in &self.order {
            if matches!(item, CheckItem::Gate(i) if !live(i)) {
                continue;
            }
            run_checks(&self.gates, &self.lookups, &[item], &|_| true, false, &|a| v[a])?;
            n += 1;
        }
        Ok(n)
    }

    pub fn zc_gates(&self) -> Vec<Gate> {
        self.gates.iter().map(|g| Gate { terms: g.poly.monos(), sel: None }).collect()
    }

    /// The `deg5_zc` statement of the gates over `2^k` rows of the atoms.
    pub fn statement(&self, mask_oracle: u32, mask_base: u64, k: usize, plan: MaskPlan) -> Result<ZcStatement, String> {
        ZcStatement::with_atoms(mask_oracle, mask_base, k, self.atoms.clone(), self.zc_gates(), plan)
    }

    pub fn csr(&self) -> OptLeanCsr {
        csr_of(&self.gates, self.atoms.len(), 0, &|_| None)
    }
}

/// The O_tail domain of `(c_e, c_f, s_T)` (canonical cells) by [`OtailChecks`].
pub fn otail_domain_ok(c_e: u64, c_f: u64, s_t: u64) -> Result<(), String> {
    if let Some(x) = [c_e, c_f, s_t].into_iter().find(|&x| x >= GL_P) {
        return Err(format!("{NAME_OL_OTAIL}: cell {x:#x} not canonical"));
    }
    let home = [AtomHome { oracle: 0, offset: 0 }; N_OTAIL_ATOMS];
    let [top, inv] = otail_helpers(c_e)?;
    let v = [c_e, c_f, s_t, top, inv].map(B::from);
    build_otail_atom_checks(&home).check(&v).map(|_| ()).map_err(|r| format!("{NAME_OL_OTAIL}: {r:?}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fasr_next::fs::{Blake3Chain, FsChain, Tag};
    use crate::tv::SplitMix;
    use crate::tv::deg5_zc::prover::{NAME_ZC_CLOSE, OpenedAll, ZcMasks, check_closings, oracle_cell_map, prove_deg5_zc};
    use crate::tv::deg5_zc::{KC2_MAGIC, KC2_NO_SEL, ZcBind, ZcProof, resolve_plan, verify_deg5_zc};
    use crate::tv::fp32_rne_ref::{self as r, AdamHyper, ONE};
    use crate::tv::opt_lean_ref::{self as lr, LeanCtx, LeanParamRecord, ParamIn, StepIn};
    use crate::tv::bwd_e4m3_ref as bwd;
    use crate::tv::gl;
    use crate::tv::recast_a11_ref::{gain_fp32_to_field, gl_to_mont, recast_fp32_bits};
    use ark_ff::UniformRand;
    use ark_std::rand::{SeedableRng, rngs::StdRng};
    use std::collections::BTreeSet;
    use std::sync::OnceLock;
    use std::time::Instant;

    const K: usize = 6;
    const ROWS: usize = 1 << K;
    const DATA: u32 = 0x8FFF;
    const MASK: u32 = 15;
    const OTAIL: u32 = 0x8FFE;
    const ROOT: Tag = Tag::new(b"tv/olg_test_root");
    const RECIPE: (f32, f32, f32, f32, f32) = (3e-4, 0.1, 0.9, 0.95, 1e-8);

    type Refusal = Option<(Option<usize>, String, usize, u64)>;

    fn hyper(t: u32, (lr_, wd, b1, b2, eps): (f32, f32, f32, f32, f32)) -> AdamHyper {
        r::adam_hyper(t, lr_.to_bits(), wd.to_bits(), b1.to_bits(), b2.to_bits(), eps.to_bits()).expect("hyper")
    }

    fn pubs_of(h: &AdamHyper) -> TvOptLeanPubs {
        TvOptLeanPubs::from_device_words(&h.words()).expect("8 words")
    }

    fn fb(x: f32) -> u32 {
        x.to_bits()
    }

    fn pin(w: u32, m: u32, v: u32, g: u32) -> ParamIn {
        ParamIn { w, m, v, g, dmask: false }
    }

    fn rw(r: &mut SplitMix, elo: u32, ehi: u32, signed: bool) -> u32 {
        let e = elo + r.below(u64::from(ehi - elo + 1)) as u32;
        let s = if signed { r.below(2) as u32 } else { 0 };
        (s << 31) | (e << 23) | r.below(1 << 23) as u32
    }

    fn typical(r: &mut SplitMix) -> ParamIn {
        pin(rw(r, 105, 127, true), rw(r, 95, 118, true), rw(r, 70, 105, false), rw(r, 95, 118, true))
    }

    fn subnormal(w: u32) -> bool {
        exp_of(w) == 0 && w & 0x7F_FFFF != 0
    }

    /// `m` with `b1 m = -(omb1 (g c))` exactly: `m1 = 0` with `t1, t2 != 0`.
    fn cancel_m(p: &ParamIn, st: &StepIn) -> Option<u32> {
        let g1 = r::mul(p.g, st.c).ok()?;
        let t2 = r::mul(st.hyper.omb1, g1).ok()?;
        if t2 & 0x7FFF_FFFF == 0 {
            return None;
        }
        let want = t2 ^ 0x8000_0000;
        let m0 = r::div(want, st.hyper.b1).ok()?;
        (m0.saturating_sub(3)..=m0.saturating_add(3)).find(|&m| exp_of(m) != 255 && r::mul(st.hyper.b1, m) == Ok(want))
    }

    fn atoms_of(rec: &LeanParamRecord) -> Vec<u64> {
        let a = &rec.atoms;
        let mut v = rec.cells.clone();
        v.extend([a.w, a.m, a.v, a.g, a.w_next, a.m_next, a.v_next, a.g_sq, a.w8_code, a.w8_field, a.c, a.c_e, a.c_f, a.s_t]);
        v
    }

    fn set_atom(rec: &mut LeanParamRecord, j: usize, x: u64) {
        if j < N_CELLS {
            rec.cells[j] = x;
            return;
        }
        let a = &mut rec.atoms;
        let slot = match j - N_CELLS {
            0 => &mut a.w,
            1 => &mut a.m,
            2 => &mut a.v,
            3 => &mut a.g,
            4 => &mut a.w_next,
            5 => &mut a.m_next,
            6 => &mut a.v_next,
            7 => &mut a.g_sq,
            8 => &mut a.w8_code,
            9 => &mut a.w8_field,
            10 => &mut a.c,
            11 => &mut a.c_e,
            12 => &mut a.c_f,
            13 => &mut a.s_t,
            _ => panic!("atom {j} past the record"),
        };
        *slot = x;
    }

    /// 1 chunk of `2^K` packed records sharing the step words; `s_T` per
    /// tile of `2^(K - top_bits)` rows.
    struct Chunk {
        name: &'static str,
        st: StepIn,
        mode: DecayMode,
        gain: Option<RowSet>,
        top_bits: u32,
        tile_st: Vec<i32>,
        ps: Vec<ParamIn>,
        recs: Vec<LeanParamRecord>,
    }

    impl Chunk {
        fn new(name: &'static str, st: StepIn, mode: DecayMode, gain: Option<RowSet>) -> Chunk {
            Chunk { name, st, mode, gain, top_bits: 0, tile_st: vec![st.s_t], ps: Vec::new(), recs: Vec::new() }
        }
        fn tiled(self, top_bits: u32, tile_st: Vec<i32>) -> Chunk {
            assert_eq!(tile_st.len(), 1 << top_bits);
            Chunk { top_bits, tile_st, ..self }
        }
        fn st_of(&self, x: usize) -> StepIn {
            StepIn { s_t: self.tile_st[x >> (K - self.top_bits as usize)], ..self.st }
        }
        fn dm(&self, x: usize) -> bool {
            match &self.mode {
                DecayMode::UniformDecay(b) => *b,
                DecayMode::MixedDecay(t) => t.contains(x),
            }
        }
        fn is_gain(&self, x: usize) -> bool {
            self.gain.as_ref().is_some_and(|g| g.contains(x))
        }
        fn try_push(&mut self, mut p: ParamIn) -> bool {
            if self.ps.len() == ROWS {
                return false;
            }
            p.dmask = self.dm(self.ps.len());
            match lr::pack_param_record(&p, &self.st_of(self.ps.len())) {
                Ok(rec) => {
                    self.ps.push(p);
                    self.recs.push(rec);
                    true
                }
                Err(_) => false,
            }
        }
        fn must(&mut self, p: ParamIn) {
            let x = self.ps.len();
            assert!(self.try_push(p), "{}: row {x} packs", self.name);
        }
        fn fill(&mut self, r: &mut SplitMix) {
            while self.ps.len() < ROWS {
                let p = typical(r);
                self.try_push(p);
            }
        }
        fn ctx(&self, x: usize) -> LeanCtx {
            LeanCtx { hyper: self.st.hyper, dmask: self.ps[x].dmask }
        }
        fn circuit(&self) -> OptLeanCircuit {
            let place = OptLeanPlacement::stand_in_tiled(K, DATA, MASK, self.top_bits);
            let mut c = build_opt_lean_circuit(&pubs_of(&self.st.hyper), &self.mode, K, &place).expect("build");
            if let Some(g) = &self.gain {
                let spec = build_gain_dyadic_spec(K, g.clone(), OptLeanPlacement::stand_in_gain_home(K, DATA)).expect("gain spec");
                c.attach_gain(spec).expect("attach gain");
            }
            c
        }
        /// The atoms of row `x`: MR14 holds the gain value on gain rows.
        fn row(&self, circ: &OptLeanCircuit, x: usize) -> Vec<u64> {
            let mut v = atoms_of(&self.recs[x]);
            if circ.gain.is_some() {
                if self.is_gain(x) {
                    v[bridge_atom(BR_W8_FIELD)] = gain_field(self.ps[x].w);
                }
                v.extend(gain_cells(self.ps[x].w));
            }
            v
        }
        /// The cells of each atom: 1 per tile of `2^(K - log_size)` rows.
        fn columns(&self, circ: &OptLeanCircuit) -> Vec<Vec<B>> {
            let rows: Vec<Vec<u64>> = (0..ROWS).map(|x| self.row(circ, x)).collect();
            (0..circ.nf())
                .map(|a| {
                    let s = circ.atoms[a];
                    let same = rows.iter().enumerate().all(|(x, r)| r[a] == rows[s.cell_of(K, x) << (K - s.log_size as usize)][a]);
                    assert!(same, "{}: atom {a} differs inside a tile", self.name);
                    (0..1usize << s.log_size).map(|c| B::from(rows[c << (K - s.log_size as usize)][a])).collect()
                })
                .collect()
        }
    }

    /// Unclipped, undecayed, `s_T = 0`: the M1 left shifts 1..=23, zeros,
    /// subnormals and the A11 saturation edges (448 and up).
    fn chunk_u0() -> Chunk {
        let st = StepIn { hyper: hyper(3, (1e-2, 0.0, 0.5, 0.999, 1e-6)), c: ONE, s_t: 0 };
        let mut ch = Chunk::new("u0 UniformDecay(false) c=1 sT=0", st, DecayMode::UniformDecay(false), None);
        for k in 1..=23 {
            ch.must(pin(fb(0.75), ONE | 1 << (23 - k), fb(1e-6), 0xBF80_0000));
        }
        ch.must(pin(0, 0, 0, 0));
        ch.must(pin(0x8000_0000, 0x8000_0000, 0, 0x8000_0000));
        ch.must(pin(1, 0x8000_0003, 2, 0x8000_0005));
        ch.must(pin(fb(0.75), fb(1e-3), fb(1e-6), 0x0000_1234));
        ch.must(pin(fb(0.75), 0x8000_0042, fb(1e-6), fb(1e-4)));
        ch.must(pin(fb(0.75), 0, 0x42, fb(1e-4)));
        for w in [448.0f32, -448.0, 449.0, -464.0, 480.0, 1e6, -1e6, 447.0, 432.0] {
            ch.must(pin(fb(w), fb(1e-3), fb(1e-6), fb(2.5e-3)));
        }
        ch.fill(&mut SplitMix(0x0E57_C201));
        ch
    }

    /// Clipped (`c = 0.5`), decayed, `s_T = 3`: zero gradients, `m1 = 0`,
    /// exact `m1` cancellation (`zN = 1`), saturation at 56 and up.
    fn chunk_u1() -> Chunk {
        let st = StepIn { hyper: hyper(1, RECIPE), c: fb(0.5), s_t: 3 };
        let mut ch = Chunk::new("u1 UniformDecay(true) c=0.5 sT=3", st, DecayMode::UniformDecay(true), None);
        ch.must(pin(fb(0.75), fb(1e-3), fb(1e-6), 0));
        ch.must(pin(fb(-0.5), fb(-2e-3), fb(1e-5), 0x8000_0000));
        ch.must(pin(fb(0.75), 0, fb(1e-6), 0));
        ch.must(pin(fb(0.25), 0, 0, 0));
        let mut cancels = 0;
        for g in [2.5e-3f32, -1.75e-2, 3.0e-4, 0.125, -7.5e-5, 1e-2, -0.3, 6.1e-3] {
            let mut p = pin(fb(0.75), 0, fb(1e-6), fb(g));
            if let Some(m) = cancel_m(&p, &st) {
                p.m = m;
                cancels += usize::from(ch.try_push(p));
            }
        }
        assert!(cancels >= 2, "u1: {cancels} cancellation rows");
        for w in [56.0f32, -56.0, 60.0, -1e3, 55.0] {
            ch.must(pin(fb(w), fb(1e-3), fb(1e-6), fb(2.5e-3)));
        }
        ch.must(pin(7, 0x8000_0001, 3, 0x8000_0009));
        ch.must(pin(fb(0.75), fb(1e-3), fb(1e-6), 0x0000_0101));
        ch.fill(&mut SplitMix(0x0E57_C202));
        ch
    }

    /// Chunk 16: clipped (`c < 1`), `s_T = -9`, decay on even rows, gains on
    /// rows `4 i + 1`, saturation at `448 2^9` and up.
    fn chunk_mx() -> Chunk {
        let st = StepIn { hyper: hyper(2, RECIPE), c: 0x3F7F_FFFF, s_t: -9 };
        let dm = RowSet::Table((0..ROWS).map(|x| x % 2 == 0).collect());
        let gain = RowSet::Table((0..ROWS).map(|x| x % 4 == 1).collect());
        let mut ch = Chunk::new("mx MixedDecay+gain c<1 sT=-9", st, DecayMode::MixedDecay(dm), Some(gain));
        let gains = [1.0f32, 0.875, 1.0625, -0.25, 0.0, -0.0, 3.5, 0.999, 1.5e-3, 1e-30, 2.0, -1.0, 0.5, 1.25, 0.0625, 7.0];
        let heavy = [fb(229_376.0), fb(-229_376.0), fb(300_000.0), 0, 0x8000_0000, 0x0001_16C2, fb(-1.5)];
        let mut r = SplitMix(0x0E57_C203);
        let (mut gi, mut hi) = (0, 0);
        while ch.ps.len() < ROWS {
            let x = ch.ps.len();
            let mut p = typical(&mut r);
            if ch.is_gain(x) {
                p.w = if gi == 3 { 0x0000_0005 } else { fb(gains[gi % gains.len()]) };
                gi += usize::from(ch.try_push(p));
            } else if x % 4 == 0 && hi < heavy.len() {
                p.w = heavy[hi];
                hi += usize::from(ch.try_push(p));
            } else {
                ch.try_push(p);
            }
        }
        ch
    }

    /// Chunk 16 in miniature: decayed K/V rows `[0, 32)` in 2 tiles of `s_T`
    /// 5 and -3, gains on `[32, 40)`, zero padding on `[40, 64)`; the gain and
    /// padding tiles hold the dummy `s_T = 0`. Interval selectors throughout.
    fn chunk_c16() -> Chunk {
        let st = StepIn { hyper: hyper(2, RECIPE), c: fb(0.5), s_t: 0 };
        let mode = DecayMode::MixedDecay(RowSet::Interval { lo: 0, hi: 32 });
        let gain = RowSet::Interval { lo: 32, hi: 40 };
        let mut ch = Chunk::new("c16 intervals, s_T 5 -3 0 0", st, mode, Some(gain)).tiled(2, vec![5, -3, 0, 0]);
        let gains = [1.0f32, 0.875, -0.25, 0.0, 3.5, 1.5e-3, 2.0, 0.5];
        let mut r = SplitMix(0x0E57_C206);
        while ch.ps.len() < ROWS {
            let x = ch.ps.len();
            let mut p = typical(&mut r);
            if ch.is_gain(x) {
                p.w = fb(gains[x - 32]);
                ch.try_push(p);
            } else if x >= 40 {
                ch.must(pin(0, 0, 0, 0));
            } else {
                ch.try_push(p);
            }
        }
        ch
    }

    /// 4 tiles of 16 rows at `s_T` -9, 3, 57, 126, every `w 2^s_T` at or above
    /// the E4M3 normal floor, so the A11 core of each row reads its tile's scale.
    fn chunk_tiles() -> Chunk {
        let tiles = vec![-9, 3, 57, 126];
        let st = StepIn { hyper: hyper(4, RECIPE), c: ONE, s_t: 0 };
        let mut ch = Chunk::new("tiles UniformDecay(true), s_T -9 3 57 126", st, DecayMode::UniformDecay(true), None);
        ch = ch.tiled(2, tiles.clone());
        let mut r = SplitMix(0x0E57_C207);
        let mut tries = 0;
        while ch.ps.len() < ROWS {
            tries += 1;
            assert!(tries < 100_000, "tiles: rows do not pack");
            let s = tiles[ch.ps.len() >> (K - 2)];
            let mut p = typical(&mut r);
            p.w = rw(&mut r, (121 - s).clamp(1, 254) as u32, (135 - s).clamp(1, 254) as u32, true);
            ch.try_push(p);
        }
        ch
    }

    fn chunks() -> Vec<Chunk> {
        vec![chunk_u0(), chunk_u1(), chunk_mx(), chunk_c16(), chunk_tiles()]
    }

    fn refusal_of(e: &lr::LeanRefusal) -> Refusal {
        Some((e.op.map(|o| o as usize), format!("{:?}", e.site), e.index, e.value))
    }

    fn ref_first(rec: &LeanParamRecord, ctx: &LeanCtx) -> Refusal {
        lr::check_param_record_constraints(rec, ctx).err().and_then(|e| refusal_of(&e))
    }

    /// The compiled checks on row `x`: the O_tail domain, then the record.
    fn predict(circ: &OptLeanCircuit, x: usize, v: &[u64]) -> Refusal {
        let s = |i: usize| v[circ.form.scalar_atom(i)];
        if otail_domain_ok(s(SC_CE), s(SC_CF), s(SC_ST)).is_err() {
            return Some((None, "AtomDomain".into(), 0, 0));
        }
        let e = circ.check_row(x, &|a| B::from(v[a])).err()?;
        Some((Some(e.op as usize), format!("{:?}", e.site), usize::from(e.ref_index), e.value))
    }

    fn chain(root: &[u8; 32]) -> Blake3Chain {
        let mut ch = Blake3Chain::new(b"tv-opt-lean-gates-test", 7, <E as ChallengeField>::FIELD_ID, &[0u8; 32]);
        ch.absorb(ROOT, root);
        ch
    }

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

    /// The honest prover on `cols` (a forged witness for the controls).
    fn prove(st: &ZcStatement, cols: &[Vec<B>], seed: u64) -> (Vec<(u32, Vec<B>)>, ZcProof) {
        prove_edit(st, cols, seed, |_| {})
    }

    /// [`prove`] with the committed cells changed by `edit` before the root.
    fn prove_edit(
        st: &ZcStatement,
        cols: &[Vec<B>],
        seed: u64,
        edit: impl FnOnce(&mut Vec<(u32, Vec<B>)>),
    ) -> (Vec<(u32, Vec<B>)>, ZcProof) {
        let plan = st.resolve().expect("plan");
        let mut rng = StdRng::seed_from_u64(seed);
        let masks = ZcMasks::from_fn(&plan, st.nf, || B::rand(&mut rng)).expect("masks");
        let mut cells = oracle_cell_map(st, cols, &masks).expect("cells");
        edit(&mut cells);
        let pf = prove_deg5_zc(&mut chain(&root_of_map(&cells)), st, cols, &masks).expect("prove");
        (cells, pf)
    }

    fn set_cell(m: &mut [(u32, Vec<B>)], oracle: u32, idx: u64, v: B) {
        m.iter_mut().find(|e| e.0 == oracle).unwrap().1[idx as usize] = v;
    }

    fn verdict(st: &ZcStatement, cells: &[(u32, Vec<B>)], pf: &ZcProof) -> Result<usize, String> {
        let out = verify_deg5_zc(&mut chain(&root_of_map(cells)), st, pf).map_err(|e| format!("verifier: {}", e.why))?;
        check_closings(&OpenedAll { oracles: cells }, &out)
    }

    fn sig() -> String {
        format!("{NAME_ZC_CLOSE}: sigma")
    }

    fn reads_leaf(l: &RgLookupSpec, a: usize) -> bool {
        l.key.terms.iter().chain(l.vals.iter().flat_map(|v| v.terms.iter())).any(|t| usize::from(t.0) == a)
    }

    #[test]
    fn compiled_record_has_the_reference_shape_degree_and_fac_split() {
        assert_eq!((N_CELLS, N_LOOKUPS), (lr::CELLS_PER_PARAM, lr::LOOKUPS_PER_PARAM));
        let place = OptLeanPlacement::stand_in(K, DATA, MASK);
        let pubs = pubs_of(&hyper(1, RECIPE));
        let mixed = DecayMode::MixedDecay(RowSet::Table((0..ROWS).map(|x| x % 3 == 0).collect()));
        let modes = [DecayMode::UniformDecay(false), DecayMode::UniformDecay(true), mixed];
        let kinds: [(LeanOp, usize, usize, usize); N_OPS] = [
            (LeanOp::UnpW, 4, 4, 3),
            (LeanOp::UnpM, 4, 4, 3),
            (LeanOp::UnpV, 3, 3, 3),
            (LeanOp::UnpG, 4, 4, 3),
            (LeanOp::Sq, 19, 20, 10),
            (LeanOp::G1, 19, 20, 10),
            (LeanOp::W1, 19, 19, 10),
            (LeanOp::T1, 19, 19, 10),
            (LeanOp::T2, 19, 19, 10),
            (LeanOp::M1, 38, 35, 15),
            (LeanOp::Gg, 19, 19, 10),
            (LeanOp::T3, 19, 19, 10),
            (LeanOp::T4, 19, 19, 10),
            (LeanOp::V1, 27, 25, 13),
            (LeanOp::Sv, 19, 15, 9),
            (LeanOp::Dd, 13, 14, 5),
            (LeanOp::Den, 27, 24, 13),
            (LeanOp::U, 30, 27, 14),
            (LeanOp::T5, 19, 19, 10),
            (LeanOp::W2, 38, 35, 15),
            (LeanOp::A11, 24, 28, 8),
        ];
        for mode in &modes {
            let c = build_opt_lean_circuit(&pubs, mode, K, &place).expect("build");
            let extra = if matches!(mode, DecayMode::MixedDecay(_)) { N_FAC_GATES } else { 0 };
            assert_eq!((c.nf(), c.gates.len(), c.lookups.len()), (N_ATOMS, N_GATES + extra, N_LOOKUPS));
            assert_eq!(c.order.len(), N_GATES + extra + N_LOOKUPS);
            assert_eq!(c.max_secret_degree(), 2);
            let deg2 = c.gates.iter().filter(|g| g.poly.degree() == 2).count();
            let refs: Vec<u16> = c.gates.iter().map(|g| g.ref_index).collect();
            let mut want: Vec<u16> = (0..N_GATES as u16).collect();
            if extra > 0 {
                want.extend(c.fac_gates.iter().copied());
            }
            want.sort();
            let mut got = refs.clone();
            got.sort();
            assert_eq!(got, want, "every reference gate once, the fac gates twice when mixed");
            assert!(c.lookups.iter().enumerate().all(|(j, l)| usize::from(l.ref_index) == j));
            let fams: Vec<GateFam> = c.fac_gates.iter().map(|&i| c.gates.iter().find(|g| g.ref_index == i).unwrap().fam).collect();
            assert_eq!(fams, [GateFam::Split, GateFam::Norm, GateFam::Exp]);
            let fl = &c.lookups[usize::from(c.fac_lookups[0])];
            assert_eq!((fl.op, fl.kind), (LeanOp::W1, RgKind::Range(10)));
            assert_eq!(fl.key.dmask_coef.is_zero(), extra == 0);
            let mut at = 0;
            for (i, &(op, cells, gates, leaves)) in kinds.iter().enumerate() {
                assert_eq!(c.spans[i], (op, at, cells), "{op:?} span");
                at += cells;
                let ng = c.gates.iter().filter(|g| g.op == op).count();
                let fac = if op == LeanOp::W1 { extra } else { 0 };
                assert_eq!(ng, gates + fac, "{op:?} gates");
                assert_eq!(c.lookups.iter().filter(|l| l.op == op).count(), leaves, "{op:?} leaves");
            }
            assert_eq!(at, N_CELLS);
            for a in 0..N_ATOMS {
                let used = c.gates.iter().any(|g| g.poly.reads(a)) || c.lookups.iter().any(|l| reads_leaf(l, a));
                assert!(used, "atom {a} read by no gate or leaf");
            }
            let p = resolve_plan(K, c.nf(), &c.zc_gates(), MaskPlan::Last).expect("plan");
            assert_eq!(p.degs, vec![3, 3, 3, 3, 3, 5]);
            c.statement(MaskPlan::Last).expect("statement");
            let csr = c.csr();
            csr.check_gpu_limits().expect("kc2 limits");
            let widths: BTreeSet<u8> =
                c.lookups.iter().filter_map(|l| if let RgKind::Range(b) = l.kind { Some(b) } else { None }).collect();
            assert_eq!(widths, BTreeSet::from([2, 3, 7, 8, 10, 13, 22, 23, 24]));
            assert!(widths.iter().all(|b| RG_RANGE_WIDTHS.contains(b)), "every leaf width is a block of the shared table");
            println!(
                "OLG shape {mode:?}: nf {} gates {} (deg2 {deg2}) leaves {} csr monos {} facs {} sels {} degs {:?}",
                c.nf(),
                c.gates.len(),
                c.lookups.len(),
                csr.nmono(),
                csr.nfac(),
                csr.sels.len(),
                p.degs
            );
        }
    }

    #[test]
    fn honest_chunks_vanish_on_every_gate_and_csr_row_and_every_leaf_matches_the_reference() {
        let (mut binding, mut csr_evals, mut leaves) = (0usize, 0usize, 0usize);
        let mut lsh: BTreeSet<u64> = BTreeSet::new();
        let (mut zn, mut m1_zero, mut sub, mut sat448, mut sat, mut gain_rows) = (0, 0, 0, 0, 0, 0);
        let mut dmask_seen = BTreeSet::new();
        let mut clip_seen = BTreeSet::new();
        for ch in chunks() {
            let circ = ch.circuit();
            let csr = circ.csr();
            let (m1s, _) = circ.op_span(LeanOp::M1).unwrap();
            let (w2s, _) = circ.op_span(LeanOp::W2).unwrap();
            let (a11, _) = circ.op_span(LeanOp::A11).unwrap();
            clip_seen.insert(ch.st.c < ONE);
            for x in 0..ROWS {
                let v = ch.row(&circ, x);
                let at = |a: usize| B::from(v[a]);
                for (gi, g) in circ.gates.iter().enumerate() {
                    let gv = g.poly.eval(&at);
                    assert_eq!(gv, eval_csr_gate_at_row(&csr, gi, &at), "{} row {x} gate {gi}: csr", ch.name);
                    csr_evals += 1;
                    if circ.sel_on(g.sel, x) {
                        assert!(gv.is_zero(), "{} row {x} gate {gi} ({:?} {:?}) = {}", ch.name, g.op, g.fam, canon(gv));
                        binding += 1;
                    }
                }
                assert_eq!(circ.check_row(x, &at), Ok(circ.order.len()), "{} row {x}", ch.name);
                let want = lr::check_param_record_constraints(&ch.recs[x], &ch.ctx(x))
                    .unwrap_or_else(|e| panic!("{} row {x}: reference refused {e:?}", ch.name));
                let got = circ.row_leaves(x, &at);
                assert!(got.iter().all(|l| l.0), "{} row {x}: a leaf off its table", ch.name);
                let vals: Vec<u64> = got[..N_LOOKUPS].iter().map(|l| l.1).collect();
                assert_eq!(vals, want, "{} row {x}: leaf values", ch.name);
                leaves += N_LOOKUPS;
                let p = ch.ps[x];
                lsh.insert(v[m1s + 21]);
                zn += usize::from(v[m1s + 14] == 1 || v[w2s + 14] == 1);
                m1_zero += usize::from(ch.recs[x].atoms.m_next & 0x7FFF_FFFF == 0);
                sub += usize::from([p.w, p.m, p.v, p.g].into_iter().any(subnormal));
                sat += usize::from(v[a11 + 16] == 1);
                sat448 += usize::from(v[a11 + 16] == 1 && ch.st_of(x).s_t == 0 && (p.w == fb(448.0) || p.w == fb(-448.0)));
                gain_rows += usize::from(ch.is_gain(x));
                dmask_seen.insert(p.dmask);
            }
        }
        assert_eq!(binding, 3 * ROWS * N_GATES + 2 * ROWS * (N_GATES + 1), "mixed rows bind 391 + the gain decode");
        assert!((1..=23).all(|k| lsh.contains(&k)), "M1 left shifts {lsh:?}");
        assert!(zn >= 3 && m1_zero >= 3 && sub >= 4 && sat448 == 2 && sat >= 8 && gain_rows == 16 + 8);
        assert_eq!((dmask_seen.len(), clip_seen.len()), (2, 2));
        println!(
            "OLG honest: {binding} binding gate evals = 0, {csr_evals} CSR evals equal, {leaves} leaves equal the reference; \
             lsh {:?}, zN rows {zn}, m1=0 rows {m1_zero}, subnormal rows {sub}, saturated rows {sat} (448: {sat448}), gain rows {gain_rows}",
            (lsh.first(), lsh.last())
        );
    }

    #[test]
    fn perturbed_records_refuse_at_the_reference_site_and_value() {
        let mut r = SplitMix(0x0E57_C2FF);
        let (mut n, mut accepted, mut domain) = (0usize, 0usize, 0usize);
        let mut hit_g: BTreeSet<usize> = BTreeSet::new();
        let mut hit_l: BTreeSet<usize> = BTreeSet::new();
        let t0 = Instant::now();
        for ch in chunks() {
            let circ = ch.circuit();
            for x in 0..ROWS {
                if ch.is_gain(x) {
                    continue;
                }
                let base = ch.row(&circ, x);
                let ctx = ch.ctx(x);
                let mut probes: Vec<Vec<(usize, u64)>> = Vec::new();
                let add = |v: u64, d: u64| canon(B::from(v) + B::from(d));
                for j in 0..N_ATOMS {
                    let v = base[j];
                    probes.push(vec![(j, add(v, 1 + r.below(GL_P - 1)))]);
                    probes.push(vec![(j, add(v, 1))]);
                    if x % 4 == 0 {
                        probes.push(vec![(j, u64::from(v == 0))]);
                        probes.push(vec![(j, add(v, GL_P - 1))]);
                    }
                }
                if x % 8 == 0 {
                    for &(_, s, len) in &circ.spans {
                        for _ in 0..8 {
                            let (j1, j2) = (s + r.below(len as u64) as usize, s + r.below(len as u64) as usize);
                            probes.push(vec![(j1, add(base[j1], r.below(GL_P))), (j2, add(base[j2], r.below(GL_P)))]);
                            probes.push(vec![(j1, add(base[j1], 1)), (j2, add(base[j2], GL_P - 1))]);
                        }
                        probes.push((s..s + len).map(|j| (j, add(base[j], r.below(GL_P)))).collect());
                    }
                }
                for pr in probes {
                    let mut v = base.clone();
                    let mut rec = ch.recs[x].clone();
                    for &(j, val) in &pr {
                        v[j] = val;
                        set_atom(&mut rec, j, val);
                    }
                    let want = ref_first(&rec, &ctx);
                    let got = predict(&circ, x, &v);
                    assert_eq!(got, want, "{} row {x} probe {pr:?}", ch.name);
                    n += 1;
                    match &want {
                        None => accepted += 1,
                        Some((None, ..)) => domain += 1,
                        Some((Some(_), site, i, _)) if site.starts_with("Gate") => {
                            hit_g.insert(*i);
                        }
                        Some((Some(_), _, i, _)) => {
                            hit_l.insert(*i);
                        }
                    }
                }
            }
        }
        assert!(n > 150_000 && hit_g.len() > 0 && hit_l.len() > 0 && domain > 0);
        println!(
            "OLG perturb: {n} probes equal the reference (site, index, value); {accepted} accepted by both, {domain} AtomDomain; \
             first-refusal gates hit {}/{N_GATES}, leaves hit {}/{N_LOOKUPS}; {:.2} s",
            hit_g.len(),
            hit_l.len(),
            t0.elapsed().as_secs_f64()
        );
    }

    #[test]
    fn csr_equals_the_gate_specs_and_the_zc_gates_at_random_points() {
        let mut rng = StdRng::seed_from_u64(0x0E57_C204);
        let mut evals = 0usize;
        for ch in chunks() {
            let circ = ch.circuit();
            let csr = circ.csr();
            let zc = circ.zc_gates();
            csr.check_gpu_limits().expect("kc2 limits");
            assert_eq!((csr.ngates(), csr.nf), (circ.gates.len(), circ.nf()));
            for _ in 0..6 {
                let pt: Vec<B> = (0..circ.nf()).map(|_| B::rand(&mut rng)).collect();
                let pe: Vec<E> = pt.iter().map(|&b| lift(b)).collect();
                for (g, spec) in circ.gates.iter().enumerate() {
                    let v = spec.poly.eval(&|a| pt[a]);
                    assert_eq!(eval_csr_gate_at_row(&csr, g, &|a| pt[a]), v);
                    assert_eq!(zc[g].eval(&pe), lift(v));
                    assert_eq!(spec.poly.eval_ext(&|a| pe[a]), lift(v));
                    evals += 1;
                }
            }
            let canon_c = csr.coeff_canon();
            assert_eq!(csr.coeff_mont(), canon_c.iter().map(|&c| gl_to_mont(c)).collect::<Vec<_>>());
            assert!(canon_c.iter().zip(&csr.coeff).all(|(&c, &b)| B::from(c) == b && c < GL_P));
            assert_eq!(csr.mono_coef_e3().len(), 3 * csr.nmono());
            assert_eq!(csr.fac_atom_u32().len(), csr.nfac());
            for (q, cs) in csr.sels.iter().enumerate() {
                let want: Vec<u64> = (0..ROWS).map(|x| u64::from(circ.sel_on(cs.kind, x))).collect();
                assert_eq!(csr.sel_canon(q), want);
                assert_eq!((Some(&cs.sel), cs.id), (circ.selector(cs.kind).as_ref(), cs.sel.kc2_id()));
            }
            let none = circ.gates.iter().filter(|g| g.sel == GateSel::All).count();
            assert_eq!(csr.gate_sel.iter().filter(|&&s| s == KC2_NONE).count(), none);
            let want_sels = if ch.gain.is_some() { 4 } else { 0 };
            assert_eq!(csr.sels.len(), want_sels, "{}", ch.name);
            let (gsel, ids) = circ.statement(MaskPlan::Last).unwrap().kc2_selectors();
            assert_eq!((csr.gate_sel.iter().map(|&q| u64::from(q)).collect::<Vec<_>>(), csr.sel_ids()), (gsel, ids), "{}", ch.name);
        }
        let mut bad = chunk_u1().circuit().csr();
        bad.a_exp[0] = 5;
        assert!(bad.check_gpu_limits().is_err());
        let mut bad = chunk_u1().circuit().csr();
        bad.g_ptr.swap(1, 2);
        assert!(bad.check_gpu_limits().is_err());
        let mut bad = chunk_u1().circuit().csr();
        bad.nf = KC2_NF_MAX + 1;
        assert!(bad.check_gpu_limits().is_err());
        println!("OLG csr: {evals} random-point gate evals equal across GateSpec, CSR and deg5_zc Gate");
    }

    #[test]
    fn full_masked_zero_check_proves_and_verifies_every_chunk() {
        for (i, ch) in chunks().into_iter().enumerate() {
            let circ = ch.circuit();
            let st = circ.statement(MaskPlan::Last).expect("statement");
            assert_eq!(st.resolve().unwrap().degs, vec![3, 3, 3, 3, 3, 5]);
            let cols = ch.columns(&circ);
            let t0 = Instant::now();
            let (cells, pf) = prove(&st, &cols, 100 + i as u64);
            let tp = t0.elapsed().as_secs_f64();
            let t1 = Instant::now();
            assert_eq!(verdict(&st, &cells, &pf), Ok(1 + circ.nf()), "{}", ch.name);
            let tv = t1.elapsed().as_secs_f64();
            println!(
                "OLG prove/verify {}: nf {} gates {} PASS (prove {tp:.3} s, verify+closings {tv:.3} s, mutants profile)",
                ch.name,
                circ.nf(),
                circ.gates.len()
            );
        }
    }

    /// The output cells `s e f h` of a signed add (front `s` at 17, core `e f h` last).
    fn refit_add_s_out(v: &mut [u64], start: usize, word: u64) {
        let w = word as u32;
        let e = exp_of(w);
        v[start + 17] = u64::from(w >> 31);
        v[start + 18 + 17] = u64::from(e);
        v[start + 18 + 18] = u64::from(w & 0x7F_FFFF);
        v[start + 18 + 19] = u64::from(e != 0);
    }

    #[test]
    fn forgery_1_and_2_flipped_w_next_or_m_next_bits_are_refused_at_sigma() {
        let ch = chunk_u1();
        let circ = ch.circuit();
        let st = circ.statement(MaskPlan::Last).unwrap();
        let cols = ch.columns(&circ);
        let (cells, pf) = prove(&st, &cols, 1);
        assert_eq!(verdict(&st, &cells, &pf), Ok(1 + circ.nf()), "positive control");
        let mut refused = 0usize;
        for (name, br, op) in [("w_next", BR_W_NEXT, LeanOp::W2), ("m_next", BR_M_NEXT, LeanOp::M1)] {
            let a = bridge_atom(br);
            let link: Vec<usize> = (0..circ.gates.len())
                .filter(|&i| circ.gates[i].op == op && circ.gates[i].fam == GateFam::Link && circ.gates[i].poly.reads(a))
                .collect();
            assert_eq!(link.len(), 1);
            let flips: Vec<(usize, u32)> =
                (0..32).map(|b| (5, b)).chain([17, 40].into_iter().flat_map(|x| [0, 23, 31].map(|b| (x, b)))).collect();
            for (k, &(x, bit)) in flips.iter().enumerate() {
                let mut c2 = cols.clone();
                c2[a][x] = B::from(canon(c2[a][x]) ^ (1u64 << bit));
                let mut v = ch.row(&circ, x);
                v[a] = canon(c2[a][x]);
                let e = circ.check_row(x, &|i| B::from(v[i])).unwrap_err();
                assert_eq!((e.op, e.site), (op, RowSite::Gate(GateFam::Link)), "{name} bit {bit}");
                let (cells, pf) = prove(&st, &c2, 200 + k as u64);
                assert_eq!(verdict(&st, &cells, &pf), Err(sig()), "{name} row {x} bit {bit}");
                refused += 1;
            }
            let mut gates = circ.zc_gates();
            gates.remove(link[0]);
            let st_m =
                ZcStatement::with_atoms(MASK, circ.place.mask_base, K, circ.atoms.clone(), gates, MaskPlan::Last).unwrap();
            let mut c2 = cols.clone();
            c2[a][5] = B::from(canon(c2[a][5]) ^ 1);
            let (cells, pf) = prove(&st_m, &c2, 300);
            assert_eq!(verdict(&st_m, &cells, &pf), Ok(1 + circ.nf()), "{name}: the paired mutant without the link accepts");
            let (s0, _) = circ.op_span(op).unwrap();
            for (k, bit) in [0u32, 23, 31].into_iter().enumerate() {
                let x = 9;
                let mut v = ch.row(&circ, x);
                v[a] ^= 1u64 << bit;
                let word = v[a];
                refit_add_s_out(&mut v, s0, word);
                let e = circ.check_row(x, &|i| B::from(v[i])).unwrap_err();
                assert_eq!(e.op, op, "{name} refit bit {bit}");
                assert_ne!(e.site, RowSite::Gate(GateFam::Link), "{name} refit bit {bit}");
                let mut c2 = cols.clone();
                for (j, col) in c2.iter_mut().enumerate().take(N_ATOMS) {
                    if circ.atoms[j].log_size > 0 {
                        col[x] = B::from(v[j]);
                    }
                }
                let (cells, pf) = prove(&st, &c2, 400 + k as u64);
                assert_eq!(verdict(&st, &cells, &pf), Err(sig()), "{name} refit bit {bit}");
                refused += 1;
            }
        }
        assert_eq!(refused, 2 * (32 + 6 + 3));
        println!("OLG forgery 1+2: {refused} w_next/m_next forgeries refused at sigma; 2 paired mutants accept");
    }

    #[test]
    fn forgery_3_zero_times_zero_at_dpos_63_holds_every_gate_and_its_d49_leaf_refuses() {
        let ch = chunk_u1();
        assert_eq!(ch.ps[0].g, 0, "row 0 has g = 0");
        let circ = ch.circuit();
        let (s0, len) = circ.op_span(LeanOp::Sq).unwrap();
        assert_eq!(len, 19);
        let (q, g, rlo) = r::WRAP_FORGERY_00;
        let m24 = (1u64 << 24) - 1;
        let hfm1 = (1u64 << 62) - 1;
        let e = fi(-148 + 63 + 1);
        let inv = canon(B::from(rlo).inverse().unwrap());
        let sq = [
            63, hfm1, 1, 1, 1, (1 << 22) - 1, 1, g, rlo & m24, rlo >> 24, (hfm1 - rlo) & m24, 1, inv, 1, 0, 1, canon(e), 0,
            1,
        ];
        assert_eq!(q, 1 + 2 * ((1 << 22) - 1) + (1 << 23));
        let mut v = ch.row(&circ, 0);
        let mut rec = ch.recs[0].clone();
        for (i, &c) in sq.iter().enumerate() {
            v[s0 + i] = c;
            rec.cells[s0 + i] = c;
        }
        v[bridge_atom(BR_G_SQ)] = canon(e * p2(23));
        rec.atoms.g_sq = v[bridge_atom(BR_G_SQ)];
        let at = |a: usize| B::from(v[a]);
        let bad_gates = circ.gates.iter().filter(|g| circ.sel_on(g.sel, 0) && !g.poly.eval(&at).is_zero()).count();
        assert_eq!(bad_gates, 0, "every gate holds on the wrap witness");
        let st = circ.statement(MaskPlan::Last).unwrap();
        let mut cols = ch.columns(&circ);
        for (j, col) in cols.iter_mut().enumerate() {
            if circ.atoms[j].log_size > 0 {
                col[0] = B::from(v[j]);
            }
        }
        let (cells, pf) = prove(&st, &cols, 500);
        assert_eq!(verdict(&st, &cells, &pf), Ok(1 + circ.nf()), "the zero-check alone accepts: a leaf forgery");
        let e = circ.check_row(0, &at).unwrap_err();
        assert_eq!((e.op, e.site), (LeanOp::Sq, RowSite::Tuple(RgTag::D49)));
        assert_eq!(predict(&circ, 0, &v), ref_first(&rec, &ch.ctx(0)), "same first refusal as the reference");
        let fails: Vec<(LeanOp, RgKind)> =
            circ.lookups.iter().filter(|l| !l.check(&at, true).0).map(|l| (l.op, l.kind)).collect();
        assert!(fails.len() >= 3 && fails.iter().all(|f| f.0 == LeanOp::Sq), "{fails:?}");
        assert!(fails.contains(&(LeanOp::Sq, RgKind::QBound)));
        println!("OLG forgery 3: 0 gates off, zero-check ACCEPTS, RG refuses at Sq Tuple(D49); failing leaves {fails:?}");
    }

    #[test]
    fn forgery_4_and_the_otail_domain_refusals() {
        let home: [AtomHome; N_OTAIL_ATOMS] = std::array::from_fn(|i| AtomHome { oracle: OTAIL, offset: i as u64 });
        let ot = build_otail_atom_checks(&home);
        assert_eq!((ot.gates.len(), ot.lookups.len(), ot.order.len()), (4, 5, 9));
        assert!(ot.gates.iter().all(|g| g.poly.degree() == 2));
        ot.csr().check_gpu_limits().unwrap();
        let vals = |ce: u64, cf: u64, st: i64| {
            let [top, inv] = otail_helpers(ce).unwrap();
            [ce, cf, canon(fi(st)), top, inv].map(B::from)
        };
        for (ce, cf, st) in [(1, 0, -9), (127, 0, 126), (126, 0x7F_FFFF, 0), (100, 12_345, 3)] {
            assert_eq!(ot.check(&vals(ce, cf, st)), Ok(9), "honest ({ce}, {cf}, {st})");
        }
        let cases = [
            ("c_e = 0", 0, 0, 0, RowSite::Range(7), 0),
            ("c_e = 128", 128, 0, 0, RowSite::Range(7), 1),
            ("c_e = 127, c_f = 1", 127, 1, 0, RowSite::Gate(GateFam::Domain), 3),
            ("s_T = -10", 100, 0, -10, RowSite::Range(8), 3),
            ("s_T = 127", 100, 0, 127, RowSite::Range(8), 4),
        ];
        let base = chunk_u1();
        for &(name, ce, cf, st, site, idx) in &cases {
            let e = ot.check(&vals(ce, cf, st)).unwrap_err();
            assert_eq!((e.site, e.ref_index), (site, idx), "{name}");
            let mut rec = base.recs[0].clone();
            rec.atoms.c_e = ce;
            rec.atoms.c_f = cf;
            rec.atoms.s_t = canon(fi(st));
            let refused = lr::check_param_record_constraints(&rec, &base.ctx(0)).unwrap_err();
            assert_eq!(refused.site, lr::Site::AtomDomain, "{name}: reference");
        }
        let mut forged = vals(127, 1, 0);
        forged[OT_TOP] = B::zero();
        assert_eq!(ot.check(&forged).unwrap_err().site, RowSite::Gate(GateFam::Domain));
        let mutant = OtailChecks { order: ot.order.iter().copied().filter(|&i| i != CheckItem::Lookup(3)).collect(), ..ot.clone() };
        assert_eq!(mutant.check(&vals(100, 0, -10)), Ok(8), "paired mutant without the s_T + 9 leaf accepts");
        let zk = 2;
        let st = ot.statement(MASK, 0, zk, MaskPlan::Last).unwrap();
        assert_eq!(st.resolve().unwrap().degs, vec![3, 5]);
        let cols_of = |v: [B; N_OTAIL_ATOMS]| v.iter().map(|&b| vec![b]).collect::<Vec<_>>();
        let (cells, pf) = prove(&st, &cols_of(vals(100, 12_345, 3)), 600);
        assert_eq!(verdict(&st, &cells, &pf), Ok(1 + N_OTAIL_ATOMS), "honest O_tail gates");
        let (cells, pf) = prove(&st, &cols_of(vals(127, 1, 0)), 601);
        assert_eq!(verdict(&st, &cells, &pf), Err(sig()), "c_e = 127, c_f = 1");
        let (cells, pf) = prove(&st, &cols_of(forged), 602);
        assert_eq!(verdict(&st, &cells, &pf), Err(sig()), "c_e = 127, c_f = 1, top = 0");
        let (cells, pf) = prove(&st, &cols_of(vals(100, 0, -10)), 603);
        assert_eq!(verdict(&st, &cells, &pf), Ok(1 + N_OTAIL_ATOMS), "s_T = -10 is a leaf refusal, not a gate refusal");
        assert!(otail_domain_ok(100, 0, canon(fi(-10))).is_err() && otail_domain_ok(100, 0, canon(fi(-9))).is_ok());
        assert_eq!(otail_helpers(127), Ok([1, 0]));
        assert!(otail_helpers(GL_P + 127).unwrap_err().starts_with(NAME_OL_OTAIL));
        let mut guarded = 0;
        for (i, wide) in [(0usize, GL_P + 127), (1, GL_P + 127), (2, GL_P + 126)] {
            let mut cell = [100u64, 0, 3];
            cell[i] = wide - GL_P;
            assert_eq!(otail_domain_ok(cell[0], cell[1], cell[2]), Ok(()), "cell {i}: the reduced value is in the domain");
            cell[i] = wide;
            let e = otail_domain_ok(cell[0], cell[1], cell[2]).unwrap_err();
            assert!(e.starts_with(NAME_OL_OTAIL) && e.ends_with("not canonical"), "cell {i}: {e}");
            guarded += 1;
        }
        println!("OLG forgery 4 + O_tail: 5 domain refusals at the named leaf or gate, reference AtomDomain on each; {guarded} wide cells refused");
    }

    #[test]
    fn validate_pubs_matches_the_reference_public_domain() {
        let base = hyper(1, RECIPE);
        let ch = chunk_u1();
        let words = [
            0u32,
            1,
            0x0080_0000,
            ONE,
            0x3F7F_FFFF,
            0x3F80_0001,
            0x4B00_0000,
            0x4B80_0000,
            0xBF80_0000,
            0x7F80_0000,
            0x7FC0_0000,
            0x8000_0000,
            0x3E99_999A,
            0xC000_0000,
            0x0000_0123,
        ];
        let (mut n, mut refused) = (0usize, 0usize);
        for field in 0..8 {
            for &w in &words {
                let mut h = base;
                let slot = match field {
                    0 => &mut h.wdfac,
                    1 => &mut h.b1,
                    2 => &mut h.omb1,
                    3 => &mut h.b2,
                    4 => &mut h.omb2,
                    5 => &mut h.bc2s,
                    6 => &mut h.eps,
                    _ => &mut h.negstep,
                };
                *slot = w;
                let mine = validate_pubs(&pubs_of(&h));
                for dmask in [false, true] {
                    let got = lr::check_param_record_constraints(&ch.recs[0], &LeanCtx { hyper: h, dmask });
                    let pd = matches!(got, Err(e) if e.site == lr::Site::PublicDomain);
                    assert_eq!(mine.is_err(), pd, "field {field} word {w:#010x} dmask {dmask}");
                    n += 1;
                }
                if let Err(why) = mine {
                    refused += 1;
                    let place = OptLeanPlacement::stand_in(K, DATA, MASK);
                    let e = build_opt_lean_circuit(&pubs_of(&h), &DecayMode::UniformDecay(true), K, &place).unwrap_err();
                    assert_eq!(e, format!("{NAME_OL_PUBS}: {why}"));
                }
            }
        }
        assert!(refused > 20 && refused < n / 2);
        println!("OLG pubs: {n} (word, dmask) cases equal the reference PublicDomain verdict, {refused} words refused");
    }

    #[test]
    fn gain_tie_matches_the_recast_a11_gain_decode_and_refuses_a_wrong_gain() {
        let mut r = SplitMix(0x0E57_C205);
        let fixed = [0u32, 0x8000_0000, 1, 0x8000_0001, 0x007F_FFFF, 0x0080_0000, ONE, 0xBF80_0000, 0x7F7F_FFFF, 0xFF7F_FFFF];
        let gain_tab = RowSet::Table((0..ROWS).map(|x| x % 4 == 1).collect());
        let spec = build_gain_dyadic_spec(K, gain_tab, OptLeanPlacement::stand_in_gain_home(K, DATA)).unwrap();
        assert_eq!((spec.gates.len(), spec.lookups.len(), spec.atoms.len()), (2, 1, N_GAIN_CELLS));
        let field = bridge_atom(BR_W8_FIELD);
        let mut n = 0usize;
        let rand = (0..20_000).map(|_| {
            let x = r.next_u64() as u32;
            if exp_of(x) == 255 { x ^ 0x4000_0000 } else { x }
        });
        for w in fixed.into_iter().chain(rand) {
            let want = gain_fp32_to_field(w).unwrap();
            assert_eq!(gain_field(w), want.field_canon, "{w:#010x}");
            assert_eq!(gl_to_mont(gain_field(w)), want.field_mont);
            let mut v = vec![0u64; N_ATOMS + N_GAIN_CELLS];
            let e = exp_of(w);
            v[UNPW_S] = u64::from(w >> 31);
            v[UNPW_E] = u64::from(e);
            v[UNPW_F] = u64::from(w & 0x7F_FFFF);
            v[UNPW_H] = u64::from(e != 0);
            v[field] = gain_field(w);
            v[GAIN_SM_ATOM..].copy_from_slice(&gain_cells(w));
            let at = |a: usize| B::from(v[a]);
            assert!(spec.gates.iter().all(|g| g.poly.eval(&at).is_zero()), "{w:#010x}");
            assert_eq!(spec.lookups[0].check(&at, false), (true, u64::from(e.max(1))));
            let mut bad = v.clone();
            bad[field] = canon(B::from(bad[field]) + B::one());
            assert!(!spec.gates[1].poly.eval(&|a| B::from(bad[a])).is_zero());
            let mut bad = v.clone();
            bad[GAIN_PE_ATOM] = canon(B::from(bad[GAIN_PE_ATOM]) + B::from(bad[GAIN_PE_ATOM]));
            assert!(!spec.lookups[0].check(&|a| B::from(bad[a]), false).0);
            n += 1;
        }
        let ch = chunk_mx();
        let circ = ch.circuit();
        let st = circ.statement(MaskPlan::Last).unwrap();
        let cols = ch.columns(&circ);
        let (cells, pf) = prove(&st, &cols, 700);
        assert_eq!(verdict(&st, &cells, &pf), Ok(1 + circ.nf()), "positive control");
        let cases: [(&str, usize, u64); 3] = [
            ("gain row + 1", 1, canon(B::from(gain_field(ch.ps[1].w)) + B::one())),
            ("gain row holds the A11 cast", 5, ch.recs[5].atoms.w8_field),
            ("weight row holds the gain value", 2, gain_field(ch.ps[2].w)),
        ];
        let mut refused = 0usize;
        for (k, &(name, x, val)) in cases.iter().enumerate() {
            assert_ne!(canon(cols[field][x]), val, "{name}: the forged value differs");
            let mut c2 = cols.clone();
            c2[field][x] = B::from(val);
            let mut v = ch.row(&circ, x);
            v[field] = val;
            let e = circ.check_row(x, &|a| B::from(v[a])).unwrap_err();
            assert_eq!(e.site, RowSite::Gate(GateFam::Link), "{name}");
            let (cells, pf) = prove(&st, &c2, 710 + k as u64);
            assert_eq!(verdict(&st, &cells, &pf), Err(sig()), "{name}");
            refused += 1;
        }
        let tie = circ.gates.iter().position(|g| g.op == LeanOp::Gain && g.fam == GateFam::Link).unwrap();
        let mut gates = circ.zc_gates();
        gates.remove(tie);
        let st_m = ZcStatement::with_atoms(MASK, circ.place.mask_base, K, circ.atoms.clone(), gates, MaskPlan::Last).unwrap();
        let mut c2 = cols.clone();
        c2[field][1] = B::from(cases[0].2);
        let (cells, pf) = prove(&st_m, &c2, 720);
        assert_eq!(verdict(&st_m, &cells, &pf), Ok(1 + circ.nf()), "paired mutant without the gain tie accepts");
        let mut v = ch.row(&circ, 1);
        v[UNPW_E] = 255;
        v[UNPW_F] = 0;
        assert!(!spec.lookups[0].check(&|a| B::from(v[a]), false).0, "E = 255 is off the Pow2E block");
        println!("OLG gain: {n} words equal gain_fp32_to_field; {refused} MR14 forgeries refused at sigma; mutant accepts");
    }

    #[test]
    fn bad_decay_and_gain_tables_are_refused_by_name() {
        let place = OptLeanPlacement::stand_in(K, DATA, MASK);
        let pubs = pubs_of(&hyper(1, RECIPE));
        let rows = ROWS as u64;
        let iv = |lo: u64, hi: u64| RowSet::Interval { lo, hi };
        let bad = || {
            [RowSet::Table(vec![true; ROWS]), RowSet::Table(vec![false; ROWS]), RowSet::Table(vec![true, false])]
                .into_iter()
                .chain([iv(0, rows), iv(5, 5), iv(9, 3), iv(0, rows + 1)])
        };
        for t in bad() {
            let e = build_opt_lean_circuit(&pubs, &DecayMode::MixedDecay(t), K, &place).unwrap_err();
            assert!(e.starts_with(NAME_OL_MODE), "{e}");
        }
        for k in [1, ZC_MAX_VARS + 1] {
            let e = build_opt_lean_circuit(&pubs, &DecayMode::UniformDecay(true), k, &place).unwrap_err();
            assert!(e.starts_with(NAME_OL_MODE), "{e}");
        }
        let tall = OptLeanPlacement::stand_in_tiled(K, DATA, MASK, K as u32 + 1);
        let e = build_opt_lean_circuit(&pubs, &DecayMode::UniformDecay(true), K, &tall).unwrap_err();
        assert!(e.starts_with(NAME_OL_MODE), "s_T top bits above k: {e}");
        let home = OptLeanPlacement::stand_in_gain_home(K, DATA);
        for t in bad() {
            assert!(build_gain_dyadic_spec(K, t, home).unwrap_err().starts_with(NAME_OL_MODE));
        }
        let gain = RowSet::Table((0..ROWS).map(|x| x % 4 == 1).collect());
        let spec = build_gain_dyadic_spec(K, gain, home).unwrap();
        let mut decayed = build_opt_lean_circuit(&pubs, &DecayMode::UniformDecay(true), K, &place).unwrap();
        assert!(decayed.attach_gain(spec.clone()).unwrap_err().starts_with(NAME_OL_MODE), "a decayed gain row");
        let mut once = build_opt_lean_circuit(&pubs, &DecayMode::UniformDecay(false), K, &place).unwrap();
        once.attach_gain(spec.clone()).unwrap();
        assert!(once.attach_gain(spec).unwrap_err().starts_with(NAME_OL_MODE), "1 gain tie per chunk");
        let mut overlap = build_opt_lean_circuit(&pubs, &DecayMode::MixedDecay(iv(0, 32)), K, &place).unwrap();
        let spec = build_gain_dyadic_spec(K, iv(31, 40), home).unwrap();
        assert!(overlap.attach_gain(spec).unwrap_err().starts_with(NAME_OL_MODE), "a gain interval over a decayed row");
        let mut words = pubs_of(&hyper(1, RECIPE));
        assert_eq!(TvOptLeanPubs::from_device_words(&hyper(1, RECIPE).words()[..8]), Some(words));
        assert_eq!(TvOptLeanPubs::from_device_words(&[0; 7]), None);
        words.eps = 0;
        assert!(validate_pubs(&words).is_err());
    }

    /// (author: Deepak Buddha) 4 tiles of `s_T` (-9, 3, 57, 126) in 1 top slice
    /// of 2 bits: no extra column, no gate degree; the chunk proves, verifies
    /// and closes. For each tile, a witness `s_T` 1 off (in the domain) breaks
    /// a gate on all 16 of its rows and is refused at sigma; the same value
    /// committed under an honest witness is refused at the `s_T` claim alone.
    #[test]
    fn per_tile_s_t_proves_and_every_one_tile_s_t_tamper_is_refused() {
        let ch = chunk_tiles();
        let circ = ch.circuit();
        let sa = scalar_atom(SC_ST);
        let home = circ.place.scalars[SC_ST];
        assert_eq!(circ.atoms[sa], AtomSpec::top_slice(DATA, home.offset, 2));
        assert_eq!(circ.nf(), N_ATOMS, "no extra column");
        let st = circ.statement(MaskPlan::Last).unwrap();
        assert_eq!(st.resolve().unwrap().degs, vec![3, 3, 3, 3, 3, 5], "no extra degree");
        let cols = ch.columns(&circ);
        assert_eq!(cols[sa], ch.tile_st.iter().map(|&s| fi(i64::from(s))).collect::<Vec<_>>());
        let (cells, pf) = prove(&st, &cols, 800);
        assert_eq!(verdict(&st, &cells, &pf), Ok(1 + circ.nf()), "positive control");
        let mut n = 0;
        for (t, &s) in ch.tile_st.iter().enumerate() {
            let s2 = if i64::from(s) < ST_MAX { s + 1 } else { s - 1 };
            let wide = canon(fi(i64::from(s2)));
            assert_eq!(otail_domain_ok(127, 0, wide), Ok(()), "tile {t}: s_T {s2} is in the domain");
            let tile = t << (K - 2)..(t + 1) << (K - 2);
            let broken = tile
                .clone()
                .filter(|&x| {
                    let mut v = ch.row(&circ, x);
                    v[sa] = wide;
                    circ.gates.iter().any(|g| circ.sel_on(g.sel, x) && !g.poly.eval(&|a| B::from(v[a])).is_zero())
                })
                .count();
            assert_eq!(broken, tile.len(), "tile {t}: every row breaks a gate");
            let mut c2 = cols.clone();
            c2[sa][t] = B::from(wide);
            let (cells, pf) = prove(&st, &c2, 810 + t as u64);
            assert_eq!(verdict(&st, &cells, &pf), Err(sig()), "tile {t}: witness s_T {s} -> {s2}");
            let (cells, pf) = prove_edit(&st, &cols, 820 + t as u64, |m| set_cell(m, DATA, home.offset + t as u64, B::from(wide)));
            assert_eq!(verdict(&st, &cells, &pf), Err(format!("{NAME_ZC_CLOSE}: atom {sa}")), "tile {t}: committed s_T {s2}");
            n += 2;
        }
        let kst = circ.kc2_statement(MaskPlan::Last).unwrap();
        let (cells, pf) = prove(&kst, &cols, 830);
        assert_eq!(verdict(&kst, &cells, &pf), Ok(1 + circ.nf()), "kc2 binding");
        assert_eq!(n, 2 * 4);
        println!("OLG tiles: s_T {:?} in 1 top slice of 2 bits; {n} 1-tile tampers refused (sigma, then the s_T claim)", ch.tile_st);
    }

    /// The O_tail helper homes `top`, `inv`, past the O_tail mask cells.
    fn helper_homes() -> [AtomHome; 2] {
        std::array::from_fn(|i| AtomHome { oracle: OTAIL, offset: (1 << 20) + i as u64 })
    }

    /// (author: Deepak Buddha) Chunk 16 at `k = 19`: the decay set `[0, 2^18)`,
    /// the gain set `[2^18, 2^18 + 4352)` and `s_T` in 64 tiles state as 4
    /// interval selectors and 1 top slice, so the statement holds no row table.
    /// Its selector ids are distinct and deterministic, equal across the CSR
    /// and `kc2_selectors`, and the `kc2` frame is 88 bytes. The O_tail checks
    /// sit on the chunk's record homes; all-scalar homes are refused there.
    #[test]
    fn chunk16_at_k19_states_interval_selectors_and_a_tiled_s_t_in_a_small_statement() {
        let k = 19;
        let build = || {
            let (dm, gain) = chunk16_sets();
            let place = OptLeanPlacement::stand_in_tiled(k, DATA, MASK, ST_TOP_BITS_C16);
            let mut c = build_opt_lean_circuit(&pubs_of(&hyper(2, RECIPE)), &DecayMode::MixedDecay(dm), k, &place).unwrap();
            let spec = build_gain_dyadic_spec(k, gain, OptLeanPlacement::stand_in_gain_home(k, DATA)).unwrap();
            c.attach_gain(spec).unwrap();
            c
        };
        let circ = build();
        let sa = scalar_atom(SC_ST);
        assert_eq!(circ.atoms[sa].log_size, ST_TOP_BITS_C16);
        assert_eq!((C16_KV_ROWS >> (k - ST_TOP_BITS_C16 as usize), (C16_KV_ROWS + C16_GAIN_ROWS - 1) >> (k - 6)), (32, 32));
        let st = circ.statement(MaskPlan::Last).unwrap();
        let enc = st.encode();
        let mut bare = st.clone();
        bare.gates.iter_mut().for_each(|g| g.sel = None);
        let selected = circ.gates.iter().filter(|g| g.sel != GateSel::All).count();
        assert_eq!(selected, 2 * N_FAC_GATES + 2);
        assert_eq!(enc.len() - bare.encode().len(), selected * 3 * 8, "an interval adds 3 words to its gate");
        let table_form = selected * (1usize << k) * 8 * 3;
        assert!(enc.len() < 128 * 1024, "{} bytes", enc.len());
        let plan = st.resolve().unwrap();
        let kst = circ.kc2_statement(MaskPlan::Last).unwrap();
        let frame = kst.kc2_frame(&plan);
        let word = |i: usize| u64::from_le_bytes(frame[8 * i..8 * i + 8].try_into().unwrap());
        let csr = circ.csr();
        csr.check_gpu_limits().unwrap();
        let want = [KC2_MAGIC, k as u64, circ.nf() as u64, circ.gates.len() as u64, csr.nmono() as u64, 4, 1];
        assert_eq!((0..7).map(word).collect::<Vec<_>>(), want);
        let (gsel, ids) = kst.kc2_selectors();
        assert_eq!(csr.sel_ids(), ids);
        assert_eq!(csr.gate_sel.iter().map(|&q| if q == KC2_NONE { KC2_NO_SEL } else { u64::from(q) }).collect::<Vec<_>>(), gsel);
        let kinds: Vec<GateSel> = csr.sels.iter().map(|s| s.kind).collect();
        assert_eq!(kinds, [GateSel::Dmask, GateSel::NotDmask, GateSel::NotGain, GateSel::Gain]);
        assert!(csr.sels.iter().all(|s| matches!(s.sel, Selector::Interval { .. })));
        let distinct: BTreeSet<[u8; 32]> = ids.iter().copied().collect();
        assert_eq!(distinct.len(), 4);
        assert_eq!(build().kc2_statement(MaskPlan::Last).unwrap().kc2_frame(&plan), frame, "deterministic");
        let ot = circ.otail_checks(helper_homes());
        assert_eq!(ot.tied_to(&circ.place), Ok(()));
        assert_eq!(ot.atoms[OT_ST], circ.atoms[sa]);
        let p = &circ.place;
        let [top, inv] = helper_homes();
        let flat = [p.scalars[SC_CE], p.scalars[SC_CF], p.scalars[SC_ST], top, inv];
        assert!(build_otail_atom_checks(&flat).tied_to(p).unwrap_err().starts_with(NAME_OL_TIE), "a scalar s_T off its slice");
        let mut moved = ot.clone();
        moved.atoms[OT_CF].offset += 1;
        assert!(moved.tied_to(p).unwrap_err().starts_with(NAME_OL_TIE), "c_f off its home");
        ot.statement(OTAIL, 0, k, MaskPlan::Last).expect("O_tail statement over the chunk rows");
        println!(
            "OLG chunk 16 at k = {k}: encode {} bytes (table selectors: {table_form} bytes more), kc2 encode {} bytes, frame {} bytes, \
             {selected} selected gates, 4 interval ids, s_T in {} tiles",
            enc.len(),
            kst.kc2_encode(&plan).len(),
            frame.len(),
            1 << ST_TOP_BITS_C16
        );
    }

    /// The `kc2` encoding written out from the CSR, the atoms and the layout.
    fn kc2_of_csr(csr: &OptLeanCsr, circ: &OptLeanCircuit, st: &ZcStatement) -> Vec<u8> {
        let plan = st.resolve().unwrap();
        let mut w: Vec<u64> = vec![KC2_MAGIC, csr.k as u64, csr.nf as u64, 1, csr.ngates() as u64];
        w.extend([csr.nmono() as u64, csr.nfac() as u64, csr.sels.len() as u64]);
        let coef = csr.mono_coef_e3();
        for g in 0..csr.ngates() {
            let q = csr.gate_sel[g];
            w.push(if q == KC2_NONE { 0xFFFF_FFFF } else { u64::from(q) });
            w.push(u64::from(csr.g_ptr[g + 1] - csr.g_ptr[g]));
            for m in csr.g_ptr[g] as usize..csr.g_ptr[g + 1] as usize {
                w.extend(&coef[3 * m..3 * m + 3]);
                w.push(u64::from(csr.t_ptr[m + 1] - csr.t_ptr[m]));
                for f in csr.t_ptr[m] as usize..csr.t_ptr[m + 1] as usize {
                    w.extend([u64::from(csr.a_idx[f]), u64::from(csr.a_exp[f])]);
                }
            }
        }
        for (a, s) in circ.atoms.iter().enumerate() {
            w.extend([u64::from(s.oracle), s.offset, u64::from(s.log_size), plan.t_of(a) as u64]);
        }
        let mut o: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        csr.sels.iter().for_each(|s| o.extend_from_slice(&s.id));
        let lay = &st.layout;
        let tail = [u64::from(lay.oracle)].into_iter().chain(lay.blocks.iter().copied()).chain(lay.homes.iter().copied());
        o.extend(tail.flat_map(|x| x.to_le_bytes()));
        o
    }

    /// (author: Deepak Buddha) The `kc2` encoding equals 1 written from the
    /// CSR the GPU prover reads, on every chunk; a `kc2` proof verifies and a
    /// full-mode proof is refused under the `kc2` statement.
    #[test]
    fn kc2_encoding_equals_the_csr_and_a_kc2_proof_verifies() {
        let mut n = 0;
        for (i, ch) in chunks().into_iter().enumerate() {
            let circ = ch.circuit();
            let kst = circ.kc2_statement(MaskPlan::Last).unwrap();
            assert_eq!(kst.bind, ZcBind::Kc2);
            let plan = kst.resolve().unwrap();
            assert_eq!(kst.kc2_encode(&plan), kc2_of_csr(&circ.csr(), &circ, &kst), "{}", ch.name);
            n += 1;
            if i >= 3 {
                let cols = ch.columns(&circ);
                let (cells, pf) = prove(&kst, &cols, 900 + i as u64);
                assert_eq!(verdict(&kst, &cells, &pf), Ok(1 + circ.nf()), "{}: kc2", ch.name);
                let full = circ.statement(MaskPlan::Last).unwrap();
                let (cells, pf) = prove(&full, &cols, 910 + i as u64);
                let moved = (0..circ.nf()).fold(sig(), |s, a| format!("{s}, atom {a}"));
                assert_eq!(verdict(&kst, &cells, &pf), Err(moved), "{}: full proof, kc2 statement", ch.name);
                n += 2;
            }
        }
        assert_eq!(n, 5 + 2 * 2);
        println!("OLG kc2: {n} checks, encoding from the CSR equal on every chunk");
    }

    /// (author: Deepak Buddha) The RG table contract: 691 tuple entries with
    /// `v0 = fi(key)` (Dec8 `kappa = -135` is `p - 135`, reported as 0); every
    /// honest leaf of every chunk folds to a member of its block.
    #[test]
    fn rg_table_entries_fold_every_honest_leaf_and_dec8_hashes_its_canonical_key() {
        let ents = rg_tuple_table_entries();
        assert_eq!(ents.len(), 691);
        let per: Vec<usize> = RgTag::ALL.iter().map(|&t| ents.iter().filter(|e| e.tag == t).count()).collect();
        assert_eq!(per, [50, 29, 28, 26, 25, 28, 53, 48, 150, 254]);
        assert!(ents.len() as u64 <= RG_TUPLE_BLOCK);
        let lo = ents.iter().find(|e| e.tag == RgTag::Dec8 && e.key == DEC8_LO).unwrap();
        assert_eq!((lo.cols[0], lo.table_tag), (GL_P - 135, 25 + RgTag::Dec8 as u64));
        let key = B::from(lo.cols[0]);
        assert_eq!(rg_check(RgKind::Tuple(RgTag::Dec8), key, [1, 2, 3].map(|j| B::from(lo.cols[j]))), (true, 0));
        assert!(ents.iter().all(|e| e.cols.iter().all(|&c| c < GL_P)));
        let mut r = StdRng::seed_from_u64(0x0E57_C208);
        let beta: [E; 3] = std::array::from_fn(|_| E::rand(&mut r));
        let mu = E::rand(&mut r);
        let folds: Vec<E> = ents.iter().map(|e| rg_fold(e.table_tag, e.cols.map(B::from), beta, mu)).collect();
        let (mut tuples, mut ranges) = (0usize, 0usize);
        for ch in chunks() {
            let circ = ch.circuit();
            for x in (0..ROWS).step_by(3) {
                let v = ch.row(&circ, x);
                let at = |a: usize| B::from(v[a]);
                for l in &circ.lookups {
                    let f = l.fold(&at, circ.row_dmask(x), beta, mu);
                    match l.kind {
                        RgKind::Tuple(_) => {
                            assert!(folds.contains(&f), "{} row {x}: {:?} leaf off the tuple block", ch.name, l.op);
                            tuples += 1;
                        }
                        RgKind::Range(b) => {
                            let (key, _) = l.eval(&at, circ.row_dmask(x));
                            assert!(RG_RANGE_WIDTHS.contains(&b) && canon(key) < 1 << b);
                            assert_eq!(f, lift(key) + mu * lift(B::from(u64::from(b))));
                            ranges += 1;
                        }
                        RgKind::QBound => ranges += 1,
                    }
                }
            }
        }
        assert!(tuples > 0 && ranges > 0);
        println!("OLG RG: 691 tuple entries, region 1 {RG_REGION1_ENTRIES} entries; {tuples} tuple folds members, {ranges} range leaves");
    }

    // ---- The B.3 forms

    /// The v2.4 B.3 backward of the micro model: its integer gradients.
    fn grads() -> &'static bwd::B3Output {
        static G: OnceLock<bwd::B3Output> = OnceLock::new();
        G.get_or_init(|| {
            let w = bwd::synth_fwd_witness_for(bwd::Dims::MICRO, 0x0E57_B3C2, bwd::Step::Two, bwd::RecipeVer::V2_4)
                .expect("witness");
            bwd::run_b3_backward_on_fwd_witness(&w, bwd::RunOpts::default()).expect("backward")
        })
    }

    fn lr_form(f: OptForm) -> lr::OptForm {
        match f {
            OptForm::T7 => lr::OptForm::T7,
            OptForm::B3Dense => lr::OptForm::B3Dense,
            OptForm::B3Embed => lr::OptForm::B3Embed,
        }
    }

    fn b3_atoms_of(form: OptForm, rec: &LeanParamRecord) -> Vec<u64> {
        let a = &rec.atoms;
        let mut v = rec.cells.clone();
        v.extend([a.w, a.m, a.v, a.g, a.w_next, a.m_next, a.v_next, a.g_sq, a.w8_code, a.w8_field]);
        if form == OptForm::B3Embed {
            v.push(a.g_scat);
        }
        v.extend([a.c, a.c_e, a.c_f, a.s_t]);
        v
    }

    fn b3_set_atom(form: OptForm, rec: &mut LeanParamRecord, j: usize, x: u64) {
        let embed = form == OptForm::B3Embed;
        match j.checked_sub(form.n_cells()) {
            None => rec.cells[j] = x,
            Some(BR_G_SCAT) if embed => rec.atoms.g_scat = x,
            Some(b) => set_atom(rec, N_CELLS + if embed && b > BR_G_SCAT { b - 1 } else { b }, x),
        }
    }

    /// The output word of gadget `op` on the row atoms `v` (`e f h` last).
    fn out_word(circ: &OptLeanCircuit, v: &[u64], op: LeanOp) -> u32 {
        let (s0, len) = circ.op_span(op).unwrap();
        let s = match op {
            LeanOp::CastIn | LeanOp::CastInS => v[s0 + 1],
            LeanOp::GAdd => v[s0 + 17],
            _ => 0,
        };
        (s as u32) << 31 | (v[s0 + len - 3] as u32) << 23 | v[s0 + len - 2] as u32
    }

    /// `(op, cells, gates, leaves)` of each gadget of a B.3 form, in order.
    fn b3_kinds(form: OptForm) -> Vec<(LeanOp, usize, usize, usize)> {
        let (ci, tr) = (CI_SHAPE, TREE_SHAPE);
        let mut k: Vec<(LeanOp, usize, usize, usize)> =
            vec![(LeanOp::UnpW, 4, 4, 3), (LeanOp::UnpM, 4, 4, 3), (LeanOp::UnpV, 3, 3, 3), (LeanOp::CastIn, ci.0, ci.1, ci.2)];
        if form == OptForm::B3Embed {
            k.extend([(LeanOp::CastInS, ci.0, ci.1, ci.2), (LeanOp::GAdd, 38, 34, 15)]);
        }
        k.extend([
            (LeanOp::Sq, 19, 20, 10),
            (LeanOp::Tree, tr.0, tr.1, tr.2),
            (LeanOp::G1, 19, 20, 10),
            (LeanOp::W1, 19, 19, 10),
            (LeanOp::T1, 19, 19, 10),
            (LeanOp::T2, 19, 19, 10),
            (LeanOp::M1, 38, 35, 15),
            (LeanOp::Gg, 19, 19, 10),
            (LeanOp::T3, 19, 19, 10),
            (LeanOp::T4, 19, 19, 10),
            (LeanOp::V1, 27, 25, 13),
            (LeanOp::Sv, 19, 15, 9),
            (LeanOp::Dd, 13, 14, 5),
            (LeanOp::Den, 27, 24, 13),
            (LeanOp::U, 30, 27, 14),
            (LeanOp::T5, 19, 19, 10),
            (LeanOp::W2, 38, 35, 15),
            (LeanOp::A11, 24, 28, 8),
        ]);
        k
    }

    /// 1 chunk of `2^K` B.3 records in heap order: real gradients, the
    /// backward's FP32 word of each `g`, and the A10 root.
    struct B3Chunk {
        name: String,
        form: OptForm,
        st: StepIn,
        mode: DecayMode,
        ps: Vec<lr::B3ParamIn>,
        want_g: Vec<u32>,
        recs: Vec<LeanParamRecord>,
        root: u32,
    }

    /// `2^K` rows of `form`: entries of 1 backward tensor at spread indices
    /// (the tied embedding, or the first dense tensor) and random state words;
    /// the dense chunk also holds `g = 0` (row 3) and `N = +-(2^62 - 1)` at
    /// `e_G = -60` (rows 5 and 7).
    fn b3_chunk(form: OptForm, seed: u64) -> B3Chunk {
        let t = grads()
            .tensors
            .iter()
            .find(|t| match form {
                OptForm::B3Embed => t.leg_b.is_some(),
                _ => t.leg_b.is_none() && t.n.iter().filter(|&&n| n != 0).count() >= ROWS,
            })
            .expect("a backward tensor of the form");
        let lim = (1i64 << 62) - 1;
        let st = StepIn { hyper: hyper(2, RECIPE), c: fb(0.5), s_t: 3 };
        let mode = match form {
            OptForm::B3Dense => DecayMode::MixedDecay(RowSet::Table((0..ROWS).map(|x| x % 2 == 0).collect())),
            _ => DecayMode::UniformDecay(true),
        };
        let gi = |n: i64, e_g: i32| lr::GradInt { n: gl::from_i64(n), e_g };
        let mut r = SplitMix(seed);
        let step = t.n.len() / ROWS;
        let (mut ps, mut want_g) = (Vec::with_capacity(ROWS), Vec::with_capacity(ROWS));
        for x in 0..ROWS {
            let i = x * step + r.below(step as u64) as usize;
            let (g, want) = match (form, x) {
                (OptForm::B3Dense, 3) => (gi(0, t.e_g[i]), 0),
                (OptForm::B3Dense, 5) => (gi(lim, -60), fb(4.0)),
                (OptForm::B3Dense, 7) => (gi(-lim, -60), fb(-4.0)),
                _ => (gi(t.n[i], t.e_g[i]), t.fp32[i]),
            };
            let g_scat = t.leg_b.as_ref().map(|lb| gi(lb.n[i], lb.e_g[i]));
            let dmask = match &mode {
                DecayMode::MixedDecay(s) => s.contains(x),
                DecayMode::UniformDecay(b) => *b,
            };
            let mut tries = 0;
            let p = loop {
                tries += 1;
                assert!(tries < 1000, "{form:?} row {x} does not pack");
                let q = typical(&mut r);
                let p = lr::B3ParamIn { w: q.w, m: q.m, v: q.v, g, g_scat, dmask };
                if lr::pack_b3_record(&p, (0, 0), &st).is_ok() {
                    break p;
                }
            };
            ps.push(p);
            want_g.push(want);
        }
        let (recs, root) = lr::pack_b3_chunk(&ps, |_| st).expect("the chunk packs");
        B3Chunk { name: format!("{form:?} {} ({} entries)", t.name, t.n.len()), form, st, mode, ps, want_g, recs, root }
    }

    impl B3Chunk {
        fn circuit(&self) -> OptLeanCircuit {
            let pubs = pubs_of(&self.st.hyper);
            let place = OptLeanPlacement::stand_in_form(self.form, K, DATA, MASK, 0);
            let c = match self.form {
                OptForm::B3Embed => {
                    build_opt_b3_embed_circuit(&pubs, &self.mode, K, &place, OptLeanPlacement::stand_in_scat_home(K, DATA))
                }
                _ => build_opt_b3_dense_circuit(&pubs, &self.mode, K, &place),
            };
            c.expect("build")
        }
        fn row(&self, x: usize) -> Vec<u64> {
            b3_atoms_of(self.form, &self.recs[x])
        }
        fn ctx(&self, x: usize) -> LeanCtx {
            LeanCtx { hyper: self.st.hyper, dmask: self.ps[x].dmask }
        }
        fn ref_first(&self, x: usize, rec: &LeanParamRecord) -> Refusal {
            lr::check_b3_record_constraints(lr_form(self.form), rec, &self.ctx(x)).err().and_then(|e| refusal_of(&e))
        }
        fn columns(&self, circ: &OptLeanCircuit) -> Vec<Vec<B>> {
            let rows: Vec<Vec<u64>> = (0..ROWS).map(|x| self.row(x)).collect();
            (0..circ.nf())
                .map(|a| {
                    let s = circ.atoms[a];
                    let same = rows.iter().enumerate().all(|(x, r)| r[a] == rows[s.cell_of(K, x) << (K - s.log_size as usize)][a]);
                    assert!(same, "{}: atom {a} differs inside a tile", self.name);
                    (0..1usize << s.log_size).map(|c| B::from(rows[c << (K - s.log_size as usize)][a])).collect()
                })
                .collect()
        }
    }

    /// The witness `cols` with the column atoms of row `x` set to `v`.
    fn with_row(circ: &OptLeanCircuit, cols: &[Vec<B>], x: usize, v: &[u64]) -> Vec<Vec<B>> {
        let mut c2 = cols.to_vec();
        for (j, col) in c2.iter_mut().enumerate() {
            if circ.atoms[j].log_size > 0 {
                col[x] = B::from(v[j]);
            }
        }
        c2
    }

    /// The 1 gate of `op` and `fam` that reads atom `a`.
    fn gate_of(circ: &OptLeanCircuit, op: LeanOp, fam: GateFam, a: usize) -> usize {
        let g: Vec<usize> = (0..circ.gates.len())
            .filter(|&i| circ.gates[i].op == op && circ.gates[i].fam == fam && circ.gates[i].poly.reads(a))
            .collect();
        assert_eq!(g.len(), 1, "{op:?} {fam:?} gates that read atom {a}: {g:?}");
        g[0]
    }

    /// The paired mutant: the statement without gate `gi`.
    fn drop_gate(circ: &OptLeanCircuit, gi: usize) -> ZcStatement {
        let mut gates = circ.zc_gates();
        gates.remove(gi);
        ZcStatement::with_atoms(MASK, circ.place.mask_base, K, circ.atoms.clone(), gates, MaskPlan::Last).unwrap()
    }

    /// (author: Deepak Buddha) The B.3 records compile to the reference shape:
    /// per-gadget cells, gates and leaves, gate degree 2, round degrees `[3,
    /// 3, 3, 3, 3, 5]`, the `kc2` limits at `k = 6` and `k = 19`, every atom
    /// read, D63 in a 755-entry tuple block; T7 is unchanged and a B.3 chunk
    /// refuses the T7 gain tie by name.
    #[test]
    fn b3_compiled_records_have_the_reference_shape_degree_and_budget() {
        assert_eq!(
            (N_CELLS_B3_DENSE, N_LOOKUPS_B3_DENSE, N_CELLS_B3_EMBED, N_LOOKUPS_B3_EMBED),
            (lr::B3_DENSE_CELLS, lr::B3_DENSE_LOOKUPS, lr::B3_EMBED_CELLS, lr::B3_EMBED_LOOKUPS)
        );
        let pubs = pubs_of(&hyper(1, RECIPE));
        let mixed = DecayMode::MixedDecay(RowSet::Table((0..ROWS).map(|x| x % 3 == 0).collect()));
        let modes = [DecayMode::UniformDecay(false), DecayMode::UniformDecay(true), mixed];
        for form in [OptForm::B3Dense, OptForm::B3Embed] {
            let build = |mode: &DecayMode, k: usize, place: &OptLeanPlacement| match form {
                OptForm::B3Embed => build_opt_b3_embed_circuit(&pubs, mode, k, place, OptLeanPlacement::stand_in_scat_home(k, DATA)),
                _ => build_opt_b3_dense_circuit(&pubs, mode, k, place),
            };
            let place = OptLeanPlacement::stand_in_form(form, K, DATA, MASK, 0);
            let kinds = b3_kinds(form);
            assert_eq!(kinds.len(), form.n_ops());
            for mode in &modes {
                let c = build(mode, K, &place).expect("build");
                let extra = if matches!(mode, DecayMode::MixedDecay(_)) { N_FAC_GATES } else { 0 };
                assert_eq!(c.form, form);
                assert_eq!((c.nf(), c.gates.len(), c.lookups.len()), (form.n_atoms(), form.n_gates() + extra, form.n_lookups()));
                assert_eq!(c.max_secret_degree(), 2);
                let fams: Vec<GateFam> = c.fac_gates.iter().map(|&i| c.gates.iter().find(|g| g.ref_index == i).unwrap().fam).collect();
                assert_eq!(fams, [GateFam::Split, GateFam::Norm, GateFam::Exp]);
                let mut at = 0;
                for (i, &(op, cells, gates, leaves)) in kinds.iter().enumerate() {
                    assert_eq!(c.spans[i], (op, at, cells), "{form:?} {op:?} span");
                    at += cells;
                    let fac = if op == LeanOp::W1 { extra } else { 0 };
                    assert_eq!(c.gates.iter().filter(|g| g.op == op).count(), gates + fac, "{form:?} {op:?} gates");
                    assert_eq!(c.lookups.iter().filter(|l| l.op == op).count(), leaves, "{form:?} {op:?} leaves");
                }
                assert_eq!(at, form.n_cells());
                for a in 0..form.n_atoms() {
                    let used = c.gates.iter().any(|g| g.poly.reads(a)) || c.lookups.iter().any(|l| reads_leaf(l, a));
                    assert!(used, "{form:?}: atom {a} read by no gate or leaf");
                }
                let p = resolve_plan(K, c.nf(), &c.zc_gates(), MaskPlan::Last).expect("plan");
                assert_eq!(p.degs, vec![3, 3, 3, 3, 3, 5]);
                let csr = c.csr();
                csr.check_gpu_limits().expect("kc2 limits");
                let widths: BTreeSet<u8> =
                    c.lookups.iter().filter_map(|l| if let RgKind::Range(b) = l.kind { Some(b) } else { None }).collect();
                assert_eq!(widths, BTreeSet::from([2, 3, 7, 8, 10, 13, 14, 22, 23, 24]));
                assert!(widths.iter().all(|b| RG_RANGE_WIDTHS.contains(b)));
                let d63 = c.lookups.iter().filter(|l| l.kind == RgKind::Tuple(RgTag::D63)).count();
                assert_eq!(d63, if form == OptForm::B3Embed { 2 } else { 1 });
                println!(
                    "OLG B.3 shape {form:?} {mode:?}: nf {} cells {} gates {} leaves {} csr monos {} facs {} degs {:?}",
                    c.nf(),
                    form.n_cells(),
                    c.gates.len(),
                    c.lookups.len(),
                    csr.nmono(),
                    csr.nfac(),
                    p.degs
                );
            }
            let big = OptLeanPlacement::stand_in_form(form, 19, DATA, MASK, ST_TOP_BITS);
            let c = build(&DecayMode::UniformDecay(true), 19, &big).expect("k = 19");
            let csr = c.csr();
            csr.check_gpu_limits().expect("kc2 limits at k = 19");
            assert_eq!(c.statement(MaskPlan::Last).unwrap().resolve().unwrap().degs.last(), Some(&5));
            println!("OLG B.3 {form:?} at k = 19: nf {} gates {} leaves {} csr monos {}", c.nf(), c.gates.len(), c.lookups.len(), csr.nmono());
            let mut once = build(&DecayMode::UniformDecay(false), K, &place).unwrap();
            let gain = RowSet::Table((0..ROWS).map(|x| x % 4 == 1).collect());
            let spec = build_gain_dyadic_spec(K, gain, OptLeanPlacement::stand_in_gain_home(K, DATA)).unwrap();
            assert!(once.attach_gain(spec).unwrap_err().starts_with(NAME_OL_MODE), "{form:?}: the T7 gain tie");
        }
        let t7 = build_opt_lean_circuit(&pubs, &DecayMode::UniformDecay(true), K, &OptLeanPlacement::stand_in(K, DATA, MASK)).unwrap();
        assert_eq!((t7.form, t7.nf(), t7.gates.len(), t7.lookups.len(), t7.spans.len()), (OptForm::T7, N_ATOMS, N_GATES, N_LOOKUPS, N_OPS));
        assert!(t7.lookups.iter().all(|l| l.kind != RgKind::Tuple(RgTag::D63)));
        let ents = rg_tuple_table_entries_b3();
        assert_eq!(ents.len(), 755);
        assert!(ents.len() as u64 <= RG_TUPLE_BLOCK);
        assert_eq!(ents[..691], rg_tuple_table_entries()[..]);
        let d49: Vec<RgTupleEntry> = ents.iter().filter(|e| e.tag == RgTag::D49).copied().collect();
        for e in ents.iter().filter(|e| e.tag == RgTag::D63) {
            assert_eq!((e.table_tag, e.cols[0]), (35, canon(fi(e.key))));
            assert_eq!(e.cols[3], 1u64 << (62 - e.key).clamp(0, 24));
            if let Some(d) = d49.iter().find(|d| d.key == e.key) {
                assert_eq!(d.cols[1..], e.cols[1..]);
            }
            let top = u128::from(e.cols[3] - 1) << e.key as u32;
            assert!(top + u128::from(e.cols[1] + e.cols[2]) + u128::from(e.cols[1]) < 1 << 63, "D = {}", e.key);
        }
    }

    /// (author: Deepak Buddha) Dense and embed chunks of real B.3 gradients:
    /// every gate and CSR row vanishes and every leaf equals the reference;
    /// the cast-in words equal `cast_in`, `g` equals the backward's FP32 word,
    /// the heap nodes and root equal `sq_tree_sum`, the AdamW words equal the
    /// `fp32_rne_ref` chain and the A11 words equal `recast_fp32_bits`.
    #[test]
    fn b3_real_gradient_chunks_vanish_and_match_cast_in_adamw_and_a11() {
        for (form, seed) in [(OptForm::B3Dense, 0x0E57_B3D1), (OptForm::B3Embed, 0x0E57_B3E1)] {
            let ch = b3_chunk(form, seed);
            let circ = ch.circuit();
            let csr = circ.csr();
            let h = ch.st.hyper;
            let mut node = vec![0u32; 2 * ROWS];
            for x in 0..ROWS {
                node[ROWS + x] = r::mul(ch.want_g[x], ch.want_g[x]).unwrap();
            }
            for x in (1..ROWS).rev() {
                node[x] = r::add(node[2 * x], node[2 * x + 1]).unwrap();
            }
            assert_eq!(r::sq_tree_sum(&ch.want_g, K as u32), Ok(node[1]), "the heap order is the A10 tree");
            assert_eq!(ch.root, node[1], "{}: root", ch.name);
            let (mut evals, mut leaves, mut zero, mut neg, mut wide, mut scat0) = (0usize, 0usize, 0, 0, 0, 0);
            let mut nbits = 0u32;
            for x in 0..ROWS {
                let v = ch.row(x);
                let at = |a: usize| B::from(v[a]);
                for (gi, g) in circ.gates.iter().enumerate() {
                    let gv = g.poly.eval(&at);
                    assert_eq!(gv, eval_csr_gate_at_row(&csr, gi, &at), "{} row {x} gate {gi}: csr", ch.name);
                    if circ.sel_on(g.sel, x) {
                        assert!(gv.is_zero(), "{} row {x} gate {gi} ({:?} {:?}) = {}", ch.name, g.op, g.fam, canon(gv));
                        evals += 1;
                    }
                }
                assert_eq!(circ.check_row(x, &at), Ok(circ.order.len()), "{} row {x}", ch.name);
                let want = lr::check_b3_record_constraints(lr_form(form), &ch.recs[x], &ch.ctx(x))
                    .unwrap_or_else(|e| panic!("{} row {x}: reference refused {e:?}", ch.name));
                let got = circ.row_leaves(x, &at);
                assert!(got.iter().all(|l| l.0), "{} row {x}: a leaf off its table", ch.name);
                assert_eq!(got.iter().map(|l| l.1).collect::<Vec<_>>(), want, "{} row {x}: leaf values", ch.name);
                leaves += got.len();
                let p = ch.ps[x];
                let ci = r::cast_in(p.g.n, p.g.e_g).unwrap();
                assert_eq!(out_word(&circ, &v, LeanOp::CastIn), ci, "{} row {x}: cast-in", ch.name);
                let g = match p.g_scat {
                    Some(s) => {
                        let cs = r::cast_in(s.n, s.e_g).unwrap();
                        assert_eq!(out_word(&circ, &v, LeanOp::CastInS), cs, "{} row {x}: scatter cast-in", ch.name);
                        scat0 += usize::from(s.n == 0);
                        let g = r::add(ci, cs).unwrap();
                        assert_eq!(out_word(&circ, &v, LeanOp::GAdd), g, "{} row {x}: tied g", ch.name);
                        g
                    }
                    None => ci,
                };
                assert_eq!(g, ch.want_g[x], "{} row {x}: g is the backward's FP32 word", ch.name);
                assert_eq!(out_word(&circ, &v, LeanOp::Tree), if x == 0 { 0 } else { node[x] }, "{} row {x}: heap node", ch.name);
                let fac = if p.dmask { h.wdfac } else { ONE };
                let g1 = r::mul(g, ch.st.c).unwrap();
                let m1 = r::add(r::mul(h.b1, p.m).unwrap(), r::mul(h.omb1, g1).unwrap()).unwrap();
                let v1 = r::add(r::mul(h.b2, p.v).unwrap(), r::mul(h.omb2, r::mul(g1, g1).unwrap()).unwrap()).unwrap();
                let den = r::add(r::div(r::sqrt(v1).unwrap(), h.bc2s).unwrap(), h.eps).unwrap();
                let w2 = r::add(r::mul(fac, p.w).unwrap(), r::mul(h.negstep, r::div(m1, den).unwrap()).unwrap()).unwrap();
                let a = &ch.recs[x].atoms;
                assert_eq!([a.w_next, a.m_next, a.v_next, a.g_sq], [w2, m1, v1, node[ROWS + x]].map(u64::from), "{} row {x}", ch.name);
                let rf = recast_fp32_bits(p.w, ch.st.s_t).expect("s_T in range");
                assert_eq!((a.w8_code, a.w8_field), (rf.code as u64, rf.field_canon), "{} row {x}: A11", ch.name);
                zero += usize::from(g & 0x7FFF_FFFF == 0);
                neg += (g >> 31) as usize;
                let mag = if p.g.n > GL_P / 2 { GL_P - p.g.n } else { p.g.n };
                nbits = nbits.max(64 - mag.leading_zeros());
                wide += usize::from(mag >> 48 != 0);
            }
            assert!(neg > 0, "{}: negative g rows", ch.name);
            assert!(form == OptForm::B3Embed || (zero > 0 && wide >= 2), "{}: zero and |N| >= 2^48 rows", ch.name);
            println!(
                "OLG B.3 honest {}: {evals} binding gate evals = 0, {leaves} leaves equal the reference; {ROWS} rows bit-exact \
                 (cast-in, g, heap, AdamW, A11), root {:#010x}; zero g {zero}, negative g {neg}, |N| >= 2^48 {wide}, max |N| bits \
                 {nbits}, zero scatter legs {scat0}",
                ch.name,
                ch.root
            );
        }
    }

    /// (author: Deepak Buddha) The 2 real-gradient chunks prove and verify
    /// under `deg5_zc` in the full and the `kc2` binding and close on every
    /// atom.
    #[test]
    fn b3_real_gradient_chunks_prove_verify_and_close() {
        for (i, (form, seed)) in [(OptForm::B3Dense, 0x0E57_B3D1), (OptForm::B3Embed, 0x0E57_B3E1)].into_iter().enumerate() {
            let ch = b3_chunk(form, seed);
            let circ = ch.circuit();
            let cols = ch.columns(&circ);
            for (bind, st) in [("full", circ.statement(MaskPlan::Last).unwrap()), ("kc2", circ.kc2_statement(MaskPlan::Last).unwrap())] {
                assert_eq!(st.resolve().unwrap().degs, vec![3, 3, 3, 3, 3, 5]);
                let t0 = Instant::now();
                let (cells, pf) = prove(&st, &cols, 1000 + i as u64);
                let tp = t0.elapsed().as_secs_f64();
                let t1 = Instant::now();
                assert_eq!(verdict(&st, &cells, &pf), Ok(1 + circ.nf()), "{} {bind}", ch.name);
                let tv = t1.elapsed().as_secs_f64();
                println!(
                    "OLG B.3 prove/verify {} {bind}: nf {} gates {} PASS (prove {tp:.3} s, verify+closings {tv:.3} s, mutants profile)",
                    ch.name,
                    circ.nf(),
                    circ.gates.len()
                );
            }
        }
    }

    /// (author: Deepak Buddha) Perturbed B.3 records refuse at the reference
    /// site, index and value, or both checks accept.
    #[test]
    fn b3_perturbed_records_refuse_at_the_reference_site_and_value() {
        let mut r = SplitMix(0x0E57_B3FF);
        let (mut n, mut accepted, mut b3_first) = (0usize, 0usize, 0usize);
        let t0 = Instant::now();
        for (form, seed) in [(OptForm::B3Dense, 0x0E57_B3D1), (OptForm::B3Embed, 0x0E57_B3E1)] {
            let ch = b3_chunk(form, seed);
            let circ = ch.circuit();
            let b3_ops = [LeanOp::CastIn, LeanOp::CastInS, LeanOp::GAdd, LeanOp::Tree];
            for x in (0..ROWS).step_by(5) {
                let base = ch.row(x);
                let add = |v: u64, d: u64| canon(B::from(v) + B::from(d));
                let mut probes: Vec<Vec<(usize, u64)>> = Vec::new();
                for (j, &v) in base.iter().enumerate() {
                    probes.push(vec![(j, add(v, 1 + r.below(GL_P - 1)))]);
                    probes.push(vec![(j, add(v, 1))]);
                }
                for op in b3_ops {
                    if let Some((s, len)) = circ.op_span(op) {
                        for _ in 0..16 {
                            let (j1, j2) = (s + r.below(len as u64) as usize, s + r.below(len as u64) as usize);
                            probes.push(vec![(j1, add(base[j1], 1)), (j2, add(base[j2], GL_P - 1))]);
                        }
                    }
                }
                for pr in probes {
                    let mut v = base.clone();
                    let mut rec = ch.recs[x].clone();
                    for &(j, val) in &pr {
                        v[j] = val;
                        b3_set_atom(form, &mut rec, j, val);
                    }
                    let want = ch.ref_first(x, &rec);
                    assert_eq!(predict(&circ, x, &v), want, "{} row {x} probe {pr:?}", ch.name);
                    n += 1;
                    accepted += usize::from(want.is_none());
                    b3_first += usize::from(matches!(&want, Some((Some(o), ..)) if *o >= LeanOp::CastIn as usize));
                }
            }
        }
        assert!(n > 20_000 && b3_first > 0);
        println!(
            "OLG B.3 perturb: {n} probes equal the reference (site, index, value); {accepted} accepted by both, \
             {b3_first} first refused in a B.3 gadget; {:.2} s",
            t0.elapsed().as_secs_f64()
        );
    }

    /// (author: Deepak Buddha) The 4 B.3 forgeries, each with an honest positive
    /// control and a paired mutant that drops the 1 gate that refuses it: (1)
    /// the `|N| = 2^62` wrap in CastIn, (2) a 1-bit flip of the `e_G` cell,
    /// (3) a 1-bit flip of a heap parent's output and (4) a 1-bit flip of
    /// `BR_G_SCAT`. The full wrap witness of (1) holds every gate (the
    /// zero-check accepts it) and its CastIn `Range(14)` leaf refuses it.
    #[test]
    fn b3_forgeries_wrap_e_g_tree_parent_and_g_scat_are_refused() {
        let dense = b3_chunk(OptForm::B3Dense, 0x0E57_B3D1);
        let embed = b3_chunk(OptForm::B3Embed, 0x0E57_B3E1);
        let (mut sigma, mut leaf, mut mutants) = (0usize, 0usize, 0usize);
        let circ = dense.circuit();
        let st = circ.statement(MaskPlan::Last).unwrap();
        let cols = dense.columns(&circ);
        let (cells, pf) = prove(&st, &cols, 1100);
        assert_eq!(verdict(&st, &cells, &pf), Ok(1 + circ.nf()), "dense positive control");
        let at_row = |v: &[u64], x: usize| circ.check_row(x, &|a| B::from(v[a])).unwrap_err();

        let (ci0, ci_len) = circ.op_span(LeanOp::CastIn).unwrap();
        let ga = circ.form.bridge_atom(BR_G);
        let x = 5;
        let lim = 1u64 << 62;
        assert_eq!(dense.ps[x].g, lr::GradInt { n: lim - 1, e_g: -60 });
        let mut over = dense.ps[x];
        over.g.n = lim;
        assert!(lr::pack_b3_record(&over, (0, 0), &dense.st).is_err(), "the packer refuses |N| = 2^62");
        let mut v = dense.row(x);
        v[ga] = lim;
        let e = at_row(&v, x);
        assert_eq!((e.op, e.site), (LeanOp::CastIn, RowSite::Gate(GateFam::Link)), "(1) G alone");
        let mut rec = dense.recs[x].clone();
        rec.atoms.g = lim;
        assert_eq!(predict(&circ, x, &v), dense.ref_first(x, &rec), "(1) same first refusal as the reference");
        let (cells, pf) = prove(&st, &with_row(&circ, &cols, x, &v), 1101);
        assert_eq!(verdict(&st, &cells, &pf), Err(sig()), "(1) G = 2^62 on the honest cells");
        sigma += 1;
        let stm = drop_gate(&circ, gate_of(&circ, LeanOp::CastIn, GateFam::Link, ga));
        let (cells, pf) = prove(&stm, &with_row(&circ, &cols, x, &v), 1102);
        assert_eq!(verdict(&stm, &cells, &pf), Ok(1 + circ.nf()), "(1) the mutant without the CastIn link accepts");
        mutants += 1;
        let fa = lr::castin_wrap_cells_2p62();
        assert_eq!(fa.len(), ci_len);
        let mut v = dense.row(x);
        v[ci0..ci0 + ci_len].copy_from_slice(&fa);
        v[ga] = lim;
        assert_eq!(out_word(&circ, &v, LeanOp::CastIn), fb(4.0), "(1) the same word downstream");
        let at = |a: usize| B::from(v[a]);
        let off = circ.gates.iter().filter(|g| circ.sel_on(g.sel, x) && !g.poly.eval(&at).is_zero()).count();
        assert_eq!(off, 0, "(1) every gate holds on the wrap witness");
        let (cells, pf) = prove(&st, &with_row(&circ, &cols, x, &v), 1103);
        assert_eq!(verdict(&st, &cells, &pf), Ok(1 + circ.nf()), "(1) the zero-check alone accepts: a leaf forgery");
        let e = at_row(&v, x);
        assert_eq!((e.op, e.site, e.value), (LeanOp::CastIn, RowSite::Range(14), 1 << 14));
        let mut rec = dense.recs[x].clone();
        rec.cells[ci0..ci0 + ci_len].copy_from_slice(&fa);
        rec.atoms.g = lim;
        assert_eq!(predict(&circ, x, &v), dense.ref_first(x, &rec), "(1) wrap: same first refusal as the reference");
        let fails: Vec<(LeanOp, RgKind)> =
            circ.lookups.iter().filter(|l| !l.check(&at, circ.row_dmask(x)).0).map(|l| (l.op, l.kind)).collect();
        assert!(fails.contains(&(LeanOp::CastIn, RgKind::Range(14))) && fails.iter().all(|f| f.0 == LeanOp::CastIn), "{fails:?}");
        leaf += 1;

        let x = (8..ROWS).find(|&x| dense.want_g[x] & 0x7F80_0000 != 0).expect("a normal g row");
        let mut flips = 0;
        for (k, bit) in [0u32, 1, 5, 9, 31, 63].into_iter().enumerate() {
            let mut v = dense.row(x);
            v[ci0] ^= 1u64 << bit;
            let e = at_row(&v, x);
            assert_eq!((e.op, e.site), (LeanOp::CastIn, RowSite::Gate(GateFam::Exp)), "(2) e_G bit {bit}");
            if k == 0 {
                let mut rec = dense.recs[x].clone();
                rec.cells[ci0] = v[ci0];
                assert_eq!(predict(&circ, x, &v), dense.ref_first(x, &rec), "(2) same first refusal as the reference");
                let stm = drop_gate(&circ, gate_of(&circ, LeanOp::CastIn, GateFam::Exp, ci0));
                let (cells, pf) = prove(&stm, &with_row(&circ, &cols, x, &v), 1110);
                assert_eq!(verdict(&stm, &cells, &pf), Ok(1 + circ.nf()), "(2) the mutant without the CastIn Exp gate accepts");
                mutants += 1;
            }
            let (cells, pf) = prove(&st, &with_row(&circ, &cols, x, &v), 1111 + k as u64);
            assert_eq!(verdict(&st, &cells, &pf), Err(sig()), "(2) e_G bit {bit}");
            flips += 1;
        }
        sigma += flips;

        let (t0, tlen) = circ.op_span(LeanOp::Tree).unwrap();
        let (tf, carry) = (t0 + tlen - 2, t0 + tlen - 4);
        let x = (2..ROWS).find(|&x| dense.row(x)[carry] == 0 && dense.row(x)[tf] != 0).expect("a heap node with f != 0, no carry");
        for (k, bit) in [0u32, 7, 22].into_iter().enumerate() {
            let mut v = dense.row(x);
            v[tf] ^= 1u64 << bit;
            let e = at_row(&v, x);
            assert_eq!((e.op, e.site), (LeanOp::Tree, RowSite::Gate(GateFam::Round)), "(3) parent f bit {bit}");
            if k == 0 {
                let mut rec = dense.recs[x].clone();
                rec.cells[tf] = v[tf];
                assert_eq!(predict(&circ, x, &v), dense.ref_first(x, &rec), "(3) same first refusal as the reference");
                let stm = drop_gate(&circ, gate_of(&circ, LeanOp::Tree, GateFam::Round, tf));
                let (cells, pf) = prove(&stm, &with_row(&circ, &cols, x, &v), 1120);
                assert_eq!(verdict(&stm, &cells, &pf), Ok(1 + circ.nf()), "(3) the mutant without the Tree round gate accepts");
                mutants += 1;
            }
            let (cells, pf) = prove(&st, &with_row(&circ, &cols, x, &v), 1121 + k as u64);
            assert_eq!(verdict(&st, &cells, &pf), Err(sig()), "(3) parent f bit {bit}");
            sigma += 1;
        }

        let circ = embed.circuit();
        let st = circ.statement(MaskPlan::Last).unwrap();
        let cols = embed.columns(&circ);
        let (cells, pf) = prove(&st, &cols, 1130);
        assert_eq!(verdict(&st, &cells, &pf), Ok(1 + circ.nf()), "embed positive control");
        let sa = circ.form.bridge_atom(BR_G_SCAT);
        let x = (1..ROWS).find(|&x| embed.ps[x].g_scat.is_some_and(|s| s.n != 0)).unwrap_or(1);
        for (k, bit) in [0u32, 1, 23, 40, 62, 63].into_iter().enumerate() {
            let mut v = embed.row(x);
            v[sa] = canon(B::from(v[sa] ^ (1u64 << bit)));
            let e = circ.check_row(x, &|a| B::from(v[a])).unwrap_err();
            assert_eq!((e.op, e.site), (LeanOp::CastInS, RowSite::Gate(GateFam::Link)), "(4) g_scat bit {bit}");
            if k == 0 {
                let mut rec = embed.recs[x].clone();
                rec.atoms.g_scat = v[sa];
                assert_eq!(predict(&circ, x, &v), embed.ref_first(x, &rec), "(4) same first refusal as the reference");
                let stm = drop_gate(&circ, gate_of(&circ, LeanOp::CastInS, GateFam::Link, sa));
                let (cells, pf) = prove(&stm, &with_row(&circ, &cols, x, &v), 1140);
                assert_eq!(verdict(&stm, &cells, &pf), Ok(1 + circ.nf()), "(4) the mutant without the CastInS link accepts");
                mutants += 1;
            }
            let (cells, pf) = prove(&st, &with_row(&circ, &cols, x, &v), 1141 + k as u64);
            assert_eq!(verdict(&st, &cells, &pf), Err(sig()), "(4) g_scat bit {bit}");
            sigma += 1;
        }
        assert_eq!((sigma, leaf, mutants), (1 + 6 + 3 + 6, 1, 4));
        println!(
            "OLG B.3 forgeries: 4/4 classes refused ({sigma} at sigma, {leaf} full wrap witness at the CastIn Range(14) leaf \
             with the zero-check accepting); 2 positive controls; {mutants} paired mutants accept"
        );
    }

    const C18_GAIN: (u64, u64) = (32, 40);

    /// A B.3 dense chunk in the chunk-18 layout: decayed rows `[0, 32)` of
    /// random state and integer gradients, frozen gains `[32, 40)` (`w =
    /// 1.0`, `m = v = 0`, `N = 0`), then padding (all 0). `forge` replaces
    /// the inputs of 1 row before the chunk packs, so every record and heap
    /// node stays consistent.
    fn c18_chunk(forge: Option<(usize, lr::B3ParamIn)>) -> (StepIn, DecayMode, Vec<LeanParamRecord>) {
        let st = StepIn { hyper: hyper(2, RECIPE), c: fb(0.5), s_t: 3 };
        let mode = DecayMode::MixedDecay(RowSet::Interval { lo: 0, hi: C18_GAIN.0 });
        let zero = lr::GradInt { n: 0, e_g: 0 };
        let mut r = SplitMix(0x0E57_C18F);
        let mut ps = Vec::with_capacity(ROWS);
        for x in 0..ROWS as u64 {
            let p = if x < C18_GAIN.0 {
                let mut tries = 0;
                loop {
                    tries += 1;
                    assert!(tries < 1000, "c18 row {x} does not pack");
                    let q = typical(&mut r);
                    let g = lr::GradInt { n: gl::from_i64(r.signed(1 << 20)), e_g: -30 };
                    let p = lr::B3ParamIn { w: q.w, m: q.m, v: q.v, g, g_scat: None, dmask: true };
                    if lr::pack_b3_record(&p, (0, 0), &st).is_ok() {
                        break p;
                    }
                }
            } else {
                let w = if x < C18_GAIN.1 { ONE } else { 0 };
                lr::B3ParamIn { w, m: 0, v: 0, g: zero, g_scat: None, dmask: false }
            };
            ps.push(p);
        }
        if let Some((x, p)) = forge {
            ps[x] = p;
        }
        let (recs, _) = lr::pack_b3_chunk(&ps, |_| st).expect("the chunk packs");
        (st, mode, recs)
    }

    fn c18_columns(circ: &OptLeanCircuit, recs: &[LeanParamRecord]) -> Vec<Vec<B>> {
        let rows: Vec<Vec<u64>> = recs.iter().map(|r| b3_atoms_of(OptForm::B3Dense, r)).collect();
        (0..circ.nf())
            .map(|a| {
                let s = circ.atoms[a];
                (0..1usize << s.log_size).map(|c| B::from(rows[c << (K - s.log_size as usize)][a])).collect()
            })
            .collect()
    }

    /// (author: Deepak Buddha) Chunk-18 `GainFrozen` and the padding guard: 11
    /// degree-1 gates on 2 interval selectors inside the `kc2` limits, round
    /// degrees unchanged; the honest chunk proves and verifies in the full and
    /// the `kc2` binding. 4 forged rows, each a consistent record that the
    /// chunk without the guard accepts (`N != 0` or `w != 1.0` on a gain row,
    /// `N != 0` or `w != 0` on a padding row), refuse at their gate and at
    /// sigma; the paired mutant without the gates they break accepts.
    #[test]
    fn b3_gain_frozen_and_padding_guard_refuse_tampered_rows() {
        let gain = RowSet::Interval { lo: C18_GAIN.0, hi: C18_GAIN.1 };
        let pad = RowSet::Interval { lo: C18_GAIN.1, hi: ROWS as u64 };
        let place = OptLeanPlacement::stand_in_form(OptForm::B3Dense, K, DATA, MASK, 0);
        let (st, mode, recs) = c18_chunk(None);
        let bare = build_opt_b3_dense_circuit(&pubs_of(&st.hyper), &mode, K, &place).expect("build");
        let mut circ = bare.clone();
        circ.attach_gain_frozen(gain.clone(), pad.clone()).expect("attach");
        let new0 = bare.gates.len();
        assert_eq!(circ.gates.len(), N_GATES_B3_DENSE + N_FAC_GATES + N_GAIN_FROZEN_GATES + N_PAD_GATES);
        assert_eq!((circ.nf(), circ.lookups.len()), (bare.nf(), bare.lookups.len()));
        assert!(circ.gates[new0..].iter().all(|g| g.poly.degree() == 1 && g.op == LeanOp::Gain));
        let csr = circ.csr();
        csr.check_gpu_limits().expect("kc2 limits");
        let kinds: Vec<GateSel> = csr.sels.iter().map(|s| s.kind).collect();
        assert_eq!(kinds, [GateSel::Dmask, GateSel::NotDmask, GateSel::Gain, GateSel::Pad]);
        assert!(csr.sels.iter().all(|s| matches!(s.sel, Selector::Interval { .. })));
        assert_eq!(resolve_plan(K, circ.nf(), &circ.zc_gates(), MaskPlan::Last).unwrap().degs, vec![3, 3, 3, 3, 3, 5]);

        let mut evals = 0;
        for (x, rec) in recs.iter().enumerate() {
            let v = b3_atoms_of(OptForm::B3Dense, rec);
            let at = |a: usize| B::from(v[a]);
            assert_eq!(circ.check_row(x, &at), Ok(circ.order.len()), "honest row {x}");
            for g in circ.gates[new0..].iter().filter(|g| circ.sel_on(g.sel, x)) {
                assert!(g.poly.eval(&at).is_zero(), "honest row {x}");
                evals += 1;
            }
        }
        assert_eq!(evals, 7 * 8 + 4 * 24, "binding evals of the 11 gates");
        let cols = c18_columns(&circ, &recs);
        for (bind, st) in [("full", circ.statement(MaskPlan::Last).unwrap()), ("kc2", circ.kc2_statement(MaskPlan::Last).unwrap())] {
            let (cells, pf) = prove(&st, &cols, 1200);
            assert_eq!(verdict(&st, &cells, &pf), Ok(1 + circ.nf()), "honest chunk 18 {bind}");
        }

        let zero = lr::GradInt { n: 0, e_g: 0 };
        let int = |n: i64| lr::GradInt { n: gl::from_i64(n), e_g: -30 };
        let p = |w: u32, g: lr::GradInt| lr::B3ParamIn { w, m: 0, v: 0, g, g_scat: None, dmask: false };
        let g0 = N_GAIN_FROZEN_GATES as u16;
        let forgeries = [
            ("N != 0 on a padding row", 45usize, p(0, int(12_345)), g0, 1usize),
            ("N != 0 on a gain row", 34, p(ONE, int(-777)), 0, 4),
            ("w = 0.5 on a gain row", 36, p(fb(0.5), zero), 1, 2),
            ("w = 0.25 on a padding row", 50, p(fb(0.25), zero), g0 + 1, 1),
        ];
        let full = circ.statement(MaskPlan::Last).unwrap();
        for (i, (what, x, forged, want_ref, n_broken)) in forgeries.into_iter().enumerate() {
            let (_, _, recs_f) = c18_chunk(Some((x, forged)));
            for (y, rec) in recs_f.iter().enumerate() {
                let v = b3_atoms_of(OptForm::B3Dense, rec);
                assert_eq!(bare.check_row(y, &|a| B::from(v[a])), Ok(bare.order.len()), "{what}: bare row {y}");
                if y != x {
                    assert_eq!(circ.check_row(y, &|a| B::from(v[a])), Ok(circ.order.len()), "{what}: row {y}");
                }
            }
            let v = b3_atoms_of(OptForm::B3Dense, &recs_f[x]);
            let at = |a: usize| B::from(v[a]);
            let e = circ.check_row(x, &at).unwrap_err();
            assert_eq!((e.op, e.site, e.ref_index), (LeanOp::Gain, RowSite::Gate(GateFam::Link), want_ref), "{what}");
            let broken: Vec<usize> =
                (new0..circ.gates.len()).filter(|&gi| circ.sel_on(circ.gates[gi].sel, x) && !circ.gates[gi].poly.eval(&at).is_zero()).collect();
            assert_eq!(broken.len(), n_broken, "{what}: broken gates {broken:?}");
            let cols_f = c18_columns(&circ, &recs_f);
            let (cells, pf) = prove(&full, &cols_f, 1210 + 2 * i as u64);
            assert_eq!(verdict(&full, &cells, &pf), Err(sig()), "{what}");
            let mut gates = circ.zc_gates();
            broken.iter().rev().for_each(|&gi| {
                gates.remove(gi);
            });
            let stm = ZcStatement::with_atoms(MASK, circ.place.mask_base, K, circ.atoms.clone(), gates, MaskPlan::Last).unwrap();
            let (cells, pf) = prove(&stm, &cols_f, 1211 + 2 * i as u64);
            assert_eq!(verdict(&stm, &cells, &pf), Ok(1 + circ.nf()), "{what}: the mutant without its gates accepts");
        }

        let t7 = build_opt_lean_circuit(&pubs_of(&st.hyper), &mode, K, &OptLeanPlacement::stand_in(K, DATA, MASK)).unwrap();
        let refuse = |c: &OptLeanCircuit, g: RowSet, q: RowSet, what: &str| {
            let e = c.clone().attach_gain_frozen(g, q).unwrap_err();
            assert!(e.starts_with(NAME_OL_MODE), "{what}: {e}");
        };
        refuse(&t7, gain.clone(), pad.clone(), "T7 form");
        refuse(&circ, gain.clone(), pad.clone(), "attached twice");
        refuse(&bare, RowSet::Interval { lo: 16, hi: 40 }, pad.clone(), "a decayed gain row");
        refuse(&bare, gain.clone(), RowSet::Interval { lo: 36, hi: 64 }, "a gain row in the padding");
        refuse(&bare, gain.clone(), RowSet::Interval { lo: 0, hi: 64 }, "padding of every row");
        refuse(&bare, RowSet::Interval { lo: 40, hi: 40 }, pad.clone(), "an empty gain set");
        println!(
            "OLG B.3 GainFrozen: 11 gates, {evals} binding evals = 0, honest chunk proves (full, kc2); 4/4 forged rows \
             refused at their gate and at sigma; 4 paired mutants accept; 6 build refusals"
        );
    }
}
