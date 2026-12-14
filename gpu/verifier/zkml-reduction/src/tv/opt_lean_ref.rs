//! Stage C.2 lean packed per-parameter optimizer record (A10 + A9 + A11).
//! Author: Deepak Buddha.
//!
//! One record per parameter holds the cells of 21 gadgets in a fixed column
//! order: the unpacks of `w`, `m`, `v` (sign 0) and `g`; the A10 leaf square
//! `g_sq = g g` and clip `g1 = g c`; the 15 A9 ops in the declared order (`w1 =
//! w fac`, `t1 = b1 m`, `t2 = omb1 g1`, `m1 = t1 + t2`, `gg = g1 g1`, `t3 = b2
//! v`, `t4 = omb2 gg`, `v1 = t3 + t4`, `sv = sqrt v1`, `dd = sv / bc2s`, `den =
//! dd + eps`, `u = m1 / den`, `t5 = negstep u`, `w2 = w1 + t5`, with `fac =
//! dmask ? wdfac : 1`); and the A11 cast of the input `w` to OCP E4M3 at the
//! per-tensor scale `2^s_T`, `s_T in [-9, 126]` (RNE, saturate to 448), with its
//! decoded field value `code.to_field() 2^-s_T`.
//!
//! [`pack_param_record`] fills the cells from integer semantics.
//! [`check_param_record_constraints`] reads the cells as GF(p) elements only:
//! every gate is a polynomial of degree <= 2 in cells and atoms that must
//! vanish, and every lookup leaf is affine in the cells. A leaf is a range
//! `[0, 2^b)` with `b <= 24` (region 0 of the RG table holds `b = 24`, region 1
//! the narrow widths) or the key of a power-of-2 tuple block of region 1. The
//! check returns the leaf values (the key, for a tuple) in column order.
//!
//! Each RNE op runs the KC2 lean core: the shift `D` and its powers come from 1
//! tuple lookup, `N P_L = q 2^D + G 2^(D-1) + rlo` holds with limb ranges, and
//! sticky, rounding, carry and exponent gates fix the output. The P0-1 wrap
//! guard is the tuple column `Qcap = 2^min(24, max(62 - D, 0))` with `q < Qcap`
//! on the mul cores (the only cores with `D >= 39`). Every other core has `D <=
//! 28` and `q < 2^24`, and every front bounds `N < 2^53`, so `L <= 62` and no
//! term wraps. The cast-in core has `D <= 63`, the Qcap column of the D63
//! block and `N < 2^62` by its front limbs, so `q 2^D < 2^62` and `G 2^(D-1) +
//! rlo < 2^63`.
//!
//! The B.3 forms ([`OptForm::B3Dense`], [`OptForm::B3Embed`]) replace the `g`
//! unpack with the cast-in of the exact integer gradient `N` (`|N| < 2^62`)
//! at the committed cell `e_G` (on the tied embedding: 2 legs, `dU` and the
//! scatter, and their FP32 sum), and add 1 A10 heap node after the leaf
//! square: [`pack_b3_record`], [`pack_b3_chunk`], [`check_b3_record_constraints`].
//!
//! Not in the T7 record: the cast-in of the wide gradient (`g` enters as an
//! FP32 word) and the A10 tree adds. Not in any form: the heap tie of the tree
//! copies, the A10 tail (`c` and `s_T` are atoms that the tail checks), the
//! tie of `e_G` to the O_tail floors and the A17 scale argument.

#![cfg_attr(not(test), allow(dead_code))]

use super::fp32_rne_ref::{AdamHyper, Refusal, ONE};
use super::gl;
use super::recast_a11_ref::{A11_MAX_SCALE, A11_MIN_SCALE_SAFE};
use std::ops::{Add, Mul, Sub};

const M24: u64 = (1 << 24) - 1;

// ---- Field elements

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct F(u64);

impl F {
    const Z: F = F(0);
    const O: F = F(1);
    fn i(v: i64) -> F {
        F(gl::from_i64(v))
    }
    fn p2(k: i32) -> F {
        F(gl::pow2(k))
    }
}

impl Add for F {
    type Output = F;
    fn add(self, o: F) -> F {
        F(gl::add(self.0, o.0))
    }
}

impl Sub for F {
    type Output = F;
    fn sub(self, o: F) -> F {
        F(gl::sub(self.0, o.0))
    }
}

impl Mul for F {
    type Output = F;
    fn mul(self, o: F) -> F {
        F(gl::mul(self.0, o.0))
    }
}

/// A signed integer as a field element.
fn fi(v: i128) -> F {
    F(v.rem_euclid(gl::P as i128) as u64)
}

fn inv(v: u64) -> u64 {
    gl::inv(v).unwrap_or(0)
}

fn bitlen(n: u64) -> i64 {
    64 - n.leading_zeros() as i64
}

fn xor(a: F, b: F) -> F {
    a + b - F::i(2) * a * b
}

const Z3: [F; 3] = [F::Z, F::Z, F::Z];

// ---- Layout

/// The gadgets of a record, in column order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OpId {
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
    /// The B.3 gadgets; their numbers equal those of `opt_lean_gates::LeanOp`.
    CastIn = 23,
    CastInS,
    GAdd,
    Tree,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Unp4,
    Unp3,
    Mul,
    AddS,
    AddN,
    Sqrt,
    DivK,
    DivS,
    Cast8,
    CastIn,
    Tree,
}

const OPS: [(OpId, Kind); 21] = [
    (OpId::UnpW, Kind::Unp4),
    (OpId::UnpM, Kind::Unp4),
    (OpId::UnpV, Kind::Unp3),
    (OpId::UnpG, Kind::Unp4),
    (OpId::Sq, Kind::Mul),
    (OpId::G1, Kind::Mul),
    (OpId::W1, Kind::Mul),
    (OpId::T1, Kind::Mul),
    (OpId::T2, Kind::Mul),
    (OpId::M1, Kind::AddS),
    (OpId::Gg, Kind::Mul),
    (OpId::T3, Kind::Mul),
    (OpId::T4, Kind::Mul),
    (OpId::V1, Kind::AddN),
    (OpId::Sv, Kind::Sqrt),
    (OpId::Dd, Kind::DivK),
    (OpId::Den, Kind::AddN),
    (OpId::U, Kind::DivS),
    (OpId::T5, Kind::Mul),
    (OpId::W2, Kind::AddS),
    (OpId::A11, Kind::Cast8),
];

/// The B.3 dense record: `CastIn` in place of `UnpG`, the heap node after `Sq`.
const OPS_B3_DENSE: [(OpId, Kind); 22] = [
    (OpId::UnpW, Kind::Unp4),
    (OpId::UnpM, Kind::Unp4),
    (OpId::UnpV, Kind::Unp3),
    (OpId::CastIn, Kind::CastIn),
    (OpId::Sq, Kind::Mul),
    (OpId::Tree, Kind::Tree),
    (OpId::G1, Kind::Mul),
    (OpId::W1, Kind::Mul),
    (OpId::T1, Kind::Mul),
    (OpId::T2, Kind::Mul),
    (OpId::M1, Kind::AddS),
    (OpId::Gg, Kind::Mul),
    (OpId::T3, Kind::Mul),
    (OpId::T4, Kind::Mul),
    (OpId::V1, Kind::AddN),
    (OpId::Sv, Kind::Sqrt),
    (OpId::Dd, Kind::DivK),
    (OpId::Den, Kind::AddN),
    (OpId::U, Kind::DivS),
    (OpId::T5, Kind::Mul),
    (OpId::W2, Kind::AddS),
    (OpId::A11, Kind::Cast8),
];

/// The B.3 tied-embedding record: the 2 cast-in legs and their FP32 sum.
const OPS_B3_EMBED: [(OpId, Kind); 24] = [
    (OpId::UnpW, Kind::Unp4),
    (OpId::UnpM, Kind::Unp4),
    (OpId::UnpV, Kind::Unp3),
    (OpId::CastIn, Kind::CastIn),
    (OpId::CastInS, Kind::CastIn),
    (OpId::GAdd, Kind::AddS),
    (OpId::Sq, Kind::Mul),
    (OpId::Tree, Kind::Tree),
    (OpId::G1, Kind::Mul),
    (OpId::W1, Kind::Mul),
    (OpId::T1, Kind::Mul),
    (OpId::T2, Kind::Mul),
    (OpId::M1, Kind::AddS),
    (OpId::Gg, Kind::Mul),
    (OpId::T3, Kind::Mul),
    (OpId::T4, Kind::Mul),
    (OpId::V1, Kind::AddN),
    (OpId::Sv, Kind::Sqrt),
    (OpId::Dd, Kind::DivK),
    (OpId::Den, Kind::AddN),
    (OpId::U, Kind::DivS),
    (OpId::T5, Kind::Mul),
    (OpId::W2, Kind::AddS),
    (OpId::A11, Kind::Cast8),
];

fn kind_of(op: OpId) -> Kind {
    match op {
        OpId::CastIn | OpId::CastInS => Kind::CastIn,
        OpId::GAdd => Kind::AddS,
        OpId::Tree => Kind::Tree,
        _ => OPS[op as usize].1,
    }
}

/// The record forms: T7 (the gradient enters as an FP32 word), B.3 dense and
/// B.3 tied embedding (the cast-in of the integer gradient, the heap node).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OptForm {
    T7,
    B3Dense,
    B3Embed,
}

impl OptForm {
    fn ops(self) -> &'static [(OpId, Kind)] {
        match self {
            OptForm::T7 => &OPS,
            OptForm::B3Dense => &OPS_B3_DENSE,
            OptForm::B3Embed => &OPS_B3_EMBED,
        }
    }

    /// Committed cells of 1 record.
    pub const fn cells(self) -> usize {
        match self {
            OptForm::T7 => CELLS_PER_PARAM,
            OptForm::B3Dense => B3_DENSE_CELLS,
            OptForm::B3Embed => B3_EMBED_CELLS,
        }
    }

    /// RG lookup leaves of 1 record.
    pub const fn lookups(self) -> usize {
        match self {
            OptForm::T7 => LOOKUPS_PER_PARAM,
            OptForm::B3Dense => B3_DENSE_LOOKUPS,
            OptForm::B3Embed => B3_EMBED_LOOKUPS,
        }
    }
}

/// The power-of-2 tuple blocks in region 1 of the RG table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Tag {
    /// `D -> (2^(D-1) - 1, [D >= 1], Qcap)`, `D` in `0..=49` (mul cores).
    D49,
    /// `D -> (2^(D-1) - 1, [D >= 1])`, `D` in `0..=28` (add cores).
    D28,
    /// As [`Tag::D28`] for `D` in `0..=27` (the `u` divide core).
    D27,
    /// As [`Tag::D28`] for `D` in `0..=25` (the A11 core).
    D25,
    /// `Lsh -> 2^Lsh`, `Lsh` in `0..=24`.
    Lsh,
    /// `dc -> 2^dc`, `dc` in `0..=27` (add alignment).
    Dc,
    /// `k -> (2^k, 2^min(24, 53 - k))`, `k` in `0..=52` (sqrt normalization).
    SqK,
    /// `d -> (2^d, 2^min(24, 51 - d))`, `d` in `2..=49` (divide shift).
    DivD,
    /// `kappa -> 2^kappa mod p`, `kappa` in `-135..=14`, key `kappa + 135`.
    Dec8,
    /// As [`Tag::D49`] for `D` in `0..=63` (the cast-in core of B.3).
    D63,
}

/// Where a lookup leaf goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LookupKind {
    /// The value is in `[0, 2^b)`.
    Range(u8),
    /// The wrap guard `Qcap - 1 - q` in `[0, 2^24)`.
    QBound,
    /// The key and value columns are an entry of the block.
    Tuple(Tag),
}

/// The A11 scale range `s_T in [-9, 126]` (the wrap-safe range of A11).
const ST_MIN: i64 = A11_MIN_SCALE_SAFE as i64;
const ST_MAX: i64 = A11_MAX_SCALE as i64;
/// `kappa = e8 + 1 - h - 10 - s_T` spans `[-9 - ST_MAX, 5 - ST_MIN]`.
const DEC8_LO: i64 = -9 - ST_MAX;
const DEC8_HI: i64 = 5 - ST_MIN;
const DEC8_OFF: i64 = -DEC8_LO;

const _: () = assert!(ST_MIN == -9 && ST_MAX == 126);
const _: () = assert!(DEC8_LO == -135 && DEC8_HI == 14 && DEC8_HI - DEC8_LO + 1 == 150);

/// The value columns of a tuple block entry, `None` off the block.
fn tuple_entry(tag: Tag, key: i64) -> Option<[u64; 3]> {
    let pow = |k: i64| gl::pow2(k as i32);
    let dtab = |dmax: i64, qc: bool| {
        (0..=dmax).contains(&key).then(|| {
            let hfm1 = if key == 0 { 0 } else { (1u64 << (key - 1)) - 1 };
            let qcap = if qc { 1u64 << (62 - key).clamp(0, 24) } else { 0 };
            [hfm1, (key != 0) as u64, qcap]
        })
    };
    match tag {
        Tag::D49 => dtab(49, true),
        Tag::D28 => dtab(28, false),
        Tag::D27 => dtab(27, false),
        Tag::D25 => dtab(25, false),
        Tag::Lsh => (0..=24).contains(&key).then(|| [pow(key), 0, 0]),
        Tag::Dc => (0..=27).contains(&key).then(|| [pow(key), 0, 0]),
        Tag::SqK => (0..=52).contains(&key).then(|| [pow(key), 1u64 << (53 - key).min(24), 0]),
        Tag::DivD => (2..=49).contains(&key).then(|| [pow(key), 1u64 << (51 - key).min(24), 0]),
        Tag::Dec8 => (DEC8_LO..=DEC8_HI).contains(&key).then(|| [pow(key), 0, 0]),
        Tag::D63 => dtab(63, true),
    }
}

/// `(member, reported value)` of 1 leaf.
fn lookup_ok(kind: LookupKind, key: F, vals: [F; 3]) -> (bool, u64) {
    match kind {
        LookupKind::Range(b) => (key.0 < 1u64 << b, key.0),
        LookupKind::QBound => (key.0 < 1u64 << 24, key.0),
        LookupKind::Tuple(tag) => {
            let k = gl::to_i64(key.0);
            match tuple_entry(tag, k) {
                Some(e) if e == [vals[0].0, vals[1].0, vals[2].0] => {
                    (true, (if tag == Tag::Dec8 { k + DEC8_OFF } else { k }) as u64)
                }
                _ => (false, key.0),
            }
        }
    }
}

/// A gate family (the unit the constraint mutants switch off).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Fam {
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
}

/// Where a check refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Site {
    /// Cell count or a non-canonical cell or atom.
    Shape,
    /// A public word outside the lean domain.
    PublicDomain,
    /// An A10 tail atom (`c`, `s_T`) outside its domain.
    AtomDomain,
    Gate(Fam),
    Range(u8),
    QBound,
    Tuple(Tag),
}

/// The first refusal of a check: op, site, leaf or gate index, value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LeanRefusal {
    pub op: Option<OpId>,
    pub site: Site,
    pub index: usize,
    pub value: u64,
}

/// Planted constraint mutants of the checker.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mutant {
    Spec,
    /// Drop the `q < Qcap` wrap-guard leaves.
    SkipQBound,
    /// Drop the carry gates (`carry` a bit, `carry f = 0`, `carry (1 - h) = 0`).
    SkipCarry,
    /// Drop the sign gates of the signed adds and of the A11 code.
    SkipSign,
    /// Drop the atom bridges.
    SkipLink,
}

impl Mutant {
    fn skips(self, fam: Fam) -> bool {
        matches!(
            (self, fam),
            (Mutant::SkipCarry, Fam::Carry) | (Mutant::SkipSign, Fam::Sign) | (Mutant::SkipLink, Fam::Link)
        )
    }
}

/// A pack refusal: an FP32 refusal by name, a word outside the lean domain, or
/// a value with no witness of the lean form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeanError {
    Fp32(Refusal),
    Domain(&'static str),
    Witness(&'static str),
}

// ---- Core shapes and the compile-time budget

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CoreCfg {
    tag: Tag,
    /// Output significand bits: 24 (FP32) or 4 (E4M3).
    mw: u32,
    dmax: u32,
    cl: bool,
    qc: bool,
    ls: bool,
    /// `N_lo` is a front cell with its own range leaf (the cast-in `m0`).
    nlo_ext: bool,
    ex: bool,
    /// The zero-dividend exponent cell `E_u = eraw + zx (1 - eraw)`.
    eu: bool,
    /// The front's `[N = 0]` releases the shift-consistency gate.
    zesc: bool,
    elook: bool,
    rbits: u32,
}

const CM: CoreCfg = CoreCfg {
    tag: Tag::D49,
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
    tag: Tag::D28,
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
    tag: Tag::D27,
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
    tag: Tag::D25,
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
/// The cast-in core: `D <= 63` so the clamp is exact for every `N < 2^62`.
const CC: CoreCfg = CoreCfg {
    tag: Tag::D63,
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

const fn n1(x: bool) -> usize {
    x as usize
}

const fn core_cells(c: CoreCfg) -> usize {
    let r = if c.rbits > 48 {
        5
    } else if c.rbits > 24 {
        3
    } else {
        1
    };
    let ls = if c.nlo_ext { 2 } else { 3 };
    3 + n1(c.qc) + ls * n1(c.ls) + n1(c.eu) + 4 + r + 2 + n1(c.ex) + 1 + n1(c.cl) + 4
}

const fn core_looks(c: CoreCfg) -> usize {
    let r = if c.rbits > 48 {
        6
    } else if c.rbits > 24 {
        4
    } else {
        2
    };
    let ls = if c.nlo_ext { 1 } else { 2 };
    1 + n1(c.qc) + ls * n1(c.ls) + 1 + r + 1 + n1(c.elook) + 1
}

const F_AS: usize = 18;
const F_AN: usize = 10;
const F_SQ: usize = 10;
const F_DK: usize = 4;
const F_DS: usize = 10;
const F_8: usize = 8;
/// Cast-in front `neg mag m0 m1 zN invN`, after the `e_G` cell.
const F_C: usize = 6;
/// Heap node: the 6 child copies `l_e l_f l_h r_e r_f r_h`.
const F_KIDS: usize = 6;
const C2_CELLS: usize = 9;
const C2_LOOKS: usize = 3;

const fn front_cells(k: Kind) -> usize {
    match k {
        Kind::AddS => F_AS,
        Kind::AddN => F_AN,
        Kind::Sqrt => F_SQ,
        Kind::DivK => F_DK,
        Kind::DivS => F_DS,
        Kind::CastIn => 1 + F_C,
        Kind::Tree => F_KIDS + F_AN,
        _ => 0,
    }
}

/// `(cells, lookups)` of 1 gadget.
const fn kind_cost(k: Kind) -> (usize, usize) {
    match k {
        Kind::Unp4 => (4, 3),
        Kind::Unp3 => (3, 3),
        Kind::Mul => (core_cells(CM), core_looks(CM)),
        Kind::AddS => (F_AS + core_cells(CA), 4 + core_looks(CA)),
        Kind::AddN => (F_AN + core_cells(CN), 4 + core_looks(CN)),
        Kind::Sqrt => (F_SQ + C2_CELLS, 6 + C2_LOOKS),
        Kind::DivK => (F_DK + C2_CELLS, 2 + C2_LOOKS),
        Kind::DivS => (F_DS + core_cells(CD), 5 + core_looks(CD)),
        Kind::Cast8 => (core_cells(C8) + F_8, core_looks(C8) + 2),
        Kind::CastIn => (1 + F_C + core_cells(CC), 3 + core_looks(CC)),
        Kind::Tree => (F_KIDS + F_AN + core_cells(CN), 4 + core_looks(CN)),
    }
}

const fn totals_of(ops: &[(OpId, Kind)]) -> (usize, usize) {
    let (mut c, mut l, mut i) = (0, 0, 0);
    while i < ops.len() {
        let (a, b) = kind_cost(ops[i].1);
        c += a;
        l += b;
        i += 1;
    }
    (c, l)
}

/// Committed cells per parameter.
pub const CELLS_PER_PARAM: usize = totals_of(&OPS).0;
/// RG lookup leaves per parameter.
pub const LOOKUPS_PER_PARAM: usize = totals_of(&OPS).1;
/// Cells and leaves of a B.3 dense record (`2^19`-row chunks, 510 columns).
pub const B3_DENSE_CELLS: usize = totals_of(&OPS_B3_DENSE).0;
pub const B3_DENSE_LOOKUPS: usize = totals_of(&OPS_B3_DENSE).1;
/// Cells and leaves of a B.3 tied-embedding record (`2^18`-row chunks).
pub const B3_EMBED_CELLS: usize = totals_of(&OPS_B3_EMBED).0;
pub const B3_EMBED_LOOKUPS: usize = totals_of(&OPS_B3_EMBED).1;

const _: () = assert!(CELLS_PER_PARAM <= 490);
const _: () = assert!(LOOKUPS_PER_PARAM <= 234);
const _: () = assert!(B3_DENSE_CELLS <= 510 && B3_DENSE_LOOKUPS <= 222);
const _: () = assert!(B3_EMBED_CELLS <= 1020 && B3_EMBED_LOOKUPS <= 253);
// The cores without the Qcap column cannot wrap: q 2^dmax < 2^62.
const _: () = assert!(CA.dmax + 24 <= 62 && CN.dmax + 24 <= 62 && CD.dmax + 24 <= 62 && C8.dmax + 24 <= 62);
// The cast-in clamp: every N < 2^(dmax - 1) rounds to 0 past the table.
const _: () = assert!(CC.dmax == 63 && CC.rbits == 62 && CC.qc && CC.cl);

/// `eraw = e_G + 150 + CI_ZOFF zN` in the cast-in: a zero gradient keeps its
/// `g` leaf in `[0, 1024)` over the whole declared `e_G` domain.
pub const CI_ZOFF: i64 = 320;
/// The declared `e_G` domain of the cast-in (the B.3 floors span `[-270, 234]`).
pub const CI_EG_MIN: i64 = -512;
pub const CI_EG_MAX: i64 = 512;
// A zero gradient has a shift in [0, 63] with g in [0, 1024): eraw in [-62, 1024].
const _: () = assert!(CI_EG_MIN + 150 + CI_ZOFF >= -62 && CI_EG_MAX + 150 + CI_ZOFF <= 1024);

// ---- Constraint evaluation (field elements only)

trait Sink {
    fn wants(&self, _op: OpId) -> bool {
        true
    }
    fn mark(&mut self, _op: OpId, _at: usize) {}
    fn gate(&mut self, op: OpId, fam: Fam, v: F);
    fn look(&mut self, op: OpId, kind: LookupKind, key: F, vals: [F; 3]);
}

struct CheckSink {
    mutant: Mutant,
    only: Option<OpId>,
    gates_only: bool,
    ng: usize,
    nl: usize,
    err: Option<LeanRefusal>,
    values: Vec<u64>,
}

impl Sink for CheckSink {
    fn wants(&self, op: OpId) -> bool {
        self.only.is_none_or(|o| o == op)
    }
    fn gate(&mut self, op: OpId, fam: Fam, v: F) {
        let i = self.ng;
        self.ng += 1;
        if self.err.is_some() || !self.wants(op) || self.mutant.skips(fam) {
            return;
        }
        if v != F::Z {
            self.err = Some(LeanRefusal { op: Some(op), site: Site::Gate(fam), index: i, value: v.0 });
        }
    }
    fn look(&mut self, op: OpId, kind: LookupKind, key: F, vals: [F; 3]) {
        let i = self.nl;
        self.nl += 1;
        if !self.wants(op) {
            return;
        }
        let (ok, val) = lookup_ok(kind, key, vals);
        self.values.push(val);
        if ok || self.err.is_some() || self.gates_only {
            return;
        }
        if self.mutant == Mutant::SkipQBound && kind == LookupKind::QBound {
            return;
        }
        let site = match kind {
            LookupKind::Range(b) => Site::Range(b),
            LookupKind::QBound => Site::QBound,
            LookupKind::Tuple(t) => Site::Tuple(t),
        };
        self.err = Some(LeanRefusal { op: Some(op), site, index: i, value: key.0 });
    }
}

struct Cur<'a> {
    c: &'a [u64],
    i: usize,
}

impl Cur<'_> {
    fn n(&mut self) -> F {
        let v = F(self.c[self.i]);
        self.i += 1;
        v
    }
}

/// An FP32 value as cells: `M = f + 2^23 h`, `E = e + 1 - h = max(e, 1)`.
#[derive(Clone, Copy)]
struct Fv {
    s: F,
    e: F,
    f: F,
    h: F,
}

impl Fv {
    fn public(w: u32) -> Fv {
        let x = Iv::of(w);
        Fv { s: F(x.s as u64), e: F(x.e as u64), f: F(x.f as u64), h: F(x.h() as u64) }
    }
    fn m(&self) -> F {
        self.f + self.h * F::p2(23)
    }
    fn ee(&self) -> F {
        self.e + F::O - self.h
    }
    fn key(&self) -> F {
        self.e * F::p2(23) + self.f
    }
    fn word(&self) -> F {
        self.s * F::p2(31) + self.key()
    }
}

/// The public words of a record (lean domain checked).
#[derive(Clone, Copy)]
struct Pubs {
    fac: u32,
    b1: u32,
    omb1: u32,
    b2: u32,
    omb2: u32,
    bc2s: u32,
    eps: u32,
    negstep: u32,
}

fn exp_of(w: u32) -> u32 {
    (w >> 23) & 0xFF
}

fn normal_le150(w: u32) -> bool {
    (1..=150).contains(&exp_of(w))
}

/// `c` in (0, 1] and normal (the A10 tail gives a normal `c`).
fn c_ok(c: u32) -> bool {
    c >> 31 == 0 && exp_of(c) >= 1 && c <= ONE
}

/// The lean domain of the public words: every multiplier is normal with an
/// exponent field <= 150 (so a zero operand keeps `D >= 0`), `wdfac` and the
/// beta words are positive (`lr wd < 1`, so the sign of `w1` is the sign of
/// `w`), `bc2s` is in (0, 1] (so `dd` keeps `D = 2`), `eps > 0`.
fn lean_pubs(ctx: &LeanCtx) -> Result<Pubs, &'static str> {
    let h = &ctx.hyper;
    let fac = if ctx.dmask { h.wdfac } else { ONE };
    let posn = |x: u32| x >> 31 == 0 && normal_le150(x);
    if !(posn(h.wdfac) && posn(fac)) {
        return Err("wdfac must be a positive normal with exponent field <= 150");
    }
    if !(posn(h.b1) && posn(h.omb1) && posn(h.b2) && posn(h.omb2)) {
        return Err("beta words must be positive normals");
    }
    if !normal_le150(h.negstep) {
        return Err("negstep must be normal with exponent field <= 150");
    }
    if !(h.bc2s >> 31 == 0 && exp_of(h.bc2s) >= 1 && h.bc2s <= ONE) {
        return Err("bc2s must be a normal in (0, 1]");
    }
    if !(h.eps >> 31 == 0 && h.eps != 0 && exp_of(h.eps) != 255) {
        return Err("eps must be finite and above 0");
    }
    Ok(Pubs {
        fac,
        b1: h.b1,
        omb1: h.omb1,
        b2: h.b2,
        omb2: h.omb2,
        bc2s: h.bc2s,
        eps: h.eps,
        negstep: h.negstep,
    })
}

fn atom_domain(a: &Atoms) -> Result<(), &'static str> {
    if !(1..=127).contains(&a.c_e) || a.c_f >= 1 << 23 || (a.c_e == 127 && a.c_f != 0) {
        return Err("c must be a normal in (0, 1]");
    }
    if !(ST_MIN..=ST_MAX).contains(&gl::to_i64(a.s_t)) {
        return Err("s_T outside [-9, 126]");
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct CoreInF {
    n: F,
    eraw: F,
    ex: F,
    zesc: F,
    zx: F,
    /// `N_lo` of a core with `nlo_ext` (0 otherwise).
    nlo: F,
}

impl CoreInF {
    fn of(n: F, eraw: F) -> CoreInF {
        CoreInF { n, eraw, ex: F::Z, zesc: F::Z, zx: F::Z, nlo: F::Z }
    }
}

#[derive(Clone, Copy)]
struct CoreOutF {
    e: F,
    f: F,
    h: F,
    dpos: F,
    q: F,
}

/// The KC2 lean core. Cell order: `Dpos HfM1 nz [Qcap] [Lsh P_L [N_lo]] [E_u]
/// lsb q1 hq G r0 [r1 [r2] s0 [s1]] Sr invr [S] t_sl [cl] carry e f h`.
fn ev_core<S: Sink>(cfg: CoreCfg, cur: &mut Cur<'_>, sk: &mut S, op: OpId, inp: CoreInF) -> CoreOutF {
    let one = F::O;
    let dpos = cur.n();
    let hfm1 = cur.n();
    let nz = cur.n();
    let qcap = if cfg.qc { cur.n() } else { F::Z };
    let (mut lsh, mut pl, mut nlo) = (F::Z, one, F::Z);
    if cfg.ls {
        lsh = cur.n();
        pl = cur.n();
        nlo = if cfg.nlo_ext { inp.nlo } else { cur.n() };
    }
    let er = if cfg.eu { cur.n() } else { inp.eraw };
    let lsb = cur.n();
    let q1 = cur.n();
    let hq = cur.n();
    let gb = cur.n();
    let r0 = cur.n();
    let (mut r1, mut r2, mut s0, mut s1) = (F::Z, F::Z, F::Z, F::Z);
    if cfg.rbits > 24 {
        r1 = cur.n();
        if cfg.rbits > 48 {
            r2 = cur.n();
        }
        s0 = cur.n();
        if cfg.rbits > 48 {
            s1 = cur.n();
        }
    }
    let sr = cur.n();
    let invr = cur.n();
    let s = if cfg.ex { cur.n() } else { sr };
    let tsl = cur.n();
    let cl = if cfg.cl { cur.n() } else { F::Z };
    let carry = cur.n();
    let e = cur.n();
    let f = cur.n();
    let h = cur.n();
    let half = F::p2(cfg.mw as i32 - 1);
    let q = lsb + q1 + q1 + half * hq;
    let out = CoreOutF { e, f, h, dpos, q };
    if !sk.wants(op) {
        return out;
    }
    let hf = hfm1 + nz;
    let pd = hf + hf + one - nz;
    let rlo = r0 + F::p2(24) * r1 + F::p2(48) * r2;
    let d = dpos - lsh;
    let g = d - one + er;
    let esc = if cfg.zesc { inp.zesc } else { F::Z };

    if cfg.eu {
        sk.gate(op, Fam::Front, er - inp.eraw - inp.zx * (one - inp.eraw));
    }
    sk.gate(op, Fam::Split, inp.n * pl - (q * pd + gb * hf + rlo));
    sk.gate(op, Fam::Split, gb * (one - nz));
    for x in [lsb, hq, gb, sr, h] {
        sk.gate(op, Fam::Bool, x * (one - x));
    }
    if cfg.ls {
        sk.gate(op, Fam::Norm, lsh * dpos);
        sk.gate(op, Fam::Norm, lsh * (inp.n - nlo));
    }
    sk.gate(op, Fam::Norm, g * (one - hq - cl - esc));
    if cfg.cl {
        sk.gate(op, Fam::Bool, cl * (one - cl));
        sk.gate(op, Fam::Norm, cl * hq);
        sk.gate(op, Fam::Norm, cl * (dpos - F::i(cfg.dmax as i64)));
    }
    sk.gate(op, Fam::Sticky, rlo * invr - sr);
    sk.gate(op, Fam::Sticky, rlo * (one - sr));
    if cfg.ex {
        sk.gate(op, Fam::Sticky, s - (sr + inp.ex - sr * inp.ex));
    }
    sk.gate(op, Fam::Round, tsl - s * lsb);
    sk.gate(op, Fam::Round, f + half * h - (q + gb * (s + lsb - tsl) - half * carry));
    sk.gate(op, Fam::Carry, carry * (one - carry));
    sk.gate(op, Fam::Carry, carry * f);
    sk.gate(op, Fam::Carry, carry * (one - h));
    sk.gate(op, Fam::Exp, e - h * (er + d + carry));

    sk.look(op, LookupKind::Tuple(cfg.tag), dpos, [hfm1, nz, qcap]);
    if cfg.qc {
        sk.look(op, LookupKind::QBound, qcap - one - q, Z3);
    }
    if cfg.ls {
        sk.look(op, LookupKind::Tuple(Tag::Lsh), lsh, [pl, F::Z, F::Z]);
        if !cfg.nlo_ext {
            sk.look(op, LookupKind::Range(24), nlo, Z3);
        }
    }
    sk.look(op, LookupKind::Range((cfg.mw - 2) as u8), q1, Z3);
    if cfg.rbits > 48 {
        let top = (cfg.rbits - 48) as u8;
        sk.look(op, LookupKind::Range(24), r0, Z3);
        sk.look(op, LookupKind::Range(24), r1, Z3);
        sk.look(op, LookupKind::Range(top), r2, Z3);
        sk.look(op, LookupKind::Range(24), s0, Z3);
        sk.look(op, LookupKind::Range(24), s1, Z3);
        sk.look(op, LookupKind::Range(top), (hfm1 - rlo - s0 - F::p2(24) * s1) * F::p2(-48), Z3);
    } else if cfg.rbits > 24 {
        let top = (cfg.rbits - 24) as u8;
        sk.look(op, LookupKind::Range(24), r0, Z3);
        sk.look(op, LookupKind::Range(top), r1, Z3);
        sk.look(op, LookupKind::Range(24), s0, Z3);
        sk.look(op, LookupKind::Range(top), (hfm1 - rlo - s0) * F::p2(-24), Z3);
    } else {
        sk.look(op, LookupKind::Range(24), r0, Z3);
        sk.look(op, LookupKind::Range(24), hfm1 - rlo, Z3);
    }
    sk.look(op, LookupKind::Range((cfg.mw - 1) as u8), f, Z3);
    if cfg.elook {
        sk.look(op, LookupKind::Range(8), F::i(254) - e, Z3);
    }
    sk.look(op, LookupKind::Range(10), g + F::i(1024) * cl, Z3);
    out
}

/// Unpack: `[s] e f h`; the bridge to the word atom.
fn ev_unp<S: Sink>(cur: &mut Cur<'_>, sk: &mut S, op: OpId, signed: bool, atom: F) -> Fv {
    sk.mark(op, cur.i);
    let s = if signed { cur.n() } else { F::Z };
    let e = cur.n();
    let f = cur.n();
    let h = cur.n();
    let x = Fv { s, e, f, h };
    if sk.wants(op) {
        let one = F::O;
        if signed {
            sk.gate(op, Fam::Bool, s * (one - s));
        }
        sk.gate(op, Fam::Bool, h * (one - h));
        sk.gate(op, Fam::Unpack, e * (one - h));
        sk.gate(op, Fam::Link, atom - x.word());
        sk.look(op, LookupKind::Range(23), f, Z3);
        sk.look(op, LookupKind::Range(8), F::i(254) - e, Z3);
        sk.look(op, LookupKind::Range(8), e - h, Z3);
    }
    x
}

/// Cast-in of the field atom `G` (a signed `|N| < 2^62`) times `2^e_G`.
/// Cells: `e_G neg mag m0 m1 zN invN`, then the D63 core; `m2 = (mag - m0 -
/// 2^24 m1) 2^-48`. Zero is `+0`.
fn ev_castin<S: Sink>(cur: &mut Cur<'_>, sk: &mut S, op: OpId, gatom: F) -> Fv {
    sk.mark(op, cur.i);
    let eg = cur.n();
    let neg = cur.n();
    let mag = cur.n();
    let m0 = cur.n();
    let m1 = cur.n();
    let zn = cur.n();
    let invn = cur.n();
    if sk.wants(op) {
        let one = F::O;
        sk.gate(op, Fam::Bool, neg * (one - neg));
        sk.gate(op, Fam::Link, mag - gatom * (one - neg - neg));
        sk.gate(op, Fam::Front, mag * invn - (one - zn));
        sk.gate(op, Fam::Front, mag * zn);
        sk.gate(op, Fam::Sign, neg * zn);
        sk.look(op, LookupKind::Range(24), m0, Z3);
        sk.look(op, LookupKind::Range(24), m1, Z3);
        sk.look(op, LookupKind::Range(14), (mag - m0 - F::p2(24) * m1) * F::p2(-48), Z3);
    }
    let eraw = eg + F::i(150) + F::i(CI_ZOFF) * zn;
    let o = ev_core(CC, cur, sk, op, CoreInF { zesc: zn, nlo: m0, ..CoreInF::of(mag, eraw) });
    Fv { s: neg, e: o.e, f: o.f, h: o.h }
}

/// `x y` with an affine output sign.
fn ev_mul<S: Sink>(cur: &mut Cur<'_>, sk: &mut S, op: OpId, x: Fv, y: Fv, s: F) -> Fv {
    sk.mark(op, cur.i);
    let inp = CoreInF::of(x.m() * y.m(), x.ee() + y.ee() - F::i(150));
    let o = ev_core(CM, cur, sk, op, inp);
    Fv { s, e: o.e, f: o.f, h: o.h }
}

/// Signed add. Front: `w d0 d1 sa Ea Ma sub big dc P_dc nzMb invMb Mbp N zN
/// invN t_zs s`.
fn ev_add_s<S: Sink>(cur: &mut Cur<'_>, sk: &mut S, op: OpId, x: Fv, y: Fv) -> Fv {
    sk.mark(op, cur.i);
    let w = cur.n();
    let d0 = cur.n();
    let d1 = cur.n();
    let sa = cur.n();
    let ea = cur.n();
    let ma = cur.n();
    let sub = cur.n();
    let big = cur.n();
    let dc = cur.n();
    let pdc = cur.n();
    let nzb = cur.n();
    let invb = cur.n();
    let mbp = cur.n();
    let n = cur.n();
    let zn = cur.n();
    let invn = cur.n();
    let tzs = cur.n();
    let s = cur.n();
    if sk.wants(op) {
        let one = F::O;
        let eb = x.ee() + y.ee() - ea;
        let mb = x.m() + y.m() - ma;
        let d = ea - eb;
        sk.gate(op, Fam::Bool, w * (one - w));
        sk.gate(op, Fam::Front, d0 + F::p2(24) * d1 - ((w + w - one) * (y.key() - x.key()) - w));
        sk.gate(op, Fam::Sign, sa - (x.s + w * (y.s - x.s)));
        sk.gate(op, Fam::Front, ea - (x.ee() + w * (y.ee() - x.ee())));
        sk.gate(op, Fam::Front, ma - (x.m() + w * (y.m() - x.m())));
        sk.gate(op, Fam::Sign, sub - xor(x.s, y.s));
        sk.gate(op, Fam::Bool, big * (one - big));
        sk.gate(op, Fam::Front, dc - (d + big * (F::i(27) - d)));
        sk.gate(op, Fam::Front, mb * invb - nzb);
        sk.gate(op, Fam::Front, mb * (one - nzb));
        sk.gate(op, Fam::Front, mbp - (mb + big * (nzb - mb)));
        sk.gate(op, Fam::Front, n - (ma * pdc + (one - sub - sub) * mbp));
        sk.gate(op, Fam::Front, n * invn - (one - zn));
        sk.gate(op, Fam::Front, n * zn);
        sk.gate(op, Fam::Sign, tzs - zn * sub);
        sk.gate(op, Fam::Sign, s - sa * (one - tzs));
        sk.look(op, LookupKind::Range(24), d0, Z3);
        sk.look(op, LookupKind::Range(7), d1, Z3);
        sk.look(op, LookupKind::Range(8), d - F::i(28) + F::i(256) * (one - big), Z3);
        sk.look(op, LookupKind::Tuple(Tag::Dc), dc, [pdc, F::Z, F::Z]);
    }
    let o = ev_core(CA, cur, sk, op, CoreInF { zesc: zn, ..CoreInF::of(n, ea - dc) });
    Fv { s, e: o.e, f: o.f, h: o.h }
}

/// Add of 2 values of sign 0. Front: `w d0 d1 Ea Ma big dc P_dc nzMb invMb`.
fn ev_add_n<S: Sink>(cur: &mut Cur<'_>, sk: &mut S, op: OpId, x: Fv, y: Fv) -> Fv {
    sk.mark(op, cur.i);
    add_n_body(cur, sk, op, x, y)
}

/// A10 heap node: the copies `l_e l_f l_h r_e r_f r_h` of its 2 children (sign
/// 0; the heap tie binds them to the child nodes), then the sign-0 add.
fn ev_tree<S: Sink>(cur: &mut Cur<'_>, sk: &mut S, op: OpId) -> Fv {
    sk.mark(op, cur.i);
    let k: Vec<F> = (0..F_KIDS).map(|_| cur.n()).collect();
    let l = Fv { s: F::Z, e: k[0], f: k[1], h: k[2] };
    let r = Fv { s: F::Z, e: k[3], f: k[4], h: k[5] };
    add_n_body(cur, sk, op, l, r)
}

fn add_n_body<S: Sink>(cur: &mut Cur<'_>, sk: &mut S, op: OpId, x: Fv, y: Fv) -> Fv {
    let w = cur.n();
    let d0 = cur.n();
    let d1 = cur.n();
    let ea = cur.n();
    let ma = cur.n();
    let big = cur.n();
    let dc = cur.n();
    let pdc = cur.n();
    let nzb = cur.n();
    let invb = cur.n();
    let one = F::O;
    let mb = x.m() + y.m() - ma;
    let n = ma * pdc + mb + big * (nzb - mb);
    if sk.wants(op) {
        let d = ea - (x.ee() + y.ee() - ea);
        sk.gate(op, Fam::Bool, w * (one - w));
        sk.gate(op, Fam::Front, d0 + F::p2(24) * d1 - ((w + w - one) * (y.key() - x.key()) - w));
        sk.gate(op, Fam::Front, ea - (x.ee() + w * (y.ee() - x.ee())));
        sk.gate(op, Fam::Front, ma - (x.m() + w * (y.m() - x.m())));
        sk.gate(op, Fam::Bool, big * (one - big));
        sk.gate(op, Fam::Front, dc - (d + big * (F::i(27) - d)));
        sk.gate(op, Fam::Front, mb * invb - nzb);
        sk.gate(op, Fam::Front, mb * (one - nzb));
        sk.look(op, LookupKind::Range(24), d0, Z3);
        sk.look(op, LookupKind::Range(7), d1, Z3);
        sk.look(op, LookupKind::Range(8), d - F::i(28) + F::i(256) * (one - big), Z3);
        sk.look(op, LookupKind::Tuple(Tag::Dc), dc, [pdc, F::Z, F::Z]);
    }
    let o = ev_core(CN, cur, sk, op, CoreInF::of(n, ea - dc));
    Fv { s: F::Z, e: o.e, f: o.f, h: o.h }
}

/// The fixed-shift core `D = 2` of sqrt and of `dd`: `lsb q1 G rb S t_sl carry
/// e f`, with `hq = h = 1 - zx` and `q_op = 4 q + 2 G + rb`.
#[derive(Clone, Copy)]
struct C2 {
    lsb: F,
    q1: F,
    g: F,
    rb: F,
    s: F,
    tsl: F,
    carry: F,
    e: F,
    f: F,
}

impl C2 {
    fn read(cur: &mut Cur<'_>) -> C2 {
        let lsb = cur.n();
        let q1 = cur.n();
        let g = cur.n();
        let rb = cur.n();
        let s = cur.n();
        let tsl = cur.n();
        let carry = cur.n();
        let e = cur.n();
        let f = cur.n();
        C2 { lsb, q1, g, rb, s, tsl, carry, e, f }
    }
    fn q(&self, zx: F) -> F {
        self.lsb + self.q1 + self.q1 + F::p2(23) * (F::O - zx)
    }
    fn qop(&self, zx: F) -> F {
        F::i(4) * self.q(zx) + self.g + self.g + self.rb
    }
}

fn ev_c2<S: Sink>(sk: &mut S, op: OpId, c: &C2, zx: F, ex: F, eraw: F) {
    let one = F::O;
    let h = one - zx;
    let half = F::p2(23);
    for x in [c.lsb, c.g, c.rb] {
        sk.gate(op, Fam::Bool, x * (one - x));
    }
    sk.gate(op, Fam::Sticky, c.s - (c.rb + ex - c.rb * ex));
    sk.gate(op, Fam::Round, c.tsl - c.s * c.lsb);
    sk.gate(op, Fam::Round, c.f + half * h - (c.q(zx) + c.g * (c.s + c.lsb - c.tsl) - half * c.carry));
    sk.gate(op, Fam::Carry, c.carry * (one - c.carry));
    sk.gate(op, Fam::Carry, c.carry * c.f);
    sk.gate(op, Fam::Carry, c.carry * zx);
    sk.gate(op, Fam::Exp, c.e - h * (eraw + F::i(2) + c.carry));
    sk.look(op, LookupKind::Range(22), c.q1, Z3);
    sk.look(op, LookupKind::Range(23), c.f, Z3);
    sk.look(op, LookupKind::Range(8), F::i(254) - c.e, Z3);
}

/// `sqrt x`, `x` of sign 0. Front: `k P_k Xcap zx invMx a0 a1 b0 ex invRem`:
/// `Mx 2^k = q_op^2 + rem`, `0 <= rem <= 2 q_op`. The parity of `k` is fixed by
/// the integer exponent `e` (its range leaf), as `eraw = (E - k) / 2 + 75`.
fn ev_sqrt<S: Sink>(cur: &mut Cur<'_>, sk: &mut S, op: OpId, x: Fv) -> (Fv, F) {
    sk.mark(op, cur.i);
    let k = cur.n();
    let pk = cur.n();
    let xcap = cur.n();
    let zx = cur.n();
    let invx = cur.n();
    let a0 = cur.n();
    let a1 = cur.n();
    let b0 = cur.n();
    let ex = cur.n();
    let invr = cur.n();
    let c = C2::read(cur);
    let out = Fv { s: F::Z, e: c.e, f: c.f, h: F::O - zx };
    if sk.wants(op) {
        let one = F::O;
        let mx = x.m();
        let qop = c.qop(zx);
        let rem = a0 + F::p2(24) * a1;
        sk.gate(op, Fam::Front, mx * invx - (one - zx));
        sk.gate(op, Fam::Front, mx * zx);
        sk.gate(op, Fam::Front, mx * pk - (qop * qop + rem));
        sk.gate(op, Fam::Front, rem * invr - ex);
        sk.gate(op, Fam::Front, rem * (one - ex));
        sk.look(op, LookupKind::Tuple(Tag::SqK), k, [pk, xcap, F::Z]);
        sk.look(op, LookupKind::Range(24), xcap - one - mx, Z3);
        sk.look(op, LookupKind::Range(24), a0, Z3);
        sk.look(op, LookupKind::Range(3), a1, Z3);
        sk.look(op, LookupKind::Range(24), b0, Z3);
        sk.look(op, LookupKind::Range(3), (qop + qop - rem - b0) * F::p2(-24), Z3);
        let eraw = (x.ee() - k) * F::p2(-1) + F::i(75);
        ev_c2(sk, op, &c, zx, ex, eraw);
    }
    (out, zx)
}

/// `x / y`, `x` normal or 0 (`zx` from its sqrt), `y` a public normal in (0,
/// 1]. Front: `dsel rem ex invRem`: `Mx 2^(25 + dsel) = q_op My + rem`.
fn ev_divk<S: Sink>(cur: &mut Cur<'_>, sk: &mut S, op: OpId, x: Fv, zx: F, y: Fv) -> Fv {
    sk.mark(op, cur.i);
    let dsel = cur.n();
    let rem = cur.n();
    let ex = cur.n();
    let invr = cur.n();
    let c = C2::read(cur);
    let out = Fv { s: F::Z, e: c.e, f: c.f, h: F::O - zx };
    if sk.wants(op) {
        let one = F::O;
        sk.gate(op, Fam::Bool, dsel * (one - dsel));
        sk.gate(op, Fam::Front, x.m() * F::p2(25) * (one + dsel) - (c.qop(zx) * y.m() + rem));
        sk.gate(op, Fam::Front, rem * invr - ex);
        sk.gate(op, Fam::Front, rem * (one - ex));
        sk.look(op, LookupKind::Range(24), rem, Z3);
        sk.look(op, LookupKind::Range(24), y.m() - one - rem, Z3);
        let eraw = x.ee() - y.ee() - F::i(25) - dsel + F::i(150);
        ev_c2(sk, op, &c, zx, ex, eraw);
    }
    out
}

/// `x / y`, `y` of sign 0. Front: `d P_d Xcap qa qb rem ex invRem zx invMx`:
/// `Mx 2^d = q_op My + rem`, `q_op = qa + 2^24 (qb + 2 (1 - zx))`.
fn ev_divs<S: Sink>(cur: &mut Cur<'_>, sk: &mut S, op: OpId, x: Fv, y: Fv) -> Fv {
    sk.mark(op, cur.i);
    let d = cur.n();
    let pd = cur.n();
    let xcap = cur.n();
    let qa = cur.n();
    let qb = cur.n();
    let rem = cur.n();
    let ex = cur.n();
    let invr = cur.n();
    let zx = cur.n();
    let invx = cur.n();
    let one = F::O;
    let (mx, my) = (x.m(), y.m());
    let qop = qa + F::p2(24) * (qb + F::i(2) * (one - zx));
    if sk.wants(op) {
        sk.gate(op, Fam::Front, mx * invx - (one - zx));
        sk.gate(op, Fam::Front, mx * zx);
        sk.gate(op, Fam::Bool, qb * (one - qb));
        sk.gate(op, Fam::Front, mx * pd - (qop * my + rem));
        sk.gate(op, Fam::Front, rem * invr - ex);
        sk.gate(op, Fam::Front, rem * (one - ex));
        sk.look(op, LookupKind::Tuple(Tag::DivD), d, [pd, xcap, F::Z]);
        sk.look(op, LookupKind::Range(24), xcap - one - mx, Z3);
        sk.look(op, LookupKind::Range(24), qa, Z3);
        sk.look(op, LookupKind::Range(24), rem, Z3);
        sk.look(op, LookupKind::Range(24), my - one - rem, Z3);
    }
    let eraw = x.ee() - y.ee() - d + F::i(150);
    let o = ev_core(CD, cur, sk, op, CoreInF { ex, zx, ..CoreInF::of(qop, eraw) });
    Fv { s: x.s, e: o.e, f: o.f, h: o.h }
}

/// A11: the E4M3 core of `w 2^s_T`, then `sat e8 m8 nzW invW s8 sM8 P_E`.
fn ev_cast8<S: Sink>(cur: &mut Cur<'_>, sk: &mut S, op: OpId, w: Fv, st: F, code: F, field: F) {
    sk.mark(op, cur.i);
    let eraw = w.ee() + st - F::i(140);
    let o = ev_core(C8, cur, sk, op, CoreInF::of(w.m(), eraw));
    let sat = cur.n();
    let e8 = cur.n();
    let m8 = cur.n();
    let nzw = cur.n();
    let invw = cur.n();
    let s8 = cur.n();
    let sm8 = cur.n();
    let pe = cur.n();
    if !sk.wants(op) {
        return;
    }
    let one = F::O;
    sk.gate(op, Fam::Bool, sat * (one - sat));
    sk.gate(op, Fam::Sat, e8 - (o.e + sat * (F::i(15) - o.e)));
    sk.gate(op, Fam::Sat, m8 - (o.f + sat * (F::i(6) - o.f)));
    sk.gate(op, Fam::Front, w.m() * invw - nzw);
    sk.gate(op, Fam::Front, w.m() * (one - nzw));
    sk.gate(op, Fam::Sign, s8 - w.s * nzw);
    sk.gate(op, Fam::Decode, sm8 - (one - s8 - s8) * (m8 + F::i(8) * o.h));
    sk.gate(op, Fam::Link, code - (F::i(128) * s8 + F::i(8) * e8 + m8));
    sk.gate(op, Fam::Link, field - sm8 * pe);
    let kk = F::i(16) * (eraw + o.dpos) + o.q;
    sk.look(op, LookupKind::Range(13), kk - F::i(254) + F::p2(13) * (one - sat), Z3);
    let kappa = e8 + one - o.h - F::i(10) - st;
    sk.look(op, LookupKind::Tuple(Tag::Dec8), kappa, [pe, F::Z, F::Z]);
}

/// All gates and leaves of 1 T7 record in column order; returns the cells used.
fn eval_record<S: Sink>(cells: &[u64], at: &Atoms, pb: &Pubs, sk: &mut S) -> usize {
    eval_form(OptForm::T7, cells, at, pb, sk)
}

/// All gates and leaves of 1 record of `form` in column order.
fn eval_form<S: Sink>(form: OptForm, cells: &[u64], at: &Atoms, pb: &Pubs, sk: &mut S) -> usize {
    let cur = &mut Cur { c: cells, i: 0 };
    let w = ev_unp(cur, sk, OpId::UnpW, true, F(at.w));
    let m = ev_unp(cur, sk, OpId::UnpM, true, F(at.m));
    let v = ev_unp(cur, sk, OpId::UnpV, false, F(at.v));
    let g = match form {
        OptForm::T7 => ev_unp(cur, sk, OpId::UnpG, true, F(at.g)),
        OptForm::B3Dense => ev_castin(cur, sk, OpId::CastIn, F(at.g)),
        OptForm::B3Embed => {
            let du = ev_castin(cur, sk, OpId::CastIn, F(at.g));
            let scat = ev_castin(cur, sk, OpId::CastInS, F(at.g_scat));
            ev_add_s(cur, sk, OpId::GAdd, du, scat)
        }
    };
    let c = Fv { s: F::Z, e: F(at.c_e), f: F(at.c_f), h: F::O };
    let sq = ev_mul(cur, sk, OpId::Sq, g, g, F::Z);
    sk.gate(OpId::Sq, Fam::Link, F(at.g_sq) - sq.word());
    if form != OptForm::T7 {
        ev_tree(cur, sk, OpId::Tree);
    }
    let g1 = ev_mul(cur, sk, OpId::G1, g, c, g.s);
    sk.gate(OpId::G1, Fam::Link, F(at.c) - c.word());
    let fac = Fv::public(pb.fac);
    let w1 = ev_mul(cur, sk, OpId::W1, fac, w, xor(fac.s, w.s));
    let b1 = Fv::public(pb.b1);
    let t1 = ev_mul(cur, sk, OpId::T1, b1, m, xor(b1.s, m.s));
    let omb1 = Fv::public(pb.omb1);
    let t2 = ev_mul(cur, sk, OpId::T2, omb1, g1, xor(omb1.s, g1.s));
    let m1 = ev_add_s(cur, sk, OpId::M1, t1, t2);
    sk.gate(OpId::M1, Fam::Link, F(at.m_next) - m1.word());
    let gg = ev_mul(cur, sk, OpId::Gg, g1, g1, F::Z);
    let b2 = Fv::public(pb.b2);
    let t3 = ev_mul(cur, sk, OpId::T3, b2, v, xor(b2.s, v.s));
    let omb2 = Fv::public(pb.omb2);
    let t4 = ev_mul(cur, sk, OpId::T4, omb2, gg, xor(omb2.s, gg.s));
    let v1 = ev_add_n(cur, sk, OpId::V1, t3, t4);
    sk.gate(OpId::V1, Fam::Link, F(at.v_next) - v1.word());
    let (sv, zsv) = ev_sqrt(cur, sk, OpId::Sv, v1);
    let dd = ev_divk(cur, sk, OpId::Dd, sv, zsv, Fv::public(pb.bc2s));
    let den = ev_add_n(cur, sk, OpId::Den, dd, Fv::public(pb.eps));
    let u = ev_divs(cur, sk, OpId::U, m1, den);
    let ns = Fv::public(pb.negstep);
    let t5 = ev_mul(cur, sk, OpId::T5, ns, u, xor(ns.s, u.s));
    let w2 = ev_add_s(cur, sk, OpId::W2, w1, t5);
    sk.gate(OpId::W2, Fam::Link, F(at.w_next) - w2.word());
    ev_cast8(cur, sk, OpId::A11, w, F(at.s_t), F(at.w8_code), F(at.w8_field));
    cur.i
}

// ---- Records, inputs and the public API

/// Bridge values from the home oracles, as field elements: the state words in
/// and out, `g` and `g_sq`, the A11 code and decoded value, `c` (word and its
/// normal fields) and `s_T` (a signed integer). No `Debug`: they are secret.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Atoms {
    pub w: u64,
    pub m: u64,
    pub v: u64,
    /// The FP32 word of `g` (T7), or the field integer `N` (B.3, the `dU` leg
    /// on the tied embedding).
    pub g: u64,
    /// The scatter-leg integer of the tied embedding (0 in the other forms).
    pub g_scat: u64,
    pub c: u64,
    pub c_e: u64,
    pub c_f: u64,
    pub s_t: u64,
    pub w_next: u64,
    pub m_next: u64,
    pub v_next: u64,
    pub g_sq: u64,
    pub w8_code: u64,
    pub w8_field: u64,
}

impl Atoms {
    fn all(&self) -> [u64; 14] {
        [
            self.w,
            self.m,
            self.v,
            self.g,
            self.c,
            self.c_e,
            self.c_f,
            self.s_t,
            self.w_next,
            self.m_next,
            self.v_next,
            self.g_sq,
            self.w8_code,
            self.w8_field,
        ]
    }

    /// The atoms `form` reads: [`Self::all`], then `g_scat` on the embedding.
    fn of_form(&self, form: OptForm) -> Vec<u64> {
        let mut a = self.all().to_vec();
        if form == OptForm::B3Embed {
            a.push(self.g_scat);
        }
        a
    }
}

/// The lean record of 1 parameter: [`CELLS_PER_PARAM`] cells and the atoms.
#[derive(Clone, PartialEq, Eq)]
pub struct LeanParamRecord {
    pub cells: Vec<u64>,
    pub atoms: Atoms,
}

/// The state words of 1 parameter, its gradient word and its decay mask.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct ParamIn {
    pub w: u32,
    pub m: u32,
    pub v: u32,
    pub g: u32,
    pub dmask: bool,
}

/// The step words: the C-D4 hyper words, the clip factor `c` and the
/// per-tensor A11 scale exponent `s_T`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct StepIn {
    pub hyper: AdamHyper,
    pub c: u32,
    pub s_t: i32,
}

/// What the checker takes as public: the hyper words and the decay mask bit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LeanCtx {
    pub hyper: AdamHyper,
    pub dmask: bool,
}

/// Pack the lean record of 1 parameter from integer semantics.
pub fn pack_param_record(p: &ParamIn, st: &StepIn) -> Result<LeanParamRecord, LeanError> {
    pack_inner(p, st, None).map(|r| r.0)
}

/// Check every gate over GF(p) and every lookup leaf; on success return the
/// [`LOOKUPS_PER_PARAM`] leaf values (each below `2^24`) in column order.
pub fn check_param_record_constraints(rec: &LeanParamRecord, ctx: &LeanCtx) -> Result<Vec<u64>, LeanRefusal> {
    check_param_record_mutant(rec, ctx, Mutant::Spec)
}

/// [`check_param_record_constraints`] with a planted constraint mutant.
pub fn check_param_record_mutant(rec: &LeanParamRecord, ctx: &LeanCtx, mutant: Mutant) -> Result<Vec<u64>, LeanRefusal> {
    run_check(rec, ctx, mutant, None, false)
}

/// An exact integer gradient: the field element `n` of a signed `|N| < 2^62`
/// and its exponent `e_G`, value `N 2^e_G` (as `fp32_rne_ref::cast_in`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GradInt {
    pub n: u64,
    pub e_g: i32,
}

/// The B.3 inputs of 1 parameter: the state words, the integer gradient (the
/// `dU` leg on the tied embedding), the scatter leg of the tied embedding and
/// the decay mask.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct B3ParamIn {
    pub w: u32,
    pub m: u32,
    pub v: u32,
    pub g: GradInt,
    pub g_scat: Option<GradInt>,
    pub dmask: bool,
}

impl B3ParamIn {
    pub fn form(&self) -> OptForm {
        if self.g_scat.is_some() { OptForm::B3Embed } else { OptForm::B3Dense }
    }
}

/// Pack 1 B.3 record; `kids` are the FP32 words of its heap node's children.
pub fn pack_b3_record(p: &B3ParamIn, kids: (u32, u32), st: &StepIn) -> Result<LeanParamRecord, LeanError> {
    pack_any(&PackIn::b3(p, kids), st, None).map(|r| r.0)
}

/// Pack the `2^k` B.3 records of 1 chunk of 1 form in heap order: row `x` is
/// node `x` with children `2x` and `2x + 1`, node `j >= 2^k` is the leaf
/// square of row `j - 2^k`, row 0 adds `+0 + +0`. Returns the records and the
/// root (node 1); a refusal names its row.
pub fn pack_b3_chunk(
    ps: &[B3ParamIn],
    st: impl Fn(usize) -> StepIn,
) -> Result<(Vec<LeanParamRecord>, u32), (usize, LeanError)> {
    let rows = ps.len();
    if rows < 2 || !rows.is_power_of_two() || ps.iter().any(|p| p.form() != ps[0].form()) {
        return Err((0, LeanError::Domain("a chunk is 2^k >= 2 rows of 1 form")));
    }
    let mut node = vec![0u32; 2 * rows];
    for (x, p) in ps.iter().enumerate() {
        let (rec, _) = pack_any(&PackIn::b3(p, (0, 0)), &st(x), None).map_err(|e| (x, e))?;
        node[rows + x] = rec.atoms.g_sq as u32;
    }
    let mut recs = vec![None; rows];
    for x in (0..rows).rev() {
        let kids = if x == 0 { (0, 0) } else { (node[2 * x], node[2 * x + 1]) };
        let (rec, tr) = pack_any(&PackIn::b3(&ps[x], kids), &st(x), None).map_err(|e| (x, e))?;
        if x > 0 {
            node[x] = trace_out(&tr, OpId::Tree);
        }
        recs[x] = Some(rec);
    }
    Ok((recs.into_iter().map(|r| r.expect("every row packed")).collect(), node[1]))
}

/// [`check_param_record_constraints`] for a record of `form`.
pub fn check_b3_record_constraints(form: OptForm, rec: &LeanParamRecord, ctx: &LeanCtx) -> Result<Vec<u64>, LeanRefusal> {
    run_check_form(form, rec, ctx, Mutant::Spec, None, false)
}

/// [`check_b3_record_constraints`] with a planted constraint mutant.
pub fn check_b3_record_mutant(
    form: OptForm,
    rec: &LeanParamRecord,
    ctx: &LeanCtx,
    mutant: Mutant,
) -> Result<Vec<u64>, LeanRefusal> {
    run_check_form(form, rec, ctx, mutant, None, false)
}

/// The cast-in wrap witness of `N = 2^62`: the word 4.0 of `2^62 - 1` at `e_G
/// = -60`, front and core rebuilt for `2^62` at `D = 39`. Its 30 cells.
#[cfg(test)]
pub(crate) fn castin_wrap_cells_2p62() -> Vec<u64> {
    let lim = 1u64 << 62;
    let mut pk = Packer { cells: Vec::new(), tr: Vec::new(), ovr: None };
    let ti = pk.castin(OpId::CastIn, GradInt { n: lim - 1, e_g: -60 }).expect("2^62 - 1 packs");
    let hc = pk.cells;
    let inp = CoreInI { n: lim, eraw: 90, ex: false, zx: false };
    let ch = Choice { dpos: 39, lsh: 0, cl: false, carry: false, g: false, sr: false, inc: false };
    let mut fa = vec![hc[0], 0, lim, 0, 0, 0, inv(lim)];
    fa.extend(core_vec(CC, &core_forge(CC, &inp, &core_read(CC, &hc[1 + F_C..]), (ti.e, ti.f, ti.h()), Some(ch))));
    fa
}

fn run_check(
    rec: &LeanParamRecord,
    ctx: &LeanCtx,
    mutant: Mutant,
    only: Option<OpId>,
    gates_only: bool,
) -> Result<Vec<u64>, LeanRefusal> {
    run_check_form(OptForm::T7, rec, ctx, mutant, only, gates_only)
}

fn run_check_form(
    form: OptForm,
    rec: &LeanParamRecord,
    ctx: &LeanCtx,
    mutant: Mutant,
    only: Option<OpId>,
    gates_only: bool,
) -> Result<Vec<u64>, LeanRefusal> {
    let pre = |site, value| LeanRefusal { op: None, site, index: 0, value };
    if rec.cells.len() != form.cells() {
        return Err(pre(Site::Shape, rec.cells.len() as u64));
    }
    if let Some(i) = rec.cells.iter().chain(rec.atoms.of_form(form).iter()).position(|&x| x >= gl::P) {
        return Err(pre(Site::Shape, i as u64));
    }
    let pb = lean_pubs(ctx).map_err(|_| pre(Site::PublicDomain, 0))?;
    atom_domain(&rec.atoms).map_err(|_| pre(Site::AtomDomain, 0))?;
    let mut sk =
        CheckSink { mutant, only, gates_only, ng: 0, nl: 0, err: None, values: Vec::with_capacity(form.lookups()) };
    let used = eval_form(form, &rec.cells, &rec.atoms, &pb, &mut sk);
    assert_eq!(used, form.cells(), "cell layout");
    if only.is_none() {
        assert_eq!(sk.nl, form.lookups(), "lookup layout");
    }
    match sk.err {
        Some(e) => Err(e),
        None => Ok(sk.values),
    }
}

// ---- Packing (integer semantics)

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Iv {
    s: u32,
    e: u32,
    f: u32,
}

impl Iv {
    fn of(w: u32) -> Iv {
        Iv { s: w >> 31, e: (w >> 23) & 0xFF, f: w & 0x7F_FFFF }
    }
    fn h(&self) -> u32 {
        (self.e != 0) as u32
    }
    fn m(&self) -> u64 {
        self.f as u64 + ((self.h() as u64) << 23)
    }
    fn ee(&self) -> i64 {
        self.e.max(1) as i64
    }
    fn key(&self) -> u64 {
        (self.e as u64) << 23 | self.f as u64
    }
    fn word(&self) -> u32 {
        self.s << 31 | self.e << 23 | self.f
    }
}

#[derive(Clone, Copy, Debug)]
struct CoreInI {
    n: u64,
    eraw: i64,
    ex: bool,
    zx: bool,
}

/// Every cell value of a core (absent cells keep their default).
#[derive(Clone, Copy, Debug, Default)]
struct CoreVals {
    dpos: u64,
    hfm1: u64,
    nz: u64,
    qcap: u64,
    lsh: u64,
    pl: u64,
    nlo: u64,
    eu: u64,
    lsb: u64,
    q1: u64,
    hq: u64,
    g: u64,
    r0: u64,
    r1: u64,
    r2: u64,
    s0: u64,
    s1: u64,
    sr: u64,
    invr: u64,
    s: u64,
    tsl: u64,
    cl: u64,
    carry: u64,
    e: u64,
    f: u64,
    h: u64,
}

fn core_vec(cfg: CoreCfg, v: &CoreVals) -> Vec<u64> {
    let mut c = vec![v.dpos, v.hfm1, v.nz];
    if cfg.qc {
        c.push(v.qcap);
    }
    if cfg.ls {
        c.extend([v.lsh, v.pl]);
        if !cfg.nlo_ext {
            c.push(v.nlo);
        }
    }
    if cfg.eu {
        c.push(v.eu);
    }
    c.extend([v.lsb, v.q1, v.hq, v.g, v.r0]);
    if cfg.rbits > 48 {
        c.extend([v.r1, v.r2, v.s0, v.s1]);
    } else if cfg.rbits > 24 {
        c.extend([v.r1, v.s0]);
    }
    c.extend([v.sr, v.invr]);
    if cfg.ex {
        c.push(v.s);
    }
    c.push(v.tsl);
    if cfg.cl {
        c.push(v.cl);
    }
    c.extend([v.carry, v.e, v.f, v.h]);
    c
}

fn core_read(cfg: CoreCfg, c: &[u64]) -> CoreVals {
    let mut it = c.iter().copied();
    let mut nx = || it.next().expect("core cells");
    let mut v = CoreVals { dpos: nx(), hfm1: nx(), nz: nx(), pl: 1, ..CoreVals::default() };
    if cfg.qc {
        v.qcap = nx();
    }
    if cfg.ls {
        v.lsh = nx();
        v.pl = nx();
        if !cfg.nlo_ext {
            v.nlo = nx();
        }
    }
    if cfg.eu {
        v.eu = nx();
    }
    v.lsb = nx();
    v.q1 = nx();
    v.hq = nx();
    v.g = nx();
    v.r0 = nx();
    if cfg.rbits > 24 {
        v.r1 = nx();
        if cfg.rbits > 48 {
            v.r2 = nx();
        }
        v.s0 = nx();
        if cfg.rbits > 48 {
            v.s1 = nx();
        }
    }
    v.sr = nx();
    v.invr = nx();
    v.s = if cfg.ex { nx() } else { v.sr };
    v.tsl = nx();
    if cfg.cl {
        v.cl = nx();
    }
    v.carry = nx();
    v.e = nx();
    v.f = nx();
    v.h = nx();
    v
}

#[derive(Clone, Copy, Debug)]
struct CoreW {
    v: CoreVals,
    e: u32,
    f: u32,
    h: u64,
    q: u64,
    dpos: i64,
}

/// The honest core: `D = max(L - mw, 1 - eraw)`, a left shift below 0 (add
/// cores), the clamp above `dmax`, then RNE with the renormalizing carry.
fn core_pack(cfg: CoreCfg, inp: &CoreInI) -> Result<CoreW, LeanError> {
    let mw = cfg.mw as i64;
    let dmax = cfg.dmax as i64;
    let er = if cfg.eu && inp.zx { 1 } else { inp.eraw };
    let n = inp.n;
    if cfg.rbits > 48 {
        if n >> 62 != 0 {
            return Err(LeanError::Witness("front above 2^62"));
        }
    } else if n >> 53 != 0 {
        return Err(LeanError::Witness("front above 2^53"));
    }
    let d = (bitlen(n) - mw).max(1 - er);
    let (dpos, lsh, cl) = if cfg.zesc && n == 0 {
        ((1 - er).max(0), 0, false)
    } else if d < 0 {
        if !cfg.ls || d < -24 {
            return Err(LeanError::Witness("left shift"));
        }
        (0, -d, false)
    } else if d > dmax {
        if !cfg.cl {
            return Err(LeanError::Witness("shift above the table"));
        }
        (dmax, 0, true)
    } else {
        (d, 0, false)
    };
    if dpos > dmax {
        return Err(LeanError::Witness("shift above the table"));
    }
    let nsh = (n as u128) << lsh;
    let q = (nsh >> dpos) as u64;
    let rem = nsh & ((1u128 << dpos) - 1);
    let g = if dpos > 0 { ((rem >> (dpos - 1)) & 1) as u64 } else { 0 };
    let rlo = if dpos > 0 { (rem & ((1u128 << (dpos - 1)) - 1)) as u64 } else { 0 };
    let sr = (rlo != 0) as u64;
    let s = sr | inp.ex as u64;
    let lsb = q & 1;
    let out = q + (g & (s | lsb));
    let half = 1u64 << (mw - 1);
    let carry = (out == 1 << mw) as u64;
    let mm = out - carry * half;
    let h = mm >> (mw - 1);
    if q >> mw != 0 || h > 1 {
        return Err(LeanError::Witness("core range"));
    }
    let e = h as i64 * (er + dpos - lsh + carry as i64);
    if cfg.elook && e > 254 {
        return Err(LeanError::Fp32(Refusal::Overflow));
    }
    let hq = q >> (mw - 1);
    let [hfm1, nz, qcap] = tuple_entry(cfg.tag, dpos).expect("dpos in the block");
    let v = CoreVals {
        dpos: dpos as u64,
        hfm1,
        nz,
        qcap,
        lsh: lsh as u64,
        pl: 1u64 << lsh,
        nlo: n & M24,
        eu: gl::from_i64(er),
        lsb,
        q1: (q - lsb - hq * half) / 2,
        hq,
        g,
        r0: if cfg.rbits > 24 { rlo & M24 } else { rlo },
        r1: if cfg.rbits > 48 { (rlo >> 24) & M24 } else { rlo >> 24 },
        r2: rlo >> 48,
        s0: (hfm1 - rlo) & M24,
        s1: ((hfm1 - rlo) >> 24) & M24,
        sr,
        invr: inv(rlo),
        s,
        tsl: s & lsb,
        cl: cl as u64,
        carry,
        e: gl::from_i64(e),
        f: mm & (half - 1),
        h,
    };
    Ok(CoreW { v, e: e as u32, f: (mm & (half - 1)) as u32, h, q, dpos })
}

/// A forger's choice of the discrete core cells.
#[derive(Clone, Copy, Debug)]
struct Choice {
    dpos: u32,
    lsh: u32,
    cl: bool,
    carry: bool,
    g: bool,
    sr: bool,
    inc: bool,
}

/// Core cells that claim output `(e, f, h)`: `None` keeps the honest inner
/// cells; `Some` solves the split for the chosen shift, guard and sticky.
fn core_forge(cfg: CoreCfg, inp: &CoreInI, hv: &CoreVals, tgt: (u32, u32, u32), ch: Option<Choice>) -> CoreVals {
    let mut v = CoreVals { e: tgt.0 as u64, f: tgt.1 as u64, h: tgt.2 as u64, ..*hv };
    let Some(ch) = ch else {
        return v;
    };
    let half = 1i128 << (cfg.mw - 1);
    let q = tgt.1 as i128 + half * (tgt.2 as i128 + ch.carry as i128) - ch.inc as i128;
    let lsb = q.rem_euclid(2);
    let hq = (q >= half) as i128;
    let [hfm1, nz, qcap] = tuple_entry(cfg.tag, ch.dpos as i64).unwrap_or([0, 0, 0]);
    let rlo = F(inp.n) * F::p2(ch.lsh as i32) - fi(q) * F::p2(ch.dpos as i32) - F(ch.g as u64) * (F(hfm1) + F(nz));
    let s = ch.sr || inp.ex;
    v.dpos = ch.dpos as u64;
    v.hfm1 = hfm1;
    v.nz = nz;
    v.qcap = qcap;
    v.lsh = ch.lsh as u64;
    v.pl = 1u64 << ch.lsh;
    v.lsb = lsb as u64;
    v.q1 = fi((q - lsb - hq * half) / 2).0;
    v.hq = hq as u64;
    v.g = ch.g as u64;
    if cfg.rbits > 48 {
        v.r0 = rlo.0 & M24;
        v.r1 = (rlo.0 >> 24) & M24;
        v.r2 = ((rlo - F(v.r0) - F::p2(24) * F(v.r1)) * F::p2(-48)).0;
        let sd = (F(hfm1) - rlo).0;
        v.s0 = sd & M24;
        v.s1 = (sd >> 24) & M24;
    } else if cfg.rbits > 24 {
        v.r0 = rlo.0 & M24;
        v.r1 = ((rlo - F(v.r0)) * F::p2(-24)).0;
        v.s0 = (F(hfm1) - rlo).0 & M24;
    } else {
        v.r0 = rlo.0;
    }
    v.sr = ch.sr as u64;
    v.invr = if ch.sr { inv(rlo.0) } else { 0 };
    v.s = s as u64;
    v.tsl = (s && lsb == 1) as u64;
    v.cl = ch.cl as u64;
    v.carry = ch.carry as u64;
    v
}

/// The honest fixed-shift core of sqrt and `dd`: cells and `(e, f)`.
fn c2_pack(qop: u64, ex: bool, zx: bool, eraw: i64) -> Result<(Vec<u64>, u32, u32), LeanError> {
    let qc = qop >> 2;
    let (g, rb) = ((qop >> 1) & 1, qop & 1);
    let s = (rb == 1 || ex) as u64;
    let lsb = qc & 1;
    let out = qc + (g & (s | lsb));
    let carry = (out == 1 << 24) as u64;
    let mm = out - carry * (1 << 23);
    let h = mm >> 23;
    let hq = !zx as u64;
    if h != hq || qc >> 23 != hq || qc >> 24 != 0 {
        return Err(LeanError::Witness("fixed-shift core range"));
    }
    let f = mm & 0x7F_FFFF;
    let e = h as i64 * (eraw + 2 + carry as i64);
    if e > 254 {
        return Err(LeanError::Fp32(Refusal::Overflow));
    }
    if e < 0 {
        return Err(LeanError::Witness("fixed-shift core exponent"));
    }
    let q1 = (qc - lsb - (hq << 23)) / 2;
    Ok((vec![lsb, q1, g, rb, s, s & lsb, carry, e as u64, f], e as u32, f as u32))
}

#[derive(Clone, Copy, Debug)]
struct C2Aux {
    mx: u64,
    my: u64,
    zx: bool,
}

#[derive(Clone, Copy, Debug)]
struct CastAux {
    inp: CoreInI,
    st: i64,
}

#[derive(Clone, Copy, Debug)]
enum Aux {
    None,
    Core(CoreInI),
    C2(C2Aux),
    Cast(CastAux),
}

/// The fixed-shift forgery: for `Some`, `dpos` is `k` (sqrt) or `dsel` (`dd`),
/// `sr` the round bit, and the front remainder is solved for the claim.
fn c2_forge(kind: Kind, sl: &[u64], a: &C2Aux, tgt: (u32, u32, u32), ch: Option<Choice>) -> Vec<u64> {
    let nf = front_cells(kind);
    let mut out = sl.to_vec();
    out[nf + 7] = tgt.0 as u64;
    out[nf + 8] = tgt.1 as u64;
    let Some(ch) = ch else {
        return out;
    };
    let hq = !a.zx as i128;
    let qc = tgt.1 as i128 + (1i128 << 23) * (hq + ch.carry as i128) - ch.inc as i128;
    let qop = fi(4 * qc + 2 * ch.g as i128 + ch.sr as i128);
    let lsb = qc.rem_euclid(2);
    let q1 = fi((qc - lsb - (hq << 23)) / 2);
    let rem = match kind {
        Kind::Sqrt => F(a.mx) * F::p2(ch.dpos as i32) - qop * qop,
        _ => F(a.mx) * F::p2(25 + (ch.dpos & 1) as i32) - qop * F(a.my),
    };
    let ex = rem != F::Z;
    if kind == Kind::Sqrt {
        let k = ch.dpos as i64;
        let a0 = rem.0 & M24;
        let a1 = ((rem - F(a0)) * F::p2(-24)).0;
        let b0 = (qop + qop - rem).0 & M24;
        let xcap = 1u64 << (53 - k).clamp(0, 24);
        let front = [k as u64, gl::pow2(k as i32), xcap, sl[3], sl[4], a0, a1, b0, ex as u64, inv(rem.0)];
        out[..nf].copy_from_slice(&front);
    } else {
        out[..nf].copy_from_slice(&[(ch.dpos & 1) as u64, rem.0, ex as u64, inv(rem.0)]);
    }
    let s = ch.sr || ex;
    let c2 = [lsb as u64, q1.0, ch.g as u64, ch.sr as u64, s as u64, (s && lsb == 1) as u64, ch.carry as u64];
    out[nf..nf + 7].copy_from_slice(&c2);
    out
}

/// The A11 tail cells `sat e8 m8 nzW invW s8 sM8 P_E` for a claimed code.
fn f8_cells(sat: bool, code: u32, h: u64, nzw: u64, invw: u64, st: i64) -> [u64; 8] {
    let (s8, e8, m8) = ((code >> 7) & 1, (code >> 3) & 15, code & 7);
    let sm8 = fi((1 - 2 * s8 as i128) * (m8 as i128 + 8 * h as i128));
    let kappa = e8 as i64 + 1 - h as i64 - 10 - st;
    [sat as u64, e8 as u64, m8 as u64, nzw, invw, s8 as u64, sm8.0, gl::pow2(kappa as i32)]
}

fn cast_forge(sl: &[u64], a: &CastAux, t: u32, ch: Option<Choice>, sat: Option<bool>) -> Vec<u64> {
    let nc = core_cells(C8);
    let sat = sat.unwrap_or(sl[nc] == 1);
    let (e8, m8) = ((t >> 3) & 15, t & 7);
    let hv = core_read(C8, &sl[..nc]);
    let cv = match (ch, sat) {
        (Some(_), false) => core_forge(C8, &a.inp, &hv, (e8, m8, (e8 != 0) as u32), ch),
        _ => hv,
    };
    let mut out = core_vec(C8, &cv);
    out.extend(f8_cells(sat, t, cv.h, sl[nc + 3], sl[nc + 4], a.st));
    out
}

fn core_cfg(kind: Kind) -> CoreCfg {
    match kind {
        Kind::AddS => CA,
        Kind::AddN => CN,
        Kind::DivS => CD,
        Kind::Cast8 => C8,
        Kind::CastIn => CC,
        Kind::Tree => CN,
        _ => CM,
    }
}

/// The cells of 1 gadget that claim output word (or A11 code) `t`.
fn forge_cells(kind: Kind, sl: &[u64], aux: &Aux, t: u32, ch: Option<Choice>, sat: Option<bool>) -> Vec<u64> {
    let ti = Iv::of(t);
    let tgt = (ti.e, ti.f, ti.h());
    match (kind, *aux) {
        (Kind::Mul | Kind::AddS | Kind::AddN | Kind::DivS | Kind::CastIn | Kind::Tree, Aux::Core(inp)) => {
            let cfg = core_cfg(kind);
            let nf = front_cells(kind);
            let mut out = sl[..nf].to_vec();
            if kind == Kind::AddS {
                out[F_AS - 1] = ti.s as u64;
            }
            if kind == Kind::CastIn {
                out[1] = ti.s as u64;
            }
            out.extend(core_vec(cfg, &core_forge(cfg, &inp, &core_read(cfg, &sl[nf..]), tgt, ch)));
            out
        }
        (Kind::Sqrt | Kind::DivK, Aux::C2(a)) => c2_forge(kind, sl, &a, tgt, ch),
        (Kind::Cast8, Aux::Cast(a)) => cast_forge(sl, &a, t, ch, sat),
        _ => sl.to_vec(),
    }
}

/// A forgery plan: the claimed output of `op`, the forger's choice, and
/// whether later ops are packed from the claim (adaptive) or the true value.
#[derive(Clone, Copy, Debug)]
struct Override {
    op: OpId,
    out: u32,
    choice: Option<Choice>,
    sat: Option<bool>,
    adaptive: bool,
}

#[derive(Clone, Copy, Debug)]
struct OpTrace {
    op: OpId,
    kind: Kind,
    off: usize,
    aux: Aux,
    honest: u32,
    out: u32,
}

struct Packer {
    cells: Vec<u64>,
    tr: Vec<OpTrace>,
    ovr: Option<Override>,
}

fn front_add(x: Iv, y: Iv, signed: bool) -> Result<(Vec<u64>, CoreInI, u32), LeanError> {
    let (kx, ky) = (x.key(), y.key());
    let w = kx < ky;
    let (a, b) = if w { (y, x) } else { (x, y) };
    let dl = if w { ky - kx - 1 } else { kx - ky };
    let (ea, ma, mb) = (a.ee(), a.m(), b.m());
    let d = ea - b.ee();
    if d < 0 {
        return Err(LeanError::Witness("add order"));
    }
    let big = d > 27;
    let dc = if big { 27 } else { d };
    let nzb = mb != 0;
    let mbp = if big { nzb as u64 } else { mb };
    let sub = signed && x.s != y.s;
    let xs = ma << dc;
    if sub && xs < mbp {
        return Err(LeanError::Witness("add sign"));
    }
    let n = if sub { xs - mbp } else { xs + mbp };
    let zn = n == 0;
    let tzs = zn && sub;
    let s = if signed && !tzs { a.s } else { 0 };
    let mut fr = vec![w as u64, dl & M24, dl >> 24];
    if signed {
        fr.push(a.s as u64);
    }
    fr.extend([ea as u64, ma]);
    if signed {
        fr.push(sub as u64);
    }
    fr.extend([big as u64, dc as u64, 1u64 << dc, nzb as u64, inv(mb)]);
    if signed {
        fr.extend([mbp, n, zn as u64, inv(n), tzs as u64, s as u64]);
    }
    Ok((fr, CoreInI { n, eraw: ea - dc, ex: false, zx: zn }, s))
}

impl Packer {
    fn emit(&mut self, op: OpId, sl: Vec<u64>, aux: Aux, hon: u32) -> u32 {
        let kind = kind_of(op);
        let off = self.cells.len();
        let o = self.ovr.filter(|o| o.op == op);
        let (sl, out) = match o {
            Some(o) => (forge_cells(kind, &sl, &aux, o.out, o.choice, o.sat), o.out),
            None => (sl, hon),
        };
        debug_assert_eq!(sl.len(), kind_cost(kind).0, "{op:?} cells");
        self.cells.extend_from_slice(&sl);
        self.tr.push(OpTrace { op, kind, off, aux, honest: hon, out });
        match o {
            Some(o) if !o.adaptive => hon,
            _ => out,
        }
    }

    fn unp(&mut self, op: OpId, x: Iv, signed: bool) {
        let mut sl = Vec::with_capacity(4);
        if signed {
            sl.push(x.s as u64);
        }
        sl.extend([x.e as u64, x.f as u64, x.h() as u64]);
        self.emit(op, sl, Aux::None, x.word());
    }

    fn mul(&mut self, op: OpId, x: Iv, y: Iv) -> Result<Iv, LeanError> {
        let inp = CoreInI { n: x.m() * y.m(), eraw: x.ee() + y.ee() - 150, ex: false, zx: false };
        let c = core_pack(CM, &inp)?;
        let hon = Iv { s: x.s ^ y.s, e: c.e, f: c.f };
        Ok(Iv::of(self.emit(op, core_vec(CM, &c.v), Aux::Core(inp), hon.word())))
    }

    fn add(&mut self, op: OpId, x: Iv, y: Iv, signed: bool) -> Result<Iv, LeanError> {
        if !signed && ((x.s == 1 && x.m() != 0) || (y.s == 1 && y.m() != 0)) {
            return Err(LeanError::Witness("negative operand of a sign-0 add"));
        }
        let (mut sl, inp, s) = front_add(x, y, signed)?;
        let cfg = if signed { CA } else { CN };
        let c = core_pack(cfg, &inp)?;
        sl.extend(core_vec(cfg, &c.v));
        let hon = Iv { s, e: c.e, f: c.f };
        Ok(Iv::of(self.emit(op, sl, Aux::Core(inp), hon.word())))
    }

    fn sqrt(&mut self, op: OpId, x: Iv) -> Result<Iv, LeanError> {
        if x.s == 1 {
            return Err(if x.m() == 0 {
                LeanError::Witness("sqrt of -0")
            } else {
                LeanError::Fp32(Refusal::SqrtOfNegative)
            });
        }
        let (mx, ex) = (x.m(), x.ee());
        let zx = mx == 0;
        let k = if zx {
            ex & 1
        } else {
            let bx = bitlen(mx);
            if (ex - 150 - (51 - bx)) & 1 == 0 { 51 - bx } else { 52 - bx }
        };
        let n2 = mx << k;
        let qop = isqrt(n2);
        let rem = n2 - qop * qop;
        let (c2, e, f) = c2_pack(qop, rem != 0, zx, (ex - k) / 2 + 75)?;
        let comp = 2 * qop - rem;
        let mut sl = vec![
            k as u64,
            1u64 << k,
            1u64 << (53 - k).min(24),
            zx as u64,
            inv(mx),
            rem & M24,
            rem >> 24,
            comp & M24,
            (rem != 0) as u64,
            inv(rem),
        ];
        sl.extend(c2);
        let hon = Iv { s: 0, e, f };
        Ok(Iv::of(self.emit(op, sl, Aux::C2(C2Aux { mx, my: 0, zx }), hon.word())))
    }

    fn divk(&mut self, op: OpId, x: Iv, y: Iv) -> Result<Iv, LeanError> {
        let (mx, my) = (x.m(), y.m());
        let zx = mx == 0;
        if !zx && mx >> 23 == 0 {
            return Err(LeanError::Witness("dd needs a normal sv"));
        }
        let dsel = (!zx && mx < my) as u64;
        let num = (mx as u128) << (25 + dsel);
        let (qop, rem) = ((num / my as u128) as u64, (num % my as u128) as u64);
        let eraw = x.ee() - y.ee() - 25 - dsel as i64 + 150;
        let (c2, e, f) = c2_pack(qop, rem != 0, zx, eraw)?;
        let mut sl = vec![dsel, rem, (rem != 0) as u64, inv(rem)];
        sl.extend(c2);
        let hon = Iv { s: 0, e, f };
        Ok(Iv::of(self.emit(op, sl, Aux::C2(C2Aux { mx, my, zx }), hon.word())))
    }

    fn divs(&mut self, op: OpId, x: Iv, y: Iv) -> Result<Iv, LeanError> {
        let (mx, my) = (x.m(), y.m());
        if my == 0 {
            return Err(LeanError::Fp32(Refusal::DivByZero));
        }
        let zx = mx == 0;
        let d = if zx {
            25
        } else {
            let d0 = 25 + bitlen(my) - bitlen(mx);
            if ((mx as u128) << d0) < ((my as u128) << 25) { d0 + 1 } else { d0 }
        };
        if !(2..=49).contains(&d) {
            return Err(LeanError::Witness("divide shift"));
        }
        let num = (mx as u128) << d;
        let (qop, rem) = ((num / my as u128) as u64, (num % my as u128) as u64);
        if !zx && !(1u64 << 25..1u64 << 26).contains(&qop) {
            return Err(LeanError::Witness("divide quotient"));
        }
        let inp = CoreInI { n: qop, eraw: x.ee() - y.ee() - d + 150, ex: rem != 0, zx };
        let c = core_pack(CD, &inp)?;
        let qb = (qop >> 24) - 2 * (!zx as u64);
        let mut sl = vec![
            d as u64,
            1u64 << d,
            1u64 << (51 - d).min(24),
            qop & M24,
            qb,
            rem,
            (rem != 0) as u64,
            inv(rem),
            zx as u64,
            inv(mx),
        ];
        sl.extend(core_vec(CD, &c.v));
        let hon = Iv { s: x.s ^ y.s, e: c.e, f: c.f };
        Ok(Iv::of(self.emit(op, sl, Aux::Core(inp), hon.word())))
    }

    /// A11 of the input `w`: `(code, decoded field value)`.
    fn cast8(&mut self, op: OpId, w: Iv, st: i64) -> Result<(u32, u64), LeanError> {
        let inp = CoreInI { n: w.m(), eraw: w.ee() + st - 140, ex: false, zx: false };
        let c = core_pack(C8, &inp)?;
        let sat = 16 * (inp.eraw + c.dpos) + c.q as i64 >= 254;
        let (e8, m8) = if sat { (15, 6) } else { (c.e, c.f) };
        let nzw = w.m() != 0;
        let code = (w.s & nzw as u32) << 7 | e8 << 3 | m8;
        let mut sl = core_vec(C8, &c.v);
        sl.extend(f8_cells(sat, code, c.h, nzw as u64, inv(w.m()), st));
        self.emit(op, sl, Aux::Cast(CastAux { inp, st }), code);
        let t = self.tr.last().expect("A11 trace");
        let nc = core_cells(C8);
        Ok((t.out, gl::mul(self.cells[t.off + nc + 6], self.cells[t.off + nc + 7])))
    }

    /// Cast-in of `N 2^e_G`: `e_G neg mag m0 m1 zN invN`, then the D63 core.
    fn castin(&mut self, op: OpId, gi: GradInt) -> Result<Iv, LeanError> {
        if !(CI_EG_MIN..=CI_EG_MAX).contains(&(gi.e_g as i64)) {
            return Err(LeanError::Domain("e_G outside [-512, 512]"));
        }
        let lim = 1u64 << 62;
        let (neg, mag) = if gi.n >= gl::P {
            return Err(LeanError::Fp32(Refusal::CastRange));
        } else if gi.n < lim {
            (0u32, gi.n)
        } else if gl::P - gi.n < lim {
            (1, gl::P - gi.n)
        } else {
            return Err(LeanError::Fp32(Refusal::CastRange));
        };
        let zn = mag == 0;
        let inp = CoreInI { n: mag, eraw: gi.e_g as i64 + 150 + CI_ZOFF * zn as i64, ex: false, zx: false };
        let c = core_pack(CC, &inp)?;
        let mut sl = vec![gl::from_i64(gi.e_g as i64), neg as u64, mag, mag & M24, (mag >> 24) & M24, zn as u64, inv(mag)];
        sl.extend(core_vec(CC, &c.v));
        let hon = Iv { s: neg, e: c.e, f: c.f };
        Ok(Iv::of(self.emit(op, sl, Aux::Core(inp), hon.word())))
    }

    /// A10 heap node of the children `l` and `r` (sign 0): copies, then add.
    fn tree(&mut self, op: OpId, l: Iv, r: Iv) -> Result<Iv, LeanError> {
        if l.e == 255 || r.e == 255 {
            return Err(LeanError::Fp32(Refusal::NanOrInf));
        }
        if l.s == 1 || r.s == 1 {
            return Err(LeanError::Witness("negative child of a heap node"));
        }
        let (fr, inp, _) = front_add(l, r, false)?;
        let c = core_pack(CN, &inp)?;
        let mut sl = vec![l.e as u64, l.f as u64, l.h() as u64, r.e as u64, r.f as u64, r.h() as u64];
        sl.extend(fr);
        sl.extend(core_vec(CN, &c.v));
        let hon = Iv { s: 0, e: c.e, f: c.f };
        Ok(Iv::of(self.emit(op, sl, Aux::Core(inp), hon.word())))
    }
}

/// `floor(sqrt(n))` for `n < 2^53`.
fn isqrt(n: u64) -> u64 {
    let mut x = (n as f64).sqrt() as u64;
    while x * x > n {
        x -= 1;
    }
    while (x + 1) * (x + 1) <= n {
        x += 1;
    }
    x
}

/// The gradient input of 1 record: an FP32 word (T7), an exact integer (B.3
/// dense) or the 2 integer legs of the tied embedding.
#[derive(Clone, Copy)]
enum GIn {
    Word(u32),
    Int(GradInt),
    Tied(GradInt, GradInt),
}

#[derive(Clone, Copy)]
struct PackIn {
    w: u32,
    m: u32,
    v: u32,
    g: GIn,
    /// The words of the heap node's children (B.3 only).
    kids: (u32, u32),
    dmask: bool,
}

impl PackIn {
    fn b3(p: &B3ParamIn, kids: (u32, u32)) -> PackIn {
        let g = match p.g_scat {
            Some(s) => GIn::Tied(p.g, s),
            None => GIn::Int(p.g),
        };
        PackIn { w: p.w, m: p.m, v: p.v, g, kids, dmask: p.dmask }
    }

    fn form(&self) -> OptForm {
        match self.g {
            GIn::Word(_) => OptForm::T7,
            GIn::Int(_) => OptForm::B3Dense,
            GIn::Tied(..) => OptForm::B3Embed,
        }
    }
}

fn trace_out(tr: &[OpTrace], op: OpId) -> u32 {
    tr.iter().find(|t| t.op == op).map_or(0, |t| t.out)
}

fn pack_inner(p: &ParamIn, st: &StepIn, ovr: Option<Override>) -> Result<(LeanParamRecord, Vec<OpTrace>), LeanError> {
    pack_any(&PackIn { w: p.w, m: p.m, v: p.v, g: GIn::Word(p.g), kids: (0, 0), dmask: p.dmask }, st, ovr)
}

fn pack_any(p: &PackIn, st: &StepIn, ovr: Option<Override>) -> Result<(LeanParamRecord, Vec<OpTrace>), LeanError> {
    let form = p.form();
    let pb = lean_pubs(&LeanCtx { hyper: st.hyper, dmask: p.dmask }).map_err(LeanError::Domain)?;
    if !c_ok(st.c) {
        return Err(LeanError::Domain("c must be a normal in (0, 1]"));
    }
    if !(ST_MIN..=ST_MAX).contains(&(st.s_t as i64)) {
        return Err(LeanError::Domain("s_T outside [-9, 126]"));
    }
    let fin = |b: u32| {
        let x = Iv::of(b);
        if x.e == 255 { Err(LeanError::Fp32(Refusal::NanOrInf)) } else { Ok(x) }
    };
    let (w, m, v) = (fin(p.w)?, fin(p.m)?, fin(p.v)?);
    let gw = if let GIn::Word(b) = p.g { fin(b)? } else { Iv::of(0) };
    if v.s == 1 {
        return Err(LeanError::Domain("v must have sign 0"));
    }
    let c = Iv::of(st.c);
    let mut pk = Packer { cells: Vec::with_capacity(form.cells()), tr: Vec::with_capacity(form.ops().len()), ovr };
    pk.unp(OpId::UnpW, w, true);
    pk.unp(OpId::UnpM, m, true);
    pk.unp(OpId::UnpV, v, false);
    let (g, g_atom, g_scat) = match p.g {
        GIn::Word(b) => {
            pk.unp(OpId::UnpG, gw, true);
            (gw, b as u64, 0)
        }
        GIn::Int(gi) => (pk.castin(OpId::CastIn, gi)?, gi.n, 0),
        GIn::Tied(du, sc) => {
            let a = pk.castin(OpId::CastIn, du)?;
            let b = pk.castin(OpId::CastInS, sc)?;
            (pk.add(OpId::GAdd, a, b, true)?, du.n, sc.n)
        }
    };
    pk.mul(OpId::Sq, g, g)?;
    if form != OptForm::T7 {
        pk.tree(OpId::Tree, Iv::of(p.kids.0), Iv::of(p.kids.1))?;
    }
    let g1 = pk.mul(OpId::G1, g, c)?;
    let w1 = pk.mul(OpId::W1, Iv::of(pb.fac), w)?;
    let t1 = pk.mul(OpId::T1, Iv::of(pb.b1), m)?;
    let t2 = pk.mul(OpId::T2, Iv::of(pb.omb1), g1)?;
    let m1 = pk.add(OpId::M1, t1, t2, true)?;
    let gg = pk.mul(OpId::Gg, g1, g1)?;
    let t3 = pk.mul(OpId::T3, Iv::of(pb.b2), v)?;
    let t4 = pk.mul(OpId::T4, Iv::of(pb.omb2), gg)?;
    let v1 = pk.add(OpId::V1, t3, t4, false)?;
    let sv = pk.sqrt(OpId::Sv, v1)?;
    let dd = pk.divk(OpId::Dd, sv, Iv::of(pb.bc2s))?;
    let den = pk.add(OpId::Den, dd, Iv::of(pb.eps), false)?;
    let u = pk.divs(OpId::U, m1, den)?;
    let t5 = pk.mul(OpId::T5, Iv::of(pb.negstep), u)?;
    pk.add(OpId::W2, w1, t5, true)?;
    let (code, field) = pk.cast8(OpId::A11, w, st.s_t as i64)?;
    let out = |op: OpId| trace_out(&pk.tr, op) as u64;
    let atoms = Atoms {
        w: p.w as u64,
        m: p.m as u64,
        v: p.v as u64,
        g: g_atom,
        g_scat,
        c: st.c as u64,
        c_e: c.e as u64,
        c_f: c.f as u64,
        s_t: gl::from_i64(st.s_t as i64),
        w_next: out(OpId::W2),
        m_next: out(OpId::M1),
        v_next: out(OpId::V1),
        g_sq: out(OpId::Sq),
        w8_code: code as u64,
        w8_field: field,
    };
    debug_assert_eq!(pk.cells.len(), form.cells());
    Ok((LeanParamRecord { cells: pk.cells, atoms }, pk.tr))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fp8::{Fp8, Fp8Grid};
    use crate::tv::fp32_rne_ref as r;
    use crate::tv::recast_a11_ref::recast_fp32_bits;
    use crate::tv::SplitMix;
    use std::collections::BTreeMap;

    type Recipe = (f32, f32, f32, f32, f32);
    const RECIPE: Recipe = (3e-4, 0.1, 0.9, 0.95, 1e-8);
    const SEED: u64 = 0x7E1E_A115_0C0D_E001;

    fn hyper(t: u32, (lr, wd, b1, b2, eps): Recipe) -> AdamHyper {
        r::adam_hyper(t, lr.to_bits(), wd.to_bits(), b1.to_bits(), b2.to_bits(), eps.to_bits()).expect("hyper domain")
    }

    fn hypers() -> Vec<AdamHyper> {
        vec![
            hyper(1, RECIPE),
            hyper(2, RECIPE),
            hyper(1000, RECIPE),
            hyper(3, (1e-2, 0.0, 0.5, 0.999, 1e-6)),
            hyper(7, (1.0, 0.5, 0.9, 0.95, 1e-30)),
        ]
    }

    fn ctx_of(p: &ParamIn, st: &StepIn) -> LeanCtx {
        LeanCtx { hyper: st.hyper, dmask: p.dmask }
    }

    /// The separate oracle: the `fp32_rne_ref` chain in the A9 order and the
    /// forward E4M3 quantizer of `crate::fp8`.
    struct Want {
        ops: [u32; 16],
        code: u32,
        field: u64,
    }

    fn oracle(p: &ParamIn, st: &StepIn) -> Result<Want, (OpId, Refusal)> {
        let at = |op: OpId| move |e: Refusal| (op, e);
        let h = &st.hyper;
        let fac = if p.dmask { h.wdfac } else { ONE };
        let sq = r::mul(p.g, p.g).map_err(at(OpId::Sq))?;
        let g1 = r::mul(p.g, st.c).map_err(at(OpId::G1))?;
        let w1 = r::mul(fac, p.w).map_err(at(OpId::W1))?;
        let t1 = r::mul(h.b1, p.m).map_err(at(OpId::T1))?;
        let t2 = r::mul(h.omb1, g1).map_err(at(OpId::T2))?;
        let m1 = r::add(t1, t2).map_err(at(OpId::M1))?;
        let gg = r::mul(g1, g1).map_err(at(OpId::Gg))?;
        let t3 = r::mul(h.b2, p.v).map_err(at(OpId::T3))?;
        let t4 = r::mul(h.omb2, gg).map_err(at(OpId::T4))?;
        let v1 = r::add(t3, t4).map_err(at(OpId::V1))?;
        let sv = r::sqrt(v1).map_err(at(OpId::Sv))?;
        let dd = r::div(sv, h.bc2s).map_err(at(OpId::Dd))?;
        let den = r::add(dd, h.eps).map_err(at(OpId::Den))?;
        let u = r::div(m1, den).map_err(at(OpId::U))?;
        let t5 = r::mul(h.negstep, u).map_err(at(OpId::T5))?;
        let w2 = r::add(w1, t5).map_err(at(OpId::W2))?;
        let wu = r::unpack(p.w).map_err(at(OpId::UnpW))?;
        let q = Fp8::quantize_dyadic_on(Fp8Grid::Ocp448, wu.s == 1, wu.mant(), wu.exp_eff() - 150 + st.s_t);
        let code = (q.sign as u32) << 7 | (q.exp as u32) << 3 | q.mantissa as u32;
        let (sg, mi, k) = q.dyadic();
        let mag = gl::mul(mi as u64, gl::pow2(k - st.s_t));
        let field = if sg { gl::neg(mag) } else { mag };
        Ok(Want { ops: [sq, g1, w1, t1, t2, m1, gg, t3, t4, v1, sv, dd, den, u, t5, w2], code, field })
    }

    fn rw(rng: &mut SplitMix, elo: u32, ehi: u32, signed: bool) -> u32 {
        let e = elo + rng.below((ehi - elo + 1) as u64) as u32;
        let f = rng.below(1 << 23) as u32;
        let s = if signed { rng.below(2) as u32 } else { 0 };
        s << 31 | e << 23 | f
    }

    /// An `m` with `b1 m = -t2` exactly, if 1 is near `-t2 / b1`.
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

    /// Vector `i` of 16 classes: zeros, -0, subnormals, tiny, large, typical,
    /// zero gradient, `0 / big den`, exact `m1` cancellation, random, and A11
    /// saturation, subnormal codes, exact ties, the 448 edge, `w = 0`, tiny `v`.
    fn make_vec(rng: &mut SplitMix, i: usize, hs: &[AdamHyper]) -> (ParamIn, StepIn) {
        let hyper = hs[(i / 16) % hs.len()];
        let c = match i % 5 {
            0 | 3 => ONE,
            1 => rw(rng, 120, 126, false),
            2 => rw(rng, 60, 110, false),
            _ => 0x3F7F_FFFF,
        };
        let mut p = ParamIn {
            w: rw(rng, 105, 127, true),
            m: rw(rng, 95, 118, true),
            v: rw(rng, 70, 105, false),
            g: rw(rng, 95, 118, true),
            dmask: (i / 3) % 2 == 0,
        };
        let mut target = rng.below(13) as i32 - 10;
        let mut fixed = None;
        match i % 16 {
            0 => (p.w, p.m, p.v, p.g) = (0, 0, 0, 0),
            1 => (p.w, p.m, p.v, p.g) = (0x8000_0000, 0x8000_0000, 0, 0x8000_0000),
            2 => {
                p.w = rw(rng, 0, 0, true);
                p.m = rw(rng, 0, 0, true);
                p.v = rw(rng, 0, 0, false);
                p.g = rw(rng, 0, 0, true);
            }
            3 => {
                p.w = rw(rng, 1, 24, true);
                p.m = rw(rng, 1, 24, true);
                p.v = rw(rng, 1, 24, false);
                p.g = rw(rng, 1, 24, true);
            }
            4 => {
                p.w = rw(rng, 180, 226, true);
                p.m = rw(rng, 150, 186, true);
                p.v = rw(rng, 200, 246, false);
                p.g = rw(rng, 150, 186, true);
            }
            6 => p.g = if rng.below(2) == 0 { 0 } else { 0x8000_0000 },
            7 => {
                p.m = 0;
                p.g = 0;
                p.v = rw(rng, 150, 250, false);
            }
            9 => {
                p.w = rw(rng, 0, 230, true);
                p.m = rw(rng, 0, 230, true);
                p.v = rw(rng, 0, 240, false);
                p.g = rw(rng, 0, 186, true);
            }
            10 => {
                p.w = rw(rng, 120, 140, true);
                target = 8 + rng.below(4) as i32;
            }
            11 => target = -10 + rng.below(4) as i32,
            12 => {
                let s = rng.below(2) as u32;
                let e = 100 + rng.below(51) as u32;
                p.w = s << 31 | e << 23 | (rng.below(8) as u32) << 20 | 1 << 19;
                target = rng.below(14) as i32 - 6;
            }
            13 => {
                let edge = [432.0f32, 440.0, 447.0, 448.0, 449.0, 464.0, 480.0, 1e6];
                p.w = edge[rng.below(8) as usize].to_bits() | (rng.below(2) as u32) << 31;
                fixed = Some(0);
            }
            14 => p.w = 0,
            15 => {
                p.v = rw(rng, 0, 0, false);
                p.g = rw(rng, 0, 0, true);
                p.m = rw(rng, 0, 30, true);
            }
            _ => {}
        }
        let st0 = StepIn { hyper, c, s_t: 0 };
        if i % 16 == 8 {
            if let Some(m) = cancel_m(&p, &st0) {
                p.m = m;
            }
        }
        let ew = exp_of(p.w).max(1) as i32 - 127;
        let s_t = fixed.unwrap_or((target - ew).clamp(ST_MIN as i32, ST_MAX as i32));
        (p, StepIn { s_t, ..st0 })
    }

    fn corpus() -> Vec<(ParamIn, StepIn)> {
        let hs = hypers();
        let mut rng = SplitMix(SEED);
        let mut out = Vec::new();
        let mut i = 0;
        while out.len() < 256 {
            assert!(i < 4096, "corpus generator");
            let (p, st) = make_vec(&mut rng, i, &hs);
            i += 1;
            if oracle(&p, &st).is_ok() {
                out.push((p, st));
            }
        }
        out
    }

    fn general_core(t: &OpTrace) -> Option<(CoreCfg, CoreInI)> {
        match t.aux {
            Aux::Core(inp) => Some((core_cfg(t.kind), inp)),
            Aux::Cast(a) => Some((C8, a.inp)),
            _ => None,
        }
    }

    fn core_of(rec: &LeanParamRecord, t: &OpTrace) -> CoreVals {
        core_read(core_cfg(t.kind), &rec.cells[t.off + front_cells(t.kind)..])
    }

    fn forged(p: &ParamIn, st: &StepIn, op: OpId, out: u32, choice: Option<Choice>, sat: Option<bool>) -> LeanParamRecord {
        let o = Override { op, out, choice, sat, adaptive: true };
        pack_inner(p, st, Some(o))
            .or_else(|_| pack_inner(p, st, Some(Override { adaptive: false, ..o })))
            .expect("the forgery packs")
            .0
    }

    #[derive(Default)]
    struct AllFail {
        fails: Vec<String>,
    }

    impl Sink for AllFail {
        fn gate(&mut self, op: OpId, fam: Fam, v: F) {
            if v != F::Z {
                self.fails.push(format!("{op:?} {fam:?}"));
            }
        }
        fn look(&mut self, op: OpId, kind: LookupKind, key: F, vals: [F; 3]) {
            if !lookup_ok(kind, key, vals).0 {
                self.fails.push(format!("{op:?} {kind:?}"));
            }
        }
    }

    fn all_fails(rec: &LeanParamRecord, ctx: &LeanCtx) -> Vec<String> {
        let mut sk = AllFail::default();
        eval_record(&rec.cells, &rec.atoms, &lean_pubs(ctx).expect("pubs"), &mut sk);
        sk.fails
    }

    #[derive(Default)]
    struct Count {
        marks: Vec<(OpId, usize)>,
        gates: BTreeMap<OpId, usize>,
        looks: Vec<(OpId, LookupKind)>,
    }

    impl Sink for Count {
        fn mark(&mut self, op: OpId, at: usize) {
            self.marks.push((op, at));
        }
        fn gate(&mut self, op: OpId, _: Fam, _: F) {
            *self.gates.entry(op).or_default() += 1;
        }
        fn look(&mut self, op: OpId, kind: LookupKind, _: F, _: [F; 3]) {
            self.looks.push((op, kind));
        }
    }

    #[test]
    fn layout_counts_match_the_compile_time_budget() {
        for (i, (op, _)) in OPS.iter().enumerate() {
            assert_eq!(*op as usize, i, "OPS order");
        }
        let (p, st) = corpus()[5];
        let rec = pack_param_record(&p, &st).expect("pack");
        let mut ct = Count::default();
        let used = eval_record(&rec.cells, &rec.atoms, &lean_pubs(&ctx_of(&p, &st)).unwrap(), &mut ct);
        assert_eq!((used, ct.looks.len()), (CELLS_PER_PARAM, LOOKUPS_PER_PARAM));
        assert_eq!(ct.marks.len(), OPS.len());
        for (k, &(op, kind)) in OPS.iter().enumerate() {
            let (o, start) = ct.marks[k];
            let end = ct.marks.get(k + 1).map_or(used, |m| m.1);
            let nl = ct.looks.iter().filter(|l| l.0 == op).count();
            assert_eq!(o, op);
            assert_eq!((end - start, nl), kind_cost(kind), "{op:?}");
            eprintln!("[M] {op:?} ({kind:?}): {} cells, {nl} lookups, {} gates", end - start, ct.gates[&op]);
        }
        let mut by: BTreeMap<LookupKind, usize> = BTreeMap::new();
        for (_, k) in &ct.looks {
            *by.entry(*k).or_default() += 1;
            if let LookupKind::Range(b) = k {
                assert!((1..=24).contains(b));
            }
        }
        let ng: usize = ct.gates.values().sum();
        eprintln!("[M] CELLS_PER_PARAM = {CELLS_PER_PARAM}, LOOKUPS_PER_PARAM = {LOOKUPS_PER_PARAM}, gates = {ng}");
        eprintln!("[M] leaves by kind: {by:?}");
    }

    #[test]
    fn parity_256_vectors_bit_exact_with_constraints_and_lookups() {
        let hs = hypers();
        let mut rng = SplitMix(SEED);
        let (mut acc, mut refused, mut i) = (0usize, 0usize, 0usize);
        let mut cov: BTreeMap<&str, usize> = BTreeMap::new();
        let mut bump = |k: &'static str, on: bool| *cov.entry(k).or_default() += on as usize;
        while acc < 256 {
            assert!(i < 4096, "generator");
            let (p, st) = make_vec(&mut rng, i, &hs);
            i += 1;
            let (want, got) = (oracle(&p, &st), pack_inner(&p, &st, None));
            let (w, rec, tr) = match (want, got) {
                (Err(a), Err(LeanError::Fp32(b))) => {
                    assert_eq!(a.1, b, "vector {i}: refusal parity");
                    refused += 1;
                    continue;
                }
                (Ok(w), Ok((rec, tr))) => (w, rec, tr),
                (a, b) => panic!("vector {i}: oracle {:?} vs pack {:?}", a.map(|w| w.ops), b.map(|_| ())),
            };
            assert!(tr.iter().all(|t| t.out == t.honest));
            for (k, &o) in w.ops.iter().enumerate() {
                assert_eq!(tr[4 + k].out, o, "vector {i}: {:?}", tr[4 + k].op);
            }
            let a = &rec.atoms;
            assert_eq!([a.w_next, a.m_next, a.v_next, a.g_sq], [w.ops[15], w.ops[5], w.ops[9], w.ops[0]].map(u64::from));
            assert_eq!((a.w8_code, a.w8_field), (w.code as u64, w.field), "vector {i}: A11");
            let rf = recast_fp32_bits(p.w, st.s_t).expect("s_T in range");
            assert_eq!((a.w8_code, a.w8_field), (rf.code as u64, rf.field_canon), "vector {i}: A11 vs recast");
            let vals = check_param_record_constraints(&rec, &ctx_of(&p, &st)).unwrap_or_else(|e| panic!("vector {i}: {e:?}"));
            assert_eq!(vals.len(), LOOKUPS_PER_PARAM);
            assert!(vals.iter().all(|&x| x < 1 << 24));
            for t in &tr {
                let Some((cfg, inp)) = general_core(t) else { continue };
                let v = core_of(&rec, t);
                let nsh = inp.n << v.lsh;
                let q = v.lsb + 2 * v.q1 + (v.hq << (cfg.mw - 1));
                let rlo = v.r0 + (v.r1 << 24);
                assert!(r::core_split_ok(nsh, bitlen(nsh) as u32, v.dpos as u32, q, v.g, rlo), "vector {i}: {:?}", t.op);
                bump("core clamp cl=1", v.cl == 1);
                bump("core left shift", v.lsh > 0);
                bump("core carry", v.carry == 1);
                bump("core tie G=1 S=0", v.g == 1 && v.s == 0);
            }
            let ins = [p.w, p.m, p.v, p.g];
            let (m1, t1, den) = (w.ops[5], w.ops[3], w.ops[12]);
            let nc = core_cells(C8);
            let f8 = &rec.cells[tr[OpId::A11 as usize].off + nc..];
            bump("c < 1", st.c != ONE);
            bump("c = 1", st.c == ONE);
            bump("dmask 0", !p.dmask);
            bump("dmask 1", p.dmask);
            bump("g = +-0", p.g & 0x7FFF_FFFF == 0);
            bump("subnormal input", ins.iter().any(|&x| exp_of(x) == 0 && x & 0x7F_FFFF != 0));
            bump("negative input", ins.iter().any(|&x| x >> 31 == 1));
            bump("large input (e >= 180)", ins.iter().any(|&x| exp_of(x) >= 180));
            bump("m1 exact cancellation", m1 == 0 && t1 & 0x7FFF_FFFF != 0);
            bump("u = 0 with den >= 1", m1 & 0x7FFF_FFFF == 0 && exp_of(den) >= 127);
            bump("u = 0 with den < 2^-26", m1 & 0x7FFF_FFFF == 0 && exp_of(den) < 101);
            bump("w2 subnormal", exp_of(w.ops[15]) == 0 && w.ops[15] & 0x7F_FFFF != 0);
            bump("a11 saturated", f8[0] == 1);
            bump("a11 subnormal code", f8[1] == 0 && f8[2] != 0);
            bump("a11 -0 code kept", w.code == 0x80);
            bump("a11 zero code", w.code & 0x7F == 0);
            acc += 1;
        }
        eprintln!("[M] parity: {acc} vectors bit-exact, {refused} refused by name in both, {i} generated");
        let mut by_op: BTreeMap<OpId, usize> = BTreeMap::new();
        let mut extra = 0usize;
        for me in 120..=254u32 {
            for w in [ONE, 0xFF7F_FFFF] {
                let p = ParamIn { w, m: me << 23 | 0x12_3456, v: 0, g: 0, dmask: false };
                let st = StepIn { hyper: hs[4], c: ONE, s_t: 0 };
                match (oracle(&p, &st), pack_param_record(&p, &st)) {
                    (Err((op, a)), Err(LeanError::Fp32(b))) => {
                        assert_eq!(a, b, "sweep {me}: refusal parity");
                        *by_op.entry(op).or_default() += 1;
                    }
                    (Ok(want), Ok(rec)) => {
                        assert_eq!(rec.atoms.w_next, want.ops[15] as u64, "sweep {me}");
                        assert!(check_param_record_constraints(&rec, &ctx_of(&p, &st)).is_ok());
                        extra += 1;
                    }
                    (a, b) => panic!("sweep {me}: oracle {:?} vs pack {:?}", a.map(|w| w.ops), b.map(|_| ())),
                }
            }
        }
        eprintln!("[M] overflow sweep: refused by name in both at {by_op:?}; {extra} more bit-exact");
        assert!(by_op.contains_key(&OpId::U) && by_op.contains_key(&OpId::T5) && by_op.contains_key(&OpId::W2));
        for (k, n) in &cov {
            eprintln!("[M] coverage {k}: {n}");
        }
        for k in [
            "c < 1",
            "c = 1",
            "dmask 0",
            "dmask 1",
            "g = +-0",
            "subnormal input",
            "negative input",
            "large input (e >= 180)",
            "m1 exact cancellation",
            "u = 0 with den >= 1",
            "u = 0 with den < 2^-26",
            "core clamp cl=1",
            "core left shift",
            "core carry",
            "core tie G=1 S=0",
            "a11 saturated",
            "a11 subnormal code",
        ] {
            assert!(cov.get(k).copied().unwrap_or(0) > 0, "no vector covers {k}");
        }
    }

    const NAMED: [(OpId, u32); 6] =
        [(OpId::W2, 32), (OpId::M1, 32), (OpId::V1, 32), (OpId::Sq, 32), (OpId::G1, 32), (OpId::A11, 8)];

    fn set_c(rec: &mut LeanParamRecord, c: u32) {
        rec.atoms.c = c as u64;
        rec.atoms.c_e = exp_of(c) as u64;
        rec.atoms.c_f = (c & 0x7F_FFFF) as u64;
    }

    #[test]
    fn flipping_any_bit_of_a_named_word_is_refused_by_the_composed_check() {
        let mut sites: BTreeMap<String, usize> = BTreeMap::new();
        let (mut n, mut ctl) = (0usize, 0usize);
        let mut note = |op: &str, e: LeanRefusal| *sites.entry(format!("{op} at {:?} {:?}", e.op, e.site)).or_default() += 1;
        for (p, st) in corpus() {
            let ctx = ctx_of(&p, &st);
            let (base, tr) = pack_inner(&p, &st, None).unwrap();
            for (op, bits) in NAMED {
                let hon = tr[op as usize].out;
                for b in 0..bits {
                    let rec = forged(&p, &st, op, hon ^ 1 << b, None, None);
                    let e = check_param_record_constraints(&rec, &ctx).expect_err("a flipped word is accepted");
                    note(&format!("{op:?}"), e);
                    n += 1;
                }
            }
            let g1 = tr[OpId::G1 as usize].out;
            for b in 0..32 {
                let c2 = st.c ^ 1 << b;
                if b == 31 || !c_ok(c2) {
                    let mut rec = base.clone();
                    if b == 31 {
                        rec.atoms.c = c2 as u64;
                    } else {
                        set_c(&mut rec, c2);
                    }
                    note("c", check_param_record_constraints(&rec, &ctx).expect_err("c out of domain accepted"));
                    n += 1;
                    continue;
                }
                let rec = forged(&p, &StepIn { c: c2, ..st }, OpId::G1, g1, None, None);
                let res = check_param_record_constraints(&rec, &ctx);
                if r::mul(p.g, c2) == Ok(g1) {
                    assert!(res.is_ok(), "c' with the same g1 is an honest record");
                    ctl += 1;
                } else {
                    note("c", res.expect_err("a flipped c is accepted"));
                    n += 1;
                }
            }
        }
        eprintln!("[M] composed flip forgeries refused: {n}/{n}; honest c' controls accepted: {ctl}");
        for (k, v) in &sites {
            eprintln!("[M]   {k}: {v}");
        }
        assert!(n >= 256 * 192 && ctl > 0);
    }

    fn choices(kind: Kind) -> Vec<(Option<Choice>, Option<bool>)> {
        let bools = [false, true];
        let mut v = Vec::new();
        let mut push = |dpos: u32, lsh: u32, cl: bool, sat: Option<bool>| {
            for carry in bools {
                for g in bools {
                    for sr in bools {
                        for inc in bools {
                            v.push((Some(Choice { dpos, lsh, cl, carry, g, sr, inc }), sat));
                        }
                    }
                }
            }
        };
        match kind {
            Kind::Sqrt | Kind::DivK => {
                for k in 0..=if kind == Kind::Sqrt { 52 } else { 1 } {
                    push(k, 0, false, None);
                }
            }
            _ => {
                let cfg = core_cfg(kind);
                let sat = (kind == Kind::Cast8).then_some(false);
                for dpos in 0..=cfg.dmax {
                    for lsh in 0..=if cfg.ls && dpos == 0 { 24 } else { 0 } {
                        push(dpos, lsh, false, sat);
                        if cfg.cl && dpos == cfg.dmax {
                            push(dpos, lsh, true, sat);
                        }
                    }
                }
            }
        }
        v.push((None, None));
        if kind == Kind::Cast8 {
            v.push((None, Some(true)));
            v.push((None, Some(false)));
        }
        v
    }

    fn bridge(rec: &mut LeanParamRecord, op: OpId, t: u32, sl: &[u64]) {
        match op {
            OpId::W2 => rec.atoms.w_next = t as u64,
            OpId::M1 => rec.atoms.m_next = t as u64,
            OpId::V1 => rec.atoms.v_next = t as u64,
            OpId::Sq => rec.atoms.g_sq = t as u64,
            OpId::A11 => {
                let nc = core_cells(C8);
                rec.atoms.w8_code = t as u64;
                rec.atoms.w8_field = gl::mul(sl[nc + 6], sl[nc + 7]);
            }
            _ => {}
        }
    }

    /// Every forger choice of `op`'s cells that claims `tgt`, checked on `op`:
    /// `(choices tried, choices accepted)`; a wrong claim accepted panics.
    fn search(base: &LeanParamRecord, tr: &[OpTrace], ctx: &LeanCtx, op: OpId, tgt: u32) -> (usize, usize) {
        search_mu(base, tr, ctx, op, tgt, Mutant::Spec, true)
    }

    fn search_mu(
        base: &LeanParamRecord,
        tr: &[OpTrace],
        ctx: &LeanCtx,
        op: OpId,
        tgt: u32,
        mu: Mutant,
        strict: bool,
    ) -> (usize, usize) {
        search_form(OptForm::T7, base, tr, ctx, op, tgt, mu, strict)
    }

    #[allow(clippy::too_many_arguments)]
    fn search_form(
        form: OptForm,
        base: &LeanParamRecord,
        tr: &[OpTrace],
        ctx: &LeanCtx,
        op: OpId,
        tgt: u32,
        mu: Mutant,
        strict: bool,
    ) -> (usize, usize) {
        let t = *tr.iter().find(|t| t.op == op).expect("op in the trace");
        let len = kind_cost(t.kind).0;
        let hon = &base.cells[t.off..t.off + len];
        let cs = choices(t.kind);
        let mut ok = 0;
        for &(ch, sat) in &cs {
            let sl = forge_cells(t.kind, hon, &t.aux, tgt, ch, sat);
            let mut rec = base.clone();
            rec.cells[t.off..t.off + len].copy_from_slice(&sl);
            bridge(&mut rec, op, tgt, &sl);
            if run_check_form(form, &rec, ctx, mu, Some(op), false).is_ok() {
                if strict {
                    assert_eq!(tgt, t.out, "{op:?}: claim {tgt:#x} (true {:#x}) accepted with {ch:?} sat {sat:?}", t.out);
                }
                ok += 1;
            }
        }
        (cs.len(), ok)
    }

    /// The forger must rebuild the true output from its own choices.
    fn control(base: &LeanParamRecord, tr: &[OpTrace], ctx: &LeanCtx, op: OpId) -> usize {
        let (_, ok) = search(base, tr, ctx, op, tr[op as usize].out);
        assert!(ok >= 1, "{op:?}: the forger cannot rebuild the honest output");
        ok
    }

    #[test]
    fn adaptive_witness_search_finds_no_second_output() {
        let corp = corpus();
        let (mut n, mut nv, mut ctl) = (0usize, 0usize, 0usize);
        for k in (0..corp.len()).step_by(8) {
            let (p, st) = corp[k];
            let ctx = ctx_of(&p, &st);
            let (base, tr) = pack_inner(&p, &st, None).unwrap();
            for (op, bits) in NAMED {
                ctl += control(&base, &tr, &ctx, op);
                for b in 0..bits {
                    // The mul sign is affine in the input signs: no cell holds it.
                    if b == 31 && op == OpId::G1 {
                        continue;
                    }
                    n += search(&base, &tr, &ctx, op, tr[op as usize].out ^ 1 << b).0;
                }
            }
            let g1 = tr[OpId::G1 as usize].out;
            for b in 0..31 {
                let c2 = st.c ^ 1 << b;
                if !c_ok(c2) || r::mul(p.g, c2) == Ok(g1) {
                    continue;
                }
                if let Ok((b2, tr2)) = pack_inner(&p, &StepIn { c: c2, ..st }, None) {
                    n += search(&b2, &tr2, &ctx, OpId::G1, g1).0;
                }
            }
            nv += 1;
        }
        eprintln!("[M] adaptive forgeries of the named words refused at their op: {n} over {nv} vectors");
        let mut m = 0usize;
        let rest = [OpId::W1, OpId::T1, OpId::T2, OpId::Gg, OpId::T3, OpId::T4, OpId::Sv, OpId::Dd, OpId::Den, OpId::U, OpId::T5];
        for k in (3..corp.len()).step_by(43) {
            let (p, st) = corp[k];
            let ctx = ctx_of(&p, &st);
            let (base, tr) = pack_inner(&p, &st, None).unwrap();
            for op in rest {
                ctl += control(&base, &tr, &ctx, op);
                for b in 0..31 {
                    m += search(&base, &tr, &ctx, op, tr[op as usize].out ^ 1 << b).0;
                }
            }
        }
        eprintln!("[M] adaptive forgeries of the other 11 ops refused at their op: {m}");
        eprintln!("[M] positive controls: the same search rebuilds every honest output ({ctl} accepted choices)");
    }

    #[test]
    fn wrap_forgery_of_zero_times_zero_at_dpos_63_is_refused() {
        let p = ParamIn { w: 0.75f32.to_bits(), m: 0, v: 0, g: 0, dmask: false };
        let st = StepIn { hyper: hyper(1, RECIPE), c: ONE, s_t: 0 };
        let ctx = ctx_of(&p, &st);
        let (mut rec, tr) = pack_inner(&p, &st, None).unwrap();
        let t = tr[OpId::Sq as usize];
        let Aux::Core(inp) = t.aux else { panic!("Sq aux") };
        assert_eq!((inp.n, inp.eraw), (0, -148));
        let (q, g, rlo) = r::WRAP_FORGERY_00;
        assert_eq!(r::core_split_field(63, q, g, rlo), 0, "the bare field relation holds");
        assert!(!r::core_split_ok(0, 0, 63, q, g, rlo), "the reference guard refuses it");
        let hfm1 = (1u64 << 62) - 1;
        let e = gl::from_i64(inp.eraw + 63 + 1);
        let v = CoreVals {
            dpos: 63,
            hfm1,
            nz: 1,
            qcap: 1,
            pl: 1,
            lsb: 1,
            q1: (1 << 22) - 1,
            hq: 1,
            g,
            r0: rlo & M24,
            r1: rlo >> 24,
            s0: (hfm1 - rlo) & M24,
            sr: 1,
            invr: inv(rlo),
            s: 1,
            tsl: 1,
            carry: 1,
            e,
            f: 0,
            h: 1,
            ..CoreVals::default()
        };
        assert_eq!(v.lsb + 2 * v.q1 + (v.hq << 23), q);
        rec.cells[t.off..t.off + core_cells(CM)].copy_from_slice(&core_vec(CM, &v));
        rec.atoms.g_sq = gl::mul(e, 1 << 23);
        assert!(run_check(&rec, &ctx, Mutant::Spec, None, true).is_ok(), "every polynomial gate holds");
        let err = check_param_record_constraints(&rec, &ctx).expect_err("the wrap forgery is accepted");
        assert_eq!((err.op, err.site), (Some(OpId::Sq), Site::Tuple(Tag::D49)));
        let fails = all_fails(&rec, &ctx);
        assert!(fails.iter().all(|f| f.starts_with("Sq ")) && fails.len() >= 3);
        eprintln!("[M] 0*0 Dpos 63 forgery: gates 0 failed; first refusal {:?}; all failed leaves {fails:?}", err.site);
    }

    #[test]
    fn a_limb_at_or_above_2_pow_24_is_caught_by_its_range_leaf() {
        let p = ParamIn { w: 0.75f32.to_bits(), m: (-1e-3f32).to_bits(), v: 1e-6f32.to_bits(), g: 0x1900_0000, dmask: true };
        let st = StepIn { hyper: hyper(1, RECIPE), c: ONE, s_t: 0 };
        let ctx = ctx_of(&p, &st);
        let (base, tr) = pack_inner(&p, &st, None).unwrap();
        let mut cases = Vec::new();
        let t = tr[OpId::Sq as usize];
        let mut v = core_of(&base, &t);
        assert_eq!((v.r0, v.r1), (0, 1 << 22), "rlo = 2^46");
        v.r0 += 1 << 24;
        v.r1 -= 1;
        let mut rec = base.clone();
        rec.cells[t.off..t.off + core_cells(CM)].copy_from_slice(&core_vec(CM, &v));
        cases.push((OpId::Sq, rec));
        let t = tr[OpId::W2 as usize];
        let mut v = core_of(&base, &t);
        v.s0 += 1 << 24;
        let mut rec = base.clone();
        rec.cells[t.off + F_AS..t.off + F_AS + core_cells(CA)].copy_from_slice(&core_vec(CA, &v));
        cases.push((OpId::W2, rec));
        for (op, rec) in cases {
            assert!(run_check(&rec, &ctx, Mutant::Spec, None, true).is_ok(), "{op:?}: gates hold");
            let e = check_param_record_constraints(&rec, &ctx).expect_err("an out-of-range limb is accepted");
            assert_eq!((e.op, e.site), (Some(op), Site::Range(24)));
            assert!(e.value >= 1 << 24);
            eprintln!("[M] {op:?} limb {:#x}: refused at {:?} leaf {}", e.value, e.site, e.index);
        }
    }

    #[test]
    fn the_wrap_guard_column_is_the_core_split_ok_bound() {
        for dpos in 0..=63i64 {
            let qbits = (62 - dpos).clamp(0, 24) as u32;
            match tuple_entry(Tag::D49, dpos) {
                Some([hfm1, nz, qcap]) => {
                    assert_eq!(qcap, 1u64 << qbits);
                    assert_eq!(hfm1 + nz, if dpos == 0 { 0 } else { 1 << (dpos - 1) });
                    for q in [qcap - 1, qcap, qcap + 1] {
                        assert_eq!(q < qcap, q >> qbits == 0);
                    }
                    assert!(((qcap - 1) as u128) << dpos < 1u128 << 62);
                }
                None => assert!(dpos > 49),
            }
        }
        for cfg in [CA, CN, CD, C8] {
            assert!((((1u128 << 24) - 1) << cfg.dmax) + (1u128 << cfg.dmax) <= 1u128 << 62);
        }
    }

    #[test]
    fn each_constraint_mutant_is_killed_by_its_paired_forgery() {
        let pq = ParamIn { w: 0.75f32.to_bits(), m: (-1e-3f32).to_bits(), v: 1e-6f32.to_bits(), g: 0x1900_0000, dmask: true };
        let sq = StepIn { hyper: hyper(1, RECIPE), c: ONE, s_t: 0 };
        let p = ParamIn { g: 2.5e-3f32.to_bits(), ..pq };
        let st = StepIn { hyper: hyper(2, RECIPE), c: 0.5f32.to_bits(), s_t: 3 };
        let (cq, cx) = (ctx_of(&pq, &sq), ctx_of(&p, &st));
        let (_, trq) = pack_inner(&pq, &sq, None).unwrap();
        assert_eq!(trq[OpId::Sq as usize].out, 0, "(2^-77)^2 rounds to +0");
        let qch = Choice { dpos: 49, lsh: 0, cl: true, carry: false, g: false, sr: true, inc: false };
        let rq = forged(&pq, &sq, OpId::Sq, 0x0000_8000, Some(qch), None);
        let v = core_of(&rq, &trq[OpId::Sq as usize]);
        let rlo = v.r0 + (v.r1 << 24);
        assert_eq!(r::core_split_field(49, 1 << 15, 0, rlo), 1 << 46, "the bare field relation holds");
        assert!(!r::core_split_ok(1 << 46, 47, 49, 1 << 15, 0, rlo));

        let (base, tr) = pack_inner(&p, &st, None).unwrap();
        let tw = tr[OpId::W2 as usize];
        assert!(exp_of(tw.out) != 0 && tw.out & 0x7F_FFFF != 0);
        let hv = core_of(&base, &tw);
        let hch = Choice {
            dpos: hv.dpos as u32,
            lsh: hv.lsh as u32,
            cl: false,
            carry: true,
            g: hv.g == 1,
            sr: hv.sr == 1,
            inc: hv.g & (hv.s | hv.lsb) == 1,
        };
        let rc = forged(&p, &st, OpId::W2, tw.out & 0x807F_FFFF, Some(hch), None);
        let m1 = tr[OpId::M1 as usize].out;
        assert!(m1 & 0x7FFF_FFFF != 0);
        let rs = forged(&p, &st, OpId::M1, m1 ^ 0x8000_0000, None, None);
        let mut rl = base.clone();
        rl.atoms.w_next ^= 1;

        let cases = [
            (Mutant::SkipQBound, &rq, &cq, OpId::Sq, Site::QBound),
            (Mutant::SkipCarry, &rc, &cx, OpId::W2, Site::Gate(Fam::Carry)),
            (Mutant::SkipSign, &rs, &cx, OpId::M1, Site::Gate(Fam::Sign)),
            (Mutant::SkipLink, &rl, &cx, OpId::W2, Site::Gate(Fam::Link)),
        ];
        let honest = [pack_param_record(&pq, &sq).unwrap(), base.clone()];
        for (mu, rec, ctx, op, site) in cases {
            let e = check_param_record_constraints(rec, ctx).expect_err("spec refuses the paired forgery");
            assert_eq!((e.op, e.site), (Some(op), site), "{mu:?}");
            assert!(check_param_record_mutant(rec, ctx, mu).is_ok(), "{mu:?} must accept its paired forgery");
            for (h, c) in honest.iter().zip([&cq, &cx]) {
                assert!(check_param_record_mutant(h, c, mu).is_ok(), "{mu:?} keeps honest records");
            }
            for (mu2, rec2, ctx2, _, _) in cases {
                if mu2 != mu {
                    assert!(check_param_record_mutant(rec2, ctx2, mu).is_err(), "{mu:?} must not accept the {mu2:?} forgery");
                }
            }
            eprintln!("[M] mutant {mu:?}: killed (spec refuses at {:?} {:?}; mutant accepts)", e.op, e.site);
        }
        // The adaptive search finds each planted core weakness on its own.
        let bq = pack_param_record(&pq, &sq).unwrap();
        let planted = [
            (Mutant::SkipQBound, &bq, &trq, &cq, OpId::Sq, trq[OpId::Sq as usize].out ^ 0x8000),
            (Mutant::SkipCarry, &base, &tr, &cx, OpId::W2, tw.out & 0x807F_FFFF),
            (Mutant::SkipSign, &base, &tr, &cx, OpId::M1, m1 ^ 0x8000_0000),
        ];
        for (mu, b, t, c, op, tgt) in planted {
            let (tried, ok) = search_mu(b, t, c, op, tgt, mu, false);
            assert!(ok >= 1, "{mu:?}: the search misses the planted weakness");
            assert_eq!(search_mu(b, t, c, op, tgt, Mutant::Spec, false).1, 0, "{mu:?}: spec");
            eprintln!("[M] search under {mu:?}: {ok} of {tried} wrong-claim choices accepted (spec: 0)");
        }
    }

    #[derive(Default)]
    struct Vals {
        g: Vec<F>,
        l: Vec<F>,
    }

    impl Sink for Vals {
        fn gate(&mut self, _: OpId, _: Fam, v: F) {
            self.g.push(v);
        }
        fn look(&mut self, _: OpId, _: LookupKind, key: F, vals: [F; 3]) {
            self.l.push(key);
            self.l.extend(vals);
        }
    }

    fn degree(ys: &[F]) -> usize {
        let (mut d, mut deg, mut k) = (ys.to_vec(), 0, 0);
        loop {
            if d.iter().any(|&x| x != F::Z) {
                deg = k;
            }
            if d.len() == 1 {
                return deg;
            }
            d = d.windows(2).map(|w| w[1] - w[0]).collect();
            k += 1;
        }
    }

    /// Max gate and leaf degree of `form` on 4 random lines (7 points each).
    fn line_degrees(form: OptForm, pb: &Pubs, seed: u64) -> (usize, usize, usize) {
        let mut rng = SplitMix(seed);
        let (nc, na) = (form.cells(), 15);
        let (mut dg, mut dl, mut ng) = (0usize, 0usize, 0usize);
        for _ in 0..4 {
            let a: Vec<u64> = (0..nc + na).map(|_| rng.below(gl::P)).collect();
            let b: Vec<u64> = (0..nc + na).map(|_| rng.below(gl::P)).collect();
            let pts: Vec<Vals> = (0..7u64)
                .map(|t| {
                    let x: Vec<u64> = a.iter().zip(&b).map(|(&a, &b)| gl::add(a, gl::mul(b, t))).collect();
                    let s = &x[nc..];
                    let at = Atoms {
                        w: s[0],
                        m: s[1],
                        v: s[2],
                        g: s[3],
                        g_scat: s[14],
                        c: s[4],
                        c_e: s[5],
                        c_f: s[6],
                        s_t: s[7],
                        w_next: s[8],
                        m_next: s[9],
                        v_next: s[10],
                        g_sq: s[11],
                        w8_code: s[12],
                        w8_field: s[13],
                    };
                    let mut sk = Vals::default();
                    eval_form(form, &x[..nc], &at, pb, &mut sk);
                    sk
                })
                .collect();
            ng = pts[0].g.len();
            for j in 0..ng {
                dg = dg.max(degree(&pts.iter().map(|v| v.g[j]).collect::<Vec<_>>()));
            }
            for j in 0..pts[0].l.len() {
                dl = dl.max(degree(&pts.iter().map(|v| v.l[j]).collect::<Vec<_>>()));
            }
        }
        (dg, dl, ng)
    }

    #[test]
    fn gate_degree_measured_on_random_lines_is_at_most_2() {
        let (p, st) = corpus()[5];
        let pb = lean_pubs(&ctx_of(&p, &st)).unwrap();
        let (dg, dl, ng) = line_degrees(OptForm::T7, &pb, SEED ^ 0xDE6);
        eprintln!("[M] max gate degree {dg} over {ng} gates; max lookup-leaf degree {dl} (4 random lines, 7 points)");
        assert_eq!(dg, 2, "every gate has degree <= 2 and some gate has degree 2");
        assert_eq!(dl, 1, "every lookup leaf is affine in cells and atoms");
    }

    #[test]
    fn refusals_by_name() {
        let st = StepIn { hyper: hyper(1, RECIPE), c: ONE, s_t: 0 };
        let p = ParamIn { w: 0.5f32.to_bits(), m: 0, v: 0, g: 1e-3f32.to_bits(), dmask: true };
        let pack = |p: ParamIn, st: StepIn| pack_param_record(&p, &st).err();
        assert_eq!(pack(p, st), None);
        assert_eq!(pack(ParamIn { w: 0x7F80_0000, ..p }, st), Some(LeanError::Fp32(Refusal::NanOrInf)));
        assert_eq!(pack(ParamIn { g: 0x6280_0000, ..p }, st), Some(LeanError::Fp32(Refusal::Overflow)));
        assert_eq!(r::mul(0x6280_0000, 0x6280_0000), Err(Refusal::Overflow));
        assert!(matches!(pack(ParamIn { v: 0x8000_0001, ..p }, st), Some(LeanError::Domain(_))));
        assert!(matches!(pack(p, StepIn { c: 1.5f32.to_bits(), ..st }), Some(LeanError::Domain(_))));
        assert!(matches!(pack(p, StepIn { c: 0, ..st }), Some(LeanError::Domain(_))));
        assert!(matches!(pack(p, StepIn { s_t: 127, ..st }), Some(LeanError::Domain(_))));
        assert_eq!(pack(p, StepIn { s_t: -9, ..st }), None);
        assert!(matches!(pack(p, StepIn { s_t: -10, ..st }), Some(LeanError::Domain(_))));
        assert!(recast_fp32_bits(p.w, -10).is_err() && recast_fp32_bits(p.w, -9).is_ok());
        let b1_zero = StepIn { hyper: hyper(1, (3e-4, 0.1, 0.0, 0.95, 1e-8)), ..st };
        assert!(matches!(pack(p, b1_zero), Some(LeanError::Domain(_))));
        let neg_wd = StepIn { hyper: hyper(1, (1.0, 2.0, 0.9, 0.95, 1e-8)), ..st };
        let zero_wd = StepIn { hyper: hyper(1, (1.0, 1.0, 0.9, 0.95, 1e-8)), ..st };
        assert_eq!((neg_wd.hyper.wdfac, zero_wd.hyper.wdfac), ((-1.0f32).to_bits(), 0), "lr wd >= 1");
        for dmask in [true, false] {
            for bad in [neg_wd, zero_wd] {
                assert!(matches!(pack(ParamIn { dmask, ..p }, bad), Some(LeanError::Domain(_))), "dmask {dmask}");
            }
        }
        let rec = pack_param_record(&p, &st).unwrap();
        let ctx = ctx_of(&p, &st);
        let site = |rec: &LeanParamRecord, cx: &LeanCtx| check_param_record_constraints(rec, cx).err().map(|e| e.site);
        let mut r1 = rec.clone();
        r1.atoms.c_e = 0;
        assert_eq!(site(&r1, &ctx), Some(Site::AtomDomain));
        for s in [200, 127, -10, -126] {
            let mut r2 = rec.clone();
            r2.atoms.s_t = gl::from_i64(s);
            assert_eq!(site(&r2, &ctx), Some(Site::AtomDomain), "s_T {s}");
        }
        let mut cx = ctx;
        cx.hyper.bc2s = 0x3F80_0001;
        assert_eq!(site(&rec, &cx), Some(Site::PublicDomain));
        for wdfac in [(-0.5f32).to_bits(), 0x8000_0000, 0, 0x0000_0001] {
            for dmask in [true, false] {
                let cx = LeanCtx { hyper: AdamHyper { wdfac, ..ctx.hyper }, dmask };
                assert_eq!(site(&rec, &cx), Some(Site::PublicDomain), "wdfac {wdfac:#x} dmask {dmask}");
            }
        }
        let mut r3 = rec.clone();
        r3.cells[7] = gl::P;
        assert_eq!(site(&r3, &ctx), Some(Site::Shape));
        let mut r4 = rec.clone();
        r4.cells.pop();
        assert_eq!(site(&r4, &ctx), Some(Site::Shape));
    }

    /// The A11 gadget alone: cells, code, field and aux from the packer.
    fn cast_only(w: u32, st: i32) -> (Vec<u64>, u32, u64, Aux) {
        let mut pk = Packer { cells: Vec::new(), tr: Vec::new(), ovr: None };
        let (code, field) = pk.cast8(OpId::A11, Iv::of(w), st as i64).expect("A11 packs");
        (pk.cells, code, field, pk.tr[0].aux)
    }

    /// `ev_cast8` on its own cells, with `w` given as its 4 unpack cells.
    fn check_cast(cells: &[u64], w: u32, st: i32, code: u32, field: u64) -> Result<Vec<u64>, LeanRefusal> {
        let mut sk =
            CheckSink { mutant: Mutant::Spec, only: None, gates_only: false, ng: 0, nl: 0, err: None, values: Vec::new() };
        let cur = &mut Cur { c: cells, i: 0 };
        ev_cast8(cur, &mut sk, OpId::A11, Fv::public(w), F::i(st as i64), F(code as u64), F(field));
        assert_eq!((cur.i, sk.nl), kind_cost(Kind::Cast8));
        match sk.err {
            Some(e) => Err(e),
            None => Ok(sk.values),
        }
    }

    #[test]
    fn a11_gadget_matches_recast_a11_ref_on_every_scale() {
        let mut rng = SplitMix(SEED ^ 0xA11);
        let mut words: Vec<u32> = vec![0, 0x8000_0000, 1, 0x8000_0001, 0x007F_FFFF, 0x0080_0000, ONE, 0xBF80_0000];
        words.extend([447.0f32, 448.0, 449.0, 464.0, 480.0, 1e-3, -2.5e-3].map(f32::to_bits));
        words.extend([0x7F7F_FFFF, 0xFF7F_FFFF, 0x0000_0400, 0x8040_0000]);
        for _ in 0..64 {
            words.push(rw(&mut rng, 0, 254, true));
        }
        for _ in 0..32 {
            let (s, e) = (rng.below(2) as u32, 1 + rng.below(254) as u32);
            words.push(s << 31 | e << 23 | (rng.below(8) as u32) << 20 | 1 << 19);
            words.push(rw(&mut rng, 0, 0, true));
        }
        let nc = core_cells(C8);
        let (mut n, mut sat, mut subc, mut ties, mut nlink) = (0usize, 0usize, 0usize, 0usize, 0usize);
        for st in ST_MIN as i32..=ST_MAX as i32 {
            for &w in &words {
                let rf = recast_fp32_bits(w, st).expect("s_T in range");
                let (cells, code, field, aux) = cast_only(w, st);
                assert_eq!((code, field), (rf.code as u32, rf.field_canon), "w {w:#010x} s_T {st}");
                assert_eq!(cells[nc] == 1, rf.saturated, "w {w:#010x} s_T {st}: sat");
                let vals = check_cast(&cells, w, st, code, field).unwrap_or_else(|e| panic!("w {w:#010x} s_T {st}: {e:?}"));
                assert!(vals.iter().all(|&v| v < 1 << 24));
                let cv = core_read(C8, &cells[..nc]);
                sat += rf.saturated as usize;
                subc += (code & 0x78 == 0 && code & 7 != 0) as usize;
                ties += (cv.g == 1 && cv.s == 0) as usize;
                if st % 9 == 0 {
                    let bad = check_cast(&cells, w, st, code ^ 1, field).expect_err("a wrong code atom");
                    assert_eq!(bad.site, Site::Gate(Fam::Link));
                    let sl = forge_cells(Kind::Cast8, &cells, &aux, code ^ 1, None, None);
                    let f2 = gl::mul(sl[nc + 6], sl[nc + 7]);
                    assert!(check_cast(&sl, w, st, code ^ 1, f2).is_err(), "w {w:#010x} s_T {st}: wrong code accepted");
                    nlink += 1;
                }
                n += 1;
            }
        }
        for st in [ST_MIN as i32 - 1, ST_MAX as i32 + 1] {
            assert!(recast_fp32_bits(ONE, st).is_err());
        }
        let dec8: Vec<i64> = (-200..=200).filter(|&k| tuple_entry(Tag::Dec8, k).is_some()).collect();
        assert_eq!((dec8.len(), dec8[0], dec8[dec8.len() - 1]), (150, -135, 14));
        eprintln!(
            "[M] A11 vs recast_fp32_bits: {n} cases ({} words x {} scales) code, field and sat equal; \
             sat {sat}, subnormal codes {subc}, exact ties {ties}; wrong codes refused {}",
            words.len(),
            ST_MAX - ST_MIN + 1,
            2 * nlink
        );
        assert!(sat > 0 && subc > 0 && ties > 0);
    }

    fn sub(x: u32) -> bool {
        exp_of(x) == 0 && x & 0x7F_FFFF != 0
    }

    /// Pack and check 1 vector, bit-exact against the oracle.
    fn exact(p: &ParamIn, st: &StepIn, tag: &str) -> (LeanParamRecord, Vec<OpTrace>, Want) {
        let want = oracle(p, st).unwrap_or_else(|e| panic!("{tag}: oracle refused {e:?}"));
        let (rec, tr) = pack_inner(p, st, None).unwrap_or_else(|e| panic!("{tag}: pack refused {e:?}"));
        assert!(pack_param_record(p, st).ok().as_ref() == Some(&rec), "{tag}: pack_param_record");
        for (k, &o) in want.ops.iter().enumerate() {
            assert_eq!(tr[4 + k].out, o, "{tag}: {:?}", tr[4 + k].op);
        }
        let a = &rec.atoms;
        assert_eq!([a.w_next, a.m_next, a.v_next, a.g_sq], [want.ops[15], want.ops[5], want.ops[9], want.ops[0]].map(u64::from));
        assert_eq!((a.w8_code, a.w8_field), (want.code as u64, want.field), "{tag}: A11");
        let vals = check_param_record_constraints(&rec, &ctx_of(p, st)).unwrap_or_else(|e| panic!("{tag}: {e:?}"));
        assert!(vals.len() == LOOKUPS_PER_PARAM && vals.iter().all(|&v| v < 1 << 24), "{tag}: leaves");
        (rec, tr, want)
    }

    #[test]
    fn deterministic_corpus_covers_every_left_shift_and_subnormal_path() {
        let hs = hypers();
        let at = |h: AdamHyper| StepIn { hyper: h, c: ONE, s_t: 0 };
        let base = ParamIn { w: 0.75f32.to_bits(), m: 0, v: 1e-6f32.to_bits(), g: 0, dmask: false };
        let mut lsh: BTreeMap<u64, usize> = BTreeMap::new();
        let mut seen = |rec: &LeanParamRecord, tr: &[OpTrace]| {
            for op in [OpId::M1, OpId::W2] {
                let v = core_of(rec, &tr[op as usize]);
                *lsh.entry(v.lsh).or_default() += 1;
            }
        };
        // b1 = omb1 = 1/2, m = 1 + 2^-k, g = -1: the M1 sum is 2^(23-k) ulps.
        for k in 1..=23u32 {
            let p = ParamIn { m: ONE | 1 << (23 - k), g: 0xBF80_0000, ..base };
            let (rec, tr, want) = exact(&p, &at(hs[3]), &format!("left shift {k}"));
            assert_eq!(core_of(&rec, &tr[OpId::M1 as usize]).lsh, k as u64, "left shift {k}");
            assert_eq!(want.ops[5], (126 - k) << 23, "m1 = 2^-(k+1)");
            seen(&rec, &tr[..]);
        }
        let h0 = hs[0];
        let t5_of = |p: &ParamIn| oracle(p, &at(h0)).map(|w| w.ops[14]).unwrap_or(ONE);
        let pc = (1u32..1 << 16)
            .map(|f| ParamIn { m: f, v: 0, g: 0, ..base })
            .find(|p| exp_of(t5_of(p)) == 1)
            .expect("a t5 in the lowest normal binade");
        let t5 = t5_of(&pc);
        assert!(t5 >> 31 == 1);
        let mut named: Vec<(String, ParamIn, StepIn)> = Vec::new();
        for (dw, tag) in [(5u32, "w2 cancels to a subnormal"), (0, "w2 cancels to +0")] {
            named.push((tag.into(), ParamIn { w: (t5 & 0x7FFF_FFFF) + dw, ..pc }, at(h0)));
        }
        for w in [0x0000_3456u32, 0x8000_3456] {
            let p = (1u32..32)
                .map(|f| ParamIn { w, m: f, v: 0, g: 0, ..base })
                .find(|p| oracle(p, &at(h0)).is_ok_and(|o| sub(o.ops[14]) && sub(o.ops[15])))
                .expect("a subnormal t5");
            named.push((format!("w2 = subnormal {w:#010x} + subnormal t5"), p, at(h0)));
        }
        let heps = hyper(1, (3e-4, 0.1, 0.9, 0.95, f32::from_bits(0x0000_0400)));
        let all_sub = ParamIn { w: 0x0000_0001, m: 0x8000_0003, v: 0x0000_0002, g: 0x8000_0005, dmask: true };
        let more = [
            ("subnormal g", ParamIn { g: 0x0000_1234, m: 1e-3f32.to_bits(), ..base }, at(h0)),
            ("subnormal -g", ParamIn { g: 0x8000_0FFF, ..base }, at(h0)),
            ("subnormal m", ParamIn { m: 0x8000_0042, g: 1e-4f32.to_bits(), ..base }, at(h0)),
            ("subnormal v", ParamIn { v: 0x0000_0042, g: 1e-4f32.to_bits(), ..base }, at(h0)),
            ("subnormal eps and den", ParamIn { m: 0x0000_0100, v: 0, g: 0, ..base }, at(heps)),
            ("subnormal eps, v1 and m", ParamIn { m: 0x8000_0007, v: 0x0000_0005, g: 0, ..base }, at(heps)),
            ("all subnormal, dmask 1", all_sub, at(heps)),
        ];
        named.extend(more.into_iter().map(|(t, p, s)| (t.to_string(), p, s)));
        for (tag, p, st) in &named {
            let (rec, tr, want) = exact(p, st, tag);
            seen(&rec, &tr[..]);
            let o = &want.ops;
            let ok = match tag.as_str() {
                "w2 cancels to a subnormal" => exp_of(o[2]) == 1 && exp_of(o[14]) == 1 && sub(o[15]),
                "w2 cancels to +0" => o[15] == 0,
                t if t.starts_with("w2 = subnormal") => sub(o[2]) && sub(o[14]) && sub(o[15]),
                "subnormal g" | "subnormal -g" => sub(p.g),
                "subnormal m" => sub(p.m),
                "subnormal v" => sub(p.v),
                "subnormal eps and den" => sub(st.hyper.eps) && sub(o[12]),
                "subnormal eps, v1 and m" => sub(o[9]) && sub(p.m),
                _ => [p.w, p.m, p.v, p.g].iter().all(|&x| sub(x)) && sub(st.hyper.eps),
            };
            assert!(ok, "{tag}: the vector misses its path");
            eprintln!("[M] {tag}: bit-exact, 0 constraint errors (w2 {:#010x})", o[15]);
        }
        let shifts: Vec<u64> = (1..=23).filter(|k| lsh.contains_key(k)).collect();
        assert_eq!(shifts.len(), 23, "left shifts seen: {lsh:?}");
        eprintln!("[M] left shifts 1..=23 all bit-exact; add-core shift histogram {lsh:?}; {} named vectors", named.len());
    }

    // ---- B.3: the cast-in of the integer gradient and the A10 heap node

    /// The oracle `g` of a B.3 record: the cast-in, or the FP32 sum of 2 legs.
    fn b3_g(p: &B3ParamIn) -> Result<u32, Refusal> {
        let du = r::cast_in(p.g.n, p.g.e_g)?;
        match p.g_scat {
            None => Ok(du),
            Some(s) => r::add(du, r::cast_in(s.n, s.e_g)?),
        }
    }

    fn sgn(rng: &mut SplitMix, m: u64) -> u64 {
        if rng.below(2) == 1 { gl::neg(m) } else { m }
    }

    /// Integer gradient of class `i % 8`: zero, +-1, +-(2^62 - 1), +-2^k, ties,
    /// random widths; `e_G` keeps `|g|` below 2^-3.
    fn grad_int(rng: &mut SplitMix, i: usize) -> GradInt {
        let ri = |rng: &mut SplitMix, k: u64| rng.below(k) as i32;
        match i % 8 {
            0 => GradInt { n: 0, e_g: ri(rng, 1025) - 512 },
            1 => GradInt { n: sgn(rng, 1), e_g: -100 - ri(rng, 60) },
            2 => GradInt { n: sgn(rng, (1 << 62) - 1), e_g: -82 - ri(rng, 40) },
            3 => {
                let k = ri(rng, 62);
                GradInt { n: sgn(rng, 1 << k), e_g: -k - 5 - ri(rng, 30) }
            }
            4 => {
                let s = ri(rng, 30);
                GradInt { n: sgn(rng, ((1 << 24) + 1) << s), e_g: -s - 30 - ri(rng, 20) }
            }
            _ => {
                let b = 1 + rng.below(61) as u32;
                let m = rng.below(1 << (b - 1)) | 1 << (b - 1);
                GradInt { n: sgn(rng, m), e_g: -(b as i32) - 3 - ri(rng, 40) }
            }
        }
    }

    /// The scatter leg of row `i`: both legs zero, an exact cancellation, or
    /// an independent class.
    fn scat_int(rng: &mut SplitMix, i: usize, du: GradInt) -> GradInt {
        match i % 16 {
            0 => GradInt { n: 0, e_g: du.e_g },
            8 => GradInt { n: gl::neg(du.n), e_g: du.e_g },
            _ => grad_int(rng, 5 * i + 1),
        }
    }

    /// `rows` B.3 inputs of `form` whose oracle chain does not refuse.
    fn b3_rows(form: OptForm, rows: usize, seed: u64) -> Vec<(B3ParamIn, StepIn)> {
        let corp = corpus();
        let mut rng = SplitMix(seed);
        let (mut out, mut i) = (Vec::new(), 0usize);
        while out.len() < rows {
            assert!(i < 64 * rows, "B.3 row generator");
            let (p, st) = corp[(i * 37 + seed as usize % 97) % corp.len()];
            let g = grad_int(&mut rng, i);
            let g_scat = (form == OptForm::B3Embed).then(|| scat_int(&mut rng, i, g));
            i += 1;
            let bp = B3ParamIn { w: p.w, m: p.m, v: p.v, g, g_scat, dmask: p.dmask };
            let Ok(gw) = b3_g(&bp) else { continue };
            if oracle(&ParamIn { g: gw, ..p }, &st).is_ok() {
                out.push((bp, st));
            }
        }
        out
    }

    #[test]
    fn b3_layout_counts_and_gate_degree_match_the_budget() {
        let (p, st) = corpus()[5];
        let ctx = ctx_of(&p, &st);
        let pb = lean_pubs(&ctx).unwrap();
        let du = GradInt { n: gl::from_i64(-0x1234_5678_9ABC), e_g: -60 };
        let scat = GradInt { n: 0x7_6543_2100, e_g: -58 };
        for form in [OptForm::B3Dense, OptForm::B3Embed] {
            let g_scat = (form == OptForm::B3Embed).then_some(scat);
            let bp = B3ParamIn { w: p.w, m: p.m, v: p.v, g: du, g_scat, dmask: p.dmask };
            assert_eq!(bp.form(), form);
            let rec = pack_b3_record(&bp, (0x3A80_0000, 0x3B00_0000), &st).expect("pack");
            let mut ct = Count::default();
            let used = eval_form(form, &rec.cells, &rec.atoms, &pb, &mut ct);
            assert_eq!((used, ct.looks.len()), (form.cells(), form.lookups()));
            let ops = form.ops();
            assert_eq!(ct.marks.len(), ops.len());
            for (k, &(op, kind)) in ops.iter().enumerate() {
                let (o, start) = ct.marks[k];
                let end = ct.marks.get(k + 1).map_or(used, |m| m.1);
                let nl = ct.looks.iter().filter(|l| l.0 == op).count();
                assert_eq!(o, op);
                assert_eq!((end - start, nl), kind_cost(kind), "{form:?} {op:?}");
            }
            for op in [OpId::CastIn, OpId::CastInS, OpId::GAdd, OpId::Tree] {
                if let Some(&(_, kind)) = ops.iter().find(|o| o.0 == op) {
                    let nl = ct.looks.iter().filter(|l| l.0 == op).count();
                    eprintln!("[M] {form:?} {op:?} ({kind:?}): {} cells, {nl} lookups, {} gates", kind_cost(kind).0, ct.gates[&op]);
                }
            }
            assert!(ct.looks.iter().all(|(_, k)| !matches!(k, LookupKind::Range(b) if !(1..=24).contains(b))));
            let ng: usize = ct.gates.values().sum();
            let (dg, dl, ngl) = line_degrees(form, &pb, SEED ^ 0xB3 ^ form.cells() as u64);
            assert_eq!((dg, dl, ngl), (2, 1, ng), "{form:?}: gate degree 2, affine leaves");
            let vals = check_b3_record_constraints(form, &rec, &ctx).expect("honest B.3 record");
            assert_eq!(vals.len(), form.lookups());
            eprintln!("[M] {form:?}: {used} cells, {} lookups, {ng} gates; max gate degree {dg}, leaf degree {dl}", ct.looks.len());
        }
        assert_eq!((CELLS_PER_PARAM, LOOKUPS_PER_PARAM), (402, 194), "the T7 record is unchanged");
        assert_eq!((B3_DENSE_CELLS, B3_DENSE_LOOKUPS, B3_EMBED_CELLS, B3_EMBED_LOOKUPS), (461, 220, 529, 251));
        assert_eq!(kind_cost(Kind::CastIn), (30, 16));
        assert_eq!(kind_cost(Kind::Tree), (33, 13));
        for dpos in 0..=64i64 {
            match tuple_entry(Tag::D63, dpos) {
                Some([hfm1, nz, qcap]) => {
                    assert!(dpos <= 63);
                    assert_eq!(qcap, 1u64 << (62 - dpos).clamp(0, 24));
                    assert_eq!(hfm1 + nz, if dpos == 0 { 0 } else { 1 << (dpos - 1) });
                    if dpos <= 49 {
                        assert_eq!(tuple_entry(Tag::D49, dpos), Some([hfm1, nz, qcap]));
                    }
                    let top = (((qcap - 1) as u128) << dpos) + (hfm1 + nz) as u128 + hfm1 as u128;
                    assert!(top < 1u128 << 63, "q 2^D + G 2^(D-1) + rlo < 2^63 at D = {dpos}");
                }
                None => assert_eq!(dpos, 64),
            }
        }
    }

    /// The cast-in gadget alone: cells, word and aux from the packer.
    fn castin_only(gi: GradInt) -> Result<(Vec<u64>, u32, Aux), LeanError> {
        let mut pk = Packer { cells: Vec::new(), tr: Vec::new(), ovr: None };
        let o = pk.castin(OpId::CastIn, gi)?;
        Ok((pk.cells, o.word(), pk.tr[0].aux))
    }

    /// `ev_castin` on its own cells: the output word as a field element.
    fn check_castin(cells: &[u64], gatom: u64, mutant: Mutant, gates_only: bool) -> Result<(u64, Vec<u64>), LeanRefusal> {
        let mut sk = CheckSink { mutant, only: None, gates_only, ng: 0, nl: 0, err: None, values: Vec::new() };
        let cur = &mut Cur { c: cells, i: 0 };
        let o = ev_castin(cur, &mut sk, OpId::CastIn, F(gatom));
        assert_eq!((cur.i, sk.nl), kind_cost(Kind::CastIn));
        match sk.err {
            Some(e) => Err(e),
            None => Ok((o.word().0, sk.values)),
        }
    }

    fn castin_fails(cells: &[u64], gatom: u64) -> Vec<String> {
        let mut sk = AllFail::default();
        ev_castin(&mut Cur { c: cells, i: 0 }, &mut sk, OpId::CastIn, F(gatom));
        sk.fails
    }

    #[test]
    fn castin_gadget_matches_cast_in_bit_exact_on_every_edge() {
        let mut rng = SplitMix(SEED ^ 0xCA57);
        let lim = 1u64 << 62;
        let mut mags: Vec<u64> = vec![1, 2, 3, 5, (1 << 24) - 1, (1 << 24) + 1, (1 << 24) + 3, (1 << 25) + 2, lim - 1, lim - 2];
        for k in 1..62 {
            mags.extend([1u64 << k, (1u64 << k) - 1, (1u64 << k) + 1]);
        }
        for b in 25..=62u32 {
            mags.push(((rng.below(1 << 23) | 1 << 23) << 1 | 1) << (b - 25));
        }
        for _ in 0..64 {
            let b = 1 + rng.below(62) as u32;
            mags.push(rng.below(1 << (b - 1)) | 1 << (b - 1));
        }
        mags.sort_unstable();
        mags.dedup();
        assert!(mags.iter().all(|&m| m > 0 && m < lim));
        let mut egs: Vec<i32> = vec![
            -512, -400, -300, -213, -212, -211, -200, -187, -186, -175, -174, -173, -151, -150, -149, -148, -127, -126,
            -125, -100, -64, -24, -1, 0, 1, 24, 40, 64, 65, 66, 100, 126, 127, 128, 512,
        ];
        for _ in 0..16 {
            egs.push(rng.below(1025) as i32 - 512);
        }
        egs.sort_unstable();
        egs.dedup();
        let mut cov: BTreeMap<&str, usize> = BTreeMap::new();
        let mut bump = |k: &'static str, on: bool| *cov.entry(k).or_default() += on as usize;
        let (mut nok, mut nref, mut nwrong, mut nsearch, mut ctl) = (0usize, 0usize, 0usize, 0usize, 0usize);
        for &mag in &mags {
            for neg in [false, true] {
                let n = if neg { gl::neg(mag) } else { mag };
                for &e_g in &egs {
                    let tag = format!("N {}{mag:#x} e_G {e_g}", if neg { "-" } else { "" });
                    match (r::cast_in(n, e_g), castin_only(GradInt { n, e_g })) {
                        (Ok(w), Ok((cells, word, aux))) => {
                            assert_eq!(word, w, "{tag}");
                            let (fw, vals) = check_castin(&cells, n, Mutant::Spec, false).unwrap_or_else(|e| panic!("{tag}: {e:?}"));
                            assert_eq!(fw, w as u64, "{tag}: field word");
                            assert!(vals.iter().all(|&v| v < 1 << 24));
                            let cv = core_read(CC, &cells[1 + F_C..]);
                            let nsh = mag << cv.lsh;
                            let q = cv.lsb + 2 * cv.q1 + (cv.hq << 23);
                            let rlo = cv.r0 + (cv.r1 << 24) + (cv.r2 << 48);
                            assert!(r::core_split_ok(nsh, bitlen(nsh) as u32, cv.dpos as u32, q, cv.g, rlo), "{tag}: split");
                            bump("clamp cl=1", cv.cl == 1);
                            bump("dpos 63 unclamped", cv.dpos == 63 && cv.cl == 0);
                            bump("rounds up to 2^-149 at dpos 62", cv.dpos == 62 && w & 0x7FFF_FFFF == 1);
                            bump("left shift", cv.lsh > 0);
                            bump("carry", cv.carry == 1);
                            bump("tie G=1 S=0", cv.g == 1 && cv.s == 0);
                            bump("subnormal out", exp_of(w) == 0 && w & 0x7F_FFFF != 0);
                            bump("underflow to -0", w == 0x8000_0000);
                            bump("r2 > 0", cv.r2 > 0);
                            if nok % 7 == 0 {
                                let sl = forge_cells(Kind::CastIn, &cells, &aux, w ^ 1, None, None);
                                assert!(check_castin(&sl, n, Mutant::Spec, false).is_err(), "{tag}: wrong word accepted");
                                nwrong += 1;
                            }
                            if nok % 211 == 0 {
                                for (ch, sat) in choices(Kind::CastIn) {
                                    if check_castin(&forge_cells(Kind::CastIn, &cells, &aux, w, ch, sat), n, Mutant::Spec, false).is_ok() {
                                        ctl += 1;
                                    }
                                }
                                for b in [0, 1, 7, 22, 23, 24, 29, 30, 31] {
                                    let t = w ^ 1 << b;
                                    for (ch, sat) in choices(Kind::CastIn) {
                                        let sl = forge_cells(Kind::CastIn, &cells, &aux, t, ch, sat);
                                        assert!(check_castin(&sl, n, Mutant::Spec, false).is_err(), "{tag}: claim {t:#x} with {ch:?}");
                                        nsearch += 1;
                                    }
                                }
                            }
                            nok += 1;
                        }
                        (Err(a), Err(LeanError::Fp32(b))) => {
                            assert_eq!(a, b, "{tag}: refusal parity");
                            bump("overflow refused", a == Refusal::Overflow);
                            nref += 1;
                        }
                        (a, b) => panic!("{tag}: ref {a:?} vs pack {:?}", b.map(|x| x.1)),
                    }
                }
            }
        }
        for e_g in CI_EG_MIN as i32..=CI_EG_MAX as i32 {
            let (cells, word, _) = castin_only(GradInt { n: 0, e_g }).expect("a zero packs");
            assert_eq!((word, r::cast_in(0, e_g)), (0, Ok(0)), "zero at e_G {e_g}");
            assert!(check_castin(&cells, 0, Mutant::Spec, false).is_ok(), "zero at e_G {e_g}");
        }
        for e_g in [CI_EG_MIN as i32 - 1, CI_EG_MAX as i32 + 1] {
            assert!(matches!(castin_only(GradInt { n: 1, e_g }), Err(LeanError::Domain(_))));
        }
        for n in [lim, gl::P - lim, gl::P, u64::MAX, 1 << 63] {
            assert_eq!(r::cast_in(n, 0), Err(Refusal::CastRange));
            assert_eq!(castin_only(GradInt { n, e_g: 0 }).err(), Some(LeanError::Fp32(Refusal::CastRange)));
        }

        // (a) N = 2^62: the honest cells of 2^62 - 1 (same word 4.0), front and
        // core rebuilt for 2^62 at D = 39.
        let (hc, hw, _) = castin_only(GradInt { n: lim - 1, e_g: -60 }).unwrap();
        assert_eq!(hw, 4.0f32.to_bits(), "2^62 - 1 rounds to 2^62");
        let fa = castin_wrap_cells_2p62();
        assert_eq!((fa.len(), fa[0]), (hc.len(), hc[0]));
        // (b) N = -5 read as the positive p - 5 at D = 40: the claim is 2^-36.
        let (nb, egb) = (gl::neg(5), -100);
        let (hb, wb, _) = castin_only(GradInt { n: nb, e_g: egb }).unwrap();
        assert_eq!(Ok(wb), r::cast_in(nb, egb));
        let tb = Iv::of(0x2D80_0000);
        let inp = CoreInI { n: nb, eraw: egb as i64 + 150, ex: false, zx: false };
        let ch = Choice { dpos: 40, lsh: 0, cl: false, carry: true, g: true, sr: true, inc: true };
        let mut fb = vec![hb[0], 0, nb, nb & M24, (nb >> 24) & M24, 0, inv(nb)];
        fb.extend(core_vec(CC, &core_forge(CC, &inp, &core_read(CC, &hb[1 + F_C..]), (tb.e, tb.f, tb.h()), Some(ch))));
        for (name, cells, g, val) in [("(a) N = 2^62", &fa, lim, 1u64 << 14), ("(b) sign flip of -5", &fb, nb, nb >> 48)] {
            assert!(check_castin(cells, g, Mutant::Spec, true).is_ok(), "{name}: every gate holds");
            let e = check_castin(cells, g, Mutant::Spec, false).expect_err("the wrap forgery is accepted");
            assert_eq!((e.op, e.site, e.value), (Some(OpId::CastIn), Site::Range(14), val), "{name}");
            let fails = castin_fails(cells, g);
            assert!(fails.contains(&"CastIn Range(14)".to_string()) && fails.iter().all(|f| f.starts_with("CastIn ")));
            eprintln!("[M] cast-in wrap forgery {name}: gates 0 failed; first refusal {:?} value {:#x}; all {fails:?}", e.site, e.value);
        }
        // (c) The 0 * 0 wrap cells at D = 63 for N = 0 (e_G cell -532): only
        // the Qcap column of D63 refuses it.
        let (rq, rg, rr) = r::WRAP_FORGERY_00;
        let er_c = -532 + 150 + CI_ZOFF;
        let hfm1 = lim - 1;
        let v = CoreVals {
            dpos: 63,
            hfm1,
            nz: 1,
            qcap: 1,
            pl: 1,
            lsb: rq & 1,
            q1: (rq - (rq & 1) - (1 << 23)) / 2,
            hq: 1,
            g: rg,
            r0: rr & M24,
            r1: (rr >> 24) & M24,
            r2: rr >> 48,
            s0: (hfm1 - rr) & M24,
            s1: ((hfm1 - rr) >> 24) & M24,
            sr: 1,
            invr: inv(rr),
            s: 1,
            tsl: 1,
            carry: 1,
            e: gl::from_i64(er_c + 63 + 1),
            f: 0,
            h: 1,
            ..CoreVals::default()
        };
        let mut fc = vec![gl::from_i64(-532), 0, 0, 0, 0, 1, 0];
        fc.extend(core_vec(CC, &v));
        assert!(check_castin(&fc, 0, Mutant::Spec, true).is_ok(), "(c): every gate holds");
        let e = check_castin(&fc, 0, Mutant::Spec, false).expect_err("(c) accepted");
        assert_eq!((e.op, e.site), (Some(OpId::CastIn), Site::QBound));
        assert_eq!(castin_fails(&fc, 0), vec!["CastIn QBound".to_string()]);
        let (wc, _) = check_castin(&fc, 0, Mutant::SkipQBound, false).expect("the mutant without q < Qcap accepts (c)");
        assert_eq!(wc, 2 << 23, "the forged word 2^-125 for N = 0");
        eprintln!("[M] cast-in wrap forgery (c) 0*0 at D 63: first refusal {:?}; SkipQBound accepts word {wc:#x}", e.site);

        eprintln!(
            "[M] cast-in vs fp32_rne_ref::cast_in: {nok} bit-exact ({} N x {} e_G), {nref} refused by name in both; \
             zero swept over e_G in [{CI_EG_MIN}, {CI_EG_MAX}]; wrong words refused {nwrong}; adaptive claims refused \
             {nsearch}, honest rebuilds {ctl}",
            2 * mags.len(),
            egs.len()
        );
        for (k, n) in &cov {
            eprintln!("[M] cast-in coverage {k}: {n}");
        }
        for k in [
            "clamp cl=1",
            "dpos 63 unclamped",
            "rounds up to 2^-149 at dpos 62",
            "left shift",
            "carry",
            "tie G=1 S=0",
            "subnormal out",
            "underflow to -0",
            "r2 > 0",
            "overflow refused",
        ] {
            assert!(cov.get(k).copied().unwrap_or(0) > 0, "no case covers {k}");
        }
        assert!(nsearch > 0 && ctl > 0 && nwrong > 0);
    }

    #[test]
    fn b3_chunks_pack_the_a10_heap_bit_exact_and_refuse_adaptive_forgeries() {
        for (form, seed) in [(OptForm::B3Dense, SEED ^ 0xB3D), (OptForm::B3Embed, SEED ^ 0xB3E)] {
            let rows = 64usize;
            let rs = b3_rows(form, rows, seed);
            let ps: Vec<B3ParamIn> = rs.iter().map(|x| x.0).collect();
            let gw: Vec<u32> = ps.iter().map(|p| b3_g(p).expect("oracle g")).collect();
            let mut node = vec![0u32; 2 * rows];
            for x in 0..rows {
                node[rows + x] = r::mul(gw[x], gw[x]).expect("leaf square");
            }
            for x in (1..rows).rev() {
                node[x] = r::add(node[2 * x], node[2 * x + 1]).expect("heap add");
            }
            assert_eq!(Ok(node[1]), r::sq_tree_sum(&gw, rows.trailing_zeros()), "heap order is the A10 tree");
            let (recs, root) = pack_b3_chunk(&ps, |x| rs[x].1).expect("the chunk packs");
            assert_eq!(root, node[1], "{form:?}: root");
            let mut traces = Vec::new();
            let (mut zero, mut negs) = (0usize, 0usize);
            for x in 0..rows {
                let (p, st) = rs[x];
                let kids = if x == 0 { (0, 0) } else { (node[2 * x], node[2 * x + 1]) };
                let (rec, tr) = pack_any(&PackIn::b3(&p, kids), &st, None).expect("row packs");
                assert!(rec == recs[x], "{form:?} row {x}: pack_b3_chunk");
                assert!(pack_b3_record(&p, kids, &st).ok().as_ref() == Some(&rec));
                assert!(tr.iter().all(|t| t.out == t.honest));
                let out = |op| trace_out(&tr, op);
                assert_eq!(out(OpId::CastIn), r::cast_in(p.g.n, p.g.e_g).unwrap(), "row {x}: cast-in");
                if let Some(s) = p.g_scat {
                    assert_eq!(out(OpId::CastInS), r::cast_in(s.n, s.e_g).unwrap(), "row {x}: scatter cast-in");
                    assert_eq!(out(OpId::GAdd), gw[x], "row {x}: tied g");
                }
                assert_eq!(out(OpId::Tree), if x == 0 { 0 } else { node[x] }, "row {x}: heap node");
                let want = oracle(&ParamIn { w: p.w, m: p.m, v: p.v, g: gw[x], dmask: p.dmask }, &st).unwrap();
                for (k, &o) in want.ops.iter().enumerate() {
                    assert_eq!(out(OPS[4 + k].0), o, "{form:?} row {x}: {:?}", OPS[4 + k].0);
                }
                let a = &rec.atoms;
                assert_eq!([a.w_next, a.m_next, a.v_next, a.g_sq], [want.ops[15], want.ops[5], want.ops[9], want.ops[0]].map(u64::from));
                assert_eq!((a.g, a.g_scat), (p.g.n, p.g_scat.map_or(0, |s| s.n)));
                let rf = recast_fp32_bits(p.w, st.s_t).expect("s_T in range");
                assert_eq!((a.w8_code, a.w8_field), (rf.code as u64, rf.field_canon), "row {x}: A11");
                let ctx = ctx_of(&ParamIn { w: p.w, m: p.m, v: p.v, g: 0, dmask: p.dmask }, &st);
                let vals = check_b3_record_constraints(form, &rec, &ctx).unwrap_or_else(|e| panic!("{form:?} row {x}: {e:?}"));
                assert!(vals.len() == form.lookups() && vals.iter().all(|&v| v < 1 << 24));
                assert_eq!(check_param_record_constraints(&rec, &ctx).err().map(|e| e.site), Some(Site::Shape));
                zero += (gw[x] & 0x7FFF_FFFF == 0) as usize;
                negs += (gw[x] >> 31) as usize;
                traces.push(tr);
            }
            assert!(zero > 0 && negs > 0, "{form:?}: zero and negative g rows");
            let mut ops = vec![(OpId::CastIn, 32u32), (OpId::Tree, 31)];
            if form == OptForm::B3Embed {
                ops.extend([(OpId::CastInS, 32), (OpId::GAdd, 32)]);
            }
            let (mut n, mut ctl) = (0usize, 0usize);
            for x in [1usize, 22, 45] {
                let (p, st) = rs[x];
                let ctx = ctx_of(&ParamIn { w: p.w, m: p.m, v: p.v, g: 0, dmask: p.dmask }, &st);
                let (base, tr) = (&recs[x], &traces[x]);
                for &(op, bits) in &ops {
                    let hon = trace_out(tr, op);
                    let (_, ok) = search_form(form, base, tr, &ctx, op, hon, Mutant::Spec, true);
                    assert!(ok >= 1, "{form:?} {op:?}: the forger cannot rebuild the honest output");
                    ctl += ok;
                    for b in 0..bits {
                        n += search_form(form, base, tr, &ctx, op, hon ^ 1 << b, Mutant::Spec, true).0;
                    }
                }
            }
            eprintln!(
                "[M] {form:?} chunk 2^6: {rows} rows bit-exact (cast-in, AdamW chain, A11, recast), root {:#010x} = \
                 sq_tree_sum; {zero} zero and {negs} negative g; adaptive forgeries of {:?} refused {n}, honest rebuilds {ctl}",
                root,
                ops.iter().map(|o| o.0).collect::<Vec<_>>()
            );
        }
    }
}
