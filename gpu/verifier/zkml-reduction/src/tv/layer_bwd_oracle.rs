//! Stage B.3 Layer `l` backward oracle (`TV_STAGE_B3_E4M3_BWD_SPEC.md` v2.6
//! sections 2.3, 2.4, 3.1 and 4.2, with the 488-step updates), verifier side.
//! Layer O1 `(26, 6)` is oracle 1, Layer O2 `(21, 3)` is oracle 2. Author:
//! Deepak Buddha.
//!
//! Arms, in transcript order: the `L12` `P_h` division (Public form), the 26
//! layer casts (compact form, no `lo`, `hi` or `m_0` column), the 11 block
//! normalizer groups, the fixed-shift arms (`N8` and the RMSNorm VJP Steps A
//! and B of `N4`, `N15`). Then the factored LogUp* of every cast on O2:
//! `rho2` per site, the O2 root, the `m_0` reads, `b1`, `b2` per site and
//! `gamma*`; then the LogUp challenges of the leaves.
//!
//! Virtual atoms. A zero-check atom on [`ORACLE_VIRTUAL`] has no committed
//! cells. After the zero-check its data term is rewritten onto committed
//! cells ([`Virt`]): `T(code)` at the cast point becomes `sum_c T(c) Y1(c)`
//! on O2, the `tight_col_oh[b, j]` broadcast becomes its `(b, j)` column at
//! the point without the row bits, and a linear form becomes its atoms.
//!
//! Cast (per site, `x = (row, tile, element)`): the `b1_k17` gates with `lo =
//! M_lo(c) t_b + la(c)` and `hi = M_hi(c) t_b - ha(c)` read through 4 virtual
//! atoms, a 1-limb `h_top + s_w w - hi = 0`, `bk >= 0`, and the row columns
//! `e_floor`, `row_nz` on `fl_bits` (a head on `L11`, `L27` to `L29`).
//! Invalid codes take `M = 0, la = 1, ha = 0`, an empty bracket. Lookups:
//! the limbs, `ShiftPair` with `nz`, `l0 [l1]`, UE8M0 and the power table.
//! `CastFinal` and `TypeFp8` go to the LogUp* identity `sum_x (b1 eq(rho1,
//! x) + b2 eq(rho2, x)) / (g - c(x)) = sum_c (b1 Y1(c) + b2 Y2(c)) / (g -
//! c)`, which also bounds `c` to `[0, 256)`.
//!
//! Normalizer group (shared `e_blk`, `x = (block, row, column)`): per leg the
//! `block_rne_norm` row and element gates without `qle` (`is_sh0 r_i = 0` and
//! `q_lsb - is_sh0 q_lsb` in the remainder, `s' = S + is_sh0 - 2 q_lsb -
//! r_val`), the separable witness `t_row[s] tco[b, j]` (picks of degree 3),
//! and per group the Option (a) and (b) block and site gates with `leg_sel`
//! (`sum_m leg_sel = blk_nz`, `sum_s t_row_m = leg_sel_m`, `sum_j tco_m =
//! leg_sel_m c2_en`). Passthrough legs (`Res1`) run Case 1 only. Block meta
//! legs (`N5`, `N16`, `N1b`) keep their shift columns per block. `N1b` adds
//! `u_lo in [0, 2^16)` and `2^-16 (up + 2^39 - u_lo) in [0, 2^24)`
//! (`UpRange`), so `up in [-2^39, 2^39)` and `|gh up| <= 2^62`.
//!
//! Fixed arms: `N8` (`sh = 24`, `Qcap = 2^23 + 64`, `q` an input) and the VJP
//! (`op_frac in [5, 16]`, else [`NAME_NORM_VJP_FRAC`]): Step A `d1 = RNE(dot
//! / 2^(8 + op_frac))` (`r_one`, `s_one` at `sh = 24`), Step B `coef2 =
//! RNE(u d1 / 2^op_frac)` with `|coef2| <= 2^(48 - op_frac)` by 2-limb leaves.
//!
//! The `m_0` read of a cast is masked: `sum_c m_0(c) Y2(c) + kappa m = v`,
//! `m` its own 4-cell home on O1 after the arm masks, `kappa` drawn after
//! the O2 root. `rho2` comes from the consumer or is drawn.
//!
//! Scope: every claim term, leaf atom, LogUp* atom and table sits on the
//! Layer opening (`{1, 2}`), none on a mask or secret oracle. The range
//! table `Mr` belongs to the composition (its multiplicities are not here).
#![forbid(unsafe_code)]

use crate::fasr_next::b1_k17 as k17;
use crate::fasr_next::b1_k17::bzc::{verify_bzc, BzcStatement, Weight};
use crate::fasr_next::b1_k17::{fiber10, m0_of, pow_table, shift_table, Limbs};
use crate::fasr_next::block_rne_norm as brn;
use crate::fasr_next::block_rne_norm::{norm_shift_tag, NormMode};
use crate::fasr_next::c2p_verify::v4::PeGeo;
use crate::fasr_next::field::ChallengeField;
use crate::fasr_next::fs::{absorb_ext, challenges, FsChain, Tag};
use crate::fasr_next::ft_stack::{FtmLeaf, Public};
use crate::fasr_next::msc::{LinClaim, LinTerm};
use crate::fasr_next::nonneg_div::leaf::{encode_zc, put_e, read_zc, Affine, ArgOut, Lookup, LuChal, Rd, TableSpec, Term, RANGE_BITS};
use crate::fasr_next::nonneg_div::{fe, p2, p2_inv, verify_nonneg_div, DenomSrc, DivCol, DivShape, NonnegDivLayout, NonnegDivProof};
use crate::goldilocks::Ext as E;
use crate::skel::mask_slot::{slot_base, BWD_RB_END_NANO, R_B_CELLS, R_B_START, ROUND_FRAME};
use crate::skel::v4v::bwd::home_term;
use crate::skel::v4v::bwd_layer::{bwd_col_slots, LAYER_DATA_CEIL_NANO, LAYER_FWD_DATA_NANO};
use crate::skel::v4v::{Refused, V4Site};
use crate::tv::deg5_zc::{AtomSpec, Gate, MaskPlan, ZcOut, ZcProof, ZcStatement};
use crate::tv::f8_contract::{ORACLE_LAYER_CAST_Y, ORACLE_LAYER_MAIN};
use ark_ff::{One, Zero};
use std::sync::Arc;

/// The oracles of the Layer opening: O1 and O2.
pub const LAYER_SCOPE: [u32; 2] = [ORACLE_LAYER_MAIN, ORACLE_LAYER_CAST_Y];
/// No committed cells: every data term on it is rewritten ([`Virt`]).
pub const ORACLE_VIRTUAL: u32 = 0x00B3_0000;
pub const O1_LOG_N: u32 = 26;
pub const O2_LOG_N: u32 = 21;
/// B.2 end at layer 0 of the Nano layer.
pub const O1_BASELINE_NANO: u64 = 40_469_760;
pub const O1_NANO: u64 = 65_400_832;
/// [`O1_NANO`] with `N9 | N10 | N11` on 3 limbs.
pub const O1_NANO_3L: u64 = 65_794_048;
pub const O2_FWD_NANO: u64 = 1_586_688;
/// `Y1` and `Y2` of 1 cast site: `2 x 3 x 256`.
pub const O2_SITE_CELLS: u64 = 1_536;
pub const O2_NANO: u64 = 1_626_624;
pub const NORM_META_LOGS: [u32; 2] = [16, 14];
pub const CAST_ROW_META_LOG: u32 = 15;
pub const FLOOR_L_LOG: u32 = 13;
pub const CAST_ROW_META_NANO: u64 = 18_404;
pub const NORM_MAIN_NANO: u64 = 8_065_024;
pub const LAYER_ROUNDS_CAP: u64 = 1_267;
/// The 3-limb bits, in order: `N2, N3, N6, N9, N10, N11, N12`.
pub const THREE_LIMB_SITES: [&str; 7] = ["N2", "N3", "N6", "N9", "N10", "N11", "N12"];
pub const THREE_LIMB_N9_N11: u8 = 0x38;
pub const UP_BIAS_LOG: u32 = 39;
pub const UP_STEP_LOG: u32 = 16;
pub const VJP_FRAC_MIN: u32 = 5;
pub const VJP_FRAC_MAX: u32 = 16;
pub const MAX_LEGS: usize = 4;

pub const NAME_LAYER_SHAPE: &str = "LayerBwdShape";
pub const NAME_LAYER_MAP: &str = "LayerBwdMap";
pub const NAME_LAYER_WIRE: &str = "LayerBwdWire";
pub const NAME_LAYER_OPEN: &str = "LayerBwdOpen";
pub const NAME_LAYER_VIRT: &str = "LayerBwdVirtual";
pub const NAME_THREE_LIMB: &str = "LayerThreeLimbMask";
pub const NAME_NORM_VJP_FRAC: &str = "NormVjpFrac";
pub const NAME_STAR: &str = "LayerCastYStar";
pub const G_NORM_IS0_R: &str = "NormRne: is_sh0 r_limb = 0";
pub const G_NORM_NO_TCO: &str = "NormPassthrough: leg_sel c2_en = 0";
pub const G_LEG_BIT: &str = "NormLegSel: leg_sel bit";
pub const G_LEG_SUM: &str = "NormLegSel: sum_m leg_sel = blk_nz";
pub const G_FIX_RNE: &str = "NormFixed: N = S q - S/2 + q_lsb + r";
pub const G_VJP_B_BIT: &str = "NormVjpB: q_lsb bit";
pub const G_VJP_B_RNE: &str = "NormVjpB: u d1 = 2^F coef2 - 2^(F-1) + q_lsb + r";
pub const LU_UP: &str = "UpRange";
pub const LU_UP_NARROW: &str = "UpRange: 2^8 u_lo";
pub const LU_VJP_R: &str = "NormVjpB: r";
pub const LU_VJP_S: &str = "NormVjpB: 2^F - 2 q_lsb - r";
pub const LU_VJP_QH: &str = "NormVjpB: q_half";
pub const LU_VJP_QT: &str = "NormVjpB: Qcap - q_lsb - q_half";

const LAYER_STMT: Tag = Tag::new(b"tv/b3/layer_stmt");
const STAR_RHO2: Tag = Tag::new(b"tv/b3/star_rho2");
const STAR_CONSUMERS: Tag = Tag::new(b"tv/b3/star_consumers");
const STAR_O2_ROOT: Tag = Tag::new(b"tv/b3/star_o2_root");
const STAR_KAPPA: Tag = Tag::new(b"tv/b3/star_kappa");
const STAR_M0: Tag = Tag::new(b"tv/b3/star_m0");
const STAR_B1: Tag = Tag::new(b"tv/b3/star_b1");
const STAR_B2: Tag = Tag::new(b"tv/b3/star_b2");
const STAR_GAMMA: Tag = Tag::new(b"tv/b3/star_gamma");
const LAYOUT_MAGIC: u64 = 0x4C42_574C_0000_0002;
const WIRE_MAGIC: u64 = 0x4C42_5757_0000_0002;

fn g() -> Gate {
    Gate::new()
}

/// A monomial with repeated atoms merged into powers.
trait Mono: Sized {
    fn m(self, c: E, xs: &[usize]) -> Self;
}

impl Mono for Gate {
    fn m(self, c: E, xs: &[usize]) -> Self {
        let mut p: Vec<(usize, u32)> = Vec::with_capacity(xs.len());
        for &x in xs {
            match p.iter_mut().find(|e| e.0 == x) {
                Some(e) => e.1 += 1,
                None => p.push((x, 1)),
            }
        }
        self.term(c, &p)
    }
}

fn put_u64(o: &mut Vec<u8>, v: u64) {
    o.extend_from_slice(&v.to_le_bytes());
}

fn put_spec(o: &mut Vec<u8>, a: &AtomSpec) {
    put_u64(o, u64::from(a.oracle));
    put_u64(o, a.offset);
    put_u64(o, u64::from(a.log_size));
}

fn put_opt(o: &mut Vec<u8>, a: &Option<AtomSpec>) {
    match a {
        Some(a) => {
            put_u64(o, 1);
            put_spec(o, a);
        }
        None => put_u64(o, 0),
    }
}

fn spec(log: u32, at: u64) -> AtomSpec {
    AtomSpec { oracle: ORACLE_LAYER_MAIN, offset: at, log_size: log }
}

/// `2^log` cells, refused past `u64`.
fn cells_of(log: u32) -> Result<u64, String> {
    1u64.checked_shl(log).ok_or_else(|| format!("{NAME_LAYER_MAP}: 2^{log} cells past u64"))
}

/// `sum 2^log`, refused past `u64`.
fn sum_cells(logs: impl IntoIterator<Item = u32>) -> Result<u64, String> {
    logs.into_iter().try_fold(0u64, |a, l| a.checked_add(cells_of(l)?).ok_or_else(|| format!("{NAME_LAYER_MAP}: cell count past u64")))
}

/// `[offset, offset + 2^log)` aligned and inside `[0, cap)`, no wrap.
fn fits(a: &AtomSpec, cap: u64) -> bool {
    a.log_size < 64 && a.offset % (1u64 << a.log_size) == 0 && a.offset.checked_add(1u64 << a.log_size).is_some_and(|e| e <= cap)
}

fn eq_pts(a: &[E], b: &[E]) -> E {
    a.iter().zip(b).fold(E::one(), |acc, (&x, &y)| acc * (x * y + (E::one() - x) * (E::one() - y)))
}

fn shape_refused(why: String) -> Refused {
    Refused { site: V4Site::Shape, why }
}

fn basis(i: usize) -> E {
    <E as ChallengeField>::basis(i)
}

// ---------------------------------------------------------------- shapes

/// The 26 cast sites of a layer, in CUDA census order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum CastSite {
    L1,
    L2,
    L3,
    L4,
    L5,
    L6,
    L8,
    L9,
    L10,
    L11,
    L13,
    L14,
    L15,
    L16,
    L17,
    L18,
    L19,
    L20,
    L21,
    L23,
    L24,
    L25,
    L26,
    L27,
    L28,
    L29,
}

impl CastSite {
    pub const ALL: [CastSite; 26] = [
        CastSite::L1,
        CastSite::L2,
        CastSite::L3,
        CastSite::L4,
        CastSite::L5,
        CastSite::L6,
        CastSite::L8,
        CastSite::L9,
        CastSite::L10,
        CastSite::L11,
        CastSite::L13,
        CastSite::L14,
        CastSite::L15,
        CastSite::L16,
        CastSite::L17,
        CastSite::L18,
        CastSite::L19,
        CastSite::L20,
        CastSite::L21,
        CastSite::L23,
        CastSite::L24,
        CastSite::L25,
        CastSite::L26,
        CastSite::L27,
        CastSite::L28,
        CastSite::L29,
    ];

    pub fn id(self) -> u64 {
        Self::ALL.iter().position(|&s| s == self).unwrap_or(0) as u64
    }

    /// `(rbits, row_log, n_c, 2 limbs, head bits, FLOOR_L)` at Nano.
    fn nano_row(self) -> (u32, u32, u32, bool, Option<u32>, bool) {
        use CastSite::*;
        match self {
            L1 => (8, 8, 7, false, None, false),
            L2 => (8, 8, 7, false, None, true),
            L3 => (8, 10, 7, true, None, false),
            L4 => (10, 8, 7, true, None, true),
            L5 => (8, 10, 7, true, None, false),
            L6 => (10, 8, 7, true, None, true),
            L8 => (8, 8, 7, false, None, false),
            L9 => (8, 8, 7, false, None, true),
            L10 => (10, 6, 6, false, None, false),
            L11 => (8, 8, 7, false, Some(2), false),
            L13 => (10, 8, 7, false, None, false),
            L14 => (10, 8, 7, true, None, false),
            L15 => (10, 8, 7, true, None, false),
            L16 => (8, 8, 6, true, None, false),
            L17 => (8, 8, 7, true, None, true),
            L18 => (8, 6, 6, true, None, false),
            L19 => (6, 8, 7, true, None, true),
            L20 => (8, 6, 6, false, None, false),
            L21 => (6, 8, 7, false, None, true),
            L23 => (10, 8, 7, false, None, true),
            L24 | L26 => (8, 8, 7, false, None, true),
            L25 => (8, 8, 7, true, None, true),
            L27 => (6, 8, 7, false, Some(0), false),
            L28 => (8, 8, 7, false, Some(2), false),
            L29 => (8, 6, 6, false, Some(0), false),
        }
    }

    pub fn nano_shape(self) -> LayerCastShape {
        let (rbits, row_log, n_c, two, head, _) = self.nano_row();
        let limbs = if two { Limbs::Two } else { Limbs::One };
        LayerCastShape { n_c, bk: row_log - n_c, rbits, fl_bits: head.unwrap_or(rbits), limbs }
    }

    /// The site keeps its `e_floor` in the `FLOOR_L_l` region.
    pub fn nano_floor_l(self) -> bool {
        self.nano_row().5
    }
}

/// The committed columns of a compact cast site.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum LCol {
    Code,
    Oh,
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
    TileMul,
    Rmo,
    Af,
    Am,
    L0,
    De,
    LbEn,
    AbsVb,
    Fs,
    InvVb,
    L1,
    Ineg,
    EFloor,
    RowNz,
}

const ELEM_1L: [LCol; 4] = [LCol::Code, LCol::Oh, LCol::LTop, LCol::HTop];
const ELEM_2L: [LCol; 6] = [LCol::Code, LCol::Oh, LCol::LLo, LCol::LTop, LCol::HLo, LCol::HTop];
const TILE_1L: [LCol; 16] = [
    LCol::Sig,
    LCol::Vb,
    LCol::Tb,
    LCol::Sw,
    LCol::Eb,
    LCol::Nz,
    LCol::TileMul,
    LCol::Rmo,
    LCol::Af,
    LCol::Am,
    LCol::L0,
    LCol::De,
    LCol::LbEn,
    LCol::AbsVb,
    LCol::Fs,
    LCol::InvVb,
];
const TILE_2L_EXTRA: [LCol; 2] = [LCol::L1, LCol::Ineg];
const ROW_COLS: [LCol; 2] = [LCol::EFloor, LCol::RowNz];

/// `2^rbits` rows of `2^bk` tiles of `2^n_c`; the floor per `2^fl_bits` group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerCastShape {
    pub n_c: u32,
    pub bk: u32,
    pub rbits: u32,
    pub fl_bits: u32,
    pub limbs: Limbs,
}

impl LayerCastShape {
    pub fn k(&self) -> usize {
        (self.n_c + self.bk + self.rbits) as usize
    }
    pub fn kb(&self) -> usize {
        (self.bk + self.rbits) as usize
    }
    pub fn check(&self) -> Result<(), String> {
        if self.n_c == 0 || self.rbits == 0 || self.fl_bits > self.rbits || !(2..=24).contains(&self.k()) {
            return Err(format!("{NAME_LAYER_SHAPE}: cast shape {self:?}"));
        }
        Ok(())
    }
    pub fn elem_cols(&self) -> &'static [LCol] {
        if self.limbs == Limbs::Two { &ELEM_2L } else { &ELEM_1L }
    }
    pub fn tile_cols(&self) -> Vec<LCol> {
        let mut v = TILE_1L.to_vec();
        if self.limbs == Limbs::Two {
            v.extend(TILE_2L_EXTRA);
        }
        v
    }
    pub fn cols(&self) -> Vec<LCol> {
        let mut v = self.elem_cols().to_vec();
        v.extend(self.tile_cols());
        v.extend(ROW_COLS);
        v
    }
    pub fn log_of(&self, c: LCol) -> u32 {
        if self.elem_cols().contains(&c) {
            self.k() as u32
        } else if ROW_COLS.contains(&c) {
            self.fl_bits
        } else {
            self.kb() as u32
        }
    }
}

/// The block normalizer groups of a layer (each a shared `e_blk`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum NormSite {
    N1,
    N1b,
    N2N3,
    N4N5,
    N6,
    N7,
    N9,
    N10,
    N11,
    N12N14,
    N15N16,
}

impl NormSite {
    pub const ALL: [NormSite; 11] = [
        NormSite::N1,
        NormSite::N1b,
        NormSite::N2N3,
        NormSite::N4N5,
        NormSite::N6,
        NormSite::N7,
        NormSite::N9,
        NormSite::N10,
        NormSite::N11,
        NormSite::N12N14,
        NormSite::N15N16,
    ];

    pub fn id(self) -> u64 {
        Self::ALL.iter().position(|&s| s == self).unwrap_or(0) as u64
    }

    /// The Nano group at layer `l`; `mask` picks the 3-limb legs.
    pub fn nano_shape(self, l: u32, mask: u8) -> Result<GroupShape, String> {
        check_three_limb(mask)?;
        use NormSite::*;
        let l2 = |bit: Option<u32>| LegShape {
            mode: if bit.is_some_and(|b| (mask >> b) & 1 == 1) { LegMode::L3 } else { LegMode::L2 },
            block_meta: false,
            tco: true,
            own_q: true,
            up: false,
        };
        let res1 = |own_q: bool| LegShape { mode: LegMode::Res1, block_meta: true, tco: false, own_q, up: false };
        let (nb, rib, nj, w_q, legs) = match self {
            N1 => (1, 7, 10, 23, vec![l2(None)]),
            N1b => (1, 7, 10, 23, vec![LegShape { block_meta: true, up: true, ..l2(None) }]),
            N2N3 => (1, 7, 8, 22, vec![l2(Some(0)), l2(Some(1))]),
            N4N5 => (1, 7, 8, 22, vec![l2(None), res1(false)]),
            N6 => (1, 7, 8, 23, vec![l2(Some(2))]),
            N7 => (1, 9, 8, 23, vec![l2(None)]),
            N9 => (1, 9, 6, 23, vec![l2(Some(3))]),
            N10 => (1, 9, 6, 21, vec![l2(Some(4))]),
            N11 => (1, 9, 6, 21, vec![l2(Some(5))]),
            N12N14 => (1, 7, 8, 21, vec![l2(Some(6)), l2(None), l2(None)]),
            N15N16 => (1, 7, 8, 22, vec![l2(None), res1(l >= 1)]),
        };
        let s = GroupShape { nb, rib, nj, w_q, legs };
        s.check()?;
        Ok(s)
    }
}

/// At most 6 of the 7 bits of [`THREE_LIMB_SITES`]; bit 7 is 0.
pub fn check_three_limb(mask: u8) -> Result<(), String> {
    if mask & 0x80 != 0 || mask.count_ones() > 6 {
        return Err(format!("{NAME_THREE_LIMB}: mask {mask:#04x}"));
    }
    Ok(())
}

/// The quotient window of a leg.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum LegMode {
    Res1,
    L2,
    L3,
}

impl LegMode {
    pub fn norm(self) -> NormMode {
        match self {
            LegMode::Res1 => NormMode::Res1,
            LegMode::L2 => NormMode::L2,
            LegMode::L3 => NormMode::L3,
        }
    }
    fn id(self) -> u64 {
        match self {
            LegMode::Res1 => 0,
            LegMode::L2 => 1,
            LegMode::L3 => 2,
        }
    }
    pub fn r_cols(self) -> &'static [NCol] {
        match self {
            LegMode::Res1 => &[NCol::RLo],
            LegMode::L2 => &[NCol::RLo, NCol::RHi],
            LegMode::L3 => &[NCol::RLo, NCol::RMid, NCol::RHi],
        }
    }
    pub fn s_cols(self) -> &'static [NCol] {
        match self {
            LegMode::Res1 => &[],
            LegMode::L2 => &[NCol::SLo],
            LegMode::L3 => &[NCol::SLo, NCol::SMid],
        }
    }
    /// Bits of the top limb of `r` and `s`.
    pub fn top_bits(self) -> u32 {
        if self == LegMode::L3 { 12 } else { 24 }
    }
    /// The smallest shift with a key (`Res1` has no key 0).
    pub fn sh_min(self) -> i64 {
        i64::from(self == LegMode::Res1)
    }
}

/// The committed columns of a normalizer group.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum NCol {
    Q,
    QLsb,
    RLo,
    RMid,
    RHi,
    SLo,
    SMid,
    ULo,
    Sh,
    Far,
    FarEx,
    S,
    SHalf,
    Qcap,
    IsSh0,
    Izr,
    TRow,
    Tco,
    BlkNz,
    EBlk,
    Tis0,
    Edge,
    Tsig,
    Xfl,
    Bmo,
    C2En,
    TQ,
    TRv,
    TS,
    TSh,
    AbsQ,
    TSlack,
    Rem,
    Fl,
    Es0,
    Es1,
    Es2,
    Any,
    EMax,
}

pub const NORM_META: [NCol; 8] = [NCol::Sh, NCol::Far, NCol::FarEx, NCol::S, NCol::SHalf, NCol::Qcap, NCol::IsSh0, NCol::Izr];
const BLOCK16: [NCol; 16] = [
    NCol::BlkNz,
    NCol::EBlk,
    NCol::Tis0,
    NCol::Edge,
    NCol::Tsig,
    NCol::Xfl,
    NCol::Bmo,
    NCol::C2En,
    NCol::TQ,
    NCol::TRv,
    NCol::TS,
    NCol::TSh,
    NCol::AbsQ,
    NCol::TSlack,
    NCol::Rem,
    NCol::Fl,
];
const ES: [NCol; 3] = [NCol::Es0, NCol::Es1, NCol::Es2];

/// 1 leg of a group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LegShape {
    pub mode: LegMode,
    /// The shift columns, `e_in` and `row_nz` per block, not per row.
    pub block_meta: bool,
    /// The leg can hold the Case 2 tight element.
    pub tco: bool,
    /// `q` committed; else `q = q_out - sum` of the other legs' `q`.
    pub own_q: bool,
    /// `N1b`: `N = gh up` with the `UpRange` leaves on `up`.
    pub up: bool,
}

impl LegShape {
    pub fn elem_cols(&self) -> Vec<NCol> {
        let mut v = if self.own_q { vec![NCol::Q] } else { Vec::new() };
        v.push(NCol::QLsb);
        v.extend_from_slice(self.mode.r_cols());
        v.extend_from_slice(self.mode.s_cols());
        if self.up {
            v.push(NCol::ULo);
        }
        v
    }
}

/// `2^nb` blocks of `2^rib` rows of `2^nj` columns, 1 to 4 legs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroupShape {
    pub nb: u32,
    pub rib: u32,
    pub nj: u32,
    pub w_q: u32,
    pub legs: Vec<LegShape>,
}

impl GroupShape {
    pub fn k(&self) -> usize {
        (self.nb + self.rib + self.nj) as usize
    }
    pub fn multi(&self) -> bool {
        self.legs.len() > 1
    }
    pub fn es_limbs(&self) -> usize {
        self.legs.iter().map(|l| l.mode.r_cols().len()).max().unwrap_or(1)
    }
    pub fn es_top(&self) -> u32 {
        if self.es_limbs() == 3 { 12 } else { 24 }
    }
    pub fn meta_bits(&self, m: usize) -> u32 {
        if self.legs[m].block_meta { self.nb } else { self.nb + self.rib }
    }
    pub fn check(&self) -> Result<(), String> {
        let k = self.k();
        let bad = self.legs.is_empty()
            || self.legs.len() > MAX_LEGS
            || self.nb == 0
            || self.rib == 0
            || self.nj == 0
            || !(2..=24).contains(&k)
            || !(2..=23).contains(&self.w_q);
        if bad {
            return Err(format!("{NAME_LAYER_SHAPE}: group shape {self:?}"));
        }
        for (m, l) in self.legs.iter().enumerate() {
            let other_q = self.legs.iter().enumerate().any(|(o, x)| o != m && x.own_q);
            let bad = (l.mode == LegMode::Res1 && (l.tco || l.up)) || (l.mode != LegMode::Res1 && !l.own_q) || (!l.own_q && !other_q);
            if bad {
                return Err(format!("{NAME_LAYER_SHAPE}: leg {m} {l:?}"));
            }
        }
        Ok(())
    }
    /// `(column, log size)` of leg `m`.
    pub fn leg_cols(&self, m: usize) -> Vec<(NCol, u32)> {
        let l = self.legs[m];
        let k = self.k() as u32;
        let mut v: Vec<(NCol, u32)> = l.elem_cols().into_iter().map(|c| (c, k)).collect();
        let mb = self.meta_bits(m);
        v.extend(NORM_META.iter().map(|&c| (c, mb)));
        v.push((NCol::TRow, self.nb + self.rib));
        if l.tco {
            v.push((NCol::Tco, self.nb + self.nj));
        }
        v
    }
    /// The block columns (`nb`) and the site columns (scalars).
    pub fn group_cols(&self) -> Vec<(NCol, u32)> {
        let mut v: Vec<(NCol, u32)> = BLOCK16.iter().map(|&c| (c, self.nb)).collect();
        v.extend(ES[..self.es_limbs()].iter().map(|&c| (c, self.nb)));
        v.push((NCol::Any, 0));
        v.push((NCol::EMax, 0));
        v
    }
}

/// The fixed-shift arms of a layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum FixedSite {
    N8,
    Vjp4,
    Vjp15,
}

impl FixedSite {
    fn id(self) -> u64 {
        match self {
            FixedSite::N8 => 0,
            FixedSite::Vjp4 => 1,
            FixedSite::Vjp15 => 2,
        }
    }
}

/// The committed columns of a fixed-shift arm (`A` Step A, `B` Step B).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum FCol {
    AQ,
    AQLsb,
    ARLo,
    AROne,
    ASOne,
    BQ,
    BQLsb,
    BRLo,
    BHLo,
    BKLo,
}

/// `N8` (`q` an input, `sh = 24`) or an RMSNorm VJP on `2^k` rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FixedShape {
    N8 { k: u32 },
    Vjp { k: u32, op_frac: u32 },
}

impl FixedShape {
    /// A VJP shape; `op_frac` outside `[5, 16]` is refused by name.
    pub fn vjp(k: u32, op_frac: u32) -> Result<Self, String> {
        let s = FixedShape::Vjp { k, op_frac };
        s.check()?;
        Ok(s)
    }
    pub fn k(&self) -> usize {
        match *self {
            FixedShape::N8 { k } | FixedShape::Vjp { k, .. } => k as usize,
        }
    }
    pub fn check(&self) -> Result<(), String> {
        if let FixedShape::Vjp { op_frac, .. } = *self {
            if !(VJP_FRAC_MIN..=VJP_FRAC_MAX).contains(&op_frac) {
                return Err(format!("{NAME_NORM_VJP_FRAC}: op_frac {op_frac} outside [{VJP_FRAC_MIN}, {VJP_FRAC_MAX}]"));
            }
        }
        if !(2..=24).contains(&self.k()) {
            return Err(format!("{NAME_LAYER_SHAPE}: fixed shape {self:?}"));
        }
        Ok(())
    }
    /// Step A: `(sh, Qcap)`.
    pub fn step_a(&self) -> (u32, i64) {
        match *self {
            FixedShape::N8 { .. } => (24, brn::QCAP_N8),
            FixedShape::Vjp { op_frac, .. } => (8 + op_frac, brn::QCAP_STEP_A),
        }
    }
    pub fn cols(&self) -> Vec<FCol> {
        let mut v = match self {
            FixedShape::N8 { .. } => vec![FCol::AQLsb, FCol::ARLo],
            FixedShape::Vjp { .. } => vec![FCol::AQ, FCol::AQLsb, FCol::ARLo],
        };
        if self.step_a().0 == 24 {
            v.extend([FCol::AROne, FCol::ASOne]);
        }
        if let FixedShape::Vjp { .. } = self {
            v.extend([FCol::BQ, FCol::BQLsb, FCol::BRLo, FCol::BHLo, FCol::BKLo]);
        }
        v
    }
    pub fn region(&self) -> Region {
        match self {
            FixedShape::N8 { .. } => Region::Main,
            FixedShape::Vjp { .. } => Region::NormMeta,
        }
    }
}

/// Where a column sits: the main O1 data or 1 of the 3 packed regions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Region {
    Main,
    NormMeta,
    CastRowMeta,
    FloorL,
}

/// A committed column of the Layer backward map.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Slot {
    Div(DivCol),
    Cast(CastSite, LCol),
    /// `0`: the `ShiftPair` multiplicities, `1`: the power ones.
    CastMult(CastSite, u8),
    Leg(NormSite, u8, NCol),
    Grp(NormSite, NCol),
    LegSel(NormSite, u8),
    ShiftMult(LegMode, u32),
    Fixed(FixedSite, FCol),
}

/// Every arm shape of a layer.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerShapes {
    pub div: Option<DivShape>,
    pub casts: Vec<(CastSite, LayerCastShape, bool)>,
    pub norms: Vec<(NormSite, GroupShape)>,
    pub fixed: Vec<(FixedSite, FixedShape)>,
}

impl LayerShapes {
    /// The Nano layer `l`: 1 division, 26 casts, 11 groups, 3 fixed arms.
    pub fn nano(l: u32, three_limb_mask: u8, op_frac: u32) -> Result<Self, String> {
        Self::nano_ops(l, three_limb_mask, op_frac, op_frac)
    }

    /// As [`Self::nano`], with the `op_frac` of `Vjp4` and of `Vjp15` apart.
    pub fn nano_ops(l: u32, three_limb_mask: u8, op4: u32, op15: u32) -> Result<Self, String> {
        let casts = CastSite::ALL.iter().map(|&s| (s, s.nano_shape(), s.nano_floor_l())).collect();
        let norms = NormSite::ALL.iter().map(|&s| Ok((s, s.nano_shape(l, three_limb_mask)?))).collect::<Result<Vec<_>, String>>()?;
        let fixed = vec![
            (FixedSite::N8, FixedShape::N8 { k: 10 }),
            (FixedSite::Vjp4, FixedShape::vjp(8, op4)?),
            (FixedSite::Vjp15, FixedShape::vjp(8, op15)?),
        ];
        Ok(LayerShapes { div: Some(DivShape::LAYER_P_H), casts, norms, fixed })
    }

    pub fn check(&self) -> Result<(), String> {
        if let Some(d) = &self.div {
            d.check()?;
        }
        let uniq = |ids: Vec<u64>| {
            let mut s = ids.clone();
            s.sort_unstable();
            s.dedup();
            s.len() == ids.len()
        };
        let ok = uniq(self.casts.iter().map(|c| c.0.id()).collect())
            && uniq(self.norms.iter().map(|n| n.0.id()).collect())
            && uniq(self.fixed.iter().map(|f| f.0.id()).collect());
        if !ok {
            return Err(format!("{NAME_LAYER_SHAPE}: a site twice"));
        }
        for c in &self.casts {
            c.1.check()?;
        }
        for n in &self.norms {
            n.1.check()?;
        }
        for f in &self.fixed {
            f.1.check()?;
        }
        Ok(())
    }

    /// The `(mode, w_q)` keys of the `NormShift` tables, rising.
    pub fn shift_tags(&self) -> Vec<(LegMode, u32)> {
        let mut v: Vec<(LegMode, u32)> = self.norms.iter().flat_map(|(_, s)| s.legs.iter().map(|l| (l.mode, s.w_q))).collect();
        v.sort_unstable();
        v.dedup();
        v
    }

    /// Every column: `(slot, log size, region)`.
    pub fn items(&self) -> Vec<(Slot, u32, Region)> {
        let mut v = Vec::new();
        if let Some(d) = &self.div {
            v.extend(d.cols().iter().map(|&c| (Slot::Div(c), c.log_size(d), Region::Main)));
        }
        for &(site, s, fl) in &self.casts {
            for c in s.cols() {
                let r = match c {
                    LCol::EFloor if fl => Region::FloorL,
                    LCol::EFloor | LCol::RowNz => Region::CastRowMeta,
                    _ => Region::Main,
                };
                v.push((Slot::Cast(site, c), s.log_of(c), r));
            }
            v.push((Slot::CastMult(site, 0), k17::SHIFT_PAIR_LOG_ROWS, Region::CastRowMeta));
            v.push((Slot::CastMult(site, 1), k17::POW_LOG_ROWS, Region::CastRowMeta));
        }
        for (site, s) in &self.norms {
            let k = s.k() as u32;
            for m in 0..s.legs.len() {
                for (c, log) in s.leg_cols(m) {
                    let r = if log == k && s.legs[m].elem_cols().contains(&c) { Region::Main } else { Region::NormMeta };
                    v.push((Slot::Leg(*site, m as u8, c), log, r));
                }
            }
            for (c, log) in s.group_cols() {
                v.push((Slot::Grp(*site, c), log, Region::NormMeta));
            }
            if s.multi() {
                for m in 0..s.legs.len() {
                    v.push((Slot::LegSel(*site, m as u8), s.nb, Region::NormMeta));
                }
            }
        }
        for (m, w) in self.shift_tags() {
            v.push((Slot::ShiftMult(m, w), 6, Region::NormMeta));
        }
        for (site, f) in &self.fixed {
            for c in f.cols() {
                v.push((Slot::Fixed(*site, c), f.k() as u32, f.region()));
            }
        }
        v
    }
}

// ------------------------------------------------------------------- map

/// The free cells of O1 and the region sizes a map packs into.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MapPlan {
    /// Cells already committed: `[start, end)`.
    pub taken: Vec<(u64, u64)>,
    /// The cells counted before the Layer backward columns.
    pub baseline: u64,
    pub data_cap: u64,
    /// Bin sizes per region; `None` sizes 1 bin to its content.
    pub norm_meta: Option<Vec<u32>>,
    pub cast_row_meta: Option<Vec<u32>>,
    pub floor_l: Option<Vec<u32>>,
    pub o2_base: u64,
    pub mask_lo: u64,
    pub mask_hi: u64,
}

impl MapPlan {
    /// The Nano layer `l`: the forward data and the B.2 columns are taken.
    pub fn nano(l: u32) -> Result<Self, String> {
        let geo = PeGeo::of_shape((1, 256, 8)).ok_or_else(|| format!("{NAME_LAYER_MAP}: no Nano geometry"))?;
        let mut taken = vec![(0, LAYER_FWD_DATA_NANO)];
        taken.extend(bwd_col_slots(&geo, l, LAYER_FWD_DATA_NANO)?.iter().map(|s| (s.offset, s.offset + (1u64 << s.log_size))));
        let baseline = taken.iter().map(|t| t.1).max().unwrap_or(0);
        let base = slot_base(O1_LOG_N);
        Ok(MapPlan {
            taken,
            baseline,
            data_cap: LAYER_DATA_CEIL_NANO,
            norm_meta: Some(NORM_META_LOGS.to_vec()),
            cast_row_meta: Some(vec![CAST_ROW_META_LOG]),
            floor_l: Some(vec![FLOOR_L_LOG]),
            o2_base: O2_FWD_NANO,
            mask_lo: base + BWD_RB_END_NANO,
            mask_hi: base + R_B_START + R_B_CELLS,
        })
    }

    fn region_logs(&self, r: Region) -> Option<Vec<u32>> {
        match r {
            Region::NormMeta => self.norm_meta.clone(),
            Region::CastRowMeta => self.cast_row_meta.clone(),
            Region::FloorL => self.floor_l.clone(),
            Region::Main => None,
        }
    }
}

/// Cell counts of a map.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LayerCensus {
    pub baseline: u64,
    pub div: u64,
    pub cast_elems: u64,
    pub cast_tiles: u64,
    /// Group element columns and `N8`.
    pub norm_main: u64,
    pub norm_meta: u64,
    pub cast_row_meta: u64,
    pub floor_l: u64,
    /// The full size of the 3 regions.
    pub regions: u64,
    pub o1: u64,
    pub o1_end: u64,
    pub o1_free: u64,
    pub o2: u64,
}

/// Every Layer backward column of O1 and the O2 `Y` cells.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerBwdMap {
    pub layer: u32,
    pub three_limb_mask: u8,
    pub shapes: LayerShapes,
    pub plan: MapPlan,
    pub slots: Vec<(Slot, AtomSpec)>,
    pub regions: Vec<(Region, u64, u32)>,
    pub census: LayerCensus,
}

fn ceil_log2(n: u64) -> u32 {
    if n <= 1 { 0 } else { 64 - (n - 1).leading_zeros() }
}

fn split_aligned(mut at: u64, hi: u64, out: &mut Vec<(u64, u32)>) {
    while at < hi {
        let mut log = if at == 0 { 62 } else { at.trailing_zeros().min(62) };
        while (1u64 << log) > hi - at {
            log -= 1;
        }
        out.push((at, log));
        at += 1u64 << log;
    }
}

/// `[0, cap)` without `taken`, as aligned power-of-2 blocks.
fn free_list(cap: u64, taken: &[(u64, u64)]) -> Result<Vec<(u64, u32)>, String> {
    let mut iv = taken.to_vec();
    iv.sort_unstable();
    let (mut out, mut cur) = (Vec::new(), 0u64);
    for (a, b) in iv {
        if a > b || b > cap {
            return Err(format!("{NAME_LAYER_MAP}: taken [{a}, {b}) off [0, {cap})"));
        }
        if a > cur {
            split_aligned(cur, a, &mut out);
        }
        cur = cur.max(b);
    }
    if cur < cap {
        split_aligned(cur, cap, &mut out);
    }
    Ok(out)
}

/// The smallest free block that holds `2^log` (lowest first), split buddy-wise.
fn take(free: &mut Vec<(u64, u32)>, log: u32) -> Option<u64> {
    let i = (0..free.len()).filter(|&i| free[i].1 >= log).min_by_key(|&i| (free[i].1, free[i].0))?;
    let (at, mut l) = free.swap_remove(i);
    while l > log {
        l -= 1;
        free.push((at + (1u64 << l), l));
    }
    Some(at)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum MainKey {
    Slot(Slot),
    Bin(Region, usize),
}

impl LayerBwdMap {
    /// The Nano map of layer `l`.
    pub fn nano(l: u32, three_limb_mask: u8, op_frac: u32) -> Result<Self, String> {
        Self::nano_ops(l, three_limb_mask, op_frac, op_frac)
    }

    /// The Nano map of layer `l` with the `Vjp4` and `Vjp15` `op_frac` apart.
    pub fn nano_ops(l: u32, three_limb_mask: u8, op4: u32, op15: u32) -> Result<Self, String> {
        Self::build(l, three_limb_mask, LayerShapes::nano_ops(l, three_limb_mask, op4, op15)?, MapPlan::nano(l)?)
    }

    /// Main columns and region bins by size (largest first, buddy best fit),
    /// then each region's columns by size inside its bins.
    pub fn build(layer: u32, three_limb_mask: u8, shapes: LayerShapes, plan: MapPlan) -> Result<Self, String> {
        check_three_limb(three_limb_mask)?;
        shapes.check()?;
        let items = shapes.items();
        let over = || format!("{NAME_LAYER_MAP}: cell count past u64");
        let mut bins_of: Vec<(Region, Vec<u32>, u64)> = Vec::new();
        for r in [Region::NormMeta, Region::CastRowMeta, Region::FloorL] {
            let used = sum_cells(items.iter().filter(|i| i.2 == r).map(|i| i.1))?;
            if used == 0 {
                continue;
            }
            let logs = plan.region_logs(r).unwrap_or_else(|| vec![ceil_log2(used)]);
            let cap = sum_cells(logs.iter().copied())?;
            if used > cap {
                return Err(format!("{NAME_LAYER_MAP}: region {r:?} holds {used} cells, {cap} owed"));
            }
            bins_of.push((r, logs, used));
        }
        let mut main: Vec<(MainKey, u32)> = items.iter().filter(|i| i.2 == Region::Main).map(|i| (MainKey::Slot(i.0), i.1)).collect();
        for (r, logs, _) in &bins_of {
            main.extend(logs.iter().enumerate().map(|(j, &l)| (MainKey::Bin(*r, j), l)));
        }
        main.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        let mut free = free_list(plan.data_cap, &plan.taken)?;
        let (mut slots, mut bins) = (Vec::new(), Vec::new());
        let mut end = plan.taken.iter().map(|t| t.1).max().unwrap_or(0);
        for (key, log) in main {
            let at = take(&mut free, log).ok_or_else(|| format!("{NAME_LAYER_MAP}: no free 2^{log} block below {}", plan.data_cap))?;
            end = end.max(at.checked_add(cells_of(log)?).ok_or_else(over)?);
            match key {
                MainKey::Slot(s) => slots.push((s, spec(log, at))),
                MainKey::Bin(r, j) => bins.push((r, j, at, log)),
            }
        }
        bins.sort_unstable();
        let mut regions = Vec::new();
        for (r, _, _) in &bins_of {
            let mut its: Vec<(Slot, u32)> = items.iter().filter(|i| i.2 == *r).map(|i| (i.0, i.1)).collect();
            its.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            let bs: Vec<(u64, u32)> = bins.iter().filter(|b| b.0 == *r).map(|b| (b.2, b.3)).collect();
            let mut cur: Vec<u64> = bs.iter().map(|b| b.0).collect();
            for (s, log) in its {
                let n = cells_of(log)?;
                let mut fit = None;
                for i in 0..bs.len() {
                    let (e, cap) = (cur[i].checked_add(n), bs[i].0.checked_add(cells_of(bs[i].1)?));
                    if let (Some(e), Some(cap)) = (e, cap) {
                        if e <= cap {
                            fit = Some((i, e));
                            break;
                        }
                    }
                }
                let (i, e) = fit.ok_or_else(|| format!("{NAME_LAYER_MAP}: region {r:?} full at {s:?}"))?;
                slots.push((s, spec(log, cur[i])));
                cur[i] = e;
            }
            regions.extend(bs.iter().map(|b| (*r, b.0, b.1)));
        }
        slots.sort_by(|a, b| a.0.cmp(&b.0));
        let o2 = (shapes.casts.len() as u64).checked_mul(O2_SITE_CELLS).and_then(|n| plan.o2_base.checked_add(n));
        let Some(o2) = o2.filter(|&e| plan.o2_base % 256 == 0 && e <= 1 << O2_LOG_N) else {
            return Err(format!("{NAME_LAYER_MAP}: O2 cells from {} off 2^{O2_LOG_N}", plan.o2_base));
        };
        if plan.mask_lo < plan.data_cap || plan.mask_lo >= plan.mask_hi || plan.mask_hi > 1 << O1_LOG_N {
            return Err(format!("{NAME_LAYER_MAP}: mask cells [{}, {})", plan.mask_lo, plan.mask_hi));
        }
        let mut c = LayerCensus { baseline: plan.baseline, o1_end: end, o2, ..LayerCensus::default() };
        for &(s, log, r) in &items {
            let n = cells_of(log)?;
            let at = match (r, s) {
                (Region::NormMeta, _) => &mut c.norm_meta,
                (Region::CastRowMeta, _) => &mut c.cast_row_meta,
                (Region::FloorL, _) => &mut c.floor_l,
                (Region::Main, Slot::Div(_)) => &mut c.div,
                (Region::Main, Slot::Cast(site, col)) => {
                    if shapes.casts.iter().any(|x| x.0 == site && x.1.elem_cols().contains(&col)) {
                        &mut c.cast_elems
                    } else {
                        &mut c.cast_tiles
                    }
                }
                (Region::Main, _) => &mut c.norm_main,
            };
            *at = at.checked_add(n).ok_or_else(over)?;
        }
        c.regions = sum_cells(regions.iter().map(|r| r.2))?;
        let parts = [c.baseline, c.div, c.cast_elems, c.cast_tiles, c.norm_main, c.regions];
        c.o1 = parts.iter().try_fold(0u64, |a, &n| a.checked_add(n)).ok_or_else(over)?;
        c.o1_free = plan.data_cap.saturating_sub(c.o1);
        Ok(LayerBwdMap { layer, three_limb_mask, shapes, plan, slots, regions, census: c })
    }

    /// The map rebuilt from its shapes and plan equals itself.
    pub fn check(&self) -> Result<(), String> {
        let again = Self::build(self.layer, self.three_limb_mask, self.shapes.clone(), self.plan.clone())?;
        if again != *self {
            return Err(format!("{NAME_LAYER_MAP}: map off its shapes and plan"));
        }
        Ok(())
    }

    pub fn slot(&self, s: Slot) -> Result<AtomSpec, String> {
        self.slots.iter().find(|e| e.0 == s).map(|e| e.1).ok_or_else(|| format!("{NAME_LAYER_MAP}: no slot {s:?}"))
    }

    /// Cell 0 of `Y1` of cast `i` on O2 (`Y2` at `+768`); saturates, no wrap.
    pub fn y1(&self, i: usize) -> u64 {
        self.plan.o2_base.saturating_add((i as u64).saturating_mul(O2_SITE_CELLS))
    }
}

// --------------------------------------------------------- virtual atoms

/// The public code tables a cast reads through `Y1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PushTable {
    MLo,
    La,
    MHi,
    Ha,
}

pub const PUSH_TABLES: [PushTable; 4] = [PushTable::MLo, PushTable::La, PushTable::MHi, PushTable::Ha];

impl PushTable {
    /// `fiber10(c)`; an invalid code gives `M = 0, la = 1, ha = 0`.
    pub fn value(self, c: u8) -> i128 {
        let (ml, mh, la, ha) = fiber10(c).unwrap_or((0, 0, 1, 0));
        i128::from(match self {
            PushTable::MLo => ml,
            PushTable::La => la,
            PushTable::MHi => mh,
            PushTable::Ha => ha,
        })
    }
}

/// How a virtual atom's data term maps to committed cells.
#[derive(Clone, Debug, PartialEq)]
pub enum Virt {
    /// `T(code(x))`: at the zero-check point `rho1`, `sum_c T(c) Y1(c)`.
    Push { code: AtomSpec, y1: u64, table: PushTable },
    /// `col[b, j]` on `x = (b, s, j)` (`col` of `nb + nj` bits).
    Bcast { col: AtomSpec, nj: u32, rib: u32 },
    /// `sum c_i a_i(x)`.
    Lin(Vec<(AtomSpec, i128)>),
}

impl Virt {
    /// The committed terms of `coef v~(point)` (`point` of `k` coordinates).
    pub fn terms(&self, k: usize, point: &[E], coef: E) -> Result<Vec<LinTerm<E>>, String> {
        if point.len() != k {
            return Err(format!("{NAME_LAYER_VIRT}: point of {} coordinates for {k}", point.len()));
        }
        match self {
            Virt::Push { y1, table, .. } => {
                let mut v = Vec::new();
                for c in 0..=255u8 {
                    let t = table.value(c);
                    if t == 0 {
                        continue;
                    }
                    let tc = coef * fe(t);
                    for i in 0..3 {
                        let offset = y1 + i as u64 * 256 + u64::from(c);
                        v.push(LinTerm { oracle: ORACLE_LAYER_CAST_Y, offset, log_size: 0, point: Vec::new(), coef: tc * basis(i) });
                    }
                }
                Ok(v)
            }
            Virt::Bcast { col, nj, rib } => {
                let (nj, rib) = (*nj as usize, *rib as usize);
                if col.log_size as usize + rib != k || nj > col.log_size as usize {
                    return Err(format!("{NAME_LAYER_VIRT}: broadcast of 2^{} cells on {k} variables", col.log_size));
                }
                let mut p = point[..nj].to_vec();
                p.extend_from_slice(&point[nj + rib..]);
                Ok(vec![LinTerm { oracle: col.oracle, offset: col.offset, log_size: col.log_size, point: p, coef }])
            }
            Virt::Lin(ts) => Ok(ts
                .iter()
                .map(|(a, c)| LinTerm { oracle: a.oracle, offset: a.offset, log_size: a.log_size, point: a.point_of(point), coef: coef * fe(*c) })
                .collect()),
        }
    }
}

/// The atoms of 1 zero-check: real ones deduplicated, virtual ones on their
/// own aligned `2^k` block of [`ORACLE_VIRTUAL`].
#[derive(Clone, Debug, Default)]
struct Atoms {
    specs: Vec<AtomSpec>,
    virts: Vec<(usize, Virt)>,
}

impl Atoms {
    fn real(&mut self, a: AtomSpec) -> usize {
        if let Some(i) = self.specs.iter().position(|s| *s == a) {
            return i;
        }
        self.specs.push(a);
        self.specs.len() - 1
    }
    fn virt(&mut self, k: usize, v: Virt) -> usize {
        let offset = (self.virts.len() as u64) << k;
        self.specs.push(AtomSpec { oracle: ORACLE_VIRTUAL, offset, log_size: k as u32 });
        let i = self.specs.len() - 1;
        self.virts.push((i, v));
        i
    }
}

/// Every virtual data term of `zc` moved onto committed cells.
fn rewrite(zc: &mut ZcOut, virts: &[(usize, Virt)]) -> Result<(), String> {
    for (a, v) in virts {
        let c = zc.atom_claims.get_mut(*a).ok_or_else(|| format!("{NAME_LAYER_VIRT}: no closing of atom {a}"))?;
        let at: Vec<usize> = c.terms.iter().enumerate().filter(|t| t.1.oracle == ORACLE_VIRTUAL).map(|t| t.0).collect();
        let [i] = at[..] else {
            return Err(format!("{NAME_LAYER_VIRT}: atom {a} with {} virtual terms", at.len()));
        };
        let t = c.terms.remove(i);
        let new = v.terms(t.log_size as usize, &t.point, t.coef)?;
        c.terms.extend(new);
        *c = c.clone().canonical();
    }
    if zc.atom_claims.iter().flat_map(|c| &c.terms).chain(&zc.sigma_claim.terms).any(|t| t.oracle == ORACLE_VIRTUAL) {
        return Err(format!("{NAME_LAYER_VIRT}: a virtual term left"));
    }
    Ok(())
}

fn col_of<C: Copy + PartialEq + std::fmt::Debug>(cols: &[(C, AtomSpec)], c: C) -> Result<AtomSpec, String> {
    cols.iter().find(|e| e.0 == c).map(|e| e.1).ok_or_else(|| format!("{NAME_LAYER_SHAPE}: no column {c:?}"))
}

fn idx_of<C: Copy + PartialEq + std::fmt::Debug>(ix: &[(C, usize)], c: C) -> Result<usize, String> {
    ix.iter().find(|e| e.0 == c).map(|e| e.1).ok_or_else(|| format!("{NAME_LAYER_SHAPE}: no atom {c:?}"))
}

/// Same columns (any order) with the owed log sizes, all on O1.
fn check_cols<C: Copy + Ord + std::fmt::Debug>(have: &[(C, AtomSpec)], want: &[(C, u32)], what: &str) -> Result<(), String> {
    let mut h: Vec<(C, u32)> = have.iter().map(|e| (e.0, e.1.log_size)).collect();
    let mut w = want.to_vec();
    h.sort_unstable();
    w.sort_unstable();
    if h != w || have.iter().any(|e| e.1.oracle != ORACLE_LAYER_MAIN) {
        return Err(format!("{NAME_LAYER_SHAPE}: {what} columns {h:?}, owed {w:?}"));
    }
    Ok(())
}

type Gates = Vec<(&'static str, Weight, Gate)>;

// ------------------------------------------------------------------ cast

/// The grid of a cast: `g`, or `atom(x) + g` (atom of at most `kb` bits).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Grid {
    Const(i64),
    Atom(AtomSpec, i64),
}

/// 1 compact cast site.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerCastLayout {
    pub site: CastSite,
    pub shape: LayerCastShape,
    pub floor_l: bool,
    pub cols: Vec<(LCol, AtomSpec)>,
    pub w: AtomSpec,
    pub grid: Grid,
    pub y1: u64,
    pub shift_mult: AtomSpec,
    pub pow_mult: AtomSpec,
    pub mask_base: u64,
}

impl LayerCastLayout {
    pub fn need(&self, c: LCol) -> Result<AtomSpec, String> {
        col_of(&self.cols, c)
    }

    pub fn check(&self) -> Result<(), String> {
        let s = self.shape;
        s.check()?;
        let want: Vec<(LCol, u32)> = s.cols().into_iter().map(|c| (c, s.log_of(c))).collect();
        check_cols(&self.cols, &want, "cast")?;
        let grid_ok = match self.grid {
            Grid::Atom(a, _) => a.log_size as usize <= s.kb(),
            Grid::Const(_) => true,
        };
        let ok = self.w.log_size as usize == s.k()
            && grid_ok
            && self.shift_mult.log_size == k17::SHIFT_PAIR_LOG_ROWS
            && self.pow_mult.log_size == k17::POW_LOG_ROWS
            && self.y1 % 256 == 0
            && self.y1.checked_add(O2_SITE_CELLS).is_some_and(|e| e <= 1 << O2_LOG_N);
        if !ok {
            return Err(format!("{NAME_LAYER_SHAPE}: cast {:?} inputs", self.site));
        }
        Ok(())
    }

    fn encode_to(&self, o: &mut Vec<u8>) {
        let s = self.shape;
        for v in [self.site.id(), u64::from(s.n_c), u64::from(s.bk), u64::from(s.rbits), u64::from(s.fl_bits), u64::from(s.limbs == Limbs::Two)] {
            put_u64(o, v);
        }
        put_u64(o, u64::from(self.floor_l));
        put_u64(o, self.cols.len() as u64);
        for (c, a) in &self.cols {
            put_u64(o, *c as u64);
            put_spec(o, a);
        }
        put_spec(o, &self.w);
        match self.grid {
            Grid::Const(g) => {
                put_u64(o, 1);
                o.extend_from_slice(&g.to_le_bytes());
            }
            Grid::Atom(a, g) => {
                put_u64(o, 2);
                put_spec(o, &a);
                o.extend_from_slice(&g.to_le_bytes());
            }
        }
        put_u64(o, self.y1);
        put_spec(o, &self.shift_mult);
        put_spec(o, &self.pow_mult);
        put_u64(o, self.mask_base);
    }

    fn build(&self) -> Result<(Atoms, Gates), String> {
        self.check()?;
        let s = self.shape;
        let k = s.k();
        let (one, p24) = (E::one(), p2(24));
        let mut at = Atoms::default();
        let w = at.real(self.w);
        let mut ix = Vec::new();
        for c in s.cols() {
            ix.push((c, at.real(self.need(c)?)));
        }
        let c = |col: LCol| idx_of(&ix, col);
        let gi = match self.grid {
            Grid::Atom(a, _) => Some(at.real(a)),
            Grid::Const(_) => None,
        };
        let code_spec = self.need(LCol::Code)?;
        let [vml, vla, vmh, vha] = PUSH_TABLES.map(|t| at.virt(k, Virt::Push { code: code_spec, y1: self.y1, table: t }));
        let (code, oh, lt, ht) = (c(LCol::Code)?, c(LCol::Oh)?, c(LCol::LTop)?, c(LCol::HTop)?);
        let (sig, vb, avb, tb, sw, eb, nz) = (c(LCol::Sig)?, c(LCol::Vb)?, c(LCol::AbsVb)?, c(LCol::Tb)?, c(LCol::Sw)?, c(LCol::Eb)?, c(LCol::Nz)?);
        let (fs, tmul, rmo, af, am, on, l0, de, inv) =
            (c(LCol::Fs)?, c(LCol::TileMul)?, c(LCol::Rmo)?, c(LCol::Af)?, c(LCol::Am)?, c(LCol::LbEn)?, c(LCol::L0)?, c(LCol::De)?, c(LCol::InvVb)?);
        let (ef, rnz) = (c(LCol::EFloor)?, c(LCol::RowNz)?);
        let off = |x: usize| g().m(one, &[x]).m(-one, &[nz, x]);
        let mut gs: Gates = vec![(k17::G_BIT_OH, Weight::Eq, Gate::bit(oh))];
        for (n, x) in [(k17::G_IZ_W, w), (k17::G_IZ_CODE, code), (k17::G_IZ_OH, oh)] {
            gs.push((n, Weight::Eq, off(x)));
        }
        match s.limbs {
            Limbs::One => {
                gs.push((k17::G_L_BRACKET, Weight::Eq, g().m(one, &[lt]).m(-one, &[sw, w]).m(one, &[vml, tb]).m(one, &[vla])));
                gs.push((k17::G_H_BRACKET, Weight::Eq, g().m(one, &[ht]).m(one, &[sw, w]).m(-one, &[vmh, tb]).m(one, &[vha])));
            }
            Limbs::Two => {
                let (llo, hlo, ineg) = (c(LCol::LLo)?, c(LCol::HLo)?, c(LCol::Ineg)?);
                let l = g().m(one, &[llo]).m(p24, &[lt]).m(-p24, &[ineg, lt]).m(-one, &[sw, w]).m(one, &[vml, tb]).m(one, &[vla]);
                gs.push((k17::G_L_BRACKET, Weight::Eq, l));
                let h = g().m(one, &[hlo]).m(p24, &[ht]).m(one, &[sw, w]).m(-one, &[vmh, tb]).m(one, &[vha]);
                gs.push((k17::G_H_BRACKET, Weight::Eq, h));
                gs.push((k17::G_WRAP_KILL, Weight::Eq, g().m(one, &[ineg, lt]).m(-one, &[ineg, w]).m(-p2(23), &[ineg])));
            }
        }
        let low_c = Weight::Low(s.n_c);
        gs.push((k17::G_OH_COUNT, low_c, g().m(one, &[oh]).m(-p2_inv(s.n_c), &[nz])));
        gs.push((k17::G_VB, low_c, g().m(one, &[oh, w]).m(-p2_inv(s.n_c), &[vb])));
        let mut bits = vec![(k17::G_BIT_NZ, nz), (k17::G_BIT_SIG, sig), (k17::G_BIT_AF, af), (k17::G_BIT_AM, am), (k17::G_BIT_RMO, rmo)];
        if s.limbs == Limbs::Two {
            bits.push((k17::G_BIT_INEG, c(LCol::Ineg)?));
        }
        for (n, x) in bits {
            gs.push((n, Weight::Eq, Gate::bit(x)));
        }
        gs.push((k17::G_LB_EN, Weight::Eq, g().m(one, &[on]).m(-one, &[nz]).m(one, &[nz, af]).m(one, &[nz, am]).m(-one, &[nz, af, am])));
        gs.push((k17::G_ABS_VB, Weight::Eq, g().m(one, &[avb]).m(-one, &[vb]).m(fe(2), &[sig, vb])));
        let mut lower = g().m(one, &[on, sw, avb]).m(-fe(i128::from(k17::TIGHT10)), &[on, tb]).m(-one, &[on]).m(-one, &[on, l0]);
        if s.limbs == Limbs::Two {
            lower = lower.m(-p24, &[on, c(LCol::L1)?]);
        }
        gs.push((k17::G_LOWER, Weight::Eq, lower));
        gs.push((k17::G_AT_FLOOR, Weight::Eq, g().m(one, &[af, fs])));
        gs.push((k17::G_AT_MIN, Weight::Eq, g().m(one, &[am, eb]).m(fe(126), &[am])));
        gs.push((k17::G_FLOOR_SLACK, Weight::Eq, g().m(one, &[fs]).m(-one, &[nz, eb]).m(one, &[nz, ef])));
        for (n, x) in [(k17::G_IZ_VB, vb), (k17::G_IZ_EB, eb), (k17::G_IZ_TMUL, tmul), (k17::G_IZ_INV_VB, inv)] {
            gs.push((n, Weight::Eq, off(x)));
        }
        gs.push((k17::G_INV_VB, Weight::Eq, g().m(one, &[avb, inv]).m(-one, &[nz])));
        let sent = fe(k17::SHIFT_PAIR_SENTINEL as i128);
        gs.push((k17::G_SENTINEL, Weight::Eq, g().m(one, &[de]).m(-sent, &[]).m(-one, &[nz, de]).m(sent, &[nz])));
        let key = g().m(one, &[nz, de]).m(-one, &[nz, eb]);
        let key = match (self.grid, gi) {
            (Grid::Atom(_, g0), Some(gi)) => key.m(one, &[nz, gi]).m(fe(i128::from(g0) - 8), &[nz]),
            (Grid::Const(g0), _) | (Grid::Atom(_, g0), None) => key.m(fe(i128::from(g0) - 8), &[nz]),
        };
        gs.push((k17::G_SHIFT_KEY, Weight::Eq, key));
        gs.push((k17::G_RMO_ACTIVE, Weight::Eq, g().m(one, &[rmo]).m(-one, &[rmo, nz])));
        gs.push((k17::G_RMO_MAX, Weight::Eq, g().m(one, &[rmo, fs]).m(-fe(i128::from(k17::FLOOR_BINADES)), &[rmo])));
        gs.push((k17::G_BIT_ROWNZ, Weight::Eq, Gate::bit(rnz)));
        gs.push((k17::G_ROW_INACTIVE, Weight::Eq, g().m(one, &[nz]).m(-one, &[rnz, nz])));
        gs.push((k17::G_ROW_FLOOR0, Weight::Eq, g().m(one, &[ef]).m(-one, &[rnz, ef])));
        let per = s.kb() as u32 - s.fl_bits;
        gs.push((k17::G_ROW_SUM, Weight::Low(k as u32 - s.fl_bits), g().m(one, &[rmo]).m(-p2_inv(per), &[rnz])));
        Ok((at, gs))
    }

    /// Element leaves on `k` variables, tile leaves on `kb`.
    pub fn lookups(&self) -> Result<Vec<Lookup>, String> {
        let s = self.shape;
        let (k, kb) = (s.k(), s.kb());
        let a = |c: LCol| self.need(c).map(Affine::atom);
        let mut out = Vec::new();
        match s.limbs {
            Limbs::One => {
                out.push(Lookup::range(k17::LU_RANGE_L, k, a(LCol::LTop)?));
                out.push(Lookup::range(k17::LU_RANGE_H, k, a(LCol::HTop)?));
            }
            Limbs::Two => {
                out.push(Lookup::range(k17::LU_RANGE_L, k, a(LCol::LLo)?));
                out.push(Lookup::range(k17::LU_NEG_DELTA, k, a(LCol::LTop)?));
                out.push(Lookup::range(k17::LU_RANGE_H, k, a(LCol::HLo)?));
                out.push(Lookup::range(k17::LU_RANGE_H, k, a(LCol::HTop)?));
            }
        }
        let mut shift = vec![a(LCol::De)?, a(LCol::Nz)?, a(LCol::Sw)?, a(LCol::Tb)?];
        if s.limbs == Limbs::Two {
            shift.push(a(LCol::Ineg)?);
        }
        out.push(Lookup::tuple(k17::LU_SHIFT_PAIR, kb, s.limbs.shift_tag(), shift));
        out.push(Lookup::range(k17::LU_TIGHT, kb, a(LCol::L0)?));
        if s.limbs == Limbs::Two {
            out.push(Lookup::range(k17::LU_TIGHT, kb, a(LCol::L1)?));
        }
        let eb = self.need(LCol::Eb)?;
        out.push(Lookup::range(k17::LU_UE8M0, kb, Affine::atom(eb).add_const(fe(126))));
        out.push(Lookup::range(k17::LU_UE8M0, kb, Affine::konst(fe(126)).plus(-E::one(), eb)));
        out.push(Lookup::tuple(k17::LU_FLOOR, kb, k17::TAG_POW, vec![a(LCol::Fs)?, a(LCol::Nz)?, a(LCol::TileMul)?]));
        Ok(out)
    }

    pub fn tables(&self) -> [TableSpec; 2] {
        [shift_table(self.shape.limbs, self.shift_mult), pow_table(self.pow_mult)]
    }
}

// ------------------------------------------------------------ normalizer

/// The inputs and columns of 1 leg.
#[derive(Clone, Debug, PartialEq)]
pub struct LegLayout {
    /// `N = sum c prod atoms` (each monomial of 1 or 2 atoms).
    pub n: Vec<(i128, Vec<AtomSpec>)>,
    /// `e_in(x) + off`: the input exponent per row (per block if block meta).
    pub e_in: (AtomSpec, i64),
    pub rnz: AtomSpec,
    pub up: Option<AtomSpec>,
    /// The sum of all legs' `q` (a leg without its own `q`).
    pub q_out: Option<AtomSpec>,
    pub cols: Vec<(NCol, AtomSpec)>,
}

/// 1 block normalizer group.
#[derive(Clone, Debug, PartialEq)]
pub struct NormGroupLayout {
    pub site: NormSite,
    pub shape: GroupShape,
    pub legs: Vec<LegLayout>,
    pub cols: Vec<(NCol, AtomSpec)>,
    pub leg_sel: Vec<AtomSpec>,
    pub mask_base: u64,
}

impl NormGroupLayout {
    pub fn need(&self, c: NCol) -> Result<AtomSpec, String> {
        col_of(&self.cols, c)
    }

    pub fn check(&self) -> Result<(), String> {
        let sh = &self.shape;
        sh.check()?;
        let k = sh.k() as u32;
        if self.legs.len() != sh.legs.len() {
            return Err(format!("{NAME_LAYER_SHAPE}: {:?} has {} legs, owed {}", self.site, self.legs.len(), sh.legs.len()));
        }
        for (m, lg) in self.legs.iter().enumerate() {
            let ls = sh.legs[m];
            check_cols(&lg.cols, &sh.leg_cols(m), "leg")?;
            let mb = sh.meta_bits(m);
            let mono_ok = !lg.n.is_empty() && lg.n.iter().all(|(c, f)| *c != 0 && (1..=2).contains(&f.len()) && f.iter().all(|a| a.log_size <= k));
            let up_ok = match lg.up {
                Some(u) => ls.up && u.log_size == k && lg.n.len() == 1 && lg.n[0].1.len() == 2 && lg.n[0].1.contains(&u),
                None => !ls.up,
            };
            let q_ok = lg.q_out.is_some() != ls.own_q && lg.q_out.is_none_or(|a| a.log_size <= k);
            if !mono_ok || !up_ok || !q_ok || lg.e_in.0.log_size > mb || lg.rnz.log_size > mb {
                return Err(format!("{NAME_LAYER_SHAPE}: {:?} leg {m} inputs", self.site));
            }
        }
        check_cols(&self.cols, &sh.group_cols(), "group")?;
        let sel_ok = self.leg_sel.len() == if sh.multi() { sh.legs.len() } else { 0 }
            && self.leg_sel.iter().all(|a| a.oracle == ORACLE_LAYER_MAIN && a.log_size == sh.nb);
        if !sel_ok {
            return Err(format!("{NAME_LAYER_SHAPE}: {:?} leg_sel", self.site));
        }
        Ok(())
    }

    fn encode_to(&self, o: &mut Vec<u8>) {
        let sh = &self.shape;
        for v in [self.site.id(), u64::from(sh.nb), u64::from(sh.rib), u64::from(sh.nj), u64::from(sh.w_q), sh.legs.len() as u64] {
            put_u64(o, v);
        }
        for (ls, lg) in sh.legs.iter().zip(&self.legs) {
            for v in [ls.mode.id(), u64::from(ls.block_meta), u64::from(ls.tco), u64::from(ls.own_q), u64::from(ls.up)] {
                put_u64(o, v);
            }
            put_u64(o, lg.n.len() as u64);
            for (c, f) in &lg.n {
                o.extend_from_slice(&c.to_le_bytes());
                put_u64(o, f.len() as u64);
                for a in f {
                    put_spec(o, a);
                }
            }
            put_spec(o, &lg.e_in.0);
            o.extend_from_slice(&lg.e_in.1.to_le_bytes());
            put_spec(o, &lg.rnz);
            put_opt(o, &lg.up);
            put_opt(o, &lg.q_out);
            put_u64(o, lg.cols.len() as u64);
            for (c, a) in &lg.cols {
                put_u64(o, *c as u64);
                put_spec(o, a);
            }
        }
        put_u64(o, self.cols.len() as u64);
        for (c, a) in &self.cols {
            put_u64(o, *c as u64);
            put_spec(o, a);
        }
        put_u64(o, self.leg_sel.len() as u64);
        for a in &self.leg_sel {
            put_spec(o, a);
        }
        put_u64(o, self.mask_base);
    }

    /// `q` of a leg without its own: `q_out` less the other legs' `q`.
    pub fn q_affine(&self, m: usize) -> Result<Vec<(AtomSpec, i128)>, String> {
        let out = self.legs[m].q_out.ok_or_else(|| format!("{NAME_LAYER_SHAPE}: leg {m} without q_out"))?;
        let mut v = vec![(out, 1)];
        for (o, lg) in self.legs.iter().enumerate() {
            if o != m && self.shape.legs[o].own_q {
                v.push((col_of(&lg.cols, NCol::Q)?, -1));
            }
        }
        Ok(v)
    }

    fn build(&self) -> Result<(Atoms, Gates), String> {
        self.check()?;
        let sh = &self.shape;
        let (rib, nj) = (sh.rib, sh.nj);
        let k = sh.k();
        let one = E::one();
        let mut at = Atoms::default();
        let mut gx = Vec::new();
        for (c, _) in sh.group_cols() {
            gx.push((c, at.real(self.need(c)?)));
        }
        let b = |c: NCol| idx_of(&gx, c);
        let (bnz, eblk, tis0, edge, tsig, xfl, bmo, c2) = (b(NCol::BlkNz)?, b(NCol::EBlk)?, b(NCol::Tis0)?, b(NCol::Edge)?, b(NCol::Tsig)?, b(NCol::Xfl)?, b(NCol::Bmo)?, b(NCol::C2En)?);
        let (tq, trv, ts, tsh, absq, tsl, rem, fl) = (b(NCol::TQ)?, b(NCol::TRv)?, b(NCol::TS)?, b(NCol::TSh)?, b(NCol::AbsQ)?, b(NCol::TSlack)?, b(NCol::Rem)?, b(NCol::Fl)?);
        let es: Vec<usize> = ES[..sh.es_limbs()].iter().map(|&c| b(c)).collect::<Result<_, _>>()?;
        let (any, emax) = (b(NCol::Any)?, b(NCol::EMax)?);
        let sels: Vec<usize> = self.leg_sel.iter().map(|a| at.real(*a)).collect();
        let off_when = |s: usize, x: usize| g().m(one, &[x]).m(-one, &[s, x]);
        let sent = fe(i128::from(brn::SH_SENTINEL));
        let mut gs: Gates = Vec::new();
        for (m, lg) in self.legs.iter().enumerate() {
            let ls = sh.legs[m];
            let sel = if sh.multi() { sels[m] } else { bnz };
            let mut li = Vec::new();
            for (c, _) in sh.leg_cols(m) {
                if c != NCol::Tco && (c != NCol::Q || ls.own_q) {
                    li.push((c, at.real(col_of(&lg.cols, c)?)));
                }
            }
            let l = |c: NCol| idx_of(&li, c);
            let rnz = at.real(lg.rnz);
            let ein = at.real(lg.e_in.0);
            let fo = fe(i128::from(lg.e_in.1));
            let nmon: Vec<(E, Vec<usize>)> = lg.n.iter().map(|(c, f)| (fe(*c), f.iter().map(|a| at.real(*a)).collect())).collect();
            let q = if ls.own_q { l(NCol::Q)? } else { at.virt(k, Virt::Lin(self.q_affine(m)?)) };
            let tco = if ls.tco { Some(at.virt(k, Virt::Bcast { col: col_of(&lg.cols, NCol::Tco)?, nj, rib })) } else { None };
            let (shc, far, fex, sv, shalf, is0, izr, trow) = (l(NCol::Sh)?, l(NCol::Far)?, l(NCol::FarEx)?, l(NCol::S)?, l(NCol::SHalf)?, l(NCol::IsSh0)?, l(NCol::Izr)?, l(NCol::TRow)?);
            let qlsb = l(NCol::QLsb)?;
            let rl: Vec<usize> = ls.mode.r_cols().iter().map(|&c| l(c)).collect::<Result<_, _>>()?;
            let sl: Vec<usize> = ls.mode.s_cols().iter().map(|&c| l(c)).collect::<Result<_, _>>()?;
            gs.push((brn::G_FAR_BIT, Weight::Eq, Gate::bit(far)));
            gs.push((brn::G_FAR_ACTIVE, Weight::Eq, off_when(rnz, far)));
            gs.push((brn::G_SENT_INACTIVE, Weight::Eq, g().m(one, &[shc]).m(-sent, &[]).m(-one, &[rnz, shc]).m(sent, &[rnz])));
            gs.push((brn::G_SENT_FAR, Weight::Eq, g().m(one, &[far, shc]).m(-sent, &[far])));
            let key = g()
                .m(one, &[rnz, shc])
                .m(-one, &[rnz, eblk])
                .m(one, &[rnz, ein])
                .m(fo, &[rnz])
                .m(-one, &[far, rnz, shc])
                .m(one, &[far, rnz, eblk])
                .m(-one, &[far, rnz, ein])
                .m(-fo, &[far, rnz]);
            gs.push((brn::G_SH_KEY, Weight::Eq, key));
            gs.push((brn::G_FAR_EX, Weight::Eq, g().m(one, &[fex]).m(-one, &[far, eblk]).m(one, &[far, ein]).m(fo + fe(64), &[far])));
            gs.push((brn::G_RNZ_BIT, Weight::Eq, Gate::bit(rnz)));
            gs.push((brn::G_BLK_ROW, Weight::Eq, off_when(bnz, rnz)));
            gs.push((brn::G_TROW_BIT, Weight::Eq, Gate::bit(trow)));
            gs.push((brn::G_TROW_ACTIVE, Weight::Eq, off_when(rnz, trow)));
            gs.push((brn::G_TROW_ZERO, Weight::Eq, g().m(one, &[bnz, trow, izr]).m(-one, &[xfl, trow, izr])));
            gs.push((brn::G_TROW_SUM, Weight::Low(rib + nj), g().m(p2_inv(nj), &[trow]).m(-p2_inv(rib + nj), &[sel])));
            let case1 = if ls.mode == LegMode::Res1 {
                g().m(one, &[tis0, trow, shc]).m(-one, &[tis0, trow])
            } else {
                g().m(one, &[tis0, trow]).m(-one, &[tis0, trow, is0])
            };
            gs.push((brn::G_CASE1, Weight::Eq, case1));
            let mut zeroed = vec![q, qlsb];
            zeroed.extend(&rl);
            zeroed.extend(&sl);
            for &a in &zeroed {
                gs.push((brn::G_IZR, Weight::Eq, g().m(one, &[izr, a])));
            }
            let mut inact = g();
            let mut rne = g();
            for (c, f) in &nmon {
                let (mut fr, mut fz) = (f.clone(), f.clone());
                fr.push(rnz);
                fz.push(izr);
                inact = inact.m(*c, f).m(-*c, &fr);
                rne = rne.m(*c, f).m(-*c, &fz);
            }
            gs.push((brn::G_INACTIVE_N, Weight::Eq, inact));
            gs.push((brn::G_QLSB_BIT, Weight::Eq, Gate::bit(qlsb)));
            if ls.mode != LegMode::Res1 {
                for &r in &rl {
                    gs.push((G_NORM_IS0_R, Weight::Eq, g().m(one, &[is0, r])));
                }
            }
            rne = rne.m(-one, &[q, sv]).m(one, &[shalf]).m(-one, &[qlsb]).m(one, &[qlsb, is0]);
            for (i, &r) in rl.iter().enumerate() {
                rne = rne.m(-p2(24 * i as u32), &[r]);
            }
            gs.push((brn::G_RNE, Weight::Eq, rne));
            let sel_c2: Vec<usize> = if sh.multi() { vec![sel, c2] } else { vec![c2] };
            match tco {
                Some(t) => {
                    gs.push((brn::G_TOH_BIT, Weight::Eq, Gate::bit(t)));
                    gs.push((brn::G_TOH_PICK, Weight::Eq, g().m(one, &[trow, t, q]).m(-one, &[trow, t, tq])));
                    let mut pr = g().m(-one, &[trow, t, trv]);
                    for (i, &r) in rl.iter().enumerate() {
                        pr = pr.m(p2(24 * i as u32), &[trow, t, r]);
                    }
                    gs.push((brn::G_TOH_PICK, Weight::Eq, pr));
                    gs.push((brn::G_TOH_PICK, Weight::Eq, g().m(one, &[trow, t, sv]).m(-one, &[trow, t, ts])));
                    gs.push((brn::G_TOH_PICK, Weight::Eq, g().m(one, &[trow, t, shalf]).m(-one, &[trow, t, tsh])));
                    gs.push((brn::G_TOH_SUM, Weight::Low(nj), g().m(one, &[t]).m(-p2_inv(nj), &sel_c2)));
                }
                None => gs.push((G_NORM_NO_TCO, Weight::Eq, g().m(one, &sel_c2))),
            }
        }
        let bits = [(brn::G_BLK_BIT, bnz), (brn::G_TIS0_BIT, tis0), (brn::G_EDGE_BIT, edge), (brn::G_TSIG_BIT, tsig), (brn::G_XFL_BIT, xfl), (brn::G_BMO_BIT, bmo)];
        for (n, x) in bits {
            gs.push((n, Weight::Eq, Gate::bit(x)));
        }
        for &s in &sels {
            gs.push((G_LEG_BIT, Weight::Eq, Gate::bit(s)));
        }
        gs.push((brn::G_EBLK_ZERO, Weight::Eq, off_when(bnz, eblk)));
        gs.push((brn::G_C2EN, Weight::Eq, g().m(one, &[c2]).m(-one, &[bnz]).m(one, &[bnz, tis0]).m(one, &[xfl]).m(-one, &[xfl, tis0])));
        gs.push((brn::G_ABSQ, Weight::Eq, g().m(one, &[absq]).m(-one, &[tq]).m(fe(2), &[tsig, tq])));
        let half = fe(1i128 << (sh.w_q - 1));
        let h1 = half + one;
        gs.push((brn::G_TSLACK, Weight::Eq, g().m(one, &[tsl]).m(-one, &[c2, absq]).m(h1, &[c2]).m(one, &[c2, edge, absq]).m(-h1, &[c2, edge])));
        gs.push((brn::G_EDGE_Q, Weight::Eq, g().m(one, &[c2, edge, absq]).m(-half, &[c2, edge])));
        gs.push((brn::G_REM, Weight::Eq, g().m(one, &[rem]).m(-one, &[trv]).m(one, &[tsh]).m(fe(2), &[tsig, trv]).m(-fe(2), &[tsig, tsh])));
        let mut esg = g().m(-fe(4), &[c2, edge, rem]).m(one, &[c2, edge, ts]).m(one, &[c2, edge]);
        for (i, &e) in es.iter().enumerate() {
            esg = esg.m(p2(24 * i as u32), &[e]);
        }
        gs.push((brn::G_EDGE_SLACK, Weight::Eq, esg));
        gs.push((brn::G_XFL_SH0, Weight::Eq, g().m(one, &[xfl, tis0])));
        gs.push((brn::G_ANY_BLK, Weight::Eq, off_when(any, bnz)));
        gs.push((brn::G_BMO_ACTIVE, Weight::Eq, off_when(bnz, bmo)));
        gs.push((brn::G_XFL_ACTIVE, Weight::Eq, off_when(bnz, xfl)));
        let span = fe(i128::from(brn::FLOOR_SPAN));
        gs.push((brn::G_FL, Weight::Eq, g().m(one, &[fl]).m(-one, &[bnz, eblk]).m(one, &[bnz, emax]).m(-span, &[bnz])));
        gs.push((brn::G_BMO_MAX, Weight::Eq, g().m(one, &[bmo, fl]).m(-span, &[bmo])));
        gs.push((brn::G_XFL_FL, Weight::Eq, g().m(one, &[xfl, fl])));
        gs.push((brn::G_XFL_BMO, Weight::Eq, g().m(one, &[xfl, bmo])));
        if sh.multi() {
            let mut s = g().m(-one, &[bnz]);
            for &x in &sels {
                s = s.m(one, &[x]);
            }
            gs.push((G_LEG_SUM, Weight::Eq, s));
        }
        gs.push((brn::G_ANY_BIT, Weight::Eq, Gate::bit(any)));
        gs.push((brn::G_ANY_EMAX, Weight::Eq, off_when(any, emax)));
        gs.push((brn::G_BMO_SUM, Weight::Low(k as u32), g().m(p2_inv(rib + nj), &[bmo]).m(-p2_inv(k as u32), &[any])));
        Ok((at, gs))
    }

    pub fn lookups(&self) -> Result<Vec<Lookup>, String> {
        let sh = &self.shape;
        let k = sh.k();
        let one = E::one();
        let mut out = Vec::new();
        for (m, lg) in self.legs.iter().enumerate() {
            let ls = sh.legs[m];
            let c = |x: NCol| col_of(&lg.cols, x);
            let q = if ls.own_q {
                Affine::atom(c(NCol::Q)?)
            } else {
                self.q_affine(m)?.into_iter().fold(Affine::konst(E::zero()), |a, (s, v)| a.plus(fe(v), s))
            };
            let (qlsb, qcap) = (c(NCol::QLsb)?, c(NCol::Qcap)?);
            let inv2 = p2_inv(1);
            out.push(Lookup::range(brn::LU_QCAP, k, q.clone().plus(one, qcap).plus(-one, qlsb).scale(inv2)));
            let mut top = Affine::konst(E::zero()).plus(one, qcap).plus(-one, qlsb);
            for t in q.terms.iter() {
                if let Term::Atom(a, v) = t {
                    top = top.plus(-*v, *a);
                }
            }
            out.push(Lookup::range(brn::LU_QCAP_TOP, k, top.scale(inv2)));
            let tb = ls.mode.top_bits();
            let rc = ls.mode.r_cols();
            let mut s_top = Affine::konst(E::zero()).plus(one, c(NCol::S)?).plus(one, c(NCol::IsSh0)?).plus(-fe(2), qlsb);
            for (i, &r) in rc.iter().enumerate() {
                let a = Affine::atom(c(r)?);
                if i + 1 == rc.len() {
                    out.extend(Lookup::narrow(brn::LU_R, k, a, tb));
                } else {
                    out.push(Lookup::range(brn::LU_R, k, a));
                }
                s_top = s_top.plus(-p2(24 * i as u32), c(r)?);
            }
            let sc = ls.mode.s_cols();
            for (i, &s) in sc.iter().enumerate() {
                out.push(Lookup::range(brn::LU_S, k, Affine::atom(c(s)?)));
                s_top = s_top.plus(-p2(24 * i as u32), c(s)?);
            }
            out.extend(Lookup::narrow(brn::LU_S, k, s_top.scale(p2_inv(24 * sc.len() as u32)), tb));
            let mb = sh.meta_bits(m) as usize;
            let tup = [NCol::Sh, NCol::S, NCol::SHalf, NCol::Qcap, NCol::IsSh0, NCol::Izr].iter().map(|&x| c(x).map(Affine::atom)).collect::<Result<Vec<_>, _>>()?;
            out.push(Lookup::tuple(brn::LU_SHIFT, mb, norm_shift_tag(ls.mode.norm(), sh.w_q), tup));
            out.extend(Lookup::narrow(brn::LU_FAR, mb, Affine::atom(c(NCol::FarEx)?), 10));
            if let Some(up) = lg.up {
                let ulo = c(NCol::ULo)?;
                let mut lo = Lookup::narrow(LU_UP, k, Affine::atom(ulo), UP_STEP_LOG);
                if let Some(t) = lo.get_mut(1) {
                    t.name = LU_UP_NARROW;
                }
                out.extend(lo);
                let hi = Affine::konst(p2(UP_BIAS_LOG)).plus(one, up).plus(-one, ulo).scale(p2_inv(UP_STEP_LOG));
                out.push(Lookup::range(LU_UP, k, hi));
            }
        }
        let nb = sh.nb as usize;
        out.push(Lookup::range(brn::LU_TSLACK, nb, Affine::atom(self.need(NCol::TSlack)?)));
        let n_es = sh.es_limbs();
        for (i, &e) in ES[..n_es].iter().enumerate() {
            let a = Affine::atom(self.need(e)?);
            if i + 1 == n_es {
                out.extend(Lookup::narrow(brn::LU_EDGE, nb, a, sh.es_top()));
            } else {
                out.push(Lookup::range(brn::LU_EDGE, nb, a));
            }
        }
        let fl = self.need(NCol::Fl)?;
        out.push(Lookup::range(brn::LU_FL, nb, Affine::atom(fl)));
        out.push(Lookup::range(brn::LU_FL_TOP, nb, Affine::konst(fe(i128::from(brn::FLOOR_SPAN))).plus(-one, fl)));
        Ok(out)
    }
}

// ------------------------------------------------------------- fixed arm

/// 1 fixed-shift arm: Step A on `n` (`q` an input on `N8`), Step B on `u`.
#[derive(Clone, Debug, PartialEq)]
pub struct FixedLayout {
    pub site: FixedSite,
    pub shape: FixedShape,
    pub n: AtomSpec,
    pub q_in: Option<AtomSpec>,
    pub u: Option<AtomSpec>,
    pub cols: Vec<(FCol, AtomSpec)>,
    pub mask_base: u64,
}

impl FixedLayout {
    pub fn need(&self, c: FCol) -> Result<AtomSpec, String> {
        col_of(&self.cols, c)
    }

    pub fn check(&self) -> Result<(), String> {
        self.shape.check()?;
        let k = self.shape.k() as u32;
        let want: Vec<(FCol, u32)> = self.shape.cols().into_iter().map(|c| (c, k)).collect();
        check_cols(&self.cols, &want, "fixed")?;
        let n8 = matches!(self.shape, FixedShape::N8 { .. });
        let ok = self.n.log_size == k && self.q_in.is_some() == n8 && self.u.is_some() != n8 && self.q_in.is_none_or(|a| a.log_size == k) && self.u.is_none_or(|a| a.log_size <= k);
        if !ok {
            return Err(format!("{NAME_LAYER_SHAPE}: fixed {:?} inputs", self.site));
        }
        Ok(())
    }

    fn encode_to(&self, o: &mut Vec<u8>) {
        let (k, f) = match self.shape {
            FixedShape::N8 { k } => (k, 0),
            FixedShape::Vjp { k, op_frac } => (k, op_frac),
        };
        for v in [self.site.id(), u64::from(k), u64::from(f)] {
            put_u64(o, v);
        }
        put_spec(o, &self.n);
        put_opt(o, &self.q_in);
        put_opt(o, &self.u);
        put_u64(o, self.cols.len() as u64);
        for (c, a) in &self.cols {
            put_u64(o, *c as u64);
            put_spec(o, a);
        }
        put_u64(o, self.mask_base);
    }

    fn q_atom(&self) -> Result<AtomSpec, String> {
        match self.q_in {
            Some(a) => Ok(a),
            None => self.need(FCol::AQ),
        }
    }

    fn build(&self) -> Result<(Atoms, Gates), String> {
        self.check()?;
        let one = E::one();
        let mut at = Atoms::default();
        let n = at.real(self.n);
        let q = at.real(self.q_atom()?);
        let mut ix = Vec::new();
        for c in self.shape.cols() {
            ix.push((c, at.real(self.need(c)?)));
        }
        let c = |x: FCol| idx_of(&ix, x);
        let (sha, _) = self.shape.step_a();
        let (qlsb, rlo) = (c(FCol::AQLsb)?, c(FCol::ARLo)?);
        let mut gs: Gates = vec![(brn::G_QLSB_BIT, Weight::Eq, Gate::bit(qlsb))];
        if sha == 24 {
            gs.push((brn::G_ONE_BIT, Weight::Eq, Gate::bit(c(FCol::AROne)?)));
            gs.push((brn::G_ONE_BIT, Weight::Eq, Gate::bit(c(FCol::ASOne)?)));
        }
        gs.push((G_FIX_RNE, Weight::Eq, g().m(one, &[n]).m(-p2(sha), &[q]).m(p2(sha - 1), &[]).m(-one, &[qlsb]).m(-one, &[rlo])));
        if let FixedShape::Vjp { op_frac, .. } = self.shape {
            let u = at.real(self.u.ok_or_else(|| format!("{NAME_LAYER_SHAPE}: VJP without u"))?);
            let (bq, bqlsb, brlo) = (c(FCol::BQ)?, c(FCol::BQLsb)?, c(FCol::BRLo)?);
            gs.push((G_VJP_B_BIT, Weight::Eq, Gate::bit(bqlsb)));
            gs.push((G_VJP_B_RNE, Weight::Eq, g().m(one, &[u, q]).m(-p2(op_frac), &[bq]).m(p2(op_frac - 1), &[]).m(-one, &[bqlsb]).m(-one, &[brlo])));
        }
        Ok((at, gs))
    }

    pub fn lookups(&self) -> Result<Vec<Lookup>, String> {
        let k = self.shape.k();
        let one = E::one();
        let inv2 = p2_inv(1);
        let (sha, qcap) = self.shape.step_a();
        let q = self.q_atom()?;
        let (qlsb, rlo) = (self.need(FCol::AQLsb)?, self.need(FCol::ARLo)?);
        let qc = fe(i128::from(qcap));
        let mut out = vec![
            Lookup::range(brn::LU_QCAP, k, Affine::atom(q).add_const(qc).plus(-one, qlsb).scale(inv2)),
            Lookup::range(brn::LU_QCAP_TOP, k, Affine::konst(qc).plus(-one, qlsb).plus(-one, q).scale(inv2)),
        ];
        if sha == 24 {
            let (rone, sone) = (self.need(FCol::AROne)?, self.need(FCol::ASOne)?);
            out.push(Lookup::range(brn::LU_R_ONE, k, Affine::atom(rlo).plus(-one, rone)));
            out.push(Lookup::range(brn::LU_S_ONE, k, Affine::konst(p2(24)).plus(-fe(2), qlsb).plus(-one, rlo).plus(-one, sone)));
        } else {
            out.push(Lookup::range(brn::LU_R, k, Affine::atom(rlo)));
            out.push(Lookup::range(brn::LU_S, k, Affine::konst(p2(sha)).plus(-fe(2), qlsb).plus(-one, rlo)));
        }
        if let FixedShape::Vjp { op_frac, .. } = self.shape {
            let (bq, bqlsb, brlo, bh, bk) = (self.need(FCol::BQ)?, self.need(FCol::BQLsb)?, self.need(FCol::BRLo)?, self.need(FCol::BHLo)?, self.need(FCol::BKLo)?);
            let qcc = p2(48 - op_frac);
            out.push(Lookup::range(LU_VJP_R, k, Affine::atom(brlo)));
            out.push(Lookup::range(LU_VJP_S, k, Affine::konst(p2(op_frac)).plus(-fe(2), bqlsb).plus(-one, brlo)));
            let qh = Affine::atom(bq).add_const(qcc).plus(-one, bqlsb).scale(inv2);
            out.push(Lookup::range(LU_VJP_QH, k, Affine::atom(bh)));
            out.push(Lookup::range(LU_VJP_QH, k, qh.plus(-one, bh).scale(p2_inv(24))));
            let qt = Affine::konst(qcc).plus(-one, bqlsb).plus(-one, bq).scale(inv2);
            out.push(Lookup::range(LU_VJP_QT, k, Affine::atom(bk)));
            out.push(Lookup::range(LU_VJP_QT, k, qt.plus(-one, bk).scale(p2_inv(24))));
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------- layout

/// The `P_h` division inputs: `e`, `p` and the public `D` per row.
#[derive(Clone, Debug, PartialEq)]
pub struct DivIn {
    pub e: AtomSpec,
    pub p: AtomSpec,
    pub d: Arc<Vec<u64>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CastIn {
    pub w: AtomSpec,
    pub grid: Grid,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LegIn {
    pub n: Vec<(i128, Vec<AtomSpec>)>,
    pub e_in: (AtomSpec, i64),
    pub rnz: AtomSpec,
    pub up: Option<AtomSpec>,
    pub q_out: Option<AtomSpec>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FixedIn {
    pub n: AtomSpec,
    pub q_in: Option<AtomSpec>,
    pub u: Option<AtomSpec>,
}

/// Every input atom of a layer, in [`LayerShapes`] order.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerInputs {
    pub div: Option<DivIn>,
    pub casts: Vec<CastIn>,
    pub norms: Vec<Vec<LegIn>>,
    pub fixed: Vec<FixedIn>,
    pub range_mult: AtomSpec,
}

/// Test-support mutants: gates and lookups left out by name.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Skip {
    pub gates: Vec<&'static str>,
    pub lookups: Vec<&'static str>,
}

/// Which arm an output belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerArm {
    Div,
    Cast(CastSite),
    Norm(NormSite),
    Fixed(FixedSite),
}

/// 1 zero-check arm, built: its statement, gate names, virtual atoms, leaves.
#[derive(Clone, Debug)]
pub struct ArmSt {
    pub arm: LayerArm,
    pub st: BzcStatement,
    pub names: Vec<&'static str>,
    pub virts: Vec<(usize, Virt)>,
    pub lookups: Vec<Lookup>,
}

fn arm_st(arm: LayerArm, mask_base: u64, k: usize, at: Atoms, gs: Gates, lookups: Vec<Lookup>, skip: &Skip) -> Result<ArmSt, String> {
    let gs: Gates = gs.into_iter().filter(|g| !skip.gates.contains(&g.0)).collect();
    let names = gs.iter().map(|g| g.0).collect();
    let weights = gs.iter().map(|g| g.1).collect();
    let gates = gs.into_iter().map(|g| g.2).collect();
    let zc = ZcStatement::with_atoms(ORACLE_LAYER_MAIN, mask_base, k, at.specs, gates, MaskPlan::Last)?;
    let st = BzcStatement::new(zc, weights)?;
    let lookups = lookups.into_iter().filter(|l| !skip.lookups.contains(&l.name)).collect();
    Ok(ArmSt { arm, st, names, virts: at.virts, lookups })
}

fn mask_end(homes: &[u64], base: u64) -> u64 {
    homes.last().map_or(base, |h| h + 4)
}

fn align32(x: u64) -> u64 {
    x.div_ceil(ROUND_FRAME) * ROUND_FRAME
}

/// The Layer backward statement: its map, every arm and the range table.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerBwdLayout {
    pub map: LayerBwdMap,
    pub div: Option<NonnegDivLayout>,
    pub casts: Vec<LayerCastLayout>,
    pub norms: Vec<NormGroupLayout>,
    pub fixed: Vec<FixedLayout>,
    pub shift_tables: Vec<(LegMode, u32, AtomSpec)>,
    pub range_mult: AtomSpec,
    /// The 4-cell mask home of each cast's `m_0` read, after the arm masks.
    pub m0_homes: Vec<u64>,
}

/// Every input atom of `inp` but the range multiplicities.
fn input_specs(inp: &LayerInputs) -> Vec<AtomSpec> {
    let mut v = Vec::new();
    if let Some(d) = &inp.div {
        v.extend([d.e, d.p]);
    }
    for c in &inp.casts {
        v.push(c.w);
        if let Grid::Atom(a, _) = c.grid {
            v.push(a);
        }
    }
    for l in inp.norms.iter().flatten() {
        v.extend(l.n.iter().flat_map(|m| m.1.iter().copied()));
        v.extend([l.e_in.0, l.rnz]);
        v.extend(l.up);
        v.extend(l.q_out);
    }
    for f in &inp.fixed {
        v.push(f.n);
        v.extend(f.q_in);
        v.extend(f.u);
    }
    v
}

/// Inputs aligned on the O1 data; `Mr` of `2^24` there, off every column.
fn check_inputs(map: &LayerBwdMap, inp: &LayerInputs) -> Result<(), String> {
    let cap = map.plan.data_cap;
    if let Some(a) = input_specs(inp).into_iter().find(|a| a.oracle != ORACLE_LAYER_MAIN || !fits(a, cap)) {
        return Err(format!("{NAME_LAYER_SHAPE}: input {a:?} unaligned or off the O1 data"));
    }
    let r = inp.range_mult;
    let ok = r.oracle == ORACLE_LAYER_MAIN && r.log_size == RANGE_BITS && fits(&r, cap);
    let (lo, hi) = (r.offset, r.offset.saturating_add(1u64 << RANGE_BITS));
    let mut cols = map.slots.iter().map(|s| (s.1.offset, s.1.log_size)).chain(map.regions.iter().map(|g| (g.1, g.2)));
    let clash = cols.any(|(at, log)| at < hi && lo < at.saturating_add(1u64.checked_shl(log).unwrap_or(u64::MAX)));
    if !ok || clash {
        return Err(format!("{NAME_LAYER_SHAPE}: range multiplicities {r:?} off 2^{RANGE_BITS} aligned O1 data"));
    }
    Ok(())
}

impl LayerBwdLayout {
    /// The arms of `map` on `inp`, their masks packed from `mask_lo`.
    pub fn new(map: LayerBwdMap, inp: &LayerInputs) -> Result<Self, String> {
        map.check()?;
        let sh = &map.shapes;
        if inp.casts.len() != sh.casts.len() || inp.norms.len() != sh.norms.len() || inp.fixed.len() != sh.fixed.len() || inp.div.is_some() != sh.div.is_some() {
            return Err(format!("{NAME_LAYER_SHAPE}: inputs off the shapes"));
        }
        check_inputs(&map, inp)?;
        let none = Skip::default();
        let mut cur = map.plan.mask_lo;
        let div = match (&sh.div, &inp.div) {
            (Some(s), Some(d)) => {
                let cols = s.cols().iter().map(|&c| Ok((c, map.slot(Slot::Div(c))?.offset))).collect::<Result<Vec<_>, String>>()?;
                let mut l = NonnegDivLayout { shape: *s, oracle: ORACLE_LAYER_MAIN, cols, e: d.e, p: d.p, d: DenomSrc::Public(d.d.clone()), mask_oracle: ORACLE_LAYER_MAIN, mask_base: align32(cur) };
                l.check()?;
                l.mask_base = align32(cur);
                cur = mask_end(&l.statement()?.layout.homes, l.mask_base);
                Some(l)
            }
            _ => None,
        };
        let mut casts = Vec::new();
        for (i, (&(site, shape, floor_l), ci)) in sh.casts.iter().zip(&inp.casts).enumerate() {
            let cols = shape.cols().into_iter().map(|c| Ok((c, map.slot(Slot::Cast(site, c))?))).collect::<Result<Vec<_>, String>>()?;
            let l = LayerCastLayout {
                site,
                shape,
                floor_l,
                cols,
                w: ci.w,
                grid: ci.grid,
                y1: map.y1(i),
                shift_mult: map.slot(Slot::CastMult(site, 0))?,
                pow_mult: map.slot(Slot::CastMult(site, 1))?,
                mask_base: align32(cur),
            };
            let (at, gs) = l.build()?;
            let a = arm_st(LayerArm::Cast(site), l.mask_base, shape.k(), at, gs, Vec::new(), &none)?;
            cur = mask_end(&a.st.zc.layout.homes, l.mask_base);
            casts.push(l);
        }
        let mut norms = Vec::new();
        for ((site, shape), li) in sh.norms.iter().zip(&inp.norms) {
            if li.len() != shape.legs.len() {
                return Err(format!("{NAME_LAYER_SHAPE}: {site:?} inputs of {} legs", li.len()));
            }
            let mut legs = Vec::new();
            for (m, x) in li.iter().enumerate() {
                let cols = shape.leg_cols(m).into_iter().map(|(c, _)| Ok((c, map.slot(Slot::Leg(*site, m as u8, c))?))).collect::<Result<Vec<_>, String>>()?;
                legs.push(LegLayout { n: x.n.clone(), e_in: x.e_in, rnz: x.rnz, up: x.up, q_out: x.q_out, cols });
            }
            let cols = shape.group_cols().into_iter().map(|(c, _)| Ok((c, map.slot(Slot::Grp(*site, c))?))).collect::<Result<Vec<_>, String>>()?;
            let leg_sel = if shape.multi() { (0..shape.legs.len()).map(|m| map.slot(Slot::LegSel(*site, m as u8))).collect::<Result<Vec<_>, String>>()? } else { Vec::new() };
            let l = NormGroupLayout { site: *site, shape: shape.clone(), legs, cols, leg_sel, mask_base: align32(cur) };
            let (at, gs) = l.build()?;
            let a = arm_st(LayerArm::Norm(*site), l.mask_base, shape.k(), at, gs, Vec::new(), &none)?;
            cur = mask_end(&a.st.zc.layout.homes, l.mask_base);
            norms.push(l);
        }
        let mut fixed = Vec::new();
        for (&(site, shape), fi) in sh.fixed.iter().zip(&inp.fixed) {
            let cols = shape.cols().into_iter().map(|c| Ok((c, map.slot(Slot::Fixed(site, c))?))).collect::<Result<Vec<_>, String>>()?;
            let l = FixedLayout { site, shape, n: fi.n, q_in: fi.q_in, u: fi.u, cols, mask_base: align32(cur) };
            let (at, gs) = l.build()?;
            let a = arm_st(LayerArm::Fixed(site), l.mask_base, shape.k(), at, gs, Vec::new(), &none)?;
            cur = mask_end(&a.st.zc.layout.homes, l.mask_base);
            fixed.push(l);
        }
        let home0 = align32(cur);
        let m0_homes: Vec<u64> = (0..casts.len() as u64).map(|i| home0 + 4 * i).collect();
        cur = mask_end(&m0_homes, home0);
        if cur > map.plan.mask_hi {
            return Err(format!("{NAME_LAYER_MAP}: masks end at {cur} > {}", map.plan.mask_hi));
        }
        let shift_tables = sh.shift_tags().into_iter().map(|(m, w)| Ok((m, w, map.slot(Slot::ShiftMult(m, w))?))).collect::<Result<Vec<_>, String>>()?;
        Ok(LayerBwdLayout { map, div, casts, norms, fixed, shift_tables, range_mult: inp.range_mult, m0_homes })
    }

    /// The inputs this layout was built on.
    pub fn inputs(&self) -> LayerInputs {
        let div = self.div.as_ref().map(|d| DivIn {
            e: d.e,
            p: d.p,
            d: match &d.d {
                DenomSrc::Public(v) => v.clone(),
                DenomSrc::Atom(_) => Arc::new(Vec::new()),
            },
        });
        LayerInputs {
            div,
            casts: self.casts.iter().map(|c| CastIn { w: c.w, grid: c.grid }).collect(),
            norms: self.norms.iter().map(|n| n.legs.iter().map(|l| LegIn { n: l.n.clone(), e_in: l.e_in, rnz: l.rnz, up: l.up, q_out: l.q_out }).collect()).collect(),
            fixed: self.fixed.iter().map(|f| FixedIn { n: f.n, q_in: f.q_in, u: f.u }).collect(),
            range_mult: self.range_mult,
        }
    }

    /// Rebuilt from its map and inputs it equals itself; every table and
    /// lookup well formed, each lookup on a table of its tag and width.
    pub fn check(&self) -> Result<(), String> {
        let again = Self::new(self.map.clone(), &self.inputs())?;
        if again != *self {
            return Err(format!("{NAME_LAYER_SHAPE}: layout off its map and inputs"));
        }
        let mut tabs = self.tables();
        tabs.push(self.range_table());
        for t in &tabs {
            t.check()?;
        }
        let mut lks: Vec<Lookup> = self.arms(&Skip::default())?.into_iter().flat_map(|a| a.lookups).collect();
        if let Some(d) = &self.div {
            lks.extend(d.lookups()?);
        }
        for l in &lks {
            l.check()?;
            if !tabs.iter().find(|t| t.tag == l.tag).is_some_and(|t| t.width() == l.parts.len()) {
                return Err(format!("{NAME_LAYER_SHAPE}: lookup {} without its table", l.name));
            }
        }
        Ok(())
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut o = LAYOUT_MAGIC.to_le_bytes().to_vec();
        put_u64(&mut o, u64::from(self.map.layer));
        put_u64(&mut o, u64::from(self.map.three_limb_mask));
        match &self.div {
            Some(d) => {
                put_u64(&mut o, 1);
                o.extend(d.encode());
            }
            None => put_u64(&mut o, 0),
        }
        put_u64(&mut o, self.casts.len() as u64);
        for c in &self.casts {
            c.encode_to(&mut o);
        }
        put_u64(&mut o, self.norms.len() as u64);
        for n in &self.norms {
            n.encode_to(&mut o);
        }
        put_u64(&mut o, self.fixed.len() as u64);
        for f in &self.fixed {
            f.encode_to(&mut o);
        }
        put_u64(&mut o, self.shift_tables.len() as u64);
        for (m, w, a) in &self.shift_tables {
            put_u64(&mut o, norm_shift_tag(m.norm(), *w));
            put_spec(&mut o, a);
        }
        put_spec(&mut o, &self.range_mult);
        put_u64(&mut o, self.m0_homes.len() as u64);
        for &h in &self.m0_homes {
            put_u64(&mut o, h);
        }
        o
    }

    /// Every zero-check arm after the division, in transcript order.
    pub fn arms(&self, skip: &Skip) -> Result<Vec<ArmSt>, String> {
        let mut v = Vec::new();
        for c in &self.casts {
            let (at, gs) = c.build()?;
            v.push(arm_st(LayerArm::Cast(c.site), c.mask_base, c.shape.k(), at, gs, c.lookups()?, skip)?);
        }
        for n in &self.norms {
            let (at, gs) = n.build()?;
            v.push(arm_st(LayerArm::Norm(n.site), n.mask_base, n.shape.k(), at, gs, n.lookups()?, skip)?);
        }
        for f in &self.fixed {
            let (at, gs) = f.build()?;
            v.push(arm_st(LayerArm::Fixed(f.site), f.mask_base, f.shape.k(), at, gs, f.lookups()?, skip)?);
        }
        Ok(v)
    }

    /// The tuple tables: `ShiftPair` and power per cast, `NormShift` per key.
    pub fn tables(&self) -> Vec<TableSpec> {
        let mut v = Vec::new();
        for c in &self.casts {
            v.extend(c.tables());
        }
        for (m, w, a) in &self.shift_tables {
            v.push(brn::norm_shift_table(m.norm(), *w, *a));
        }
        v
    }

    /// The composition's `Mr` (its multiplicities are not a Layer column).
    pub fn range_table(&self) -> TableSpec {
        TableSpec::range24(self.range_mult)
    }

    /// `(rounds, mask cells, frames)` of every arm.
    pub fn mask_census(&self) -> Result<(u64, u64, u64), String> {
        let lo = self.map.plan.mask_lo;
        let (mut rounds, mut end) = (0u64, lo);
        if let Some(d) = &self.div {
            let st = d.statement()?;
            rounds += st.k as u64;
            end = end.max(mask_end(&st.layout.homes, lo));
        }
        for a in self.arms(&Skip::default())? {
            rounds += a.st.zc.k as u64;
            end = end.max(mask_end(&a.st.zc.layout.homes, lo));
        }
        end = end.max(mask_end(&self.m0_homes, lo));
        let cells = end - lo;
        Ok((rounds, cells, cells.div_ceil(ROUND_FRAME)))
    }
}

// ------------------------------------------------------------------ wire

/// The Layer backward wire: 1 zero-check per arm, the O2 root, the `m_0` reads.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerBwdProof {
    pub div: Option<NonnegDivProof>,
    pub casts: Vec<ZcProof>,
    pub norms: Vec<ZcProof>,
    pub fixed: Vec<ZcProof>,
    pub o2_root: [u8; 32],
    pub m0_reads: Vec<E>,
}

impl LayerBwdProof {
    pub fn encode(&self) -> Vec<u8> {
        let mut o = WIRE_MAGIC.to_le_bytes().to_vec();
        match &self.div {
            Some(d) => {
                put_u64(&mut o, 1);
                o.extend(d.encode());
            }
            None => put_u64(&mut o, 0),
        }
        for v in [&self.casts, &self.norms, &self.fixed] {
            put_u64(&mut o, v.len() as u64);
            for z in v.iter() {
                o.extend(encode_zc(z));
            }
        }
        o.extend_from_slice(&self.o2_root);
        put_u64(&mut o, self.m0_reads.len() as u64);
        for e in &self.m0_reads {
            put_e(&mut o, e);
        }
        o
    }

    pub fn read(r: &mut Rd<'_>) -> Option<Self> {
        if r.u64()? != WIRE_MAGIC {
            return None;
        }
        let div = match r.u64()? {
            0 => None,
            1 => Some(NonnegDivProof::read(r)?),
            _ => return None,
        };
        let zcs = |r: &mut Rd<'_>| -> Option<Vec<ZcProof>> {
            let n = r.u64()?;
            if n > 64 {
                return None;
            }
            (0..n).map(|_| read_zc(r)).collect()
        };
        let (casts, norms, fixed) = (zcs(r)?, zcs(r)?, zcs(r)?);
        let o2_root: [u8; 32] = r.take(32)?.try_into().ok()?;
        let n = r.u64()?;
        if n > 64 {
            return None;
        }
        let m0_reads = r.es(n as usize)?;
        Some(LayerBwdProof { div, casts, norms, fixed, o2_root, m0_reads })
    }

    pub fn decode(b: &[u8]) -> Result<Self, Refused> {
        let mut r = Rd::new(b);
        match Self::read(&mut r) {
            Some(p) if r.done() => Ok(p),
            _ => Err(Refused { site: V4Site::Shape, why: NAME_LAYER_WIRE.to_string() }),
        }
    }
}

// -------------------------------------------------------------- LogUp*

/// The factored LogUp* of 1 cast site.
#[derive(Clone, Debug)]
pub struct StarSite {
    pub site: CastSite,
    pub k: usize,
    pub code: AtomSpec,
    pub y1: u64,
    pub rho1: Vec<E>,
    pub rho2: Vec<E>,
    pub b1: E,
    pub b2: E,
    /// The read's mask home on O1 and its weight.
    pub home: u64,
    pub kappa: E,
    /// `sum_c m_0(c) Y2(c) + kappa m = read`: the masked `m_0(code)` at `rho2`.
    pub m0: LinClaim<E>,
}

/// The layout of a cast read, fixed before committing the layer's O1 cells.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerCastReadSlot {
    pub cast_index: usize,
    pub y1: u64,
    pub home: u64,
    pub point_width: usize,
    /// Separate mask home of this consumer's tile multiplier evaluation.
    pub tile_home: Option<u64>,
    /// Index of the consumer in the canonical input list, if any.
    pub consumer: Option<usize>,
}

/// The first use of a cast occupies its existing slot. Later uses append one
/// disjoint O2 pair and O1 mask home per consumer. The input list is derived by
/// the composing verifier from its GEMM schedule, never from the proof wire.
pub fn layer_cast_read_slots(lay: &LayerBwdLayout, sites: &[CastSite]) -> Result<Vec<LayerCastReadSlot>, String> {
    let mut slots: Vec<_> = lay.casts.iter().zip(&lay.m0_homes).enumerate()
        .map(|(cast_index, (cast, &home))| LayerCastReadSlot {
            cast_index, y1: cast.y1, home, point_width: cast.shape.k(), tile_home: None, consumer: None,
        }).collect();
    let base_len = slots.len();
    if base_len != lay.casts.len() || sites.len() > 64 {
        return Err(format!("{NAME_STAR}: invalid cast read count"));
    }
    let home_end = lay.m0_homes.last().map_or(lay.map.plan.mask_lo, |h| h.saturating_add(4));
    let (o2_limit, _) = crate::skel::v4v::pad_slot(ORACLE_LAYER_CAST_Y, O2_LOG_N, 3)
        .ok_or_else(|| format!("{NAME_STAR}: cannot locate O2 padding"))?;
    for (index, site) in sites.iter().enumerate() {
        let cast_index = lay.casts.iter().position(|cast| cast.site == *site)
            .ok_or_else(|| format!("{NAME_STAR}: consumer {index} names a missing cast {site:?}"))?;
        if slots[cast_index].consumer.is_none() {
            slots[cast_index].consumer = Some(index);
            continue;
        }
        let y1 = lay.map.y1(slots.len());
        let home = home_end.saturating_add(4 * (slots.len() - base_len) as u64);
        if slots.len() == 64 || y1.saturating_add(O2_SITE_CELLS) > o2_limit || home.saturating_add(4) > lay.map.plan.mask_hi {
            return Err(format!("{NAME_STAR}: repeated cast locations exceed the layer capacity"));
        }
        slots.push(LayerCastReadSlot { y1, home, consumer: Some(index), ..slots[cast_index] });
    }
    if !sites.is_empty() {
        let base = home_end.saturating_add(4 * (slots.len() - base_len) as u64);
        if base.saturating_add(4 * sites.len() as u64) > lay.map.plan.mask_hi {
            return Err(format!("{NAME_STAR}: tile multiplier masks exceed the layer capacity"));
        }
        for slot in &mut slots {
            slot.tile_home = slot.consumer.map(|index| base + 4 * index as u64);
        }
    }
    Ok(slots)
}

/// Assign consumers to previously unused base reads without moving any
/// existing O1 or O2 slot. Their fresh tile homes start beyond the older
/// bridges' allocated homes.
pub fn append_layer_cast_reads(
    lay: &LayerBwdLayout, slots: &mut [LayerCastReadSlot], sites: &[CastSite],
    prefix: usize, tile_base: u64,
) -> Result<(), String> {
    let previous_end = slots.iter().flat_map(|slot| [Some(slot.home), slot.tile_home])
        .flatten().max().and_then(|last| last.checked_add(4))
        .ok_or_else(|| format!("{NAME_STAR}: missing existing mask homes"))?;
    if tile_base % 4 != 0 || tile_base < previous_end
        || tile_base.checked_add(4 * sites.len() as u64).is_none_or(|end| end > lay.map.plan.mask_hi)
    {
        return Err(format!("{NAME_STAR}: appended tile homes outside the available mask region"));
    }
    for (i, &site) in sites.iter().enumerate() {
        let slot = slots.iter_mut()
            .find(|slot| lay.casts[slot.cast_index].site == site && slot.consumer.is_none())
            .ok_or_else(|| format!("{NAME_STAR}: no unused base read for {site:?}"))?;
        slot.tile_home = Some(tile_base + 4 * i as u64);
        slot.consumer = Some(prefix + i);
    }
    Ok(())
}

/// An earlier, verified consumer's exact read off the corresponding cast.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerConsumerRead {
    pub site: CastSite,
    pub rho2: Vec<E>,
    pub kappa: E,
    pub value: E,
}

/// Validated read geometry and transcript inputs shared by the verifier and prover.
pub struct LayerCastReadSchedule<'a> {
    slots: Vec<LayerCastReadSlot>,
    consumers: &'a [LayerConsumerRead],
}

impl<'a> LayerCastReadSchedule<'a> {
    pub fn for_consumers(lay: &LayerBwdLayout, consumers: &'a [LayerConsumerRead]) -> Result<Self, String> {
        let sites: Vec<_> = consumers.iter().map(|c| c.site).collect();
        let slots = layer_cast_read_slots(lay, &sites)?;
        Self::with_compiled_slots(lay, consumers, slots)
    }

    /// A canonical set of slots already derived by the composing verifier.
    pub fn with_compiled_slots(
        lay: &LayerBwdLayout, consumers: &'a [LayerConsumerRead], slots: Vec<LayerCastReadSlot>,
    ) -> Result<Self, String> {
        let mut covered = vec![false; consumers.len()];
        for slot in &slots {
            if let Some(i) = slot.consumer {
                let c = consumers.get(i).ok_or_else(|| format!("{NAME_STAR}: consumer index"))?;
                if lay.casts.get(slot.cast_index).is_none_or(|cast| cast.site != c.site)
                    || c.rho2.len() != slot.point_width || c.kappa.is_zero() || covered[i]
                {
                    return Err(format!("{NAME_STAR}: consumer points or weights off the casts"));
                }
                covered[i] = true;
            }
        }
        if covered.iter().any(|&assigned| !assigned) {
            return Err(format!("{NAME_STAR}: incomplete compiled consumer schedule"));
        }
        Ok(Self { slots, consumers })
    }

    pub fn slots(&self) -> &[LayerCastReadSlot] {
        &self.slots
    }

    /// Absorb the full schedule before constructing or opening the O2 root.
    pub fn points<F: FsChain>(&self, ch: &mut F) -> Vec<Vec<E>> {
        let mut frame = Vec::new();
        put_u64(&mut frame, self.consumers.len() as u64);
        for read in self.consumers {
            put_u64(&mut frame, read.site.id());
            put_u64(&mut frame, read.rho2.len() as u64);
            for e in read.rho2.iter().chain([&read.kappa, &read.value]) {
                put_e(&mut frame, e);
            }
        }
        ch.absorb(STAR_CONSUMERS, &frame);
        self.slots.iter().map(|slot| match slot.consumer {
            Some(i) => self.consumers[i].rho2.clone(),
            None => challenges(ch, STAR_RHO2, slot.point_width),
        }).collect()
    }

    /// After the O2 root, draw weights for the unconsumed casts. For GEMM
    /// reads both producer and consumer must open the same masked value.
    pub fn kappas<F: FsChain>(&self, ch: &mut F) -> Vec<E> {
        self.slots.iter().map(|slot| match slot.consumer {
            Some(i) => self.consumers[i].kappa,
            None => E::challenge(ch, STAR_KAPPA),
        }).collect()
    }

    pub fn check_reads(&self, values: &[E]) -> Result<(), String> {
        if self.slots.len() != values.len() || self.slots.iter().zip(values).any(|(slot, value)| {
            slot.consumer.is_some_and(|i| self.consumers[i].value != *value)
        }) {
            return Err(format!("{NAME_STAR}: wire differs from the consumer's masked reads"));
        }
        Ok(())
    }
}

/// The masked `m_0` read of a site: its `Y2` cells and its home, canonical.
pub fn m0_claim(y1: u64, home: u64, kappa: E, value: E) -> Result<LinClaim<E>, Refused> {
    let mut terms = vec![home_term(ORACLE_LAYER_MAIN, home, kappa)?];
    for c in 0..=255u8 {
        let m = m0_of(c);
        if m == 0 {
            continue;
        }
        for i in 0..3 {
            terms.push(LinTerm { oracle: ORACLE_LAYER_CAST_Y, offset: y1 + 768 + i as u64 * 256 + u64::from(c), log_size: 0, point: Vec::new(), coef: fe(m) * basis(i) });
        }
    }
    Ok(LinClaim { terms, value }.canonical())
}

impl StarSite {
    pub fn y2(&self) -> u64 {
        self.y1 + 768
    }

    /// Code leaf at `zeta`: `(b1 eq(rho1,.) + b2 eq(rho2,.)) / (g - code~)`.
    pub fn code_leaf(&self, gamma: E, zeta: &[E]) -> Result<FtmLeaf, String> {
        if zeta.len() != self.k {
            return Err(format!("{NAME_STAR}: code point of {} coordinates for {}", zeta.len(), self.k));
        }
        let num = self.b1 * eq_pts(&self.rho1, zeta) + self.b2 * eq_pts(&self.rho2, zeta);
        let c = self.code;
        let t = LinTerm { oracle: c.oracle, offset: c.offset, log_size: c.log_size, point: zeta.to_vec(), coef: -E::one() };
        Ok(FtmLeaf { public: Public::Num(num), private_const: gamma, private_terms: vec![t] })
    }

    /// The `Y` leaf at `zeta`: `-(b1 Y1~ + b2 Y2~)(zeta) / (g - sum 2^j zeta_j)`.
    pub fn y_leaf(&self, gamma: E, zeta: &[E]) -> Result<FtmLeaf, String> {
        if zeta.len() != 8 {
            return Err(format!("{NAME_STAR}: Y point of {} coordinates", zeta.len()));
        }
        let den = zeta.iter().enumerate().fold(gamma, |a, (j, &z)| a - p2(j as u32) * z);
        let mut terms = Vec::new();
        for (base, b) in [(self.y1, self.b1), (self.y2(), self.b2)] {
            for i in 0..3 {
                terms.push(LinTerm { oracle: ORACLE_LAYER_CAST_Y, offset: base + i as u64 * 256, log_size: 8, point: zeta.to_vec(), coef: -(b * basis(i)) });
            }
        }
        Ok(FtmLeaf { public: Public::Den(den), private_const: E::zero(), private_terms: terms })
    }
}

// -------------------------------------------------------------- verifier

/// What the Layer backward arm hands to the composition.
#[derive(Clone, Debug)]
pub struct LayerOut {
    pub args: Vec<(LayerArm, ArgOut)>,
    pub stars: Vec<StarSite>,
    pub gamma_star: E,
    pub lu: LuChal,
    pub tables: Vec<TableSpec>,
    /// Claim terms, leaf atoms and table columns checked against the scope.
    pub scoped: usize,
}

impl LayerOut {
    /// Every closing (the zero-checks and the `m_0` reads).
    pub fn claims(&self) -> Vec<&LinClaim<E>> {
        let mut v: Vec<&LinClaim<E>> = Vec::new();
        for (_, a) in &self.args {
            v.push(&a.zc.sigma_claim);
            v.extend(&a.zc.atom_claims);
        }
        v.extend(self.stars.iter().map(|s| &s.m0));
        v
    }

    pub fn lookups(&self) -> Vec<&Lookup> {
        self.args.iter().flat_map(|a| &a.1.lookups).collect()
    }
}

fn open_refused(arm: LayerArm, what: &str, oracle: u32, scope: &[u32]) -> Refused {
    Refused { site: V4Site::Input, why: format!("{NAME_LAYER_OPEN}: {arm:?} {what} on oracle {oracle}, outside the scope {scope:?}") }
}

/// Every claim term, leaf atom, LogUp* cell and table column on `scope`.
fn check_scope(args: &[(LayerArm, ArgOut)], stars: &[StarSite], tables: &[TableSpec], scope: &[u32]) -> Result<usize, Refused> {
    let mut n = 0usize;
    let mut on = |arm: LayerArm, what: &str, o: u32| -> Result<(), Refused> {
        if !scope.contains(&o) {
            return Err(open_refused(arm, what, o, scope));
        }
        n += 1;
        Ok(())
    };
    for (arm, a) in args {
        for c in std::iter::once(&a.zc.sigma_claim).chain(&a.zc.atom_claims) {
            for t in &c.terms {
                on(*arm, "claim term", t.oracle)?;
            }
        }
        for l in &a.lookups {
            for p in &l.parts {
                for t in &p.terms {
                    match t {
                        Term::Atom(s, _) => on(*arm, "leaf atom", s.oracle)?,
                        Term::Scaled { col, .. } => on(*arm, "leaf atom", col.oracle)?,
                        Term::Public { .. } => {}
                    }
                }
            }
        }
    }
    for s in stars {
        let arm = LayerArm::Cast(s.site);
        on(arm, "LogUp* code", s.code.oracle)?;
        on(arm, "LogUp* Y", ORACLE_LAYER_CAST_Y)?;
        for t in &s.m0.terms {
            on(arm, "m_0 read", t.oracle)?;
        }
    }
    for t in tables {
        on(LayerArm::Div, "table", t.mult.oracle)?;
    }
    Ok(n)
}

/// The Layer backward verifier on the full Layer opening.
pub fn verify_layer_bwd<F: FsChain>(ch: &mut F, lay: &LayerBwdLayout, pf: &LayerBwdProof) -> Result<LayerOut, Refused> {
    verify_inner(ch, lay, pf, &LAYER_SCOPE, &Skip::default(), None, None)
}

/// The verifier with claims allowed only on `scope` (a subset of `{1, 2}`).
pub fn verify_layer_bwd_scoped<F: FsChain>(ch: &mut F, lay: &LayerBwdLayout, pf: &LayerBwdProof, scope: &[u32]) -> Result<LayerOut, Refused> {
    verify_inner(ch, lay, pf, scope, &Skip::default(), None, None)
}

/// The verifier with the consumer's `rho2` per cast (absorbed, not drawn).
pub fn verify_layer_bwd_at<F: FsChain>(ch: &mut F, lay: &LayerBwdLayout, pf: &LayerBwdProof, scope: &[u32], rho2: &[Vec<E>]) -> Result<LayerOut, Refused> {
    verify_inner(ch, lay, pf, scope, &Skip::default(), Some(rho2), None)
}

/// Verify cast reads at the composing verifier's GEMM consumer points.
/// The caller must open every emitted claim and check all LogUp* leaves.
pub fn verify_layer_bwd_for_consumers<F: FsChain>(
    ch: &mut F, lay: &LayerBwdLayout, pf: &LayerBwdProof, consumers: &[LayerConsumerRead],
) -> Result<LayerOut, Refused> {
    let schedule = LayerCastReadSchedule::for_consumers(lay, consumers).map_err(shape_refused)?;
    verify_layer_bwd_for_schedule(ch, lay, pf, &schedule)
}

pub fn verify_layer_bwd_for_schedule<F: FsChain>(
    ch: &mut F, lay: &LayerBwdLayout, pf: &LayerBwdProof, schedule: &LayerCastReadSchedule<'_>,
) -> Result<LayerOut, Refused> {
    schedule.check_reads(&pf.m0_reads).map_err(shape_refused)?;
    verify_inner(ch, lay, pf, &LAYER_SCOPE, &Skip::default(), None, Some(schedule))
}

/// The verifier of a mutant statement (test-support builds).
#[cfg(any(test, feature = "test-support"))]
pub fn verify_layer_bwd_mutant<F: FsChain>(ch: &mut F, lay: &LayerBwdLayout, pf: &LayerBwdProof, skip: &Skip, rho2: Option<&[Vec<E>]>) -> Result<LayerOut, Refused> {
    verify_inner(ch, lay, pf, &LAYER_SCOPE, skip, rho2, None)
}

/// `rho2` of every cast: the consumer's (absorbed) or drawn.
fn star_points<F: FsChain>(ch: &mut F, lay: &LayerBwdLayout, given: Option<&[Vec<E>]>) -> Vec<Vec<E>> {
    match given {
        Some(r) => {
            absorb_ext(ch, STAR_RHO2, &r.concat());
            r.to_vec()
        }
        None => lay.casts.iter().map(|c| challenges(ch, STAR_RHO2, c.shape.k())).collect(),
    }
}

fn rho2_ok(lay: &LayerBwdLayout, given: Option<&[Vec<E>]>) -> bool {
    given.is_none_or(|r| r.len() == lay.casts.len() && r.iter().zip(&lay.casts).all(|(p, c)| p.len() == c.shape.k()))
}

fn verify_inner<F: FsChain>(
    ch: &mut F, lay: &LayerBwdLayout, pf: &LayerBwdProof, scope: &[u32], skip: &Skip,
    given: Option<&[Vec<E>]>, schedule: Option<&LayerCastReadSchedule<'_>>,
) -> Result<LayerOut, Refused> {
    if let Some(&o) = scope.iter().find(|o| !LAYER_SCOPE.contains(o)) {
        return Err(Refused { site: V4Site::Input, why: format!("{NAME_LAYER_OPEN}: scope oracle {o}, only {LAYER_SCOPE:?} open here") });
    }
    lay.check().map_err(shape_refused)?;
    let arms = lay.arms(skip).map_err(shape_refused)?;
    let tables = lay.tables();
    let legacy_slots;
    let slots = if let Some(s) = schedule {
        s.slots()
    } else {
        legacy_slots = layer_cast_read_slots(lay, &[]).map_err(shape_refused)?;
        &legacy_slots
    };
    let counts = pf.div.is_some() == lay.div.is_some()
        && pf.casts.len() == lay.casts.len()
        && pf.norms.len() == lay.norms.len()
        && pf.fixed.len() == lay.fixed.len()
        && pf.m0_reads.len() == slots.len();
    if !counts {
        return Err(Refused { site: V4Site::Shape, why: format!("{NAME_LAYER_WIRE}: arm counts") });
    }
    if !rho2_ok(lay, given) {
        return Err(Refused { site: V4Site::Shape, why: format!("{NAME_STAR}: consumer points off the casts") });
    }
    ch.absorb(LAYER_STMT, &lay.encode());
    let mut args = Vec::with_capacity(arms.len() + 1);
    if let (Some(d), Some(p)) = (&lay.div, &pf.div) {
        args.push((LayerArm::Div, verify_nonneg_div(ch, d, p)?));
    }
    for (a, p) in arms.iter().zip(pf.casts.iter().chain(&pf.norms).chain(&pf.fixed)) {
        let mut zc = verify_bzc(ch, &a.st, p)?;
        rewrite(&mut zc, &a.virts).map_err(|why| Refused { site: V4Site::Input, why })?;
        args.push((a.arm, ArgOut { zc, lookups: a.lookups.clone() }));
    }
    let rho2 = match schedule {
        Some(s) => s.points(ch),
        None => star_points(ch, lay, given),
    };
    ch.absorb(STAR_O2_ROOT, &pf.o2_root);
    let kappas: Vec<E> = match schedule {
        Some(s) => s.kappas(ch),
        None => challenges(ch, STAR_KAPPA, slots.len()),
    };
    if kappas.iter().any(|k| k.is_zero()) {
        return Err(Refused { site: V4Site::Input, why: format!("{NAME_STAR}: zero m_0 mask weight") });
    }
    absorb_ext(ch, STAR_M0, &pf.m0_reads);
    let bs: Vec<(E, E)> = slots.iter().map(|_| (E::challenge(ch, STAR_B1), E::challenge(ch, STAR_B2))).collect();
    let gamma_star = E::challenge(ch, STAR_GAMMA);
    let first = usize::from(lay.div.is_some());
    let mut stars = Vec::with_capacity(slots.len());
    for (i, slot) in slots.iter().enumerate() {
        let c = &lay.casts[slot.cast_index];
        let code = c.need(LCol::Code).map_err(shape_refused)?;
        let rho1 = args[first + slot.cast_index].1.zc.point.clone();
        let (home, kappa) = (slot.home, kappas[i]);
        let m0 = m0_claim(slot.y1, home, kappa, pf.m0_reads[i])?;
        stars.push(StarSite { site: c.site, k: c.shape.k(), code, y1: slot.y1, rho1, rho2: rho2[i].clone(), b1: bs[i].0, b2: bs[i].1, home, kappa, m0 });
    }
    let lu = LuChal::squeeze(ch);
    let mut scoped_tables = tables.clone();
    scoped_tables.push(lay.range_table());
    let scoped = check_scope(&args, &stars, &scoped_tables, scope)?;
    Ok(LayerOut { args, stars, gamma_star, lu, tables, scoped })
}

// ---------------------------------------------------------------- prover

/// The honest Layer backward prover and its cell helpers (test-support builds).
#[cfg(any(test, feature = "test-support"))]
pub mod prover {
    use super::*;
    use crate::fasr_next::b1_k17::bzc::prover::prove_bzc;
    use crate::fasr_next::field::{canon, B, P};
    use crate::fasr_next::nonneg_div::leaf::check::SparseCells;
    use crate::fasr_next::nonneg_div::prover as dp;
    use crate::goldilocks::ext_coords;
    use crate::tv::deg5_zc::eq_table;
    use crate::tv::deg5_zc::prover::{home_value, ZcMasks};
    use crate::tv::SplitMix;

    /// The mask cells of the division, of every arm and of the `m_0` reads.
    #[derive(Clone, Debug)]
    pub struct LayerMasks {
        pub div: Option<ZcMasks>,
        pub arms: Vec<ZcMasks>,
        pub m0: Vec<[B; 4]>,
    }

    /// Forgery knobs: `shadow` feeds the virtual tables and `Y`; `y1_shift`
    /// `(i, a, b, t)` adds `t` to `Y1(a)` of cast `i` and takes it from
    /// `Y1(b)`; `m0_clear` sends the `m_0` reads without their masks.
    #[derive(Clone, Copy, Debug, Default)]
    pub struct Forge<'a> {
        pub shadow: Option<&'a SparseCells>,
        pub y1_shift: Option<(usize, u8, u8, E)>,
        pub m0_clear: bool,
    }

    /// A signed integer as a base cell.
    pub fn bf(v: i128) -> B {
        ext_coords(&fe(v))[0]
    }

    pub fn masks(lay: &LayerBwdLayout, skip: &Skip, seed: u64) -> Result<LayerMasks, String> {
        let div = lay.div.as_ref().map(|d| dp::masks(d, seed)).transpose()?;
        let mut r = SplitMix(seed ^ 0x9e37_79b9_7f4a_7c15);
        let mut arms = Vec::new();
        for a in lay.arms(skip)? {
            let plan = a.st.zc.resolve().map_err(|e| e.why)?;
            arms.push(ZcMasks::from_fn(&plan, a.st.zc.nf, || B::from(r.next_u64() % P))?);
        }
        let m0 = lay.m0_homes.iter().map(|_| [(); 4].map(|_| B::from(r.next_u64() % P))).collect();
        Ok(LayerMasks { div, arms, m0 })
    }

    /// Every mask cell of `m` at its layout cells.
    pub fn put_masks(lay: &LayerBwdLayout, skip: &Skip, m: &LayerMasks, cells: &mut SparseCells) -> Result<(), String> {
        let mut sts = Vec::new();
        if let (Some(d), Some(dm)) = (&lay.div, &m.div) {
            sts.push((d.statement()?, dm));
        }
        let arms = lay.arms(skip)?;
        if arms.len() != m.arms.len() {
            return Err(format!("{NAME_LAYER_SHAPE}: {} mask sets for {} arms", m.arms.len(), arms.len()));
        }
        sts.extend(arms.into_iter().map(|a| a.st.zc).zip(&m.arms));
        for (st, mk) in &sts {
            let l = &st.layout;
            for (b, &at) in mk.blocks.iter().zip(&l.blocks) {
                cells.put(l.oracle, at, b);
            }
            for (h, &at) in mk.homes.iter().zip(&l.homes) {
                cells.put(l.oracle, at, &h[..]);
            }
        }
        if m.m0.len() != lay.m0_homes.len() {
            return Err(format!("{NAME_LAYER_SHAPE}: {} m_0 homes for {} casts", m.m0.len(), lay.m0_homes.len()));
        }
        for (h, &at) in m.m0.iter().zip(&lay.m0_homes) {
            cells.put(ORACLE_LAYER_MAIN, at, &h[..]);
        }
        Ok(())
    }

    fn read(src: &SparseCells, a: &AtomSpec) -> Vec<B> {
        (0..1u64 << a.log_size).map(|i| src.get(a.oracle, a.offset + i)).collect()
    }

    fn push_value(t: PushTable, c: u64) -> i128 {
        match u8::try_from(c) {
            Ok(c) => t.value(c),
            Err(_) => i128::from(t == PushTable::La),
        }
    }

    /// The `2^k` cells of virtual atom `v` read from `src`.
    pub fn virt_table(v: &Virt, k: usize, src: &SparseCells) -> Vec<B> {
        (0..1usize << k)
            .map(|x| match v {
                Virt::Push { code, table, .. } => bf(push_value(*table, canon(src.get(code.oracle, code.offset + x as u64)))),
                Virt::Bcast { col, nj, rib } => {
                    let (nj, rib) = (*nj as usize, *rib as usize);
                    let c = ((x >> (nj + rib)) << nj) | (x & ((1 << nj) - 1));
                    src.get(col.oracle, col.offset + c as u64)
                }
                Virt::Lin(ts) => ts.iter().fold(B::zero(), |acc, (a, c)| acc + bf(*c) * src.get(a.oracle, a.offset + a.cell_of(k, x) as u64)),
            })
            .collect()
    }

    /// The zero-check columns of `a` in atom order (virtual ones from `vsrc`).
    pub fn arm_cols(a: &ArmSt, cells: &SparseCells, vsrc: &SparseCells) -> Vec<Vec<B>> {
        let k = a.st.zc.k;
        let specs = a.st.zc.layout.atom_specs(k);
        specs
            .iter()
            .enumerate()
            .map(|(i, s)| match a.virts.iter().find(|v| v.0 == i) {
                Some((_, v)) => virt_table(v, k, vsrc),
                None => read(cells, s),
            })
            .collect()
    }

    fn y_table(src: &SparseCells, code: &AtomSpec, rho: &[E]) -> Result<Vec<E>, String> {
        let mut y = vec![E::zero(); 256];
        for (x, w) in eq_table(rho).into_iter().enumerate() {
            let c = canon(src.get(code.oracle, code.offset + x as u64));
            let c = usize::try_from(c).ok().filter(|&c| c < 256).ok_or_else(|| format!("{NAME_STAR}: code {c} at {x}"))?;
            y[c] += w;
        }
        Ok(y)
    }

    fn put_y(o2: &mut SparseCells, base: u64, y: &[E]) {
        for (c, v) in y.iter().enumerate() {
            for (i, &b) in ext_coords(v).iter().enumerate() {
                o2.put(ORACLE_LAYER_CAST_Y, base + i as u64 * 256 + c as u64, &[b]);
            }
        }
    }

    /// The prover in the verifier's event order: the wire and the O2 cells.
    /// `rho2` is the consumer's points, else drawn.
    pub fn prove<F: FsChain + Clone>(
        ch: &mut F,
        lay: &LayerBwdLayout,
        skip: &Skip,
        cells: &SparseCells,
        forge: &Forge<'_>,
        m: &LayerMasks,
        rho2: Option<&[Vec<E>]>,
    ) -> Result<(LayerBwdProof, SparseCells), String> {
        prove_inner(ch, lay, skip, cells, forge, m, rho2, None)
    }

    /// Honest CPU producer for a layer with exact earlier consumer reads.
    pub fn prove_for_consumers<F: FsChain + Clone>(
        ch: &mut F,
        lay: &LayerBwdLayout,
        cells: &SparseCells,
        m: &LayerMasks,
        consumers: &[LayerConsumerRead],
    ) -> Result<(LayerBwdProof, SparseCells), String> {
        let schedule = LayerCastReadSchedule::for_consumers(lay, consumers)?;
        prove_inner(ch, lay, &Skip::default(), cells, &Forge::default(), m, None, Some(&schedule))
    }

    fn prove_inner<F: FsChain + Clone>(
        ch: &mut F,
        lay: &LayerBwdLayout,
        skip: &Skip,
        cells: &SparseCells,
        forge: &Forge<'_>,
        m: &LayerMasks,
        rho2: Option<&[Vec<E>]>,
        schedule: Option<&LayerCastReadSchedule<'_>>,
    ) -> Result<(LayerBwdProof, SparseCells), String> {
        let arms = lay.arms(skip)?;
        let legacy_slots;
        let slots = if let Some(s) = schedule {
            s.slots()
        } else {
            legacy_slots = layer_cast_read_slots(lay, &[])?;
            &legacy_slots
        };
        if arms.len() != m.arms.len() || m.m0.len() != slots.len() {
            return Err(format!("{NAME_LAYER_SHAPE}: {} mask sets for {} arms", m.arms.len(), arms.len()));
        }
        if !rho2_ok(lay, rho2) {
            return Err(format!("{NAME_STAR}: consumer points off the casts"));
        }
        let vsrc = forge.shadow.unwrap_or(cells);
        ch.absorb(LAYER_STMT, &lay.encode());
        let div = match (&lay.div, &m.div) {
            (Some(d), Some(dm)) => {
                let w = dp::DivWitness { cols: d.atoms()?.into_iter().map(|a| (a, read(cells, &a))).collect() };
                Some(dp::prove(ch, d, &w, dm)?)
            }
            (None, None) => None,
            _ => return Err(format!("{NAME_LAYER_SHAPE}: division masks")),
        };
        let (mut zcs, mut rho1) = (Vec::new(), Vec::new());
        for (a, am) in arms.iter().zip(&m.arms) {
            let cols = arm_cols(a, cells, vsrc);
            let mut probe = ch.clone();
            let pf = prove_bzc(ch, &a.st, &cols, am)?;
            if let LayerArm::Cast(_) = a.arm {
                rho1.push(verify_bzc(&mut probe, &a.st, &pf).map_err(|r| r.why)?.point);
            }
            zcs.push(pf);
        }
        let nc = lay.casts.len();
        let rho2 = match schedule {
            Some(s) => s.points(ch),
            None => star_points(ch, lay, rho2),
        };
        let mut o2 = SparseCells::default();
        let mut m0_reads = Vec::with_capacity(slots.len());
        for (i, slot) in slots.iter().enumerate() {
            let c = &lay.casts[slot.cast_index];
            let code = c.need(LCol::Code)?;
            let mut y1 = y_table(vsrc, &code, &rho1[slot.cast_index])?;
            let y2 = y_table(vsrc, &code, &rho2[i])?;
            if let Some((j, a, b, t)) = forge.y1_shift {
                if j == i {
                    y1[usize::from(a)] += t;
                    y1[usize::from(b)] -= t;
                }
            }
            put_y(&mut o2, slot.y1, &y1);
            put_y(&mut o2, slot.y1 + 768, &y2);
            m0_reads.push((0..=255u8).fold(E::zero(), |acc, x| acc + fe(m0_of(x)) * y2[usize::from(x)]));
        }
        let o2_root = o2.root();
        ch.absorb(STAR_O2_ROOT, &o2_root);
        let kappas: Vec<E> = match schedule {
            Some(s) => s.kappas(ch),
            None => challenges(ch, STAR_KAPPA, slots.len()),
        };
        if !forge.m0_clear {
            for ((v, &k), h) in m0_reads.iter_mut().zip(&kappas).zip(&m.m0) {
                *v += k * home_value(h);
            }
        }
        if let Some(s) = schedule {
            s.check_reads(&m0_reads)?;
        }
        absorb_ext(ch, STAR_M0, &m0_reads);
        for _ in slots {
            let _: (E, E) = (E::challenge(ch, STAR_B1), E::challenge(ch, STAR_B2));
        }
        let _: E = E::challenge(ch, STAR_GAMMA);
        let _ = LuChal::squeeze(ch);
        let (casts, rest) = zcs.split_at(nc);
        let (norms, fixed) = rest.split_at(lay.norms.len());
        Ok((LayerBwdProof { div, casts: casts.to_vec(), norms: norms.to_vec(), fixed: fixed.to_vec(), o2_root, m0_reads }, o2))
    }
}

#[cfg(test)]
mod tests {
    use super::prover::*;
    use super::*;
    use crate::fasr_next::b1_k17::bzc::prover::violations;
    use crate::fasr_next::b1_k17::reference as kr;
    use crate::fasr_next::b1_k17::CastShape;
    use crate::fasr_next::field::{canon, B};
    use crate::fasr_next::fs::Blake3Chain;
    use crate::fasr_next::msc::{check_forms_in, eval_term, OpeningKind};
    use crate::tv::f8_contract::ORACLE_LAYER_MASK;
    use crate::fasr_next::nonneg_div::leaf::check::{balance, multiplicities, put_multiplicities, SparseCells};
    use crate::fasr_next::nonneg_div::leaf::TAG_RANGE24;
    use crate::fasr_next::nonneg_div::prover as dp;
    use crate::fasr_next::nonneg_div::DenomForm;
    use crate::goldilocks::lift;
    use crate::tv::deg5_zc::eq_table;
    use crate::tv::deg5_zc::prover::{check_closings, home_value, NAME_ZC_CLOSE};
    use ark_ff::Field;

    const ROOT: Tag = Tag::new(b"tv/b3/layer_test_root");
    const T_END: Tag = Tag::new(b"tv/b3/layer_test_end");
    const TOY_INPUTS: u64 = 1 << 12;
    const TOY_MR: u64 = 1 << 24;
    const C1_G0: i64 = -2;
    const C2_G: i64 = -20;
    const RES1_OFF: i64 = 3;

    fn put(cells: &mut SparseCells, a: AtomSpec, v: &[i128]) {
        cells.put_spec(&a, &v.iter().map(|&x| bf(x)).collect::<Vec<B>>());
    }

    fn set(cells: &mut SparseCells, a: AtomSpec, i: usize, v: i128) {
        cells.put(a.oracle, a.offset + i as u64, &[bf(v)]);
    }

    fn cell(cells: &SparseCells, a: AtomSpec, i: usize) -> u64 {
        canon(cells.get(a.oracle, a.offset + i as u64))
    }

    fn chain(cells: &SparseCells) -> Blake3Chain {
        let mut ch = Blake3Chain::new(b"tv-b3-layer-test", 7, E::FIELD_ID, &[0u8; 32]);
        ch.absorb(ROOT, &cells.root());
        ch
    }

    fn holds(src: &SparseCells, c: &LinClaim<E>) -> bool {
        c.terms.iter().try_fold(E::zero(), |a, t| eval_term(src, t).map(|v| a + v)) == Some(c.value)
    }

    fn bi(c: NCol) -> usize {
        BLOCK16.iter().position(|&y| y == c).unwrap_or(usize::MAX)
    }

    fn rne(n: i128, sh: i64) -> i128 {
        if sh <= 0 {
            return n;
        }
        let s = 1i128 << sh;
        let (q, r) = (n.div_euclid(s), n.rem_euclid(s));
        if 2 * r > s || (2 * r == s && q.rem_euclid(2) == 1) { q + 1 } else { q }
    }

    // ------------------------------------------------------- references

    fn cast_cells(l: &LayerCastLayout, w: &[i128], g: &[i64], cells: &mut SparseCells) -> Result<kr::CastPlan, String> {
        let s = l.shape;
        let ks = CastShape { n_c: s.n_c, bk: s.bk + s.rbits - s.fl_bits, rbits: s.fl_bits, limbs: s.limbs };
        let p = kr::plan(ks, w, g)?;
        let m24 = (1i128 << 24) - 1;
        let col = |c: LCol| l.need(c);
        let (el, tl) = (&p.elems, &p.tiles);
        put(cells, col(LCol::Code)?, &el.iter().map(|e| i128::from(e.c)).collect::<Vec<_>>());
        put(cells, col(LCol::Oh)?, &el.iter().map(|e| e.oh).collect::<Vec<_>>());
        match s.limbs {
            Limbs::One => {
                put(cells, col(LCol::LTop)?, &el.iter().map(|e| e.l).collect::<Vec<_>>());
                put(cells, col(LCol::HTop)?, &el.iter().map(|e| e.h).collect::<Vec<_>>());
            }
            Limbs::Two => {
                let neg: Vec<bool> = (0..el.len()).map(|x| tl[p.tile_of(x)].ineg == 1).collect();
                put(cells, col(LCol::LLo)?, &el.iter().zip(&neg).map(|(e, &n)| if n { e.l } else { e.l & m24 }).collect::<Vec<_>>());
                put(cells, col(LCol::LTop)?, &el.iter().zip(&neg).map(|(e, &n)| if n { e.w + (1 << 23) } else { e.l >> 24 }).collect::<Vec<_>>());
                put(cells, col(LCol::HLo)?, &el.iter().map(|e| e.h & m24).collect::<Vec<_>>());
                put(cells, col(LCol::HTop)?, &el.iter().map(|e| e.h >> 24).collect::<Vec<_>>());
            }
        }
        let two = s.limbs == Limbs::Two;
        let tcol = |f: fn(&kr::Tile) -> i128| tl.iter().map(f).collect::<Vec<i128>>();
        let tiles = [
            (LCol::Sig, tcol(|t| t.sig)),
            (LCol::Vb, tcol(|t| t.v_b)),
            (LCol::Tb, tcol(|t| t.t_b)),
            (LCol::Sw, tcol(|t| t.s_w)),
            (LCol::Eb, tcol(|t| t.e_b)),
            (LCol::Nz, tcol(|t| t.nz)),
            (LCol::TileMul, tcol(|t| t.tile_mul)),
            (LCol::Rmo, tcol(|t| t.rmo)),
            (LCol::Af, tcol(|t| t.af)),
            (LCol::Am, tcol(|t| t.am)),
            (LCol::De, tcol(|t| t.de)),
            (LCol::LbEn, tcol(|t| t.lb_en)),
            (LCol::AbsVb, tcol(|t| t.abs_vb)),
            (LCol::Fs, tcol(|t| t.fs)),
        ];
        for (c, v) in tiles {
            put(cells, col(c)?, &v);
        }
        let l0 = tcol(|t| t.l0);
        put(cells, col(LCol::L0)?, &l0.iter().map(|&v| if two { v & m24 } else { v }).collect::<Vec<_>>());
        if two {
            put(cells, col(LCol::L1)?, &l0.iter().map(|&v| v >> 24).collect::<Vec<_>>());
            put(cells, col(LCol::Ineg)?, &tcol(|t| t.ineg));
        }
        let inv: Vec<B> = tl.iter().map(|t| bf(t.abs_vb).inverse().unwrap_or_else(B::zero)).collect();
        cells.put_spec(&col(LCol::InvVb)?, &inv);
        put(cells, col(LCol::EFloor)?, &p.rows.iter().map(|r| r.e_floor).collect::<Vec<_>>());
        put(cells, col(LCol::RowNz)?, &p.rows.iter().map(|r| r.row_nz).collect::<Vec<_>>());
        Ok(p)
    }

    #[derive(Clone, Debug)]
    struct LegData {
        n: Vec<i128>,
        e: Vec<i64>,
        rnz: Vec<i128>,
        up: Option<Vec<i128>>,
    }

    #[derive(Clone, Debug, Default)]
    struct LegW {
        q: Vec<i128>,
        rv: Vec<i128>,
        sv: Vec<i128>,
        qlsb: Vec<i128>,
        meta: Vec<[i128; 8]>,
        trow: Vec<i128>,
        tco: Vec<i128>,
    }

    #[derive(Clone, Debug, Default)]
    struct NormW {
        legs: Vec<LegW>,
        blk: Vec<[i128; 16]>,
        es: Vec<i128>,
        sel: Vec<Vec<i128>>,
        any: i128,
        e_max: i128,
    }

    /// The honest group: `e_raw` per block, the floor lift, the tight pick.
    fn norm_ref(gs: &GroupShape, d: &[LegData]) -> Result<NormW, String> {
        let (nb, rib, nj) = (gs.nb as usize, gs.rib as usize, gs.nj as usize);
        let k = nb + rib + nj;
        let (n, nblk) = (1usize << k, 1usize << nb);
        let mrow = |m: usize, x: usize| x >> (k - gs.meta_bits(m) as usize);
        let blk_of = |m: usize, r: usize| if gs.legs[m].block_meta { r } else { r >> rib };
        let elems = |b: usize| (b << (rib + nj))..((b + 1) << (rib + nj));
        let key = |m: usize, r: usize, e: i64| -> Option<(i64, [i128; 6])> {
            let mode = gs.legs[m].mode;
            if d[m].rnz[r] == 0 {
                return brn::norm_shift_row(mode.norm(), gs.w_q, brn::SH_SENTINEL).map(|row| (brn::SH_SENTINEL, row));
            }
            let sh = e - d[m].e[r];
            if sh < mode.sh_min() {
                return None;
            }
            brn::norm_shift_row(mode.norm(), gs.w_q, sh.min(63)).map(|row| (sh, row))
        };
        let q_at = |m: usize, x: usize, sh: i64, row: &[i128; 6]| if row[5] == 1 { 0 } else { rne(d[m].n[x], sh) };
        let fits = |b: usize, e: i64| (0..d.len()).all(|m| elems(b).all(|x| key(m, mrow(m, x), e).is_some_and(|(sh, row)| q_at(m, x, sh, &row).abs() <= row[3])));
        let active = |b: usize| -> Vec<(usize, usize)> {
            let mut v = Vec::new();
            for m in 0..d.len() {
                for r in 0..1usize << gs.meta_bits(m) {
                    if blk_of(m, r) == b && d[m].rnz[r] == 1 {
                        v.push((m, r));
                    }
                }
            }
            v
        };
        for m in 0..d.len() {
            if let Some(x) = (0..n).find(|&x| d[m].rnz[mrow(m, x)] == 0 && d[m].n[x] != 0) {
                return Err(format!("leg {m} element {x}: N on an inactive row"));
            }
        }
        let mut e_raw = vec![None; nblk];
        for (b, er) in e_raw.iter_mut().enumerate() {
            let Some(lo) = active(b).iter().map(|&(m, r)| d[m].e[r] + gs.legs[m].mode.sh_min()).max() else {
                continue;
            };
            *er = Some((lo..lo + 256).find(|&e| fits(b, e)).ok_or_else(|| format!("block {b}: no exponent"))?);
        }
        let e_max = e_raw.iter().flatten().max().copied();
        let span = brn::FLOOR_SPAN;
        let e_blk: Vec<i64> = e_raw.iter().map(|e| e.map_or(0, |e| e.max(e_max.unwrap_or(0) - span))).collect();
        let mut legs = Vec::new();
        for m in 0..d.len() {
            let nm = 1usize << gs.meta_bits(m);
            let mut w = LegW { q: vec![0; n], rv: vec![0; n], sv: vec![0; n], qlsb: vec![0; n], meta: vec![[0; 8]; nm], trow: vec![0; 1 << (nb + rib)], tco: vec![0; 1 << (nb + nj)] };
            let mut shs = vec![0i64; nm];
            for r in 0..nm {
                let (sh, row) = key(m, r, e_blk[blk_of(m, r)]).ok_or_else(|| format!("leg {m} row {r}: no key"))?;
                shs[r] = sh;
                let far = sh >= 64;
                w.meta[r] = [row[0], i128::from(far), if far { i128::from(sh - 64) } else { 0 }, row[1], row[2], row[3], row[4], row[5]];
            }
            for x in 0..n {
                let r = mrow(m, x);
                let [_, _, _, s, s_half, qcap, is0, izr] = w.meta[r];
                let q = if izr == 1 { 0 } else { rne(d[m].n[x], shs[r]) };
                if q.abs() > qcap {
                    return Err(format!("leg {m} element {x}: |q| {q} above {qcap}"));
                }
                let qlsb = q.rem_euclid(2);
                let rv = if izr == 1 { 0 } else { d[m].n[x] - q * s + s_half - qlsb * (1 - is0) };
                let sv = s + is0 - 2 * qlsb - rv;
                if rv < 0 || sv < 0 {
                    return Err(format!("leg {m} element {x}: r {rv} s {sv}"));
                }
                (w.q[x], w.qlsb[x], w.rv[x], w.sv[x]) = (q, qlsb, rv, sv);
            }
            legs.push(w);
        }
        let mut out = NormW { legs, blk: vec![[0; 16]; nblk], es: vec![0; nblk], sel: vec![vec![0; nblk]; d.len()], any: i128::from(e_max.is_some()), e_max: e_max.map_or(0, i128::from) };
        let half = 1i128 << (gs.w_q - 1);
        let bmo = (0..nblk).find(|&b| e_raw[b] == Some(e_blk[b]) && e_max == Some(e_blk[b]));
        let trow_at = |m: usize, r: usize| if gs.legs[m].block_meta { r << rib } else { r };
        for b in 0..nblk {
            let Some(er) = e_raw[b] else {
                continue;
            };
            let eb = e_blk[b];
            let act = active(b);
            let mut v = [0i128; 16];
            v[bi(NCol::BlkNz)] = 1;
            v[bi(NCol::EBlk)] = i128::from(eb);
            v[bi(NCol::Xfl)] = i128::from(eb > er);
            v[bi(NCol::Bmo)] = i128::from(bmo == Some(b));
            v[bi(NCol::Fl)] = i128::from(eb - e_max.unwrap_or(0) + span);
            if eb > er {
                let (m, r) = act.iter().copied().find(|&(m, r)| out.legs[m].meta[r][7] == 1).unwrap_or(act[0]);
                out.legs[m].trow[trow_at(m, r)] = 1;
                out.sel[m][b] = 1;
            } else if let Some(&(m, r)) = act.iter().find(|&&(m, r)| eb - d[m].e[r] == gs.legs[m].mode.sh_min()) {
                v[bi(NCol::Tis0)] = 1;
                out.legs[m].trow[trow_at(m, r)] = 1;
                out.sel[m][b] = 1;
            } else {
                let mut found = None;
                'pick: for m in (0..d.len()).filter(|&m| gs.legs[m].tco) {
                    for x in elems(b).filter(|&x| d[m].rnz[mrow(m, x)] == 1) {
                        let lw = &out.legs[m];
                        let (q, rv, s, shh) = (lw.q[x], lw.rv[x], lw.meta[mrow(m, x)][3], lw.meta[mrow(m, x)][4]);
                        let rem = if q < 0 { shh - rv } else { rv - shh };
                        if q.abs() > half || (q.abs() == half && 4 * rem > s) {
                            found = Some((m, x, q, rv, s, shh, rem));
                            break 'pick;
                        }
                    }
                }
                let (m, x, q, rv, s, shh, rem) = found.ok_or_else(|| format!("block {b}: no tight element"))?;
                let edge = i128::from(q.abs() == half);
                for (c, val) in [
                    (NCol::C2En, 1),
                    (NCol::TQ, q),
                    (NCol::TRv, rv),
                    (NCol::TS, s),
                    (NCol::TSh, shh),
                    (NCol::Tsig, i128::from(q < 0)),
                    (NCol::AbsQ, q.abs()),
                    (NCol::Edge, edge),
                    (NCol::TSlack, (1 - edge) * (q.abs() - half - 1)),
                    (NCol::Rem, rem),
                ] {
                    v[bi(c)] = val;
                }
                out.es[b] = edge * (4 * rem - s - 1);
                out.legs[m].trow[x >> nj] = 1;
                out.legs[m].tco[((x >> (rib + nj)) << nj) | (x & ((1 << nj) - 1))] = 1;
                out.sel[m][b] = 1;
            }
            out.blk[b] = v;
        }
        Ok(out)
    }

    fn limbs_of(v: &[i128], i: usize, last: bool) -> Vec<i128> {
        v.iter().map(|&x| if last { x >> (24 * i) } else { (x >> (24 * i)) & ((1 << 24) - 1) }).collect()
    }

    fn norm_cells(l: &NormGroupLayout, d: &[LegData], cells: &mut SparseCells) -> Result<NormW, String> {
        let gs = &l.shape;
        let w = norm_ref(gs, d)?;
        let n = 1usize << gs.k();
        for (m, (lg, lw)) in l.legs.iter().zip(&w.legs).enumerate() {
            let ls = gs.legs[m];
            let c = |x: NCol| col_of(&lg.cols, x);
            if ls.own_q {
                put(cells, c(NCol::Q)?, &lw.q);
            }
            put(cells, c(NCol::QLsb)?, &lw.qlsb);
            let rc = ls.mode.r_cols();
            for (i, &col) in rc.iter().enumerate() {
                put(cells, c(col)?, &limbs_of(&lw.rv, i, i + 1 == rc.len()));
            }
            for (i, &col) in ls.mode.s_cols().iter().enumerate() {
                put(cells, c(col)?, &limbs_of(&lw.sv, i, false));
            }
            if let Some(up) = &d[m].up {
                put(cells, c(NCol::ULo)?, &up.iter().map(|&u| (u + (1i128 << UP_BIAS_LOG)).rem_euclid(1 << UP_STEP_LOG)).collect::<Vec<_>>());
            }
            for (j, &col) in NORM_META.iter().enumerate() {
                put(cells, c(col)?, &lw.meta.iter().map(|r| r[j]).collect::<Vec<_>>());
            }
            put(cells, c(NCol::TRow)?, &lw.trow);
            if ls.tco {
                put(cells, c(NCol::Tco)?, &lw.tco);
            }
            if let Some(qo) = lg.q_out {
                put(cells, qo, &(0..n).map(|x| w.legs.iter().map(|v| v.q[x]).sum()).collect::<Vec<i128>>());
            }
        }
        for (j, &col) in BLOCK16.iter().enumerate() {
            put(cells, l.need(col)?, &w.blk.iter().map(|v| v[j]).collect::<Vec<_>>());
        }
        let ne = gs.es_limbs();
        for (i, &col) in ES[..ne].iter().enumerate() {
            put(cells, l.need(col)?, &limbs_of(&w.es, i, i + 1 == ne));
        }
        put(cells, l.need(NCol::Any)?, &[w.any]);
        put(cells, l.need(NCol::EMax)?, &[w.e_max]);
        for (m, a) in l.leg_sel.iter().enumerate() {
            put(cells, *a, &w.sel[m]);
        }
        Ok(w)
    }

    fn fixed_cells(l: &FixedLayout, n: &[i128], u: &[i128], cells: &mut SparseCells) -> Result<(), String> {
        let k = l.shape.k();
        let (sha, qcap) = l.shape.step_a();
        let sh = i64::from(sha);
        let rows = 1usize << k;
        let mut a: Vec<[i128; 5]> = Vec::with_capacity(rows);
        for &nx in &n[..rows] {
            let q = rne(nx, sh);
            if q.abs() > i128::from(qcap) {
                return Err(format!("step A: |q| {q} above {qcap}"));
            }
            let ql = q.rem_euclid(2);
            let r = nx - q * (1 << sh) + (1 << (sh - 1)) - ql;
            let s = (1i128 << sh) - 2 * ql - r;
            if r < 0 || s < 0 {
                return Err(format!("step A: r {r} s {s}"));
            }
            a.push([q, ql, r, i128::from(r == 1 << 24), i128::from(s == 1 << 24)]);
        }
        for (j, c) in [FCol::AQ, FCol::AQLsb, FCol::ARLo, FCol::AROne, FCol::ASOne].into_iter().enumerate() {
            if let Ok(at) = l.need(c) {
                put(cells, at, &a.iter().map(|v| v[j]).collect::<Vec<_>>());
            }
        }
        if let (FixedShape::Vjp { op_frac, .. }, Some(ua)) = (l.shape, l.u) {
            let f = i64::from(op_frac);
            let qcc = 1i128 << (48 - op_frac);
            let m24 = (1i128 << 24) - 1;
            let mut b: Vec<[i128; 5]> = Vec::with_capacity(rows);
            for (x, av) in a.iter().enumerate() {
                let v = u[ua.cell_of(k, x)] * av[0];
                let bq = rne(v, f);
                let bl = bq.rem_euclid(2);
                let br = v - bq * (1 << f) + (1 << (f - 1)) - bl;
                let (qh, qt) = ((bq + qcc - bl) / 2, (qcc - bl - bq) / 2);
                if br < 0 || qh < 0 || qt < 0 || qh >> 48 != 0 || qt >> 48 != 0 {
                    return Err(format!("step B: row {x}"));
                }
                b.push([bq, bl, br, qh & m24, qt & m24]);
            }
            for (j, c) in [FCol::BQ, FCol::BQLsb, FCol::BRLo, FCol::BHLo, FCol::BKLo].into_iter().enumerate() {
                put(cells, l.need(c)?, &b.iter().map(|v| v[j]).collect::<Vec<_>>());
            }
        }
        Ok(())
    }

    // --------------------------------------------------------------- toy

    /// Inputs at `[0, 2^12)`, `Mr` at `[2^24, 2^25)`, the masks above both.
    fn toy_plan() -> MapPlan {
        let taken = vec![(0, TOY_INPUTS), (TOY_MR, 2 * TOY_MR)];
        MapPlan { taken, baseline: TOY_INPUTS, data_cap: 2 * TOY_MR, norm_meta: None, cast_row_meta: None, floor_l: None, o2_base: 0, mask_lo: 2 * TOY_MR, mask_hi: 2 * TOY_MR + (1 << 17) }
    }

    /// 1L and 2L casts, a 2-leg group (L2 + Res1), `N1b`, a VJP at `op_frac`.
    fn toy_shapes(op_frac: u32) -> LayerShapes {
        let c1 = LayerCastShape { n_c: 2, bk: 1, rbits: 2, fl_bits: 2, limbs: Limbs::One };
        let c2 = LayerCastShape { n_c: 2, bk: 1, rbits: 2, fl_bits: 1, limbs: Limbs::Two };
        let l2 = LegShape { mode: LegMode::L2, block_meta: false, tco: true, own_q: true, up: false };
        let res1 = LegShape { mode: LegMode::Res1, block_meta: true, tco: false, own_q: false, up: false };
        let g2 = GroupShape { nb: 2, rib: 2, nj: 2, w_q: 6, legs: vec![l2, res1] };
        let g1 = GroupShape { nb: 1, rib: 1, nj: 2, w_q: 6, legs: vec![LegShape { block_meta: true, up: true, ..l2 }] };
        LayerShapes {
            div: Some(DivShape { k: 4, row_bits: 2, d_top: 9, form: DenomForm::Public }),
            casts: vec![(CastSite::L1, c1, true), (CastSite::L3, c2, false)],
            norms: vec![(NormSite::N4N5, g2), (NormSite::N1b, g1)],
            fixed: vec![(FixedSite::Vjp4, FixedShape::Vjp { k: 2, op_frac })],
        }
    }

    #[derive(Clone, Debug)]
    struct ToyData {
        div_e: Vec<u64>,
        c1_w: Vec<i128>,
        c1_g: Vec<i128>,
        c2_w: Vec<i128>,
        g2_n0: Vec<i128>,
        g2_e0: Vec<i64>,
        g2_r0: Vec<i128>,
        g2_d: Vec<i128>,
        g2_e1: Vec<i64>,
        g2_r1: Vec<i128>,
        g1_gh: Vec<i128>,
        g1_up: Vec<i128>,
        g1_e: Vec<i64>,
        vjp_n: Vec<i128>,
        vjp_u: Vec<i128>,
    }

    /// Group `G2`: b0 Case 2 at `e_max`, b1 lifted with a flushed row and a
    /// far `Res1` block, b2 Case 1 on `Res1` at `sh = 1`, b3 inactive.
    fn toy_data() -> ToyData {
        let z = [0i128; 4];
        let c1_w = [[700, -300, 5, 0], z, [9000, 100, -50, 3], [40, -20, 7, 0], [1, 2, -1, 0], [30000, -12000, 5, 8], z, z].concat();
        let c2_w = [[1 << 30, -5, 3, 0], [1000, 0, 0, 0], [3, 1, 0, 0], z, [1, 0, -1, 0], [2, 1, 0, 0], z, [1, 1, 1, 1]].concat();
        let g2_n0 = [
            [1000, -200, 33, 0],
            [-500, 10, 0, 7],
            [300, 300, -300, 1],
            z,
            [100, -7, 3, 0],
            [-90, 0, 0, 1],
            [5, 5, 5, 5],
            [3, 0, -1, 0],
            [1500, -1000, 20, 0],
            [64, -64, 0, 2],
            [7, 7, 7, 7],
            [-1, 0, 1, 0],
            z,
            z,
            z,
            z,
        ]
        .concat();
        let g2_e0 = [[0i64; 4], [-20, -20, -20, -55], [-5; 4], [0; 4]].concat();
        ToyData {
            div_e: (0..16u64).map(|x| x * 7919 % 1000 + 1).collect(),
            c1_w,
            c1_g: vec![2, 2, 2, 3, 2, 2, 2, 2],
            c2_w,
            g2_n0,
            g2_e0,
            g2_r0: (0..16).map(|r| i128::from(r < 12)).collect(),
            g2_d: (0..64).map(|x: i128| if x < 48 { x * 37 % 201 - 100 } else { 0 }).collect(),
            g2_e1: vec![-10, -70, -1, 0],
            g2_r1: vec![1, 1, 1, 0],
            g1_gh: vec![10, -3, 4, 1, 2, 2, -1, 0, 1, 2, -1, 3, 0, 1, 1, -2],
            g1_up: vec![100, 50, -20, 7, 30, -40, 9, 5, 5, 10, 7, -20, 3, 30, -64, 1],
            g1_e: vec![0, -2],
            vjp_n: vec![5 * (1 << 24) + (1 << 23), 4 * (1 << 24) + (1 << 23), -123_456_789_012, 777],
            vjp_u: vec![3, 1 << 20, 12_345, 1],
        }
    }

    struct Alloc {
        next: u64,
        cells: SparseCells,
    }

    impl Alloc {
        fn atom(&mut self, log: u32, vals: &[i128]) -> AtomSpec {
            let n = 1u64 << log;
            let at = self.next.div_ceil(n) * n;
            self.next = at + n;
            assert!(self.next <= TOY_INPUTS && vals.len() as u64 == n);
            let a = spec(log, at);
            put(&mut self.cells, a, vals);
            a
        }
    }

    struct Toy {
        lay: LayerBwdLayout,
        cells: SparseCells,
        c1: kr::CastPlan,
        c2: kr::CastPlan,
        g2: NormW,
        g1: NormW,
    }

    fn toy(d: &ToyData, op_frac: u32) -> Result<Toy, String> {
        let map = LayerBwdMap::build(0, 0, toy_shapes(op_frac), toy_plan())?;
        let mut al = Alloc { next: 0, cells: SparseCells::default() };
        let rows: Vec<u64> = d.div_e.chunks(4).map(|c| c.iter().sum::<u64>() + 5).collect();
        let e = al.atom(4, &d.div_e.iter().map(|&v| i128::from(v)).collect::<Vec<_>>());
        let p = al.atom(4, &[0; 16]);
        let c1w = al.atom(5, &d.c1_w);
        let c1g = al.atom(3, &d.c1_g);
        let c2w = al.atom(5, &d.c2_w);
        let cc: Vec<i128> = (0..64).map(|x| if d.g2_n0[x] != 0 { x as i128 % 3 - 1 } else { 0 }).collect();
        let aa: Vec<i128> = (0..64).map(|x| d.g2_n0[x] + 3 * cc[x]).collect();
        let (a0, b0, c0) = (al.atom(6, &aa), al.atom(6, &[1; 64]), al.atom(6, &cc));
        let e0 = al.atom(4, &d.g2_e0.iter().map(|&v| i128::from(v)).collect::<Vec<_>>());
        let r0 = al.atom(4, &d.g2_r0);
        let dd = al.atom(6, &d.g2_d);
        let e1 = al.atom(2, &d.g2_e1.iter().map(|&v| i128::from(v - RES1_OFF)).collect::<Vec<_>>());
        let r1 = al.atom(2, &d.g2_r1);
        let qo = al.atom(6, &[0; 64]);
        let (gh, up) = (al.atom(4, &d.g1_gh), al.atom(4, &d.g1_up));
        let ge = al.atom(1, &d.g1_e.iter().map(|&v| i128::from(v)).collect::<Vec<_>>());
        let gr = al.atom(1, &[1, 1]);
        let (vn, vu) = (al.atom(2, &d.vjp_n), al.atom(2, &d.vjp_u));
        let inputs = LayerInputs {
            div: Some(DivIn { e, p, d: Arc::new(rows.clone()) }),
            casts: vec![CastIn { w: c1w, grid: Grid::Atom(c1g, C1_G0) }, CastIn { w: c2w, grid: Grid::Const(C2_G) }],
            norms: vec![
                vec![
                    LegIn { n: vec![(1, vec![a0, b0]), (-3, vec![c0])], e_in: (e0, 0), rnz: r0, up: None, q_out: None },
                    LegIn { n: vec![(1, vec![dd])], e_in: (e1, RES1_OFF), rnz: r1, up: None, q_out: Some(qo) },
                ],
                vec![LegIn { n: vec![(1, vec![gh, up])], e_in: (ge, 0), rnz: gr, up: Some(up), q_out: None }],
            ],
            fixed: vec![FixedIn { n: vn, q_in: None, u: Some(vu) }],
            range_mult: AtomSpec { oracle: ORACLE_LAYER_MAIN, offset: TOY_MR, log_size: 24 },
        };
        let lay = LayerBwdLayout::new(map, &inputs)?;
        lay.check()?;
        let mut cells = al.cells;
        let dl = lay.div.as_ref().ok_or("no division")?;
        dp::witness(dl, &d.div_e, &rows)?.to_cells(&mut cells);
        let g1v: Vec<i64> = d.c1_g.iter().map(|&a| a as i64 + C1_G0).collect();
        let c1 = cast_cells(&lay.casts[0], &d.c1_w, &g1v, &mut cells)?;
        let c2 = cast_cells(&lay.casts[1], &d.c2_w, &[C2_G; 8], &mut cells)?;
        let legs2 = [
            LegData { n: d.g2_n0.clone(), e: d.g2_e0.clone(), rnz: d.g2_r0.clone(), up: None },
            LegData { n: d.g2_d.clone(), e: d.g2_e1.clone(), rnz: d.g2_r1.clone(), up: None },
        ];
        let g2 = norm_cells(&lay.norms[0], &legs2, &mut cells)?;
        let n1: Vec<i128> = (0..16).map(|x| d.g1_gh[x] * d.g1_up[x]).collect();
        let g1 = norm_cells(&lay.norms[1], &[LegData { n: n1, e: d.g1_e.clone(), rnz: vec![1, 1], up: Some(d.g1_up.clone()) }], &mut cells)?;
        fixed_cells(&lay.fixed[0], &d.vjp_n, &d.vjp_u, &mut cells)?;
        Ok(Toy { lay, cells, c1, c2, g2, g1 })
    }

    // ---------------------------------------------------------- harness

    fn usable(src: &SparseCells, lk: Vec<Lookup>, t: &[TableSpec]) -> Vec<Lookup> {
        lk.into_iter().filter(|l| multiplicities(src, std::slice::from_ref(l), t).is_ok()).collect()
    }

    /// Honest multiplicities per table; a lookup off its table counts none.
    fn put_mults(lay: &LayerBwdLayout, skip: &Skip, cells: &mut SparseCells, tabs: &[TableSpec]) -> Result<(), String> {
        let arms = lay.arms(skip)?;
        let all: Vec<Lookup> = arms.iter().flat_map(|a| a.lookups.iter().cloned()).collect();
        for (i, c) in lay.casts.iter().enumerate() {
            let t: Vec<TableSpec> = tabs.iter().filter(|t| t.mult == c.shift_mult || t.mult == c.pow_mult).cloned().collect();
            let lk = usable(cells, arms[i].lookups.iter().filter(|l| l.tag != TAG_RANGE24).cloned().collect(), &t);
            put_multiplicities(cells, &lk, &t)?;
        }
        for (m, w, a) in &lay.shift_tables {
            let tag = norm_shift_tag(m.norm(), *w);
            let t: Vec<TableSpec> = tabs.iter().filter(|t| t.mult == *a).cloned().collect();
            let lk = usable(cells, all.iter().filter(|l| l.tag == tag).cloned().collect(), &t);
            put_multiplicities(cells, &lk, &t)?;
        }
        let mut lk: Vec<Lookup> = all.into_iter().filter(|l| l.tag == TAG_RANGE24).collect();
        if let Some(d) = &lay.div {
            lk.extend(d.lookups()?.into_iter().filter(|l| l.tag == TAG_RANGE24));
        }
        let t = [lay.range_table()];
        let lk = usable(cells, lk, &t);
        put_multiplicities(cells, &lk, &t)
    }

    /// `sum_x (b1 eq1 + b2 eq2) / (g - code)` = `sum_c (b1 Y1 + b2 Y2) / (g - c)`.
    fn star_balance(src: &SparseCells, s: &StarSite, g: E) -> Result<(), String> {
        let (e1, e2) = (eq_table(&s.rho1), eq_table(&s.rho2));
        let inv = |d: E| d.inverse().ok_or_else(|| format!("{NAME_STAR}: zero denominator"));
        let mut lhs = E::zero();
        for x in 0..1usize << s.k {
            lhs += (s.b1 * e1[x] + s.b2 * e2[x]) * inv(g - lift(src.get(s.code.oracle, s.code.offset + x as u64)))?;
        }
        let y = |base: u64, c: u64| (0..3usize).fold(E::zero(), |a, i| a + basis(i) * lift(src.get(ORACLE_LAYER_CAST_Y, base + i as u64 * 256 + c)));
        let mut rhs = E::zero();
        for c in 0..256u64 {
            rhs += (s.b1 * y(s.y1, c) + s.b2 * y(s.y2(), c)) * inv(g - fe(i128::from(c)))?;
        }
        if lhs != rhs {
            return Err(format!("{NAME_STAR}: {:?} balance off 0", s.site));
        }
        Ok(())
    }

    #[derive(Clone, Default)]
    struct Knobs<'a> {
        skip: Skip,
        no_star: bool,
        forge: Forge<'a>,
        tables: Option<Vec<TableSpec>>,
        rho2: Option<Vec<Vec<E>>>,
        zero_m0_homes: bool,
    }

    struct Run {
        out: LayerOut,
        rows: usize,
        closings: usize,
        committed: SparseCells,
        all: SparseCells,
        pf: LayerBwdProof,
    }

    /// Prefix of a refusal by the layer verifier itself.
    const VERIFY: &str = "layer verify";

    /// Prove, wire round trip, verify, then every check the composition owes.
    fn run(lay: &LayerBwdLayout, base: &SparseCells, kn: &Knobs<'_>) -> Result<Run, String> {
        let tabs = kn.tables.clone().unwrap_or_else(|| lay.tables());
        let mut cells = base.clone();
        put_mults(lay, &kn.skip, &mut cells, &tabs)?;
        let mut m = masks(lay, &kn.skip, 11)?;
        if kn.zero_m0_homes {
            m.m0.iter_mut().for_each(|h| *h = [B::zero(); 4]);
        }
        put_masks(lay, &kn.skip, &m, &mut cells)?;
        let mut pch = chain(&cells);
        let (pf, o2) = prove(&mut pch, lay, &kn.skip, &cells, &kn.forge, &m, kn.rho2.as_deref())?;
        let pf = LayerBwdProof::decode(&pf.encode()).map_err(|r| r.why)?;
        let mut vch = chain(&cells);
        let out = verify_layer_bwd_mutant(&mut vch, lay, &pf, &kn.skip, kn.rho2.as_deref()).map_err(|r| format!("{VERIFY}: {}", r.why))?;
        if E::challenge(&mut pch, T_END) != E::challenge(&mut vch, T_END) {
            return Err("prover and verifier transcripts differ".to_string());
        }
        let mut all = cells.clone();
        all.map.extend(o2.map.iter().map(|(&k, &v)| (k, v)));
        let mut closings = 0;
        for (_, a) in &out.args {
            closings += check_closings(&all, &a.zc)?;
        }
        for s in &out.stars {
            if !holds(&all, &s.m0) {
                return Err(format!("{NAME_STAR}: m_0 read of {:?} off its Y2 cells", s.site));
            }
            closings += 1;
        }
        let lookups: Vec<Lookup> = out.lookups().into_iter().cloned().collect();
        let mut t = tabs;
        t.push(lay.range_table());
        let rows = balance(&all, &lookups, &t, &out.lu)?;
        let vsrc = kn.forge.shadow.unwrap_or(&cells);
        for s in &out.stars {
            let code = |x: usize| u8::try_from(canon(vsrc.get(s.code.oracle, s.code.offset + x as u64))).unwrap_or(0x7F);
            let want = eq_table(&s.rho2).iter().enumerate().fold(E::zero(), |a, (x, &w)| a + w * fe(m0_of(code(x))));
            if want + home_eval(&all, s) != s.m0.value {
                return Err(format!("{NAME_STAR}: m_0 read of {:?} off its codes", s.site));
            }
        }
        if !kn.no_star {
            for s in &out.stars {
                star_balance(&all, s, out.gamma_star)?;
            }
        }
        Ok(Run { out, rows, closings, committed: cells, all, pf })
    }

    /// The gates the cells of arm `i` break, by name.
    fn named(lay: &LayerBwdLayout, cells: &SparseCells, i: usize) -> Vec<&'static str> {
        let arms = lay.arms(&Skip::default()).unwrap();
        violations(&arms[i].st, &arms[i].names, &arm_cols(&arms[i], cells, cells))
    }

    /// `kappa m` of a read's home on the cells.
    fn home_eval(src: &SparseCells, s: &StarSite) -> E {
        let t = home_term(ORACLE_LAYER_MAIN, s.home, s.kappa).unwrap();
        eval_term(src, &t).unwrap()
    }

    /// A broken gate passes the masked rounds and fails at the opening.
    fn sigma_off() -> String {
        format!("{NAME_ZC_CLOSE}: sigma")
    }

    fn gate_mutant(g: &'static str) -> Knobs<'static> {
        Knobs { skip: Skip { gates: vec![g], lookups: Vec::new() }, ..Knobs::default() }
    }

    // ------------------------------------------------------------ census

    struct Bump(u64);

    impl Bump {
        fn at(&mut self, log: u32) -> AtomSpec {
            let n = 1u64 << log;
            let a = self.0.div_ceil(n) * n;
            self.0 = a + n;
            assert!(self.0 <= LAYER_FWD_DATA_NANO);
            spec(log, a)
        }
    }

    /// Placeholder inputs in the forward data of a Nano map.
    fn nano_inputs(map: &LayerBwdMap) -> LayerInputs {
        let mut b = Bump(0);
        let sh = &map.shapes;
        let div = sh.div.map(|d| DivIn { e: b.at(d.k as u32), p: b.at(d.k as u32), d: Arc::new(vec![1; 1 << d.row_bits]) });
        let casts = sh.casts.iter().map(|(_, s, _)| CastIn { w: b.at(s.k() as u32), grid: Grid::Atom(b.at(s.kb() as u32), 0) }).collect();
        let mut norms = Vec::new();
        for (_, g) in &sh.norms {
            let k = g.k() as u32;
            let mut legs = Vec::new();
            for (m, ls) in g.legs.iter().enumerate() {
                let a = b.at(k);
                let up = if ls.up { Some(b.at(k)) } else { None };
                let n = vec![(1, up.map_or(vec![a], |u| vec![a, u]))];
                let mb = g.meta_bits(m);
                let (e_in, rnz) = (b.at(mb), b.at(mb));
                let q_out = if ls.own_q { None } else { Some(b.at(k)) };
                legs.push(LegIn { n, e_in: (e_in, 0), rnz, up, q_out });
            }
            norms.push(legs);
        }
        let mut fixed = Vec::new();
        for (_, f) in &sh.fixed {
            let k = f.k() as u32;
            fixed.push(match f {
                FixedShape::N8 { .. } => FixedIn { n: b.at(k), q_in: Some(b.at(k)), u: None },
                FixedShape::Vjp { .. } => FixedIn { n: b.at(k), q_in: None, u: Some(b.at(k)) },
            });
        }
        LayerInputs { div, casts, norms, fixed, range_mult: AtomSpec { oracle: ORACLE_LAYER_MAIN, offset: 0, log_size: 24 } }
    }

    #[test]
    fn layer_bwd_nano_census() {
        let m = LayerBwdMap::nano(0, 0, 8).unwrap();
        let c = &m.census;
        assert_eq!((c.baseline, c.div, c.cast_elems, c.cast_tiles, c.norm_main), (O1_BASELINE_NANO, 786_432, 15_532_032, 424_704, NORM_MAIN_NANO));
        assert_eq!((c.cast_row_meta, c.floor_l, c.regions), (CAST_ROW_META_NANO, 4_736, 122_880));
        assert!(c.norm_meta > 0 && c.norm_meta <= 81_920, "{}", c.norm_meta);
        assert_eq!((c.o1, c.o1_free, c.o2), (O1_NANO, 659_456, O2_NANO));
        assert!(c.o1_end <= LAYER_DATA_CEIL_NANO);
        let mut iv: Vec<(u64, u64)> = m.slots.iter().map(|(_, a)| (a.offset, a.offset + (1u64 << a.log_size))).collect();
        iv.extend(m.plan.taken.iter().copied());
        iv.sort_unstable();
        assert!(iv.windows(2).all(|w| w[0].1 <= w[1].0) && iv.last().is_some_and(|l| l.1 <= LAYER_DATA_CEIL_NANO));
        assert_eq!(m.slots.len(), m.shapes.items().len());
        for f in [5, 16] {
            assert_eq!(LayerBwdMap::nano(0, 0, f).unwrap().census.o1, O1_NANO);
        }
        let m3 = LayerBwdMap::nano(0, THREE_LIMB_N9_N11, 16).unwrap();
        assert_eq!((m3.census.o1, m3.census.norm_main, m3.census.o1_free), (O1_NANO_3L, NORM_MAIN_NANO + 393_216, 266_240));
        let m1 = LayerBwdMap::nano(1, 0, 8).unwrap();
        assert_eq!(m1.census.norm_main, NORM_MAIN_NANO + (1 << 16));
        for bad in [0x80u8, 0x7F] {
            assert!(LayerBwdMap::nano(0, bad, 8).unwrap_err().starts_with(NAME_THREE_LIMB));
        }
        assert!(LayerBwdMap::nano(0, 0, 17).unwrap_err().starts_with(NAME_NORM_VJP_FRAC));
        assert!(LayerBwdMap::nano(0, 0, 4).unwrap_err().starts_with(NAME_NORM_VJP_FRAC));
        let vjp = |m: &LayerBwdMap| -> Vec<(FixedSite, u32)> {
            m.shapes.fixed.iter().filter_map(|(s, f)| if let FixedShape::Vjp { op_frac, .. } = f { Some((*s, *op_frac)) } else { None }).collect()
        };
        let split = LayerBwdMap::nano_ops(0, THREE_LIMB_N9_N11, 5, 16).unwrap();
        assert_eq!(vjp(&split), vec![(FixedSite::Vjp4, 5), (FixedSite::Vjp15, 16)]);
        assert_eq!(split.census.o1, O1_NANO_3L);
        assert_eq!(LayerBwdMap::nano(3, 0, 9).unwrap().shapes, LayerBwdMap::nano_ops(3, 0, 9, 9).unwrap().shapes);
        assert_ne!(LayerBwdMap::nano_ops(3, 0, 9, 10).unwrap().shapes, LayerBwdMap::nano_ops(3, 0, 10, 9).unwrap().shapes);
        for (a, b) in [(8, 17), (4, 8)] {
            assert!(LayerBwdMap::nano_ops(0, 0, a, b).unwrap_err().starts_with(NAME_NORM_VJP_FRAC));
        }
    }

    #[test]
    fn layer_bwd_nano_masks() {
        for (l, mask, f) in [(0u32, 0u8, 8u32), (1, THREE_LIMB_N9_N11, 16)] {
            let map = LayerBwdMap::nano(l, mask, f).unwrap();
            let inp = nano_inputs(&map);
            let lay = LayerBwdLayout::new(map, &inp).unwrap();
            lay.check().unwrap();
            let (rounds, cells, frames) = lay.mask_census().unwrap();
            assert!(rounds > 0 && rounds <= LAYER_ROUNDS_CAP, "{rounds}");
            assert!(cells > 0 && frames <= 11_000, "{frames}");
            assert_eq!(lay.tables().len(), 2 * CastSite::ALL.len() + lay.shift_tables.len());
        }
    }

    // ------------------------------------------------------------- toy

    #[test]
    fn layer_bwd_toy_honest() {
        let t = toy(&toy_data(), 16).unwrap();
        assert_eq!((t.c1.tiles[1].nz, t.c1.rows[0].row_nz, t.c1.tiles[4].af), (0, 1, 1));
        assert_eq!((t.c2.tiles[4].ineg, t.c2.tiles[5].ineg, t.c2.rows.len()), (1, 1, 2));
        let b = &t.g2.blk;
        assert_eq!((b[0][bi(NCol::C2En)], b[1][bi(NCol::Xfl)], b[2][bi(NCol::Tis0)], b[3][bi(NCol::BlkNz)]), (1, 1, 1, 0));
        assert_eq!((t.g2.sel[0][1], t.g2.legs[0].trow[7], t.g2.legs[0].meta[7][7]), (1, 1, 1));
        assert_eq!((t.g2.sel[1][2], t.g2.legs[1].trow[8], t.g2.legs[1].meta[1][1]), (1, 1, 1));
        assert_eq!((t.g1.blk[1][bi(NCol::Tis0)], t.g1.legs[0].meta[1][6]), (1, 1));
        let f = &t.lay.fixed[0];
        assert_eq!((cell(&t.cells, f.need(FCol::AROne).unwrap(), 1), cell(&t.cells, f.need(FCol::ASOne).unwrap(), 0)), (1, 1));
        for i in 0..5 {
            assert!(named(&t.lay, &t.cells, i).is_empty(), "arm {i}: {:?}", named(&t.lay, &t.cells, i));
        }
        let r = run(&t.lay, &t.cells, &Knobs::default()).unwrap();
        assert!(r.rows > 0 && r.closings > 0 && r.out.scoped > 0);
        assert_eq!((r.out.args.len(), r.out.stars.len(), r.out.claims().len()), (6, 2, r.closings));
        for c in r.out.claims() {
            assert!(check_forms_in(OpeningKind::Layer, std::slice::from_ref(c)).is_some(), "claim form: {:?}", c.terms.len());
        }
        let pts: Vec<Vec<E>> = t.lay.casts.iter().enumerate().map(|(i, c)| (0..c.shape.k()).map(|j| fe((7 + 3 * i + j) as i128)).collect()).collect();
        let at = run(&t.lay, &t.cells, &Knobs { rho2: Some(pts.clone()), ..Knobs::default() }).unwrap();
        assert!(at.out.stars.iter().zip(&pts).all(|(s, p)| s.rho2 == *p));
        let mut ch = chain(&at.committed);
        verify_layer_bwd_at(&mut ch, &t.lay, &at.pf, &LAYER_SCOPE, &pts).unwrap();
        let (mut ch, mut ch0) = (chain(&at.committed), chain(&at.committed));
        assert!(verify_layer_bwd_at(&mut ch, &t.lay, &at.pf, &LAYER_SCOPE, &pts[..1]).unwrap_err().why.starts_with(NAME_STAR));
        assert_eq!(E::challenge(&mut ch, T_END), E::challenge(&mut ch0, T_END), "refused before the transcript");
        let (rounds, _, frames) = t.lay.mask_census().unwrap();
        assert!(rounds > 0 && frames > 0);
        let mut ch = chain(&r.committed);
        verify_layer_bwd(&mut ch, &t.lay, &r.pf).unwrap();
        let bytes = r.pf.encode();
        assert_eq!(LayerBwdProof::decode(&bytes[..bytes.len() - 1]).unwrap_err().why, NAME_LAYER_WIRE);
        let mut ch = chain(&r.committed);
        assert!(verify_layer_bwd_scoped(&mut ch, &t.lay, &r.pf, &[1]).unwrap_err().why.starts_with(NAME_LAYER_OPEN));
        let mut ch = chain(&r.committed);
        assert!(verify_layer_bwd_scoped(&mut ch, &t.lay, &r.pf, &[1, 3]).unwrap_err().why.starts_with(NAME_LAYER_OPEN));
        let mut short = r.pf.clone();
        short.m0_reads.pop();
        assert_eq!(verify_layer_bwd(&mut chain(&r.committed), &t.lay, &short).unwrap_err().why, format!("{NAME_LAYER_WIRE}: arm counts"));
        let mut bad = r.pf.clone();
        bad.m0_reads[0] += E::one();
        let out = verify_layer_bwd(&mut chain(&r.committed), &t.lay, &bad).unwrap();
        assert!(!holds(&r.all, &out.stars[0].m0));
    }

    #[test]
    fn layer_bwd_checks_m0_against_the_consumer() {
        use crate::tv::b3_gemm_ver::{B3M0Claim, B3OperandSrc};
        use crate::tv::b3_wgrad_schedule::{WgradOperand, WgradOperandSide};

        let t = toy(&toy_data(), 16).unwrap();
        let points: Vec<Vec<E>> = t.lay.casts.iter().map(|c| {
            (0..c.shape.k()).map(|i| fe((11 + i) as i128)).collect()
        }).collect();
        let producer = run(&t.lay, &t.cells, &Knobs { rho2: Some(points), ..Knobs::default() }).unwrap();
        let star = &producer.out.stars[0];
        let consumer = B3M0Claim {
            rho2: star.rho2.clone(),
            kappa: star.kappa,
            value: star.m0.value,
            claim: star.m0.clone(),
        };
        let request = WgradOperand {
            row: 0,
            side: WgradOperandSide::A,
            source: B3OperandSrc::LayerCast { layer: 0, site: star.site },
            point_width: star.k,
            occurrence: 0,
        };
        request.check_layer_m0(0, star, &consumer).unwrap();
        assert!(request.check_layer_m0(1, star, &consumer).unwrap_err().why.contains("different cast producer"));

        let mut other_point = consumer.clone();
        other_point.rho2[0] += E::one();
        assert!(request.check_layer_m0(0, star, &other_point).unwrap_err().why.contains("consumer point"));

        let mut other_mask = consumer.clone();
        other_mask.kappa += E::one();
        assert!(request.check_layer_m0(0, star, &other_mask).unwrap_err().why.contains("mask weight"));

        let mut other_home = consumer;
        other_home.claim = m0_claim(star.y1, star.home + 4, star.kappa, star.m0.value).unwrap();
        assert!(request.check_layer_m0(0, star, &other_home).unwrap_err().why.contains("scheduled Y2 cells and home"));
    }

    #[test]
    fn layer_bwd_authenticates_two_consumer_reads_of_one_cast() {
        let t = toy(&toy_data(), 16).unwrap();
        let lay = &t.lay;
        let cast = &lay.casts[0];
        let code = cast.need(LCol::Code).unwrap();
        let sites = [cast.site, cast.site];
        let slots = layer_cast_read_slots(lay, &sites).unwrap();
        assert_eq!(slots.len(), lay.casts.len() + 1);
        assert_eq!(slots[0].consumer, Some(0));
        assert_eq!(slots.last().unwrap().consumer, Some(1));
        assert_eq!(slots[0].cast_index, slots.last().unwrap().cast_index);

        let mut cells = t.cells.clone();
        let skip = Skip::default();
        put_mults(lay, &skip, &mut cells, &lay.tables()).unwrap();
        let mut masks = masks(lay, &skip, 23).unwrap();
        put_masks(lay, &skip, &masks, &mut cells).unwrap();
        let extra = [13u64, 17, 19, 23].map(B::from);
        cells.put(ORACLE_LAYER_MAIN, slots.last().unwrap().home, &extra);
        masks.m0.push(extra);

        let consumers: Vec<_> = slots.iter().enumerate().filter_map(|(i, slot)| {
            let request = slot.consumer?;
            let rho2: Vec<_> = (0..cast.shape.k()).map(|x| fe((x + 5 + 17 * request) as i128)).collect();
            let kappa = fe((request + 3) as i128);
            let value = eq_table(&rho2).into_iter().enumerate().fold(E::zero(), |acc, (x, w)| {
                let byte = cell(&cells, code, x).try_into().unwrap();
                acc + w * fe(m0_of(byte))
            }) + kappa * home_value(&masks.m0[i]);
            Some(LayerConsumerRead { site: cast.site, rho2, kappa, value })
        }).collect();

        let mut prover_ch = chain(&cells);
        let (proof, o2) = prove_for_consumers(&mut prover_ch, lay, &cells, &masks, &consumers).unwrap();
        let proof = LayerBwdProof::decode(&proof.encode()).unwrap();
        let mut verifier_ch = chain(&cells);
        let out = verify_layer_bwd_for_consumers(&mut verifier_ch, lay, &proof, &consumers).unwrap();
        assert_eq!(E::challenge(&mut prover_ch, T_END), E::challenge(&mut verifier_ch, T_END));
        assert!(verify_layer_bwd(&mut chain(&cells), lay, &proof).is_err());
        let (first, second) = (&out.stars[0], out.stars.last().unwrap());
        assert_eq!(first.code, second.code);
        assert_eq!(first.rho1, second.rho1);
        assert_ne!(first.rho2, second.rho2);
        assert_ne!(first.y1, second.y1);
        assert_ne!(first.home, second.home);

        let mut all = cells.clone();
        all.map.extend(o2.map.iter().map(|(&k, &v)| (k, v)));
        for (_, arg) in &out.args {
            check_closings(&all, &arg.zc).unwrap();
        }
        for star in &out.stars {
            assert!(holds(&all, &star.m0));
            star_balance(&all, star, out.gamma_star).unwrap();
        }
    }

    #[test]
    fn layer_bwd_f_cast_o2() {
        let t = toy(&toy_data(), 16).unwrap();
        for c in PUSH_TABLES {
            assert_eq!(c.value(0x7F), c.value(0x80));
        }
        let f = Forge { y1_shift: Some((0, 0x7F, 0x80, fe(12_345))), ..Forge::default() };
        let e = run(&t.lay, &t.cells, &Knobs { forge: f, ..Knobs::default() }).err().unwrap();
        assert!(e.starts_with(NAME_STAR), "{e}");
        run(&t.lay, &t.cells, &Knobs { forge: f, no_star: true, ..Knobs::default() }).unwrap();
        let mut cells = t.cells.clone();
        let code = t.lay.casts[1].need(LCol::Code).unwrap();
        let c0 = i128::from(cell(&cells, code, 0));
        set(&mut cells, code, 0, c0 + 256);
        let f = Forge { shadow: Some(&t.cells), ..Forge::default() };
        let e = run(&t.lay, &cells, &Knobs { forge: f, ..Knobs::default() }).err().unwrap();
        assert!(e.starts_with(NAME_STAR), "{e}");
        run(&t.lay, &cells, &Knobs { forge: f, no_star: true, ..Knobs::default() }).unwrap();
    }

    #[test]
    fn layer_bwd_f_shiftpair_sentinel() {
        let t = toy(&toy_data(), 16).unwrap();
        let c1 = &t.lay.casts[0];
        let n = |c: LCol| c1.need(c).unwrap();
        let ef = t.c1.rows[1].e_floor;
        assert_eq!((t.c1.tiles[3].e_b, t.c1.tiles[3].af, t.c1.tiles[3].fs, t.c1.tiles[3].rmo), (ef, 1, 0, 0));
        let mut cells = t.cells.clone();
        for x in 12..16 {
            for c in [LCol::Code, LCol::LTop, LCol::HTop] {
                set(&mut cells, n(c), x, 0);
            }
        }
        for (c, v) in [(LCol::De, 63), (LCol::Sw, 0), (LCol::Tb, 0)] {
            set(&mut cells, n(c), 3, v);
        }
        let Grid::Atom(ga, g0) = c1.grid else { panic!("C1 grid") };
        set(&mut cells, ga, 3, ef - 55 - i128::from(g0));
        assert!(named(&t.lay, &cells, 0).is_empty());
        let e = run(&t.lay, &cells, &Knobs::default()).err().unwrap();
        assert!(e.starts_with(k17::LU_SHIFT_PAIR), "{e}");
        let mut tabs = t.lay.tables();
        let mut rows = k17::shift_rows(Limbs::One);
        rows[63] = vec![63, 1, 0, 0];
        let i = tabs.iter().position(|x| x.mult == c1.shift_mult).unwrap();
        tabs[i] = TableSpec::tuple("ShiftPair", Limbs::One.shift_tag(), 4, rows, c1.shift_mult);
        run(&t.lay, &cells, &Knobs { tables: Some(tabs), ..Knobs::default() }).unwrap();
    }

    #[test]
    fn layer_bwd_f_inv_vb() {
        let t = toy(&toy_data(), 16).unwrap();
        let c1 = &t.lay.casts[0];
        let n = |c: LCol| c1.need(c).unwrap();
        assert_eq!((t.c1.tiles[1].nz, t.c1.rows[0].row_nz, t.c1.rows[3].row_nz), (0, 1, 0));
        let mut cells = t.cells.clone();
        let tile = [(LCol::Nz, 1), (LCol::Eb, -126), (LCol::Am, 1), (LCol::Fs, 6), (LCol::TileMul, 64), (LCol::Rmo, 1), (LCol::De, 8), (LCol::Sw, 1024), (LCol::Tb, 1)];
        for (c, v) in tile {
            set(&mut cells, n(c), 6, v);
        }
        set(&mut cells, n(LCol::Oh), 24, 1);
        for x in 24..28 {
            set(&mut cells, n(LCol::LTop), x, 1);
            set(&mut cells, n(LCol::HTop), x, 1);
        }
        set(&mut cells, n(LCol::RowNz), 3, 1);
        set(&mut cells, n(LCol::EFloor), 3, -132);
        let Grid::Atom(ga, g0) = c1.grid else { panic!("C1 grid") };
        set(&mut cells, ga, 6, -126 - i128::from(g0));
        assert_eq!(named(&t.lay, &cells, 0), vec![k17::G_INV_VB]);
        assert_eq!(run(&t.lay, &cells, &Knobs::default()).err().unwrap(), sigma_off());
        run(&t.lay, &cells, &gate_mutant(k17::G_INV_VB)).unwrap();
    }

    #[test]
    fn layer_bwd_f_norm_multileg() {
        let t = toy(&toy_data(), 16).unwrap();
        let g = &t.lay.norms[0];
        assert_eq!((t.g2.blk[3][bi(NCol::BlkNz)], t.g2.e_max), (0, 4));
        let mut cells = t.cells.clone();
        for (c, v) in [(NCol::BlkNz, 1), (NCol::Xfl, 1), (NCol::EBlk, -2), (NCol::Fl, 0)] {
            set(&mut cells, g.need(c).unwrap(), 3, v);
        }
        set(&mut cells, g.leg_sel[0], 3, 1);
        set(&mut cells, col_of(&g.legs[0].cols, NCol::TRow).unwrap(), 12, 1);
        assert_eq!(named(&t.lay, &cells, 2), vec![brn::G_TROW_ACTIVE]);
        assert_eq!(run(&t.lay, &cells, &Knobs::default()).err().unwrap(), sigma_off());
        run(&t.lay, &cells, &gate_mutant(brn::G_TROW_ACTIVE)).unwrap();
    }

    #[test]
    fn layer_bwd_f_n1b_up_wrap() {
        let up_run = |up: i128| -> Result<Run, String> {
            let mut d = toy_data();
            (d.g1_gh[0], d.g1_up[0]) = (1, up);
            let t = toy(&d, 16)?;
            assert!(named(&t.lay, &t.cells, 3).is_empty());
            run(&t.lay, &t.cells, &Knobs::default())
        };
        for up in [(1i128 << 39) - 1, -(1i128 << 39)] {
            up_run(up).unwrap();
        }
        for up in [1i128 << 39, 1 << 40, -(1i128 << 39) - 1] {
            let e = up_run(up).err().unwrap();
            assert!(e.starts_with(LU_UP), "{up}: {e}");
        }
        let mut d = toy_data();
        (d.g1_gh[0], d.g1_up[0]) = (1, 1 << 40);
        let t = toy(&d, 16).unwrap();
        let mutant = Knobs { skip: Skip { gates: Vec::new(), lookups: vec![LU_UP] }, ..Knobs::default() };
        run(&t.lay, &t.cells, &mutant).unwrap();
        // up = 2^39 by u_lo = 2^16, hi = 2^24 - 1: only the narrow u_lo refuses
        let mut d = toy_data();
        (d.g1_gh[0], d.g1_up[0]) = (1, 1 << UP_BIAS_LOG);
        let t = toy(&d, 16).unwrap();
        let ulo = col_of(&t.lay.norms[1].legs[0].cols, NCol::ULo).unwrap();
        let mut cells = t.cells.clone();
        set(&mut cells, ulo, 0, 1 << UP_STEP_LOG);
        let hi = ((1i128 << UP_BIAS_LOG) + (1 << UP_BIAS_LOG) - (1 << UP_STEP_LOG)) >> UP_STEP_LOG;
        assert_eq!(hi, (1 << 24) - 1);
        assert!(named(&t.lay, &cells, 3).is_empty());
        let e = run(&t.lay, &cells, &Knobs::default()).err().unwrap();
        assert!(e.starts_with(LU_UP_NARROW), "{e}");
        let wide = Knobs { skip: Skip { gates: Vec::new(), lookups: vec![LU_UP_NARROW] }, ..Knobs::default() };
        run(&t.lay, &cells, &wide).unwrap();
        assert!(FixedShape::vjp(8, 17).unwrap_err().starts_with(NAME_NORM_VJP_FRAC));
        assert!(LayerBwdMap::build(0, 0, toy_shapes(17), toy_plan()).unwrap_err().starts_with(NAME_NORM_VJP_FRAC));
        assert!(FixedShape::vjp(8, VJP_FRAC_MIN).is_ok() && FixedShape::vjp(8, VJP_FRAC_MAX).is_ok());
    }

    #[test]
    fn layer_bwd_f_m0_mask() {
        let t = toy(&toy_data(), 16).unwrap();
        let r = run(&t.lay, &t.cells, &Knobs::default()).unwrap();
        for s in &r.out.stars {
            let c = &s.m0;
            let enc: Vec<Vec<u8>> = c.terms.iter().map(|x| x.encode()).collect();
            assert!(c.terms.len() >= 2 && enc.windows(2).all(|w| w[0] < w[1]) && *c == c.canonical(), "{:?}", s.site);
            assert!(c.terms.iter().any(|x| x.oracle == ORACLE_LAYER_MAIN && x.offset == s.home && x.log_size == 2), "{:?} home", s.site);
            assert!(check_forms_in(OpeningKind::Layer, std::slice::from_ref(c)).is_some());
            assert!(!s.kappa.is_zero() && !home_eval(&r.all, s).is_zero(), "{:?} read in clear", s.site);
        }
        let clear = Knobs { forge: Forge { m0_clear: true, ..Forge::default() }, ..Knobs::default() };
        let e = run(&t.lay, &t.cells, &clear).err().unwrap();
        assert_eq!(e, format!("{NAME_STAR}: m_0 read of L1 off its Y2 cells"));
        run(&t.lay, &t.cells, &Knobs { zero_m0_homes: true, ..clear }).unwrap();
        let s = &r.out.stars[1];
        let home = spec(2, s.home);
        let mut all = r.all.clone();
        let c0 = i128::from(cell(&all, home, 2));
        set(&mut all, home, 2, c0 + 1);
        assert!(holds(&r.all, &s.m0) && !holds(&all, &s.m0), "a moved home cell fails the read");
    }

    #[test]
    fn layer_bwd_wrap_align() {
        let mut p = MapPlan::nano(0).unwrap();
        LayerBwdMap::build(0, 0, LayerShapes::nano(0, 0, 8).unwrap(), p.clone()).unwrap();
        p.o2_base = 0u64.wrapping_sub(26 * O2_SITE_CELLS);
        let e = LayerBwdMap::build(0, 0, LayerShapes::nano(0, 0, 8).unwrap(), p).unwrap_err();
        assert!(e.starts_with(NAME_LAYER_MAP) && e.contains("O2 cells"), "{e}");
        let t = toy(&toy_data(), 16).unwrap();
        let mut c = t.lay.casts[0].clone();
        c.check().unwrap();
        c.y1 = 0u64.wrapping_sub(O2_SITE_CELLS);
        assert!(c.check().unwrap_err().contains("inputs"));
        let mut lay = t.lay.clone();
        lay.casts[0].y1 = c.y1;
        assert!(lay.check().is_err());
        let base = t.lay.inputs();
        LayerBwdLayout::new(t.lay.map.clone(), &base).unwrap();
        let mut e_off = base.clone();
        e_off.div.as_mut().unwrap().e.offset += 1;
        let mut q_off = base.clone();
        q_off.norms[0][1].q_out.as_mut().unwrap().offset += 8;
        for inp in [e_off, q_off] {
            let e = LayerBwdLayout::new(t.lay.map.clone(), &inp).unwrap_err();
            assert!(e.starts_with(NAME_LAYER_SHAPE) && e.contains("unaligned"), "{e}");
        }
        let r = run(&t.lay, &t.cells, &Knobs::default()).unwrap();
        let mut lay = t.lay.clone();
        lay.div.as_mut().unwrap().e.offset += 1;
        let (mut ch, mut ch0) = (chain(&r.committed), chain(&r.committed));
        assert!(verify_layer_bwd(&mut ch, &lay, &r.pf).unwrap_err().why.contains("unaligned"));
        assert_eq!(E::challenge(&mut ch, T_END), E::challenge(&mut ch0, T_END), "refused before the transcript");
    }

    #[test]
    fn layer_bwd_range_pre_transcript() {
        let t = toy(&toy_data(), 16).unwrap();
        let r = run(&t.lay, &t.cells, &Knobs::default()).unwrap();
        let on = |o: u32, at: u64, log: u32| AtomSpec { oracle: o, offset: at, log_size: log };
        let bad = [
            on(ORACLE_LAYER_MASK, TOY_MR, 24),
            on(ORACLE_LAYER_MAIN, TOY_MR, 0),
            on(ORACLE_LAYER_CAST_Y, TOY_MR, 24),
            on(ORACLE_LAYER_MAIN, TOY_MR + 1, 24),
            on(ORACLE_LAYER_MAIN, 2 * TOY_MR, 24),
            on(ORACLE_LAYER_MAIN, 0, 24),
        ];
        for m in bad {
            let mut inp = t.lay.inputs();
            inp.range_mult = m;
            let e = LayerBwdLayout::new(t.lay.map.clone(), &inp).unwrap_err();
            assert!(e.contains("range multiplicities"), "{m:?}: {e}");
            let mut lay = t.lay.clone();
            lay.range_mult = m;
            let (mut ch, mut ch0) = (chain(&r.committed), chain(&r.committed));
            assert!(verify_layer_bwd(&mut ch, &lay, &r.pf).unwrap_err().why.contains("range multiplicities"), "{m:?}");
            assert_eq!(E::challenge(&mut ch, T_END), E::challenge(&mut ch0, T_END), "{m:?} after the transcript");
        }
        let mut lay = t.lay.clone();
        lay.casts[0].shift_mult.log_size = 0;
        assert!(lay.check().is_err() && lay.tables()[0].check().is_err());
    }

    #[test]
    fn layer_bwd_stmt_framing() {
        let t = toy(&toy_data(), 16).unwrap();
        let base = t.lay.encode();
        let swap = |cols: &mut [(LCol, AtomSpec)], a: LCol, b: LCol| {
            let (i, j) = (cols.iter().position(|c| c.0 == a).unwrap(), cols.iter().position(|c| c.0 == b).unwrap());
            (cols[i].0, cols[j].0) = (b, a);
        };
        let mut l = t.lay.clone();
        swap(&mut l.casts[0].cols, LCol::Code, LCol::Oh);
        let mut n = t.lay.clone();
        let g = &mut n.norms[0].cols;
        let (i, j) = (g.iter().position(|c| c.0 == NCol::BlkNz).unwrap(), g.iter().position(|c| c.0 == NCol::Xfl).unwrap());
        (g[i].0, g[j].0) = (NCol::Xfl, NCol::BlkNz);
        let mut f = t.lay.clone();
        let fc = &mut f.fixed[0].cols;
        let (i, j) = (fc.iter().position(|c| c.0 == FCol::AQ).unwrap(), fc.iter().position(|c| c.0 == FCol::AQLsb).unwrap());
        (fc[i].0, fc[j].0) = (FCol::AQLsb, FCol::AQ);
        for (what, x) in [("cast", &l), ("norm", &n), ("fixed", &f)] {
            assert_ne!(x.encode(), base, "{what} labels unbound");
            assert!(x.check().is_err(), "{what}");
        }
        let mut cut = t.lay.clone();
        let moved = cut.norms.pop().unwrap();
        assert_ne!(cut.encode(), base);
        cut.norms.push(moved);
        assert_eq!(cut.encode(), base);
    }
}
