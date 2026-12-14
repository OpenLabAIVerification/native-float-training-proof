//! A17 in proof for the opt19 optimizer chunks: the weight scale `s_T` of
//! every tile follows from the master words `w` of the step by the A17 rule.
//!
//! Author: Deepak Buddha.
//!
//! Chunk side (1 record row, after `UnpW`). The magnitude key of `w` is
//! `key = 2^23 e + f`, affine in the `UnpW` cells (0 new cells). 3 new cells
//! `sel`, `gap_lo`, `gap_hi` and the top-slice scalar `amax_T` (the tiles of
//! the `s_T` slice) hold 3 gates and 2 leaves:
//!
//! - `sel (1 - sel) = 0` ([`NAME_A17_SEL_BOOL`]),
//! - `sel (gap_lo + 2^24 gap_hi) = 0` ([`NAME_A17_SEL_GAP`]),
//! - `gap_lo + 2^24 gap_hi = amax_T - key` ([`NAME_A17_GAP_LINK`]),
//! - `gap_lo`, `gap_hi` in `[0, 2^24)` ([`NAME_A17_GAP_RANGE`]).
//!
//! 1 linear claim per chunk gives `sum_tile sel = 1` on every tile
//! ([`NAME_A17_SEL_SUM`]). Then `amax_T` is the key of the selected row,
//! and `|amax_T - key| < 2^31` makes `gap >= 0` exact: `amax_T = max key`.
//!
//! O_tail side (`2^11` rows, 1 per `T_ST` cell). 11 columns decode `amax_T`
//! into `ex`, `mt`, `up = [mt > 0x600000]` and `nz = [amax_T != 0]`, and
//! prove `T_ST = clamp(135 - (ex + up), -9, 126)` on the largest tile of
//! each tensor ([`ScaleGrain::TensorWide`], D32) or of each tile
//! ([`ScaleGrain::PerTile`]), and `T_ST = 0` on an all-zero tensor or tile.
//! That is `clamp(-e_T, -9, 126)` of `scale_a17_ref`, subnormals included.
//!
//! The clear functions ([`verify_a17_otail`], [`verify_a17_sel_sums`]) are
//! the twin references of the tests: no verifier sees `amax_T` in clear.

#![forbid(unsafe_code)]

use super::deg5_zc::{AtomSpec, Gate, Selector};
use super::f8_contract as f8;
use super::opt_lean_gates::{
    AffineForm, AtomHome, CheckItem, GateFam, GateSel, GateSpec, LeanOp, MonoKey, OptForm,
    OptLeanCircuit, OptLeanPlacement, QuadPoly, RgKind, RgLookupSpec, RowRefusal, RowSite,
    KC2_G_MAX, KC2_NF_MAX, N_CELLS_B3_DENSE, N_CELLS_B3_EMBED, N_FAC_GATES, N_GAIN_FROZEN_GATES,
    N_GATES_B3_DENSE, N_GATES_B3_EMBED, N_LOOKUPS_B3_DENSE, N_LOOKUPS_B3_EMBED, N_PAD_GATES,
    RG_RANGE_WIDTHS, SC_C, SC_ST, UNPW_E, UNPW_F,
};
use super::scale_a17_ref as a17;
use crate::fasr_next::field::{canon, table_mle, B};
use crate::fasr_next::msc::{LinClaim, LinTerm};
use crate::goldilocks::{lift, Ext as E};
use ark_ff::{Field, One, Zero};
use std::collections::BTreeMap;

// ---- Names

pub const NAME_A17_BUILD: &str = "a17 arm build";
pub const NAME_A17_WORD: &str = "a17 word not finite";
pub const NAME_A17_SEL_BOOL: &str = "a17 sel not a bit";
pub const NAME_A17_SEL_GAP: &str = "a17 selected row below amax_T";
pub const NAME_A17_GAP_LINK: &str = "a17 gap off amax_T - key";
pub const NAME_A17_GAP_RANGE: &str = "a17 gap negative (Range24 wrap)";
pub const NAME_A17_SEL_SUM: &str = "a17 tile sel sum off 1";
pub const NAME_A17_RULE: &str = "a17 T_ST off the A17 rule";
pub const NAME_A17_OT_DECODE: &str = "a17 O_tail amax_T off 2^23 ex + mt";
pub const NAME_A17_OT_FIELDS: &str = "a17 O_tail ex or mt off its range";
pub const NAME_A17_OT_UP: &str = "a17 O_tail up off [mt > 0x600000]";
pub const NAME_A17_OT_NZ: &str = "a17 O_tail nz off [amax_T != 0]";
pub const NAME_A17_OT_SEL: &str = "a17 O_tail sel off a nonzero tile";
pub const NAME_A17_OT_ZERO: &str = "a17 O_tail zero flag on a nonzero tile or T_ST";
pub const NAME_A17_OT_UPPER: &str = "a17 O_tail a tile above 448 2^-T_ST";
pub const NAME_A17_OT_TIGHT: &str = "a17 O_tail selected tile off T_ST";
pub const NAME_A17_OT_TILE: &str = "a17 O_tail per-tile sel + z off 1";
pub const NAME_A17_OT_SUM: &str = "a17 O_tail tensor sum off 1";

// ---- Shape and budgets

/// The A17 gates and leaves carry this op and reference indices from here.
pub const A17_OP: LeanOp = LeanOp::A11;
pub const A17_REF0: u16 = 0xA170;

/// New atom `form.n_atoms() + j`: 3 cell columns, then the `amax_T` slice.
pub const A17_SEL: usize = 0;
pub const A17_GAP_LO: usize = 1;
pub const A17_GAP_HI: usize = 2;
pub const A17_AMAX: usize = 3;
pub const A17_CELLS: usize = 3;
pub const A17_ATOMS: usize = 4;
pub const A17_GATES: usize = 3;
pub const A17_LEAVES: usize = 2;
pub const A17_GAP_BITS: u8 = 24;

/// opt19 homes: the cells at column `zc + 2 + j` (past the slot column),
/// `amax_T` at `+128` of the scalar column (past the `s_T` slice at `+64`).
pub const A17_COL0: u64 = 2;
pub const A17_AMAX_SLICE: u64 = 2 * f8::ST_SLICE;

pub const A17_MAN_175: u32 = 0x0060_0000;
/// `e_raw = g - 135` for a normal key, `g = ex + [mt > 0x600000]`.
pub const A17_G_BIAS: i64 = 135;
/// `g >= 144` is `135 - g <= -9`: the low clamp of `s_T`.
pub const A17_G_SAT: i64 = A17_G_BIAS - f8::ST_MIN;

pub const N_CELLS_A17_DENSE: usize = N_CELLS_B3_DENSE + A17_CELLS;
pub const N_LOOKUPS_A17_DENSE: usize = N_LOOKUPS_B3_DENSE + A17_LEAVES;
pub const N_GATES_A17_DENSE: usize = N_GATES_B3_DENSE + A17_GATES;
pub const N_ATOMS_A17_DENSE: usize = OptForm::B3Dense.n_atoms() + A17_ATOMS;
pub const N_CELLS_A17_EMBED: usize = N_CELLS_B3_EMBED + A17_CELLS;
pub const N_LOOKUPS_A17_EMBED: usize = N_LOOKUPS_B3_EMBED + A17_LEAVES;
pub const N_GATES_A17_EMBED: usize = N_GATES_B3_EMBED + A17_GATES;
pub const N_ATOMS_A17_EMBED: usize = OptForm::B3Embed.n_atoms() + A17_ATOMS;
pub const A17_CELL_BUDGET: usize = 510;
pub const A17_LOOKUP_BUDGET: usize = 222;

/// `(atoms, lookups, gates)` of the opt19 kinds (dense, chunk 18, embed).
pub const A17_KIND_WANT: [(usize, usize, usize); 3] = [
    (N_ATOMS_A17_DENSE, N_LOOKUPS_A17_DENSE, N_GATES_A17_DENSE),
    (
        N_ATOMS_A17_DENSE,
        N_LOOKUPS_A17_DENSE,
        N_GATES_A17_DENSE + N_FAC_GATES + N_GAIN_FROZEN_GATES + N_PAD_GATES,
    ),
    (N_ATOMS_A17_EMBED, N_LOOKUPS_A17_EMBED, N_GATES_A17_EMBED),
];

const _: () = assert!(N_CELLS_A17_DENSE == 464 && N_CELLS_A17_DENSE <= A17_CELL_BUDGET);
const _: () = assert!(N_LOOKUPS_A17_DENSE == 222 && N_LOOKUPS_A17_DENSE <= A17_LOOKUP_BUDGET);
const _: () = assert!(N_ATOMS_A17_DENSE == 479 && N_GATES_A17_DENSE == 440);
const _: () = assert!(N_ATOMS_A17_EMBED == 548 && N_LOOKUPS_A17_EMBED == 253);
const _: () = assert!(N_ATOMS_A17_EMBED <= KC2_NF_MAX);
const _: () = assert!(A17_KIND_WANT[1].2 == 454 && A17_KIND_WANT[2].2 == 500);
const _: () = assert!(A17_KIND_WANT[1].2 <= KC2_G_MAX && A17_KIND_WANT[2].2 <= KC2_G_MAX);
const _: () = assert!(A17_AMAX_SLICE >= f8::ST_SLICE + f8::ST_SLICE);

// ---- O_tail region

pub const A17_OT_LOG: u32 = f8::ST_LOG;
pub const A17_OT_ROWS: usize = 1 << A17_OT_LOG;
/// The free O_tail range `[T_SCAL + 2^14, T_SCAL + 2^16)` holds the columns.
pub const A17_OT_BASE: u64 = f8::OTAIL_T_SCAL + 16_384;
pub const A17_OT_END_MAX: u64 = f8::OTAIL_T_SCAL + 65_536;

/// O_tail cell `c` is the column at [`a17_ot_col`]`(c)`.
pub const OTC_AMAX: usize = 0;
pub const OTC_EX: usize = 1;
pub const OTC_MT: usize = 2;
pub const OTC_UP: usize = 3;
pub const OTC_D: usize = 4;
pub const OTC_NZ: usize = 5;
pub const OTC_INV: usize = 6;
pub const OTC_SEL: usize = 7;
pub const OTC_Z: usize = 8;
pub const OTC_UB: usize = 9;
pub const OTC_W: usize = 10;
pub const A17_OT_CELLS: usize = 11;
/// O_tail check atoms: the public `T_ST` column, then cell `c` at `1 + c`.
pub const OTA_ST: usize = 0;
pub const A17_OT_ATOMS: usize = 1 + A17_OT_CELLS;
pub const A17_OT_GATES_TENSOR: usize = 13;
pub const A17_OT_GATES_TILE: usize = 14;
pub const A17_OT_LEAVES: usize = 5;

pub const fn a17_ot_col(cell: usize) -> u64 {
    A17_OT_BASE + (cell as u64) * (A17_OT_ROWS as u64)
}

pub const fn ot_atom(cell: usize) -> usize {
    1 + cell
}

/// Masks of a stand-alone A17 O_tail zero-check: past the 11 columns.
pub const A17_OT_MASK_BASE: u64 = a17_ot_col(A17_OT_CELLS + 1);

const _: () = assert!(A17_OT_BASE % (A17_OT_ROWS as u64) == 0);
const _: () = assert!(f8::OTAIL_T_ST + (A17_OT_ROWS as u64) <= A17_OT_BASE);
const _: () = assert!(a17_ot_col(A17_OT_CELLS) <= A17_OT_MASK_BASE);
const _: () = assert!(A17_OT_MASK_BASE < A17_OT_END_MAX);

// ---- Small helpers

fn fi(v: i64) -> B {
    if v >= 0 {
        B::from(v as u64)
    } else {
        -B::from(v.unsigned_abs())
    }
}

fn lin(a: usize) -> MonoKey {
    MonoKey::Lin(a as u16)
}

fn quad(a: usize, b: usize) -> MonoKey {
    MonoKey::Quad(a.min(b) as u16, a.max(b) as u16)
}

/// Like terms added, zeros dropped, keys ascending.
fn poly(terms: &[(MonoKey, B)]) -> QuadPoly {
    let mut m: BTreeMap<MonoKey, B> = BTreeMap::new();
    for &(k, c) in terms {
        *m.entry(k).or_insert_with(B::zero) += c;
    }
    QuadPoly {
        terms: m.into_iter().filter(|t| !t.1.is_zero()).collect(),
    }
}

fn affine(a: usize) -> AffineForm {
    AffineForm {
        terms: vec![(a as u16, B::one())],
        ..AffineForm::default()
    }
}

fn half() -> E {
    lift(B::from(2u64).inverse().unwrap_or_else(B::zero))
}

fn span_of(s: &AtomSpec) -> (u32, u64, u64) {
    (s.oracle, s.offset, s.offset + (1u64 << s.log_size))
}

// ---- Chunk side: homes and gates

/// Homes of the 3 A17 cell columns and of the `amax_T` slice of 1 chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct A17Homes {
    pub cells: [AtomHome; A17_CELLS],
    pub amax: AtomHome,
}

impl A17Homes {
    /// The opt19 homes; the masks must sit on the data oracle (zc column).
    pub fn opt19(place: &OptLeanPlacement, k: usize) -> Result<Self, String> {
        let data = place.cells.oracle;
        let sc = place.scalars[SC_C];
        if place.mask_oracle != data || sc.oracle != data {
            return Err(format!(
                "{NAME_A17_BUILD}: opt19 homes need the masks on the data oracle"
            ));
        }
        if sc.offset % (1u64 << k) != 0 || place.scalars[SC_ST].offset != sc.offset + f8::ST_SLICE {
            return Err(format!(
                "{NAME_A17_BUILD}: scalar column off the opt19 layout"
            ));
        }
        let col = 1u64 << k;
        let cells = std::array::from_fn(|j| AtomHome {
            oracle: data,
            offset: place.mask_base + (A17_COL0 + j as u64) * col,
        });
        Ok(A17Homes {
            cells,
            amax: AtomHome {
                oracle: data,
                offset: sc.offset + A17_AMAX_SLICE,
            },
        })
    }
}

/// [`attach_a17_gates_at`] on the opt19 homes of [`A17Homes::opt19`].
pub fn attach_a17_gates(circ: &mut OptLeanCircuit) -> Result<(), String> {
    let homes = A17Homes::opt19(&circ.place, circ.k)?;
    attach_a17_gates_at(circ, homes)
}

/// Add the 4 A17 atoms, 3 gates and 2 `Range(24)` leaves to a B.3 chunk.
pub fn attach_a17_gates_at(circ: &mut OptLeanCircuit, homes: A17Homes) -> Result<(), String> {
    let (form, k, tb) = (circ.form, circ.k, circ.place.st_top_bits);
    if !matches!(form, OptForm::B3Dense | OptForm::B3Embed) {
        return Err(format!("{NAME_A17_BUILD}: {form:?} is not a B.3 form"));
    }
    if circ.atoms.len() != form.n_atoms() {
        return Err(format!(
            "{NAME_A17_BUILD}: {} atoms, owed {}",
            circ.atoms.len(),
            form.n_atoms()
        ));
    }
    if circ.op_span(LeanOp::UnpW) != Some((0, 4)) {
        return Err(format!(
            "{NAME_A17_BUILD}: UnpW span {:?}",
            circ.op_span(LeanOp::UnpW)
        ));
    }
    let col = 1u64 << k;
    if homes.cells.iter().any(|h| h.offset % col != 0) || homes.amax.offset % (1u64 << tb) != 0 {
        return Err(format!("{NAME_A17_BUILD}: a home off its alignment"));
    }
    let mut new: Vec<AtomSpec> = homes
        .cells
        .iter()
        .map(|h| AtomSpec::column(h.oracle, h.offset, k))
        .collect();
    new.push(AtomSpec::top_slice(
        homes.amax.oracle,
        homes.amax.offset,
        tb,
    ));
    for (i, a) in new.iter().enumerate() {
        let (o, lo, hi) = span_of(a);
        let hit = circ.atoms.iter().chain(&new[..i]).any(|b| {
            let (ob, lb, hb) = span_of(b);
            ob == o && lb < hi && lo < hb
        });
        if hit {
            return Err(format!("{NAME_A17_BUILD}: A17 atom {i} overlaps an atom"));
        }
    }
    let a0 = form.n_atoms();
    let (sel, lo, hi, amax) = (
        a0 + A17_SEL,
        a0 + A17_GAP_LO,
        a0 + A17_GAP_HI,
        a0 + A17_AMAX,
    );
    let (one, p23, p24) = (B::one(), B::from(1u64 << 23), B::from(1u64 << 24));
    let gates = [
        (
            GateFam::Bool,
            poly(&[(lin(sel), one), (quad(sel, sel), -one)]),
        ),
        (
            GateFam::Split,
            poly(&[(quad(sel, lo), one), (quad(sel, hi), p24)]),
        ),
        (
            GateFam::Link,
            poly(&[
                (lin(lo), one),
                (lin(hi), p24),
                (lin(amax), -one),
                (lin(UNPW_E), p23),
                (lin(UNPW_F), one),
            ]),
        ),
    ];
    for (i, (fam, p)) in gates.into_iter().enumerate() {
        circ.order.push(CheckItem::Gate(circ.gates.len()));
        circ.gates.push(GateSpec {
            op: A17_OP,
            fam,
            ref_index: A17_REF0 + i as u16,
            sel: GateSel::All,
            poly: p,
        });
    }
    for (j, a) in [lo, hi].into_iter().enumerate() {
        circ.order.push(CheckItem::Lookup(circ.lookups.len()));
        circ.lookups.push(RgLookupSpec {
            op: A17_OP,
            ref_index: A17_REF0 + j as u16,
            kind: RgKind::Range(A17_GAP_BITS),
            key: affine(a),
            vals: Default::default(),
        });
    }
    circ.atoms.extend(new);
    Ok(())
}

/// The A17 site name of a chunk row refusal; `None` off the A17 checks.
pub fn a17_site(r: &RowRefusal) -> Option<&'static str> {
    if r.op != A17_OP || r.ref_index < A17_REF0 {
        return None;
    }
    match (r.site, r.ref_index - A17_REF0) {
        (RowSite::Gate(GateFam::Bool), 0) => Some(NAME_A17_SEL_BOOL),
        (RowSite::Gate(GateFam::Split), 1) => Some(NAME_A17_SEL_GAP),
        (RowSite::Gate(GateFam::Link), 2) => Some(NAME_A17_GAP_LINK),
        (RowSite::Range(A17_GAP_BITS), 0 | 1) => Some(NAME_A17_GAP_RANGE),
        _ => None,
    }
}

// ---- Chunk side: witness

/// The 3 A17 cells of 1 record row (canonical). No `Debug`: secret.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub struct A17RowCells {
    pub sel: u64,
    pub gap_lo: u64,
    pub gap_hi: u64,
}

impl A17RowCells {
    /// In atom order `sel`, `gap_lo`, `gap_hi`.
    pub fn atoms(&self) -> [u64; A17_CELLS] {
        [self.sel, self.gap_lo, self.gap_hi]
    }
}

/// The magnitude key `2^23 e + f` of an FP32 word (the `UnpW` cells).
pub fn a17_key(w_bits: u32) -> u32 {
    w_bits & 0x7FFF_FFFF
}

/// The cells of 1 row; total, so a forged `tile_amax_key` packs too.
pub fn pack_a17_row(w_bits: u32, tile_amax_key: u32, is_argmax: bool) -> A17RowCells {
    let gap = canon(B::from(u64::from(tile_amax_key)) - B::from(u64::from(a17_key(w_bits))));
    let mask = (1u64 << A17_GAP_BITS) - 1;
    A17RowCells {
        sel: u64::from(is_argmax),
        gap_lo: gap & mask,
        gap_hi: gap >> A17_GAP_BITS,
    }
}

/// 1 tile: its max key, the first row holding it, and the row cells.
#[derive(Clone, PartialEq, Eq)]
pub struct A17TileWitness {
    pub amax_key: u32,
    pub argmax: usize,
    pub rows: Vec<A17RowCells>,
}

pub fn pack_a17_tile(w_bits: &[u32]) -> Result<A17TileWitness, String> {
    if w_bits.is_empty() {
        return Err(format!("{NAME_A17_BUILD}: an empty tile"));
    }
    if let Some(x) = w_bits.iter().position(|&w| a17_key(w) >= 0x7F80_0000) {
        return Err(format!("{NAME_A17_WORD}: tile row {x}"));
    }
    let amax_key = w_bits.iter().map(|&w| a17_key(w)).max().unwrap_or(0);
    let argmax = w_bits
        .iter()
        .position(|&w| a17_key(w) == amax_key)
        .unwrap_or(0);
    let rows = w_bits
        .iter()
        .enumerate()
        .map(|(x, &w)| pack_a17_row(w, amax_key, x == argmax));
    Ok(A17TileWitness {
        amax_key,
        argmax,
        rows: rows.collect(),
    })
}

/// The cells of `2^k` rows in `2^top_bits` tiles and the tile max keys.
pub fn pack_a17_chunk(
    w_bits: &[u32],
    top_bits: u32,
) -> Result<(Vec<A17RowCells>, Vec<u32>), String> {
    let n = w_bits.len();
    if !n.is_power_of_two() || top_bits >= usize::BITS || (1usize << top_bits) > n {
        return Err(format!("{NAME_A17_BUILD}: {n} rows in 2^{top_bits} tiles"));
    }
    let (mut rows, mut amax) = (Vec::with_capacity(n), Vec::with_capacity(1 << top_bits));
    for tile in w_bits.chunks(n >> top_bits) {
        let t = pack_a17_tile(tile)?;
        rows.extend(t.rows);
        amax.push(t.amax_key);
    }
    Ok((rows, amax))
}

// ---- Chunk side: `sum_tile sel = 1`

/// `2^(k - tb) <sel, eq(([1/2]^(k - tb), rho_t), .)> = 1`: that is
/// `sum_t eq(rho_t, t) S_t = 1`, so `S_t = 1` on every tile but with
/// probability `tb / |GF(p^3)|`. 2 halves on the top row coordinate.
pub fn a17_sel_sum_claim(
    homes: &A17Homes,
    k: usize,
    top_bits: u32,
    rho_t: &[E],
) -> Result<LinClaim<E>, String> {
    let tb = top_bits as usize;
    if k == 0 || k > 26 || tb > k || rho_t.len() != tb {
        return Err(format!(
            "{NAME_A17_SEL_SUM}: k = {k}, {} of {tb} coordinates",
            rho_t.len()
        ));
    }
    let mut point = vec![half(); k - tb];
    point.extend_from_slice(rho_t);
    let r = point[k - 1];
    if r.is_zero() || r == E::one() {
        return Err(format!("{NAME_A17_SEL_SUM}: a top coordinate of 0 or 1"));
    }
    let c = lift(B::from(1u64 << (k - tb)));
    let h = homes.cells[A17_SEL];
    let pt = point[..k - 1].to_vec();
    let term = |offset: u64, coef: E| LinTerm {
        oracle: h.oracle,
        offset,
        log_size: (k - 1) as u32,
        point: pt.clone(),
        coef,
    };
    let terms = vec![
        term(h.offset, c * (E::one() - r)),
        term(h.offset + (1u64 << (k - 1)), c * r),
    ];
    Ok(LinClaim {
        terms,
        value: E::one(),
    }
    .canonical())
}

/// The claim rebuilt from the public `rho_t` must equal `claim`.
pub fn check_a17_sel_sum_claim(
    claim: &LinClaim<E>,
    homes: &A17Homes,
    k: usize,
    top_bits: u32,
    rho_t: &[E],
) -> Result<(), String> {
    if a17_sel_sum_claim(homes, k, top_bits, rho_t)? != *claim {
        return Err(format!(
            "{NAME_A17_SEL_SUM}: the claim is not the rebuilt one"
        ));
    }
    Ok(())
}

/// `sum_t coef_t <cells, eq(point_t, .)>` of a claim on clear cells.
pub fn a17_lin_lhs(claim: &LinClaim<E>, cell: &dyn Fn(u32, u64) -> B) -> Result<E, String> {
    let mut s = E::zero();
    for t in &claim.terms {
        if t.point.len() != t.log_size as usize || t.log_size > 26 {
            return Err(format!(
                "{NAME_A17_BUILD}: a term of {} coordinates",
                t.point.len()
            ));
        }
        let col: Vec<B> = (0..1u64 << t.log_size)
            .map(|i| cell(t.oracle, t.offset + i))
            .collect();
        let v = table_mle::<E>(&col, &t.point)
            .ok_or_else(|| format!("{NAME_A17_BUILD}: a term off its table"))?;
        s += t.coef * v;
    }
    Ok(s)
}

/// Clear twin of the claim: every tile of `sel` sums to 1 in the field.
pub fn verify_a17_sel_sums(sel: &[B], top_bits: u32) -> Result<(), String> {
    let n = sel.len();
    if !n.is_power_of_two() || top_bits >= usize::BITS || (1usize << top_bits) > n {
        return Err(format!("{NAME_A17_BUILD}: {n} rows in 2^{top_bits} tiles"));
    }
    for (t, tile) in sel.chunks(n >> top_bits).enumerate() {
        if tile.iter().fold(B::zero(), |a, &x| a + x) != B::one() {
            return Err(format!("{NAME_A17_SEL_SUM}: tile {t}"));
        }
    }
    Ok(())
}

// ---- The A17 rule in clear (reference and twin)

/// 1 `s_T` per tensor (D32) or 1 per tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScaleGrain {
    TensorWide,
    PerTile,
}

/// The grain in force (D32).
pub const A17_GRAIN_D32: ScaleGrain = ScaleGrain::TensorWide;

/// `g = ex + [mt > 0x600000]` of a key: `e_raw = g - 135` on a normal key.
pub fn a17_g_of_key(key: u32) -> i64 {
    i64::from(key >> 23) + i64::from(key & 0x007F_FFFF > A17_MAN_175)
}

/// The in-proof scale of a nonzero key: `clamp(135 - g, -9, 126)`.
pub fn a17_st_of_g(g: i64) -> i64 {
    (A17_G_BIAS - g).clamp(f8::ST_MIN, f8::ST_MAX)
}

/// The A17 exponent `e_T` of a tile key; `None` on an all-zero tile.
pub fn a17_exp_of_key(key: u32) -> Result<Option<i32>, String> {
    if key >> 31 != 0 {
        return Err(format!("{NAME_A17_WORD}: a signed key"));
    }
    a17::ue8m0_from_fp32_bits(key).map_err(|e| format!("{NAME_A17_WORD}: {}", e.name()))
}

/// `s_T = clamp(-e_T, -9, 126)` of a tile key; 0 on an all-zero tile.
pub fn a17_st_of_key(key: u32) -> Result<i64, String> {
    Ok(a17_exp_of_key(key)?.map_or(0, |e| (-i64::from(e)).clamp(f8::ST_MIN, f8::ST_MAX)))
}

/// The `T_ST` rows of each of the 57 tensors, ascending.
pub fn a17_tensor_tiles(tile_map: &[Option<u8>]) -> Result<Vec<Vec<usize>>, String> {
    if tile_map.len() != A17_OT_ROWS {
        return Err(format!(
            "{NAME_A17_BUILD}: tile map of {} cells",
            tile_map.len()
        ));
    }
    let mut tiles = vec![Vec::new(); f8::N_SCALES];
    for (t, m) in tile_map.iter().enumerate() {
        if let Some(i) = *m {
            let i = usize::from(i);
            if i >= f8::N_SCALES {
                return Err(format!("{NAME_A17_BUILD}: tile {t} of tensor {i}"));
            }
            tiles[i].push(t);
        }
    }
    Ok(tiles)
}

/// `s_T = clamp(-e_max, -9, 126)` of each tensor over its tile keys.
pub fn a17_tensor_scales(
    tile_amax_keys: &[u32],
    tile_map: &[Option<u8>],
) -> Result<[i32; f8::N_SCALES], String> {
    let tiles = a17_tensor_tiles(tile_map)?;
    if tile_amax_keys.len() != A17_OT_ROWS {
        return Err(format!(
            "{NAME_A17_BUILD}: {} tile keys",
            tile_amax_keys.len()
        ));
    }
    let mut out = [0i32; f8::N_SCALES];
    for (i, v) in tiles.iter().enumerate() {
        if v.is_empty() {
            return Err(format!("{NAME_A17_BUILD}: tensor {i} has no tile"));
        }
        for &t in v {
            a17_exp_of_key(tile_amax_keys[t]).map_err(|e| format!("{e} (tile {t})"))?;
        }
        let top = v.iter().map(|&t| tile_amax_keys[t]).max().unwrap_or(0);
        out[i] = a17_st_of_key(top)? as i32;
    }
    Ok(out)
}

/// The public `T_ST` column of `pub_st`: 0 off the real tiles.
pub fn a17_column_of_scales(
    pub_st: &[i32; f8::N_SCALES],
    tile_map: &[Option<u8>],
) -> Result<Vec<i64>, String> {
    a17_tensor_tiles(tile_map)?;
    Ok(tile_map
        .iter()
        .map(|m| m.map_or(0, |i| i64::from(pub_st[usize::from(i)])))
        .collect())
}

/// The `T_ST` column the A17 rule owes at `grain`.
pub fn a17_t_st_column(
    tile_amax_keys: &[u32],
    tile_map: &[Option<u8>],
    grain: ScaleGrain,
) -> Result<Vec<i64>, String> {
    match grain {
        ScaleGrain::TensorWide => {
            a17_column_of_scales(&a17_tensor_scales(tile_amax_keys, tile_map)?, tile_map)
        }
        ScaleGrain::PerTile => {
            a17_tensor_tiles(tile_map)?;
            if tile_amax_keys.len() != A17_OT_ROWS {
                return Err(format!(
                    "{NAME_A17_BUILD}: {} tile keys",
                    tile_amax_keys.len()
                ));
            }
            let st = |t: usize, m: &Option<u8>| match m {
                Some(_) => a17_st_of_key(tile_amax_keys[t]).map_err(|e| format!("{e} (tile {t})")),
                None => Ok(0),
            };
            tile_map.iter().enumerate().map(|(t, m)| st(t, m)).collect()
        }
    }
}

/// Clear twin, tensor-wide (D32): `pub_st` is the A17 scale of every
/// tensor over `tile_amax_keys` (`T_ST` order, `2^11` cells).
pub fn verify_a17_otail(
    tile_amax_keys: &[u32],
    pub_st: &[i32; f8::N_SCALES],
    tile_map: &[Option<u8>],
) -> Result<(), String> {
    let want = a17_tensor_scales(tile_amax_keys, tile_map)?;
    match (0..f8::N_SCALES).find(|&i| want[i] != pub_st[i]) {
        Some(i) => Err(format!("{NAME_A17_RULE}: tensor {i} T_ST {}", pub_st[i])),
        None => Ok(()),
    }
}

/// Clear twin at either grain on the whole `T_ST` column.
pub fn verify_a17_otail_column(
    tile_amax_keys: &[u32],
    t_st: &[i64],
    tile_map: &[Option<u8>],
    grain: ScaleGrain,
) -> Result<(), String> {
    let want = a17_t_st_column(tile_amax_keys, tile_map, grain)?;
    if t_st.len() != want.len() {
        return Err(format!(
            "{NAME_A17_BUILD}: T_ST column of {} cells",
            t_st.len()
        ));
    }
    match (0..want.len()).find(|&t| want[t] != t_st[t]) {
        Some(t) => Err(format!("{NAME_A17_RULE}: T_ST cell {t} holds {}", t_st[t])),
        None => Ok(()),
    }
}

// ---- O_tail side: the in-proof check set

/// The public row set of an O_tail gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OtRows {
    /// The real tiles.
    Real,
    /// Real tiles with `T_ST != -9`.
    Upper,
    /// Real tiles with `-9 < T_ST < 126`.
    Mid,
    /// Real tiles with `T_ST = -9`.
    SatLo,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct A17OtGate {
    pub name: &'static str,
    pub rows: OtRows,
    pub poly: QuadPoly,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct A17OtLeaf {
    pub name: &'static str,
    pub bits: u8,
    pub key: AffineForm,
}

/// The first O_tail check a row fails (no value: the cells are secret).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct A17OtRefusal {
    pub row: usize,
    pub name: &'static str,
    pub item: CheckItem,
}

/// The A17 checks of the O_tail rows at 1 public `T_ST` column.
#[derive(Clone, Debug)]
pub struct A17OtailChecks {
    pub grain: ScaleGrain,
    pub atoms: Vec<AtomSpec>,
    pub gates: Vec<A17OtGate>,
    pub leaves: Vec<A17OtLeaf>,
    pub order: Vec<CheckItem>,
    rows: [Vec<bool>; 4],
}

fn rows_ix(r: OtRows) -> usize {
    match r {
        OtRows::Real => 0,
        OtRows::Upper => 1,
        OtRows::Mid => 2,
        OtRows::SatLo => 3,
    }
}

impl A17OtailChecks {
    pub fn on(&self, r: OtRows, t: usize) -> bool {
        self.rows[rows_ix(r)].get(t).copied().unwrap_or(false)
    }

    /// The table selector of `r`; `None` when it keeps no row.
    pub fn selector(&self, r: OtRows) -> Option<Selector> {
        let v = &self.rows[rows_ix(r)];
        v.iter().any(|&b| b).then(|| {
            Selector::Table(
                v.iter()
                    .map(|&b| if b { E::one() } else { E::zero() })
                    .collect(),
            )
        })
    }

    /// The gates whose row set is not empty, in gate order.
    pub fn live_gates(&self) -> Vec<usize> {
        (0..self.gates.len())
            .filter(|&i| self.selector(self.gates[i].rows).is_some())
            .collect()
    }

    /// The `deg5_zc` gates of [`Self::live_gates`].
    pub fn zc_gates(&self) -> Vec<Gate> {
        self.live_gates()
            .into_iter()
            .map(|i| {
                let g = &self.gates[i];
                Gate {
                    terms: g.poly.monos(),
                    sel: self.selector(g.rows),
                }
            })
            .collect()
    }

    /// The leaves as RG specs (op `OTail`, reference `A17_REF0 + j`).
    pub fn rg_leaves(&self) -> Vec<RgLookupSpec> {
        let spec = |(j, l): (usize, &A17OtLeaf)| RgLookupSpec {
            op: LeanOp::OTail,
            ref_index: A17_REF0 + j as u16,
            kind: RgKind::Range(l.bits),
            key: l.key.clone(),
            vals: Default::default(),
        };
        self.leaves.iter().enumerate().map(spec).collect()
    }

    /// Row `t` in check order; the count of checks in force.
    pub fn check_row(&self, t: usize, atom: &dyn Fn(usize) -> B) -> Result<usize, A17OtRefusal> {
        let mut n = 0;
        for &item in &self.order {
            let (name, ok) = match item {
                CheckItem::Gate(i) => {
                    let g = &self.gates[i];
                    if !self.on(g.rows, t) {
                        continue;
                    }
                    (g.name, g.poly.eval(atom).is_zero())
                }
                CheckItem::Lookup(j) => {
                    let l = &self.leaves[j];
                    (l.name, canon(l.key.eval(atom, false)) >> l.bits == 0)
                }
            };
            if !ok {
                return Err(A17OtRefusal { row: t, name, item });
            }
            n += 1;
        }
        Ok(n)
    }

    /// Every row on the cells and the public column.
    pub fn check_all(
        &self,
        cells: &[[u64; A17_OT_CELLS]],
        t_st: &[i64],
    ) -> Result<usize, A17OtRefusal> {
        let bad = A17OtRefusal {
            row: usize::MAX,
            name: NAME_A17_BUILD,
            item: CheckItem::Gate(0),
        };
        if cells.len() != A17_OT_ROWS || t_st.len() != A17_OT_ROWS {
            return Err(bad);
        }
        let mut n = 0;
        for t in 0..A17_OT_ROWS {
            let (c, s) = (&cells[t], fi(t_st[t]));
            n += self.check_row(t, &|a| if a == OTA_ST { s } else { B::from(c[a - 1]) })?;
        }
        Ok(n)
    }
}

/// The tensors of the map; the column in domain (0 off the real tiles),
/// and 1 scale per tensor at the tensor-wide grain.
fn check_ot_column(
    t_st: &[i64],
    tile_map: &[Option<u8>],
    grain: ScaleGrain,
) -> Result<Vec<Vec<usize>>, String> {
    let tiles = a17_tensor_tiles(tile_map)?;
    if t_st.len() != A17_OT_ROWS {
        return Err(format!(
            "{NAME_A17_BUILD}: T_ST column of {} cells",
            t_st.len()
        ));
    }
    for (t, (&s, m)) in t_st.iter().zip(tile_map).enumerate() {
        let ok = if m.is_some() {
            (f8::ST_MIN..=f8::ST_MAX).contains(&s)
        } else {
            s == 0
        };
        if !ok {
            return Err(format!("{NAME_A17_BUILD}: T_ST cell {t} holds {s}"));
        }
    }
    if grain == ScaleGrain::TensorWide {
        for (i, v) in tiles.iter().enumerate() {
            let Some(&t0) = v.first() else {
                return Err(format!("{NAME_A17_BUILD}: tensor {i} has no tile"));
            };
            if v.iter().any(|&t| t_st[t] != t_st[t0]) {
                return Err(format!("{NAME_A17_BUILD}: tensor {i} holds 2 scales"));
            }
        }
    }
    Ok(tiles)
}

/// The O_tail checks at the public column `t_st` (`T_ST` order).
pub fn build_a17_otail_checks(
    t_st: &[i64],
    tile_map: &[Option<u8>],
    grain: ScaleGrain,
) -> Result<A17OtailChecks, String> {
    check_ot_column(t_st, tile_map, grain)?;
    let (lo, hi) = (f8::ST_MIN, f8::ST_MAX);
    let real: Vec<bool> = tile_map.iter().map(Option::is_some).collect();
    let pick = |f: &dyn Fn(i64) -> bool| -> Vec<bool> {
        (0..A17_OT_ROWS).map(|t| real[t] && f(t_st[t])).collect()
    };
    let rows = [
        real.clone(),
        pick(&|s| s != lo),
        pick(&|s| lo < s && s < hi),
        pick(&|s| s == lo),
    ];
    let a = ot_atom;
    let (st, amax, ex, mt, up) = (OTA_ST, a(OTC_AMAX), a(OTC_EX), a(OTC_MT), a(OTC_UP));
    let (d, nz, inv, sel, z) = (a(OTC_D), a(OTC_NZ), a(OTC_INV), a(OTC_SEL), a(OTC_Z));
    let (ub, w) = (a(OTC_UB), a(OTC_W));
    let (one, two, p23) = (B::one(), B::from(2u64), B::from(1u64 << 23));
    let man = B::from(u64::from(A17_MAN_175));
    let (c135, c144) = (fi(A17_G_BIAS), fi(A17_G_SAT));
    let gate = |name, rows, terms: &[(MonoKey, B)]| A17OtGate {
        name,
        rows,
        poly: poly(terms),
    };
    use OtRows::{Mid, Real, SatLo, Upper};
    let mut gates = vec![
        gate(
            NAME_A17_OT_DECODE,
            Real,
            &[(lin(amax), one), (lin(ex), -p23), (lin(mt), -one)],
        ),
        gate(
            NAME_A17_OT_UP,
            Real,
            &[(lin(up), one), (quad(up, up), -one)],
        ),
        gate(
            NAME_A17_OT_UP,
            Real,
            &[
                (lin(d), one),
                (quad(up, mt), -two),
                (lin(up), two * man + one),
                (lin(mt), one),
                (MonoKey::One, -man),
            ],
        ),
        gate(
            NAME_A17_OT_NZ,
            Real,
            &[(quad(amax, inv), one), (lin(nz), -one)],
        ),
        gate(
            NAME_A17_OT_NZ,
            Real,
            &[(lin(amax), one), (quad(amax, nz), -one)],
        ),
        gate(
            NAME_A17_OT_SEL,
            Real,
            &[(lin(sel), one), (quad(sel, sel), -one)],
        ),
        gate(
            NAME_A17_OT_SEL,
            Real,
            &[(lin(sel), one), (quad(sel, nz), -one)],
        ),
        gate(NAME_A17_OT_ZERO, Real, &[(lin(z), one), (quad(z, z), -one)]),
        gate(NAME_A17_OT_ZERO, Real, &[(quad(z, amax), one)]),
        gate(NAME_A17_OT_ZERO, Real, &[(quad(z, st), one)]),
        gate(
            NAME_A17_OT_UPPER,
            Upper,
            &[
                (lin(ub), one),
                (MonoKey::One, -c135),
                (lin(ex), one),
                (lin(up), one),
                (lin(st), one),
            ],
        ),
        gate(
            NAME_A17_OT_TIGHT,
            Mid,
            &[
                (lin(sel), c135),
                (quad(sel, ex), -one),
                (quad(sel, up), -one),
                (quad(sel, st), -one),
            ],
        ),
        gate(
            NAME_A17_OT_TIGHT,
            SatLo,
            &[
                (lin(w), one),
                (quad(sel, ex), -one),
                (quad(sel, up), -one),
                (lin(sel), c144),
            ],
        ),
    ];
    if grain == ScaleGrain::PerTile {
        gates.push(gate(
            NAME_A17_OT_TILE,
            Real,
            &[(lin(sel), one), (lin(z), one), (MonoKey::One, -one)],
        ));
    }
    let leaf = |name, bits, at| A17OtLeaf {
        name,
        bits,
        key: affine(at),
    };
    let leaves = vec![
        leaf(NAME_A17_OT_FIELDS, 8, ex),
        leaf(NAME_A17_OT_FIELDS, 23, mt),
        leaf(NAME_A17_OT_UP, 23, d),
        leaf(NAME_A17_OT_UPPER, 8, ub),
        leaf(NAME_A17_OT_TIGHT, 8, w),
    ];
    let (g, l) = (CheckItem::Gate, CheckItem::Lookup);
    let mut order: Vec<CheckItem> = (0..10).map(g).collect();
    order.extend([l(0), l(1), l(2), g(10), l(3), g(11), g(12), l(4)]);
    if grain == ScaleGrain::PerTile {
        order.push(g(13));
    }
    let mut atoms = vec![AtomSpec::top_slice(
        f8::ORACLE_TAIL,
        f8::OTAIL_T_ST,
        A17_OT_LOG,
    )];
    atoms.extend(
        (0..A17_OT_CELLS)
            .map(|c| AtomSpec::column(f8::ORACLE_TAIL, a17_ot_col(c), A17_OT_LOG as usize)),
    );
    Ok(A17OtailChecks {
        grain,
        atoms,
        gates,
        leaves,
        order,
        rows,
    })
}

/// The O_tail cells of every `T_ST` row; total on in-domain inputs, so a
/// forged `t_st` packs too. `amax_T` is copied on every row (the tie).
pub fn pack_a17_otail(
    tile_amax_keys: &[u32],
    t_st: &[i64],
    tile_map: &[Option<u8>],
    grain: ScaleGrain,
) -> Result<Vec<[u64; A17_OT_CELLS]>, String> {
    let tiles = a17_tensor_tiles(tile_map)?;
    if tile_amax_keys.len() != A17_OT_ROWS || t_st.len() != A17_OT_ROWS {
        return Err(format!("{NAME_A17_BUILD}: O_tail inputs off 2^11 cells"));
    }
    let key = |t: usize| tile_amax_keys[t];
    if let Some(t) = (0..A17_OT_ROWS).find(|&t| tile_map[t].is_some() && key(t) >= 0x7F80_0000) {
        return Err(format!("{NAME_A17_WORD}: tile {t}"));
    }
    let (mut sel, mut z) = (vec![false; A17_OT_ROWS], vec![false; A17_OT_ROWS]);
    match grain {
        ScaleGrain::PerTile => {
            for t in (0..A17_OT_ROWS).filter(|&t| tile_map[t].is_some()) {
                sel[t] = key(t) != 0;
                z[t] = key(t) == 0;
            }
        }
        ScaleGrain::TensorWide => {
            for v in &tiles {
                let top = v.iter().map(|&t| key(t)).max().unwrap_or(0);
                if top == 0 {
                    v.iter().for_each(|&t| z[t] = true);
                } else if let Some(&t) = v.iter().find(|&&t| key(t) == top) {
                    sel[t] = true;
                }
            }
        }
    }
    let mut out = vec![[0u64; A17_OT_CELLS]; A17_OT_ROWS];
    for (t, c) in out.iter_mut().enumerate() {
        let k = key(t);
        c[OTC_AMAX] = u64::from(k);
        if tile_map[t].is_none() {
            continue;
        }
        let (ex, mt) = (k >> 23, k & 0x007F_FFFF);
        let up = mt > A17_MAN_175;
        let (g, s) = (a17_g_of_key(k), t_st[t]);
        c[OTC_EX] = u64::from(ex);
        c[OTC_MT] = u64::from(mt);
        c[OTC_UP] = u64::from(up);
        c[OTC_D] = u64::from(if up {
            mt - A17_MAN_175 - 1
        } else {
            A17_MAN_175 - mt
        });
        c[OTC_NZ] = u64::from(k != 0);
        c[OTC_INV] = B::from(u64::from(k)).inverse().map_or(0, canon);
        c[OTC_SEL] = u64::from(sel[t]);
        c[OTC_Z] = u64::from(z[t]);
        c[OTC_UB] = if s != f8::ST_MIN {
            canon(fi(A17_G_BIAS - g - s))
        } else {
            0
        };
        c[OTC_W] = if s == f8::ST_MIN && sel[t] {
            canon(fi(g - A17_G_SAT))
        } else {
            0
        };
    }
    Ok(out)
}

/// Aligned blocks `(first row, log size)` that tile each tensor's rows.
pub fn a17_tensor_blocks(tile_map: &[Option<u8>]) -> Result<Vec<Vec<(u64, u32)>>, String> {
    let tiles = a17_tensor_tiles(tile_map)?;
    let mut out = Vec::with_capacity(tiles.len());
    for (i, v) in tiles.iter().enumerate() {
        if v.is_empty() {
            return Err(format!("{NAME_A17_BUILD}: tensor {i} has no tile"));
        }
        let mut bl = Vec::new();
        let mut j = 0;
        while j < v.len() {
            let mut e = j + 1;
            while e < v.len() && v[e] == v[e - 1] + 1 {
                e += 1;
            }
            let (mut a, b) = (v[j] as u64, v[e - 1] as u64 + 1);
            while a < b {
                let mut s = 0u32;
                while a % (2u64 << s) == 0 && a + (2u64 << s) <= b {
                    s += 1;
                }
                bl.push((a, s));
                a += 1u64 << s;
            }
            j = e;
        }
        out.push(bl);
    }
    Ok(out)
}

/// `sum_i omega_i (sum sel + n_i^-1 sum z over tensor i) = sum_i omega_i`:
/// per tensor 1 selected tile, or `z` on all `n_i` tiles (all zero).
pub fn a17_tensor_sum_claim(tile_map: &[Option<u8>], omega: &[E]) -> Result<LinClaim<E>, String> {
    let blocks = a17_tensor_blocks(tile_map)?;
    if omega.len() != f8::N_SCALES || omega.iter().any(|w| w.is_zero()) {
        return Err(format!(
            "{NAME_A17_OT_SUM}: {} weights, 57 nonzero owed",
            omega.len()
        ));
    }
    let (sel_at, z_at, h) = (a17_ot_col(OTC_SEL), a17_ot_col(OTC_Z), half());
    let mut terms = Vec::new();
    let mut value = E::zero();
    for (i, bl) in blocks.iter().enumerate() {
        let n: u64 = bl.iter().map(|&(_, s)| 1u64 << s).sum();
        let inv_n = lift(B::from(n).inverse().unwrap_or_else(B::zero));
        for &(o, s) in bl {
            let c = omega[i] * lift(B::from(1u64 << s));
            let term = |at: u64, coef: E| LinTerm {
                oracle: f8::ORACLE_TAIL,
                offset: at + o,
                log_size: s,
                point: vec![h; s as usize],
                coef,
            };
            terms.push(term(sel_at, c));
            terms.push(term(z_at, c * inv_n));
        }
        value += omega[i];
    }
    Ok(LinClaim { terms, value }.canonical())
}

/// Clear twin of [`a17_tensor_sum_claim`] on the O_tail cells.
pub fn verify_a17_tensor_sums(
    cells: &[[u64; A17_OT_CELLS]],
    tile_map: &[Option<u8>],
) -> Result<(), String> {
    let tiles = a17_tensor_tiles(tile_map)?;
    if cells.len() != A17_OT_ROWS {
        return Err(format!("{NAME_A17_BUILD}: {} O_tail rows", cells.len()));
    }
    for (i, v) in tiles.iter().enumerate() {
        let inv_n = B::from(v.len() as u64).inverse().unwrap_or_else(B::zero);
        let s = v.iter().fold(B::zero(), |a, &t| {
            a + B::from(cells[t][OTC_SEL]) + B::from(cells[t][OTC_Z]) * inv_n
        });
        if v.is_empty() || s != B::one() {
            return Err(format!("{NAME_A17_OT_SUM}: tensor {i}"));
        }
    }
    Ok(())
}

/// The `amax_T` tie of chunk `idx`: the chunk slice term and the O_tail
/// term, both at `pt` (the top coordinates of the chunk tie point) with
/// weight `gamma`; the first joins the chunk tie, the second the end tie.
pub fn a17_amax_tie_terms(
    idx: usize,
    chunk_amax: AtomHome,
    pt: &[E],
    gamma: E,
) -> Result<[LinTerm<E>; 2], String> {
    let g = f8::chunk_geo(idx).ok_or_else(|| format!("{NAME_A17_BUILD}: no chunk {idx}"))?;
    if pt.len() != g.top_bits as usize || gamma.is_zero() {
        return Err(format!(
            "{NAME_A17_BUILD}: chunk {idx} tie of {} coordinates",
            pt.len()
        ));
    }
    let term = |oracle: u32, offset: u64| LinTerm {
        oracle,
        offset,
        log_size: g.top_bits,
        point: pt.to_vec(),
        coef: gamma,
    };
    let end = a17_ot_col(OTC_AMAX) + f8::ST_SLICE * idx as u64;
    Ok([
        term(chunk_amax.oracle, chunk_amax.offset),
        term(f8::ORACLE_TAIL, end),
    ])
}

/// Every leaf width of the arm is a block of the shared range table.
pub fn a17_widths_shared() -> bool {
    [A17_GAP_BITS, 8, 23]
        .iter()
        .all(|b| RG_RANGE_WIDTHS.contains(b))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fasr_next::ft_stack::masked::ftm_k;
    use crate::goldilocks::ext_from_coords;
    use crate::tv::bwd_e4m3_ref as bwd;
    use crate::tv::deg5_zc::{resolve_plan, MaskPlan, ZcStatement};
    use crate::tv::fp32_rne_ref::{self as r, AdamHyper};
    use crate::tv::gl;
    use crate::tv::opt_lean_gates::{
        build_opt_b3_dense_circuit, build_opt_b3_embed_circuit, build_opt_lean_circuit, DecayMode,
        RowSet, TvOptLeanPubs, BR_G_SCAT,
    };
    use crate::tv::opt_lean_ref::{self as lr, LeanParamRecord, StepIn};
    use crate::tv::SplitMix;
    use std::sync::OnceLock;

    const K: usize = 6;
    const ROWS: usize = 1 << K;
    const TB: u32 = 2;
    const TILE: usize = ROWS >> TB;
    const DATA: u32 = 0x8FFF;
    const MASK: u32 = 15;
    const O19: u32 = 5;
    const GL_P: u64 = 0xFFFF_FFFF_0000_0001;
    const SIGN: u32 = 0x8000_0000;
    const RECIPE: (f32, f32, f32, f32, f32) = (3e-4, 0.1, 0.9, 0.95, 1e-8);
    /// Tile 0 max: `mant == 0x600000` exactly, `e = -15`.
    const KEY_T0: u32 = (120 << 23) | A17_MAN_175;
    /// Tile 1 max, twice: `mant == 0x600001`, `e = -13`.
    const KEY_T1: u32 = (121 << 23) | (A17_MAN_175 + 1);
    /// Tile 2 max, with `KEY_T2 - 1` on an earlier row.
    const KEY_T2: u32 = (119 << 23) | 0x0012_3457;
    const T0_ARG: usize = 5;
    const T1_DUP: [usize; 2] = [2, 11];
    const T2_NEXT: usize = 3;
    const T2_ARG: usize = 9;
    const S_T: i32 = 13;

    fn hyper(t: u32) -> AdamHyper {
        let (lr_, wd, b1, b2, eps) = RECIPE;
        r::adam_hyper(
            t,
            lr_.to_bits(),
            wd.to_bits(),
            b1.to_bits(),
            b2.to_bits(),
            eps.to_bits(),
        )
        .expect("hyper")
    }

    fn pubs() -> TvOptLeanPubs {
        TvOptLeanPubs::from_device_words(&hyper(2).words()).expect("8 words")
    }

    fn rw(r: &mut SplitMix, elo: u32, ehi: u32, signed: bool) -> u32 {
        let e = elo + r.below(u64::from(ehi - elo + 1)) as u32;
        let s = if signed { r.below(2) as u32 } else { 0 };
        (s << 31) | (e << 23) | r.below(1 << 23) as u32
    }

    fn rand_e(r: &mut SplitMix) -> E {
        ext_from_coords(std::array::from_fn(|_| B::from(r.below(GL_P))))
    }

    fn b3_atoms_of(form: OptForm, rec: &LeanParamRecord) -> Vec<u64> {
        let a = &rec.atoms;
        let mut v = rec.cells.clone();
        v.extend([
            a.w, a.m, a.v, a.g, a.w_next, a.m_next, a.v_next, a.g_sq, a.w8_code, a.w8_field,
        ]);
        if form == OptForm::B3Embed {
            v.push(a.g_scat);
        }
        v.extend([a.c, a.c_e, a.c_f, a.s_t]);
        v
    }

    fn pack_rec(form: OptForm, r: &mut SplitMix, w: u32, st: &StepIn) -> LeanParamRecord {
        let embed = form == OptForm::B3Embed;
        let gi = |n: i64, e_g: i32| lr::GradInt {
            n: gl::from_i64(n),
            e_g,
        };
        for _ in 0..1000 {
            let (m, v) = (rw(r, 95, 118, true), rw(r, 70, 105, false));
            let g = gi(r.signed(1 << 20), -30);
            let g_scat = if embed {
                Some(gi(r.signed(1 << 20), -30))
            } else {
                None
            };
            let p = lr::B3ParamIn {
                w,
                m,
                v,
                g,
                g_scat,
                dmask: true,
            };
            if let Ok(rec) = lr::pack_b3_record(&p, (0, 0), st) {
                return rec;
            }
        }
        let z = gi(0, 0);
        let p = lr::B3ParamIn {
            w,
            m: 0,
            v: 0,
            g: z,
            g_scat: embed.then_some(z),
            dmask: true,
        };
        match lr::pack_b3_record(&p, (0, 0), st) {
            Ok(rec) => rec,
            Err(_) => panic!("{form:?}: a record does not pack"),
        }
    }

    fn test_homes(form: OptForm) -> A17Homes {
        let col = |j: usize| (j as u64) << K;
        let base = form.n_cells() + form.n_bridge() + 4;
        A17Homes {
            cells: std::array::from_fn(|j| AtomHome {
                oracle: DATA,
                offset: col(base + j),
            }),
            amax: AtomHome {
                oracle: DATA,
                offset: col(base + A17_CELLS),
            },
        }
    }

    fn bare_circuit(form: OptForm) -> OptLeanCircuit {
        let place = OptLeanPlacement::stand_in_form(form, K, DATA, MASK, TB);
        let mode = DecayMode::UniformDecay(true);
        let scat = OptLeanPlacement::stand_in_scat_home(K, DATA);
        match form {
            OptForm::B3Embed => build_opt_b3_embed_circuit(&pubs(), &mode, K, &place, scat),
            _ => build_opt_b3_dense_circuit(&pubs(), &mode, K, &place),
        }
        .expect("build")
    }

    fn circuit(form: OptForm) -> OptLeanCircuit {
        let mut c = bare_circuit(form);
        attach_a17_gates_at(&mut c, test_homes(form)).expect("attach");
        c
    }

    struct Chunk {
        circ: OptLeanCircuit,
        homes: A17Homes,
        base: Vec<Vec<u64>>,
        w: Vec<u32>,
        a17: Vec<A17RowCells>,
        amax: Vec<u32>,
    }

    impl Chunk {
        fn row(&self, x: usize, c: &A17RowCells, amax: u32) -> Vec<u64> {
            let mut v = self.base[x].clone();
            v.extend(c.atoms());
            v.push(u64::from(amax));
            v
        }
    }

    fn chunk_words(r: &mut SplitMix) -> Vec<u32> {
        let mut w: Vec<u32> = (0..ROWS).map(|_| rw(r, 100, 118, true)).collect();
        w[T0_ARG] = KEY_T0 | SIGN;
        w[TILE + T1_DUP[0]] = KEY_T1;
        w[TILE + T1_DUP[1]] = KEY_T1 | SIGN;
        w[2 * TILE + T2_NEXT] = KEY_T2 - 1;
        w[2 * TILE + T2_ARG] = KEY_T2 | SIGN;
        w[3 * TILE..].iter_mut().for_each(|x| *x = 0);
        w
    }

    fn build_chunk(form: OptForm) -> Chunk {
        let mut r = SplitMix(0x0A17_C0DE ^ u64::from(form == OptForm::B3Embed));
        let st = StepIn {
            hyper: hyper(2),
            c: 0.5f32.to_bits(),
            s_t: S_T,
        };
        let w = chunk_words(&mut r);
        let base = w
            .iter()
            .map(|&x| b3_atoms_of(form, &pack_rec(form, &mut r, x, &st)))
            .collect();
        let (a17, amax) = pack_a17_chunk(&w, TB).expect("the A17 cells pack");
        Chunk {
            circ: circuit(form),
            homes: test_homes(form),
            base,
            w,
            a17,
            amax,
        }
    }

    fn chunk(form: OptForm) -> &'static Chunk {
        static DENSE: OnceLock<Chunk> = OnceLock::new();
        static EMBED: OnceLock<Chunk> = OnceLock::new();
        match form {
            OptForm::B3Embed => EMBED.get_or_init(|| build_chunk(form)),
            _ => DENSE.get_or_init(|| build_chunk(form)),
        }
    }

    /// Row checks of every row, then the clear sums and the claim (agreeing).
    fn verdict(
        c: &Chunk,
        circ: &OptLeanCircuit,
        a17: &[A17RowCells],
        amax: &[u32],
    ) -> Result<usize, (Option<usize>, &'static str)> {
        let mut n = 0;
        for x in 0..ROWS {
            let row = c.row(x, &a17[x], amax[x / TILE]);
            match circ.check_row(x, &|a| B::from(row[a])) {
                Ok(m) => n += m,
                Err(e) => return Err((Some(x), a17_site(&e).unwrap_or("not an a17 site"))),
            }
        }
        let sel: Vec<B> = a17.iter().map(|r| B::from(r.sel)).collect();
        let clear = verify_a17_sel_sums(&sel, TB);
        let mut rg = SplitMix(0x5E1_5A17);
        let rho: Vec<E> = (0..TB).map(|_| rand_e(&mut rg)).collect();
        let claim = a17_sel_sum_claim(&c.homes, K, TB, &rho).expect("claim");
        check_a17_sel_sum_claim(&claim, &c.homes, K, TB, &rho).expect("rebuilt");
        assert_eq!(claim.terms.len(), 2, "2 halves");
        let h = c.homes.cells[A17_SEL];
        let lhs = a17_lin_lhs(&claim, &|o, at| {
            assert_eq!(o, h.oracle);
            sel[(at - h.offset) as usize]
        })
        .expect("lhs");
        assert_eq!(
            clear.is_ok(),
            lhs == claim.value,
            "the clear sums and the claim agree"
        );
        match clear {
            Ok(()) => Ok(n),
            Err(e) => {
                assert!(e.starts_with(NAME_A17_SEL_SUM), "{e}");
                Err((None, NAME_A17_SEL_SUM))
            }
        }
    }

    const FORMS: [OptForm; 2] = [OptForm::B3Dense, OptForm::B3Embed];

    #[test]
    fn a17_attach_counts_match_opt19_budgets() {
        assert!(a17_widths_shared());
        for (form, want) in FORMS.into_iter().zip([A17_KIND_WANT[0], A17_KIND_WANT[2]]) {
            let bare = bare_circuit(form);
            let c = circuit(form);
            let (nf, nl, ng) = (c.nf(), c.lookups.len(), c.gates.len());
            assert_eq!((nf, nl, ng), want, "{form:?}");
            assert_eq!(
                (nf, nl, ng),
                (bare.nf() + 4, bare.lookups.len() + 2, bare.gates.len() + 3)
            );
            assert_eq!(c.order.len(), ng + nl);
            assert_eq!(c.max_secret_degree(), 2);
            assert_eq!(
                ftm_k(nl),
                ftm_k(bare.lookups.len()),
                "{form:?}: the FT stack k stays"
            );
            let p = resolve_plan(K, nf, &c.zc_gates(), MaskPlan::Last).expect("plan");
            assert_eq!(p.degs, vec![3, 3, 3, 3, 3, 5]);
            c.statement(MaskPlan::Last).expect("statement");
            c.kc2_statement(MaskPlan::Last).expect("kc2 statement");
            c.csr().check_gpu_limits().expect("kc2 limits");
            for a in form.n_atoms()..nf {
                let leaf = c
                    .lookups
                    .iter()
                    .any(|l| l.key.terms.iter().any(|t| usize::from(t.0) == a));
                assert!(
                    c.gates.iter().any(|g| g.poly.reads(a)) || leaf,
                    "A17 atom {a} unread"
                );
            }
            let fams = [GateFam::Bool, GateFam::Split, GateFam::Link];
            let names = [NAME_A17_SEL_BOOL, NAME_A17_SEL_GAP, NAME_A17_GAP_LINK];
            for (j, g) in c.gates[ng - 3..].iter().enumerate() {
                assert_eq!(
                    (g.op, g.fam, g.ref_index, g.sel),
                    (A17_OP, fams[j], A17_REF0 + j as u16, GateSel::All)
                );
                let rr = RowRefusal {
                    op: g.op,
                    site: RowSite::Gate(g.fam),
                    ref_index: g.ref_index,
                    value: 1,
                };
                assert_eq!(a17_site(&rr), Some(names[j]));
            }
            for (j, l) in c.lookups[nl - 2..].iter().enumerate() {
                assert_eq!(
                    (l.op, l.kind, l.ref_index),
                    (A17_OP, RgKind::Range(24), A17_REF0 + j as u16)
                );
                let rr = RowRefusal {
                    op: l.op,
                    site: RowSite::Range(24),
                    ref_index: l.ref_index,
                    value: 1,
                };
                assert_eq!(a17_site(&rr), Some(NAME_A17_GAP_RANGE));
            }
            let other = RowRefusal {
                op: LeanOp::A11,
                site: RowSite::Gate(GateFam::Link),
                ref_index: 3,
                value: 1,
            };
            assert_eq!(
                a17_site(&other),
                None,
                "a reference A11 gate is not an A17 site"
            );
        }
        println!(
            "A17 arm: dense {:?} (cells {N_CELLS_A17_DENSE}/{A17_CELL_BUDGET}, lookups \
             {N_LOOKUPS_A17_DENSE}/{A17_LOOKUP_BUDGET}), embed {:?}",
            A17_KIND_WANT[0], A17_KIND_WANT[2]
        );
    }

    fn opt19_place(form: OptForm, log: u32, top_bits: u32) -> OptLeanPlacement {
        let c = |j: usize| (j as u64) << log;
        let (nc, scalar) = (form.n_cells(), form.n_cells() + form.n_bridge());
        OptLeanPlacement {
            mask_oracle: O19,
            mask_base: c(scalar + 1),
            cells: AtomHome {
                oracle: O19,
                offset: 0,
            },
            bridges: std::array::from_fn(|b| AtomHome {
                oracle: O19,
                offset: c(nc + b),
            }),
            scalars: std::array::from_fn(|s| AtomHome {
                oracle: O19,
                offset: c(scalar) + if s == SC_ST { f8::ST_SLICE } else { s as u64 },
            }),
            st_top_bits: top_bits,
        }
    }

    #[test]
    fn a17_attach_opt19_kinds_build_at_their_shapes() {
        let kinds = [
            (4usize, OptForm::B3Dense),
            (18, OptForm::B3Dense),
            (0, OptForm::B3Embed),
        ];
        for (id, (ck, form)) in kinds.into_iter().enumerate() {
            let g = f8::chunk_geo(ck).expect("chunk");
            let (log, k) = (g.log, g.log as usize);
            let place = opt19_place(form, log, g.top_bits);
            let mode = if ck == 18 {
                DecayMode::MixedDecay(RowSet::Interval { lo: 0, hi: 1 << 18 })
            } else {
                DecayMode::UniformDecay(true)
            };
            let mut c = if form == OptForm::B3Embed {
                let scat = AtomHome {
                    oracle: O19,
                    offset: (form.n_cells() + BR_G_SCAT) as u64 * (1 << log),
                };
                build_opt_b3_embed_circuit(&pubs(), &mode, k, &place, scat)
            } else {
                build_opt_b3_dense_circuit(&pubs(), &mode, k, &place)
            }
            .expect("build");
            if ck == 18 {
                let gain = RowSet::Interval {
                    lo: 1 << 18,
                    hi: (1 << 18) + 4352,
                };
                let pad = RowSet::Interval {
                    lo: (1 << 18) + 4352,
                    hi: 1 << 19,
                };
                c.attach_gain_frozen(gain, pad).expect("gain frozen");
            }
            attach_a17_gates(&mut c).expect("attach");
            assert_eq!(
                (c.nf(), c.lookups.len(), c.gates.len()),
                A17_KIND_WANT[id],
                "kind {id}"
            );
            let scalar = form.n_cells() + form.n_bridge();
            let colk = |j: usize| (j as u64) << log;
            let h = A17Homes::opt19(&c.place, k).expect("homes");
            let want: Vec<u64> = (0..A17_CELLS).map(|j| colk(scalar + 3 + j)).collect();
            assert_eq!(
                h.cells.iter().map(|x| x.offset).collect::<Vec<_>>(),
                want,
                "past the slot"
            );
            assert_eq!(h.amax.offset, colk(scalar) + 128);
            assert!(
                colk(scalar + 3 + A17_CELLS) <= (A17_CELL_BUDGET as u64) << 19,
                "kind {id}"
            );
            let st = c.kc2_statement(MaskPlan::Last).expect("kc2 statement");
            let lay = &st.layout;
            let end = lay
                .blocks
                .iter()
                .chain(&lay.homes)
                .max()
                .copied()
                .unwrap_or(0);
            assert!(
                end >= colk(scalar + 1) && end + 64 <= colk(scalar + 2),
                "masks in the zc column"
            );
            c.csr().check_gpu_limits().expect("kc2 limits");
            assert_eq!(
                attach_a17_gates(&mut c).map_err(|e| e.starts_with(NAME_A17_BUILD)),
                Err(true)
            );
        }
    }

    #[test]
    fn a17_attach_refuses_wrong_form_overlap_and_stand_in_masks() {
        let place = OptLeanPlacement::stand_in_tiled(K, DATA, MASK, TB);
        let mut t7 = build_opt_lean_circuit(&pubs(), &DecayMode::UniformDecay(true), K, &place)
            .expect("T7 build");
        let e = attach_a17_gates_at(&mut t7, test_homes(OptForm::B3Dense)).unwrap_err();
        assert!(e.starts_with(NAME_A17_BUILD), "{e}");
        let mut c = bare_circuit(OptForm::B3Dense);
        let mut over = test_homes(OptForm::B3Dense);
        over.amax = c.place.scalars[SC_ST];
        let e = attach_a17_gates_at(&mut c, over).unwrap_err();
        assert!(e.contains("overlaps"), "{e}");
        let e = A17Homes::opt19(&c.place, K).unwrap_err();
        assert!(e.starts_with(NAME_A17_BUILD), "{e}");
        attach_a17_gates_at(&mut c, test_homes(OptForm::B3Dense)).expect("attach");
        assert!(
            attach_a17_gates_at(&mut c, test_homes(OptForm::B3Dense)).is_err(),
            "twice"
        );
    }

    #[test]
    fn a17_pack_row_tile_and_chunk_witness() {
        let p = |w, a, s| pack_a17_row(w, a, s);
        assert!(
            p(SIGN, 0, true)
                == A17RowCells {
                    sel: 1,
                    gap_lo: 0,
                    gap_hi: 0
                },
            "-0.0 keys 0"
        );
        assert!(
            p(KEY_T1 | SIGN, KEY_T1, true)
                == A17RowCells {
                    sel: 1,
                    gap_lo: 0,
                    gap_hi: 0
                }
        );
        let c = p(KEY_T2 - 0x0123_4567, KEY_T2, false);
        assert_eq!(c.gap_lo + (c.gap_hi << 24), 0x0123_4567);
        assert!(c.gap_hi < 1 << 24 && c.sel == 0);
        let neg = p(KEY_T2 + 1, KEY_T2, false);
        assert!(neg.gap_hi >= 1 << 24, "a negative gap wraps past Range24");
        assert_eq!(neg.gap_lo + (neg.gap_hi << 24), GL_P - 1);
        assert!(pack_a17_tile(&[]).is_err());
        let e = pack_a17_tile(&[0x7F80_0000]).err().unwrap_or_default();
        assert!(e.starts_with(NAME_A17_WORD), "{e}");
        assert!(pack_a17_tile(&[0xFFC0_0000]).is_err(), "NaN");
        let t = pack_a17_tile(&[3, KEY_T1 | SIGN, 7, KEY_T1]).expect("tile");
        assert_eq!((t.amax_key, t.argmax), (KEY_T1, 1), "the first max row");
        let z = pack_a17_tile(&[0, SIGN, 0]).expect("zero tile");
        assert_eq!((z.amax_key, z.argmax), (0, 0));
        assert!(pack_a17_chunk(&[0; 6], 1).is_err() && pack_a17_chunk(&[0; 4], 3).is_err());
        assert_eq!(a17_st_of_key(KEY_T0).ok(), Some(15));
        assert_eq!(
            a17_st_of_key(KEY_T0 + 1).ok(),
            Some(14),
            "mant 0x600001 one binade up"
        );
        assert_eq!(a17_st_of_key(KEY_T1).ok(), Some(i64::from(S_T)));
    }

    #[test]
    fn a17_chunk_honest_dense_and_embed_pass() {
        for form in FORMS {
            let c = chunk(form);
            assert_eq!(c.amax, [KEY_T0, KEY_T1, KEY_T2, 0], "{form:?} tile maxima");
            let sel: Vec<usize> = (0..ROWS).filter(|&x| c.a17[x].sel == 1).collect();
            assert_eq!(sel, [T0_ARG, TILE + T1_DUP[0], 2 * TILE + T2_ARG, 3 * TILE]);
            let top = c.amax.iter().copied().max().unwrap_or(0);
            assert_eq!(
                a17_st_of_key(top).ok(),
                Some(i64::from(S_T)),
                "s_T of the chunk"
            );
            assert!(c.w.iter().all(|&w| a17_key(w) <= top));
            let n = verdict(c, &c.circ, &c.a17, &c.amax).expect("the honest chunk passes");
            assert_eq!(
                n,
                ROWS * c.circ.order.len(),
                "{form:?}: nonzero check count"
            );
            println!("A17 honest {form:?}: {ROWS} rows, {n} row checks, 4 tile claims");
        }
    }

    fn with_tile(c: &Chunk, tile: usize, amax: u32, arg: &[usize]) -> Vec<A17RowCells> {
        let mut a = c.a17.clone();
        for x in tile * TILE..(tile + 1) * TILE {
            a[x] = pack_a17_row(c.w[x], amax, arg.contains(&x));
        }
        a
    }

    #[test]
    fn a17_forgery_amax_plus_1_refused_at_sel_gap() {
        for form in FORMS {
            let c = chunk(form);
            let mut amax = c.amax.clone();
            amax[0] += 1;
            let a = with_tile(c, 0, amax[0], &[T0_ARG]);
            assert_eq!(
                verdict(c, &c.circ, &a, &amax),
                Err((Some(T0_ARG), NAME_A17_SEL_GAP))
            );
        }
    }

    #[test]
    fn a17_forgery_amax_minus_1_refused_at_gap_range() {
        for form in FORMS {
            let c = chunk(form);
            let mut amax = c.amax.clone();
            amax[2] -= 1;
            let a = with_tile(c, 2, amax[2], &[2 * TILE + T2_NEXT]);
            let want = Err((Some(2 * TILE + T2_ARG), NAME_A17_GAP_RANGE));
            assert_eq!(verdict(c, &c.circ, &a, &amax), want, "{form:?}");
        }
    }

    #[test]
    fn a17_forgery_sel_2_refused_at_sel_bool() {
        for form in FORMS {
            let c = chunk(form);
            let mut a = c.a17.clone();
            a[T0_ARG].sel = 2;
            assert_eq!(
                verdict(c, &c.circ, &a, &c.amax),
                Err((Some(T0_ARG), NAME_A17_SEL_BOOL))
            );
        }
    }

    #[test]
    fn a17_forgery_sum_sel_0_refused_at_sel_sum() {
        for form in FORMS {
            let c = chunk(form);
            let mut a = c.a17.clone();
            a[3 * TILE].sel = 0;
            assert_eq!(
                verdict(c, &c.circ, &a, &c.amax),
                Err((None, NAME_A17_SEL_SUM))
            );
        }
    }

    #[test]
    fn a17_forgery_sum_sel_2_refused_at_sel_sum() {
        for form in FORMS {
            let c = chunk(form);
            let mut a = c.a17.clone();
            a[TILE + T1_DUP[1]].sel = 1;
            assert_eq!(
                verdict(c, &c.circ, &a, &c.amax),
                Err((None, NAME_A17_SEL_SUM))
            );
        }
    }

    fn without(c: &OptLeanCircuit, item: CheckItem) -> OptLeanCircuit {
        let mut m = c.clone();
        m.order.retain(|&i| i != item);
        m
    }

    #[test]
    fn a17_mutants_without_each_check_admit_a_forgery() {
        let c = chunk(OptForm::B3Dense);
        let (ng, nl) = (c.circ.gates.len(), c.circ.lookups.len());
        let gate = |j: usize| CheckItem::Gate(ng - 3 + j);
        let mut amax = c.amax.clone();
        amax[0] += 1;
        let a = with_tile(c, 0, amax[0], &[T0_ARG]);
        assert_eq!(
            verdict(c, &without(&c.circ, gate(1)), &a, &amax),
            Ok(ROWS * (c.circ.order.len() - 1))
        );
        let mut amax = c.amax.clone();
        amax[2] -= 1;
        let a = with_tile(c, 2, amax[2], &[2 * TILE + T2_NEXT]);
        let m = without(&c.circ, CheckItem::Lookup(nl - 1));
        assert!(
            verdict(c, &m, &a, &amax).is_ok(),
            "no gap_hi leaf: amax - 1 passes"
        );
        let mut a = c.a17.clone();
        a[TILE + T1_DUP[0]].sel = 2;
        a[TILE + T1_DUP[1]].sel = GL_P - 1;
        assert!(
            verdict(c, &without(&c.circ, gate(0)), &a, &c.amax).is_ok(),
            "no Bool: (2, -1)"
        );
        assert_eq!(
            verdict(c, &c.circ, &a, &c.amax),
            Err((Some(TILE + T1_DUP[0]), NAME_A17_SEL_BOOL))
        );
        let mut amax = c.amax.clone();
        amax[0] += 5;
        assert!(
            verdict(c, &without(&c.circ, gate(2)), &c.a17, &amax).is_ok(),
            "no link"
        );
        assert_eq!(
            verdict(c, &c.circ, &c.a17, &amax),
            Err((Some(0), NAME_A17_GAP_LINK))
        );
        println!("A17 mutants: 4 of 4 single-check mutants admit a forgery the spec refuses");
    }

    struct Tail {
        map: Vec<Option<u8>>,
        keys: Vec<u32>,
        tiles: Vec<Vec<usize>>,
        zero: usize,
        sat_lo: usize,
        sat_hi: usize,
        s0: usize,
        b600: usize,
        b601: usize,
        holed: usize,
    }

    fn tail() -> Tail {
        let lay = f8::Mr14Layout::nano().unwrap_or_else(|e| panic!("{}", e.line()));
        let map = f8::st_tile_map(&lay).unwrap_or_else(|e| panic!("{}", e.line()));
        let tiles = a17_tensor_tiles(&map).expect("tiles");
        let nth = |n: usize, k: usize| {
            (0..f8::N_SCALES)
                .filter(|&i| tiles[i].len() == n)
                .nth(k)
                .expect("a tensor of n tiles")
        };
        let (zero, sat_lo, sat_hi, s0) = (nth(2, 0), nth(2, 1), nth(2, 2), nth(2, 3));
        let (b600, b601, holed) = (nth(4, 0), nth(4, 1), nth(16, 0));
        let mut r = SplitMix(0x0A17_07A1);
        let mut keys = vec![0u32; A17_OT_ROWS];
        for t in (0..A17_OT_ROWS).filter(|&t| map[t].is_some()) {
            keys[t] = rw(&mut r, 100, 124, false);
        }
        keys[f8::ST_SLICE as usize * 18 + 32] = 0x3F80_0000;
        for &t in &tiles[zero] {
            keys[t] = 0;
        }
        keys[tiles[sat_lo][0]] = (150 << 23) | 5;
        keys[tiles[sat_hi][0]] = (9 << 23) | A17_MAN_175;
        keys[tiles[sat_hi][1]] = 0x0000_1234;
        keys[tiles[s0][1]] = 0x43E0_0000;
        keys[tiles[b600][0]] = (124 << 23) | 0x10;
        keys[tiles[b600][1]] = (110 << 23) | 7;
        keys[tiles[b600][2]] = (125 << 23) | A17_MAN_175;
        keys[tiles[b600][3]] = (111 << 23) | 9;
        keys[tiles[b601][1]] = (125 << 23) | (A17_MAN_175 + 1);
        keys[tiles[holed][3]] = 0;
        Tail {
            map,
            keys,
            tiles,
            zero,
            sat_lo,
            sat_hi,
            s0,
            b600,
            b601,
            holed,
        }
    }

    fn tensor_claim_holds(t: &Tail, cells: &[[u64; A17_OT_CELLS]]) -> bool {
        let mut r = SplitMix(0x0A17_5E1F);
        let omega: Vec<E> = (0..f8::N_SCALES).map(|_| rand_e(&mut r)).collect();
        let claim = a17_tensor_sum_claim(&t.map, &omega).expect("claim");
        let lhs = a17_lin_lhs(&claim, &|o, at| {
            assert_eq!(o, f8::ORACLE_TAIL);
            let rel = (at - A17_OT_BASE) as usize;
            B::from(cells[rel % A17_OT_ROWS][rel / A17_OT_ROWS])
        })
        .expect("lhs");
        let clear = verify_a17_tensor_sums(cells, &t.map);
        assert_eq!(
            clear.is_ok(),
            lhs == claim.value,
            "the clear sums and the claim agree"
        );
        clear.is_ok()
    }

    /// In-proof O_tail run: the first refusal of the rows, then the sums.
    fn ot_verdict(
        t: &Tail,
        col: &[i64],
        cells: &[[u64; A17_OT_CELLS]],
        grain: ScaleGrain,
    ) -> Result<usize, (Option<usize>, &'static str)> {
        let ck = build_a17_otail_checks(col, &t.map, grain).expect("checks");
        let n = ck
            .check_all(cells, col)
            .map_err(|e| (Some(e.row), e.name))?;
        if grain == ScaleGrain::TensorWide && !tensor_claim_holds(t, cells) {
            return Err((None, NAME_A17_OT_SUM));
        }
        Ok(n)
    }

    #[test]
    fn a17_otail_honest_57_tensors_pass_both_grains() {
        let t = tail();
        assert!(
            t.map[f8::ST_SLICE as usize * 18 + 32].is_none(),
            "a gain tile is not real"
        );
        let s = a17_tensor_scales(&t.keys, &t.map).expect("scales");
        let got = (
            s[t.zero],
            s[t.sat_lo],
            s[t.sat_hi],
            s[t.s0],
            s[t.b600],
            s[t.b601],
        );
        assert_eq!(
            got,
            (0, -9, 126, 0, 10, 9),
            "zero, -9, 126, 448.0, 0x600000, 0x600001"
        );
        for i in 0..f8::N_SCALES {
            let ws: Vec<u32> = t.tiles[i].iter().map(|&x| t.keys[x]).collect();
            let frac = bwd::weight_frac(&ws).ok().expect("finite");
            assert_eq!(frac - 9, s[i], "tensor {i}: the B.3 view's s_T");
        }
        assert_eq!(a17_st_of_key((9 << 23) | (A17_MAN_175 + 1)).ok(), Some(125));
        verify_a17_otail(&t.keys, &s, &t.map).expect("the clear rule holds");
        let col = a17_column_of_scales(&s, &t.map).expect("column");
        verify_a17_otail_column(&t.keys, &col, &t.map, ScaleGrain::TensorWide)
            .expect("column rule");
        let ck = build_a17_otail_checks(&col, &t.map, ScaleGrain::TensorWide).expect("checks");
        assert_eq!(
            (ck.atoms.len(), ck.gates.len(), ck.leaves.len()),
            (12, 13, 5)
        );
        assert_eq!(
            ck.live_gates().len(),
            A17_OT_GATES_TENSOR,
            "every row set holds a row"
        );
        let p = resolve_plan(
            A17_OT_LOG as usize,
            ck.atoms.len(),
            &ck.zc_gates(),
            MaskPlan::Last,
        );
        p.expect("plan");
        let zc = ZcStatement::with_atoms(
            f8::ORACLE_TAIL,
            A17_OT_MASK_BASE,
            A17_OT_LOG as usize,
            ck.atoms.clone(),
            ck.zc_gates(),
            MaskPlan::Last,
        )
        .expect("statement");
        let lay = &zc.layout;
        let end = lay
            .blocks
            .iter()
            .chain(&lay.homes)
            .max()
            .copied()
            .unwrap_or(0);
        assert!(
            end >= A17_OT_MASK_BASE && end + 64 <= A17_OT_END_MAX,
            "masks below T_OFT"
        );
        assert!(ck
            .rg_leaves()
            .iter()
            .all(|l| matches!(l.kind, RgKind::Range(b) if RG_RANGE_WIDTHS.contains(&b))));
        let cells = pack_a17_otail(&t.keys, &col, &t.map, ScaleGrain::TensorWide).expect("cells");
        let n = ot_verdict(&t, &col, &cells, ScaleGrain::TensorWide).expect("tensor-wide passes");
        assert!(n > 0);
        let pt = a17_t_st_column(&t.keys, &t.map, ScaleGrain::PerTile).expect("per-tile column");
        assert!(
            pt.iter().zip(&col).any(|(a, b)| a != b),
            "the grains differ on this run"
        );
        let cpt = pack_a17_otail(&t.keys, &pt, &t.map, ScaleGrain::PerTile).expect("cells");
        let m = ot_verdict(&t, &pt, &cpt, ScaleGrain::PerTile).expect("per-tile passes");
        let wrong = pack_a17_otail(&t.keys, &col, &t.map, ScaleGrain::PerTile).expect("cells");
        assert!(
            ot_verdict(&t, &col, &wrong, ScaleGrain::PerTile).is_err(),
            "toggle in force"
        );
        println!("A17 O_tail honest: 57 tensors, {n} tensor-wide and {m} per-tile row checks");
    }

    fn forged(t: &Tail, i: usize, ds: i32) -> (Vec<i64>, Vec<[u64; A17_OT_CELLS]>) {
        let mut s = a17_tensor_scales(&t.keys, &t.map).expect("scales");
        s[i] += ds;
        let e = verify_a17_otail(&t.keys, &s, &t.map).unwrap_err();
        assert!(e.starts_with(NAME_A17_RULE), "{e}");
        let col = a17_column_of_scales(&s, &t.map).expect("column");
        let cells = pack_a17_otail(&t.keys, &col, &t.map, ScaleGrain::TensorWide).expect("cells");
        (col, cells)
    }

    #[test]
    fn a17_forgery_st_plus_1_refused_at_upper() {
        let t = tail();
        let (col, mut cells) = forged(&t, t.b600, 1);
        let at = t.tiles[t.b600][2];
        assert_eq!(
            ot_verdict(&t, &col, &cells, ScaleGrain::TensorWide),
            Err((Some(at), NAME_A17_OT_UPPER))
        );
        cells[at][OTC_SEL] = 0;
        cells[t.tiles[t.b600][0]][OTC_SEL] = 1;
        let want = Err((Some(at), NAME_A17_OT_UPPER));
        assert_eq!(
            ot_verdict(&t, &col, &cells, ScaleGrain::TensorWide),
            want,
            "sel moved to g - 1"
        );
    }

    #[test]
    fn a17_forgery_st_minus_1_refused_at_tight() {
        let t = tail();
        let (col, mut cells) = forged(&t, t.b600, -1);
        let at = t.tiles[t.b600][2];
        assert_eq!(
            ot_verdict(&t, &col, &cells, ScaleGrain::TensorWide),
            Err((Some(at), NAME_A17_OT_TIGHT))
        );
        cells[at][OTC_SEL] = 0;
        let lo = t.tiles[t.b600][0];
        cells[lo][OTC_SEL] = 1;
        assert_eq!(
            ot_verdict(&t, &col, &cells, ScaleGrain::TensorWide),
            Err((Some(lo), NAME_A17_OT_TIGHT))
        );
    }

    #[test]
    fn a17_otail_extra_forgeries_refused_by_site() {
        let t = tail();
        let s = a17_tensor_scales(&t.keys, &t.map).expect("scales");
        let col = a17_column_of_scales(&s, &t.map).expect("column");
        let honest = pack_a17_otail(&t.keys, &col, &t.map, ScaleGrain::TensorWide).expect("cells");
        let tw = ScaleGrain::TensorWide;
        let run = |cells: &[[u64; A17_OT_CELLS]]| ot_verdict(&t, &col, cells, tw);
        for (i, tile, up) in [(t.b600, 2, 1u64), (t.b601, 1, 0)] {
            let at = t.tiles[i][tile];
            let mut c = honest.clone();
            let (mt, g) = (c[at][OTC_MT] as i64, c[at][OTC_EX] as i64 + up as i64);
            c[at][OTC_UP] = up;
            c[at][OTC_D] = canon(fi(
                (2 * up as i64 - 1) * (mt - i64::from(A17_MAN_175)) - up as i64
            ));
            c[at][OTC_UB] = canon(fi(A17_G_BIAS - g - col[at]));
            assert_eq!(
                run(&c),
                Err((Some(at), NAME_A17_OT_UP)),
                "up flip at the boundary"
            );
        }
        let hole = t.tiles[t.holed][3];
        let top = t.tiles[t.holed]
            .iter()
            .copied()
            .find(|&x| honest[x][OTC_SEL] == 1);
        let mut c = honest.clone();
        c[top.expect("a selected tile")][OTC_SEL] = 0;
        c[hole][OTC_SEL] = 1;
        assert_eq!(
            run(&c),
            Err((Some(hole), NAME_A17_OT_SEL)),
            "sel on the zero tile"
        );
        let mut c = honest.clone();
        for &x in &t.tiles[t.b601] {
            c[x][OTC_SEL] = 0;
            c[x][OTC_Z] = 1;
        }
        assert_eq!(
            run(&c),
            Err((Some(t.tiles[t.b601][0]), NAME_A17_OT_ZERO)),
            "z on nonzero"
        );
        let mut c = honest.clone();
        t.tiles[t.sat_hi].iter().for_each(|&x| c[x][OTC_SEL] = 1);
        assert_eq!(
            run(&c),
            Err((None, NAME_A17_OT_SUM)),
            "2 selected tiles at s_T = 126"
        );
        let mut c = honest.clone();
        t.tiles[t.sat_hi].iter().for_each(|&x| c[x][OTC_SEL] = 0);
        assert_eq!(
            run(&c),
            Err((None, NAME_A17_OT_SUM)),
            "0 selected tiles at s_T = 126"
        );
        let mut bad = s;
        bad[t.zero] = 126;
        let bcol = a17_column_of_scales(&bad, &t.map).expect("column");
        let cells = pack_a17_otail(&t.keys, &bcol, &t.map, tw).expect("cells");
        let first = t.tiles[t.zero][0];
        assert_eq!(
            ot_verdict(&t, &bcol, &cells, tw),
            Err((Some(first), NAME_A17_OT_ZERO))
        );
        let mut bad = s;
        bad[t.sat_lo] = -8;
        let bcol = a17_column_of_scales(&bad, &t.map).expect("column");
        let cells = pack_a17_otail(&t.keys, &bcol, &t.map, tw).expect("cells");
        let r = ot_verdict(&t, &bcol, &cells, tw).map_err(|e| e.1);
        assert_eq!(r, Err(NAME_A17_OT_UPPER), "s_T = -8 on a tile of g = 150");
        let mut bad = s;
        bad[t.b600] = -9;
        let bcol = a17_column_of_scales(&bad, &t.map).expect("column");
        let cells = pack_a17_otail(&t.keys, &bcol, &t.map, tw).expect("cells");
        let r = ot_verdict(&t, &bcol, &cells, tw).map_err(|e| e.1);
        assert_eq!(
            r,
            Err(NAME_A17_OT_TIGHT),
            "s_T = -9 on a tensor of g_max = 125"
        );
    }

    #[test]
    fn a17_otail_bit_rule_sweep_matches_reference() {
        let mans = [0, 1, 0x005F_FFFF, A17_MAN_175, A17_MAN_175 + 1, 0x007F_FFFF];
        let mut r = SplitMix(0x0A17_5EE9);
        let mut keys: Vec<u32> = Vec::with_capacity(A17_OT_ROWS);
        for e in 0..255u32 {
            keys.extend(mans.iter().map(|&m| (e << 23) | m));
            keys.extend((0..2).map(|_| (e << 23) | r.below(1 << 23) as u32));
        }
        keys.extend([
            0,
            1,
            0x7F7F_FFFF,
            (8 << 23) | (A17_MAN_175 + 1),
            (9 << 23) | A17_MAN_175,
        ]);
        keys.extend([
            (9 << 23) | (A17_MAN_175 + 1),
            (144 << 23) | A17_MAN_175,
            (143 << 23) | 0x0070_0000,
        ]);
        assert_eq!(keys.len(), A17_OT_ROWS);
        for &k in &keys {
            let want = a17_st_of_key(k).expect("finite");
            let got = if k == 0 {
                0
            } else {
                a17_st_of_g(a17_g_of_key(k))
            };
            assert_eq!(got, want, "key {k:#010x}: the in-proof formula");
        }
        let map = vec![Some(0u8); A17_OT_ROWS];
        let (mut acc, mut rej) = (0usize, 0usize);
        for s in f8::ST_MIN..=f8::ST_MAX {
            let col = vec![s; A17_OT_ROWS];
            let ck = build_a17_otail_checks(&col, &map, ScaleGrain::PerTile).expect("checks");
            let cells = pack_a17_otail(&keys, &col, &map, ScaleGrain::PerTile).expect("cells");
            for (t, &k) in keys.iter().enumerate() {
                let want = a17_st_of_key(k).ok() == Some(s);
                let sf = fi(s);
                let ok = |c: &[u64; A17_OT_CELLS]| {
                    ck.check_row(t, &|a| if a == OTA_ST { sf } else { B::from(c[a - 1]) })
                        .is_ok()
                };
                assert_eq!(ok(&cells[t]), want, "key {k:#010x}, s_T {s}");
                let mut zc = cells[t];
                let g = a17_g_of_key(k);
                (zc[OTC_SEL], zc[OTC_Z], zc[OTC_W]) = (0, 1, 0);
                zc[OTC_UB] = if s != f8::ST_MIN {
                    canon(fi(A17_G_BIAS - g - s))
                } else {
                    0
                };
                assert_eq!(
                    ok(&zc),
                    k == 0 && s == 0,
                    "zero claim: key {k:#010x}, s_T {s}"
                );
                if want {
                    acc += 1
                } else {
                    rej += 1
                }
            }
        }
        assert_eq!(acc, A17_OT_ROWS, "each key accepts exactly 1 s_T");
        println!("A17 bit rule sweep: {acc} accepted, {rej} refused over 136 scales");
    }

    #[test]
    fn a17_claims_refuse_bad_points_and_ties_match_the_slots() {
        let h = test_homes(OptForm::B3Dense);
        let one = [E::one(), E::one()];
        assert!(
            a17_sel_sum_claim(&h, K, TB, &one).is_err(),
            "a top coordinate of 1"
        );
        assert!(
            a17_sel_sum_claim(&h, K, TB, &[E::one()]).is_err(),
            "short rho"
        );
        let mut r = SplitMix(9);
        let rho: Vec<E> = (0..TB).map(|_| rand_e(&mut r)).collect();
        let mut claim = a17_sel_sum_claim(&h, K, TB, &rho).expect("claim");
        claim.value += E::one();
        assert!(check_a17_sel_sum_claim(&claim, &h, K, TB, &rho).is_err());
        let t = tail();
        let mut omega: Vec<E> = (0..f8::N_SCALES).map(|_| rand_e(&mut r)).collect();
        let claim = a17_tensor_sum_claim(&t.map, &omega).expect("claim");
        let blocks = a17_tensor_blocks(&t.map).expect("blocks");
        assert_eq!(
            claim.terms.len(),
            2 * blocks.iter().map(Vec::len).sum::<usize>()
        );
        for (i, bl) in blocks.iter().enumerate() {
            let n: u64 = bl.iter().map(|&(_, s)| 1u64 << s).sum();
            assert_eq!(
                n as usize,
                t.tiles[i].len(),
                "tensor {i} blocks cover its tiles"
            );
            assert!(bl.iter().all(|&(o, s)| o % (1u64 << s) == 0), "aligned");
        }
        omega[3] = E::zero();
        assert!(
            a17_tensor_sum_claim(&t.map, &omega).is_err(),
            "a zero weight"
        );
        let g = rand_e(&mut r);
        for k in 0..f8::N_CHUNKS {
            let geo = f8::chunk_geo(k).expect("chunk");
            let pt: Vec<E> = (0..geo.top_bits).map(|_| rand_e(&mut r)).collect();
            let home = AtomHome {
                oracle: O19,
                offset: 128,
            };
            let [a, b] = a17_amax_tie_terms(k, home, &pt, g).expect("tie");
            assert_eq!(
                (a.offset, a.log_size, b.oracle),
                (128, geo.top_bits, f8::ORACLE_TAIL)
            );
            assert_eq!(b.offset, A17_OT_BASE + 64 * k as u64);
            assert!(
                b.offset + (1u64 << geo.top_bits) <= a17_ot_col(1),
                "inside the amax column"
            );
        }
        assert!(a17_amax_tie_terms(
            19,
            AtomHome {
                oracle: O19,
                offset: 0
            },
            &[],
            g
        )
        .is_err());
    }
}
