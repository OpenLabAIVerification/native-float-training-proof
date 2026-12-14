//! Statement version 4 references, from spec v1.4.3 (cast rules v1.4.4-pending): 11.2 (the SiLU swap
//! and the rank map), 11.3 and 10.18 (the 6 MLP-half casts, option (c) at
//! `mlp.h`), 1.6.5 (site parameters). Not wired in; no AK3 or C3 code is read.

use super::bf16::quantize_bf16_ref;
use super::*;

// ---------------------------------------------------------------------------
// GF(p^3) = GF(p)[X] / (X^3 - 7) (field id 0x474C0307).

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct E3(pub [u64; 3]);

impl E3 {
    pub const ZERO: E3 = E3([0, 0, 0]);
    pub const ONE: E3 = E3([1, 0, 0]);

    pub fn base(x: i128) -> E3 {
        E3([to_field(x), 0, 0])
    }
    pub fn add(self, o: E3) -> E3 {
        E3(std::array::from_fn(|i| add_mod(self.0[i], o.0[i])))
    }
    pub fn sub(self, o: E3) -> E3 {
        E3(std::array::from_fn(|i| sub_mod(self.0[i], o.0[i])))
    }
    pub fn mul(self, o: E3) -> E3 {
        let (a, b) = (self.0, o.0);
        let m = |i: usize, j: usize| mul_mod(a[i], b[j]);
        let c0 = add_mod(m(0, 0), mul_mod(7, add_mod(m(1, 2), m(2, 1))));
        let c1 = add_mod(add_mod(m(0, 1), m(1, 0)), mul_mod(7, m(2, 2)));
        let c2 = add_mod(add_mod(m(0, 2), m(1, 1)), m(2, 0));
        E3([c0, c1, c2])
    }
    pub fn scale(self, s: u64) -> E3 {
        E3(self.0.map(|c| mul_mod(c, s)))
    }
    pub fn is_zero(self) -> bool {
        self.0 == [0, 0, 0]
    }
}

/// `eq(r, x)` for every `x`; variable 0 is the lowest index bit.
pub fn eq3(r: &[E3]) -> Vec<E3> {
    let mut e = vec![E3::ONE];
    for (i, &ri) in r.iter().enumerate() {
        let mut next = vec![E3::ZERO; e.len() * 2];
        for (x, &v) in e.iter().enumerate() {
            next[x] = v.mul(E3::ONE.sub(ri));
            next[x | (1 << i)] = v.mul(ri);
        }
        e = next;
    }
    e
}

/// MLE of a base-field column given as residues.
pub fn mle3_base(t: &[u64], r: &[E3]) -> E3 {
    assert_eq!(t.len(), 1 << r.len(), "a table of 2^n entries");
    eq3(r).iter().zip(t).fold(E3::ZERO, |a, (e, &v)| a.add(e.scale(v)))
}

// ---------------------------------------------------------------------------
// The rank map and the SiLU tables (11.2 (c), 10.12).

/// `rank(c) = c + 128` for `c < 0x80`, `255 - c` for `c >= 0x80`.
pub fn rank(c: u8) -> u8 {
    if c < 0x80 { c + 128 } else { 255 - c }
}

/// Inverse of `rank`.
pub fn code_of_rank(i: u8) -> u8 {
    if i >= 128 { i - 128 } else { 255 - i }
}

/// `value(code) * 2^10` of a grid code; the codes `0x7F`, `0xFF` decode as
/// `+-480` at both grids (10.12).
pub fn decode10(c: u8) -> i64 {
    val10(c)
}

/// A grid dyadic as a field element: `a * 2^-10`.
pub fn dyadic_field(a10: i64) -> u64 {
    mul_mod(to_field(a10 as i128), inv_mod(1024))
}

/// The public SiLU table in RANK order (the digest order): entry `i` is the
/// grid rounding of `silu(x_i)`, as a field element. The code of each entry
/// comes from the port's quantizer; its exact value is `dyadic_field`.
pub fn silu_rank_codes(spec: CastSpec) -> [u8; 256] {
    use crate::fp8::{Fp8, Fp8Grid};
    use crate::resident::mlp::sound::fp8_of_rank;
    use crate::dyadic::Dyadic;
    let g = match spec.grid {
        Grid::Pierre480 => unreachable!("grid retired 9 Nov"),
        Grid::Ocp448 => Fp8Grid::Ocp448,
    };
    std::array::from_fn(|i| {
        let x = fp8_of_rank(i).dequantize();
        Fp8::quantize_on(g, crate::stark::mlp::base::silu_ref(x)).to_bits() as u8
    })
}

pub fn silu_rank(spec: CastSpec) -> [u64; 256] {
    let c = silu_rank_codes(spec);
    std::array::from_fn(|i| dyadic_field(val10(c[i])))
}

/// `SILU_code[c] = SILU_rank[rank(c)]`.
pub fn silu_code(spec: CastSpec) -> [u64; 256] {
    let r = silu_rank(spec);
    std::array::from_fn(|c| r[rank(c as u8) as usize])
}

/// `SILU_code~` at a point of `E^8`.
pub fn silu_code_mle(spec: CastSpec, z: &[E3]) -> E3 {
    mle3_base(&silu_code(spec), z)
}

// ---------------------------------------------------------------------------
// Site parameters (1.6.5, 10.18 table).

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Site {
    // the 4 attention-half fp8 kinds (non-saturable at version 4, v1.4.4-pending)
    AttnN1Wide,
    AttnQRoped,
    AttnK,
    AttnV,
    AttnX2,
    MlpNormed,
    MlpGate,
    MlpH,
    MlpOut,
    LayerX3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ty {
    Fp8,
    Bf16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ledger {
    pub n1: u32,
    pub rope: u32,
    pub v_pre: u32,
    pub attn: u32,
    pub normed: u32,
    pub normed_op: u32,
    pub gate: u32,
    pub h: u32,
    pub h_op: u32,
    pub out: u32,
}

impl Ledger {
    pub fn sigma(&self) -> i64 {
        self.normed as i64 - self.normed_op as i64
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SiteParams {
    pub ty: Ty,
    pub wide: u32,
    pub f: u32,
    pub saturable: bool,
    pub committed: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SiteRefuse {
    /// `f` outside `[10, 53]`.
    Frac(i64),
    /// `mlp.h` block frac below 10.
    BlockFracBelow10,
    /// `mlp.h` frac `F` outside `[10, 53]`.
    HFracOutside,
    /// No blocks.
    NoBlocks,
}

/// `bf16_alphabet_frac`: `min(21, f + 7)`.
pub fn bfa(f: u32) -> u32 {
    21.min(f + 7)
}

/// `(wide, target)` of `layer.mlp_out` (the lift keeps both non-negative).
pub fn out_cast_fracs(out: u32, shift: i64) -> (u32, i64) {
    let want = out as i64 + shift;
    let lift = (-want).max(0);
    (out + lift as u32, want + lift)
}

fn dom(f: i64) -> Result<u32, SiteRefuse> {
    if (F_MIN as i64..=F_MAX as i64).contains(&f) { Ok(f as u32) } else { Err(SiteRefuse::Frac(f)) }
}

/// The `CastInst` parameters of the 5 live MLP-half sites (`mlp.xc` is
/// skipped). `mlp.h` takes the block fracs: see `h_fset`.
pub fn site_params(site: Site, l: &Ledger, fb: &[u32]) -> Result<SiteParams, SiteRefuse> {
    let p = |ty, wide: i64, f: i64, saturable, committed| -> Result<SiteParams, SiteRefuse> {
        Ok(SiteParams { ty, wide: wide as u32, f: dom(f)?, saturable, committed })
    };
    match site {
        Site::AttnN1Wide => p(Ty::Fp8, l.n1 as i64, l.n1 as i64, false, true),
        Site::AttnQRoped | Site::AttnK => p(Ty::Fp8, l.rope as i64, l.rope as i64, false, false),
        Site::AttnV => p(Ty::Fp8, l.v_pre as i64, l.v_pre as i64, false, false),
        Site::AttnX2 => p(Ty::Bf16, l.attn as i64, l.attn as i64, false, false),
        Site::MlpNormed => p(Ty::Fp8, l.normed as i64, l.normed_op as i64, false, true),
        // v1.4.4-pending: version 4 makes mlp.gate non-saturable (T-5 form)
        Site::MlpGate => p(Ty::Fp8, l.gate as i64, l.gate as i64 + l.sigma(), false, false),
        Site::MlpH => {
            let fs = h_fset(fb)?;
            p(Ty::Fp8, l.h as i64, *fs.last().unwrap() as i64, false, false)
        }
        Site::MlpOut => {
            let shift = (l.h as i64 - l.h_op as i64) + l.sigma();
            let (w, t) = out_cast_fracs(l.out, shift);
            p(Ty::Bf16, w as i64, t, false, false)
        }
        Site::LayerX3 => {
            let (_, _, x3) = ledger_reads(l);
            p(Ty::Bf16, x3 as i64, x3 as i64, false, false)
        }
    }
}

/// `(xc_rec, out_c_rec, x3_frac)`: `xc_rec = bfa(attn)`, `out_c_rec =
/// bfa(out_target)`, `dc.x3 = sum(xc_rec, out_c_rec)` so its frac is the
/// larger of the two (a dyadic sum) [I].
pub fn ledger_reads(l: &Ledger) -> (u32, u32, u32) {
    let shift = (l.h as i64 - l.h_op as i64) + l.sigma();
    let (_, t) = out_cast_fracs(l.out, shift);
    let (xc, oc) = (bfa(l.attn), bfa(t as u32));
    (xc, oc, xc.max(oc))
}

// ---------------------------------------------------------------------------
// The honest cast of one integer (Q_f), with the refusals of the tables.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CastRefuse {
    /// `f` outside `[10, 53]`.
    Frac,
    /// A non-saturable site: `|w| > T = sat << f` has no table row (T-5).
    AboveT,
    /// `|w| >= 2^62`: outside the honest domain (A-1, T-3 clip).
    Domain,
}

/// fp8 code of `w` at frac `f`. Saturable: any `|w| < 2^62`. Non-saturable:
/// `|w| <= sat << f`, else the table has no row for `w`.
pub fn cast_fp8(spec: CastSpec, f: u32, saturable: bool, w: i128) -> Result<u8, CastRefuse> {
    if !(F_MIN..=F_MAX).contains(&f) {
        return Err(CastRefuse::Frac);
    }
    if w.unsigned_abs() >= 1u128 << 62 {
        return Err(CastRefuse::Domain);
    }
    if !saturable && w.abs() > spec.t(f) {
        return Err(CastRefuse::AboveT);
    }
    Ok(quantize_ref(spec, w, f))
}

/// bf16 code of `w` at frac `f` (Pierre's bf16: flush first, AWAY ties; never
/// saturable; `|w| < 2^62`).
pub fn cast_bf16(f: u32, w: i128) -> Result<u16, CastRefuse> {
    if !(F_MIN..=F_MAX).contains(&f) {
        return Err(CastRefuse::Frac);
    }
    if w.unsigned_abs() >= 1u128 << 62 {
        return Err(CastRefuse::Domain);
    }
    Ok(quantize_bf16_ref(w, f))
}

/// The prover refusal of the 5 non-saturable fp8 kinds at version 4: the first
/// element with `|w| > T = 448 << f` stops the prover before any commitment
/// (v1.4.4 11.1, name proposed by INT).
pub fn prover_scan(site: &str, spec: CastSpec, f: u32, w: &[i128]) -> Result<(), String> {
    match w.iter().position(|x| x.abs() > spec.t(f)) {
        Some(_) => Err(format!("cast value above the non-saturable bound at {site}")),
        None => Ok(()),
    }
}

/// Index of that first element (the scan reports the name only).
pub fn first_above_t(spec: CastSpec, f: u32, w: &[i128]) -> Option<usize> {
    w.iter().position(|x| x.abs() > spec.t(f))
}

// ---------------------------------------------------------------------------
// The SiLU swap: the gate cast's 2nd lookup (11.2).

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GateCell {
    pub f: u32,
    pub code: u8,
    /// `SILU_code[code]` as a field element.
    pub silu: u64,
}

/// One gate cell: the cast at `f = gate_frac + sigma` of the integer `m`, and
/// the table value it meets. Non-saturable (T-5): `|m| > T` is refused
/// [v1.4.4-pending].
pub fn gate_cell(spec: CastSpec, gate_frac: u32, sigma: i64, m: i128) -> Result<GateCell, CastRefuse> {
    let f = gate_frac as i64 + sigma;
    if !(F_MIN as i64..=F_MAX as i64).contains(&f) {
        return Err(CastRefuse::Frac);
    }
    let code = cast_fp8(spec, f as u32, false, m)?;
    Ok(GateCell { f: f as u32, code, silu: silu_code(spec)[code as usize] })
}

/// `Y[c] = sum over cells x with idx(x) = c of eq[x]`.
pub fn pushforward(idx: &[usize], eq: &[E3], size: usize) -> Vec<E3> {
    let mut y = vec![E3::ZERO; size];
    for (x, &i) in idx.iter().enumerate() {
        y[i] = y[i].add(eq[x]);
    }
    y
}

#[derive(Clone, Debug)]
pub struct GateLs {
    pub codes: Vec<u8>,
    pub y1: Vec<E3>,
    pub y2: Vec<E3>,
    /// `<L + e1 H + e2 SP + e3 SN, Y1> + e4 <SILU_code, Y2>` (X7 gate term).
    pub term: E3,
    /// `v_s`: the MLE of `S(x) = SILU_code[c(x)]` at `r_h`, from the cells.
    pub v_s: E3,
    /// `L~ + e1 H~ + e2 SP~ + e3 SN~ + e4 v_s`, from the cells directly.
    pub rhs: E3,
}

fn tf(x: i64) -> u64 {
    to_field(x as i128)
}

/// The gate cast's 2 lookups at `rho_D` and `r_h` over a tensor `w` of
/// `2^n` cells (non-saturable table at `f`: SP = SN = 0, their terms vanish).
pub fn gate_ls(
    spec: CastSpec,
    f: u32,
    w: &[i128],
    rho: &[E3],
    rh: &[E3],
    e: [E3; 4],
) -> Result<GateLs, CastRefuse> {
    let tab = FracTable::build(spec, f, false).map_err(|_| CastRefuse::Frac)?;
    let sc = silu_code(spec);
    let codes: Vec<u8> = w.iter().map(|&x| cast_fp8(spec, f, false, x)).collect::<Result<_, _>>()?;
    let idx: Vec<usize> = codes.iter().map(|&c| c as usize).collect();
    let (eq_rho, eq_rh) = (eq3(rho), eq3(rh));
    let y1 = pushforward(&idx, &eq_rho, 256);
    let y2 = pushforward(&idx, &eq_rh, 256);
    let mut term = E3::ZERO;
    for c in 0..256 {
        let r = tab.rows[c];
        let col = E3::base(r.lo as i128)
            .add(e[0].scale(tf(r.hi)))
            .add(e[1].scale(r.sp as u64))
            .add(e[2].scale(r.sn as u64));
        term = term.add(y1[c].mul(col)).add(e[3].mul(y2[c]).scale(sc[c]));
    }
    let cell = |g: &dyn Fn(usize) -> u64, eqv: &[E3]| {
        idx.iter().enumerate().fold(E3::ZERO, |a, (x, &c)| a.add(eqv[x].scale(g(c))))
    };
    let lt = cell(&|c| tf(tab.rows[c].lo), &eq_rho);
    let ht = cell(&|c| tf(tab.rows[c].hi), &eq_rho);
    let spt = cell(&|c| tab.rows[c].sp as u64, &eq_rho);
    let snt = cell(&|c| tab.rows[c].sn as u64, &eq_rho);
    let v_s = cell(&|c| sc[c], &eq_rh);
    let rhs = lt.add(e[0].mul(ht)).add(e[1].mul(spt)).add(e[2].mul(snt)).add(e[3].mul(v_s));
    Ok(GateLs { codes, y1, y2, term, v_s, rhs })
}

// ---------------------------------------------------------------------------
// `mlp.h` under option (c): per-frac tables, `SEG`, the index column (10.18).

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HRefuse {
    Site(SiteRefuse),
    AboveT { cell: usize },
    Domain { cell: usize },
}

/// `Fset`: the distinct block fracs, ascending. Every `f_b` and `F` must lie
/// in `[10, 53]` (checked before anything else).
pub fn h_fset(fb: &[u32]) -> Result<Vec<u32>, SiteRefuse> {
    if fb.is_empty() {
        return Err(SiteRefuse::NoBlocks);
    }
    if fb.iter().any(|&f| f < F_MIN) {
        return Err(SiteRefuse::BlockFracBelow10);
    }
    let mut s = fb.to_vec();
    s.sort_unstable();
    s.dedup();
    if *s.last().unwrap() > F_MAX {
        return Err(SiteRefuse::HFracOutside);
    }
    Ok(s)
}

pub const H_ROWS: usize = 1 << 16;

#[derive(Clone, Debug)]
pub struct HTable {
    pub fset: Vec<u32>,
    pub rows: Vec<TableRow>,
    pub seg: Vec<u64>,
}

impl HTable {
    pub fn build(spec: CastSpec, fset: &[u32]) -> Result<HTable, SiteRefuse> {
        assert!(fset.windows(2).all(|w| w[0] < w[1]), "Fset ascending, distinct");
        let mut rows = vec![TableRow::EMPTY; H_ROWS];
        for (j, &f) in fset.iter().enumerate() {
            let t = FracTable::build(spec, f, false).map_err(|_| SiteRefuse::Frac(f as i64))?;
            rows[256 * j..256 * j + 256].copy_from_slice(&t.rows);
        }
        let seg = (0..H_ROWS as u64).map(|i| i >> 8).collect();
        Ok(HTable { fset: fset.to_vec(), rows, seg })
    }

    fn col(&self, k: usize) -> Vec<u64> {
        self.rows
            .iter()
            .map(|r| tf(match k { 0 => r.val, 1 => r.lo, _ => r.hi }))
            .collect()
    }

    /// `(VAL~, LO~, HI~, SEG~)` at `z` of 16 variables from the 2^16 rows.
    pub fn direct(&self, z: &[E3]) -> [E3; 4] {
        [mle3_base(&self.col(0), z), mle3_base(&self.col(1), z), mle3_base(&self.col(2), z), mle3_base(&self.seg, z)]
    }

    /// The same from the closed form of (c3): `O(256 |Fset|)`.
    pub fn closed(&self, z: &[E3]) -> [E3; 4] {
        assert_eq!(z.len(), 16);
        let (zlo, zhi) = (&z[..8], &z[8..]);
        let eqh = eq3(zhi);
        let rest = self.fset.iter().enumerate().fold(E3::ONE, |a, (j, _)| a.sub(eqh[j]));
        let mut out = [E3::ZERO; 4];
        for k in 0..3 {
            let col = self.col(k);
            for j in 0..self.fset.len() {
                let part = mle3_base(&col[256 * j..256 * j + 256], zlo);
                out[k] = out[k].add(eqh[j].mul(part));
            }
        }
        out[1] = out[1].add(rest);
        out[3] = (0..8).fold(E3::ZERO, |a, k| a.add(z[8 + k].scale(1 << k)));
        out
    }
}

#[derive(Clone, Debug)]
pub struct HCells {
    pub fset: Vec<u32>,
    /// `j_b` per block.
    pub jb: Vec<usize>,
    pub codes: Vec<u8>,
    /// `I(x) = 256 j_b(x) + c(x)`.
    pub idx: Vec<usize>,
}

/// The cast of `h` cell by cell at each block's own frac. Cell `x` has its
/// in-block index on the low variables and its block on the high ones.
pub fn h_index(spec: CastSpec, fb: &[u32], block_len: usize, w: &[i128]) -> Result<HCells, HRefuse> {
    assert_eq!(w.len(), fb.len() * block_len);
    let fset = h_fset(fb).map_err(HRefuse::Site)?;
    let jb: Vec<usize> = fb.iter().map(|f| fset.iter().position(|g| g == f).unwrap()).collect();
    let mut codes = Vec::with_capacity(w.len());
    for (x, &v) in w.iter().enumerate() {
        let b = x / block_len;
        codes.push(cast_fp8(spec, fb[b], false, v).map_err(|e| match e {
            CastRefuse::AboveT => HRefuse::AboveT { cell: x },
            _ => HRefuse::Domain { cell: x },
        })?);
    }
    let idx = codes.iter().enumerate().map(|(x, &c)| 256 * jb[x / block_len] + c as usize).collect();
    Ok(HCells { fset, jb, codes, idx })
}

/// `j~(z_high) = sum_b eq(z_high, b) j_b` (the verifier's `SEG` value).
pub fn seg_value(jb: &[usize], z_high: &[E3]) -> E3 {
    let eqb = eq3(z_high);
    jb.iter().enumerate().fold(E3::ZERO, |a, (b, &j)| a.add(eqb[b].scale(j as u64)))
}

#[derive(Clone, Debug)]
pub struct HLs {
    pub cells: HCells,
    pub y1: Vec<E3>,
    pub y2: Vec<E3>,
    /// `<L + e1 H + e2 SEG, Y1> + e3 <VAL, Y2>`.
    pub term: E3,
    /// `<SEG, Y1>` from the pushforward.
    pub seg_ip: E3,
    /// `j~(rho_D)` from `Fset` and the block fracs.
    pub seg_val: E3,
    /// `L~ + e1 H~ + e2 j~ + e3 <VAL, Y2>` with `<VAL, Y2>` from the cells.
    pub rhs: E3,
}

pub fn h_ls(
    spec: CastSpec,
    fb: &[u32],
    block_len: usize,
    w: &[i128],
    rho: &[E3],
    rout: &[E3],
    e: [E3; 3],
) -> Result<HLs, HRefuse> {
    let cells = h_index(spec, fb, block_len, w)?;
    let tab = HTable::build(spec, &cells.fset).map_err(HRefuse::Site)?;
    let (eq_rho, eq_rout) = (eq3(rho), eq3(rout));
    let y1 = pushforward(&cells.idx, &eq_rho, H_ROWS);
    let y2 = pushforward(&cells.idx, &eq_rout, H_ROWS);
    let (mut term, mut seg_ip) = (E3::ZERO, E3::ZERO);
    for i in 0..H_ROWS {
        let r = tab.rows[i];
        if !y1[i].is_zero() {
            let col = E3::base(r.lo as i128).add(e[0].scale(tf(r.hi))).add(e[1].scale(tab.seg[i]));
            term = term.add(y1[i].mul(col));
            seg_ip = seg_ip.add(y1[i].scale(tab.seg[i]));
        }
        if !y2[i].is_zero() {
            term = term.add(e[2].mul(y2[i]).scale(tf(r.val)));
        }
    }
    let nc = block_len.trailing_zeros() as usize;
    let seg_val = seg_value(&cells.jb, &rho[nc..]);
    let cell = |g: &dyn Fn(usize) -> u64, eqv: &[E3]| {
        cells.idx.iter().enumerate().fold(E3::ZERO, |a, (x, &i)| a.add(eqv[x].scale(g(i))))
    };
    let lt = cell(&|i| tf(tab.rows[i].lo), &eq_rho);
    let ht = cell(&|i| tf(tab.rows[i].hi), &eq_rho);
    let vt = cell(&|i| tf(tab.rows[i].val), &eq_rout);
    let rhs = lt.add(e[0].mul(ht)).add(e[1].mul(seg_val)).add(e[2].mul(vt));
    Ok(HLs { cells, y1, y2, term, seg_ip, seg_val, rhs })
}
