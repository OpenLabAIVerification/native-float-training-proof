//! Stage B.3 backward trace: every committed input the Layer and head
//! oracles read, recorded from 1 run of the CPU engine
//! ([`super::bwd_e4m3_ref::run_b3_backward_traced`]). Author: Deepak Buddha.
//!
//! Orders. A cast site the engine runs once per query head (`L10`, `L11`,
//! `L13`, `L14`, `L15`, `L28`) or per KV head (`L27`, `L29`) is 1 cast: the
//! calls stack head-major and the floor groups of a call follow those of the
//! calls before it. `N7`, `N9`, `N10` and `N11` take 1 leg per query head;
//! the trace holds 1 leg of rows `(b, hh, t)` (`b` the token block, `hh` the
//! head, `t` the row in the block), the row order of `x = (nb, rib, nj)` in
//! the Layer map. A leg with block meta (`N1b`, `N5`, `N16`) holds `e_in`
//! and `row_nz` per block. `FLOOR_L` and `FLOOR_HEAD` place each `e_floor`
//! by size, largest first, then in site order, as the 2 maps do.
//!
//! The head division follows the oracle: a loss-masked row reads `e = [v =
//! 0]`, `d = 1` and target 0. `L12` and `H1` hold `d` as a committed column;
//! no `d` is public.
//!
//! Secrets. Every witness vector is a [`SecretVec`] (zeroed on drop, no
//! `Clone`, no `Debug`); `Debug` of the trace prints lengths only.
#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fmt;

use super::bwd_e4m3_ref::{
    row_mask, B3Error, B3Output, CastWitness, Dims, EgKind, FwdWitness, GradTensor, LegIn, LegParams, NormGroup, OpFracs,
};
use crate::wipe::SecretVec;

mod device_words;

/// The 26 cast sites of a layer, in the Layer map's `CastSite::ALL` order.
pub const CAST_SITES: [&str; 26] = [
    "L1", "L2", "L3", "L4", "L5", "L6", "L8", "L9", "L10", "L11", "L13", "L14", "L15", "L16", "L17", "L18", "L19", "L20", "L21", "L23",
    "L24", "L25", "L26", "L27", "L28", "L29",
];
/// The sites that keep `e_floor` in `FLOOR_L`, in [`CAST_SITES`] order.
pub const FLOOR_L_SITES: [&str; 11] = ["L2", "L4", "L6", "L9", "L17", "L19", "L21", "L23", "L24", "L25", "L26"];
/// The 11 normalizer groups of a layer (`NormSite::ALL`), engine names.
pub const NORM_SITES: [&str; 11] = ["N1", "N1b", "N2+N3", "N4+N5", "N6", "N7", "N9", "N10", "N11", "N12+N13+N14", "N15+N16"];
/// The head casts in `HeadArm::CASTS` order.
pub const HEAD_CASTS: [&str; 4] = ["H2", "H3", "H4", "H6"];
/// The head casts that keep `e_floor` in `FLOOR_HEAD`.
pub const FLOOR_HEAD_SITES: [&str; 3] = ["H3", "H4", "H6"];
/// `log2` cells of `FLOOR_L` and of `FLOOR_HEAD`.
pub const FLOOR_LOG: u32 = 13;

/// The groups whose per-head legs stack into 1 leg.
const STACKED: [&str; 4] = ["N7", "N9", "N10", "N11"];
/// `(group, leg)` with `e_in` and `row_nz` per block.
const BLOCK_META: [(&str, usize); 3] = [("N1b", 0), ("N4+N5", 1), ("N15+N16", 1)];

/// 1 cast site in the engine's element order: the `rows x k` inputs `w`,
/// the grid per `(row, tile)`, the floor group of each row, and per group
/// `e_floor` and `row_nz`.
pub struct CastTrace {
    pub site: &'static str,
    pub rows: usize,
    pub k: usize,
    pub tile: usize,
    pub b_bits: u32,
    pub w: SecretVec<i64>,
    pub grid: SecretVec<i32>,
    pub group: Vec<u32>,
    pub e_floor: SecretVec<i32>,
    pub row_nz: SecretVec<u8>,
}

/// 1 normalizer leg: `n` (`rows x cols`) and per meta row (each row, or
/// each block when `block_meta`) `e_in` and `row_nz`; `N1b` adds `up`
/// (`n = gh up`).
pub struct LegTrace {
    pub params: LegParams,
    pub rows: usize,
    pub cols: usize,
    pub block_meta: bool,
    pub n: SecretVec<i128>,
    pub e_in: SecretVec<i32>,
    pub row_nz: SecretVec<u8>,
    pub up: Option<SecretVec<i64>>,
}

/// 1 normalizer group: its legs, `W_q`, the rows of a block and the shared
/// `e_blk`, `blk_nz` per block.
pub struct NormTrace {
    pub site: &'static str,
    pub w_q: u32,
    pub block_rows: usize,
    pub legs: Vec<LegTrace>,
    pub e_blk: SecretVec<i32>,
    pub blk_nz: SecretVec<u8>,
}

/// `N8` per `(hh, q)` row: the input `x` and `q = RNE(x / 2^24)`.
pub struct N8Trace {
    pub x: SecretVec<i128>,
    pub q: SecretVec<i64>,
}

/// 1 RMSNorm VJP (`N4`, `N15`, `HN2`) per row: Step A `d1 = RNE(dot /
/// 2^(log2 d + op_frac))`, Step B `coef2 = RNE(u d1 / 2^op_frac)`.
pub struct VjpTrace {
    pub op_frac: i32,
    pub dot: SecretVec<i128>,
    pub u: SecretVec<i64>,
    pub d1: SecretVec<i64>,
    pub coef2: SecretVec<i64>,
}

impl VjpTrace {
    pub(crate) fn new(op_frac: i32, rows: usize) -> Self {
        VjpTrace {
            op_frac,
            dot: SecretVec::with_capacity(rows),
            u: SecretVec::with_capacity(rows),
            d1: SecretVec::with_capacity(rows),
            coef2: SecretVec::with_capacity(rows),
        }
    }

    pub(crate) fn push(&mut self, dot: i128, u: i64, d1: i64, coef2: i64) {
        self.dot.push(dot);
        self.u.push(u);
        self.d1.push(d1);
        self.coef2.push(coef2);
    }
}

/// A division arm: the numerators `e` and the committed row sums `d`.
pub struct DivTrace {
    pub e: SecretVec<u64>,
    pub d: SecretVec<u64>,
}

/// The inputs of 1 layer's backward arms.
pub struct LayerTrace {
    pub layer: usize,
    pub op_fracs: OpFracs,
    /// `L12`: `[h, s, s]` causal exp numerators (0 above the diagonal) and
    /// `D` per `(hh, q)`.
    pub div: DivTrace,
    /// The 26 sites of [`CAST_SITES`].
    pub casts: Vec<CastTrace>,
    /// The 11 groups of [`NORM_SITES`].
    pub norms: Vec<NormTrace>,
    pub n8: N8Trace,
    /// `N4` on `normed_op` and `N15` on `n1_op`.
    pub vjp4: VjpTrace,
    pub vjp15: VjpTrace,
    /// `FLOOR_L`: the `e_floor` of [`FLOOR_L_SITES`] at [`Self::floor_at`].
    pub floor_l: SecretVec<i32>,
    pub floor_at: Vec<(&'static str, usize)>,
}

/// `HN0`: `normed_final^T` (`d x s`) on `2^-F`; its output `x_op_final^T`
/// is the `H4` input.
pub struct Hn0Trace {
    pub f: i32,
    pub x: SecretVec<i64>,
}

/// The inputs of the head arms.
pub struct HeadTrace {
    /// `H1`: `e` `[s, v]` and `d` per row.
    pub div: DivTrace,
    /// Public: `tokens[s + 1]` on a kept row, else 0.
    pub targets: Vec<u32>,
    /// The 4 casts of [`HEAD_CASTS`].
    pub casts: Vec<CastTrace>,
    pub hn1: NormTrace,
    pub hn2: NormTrace,
    /// Step A and Step B of the `HN2` VJP.
    pub vjp: VjpTrace,
    pub hn0: Hn0Trace,
    /// `FLOOR_HEAD`: the `e_floor` of [`FLOOR_HEAD_SITES`] at
    /// [`Self::floor_at`].
    pub floor: SecretVec<i32>,
    pub floor_at: Vec<(&'static str, usize)>,
}

impl HeadTrace {
    pub fn e(&self) -> &[u64] {
        &self.div.e
    }

    pub fn d(&self) -> &[u64] {
        &self.div.d
    }

    /// The `H6` input `grad_x_0^T` (`d x s`).
    pub fn w6(&self) -> &[i64] {
        &self.casts[3].w
    }

    /// The `H6` grid per row; `None` when the tiles of a row differ
    /// (`HeadInput::CastGrid(H6)` takes the grid per tile).
    pub fn h6_grid_rows(&self) -> Option<SecretVec<i32>> {
        let c = &self.casts[3];
        let nt = c.k / c.tile;
        let mut out = SecretVec::with_capacity(c.rows);
        for r in 0..c.rows {
            let g = &c.grid[r * nt..(r + 1) * nt];
            if g.iter().any(|&x| x != g[0]) {
                return None;
            }
            out.push(g[0]);
        }
        Some(out)
    }
}

/// 1 trainable tensor: `N` on `2^e_G`; the tied embedding keeps leg A
/// (`g_dU`) in `n` and leg B (the token scatter) in `scatter`. A GEMM
/// wgrad keeps its floor rows in `ab` (`e_G(i, j) = a[i] + b[j] - 18`), the
/// scatter leg in `scat_a` (`e_G(v, c) = a[c] - 9`).
pub struct GradLegs {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub n: SecretVec<i64>,
    pub e_g: SecretVec<i32>,
    pub scatter: Option<(SecretVec<i64>, SecretVec<i32>)>,
    pub ab: Option<(SecretVec<i32>, SecretVec<i32>)>,
    pub scat_a: Option<SecretVec<i32>>,
}

impl GradLegs {
    fn of(t: &GradTensor) -> Self {
        GradLegs {
            name: t.name.clone(),
            rows: t.rows,
            cols: t.cols,
            n: SecretVec::new(t.n.clone()),
            e_g: SecretVec::new(t.e_g.clone()),
            scatter: t.leg_b.as_ref().map(|b| (SecretVec::new(b.n.clone()), SecretVec::new(b.e_g.clone()))),
            ab: match &t.kind {
                EgKind::Outer { a, b } => Some((SecretVec::new(a.clone()), SecretVec::new(b.clone()))),
                _ => None,
            },
            scat_a: t.leg_b.as_ref().and_then(|b| match &b.kind {
                EgKind::Scatter { a, .. } => Some(SecretVec::new(a.clone())),
                _ => None,
            }),
        }
    }
}

/// The trace of 1 backward.
pub struct B3Trace {
    pub dims: Dims,
    pub head: HeadTrace,
    /// Layer `l` at index `l`.
    pub layers: Vec<LayerTrace>,
    /// The 7 matrices of each layer (`wq, wk, wv, wo, w_gate, w_up,
    /// w_down`), then the embedding: the order of [`B3Output::pub_st`].
    pub grads: Vec<GradLegs>,
    pub pub_st: Vec<i32>,
}

impl B3Trace {
    /// `PubST` as the 57 Llama Nano 8M scales; `None` at another shape.
    pub fn pub_st_nano(&self) -> Option<[i32; 57]> {
        self.pub_st.as_slice().try_into().ok()
    }
}

impl fmt::Debug for B3Trace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let cells = |cs: &[CastTrace]| cs.iter().map(|c| c.w.len()).sum::<usize>();
        f.debug_struct("B3Trace")
            .field("dims", &self.dims)
            .field("layer_cast_cells", &self.layers.iter().map(|l| cells(&l.casts)).collect::<Vec<_>>())
            .field("head_cast_cells", &cells(&self.head.casts))
            .field("grads", &self.grads.len())
            .field("pub_st", &self.pub_st)
            .finish_non_exhaustive()
    }
}

/// A secret buffer that grows by copy: a full buffer moves to one twice as
/// large and the old one is zeroed (a `Vec` regrow frees it unzeroed).
struct Grow<T: Copy> {
    v: SecretVec<T>,
    cap: usize,
}

impl<T: Copy> Grow<T> {
    fn new() -> Self {
        Grow { v: SecretVec::with_capacity(0), cap: 0 }
    }

    fn push(&mut self, x: T) {
        if self.v.len() == self.cap {
            let cap = (2 * self.cap).max(1024);
            let mut n = SecretVec::with_capacity(cap);
            self.v.iter().for_each(|&y| n.push(y));
            self.v = n;
            self.cap = cap;
        }
        self.v.push(x);
    }
}

fn leg_of(li: &LegIn) -> LegTrace {
    LegTrace {
        params: li.params,
        rows: li.rows,
        cols: li.cols,
        block_meta: false,
        n: SecretVec::new(li.n.clone()),
        e_in: SecretVec::new(li.e_in.clone()),
        row_nz: SecretVec::new(li.row_nz_in.clone()),
        up: None,
    }
}

/// The engine's witnesses by site, in call order; `Ctx` fills it and reads
/// nothing back.
#[derive(Default)]
pub(crate) struct Recorder {
    casts: BTreeMap<String, Vec<CastTrace>>,
    norms: BTreeMap<String, Vec<NormTrace>>,
    n8: BTreeMap<String, (Grow<i128>, Grow<i64>)>,
    vjps: BTreeMap<String, Vec<VjpTrace>>,
    divs: BTreeMap<String, u64>,
}

impl Recorder {
    pub(crate) fn cast(&mut self, site: &str, c: &CastWitness) {
        let t = CastTrace {
            site: "",
            rows: c.rows,
            k: c.k,
            tile: c.tile,
            b_bits: c.b_bits,
            w: SecretVec::new(c.w.clone()),
            grid: SecretVec::new(c.grid.clone()),
            group: c.group.clone(),
            e_floor: SecretVec::new(c.e_floor.clone()),
            row_nz: SecretVec::new(c.row_nz.clone()),
        };
        self.casts.entry(site.to_string()).or_default().push(t);
    }

    pub(crate) fn norm(&mut self, site: &str, g: &NormGroup) {
        let t = NormTrace {
            site: "",
            w_q: g.w_q,
            block_rows: g.block_rows,
            legs: g.legs.iter().map(|l| leg_of(&l.input)).collect(),
            e_blk: SecretVec::new(g.e_blk.clone()),
            blk_nz: SecretVec::new(g.blk_nz.iter().map(|&x| x as u8).collect()),
        };
        self.norms.entry(site.to_string()).or_default().push(t);
    }

    pub(crate) fn fixed(&mut self, site: &str, x: i128, q: i64) {
        if !self.n8.contains_key(site) {
            self.n8.insert(site.to_string(), (Grow::new(), Grow::new()));
        }
        if let Some((xs, qs)) = self.n8.get_mut(site) {
            xs.push(x);
            qs.push(q);
        }
    }

    pub(crate) fn vjp(&mut self, site: &str, t: VjpTrace) {
        self.vjps.entry(site.to_string()).or_default().push(t);
    }

    pub(crate) fn div(&mut self, site: &str) {
        match self.divs.get_mut(site) {
            Some(c) => *c += 1,
            None => {
                self.divs.insert(site.to_string(), 1);
            }
        }
    }

    fn is_empty(&self) -> bool {
        self.casts.is_empty() && self.norms.is_empty() && self.n8.is_empty() && self.vjps.is_empty() && self.divs.is_empty()
    }
}

fn internal(what: &'static str) -> B3Error {
    B3Error::Internal(what)
}

fn take<T>(m: &mut BTreeMap<String, Vec<T>>, key: &str) -> Result<Vec<T>, B3Error> {
    m.remove(key).ok_or(internal("trace: an engine site did not run"))
}

fn one<T>(v: Vec<T>) -> Result<T, B3Error> {
    let mut it = v.into_iter();
    match (it.next(), it.next()) {
        (Some(x), None) => Ok(x),
        _ => Err(internal("trace: a site ran other than once")),
    }
}

/// The calls of 1 cast site as 1 cast (rows stack, groups offset).
fn stack_casts(site: &'static str, parts: Vec<CastTrace>) -> Result<CastTrace, B3Error> {
    let (k, tile, b_bits) = match parts.first() {
        Some(p) => (p.k, p.tile, p.b_bits),
        None => return Err(internal("trace: a cast site did not run")),
    };
    if parts.iter().any(|p| (p.k, p.tile, p.b_bits) != (k, tile, b_bits)) {
        return Err(internal("trace: the calls of a cast site differ in shape"));
    }
    if parts.len() == 1 {
        let mut p = one(parts)?;
        p.site = site;
        return Ok(p);
    }
    let sum = |f: fn(&CastTrace) -> usize| parts.iter().map(f).sum::<usize>();
    let rows = sum(|p| p.rows);
    let mut w = SecretVec::with_capacity(sum(|p| p.w.len()));
    let mut grid = SecretVec::with_capacity(sum(|p| p.grid.len()));
    let mut e_floor = SecretVec::with_capacity(sum(|p| p.e_floor.len()));
    let mut row_nz = SecretVec::with_capacity(sum(|p| p.row_nz.len()));
    let mut group = Vec::with_capacity(rows);
    for p in &parts {
        let base = e_floor.len() as u32;
        group.extend(p.group.iter().map(|&g| g + base));
        p.w.iter().for_each(|&x| w.push(x));
        p.grid.iter().for_each(|&x| grid.push(x));
        p.e_floor.iter().for_each(|&x| e_floor.push(x));
        p.row_nz.iter().for_each(|&x| row_nz.push(x));
    }
    Ok(CastTrace { site, rows, k, tile, b_bits, w, grid, group, e_floor, row_nz })
}

/// The per-head legs of `g` as 1 leg of rows `(b, hh, t)`.
fn stack_legs(g: &mut NormTrace) -> Result<(), B3Error> {
    let br = g.block_rows;
    let (params, rows, cols) = match g.legs.first() {
        Some(l) => (l.params, l.rows, l.cols),
        None => return Err(internal("trace: a group has no leg")),
    };
    let same = g.legs.iter().all(|l| (l.params, l.rows, l.cols) == (params, rows, cols) && l.e_in.len() == rows);
    if !same || br == 0 || rows % br != 0 {
        return Err(internal("trace: the per-head legs differ in shape"));
    }
    let nh = g.legs.len();
    let mut n = SecretVec::with_capacity(nh * rows * cols);
    let mut e_in = SecretVec::with_capacity(nh * rows);
    let mut row_nz = SecretVec::with_capacity(nh * rows);
    for b in 0..rows / br {
        for leg in &g.legs {
            for t in b * br..(b + 1) * br {
                leg.n[t * cols..(t + 1) * cols].iter().for_each(|&x| n.push(x));
                e_in.push(leg.e_in[t]);
                row_nz.push(leg.row_nz[t]);
            }
        }
    }
    let leg = LegTrace { params, rows: nh * rows, cols, block_meta: false, n, e_in, row_nz, up: None };
    g.legs = vec![leg];
    g.block_rows = nh * br;
    Ok(())
}

/// `e_in` and `row_nz` of a block-constant leg, per block.
fn to_block_meta(leg: &mut LegTrace, br: usize) -> Result<(), B3Error> {
    if br == 0 || leg.rows % br != 0 || leg.e_in.len() != leg.rows {
        return Err(internal("trace: a block-meta leg off its blocks"));
    }
    let nb = leg.rows / br;
    let mut e = SecretVec::with_capacity(nb);
    let mut z = SecretVec::with_capacity(nb);
    for b in 0..nb {
        let (e0, z0) = (leg.e_in[b * br], leg.row_nz[b * br]);
        if (b * br..(b + 1) * br).any(|r| leg.e_in[r] != e0 || leg.row_nz[r] != z0) {
            return Err(internal("trace: a block-meta leg varies inside a block"));
        }
        e.push(e0);
        z.push(z0);
    }
    leg.e_in = e;
    leg.row_nz = z;
    leg.block_meta = true;
    Ok(())
}

/// Floor blocks placed by size, largest first, then in `parts` order, each
/// at a multiple of its size, in `2^13` cells (0 elsewhere).
type FloorBlock = (SecretVec<i32>, Vec<(&'static str, usize)>);

fn pack_floor(parts: &[(&'static str, &[i32])]) -> Result<FloorBlock, B3Error> {
    let mut ord: Vec<usize> = (0..parts.len()).collect();
    ord.sort_by(|&a, &b| parts[b].1.len().cmp(&parts[a].1.len()).then(a.cmp(&b)));
    let cap = 1usize << FLOOR_LOG;
    let mut out = SecretVec::new(vec![0i32; cap]);
    let mut at = vec![0usize; parts.len()];
    let mut cur = 0usize;
    for i in ord {
        let e = parts[i].1;
        if !e.len().is_power_of_two() {
            return Err(internal("trace: a floor block is not a power of 2"));
        }
        cur = cur.div_ceil(e.len()) * e.len();
        if cur + e.len() > cap {
            return Err(internal("trace: the floor blocks pass 2^13 cells"));
        }
        out[cur..cur + e.len()].copy_from_slice(e);
        at[i] = cur;
        cur += e.len();
    }
    Ok((out, parts.iter().zip(at).map(|(p, a)| (p.0, a)).collect()))
}

fn layer_div(v_exp: &[u64], h: usize, s: usize) -> Result<DivTrace, B3Error> {
    if v_exp.len() != h * s * s {
        return Err(internal("trace: v_exp off [h, s, s]"));
    }
    let mut d = SecretVec::with_capacity(h * s);
    for r in 0..h * s {
        d.push(v_exp[r * s..r * s + r % s + 1].iter().sum());
    }
    Ok(DivTrace { e: SecretVec::new(v_exp.to_vec()), d })
}

fn head_div(w: &FwdWitness) -> (DivTrace, Vec<u32>) {
    let Dims { s, v, .. } = w.dims;
    let keep = row_mask(&w.loss_mask);
    let mut e = SecretVec::with_capacity(s * v);
    let mut d = SecretVec::with_capacity(s);
    let mut targets = Vec::with_capacity(s);
    for (r, &kept) in keep.iter().enumerate() {
        if kept {
            let row = &w.ce_exp[r * v..(r + 1) * v];
            row.iter().for_each(|&x| e.push(x));
            d.push(row.iter().sum());
            targets.push(w.tokens[r + 1]);
        } else {
            (0..v).for_each(|c| e.push(u64::from(c == 0)));
            d.push(1);
            targets.push(0);
        }
    }
    (DivTrace { e, d }, targets)
}

fn one_norm(m: &mut BTreeMap<String, Vec<NormTrace>>, key: &str, site: &'static str) -> Result<NormTrace, B3Error> {
    let mut g = one(take(m, key)?)?;
    g.site = site;
    Ok(g)
}

impl B3Trace {
    /// The trace of a v2.6 run on `w` from the engine's record; every
    /// recorded site must find its place.
    pub(crate) fn assemble(w: &FwdWitness, out: &B3Output, mut rec: Recorder) -> Result<B3Trace, B3Error> {
        let dims = w.dims;
        let Dims { s, d, v, h, kv, layers, .. } = dims;
        if kv != 1 {
            return Err(B3Error::Shape("trace: 1 KV head"));
        }
        let mut lts = Vec::with_capacity(layers);
        for l in 0..layers {
            let key = |x: &str| format!("l{l}.{x}");
            let mut casts = Vec::with_capacity(CAST_SITES.len());
            for site in CAST_SITES {
                casts.push(stack_casts(site, take(&mut rec.casts, &key(site))?)?);
            }
            let mut norms = Vec::with_capacity(NORM_SITES.len());
            for site in NORM_SITES {
                let mut g = one_norm(&mut rec.norms, &key(site), site)?;
                if STACKED.contains(&site) {
                    stack_legs(&mut g)?;
                }
                for &(bs, m) in &BLOCK_META {
                    if bs == site {
                        let br = g.block_rows;
                        to_block_meta(g.legs.get_mut(m).ok_or(internal("trace: a block-meta leg is missing"))?, br)?;
                    }
                }
                if site == "N1b" {
                    g.legs[0].up = Some(SecretVec::new(w.layers[l].up.clone()));
                }
                norms.push(g);
            }
            let (xs, qs) = rec.n8.remove(&key("N8")).ok_or(internal("trace: N8 did not run"))?;
            let n8 = N8Trace { x: xs.v, q: qs.v };
            if n8.x.len() != h * s {
                return Err(internal("trace: N8 rows off h s"));
            }
            let vjp4 = one(take(&mut rec.vjps, &key("N4"))?)?;
            let vjp15 = one(take(&mut rec.vjps, &key("N15"))?)?;
            let div = layer_div(&w.layers[l].v_exp, h, s)?;
            if rec.divs.remove(&key("L12")) != Some((h * s * (s + 1) / 2) as u64) {
                return Err(internal("trace: L12 divisions off the causal count"));
            }
            let parts: Vec<(&'static str, &[i32])> = FLOOR_L_SITES
                .iter()
                .map(|&x| (x, CAST_SITES.iter().position(|&c| c == x).map_or(&[][..], |i| &casts[i].e_floor[..])))
                .collect();
            let (floor_l, floor_at) = pack_floor(&parts)?;
            let op_fracs = w.op_fracs.get(l).copied().ok_or(internal("trace: no v2.6 op fracs"))?;
            lts.push(LayerTrace { layer: l, op_fracs, div, casts, norms, n8, vjp4, vjp15, floor_l, floor_at });
        }
        let mut hc = Vec::with_capacity(HEAD_CASTS.len());
        for site in HEAD_CASTS {
            hc.push(stack_casts(site, take(&mut rec.casts, site)?)?);
        }
        let hn1 = one_norm(&mut rec.norms, "HN1", "HN1")?;
        let hn2 = one_norm(&mut rec.norms, "HN2", "HN2")?;
        let vjp = one(take(&mut rec.vjps, "HN2")?)?;
        if rec.divs.remove("H1") != Some((s * v) as u64) {
            return Err(internal("trace: H1 divisions off s v"));
        }
        let (div, targets) = head_div(w);
        if w.normed_final.len() != s * d {
            return Err(internal("trace: no v2.6 normed_final"));
        }
        let mut x = SecretVec::with_capacity(s * d);
        for c in 0..d {
            (0..s).for_each(|t| x.push(w.normed_final[t * d + c]));
        }
        let hn0 = Hn0Trace { f: w.final_frac, x };
        let parts: Vec<(&'static str, &[i32])> = FLOOR_HEAD_SITES
            .iter()
            .map(|&x| (x, HEAD_CASTS.iter().position(|&c| c == x).map_or(&[][..], |i| &hc[i].e_floor[..])))
            .collect();
        let (floor, floor_at) = pack_floor(&parts)?;
        let head = HeadTrace { div, targets, casts: hc, hn1, hn2, vjp, hn0, floor, floor_at };
        if !rec.is_empty() {
            return Err(internal("trace: an engine site has no place in the trace"));
        }
        let grads: Vec<GradLegs> = out.tensors.iter().filter(|t| !matches!(t.kind, EgKind::Frozen { .. })).map(GradLegs::of).collect();
        if grads.len() != 7 * layers + 1 || grads.len() != out.pub_st.len() {
            return Err(internal("trace: trainable tensors off PubST"));
        }
        Ok(B3Trace { dims, head, layers: lts, grads, pub_st: out.pub_st.clone() })
    }
}

#[cfg(feature = "field_k3")]
mod parity {
    use super::*;
    use crate::fasr_next::b1_k17::CastCol;
    use crate::tv::head_bwd_oracle::{HeadArm, HeadGroup, HeadInput, HeadMap, HeadShapes, HeadSlot};
    use crate::tv::layer_bwd_oracle::{
        CastSite, FixedShape, FixedSite, LCol, LayerBwdMap, LegMode, NormSite, Region, Slot, FLOOR_L_LOG, THREE_LIMB_N9_N11,
    };

    fn need(ok: bool, what: impl FnOnce() -> String) -> Result<(), String> {
        if ok {
            Ok(())
        } else {
            Err(format!("B3Trace parity: {}", what()))
        }
    }

    fn vjp_len(t: &VjpTrace, n: usize) -> bool {
        [t.dot.len(), t.u.len(), t.d1.len(), t.coef2.len()].iter().all(|&x| x == n)
    }

    fn mode_params(m: LegMode) -> LegParams {
        match m {
            LegMode::Res1 => LegParams::RES,
            LegMode::L2 => LegParams::L2,
            LegMode::L3 => LegParams::L3,
        }
    }

    impl LayerTrace {
        /// Every slice against `LayerBwdMap::nano(l, THREE_LIMB_N9_N11,
        /// op_frac)` at the `N15` op frac (the map takes 1 for both VJPs)
        /// and every `FLOOR_L` offset against its `e_floor` slot.
        pub fn check_nano_map(&self) -> Result<(), String> {
            let l = self.layer;
            let op = u32::try_from(self.vjp15.op_frac).map_err(|_| format!("layer {l}: op frac {}", self.vjp15.op_frac))?;
            let map = LayerBwdMap::nano(l as u32, THREE_LIMB_N9_N11, op)?;
            let sh = &map.shapes;
            let dv = sh.div.ok_or_else(|| format!("layer {l}: the map has no division"))?;
            need(self.div.e.len() == 1 << dv.k && self.div.d.len() == 1 << dv.row_bits, || format!("layer {l} L12"))?;
            need(sh.casts.len() == self.casts.len() && sh.norms.len() == self.norms.len(), || format!("layer {l}: site count"))?;
            let fl = map.regions.iter().find(|r| r.0 == Region::FloorL).copied();
            let (_, fl_base, fl_log) = fl.ok_or_else(|| format!("layer {l}: no FLOOR_L region"))?;
            need(fl_log == FLOOR_L_LOG && self.floor_l.len() == 1 << fl_log, || format!("layer {l}: FLOOR_L of 2^{fl_log}"))?;
            for (i, &(site, cs, in_floor)) in sh.casts.iter().enumerate() {
                let c = &self.casts[i];
                let at = || format!("layer {l} {}", c.site);
                need(format!("{site:?}") == c.site && CastSite::ALL[i] == site, at)?;
                need(c.w.len() == 1 << cs.k() && c.grid.len() == 1 << cs.kb(), || format!("{} w or grid", at()))?;
                need(c.e_floor.len() == 1 << cs.fl_bits && c.row_nz.len() == 1 << cs.fl_bits, || format!("{} floor", at()))?;
                need(c.group.len() == c.rows && in_floor == FLOOR_L_SITES.contains(&c.site), || format!("{} FLOOR_L", at()))?;
                if in_floor {
                    let off = map.slot(Slot::Cast(site, LCol::EFloor))?.offset;
                    let mine = self.floor_at.iter().find(|x| x.0 == c.site).map(|x| x.1 as u64);
                    need(off.checked_sub(fl_base) == mine, || format!("{} at {mine:?}, map {off} - {fl_base}", at()))?;
                    let o = mine.unwrap_or(0) as usize;
                    need(self.floor_l[o..o + c.e_floor.len()] == c.e_floor[..], || format!("{} floor cells", at()))?;
                }
            }
            for (i, (site, gs)) in sh.norms.iter().enumerate() {
                let g = &self.norms[i];
                let at = || format!("layer {l} {}", g.site);
                need(NormSite::ALL[i] == *site && NORM_SITES[i] == g.site, at)?;
                need(g.w_q == gs.w_q && g.block_rows == 1 << gs.rib, || format!("{} w_q or block", at()))?;
                need(g.e_blk.len() == 1 << gs.nb && g.blk_nz.len() == 1 << gs.nb, || format!("{} blocks", at()))?;
                need(g.legs.len() == gs.legs.len(), || format!("{} legs", at()))?;
                for (m, (lt, ls)) in g.legs.iter().zip(&gs.legs).enumerate() {
                    let (k, mb) = (gs.k(), gs.meta_bits(m));
                    let up = lt.up.as_ref().map(|u| u.len());
                    let ok = lt.n.len() == 1 << k
                        && lt.e_in.len() == 1 << mb
                        && lt.row_nz.len() == 1 << mb
                        && lt.block_meta == ls.block_meta
                        && up == ls.up.then_some(1 << k)
                        && lt.params == mode_params(ls.mode);
                    need(ok, || format!("{} leg {m}", at()))?;
                }
            }
            for (site, fs) in &sh.fixed {
                let n = 1usize << fs.k();
                let ok = match (site, fs) {
                    (FixedSite::N8, FixedShape::N8 { .. }) => self.n8.x.len() == n && self.n8.q.len() == n,
                    (FixedSite::Vjp4, FixedShape::Vjp { .. }) => vjp_len(&self.vjp4, n),
                    (FixedSite::Vjp15, FixedShape::Vjp { op_frac, .. }) => vjp_len(&self.vjp15, n) && *op_frac == op,
                    _ => false,
                };
                need(ok, || format!("layer {l} {site:?}"))?;
            }
            Ok(())
        }
    }

    impl HeadTrace {
        /// Every slice against `HeadMap::new(HeadShapes::nano(F))` and every
        /// `FLOOR_HEAD` offset against its `e_floor` slot.
        pub fn check_nano_map(&self) -> Result<(), String> {
            let f = u32::try_from(self.hn0.f).map_err(|_| format!("head F {}", self.hn0.f))?;
            let map = HeadMap::new(HeadShapes::nano(f)?)?;
            let sh = map.shapes;
            let lg = |i: HeadInput| i.log_size(&sh).map(|x| 1usize << x);
            need(Some(self.div.e.len()) == lg(HeadInput::CeE) && Some(self.div.d.len()) == lg(HeadInput::CeD), || "H1".into())?;
            need(self.targets.len() == 1 << sh.div.row_bits && vjp_len(&self.vjp, 1 << sh.div.row_bits), || "targets".into())?;
            for (i, (&arm, cs)) in HeadArm::CASTS.iter().zip(&sh.casts).enumerate() {
                let c = &self.casts[i];
                need(c.site == HEAD_CASTS[i], || format!("head cast {i}"))?;
                need(c.w.len() == 1 << cs.k() && c.grid.len() == 1 << cs.kb(), || format!("{} w or grid", c.site))?;
                need(c.e_floor.len() == 1 << cs.rbits && c.row_nz.len() == 1 << cs.rbits, || format!("{} floor", c.site))?;
                need(lg(HeadInput::CastW(arm)).is_none_or(|n| n == c.w.len()), || format!("{} mirror", c.site))?;
            }
            for (t, arm) in [(&self.hn1, HeadArm::Hn1), (&self.hn2, HeadArm::Hn2)] {
                let ok = t.legs.len() == 1
                    && Some(t.legs[0].n.len()) == lg(HeadInput::NormN(arm))
                    && Some(t.legs[0].e_in.len()) == lg(HeadInput::NormEIn(arm))
                    && Some(t.legs[0].row_nz.len()) == lg(HeadInput::NormRnz(arm));
                need(ok, || t.site.to_string())?;
            }
            let n0 = lg(HeadInput::NormN(HeadArm::Hn0));
            need(Some(self.hn0.x.len()) == n0 && Some(self.casts[2].w.len()) == n0, || "HN0".into())?;
            let g = map.groups.iter().find(|g| g.0 == HeadGroup::FloorHead).copied();
            let (_, base, cap) = g.ok_or_else(|| "no FLOOR_HEAD group".to_string())?;
            need(self.floor.len() == 1 << cap, || format!("FLOOR_HEAD of 2^{cap}"))?;
            for (arm, site) in [(HeadArm::H3, "H3"), (HeadArm::H4, "H4"), (HeadArm::H6, "H6")] {
                let off = map.col_offset(HeadSlot::Cast(arm, CastCol::EFloor)).and_then(|o| o.checked_sub(base));
                let mine = self.floor_at.iter().find(|x| x.0 == site).map(|x| x.1 as u64);
                need(off.is_some() && off == mine, || format!("{site} floor at {mine:?}, map {off:?}"))?;
            }
            Ok(())
        }
    }

    impl B3Trace {
        /// The layer and head checks on a Llama Nano 8M trace, the 57
        /// gradients and `PubST`; returns the layers whose `N4` and `N15`
        /// op fracs differ (the map's `LayerShapes` takes 1 for both).
        pub fn check_nano_maps(&self) -> Result<Vec<usize>, String> {
            need(self.dims == Dims::NANO, || format!("dims {:?}", self.dims))?;
            for l in &self.layers {
                l.check_nano_map()?;
            }
            self.head.check_nano_map()?;
            need(self.pub_st_nano().is_some() && self.grads.len() == 57, || "57 trainable tensors".into())?;
            for g in &self.grads {
                let ok = g.n.len() == g.rows * g.cols
                    && g.e_g.len() == g.n.len()
                    && g.scatter.as_ref().is_none_or(|(n, e)| n.len() == g.n.len() && e.len() == g.n.len())
                    && g.scatter.is_some() == (g.name == "embedding")
                    && g.scat_a.as_ref().map(|a| a.len()) == g.scatter.as_ref().map(|_| g.cols)
                    && g.ab.as_ref().is_some_and(|(a, b)| a.len() == g.rows && b.len() == g.cols);
                need(ok, || format!("gradient {}", g.name))?;
            }
            Ok(self.layers.iter().filter(|l| l.vjp4.op_frac != l.vjp15.op_frac).map(|l| l.layer).collect())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tv::bwd_e4m3_ref::{
        hn0_params, rne_shr, run_b3_backward_on_fwd_witness, run_b3_backward_traced, synth_fwd_witness, synth_fwd_witness_for, RecipeVer,
        RunOpts, Step, BLOCK,
    };

    const SEED: u64 = 0xB3_1B00_0001;
    const PIN_V26_MICRO_S1: &str = "ee6b7f377910e60dea651088b9d9ac0e5a8133afaae265e495a2eb38f1fbdc44";
    const PIN_V26_MICRO_S2: &str = "586e58a52e8e2a149e068fe2cfc14700c09887e81a8cdc6932d6bbf4db83200e";
    const PIN_V26_NANO_S1: &str = "9f399b53b58c41bfe98f1797923d8c44b9a0eea69a103b7bbbf38410a36556d4";

    fn checked() -> RunOpts {
        RunOpts { check: true, recipe: RecipeVer::V2_6, ..RunOpts::default() }
    }

    fn site<'t>(cs: &'t [CastTrace], name: &str) -> &'t CastTrace {
        cs.iter().find(|c| c.site == name).unwrap_or_else(|| panic!("no cast {name}"))
    }

    /// Every trace slice against the witness, the output and the engine's
    /// own cast list.
    fn check_trace(w: &FwdWitness, out: &B3Output, tr: &B3Trace) {
        let Dims { s, d, h, v, layers, .. } = w.dims;
        assert_eq!((tr.dims, tr.layers.len()), (w.dims, layers));
        let mut rows_of: BTreeMap<String, usize> = BTreeMap::new();
        for c in &out.casts {
            *rows_of.entry(c.site.clone()).or_default() += c.rows;
        }
        for lt in &tr.layers {
            let (l, lf) = (lt.layer, &w.layers[lt.layer]);
            assert_eq!(lt.casts.len(), CAST_SITES.len());
            for (c, &name) in lt.casts.iter().zip(&CAST_SITES) {
                assert_eq!(c.site, name);
                assert_eq!(c.w.len(), c.rows * c.k, "l{l} {name}");
                assert_eq!(c.grid.len(), c.rows * (c.k / c.tile), "l{l} {name}");
                assert_eq!(c.group.len(), c.rows, "l{l} {name}");
                assert_eq!(c.e_floor.len(), c.row_nz.len());
                assert_eq!(c.group.iter().max().map(|&g| g as usize + 1), Some(c.e_floor.len()), "l{l} {name}");
                assert_eq!(rows_of.get(&format!("l{l}.{name}")), Some(&c.rows), "l{l} {name}: rows the engine ran");
            }
            for &(name, at) in &lt.floor_at {
                let c = site(&lt.casts, name);
                assert_eq!(&lt.floor_l[at..at + c.e_floor.len()], &c.e_floor[..], "l{l} {name}");
            }
            assert_eq!(&lt.div.e[..], &lf.v_exp[..]);
            for r in 0..h * s {
                assert_eq!(lt.div.d[r], lt.div.e[r * s..(r + 1) * s].iter().sum::<u64>());
            }
            let names: Vec<&str> = lt.norms.iter().map(|g| g.site).collect();
            assert_eq!(names, NORM_SITES);
            for g in &lt.norms {
                for leg in &g.legs {
                    let meta = if leg.block_meta { leg.rows / g.block_rows } else { leg.rows };
                    assert_eq!(leg.n.len(), leg.rows * leg.cols, "l{l} {}", g.site);
                    assert_eq!((leg.e_in.len(), leg.row_nz.len()), (meta, meta), "l{l} {}", g.site);
                }
                let one_leg = STACKED.contains(&g.site);
                assert!(!one_leg || (g.legs.len() == 1 && g.legs[0].rows == h * s && g.block_rows == h * BLOCK));
                assert_eq!(g.e_blk.len(), s / BLOCK, "l{l} {}", g.site);
            }
            let n1b = &lt.norms[1].legs[0];
            assert!(n1b.block_meta && n1b.up.as_ref().is_some_and(|u| u[..] == lf.up[..]));
            assert!(lt.norms[3].legs[1].block_meta && lt.norms[10].legs[1].block_meta);
            assert_eq!((lt.n8.x.len(), lt.n8.q.len()), (h * s, h * s));
            assert!(lt.n8.x.iter().zip(lt.n8.q.iter()).all(|(&x, &q)| rne_shr(x, 24) as i64 == q));
            assert_eq!((lt.vjp4.op_frac, lt.vjp15.op_frac), (lt.op_fracs.normed, lt.op_fracs.n1));
            assert_eq!((&lt.vjp4.u[..], &lt.vjp15.u[..]), (&lf.u_mlp[..], &lf.u_attn[..]), "the VJPs read the forward u");
            for t in [&lt.vjp4, &lt.vjp15] {
                for r in 0..s {
                    let sh_d = d.trailing_zeros() + t.op_frac as u32;
                    assert_eq!(rne_shr(t.dot[r], sh_d) as i64, t.d1[r]);
                    assert_eq!(rne_shr(t.u[r] as i128 * t.d1[r] as i128, t.op_frac as u32) as i64, t.coef2[r]);
                }
            }
        }
        let hd = &tr.head;
        let keep = row_mask(&w.loss_mask);
        for r in 0..s {
            let row = &hd.e()[r * v..(r + 1) * v];
            if keep[r] {
                assert_eq!(row, &w.ce_exp[r * v..(r + 1) * v]);
                assert_eq!((hd.d()[r], hd.targets[r]), (row.iter().sum::<u64>(), w.tokens[r + 1]));
            } else {
                assert!(row.iter().enumerate().all(|(c, &x)| x == u64::from(c == 0)) && hd.d()[r] == 1 && hd.targets[r] == 0);
            }
        }
        let names: Vec<&str> = hd.casts.iter().map(|c| c.site).collect();
        assert_eq!(names, HEAD_CASTS);
        for c in &hd.casts {
            assert_eq!(rows_of.get(c.site), Some(&c.rows), "{}", c.site);
        }
        let (sh0, opf, _) = hn0_params(w.final_frac).unwrap();
        let h4 = site(&hd.casts, "H4");
        assert_eq!(hd.hn0.x.len(), s * d);
        assert!(hd.hn0.x.iter().zip(h4.w.iter()).all(|(&x, &q)| rne_shr(x as i128, sh0) as i64 == q), "H4 reads HN0");
        assert_eq!((hd.vjp.op_frac, &hd.vjp.u[..]), (opf, &w.u_fin[..]));
        assert_eq!(hd.w6().len(), d * s);
        for &(name, at) in &hd.floor_at {
            let c = site(&hd.casts, name);
            assert_eq!(&hd.floor[at..at + c.e_floor.len()], &c.e_floor[..], "{name}");
        }
        let trainable: Vec<&GradTensor> = out.tensors.iter().filter(|t| !matches!(t.kind, EgKind::Frozen { .. })).collect();
        assert_eq!(tr.grads.len(), trainable.len());
        for (g, t) in tr.grads.iter().zip(&trainable) {
            assert_eq!((&g.name, &g.n[..], &g.e_g[..]), (&t.name, &t.n[..], &t.e_g[..]));
            match (&g.scatter, &t.leg_b) {
                (Some((n, e)), Some(b)) => assert!(n[..] == b.n[..] && e[..] == b.e_g[..] && g.name == "embedding"),
                (None, None) => {}
                _ => panic!("{}: the scatter leg moved", g.name),
            }
            match &g.ab {
                Some((a, b)) => {
                    let eg = EgKind::Outer { a: a.to_vec(), b: b.to_vec() }.eval();
                    assert_eq!(&eg[..], &g.e_g[..], "{}: e_G from the floor rows", g.name);
                }
                None => assert!(g.name.contains("norm"), "{}: a GEMM wgrad keeps its floor rows", g.name),
            }
            if let (Some(sa), Some((_, se))) = (&g.scat_a, &g.scatter) {
                assert_eq!(&EgKind::Scatter { a: sa.to_vec(), rows: g.rows }.eval()[..], &se[..], "scatter e_G");
            }
        }
        assert_eq!(tr.pub_st, out.pub_st);
        let dbg = format!("{tr:?}");
        assert!(dbg.len() < 4096 && dbg.starts_with("B3Trace"), "Debug prints lengths only");
    }

    #[test]
    fn micro_traced_output_is_bit_identical_and_the_trace_is_whole() {
        for (step, pin) in [(Step::One, PIN_V26_MICRO_S1), (Step::Two, PIN_V26_MICRO_S2)] {
            let w = synth_fwd_witness_for(Dims::MICRO, SEED, step, RecipeVer::V2_6).unwrap();
            for opts in [checked(), RunOpts::default()] {
                let plain = run_b3_backward_on_fwd_witness(&w, opts).unwrap();
                let (out, tr) = run_b3_backward_traced(&w, opts).unwrap();
                assert_eq!(out, plain, "{step:?}: the trace changes no output");
                assert_eq!(out.digest, pin, "{step:?}");
                check_trace(&w, &out, &tr);
                assert_eq!(tr.pub_st_nano(), None);
            }
        }
    }

    #[test]
    fn nano_8m_traced_output_is_bit_identical_with_map_parity() {
        let w = synth_fwd_witness_for(Dims::NANO, SEED, Step::One, RecipeVer::V2_6).unwrap();
        let opts = RunOpts::default();
        let plain = run_b3_backward_on_fwd_witness(&w, opts).unwrap();
        let (out, tr) = run_b3_backward_traced(&w, opts).unwrap();
        assert_eq!(out, plain, "the trace changes no output");
        assert_eq!(out.digest, PIN_V26_NANO_S1);
        check_trace(&w, &out, &tr);
        assert_eq!(tr.pub_st_nano().map(|a| a.to_vec()), Some(out.pub_st.clone()));
        let layer_cells: Vec<usize> = tr.layers.iter().map(|l| l.casts.iter().map(|c| c.w.len()).sum()).collect();
        println!("B3 trace Nano: {} layers, cast cells per layer {layer_cells:?}", tr.layers.len());
        println!("B3 trace Nano: H6 grid per row {}", if tr.head.h6_grid_rows().is_some() { "holds" } else { "fails" });
        #[cfg(feature = "field_k3")]
        {
            let split = tr.check_nano_maps().unwrap();
            println!("B3 trace Nano: map parity PASS, layers with N4 op frac != N15 op frac: {split:?}");
        }
    }

    #[test]
    fn traced_refuses_v2_2_and_keeps_the_plain_refusals() {
        let w = synth_fwd_witness_for(Dims::MICRO, SEED, Step::One, RecipeVer::V2_6).unwrap();
        let v22 = RunOpts { recipe: RecipeVer::V2_2, ..RunOpts::default() };
        assert!(matches!(run_b3_backward_traced(&w, v22), Err(B3Error::Shape("trace: v2.6 only"))));
        let gains = synth_fwd_witness(Dims::MICRO, SEED, Step::Two).unwrap();
        let (a, b) = (run_b3_backward_on_fwd_witness(&gains, RunOpts::default()), run_b3_backward_traced(&gains, RunOpts::default()));
        assert!(a.is_err());
        assert_eq!(a.err(), b.err(), "the same refusal");
        let mut bad = w.clone();
        bad.layers[0].u_attn[3] = 0;
        let (a, b) = (run_b3_backward_on_fwd_witness(&bad, RunOpts::default()), run_b3_backward_traced(&bad, RunOpts::default()));
        assert!(a.is_err());
        assert_eq!(a.err(), b.err());
    }

    #[test]
    fn floor_blocks_pack_largest_first_then_in_site_order() {
        let (a, b, c) = (vec![1i32; 256], vec![2i32; 1024], vec![3i32; 64]);
        let (out, at) = pack_floor(&[("x", &a[..]), ("y", &b[..]), ("z", &c[..])]).unwrap();
        assert_eq!(at, vec![("x", 1024), ("y", 0), ("z", 1280)]);
        assert!(out[..1024].iter().all(|&x| x == 2) && out[1024..1280].iter().all(|&x| x == 1));
        assert!(out[1280..1344].iter().all(|&x| x == 3) && out[1344..].iter().all(|&x| x == 0));
        let big = vec![0i32; 1 << FLOOR_LOG];
        assert!(pack_floor(&[("a", &big[..]), ("b", &c[..])]).is_err(), "past 2^13 cells");
        assert!(pack_floor(&[("a", &[0i32; 3][..])]).is_err(), "not a power of 2");
    }

    #[test]
    fn stacked_legs_take_rows_block_then_head_then_row() {
        let leg = |hh: i128| LegTrace {
            params: LegParams::L2,
            rows: 4,
            cols: 2,
            block_meta: false,
            n: SecretVec::new((0..8).map(|i| 100 * hh + i).collect()),
            e_in: SecretVec::new((0..4).map(|t| 10 * hh as i32 + t).collect()),
            row_nz: SecretVec::new(vec![1; 4]),
            up: None,
        };
        let mut g = NormTrace {
            site: "N7",
            w_q: 23,
            block_rows: 2,
            legs: vec![leg(0), leg(1)],
            e_blk: SecretVec::new(vec![0, 0]),
            blk_nz: SecretVec::new(vec![1, 1]),
        };
        stack_legs(&mut g).unwrap();
        assert_eq!((g.legs.len(), g.block_rows, g.legs[0].rows), (1, 4, 8));
        assert_eq!(&g.legs[0].e_in[..], &[0, 1, 10, 11, 2, 3, 12, 13]);
        assert_eq!(&g.legs[0].n[..4], &[0, 1, 2, 3]);
        assert_eq!(&g.legs[0].n[4..8], &[100, 101, 102, 103]);
        let mut b = leg(0);
        b.e_in = SecretVec::new(vec![5, 5, 7, 7]);
        to_block_meta(&mut b, 2).unwrap();
        assert_eq!((&b.e_in[..], b.block_meta), (&[5, 7][..], true));
        let mut c = leg(0);
        assert!(to_block_meta(&mut c, 2).is_err(), "e_in varies inside a block");
    }
}
