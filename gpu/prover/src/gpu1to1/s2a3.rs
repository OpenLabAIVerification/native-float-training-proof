//! GPU twin of the LogUp* wide-exp witness (spec v1.2.3 1.8, 9.7; v1.2.4
//! 9.7 R-a domain).
//!
//! Per head: the row max `smax`, the committed index split
//! `u = lo + 2^LB hi`, the `att` column, the block stacks `lo, hi, att, 0`
//! and the row denominators `D` (1.8.1, 9.7 R-d, R-e); the block split
//! `v_b = sum_x W_b(x) e(x)` of the dense exp claim (1.8.2 E1); and the
//! pushforwards `Y_lo`, `Y_hi` (1.8.3 X3) by a radix sort on the index and a
//! reduce by key.
//!
//! Not wired into the proof. Flag `ZKML_S2_A3`, off by default. The host
//! reference `zkml_reduction::cast_exact_ref::exp` is the oracle and the
//! fallback (R-9). Each entry runs on K2's non-blocking compute stream
//! (R-1), sizes its buffers from public parameters at setup (R-3, R-4), has
//! a census key (R-7) and leaves canonical outputs (R-6). Copies use the K2
//! stream forms through the pinned ring (R-12 (c), (d)); a twin call makes
//! no allocation and no host read, and its error bits stay on the device
//! until the caller reads them at a batch boundary (R-2).

use crate::gpu1to1::core::{DevErr, DevResult, TwinProbe};
use crate::gpu1to1::k2::{Class, DevBuf, Stream};
use crate::gpu1to1::s2a3_ffi as ffi;
use std::ffi::c_void;
use std::sync::OnceLock;
use zkml_reduction::cast_exact_ref::exp as r;

pub const KEY_WITNESS: &str = "sub.s2.a3.exp_witness";
pub const KEY_SPLIT: &str = "sub.s2.a3.exp_split";
pub const KEY_PUSH: &str = "sub.s2.a3.exp_push";
pub const KEYS: &[&str] = &[KEY_WITNESS, KEY_SPLIT, KEY_PUSH];

pub const FLAG: &str = "ZKML_S2_A3";
/// Largest `ns` on the device; above it the host reference runs.
pub const NS_MAX: u32 = 15;
pub const LB_MAX: u32 = 25;
/// `CAUSAL_BLOCK_DEPTH` (9.2 row 11).
pub const DEPTH: u32 = 3;
const MAXB: usize = 8;

/// Device error bits (one word per batch), as in `cuda/1to1/s2a3_exp.cu`.
pub const E_NONCANON: u32 = 1;
pub const E_RANGE: u32 = 2;
pub const E_SPAN: u32 = 4;
pub const E_NOATT: u32 = 8;
pub const E_DENOM: u32 = 16;
pub const E_INDEX: u32 = 32;
pub const E_POINT: u32 = 64;

/// One causal block: rows `[row_lo, row_lo + 2^nr)`, cols `[0, 2^nc)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Blk {
    pub nr: u32,
    pub nc: u32,
    pub row_lo: u32,
}

impl Blk {
    pub fn n(self) -> u32 {
        self.nr + self.nc
    }
    pub fn cells(self) -> usize {
        1usize << self.n()
    }
}

/// The cover of 9.7 R-a (v1.2.4 rule): `d = min(DEPTH, ns - 1)`,
/// `base = ns - d`, block 0 `(base, base, 0)`, block `k` `(base + k - 1,
/// base + k, 2^(base + k - 1))`. `None` at `ns = 0` or a failed assert.
pub fn cover(ns: u32) -> Option<Vec<Blk>> {
    if ns == 0 || ns > 31 {
        return None;
    }
    let d = DEPTH.min(ns - 1);
    let base = ns - d;
    let mut v = vec![Blk { nr: base, nc: base, row_lo: 0 }];
    for k in 1..=d {
        v.push(Blk { nr: base + k - 1, nc: base + k, row_lo: 1 << (base + k - 1) });
    }
    cover_ok(ns, &v).then_some(v)
}

/// The 9.7 R-a cover asserts plus the causal one (`row_lo + 2^nr <= 2^nc`).
pub fn cover_ok(ns: u32, v: &[Blk]) -> bool {
    let mut next = 0u64;
    for b in v {
        let ok = b.nr <= ns
            && b.nc <= ns
            && u64::from(b.row_lo) == next
            && b.row_lo % (1 << b.nr) == 0
            && u64::from(b.row_lo) + (1u64 << b.nr) <= 1u64 << b.nc;
        if !ok {
            return false;
        }
        next += 1u64 << b.nr;
    }
    !v.is_empty() && next == 1u64 << ns
}

/// Public parameters of one layer's exp twin.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shape {
    pub ns: u32,
    pub heads: u32,
    pub lb: u32,
    pub hb: u32,
    pub span: u32,
    pub blocks: Vec<Blk>,
}

impl Shape {
    /// Refuses unless `HB = span + 1 - LB` (R-h) and the device limits hold.
    pub fn new(ns: u32, heads: u32, lb: u32, hb: u32, span: u32) -> DevResult<Shape> {
        let blocks = cover(ns).ok_or(DevErr::Shape("s2a3: no cover at this ns"))?;
        let ok = (1..=NS_MAX).contains(&ns)
            && heads >= 1
            && (1..=LB_MAX).contains(&lb)
            && (1..=31).contains(&hb)
            && span >= 1
            && lb + hb == span + 1
            && blocks.len() <= MAXB;
        if !ok {
            return Err(DevErr::Shape("s2a3: shape outside the device limits"));
        }
        let sh = Shape { ns, heads, lb, hb, span, blocks };
        if sh.n_elems() >= 1 << 31 {
            return Err(DevErr::Shape("s2a3: block elements >= 2^31"));
        }
        Ok(sh)
    }

    /// From D1's shape record (`lb`, `hb`, `span` of 1.8), `ns` and `H`.
    pub fn of(rs: &r::ExpShape, ns: u32, heads: u32) -> DevResult<Shape> {
        Shape::new(ns, heads, rs.lb, rs.hb, rs.span)
    }

    pub fn s(&self) -> usize {
        1 << self.ns
    }
    /// `hb` of 9.7 R-e: `ceil(log2 H)`.
    pub fn head_bits(&self) -> u32 {
        self.heads.next_power_of_two().trailing_zeros()
    }
    pub fn n_elems(&self) -> usize {
        self.blocks.iter().map(|b| b.cells()).sum()
    }
    pub fn n_stack(&self) -> usize {
        4 * self.n_elems()
    }
    /// Point words: per block `rho_b` (`n_b` E), `beta_lo_b`, `beta_hi_b`.
    pub fn n_pts(&self) -> usize {
        self.blocks.iter().map(|b| 2 * b.n() as usize + 4).sum()
    }
    pub fn smax_len(&self) -> usize {
        self.s() << self.head_bits()
    }
    pub fn denom_len(&self) -> usize {
        self.s() * self.heads as usize
    }
    fn desc(&self) -> Vec<u32> {
        self.blocks.iter().flat_map(|b| [b.nr, b.nc, b.row_lo]).collect()
    }
}

/// R-3: the device bytes of the workspace less the cub temp term, a pure
/// function of the shape.
pub fn fixed_bytes(sh: &Shape) -> usize {
    let n = sh.n_elems();
    let w64 = (1 << sh.lb)
        + sh.s() * sh.s()
        + sh.n_stack()
        + sh.smax_len()
        + sh.denom_len()
        + sh.n_pts()
        + 4 * sh.ns as usize
        + 8 * n
        + 2 * (1 << sh.lb)
        + 2 * (1 << sh.hb)
        + 2 * sh.blocks.len();
    8 * w64 + 4 * (4 * n + 3)
}

/// The cub temp bytes of a push or split over the shape (setup query; it
/// depends on the shape and the device's tuning policy only).
pub fn temp_bytes(sh: &Shape) -> DevResult<usize> {
    let mut out = 0usize;
    let n = i64::try_from(sh.n_elems()).map_err(|_| DevErr::Shape("s2a3: n"))?;
    // SAFETY: `out` is a valid out pointer; the query enqueues nothing.
    rc_ok(unsafe { ffi::zkml_1to1_s2a3_temp_bytes(n, sh.lb, sh.hb, &mut out) }, "s2a3::temp_bytes")?;
    Ok(out.max(1))
}

/// R-3 / R-10: every device byte of one layer's workspace.
pub fn workspace_bytes(sh: &Shape) -> DevResult<usize> {
    Ok(fixed_bytes(sh) + temp_bytes(sh)?)
}

// ---------------------------------------------------------------------------
// Flag and test knobs.
// ---------------------------------------------------------------------------

#[cfg(test)]
pub(crate) mod test_flag {
    use std::cell::Cell;
    thread_local! { static ON: Cell<Option<bool>> = const { Cell::new(None) }; }
    pub(crate) fn set(v: Option<bool>) {
        ON.with(|c| c.set(v));
    }
    pub(crate) fn get() -> Option<bool> {
        ON.with(|c| c.get())
    }
}

/// Is the A3 twin on? `ZKML_S2_A3`, read once; off by default.
pub fn on() -> bool {
    #[cfg(test)]
    if let Some(v) = test_flag::get() {
        return v;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| zkml_reduction::runtime::flag(FLAG))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(all(test, feature = "gk_test")), allow(dead_code))]
pub(crate) enum Stage {
    Alloc,
    Launch,
    Check,
    Download,
}

#[cfg(all(test, feature = "gk_test"))]
pub(crate) mod fault {
    use super::Stage;
    use std::cell::Cell;
    thread_local! { static AT: Cell<Option<Stage>> = const { Cell::new(None) }; }
    pub(crate) fn set(s: Option<Stage>) {
        AT.with(|c| c.set(s));
    }
    pub(crate) fn hit(s: Stage) -> bool {
        AT.with(|c| c.get() == Some(s))
    }
}

fn forced(_s: Stage) -> DevResult<()> {
    #[cfg(all(test, feature = "gk_test"))]
    if fault::hit(_s) {
        return Err(DevErr::Cuda { rc: -99, at: "s2a3: forced fault" });
    }
    Ok(())
}

fn rc_ok(rc: i32, at: &'static str) -> DevResult<()> {
    if rc != 0 {
        let _ = ffi::clear_error();
        return Err(DevErr::Cuda { rc, at });
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The twin stream (R-1).
// ---------------------------------------------------------------------------

/// K2's non-blocking compute stream, never the legacy stream 0.
#[derive(Clone, Copy, Debug)]
pub struct TwinStream(Stream);

impl TwinStream {
    /// K2's compute stream; an error if K2 fell back to stream 0.
    pub fn compute() -> DevResult<TwinStream> {
        let s = Stream::compute();
        if s.is_main() { Err(DevErr::Cuda { rc: -10, at: "s2a3::TwinStream::compute" }) } else { Ok(TwinStream(s)) }
    }

    pub fn k2(self) -> Stream {
        self.0
    }

    pub fn raw(self) -> *mut c_void {
        self.0.raw()
    }

    /// A boundary sync (setup and checks only, never inside a capture).
    pub fn sync(self) -> DevResult<()> {
        // SAFETY: a non-blocking stream handle.
        rc_ok(unsafe { ffi::zkml_1to1_s2a3_sync(self.raw()) }, "s2a3::TwinStream::sync")
    }
}

fn fill<T: crate::gpu1to1::core::DevElem>(b: &mut DevBuf<T>, byte: u8, st: TwinStream) -> DevResult<()> {
    let n = b.len() * T::BYTES;
    // SAFETY: the buffer holds `n` bytes.
    rc_ok(unsafe { ffi::zkml_1to1_s2a3_fill(b.ptr_mut() as *mut c_void, byte as i32, n, st.raw()) }, "s2a3::fill")
}

/// E elements as u64 pairs, `c0` first.
pub type E2w = [u64; 2];

fn pairs(v: &[u64]) -> Vec<E2w> {
    v.chunks_exact(2).map(|c| [c[0], c[1]]).collect()
}

// ---------------------------------------------------------------------------
// The workspace.
// ---------------------------------------------------------------------------

/// One layer's exp workspace (`Class::Work`, the table `Class::Persist`),
/// made once at setup (R-3). Heads run one at a time; `smax`, `D`, `Y_lo`
/// and `Y_hi` are the layer's.
pub struct ExpWork {
    pub shape: Shape,
    temp_len: usize,
    tab: DevBuf<u64>,
    scores: DevBuf<u64>,
    stacks: DevBuf<u64>,
    smax: DevBuf<u64>,
    denoms: DevBuf<u64>,
    pts: DevBuf<u64>,
    re: DevBuf<u64>,
    keys: DevBuf<u32>,
    vals: DevBuf<u64>,
    nruns: DevBuf<u32>,
    temp: DevBuf<u8>,
    y_lo: DevBuf<u64>,
    y_hi: DevBuf<u64>,
    parts: DevBuf<u64>,
    err: DevBuf<u32>,
}

/// One head's witness on the host: the stack of each block in cover order
/// (`lo ++ hi ++ att ++ 0`), and the head's `smax` (field) and `D` rows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeadOut {
    pub stacks: Vec<Vec<u64>>,
    pub smax: Vec<u64>,
    pub denoms: Vec<u64>,
}

/// The layer outputs: the `smax` column (`S 2^hb`), `D` (`S H`), dense
/// `Y_lo` (`2^LB` E) and `Y_hi` (`2^HB` E).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerOut {
    pub smax: Vec<u64>,
    pub denoms: Vec<u64>,
    pub y_lo: Vec<E2w>,
    pub y_hi: Vec<E2w>,
}

impl ExpWork {
    /// Setup allocation of `workspace_bytes(sh)` bytes.
    pub fn alloc(sh: &Shape) -> DevResult<ExpWork> {
        forced(Stage::Alloc)?;
        let temp_len = temp_bytes(sh)?;
        let (w, p, n) = (Class::Work, Class::Persist, sh.n_elems());
        Ok(ExpWork {
            shape: sh.clone(),
            temp_len,
            tab: DevBuf::alloc(1 << sh.lb, p)?,
            scores: DevBuf::alloc(sh.s() * sh.s(), w)?,
            stacks: DevBuf::alloc(sh.n_stack(), w)?,
            smax: DevBuf::alloc(sh.smax_len(), w)?,
            denoms: DevBuf::alloc(sh.denom_len(), w)?,
            pts: DevBuf::alloc(sh.n_pts(), w)?,
            re: DevBuf::alloc(4 * sh.ns as usize, w)?,
            keys: DevBuf::alloc(4 * n, w)?,
            vals: DevBuf::alloc(8 * n, w)?,
            nruns: DevBuf::alloc(2, w)?,
            temp: DevBuf::alloc(temp_len, w)?,
            y_lo: DevBuf::alloc(2 << sh.lb, w)?,
            y_hi: DevBuf::alloc(2 << sh.hb, w)?,
            parts: DevBuf::alloc(2 * sh.blocks.len(), w)?,
            err: DevBuf::alloc(1, w)?,
        })
    }

    /// Device bytes held, equal to `workspace_bytes(shape)`.
    pub fn held_bytes(&self) -> usize {
        let w64 = self.tab.len()
            + self.scores.len()
            + self.stacks.len()
            + self.smax.len()
            + self.denoms.len()
            + self.pts.len()
            + self.re.len()
            + self.vals.len()
            + self.y_lo.len()
            + self.y_hi.len()
            + self.parts.len();
        8 * w64 + 4 * (self.keys.len() + self.nruns.len() + self.err.len()) + self.temp.len()
    }

    /// Copies `TabExp` (`2^LB` entries) through the ring on `st`.
    pub fn load_table(&mut self, tab: &[u64], st: TwinStream) -> DevResult<()> {
        if tab.len() != self.tab.len() {
            return Err(DevErr::Shape("s2a3: table length"));
        }
        self.tab.write_on(tab, st.k2())
    }

    /// Zeroes the error word and the layer outputs: the start of a layer.
    pub fn begin_layer(&mut self, st: TwinStream) -> DevResult<()> {
        fill(&mut self.err, 0, st)?;
        fill(&mut self.smax, 0, st)?;
        fill(&mut self.denoms, 0, st)?;
        fill(&mut self.y_lo, 0, st)?;
        fill(&mut self.y_hi, 0, st)
    }

    /// Copies one head's `S x S` canonical scores (index `i S + j`).
    pub fn load_scores(&mut self, scores: &[u64], st: TwinStream) -> DevResult<()> {
        if scores.len() != self.scores.len() {
            return Err(DevErr::Shape("s2a3: scores length"));
        }
        self.scores.write_on(scores, st.k2())
    }

    /// Enqueues the witness of head `h` from the loaded scores.
    pub fn witness(&mut self, h: u32, st: TwinStream) -> DevResult<()> {
        forced(Stage::Launch)?;
        let sh = &self.shape;
        let d = sh.desc();
        // SAFETY: every buffer has the length the entry expects (`alloc`).
        let rc = unsafe {
            ffi::zkml_1to1_s2a3_witness(
                sh.ns,
                d.as_ptr(),
                sh.blocks.len() as u32,
                sh.lb,
                sh.hb,
                sh.span,
                sh.heads,
                h,
                self.tab.ptr(),
                self.scores.ptr(),
                self.stacks.ptr_mut(),
                self.smax.ptr_mut(),
                self.denoms.ptr_mut(),
                self.err.ptr_mut() as *mut u32,
                st.raw(),
            )
        };
        rc_ok(rc, "s2a3::witness")
    }

    /// Copies `r_e` (`2 ns` E, key bits then query bits).
    pub fn load_re(&mut self, re: &[E2w], st: TwinStream) -> DevResult<()> {
        let w: Vec<u64> = re.iter().flatten().copied().collect();
        if w.len() != self.re.len() {
            return Err(DevErr::Shape("s2a3: r_e length"));
        }
        self.re.write_on(&w, st.k2())
    }

    /// Enqueues the block split of the current head's stacks at `r_e`.
    pub fn split(&mut self, st: TwinStream) -> DevResult<()> {
        forced(Stage::Launch)?;
        let sh = &self.shape;
        let d = sh.desc();
        // SAFETY: as `witness`; `vals` holds `n_elems` E.
        let rc = unsafe {
            ffi::zkml_1to1_s2a3_split(
                sh.ns,
                d.as_ptr(),
                sh.blocks.len() as u32,
                sh.lb,
                sh.hb,
                self.tab.ptr(),
                self.stacks.ptr(),
                self.re.ptr(),
                self.vals.ptr_mut(),
                self.temp.ptr_mut() as *mut c_void,
                self.temp_len,
                self.parts.ptr_mut(),
                self.err.ptr_mut() as *mut u32,
                st.raw(),
            )
        };
        rc_ok(rc, "s2a3::split")
    }

    /// Copies the points: per block `rho_b`, `beta_lo_b`, `beta_hi_b`.
    pub fn load_points(&mut self, rho: &[Vec<E2w>], beta: &[(E2w, E2w)], st: TwinStream) -> DevResult<()> {
        let sh = &self.shape;
        if rho.len() != sh.blocks.len() || beta.len() != sh.blocks.len() {
            return Err(DevErr::Shape("s2a3: one point per block"));
        }
        let mut w = Vec::with_capacity(sh.n_pts());
        for (k, b) in sh.blocks.iter().enumerate() {
            if rho[k].len() != b.n() as usize {
                return Err(DevErr::Shape("s2a3: rho_b length"));
            }
            w.extend(rho[k].iter().flatten());
            w.extend(beta[k].0);
            w.extend(beta[k].1);
        }
        self.pts.write_on(&w, st.k2())
    }

    /// Enqueues the pushforwards of the current head into `Y_lo`, `Y_hi`.
    pub fn push(&mut self, st: TwinStream) -> DevResult<()> {
        forced(Stage::Launch)?;
        let sh = &self.shape;
        let d = sh.desc();
        let n = sh.n_elems();
        let (k, v) = (self.keys.ptr_mut() as *mut u32, self.vals.ptr_mut());
        // SAFETY: `keys` holds 4 n u32 and `vals` 4 n E, split into 4 parts.
        let rc = unsafe {
            ffi::zkml_1to1_s2a3_push(
                sh.ns,
                d.as_ptr(),
                sh.blocks.len() as u32,
                sh.lb,
                sh.hb,
                self.stacks.ptr(),
                self.pts.ptr(),
                k,
                v,
                k.add(n),
                v.add(2 * n),
                k.add(2 * n),
                v.add(4 * n),
                k.add(3 * n),
                v.add(6 * n),
                self.nruns.ptr_mut() as *mut i32,
                self.temp.ptr_mut() as *mut c_void,
                self.temp_len,
                self.y_lo.ptr_mut(),
                self.y_hi.ptr_mut(),
                self.err.ptr_mut() as *mut u32,
                st.raw(),
            )
        };
        rc_ok(rc, "s2a3::push")
    }

    /// The OR of the error bits since `begin_layer` (a boundary read).
    pub fn err_word(&self, st: TwinStream) -> DevResult<u32> {
        forced(Stage::Check)?;
        Ok(self.err.download_on(st.k2())?.first().copied().unwrap_or(u32::MAX))
    }

    /// The current head's stacks and its rows of `smax` and `D`.
    pub fn head_out(&self, h: u32, st: TwinStream) -> DevResult<HeadOut> {
        forced(Stage::Download)?;
        let sh = &self.shape;
        let all = self.stacks.download_on(st.k2())?;
        let mut stacks = Vec::with_capacity(sh.blocks.len());
        let mut o = 0;
        for b in &sh.blocks {
            stacks.push(all[o..o + 4 * b.cells()].to_vec());
            o += 4 * b.cells();
        }
        let (s, h) = (sh.s(), h as usize);
        let smax = self.smax.download_on(st.k2())?;
        let denoms = self.denoms.download_on(st.k2())?;
        Ok(HeadOut { stacks, smax: smax[s * h..s * (h + 1)].to_vec(), denoms: denoms[s * h..s * (h + 1)].to_vec() })
    }

    /// The block parts `v_b` of the last split, in cover order.
    pub fn parts(&self, st: TwinStream) -> DevResult<Vec<E2w>> {
        forced(Stage::Download)?;
        Ok(pairs(&self.parts.download_on(st.k2())?))
    }

    pub fn layer_out(&self, st: TwinStream) -> DevResult<LayerOut> {
        forced(Stage::Download)?;
        let s = st.k2();
        Ok(LayerOut {
            smax: self.smax.download_on(s)?,
            denoms: self.denoms.download_on(s)?,
            y_lo: pairs(&self.y_lo.download_on(s)?),
            y_hi: pairs(&self.y_hi.download_on(s)?),
        })
    }
}

// ---------------------------------------------------------------------------
// Hooks: flag, census probe, host fallback (R-7, R-9).
// ---------------------------------------------------------------------------

/// Canonical scores of one head by the centred map (1.5).
pub fn field_scores(scores: &[i64]) -> Vec<u64> {
    let p = zkml_reduction::cast_exact_ref::P;
    scores.iter().map(|&v| if v >= 0 { v as u64 % p } else { p - (v.unsigned_abs() % p) }).collect()
}

/// Runs `f` with the error word: `Err(bits)` when the device refused.
fn checked<T>(ws: &ExpWork, st: TwinStream, f: impl FnOnce() -> DevResult<T>) -> DevResult<Result<T, u32>> {
    let e = ws.err_word(st)?;
    if e != 0 {
        return Ok(Err(e));
    }
    Ok(Ok(f()?))
}

/// The witness of head `h` on the device. `None`: flag off or a device
/// error (the caller runs [`host_head`]). `Some(Err(bits))`: the device
/// refused the head; the batch is this one head.
pub fn hook_witness(ws: &mut ExpWork, h: u32, scores: &[u64]) -> Option<Result<HeadOut, u32>> {
    if !on() {
        return None;
    }
    let mut pr = TwinProbe::new("sub.s2.a3.exp_witness");
    crate::profile::timed("sub.s2.a3.exp_witness", || {
        pr.try_dev(|| {
            let st = TwinStream::compute()?;
            fill(&mut ws.err, 0, st)?;
            ws.load_scores(scores, st)?;
            ws.witness(h, st)?;
            checked(ws, st, || ws.head_out(h, st))
        })
    })
}

/// The block split of the current head at `r_e` on the device.
pub fn hook_split(ws: &mut ExpWork, re: &[E2w]) -> Option<Result<Vec<E2w>, u32>> {
    if !on() {
        return None;
    }
    let mut pr = TwinProbe::new("sub.s2.a3.exp_split");
    crate::profile::timed("sub.s2.a3.exp_split", || {
        pr.try_dev(|| {
            let st = TwinStream::compute()?;
            fill(&mut ws.err, 0, st)?;
            ws.load_re(re, st)?;
            ws.split(st)?;
            checked(ws, st, || ws.parts(st))
        })
    })
}

/// Adds the current head's pushforwards into the layer's `Y_lo`, `Y_hi`.
pub fn hook_push(ws: &mut ExpWork, rho: &[Vec<E2w>], beta: &[(E2w, E2w)]) -> Option<Result<(), u32>> {
    if !on() {
        return None;
    }
    let mut pr = TwinProbe::new("sub.s2.a3.exp_push");
    crate::profile::timed("sub.s2.a3.exp_push", || {
        pr.try_dev(|| {
            let st = TwinStream::compute()?;
            fill(&mut ws.err, 0, st)?;
            ws.load_points(rho, beta, st)?;
            ws.push(st)?;
            checked(ws, st, || Ok(()))
        })
    })
}

/// The host reference head (the fallback of R-9), in the twin's shapes.
pub fn host_head(rs: &r::ExpShape, tab: &r::TabExp, ns: u32, scores: &[i64]) -> Result<(r::HeadWitness, HeadOut), r::ExpRefuse> {
    let hw = r::build_head(rs, tab, ns as usize, scores)?;
    let smax = r::smax_column(std::slice::from_ref(&hw));
    let stacks = hw.blocks.iter().map(r::block_stack).collect();
    let denoms = hw.blocks.iter().flat_map(|b| b.denom.iter().copied()).collect();
    Ok((hw, HeadOut { stacks, smax, denoms }))
}

/// One head's witness: the device when the flag is on, else the host.
pub fn head(ws: Option<&mut ExpWork>, h: u32, rs: &r::ExpShape, tab: &r::TabExp, ns: u32, scores: &[i64]) -> Option<HeadOut> {
    crate::profile::timed("exp.committed", || {
        let dev = ws.and_then(|w| hook_witness(w, h, &field_scores(scores)));
        match dev {
            Some(Ok(o)) => Some(o),
            Some(Err(_)) => None,
            None => host_head(rs, tab, ns, scores).ok().map(|(_, o)| o),
        }
    })
}

// ---------------------------------------------------------------------------
// Graph capture of the twin entries (R-11, tests only).
// ---------------------------------------------------------------------------

#[cfg(test)]
pub(crate) mod capture {
    use super::{ExpWork, TwinStream, ffi, fill, rc_ok};
    use crate::gpu1to1::core::DevResult;
    use crate::gpu1to1::k2::Stream;
    use std::ffi::c_void;

    /// A non-blocking stream of the test's own, so a voided capture cannot
    /// leave the shared compute stream in capture mode.
    pub(crate) struct OwnStream(TwinStream);

    impl OwnStream {
        pub(crate) fn new() -> DevResult<OwnStream> {
            let mut s: *mut c_void = std::ptr::null_mut();
            // SAFETY: `s` is a valid out pointer.
            rc_ok(unsafe { ffi::zkml_1to1_s2a3_stream_create(&mut s) }, "s2a3::capture::OwnStream")?;
            Ok(OwnStream(TwinStream(Stream::from_raw_usize(s as usize))))
        }

        pub(crate) fn st(&self) -> TwinStream {
            self.0
        }
    }

    impl Drop for OwnStream {
        fn drop(&mut self) {
            let _ = self.0.sync();
            // SAFETY: a stream from `new`, used by nothing after this.
            let _ = unsafe { ffi::zkml_1to1_s2a3_stream_destroy(self.0.raw()) };
            let _ = ffi::clear_error();
        }
    }

    pub(crate) struct Graph {
        exec: usize,
        pub(crate) nodes: usize,
    }

    impl Graph {
        pub(crate) fn launch(&self, st: TwinStream) -> DevResult<()> {
            // SAFETY: `exec` is a live graph from `end`.
            rc_ok(unsafe { ffi::zkml_1to1_s2a3_graph_launch(self.exec as *mut c_void, st.raw()) }, "s2a3::Graph::launch")
        }
    }

    impl Drop for Graph {
        fn drop(&mut self) {
            // SAFETY: `exec` is a live graph from `end`.
            let _ = unsafe { ffi::zkml_1to1_s2a3_graph_destroy(self.exec as *mut c_void) };
        }
    }

    pub(crate) fn begin(st: TwinStream) -> DevResult<()> {
        // SAFETY: a stream from `OwnStream`.
        rc_ok(unsafe { ffi::zkml_1to1_s2a3_capture_begin(st.raw()) }, "s2a3::capture::begin")
    }

    /// 1 capturing, 0 not, -1 voided.
    pub(crate) fn status(st: TwinStream) -> DevResult<i32> {
        let mut a = 0i32;
        // SAFETY: `a` is a valid out pointer.
        rc_ok(unsafe { ffi::zkml_1to1_s2a3_capture_status(st.raw(), &mut a) }, "s2a3::capture::status")?;
        Ok(a)
    }

    pub(crate) fn end(st: TwinStream) -> DevResult<Graph> {
        let mut x: *mut c_void = std::ptr::null_mut();
        let mut nodes = 0usize;
        // SAFETY: valid out pointers.
        rc_ok(unsafe { ffi::zkml_1to1_s2a3_capture_end(st.raw(), &mut x, &mut nodes) }, "s2a3::capture::end")?;
        Ok(Graph { exec: x as usize, nodes })
    }

    /// Zeroes the error word and the layer outputs inside a region.
    pub(crate) fn zero_layer(w: &mut ExpWork, st: TwinStream) -> DevResult<()> {
        w.begin_layer(st)
    }

    /// Overwrites every output of the workspace with `byte` (not the inputs).
    pub(crate) fn poison(w: &mut ExpWork, byte: u8, st: TwinStream) -> DevResult<()> {
        fill(&mut w.stacks, byte, st)?;
        fill(&mut w.smax, byte, st)?;
        fill(&mut w.denoms, byte, st)?;
        fill(&mut w.y_lo, byte, st)?;
        fill(&mut w.y_hi, byte, st)?;
        fill(&mut w.parts, byte, st)?;
        fill(&mut w.err, byte, st)
    }

    /// Overwrites the `lo` of element `x` of block 0 with `v` (refusal tests).
    pub(crate) fn set_lo(w: &mut ExpWork, x: usize, v: u64, st: TwinStream) -> DevResult<()> {
        let mut all = w.stacks.download_on(st.k2())?;
        all[x] = v;
        w.stacks.write_on(&all, st.k2())
    }
}
