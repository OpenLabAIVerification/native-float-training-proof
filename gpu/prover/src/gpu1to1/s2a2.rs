//! Form-H requant witness twin (spec 1.7.1, 5); not wired into the proof.

use crate::gpu1to1::core::{DevErr, DevResult, TwinProbe};
use crate::gpu1to1::k2::{Class, DevBuf, Stream};
use crate::gpu1to1::s2a2_ffi as ffi;
use std::ffi::c_void;
use std::sync::OnceLock;

pub const KEY: &str = "sub.s2.a2.requant";
pub const FLAG: &str = "ZKML_S2_A2";
pub const P: u64 = 0xFFFF_FFFF_0000_0001;
pub const SPLIT: u32 = 24;
pub const MAX_N_VARS: u32 = 40;

/// Output columns: the 5 slots in 9.1 order, q, then A'_hi and B'_hi.
pub const C_SIGMA: usize = 0;
pub const C_MLO: usize = 1;
pub const C_MHI: usize = 2;
pub const C_ALO: usize = 3;
pub const C_BLO: usize = 4;
pub const C_Q: usize = 5;
pub const C_AHI: usize = 6;
pub const C_BHI: usize = 7;
pub const N_COLS: usize = 8;
pub const N_SLOTS: usize = 5;
/// Device words per row: D, floor((D-1)/2), floor(D/2), reciprocal.
pub const N_RW: usize = 4;

pub const E_DENOM: u32 = 1;
pub const E_QWIDE: u32 = 2;
pub const E_NONCANON: u32 = 4;
/// Host only: an input length that does not match the shape.
pub const E_SHAPE: u32 = 8;

/// Why a parameter set or a shape is refused before any launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refuse {
    Limbs,
    NoWrap,
    Shape,
}

/// `dmb`, `qb` of the legs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Params {
    pub dmb: u32,
    pub qb: u32,
}

impl Params {
    pub const V1: Params = Params { dmb: 32, qb: 31 };

    pub fn new(dmb: u32, qb: u32) -> Result<Params, Refuse> {
        if !(SPLIT < qb && SPLIT < dmb && dmb <= 32) {
            return Err(Refuse::Limbs);
        }
        if qb >= 64 {
            return Err(Refuse::NoWrap);
        }
        // (2^qb - 1) 2^dmb + 2^(dmb-1) <= (p-1)/2, in u128.
        let lhs = ((1u128 << qb) - 1) * (1u128 << dmb) + (1u128 << (dmb - 1));
        if lhs > ((P - 1) / 2) as u128 {
            return Err(Refuse::NoWrap);
        }
        Ok(Params { dmb, qb })
    }
}

/// `n_vars` element variables; the high `row_vars` pick the row of D.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Shape {
    pub n_vars: u32,
    pub row_vars: u32,
}

impl Shape {
    pub fn new(n_vars: u32, row_vars: u32) -> Result<Shape, Refuse> {
        if n_vars > MAX_N_VARS || row_vars > n_vars {
            return Err(Refuse::Shape);
        }
        Ok(Shape { n_vars, row_vars })
    }
    pub fn n(self) -> usize {
        1usize << self.n_vars
    }
    pub fn rows(self) -> usize {
        1usize << self.row_vars
    }
    pub fn col_vars(self) -> u32 {
        self.n_vars - self.row_vars
    }
}

/// R-3 / R-10: device bytes of one workspace besides its inputs.
pub fn workspace_bytes(s: Shape) -> usize {
    8 * N_RW * s.rows() + 8 * N_COLS * s.n() + 4
}

/// Device bytes of the inputs `d` and `z`.
pub fn input_bytes(s: Shape) -> usize {
    8 * s.rows() + 8 * s.n()
}

/// The 8 columns of one call, column-major, each `n` canonical words.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostCols {
    pub n: usize,
    pub words: Vec<u64>,
}

impl HostCols {
    pub fn col(&self, c: usize) -> &[u64] {
        &self.words[c * self.n..(c + 1) * self.n]
    }
    /// Little-endian bytes of every word in column order.
    pub fn canonical_bytes(&self) -> Vec<u8> {
        self.words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }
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

/// Whether the twin runs: `ZKML_S2_A2`, read once; off by default.
pub fn on() -> bool {
    #[cfg(test)]
    if let Some(v) = test_flag::get() {
        return v;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| zkml_reduction::runtime::flag(FLAG))
}

fn rc_ok(rc: i32, at: &'static str) -> DevResult<()> {
    if rc == 0 { Ok(()) } else { Err(DevErr::Cuda { rc, at }) }
}

/// K2's non-blocking compute stream (R-1), never the legacy stream 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TwinStream(Stream);

impl TwinStream {
    /// K2's compute stream; an error if K2 fell back to stream 0.
    pub fn compute() -> DevResult<TwinStream> {
        let s = Stream::compute();
        if s.is_main() { Err(DevErr::Cuda { rc: -10, at: "s2a2::TwinStream::compute" }) } else { Ok(TwinStream(s)) }
    }

    pub fn k2(self) -> Stream {
        self.0
    }

    pub fn raw(self) -> *mut c_void {
        self.0.raw()
    }

    /// A boundary sync, never inside a capture.
    pub fn sync(self) -> DevResult<()> {
        // SAFETY: a non-blocking stream handle.
        rc_ok(unsafe { ffi::zkml_1to1_s2a2_sync(self.raw()) }, "s2a2::TwinStream::sync")
    }
}

/// Setup-sized device workspace: inputs, row words, columns, error (R-3).
pub struct DevReq {
    pub p: Params,
    pub s: Shape,
    d: DevBuf<u64>,
    z: DevBuf<u64>,
    rw: DevBuf<u64>,
    cols: DevBuf<u64>,
    err: DevBuf<u32>,
}

impl DevReq {
    /// Sized from public values only, before any capture (R-3).
    pub fn alloc(p: Params, s: Shape) -> DevResult<DevReq> {
        let c = Class::Work;
        Ok(DevReq {
            p,
            s,
            d: DevBuf::alloc(s.rows(), c)?,
            z: DevBuf::alloc(s.n(), c)?,
            rw: DevBuf::alloc(N_RW * s.rows(), c)?,
            cols: DevBuf::alloc(N_COLS * s.n(), c)?,
            err: DevBuf::alloc(1, c)?,
        })
    }

    /// Device bytes held: `workspace_bytes(s) + input_bytes(s)`.
    pub fn held_bytes(&self) -> usize {
        8 * (self.d.len() + self.z.len() + self.rw.len() + self.cols.len()) + 4 * self.err.len()
    }

    /// Copies D per row and z per element in place through the ring on `st`.
    pub fn load(&mut self, d: &[u64], z: &[u64], st: TwinStream) -> DevResult<()> {
        if d.len() != self.s.rows() || z.len() != self.s.n() {
            return Err(DevErr::Shape("s2a2::DevReq::load: input length"));
        }
        self.d.write_on(d, st.k2())?;
        self.z.write_on(z, st.k2())
    }

    /// Enqueues on the loaded inputs; no alloc, no host sync or read.
    pub fn enqueue(&mut self, st: TwinStream) -> DevResult<()> {
        // SAFETY: every buffer has the length `alloc` gave it for `s`.
        let rc = unsafe {
            ffi::zkml_1to1_s2a2_requant(
                self.p.dmb,
                self.p.qb,
                self.s.n_vars,
                self.s.row_vars,
                self.d.ptr(),
                self.z.ptr(),
                self.rw.ptr_mut(),
                self.cols.ptr_mut(),
                self.err.ptr_mut() as *mut u32,
                st.raw(),
            )
        };
        rc_ok(rc, "s2a2::DevReq::enqueue")
    }

    /// The error word of the last enqueue, read through the ring on `st`.
    pub fn err_word(&self, st: TwinStream) -> DevResult<u32> {
        let v = self.err.download_on(st.k2())?;
        v.first().copied().ok_or(DevErr::Shape("s2a2: empty error word"))
    }

    pub fn download(&self, st: TwinStream) -> DevResult<HostCols> {
        Ok(HostCols { n: self.s.n(), words: self.cols.download_on(st.k2())? })
    }

    #[cfg(test)]
    pub(crate) fn cols_buf(&self) -> &DevBuf<u64> {
        &self.cols
    }
    #[cfg(test)]
    pub(crate) fn rw_buf(&self) -> &DevBuf<u64> {
        &self.rw
    }
    #[cfg(test)]
    pub(crate) fn err_buf(&self) -> &DevBuf<u32> {
        &self.err
    }
    #[cfg(test)]
    pub(crate) fn d_buf(&self) -> &DevBuf<u64> {
        &self.d
    }
    #[cfg(test)]
    pub(crate) fn z_buf(&self) -> &DevBuf<u64> {
        &self.z
    }
}

// ---------------------------------------------------------------------------
// Hook: flag, census probe, host fallback (R-7, R-9).
// ---------------------------------------------------------------------------

fn requant_dev(ws: &mut DevReq, d: &[u64], z: &[u64]) -> DevResult<Result<HostCols, u32>> {
    let r = requant_dev_once(ws, d, z);
    if r.is_err() {
        // A fallback must not leave a pending CUDA error behind.
        let _ = ffi::clear_error();
    }
    r
}

fn requant_dev_once(ws: &mut DevReq, d: &[u64], z: &[u64]) -> DevResult<Result<HostCols, u32>> {
    let st = TwinStream::compute()?;
    ws.load(d, z, st)?;
    ws.enqueue(st)?;
    let e = ws.err_word(st)?;
    if e != 0 {
        return Ok(Err(e));
    }
    Ok(Ok(ws.download(st)?))
}

/// Device columns in `ws`; None: off, bad length or error; Some(Err): refused.
pub fn hook_requant(ws: &mut DevReq, d: &[u64], z: &[u64]) -> Option<Result<HostCols, u32>> {
    if !on() || d.len() != ws.s.rows() || z.len() != ws.s.n() {
        return None;
    }
    let mut pr = TwinProbe::new("sub.s2.a2.requant");
    crate::profile::timed("sub.s2.a2.requant", || pr.try_dev(|| requant_dev(ws, d, z)))
}

/// The host reference columns (the R-9 fallback); same error bits.
pub fn host_requant(p: Params, s: Shape, d: &[u64], z: &[u64]) -> Result<HostCols, u32> {
    use zkml_reduction::cast_exact_ref::{ReqParams, req_legs, requant_ref, requant_witness};
    if d.len() != s.rows() || z.len() != s.n() {
        return Err(E_SHAPE);
    }
    let rp = ReqParams { dmb: p.dmb, qb: p.qb };
    let n = s.n();
    let mut err = 0u32;
    let mut words = vec![0u64; N_COLS * n];
    for (i, &zi) in z.iter().enumerate() {
        if zi >= P {
            err |= E_NONCANON;
            continue;
        }
        let mut dv = d[i >> s.col_vars()];
        if dv == 0 || dv > 1u64 << p.dmb {
            // As the device: flag the row, go on with D = 1.
            err |= E_DENOM;
            dv = 1;
        }
        let zc = if zi > (P - 1) / 2 { zi as i128 - P as i128 } else { zi as i128 };
        let Some(w) = requant_witness(zc, dv, rp) else {
            err |= E_QWIDE;
            continue;
        };
        let q = requant_ref(zc, dv as i128);
        let m = w.m_lo + (w.m_hi << SPLIT);
        let (a, b) = req_legs(zi, dv, w.sigma, m);
        let put = [w.sigma, w.m_lo, w.m_hi, w.a_lo, w.b_lo, q.rem_euclid(P as i128) as u64, a >> SPLIT, b >> SPLIT];
        for (c, v) in put.into_iter().enumerate() {
            words[c * n + i] = v;
        }
    }
    if err != 0 { Err(err) } else { Ok(HostCols { n, words }) }
}

/// Device columns when on and `ws` fits `(p, s)`, else the host reference.
pub fn requant_cols(p: Params, s: Shape, ws: Option<&mut DevReq>, d: &[u64], z: &[u64]) -> Result<HostCols, u32> {
    crate::profile::timed("arg.requant", || {
        ws.filter(|w| w.p == p && w.s == s)
            .and_then(|w| hook_requant(w, d, z))
            .unwrap_or_else(|| host_requant(p, s, d, z))
    })
}

// ---------------------------------------------------------------------------
// Graph capture of the twin entry (R-11, tests only).
// ---------------------------------------------------------------------------

#[cfg(test)]
pub(crate) mod capture {
    use super::{TwinStream, ffi, rc_ok};
    use crate::gpu1to1::core::{DevElem, DevResult};
    use crate::gpu1to1::k2::{DevBuf, Stream};
    use std::ffi::c_void;

    /// A test stream of its own, so a voided capture leaves the twin stream.
    pub(crate) struct OwnStream(TwinStream);

    impl OwnStream {
        pub(crate) fn new() -> DevResult<OwnStream> {
            let mut s: *mut c_void = std::ptr::null_mut();
            // SAFETY: `s` is a valid out pointer.
            rc_ok(unsafe { ffi::zkml_1to1_s2a2_stream_create(&mut s) }, "s2a2::capture::OwnStream")?;
            Ok(OwnStream(TwinStream(Stream::from_raw_usize(s as usize))))
        }
        pub(crate) fn st(&self) -> TwinStream {
            self.0
        }
    }

    impl Drop for OwnStream {
        fn drop(&mut self) {
            // SAFETY: made by `stream_create`, destroyed once.
            let _ = unsafe { ffi::zkml_1to1_s2a2_stream_destroy(self.0.raw()) };
        }
    }

    pub(crate) fn begin(st: TwinStream) -> DevResult<()> {
        // SAFETY: a live stream.
        rc_ok(unsafe { ffi::zkml_1to1_s2a2_capture_begin(st.raw()) }, "s2a2::capture::begin")
    }

    pub(crate) fn status(st: TwinStream) -> DevResult<i32> {
        let mut a = 0i32;
        // SAFETY: a live stream and a valid out pointer.
        rc_ok(unsafe { ffi::zkml_1to1_s2a2_capture_status(st.raw(), &mut a) }, "s2a2::capture::status")?;
        Ok(a)
    }

    /// An instantiated graph.
    pub(crate) struct Graph {
        exec: *mut c_void,
        pub(crate) nodes: usize,
    }

    impl Graph {
        pub(crate) fn launch(&self, st: TwinStream) -> DevResult<()> {
            // SAFETY: a live graph exec and stream.
            rc_ok(unsafe { ffi::zkml_1to1_s2a2_graph_launch(self.exec, st.raw()) }, "s2a2::capture::launch")
        }
    }

    impl Drop for Graph {
        fn drop(&mut self) {
            // SAFETY: destroyed once.
            let _ = unsafe { ffi::zkml_1to1_s2a2_graph_destroy(self.exec) };
        }
    }

    pub(crate) fn end(st: TwinStream) -> DevResult<Graph> {
        let mut exec: *mut c_void = std::ptr::null_mut();
        let mut nodes = 0usize;
        // SAFETY: valid out pointers.
        rc_ok(unsafe { ffi::zkml_1to1_s2a2_capture_end(st.raw(), &mut exec, &mut nodes) }, "s2a2::capture::end")?;
        Ok(Graph { exec, nodes })
    }

    pub(crate) fn fill<T: DevElem>(b: &DevBuf<T>, byte: u8, st: TwinStream) -> DevResult<()> {
        let bytes = b.len() * T::BYTES;
        // SAFETY: the buffer holds `bytes` bytes.
        rc_ok(unsafe { ffi::zkml_1to1_s2a2_fill(b.ptr() as *mut c_void, byte as i32, bytes, st.raw()) }, "s2a2::capture::fill")
    }

    pub(crate) fn copy(dst: &DevBuf<u64>, src: &DevBuf<u64>, st: TwinStream) -> DevResult<()> {
        if dst.len() != src.len() {
            return Err(crate::gpu1to1::core::DevErr::Shape("s2a2::capture::copy: length"));
        }
        // SAFETY: both buffers hold `len * 8` bytes.
        rc_ok(
            unsafe { ffi::zkml_1to1_s2a2_copy(dst.ptr() as *mut c_void, src.ptr() as *const c_void, dst.len() * 8, st.raw()) },
            "s2a2::capture::copy",
        )
    }

    /// A host sync inside a capture, to void it (negative control).
    pub(crate) fn host_sync(st: TwinStream) -> i32 {
        // SAFETY: a live stream.
        unsafe { ffi::zkml_1to1_s2a2_sync(st.raw()) }
    }
}
