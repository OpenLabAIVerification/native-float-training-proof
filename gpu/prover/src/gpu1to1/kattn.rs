//! K-ATTN: exact exp witness and av from E4M3 codes (spec v1.3.6 1.8).

use crate::gpu1to1::core::{DevErr, DevResult};
use crate::gpu1to1::kattn_ffi as ffi;
use std::ffi::c_void;

/// The public shape and config of 1 call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shape {
    pub ns: u32,
    pub heads: u32,
    pub kv: u32,
    /// `(nr, nc, row_lo)` per block, the 9.7 R-a cover.
    pub blocks: Vec<[u32; 3]>,
    pub lb: u32,
    pub hb: u32,
    pub span: u32,
    pub db: u32,
    pub out: u32,
    /// Frac of `av_int` (0..=9).
    pub vf: u32,
}

impl Shape {
    /// The 9.7 R-a cover at `ns`, the R-h config of D1's `ExpShape`.
    pub fn new(ns: u32, heads: u32, kv: u32, rs: &zkml_reduction::cast_exact_ref::exp::ExpShape, vf: u32) -> DevResult<Shape> {
        let blocks = crate::gpu1to1::s2a3::cover(ns).ok_or(DevErr::Shape("kattn: no cover at this ns"))?;
        let sh = Shape {
            ns,
            heads,
            kv,
            blocks: blocks.iter().map(|b| [b.nr, b.nc, b.row_lo]).collect(),
            lb: rs.lb,
            hb: rs.hb,
            span: rs.span,
            db: rs.cfg.digit_bits,
            out: rs.cfg.out_frac_bits,
            vf,
        };
        sh.sizes()?;
        Ok(sh)
    }

    /// The args with every pointer null.
    pub fn args(&self) -> DevResult<ffi::KattnArgs> {
        if self.blocks.is_empty() || self.blocks.len() > ffi::MAXB {
            return Err(DevErr::Shape("kattn: block count"));
        }
        let mut desc = [0u32; 3 * ffi::MAXB];
        for (k, b) in self.blocks.iter().enumerate() {
            desc[3 * k..3 * k + 3].copy_from_slice(b);
        }
        Ok(ffi::KattnArgs {
            abi: ffi::ABI,
            flags: 0,
            ns: self.ns,
            heads: self.heads,
            kv: self.kv,
            nb: self.blocks.len() as u32,
            desc,
            lb: self.lb,
            hb: self.hb,
            span: self.span,
            db: self.db,
            out: self.out,
            vf: self.vf,
            q_codes: std::ptr::null(),
            k_codes: std::ptr::null(),
            v_codes: std::ptr::null(),
            tj: std::ptr::null(),
            ws: std::ptr::null_mut(),
            ws_bytes: 0,
            stacks: std::ptr::null_mut(),
            acol: std::ptr::null_mut(),
            packed: std::ptr::null_mut(),
            smax_col: std::ptr::null_mut(),
            argf: std::ptr::null_mut(),
            denoms: std::ptr::null_mut(),
            av_int: std::ptr::null_mut(),
            av_field: std::ptr::null_mut(),
            err: std::ptr::null_mut(),
            q_len: 0,
            k_len: 0,
            v_len: 0,
            tj_len: 0,
            stacks_len: 0,
            acol_len: 0,
            packed_len: 0,
            smax_len: 0,
            argf_len: 0,
            denoms_len: 0,
            av_int_len: 0,
            av_field_len: 0,
            err_len: 0,
        })
    }

    /// Words per head: `(n_stack, n_elems)`.
    pub fn sizes(&self) -> DevResult<(u64, u64)> {
        let a = self.args()?;
        let (mut s, mut e) = (0u64, 0u64);
        // SAFETY: `a` is a valid args struct; the call reads it only.
        rc_ok(unsafe { ffi::kattn_sizes(&a, &mut s, &mut e) }, "kattn::sizes")?;
        Ok((s, e))
    }

    /// `T_j` words: `ceil(lb / db) 2^db`.
    pub fn tj_words(&self) -> usize {
        (self.lb.div_ceil(self.db) as usize) << self.db
    }
}

/// Which outputs a call writes; the workspace depends on it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Outputs {
    pub stacks: bool,
    pub av: bool,
    /// `smax_col` and `argf` given by the caller (else kept in the workspace).
    pub smax_argf: bool,
}

/// Workspace bytes, a pure function of the public shape and the outputs.
pub fn ws_bytes(sh: &Shape, o: Outputs) -> DevResult<u64> {
    let mut a = sh.args()?;
    let dummy = 16usize as *mut u64;
    if o.stacks {
        a.stacks = dummy;
    }
    if o.av {
        a.av_int = dummy as *mut i64;
    }
    if o.smax_argf {
        a.smax_col = dummy;
        a.argf = dummy as *mut u32;
    }
    let mut b = 0u64;
    // SAFETY: the call reads the args only; pointers are tested for null only.
    rc_ok(unsafe { ffi::kattn_ws_bytes(&a, &mut b) }, "kattn::ws_bytes")?;
    Ok(b)
}

/// Device pointers of 1 call (null = not written / not given).
#[derive(Clone, Copy, Debug)]
pub struct Ptrs {
    pub q_codes: *const u8,
    pub k_codes: *const u8,
    pub v_codes: *const u8,
    pub tj: *const u32,
    pub ws: *mut c_void,
    pub ws_bytes: u64,
    pub stacks: *mut u64,
    pub acol: *mut u64,
    /// `u | att << 63` per cell (acol layout).
    pub packed: *mut u64,
    pub smax_col: *mut u64,
    pub argf: *mut u32,
    pub denoms: *mut u64,
    pub av_int: *mut i64,
    pub av_field: *mut u64,
    pub err: *mut u32,
    /// Element counts of the buffers above; 0 with a non-null pointer is
    /// refused (`RC_LEN`). `with_shape_lens` sets the least counts.
    pub lens: Lens,
}

/// Element counts of the `Ptrs` buffers (ABI 2), in the order of `Ptrs`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Lens {
    pub q: u64,
    pub k: u64,
    pub v: u64,
    pub tj: u64,
    pub stacks: u64,
    pub acol: u64,
    pub packed: u64,
    pub smax: u64,
    pub argf: u64,
    pub denoms: u64,
    pub av_int: u64,
    pub av_field: u64,
    pub err: u64,
}

impl Lens {
    /// The least counts the FFI accepts for `sh` (`kattn.h`).
    pub fn least(sh: &Shape) -> DevResult<Lens> {
        let (nstk, nel) = sh.sizes()?;
        let s = 1u64 << sh.ns;
        let (hs, hd, kd) = (sh.heads as u64 * s, sh.heads as u64 * s * ffi::DHEAD as u64, sh.kv as u64 * s * ffi::DHEAD as u64);
        Ok(Lens {
            q: hd,
            k: kd,
            v: kd,
            tj: sh.tj_words() as u64,
            stacks: sh.heads as u64 * nstk,
            acol: sh.heads as u64 * nel,
            packed: sh.heads as u64 * nel,
            smax: hs,
            argf: hs,
            denoms: hs,
            av_int: hd,
            av_field: hd,
            err: 1,
        })
    }
}

impl Ptrs {
    /// Sets every length to the least the FFI accepts. Use it only when each
    /// buffer was sized from `Shape::sizes` and `heads * S` (`kattn.h`).
    pub fn with_shape_lens(mut self, sh: &Shape) -> DevResult<Ptrs> {
        self.lens = Lens::least(sh)?;
        Ok(self)
    }
}

impl Default for Ptrs {
    fn default() -> Self {
        Ptrs {
            q_codes: std::ptr::null(),
            k_codes: std::ptr::null(),
            v_codes: std::ptr::null(),
            tj: std::ptr::null(),
            ws: std::ptr::null_mut(),
            ws_bytes: 0,
            stacks: std::ptr::null_mut(),
            acol: std::ptr::null_mut(),
            packed: std::ptr::null_mut(),
            smax_col: std::ptr::null_mut(),
            argf: std::ptr::null_mut(),
            denoms: std::ptr::null_mut(),
            av_int: std::ptr::null_mut(),
            av_field: std::ptr::null_mut(),
            err: std::ptr::null_mut(),
            lens: Lens::default(),
        }
    }
}

/// The name of a refusal code of ours (`kattn.h`), or `None`.
pub fn refusal_name(rc: i32) -> Option<&'static str> {
    Some(match rc {
        ffi::RC_STREAM => "kattn refused: RC_STREAM (null, legacy or per-thread stream)",
        ffi::RC_SHAPE => "kattn refused: RC_SHAPE (shape, cover, config or output set)",
        ffi::RC_NULL => "kattn refused: RC_NULL (a required pointer is null)",
        ffi::RC_WS => "kattn refused: RC_WS (workspace too small)",
        ffi::RC_ABI => "kattn refused: RC_ABI (abi differs)",
        ffi::RC_ALIGN => "kattn refused: RC_ALIGN (pointer not 16-byte aligned)",
        ffi::RC_LEN => "kattn refused: RC_LEN (a buffer is shorter than its length)",
        ffi::RC_LOG => "kattn refused: RC_LOG (launch log overflow)",
        _ => return None,
    })
}

/// `rc` kept in `DevErr::Cuda`; `at` is the refusal name, else the call site.
fn rc_ok(rc: i32, at: &'static str) -> DevResult<()> {
    if rc != 0 { Err(DevErr::Cuda { rc, at: refusal_name(rc).unwrap_or(at) }) } else { Ok(()) }
}

/// Queues the passes on `st`: no alloc, no sync, no host copy.
///
/// # Safety
/// Non-null pointers hold the `kattn.h` lengths for `sh` and outlive the work.
pub unsafe fn run(sh: &Shape, flags: u32, p: &Ptrs, st: *mut c_void) -> DevResult<()> {
    #[cfg(test)]
    let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
    let mut a = sh.args()?;
    a.flags = flags;
    a.q_codes = p.q_codes;
    a.k_codes = p.k_codes;
    a.v_codes = p.v_codes;
    a.tj = p.tj;
    a.ws = p.ws;
    a.ws_bytes = p.ws_bytes;
    a.stacks = p.stacks;
    a.acol = p.acol;
    a.packed = p.packed;
    a.smax_col = p.smax_col;
    a.argf = p.argf;
    a.denoms = p.denoms;
    a.av_int = p.av_int;
    a.av_field = p.av_field;
    a.err = p.err;
    a.q_len = p.lens.q;
    a.k_len = p.lens.k;
    a.v_len = p.lens.v;
    a.tj_len = p.lens.tj;
    a.stacks_len = p.lens.stacks;
    a.acol_len = p.lens.acol;
    a.packed_len = p.lens.packed;
    a.smax_len = p.lens.smax;
    a.argf_len = p.lens.argf;
    a.denoms_len = p.lens.denoms;
    a.av_int_len = p.lens.av_int;
    a.av_field_len = p.lens.av_field;
    a.err_len = p.lens.err;
    // SAFETY: the caller's contract above.
    rc_ok(unsafe { ffi::kattn_run(&a, st) }, "kattn::run")
}

/// `T_j[d] = TabExp[d << (db j)]` from the device `TabExp`.
///
/// # Safety
/// `tab` holds `2^lb` words and `tj` [`Shape::tj_words`] words on the device.
pub unsafe fn tj_from_tab(sh: &Shape, tab: *const u64, tj: *mut u32, st: *mut c_void) -> DevResult<()> {
    #[cfg(test)]
    let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
    // SAFETY: the caller's contract above.
    rc_ok(unsafe { ffi::kattn_tj_from_tab(tab, sh.lb, sh.db, sh.out, tj, st) }, "kattn::tj_from_tab")
}
