//! FWD5: the attention requant on the device (flag `ZKML_FWD5_REQ`).
//!
//! `req_dev` takes `av` (i64 per cell) and the row sums (u64 per row) where
//! K-ATTN left them and returns the field quotient `+-q * 2^-frac` and, when
//! asked, the revealed cells (q, rem). Nothing crosses to the host but the
//! cells a capture reads.
//!
//! Bound (both sides refuse by name): `|av| < 2^50`, `up < 64`, row sum in
//! `[1, 2^62)`, `|q| < 2^64`. The host model is
//! `resident::attn::ops::requant_round_div_bounded`.
//!
//! Secrets: `av` and the cells are secret; the row sums are the declared
//! `D_b` leak. The kernel is constant flow: it runs 50 + `up` division steps
//! (`up` is public) and every choice is a select; the only data-dependent
//! write is the refusal word (R-SC1).

use std::sync::Arc;

use crate::gpu1to1::a8::cuda;
use crate::gpu1to1::core::{DevErr, DevResult};
use crate::gpu1to1::k2::{Class, DevBuf, Stream};
use crate::gpu_ntt::GpuMatrix;
use crate::resident::attn::ops::{RequantCell, REQUANT_MAX_UP};

unsafe extern "C" {
    fn zkml_1to1_fwd5_req_dst(
        av: *const i64,
        den: *const u64,
        rows: i64,
        cols: i64,
        up: i32,
        inv2: u64,
        err: *mut u32,
        quot: *mut u64,
        qmag: *mut u64,
        rmag: *mut u64,
        flg: *mut u64,
        st: *mut std::ffi::c_void,
    ) -> i32;
    fn zkml_1to1_fwd5_req(
        av: *const i64,
        den: *const u64,
        rows: i64,
        cols: i64,
        up: i32,
        inv2: u64,
        want_cells: i32,
        err: *mut u32,
        quot: *mut *mut u64,
        qmag: *mut *mut u64,
        rmag: *mut *mut u64,
        flg: *mut *mut u64,
        st: *mut std::ffi::c_void,
    ) -> i32;
}

/// `ZKML_FWD5_REQ`: the head-domain requant runs on the device.
pub fn req_on() -> bool {
    zkml_reduction::runtime::flag("ZKML_FWD5_REQ")
}

/// `ZKML_FWD5_MARGINS`: print the largest observed `|av|`, row sum and `|q|` per
/// layer (a record of the honest margins to the requant refusal bounds). The values
/// are functions of Secret data: set under a private profile it refuses by name.
pub fn margins_on() -> bool {
    crate::v4_route::flag_open_only("ZKML_FWD5_MARGINS")
}

/// `ZKML_FWD5_LEAN`: the F1 and F2 captures drop the s x s tensors nobody reads.
pub fn lean_flag() -> bool {
    zkml_reduction::runtime::flag("ZKML_FWD5_LEAN")
}

/// The privacy profile hides the weights or the prompt (`ZKML_HIDE` names a class).
pub fn hiding_on() -> bool {
    crate::gpu_pipeline::hiding_profile_on()
}

/// What the lean capture does in this call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lean {
    /// Full capture (flag off or no phase).
    Off,
    /// F1: K-ATTN replaces the pin path; scores, scaled, exp, av, attn_h dropped.
    F1,
    /// F2: pin path kept for exp; scores and scaled dropped per head.
    F2,
}

/// The lean decision. `Err(text)` names why a requested lean capture is refused
/// (the full capture is kept); `Ok(Lean::Off)` when it was not requested.
pub fn lean_decide(
    flag: bool,
    phase: Option<crate::gpu1to1::flags::Phase>,
    hiding: bool,
    v4_full: bool,
    wit_dev2: bool,
    head_dom: bool,
    kattn_ok: bool,
) -> Result<Lean, &'static str> {
    use crate::gpu1to1::flags::Phase;
    let Some(ph) = phase.filter(|_| flag) else { return Ok(Lean::Off) };
    if hiding {
        return Err("[FWD5-LEAN-REFUSED] private profile: the lean capture is open-profile only");
    }
    if !v4_full {
        return Err("[FWD5-LEAN-REFUSED] needs statement version 4 with the full-layer stage");
    }
    if !wit_dev2 {
        return Err("[FWD5-LEAN-REFUSED] needs the K-ATTN device exp witness (ZKML_WIT_DEV=2): the host exp witness reads scaled");
    }
    if !head_dom {
        return Err("[FWD5-LEAN-REFUSED] needs the head-domain requant");
    }
    match ph {
        Phase::F2 => Ok(Lean::F2),
        Phase::F1 if kattn_ok => Ok(Lean::F1),
        Phase::F1 => Err("[FWD5-LEAN-REFUSED] K-ATTN not available for this shape (full capture kept)"),
    }
}

/// One head's `av` and row sums on the device (a view into a kv-group buffer).
#[derive(Clone)]
pub struct HeadDev {
    pub av: Arc<DevBuf<i64>>,
    /// Offset in elements of `av`.
    pub av_off: usize,
    pub den: Arc<DevBuf<u64>>,
    /// Offset in elements of `den`.
    pub den_off: usize,
}

/// The refusal word of one layer: the kernels OR into it, `check` reads it once.
pub struct ReqErr(DevBuf<u32>);

pub const ERR_AV: u32 = 1;
pub const ERR_DEN: u32 = 2;
pub const ERR_QWIDE: u32 = 4;

impl ReqErr {
    pub fn new() -> DevResult<Self> {
        Ok(ReqErr(DevBuf::<u32>::zeroed_on(1, Class::Work, Stream::main())?))
    }

    /// `Err(text)` when a kernel set a bit; the text names the bound.
    pub fn check(&self) -> DevResult<Result<(), &'static str>> {
        let w = self.0.download_on(Stream::main())?;
        let w = *w.first().ok_or(DevErr::Shape("fwd5: refusal word"))?;
        Ok(match w {
            0 => Ok(()),
            w if w & ERR_AV != 0 => Err("requant refused: |av| at least 2^50"),
            w if w & ERR_DEN != 0 => Err("requant refused: row sum is 0 or at least 2^62"),
            w if w & ERR_QWIDE != 0 => Err("requant refused: |q| at least 2^64"),
            _ => Err("requant refused: unknown refusal bit"),
        })
    }
}

/// Arena form of the requant: enqueues on `st`, no allocation, no sync. `qmag`,
/// `rmag`, `flg` null gives no cells. `err` is the refusal slot (a `u32` the
/// kernel ORs the bound bits into).
///
/// # Safety
/// Every pointer is device memory of the sizes `req_dev` documents (`av` holds
/// `rows * cols` i64, `den` `rows` u64, `quot` and the cell arrays
/// `rows * cols` u64 each), valid until `st` ran the launch.
#[allow(clippy::too_many_arguments)]
pub unsafe fn req_dst(
    av: *const i64,
    den: *const u64,
    rows: usize,
    cols: usize,
    up: u32,
    inv2: u64,
    err: *mut u32,
    quot: *mut u64,
    cells: Option<(*mut u64, *mut u64, *mut u64)>,
    st: *mut std::ffi::c_void,
) -> i32 {
    let (q, r, f) = cells.unwrap_or((std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut()));
    // SAFETY: the caller's contract above.
    unsafe { zkml_1to1_fwd5_req_dst(av, den, rows as i64, cols as i64, up as i32, inv2, err, quot, q, r, f, st) }
}

pub struct ReqOut {
    /// `+-q * inv2` per cell, canonical field words, `Class::Secret`.
    pub quot: GpuMatrix,
    pub cells: Option<Vec<RequantCell>>,
}

/// Requant of one head: `rows x cols` cells at shift `up`, quotient scaled by
/// `inv2` (a canonical field word). The stream is synced before return.
pub fn req_dev(
    h: &HeadDev,
    up: u32,
    rows: usize,
    cols: usize,
    inv2: u64,
    want_cells: bool,
    err: &mut ReqErr,
) -> DevResult<ReqOut> {
    if rows == 0 || cols == 0 {
        return Err(DevErr::Shape("fwd5: requant shape"));
    }
    if up >= REQUANT_MAX_UP {
        return Err(DevErr::Shape("fwd5: requant shift at least 64"));
    }
    let n = rows * cols;
    if h.av_off + n > h.av.len() || h.den_off + rows > h.den.len() {
        return Err(DevErr::Shape("fwd5: requant buffers too short"));
    }
    let (mut quot, mut qmag, mut rmag, mut flg) =
        (std::ptr::null_mut::<u64>(), std::ptr::null_mut::<u64>(), std::ptr::null_mut::<u64>(), std::ptr::null_mut::<u64>());
    // SAFETY: av holds av_off + n i64, den holds den_off + rows u64 (checked
    // above); err is one u32; the entry allocates its outputs.
    let rc = unsafe {
        zkml_1to1_fwd5_req(
            (h.av.ptr() as *const i64).add(h.av_off),
            h.den.ptr().add(h.den_off),
            rows as i64,
            cols as i64,
            up as i32,
            inv2,
            want_cells as i32,
            err.0.ptr_mut() as *mut u32,
            &mut quot,
            &mut qmag,
            &mut rmag,
            &mut flg,
            Stream::main().raw(),
        )
    };
    cuda(rc, "fwd5: requant kernel")?;
    let wrap = |p: *mut u64| -> DevResult<GpuMatrix> {
        if p.is_null() {
            return Err(DevErr::Cuda { rc: -30, at: "fwd5: null output" });
        }
        Ok(GpuMatrix::from_device_secret(p as usize, n))
    };
    let quot = wrap(quot)?;
    let cells = if want_cells {
        let (q, r, f) = (wrap(qmag)?, wrap(rmag)?, wrap(flg)?);
        let dl = |m: &GpuMatrix| m.download_u64().map_err(|rc| DevErr::Cuda { rc, at: "fwd5: cell download" });
        let (q, r, f) = (dl(&q)?, dl(&r)?, dl(&f)?);
        Some(
            (0..n)
                .map(|i| RequantCell { q_sign: f[i] & 1 != 0, q_mag: q[i], rem_sign: f[i] & 2 != 0, rem_mag: r[i] })
                .collect(),
        )
    } else {
        None
    };
    Ok(ReqOut { quot, cells })
}

