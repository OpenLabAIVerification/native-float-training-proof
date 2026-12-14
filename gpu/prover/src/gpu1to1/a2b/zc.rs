//! The zero-check row source (`CastAt`) and the H23 body.

use crate::committed_cast_lean::{embed_i128, layout, mutf, zc_rows, LeanParams, LeanWitness, L_A, L_Q, L_W};
use crate::gpu1to1::a2b_ffi as ffi;
use crate::gpu1to1::core::{DevErr, DevResult, B, E, EXT_D, S};
use crate::gpu1to1::k2::{Class, DevBuf, Stream};
use crate::gpu1to1::k3;
use crate::gpu1to1::mirror::{self, DevView};
use crate::sumcheck_ext::{StackedRow, Sumcheck3ExtProof};
use crate::transcript::Transcript;
use std::ffi::c_void;
use std::sync::OnceLock;

/// Same layout as `struct CastAt` in `cuda/1to1/a2b_zc0.cu` (104 + 8 EXT_D B).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CastAtC {
    pub lw: *const u64,
    pub la: *const u64,
    pub lq: *const u64,
    pub ul: [*const u64; 4],
    pub ush: [u32; 4],
    pub nu: i32,
    pub pad0: i32,
    pub eq: *const u64,
    pub mask: *const u8,
    pub scaled: i32,
    pub pad1: i32,
    pub hbc: S,
}

pub const CAST_AT_BYTES: usize = 104 + 8 * EXT_D;

/// Rust and C agree on `CastAt`.
pub fn check_ctx_layout() -> DevResult<()> {
    use std::mem::{offset_of, size_of};
    let rust = [
        size_of::<CastAtC>(),
        offset_of!(CastAtC, ush),
        offset_of!(CastAtC, nu),
        offset_of!(CastAtC, eq),
        offset_of!(CastAtC, scaled),
        offset_of!(CastAtC, hbc),
    ];
    // SAFETY: no arguments.
    let c = unsafe { ffi::zkml_1to1_a2b_zc0_ctx_bytes() };
    if rust == [CAST_AT_BYTES, 56, 72, 80, 96, 104] && c == CAST_AT_BYTES as i32 {
        Ok(())
    } else {
        Err(DevErr::Shape("a2b: CastAt layout differs between Rust and C"))
    }
}

/// The device operands of one zero-check; they live as long as the ctx.
pub struct ZcDev {
    pub cols: Vec<DevView<B>>,
    pub eq: DevView<E>,
    pub mask: Option<DevBuf<u8>>,
    pub ctx: CastAtC,
}

/// Column views, the exception mask and the ctx. `eq` comes from the caller
/// (`k3::eq` in the hook; a host upload in the device test).
pub fn build(wit: &LeanWitness, p: &LeanParams, n: usize, eq: DevView<E>) -> DevResult<ZcDev> {
    check_ctx_layout()?;
    let lay = layout(p);
    let Some((ub, ws)) = lay.u_limb.as_ref() else {
        return Err(DevErr::Shape("a2b: zero-check needs U limbs"));
    };
    if ws.is_empty() || ws.len() > 4 || wit.cols.len() != lay.n_cols || eq.len() != n {
        return Err(DevErr::Shape("a2b: zero-check shape"));
    }
    if wit.cols.iter().any(|c| c.len() != n) || wit.exceptions.iter().any(|&i| i >= n) {
        return Err(DevErr::Shape("a2b: zero-check column length"));
    }
    let want: Vec<usize> = [L_W, L_A, L_Q].into_iter().chain(*ub..*ub + ws.len()).collect();
    let mut cols = Vec::with_capacity(want.len());
    for &c in &want {
        cols.push(mirror::view_or_upload(&wit.cols[c])?);
    }
    let mask = if wit.exceptions.is_empty() {
        None
    } else {
        let mut m = vec![1u8; n];
        for &i in &wit.exceptions {
            m[i] = 0;
        }
        Some(DevBuf::upload(&m, Class::Work)?)
    };
    let scaled = !p.row_halfulp();
    let mut hbc = [0u64; EXT_D];
    if scaled {
        hbc[0] = crate::spec_gl::to_u64(embed_i128(p.hb()));
    }
    let mut ul = [std::ptr::null::<u64>(); 4];
    let mut ush = [0u32; 4];
    let mut sh = 0u32;
    for (j, &w) in ws.iter().enumerate() {
        ul[j] = cols[3 + j].ptr();
        ush[j] = sh;
        sh += w;
    }
    let ctx = CastAtC {
        lw: cols[0].ptr(),
        la: cols[1].ptr(),
        lq: cols[2].ptr(),
        ul,
        ush,
        nu: ws.len() as i32,
        pad0: 0,
        eq: eq.ptr(),
        mask: mask.as_ref().map_or(std::ptr::null(), |m| m.ptr() as *const u8),
        scaled: i32::from(scaled),
        pad1: 0,
        hbc,
    };
    Ok(ZcDev { cols, eq, mask, ctx })
}

type MsgFn = unsafe extern "C" fn(*const c_void, usize, u32, *mut u64, *mut u64, *mut c_void) -> i32;
type FoldFn = unsafe extern "C" fn(*const c_void, usize, u32, *const u64, *mut u64, *mut c_void) -> i32;

/// A forced round-0 kernel fault for the device test (test builds only).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZcFault {
    None,
    Msg,
    Fold,
}

#[cfg(test)]
thread_local! {
    pub static ZC_FAULT: std::cell::Cell<ZcFault> = const { std::cell::Cell::new(ZcFault::None) };
}

#[cfg(test)]
unsafe extern "C" fn msg_fault(_: *const c_void, _: usize, _: u32, _: *mut u64, _: *mut u64, _: *mut c_void) -> i32 {
    -101
}

#[cfg(test)]
unsafe extern "C" fn fold_fault(_: *const c_void, _: usize, _: u32, _: *const u64, _: *mut u64, _: *mut c_void) -> i32 {
    -101
}

fn entries() -> (MsgFn, FoldFn) {
    let (m, f): (MsgFn, FoldFn) = (ffi::zkml_1to1_a2b_zc0_msg, ffi::zkml_1to1_a2b_zc0_fold);
    #[cfg(test)]
    match ZC_FAULT.with(|x| x.get()) {
        ZcFault::Msg => return (msg_fault, f),
        ZcFault::Fold => return (m, fold_fault),
        ZcFault::None => {}
    }
    (m, f)
}

/// The `Round0` of K3 for `z`; `host` is the resume source.
pub fn round0<'a>(z: &ZcDev, host: &'a (dyn Fn(usize) -> StackedRow<2> + Sync)) -> k3::Round0<'a, 2> {
    let (msg, fold) = entries();
    k3::Round0 {
        msg,
        fold,
        ctx: &z.ctx as *const CastAtC as *const c_void,
        host,
    }
}

type Zc = (E, Sumcheck3ExtProof, Vec<E>, E, E, E);
type HostRows<'a> = Box<dyn Fn(usize) -> StackedRow<2> + Send + Sync + 'a>;

/// The H23 body. `Err` only before the first `fs` call (K3 contract).
pub fn run(wit: &LeanWitness, p: &LeanParams, n: usize, tau: &[E], t: &mut Transcript) -> DevResult<Zc> {
    if mutf(2) || n < 2 || !n.is_power_of_two() {
        return Err(DevErr::Shape("a2b: zero-check mutf(2), n < 2 or n not a power of two"));
    }
    if !crate::gpu_dispatch::kernels_in_binary() {
        return Err(DevErr::NoKernels);
    }
    let eq = k3::eq(tau, Stream::main())?.view();
    let z = build(wit, p, n, eq)?;
    let lay = layout(p);
    let cell: OnceLock<HostRows<'_>> = OnceLock::new();
    let host = |i: usize| (cell.get_or_init(|| Box::new(zc_rows(wit, &lay, p, n, tau))))(i);
    let r0 = round0(&z, &host);
    let mut fs = k3::fs3(t);
    let r = k3::prove3_stacked::<2>(n, [true; 2], &r0, &mut fs);
    drop(z);
    r
}
