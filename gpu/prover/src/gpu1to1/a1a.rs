//! A1a: the wide-exp witness on the device (hook H16).
//!
//! A twin of `build_witness` (`zkml-reduction/src/committed_wide_exp.rs:2630`):
//! the same `WexpWitness` byte for byte. The loop `:2648-2682` runs in
//! `cuda/1to1/a1a_witness.cu`; `inv_of` is a table read (`cuda/1to1/a1a_inv.cu`;
//! the field inverse is unique). `smax_columns` is O(rows) and stays on the
//! host. Every refusal of the pin returns `None`, so the pin body refuses with
//! its own panic. The 7 columns and `mm` are published to the mirror within the
//! K2 budget (best effort).

use crate::committed_wide_exp::{
    hi_bits, rho_span_bits, smax_columns, TabExp, WexpParams, WexpWitness, N_COLS,
};
use crate::gpu1to1::a1a_ffi as ffi;
use crate::gpu1to1::core::{B, DevErr, DevResult, TwinProbe};
use crate::gpu1to1::k1;
use crate::gpu1to1::k2::{self, Class, DevBuf, Stream};
use crate::gpu1to1::mirror::{self, DevView};
use std::sync::{Mutex, OnceLock};

pub const KEYS: &[&str] = &["sub.1to1.a1a.witness"];

/// Largest `hi_bits` the twin takes: a 512 MiB inverse table [I].
const MAX_HIB: u32 = 26;
/// `zkml-reduction/src/stark/wide_exp_ext.rs:102`, enforced by `smax_columns`.
const MAX_SMAX_BITS: u32 = zkml_reduction::stark::wide_exp_ext::MAX_SMAX_BITS;
/// Free VRAM kept for the other twins before a publish [E].
const PUBLISH_HEADROOM: usize = 8 << 30;
const REFUSED: DevErr = DevErr::Shape("a1a: the pin refuses this block");

/// The `cfg(test)` fault points of `a1a_gk_fallback`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Fault {
    Upload,
    Inv,
    Launch,
    DErr,
    SegSum,
    Download,
    Publish,
}

#[cfg(test)]
thread_local! {
    pub(crate) static FAULT: std::cell::Cell<Option<Fault>> = const { std::cell::Cell::new(None) };
}

#[inline]
fn fault(at: Fault) -> DevResult<()> {
    #[cfg(test)]
    if FAULT.with(|f| f.get()) == Some(at) {
        #[cfg(feature = "gk_test")]
        // SAFETY: no arguments; leaves a CUDA error pending.
        unsafe {
            ffi::zkml_1to1_a1a_plant_error();
        }
        return Err(DevErr::Cuda { rc: -100, at: "a1a: test fault" });
    }
    let _ = at;
    Ok(())
}

fn inv_cache() -> &'static Mutex<Vec<(u32, DevBuf<B>)>> {
    static C: OnceLock<Mutex<Vec<(u32, DevBuf<B>)>>> = OnceLock::new();
    C.get_or_init(|| Mutex::new(Vec::new()))
}

/// `inv[k]` for `k` in `0..=2^hib`, `inv[0] = 0`; built once per process per
/// `hib` and kept (class `Persist`). Public data, not a secret.
pub fn inv_table(hib: u32) -> DevResult<DevView<B>> {
    if hib > MAX_HIB {
        return Err(DevErr::Shape("a1a: hib over 26"));
    }
    let mut g = inv_cache().lock().map_err(|_| DevErr::Shape("a1a: inverse table lock"))?;
    if let Some((_, b)) = g.iter().find(|(h, _)| *h == hib) {
        return Ok(DevView::from_raw(b.ptr() as usize, b.len(), Class::Persist));
    }
    let n = (1usize << hib) + 1;
    let mut b = DevBuf::<B>::alloc(n, Class::Persist)?;
    // SAFETY: `b` holds `2^hib + 1` u64.
    let rc = unsafe { ffi::zkml_1to1_a1a_inv_table(b.ptr_mut(), hib, Stream::main().raw()) };
    if rc != 0 {
        return Err(DevErr::Cuda { rc, at: "a1a::inv_table" });
    }
    let v = DevView::from_raw(b.ptr() as usize, n, Class::Persist);
    g.push((hib, b));
    Ok(v)
}

/// The witness plus its 8 device columns (`C_LO .. C_ATT`, then `mm`).
pub(crate) struct DevWitness {
    pub wit: WexpWitness,
    pub bufs: Vec<DevBuf<B>>,
}

/// A stand-in for `k1::seg_sum_u64_wide`: the K1 device
/// template `seg_reduce_wide` through `cuda/1to1/a1a_witness.cu`.
fn row_sum_day0(x: &DevView<u64>, off: &DevView<u64>, rows: usize, out: &mut DevBuf<u64>) -> DevResult<()> {
    let mut err = DevBuf::<u32>::zeroed(1, Class::Work)?;
    // SAFETY: `x` has `off[rows]` u64, `off` has `rows + 1`, `out` has `rows`.
    let rc = unsafe {
        ffi::zkml_1to1_a1a_row_sum(
            x.ptr(),
            off.ptr(),
            rows as u64,
            out.ptr_mut(),
            err.ptr_mut() as *mut i32,
            Stream::main().raw(),
        )
    };
    if rc != 0 {
        return Err(DevErr::Cuda { rc, at: "a1a::row_sum" });
    }
    match err.download()?.first() {
        Some(0) => Ok(()),
        _ => Err(DevErr::Shape("row sum over u64::MAX")),
    }
}

/// The device witness and its columns, before any publish.
pub(crate) fn device_witness(p: &WexpParams, tab: &TabExp, s_max: &[B], rho: &[i64]) -> DevResult<DevWitness> {
    if !crate::gpu_dispatch::kernels_in_binary() {
        return Err(DevErr::NoKernels);
    }
    let (rows, cols) = (p.rows(), p.cols());
    let n = rows.checked_mul(cols).ok_or(REFUSED)?;
    if s_max.len() != rows || rho.len() != n {
        return Err(REFUSED);
    }
    let span = rho_span_bits(p.n_dim_vars, p.cfg.frac_bits);
    let hib = hi_bits(tab.live_bits, span).ok_or(REFUSED)?;
    if tab.live_bits + hib > MAX_SMAX_BITS {
        return Err(REFUSED);
    }
    if hib > MAX_HIB || tab.live_bits == 0 {
        return Err(DevErr::Shape("a1a: hib over 26"));
    }
    if tab.t.len() != 1usize << tab.live_bits {
        return Err(DevErr::Shape("a1a: table length"));
    }
    let off = u64::try_from(p.off()).map_err(|_| REFUSED)?;
    let sm = smax_columns(p, tab, s_max).ok_or(REFUSED)?;

    fault(Fault::Upload)?;
    let t_dev = match mirror::view_or_upload(&tab.t) {
        Ok(v) => v,
        Err(_) => DevBuf::upload(&tab.t, Class::Work)?.view(),
    };
    let rho_dev = match mirror::lookup(rho) {
        Some(v) => v,
        None => DevBuf::upload(rho, Class::Work)?.view(),
    };
    let offsets: Vec<u64> = (0..=rows).map(|r| (r * cols) as u64).collect();
    let off_dev = DevBuf::upload(&offsets, Class::Work)?.view();
    fault(Fault::Inv)?;
    let inv = inv_table(hib)?;
    let mut bufs: Vec<DevBuf<B>> =
        (0..=N_COLS).map(|_| DevBuf::alloc(n, Class::Persist)).collect::<DevResult<_>>()?;
    let mut e_raw = DevBuf::<u64>::alloc(n, Class::Work)?;
    let mut d_err = DevBuf::<u32>::zeroed(1, Class::Work)?;
    let mut outs: Vec<*mut u64> = bufs.iter_mut().map(|b| b.ptr_mut()).collect();
    outs.push(e_raw.ptr_mut());

    fault(Fault::Launch)?;
    // SAFETY: every buffer has the length the entry reads or writes: `rho` and
    // the 9 outputs `n`, `t` `2^live_bits`, `inv` `2^hib + 1`, `d_err` 1.
    let rc = unsafe {
        ffi::zkml_1to1_a1a_witness(
            rho_dev.ptr() as *const i64,
            t_dev.ptr(),
            inv.ptr(),
            rows as u64,
            cols as u64,
            p.mask.unwrap_or(0) as u64,
            i32::from(p.mask.is_some()),
            off,
            tab.live_bits,
            hib,
            outs.as_ptr(),
            d_err.ptr_mut() as *mut u32,
            Stream::main().raw(),
        )
    };
    if rc != 0 {
        return Err(DevErr::Cuda { rc, at: "a1a::witness" });
    }
    fault(Fault::DErr)?;
    match d_err.download()?.first() {
        Some(0) => {}
        _ => return Err(REFUSED),
    }

    fault(Fault::SegSum)?;
    let e_view = e_raw.view();
    let mut denom_dev = DevBuf::<u64>::alloc(rows, Class::Work)?;
    match k1::seg_sum_u64_wide(&e_view, &off_dev, &mut denom_dev, Stream::main()) {
        Ok(()) => {}
        Err(DevErr::Unimplemented(_)) => row_sum_day0(&e_view, &off_dev, rows, &mut denom_dev)?,
        Err(e) => return Err(e),
    }
    let denom = denom_dev.download()?;

    fault(Fault::Download)?;
    let mut host: Vec<Vec<B>> = bufs.iter().map(|b| b.download()).collect::<DevResult<_>>()?;
    let mm = host.pop().ok_or(REFUSED)?;
    Ok(DevWitness { wit: WexpWitness { cols: host, mm, sm, denom }, bufs })
}

/// Publishes the 7 columns and `mm` while the K2 budget and free VRAM allow.
/// A skipped publish is slower for A1b and A1c, never wrong.
fn publish(d: DevWitness) -> WexpWitness {
    let DevWitness { wit, bufs } = d;
    let keep = k2::in_use_bytes() <= k2::cap_bytes() && ffi::mem_free() >= PUBLISH_HEADROOM;
    if keep {
        for (h, b) in wit.cols.iter().chain(std::iter::once(&wit.mm)).zip(bufs) {
            mirror::publish(h, b);
        }
    }
    wit
}

/// The twin: the pin's `WexpWitness`, or an error for the host path.
pub fn device_build_witness(p: &WexpParams, tab: &TabExp, s_max: &[B], rho: &[i64]) -> DevResult<WexpWitness> {
    let d = device_witness(p, tab, s_max, rho)?;
    fault(Fault::Publish)?;
    Ok(publish(d))
}

/// H16 (`resident/attn/sound.rs`, both `build_witness` sites).
pub fn hook_build_witness(p: &WexpParams, tab: &TabExp, s_max: &[B], rho: &[i64]) -> Option<WexpWitness> {
    let mut pr = TwinProbe::new("sub.1to1.a1a.witness");
    let r = pr.try_dev(|| {
        crate::profile::timed("sub.1to1.a1a.witness", || device_build_witness(p, tab, s_max, rho))
    });
    // H36 publishes `rho` for this call only.
    mirror::forget(rho);
    if r.is_none() {
        let _ = ffi::clear_error();
    }
    r
}
