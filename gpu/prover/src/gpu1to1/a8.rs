//! A8: resident witness ops (hook H33). Device twins of `wide_exp_resident`,
//! `rope_resident` and `cast_resident_scaled`. Outputs are built with
//! `GpuPipeline::adopt_device`. `model/a8.rs::quantize_model` is the cast
//! quantize host model.
//!
//! Each hook returns `None` (the pin body runs) on timing-only pipelines, on
//! any device error and on every input the pin refuses (the pin then panics
//! with its own message). A `None` after a device call first clears the CUDA
//! error.

use crate::gpu1to1::a8_ffi as ffi;
use crate::gpu1to1::core::{B, DevErr, DevResult, TwinProbe};
use crate::gpu1to1::k2::{Class, DevBuf, Stream};
use crate::gpu1to1::mirror::{self, DevView};
use crate::gpu1to1::model::a8 as model;
use crate::gpu_ntt::GpuMatrix;
use crate::gpu_pipeline::{DeviceResident, GpuPipeline};
use crate::rope::RopeConfig;
use crate::wide_exp::{WideExpConfig, WideExpTables};
use std::any::TypeId;
use std::cell::RefCell;
use std::sync::{Arc, Mutex};

/// Max code buffer size cached in thread-local `A8Scratch` (2 MiB covers all
/// 1,536 Q/K/V/head FP8 casts; freed via `trim_scratch()` before opening peak).
const A8_CAST_PIN_MAX: usize = 2 << 20;

/// Page-locked host staging buffer for A8 cast `bad` flag + small code D2H.
/// Advised `MADV_DONTFORK|MADV_DONTDUMP`, scrubbed via `explicit_bzero` on exit/drop.
struct PinCast {
    ptr: *mut u8,
    cap: usize,
}

impl PinCast {
    fn release(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: owned host_alloc buffer of `self.cap` bytes; zero before free.
            unsafe {
                crate::gpu1to1::k2::scrub_raw_bytes(self.ptr, self.cap);
                let _ = crate::gpu1to1::k2_ffi::zkml_1to1_k2_host_free(self.ptr as *mut _, self.cap);
            }
            self.ptr = std::ptr::null_mut();
            self.cap = 0;
        }
    }

    fn ensure(&mut self, bytes: usize) -> Option<*mut u8> {
        if bytes > A8_CAST_PIN_MAX + 64 {
            return None;
        }
        if !self.ptr.is_null() && self.cap >= bytes {
            return Some(self.ptr);
        }
        self.release();
        let alloc_bytes = bytes.max(A8_CAST_PIN_MAX + 64);
        let mut p: *mut std::ffi::c_void = std::ptr::null_mut();
        // SAFETY: valid out pointer.
        let rc = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_host_alloc(&mut p, alloc_bytes) };
        if rc != 0 || p.is_null() {
            return None;
        }
        // SAFETY: advise MADV_DONTFORK|MADV_DONTDUMP; fall back pageable on refusal.
        if unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_host_advise(p, alloc_bytes) } != 0 {
            let _ = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_host_free(p, alloc_bytes) };
            return None;
        }
        self.ptr = p as *mut u8;
        self.cap = alloc_bytes;
        Some(self.ptr)
    }
}

impl Drop for PinCast {
    fn drop(&mut self) {
        self.release();
    }
}

struct PinSliceScrub {
    ptr: *mut u8,
    len: usize,
    active: bool,
    st: Stream,
    synced: bool,
}

impl Drop for PinSliceScrub {
    fn drop(&mut self) {
        if !self.synced {
            // Error or unwind path: wait for any in-flight D2H on `st` before wiping.
            let _ = self.st.sync();
        }
        if self.active && self.len > 0 {
            // SAFETY: `[self.ptr .. self.ptr + self.len)` is inside owned `PinCast`.
            unsafe { crate::gpu1to1::k2::scrub_raw_bytes(self.ptr, self.len) };
        } else if self.len >= 8 {
            // SAFETY: always clear the 8-byte `bad` header slot.
            unsafe { crate::gpu1to1::k2::scrub_raw_bytes(self.ptr, 8) };
        }
    }
}

/// Pre-faulted scrubbed thread-local staging buffers for A8 `cast` and `num_int` D2H.
/// Secret-class note: every backing vector is a `SecretVec` (scrubbed over full capacity
/// on drop & unwind); used prefixes are additionally scrubbed immediately on exit via
/// `SliceScrub` / `PinSliceScrub` whenever hiding is active.
struct A8Scratch {
    cast_bytes: zkml_reduction::wipe::SecretVec<u8>,
    cast_bad: Option<DevBuf<u64>>,
    cast_bits: Option<DevBuf<u8>>,
    cast_pin: PinCast,
    ni_mag: zkml_reduction::wipe::SecretVec<u64>,
    ni_sgn: zkml_reduction::wipe::SecretVec<u8>,
}

impl Default for A8Scratch {
    fn default() -> Self {
        Self {
            cast_bytes: zkml_reduction::wipe::SecretVec::new(Vec::new()),
            cast_bad: None,
            cast_bits: None,
            cast_pin: PinCast { ptr: std::ptr::null_mut(), cap: 0 },
            ni_mag: zkml_reduction::wipe::SecretVec::new(Vec::new()),
            ni_sgn: zkml_reduction::wipe::SecretVec::new(Vec::new()),
        }
    }
}

/// Releases cached A8 cast device/pinned scratch (called from `ak3_mem::trim_pool`
/// at proof end / OOM so 0 B device or pinned scratch stays live).
pub(crate) fn trim_scratch() {
    A8_SCRATCH.with(|cell| {
        if let Ok(mut sc) = cell.try_borrow_mut() {
            sc.cast_bad = None;
            sc.cast_bits = None;
            sc.cast_pin.release();
        }
    });
}

/// Per-layer trim: releases A8 cast device scratch while keeping the 2 MiB host
/// `PinCast` alive across layers (eliminates redundant `cudaHostAlloc`; released at
/// proof end via `trim_scratch`, G-12).
pub(crate) fn trim_device_scratch() {
    A8_SCRATCH.with(|cell| {
        if let Ok(mut sc) = cell.try_borrow_mut() {
            sc.cast_bad = None;
            sc.cast_bits = None;
        }
    });
}

thread_local! {
    static A8_SCRATCH: RefCell<A8Scratch> = RefCell::new(A8Scratch::default());
}

struct SliceScrub<'a, T: Copy> {
    buf: &'a mut [T],
    active: bool,
}

impl<T: Copy> Drop for SliceScrub<'_, T> {
    fn drop(&mut self) {
        if self.active {
            crate::gpu_pipeline::scrub_plain(self.buf);
        }
    }
}

pub const KEYS: &[&str] = &["sub.1to1.a8.wide_exp", "sub.1to1.a8.rope", "sub.1to1.a8.cast"];

// ---------------------------------------------------------------------------
// Test faults (`a8_gk_fallback`): one forced failure at a named stage.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(all(test, feature = "gk_test")), allow(dead_code))]
pub(crate) enum Stage {
    Upload,
    Launch,
    Flag,
    Download,
    Wrap,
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

/// Test knob: the size limits do not apply (the twin always answers).
#[cfg(test)]
pub(crate) mod cut {
    use std::cell::Cell;
    thread_local! { static OFF: Cell<bool> = const { Cell::new(false) }; }
    pub(crate) fn no_cutoff(on: bool) {
        OFF.with(|c| c.set(on));
    }
    pub(crate) fn cutoff_off() -> bool {
        OFF.with(|c| c.get())
    }
}

/// Size limits: sizes where the twin beat the pin body in a benchmark.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Cut {
    Tie,
    Residual,
    NumInt,
}

pub(crate) const TIE_MIN: usize = 1 << 27;
pub(crate) const RESIDUAL_MIN: usize = 1 << 20;
pub(crate) const NUM_INT_MAX: usize = 1 << 20;

/// Does the twin run for `n` elements at `c`?
pub(crate) fn twin_wins(c: Cut, n: usize) -> bool {
    #[cfg(test)]
    if cut::cutoff_off() {
        return true;
    }
    match c {
        Cut::Tie => n >= TIE_MIN,
        Cut::Residual => n >= RESIDUAL_MIN,
        Cut::NumInt => n <= NUM_INT_MAX,
    }
}

/// `Err` when a test forced a fault at `s`. Free in a production build.
#[inline]
pub(crate) fn fault(s: Stage) -> DevResult<()> {
    #[cfg(all(test, feature = "gk_test"))]
    if fault::hit(s) {
        // A pending launch error too, so the hook's clear is tested.
        // SAFETY: no arguments; a test-only kernel launch.
        let _ = unsafe { ffi::zkml_1to1_a8_test_bad_launch() };
        return Err(DevErr::Cuda { rc: -90 - s as i32, at: "a8 test fault" });
    }
    let _ = s;
    Ok(())
}

/// A test-forced device error flag: the real flag write, by a test kernel.
#[inline]
fn fault_flag(err: &mut DevBuf<u32>) -> DevResult<()> {
    #[cfg(all(test, feature = "gk_test"))]
    if fault::hit(Stage::Flag) {
        // SAFETY: `err` is a live 1-element device buffer.
        let rc = unsafe { ffi::zkml_1to1_a8_test_force_flag(err.ptr_mut() as *mut u32) };
        return cuda(rc, "a8 test flag");
    }
    let _ = err;
    Ok(())
}

// ---------------------------------------------------------------------------
// Shared helpers.
// ---------------------------------------------------------------------------

#[inline]
pub(crate) fn cuda(rc: i32, at: &'static str) -> DevResult<()> {
    if rc == 0 { Ok(()) } else { Err(DevErr::Cuda { rc, at }) }
}

/// `true` when a 1-element flag buffer is non-zero.
fn flag_set(err: &DevBuf<u32>) -> DevResult<bool> {
    fault(Stage::Download)?;
    Ok(err.download()?.first().copied().unwrap_or(1) != 0)
}

/// The input on the device: the pin's own handle, else an upload of its values.
pub(crate) fn input_view(p: &mut GpuPipeline, x: &DeviceResident<B>) -> DevResult<DevView<B>> {
    fault(Stage::Upload)?;
    if let Some(v) = mirror::from_resident(x) {
        if v.len() == x.len() {
            return Ok(v);
        }
    }
    let up = if x.is_absent() {
        let h = p.materialize(x);
        DevBuf::upload(&h, Class::Work)?
    } else {
        let h = x.host_view();
        if h.len() != x.len() {
            return Err(DevErr::Shape("a8: input has no host values"));
        }
        DevBuf::upload(h, Class::Work)?
    };
    Ok(up.view())
}

/// The host values of `x`, for the gate-mode oracle.
pub(crate) fn host_of(p: &mut GpuPipeline, x: &DeviceResident<B>) -> Vec<B> {
    if x.is_absent() { p.materialize(x) } else { x.host_view().to_vec() }
}

/// Takes a device pointer from an entry: a resident `GpuMatrix` of `n` u64.
fn wrap(ptr: *mut u64, n: usize) -> DevResult<GpuMatrix> {
    if ptr.is_null() {
        return Err(DevErr::Cuda { rc: -30, at: "a8: null output" });
    }
    let gm = GpuMatrix::from_device(ptr as usize, n);
    fault(Stage::Wrap)?;
    Ok(gm)
}

fn wrap_secret(ptr: *mut u64, n: usize) -> DevResult<GpuMatrix> {
    if ptr.is_null() {
        return Err(DevErr::Cuda { rc: -30, at: "a8: null output" });
    }
    let gm = GpuMatrix::from_device_secret(ptr as usize, n);
    fault(Stage::Wrap)?;
    Ok(gm)
}

fn download_b(gm: &GpuMatrix) -> DevResult<Vec<B>> {
    fault(Stage::Download)?;
    let u = gm.download_u64().map_err(|rc| DevErr::Cuda { rc, at: "a8: output download" })?;
    Ok(crate::backend::conv_from_u64_inplace(u))
}

/// Gate mode: `Err` and one line with the first bad index on a mismatch.
pub(crate) fn gate_check<T: PartialEq>(site: &'static str, dev: &[T], pin: &[T]) -> DevResult<()> {
    if dev.len() != pin.len() {
        eprintln!("[1TO1-GATE] site={site} len dev={} pin={}", dev.len(), pin.len());
        return Err(DevErr::Shape("gate mismatch"));
    }
    if let Some(i) = dev.iter().zip(pin).position(|(a, b)| a != b) {
        eprintln!("[1TO1-GATE] site={site} first_bad={i} of {}", dev.len());
        return Err(DevErr::Shape("gate mismatch"));
    }
    Ok(())
}

/// Runs one twin: `None` after a clear when the device path fails.
pub(crate) fn run<T>(pr: &mut TwinProbe, key: &'static str, f: impl FnOnce() -> DevResult<T>) -> Option<T> {
    let r = pr.try_dev(|| crate::profile::timed(key, f));
    if r.is_none() {
        let _ = ffi::clear_error();
    }
    r
}

// ---------------------------------------------------------------------------
// Wide-exp.
// ---------------------------------------------------------------------------

fn wcfg(c: &WideExpConfig) -> model::WexpCfg {
    model::WexpCfg {
        digit_bits: c.digit_bits,
        num_digits: c.num_digits,
        frac_bits: c.frac_bits,
        out_frac_bits: c.out_frac_bits,
    }
}

/// The flat chain table `t[j * 2^db + d]`, each digit table checked.
pub(crate) fn flat_tables(tables: &WideExpTables<B>) -> DevResult<Vec<u64>> {
    let c = &tables.cfg;
    if c.digit_bits == 0 || c.digit_bits > 30 || tables.int_tables.len() != c.num_digits as usize {
        return Err(DevErr::Shape("a8: wide-exp tables"));
    }
    let w = 1usize << c.digit_bits;
    let mut flat = Vec::with_capacity(w * tables.int_tables.len());
    for t in &tables.int_tables {
        if t.len() != w {
            return Err(DevErr::Shape("a8: wide-exp table width"));
        }
        flat.extend_from_slice(t);
    }
    Ok(flat)
}

/// Device wide-exp of `sc` (`rows x cols`); the open-only flag picks cf.
pub(crate) fn dev_wide_exp(
    sc: &DevView<B>,
    flat: &[u64],
    dec: model::WexpCfg,
    chain: model::WexpCfg,
    rows: usize,
    cols: usize,
) -> DevResult<GpuMatrix> {
    let cf = crate::v4_route::flag_open_only("ZKML_1TO1_A8_WEXP_CF");
    dev_wide_exp_form(sc, flat, dec, chain, rows, cols, cf, None)
}

#[cfg(test)]
thread_local! {
    static WEXP_LAUNCHES: std::cell::Cell<(u32, u32)> = const { std::cell::Cell::new((0, 0)) };
}

/// Tests: the launches of (gather, cf) entry points of a8_wexp.cu on this thread.
#[cfg(test)]
pub(crate) fn wexp_launches() -> (u32, u32) {
    WEXP_LAUNCHES.with(|c| c.get())
}

#[cfg(test)]
fn wexp_count(cf: bool) {
    WEXP_LAUNCHES.with(|c| {
        let (g, f) = c.get();
        c.set(if cf { (g, f + 1) } else { (g + 1, f) });
    });
}

/// `cf`: constant-flow kernel, else gather. `cut` (tests): 1 prefix length.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dev_wide_exp_form(
    sc: &DevView<B>,
    flat: &[u64],
    dec: model::WexpCfg,
    chain: model::WexpCfg,
    rows: usize,
    cols: usize,
    cf: bool,
    cut: Option<(usize, u32)>,
) -> DevResult<GpuMatrix> {
    let n = rows.checked_mul(cols).ok_or(DevErr::Shape("a8: wide-exp shape"))?;
    if n == 0 || sc.len() != n || rows > i32::MAX as usize {
        return Err(DevErr::Shape("a8: wide-exp shape"));
    }
    if chain.digit_bits == 0 || chain.digit_bits > 30 || chain.out_frac_bits > 127 {
        return Err(DevErr::Shape("a8: wide-exp chain config"));
    }
    if flat.len() != (chain.num_digits as usize) << chain.digit_bits {
        return Err(DevErr::Shape("a8: wide-exp table size"));
    }
    // The public prefix lengths come from the table that is uploaded.
    let lens = if cf {
        if let Some(why) = super::wexp_cf::cf_refusal(flat, chain.num_digits, chain.digit_bits) {
            return Err(DevErr::Shape(why));
        }
        let mut l = super::wexp_cf::prefix_lens(flat, chain.num_digits, chain.digit_bits)
            .ok_or(DevErr::Shape("a8: wide-exp cf table size"))?;
        if let Some((j, v)) = cut {
            l[j] = v;
        }
        Some(l)
    } else {
        None
    };
    let p2 = model::pow2(i32::try_from(dec.frac_bits).unwrap_or(i32::MAX)).ok_or(DevErr::Shape("a8: wide-exp frac"))?;
    let cap = dec.num_digits.wrapping_mul(dec.digit_bits);
    let tab = DevBuf::<u64>::upload(flat, Class::Work)?;
    let mut err = DevBuf::<u32>::zeroed(1, Class::Work)?;
    fault(Stage::Launch)?;
    let mut out: *mut u64 = std::ptr::null_mut();
    // SAFETY: device buffers of the checked length; `l` is a live host array of 16.
    let rc = unsafe {
        match &lens {
            Some(l) => ffi::zkml_1to1_a8_wexp_cf(
                sc.ptr(),
                rows as i64,
                cols as i64,
                p2,
                cap,
                tab.ptr(),
                chain.digit_bits,
                chain.num_digits,
                chain.out_frac_bits,
                l.as_ptr(),
                err.ptr_mut() as *mut u32,
                &mut out,
                Stream::main().raw(),
            ),
            None => ffi::zkml_1to1_a8_wexp(
                sc.ptr(),
                rows as i64,
                cols as i64,
                p2,
                cap,
                tab.ptr(),
                chain.digit_bits,
                chain.num_digits,
                chain.out_frac_bits,
                err.ptr_mut() as *mut u32,
                &mut out,
                Stream::main().raw(),
            ),
        }
    };
    cuda(rc, "a8: wide-exp kernel")?;
    #[cfg(test)]
    wexp_count(lens.is_some());
    if cf {
        // Public shape only; the counter of the open rows reads it.
        eprintln!("[A8-WEXP-CF] launches=1 rows={rows} cols={cols}");
    }
    let gm = wrap_secret(out, n)?;
    fault_flag(&mut err)?;
    if flag_set(&err)? {
        return Err(DevErr::Shape("delta capacity"));
    }
    Ok(gm)
}

/// `ZKML_FWD_LAZY_EXP`: the forward keeps the exp output on the device. Needs
/// `ZKML_WIT_DEV=2`; the startup screen refuses any other setting by name.
pub(crate) fn lazy_exp(gate: bool, flag: bool, wit_dev: u8) -> bool {
    flag && wit_dev == 2 && !gate
}

pub(crate) fn wide_exp_twin(
    p: &mut GpuPipeline,
    scaled: &DeviceResident<B>,
    tables: &WideExpTables<B>,
    cfg: &WideExpConfig,
    rows: usize,
    cols: usize,
    lazy: bool,
) -> DevResult<DeviceResident<B>> {
    wide_exp_twin_form(p, scaled, tables, cfg, rows, cols, lazy, false)
}

/// `private`: the input must already have a device view; no host copy and no upload of secret scores.
#[allow(clippy::too_many_arguments)]
pub(crate) fn wide_exp_twin_form(
    p: &mut GpuPipeline,
    scaled: &DeviceResident<B>,
    tables: &WideExpTables<B>,
    cfg: &WideExpConfig,
    rows: usize,
    cols: usize,
    lazy: bool,
    private: bool,
) -> DevResult<DeviceResident<B>> {
    if rows.checked_mul(cols) != Some(scaled.len()) {
        return Err(DevErr::Shape("a8: wide-exp shape"));
    }
    let flat = flat_tables(tables)?;
    let x = if private { input_view_private(scaled)? } else { input_view(p, scaled)? };
    let gm = {
        let _r = crate::nvtx::range("pf.wexp.dev");
        if private {
            dev_wide_exp_form(&x, &flat, wcfg(cfg), wcfg(&tables.cfg), rows, cols, true, None)?
        } else {
            dev_wide_exp(&x, &flat, wcfg(cfg), wcfg(&tables.cfg), rows, cols)?
        }
    };
    drop(x);
    let exp = if lazy {
        Vec::new()
    } else {
        let _r = crate::nvtx::range("pf.wexp.d2h");
        download_b(&gm)?
    };
    if crate::gpu1to1::flags::gate_mode() {
        let hv = host_of(p, scaled);
        let mut pin = Vec::with_capacity(hv.len());
        for i in 0..rows {
            let (_m, d) = crate::wide_exp::score_deltas(&hv[i * cols..(i + 1) * cols], cfg);
            pin.extend(d.into_iter().map(|d| B::from(tables.exp_fixed_from_delta(d))));
        }
        gate_check("sub.1to1.a8.wide_exp", &exp, &pin)?;
    }
    // A lazy buffer is absent: a host read goes through materialize or refuses.
    let r = p.adopt_device(gm, exp, lazy);
    if lazy {
        p.mark_origin(&r, "exp");
    }
    Ok(r)
}

/// Under hiding a twin error aborts by name with 1 fixed text: it takes no fault, so no fault or score value can reach it.
pub(crate) fn private_wexp_result(r: Option<DeviceResident<B>>) -> DeviceResident<B> {
    match r {
        Some(v) => v,
        None => super::hiding_abort("a8 wide_exp", "the twin failed"),
    }
}

/// The input of a private call on the device, as it is: a buffer with no device view aborts (no copy).
pub(crate) fn input_view_private(x: &DeviceResident<B>) -> DevResult<DevView<B>> {
    match mirror::from_resident(x) {
        Some(v) if v.len() == x.len() => Ok(v),
        _ => Err(DevErr::Shape("a8: private input has no device view")),
    }
}

/// The kernel's capacity check is a zero mask at 64 digit bits or more; below that it can fire on the secret scores.
pub(crate) fn private_cap_ok(cfg: &WideExpConfig) -> bool {
    cfg.num_digits.checked_mul(cfg.digit_bits).is_some_and(|c| c >= 64)
}

/// Under hiding the twin runs only with the cf flag, the lazy exp, a table the kernel takes and a capacity of 64 bits.
pub(crate) fn private_call_ok(cf: bool, lazy: bool, table_ok: bool, cap_ok: bool) -> bool {
    cf && lazy && table_ok && cap_ok
}

/// The private call: the cf twin with the exp kept on the device, or the refusal (the host form runs).
/// The public checks decide before any launch; after them a twin error aborts by name, never a fallback.
#[allow(clippy::too_many_arguments)]
pub(crate) fn private_wide_exp(
    p: &mut GpuPipeline,
    scaled: &DeviceResident<B>,
    tables: &WideExpTables<B>,
    cfg: &WideExpConfig,
    rows: usize,
    cols: usize,
    cf: bool,
    lazy: bool,
) -> Option<DeviceResident<B>> {
    let table_ok = flat_tables(tables)
        .map(|f| super::wexp_cf::cf_refusal(&f, tables.cfg.num_digits, tables.cfg.digit_bits).is_none())
        .unwrap_or(false);
    if !private_call_ok(cf, lazy, table_ok, private_cap_ok(cfg) && private_cap_ok(&tables.cfg)) {
        super::flags::wexp_refusal(true);
        return None;
    }
    let mut pr = TwinProbe::new_private("sub.1to1.a8.wide_exp");
    let r = pr.try_dev(|| {
        crate::profile::timed("sub.1to1.a8.wide_exp", || wide_exp_twin_form(p, scaled, tables, cfg, rows, cols, true, true))
    });
    drop(pr);
    Some(private_wexp_result(r))
}

/// H33 (`gpu_pipeline.rs`, `wide_exp_resident`, after the `res.wide_exp` scope).
pub fn hook_wide_exp(
    p: &mut GpuPipeline,
    scaled: &DeviceResident<B>,
    tables: &WideExpTables<B>,
    cfg: &WideExpConfig,
    rows: usize,
    cols: usize,
) -> Option<DeviceResident<B>> {
    if p.is_timing_only() {
        return None;
    }
    // One value of the lazy decision for the gate and for the call (gate mode never runs under hiding).
    let lazy = lazy_exp(
        crate::gpu1to1::flags::gate_mode(),
        crate::v4_route::flag_open_only("ZKML_FWD_LAZY_EXP"),
        zkml_reduction::runtime::wit_dev_mode(),
    );
    if super::fwd5::hiding_on() {
        let cf = crate::v4_route::flag_open_only("ZKML_1TO1_A8_WEXP_CF");
        return private_wide_exp(p, scaled, tables, cfg, rows, cols, cf, lazy);
    }
    let mut pr = TwinProbe::new("sub.1to1.a8.wide_exp");
    run(&mut pr, "sub.1to1.a8.wide_exp", || wide_exp_twin(p, scaled, tables, cfg, rows, cols, lazy))
}

// ---------------------------------------------------------------------------
// RoPE.
// ---------------------------------------------------------------------------

type Spec = zkml_reduction::rope::RopeSpec;

struct RopeEntry {
    spec: Arc<Spec>,
    cos: DevBuf<B>,
    sin: DevBuf<B>,
}

/// Device (cos, sin) tables keyed by the memo's `Arc`, which the entry holds.
static ROPE_TABLES: Mutex<Vec<RopeEntry>> = Mutex::new(Vec::new());
const ROPE_CACHE_MAX: usize = 8;

/// Device RoPE of `x` with the tables of `spec`; returns the new buffer.
pub(crate) fn dev_rope(x: &DevView<B>, spec: &Arc<Spec>, cols: usize) -> DevResult<GpuMatrix> {
    let n = x.len();
    if n == 0 || cols < 2 || cols % 2 != 0 || n % cols != 0 || spec.cos.len() != n || spec.sin.len() != n {
        return Err(DevErr::Shape("a8: rope shape"));
    }
    let mut g = ROPE_TABLES.lock().map_err(|_| DevErr::Shape("a8: rope cache poisoned"))?;
    let hit = g.iter().position(|e| Arc::ptr_eq(&e.spec, spec));
    let idx = match hit {
        Some(i) => i,
        None => {
            fault(Stage::Upload)?;
            let cos = DevBuf::upload(&spec.cos, Class::Persist)?;
            let sin = DevBuf::upload(&spec.sin, Class::Persist)?;
            if g.len() >= ROPE_CACHE_MAX {
                g.clear();
            }
            g.push(RopeEntry { spec: Arc::clone(spec), cos, sin });
            g.len() - 1
        }
    };
    let e = &g[idx];
    fault(Stage::Launch)?;
    let mut out: *mut u64 = std::ptr::null_mut();
    // SAFETY: x, cos and sin are live device buffers of n elements.
    let rc = unsafe {
        ffi::zkml_1to1_a8_rope(x.ptr(), e.cos.ptr(), e.sin.ptr(), n as i64, &mut out, Stream::main().raw())
    };
    cuda(rc, "a8: rope kernel")?;
    wrap(out, n)
}

fn rope_twin(
    p: &mut GpuPipeline,
    x: &DeviceResident<B>,
    rope_cfg: &RopeConfig,
    n_row_vars: usize,
    n_col_vars: usize,
    absent: bool,
) -> DevResult<DeviceResident<B>> {
    if n_row_vars >= 40 || n_col_vars >= 40 {
        return Err(DevErr::Shape("a8: rope shape"));
    }
    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col_vars);
    if x.len() != rows * cols {
        return Err(DevErr::Shape("a8: rope shape"));
    }
    let spec = rope_cfg.spec();
    let xv = input_view(p, x)?;
    let gm = dev_rope(&xv, &spec, cols)?;
    drop(xv);
    let gate = crate::gpu1to1::flags::gate_mode();
    let y = if !absent || gate { download_b(&gm)? } else { Vec::new() };
    if gate {
        let m = crate::matmul::Matrix::new(host_of(p, x), n_row_vars, n_col_vars);
        let pin = crate::rope::rope_apply(rope_cfg, &m).evals;
        gate_check("sub.1to1.a8.rope", &y, &pin)?;
    }
    let mirror = if absent { Vec::new() } else { y };
    Ok(p.adopt_device(gm, mirror, absent))
}

/// H33 (`rope_resident`, after the `res.rope` scope). `absent` is the pin's own
/// `self.out_absent()`.
pub fn hook_rope(
    p: &mut GpuPipeline,
    x: &DeviceResident<B>,
    rope_cfg: &RopeConfig,
    n_row_vars: usize,
    n_col_vars: usize,
    absent: bool,
) -> Option<DeviceResident<B>> {
    if p.is_timing_only() {
        return None;
    }
    let mut pr = TwinProbe::new("sub.1to1.a8.rope");
    run(&mut pr, "sub.1to1.a8.rope", || rope_twin(p, x, rope_cfg, n_row_vars, n_col_vars, absent))
}

// ---------------------------------------------------------------------------
// Cast.
// ---------------------------------------------------------------------------

pub(crate) struct CastTable {
    pub(crate) fmt: model::QFmt,
    pub(crate) host: Vec<B>,
    pub(crate) dev: DevBuf<B>,
}

/// Per format: the embedding table `T::from_bits(b).to_field::<B>()`, both sides.
static CAST_TABLES: Mutex<Vec<CastTable>> = Mutex::new(Vec::new());

fn cast_fmt<T: crate::dyadic::Dyadic>() -> Option<model::QFmt> {
    let t = TypeId::of::<T>();
    if t == TypeId::of::<crate::fp8::Fp8>() {
        Some(model::QFmt::Fp8)
    } else if t == TypeId::of::<crate::bf16::Bf16>() {
        Some(model::QFmt::Bf16)
    } else {
        None
    }
}

/// Runs `f` on the cached table of `T`'s format, building it on first use.
pub(crate) fn with_cast_table<T: crate::dyadic::Dyadic, R>(
    fmt: model::QFmt,
    f: impl FnOnce(&CastTable) -> DevResult<R>,
) -> DevResult<R> {
    let mut g = CAST_TABLES.lock().map_err(|_| DevErr::Shape("a8: cast cache poisoned"))?;
    let idx = match g.iter().position(|e| e.fmt == fmt) {
        Some(i) => i,
        None => {
            let host: Vec<B> = (0..1u32 << fmt.table_bits()).map(|b| T::from_bits(b).to_field::<B>()).collect();
            let dev = DevBuf::upload(&host, Class::Persist)?;
            g.push(CastTable { fmt, host, dev });
            g.len() - 1
        }
    };
    f(&g[idx])
}

/// Device cast of `v`, writing packed bits (1 or 2 B each) into caller-owned `out_bytes`.
/// `Err(Shape("cast decode"))` when an element fails the 62-bit decode.
fn dev_cast_into(
    v: &DevView<B>,
    fmt: model::QFmt,
    table: &DevBuf<B>,
    wide_frac: u32,
    target_frac: u32,
    out_bytes: &mut [u8],
) -> DevResult<GpuMatrix> {
    let n = v.len();
    let nbytes = if fmt == model::QFmt::Fp8 { 1 } else { 2 };
    if n == 0 || table.len() != 1usize << fmt.table_bits() || out_bytes.len() != n.saturating_mul(nbytes) {
        return Err(DevErr::Shape("a8: cast shape"));
    }
    let p2 = model::pow2(i32::try_from(wide_frac).unwrap_or(i32::MAX)).ok_or(DevErr::Shape("a8: cast frac"))?;
    let exp2 = (target_frac as i32).wrapping_neg();
    let dev_fmt = model::dev_fmt(fmt, crate::fp8::grid());
    fault(Stage::Upload)?;
    // WF: an fp8 cast may write its codes into the caller's secret buffer.
    let dest = if fmt == model::QFmt::Fp8 { crate::gpu1to1::wf::dest_for(n) } else { None };
    let mut bits = DevBuf::<u8>::alloc(if dest.is_some() { 0 } else { n * nbytes }, Class::Work)?;
    let bits_ptr = dest.map_or(bits.ptr_mut() as *mut u8, |p| p as *mut u8);
    let mut bad = DevBuf::<u64>::upload(&[u64::MAX], Class::Work)?;
    fault(Stage::Launch)?;
    let mut out: *mut u64 = std::ptr::null_mut();
    // SAFETY: v has n elements, table 2^table_bits, bits n * nbytes, bad 1.
    let rc = unsafe {
        ffi::zkml_1to1_a8_cast(
            v.ptr(),
            n as i64,
            p2,
            exp2,
            dev_fmt,
            table.ptr(),
            bits_ptr,
            bad.ptr_mut(),
            &mut out,
            Stream::main().raw(),
        )
    };
    cuda(rc, "a8: cast kernel")?;
    let gm = wrap(out, n)?;
    #[cfg(all(test, feature = "gk_test"))]
    if fault::hit(Stage::Flag) {
        return Err(DevErr::Shape("cast decode"));
    }
    fault(Stage::Download)?;
    let mut bad_h = [0u64; 1];
    crate::gpu1to1::ak3_mem::note_d2h(8);
    bad.download_into_slice_on(&mut bad_h, Stream::main())?;
    if bad_h[0] != u64::MAX {
        return Err(DevErr::Shape("cast decode"));
    }
    match dest {
        None => {
            crate::gpu1to1::ak3_mem::note_d2h(out_bytes.len());
            bits.download_into_slice_on(out_bytes, Stream::main())?
        }
        Some(p) => {
            crate::gpu1to1::ak3_mem::note_d2h(n);
            let pinned = (n >= (1 << 18) && crate::gpu_ntt::xfer_pinned()) as i32;
            // SAFETY: p holds n codes written by the kernel above (synced); out_bytes has n bytes.
            let rc = unsafe {
                crate::gpu1to1::k2_ffi::zkml_1to1_k2_d2h_by(
                    out_bytes.as_mut_ptr() as *mut _,
                    p as *const _,
                    n,
                    Stream::main().raw(),
                    pinned,
                )
            };
            cuda(rc, "a8: cast code download")?;
            crate::gpu1to1::wf::dest_written();
        }
    }
    Ok(gm)
}

/// Device cast of `v`: (re-embedded field buffer, packed bits, 1 or 2 B each).
/// `Err(Shape("cast decode"))` when an element fails the 62-bit decode.
pub(crate) fn dev_cast(
    v: &DevView<B>,
    fmt: model::QFmt,
    table: &DevBuf<B>,
    wide_frac: u32,
    target_frac: u32,
) -> DevResult<(GpuMatrix, Vec<u8>)> {
    let n = v.len();
    let nbytes = if fmt == model::QFmt::Fp8 { 1 } else { 2 };
    let want = n.checked_mul(nbytes).ok_or(DevErr::Shape("a8: cast shape"))?;
    if n == 0 {
        return Err(DevErr::Shape("a8: cast shape"));
    }
    let mut b = vec![0u8; want];
    let gm = dev_cast_into(v, fmt, table, wide_frac, target_frac, &mut b)?;
    Ok((gm, b))
}

/// The host values of a device cast: `q` (the format values) and, unless the
/// mirror is absent, the re-embedded field values. Same bytes as the serial map.
fn cast_host_values<T: crate::dyadic::Dyadic>(
    fmt: model::QFmt,
    bytes: &[u8],
    table: &[B],
    absent: bool,
) -> (Vec<T>, Vec<B>) {
    use rayon::prelude::*;
    let mask = table.len() - 1;
    let wide = fmt == model::QFmt::Bf16;
    const CH: usize = 1 << 14;
    const FP8_CH: usize = 1 << 14;
    if !wide {
        let lut: [T; 256] = core::array::from_fn(|b| T::from_bits(b as u32));
        let len = bytes.len();
        let mut q: Vec<T> = Vec::with_capacity(len);
        let q_sp = &mut q.spare_capacity_mut()[..len];
        // Parallelize >= 32 KiB FP8 casts (covers 256 KiB attention head casts).
        if len >= (1 << 15) {
            q_sp.par_chunks_mut(FP8_CH).zip(bytes.par_chunks(FP8_CH)).for_each(|(dst, src)| {
                for (slot, &b) in dst.iter_mut().zip(src) {
                    slot.write(lut[b as usize]);
                }
            });
        } else {
            for (slot, &b) in q_sp.iter_mut().zip(bytes) {
                slot.write(lut[b as usize]);
            }
        }
        // SAFETY: every slot in `0..len` was initialized above.
        unsafe { q.set_len(len); }
        let mirror: Vec<B> = if absent {
            Vec::new()
        } else {
            let mut m: Vec<B> = Vec::with_capacity(len);
            let m_sp = &mut m.spare_capacity_mut()[..len];
            if len >= (1 << 15) {
                m_sp.par_chunks_mut(FP8_CH).zip(bytes.par_chunks(FP8_CH)).for_each(|(dst, src)| {
                    for (slot, &b) in dst.iter_mut().zip(src) {
                        slot.write(table[b as usize & mask]);
                    }
                });
            } else {
                for (slot, &b) in m_sp.iter_mut().zip(bytes) {
                    slot.write(table[b as usize & mask]);
                }
            }
            // SAFETY: every slot in `0..len` was initialized above.
            unsafe { m.set_len(len); }
            m
        };
        return (q, mirror);
    }
    let n = bytes.len() / 2;
    let mut q: Vec<T> = Vec::with_capacity(n);
    let q_sp = &mut q.spare_capacity_mut()[..n];
    if n >= (1 << 16) {
        q_sp.par_chunks_mut(CH).zip(bytes.par_chunks(2 * CH)).for_each(|(dst, src)| {
            for (slot, ch) in dst.iter_mut().zip(src.chunks_exact(2)) {
                let b = ch[0] as u32 | ((ch[1] as u32) << 8);
                slot.write(T::from_bits(b));
            }
        });
    } else {
        for (slot, ch) in q_sp.iter_mut().zip(bytes.chunks_exact(2)) {
            let b = ch[0] as u32 | ((ch[1] as u32) << 8);
            slot.write(T::from_bits(b));
        }
    }
    // SAFETY: every slot in `0..n` was initialized above.
    unsafe { q.set_len(n); }
    let mirror: Vec<B> = if absent {
        Vec::new()
    } else {
        let mut m: Vec<B> = Vec::with_capacity(n);
        let m_sp = &mut m.spare_capacity_mut()[..n];
        if n >= (1 << 16) {
            m_sp.par_chunks_mut(CH).zip(bytes.par_chunks(2 * CH)).for_each(|(dst, src)| {
                for (slot, ch) in dst.iter_mut().zip(src.chunks_exact(2)) {
                    let b = ch[0] as usize | ((ch[1] as usize) << 8);
                    slot.write(table[b & mask]);
                }
            });
        } else {
            for (slot, ch) in m_sp.iter_mut().zip(bytes.chunks_exact(2)) {
                let b = ch[0] as usize | ((ch[1] as usize) << 8);
                slot.write(table[b & mask]);
            }
        }
        // SAFETY: every slot in `0..n` was initialized above.
        unsafe { m.set_len(n); }
        m
    };
    (q, mirror)
}

/// Fast single-sync device cast using thread-local `A8Scratch` (`cast_bad`,
/// `cast_bits`, and `cast_pin` for async D2H of `bad` + `bits` in 1 sync).
fn dev_cast_scratch<T: crate::dyadic::Dyadic>(
    sc: &mut A8Scratch,
    v: &DevView<B>,
    fmt: model::QFmt,
    t: &CastTable,
    wide_frac: u32,
    target_frac: u32,
    absent: bool,
    hiding: bool,
) -> DevResult<(GpuMatrix, Vec<T>, Vec<B>)> {
    let n = v.len();
    let nbytes = if fmt == model::QFmt::Fp8 { 1 } else { 2 };
    let want = n.checked_mul(nbytes).ok_or(DevErr::Shape("a8: cast shape"))?;
    if n == 0 || t.dev.len() != 1usize << fmt.table_bits() {
        return Err(DevErr::Shape("a8: cast shape"));
    }
    let p2 = model::pow2(i32::try_from(wide_frac).unwrap_or(i32::MAX)).ok_or(DevErr::Shape("a8: cast frac"))?;
    let exp2 = (target_frac as i32).wrapping_neg();
    let dev_fmt = model::dev_fmt(fmt, crate::fp8::grid());
    fault(Stage::Upload)?;
    let st = Stream::main();
    if sc.cast_bad.is_none() {
        sc.cast_bad = Some(DevBuf::<u64>::alloc(1, Class::Work)?);
    }
    let bad_ptr = match sc.cast_bad.as_mut() {
        Some(b) => b.ptr_mut(),
        None => return Err(DevErr::Shape("a8: cast bad")),
    };
    // SAFETY: `bad_ptr` is a 1-u64 device allocation; 0xFF x 8 == u64::MAX.
    let rc_ms = unsafe {
        crate::gpu1to1::k2_ffi::zkml_1to1_k2_memset_async(bad_ptr as *mut _, 0xFF, 8, st.raw())
    };
    cuda(rc_ms, "a8: cast bad memset")?;
    let dest = if fmt == model::QFmt::Fp8 { crate::gpu1to1::wf::dest_for(n) } else { None };
    let mut big_bits: Option<DevBuf<u8>> = None;
    let bits_ptr: *mut u8 = if let Some(p) = dest {
        p as *mut u8
    } else if want <= A8_CAST_PIN_MAX {
        if sc.cast_bits.as_ref().map_or(true, |b| b.len() < want) {
            sc.cast_bits = Some(DevBuf::<u8>::alloc(want.max(1 << 18), Class::Secret)?);
        }
        match sc.cast_bits.as_mut() {
            Some(b) => b.ptr_mut() as *mut u8,
            None => return Err(DevErr::Shape("a8: cast bits")),
        }
    } else {
        let mut b = DevBuf::<u8>::alloc(want, Class::Secret)?;
        let ptr = b.ptr_mut() as *mut u8;
        big_bits = Some(b);
        ptr
    };
    fault(Stage::Launch)?;
    let out_bytes = n.checked_mul(std::mem::size_of::<u64>()).ok_or(DevErr::Shape("a8: cast shape"))?;
    let mut raw: *mut std::ffi::c_void = std::ptr::null_mut();
    // SAFETY: valid out pointer; freed via `GpuMatrix` or `zkml_1to1_k2_free` on error.
    let rc_alloc = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_malloc(&mut raw, out_bytes) };
    cuda(rc_alloc, "a8: cast out alloc")?;
    let out = raw as *mut u64;
    // SAFETY: v has n elements, bits n * nbytes, out n u64, bad 1 u64; enqueue-only on `st`.
    let rc = unsafe {
        ffi::zkml_1to1_fwdm_cast(
            v.ptr(),
            n as i64,
            p2,
            exp2,
            dev_fmt,
            bits_ptr,
            out,
            bad_ptr,
            st.raw(),
        )
    };
    if rc != 0 {
        // SAFETY: `raw` was just allocated by `zkml_1to1_k2_malloc`.
        let _ = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_free(raw) };
        cuda(rc, "a8: cast kernel")?;
    }
    let gm = wrap(out, n)?;
    #[cfg(all(test, feature = "gk_test"))]
    if fault::hit(Stage::Flag) {
        return Err(DevErr::Shape("cast decode"));
    }
    fault(Stage::Download)?;
    // Fast single-sync pinned D2H path for <= 2 MiB casts (1,536/1,728 calls).
    if want <= A8_CAST_PIN_MAX {
        if let Some(pin) = sc.cast_pin.ensure(64 + want) {
            let mut guard = PinSliceScrub { ptr: pin, len: 64 + want, active: hiding, st, synced: false };
            crate::gpu1to1::ak3_mem::note_d2h(8);
            crate::gpu1to1::ak3_mem::note_d2h(want);
            // SAFETY: `pin` holds `64 + want` pinned host bytes; copies run on `st`.
            let rc1 = unsafe {
                crate::gpu1to1::k2_ffi::zkml_1to1_k2_copy_async(pin as *mut _, bad_ptr as *const _, 8, 2, st.raw())
            };
            cuda(rc1, "a8: cast bad d2h")?;
            // SAFETY: `pin + 64` holds `want` pinned host bytes; `bits_ptr` holds `want` bytes.
            let rc2 = unsafe {
                crate::gpu1to1::k2_ffi::zkml_1to1_k2_copy_async(
                    pin.add(64) as *mut _,
                    bits_ptr as *const _,
                    want,
                    2,
                    st.raw(),
                )
            };
            cuda(rc2, "a8: cast bits d2h")?;
            st.sync()?;
            guard.synced = true;
            // SAFETY: `st.sync()` landed both D2H copies into `pin`.
            let bad_h = unsafe { std::ptr::read_unaligned(pin as *const u64) };
            if bad_h != u64::MAX {
                drop(guard);
                return Err(DevErr::Shape("cast decode"));
            }
            if dest.is_some() {
                crate::gpu1to1::wf::dest_written();
            }
            // SAFETY: `pin + 64 .. pin + 64 + want` holds the landed code bytes.
            let code_slice = unsafe { std::slice::from_raw_parts(pin.add(64), want) };
            let (q, mirror) = cast_host_values::<T>(fmt, code_slice, &t.host, absent);
            drop(guard);
            return Ok((gm, q, mirror));
        }
    }
    // Large cast (> 2 MiB) or pageable fallback: queue async `bad` D2H into pinned
    // slot before `bits` D2H (which syncs `st`), keeping 1 GPU sync total.
    if sc.cast_bytes.len() < want {
        sc.cast_bytes = zkml_reduction::wipe::SecretVec::new(vec![0u8; want]);
    }
    let mut g = SliceScrub { buf: &mut sc.cast_bytes[..want], active: hiding };
    if let Some(pin) = sc.cast_pin.ensure(64) {
        let mut pin_g = PinSliceScrub { ptr: pin, len: 8, active: true, st, synced: false };
        crate::gpu1to1::ak3_mem::note_d2h(8);
        // SAFETY: `pin` holds >= 64 pinned host bytes; `bad_ptr` holds 8 bytes.
        let rc1 = unsafe {
            crate::gpu1to1::k2_ffi::zkml_1to1_k2_copy_async(pin as *mut _, bad_ptr as *const _, 8, 2, st.raw())
        };
        cuda(rc1, "a8: cast bad d2h")?;
        if let Some(p) = dest {
            crate::gpu1to1::ak3_mem::note_d2h(n);
            let pinned = (n >= (1 << 18) && crate::gpu_ntt::xfer_pinned()) as i32;
            // SAFETY: `p` holds `n` codes written on `st`; `g.buf` has `n` bytes.
            let rc = unsafe {
                crate::gpu1to1::k2_ffi::zkml_1to1_k2_d2h_by(g.buf.as_mut_ptr() as *mut _, p as *const _, n, st.raw(), pinned)
            };
            cuda(rc, "a8: cast code download")?;
        } else if let Some(b) = big_bits.as_ref() {
            crate::gpu1to1::ak3_mem::note_d2h(want);
            b.download_into_slice_on(g.buf, st)?;
        } else if let Some(b) = sc.cast_bits.as_ref() {
            crate::gpu1to1::ak3_mem::note_d2h(want);
            // SAFETY: `b` holds >= `want` bytes written on `st`; `g.buf` has `want` bytes.
            let rc = unsafe {
                crate::gpu1to1::k2_ffi::zkml_1to1_k2_d2h_by(g.buf.as_mut_ptr() as *mut _, b.ptr() as *const _, want, st.raw(), 0)
            };
            cuda(rc, "a8: cast bits download")?;
        }
        pin_g.synced = true;
        // SAFETY: both `d2h_by` and `download_into_slice_on` synced `st`.
        let bad_h = unsafe { std::ptr::read_unaligned(pin as *const u64) };
        drop(pin_g);
        if bad_h != u64::MAX {
            drop(g);
            return Err(DevErr::Shape("cast decode"));
        }
        if dest.is_some() {
            crate::gpu1to1::wf::dest_written();
        }
    } else {
        let mut bad_h = [0u64; 1];
        crate::gpu1to1::ak3_mem::note_d2h(8);
        if let Some(b) = sc.cast_bad.as_ref() {
            b.download_into_slice_on(&mut bad_h, st)?;
        }
        if bad_h[0] != u64::MAX {
            drop(g);
            return Err(DevErr::Shape("cast decode"));
        }
        if let Some(p) = dest {
            crate::gpu1to1::ak3_mem::note_d2h(n);
            let pinned = (n >= (1 << 18) && crate::gpu_ntt::xfer_pinned()) as i32;
            // SAFETY: `p` holds `n` codes written on `st`; `g.buf` has `n` bytes.
            let rc = unsafe {
                crate::gpu1to1::k2_ffi::zkml_1to1_k2_d2h_by(g.buf.as_mut_ptr() as *mut _, p as *const _, n, st.raw(), pinned)
            };
            cuda(rc, "a8: cast code download")?;
            crate::gpu1to1::wf::dest_written();
        } else if let Some(b) = big_bits.as_ref() {
            crate::gpu1to1::ak3_mem::note_d2h(want);
            b.download_into_slice_on(g.buf, st)?;
        } else if let Some(b) = sc.cast_bits.as_ref() {
            crate::gpu1to1::ak3_mem::note_d2h(want);
            // SAFETY: `b` holds >= `want` bytes written on `st`; `g.buf` has `want` bytes.
            let rc = unsafe {
                crate::gpu1to1::k2_ffi::zkml_1to1_k2_d2h_by(g.buf.as_mut_ptr() as *mut _, b.ptr() as *const _, want, st.raw(), 0)
            };
            cuda(rc, "a8: cast bits download")?;
        }
    }
    let (q, mirror) = cast_host_values::<T>(fmt, g.buf, &t.host, absent);
    drop(g);
    Ok((gm, q, mirror))
}

fn cast_twin<T: crate::dyadic::Dyadic>(
    p: &mut GpuPipeline,
    c: &DeviceResident<B>,
    fmt: model::QFmt,
    wide_frac: u32,
    target_frac: u32,
    absent: bool,
) -> DevResult<(DeviceResident<B>, Vec<T>)> {
    let x = input_view(p, c)?;
    let nbytes = if fmt == model::QFmt::Fp8 { 1 } else { 2 };
    let want = x.len().checked_mul(nbytes).ok_or(DevErr::Shape("a8: cast shape"))?;
    let hiding = super::fwd5::hiding_on();
    let (gm, q, mirror) = with_cast_table::<T, _>(fmt, |t| {
        A8_SCRATCH.with(|cell| {
            if let Ok(mut sc) = cell.try_borrow_mut() {
                dev_cast_scratch::<T>(&mut sc, &x, fmt, t, wide_frac, target_frac, absent, hiding)
            } else {
                let mut fb = zkml_reduction::wipe::SecretVec::new(vec![0u8; want]);
                let gm = dev_cast_into(&x, fmt, &t.dev, wide_frac, target_frac, &mut fb)?;
                let (q, mirror) = cast_host_values::<T>(fmt, &fb, &t.host, absent);
                Ok((gm, q, mirror))
            }
        })
    })?;
    drop(x);
    if crate::gpu1to1::flags::gate_mode() {
        let hv = host_of(p, c);
        let pin = crate::cast::cast_values_scaled_checked::<B, T>(&hv, wide_frac, target_frac)
            .map_err(|_| DevErr::Shape("gate mismatch"))?;
        gate_check("sub.1to1.a8.cast", &q, &pin)?;
        let re: Vec<B> = pin.iter().map(|&v| v.to_field::<B>()).collect();
        let dev = download_b(&gm)?;
        gate_check("sub.1to1.a8.cast", &dev, &re)?;
    }
    Ok((p.adopt_device(gm, mirror, absent), q))
}

/// The cast's host-value side effects are on: the pin body must run.
fn cast_side_effects_on() -> bool {
    crate::cast_census::enabled() || zkml_reduction::runtime::flag("ZKML_FRAC_TRACE")
}

/// H33 (`cast_resident_scaled`, after the `res.cast` scope, before the lazy H2D
/// ledger line). `absent` is the pin's own `self.out_absent()`.
pub fn hook_cast<T: crate::dyadic::Dyadic>(
    p: &mut GpuPipeline,
    c: &DeviceResident<B>,
    wide_frac: u32,
    target_frac: u32,
    absent: bool,
) -> Option<(DeviceResident<B>, Vec<T>)> {
    if p.is_timing_only() || cast_side_effects_on() {
        return None;
    }
    let fmt = cast_fmt::<T>()?;
    let mut pr = TwinProbe::new("sub.1to1.a8.cast");
    run(&mut pr, "sub.1to1.a8.cast", || cast_twin::<T>(p, c, fmt, wide_frac, target_frac, absent))
}

fn cast_bf16_dev_twin(
    p: &mut GpuPipeline,
    c: &DeviceResident<B>,
    wide_frac: u32,
    target_frac: u32,
) -> DevResult<(DeviceResident<B>, crate::gpu1to1::wf_codes::Bf16DevCodes)> {
    let x = input_view(p, c)?;
    let n = x.len();
    let want = n.checked_mul(2).ok_or(DevErr::Shape("a8: cast shape"))?;
    let out_bytes = n.checked_mul(std::mem::size_of::<u64>()).ok_or(DevErr::Shape("a8: cast shape"))?;
    if n == 0 {
        return Err(DevErr::Shape("a8: cast shape"));
    }
    let p2 = model::pow2(i32::try_from(wide_frac).unwrap_or(i32::MAX)).ok_or(DevErr::Shape("a8: cast frac"))?;
    let exp2 = (target_frac as i32).wrapping_neg();
    let dev_fmt = model::dev_fmt(model::QFmt::Bf16, crate::fp8::grid());
    let st = Stream::main();
    // Class::Secret keeps scrub-on-drop (and hits s2pool's exact-size front-cache, G-12).
    let mut bits = DevBuf::<u8>::alloc(want, Class::Secret)?;
    let gm = A8_SCRATCH.with(|cell| -> DevResult<GpuMatrix> {
        let mut sc = cell.try_borrow_mut().map_err(|_| DevErr::Shape("a8: scratch busy"))?;
        if sc.cast_bad.is_none() {
            sc.cast_bad = Some(DevBuf::<u64>::alloc(1, Class::Work)?);
        }
        let bad_ptr = sc.cast_bad.as_mut().ok_or(DevErr::Shape("a8: cast bad"))?.ptr_mut();
        // SAFETY: `bad_ptr` is a 1-u64 device allocation; 0xFF x 8 == u64::MAX.
        let rc_ms = unsafe {
            crate::gpu1to1::k2_ffi::zkml_1to1_k2_memset_async(bad_ptr as *mut _, 0xFF, 8, st.raw())
        };
        cuda(rc_ms, "a8: cast bad memset")?;
        let mut raw: *mut std::ffi::c_void = std::ptr::null_mut();
        // SAFETY: valid out pointer; owned by `GpuMatrix` or freed on error below.
        let rc_alloc = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_malloc(&mut raw, out_bytes) };
        cuda(rc_alloc, "a8: cast out alloc")?;
        let out = raw as *mut u64;
        // SAFETY: `x`, `bits`, `out`, `bad_ptr` are valid device pointers; enqueue-only on `st`.
        let rc = unsafe {
            ffi::zkml_1to1_fwdm_cast(
                x.ptr(),
                n as i64,
                p2,
                exp2,
                dev_fmt,
                bits.ptr_mut() as *mut u8,
                out,
                bad_ptr,
                st.raw(),
            )
        };
        if rc != 0 {
            // SAFETY: `raw` was just allocated by `zkml_1to1_k2_malloc`.
            let _ = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_free(raw) };
            cuda(rc, "a8: cast kernel")?;
        }
        let gm = wrap(out, n)?;
        let bad_h = if let Some(pin) = sc.cast_pin.ensure(64) {
            let mut pin_g = PinSliceScrub { ptr: pin, len: 8, active: true, st, synced: false };
            crate::gpu1to1::ak3_mem::note_d2h(8);
            // SAFETY: `pin` holds >= 64 pinned bytes; `bad_ptr` holds 8 bytes on `st`.
            let rc1 = unsafe {
                crate::gpu1to1::k2_ffi::zkml_1to1_k2_copy_async(pin as *mut _, bad_ptr as *const _, 8, 2, st.raw())
            };
            cuda(rc1, "a8: cast bad d2h")?;
            st.sync()?;
            pin_g.synced = true;
            // SAFETY: `st.sync()` landed the 8-byte `bad` word into `pin`.
            let v = unsafe { std::ptr::read_unaligned(pin as *const u64) };
            drop(pin_g);
            v
        } else {
            let mut b = [0u64; 1];
            crate::gpu1to1::ak3_mem::note_d2h(8);
            sc.cast_bad.as_ref().ok_or(DevErr::Shape("a8: cast bad"))?.download_into_slice_on(&mut b, st)?;
            b[0]
        };
        if bad_h != u64::MAX {
            return Err(DevErr::Shape("cast decode"));
        }
        Ok(gm)
    })?;
    drop(x);
    Ok((p.adopt_device(gm, Vec::new(), true), crate::gpu1to1::wf_codes::Bf16DevCodes::from_dev_buf(bits, n)))
}

/// Device-resident BF16 cast keeping packed `u16` bit codes in `Class::Secret` device memory
/// (eliminates 16 MiB D2H, host `Vec<Bf16>` alloc/LUT/scrub, `pack4_bf16`, and 16 MiB H2D).
pub fn hook_cast_bf16_dev(
    p: &mut GpuPipeline,
    c: &DeviceResident<B>,
    wide_frac: u32,
    target_frac: u32,
) -> Option<(DeviceResident<B>, crate::gpu1to1::wf_codes::Bf16DevCodes)> {
    if p.is_timing_only() || cast_side_effects_on() || !p.skip_witness_oracle() || crate::gpu1to1::flags::gate_mode() {
        return None;
    }
    let mut pr = TwinProbe::new("sub.1to1.a8.cast");
    run(&mut pr, "sub.1to1.a8.cast", || cast_bf16_dev_twin(p, c, wide_frac, target_frac))
}

// ---------------------------------------------------------------------------
// Head tie, operand row L1 norm, gather operand, residual, num_int.
// ---------------------------------------------------------------------------

pub const R4_KEYS: &[&str] = &[
    "sub.1to1.a8.tie",
    "sub.1to1.a8.opedge",
    "sub.1to1.a8.gather",
    "sub.1to1.a8.residual",
    "sub.1to1.a8.num_int",
];

type E = crate::gpu1to1::core::E;

fn log2_exact(n: usize) -> Option<usize> {
    (n > 0 && n.is_power_of_two()).then(|| n.trailing_zeros() as usize)
}

/// `g[i] = eval_base_at_ext(logits[i * vocab..(i + 1) * vocab], r_v)` per row.
pub(crate) fn dev_tie(logits: &[B], r_v: &[E], s: usize, vocab: usize) -> DevResult<Vec<E>> {
    if s == 0 || log2_exact(vocab) != Some(r_v.len()) || s.checked_mul(vocab) != Some(logits.len()) {
        return Err(DevErr::Shape("a8: tie shape"));
    }
    fault(Stage::Upload)?;
    let st = Stream::main();
    // Pinned ring: no 4 GiB pageable host copy (page faults and 1 extra pass).
    let m = DevBuf::<B>::upload_on(logits, Class::Work, st)?.view();
    let eq = crate::gpu1to1::k3::eq(r_v, st)?.view();
    fault(Stage::Launch)?;
    let g = crate::gpu1to1::k3::restrict(&m, &eq, s, vocab, false, st)?;
    drop((m, eq));
    fault(Stage::Download)?;
    let g = g.download()?;
    if g.len() != s {
        return Err(DevErr::Shape("a8: tie download"));
    }
    Ok(g)
}

fn tie_twin(logits: &[B], r_v: &[E], s: usize, vocab: usize) -> DevResult<Vec<E>> {
    let g = dev_tie(logits, r_v, s, vocab)?;
    if crate::gpu1to1::flags::gate_mode() {
        let pin: Vec<E> = (0..s)
            .map(|i| zkml_reduction::sumcheck_ext::eval_base_at_ext(&logits[i * vocab..(i + 1) * vocab], r_v))
            .collect();
        gate_check("sub.1to1.a8.tie", &g, &pin)?;
    }
    Ok(g)
}

/// `head.sound.tie` (`src/resident/head/sound.rs`): the per-row restriction `g`
/// of the host logits. `prove_ext` and every absorb stay at the pin site.
pub fn hook_tie(p: &GpuPipeline, logits: &[B], r_v: &[E], s: usize, vocab: usize) -> Option<Vec<E>> {
    if p.is_timing_only() || !twin_wins(Cut::Tie, logits.len()) {
        return None;
    }
    let mut pr = TwinProbe::new("sub.1to1.a8.tie");
    run(&mut pr, "sub.1to1.a8.tie", || tie_twin(logits, r_v, s, vocab))
}

/// Device `operand_reading` (`src/resident/mlp/sound.rs`).
pub(crate) fn dev_opedge(
    q: &[crate::fp8::Fp8],
    fracs: &[u32],
    block: usize,
    tensor_frac: u32,
    operand_frac: u32,
    contract: usize,
) -> DevResult<crate::resident::mlp::sound::OperandReading> {
    let n = q.len();
    let chunk = if contract > 0 { contract } else { n };
    if n == 0 || block == 0 || n.div_ceil(block) > fracs.len() || n > i64::MAX as usize {
        return Err(DevErr::Shape("a8: opedge shape"));
    }
    let rows = n.div_ceil(chunk);
    let bits: Vec<u8> = if n >= (1 << 16) {
        use rayon::prelude::*;
        let mut out = vec![0u8; n];
        let ok = out
            .par_chunks_mut(1 << 16)
            .zip(q.par_chunks(1 << 16))
            .try_for_each(|(dst, src)| {
                for (d, t) in dst.iter_mut().zip(src) {
                    if t.exp > 15 || t.mantissa > 7 {
                        return Err(());
                    }
                    *d = crate::dyadic::Dyadic::to_bits(*t) as u8;
                }
                Ok(())
            });
        if ok.is_err() {
            return Err(DevErr::Shape("a8: opedge fp8 field out of range"));
        }
        out
    } else {
        let mut out = Vec::with_capacity(n);
        for t in q {
            if t.exp > 15 || t.mantissa > 7 {
                return Err(DevErr::Shape("a8: opedge fp8 field out of range"));
            }
            out.push(crate::dyadic::Dyadic::to_bits(*t) as u8);
        }
        out
    };
    fault(Stage::Upload)?;
    let dq = DevBuf::<u8>::upload(&bits, Class::Work)?;
    let df = DevBuf::<u32>::upload(&fracs[..n.div_ceil(block)], Class::Work)?;
    let mut sums = DevBuf::<u64>::alloc(2 * rows, Class::Work)?;
    let mut maxs = DevBuf::<u64>::alloc(2 * rows, Class::Work)?;
    fault(Stage::Launch)?;
    // SAFETY: dq holds n bytes, df ceil(n / block) u32, sums and maxs 2 * rows.
    let rc = unsafe {
        ffi::zkml_1to1_a8_opedge(
            dq.ptr() as *const u8,
            n as i64,
            df.ptr() as *const u32,
            block as i64,
            tensor_frac as i64,
            operand_frac as i64,
            chunk as i64,
            rows as i64,
            sums.ptr_mut(),
            maxs.ptr_mut(),
            Stream::main().raw(),
        )
    };
    cuda(rc, "a8: opedge kernel")?;
    fault(Stage::Download)?;
    let (s, m) = (sums.download()?, maxs.download()?);
    if s.len() != 2 * rows || m.len() != 2 * rows {
        return Err(DevErr::Shape("a8: opedge download"));
    }
    let u = |v: &[u64], r: usize| v[2 * r] as u128 | (v[2 * r + 1] as u128) << 64;
    let (mut max_m, mut row_l1) = (0u128, 0u128);
    for r in 0..rows {
        max_m = max_m.max(u(&m, r));
        row_l1 = row_l1.max(u(&s, r));
    }
    let bits = |x: u128| 128 - x.leading_zeros();
    Ok(crate::resident::mlp::sound::OperandReading {
        max_bits: bits(max_m),
        row_l1_bits: bits(row_l1),
        max_mag: max_m,
        row_l1,
    })
}

fn opedge_twin(
    q: &[crate::fp8::Fp8],
    fracs: &[u32],
    block: usize,
    tensor_frac: u32,
    operand_frac: u32,
    contract: usize,
) -> DevResult<crate::resident::mlp::sound::OperandReading> {
    let r = dev_opedge(q, fracs, block, tensor_frac, operand_frac, contract)?;
    if crate::gpu1to1::flags::gate_mode() {
        let pin = crate::resident::mlp::sound::operand_reading(q, fracs, block, tensor_frac, operand_frac, contract);
        gate_check("sub.1to1.a8.opedge", &[r], &[pin])?;
    }
    Ok(r)
}

/// `wit.opedge.rowl1` (`guard_operand_spread`): the same reading, on the device.
pub fn hook_opedge(
    q: &[crate::fp8::Fp8],
    fracs: &[u32],
    block: usize,
    tensor_frac: u32,
    operand_frac: u32,
    contract: usize,
) -> Option<crate::resident::mlp::sound::OperandReading> {
    let mut pr = TwinProbe::new("sub.1to1.a8.opedge");
    run(&mut pr, "sub.1to1.a8.opedge", || opedge_twin(q, fracs, block, tensor_frac, operand_frac, contract))
}

/// `gather_operand(ids, eq_weights(r_i), nv)` on the device: (handle, host copy).
pub(crate) fn dev_gather(ids: &[usize], r_i: &[E], n_vocab_vars: usize) -> DevResult<(GpuMatrix, Vec<E>)> {
    if n_vocab_vars >= 40 || log2_exact(ids.len()) != Some(r_i.len()) {
        return Err(DevErr::Shape("a8: gather shape"));
    }
    let v = 1usize << n_vocab_vars;
    if ids.iter().any(|&t| t >= v) {
        return Err(DevErr::Shape("a8: gather id out of vocab"));
    }
    let st = Stream::main();
    fault(Stage::Upload)?;
    let eq = crate::gpu1to1::k3::eq(r_i, st)?;
    let ids64: Vec<u64> = ids.iter().map(|&t| t as u64).collect();
    let di = DevBuf::<u64>::upload(&ids64, Class::Work)?;
    fault(Stage::Launch)?;
    let mut out: *mut u64 = std::ptr::null_mut();
    let ed = crate::gpu1to1::core::EXT_D;
    // SAFETY: di holds ids.len() ids below v, eq ids.len() E; out gets EXT_D v u64.
    let rc = unsafe { ffi::zkml_1to1_a8_gather(di.ptr(), ids.len() as i64, eq.ptr(), v as i64, &mut out, st.raw()) };
    cuda(rc, "a8: gather kernel")?;
    let gm = wrap(out, ed * v)?;
    fault(Stage::Download)?;
    let u = gm.download_u64().map_err(|rc| DevErr::Cuda { rc, at: "a8: gather download" })?;
    if u.len() != ed * v {
        return Err(DevErr::Shape("a8: gather download"));
    }
    let f: Vec<E> = crate::backend::conv_ext_from_u64(&u);
    Ok((gm, f))
}

fn gather_twin(
    p: &mut GpuPipeline,
    ids: &[usize],
    r_i: &[E],
    n_vocab_vars: usize,
) -> DevResult<DeviceResident<E>> {
    let (gm, f) = dev_gather(ids, r_i, n_vocab_vars)?;
    if crate::gpu1to1::flags::gate_mode() {
        let eq = crate::resident::reduce::eq_weights_ext(r_i);
        let pin = zkml_reduction::embed_scatter::gather_operand(ids, &eq, n_vocab_vars);
        gate_check("sub.1to1.a8.gather", &f, &pin)?;
    }
    Ok(p.adopt_device_ext(gm, f))
}

/// `prove.gather.operand` (`prove_embed_gather`): the resident operand `f`.
pub fn hook_gather(
    p: &mut GpuPipeline,
    ids: &[usize],
    r_i: &[E],
    n_vocab_vars: usize,
) -> Option<DeviceResident<E>> {
    if p.is_timing_only() {
        return None;
    }
    let mut pr = TwinProbe::new("sub.1to1.a8.gather");
    run(&mut pr, "sub.1to1.a8.gather", || gather_twin(p, ids, r_i, n_vocab_vars))
}

/// `a + b` elementwise in the field, both on the device: a new buffer.
pub(crate) fn dev_add(a: &DevView<B>, b: &DevView<B>) -> DevResult<GpuMatrix> {
    dev_add_class(a, b, false)
}

/// `secret`: the output is `Class::Secret` (zeroed before its free).
pub(crate) fn dev_add_class(a: &DevView<B>, b: &DevView<B>, secret: bool) -> DevResult<GpuMatrix> {
    let n = a.len();
    if n == 0 || b.len() != n {
        return Err(DevErr::Shape("a8: residual shape"));
    }
    fault(Stage::Launch)?;
    let mut out: *mut u64 = std::ptr::null_mut();
    // SAFETY: a and b are live device buffers of n elements.
    let rc = unsafe { ffi::zkml_1to1_a8_add(a.ptr(), b.ptr(), n as i64, &mut out, Stream::main().raw()) };
    cuda(rc, "a8: residual kernel")?;
    if secret { wrap_secret(out, n) } else { wrap(out, n) }
}

pub(crate) fn frac_trace_on() -> bool {
    zkml_reduction::runtime::flag("ZKML_FRAC_TRACE")
}

/// The class of the uploaded attention sum and of `x + attn`: Secret (zeroed before
/// its free) under a hiding profile, Work otherwise.
pub(crate) fn residual_class(hiding: bool) -> Class {
    if hiding { Class::Secret } else { Class::Work }
}

fn residual_twin(p: &mut GpuPipeline, x: &DeviceResident<B>, attn: &[B]) -> DevResult<DeviceResident<B>> {
    residual_twin_c(p, x, attn, residual_class(super::fwd5::hiding_on()))
}

pub(crate) fn residual_twin_c(p: &mut GpuPipeline, x: &DeviceResident<B>, attn: &[B], cls: Class) -> DevResult<DeviceResident<B>> {
    if x.len() != attn.len() {
        return Err(DevErr::Shape("a8: residual shape"));
    }
    let xv = input_view(p, x)?;
    fault(Stage::Upload)?;
    let av = DevBuf::<B>::upload(attn, cls)?.view();
    let gm = dev_add_class(&xv, &av, cls == Class::Secret)?;
    drop((xv, av));
    let y = download_b(&gm)?;
    if crate::gpu1to1::flags::gate_mode() {
        let hv = host_of(p, x);
        let pin: Vec<B> = hv.iter().zip(attn).map(|(&a, &b)| a + b).collect();
        gate_check("sub.1to1.a8.residual", &y, &pin)?;
    }
    Ok(p.adopt_device(gm, y, false))
}

/// `hst.residual`, attention arm (`faithful_inference.rs`): `x + attn`, adopted
/// as the pin's `adopt_resident_base` does (mirror kept, not absent).
pub fn hook_residual(p: &mut GpuPipeline, x: &DeviceResident<B>, attn: &[B]) -> Option<DeviceResident<B>> {
    if p.is_timing_only() || frac_trace_on() || !twin_wins(Cut::Residual, attn.len()) {
        return None;
    }
    let mut pr = TwinProbe::new("sub.1to1.a8.residual");
    crate::profile::timed("hst.residual", || run(&mut pr, "sub.1to1.a8.residual", || residual_twin(p, x, attn)))
}

/// `dyadic_ints` on the device: `None` (`Err`) on any refused element.
pub(crate) fn dev_num_int(v: &DevView<B>, frac: u32) -> DevResult<Vec<i128>> {
    let n = v.len();
    if n == 0 {
        return Err(DevErr::Shape("a8: num_int shape"));
    }
    let p2 = model::pow2(i32::try_from(frac).unwrap_or(i32::MAX)).ok_or(DevErr::Shape("a8: num_int frac"))?;
    let mut mag = DevBuf::<u64>::alloc(n, Class::Work)?;
    let mut sgn = DevBuf::<u8>::alloc(n, Class::Work)?;
    let mut bad = DevBuf::<u64>::upload(&[u64::MAX], Class::Work)?;
    fault(Stage::Launch)?;
    // SAFETY: v, mag and sgn hold n elements, bad one.
    let rc = unsafe {
        ffi::zkml_1to1_a8_decode(v.ptr(), n as i64, p2, mag.ptr_mut(), sgn.ptr_mut() as *mut u8, bad.ptr_mut(), Stream::main().raw())
    };
    cuda(rc, "a8: num_int kernel")?;
    #[cfg(all(test, feature = "gk_test"))]
    if fault::hit(Stage::Flag) {
        return Err(DevErr::Shape("num_int decode"));
    }
    fault(Stage::Download)?;
    let mut bad_h = [0u64; 1];
    crate::gpu1to1::ak3_mem::note_d2h(8);
    bad.download_into_slice_on(&mut bad_h, Stream::main())?;
    if bad_h[0] != u64::MAX {
        return Err(DevErr::Shape("num_int decode"));
    }
    let hiding = super::fwd5::hiding_on();
    let combine = |m: &[u64], s: &[u8]| -> Vec<i128> {
        if n >= (1 << 15) {
            use rayon::prelude::*;
            m.par_iter()
                .zip(s.par_iter())
                .with_min_len(1 << 14)
                .map(|(&m, &s)| if s != 0 { -(m as i128) } else { m as i128 })
                .collect()
        } else {
            m.iter().zip(s).map(|(&m, &s)| if s != 0 { -(m as i128) } else { m as i128 }).collect()
        }
    };
    A8_SCRATCH.with(|cell| {
        if let Ok(mut sc) = cell.try_borrow_mut() {
            if sc.ni_mag.len() < n {
                sc.ni_mag = zkml_reduction::wipe::SecretVec::new(vec![0u64; n]);
            }
            if sc.ni_sgn.len() < n {
                sc.ni_sgn = zkml_reduction::wipe::SecretVec::new(vec![0u8; n]);
            }
            let A8Scratch { ni_mag, ni_sgn, .. } = &mut *sc;
            let mut gm = SliceScrub { buf: &mut ni_mag[..n], active: hiding };
            let mut gs = SliceScrub { buf: &mut ni_sgn[..n], active: hiding };
            crate::gpu1to1::ak3_mem::note_d2h(8 * gm.buf.len());
            mag.download_into_slice_on(gm.buf, Stream::main())?;
            crate::gpu1to1::ak3_mem::note_d2h(gs.buf.len());
            sgn.download_into_slice_on(gs.buf, Stream::main())?;
            Ok(combine(gm.buf, gs.buf))
        } else {
            let mut m = zkml_reduction::wipe::SecretVec::new(vec![0u64; n]);
            let mut s = zkml_reduction::wipe::SecretVec::new(vec![0u8; n]);
            crate::gpu1to1::ak3_mem::note_d2h(8 * m.len());
            mag.download_into_slice_on(&mut m, Stream::main())?;
            crate::gpu1to1::ak3_mem::note_d2h(s.len());
            sgn.download_into_slice_on(&mut s, Stream::main())?;
            Ok(combine(&m, &s))
        }
    })
}

fn num_int_twin(p: &mut GpuPipeline, x: &DeviceResident<B>, frac: u32) -> DevResult<Vec<i128>> {
    let xv = input_view(p, x)?;
    let out = dev_num_int(&xv, frac)?;
    drop(xv);
    if crate::gpu1to1::flags::gate_mode() {
        let hv = host_of(p, x);
        let mut pin = Vec::with_capacity(hv.len());
        for &f in &hv {
            let (s, m) = crate::wide::decompose_exact_dyadic::<B>(f, frac, crate::scale::MANTISSA_BITS)
                .ok_or(DevErr::Shape("gate mismatch"))?;
            pin.push(if s { -(m as i128) } else { m as i128 });
        }
        gate_check("sub.1to1.a8.num_int", &out, &pin)?;
    }
    Ok(out)
}

/// `hst.num_int` (`faithful_inference.rs`): the exact integers of `x` at `frac`.
/// A refused element returns `None`, so the pin decodes and panics as before.
pub fn hook_num_int(p: &mut GpuPipeline, x: &DeviceResident<B>, frac: u32) -> Option<Vec<i128>> {
    if p.is_timing_only() || !twin_wins(Cut::NumInt, x.len()) {
        return None;
    }
    let mut pr = TwinProbe::new("sub.1to1.a8.num_int");
    crate::profile::timed("hst.num_int", || run(&mut pr, "sub.1to1.a8.num_int", || num_int_twin(p, x, frac)))
}

#[cfg(test)]
#[path = "tests/a8_pin_cast.rs"]
mod pin_cast_tests;
