//! A2a block cast: the twin of `GpuPipeline::cast_resident_blocked`, the
//! per-block fp8 operand cast of the W_down GEMM. It reads the resident input,
//! quantizes and re-embeds on the device, and returns the operand resident
//! (built with `adopt_device`) plus the fp8 targets. It touches no transcript.

use super::{cuda, fault, ffi};
use crate::dyadic::Dyadic;
use crate::fp8::Fp8;
use crate::gpu1to1::core::{DevErr, DevResult, TwinProbe, B};
use crate::gpu1to1::k2::{Class, DevBuf, Stream};
use crate::gpu1to1::mirror::{self, DevView};
use crate::gpu_ntt::GpuMatrix;
use crate::gpu_pipeline::{DeviceResident, GpuPipeline};
use rayon::prelude::*;
use std::any::TypeId;

pub const KEY: &str = "sub.1to1.a2a.cast_blocked";

/// The cached range of the pin `wide::pow2` (it asserts `|e| < 1024`).
const POW2_LIM: i64 = 1024;

/// Host scalars and tables of one call.
pub(crate) struct CbPrep {
    pub p2: u64,
    /// `-fracs[b]`, the kernel's `int` bit for bit.
    pub bexp: Vec<u32>,
    /// `pow2(-(tensor_frac - fracs[b]))`, by the pin function.
    pub bfac: Vec<B>,
    /// `T::from_bits(c).to_field::<B>()` for every code `c`.
    pub table: Vec<B>,
}

/// `Err` where the pin asserts or its `pow2` would panic; else the tables.
pub(crate) fn prep<T: Dyadic>(
    n: usize,
    wide_frac: u32,
    fracs: &[u32],
    block: usize,
    tensor_frac: u32,
) -> DevResult<CbPrep> {
    if n == 0 || block == 0 || fracs.len() != n.div_ceil(block) {
        return Err(DevErr::Shape("a2a cb: block arity"));
    }
    if i64::from(wide_frac) >= POW2_LIM || i64::from(tensor_frac) >= POW2_LIM {
        return Err(DevErr::Shape("a2a cb: frac outside pow2"));
    }
    let mut bexp = Vec::with_capacity(fracs.len());
    let mut bfac = Vec::with_capacity(fracs.len());
    for &f in fracs {
        let d = i64::from(tensor_frac) - i64::from(f);
        if i64::from(f) >= POW2_LIM || d.abs() >= POW2_LIM {
            return Err(DevErr::Shape("a2a cb: block frac outside pow2"));
        }
        bexp.push((-(f as i32)) as u32);
        bfac.push(crate::wide::pow2::<B>(-(d as i32)));
    }
    let table = (0..256u32).map(|c| T::from_bits(c).to_field::<B>()).collect();
    let p2 = crate::spec_gl::to_u64(crate::wide::pow2::<B>(wide_frac as i32));
    Ok(CbPrep { p2, bexp, bfac, table })
}

/// The pin's own device copy of `c`, else an upload of its host mirror. An
/// absent input with no handle is refused: the pin then reports it.
fn input_view(c: &DeviceResident<B>) -> DevResult<DevView<B>> {
    if let Some(v) = mirror::from_resident(c) {
        if v.len() == c.len() {
            return Ok(v);
        }
    }
    if c.is_absent() {
        return Err(DevErr::Shape("a2a cb: absent input without a handle"));
    }
    let h = c.host_view();
    if h.len() != c.len() {
        return Err(DevErr::Shape("a2a cb: input has no host values"));
    }
    Ok(DevBuf::upload(h, Class::Work)?.view())
}

/// Gate mode: device codes and operand against the pin body.
#[allow(clippy::too_many_arguments)]
fn gate_check<T: Dyadic>(
    p: &mut GpuPipeline,
    c: &DeviceResident<B>,
    gm: &GpuMatrix,
    q: &[T],
    wide_frac: u32,
    fracs: &[u32],
    block: usize,
    tensor_frac: u32,
) -> DevResult<()> {
    let hv = if c.is_absent() { p.materialize(c) } else { c.host_view().to_vec() };
    let pin = crate::cast::cast_values_blocked_checked::<B, T>(&hv, wide_frac, fracs, block)
        .map_err(|_| DevErr::Shape("gate mismatch"))?;
    if let Some(i) = (0..pin.len().max(q.len())).find(|&i| pin.get(i) != q.get(i)) {
        eprintln!("[1TO1-GATE] site={KEY} codes first_bad={i} of {}", pin.len());
        return Err(DevErr::Shape("gate mismatch"));
    }
    let re = crate::cast::blocked_operand_field::<B, T>(&pin, fracs, block, tensor_frac);
    let dev = gm.download_u64().map_err(|rc| DevErr::Cuda { rc, at: "a2a cb: gate download" })?;
    let want = crate::backend::conv_to_u64(&re);
    if let Some(i) = (0..dev.len().max(want.len())).find(|&i| dev.get(i) != want.get(i)) {
        eprintln!("[1TO1-GATE] site={KEY} operand first_bad={i} of {}", want.len());
        return Err(DevErr::Shape("gate mismatch"));
    }
    Ok(())
}

/// The twin body: the device cast, then the output built with `adopt_device`
/// (one `fresh_id`, as the pin). Every `Err` comes before the output exists.
#[allow(clippy::too_many_arguments)]
pub(crate) fn twin<T: Dyadic>(
    p: &mut GpuPipeline,
    c: &DeviceResident<B>,
    wide_frac: u32,
    fracs: &[u32],
    block: usize,
    tensor_frac: u32,
    absent: bool,
) -> DevResult<(DeviceResident<B>, Vec<T>)> {
    if !crate::gpu_dispatch::kernels_in_binary() {
        return Err(DevErr::NoKernels);
    }
    let n = c.len();
    let fp8_grid = crate::gpu1to1::model::a2a::cb_dev_grid(crate::fp8::grid());
    let pr = prep::<T>(n, wide_frac, fracs, block, tensor_frac)?;
    let n64 = i64::try_from(n).map_err(|_| DevErr::Shape("a2a cb: n"))?;
    let b64 = i64::try_from(block).map_err(|_| DevErr::Shape("a2a cb: block"))?;
    fault(fault::CB_UPLOAD)?;
    let x = input_view(c)?;
    let d_bexp = DevBuf::<u32>::upload(&pr.bexp, Class::Work)?;
    let d_bfac = DevBuf::<B>::upload(&pr.bfac, Class::Work)?;
    let d_tab = DevBuf::<B>::upload(&pr.table, Class::Work)?;
    let mut d_codes = DevBuf::<u8>::alloc(n, Class::Work)?;
    let mut d_bad = DevBuf::<u64>::upload(&[u64::MAX], Class::Work)?;
    fault(fault::CB_LAUNCH)?;
    let mut out: *mut u64 = std::ptr::null_mut();
    // SAFETY: x holds n elements, bexp/bfac one per block, table 256, codes n,
    // bad 1; `out` receives a new device buffer that `from_device` then owns.
    let rc = unsafe {
        ffi::zkml_1to1_a2a_cast_blocked(
            x.ptr(),
            n64,
            pr.p2,
            b64,
            d_bexp.ptr() as *const i32,
            d_bfac.ptr(),
            d_tab.ptr(),
            d_codes.ptr_mut() as *mut u8,
            d_bad.ptr_mut(),
            &mut out,
            fp8_grid,
            Stream::main().raw(),
        )
    };
    cuda(rc, "a2a cb: kernel")?;
    if out.is_null() {
        return Err(DevErr::Cuda { rc: -30, at: "a2a cb: null output" });
    }
    let gm = GpuMatrix::from_device(out as usize, n);
    fault(fault::CB_FLAG)?;
    if d_bad.download()?.first().copied() != Some(u64::MAX) {
        return Err(DevErr::Shape("a2a cb: decode refused"));
    }
    fault(fault::CB_DOWNLOAD)?;
    let codes = d_codes.download()?;
    if codes.len() != n {
        return Err(DevErr::Shape("a2a cb: codes download"));
    }
    drop(x);
    let q: Vec<T> = codes.par_iter().map(|&b| T::from_bits(b as u32)).collect();
    if crate::gpu1to1::flags::gate_mode() {
        gate_check::<T>(p, c, &gm, &q, wide_frac, fracs, block, tensor_frac)?;
    }
    let mirror = if absent { Vec::new() } else { crate::cast::blocked_operand_field::<B, T>(&q, fracs, block, tensor_frac) };
    fault(fault::CB_WRAP)?;
    Ok((p.adopt_device(gm, mirror, absent), q))
}

/// The cast's host-value side effects are on: the pin body must run.
fn side_effects_on() -> bool {
    crate::cast_census::enabled() || zkml_reduction::runtime::flag("ZKML_FRAC_TRACE")
}

/// H38 (`cast_resident_blocked`, after the `res.cast` scope, before its probe).
/// `absent` is the pin's own `self.out_absent()`. `None`: the pin body runs and
/// makes its own refusal or panic. Fp8 only (the one production `T`). Lazy
/// mirror only: with it off the pin keeps the operand on the host
/// (`Backing::Host`), so a twin would hold device memory the pin does not.
#[allow(clippy::too_many_arguments)]
pub fn hook_cast_blocked<T: Dyadic>(
    p: &mut GpuPipeline,
    c: &DeviceResident<B>,
    wide_frac: u32,
    fracs: &[u32],
    block: usize,
    tensor_frac: u32,
    absent: bool,
) -> Option<(DeviceResident<B>, Vec<T>)> {
    let pin_device = p.skip_witness_oracle() && !p.is_timing_only();
    if TypeId::of::<T>() != TypeId::of::<Fp8>() || !pin_device || side_effects_on() {
        return None;
    }
    let mut probe = TwinProbe::new("sub.1to1.a2a.cast_blocked");
    let r = probe.try_dev(|| {
        crate::profile::timed("sub.1to1.a2a.cast_blocked", || {
            twin::<T>(p, c, wide_frac, fracs, block, tensor_frac, absent)
        })
    });
    match r {
        Some(v) => {
            if crate::gpu1to1::flags::gate_mode() {
                eprintln!("[1TO1-A2A-CB] n={} block={} blocks={}", c.len(), block, fracs.len());
            }
            Some(v)
        }
        None => {
            drop(probe);
            ffi::clear_error();
            None
        }
    }
}
