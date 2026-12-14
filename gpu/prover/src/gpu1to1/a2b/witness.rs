//! The device witness (H22 body). Every step returns `DevResult`, so
//! the hook can fall back to the pin body at any point.

use super::{codes, desc, exc};
use crate::committed_cast_lean::{LeanParams, LeanWitness};
use crate::dyadic::Dyadic;
use crate::gpu1to1::a2b_ffi as ffi;
use crate::gpu1to1::core::{DevErr, DevResult, B};
use crate::gpu1to1::k2::{self, Class, DevBuf, Stream};
use crate::gpu1to1::mirror;
use rayon::prelude::*;

/// A forced fault point for the device fallback test (test builds only).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    None,
    Upload,
    Kernel,
    Download,
}

#[cfg(test)]
thread_local! {
    pub static FAULT: std::cell::Cell<Fault> = const { std::cell::Cell::new(Fault::None) };
}

fn fault(at: Fault) -> DevResult<()> {
    #[cfg(test)]
    if FAULT.with(|f| f.get()) == at {
        return Err(DevErr::Cuda { rc: -100, at: "a2b: forced test fault" });
    }
    let _ = at;
    Ok(())
}

/// The witness on the device; `Err` on any refusal or device error.
pub fn run<T: Dyadic>(wide: &[B], out: &[T], p: &LeanParams) -> DevResult<LeanWitness> {
    if !crate::gpu_dispatch::kernels_in_binary() {
        return Err(DevErr::NoKernels);
    }
    let d = desc::desc_for(p)?;
    let n = wide.len();
    if out.len() != n {
        return Err(DevErr::Shape("a2b: wide and out lengths differ"));
    }
    let table = codes::table_for::<T>(p)?;
    let code = codes::codes_for(out)?;
    let nc = d.n_cols as usize;

    fault(Fault::Upload)?;
    // `wide` is a temporary Vec of the caller, so it never enters the mirror.
    let wide_v = DevBuf::upload(wide, Class::Work)?;
    let code_d = DevBuf::upload(&code, Class::Work)?;
    let table_d = DevBuf::upload(&table[..], Class::Work)?;
    let mut cols_d = Vec::with_capacity(nc);
    for _ in 0..nc {
        cols_d.push(DevBuf::<B>::alloc(n, Class::Persist)?);
    }
    let ptrs: Vec<u64> = cols_d.iter_mut().map(|c| c.ptr_mut() as u64).collect();
    let ptrs_d = DevBuf::upload(&ptrs, Class::Work)?;
    let mut sat = DevBuf::<u8>::alloc(n.max(1), Class::Work)?;
    let mut flags = DevBuf::<u32>::alloc(2, Class::Work)?;

    fault(Fault::Kernel)?;
    // SAFETY: every pointer is a live device buffer of the length the entry
    // reads (n elements, table.len() entries, nc column pointers, 2 flags).
    let rc = unsafe {
        ffi::zkml_1to1_a2b_witness(
            wide_v.ptr(),
            code_d.ptr() as *const u32,
            table_d.ptr() as *const codes::A2bEntry,
            table.len() as u32,
            &d,
            n,
            ptrs_d.ptr() as *const *mut u64,
            sat.ptr_mut() as *mut u8,
            flags.ptr_mut() as *mut u32,
            Stream::main().raw(),
        )
    };
    if rc != 0 {
        return Err(DevErr::Cuda { rc, at: "a2b: witness kernel" });
    }
    let f = flags.download()?;
    let (nsat, refused) = match f.as_slice() {
        [a, b] => (*a, *b),
        _ => return Err(DevErr::Shape("a2b: flags length")),
    };
    if refused != 0 {
        return Err(DevErr::Shape("a2b: an element refused (the pin body refuses too)"));
    }

    fault(Fault::Download)?;
    let mut tmp = DevBuf::<u64>::alloc(n.max(1), Class::Work)?;
    let mut cols = Vec::with_capacity(nc);
    for c in &cols_d {
        cols.push(download_mont(c, &mut tmp)?);
    }
    let exceptions = exc::exceptions(nsat, &sat)?;
    let wit = LeanWitness { cols, exceptions };
    for (h, dv) in wit.cols.iter().zip(cols_d) {
        mirror::publish(h, dv);
    }
    Ok(wit)
}

/// One column to the host: Montgomery limbs on the device, no host multiply.
fn download_mont(c: &DevBuf<B>, tmp: &mut DevBuf<u64>) -> DevResult<Vec<B>> {
    let n = c.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    if tmp.len() < n {
        return Err(DevErr::Shape("a2b: download scratch too short"));
    }
    // SAFETY: `c` and `tmp` are live device buffers of at least n elements.
    let rc = unsafe { ffi::zkml_1to1_a2b_mont(c.ptr(), tmp.ptr_mut(), n, Stream::main().raw()) };
    if rc != 0 {
        return Err(DevErr::Cuda { rc, at: "a2b: montgomery kernel" });
    }
    let mut raw = crate::backend::d2h_dest::<u64>(n);
    // SAFETY: the n u64 of `raw` seen as their 8 n bytes; u64 has no padding.
    let bytes = unsafe { std::slice::from_raw_parts_mut(raw.as_mut_ptr() as *mut u8, n * 8) };
    k2::d2h_bytes(bytes, tmp.ptr() as *const std::ffi::c_void, "a2b: column download")?;
    Ok(raw.into_par_iter().with_min_len(1 << 14).map(|x| B::new_unchecked(ark_ff::BigInt([x]))).collect())
}
