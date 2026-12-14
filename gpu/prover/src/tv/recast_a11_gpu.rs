//! A11 (D9 = new, TV-C10) GPU FFI wrapper: master FP32 to OCP E4M3
//! scaled-field re-cast and exact RMSNorm gain embedding.
//! Author: Deepak Buddha.
//!
//! Wraps the constant-flow `sm_90` kernels in `cuda/tv/recast_a11.cu`
//! (`zkml_tv_recast_a11_dev`, `zkml_tv_recast_a11_gains_dev`,
//! `zkml_tv_recast_a11_verify_dev`, `zkml_tv_recast_a11_reset_status_dev`).
//! CPU twin: `zkml_reduction::tv::recast_a11_ref`.
//!
//! Security and privacy invariants:
//! - Device first (L-072): no host fallback on GPU entry points.
//! - The per-tensor scale `s_T` stays on device in [`A11DevScales`]; no secret
//!   scale is a kernel argument. Secret buffers are zeroed before release.
//! - Every weight, code and field buffer an entry point takes must be secret;
//!   a secret `A17DevBuf` has no host read path in a record build.
//! - Fail closed: an [`A11Status`] is reset once per pass, every launch adds
//!   its bad count, and [`A11Status::finish`] refuses any nonzero count. Its
//!   drop drains stream 0 first, so no launch writes a freed status word.

#[cfg(feature = "cuda_kernels")]
use std::ffi::c_void;
#[cfg(feature = "cuda_kernels")]
use std::os::raw::{c_int, c_longlong, c_ulonglong};
#[cfg(feature = "cuda_kernels")]
use std::ptr::null_mut;
#[cfg(feature = "cuda_kernels")]
use std::time::Instant;

use crate::tv::adamw_gpu::TensorSpec;
#[cfg(feature = "cuda_kernels")]
use crate::tv::scale_a17_gpu::A17DevBuf;
pub use zkml_reduction::tv::recast_a11_ref::{A11_MAX_SCALE, A11_MIN_SCALE_SAFE};

/// Refusal prefixes of the A11 GPU wrapper.
pub const NAME_A11_GPU: &str = "A11_GPU";
pub const NAME_A11_REFUSED: &str = "A11_GPU_REFUSED";

// Verifier flag bits matching `cuda/tv/recast_a11.cu`.
pub const A11_BAD_NONFINITE: u32 = 1;
pub const A11_BAD_CODE_NAN: u32 = 2;
pub const A11_BAD_SIGN: u32 = 4;
pub const A11_BAD_SAT: u32 = 8;
pub const A11_BAD_BRACKET: u32 = 16;
pub const A11_BAD_FIELD: u32 = 32;
pub const A11_BAD_SCALE: u32 = 64;

/// One tensor of the master order: word offset, word count, and whether it
/// is an RMSNorm gain (exact FP32 embedding) or a weight (E4M3 re-cast).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct A11Tensor {
    pub off: usize,
    pub len: usize,
    pub gain: bool,
}

/// The master-order layout of `specs` (the `ORACLE_MODEL` order of
/// `adamw_gpu::nano_model_specs`). A gain is a tensor without weight decay
/// whose name holds `norm`; any other mix is refused.
pub fn master_layout(specs: &[TensorSpec]) -> Result<Vec<A11Tensor>, String> {
    if specs.is_empty() {
        return Err(format!("{NAME_A11_GPU}: empty master layout"));
    }
    let mut out = Vec::with_capacity(specs.len());
    let mut off = 0usize;
    for s in specs {
        let named_gain = s.name.contains("norm");
        if named_gain == s.decay {
            return Err(format!("{NAME_A11_GPU}: tensor {} mixes gain name and decay={}", s.name, s.decay));
        }
        if s.len == 0 {
            return Err(format!("{NAME_A11_GPU}: tensor {} is empty", s.name));
        }
        out.push(A11Tensor { off, len: s.len, gain: named_gain });
        off = off.checked_add(s.len).ok_or_else(|| format!("{NAME_A11_GPU}: master length overflow"))?;
    }
    Ok(out)
}

/// Total words of a layout.
pub fn layout_words(lay: &[A11Tensor]) -> Result<usize, String> {
    let t = lay.last().ok_or_else(|| format!("{NAME_A11_GPU}: empty master layout"))?;
    t.off.checked_add(t.len).ok_or_else(|| format!("{NAME_A11_GPU}: master length overflow"))
}

#[cfg(feature = "cuda_kernels")]
unsafe extern "C" {
    fn zkml_tv_recast_a11_reset_status_dev(d_n_bad: *mut c_ulonglong, d_or_bad: *mut u32, st: *mut c_void) -> c_int;

    fn zkml_tv_recast_a11_dev(
        d_w: *const u32,
        d_code: *mut u8,
        d_field: *mut u64,
        d_s_t: *const c_int,
        d_n_bad: *mut c_ulonglong,
        n: c_longlong,
        mont: c_int,
        st: *mut c_void,
    ) -> c_int;

    fn zkml_tv_recast_a11_gains_dev(
        d_w: *const u32,
        d_field: *mut u64,
        d_n_bad: *mut c_ulonglong,
        n: c_longlong,
        mont: c_int,
        st: *mut c_void,
    ) -> c_int;

    fn zkml_tv_recast_a11_verify_dev(
        d_w: *const u32,
        d_code: *const u8,
        d_field: *const u64,
        d_s_t: *const c_int,
        d_n_bad: *mut c_ulonglong,
        d_or_bad: *mut u32,
        n: c_longlong,
        mont: c_int,
        st: *mut c_void,
    ) -> c_int;
}

#[cfg(feature = "cuda_kernels")]
fn sync_stream0(site: &str) -> Result<(), String> {
    // SAFETY: synchronizes legacy stream 0 with no pointer arguments.
    let rc = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_sync(null_mut()) };
    if rc != 0 {
        return Err(format!("{NAME_A11_GPU}::{site}: stream sync failed (rc={rc})"));
    }
    Ok(())
}

#[cfg(feature = "cuda_kernels")]
fn need_secret<T: crate::tv::scale_a17_gpu::A17DevWord>(site: &str, what: &str, b: &A17DevBuf<T>) -> Result<(), String> {
    if !b.is_secret() {
        return Err(format!("{NAME_A11_GPU}::{site}: {what} must be a secret buffer"));
    }
    Ok(())
}

#[cfg(feature = "cuda_kernels")]
fn span_ok(site: &str, cap: usize, off: usize, n: usize) -> Result<(), String> {
    if n == 0 {
        return Err(format!("{NAME_A11_GPU}::{site}: empty span"));
    }
    let end = off.checked_add(n).ok_or_else(|| format!("{NAME_A11_GPU}::{site}: span overflow"))?;
    if end > cap {
        return Err(format!("{NAME_A11_GPU}::{site}: span [{off}, {end}) past {cap}"));
    }
    i64::try_from(n).map_err(|_| format!("{NAME_A11_GPU}::{site}: span exceeds i64"))?;
    Ok(())
}

/// The device status pair of 1 A11 pass: bad-word count and OR of verifier flags.
#[cfg(feature = "cuda_kernels")]
pub struct A11Status {
    d_n_bad: A17DevBuf<u64>,
    d_or_bad: A17DevBuf<u32>,
}

#[cfg(feature = "cuda_kernels")]
impl A11Status {
    pub fn new() -> Result<Self, String> {
        let mut s = Self { d_n_bad: A17DevBuf::alloc(1, false)?, d_or_bad: A17DevBuf::alloc(1, false)? };
        s.reset()?;
        Ok(s)
    }

    /// Zero both words (once per pass; the launchers only add).
    pub fn reset(&mut self) -> Result<(), String> {
        // SAFETY: both pointers are live 1-word device allocations.
        let rc = unsafe { zkml_tv_recast_a11_reset_status_dev(self.d_n_bad.as_mut_ptr(), self.d_or_bad.as_mut_ptr(), null_mut()) };
        if rc != 0 {
            return Err(format!("{NAME_A11_GPU}: reset_status failed (rc={rc})"));
        }
        sync_stream0("reset")
    }

    /// `(n_bad, or_bad)` after a stream-0 sync.
    pub fn read(&self) -> Result<(u64, u32), String> {
        sync_stream0("read")?;
        Ok((self.d_n_bad.read_one(0)?, self.d_or_bad.read_one(0)?))
    }

    /// Refuse any bad word or flag of the pass.
    pub fn finish(&self, site: &str) -> Result<(), String> {
        let (n, or) = self.read()?;
        if n != 0 || or != 0 {
            return Err(format!("{NAME_A11_REFUSED}: {site}: {n} bad word(s), flags {or:#x}"));
        }
        Ok(())
    }
}

#[cfg(feature = "cuda_kernels")]
impl Drop for A11Status {
    fn drop(&mut self) {
        // In-flight launches still add to `d_n_bad`: drain stream 0 before the free.
        let _ = sync_stream0("drop");
    }
}

/// Secret per-tensor export scales `s_T` on device, 1 entry per master tensor
/// (gain entries are unused). The kernels validate `s_T in [-9, 126]`.
#[cfg(feature = "cuda_kernels")]
pub struct A11DevScales {
    d_s: A17DevBuf<i32>,
}

#[cfg(feature = "cuda_kernels")]
impl A11DevScales {
    pub fn alloc(n: usize) -> Result<Self, String> {
        let mut d_s = A17DevBuf::alloc(n, true)?;
        d_s.memset_prefix(n, 0)?;
        Ok(Self { d_s })
    }

    /// Scales the caller already holds on the host (public test vectors, or a
    /// debug row); a record run fills [`Self::as_mut_ptr`] on device.
    pub fn upload(s_t: &[i32]) -> Result<Self, String> {
        let mut d = Self::alloc(s_t.len())?;
        d.d_s.upload_prefix(s_t)?;
        Ok(d)
    }

    pub fn len(&self) -> usize {
        self.d_s.len()
    }

    pub fn is_empty(&self) -> bool {
        self.d_s.is_empty()
    }

    /// Device pointer for an on-device scale producer (no host read path).
    pub fn as_mut_ptr(&mut self) -> *mut i32 {
        self.d_s.as_mut_ptr()
    }

    fn ptr(&self, t: usize) -> Result<*const c_int, String> {
        if t >= self.d_s.len() {
            return Err(format!("{NAME_A11_GPU}: scale index {t} >= {}", self.d_s.len()));
        }
        // SAFETY: `t < len`, so the offset stays inside the allocation.
        Ok(unsafe { self.d_s.as_ptr().add(t) } as *const c_int)
    }
}

/// Re-cast `w[off .. off + n]` at scale entry `t` into `code[off ..]` and/or
/// `field[off ..]` (same offsets). Enqueue only; read `status` after.
#[cfg(feature = "cuda_kernels")]
#[allow(clippy::too_many_arguments)]
pub fn recast_span_dev(
    w: &A17DevBuf<u32>,
    off: usize,
    n: usize,
    scales: &A11DevScales,
    t: usize,
    code: Option<&mut A17DevBuf<u8>>,
    field: Option<&mut A17DevBuf<u64>>,
    mont: bool,
    status: &mut A11Status,
) -> Result<(), String> {
    span_ok("recast", w.len(), off, n)?;
    need_secret("recast", "w", w)?;
    if code.is_none() && field.is_none() {
        return Err(format!("{NAME_A11_GPU}: recast with no output"));
    }
    let d_code = match code {
        Some(c) => {
            span_ok("recast code", c.len(), off, n)?;
            need_secret("recast", "code", c)?;
            // SAFETY: bounds checked above.
            unsafe { c.as_mut_ptr().add(off) }
        }
        None => null_mut(),
    };
    let d_field = match field {
        Some(f) => {
            span_ok("recast field", f.len(), off, n)?;
            need_secret("recast", "field", f)?;
            // SAFETY: bounds checked above.
            unsafe { f.as_mut_ptr().add(off) }
        }
        None => null_mut(),
    };
    let d_s = scales.ptr(t)?;
    // SAFETY: every pointer is a live device allocation covering `n` words from `off`.
    let rc = unsafe {
        zkml_tv_recast_a11_dev(w.as_ptr().add(off), d_code, d_field, d_s, status.d_n_bad.as_mut_ptr(), n as c_longlong, c_int::from(mont), null_mut())
    };
    if rc != 0 {
        return Err(format!("{NAME_A11_GPU}: zkml_tv_recast_a11_dev failed (rc={rc})"));
    }
    Ok(())
}

/// Exact FP32-to-field embedding of gains `w[off .. off + n]` into `field[off ..]`.
#[cfg(feature = "cuda_kernels")]
pub fn gains_span_dev(w: &A17DevBuf<u32>, off: usize, n: usize, field: &mut A17DevBuf<u64>, mont: bool, status: &mut A11Status) -> Result<(), String> {
    span_ok("gains", w.len(), off, n)?;
    span_ok("gains field", field.len(), off, n)?;
    need_secret("gains", "w", w)?;
    need_secret("gains", "field", field)?;
    // SAFETY: both spans are bounds checked live device allocations.
    let rc = unsafe {
        zkml_tv_recast_a11_gains_dev(w.as_ptr().add(off), field.as_mut_ptr().add(off), status.d_n_bad.as_mut_ptr(), n as c_longlong, c_int::from(mont), null_mut())
    };
    if rc != 0 {
        return Err(format!("{NAME_A11_GPU}: zkml_tv_recast_a11_gains_dev failed (rc={rc})"));
    }
    Ok(())
}

/// GPU verifier arm over `(w, code, field)[off .. off + n]` at scale entry `t`.
#[cfg(feature = "cuda_kernels")]
#[allow(clippy::too_many_arguments)]
pub fn verify_span_dev(
    w: &A17DevBuf<u32>,
    off: usize,
    n: usize,
    scales: &A11DevScales,
    t: usize,
    code: &A17DevBuf<u8>,
    field: &A17DevBuf<u64>,
    mont: bool,
    status: &mut A11Status,
) -> Result<(), String> {
    span_ok("verify", w.len(), off, n)?;
    span_ok("verify code", code.len(), off, n)?;
    span_ok("verify field", field.len(), off, n)?;
    need_secret("verify", "w", w)?;
    need_secret("verify", "code", code)?;
    need_secret("verify", "field", field)?;
    let d_s = scales.ptr(t)?;
    // SAFETY: every span is a bounds checked live device allocation.
    let rc = unsafe {
        zkml_tv_recast_a11_verify_dev(
            w.as_ptr().add(off),
            code.as_ptr().add(off),
            field.as_ptr().add(off),
            d_s,
            status.d_n_bad.as_mut_ptr(),
            status.d_or_bad.as_mut_ptr(),
            n as c_longlong,
            c_int::from(mont),
            null_mut(),
        )
    };
    if rc != 0 {
        return Err(format!("{NAME_A11_GPU}: zkml_tv_recast_a11_verify_dev failed (rc={rc})"));
    }
    Ok(())
}

/// The re-cast master order on device: E4M3 codes (gains 0) and field cells.
#[cfg(feature = "cuda_kernels")]
pub struct A11Out {
    pub code: A17DevBuf<u8>,
    pub field: A17DevBuf<u64>,
    pub recast_ms: f64,
    pub verify_ms: f64,
    pub n_weight_words: usize,
    pub n_gain_words: usize,
}

/// Re-cast the whole master order `w` (layout of `specs`), then run the GPU
/// verifier arm over every weight tensor. Refuses on any bad word.
#[cfg(feature = "cuda_kernels")]
pub fn recast_master_dev(w: &A17DevBuf<u32>, specs: &[TensorSpec], scales: &A11DevScales, mont: bool) -> Result<A11Out, String> {
    let lay = master_layout(specs)?;
    let n = layout_words(&lay)?;
    need_secret("recast_master", "w", w)?;
    if w.len() != n {
        return Err(format!("{NAME_A11_GPU}: master has {} words, the layout {n}", w.len()));
    }
    if scales.len() != lay.len() {
        return Err(format!("{NAME_A11_GPU}: {} scales for {} tensors", scales.len(), lay.len()));
    }
    // `st` drops last: its drop drains stream 0 before any buffer is freed.
    let mut st = A11Status::new()?;
    let mut code = A17DevBuf::<u8>::alloc(n, true)?;
    let mut field = A17DevBuf::<u64>::alloc(n, true)?;
    code.memset_prefix(n, 0)?;
    field.memset_prefix(n, 0xA5)?;
    let t0 = Instant::now();
    for (t, x) in lay.iter().enumerate() {
        if x.gain {
            gains_span_dev(w, x.off, x.len, &mut field, mont, &mut st)?;
        } else {
            recast_span_dev(w, x.off, x.len, scales, t, Some(&mut code), Some(&mut field), mont, &mut st)?;
        }
    }
    st.finish("recast_master")?;
    let recast_ms = t0.elapsed().as_secs_f64() * 1e3;
    st.reset()?;
    let t1 = Instant::now();
    for (t, x) in lay.iter().enumerate().filter(|(_, x)| !x.gain) {
        verify_span_dev(w, x.off, x.len, scales, t, &code, &field, mont, &mut st)?;
    }
    st.finish("verify_master")?;
    let verify_ms = t1.elapsed().as_secs_f64() * 1e3;
    let n_gain_words = lay.iter().filter(|x| x.gain).map(|x| x.len).sum();
    Ok(A11Out { code, field, recast_ms, verify_ms, n_weight_words: n - n_gain_words, n_gain_words })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tv::adamw_gpu::{nano_model_specs, LLAMA_NANO_8M_PARAMS};
    use zkml_reduction::tv::recast_a11_ref as r;

    #[test]
    fn constants_match_the_cpu_twin() {
        assert_eq!((A11_MIN_SCALE_SAFE, A11_MAX_SCALE), (-9, 126));
        assert_eq!(r::NANO_TOTAL_PARAMS, LLAMA_NANO_8M_PARAMS);
        assert_eq!(r::NANO_WEIGHT_WORDS + r::NANO_NORM_GAIN_WORDS, r::NANO_TOTAL_PARAMS);
    }

    #[test]
    fn nano_master_layout_has_57_weights_and_17_gains() {
        let lay = master_layout(&nano_model_specs(8)).unwrap();
        assert_eq!(lay.len(), 74);
        let (g, wt): (Vec<&A11Tensor>, Vec<&A11Tensor>) = lay.iter().partition(|x| x.gain);
        assert_eq!((wt.len(), g.len()), (r::NANO_NUM_WEIGHT_TENSORS, r::NANO_NUM_NORM_GAINS));
        assert_eq!(wt.iter().map(|x| x.len).sum::<usize>(), r::NANO_WEIGHT_WORDS);
        assert_eq!(g.iter().map(|x| x.len).sum::<usize>(), r::NANO_NORM_GAIN_WORDS);
        assert_eq!(layout_words(&lay).unwrap(), r::NANO_TOTAL_PARAMS);
        for w in lay.windows(2) {
            assert_eq!(w[0].off + w[0].len, w[1].off);
        }
    }

    #[test]
    fn master_layout_refuses_a_mixed_or_empty_tensor() {
        let mut s = nano_model_specs(1);
        s[0].decay = false;
        assert!(master_layout(&s).unwrap_err().contains("mixes"));
        let mut s = nano_model_specs(1);
        let last = s.len() - 1;
        s[last].decay = true;
        assert!(master_layout(&s).unwrap_err().contains("mixes"));
        let mut s = nano_model_specs(1);
        s[1].len = 0;
        assert!(master_layout(&s).unwrap_err().contains("empty"));
        assert!(master_layout(&[]).unwrap_err().contains("empty master layout"));
    }

    #[test]
    fn layout_words_refuses_an_empty_or_overflowing_layout() {
        assert!(layout_words(&[]).unwrap_err().contains("empty master layout"));
        let t = A11Tensor { off: usize::MAX, len: 1, gain: false };
        assert!(layout_words(&[t]).unwrap_err().contains("overflow"));
        let t = A11Tensor { off: 7, len: 9, gain: true };
        assert_eq!(layout_words(&[t]).unwrap(), 16);
    }

    #[cfg(feature = "cuda_kernels")]
    #[test]
    fn ffi_signatures_match_cuda_recast_a11_abi() {
        let f_reset: unsafe extern "C" fn(*mut c_ulonglong, *mut u32, *mut c_void) -> c_int = zkml_tv_recast_a11_reset_status_dev;
        let f_cast: unsafe extern "C" fn(*const u32, *mut u8, *mut u64, *const c_int, *mut c_ulonglong, c_longlong, c_int, *mut c_void) -> c_int =
            zkml_tv_recast_a11_dev;
        let f_gain: unsafe extern "C" fn(*const u32, *mut u64, *mut c_ulonglong, c_longlong, c_int, *mut c_void) -> c_int = zkml_tv_recast_a11_gains_dev;
        let f_ver: unsafe extern "C" fn(*const u32, *const u8, *const u64, *const c_int, *mut c_ulonglong, *mut u32, c_longlong, c_int, *mut c_void) -> c_int =
            zkml_tv_recast_a11_verify_dev;
        assert_ne!(f_reset as usize, 0);
        assert_ne!(f_cast as usize, 0);
        assert_ne!(f_gain as usize, 0);
        assert_ne!(f_ver as usize, 0);
    }
}
