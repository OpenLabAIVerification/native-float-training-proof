//! WF: the E4M3 codes of q and k as device handles (request row "WX s4").
//!
//! Layout: q is `[heads][S][d_head]`, k is `[kv][S][d_head]`, 1 byte per code,
//! row-major as `q_q` and `k_q`. The A8 cast kernel writes each head's codes
//! straight into its slice of one `Class::Secret` buffer (no copy, no extra
//! host step). The kernel ran on the main stream and synced before the handle
//! exists, so a reader on any stream sees complete data. The handle is valid
//! while any clone lives (the capture drops it with the layer); the last drop
//! zeroes the block. Ungated type, device parts under `cuda_kernels`.

use std::any::Any;
use std::sync::Arc;

/// A device-resident run of fp8 codes. Always `Class::Secret` memory.
#[derive(Clone)]
pub struct Fp8Codes {
    ptr: usize,
    len: usize,
    _owner: Arc<dyn Any + Send + Sync>,
}

impl Fp8Codes {
    /// Device pointer to the first code.
    pub fn ptr(&self) -> *const u8 {
        self.ptr as *const u8
    }
    /// Number of codes (bytes).
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[cfg(all(unix, feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]
    pub(crate) fn download_for_nano_m1(&self) -> Result<zkml_reduction::wipe::SecretVec<u8>, String> {
        let mut words = zkml_reduction::wipe::SecretVec::new(vec![0u8; self.len]);
        crate::gpu1to1::ak3_mem::note_secret_d2h();
        crate::gpu1to1::k2::d2h_bytes(&mut words, self.ptr().cast(), "Nano M1 FP8 capture")
            .map_err(|e| format!("Nano M1 FP8 capture: {e:?}"))?;
        Ok(words)
    }
}

/// The destination of the casts of one tensor kind in one layer.
pub struct CodeSet {
    per: usize,
    n: usize,
    hits: std::cell::Cell<usize>,
    #[cfg(feature = "cuda_kernels")]
    buf: Option<Arc<crate::gpu1to1::k2::DevBuf<u8>>>,
}

impl CodeSet {
    /// `n` parts of `per` codes each. No allocation when `on` is false or the
    /// build has no device code.
    pub fn new(n: usize, per: usize, on: bool) -> Self {
        #[cfg(feature = "cuda_kernels")]
        {
            use crate::gpu1to1::k2::{Class, DevBuf};
            let buf = if on && n > 0 && per > 0 {
                n.checked_mul(per).and_then(|t| DevBuf::<u8>::alloc(t, Class::Secret).ok()).map(Arc::new)
            } else {
                None
            };
            CodeSet { per, n, hits: std::cell::Cell::new(0), buf }
        }
        #[cfg(not(feature = "cuda_kernels"))]
        {
            let _ = on;
            CodeSet { per, n, hits: std::cell::Cell::new(0) }
        }
    }

    /// Runs `f` (an fp8 cast) so that, if the A8 twin serves it, its codes land
    /// in part `i`. Any other path (pin body, refusal) leaves the part unwritten.
    pub fn cast<R>(&self, i: usize, f: impl FnOnce() -> R) -> R {
        #[cfg(feature = "cuda_kernels")]
        if let Some(b) = self.buf.as_ref().filter(|_| i < self.n) {
            let g = crate::gpu1to1::wf::dest_scope(b.ptr() as usize + i * self.per, self.per);
            let r = f();
            if g.finish() {
                self.hits.set(self.hits.get() + 1);
            }
            return r;
        }
        let _ = i;
        f()
    }

    /// The handle, only when every part was written by the device twin.
    pub fn finish(self) -> Option<Fp8Codes> {
        #[cfg(feature = "cuda_kernels")]
        if self.hits.get() == self.n {
            let total = self.n * self.per;
            return self.buf.map(|b| Fp8Codes { ptr: b.ptr() as usize, len: total, _owner: b as Arc<dyn Any + Send + Sync> });
        }
        None
    }
}

static LIVE_BF16_DEV_CODES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static DOWNLOAD_BF16_FALLBACKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Number of live `Bf16DevCodes` owners (counted per backing allocation, not per clone).
pub fn bf16_dev_codes_live() -> usize {
    LIVE_BF16_DEV_CODES.load(std::sync::atomic::Ordering::Acquire)
}

/// Number of `Bf16DevCodes::download_bf16` host-fallback copies since process start.
pub fn bf16_dev_download_fallbacks() -> u64 {
    DOWNLOAD_BF16_FALLBACKS.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(feature = "cuda_kernels")]
struct Bf16DevBufOwner {
    _buf: crate::gpu1to1::k2::DevBuf<u8>,
}

#[cfg(feature = "cuda_kernels")]
impl Drop for Bf16DevBufOwner {
    fn drop(&mut self) {
        LIVE_BF16_DEV_CODES.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    }
}

/// Device-resident BF16 bit codes (`u16` little-endian per element) in `Class::Secret` memory.
/// Written directly by `zkml_1to1_fwdm_cast` on `Stream::main()` and synced before returning.
#[derive(Clone)]
pub struct Bf16DevCodes {
    ptr: usize,
    len: usize,
    _owner: Arc<dyn Any + Send + Sync>,
}

impl Bf16DevCodes {
    #[cfg(feature = "cuda_kernels")]
    pub(crate) fn from_dev_buf(buf: crate::gpu1to1::k2::DevBuf<u8>, elems: usize) -> Self {
        let len = elems.min(buf.len() / 2);
        let ptr = buf.ptr() as usize;
        LIVE_BF16_DEV_CODES.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        let owner = Bf16DevBufOwner { _buf: buf };
        Self { ptr, len, _owner: Arc::new(owner) as Arc<dyn Any + Send + Sync> }
    }

    /// Device pointer to the packed `u16` BF16 bit codes.
    pub fn ptr_u16(&self) -> *const u16 {
        self.ptr as *const u16
    }

    /// Number of BF16 elements.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Host fallback download (scrubbed `SecretVec` staging); counted and logged for G-12.
    #[cfg(feature = "cuda_kernels")]
    pub fn download_bf16(&self) -> Result<Vec<crate::bf16::Bf16>, i32> {
        use crate::gpu1to1::k2::Stream;
        DOWNLOAD_BF16_FALLBACKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        eprintln!("[1TO1-FALLBACK] bf16_dev_codes download_bf16 len={}", self.len);
        let mut raw = zkml_reduction::wipe::SecretVec::new(vec![0u16; self.len]);
        if self.len > 0 {
            let bytes = self.len * 2;
            crate::gpu1to1::ak3_mem::note_d2h(bytes);
            crate::gpu1to1::ak3_mem::note_secret_d2h();
            // SAFETY: `self.ptr` holds `self.len` synced `u16` BF16 codes; `raw` has `bytes` bytes.
            let rc = unsafe {
                crate::gpu1to1::k2_ffi::zkml_1to1_k2_d2h_by(
                    raw.as_mut_ptr() as *mut _,
                    self.ptr as *const _,
                    bytes,
                    Stream::main().raw(),
                    0,
                )
            };
            if rc != 0 {
                return Err(rc);
            }
        }
        use zkml_reduction::dyadic::Dyadic;
        Ok(raw.iter().map(|&u| crate::bf16::Bf16::from_bits(u32::from(u))).collect())
    }

    #[cfg(not(feature = "cuda_kernels"))]
    pub fn download_bf16(&self) -> Result<Vec<crate::bf16::Bf16>, i32> {
        DOWNLOAD_BF16_FALLBACKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(Vec::new())
    }
}
