//! A17 (D12 = K1-7, `clamped_max_abs`) GPU FFI wrapper and scale-spread guard.
//! Author: Deepak Buddha.
//!
//! Wraps the zero-spill constant-flow `sm_90` kernels in `cuda/tv/scale_a17.cu`
//! (`zkml_tv_scale_a17_amax_dev`, `zkml_tv_scale_a17_clamp_dev`, and
//! `zkml_tv_scale_a17_verify_dev`).
//!
//! Security and privacy invariants:
//! - Device-first (L-072): no host fallback on GPU entry points.
//! - P0-2 (no clear `amax` on wire): tile `amax` words stay private on device
//!   inside [`A17DevScales`] (never exported to host or wire) and are scrubbed
//!   via `zkml_1to1_k2_memset` before release (`R-SC3`).
//! - Locked D12 = K1-7 clamp: every tile exponent is held to the UE8M0 range
//!   `[-126, 126]` (`clamp_126_rec`), and every operand row enforces
//!   `e >= e_max - 6` (per-operand spread `<= 6`, product spread `<= 12`).

#[cfg(feature = "cuda_kernels")]
use std::ffi::c_void;
#[cfg(feature = "cuda_kernels")]
use std::marker::PhantomData;
#[cfg(feature = "cuda_kernels")]
use std::os::raw::{c_int, c_longlong, c_ulonglong};
#[cfg(feature = "cuda_kernels")]
use std::ptr::null_mut;
#[cfg(feature = "cuda_kernels")]
use std::sync::atomic::{AtomicU64, Ordering};

use zkml_reduction::tv::scale_a17_ref::{
    self, A17Error, CLAMP_BINADES_PER_OP, MAX_PRODUCT_SPREAD_BINADES, TILE, UE8M0_MAX_EXP,
    UE8M0_MIN_EXP,
};

/// Tile width along the K axis (`128`, matching `cuda/tv/scale_a17.cu`).
pub const A17_TILE: usize = TILE;
/// Per-operand K1-7 clamp window (`e >= e_max - 6`, max per-operand spread `6`).
pub const A17_CLAMP_BINADES_PER_OP: i32 = CLAMP_BINADES_PER_OP;
/// Maximum product spread of `e_A + e_B` across K tiles (`<= 12` binades).
pub const A17_MAX_PRODUCT_SPREAD: i32 = MAX_PRODUCT_SPREAD_BINADES;
/// Sentinel below every finite `e_raw` (`-(1 << 20)` in `cuda/tv/scale_a17.cu`).
pub const A17_E_NONE: i32 = -(1 << 20);
/// Smallest active tile exponent (`clamp_126_rec`, UE8M0 byte 1).
pub const A17_UE8M0_MIN_EXP: i32 = UE8M0_MIN_EXP;
/// Largest active tile exponent (`clamp_126_rec`, UE8M0 byte 253).
pub const A17_UE8M0_MAX_EXP: i32 = UE8M0_MAX_EXP;

// Verifier flag bits matching `cuda/tv/scale_a17.cu` and `scale_a17_ref::twin`.
pub const A17_BAD_AMAX: u32 = 1;
pub const A17_BAD_NZ: u32 = 2;
pub const A17_BAD_INACTIVE_E: u32 = 4;
pub const A17_BAD_UPPER: u32 = 8;
pub const A17_BAD_FLOOR: u32 = 16;
pub const A17_BAD_LOWER: u32 = 32;
pub const A17_BAD_RANGE: u32 = 64;

/// Refusal prefixes for the GPU A17 wrapper.
pub const NAME_A17_GPU: &str = "A17_GPU";
pub const NAME_A17_NONFINITE: &str = "A17_NONFINITE_AMAX";
pub const NAME_A17_VERIFY_FAIL: &str = "A17_GPU_VERIFY_REFUSED";
pub const NAME_A17_SPREAD_CAP: &str = "A17_PRODUCT_SPREAD_EXCEEDS_12";
pub const NAME_A17_RANGE: &str = "A17_UE8M0_RANGE";

/// Validated tile geometry of a row-major FP32 matrix (`rows x k`, tiles `tile_rows x 128`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct A17TileShape {
    pub rows: usize,
    pub k: usize,
    pub tile_rows: usize,
}

impl A17TileShape {
    /// Validate `tile_rows in {1, 128}`, nonzero `k % 128 == 0`, nonzero `rows % tile_rows == 0`,
    /// and check index bounds for the `cuda/tv/scale_a17.cu` launch grid.
    pub fn new(rows: usize, k: usize, tile_rows: usize) -> Result<Self, String> {
        if tile_rows != 1 && tile_rows != A17_TILE {
            return Err(format!(
                "{NAME_A17_GPU}: tile_rows must be 1 or {A17_TILE} (got {tile_rows})"
            ));
        }
        if k == 0 || k % A17_TILE != 0 {
            return Err(format!(
                "{NAME_A17_GPU}: k must be a nonzero multiple of {A17_TILE} (got {k})"
            ));
        }
        if rows == 0 || rows % tile_rows != 0 {
            return Err(format!(
                "{NAME_A17_GPU}: rows ({rows}) must be a nonzero multiple of tile_rows ({tile_rows})"
            ));
        }
        let n_elems = rows
            .checked_mul(k)
            .ok_or_else(|| format!("{NAME_A17_GPU}: rows * k overflow"))?;
        let _ = i64::try_from(n_elems)
            .map_err(|_| format!("{NAME_A17_GPU}: rows * k exceeds i64::MAX"))?;
        let b_k = k / A17_TILE;
        if b_k > (i32::MAX as usize - 8) {
            return Err(format!("{NAME_A17_GPU}: b_k ({b_k}) exceeds kernel limit"));
        }
        let n_rb = rows / tile_rows;
        let _ = i64::try_from(n_rb)
            .map_err(|_| format!("{NAME_A17_GPU}: n_row_blocks exceeds i64::MAX"))?;
        Ok(Self { rows, k, tile_rows })
    }

    pub const fn n_row_blocks(self) -> usize {
        self.rows / self.tile_rows
    }

    pub const fn b_k(self) -> usize {
        self.k / A17_TILE
    }

    pub const fn n_tiles(self) -> usize {
        self.n_row_blocks() * self.b_k()
    }

    pub const fn n_elems(self) -> usize {
        self.rows * self.k
    }
}

/// Device-side verdict returned by [`verify_a17_scales_dev`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct A17VerifyVerdict {
    /// Total number of flagged tiles across all operand rows (0 = accept).
    pub n_bad: u64,
    /// Bitwise OR of all tile flag words across all rows (0 = accept).
    pub or_bad: u32,
    /// Per-row bitwise OR of tile flags (length `shape.n_row_blocks()`).
    pub row_bad: Vec<u32>,
}

impl A17VerifyVerdict {
    /// True iff every tile of every row passed the A17 verifier arm.
    pub fn is_ok(&self) -> bool {
        self.n_bad == 0 && self.or_bad == 0 && self.row_bad.iter().all(|&f| f == 0)
    }
}

#[cfg(feature = "cuda_kernels")]
unsafe extern "C" {
    fn zkml_tv_scale_a17_amax_dev(
        d_x: *const u32,
        rows: c_longlong,
        k: c_longlong,
        tile_rows: c_int,
        d_amax: *mut u32,
        d_n_bad: *mut c_ulonglong,
        st: *mut c_void,
    ) -> c_int;

    fn zkml_tv_scale_a17_clamp_dev(
        d_amax: *const u32,
        rows: c_longlong,
        b_k: c_int,
        d_e: *mut i32,
        d_nz: *mut u8,
        d_status: *mut u32,
        st: *mut c_void,
    ) -> c_int;

    fn zkml_tv_scale_a17_verify_dev(
        d_amax: *const u32,
        d_e: *const i32,
        d_nz: *const u8,
        rows: c_longlong,
        b_k: c_int,
        d_row_bad: *mut u32,
        d_n_bad: *mut c_ulonglong,
        d_or_bad: *mut u32,
        st: *mut c_void,
    ) -> c_int;
}

/// Plain-word element marker for [`A17DevBuf`].
#[cfg(feature = "cuda_kernels")]
pub trait A17DevWord: Copy {}
#[cfg(feature = "cuda_kernels")]
impl A17DevWord for u8 {}
#[cfg(feature = "cuda_kernels")]
impl A17DevWord for u32 {}
#[cfg(feature = "cuda_kernels")]
impl A17DevWord for i32 {}
#[cfg(feature = "cuda_kernels")]
impl A17DevWord for u64 {}

/// Secret buffers freed after a failed scrub memset (sticky, process-wide).
#[cfg(feature = "cuda_kernels")]
static A17_SCRUB_FAILURES: AtomicU64 = AtomicU64::new(0);

/// Count of secret [`A17DevBuf`] frees whose R-SC3 scrub failed (sticky).
#[cfg(feature = "cuda_kernels")]
pub fn scrub_failures() -> u64 {
    A17_SCRUB_FAILURES.load(Ordering::Relaxed)
}

/// RAII device buffer routed through `k2_ffi` (devpool + R-SC3 zero-on-drop for secrets).
/// A secret buffer refuses [`Self::download_prefix`] and [`Self::read_one`].
#[cfg(feature = "cuda_kernels")]
pub struct A17DevBuf<T: A17DevWord> {
    ptr: *mut c_void,
    len: usize,
    bytes: usize,
    secret: bool,
    _t: PhantomData<T>,
}

#[cfg(feature = "cuda_kernels")]
impl<T: A17DevWord> A17DevBuf<T> {
    /// Allocate `len` elements on device. Secret buffers are zeroed before release.
    pub fn alloc(len: usize, secret: bool) -> Result<Self, String> {
        let bytes = len
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| format!("{NAME_A17_GPU}: byte size overflow"))?;
        if bytes == 0 {
            return Ok(Self { ptr: null_mut(), len: 0, bytes: 0, secret, _t: PhantomData });
        }
        let mut ptr: *mut c_void = null_mut();
        // SAFETY: `ptr` is a valid out-pointer for `zkml_1to1_k2_malloc`.
        let rc = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_malloc(&mut ptr, bytes) };
        if rc != 0 || ptr.is_null() {
            return Err(format!("{NAME_A17_GPU}: CUDA malloc({bytes} B) failed (rc={rc})"));
        }
        Ok(Self { ptr, len, bytes, secret, _t: PhantomData })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn is_secret(&self) -> bool {
        self.secret
    }

    pub fn as_ptr(&self) -> *const T {
        self.ptr as *const T
    }

    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr as *mut T
    }

    /// Fill prefix `[0..count)` with byte `val` on stream 0 (synced).
    pub fn memset_prefix(&mut self, count: usize, val: u8) -> Result<(), String> {
        if count > self.len {
            return Err(format!("{NAME_A17_GPU}: memset_prefix {count} > len {}", self.len));
        }
        let nbytes = count * std::mem::size_of::<T>();
        if nbytes == 0 {
            return Ok(());
        }
        // SAFETY: `[self.ptr .. self.ptr + nbytes)` is a live device allocation.
        let rc = unsafe {
            crate::gpu1to1::k2_ffi::zkml_1to1_k2_memset(self.ptr, val as i32, nbytes, null_mut())
        };
        if rc != 0 {
            return Err(format!("{NAME_A17_GPU}: memset({nbytes} B) failed (rc={rc})"));
        }
        Ok(())
    }

    /// Upload `src` into prefix `[0..src.len())` on stream 0 (synced).
    pub fn upload_prefix(&mut self, src: &[T]) -> Result<(), String> {
        self.upload_at(0, src)
    }

    /// Upload a bounded slice on stream 0 (synced).
    pub fn upload_at(&mut self, offset: usize, src: &[T]) -> Result<(), String> {
        if offset.checked_add(src.len()).is_none_or(|n| n > self.len) {
            return Err(format!("{NAME_A17_GPU}: upload offset {offset}, len {}, cap {}", src.len(), self.len));
        }
        let nbytes = std::mem::size_of_val(src);
        if nbytes == 0 {
            return Ok(());
        }
        // SAFETY: the checked destination subrange and src cover nbytes.
        let rc = unsafe {
            crate::gpu1to1::k2_ffi::zkml_1to1_k2_h2d_by(
                self.as_mut_ptr().add(offset).cast(),
                src.as_ptr().cast(),
                nbytes,
                null_mut(),
                0,
            )
        };
        if rc != 0 {
            return Err(format!("{NAME_A17_GPU}: H2D({nbytes} B) failed (rc={rc})"));
        }
        Ok(())
    }

    /// Download prefix `[0..dst.len())` of a public buffer on stream 0 (synced).
    pub fn download_prefix(&self, dst: &mut [T]) -> Result<(), String> {
        if self.secret {
            return Err(format!("{NAME_A17_GPU}: download_prefix refused on a secret buffer"));
        }
        self.d2h_prefix(dst)
    }

    /// Read one element of a public buffer at `idx` from device.
    pub fn read_one(&self, idx: usize) -> Result<T, String> {
        if self.secret {
            return Err(format!("{NAME_A17_GPU}: read_one refused on a secret buffer"));
        }
        self.d2h_one(idx)
    }

    /// D2H of a secret buffer for parity gates and tests only (absent from record builds).
    #[cfg(any(test, feature = "test-support"))]
    pub fn download_secret_for_gate_test(&self, dst: &mut [T]) -> Result<(), String> {
        self.d2h_prefix(dst)
    }

    /// One secret element for parity gates and tests only (absent from record builds).
    #[cfg(any(test, feature = "test-support"))]
    pub fn read_secret_for_gate_test(&self, idx: usize) -> Result<T, String> {
        self.d2h_one(idx)
    }

    fn d2h_prefix(&self, dst: &mut [T]) -> Result<(), String> {
        if dst.len() > self.len {
            return Err(format!("{NAME_A17_GPU}: download_prefix {} > cap {}", dst.len(), self.len));
        }
        let nbytes = std::mem::size_of_val(dst);
        if nbytes == 0 {
            return Ok(());
        }
        // SAFETY: `self.ptr` holds at least `nbytes` of device memory; `dst` is valid.
        let rc = unsafe {
            crate::gpu1to1::k2_ffi::zkml_1to1_k2_d2h(
                dst.as_mut_ptr() as *mut c_void,
                self.ptr as *const c_void,
                nbytes,
                null_mut(),
            )
        };
        if rc != 0 {
            return Err(format!("{NAME_A17_GPU}: D2H({nbytes} B) failed (rc={rc})"));
        }
        Ok(())
    }

    fn d2h_one(&self, idx: usize) -> Result<T, String> {
        if idx >= self.len {
            return Err(format!("{NAME_A17_GPU}: read_one {idx} >= len {}", self.len));
        }
        let mut out = std::mem::MaybeUninit::<T>::uninit();
        let nbytes = std::mem::size_of::<T>();
        // SAFETY: `idx < self.len`, so `ptr.add(idx)` is in bounds.
        let rc = unsafe {
            let src = (self.ptr as *const T).add(idx) as *const c_void;
            crate::gpu1to1::k2_ffi::zkml_1to1_k2_d2h(
                out.as_mut_ptr() as *mut c_void,
                src,
                nbytes,
                null_mut(),
            )
        };
        if rc != 0 {
            return Err(format!("{NAME_A17_GPU}: read_one({idx}) D2H failed (rc={rc})"));
        }
        // SAFETY: `zkml_1to1_k2_d2h` succeeded and initialized `nbytes` of `out`.
        Ok(unsafe { out.assume_init() })
    }

    /// Overwrite one element at `idx` on device.
    pub fn write_one(&mut self, idx: usize, val: T) -> Result<(), String> {
        if idx >= self.len {
            return Err(format!("{NAME_A17_GPU}: write_one {idx} >= len {}", self.len));
        }
        let nbytes = std::mem::size_of::<T>();
        // SAFETY: `idx < self.len`, so `ptr.add(idx)` is in bounds.
        let rc = unsafe {
            let dst = (self.ptr as *mut T).add(idx) as *mut c_void;
            crate::gpu1to1::k2_ffi::zkml_1to1_k2_h2d_by(
                dst,
                &val as *const T as *const c_void,
                nbytes,
                null_mut(),
                0,
            )
        };
        if rc != 0 {
            return Err(format!("{NAME_A17_GPU}: write_one({idx}) H2D failed (rc={rc})"));
        }
        Ok(())
    }
}

#[cfg(feature = "cuda_kernels")]
impl<T: A17DevWord> Drop for A17DevBuf<T> {
    fn drop(&mut self) {
        if self.ptr.is_null() {
            return;
        }
        // SAFETY: `self.ptr` was allocated by `zkml_1to1_k2_malloc` of size `self.bytes`.
        unsafe {
            let mut scrubbed = false;
            if self.secret {
                let rc = crate::gpu1to1::k2_ffi::zkml_1to1_k2_memset(self.ptr, 0, self.bytes, null_mut());
                if rc == 0 {
                    scrubbed = true;
                } else {
                    let _ = crate::gpu1to1::k2_ffi::clear_error();
                    A17_SCRUB_FAILURES.fetch_add(1, Ordering::Relaxed);
                }
            }
            // An unscrubbed block must not carry the scrubbed mark into the pool.
            let frc = if scrubbed {
                crate::gpu1to1::k2_ffi::zkml_1to1_k2_free_scrubbed(self.ptr, null_mut())
            } else {
                crate::gpu1to1::k2_ffi::zkml_1to1_k2_free(self.ptr)
            };
            if frc != 0 {
                let _ = crate::gpu1to1::k2_ffi::clear_error();
            }
        }
        self.ptr = null_mut();
        self.len = 0;
        self.bytes = 0;
    }
}

#[cfg(feature = "cuda_kernels")]
fn sync_stream0(site: &str) -> Result<(), String> {
    // SAFETY: synchronizes legacy stream 0 with no pointer arguments.
    let rc = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_sync(null_mut()) };
    if rc != 0 {
        return Err(format!("{NAME_A17_GPU}::{site}: stream sync failed (rc={rc})"));
    }
    Ok(())
}

/// Device-resident A17 tile scales returned by [`compute_a17_scales_dev`].
///
/// P0-2 privacy invariant: `d_amax` is kept strictly private on device and is
/// never exposed to host or wire; it is used solely to feed
/// [`verify_a17_scales_dev`] on device and is scrubbed on drop (`R-SC3`).
#[cfg(feature = "cuda_kernels")]
pub struct A17DevScales {
    shape: A17TileShape,
    d_amax: A17DevBuf<u32>,
    d_e: A17DevBuf<i32>,
    d_nz: A17DevBuf<u8>,
}

#[cfg(feature = "cuda_kernels")]
impl A17DevScales {
    pub const fn shape(&self) -> A17TileShape {
        self.shape
    }

    pub fn d_e(&self) -> &A17DevBuf<i32> {
        &self.d_e
    }

    pub fn d_nz(&self) -> &A17DevBuf<u8> {
        &self.d_nz
    }

    /// Download the clamped tile exponents `e` (never `amax` words, per P0-2); the
    /// caller scrubs them, as `enforce_k1_7_guard_only` does.
    pub fn download_e_clamped(&self) -> Result<Vec<i32>, String> {
        let mut out = vec![0i32; self.shape.n_tiles()];
        self.d_e.d2h_prefix(&mut out)?;
        Ok(out)
    }

    /// Download the active-tile `nz` flags (`0` or `1`; never `amax` words, per P0-2).
    pub fn download_nz(&self) -> Result<Vec<u8>, String> {
        let mut out = vec![0u8; self.shape.n_tiles()];
        self.d_nz.d2h_prefix(&mut out)?;
        Ok(out)
    }
}

/// Run `tv_scale_a17_tile_amax` + `tv_scale_a17_clamp` on GPU, enforcing locked
/// D12 = K1-7 (`[-126, 126]` range clamp, then the `max_k - 6` floor) while
/// keeping `amax` private on device (NEVER emitting clear `amax` words on wire,
/// per P0-2).
#[cfg(feature = "cuda_kernels")]
pub fn compute_a17_scales_dev(
    d_x: &A17DevBuf<u32>,
    shape: A17TileShape,
) -> Result<A17DevScales, String> {
    if d_x.len() != shape.n_elems() {
        return Err(format!(
            "{NAME_A17_GPU}: d_x len {} != shape elements {}",
            d_x.len(),
            shape.n_elems()
        ));
    }
    if (d_x.as_ptr() as usize) & 15 != 0 {
        return Err(format!("{NAME_A17_GPU}: d_x must be 16-byte aligned"));
    }

    let n_rows = shape.n_row_blocks();
    let b_k = shape.b_k();
    let n_tiles = shape.n_tiles();

    let mut d_amax = A17DevBuf::<u32>::alloc(n_tiles, true)?;
    let mut d_e = A17DevBuf::<i32>::alloc(n_tiles, true)?;
    let mut d_nz = A17DevBuf::<u8>::alloc(n_tiles, true)?;
    let mut d_n_bad = A17DevBuf::<u64>::alloc(1, false)?;
    let mut d_status = A17DevBuf::<u32>::alloc(n_rows, false)?;

    // Poison status before launch so a silent no-op launch is refused.
    d_status.memset_prefix(n_rows, 0xFF)?;

    // SAFETY: `d_x` is 16-byte aligned with `rows * k` u32 words; `d_amax` holds `n_tiles` u32.
    let rc_amax = unsafe {
        zkml_tv_scale_a17_amax_dev(
            d_x.as_ptr(),
            shape.rows as c_longlong,
            shape.k as c_longlong,
            shape.tile_rows as c_int,
            d_amax.as_mut_ptr(),
            d_n_bad.as_mut_ptr(),
            null_mut(),
        )
    };
    if rc_amax != 0 {
        return Err(format!("{NAME_A17_GPU}: zkml_tv_scale_a17_amax_dev failed (rc={rc_amax})"));
    }

    // SAFETY: `d_amax`, `d_e`, `d_nz` hold `n_rows * b_k` elements; `d_status` holds `n_rows`.
    let rc_clamp = unsafe {
        zkml_tv_scale_a17_clamp_dev(
            d_amax.as_ptr(),
            n_rows as c_longlong,
            b_k as c_int,
            d_e.as_mut_ptr(),
            d_nz.as_mut_ptr(),
            d_status.as_mut_ptr(),
            null_mut(),
        )
    };
    if rc_clamp != 0 {
        return Err(format!("{NAME_A17_GPU}: zkml_tv_scale_a17_clamp_dev failed (rc={rc_clamp})"));
    }

    sync_stream0("compute_a17_scales_dev")?;

    let n_bad = d_n_bad.read_one(0)?;
    if n_bad != 0 {
        return Err(format!(
            "{NAME_A17_NONFINITE}: tile_amax flagged {n_bad} non-finite tile(s)"
        ));
    }
    let mut status_host = vec![0u32; n_rows];
    d_status.download_prefix(&mut status_host)?;
    if let Some((row, &code)) = status_host.iter().enumerate().find(|(_, s)| **s != 0) {
        return Err(format!(
            "{NAME_A17_NONFINITE}: clamp refused row {row} (status={code:#x})"
        ));
    }

    Ok(A17DevScales { shape, d_amax, d_e, d_nz })
}

/// Run `tv_scale_a17_verify` on GPU directly against the private device `d_amax`
/// inside `scales` (zero host/wire `amax` exposure, per P0-2).
#[cfg(feature = "cuda_kernels")]
pub fn verify_a17_scales_dev(scales: &A17DevScales) -> Result<A17VerifyVerdict, String> {
    verify_a17_scales_with_claims_dev(scales, &scales.d_e, &scales.d_nz)
}

/// Run `tv_scale_a17_verify` on GPU comparing caller-supplied `(claimed_e, claimed_nz)`
/// against the private device `d_amax` inside `scales` (supports tampered-claim checks
/// without ever reading `d_amax` back to host).
#[cfg(feature = "cuda_kernels")]
pub fn verify_a17_scales_with_claims_dev(
    scales: &A17DevScales,
    claimed_e: &A17DevBuf<i32>,
    claimed_nz: &A17DevBuf<u8>,
) -> Result<A17VerifyVerdict, String> {
    let n_rows = scales.shape.n_row_blocks();
    let b_k = scales.shape.b_k();
    let n_tiles = scales.shape.n_tiles();
    if claimed_e.len() != n_tiles || claimed_nz.len() != n_tiles {
        return Err(format!(
            "{NAME_A17_GPU}: verify claim lengths ({}, {}) != n_tiles ({n_tiles})",
            claimed_e.len(),
            claimed_nz.len()
        ));
    }

    let mut d_row_bad = A17DevBuf::<u32>::alloc(n_rows, false)?;
    let mut d_n_bad = A17DevBuf::<u64>::alloc(1, false)?;
    let mut d_or_bad = A17DevBuf::<u32>::alloc(1, false)?;
    d_row_bad.memset_prefix(n_rows, 0xFF)?;

    // SAFETY: all device buffers match `n_rows * b_k` (or `n_rows` / `1`).
    let rc = unsafe {
        zkml_tv_scale_a17_verify_dev(
            scales.d_amax.as_ptr(),
            claimed_e.as_ptr(),
            claimed_nz.as_ptr(),
            n_rows as c_longlong,
            b_k as c_int,
            d_row_bad.as_mut_ptr(),
            d_n_bad.as_mut_ptr(),
            d_or_bad.as_mut_ptr(),
            null_mut(),
        )
    };
    if rc != 0 {
        return Err(format!("{NAME_A17_GPU}: zkml_tv_scale_a17_verify_dev failed (rc={rc})"));
    }

    sync_stream0("verify_a17_scales_dev")?;

    let n_bad = d_n_bad.read_one(0)?;
    let or_bad = d_or_bad.read_one(0)?;
    let mut row_bad = vec![0u32; n_rows];
    d_row_bad.download_prefix(&mut row_bad)?;
    Ok(A17VerifyVerdict { n_bad, or_bad, row_bad })
}

/// Compute the maximum active per-row exponent spread across `rows` rows of `b_k`
/// tiles, checking `nz in {0, 1}`, inactive `e == 0`, active `e in [-126, 126]`,
/// per-row spread `<= 6`, and guaranteed product-spread bound
/// `2 * max_row_spread <= 12`.
pub fn max_row_spread_from_scales(
    e_clamped: &[i32],
    nz: &[u8],
    b_k: usize,
) -> Result<i32, String> {
    if b_k == 0 || e_clamped.is_empty() || e_clamped.len() != nz.len() || e_clamped.len() % b_k != 0
    {
        return Err(format!(
            "{NAME_A17_GPU}: invalid scale slice shape (e={}, nz={}, b_k={b_k})",
            e_clamped.len(),
            nz.len()
        ));
    }
    let mut max_spread = 0i32;
    for (row_idx, (er, nr)) in e_clamped.chunks_exact(b_k).zip(nz.chunks_exact(b_k)).enumerate() {
        let mut lo = i64::MAX;
        let mut hi = i64::MIN;
        for (t, (&e, &z)) in er.iter().zip(nr).enumerate() {
            if z > 1 {
                return Err(format!("{NAME_A17_GPU}: row {row_idx} tile {t} invalid nz={z}"));
            }
            if z == 0 {
                if e != 0 {
                    return Err(format!(
                        "{NAME_A17_GPU}: row {row_idx} tile {t} inactive tile has e={e}"
                    ));
                }
            } else {
                if !(A17_UE8M0_MIN_EXP..=A17_UE8M0_MAX_EXP).contains(&e) {
                    return Err(format!(
                        "{NAME_A17_RANGE}: row {row_idx} tile {t} e={e} outside [{A17_UE8M0_MIN_EXP}, {A17_UE8M0_MAX_EXP}]"
                    ));
                }
                let ei = i64::from(e);
                lo = lo.min(ei);
                hi = hi.max(ei);
            }
        }
        if hi >= lo {
            let spread = hi - lo;
            if spread > i64::from(A17_CLAMP_BINADES_PER_OP) {
                return Err(format!(
                    "{NAME_A17_SPREAD_CAP}: row per-operand spread exceeds {A17_CLAMP_BINADES_PER_OP}"
                ));
            }
            max_spread = max_spread.max(spread as i32);
        }
    }
    if max_spread.saturating_mul(2) > A17_MAX_PRODUCT_SPREAD {
        return Err(format!(
            "{NAME_A17_SPREAD_CAP}: product spread exceeds {A17_MAX_PRODUCT_SPREAD}"
        ));
    }
    Ok(max_spread)
}

/// Verify the exact pairwise K1-7 product spread (`e_A + e_B <= 12` binades) and
/// 62-bit exact sum budget across every `(row_a, row_b)` pair of two clamped operands.
pub fn verify_k1_7_product_spread_pair(
    a_e: &[i32],
    a_nz: &[u8],
    b_e: &[i32],
    b_nz: &[u8],
    k_dim: usize,
) -> Result<i32, A17Error> {
    let bk = k_dim.div_ceil(A17_TILE);
    if bk == 0 {
        return Err(A17Error::Shape { what: "k_dim", got: k_dim, want: A17_TILE });
    }
    if a_e.is_empty() || a_e.len() != a_nz.len() || a_e.len() % bk != 0 {
        return Err(A17Error::Shape { what: "a_scales", got: a_e.len(), want: bk });
    }
    if b_e.is_empty() || b_e.len() != b_nz.len() || b_e.len() % bk != 0 {
        return Err(A17Error::Shape { what: "b_scales", got: b_e.len(), want: bk });
    }
    let mut max_spread = 0i32;
    for (ae, an) in a_e.chunks_exact(bk).zip(a_nz.chunks_exact(bk)) {
        for (be, bn) in b_e.chunks_exact(bk).zip(b_nz.chunks_exact(bk)) {
            let s = scale_a17_ref::verify_a17_product_spread(ae, an, be, bn, k_dim)?;
            max_spread = max_spread.max(s);
        }
    }
    Ok(max_spread)
}

/// High-level GPU entry point enforcing locked D12 = K1-7 (`max_k - 6` clamp) on
/// a row-major FP32 word tensor (`rows x k`, tile height `tile_rows in {1, 128}`).
///
/// Runs `compute_a17_scales_dev` + `verify_a17_scales_dev` on GPU (never emitting
/// clear `amax` words on host or wire per P0-2), scrubs all secret device buffers
/// on drop, asserts `max_spread <= 12` (and per-operand `<= 6`), and returns
/// `(e_clamped, nz, max_spread)`.
pub fn enforce_k1_7_scales_on_tensor(
    x_fp32_bits: &[u32],
    rows: usize,
    k: usize,
    tile_rows: usize,
) -> Result<(Vec<i32>, Vec<u8>, i32), String> {
    #[cfg(not(feature = "cuda_kernels"))]
    {
        let _ = (x_fp32_bits, rows, k, tile_rows);
        Err(format!(
            "{NAME_A17_GPU}::enforce_k1_7_scales_on_tensor requires --features cuda_kernels (no host fallback)"
        ))
    }
    #[cfg(feature = "cuda_kernels")]
    {
        let shape = A17TileShape::new(rows, k, tile_rows)?;
        if x_fp32_bits.len() != shape.n_elems() {
            return Err(format!(
                "{NAME_A17_GPU}: input len {} != rows * k ({})",
                x_fp32_bits.len(),
                shape.n_elems()
            ));
        }

        let mut d_x = A17DevBuf::<u32>::alloc(shape.n_elems(), true)?;
        d_x.upload_prefix(x_fp32_bits)?;

        let scales = compute_a17_scales_dev(&d_x, shape)?;
        let verdict = verify_a17_scales_dev(&scales)?;
        if !verdict.is_ok() {
            return Err(format!(
                "{NAME_A17_VERIFY_FAIL}: n_bad={} or_bad={:#x}",
                verdict.n_bad, verdict.or_bad
            ));
        }

        let e_clamped = scales.download_e_clamped()?;
        let nz = scales.download_nz()?;
        drop(scales);
        drop(d_x);

        let max_spread = max_row_spread_from_scales(&e_clamped, &nz, shape.b_k())?;
        if max_spread > A17_MAX_PRODUCT_SPREAD || max_spread > A17_CLAMP_BINADES_PER_OP {
            let mut e_wipe = e_clamped;
            let mut nz_wipe = nz;
            for v in e_wipe.iter_mut() {
                unsafe { std::ptr::write_volatile(v, 0) };
            }
            for v in nz_wipe.iter_mut() {
                unsafe { std::ptr::write_volatile(v, 0) };
            }
            return Err(format!("{NAME_A17_SPREAD_CAP}: K1-7 scale spread invariant violated"));
        }
        Ok((e_clamped, nz, max_spread))
    }
}

/// Privacy-safe prover guard: runs `enforce_k1_7_scales_on_tensor`, scrubs the downloaded
/// scale exponents and active flags with volatile zeroes, and returns `Ok(())` without
/// exposing any weight-derived spread statistic.
pub fn enforce_k1_7_guard_only(
    x_fp32_bits: &[u32],
    rows: usize,
    k: usize,
    tile_rows: usize,
) -> Result<(), String> {
    let (mut e_clamped, mut nz, _) = enforce_k1_7_scales_on_tensor(x_fp32_bits, rows, k, tile_rows)?;
    for v in e_clamped.iter_mut() {
        // SAFETY: `v` is a valid `&mut i32`.
        unsafe { std::ptr::write_volatile(v, 0) };
    }
    for v in nz.iter_mut() {
        // SAFETY: `v` is a valid `&mut u8`.
        unsafe { std::ptr::write_volatile(v, 0) };
    }
    Ok(())
}

/// CPU reference twin of [`enforce_k1_7_scales_on_tensor`] using
/// `zkml_reduction::tv::scale_a17_ref` (for parity testing and audits; drops
/// `amax` before returning, never emitting clear `amax` words).
#[cfg(any(test, feature = "skel"))]
pub fn enforce_k1_7_scales_cpu_ref(
    x_fp32_bits: &[u32],
    rows: usize,
    k: usize,
    tile_rows: usize,
) -> Result<(Vec<i32>, Vec<u8>, i32), String> {
    let shape = A17TileShape::new(rows, k, tile_rows)?;
    let amax = scale_a17_ref::tile_amax_bits(x_fp32_bits, rows, k, tile_rows)
        .map_err(|e| e.to_string())?;
    let bk = shape.b_k();
    let mut e_clamped = Vec::with_capacity(shape.n_tiles());
    let mut nz = Vec::with_capacity(shape.n_tiles());
    let mut max_spread = 0i32;
    for row_amax in amax.chunks_exact(bk) {
        let w = scale_a17_ref::compute_a17_row(row_amax).map_err(|e| e.to_string())?;
        let verified_spread = scale_a17_ref::verify_a17_row(row_amax, &w.e_clamped, &w.nz)
            .map_err(|e| e.to_string())?;
        if verified_spread != w.spread {
            return Err(format!(
                "{NAME_A17_GPU}: CPU ref spread mismatch ({verified_spread} != {})",
                w.spread
            ));
        }
        max_spread = max_spread.max(w.spread);
        e_clamped.extend_from_slice(&w.e_clamped);
        nz.extend_from_slice(&w.nz);
    }
    drop(amax);
    let checked = max_row_spread_from_scales(&e_clamped, &nz, bk)?;
    assert_eq!(checked, max_spread);
    assert!(max_spread <= A17_CLAMP_BINADES_PER_OP && max_spread <= A17_MAX_PRODUCT_SPREAD);
    Ok((e_clamped, nz, max_spread))
}

#[cfg(test)]
mod tests {
    use super::*;
    use zkml_reduction::tv::scale_a17_ref::{self, kat, twin, A17Error};

    /// `amax = 448 * 2^-127`: unclamped `e_raw` -127, held at -126.
    const B127: u32 = (8 << 23) | 0x60_0000;

    /// A normal word with `e_raw = e` (fraction 1.5).
    fn word(e: i32) -> u32 {
        (((e + 135) as u32) << 23) | 0x40_0000
    }

    /// A `1 x 512` tensor (4 tiles): tile `t` has amax `words[t]`.
    fn tiny_tensor(words: [u32; 4]) -> Vec<u32> {
        let mut x = vec![0u32; 4 * A17_TILE];
        for (t, &w) in words.iter().enumerate() {
            x[t * A17_TILE + 7] = w;
            x[t * A17_TILE + 9] = 0x8000_0000 | (w >> 1);
        }
        x
    }

    /// `(tile amax words, e_clamped, spread)` at the -126 clamp.
    fn tiny_cases() -> [([u32; 4], [i32; 4], i32); 3] {
        [
            ([1, B127, 0, word(-122)], [-126, -126, 0, -122], 4),
            ([1, B127, 0, word(-118)], [-124, -124, 0, -118], 6),
            ([0x7F7F_FFFF, 1, 0, B127], [120, 114, 0, 114], 6),
        ]
    }

    #[test]
    fn constants_and_tile_shape_match_scale_a17_cu() {
        assert_eq!(A17_TILE, 128);
        assert_eq!(A17_CLAMP_BINADES_PER_OP, 6);
        assert_eq!(A17_MAX_PRODUCT_SPREAD, 12);
        assert_eq!((A17_UE8M0_MIN_EXP, A17_UE8M0_MAX_EXP), (-126, 126));
        assert_eq!(A17_E_NONE, twin::E_NONE);
        assert_eq!(A17_BAD_AMAX, twin::BAD_AMAX);
        assert_eq!(A17_BAD_NZ, twin::BAD_NZ);
        assert_eq!(A17_BAD_INACTIVE_E, twin::BAD_INACTIVE_E);
        assert_eq!(A17_BAD_UPPER, twin::BAD_UPPER);
        assert_eq!(A17_BAD_FLOOR, twin::BAD_FLOOR);
        assert_eq!(A17_BAD_LOWER, twin::BAD_LOWER);
        assert_eq!(A17_BAD_RANGE, twin::BAD_RANGE);

        let s = A17TileShape::new(256, 1024, 128).unwrap();
        assert_eq!((s.n_row_blocks(), s.b_k(), s.n_tiles(), s.n_elems()), (2, 8, 16, 262_144));
        let a = A17TileShape::new(256, 8192, 1).unwrap();
        assert_eq!((a.n_row_blocks(), a.b_k(), a.n_tiles()), (256, 64, 16_384));

        // Refusal cases matching cuda/tv/scale_a17.cu api_refusals.
        assert!(A17TileShape::new(1, 128, 2).is_err());
        assert!(A17TileShape::new(1, 100, 1).is_err());
        assert!(A17TileShape::new(1, 0, 1).is_err());
        assert!(A17TileShape::new(100, 128, 128).is_err());
        assert!(A17TileShape::new(0, 128, 1).is_err());
    }

    #[cfg(feature = "cuda_kernels")]
    #[test]
    fn ffi_signatures_match_cuda_scale_a17_abi() {
        // Compile-time + link-time ABI check against `cuda/tv/scale_a17.cu`.
        let f_amax: unsafe extern "C" fn(
            *const u32,
            c_longlong,
            c_longlong,
            c_int,
            *mut u32,
            *mut c_ulonglong,
            *mut c_void,
        ) -> c_int = zkml_tv_scale_a17_amax_dev;
        let f_clamp: unsafe extern "C" fn(
            *const u32,
            c_longlong,
            c_int,
            *mut i32,
            *mut u8,
            *mut u32,
            *mut c_void,
        ) -> c_int = zkml_tv_scale_a17_clamp_dev;
        let f_verify: unsafe extern "C" fn(
            *const u32,
            *const i32,
            *const u8,
            c_longlong,
            c_int,
            *mut u32,
            *mut c_ulonglong,
            *mut u32,
            *mut c_void,
        ) -> c_int = zkml_tv_scale_a17_verify_dev;
        assert_ne!(f_amax as usize, 0);
        assert_ne!(f_clamp as usize, 0);
        assert_ne!(f_verify as usize, 0);
    }

    #[test]
    fn cpu_ref_parity_with_scale_a17_ref_on_all_6_nano_kat_shapes() {
        let mut checked_tiles = 0usize;
        for s in &kat::SHAPES {
            let x = kat::tensor(s.seed, s.rows, s.k, s.tile_rows);
            let (e_clamped, nz, max_spread) =
                enforce_k1_7_scales_cpu_ref(&x, s.rows, s.k, s.tile_rows).unwrap();
            assert!(max_spread <= A17_CLAMP_BINADES_PER_OP);
            assert!(max_spread <= A17_MAX_PRODUCT_SPREAD);

            let (amax, ref_rows) = kat::run(s);
            let bk = s.k / A17_TILE;
            assert_eq!(e_clamped.len(), amax.len());
            assert_eq!(nz.len(), amax.len());

            for (r, w) in ref_rows.iter().enumerate() {
                let lo = r * bk;
                let hi = lo + bk;
                assert_eq!(&e_clamped[lo..hi], &w.e_clamped[..], "{} row {r} e", s.name);
                assert_eq!(&nz[lo..hi], &w.nz[..], "{} row {r} nz", s.name);
                let (te, tnz, tst) = twin::clamp_row(&amax[lo..hi]);
                assert_eq!((te, tnz, tst), (w.e_clamped.clone(), w.nz.clone(), 0));
                assert!(twin::row_flags(&amax[lo..hi], &e_clamped[lo..hi], &nz[lo..hi])
                    .iter()
                    .all(|&f| f == 0));
            }
            checked_tiles += amax.len();
        }
        assert!(checked_tiles > 0);

        // Pairwise product spread check on Llama Nano wgrad K=8192 (SHAPES[3] x SHAPES[5]).
        let s_a = &kat::SHAPES[3];
        let s_b = &kat::SHAPES[5];
        let (ae, an, sp_a) = enforce_k1_7_scales_cpu_ref(
            &kat::tensor(s_a.seed, s_a.rows, s_a.k, s_a.tile_rows),
            s_a.rows,
            s_a.k,
            s_a.tile_rows,
        )
        .unwrap();
        let (be, bn, sp_b) = enforce_k1_7_scales_cpu_ref(
            &kat::tensor(s_b.seed, s_b.rows, s_b.k, s_b.tile_rows),
            s_b.rows,
            s_b.k,
            s_b.tile_rows,
        )
        .unwrap();
        assert!(sp_a <= 6 && sp_b <= 6);
        let prod_spread = verify_k1_7_product_spread_pair(&ae, &an, &be, &bn, 8192).unwrap();
        assert!(prod_spread <= A17_MAX_PRODUCT_SPREAD, "prod_spread={prod_spread}");
    }

    #[test]
    fn spread_guard_and_nonfinite_refusals_catch_forgeries() {
        // Positive control: valid spread 6 passes.
        assert_eq!(max_row_spread_from_scales(&[10, 4, 0, 8], &[1, 1, 0, 1], 4), Ok(6));
        // Negative controls: spread 7 (> 6), inactive e != 0, nz = 2 all refused.
        let err_sp = max_row_spread_from_scales(&[10, 3], &[1, 1], 2).unwrap_err();
        assert!(err_sp.starts_with(NAME_A17_SPREAD_CAP), "{err_sp}");
        assert!(max_row_spread_from_scales(&[0, 5], &[0, 0], 2).is_err());
        assert!(max_row_spread_from_scales(&[0, 0], &[2, 0], 2).is_err());

        // Pairwise spread 13 refused by scale_a17_ref::verify_a17_product_spread.
        let a_e = vec![7, 0];
        let b_e = vec![6, 0];
        let ones = vec![1u8; 2];
        assert_eq!(
            verify_k1_7_product_spread_pair(&a_e, &ones, &b_e, &ones, 256),
            Err(A17Error::ProductSpread { spread: 13 })
        );

        // NaN and Inf refused by CPU ref.
        let mut bad_x = vec![1.0f32.to_bits(); 128];
        bad_x[17] = f32::NAN.to_bits();
        assert!(enforce_k1_7_scales_cpu_ref(&bad_x, 1, 128, 1).is_err());
        bad_x[17] = f32::INFINITY.to_bits();
        assert!(enforce_k1_7_scales_cpu_ref(&bad_x, 1, 128, 1).is_err());

        // Verdict helper checks all 3 fields.
        let ok_v = A17VerifyVerdict { n_bad: 0, or_bad: 0, row_bad: vec![0, 0] };
        assert!(ok_v.is_ok());
        let bad_v = A17VerifyVerdict { n_bad: 1, or_bad: A17_BAD_FLOOR, row_bad: vec![0, A17_BAD_FLOOR] };
        assert!(!bad_v.is_ok());
        assert_eq!(scale_a17_ref::MAX_PRODUCT_SPREAD_BINADES, 12);
    }

    #[test]
    fn cpu_ref_holds_tiny_tiles_at_minus_126_and_the_guard_refuses_out_of_range() {
        for (words, want_e, want_spread) in tiny_cases() {
            let x = tiny_tensor(words);
            let (e, nz, spread) = enforce_k1_7_scales_cpu_ref(&x, 1, 4 * A17_TILE, 1).unwrap();
            assert_eq!((e.as_slice(), spread), (&want_e[..], want_spread), "{words:x?}");
            assert_eq!(nz, words.iter().map(|&w| (w != 0) as u8).collect::<Vec<_>>());
            assert!(twin::row_flags(&words, &e, &nz).iter().all(|&f| f == 0));
            // the claims one step past the clamp are refused by name, with BAD_RANGE in the twin
            for (t, bad) in [(0usize, A17_UE8M0_MIN_EXP - 1), (0, A17_UE8M0_MAX_EXP + 1)] {
                let mut ec = e.clone();
                ec[t] = bad;
                let err = scale_a17_ref::verify_a17_row(&words, &ec, &nz).unwrap_err();
                assert_eq!(err.name(), NAME_A17_RANGE, "{words:x?} c={bad}");
                assert_ne!(twin::row_flags(&words, &ec, &nz)[t] & A17_BAD_RANGE, 0);
                assert!(max_row_spread_from_scales(&ec, &nz, 4).unwrap_err().starts_with(NAME_A17_RANGE));
            }
        }
        assert_eq!(max_row_spread_from_scales(&[-126, -126], &[1, 1], 2), Ok(0));
        assert_eq!(max_row_spread_from_scales(&[126, 120], &[1, 1], 2), Ok(6));
        for bad in [-127, 127, i32::MIN, i32::MAX] {
            let err = max_row_spread_from_scales(&[bad, -126], &[1, 1], 2).unwrap_err();
            assert!(err.starts_with(NAME_A17_RANGE), "{err}");
        }
    }

    #[cfg(feature = "cuda_kernels")]
    #[test]
    fn gpu_parity_and_tamper_refusal_when_cuda_device_present() {
        // On CPU-only build boxes (e.g. tv-build1), skip CUDA execution cleanly;
        // on GPU boxes (e.g. tv-rp-sxm1), run full H100 KAT parity + tamper refusal.
        let has_dev = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_device_sync() == 0 };
        if !has_dev {
            let _ = crate::gpu1to1::k2_ffi::clear_error();
            return;
        }
        let mut tiles_verified = 0usize;
        for s in &kat::SHAPES {
            let x = kat::tensor(s.seed, s.rows, s.k, s.tile_rows);
            let (gpu_e, gpu_nz, gpu_spread) =
                enforce_k1_7_scales_on_tensor(&x, s.rows, s.k, s.tile_rows).unwrap();
            let (cpu_e, cpu_nz, cpu_spread) =
                enforce_k1_7_scales_cpu_ref(&x, s.rows, s.k, s.tile_rows).unwrap();
            assert_eq!(gpu_e, cpu_e, "{} GPU vs CPU e_clamped", s.name);
            assert_eq!(gpu_nz, cpu_nz, "{} GPU vs CPU nz", s.name);
            assert_eq!(gpu_spread, cpu_spread, "{} GPU vs CPU spread", s.name);
            assert!(gpu_spread <= A17_CLAMP_BINADES_PER_OP && gpu_spread <= A17_MAX_PRODUCT_SPREAD);
            tiles_verified += gpu_e.len();
        }
        assert!(tiles_verified > 0);

        // Negative control on GPU: tamper 1 active tile exponent -> verify_a17_scales_with_claims_dev refuses.
        let s0 = &kat::SHAPES[0];
        let x0 = kat::tensor(s0.seed, s0.rows, s0.k, s0.tile_rows);
        let shape = A17TileShape::new(s0.rows, s0.k, s0.tile_rows).unwrap();
        let mut d_x = A17DevBuf::<u32>::alloc(shape.n_elems(), true).unwrap();
        d_x.upload_prefix(&x0).unwrap();
        let scales = compute_a17_scales_dev(&d_x, shape).unwrap();
        assert!(verify_a17_scales_dev(&scales).unwrap().is_ok());

        let mut e_tampered = scales.download_e_clamped().unwrap();
        let nz_honest = scales.download_nz().unwrap();
        let idx = nz_honest.iter().position(|&z| z == 1).expect("active tile");
        e_tampered[idx] -= 1;
        let mut d_e_bad = A17DevBuf::<i32>::alloc(shape.n_tiles(), true).unwrap();
        d_e_bad.upload_prefix(&e_tampered).unwrap();
        let v_bad = verify_a17_scales_with_claims_dev(&scales, &d_e_bad, scales.d_nz()).unwrap();
        let minus1_bits = A17_BAD_UPPER | A17_BAD_FLOOR | A17_BAD_RANGE;
        assert!(!v_bad.is_ok() && v_bad.n_bad >= 1 && (v_bad.or_bad & minus1_bits) != 0);

        // D12 = K1-7 range clamp on GPU: tiny tiles held at -126, claims past it refused
        let (mut range_refused, mut minus126_accepted) = (0usize, 0usize);
        for (words, want_e, want_spread) in tiny_cases() {
            let xt = tiny_tensor(words);
            let (te, tnz, tsp) = enforce_k1_7_scales_on_tensor(&xt, 1, 4 * A17_TILE, 1).unwrap();
            assert_eq!((te.as_slice(), tsp), (&want_e[..], want_spread), "GPU {words:x?}");
            assert_eq!((te.clone(), tnz.clone(), tsp), enforce_k1_7_scales_cpu_ref(&xt, 1, 4 * A17_TILE, 1).unwrap());
            let shape_t = A17TileShape::new(1, 4 * A17_TILE, 1).unwrap();
            let mut d_xt = A17DevBuf::<u32>::alloc(shape_t.n_elems(), true).unwrap();
            d_xt.upload_prefix(&xt).unwrap();
            let st = compute_a17_scales_dev(&d_xt, shape_t).unwrap();
            for t in (0..4).filter(|&t| tnz[t] == 1) {
                for claim in [A17_UE8M0_MIN_EXP - 1, A17_UE8M0_MIN_EXP, A17_UE8M0_MAX_EXP + 1] {
                    let mut ec = te.clone();
                    ec[t] = claim;
                    let mut d_ec = A17DevBuf::<i32>::alloc(4, true).unwrap();
                    d_ec.upload_prefix(&ec).unwrap();
                    let v = verify_a17_scales_with_claims_dev(&st, &d_ec, st.d_nz()).unwrap();
                    let flags = twin::row_flags(&words, &ec, &tnz).iter().fold(0, |o, &f| o | f);
                    assert_eq!(v.or_bad, flags, "GPU flags {words:x?} t={t} c={claim}");
                    assert_eq!(v.is_ok(), scale_a17_ref::verify_a17_row(&words, &ec, &tnz).is_ok());
                    if claim != A17_UE8M0_MIN_EXP {
                        assert_ne!(v.or_bad & A17_BAD_RANGE, 0, "GPU {words:x?} t={t} c={claim}");
                        range_refused += 1;
                    } else if v.is_ok() {
                        minus126_accepted += 1;
                    }
                }
            }
        }
        assert!(range_refused > 0 && minus126_accepted > 0);
        eprintln!(
            "A17_GPU_VERIFIED shapes={} tiles={} tamper_n_bad={} tamper_or_bad={:#x} range_refused={range_refused} minus126_accepted={minus126_accepted}",
            kat::SHAPES.len(),
            tiles_verified,
            v_bad.n_bad,
            v_bad.or_bad
        );
    }
}
