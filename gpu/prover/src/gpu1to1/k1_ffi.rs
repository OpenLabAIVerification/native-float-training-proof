//! K1 FFI. Entry points `zkml_1to1_k1_<name>` live in
//! `cuda/1to1/k1_*.cu`; each returns 0, a `cudaError_t` or a negative code of
//! ours. A test-only entry sits behind `feature = "gk_test"`.

use std::ffi::c_void;

pub(crate) type Raw = *mut c_void;

unsafe extern "C" {
    /// `cudaGetLastError()`: clears a pending error and returns it.
    pub(crate) fn zkml_1to1_k1_clear_error() -> i32;
    pub(crate) fn zkml_1to1_k1_scratch_bytes(n: usize, elem: usize) -> usize;
    pub(crate) fn zkml_1to1_k1_zero(p: Raw, bytes: usize, s: Raw) -> i32;
    pub(crate) fn zkml_1to1_k1_map_b(op: u32, x: *const u64, c: u64, out: *mut u64, n: usize, s: Raw) -> i32;
    /// `c`: EXT_D canonical limbs on the host.
    pub(crate) fn zkml_1to1_k1_map_e(op: u32, x: *const u64, c: *const u64, out: *mut u64, n: usize, s: Raw) -> i32;
    pub(crate) fn zkml_1to1_k1_lift(x: *const u64, out: *mut u64, n: usize, s: Raw) -> i32;
    pub(crate) fn zkml_1to1_k1_zip_b(op: u32, a: *const u64, b: *const u64, c: u64, out: *mut u64, n: usize, s: Raw)
    -> i32;
    pub(crate) fn zkml_1to1_k1_zip_e(
        op: u32,
        a: *const u64,
        b: *const u64,
        c: *const u64,
        out: *mut u64,
        n: usize,
        s: Raw,
    ) -> i32;
    pub(crate) fn zkml_1to1_k1_zip_be(
        op: u32,
        a: *const u64,
        b: *const u64,
        c: *const u64,
        out: *mut u64,
        n: usize,
        s: Raw,
    ) -> i32;
    pub(crate) fn zkml_1to1_k1_scan_b(kind: u32, x: *const u64, out: *mut u64, n: usize, scratch: *mut u64, s: Raw)
    -> i32;
    pub(crate) fn zkml_1to1_k1_scan_e(kind: u32, x: *const u64, out: *mut u64, n: usize, scratch: *mut u64, s: Raw)
    -> i32;
    pub(crate) fn zkml_1to1_k1_scan_u64(excl: i32, x: *const u64, out: *mut u64, n: usize, scratch: *mut u64, s: Raw)
    -> i32;
    pub(crate) fn zkml_1to1_k1_seg_sum_b(
        x: *const u64,
        n: usize,
        off: *const u64,
        n_seg: usize,
        out: *mut u64,
        d_err: *mut i32,
        s: Raw,
    ) -> i32;
    pub(crate) fn zkml_1to1_k1_seg_sum_e(
        x: *const u64,
        n: usize,
        off: *const u64,
        n_seg: usize,
        out: *mut u64,
        d_err: *mut i32,
        s: Raw,
    ) -> i32;
    pub(crate) fn zkml_1to1_k1_seg_sum_u64_wide(
        x: *const u64,
        n: usize,
        off: *const u64,
        n_seg: usize,
        out: *mut u64,
        d_err: *mut i32,
        s: Raw,
    ) -> i32;
    pub(crate) fn zkml_1to1_k1_sum_b(x: *const u64, n: usize, d_out: *mut u64, scratch: *mut u64, s: Raw) -> i32;
    pub(crate) fn zkml_1to1_k1_sum_e(x: *const u64, n: usize, d_out: *mut u64, scratch: *mut u64, s: Raw) -> i32;
    pub(crate) fn zkml_1to1_k1_gather(
        elem: u32,
        src: *const c_void,
        src_len: usize,
        idx: *const u32,
        out: *mut c_void,
        n: usize,
        d_err: *mut i32,
        s: Raw,
    ) -> i32;
    pub(crate) fn zkml_1to1_k1_scatter(
        elem: u32,
        src: *const c_void,
        idx: *const u32,
        out: *mut c_void,
        out_len: usize,
        n: usize,
        mark: *mut u32,
        d_err: *mut i32,
        s: Raw,
    ) -> i32;
    pub(crate) fn zkml_1to1_k1_batch_inverse_b(
        x: *const u64,
        mask: *const u8,
        out: *mut u64,
        n: usize,
        z2z: i32,
        d_err: *mut i32,
        s: Raw,
    ) -> i32;
    pub(crate) fn zkml_1to1_k1_batch_inverse_e(
        x: *const u64,
        mask: *const u8,
        out: *mut u64,
        n: usize,
        z2z: i32,
        d_err: *mut i32,
        s: Raw,
    ) -> i32;
    pub(crate) fn zkml_1to1_k1_histogram(
        keys: *const u32,
        n: usize,
        counts: *mut u64,
        n_bins: usize,
        d_err: *mut i32,
        s: Raw,
    ) -> i32;
    pub(crate) fn zkml_1to1_k1_counts_to_field(counts: *const u64, out: *mut u64, n: usize, s: Raw) -> i32;
}

/// Clears a pending CUDA error before a hook returns `None`.
pub(crate) fn clear_error() -> i32 {
    // SAFETY: no arguments; the entry only calls `cudaGetLastError`.
    unsafe { zkml_1to1_k1_clear_error() }
}

/// Runs one device entry. In tests, `set_fault(k)` makes the k-th later call
/// fail with a real pending CUDA error (`gk_test`) or a forced code.
pub(crate) fn call(f: impl FnOnce() -> i32) -> i32 {
    #[cfg(test)]
    if let Some(rc) = fault::fire() {
        return rc;
    }
    f()
}

#[cfg(test)]
pub(crate) mod fault {
    use std::cell::Cell;
    thread_local! { static AT: Cell<u32> = const { Cell::new(0) }; }

    /// Fail the k-th guarded call from now (1 = the next one); 0 turns it off.
    pub(crate) fn set_fault(k: u32) {
        AT.with(|a| a.set(k));
    }

    pub(super) fn fire() -> Option<i32> {
        let hit = AT.with(|a| match a.get() {
            0 => false,
            1 => {
                a.set(0);
                true
            }
            k => {
                a.set(k - 1);
                false
            }
        });
        if !hit {
            return None;
        }
        #[cfg(feature = "gk_test")]
        {
            // SAFETY: no arguments.
            Some(unsafe { super::zkml_1to1_k1_test_fault() })
        }
        #[cfg(not(feature = "gk_test"))]
        {
            Some(-100)
        }
    }
}

// Test-only entries (`cuda/1to1/k1_test.cu`): only in the `gk_test` build.
#[cfg(all(test, feature = "gk_test"))]
unsafe extern "C" {
    pub(crate) fn zkml_1to1_k1_test_fault() -> i32;
    pub(crate) fn zkml_1to1_k1_test_frozen(
        which: u32,
        x: *const u64,
        out: *mut u64,
        n: usize,
        off: *const u64,
        n_seg: usize,
        s: Raw,
    ) -> i32;
    pub(crate) fn zkml_1to1_k1_test_keys(out: *mut u32, n: usize, mode: u32, c: u32, m: u64, s: Raw) -> i32;
}
