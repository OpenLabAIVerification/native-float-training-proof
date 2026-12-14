//! A2A FFI. Entry points `zkml_1to1_a2a_<name>` live in
//! `cuda/1to1/a2a_*.cu`; each returns 0, a `cudaError_t` or a negative code of
//! ours. A test-only entry sits behind `feature = "gk_test"`.

use crate::gpu1to1::a2a::WitDesc;
use std::ffi::c_void;

unsafe extern "C" {
    /// `cudaGetLastError()`: clears a pending error and returns it.
    pub(crate) fn zkml_1to1_a2a_clear_error() -> i32;

    /// The witness kernel (`cuda/1to1/a2a_witness.cu`). `cols`: a device array
    /// of `n_cols` column pointers; `pairs`: 256 x `(a, q)`; `d_err`: one u32.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn zkml_1to1_a2a_witness(
        wide: *const u64,
        codes: *const u8,
        pairs: *const i64,
        desc: *const WitDesc,
        cols: *const *mut u64,
        sat: *mut u8,
        d_err: *mut u32,
        n: usize,
        s: *mut c_void,
    ) -> i32;

    /// Round 0 of the cast zero-check (`cuda/1to1/a2a_zc0.cu`), the K3
    /// `Round0` pair; `ctx` is a host pointer to an `a2a::ZcCtx`.
    pub(crate) fn zkml_1to1_a2a_zc0_msg(
        ctx: *const c_void,
        n: usize,
        live_mask: u32,
        d_scratch: *mut u64,
        d_msg8: *mut u64,
        s: *mut c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_a2a_zc0_fold(
        ctx: *const c_void,
        n: usize,
        live_mask: u32,
        r: *const u64,
        d_out: *mut u64,
        s: *mut c_void,
    ) -> i32;

    /// `keep[i] = 1`, then 0 at each exception index; `d_err` is set on an
    /// index `>= n`.
    pub(crate) fn zkml_1to1_a2a_keep(
        keep: *mut u64,
        n: usize,
        idx: *const u32,
        m: usize,
        d_err: *mut u32,
        s: *mut c_void,
    ) -> i32;

    /// The per-block fp8 operand cast (`cuda/1to1/a2a_castblk.cu`). `bexp`,
    /// `bfac`: one entry per block; `table`: 256 embeds; `*out`: a new
    /// `cudaMalloc` of `n` u64 that the caller owns. `fp8_grid`: 1 = OCP448.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn zkml_1to1_a2a_cast_blocked(
        v: *const u64,
        n: i64,
        p2: u64,
        block: i64,
        bexp: *const i32,
        bfac: *const u64,
        table: *const u64,
        codes: *mut u8,
        bad: *mut u64,
        out: *mut *mut u64,
        fp8_grid: i32,
        s: *mut c_void,
    ) -> i32;
}

/// Clears a pending CUDA error before a hook returns `None`.
pub(crate) fn clear_error() -> i32 {
    // SAFETY: no arguments; the entry only calls `cudaGetLastError`.
    unsafe { zkml_1to1_a2a_clear_error() }
}
