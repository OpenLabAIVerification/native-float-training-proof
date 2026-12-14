//! A4 FFI. Entry points `zkml_1to1_a4_<name>` live in
//! `cuda/1to1/a4_*.cu`; each returns 0, a `cudaError_t` or a negative code of
//! ours. A test-only entry sits behind `feature = "gk_test"`.

use crate::gpu1to1::core::S;
use std::ffi::c_void;

/// `cuda/1to1/a4_witness.cu` `A4WitParams`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct WitParamsC {
    pub n: u64,
    pub cpr: u64,
    pub d_cap: u64,
    pub q_bits: u32,
    pub n_cols: u32,
    pub z_col: i32,
    pub sgn_q_col: i32,
    pub sgn_r_col: i32,
    pub tie_col: i32,
    pub q_col: i32,
    pub pt_col: i32,
    pub wt_col: i32,
    pub g_base: [u32; 3],
    pub g_n: [u32; 3],
    pub g_w: [[u32; 8]; 3],
    pub block: u32,
}

/// `cuda/1to1/a4_lookup.cu` `A4LookParams`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct LookParamsC {
    pub n: u64,
    pub mu: S,
    pub n_slots: u32,
    pub block: u32,
    pub col: [i32; 32],
    pub tag: [u64; 32],
}

/// `cuda/1to1/a4_zc0.cu` `A4ZcCtx`: the device row source of round 0.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct ZcCtxC {
    pub cols: *const u64,
    pub eq: *const u64,
    pub d: *const u64,
    pub ncv: u64,
    pub nu: [S; 10],
    pub sgn_q_col: i32,
    pub sgn_r_col: i32,
    pub tie_col: i32,
    pub q_col: i32,
    pub pt_col: i32,
    pub wt_col: i32,
    pub g_base: [u32; 3],
    pub g_n: [u32; 3],
    pub g_w: [[u32; 8]; 3],
}

unsafe extern "C" {
    pub(crate) fn zkml_1to1_a4_zc0_msg(
        ctx: *const c_void,
        n: usize,
        live_mask: u32,
        d_scratch: *mut u64,
        d_msg8: *mut u64,
        s: *mut c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_a4_zc0_fold(
        ctx: *const c_void,
        n: usize,
        live_mask: u32,
        r: *const u64,
        d_out: *mut u64,
        s: *mut c_void,
    ) -> i32;
    /// `cudaGetLastError()`: clears a pending error and returns it.
    pub(crate) fn zkml_1to1_a4_clear_error() -> i32;
    pub(crate) fn zkml_1to1_a4_witness(
        pp: *const WitParamsC,
        z2: *const u64,
        d: *const u64,
        cols: *const *mut u64,
        d_err: *mut i32,
        s: *mut c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_a4_lookup(
        pp: *const LookParamsC,
        cols: *const *const u64,
        out: *mut u64,
        s: *mut c_void,
    ) -> i32;
}

/// Clears a pending CUDA error before a hook returns `None`.
pub(crate) fn clear_error() -> i32 {
    // SAFETY: no arguments; the entry only calls `cudaGetLastError`.
    unsafe { zkml_1to1_a4_clear_error() }
}
