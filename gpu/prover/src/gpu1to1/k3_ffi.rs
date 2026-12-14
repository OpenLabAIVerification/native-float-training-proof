//! K3 FFI. Entry points `zkml_1to1_k3_<name>` live in
//! `cuda/1to1/k3_*.cu`; each returns 0, a `cudaError_t` or a negative code of
//! ours. A test-only entry sits behind `feature = "gk_test"`.

use std::ffi::c_void;

unsafe extern "C" {
    /// `cudaGetLastError()`: clears a pending error and returns it.
    pub(crate) fn zkml_1to1_k3_clear_error() -> i32;
    pub(crate) fn zkml_1to1_k3_mailbox_alloc(words: usize, host: *mut *mut u64, dev: *mut *mut u64) -> i32;
    pub(crate) fn zkml_1to1_k3_mailbox_free(host: *mut u64) -> i32;
    /// 0 idle, 600 (`cudaErrorNotReady`) busy, else an error.
    pub(crate) fn zkml_1to1_k3_stream_query(s: *mut c_void) -> i32;
    pub(crate) fn zkml_1to1_k3_sc2_round(
        f: *const u64,
        g: *const u64,
        len: usize,
        base: i32,
        scratch: *mut u64,
        mb: *mut u64,
        seq: u64,
        s: *mut c_void,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn zkml_1to1_k3_sc2_fold_round(
        sf: *const u64,
        sg: *const u64,
        df: *mut u64,
        dg: *mut u64,
        src_len: usize,
        base_src: i32,
        r: *const u64,
        scratch: *mut u64,
        mb: *mut u64,
        seq: u64,
        s: *mut c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_k3_sc2_last(
        sf: *const u64,
        sg: *const u64,
        base_src: i32,
        r: *const u64,
        mb: *mut u64,
        seq: u64,
        s: *mut c_void,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn zkml_1to1_k3_sc3_round(
        f: *const u64,
        g: *const u64,
        h: *const u64,
        len: usize,
        scratch: *mut u64,
        mb: *mut u64,
        seq: u64,
        s: *mut c_void,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn zkml_1to1_k3_sc3_fold_round(
        sf: *const u64,
        sg: *const u64,
        sh: *const u64,
        df: *mut u64,
        dg: *mut u64,
        dh: *mut u64,
        src_len: usize,
        r: *const u64,
        scratch: *mut u64,
        mb: *mut u64,
        seq: u64,
        s: *mut c_void,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn zkml_1to1_k3_sc3_last(
        sf: *const u64,
        sg: *const u64,
        sh: *const u64,
        r: *const u64,
        mb: *mut u64,
        seq: u64,
        s: *mut c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_k3_stream_sync(s: *mut c_void) -> i32;
    /// Resident tail, steps `i0..=n`; `lvp` holds 6 level pointers (f, g per level).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn zkml_1to1_k3_sc2_tail(
        lvp: *const *const u64,
        len: usize,
        i0: u32,
        n: u32,
        base0: i32,
        scratch: *mut u64,
        mb: *mut u64,
        cmd: *const u64,
        cseq0: u64,
        s: *mut c_void,
    ) -> i32;
    /// As `zkml_1to1_k3_sc2_tail`, 9 level pointers (f, g, h per level).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn zkml_1to1_k3_sc3_tail(
        lvp: *const *const u64,
        len: usize,
        i0: u32,
        n: u32,
        scratch: *mut u64,
        mb: *mut u64,
        cmd: *const u64,
        cseq0: u64,
        s: *mut c_void,
    ) -> i32;
    /// One thread copies `MB_WORDS` words from `d_msg8` to the mailbox, then posts `seq`.
    pub(crate) fn zkml_1to1_k3_post8(d_msg8: *const u64, mb: *mut u64, seq: u64, s: *mut c_void) -> i32;
    /// `k3::scratch_bytes(n)` of `k3.cuh`.
    pub(crate) fn zkml_1to1_k3_stacked_scratch_bytes(n: usize) -> usize;
    pub(crate) fn zkml_1to1_k3_eq(pt: *const u64, n_vars: usize, out: *mut u64, s: *mut c_void) -> i32;
    pub(crate) fn zkml_1to1_k3_fold(
        x: *const u64,
        len: usize,
        base: i32,
        r: *const u64,
        out: *mut u64,
        s: *mut c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_k3_first(x: *const u64, base: i32, out: *mut u64, s: *mut c_void) -> i32;
    pub(crate) fn zkml_1to1_k3_restrict(
        m: *const u64,
        eq: *const u64,
        rows: usize,
        cols: usize,
        collapse_rows: i32,
        out: *mut u64,
        s: *mut c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_k3_rlc(
        d_bufs: *const *const u64,
        d_coefs: *const u64,
        m: usize,
        n: usize,
        out: *mut u64,
        s: *mut c_void,
    ) -> i32;
    /// Batched round 0 (`k3_batch.cu`): m instances of `len`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn zkml_1to1_k3_b2_round(
        f: *const u64,
        g: *const u64,
        w: *const u64,
        m: usize,
        len: usize,
        scratch: *mut u64,
        mb: *mut u64,
        seq: u64,
        s: *mut c_void,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn zkml_1to1_k3_b2_fold_round(
        sf: *const u64,
        sg: *const u64,
        df: *mut u64,
        dg: *mut u64,
        w: *const u64,
        m: usize,
        src_len: usize,
        r: *const u64,
        scratch: *mut u64,
        mb: *mut u64,
        seq: u64,
        s: *mut c_void,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn zkml_1to1_k3_b2_last(
        sf: *const u64,
        sg: *const u64,
        df: *mut u64,
        dg: *mut u64,
        m: usize,
        r: *const u64,
        s: *mut c_void,
    ) -> i32;
}

/// `cudaErrorNotReady`.
pub(crate) const NOT_READY: i32 = 600;
/// Words of 4 E: `k3::MB_WORDS` in `k3.cuh` (8 at EXT_D = 2).
pub(crate) const MB_WORDS: usize = 4 * crate::gpu1to1::core::EXT_D;
/// Scratch words of a round launch: `k3::eng::SCRATCH_WORDS` in `k3.cuh`.
pub(crate) const SCRATCH_WORDS: usize = 1024 * MB_WORDS + 2;

/// Clears a pending CUDA error before a hook returns `None`.
pub(crate) fn clear_error() -> i32 {
    // SAFETY: no arguments; the entry only calls `cudaGetLastError`.
    unsafe { zkml_1to1_k3_clear_error() }
}

// Test-only entries (`cuda/1to1/k3_test_round0.cu`): only the `gk_test`
// build has them.
#[cfg(all(test, feature = "gk_test"))]
#[allow(dead_code)]
unsafe extern "C" {
    /// Leaves a pending launch error, for the hook error-clear case.
    pub(crate) fn zkml_1to1_k3_test_bad_launch() -> i32;
    pub(crate) fn zkml_1to1_k3_test_hash_msg_ref_s2(
        ctx: *const std::ffi::c_void,
        n: usize,
        live_mask: u32,
        d_scratch: *mut u64,
        d_msg8: *mut u64,
        s: *mut std::ffi::c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_k3_test_hash_fold_ref_s2(
        ctx: *const std::ffi::c_void,
        n: usize,
        live_mask: u32,
        r: *const u64,
        d_out: *mut u64,
        s: *mut std::ffi::c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_k3_test_hash_msg_ref_s8(
        ctx: *const std::ffi::c_void,
        n: usize,
        live_mask: u32,
        d_scratch: *mut u64,
        d_msg8: *mut u64,
        s: *mut std::ffi::c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_k3_test_hash_fold_ref_s8(
        ctx: *const std::ffi::c_void,
        n: usize,
        live_mask: u32,
        r: *const u64,
        d_out: *mut u64,
        s: *mut std::ffi::c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_k3_test_hash_msg_s1(
        ctx: *const std::ffi::c_void,
        n: usize,
        live_mask: u32,
        d_scratch: *mut u64,
        d_msg8: *mut u64,
        s: *mut std::ffi::c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_k3_test_hash_fold_s1(
        ctx: *const std::ffi::c_void,
        n: usize,
        live_mask: u32,
        r: *const u64,
        d_out: *mut u64,
        s: *mut std::ffi::c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_k3_test_hash_msg_s2(
        ctx: *const std::ffi::c_void,
        n: usize,
        live_mask: u32,
        d_scratch: *mut u64,
        d_msg8: *mut u64,
        s: *mut std::ffi::c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_k3_test_hash_fold_s2(
        ctx: *const std::ffi::c_void,
        n: usize,
        live_mask: u32,
        r: *const u64,
        d_out: *mut u64,
        s: *mut std::ffi::c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_k3_test_hash_msg_s4(
        ctx: *const std::ffi::c_void,
        n: usize,
        live_mask: u32,
        d_scratch: *mut u64,
        d_msg8: *mut u64,
        s: *mut std::ffi::c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_k3_test_hash_fold_s4(
        ctx: *const std::ffi::c_void,
        n: usize,
        live_mask: u32,
        r: *const u64,
        d_out: *mut u64,
        s: *mut std::ffi::c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_k3_test_hash_msg_s8(
        ctx: *const std::ffi::c_void,
        n: usize,
        live_mask: u32,
        d_scratch: *mut u64,
        d_msg8: *mut u64,
        s: *mut std::ffi::c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_k3_test_hash_fold_s8(
        ctx: *const std::ffi::c_void,
        n: usize,
        live_mask: u32,
        r: *const u64,
        d_out: *mut u64,
        s: *mut std::ffi::c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_k3_test_cols_msg_s1(c: *const c_void, n: usize, m: u32, scr: *mut u64, msg: *mut u64, s: *mut c_void) -> i32;
    pub(crate) fn zkml_1to1_k3_test_cols_msg_s2(c: *const c_void, n: usize, m: u32, scr: *mut u64, msg: *mut u64, s: *mut c_void) -> i32;
    pub(crate) fn zkml_1to1_k3_test_cols_msg_s4(c: *const c_void, n: usize, m: u32, scr: *mut u64, msg: *mut u64, s: *mut c_void) -> i32;
    pub(crate) fn zkml_1to1_k3_test_cols_msg_s8(c: *const c_void, n: usize, m: u32, scr: *mut u64, msg: *mut u64, s: *mut c_void) -> i32;
    pub(crate) fn zkml_1to1_k3_test_cols_fold_s1(c: *const c_void, n: usize, m: u32, r: *const u64, out: *mut u64, s: *mut c_void) -> i32;
    pub(crate) fn zkml_1to1_k3_test_cols_fold_s2(c: *const c_void, n: usize, m: u32, r: *const u64, out: *mut u64, s: *mut c_void) -> i32;
    pub(crate) fn zkml_1to1_k3_test_cols_fold_s4(c: *const c_void, n: usize, m: u32, r: *const u64, out: *mut u64, s: *mut c_void) -> i32;
    pub(crate) fn zkml_1to1_k3_test_cols_fold_s8(c: *const c_void, n: usize, m: u32, r: *const u64, out: *mut u64, s: *mut c_void) -> i32;
    pub(crate) fn zkml_1to1_k3_test_round0_msg2(
        w: *const u64,
        fg: *const u64,
        n: usize,
        live_mask: u32,
        d_msg8: *mut u64,
        s: *mut std::ffi::c_void,
    ) -> i32;
    pub(crate) fn zkml_1to1_k3_test_round0_fold2(
        w: *const u64,
        fg: *const u64,
        n: usize,
        live_mask: u32,
        r: *const u64,
        d_out: *mut u64,
        s: *mut std::ffi::c_void,
    ) -> i32;
}
