//! fwdm module M kernels (cuda/1to1/fwdm_mlp.cu): the h operand edge on device
//! buffers. Every launch only enqueues on the given stream: no sync, no
//! allocation, no download. Pointers are device addresses (arena regions).

use crate::gpu1to1::a8::cuda;
use crate::gpu1to1::core::{DevErr, DevResult};
use crate::gpu1to1::k2::Stream;
use std::ffi::c_void;

unsafe extern "C" {
    fn zkml_1to1_fwdm_hscan(v: *const u64, n: i64, p2: u64, block: i64, bmax: *mut u64, glob: *mut u64, st: *mut c_void) -> i32;
    fn zkml_1to1_fwdm_fb(
        bmax: *const u64,
        nb: i64,
        glob: *const u64,
        sat_m: u32,
        sat_k: i32,
        fb: *mut u32,
        bexp: *mut i32,
        bfac: *mut u64,
        words: *mut u32,
        st: *mut c_void,
    ) -> i32;
    fn zkml_1to1_fwdm_castb(
        v: *const u64,
        n: i64,
        p2: u64,
        block: i64,
        bexp: *const i32,
        bfac: *const u64,
        table: *const u64,
        codes: *mut u8,
        out: *mut u64,
        refuse: *mut u32,
        fp8_grid: i32,
        st: *mut c_void,
    ) -> i32;
    fn zkml_1to1_fwdm_opedge(
        q: *const u8,
        n: i64,
        fracs: *const u32,
        block: i64,
        words: *const u32,
        kneg: i32,
        chunk: i64,
        rows: i64,
        sums: *mut u64,
        maxs: *mut u64,
        st: *mut c_void,
    ) -> i32;
    fn zkml_1to1_fwdm_hinit(glob: *mut u64, words: *mut u32, st: *mut c_void) -> i32;
    fn zkml_1to1_fwdm_pub32(src: *const u32, n: i32, dst: *mut u64, st: *mut c_void) -> i32;
    fn zkml_1to1_fwdm_chk_eq(a: *const u32, idx: i32, want: u32, refuse: *mut u32, st: *mut c_void) -> i32;
    fn zkml_1to1_fwdm_outred(out: *const u64, n: i64, words: *mut u32, kneg: i32, s_down: u32, red: *mut u64, st: *mut c_void) -> i32;
    fn zkml_1to1_fwdm_nprep(red: *const u64, sat_m: u32, sat_k: i32, budget: u32, bexp: *mut i32, bfac: *mut u64, nw: *mut u32, refuse: *mut u32, st: *mut c_void) -> i32;
    fn zkml_1to1_fwdm_red(v: *const u64, n: i64, p2: u64, glob: *mut u64, st: *mut c_void) -> i32;
    fn zkml_1to1_fwdm_cast(v: *const u64, n: i64, p2: u64, exp2: i32, fmt: i32, bits: *mut u8, out: *mut u64, bad: *mut u64, st: *mut c_void) -> i32;
    fn zkml_1to1_fwdm_bad_init(bad: *mut u64, st: *mut c_void) -> i32;
    fn zkml_1to1_fwdm_bad2refuse(bad: *const u64, refuse: *mut u32, st: *mut c_void) -> i32;
    fn zkml_1to1_fwdm_x3chk(red: *const u64, analytic: u32, committed: i32, want: u32, budget: u32, words: *mut u32, rb: *mut u32, rf: *mut u32, st: *mut c_void) -> i32;
    fn zkml_1to1_fwdm_mul(a: *const u64, b: *const u64, n: i64, y: *mut u64, st: *mut c_void) -> i32;
    fn zkml_1to1_fwdm_nonsat(v: *const u64, n: i64, p2: u64, sat_m: u32, sh: u32, refuse: *mut u32, st: *mut c_void) -> i32;
    fn zkml_1to1_fwdm_add(a: *const u64, b: *const u64, n: i64, y: *mut u64, st: *mut c_void) -> i32;
    fn zkml_1to1_fwdm_spread(sums: *const u64, maxs: *const u64, rows: i64, words: *mut u64, st: *mut c_void) -> i32;
    fn zkml_1to1_fwdm_bound(sp: *const u64, down_bits: u32, budget: u32, out: *mut u32, refuse: *mut u32, st: *mut c_void) -> i32;
    fn zkml_1to1_fwdm_outchk(red: *const u64, bound: *const u32, budget: u32, bits_out: *mut u32, refuse: *mut u32, st: *mut c_void) -> i32;
    fn zkml_1to1_fwdm_hscan_cf(v: *const u64, n: i64, p2: u64, block: i64, bmax: *mut u64, glob: *mut u64, st: *mut c_void) -> i32;
    fn zkml_1to1_fwdm_fb_cf(
        bmax: *const u64,
        nb: i64,
        glob: *const u64,
        sat_m: u32,
        sat_k: i32,
        fb: *mut u32,
        bexp: *mut i32,
        bfac: *mut u64,
        words: *mut u32,
        st: *mut c_void,
    ) -> i32;
    fn zkml_1to1_fwdm_hchk_cf(glob: *const u64, analytic: u32, budget: u32, refuse: *mut u32, st: *mut c_void) -> i32;
    fn zkml_1to1_fwdm_castb_cf(
        v: *const u64,
        n: i64,
        p2: u64,
        block: i64,
        fb: *const u32,
        bfac: *const u64,
        codes: *mut u8,
        out: *mut u64,
        refuse: *mut u32,
        fp8_grid: i32,
        st: *mut c_void,
    ) -> i32;
    fn zkml_1to1_fwdm_opedge_cf(
        q: *const u8,
        n: i64,
        fracs: *const u32,
        block: i64,
        words: *const u32,
        kneg: i32,
        chunk: i64,
        rows: i64,
        sums: *mut u64,
        maxs: *mut u64,
        st: *mut c_void,
    ) -> i32;
    fn zkml_1to1_fwdm_spread_cf(sums: *const u64, maxs: *const u64, rows: i64, words: *mut u64, st: *mut c_void) -> i32;
    fn zkml_1to1_fwdm_bound_cf(sp: *const u64, down_bits: u32, budget: u32, out: *mut u32, refuse: *mut u32, st: *mut c_void) -> i32;
    fn zkml_1to1_fwdm_red_cf(v: *const u64, n: i64, p2: u64, glob: *mut u64, st: *mut c_void) -> i32;
    fn zkml_1to1_fwdm_outchk_cf(red: *const u64, bound: *const u32, budget: u32, refuse: *mut u32, st: *mut c_void) -> i32;
    fn zkml_1to1_fwdm_nprep_cf(red: *const u64, sat_m: u32, sat_k: i32, budget: u32, op_out: *mut u32, refuse: *mut u32, st: *mut c_void) -> i32;
    fn zkml_1to1_fwdm_x3chk_cf(red: *const u64, analytic: u32, committed: i32, budget: u32, frac_out: *mut u32, refuse: *mut u32, st: *mut c_void) -> i32;
    fn zkml_1to1_fwdm_av_req_cf(
        av_gl: *const u64,
        p2: u64,
        den: *const u64,
        rows: i64,
        cols: i64,
        up: i32,
        inv2: u64,
        err: *mut u32,
        quot: *mut u64,
        qmag: *mut u64,
        rmag: *mut u64,
        flg: *mut u64,
        st: *mut c_void,
    ) -> i32;
    fn zkml_1to1_fwdm_silu_gather_cf(
        gate: *const u64,
        tab: *const u64,
        n: i64,
        p2: u64,
        exp2: i32,
        frac_ok: i32,
        fp8_grid: i32,
        out: *mut u64,
        st: *mut c_void,
    ) -> i32;
    fn zkml_1to1_fwdm_alloc_u64(n: i64, out: *mut *mut u64) -> i32;
}

thread_local! {
    static CUR: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Sets the thread-local stream for the next launches on this thread (0 = main stream).
/// Callers sharing a thread across different streams must call `set_stream` before each use.
pub fn set_stream(raw: *mut c_void) {
    CUR.with(|c| c.set(raw as usize));
}

fn st() -> *mut c_void {
    let c = CUR.with(|c| c.get());
    if c == 0 { Stream::main().raw() } else { c as *mut c_void }
}

/// Block maxima (`bmax`, one u64 per block) and `glob` = (max, OR) of the centred
/// magnitudes of `v * p2`; `glob` zeroed by the caller.
///
/// # Safety
/// Device pointers hold `n`, `ceil(n / block)` and 2 words.
pub unsafe fn hscan(v: *const u64, n: usize, p2: u64, block: usize, bmax: *mut u64, glob: *mut u64) -> DevResult<()> {
    let rc = unsafe { zkml_1to1_fwdm_hscan(v, n as i64, p2, block as i64, bmax, glob, st()) };
    cuda(rc, "fwdm: hscan")
}

/// Block fracs from the block maxima. `words` = [tf, min fb, max fb], zeroed to
/// [0, u32::MAX, 0] by the caller.
///
/// # Safety
/// Device pointers hold `nb` elements (`words`: 3).
#[allow(clippy::too_many_arguments)]
pub unsafe fn fb(
    bmax: *const u64,
    nb: usize,
    glob: *const u64,
    sat: (u32, i32),
    fb: *mut u32,
    bexp: *mut i32,
    bfac: *mut u64,
    words: *mut u32,
) -> DevResult<()> {
    let rc = unsafe { zkml_1to1_fwdm_fb(bmax, nb as i64, glob, sat.0, sat.1, fb, bexp, bfac, words, st()) };
    cuda(rc, "fwdm: fb")
}

/// Blocked fp8 cast of `v * p2`: `codes` (n bytes), the re-embed `out` (n words);
/// a magnitude of 2^62 or more writes its index + 1 to `refuse`.
///
/// # Safety
/// Device pointers hold the sizes named above; `table` 256 words.
#[allow(clippy::too_many_arguments)]
pub unsafe fn castb(
    v: *const u64,
    n: usize,
    p2: u64,
    block: usize,
    bexp: *const i32,
    bfac: *const u64,
    table: *const u64,
    codes: *mut u8,
    out: *mut u64,
    refuse: *mut u32,
    ocp448: bool,
) -> DevResult<()> {
    let rc =
        unsafe { zkml_1to1_fwdm_castb(v, n as i64, p2, block as i64, bexp, bfac, table, codes, out, refuse, ocp448 as i32, st()) };
    cuda(rc, "fwdm: castb")
}

/// Row L1 sums and maxima of the operand codes (`rows = ceil(n / chunk)` pairs of u64).
///
/// # Safety
/// Device pointers hold the sizes named above.
#[allow(clippy::too_many_arguments)]
pub unsafe fn opedge(
    q: *const u8,
    n: usize,
    fracs: *const u32,
    block: usize,
    words: *const u32,
    kneg: i32,
    chunk: usize,
    sums: *mut u64,
    maxs: *mut u64,
) -> DevResult<()> {
    let rows = n.div_ceil(chunk);
    let rc = unsafe { zkml_1to1_fwdm_opedge(q, n as i64, fracs, block as i64, words, kneg, chunk as i64, rows as i64, sums, maxs, st()) };
    cuda(rc, "fwdm: opedge")
}

/// Max over rows of the L1 sums and the maxima: 4 words.
///
/// # Safety
/// Device pointers hold `rows` pairs and 4 words.
pub unsafe fn spread(sums: *const u64, maxs: *const u64, rows: usize, words: *mut u64) -> DevResult<()> {
    let rc = unsafe { zkml_1to1_fwdm_spread(sums, maxs, rows as i64, words, st()) };
    cuda(rc, "fwdm: spread")
}

/// Wall-7 bound words `out` = [row L1 bits, max bits, implied]; `refuse` = 1 when
/// implied > budget.
///
/// # Safety
/// Device pointers: `sp` 4 u64, `out` 3 u32, `refuse` 1 u32.
pub unsafe fn bound(sp: *const u64, down_bits: u32, budget: u32, out: *mut u32, refuse: *mut u32) -> DevResult<()> {
    let rc = unsafe { zkml_1to1_fwdm_bound(sp, down_bits, budget, out, refuse, st()) };
    cuda(rc, "fwdm: bound")
}

/// M8: bits of the out buffer from its `fwdm_red` words must not exceed the bound.
///
/// # Safety
/// Device pointers: `red` 2 u64, `bound` 3 u32, `bits_out` 1 u32, `refuse` 1 u32.
pub unsafe fn outchk(red: *const u64, bound: *const u32, budget: u32, bits_out: *mut u32, refuse: *mut u32) -> DevResult<()> {
    let rc = unsafe { zkml_1to1_fwdm_outchk(red, bound, budget, bits_out, refuse, st()) };
    cuda(rc, "fwdm: outchk")
}

/// `y[i] = a[i] + b[i]` in the field; enqueue only (residual add of modules A and M).
///
/// # Safety
/// Device pointers hold `n` words each; `y` may alias `a`.
pub unsafe fn add(a: *const u64, b: *const u64, n: usize, y: *mut u64) -> DevResult<()> {
    let rc = unsafe { zkml_1to1_fwdm_add(a, b, n as i64, y, st()) };
    cuda(rc, "fwdm: add")
}

/// Zeroes `glob` (2 u64) and sets `words` to [0, u32::MAX, 0].
///
/// # Safety
/// Device pointers hold 2 u64 and 3 u32.
pub unsafe fn hinit(glob: *mut u64, words: *mut u32) -> DevResult<()> {
    let rc = unsafe { zkml_1to1_fwdm_hinit(glob, words, st()) };
    cuda(rc, "fwdm: hinit")
}

/// `dst[i] = src[i] as u64` for `i < n` (n <= 1024): publishes u32 words as scalar words.
///
/// # Safety
/// Device pointers hold `n` u32 and `n` u64.
pub unsafe fn pub32(src: *const u32, n: usize, dst: *mut u64) -> DevResult<()> {
    let rc = unsafe { zkml_1to1_fwdm_pub32(src, n as i32, dst, st()) };
    cuda(rc, "fwdm: pub32")
}

/// `*refuse = 1` when `a[idx] != want`.
///
/// # Safety
/// Device pointers hold `idx + 1` u32 and 1 u32.
pub unsafe fn chk_eq(a: *const u32, idx: usize, want: u32, refuse: *mut u32) -> DevResult<()> {
    let rc = unsafe { zkml_1to1_fwdm_chk_eq(a, idx as i32, want, refuse, st()) };
    cuda(rc, "fwdm: chk_eq")
}

/// Out reduction at the frac `(tf - min fb) - K_MIN + s_down` read from `words`
/// (the h edge words); writes that frac to `words[6]` and (max, OR) to `red`.
///
/// # Safety
/// Device pointers: `out` n words, `words` 8 u32, `red` 2 u64.
pub unsafe fn outred(out: *const u64, n: usize, words: *mut u32, kneg: i32, s_down: u32, red: *mut u64) -> DevResult<()> {
    let rc = unsafe { zkml_1to1_fwdm_outred(out, n as i64, words, kneg, s_down, red, st()) };
    cuda(rc, "fwdm: outred")
}

/// Normed edge prep from the (max, OR) words: writes `bexp[0] = -op_frac`, `bfac[0] = 1`,
/// `nw = [op_frac, bits]`; `refuse` = 1 when the bits exceed `budget`.
///
/// # Safety
/// Device pointers: `red` 2 u64, `bexp` 1 i32, `bfac` 1 u64, `nw` 2 u32, `refuse` 1 u32.
#[allow(clippy::too_many_arguments)]
pub unsafe fn nprep(red: *const u64, sat: (u32, i32), budget: u32, bexp: *mut i32, bfac: *mut u64, nw: *mut u32, refuse: *mut u32) -> DevResult<()> {
    let rc = unsafe { zkml_1to1_fwdm_nprep(red, sat.0, sat.1, budget, bexp, bfac, nw, refuse, st()) };
    cuda(rc, "fwdm: nprep")
}

/// (max, OR) of the centred magnitudes of `v * p2` into `glob` (2 u64, zeroed by the caller).
///
/// # Safety
/// Device pointers: `v` n words, `glob` 2 u64.
pub unsafe fn redf_fixed(v: *const u64, n: usize, p2: u64, glob: *mut u64) -> DevResult<()> {
    let rc = unsafe { zkml_1to1_fwdm_red(v, n as i64, p2, glob, st()) };
    cuda(rc, "fwdm: red")
}

/// Enqueue-only A8 cast (`fmt`: 0 FP8 Pierre480, 1 BF16, 2 FP8 OCP448) of `v * p2` at
/// target exponent `-exp2` into caller buffers: `bits` (1 or 2 bytes per element), `out`
/// (re-embedded words). A value of magnitude 2^62 or more writes its index + 1 to `refuse`
/// through the `bad` scratch (2 u64: bad word and a spare).
///
/// # Safety
/// Device pointers hold the sizes named above; `bad` 1 u64; `refuse` 1 u32.
#[allow(clippy::too_many_arguments)]
pub unsafe fn cast(v: *const u64, n: usize, p2: u64, exp2: i32, fmt: i32, bits: *mut u8, out: *mut u64, bad: *mut u64, refuse: *mut u32) -> DevResult<()> {
    let rc = unsafe { zkml_1to1_fwdm_bad_init(bad, st()) };
    cuda(rc, "fwdm: bad_init")?;
    let rc = unsafe { zkml_1to1_fwdm_cast(v, n as i64, p2, exp2, fmt, bits, out, bad, st()) };
    cuda(rc, "fwdm: cast")?;
    let rc = unsafe { zkml_1to1_fwdm_bad2refuse(bad, refuse, st()) };
    cuda(rc, "fwdm: bad2refuse")
}

/// x3 budget check from the (max, OR) words at the analytic frac.
///
/// # Safety
/// Device pointers: `red` 2 u64, `words` 2 u32, `refuse_budget` and `refuse_frac` 1 u32 each.
#[allow(clippy::too_many_arguments)]
pub unsafe fn x3chk(red: *const u64, analytic: u32, committed: bool, want: u32, budget: u32, words: *mut u32, refuse_budget: *mut u32, refuse_frac: *mut u32) -> DevResult<()> {
    let rc = unsafe { zkml_1to1_fwdm_x3chk(red, analytic, committed as i32, want, budget, words, refuse_budget, refuse_frac, st()) };
    cuda(rc, "fwdm: x3chk")
}

/// `y[i] = a[i] * b[i]` in the field; enqueue only (the Hadamard product).
///
/// # Safety
/// Device pointers hold `n` words each; `y` may alias `a`.
pub unsafe fn mul(a: *const u64, b: *const u64, n: usize, y: *mut u64) -> DevResult<()> {
    let rc = unsafe { zkml_1to1_fwdm_mul(a, b, n as i64, y, st()) };
    cuda(rc, "fwdm: mul")
}

/// Non-saturable bound check: `|v * p2| <= sat_m * 2^sh` (centred); a failing element
/// writes its index + 1 to `refuse`.
///
/// # Safety
/// Device pointers: `v` n words, `refuse` 1 u32.
pub unsafe fn nonsat(v: *const u64, n: usize, p2: u64, sat_m: u32, sh: u32, refuse: *mut u32) -> DevResult<()> {
    let rc = unsafe { zkml_1to1_fwdm_nonsat(v, n as i64, p2, sat_m, sh, refuse, st()) };
    cuda(rc, "fwdm: nonsat")
}

/// Constant-flow block maxima and global `(max, OR)` scan of `v * p2`.
///
/// # Safety
/// Device pointers hold `n`, `ceil(n / block)` and 2 words.
pub unsafe fn hscan_cf(v: *const u64, n: usize, p2: u64, block: usize, bmax: *mut u64, glob: *mut u64) -> DevResult<()> {
    let rc = unsafe { zkml_1to1_fwdm_hscan_cf(v, n as i64, p2, block as i64, bmax, glob, st()) };
    cuda(rc, "fwdm: hscan_cf")
}

/// Constant-flow per-block fracs and factors from `bmax` and `glob`.
///
/// # Safety
/// Device pointers hold `nb` elements (`words`: 3).
#[allow(clippy::too_many_arguments)]
pub unsafe fn fb_cf(
    bmax: *const u64,
    nb: usize,
    glob: *const u64,
    sat: (u32, i32),
    fb: *mut u32,
    bexp: *mut i32,
    bfac: *mut u64,
    words: *mut u32,
) -> DevResult<()> {
    let rc = unsafe { zkml_1to1_fwdm_fb_cf(bmax, nb as i64, glob, sat.0, sat.1, fb, bexp, bfac, words, st()) };
    cuda(rc, "fwdm: fb_cf")
}

/// Constant-flow `guard_budget` check on `glob = [max, OR]` at `analytic`.
///
/// # Safety
/// Device pointers: `glob` 2 u64, `refuse` 1 u32.
pub unsafe fn hchk_cf(glob: *const u64, analytic: u32, budget: u32, refuse: *mut u32) -> DevResult<()> {
    let rc = unsafe { zkml_1to1_fwdm_hchk_cf(glob, analytic, budget, refuse, st()) };
    cuda(rc, "fwdm: hchk_cf")
}

/// Constant-flow blocked E4M3 FP8 cast and re-embed (no table lookup, no secret branch).
///
/// # Safety
/// Device pointers hold `n` elements (`fb`, `bfac`: `ceil(n / block)`; `codes` nullable).
#[allow(clippy::too_many_arguments)]
pub unsafe fn castb_cf(
    v: *const u64,
    n: usize,
    p2: u64,
    block: usize,
    fb: *const u32,
    bfac: *const u64,
    codes: *mut u8,
    out: *mut u64,
    refuse: *mut u32,
    ocp448: bool,
) -> DevResult<()> {
    let rc = unsafe { zkml_1to1_fwdm_castb_cf(v, n as i64, p2, block as i64, fb, bfac, codes, out, refuse, ocp448 as i32, st()) };
    cuda(rc, "fwdm: castb_cf")
}

/// Constant-flow row L1 sums and maxima from device FP8 codes and block fracs.
///
/// # Safety
/// Device pointers hold the sizes named above.
#[allow(clippy::too_many_arguments)]
pub unsafe fn opedge_cf(
    q: *const u8,
    n: usize,
    fracs: *const u32,
    block: usize,
    words: *const u32,
    kneg: i32,
    chunk: usize,
    sums: *mut u64,
    maxs: *mut u64,
) -> DevResult<()> {
    let rows = n.div_ceil(chunk);
    let rc = unsafe { zkml_1to1_fwdm_opedge_cf(q, n as i64, fracs, block as i64, words, kneg, chunk as i64, rows as i64, sums, maxs, st()) };
    cuda(rc, "fwdm: opedge_cf")
}

/// Constant-flow max over rows of `(sums, maxs)` into 4 u64 words.
///
/// # Safety
/// Device pointers hold `2 * rows` words (`words`: 4).
pub unsafe fn spread_cf(sums: *const u64, maxs: *const u64, rows: usize, words: *mut u64) -> DevResult<()> {
    let rc = unsafe { zkml_1to1_fwdm_spread_cf(sums, maxs, rows as i64, words, st()) };
    cuda(rc, "fwdm: spread_cf")
}

/// Constant-flow wall-7 bound from spread words into `out[0..3]` and `refuse`.
///
/// # Safety
/// Device pointers: `sp` 4 u64, `out` 3 u32, `refuse` 1 u32.
pub unsafe fn bound_cf(sp: *const u64, down_bits: u32, budget: u32, out: *mut u32, refuse: *mut u32) -> DevResult<()> {
    let rc = unsafe { zkml_1to1_fwdm_bound_cf(sp, down_bits, budget, out, refuse, st()) };
    cuda(rc, "fwdm: bound_cf")
}

/// Constant-flow `(max, OR)` reduction of `|v * p2|` into `glob[0..2]`.
///
/// # Safety
/// Device pointers: `v` n u64, `glob` 2 u64 (zeroed by caller).
pub unsafe fn red_cf(v: *const u64, n: usize, p2: u64, glob: *mut u64) -> DevResult<()> {
    let rc = unsafe { zkml_1to1_fwdm_red_cf(v, n as i64, p2, glob, st()) };
    cuda(rc, "fwdm: red_cf")
}

/// Constant-flow outbits check against `bound[2]` (bit 1) and `budget` (bit 2).
///
/// # Safety
/// Device pointers: `red` 2 u64, `bound` 3 u32, `refuse` 1 u32.
pub unsafe fn outchk_cf(red: *const u64, bound: *const u32, budget: u32, refuse: *mut u32) -> DevResult<()> {
    let rc = unsafe { zkml_1to1_fwdm_outchk_cf(red, bound, budget, refuse, st()) };
    cuda(rc, "fwdm: outchk_cf")
}

/// Constant-flow normed-edge prep: writes `op_out[0] = op_frac`, sets `refuse` if over budget.
///
/// # Safety
/// Device pointers: `red` 2 u64, `op_out` 1 u32, `refuse` 1 u32.
pub unsafe fn nprep_cf(red: *const u64, sat: (u32, i32), budget: u32, op_out: *mut u32, refuse: *mut u32) -> DevResult<()> {
    let rc = unsafe { zkml_1to1_fwdm_nprep_cf(red, sat.0, sat.1, budget, op_out, refuse, st()) };
    cuda(rc, "fwdm: nprep_cf")
}

/// Constant-flow x3 guard_budget + bf16_cast_committed frac: writes `frac_out[0] = x3_frac`.
///
/// # Safety
/// Device pointers: `red` 2 u64, `frac_out` 1 u32, `refuse` 1 u32.
pub unsafe fn x3chk_cf(red: *const u64, analytic: u32, committed: bool, budget: u32, frac_out: *mut u32, refuse: *mut u32) -> DevResult<()> {
    let rc = unsafe { zkml_1to1_fwdm_x3chk_cf(red, analytic, committed as i32, budget, frac_out, refuse, st()) };
    cuda(rc, "fwdm: x3chk_cf")
}

/// Constant-flow head-domain attention requant directly from resident `av` (gl64) and `den` (u64).
///
/// # Safety
/// Device pointers hold `rows * cols` elements (`den`: `rows`; `err`: 1; cell ptrs nullable).
#[allow(clippy::too_many_arguments)]
pub unsafe fn av_req_cf(
    av_gl: *const u64,
    p2: u64,
    den: *const u64,
    rows: usize,
    cols: usize,
    up: u32,
    inv2: u64,
    err: *mut u32,
    quot: *mut u64,
    qmag: *mut u64,
    rmag: *mut u64,
    flg: *mut u64,
) -> DevResult<()> {
    let rc = unsafe {
        zkml_1to1_fwdm_av_req_cf(av_gl, p2, den, rows as i64, cols as i64, up as i32, inv2, err, quot, qmag, rmag, flg, st())
    };
    cuda(rc, "fwdm: av_req_cf")
}

/// Constant-flow SiLU FP8 bin rank + 256-entry public table gather.
///
/// # Safety
/// `gate` and `out` hold `n` u64 words on device; `tab` holds 256 u64 words on device.
#[allow(clippy::too_many_arguments)]
pub unsafe fn silu_gather_cf(
    gate: *const u64,
    tab: *const u64,
    n: usize,
    p2: u64,
    exp2: i32,
    frac_ok: bool,
    ocp448: bool,
    out: *mut u64,
) -> DevResult<()> {
    let rc = unsafe {
        zkml_1to1_fwdm_silu_gather_cf(
            gate,
            tab,
            n as i64,
            p2,
            exp2,
            frac_ok as i32,
            ocp448 as i32,
            out,
            st(),
        )
    };
    cuda(rc, "fwdm: silu_gather_cf")
}

/// Allocates `n` device u64 words via `cudaMalloc` for `GpuMatrix::from_device_secret`.
pub fn alloc_u64(n: usize) -> DevResult<*mut u64> {
    if n == 0 || n > i64::MAX as usize {
        return Err(DevErr::Shape("fwdm: alloc_u64 shape"));
    }
    let mut ptr: *mut u64 = std::ptr::null_mut();
    // SAFETY: `ptr` is a valid out-pointer.
    let rc = unsafe { zkml_1to1_fwdm_alloc_u64(n as i64, &mut ptr) };
    cuda(rc, "fwdm: alloc_u64")?;
    if ptr.is_null() {
        return Err(DevErr::Cuda { rc: -30, at: "fwdm: alloc_u64 null" });
    }
    Ok(ptr)
}
