//! STARK bet, WS5: host-side driver for the Goldilocks GPU NTT kernel
//! (`cuda/goldilocks_ntt.cu`) — the RS-encode behind the hash-PCS commit.
//!
//! Feature-gated behind `cuda_kernels` (our kernels only, no ICICLE) or the full
//! `cuda` feature. The twiddle table is built host-side from arkworks'
//! `group_gen`, so the kernel output matches `Radix2EvaluationDomain::fft`
//! bit-for-bit — the correctness gate `open`/`verify` depend on.

use crate::goldilocks::{Goldilocks, Goldilocks2};
use ark_ff::{Field, One, Zero};
use ark_poly::{EvaluationDomain, Radix2EvaluationDomain};

/// eq-table over GF(p²): `out[x] = Π_i (bit_i(x)? r[i] : 1-r[i])`, `r[i] ↔ bit i`
/// — the extension twin of `pcs::eq_evals`, same ordering (matches
/// `sumcheck_ext::eval_base_at_ext`'s fold convention exactly). `eq_evals` itself
/// is `PrimeField`-bound, so the ext factors are built here.
use crate::goldilocks::eq_weights as eq_evals_gl2;

unsafe extern "C" {
    fn zkml_goldilocks_ntt_host(data: *mut u64, tw: *const u64, m_rows: usize, n: usize) -> i32;
    fn zkml_ligero_commit_ns(
        data: *const u64,
        tw: *const u64,
        m_rows: usize,
        n_enc: usize,
        out_ns: *mut f64,
        out_root: *mut u8,
    ) -> i32;
    fn zkml_ligero_commit(
        data: *const u64,
        tw: *const u64,
        m_rows: usize,
        n_enc: usize,
        out_encoded: *mut u64,
        out_leaves: *mut u8,
    ) -> i32;
    fn zkml_gl2_restrict_host(
        m: *const u64,
        eq: *const u64,
        out: *mut u64,
        rows: usize,
        cols: usize,
        collapse_rows: i32,
    ) -> i32;
    fn zkml_gl2_register(h: *const u64, n: usize) -> *mut u64;
    fn zkml_gl2_free(d: *mut u64);
    fn zkml_gl2_restrict_dev(
        d_m: *const u64,
        eq: *const u64,
        out: *mut u64,
        rows: usize,
        cols: usize,
        collapse_rows: i32,
    ) -> i32;
    // Dev-to-dev seam fix: restrict a resident matrix, leave the ext operand on
    // the device (returns its device ptr; free via zkml_gl2_free).
    fn zkml_gl2_restrict_dev2(d_m: *const u64, eq: *const u64, rows: usize, cols: usize, collapse_rows: i32) -> *mut u64;
    // Redesign B: BATCHED restrict — N (resident matrix × eq) restricts in ONE
    // launch set (one H->D of all eqs, back-to-back kernels, one sync, one D->H).
    fn zkml_gl2_restrict_batched(
        d_ms: *const *const u64,
        h_eqs: *const u64,
        h_outs: *mut u64,
        rows: *const u32,
        cols: *const u32,
        collapse_rows: *const i32,
        n_pairs: usize,
    ) -> i32;
    // Lane B: device-OUTPUT batched restrict — SAME one-launch-set discipline as
    // zkml_gl2_restrict_batched, but the N outputs stay in ONE contiguous device
    // buffer whose pointer is returned (caller frees via zkml_gl2_free); no D->H.
    // out_offsets[i] (u64 units) is written back so the caller knows each slice.
    // Returns nullptr on failure (sets *rc).
    fn zkml_gl2_restrict_batched_dev(
        d_ms: *const *const u64,
        h_eqs: *const u64,
        rows: *const u32,
        cols: *const u32,
        collapse_rows: *const i32,
        n_pairs: usize,
        out_offsets: *mut usize,
        rc: *mut i32,
    ) -> *mut u64;
    // D->H download of n u64 from a device buffer (Lane B gate validation).
    fn zkml_gl2_download(d: *const u64, h: *mut u64, n: usize) -> i32;
    // On-device GF(p^2) product sum-check (the ext prove_ext, kept resident).
    fn zkml_gl2_sc_init(h_f: *const u64, h_g: *const u64, n: usize) -> *mut core::ffi::c_void;
    // sc_init from DEVICE-resident f,g (dev-to-dev; no H->D of the operands).
    fn zkml_gl2_sc_init_dev(d_f: *const u64, d_g: *const u64, n: usize) -> *mut core::ffi::c_void;
    fn zkml_gl2_sc_round(ctx: *mut core::ffi::c_void, half: usize, out6: *mut u64) -> i32;
    fn zkml_gl2_sc_fold(ctx: *mut core::ffi::c_void, half: usize, r_c0: u64, r_c1: u64) -> i32;
    fn zkml_gl2_sc_final(ctx: *mut core::ffi::c_void, out_f2: *mut u64, out_g2: *mut u64) -> i32;
    fn zkml_gl2_sc_free(ctx: *mut core::ffi::c_void);
    // DEGREE-3 on-device GF(p^2) product sum-check `Σ f·g·h` (cuda/gl2_sumcheck3.cu):
    // the twin of the zkml_gl2_sc_* family with one more operand and one more
    // round-poly evaluation (X = 0,1,2,3 -> 8 u64 out). Unblocks the lazy-mirror
    // flip: `GpuPipeline::sumcheck3_resident` was the last resident op that read
    // all three host mirrors.
    fn zkml_gl2_sc3_init(h_f: *const u64, h_g: *const u64, h_h: *const u64, n: usize) -> *mut core::ffi::c_void;
    fn zkml_gl2_sc3_init_dev(d_f: *const u64, d_g: *const u64, d_h: *const u64, n: usize) -> *mut core::ffi::c_void;
    fn zkml_gl2_sc3_round(ctx: *mut core::ffi::c_void, half: usize, out8: *mut u64) -> i32;
    fn zkml_gl2_sc3_fold(ctx: *mut core::ffi::c_void, half: usize, r_c0: u64, r_c1: u64) -> i32;
    fn zkml_gl2_sc3_final(
        ctx: *mut core::ffi::c_void,
        out_f2: *mut u64,
        out_g2: *mut u64,
        out_h2: *mut u64,
    ) -> i32;
    fn zkml_gl2_sc3_free(ctx: *mut core::ffi::c_void);
    // FUSED fraction-tree LAYER sum-check (cuda/gl2_ftree_layer.cu): ONE context,
    // ONE round launch, ONE fold launch, THREE evaluation points, and `eq` as a
    // per-round WEIGHT rather than a fifth folded operand.
    fn zkml_gl2_ft_init(
        h_c0: *const u64,
        h_b0: *const u64,
        h_a1: *const u64,
        h_b1: *const u64,
        n: usize,
        ones: i32,
        lam_c0: u64,
        lam_c1: u64,
    ) -> *mut core::ffi::c_void;
    fn zkml_gl2_ft_round(
        ctx: *mut core::ffi::c_void,
        half: usize,
        h_t: *const u64,
        out6: *mut u64,
    ) -> i32;
    fn zkml_gl2_ft_fold(ctx: *mut core::ffi::c_void, half: usize, r_c0: u64, r_c1: u64) -> i32;
    fn zkml_gl2_ft_final(
        ctx: *mut core::ffi::c_void,
        out_c0: *mut u64,
        out_b0: *mut u64,
        out_a1: *mut u64,
        out_b1: *mut u64,
    ) -> i32;
    fn zkml_gl2_ft_free(ctx: *mut core::ffi::c_void);
    // LANE A: device-resident BATCHED-RLC sum-check (m instances resident
    // contiguously; ONE round launch + ONE fold launch per round over all m).
    fn zkml_gl2_bsc_init(h_f_all: *const u64, h_g_all: *const u64, m: usize, n: usize) -> *mut core::ffi::c_void;
    fn zkml_gl2_bsc_init_dev(d_f_all: *const u64, d_g_all: *const u64, m: usize, n: usize) -> *mut core::ffi::c_void;
    fn zkml_gl2_bsc_set_powers(ctx: *mut core::ffi::c_void, powers: *const u64) -> i32;
    fn zkml_gl2_bsc_round(ctx: *mut core::ffi::c_void, half: usize, out6: *mut u64) -> i32;
    fn zkml_gl2_bsc_fold(ctx: *mut core::ffi::c_void, half: usize, r_c0: u64, r_c1: u64) -> i32;
    fn zkml_gl2_bsc_finals(ctx: *mut core::ffi::c_void, out_f: *mut u64, out_g: *mut u64) -> i32;
    fn zkml_gl2_bsc_free(ctx: *mut core::ffi::c_void);
    // Ozaki-I inner limb GEMM: C(m×n) = A(m×k)·B(k×n), signed int8 -> int32,
    // row-major, on the tensor cores (WMMA).
    fn zkml_ozaki_int8_gemm_host(a: *const i8, b: *const i8, c: *mut i32, m: i32, k: i32, n: i32) -> i32;
    // Batched Ozaki-I limb GEMM: run all l_a·l_b pairs from contiguous
    // plane-major inputs in ONE call (one malloc set + one sync, buffers reused
    // across every pair). a is l_a planes of (m×k), b is l_b planes of (k×n),
    // c receives l_a·l_b planes of (m×n) plane-major (pair (i,j) at (i*l_b+j)).
    fn zkml_ozaki_int8_gemm_batched(
        a: *const i8,
        l_a: i32,
        b: *const i8,
        l_b: i32,
        c: *mut i32,
        m: i32,
        k: i32,
        n: i32,
    ) -> i32;
    // GPU-residency Stage 1: the Ozaki-I RECOMBINE on device (cuda/ozaki_recombine.cu).
    // Standalone: recombine DEVICE-RESIDENT int32 limb planes into a fresh resident
    // u64 (canonical Goldilocks) buffer whose device pointer is returned (nullptr on
    // error, sets *rc; free via zkml_gl2_free). n_pairs=l_a·l_b planes, plane p element
    // (i,j) at d_planes[p*plane_stride + i*row_stride + j] (compact: plane_stride=m*n,
    // row_stride=n). h_shifts[p]=8*(i+j); unscale_exp=-(s_a+s_b).
    fn zkml_ozaki_recombine_dev(
        d_planes: *const i32,
        n_pairs: i32,
        m: i32,
        n: i32,
        plane_stride: usize,
        row_stride: i32,
        h_shifts: *const i32,
        unscale_exp: i32,
        rc: *mut i32,
    ) -> *mut u64;
    // Fused resident fast-path: batched int8 GEMM + recombine, dC never leaves the
    // device. a=l_a planes of (m×k), b=l_b planes of (k×n); returns the resident u64
    // (canonical Goldilocks) m×n recombined tensor (nullptr on error, sets *rc; free
    // via zkml_gl2_free). h_shifts[p]=8*(i+j) (pair (i,j) at i*l_b+j); unscale_exp=-(s_a+s_b).
    // chunk = limb-pair planes resident at once (<=0 → the kernel's plane budget).
    fn zkml_ozaki_gemm_recombine_dev(
        a: *const i8,
        l_a: i32,
        b: *const i8,
        l_b: i32,
        m: i32,
        k: i32,
        n: i32,
        h_shifts: *const i32,
        unscale_exp: i32,
        chunk: i32,
        rc: *mut i32,
    ) -> *mut u64;
}

/// Ozaki-I inner limb-pair GEMM on the int8 tensor cores: exact
/// `C[m×n] = A[m×k]·B[k×n]` over signed 8-bit integers into int32, row-major.
/// Field-independent (pure integer) — the Ozaki-I decompose/recombine around
/// it stay in generic Rust. Returns `None` on any CUDA error so the caller
/// falls back to the CPU limb GEMM. Bit-exact vs the CPU i32 reference (int32
/// accumulation is exact for our K: |Σ| ≤ 127²·K < 2³¹ even at K=8192).
pub fn ozaki_int8_gemm(a: &[i8], b: &[i8], m: usize, k: usize, n: usize) -> Option<Vec<i32>> {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), k * n);
    let mut c = vec![0i32; m * n];
    let rc = unsafe {
        zkml_ozaki_int8_gemm_host(a.as_ptr(), b.as_ptr(), c.as_mut_ptr(), m as i32, k as i32, n as i32)
    };
    if rc == 0 {
        Some(c)
    } else {
        None
    }
}

/// Batched Ozaki-I limb GEMM: run all `l_a·l_b` `int8×int8→int32` limb-pair
/// products from contiguous plane-major inputs in ONE device call. `a_planes` is
/// `l_a` planes of `m×k`, `b_planes` is `l_b` planes of `k×n`; returns `l_a·l_b`
/// output planes of `m×n` plane-major (pair `(i,j)` at `(i*l_b + j)*m*n`).
///
/// The whole point of the batched path: the plane buffers upload ONCE (one
/// malloc set, reused across every pair), the tensor-core GEMMs run back-to-back
/// on the default stream, and the whole output downloads with ONE
/// `cudaDeviceSynchronize` — instead of the old per-pair malloc + 2× memcpy2D +
/// sync. This is the launch the OFF-GRID backward gradient GEMM (up to `9·l_b`
/// pairs) rides on.
///
/// **Returns `Err(rc)`, not `None`, on a CUDA error.** The caller still falls
/// back to the bit-exact CPU mirror (int32 accumulation is exact for our K,
/// |Σ| ≤ 127²·K < 2³¹ even at K=8192) — but it now has the return code to
/// report. Discarding it is what made the 2026-08-17 box session measure the
/// CPU mirror in all five arms without noticing (OZAKI_MEASURED.md).
pub fn ozaki_int8_gemm_batched(
    a_planes: &[i8],
    l_a: usize,
    b_planes: &[i8],
    l_b: usize,
    m: usize,
    k: usize,
    n: usize,
) -> Result<Vec<i32>, i32> {
    debug_assert_eq!(a_planes.len(), l_a * m * k);
    debug_assert_eq!(b_planes.len(), l_b * k * n);
    let mut c = vec![0i32; l_a * l_b * m * n];
    let rc = unsafe {
        zkml_ozaki_int8_gemm_batched(
            a_planes.as_ptr(),
            l_a as i32,
            b_planes.as_ptr(),
            l_b as i32,
            c.as_mut_ptr(),
            m as i32,
            k as i32,
            n as i32,
        )
    };
    if rc == 0 {
        Ok(c)
    } else {
        Err(rc)
    }
}

// ===========================================================================
// GPU-residency Stage 2: the integer cast/requantize quantizer on the device.
// Host-side driver for cuda/cast_quantize.cu — takes dyadic inputs
// (sign, magnitude, exp2) and returns the PACKED FP8/BF16/FP16 bits, bit-for-bit
// identical to the CPU reference `dyadic::quantize_fields` + `T::to_bits` (which
// is itself gated bit-identical to the f64 `quantize` over the cast domain,
// magnitude < 2^53). Validated on the box by `cast_quantize_gpu_matches_cpu`.
// ===========================================================================
unsafe extern "C" {
    fn zkml_cast_quantize_host(
        sign: *const u8,
        magnitude: *const u64,
        exp2: *const i32,
        out_bits: *mut u32,
        n: i32,
        format: i32,
    ) -> i32;
}

/// Format tag for [`cast_quantize_gpu`] — the `i32` the device kernel switches
/// on (must match the `switch (format)` in cuda/cast_quantize.cu).
pub const CAST_FP8: i32 = 0;
pub const CAST_BF16: i32 = 1;
pub const CAST_FP16: i32 = 2;

/// Quantize `n` dyadic inputs `(signs[i], mags[i], exps[i])` — exact value
/// `(-1)^sign · mag · 2^exp2` — into the packed bits of `format` (`CAST_FP8`
/// = 8-bit, `CAST_BF16`/`CAST_FP16` = 16-bit) on the GPU. Each returned `u32`
/// is the format's `to_bits` encoding (FP8 in the low byte). Bit-for-bit
/// identical to `T::quantize_dyadic(sign, mag, exp2).to_bits()` for the matching
/// format `T` (gated by `cast_quantize_gpu_matches_cpu`). `signs` holds 0/1 sign
/// bits. Returns `None` on a bad format tag or any CUDA error so the caller
/// falls back to the CPU quantizer.
pub fn cast_quantize_gpu(signs: &[u8], mags: &[u64], exps: &[i32], format: i32) -> Option<Vec<u32>> {
    let n = mags.len();
    assert_eq!(signs.len(), n, "signs/mags length mismatch");
    assert_eq!(exps.len(), n, "exps/mags length mismatch");
    if n == 0 {
        return Some(Vec::new());
    }
    let mut out = vec![0u32; n];
    let rc = unsafe {
        zkml_cast_quantize_host(signs.as_ptr(), mags.as_ptr(), exps.as_ptr(), out.as_mut_ptr(), n as i32, format)
    };
    if rc == 0 {
        Some(out)
    } else {
        None
    }
}

// ===========================================================================
// GPU-residency Stage 1: the Ozaki-I limb RECOMBINE on device (additive).
//
// The host path (`ozaki_int8_gemm_batched` above) memcpy's the O(m·n) int32 limb
// planes back to the HOST, where `ozaki_int8::ozaki_int8_gemm` / `ozaki_grad::gemm_inner`
// rebuild the field tensor on the CPU:
//   C_field[e] = ( Σ_{i,j} 2^(8(i+j))·lift(A_i·B_j)[e] ) · 2^-(s_a+s_b)
// (`lift` = i128_to_field, the signed-int→field embedding). That download +
// CPU recombine is the residency-breaking seam. The functions below keep it on
// device: the recombine reproduces the CPU formula EXACTLY over GOLDILOCKS (the
// base field the resident STARK prover uses; the CPU recombine is generic-`F`, so
// the device kernel targets Goldilocks specifically), and the result STAYS resident
// as a [`GpuMatrix`] the downstream restriction consumes without a host round-trip.
// The host path above is preserved unchanged — this is the additive fast-path.
// ===========================================================================

/// Fused resident fast-path: from host int8 limb planes, run the batched int8
/// tensor-core GEMM AND the Goldilocks recombine ENTIRELY on device, returning the
/// recombined `m×n` base-Goldilocks witness matrix RESIDENT (a [`GpuMatrix`]) — the
/// O(m·n) int32 planes NEVER cross the bus. `a_planes` is `l_a` planes of `m×k`,
/// `b_planes` is `l_b` planes of `k×n` (both plane-major, row-major within a plane,
/// same layout as [`ozaki_int8_gemm_batched`]). `shifts[i*l_b + j] = 8*(i+j)` and
/// `unscale_exp = -(s_a + s_b)` are the CPU recombine's integer exponents. The
/// downloaded tensor (canonical u64) is bit-identical to `matmul_field(a,b)` /
/// `ozaki_int8_gemm` on the grid (gated on the box). `Err(rc)` on any CUDA error so
/// the caller keeps the host path AND can report the code (a discarded rc is
/// what made a whole box session measure the CPU mirror in five arms).
///
/// **The pair loop runs in CHUNKS.** The `l_a·l_b` int32 planes are never all
/// resident at once — 36.8 GiB at the head backward's `grad_w_unemb`, measured,
/// against a 2 GiB output — each chunk accumulating into the same device field
/// buffer. `ZKML_OZAKI_CHUNK` pins the pairs-per-chunk for a sweep; unset lets
/// the kernel size it from its own plane budget.
pub fn ozaki_gemm_recombine_gpu(
    a_planes: &[i8],
    l_a: usize,
    b_planes: &[i8],
    l_b: usize,
    m: usize,
    k: usize,
    n: usize,
    shifts: &[i32],
    unscale_exp: i32,
) -> Result<GpuMatrix, i32> {
    debug_assert_eq!(a_planes.len(), l_a * m * k);
    debug_assert_eq!(b_planes.len(), l_b * k * n);
    debug_assert_eq!(shifts.len(), l_a * l_b);
    let mut rc: i32 = 0;
    let ptr = unsafe {
        zkml_ozaki_gemm_recombine_dev(
            a_planes.as_ptr(),
            l_a as i32,
            b_planes.as_ptr(),
            l_b as i32,
            m as i32,
            k as i32,
            n as i32,
            shifts.as_ptr(),
            unscale_exp,
            ozaki_chunk(),
            &mut rc as *mut i32,
        )
    };
    if ptr.is_null() {
        // A null with rc == 0 would be a kernel bug, not a CUDA error; report it
        // as a distinct code rather than as success-with-no-matrix.
        return Err(if rc == 0 { -1 } else { rc });
    }
    Ok(GpuMatrix::from_device(ptr as usize, m * n))
}

/// `ZKML_OZAKI_CHUNK`: limb-pair planes to materialise on device at once. Unset
/// or unparseable → `0` → the kernel sizes the chunk from its plane budget.
/// Read once; the sweep is an env var so it costs no rebuild of the CUDA.
fn ozaki_chunk() -> i32 {
    static CHUNK: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *CHUNK.get_or_init(|| {
        std::env::var("ZKML_OZAKI_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
    })
}

/// Standalone recombine of DEVICE-RESIDENT int32 limb planes (deliverable #1):
/// `n_pairs = l_a·l_b` planes, plane `p` element `(i,j)` at
/// `d_planes[p*plane_stride + i*row_stride + j]` (compact planes:
/// `plane_stride = m*n`, `row_stride = n`). Returns the recombined `m×n`
/// base-Goldilocks tensor RESIDENT (a [`GpuMatrix`]); `None` on any CUDA error.
/// Same field formula as [`ozaki_gemm_recombine_gpu`].
///
/// # Safety
/// `d_planes` must be a valid device pointer to at least
/// `n_pairs * plane_stride` int32 for the duration of the call.
pub unsafe fn ozaki_recombine_gpu(
    d_planes: *const i32,
    n_pairs: usize,
    m: usize,
    n: usize,
    plane_stride: usize,
    row_stride: usize,
    shifts: &[i32],
    unscale_exp: i32,
) -> Option<GpuMatrix> {
    debug_assert_eq!(shifts.len(), n_pairs);
    let mut rc: i32 = 0;
    let ptr = unsafe {
        zkml_ozaki_recombine_dev(
            d_planes,
            n_pairs as i32,
            m as i32,
            n as i32,
            plane_stride,
            row_stride as i32,
            shifts.as_ptr(),
            unscale_exp,
            &mut rc as *mut i32,
        )
    };
    if ptr.is_null() {
        return None;
    }
    Some(GpuMatrix::from_device(ptr as usize, m * n))
}

/// THE full-GPU-resident witness→operand seam (task long-pole): run the Ozaki
/// int8 GEMM + limb-recombine on device ([`ozaki_gemm_recombine_gpu`]) so the
/// O(m·n) int32 planes NEVER cross the bus, then feed the recombined witness
/// tensor STRAIGHT into the resident restrict ([`restrict_batched_resident_dev`])
/// — the O(2ⁿ) operand is built in place and stays on the device (the residency
/// INVARIANT: no O(2ⁿ) buffer re-crosses the bus mid-proof). Only the small `eq`
/// vector crosses H→D; the restricted operand lands in a [`ResidentRestrictBatch`]
/// a device sum-check init consumes with no D→H/H→D.
///
/// `a_planes`/`b_planes`/`l_a`/`l_b`/`m`/`k`/`n`/`shifts`/`unscale_exp` are the
/// recombine inputs (see [`ozaki_gemm_recombine_gpu`] and
/// `ozaki_grad::recombine_plan_auto`). The witness tensor is viewed `m × n`
/// row-major and restricted by `eq` (`collapse_rows`: `out[c]=Σ_r eq[r]·C[r][c]`,
/// len `n`, `eq.len()==m`; else len `m`, `eq.len()==n`). The recombined tensor is
/// bit-identical to `matmul_field` (validated by `ozaki_grad::recombine_planes_cpu`)
/// and the restrict is bit-identical to `restrict_base_by_ext` (gated by
/// `restrict_batched_resident_dev_matches_cpu`), so this whole seam is bit-exact
/// against the CPU prove path. `None` on any CUDA error → the caller keeps the
/// host path. Box-compile draft (chains two HW-validated kernels; validated on
/// the box, no GPU locally).
#[cfg(feature = "cuda_kernels")]
#[allow(clippy::too_many_arguments)]
pub fn ozaki_gemm_recombine_restrict_dev(
    a_planes: &[i8],
    l_a: usize,
    b_planes: &[i8],
    l_b: usize,
    m: usize,
    k: usize,
    n: usize,
    shifts: &[i32],
    unscale_exp: i32,
    eq: &[Goldilocks2],
    collapse_rows: bool,
) -> Option<ResidentRestrictBatch> {
    // Recombine on device → resident witness tensor (m×n), int32 planes never leave.
    let gm =
        ozaki_gemm_recombine_gpu(a_planes, l_a, b_planes, l_b, m, k, n, shifts, unscale_exp).ok()?;
    // Restrict IN PLACE against the resident witness — device→device, no round-trip.
    // `gm` is dropped (freed) at end of scope; its data is consumed by the restrict
    // kernel into the fresh ResidentRestrictBatch buffer before then.
    restrict_batched_resident_dev(&[(&gm, eq, m, n, collapse_rows)]).ok()
}

// ===========================================================================
// Track A (device-resident reveal + GPU-SHA256 absorb) — additive block.
// Host-side drivers for the on-device SHA-256 chunk hash in
// cuda/keccak_merkle.cu. Used by src/cast.rs to absorb the cast reveal by
// hashing it on the device (only the small chunk digests cross to the host),
// bit-identical to the CPU chunk tree (`cast::absorb_revealed_cpu`).
// ===========================================================================
unsafe extern "C" {
    fn zkml_sha256_chunks(
        h_bytes: *const u8,
        n_records: usize,
        record_len: usize,
        chunk_records: usize,
        out_digests: *mut u8,
    ) -> i32;
    fn zkml_sha256_chunks_dev(
        d_bytes: *const u8,
        n_records: usize,
        record_len: usize,
        chunk_records: usize,
        out_digests: *mut u8,
    ) -> i32;
}

// ===========================================================================
// Redesign A (pooled reveal absorb) — additive block.
// `zkml_sha256_chunks_pooled` (cuda/keccak_merkle.cu) is bit-identical to
// `zkml_sha256_chunks` but reuses GROW-ONLY persistent device scratch across
// calls, eliminating the per-cast cudaMalloc/cudaFree churn (~1409 calls/step)
// that made the GPU reveal-absorb lose on the box. The C statics are guarded by
// `SHA_POOL_LOCK` here — the reveal absorb is already serialized by the
// `&mut Transcript` borrow, so this only makes the shared scratch sound, with
// no real contention.
// ===========================================================================
unsafe extern "C" {
    fn zkml_sha256_chunks_pooled(
        h_bytes: *const u8,
        n_records: usize,
        record_len: usize,
        chunk_records: usize,
        out_digests: *mut u8,
    ) -> i32;
}

static SHA_POOL_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Pooled variant of [`sha256_chunk_digests`]: same digests (same kernel, same
/// chunk boundaries → bit-identical Fiat-Shamir), but the device scratch is
/// reused across calls instead of allocated+freed per call. Returns `None` on
/// any CUDA error so the caller falls back to the CPU reference.
pub fn sha256_chunk_digests_pooled(
    flat: &[u8],
    n_records: usize,
    record_len: usize,
    chunk_records: usize,
) -> Option<Vec<[u8; 32]>> {
    debug_assert_eq!(flat.len(), n_records * record_len);
    if n_records == 0 {
        return Some(Vec::new());
    }
    let n_chunks = n_records.div_ceil(chunk_records);
    let mut out = vec![0u8; n_chunks * 32];
    let rc = {
        // Serialize access to the shared device scratch. Poisoning is
        // irrelevant (the guarded data is `()`), so recover the guard.
        let _g = SHA_POOL_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        unsafe {
            zkml_sha256_chunks_pooled(flat.as_ptr(), n_records, record_len, chunk_records, out.as_mut_ptr())
        }
    };
    if rc != 0 {
        return None;
    }
    Some(
        out.chunks_exact(32)
            .map(|c| {
                let mut d = [0u8; 32];
                d.copy_from_slice(c);
                d
            })
            .collect(),
    )
}

// ===========================================================================
// Stage 4 (batched multi-message reveal absorb) — additive block.
//
// The pooled path above hashes ONE cast per launch; the box run spent ~28s over
// ~6617 such tiny launches. `zkml_sha256_batched` (cuda/sha256_batched.cu)
// hashes N variable-length messages in ONE launch: the batched caller lays out
// EVERY chunk of EVERY cast as one message (see `resident::spine::reveal`), so a whole
// step's reveal digests come back in a handful of launches instead of thousands.
// Per-message digests are byte-for-byte identical to the single-cast chunk
// kernel and the CPU reference (`resident::spine::reveal::batched_digests_cpu`), so the
// Fiat-Shamir transcript is UNCHANGED. `_pooled` reuses grow-only device scratch
// across steps; both are guarded by `SHA_POOL_LOCK` (the absorb is already
// serialized by the `&mut Transcript` borrow, so no real contention).
// ===========================================================================
unsafe extern "C" {
    fn zkml_sha256_batched(
        h_bytes: *const u8,
        total_bytes: usize,
        h_offsets: *const usize,
        h_lens: *const usize,
        n_msgs: usize,
        out_digests: *mut u8,
    ) -> i32;
    fn zkml_sha256_batched_pooled(
        h_bytes: *const u8,
        total_bytes: usize,
        h_offsets: *const usize,
        h_lens: *const usize,
        n_msgs: usize,
        out_digests: *mut u8,
    ) -> i32;
}

/// Multi-message SHA-256 in ONE launch: hash `concat[offsets[i]..offsets[i]+lens[i]]`
/// for every message `i`, returning `offsets.len()` 32-byte digests in message
/// order. Feed it the layout from `resident::spine::reveal::build_batched_layout`
/// (`concat`, `offsets`, `lens`); regroup the result with `resident::spine::reveal::regroup`.
/// Each digest is byte-for-byte identical to the single-cast chunk kernel / the
/// CPU reference (`resident::spine::reveal::batched_digests_cpu`) — a SHA of one
/// independent byte range does not depend on what is concatenated around it — so
/// the Fiat-Shamir transcript is UNCHANGED. Returns `None` on any CUDA error so
/// the caller falls back to the CPU reference. Set `pooled` to reuse device
/// scratch across steps (steady-state prover loop).
pub fn sha256_batched_digests(concat: &[u8], offsets: &[usize], lens: &[usize], pooled: bool) -> Option<Vec<[u8; 32]>> {
    debug_assert_eq!(offsets.len(), lens.len(), "one length per message");
    let n_msgs = offsets.len();
    if n_msgs == 0 {
        return Some(Vec::new());
    }
    let mut out = vec![0u8; n_msgs * 32];
    let rc = {
        let _g = SHA_POOL_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        unsafe {
            if pooled {
                zkml_sha256_batched_pooled(
                    concat.as_ptr(),
                    concat.len(),
                    offsets.as_ptr(),
                    lens.as_ptr(),
                    n_msgs,
                    out.as_mut_ptr(),
                )
            } else {
                zkml_sha256_batched(
                    concat.as_ptr(),
                    concat.len(),
                    offsets.as_ptr(),
                    lens.as_ptr(),
                    n_msgs,
                    out.as_mut_ptr(),
                )
            }
        }
    };
    if rc != 0 {
        return None;
    }
    Some(
        out.chunks_exact(32)
            .map(|c| {
                let mut d = [0u8; 32];
                d.copy_from_slice(c);
                d
            })
            .collect(),
    )
}

/// Per-chunk SHA-256 digests of a flat reveal-record buffer, hashed ON-DEVICE.
/// `flat` is `n_records * record_len` bytes; chunk `c` is `chunk_records`
/// consecutive records (last chunk short), matching the CPU `par_chunks`
/// boundary. Returns `None` on any CUDA error so the caller uses the CPU
/// reference — the two produce identical digests (the kernel mirrors the CPU
/// chunk tree, SHA-256 not Keccak, so the Fiat-Shamir transcript is unchanged).
pub fn sha256_chunk_digests(
    flat: &[u8],
    n_records: usize,
    record_len: usize,
    chunk_records: usize,
) -> Option<Vec<[u8; 32]>> {
    debug_assert_eq!(flat.len(), n_records * record_len);
    if n_records == 0 {
        return Some(Vec::new());
    }
    let n_chunks = n_records.div_ceil(chunk_records);
    let mut out = vec![0u8; n_chunks * 32];
    let rc = unsafe {
        zkml_sha256_chunks(flat.as_ptr(), n_records, record_len, chunk_records, out.as_mut_ptr())
    };
    if rc != 0 {
        return None;
    }
    Some(out.chunks_exact(32).map(|c| {
        let mut d = [0u8; 32];
        d.copy_from_slice(c);
        d
    }).collect())
}

/// Residency variant (GPU_PIPELINE Scope C): the flat reveal buffer is ALREADY
/// device-resident (produced by a GPU reveal-build); hash it in place and bring
/// back only the digests — no O(weight) host<->device copy. Same digests as
/// `sha256_chunk_digests`. `d_bytes` must point to `n_records * record_len`
/// device bytes. This is the seam the reveal-build offload lands on.
///
/// # Safety
/// `d_bytes` must be a valid device pointer to at least `n_records*record_len`
/// bytes for the duration of the call.
pub unsafe fn sha256_chunk_digests_dev(
    d_bytes: *const u8,
    n_records: usize,
    record_len: usize,
    chunk_records: usize,
) -> Option<Vec<[u8; 32]>> {
    if n_records == 0 {
        return Some(Vec::new());
    }
    let n_chunks = n_records.div_ceil(chunk_records);
    let mut out = vec![0u8; n_chunks * 32];
    let rc = unsafe {
        zkml_sha256_chunks_dev(d_bytes, n_records, record_len, chunk_records, out.as_mut_ptr())
    };
    if rc != 0 {
        return None;
    }
    Some(out.chunks_exact(32).map(|c| {
        let mut d = [0u8; 32];
        d.copy_from_slice(c);
        d
    }).collect())
}

// ===========================================================================
// Lane D (device-resident reveal buffer + on-device SHA-256 absorb) — additive.
//
// The pooled path (`sha256_chunk_digests_pooled`) re-uploads the WHOLE reveal
// buffer H->D on every step. For STABLE master weights the reveal is
// byte-identical every step, so upload it ONCE (`GpuBytes`, resident until
// dropped) and re-hash it IN PLACE via `sha256_chunk_digests_dev` — only the
// tiny digest array crosses back. 2nd-sighting promotion (`ResidencyCache`,
// shared with the operand cache) keeps FRESH per-step operands OFF the device
// (their content changes each step → never 2nd-sighted → never uploaded).
//
// Digests are bit-identical to the CPU chunk tree AND the pooled path (same
// `sha256_chunk_kernel`, same chunk boundaries, same byte layout), so the
// Fiat-Shamir transcript is UNCHANGED regardless of which path ran. Only the
// HASHING is on-device; the caller folds the returned digests host-side in cast
// order (`cast::absorb_revealed_resident`).
// ===========================================================================
unsafe extern "C" {
    // Upload a raw byte buffer to the device ONCE (resident until freed); the
    // reveal absorb re-hashes it every step with no re-upload. Distinct from
    // `zkml_gl2_register` (uint64 elements) — this owns the reveal absorb's own
    // residency lifetime in cuda/keccak_merkle.cu. nullptr on failure.
    fn zkml_sha256_register_bytes(h_bytes: *const u8, n: usize) -> *const u8;
    fn zkml_sha256_free_bytes(d: *const u8);
}

/// A raw byte buffer resident on the GPU: uploaded ONCE, re-hashed in place by
/// the reveal absorb every step (no re-upload). Frees the device buffer on drop.
/// The reveal-absorb analog of [`GpuMatrix`] (bytes, not uint64 elements).
pub struct GpuBytes {
    ptr: usize, // device pointer, held as usize so the handle is Send
    len: usize, // total bytes resident
}

// SAFETY: `ptr` is a CUDA device allocation used only through the FFI (never
// dereferenced on the host); MOVING the handle across threads is fine, which is
// exactly what `Send` grants and all this justification covers.
//
// `Sync` is deliberately NOT implemented. It would additionally permit two
// threads to hold `&Self` and launch kernels against the SAME allocation
// concurrently, which this comment never justified and which nothing in the repo
// needs — `cargo check --features cuda_kernels --lib --tests` is clean without
// it. Relevant because the cuda test suite currently SIGSEGVs or hangs when run
// multi-threaded (see SESSION_LOG "the GPU test suite is not safe to run
// multi-threaded"); an over-broad `Sync` is precisely the kind of thing that
// would let such a hazard reach production, and `GpuPipeline`'s ops all take
// `&mut self`, so the borrow checker already prevents concurrent use there.
unsafe impl Send for GpuBytes {}

impl GpuBytes {
    /// Upload a flat byte buffer to the GPU (resident until dropped). `None` on an
    /// empty buffer or a CUDA allocation/copy failure.
    pub fn register(bytes: &[u8]) -> Option<Self> {
        if bytes.is_empty() {
            return None;
        }
        let p = unsafe { zkml_sha256_register_bytes(bytes.as_ptr(), bytes.len()) };
        if p.is_null() {
            None
        } else {
            Some(GpuBytes { ptr: p as usize, len: bytes.len() })
        }
    }
}

impl Drop for GpuBytes {
    fn drop(&mut self) {
        unsafe { zkml_sha256_free_bytes(self.ptr as *const u8) };
    }
}

static RESIDENT_REVEAL_CACHE: std::sync::OnceLock<std::sync::Mutex<crate::sumcheck_ext::ResidencyCache<GpuBytes>>> =
    std::sync::OnceLock::new();

fn resident_reveal_cache() -> &'static std::sync::Mutex<crate::sumcheck_ext::ResidencyCache<GpuBytes>> {
    RESIDENT_REVEAL_CACHE.get_or_init(|| std::sync::Mutex::new(crate::sumcheck_ext::ResidencyCache::default()))
}

/// Per-chunk SHA-256 digests of a reveal buffer, hashed from a DEVICE-RESIDENT
/// copy. `key` is the SOURCE buffer's stable identity `(ptr, len, fp)`. On the
/// buffer's SECOND sighting the reveal bytes (produced lazily by `make_flat`) are
/// uploaded ONCE to a resident [`GpuBytes`] and cached; from then on the resident
/// copy is re-hashed in place ([`sha256_chunk_digests_dev`]) with NO re-upload.
///
/// Returns:
/// - `Some(digests)` when served from a resident copy — bit-identical to the CPU
///   chunk tree / pooled path (same kernel, boundaries, byte layout);
/// - `None` on the FIRST sighting (records it, so a stable buffer promotes next
///   step) or any register/hash failure → the caller runs the existing
///   pooled/CPU path this step.
///
/// `make_flat` is only invoked at the second-sighting promotion, so a resident
/// hit (step 3+) pays NO reveal-serialization and NO H->D copy.
pub fn reveal_digests_resident_cached(
    n_records: usize,
    record_len: usize,
    chunk_records: usize,
    key: (usize, usize, u64),
    make_flat: impl FnOnce() -> Vec<u8>,
) -> Option<Vec<[u8; 32]>> {
    if n_records == 0 {
        return Some(Vec::new());
    }
    // Look up / promote under the lock, then release it before the GPU hash.
    let handle: std::sync::Arc<GpuBytes> = {
        let mut cache = resident_reveal_cache().lock().ok()?;
        cache.get_or_promote(key, || GpuBytes::register(&make_flat()).map(std::sync::Arc::new))?
    };
    debug_assert_eq!(handle.len, n_records * record_len, "resident reveal size mismatch");
    unsafe { sha256_chunk_digests_dev(handle.ptr as *const u8, n_records, record_len, chunk_records) }
}

/// A base Goldilocks matrix (rows×cols, row-major) resident on the GPU: uploaded
/// ONCE (at commit), restricted by GF(p²) eq-vectors every token with only the
/// small vector transferred. Frees the device buffer on drop. The device-
/// residency design pin behind cheap per-token weight opens (WS6).
pub struct GpuMatrix {
    ptr: usize, // device pointer, held as usize so the handle is Send
    len: usize, // total elements (a flat buffer; the shape is given at restrict)
}

// SAFETY: `ptr` is a CUDA device allocation used only through the FFI (never
// dereferenced on the host); MOVING the handle across threads is fine, which is
// exactly what `Send` grants and all this justification covers.
//
// `Sync` is deliberately NOT implemented. It would additionally permit two
// threads to hold `&Self` and launch kernels against the SAME allocation
// concurrently, which this comment never justified and which nothing in the repo
// needs — `cargo check --features cuda_kernels --lib --tests` is clean without
// it. Relevant because the cuda test suite currently SIGSEGVs or hangs when run
// multi-threaded (see SESSION_LOG "the GPU test suite is not safe to run
// multi-threaded"); an over-broad `Sync` is precisely the kind of thing that
// would let such a hazard reach production, and `GpuPipeline`'s ops all take
// `&mut self`, so the borrow checker already prevents concurrent use there.
unsafe impl Send for GpuMatrix {}

impl GpuMatrix {
    /// Upload a flat base buffer to the GPU (resident until dropped). The 2D
    /// shape is supplied at `restrict` — the SAME committed weight is reshaped
    /// differently by the matmul restriction vs the Ligero open, so residency is
    /// per-buffer, not per-shape.
    pub fn register(m: &[u64]) -> Option<Self> {
        let p = unsafe { zkml_gl2_register(m.as_ptr(), m.len()) };
        if p.is_null() {
            None
        } else {
            Some(GpuMatrix { ptr: p as usize, len: m.len() })
        }
    }

    /// Wrap an EXISTING device buffer (a plain `cudaMalloc` of `len` canonical-u64
    /// Goldilocks, e.g. the output of the on-device Ozaki-I recombine) as a
    /// resident handle. Freed via `zkml_gl2_free` on drop, exactly like a
    /// [`register`](Self::register)ed buffer — so a recombined witness tensor is a
    /// first-class resident matrix the downstream restriction restricts in place.
    pub(crate) fn from_device(ptr: usize, len: usize) -> Self {
        GpuMatrix { ptr, len }
    }

    /// Total element count of the resident buffer in u64 units (a base matrix is
    /// one u64/element; a GF(p²) ext buffer is two interleaved u64/element). Used
    /// by the no-mirror timing path to recover a `DeviceResident`'s logical length
    /// when its host mirror is empty.
    #[cfg_attr(not(feature = "cuda_kernels"), allow(dead_code))]
    pub(crate) fn len_u64(&self) -> usize {
        self.len
    }

    /// Download the resident buffer to host as canonical Goldilocks u64 (validation
    /// / the Stage-1 box gate; the resident seam never leaves the GPU). `Err` on a
    /// CUDA copy failure.
    pub fn download_u64(&self) -> Result<Vec<u64>, i32> {
        let mut h = vec![0u64; self.len];
        let rc = unsafe { zkml_gl2_download(self.ptr as *const u64, h.as_mut_ptr(), self.len) };
        if rc != 0 {
            return Err(rc);
        }
        Ok(h)
    }

    /// Restrict the resident buffer, viewed as `rows × cols` row-major, by `eq`
    /// (see [`restrict_gl2`]); only `eq`/out transfer, the buffer stays on the GPU.
    pub fn restrict(&self, eq: &[Goldilocks2], rows: usize, cols: usize, collapse_rows: bool) -> Result<Vec<Goldilocks2>, i32> {
        assert_eq!(rows * cols, self.len, "restrict shape must match the resident buffer");
        let (n_eq, n_out) = if collapse_rows { (rows, cols) } else { (cols, rows) };
        assert_eq!(eq.len(), n_eq);
        let eq_flat: Vec<u64> = eq.iter().flat_map(|e| [to_u64(e.c0), to_u64(e.c1)]).collect();
        let mut out_flat = vec![0u64; n_out * 2];
        let rc = unsafe {
            zkml_gl2_restrict_dev(self.ptr as *const u64, eq_flat.as_ptr(), out_flat.as_mut_ptr(), rows, cols, collapse_rows as i32)
        };
        if rc != 0 {
            return Err(rc);
        }
        Ok(out_flat
            .chunks_exact(2)
            .map(|c| Goldilocks2::new(Goldilocks::from(c[0]), Goldilocks::from(c[1])))
            .collect())
    }
}

impl Drop for GpuMatrix {
    fn drop(&mut self) {
        unsafe { zkml_gl2_free(self.ptr as *mut u64) };
    }
}

// ---------------------------------------------------------------------------
// Track B (Scope B): operand-build weight RESIDENCY cache.
//
// The `mm_virtual.operand_build` restrict of a COMMITTED weight was, under the
// re-uploading `restrict_gl2` path (`ZKML_GPU_OPERAND_BUILD`), ~5× SLOWER on the
// box because it H→D's the whole 2^24 matrix on EVERY call. This cache keeps
// each committed weight DEVICE-RESIDENT (`GpuMatrix`, one upload) and restricts
// on-resident across prove steps/tokens — only the small eq-vector + short
// output cross the bus (the measured ~126× resident restrict).
//
// Promotion policy (see `sumcheck_ext::ResidencyCache`): a buffer becomes
// resident on its SECOND identical sighting, keyed by (ptr,len,fingerprint).
// This separates STABLE committed weights (same buffer every step → resident
// from step 2) from FRESH per-step operands (content/fp changes each step →
// never 2nd-sighted → never uploaded, left on CPU where the upload-bound fold
// belongs). The `Arc<GpuMatrix>` handle is cloned out before the restrict so the
// cache mutex is not held across the (device-serialized) GPU call.
// ---------------------------------------------------------------------------

static RESIDENT_OPERAND_CACHE: std::sync::OnceLock<std::sync::Mutex<crate::sumcheck_ext::ResidencyCache<GpuMatrix>>> =
    std::sync::OnceLock::new();

fn resident_operand_cache() -> &'static std::sync::Mutex<crate::sumcheck_ext::ResidencyCache<GpuMatrix>> {
    RESIDENT_OPERAND_CACHE.get_or_init(|| std::sync::Mutex::new(crate::sumcheck_ext::ResidencyCache::default()))
}

/// Restrict a base weight from a DEVICE-RESIDENT `GpuMatrix`, registering it once
/// (on the buffer's second sighting) and reusing it thereafter. `ptr`/`fp` are
/// the source buffer's stable identity (address + [`crate::sumcheck_ext::resident_fingerprint`]).
/// Returns `Some(out)` when served from a resident handle, `None` on the first
/// sighting or a register/restrict failure (caller runs the CPU restrict).
/// Bit-exact with `restrict_gl2`/`restrict_base_by_ext` (same base×ext GEMV,
/// gated by `gl2_restrict_matches_cpu`).
pub fn restrict_base_resident_cached(
    m: &[Goldilocks],
    eq: &[Goldilocks2],
    rows: usize,
    cols: usize,
    collapse_rows: bool,
    ptr: usize,
    fp: u64,
) -> Option<Vec<Goldilocks2>> {
    let key = (ptr, m.len(), fp);
    // Look up / promote under the lock, then release it before the GPU restrict.
    let handle: std::sync::Arc<GpuMatrix> = {
        let mut cache = resident_operand_cache().lock().ok()?;
        cache.get_or_promote(key, || {
            let u: Vec<u64> = m.iter().map(|&e| to_u64(e)).collect();
            GpuMatrix::register(&u).map(std::sync::Arc::new)
        })?
    };
    handle.restrict(eq, rows, cols, collapse_rows).ok()
}

// ---------------------------------------------------------------------------
// Redesign B (batched operand-build): run MANY (resident matrix × eq) restricts
// in ONE launch set, so the per-call launch/sync/transfer overhead — the wall
// that capped Track-B residency at ~4.5% — is paid once for the whole batch
// instead of once per restrict. `prove_matmul_virtual_batch_ext` issues 2·N such
// restricts per step (an f and a g per instance/head); this collapses them to a
// single `zkml_gl2_restrict_batched` call.
// ---------------------------------------------------------------------------

/// Batched restrict over resident matrices: each request is
/// `(matrix, eq, rows, cols, collapse_rows)` (same axis convention as
/// [`GpuMatrix::restrict`] / [`restrict_gl2`]). Runs all N restricts in ONE
/// launch set and returns N output vectors in request order. Bit-identical to N
/// separate [`GpuMatrix::restrict`] calls (same base×ext GEMV kernels). `Err` on
/// any CUDA error so the caller falls back to the CPU restrict.
pub fn restrict_batched_resident(
    reqs: &[(&GpuMatrix, &[Goldilocks2], usize, usize, bool)],
) -> Result<Vec<Vec<Goldilocks2>>, i32> {
    if reqs.is_empty() {
        return Ok(Vec::new());
    }
    let n = reqs.len();
    let mut d_ms: Vec<*const u64> = Vec::with_capacity(n);
    let mut rows: Vec<u32> = Vec::with_capacity(n);
    let mut cols: Vec<u32> = Vec::with_capacity(n);
    let mut collapse: Vec<i32> = Vec::with_capacity(n);
    let mut eqs_flat: Vec<u64> = Vec::new();
    let mut out_lens: Vec<usize> = Vec::with_capacity(n);
    let mut total_out = 0usize;
    for &(gm, eq, r, c, cr) in reqs {
        assert_eq!(r * c, gm.len, "restrict shape must match the resident buffer");
        let (n_eq, n_out) = if cr { (r, c) } else { (c, r) };
        assert_eq!(eq.len(), n_eq, "eq length must match the collapsed axis");
        d_ms.push(gm.ptr as *const u64);
        rows.push(r as u32);
        cols.push(c as u32);
        collapse.push(cr as i32);
        for e in eq {
            eqs_flat.push(to_u64(e.c0));
            eqs_flat.push(to_u64(e.c1));
        }
        out_lens.push(n_out);
        total_out += n_out * 2;
    }
    let mut out_flat = vec![0u64; total_out];
    let rc = unsafe {
        zkml_gl2_restrict_batched(
            d_ms.as_ptr(),
            eqs_flat.as_ptr(),
            out_flat.as_mut_ptr(),
            rows.as_ptr(),
            cols.as_ptr(),
            collapse.as_ptr(),
            n,
        )
    };
    if rc != 0 {
        return Err(rc);
    }
    let mut outs = Vec::with_capacity(n);
    let mut off = 0usize;
    for &n_out in &out_lens {
        let slice = &out_flat[off..off + n_out * 2];
        outs.push(
            slice
                .chunks_exact(2)
                .map(|c| Goldilocks2::new(Goldilocks::from(c[0]), Goldilocks::from(c[1])))
                .collect(),
        );
        off += n_out * 2;
    }
    Ok(outs)
}

/// Residency-cached batched restrict: promote every source buffer to a resident
/// `GpuMatrix` (2nd-sighting policy, shared with [`restrict_base_resident_cached`])
/// and, IFF all N are resident, run ONE batched restrict. Each item is
/// `(m, eq, rows, cols, collapse_rows, ptr, fp)` with `(ptr, fp)` the source's
/// stable identity. Returns `Some(outs)` only when the whole batch is served from
/// resident handles; `None` if ANY buffer is on its first sighting (all get their
/// sighting recorded, so a stable set promotes together next step) or a
/// register/restrict fails — the caller then runs the CPU restrict for the batch.
/// Bit-exact with N× `restrict_base_by_ext` (gated by `restrict_batched_resident_matches_cpu`).
pub fn restrict_batched_resident_cached(
    items: &[(&[Goldilocks], &[Goldilocks2], usize, usize, bool, usize, u64)],
) -> Option<Vec<Vec<Goldilocks2>>> {
    if items.is_empty() {
        return Some(Vec::new());
    }
    // Promote all under the lock (recording every sighting), then release before
    // the GPU restrict. Only proceed to the batched call if ALL are resident.
    let handles: Vec<std::sync::Arc<GpuMatrix>> = {
        let mut cache = resident_operand_cache().lock().ok()?;
        let opts: Vec<Option<std::sync::Arc<GpuMatrix>>> = items
            .iter()
            .map(|&(m, _eq, _r, _c, _cr, ptr, fp)| {
                let key = (ptr, m.len(), fp);
                cache.get_or_promote(key, || {
                    let u: Vec<u64> = m.iter().map(|&e| to_u64(e)).collect();
                    GpuMatrix::register(&u).map(std::sync::Arc::new)
                })
            })
            .collect();
        if opts.iter().all(|o| o.is_some()) {
            opts.into_iter().map(|o| o.unwrap()).collect()
        } else {
            return None;
        }
    };
    let reqs: Vec<(&GpuMatrix, &[Goldilocks2], usize, usize, bool)> = items
        .iter()
        .zip(&handles)
        .map(|(&(_m, eq, r, c, cr, _p, _f), h)| (h.as_ref(), eq, r, c, cr))
        .collect();
    restrict_batched_resident(&reqs).ok()
}

// ===========================================================================
// LANE B: device-OUTPUT batched restrict (Stage-2 prep for the resident seam).
//
// `restrict_batched_resident` (above) runs N restricts in one launch set but
// copies ALL outputs back to the HOST. For the resident restrict->sum-check
// seam, the restricted ext operands must STAY on the device — fed straight into
// a device sum-check init (Lane A's `zkml_gl2_bsc_init_dev`) with no D->H/H->D
// round-trip. `restrict_batched_resident_dev` is the device-output twin: same
// batched kernels, but the N outputs land in ONE contiguous device buffer,
// wrapped in a resident handle the Stage-2 fused caller hands straight to the
// device sum-check init. (Not wired into stark::attn::ext here — that's Stage 2.)
// ===========================================================================

/// The output of a device-OUTPUT batched restrict: the N restricted ext operands
/// held RESIDENT in one contiguous device buffer, so a device sum-check init can
/// consume them with no D->H/H->D. Instance `i` occupies `2*out_len(i)` u64 at
/// u64 `offset(i)` into the buffer (a prefix sum over the batch). Owns the device
/// allocation; frees it on drop (mirrors [`GpuMatrix`] ownership).
pub struct ResidentRestrictBatch {
    ptr: usize,           // device pointer to the contiguous output buffer (Send-safe usize)
    offsets: Vec<usize>,  // per-instance u64 offset into the buffer
    out_lens: Vec<usize>, // per-instance output length in GF(p²) elements
}

// SAFETY: `ptr` is a CUDA device allocation used only through the FFI (never
// dereferenced on the host); MOVING the handle across threads is fine, which is
// exactly what `Send` grants and all this justification covers.
//
// `Sync` is deliberately NOT implemented. It would additionally permit two
// threads to hold `&Self` and launch kernels against the SAME allocation
// concurrently, which this comment never justified and which nothing in the repo
// needs — `cargo check --features cuda_kernels --lib --tests` is clean without
// it. Relevant because the cuda test suite currently SIGSEGVs or hangs when run
// multi-threaded (see SESSION_LOG "the GPU test suite is not safe to run
// multi-threaded"); an over-broad `Sync` is precisely the kind of thing that
// would let such a hazard reach production, and `GpuPipeline`'s ops all take
// `&mut self`, so the borrow checker already prevents concurrent use there.
unsafe impl Send for ResidentRestrictBatch {}

impl ResidentRestrictBatch {
    /// Number of restricted instances in the buffer.
    pub fn len(&self) -> usize {
        self.out_lens.len()
    }
    /// True when the batch is empty (no instances).
    pub fn is_empty(&self) -> bool {
        self.out_lens.is_empty()
    }
    /// Device pointer to the base of the contiguous output buffer.
    pub fn device_ptr(&self) -> *const u64 {
        self.ptr as *const u64
    }
    /// Device pointer to instance `i`'s restricted operand (start of its slice) —
    /// hand this to a device sum-check init (`zkml_gl2_bsc_init_dev`).
    pub fn instance_ptr(&self, i: usize) -> *const u64 {
        unsafe { (self.ptr as *const u64).add(self.offsets[i]) }
    }
    /// u64 offset of instance `i` into the buffer.
    pub fn offset(&self, i: usize) -> usize {
        self.offsets[i]
    }
    /// Output length (in GF(p²) elements) of instance `i`.
    pub fn out_len(&self, i: usize) -> usize {
        self.out_lens[i]
    }
    /// Download the whole buffer and split it into the N per-instance operand
    /// vectors (validation / Lane B gate; the Stage-2 seam never leaves the GPU).
    pub fn download(&self) -> Result<Vec<Vec<Goldilocks2>>, i32> {
        let total: usize = self.out_lens.iter().map(|&n| n * 2).sum();
        let mut host = vec![0u64; total];
        let rc = unsafe { zkml_gl2_download(self.ptr as *const u64, host.as_mut_ptr(), total) };
        if rc != 0 {
            return Err(rc);
        }
        let mut outs = Vec::with_capacity(self.out_lens.len());
        for (i, &n_out) in self.out_lens.iter().enumerate() {
            let off = self.offsets[i];
            let slice = &host[off..off + n_out * 2];
            outs.push(
                slice
                    .chunks_exact(2)
                    .map(|c| Goldilocks2::new(Goldilocks::from(c[0]), Goldilocks::from(c[1])))
                    .collect(),
            );
        }
        Ok(outs)
    }
}

impl Drop for ResidentRestrictBatch {
    fn drop(&mut self) {
        unsafe { zkml_gl2_free(self.ptr as *mut u64) };
    }
}

/// Device-OUTPUT batched restrict over resident matrices: same request shape as
/// [`restrict_batched_resident`] — each `(matrix, eq, rows, cols, collapse_rows)`
/// — and the SAME one-launch-set batched kernels, but the N outputs are left in
/// ONE contiguous DEVICE buffer (returned as a [`ResidentRestrictBatch`]) instead
/// of copied to the host. The buffer's per-instance contents are bit-identical to
/// [`restrict_batched_resident`] / N× `restrict_base_by_ext` (gated by
/// `restrict_batched_resident_dev_matches_cpu`); the only difference is residency
/// (Stage-2 hands the handle straight to a device sum-check init). `Err` on any
/// CUDA error so the caller can fall back to the host path.
pub fn restrict_batched_resident_dev(
    reqs: &[(&GpuMatrix, &[Goldilocks2], usize, usize, bool)],
) -> Result<ResidentRestrictBatch, i32> {
    if reqs.is_empty() {
        return Ok(ResidentRestrictBatch { ptr: 0, offsets: Vec::new(), out_lens: Vec::new() });
    }
    let n = reqs.len();
    let mut d_ms: Vec<*const u64> = Vec::with_capacity(n);
    let mut rows: Vec<u32> = Vec::with_capacity(n);
    let mut cols: Vec<u32> = Vec::with_capacity(n);
    let mut collapse: Vec<i32> = Vec::with_capacity(n);
    let mut eqs_flat: Vec<u64> = Vec::new();
    let mut out_lens: Vec<usize> = Vec::with_capacity(n);
    for &(gm, eq, r, c, cr) in reqs {
        assert_eq!(r * c, gm.len, "restrict shape must match the resident buffer");
        let (n_eq, n_out) = if cr { (r, c) } else { (c, r) };
        assert_eq!(eq.len(), n_eq, "eq length must match the collapsed axis");
        d_ms.push(gm.ptr as *const u64);
        rows.push(r as u32);
        cols.push(c as u32);
        collapse.push(cr as i32);
        for e in eq {
            eqs_flat.push(to_u64(e.c0));
            eqs_flat.push(to_u64(e.c1));
        }
        out_lens.push(n_out);
    }
    let mut offsets = vec![0usize; n];
    let mut rc: i32 = 0;
    let d_out = unsafe {
        zkml_gl2_restrict_batched_dev(
            d_ms.as_ptr(),
            eqs_flat.as_ptr(),
            rows.as_ptr(),
            cols.as_ptr(),
            collapse.as_ptr(),
            n,
            offsets.as_mut_ptr(),
            &mut rc as *mut i32,
        )
    };
    if d_out.is_null() {
        return Err(if rc != 0 { rc } else { -1 });
    }
    Ok(ResidentRestrictBatch { ptr: d_out as usize, offsets, out_lens })
}

/// STAGE 2 — the fused resident restrict→sum-check seam for the BATCHED path.
/// Restrict the N f-operands and N g-operands into DEVICE-RESIDENT contiguous
/// buffers (Lane B), then run the batched-RLC product sum-check (Lane A's
/// `zkml_gl2_bsc_init_dev`) directly on them — the restricted O(2ⁿ) operands
/// NEVER cross the bus (no D→H after restrict, no H→D into sc_init), killing the
/// restrict→sum-check seam for the attention diamond. `f_reqs[h]`/`g_reqs[h]`
/// = (base_evals, eq, rows, cols, collapse_rows); all instances must share the
/// surviving (sum-check) axis length (= 2ⁿ). Returns `None` on any CUDA error so
/// the caller falls back to the CPU path. v1 registers each base per-call;
/// residency-cache across steps (weight amortization) is a follow-up.
///
/// FIAT–SHAMIR (claims-binding): the per-instance claimed sums `claimed_sums[h]`
/// = s_h are absorbed BEFORE α is squeezed, exactly as `prove_batch_instances_ext`
/// / `verify_batch_instances_ext` do. Squeezing α first would make the accepted
/// relation `Σ_h α^h (s_h − ⟨f_h,g_h⟩) = 0` ONE linear equation in claims the
/// prover already knows, solvable for a free lie in one instance — and it would
/// also desynchronise this prover from the production verifier, which absorbs the
/// claims first, so such proofs are simply REJECTED. The driver takes the sums as
/// an argument rather than recomputing them because the restricted operands stay
/// device-resident (that is the whole point of the fused seam); for an honest
/// prover they are the caller's incoming C-claim values, which equal
/// `Σ_x f_h(x)·g_h(x)` exactly (`Σ_x f·g = Σ_{i,j} eq_i·eq_j·C[i][j] = C̃(point)`,
/// the identity `prove_matmul_virtual_ext` debug-asserts), so the transcript is
/// BIT-IDENTICAL to the CPU `restrict_base_by_ext` + `prove_batch_instances_ext`
/// path. Everything transcript-touching happens after ALL fallible GPU setup, so
/// a `None` leaves the transcript pristine for the caller's CPU fallback.
#[allow(clippy::type_complexity)]
pub fn restrict2_batched_prove_ext_gpu(
    f_reqs: &[(&[Goldilocks], &[Goldilocks2], usize, usize, bool)],
    g_reqs: &[(&[Goldilocks], &[Goldilocks2], usize, usize, bool)],
    claimed_sums: &[Goldilocks2],
    transcript: &mut crate::transcript::Transcript,
) -> Option<(Vec<Goldilocks2>, crate::sumcheck_ext::BatchInstancesExtProof)> {
    use crate::goldilocks::challenge_goldilocks2;
    let m = f_reqs.len();
    if m == 0 || g_reqs.len() != m || claimed_sums.len() != m {
        return None;
    }
    // Surviving sum-check axis length (uniform across instances).
    let out_len = { let r = &f_reqs[0]; if r.4 { r.3 } else { r.2 } };
    if out_len == 0 || !out_len.is_power_of_two() {
        return None;
    }
    let n = out_len.trailing_zeros() as usize;
    // Register bases resident (v1: per-call), then dev-output batched restrict.
    let register_all = |reqs: &[(&[Goldilocks], &[Goldilocks2], usize, usize, bool)]| -> Option<Vec<GpuMatrix>> {
        reqs.iter()
            .map(|r| { let u: Vec<u64> = r.0.iter().map(|&e| to_u64(e)).collect(); GpuMatrix::register(&u) })
            .collect()
    };
    let f_mats = register_all(f_reqs)?;
    let g_mats = register_all(g_reqs)?;
    let f_dev: Vec<(&GpuMatrix, &[Goldilocks2], usize, usize, bool)> =
        f_reqs.iter().zip(&f_mats).map(|(r, gm)| (gm, r.1, r.2, r.3, r.4)).collect();
    let g_dev: Vec<(&GpuMatrix, &[Goldilocks2], usize, usize, bool)> =
        g_reqs.iter().zip(&g_mats).map(|(r, gm)| (gm, r.1, r.2, r.3, r.4)).collect();
    let f_batch = restrict_batched_resident_dev(&f_dev).ok()?;
    let g_batch = restrict_batched_resident_dev(&g_dev).ok()?;
    // ALL fallible GPU setup BEFORE touching the transcript — the dev-output
    // restrict packs instances contiguously (uniform out_len) so the batch's base
    // pointer IS the m·2ⁿ buffer `bsc_init_dev` expects. A `None` here leaves the
    // transcript untouched → the caller's CPU fallback stays bit-correct.
    let ctx = unsafe { zkml_gl2_bsc_init_dev(f_batch.device_ptr(), g_batch.device_ptr(), m, n) };
    if ctx.is_null() {
        return None;
    }
    // BIND THE CLAIMS BEFORE THE RLC CHALLENGE — byte-for-byte the absorb
    // `prove_batch_instances_ext` (and `verify_batch_instances_ext`) performs, in
    // the same order, so α lands at the SAME transcript point as the CPU path
    // (operand build has no transcript interaction). From here we are committed:
    // any residual FFI error asserts (as the host GPU path does), not falls back.
    for v in claimed_sums {
        transcript.absorb_field_elements(&[v.c0, v.c1]);
    }
    let alpha = challenge_goldilocks2(transcript);
    let mut powers = Vec::with_capacity(m);
    let mut p = Goldilocks2::one();
    for _ in 0..m {
        powers.push(p);
        p *= alpha;
    }
    let powers_flat: Vec<u64> = powers.iter().flat_map(|e| [to_u64(e.c0), to_u64(e.c1)]).collect();
    let rc = unsafe { zkml_gl2_bsc_set_powers(ctx, powers_flat.as_ptr()) };
    assert_eq!(rc, 0, "gl2 batched set_powers failed (rc={rc})");
    Some(bsc_run_from_ctx(ctx, m, out_len, transcript))
}

/// WS6 P1: restrict a BASE Goldilocks matrix `m` (rows×cols, row-major) by a
/// GF(p²) eq-vector, on the GPU. `collapse_rows`: `out[c]=Σ_r eq[r]·m[r][c]`
/// (len cols); else `out[r]=Σ_c eq[c]·m[r][c]` (len rows). The base×ext GEMV
/// behind the matmul restrictions + the Ligero open row-combine.
pub fn restrict_gl2(
    m: &[u64],
    eq: &[Goldilocks2],
    rows: usize,
    cols: usize,
    collapse_rows: bool,
) -> Result<Vec<Goldilocks2>, i32> {
    assert_eq!(m.len(), rows * cols);
    let (n_eq, n_out) = if collapse_rows { (rows, cols) } else { (cols, rows) };
    assert_eq!(eq.len(), n_eq);
    let eq_flat: Vec<u64> = eq.iter().flat_map(|e| [to_u64(e.c0), to_u64(e.c1)]).collect();
    let mut out_flat = vec![0u64; n_out * 2];
    let rc = unsafe {
        zkml_gl2_restrict_host(m.as_ptr(), eq_flat.as_ptr(), out_flat.as_mut_ptr(), rows, cols, collapse_rows as i32)
    };
    if rc != 0 {
        return Err(rc);
    }
    Ok(out_flat
        .chunks_exact(2)
        .map(|c| Goldilocks2::new(Goldilocks::from(c[0]), Goldilocks::from(c[1])))
        .collect())
}

/// GPU MLE evaluation of a BASE-field multilinear at a GF(p²) point — bit-exact
/// with `sumcheck_ext::eval_base_at_ext` (both are exact field arithmetic).
///
/// The flat index splits `x = r·cols + c`, with `c` the low `kc` bits (bound by
/// `point[0..kc]`) and `r` the high bits (`point[kc..]`). The eq-weight
/// factorizes `eq(x) = eq_hi[r]·eq_lo[c]`, so
///   eval = Σ_r eq_hi[r]·(Σ_c eq_lo[c]·M[r·cols+c]) = eq_hi · restrict(M, eq_lo).
/// That inner restriction is the coalesced base×ext GEMV (`collapse_rows=false`)
/// — the O(2ⁿ) work — on the GPU; the outer `eq_hi` dot is a tiny ext reduction
/// on the host. `point[i] ↔ bit i` and `eq_evals(point)` share `eval_base_at_ext`'s
/// convention exactly, so the split is a pure re-association (no reordering).
pub fn eval_base_at_ext_gpu(evals: &[u64], point: &[Goldilocks2]) -> Result<Goldilocks2, i32> {
    let n = point.len();
    assert_eq!(evals.len(), 1usize << n, "evals must be 2^|point|");
    if n == 0 {
        return Ok(Goldilocks2::new(Goldilocks::from(evals[0]), Goldilocks::zero()));
    }
    let kc = n / 2;
    let cols = 1usize << kc;
    let rows = 1usize << (n - kc);
    let eq_lo = eq_evals_gl2(&point[..kc]); // len cols (ext)
    let eq_hi = eq_evals_gl2(&point[kc..]); // len rows (ext)
    let g = restrict_gl2(evals, &eq_lo, rows, cols, false)?; // out[r] = Σ_c eq_lo[c]·M[r][c]
    Ok(g.iter().zip(eq_hi.iter()).fold(Goldilocks2::zero(), |acc, (&gr, &e)| acc + gr * e))
}

/// Evaluate a base multilinear at MANY GF(p²) points, registering it device-
/// resident ONCE (a single H2D of the whole buffer) and restricting per point —
/// so the O(2ⁿ) upload is shared across the (typically 2) cast claim points.
/// `None` on any CUDA error (caller falls back to CPU). Bit-exact per point with
/// [`eval_base_at_ext_gpu`].
pub fn eval_base_at_ext_multi_gpu(evals: &[u64], points: &[Vec<Goldilocks2>]) -> Option<Vec<Goldilocks2>> {
    let n = match points.first() {
        Some(p) => p.len(),
        None => return Some(Vec::new()),
    };
    assert_eq!(evals.len(), 1usize << n, "evals must be 2^|point|");
    if n == 0 {
        let v = Goldilocks2::new(Goldilocks::from(evals[0]), Goldilocks::zero());
        return Some(vec![v; points.len()]);
    }
    let kc = n / 2;
    let cols = 1usize << kc;
    let rows = 1usize << (n - kc);
    let gm = GpuMatrix::register(evals)?;
    let mut out = Vec::with_capacity(points.len());
    for p in points {
        debug_assert_eq!(p.len(), n, "all points must share arity");
        let eq_lo = eq_evals_gl2(&p[..kc]);
        let eq_hi = eq_evals_gl2(&p[kc..]);
        let g = gm.restrict(&eq_lo, rows, cols, false).ok()?;
        out.push(g.iter().zip(eq_hi.iter()).fold(Goldilocks2::zero(), |acc, (&gr, &e)| acc + gr * e));
    }
    Some(out)
}

// ---------------------------------------------------------------------------
// Lane C (Stage 3a): batched multi-cast RESIDENT `cast.evals`.
//
// `eval_base_at_ext_multi_gpu` shares ONE upload across the points of a single
// call, but frees the buffer at call end — so a STABLE master weight cast at
// EVERY step (and re-cast for the projection AND the forward within a step)
// re-uploads its whole 2^24 buffer each time. This entry reuses the operand
// residency cache (`RESIDENT_OPERAND_CACHE`, shared with
// `restrict_base_resident_cached`): a buffer promotes to a device-resident
// `GpuMatrix` on its SECOND identical sighting and is restricted on-resident
// thereafter — so a stable master pays its H2D once, ever, across casts/steps.
//
// residency-cache split (identical to the operand-build cache):
//   - STABLE weight (same buffer, same content every step): 1st sighting misses
//     (one-shot local upload, freed at call end); 2nd+ sightings HIT the cache
//     → served resident, NO re-upload. So a master cast twice per step is
//     resident from its second appearance on.
//   - FRESH per-step activation (content/fp changes each step → never 2nd-
//     sighted): always a one-shot local upload, restricted per point in the
//     call, then freed — i.e. "upload once" per call, never left resident.
// Either way each point's restrict+combine is the same base×ext GEMV as
// `eval_base_at_ext_gpu`, so the per-point claim is bit-exact regardless of
// which handle (resident or one-shot) served it.
// ---------------------------------------------------------------------------

/// Evaluate a base multilinear at MANY GF(p²) points, reusing the operand
/// residency cache so a STABLE buffer (a committed master weight) is uploaded
/// ONCE across casts/steps and restricted on-resident every time thereafter
/// (2nd-sighting promotion, shared with [`restrict_base_resident_cached`]);
/// a FRESH buffer uploads once for this call and is freed at the end. `evals`
/// is the BASE-field tensor (so its `(ptr,len,fingerprint)` identity keys the
/// cache). Bit-exact per point with [`eval_base_at_ext_gpu`] /
/// `sumcheck_ext::eval_base_at_ext` (same base×ext GEMV + `eq_hi` reduction),
/// gated by `cast_evals_resident_matches_cpu`. `None` on any CUDA/cache error
/// (caller falls back to the CPU multi-eval).
pub fn eval_base_at_ext_multi_resident(
    evals: &[Goldilocks],
    points: &[Vec<Goldilocks2>],
) -> Option<Vec<Goldilocks2>> {
    let n = match points.first() {
        Some(p) => p.len(),
        None => return Some(Vec::new()),
    };
    assert_eq!(evals.len(), 1usize << n, "evals must be 2^|point|");
    if n == 0 {
        let v = Goldilocks2::new(Goldilocks::from(to_u64(evals[0])), Goldilocks::zero());
        return Some(vec![v; points.len()]);
    }
    let kc = n / 2;
    let cols = 1usize << kc;
    let rows = 1usize << (n - kc);

    // Resolve a device handle: prefer the residency cache (a stable buffer is
    // served resident from its 2nd sighting, NO re-upload); on a cache miss
    // (first sighting or a fresh operand) register a ONE-SHOT handle for this
    // call so the upload is still shared across the points here. The cache lock
    // is released before any GPU work (register/restrict), never held across a
    // device-serialized call.
    let ptr = evals.as_ptr() as usize;
    let fp = crate::sumcheck_ext::resident_fingerprint(evals);
    let key = (ptr, evals.len(), fp);
    let handle: std::sync::Arc<GpuMatrix> = {
        let cached = {
            let mut cache = resident_operand_cache().lock().ok()?;
            cache.get_or_promote(key, || {
                let u: Vec<u64> = evals.iter().map(|&e| to_u64(e)).collect();
                GpuMatrix::register(&u).map(std::sync::Arc::new)
            })
        };
        match cached {
            Some(h) => h,
            None => {
                // First sighting / fresh operand: one-shot upload for this call.
                let u: Vec<u64> = evals.iter().map(|&e| to_u64(e)).collect();
                std::sync::Arc::new(GpuMatrix::register(&u)?)
            }
        }
    };

    // Precompute the per-point eq factors: eq_lo (bound by the low kc bits, the
    // GEMV weights) and eq_hi (the outer host-side reduction). Then run ALL the
    // points' inner restricts (same resident matrix, differing eq_lo) in ONE
    // batched launch — the per-point restrict of `eval_base_at_ext_multi_gpu`
    // collapsed to a single `restrict_batched_resident` (N launch/sync sets → 1),
    // bit-exact with N `GpuMatrix::restrict` calls (gated by
    // `restrict_batched_resident_matches_cpu`). A batch failure falls back to the
    // per-point loop so a CUDA hiccup never changes the claim values.
    let eq_los: Vec<Vec<Goldilocks2>> = points.iter().map(|p| eq_evals_gl2(&p[..kc])).collect();
    let eq_his: Vec<Vec<Goldilocks2>> = points.iter().map(|p| eq_evals_gl2(&p[kc..])).collect();
    #[inline]
    fn combine(g: &[Goldilocks2], eq_hi: &[Goldilocks2]) -> Goldilocks2 {
        g.iter().zip(eq_hi.iter()).fold(Goldilocks2::zero(), |acc, (&gr, &e)| acc + gr * e)
    }
    let reqs: Vec<(&GpuMatrix, &[Goldilocks2], usize, usize, bool)> =
        eq_los.iter().map(|eq_lo| (handle.as_ref(), eq_lo.as_slice(), rows, cols, false)).collect();
    if let Ok(gs) = restrict_batched_resident(&reqs) {
        return Some(gs.iter().zip(&eq_his).map(|(g, eq_hi)| combine(g, eq_hi)).collect());
    }
    // Fallback: per-point restrict on the resident handle (still no re-upload).
    let mut out = Vec::with_capacity(points.len());
    for (eq_lo, eq_hi) in eq_los.iter().zip(&eq_his) {
        let g = handle.restrict(eq_lo, rows, cols, false).ok()?;
        out.push(combine(&g, eq_hi));
    }
    Some(out)
}

/// GPU Ligero commit producing OPEN-READY state: RS-encode (batched NTT) +
/// column-hash on device, returning the encoded codeword (`m_rows × n_enc`
/// row-major u64) and the `n_enc` 32-byte leaf digests. `padded` is the input
/// with each row's real coeffs (first `n_enc/2`) followed by zero padding. The
/// Merkle tree's upper levels are cheaply rebuilt CPU-side by the caller.
pub fn ligero_commit(padded: &[u64], m_rows: usize, n_enc: usize) -> Result<(Vec<u64>, Vec<[u8; 32]>), i32> {
    assert_eq!(padded.len(), m_rows * n_enc);
    assert!(n_enc.is_power_of_two());
    let tw = twiddles(n_enc);
    let mut encoded = vec![0u64; m_rows * n_enc];
    let mut leaves_flat = vec![0u8; n_enc * 32];
    let rc = unsafe {
        zkml_ligero_commit(padded.as_ptr(), tw.as_ptr(), m_rows, n_enc, encoded.as_mut_ptr(), leaves_flat.as_mut_ptr())
    };
    if rc != 0 {
        return Err(rc);
    }
    let leaves = leaves_flat
        .chunks_exact(32)
        .map(|c| {
            let mut a = [0u8; 32];
            a.copy_from_slice(c);
            a
        })
        .collect();
    Ok((encoded, leaves))
}

/// All-GPU Ligero/Goldilocks commit COST: RS encode (batched NTT) + column-hash
/// + Merkle tree, device-timed end to end. `data` is `m_rows × n_enc` row-major
/// with each row's real coeffs (first `n_enc/2`) followed by zero padding.
/// Returns `(ns_per_input_element, root)`. Cost measurement — the CPU-side hash
/// unification for bit-exact roots/opens is the integration follow-up.
pub fn ligero_commit_ns(data: &[u64], m_rows: usize, n_enc: usize) -> Result<(f64, [u8; 32]), i32> {
    assert_eq!(data.len(), m_rows * n_enc, "data must be m_rows*n_enc (rows zero-padded to n_enc)");
    assert!(n_enc.is_power_of_two());
    let tw = twiddles(n_enc);
    let mut ns = 0.0f64;
    let mut root = [0u8; 32];
    let rc = unsafe {
        zkml_ligero_commit_ns(data.as_ptr(), tw.as_ptr(), m_rows, n_enc, &mut ns, root.as_mut_ptr())
    };
    if rc == 0 {
        Ok((ns, root))
    } else {
        Err(rc)
    }
}

/// Canonical u64 of a Goldilocks element. Defined in [`crate::gpu_ref_models`]
/// (which is compiled on every build) and re-exported here so the long-standing
/// `gpu_ntt::to_u64` path keeps working.
pub use crate::gpu_ref_models::to_u64;

/// Twiddle table `tw[j] = ωʲ`, `j ∈ [0, n/2)`, with `ω` = arkworks
/// `Radix2EvaluationDomain::<Goldilocks>::new(n).group_gen()` — the exact root
/// the CPU `fft` uses, so the codewords match.
pub fn twiddles(n: usize) -> Vec<u64> {
    let domain = Radix2EvaluationDomain::<Goldilocks>::new(n).expect("goldilocks domain");
    let omega = domain.group_gen();
    let mut tw = Vec::with_capacity(n / 2);
    let mut cur = Goldilocks::ONE;
    for _ in 0..n / 2 {
        tw.push(to_u64(cur));
        cur *= omega;
    }
    tw
}

/// Batched forward NTT of `m_rows` rows of length `n` (power of two), in place on
/// the canonical-u64 representation. `Err(code)` on a CUDA error.
pub fn ntt_batch_u64(data: &mut [u64], m_rows: usize, n: usize) -> Result<(), i32> {
    assert_eq!(data.len(), m_rows * n, "data must be m_rows*n");
    assert!(n.is_power_of_two(), "n must be a power of two");
    let tw = twiddles(n);
    let rc = unsafe { zkml_goldilocks_ntt_host(data.as_mut_ptr(), tw.as_ptr(), m_rows, n) };
    if rc == 0 {
        Ok(())
    } else {
        Err(rc)
    }
}

/// On-device GF(p²) product sum-check — the GPU twin of
/// `sumcheck_ext::prove_ext`. Uploads `f,g` (interleaved c0,c1) once, then per
/// round: a GPU reduction emits the degree-2 round poly (only 6 u64 cross the
/// bus), the host absorbs it + squeezes the GF(p²) challenge (it owns the
/// transcript), and a GPU ping-pong fold advances the resident state — so the
/// O(2ⁿ) f,g never leave the device between rounds. Bit-exact with the CPU
/// `prove_ext` (same round-poly convention, same Fiat–Shamir binding). Returns
/// `(sum, proof, point, f(point), g(point))`.
pub fn prove_ext_gpu(
    f: &[Goldilocks2],
    g: &[Goldilocks2],
    transcript: &mut crate::transcript::Transcript,
) -> (Goldilocks2, crate::sumcheck_ext::SumcheckExtProof, Vec<Goldilocks2>, Goldilocks2, Goldilocks2) {
    use crate::goldilocks::challenge_goldilocks2;
    use crate::sumcheck_ext::{absorb_ext, SumcheckExtProof};
    assert_eq!(f.len(), g.len());
    let len = f.len();
    let n = len.trailing_zeros() as usize;
    assert_eq!(1usize << n, len, "power-of-two length");

    let flat = |v: &[Goldilocks2]| -> Vec<u64> { v.iter().flat_map(|e| [to_u64(e.c0), to_u64(e.c1)]).collect() };
    let f_flat = flat(f);
    let g_flat = flat(g);
    let ctx = unsafe { zkml_gl2_sc_init(f_flat.as_ptr(), g_flat.as_ptr(), len) };
    assert!(!ctx.is_null(), "gl2 sum-check device init failed");
    sc_run_from_ctx(ctx, len, transcript)
}

/// Shared round/fold/final loop for a device-resident sum-check context (used by
/// both the host-init `prove_ext_gpu` and the dev-to-dev `restrict_then_prove_ext_gpu`).
/// Frees `ctx`.
fn sc_run_from_ctx(
    ctx: *mut core::ffi::c_void,
    len: usize,
    transcript: &mut crate::transcript::Transcript,
) -> (Goldilocks2, crate::sumcheck_ext::SumcheckExtProof, Vec<Goldilocks2>, Goldilocks2, Goldilocks2) {
    use crate::goldilocks::challenge_goldilocks2;
    use crate::sumcheck_ext::{absorb_ext, SumcheckExtProof};
    let n = len.trailing_zeros() as usize;
    let mk = |c0: u64, c1: u64| Goldilocks2::new(Goldilocks::from(c0), Goldilocks::from(c1));
    let mut round_polys = Vec::with_capacity(n);
    let mut point = Vec::with_capacity(n);
    let mut claimed_sum = Goldilocks2::new(Goldilocks::from(0u64), Goldilocks::from(0u64));
    for round in 0..n {
        let half = len >> (round + 1);
        let mut out6 = [0u64; 6];
        let rc = unsafe { zkml_gl2_sc_round(ctx, half, out6.as_mut_ptr()) };
        assert_eq!(rc, 0, "gl2 sum-check round kernel failed (rc={rc})");
        let rp = [mk(out6[0], out6[1]), mk(out6[2], out6[3]), mk(out6[4], out6[5])];
        if round == 0 {
            claimed_sum = rp[0] + rp[1];
        }
        absorb_ext(transcript, &rp);
        let r = challenge_goldilocks2(transcript);
        round_polys.push(rp);
        point.push(r);
        let rc = unsafe { zkml_gl2_sc_fold(ctx, half, to_u64(r.c0), to_u64(r.c1)) };
        assert_eq!(rc, 0, "gl2 sum-check fold kernel failed (rc={rc})");
    }
    let mut f2 = [0u64; 2];
    let mut g2 = [0u64; 2];
    let rc = unsafe { zkml_gl2_sc_final(ctx, f2.as_mut_ptr(), g2.as_mut_ptr()) };
    assert_eq!(rc, 0, "gl2 sum-check final download failed (rc={rc})");
    unsafe { zkml_gl2_sc_free(ctx) };
    (claimed_sum, SumcheckExtProof { round_polys }, point, mk(f2[0], f2[1]), mk(g2[0], g2[1]))
}

/// DEV-TO-DEV Scope B: restrict two RESIDENT base matrices (`d_mf`, `d_mg`) by
/// their eq-vectors to the ext operands f,g, and run the Σ f·g sum-check ON the
/// resident operands — the restricted O(2ⁿ) operands NEVER cross the bus (no
/// D→H after restrict, no H→D into sc_init). This is the seam fix: the same
/// logical reduction `restrict → sum-check` as `restrict_gl2` + `prove_ext_gpu`,
/// but without the pointless round-trip that makes the split path decline the GPU.
/// `rows`/`cols`/`collapse` describe both restricts (same shape); the sum-check
/// length is the surviving axis. Bit-identical to `prove_ext_gpu` on the same f,g.
#[allow(clippy::too_many_arguments)]
pub fn restrict_then_prove_ext_gpu(
    d_mf: &GpuMatrix,
    eq_f: &[Goldilocks2],
    rows_f: usize,
    cols_f: usize,
    collapse_f: bool,
    d_mg: &GpuMatrix,
    eq_g: &[Goldilocks2],
    rows_g: usize,
    cols_g: usize,
    collapse_g: bool,
    transcript: &mut crate::transcript::Transcript,
) -> (Goldilocks2, crate::sumcheck_ext::SumcheckExtProof, Vec<Goldilocks2>, Goldilocks2, Goldilocks2) {
    let out_len = if collapse_f { cols_f } else { rows_f };
    debug_assert_eq!(out_len, if collapse_g { cols_g } else { rows_g }, "f,g must share the sum-check axis");
    let flat_eq = |v: &[Goldilocks2]| -> Vec<u64> { v.iter().flat_map(|e| [to_u64(e.c0), to_u64(e.c1)]).collect() };
    let (ef, eg) = (flat_eq(eq_f), flat_eq(eq_g));
    let d_f = unsafe { zkml_gl2_restrict_dev2(d_mf.ptr as *const u64, ef.as_ptr(), rows_f, cols_f, collapse_f as i32) };
    let d_g = unsafe { zkml_gl2_restrict_dev2(d_mg.ptr as *const u64, eg.as_ptr(), rows_g, cols_g, collapse_g as i32) };
    assert!(!d_f.is_null() && !d_g.is_null(), "dev-to-dev restrict failed");
    let ctx = unsafe { zkml_gl2_sc_init_dev(d_f as *const u64, d_g as *const u64, out_len) };
    assert!(!ctx.is_null(), "dev-to-dev sc_init failed");
    unsafe {
        zkml_gl2_free(d_f);
        zkml_gl2_free(d_g);
    }
    sc_run_from_ctx(ctx, out_len, transcript)
}

/// On-device batched product sum-check — the GPU twin of
/// `sumcheck_ext::prove_batch_instances_ext`. The `m` instances share ONE point
/// (one challenge per round) and keep their per-instance finals, so they can NOT
/// be collapsed into a single big sum-check without breaking every caller's claim
/// reduction. LANE A KEYSTONE: instead of the old per-instance-context path (2m
/// tiny kernel launches/round, measured 10× slower — launch-latency bound), the m
/// instances are held DEVICE-RESIDENT CONTIGUOUSLY (`BatchScCtx`, instance h at
/// gl2-offset h·len) and one batched round kernel emits the α-combined degree-2
/// round poly `combined[i] = Σ_h powers[h]·round_poly(f_h,g_h)[i]` in ONE launch,
/// then one batched fold kernel advances ALL m instances by r in ONE launch. So
/// per-round host FFI drops from 2m to ~2.
///   Bit-exact with `prove_batch_instances_ext` is FREE: every device reduction
/// is a sum of GF(p²) elements (associative+commutative → any order == the CPU's
/// rayon reduction) and the α-weight is a field multiply that distributes exactly
/// over the sum, so the α-combined round poly is identical element-for-element.
/// The proof the CPU verifier checks is identical whichever path ran. The win is
/// that the m round-poly reductions and folds — the bulk of the sum-check-bound
/// `train.attn` — run on the GPU in one launch instead of across the box's 8–16
/// vCPUs. `alpha`/`powers` and the transcript are owned by the host (Fiat–Shamir).
pub fn prove_batch_instances_ext_gpu(
    fs: &[Vec<Goldilocks2>],
    gs: &[Vec<Goldilocks2>],
    transcript: &mut crate::transcript::Transcript,
) -> (Vec<Goldilocks2>, crate::sumcheck_ext::BatchInstancesExtProof) {
    use crate::goldilocks::challenge_goldilocks2;
    use crate::sumcheck_ext::{absorb_ext, BatchInstancesExtProof};
    assert_eq!(fs.len(), gs.len(), "instance count mismatch");
    assert!(!fs.is_empty(), "at least one instance");
    let m = fs.len();
    let len = fs[0].len();
    let n = len.trailing_zeros() as usize;
    assert_eq!(1usize << n, len, "power-of-two length");
    for (f, g) in fs.iter().zip(gs) {
        assert_eq!(f.len(), len, "all instances share arity");
        assert_eq!(g.len(), len, "f_h/g_h length mismatch");
    }

    // BIND THE CLAIMS BEFORE THE RLC CHALLENGE — byte-for-byte the loop in
    // `sumcheck_ext::prove_batch_instances_ext`. This driver is a drop-in for that
    // prover (sumcheck_ext.rs:273 dispatches to it), so omitting the absorb does
    // not merely weaken it: prover and verifier disagree on transcript order and
    // every proof it emits is REJECTED. Caught by
    // `prove_batch_instances_ext_gpu_matches_cpu_bitexact` on the box — a
    // cuda-gated test, hence invisible to the default build.
    //
    // Recomputed here, not passed in, exactly as the CPU prover does: the operands
    // are already host-side `Vec<Goldilocks2>` at this seam, so an honest prover's
    // values are exactly the verifier's `claimed_sums` and no caller changes.
    {
        use rayon::prelude::*;
        let sums: Vec<Goldilocks2> = fs
            .par_iter()
            .zip(gs)
            .map(|(f, g)| {
                f.iter().zip(g).fold(Goldilocks2::zero(), |acc, (&a, &b)| acc + a * b)
            })
            .collect();
        for v in &sums {
            transcript.absorb_field_elements(&[v.c0, v.c1]);
        }
    }

    let alpha = challenge_goldilocks2(transcript);
    let mut powers = Vec::with_capacity(m);
    let mut p = Goldilocks2::one();
    for _ in 0..m {
        powers.push(p);
        p *= alpha;
    }

    // Flatten all m instances CONTIGUOUSLY (instance h at gl2-offset h·len) so the
    // whole batch is one device buffer the batched kernel walks in ONE launch.
    let mut f_all = Vec::with_capacity(m * len * 2);
    let mut g_all = Vec::with_capacity(m * len * 2);
    for h in 0..m {
        for e in &fs[h] {
            f_all.push(to_u64(e.c0));
            f_all.push(to_u64(e.c1));
        }
        for e in &gs[h] {
            g_all.push(to_u64(e.c0));
            g_all.push(to_u64(e.c1));
        }
    }
    let powers_flat: Vec<u64> = powers.iter().flat_map(|e| [to_u64(e.c0), to_u64(e.c1)]).collect();

    let ctx = unsafe { zkml_gl2_bsc_init(f_all.as_ptr(), g_all.as_ptr(), m, n) };
    assert!(!ctx.is_null(), "gl2 batched sum-check device init failed");
    let rc = unsafe { zkml_gl2_bsc_set_powers(ctx, powers_flat.as_ptr()) };
    assert_eq!(rc, 0, "gl2 batched set_powers failed (rc={rc})");
    bsc_run_from_ctx(ctx, m, len, transcript)
}

/// Shared round/fold/finals loop for a device-resident BATCHED sum-check context
/// (the batched twin of [`sc_run_from_ctx`]). The host owns Fiat–Shamir: per
/// round it reads the device's α-combined degree-2 round poly (ONE `bsc_round`
/// FFI = 2 kernel launches), absorbs it + squeezes r, then folds ALL m instances
/// on device (ONE `bsc_fold` FFI = 1 launch). Per-round host FFI: 2m → ~2. The
/// `α`/`powers` must already be uploaded via `zkml_gl2_bsc_set_powers`. Frees `ctx`.
fn bsc_run_from_ctx(
    ctx: *mut core::ffi::c_void,
    m: usize,
    len: usize,
    transcript: &mut crate::transcript::Transcript,
) -> (Vec<Goldilocks2>, crate::sumcheck_ext::BatchInstancesExtProof) {
    use crate::goldilocks::challenge_goldilocks2;
    use crate::sumcheck_ext::{absorb_ext, BatchInstancesExtProof};
    let n = len.trailing_zeros() as usize;
    let mk = |c0: u64, c1: u64| Goldilocks2::new(Goldilocks::from(c0), Goldilocks::from(c1));
    let mut round_polys = Vec::with_capacity(n);
    let mut point = Vec::with_capacity(n);
    for round in 0..n {
        let half = len >> (round + 1);
        let mut out6 = [0u64; 6];
        let rc = unsafe { zkml_gl2_bsc_round(ctx, half, out6.as_mut_ptr()) };
        assert_eq!(rc, 0, "gl2 batched round kernel failed (rc={rc})");
        let combined = [mk(out6[0], out6[1]), mk(out6[2], out6[3]), mk(out6[4], out6[5])];
        absorb_ext(transcript, &combined);
        let r = challenge_goldilocks2(transcript);
        round_polys.push(combined);
        point.push(r);
        let rc = unsafe { zkml_gl2_bsc_fold(ctx, half, to_u64(r.c0), to_u64(r.c1)) };
        assert_eq!(rc, 0, "gl2 batched fold kernel failed (rc={rc})");
    }
    let mut out_f = vec![0u64; 2 * m];
    let mut out_g = vec![0u64; 2 * m];
    let rc = unsafe { zkml_gl2_bsc_finals(ctx, out_f.as_mut_ptr(), out_g.as_mut_ptr()) };
    assert_eq!(rc, 0, "gl2 batched finals download failed (rc={rc})");
    unsafe { zkml_gl2_bsc_free(ctx) };
    let f_finals: Vec<Goldilocks2> = (0..m).map(|h| mk(out_f[2 * h], out_f[2 * h + 1])).collect();
    let g_finals: Vec<Goldilocks2> = (0..m).map(|h| mk(out_g[2 * h], out_g[2 * h + 1])).collect();
    (point, BatchInstancesExtProof { round_polys, f_finals, g_finals })
}

// ===========================================================================
// GPU-residency: the non-GEMM integer WITNESS kernels (exp / decompose / RoPE).
//
// These three ops are integer/table (bit-exact by construction — NO float in the
// device kernels; any transcendental lives ONLY in host build-once public tables),
// so they port straight from their CPU references. Each wrapper mirrors the
// `cast_quantize_gpu` pattern: flat host arrays in, `Option<Vec<..>>` out, `None`
// on any CUDA error so the caller keeps the CPU path. The kernel-shaped
// computation is pinned to the CPU oracle byte-for-byte by DEFAULT-BUILD gates:
//   exp       -> wide_exp::tests::exp_fixed_kernel_model_matches_cpu_bit_for_bit
//   decompose -> wide::tests::decompose_recompose_kernel_model_matches_cpu_bit_for_bit
//   RoPE      -> rope::tests::rope_apply_kernel_model_matches_cpu_bit_for_bit
// rmsnorm rsqrt is deliberately ABSENT: the per-row f64 scalar `r` stays HOST-side
// (O(seq)) and is passed down — no on-device transcendental (arch §"rmsnorm rsqrt").
// ===========================================================================

unsafe extern "C" {
    fn zkml_wide_exp_fixed_host(
        tables: *const u64,
        table_size: i32,
        num_digits: i32,
        digits: *const u64,
        n_rows: i32,
        shift: u32,
        out: *mut u64,
    ) -> i32;
    fn zkml_wide_decompose_host(
        mag: *const u64,
        n: i32,
        total_bits: i32,
        digit_bits: i32,
        out: *mut u64,
    ) -> i32;
    fn zkml_wide_recompose_host(
        digits: *const u64,
        n: i32,
        num_digits: i32,
        digit_bits: i32,
        out: *mut u64,
    ) -> i32;
    fn zkml_rope_apply_host(
        c: *const u64,
        s: *const u64,
        x: *const u64,
        rows: i32,
        cols: i32,
        y: *mut u64,
    ) -> i32;
}

/// Wide-softmax exp recombine on device (cuda/wide_exp.cu). `tables_flat` holds
/// `num_digits * table_size` u64 (position-major: `T[j][d]` at `j*table_size + d`,
/// `table_size = 1<<digit_bits`); `digits_flat` holds `n_rows * num_digits` u64
/// (row-major); `shift = out_frac_bits`. Returns `n_rows` fixed-point exp
/// numerators, bit-identical to `WideExpTables::exp_fixed_from_digits` per row
/// (gated by `exp_fixed_kernel_model_matches_cpu_bit_for_bit`). `None` on a CUDA
/// error so the caller keeps the CPU path.
pub fn wide_exp_fixed_gpu(
    tables_flat: &[u64],
    table_size: usize,
    num_digits: usize,
    digits_flat: &[u64],
    n_rows: usize,
    shift: u32,
) -> Option<Vec<u64>> {
    if n_rows == 0 {
        return Some(Vec::new());
    }
    assert_eq!(tables_flat.len(), num_digits * table_size, "tables_flat layout");
    assert_eq!(digits_flat.len(), n_rows * num_digits, "digits_flat layout");
    let mut out = vec![0u64; n_rows];
    let rc = unsafe {
        zkml_wide_exp_fixed_host(
            tables_flat.as_ptr(),
            table_size as i32,
            num_digits as i32,
            digits_flat.as_ptr(),
            n_rows as i32,
            shift,
            out.as_mut_ptr(),
        )
    };
    if rc == 0 {
        Some(out)
    } else {
        None
    }
}

/// Integer digit decompose on device (cuda/wide_decompose.cu): each of `mags.len()`
/// magnitudes into `total_bits/digit_bits` little-endian digits, flat row-major
/// (`out[e*num_digits + d]`). Bit-identical to `wide::decompose_digits` per element
/// (gated by `decompose_recompose_kernel_model_matches_cpu_bit_for_bit`). `None` on
/// a CUDA error.
pub fn decompose_digits_gpu(mags: &[u64], total_bits: usize, digit_bits: usize) -> Option<Vec<u64>> {
    assert_eq!(total_bits % digit_bits, 0, "total_bits must be a multiple of digit_bits");
    let n = mags.len();
    if n == 0 {
        return Some(Vec::new());
    }
    let num_digits = total_bits / digit_bits;
    let mut out = vec![0u64; n * num_digits];
    let rc = unsafe {
        zkml_wide_decompose_host(mags.as_ptr(), n as i32, total_bits as i32, digit_bits as i32, out.as_mut_ptr())
    };
    if rc == 0 {
        Some(out)
    } else {
        None
    }
}

/// Integer digit recompose on device (cuda/wide_decompose.cu): fold `n*num_digits`
/// flat little-endian digits back into `n` magnitudes. Bit-identical to
/// `wide::recompose_digits` per element. `None` on a CUDA error.
pub fn recompose_digits_gpu(digits_flat: &[u64], num_digits: usize, digit_bits: usize) -> Option<Vec<u64>> {
    if digits_flat.is_empty() {
        return Some(Vec::new());
    }
    assert_eq!(digits_flat.len() % num_digits, 0, "digits_flat length must be a multiple of num_digits");
    let n = digits_flat.len() / num_digits;
    let mut out = vec![0u64; n];
    let rc = unsafe {
        zkml_wide_recompose_host(digits_flat.as_ptr(), n as i32, num_digits as i32, digit_bits as i32, out.as_mut_ptr())
    };
    if rc == 0 {
        Some(out)
    } else {
        None
    }
}

/// RoPE apply witness on device (cuda/rope_apply.cu), over CANONICAL-u64
/// Goldilocks operands (row-major, `rows*cols`, `cols>=2`): computes
/// `y[k] = C[k]·X[k] + S[k]·X[row*cols + (j^1)]` with `gl_mul`/`gl_add`, equal to
/// `rope::rope_apply` element-for-element (gated by
/// `rope_apply_kernel_model_matches_cpu_bit_for_bit`). C/S are the public
/// cos/±sin tables (trig baked in host-side). `None` on a CUDA error.
pub fn rope_apply_gpu(c: &[u64], s: &[u64], x: &[u64], rows: usize, cols: usize) -> Option<Vec<u64>> {
    if rows == 0 || cols == 0 {
        return Some(Vec::new());
    }
    let n = rows * cols;
    assert_eq!(c.len(), n, "c layout");
    assert_eq!(s.len(), n, "s layout");
    assert_eq!(x.len(), n, "x layout");
    let mut y = vec![0u64; n];
    let rc = unsafe { zkml_rope_apply_host(c.as_ptr(), s.as_ptr(), x.as_ptr(), rows as i32, cols as i32, y.as_mut_ptr()) };
    if rc == 0 {
        Some(y)
    } else {
        None
    }
}

// ===========================================================================
// GPU-residency: attention's NON-SPINE non-GEMM witness ops (cuda/resident_attn_ops.cu).
//
// The four ops AROUND the attention GEMM spine + exp table-recombine
// (`wide_exp_fixed_gpu`), each pure integer / Goldilocks-field (NO float): the √d
// score scale, the softmax row-sum (denominator), the softmax division/requant
// witness, and the softmax-backward per-row dot. Kernel-shaped computation is
// pinned to the CPU oracle byte-for-byte by DEFAULT-BUILD gates in
// src/resident/attn/ops.rs; the box gates below close the loop through the real
// .cu on hardware. Each wrapper mirrors the `rope_apply_gpu` pattern (flat host
// arrays / device pointers in, `Option<..>` out, `None`/`Err` on a CUDA error so
// the caller keeps the CPU path). The softmax path reuses the COMMITTED INTEGER
// `wide_exp` probabilities end to end (exp = wide_exp_fixed_gpu, sum here, integer
// round_div here) — never an f64 exp/ln (the arch "Open risks" 2nd float island).
// ===========================================================================

unsafe extern "C" {
    fn zkml_gl_affine_host(x: *const u64, c: u64, mask: *const u64, n: i64, y: *mut u64) -> i32;
    // Device-resident √d scale: consumes resident x/mask, returns a resident
    // scaled buffer (device ptr; nullptr on error, sets *rc; free via zkml_gl2_free).
    fn zkml_gl_affine_dev(d_x: *const u64, c: u64, d_mask: *const u64, n: i64, rc: *mut i32) -> *mut u64;
    fn zkml_softmax_rowsum_host(exp: *const u64, rows: i32, cols: i32, out_lo: *mut u64, out_hi: *mut u64) -> i32;
    fn zkml_softmax_rowsum_dev(d_exp: *const u64, rows: i32, cols: i32, out_lo: *mut u64, out_hi: *mut u64) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn zkml_softmax_requant_host(
        num_lo: *const u64,
        num_hi: *const u64,
        d_lo: *const u64,
        d_hi: *const u64,
        up: i32,
        rows: i32,
        cols: i32,
        q_sign: *mut u8,
        q_mag: *mut u64,
        rem_sign: *mut u8,
        rem_mag: *mut u64,
    ) -> i32;
    fn zkml_gl_rowdot_host(p: *const u64, gp: *const u64, rows: i32, cols: i32, out: *mut u64) -> i32;
    fn zkml_gl_rowdot_dev(d_p: *const u64, d_gp: *const u64, rows: i32, cols: i32, out: *mut u64) -> i32;
}

/// √d score scale on device (cuda/resident_attn_ops.cu): `y[k] = x[k]·c + mask[k]`
/// over canonical-u64 Goldilocks, `c = to_u64(pow2(-half))`. Equals the forward's
/// `scaled = scores·2^-½ + mask` element-for-element (gated by
/// `resident::attn::ops::tests::gl_affine_model_matches_forward_scale`). `None` on a
/// CUDA error so the caller keeps the CPU path.
pub fn gl_affine_gpu(x: &[u64], c: u64, mask: &[u64]) -> Option<Vec<u64>> {
    let n = x.len();
    assert_eq!(mask.len(), n, "mask/x length mismatch");
    if n == 0 {
        return Some(Vec::new());
    }
    let mut y = vec![0u64; n];
    let rc = unsafe { zkml_gl_affine_host(x.as_ptr(), c, mask.as_ptr(), n as i64, y.as_mut_ptr()) };
    if rc == 0 {
        Some(y)
    } else {
        None
    }
}

/// Device-resident √d scale: the scores `d_x` (from the resident QKᵀ recombine)
/// and the pinned public `d_mask` stay on device; the scaled scores land RESIDENT
/// (a [`GpuMatrix`]) to feed the exp kernel with no host round-trip (the residency
/// INVARIANT). Same field arithmetic as [`gl_affine_gpu`]. `None` on a CUDA error.
///
/// # Safety
/// `d_x` and `d_mask` must be valid device pointers to at least `n` canonical-u64
/// Goldilocks for the duration of the call.
#[cfg(feature = "cuda_kernels")]
pub unsafe fn gl_affine_resident(d_x: *const u64, c: u64, d_mask: *const u64, n: usize) -> Option<GpuMatrix> {
    if n == 0 {
        return None;
    }
    let mut rc: i32 = 0;
    let ptr = unsafe { zkml_gl_affine_dev(d_x, c, d_mask, n as i64, &mut rc as *mut i32) };
    if ptr.is_null() {
        return None;
    }
    Some(GpuMatrix::from_device(ptr as usize, n))
}

/// softmax per-row denominator on device: `Σ_c exp[r*cols+c]` accumulated in u128,
/// returned per row. `exp` are the fixed-point `wide_exp` numerators. Equals the
/// forward's `sum_exp_raw` (gated by `resident::attn::ops::tests::rowsum_model_matches_forward_sum`).
/// `None` on a CUDA error.
pub fn softmax_rowsum_gpu(exp: &[u64], rows: usize, cols: usize) -> Option<Vec<u128>> {
    assert_eq!(exp.len(), rows * cols, "exp layout");
    if rows == 0 || cols == 0 {
        return Some(vec![0u128; rows]);
    }
    let (mut lo, mut hi) = (vec![0u64; rows], vec![0u64; rows]);
    let rc =
        unsafe { zkml_softmax_rowsum_host(exp.as_ptr(), rows as i32, cols as i32, lo.as_mut_ptr(), hi.as_mut_ptr()) };
    if rc != 0 {
        return None;
    }
    Some((0..rows).map(|r| ((hi[r] as u128) << 64) | lo[r] as u128).collect())
}

/// Device-resident rowsum: `d_exp` already resident (e.g. the exp recombine
/// output); only the small per-row u128 sums cross D->H. Same result as
/// [`softmax_rowsum_gpu`].
///
/// # Safety
/// `d_exp` must be a valid device pointer to at least `rows*cols` canonical-u64.
#[cfg(feature = "cuda_kernels")]
pub unsafe fn softmax_rowsum_resident(d_exp: *const u64, rows: usize, cols: usize) -> Option<Vec<u128>> {
    if rows == 0 || cols == 0 {
        return Some(vec![0u128; rows]);
    }
    let (mut lo, mut hi) = (vec![0u64; rows], vec![0u64; rows]);
    let rc = unsafe { zkml_softmax_rowsum_dev(d_exp, rows as i32, cols as i32, lo.as_mut_ptr(), hi.as_mut_ptr()) };
    if rc != 0 {
        return None;
    }
    Some((0..rows).map(|r| ((hi[r] as u128) << 64) | lo[r] as u128).collect())
}

/// softmax division/requant witness on device: for each output element (row
/// `r=i/cols`), `n_scaled = N[i]<<up`, `q = round(n_scaled/D_r)`, `rem = n_scaled −
/// q·D_r` via the exact integer `round_div` (ties TOWARD zero: `2·rem == ±D_r`
/// keeps the truncated quotient — see `stark::requant_ext::round_div_i128`, which
/// this kernel mirrors; note `f64::round` ties AWAY from zero, so do not
/// substitute it). Returns one
/// [`crate::resident::attn::ops::RequantCell`] per element — the REVEALED quotient +
/// remainder of `prove_softmax_requant_matrix_ext` (gated by
/// `resident::attn::ops::tests::requant_model_matches_round_div_witness`). `None` on a
/// CUDA error. `numerator_int[i]` is the exact signed i128 numerator; `d_int[r]` the
/// per-row denominator (> 0, < 2^62).
pub fn softmax_requant_gpu(
    numerator_int: &[i128],
    d_int: &[u128],
    up: u32,
    rows: usize,
    cols: usize,
) -> Option<Vec<crate::resident::attn::ops::RequantCell>> {
    use crate::resident::attn::ops::{i128_to_lo_hi, u128_to_lo_hi, RequantCell};
    assert_eq!(numerator_int.len(), rows * cols, "numerator layout");
    assert_eq!(d_int.len(), rows, "denominator layout");
    let total = rows * cols;
    if total == 0 {
        return Some(Vec::new());
    }
    let (mut num_lo, mut num_hi) = (Vec::with_capacity(total), Vec::with_capacity(total));
    for &n in numerator_int {
        let (lo, hi) = i128_to_lo_hi(n);
        num_lo.push(lo);
        num_hi.push(hi);
    }
    let (mut d_lo, mut d_hi) = (Vec::with_capacity(rows), Vec::with_capacity(rows));
    for &d in d_int {
        let (lo, hi) = u128_to_lo_hi(d);
        d_lo.push(lo);
        d_hi.push(hi);
    }
    let mut q_sign = vec![0u8; total];
    let mut q_mag = vec![0u64; total];
    let mut rem_sign = vec![0u8; total];
    let mut rem_mag = vec![0u64; total];
    let rc = unsafe {
        zkml_softmax_requant_host(
            num_lo.as_ptr(),
            num_hi.as_ptr(),
            d_lo.as_ptr(),
            d_hi.as_ptr(),
            up as i32,
            rows as i32,
            cols as i32,
            q_sign.as_mut_ptr(),
            q_mag.as_mut_ptr(),
            rem_sign.as_mut_ptr(),
            rem_mag.as_mut_ptr(),
        )
    };
    if rc != 0 {
        return None;
    }
    Some(
        (0..total)
            .map(|i| RequantCell {
                q_sign: q_sign[i] != 0,
                q_mag: q_mag[i],
                rem_sign: rem_sign[i] != 0,
                rem_mag: rem_mag[i],
            })
            .collect(),
    )
}

/// dsoftmax per-row dot on device: `⟨p, grad_p⟩` per row over Goldilocks (gated by
/// `resident::attn::ops::tests::rowdot_model_matches_dsoftmax_dot`). `None` on a CUDA
/// error.
pub fn gl_rowdot_gpu(p: &[u64], gp: &[u64], rows: usize, cols: usize) -> Option<Vec<u64>> {
    assert_eq!(p.len(), rows * cols, "p layout");
    assert_eq!(gp.len(), rows * cols, "gp layout");
    if rows == 0 || cols == 0 {
        return Some(vec![0u64; rows]);
    }
    let mut out = vec![0u64; rows];
    let rc = unsafe { zkml_gl_rowdot_host(p.as_ptr(), gp.as_ptr(), rows as i32, cols as i32, out.as_mut_ptr()) };
    if rc == 0 {
        Some(out)
    } else {
        None
    }
}

/// Device-resident dsoftmax dot: `d_p`/`d_gp` already resident; only the small
/// per-row dot vector crosses D->H (it is revealed/absorbed anyway). Same result
/// as [`gl_rowdot_gpu`].
///
/// # Safety
/// `d_p` and `d_gp` must be valid device pointers to at least `rows*cols` canonical-u64.
#[cfg(feature = "cuda_kernels")]
pub unsafe fn gl_rowdot_resident(d_p: *const u64, d_gp: *const u64, rows: usize, cols: usize) -> Option<Vec<u64>> {
    if rows == 0 || cols == 0 {
        return Some(vec![0u64; rows]);
    }
    let mut out = vec![0u64; rows];
    let rc = unsafe { zkml_gl_rowdot_dev(d_p, d_gp, rows as i32, cols as i32, out.as_mut_ptr()) };
    if rc == 0 {
        Some(out)
    } else {
        None
    }
}

// --- `&GpuMatrix`-handle wrappers over the raw-pointer resident attn ops -------
// The `gl_affine_resident` / `softmax_rowsum_resident` / `gl_rowdot_resident`
// entry points above take raw `*const u64` device pointers; `GpuMatrix::ptr` is
// module-private, so a caller outside `gpu_ntt` (the `GpuPipeline` resident attn
// methods) cannot form those pointers. These thin wrappers take the RESIDENT
// handle by reference and access `.ptr` in-module — mirroring the MLP-op
// `resident_hadamard_dev`/`resident_rmsnorm_dev` handle wrappers. No new kernel.

/// √d score scale over a RESIDENT `x` + a RESIDENT public `mask`, result RESIDENT
/// (`n`). Handle form of [`gl_affine_resident`].
#[cfg(feature = "cuda_kernels")]
pub fn resident_gl_affine_dev(x: &GpuMatrix, c: u64, mask: &GpuMatrix, n: usize) -> Option<GpuMatrix> {
    assert_eq!(x.len, n, "affine x length mismatch");
    assert_eq!(mask.len, n, "affine mask length mismatch");
    unsafe { gl_affine_resident(x.ptr as *const u64, c, mask.ptr as *const u64, n) }
}

/// softmax per-row denominator over a RESIDENT `exp`; only the per-row u128 reveal
/// crosses D→H. Handle form of [`softmax_rowsum_resident`].
#[cfg(feature = "cuda_kernels")]
pub fn resident_softmax_rowsum_dev(exp: &GpuMatrix, rows: usize, cols: usize) -> Option<Vec<u128>> {
    assert_eq!(exp.len, rows * cols, "rowsum exp shape mismatch");
    unsafe { softmax_rowsum_resident(exp.ptr as *const u64, rows, cols) }
}

/// dsoftmax per-row dot over RESIDENT `p`/`gp`; only the per-row dot reveal crosses
/// D→H. Handle form of [`gl_rowdot_resident`].
#[cfg(feature = "cuda_kernels")]
pub fn resident_gl_rowdot_dev(p: &GpuMatrix, gp: &GpuMatrix, rows: usize, cols: usize) -> Option<Vec<u64>> {
    assert_eq!(p.len, rows * cols, "rowdot p shape mismatch");
    assert_eq!(gp.len, rows * cols, "rowdot gp shape mismatch");
    unsafe { gl_rowdot_resident(p.ptr as *const u64, gp.ptr as *const u64, rows, cols) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ff::UniformRand;
    use ark_std::test_rng;

    /// Ozaki-I inner limb GEMM: the WMMA int8 tensor-core kernel must equal a
    /// plain CPU i32 GEMM bit-for-bit (int32 accumulation is exact for these K).
    /// Covers multiple-of-16 and PADDED (non-multiple-of-16) M/K/N, and the full
    /// signed int8 range incl the -128 extreme.
    #[test]
    fn ozaki_int8_gemm_matches_cpu() {
        use ark_std::rand::Rng;
        let mut rng = test_rng();
        for &(m, k, n) in &[(16usize, 16, 16), (32, 64, 48), (17, 33, 19), (1, 2048, 64), (64, 8192, 16)] {
            let a: Vec<i8> = (0..m * k).map(|_| rng.gen_range(-128..=127) as i8).collect();
            let b: Vec<i8> = (0..k * n).map(|_| rng.gen_range(-128..=127) as i8).collect();
            let gpu = ozaki_int8_gemm(&a, &b, m, k, n).expect("gpu int8 gemm");
            let mut cpu = vec![0i32; m * n];
            for i in 0..m {
                for kk in 0..k {
                    let av = a[i * k + kk] as i32;
                    if av == 0 {
                        continue;
                    }
                    for j in 0..n {
                        cpu[i * n + j] += av * b[kk * n + j] as i32;
                    }
                }
            }
            assert_eq!(gpu, cpu, "int8 GEMM mismatch (m={m} k={k} n={n})");
        }
    }

    /// GPU-residency Stage 2: the device integer cast quantizer
    /// (`cast_quantize_gpu`) must produce packed bits bit-for-bit identical to
    /// `T::quantize_dyadic(sign, mag, exp2).to_bits()` for every format, over the
    /// SAME (sign, magnitude, exp2) sweep as the CPU gates in fp8/bf16/fp16 (incl
    /// mag=0 for the zero / signed-subnormal-zero edge, the FP8 promotion at the
    /// 7.5·2^-9 midpoint, and saturation at the exponent extremes). Box-only
    /// (`--features cuda_kernels`); cheap.
    #[cfg(feature = "cuda_kernels")]
    #[test]
    fn cast_quantize_gpu_matches_cpu() {
        use crate::bf16::Bf16;
        use crate::dyadic::Dyadic;
        use crate::fp16::Fp16;
        use crate::fp8::Fp8;

        fn check<T: Dyadic>(fmt: i32, mags: &[u64], exp_lo: i32, exp_hi: i32) {
            let mut signs: Vec<u8> = Vec::new();
            let mut magv: Vec<u64> = Vec::new();
            let mut expv: Vec<i32> = Vec::new();
            for &sign in &[false, true] {
                for &mag in mags {
                    for exp2 in exp_lo..=exp_hi {
                        signs.push(sign as u8);
                        magv.push(mag);
                        expv.push(exp2);
                    }
                }
            }
            let out = cast_quantize_gpu(&signs, &magv, &expv, fmt).expect("gpu cast quantize");
            assert_eq!(out.len(), signs.len());
            for i in 0..signs.len() {
                let sign = signs[i] == 1;
                let expected = Dyadic::to_bits(T::quantize_dyadic(sign, magv[i], expv[i]));
                assert_eq!(out[i], expected, "fmt={fmt} sign={sign} mag={} exp2={}", magv[i], expv[i]);
            }
        }

        // Same sweeps as the CPU gates (magnitudes + explicit boundary values),
        // with mag=0 prepended to cover the zero / signed-subnormal-zero edge.
        let base: Vec<u64> = std::iter::once(0u64).chain(1..=8192).collect();

        let mut fp8_mags = base.clone();
        fp8_mags.extend_from_slice(&[
            1 << 10,
            (1 << 10) + 1,
            (1 << 15) - 1,
            1 << 15,
            (1 << 19) + 12345,
            (1 << 20) - 1,
            1 << 20,
            29,
            30,
            31,
            15,
            16,
            17,
        ]);
        check::<Fp8>(CAST_FP8, &fp8_mags, -30, 15);

        let mut bf16_mags = base.clone();
        bf16_mags.extend_from_slice(&[1 << 10, (1 << 15) - 1, 1 << 15, (1 << 20) - 1, 1 << 20, 127, 128, 129, 255, 256]);
        check::<Bf16>(CAST_BF16, &bf16_mags, -30, 10);

        let mut fp16_mags = base;
        fp16_mags.extend_from_slice(&[1 << 10, (1 << 15) - 1, 1 << 15, (1 << 20) - 1, 1 << 20, 1023, 1024, 1025, 2047, 2048]);
        check::<Fp16>(CAST_FP16, &fp16_mags, -30, 20);
    }

    /// The GPU base×ext restriction must equal the CPU eq-combine bit-for-bit,
    /// both collapse directions.
    #[test]
    fn gl2_restrict_matches_cpu() {
        use crate::goldilocks::Goldilocks2;
        let mut rng = test_rng();
        for &(rl, cl, collapse) in &[(3usize, 4usize, true), (4, 3, false), (7, 9, true), (9, 7, false)] {
            let (rows, cols) = (1usize << rl, 1usize << cl);
            let m: Vec<u64> = (0..rows * cols).map(|_| to_u64(Goldilocks::rand(&mut rng))).collect();
            let n_eq = if collapse { rows } else { cols };
            let eq: Vec<Goldilocks2> =
                (0..n_eq).map(|_| Goldilocks2::new(Goldilocks::rand(&mut rng), Goldilocks::rand(&mut rng))).collect();
            let gpu = restrict_gl2(&m, &eq, rows, cols, collapse).expect("gpu restrict");

            // CPU reference: out = eq-combine of the base matrix along the axis.
            let n_out = if collapse { cols } else { rows };
            let mut cpu = vec![Goldilocks2::new(Goldilocks::from(0u64), Goldilocks::from(0u64)); n_out];
            for r in 0..rows {
                for c in 0..cols {
                    let base = Goldilocks2::new(Goldilocks::from(m[r * cols + c]), Goldilocks::from(0u64));
                    let (idx, e) = if collapse { (c, eq[r]) } else { (r, eq[c]) };
                    cpu[idx] += e * base;
                }
            }
            assert_eq!(gpu, cpu, "restrict mismatch (rows={rows} cols={cols} collapse={collapse})");
            // resident-handle path must match the host path exactly.
            let handle = GpuMatrix::register(&m).expect("register");
            assert_eq!(handle.restrict(&eq, rows, cols, collapse).expect("dev restrict"), gpu, "resident restrict mismatch");
        }
    }

    /// Track B soundness gate: the operand-build RESIDENCY cache
    /// (`restrict_base_resident_cached`) must (a) MISS on a buffer's first sighting
    /// (returns None → caller runs CPU) and HIT on the second+ sightings, and (b)
    /// every resident restrict be BIT-EXACT with `restrict_base_by_ext`. This is
    /// the correctness gate behind `ZKML_GPU_RESIDENT`: the operand vector — and
    /// thus the sum-check and transcript — must not depend on which path built it.
    /// Runs on the box (`--features cuda_kernels`); it is cheap (2^16).
    #[test]
    fn restrict_base_resident_cached_matches_cpu() {
        use crate::sumcheck_ext::{resident_fingerprint, restrict_base_by_ext};
        let mut rng = test_rng();
        for &(rl, cl, collapse) in &[(8usize, 8usize, true), (7, 9, false)] {
            let (rows, cols) = (1usize << rl, 1usize << cl);
            let m: Vec<Goldilocks> = (0..rows * cols).map(|_| Goldilocks::rand(&mut rng)).collect();
            let n_eq = if collapse { rows } else { cols };
            let eq: Vec<Goldilocks2> =
                (0..n_eq).map(|_| Goldilocks2::new(Goldilocks::rand(&mut rng), Goldilocks::rand(&mut rng))).collect();
            let want = restrict_base_by_ext(&m, &eq, rows, cols, collapse);
            let (ptr, fp) = (m.as_ptr() as usize, resident_fingerprint(&m));

            // First sighting: miss (None) — the caller runs CPU that once.
            assert!(
                restrict_base_resident_cached(&m, &eq, rows, cols, collapse, ptr, fp).is_none(),
                "first sighting must miss ({rows}x{cols})"
            );
            // Second + third sightings: resident, bit-exact with the CPU restrict.
            for sighting in 1..=2 {
                let got = restrict_base_resident_cached(&m, &eq, rows, cols, collapse, ptr, fp)
                    .unwrap_or_else(|| panic!("sighting {sighting} must be resident"));
                assert_eq!(got, want, "resident restrict != CPU ({rows}x{cols}, sighting {sighting})");
            }
        }
    }

    /// Redesign B soundness gate: the BATCHED restrict (`restrict_batched_resident`,
    /// N resident matrix×eq restricts in one launch set) must be BIT-EXACT with N
    /// separate `restrict_base_by_ext` CPU restricts — for a heterogeneous batch
    /// (mixed shapes AND both collapse directions, as `prove_matmul_virtual_batch_ext`
    /// issues: an f collapse=true and a g collapse=false per instance). This pins
    /// that batching does not change any operand vector (hence the sum-check and
    /// transcript are unchanged). Runs on the box (`--features cuda_kernels`); cheap.
    #[test]
    fn restrict_batched_resident_matches_cpu() {
        use crate::sumcheck_ext::restrict_base_by_ext;
        let mut rng = test_rng();
        // (rows_log, cols_log, collapse) — heterogeneous shapes + both directions.
        let specs = [(8usize, 8usize, true), (7usize, 9usize, false), (9usize, 7usize, true), (6usize, 10usize, false)];
        let mats: Vec<Vec<Goldilocks>> = specs
            .iter()
            .map(|&(rl, cl, _)| (0..(1usize << rl) * (1usize << cl)).map(|_| Goldilocks::rand(&mut rng)).collect())
            .collect();
        let eqs: Vec<Vec<Goldilocks2>> = specs
            .iter()
            .map(|&(rl, cl, cr)| {
                let n_eq = if cr { 1usize << rl } else { 1usize << cl };
                (0..n_eq).map(|_| Goldilocks2::new(Goldilocks::rand(&mut rng), Goldilocks::rand(&mut rng))).collect()
            })
            .collect();
        let handles: Vec<GpuMatrix> = mats
            .iter()
            .map(|m| {
                let u: Vec<u64> = m.iter().map(|&e| to_u64(e)).collect();
                GpuMatrix::register(&u).expect("register")
            })
            .collect();
        let reqs: Vec<(&GpuMatrix, &[Goldilocks2], usize, usize, bool)> = specs
            .iter()
            .enumerate()
            .map(|(i, &(rl, cl, cr))| (&handles[i], eqs[i].as_slice(), 1usize << rl, 1usize << cl, cr))
            .collect();
        let got = restrict_batched_resident(&reqs).expect("batched restrict");
        assert_eq!(got.len(), specs.len());
        for (i, &(rl, cl, cr)) in specs.iter().enumerate() {
            let want = restrict_base_by_ext(&mats[i], &eqs[i], 1usize << rl, 1usize << cl, cr);
            assert_eq!(got[i], want, "batched restrict != CPU for spec {i}");
        }
    }

    /// LANE B soundness gate: the device-OUTPUT batched restrict
    /// (`restrict_batched_resident_dev`, N restricts in one launch set with the N
    /// outputs left RESIDENT in one contiguous device buffer) must be BIT-EXACT
    /// with N separate `restrict_base_by_ext` CPU restricts — same heterogeneous
    /// batch (mixed shapes + both collapse directions) as the H->D twin. Downloads
    /// the device buffer and checks every per-instance slice, pinning that keeping
    /// the operands resident (for the Stage-2 device sum-check seam) does not
    /// change any operand vector. Runs on the box (`--features cuda_kernels`).
    #[test]
    fn restrict_batched_resident_dev_matches_cpu() {
        use crate::sumcheck_ext::restrict_base_by_ext;
        let mut rng = test_rng();
        // (rows_log, cols_log, collapse) — heterogeneous shapes + both directions.
        let specs = [(8usize, 8usize, true), (7usize, 9usize, false), (9usize, 7usize, true), (6usize, 10usize, false)];
        let mats: Vec<Vec<Goldilocks>> = specs
            .iter()
            .map(|&(rl, cl, _)| (0..(1usize << rl) * (1usize << cl)).map(|_| Goldilocks::rand(&mut rng)).collect())
            .collect();
        let eqs: Vec<Vec<Goldilocks2>> = specs
            .iter()
            .map(|&(rl, cl, cr)| {
                let n_eq = if cr { 1usize << rl } else { 1usize << cl };
                (0..n_eq).map(|_| Goldilocks2::new(Goldilocks::rand(&mut rng), Goldilocks::rand(&mut rng))).collect()
            })
            .collect();
        let handles: Vec<GpuMatrix> = mats
            .iter()
            .map(|m| {
                let u: Vec<u64> = m.iter().map(|&e| to_u64(e)).collect();
                GpuMatrix::register(&u).expect("register")
            })
            .collect();
        let reqs: Vec<(&GpuMatrix, &[Goldilocks2], usize, usize, bool)> = specs
            .iter()
            .enumerate()
            .map(|(i, &(rl, cl, cr))| (&handles[i], eqs[i].as_slice(), 1usize << rl, 1usize << cl, cr))
            .collect();
        let batch = restrict_batched_resident_dev(&reqs).expect("device-output batched restrict");
        assert_eq!(batch.len(), specs.len());
        // Per-instance metadata: out_len matches the surviving axis.
        for (i, &(rl, cl, cr)) in specs.iter().enumerate() {
            let want_len = if cr { 1usize << cl } else { 1usize << rl };
            assert_eq!(batch.out_len(i), want_len, "out_len mismatch for spec {i}");
        }
        // Download the resident buffer and compare every slice bit-for-bit.
        let got = batch.download().expect("download resident buffer");
        assert_eq!(got.len(), specs.len());
        for (i, &(rl, cl, cr)) in specs.iter().enumerate() {
            let want = restrict_base_by_ext(&mats[i], &eqs[i], 1usize << rl, 1usize << cl, cr);
            assert_eq!(got[i], want, "device-output batched restrict != CPU for spec {i}");
        }
    }

    /// Redesign B A/B bench: the operand build of an attention-scale batch — N
    /// instances, each an f (collapse=true) + g (collapse=false) restrict of a
    /// resident 2^22 matrix — three ways per step: (1) 16-vCPU CPU-parallel
    /// `restrict_base_by_ext`; (2) per-call resident (Track B, one
    /// `GpuMatrix::restrict` per operand = 2·N launch/sync sets); (3) ONE batched
    /// `restrict_batched_resident` (2·N restricts, one launch set). Answers whether
    /// batching beats the 16-vCPU CPU by MORE than Track B's 4.5%.
    /// cargo test --release --features cuda_kernels --lib restrict_batched_ab_bench -- --ignored --nocapture --test-threads=1
    #[test]
    #[ignore]
    fn restrict_batched_ab_bench() {
        use crate::sumcheck_ext::restrict_base_by_ext;
        use std::time::Instant;
        let mut rng = test_rng();
        let n_inst = 16usize; // GQA-ish per-step head/instance count
        let (rows, cols) = (1usize << 9, 1usize << 13); // 2^22 per operand
        let mats_a: Vec<Vec<Goldilocks>> =
            (0..n_inst).map(|_| (0..rows * cols).map(|_| Goldilocks::rand(&mut rng)).collect()).collect();
        let mats_b: Vec<Vec<Goldilocks>> =
            (0..n_inst).map(|_| (0..rows * cols).map(|_| Goldilocks::rand(&mut rng)).collect()).collect();
        // f collapses rows of A (eq len rows), g collapses cols of B (eq len cols).
        let eq_a: Vec<Goldilocks2> =
            (0..rows).map(|_| Goldilocks2::new(Goldilocks::rand(&mut rng), Goldilocks::rand(&mut rng))).collect();
        let eq_b: Vec<Goldilocks2> =
            (0..cols).map(|_| Goldilocks2::new(Goldilocks::rand(&mut rng), Goldilocks::rand(&mut rng))).collect();
        let ha: Vec<GpuMatrix> = mats_a
            .iter()
            .map(|m| GpuMatrix::register(&m.iter().map(|&e| to_u64(e)).collect::<Vec<_>>()).expect("reg"))
            .collect();
        let hb: Vec<GpuMatrix> = mats_b
            .iter()
            .map(|m| GpuMatrix::register(&m.iter().map(|&e| to_u64(e)).collect::<Vec<_>>()).expect("reg"))
            .collect();
        let reqs: Vec<(&GpuMatrix, &[Goldilocks2], usize, usize, bool)> = (0..n_inst)
            .flat_map(|i| {
                [(&ha[i], eq_a.as_slice(), rows, cols, true), (&hb[i], eq_b.as_slice(), cols, rows, false)]
            })
            .collect();
        // warm
        let _ = restrict_batched_resident(&reqs);
        let iters = 10;

        let t = Instant::now();
        for _ in 0..iters {
            let mut _acc = 0usize;
            for i in 0..n_inst {
                _acc += restrict_base_by_ext(&mats_a[i], &eq_a, rows, cols, true).len();
                _acc += restrict_base_by_ext(&mats_b[i], &eq_b, cols, rows, false).len();
            }
        }
        let cpu_ms = t.elapsed().as_secs_f64() * 1e3 / iters as f64;

        let t = Instant::now();
        for _ in 0..iters {
            for i in 0..n_inst {
                let _ = ha[i].restrict(&eq_a, rows, cols, true).unwrap();
                let _ = hb[i].restrict(&eq_b, cols, rows, false).unwrap();
            }
        }
        let percall_ms = t.elapsed().as_secs_f64() * 1e3 / iters as f64;

        let t = Instant::now();
        for _ in 0..iters {
            let _ = restrict_batched_resident(&reqs).unwrap();
        }
        let batch_ms = t.elapsed().as_secs_f64() * 1e3 / iters as f64;

        println!("\n  batched operand-build ({n_inst} instances × 2 restricts @2^22):");
        println!("  CPU(16-vCPU) {cpu_ms:.2} ms  per-call-resident {percall_ms:.2} ms  BATCHED {batch_ms:.2} ms");
        println!(
            "  batched vs CPU: {:.2}×   vs per-call resident: {:.2}×",
            cpu_ms / batch_ms,
            percall_ms / batch_ms
        );
    }

    /// Track B A/B bench: operand-build restrict of a real 2^24 committed weight
    /// (dm=2^11 × dff=2^13, the MLP/proj shapes), across N prove "steps" that reuse
    /// the SAME weight buffer. Compares the three paths per step:
    ///   1. CPU-parallel `restrict_base_by_ext` — the 16-vCPU baseline;
    ///   2. re-uploading `restrict_gl2` (ZKML_GPU_OPERAND_BUILD) — H→D's the whole
    ///      2^24 matrix EVERY step (the ~5× regression);
    ///   3. resident cache (`restrict_base_resident_cached`, ZKML_GPU_RESIDENT) —
    ///      uploads ONCE (step-2 promotion), restricts on-resident thereafter.
    /// Prints step-1 (cold) and steady-state (warm) per path, so the box answers
    /// the open question: does resident GPU operand-build beat the 16-vCPU CPU?
    /// cargo test --release --features cuda_kernels --lib
    ///   operand_build_resident_ab_bench -- --ignored --nocapture --test-threads=1
    #[test]
    #[ignore]
    fn operand_build_resident_ab_bench() {
        use crate::sumcheck_ext::{resident_fingerprint, restrict_base_by_ext};
        use std::time::Instant;
        let mut rng = test_rng();
        // Weight `b` is n_k × b_cols; the operand-build restricts it collapse=false
        // (out len n_k). Real MLP/proj: 2^11 × 2^13 = 2^24.
        let (rows, cols) = (1usize << 11, 1usize << 13);
        let m: Vec<Goldilocks> = (0..rows * cols).map(|_| Goldilocks::rand(&mut rng)).collect();
        let mu: Vec<u64> = m.iter().map(|&e| to_u64(e)).collect();
        let eq: Vec<Goldilocks2> =
            (0..cols).map(|_| Goldilocks2::new(Goldilocks::rand(&mut rng), Goldilocks::rand(&mut rng))).collect();
        let (ptr, fp) = (m.as_ptr() as usize, resident_fingerprint(&m));
        let steps = 6usize;

        let mut cpu_ms = Vec::new();
        let mut reup_ms = Vec::new();
        let mut res_ms = Vec::new();
        let cref = restrict_base_by_ext(&m, &eq, rows, cols, false);
        for _ in 0..steps {
            let t = Instant::now();
            let c = restrict_base_by_ext(&m, &eq, rows, cols, false);
            cpu_ms.push(t.elapsed().as_secs_f64() * 1e3);
            assert_eq!(c, cref);

            let t = Instant::now();
            let r = restrict_gl2(&mu, &eq, rows, cols, false).expect("reupload restrict");
            reup_ms.push(t.elapsed().as_secs_f64() * 1e3);
            assert_eq!(r, cref, "re-upload path != CPU");

            let t = Instant::now();
            let s = restrict_base_resident_cached(&m, &eq, rows, cols, false, ptr, fp);
            res_ms.push(t.elapsed().as_secs_f64() * 1e3);
            if let Some(s) = s {
                assert_eq!(s, cref, "resident path != CPU");
            }
        }
        let warm = |v: &[f64]| v[2..].iter().sum::<f64>() / (v.len() - 2) as f64;
        println!("\n  operand-build 2^24 (rows={rows} cols={cols}, {steps} steps):");
        println!("  {:>18} {:>10} {:>14}", "path", "step1(ms)", "steady(ms)");
        println!("  {:>18} {:>10.2} {:>14.2}", "CPU (16-vCPU)", cpu_ms[0], warm(&cpu_ms));
        println!("  {:>18} {:>10.2} {:>14.2}", "reupload GPU", reup_ms[0], warm(&reup_ms));
        println!("  {:>18} {:>10.2} {:>14.2}  (step1 = CPU miss)", "resident GPU", res_ms[0], warm(&res_ms));
        println!(
            "  resident steady vs CPU: {:.2}×   vs reupload: {:.2}×",
            warm(&cpu_ms) / warm(&res_ms),
            warm(&reup_ms) / warm(&res_ms)
        );
    }

    /// The GPU MLE eval of a base multilinear at a GF(p²) point must equal the
    /// CPU `eval_base_at_ext` bit-for-bit — this is the soundness gate for the
    /// #18 cast-eval offload (the claim value the prover writes and the verifier
    /// checks must be identical regardless of which path computed it). Covers
    /// even/odd arities and the multi-point resident path.
    #[test]
    fn eval_base_at_ext_gpu_matches_cpu() {
        use crate::sumcheck_ext::eval_base_at_ext;
        let mut rng = test_rng();
        for &nv in &[1usize, 2, 3, 5, 8, 11] {
            let len = 1usize << nv;
            let evals_f: Vec<Goldilocks> = (0..len).map(|_| Goldilocks::rand(&mut rng)).collect();
            let evals_u: Vec<u64> = evals_f.iter().map(|&e| to_u64(e)).collect();
            // Two independent points, to exercise the multi-point resident path.
            let points: Vec<Vec<Goldilocks2>> = (0..2)
                .map(|_| (0..nv).map(|_| Goldilocks2::new(Goldilocks::rand(&mut rng), Goldilocks::rand(&mut rng))).collect())
                .collect();
            for p in &points {
                let cpu = eval_base_at_ext(&evals_f, p);
                let gpu = eval_base_at_ext_gpu(&evals_u, p).expect("gpu eval");
                assert_eq!(gpu, cpu, "single-eval mismatch at nv={nv}");
            }
            let cpu_multi: Vec<Goldilocks2> = points.iter().map(|p| eval_base_at_ext(&evals_f, p)).collect();
            let gpu_multi = eval_base_at_ext_multi_gpu(&evals_u, &points).expect("gpu multi eval");
            assert_eq!(gpu_multi, cpu_multi, "multi-eval mismatch at nv={nv}");
        }
    }

    /// Lane C soundness gate: the RESIDENT multi-cast eval
    /// (`eval_base_at_ext_multi_resident`) must be BIT-EXACT with N×
    /// `sumcheck_ext::eval_base_at_ext` for EVERY point — the claim values the
    /// verifier checks must not depend on which handle (resident or one-shot)
    /// served the eval. Exercises (a) a STABLE tensor re-cast across several
    /// "casts"/steps: the SAME buffer must return identical values on its 1st
    /// (one-shot upload), 2nd (cache promotion) and 3rd+ (resident) sightings —
    /// so a master weight cast twice per step stays correct once resident; and
    /// (b) odd arities (odd `n` → `kc=n/2` rows/cols split), plus a distinct
    /// buffer interleaved to confirm the cache keys by content, not by call
    /// order. Runs on the box (`--features cuda_kernels`).
    #[test]
    fn cast_evals_resident_matches_cpu() {
        use crate::sumcheck_ext::eval_base_at_ext;
        let mut rng = test_rng();
        // Include odd arities (odd n exercises the kc=n/2 asymmetric split).
        for &nv in &[1usize, 2, 3, 5, 7, 8, 11] {
            let len = 1usize << nv;
            let evals_a: Vec<Goldilocks> = (0..len).map(|_| Goldilocks::rand(&mut rng)).collect();
            // A DISTINCT stable buffer of the same size, interleaved between the
            // sightings of `evals_a` to prove residency keys by content/identity
            // (not by call order): its evals must never leak into `evals_a`'s.
            let evals_b: Vec<Goldilocks> = (0..len).map(|_| Goldilocks::rand(&mut rng)).collect();
            // Two independent claim points (a cast's proj + fwd out-claims).
            let points: Vec<Vec<Goldilocks2>> = (0..2)
                .map(|_| (0..nv).map(|_| Goldilocks2::new(Goldilocks::rand(&mut rng), Goldilocks::rand(&mut rng))).collect())
                .collect();
            let want_a: Vec<Goldilocks2> = points.iter().map(|p| eval_base_at_ext(&evals_a, p)).collect();
            let want_b: Vec<Goldilocks2> = points.iter().map(|p| eval_base_at_ext(&evals_b, p)).collect();
            // Sighting sequence: a, b, a, a — a's 1st(one-shot)/2nd(promote)/3rd
            // (resident) all bit-exact, b independent, none contaminating a.
            for sighting in 0..3 {
                let got_a = eval_base_at_ext_multi_resident(&evals_a, &points).expect("resident eval a");
                assert_eq!(got_a, want_a, "resident eval a != CPU (nv={nv}, sighting {sighting})");
                if sighting == 0 {
                    let got_b = eval_base_at_ext_multi_resident(&evals_b, &points).expect("resident eval b");
                    assert_eq!(got_b, want_b, "resident eval b != CPU (nv={nv})");
                }
            }
        }
    }

    /// #20 head backward: the 1B unembedding-head `grad_nf = grad·W_unembᵀ`
    /// restriction is O(dm·V)=2^28 over the committed W_unemb — the bulk of
    /// `train.head`, and (pre-#20) a SERIAL map. Bench the three ways: old serial,
    /// CPU-parallel, GPU base×ext GEMV (`collapse_rows`), all asserted equal, plus
    /// the 2^17 sum-check CPU vs GPU. dm=2^11, V=2^17 (real Llama-3.2-1B head).
    /// cargo test --release --features cuda_kernels --lib head_backward_restrict_bench -- --ignored --nocapture --test-threads=1
    #[test]
    #[ignore]
    fn head_backward_restrict_bench() {
        use crate::sumcheck_ext::{prove_ext, restrict_base_by_ext};
        use crate::transcript::Transcript;
        use std::time::Instant;
        let mut rng = test_rng();
        let (dm, nv) = (1usize << 11, 1usize << 17); // W_unemb rows × vocab cols
        let w: Vec<Goldilocks> = (0..dm * nv).map(|i| Goldilocks::from((i as u64) * 2654435761 % 0xFFFF_FFFF)).collect();
        let eq_k: Vec<Goldilocks2> =
            (0..dm).map(|_| Goldilocks2::new(Goldilocks::rand(&mut rng), Goldilocks::rand(&mut rng))).collect();

        // Old serial map (the pre-#20 hot path).
        let t = Instant::now();
        let serial: Vec<Goldilocks2> = (0..nv)
            .map(|j| (0..dm).fold(Goldilocks2::zero(), |acc, k| acc + eq_k[k] * Goldilocks2::new(w[k * nv + j], Goldilocks::zero())))
            .collect();
        let serial_ms = t.elapsed().as_secs_f64() * 1e3;

        // CPU-parallel (the portable win: what a non-GPU box now gets).
        use rayon::prelude::*;
        let t = Instant::now();
        let cpu_par: Vec<Goldilocks2> = (0..nv)
            .into_par_iter()
            .map(|j| (0..dm).fold(Goldilocks2::zero(), |acc, k| acc + eq_k[k] * Goldilocks2::new(w[k * nv + j], Goldilocks::zero())))
            .collect();
        let cpu_par_ms = t.elapsed().as_secs_f64() * 1e3;
        assert_eq!(cpu_par, serial, "cpu-parallel restrict must match serial");

        // Dispatched restrict (GPU in this build).
        let t = Instant::now();
        let dispatched = restrict_base_by_ext(&w, &eq_k, dm, nv, true);
        let disp_ms = t.elapsed().as_secs_f64() * 1e3;
        assert_eq!(dispatched, serial, "restrict_base_by_ext must match the serial reference");

        // The 2^17 sum-check, CPU vs GPU (both bit-exact).
        let g = dispatched.clone();
        let f: Vec<Goldilocks2> = (0..nv).map(|_| Goldilocks2::new(Goldilocks::rand(&mut rng), Goldilocks::rand(&mut rng))).collect();
        let t = Instant::now();
        let (_s, _p, _pt, _a, _b) = prove_ext(&f, &g, &mut Transcript::new(b"h"));
        let sc_cpu_ms = t.elapsed().as_secs_f64() * 1e3;
        let t = Instant::now();
        let (_s2, _p2, _pt2, _a2, _b2) = prove_ext_gpu(&f, &g, &mut Transcript::new(b"h"));
        let sc_gpu_ms = t.elapsed().as_secs_f64() * 1e3;

        println!("head restrict 2^28: serial {serial_ms:.0} ms  CPU-par {cpu_par_ms:.0} ms  GPU {disp_ms:.1} ms  (par {:.1}x, gpu {:.1}x)", serial_ms / cpu_par_ms, serial_ms / disp_ms);
        println!("head sumcheck 2^17: CPU {sc_cpu_ms:.1} ms  GPU {sc_gpu_ms:.1} ms  ({:.1}x)", sc_cpu_ms / sc_gpu_ms);
    }

    /// #18 clean per-eval win: CPU `eval_base_at_ext` vs GPU (device-resident,
    /// two claim points — the cast's proj+fwd) at the real master sizes 2^24
    /// (MLP gate/up/down) and 2^28 (unembedding head). Warms the CUDA context
    /// first so the number is the steady-state per-eval cost, not first-call init.
    /// cargo test --release --features cuda_kernels --lib eval_base_at_ext_gpu_bench -- --ignored --nocapture --test-threads=1
    #[test]
    #[ignore]
    fn eval_base_at_ext_gpu_bench() {
        use crate::sumcheck_ext::eval_base_at_ext;
        use std::time::Instant;
        let mut rng = test_rng();
        // Warm the context (a small resident eval).
        let _ = eval_base_at_ext_multi_gpu(&[1u64, 2, 3, 4], &[vec![Goldilocks2::one(), Goldilocks2::one()]]);
        for &nv in &[24usize, 28] {
            let len = 1usize << nv;
            let evals_f: Vec<Goldilocks> = (0..len).map(|_| Goldilocks::rand(&mut rng)).collect();
            let evals_u: Vec<u64> = evals_f.iter().map(|&e| to_u64(e)).collect();
            let points: Vec<Vec<Goldilocks2>> = (0..2)
                .map(|_| (0..nv).map(|_| Goldilocks2::new(Goldilocks::rand(&mut rng), Goldilocks::rand(&mut rng))).collect())
                .collect();

            let t = Instant::now();
            let cpu: Vec<Goldilocks2> = points.iter().map(|p| eval_base_at_ext(&evals_f, p)).collect();
            let cpu_ms = t.elapsed().as_secs_f64() * 1e3;

            let t = Instant::now();
            let gpu = eval_base_at_ext_multi_gpu(&evals_u, &points).expect("gpu");
            let gpu_ms = t.elapsed().as_secs_f64() * 1e3;

            assert_eq!(gpu, cpu, "bench correctness (nv={nv})");
            println!("2^{nv} (2 claims): CPU {cpu_ms:.1} ms  GPU {gpu_ms:.1} ms  ({:.1}x)", cpu_ms / gpu_ms);
        }
    }

    /// Per-open row-combine speedup: resident-GPU restrict vs CPU eq-combine at a
    /// real 2^24 weight (m_rows=m_cols=2^12). This is `open.v` (measured ~34ms/
    /// layer on CPU). cargo test --release --features cuda_kernels --lib
    /// gl2_restrict_bench -- --ignored --nocapture
    #[test]
    #[ignore]
    fn gl2_restrict_bench() {
        use crate::goldilocks::Goldilocks2;
        use std::time::Instant;
        let mut rng = test_rng();
        let (rows, cols) = (1usize << 12, 1usize << 12); // 2^24 weight
        let m: Vec<u64> = (0..rows * cols).map(|_| to_u64(Goldilocks::rand(&mut rng))).collect();
        let eq: Vec<Goldilocks2> =
            (0..rows).map(|_| Goldilocks2::new(Goldilocks::rand(&mut rng), Goldilocks::rand(&mut rng))).collect();

        let handle = GpuMatrix::register(&m).expect("register");
        let _ = handle.restrict(&eq, rows, cols, true); // warm
        let iters = 20;
        let t = Instant::now();
        for _ in 0..iters {
            let _ = handle.restrict(&eq, rows, cols, true).unwrap();
        }
        let gpu_ms = t.elapsed().as_secs_f64() * 1e3 / iters as f64;

        // CPU reference: the open.v fold-reduce (parallel over rows).
        use rayon::prelude::*;
        let t = Instant::now();
        for _ in 0..iters {
            let _v: Vec<Goldilocks2> = (0..rows)
                .into_par_iter()
                .fold(
                    || vec![Goldilocks2::new(Goldilocks::from(0u64), Goldilocks::from(0u64)); cols],
                    |mut acc, r| {
                        let e = eq[r];
                        for c in 0..cols {
                            acc[c] += e * Goldilocks2::new(Goldilocks::from(m[r * cols + c]), Goldilocks::from(0u64));
                        }
                        acc
                    },
                )
                .reduce(
                    || vec![Goldilocks2::new(Goldilocks::from(0u64), Goldilocks::from(0u64)); cols],
                    |mut a, b| {
                        for (x, y) in a.iter_mut().zip(b) {
                            *x += y;
                        }
                        a
                    },
                );
        }
        let cpu_ms = t.elapsed().as_secs_f64() * 1e3 / iters as f64;
        eprintln!("open.v @2^24: GPU-resident {gpu_ms:.2} ms, CPU {cpu_ms:.2} ms, speedup {:.1}x", cpu_ms / gpu_ms);
    }

    /// The GPU sum-check must reproduce `sumcheck_ext::prove_ext` bit-for-bit:
    /// same round polys, same extension point, same final scalars, same sum. A
    /// wrong sum-check is a wrong proof, so this correctness gate precedes any
    /// timing claim.
    #[test]
    fn prove_ext_gpu_matches_cpu_bitexact() {
        use crate::goldilocks::Goldilocks2;
        use crate::transcript::Transcript;
        let mut rng = test_rng();
        for n in [1usize, 2, 6, 10, 14] {
            let len = 1usize << n;
            let f: Vec<Goldilocks2> =
                (0..len).map(|_| Goldilocks2::new(Goldilocks::rand(&mut rng), Goldilocks::rand(&mut rng))).collect();
            let g: Vec<Goldilocks2> =
                (0..len).map(|_| Goldilocks2::new(Goldilocks::rand(&mut rng), Goldilocks::rand(&mut rng))).collect();

            let mut tc = Transcript::new(b"sc-ext-gpu-vs-cpu");
            let (sum_c, proof_c, point_c, ff_c, gf_c) = crate::sumcheck_ext::prove_ext(&f, &g, &mut tc);

            let mut tg = Transcript::new(b"sc-ext-gpu-vs-cpu");
            let (sum_g, proof_g, point_g, ff_g, gf_g) = prove_ext_gpu(&f, &g, &mut tg);

            assert_eq!(sum_g, sum_c, "sum mismatch (n={n})");
            assert_eq!(point_g, point_c, "point mismatch (n={n})");
            assert_eq!(ff_g, ff_c, "f_final mismatch (n={n})");
            assert_eq!(gf_g, gf_c, "g_final mismatch (n={n})");
            assert_eq!(proof_g.round_polys.len(), proof_c.round_polys.len());
            for (i, (a, b)) in proof_g.round_polys.iter().zip(&proof_c.round_polys).enumerate() {
                assert_eq!(a, b, "round-poly {i} mismatch (n={n})");
            }
            // And it verifies under the CPU verifier (closes the FS loop).
            let mut tv = Transcript::new(b"sc-ext-gpu-vs-cpu");
            let (pt_v, expected) = crate::sumcheck_ext::verify_ext(sum_g, n, &proof_g, &mut tv).expect("verify");
            assert_eq!(pt_v, point_g);
            assert_eq!(expected, ff_g * gf_g, "final product check (n={n})");
        }
    }


    /// Dev-to-dev seam fix: `restrict_then_prove_ext_gpu` (restrict two resident
    /// matrices → run the Σf·g sum-check on the resident operands, no round-trip)
    /// must be BIT-IDENTICAL to the CPU `restrict_base_by_ext` + `prove_ext`, and
    /// verify under the CPU verifier. This is the soundness gate for the seam fix.
    #[test]
    fn restrict_then_prove_ext_gpu_matches_cpu() {
        use crate::goldilocks::Goldilocks2;
        use crate::sumcheck_ext::{prove_ext, restrict_base_by_ext, verify_ext};
        use crate::transcript::Transcript;
        let mut rng = test_rng();
        for &(rlog, clog) in &[(3usize, 4usize), (4, 6), (2, 10), (6, 8)] {
            let (rows, cols) = (1usize << rlog, 1usize << clog);
            let ma: Vec<u64> = (0..rows * cols).map(|_| to_u64(Goldilocks::rand(&mut rng))).collect();
            let mb: Vec<u64> = (0..rows * cols).map(|_| to_u64(Goldilocks::rand(&mut rng))).collect();
            let maf: Vec<Goldilocks> = ma.iter().map(|&u| Goldilocks::from(u)).collect();
            let mbf: Vec<Goldilocks> = mb.iter().map(|&u| Goldilocks::from(u)).collect();
            let eq_f: Vec<Goldilocks2> = (0..rows).map(|_| Goldilocks2::new(Goldilocks::rand(&mut rng), Goldilocks::rand(&mut rng))).collect();
            let eq_g: Vec<Goldilocks2> = (0..rows).map(|_| Goldilocks2::new(Goldilocks::rand(&mut rng), Goldilocks::rand(&mut rng))).collect();

            // CPU reference: restrict (collapse rows) → f,g of length cols, then Σ f·g.
            let f = restrict_base_by_ext(&maf, &eq_f, rows, cols, true);
            let g = restrict_base_by_ext(&mbf, &eq_g, rows, cols, true);
            let mut tc = Transcript::new(b"seam-dev-vs-cpu");
            let (sum_c, proof_c, point_c, ff_c, gf_c) = prove_ext(&f, &g, &mut tc);

            // Dev-to-dev GPU path.
            let ha = GpuMatrix::register(&ma).expect("register a");
            let hb = GpuMatrix::register(&mb).expect("register b");
            let mut tg = Transcript::new(b"seam-dev-vs-cpu");
            let (sum_g, proof_g, point_g, ff_g, gf_g) =
                restrict_then_prove_ext_gpu(&ha, &eq_f, rows, cols, true, &hb, &eq_g, rows, cols, true, &mut tg);

            assert_eq!(sum_g, sum_c, "sum mismatch ({rows}x{cols})");
            assert_eq!(point_g, point_c, "point mismatch");
            assert_eq!((ff_g, gf_g), (ff_c, gf_c), "finals mismatch");
            assert_eq!(proof_g.round_polys, proof_c.round_polys, "round-poly mismatch");
            let mut tv = Transcript::new(b"seam-dev-vs-cpu");
            let (_pt, expected) = verify_ext(sum_g, clog, &proof_g, &mut tv).expect("verify");
            assert_eq!(expected, ff_g * gf_g, "final product check");
        }
    }

    /// STAGE 2 gate (box): the fused resident restrict→batched-sum-check
    /// (`restrict2_batched_prove_ext_gpu`) must be BIT-IDENTICAL to the CPU
    /// `restrict_base_by_ext` (per operand) + `prove_batch_instances_ext` — the
    /// operands stay device-resident but the field result is unchanged. Covers m=1,
    /// odd m, and heterogeneous a_rows/b_cols at a shared contraction arity.
    ///
    /// It also pins the FIAT–SHAMIR contract: both paths start from the SAME BARE
    /// transcript (no caller-side prefix), so an equal point/round-polys/finals can
    /// only happen if the driver performs the claims-binding absorb (claimed sums
    /// BEFORE α) itself, exactly as `prove_batch_instances_ext` does — and the
    /// resulting proof is then handed to the production `verify_batch_instances_ext`
    /// on a bare transcript, which must ACCEPT. The `claimed_sums` fed to the driver
    /// are the honest Σ_x f_h·g_h over the restricted operands, i.e. in production
    /// the caller's incoming C-claim values.
    #[test]
    fn restrict2_batched_prove_ext_gpu_matches_cpu() {
        use crate::goldilocks::Goldilocks2;
        use crate::sumcheck_ext::{prove_batch_instances_ext, restrict_base_by_ext, verify_batch_instances_ext};
        use crate::transcript::Transcript;
        let mut rng = test_rng();
        for &(m, nk_log) in &[(1usize, 4usize), (3, 5), (5, 6), (8, 3)] {
            let n_k = 1usize << nk_log;
            // heterogeneous a_rows / b_cols per instance, shared contraction n_k.
            let bases: Vec<(Vec<Goldilocks>, Vec<Goldilocks>, usize, usize)> = (0..m)
                .map(|h| {
                    let a_rows = 1usize << (2 + (h % 3));
                    let b_cols = 1usize << (2 + ((h + 1) % 3));
                    let a: Vec<Goldilocks> = (0..a_rows * n_k).map(|_| Goldilocks::rand(&mut rng)).collect();
                    let b: Vec<Goldilocks> = (0..n_k * b_cols).map(|_| Goldilocks::rand(&mut rng)).collect();
                    (a, b, a_rows, b_cols)
                })
                .collect();
            let eq_rows: Vec<Vec<Goldilocks2>> = bases.iter().map(|(_, _, a_rows, _)| (0..*a_rows).map(|_| Goldilocks2::new(Goldilocks::rand(&mut rng), Goldilocks::rand(&mut rng))).collect()).collect();
            let eq_bcols: Vec<Vec<Goldilocks2>> = bases.iter().map(|(_, _, _, b_cols)| (0..*b_cols).map(|_| Goldilocks2::new(Goldilocks::rand(&mut rng), Goldilocks::rand(&mut rng))).collect()).collect();

            // CPU reference operands + batched sum-check.
            let fs: Vec<Vec<Goldilocks2>> = bases.iter().enumerate().map(|(h, (a, _, a_rows, _))| restrict_base_by_ext(a, &eq_rows[h], *a_rows, n_k, true)).collect();
            let gs: Vec<Vec<Goldilocks2>> = bases.iter().enumerate().map(|(h, (_, b, _, b_cols))| restrict_base_by_ext(b, &eq_bcols[h], n_k, *b_cols, false)).collect();
            let mut tc = Transcript::new(b"stage2-vs-cpu");
            let (point_c, proof_c) = prove_batch_instances_ext(&fs, &gs, &mut tc);

            // claimed sums = the per-instance INITIAL sum-check claim Σ_x f_h·g_h
            // over the restricted operands (NOT the final point-products). These are
            // what the driver must absorb BEFORE α, and what the verifier absorbs;
            // in production they arrive as the caller's incoming C-claim values.
            let sums: Vec<Goldilocks2> = (0..m)
                .map(|h| (0..n_k).fold(Goldilocks2::zero(), |s, x| s + fs[h][x] * gs[h][x]))
                .collect();

            // Fused resident GPU path, from a BARE transcript — same seed string as
            // the CPU path above, no prefix absorb on either side.
            let f_reqs: Vec<(&[Goldilocks], &[Goldilocks2], usize, usize, bool)> =
                bases.iter().enumerate().map(|(h, (a, _, a_rows, _))| (a.as_slice(), eq_rows[h].as_slice(), *a_rows, n_k, true)).collect();
            let g_reqs: Vec<(&[Goldilocks], &[Goldilocks2], usize, usize, bool)> =
                bases.iter().enumerate().map(|(h, (_, b, _, b_cols))| (b.as_slice(), eq_bcols[h].as_slice(), n_k, *b_cols, false)).collect();
            let mut tg = Transcript::new(b"stage2-vs-cpu");
            let (point_g, proof_g) =
                restrict2_batched_prove_ext_gpu(&f_reqs, &g_reqs, &sums, &mut tg).expect("fused resident path");

            assert_eq!(point_g, point_c, "point mismatch (m={m}, n_k={n_k})");
            assert_eq!(proof_g.round_polys, proof_c.round_polys, "round-poly mismatch");
            assert_eq!(proof_g.f_finals, proof_c.f_finals, "f_finals mismatch");
            assert_eq!(proof_g.g_finals, proof_c.g_finals, "g_finals mismatch");
            // The production verifier closes the FS loop on a bare transcript: this
            // only passes if the driver bound the claims before squeezing α.
            let mut tv = Transcript::new(b"stage2-vs-cpu");
            assert!(verify_batch_instances_ext(&sums, nk_log, &mut tv, &proof_g).is_some(), "verify");
            // A driver that had skipped the claims-binding absorb would land on a
            // different α; pin that the transcript STATE itself agrees end-to-end
            // (equal next-challenge ⇒ equal absorbed byte stream, so the seam is a
            // drop-in for downstream Fiat–Shamir too).
            assert_eq!(
                crate::goldilocks::challenge_goldilocks2(&mut tg),
                crate::goldilocks::challenge_goldilocks2(&mut tc),
                "post-proof transcript state must match the CPU path (m={m}, n_k={n_k})"
            );
        }
    }

    /// Box bench: dev-to-dev (resident restrict → resident sum-check) vs the SEAM
    /// path (restrict_gl2 → g to host → prove_ext_gpu re-uploads). Measures the
    /// transfer/round-trip the seam fix eliminates, across the reduction sizes the
    /// operand-build hits. Run: `--features cuda_kernels -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn restrict_then_prove_ext_gpu_bench() {
        use crate::goldilocks::Goldilocks2;
        use crate::transcript::Transcript;
        use std::time::Instant;
        let mut rng = test_rng();
        println!("\n  seam vs dev-to-dev (restrict→sum-check), rows=256:");
        println!("  {:>10} {:>14} {:>14} {:>9}", "cols", "seam(ms)", "dev2dev(ms)", "speedup");
        let rows = 256usize;
        for clog in [12usize, 16, 20, 22] {
            let cols = 1usize << clog;
            let ma: Vec<u64> = (0..rows * cols).map(|_| to_u64(Goldilocks::rand(&mut rng))).collect();
            let mb: Vec<u64> = (0..rows * cols).map(|_| to_u64(Goldilocks::rand(&mut rng))).collect();
            let eq_f: Vec<Goldilocks2> = (0..rows).map(|_| Goldilocks2::new(Goldilocks::rand(&mut rng), Goldilocks::rand(&mut rng))).collect();
            let eq_g: Vec<Goldilocks2> = (0..rows).map(|_| Goldilocks2::new(Goldilocks::rand(&mut rng), Goldilocks::rand(&mut rng))).collect();
            let ha = GpuMatrix::register(&ma).expect("register a");
            let hb = GpuMatrix::register(&mb).expect("register b");
            let iters = 5;
            // warmup
            let _ = restrict_then_prove_ext_gpu(&ha, &eq_f, rows, cols, true, &hb, &eq_g, rows, cols, true, &mut Transcript::new(b"w"));
            let t0 = Instant::now();
            for _ in 0..iters {
                // SEAM: resident-M restrict (g to HOST) then prove_ext_gpu re-uploads
                // it — isolates the g D→H+H→D round-trip the dev path removes (M is
                // resident in BOTH, so this is a fair seam-only comparison).
                let f = ha.restrict(&eq_f, rows, cols, true).expect("rf");
                let g = hb.restrict(&eq_g, rows, cols, true).expect("rg");
                let _ = prove_ext_gpu(&f, &g, &mut Transcript::new(b"s"));
            }
            let seam = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
            let t1 = Instant::now();
            for _ in 0..iters {
                let _ = restrict_then_prove_ext_gpu(&ha, &eq_f, rows, cols, true, &hb, &eq_g, rows, cols, true, &mut Transcript::new(b"d"));
            }
            let dev = t1.elapsed().as_secs_f64() * 1e3 / iters as f64;
            println!("  {cols:>10} {seam:>14.3} {dev:>14.3} {:>8.2}×", seam / dev);
        }
    }

    /// LANE A gate: the device-resident BATCHED-RLC sum-check
    /// (`prove_batch_instances_ext_gpu`, ONE round launch + ONE fold launch over
    /// all m instances resident contiguously) must equal the CPU oracle
    /// `prove_batch_instances_ext` bit-for-bit — the correctness gate for the #2
    /// attention/MLP batch offload. Same α-combined RLC round polys, same shared
    /// point, same per-instance finals, and it verifies under the CPU
    /// `verify_batch_instances_ext`. Covers m=1 (degenerate batch), odd m, even m,
    /// n=1 (single round) and n≥13 (the deep-round regime).
    #[test]
    fn prove_batch_instances_ext_gpu_matches_cpu_bitexact() {
        use crate::goldilocks::Goldilocks2;
        use crate::sumcheck_ext::{prove_batch_instances_ext, verify_batch_instances_ext};
        use crate::transcript::Transcript;
        let mut rng = test_rng();
        for &(m, n) in &[(1usize, 4usize), (3, 6), (8, 5), (5, 10), (16, 8), (1, 1), (7, 1), (5, 13), (2, 14)] {
            let len = 1usize << n;
            let fs: Vec<Vec<Goldilocks2>> = (0..m)
                .map(|_| (0..len).map(|_| Goldilocks2::new(Goldilocks::rand(&mut rng), Goldilocks::rand(&mut rng))).collect())
                .collect();
            let gs: Vec<Vec<Goldilocks2>> = (0..m)
                .map(|_| (0..len).map(|_| Goldilocks2::new(Goldilocks::rand(&mut rng), Goldilocks::rand(&mut rng))).collect())
                .collect();

            let mut tc = Transcript::new(b"batch-ext-gpu-vs-cpu");
            let (point_c, proof_c) = prove_batch_instances_ext(&fs, &gs, &mut tc);

            let mut tg = Transcript::new(b"batch-ext-gpu-vs-cpu");
            let (point_g, proof_g) = prove_batch_instances_ext_gpu(&fs, &gs, &mut tg);

            assert_eq!(point_g, point_c, "point mismatch (m={m}, n={n})");
            assert_eq!(proof_g.f_finals, proof_c.f_finals, "f_finals mismatch (m={m}, n={n})");
            assert_eq!(proof_g.g_finals, proof_c.g_finals, "g_finals mismatch (m={m}, n={n})");
            assert_eq!(proof_g.round_polys.len(), proof_c.round_polys.len());
            for (i, (a, b)) in proof_g.round_polys.iter().zip(&proof_c.round_polys).enumerate() {
                assert_eq!(a, b, "round-poly {i} mismatch (m={m}, n={n})");
            }
            // Verifies under the CPU batch verifier (closes the FS loop). The
            // claimed sums are the per-instance products Σ_x f_h·g_h.
            let claimed: Vec<Goldilocks2> = (0..m)
                .map(|h| (0..len).fold(Goldilocks2::zero(), |s, x| s + fs[h][x] * gs[h][x]))
                .collect();
            let mut tv = Transcript::new(b"batch-ext-gpu-vs-cpu");
            let (pt_v, ff, gf) =
                verify_batch_instances_ext(&claimed, n, &mut tv, &proof_g).expect("batch verify");
            assert_eq!(pt_v, point_g, "verify point (m={m}, n={n})");
            assert_eq!(ff, proof_g.f_finals);
            assert_eq!(gf, proof_g.g_finals);
        }
    }

    /// Per-layer prover win: GPU on-device sum-check vs CPU `prove_ext` at a
    /// matmul-scale ext reduction (2^n GF(p²) product). cargo test --release
    /// --features cuda_kernels --lib prove_ext_gpu_bench -- --ignored --nocapture
    #[test]
    #[ignore]
    fn prove_ext_gpu_bench() {
        use crate::goldilocks::Goldilocks2;
        use crate::transcript::Transcript;
        use std::time::Instant;
        let mut rng = test_rng();
        for n in [11usize, 13, 15, 18, 20, 22] {
            let len = 1usize << n;
            let f: Vec<Goldilocks2> =
                (0..len).map(|_| Goldilocks2::new(Goldilocks::rand(&mut rng), Goldilocks::rand(&mut rng))).collect();
            let g: Vec<Goldilocks2> =
                (0..len).map(|_| Goldilocks2::new(Goldilocks::rand(&mut rng), Goldilocks::rand(&mut rng))).collect();
            // warm
            let mut tw = Transcript::new(b"bench");
            let _ = prove_ext_gpu(&f, &g, &mut tw);
            let iters = 10;
            let t = Instant::now();
            for _ in 0..iters {
                let mut tg = Transcript::new(b"bench");
                let _ = prove_ext_gpu(&f, &g, &mut tg);
            }
            let gpu_ms = t.elapsed().as_secs_f64() * 1e3 / iters as f64;
            let t = Instant::now();
            for _ in 0..iters {
                let mut tc = Transcript::new(b"bench");
                let _ = crate::sumcheck_ext::prove_ext(&f, &g, &mut tc);
            }
            let cpu_ms = t.elapsed().as_secs_f64() * 1e3 / iters as f64;
            eprintln!("prove_ext @2^{n}: GPU {gpu_ms:.2} ms, CPU {cpu_ms:.2} ms, speedup {:.1}x", cpu_ms / gpu_ms);
        }
    }

    /// #2 attention/MLP batch: GPU batched sum-check vs CPU
    /// `prove_batch_instances_ext` at realistic (m instances × 2^n) shapes — the
    /// faithful-GQA attention batches m per-head/per-group instances that are each
    /// below the single-sum-check 2^13 crossover, so this measures whether routing
    /// the aggregate onto the GPU (per-instance contexts, host RLC) beats the
    /// 8–16 vCPU CPU path that dominates `train.attn`. cargo test --release
    /// --features cuda_kernels --lib prove_batch_ext_gpu_bench -- --ignored --nocapture
    #[test]
    #[ignore]
    fn prove_batch_ext_gpu_bench() {
        use crate::goldilocks::Goldilocks2;
        use crate::transcript::Transcript;
        use std::time::Instant;
        let mut rng = test_rng();
        // (m instances, per-instance n_vars): GQA-ish head/group counts × contraction sizes.
        for &(m, n) in &[(8usize, 11usize), (32, 11), (8, 13), (32, 6), (4, 15)] {
            let len = 1usize << n;
            let fs: Vec<Vec<Goldilocks2>> = (0..m)
                .map(|_| (0..len).map(|_| Goldilocks2::new(Goldilocks::rand(&mut rng), Goldilocks::rand(&mut rng))).collect())
                .collect();
            let gs: Vec<Vec<Goldilocks2>> = (0..m)
                .map(|_| (0..len).map(|_| Goldilocks2::new(Goldilocks::rand(&mut rng), Goldilocks::rand(&mut rng))).collect())
                .collect();
            let mut tw = Transcript::new(b"bench");
            let _ = prove_batch_instances_ext_gpu(&fs, &gs, &mut tw);
            let iters = 10;
            let t = Instant::now();
            for _ in 0..iters {
                let mut tg = Transcript::new(b"bench");
                let _ = prove_batch_instances_ext_gpu(&fs, &gs, &mut tg);
            }
            let gpu_ms = t.elapsed().as_secs_f64() * 1e3 / iters as f64;
            let t = Instant::now();
            for _ in 0..iters {
                let mut tc = Transcript::new(b"bench");
                let _ = crate::sumcheck_ext::prove_batch_instances_ext(&fs, &gs, &mut tc);
            }
            let cpu_ms = t.elapsed().as_secs_f64() * 1e3 / iters as f64;
            eprintln!(
                "batch @{m}×2^{n} (agg 2^{:.1}): GPU {gpu_ms:.2} ms, CPU {cpu_ms:.2} ms, speedup {:.1}x",
                ((m * len) as f64).log2(),
                cpu_ms / gpu_ms
            );
        }
    }

    /// The GPU NTT must equal `Radix2EvaluationDomain::fft` bit-for-bit, per row.
    #[test]
    fn ntt_matches_arkworks_bitexact() {
        let mut rng = test_rng();
        for (rows_log, n_log) in [(1usize, 3usize), (3, 6), (2, 10), (4, 13)] {
            let (m_rows, n) = (1usize << rows_log, 1usize << n_log);
            let domain = Radix2EvaluationDomain::<Goldilocks>::new(n).unwrap();
            let coeffs: Vec<Goldilocks> = (0..m_rows * n).map(|_| Goldilocks::rand(&mut rng)).collect();
            let mut data: Vec<u64> = coeffs.iter().map(|&f| to_u64(f)).collect();
            ntt_batch_u64(&mut data, m_rows, n).expect("gpu ntt");
            for r in 0..m_rows {
                let want = domain.fft(&coeffs[r * n..(r + 1) * n]);
                for j in 0..n {
                    assert_eq!(data[r * n + j], to_u64(want[j]), "mismatch row {r} idx {j} (n={n})");
                }
            }
        }
    }

    /// Stage 4 box gate: the single-launch multi-message SHA-256
    /// (`sha256_batched_digests`, plain and pooled) must equal the CPU reference
    /// (`resident::spine::reveal::batched_digests_cpu`) byte-for-byte over a batched
    /// reveal layout — tiny single-chunk casts (the ~6617-launch reality) plus
    /// casts at and across the adaptive-chunking boundaries plus an empty cast. The
    /// CPU reference is itself gated bit-identical to the per-cast chunk tree by
    /// `resident::spine::reveal::tests::batched_reveal_digests_match_per_cast_bit_exact`,
    /// so passing here means the device path preserves the Fiat-Shamir transcript.
    /// UNVERIFIED on the laptop (no nvcc); runs on the GPU box under `cuda_kernels`.
    #[test]
    fn sha256_batched_matches_cpu_bit_exact() {
        use crate::cast::{reveal_record_len, serialize_reveal, REVEAL_CHUNK_MAX, REVEAL_CHUNK_MIN};
        use crate::fp8::Fp8;
        use crate::resident::spine::reveal::{batched_digests_cpu, build_batched_layout, RevealSpan};

        let make = |n_records: usize, seed: u64| -> Vec<u8> {
            let mut state = seed ^ 0x9e37_79b9_7f4a_7c15;
            let revealed: Vec<(bool, u64, Fp8)> = (0..n_records)
                .map(|_| {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    (
                        (state >> 63) & 1 == 1,
                        state.rotate_left(17) ^ 0xdead_beef_cafe_f00d,
                        Fp8 {
                            sign: (state >> 24) & 1 == 1,
                            exp: ((state >> 25) & 0xf) as u8,
                            mantissa: ((state >> 29) & 0x7) as u8,
                        },
                    )
                })
                .collect();
            serialize_reveal(&revealed)
        };

        // Boundary probes for the ADAPTIVE granularity: around the
        // `REVEAL_CHUNK_MIN` floor (where a cast first splits into two chunks)
        // and around the old fixed `REVEAL_CHUNK_MAX` ceiling.
        let sizes: [usize; 10] = [
            0,
            1,
            100,
            REVEAL_CHUNK_MIN - 1,
            REVEAL_CHUNK_MIN,
            REVEAL_CHUNK_MIN + 1,
            REVEAL_CHUNK_MAX - 1,
            REVEAL_CHUNK_MAX,
            REVEAL_CHUNK_MAX + 1,
            2 * REVEAL_CHUNK_MAX + 123,
        ];
        let flats: Vec<Vec<u8>> = sizes.iter().enumerate().map(|(i, &n)| make(n, i as u64 * 0x1234567)).collect();
        let casts: Vec<RevealSpan> =
            sizes.iter().zip(&flats).map(|(&n, f)| RevealSpan { flat: f, n_records: n }).collect();
        let _ = reveal_record_len::<Fp8>(); // documents the record layout the flats use

        let layout = build_batched_layout(&casts);
        let want = batched_digests_cpu(&layout);

        for pooled in [false, true] {
            let got = sha256_batched_digests(&layout.concat, &layout.offsets, &layout.lens, pooled)
                .expect("device batched sha256");
            assert_eq!(got, want, "device batched SHA-256 (pooled={pooled}) must match the CPU reference");
        }
    }

    /// GPU-residency Stage 1 gate (BOX-ONLY): the fused on-device
    /// GEMM+recombine must reproduce the whole-GEMM field oracle bit-for-bit.
    /// The recombined resident Goldilocks tensor (downloaded) must equal
    /// `matmul_field(a,b)` for the same operands — `matmul_field` is exactly
    /// what the CPU `ozaki_int8_gemm` recombine reproduces on the small-integer
    /// grid, so this validates the device recombine end-to-end (decompose →
    /// int8 tensor-core GEMM → device recombine) against the CPU reference the
    /// prover trusts. Exercises both the fp8-sized 1-limb case and multi-limb
    /// recombination (the Σ over l_a·l_b planes), plus the dyadic unscale.
    #[cfg(feature = "cuda_kernels")]
    #[test]
    fn ozaki_gemm_recombine_gpu_matches_matmul_field() {
        use crate::goldilocks::Goldilocks;
        use crate::matmul::{matmul_field, Matrix};
        use ark_std::rand::Rng;

        // Balanced base-256 helpers (mirror ozaki_int8's private decomposition).
        fn limb_count(max_abs: u64) -> usize {
            if max_abs == 0 {
                return 1;
            }
            let (mut l, mut cap) = (1usize, 128u128);
            while (max_abs as u128) > cap - 1 {
                l += 1;
                cap = cap.saturating_mul(256);
            }
            l
        }
        fn nth_limb(mut x: i64, i: usize) -> i8 {
            for _ in 0..i {
                let mut d = x.rem_euclid(256);
                if d >= 128 {
                    d -= 256;
                }
                x = (x - d) / 256;
            }
            let mut d = x.rem_euclid(256);
            if d >= 128 {
                d -= 256;
            }
            d as i8
        }

        let mut rng = test_rng();
        // (row-vars, k-vars, col-vars, bound, s_a, s_b): first is fp8-sized (1 limb
        // each), second forces multi-limb operands (exercises the plane Σ + unscale).
        for &(mrv, krv, nrv, bound, s_a, s_b) in
            &[(5usize, 6usize, 5usize, 127i64, 9u32, 9u32), (4, 5, 4, 1_000_000i64, 5, 7)]
        {
            let (m, k, n) = (1usize << mrv, 1usize << krv, 1usize << nrv);

            // Build a small-int matrix on the 2^-s grid; return the field matrix +
            // the raw integer array (for the limb decomposition).
            let mut build = |rows_vars: usize, cols_vars: usize, s: u32| {
                let (rows, cols) = (1usize << rows_vars, 1usize << cols_vars);
                let scale = crate::wide::pow2::<Goldilocks>(-(s as i32));
                let mut ints = Vec::with_capacity(rows * cols);
                let evals: Vec<Goldilocks> = (0..rows * cols)
                    .map(|_| {
                        let v: i64 = rng.gen_range(-bound..=bound);
                        ints.push(v);
                        let f = if v >= 0 {
                            Goldilocks::from(v as u64)
                        } else {
                            -Goldilocks::from((-v) as u64)
                        };
                        f * scale
                    })
                    .collect();
                (Matrix::new(evals, rows_vars, cols_vars), ints)
            };
            let (a, a_int) = build(mrv, krv, s_a);
            let (b, b_int) = build(krv, nrv, s_b);

            let a_max = a_int.iter().map(|v| v.unsigned_abs()).max().unwrap();
            let b_max = b_int.iter().map(|v| v.unsigned_abs()).max().unwrap();
            let l_a = limb_count(a_max);
            let l_b = limb_count(b_max);

            // Plane-major int8 limb planes (row-major within a plane).
            let mut a_planes = vec![0i8; l_a * a_int.len()];
            for i in 0..l_a {
                for (idx, &x) in a_int.iter().enumerate() {
                    a_planes[i * a_int.len() + idx] = nth_limb(x, i);
                }
            }
            let mut b_planes = vec![0i8; l_b * b_int.len()];
            for j in 0..l_b {
                for (idx, &x) in b_int.iter().enumerate() {
                    b_planes[j * b_int.len() + idx] = nth_limb(x, j);
                }
            }
            let shifts: Vec<i32> = (0..l_a)
                .flat_map(|i| (0..l_b).map(move |j| 8 * (i + j) as i32))
                .collect();
            let unscale_exp = -((s_a + s_b) as i32);

            let resident =
                ozaki_gemm_recombine_gpu(&a_planes, l_a, &b_planes, l_b, m, k, n, &shifts, unscale_exp)
                    .expect("gpu ozaki gemm+recombine");
            let got = resident.download_u64().expect("download recombined tensor");

            // Oracle: the whole-GEMM field product (what ozaki_int8_gemm reproduces).
            let want: Vec<u64> = matmul_field(&a, &b).evals.iter().map(|&f| to_u64(f)).collect();
            assert_eq!(got.len(), m * n);
            assert_eq!(
                got, want,
                "device recombine != matmul_field oracle (m={m} k={k} n={n} l_a={l_a} l_b={l_b})"
            );
        }
    }

    // ── Box-side gates for the non-GEMM integer witness kernels ────────────
    // Run on the CUDA box (`--features cuda_kernels`); cheap. Each pins the
    // device kernel byte-for-byte to the CPU oracle. The DEFAULT-build kernel-
    // model gates (in wide_exp.rs / wide.rs / rope.rs) already pin the kernel-
    // SHAPED computation; these close the loop through the real .cu on hardware.

    #[cfg(feature = "cuda_kernels")]
    #[test]
    fn wide_exp_fixed_gpu_matches_cpu() {
        use crate::wide_exp::{WideExpConfig, WideExpTables};
        use ark_bn254::Fr;
        let cfg = WideExpConfig { digit_bits: 8, num_digits: 4, frac_bits: 16, out_frac_bits: 40 };
        let tables = WideExpTables::<Fr>::new(cfg);
        let table_size = 1usize << cfg.digit_bits;
        let num_digits = cfg.num_digits as usize;
        let mut tables_flat = Vec::with_capacity(num_digits * table_size);
        for j in 0..num_digits {
            tables_flat.extend_from_slice(&tables.int_tables[j]);
        }
        let max_d = (table_size - 1) as u64;
        let mut rows: Vec<Vec<u64>> = vec![vec![0u64; num_digits], vec![max_d; num_digits]];
        for step in 0..64u64 {
            rows.push((0..num_digits).map(|j| (step * 37 + j as u64 * 11) % table_size as u64).collect());
        }
        let n_rows = rows.len();
        let digits_flat: Vec<u64> = rows.iter().flatten().copied().collect();
        let oracle: Vec<u64> = rows.iter().map(|r| tables.exp_fixed_from_digits(r)).collect();
        let got = wide_exp_fixed_gpu(&tables_flat, table_size, num_digits, &digits_flat, n_rows, cfg.out_frac_bits)
            .expect("gpu wide exp");
        assert_eq!(got, oracle, "device wide-exp recombine must equal exp_fixed_from_digits");
    }

    #[cfg(feature = "cuda_kernels")]
    #[test]
    fn wide_decompose_gpu_matches_cpu() {
        use crate::wide::{decompose_digits, recompose_digits};
        for &(total_bits, digit_bits) in &[(32usize, 8usize), (64, 8), (64, 16)] {
            let num_digits = total_bits / digit_bits;
            // Magnitudes MUST be < 2^total_bits (decompose_digits asserts this);
            // mask each candidate to the declared width so the 32-bit case is
            // exercised in-range (0, the all-ones-in-range value, and a spread).
            let range_mask = if total_bits >= 64 { u64::MAX } else { (1u64 << total_bits) - 1 };
            let mut mags: Vec<u64> = vec![0, 1, u64::MAX & range_mask];
            for s in 0..61u64 {
                mags.push(s.wrapping_mul(0x9E37_79B9_7F4A_7C15) & range_mask);
            }
            let oracle_flat: Vec<u64> =
                mags.iter().flat_map(|&m| decompose_digits(m, total_bits, digit_bits)).collect();
            let got = decompose_digits_gpu(&mags, total_bits, digit_bits).expect("gpu decompose");
            assert_eq!(got, oracle_flat, "device decompose (total={total_bits}, dig={digit_bits})");
            let recomposed = recompose_digits_gpu(&got, num_digits, digit_bits).expect("gpu recompose");
            let oracle_rec: Vec<u64> = mags
                .iter()
                .map(|&m| recompose_digits(&decompose_digits(m, total_bits, digit_bits), digit_bits))
                .collect();
            assert_eq!(recomposed, oracle_rec, "device recompose");
        }
    }

    #[cfg(feature = "cuda_kernels")]
    #[test]
    fn rope_apply_gpu_matches_cpu() {
        use crate::fp8::Fp8;
        use crate::goldilocks::Goldilocks;
        use crate::matmul::Matrix;
        use crate::rope::{rope_apply, RopeConfig};
        use ark_ff::PrimeField;
        let to_can = |f: Goldilocks| -> u64 { f.into_bigint().0[0] };
        for cfg in [RopeConfig::llama(3, 2, 0), RopeConfig::llama_bf16(2, 3, 7)] {
            let rows = 1usize << cfg.n_seq_vars;
            let cols = 1usize << cfg.n_dim_vars;
            let mut rng = test_rng();
            let x_evals: Vec<Goldilocks> = (0..rows * cols)
                .map(|_| Fp8::quantize((f64::rand(&mut rng) - 0.5) * 4.0).to_field::<Goldilocks>())
                .collect();
            let x = Matrix::new(x_evals.clone(), cfg.n_seq_vars, cfg.n_dim_vars);
            let y_oracle = rope_apply(&cfg, &x);
            let (c, s) = cfg.tables::<Goldilocks>();
            let cu: Vec<u64> = c.evals.iter().map(|&f| to_can(f)).collect();
            let su: Vec<u64> = s.evals.iter().map(|&f| to_can(f)).collect();
            let xu: Vec<u64> = x_evals.iter().map(|&f| to_can(f)).collect();
            let got = rope_apply_gpu(&cu, &su, &xu, rows, cols).expect("gpu rope apply");
            let want: Vec<u64> = y_oracle.evals.iter().map(|&f| to_can(f)).collect();
            assert_eq!(got, want, "device RoPE apply must equal rope_apply");
        }
    }

    // ── Box gates for attention's non-spine non-GEMM witness ops ────────────
    // Run on the CUDA box (`--features cuda_kernels`); each pins the real .cu
    // byte-for-byte to the CPU oracle. The DEFAULT-build kernel-model gates (in
    // resident/attn/ops.rs) already pin the kernel-SHAPED computation; these close
    // the loop through cuda/resident_attn_ops.cu on hardware.

    #[cfg(feature = "cuda_kernels")]
    #[test]
    fn gl_affine_gpu_matches_cpu() {
        use crate::resident::attn::ops::gl_affine_model;
        use crate::wide::{fixed_point_to_field, pow2};
        let s = 16usize;
        for half in [1u32, 3, 6] {
            let c = pow2::<Goldilocks>(-(half as i32));
            let mut scores = Vec::with_capacity(s * s);
            let mut mask = Vec::with_capacity(s * s);
            for i in 0..s {
                for j in 0..s {
                    let raw = (i as i64 * 37 - j as i64 * 91 + 5) * 1024;
                    scores.push(if raw >= 0 {
                        fixed_point_to_field::<Goldilocks>(false, raw as u64, 16)
                    } else {
                        fixed_point_to_field::<Goldilocks>(true, (-raw) as u64, 16)
                    });
                    mask.push(if j <= i {
                        Goldilocks::from(0u64)
                    } else {
                        -fixed_point_to_field::<Goldilocks>(false, 1u64 << 40, 0)
                    });
                }
            }
            let oracle = gl_affine_model(&scores, c, &mask);
            let xu: Vec<u64> = scores.iter().map(|&f| to_u64(f)).collect();
            let mu: Vec<u64> = mask.iter().map(|&f| to_u64(f)).collect();
            let got = gl_affine_gpu(&xu, to_u64(c), &mu).expect("gpu affine");
            let want: Vec<u64> = oracle.iter().map(|&f| to_u64(f)).collect();
            assert_eq!(got, want, "device √d affine must equal scores·2^-½ + mask");
        }
    }

    #[cfg(feature = "cuda_kernels")]
    #[test]
    fn softmax_rowsum_gpu_matches_cpu() {
        use crate::resident::attn::ops::rowsum_u128_model;
        let (rows, cols) = (9usize, 13usize);
        let mut exp = vec![0u64; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                exp[r * cols + c] = match (r + c) % 4 {
                    0 => 1u64 << 40,
                    1 => 0,
                    2 => ((r * 131 + c * 17) as u64) << 20,
                    _ => (r as u64 + 1) * 999_983,
                };
            }
        }
        let oracle = rowsum_u128_model(&exp, rows, cols);
        let got = softmax_rowsum_gpu(&exp, rows, cols).expect("gpu rowsum");
        assert_eq!(got, oracle, "device rowsum must equal Σexp (u128)");
    }

    #[cfg(feature = "cuda_kernels")]
    #[test]
    fn softmax_requant_gpu_matches_cpu() {
        use crate::resident::attn::ops::requant_round_div_model;
        let (rows, cols) = (7usize, 6usize);
        let up = 5u32;
        let d_int: Vec<u128> = (0..rows).map(|r| (r as u128 + 1) * 1_000_003 + 7).collect();
        let numerator_int: Vec<i128> = (0..rows * cols)
            .map(|i| (i as i128 * 2_500_037 - 3_000_000_000) * (if i % 3 == 0 { -1 } else { 1 }))
            .collect();
        let oracle = requant_round_div_model(&numerator_int, &d_int, up, rows, cols);
        let got = softmax_requant_gpu(&numerator_int, &d_int, up, rows, cols).expect("gpu requant");
        assert_eq!(got, oracle, "device requant round_div witness must match the CPU prover");
    }

    #[cfg(feature = "cuda_kernels")]
    #[test]
    fn gl_rowdot_gpu_matches_cpu() {
        use crate::resident::attn::ops::gl_rowdot_model;
        use ark_ff::UniformRand;
        let mut rng = test_rng();
        let (rows, cols) = (11usize, 8usize);
        let p: Vec<Goldilocks> = (0..rows * cols).map(|_| Goldilocks::rand(&mut rng)).collect();
        let gp: Vec<Goldilocks> = (0..rows * cols).map(|_| Goldilocks::rand(&mut rng)).collect();
        let oracle = gl_rowdot_model(&p, &gp, rows, cols);
        let pu: Vec<u64> = p.iter().map(|&f| to_u64(f)).collect();
        let gu: Vec<u64> = gp.iter().map(|&f| to_u64(f)).collect();
        let got = gl_rowdot_gpu(&pu, &gu, rows, cols).expect("gpu rowdot");
        let want: Vec<u64> = oracle.iter().map(|&f| to_u64(f)).collect();
        assert_eq!(got, want, "device dsoftmax rowdot must equal per-row ⟨p,grad_p⟩");
    }
}

// ---------------------------------------------------------------------------
// Full-GPU-resident prover — Stage-3 device half (`gpu_pipeline` flip helpers).
//
// APPEND-ONLY. These three functions are the real device path for the resident
// ops that `src/gpu_pipeline.rs` previously modeled with a host mirror: an ext
// operand kept RESIDENT (a `GpuMatrix`), a device-output single restrict, and a
// sum-check that consumes two resident ext operands in place. Each reuses the
// existing, box-validated kernels (`zkml_gl2_restrict_dev2`, `zkml_gl2_register`,
// `zkml_gl2_sc_init_dev` + the shared `sc_run_from_ctx` loop) so the value is
// bit-identical to the CPU mirror (the gpu_pipeline gate anchors this); the ONLY
// difference is that the O(2ⁿ) operand never crosses the bus between ops.
// ---------------------------------------------------------------------------

/// Register a GF(p²) ext buffer DEVICE-RESIDENT: the `n` elements are laid out as
/// `2·n` interleaved u64 (c0,c1) — exactly the layout `zkml_gl2_sc_init_dev` and
/// the `zkml_gl2_restrict_dev2` output use. Returns a [`GpuMatrix`] of len `2·n`
/// (its `Drop` frees the allocation). The Stage-3 device backing for
/// `GpuPipeline::upload_ext`. `None` on any CUDA error (caller keeps the mirror).
pub fn register_ext(v: &[Goldilocks2]) -> Option<GpuMatrix> {
    let flat: Vec<u64> = v.iter().flat_map(|e| [to_u64(e.c0), to_u64(e.c1)]).collect();
    GpuMatrix::register(&flat)
}

/// Single restrict of a DEVICE-RESIDENT base matrix `m` (viewed `rows × cols`
/// row-major) by the SMALL ext eq-vector, leaving the GF(p²) ext operand RESIDENT
/// on the device — returned as a [`GpuMatrix`] holding `2·n_out` interleaved u64
/// (c0,c1). Only `eq` crosses H→D; the result never comes back, so the next
/// resident op (`sumcheck_resident_dev`) consumes it in place. Same base×ext GEMV
/// kernel (`zkml_gl2_restrict_dev2`) as `GpuMatrix::restrict` /
/// `restrict_base_by_ext`, hence bit-identical values; the only difference is the
/// output stays on the GPU. The Stage-3 device path for `GpuPipeline::restrict`.
/// `None` on any CUDA error so the caller falls back to the CPU mirror.
pub fn restrict_resident_dev_single(
    m: &GpuMatrix,
    eq: &[Goldilocks2],
    rows: usize,
    cols: usize,
    collapse_rows: bool,
) -> Option<GpuMatrix> {
    assert_eq!(rows * cols, m.len, "restrict shape must match the resident buffer");
    let (n_eq, n_out) = if collapse_rows { (rows, cols) } else { (cols, rows) };
    assert_eq!(eq.len(), n_eq, "eq length must match the collapsed axis");
    let eq_flat: Vec<u64> = eq.iter().flat_map(|e| [to_u64(e.c0), to_u64(e.c1)]).collect();
    let d_out = unsafe {
        zkml_gl2_restrict_dev2(m.ptr as *const u64, eq_flat.as_ptr(), rows, cols, collapse_rows as i32)
    };
    if d_out.is_null() {
        None
    } else {
        // Ext operand: n_out GF(p²) elements = 2·n_out u64 on the device.
        Some(GpuMatrix::from_device(d_out as usize, n_out * 2))
    }
}

/// Product sum-check `Σ_x f(x)·g(x)` over two DEVICE-RESIDENT ext operands `d_f`,
/// `d_g` (each `out_len` GF(p²) elements = `2·out_len` u64), run entirely on the
/// resident buffers: the O(2ⁿ) operands are folded IN PLACE across rounds and
/// never cross the bus — only the transcript scalars do (3 GF(p²) out / 1 in per
/// round, via the shared `sc_run_from_ctx` loop). Bit-identical to `prove_ext` /
/// `prove_ext_gpu` on the same operands (same round-poly + Fiat–Shamir binding),
/// so the ordinary verifier accepts unchanged. The Stage-3 device path for
/// `GpuPipeline::sumcheck_resident`. Does NOT free `d_f`/`d_g` — their `GpuMatrix`
/// owners do, and `sc_init_dev` copies them into its own context.
pub fn sumcheck_resident_dev(
    d_f: &GpuMatrix,
    d_g: &GpuMatrix,
    out_len: usize,
    transcript: &mut crate::transcript::Transcript,
) -> (Goldilocks2, crate::sumcheck_ext::SumcheckExtProof, Vec<Goldilocks2>, Goldilocks2, Goldilocks2) {
    let ctx = unsafe { zkml_gl2_sc_init_dev(d_f.ptr as *const u64, d_g.ptr as *const u64, out_len) };
    assert!(!ctx.is_null(), "resident sc_init_dev failed");
    sc_run_from_ctx(ctx, out_len, transcript)
}

/// The DEGREE-3 twin of [`sumcheck_resident_dev`]: `Σ_x f(x)·g(x)·h(x)` over
/// THREE device-resident ext operands (`n_elems` GF(p²) each = `2·n_elems` u64),
/// folded IN PLACE across rounds. Only the transcript crosses the bus — 4 GF(p²)
/// round-poly evals out (`X = 0,1,2,3`), one GF(p²) challenge in, per round.
///
/// This is the device path for [`crate::gpu_pipeline::GpuPipeline::sumcheck3_resident`],
/// i.e. for `resident::reduce::hadamard_reduce` (`eq · a · b`). It was the LAST
/// resident op with no device path, which is why the crypto-side ext ops could
/// not drop their CPU-mirror oracle: they feed this one.
///
/// BIT-IDENTICAL to `sumcheck_ext::prove3_ext` on the same operands — same
/// round-poly convention (the multilinear pair extended to `X = 2,3` by repeated
/// addition of the difference), same 8-limb absorb, same fold — so the ordinary
/// `verify3_ext` accepts the returned proof unchanged. The pre-hardware anchor is
/// [`crate::gpu_ref_models::sumcheck3_resident_model`] (an independent replica of
/// this exact loop, pinned against `prove3_ext` on every build, no GPU needed);
/// the hardware gate is `sumcheck3_resident_dev_matches_cpu`.
///
/// `None` — so the caller keeps the host `prove3_ext` — ONLY on a device-init
/// failure, which happens BEFORE the transcript is touched. Once the round loop
/// has absorbed a round poly the transcript cannot be un-advanced, so a later
/// CUDA error panics rather than silently handing back a proof built on a
/// polluted transcript. Does NOT free `d_f`/`d_g`/`d_h` (their `GpuMatrix` owners
/// do; `sc3_init_dev` copies them into its own context).
#[allow(clippy::type_complexity)]
pub fn sumcheck3_resident_dev(
    d_f: &GpuMatrix,
    d_g: &GpuMatrix,
    d_h: &GpuMatrix,
    n_elems: usize,
    transcript: &mut crate::transcript::Transcript,
) -> Option<(
    Goldilocks2,
    crate::sumcheck_ext::Sumcheck3ExtProof,
    Vec<Goldilocks2>,
    Goldilocks2,
    Goldilocks2,
    Goldilocks2,
)> {
    use crate::goldilocks::challenge_goldilocks2;
    use crate::sumcheck_ext::Sumcheck3ExtProof;
    assert_eq!(d_f.len, n_elems * 2, "sumcheck3_resident_dev: f is not 2·n_elems u64");
    assert_eq!(d_g.len, n_elems * 2, "sumcheck3_resident_dev: g is not 2·n_elems u64");
    assert_eq!(d_h.len, n_elems * 2, "sumcheck3_resident_dev: h is not 2·n_elems u64");
    let n = n_elems.trailing_zeros() as usize;
    assert_eq!(1usize << n, n_elems, "power-of-two length");
    let ctx = unsafe {
        zkml_gl2_sc3_init_dev(
            d_f.ptr as *const u64,
            d_g.ptr as *const u64,
            d_h.ptr as *const u64,
            n_elems,
        )
    };
    if ctx.is_null() {
        // Nothing absorbed yet — the caller can still run the host prover.
        return None;
    }
    let mk = |c0: u64, c1: u64| Goldilocks2::new(Goldilocks::from(c0), Goldilocks::from(c1));
    let mut round_polys = Vec::with_capacity(n);
    let mut point = Vec::with_capacity(n);
    let mut claimed_sum = Goldilocks2::new(Goldilocks::from(0u64), Goldilocks::from(0u64));
    for round in 0..n {
        let half = n_elems >> (round + 1);
        let mut out8 = [0u64; 8];
        let rc = unsafe { zkml_gl2_sc3_round(ctx, half, out8.as_mut_ptr()) };
        assert_eq!(rc, 0, "gl2 degree-3 sum-check round kernel failed (rc={rc})");
        let rp = [
            mk(out8[0], out8[1]),
            mk(out8[2], out8[3]),
            mk(out8[4], out8[5]),
            mk(out8[6], out8[7]),
        ];
        if round == 0 {
            claimed_sum = rp[0] + rp[1];
        }
        // The `absorb_ext4` convention of sumcheck_ext::prove3_ext: each of the
        // four evaluations as its two base limbs, in evaluation order.
        transcript.absorb_field_elements(&[
            rp[0].c0, rp[0].c1, rp[1].c0, rp[1].c1, rp[2].c0, rp[2].c1, rp[3].c0, rp[3].c1,
        ]);
        let r = challenge_goldilocks2(transcript);
        round_polys.push(rp);
        point.push(r);
        let rc = unsafe { zkml_gl2_sc3_fold(ctx, half, to_u64(r.c0), to_u64(r.c1)) };
        assert_eq!(rc, 0, "gl2 degree-3 sum-check fold kernel failed (rc={rc})");
    }
    let (mut f2, mut g2, mut h2) = ([0u64; 2], [0u64; 2], [0u64; 2]);
    let rc = unsafe {
        zkml_gl2_sc3_final(ctx, f2.as_mut_ptr(), g2.as_mut_ptr(), h2.as_mut_ptr())
    };
    assert_eq!(rc, 0, "gl2 degree-3 sum-check final download failed (rc={rc})");
    unsafe { zkml_gl2_sc3_free(ctx) };
    Some((
        claimed_sum,
        Sumcheck3ExtProof { round_polys },
        point,
        mk(f2[0], f2[1]),
        mk(g2[0], g2[1]),
        mk(h2[0], h2[1]),
    ))
}

/// Host-operand entry to the degree-3 resident sum-check (the GPU twin of
/// `sumcheck_ext::prove3_ext`, as `prove_ext_gpu` is of `prove_ext`): uploads
/// `f,g,h` once, then runs the same resident round loop. Used by the hardware
/// gate; production callers hold resident operands and use
/// [`sumcheck3_resident_dev`] instead.
#[allow(clippy::type_complexity)]
pub fn prove3_ext_gpu(
    f: &[Goldilocks2],
    g: &[Goldilocks2],
    h: &[Goldilocks2],
    transcript: &mut crate::transcript::Transcript,
) -> Option<(
    Goldilocks2,
    crate::sumcheck_ext::Sumcheck3ExtProof,
    Vec<Goldilocks2>,
    Goldilocks2,
    Goldilocks2,
    Goldilocks2,
)> {
    assert_eq!(f.len(), g.len());
    assert_eq!(f.len(), h.len());
    let (fr, gr, hr) = (register_ext(f)?, register_ext(g)?, register_ext(h)?);
    sumcheck3_resident_dev(&fr, &gr, &hr, f.len(), transcript)
}

/// **One LogUp-GKR fraction-tree layer sum-check, on device.** The device arm of
/// `logup_ftree::prove_side`, dispatched per layer once the layer is wide enough
/// (`logup_ftree::FTreeGpu`).
///
/// The layer summand has FIVE operands — `eq·[a0·b1 + a1·b0 + λ·b0·b1]` — and no
/// kernel takes five. It does not need one: with `c0 = a0 + λ·b0` the bracket is
/// exactly `c0·b1 + a1·b0`, i.e. TWO degree-3 PRODUCTS, so this runs on the
/// existing `zkml_gl2_sc3_*` contexts (cuda/gl2_sumcheck3.cu) stepped in LOCK
/// STEP: per round both contexts emit `[s0..s3]`, the sums are ADDED, the total
/// is absorbed once (the `prove3_ext` convention), ONE challenge is squeezed and
/// BOTH contexts fold by it. `a0(y) = c0(y) − λ·b0(y)` on the way out.
///
/// NO NEW CUDA, deliberately. See `gpu_ref_models::ftree_layer_model` — the CPU
/// replica of this exact loop, pinned on every build — for the algebra and for
/// what the redundancy costs (`eq` resident twice: 12 device buffers and 6
/// operand-folds per round against a fused kernel's 10 and 5).
///
/// `None` — so the caller runs the host loop — ONLY on a context-init failure,
/// which happens BEFORE the transcript is touched. Once a round poly has been
/// absorbed the transcript cannot be un-advanced, so a later CUDA error panics
/// rather than handing back a proof built on a polluted transcript. Same rule as
/// [`sumcheck3_resident_dev`].
///
/// Returns `(round_polys, y, a0(y), b0(y), a1(y), b1(y))`.
///
/// # Memory
///
/// Two contexts, each `cudaMalloc`ing six full-length ping-pong buffers that
/// never shrink: `2 · 6 · 16·2^k` bytes = `192·2^k` for a layer of width `2^k`,
/// plus the 6 H→D uploads. The bottom layer of a 2^24 tree (`k = 23`) is
/// therefore ~1.6 GiB resident and ~0.8 GiB uploaded. The non-shrinking
/// allocation is `Sc3Ctx`'s, not this driver's.
#[allow(clippy::type_complexity)]
pub fn ftree_layer_sumcheck_gpu(
    eq: &[Goldilocks2],
    a0: &[Goldilocks2],
    b0: &[Goldilocks2],
    a1: &[Goldilocks2],
    b1: &[Goldilocks2],
    lam: Goldilocks2,
    transcript: &mut crate::transcript::Transcript,
) -> Option<(Vec<[Goldilocks2; 4]>, Vec<Goldilocks2>, Goldilocks2, Goldilocks2, Goldilocks2, Goldilocks2)>
{
    use crate::goldilocks::challenge_goldilocks2;
    let len = eq.len();
    for v in [a0, b0, a1, b1] {
        assert_eq!(v.len(), len, "ftree_layer_sumcheck_gpu: operand length mismatch");
    }
    let n = len.trailing_zeros() as usize;
    assert_eq!(1usize << n, len, "power-of-two length");
    let flat = |v: &[Goldilocks2]| -> Vec<u64> {
        v.iter().flat_map(|e| [to_u64(e.c0), to_u64(e.c1)]).collect()
    };
    let f_eq = flat(eq);
    let f_c0 = flat(&a0.iter().zip(b0).map(|(&x, &y)| x + lam * y).collect::<Vec<_>>());
    let (f_b0, f_a1, f_b1) = (flat(b0), flat(a1), flat(b1));
    // Both contexts up BEFORE the first transcript write, so a failure of either
    // is still a clean fall-through to the host loop.
    let ctx_a =
        unsafe { zkml_gl2_sc3_init(f_eq.as_ptr(), f_c0.as_ptr(), f_b1.as_ptr(), len) };
    if ctx_a.is_null() {
        return None;
    }
    let ctx_b =
        unsafe { zkml_gl2_sc3_init(f_eq.as_ptr(), f_a1.as_ptr(), f_b0.as_ptr(), len) };
    if ctx_b.is_null() {
        unsafe { zkml_gl2_sc3_free(ctx_a) };
        return None;
    }
    let mk = |c0: u64, c1: u64| Goldilocks2::new(Goldilocks::from(c0), Goldilocks::from(c1));
    let mut round_polys = Vec::with_capacity(n);
    let mut point = Vec::with_capacity(n);
    for round in 0..n {
        let half = len >> (round + 1);
        let (mut oa, mut ob) = ([0u64; 8], [0u64; 8]);
        let rc = unsafe { zkml_gl2_sc3_round(ctx_a, half, oa.as_mut_ptr()) };
        assert_eq!(rc, 0, "ftree layer round kernel (ctx A) failed (rc={rc})");
        let rc = unsafe { zkml_gl2_sc3_round(ctx_b, half, ob.as_mut_ptr()) };
        assert_eq!(rc, 0, "ftree layer round kernel (ctx B) failed (rc={rc})");
        // Σ_x eq·c0·b1 + Σ_x eq·a1·b0, evaluation by evaluation.
        let rp = [
            mk(oa[0], oa[1]) + mk(ob[0], ob[1]),
            mk(oa[2], oa[3]) + mk(ob[2], ob[3]),
            mk(oa[4], oa[5]) + mk(ob[4], ob[5]),
            mk(oa[6], oa[7]) + mk(ob[6], ob[7]),
        ];
        transcript.absorb_field_elements(&[
            rp[0].c0, rp[0].c1, rp[1].c0, rp[1].c1, rp[2].c0, rp[2].c1, rp[3].c0, rp[3].c1,
        ]);
        let r = challenge_goldilocks2(transcript);
        round_polys.push(rp);
        point.push(r);
        for (ctx, which) in [(ctx_a, 'A'), (ctx_b, 'B')] {
            let rc = unsafe { zkml_gl2_sc3_fold(ctx, half, to_u64(r.c0), to_u64(r.c1)) };
            assert_eq!(rc, 0, "ftree layer fold kernel (ctx {which}) failed (rc={rc})");
        }
    }
    let (mut ea, mut c0f, mut b1f) = ([0u64; 2], [0u64; 2], [0u64; 2]);
    let (mut eb, mut a1f, mut b0f) = ([0u64; 2], [0u64; 2], [0u64; 2]);
    let rc =
        unsafe { zkml_gl2_sc3_final(ctx_a, ea.as_mut_ptr(), c0f.as_mut_ptr(), b1f.as_mut_ptr()) };
    assert_eq!(rc, 0, "ftree layer final download (ctx A) failed (rc={rc})");
    let rc =
        unsafe { zkml_gl2_sc3_final(ctx_b, eb.as_mut_ptr(), a1f.as_mut_ptr(), b0f.as_mut_ptr()) };
    assert_eq!(rc, 0, "ftree layer final download (ctx B) failed (rc={rc})");
    unsafe {
        zkml_gl2_sc3_free(ctx_a);
        zkml_gl2_sc3_free(ctx_b);
    }
    debug_assert_eq!(ea, eb, "the two contexts fold the SAME eq by the SAME challenges");
    let (c0v, b0v) = (mk(c0f[0], c0f[1]), mk(b0f[0], b0f[1]));
    Some((round_polys, point, c0v - lam * b0v, b0v, mk(a1f[0], a1f[1]), mk(b1f[0], b1f[1])))
}

// ===========================================================================
// Full-GPU-resident MLP block: the NON-SPINE faithful ops on device (additive,
// APPEND-ONLY). Host drivers for cuda/resident_mlp_ops.cu. Each takes DEVICE-
// RESIDENT operands ([`GpuMatrix`]) and returns a fresh RESIDENT output so the MLP
// chain runs device-to-device between the spine GEMMs (Ozaki recombine → restrict
// → sum-check → cast) with no O(2ⁿ) witness tensor re-crossing the bus (the
// residency INVARIANT). Every op is pure integer/table/field (Goldilocks), so
// bit-exact BY CONSTRUCTION vs the CPU witness math; the *_gpu_matches_cpu gates in
// src/resident/mlp/ops.rs pin the kernels on the box. Box-compile drafts (no GPU
// locally): the .cu compiles under `--features cuda_kernels` and is validated on
// hardware. `None` on any CUDA error so the caller keeps the host path.
// ===========================================================================
unsafe extern "C" {
    fn zkml_resident_hadamard(d_a: *const u64, d_b: *const u64, n: usize, rc: *mut i32) -> *mut u64;
    fn zkml_resident_dmul(
        d_grad_h: *const u64,
        d_up: *const u64,
        d_silu: *const u64,
        n: usize,
        out_grad_silu: *mut *mut u64,
        out_grad_up: *mut *mut u64,
    ) -> i32;
    fn zkml_resident_gather(
        d_table_out: *const u64,
        table_len: usize,
        h_perm: *const u32,
        n: usize,
        rc: *mut i32,
    ) -> *mut u64;
    fn zkml_resident_rmsnorm(d_x: *const u64, h_rf: *const u64, rows: usize, cols: usize, rc: *mut i32) -> *mut u64;
    fn zkml_resident_drmsnorm(
        d_grad_normed: *const u64,
        d_x: *const u64,
        h_rf: *const u64,
        h_coef: *const u64,
        rows: usize,
        cols: usize,
        rc: *mut i32,
    ) -> *mut u64;
}

/// Elementwise hadamard product `out = a ⊙ b` of two DEVICE-RESIDENT base tensors
/// (`n` canonical-Goldilocks each), leaving the result RESIDENT (a [`GpuMatrix`] of
/// `n`). This is the MLP forward `h = silu ⊙ up`. Bit-identical to
/// `hadamard::hadamard` over Goldilocks (field mul).
pub fn resident_hadamard_dev(a: &GpuMatrix, b: &GpuMatrix, n: usize) -> Option<GpuMatrix> {
    assert_eq!(a.len, n, "a length mismatch");
    assert_eq!(b.len, n, "b length mismatch");
    let mut rc: i32 = 0;
    let ptr = unsafe { zkml_resident_hadamard(a.ptr as *const u64, b.ptr as *const u64, n, &mut rc as *mut i32) };
    if ptr.is_null() {
        None
    } else {
        Some(GpuMatrix::from_device(ptr as usize, n))
    }
}

/// The d-hadamard (VJP of `h = silu ⊙ up`) on DEVICE-RESIDENT operands: returns the
/// two RESIDENT gradient tensors `(grad_silu, grad_up)` where
/// `grad_silu = grad_h ⊙ up`, `grad_up = grad_h ⊙ silu` (`n` each). Bit-identical
/// to the CPU elementwise field products (stark/mlp/backward_ext.rs).
pub fn resident_dmul_dev(
    grad_h: &GpuMatrix,
    up: &GpuMatrix,
    silu: &GpuMatrix,
    n: usize,
) -> Option<(GpuMatrix, GpuMatrix)> {
    assert_eq!(grad_h.len, n, "grad_h length mismatch");
    assert_eq!(up.len, n, "up length mismatch");
    assert_eq!(silu.len, n, "silu length mismatch");
    let mut gs: *mut u64 = std::ptr::null_mut();
    let mut gu: *mut u64 = std::ptr::null_mut();
    let rc = unsafe {
        zkml_resident_dmul(
            grad_h.ptr as *const u64,
            up.ptr as *const u64,
            silu.ptr as *const u64,
            n,
            &mut gs as *mut *mut u64,
            &mut gu as *mut *mut u64,
        )
    };
    if rc != 0 || gs.is_null() || gu.is_null() {
        return None;
    }
    Some((GpuMatrix::from_device(gs as usize, n), GpuMatrix::from_device(gu as usize, n)))
}

/// silu / dsilu as a table gather: `out[i] = table_out[perm[i]]`, with the public
/// table outputs DEVICE-RESIDENT (`table`, uploaded once) and `perm` the host
/// permutation the lookup argument reveals. The output stays RESIDENT (`n`). The
/// SAME call serves silu (silu table) and dsilu (derivative table). Bit-identical
/// to `perm.iter().map(|&p| table.outputs[p])` (lookup.rs).
pub fn resident_gather_dev(table: &GpuMatrix, perm: &[u32], n: usize) -> Option<GpuMatrix> {
    assert_eq!(perm.len(), n, "perm length mismatch");
    let mut rc: i32 = 0;
    let ptr = unsafe {
        zkml_resident_gather(table.ptr as *const u64, table.len, perm.as_ptr(), n, &mut rc as *mut i32)
    };
    if ptr.is_null() {
        None
    } else {
        Some(GpuMatrix::from_device(ptr as usize, n))
    }
}

/// RMSNorm forward `normed[r,c] = x[r,c]·rf[r]` on a DEVICE-RESIDENT `x`
/// (`rows × cols` row-major), with the per-row reciprocal-sqrt scalar `rf`
/// HOST-computed (O(seq); the arch's sanctioned host-scalar split). Output stays
/// RESIDENT (`rows·cols`). Bit-identical to `normed[r*dm+c] = x[r*dm+c] * rf`.
pub fn resident_rmsnorm_dev(x: &GpuMatrix, rf: &[Goldilocks], rows: usize, cols: usize) -> Option<GpuMatrix> {
    assert_eq!(x.len, rows * cols, "x shape mismatch");
    assert_eq!(rf.len(), rows, "rf must be one scalar per row");
    let rf_u: Vec<u64> = rf.iter().map(|&e| to_u64(e)).collect();
    let mut rc: i32 = 0;
    let ptr = unsafe { zkml_resident_rmsnorm(x.ptr as *const u64, rf_u.as_ptr(), rows, cols, &mut rc as *mut i32) };
    if ptr.is_null() {
        None
    } else {
        Some(GpuMatrix::from_device(ptr as usize, rows * cols))
    }
}

/// RMSNorm backward VJP on DEVICE-RESIDENT `grad_normed`, `x` (`rows × cols`):
/// `grad_x[r,c] = rf[r]·grad_normed[r,c] − cr[r]·x[r,c]`, where
/// `cr[r] = coef[r]·(Σ_c grad_normed[r,c]·x[r,c])` and `coef[r] = rf[r]³·2^-nm` is
/// HOST-computed (O(seq)). The per-row dot is a device reduction; only `rf`/`coef`
/// (small) cross H→D. Output stays RESIDENT (`rows·cols`). Bit-identical to the CPU
/// drmsnorm (stark/mlp/backward_ext.rs).
pub fn resident_drmsnorm_dev(
    grad_normed: &GpuMatrix,
    x: &GpuMatrix,
    rf: &[Goldilocks],
    coef: &[Goldilocks],
    rows: usize,
    cols: usize,
) -> Option<GpuMatrix> {
    assert_eq!(grad_normed.len, rows * cols, "grad_normed shape mismatch");
    assert_eq!(x.len, rows * cols, "x shape mismatch");
    assert_eq!(rf.len(), rows, "rf must be one scalar per row");
    assert_eq!(coef.len(), rows, "coef must be one scalar per row");
    let rf_u: Vec<u64> = rf.iter().map(|&e| to_u64(e)).collect();
    let coef_u: Vec<u64> = coef.iter().map(|&e| to_u64(e)).collect();
    let mut rc: i32 = 0;
    let ptr = unsafe {
        zkml_resident_drmsnorm(
            grad_normed.ptr as *const u64,
            x.ptr as *const u64,
            rf_u.as_ptr(),
            coef_u.as_ptr(),
            rows,
            cols,
            &mut rc as *mut i32,
        )
    };
    if ptr.is_null() {
        None
    } else {
        Some(GpuMatrix::from_device(ptr as usize, rows * cols))
    }
}

// ===========================================================================
// DEVICE-HANDLE-INPUT Ozaki operand decompose (the residency LINCHPIN) — additive,
// APPEND-ONLY. Host drivers for cuda/ozaki_operand_planes.cu.
//
// `witness_gemm` (src/gpu_pipeline.rs) today rebuilds `am`/`bm` from the HOST
// mirror and calls `ozaki_grad::ozaki_gemm_recombine_resident`, whose
// `recombine_plan_auto` decomposes each operand to int8 planes ON HOST and
// RE-UPLOADS them every call — so every spine GEMM re-uploads its operands (only
// the OUTPUT stays resident), breaking the residency INVARIANT. These functions
// decompose a RESIDENT operand's int8 balanced-residue planes ON DEVICE, straight
// from its resident u64 `GpuMatrix`: NO host `Matrix` input, NO operand re-upload.
//
// Integer/bit-exact BY CONSTRUCTION (same balanced residue + base-256 limbs as
// the host); the laptop gate is the CPU-oracle model in src/ozaki_grad.rs
// (`operand_planes_dev_model` / `resident_dev_gemm_model`, proven bit-for-bit vs
// `decompose_operand_scaled` / `matmul_field` / `ozaki_grad_gemm_scaled`). Box-
// compile draft (no GPU locally). `None`/nullptr on any CUDA error so the caller
// keeps the host path (default build byte-identical).
// ===========================================================================
unsafe extern "C" {
    // Standalone (deliverable #1): resident u64 buffer -> COMPACT int8 planes
    // (l*n, plane-major) resident on the device. scale>=0 = known dyadic scale;
    // scale<0 = off-grid. Writes *out_l (limb count), *out_scale (0 off-grid).
    fn zkml_ozaki_operand_planes_dev(
        d_in: *const u64,
        n: i32,
        scale: i32,
        out_l: *mut i32,
        out_scale: *mut i32,
        rc: *mut i32,
    ) -> *mut i8;
    fn zkml_ozaki_operand_planes_free(d: *mut i8);
    // D->H download of `n` int8 from a device buffer (GpuI8Planes gate validation).
    fn zkml_download_i8(d: *const i8, h: *mut i8, n: usize) -> i32;
    // Fused (deliverable #2/#3): decompose BOTH resident operands to int8 planes
    // on device, run the int8 limb GEMM + recombine, return the resident m*n
    // canonical-Goldilocks tensor. s_a/s_b: >=0 known scale, <0 off-grid.
    // `chunk` = limb-pair planes resident at once (<=0 → the kernel's plane
    // budget). Without it the entry sized dC for ALL l_a·l_b pairs — 32.2 GB at
    // the seq-4096 unembedding even at 15 pairs — a hard OOM that nulled the arm.
    fn zkml_ozaki_gemm_recombine_resident_dev(
        d_a: *const u64,
        d_b: *const u64,
        s_a: i32,
        s_b: i32,
        m: i32,
        k: i32,
        n: i32,
        chunk: i32,
        out_la: *mut i32,
        out_lb: *mut i32,
        rc: *mut i32,
    ) -> *mut u64;
}

/// The Ozaki int8 balanced-residue limb planes of a resident operand, RESIDENT on
/// the device (deliverable #1). `l` plane-major planes of `n` int8 each (plane `i`
/// at `[i*n .. (i+1)*n]`) — the device twin of `ozaki_grad::flatten_planes`. Frees
/// the device buffer on drop.
pub struct GpuI8Planes {
    ptr: usize, // device pointer (int8), held as usize so the handle is Send
    n: usize,   // elements per plane
    l: usize,   // limb count
    scale: u32, // dyadic scale used (0 = off-grid)
}

// SAFETY: `ptr` is a CUDA device allocation used only through the FFI; `Send`
// (moving the handle) is what that justifies. `Sync` is deliberately omitted —
// see the note on `GpuMatrix`.
unsafe impl Send for GpuI8Planes {}

impl GpuI8Planes {
    /// Limb count `l` the operand decomposed into.
    pub fn limbs(&self) -> usize {
        self.l
    }
    /// Elements per plane.
    pub fn plane_len(&self) -> usize {
        self.n
    }
    /// The dyadic scale used (0 = off-grid balanced-residue path).
    pub fn scale(&self) -> u32 {
        self.scale
    }
    /// Download the flat plane-major int8 planes to host (`l*n`, plane `i` at
    /// `[i*n..(i+1)*n]`) — the box validation seam for the resident planes vs
    /// `ozaki_grad::operand_planes_dev_model`. `Err` on a CUDA copy failure.
    #[cfg(feature = "cuda_kernels")]
    pub fn download_i8(&self) -> Result<Vec<i8>, i32> {
        let mut h = vec![0i8; self.l * self.n];
        let rc = unsafe {
            zkml_download_i8(self.ptr as *const i8, h.as_mut_ptr(), self.l * self.n)
        };
        if rc != 0 {
            return Err(rc);
        }
        Ok(h)
    }
}

impl Drop for GpuI8Planes {
    fn drop(&mut self) {
        unsafe { zkml_ozaki_operand_planes_free(self.ptr as *mut i8) };
    }
}

/// Decompose a DEVICE-RESIDENT operand (`m`, viewed as `n` elements) into its
/// Ozaki int8 balanced-residue limb planes ON DEVICE (deliverable #1). `scale`:
/// `Some(s)` = on-grid known dyadic scale (`x·2^s` then balanced residue → few
/// limbs); `None` = off-grid (balanced residue of the value → up to 9 limbs). The
/// planes STAY resident (a [`GpuI8Planes`]); only the max-abs scalar crosses the
/// bus (never the O(2ⁿ) buffer). Bit-identical to `ozaki_grad::operand_planes_dev_model`
/// (== the host `decompose_operand_scaled`). `None` on any CUDA error.
#[cfg(feature = "cuda_kernels")]
pub fn ozaki_operand_planes_dev(m: &GpuMatrix, scale: Option<u32>) -> Option<GpuI8Planes> {
    let scale_arg: i32 = match scale {
        Some(s) => s as i32,
        None => -1,
    };
    let mut out_l: i32 = 0;
    let mut out_scale: i32 = 0;
    let mut rc: i32 = 0;
    let ptr = unsafe {
        zkml_ozaki_operand_planes_dev(
            m.ptr as *const u64,
            m.len as i32,
            scale_arg,
            &mut out_l as *mut i32,
            &mut out_scale as *mut i32,
            &mut rc as *mut i32,
        )
    };
    if ptr.is_null() {
        None
    } else {
        Some(GpuI8Planes { ptr: ptr as usize, n: m.len, l: out_l as usize, scale: out_scale as u32 })
    }
}

/// THE LINCHPIN (deliverable #2/#3): device-handle-input Ozaki GEMM. Consume two
/// RESIDENT field operands `a` (`m×k`) and `b` (`k×n`) — the prior spine ops'
/// outputs — DIRECTLY as GEMM operands: decompose BOTH to int8 balanced-residue
/// planes ON DEVICE, run the WMMA int8 limb GEMM + recombine, and return the
/// resident `m×n` recombined witness tensor (a [`GpuMatrix`]). NO host `Matrix`
/// input, NO operand re-upload from a mirror — the residency INVARIANT is
/// preserved end-to-end (only the max-abs scalar + shift table cross the bus).
///
/// `s_a`/`s_b` are the operands' known dyadic scales (`Some(9)` = fp8-grid
/// forward; `None` = off-grid gradient, up to 9 limbs). Bit-identical to
/// `ozaki_grad::resident_dev_gemm_model` == `matmul_field(a,b)` ==
/// `ozaki_grad_gemm_scaled(a,s_a,b,s_b)`, so it is a value-preserving drop-in for
/// the host-rebuild `ozaki_grad::ozaki_gemm_recombine_resident` inside
/// `witness_gemm` — with the `a.backing.mirror()` / `b.backing.mirror()` rebuild
/// dropped. `None` on any CUDA error so the caller keeps its host path.
///
/// **The pair loop runs in CHUNKS** (`ZKML_OZAKI_CHUNK`, same knob as
/// [`ozaki_gemm_recombine_gpu`]). It used to materialise all `l_a·l_b` int32
/// planes — `Mp·Np·l_a·l_b·4` = 32.2 GB at the seq-4096 unembedding even at 15
/// limb pairs, 154.6 GB at 72 — so the `cudaMalloc` failed, this returned `None`,
/// and `witness_gemm` silently ran the host `matmul_field` instead. The census
/// still said `device`; see [`crate::gpu_dispatch::Probe::attempt_fallback`].
#[cfg(feature = "cuda_kernels")]
#[allow(clippy::too_many_arguments)]
pub fn ozaki_gemm_recombine_resident_dev(
    a: &GpuMatrix,
    b: &GpuMatrix,
    s_a: Option<u32>,
    s_b: Option<u32>,
    m: usize,
    k: usize,
    n: usize,
) -> Option<GpuMatrix> {
    assert_eq!(a.len, m * k, "resident-dev GEMM: a shape");
    assert_eq!(b.len, k * n, "resident-dev GEMM: b shape");
    let sa: i32 = s_a.map(|s| s as i32).unwrap_or(-1);
    let sb: i32 = s_b.map(|s| s as i32).unwrap_or(-1);
    let mut out_la: i32 = 0;
    let mut out_lb: i32 = 0;
    let mut rc: i32 = 0;
    let ptr = unsafe {
        zkml_ozaki_gemm_recombine_resident_dev(
            a.ptr as *const u64,
            b.ptr as *const u64,
            sa,
            sb,
            m as i32,
            k as i32,
            n as i32,
            ozaki_chunk(),
            &mut out_la as *mut i32,
            &mut out_lb as *mut i32,
            &mut rc as *mut i32,
        )
    };
    // `out_la`/`out_lb` were bound off the FFI and dropped on the floor — the
    // ONLY place the device's true limb counts exist, and nothing read them. Under
    // `ZKML_OZAKI_STATS=1` they are the measurement: `l_a·l_b` is this call's WMMA
    // launch count, and it is what the no-mirror TIMING arm's seconds buy.
    if !ptr.is_null() && crate::ozaki_grad::stats_enabled() {
        crate::ozaki_grad::report_gemm_limbs(
            "dev", m, k, n, s_a, s_b, out_la as usize, out_lb as usize, None, None,
        );
    }
    if ptr.is_null() {
        None
    } else {
        Some(GpuMatrix::from_device(ptr as usize, m * n))
    }
}

// ===========================================================================
// Resident device-to-device FIELD ops (transpose / sgd / add) — additive,
// APPEND-ONLY. Host drivers for cuda/resident_field_ops.cu. These complete the
// resident SPINE so a NO-MIRROR timing run (`GpuPipeline::set_timing_only`) never
// touches the host oracle: each takes DEVICE-RESIDENT operands ([`GpuMatrix`]) and
// returns a fresh RESIDENT output the next op consumes in place. Pure index
// permute / Goldilocks field arithmetic — bit-exact BY CONSTRUCTION vs the CPU
// witness math (the `resident_field_*_model` fns below replicate the exact device
// algorithm and are gated against an independent CPU reference on the laptop; the
// box validates the kernels bit-for-bit the same way the resident::mlp::ops kernels
// are). Box-compile drafts (no GPU locally). `None`/nullptr on any CUDA error so
// the caller keeps the host mirror path (default build byte-identical).
// ===========================================================================
#[cfg(feature = "cuda_kernels")]
unsafe extern "C" {
    fn zkml_resident_transpose(d_in: *const u64, rows: usize, cols: usize, rc: *mut i32) -> *mut u64;
    fn zkml_resident_sgd(d_w: *const u64, d_g: *const u64, lr: u64, n: usize, rc: *mut i32) -> *mut u64;
    fn zkml_resident_add(d_a: *const u64, d_b: *const u64, n: usize, rc: *mut i32) -> *mut u64;
}

/// Transpose a DEVICE-RESIDENT base matrix (`rows × cols` row-major) to
/// `cols × rows`, leaving the result RESIDENT (`rows·cols`). Bit-identical to the
/// CPU `out[c*rows+r] = m[r*cols+c]` (a pure index permutation). The `witness_gemm`
/// backward operands `xᵀ`/`Wᵀ`. `None` on any CUDA error.
#[cfg(feature = "cuda_kernels")]
pub fn resident_transpose_dev(m: &GpuMatrix, rows: usize, cols: usize) -> Option<GpuMatrix> {
    assert_eq!(m.len, rows * cols, "transpose shape mismatch");
    let mut rc: i32 = 0;
    let ptr = unsafe { zkml_resident_transpose(m.ptr as *const u64, rows, cols, &mut rc as *mut i32) };
    if ptr.is_null() {
        None
    } else {
        Some(GpuMatrix::from_device(ptr as usize, rows * cols))
    }
}

/// The fp32-master SGD update `w' = w − lr·g` on DEVICE-RESIDENT master `w` and
/// gradient `g` (`n` canonical Goldilocks each), `lr` the in-field learning rate;
/// output stays RESIDENT (`n`). Bit-identical to the CPU `a - lr*g`. `None` on any
/// CUDA error.
#[cfg(feature = "cuda_kernels")]
pub fn resident_sgd_dev(w: &GpuMatrix, g: &GpuMatrix, lr: Goldilocks, n: usize) -> Option<GpuMatrix> {
    assert_eq!(w.len, n, "sgd w length mismatch");
    assert_eq!(g.len, n, "sgd g length mismatch");
    let mut rc: i32 = 0;
    let ptr = unsafe { zkml_resident_sgd(w.ptr as *const u64, g.ptr as *const u64, to_u64(lr), n, &mut rc as *mut i32) };
    if ptr.is_null() {
        None
    } else {
        Some(GpuMatrix::from_device(ptr as usize, n))
    }
}

/// Elementwise field add `out = a + b` on two DEVICE-RESIDENT base tensors (`n`
/// canonical Goldilocks each); output stays RESIDENT (`n`). Bit-identical to the
/// CPU `x + y`. The backward adjoint join. `None` on any CUDA error.
#[cfg(feature = "cuda_kernels")]
pub fn resident_add_dev(a: &GpuMatrix, b: &GpuMatrix, n: usize) -> Option<GpuMatrix> {
    assert_eq!(a.len, n, "add a length mismatch");
    assert_eq!(b.len, n, "add b length mismatch");
    let mut rc: i32 = 0;
    let ptr = unsafe { zkml_resident_add(a.ptr as *const u64, b.ptr as *const u64, n, &mut rc as *mut i32) };
    if ptr.is_null() {
        None
    } else {
        Some(GpuMatrix::from_device(ptr as usize, n))
    }
}

// ---- CPU-oracle models: the EXACT device algorithm in pure Rust (field space),
// so the laptop gate anchors the kernel's indexing/formula to an independent CPU
// reference WITHOUT a GPU (the .cu operates on canonical-u64 = to_u64(field), so
// the field-space model is byte-identical to the kernel by construction).
//
// THEY LIVE IN [`crate::gpu_ref_models`], NOT HERE: this module is feature-gated,
// so any test inside it silently disappears on the default build. The models and
// their GPU-free `*_model_matches_ref` gates are compiled unconditionally over
// there; only the `#[ignore]`d HARDWARE gates (real kernel vs model) stay here.
// Re-exported so `gpu_ntt::resident_field_*_model` keeps resolving. ------------
pub use crate::gpu_ref_models::{
    resident_field_add_model, resident_field_sgd_model, resident_field_transpose_model,
};

// ===========================================================================
// Resident EXTENSION-FIELD ops (eq / rlc / lift / product-sum) — additive,
// APPEND-ONLY. Host drivers for cuda/gl2_ext_ops.cu.
//
// These four are the ops `src/gpu_pipeline.rs` had NO device path for at all
// (`eq_ext_resident`, `rlc_ext_resident`, `lift_ext_resident`, `product_sum`), so
// each returned a HOST-backed buffer — which is also why the resident sum-check
// silently fell back to the host fold (`sumcheck_resident`'s device path needs
// BOTH operands to carry device handles). A box profile at real 1B dims prices
// two of them: `res.eq` 1.30 s / 1648 calls and `res.rlc` 0.67 s / 160 calls, the
// largest identified buckets of the 5.5 s reduction chain.
//
// LAYOUT: an ext buffer of `n` GF(p²) elements is a [`GpuMatrix`] of `2·n` u64,
// interleaved (c0,c1) — the convention `register_ext`, `zkml_gl2_restrict_dev2`
// and `zkml_gl2_sc_init_dev` already share, so these outputs feed the existing
// resident restrict/sum-check kernels directly.
//
// BIT-EXACTNESS: pure GF(p²) arithmetic (exact modular add/mul, no rounding), so
// the values equal the host oracle regardless of the device's reduction ORDER;
// what CAN be wrong is the indexing, and that is what the `*_model_matches_ref`
// gates below pin — each `*_model` fn replicates the EXACT device algorithm
// (including the two-stage block-reduction order) in field space and is checked
// against the independent host implementation. Box-compile drafts (no GPU
// locally): the hardware gates are the `#[ignore]`d `*_gpu_matches_cpu` tests.
// `None` on any CUDA error so the caller keeps the host path (default build
// byte-identical).
// ===========================================================================
#[cfg(feature = "cuda_kernels")]
unsafe extern "C" {
    fn zkml_gl2_eq_weights(h_point: *const u64, n_vars: usize, rc: *mut i32) -> *mut u64;
    fn zkml_gl2_rlc(
        d_bufs: *const *const u64,
        h_coefs: *const u64,
        m: usize,
        n_elems: usize,
        rc: *mut i32,
    ) -> *mut u64;
    fn zkml_gl2_lift_base(d_base: *const u64, n_elems: usize, rc: *mut i32) -> *mut u64;
    fn zkml_gl2_product_sum(d_f: *const u64, d_g: *const u64, n_elems: usize, out2: *mut u64) -> i32;
}

/// Build the eq-weight vector of an extension point ON DEVICE:
/// `eq(point)[i] = Π_j (point_j if bit_j(i) else 1 − point_j)` (little-endian —
/// `point[j]` ↔ bit `j`, the codebase convention of
/// [`crate::resident::reduce::eq_weights_ext`]). Only the O(n) point scalars cross
/// H→D; the `2^point.len()` result stays RESIDENT (a [`GpuMatrix`] of
/// `2·2^n_vars` u64). The device path for `GpuPipeline::eq_ext_resident`.
///
/// The kernel computes each output index INDEPENDENTLY (one thread per element,
/// `n_vars` muls) rather than replaying the host's tensor-product doubling: same
/// value (see `eq_weights_ext_model`), one launch instead of `n_vars` dependent
/// ones. `None` on any CUDA error.
#[cfg(feature = "cuda_kernels")]
pub fn eq_weights_ext_gpu(point: &[Goldilocks2]) -> Option<GpuMatrix> {
    let flat: Vec<u64> = point.iter().flat_map(|e| [to_u64(e.c0), to_u64(e.c1)]).collect();
    let mut rc: i32 = 0;
    let ptr = unsafe { zkml_gl2_eq_weights(flat.as_ptr(), point.len(), &mut rc as *mut i32) };
    if ptr.is_null() {
        None
    } else {
        // 2^n_vars ext elements = 2·2^n_vars u64.
        Some(GpuMatrix::from_device(ptr as usize, (1usize << point.len()) * 2))
    }
}

/// Random-linear-combine DEVICE-RESIDENT ext buffers: `out[i] = Σ_t coef_t ·
/// buf_t[i]`, every `buf_t` holding `n_elems` GF(p²) elements (`2·n_elems` u64).
/// Only the small coefficients cross H→D; the O(2ⁿ) buffers stay put and the
/// result stays RESIDENT (`2·n_elems` u64). The device path for
/// `GpuPipeline::rlc_ext_resident` (the `Σ αⁱ·eq_i` weight of a multi-claim
/// batching sum-check). `None` on any CUDA error.
#[cfg(feature = "cuda_kernels")]
pub fn rlc_ext_gpu(terms: &[(Goldilocks2, &GpuMatrix)], n_elems: usize) -> Option<GpuMatrix> {
    if terms.is_empty() || n_elems == 0 {
        return None;
    }
    let mut ptrs: Vec<*const u64> = Vec::with_capacity(terms.len());
    let mut coefs: Vec<u64> = Vec::with_capacity(terms.len() * 2);
    for (c, buf) in terms {
        assert_eq!(buf.len, n_elems * 2, "rlc_ext_gpu operand is not 2·n_elems u64");
        ptrs.push(buf.ptr as *const u64);
        coefs.push(to_u64(c.c0));
        coefs.push(to_u64(c.c1));
    }
    let mut rc: i32 = 0;
    let ptr = unsafe {
        zkml_gl2_rlc(ptrs.as_ptr(), coefs.as_ptr(), terms.len(), n_elems, &mut rc as *mut i32)
    };
    if ptr.is_null() {
        None
    } else {
        Some(GpuMatrix::from_device(ptr as usize, n_elems * 2))
    }
}

/// Lift a DEVICE-RESIDENT BASE buffer (`n_elems` canonical-Goldilocks u64) into
/// the extension — `c0 = value`, `c1 = 0` — device-to-device, leaving the ext
/// result RESIDENT (`2·n_elems` u64). The device path for
/// `GpuPipeline::lift_ext_resident`, the one crypto-side op that consumes a
/// WITNESS buffer directly (claim batching lifts `x`, `x2`, `n1_op`, `normed`),
/// so doing it on-device is what removes that buffer's D→H. `None` on any CUDA
/// error.
#[cfg(feature = "cuda_kernels")]
pub fn lift_base_to_ext_gpu(base: &GpuMatrix, n_elems: usize) -> Option<GpuMatrix> {
    assert_eq!(base.len, n_elems, "lift_base_to_ext_gpu base length mismatch");
    let mut rc: i32 = 0;
    let ptr = unsafe { zkml_gl2_lift_base(base.ptr as *const u64, n_elems, &mut rc as *mut i32) };
    if ptr.is_null() {
        None
    } else {
        Some(GpuMatrix::from_device(ptr as usize, n_elems * 2))
    }
}

/// `Σ_i f[i]·g[i]` over two DEVICE-RESIDENT ext buffers (`n_elems` GF(p²)
/// elements = `2·n_elems` u64 each) as a two-stage block reduction; only the
/// GF(p²) scalar returns D→H. The device path for `GpuPipeline::product_sum`.
/// The parallel reduction order differs from the host fold and is nonetheless
/// bit-identical: GF(p²) addition is exact modular arithmetic, so every grouping
/// gives the same element. `None` on any CUDA error.
#[cfg(feature = "cuda_kernels")]
pub fn product_sum_ext_gpu(f: &GpuMatrix, g: &GpuMatrix, n_elems: usize) -> Option<Goldilocks2> {
    assert_eq!(f.len, n_elems * 2, "product_sum_ext_gpu f is not 2·n_elems u64");
    assert_eq!(g.len, n_elems * 2, "product_sum_ext_gpu g is not 2·n_elems u64");
    let mut out2 = [0u64; 2];
    let rc = unsafe {
        zkml_gl2_product_sum(f.ptr as *const u64, g.ptr as *const u64, n_elems, out2.as_mut_ptr())
    };
    if rc != 0 {
        None
    } else {
        Some(Goldilocks2::new(Goldilocks::from(out2[0]), Goldilocks::from(out2[1])))
    }
}

// ---- CPU-oracle models: the EXACT device algorithm in pure Rust (field space).
// The .cu operates on canonical u64 = to_u64(field) with the same GF(p²)
// add/sub/mul, so a field-space replica of the kernel's INDEXING and REDUCTION
// ORDER is byte-identical to the kernel by construction.
//
// THEY LIVE IN [`crate::gpu_ref_models`], NOT HERE — see the note above the
// resident base-field re-export: a feature-gated module's tests never run on the
// default build, and these anchors are the only pre-hardware validation the
// kernels get. The GPU-free `*_model_matches_ref` + golden-vector gates moved
// with them; the `#[ignore]`d hardware gates below stay. Re-exported so
// `gpu_ntt::*_model` keeps resolving. ------------------------------------------
pub use crate::gpu_ref_models::{
    eq_weights_ext_model, lift_base_to_ext_model, product_sum_ext_model, rlc_ext_model,
    sumcheck3_fold_model, sumcheck3_resident_model, sumcheck3_round_poly_model,
};

/// Models of the two hottest / most soundness-critical kernels —
/// cuda/gl2_sumcheck.cu (the degree-2 `zkml_gl2_sc_round` that PRODUCES the round
/// polynomials the verifier checks, plus the α-batched `zkml_gl2_bsc_round`) and
/// cuda/gl2_restrict.cu (the WS6 restrict GEMV every claim reduction goes
/// through). Same two-level gate as the rest: the GPU-free anchors against
/// `sumcheck_ext::{prove_ext, prove_batch_instances_ext, restrict_base_by_ext}`
/// live in [`crate::gpu_ref_models`] and run on every build; the `#[ignore]`d
/// hardware gates in `gl2_sumcheck2_hw_tests` / `gl2_restrict_hw_tests` below
/// compare the REAL kernels against these same models on the box.
pub use crate::gpu_ref_models::{
    gl2_restrict_model, restrict_cols_block_model, restrict_pick_row_tiles_model,
    restrict_rows_tiled_model, sumcheck2_batched_fold_model,
    batch_instances_gpu_driver_model, sumcheck2_batched_resident_model,
    sumcheck2_batched_round_poly_model, sumcheck2_fold_model,
    sumcheck2_resident_model, sumcheck2_round_poly_model,
};

/// HARDWARE-ONLY gates for the ext ops. The GPU-free `*_model_matches_ref` and
/// golden-vector gates that used to sit here now live in
/// [`crate::gpu_ref_models`] so they run on the default build; what remains needs
/// a real device (FFI + [`GpuMatrix`]), hence the `cuda_kernels` gate.
#[cfg(all(test, feature = "cuda_kernels"))]
mod gl2_ext_ops_tests {
    use super::*;
    use ark_ff::UniformRand;
    use ark_std::test_rng;

    fn rand_ext(n: usize, rng: &mut impl ark_std::rand::Rng) -> Vec<Goldilocks2> {
        (0..n).map(|_| Goldilocks2::rand(rng)).collect()
    }
    fn rand_base(n: usize, rng: &mut impl ark_std::rand::Rng) -> Vec<Goldilocks> {
        (0..n).map(|_| Goldilocks::rand(rng)).collect()
    }

    /// Download a resident EXT buffer (`2·n` interleaved u64) as GF(p²) elements.
    #[cfg(feature = "cuda_kernels")]
    fn download_ext_matrix(m: &GpuMatrix) -> Vec<Goldilocks2> {
        m.download_u64()
            .expect("ext download")
            .chunks_exact(2)
            .map(|c| Goldilocks2::new(Goldilocks::from(c[0]), Goldilocks::from(c[1])))
            .collect()
    }

    // ---- box gates (hardware): the real kernels vs the CPU models. Run with
    // cargo test --release --features cuda_kernels --lib gl2_ext_ops_tests -- --ignored --nocapture

    /// HARDWARE GATE: `zkml_gl2_eq_weights` == `eq_weights_ext_model` bit-for-bit.
    #[test]
    #[ignore]
    #[cfg(feature = "cuda_kernels")]
    fn eq_weights_ext_gpu_matches_cpu() {
        let mut rng = test_rng();
        for n_vars in [0usize, 1, 3, 8, 12] {
            let z = rand_ext(n_vars, &mut rng);
            let d = eq_weights_ext_gpu(&z).expect("eq_weights_ext_gpu");
            let got = download_ext_matrix(&d);
            assert_eq!(got, eq_weights_ext_model(&z), "GPU eq != model (n_vars={n_vars})");
            assert_eq!(
                got,
                crate::resident::reduce::eq_weights_ext(&z),
                "GPU eq != host eq_weights_ext (n_vars={n_vars})"
            );
        }
    }

    /// HARDWARE GATE: `zkml_gl2_rlc` == `rlc_ext_model` bit-for-bit.
    #[test]
    #[ignore]
    #[cfg(feature = "cuda_kernels")]
    fn rlc_ext_gpu_matches_cpu() {
        let mut rng = test_rng();
        for &(m, n) in &[(1usize, 1usize), (2, 7), (3, 300), (4, 4096)] {
            let bufs: Vec<Vec<Goldilocks2>> = (0..m).map(|_| rand_ext(n, &mut rng)).collect();
            let coefs = rand_ext(m, &mut rng);
            let resident: Vec<GpuMatrix> =
                bufs.iter().map(|b| register_ext(b).expect("register_ext")).collect();
            let terms: Vec<(Goldilocks2, &GpuMatrix)> =
                coefs.iter().copied().zip(resident.iter()).collect();
            let d = rlc_ext_gpu(&terms, n).expect("rlc_ext_gpu");
            let got = download_ext_matrix(&d);
            let model_terms: Vec<(Goldilocks2, &[Goldilocks2])> =
                coefs.iter().copied().zip(bufs.iter().map(|b| b.as_slice())).collect();
            assert_eq!(got, rlc_ext_model(&model_terms, n), "GPU rlc != model (m={m}, n={n})");
        }
    }

    /// HARDWARE GATE: `zkml_gl2_lift_base` == `lift_base_to_ext_model` bit-for-bit.
    #[test]
    #[ignore]
    #[cfg(feature = "cuda_kernels")]
    fn lift_base_to_ext_gpu_matches_cpu() {
        let mut rng = test_rng();
        for n in [1usize, 5, 257, 4096] {
            let base = rand_base(n, &mut rng);
            let u: Vec<u64> = base.iter().map(|&e| to_u64(e)).collect();
            let res = GpuMatrix::register(&u).expect("register base");
            let d = lift_base_to_ext_gpu(&res, n).expect("lift_base_to_ext_gpu");
            let got = download_ext_matrix(&d);
            assert_eq!(got, lift_base_to_ext_model(&base), "GPU lift != model (n={n})");
        }
    }

    /// HARDWARE GATE: `zkml_gl2_product_sum` == `product_sum_ext_model` bit-for-bit
    /// (the parallel reduction must reproduce the host scalar exactly).
    #[test]
    #[ignore]
    #[cfg(feature = "cuda_kernels")]
    fn product_sum_ext_gpu_matches_cpu() {
        let mut rng = test_rng();
        for n in [1usize, 255, 256, 257, 4096, 1 << 16] {
            let f = rand_ext(n, &mut rng);
            let g = rand_ext(n, &mut rng);
            let (fr, gr) =
                (register_ext(&f).expect("register f"), register_ext(&g).expect("register g"));
            let got = product_sum_ext_gpu(&fr, &gr, n).expect("product_sum_ext_gpu");
            assert_eq!(got, product_sum_ext_model(&f, &g), "GPU product_sum != model (n={n})");
        }
    }
}

/// HARDWARE-ONLY gates for the DEGREE-3 resident sum-check
/// (cuda/gl2_sumcheck3.cu + [`sumcheck3_resident_dev`]). The GPU-free anchors —
/// the round-poly / fold / whole-loop models and their bit-identity with
/// `sumcheck_ext::prove3_ext` — live in [`crate::gpu_ref_models`] and run on
/// every build; what is here needs a real device.
///
///   cargo test --release --features cuda_kernels --lib gl2_sumcheck3_tests -- --ignored --nocapture
#[cfg(all(test, feature = "cuda_kernels"))]
mod gl2_sumcheck3_tests {
    use super::*;
    use ark_ff::UniformRand;
    use ark_std::test_rng;

    fn rand_ext(n: usize, rng: &mut impl ark_std::rand::Rng) -> Vec<Goldilocks2> {
        (0..n).map(|_| Goldilocks2::rand(rng)).collect()
    }

    /// HARDWARE GATE: the real `zkml_gl2_sc3_*` round loop on DEVICE-RESIDENT
    /// operands reproduces `sumcheck_ext::prove3_ext` bit-for-bit — claimed sum,
    /// every round polynomial, the point, and all three finals — and therefore
    /// also the CPU model it was written against. Sizes span the grid-stride tail
    /// and several blocks; `n_vars=16` exercises the multi-block reduce.
    #[test]
    #[ignore]
    fn sumcheck3_resident_dev_matches_cpu() {
        let mut rng = test_rng();
        for n_vars in [1usize, 2, 9, 16] {
            let len = 1usize << n_vars;
            let (f, g, h) =
                (rand_ext(len, &mut rng), rand_ext(len, &mut rng), rand_ext(len, &mut rng));
            let (fr, gr, hr) = (
                register_ext(&f).expect("register f"),
                register_ext(&g).expect("register g"),
                register_ext(&h).expect("register h"),
            );
            let mut t_gpu = crate::transcript::Transcript::new(b"sc3-hw-gate");
            let (cs, proof, point, ff, gf, hf) =
                sumcheck3_resident_dev(&fr, &gr, &hr, len, &mut t_gpu).expect("sc3 device path");
            let mut t_cpu = crate::transcript::Transcript::new(b"sc3-hw-gate");
            let (cs_h, proof_h, point_h, ff_h, gf_h, hf_h) =
                crate::sumcheck_ext::prove3_ext(&f, &g, &h, &mut t_cpu);
            assert_eq!(cs, cs_h, "GPU claimed sum != prove3_ext (n_vars={n_vars})");
            assert_eq!(
                proof.round_polys, proof_h.round_polys,
                "GPU round polys != prove3_ext (n_vars={n_vars})"
            );
            assert_eq!(point, point_h, "GPU point != prove3_ext (n_vars={n_vars})");
            assert_eq!((ff, gf, hf), (ff_h, gf_h, hf_h), "GPU finals != prove3_ext (n_vars={n_vars})");
            // …and against the model, which is what the .cu was written from.
            let mut t_m = crate::transcript::Transcript::new(b"sc3-hw-gate");
            let (cs_m, rps_m, pt_m, ff_m, gf_m, hf_m) =
                sumcheck3_resident_model(&f, &g, &h, &mut t_m);
            assert_eq!(cs, cs_m, "GPU claimed sum != model (n_vars={n_vars})");
            assert_eq!(proof.round_polys, rps_m, "GPU round polys != model (n_vars={n_vars})");
            assert_eq!(point, pt_m, "GPU point != model (n_vars={n_vars})");
            assert_eq!((ff, gf, hf), (ff_m, gf_m, hf_m), "GPU finals != model (n_vars={n_vars})");
            // The proof the production verifier sees must be accepted.
            let mut t_v = crate::transcript::Transcript::new(b"sc3-hw-gate");
            let (vp, expected) = crate::sumcheck_ext::verify3_ext(cs, n_vars, &proof, &mut t_v)
                .expect("verify3_ext must accept the GPU proof");
            assert_eq!(vp, point, "verifier point (n_vars={n_vars})");
            assert_eq!(expected, ff * gf * hf, "reduced claim (n_vars={n_vars})");
        }
    }

    /// HARDWARE GATE: the host-operand entry [`prove3_ext_gpu`] (H→D upload then
    /// the same resident loop) agrees with `prove3_ext` too — pins the
    /// `zkml_gl2_sc3_init` upload path alongside the device-to-device one.
    #[test]
    #[ignore]
    fn prove3_ext_gpu_matches_cpu() {
        let mut rng = test_rng();
        for n_vars in [3usize, 12] {
            let len = 1usize << n_vars;
            let (f, g, h) =
                (rand_ext(len, &mut rng), rand_ext(len, &mut rng), rand_ext(len, &mut rng));
            let mut t_gpu = crate::transcript::Transcript::new(b"sc3-hw-host-gate");
            let (cs, proof, point, ff, gf, hf) =
                prove3_ext_gpu(&f, &g, &h, &mut t_gpu).expect("prove3_ext_gpu");
            let mut t_cpu = crate::transcript::Transcript::new(b"sc3-hw-host-gate");
            let (cs_h, proof_h, point_h, ff_h, gf_h, hf_h) =
                crate::sumcheck_ext::prove3_ext(&f, &g, &h, &mut t_cpu);
            assert_eq!(cs, cs_h, "prove3_ext_gpu claimed sum (n_vars={n_vars})");
            assert_eq!(proof.round_polys, proof_h.round_polys, "prove3_ext_gpu round polys");
            assert_eq!(point, point_h, "prove3_ext_gpu point");
            assert_eq!((ff, gf, hf), (ff_h, gf_h, hf_h), "prove3_ext_gpu finals");
        }
    }
}

/// HARDWARE-ONLY gates for the DEGREE-2 resident sum-check (cuda/gl2_sumcheck.cu:
/// `zkml_gl2_sc_*` and the α-batched `zkml_gl2_bsc_*`). The GPU-free anchors — the
/// round-poly / fold / whole-loop models, their bit-identity with
/// `sumcheck_ext::{prove_ext, prove_batch_instances_ext}`, and the golden vectors
/// emitted by running the .cu itself under a thread-accurate CPU emulation — live
/// in [`crate::gpu_ref_models`] and run on every build; what is here needs a real
/// device.
///
///   cargo test --release --features cuda_kernels --lib gl2_sumcheck2_hw_tests -- --ignored --nocapture
#[cfg(all(test, feature = "cuda_kernels"))]
mod gl2_sumcheck2_hw_tests {
    use super::*;
    use ark_ff::UniformRand;
    use ark_std::test_rng;

    fn rand_ext(n: usize, rng: &mut impl ark_std::rand::Rng) -> Vec<Goldilocks2> {
        (0..n).map(|_| Goldilocks2::rand(rng)).collect()
    }

    /// HARDWARE GATE: the real `zkml_gl2_sc_round` / `zkml_gl2_sc_fold` round loop
    /// reproduces [`crate::gpu_ref_models::sumcheck2_resident_model`] — the
    /// independent replica of the kernel's own algorithm (evaluation points
    /// `{0,1,2}`, the `2·f1 − f0` construction, the two-stage 256-lane block
    /// reduction, the 6-limb absorb) — bit-for-bit. `n_vars = 1` is the terminal
    /// single-round case; `n_vars = 17` puts `half` past the 1024-block cap so the
    /// device's grid-stride tail is exercised.
    #[test]
    #[ignore]
    fn prove_ext_gpu_matches_model() {
        let mut rng = test_rng();
        for n_vars in [1usize, 2, 9, 17] {
            let len = 1usize << n_vars;
            let (f, g) = (rand_ext(len, &mut rng), rand_ext(len, &mut rng));
            let mut t_gpu = crate::transcript::Transcript::new(b"sc2-hw-gate");
            let (cs, proof, point, ff, gf) = prove_ext_gpu(&f, &g, &mut t_gpu);
            let mut t_m = crate::transcript::Transcript::new(b"sc2-hw-gate");
            let (cs_m, rps_m, pt_m, ff_m, gf_m) = sumcheck2_resident_model(&f, &g, &mut t_m);
            assert_eq!(cs, cs_m, "GPU claimed sum != model (n_vars={n_vars})");
            assert_eq!(proof.round_polys, rps_m, "GPU round polys != model (n_vars={n_vars})");
            assert_eq!(point, pt_m, "GPU point != model (n_vars={n_vars})");
            assert_eq!((ff, gf), (ff_m, gf_m), "GPU finals != model (n_vars={n_vars})");
        }
    }

    /// HARDWARE GATE: the real α-batched `zkml_gl2_bsc_*` loop reproduces
    /// [`crate::gpu_ref_models::batch_instances_gpu_driver_model`] bit-for-bit —
    /// the α-combined round polys, the shared point, and the per-instance finals
    /// gathered at each SLOT BASE. Both sides are driven from the same transcript
    /// prefix, so this pins the device's α ladder and slot addressing, not just its
    /// arithmetic. Covers m = 1 (degenerate batch), odd/even m, and n = 1.
    ///
    /// THE MODEL MUST BE THE **WRAPPER** MODEL, NOT THE CORE. `prove_batch_
    /// instances_ext_gpu` recomputes the per-instance claimed sums and absorbs them
    /// BEFORE squeezing α (claims-binding); `sumcheck2_batched_resident_model`
    /// models only the DEVICE CORE and squeezes α as its first transcript action,
    /// by documented contract. Comparing the wrapper against the core made this
    /// gate fail on the box with `GPU point != model (m=1, n=4)` — the two sides
    /// differ by exactly the 2m-limb claims absorb, for EVERY (m, n); m=1 is merely
    /// the first tuple in the loop. That was a defect in this test, not in the
    /// kernel. Kept honest GPU-free by
    /// `gpu_ref_models::tests::hw_batched_gate_compares_against_the_wrapper_model`.
    #[test]
    #[ignore]
    fn prove_batch_instances_ext_gpu_matches_model() {
        let mut rng = test_rng();
        for &(m, n) in &[(1usize, 4usize), (3, 6), (8, 5), (5, 1)] {
            let len = 1usize << n;
            let fs: Vec<Vec<Goldilocks2>> = (0..m).map(|_| rand_ext(len, &mut rng)).collect();
            let gs: Vec<Vec<Goldilocks2>> = (0..m).map(|_| rand_ext(len, &mut rng)).collect();
            let mut t_gpu = crate::transcript::Transcript::new(b"bsc-hw-gate");
            let (point, proof) = prove_batch_instances_ext_gpu(&fs, &gs, &mut t_gpu);
            let mut t_m = crate::transcript::Transcript::new(b"bsc-hw-gate");
            let (pt_m, rps_m, ff_m, gf_m) = batch_instances_gpu_driver_model(&fs, &gs, &mut t_m);
            assert_eq!(point, pt_m, "GPU point != model (m={m}, n={n})");
            assert_eq!(proof.round_polys, rps_m, "GPU α-combined round polys != model (m={m}, n={n})");
            assert_eq!(proof.f_finals, ff_m, "GPU f finals != model (m={m}, n={n})");
            assert_eq!(proof.g_finals, gf_m, "GPU g finals != model (m={m}, n={n})");
        }
    }
}

/// HARDWARE-ONLY gate for the WS6 restrict GEMV (cuda/gl2_restrict.cu). The
/// GPU-free anchors — the tiled row-reduction model, the one-block-per-row column
/// model, their bit-identity with `sumcheck_ext::restrict_base_by_ext`, and the
/// golden vectors emitted by running the .cu itself — live in
/// [`crate::gpu_ref_models`] and run on every build.
///
///   cargo test --release --features cuda_kernels --lib gl2_restrict_hw_tests -- --ignored --nocapture
#[cfg(all(test, feature = "cuda_kernels"))]
mod gl2_restrict_hw_tests {
    use super::*;
    use ark_ff::UniformRand;
    use ark_std::test_rng;

    /// HARDWARE GATE: the real `restrict_rows_tiled_kernel` + `reduce_row_tiles`
    /// (collapse_rows) and `restrict_cols_kernel` (collapse_cols) reproduce
    /// [`crate::gpu_ref_models::gl2_restrict_model`] bit-for-bit. Shapes include
    /// `1×1`, single-row / single-column degenerates, non-power-of-two extents and
    /// a `cols` past the 256-thread block width.
    #[test]
    #[ignore]
    fn restrict_gl2_matches_model() {
        let mut rng = test_rng();
        for &(rows, cols) in &[(1usize, 1usize), (1, 7), (7, 1), (5, 3), (3, 300), (300, 300)] {
            let m: Vec<Goldilocks> = (0..rows * cols).map(|_| Goldilocks::rand(&mut rng)).collect();
            let mu: Vec<u64> = m.iter().map(|&e| to_u64(e)).collect();
            for collapse in [true, false] {
                let eq: Vec<Goldilocks2> = (0..if collapse { rows } else { cols })
                    .map(|_| Goldilocks2::rand(&mut rng))
                    .collect();
                let gpu = restrict_gl2(&mu, &eq, rows, cols, collapse).expect("gpu restrict");
                let model = gl2_restrict_model(&m, &eq, rows, cols, collapse);
                assert_eq!(
                    gpu, model,
                    "cuda/gl2_restrict.cu != gl2_restrict_model ({rows}x{cols}, collapse_rows={collapse})"
                );
            }
        }
    }
}

// ===========================================================================
// FUSED fraction-tree layer sum-check — the safe wrapper.
//
// The host algebra (transcript, `c_j`, `L_j(X)`, the round-poly assembly) stays
// in `logup_ftree`; this is only the device state machine, so there is exactly
// one place that knows what a round polynomial is.
// ===========================================================================

/// Owns a `cuda/gl2_ftree_layer.cu` context for the life of ONE layer.
#[cfg(feature = "cuda_kernels")]
pub struct FtLayerDev {
    ctx: *mut core::ffi::c_void,
    ones: bool,
}

#[cfg(feature = "cuda_kernels")]
impl Drop for FtLayerDev {
    fn drop(&mut self) {
        unsafe { zkml_gl2_ft_free(self.ctx) };
    }
}

#[cfg(feature = "cuda_kernels")]
impl FtLayerDev {
    /// `None` — nothing uploaded, nothing launched — if the context cannot be
    /// allocated, so the caller falls through to the host loop with the
    /// transcript untouched. `c0`/`a1` are ignored when `ones`.
    pub fn init(
        c0: &[[u64; 2]],
        b0: &[[u64; 2]],
        a1: &[[u64; 2]],
        b1: &[[u64; 2]],
        ones: bool,
        lam: [u64; 2],
    ) -> Option<Self> {
        let n = b0.len();
        assert_eq!(b1.len(), n, "ft layer: operand length mismatch");
        if !ones {
            assert_eq!(c0.len(), n, "ft layer: operand length mismatch");
            assert_eq!(a1.len(), n, "ft layer: operand length mismatch");
        }
        let flat = |v: &[[u64; 2]]| -> Vec<u64> { v.iter().flat_map(|e| [e[0], e[1]]).collect() };
        let (fb0, fb1) = (flat(b0), flat(b1));
        let (fc0, fa1) =
            if ones { (Vec::new(), Vec::new()) } else { (flat(c0), flat(a1)) };
        let p = |v: &Vec<u64>| if v.is_empty() { core::ptr::null() } else { v.as_ptr() };
        let ctx = unsafe {
            zkml_gl2_ft_init(
                p(&fc0),
                fb0.as_ptr(),
                p(&fa1),
                fb1.as_ptr(),
                n,
                i32::from(ones),
                lam[0],
                lam[1],
            )
        };
        if ctx.is_null() {
            return None;
        }
        Some(FtLayerDev { ctx, ones })
    }

    /// `H` at X = 0,1,2 against the weight vector `t` (length `half`).
    ///
    /// A CUDA error here PANICS rather than returning `None`: the transcript has
    /// already absorbed this layer's earlier rounds, so a fall-through would
    /// build the rest of the proof on a polluted transcript. Failing to
    /// allocate is recoverable; failing mid-layer is not.
    pub fn round(&self, half: usize, t: &[[u64; 2]]) -> [[u64; 2]; 3] {
        assert_eq!(t.len(), half, "ft layer: weight length must be the pair count");
        let ft: Vec<u64> = t.iter().flat_map(|e| [e[0], e[1]]).collect();
        let mut out = [0u64; 6];
        let rc =
            unsafe { zkml_gl2_ft_round(self.ctx, half, ft.as_ptr(), out.as_mut_ptr()) };
        assert_eq!(rc, 0, "ftree fused layer round kernel failed (rc={rc})");
        [[out[0], out[1]], [out[2], out[3]], [out[4], out[5]]]
    }

    pub fn fold(&self, half: usize, r: [u64; 2]) {
        let rc = unsafe { zkml_gl2_ft_fold(self.ctx, half, r[0], r[1]) };
        assert_eq!(rc, 0, "ftree fused layer fold kernel failed (rc={rc})");
    }

    /// `(c0(y), b0(y), a1(y), b1(y))`. The `a` slots come back as 1 on the
    /// `ones` path, where the host already knows them.
    pub fn finals(&self) -> ([u64; 2], [u64; 2], [u64; 2], [u64; 2]) {
        let (mut c0, mut b0, mut a1, mut b1) = ([1u64, 0], [0u64; 2], [1u64, 0], [0u64; 2]);
        let rc = unsafe {
            zkml_gl2_ft_final(
                self.ctx,
                c0.as_mut_ptr(),
                b0.as_mut_ptr(),
                a1.as_mut_ptr(),
                b1.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0, "ftree fused layer final download failed (rc={rc})");
        let _ = self.ones;
        (c0, b0, a1, b1)
    }
}
