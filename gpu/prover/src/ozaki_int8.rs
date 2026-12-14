//! Ozaki-I exact integer GEMM (CPU reference).
//!
//! NAMING: this is Ozaki scheme **I** on integer units (balanced base-256 digit
//! slicing, int8 limb GEMMs, recombination by powers of 256; cf. Ootomo-Ozaki-
//! Yokota 2023). It is NOT Ozaki scheme II (CRT over coprime moduli), which is
//! not implemented anywhere in this tree.
//!
//! The prover's witness matmuls are EXACT-INTEGER field products (the #17
//! integer engine): every operand is a small signed integer times a common
//! dyadic scale `2^-s`, and the result is `C = (A_int · B_int) · 2^-(s_a+s_b)`
//! in the field. Today that integer GEMM runs on the CPU (`matmul_int`); the
//! Ozaki-I scheme moves it onto int8 tensor cores by splitting each operand
//! into base-256 signed limbs (each in `[-128, 127]`, i.e. exactly `i8`),
//! computing `int8 × int8 → int32` limb-pair GEMMs, and recombining exactly:
//!
//!   A_int = Σ_i A_i · 256^i,  B_int = Σ_j B_j · 256^j   (balanced base-256)
//!   A_int · B_int = Σ_{i,j} 256^(i+j) · (A_i · B_j)
//!
//! The integer ring embeds in the field as a homomorphism, so lifting each
//! limb-pair product `P_ij = A_i·B_j` into `F`, scaling by `2^(8(i+j))`, and
//! summing yields EXACTLY the same field matrix as `matmul` / `matmul_int`.
//! Ozaki-I is therefore bit-exact by construction — the whole model stays
//! argmax==HF and SGD-exact when the witness GEMM is routed through it.
//!
//! This is the CPU reference (the algorithm the GPU kernel will run). The
//! later GPU drop-in replaces only the inner `int8 × int8 → int32` limb GEMM
//! with a tensor-core call; the decomposition and recombination are unchanged.
//!
//! For fp8-sized operands this is the near-degenerate 1-slice case (a single
//! limb per operand), so the recombination collapses to one int8 GEMM whose
//! int32 output IS the field value — the collapse the Front-1 thesis rests on.

use crate::matmul::{to_small_ints, Matrix};
use ark_ff::PrimeField;
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};

/// Number of balanced base-256 limbs (each digit in `[-128, 127]`) needed to
/// represent every entry of `evals` as a signed integer, or `0` when the
/// operand is off the small-integer grid (the field-fallback path — Ozaki-I
/// does not apply and the caller must use the generic field GEMM).
///
/// The honest "slice count" the microbench glossed: for fp8-sized operands
/// this should be 1; a value only needs a second limb once `|x|` exceeds
/// `(256 - 1)/2 = 127` (i.e. the fp8 grid times its scale overflows 8 bits).
pub fn ozaki_int8_limbs<F: PrimeField>(evals: &[F]) -> usize {
    match to_small_ints(evals) {
        Some((_ints, max_abs, _s)) => balanced_limb_count(max_abs),
        None => 0,
    }
}

/// Balanced base-256 limb count for a STATIC fp8 weight slice: each fp8 value
/// embeds as the integer `m << (k+9)` on the 2^-9 grid (see `fp8_int_table`),
/// so the slice's limb count is set by its largest-magnitude entry. This is
/// the honest "how many int8 slices does an fp8 weight need" answer — note it
/// is >1 whenever the tensor's dynamic range pushes `|m<<(k+9)| > 127`, which
/// fp8's exponent easily does (max 480<<9 ≈ 2^18 → 3 limbs).
pub fn ozaki_int8_limbs_fp8(w: &[crate::fp8::Fp8]) -> usize {
    use crate::dyadic::Dyadic;
    let max_abs = w
        .par_iter()
        .map(|q| {
            let (_sign, m, k) = q.dyadic();
            (m as u64) << (k + 9) as u32
        })
        .max()
        .unwrap_or(0);
    balanced_limb_count(max_abs)
}

// ---- A2 slice-count instrumentation (opt-in via ZKML_OZAKI_STATS) ----------
// Records the balanced-limb count of every witness-GEMM operand at run time so
// a real faithful-prover run reports the ACTUAL slice distribution (forward
// fp8 operands vs backward stacked-scale gradients), not a synthetic guess.

#[derive(Clone, Copy)]
struct LimbStat {
    min: usize,
    max: usize,
    sum: u64,
    count: u64,
}

fn stats() -> &'static Mutex<BTreeMap<String, LimbStat>> {
    static S: OnceLock<Mutex<BTreeMap<String, LimbStat>>> = OnceLock::new();
    S.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// True when `ZKML_OZAKI_STATS` is set — gates the (otherwise skipped)
/// per-operand limb-count recording in the witness matmul entry points.
pub fn stats_enabled() -> bool {
    crate::runtime::flag("ZKML_OZAKI_STATS")
}

/// True when `ZKML_OZAKI` is set — routes the witness GEMM through the
/// Ozaki-I int8-limb reference instead of the CPU integer engine. Bit-exact
/// by construction (`ozaki_int8_gemm == matmul`), so the whole model stays
/// argmax==HF and SGD-exact; the GPU drop-in later swaps the inner limb GEMM.
pub fn ozaki_enabled() -> bool {
    crate::runtime::flag("ZKML_OZAKI")
}

/// `log2` of the output-element count above which the Ozaki-I route DECLINES
/// and the caller keeps its incumbent engine. 25 → 33.5 M output elements.
///
/// The Ozaki-I cost that does not scale with the arithmetic is the limb-pair
/// plane block, `l_a·l_b · n_i·n_j · 4 B`, and it is charged against an output
/// leg of `n_i·n_j · 8 B`. That ratio is `l_a·l_b / 2` — 17.5× at the measured
/// head shape — so the penalty is bought by OUTPUT WIDTH, not by MACs.
pub const OZAKI_MAX_OUT_LOG2: usize = 25;

/// Should this output shape stay on the incumbent engine? (the head gate)
///
/// **Why a gate exists at all.** At `L=8, seq 512` the head backward's three
/// GEMMs are all `512·2048·131072` MACs, but their outputs are `2^26`, `2^21`
/// and `2^28` elements. `grad_w_unemb` (the `2^28` one) materialised 35 limb-pair
/// int32 planes = 36.8 GiB on device to produce a 2 GiB witness, and the device
/// was 8% busy for the duration — a measured +6.92 s against the field engine,
/// i.e. the whole of Ozaki-I's 1.385× head-backward penalty
/// (OZAKI_HEAD_BWD_DECOMP.md §4–5). Every other phase Ozaki-I touches is a WIN
/// (forward 1.29× faster than OFF), so the arm that beats every measured one is
/// "Ozaki everywhere except the head" — 1.65× OFF by exact phase recomposition
/// (§7 "the arm nobody ran"), against the best measured arm's 1.48×.
///
/// **Why `2^25` separates them cleanly, with no model knowledge.** At the box
/// shape the widest LAYER output is `grad_W_up/gate`, `2048×8192 = 2^24`; the
/// narrowest HEAD output is `logits_prod`, `512×131072 = 2^26`. The threshold
/// also survives a longer sequence: the forward MLP at seq 4096 is `2^25`
/// (`>` , so still ungated) while the head grows to `2^29`. Nothing here reads
/// a vocab size or a phase name — only the shape the penalty is a function of.
///
/// `ZKML_OZAKI_HEAD=1` disables the gate and restores the pre-gate routing,
/// which is what the 2026-08-19 arms 2 and 3 measured. Default OFF (= gated).
/// The env read is behind the size test, so small GEMMs never pay it.
///
/// Applies to the `ZKML_OZAKI` route only. `ZKML_GPU_RESIDENT` is a different
/// arm and `ZKML_OZAKI_GRAD` never reaches the head at all (its interception
/// point is `matmul_field`, and the head's operands are all on-grid).
pub fn head_gated(n_out_row_vars: usize, n_out_col_vars: usize) -> bool {
    n_out_row_vars + n_out_col_vars > OZAKI_MAX_OUT_LOG2
        && std::env::var("ZKML_OZAKI_HEAD").as_deref() != Ok("1")
}

/// Record one operand's limb count under `tag` (min/max/mean aggregated).
pub fn record(tag: &str, limbs: usize) {
    let mut m = stats().lock().unwrap();
    let e = m.entry(tag.to_string()).or_insert(LimbStat { min: usize::MAX, max: 0, sum: 0, count: 0 });
    e.min = e.min.min(limbs);
    e.max = e.max.max(limbs);
    e.sum += limbs as u64;
    e.count += 1;
}

/// Record one operand's limb count under `tag`, BUCKETED BY OPERAND SIZE.
///
/// Without the size the dump pools every call site's operands under four tags,
/// so the head's vocab-width operands are indistinguishable from the layers' —
/// which is why the 3-vs-7 limb finding had to be inferred from a `nvidia-smi`
/// VRAM trace instead of read off a run (OZAKI_HEAD_BWD_DECOMP.md §4). Operand
/// lengths here are always `2^vars`, so `log2` is the whole label.
pub fn record_sized(tag: &str, len: usize, limbs: usize) {
    record(&format!("{tag}[2^{}]", len.trailing_zeros()), limbs);
}

/// Clear the accumulated stats (call before the timed region of interest).
pub fn reset_stats() {
    stats().lock().unwrap().clear();
}

/// Print the accumulated per-tag slice-count table to stdout.
pub fn dump_stats() {
    let m = stats().lock().unwrap();
    if m.is_empty() {
        return;
    }
    println!("=== Ozaki-I real slice counts (balanced base-256 int8 limbs per operand) ===");
    println!("{:<32} {:>8} {:>5} {:>5} {:>6}", "operand[2^len]", "calls", "min", "max", "mean");
    for (tag, s) in m.iter() {
        let mean = s.sum as f64 / s.count.max(1) as f64;
        println!("{:<32} {:>8} {:>5} {:>5} {:>6.2}", tag, s.count, s.min, s.max, mean);
    }
    println!("Read: 1 => fp8-sized (best case); the real Ozaki-I cost scales as");
    println!("      L_a x L_b int8 GEMMs, so a 3-limb operand is up to 3x-9x the 1-slice cost.");
}

/// Smallest `L` such that any `|x| <= max_abs` fits in `L` balanced base-256
/// digits. `L` digits cover `|x| <= (256^L - 1)/2`.
fn balanced_limb_count(max_abs: u64) -> usize {
    if max_abs == 0 {
        return 1;
    }
    let mut l = 1usize;
    let mut cap = 128u128; // (256^1 - 1)/2 rounded up: covers |x| <= 127
    while (max_abs as u128) > cap - 1 {
        l += 1;
        cap = cap.saturating_mul(256);
    }
    l
}

/// Decompose `x` into exactly `l` balanced base-256 limbs (little-endian),
/// each digit in `[-128, 127]`. Exact: `x == Σ_i out[i] · 256^i`.
#[cfg(test)]
fn to_balanced_limbs(mut x: i64, l: usize) -> Vec<i8> {
    let mut out = Vec::with_capacity(l);
    for _ in 0..l {
        let mut d = x.rem_euclid(256); // 0..=255
        if d >= 128 {
            d -= 256; // map to -128..=127
        }
        out.push(d as i8);
        x = (x - d) / 256; // exact: x ≡ d (mod 256)
    }
    debug_assert_eq!(x, 0, "{l} limbs insufficient for value");
    out
}

fn i128_to_field<F: PrimeField>(v: i128) -> F {
    if v >= 0 {
        F::from(v as u128)
    } else {
        -F::from(v.unsigned_abs())
    }
}

/// Exact integer GEMM via base-256 int8 limbs (Ozaki-I). Bit-identical to
/// `crate::matmul::matmul` on the small-integer grid; falls back to the
/// generic field GEMM when either operand declines the grid.
///
/// `a` is `n_i × n_k` (row-major), `b` is `n_k × n_j`; contraction over `k`.
pub fn ozaki_int8_gemm<F: PrimeField>(a: &Matrix<F>, b: &Matrix<F>) -> Matrix<F> {
    assert_eq!(a.n_col_vars, b.n_row_vars, "contraction dimension mismatch");
    let (Some((a_int, a_max, s_a)), Some((b_int, b_max, s_b))) =
        (to_small_ints(&a.evals), to_small_ints(&b.evals))
    else {
        // Off-grid: no exact integer representation -> generic field GEMM.
        // Call matmul_field directly (NOT matmul): under ZKML_OZAKI, matmul
        // re-dispatches here, so routing through it would recurse forever.
        return crate::matmul::matmul_field(a, b);
    };

    let n_i = 1usize << a.n_row_vars;
    let n_k = 1usize << a.n_col_vars;
    let n_j = 1usize << b.n_col_vars;
    let (mut l_a, mut l_b) = (balanced_limb_count(a_max), balanced_limb_count(b_max));
    // Hiding on: 8 digits hold any 62-bit `to_small_ints` value (T-SC1).
    if crate::ozaki_grad::fixed_limbs() {
        (l_a, l_b) = (l_a.max(8), l_b.max(8));
    }

    // Limb planes, flat and plane-major: `planes[i·n .. (i+1)·n]` is the i-th
    // balanced digit of every entry (row-major within a plane, index k + row·n_k).
    let a_planes = split_planes(&a_int, l_a);
    let b_planes = split_planes(&b_int, l_b);
    let unscale_exp = -((s_a + s_b) as i32);

    // DEVICE ARM: the FUSED call — the limb-pair GEMMs run in chunks and the
    // field recombine runs on device, so the l_a·l_b int32 planes are neither all
    // resident at once nor moved to the host. It replaces
    // `limb_gemm_batched_dev` + `recombine_planes_cpu`, which at the head
    // backward's `grad_w_unemb` allocated 36.8 GiB of planes and pushed 35 GiB
    // across the bus (three times) to produce a 2 GiB witness — >=100% of
    // Ozaki-I's measured head-backward penalty (OZAKI_HEAD_BWD_DECOMP.md §4-5).
    //
    // Same registered `sub.ozaki.limb_gemm` dispatch site, so a failed launch is
    // still counted and its FFI rc still printed instead of silently becoming a
    // CPU timing — the census gate cannot see this file's dispatches by static
    // scan (`tcb_scan::production_half` cuts each file at its FIRST
    // `#[cfg(test)]`, and this one has a test-only helper at the top).
    if let Some(c) = crate::ozaki_grad::gemm_recombine_planes_dev::<F>(
        &a_planes, l_a, &b_planes, l_b, n_i, n_k, n_j, unscale_exp,
    ) {
        return Matrix::new(c, a.n_row_vars, b.n_col_vars);
    }
    Matrix::new(
        gemm_recombine_cpu::<F>(&a_planes, l_a, &b_planes, l_b, n_i, n_k, n_j, unscale_exp),
        a.n_row_vars,
        b.n_col_vars,
    )
}

/// The CPU mirror of `ozaki_int8_gemm`'s inner loop: all `l_a·l_b` limb-pair GEMMs
/// AND the recombine, fused into ONE rayon pass over output ROWS.
///
/// `C[i,j] = Σ_pairs 2^(8(i+j)+unscale_exp) · lift(A_i·B_j)[i,j]`.
///
/// Three defects in one rewrite (all the `serial-loop-in-parallel-code` class,
/// measured in OZAKI_MEASURED.md):
///
/// * the pair loop ran SERIALLY, so the only parallelism was inside each pass
///   and every pass paid a join barrier;
/// * each pass did its own full parallel recombine sweep over the whole output —
///   nine passes of output-sized read-modify-write traffic where the engine it
///   replaces makes one;
/// * `limb_gemm_cpu` built each plane through `flat_map_iter(..).collect()`, a
///   non-indexed rayon collect that reassembles a chunk list into a fresh
///   `Vec<i32>` the size of the output, once per pair.
///
/// Deliberately NOT the `limb_gemm_batched_cpu` + `recombine_planes_cpu` pair
/// the device arm above uses: that materialises all `l_a·l_b` int32 planes at
/// once, and `to_small_ints` accepts anything fitting 62 bits, so on Goldilocks
/// `l_a = l_b = 8` even for fp8 data — 64 planes of the seq-4096 score matrix is
/// 4.3 GB. Here the only per-thread state is one i64 output row.
#[allow(clippy::too_many_arguments)]
fn gemm_recombine_cpu<F: PrimeField>(
    a_planes: &[i8],
    l_a: usize,
    b_planes: &[i8],
    l_b: usize,
    n_i: usize,
    n_k: usize,
    n_j: usize,
    unscale_exp: i32,
) -> Vec<F> {
    let (a_sz, b_sz) = (n_i * n_k, n_k * n_j);
    let shifts = crate::ozaki_grad::pair_shifts::<F>(l_a, l_b, unscale_exp);
    let mut c = vec![F::zero(); n_i * n_j];
    c.par_chunks_mut(n_j).enumerate().for_each_init(
        || vec![0i64; n_j],
        |row, (ii, crow)| {
            for (pair, shift) in shifts.iter().enumerate() {
                let a = &a_planes[(pair / l_b) * a_sz..(pair / l_b + 1) * a_sz];
                let b = &b_planes[(pair % l_b) * b_sz..(pair % l_b + 1) * b_sz];
                row.fill(0);
                for k in 0..n_k {
                    let a_ik = a[k + ii * n_k] as i64;
                    if a_ik == 0 {
                        continue;
                    }
                    for (jj, r) in row.iter_mut().enumerate() {
                        *r += a_ik * b[jj + k * n_j] as i64;
                    }
                }
                for (jj, &v) in row.iter().enumerate() {
                    debug_assert!(
                        v >= i32::MIN as i64 && v <= i32::MAX as i64,
                        "limb-pair accumulation {v} overflows int32 tensor-core output"
                    );
                    crow[jj] += i128_to_field::<F>(v as i128) * shift;
                }
            }
        },
    );
    c
}

/// FULL-GPU-RESIDENT forward witness GEMM (task long-pole). The forward-path
/// entry the `matmul.rs` chokepoints use under `ZKML_GPU_RESIDENT` +
/// `cuda_kernels`: it runs the Ozaki int8 limb GEMM AND the limb-recombine
/// ENTIRELY on device — the int32 planes NEVER memcpy to host — via the shared
/// [`crate::ozaki_grad::gemm_resident`] (a strict generalization of `ozaki_int8_gemm`
/// that also handles the off-grid backward operands, bit-identical to
/// `matmul_field`/`ozaki_int8_gemm` on the forward grid). Returns the recombined
/// witness downloaded to `Matrix<F>` (Stage-2 "returns-host-first" validation);
/// the no-download residency feed into the restrict is
/// `crate::gpu_ntt::ozaki_gemm_recombine_restrict_dev`. `None` on a wide field or
/// any CUDA error (and always `None` on the default non-`cuda_kernels` build), so
/// the caller keeps its existing path and the default build is byte-identical.
pub fn ozaki_int8_gemm_resident<F: PrimeField>(a: &Matrix<F>, b: &Matrix<F>) -> Option<Matrix<F>> {
    crate::ozaki_grad::gemm_resident(a, b)
}

/// Split a flat int slice into `l` balanced base-256 digit planes, returned as
/// ONE contiguous plane-major buffer (`out[i·n .. (i+1)·n]` is plane `i`,
/// little-endian across planes) — the layout both the batched device call and
/// the fused CPU mirror take. Parallel over the whole buffer rather than plane
/// by plane, so the `l` outer iterations are no longer a serial loop with a
/// join barrier each.
fn split_planes(ints: &[i64], l: usize) -> Vec<i8> {
    let n = ints.len();
    let mut out = vec![0i8; l * n];
    out.par_iter_mut().enumerate().for_each(|(idx, slot)| {
        *slot = nth_balanced_limb(ints[idx % n], idx / n);
    });
    out
}

/// The `i`-th balanced base-256 digit of `x` (digit in `[-128, 127]`),
/// computed directly without materializing lower limbs into a vector.
fn nth_balanced_limb(mut x: i64, i: usize) -> i8 {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matmul::matmul;
    use ark_bn254::Fr;
    use ark_std::{rand::Rng, test_rng, UniformRand};

    /// Build a matrix whose entries are small signed integers on the 2^-s grid
    /// (the witness regime Ozaki-I targets).
    fn int_grid_matrix<R: Rng>(
        n_row_vars: usize,
        n_col_vars: usize,
        bound: i64,
        s: u32,
        rng: &mut R,
    ) -> Matrix<Fr> {
        let scale = crate::wide::pow2::<Fr>(-(s as i32));
        let evals: Vec<Fr> = (0..(1usize << (n_row_vars + n_col_vars)))
            .map(|_| {
                let v = rng.gen_range(-bound..=bound);
                let f = if v >= 0 { Fr::from(v as u64) } else { -Fr::from((-v) as u64) };
                f * scale
            })
            .collect();
        Matrix::new(evals, n_row_vars, n_col_vars)
    }

    #[test]
    fn ozaki_int8_gemm_matches_matmul_single_slice() {
        // fp8-sized operands (|x| <= 127) => 1 limb each: the degenerate case.
        let mut rng = test_rng();
        for &(ni, nk, nj) in &[(1, 3, 2), (2, 3, 4), (3, 3, 3), (4, 2, 1)] {
            let a = int_grid_matrix(ni, nk, 127, 9, &mut rng);
            let b = int_grid_matrix(nk, nj, 127, 9, &mut rng);
            assert_eq!(ozaki_int8_limbs(&a.evals), 1, "fp8-sized A must be 1 slice");
            assert_eq!(ozaki_int8_limbs(&b.evals), 1, "fp8-sized B must be 1 slice");
            let want = matmul(&a, &b);
            let got = ozaki_int8_gemm(&a, &b);
            assert_eq!(got.evals, want.evals, "1-slice ozaki_int8 must equal matmul");
        }
    }

    #[test]
    fn ozaki_int8_gemm_matches_matmul_multi_slice() {
        // Wider operands force >1 limb, exercising the recombination.
        let mut rng = test_rng();
        for &(ni, nk, nj, bound) in &[(2, 4, 2, 1_000_000i64), (3, 3, 3, 1 << 40)] {
            let a = int_grid_matrix(ni, nk, bound, 5, &mut rng);
            let b = int_grid_matrix(nk, nj, bound, 7, &mut rng);
            assert!(ozaki_int8_limbs(&a.evals) >= 2, "wide A must need >1 slice");
            let want = matmul(&a, &b);
            let got = ozaki_int8_gemm(&a, &b);
            assert_eq!(got.evals, want.evals, "multi-slice ozaki_int8 must equal matmul");
        }
    }

    /// **THE TWO MIRRORS MUST AGREE, AND AT ASYMMETRIC LIMB COUNTS.**
    ///
    /// `ozaki_int8_gemm` now has two bodies: the fused row-parallel
    /// `gemm_recombine_cpu` (the CPU arm) and `limb_gemm_batched_cpu` +
    /// `recombine_planes_cpu` (what the device arm's output is recombined by,
    /// and the bit-exactness oracle the WMMA kernel is gated against). Both
    /// index the plane-major buffers by `pair/l_b` and `pair%l_b`, so a
    /// transposed pair index is invisible while `l_a == l_b` — which every
    /// pre-existing case had, because they draw both operands from one bound.
    ///
    /// Shapes chosen odd on purpose: `n_j = 2` makes each rayon chunk two
    /// elements, `n_i = 32` puts thousands of chunks past the thread count, and
    /// `n_k = 2` is the degenerate contraction.
    #[test]
    fn the_fused_cpu_mirror_and_the_batched_mirror_agree_at_asymmetric_limb_counts() {
        let mut rng = test_rng();
        let mut seen: Vec<(usize, usize)> = Vec::new();
        // (ni_vars, nk_vars, nj_vars, a_bound, b_bound) — the bounds set l_a, l_b.
        for &(niv, nkv, njv, ab, bb) in &[
            (5, 1, 1, 127i64, 1 << 30),    // l_a = 1, l_b = 4
            (1, 5, 3, 1 << 30, 127),       // l_a = 4, l_b = 1
            (3, 2, 4, 1 << 20, 1 << 8),    // l_a = 3, l_b = 2
            (0, 3, 0, 1 << 40, 1 << 40),   // 1x1 output, the degenerate edge
        ] {
            let a = int_grid_matrix(niv, nkv, ab, 5, &mut rng);
            let b = int_grid_matrix(nkv, njv, bb, 7, &mut rng);
            let (l_a, l_b) = (ozaki_int8_limbs(&a.evals), ozaki_int8_limbs(&b.evals));
            assert!(l_a > 0 && l_b > 0, "both operands must stay on the grid");
            seen.push((l_a, l_b));

            // The public entry (fused CPU arm) is bit-identical to the engine.
            let want = matmul(&a, &b);
            assert_eq!(ozaki_int8_gemm(&a, &b).evals, want.evals, "l_a={l_a} l_b={l_b}");

            // …and so is the batched mirror, over the SAME decomposition, which
            // is what pins the pair indexing in both directions.
            let (a_int, _, s_a) = crate::matmul::to_small_ints(&a.evals).unwrap();
            let (b_int, _, s_b) = crate::matmul::to_small_ints(&b.evals).unwrap();
            let (n_i, n_k, n_j) = (1 << niv, 1 << nkv, 1 << njv);
            let planes = crate::ozaki_grad::limb_gemm_batched_cpu(
                &split_planes(&a_int, l_a), l_a,
                &split_planes(&b_int, l_b), l_b,
                n_i, n_k, n_j,
            );
            let got = crate::ozaki_grad::recombine_planes_cpu::<Fr>(
                &planes, l_a, l_b, n_i, n_j, -((s_a + s_b) as i32),
            );
            assert_eq!(got, want.evals, "batched mirror, l_a={l_a} l_b={l_b}");
        }
        // NON-VACUITY: a transposed `pair/l_b` vs `pair%l_b` is only observable
        // when the two limb counts DIFFER, and only in both directions when
        // each has been the larger one. If `to_small_ints` ever stops
        // recovering these bounds, every assertion above passes for free.
        assert!(
            seen.iter().any(|&(a, b)| a > b) && seen.iter().any(|&(a, b)| a < b),
            "the asymmetric cases collapsed to symmetric limb counts: {seen:?}"
        );
        assert!(
            seen.iter().any(|&(a, b)| a > 1 && b > 1),
            "no case exercised a genuinely 2-D pair grid: {seen:?}"
        );
    }

    /// The head gate must separate the shapes the box actually measured — and
    /// it must do it on shape alone, with no vocab size and no phase name.
    /// Asserts the DEFAULT routing (`ZKML_OZAKI_HEAD` unset).
    #[test]
    fn the_head_gate_separates_head_shapes_from_layer_shapes() {
        // Head backward, L=8 seq 512 (OZAKI_HEAD_BWD_DECOMP.md §2). GEMM A and
        // GEMM C are the two that materialise the giant plane block.
        assert!(super::head_gated(9, 17), "logits_prod 512×131072 = 2^26 must gate");
        assert!(super::head_gated(11, 17), "grad_w_unemb 2048×131072 = 2^28 must gate");
        // …and GEMM B, same MAC count, 2^21 output, must NOT: the penalty is
        // output width, not arithmetic.
        assert!(!super::head_gated(9, 11), "grad_nf 512×2048 = 2^21 must stay on Ozaki");
        // The widest LAYER output at the box shape, and the forward MLP at
        // seq 4096 — the two shapes the threshold must not swallow.
        assert!(!super::head_gated(11, 13), "grad_W_up 2048×8192 = 2^24 must stay on Ozaki");
        assert!(!super::head_gated(12, 13), "seq-4096 MLP 4096×8192 = 2^25 must stay on Ozaki");
    }

    /// **THE 3-vs-7 LIMB FINDING** (OZAKI_HEAD_BWD_DECOMP.md §4).
    ///
    /// The head's `grad_logits_prod` is built as `(q·2^-20 − onehot)·2^-9` with
    /// `q ≤ 2^20`, so its integer image needs 21 bits — THREE balanced base-256
    /// digits. The box measured SEVEN (from the 36.8 GiB device allocation,
    /// `l_a·l_b = 35 = 5·7`), and seven is 2.3× the plane traffic three would
    /// cost.
    ///
    /// The cause is not noise, it is Goldilocks: 2 has multiplicative order 192
    /// mod `p = 2^64 − 2^32 + 1`, so `2^-29 = -2^67 ≡ 8 − 2^35` is ITSELF a small
    /// integer, and a "first scale that fits" grid probe stops at `s = 0` with
    /// every entry read as `-n·(2^35 − 8)` — exact, and 2^35 times too wide.
    #[test]
    fn a_dyadic_operand_decomposes_to_its_construction_limb_count_not_the_first_fit() {
        use crate::goldilocks::Goldilocks as G;
        use crate::wide::pow2;
        use ark_ff::Field;

        // NON-VACUITY, and the mechanism itself: on Goldilocks the 2^-29 grid
        // factor is a 36-bit signed integer. If this ever stops holding, the
        // assertions below pass for free.
        let two35: G = G::from(2u64).pow([35u64]);
        assert_eq!(pow2::<G>(-29), G::from(8u64) - two35, "2^-29 == 8 - 2^35 in Goldilocks");

        // The head's construction, at a small vocab (the limb count is per-entry
        // magnitude, so it is shape-independent).
        let (s, voc) = (8usize, 4096usize);
        let (inv_sf, inv_sw) = (pow2::<G>(-20), pow2::<G>(-9));
        let mut st = 12345u64;
        let mut v = Vec::with_capacity(s * voc);
        for i in 0..s {
            for j in 0..voc {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let q = st >> 44; // 0 ..= 2^20
                let oh = if j == i { G::from(1u64) } else { G::from(0u64) };
                v.push((G::from(q) * inv_sf - oh) * inv_sw);
            }
        }
        let (_ints, max_abs, scale) = crate::matmul::to_small_ints(&v).unwrap();
        assert_eq!(scale, 29, "the recovered grid must be the construction's 2^-29, not s=0");
        assert!(max_abs <= 1 << 21, "max_abs {max_abs} is not the 21-bit integer image");
        assert_eq!(ozaki_int8_limbs(&v), 3, "a 21-bit integer image is THREE base-256 digits");
    }

    #[test]
    fn ozaki_int8_gemm_falls_back_off_grid() {
        // Random field entries decline the small-int grid -> field fallback,
        // still bit-identical to matmul (which also takes the field path).
        let mut rng = test_rng();
        let evals_a: Vec<Fr> = (0..(1 << 5)).map(|_| Fr::rand(&mut rng)).collect();
        let evals_b: Vec<Fr> = (0..(1 << 5)).map(|_| Fr::rand(&mut rng)).collect();
        let a = Matrix::new(evals_a, 2, 3);
        let b = Matrix::new(evals_b, 3, 2);
        assert_eq!(ozaki_int8_limbs(&a.evals), 0, "off-grid operand reports 0 slices");
        let want = matmul(&a, &b);
        let got = ozaki_int8_gemm(&a, &b);
        assert_eq!(got.evals, want.evals, "off-grid ozaki_int8 must equal matmul fallback");
    }

    #[test]
    fn fp8_weight_slice_count_is_three_at_full_range() {
        use crate::fp8::Fp8;
        // A weight tensor spanning the full fp8 range (subnormal .. max) lives
        // on the 2^-9 grid with max integer 480<<9 ≈ 2^18 -> 3 balanced limbs.
        let w = vec![
            Fp8::quantize(480.0),   // max normal
            Fp8::quantize(2.0f64.powi(-9)), // smallest subnormal step
            Fp8::quantize(-1.0),
        ];
        assert_eq!(ozaki_int8_limbs_fp8(&w), 3, "full-range fp8 weight needs 3 slices");
        // A narrow tensor (all ~unit) needs fewer.
        let narrow = vec![Fp8::quantize(1.0), Fp8::quantize(-1.5), Fp8::quantize(0.75)];
        assert!(ozaki_int8_limbs_fp8(&narrow) <= 2, "narrow fp8 tensor needs <=2 slices");
    }

    // Box-Muller standard normal from a uniform rng (no rand_distr dep).
    fn randn<R: Rng>(rng: &mut R) -> f64 {
        let u1: f64 = rng.gen_range(1e-12..1.0);
        let u2: f64 = rng.gen_range(0.0..1.0);
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    fn fp8_activation<R: Rng>(n_row_vars: usize, n_col_vars: usize, std: f64, rng: &mut R) -> Matrix<Fr> {
        let evals: Vec<Fr> = (0..(1usize << (n_row_vars + n_col_vars)))
            .map(|_| crate::fp8::Fp8::quantize(randn(rng) * std).to_field::<Fr>())
            .collect();
        Matrix::new(evals, n_row_vars, n_col_vars)
    }

    fn fp8_weight<R: Rng>(k: usize, n: usize, rng: &mut R) -> Vec<crate::fp8::Fp8> {
        let std = 1.0 / (k as f64).sqrt(); // ~ 1/sqrt(fan_in)
        (0..k * n).map(|_| crate::fp8::Fp8::quantize(randn(rng) * std)).collect()
    }

    /// A2 report: real slice count for representative fp8 operands at the
    /// actual Llama-3.2-1B matmul shapes. `cargo test --lib -- --ignored
    /// --nocapture a2_slice_count_report`.
    #[test]
    #[ignore]
    fn a2_slice_count_report() {
        let mut rng = test_rng();
        // seq kept small (limb count is per-entry magnitude, shape-independent).
        let seq_vars = 3usize; // 8 tokens
        println!("=== A2: Ozaki-I slice counts, representative fp8 operands, Llama-3.2-1B shapes ===");
        println!("{:<16} {:>10} {:>10}", "matmul", "act limbs", "wgt limbs");
        // (name, k_vars, n_vars, activation std)
        let cases = [
            ("q/kv/o-proj", 11, 11, 1.0), // K=2048
            ("mlp gate/up", 11, 13, 1.0), // K=2048 N=8192
            ("mlp down", 13, 11, 1.0),    // K=8192 (largest contraction)
        ];
        for (name, k_vars, n_vars, std) in cases {
            let a = fp8_activation(seq_vars, k_vars, std, &mut rng);
            let w = fp8_weight(1 << k_vars, 1 << n_vars, &mut rng);
            println!(
                "{:<16} {:>10} {:>10}",
                name,
                ozaki_int8_limbs(&a.evals),
                ozaki_int8_limbs_fp8(&w)
            );
        }
        println!("Read: forward operands are fp8 (dynamic range ~2^18 on the 2^-9 grid) =>");
        println!("      typically >1 slice. Backward grads (stacked unscales) measured live");
        println!("      via ZKML_OZAKI_STATS in the faithful-prover bench (A2 dynamic path).");
    }

    #[test]
    fn ozaki_route_matches_fp8_weight_witness() {
        // The A3 seam for the fp8-weight path: materialize W to field and run
        // ozaki_int8_gemm; must equal the default fp8-byte fast path bit-for-bit.
        use crate::fp8::Fp8;
        use crate::matmul::{matmul_fp8_weight_witness, matmul_fp8_weight_t_witness};
        let mut rng = test_rng();
        let (n_row, n_k, n_out) = (2usize, 3usize, 2usize); // rows×k, k×out
        let a = fp8_activation(n_row, n_k, 1.0, &mut rng);
        // Weight for the straight path: (k × out) row-major fp8.
        let w: Vec<Fp8> = (0..(1 << (n_k + n_out))).map(|_| Fp8::quantize(randn(&mut rng) * 0.5)).collect();
        let want = matmul_fp8_weight_witness(&a, &w, n_k, n_out);
        let w_field: Vec<Fr> = w.iter().map(|q| q.to_field::<Fr>()).collect();
        let got = ozaki_int8_gemm(&a, &Matrix::new(w_field, n_k, n_out));
        assert_eq!(got.evals, want.evals, "ozaki route must equal fp8 witness");

        // Transposed path: W is (out × k); route transposes to (k × out).
        let wt: Vec<Fp8> = (0..(1 << (n_out + n_k))).map(|_| Fp8::quantize(randn(&mut rng) * 0.5)).collect();
        let want_t = matmul_fp8_weight_t_witness(&a, &wt, n_out, n_k);
        let wt_field: Vec<Fr> = wt.iter().map(|q| q.to_field::<Fr>()).collect();
        let wt_t = crate::transpose::transpose_evals(&wt_field, n_out, n_k);
        let got_t = ozaki_int8_gemm(&a, &Matrix::new(wt_t, n_k, n_out));
        assert_eq!(got_t.evals, want_t.evals, "ozaki route must equal fp8 wᵀ witness");
    }

    #[test]
    fn balanced_limbs_reconstruct_exactly() {
        // The decomposition is exact and every digit fits i8.
        for &x in &[0i64, 1, -1, 127, 128, -128, -129, 255, 256, -100_000, 1 << 50, -(1 << 50)] {
            let l = balanced_limb_count(x.unsigned_abs());
            let limbs = to_balanced_limbs(x, l);
            let mut acc = 0i128;
            for (i, &d) in limbs.iter().enumerate() {
                assert!((-128..=127).contains(&(d as i64)), "digit {d} out of i8 range");
                acc += (d as i128) * 256i128.pow(i as u32);
            }
            assert_eq!(acc, x as i128, "balanced base-256 must reconstruct {x}");
        }
    }
}
