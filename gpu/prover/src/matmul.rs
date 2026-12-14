//! GKR-style matmul argument: proves a claimed evaluation of C = A*B at a
//! random point reduces (via sumcheck over the contraction dimension) to
//! two PCS-opened evaluations of the *committed* A and B matrices, without
//! the verifier ever seeing A, B, or C in full.
//!
//! Matrix convention (shared with `pcs.rs`): evaluations are stored
//! row-major, `index = col + row * num_cols`, i.e. column variables occupy
//! the low-order (first) bits and row variables the high-order (later)
//! bits of a `DenseMultilinearExtension` point -- so `A`'s columns and
//! `B`'s rows are both the contraction dimension `k`.

use crate::pcs::{self, eq_evals, EvalProof, MatrixCommitment, PcsError, PcsParams};
use crate::sumcheck::{self, SumcheckError, SumcheckProof};
use crate::transcript::Transcript;
use ark_ec::CurveGroup;
use ark_ff::PrimeField;
use ark_poly::{DenseMultilinearExtension, MultilinearExtension};
use rayon::prelude::*;

// **`Matrix` MOVED to `zkml_reduction::matmul`** (TCB_SPLIT_MAP.md step 2c),
// with its one inherent impl — which is the whole of it, so this move pays no
// extension-trait tax. It crossed because `stark::attn::base::verify_matmul_public_b`
// takes the PUBLIC operand as a `Matrix` and recomputes its restriction instead
// of reading a prover-supplied `b_final`: the type is in the auditor's signature
// set. The row-major `index = col + row·2^n_col_vars` layout is itself `S` — a
// claim point means nothing unless both parties index the same way.
pub use zkml_reduction::matmul::Matrix;

/// Plain (unproven) matrix multiply, used by the prover to compute the
/// witness and by tests as an independent source of truth.
///
/// Fast path: quantized-grid entries (FP8/BF16/wide dyadic) are small
/// signed integers embedded in the field, so C can be computed entirely
/// in i128 -- one Montgomery reduction per input entry (O(n^2)) and one
/// conversion per output entry, instead of a Montgomery mul per inner-
/// loop step (O(n^3)). Falls back to the field path whenever any entry
/// is not a small integer or the accumulator bound could overflow.
pub fn matmul<F: PrimeField>(a: &Matrix<F>, b: &Matrix<F>) -> Matrix<F> {
    if crate::ozaki_int8::stats_enabled() {
        crate::ozaki_int8::record_sized("matmul.a", a.evals.len(), crate::ozaki_int8::ozaki_int8_limbs(&a.evals));
        crate::ozaki_int8::record_sized("matmul.b", b.evals.len(), crate::ozaki_int8::ozaki_int8_limbs(&b.evals));
    }
    // CHOKEPOINT (full-GPU-resident witness): under ZKML_GPU_RESIDENT +
    // cuda_kernels the Ozaki int8 GEMM + limb-recombine run ENTIRELY on device
    // (int32 planes never memcpy to host) and the recombined witness stays
    // resident to feed the restrict. Drop-in returns host here (Stage-2
    // validation); the integrator threads the resident handle into the restrict
    // (see gpu_ntt::ozaki_gemm_recombine_restrict_dev). `None` (wide field / CUDA
    // error / default non-cuda build) → keep the existing path, so the default
    // build is byte-identical.
    //
    // `witness.gemm`: the exact-integer field GEMM the prover computes to build the
    // witness (the #17 integer engine, CPU today). This is precisely the cost
    // Ozaki-I would move onto int8 tensor cores; profiling it separates the
    // in-field GEMM tax from the non-GEMM witness work. Zero-cost when profiling
    // is off; prove-side uses the sum-check reductions, not this path.
    //
    // **The Ozaki/resident branches sit INSIDE the timer.** They used to return
    // above it, so `witness.gemm` read 0.0 ms in every `ZKML_OZAKI*` arm of the
    // 2026-08-19 box A/B — the two arms under study were the only ones in the
    // suite with no GEMM leaf at all (OZAKI_HEAD_BWD_DECOMP.md §1a). The grad
    // route kept its leaf only because it intercepts inside `matmul_field`,
    // which is already inside this closure.
    crate::profile::timed("witness.gemm", || {
        if crate::sumcheck_ext::resident_enabled() {
            if let Some(c) = crate::ozaki_int8::ozaki_int8_gemm_resident(a, b) {
                return c;
            }
        }
        // HEAD GATE: vocab-width outputs stay on the incumbent integer engine —
        // that is where Ozaki-I's whole measured penalty lives. See
        // `ozaki_int8::head_gated`.
        if crate::ozaki_int8::ozaki_enabled()
            && !crate::ozaki_int8::head_gated(a.n_row_vars, b.n_col_vars)
        {
            return crate::ozaki_int8::ozaki_int8_gemm(a, b);
        }
        matmul_int(a, b).unwrap_or_else(|| matmul_field(a, b))
    })
}

/// Plain (unproven) A·Bᵀ with `b` given as (out × k) row-major, i.e.
/// C[i,f] = Σ_c A[i,c]·B[f,c]. The backward-witness contractions are all of
/// this shape (grad·Wᵀ legs, P·V with V stored row-major): both operands are
/// read along contiguous rows, so the integer engine (#17) runs cache-friendly
/// dot products with no transpose materialization. Bit-identical to
/// transpose-then-`matmul`; falls back to the field path off the grid.
pub fn matmul_t<F: PrimeField>(a: &Matrix<F>, b: &Matrix<F>) -> Matrix<F> {
    if crate::ozaki_int8::stats_enabled() {
        crate::ozaki_int8::record_sized("matmul_t.a", a.evals.len(), crate::ozaki_int8::ozaki_int8_limbs(&a.evals));
        crate::ozaki_int8::record_sized("matmul_t.b", b.evals.len(), crate::ozaki_int8::ozaki_int8_limbs(&b.evals));
    }
    // CHOKEPOINT (full-GPU-resident witness): as in `matmul`, but b is (out × k),
    // so transpose to (k × out) before the resident Ozaki GEMM. Byte-identical
    // default build (resident off / non-cuda → `None`).
    // (Ozaki/resident branches inside the timer — see `matmul`.)
    crate::profile::timed("witness.gemm", || {
        if crate::sumcheck_ext::resident_enabled() {
            let b_t = crate::transpose::transpose_evals(&b.evals, b.n_row_vars, b.n_col_vars);
            if let Some(c) =
                crate::ozaki_int8::ozaki_int8_gemm_resident(a, &Matrix::new(b_t, b.n_col_vars, b.n_row_vars))
            {
                return c;
            }
        }
        // HEAD GATE (see `ozaki_int8::head_gated`); output is n_i × n_out.
        if crate::ozaki_int8::ozaki_enabled()
            && !crate::ozaki_int8::head_gated(a.n_row_vars, b.n_row_vars)
        {
            // b is (out × k); transpose to (k × out) then run the int8-limb GEMM.
            let b_t = crate::transpose::transpose_evals(&b.evals, b.n_row_vars, b.n_col_vars);
            return crate::ozaki_int8::ozaki_int8_gemm(a, &Matrix::new(b_t, b.n_col_vars, b.n_row_vars));
        }
        matmul_t_inner(a, b)
    })
}
fn matmul_t_inner<F: PrimeField>(a: &Matrix<F>, b: &Matrix<F>) -> Matrix<F> {
    assert_eq!(a.n_col_vars, b.n_col_vars, "contraction dimension mismatch (b is out × k)");
    let fallback = |a: &Matrix<F>, b: &Matrix<F>| {
        let b_t = crate::transpose::transpose_evals(&b.evals, b.n_row_vars, b.n_col_vars);
        matmul_field(a, &Matrix::new(b_t, b.n_col_vars, b.n_row_vars))
    };
    let (n_i, n_k, n_f) = (1usize << a.n_row_vars, 1usize << a.n_col_vars, 1usize << b.n_row_vars);
    let Some((a_int, a_max, s_a)) = to_small_ints(&a.evals) else {
        return fallback(a, b);
    };
    let Some((b_int, b_max, s_b)) = to_small_ints(&b.evals) else {
        return fallback(a, b);
    };
    // Overflow guard: |sum| <= max|A| * max|B| * n_k < 2^126.
    if (a_max as u128)
        .checked_mul(b_max as u128)
        .and_then(|p| p.checked_mul(n_k as u128))
        .filter(|&bound| bound < (1u128 << 126))
        .is_none()
    {
        return fallback(a, b);
    }
    let unscale = crate::wide::pow2::<F>(-((s_a + s_b) as i32));
    let evals: Vec<F> = (0..n_i * n_f)
        .into_par_iter()
        .map(|idx| {
            let (i, f) = (idx / n_f, idx % n_f);
            let a_row = &a_int[i * n_k..(i + 1) * n_k];
            let b_row = &b_int[f * n_k..(f + 1) * n_k];
            let mut acc = 0i128;
            for (av, bv) in a_row.iter().zip(b_row.iter()) {
                acc += (*av as i128) * (*bv as i128);
            }
            i128_to_field::<F>(acc) * unscale
        })
        .collect();
    Matrix::new(evals, a.n_row_vars, b.n_row_vars)
}

/// Field-domain witness matmul. Parallel over output rows: each row of C
/// depends only on one row of A and all of B.
pub fn matmul_field<F: PrimeField>(a: &Matrix<F>, b: &Matrix<F>) -> Matrix<F> {
    assert_eq!(a.n_col_vars, b.n_row_vars, "contraction dimension mismatch");
    // Opt-in (ZKML_OZAKI_GRAD): route the off-grid field GEMM -- where the
    // backward gradient matmuls land -- through the balanced-residue int8-limb
    // path (GPU tensor cores under ZKML_OZAKI_GPU + a CUDA feature). Bit-
    // identical to the field GEMM below by the Z->F ring homomorphism. Guarded
    // on a <=64-bit field so wide-field callers (bn254) never take this path.
    // CHOKEPOINT (full-GPU-resident witness): the off-grid backward gradient GEMM
    // (balanced-residue int8 limbs) run resident — int8 GEMM + recombine on
    // device, planes never leave — under ZKML_GPU_RESIDENT + cuda_kernels. Guarded
    // ≤64-bit (Goldilocks; the device recombine is Goldilocks-only). Drop-in
    // returns host (Stage-2 validation). Byte-identical default build (resident
    // off / non-cuda → `None`). Placed before the `grad_route` opt-in so the
    // resident path wins when both are enabled.
    if F::MODULUS_BIT_SIZE <= 64 && crate::sumcheck_ext::resident_enabled() {
        if let Some(c) = crate::ozaki_grad::gemm_resident(a, b) {
            return c;
        }
    }
    if F::MODULUS_BIT_SIZE <= 64 && crate::ozaki_grad::grad_route_enabled() {
        return crate::ozaki_grad::ozaki_grad_gemm(a, b);
    }
    crate::backend::ensure_parallel_pool();
    let n_i = 1usize << a.n_row_vars;
    let n_k = 1usize << a.n_col_vars;
    let n_j = 1usize << b.n_col_vars;
    // CACHE-BLOCKED (PARALLEL_EFFICIENCY.md R3+R4). `k` in the middle re-streams
    // the whole of `B` once per output row — 1 TB of DRAM traffic for the 2 GiB
    // unembedding operand, which is 68% of the forward's GEMM work and the only
    // shape that misses the machine's parallel ceiling. Here a `n_k × jb` panel
    // of `B` serves `ib` rows before eviction, and the indexed output kills the
    // per-row alloc + unindexed-collect concatenation.
    //
    // BIT-IDENTICAL, not merely mathematically equal: each output element still
    // accumulates over `k` in ascending order inside a single panel pass, so the
    // sequence of `+=` per element is exactly the unblocked one.
    let (ib, jb) = crate::backend::gemm_blocks(n_i, n_j);
    let mut c_evals = vec![F::zero(); n_i * n_j];
    c_evals.par_chunks_mut(ib * n_j).enumerate().for_each(|(blk, c_blk)| {
        let i0 = blk * ib;
        let rows = c_blk.len() / n_j;
        for j0 in (0..n_j).step_by(jb) {
            let jw = jb.min(n_j - j0);
            for k in 0..n_k {
                let b_row = &b.evals[k * n_j + j0..k * n_j + j0 + jw];
                for i in 0..rows {
                    let a_ik = a.evals[k + (i0 + i) * n_k];
                    if a_ik.is_zero() {
                        continue;
                    }
                    let c_row = &mut c_blk[i * n_j + j0..i * n_j + j0 + jw];
                    for (r, bv) in c_row.iter_mut().zip(b_row) {
                        *r += a_ik * *bv;
                    }
                }
            }
        }
    });
    Matrix::new(c_evals, a.n_row_vars, b.n_col_vars)
}

/// Interpret a field element as a small signed integer: `x` itself or
/// `-x` must fit in 62 bits (both checked via the canonical bigint, i.e.
/// after Montgomery reduction). Values not near 0 or p decline.
fn as_small_int<F: PrimeField>(x: &F) -> Option<i64> {
    fn fits_62(limbs: &[u64]) -> Option<i64> {
        if limbs[0] < (1u64 << 62) && limbs[1..].iter().all(|&l| l == 0) {
            Some(limbs[0] as i64)
        } else {
            None
        }
    }
    if let Some(v) = fits_62(x.into_bigint().as_ref()) {
        return Some(v);
    }
    fits_62((-*x).into_bigint().as_ref()).map(|v| -v)
}

/// Extract all entries as small signed integers times a common 2^-s
/// (quantized tensors live on dyadic grids: fractional values embed via
/// the field inverse-of-two, so plain bigint inspection sees huge
/// elements -- scaling by 2^s makes them small again). Recovers the grid
/// by consensus probing (any s from 0 to ~120: gradients stack per-leg
/// unscales), renormalizes by the common trailing-zero factor, and returns
/// (ints, max_abs, effective_scale) with entry = int * 2^-scale.

/// Witness matmul with a STATIC FP8 weight side, reading the weight's
/// packed bytes through a 256-entry integer table instead of
/// materializing 32-byte field elements (run-13 finding: at 1-row
/// decode shapes, per-call weight `to_field` conversion WAS wit.matmul
/// -- 16.7M conversions and 512MB of writes per MLP projection call).
/// FP8 values are exact dyadics m*2^k with k >= -9, so the table holds
/// each byte's signed integer at the fixed 2^-9 grid; the A side comes
/// from `to_small_ints` as usual, products accumulate in i128, and each
/// OUTPUT element pays the single field conversion. Falls back to the
/// generic path when A declines the small-int grid.
/// The 256-entry signed-integer table mapping each FP8 bit pattern to its
/// value on the 2^-9 grid (FP8 min exponent): `table[b] = m << (k+9)`,
/// signed. Shared by the CPU integer matmul and the GPU int64 GEMV.
fn fp8_int_table() -> [i64; 256] {
    use crate::dyadic::Dyadic;
    let mut table = [0i64; 256];
    for (b, slot) in table.iter_mut().enumerate() {
        let (sign, m, k) = <crate::fp8::Fp8 as Dyadic>::from_bits(b as u32).dyadic();
        debug_assert!(k >= -9, "FP8 exponent below the 2^-9 grid");
        let v = (m as i64) << (k + 9);
        *slot = if sign { -v } else { v };
    }
    table
}

pub fn matmul_fp8_weight_witness<F: PrimeField>(
    a: &Matrix<F>,
    w_fp8: &[crate::fp8::Fp8],
    n_k_vars: usize,
    n_out_vars: usize,
) -> Matrix<F> {
    if crate::ozaki_int8::stats_enabled() {
        crate::ozaki_int8::record_sized("fp8w.a", a.evals.len(), crate::ozaki_int8::ozaki_int8_limbs(&a.evals));
        crate::ozaki_int8::record_sized("fp8w.w", w_fp8.len(), crate::ozaki_int8::ozaki_int8_limbs_fp8(w_fp8));
    }
    // CHOKEPOINT (full-GPU-resident witness): materialize the fp8 weight to field
    // (k × out) and run the resident Ozaki GEMM. Byte-identical default build
    // (resident off / non-cuda → `None`).
    // (Ozaki/resident branches inside the timer — see `matmul`.)
    crate::profile::timed("witness.gemm", || {
        if crate::sumcheck_ext::resident_enabled() {
            let w_evals: Vec<F> = w_fp8.par_iter().map(|q| q.to_field::<F>()).collect();
            if let Some(c) =
                crate::ozaki_int8::ozaki_int8_gemm_resident(a, &Matrix::new(w_evals, n_k_vars, n_out_vars))
            {
                return c;
            }
        }
        // HEAD GATE (see `ozaki_int8::head_gated`); output is n_i × out.
        if crate::ozaki_int8::ozaki_enabled()
            && !crate::ozaki_int8::head_gated(a.n_row_vars, n_out_vars)
        {
            // Materialize the fp8 weight to field (k × out) and run the int8-limb
            // GEMM. Bit-identical to the fp8-byte fast path (all exact integers).
            let w_evals: Vec<F> = w_fp8.par_iter().map(|q| q.to_field::<F>()).collect();
            return crate::ozaki_int8::ozaki_int8_gemm(a, &Matrix::new(w_evals, n_k_vars, n_out_vars));
        }
        matmul_fp8_weight_witness_inner(a, w_fp8, n_k_vars, n_out_vars)
    })
}
fn matmul_fp8_weight_witness_inner<F: PrimeField>(
    a: &Matrix<F>,
    w_fp8: &[crate::fp8::Fp8],
    n_k_vars: usize,
    n_out_vars: usize,
) -> Matrix<F> {
    use rayon::prelude::*;
    let (k_dim, out_dim) = (1usize << n_k_vars, 1usize << n_out_vars);
    assert_eq!(a.n_col_vars, n_k_vars, "contraction dim mismatch");
    assert_eq!(w_fp8.len(), k_dim * out_dim);

    let table = fp8_int_table();

    // Decode fast path (M=1): C[j] = sum_k a[k]*W[k,j] is a single exact
    // integer GEMV. Run it on the GPU's integer units over the resident
    // weight bytes -- reading each weight once as a byte, accumulating in
    // i64, one field unscale per output -- which is bit-identical to the
    // CPU integer path below but ~1000x cheaper than expanding every
    // weight to a 254-bit field element (the field-fold half-measure).
    // The i64 range guard mirrors the CPU overflow guard, tightened to
    // 2^62 so the accumulator stays exact in int64. Falls back to the
    // field fold (then the CPU path) when the guard/residency don't hold.
    if a.n_row_vars == 0 {
        let w_max = 480i64 << 9;
        if let Some((a_int, a_max, s_a)) = to_small_ints(&a.evals) {
            if (a_max as u128) * (w_max as u128) * (k_dim as u128) < (1u128 << 62) {
                if let Some(acc) = crate::backend::try_matmul_gemv_i64(w_fp8, k_dim, out_dim, &a_int, &table) {
                    let unscale: F = crate::wide::pow2(-((s_a + 9) as i32));
                    let evals: Vec<F> = acc
                        .par_iter()
                        .map(|&x| {
                            let mag = F::from(x.unsigned_abs()) * unscale;
                            if x < 0 { -mag } else { mag }
                        })
                        .collect();
                    return Matrix::new(evals, a.n_row_vars, n_out_vars);
                }
            }
        }
        // Fallback: the resident-weight field fold (still GPU, still
        // exact) -- the same sum_k a[k]*Fp8_field(w[k,j]) in the field.
        let p_evals = crate::backend::row_combine_dyadic(w_fp8, k_dim, out_dim, &a.evals);
        return Matrix::new(p_evals, a.n_row_vars, n_out_vars);
    }

    use crate::dyadic::Dyadic;
    let w_bytes: Vec<u8> = w_fp8.iter().map(|q| q.to_bits() as u8).collect();

    let fallback = |a: &Matrix<F>| {
        let w_evals: Vec<F> = w_fp8.par_iter().map(|q| q.to_field::<F>()).collect();
        matmul(a, &Matrix::new(w_evals, n_k_vars, n_out_vars))
    };
    let Some((a_int, a_max, s_a)) = to_small_ints(&a.evals) else {
        return fallback(a);
    };
    // Overflow guard: |sum| <= k_dim * a_max * w_max < 2^126.
    let w_max = 480i64 << 9;
    if (a_max as u128) * (w_max as u128) * (k_dim as u128) >= (1u128 << 126) {
        return fallback(a);
    }

    let rows = 1usize << a.n_row_vars;
    let unscale: F = crate::wide::pow2(-((s_a + 9) as i32));
    let evals: Vec<F> = (0..rows * out_dim)
        .into_par_iter()
        .map(|idx| {
            let (i, j) = (idx / out_dim, idx % out_dim);
            let a_row = &a_int[i * k_dim..(i + 1) * k_dim];
            let mut acc = 0i128;
            for (k, &av) in a_row.iter().enumerate() {
                if av != 0 {
                    acc += (av as i128) * (table[w_bytes[k * out_dim + j] as usize] as i128);
                }
            }
            let mag = F::from(acc.unsigned_abs()) * unscale;
            if acc < 0 { -mag } else { mag }
        })
        .collect();
    Matrix::new(evals, a.n_row_vars, n_out_vars)
}

/// Witness matmul against a TRANSPOSED static fp8 weight: C = A·Wᵀ with W
/// (out × k) row-major fp8, i.e. C[i,f] = Σ_c A[i,c]·W[f,c]. The backward
/// projection legs (grad·Wᵀ) contract against W's ROWS, which are contiguous
/// packed bytes -- so the integer engine (#17) reads the weight through the
/// 2^-9 grid table with perfect locality and skips both the 16.7M-element
/// field expansion and the transpose the field path would materialize.
/// Bit-identical to that field path; falls back to it when A's entries
/// leave the small-int grid or the i128 accumulator bound fails.
pub fn matmul_fp8_weight_t_witness<F: PrimeField>(
    a: &Matrix<F>,
    w_fp8: &[crate::fp8::Fp8],
    n_out_vars: usize,
    n_k_vars: usize,
) -> Matrix<F> {
    if crate::ozaki_int8::stats_enabled() {
        crate::ozaki_int8::record_sized("fp8w_t.a", a.evals.len(), crate::ozaki_int8::ozaki_int8_limbs(&a.evals));
        crate::ozaki_int8::record_sized("fp8w_t.w", w_fp8.len(), crate::ozaki_int8::ozaki_int8_limbs_fp8(w_fp8));
    }
    // (Ozaki branch inside the timer — see `matmul`.)
    crate::profile::timed("witness.gemm", || {
        // HEAD GATE (see `ozaki_int8::head_gated`); output is n_i × out.
        if crate::ozaki_int8::ozaki_enabled()
            && !crate::ozaki_int8::head_gated(a.n_row_vars, n_out_vars)
        {
            // W is (out × k) fp8; materialize + transpose to (k × out), then the
            // int8-limb GEMM. Bit-identical to the fp8-byte transposed fast path.
            let w_field: Vec<F> = w_fp8.par_iter().map(|q| q.to_field::<F>()).collect();
            let w_t = crate::transpose::transpose_evals(&w_field, n_out_vars, n_k_vars);
            return crate::ozaki_int8::ozaki_int8_gemm(a, &Matrix::new(w_t, n_k_vars, n_out_vars));
        }
        matmul_fp8_weight_t_witness_inner(a, w_fp8, n_out_vars, n_k_vars)
    })
}
fn matmul_fp8_weight_t_witness_inner<F: PrimeField>(
    a: &Matrix<F>,
    w_fp8: &[crate::fp8::Fp8],
    n_out_vars: usize,
    n_k_vars: usize,
) -> Matrix<F> {
    use crate::dyadic::Dyadic;
    let (k_dim, out_dim) = (1usize << n_k_vars, 1usize << n_out_vars);
    assert_eq!(a.n_col_vars, n_k_vars, "contraction dim mismatch");
    assert_eq!(w_fp8.len(), k_dim * out_dim);

    let fallback = |a: &Matrix<F>| {
        let w_field: Vec<F> = w_fp8.par_iter().map(|q| q.to_field::<F>()).collect();
        let w_t = crate::transpose::transpose_evals(&w_field, n_out_vars, n_k_vars);
        matmul(a, &Matrix::new(w_t, n_k_vars, n_out_vars))
    };
    let Some((a_int, a_max, s_a)) = to_small_ints(&a.evals) else {
        return fallback(a);
    };
    // Overflow guard: |sum| <= k_dim * a_max * w_max < 2^126.
    let w_max = 480i64 << 9;
    if (a_max as u128) * (w_max as u128) * (k_dim as u128) >= (1u128 << 126) {
        return fallback(a);
    }
    let table = fp8_int_table();
    let w_bytes: Vec<u8> = w_fp8.iter().map(|q| q.to_bits() as u8).collect();
    let rows = 1usize << a.n_row_vars;
    let unscale: F = crate::wide::pow2(-((s_a + 9) as i32));
    let evals: Vec<F> = (0..rows * out_dim)
        .into_par_iter()
        .map(|idx| {
            let (i, f) = (idx / out_dim, idx % out_dim);
            let a_row = &a_int[i * k_dim..(i + 1) * k_dim];
            let w_row = &w_bytes[f * k_dim..(f + 1) * k_dim];
            let mut acc = 0i128;
            for (av, wb) in a_row.iter().zip(w_row.iter()) {
                acc += (*av as i128) * (table[*wb as usize] as i128);
            }
            let mag = F::from(acc.unsigned_abs()) * unscale;
            if acc < 0 { -mag } else { mag }
        })
        .collect();
    Matrix::new(evals, a.n_row_vars, n_out_vars)
}

pub(crate) fn to_small_ints<F: PrimeField>(evals: &[F]) -> Option<(Vec<i64>, u64, u32)> {
    // Grid recovery: quantized tensors AND training gradients live on a common
    // dyadic grid 2^-s, but s ranges from 0 (fp8 mantissas) to ~100 (backward
    // legs stack per-leg 2^-s_w unscales on bf16/fp8 mantissa grids). Probe a
    // few nonzero entries for their minimal s (exact: repeated doubling until
    // the canonical bigint is small), take the max, then verify the whole
    // slice at that s -- raising s if verification finds a deeper entry.
    // NOTE on soundness: over a 64-bit field a single element "fits 62 bits"
    // spuriously with probability ~1/2 at ANY scale, so no per-element probe
    // is reliable. But ANY exact representation x = m * 2^-s is equally
    // correct for the integer matmul (the unscale is a field identity), so a
    // spurious CONSENSUS is harmless for exactness -- the probe only needs to
    // find a scale the whole slice verifies at. Consensus over up to 16
    // spread-out nonzero entries makes a wrong-scale stop ~2^-16 per step;
    // the full-slice verify catches the remainder and retries monotonically.
    //
    // **TAKE THE SMALLEST INTEGERS, NOT THE SMALLEST SCALE.** Exactness is not
    // the only thing that rides on the answer: `max_abs` sets the caller's
    // overflow guard AND the Ozaki-I balanced base-256 limb count, which is a
    // MULTIPLICATIVE cost (l_a*l_b int8 GEMMs and l_a*l_b output planes). On
    // Goldilocks the first-fit rule was systematically wrong there, and not by
    // chance: 2 has multiplicative order 192 mod p = 2^64 - 2^32 + 1, so
    // 2^-s = -2^(96-s) is ITSELF a small integer whenever 96-s < 62. A tensor on
    // the 2^-29 grid with |numerator| <= 2^20 -- the head's `grad_logits_prod`,
    // built as (q - onehot*2^20)*2^-29 -- therefore "fits" at s=0 as
    // -n*(2^35 - 8), max_abs 2^55: SEVEN limbs where the construction implies
    // THREE, and 35 limb-pair planes at the head shape where 15 suffice
    // (OZAKI_HEAD_BWD_DECOMP.md §4, and the 36.8 GiB device allocation is 2/3
    // of it). So scan every admissible scale and keep the one whose probe
    // magnitudes are SMALLEST. Any scale the whole slice verifies at is exact,
    // so this changes no value anywhere -- only how many bits carry it.
    const MAX_S: u32 = 120;
    let n = evals.len();
    let stride = (n / 16).max(1);
    let mut probes: Vec<F> = (0..n)
        .step_by(stride)
        .filter_map(|i| evals[i..].iter().find(|x| !x.is_zero()))
        .copied()
        .collect();
    // The s in [0, MAX_S] at which ALL probes fit 62 bits AND their magnitudes
    // are smallest; ties go to the smallest s. ~121 * 16 field doublings, i.e.
    // nothing against the full-slice pass below.
    let best_scale = |probes: &[F]| -> Option<u32> {
        let mut ys: Vec<F> = probes.to_vec();
        let mut best: Option<(u64, u32)> = None;
        for s in 0..=MAX_S {
            let mut m = 0u64;
            let fits = ys.iter().all(|y| match as_small_int(y) {
                Some(v) => {
                    m = m.max(v.unsigned_abs());
                    true
                }
                None => false,
            });
            if fits && best.is_none_or(|(bm, _)| m < bm) {
                best = Some((m, s));
            }
            ys.iter_mut().for_each(|y| {
                y.double_in_place();
            });
        }
        best.map(|(_, s)| s)
    };
    // First s >= lo at which ALL probes fit -- the pre-refinement rule, kept as
    // the RETRY driver (see below).
    let consensus = |probes: &[F], lo: u32| -> Option<u32> {
        let base = F::from(2u64).pow([lo as u64]);
        let mut ys: Vec<F> = probes.iter().map(|x| *x * base).collect();
        for s in lo..=MAX_S {
            if ys.iter().all(|y| as_small_int(y).is_some()) {
                return Some(s);
            }
            ys.iter_mut().for_each(|y| {
                y.double_in_place();
            });
        }
        None
    };
    let mut s = best_scale(&probes)?;
    let mut refining = true;
    let mut ints = loop {
        let scale = F::from(2u64).pow([s as u64]);
        let res: Result<Vec<i64>, F> = evals
            .par_iter()
            .map(|x| {
                let y = *x * scale;
                as_small_int(&y).ok_or(*x)
            })
            .collect();
        match res {
            Ok(ints) => break ints,
            Err(deep) => {
                probes.push(deep);
                // The magnitude-minimising pick is a HEURISTIC over <=16 probes:
                // it can name a scale the whole slice does not verify at. Each
                // verify miss costs a full O(n) pass, and re-refining could take
                // one for each of 121 candidates -- an unbounded worst case on a
                // 268M-element operand, in exchange for a limb count. So:
                // ONE refinement attempt, then the monotone first-fit rule that
                // shipped before, which converges in one step in practice.
                s = if refining {
                    refining = false;
                    consensus(&probes, 0)?
                } else {
                    consensus(&probes, s + 1)?
                };
            }
        }
    };
    // Common power-of-two factor from overshooting the grid: shift it
    // out so the accumulator bound sees the tightest integers.
    let t = ints
        .par_iter()
        .filter(|v| **v != 0)
        .map(|v| v.trailing_zeros())
        .min()
        .unwrap_or(0)
        .min(s);
    if t > 0 {
        ints.par_iter_mut().for_each(|v| *v >>= t);
    }
    let max_abs = ints.par_iter().map(|v| v.unsigned_abs()).max().unwrap_or(0);
    Some((ints, max_abs, s - t))
}

fn i128_to_field<F: PrimeField>(v: i128) -> F {
    if v >= 0 {
        F::from(v as u128)
    } else {
        -F::from(v.unsigned_abs())
    }
}

/// Integer-domain witness matmul. `None` = caller must use the field path.
///
/// **`pub` since 2026-08-31**: the RESIDENT host witness GEMM
/// (`gpu_pipeline::witness_gemm_scaled`) called `matmul_field` directly — the
/// FIELD engine, one Montgomery mul per MAC — even though every forward operand
/// is on the small-integer grid and this engine is bit-identical there. MEASURED
/// 4.755x over that leaf at L=4 seq 512 real 1B widths
/// (`full_zkp_training@12c5badc:bench_logs/int8gemm_ab_L4/`), and 2.40-2.57x on the isolated projection
/// shapes with the `to_small_ints` scan charged (`examples/acc_width_probe.rs`,
/// 6 threads, rows=128). Per shape the win runs 3.3-7.8x; it is SMALLEST on the
/// 2^28-output unembed, and that was once read as 1.33x at L=1 seq 128, which is
/// a ROW-COUNT artefact of `backend::gemm_blocks` (M=128 is one block row), not a
/// property of the shape. It is exposed rather
/// than reached through `matmul` because `matmul` wraps its own
/// `profile::timed("witness.gemm")` leaf and re-dispatches the `ZKML_OZAKI` /
/// resident arms, both of which the caller is already inside.
///
/// FORMAT-INDEPENDENT: the grid comes from `to_small_ints`, not from fp8. An
/// int8 operand would take exactly this path with a smaller `max_abs`.
pub fn matmul_int<F: PrimeField>(a: &Matrix<F>, b: &Matrix<F>) -> Option<Matrix<F>> {
    assert_eq!(a.n_col_vars, b.n_row_vars, "contraction dimension mismatch");
    let (b_int, b_max, s_b) = to_small_ints(&b.evals)?;
    matmul_int_pre(a, &b_int, b_max, s_b, b.n_col_vars)
}

/// [`matmul_int`] with **B's `to_small_ints` form supplied by the caller**.
///
/// # Why this seam exists — the one-row forward
///
/// `to_small_ints(B)` is O(|B|) over the WEIGHT (16.78 M elements for one MLP
/// projection, 268 M for the unembedding) and depends on NOTHING about A, so at
/// `n_i = 1` — a decode STEP — it *is* the GEMM's cost
/// (`kv-cache-generation-built.md` §6.2, measured). A caller that holds the same
/// B across many forwards can compute it ONCE and call this. The value is
/// BIT-IDENTICAL to `matmul_int`, because it is the same function applied to the
/// same bytes: this is a HOIST, not a re-derivation.
///
/// `b_int`/`b_max`/`s_b` must be exactly `to_small_ints(&b.evals)` for the B the
/// caller means. The one hazard is a MIS-KEYED memo — layer 0's limbs served to
/// layer 7 — which is why [`crate::gpu_pipeline::GpuPipeline`]'s cache keys on
/// `DeviceResident::id` (a per-pipeline monotonic counter, never reused) and
/// re-derives + compares under `debug_assertions` on every hit.
pub fn matmul_int_pre<F: PrimeField>(
    a: &Matrix<F>,
    b_int: &[i64],
    b_max: u64,
    s_b: u32,
    b_col_vars: usize,
) -> Option<Matrix<F>> {
    crate::backend::ensure_parallel_pool();
    let n_i = 1usize << a.n_row_vars;
    let n_k = 1usize << a.n_col_vars;
    let n_j = 1usize << b_col_vars;
    assert_eq!(b_int.len(), n_k * n_j, "matmul_int_pre: b shape");
    let (a_int, a_max, s_a) = to_small_ints(&a.evals)?;
    // Worst-case |accumulator| <= max|A| * max|B| * n_k; demand two spare
    // bits below i128::MAX so every intermediate sum stays representable.
    (a_max as u128)
        .checked_mul(b_max as u128)
        .and_then(|p| p.checked_mul(n_k as u128))
        .filter(|&bound| bound < (1u128 << 126))?;
    // C_int = (A*2^s_a)(B*2^s_b) = C * 2^(s_a+s_b): fold the un-scaling
    // into the per-output field conversion.
    let unscale = crate::wide::pow2::<F>(-((s_a + s_b) as i32));
    // Cache-blocked, same shape as `matmul_field` (see the note there). The i128
    // accumulators live in a per-task `ib × jb` tile rather than a full-size
    // buffer, so the temporary stays a few KiB instead of 2× the output.
    let (ib, jb0) = crate::backend::gemm_blocks(n_i, n_j);
    // **COLUMN-PARALLEL AT A SMALL ROW COUNT.** The chunking below is over output
    // ROWS, and `gemm_blocks` caps `ib` at `ceil(n_i/threads)` — so `ib == 1`
    // exactly when `n_i <= threads`, and at `n_i = 1` there is ONE chunk and the
    // whole GEMM runs on ONE thread (MEASURED 612 % CPU against 837 % for the
    // full-window arm, `kv-cache-generation-built.md` §6.1). A decode STEP is
    // that shape. So when the row axis cannot fill the pool, split the OUTPUT
    // COLUMNS instead and let the panels of one row run concurrently.
    //
    // BIT-IDENTICAL, and for the same reason the blocking itself is: every
    // output element still accumulates over `k` in ascending order inside a
    // single panel pass. Only the panel WIDTH and which thread owns it move.
    // (The integers are i128 and the overflow guard above bounds every partial
    // sum, so the accumulation is exact at any order — but the order is not in
    // fact changed, and the gate holds it at non-power-of-two pool sizes.)
    let threads = rayon::current_num_threads().max(1);
    let column_parallel = ib == 1 && n_i < threads;
    let jb = if column_parallel {
        jb0.min(n_j.div_ceil(threads.div_ceil(n_i))).max(1)
    } else {
        jb0
    };
    // One panel's accumulation: `rows × jw` of C, row-major, into `tile`.
    // ONE spelling for both schedules — the thing that must not fork is this.
    let acc = |tile: &mut [i128], i0: usize, rows: usize, j0: usize, jw: usize| {
        for k in 0..n_k {
            let b_row = &b_int[k * n_j + j0..k * n_j + j0 + jw];
            for i in 0..rows {
                let a_ik = a_int[k + (i0 + i) * n_k] as i128;
                if a_ik == 0 {
                    continue;
                }
                for (r, bv) in tile[i * jw..(i + 1) * jw].iter_mut().zip(b_row) {
                    *r += a_ik * *bv as i128;
                }
            }
        }
    };
    let mut c_evals = vec![F::zero(); n_i * n_j];
    if column_parallel {
        // `ib == 1`, so a row chunk IS one row and its panels are contiguous.
        c_evals.par_chunks_mut(n_j).enumerate().for_each(|(i0, c_row)| {
            c_row.par_chunks_mut(jb).enumerate().for_each(|(p, c_panel)| {
                let (j0, jw) = (p * jb, c_panel.len());
                let mut tile = vec![0i128; jw];
                acc(&mut tile, i0, 1, j0, jw);
                for (d, &v) in c_panel.iter_mut().zip(&tile) {
                    *d = i128_to_field::<F>(v) * unscale;
                }
            });
        });
    } else {
        c_evals.par_chunks_mut(ib * n_j).enumerate().for_each(|(blk, c_blk)| {
            let i0 = blk * ib;
            let rows = c_blk.len() / n_j;
            let mut tile = vec![0i128; rows * jb];
            for j0 in (0..n_j).step_by(jb) {
                let jw = jb.min(n_j - j0);
                tile[..rows * jw].fill(0);
                acc(&mut tile[..rows * jw], i0, rows, j0, jw);
                for i in 0..rows {
                    let dst = &mut c_blk[i * n_j + j0..i * n_j + j0 + jw];
                    for (d, &v) in dst.iter_mut().zip(&tile[i * jw..(i + 1) * jw]) {
                        *d = i128_to_field::<F>(v) * unscale;
                    }
                }
            }
        });
    }
    Some(Matrix::new(c_evals, a.n_row_vars, b_col_vars))
}

/// Fix the first `low_point.len()` (low-order) variables of an evaluation
/// vector. Same restriction as `DenseMultilinearExtension::fix_variables`
/// but computed as one parallel eq-weighted contraction per output entry:
/// ark-poly's version clones the full vector and folds it sequentially,
/// which at weight-matrix scale (2^28 entries for a 2048x131072
/// unembedding) is seconds of single-threaded work per matmul proof.
fn fix_low_vars<F: PrimeField>(evals: &[F], n_high: usize, low_point: &[F]) -> Vec<F> {
    let low_len = 1usize << low_point.len();
    let weights = eq_evals(low_point);
    let n_out = 1usize << n_high;
    let combine = |k: usize| {
        let row = &evals[k * low_len..(k + 1) * low_len];
        let mut acc = F::zero();
        for (v, w) in row.iter().zip(weights.iter()) {
            acc += *w * v;
        }
        acc
    };
    // Serial below the threshold: decode restrictions are tiny (overhead-
    // bound rayon dispatch), same finding as the sumcheck. Bit-identical.
    if n_out >= crate::backend::par_min() {
        (0..n_out).into_par_iter().map(combine).collect()
    } else {
        (0..n_out).map(combine).collect()
    }
}

/// Fix the last `high_point.len()` (high-order) variables of an evaluation
/// vector, returning the evaluations of the resulting lower-arity
/// polynomial. Complements `DenseMultilinearExtension::fix_variables`,
/// which only fixes the first (low-order) variables.
fn fix_high_vars<F: PrimeField>(evals: &[F], n_low: usize, high_point: &[F]) -> Vec<F> {
    let low_len = 1usize << n_low;
    let weights = eq_evals(high_point);
    // Each output entry is an independent weighted sum down its column.
    // Serial below the threshold (decode M=1 => empty high_point => copy;
    // rayon dispatch dominates). Bit-identical.
    let combine = |j: usize| {
        let mut acc = F::zero();
        for (h, w) in weights.iter().enumerate() {
            acc += *w * evals[h * low_len + j];
        }
        acc
    };
    if low_len >= crate::backend::par_min() {
        (0..low_len).into_par_iter().map(combine).collect()
    } else {
        (0..low_len).map(combine).collect()
    }
}

#[derive(Clone, Debug)]
pub struct MatmulProof<F: PrimeField> {
    pub sumcheck_proof: SumcheckProof<F>,
    pub c_eval: F,
    pub c_eval_proof: EvalProof<F>,
    pub a_final_eval: F,
    pub b_final_eval: F,
    pub a_eval_proof: EvalProof<F>,
    pub b_eval_proof: EvalProof<F>,
}

/// The B (weight) side of the argument: field evaluations, or packed FP8
/// bits served through the dyadic backend (GPU-expanded restriction and
/// opening for large matrices; results are bit-identical, so the proof
/// and transcript do not depend on which representation the prover held).
enum WeightSide<'a, F: PrimeField> {
    Field(&'a Matrix<F>),
    Fp8 { bits: &'a [crate::fp8::Fp8], n_row_vars: usize, n_col_vars: usize },
}

impl<F: PrimeField> WeightSide<'_, F> {
    fn n_row_vars(&self) -> usize {
        match self {
            WeightSide::Field(m) => m.n_row_vars,
            WeightSide::Fp8 { n_row_vars, .. } => *n_row_vars,
        }
    }
    fn n_col_vars(&self) -> usize {
        match self {
            WeightSide::Field(m) => m.n_col_vars,
            WeightSide::Fp8 { n_col_vars, .. } => *n_col_vars,
        }
    }
    /// g(k) = B(r_j, k): fix B's col (low) vars to r_j.
    fn restrict_cols(&self, r_j: &[F]) -> Vec<F> {
        match self {
            WeightSide::Field(m) => fix_low_vars(&m.evals, m.n_row_vars, r_j),
            WeightSide::Fp8 { bits, n_row_vars, n_col_vars } => {
                crate::backend::col_combine_dyadic(bits, 1usize << n_row_vars, 1usize << n_col_vars, &eq_evals(r_j))
            }
        }
    }
    fn open(&self, point: &[F]) -> (F, EvalProof<F>) {
        match self {
            WeightSide::Field(m) => pcs::open(&m.evals, m.n_row_vars, m.n_col_vars, point),
            WeightSide::Fp8 { bits, n_row_vars, n_col_vars } => {
                pcs::open_dyadic(bits, *n_row_vars, *n_col_vars, point)
            }
        }
    }
}

/// Absorbs A, B, C's commitments into the transcript (binding the
/// challenge to everything the prover could otherwise adaptively choose),
/// then draws the random evaluation point for C and proves C = A*B
/// against all three *committed* matrices.
pub fn prove<F: PrimeField, G: CurveGroup<ScalarField = F>>(
    a: &Matrix<F>,
    b: &Matrix<F>,
    c: &Matrix<F>,
    a_commitment: &MatrixCommitment<G>,
    b_commitment: &MatrixCommitment<G>,
    c_commitment: &MatrixCommitment<G>,
    transcript: &mut Transcript,
) -> (Vec<F>, Vec<F>, MatmulProof<F>) {
    prove_inner(a, WeightSide::Field(b), c, a_commitment, b_commitment, c_commitment, transcript)
}

/// `prove` with the weight matrix held as packed FP8 bits instead of
/// field evaluations: its two full-matrix passes (the r_j restriction and
/// the PCS opening) run through the dyadic backend, GPU-served for large
/// weights, without ever materializing the field matrix.
#[allow(clippy::too_many_arguments)]
pub fn prove_fp8_weight<F: PrimeField, G: CurveGroup<ScalarField = F>>(
    a: &Matrix<F>,
    b_bits: &[crate::fp8::Fp8],
    b_n_row_vars: usize,
    b_n_col_vars: usize,
    c: &Matrix<F>,
    a_commitment: &MatrixCommitment<G>,
    b_commitment: &MatrixCommitment<G>,
    c_commitment: &MatrixCommitment<G>,
    transcript: &mut Transcript,
) -> (Vec<F>, Vec<F>, MatmulProof<F>) {
    assert_eq!(b_bits.len(), 1usize << (b_n_row_vars + b_n_col_vars));
    prove_inner(
        a,
        WeightSide::Fp8 { bits: b_bits, n_row_vars: b_n_row_vars, n_col_vars: b_n_col_vars },
        c,
        a_commitment,
        b_commitment,
        c_commitment,
        transcript,
    )
}

fn prove_inner<F: PrimeField, G: CurveGroup<ScalarField = F>>(
    a: &Matrix<F>,
    b: WeightSide<'_, F>,
    c: &Matrix<F>,
    a_commitment: &MatrixCommitment<G>,
    b_commitment: &MatrixCommitment<G>,
    c_commitment: &MatrixCommitment<G>,
    transcript: &mut Transcript,
) -> (Vec<F>, Vec<F>, MatmulProof<F>) {
    pcs::absorb_commitment(transcript, a_commitment);
    pcs::absorb_commitment(transcript, b_commitment);
    pcs::absorb_commitment(transcript, c_commitment);

    let r_j: Vec<F> = (0..b.n_col_vars()).map(|_| transcript.challenge_field_element()).collect();
    let r_i: Vec<F> = (0..a.n_row_vars).map(|_| transcript.challenge_field_element()).collect();

    // f(k) = A(k, r_i): fix A's row (high) vars to r_i, leave col (k) vars free.
    let f_evals = crate::profile::timed("mm.restrict_a", || fix_high_vars(&a.evals, a.n_col_vars, &r_i));
    let f_mle = DenseMultilinearExtension::from_evaluations_vec(a.n_col_vars, f_evals);

    // g(k) = B(r_j, k): fix B's col (low) vars to r_j, leave row (k) vars free.
    let g_mle = crate::profile::timed("mm.restrict_b", || {
        DenseMultilinearExtension::from_evaluations_vec(b.n_row_vars(), b.restrict_cols(&r_j))
    });

    let point_c: Vec<F> = r_j.iter().chain(r_i.iter()).cloned().collect();

    let (sumcheck_sum, sumcheck_proof, k_point, a_final_eval, b_final_eval) =
        crate::profile::timed("mm.rounds", || sumcheck::prove(&f_mle, &g_mle, transcript));

    let (c_eval, c_eval_proof) = pcs::open(&c.evals, c.n_row_vars, c.n_col_vars, &point_c);
    debug_assert_eq!(
        sumcheck_sum, c_eval,
        "C must actually equal A*B for an honest prover"
    );

    let a_open_point: Vec<F> = k_point.iter().chain(r_i.iter()).cloned().collect();
    let (a_check, a_eval_proof) = pcs::open(&a.evals, a.n_row_vars, a.n_col_vars, &a_open_point);
    debug_assert_eq!(a_check, a_final_eval);

    let b_open_point: Vec<F> = r_j.iter().chain(k_point.iter()).cloned().collect();
    let (b_check, b_eval_proof) = crate::profile::timed("mm.open_b", || b.open(&b_open_point));
    debug_assert_eq!(b_check, b_final_eval);

    (
        r_j,
        r_i,
        MatmulProof { sumcheck_proof, c_eval, c_eval_proof, a_final_eval, b_final_eval, a_eval_proof, b_eval_proof },
    )
}

#[derive(Debug, PartialEq, Eq)]
pub enum MatmulError {
    Sumcheck(SumcheckError),
    FinalEvalMismatch,
    APcs(PcsError),
    BPcs(PcsError),
    CPcs(PcsError),
}

// --- commit-nothing chaining (COMMIT_NOTHING_GKR_DESIGN.md, phase POC) ---
//
// The self-contained `prove`/`verify` above commit and open all three of A,
// B, C. In the GKR-chained form, the OUTPUT C is a virtual polynomial: its
// evaluation claim `(point, value)` is supplied by the downstream consumer,
// never committed or opened. The matmul relation sumcheck reduces that claim
// to (a) an input claim on A -- returned, to chain further upstream (A is the
// previous layer's virtual output, or a committed block-boundary/weight the
// caller checks) -- and (b) a claim on B, the weight, which stays committed
// and is opened here (later: accumulated into a terminal per-width open).
//
// This is the matmul layer of the backward claim walk. It is the same
// sumcheck as `prove_inner`; the only change is that the challenge point
// comes from the consumer instead of being drawn fresh, and A and C are
// never committed/opened. Soundness of the returned A-claim: the sumcheck
// binds `c_value` to `A(a_point)*B(b_point)`, B(b_point) is bound to the
// committed weight, so the prover-supplied `a_final` is pinned by the
// product check.

/// An evaluation claim on a (possibly virtual) multilinear polynomial:
/// asserts `poly(point) == value`. Flows backward through the chained
/// arguments; the point convention matches the matrix's own
/// `[col_vars ++ row_vars]` opening order.
///
/// **MOVED to `zkml_reduction::matmul`** (TCB_SPLIT_MAP.md stratum 1): it is the
/// `S` datum every `verify_*` signature in the repo names, so it must be on the
/// auditor's side of the arrow before any of them can follow. Re-exported here,
/// so `crate::matmul::EvalClaim` still resolves everywhere.
pub use zkml_reduction::matmul::EvalClaim;

#[derive(Clone, Debug)]
pub struct ChainedMatmulProof<F: PrimeField> {
    pub sumcheck_proof: SumcheckProof<F>,
    pub a_final_eval: F,
    pub b_final_eval: F,
    pub b_eval_proof: EvalProof<F>,
}

/// Chained matmul with a field weight B. Consumes C's claim, returns A's
/// claim; C and A are never committed/opened, only B (the committed weight).
pub fn prove_chained<F: PrimeField, G: CurveGroup<ScalarField = F>>(
    a: &Matrix<F>,
    b: &Matrix<F>,
    c_claim: &EvalClaim<F>,
    b_commitment: &MatrixCommitment<G>,
    transcript: &mut Transcript,
) -> (EvalClaim<F>, ChainedMatmulProof<F>) {
    prove_chained_inner(a, WeightSide::Field(b), c_claim, b_commitment, transcript)
}

/// Chained matmul with a packed-FP8 weight (the model-weight case): the
/// weight restriction and opening run through the dyadic backend, exactly as
/// in `prove_fp8_weight`.
#[allow(clippy::too_many_arguments)]
pub fn prove_chained_fp8_weight<F: PrimeField, G: CurveGroup<ScalarField = F>>(
    a: &Matrix<F>,
    b_bits: &[crate::fp8::Fp8],
    b_n_row_vars: usize,
    b_n_col_vars: usize,
    c_claim: &EvalClaim<F>,
    b_commitment: &MatrixCommitment<G>,
    transcript: &mut Transcript,
) -> (EvalClaim<F>, ChainedMatmulProof<F>) {
    assert_eq!(b_bits.len(), 1usize << (b_n_row_vars + b_n_col_vars));
    prove_chained_inner(
        a,
        WeightSide::Fp8 { bits: b_bits, n_row_vars: b_n_row_vars, n_col_vars: b_n_col_vars },
        c_claim,
        b_commitment,
        transcript,
    )
}

fn prove_chained_inner<F: PrimeField, G: CurveGroup<ScalarField = F>>(
    a: &Matrix<F>,
    b: WeightSide<'_, F>,
    c_claim: &EvalClaim<F>,
    b_commitment: &MatrixCommitment<G>,
    transcript: &mut Transcript,
) -> (EvalClaim<F>, ChainedMatmulProof<F>) {
    assert_eq!(a.n_col_vars, b.n_row_vars(), "contraction dimension mismatch");
    assert_eq!(
        c_claim.point.len(),
        b.n_col_vars() + a.n_row_vars,
        "C claim point must be [col_vars(B) ++ row_vars(A)]"
    );
    // Only the committed weight is absorbed -- A and C are virtual.
    pcs::absorb_commitment(transcript, b_commitment);

    // The consumer's point on C is [r_j (B col vars) ++ r_i (A row vars)],
    // the same layout `prove_inner` built as `point_c`.
    let (r_j, r_i) = c_claim.point.split_at(b.n_col_vars());

    let f_evals = crate::profile::timed("mm.restrict_a", || fix_high_vars(&a.evals, a.n_col_vars, r_i));
    let f_mle = DenseMultilinearExtension::from_evaluations_vec(a.n_col_vars, f_evals);
    let g_mle = crate::profile::timed("mm.restrict_b", || {
        DenseMultilinearExtension::from_evaluations_vec(b.n_row_vars(), b.restrict_cols(r_j))
    });

    let (sumcheck_sum, sumcheck_proof, k_point, a_final_eval, b_final_eval) =
        crate::profile::timed("mm.rounds", || sumcheck::prove(&f_mle, &g_mle, transcript));
    debug_assert_eq!(sumcheck_sum, c_claim.value, "sumcheck must discharge the consumed C claim");

    let b_open_point: Vec<F> = r_j.iter().chain(k_point.iter()).cloned().collect();
    let (b_check, b_eval_proof) = crate::profile::timed("mm.open_b", || b.open(&b_open_point));
    debug_assert_eq!(b_check, b_final_eval);

    let a_point: Vec<F> = k_point.iter().chain(r_i.iter()).cloned().collect();
    (
        EvalClaim { point: a_point, value: a_final_eval },
        ChainedMatmulProof { sumcheck_proof, a_final_eval, b_final_eval, b_eval_proof },
    )
}

/// Verifier for `prove_chained*`: consumes C's claim, checks the sumcheck and
/// the (committed) B opening, and returns the reduced A claim for the caller
/// to chain upstream (or check against A's commitment at a block boundary).
pub fn verify_chained<G: CurveGroup>(
    c_claim: &EvalClaim<G::ScalarField>,
    n_k_vars: usize,
    b_commitment: &MatrixCommitment<G>,
    b_params: &PcsParams<G>,
    transcript: &mut Transcript,
    proof: &ChainedMatmulProof<G::ScalarField>,
) -> Result<EvalClaim<G::ScalarField>, MatmulError> {
    pcs::absorb_commitment(transcript, b_commitment);

    let n_col = b_commitment.n_col;
    let (r_j, r_i) = c_claim.point.split_at(n_col);

    let (k_point, expected_final) = sumcheck::verify(c_claim.value, n_k_vars, &proof.sumcheck_proof, transcript)
        .map_err(MatmulError::Sumcheck)?;
    if expected_final != proof.a_final_eval * proof.b_final_eval {
        return Err(MatmulError::FinalEvalMismatch);
    }

    let b_open_point: Vec<G::ScalarField> = r_j.iter().chain(k_point.iter()).cloned().collect();
    pcs::verify(b_params, b_commitment, &b_open_point, proof.b_final_eval, &proof.b_eval_proof)
        .map_err(MatmulError::BPcs)?;

    let a_point: Vec<G::ScalarField> = k_point.iter().chain(r_i.iter()).cloned().collect();
    Ok(EvalClaim { point: a_point, value: proof.a_final_eval })
}

/// `n_k_vars` and the row/col dimensions of A and B are public (they're
/// part of the model architecture, not the witness). Returns the random
/// point (r_j, r_i) C was evaluated at, so callers chaining further layers
/// downstream of C can reuse it if needed.
pub fn verify<G: CurveGroup>(
    a_commitment: &MatrixCommitment<G>,
    a_params: &PcsParams<G>,
    b_commitment: &MatrixCommitment<G>,
    b_params: &PcsParams<G>,
    c_commitment: &MatrixCommitment<G>,
    c_params: &PcsParams<G>,
    n_k_vars: usize,
    transcript: &mut Transcript,
    proof: &MatmulProof<G::ScalarField>,
) -> Result<(Vec<G::ScalarField>, Vec<G::ScalarField>), MatmulError> {
    pcs::absorb_commitment(transcript, a_commitment);
    pcs::absorb_commitment(transcript, b_commitment);
    pcs::absorb_commitment(transcript, c_commitment);

    let r_j: Vec<G::ScalarField> = (0..b_commitment.n_col).map(|_| transcript.challenge_field_element()).collect();
    let r_i: Vec<G::ScalarField> = (0..a_commitment.n_row).map(|_| transcript.challenge_field_element()).collect();

    let (k_point, expected_final) = sumcheck::verify(proof.c_eval, n_k_vars, &proof.sumcheck_proof, transcript)
        .map_err(MatmulError::Sumcheck)?;

    if expected_final != proof.a_final_eval * proof.b_final_eval {
        return Err(MatmulError::FinalEvalMismatch);
    }

    let point_c: Vec<G::ScalarField> = r_j.iter().chain(r_i.iter()).cloned().collect();
    pcs::verify(c_params, c_commitment, &point_c, proof.c_eval, &proof.c_eval_proof).map_err(MatmulError::CPcs)?;

    let a_open_point: Vec<G::ScalarField> = k_point.iter().chain(r_i.iter()).cloned().collect();
    pcs::verify(a_params, a_commitment, &a_open_point, proof.a_final_eval, &proof.a_eval_proof)
        .map_err(MatmulError::APcs)?;

    let b_open_point: Vec<G::ScalarField> = r_j.iter().chain(k_point.iter()).cloned().collect();
    pcs::verify(b_params, b_commitment, &b_open_point, proof.b_final_eval, &proof.b_eval_proof)
        .map_err(MatmulError::BPcs)?;

    Ok((r_j, r_i))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pcs::setup;
    use ark_bn254::{Fr, G1Projective};
    use ark_ff::UniformRand;
    use ark_poly::Polynomial;
    use ark_std::test_rng;

    fn random_matrix<F: PrimeField, R: ark_std::rand::Rng>(n_row_vars: usize, n_col_vars: usize, rng: &mut R) -> Matrix<F> {
        let evals: Vec<F> = (0..(1usize << (n_row_vars + n_col_vars))).map(|_| F::rand(rng)).collect();
        Matrix::new(evals, n_row_vars, n_col_vars)
    }

    /// **THE RESIDENT HOST WITNESS GEMM'S TWO ARMS MUST AGREE.**
    ///
    /// `gpu_pipeline::witness_gemm_scaled` now tries `matmul_int` and keeps
    /// `matmul_field` as the fallback / `ZKML_WITNESS_FIELD_GEMM=1` arm. The
    /// whole change rests on those being BIT-IDENTICAL on the grid the forward
    /// actually presents, so pin it on Goldilocks (the resident field) at fp8
    /// operands — including the ASYMMETRIC-GRID case, where the two operands sit
    /// on different `2^-s` and the unscale is the sum, which a same-grid fixture
    /// cannot distinguish from a dropped unscale.
    #[test]
    fn witness_gemm_integer_arm_is_bit_identical() {
        use crate::fp8::Fp8;
        use crate::goldilocks::Goldilocks as G;
        let h = |i: usize, s: u64| ((i as u64).wrapping_add(s).wrapping_mul(2654435761) >> 11);
        // `scale` shifts one operand onto a coarser dyadic grid than the other.
        let mk = |n: usize, s: u64, scale: f64| -> Vec<G> {
            (0..n)
                .map(|i| Fp8::quantize(((h(i, s) % 2048) as f64 / 2048.0 - 0.5) * scale).to_field::<G>())
                .collect()
        };
        let mut asymmetric = false;
        for &(rv, kv, cv, sa, sb) in
            &[(2usize, 5usize, 3usize, 0.0625, 0.0625), (3, 4, 4, 1.0, 0.0078125), (0, 6, 2, 0.5, 8.0)]
        {
            let a = Matrix::new(mk(1 << (rv + kv), 1, sa), rv, kv);
            let b = Matrix::new(mk(1 << (kv + cv), 2, sb), kv, cv);
            let int = matmul_int(&a, &b).expect("fp8-grid operands must stay on the integer engine");
            assert_eq!(int.evals, matmul_field(&a, &b).evals, "arms differ at {rv}x{kv}x{cv}");
            asymmetric |= to_small_ints(&a.evals).unwrap().2 != to_small_ints(&b.evals).unwrap().2;
        }
        // NON-VACUITY: with both operands on one grid a dropped or halved unscale
        // is invisible. At least one case must present two DIFFERENT scales.
        assert!(asymmetric, "every case collapsed to a single grid — the unscale is unpinned");
    }

    struct Instance {
        a: Matrix<Fr>,
        b: Matrix<Fr>,
        c: Matrix<Fr>,
        a_params: PcsParams<G1Projective>,
        b_params: PcsParams<G1Projective>,
        c_params: PcsParams<G1Projective>,
        a_commitment: MatrixCommitment<G1Projective>,
        b_commitment: MatrixCommitment<G1Projective>,
        c_commitment: MatrixCommitment<G1Projective>,
    }

    fn build_instance(n_i: usize, n_k: usize, n_j: usize) -> Instance {
        let mut rng = test_rng();
        let a = random_matrix::<Fr, _>(n_i, n_k, &mut rng);
        let b = random_matrix::<Fr, _>(n_k, n_j, &mut rng);
        let c = matmul(&a, &b);

        let a_params = setup::<G1Projective, _>(n_k, &mut rng);
        let b_params = setup::<G1Projective, _>(n_j, &mut rng);
        let c_params = setup::<G1Projective, _>(n_j, &mut rng);
        let a_commitment = pcs::commit(&a_params, &a.evals, n_i, n_k);
        let b_commitment = pcs::commit(&b_params, &b.evals, n_k, n_j);
        let c_commitment = pcs::commit(&c_params, &c.evals, n_i, n_j);

        Instance { a, b, c, a_params, b_params, c_params, a_commitment, b_commitment, c_commitment }
    }

    #[test]
    fn honest_matmul_proof_verifies() {
        let inst = build_instance(2, 3, 2);

        let mut prover_transcript = Transcript::new(b"matmul-test");
        let (_r_j, _r_i, proof) = prove(
            &inst.a,
            &inst.b,
            &inst.c,
            &inst.a_commitment,
            &inst.b_commitment,
            &inst.c_commitment,
            &mut prover_transcript,
        );

        let mut verifier_transcript = Transcript::new(b"matmul-test");
        let result = verify(
            &inst.a_commitment,
            &inst.a_params,
            &inst.b_commitment,
            &inst.b_params,
            &inst.c_commitment,
            &inst.c_params,
            inst.a.n_col_vars,
            &mut verifier_transcript,
            &proof,
        );
        assert!(result.is_ok(), "honest matmul proof must verify: {result:?}");
    }

    #[test]
    fn tampered_c_eval_is_rejected() {
        let inst = build_instance(2, 3, 2);

        let mut prover_transcript = Transcript::new(b"matmul-test");
        let (_r_j, _r_i, mut proof) = prove(
            &inst.a,
            &inst.b,
            &inst.c,
            &inst.a_commitment,
            &inst.b_commitment,
            &inst.c_commitment,
            &mut prover_transcript,
        );
        proof.c_eval += Fr::from(1u64);

        let mut verifier_transcript = Transcript::new(b"matmul-test");
        let result = verify(
            &inst.a_commitment,
            &inst.a_params,
            &inst.b_commitment,
            &inst.b_params,
            &inst.c_commitment,
            &inst.c_params,
            inst.a.n_col_vars,
            &mut verifier_transcript,
            &proof,
        );
        // A tampered c_eval breaks either the sumcheck's initial
        // consistency check or (if it slipped past that) the C opening.
        assert!(
            matches!(result, Err(MatmulError::Sumcheck(_)) | Err(MatmulError::CPcs(_))),
            "got {result:?}"
        );
    }

    #[test]
    fn proof_against_mismatched_a_commitment_is_rejected() {
        let inst = build_instance(2, 3, 2);
        // A commitment for *different* data than what was actually used to
        // build the proof -- simulates a prover claiming a witness that
        // doesn't match the publicly known committed weights. Derived by
        // perturbing the real matrix rather than drawing a second
        // `test_rng()` instance: test_rng() is deterministically seeded,
        // so two independent calls performing the same draw sequence
        // reproduce identical data (bit us in pcs.rs already).
        let other_a_evals: Vec<Fr> = inst.a.evals.iter().map(|x| *x + Fr::from(1u64)).collect();
        let wrong_a_commitment = pcs::commit(&inst.a_params, &other_a_evals, inst.a.n_row_vars, inst.a.n_col_vars);

        // Note: since A's commitment is now absorbed into the transcript
        // *before* the challenge point is derived, proving against the
        // honest commitment but verifying against a different one means
        // prover and verifier also derive different challenge points --
        // so this is caught even earlier than a plain PCS mismatch would
        // suggest. Either failure mode is an acceptable rejection.
        let mut prover_transcript = Transcript::new(b"matmul-test");
        let (_r_j, _r_i, proof) = prove(
            &inst.a,
            &inst.b,
            &inst.c,
            &inst.a_commitment,
            &inst.b_commitment,
            &inst.c_commitment,
            &mut prover_transcript,
        );

        let mut verifier_transcript = Transcript::new(b"matmul-test");
        let result = verify(
            &wrong_a_commitment,
            &inst.a_params,
            &inst.b_commitment,
            &inst.b_params,
            &inst.c_commitment,
            &inst.c_params,
            inst.a.n_col_vars,
            &mut verifier_transcript,
            &proof,
        );
        assert!(result.is_err(), "mismatched A commitment must be rejected, got {result:?}");
    }

    #[test]
    fn tampered_proof_final_evals_are_rejected() {
        let inst = build_instance(2, 3, 2);

        let mut prover_transcript = Transcript::new(b"matmul-test");
        let (_r_j, _r_i, mut proof) = prove(
            &inst.a,
            &inst.b,
            &inst.c,
            &inst.a_commitment,
            &inst.b_commitment,
            &inst.c_commitment,
            &mut prover_transcript,
        );
        proof.a_final_eval += Fr::from(1u64);

        let mut verifier_transcript = Transcript::new(b"matmul-test");
        let result = verify(
            &inst.a_commitment,
            &inst.a_params,
            &inst.b_commitment,
            &inst.b_params,
            &inst.c_commitment,
            &inst.c_params,
            inst.a.n_col_vars,
            &mut verifier_transcript,
            &proof,
        );
        assert!(
            matches!(result, Err(MatmulError::FinalEvalMismatch) | Err(MatmulError::APcs(_))),
            "got {result:?}"
        );
    }

    #[test]
    fn honest_proof_reused_against_a_different_transcript_context_is_rejected() {
        // Guards the soundness fix itself: replaying a valid proof under a
        // transcript that absorbed different commitments (or a different
        // label/context) must not verify.
        let inst = build_instance(2, 3, 2);

        let mut prover_transcript = Transcript::new(b"matmul-test");
        let (_r_j, _r_i, proof) = prove(
            &inst.a,
            &inst.b,
            &inst.c,
            &inst.a_commitment,
            &inst.b_commitment,
            &inst.c_commitment,
            &mut prover_transcript,
        );

        let mut verifier_transcript = Transcript::new(b"different-context");
        let result = verify(
            &inst.a_commitment,
            &inst.a_params,
            &inst.b_commitment,
            &inst.b_params,
            &inst.c_commitment,
            &inst.c_params,
            inst.a.n_col_vars,
            &mut verifier_transcript,
            &proof,
        );
        assert!(result.is_err());
    }

    #[test]
    fn integer_domain_matmul_matches_field_path_on_quantized_entries() {
        // FP8-grid entries are small integers in the field; the i128 fast
        // path must produce bit-identical C to the field path.
        use crate::fp8::Fp8;
        use ark_ff::UniformRand;
        let mut rng = test_rng();
        let quant = |rows: usize, cols: usize, rng: &mut _| {
            let evals: Vec<Fr> = (0..(1usize << (rows + cols)))
                .map(|_| Fp8::quantize((f64::rand(rng) - 0.5) * 900.0).to_field::<Fr>())
                .collect();
            Matrix::new(evals, rows, cols)
        };
        let a = quant(3, 4, &mut rng);
        let b = quant(4, 3, &mut rng);
        let fast = matmul_int(&a, &b).expect("quantized entries must take the integer path");
        let slow = matmul_field(&a, &b);
        assert_eq!(fast.evals, slow.evals);
        // And the public entry point must agree with both.
        assert_eq!(matmul(&a, &b).evals, slow.evals);
    }

    #[test]
    fn integer_domain_matmul_handles_fractional_dyadic_grids() {
        // FP8/BF16 grids embed fractional values as m * 2^-f via the field
        // inverse-of-two -- huge canonical bigints. The fast path must
        // still take them (per-matrix pow2 scaling), exactly.
        use crate::fp8::Fp8;
        let vals = [0.5, -0.375, 3.0, 448.0, -0.0625, 12.0, -1.5, 0.0078125];
        let evals: Vec<Fr> = vals.iter().map(|&v| Fp8::quantize(v).to_field::<Fr>()).collect();
        let a = Matrix::new(evals.clone(), 2, 1);
        let b = Matrix::new(evals, 1, 2);
        let fast = matmul_int(&a, &b).expect("dyadic-grid entries must take the integer path");
        assert_eq!(fast.evals, matmul_field(&a, &b).evals);
    }

    #[test]
    fn integer_domain_matmul_handles_deep_gradient_grids() {
        // Training gradients live on DEEP dyadic grids: each backward leg
        // multiplies by 2^-s (proj unscales) and by bf16/fp8 mantissa grids,
        // so grad tensors sit at frac 50-90 -- far beyond the bf16/fp8
        // ladder. The integer path must recover the tensor's actual grid
        // (#17 native witness engine) and stay bit-exact.
        use crate::goldilocks::Goldilocks;
        use crate::wide::fixed_point_to_field;
        let mut rng = test_rng();
        fn deep<F: PrimeField, R: ark_std::rand::Rng>(rows: usize, cols: usize, frac: u32, rng: &mut R) -> Matrix<F> {
            let evals: Vec<F> = (0..(1usize << (rows + cols)))
                .map(|_| {
                    let m: u64 = u64::rand(rng) >> 24; // ~40-bit mantissas
                    fixed_point_to_field(u64::rand(rng) & 1 == 1, m | 1, frac) // odd: no common 2s
                })
                .collect();
            Matrix::new(evals, rows, cols)
        }
        // Grids 61 and 77 are off the {0,24,48} ladder and not multiples of it.
        let a = deep::<Fr, _>(2, 3, 61, &mut rng);
        let b = deep::<Fr, _>(3, 2, 77, &mut rng);
        let fast = matmul_int(&a, &b).expect("deep-grid gradients must take the integer path");
        assert_eq!(fast.evals, matmul_field(&a, &b).evals);
        // Same over the production Goldilocks base field.
        let ag = deep::<Goldilocks, _>(2, 3, 55, &mut rng);
        let bg = deep::<Goldilocks, _>(3, 2, 9, &mut rng);
        let fast_g = matmul_int(&ag, &bg).expect("Goldilocks deep grids must take the integer path");
        assert_eq!(fast_g.evals, matmul_field(&ag, &bg).evals);
    }

    /// The ZKML_OZAKI_GRAD routing target is bit-identical: the exact function
    /// `matmul_field` re-dispatches to (`ozaki_grad::ozaki_grad_gemm`) equals the
    /// generic field GEMM for BOTH on-grid and off-grid (full-width residue)
    /// Goldilocks operands — so flipping the flag never changes a value, only
    /// which engine runs it. (The flag itself is env-gated and defaults off, so
    /// the standard path is unchanged; this pins the equivalence the routing
    /// relies on.)
    #[test]
    fn ozaki_grad_route_target_is_bit_identical() {
        use crate::goldilocks::Goldilocks;
        assert!(!crate::ozaki_grad::grad_route_enabled(), "flag must default off");
        let mut rng = test_rng();
        // Off-grid gradient (arbitrary full-width residues) × on-grid activation.
        let grad: Vec<Goldilocks> = (0..(1 << 5)).map(|_| Goldilocks::rand(&mut rng)).collect();
        let act: Vec<Goldilocks> = (0..(1 << 5)).map(|_| Goldilocks::rand(&mut rng)).collect();
        let a = Matrix::new(grad, 2, 3);
        let b = Matrix::new(act, 3, 2);
        assert_eq!(
            crate::ozaki_grad::ozaki_grad_gemm(&a, &b).evals,
            matmul_field(&a, &b).evals,
            "grad route must equal the field GEMM it replaces"
        );
    }

    #[test]
    fn integer_domain_matmul_declines_full_field_entries() {
        // Uniform field elements don't fit small integers: the fast path
        // must decline (not wrap silently), and matmul() must still be
        // correct via the field fallback.
        let mut rng = test_rng();
        let a = random_matrix::<Fr, _>(2, 3, &mut rng);
        let b = random_matrix::<Fr, _>(3, 2, &mut rng);
        assert!(matmul_int(&a, &b).is_none());
        assert_eq!(matmul(&a, &b).evals, matmul_field(&a, &b).evals);
    }

    #[test]
    fn integer_domain_matmul_declines_when_accumulator_could_overflow() {
        // Entries near 2^62 fit i64 individually, but max|A|*max|B|*n_k
        // exceeds the i128 headroom bound -- the fast path must decline.
        let big = Fr::from((1u64 << 62) - 1);
        let n_k_vars = 3; // n_k = 8: 2^124 * 8 = 2^127 > 2^126 bound
        let a = Matrix::new(vec![big; 1 << (1 + n_k_vars)], 1, n_k_vars);
        let b = Matrix::new(vec![-big; 1 << (n_k_vars + 1)], n_k_vars, 1);
        assert!(matmul_int(&a, &b).is_none());
        assert_eq!(matmul(&a, &b).evals, matmul_field(&a, &b).evals);
    }

    #[test]
    fn integer_domain_matmul_handles_negative_values() {
        // Negative small integers embed as p - x; the extraction must
        // recognize them and the signed arithmetic must round-trip.
        let a = Matrix::new(vec![Fr::from(3u64), -Fr::from(5u64), Fr::from(0u64), -Fr::from(1u64)], 1, 1);
        let b = Matrix::new(vec![-Fr::from(7u64), Fr::from(2u64), Fr::from(11u64), -Fr::from(4u64)], 1, 1);
        let fast = matmul_int(&a, &b).expect("small signed entries must take the integer path");
        assert_eq!(fast.evals, matmul_field(&a, &b).evals);
    }

    #[test]
    fn fp8_sourced_matmul_verifies_through_the_unmodified_pipeline() {
        // The central M1 claim made concrete: feed matrices whose entries
        // originated as FP8-quantized values (mapped to exact field
        // elements via Fp8::to_field) straight into the SAME matmul
        // argument used for arbitrary field elements in the tests above --
        // zero changes to prove()/verify() were needed. GKR/sumcheck
        // proves whatever field elements it's given; the FP8-specific
        // work is entirely upstream, in how those field elements were
        // derived.
        use crate::fp8::Fp8;
        use ark_ff::UniformRand;

        fn quantized_field_matrix<R: ark_std::rand::Rng>(rows: usize, cols: usize, rng: &mut R) -> Matrix<Fr> {
            let evals: Vec<Fr> = (0..(1usize << (rows + cols)))
                .map(|_| Fp8::quantize((f64::rand(rng) - 0.5) * 900.0).to_field::<Fr>())
                .collect();
            Matrix::new(evals, rows, cols)
        }

        let mut rng = test_rng();
        let (n_i, n_k, n_j) = (2, 3, 2);
        let a = quantized_field_matrix(n_i, n_k, &mut rng);
        let b = quantized_field_matrix(n_k, n_j, &mut rng);
        let c = matmul(&a, &b); // plain field ops: exact FP8 accumulation, no new code path

        let a_params = setup::<G1Projective, _>(n_k, &mut rng);
        let b_params = setup::<G1Projective, _>(n_j, &mut rng);
        let c_params = setup::<G1Projective, _>(n_j, &mut rng);
        let a_commitment = pcs::commit(&a_params, &a.evals, n_i, n_k);
        let b_commitment = pcs::commit(&b_params, &b.evals, n_k, n_j);
        let c_commitment = pcs::commit(&c_params, &c.evals, n_i, n_j);

        let mut prover_transcript = Transcript::new(b"fp8-matmul-test");
        let (_r_j, _r_i, proof) =
            prove(&a, &b, &c, &a_commitment, &b_commitment, &c_commitment, &mut prover_transcript);

        let mut verifier_transcript = Transcript::new(b"fp8-matmul-test");
        let result = verify(
            &a_commitment,
            &a_params,
            &b_commitment,
            &b_params,
            &c_commitment,
            &c_params,
            n_k,
            &mut verifier_transcript,
            &proof,
        );
        assert!(result.is_ok(), "FP8-sourced matmul must verify through the unmodified pipeline: {result:?}");
    }

    #[test]
    fn chained_matmul_reduces_output_claim_to_input_claim() {
        // Core commit-nothing hypothesis: D = C * B2 with C = A * B1, and the
        // intermediate C is NEVER committed. Start from a claim on D (as a
        // downstream consumer would supply), chain backward through both
        // matmuls, and land on an A claim that matches committed A. Only A,
        // B1, B2 are committed; C is virtual.
        let mut rng = test_rng();
        // Decode shape: A is a single row (n_row_vars = 0).
        let (n_i, n_k1, n_j1, n_j2) = (0usize, 3usize, 2usize, 2usize);
        let a = random_matrix::<Fr, _>(n_i, n_k1, &mut rng); // 1 x 8
        let b1 = random_matrix::<Fr, _>(n_k1, n_j1, &mut rng); // 8 x 4
        let b2 = random_matrix::<Fr, _>(n_j1, n_j2, &mut rng); // 4 x 4
        let c = matmul(&a, &b1); // 1 x 4 (VIRTUAL)
        let d = matmul(&c, &b2); // 1 x 4

        let a_params = setup::<G1Projective, _>(n_k1, &mut rng);
        let b1_params = setup::<G1Projective, _>(n_j1, &mut rng);
        let b2_params = setup::<G1Projective, _>(n_j2, &mut rng);
        let a_commitment = pcs::commit(&a_params, &a.evals, n_i, n_k1);
        let b1_commitment = pcs::commit(&b1_params, &b1.evals, n_k1, n_j1);
        let b2_commitment = pcs::commit(&b2_params, &b2.evals, n_j1, n_j2);

        // Downstream claim on D at a random point [col_vars ++ row_vars].
        let point_d: Vec<Fr> = (0..(n_j2 + n_i)).map(|_| Fr::rand(&mut rng)).collect();
        let d_value = d.mle().evaluate(&point_d);
        let claim_d = EvalClaim { point: point_d, value: d_value };

        // Prove: D = C*B2 (a=C, weight=B2), then C = A*B1 (a=A, weight=B1).
        let mut pt = Transcript::new(b"chained-matmul");
        let (claim_c, proof_d) = prove_chained(&c, &b2, &claim_d, &b2_commitment, &mut pt);
        let (claim_a, proof_c) = prove_chained(&a, &b1, &claim_c, &b1_commitment, &mut pt);

        // Verify the backward chain.
        let mut vt = Transcript::new(b"chained-matmul");
        let claim_c_v = verify_chained(&claim_d, n_j1, &b2_commitment, &b2_params, &mut vt, &proof_d)
            .expect("D=C*B2 chained step must verify");
        assert_eq!(claim_c_v.point, claim_c.point);
        assert_eq!(claim_c_v.value, claim_c.value);
        let claim_a_v = verify_chained(&claim_c_v, n_k1, &b1_commitment, &b1_params, &mut vt, &proof_c)
            .expect("C=A*B1 chained step must verify");
        assert_eq!(claim_a_v.point, claim_a.point);
        assert_eq!(claim_a_v.value, claim_a.value);

        // The chain bottoms out at committed A (block boundary): open A at the
        // final claim's point and check it against A's commitment.
        let (a_check, a_proof) = pcs::open(&a.evals, n_i, n_k1, &claim_a_v.point);
        assert_eq!(a_check, claim_a_v.value, "final A claim must equal A(point)");
        pcs::verify(&a_params, &a_commitment, &claim_a_v.point, claim_a_v.value, &a_proof)
            .expect("committed A must open to the chained claim value");
    }

    #[test]
    fn chained_matmul_rejects_a_tampered_claim() {
        // A lie about the downstream D value must be caught by the sumcheck's
        // round-0 consistency check.
        let mut rng = test_rng();
        let (n_i, n_k, n_j) = (0usize, 3usize, 2usize);
        let a = random_matrix::<Fr, _>(n_i, n_k, &mut rng);
        let b = random_matrix::<Fr, _>(n_k, n_j, &mut rng);
        let c = matmul(&a, &b);
        let b_params = setup::<G1Projective, _>(n_j, &mut rng);
        let b_commitment = pcs::commit(&b_params, &b.evals, n_k, n_j);

        let point_c: Vec<Fr> = (0..(n_j + n_i)).map(|_| Fr::rand(&mut rng)).collect();
        let honest = EvalClaim { point: point_c.clone(), value: c.mle().evaluate(&point_c) };

        let mut pt = Transcript::new(b"chained-matmul");
        let (_claim_a, proof) = prove_chained(&a, &b, &honest, &b_commitment, &mut pt);

        let lied = EvalClaim { point: point_c, value: honest.value + Fr::from(1u64) };
        let mut vt = Transcript::new(b"chained-matmul");
        let result = verify_chained(&lied, n_k, &b_commitment, &b_params, &mut vt, &proof);
        assert!(result.is_err(), "a tampered C claim must be rejected, got {result:?}");
    }

    #[test]
    fn fp8_weight_witness_decode_fastpath_matches_reference() {
        // The single-row (decode) fast path routes through
        // row_combine_dyadic; it must be bit-identical to the reference
        // field matmul C = A * Fp8_field(W). Exercises the CPU fallback
        // of the fold on a non-cuda build; the GPU path shares the same
        // expand table, so it produces the same field values.
        use crate::fp8::Fp8;
        use ark_ff::UniformRand;

        let mut rng = test_rng();
        let (n_k, n_out) = (5usize, 6usize); // 1 x 32 times 32 x 64
        let k_dim = 1usize << n_k;
        let out_dim = 1usize << n_out;

        // 1-row activation (n_row_vars = 0), FP8-sourced field values.
        let a_evals: Vec<Fr> = (0..k_dim).map(|_| Fp8::quantize((f64::rand(&mut rng) - 0.5) * 8.0).to_field()).collect();
        let a = Matrix::new(a_evals, 0, n_k);

        let w_fp8: Vec<Fp8> = (0..k_dim * out_dim).map(|_| Fp8::quantize((f64::rand(&mut rng) - 0.5) * 8.0)).collect();

        let got = matmul_fp8_weight_witness::<Fr>(&a, &w_fp8, n_k, n_out);

        let w_field: Vec<Fr> = w_fp8.iter().map(|q| q.to_field::<Fr>()).collect();
        let reference = matmul(&a, &Matrix::new(w_field, n_k, n_out));

        assert_eq!(got.evals, reference.evals, "decode fast path must equal the reference field matmul");
        assert_eq!((got.n_row_vars, got.n_col_vars), (0, n_out));
    }

    #[test]
    fn matmul_t_matches_transposed_reference() {
        // Generic A·Bᵀ: the attention backward contracts grads against the
        // ROWS of committed per-head weights/activations (grad·Woᵀ, P·V legs).
        // matmul_t must equal transpose-then-matmul bit-for-bit, on quantized
        // grids, deep gradient grids (Goldilocks), and full-field fallback.
        use crate::goldilocks::Goldilocks;
        use crate::transpose::transpose_evals;
        use crate::wide::fixed_point_to_field;
        use ark_ff::UniformRand;

        fn run<F: PrimeField>(frac_a: u32, frac_b: u32) {
            let mut rng = test_rng();
            let (n_row, n_out, n_k) = (2usize, 3usize, 4usize);
            let mk = |nv: usize, frac: u32, rng: &mut dyn ark_std::rand::RngCore| -> Vec<F> {
                (0..(1usize << nv))
                    .map(|_| {
                        let m: u64 = u64::rand(rng) >> 34;
                        fixed_point_to_field(u64::rand(rng) & 1 == 1, m | 1, frac)
                    })
                    .collect()
            };
            let a = Matrix::new(mk(n_row + n_k, frac_a, &mut rng), n_row, n_k);
            let b = Matrix::new(mk(n_out + n_k, frac_b, &mut rng), n_out, n_k); // (out × k): contract its rows
            let got = matmul_t(&a, &b);
            let b_t = Matrix::new(transpose_evals(&b.evals, n_out, n_k), n_k, n_out);
            assert_eq!(got.evals, matmul_field(&a, &b_t).evals, "A·Bᵀ must equal the field reference");
            assert_eq!((got.n_row_vars, got.n_col_vars), (n_row, n_out));
        }
        run::<Fr>(0, 9);
        run::<Goldilocks>(58, 9); // deep grad grid × fp8-like grid, production field
        run::<Goldilocks>(31, 44);
        // Full-field entries must still be correct via the fallback.
        let mut rng = test_rng();
        let a = random_matrix::<Goldilocks, _>(2, 3, &mut rng);
        let b = random_matrix::<Goldilocks, _>(2, 3, &mut rng);
        let b_t = Matrix::new(transpose_evals(&b.evals, 2, 3), 3, 2);
        assert_eq!(matmul_t(&a, &b).evals, matmul_field(&a, &b_t).evals);
    }

    #[test]
    fn fp8_weight_transposed_witness_matches_reference() {
        // Backward projections contract against Wᵀ (grad·Wᵀ legs). The
        // transposed byte-table path must equal the reference (field-expand,
        // transpose, field matmul) bit-for-bit -- including on the deep
        // dyadic grids gradients live on, and over Goldilocks.
        use crate::fp8::Fp8;
        use crate::goldilocks::Goldilocks;
        use crate::transpose::transpose_evals;
        use crate::wide::fixed_point_to_field;
        use ark_ff::UniformRand;

        fn run<F: PrimeField>(frac: u32) {
            let mut rng = test_rng();
            let (n_row, n_out, n_k) = (2usize, 3usize, 4usize); // A 4x16, W 8x16
            let a_evals: Vec<F> = (0..(1usize << (n_row + n_k)))
                .map(|_| {
                    let m: u64 = u64::rand(&mut rng) >> 30;
                    fixed_point_to_field(u64::rand(&mut rng) & 1 == 1, m | 1, frac)
                })
                .collect();
            let a = Matrix::new(a_evals, n_row, n_k);
            // W is (out x k) row-major: contracting its ROWS (= Wᵀ's columns).
            let w_fp8: Vec<Fp8> =
                (0..(1usize << (n_out + n_k))).map(|_| Fp8::quantize((f64::rand(&mut rng) - 0.5) * 8.0)).collect();

            let got = matmul_fp8_weight_t_witness::<F>(&a, &w_fp8, n_out, n_k);

            let w_field: Vec<F> = w_fp8.iter().map(|q| q.to_field::<F>()).collect();
            let w_t = Matrix::new(transpose_evals(&w_field, n_out, n_k), n_k, n_out);
            let reference = matmul_field(&a, &w_t);
            assert_eq!(got.evals, reference.evals, "transposed fp8 path must equal the field reference");
            assert_eq!((got.n_row_vars, got.n_col_vars), (n_row, n_out));
        }
        run::<Fr>(0);
        run::<Fr>(63);
        run::<Goldilocks>(0);
        run::<Goldilocks>(57); // deep gradient grid over the production field
    }

    /// R3 gate (PARALLEL_EFFICIENCY.md): the cache-blocked witness GEMM must be
    /// BYTE-IDENTICAL to the unblocked `(i,k,j)` triple loop it replaced, at an
    /// ASYMMETRIC vocab-width shape (`n_j ≫ n_i`) — the shape the blocking was
    /// built for and the only one that exercises many `j` panels per row block.
    /// Both engines: field (`matmul_field`) and integer (`matmul_int`).
    ///
    /// PLUS a PARTIAL-PANEL arm. `Matrix` dims are `2^vars`, so a non-divisible
    /// shape cannot be built; the remainders are reached from the other side,
    /// with a block spec that divides neither axis. `ZKML_GEMM_BLOCK` is parsed
    /// once into a process-global `OnceLock`, so that arm is a re-exec of this
    /// same test — the mutation class that is wrong ONLY on a remainder now dies
    /// in the shipped gate, not just in the red-team probe next door.
    #[test]
    fn blocked_gemm_is_byte_identical_to_the_unblocked_loop() {
        use crate::goldilocks::Goldilocks as G;
        fn run<F: PrimeField>(rv: usize, kv: usize, cv: usize) {
            let (n_i, n_k, n_j) = (1usize << rv, 1usize << kv, 1usize << cv);
            let mk = |n: usize, seed: u64| -> Vec<F> {
                (0..n as u64)
                    .map(|i| {
                        let v = F::from((i.wrapping_add(seed).wrapping_mul(2654435761) >> 11) % 97);
                        if i % 3 == 0 { -v } else { v } // signed, and ~1/97 zeros
                    })
                    .collect()
            };
            let a = Matrix::new(mk(n_i * n_k, 1), rv, kv);
            let b = Matrix::new(mk(n_k * n_j, 2), kv, cv);
            // The pre-R3 loop, verbatim, as the independent reference.
            let want: Vec<F> = (0..n_i)
                .flat_map(|i| {
                    let mut row = vec![F::zero(); n_j];
                    for k in 0..n_k {
                        let a_ik = a.get(i, k);
                        if a_ik.is_zero() {
                            continue;
                        }
                        for (j, r) in row.iter_mut().enumerate() {
                            *r += a_ik * b.get(k, j);
                        }
                    }
                    row.into_iter()
                })
                .collect();
            // NON-VACUITY: the comparison must span >1 block on BOTH axes, and the
            // reference must not be a constant (a zero or uniform `want` would make
            // any blocking pass).
            let (ib, jb) = crate::backend::gemm_blocks(n_i, n_j);
            assert!(n_i > ib && n_j > jb, "shape must exercise >1 block per axis ({ib},{jb})");
            assert!(want.iter().filter(|v| !v.is_zero()).count() > want.len() / 2);
            assert!(want.windows(2).any(|w| w[0] != w[1]), "reference is constant");

            assert_eq!(matmul_field(&a, &b).evals, want, "blocked field GEMM diverged");
            let got_int = matmul_int(&a, &b).expect("small-int entries must take the integer engine");
            assert_eq!(got_int.evals, want, "blocked integer GEMM diverged");
        }
        // PARTIAL PANELS, in a child process: `ZKML_GEMM_BLOCK=3,5` divides
        // neither axis, and `RAYON_NUM_THREADS=1` stops `gemm_blocks`' per-thread
        // clamp (`ib.min(n_i.div_ceil(threads))`) from rounding `ib` back down to
        // a divisor. This is the only way in to `jw = jb.min(n_j - j0)`. The short
        // final ROW chunk is also reached at the DEFAULT spec on most pool sizes —
        // covered, with real parallelism, by
        // `blocked_gemm_at_the_default_spec_is_byte_identical_at_every_thread_count`.
        const CHILD: &str = "ZKML_GEMM_GATE_PARTIAL_CHILD";
        if std::env::var(CHILD).is_ok() {
            for &(rv, cv) in &[(5usize, 10usize), (4, 9)] {
                let (ib, jb) = crate::backend::gemm_blocks(1usize << rv, 1usize << cv);
                assert_ne!((1usize << rv) % ib, 0, "row blocks must be PARTIAL (ib={ib})");
                assert_ne!((1usize << cv) % jb, 0, "column panels must be PARTIAL (jb={jb})");
            }
            run::<G>(5, 4, 10);
            run::<Fr>(5, 4, 10);
            run::<G>(4, 3, 9);
            run::<Fr>(4, 3, 9);
            return;
        }

        // Vocab-width: 32 × 16 · 16 × 8192 — several j panels AND several i
        // blocks at the tuned default (8 × 2048).
        run::<G>(5, 4, 13);
        run::<Fr>(5, 4, 13);
        // Fewer rows than a row block, over the wide field too.
        run::<G>(4, 3, 12);
        run::<Fr>(4, 3, 12);

        let out = std::process::Command::new(std::env::current_exe().expect("test binary path"))
            .args([
                "--exact",
                "matmul::tests::blocked_gemm_is_byte_identical_to_the_unblocked_loop",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CHILD, "1")
            .env("ZKML_GEMM_BLOCK", "3,5")
            .env("RAYON_NUM_THREADS", "1")
            .output()
            .expect("re-exec the test binary");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success(),
            "the partial-panel arm failed (status {:?})\n--- stdout ---\n{stdout}\n--- stderr ---\n{}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        );
        // NON-VACUITY: the child must actually have RUN this test, not filtered
        // it away (a renamed test would otherwise pass 0 cases and exit 0).
        assert!(stdout.contains("1 passed"), "the child ran no test:\n{stdout}");
    }

    // -----------------------------------------------------------------------
    // RED TEAM (redteam-bab6aba), CHANGE B — `ZKML_GEMM_BLOCK` / R3 blocking.
    // -----------------------------------------------------------------------

    /// The pre-R3 `(i,k,j)` triple loop, verbatim — the independent reference
    /// every blocked result must be BYTE-identical to.
    fn unblocked_reference<F: PrimeField>(a: &Matrix<F>, b: &Matrix<F>) -> Vec<F> {
        let n_i = 1usize << a.n_row_vars;
        let n_k = 1usize << a.n_col_vars;
        let n_j = 1usize << b.n_col_vars;
        (0..n_i)
            .flat_map(|i| {
                let mut row = vec![F::zero(); n_j];
                for k in 0..n_k {
                    let a_ik = a.get(i, k);
                    if a_ik.is_zero() {
                        continue;
                    }
                    for (j, r) in row.iter_mut().enumerate() {
                        *r += a_ik * b.get(k, j);
                    }
                }
                row.into_iter()
            })
            .collect()
    }

    /// Both engines against the reference at one shape.
    fn rt_shape<F: PrimeField>(rv: usize, kv: usize, cv: usize) {
        let (n_i, n_k, n_j) = (1usize << rv, 1usize << kv, 1usize << cv);
        let mk = |n: usize, seed: u64| -> Vec<F> {
            (0..n as u64)
                .map(|i| {
                    let v = F::from((i.wrapping_add(seed).wrapping_mul(2654435761) >> 11) % 97);
                    if i % 3 == 0 { -v } else { v }
                })
                .collect()
        };
        let a = Matrix::new(mk(n_i * n_k, 1), rv, kv);
        let b = Matrix::new(mk(n_k * n_j, 2), kv, cv);
        let want = unblocked_reference(&a, &b);
        let (ib, jb) = crate::backend::gemm_blocks(n_i, n_j);
        assert_eq!(
            matmul_field(&a, &b).evals,
            want,
            "field GEMM diverged at ({n_i}x{n_k}·{n_k}x{n_j}) with blocks ({ib},{jb})"
        );
        let got_int = matmul_int(&a, &b).expect("small-int entries must take the integer engine");
        assert_eq!(
            got_int.evals, want,
            "integer GEMM diverged at ({n_i}x{n_k}·{n_k}x{n_j}) with blocks ({ib},{jb})"
        );
    }

    /// Every shape the sweep runs, in one place, so the child process and the
    /// in-process default-env arm test exactly the same set.
    ///
    /// With a non-power-of-two block spec the LAST row block and the LAST
    /// column panel are PARTIAL — the remainder paths
    /// (`rows = c_blk.len()/n_j` < `ib`, `jw = jb.min(n_j - j0)` < `jb`).
    /// The COLUMN remainder is only reachable this way: at the default `8,2048`
    /// with power-of-two `n_j` the panels always divide. The ROW remainder is
    /// NOT — `ib = min(8, n_i.div_ceil(threads))` is a non-divisor at most pool
    /// sizes, so the default spec hits it in production; see
    /// `redteam_the_default_block_spec_row_geometry_is_thread_count_dependent`.
    fn rt_all_shapes() {
        use crate::goldilocks::Goldilocks as G;
        for &(rv, kv, cv) in
            &[(0, 0, 0), (1, 0, 1), (0, 3, 4), (5, 4, 6), (4, 3, 5), (3, 3, 3), (5, 2, 7)]
        {
            rt_shape::<G>(rv, kv, cv);
            rt_shape::<Fr>(rv, kv, cv);
        }
    }

    /// RED TEAM B-1 — `ZKML_GEMM_BLOCK` is parsed ONCE into a process-global
    /// `OnceLock`, so a hostile value can only be exercised by a fresh process.
    /// This re-execs the unit-test binary once per hostile spec and asserts the
    /// child neither panics nor produces a product that differs, at any shape,
    /// from the pre-R3 loop.
    ///
    /// Covers, in one sweep: malformed/zero/negative/huge env values (attack 1)
    /// and PARTIAL row blocks + PARTIAL column panels (attack 2), which the
    /// shipped gate `blocked_gemm_is_byte_identical_to_the_unblocked_loop` does
    /// NOT reach from its in-process arms — see
    /// `redteam_the_default_block_spec_row_geometry_is_thread_count_dependent`.
    #[test]
    fn redteam_hostile_gemm_block_env_never_changes_the_product() {
        const CHILD: &str = "ZKML_REDTEAM_GEMM_CHILD";
        if std::env::var(CHILD).is_ok() {
            rt_all_shapes();
            return;
        }
        // Default env, in-process: the baseline the sweep is compared against.
        rt_all_shapes();

        let me = std::env::current_exe().expect("test binary path");
        let specs = [
            // malformed / degenerate
            "", "0", "0,0", "1,0", "0,1", "8,", ",2048", "8,2048,7", "abc", "8,abc", "-1", "8,-1",
            "  8 , 2048 ", "18446744073709551615", "999999999999999999999999",
            // non-divisors of a power-of-two shape: PARTIAL panels on both axes
            "3,3", "5,7", "7,13", "3,1", "1,3", "1,1", "2,3",
            // the documented "reproduces the unblocked loop" specs
            "1,4294967296", "8,2048",
        ];
        for spec in specs {
            let out = std::process::Command::new(&me)
                .args([
                    "--exact",
                    "matmul::tests::redteam_hostile_gemm_block_env_never_changes_the_product",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env(CHILD, "1")
                .env("ZKML_GEMM_BLOCK", spec)
                .output()
                .expect("re-exec the test binary");
            assert!(
                out.status.success(),
                "ZKML_GEMM_BLOCK={spec:?} broke the GEMM (status {:?})\n--- stdout ---\n{}\n--- stderr ---\n{}",
                out.status.code(),
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }

    /// The pool sizes the two thread-swept gates below run at.
    ///
    /// Deliberately NOT `rayon::current_num_threads()`. `gemm_blocks` computes
    /// `ib` from the pool size, so a gate that reads the ambient pool encodes the
    /// machine it was written on — the same lesson as "a cuda-gated test is not a
    /// test". `13` is here because a 13-vCPU cgroup is where the false B-2 claim
    /// was caught; the rest span divides / does-not-divide on both gate shapes
    /// (8 of the 18 (pool, shape) pairs give a partial row block).
    const RT_THREAD_SWEEP: [usize; 9] = [1, 2, 3, 5, 6, 7, 11, 13, 22];

    /// Run `f` in a scoped pool of exactly `threads` workers, so both
    /// `rayon::current_num_threads()` (what `gemm_blocks` reads) and the actual
    /// `par_chunks_mut` fan-out are the swept value rather than the ambient one.
    /// Same pattern as `transcript`'s thread-count-invariance gate.
    fn in_pool<R: Send>(threads: usize, f: impl FnOnce() -> R + Send) -> R {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("scoped rayon pool")
            .install(f)
    }

    /// RED TEAM B-2 — **the original claim was FALSE, and this is its correction.**
    ///
    /// B-2 found that `blocked_gemm_is_byte_identical_to_the_unblocked_loop` ran
    /// only at the default block spec, and concluded that at that spec "the
    /// geometry divides exactly, on both axes, at both gate shapes — so the
    /// default arms alone can never cover the remainders". Half of that is a fact
    /// and half was a property of the author's box.
    ///
    /// `gemm_blocks` returns `ib = min(8, n_i.div_ceil(threads))`. `n_i`/`n_j` are
    /// powers of two and `jb` is 2048, so the COLUMN panels really do always
    /// divide. But `div_ceil` is not a divisor: at 13 threads with `n_i = 32` it is
    /// 3, and `32 % 3 == 2`. Pool sizes 3, 5, 6, 7, 11 and 13 all give a partial
    /// row block at one gate shape or the other, so **on an ordinary box the
    /// DEFAULT spec takes the partial-row path in production** — our cgroup quotas
    /// have been 6.8, 13.6, 22 and 27.2 vCPU. (It is not even "power of two": 22
    /// divides only because `div_ceil(32,22) = 2` happens to.)
    ///
    /// The remainder path is CORRECT — see the byte-identity gate below, which is
    /// the coverage B-2 declared unnecessary. What was wrong was the reachability
    /// claim, so this probe now pins the corrected geometry.
    #[test]
    fn redteam_the_default_block_spec_row_geometry_is_thread_count_dependent() {
        assert!(
            std::env::var("ZKML_GEMM_BLOCK").is_err(),
            "this probe describes the DEFAULT block spec"
        );
        let mut partial = Vec::new();
        for threads in RT_THREAD_SWEEP {
            for (rv, cv) in [(5usize, 13usize), (4, 12)] {
                let (n_i, n_j) = (1usize << rv, 1usize << cv);
                let (ib, jb) = in_pool(threads, || crate::backend::gemm_blocks(n_i, n_j));
                assert_eq!(
                    n_j % jb,
                    0,
                    "T={threads} 2^{rv}x2^{cv}: column panels DO divide at the default spec (jb={jb})"
                );
                if n_i % ib != 0 {
                    partial.push((threads, rv, ib));
                }
            }
        }
        // The exact case B-2 missed, named so a change to the default `ib` that
        // re-hides it cannot pass silently.
        assert!(
            partial.contains(&(13usize, 5usize, 3usize)),
            "13 threads x 2^5 rows must still be a PARTIAL row block: {partial:?}"
        );
        assert!(
            partial.len() >= 6 && partial.len() < RT_THREAD_SWEEP.len() * 2,
            "the sweep must span BOTH dividing and non-dividing pools: {partial:?}"
        );
    }

    /// THE COVERAGE B-2 SKIPPED AS UNREACHABLE. Default block spec, swept over
    /// pool size, both engines, against the pre-R3 triple loop.
    ///
    /// `blocked_gemm_is_byte_identical_to_the_unblocked_loop` reaches the row
    /// remainder only through a re-exec at the hostile `ZKML_GEMM_BLOCK=3,5` with
    /// `RAYON_NUM_THREADS=1`. Production reaches it at the DEFAULT spec with the
    /// pool loaded, and that combination had no gate: a SHORT FINAL
    /// `par_chunks_mut` chunk (`rows = c_blk.len()/n_j < ib`) running concurrently
    /// with full-width ones, `i0 = blk*ib` addressing across them, and — in
    /// `matmul_int` — a `rows*jb` accumulator tile sized from the short row count.
    #[test]
    fn blocked_gemm_at_the_default_spec_is_byte_identical_at_every_thread_count() {
        use crate::goldilocks::Goldilocks as G;
        assert!(
            std::env::var("ZKML_GEMM_BLOCK").is_err(),
            "this gate covers the DEFAULT block spec"
        );
        let mut partial = 0usize;
        for threads in RT_THREAD_SWEEP {
            in_pool(threads, || {
                for &(rv, kv, cv) in &[(5usize, 4usize, 10usize), (4, 3, 10)] {
                    let (n_i, n_j) = (1usize << rv, 1usize << cv);
                    partial += usize::from(n_i % crate::backend::gemm_blocks(n_i, n_j).0 != 0);
                    rt_shape::<G>(rv, kv, cv);
                    // The wide field is the same control flow over a different
                    // scalar, so it rides two pools rather than all nine: one that
                    // splits the rows short (6) and the reported one (13).
                    if threads == 6 || threads == 13 {
                        rt_shape::<Fr>(rv, kv, cv);
                    }
                }
            });
        }
        // NON-VACUITY: without this the gate could be nine passes over the exactly
        // dividing geometry and still be green.
        assert!(partial >= 6, "the sweep exercised only {partial} partial row blocks");
    }

    /// **LEVER B** — the COLUMN-parallel schedule `matmul_int_pre` takes when the
    /// row axis cannot fill the pool is element-for-element the ROW-parallel one.
    ///
    /// The control is not a reimplementation: at a ONE-thread pool
    /// `column_parallel` is `n_i < 1`, i.e. false, so `in_pool(1, ..)` runs the
    /// incumbent row-chunked loop over the same operands. The gate compares that
    /// against every multi-thread pool, AND both against `unblocked_reference`,
    /// so a schedule that is self-consistently wrong is still caught.
    ///
    /// Swept at NON-POWER-OF-TWO pool sizes on purpose (`mutation-w0819`: the
    /// default GEMM block invariant holds only at power-of-two thread counts, so
    /// a gate that runs at 16 threads is not a gate). `n_i` is `2^n_row_vars`, so
    /// the row counts a decode STEP can actually present are 1, 2, 4, …, and the
    /// sweep spans both sides of the `n_i < threads` branch.
    #[test]
    fn column_parallel_gemm_at_a_small_row_count_equals_the_row_parallel_one() {
        use crate::goldilocks::Goldilocks as G;
        assert!(
            std::env::var("ZKML_GEMM_BLOCK").is_err(),
            "this gate covers the DEFAULT block spec"
        );
        let mk = |n: usize, seed: u64| -> Vec<G> {
            (0..n as u64)
                .map(|i| {
                    let v = G::from((i.wrapping_add(seed).wrapping_mul(2654435761) >> 11) % 97);
                    if i % 3 == 0 { -v } else { v }
                })
                .collect()
        };
        let mut column_path = 0usize;
        // (n_row_vars, n_col_vars, b_col_vars): n_i = 1, 2, 4 and 32.
        for &(rv, kv, cv) in &[(0usize, 5usize, 9usize), (1, 4, 7), (2, 6, 8), (5, 4, 10)] {
            let (n_i, n_k, n_j) = (1usize << rv, 1usize << kv, 1usize << cv);
            let a = Matrix::new(mk(n_i * n_k, 1), rv, kv);
            let b = Matrix::new(mk(n_k * n_j, 2), kv, cv);
            let want = unblocked_reference(&a, &b);
            // The ROW-chunked path, by construction: one worker ⇒ `n_i < threads`
            // is false at every `n_i >= 1`.
            let rows_only = in_pool(1, || {
                matmul_int(&a, &b).expect("small-int entries must take the integer engine")
            });
            assert_eq!(rows_only.evals, want, "the 1-thread control diverged at 2^{rv}x2^{kv}·2^{cv}");
            for threads in RT_THREAD_SWEEP {
                in_pool(threads, || {
                    let (ib, _) = crate::backend::gemm_blocks(n_i, n_j);
                    column_path += usize::from(ib == 1 && n_i < threads);
                    let got = matmul_int(&a, &b).expect("integer engine");
                    assert_eq!(
                        got.evals, rows_only.evals,
                        "T={threads}: column-parallel GEMM diverged from the row-parallel one \
                         at ({n_i}x{n_k}·{n_k}x{n_j})"
                    );
                    assert_eq!(got.evals, want, "T={threads}: GEMM diverged from the reference");
                });
            }
        }
        // NON-VACUITY: the branch under test must actually have been taken, and
        // not at every cell (the `n_i = 32` row only crosses at T = 22).
        assert!(
            (20..34).contains(&column_path),
            "the sweep took the column-parallel branch {column_path} times, which does not \
             span both sides of `n_i < threads`"
        );
    }
}
