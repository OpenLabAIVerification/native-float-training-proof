//! Ozaki limb-GEMM on FLOAT tensor cores (bf16 / fp8), the sub-9× lever.
//!
//! ## Why float limbs
//!
//! `ozaki_int8` / `ozaki_grad` split each operand into balanced base-256 **int8**
//! limbs and run the limb-pair GEMMs on the int8 tensor cores. A full-width
//! Goldilocks gradient residue costs 9 int8 limbs — the floor the int8 path
//! cannot beat, because a byte is a byte. On Blackwell the **float** tensor
//! cores (bf16, fp8) are faster and denser than int8, so running the SAME Ozaki
//! decomposition on float limbs can beat the int8 slice-count economics — IF the
//! limb products stay exact.
//!
//! ## Exactness (the original Ozaki construction)
//!
//! A limb-pair product on a float tensor core is exact iff two conditions hold:
//!
//! 1. **Mantissa-product fits.** Each digit of a balanced base-`β` (`β = 2^b`)
//!    decomposition has magnitude `≤ β/2`. bf16 has 8 significand bits (1 implicit
//!    + 7), so every integer `|d| ≤ 2^8 = 256` has an EXACT bf16 image; fp8-e4m3
//!    has 4 (`|d| ≤ 16`). The product of two such digits is an integer
//!    `≤ (β/2)²`, well within f32's 24-bit significand, so the tensor core's
//!    bf16×bf16→f32 product is exact for `β ≤ 512` (bf16) / `β ≤ 32` (fp8).
//!
//! 2. **K-accumulation loses no bits.** The tensor core accumulates the `K`
//!    limb-pair products in an f32 accumulator. f32 adds integers exactly only
//!    while the running sum stays `≤ 2^24`. Worst case the sum is `K·(β/2)²`, so
//!    monolithic f32 accumulation is exact only for `K ≤ 2^24/(β/2)² = 2^(26-2b)`.
//!    For `β = 256` (bf16, `b = 8`) that is `K ≤ 1024` — BELOW the real Llama
//!    contractions (`K = 2048..8192`). The escape is **split-K blocking**:
//!    accumulate f32 within blocks of `K_b ≤ 2^(26-2b)` and sum the block totals
//!    in an exact integer accumulator. That keeps base-256 bf16 exact for
//!    ARBITRARY `K` (up to 1B) at the cost of `ceil(K/K_b)` exact block adds.
//!
//! ## The honest tradeoff vs int8 (`ozaki_grad`)
//!
//! - **bf16 base-256** (`b = 8`): 9 limbs for a full-width residue — SAME as int8
//!   — but needs split-K blocking (`K_b = 1024`) for exact accumulation. Wins iff
//!   the bf16 tensor core's higher throughput beats int8 by more than the block-
//!   add overhead. This is the sweet spot the mission names (bf16's 8-bit
//!   significand ≈ int8's 7 magnitude bits).
//! - **bf16 base-64** (`b = 6`): 11 limbs, but monolithic f32 accumulation is
//!   exact to `K ≤ 16384` — no blocking needed for any 1B contraction. Trades 2
//!   extra slices for a blocking-free kernel.
//! - **fp8-e4m3 base-16** (`b = 4`): 16 limbs — strictly worse slice count; only
//!   interesting if fp8 throughput is >1.8× bf16 AND the GEMM is accumulation-
//!   bound, which for our shapes it is not. Characterized here for completeness.
//!
//! Everything below is a CPU reference that computes the limb-GEMM in genuine
//! `f32` arithmetic (the tensor-core accumulation type) with split-K blocking, so
//! the bit-exact gate test actually exercises the accumulation-safety claim, and
//! recombines in the field bit-identically to `matmul_field`.

use crate::matmul::Matrix;
use crate::ozaki_grad::balanced_residue;
use ark_ff::PrimeField;
use rayon::prelude::*;

/// f32 accumulates integers exactly while the running sum stays `≤ 2^FP32_EXACT_INT_BITS`
/// (1 implicit + 23 stored significand bits).
pub const FP32_EXACT_INT_BITS: u32 = 24;

/// The float format the limbs live in — sets the largest integer digit that has
/// an EXACT image, hence the largest usable base.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    /// bf16: 8 significand bits → integers `|d| ≤ 256` exact.
    Bf16,
    /// fp8-e4m3: 4 significand bits → integers `|d| ≤ 16` exact.
    Fp8E4m3,
}

impl Precision {
    /// Largest integer with an exact image in this format (`2^significand_bits`).
    pub fn exact_int_max(self) -> i64 {
        match self {
            Precision::Bf16 => 256,
            Precision::Fp8E4m3 => 16,
        }
    }

    /// Largest `base_bits` (`β = 2^b`) whose balanced digits (magnitude `≤ β/2`)
    /// all have an exact image: `β/2 ≤ exact_int_max` ⇒ `b ≤ log2(2·max)`.
    pub fn max_base_bits(self) -> u32 {
        // exact_int_max is a power of two; β/2 = 2^(b-1) ≤ 2^log2(max) ⇒ b ≤ log2(max)+1.
        (self.exact_int_max() as u64).trailing_zeros() + 1
    }
}

/// Largest contraction depth `K` for which MONOLITHIC f32 accumulation of
/// balanced base-`2^base_bits` digit products is guaranteed exact:
/// `K ≤ 2^24 / (β/2)² = 2^(26 - 2·base_bits)`. Returns 0 when even `K = 1` could
/// overflow (never, for sane bases). This is also the split-K block size.
pub fn max_exact_k(base_bits: u32) -> usize {
    let e = FP32_EXACT_INT_BITS as i64 - 2 * (base_bits as i64 - 1);
    if e <= 0 {
        0
    } else {
        1usize << e
    }
}

/// Balanced base-`2^base_bits` limb count for `max_abs`: smallest `L` with
/// `balanced_span(L) ≥ max_abs`. The binding limit is the POSITIVE tip
/// `(β/2 - 1)·(β^L - 1)/(β - 1)` (the most-positive digit is `β/2 - 1`), so a
/// value at the top of the range keys off `β/2 - 1`, not `β/2`.
pub fn limb_count(max_abs: u128, base_bits: u32) -> usize {
    if max_abs == 0 {
        return 1;
    }
    let mut l = 1usize;
    loop {
        if balanced_span(l, base_bits) >= max_abs as i128 {
            return l;
        }
        l += 1;
    }
}

/// `(β/2 - 1)·(β^l - 1)/(β - 1)` as i128 — the largest magnitude a balanced
/// base-`β` `l`-digit number is guaranteed to represent for EITHER sign.
fn balanced_span(l: usize, base_bits: u32) -> i128 {
    let base: i128 = 1i128 << base_bits;
    let top_digit = base / 2 - 1; // most-positive digit
    let mut acc: i128 = 0;
    let mut pow: i128 = 1;
    for _ in 0..l {
        acc += top_digit * pow;
        pow = pow.saturating_mul(base);
    }
    acc
}

/// The `i`-th balanced base-`2^base_bits` digit of `x` (in `[-β/2, β/2)`).
fn nth_balanced_digit(mut x: i128, i: usize, base_bits: u32) -> i64 {
    let base: i128 = 1i128 << base_bits;
    let half = base / 2;
    for _ in 0..i {
        let mut d = x.rem_euclid(base);
        if d >= half {
            d -= base;
        }
        x = (x - d) / base;
    }
    let mut d = x.rem_euclid(base);
    if d >= half {
        d -= base;
    }
    d as i64
}

fn i128_to_field<F: PrimeField>(v: i128) -> F {
    if v >= 0 {
        F::from(v as u128)
    } else {
        -F::from(v.unsigned_abs())
    }
}

/// One operand decomposed into float limb planes (each digit as an `f32` holding
/// its exact integer image), plus the dyadic scale to divide back out.
struct FloatOperand {
    /// `l` digit planes, each the length of the operand (little-endian across
    /// planes; `planes[i][k]` is the i-th base-`2^base_bits` digit of entry k).
    planes: Vec<Vec<f32>>,
    /// `2^-scale` factor to divide out after recombination (0 for the off-grid
    /// residue path).
    scale: u32,
    off_grid: bool,
}

impl FloatOperand {
    fn limbs(&self) -> usize {
        self.planes.len()
    }
}

/// Decompose an operand into float limb planes at `base_bits` under `prec`.
/// `scale = Some(s)` for an on-grid operand on a known `2^-s` grid (multiply by
/// `2^s` → small integer), `None` for an off-grid gradient (balanced residue).
/// Every digit is checked (debug) to have an exact image in `prec`.
fn decompose<F: PrimeField>(
    evals: &[F],
    scale: Option<u32>,
    base_bits: u32,
    prec: Precision,
) -> FloatOperand {
    assert!(
        base_bits <= prec.max_base_bits(),
        "base_bits {base_bits} exceeds {prec:?} exact-digit range (max {})",
        prec.max_base_bits()
    );
    let (ints, s, off_grid): (Vec<i128>, u32, bool) = match scale {
        Some(s) => {
            let mul = crate::wide::pow2::<F>(s as i32);
            (evals.par_iter().map(|x| balanced_residue(&(*x * mul))).collect(), s, false)
        }
        None => (evals.par_iter().map(balanced_residue).collect(), 0, true),
    };
    let max_abs = ints.par_iter().map(|v| v.unsigned_abs()).max().unwrap_or(0);
    let l = limb_count(max_abs, base_bits);
    let cap = prec.exact_int_max();
    let mut planes = vec![vec![0f32; ints.len()]; l];
    for (i, plane) in planes.iter_mut().enumerate() {
        plane.par_iter_mut().zip(ints.par_iter()).for_each(|(slot, &x)| {
            let d = nth_balanced_digit(x, i, base_bits);
            debug_assert!(d.abs() <= cap, "digit {d} exceeds {prec:?} exact range {cap}");
            *slot = d as f32;
        });
    }
    FloatOperand { planes, scale: s, off_grid }
}

/// The measured cost of one [`ozaki_float_gemm`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FloatSliceReport {
    pub prec: Precision,
    pub base_bits: u32,
    pub l_a: usize,
    pub l_b: usize,
    pub a_off_grid: bool,
    pub b_off_grid: bool,
    /// Total float limb-pair GEMMs = `l_a · l_b`.
    pub limb_gemms: usize,
    /// Split-K block size used for exact f32 accumulation (`= max_exact_k`).
    pub block_k: usize,
    /// Whether the contraction depth exceeded `block_k` (⇒ blocking was needed
    /// for exact accumulation; monolithic f32 would have lost bits).
    pub needed_blocking: bool,
    /// Largest `|f32 block partial|` observed (must stay `≤ 2^24`).
    pub max_block_partial: f64,
}

/// One float limb-pair GEMM `P[i,j] = Σ_k A[i,k]·B[k,j]` computed in genuine f32
/// with split-K blocking: within each block of `block_k` contractions the
/// products accumulate in an f32 accumulator (exact while `≤ 2^24`), and block
/// totals sum in an exact i128 accumulator. Returns the exact integer output and
/// the largest f32 block partial seen (the accumulation-safety witness).
fn limb_gemm_f32_blocked(
    a: &[f32],
    b: &[f32],
    n_i: usize,
    n_k: usize,
    n_j: usize,
    block_k: usize,
) -> (Vec<i128>, f64) {
    assert!(block_k >= 1, "block_k must be >= 1");
    let rows: Vec<(Vec<i128>, f64)> = (0..n_i)
        .into_par_iter()
        .map(|i| {
            let mut row = vec![0i128; n_j];
            let mut max_partial = 0f64;
            let mut k0 = 0usize;
            while k0 < n_k {
                let k1 = (k0 + block_k).min(n_k);
                // f32 block accumulator per output column.
                let mut blk = vec![0f32; n_j];
                for k in k0..k1 {
                    let a_ik = a[k + i * n_k];
                    if a_ik == 0.0 {
                        continue;
                    }
                    for (j, r) in blk.iter_mut().enumerate() {
                        *r += a_ik * b[j + k * n_j];
                    }
                }
                for (j, &f) in blk.iter().enumerate() {
                    max_partial = max_partial.max((f as f64).abs());
                    // f is an exact integer (block kept the sum ≤ 2^24); lift to i128.
                    row[j] += f as i128;
                }
                k0 = k1;
            }
            (row, max_partial)
        })
        .collect();
    let max_partial = rows.iter().map(|(_, m)| *m).fold(0f64, f64::max);
    let mut p = vec![0i128; n_i * n_j];
    for (i, (row, _)) in rows.into_iter().enumerate() {
        p[i * n_j..(i + 1) * n_j].copy_from_slice(&row);
    }
    (p, max_partial)
}

/// Exact float-limb GEMM `C = A·B` (`a` is `n_i×n_k`, `b` is `n_k×n_j`,
/// contraction over `k`) via balanced base-`2^base_bits` limbs run on `prec`
/// float tensor cores (f32-accumulate, split-K blocked). Bit-identical to
/// `matmul_field` by the Z→F ring homomorphism (limb products recombine in the
/// field, the `2^-(s_a+s_b)` unscale is a field identity). `s_a`/`s_b` are the
/// known dyadic scales (`None` = off-grid gradient → balanced residue).
pub fn ozaki_float_gemm<F: PrimeField>(
    a: &Matrix<F>,
    s_a: Option<u32>,
    b: &Matrix<F>,
    s_b: Option<u32>,
    base_bits: u32,
    prec: Precision,
) -> (Matrix<F>, FloatSliceReport) {
    assert_eq!(a.n_col_vars, b.n_row_vars, "contraction dimension mismatch");
    let n_i = 1usize << a.n_row_vars;
    let n_k = 1usize << a.n_col_vars;
    let n_j = 1usize << b.n_col_vars;

    let oa = decompose(&a.evals, s_a, base_bits, prec);
    let ob = decompose(&b.evals, s_b, base_bits, prec);
    let (l_a, l_b) = (oa.limbs(), ob.limbs());
    let block_k = max_exact_k(base_bits);
    assert!(block_k >= 1, "base_bits {base_bits} too wide for any exact f32 block");

    // C_field = Σ_{i,j} 2^(base_bits·(i+j)) · lift(A_i·B_j), then × 2^-(s_a+s_b).
    let plane = n_i * n_j;
    let mut c = vec![F::zero(); plane];
    let mut max_block_partial = 0f64;
    for i in 0..l_a {
        for j in 0..l_b {
            let (p, mp) =
                limb_gemm_f32_blocked(&oa.planes[i], &ob.planes[j], n_i, n_k, n_j, block_k);
            max_block_partial = max_block_partial.max(mp);
            let shift = crate::wide::pow2::<F>(base_bits as i32 * (i + j) as i32);
            c.par_iter_mut().zip(p.into_par_iter()).for_each(|(c_ij, p_ij)| {
                *c_ij += i128_to_field::<F>(p_ij) * shift;
            });
        }
    }
    let unscale = crate::wide::pow2::<F>(-((oa.scale + ob.scale) as i32));
    c.par_iter_mut().for_each(|c_ij| *c_ij *= unscale);

    let report = FloatSliceReport {
        prec,
        base_bits,
        l_a,
        l_b,
        a_off_grid: oa.off_grid,
        b_off_grid: ob.off_grid,
        limb_gemms: l_a * l_b,
        block_k,
        needed_blocking: n_k > block_k,
        max_block_partial,
    };
    (Matrix::new(c, a.n_row_vars, b.n_col_vars), report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bf16::Bf16;
    use crate::fp8::Fp8;
    use crate::goldilocks::Goldilocks;
    use crate::matmul::matmul_field;
    use ark_ff::{PrimeField, UniformRand};
    use ark_std::{rand::Rng, test_rng};

    type F = Goldilocks;

    fn on_grid<R: Rng>(nrv: usize, ncv: usize, bound: i64, s: u32, rng: &mut R) -> Matrix<F> {
        let scale = crate::wide::pow2::<F>(-(s as i32));
        let evals: Vec<F> = (0..(1usize << (nrv + ncv)))
            .map(|_| {
                let v = rng.gen_range(-bound..=bound);
                let f = if v >= 0 { F::from(v as u64) } else { -F::from((-v) as u64) };
                f * scale
            })
            .collect();
        Matrix::new(evals, nrv, ncv)
    }

    fn off_grid<R: Rng>(nrv: usize, ncv: usize, rng: &mut R) -> Matrix<F> {
        let mut evals: Vec<F> = (0..(1usize << (nrv + ncv))).map(|_| F::rand(rng)).collect();
        // Pin entry 0 near p/2 so the worst-case (widest) decomposition is hit.
        let bi = <F as PrimeField>::MODULUS;
        let p = bi.as_ref()[0] as u128; // Goldilocks modulus fits one limb
        evals[0] = F::from((p - 1) / 2);
        Matrix::new(evals, nrv, ncv)
    }

    /// Every balanced digit at a bf16-usable base has an EXACT bf16 image (round
    /// trip through the real Bf16 type is the identity) — condition (1) of the
    /// Ozaki exactness argument.
    #[test]
    fn bf16_represents_every_digit_exactly() {
        for base_bits in 1..=Precision::Bf16.max_base_bits() {
            let base = 1i64 << base_bits;
            for d in (-base / 2)..(base / 2) {
                let round = Bf16::quantize(d as f64).dequantize();
                assert_eq!(round, d as f64, "bf16 must represent digit {d} exactly (base 2^{base_bits})");
            }
        }
    }

    /// Same for fp8-e4m3 over its (narrower) exact-digit range.
    #[test]
    fn fp8_represents_every_digit_exactly() {
        for base_bits in 1..=Precision::Fp8E4m3.max_base_bits() {
            let base = 1i64 << base_bits;
            for d in (-base / 2)..(base / 2) {
                let round = Fp8::quantize(d as f64).dequantize();
                assert_eq!(round, d as f64, "fp8 must represent digit {d} exactly (base 2^{base_bits})");
            }
        }
    }

    /// THE bit-exact gate: an off-grid gradient × on-grid activation GEMM via
    /// bf16 base-256 float limbs equals `matmul_field` bit-for-bit — and the f32
    /// accumulation stayed within 2^24 (exact) at every block.
    #[test]
    fn bf16_grad_times_activation_is_bit_identical() {
        let mut rng = test_rng();
        for &(ni, nk, nj) in &[(1, 3, 2), (2, 4, 3), (3, 3, 3), (2, 5, 4)] {
            let grad = off_grid(ni, nk, &mut rng);
            let act = on_grid(nk, nj, 127, 9, &mut rng);
            let want = matmul_field(&grad, &act);
            let (got, rep) = ozaki_float_gemm(&grad, None, &act, Some(9), 8, Precision::Bf16);
            assert_eq!(got.evals, want.evals, "bf16 float-limb GEMM must equal field GEMM");
            assert!(rep.a_off_grid && !rep.b_off_grid);
            assert_eq!(rep.l_a, 9, "full-width residue = 9 bf16 base-256 limbs (same as int8)");
            assert_eq!(rep.l_b, 1, "fp8-sized activation = 1 limb");
            assert!(
                rep.max_block_partial <= (1u64 << FP32_EXACT_INT_BITS) as f64,
                "f32 block partial {} exceeded 2^24 (accumulation not exact)",
                rep.max_block_partial
            );
        }
    }

    /// Deeper contraction than a single bf16 block (`n_k = 4096 > block_k = 1024`)
    /// still matches the field GEMM — proving split-K blocking preserves
    /// exactness where monolithic f32 accumulation would not.
    #[test]
    fn bf16_split_k_blocking_stays_exact_past_one_block() {
        let mut rng = test_rng();
        let grad = off_grid(1, 12, &mut rng); // n_k = 4096
        let act = on_grid(12, 1, 127, 9, &mut rng);
        let want = matmul_field(&grad, &act);
        let (got, rep) = ozaki_float_gemm(&grad, None, &act, Some(9), 8, Precision::Bf16);
        assert_eq!(got.evals, want.evals, "blocked bf16 GEMM must equal field GEMM at depth 4096");
        assert_eq!(rep.block_k, 1024, "bf16 base-256 block size is 2^(26-16)=1024");
        assert!(rep.needed_blocking, "n_k=4096 exceeds one block");
        assert!(rep.max_block_partial <= (1u64 << FP32_EXACT_INT_BITS) as f64);
    }

    /// bf16 base-64 (`b=6`) needs no blocking for any 1B contraction
    /// (`block_k = 16384 ≥ 8192`), trading extra slices for a blocking-free
    /// kernel — still bit-identical.
    #[test]
    fn bf16_base64_blocking_free_and_exact() {
        let mut rng = test_rng();
        let grad = off_grid(2, 5, &mut rng);
        let act = on_grid(5, 3, 127, 9, &mut rng);
        let want = matmul_field(&grad, &act);
        let (got, rep) = ozaki_float_gemm(&grad, None, &act, Some(9), 6, Precision::Bf16);
        assert_eq!(got.evals, want.evals);
        assert_eq!(rep.block_k, 16384, "base-64 f32 block = 2^(26-12)");
        assert_eq!(rep.l_a, 11, "full-width residue = 11 base-64 limbs (vs 9 for base-256)");
        assert!(!rep.needed_blocking, "n_k=32 < 16384: no blocking for any 1B contraction");
    }

    /// grad × grad (both off-grid) at bf16 base-256: still exact; worst-case
    /// 9×9 = 81 float limb GEMMs (same structure as the int8 path).
    #[test]
    fn bf16_grad_times_grad_is_bit_identical() {
        let mut rng = test_rng();
        let a = off_grid(2, 4, &mut rng);
        let b = off_grid(4, 3, &mut rng);
        let want = matmul_field(&a, &b);
        let (got, rep) = ozaki_float_gemm(&a, None, &b, None, 8, Precision::Bf16);
        assert_eq!(got.evals, want.evals);
        assert_eq!(rep.limb_gemms, 81, "grad×grad worst case = 81 bf16 limb GEMMs");
    }

    /// Accumulation-safety characterization: `max_exact_k` matches the closed
    /// form and the base/limb/block economics are as documented.
    #[test]
    fn accumulation_bounds_characterization() {
        // K bound = 2^(26 - 2b).
        assert_eq!(max_exact_k(8), 1024); // bf16 base-256
        assert_eq!(max_exact_k(6), 16384); // bf16 base-64
        assert_eq!(max_exact_k(4), 1 << 18); // fp8/bf16 base-16
        // Base caps per format.
        assert_eq!(Precision::Bf16.max_base_bits(), 9); // β/2 ≤ 256
        assert_eq!(Precision::Fp8E4m3.max_base_bits(), 5); // β/2 ≤ 16
        // Slice counts for a full-width Goldilocks residue (~p/2).
        let bi = <F as PrimeField>::MODULUS;
        let p_half = (bi.as_ref()[0] as u128) / 2;
        assert_eq!(limb_count(p_half, 8), 9, "bf16 base-256: 9 limbs (matches int8)");
        assert_eq!(limb_count(p_half, 6), 11, "bf16 base-64: 11 limbs");
        assert_eq!(limb_count(p_half, 4), 17, "base-16 (fp8): 17 limbs");
    }

    /// The f32 blocked limb GEMM is itself exact vs a pure integer reference —
    /// isolates the accumulation-safety claim from the field recombine.
    #[test]
    fn f32_blocked_limb_gemm_equals_integer_reference() {
        let mut rng = test_rng();
        let (n_i, n_k, n_j) = (3usize, 4096usize, 2usize);
        // Digits in the bf16 base-256 balanced range [-128, 127].
        let a: Vec<f32> = (0..n_i * n_k).map(|_| rng.gen_range(-128..=127) as f32).collect();
        let b: Vec<f32> = (0..n_k * n_j).map(|_| rng.gen_range(-128..=127) as f32).collect();
        let (got, max_partial) = limb_gemm_f32_blocked(&a, &b, n_i, n_k, n_j, max_exact_k(8));
        assert!(max_partial <= (1u64 << FP32_EXACT_INT_BITS) as f64);
        // Integer reference.
        for i in 0..n_i {
            for j in 0..n_j {
                let mut acc = 0i128;
                for k in 0..n_k {
                    acc += a[k + i * n_k] as i128 * b[j + k * n_j] as i128;
                }
                assert_eq!(got[i * n_j + j], acc, "blocked f32 GEMM must equal integer GEMM");
            }
        }
    }

    /// On-grid forward regime (fp8-sized both sides) stays 1-slice and exact at
    /// bf16 base-256 — the float path does not regress the forward case.
    #[test]
    fn bf16_on_grid_forward_stays_one_slice() {
        let mut rng = test_rng();
        let a = on_grid(2, 4, 127, 9, &mut rng);
        let b = on_grid(4, 3, 127, 9, &mut rng);
        let want = matmul_field(&a, &b);
        let (got, rep) = ozaki_float_gemm(&a, Some(9), &b, Some(9), 8, Precision::Bf16);
        assert_eq!(got.evals, want.evals);
        assert_eq!(rep.l_a, 1);
        assert_eq!(rep.l_b, 1);
        assert_eq!(rep.limb_gemms, 1);
    }

    /// Report (ignored): bf16 vs fp8 slice-count + accumulation economics for the
    /// real Llama-3.2-1B backward operands.
    /// `cargo test --lib -- --ignored --nocapture ozaki_float::tests::float_slice_report`.
    #[test]
    #[ignore]
    fn float_slice_report() {
        let bi = <F as PrimeField>::MODULUS;
        let p_half = (bi.as_ref()[0] as u128) / 2;
        println!("\n=== ozaki_float: bf16/fp8-limb economics (full-width Goldilocks gradient) ===");
        println!(
            "{:<18} {:>4} {:>7} {:>10} {:>10}",
            "config", "b", "limbs", "block_K", "blocks@8192"
        );
        for (name, prec, b) in [
            ("bf16 base-256", Precision::Bf16, 8u32),
            ("bf16 base-128", Precision::Bf16, 7),
            ("bf16 base-64", Precision::Bf16, 6),
            ("fp8 base-16", Precision::Fp8E4m3, 4),
        ] {
            let l = limb_count(p_half, b);
            let bk = max_exact_k(b);
            let blocks = (8192 + bk - 1) / bk;
            println!("{name:<18} {b:>4} {l:>7} {bk:>10} {blocks:>10}");
        }
        println!("int8 (ozaki_grad) reference: 9 limbs, exact int32 accum to K=2^18 (no blocking).");
        println!("Read: bf16 base-256 matches int8's 9 limbs but needs 8 f32 blocks at K=8192;");
        println!("      bf16 base-64 is blocking-free (1 block) at 11 limbs. The win is bf16");
        println!("      tensor-core throughput over int8 on Blackwell, not the slice count.");
    }
}
