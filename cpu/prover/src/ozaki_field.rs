//! Ozaki (exact int8-limb) GEMM applied to the CRYPTO FIELD GEMMs.
//!
//! `ozaki_int8`/`ozaki_grad` move the WITNESS matmuls onto int8 tensor cores. The
//! remaining prove cost is CRYPTO-dominated, and much of that crypto is ALSO
//! structured field linear algebra:
//!
//!   * the eq-weighted OPERAND CONSTRUCTION in `stark::attn::ext`
//!     (`prove_matmul_virtual_ext` / `_batch`): `f[k] = Σ_i eq_row[i]·a[i][k]`,
//!   * the matmul-virtual RESTRICTION `sumcheck_ext::restrict_base_by_ext`
//!     (base-matrix × GF(p²) eq-vector GEMV) and `eval_base_at_ext[_multi]`.
//!
//! In every one of these the shape is `base-witness  ×  extension-eq-vector`:
//! one operand is a BASE Goldilocks witness/eq that lives on a known dyadic grid
//! (fp8/bf16 → few balanced int8 limbs), the other is a GF(p²) Fiat–Shamir
//! CHALLENGE (or an eq-vector derived from one), which is a UNIFORM-RANDOM
//! full-width residue — so each of its two components decomposes into ~9 balanced
//! int8 limbs, exactly like an off-grid gradient in `ozaki_grad`.
//!
//! ## The one structural fact that makes this clean
//!
//! A GF(p²) element `e = c0 + c1·X` times a LIFTED base element `lift(m) = m +
//! 0·X` has NO nonresidue cross-term (the X-part of `lift(m)` is zero):
//!
//! ```text
//! e · lift(m) = (c0·m) + (c1·m)·X = E::new(c0·m, c1·m).
//! ```
//!
//! So a base-matrix × GF(p²)-vector contraction is EXACTLY TWO independent
//! base×base contractions (against `c0` and against `c1`), recombined as the two
//! components of the extension output. There is never a base×extension int8 GEMM
//! with nonresidue arithmetic inside — only base×base int8 GEMMs. That is what
//! this module builds: an exact int8-limb GEMM for
//!   (a) base × base   (the primitive), and
//!   (b) base-matrix × GF(p²)-vector   (the restriction shape), built on (a).
//!
//! Bit-exactness is inherited from the same ring-homomorphism argument as
//! `ozaki_int8`/`ozaki_grad`: each operand maps to an exact integer image under
//! `Z → F` (balanced base-256 limbs), the int8 limb-pair products recombine in
//! the field with `2^(8(i+j))` shifts, and the `2^-s` unscale is a field
//! identity. The GPU follow-up (owned by the concurrent GPU-crypto agent)
//! replaces only the inner `int8×int8→int32` limb GEMM with a tensor-core call;
//! the decomposition and recombination here are the CPU reference it mirrors.
//!
//! ## Honest economics (see the slice-count report + tests)
//!
//! The ext-challenge side is full-width → 9 limbs; the base side is fp8-ish → 1
//! limb. The restriction is TWO components. So the restriction costs
//! `2 · 9 · l_base ≈ 18` int8 limb-GEMMs to replace a base×ext GEMV that the CPU
//! does in `2·rows·cols` Goldilocks mults (GF(p²)=2 base mults per MAC) and that
//! #18's `gl2_restrict` already GPU-offloads on CUDA cores. Whether Ozaki-ing it
//! wins is decided by shape, not by the limb trick — see `slice_count_report`
//! and the module's closing verdict.

use crate::goldilocks::{Goldilocks, Goldilocks2};
use crate::matmul::Matrix;
use crate::ozaki_grad::{balanced_limb_count_exact, balanced_residue};
use ark_ff::Zero;
use rayon::prelude::*;

type B = Goldilocks;
type E = Goldilocks2;

/// The `i`-th balanced base-256 digit of `x` (digit in `[-128, 127]`), computed
/// without materializing lower limbs. Exact: `x == Σ_i out_i · 256^i`.
fn nth_balanced_limb(mut x: i128, i: usize) -> i8 {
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

fn i128_to_field(v: i128) -> B {
    if v >= 0 {
        B::from(v as u128)
    } else {
        -B::from(v.unsigned_abs())
    }
}

/// Split a flat integer slice into `l` balanced base-256 digit planes (each the
/// same length as the input, little-endian across planes; planes never alias).
fn split_planes(ints: &[i128], l: usize) -> Vec<Vec<i8>> {
    let mut planes = vec![vec![0i8; ints.len()]; l];
    for (i, plane) in planes.iter_mut().enumerate() {
        plane
            .par_iter_mut()
            .zip(ints.par_iter())
            .for_each(|(slot, &x)| *slot = nth_balanced_limb(x, i));
    }
    planes
}

/// One BASE operand decomposed into int8 limb planes for the Ozaki recombination.
///
/// `scale` is the `2^-scale` factor to divide back out after recombination;
/// `off_grid` records whether the operand declined the small-int grid (the
/// full-width path — the ext-challenge case).
pub struct BaseOperand {
    planes: Vec<Vec<i8>>,
    scale: u32,
    off_grid: bool,
}

impl BaseOperand {
    /// Balanced int8-limb count (the "slices" for this operand).
    pub fn limbs(&self) -> usize {
        self.planes.len()
    }
    /// Whether this operand used the full-width balanced-residue path.
    pub fn off_grid(&self) -> bool {
        self.off_grid
    }
}

/// Decompose a base-field slice into int8 limb planes under an explicit scale
/// policy (mirrors `ozaki_grad::decompose_operand_scaled`, specialized to
/// Goldilocks so the GPU-crypto agent has a base-only entry point):
///
///  * `Some(s)` — an ON-GRID operand (a base witness/eq on a KNOWN `2^-s` dyadic
///    grid). `x·2^s` is a small signed integer whose balanced residue is that
///    integer → few limbs. This is the base-witness / eq-weight side.
///  * `None` — an OFF-GRID operand (a GF(p²) challenge component, uniform-random
///    full-width). Uses the balanced residue `g' ∈ (-p/2, p/2]` directly → up to
///    9 balanced int8 limbs, scale 0 (`lift(g') = g`). This is the challenge side.
pub fn decompose_base(evals: &[B], scale: Option<u32>) -> BaseOperand {
    match scale {
        Some(s) => {
            let mul = crate::wide::pow2::<B>(s as i32);
            let ints: Vec<i128> = evals.par_iter().map(|x| balanced_residue(&(*x * mul))).collect();
            let max_abs = ints.par_iter().map(|v| v.unsigned_abs()).max().unwrap_or(0);
            let l = balanced_limb_count_exact(max_abs);
            BaseOperand { planes: split_planes(&ints, l), scale: s, off_grid: false }
        }
        None => {
            let res: Vec<i128> = evals.par_iter().map(balanced_residue).collect();
            let max_abs = res.par_iter().map(|v| v.unsigned_abs()).max().unwrap_or(0);
            let l = balanced_limb_count_exact(max_abs);
            BaseOperand { planes: split_planes(&res, l), scale: 0, off_grid: true }
        }
    }
}

/// One `int8 × int8 → int32` limb-pair GEMM (`a` is `n_i×n_k` row-major, `b` is
/// `n_k×n_j` row-major): `P[i,j] = Σ_k a[i,k]·b[k,j]`, accumulated in i64.
/// Returns the int32 output AND the max `|accumulator|` (int32-sufficiency
/// witness). This is EXACTLY the kernel a WMMA int8 tensor-core call replaces —
/// the GPU-crypto agent swaps this body for a device call, unchanged interface.
fn limb_gemm_cpu(a: &[i8], b: &[i8], n_i: usize, n_k: usize, n_j: usize) -> (Vec<i32>, i64) {
    let rows: Vec<(Vec<i32>, i64)> = (0..n_i)
        .into_par_iter()
        .map(|i| {
            let mut row = vec![0i64; n_j];
            for k in 0..n_k {
                let a_ik = a[k + i * n_k] as i64;
                if a_ik == 0 {
                    continue;
                }
                for (j, r) in row.iter_mut().enumerate() {
                    *r += a_ik * b[j + k * n_j] as i64;
                }
            }
            let local_max = row.iter().map(|v| v.unsigned_abs()).max().unwrap_or(0);
            let out: Vec<i32> = row
                .into_iter()
                .map(|v| {
                    debug_assert!(
                        v >= i32::MIN as i64 && v <= i32::MAX as i64,
                        "limb-pair accumulation {v} overflows int32 tensor-core output"
                    );
                    v as i32
                })
                .collect();
            (out, local_max as i64)
        })
        .collect();
    let max_abs = rows.iter().map(|(_, m)| *m).max().unwrap_or(0);
    let mut p = vec![0i32; n_i * n_j];
    for (i, (row, _)) in rows.into_iter().enumerate() {
        p[i * n_j..(i + 1) * n_j].copy_from_slice(&row);
    }
    (p, max_abs)
}

/// Cost / soundness witness for one Ozaki field contraction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FieldSliceReport {
    /// int8 limbs the `a` operand decomposed into.
    pub l_a: usize,
    /// int8 limbs the `b` operand decomposed into.
    pub l_b: usize,
    /// `a` used the off-grid (full-width) path (the ext-challenge case).
    pub a_off_grid: bool,
    /// `b` used the off-grid (full-width) path.
    pub b_off_grid: bool,
    /// Total `int8×int8→int32` limb-pair GEMMs = `l_a · l_b`.
    pub limb_gemms: usize,
    /// Largest `|accumulator|` over all limb GEMMs (int32-sufficiency witness).
    pub max_abs_accum: i64,
    /// Accumulator bit-width actually needed: `ceil(log2(max_abs_accum))+1`.
    pub accum_bits: u32,
}

/// Core: exact int8-limb base contraction `C = A·B` from pre-decomposed operands.
/// `a` = `n_i×n_k`, `b` = `n_k×n_j`, contraction over `k`. Returns the field
/// matrix (row-major, `n_i×n_j`) and the report. Bit-identical to the field GEMM.
fn contract(oa: &BaseOperand, ob: &BaseOperand, n_i: usize, n_k: usize, n_j: usize) -> (Vec<B>, FieldSliceReport) {
    let (l_a, l_b) = (oa.limbs(), ob.limbs());
    let mut c = vec![B::zero(); n_i * n_j];
    let mut max_abs_accum = 0i64;
    for i in 0..l_a {
        for j in 0..l_b {
            let (p, m) = limb_gemm_cpu(&oa.planes[i], &ob.planes[j], n_i, n_k, n_j);
            max_abs_accum = max_abs_accum.max(m);
            let shift = crate::wide::pow2::<B>(8 * (i + j) as i32);
            c.par_iter_mut().zip(p.into_par_iter()).for_each(|(c_ij, p_ij)| {
                *c_ij += i128_to_field(p_ij as i128) * shift;
            });
        }
    }
    let unscale = crate::wide::pow2::<B>(-((oa.scale + ob.scale) as i32));
    c.par_iter_mut().for_each(|c_ij| *c_ij *= unscale);
    let accum_bits = if max_abs_accum == 0 { 0 } else { (64 - (max_abs_accum as u64).leading_zeros()) + 1 };
    let report = FieldSliceReport {
        l_a,
        l_b,
        a_off_grid: oa.off_grid,
        b_off_grid: ob.off_grid,
        limb_gemms: l_a * l_b,
        max_abs_accum,
        accum_bits,
    };
    (c, report)
}

/// (a) Exact int8-limb BASE×BASE GEMM `C = A·B` (`a` is `n_i×n_k`, `b` is
/// `n_k×n_j`, contraction over `k`), with each operand's KNOWN dyadic scale
/// supplied (`Some(s)` on-grid, `None` off-grid/full-width). Bit-identical to
/// `crate::matmul::matmul_field` over Goldilocks.
///
/// This is the primitive both the eq-weighted operand build and the restriction
/// GEMV reduce to (the latter runs it twice, once per GF(p²) component).
pub fn base_gemm_scaled(
    a: &Matrix<B>,
    s_a: Option<u32>,
    b: &Matrix<B>,
    s_b: Option<u32>,
) -> (Matrix<B>, FieldSliceReport) {
    assert_eq!(a.n_col_vars, b.n_row_vars, "contraction dimension mismatch");
    let n_i = 1usize << a.n_row_vars;
    let n_k = 1usize << a.n_col_vars;
    let n_j = 1usize << b.n_col_vars;
    let oa = decompose_base(&a.evals, s_a);
    let ob = decompose_base(&b.evals, s_b);
    let (c, report) = contract(&oa, &ob, n_i, n_k, n_j);
    (Matrix::new(c, a.n_row_vars, b.n_col_vars), report)
}

/// Cost / soundness witness for one Ozaki base-matrix × GF(p²)-vector restriction
/// (the base×ext GEMV shape). The restriction is TWO base×base contractions (one
/// per GF(p²) component of the eq vector), so the honest limb-GEMM total is the
/// sum of both components' `eq_limbs · base_limbs`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RestrictSliceReport {
    /// int8 limbs the eq c0-component decomposed into (full-width challenge → ~9).
    pub eq_c0_limbs: usize,
    /// int8 limbs the eq c1-component decomposed into (full-width challenge → ~9).
    pub eq_c1_limbs: usize,
    /// int8 limbs the BASE matrix decomposed into (on-grid witness → few).
    pub base_limbs: usize,
    /// Total `int8×int8→int32` limb-pair GEMMs across both components:
    /// `(eq_c0_limbs + eq_c1_limbs) · base_limbs`.
    pub limb_gemms: usize,
    /// Largest `|accumulator|` over all limb GEMMs (int32-sufficiency witness).
    pub max_abs_accum: i64,
    /// Accumulator bit-width actually needed.
    pub accum_bits: u32,
}

/// (b) Exact int8-limb BASE-matrix × GF(p²)-eq-vector restriction — the
/// `sumcheck_ext::restrict_base_by_ext` shape, done on int8 limbs. Bit-identical
/// to it: `collapse_rows` ⇒ `out[c] = Σ_r eq[r]·M[r][c]` (len `cols`, `eq` len
/// `rows`); else `out[r] = Σ_c eq[c]·M[r][c]` (len `rows`, `eq` len `cols`).
///
/// The GF(p²) eq-vector `e = c0 + c1·X` times the LIFTED base matrix has no
/// nonresidue cross-term, so this splits into TWO base×base contractions (the
/// `contract` primitive), one against `c0` and one against `c1`, recombined as
/// `out = E::new(out_c0, out_c1)`. `s_m` is the base matrix's KNOWN dyadic scale
/// (`Some(s)` on-grid witness → few limbs; `None` full-width). The eq components
/// are always full-width (a uniform-random FS challenge) → ~9 limbs each.
///
/// This is the CPU reference the GPU-crypto agent mirrors: it can decompose the
/// eq components + base matrix, then issue the (eq_c0/eq_c1 × base) int8 limb
/// GEMMs on tensor cores and recombine with the same field shifts.
pub fn restrict_base_by_ext_ozaki(
    m: &[B],
    eq: &[E],
    rows: usize,
    cols: usize,
    collapse_rows: bool,
    s_m: Option<u32>,
) -> (Vec<E>, RestrictSliceReport) {
    assert_eq!(m.len(), rows * cols, "matrix shape");
    assert_eq!(eq.len(), if collapse_rows { rows } else { cols }, "eq length");

    // Split the GF(p²) eq-vector into its two base components.
    let eq_c0: Vec<B> = eq.iter().map(|e| e.c0).collect();
    let eq_c1: Vec<B> = eq.iter().map(|e| e.c1).collect();

    // Decompose once: eq components are full-width (None); base matrix at its
    // known dyadic scale.
    let oe0 = decompose_base(&eq_c0, None);
    let oe1 = decompose_base(&eq_c1, None);
    let om = decompose_base(m, s_m);

    // Arrange the contraction dims so `contract` computes the requested GEMV.
    //  collapse_rows: eq (1×rows) · M (rows×cols) → 1×cols.
    //  else:          M (rows×cols) · eq (cols×1) → rows×1.
    let (out_c0, r0, out_c1, r1) = if collapse_rows {
        let (c0, r0) = contract(&oe0, &om, 1, rows, cols);
        let (c1, r1) = contract(&oe1, &om, 1, rows, cols);
        (c0, r0, c1, r1)
    } else {
        let (c0, r0) = contract(&om, &oe0, rows, cols, 1);
        let (c1, r1) = contract(&om, &oe1, rows, cols, 1);
        (c0, r0, c1, r1)
    };

    let out: Vec<E> = out_c0.into_iter().zip(out_c1).map(|(a, b)| E::new(a, b)).collect();
    let max_abs_accum = r0.max_abs_accum.max(r1.max_abs_accum);
    let accum_bits = if max_abs_accum == 0 { 0 } else { (64 - (max_abs_accum as u64).leading_zeros()) + 1 };
    let report = RestrictSliceReport {
        eq_c0_limbs: oe0.limbs(),
        eq_c1_limbs: oe1.limbs(),
        base_limbs: om.limbs(),
        limb_gemms: r0.limb_gemms + r1.limb_gemms,
        max_abs_accum,
        accum_bits,
    };
    (out, report)
}

/// (b, GEMM regime) Restrict ONE base matrix by MANY GF(p²) eq-vectors at once —
/// the `eval_base_at_ext_multi` / batched-operand shape. Stacking the `P` eq
/// vectors turns the per-vector rank-deficient GEMV into a genuine base×base GEMM
/// (contraction axis shared, `N = P`), and the base matrix is decomposed ONCE and
/// reused across all `P` points. This is the ONLY regime where Ozaki-ing the
/// crypto GEMM can pay off on tensor cores (a single restriction is a GEMV that
/// leaves tensor cores idle — see the module verdict). Bit-identical to calling
/// [`restrict_base_by_ext_ozaki`] `P` times.
///
/// Returns `out[q]` = the restriction of `m` by `eqs[q]` (each `len` = `cols` for
/// `collapse_rows`, else `rows`), plus one shared report.
pub fn restrict_base_by_ext_multi_ozaki(
    m: &[B],
    eqs: &[Vec<E>],
    rows: usize,
    cols: usize,
    collapse_rows: bool,
    s_m: Option<u32>,
) -> (Vec<Vec<E>>, RestrictSliceReport) {
    assert_eq!(m.len(), rows * cols, "matrix shape");
    assert!(!eqs.is_empty(), "at least one eq-vector");
    let eq_len = if collapse_rows { rows } else { cols };
    for e in eqs {
        assert_eq!(e.len(), eq_len, "all eq-vectors share the collapse arity");
    }
    let p = eqs.len();
    let out_len = if collapse_rows { cols } else { rows };

    // Decompose the base matrix ONCE (the reused operand). eq components are
    // full-width; stack all P into a base×base GEMM shape.
    let om = decompose_base(m, s_m);

    let (out_c0, r0, out_c1, r1) = if collapse_rows {
        // eq_stack (P×rows) · M (rows×cols) → P×cols.
        let c0_stack: Vec<B> = eqs.iter().flat_map(|e| e.iter().map(|x| x.c0)).collect();
        let c1_stack: Vec<B> = eqs.iter().flat_map(|e| e.iter().map(|x| x.c1)).collect();
        let oe0 = decompose_base(&c0_stack, None);
        let oe1 = decompose_base(&c1_stack, None);
        let (c0, r0) = contract(&oe0, &om, p, rows, cols);
        let (c1, r1) = contract(&oe1, &om, p, rows, cols);
        (c0, r0, c1, r1)
    } else {
        // M (rows×cols) · eq_stackᵀ (cols×P) → rows×P; eq_bmat[c][q] = eqs[q][c].
        let mut c0_bmat = vec![B::zero(); cols * p];
        let mut c1_bmat = vec![B::zero(); cols * p];
        for (q, e) in eqs.iter().enumerate() {
            for (c, x) in e.iter().enumerate() {
                c0_bmat[c * p + q] = x.c0;
                c1_bmat[c * p + q] = x.c1;
            }
        }
        let oe0 = decompose_base(&c0_bmat, None);
        let oe1 = decompose_base(&c1_bmat, None);
        let (c0, r0) = contract(&om, &oe0, rows, cols, p);
        let (c1, r1) = contract(&om, &oe1, rows, cols, p);
        (c0, r0, c1, r1)
    };

    // Un-stack: out[q][o]. Row-major layout is (P × out_len) when collapse_rows
    // (index q*out_len+o) and (out_len × P) otherwise (index o*p+q).
    let out: Vec<Vec<E>> = (0..p)
        .map(|q| {
            (0..out_len)
                .map(|o| {
                    let idx = if collapse_rows { q * out_len + o } else { o * p + q };
                    E::new(out_c0[idx], out_c1[idx])
                })
                .collect()
        })
        .collect();

    let max_abs_accum = r0.max_abs_accum.max(r1.max_abs_accum);
    let accum_bits = if max_abs_accum == 0 { 0 } else { (64 - (max_abs_accum as u64).leading_zeros()) + 1 };
    // The eq operand is 'a' when collapse_rows, else 'b'.
    let (eq_c0_limbs, eq_c1_limbs) =
        if collapse_rows { (r0.l_a, r1.l_a) } else { (r0.l_b, r1.l_b) };
    let report = RestrictSliceReport {
        eq_c0_limbs,
        eq_c1_limbs,
        base_limbs: om.limbs(),
        limb_gemms: r0.limb_gemms + r1.limb_gemms,
        max_abs_accum,
        accum_bits,
    };
    (out, report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matmul::matmul_field;
    use crate::sumcheck_ext::restrict_base_by_ext;
    use ark_ff::UniformRand;
    use ark_std::{rand::Rng, test_rng};

    /// On-grid small-int matrix `m · 2^-s` (base witness / eq-weight regime).
    fn on_grid<R: Rng>(nrv: usize, ncv: usize, bound: i64, s: u32, rng: &mut R) -> Matrix<B> {
        let scale = crate::wide::pow2::<B>(-(s as i32));
        let evals: Vec<B> = (0..(1usize << (nrv + ncv)))
            .map(|_| {
                let v = rng.gen_range(-bound..=bound);
                let f = if v >= 0 { B::from(v as u64) } else { -B::from((-v) as u64) };
                f * scale
            })
            .collect();
        Matrix::new(evals, nrv, ncv)
    }

    /// Off-grid full-width matrix: arbitrary Goldilocks residues (the ext-challenge
    /// regime once split into base components). Entry 0 pinned near p/2 to force
    /// the worst-case 9-limb decomposition deterministically.
    fn full_width<R: Rng>(nrv: usize, ncv: usize, rng: &mut R) -> Matrix<B> {
        use ark_ff::PrimeField;
        let mut evals: Vec<B> = (0..(1usize << (nrv + ncv))).map(|_| B::rand(rng)).collect();
        let p = {
            let bi = B::MODULUS;
            let limbs: &[u64] = bi.as_ref();
            limbs[0] as u128
        };
        evals[0] = B::from((p - 1) / 2);
        Matrix::new(evals, nrv, ncv)
    }

    /// (a) base×base int8-limb GEMM is bit-identical to the field GEMM. On-grid
    /// fp8-ish operands stay 1-slice; a full-width operand takes 9.
    #[test]
    fn base_gemm_matches_field_gemm() {
        let mut rng = test_rng();
        for &(ni, nk, nj) in &[(1, 3, 2), (2, 4, 3), (3, 3, 3), (2, 5, 4)] {
            let a = on_grid(ni, nk, 127, 9, &mut rng);
            let b = on_grid(nk, nj, 127, 9, &mut rng);
            let want = matmul_field(&a, &b);
            let (got, rep) = base_gemm_scaled(&a, Some(9), &b, Some(9));
            assert_eq!(got.evals, want.evals, "base×base ozaki must equal field GEMM");
            assert_eq!(rep.l_a, 1, "fp8-sized on-grid operand is 1 slice");
            assert_eq!(rep.l_b, 1);
            assert_eq!(rep.limb_gemms, 1);
        }
    }

    /// A full-width (ext-challenge-component) base operand needs 9 limbs; against
    /// an fp8-ish base operand the contraction is 9 int8 limb-GEMMs — the crypto
    /// analogue of `ozaki_grad`'s grad×activation, and still bit-exact.
    #[test]
    fn full_width_times_on_grid_is_bit_exact_and_nine_slice() {
        let mut rng = test_rng();
        for &(ni, nk, nj) in &[(1, 3, 2), (2, 4, 3), (3, 3, 3)] {
            let chal = full_width(ni, nk, &mut rng); // ext-challenge component
            let wit = on_grid(nk, nj, 127, 9, &mut rng); // base witness on 2^-9 grid
            let want = matmul_field(&chal, &wit);
            let (got, rep) = base_gemm_scaled(&chal, None, &wit, Some(9));
            assert_eq!(got.evals, want.evals, "full-width×on-grid ozaki must equal field GEMM");
            assert!(rep.a_off_grid, "challenge side is off-grid");
            assert!(!rep.b_off_grid, "witness side stays on-grid");
            assert_eq!(rep.l_a, 9, "full-width challenge component decomposes into 9 int8 limbs");
            assert_eq!(rep.l_b, 1, "fp8-sized witness at its known scale is 1 limb");
            assert_eq!(rep.limb_gemms, 9);
        }
    }

    /// The structural fact the restriction rests on: a GF(p²) element times a
    /// LIFTED base element has no nonresidue cross-term, so it is exactly two base
    /// products in the two components. This is why the base×ext GEMV = two base×base
    /// GEMVs (never a base×ext int8 GEMM with X²=7 arithmetic inside).
    #[test]
    fn gfp2_times_lifted_base_is_two_base_products() {
        let mut rng = test_rng();
        for _ in 0..1000 {
            let e = E::new(B::rand(&mut rng), B::rand(&mut rng));
            let m = B::rand(&mut rng);
            let lifted = E::new(m, B::zero());
            assert_eq!(e * lifted, E::new(e.c0 * m, e.c1 * m), "GF(p²)·lift(base) is componentwise");
        }
    }

    /// (b) The restriction gate: base-matrix × GF(p²) eq-vector via int8 limbs is
    /// BIT-IDENTICAL to `sumcheck_ext::restrict_base_by_ext`, for both collapse
    /// axes, for on-grid AND full-width base matrices, at a realistic arity. eq is
    /// a uniform-random GF(p²) vector (what a Fiat–Shamir eq-vector looks like).
    #[test]
    fn restriction_matches_restrict_base_by_ext() {
        let mut rng = test_rng();
        // rows×cols with a genuine >1 arity on each axis (the operand-build shape).
        let (row_vars, col_vars) = (4usize, 5usize);
        let (rows, cols) = (1usize << row_vars, 1usize << col_vars);
        use ark_ff::PrimeField;
        let p_half_field = {
            let bi = B::MODULUS;
            let limbs: &[u64] = bi.as_ref();
            B::from((limbs[0] as u128 - 1) / 2)
        };
        for collapse_rows in [true, false] {
            let eq_len = if collapse_rows { rows } else { cols };
            let mut eq: Vec<E> = (0..eq_len).map(|_| E::new(B::rand(&mut rng), B::rand(&mut rng))).collect();
            // Pin one entry's components near p/2 so the worst-case 9-limb
            // decomposition of the full-width challenge is deterministically hit
            // (a uniform residue only reaches 9 limbs in the top band).
            eq[0] = E::new(p_half_field, p_half_field);

            // On-grid fp8-ish base witness (known scale 9).
            let m_on = on_grid(row_vars, col_vars, 127, 9, &mut rng);
            let want_on = restrict_base_by_ext(&m_on.evals, &eq, rows, cols, collapse_rows);
            let (got_on, rep_on) = restrict_base_by_ext_ozaki(&m_on.evals, &eq, rows, cols, collapse_rows, Some(9));
            assert_eq!(got_on, want_on, "on-grid restriction must equal restrict_base_by_ext");
            assert_eq!(rep_on.base_limbs, 1, "fp8-sized base is 1 slice");
            assert_eq!(rep_on.eq_c0_limbs, 9, "full-width eq c0-component is 9 slices at worst case");
            assert_eq!(rep_on.eq_c1_limbs, 9, "full-width eq c1-component is 9 slices at worst case");
            assert_eq!(rep_on.limb_gemms, 18, "restriction = 2 components × 9 × 1 = 18 int8 GEMMs");

            // Full-width base matrix (the off-grid witness case) — still exact.
            let mut m_off = full_width(row_vars, col_vars, &mut rng);
            m_off.evals[0] = p_half_field; // force base side to 9 limbs too
            let want_off = restrict_base_by_ext(&m_off.evals, &eq, rows, cols, collapse_rows);
            let (got_off, rep_off) = restrict_base_by_ext_ozaki(&m_off.evals, &eq, rows, cols, collapse_rows, None);
            assert_eq!(got_off, want_off, "full-width restriction must equal restrict_base_by_ext");
            assert_eq!(rep_off.base_limbs, 9, "full-width base is 9 slices");
            assert_eq!(rep_off.limb_gemms, 2 * 9 * 9, "full-width both sides = 2×81 = 162 int8 GEMMs");
        }
    }

    /// The GEMM-regime restriction (one base matrix, P eq-vectors) is bit-identical
    /// to P separate single-vector restrictions — for both collapse axes. This is
    /// the shape (`eval_base_at_ext_multi`) where the base operand's decomposition
    /// is amortized across P points and the contraction is a real base×base GEMM.
    #[test]
    fn multi_restriction_matches_p_single_restrictions() {
        let mut rng = test_rng();
        let (row_vars, col_vars) = (4usize, 5usize);
        let (rows, cols) = (1usize << row_vars, 1usize << col_vars);
        let p = 6usize;
        for collapse_rows in [true, false] {
            let eq_len = if collapse_rows { rows } else { cols };
            let eqs: Vec<Vec<E>> =
                (0..p).map(|_| (0..eq_len).map(|_| E::new(B::rand(&mut rng), B::rand(&mut rng))).collect()).collect();
            let m = on_grid(row_vars, col_vars, 127, 9, &mut rng);
            let (multi, _rep) = restrict_base_by_ext_multi_ozaki(&m.evals, &eqs, rows, cols, collapse_rows, Some(9));
            for q in 0..p {
                let want = restrict_base_by_ext(&m.evals, &eqs[q], rows, cols, collapse_rows);
                assert_eq!(multi[q], want, "multi point {q} must equal single restriction");
            }
        }
    }

    /// Accumulator-width characterization: the limb operands are i8 either side, so
    /// one limb-pair product is ≤ 127² < 2^14, and a contraction of depth `n_k`
    /// bounds `|accumulator| ≤ n_k·2^14`. Every real crypto restriction contracts
    /// over rows/cols ≤ 2^13–2^14 (seq, head_dim, dm), so int32 (the tensor-core
    /// output width) is exact — the full-width ext-challenge does NOT widen the
    /// accumulator (its limbs are still i8). int32 first overflows at n_k = 2^18.
    #[test]
    fn restriction_accumulator_fits_int32() {
        let mut rng = test_rng();
        // A deep contraction: rows = 2^12, cols small. Full-width eq (worst case).
        let (row_vars, col_vars) = (12usize, 1usize);
        let (rows, cols) = (1usize << row_vars, 1usize << col_vars);
        let eq: Vec<E> = (0..rows).map(|_| E::new(B::rand(&mut rng), B::rand(&mut rng))).collect();
        let m = on_grid(row_vars, col_vars, 127, 9, &mut rng);
        let (_out, rep) = restrict_base_by_ext_ozaki(&m.evals, &eq, rows, cols, true, Some(9));
        assert!(rep.accum_bits < 32, "measured accum width {} must fit int32", rep.accum_bits);
        assert!(rep.max_abs_accum < (1i64 << 31));
        // Analytic int32 ceiling.
        let worst_per_pair: u64 = 127 * 127;
        let mut n_k = 1u64;
        while worst_per_pair * n_k < (1u64 << 31) {
            n_k <<= 1;
        }
        assert_eq!(n_k, 1 << 18, "int32 accum overflow first possible at n_k=2^18 ≫ any restriction depth");
    }

    /// Report (ignored): measured slice counts + accumulator width for the real
    /// crypto field-GEMM shapes — the eq-weighted operand build (base witness ×
    /// GF(p²) eq-vector) and the restriction, at Llama-3.2-1B contraction depths.
    /// `cargo test --lib -- --ignored --nocapture ozaki_field::tests::crypto_slice_count_report`.
    #[test]
    #[ignore]
    fn crypto_slice_count_report() {
        use ark_ff::PrimeField;
        let mut rng = test_rng();
        let p_half_field = {
            let bi = B::MODULUS;
            let limbs: &[u64] = bi.as_ref();
            B::from((limbs[0] as u128 - 1) / 2)
        };
        println!("\n=== ozaki_field: crypto field-GEMM slice counts (base witness × GF(p²) challenge) ===");
        println!("The ext-challenge (eq) is a UNIFORM-RANDOM GF(p²) element → each of its two");
        println!("base components is a full-width residue → 8 limbs typical, 9 worst-case.");
        println!("The base witness lives on a known 2^-s grid → fp8 ~1, bf16 ~2, wide ~3 limbs.\n");
        println!("{:<26} {:>8} {:>8} {:>8} {:>10} {:>9}", "restriction (base × eq)", "baseLimb", "eqC0", "eqC1", "limbGEMMs", "accumB");
        // (name, base scale, rows contraction depth, cols) — shape-independent slice
        // count, so keep cols tiny; the depth exercises the accumulator bound.
        let cases: &[(&str, u32, usize, usize)] = &[
            ("qkv/o-proj (K=2048)", 9, 1 << 11, 2),
            ("mlp down (K=8192)", 9, 1 << 13, 2),
            ("attn scores (S=head_dim)", 9, 1 << 7, 2),
        ];
        for &(name, s, rows, cols) in cases {
            let mut eq: Vec<E> = (0..rows).map(|_| E::new(B::rand(&mut rng), B::rand(&mut rng))).collect();
            eq[0] = E::new(p_half_field, p_half_field); // worst-case 9-limb challenge
            let m = on_grid(rows.trailing_zeros() as usize, cols.trailing_zeros() as usize, 127, s, &mut rng);
            let (_o, rep) = restrict_base_by_ext_ozaki(&m.evals, &eq, rows, cols, true, Some(s));
            println!(
                "{:<26} {:>8} {:>8} {:>8} {:>10} {:>9}",
                name, rep.base_limbs, rep.eq_c0_limbs, rep.eq_c1_limbs, rep.limb_gemms, rep.accum_bits
            );
        }
        println!("\nVERDICT (honest economics):");
        println!("  A single restriction is a base×ext GEMV. In GF(p²) the CPU does 2 base");
        println!("  Goldilocks mults per MAC (no cross-term), i.e. 2·rows·cols base mults —");
        println!("  and #18's gl2_restrict already runs that on CUDA cores / device-resident.");
        println!("  Ozaki replaces it with 2·(~9)·l_base ≈ 18 int8 limb-GEMMs: a ~9× op inflation");
        println!("  (per component) because the ext-challenge is FULL-WIDTH while the base side");
        println!("  is 1 limb. int8 tensor-core throughput (~10-30×) only just covers that 9×, and");
        println!("  ONLY in a true GEMM shape — a lone GEMV (N=2 after the c0/c1 split) leaves");
        println!("  tensor cores idle and is memory-bound, so Ozaki-ing a single restriction LOSES");
        println!("  to the existing CUDA-core GEMV.");
        println!("  The one regime it can win: restrict_base_by_ext_multi (one base matrix × P eq-");
        println!("  vectors, e.g. eval_base_at_ext_multi / batched operand builds). Stacking P");
        println!("  points makes N=P — a real base×base GEMM — and the base decomposition is");
        println!("  amortized across all P, so only the (small) eq side pays the 9-limb tax per");
        println!("  point. There, and only there, tensor cores beat the CUDA-core base×ext path.");
    }
}
