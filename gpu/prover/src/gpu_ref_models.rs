//! CPU reference models of the CUDA kernels — compiled on EVERY build.
//!
//! WHY THIS MODULE EXISTS
//! ----------------------
//! `src/gpu_ntt.rs` is gated behind `#[cfg(any(feature = "cuda", feature =
//! "cuda_kernels"))]`. On the DEFAULT (GPU-free) build that module is not
//! compiled at all, so every `#[test]` inside it — *including the ones that need
//! no GPU whatsoever* — silently disappears. `cargo test --lib gpu_ntt` then
//! reports zero tests and passes: vacuously green, which reads exactly like
//! "validated".
//!
//! That is a structural blind spot, and it has already let silently-wrong device
//! code through (a device branch fed placeholder data; an op whose wrong result
//! would still verify). The `*_model_matches_ref` gates below are the ONLY
//! pre-hardware validation the device kernels get: each `*_model` function is an
//! INDEPENDENT pure-Rust replica of the exact algorithm a `.cu` kernel runs —
//! its indexing, its bit convention, its reduction order — and each test pins
//! that replica bit-for-bit against the real host implementation it must agree
//! with (`crate::resident::reduce::eq_weights_ext`, `GpuPipeline`'s host paths, an
//! independently written loop). If a kernel's index math or field convention
//! drifts, these fail on a laptop with no GPU in the machine.
//!
//! So they live HERE, outside the feature gate, and `cargo test --lib` runs them
//! everywhere. `gpu_ntt.rs` re-exports them (`pub use`) and its `#[ignore]`d
//! hardware gates compare the REAL kernels against these same models on the box —
//! one definition, two levels of gate:
//!
//! ```text
//!   independent host impl  ==  *_model  (this file, DEFAULT build, always runs)
//!   *_model                ==  real .cu kernel  (gpu_ntt.rs, --features cuda_kernels, --ignored)
//! ```
//!
//! MODELLING RULE: a model must never delegate to the thing it is supposed to
//! check. The whole value is that it is a second, independent derivation.
//!
//! Everything here is field-space (`Goldilocks` / `Goldilocks2`). The kernels
//! operate on canonical u64 = `to_u64(field)` with the same modular add/sub/mul,
//! so a field-space replica of the kernel is byte-identical to it by
//! construction.

use crate::goldilocks::{Goldilocks, Ext};
use ark_ff::{One, PrimeField, Zero};

/// Canonical u64 of a Goldilocks element — the representation every kernel
/// consumes and produces (re-exported as `gpu_ntt::to_u64`).
#[inline]
pub fn to_u64(f: Goldilocks) -> u64 {
    f.into_bigint().0[0]
}

// ===========================================================================
// Resident BASE-field ops (transpose / sgd / add) — models of
// cuda/resident_field_ops.cu, driven by `gpu_ntt::resident_{transpose,sgd,add}_dev`.
// ===========================================================================

/// Model of `zkml_resident_transpose`: `out[c*rows+r] = m[r*cols+c]`.
pub fn resident_field_transpose_model(m: &[Goldilocks], rows: usize, cols: usize) -> Vec<Goldilocks> {
    assert_eq!(m.len(), rows * cols);
    let mut out = vec![Goldilocks::from(0u64); rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = m[r * cols + c];
        }
    }
    out
}

/// Model of `zkml_resident_sgd`: `out[i] = w[i] − lr·g[i]`.
pub fn resident_field_sgd_model(w: &[Goldilocks], g: &[Goldilocks], lr: Goldilocks) -> Vec<Goldilocks> {
    assert_eq!(w.len(), g.len());
    w.iter().zip(g).map(|(&a, &x)| a - lr * x).collect()
}

/// Model of `zkml_resident_add`: `out[i] = a[i] + b[i]`.
pub fn resident_field_add_model(a: &[Goldilocks], b: &[Goldilocks]) -> Vec<Goldilocks> {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(&x, &y)| x + y).collect()
}

// ===========================================================================
// Resident EXTENSION-field ops (eq / rlc / lift / product-sum) — models of
// cuda/gl2_ext_ops.cu, driven by `gpu_ntt::{eq_weights_ext_gpu, rlc_ext_gpu,
// lift_base_to_ext_gpu, product_sum_ext_gpu}`.
//
// BIT-EXACTNESS: pure GF(p²) arithmetic (exact modular add/mul, no rounding), so
// the values equal the host oracle regardless of the device's reduction ORDER;
// what CAN be wrong is the indexing, and that is what these models pin.
// ===========================================================================

/// `cuda/gl2_ext_ops.cu`'s `EQ_MAX_VARS`, mirrored host-side.
///
/// # T8: this cap existed ONLY device-side
///
/// `zkml_gl2_eq_weights` REJECTS `n_vars > EQ_MAX_VARS` (returning `rc = 1` and
/// a null buffer), and [`eq_weights_ext_model`] — the ungated CPU model that
/// exists precisely so a cuda-only branch is testable ("a cuda-gated test is not
/// a test") — had no matching cap, so the model and the kernel disagreed on the
/// DOMAIN: every other cuda↔host constant pair agrees (`EXT_THREADS` /
/// `EXT_CAP_BLOCKS`, `SC3_*`, `RC_THREADS`), this one did not exist to agree.
/// A host caller could therefore satisfy the model and get a null pointer from
/// the device, and nothing off-GPU would say so.
///
/// Pinned by `eq_max_vars_model_matches_the_kernel_domain`, which reads the
/// `#define` out of the `.cu` source so the two cannot drift.
pub const EQ_MAX_VARS_MODEL: usize = 40;

/// Model of `zkml_gl2_eq_weights`: the kernel's per-index form
/// `out[i] = Π_{j<n_vars} (bit_j(i) ? z_j : 1 − z_j)`, factors accumulated in
/// ascending `j` exactly as the device loop does (little-endian: `z[j]` ↔ bit j).
/// Deliberately NOT the host's tensor-product doubling — that is the reference it
/// is checked against.
///
/// Returns `None` on the inputs the kernel REFUSES (`n_vars > EQ_MAX_VARS`), so
/// the model's domain is the kernel's; see [`EQ_MAX_VARS_MODEL`].
pub fn eq_weights_ext_model_checked(z: &[Ext]) -> Option<Vec<Ext>> {
    if z.len() > EQ_MAX_VARS_MODEL {
        return None;
    }
    Some(eq_weights_ext_model(z))
}

pub fn eq_weights_ext_model(z: &[Ext]) -> Vec<Ext> {
    assert!(
        z.len() <= EQ_MAX_VARS_MODEL,
        "n_vars = {} exceeds the kernel's EQ_MAX_VARS = {EQ_MAX_VARS_MODEL}; \
         zkml_gl2_eq_weights returns rc = 1 and a null buffer here — use \
         `eq_weights_ext_model_checked` if the caller means to handle that",
        z.len()
    );
    let one = Ext::one();
    let n_out = 1usize << z.len();
    (0..n_out)
        .map(|i| {
            let mut acc = one;
            for (j, &zj) in z.iter().enumerate() {
                acc *= if (i >> j) & 1 == 1 { zj } else { one - zj };
            }
            acc
        })
        .collect()
}

/// Model of `zkml_gl2_rlc`: `out[i] = Σ_t coef_t · buf_t[i]`, terms accumulated in
/// term order (as the device thread loop does; any order is equal in a field).
pub fn rlc_ext_model(terms: &[(Ext, &[Ext])], n_elems: usize) -> Vec<Ext> {
    (0..n_elems)
        .map(|i| {
            let mut acc = Ext::zero();
            for (c, buf) in terms {
                assert_eq!(buf.len(), n_elems, "rlc_ext_model length mismatch");
                acc += *c * buf[i];
            }
            acc
        })
        .collect()
}

/// Model of `zkml_gl2_lift_base`: `out[i] = (base[i], 0)`.
pub fn lift_base_to_ext_model(base: &[Goldilocks]) -> Vec<Ext> {
    base.iter().map(|&b| crate::goldilocks::lift(b)).collect()
}

/// Model of `zkml_gl2_product_sum`, reproducing the DEVICE REDUCTION ORDER, not
/// just the value: a grid-stride pass in which each of `blocks` blocks of
/// `EXT_THREADS_MODEL` threads accumulates its strided slice and then
/// tree-reduces in shared memory, followed by a single-block fold of the block
/// partials (the same two-stage shape as `sc_round_kernel`/`sc_reduce_partials`).
///
/// Modelling the order is the point: it demonstrates in a runnable test that the
/// parallel grouping equals the host's sequential fold. That equality holds
/// because GF(p²) addition is EXACT modular arithmetic — associative and
/// commutative, never rounded — so the reduction tree cannot perturb the result
/// (unlike a float dot product, where it would).
pub fn product_sum_ext_model(f: &[Ext], g: &[Ext]) -> Ext {
    const EXT_THREADS_MODEL: usize = 256;
    const EXT_CAP_BLOCKS_MODEL: usize = 1024;
    assert_eq!(f.len(), g.len(), "product_sum_ext_model length mismatch");
    let n = f.len();
    if n == 0 {
        return Ext::zero();
    }
    let blocks = n.div_ceil(EXT_THREADS_MODEL).clamp(1, EXT_CAP_BLOCKS_MODEL);
    let stride = blocks * EXT_THREADS_MODEL;
    // Stage 1: per-block grid-stride accumulate + shared-memory tree reduce.
    let partials: Vec<Ext> = (0..blocks)
        .map(|b| {
            let mut sh: Vec<Ext> = (0..EXT_THREADS_MODEL)
                .map(|t| {
                    let mut acc = Ext::zero();
                    let mut i = b * EXT_THREADS_MODEL + t;
                    while i < n {
                        acc += f[i] * g[i];
                        i += stride;
                    }
                    acc
                })
                .collect();
            let mut s = EXT_THREADS_MODEL / 2;
            while s > 0 {
                for t in 0..s {
                    let hi = sh[t + s];
                    sh[t] += hi;
                }
                s >>= 1;
            }
            sh[0]
        })
        .collect();
    // Stage 2: single-block fold of the block partials (same tree).
    let mut sh: Vec<Ext> = (0..EXT_THREADS_MODEL)
        .map(|t| {
            let mut acc = Ext::zero();
            let mut b = t;
            while b < blocks {
                acc += partials[b];
                b += EXT_THREADS_MODEL;
            }
            acc
        })
        .collect();
    let mut s = EXT_THREADS_MODEL / 2;
    while s > 0 {
        for t in 0..s {
            let hi = sh[t + s];
            sh[t] += hi;
        }
        s >>= 1;
    }
    sh[0]
}

// ===========================================================================
// DEGREE-3 resident sum-check (`Sum_x f·g·h`) — model of cuda/gl2_sumcheck3.cu,
// driven by `gpu_ntt::sumcheck3_resident_dev`.
//
// This is the kernel that unblocks `GpuPipeline::skip_crypto_oracle`, so its
// model matters more than most: it is checked against `sumcheck_ext::prove3_ext`
// (the host prover whose output the device path must be BIT-IDENTICAL to, so
// `verify3_ext` accepts unchanged), and it is written WITHOUT calling any part
// of that prover — its own round poly, its own fold, its own round loop.
//
// The three pieces below mirror the three device kernels:
//   sc3_round_kernel + sc3_reduce_partials -> `sumcheck3_round_poly_model`
//   sc3_fold_kernel                        -> `sumcheck3_fold_model`
//   the Rust round loop in `sumcheck3_resident_dev` -> `sumcheck3_resident_model`
// ===========================================================================

const SC3_THREADS_MODEL: usize = 256;
const SC3_CAP_BLOCKS_MODEL: usize = 1024;

/// Model of `sc3_round_kernel` + `sc3_reduce_partials`: the DEGREE-3 round
/// polynomial `[s0, s1, s2, s3]` — evaluations of
/// `X -> Σ_k f_k(X)·g_k(X)·h_k(X)` at `X = 0, 1, 2, 3`, where each `*_k(X)` is
/// the multilinear through the pair `(*[2k], *[2k+1])`.
///
/// Four evaluation points, not the degree-2 path's three: `f·g·h` has degree 3
/// in the folded variable, so it takes four samples to determine.
///
/// The higher points are built exactly as the kernel builds them — by REPEATED
/// ADDITION of the pair difference (`fd = f1−f0`, `f2 = f1+fd`, `f3 = f2+fd`),
/// which is where a degree-3 round poly most plausibly drifts from its host twin
/// (writing `f2 = f0 + 2·fd` or extending to `X = −1` instead of `X = 3` both
/// produce a self-consistent prover that no longer matches `verify3_ext`).
///
/// The two-stage block reduction (grid-stride accumulate → shared-memory tree →
/// single-block fold of the block partials) is reproduced as well, to
/// demonstrate in a runnable test that the parallel grouping equals the host's
/// sequential sum: GF(p²) addition is exact modular arithmetic, associative and
/// commutative, so the reduction tree cannot perturb the value.
pub fn sumcheck3_round_poly_model(
    f: &[Ext],
    g: &[Ext],
    h: &[Ext],
) -> [Ext; 4] {
    assert_eq!(f.len(), g.len(), "sumcheck3_round_poly_model length mismatch");
    assert_eq!(f.len(), h.len(), "sumcheck3_round_poly_model length mismatch");
    let half = f.len() / 2;
    // One pair's four contributions, exactly as one device thread computes them.
    let pair = |k: usize| -> [Ext; 4] {
        let (f0, f1) = (f[2 * k], f[2 * k + 1]);
        let (g0, g1) = (g[2 * k], g[2 * k + 1]);
        let (h0, h1) = (h[2 * k], h[2 * k + 1]);
        let (fd, gd, hd) = (f1 - f0, g1 - g0, h1 - h0);
        let (f2, g2, h2) = (f1 + fd, g1 + gd, h1 + hd);
        let (f3, g3, h3) = (f2 + fd, g2 + gd, h2 + hd);
        [f0 * g0 * h0, f1 * g1 * h1, f2 * g2 * h2, f3 * g3 * h3]
    };
    if half == 0 {
        return [Ext::zero(); 4];
    }
    let blocks = half.div_ceil(SC3_THREADS_MODEL).clamp(1, SC3_CAP_BLOCKS_MODEL);
    let stride = blocks * SC3_THREADS_MODEL;
    let tree = |mut sh: Vec<[Ext; 4]>| -> [Ext; 4] {
        let mut s = SC3_THREADS_MODEL / 2;
        while s > 0 {
            for t in 0..s {
                let hi = sh[t + s];
                for i in 0..4 {
                    sh[t][i] += hi[i];
                }
            }
            s >>= 1;
        }
        sh[0]
    };
    // Stage 1: per-block grid-stride accumulate + shared-memory tree reduce.
    let partials: Vec<[Ext; 4]> = (0..blocks)
        .map(|b| {
            let sh: Vec<[Ext; 4]> = (0..SC3_THREADS_MODEL)
                .map(|t| {
                    let mut acc = [Ext::zero(); 4];
                    let mut k = b * SC3_THREADS_MODEL + t;
                    while k < half {
                        let p = pair(k);
                        for i in 0..4 {
                            acc[i] += p[i];
                        }
                        k += stride;
                    }
                    acc
                })
                .collect();
            tree(sh)
        })
        .collect();
    // Stage 2: single-block fold of the block partials (same tree).
    let sh: Vec<[Ext; 4]> = (0..SC3_THREADS_MODEL)
        .map(|t| {
            let mut acc = [Ext::zero(); 4];
            let mut b = t;
            while b < blocks {
                for i in 0..4 {
                    acc[i] += partials[b][i];
                }
                b += SC3_THREADS_MODEL;
            }
            acc
        })
        .collect();
    tree(sh)
}

/// Model of `sc3_fold_kernel` (per operand): `out[k] = e[2k] + r·(e[2k+1] − e[2k])`
/// — binding the folded variable to the round challenge. Ping-pong on device
/// (dst ≠ src), so no thread reads an index another is writing; in the model that
/// is simply a fresh output vector.
pub fn sumcheck3_fold_model(e: &[Ext], r: Ext) -> Vec<Ext> {
    let half = e.len() / 2;
    (0..half).map(|k| e[2 * k] + r * (e[2 * k + 1] - e[2 * k])).collect()
}

/// Model of `ntt_stage_parallel`, one loop per launch. `tw[j] = omega^j`, `n >= 4`.
pub fn ntt_stage_parallel_model(data: &mut [Goldilocks], tw: &[Goldilocks], m_rows: usize, n: usize) {
    let bf = |a: &mut [Goldilocks], x: usize, y: usize, w: Goldilocks| {
        let v = a[y] * w;
        let u = a[x];
        a[x] = u + v;
        a[y] = u - v;
    };
    let logn = n.trailing_zeros() as usize;
    let total = m_rows * n;
    for e in 0..total {
        let (row, i) = (e >> logn, (e & (n - 1)) as u32);
        let j = (i.reverse_bits() >> (32 - logn)) as usize;
        if (i as usize) < j {
            data.swap(row * n + i as usize, row * n + j);
        }
    }
    let mut s = 1usize;
    for _ in 0..(3 - logn % 3) % 3 {
        let h = 1usize << (s - 1);
        for b in 0..total / 4 {
            let (row, q) = (b >> (logn - 2), b & ((n >> 2) - 1));
            let j = q & (h - 1);
            let base = row * n + ((q >> (s - 1)) << (s + 1)) + j;
            let (sh1, sh2) = (logn - s, logn - s - 1);
            let (w1, w20, w21) = (tw[j << sh1], tw[j << sh2], tw[(j + h) << sh2]);
            bf(data, base, base + h, w1);
            bf(data, base + 2 * h, base + 3 * h, w1);
            bf(data, base, base + 2 * h, w20);
            bf(data, base + h, base + 3 * h, w21);
        }
        s += 2;
    }
    while s < logn {
        let h = 1usize << (s - 1);
        for b in 0..total / 8 {
            let (row, q) = (b >> (logn - 3), b & ((n >> 3) - 1));
            let j = q & (h - 1);
            let base = row * n + ((q >> (s - 1)) << (s + 2)) + j;
            let (sh1, sh2, sh3) = (logn - s, logn - s - 1, logn - s - 2);
            let (w1, w20, w21) = (tw[j << sh1], tw[j << sh2], tw[(j + h) << sh2]);
            for k in [0, 2, 4, 6] {
                bf(data, base + k * h, base + (k + 1) * h, w1);
            }
            for k in [0, 4] {
                bf(data, base + k * h, base + (k + 2) * h, w20);
                bf(data, base + (k + 1) * h, base + (k + 3) * h, w21);
            }
            for k in 0..4 {
                bf(data, base + k * h, base + (k + 4) * h, tw[(j + k * h) << sh3]);
            }
        }
        s += 3;
    }
}

/// Model of the WHOLE degree-3 resident sum-check — the `zkml_gl2_sc3_*` round
/// loop `gpu_ntt::sumcheck3_resident_dev` drives: per round, emit the degree-3
/// round poly, absorb its 8 base limbs into the transcript, squeeze the GF(p²)
/// challenge, fold all three operands by it. Returns
/// `(claimed_sum, round_polys, point, f_final, g_final, h_final)`.
///
/// The claimed sum is `rp[0] + rp[1]` of ROUND 0 — `Σ_x f·g·h` split over the
/// first variable's two halves — and the absorb order is
/// `[s0.c0, s0.c1, s1.c0, s1.c1, s2.c0, s2.c1, s3.c0, s3.c1]`, i.e. each
/// evaluation as its two base limbs, in evaluation order. Both are pinned
/// against `sumcheck_ext::prove3_ext` by
/// `sumcheck3_resident_model_matches_prove3_ext`; the transcript one is the
/// load-bearing half, since a divergent absorb yields a self-consistent proof
/// that `verify3_ext` rejects.
#[allow(clippy::type_complexity)]
pub fn sumcheck3_resident_model(
    f: &[Ext],
    g: &[Ext],
    h: &[Ext],
    transcript: &mut crate::transcript::Transcript,
) -> (Ext, Vec<[Ext; 4]>, Vec<Ext>, Ext, Ext, Ext) {
    assert_eq!(f.len(), g.len(), "sumcheck3_resident_model length mismatch");
    assert_eq!(f.len(), h.len(), "sumcheck3_resident_model length mismatch");
    let n = f.len().trailing_zeros() as usize;
    assert_eq!(1usize << n, f.len(), "power-of-two length");
    let (mut fc, mut gc, mut hc) = (f.to_vec(), g.to_vec(), h.to_vec());
    let mut round_polys = Vec::with_capacity(n);
    let mut point = Vec::with_capacity(n);
    let mut claimed_sum = Ext::zero();
    for round in 0..n {
        let rp = sumcheck3_round_poly_model(&fc, &gc, &hc);
        if round == 0 {
            claimed_sum = rp[0] + rp[1];
        }
        zkml_reduction::sumcheck_form_b::absorb_round4(transcript, &rp);
        let r = crate::goldilocks::challenge_goldilocks2(transcript);
        fc = sumcheck3_fold_model(&fc, r);
        gc = sumcheck3_fold_model(&gc, r);
        hc = sumcheck3_fold_model(&hc, r);
        round_polys.push(rp);
        point.push(r);
    }
    (claimed_sum, round_polys, point, fc[0], gc[0], hc[0])
}

/// **Model of the LogUp-GKR fraction-tree LAYER sum-check on device** — the
/// loop `gpu_ntt::ftree_layer_sumcheck_gpu` drives, with the `zkml_gl2_sc3_*`
/// kernels replaced by [`sumcheck3_round_poly_model`] / [`sumcheck3_fold_model`].
///
/// # Why a layer needs no new CUDA
///
/// The layer summand is FIVE operands, not three:
///
/// ```text
///   eq(x) · [ a0(x)·b1(x) + a1(x)·b0(x) + λ·b0(x)·b1(x) ]
/// ```
///
/// which looks like it needs its own kernel. It does not. Fold `λ` into the
/// first operand — `c0 = a0 + λ·b0` — and the bracket collapses to TWO
/// degree-3 PRODUCTS over the existing signature:
///
/// ```text
///   eq·c0·b1 + eq·a1·b0   =   eq·(a0·b1 + λ·b0·b1 + a1·b0)
/// ```
///
/// so the layer runs as two `Sc3Ctx` contexts stepped in LOCK STEP: each round
/// each context emits its own `[s0..s3]`, the driver ADDS them, absorbs the sum
/// (one absorb, the `prove3_ext` convention), squeezes ONE challenge and folds
/// both contexts by it. `a0(y)` is recovered from the finals as
/// `c0(y) − λ·b0(y)`; `b0(y)`, `a1(y)`, `b1(y)` come back directly.
///
/// Every step is exact GF(p²) arithmetic — `c0` is a linear combination of two
/// multilinears, so folding and the 0/1/2/3 extrapolation both commute with it,
/// and the split sum is distributivity. The round polys, the point and the four
/// finals are therefore BIT-IDENTICAL to `logup_ftree`'s host layer loop, which
/// is what `logup_ftree::tests::the_model_arm_is_bit_identical_to_the_cpu_arm`
/// asserts on every build and what the box asserts of the real device arm.
///
/// Returns `(round_polys, y, a0(y), b0(y), a1(y), b1(y))`.
///
/// The redundancy is deliberate and priced: `eq` is uploaded and folded TWICE
/// (6 operand-folds per round where a fused kernel needs 5, 12 device buffers
/// where a fused one needs 10). A dedicated 5-operand `.cu` removes it; nothing
/// else does, and it is not worth a kernel before the rate is measured.
#[allow(clippy::type_complexity)]
pub fn ftree_layer_model(
    eq: &[Ext],
    a0: &[Ext],
    b0: &[Ext],
    a1: &[Ext],
    b1: &[Ext],
    lam: Ext,
    transcript: &mut crate::transcript::Transcript,
) -> (Vec<[Ext; 4]>, Vec<Ext>, Ext, Ext, Ext, Ext) {
    let len = eq.len();
    for v in [a0, b0, a1, b1] {
        assert_eq!(v.len(), len, "ftree_layer_model: operand length mismatch");
    }
    let n = len.trailing_zeros() as usize;
    assert_eq!(1usize << n, len, "power-of-two length");
    // Context A = (eq, c0, b1) with c0 = a0 + λ·b0; context B = (eq, a1, b0).
    let (mut eq_a, mut c0, mut b1c) =
        (eq.to_vec(), a0.iter().zip(b0).map(|(&x, &y)| x + lam * y).collect::<Vec<_>>(), b1.to_vec());
    let (mut eq_b, mut a1c, mut b0c) = (eq.to_vec(), a1.to_vec(), b0.to_vec());
    let mut round_polys = Vec::with_capacity(n);
    let mut point = Vec::with_capacity(n);
    for _ in 0..n {
        let pa = sumcheck3_round_poly_model(&eq_a, &c0, &b1c);
        let pb = sumcheck3_round_poly_model(&eq_b, &a1c, &b0c);
        let rp = [pa[0] + pb[0], pa[1] + pb[1], pa[2] + pb[2], pa[3] + pb[3]];
        zkml_reduction::sumcheck_form_b::absorb_round4(transcript, &rp);
        let r = crate::goldilocks::challenge_goldilocks2(transcript);
        eq_a = sumcheck3_fold_model(&eq_a, r);
        c0 = sumcheck3_fold_model(&c0, r);
        b1c = sumcheck3_fold_model(&b1c, r);
        eq_b = sumcheck3_fold_model(&eq_b, r);
        a1c = sumcheck3_fold_model(&a1c, r);
        b0c = sumcheck3_fold_model(&b0c, r);
        round_polys.push(rp);
        point.push(r);
    }
    debug_assert_eq!(eq_a[0], eq_b[0], "the two contexts fold the SAME eq by the SAME challenges");
    (round_polys, point, c0[0] - lam * b0c[0], b0c[0], a1c[0], b1c[0])
}

// ===========================================================================
// DEGREE-2 resident sum-check (`Σ_x f·g`) — model of cuda/gl2_sumcheck.cu,
// driven by `gpu_ntt::{prove_ext_gpu, sumcheck_resident_dev,
// restrict_then_prove_ext_gpu}` through the shared `sc_run_from_ctx` loop.
//
// This is the HOTTEST and most soundness-critical device kernel in the stack:
// `zkml_gl2_sc_round` produces the very round polynomials the verifier checks,
// so a drift in its evaluation points, its pair indexing or its transcript
// binding is a wrong-but-self-consistent proof. It is checked against
// `sumcheck_ext::prove_ext` (whose output the device path must be BIT-IDENTICAL
// to, so `verify_ext` accepts unchanged) and written WITHOUT calling any part of
// it — its own round poly, its own fold, its own round loop.
//
// The pieces below mirror the device kernels one-for-one:
//   sc_round_kernel + sc_reduce_partials -> `sumcheck2_round_poly_model`
//   sc_fold_kernel                       -> `sumcheck2_fold_model`
//   the Rust round loop in `sc_run_from_ctx` -> `sumcheck2_resident_model`
//
// CONVENTION, taken from the source and NOT assumed: the degree-2 round poly is
// sampled at `X = 0, 1, 2` (three points — `f·g` is degree 2 in the folded
// variable), and the kernel builds the `X = 2` sample as `2·f1 − f0`
// (`gl2_sub(gl2_add(f1,f1), f0)`), i.e. DOUBLE-THEN-SUBTRACT — literally the same
// expression `round_poly_ext` writes as `f1 + f1 − f0`. That differs from the
// degree-3 kernel next door, which builds `X = 2, 3` by REPEATED ADDITION of the
// pair difference. Two neighbouring kernels, two constructions; both are pinned.
// ===========================================================================

const SC2_THREADS_MODEL: usize = 256;
const SC2_CAP_BLOCKS_MODEL: usize = 1024;

/// The device's shared-memory tree reduction over `SC2_THREADS_MODEL` lanes of a
/// 3-tuple, in the exact order `sc_round_kernel`/`sc_reduce_partials` perform it
/// (`for s = blockDim.x/2; s > 0; s >>= 1 { if tid < s { sh[tid] += sh[tid+s] } }`).
fn sc2_tree(mut sh: Vec<[Ext; 3]>) -> [Ext; 3] {
    let mut s = SC2_THREADS_MODEL / 2;
    while s > 0 {
        for t in 0..s {
            let hi = sh[t + s];
            for i in 0..3 {
                sh[t][i] += hi[i];
            }
        }
        s >>= 1;
    }
    sh[0]
}

/// Model of `sc_round_kernel` + `sc_reduce_partials`: the DEGREE-2 round
/// polynomial `[s0, s1, s2]` — evaluations of `X -> Σ_k f_k(X)·g_k(X)` at
/// `X = 0, 1, 2`, where each `*_k(X)` is the multilinear through the pair
/// `(*[2k], *[2k+1])`.
///
/// The `X = 2` sample is built the kernel's way, `(2·f1 − f0)·(2·g1 − g0)`, not
/// as `f0 + 2·(f1−f0)` — the same double-then-subtract `round_poly_ext` uses.
///
/// The two-stage block reduction is reproduced, not merely the value: each of
/// `blocks` blocks of 256 threads grid-strides its slice (`stride = blocks·256`,
/// i.e. the FULL grid width — a block does not stride by its own width), tree-
/// reduces in shared memory, and writes a 3-element partial; a single block then
/// folds the `blocks` partials with the SAME tree, walking them by `blockDim.x`
/// (256), not by the grid stride. `blocks = clamp(ceil(half/256), 1, 1024)`, so
/// past 1024 blocks the grid-stride loop — not more blocks — absorbs the rest.
///
/// Modelling the order is the point: it demonstrates in a runnable test that the
/// parallel grouping equals the host's sequential/rayon fold. That holds because
/// GF(p²) addition is EXACT modular arithmetic — associative and commutative,
/// never rounded — so no reduction tree can perturb the result.
pub fn sumcheck2_round_poly_model(f: &[Ext], g: &[Ext]) -> [Ext; 3] {
    assert_eq!(f.len(), g.len(), "sumcheck2_round_poly_model length mismatch");
    let half = f.len() / 2;
    // One pair's three contributions, exactly as one device thread computes them.
    let pair = |k: usize| -> [Ext; 3] {
        let (f0, f1) = (f[2 * k], f[2 * k + 1]);
        let (g0, g1) = (g[2 * k], g[2 * k + 1]);
        let f2 = f1 + f1 - f0;
        let g2 = g1 + g1 - g0;
        [f0 * g0, f1 * g1, f2 * g2]
    };
    let blocks = half.div_ceil(SC2_THREADS_MODEL).clamp(1, SC2_CAP_BLOCKS_MODEL);
    let stride = blocks * SC2_THREADS_MODEL;
    // Stage 1: per-block grid-stride accumulate + shared-memory tree reduce.
    let partials: Vec<[Ext; 3]> = (0..blocks)
        .map(|b| {
            let sh: Vec<[Ext; 3]> = (0..SC2_THREADS_MODEL)
                .map(|t| {
                    let mut acc = [Ext::zero(); 3];
                    let mut k = b * SC2_THREADS_MODEL + t;
                    while k < half {
                        let p = pair(k);
                        for i in 0..3 {
                            acc[i] += p[i];
                        }
                        k += stride;
                    }
                    acc
                })
                .collect();
            sc2_tree(sh)
        })
        .collect();
    // Stage 2: single-block fold of the block partials (same tree, stride 256).
    let sh: Vec<[Ext; 3]> = (0..SC2_THREADS_MODEL)
        .map(|t| {
            let mut acc = [Ext::zero(); 3];
            let mut b = t;
            while b < blocks {
                for i in 0..3 {
                    acc[i] += partials[b][i];
                }
                b += SC2_THREADS_MODEL;
            }
            acc
        })
        .collect();
    sc2_tree(sh)
}

/// Model of `sc_fold_kernel`: `dst[k] = src[2k] + r·(src[2k+1] − src[2k])`,
/// binding the folded variable to the round challenge. Ping-pong on device
/// (dst ≠ src), so no thread reads an index another is writing; in the model that
/// is simply a fresh output vector.
///
/// Note the asymmetric u64 addressing the kernel uses: it READS `src[4k..4k+3]`
/// (two interleaved GF(p²) elements) and WRITES `dst[2k..2k+1]` (one) — the
/// halving is expressed in the index math, not in a separate length parameter.
pub fn sumcheck2_fold_model(e: &[Ext], r: Ext) -> Vec<Ext> {
    let half = e.len() / 2;
    (0..half).map(|k| e[2 * k] + r * (e[2 * k + 1] - e[2 * k])).collect()
}

/// Model of the WHOLE degree-2 resident sum-check — the `zkml_gl2_sc_*` round
/// loop `gpu_ntt::sc_run_from_ctx` drives: per round, emit the degree-2 round
/// poly, absorb its 6 base limbs into the transcript, squeeze the GF(p²)
/// challenge, fold both operands by it. Returns
/// `(claimed_sum, round_polys, point, f_final, g_final)`.
///
/// The claimed sum is `rp[0] + rp[1]` of ROUND 0 — `Σ_x f·g` split over the first
/// variable's two halves — and the absorb order is
/// `[s0.c0, s0.c1, s1.c0, s1.c1, s2.c0, s2.c1]` (each evaluation as its two base
/// limbs, in evaluation order), which is `sumcheck_ext::absorb_ext` written out
/// by hand rather than called. Both are pinned against `sumcheck_ext::prove_ext`;
/// the transcript one is the load-bearing half, since a divergent absorb yields a
/// self-consistent proof that `verify_ext` rejects.
///
/// KNOWN DIVERGENCE at `n_vars = 0` (`f.len() == 1`): the device driver runs zero
/// rounds and therefore returns `claimed_sum = 0`, while `prove_ext` special-cases
/// the arity-0 sum-check and returns `f[0]·g[0]`. Reproduced faithfully here and
/// pinned by `sumcheck2_resident_model_zero_var_diverges_from_prove_ext`.
#[allow(clippy::type_complexity)]
pub fn sumcheck2_resident_model(
    f: &[Ext],
    g: &[Ext],
    transcript: &mut crate::transcript::Transcript,
) -> (Ext, Vec<[Ext; 3]>, Vec<Ext>, Ext, Ext) {
    assert_eq!(f.len(), g.len(), "sumcheck2_resident_model length mismatch");
    let n = f.len().trailing_zeros() as usize;
    assert_eq!(1usize << n, f.len(), "power-of-two length");
    let (mut fc, mut gc) = (f.to_vec(), g.to_vec());
    let mut round_polys = Vec::with_capacity(n);
    let mut point = Vec::with_capacity(n);
    let mut claimed_sum = Ext::zero();
    for round in 0..n {
        let rp = sumcheck2_round_poly_model(&fc, &gc);
        if round == 0 {
            claimed_sum = rp[0] + rp[1];
        }
        zkml_reduction::sumcheck_form_b::absorb_round3(transcript, &rp);
        let r = crate::goldilocks::challenge_goldilocks2(transcript);
        fc = sumcheck2_fold_model(&fc, r);
        gc = sumcheck2_fold_model(&gc, r);
        round_polys.push(rp);
        point.push(r);
    }
    (claimed_sum, round_polys, point, fc[0], gc[0])
}

// ---------------------------------------------------------------------------
// ALPHA-BATCHED degree-2 sum-check (LANE A keystone) — model of the
// `zkml_gl2_bsc_*` half of cuda/gl2_sumcheck.cu, driven by
// `gpu_ntt::{prove_batch_instances_ext_gpu, restrict2_batched_prove_ext_gpu}`
// through `bsc_run_from_ctx`. Host counterpart:
// `sumcheck_ext::prove_batch_instances_ext`.
//
// The m instances share ONE SLOT LAYOUT: instance h lives contiguously at
// gl2-offset `h·slot` in every buffer, where `slot = 2^n` is the FULL arity, and
// folding shrinks only the ACTIVE PREFIX of each slot — never the slot base. That
// invariant (fold writes `dst[h·slot + k]` for `k < half` while the slot stays
// `2^n` wide) is the one an index-flattening batched kernel most plausibly gets
// wrong, and it is modelled explicitly below rather than papered over by
// per-instance Vecs.
// ---------------------------------------------------------------------------

/// Model of `bsc_round_kernel` + `bsc_reduce_partials`: the α-COMBINED degree-2
/// round poly `combined[i] = Σ_h powers[h]·round_poly(f_h, g_h)[i]`.
///
/// Reproduces the device decomposition: a 2-D grid (`grid.x` = half-chunks,
/// `grid.y` = instance h) where block `(b, h)` grid-strides instance h's active
/// prefix and writes its 3-element partial at `partials[(h·SC_CAP_BLOCKS + b)·6]`
/// — note the stride between instances is the CAP (1024 blocks), NOT the live
/// `blocks`, so a reducer that walked it by `blocks` would read the wrong
/// instance. The single-block weighted reducer then walks the `m·blocks` partials
/// as a FLAT index (`h = idx/nblocks`, `b = idx%nblocks`) with stride
/// `blockDim.x`, multiplying each by `powers[h]` before accumulating; that is the
/// distributivity trick — weighting per-partial equals weighting per-instance.
///
/// `fs[h]`/`gs[h]` are the ACTIVE PREFIXES (length `2·half`) of instance h.
pub fn sumcheck2_batched_round_poly_model(
    fs: &[&[Ext]],
    gs: &[&[Ext]],
    powers: &[Ext],
) -> [Ext; 3] {
    let m = fs.len();
    assert_eq!(gs.len(), m, "sumcheck2_batched_round_poly_model instance mismatch");
    assert_eq!(powers.len(), m, "sumcheck2_batched_round_poly_model powers mismatch");
    if m == 0 {
        return [Ext::zero(); 3];
    }
    let half = fs[0].len() / 2;
    let blocks = half.div_ceil(SC2_THREADS_MODEL).clamp(1, SC2_CAP_BLOCKS_MODEL);
    let stride = blocks * SC2_THREADS_MODEL;
    // Stage 1: one block per (half-chunk b, instance h) — the 2-D grid.
    // Indexed [h][b] here; on device it is the sparse (h·1024 + b) offset.
    let mut partials = vec![[Ext::zero(); 3]; m * blocks];
    for (h, (&f, &g)) in fs.iter().zip(gs).enumerate() {
        assert_eq!(f.len(), 2 * half, "all instances share the active length");
        assert_eq!(g.len(), 2 * half, "f_h/g_h length mismatch");
        for b in 0..blocks {
            let sh: Vec<[Ext; 3]> = (0..SC2_THREADS_MODEL)
                .map(|t| {
                    let mut acc = [Ext::zero(); 3];
                    let mut k = b * SC2_THREADS_MODEL + t;
                    while k < half {
                        let (f0, f1) = (f[2 * k], f[2 * k + 1]);
                        let (g0, g1) = (g[2 * k], g[2 * k + 1]);
                        let p = [f0 * g0, f1 * g1, (f1 + f1 - f0) * (g1 + g1 - g0)];
                        for i in 0..3 {
                            acc[i] += p[i];
                        }
                        k += stride;
                    }
                    acc
                })
                .collect();
            partials[h * blocks + b] = sc2_tree(sh);
        }
    }
    // Stage 2: single-block WEIGHTED reduce over the flat (h, b) index space.
    let total = m * blocks;
    let sh: Vec<[Ext; 3]> = (0..SC2_THREADS_MODEL)
        .map(|t| {
            let mut acc = [Ext::zero(); 3];
            let mut idx = t;
            while idx < total {
                let (h, b) = (idx / blocks, idx % blocks);
                let w = powers[h];
                for i in 0..3 {
                    acc[i] += w * partials[h * blocks + b][i];
                }
                idx += SC2_THREADS_MODEL;
            }
            acc
        })
        .collect();
    sc2_tree(sh)
}

/// Model of `bsc_fold_kernel`: ONE grid-stride launch folding BOTH operands of
/// ALL `m` instances. `src` is the flat `m·slot` GF(p²) buffer (instance h based
/// at gl2-offset `h·slot`); the returned `dst` is the same shape, with only the
/// `half` active entries of each slot written — the rest is whatever the ping-pong
/// buffer already held, modelled here as zero, because the device never reads it
/// (the next round's `half` is smaller still).
///
/// The flat work index decomposes as `h = idx/half`, `k = idx%half`, so the
/// per-instance base is `h·slot` and NOT `h·half`: the slot base is fixed for the
/// whole sum-check while the active prefix shrinks. Getting that wrong reads a
/// different instance's data every round after the first.
pub fn sumcheck2_batched_fold_model(
    src: &[Ext],
    m: usize,
    half: usize,
    slot: usize,
    r: Ext,
) -> Vec<Ext> {
    assert_eq!(src.len(), m * slot, "batched fold buffer must be m·slot");
    assert!(2 * half <= slot, "active prefix must fit the slot");
    let mut dst = vec![Ext::zero(); m * slot];
    for idx in 0..m * half {
        let (h, k) = (idx / half, idx % half);
        let base = h * slot;
        let (e0, e1) = (src[base + 2 * k], src[base + 2 * k + 1]);
        dst[base + k] = e0 + r * (e1 - e0);
    }
    dst
}

/// Model of the WHOLE batched device sum-check — the loop
/// `gpu_ntt::bsc_run_from_ctx` drives, preceded by the α squeeze and power
/// ladder its callers perform. Returns `(point, round_polys, f_finals, g_finals)`,
/// where the finals are `bsc_gather_finals`' output (`f_h[0]` read at each slot
/// base).
///
/// TRANSCRIPT NOTE: this models the DEVICE DRIVER CORE only — α squeeze, power
/// ladder, round/fold loop, finals gather — and so it squeezes α as its FIRST
/// transcript action. The claims-binding absorb (the per-instance claimed sums,
/// bound BEFORE α; without it a prover solves one linear equation in the claimed
/// sums and lies in one instance for free) is performed by the DRIVER wrapping
/// this core. BOTH in-tree drivers do it THEMSELVES, exactly once — each has its
/// own wrapper model — and NEITHER wrapper's caller may absorb on its behalf:
///  * `prove_batch_instances_ext_gpu` RECOMPUTES the sums (its operands are
///    host-side at that seam) and absorbs them, then runs this core — modelled by
///    [`batch_instances_gpu_driver_model`]. Its caller `prove_batch_instances_ext`
///    therefore dispatches to it BEFORE performing its own absorb; absorbing on
///    both sides binds the claims TWICE and draws an α the verifier never sees.
///  * `restrict2_batched_prove_ext_gpu` absorbs its `claimed_sums` argument
///    in-driver (its operands stay device-resident, so it cannot recompute them),
///    then runs this core — modelled by [`restrict2_batched_driver_model`]. Its
///    caller likewise does not absorb before the call.
/// So callers of THIS function must absorb the claims themselves first, and a
/// gate that compares a real DRIVER against this CORE is comparing incompatible
/// surfaces (it will diverge at the very first squeeze, for every m and n). See
/// `sumcheck2_batched_resident_model_matches_prove_batch_instances_ext`,
/// `restrict2_batched_driver_model_matches_prove_batch_instances_ext` and the
/// pinned negative `batched_device_driver_without_claims_absorb_is_rejected`.
#[allow(clippy::type_complexity)]
pub fn sumcheck2_batched_resident_model(
    fs: &[Vec<Ext>],
    gs: &[Vec<Ext>],
    transcript: &mut crate::transcript::Transcript,
) -> (Vec<Ext>, Vec<[Ext; 3]>, Vec<Ext>, Vec<Ext>) {
    assert_eq!(fs.len(), gs.len(), "instance count mismatch");
    assert!(!fs.is_empty(), "at least one instance");
    let m = fs.len();
    let slot = fs[0].len();
    let n = slot.trailing_zeros() as usize;
    assert_eq!(1usize << n, slot, "power-of-two length");
    // α and the power ladder α^h, exactly as the device driver builds them.
    let alpha = crate::goldilocks::challenge_goldilocks2(transcript);
    let mut powers = Vec::with_capacity(m);
    let mut p = Ext::one();
    for _ in 0..m {
        powers.push(p);
        p *= alpha;
    }
    // The m instances are flattened CONTIGUOUSLY into one m·slot buffer.
    let mut f_all: Vec<Ext> = Vec::with_capacity(m * slot);
    let mut g_all: Vec<Ext> = Vec::with_capacity(m * slot);
    for h in 0..m {
        assert_eq!(fs[h].len(), slot, "all instances share arity");
        assert_eq!(gs[h].len(), slot, "f_h/g_h length mismatch");
        f_all.extend_from_slice(&fs[h]);
        g_all.extend_from_slice(&gs[h]);
    }
    let mut round_polys = Vec::with_capacity(n);
    let mut point = Vec::with_capacity(n);
    for round in 0..n {
        let half = slot >> (round + 1);
        let active_f: Vec<&[Ext]> =
            (0..m).map(|h| &f_all[h * slot..h * slot + 2 * half]).collect();
        let active_g: Vec<&[Ext]> =
            (0..m).map(|h| &g_all[h * slot..h * slot + 2 * half]).collect();
        let combined = sumcheck2_batched_round_poly_model(&active_f, &active_g, &powers);
        zkml_reduction::sumcheck_form_b::absorb_round3(transcript, &combined);
        let r = crate::goldilocks::challenge_goldilocks2(transcript);
        round_polys.push(combined);
        point.push(r);
        f_all = sumcheck2_batched_fold_model(&f_all, m, half, slot, r);
        g_all = sumcheck2_batched_fold_model(&g_all, m, half, slot, r);
    }
    // `bsc_gather_finals`: out[h] = buf[h·slot] — the slot BASE, not h.
    let f_finals: Vec<Ext> = (0..m).map(|h| f_all[h * slot]).collect();
    let g_finals: Vec<Ext> = (0..m).map(|h| g_all[h * slot]).collect();
    (point, round_polys, f_finals, g_finals)
}

/// Model of the FULL `gpu_ntt::restrict2_batched_prove_ext_gpu` transcript
/// behaviour: the fused resident restrict→batched-sum-check seam absorbs the
/// per-instance claimed sums (claims-binding) and only THEN squeezes α and runs
/// the device core ([`sumcheck2_batched_resident_model`]).
///
/// The driver takes `claimed_sums` as an argument instead of recomputing them
/// because the restricted operands `fs`/`gs` stay device-resident and never reach
/// the host — that is the entire point of the seam. For an honest prover they are
/// the caller's incoming C-claim values, and `Σ_x f_h(x)·g_h(x) == c_claim_h.value`
/// EXACTLY, so this reproduces `sumcheck_ext::prove_batch_instances_ext` (which
/// recomputes and absorbs the same values) byte-for-byte. Gated by
/// `restrict2_batched_driver_model_matches_prove_batch_instances_ext`; the
/// consequence of dropping the absorb is pinned by
/// `batched_device_driver_without_claims_absorb_is_rejected`.
#[allow(clippy::type_complexity)]
pub fn restrict2_batched_driver_model(
    fs: &[Vec<Ext>],
    gs: &[Vec<Ext>],
    claimed_sums: &[Ext],
    transcript: &mut crate::transcript::Transcript,
) -> (Vec<Ext>, Vec<[Ext; 3]>, Vec<Ext>, Vec<Ext>) {
    assert_eq!(claimed_sums.len(), fs.len(), "one claimed sum per instance");
    for v in claimed_sums {
        transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&v));
    }
    sumcheck2_batched_resident_model(fs, gs, transcript)
}

/// GPU-free model of the SECOND wrapper over the same device core:
/// `gpu_ntt::prove_batch_instances_ext_gpu`, which `sumcheck_ext.rs:273`
/// dispatches to as a drop-in for `prove_batch_instances_ext`.
///
/// It differs from [`restrict2_batched_driver_model`] in ONE respect, and the
/// difference is not cosmetic: at this seam the operands are already host-side
/// `Vec<Goldilocks2>`, so the wrapper RECOMPUTES the claimed sums exactly as the
/// CPU prover does instead of taking them as an argument. That keeps it a true
/// drop-in — no caller passes anything new.
///
/// This model exists because the absorb was MISSING here after the batch-RLC
/// Fiat–Shamir fix swept the CPU side and the sibling driver: prover and verifier
/// disagreed on transcript order, so every proof this path emitted was rejected.
/// It was caught only by the cuda-gated `prove_batch_instances_ext_gpu_matches_
/// cpu_bitexact` on a GPU box. Gated GPU-free by
/// `batch_instances_gpu_driver_model_matches_prove_batch_instances_ext`.
#[allow(clippy::type_complexity)]
pub fn batch_instances_gpu_driver_model(
    fs: &[Vec<Ext>],
    gs: &[Vec<Ext>],
    transcript: &mut crate::transcript::Transcript,
) -> (Vec<Ext>, Vec<[Ext; 3]>, Vec<Ext>, Vec<Ext>) {
    let sums: Vec<Ext> = fs
        .iter()
        .zip(gs)
        .map(|(f, g)| f.iter().zip(g).fold(Ext::zero(), |acc, (&a, &b)| acc + a * b))
        .collect();
    for v in &sums {
        transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&v));
    }
    sumcheck2_batched_resident_model(fs, gs, transcript)
}

// ===========================================================================
// WS6 RESTRICT (base-matrix × GF(p²)-vector GEMV) — model of
// cuda/gl2_restrict.cu, driven by `gpu_ntt::{restrict_gl2, GpuMatrix::restrict,
// restrict_batched_resident*, restrict_then_prove_ext_gpu}`.
//
// Every ext claim reduction goes through this GEMV, and the two orientations run
// COMPLETELY DIFFERENT kernels — which is exactly why one GPU-free model per
// orientation is needed:
//
//   collapse_rows = 1: out[c] = Σ_r eq[r]·M[r·cols+c]   (length cols)
//       `restrict_rows_tiled_kernel` + `reduce_row_tiles`: thread-per-column,
//       TILED over rows on grid.y into a partial buffer, then a second kernel
//       folds the tiles.
//   collapse_rows = 0: out[r] = Σ_c eq[c]·M[r·cols+c]   (length rows)
//       `restrict_cols_kernel`: ONE BLOCK PER OUTPUT ROW, 256 threads
//       stride-reducing the row through a shared-memory tree.
//
// Host counterpart: `sumcheck_ext::restrict_base_by_ext`. The device multiplies
// via `gl2_scale_base(e, m) = (e.c0·m, e.c1·m)` — two BASE muls, no Karatsuba —
// where the host writes `eq[r] * lift(m)`; the model uses the device's two-base-mul
// form, so the tests also pin that `scale_base ≡ full GF(p²) mul by a lifted base`.
// ===========================================================================

/// Model of `pick_row_tiles`: `clamp(ceil(262144/cols), 1, rows)` — the launcher's
/// choice of how many row-tiles to split the reduction into, aiming at ~256K
/// resident threads. Reproduced because `rows_per_tile = ceil(rows/n_tiles)` can
/// then OVER-COVER (`n_tiles·rows_per_tile > rows`), leaving trailing tiles with
/// an empty row range — those still WRITE a zero partial that `reduce_row_tiles`
/// sums, and a model that silently dropped them would hide an out-of-range read.
pub fn restrict_pick_row_tiles_model(rows: usize, cols: usize) -> usize {
    assert!(rows > 0 && cols > 0, "restrict_pick_row_tiles_model needs a non-empty matrix");
    (262144usize.div_ceil(cols)).clamp(1, rows)
}

/// Model of `restrict_rows_tiled_kernel` + `reduce_row_tiles` (collapse_rows = 1)
/// at an EXPLICIT tile count, so the kernel arithmetic can be pinned at
/// decompositions the launcher would not pick (in particular one with an empty
/// trailing tile). `out[c] = Σ_ty partial[ty][c]`, `partial[ty][c] = Σ_{r ∈ tile}
/// eq[r]·M[r·cols+c]`, with `r0 = ty·rows_per_tile`, `r1 = min(r0+rows_per_tile,
/// rows)` and an EMPTY range when `r0 ≥ rows` (the kernel's `for r = r0; r < r1`
/// simply does not execute, and it still stores the zero accumulator).
pub fn restrict_rows_tiled_model(
    m: &[Goldilocks],
    eq: &[Ext],
    rows: usize,
    cols: usize,
    n_tiles: usize,
) -> Vec<Ext> {
    assert_eq!(m.len(), rows * cols, "restrict_rows_tiled_model matrix shape");
    assert_eq!(eq.len(), rows, "collapse_rows eq must have `rows` entries");
    assert!(n_tiles >= 1, "at least one tile");
    let rows_per_tile = rows.div_ceil(n_tiles);
    // Stage 1: one partial row per tile (thread-per-column inside the tile).
    let partial: Vec<Vec<Ext>> = (0..n_tiles)
        .map(|ty| {
            let r0 = ty * rows_per_tile;
            let r1 = (r0 + rows_per_tile).min(rows);
            (0..cols)
                .map(|c| {
                    let mut acc = Ext::zero();
                    let mut r = r0;
                    while r < r1 {
                        let e = eq[r];
                        let s = m[r * cols + c];
                        // gl2_scale_base: two BASE muls, not a Karatsuba mul.
                        acc += ark_ff::Field::mul_by_base_prime_field(&e, &s);
                        r += 1;
                    }
                    acc
                })
                .collect()
        })
        .collect();
    // Stage 2: fold the tiles, ascending ty, exactly as `reduce_row_tiles` does.
    (0..cols)
        .map(|c| {
            let mut acc = Ext::zero();
            for p in partial.iter() {
                acc += p[c];
            }
            acc
        })
        .collect()
}

const RC_THREADS_MODEL: usize = 256;

/// Model of `restrict_cols_kernel` (collapse_rows = 0): ONE BLOCK PER OUTPUT ROW,
/// each block's 256 threads striding the row (`for c = tid; c < cols; c += 256`)
/// into a shared-memory tree reduction. Threads with `tid ≥ cols` contribute a
/// zero accumulator — they still participate in the tree, which is why the model
/// builds the full 256-lane array rather than only `min(cols, 256)` lanes.
pub fn restrict_cols_block_model(
    m: &[Goldilocks],
    eq: &[Ext],
    rows: usize,
    cols: usize,
) -> Vec<Ext> {
    assert_eq!(m.len(), rows * cols, "restrict_cols_block_model matrix shape");
    assert_eq!(eq.len(), cols, "collapse_cols eq must have `cols` entries");
    (0..rows)
        .map(|r| {
            let mut sh: Vec<Ext> = (0..RC_THREADS_MODEL)
                .map(|tid| {
                    let mut acc = Ext::zero();
                    let mut c = tid;
                    while c < cols {
                        let e = eq[c];
                        let s = m[r * cols + c];
                        acc += ark_ff::Field::mul_by_base_prime_field(&e, &s);
                        c += RC_THREADS_MODEL;
                    }
                    acc
                })
                .collect();
            let mut s = RC_THREADS_MODEL / 2;
            while s > 0 {
                for t in 0..s {
                    let hi = sh[t + s];
                    sh[t] += hi;
                }
                s >>= 1;
            }
            sh[0]
        })
        .collect()
}

/// Model of the `zkml_gl2_restrict` LAUNCHER: dispatch on `collapse_rows` to the
/// tiled row-reduction (with the launcher's own `pick_row_tiles` choice) or to the
/// one-block-per-row column reduction. This is the entry every restrict path
/// (`restrict_gl2`, `GpuMatrix::restrict`, `zkml_gl2_restrict_dev2`, both batched
/// entries) funnels through, so one model covers them all — the batched entries
/// differ only in transfer bookkeeping, running the SAME two kernels per pair.
pub fn gl2_restrict_model(
    m: &[Goldilocks],
    eq: &[Ext],
    rows: usize,
    cols: usize,
    collapse_rows: bool,
) -> Vec<Ext> {
    if collapse_rows {
        let n_tiles = restrict_pick_row_tiles_model(rows, cols);
        restrict_rows_tiled_model(m, eq, rows, cols, n_tiles)
    } else {
        restrict_cols_block_model(m, eq, rows, cols)
    }
}

// ===========================================================================
// GPU-FREE GATES. These used to live in `gpu_ntt.rs` and therefore never ran on
// a developer machine. They run on every build now.
// ===========================================================================

#[cfg(test)]
mod resident_field_ops_tests {
    use super::*;
    use ark_ff::UniformRand;
    use ark_std::test_rng;

    fn rand_vec(n: usize, rng: &mut impl ark_std::rand::Rng) -> Vec<Goldilocks> {
        (0..n).map(|_| Goldilocks::rand(rng)).collect()
    }

    /// GATE (transpose): the device transpose model equals an INDEPENDENT naive
    /// transpose, bit-for-bit, over several non-square shapes. Anchors the .cu's
    /// index permutation (validated on the box the same way).
    #[test]
    fn resident_transpose_model_matches_ref() {
        let mut rng = test_rng();
        for &(rows, cols) in &[(1usize, 1usize), (2, 3), (8, 5), (16, 16), (4, 32)] {
            let m = rand_vec(rows * cols, &mut rng);
            let got = resident_field_transpose_model(&m, rows, cols);
            // Independent reference (different loop order).
            let mut want = vec![Goldilocks::from(0u64); rows * cols];
            for c in 0..cols {
                for r in 0..rows {
                    want[c * rows + r] = m[r * cols + c];
                }
            }
            assert_eq!(got, want, "transpose model != reference ({rows}x{cols})");
            // Double transpose is identity (rows/cols swap back).
            let back = resident_field_transpose_model(&got, cols, rows);
            assert_eq!(back, m, "double transpose != identity ({rows}x{cols})");
        }
    }

    /// GATE (sgd): the device SGD model equals the INDEPENDENT `w − lr·g` field
    /// computation, bit-for-bit. Anchors the .cu's `gl_sub(w, gl_mul(lr, g))`.
    #[test]
    fn resident_sgd_model_matches_ref() {
        let mut rng = test_rng();
        for n in [1usize, 7, 64, 300] {
            let w = rand_vec(n, &mut rng);
            let g = rand_vec(n, &mut rng);
            let lr = Goldilocks::rand(&mut rng);
            let got = resident_field_sgd_model(&w, &g, lr);
            let want: Vec<Goldilocks> = (0..n).map(|i| w[i] - lr * g[i]).collect();
            assert_eq!(got, want, "sgd model != reference (n={n})");
        }
    }

    /// GATE (add): the device add model equals the INDEPENDENT `a + b` field
    /// computation, bit-for-bit. Anchors the .cu's `gl_add(a, b)`.
    #[test]
    fn resident_add_model_matches_ref() {
        let mut rng = test_rng();
        for n in [1usize, 5, 64, 257] {
            let a = rand_vec(n, &mut rng);
            let b = rand_vec(n, &mut rng);
            let got = resident_field_add_model(&a, &b);
            let want: Vec<Goldilocks> = (0..n).map(|i| a[i] + b[i]).collect();
            assert_eq!(got, want, "add model != reference (n={n})");
        }
    }
}

#[cfg(test)]
mod gl2_ext_ops_tests {
    use super::*;
    use crate::gpu_pipeline::GpuPipeline;
    use ark_ff::UniformRand;
    use ark_std::test_rng;

    fn rand_ext(n: usize, rng: &mut impl ark_std::rand::Rng) -> Vec<Ext> {
        (0..n).map(|_| Ext::rand(rng)).collect()
    }
    fn rand_base(n: usize, rng: &mut impl ark_std::rand::Rng) -> Vec<Goldilocks> {
        (0..n).map(|_| Goldilocks::rand(rng)).collect()
    }

    /// GATE (eq): the device's per-index bit-product model equals the host
    /// tensor-product doubling — both `crate::resident::reduce::eq_weights_ext` and
    /// `GpuPipeline::eq_ext_resident` — bit-for-bit, over 0..8 variables. Anchors
    /// the kernel's LITTLE-ENDIAN bit convention (`z[j]` ↔ bit j), which is the
    /// one thing an independent-index eq kernel can silently get backwards.
    #[test]
    /// T8 GATE — the host model's domain IS the kernel's, read out of the `.cu`.
    ///
    /// `EQ_MAX_VARS` was defined only in `cuda/gl2_ext_ops.cu`. Parsing the
    /// `#define` rather than restating the number is the point: a constant pair
    /// asserted against its own copy pins nothing.
    #[test]
    fn eq_max_vars_model_matches_the_kernel_domain() {
        let src = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/cuda/gl2_ext_ops.cu"))
            .expect("cuda/gl2_ext_ops.cu");
        let line = src
            .lines()
            .find(|l| l.trim_start().starts_with("#define EQ_MAX_VARS"))
            .expect("EQ_MAX_VARS #define");
        let kernel: usize = line
            .split_whitespace()
            .nth(2)
            .and_then(|t| t.parse().ok())
            .expect("EQ_MAX_VARS value");
        assert_eq!(kernel, EQ_MAX_VARS_MODEL, "cuda EQ_MAX_VARS and the host model disagree");
        // …and the model actually REFUSES past it, as the kernel does
        // (`rc = 1`, null buffer) rather than answering for a domain the device
        // has none.
        let over = vec![Ext::one(); EQ_MAX_VARS_MODEL + 1];
        assert!(eq_weights_ext_model_checked(&over).is_none());
        let ok = vec![Ext::one(); 3];
        assert!(eq_weights_ext_model_checked(&ok).is_some());
    }

    #[test]
    fn eq_weights_ext_model_matches_ref() {
        let mut rng = test_rng();
        for n_vars in 0..9usize {
            let z = rand_ext(n_vars, &mut rng);
            let got = eq_weights_ext_model(&z);
            let want = crate::resident::reduce::eq_weights_ext(&z);
            assert_eq!(got.len(), 1usize << n_vars, "eq model length (n_vars={n_vars})");
            assert_eq!(got, want, "eq model != resident::reduce::eq_weights_ext (n_vars={n_vars})");
            // …and against the pipeline op the device path replaces.
            let mut p = GpuPipeline::new();
            let host = p.eq_ext_resident(&z);
            let host = p.download_ext(&host);
            assert_eq!(got, host, "eq model != GpuPipeline::eq_ext_resident (n_vars={n_vars})");
        }
    }

    /// GATE (rlc): the device RLC model equals `GpuPipeline::rlc_ext_resident`
    /// bit-for-bit for several term counts / lengths (including the 1-term and
    /// odd-length cases). Anchors the kernel's per-element accumulation.
    #[test]
    fn rlc_ext_model_matches_ref() {
        let mut rng = test_rng();
        for &(m, n) in &[(1usize, 1usize), (1, 64), (2, 7), (3, 300), (5, 256)] {
            let bufs: Vec<Vec<Ext>> = (0..m).map(|_| rand_ext(n, &mut rng)).collect();
            let coefs = rand_ext(m, &mut rng);
            let terms: Vec<(Ext, &[Ext])> =
                coefs.iter().zip(&bufs).map(|(&c, b)| (c, b.as_slice())).collect();
            let got = rlc_ext_model(&terms, n);
            let mut p = GpuPipeline::new();
            let res: Vec<_> = bufs.iter().map(|b| p.upload_ext(b)).collect();
            let host_terms: Vec<_> = coefs.iter().copied().zip(res.iter()).collect();
            let host = p.rlc_ext_resident(&host_terms);
            let host = p.download_ext(&host);
            assert_eq!(got, host, "rlc model != GpuPipeline::rlc_ext_resident (m={m}, n={n})");
        }
    }

    /// GATE (lift): the device lift model equals `GpuPipeline::lift_ext_resident`
    /// bit-for-bit — i.e. `c0 = value, c1 = 0`, and the interleaving the kernel
    /// writes is the one `register_ext` uses.
    #[test]
    fn lift_ext_model_matches_ref() {
        let mut rng = test_rng();
        for n in [1usize, 5, 64, 257] {
            let base = rand_base(n, &mut rng);
            let got = lift_base_to_ext_model(&base);
            let mut p = GpuPipeline::new();
            let res = p.upload_base(&base);
            let host = p.lift_ext_resident(&res);
            let host = p.download_ext(&host);
            assert_eq!(got, host, "lift model != GpuPipeline::lift_ext_resident (n={n})");
            // The flattening the .cu writes: [c0, c1] per element, c1 = 0.
            let flat: Vec<u64> = got.iter().flat_map(|e| crate::goldilocks::ext_coords(e).map(to_u64)).collect();
            let d = crate::goldilocks::EXT_DEGREE;
            for (i, b) in base.iter().enumerate() {
                assert_eq!(flat[d * i], to_u64(*b), "lift c0 (i={i})");
                for k in 1..d {
                    assert_eq!(flat[d * i + k], 0, "lift c{k} must be zero (i={i})");
                }
            }
        }
    }

    /// GATE (product-sum): the device's TWO-STAGE BLOCK-REDUCTION model equals the
    /// host's sequential fold (`GpuPipeline::product_sum`) bit-for-bit, including
    /// at lengths that exercise the grid-stride tail (n not a multiple of 256) and
    /// the >1024-block cap. This is the concrete demonstration that the parallel
    /// reduction ORDER is irrelevant in GF(p²) — exact modular addition.
    #[test]
    fn product_sum_ext_model_matches_ref() {
        let mut rng = test_rng();
        for n in [1usize, 2, 255, 256, 257, 1000, 4096] {
            let f = rand_ext(n, &mut rng);
            let g = rand_ext(n, &mut rng);
            let got = product_sum_ext_model(&f, &g);
            let mut p = GpuPipeline::new();
            let (fr, gr) = (p.upload_ext(&f), p.upload_ext(&g));
            let host = p.product_sum(&fr, &gr);
            assert_eq!(got, host, "product_sum model != GpuPipeline::product_sum (n={n})");
            // Independent order-insensitivity check: reversed sequential fold.
            let rev = f
                .iter()
                .zip(&g)
                .rev()
                .fold(Ext::zero(), |acc, (&a, &b)| acc + a * b);
            assert_eq!(got, rev, "reduction order changed the value (n={n})");
        }
    }

    /// GATE (degree-3 round poly): the device round-poly model equals an
    /// INDEPENDENT derivation of the same four numbers — for each pair, the
    /// multilinear `*(X) = *0 + X·(*1 − *0)` evaluated at the field elements
    /// `X = 0, 1, 2, 3` and multiplied out, summed sequentially over pairs.
    ///
    /// This is the check that matters for the kernel: it pins BOTH that the
    /// evaluation points are `{0,1,2,3}` (not `{0,1,2}` as in the degree-2 path,
    /// nor `{0,1,−1,2}`) AND that the kernel's repeated-addition construction of
    /// the higher points really is that multilinear. It also re-demonstrates the
    /// reduction-order irrelevance: the model reduces in the device's two-stage
    /// block tree, the reference in one sequential pass.
    #[test]
    fn sumcheck3_round_poly_model_matches_ref() {
        let mut rng = test_rng();
        // Lengths spanning the grid-stride tail (half not a multiple of 256) and
        // several blocks; the sum-check itself always uses powers of two.
        for len in [2usize, 8, 512, 514, 2048] {
            let (f, g, h) = (rand_ext(len, &mut rng), rand_ext(len, &mut rng), rand_ext(len, &mut rng));
            let got = sumcheck3_round_poly_model(&f, &g, &h);
            let xs = [0u64, 1, 2, 3].map(Ext::from);
            let mut want = [Ext::zero(); 4];
            for k in 0..len / 2 {
                for (i, &x) in xs.iter().enumerate() {
                    let fx = f[2 * k] + x * (f[2 * k + 1] - f[2 * k]);
                    let gx = g[2 * k] + x * (g[2 * k + 1] - g[2 * k]);
                    let hx = h[2 * k] + x * (h[2 * k + 1] - h[2 * k]);
                    want[i] += fx * gx * hx;
                }
            }
            assert_eq!(got, want, "degree-3 round poly model != multilinear-at-{{0,1,2,3}} (len={len})");
        }
    }

    /// GATE (degree-3 fold): the device fold model equals an INDEPENDENT
    /// even/odd-split fold `lo + r·(hi − lo)`, bit-for-bit, and halves the length.
    #[test]
    fn sumcheck3_fold_model_matches_ref() {
        let mut rng = test_rng();
        for len in [2usize, 16, 1024] {
            let e = rand_ext(len, &mut rng);
            let r = Ext::rand(&mut rng);
            let got = sumcheck3_fold_model(&e, r);
            let lo: Vec<Ext> = e.iter().step_by(2).copied().collect();
            let hi: Vec<Ext> = e.iter().skip(1).step_by(2).copied().collect();
            let want: Vec<Ext> =
                lo.iter().zip(&hi).map(|(&a, &b)| a + r * (b - a)).collect();
            assert_eq!(got.len(), len / 2, "fold must halve (len={len})");
            assert_eq!(got, want, "fold model != lo + r·(hi−lo) (len={len})");
        }
    }

    /// GATE (degree-3 sum-check, THE ANCHOR): the whole resident round loop —
    /// round polys, Fiat–Shamir absorb, challenges, in-place folds — reproduces
    /// [`crate::sumcheck_ext::prove3_ext`] EXACTLY: same claimed sum, same round
    /// polynomials, same point, same three finals. `prove3_ext` is the host
    /// prover the device path replaces, so bit-identity here is the whole
    /// contract: it means `verify3_ext` accepts the device proof unchanged.
    ///
    /// Both provers walk a transcript, so a mismatch in the ABSORB (limb order,
    /// count) shows up as diverging challenges from round 1 on — which is the
    /// failure mode a value-only comparison of a single round poly would miss.
    #[test]
    fn sumcheck3_resident_model_matches_prove3_ext() {
        let mut rng = test_rng();
        for n_vars in [1usize, 2, 5, 10] {
            let len = 1usize << n_vars;
            let (f, g, h) = (rand_ext(len, &mut rng), rand_ext(len, &mut rng), rand_ext(len, &mut rng));
            let mut t_model = crate::transcript::Transcript::new(b"sc3-model-gate");
            let mut t_host = crate::transcript::Transcript::new(b"sc3-model-gate");
            let (cs_m, rps_m, pt_m, ff_m, gf_m, hf_m) =
                sumcheck3_resident_model(&f, &g, &h, &mut t_model);
            let (cs_h, proof_h, pt_h, ff_h, gf_h, hf_h) =
                crate::sumcheck_ext::prove3_ext(&f, &g, &h, &mut t_host);
            assert_eq!(cs_m, cs_h, "claimed sum (n_vars={n_vars})");
            assert_eq!(rps_m, proof_h.round_polys, "round polys (n_vars={n_vars})");
            assert_eq!(pt_m, pt_h, "sum-check point (n_vars={n_vars})");
            assert_eq!((ff_m, gf_m, hf_m), (ff_h, gf_h, hf_h), "finals (n_vars={n_vars})");
            // The claimed sum really is Σ_x f·g·h (independent of both provers).
            let brute = (0..len).fold(Ext::zero(), |a, i| a + f[i] * g[i] * h[i]);
            assert_eq!(cs_m, brute, "claimed sum != Σ f·g·h (n_vars={n_vars})");
        }
    }

    /// GATE (degree-3 sum-check, VERIFIER): the model's proof is accepted by the
    /// production [`crate::sumcheck_ext::verify3_ext`] on a transcript that saw
    /// the same prefix, and the reduced claim equals `f(r)·g(r)·h(r)` — the
    /// device path's actual obligation, checked without touching `prove3_ext`.
    #[test]
    fn sumcheck3_resident_model_proof_verifies() {
        let mut rng = test_rng();
        for n_vars in [1usize, 3, 7] {
            let len = 1usize << n_vars;
            let (f, g, h) = (rand_ext(len, &mut rng), rand_ext(len, &mut rng), rand_ext(len, &mut rng));
            let mut tp = crate::transcript::Transcript::new(b"sc3-verify-gate");
            let (claimed, rps, point, ff, gf, hf) = sumcheck3_resident_model(&f, &g, &h, &mut tp);
            let proof = crate::sumcheck_ext::Sumcheck3ExtProof { round_polys: rps };
            let mut tv = crate::transcript::Transcript::new(b"sc3-verify-gate");
            let (vpoint, expected) =
                crate::sumcheck_ext::verify3_ext(claimed, n_vars, &proof, &mut tv)
                    .expect("verify3_ext must accept the resident-model proof");
            assert_eq!(vpoint, point, "verifier point (n_vars={n_vars})");
            assert_eq!(expected, ff * gf * hf, "reduced claim != f(r)·g(r)·h(r) (n_vars={n_vars})");
        }
    }

    /// GATE (degree-3, GOLDEN VECTOR): pins cuda/gl2_sumcheck3.cu ITSELF, not
    /// just the Rust model of it. The numbers below were emitted by the REAL
    /// `sc3_round_kernel` + `sc3_reduce_partials` + `sc3_fold_kernel` — the .cu
    /// compiled from source and run under a thread-accurate CPU emulation of the
    /// launch (256 real threads, a real `__syncthreads` barrier, kernel source
    /// unmodified apart from stripping the `<<<>>>` syntax) — so they are the
    /// output of goldilocks.cuh's `gl2_mul`/`gl2_add`/`gl2_sub`, not of a Rust
    /// re-derivation.
    ///
    /// This is the same technique the `eq_weights_ext_kernel_golden_vector` gate
    /// uses, and it is what makes the degree-3 kernel's convention checkable on a
    /// machine with no GPU: if the .cu's non-residue, Karatsuba convention, index
    /// math or evaluation points ever drift from `round_poly3_ext`, this fails
    /// here rather than on the box.
    // Golden limbs of a GF(p^2) kernel run.
    #[cfg(not(feature = "field_k3"))]
    #[test]
    fn sumcheck3_kernel_golden_vector() {
        const LEN: u64 = 16;
        let mk = |a: u64, b: u64| Ext::new(Goldilocks::from(a), Goldilocks::from(b));
        let f: Vec<Ext> = (0..LEN).map(|i| mk(i + 1, i + 2)).collect();
        let g: Vec<Ext> = (0..LEN).map(|i| mk(2 * i + 3, i + 5)).collect();
        let h: Vec<Ext> = (0..LEN).map(|i| mk(i * i + 1, 3 * i + 2)).collect();

        // sc3_round_kernel + sc3_reduce_partials, 1 block × 256 threads, half = 8.
        let from_kernel_round: [u64; 8] =
            [1657456, 604264, 2184104, 790544, 2811984, 1012872, 3550600, 1274704];
        let model_round: Vec<u64> = sumcheck3_round_poly_model(&f, &g, &h)
            .iter()
            .flat_map(|e| [to_u64(e.c0), to_u64(e.c1)])
            .collect();
        assert_eq!(
            model_round, from_kernel_round,
            "cuda/gl2_sumcheck3.cu round poly != sumcheck3_round_poly_model"
        );
        // …and the same four numbers from the production host prover, which is
        // the statement that matters: the KERNEL agrees with `prove3_ext`'s
        // first round poly (whose sum over X=0,1 is the claimed sum).
        let mut t = crate::transcript::Transcript::new(b"sc3-golden");
        let (_, proof, ..) = crate::sumcheck_ext::prove3_ext(&f, &g, &h, &mut t);
        let host_round: Vec<u64> =
            proof.round_polys[0].iter().flat_map(|e| [to_u64(e.c0), to_u64(e.c1)]).collect();
        assert_eq!(
            host_round, from_kernel_round,
            "cuda/gl2_sumcheck3.cu round poly != sumcheck_ext::prove3_ext round 0"
        );

        // sc3_fold_kernel on f with r = 5 + 9·X (X² = 7).
        let r = mk(5, 9);
        let from_kernel_fold: [u64; 16] =
            [69, 16, 71, 18, 73, 20, 75, 22, 77, 24, 79, 26, 81, 28, 83, 30];
        let model_fold: Vec<u64> = sumcheck3_fold_model(&f, r)
            .iter()
            .flat_map(|e| [to_u64(e.c0), to_u64(e.c1)])
            .collect();
        assert_eq!(
            model_fold, from_kernel_fold,
            "cuda/gl2_sumcheck3.cu fold != sumcheck3_fold_model (GF(p²) mul convention)"
        );
    }

    /// GATE (eq, GOLDEN VECTOR): pins the .cu's GF(p²) CONVENTION, not just the
    /// Rust model's. The bytes below were emitted by the REAL `eq_ext_kernel` in
    /// cuda/gl2_ext_ops.cu — compiled from source and run under a thread-accurate
    /// CPU emulation of the launch (real threads + a real `__syncthreads`
    /// barrier), so they are the output of goldilocks.cuh's `gl2_mul`/`gl2_sub`,
    /// not of a Rust re-derivation. They must equal arkworks'
    /// [`crate::resident::reduce::eq_weights_ext`] limb-for-limb; if the device
    /// non-residue, Karatsuba convention or bit order ever drifts from the field,
    /// this fails without needing a GPU.
    // Golden limbs of a GF(p^2) kernel run.
    #[cfg(not(feature = "field_k3"))]
    #[test]
    fn eq_weights_ext_kernel_golden_vector() {
        let z: Vec<Ext> = [(3u64, 5u64), (7, 11), (13, 17)]
            .iter()
            .map(|&(a, b)| Ext::new(Goldilocks::from(a), Goldilocks::from(b)))
            .collect();
        let flat: Vec<u64> = crate::resident::reduce::eq_weights_ext(&z)
            .iter()
            .flat_map(|e| [to_u64(e.c0), to_u64(e.c1)])
            .collect();
        let from_kernel: Vec<u64> = vec![
            18446744069414573369,
            18446744069414576948,
            12333,
            7607,
            11571,
            7467,
            18446744069414571357,
            18446744069414576603,
            11349,
            7425,
            18446744069414571585,
            18446744069414576651,
            18446744069414572351,
            18446744069414576797,
            13370,
            7786,
        ];
        assert_eq!(flat, from_kernel, "cuda/gl2_ext_ops.cu eq output != arkworks eq_weights_ext");
        // …and the model reproduces the same limbs (kernel ≡ model ≡ host).
        let model: Vec<u64> =
            eq_weights_ext_model(&z).iter().flat_map(|e| [to_u64(e.c0), to_u64(e.c1)]).collect();
        assert_eq!(model, from_kernel, "eq model != cuda/gl2_ext_ops.cu eq output");
    }
}

/// `cuda/port_ntt16.cu` (`ZKML_NTT16`) hard-codes w_16 = 2^156 in its
/// in-register DFT16, and its NTT gate builds twiddles as 7^((p-1)/n): both
/// hold only for the port's root, arkworks `group_gen` with generator 7.
#[cfg(test)]
mod ntt16_root_rule_tests {
    use super::*;
    use ark_ff::Field;
    use ark_poly::{EvaluationDomain, Radix2EvaluationDomain};

    #[test]
    fn port_root_is_seven_rule_and_gives_w16_two_pow_156() {
        let two156 = Goldilocks::from(2u64).pow([156u64]);
        let seven = Goldilocks::from(7u64);
        let p_minus_1 = 0xFFFF_FFFF_0000_0000u64;
        for log_n in 4..=32usize {
            let n = 1usize << log_n;
            let w = Radix2EvaluationDomain::<Goldilocks>::new(n).expect("domain").group_gen;
            assert_eq!(w, seven.pow([p_minus_1 >> log_n]), "root of 2^{log_n} is not 7^((p-1)/n)");
            assert_eq!(w.pow([(n / 16) as u64]), two156, "w_16 of 2^{log_n} is not 2^156");
        }
    }
}

#[cfg(test)]
mod ntt_stage_parallel_model_tests {
    use super::*;
    use ark_ff::UniformRand;
    use ark_poly::{EvaluationDomain, Radix2EvaluationDomain};
    use ark_std::test_rng;

    /// Every width, so each lead-pass class, on 1, odd and many rows.
    #[test]
    fn ntt_stage_parallel_model_matches_arkworks() {
        let mut rng = test_rng();
        for log_n in 2..=13usize {
            let n = 1usize << log_n;
            let domain = Radix2EvaluationDomain::<Goldilocks>::new(n).unwrap();
            let mut tw = Vec::with_capacity(n / 2);
            let mut cur = Goldilocks::one();
            for _ in 0..n / 2 {
                tw.push(cur);
                cur *= domain.group_gen;
            }
            for m_rows in [1usize, 3, 8] {
                let data: Vec<Goldilocks> =
                    (0..m_rows * n).map(|_| Goldilocks::rand(&mut rng)).collect();
                let mut got = data.clone();
                ntt_stage_parallel_model(&mut got, &tw, m_rows, n);
                for r in 0..m_rows {
                    assert_eq!(
                        &got[r * n..(r + 1) * n],
                        &domain.fft(&data[r * n..(r + 1) * n])[..],
                        "model != arkworks, row {r} of {m_rows} at 2^{log_n}"
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod gl2_sumcheck2_tests {
    use super::*;
    use ark_ff::UniformRand;
    use ark_std::test_rng;

    fn rand_ext(n: usize, rng: &mut impl ark_std::rand::Rng) -> Vec<Ext> {
        (0..n).map(|_| Ext::rand(rng)).collect()
    }

    /// GATE (degree-2 round poly): the device round-poly model equals an
    /// INDEPENDENT derivation of the same three numbers — for each pair, the
    /// multilinear `*(X) = *0 + X·(*1 − *0)` evaluated at the field elements
    /// `X = 0, 1, 2` and multiplied out, summed sequentially over pairs.
    ///
    /// Pins BOTH that the evaluation points are `{0,1,2}` (three, not the degree-3
    /// kernel's four) AND that the kernel's `2·f1 − f0` really is that multilinear
    /// at X = 2. It also re-demonstrates reduction-order irrelevance: the model
    /// reduces in the device's two-stage block tree, the reference in one pass.
    ///
    /// Lengths cover the grid-stride tail (`half` not a multiple of 256), several
    /// blocks, and — the case a capped grid gets wrong — `half` PAST the 1024-block
    /// cap (`1024·256 = 262144` pairs), where the surplus must be absorbed by the
    /// grid-stride loop rather than by more blocks.
    #[test]
    fn sumcheck2_round_poly_model_matches_ref() {
        let mut rng = test_rng();
        for half in [1usize, 4, 256, 257, 1024, 262144, 262145] {
            let len = 2 * half;
            let (f, g) = (rand_ext(len, &mut rng), rand_ext(len, &mut rng));
            let got = sumcheck2_round_poly_model(&f, &g);
            let xs = [0u64, 1, 2].map(Ext::from);
            let mut want = [Ext::zero(); 3];
            for k in 0..half {
                for (i, &x) in xs.iter().enumerate() {
                    let fx = f[2 * k] + x * (f[2 * k + 1] - f[2 * k]);
                    let gx = g[2 * k] + x * (g[2 * k + 1] - g[2 * k]);
                    want[i] += fx * gx;
                }
            }
            assert_eq!(got, want, "degree-2 round poly model != multilinear-at-{{0,1,2}} (half={half})");
        }
    }

    /// GATE (degree-2 fold): the device fold model equals an INDEPENDENT
    /// even/odd-split fold `lo + r·(hi − lo)`, bit-for-bit, and halves the length.
    /// `len = 2` is the terminal round, where a mis-halved output would leave the
    /// final scalar read out of the wrong slot.
    #[test]
    fn sumcheck2_fold_model_matches_ref() {
        let mut rng = test_rng();
        for len in [2usize, 16, 1024] {
            let e = rand_ext(len, &mut rng);
            let r = Ext::rand(&mut rng);
            let got = sumcheck2_fold_model(&e, r);
            let lo: Vec<Ext> = e.iter().step_by(2).copied().collect();
            let hi: Vec<Ext> = e.iter().skip(1).step_by(2).copied().collect();
            let want: Vec<Ext> = lo.iter().zip(&hi).map(|(&a, &b)| a + r * (b - a)).collect();
            assert_eq!(got.len(), len / 2, "fold must halve (len={len})");
            assert_eq!(got, want, "fold model != lo + r·(hi−lo) (len={len})");
        }
    }

    /// GATE (degree-2 sum-check, THE ANCHOR): the whole resident round loop —
    /// round polys, Fiat–Shamir absorb, challenges, in-place folds — reproduces
    /// [`crate::sumcheck_ext::prove_ext`] EXACTLY: same claimed sum, same round
    /// polynomials, same point, same two finals. `prove_ext` is the host prover
    /// the device path replaces on EVERY ext reduction, so bit-identity here is
    /// the whole contract: `verify_ext` accepts the device proof unchanged.
    ///
    /// Both provers walk a transcript, so a mismatch in the ABSORB (limb order,
    /// count) shows up as diverging challenges from round 1 on — the failure mode
    /// a value-only comparison of a single round poly would miss.
    #[test]
    fn sumcheck2_resident_model_matches_prove_ext() {
        let mut rng = test_rng();
        for n_vars in [1usize, 2, 5, 10, 13] {
            let len = 1usize << n_vars;
            let (f, g) = (rand_ext(len, &mut rng), rand_ext(len, &mut rng));
            let mut t_model = crate::transcript::Transcript::new(b"sc2-model-gate");
            let mut t_host = crate::transcript::Transcript::new(b"sc2-model-gate");
            let (cs_m, rps_m, pt_m, ff_m, gf_m) = sumcheck2_resident_model(&f, &g, &mut t_model);
            let (cs_h, proof_h, pt_h, ff_h, gf_h) =
                crate::sumcheck_ext::prove_ext(&f, &g, &mut t_host);
            assert_eq!(cs_m, cs_h, "claimed sum (n_vars={n_vars})");
            assert_eq!(rps_m, proof_h.round_polys, "round polys (n_vars={n_vars})");
            assert_eq!(pt_m, pt_h, "sum-check point (n_vars={n_vars})");
            assert_eq!((ff_m, gf_m), (ff_h, gf_h), "finals (n_vars={n_vars})");
            // The claimed sum really is Σ_x f·g (independent of both provers).
            let brute = (0..len).fold(Ext::zero(), |a, i| a + f[i] * g[i]);
            assert_eq!(cs_m, brute, "claimed sum != Σ f·g (n_vars={n_vars})");
        }
    }

    /// GATE (degree-2 sum-check, VERIFIER): the model's proof is accepted by the
    /// production [`crate::sumcheck_ext::verify_ext`] on a transcript that saw the
    /// same prefix, and the reduced claim equals `f(r)·g(r)` — the device path's
    /// actual obligation, checked without touching `prove_ext`.
    #[test]
    fn sumcheck2_resident_model_proof_verifies() {
        let mut rng = test_rng();
        for n_vars in [1usize, 3, 7] {
            let len = 1usize << n_vars;
            let (f, g) = (rand_ext(len, &mut rng), rand_ext(len, &mut rng));
            let mut tp = crate::transcript::Transcript::new(b"sc2-verify-gate");
            let (claimed, rps, point, ff, gf) = sumcheck2_resident_model(&f, &g, &mut tp);
            let proof = crate::sumcheck_ext::SumcheckExtProof { round_polys: rps };
            let mut tv = crate::transcript::Transcript::new(b"sc2-verify-gate");
            let (vpoint, expected) =
                crate::sumcheck_ext::verify_ext(claimed, n_vars, &proof, &mut tv)
                    .expect("verify_ext must accept the resident-model proof");
            assert_eq!(vpoint, point, "verifier point (n_vars={n_vars})");
            assert_eq!(expected, ff * gf, "reduced claim != f(r)·g(r) (n_vars={n_vars})");
        }
    }

    /// FINDING (arity-0 divergence, pinned): at `n_vars = 0` (a single-element
    /// operand — `prove_ext`'s documented "weight-gradient matmul contracting over
    /// a single row, S=1" case) the DEVICE driver and the HOST prover disagree.
    ///
    /// `sc_run_from_ctx` initialises `claimed_sum = 0` and runs `n` rounds; with
    /// `n = 0` it never enters the loop, so it returns 0. `prove_ext` special-cases
    /// arity 0 and returns `f[0]·g[0]`. The finals agree; only the CLAIM differs,
    /// which is a completeness break (the verifier's reduced claim `f(r)·g(r)` no
    /// longer matches the claimed sum), not a soundness hole.
    ///
    /// It is unreachable through `prove_ext_accel` / `stark_{attn,mlp}_ext`, which
    /// gate the GPU dispatch at `len ≥ 2^13`, but `GpuPipeline::sumcheck_resident`
    /// dispatches to `sumcheck_resident_dev` with NO length floor. This test pins
    /// today's behaviour so a future fix is a deliberate, visible change.
    #[test]
    fn sumcheck2_resident_model_zero_var_diverges_from_prove_ext() {
        let mut rng = test_rng();
        let (f, g) = (rand_ext(1, &mut rng), rand_ext(1, &mut rng));
        let mut t_model = crate::transcript::Transcript::new(b"sc2-zero-var");
        let mut t_host = crate::transcript::Transcript::new(b"sc2-zero-var");
        let (cs_m, rps_m, pt_m, ff_m, gf_m) = sumcheck2_resident_model(&f, &g, &mut t_model);
        let (cs_h, proof_h, pt_h, ff_h, gf_h) = crate::sumcheck_ext::prove_ext(&f, &g, &mut t_host);
        // Everything but the claimed sum agrees.
        assert!(rps_m.is_empty() && proof_h.round_polys.is_empty(), "no rounds at n_vars=0");
        assert!(pt_m.is_empty() && pt_h.is_empty(), "empty point at n_vars=0");
        assert_eq!((ff_m, gf_m), (ff_h, gf_h), "finals agree at n_vars=0");
        // …and the claimed sum does not: device 0 vs host f[0]·g[0].
        assert_eq!(cs_m, Ext::zero(), "device driver returns a ZERO claim at n_vars=0");
        assert_eq!(cs_h, f[0] * g[0], "host prove_ext returns f[0]·g[0] at n_vars=0");
        assert_ne!(cs_m, cs_h, "the arity-0 divergence is real (regenerate this gate if fixed)");
    }

    /// GATE (α-batched round poly): the batched device model equals an INDEPENDENT
    /// `Σ_h powers[h]·round_poly(f_h, g_h)` computed per instance from the
    /// multilinear-at-{0,1,2} definition. Pins the distributivity the kernel relies
    /// on (it weights each per-BLOCK partial, not each per-instance round poly),
    /// the `h·SC_CAP_BLOCKS + b` partial stride, and the flat `(idx/nblocks,
    /// idx%nblocks)` decomposition of the weighted reduce.
    ///
    /// Covers m = 1 (degenerate batch), odd/even m, an m·blocks product larger than
    /// one reducer block's 256 lanes (so the reducer's own grid-stride runs), and a
    /// `half` spanning several blocks per instance.
    #[test]
    fn sumcheck2_batched_round_poly_model_matches_ref() {
        let mut rng = test_rng();
        for &(m, half) in &[(1usize, 8usize), (3, 4), (5, 257), (8, 1), (300, 300), (2, 1024)] {
            let len = 2 * half;
            let fs: Vec<Vec<Ext>> = (0..m).map(|_| rand_ext(len, &mut rng)).collect();
            let gs: Vec<Vec<Ext>> = (0..m).map(|_| rand_ext(len, &mut rng)).collect();
            let powers = rand_ext(m, &mut rng);
            let fr: Vec<&[Ext]> = fs.iter().map(|v| v.as_slice()).collect();
            let gr: Vec<&[Ext]> = gs.iter().map(|v| v.as_slice()).collect();
            let got = sumcheck2_batched_round_poly_model(&fr, &gr, &powers);
            let xs = [0u64, 1, 2].map(Ext::from);
            let mut want = [Ext::zero(); 3];
            for h in 0..m {
                for k in 0..half {
                    for (i, &x) in xs.iter().enumerate() {
                        let fx = fs[h][2 * k] + x * (fs[h][2 * k + 1] - fs[h][2 * k]);
                        let gx = gs[h][2 * k] + x * (gs[h][2 * k + 1] - gs[h][2 * k]);
                        want[i] += powers[h] * (fx * gx);
                    }
                }
            }
            assert_eq!(got, want, "α-batched round poly != Σ_h α^h·rp_h (m={m}, half={half})");
        }
    }

    /// GATE (α-batched fold, SLOT LAYOUT): the one-launch batched fold equals a
    /// per-instance [`sumcheck2_fold_model`] applied at each slot base, and writes
    /// ONLY the `half` active entries of each `slot`-wide instance. This is the
    /// invariant a flattened batched kernel breaks: if the base were `h·half`
    /// instead of `h·slot`, round 0 would still pass and every later round would
    /// silently read a neighbouring instance.
    #[test]
    fn sumcheck2_batched_fold_model_respects_slot_layout() {
        let mut rng = test_rng();
        let (m, slot) = (4usize, 16usize);
        let src = rand_ext(m * slot, &mut rng);
        let r = Ext::rand(&mut rng);
        let mut half = slot / 2;
        let mut cur = src.clone();
        // Reference: fold each instance's own prefix independently, round by round.
        let mut refs: Vec<Vec<Ext>> =
            (0..m).map(|h| src[h * slot..(h + 1) * slot].to_vec()).collect();
        while half >= 1 {
            let dst = sumcheck2_batched_fold_model(&cur, m, half, slot, r);
            refs = refs.iter().map(|v| sumcheck2_fold_model(&v[..2 * half], r)).collect();
            for h in 0..m {
                for k in 0..half {
                    assert_eq!(dst[h * slot + k], refs[h][k], "slot layout (h={h}, k={k}, half={half})");
                }
                // Beyond the active prefix nothing is written this round.
                for k in half..slot {
                    assert_eq!(dst[h * slot + k], Ext::zero(), "wrote past the active prefix");
                }
            }
            cur = dst;
            if half == 1 {
                break;
            }
            half /= 2;
        }
        // The terminal scalars are read at the SLOT BASE (bsc_gather_finals).
        for h in 0..m {
            assert_eq!(cur[h * slot], refs[h][0], "gathered final (h={h})");
        }
    }

    /// GATE (α-batched sum-check, THE ANCHOR): the whole batched device driver
    /// reproduces [`crate::sumcheck_ext::prove_batch_instances_ext`] bit-for-bit —
    /// same shared point, same α-combined round polys, same per-instance finals —
    /// when the transcript carries the SAME prefix, i.e. with the per-instance
    /// claimed sums absorbed BEFORE the driver squeezes α (the claims-binding step
    /// the CPU wrapper performs before dispatching to the device).
    #[test]
    fn sumcheck2_batched_resident_model_matches_prove_batch_instances_ext() {
        let mut rng = test_rng();
        for &(m, n) in &[(1usize, 4usize), (3, 6), (8, 5), (5, 1), (2, 10)] {
            let len = 1usize << n;
            let fs: Vec<Vec<Ext>> = (0..m).map(|_| rand_ext(len, &mut rng)).collect();
            let gs: Vec<Vec<Ext>> = (0..m).map(|_| rand_ext(len, &mut rng)).collect();

            let mut t_model = crate::transcript::Transcript::new(b"bsc-model-gate");
            // The CPU wrapper's claims-binding absorb, written out (not called).
            let sums: Vec<Ext> = (0..m)
                .map(|h| (0..len).fold(Ext::zero(), |a, i| a + fs[h][i] * gs[h][i]))
                .collect();
            for v in &sums {
                t_model.absorb_field_elements(&crate::goldilocks::ext_coords(&v));
            }
            let (pt_m, rps_m, ff_m, gf_m) =
                sumcheck2_batched_resident_model(&fs, &gs, &mut t_model);

            let mut t_host = crate::transcript::Transcript::new(b"bsc-model-gate");
            let (pt_h, proof_h) =
                crate::sumcheck_ext::prove_batch_instances_ext(&fs, &gs, &mut t_host);

            assert_eq!(pt_m, pt_h, "shared point (m={m}, n={n})");
            assert_eq!(rps_m, proof_h.round_polys, "α-combined round polys (m={m}, n={n})");
            assert_eq!(ff_m, proof_h.f_finals, "f finals (m={m}, n={n})");
            assert_eq!(gf_m, proof_h.g_finals, "g finals (m={m}, n={n})");

            // …and the proof the device driver produced verifies under the
            // production batch verifier, on a transcript with the same prefix.
            let proof = crate::sumcheck_ext::BatchInstancesExtProof {
                round_polys: rps_m,
                f_finals: ff_m,
                g_finals: gf_m,
            };
            let mut tv = crate::transcript::Transcript::new(b"bsc-model-gate");
            let (pt_v, ..) =
                crate::sumcheck_ext::verify_batch_instances_ext(&sums, n, &mut tv, &proof)
                    .expect("verify_batch_instances_ext must accept the device-driver proof");
            assert_eq!(pt_v, pt_m, "verifier point (m={m}, n={n})");
        }
    }

    /// GATE (fused resident seam, claims-binding FIXED): the FULL
    /// `gpu_ntt::restrict2_batched_prove_ext_gpu` transcript behaviour — modelled
    /// by [`restrict2_batched_driver_model`], i.e. absorb the per-instance claimed
    /// sums, THEN squeeze α, then run the device core — reproduces
    /// [`crate::sumcheck_ext::prove_batch_instances_ext`] bit-for-bit from a bare
    /// transcript, with NO caller-side prefix. That is the property the seam
    /// needs: it is invoked directly by
    /// `stark::attn::ext::prove_matmul_virtual_batch_ext` INSTEAD of the CPU
    /// `prove_batch_instances_ext`, so it must own the claims-binding absorb
    /// itself. The driver receives the sums as an argument (its operands are
    /// device-resident); here they are the honest values, which is exactly the
    /// incoming C-claim values in production.
    #[test]
    fn restrict2_batched_driver_model_matches_prove_batch_instances_ext() {
        let mut rng = test_rng();
        for &(m, n) in &[(1usize, 4usize), (3, 6), (8, 5), (5, 1), (2, 10)] {
            let len = 1usize << n;
            let fs: Vec<Vec<Ext>> = (0..m).map(|_| rand_ext(len, &mut rng)).collect();
            let gs: Vec<Vec<Ext>> = (0..m).map(|_| rand_ext(len, &mut rng)).collect();
            let sums: Vec<Ext> = (0..m)
                .map(|h| (0..len).fold(Ext::zero(), |a, i| a + fs[h][i] * gs[h][i]))
                .collect();

            // Both paths start from the SAME bare transcript — no prefix absorb.
            let mut t_drv = crate::transcript::Transcript::new(b"restrict2-driver-gate");
            let (pt_d, rps_d, ff_d, gf_d) =
                restrict2_batched_driver_model(&fs, &gs, &sums, &mut t_drv);

            let mut t_host = crate::transcript::Transcript::new(b"restrict2-driver-gate");
            let (pt_h, proof_h) =
                crate::sumcheck_ext::prove_batch_instances_ext(&fs, &gs, &mut t_host);

            assert_eq!(pt_d, pt_h, "shared point (m={m}, n={n})");
            assert_eq!(rps_d, proof_h.round_polys, "α-combined round polys (m={m}, n={n})");
            assert_eq!(ff_d, proof_h.f_finals, "f finals (m={m}, n={n})");
            assert_eq!(gf_d, proof_h.g_finals, "g finals (m={m}, n={n})");

            // …and the production verifier ACCEPTS it from the same bare transcript.
            let proof = crate::sumcheck_ext::BatchInstancesExtProof {
                round_polys: rps_d,
                f_finals: ff_d,
                g_finals: gf_d,
            };
            let mut tv = crate::transcript::Transcript::new(b"restrict2-driver-gate");
            let (pt_v, ..) = crate::sumcheck_ext::verify_batch_instances_ext(&sums, n, &mut tv, &proof)
                .expect("verify_batch_instances_ext must accept the fixed fused-seam proof");
            assert_eq!(pt_v, pt_d, "verifier point (m={m}, n={n})");
        }
    }

    /// GATE (the SECOND wrapper, found broken ON THE BOX): the same property for
    /// `gpu_ntt::prove_batch_instances_ext_gpu` — modelled by
    /// [`batch_instances_gpu_driver_model`], which RECOMPUTES the claimed sums
    /// (its operands are host-side) rather than taking them as an argument.
    ///
    /// This one is not hypothetical. The batch-RLC Fiat–Shamir fix swept the CPU
    /// prover and the fused restrict seam but MISSED this driver, and
    /// `sumcheck_ext.rs:273` dispatches to it as a drop-in — so with the absorb
    /// missing, prover and verifier disagreed on transcript order and every proof
    /// this path produced was rejected. Nothing in the default build could see it:
    /// the driver is cuda-gated. It surfaced only when the full suite was run on a
    /// GPU box with `ZKML_GPU_RESIDENT=1`. This model makes the ordering visible to
    /// every local build.
    #[test]
    fn batch_instances_gpu_driver_model_matches_prove_batch_instances_ext() {
        let mut rng = test_rng();
        for &(m, n) in &[(1usize, 4usize), (3, 6), (8, 5), (5, 1), (2, 10)] {
            let len = 1usize << n;
            let fs: Vec<Vec<Ext>> = (0..m).map(|_| rand_ext(len, &mut rng)).collect();
            let gs: Vec<Vec<Ext>> = (0..m).map(|_| rand_ext(len, &mut rng)).collect();
            let sums: Vec<Ext> = (0..m)
                .map(|h| (0..len).fold(Ext::zero(), |a, i| a + fs[h][i] * gs[h][i]))
                .collect();

            let mut t_drv = crate::transcript::Transcript::new(b"batch-instances-gpu-gate");
            let (pt_d, rps_d, ff_d, gf_d) = batch_instances_gpu_driver_model(&fs, &gs, &mut t_drv);

            let mut t_host = crate::transcript::Transcript::new(b"batch-instances-gpu-gate");
            let (pt_h, proof_h) =
                crate::sumcheck_ext::prove_batch_instances_ext(&fs, &gs, &mut t_host);

            assert_eq!(pt_d, pt_h, "shared point (m={m}, n={n})");
            assert_eq!(rps_d, proof_h.round_polys, "α-combined round polys (m={m}, n={n})");
            assert_eq!(ff_d, proof_h.f_finals, "f finals (m={m}, n={n})");
            assert_eq!(gf_d, proof_h.g_finals, "g finals (m={m}, n={n})");

            let proof = crate::sumcheck_ext::BatchInstancesExtProof {
                round_polys: rps_d,
                f_finals: ff_d,
                g_finals: gf_d,
            };
            let mut tv = crate::transcript::Transcript::new(b"batch-instances-gpu-gate");
            let (pt_v, ..) = crate::sumcheck_ext::verify_batch_instances_ext(&sums, n, &mut tv, &proof)
                .expect("verify_batch_instances_ext must accept the fixed driver's proof");
            assert_eq!(pt_v, pt_d, "verifier point (m={m}, n={n})");
        }
    }

    /// FINDING (claims-binding divergence, pinned as a REGRESSION test): the
    /// batched device driver CORE squeezes α as its first transcript action.
    /// `prove_batch_instances_ext` absorbs the per-instance claimed sums FIRST — a
    /// deliberate soundness fix ("BIND THE CLAIMS BEFORE THE RLC CHALLENGE"),
    /// mirrored by `verify_batch_instances_ext`. Any caller that reaches the device
    /// core WITHOUT performing that absorb draws a different α and produces a proof
    /// the production verifier REJECTS.
    ///
    /// Both in-tree drivers now absorb first — `prove_batch_instances_ext` before
    /// dispatching to `prove_batch_instances_ext_gpu`, and
    /// `gpu_ntt::restrict2_batched_prove_ext_gpu` in-driver from its `claimed_sums`
    /// argument (it never materialises the operands on the host, so it cannot
    /// recompute them). This test keeps the consequence of dropping that absorb
    /// demonstrated on a GPU-free machine.
    #[test]
    fn batched_device_driver_without_claims_absorb_is_rejected() {
        let mut rng = test_rng();
        let (m, n) = (3usize, 4usize);
        let len = 1usize << n;
        let fs: Vec<Vec<Ext>> = (0..m).map(|_| rand_ext(len, &mut rng)).collect();
        let gs: Vec<Vec<Ext>> = (0..m).map(|_| rand_ext(len, &mut rng)).collect();
        let sums: Vec<Ext> = (0..m)
            .map(|h| (0..len).fold(Ext::zero(), |a, i| a + fs[h][i] * gs[h][i]))
            .collect();

        // The device CORE with the claims-binding absorb SKIPPED: α straight away.
        let mut t = crate::transcript::Transcript::new(b"bsc-no-claims-absorb");
        let (pt_d, rps_d, ff_d, gf_d) = sumcheck2_batched_resident_model(&fs, &gs, &mut t);

        // The CPU prover on the same starting transcript disagrees from round 0.
        let mut t_cpu = crate::transcript::Transcript::new(b"bsc-no-claims-absorb");
        let (pt_c, proof_c) = crate::sumcheck_ext::prove_batch_instances_ext(&fs, &gs, &mut t_cpu);
        assert_ne!(pt_d, pt_c, "α binding difference must change the point");
        assert_ne!(rps_d, proof_c.round_polys, "α binding difference must change the round polys");

        // …and the production verifier rejects the un-bound proof outright.
        let proof = crate::sumcheck_ext::BatchInstancesExtProof {
            round_polys: rps_d,
            f_finals: ff_d,
            g_finals: gf_d,
        };
        let mut tv = crate::transcript::Transcript::new(b"bsc-no-claims-absorb");
        assert!(
            crate::sumcheck_ext::verify_batch_instances_ext(&sums, n, &mut tv, &proof).is_none(),
            "a device-driver proof drawn without the claims-binding absorb must be REJECTED"
        );
    }

    /// The source text of `gpu_ntt.rs`. That module is cfg'd out of the default
    /// build, so nothing inside it — including which model its hardware gates
    /// compare against — is reachable at runtime here. `include_str!` reads the
    /// file regardless of cfg, which is the only way to hold a cuda-gated test
    /// honest from a GPU-free machine. Same technique as `resident::reduce`'s
    /// no-transpose gates.
    const GPU_NTT_SRC: &str = include_str!("gpu_ntt.rs");

    /// GATE (the failure OBSERVED ON THE BOX, explained and pinned GPU-free):
    /// `gl2_sumcheck2_hw_tests::prove_batch_instances_ext_gpu_matches_model` runs
    /// the real `prove_batch_instances_ext_gpu` — a WRAPPER that absorbs the
    /// claimed sums before α — and must therefore compare it against the WRAPPER
    /// model [`batch_instances_gpu_driver_model`]. It was comparing against the
    /// CORE model [`sumcheck2_batched_resident_model`], which squeezes α as its
    /// first transcript action by documented contract, and failed on hardware with
    ///
    /// ```text
    ///   assertion `left == right` failed: GPU point != model (m=1, n=4)
    /// ```
    ///
    /// This test reproduces the mechanism at those exact dimensions — the two
    /// models diverge from the very first squeeze, so the POINT differs while the
    /// device arithmetic is irrelevant — and pins the gate's model choice in the
    /// source so the wrong one cannot be restored. The divergence is NOT specific
    /// to m=1: it holds for every (m, n), and m=1 is simply the first tuple the
    /// hardware loop reaches.
    #[test]
    fn hw_batched_gate_compares_against_the_wrapper_model() {
        // (i) the mechanism: wrapper vs core diverge at the point, at m=1, n=4.
        let mut rng = test_rng();
        for &(m, n) in &[(1usize, 4usize), (3, 6), (8, 5), (5, 1)] {
            let len = 1usize << n;
            let fs: Vec<Vec<Ext>> = (0..m).map(|_| rand_ext(len, &mut rng)).collect();
            let gs: Vec<Vec<Ext>> = (0..m).map(|_| rand_ext(len, &mut rng)).collect();
            let mut t_wrap = crate::transcript::Transcript::new(b"bsc-hw-gate");
            let (pt_wrap, ..) = batch_instances_gpu_driver_model(&fs, &gs, &mut t_wrap);
            let mut t_core = crate::transcript::Transcript::new(b"bsc-hw-gate");
            let (pt_core, ..) = sumcheck2_batched_resident_model(&fs, &gs, &mut t_core);
            assert_ne!(
                pt_wrap, pt_core,
                "wrapper and core models must differ by the 2m-limb claims absorb (m={m}, n={n})"
            );
        }

        // (ii) the gate's model choice, pinned in the source of the cuda-gated test.
        let start = GPU_NTT_SRC
            .find("fn prove_batch_instances_ext_gpu_matches_model(")
            .expect("the hardware batched gate must exist in gpu_ntt.rs");
        let body = &GPU_NTT_SRC[start..];
        let body = &body[..body.find("\n    }").map(|i| i + 6).unwrap_or(body.len())];
        assert!(
            body.contains("batch_instances_gpu_driver_model(&fs, &gs, &mut t_m)"),
            "the hardware gate must compare prove_batch_instances_ext_gpu against the WRAPPER \
             model batch_instances_gpu_driver_model"
        );
        assert!(
            !body.contains("sumcheck2_batched_resident_model(&fs, &gs, &mut t_m)"),
            "the hardware gate compares the WRAPPER driver against the CORE model \
             sumcheck2_batched_resident_model, which squeezes α without the claims-binding \
             absorb. The two transcripts diverge at the first squeeze for EVERY (m, n) — this \
             is the box failure `GPU point != model (m=1, n=4)`, and it indicts the test, not \
             the kernel."
        );
    }

    /// GATE (degree-2, GOLDEN VECTOR): pins cuda/gl2_sumcheck.cu ITSELF, not just
    /// the Rust model of it. The numbers below were emitted by the REAL
    /// `sc_round_kernel` + `sc_reduce_partials` + `sc_fold_kernel` — the .cu
    /// compiled from source and run under a thread-accurate CPU emulation of the
    /// launch (256 real threads, a real `__syncthreads` barrier, kernel bodies
    /// extracted verbatim, only the `<<<>>>` launch syntax replaced) — so they are
    /// the output of goldilocks.cuh's `gl2_mul`/`gl2_add`/`gl2_sub`, not of a Rust
    /// re-derivation. Same technique as `eq_weights_ext_kernel_golden_vector` and
    /// `sumcheck3_kernel_golden_vector` (whose fold vector this run reproduced
    /// byte-for-byte, which is how the emulation itself was validated).
    ///
    /// The second case is deliberately MULTI-BLOCK (`half = 600` → 3 blocks): it is
    /// the only golden here that exercises `sc_reduce_partials` with `nblocks > 1`,
    /// i.e. the per-block partial layout (`6·blockIdx.x`) and the second-stage fold.
    // Golden limbs of a GF(p^2) kernel run.
    #[cfg(not(feature = "field_k3"))]
    #[test]
    fn sumcheck2_kernel_golden_vector() {
        let mk = |a: u64, b: u64| Ext::new(Goldilocks::from(a), Goldilocks::from(b));
        let flat = |v: &[Ext]| -> Vec<u64> {
            v.iter().flat_map(|e| [to_u64(e.c0), to_u64(e.c1)]).collect()
        };

        // --- sc_round_kernel + sc_reduce_partials, 1 block × 256 threads, half = 8.
        const LEN: u64 = 16;
        let f: Vec<Ext> = (0..LEN).map(|i| mk(i + 1, i + 2)).collect();
        let g: Vec<Ext> = (0..LEN).map(|i| mk(2 * i + 3, i + 5)).collect();
        let from_kernel_round: [u64; 6] = [8648, 2496, 10160, 2960, 11816, 3472];
        assert_eq!(
            flat(&sumcheck2_round_poly_model(&f, &g)),
            from_kernel_round,
            "cuda/gl2_sumcheck.cu round poly != sumcheck2_round_poly_model"
        );
        // …and the same three numbers from the production host prover, which is the
        // statement that matters: the KERNEL agrees with `prove_ext`'s round 0
        // (whose sum over X=0,1 is the claimed sum the verifier is handed).
        let mut t = crate::transcript::Transcript::new(b"sc2-golden");
        let (_, proof, ..) = crate::sumcheck_ext::prove_ext(&f, &g, &mut t);
        assert_eq!(
            flat(&proof.round_polys[0]),
            from_kernel_round,
            "cuda/gl2_sumcheck.cu round poly != sumcheck_ext::prove_ext round 0"
        );

        // --- sc_fold_kernel on f with r = 5 + 9·X (X² = 7).
        let r = mk(5, 9);
        let from_kernel_fold: [u64; 16] = [69, 16, 71, 18, 73, 20, 75, 22, 77, 24, 79, 26, 81, 28, 83, 30];
        assert_eq!(
            flat(&sumcheck2_fold_model(&f, r)),
            from_kernel_fold,
            "cuda/gl2_sumcheck.cu fold != sumcheck2_fold_model (GF(p²) mul convention)"
        );

        // --- MULTI-BLOCK: half = 600 → 3 blocks, so sc_reduce_partials folds three
        // per-block partials (and each block grid-strides its 256-wide slice).
        let n2 = 1200usize;
        let f2: Vec<Ext> =
            (0..n2 as u64).map(|i| mk(i * i + 7 * i + 1, 3 * i + 2)).collect();
        let g2: Vec<Ext> = (0..n2 as u64).map(|i| mk(5 * i + 11, i * i + 13)).collect();
        let from_kernel_multiblock: [u64; 6] = [
            6734119246800,
            249613088351880,
            6756598543800,
            250654221735480,
            6779115291600,
            251697666328280,
        ];
        assert_eq!(
            flat(&sumcheck2_round_poly_model(&f2, &g2)),
            from_kernel_multiblock,
            "cuda/gl2_sumcheck.cu multi-block round poly != sumcheck2_round_poly_model"
        );
    }

    /// GATE (α-batched, GOLDEN VECTOR): pins the `zkml_gl2_bsc_*` kernels of
    /// cuda/gl2_sumcheck.cu the same way — `bsc_round_kernel` under a 2-D grid
    /// (grid.y = instance), `bsc_reduce_partials` with its per-instance α weights,
    /// `bsc_fold_kernel`'s one-launch slot-based fold, and `bsc_gather_finals`.
    /// m = 3 instances, slot = 8, half = 4, arbitrary (not-α-ladder) weights, which
    /// is fine because the kernel only ever multiplies by whatever `powers` holds.
    // Golden limbs of a GF(p^2) kernel run.
    #[cfg(not(feature = "field_k3"))]
    #[test]
    fn sumcheck2_batched_kernel_golden_vector() {
        let mk = |a: u64, b: u64| Ext::new(Goldilocks::from(a), Goldilocks::from(b));
        let flat = |v: &[Ext]| -> Vec<u64> {
            v.iter().flat_map(|e| [to_u64(e.c0), to_u64(e.c1)]).collect()
        };
        let (m, slot, half) = (3usize, 8usize, 4usize);
        let fs: Vec<Vec<Ext>> = (0..m)
            .map(|h| (0..slot).map(|i| mk((10 * h + i + 1) as u64, (i + 2) as u64)).collect())
            .collect();
        let gs: Vec<Vec<Ext>> = (0..m)
            .map(|h| (0..slot).map(|i| mk((2 * i + 3) as u64, (h + 5) as u64)).collect())
            .collect();
        let powers = [mk(1, 0), mk(3, 5), mk(11, 13)];

        // bsc_round_kernel<<<(1, 3), 256>>> + bsc_reduce_partials<<<1, 256>>>.
        let fr: Vec<&[Ext]> = fs.iter().map(|v| v.as_slice()).collect();
        let gr: Vec<&[Ext]> = gs.iter().map(|v| v.as_slice()).collect();
        let from_kernel_round: [u64; 6] = [126392, 43192, 146304, 52088, 168472, 61512];
        assert_eq!(
            flat(&sumcheck2_batched_round_poly_model(&fr, &gr, &powers)),
            from_kernel_round,
            "cuda/gl2_sumcheck.cu bsc round poly != sumcheck2_batched_round_poly_model"
        );

        // bsc_fold_kernel: ONE launch over m·half, r = 5 + 9·X, slot-based bases.
        let r = mk(5, 9);
        let f_all: Vec<Ext> = fs.concat();
        let g_all: Vec<Ext> = gs.concat();
        let fd = sumcheck2_batched_fold_model(&f_all, m, half, slot, r);
        let gd = sumcheck2_batched_fold_model(&g_all, m, half, slot, r);
        let pack = |d: &[Ext]| -> Vec<u64> {
            (0..m)
                .flat_map(|h| (0..half).flat_map(move |k| [h * slot + k]))
                .flat_map(|i| [to_u64(d[i].c0), to_u64(d[i].c1)])
                .collect()
        };
        let from_kernel_fold_f: [u64; 24] = [
            69, 16, 71, 18, 73, 20, 75, 22, 79, 16, 81, 18, 83, 20, 85, 22, 89, 16, 91, 18, 93, 20, 95, 22,
        ];
        let from_kernel_fold_g: [u64; 24] = [
            13, 23, 17, 23, 21, 23, 25, 23, 13, 24, 17, 24, 21, 24, 25, 24, 13, 25, 17, 25, 21, 25, 25, 25,
        ];
        assert_eq!(pack(&fd), from_kernel_fold_f, "cuda/gl2_sumcheck.cu bsc fold (f) != model");
        assert_eq!(pack(&gd), from_kernel_fold_g, "cuda/gl2_sumcheck.cu bsc fold (g) != model");

        // bsc_gather_finals on the UNFOLDED buffers: out[h] = buf[h·slot].
        let from_kernel_gather_f: [u64; 6] = [1, 2, 11, 2, 21, 2];
        let from_kernel_gather_g: [u64; 6] = [3, 5, 3, 6, 3, 7];
        let gather = |d: &[Ext]| -> Vec<u64> {
            (0..m).flat_map(|h| [to_u64(d[h * slot].c0), to_u64(d[h * slot].c1)]).collect()
        };
        assert_eq!(gather(&f_all), from_kernel_gather_f, "cuda/gl2_sumcheck.cu bsc gather (f)");
        assert_eq!(gather(&g_all), from_kernel_gather_g, "cuda/gl2_sumcheck.cu bsc gather (g)");
    }
}

#[cfg(test)]
mod gl2_restrict_tests {
    use super::*;
    use ark_ff::UniformRand;
    use ark_std::test_rng;

    fn rand_ext(n: usize, rng: &mut impl ark_std::rand::Rng) -> Vec<Ext> {
        (0..n).map(|_| Ext::rand(rng)).collect()
    }
    fn rand_base(n: usize, rng: &mut impl ark_std::rand::Rng) -> Vec<Goldilocks> {
        (0..n).map(|_| Goldilocks::rand(rng)).collect()
    }

    /// GATE (restrict, THE ANCHOR): the launcher model — BOTH orientations, i.e.
    /// both of the two completely different kernels — equals
    /// [`crate::sumcheck_ext::restrict_base_by_ext`] bit-for-bit. That host
    /// function is the oracle every GPU restrict path claims to be bit-exact with
    /// (`restrict_gl2`, `GpuMatrix::restrict`, `zkml_gl2_restrict_dev2`, both
    /// batched entries), so this is the pre-hardware form of that claim.
    ///
    /// Shapes cover: `1×1` (degenerate, one thread, one tile), a single row, a
    /// single column, non-power-of-two extents, `cols` past one x-block (300 > 256,
    /// so the column dimension spans two blocks in the row path and forces the
    /// strided shared-memory reduce in the column path), and `rows` past one block.
    #[test]
    fn gl2_restrict_model_matches_restrict_base_by_ext() {
        let mut rng = test_rng();
        let shapes = [
            (1usize, 1usize),
            (1, 7),
            (7, 1),
            (2, 3),
            (5, 3),
            (16, 16),
            (3, 300),
            (300, 3),
            (300, 300),
            (1, 1024),
            (1024, 1),
        ];
        for &(rows, cols) in &shapes {
            let m = rand_base(rows * cols, &mut rng);
            for collapse_rows in [true, false] {
                let eq = rand_ext(if collapse_rows { rows } else { cols }, &mut rng);
                let got = gl2_restrict_model(&m, &eq, rows, cols, collapse_rows);
                let want = crate::sumcheck_ext::restrict_base_by_ext(&m, &eq, rows, cols, collapse_rows);
                assert_eq!(
                    got.len(),
                    if collapse_rows { cols } else { rows },
                    "restrict output length ({rows}x{cols}, collapse_rows={collapse_rows})"
                );
                assert_eq!(
                    got, want,
                    "restrict model != restrict_base_by_ext ({rows}x{cols}, collapse_rows={collapse_rows})"
                );
            }
        }
    }

    /// GATE (restrict, TILE DECOMPOSITION): `pick_row_tiles` = `clamp(ceil(262144 /
    /// cols), 1, rows)`, and — the part that matters — the resulting
    /// `rows_per_tile = ceil(rows/n_tiles)` can OVER-COVER, leaving trailing tiles
    /// whose row range is empty. The kernel handles those by writing a zero partial
    /// (its `for r = r0; r < r1` clamps `r1` to `rows` and simply does not run), so
    /// the fold must still count them.
    ///
    /// The value must be INDEPENDENT of the tile count, so the model is checked at
    /// every tile count from 1 to `rows` — including the ones that produce empty
    /// trailing tiles — against the same host oracle.
    #[test]
    fn restrict_row_tiles_decomposition_is_value_invariant() {
        let mut rng = test_rng();
        // The launcher's own choice, at shapes where it is genuinely interesting.
        assert_eq!(restrict_pick_row_tiles_model(5, 3), 5, "tiny cols → tile count capped by rows");
        assert_eq!(restrict_pick_row_tiles_model(3, 300), 3, "capped by rows");
        assert_eq!(restrict_pick_row_tiles_model(4, 87382), 3, "ceil(262144/87382) = 3 < rows");
        assert_eq!(restrict_pick_row_tiles_model(9, 300000), 1, "cols past 256K → a single tile");
        assert_eq!(restrict_pick_row_tiles_model(1_000_000, 1024), 256, "256 tiles of 3907 rows");
        // rows=4 / n_tiles=3 → rows_per_tile=2 → tiles [0,2) [2,4) [4,4): EMPTY last.
        assert_eq!(4usize.div_ceil(3), 2, "the over-covering rows_per_tile");

        let (rows, cols) = (7usize, 5usize);
        let m = rand_base(rows * cols, &mut rng);
        let eq = rand_ext(rows, &mut rng);
        let want = crate::sumcheck_ext::restrict_base_by_ext(&m, &eq, rows, cols, true);
        for n_tiles in 1..=rows {
            let got = restrict_rows_tiled_model(&m, &eq, rows, cols, n_tiles);
            assert_eq!(got, want, "tiled restrict depends on the tile count (n_tiles={n_tiles})");
        }

        // The launcher REALLY produces an empty trailing tile at rows=4,
        // cols=87382 — exercise that shape end-to-end through the launcher model.
        let (rows, cols) = (4usize, 87382usize);
        assert_eq!(restrict_pick_row_tiles_model(rows, cols), 3);
        let m = rand_base(rows * cols, &mut rng);
        let eq = rand_ext(rows, &mut rng);
        let got = gl2_restrict_model(&m, &eq, rows, cols, true);
        let want = crate::sumcheck_ext::restrict_base_by_ext(&m, &eq, rows, cols, true);
        assert_eq!(got, want, "empty trailing tile changed the result");
    }

    /// GATE (restrict, SCALE-BY-BASE): the device multiplies with
    /// `gl2_scale_base(e, s) = (e.c0·s, e.c1·s)` — two BASE muls — where the host
    /// writes the full GF(p²) product `eq * lift(s)`. Those must be the same
    /// element; if the extension's non-residue ever entered a scale-by-base they
    /// would not be. Checked directly, independent of any matrix indexing.
    #[test]
    fn gl2_scale_base_equals_full_mul_by_a_lifted_base() {
        let mut rng = test_rng();
        for _ in 0..64 {
            let e = Ext::rand(&mut rng);
            let s = Goldilocks::rand(&mut rng);
            let device = ark_ff::Field::mul_by_base_prime_field(&e, &s);
            let host = e * crate::goldilocks::lift(s);
            assert_eq!(device, host, "gl2_scale_base != full GF(p²) mul by a lifted base");
        }
    }

    /// GATE (restrict, GOLDEN VECTOR): pins cuda/gl2_restrict.cu ITSELF. The
    /// numbers below were emitted by the REAL `restrict_rows_tiled_kernel` +
    /// `reduce_row_tiles` and `restrict_cols_kernel`, the .cu compiled from source
    /// and run under the same thread-accurate CPU emulation of the launch used for
    /// `sumcheck2_kernel_golden_vector` (256 real threads per block, a real
    /// `__syncthreads` barrier, kernel bodies extracted verbatim).
    ///
    /// Four launches, chosen for what they pin:
    ///   * 5×3 collapse_rows — the launcher's own `pick_row_tiles` (5 tiles);
    ///   * 4×3 collapse_rows at a FORCED `n_tiles = 3` — the EMPTY trailing tile,
    ///     whose zero partial the fold must include (the partial buffer was
    ///     pre-poisoned with 0xDEAD in the emulation and the kernel overwrote it);
    ///   * 3×300 collapse_rows — `cols` spanning two x-blocks, sampled either side
    ///     of the 256 boundary, pinning the global-`c` partial addressing;
    ///   * 3×5 and 2×300 collapse_cols — the one-block-per-row shared-memory tree,
    ///     with and without the `c += 256` stride actually running.
    // Golden limbs of a GF(p^2) kernel run.
    #[cfg(not(feature = "field_k3"))]
    #[test]
    fn gl2_restrict_kernel_golden_vector() {
        let mk = |a: u64, b: u64| Ext::new(Goldilocks::from(a), Goldilocks::from(b));
        let flat = |v: &[Ext]| -> Vec<u64> {
            v.iter().flat_map(|e| [to_u64(e.c0), to_u64(e.c1)]).collect()
        };
        // The emulation's matrix: M[i] = i² + 7i + 1 at row-major index i.
        let mk_m = |rows: usize, cols: usize| -> Vec<Goldilocks> {
            (0..(rows * cols) as u64).map(|i| Goldilocks::from(i * i + 7 * i + 1)).collect()
        };

        // --- collapse_rows, 5×3, launcher tiling (n_tiles = 5, rows_per_tile = 1).
        let (rows, cols) = (5usize, 3usize);
        let eq: Vec<Ext> = (0..rows as u64).map(|r| mk(r + 1, r + 2)).collect();
        assert_eq!(restrict_pick_row_tiles_model(rows, cols), 5);
        let from_kernel: [u64; 6] = [2025, 2510, 2385, 2970, 2775, 3470];
        assert_eq!(
            flat(&gl2_restrict_model(&mk_m(rows, cols), &eq, rows, cols, true)),
            from_kernel,
            "cuda/gl2_restrict.cu restrict_rows_tiled (5×3) != gl2_restrict_model"
        );

        // --- collapse_rows, 4×3, FORCED n_tiles = 3 → tile 2 is EMPTY.
        let (rows, cols) = (4usize, 3usize);
        let eq: Vec<Ext> = (0..rows as u64).map(|r| mk(r + 1, r + 2)).collect();
        let from_kernel: [u64; 6] = [880, 1136, 1080, 1404, 1300, 1700];
        assert_eq!(
            flat(&restrict_rows_tiled_model(&mk_m(rows, cols), &eq, rows, cols, 3)),
            from_kernel,
            "cuda/gl2_restrict.cu restrict_rows_tiled (4×3, empty trailing tile) != model"
        );

        // --- collapse_rows, 3×300: two x-blocks; sampled at c = 0, 1, 255, 256, 299.
        let (rows, cols) = (3usize, 300usize);
        let eq: Vec<Ext> = (0..rows as u64).map(|r| mk(3 * r + 1, 5 * r + 2)).collect();
        assert_eq!(restrict_pick_row_tiles_model(rows, cols), 3);
        let out = gl2_restrict_model(&mk_m(rows, cols), &eq, rows, cols, true);
        let sampled: Vec<u64> =
            [0usize, 1, 255, 256, 299].iter().flat_map(|&c| [to_u64(out[c].c0), to_u64(out[c].c1)]).collect();
        let from_kernel: [u64; 10] = [
            2917812, 5015121, 2928708, 5033889, 6473532, 11161131, 6490548, 11190609, 7244940, 12497895,
        ];
        assert_eq!(
            sampled, from_kernel,
            "cuda/gl2_restrict.cu restrict_rows_tiled (3×300, block boundary) != gl2_restrict_model"
        );

        // --- collapse_cols, 3×5: one block per row, no stride wrap.
        let (rows, cols) = (3usize, 5usize);
        let eq: Vec<Ext> = (0..cols as u64).map(|c| mk(c + 1, c + 2)).collect();
        let from_kernel: [u64; 6] = [425, 530, 1725, 2230, 3775, 4930];
        assert_eq!(
            flat(&gl2_restrict_model(&mk_m(rows, cols), &eq, rows, cols, false)),
            from_kernel,
            "cuda/gl2_restrict.cu restrict_cols (3×5) != gl2_restrict_model"
        );

        // --- collapse_cols, 2×300: the `c += 256` stride and the 256-lane tree.
        let (rows, cols) = (2usize, 300usize);
        let eq: Vec<Ext> = (0..cols as u64).map(|c| mk(3 * c + 1, 5 * c + 2)).collect();
        let from_kernel: [u64; 4] = [6232027400, 10389802100, 34797712400, 58017457100];
        assert_eq!(
            flat(&gl2_restrict_model(&mk_m(rows, cols), &eq, rows, cols, false)),
            from_kernel,
            "cuda/gl2_restrict.cu restrict_cols (2×300, strided block reduce) != gl2_restrict_model"
        );
    }
}

#[cfg(test)]
mod gpu_only_test_census {
    //! THE INVISIBLE TESTS, counted and accounted.
    //!
    //! `cargo test --lib` reports every `#[ignore]` with its reason, so nothing is
    //! *silently skipped* — but tests that are COMPILED OUT do not appear in the
    //! run at all. On the default build 48 of the repo's `#[test]`s are in that
    //! state, and 13 of them read as ordinary unit tests: no `#[ignore]`, no
    //! per-test `cfg`, just a plain `#[test]` inside `gpu_ntt.rs`, whose WHOLE
    //! MODULE is gated at `lib.rs:15`.
    //!
    //! That is the "a cuda-gated test is not a test" hazard as an accounting
    //! problem: a reader scanning `gpu_ntt.rs` sees a dense, high-quality
    //! device-vs-CPU comparison suite and has no signal that none of it runs.
    //!
    //! # Can any of them be RESTORED?
    //!
    //! No. Every one is a comparison of a CUDA kernel's output against a CPU
    //! reference, so it needs a device by construction; there is nothing to
    //! un-gate. What CAN run without a device is the CPU MODEL of each kernel, and
    //! that is exactly what this file (`gpu_ref_models.rs`) is: 32 ungated tests
    //! covering the ext-ops / sum-check / restrict / batched-sum-check family, plus
    //! the ungated models in `resident::mlp::ops`, `resident::attn::ops`, `wide_exp`,
    //! `wide`, `rope`, `resident::spine::reveal` and `ozaki_grad`.
    //!
    //! # The list, with reasons (from the sweep's vacuity table)
    //!
    //! | gpu_ntt.rs test | ungated CPU model? |
    //! |---|---|
    //! | `gl2_restrict_matches_cpu` | YES — `gl2_restrict_model_matches_restrict_base_by_ext` |
    //! | `restrict_base_resident_cached_matches_cpu` | YES — same family |
    //! | `restrict_batched_resident_matches_cpu` | YES — `restrict2_batched_driver_model_matches_prove_batch_instances_ext` |
    //! | `restrict_batched_resident_dev_matches_cpu` | YES — same |
    //! | `eval_base_at_ext_gpu_matches_cpu` | YES — `lift_ext_model_matches_ref` + restrict models |
    //! | `prove_ext_gpu_matches_cpu_bitexact` | YES — `sumcheck2_resident_model_matches_prove_ext` |
    //! | `restrict_then_prove_ext_gpu_matches_cpu` | YES — same |
    //! | `restrict2_batched_prove_ext_gpu_matches_cpu` | YES — `sumcheck2_batched_resident_model_*` |
    //! | `prove_batch_instances_ext_gpu_matches_cpu_bitexact` | YES — `batch_instances_gpu_driver_model_*` |
    //! | `sha256_batched_matches_cpu_bit_exact` | PARTIAL — recorded gap |
    //! | `cast_evals_resident_matches_cpu` | **NO** — `zkml_cast_quantize_host` has no CPU model; format behaviour at the exponent extremes has no laptop gate |
    //! | `ozaki_int8_gemm_matches_cpu` | **NO** — no dedicated model for `zkml_ozaki_int8_gemm_host`/`_batched`/`recombine`; the box gate here once caught a real recombine sign bug |
    //! | `ozaki_backends_byte_equal` | N/A: backend equality (cuBLAS, WMMA, forced fallback) has no CPU model; the reference is a plain i32 GEMM in the test |
    //! | `ozaki_k_bound_guard` | N/A: a refusal test; in range the reference is the exact i64 sum |
    //! | `ozaki_stream_contract` | N/A: stream ordering has no CPU model |
    //! | `ozaki_scrub_reads_zero` | N/A: reads device memory after a scrub; no CPU model |
    //! | `ozaki_scrub_failure_refuses` | N/A: a forced scrub error and the sticky refusal; no CPU model |
    //! | `ozaki_hook_window_excludes_other_threads` | N/A: a test lock around the hook window; no CPU model |
    //! | `ozaki_k_guard_all_paths` | N/A: refusal on the batched, recombine and resident entries; in range the reference is the exact i64 sum |
    //! | `the_pinned_copy_is_the_pageable_copy_position_for_position` | N/A: a bus copy has no CPU model; the reference is the pageable copy |
    //! | `a_failed_pin_takes_the_pageable_copy_before_any_launch` | N/A: same |
    //! | `d2h_into_a_fresh_dest_is_bit_identical` | N/A: a bus copy has no CPU model; the reference is the host buffer |
    //! | `kernel_geom_*` device gates | YES: `ntt_stage_parallel_model_tests` |
    //! | `kernel_geom_device_error_*` | no device needed; lives with its fn |
    //! | `ligero_commit_ignores_a_stale_cuda_error` | N/A: a pending CUDA error has no CPU model; the references are the clean commit and arkworks |
    //! | `ozaki_fixed_refuses_an_operand_above_its_public_digit_count` | N/A: a refusal test; in range the reference is `ozaki_grad`'s host digit model |
    //! | `ozaki_pool_reuse_is_exact_and_zero` | N/A: a reused scratch block read back after the scrub; the reference is the exact i64 sum, no CPU model of the pool |
    //! | `ntt_matches_arkworks_bitexact` | **NO** — `zkml_goldilocks_ntt_host` is the production RS encoder for every Ligero commit. Mitigating and worth stating: the VERIFIER re-encodes with arkworks (`hash_pcs.rs`), so a wrong device NTT fails CLOSED — a liveness bug, not a soundness one |
    //! | `masked_resident_run_is_accepted_by_the_separate_verifier` | YES: `skel::msc_prove::tests` (host MaskedSc against the separate verifier); the device run is the twin |
    //! | `masked_round_d_zeroes_the_unmasked_values` | N/A: reads device memory after a masked round to show the unmasked values are zero; no CPU model, the oracle is the planted pattern |
    //! | `msc_device_body_equals_host_body_for_every_degree_class` | N/A: the reference is `sc_run_from_ctx_masked_d`, the host-driven body over the same device context, in the gated module; no ungated CPU model of it |
    //! | `msc_device_degree2_entry_equals_host_body` | N/A: the reference is `sc_run_from_ctx_masked`, the host-driven body over the same device context, in the gated module; no ungated CPU model of it |
    //! | `msc_device_refuses_a_bad_degree_table_by_name` | N/A: a refusal by name before any device work; no CPU model |
    //! | `msc_device_pub_buffer_is_scrubbed_and_counted` | N/A: counts nonzero device words of the pub buffer after the exit scrub, with a skip-switch control; no CPU model |
    //! | `msc_device_scrubs_the_state_on_an_early_error` | N/A: reads device state after a forced early error; no CPU model |
    //! | `msc3_closed_operand_finals_are_not_downloaded` | N/A: counts device downloads at the close; no CPU model |
    //! | `msc3_device_body_equals_composed_oracle` | YES: `oracle3` composes the ungated `MaskedSc::<Ext>` (zkml-reduction) with `interp_at`; the device run is the twin |
    //! | `msc3_device_refuses_a_bad_table_by_name` | N/A: a refusal by name before any device work; no CPU model |
    //! | `msc3_device_scrubs_the_state_on_an_early_error` | N/A: reads device state after a forced early error; no CPU model |
    //! | `msc_atom_device_sigma_equals_s_of_r` | N/A: device atom rounds against a host direct-evaluation oracle in the test; no ungated CPU model |
    //! | `masked_atom_run_has_masked_final_and_the_clear_final_moves_sigma` | N/A: device atom run against the host fold plus the production `masked_final`; control is the clear final; no ungated CPU model of the device run |
    //! | `msc_atom_refuses_a_low_degree_round` | N/A: a refusal by name from the device setup; no CPU model |
    //! | `msc_atom_op0_last_round_needs_the_raised_table` | N/A: a refusal by name from the device setup, accept control on the raised table; no CPU model |
    //! | `msc_atoms_are_scrubbed_on_overwrite_and_early_returns` | N/A: counts scrubbed scalars on the host store, no CPU model |
    //! | `ozaki_operand_planes_dev_is_refused_under_private_weights_and_runs_open` | N/A: a refusal by name of the l_min=0 entry under private weights, open control on the device; no CPU model |
    //! | `msc_device_d2h_probe_counts_only_public_values` | N/A: counts protocol downloads of the device rounds in the CUDA helper; no CPU model, the oracle is the exact call and byte count |
    //! | `msc3_poison_no_witness_or_claim_word_reaches_the_host` | N/A: scans the D2H capture log and the host buffers of a device run for witness and unmasked claim words; the oracle is a host fold of the known tables, no CPU model of the prover |
    //! | `msc3_mutant_mu0_every_round_is_caught` | N/A: runs the probe and the poison scan with the pre-fix mu0 copy switched on and needs both to fail; no CPU model |
    //! | `maskeffs_from_array_scrubs_the_source` | N/A: a host scrub of a source Vec; the oracle is the table before the copy |
    //! | `ozaki_pool_large_block_limit_is_gated_and_zero` | N/A: CUDA Ozaki scratch pool block-limit and checked-scrub canary (0xAB); no CPU model |
    //! | `softmax_rowsum_w5k3_edges_and_carry_control` | YES: `resident::attn::ops::rowsum_u128_model` (W5K-3 1-block coalesced warp reduction vs u128 oracle + carry control) |
    //! | `devpool_async_tier_is_read_back_poisoned_and_a_planted_skip_is_caught` | N/A: CUDA device-pool async tier read-back, poison handout and planted skip-of-zero-fill control (0xAB); no CPU model |
    //! | `restrict_dev_point_matches_single` | YES: `gl2_restrict_model_matches_restrict_base_by_ext` (the eq-on-device point form against the single restrict over 4 shapes, both collapse arms; same restrict kernel, only the eq table moves to the device) |
    //! | `msc_w8b_cutoff_4096_band_and_coalesced_d2h` | N/A: device msc 2^13/2^14 cutoff band (half 4096/2048) and j=0 coalesced D2H vs CPU atom oracle, D2H probe, poison_scan and MutMu0 control; no ungated CPU model |
    //!
    //! The three NOs are open work, recorded rather than hidden.

    /// Pin the accounting so the invisible set cannot grow unnoticed.
    ///
    /// Adding a `#[test]` to `gpu_ntt.rs` fails this until the author bumps the
    /// count — which is the moment to ask "does this need an ungated CPU model?".
    /// That question going unasked is how three real defects shipped behind
    /// feature-gated tests.
    #[test]
    fn the_compiled_out_gpu_tests_are_counted() {
        let gpu_ntt = include_str!("gpu_ntt.rs");
        // 77 -> 80 (MSCWIRE pick): msc_scrub_atoms_reads_back_zero_for_every_atom,
        // msc_mut_mu0_hook_is_test_only_by_name, msc_device_pub_buffer_is_scrubbed_and_counted.
        // 80 -> 81: ozaki_hook_window_excludes_other_threads (test lock, no kernel).
        // 81 -> 82 (W1POOL A1): ozaki_pool_large_block_limit_is_gated_and_zero.
        // 82 -> 83 (W5K-3): softmax_rowsum_w5k3_edges_and_carry_control.
        // 83 -> 84 (W5_PRV_ATTN): restrict_dev_point_matches_single.
        // 84 -> 85 (T21 HMT, review of W6 B-1): devpool_async_tier_is_read_back_poisoned_and_a_planted_skip_is_caught.
        // 85 -> 86 (W8A_SUB60 G-5/G-11): devpool_front_cache_and_room_skip_guards_with_failing_controls.
        // 86 -> 87 (W8A_SUB60 G-7/G-8/G-9): ozaki_strided_batched_chunk_grid_wmma_and_fallback_controls.
        // 87 -> 88 (W8B-core G-6/G-7): msc_w8b_cutoff_4096_band_and_coalesced_d2h.
        let n = gpu_ntt.matches("#[test]").count();
        assert_eq!(
            n, 88,
            "gpu_ntt.rs declares {n} tests and NONE of them run on the default build (the whole \
             module is gated at lib.rs:15). If you added one, add its ungated CPU model to \
             gpu_ref_models.rs — or add it to this module's list-with-reasons — and bump this \
             count deliberately"
        );
        // The gating really is at the module, i.e. these tests carry no per-test
        // marker a reader would notice.
        let lib = include_str!("lib.rs");
        assert!(
            lib.contains("#[cfg(any(feature = \"cuda\", feature = \"cuda_kernels\"))]\npub mod gpu_ntt;"),
            "gpu_ntt is expected to be gated as a WHOLE MODULE — if that changed, this census \
             is describing the wrong thing"
        );
        // …and this file really does carry the ungated models the table credits.
        let models = include_str!("gpu_ref_models.rs");
        for name in [
            "gl2_restrict_model_matches_restrict_base_by_ext",
            "sumcheck2_resident_model_matches_prove_ext",
            "sumcheck2_batched_resident_model_matches_prove_batch_instances_ext",
            "batch_instances_gpu_driver_model_matches_prove_batch_instances_ext",
        ] {
            assert!(models.contains(name), "the census credits an ungated model that is gone: {name}");
        }
    }

    /// W8A+W8B-core G-15/G-1: source-scan guard verifying exact CUDA global kernel counts
    /// across all W8A/W8B touched CUDA files (and across `git diff a1dd55853438262b719bf5ac7489c72bb2bd4be7..HEAD`
    /// when a git checkout is available): EXACTLY +1 added global kernel (`e1ft::k_eq_jobs` in
    /// `cuda/e1ft/e1_ft.cu`), paired with a planted positive control.
    #[test]
    fn w8ab_exact_one_added_global_kernel_in_cuda_tree() {
        const GLOBAL_KW: &str = concat!("__glo", "bal__");

        fn count_global_decls(src: &str) -> usize {
            // Strip `//` line comments and `/* ... */` block comments before counting kernel qualifiers.
            let bytes = src.as_bytes();
            let mut stripped = String::with_capacity(src.len());
            let mut i = 0usize;
            while i < bytes.len() {
                if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
                    i += 2;
                    while i < bytes.len() && bytes[i] != b'\n' {
                        i += 1;
                    }
                } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                    i += 2;
                    while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                        if bytes[i] == b'\n' {
                            stripped.push('\n');
                        }
                        i += 1;
                    }
                    if i + 1 < bytes.len() {
                        i += 2;
                    }
                } else {
                    stripped.push(bytes[i] as char);
                    i += 1;
                }
            }
            stripped.lines().filter(|l| l.contains(GLOBAL_KW)).count()
        }

        // Positive control: a planted global kernel declaration MUST be caught; a comment must not.
        let planted = format!("static {GLOBAL_KW} void w8a_planted_kernel() {{}}\n");
        let comment_only = format!("// 0 {GLOBAL_KW} kernels\n/* {GLOBAL_KW} */\n");
        assert_eq!(
            count_global_decls(&planted),
            1,
            "G-15 control: planted kernel declaration must be counted"
        );
        assert_eq!(
            count_global_decls(&comment_only),
            0,
            "G-15 control: comments mentioning the kernel qualifier must not be counted"
        );

        // Exact kernel counts per file; any change needs DEC-62 approval and a sass_taint SIGS row.
        let expected: &[(&str, &str, usize)] = &[
            ("cuda/c2p/c2p_engine.cuh", include_str!("../cuda/c2p/c2p_engine.cuh"), 4),
            ("cuda/c2p/c2p_driver.cuh", include_str!("../cuda/c2p/c2p_driver.cuh"), 1),
            ("cuda/c2p/c2p_api.cu", include_str!("../cuda/c2p/c2p_api.cu"), 1),
            ("cuda/c2p/c2p_harness.cu", include_str!("../cuda/c2p/c2p_harness.cu"), 4),
            ("cuda/1to1/s2pool.cu", include_str!("../cuda/1to1/s2pool.cu"), 1),
            ("cuda/ozaki_int8_gemm.cu", include_str!("../cuda/ozaki_int8_gemm.cu"), 2),
            ("cuda/ozaki_operand_planes.cu", include_str!("../cuda/ozaki_operand_planes.cu"), 6),
            ("cuda/e1ft/e1_ft.cu", include_str!("../cuda/e1ft/e1_ft.cu"), 20),
            ("cuda/e1ft/ft_gpu.cu", include_str!("../cuda/e1ft/ft_gpu.cu"), 9),
            ("cuda/gl2_sumcheck.cu", include_str!("../cuda/gl2_sumcheck.cu"), 16),
        ];
        for &(path, src, want) in expected {
            let got = count_global_decls(src);
            assert_eq!(
                got, want,
                "G-15/G-1: {path} has {got} {GLOBAL_KW} declarations (expected {want}); \
                 new kernels require DEC-62 approval and sass_taint SIGS rows"
            );
        }

        // When running inside a git checkout containing the T23 base commit, also scan the
        // full `cuda/` diff from `a1dd55853438262b719bf5ac7489c72bb2bd4be7..HEAD`.
        const T23_BASE: &str = "a1dd55853438262b719bf5ac7489c72bb2bd4be7";
        let manifest_dir = env!("CARGO_MANIFEST_DIR");
        let has_base = std::process::Command::new("git")
            .args(["-C", manifest_dir, "cat-file", "-e", &format!("{T23_BASE}^{{commit}}")])
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        if has_base {
            let out = std::process::Command::new("git")
                .args([
                    "-C",
                    manifest_dir,
                    "diff",
                    "--unified=0",
                    &format!("{T23_BASE}..HEAD"),
                    "--",
                    "cuda/",
                ])
                .output()
                .expect("git diff cuda/");
            assert!(out.status.success(), "git diff cuda/ failed");
            let diff = String::from_utf8_lossy(&out.stdout);
            let added_globals: Vec<&str> = diff
                .lines()
                .filter(|l| l.starts_with('+') && !l.starts_with("+++"))
                .filter(|l| {
                    let body = l[1..].trim_start();
                    !body.starts_with("//") && !body.starts_with('*') && body.contains(GLOBAL_KW)
                })
                .collect();
            assert_eq!(
                added_globals.len(),
                1,
                "G-15/G-1: expected exactly 1 added {GLOBAL_KW} line (e1ft::k_eq_jobs) in cuda/ since {T23_BASE}, got {added_globals:?}"
            );
            assert!(
                added_globals[0].contains("void k_eq_jobs("),
                "G-15/G-1: the sole added {GLOBAL_KW} line must be k_eq_jobs, got {:?}",
                added_globals[0]
            );
        }
    }
}
