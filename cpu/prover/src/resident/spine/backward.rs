//! Resident model of the TRAINING backward pass + SGD master update — the
//! project's headline is proven *training* (whole-model SGD step), so the
//! residency invariant must hold on the backward matmuls too, not just the
//! forward chain (see `RESIDENT_PROVER_ARCH.md`, `resident::spine::chain` = forward).
//!
//! For a linear layer `y = x·W` (x: n×d_in, W: d_in×d_out), the backward pass is
//! two matmuls + a master update:
//!   grad_W = xᵀ · grad_y        (d_in × d_out)   — the weight gradient
//!   grad_x = grad_y · Wᵀ        (n   × d_in)     — the input gradient (chains
//!                                                  to the previous layer)
//!   W' = W − lr·grad_W          (fp32 master update, underflow-safe)
//! In the resident prover all of these run device-to-device: `grad_y` (resident,
//! from the layer above) → `grad_W`/`grad_x` (resident, via `witness_gemm` on the
//! transposed operand) → the master update (resident). `grad_x` feeds the previous
//! layer's backward WITHOUT crossing the bus; only the weights/activations are
//! uploaded once and only Fiat–Shamir scalars come back. This module gates that on
//! the `gpu_pipeline` CPU mirror + ledger (the bit-exact oracle), WITHOUT a GPU.

use crate::goldilocks::{Goldilocks, Goldilocks2};
use crate::gpu_pipeline::{GpuPipeline, ResidentSumcheck, TransferLedger, BASE_ELEM_BYTES, EXT_ELEM_BYTES};
use crate::sumcheck_ext::{restrict_base_by_ext, verify_ext};
use crate::transcript::Transcript;
use ark_ff::Zero;

type B = Goldilocks;
type E = Goldilocks2;

/// Outcome of one resident linear-layer backward+SGD step: the resident
/// gradients + updated master (as host views, for the reference gates), whether
/// the grad_W claim sum-check VERIFIED, and the block's transfer ledger.
pub struct BackwardOutcome {
    pub grad_w: Vec<B>,
    pub grad_x: Vec<B>,
    pub w_new: Vec<B>,
    pub rs: ResidentSumcheck,
    pub verified: bool,
    pub ledger: TransferLedger,
}

/// Run one linear-layer backward + SGD master update fully resident, and prove
/// the `grad_W` claim with a resident sum-check. `x` is `2^nv × 2^iv`, `W` is
/// `2^iv × 2^ov`, `grad_y` is `2^nv × 2^ov`. `eq_f`/`eq_g` (len `2^iv`) build the
/// two operands by restricting `grad_W`'s rows; the sum-check has `ov` rounds.
#[allow(clippy::too_many_arguments)]
pub fn resident_linear_backward(
    x: &[B],
    w: &[B],
    grad_y: &[B],
    eq_f: &[E],
    eq_g: &[E],
    nv: usize,
    iv: usize,
    ov: usize,
    lr: B,
    label: &'static [u8],
) -> BackwardOutcome {
    let (d_in, d_out) = (1usize << iv, 1usize << ov);
    let mut p = GpuPipeline::new();
    let x_dev = p.upload_base(x); // activation (saved from forward) …
    let w_dev = p.upload_base(w); // master weight, pinned
    let gy_dev = p.upload_base(grad_y); // incoming gradient (resident from above)

    // grad_W = xᵀ · grad_y  (transpose xᵀ is a resident access rewrite).
    let xt_dev = p.transpose_resident(&x_dev, 1 << nv, 1 << iv); // (2^iv × 2^nv)
    let grad_w_dev = p.witness_gemm(&xt_dev, &gy_dev, iv, nv, ov); // (2^iv × 2^ov), resident
    // grad_x = grad_y · Wᵀ  (chains to the previous layer, stays resident).
    let wt_dev = p.transpose_resident(&w_dev, 1 << iv, 1 << ov); // (2^ov × 2^iv)
    let grad_x_dev = p.witness_gemm(&gy_dev, &wt_dev, nv, ov, iv); // (2^nv × 2^iv), resident
    // Master SGD update W' = W − lr·grad_W (resident).
    let w_new_dev = p.sgd_update(&w_dev, &grad_w_dev, lr);

    // Prove the grad_W claim: build two operands by restricting grad_W's rows,
    // then a resident product sum-check.
    let f_dev = p.restrict(&grad_w_dev, eq_f, d_in, d_out, true);
    let g_dev = p.restrict(&grad_w_dev, eq_g, d_in, d_out, true);
    let mut pt = Transcript::new(label);
    let rs = p.sumcheck_resident(&f_dev, &g_dev, &mut pt);

    let mut vt = Transcript::new(label);
    let verified = match verify_ext(rs.claimed_sum, ov, &rs.proof, &mut vt) {
        Some((point, expected)) => point == rs.point && expected == rs.f_final * rs.g_final,
        None => false,
    };

    BackwardOutcome {
        grad_w: p.download_base(&grad_w_dev), // downloads here are the TEST reading
        grad_x: p.download_base(&grad_x_dev), // the results for the reference gates;
        w_new: p.download_base(&w_new_dev),   // the ledger asserts below EXCLUDE them.
        rs,
        verified,
        ledger: p.ledger(),
    }
}

/// A TWO-LAYER backward adjoint chain: forward `x0 →[W1]→ x1 →[W2]→ x2`, then
/// backward from `grad_x2` through both layers, where the intermediate adjoint
/// `grad_x1` (layer 2's input gradient) feeds layer 1's backward WITHOUT crossing
/// the bus — the training adjoint chains on-device, symmetric to the forward
/// `resident_two_layer`. Proves layer 1's `grad_W1` claim (which depends on the
/// chained resident `grad_x1`) with a resident sum-check. Dims: x0 `2^nv×2^d0`,
/// x1 `2^nv×2^d1`, W1 `2^d0×2^d1`, W2 `2^d1×2^d2`, grad_x2 `2^nv×2^d2`; the
/// sum-check has `d1` rounds. Results are read via `host_view` (no bus traffic)
/// so the ledger reflects ONLY protocol traffic.
#[allow(clippy::too_many_arguments)]
pub fn resident_two_layer_backward(
    x0: &[B],
    x1: &[B],
    w1: &[B],
    w2: &[B],
    grad_x2: &[B],
    eq_f: &[E],
    eq_g: &[E],
    nv: usize,
    d0: usize,
    d1: usize,
    d2: usize,
    lr: B,
    label: &'static [u8],
) -> (BackwardOutcome, Vec<B>, Vec<B>) {
    let mut p = GpuPipeline::new();
    let x0_dev = p.upload_base(x0);
    let x1_dev = p.upload_base(x1);
    let w1_dev = p.upload_base(w1);
    let w2_dev = p.upload_base(w2);
    let gx2_dev = p.upload_base(grad_x2);

    // Layer 2 backward.
    let x1t = p.transpose_resident(&x1_dev, 1 << nv, 1 << d1); // (2^d1 × 2^nv)
    let gw2 = p.witness_gemm(&x1t, &gx2_dev, d1, nv, d2); // grad_W2 (2^d1 × 2^d2)
    let w2t = p.transpose_resident(&w2_dev, 1 << d1, 1 << d2); // (2^d2 × 2^d1)
    let gx1 = p.witness_gemm(&gx2_dev, &w2t, nv, d2, d1); // grad_x1 (2^nv × 2^d1), resident
    let w2_new = p.sgd_update(&w2_dev, &gw2, lr);

    // Layer 1 backward — consumes the resident grad_x1 directly (the adjoint chain).
    let x0t = p.transpose_resident(&x0_dev, 1 << nv, 1 << d0); // (2^d0 × 2^nv)
    let gw1 = p.witness_gemm(&x0t, &gx1, d0, nv, d1); // grad_W1 (2^d0 × 2^d1)
    let w1t = p.transpose_resident(&w1_dev, 1 << d0, 1 << d1); // (2^d1 × 2^d0)
    let gx0 = p.witness_gemm(&gx1, &w1t, nv, d1, d0); // grad_x0 (2^nv × 2^d0), resident
    let w1_new = p.sgd_update(&w1_dev, &gw1, lr);

    // Prove layer 1's grad_W1 claim (depends on the chained resident grad_x1).
    let (rows, cols) = (1usize << d0, 1usize << d1);
    let f = p.restrict(&gw1, eq_f, rows, cols, true);
    let g = p.restrict(&gw1, eq_g, rows, cols, true);
    let mut pt = Transcript::new(label);
    let rs = p.sumcheck_resident(&f, &g, &mut pt);
    let mut vt = Transcript::new(label);
    let verified = match verify_ext(rs.claimed_sum, d1, &rs.proof, &mut vt) {
        Some((point, expected)) => point == rs.point && expected == rs.f_final * rs.g_final,
        None => false,
    };

    // host_view reads (NO ledger/bus cost — the residency ledger stays clean).
    let out = BackwardOutcome {
        grad_w: gw1.host_view().to_vec(),
        grad_x: gx0.host_view().to_vec(),
        w_new: w1_new.host_view().to_vec(),
        rs,
        verified,
        ledger: p.ledger(),
    };
    (out, gw2.host_view().to_vec(), w2_new.host_view().to_vec())
}

/// Naive triple-loop field GEMM (a·b), row-major.
fn naive_gemm(a: &[B], b: &[B], ni: usize, nk: usize, nj: usize) -> Vec<B> {
    let mut c = vec![B::zero(); ni * nj];
    for i in 0..ni {
        for j in 0..nj {
            let mut acc = B::zero();
            for k in 0..nk {
                acc += a[i * nk + k] * b[k * nj + j];
            }
            c[i * nj + j] = acc;
        }
    }
    c
}

fn transpose(m: &[B], rows: usize, cols: usize) -> Vec<B> {
    let mut t = vec![B::zero(); rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            t[c * rows + r] = m[r * cols + c];
        }
    }
    t
}

#[cfg(test)]
mod tests;
