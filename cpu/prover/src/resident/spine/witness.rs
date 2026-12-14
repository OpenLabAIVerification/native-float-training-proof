//! Stage 1 of the full-GPU-resident prover: the witness GEMM producing a
//! DEVICE-RESIDENT output tensor that feeds the crypto directly, with no host
//! round-trip (see `RESIDENT_PROVER_ARCH.md`).
//!
//! On the current prover the Ozaki int8-limb GEMM lands its int32 planes back on
//! the host and the limb-recombine runs host-side, so the O(rows·cols) witness
//! activation crosses the bus before the operand-build/restrict re-uploads it —
//! exactly the kind of upstream CPU island that, per the residency invariant,
//! forfeits the 39–221× resident restrict win from that point on. Stage 1 keeps
//! the witness output resident so the per-token chain is
//! `witness → operand-build(restrict) → sum-check` entirely on device.
//!
//! This module is the CPU-side reference model of that dataflow, built on the
//! [`crate::gpu_pipeline`] mirror (the bit-exact oracle) + its [`TransferLedger`]
//! so we can prove, WITHOUT a GPU, both that (a) the resident chain is
//! bit-identical to the per-op chain and to an independent reference, and (b) it
//! eliminates precisely the witness-tensor round-trip (the O(rows·cols) D→H+H→D
//! the per-op path pays). Under `cuda_kernels` the same op sequence is backed by
//! the device kernels (Ozaki GEMM + the recombine kernel drafted for the box);
//! the ledger counts here map 1:1 to the cudaMemcpy volume there.

use crate::goldilocks::{Goldilocks, Goldilocks2};
use crate::gpu_pipeline::{GpuPipeline, TransferLedger, BASE_ELEM_BYTES, EXT_ELEM_BYTES};
use crate::sumcheck_ext::restrict_base_by_ext;
use ark_ff::Zero;

type B = Goldilocks; // base-field witness activations / weights
type E = Goldilocks2; // GF(p²) operands + challenges

/// The per-token fragment `witness_gemm → operand-build(restrict) → Σ f·g`, with
/// the witness output forced back to host at the op boundary (models today's
/// CPU-island witness: the recombined activation is downloaded, then the
/// operand-build re-uploads it). Returns `(claimed_sum, ledger)`.
///
/// `a` is `2^arv × 2^acv`, `b` is `2^acv × 2^bcv` (row-major); the witness product
/// `c = a·b` is `2^arv × 2^bcv`. `restrict` collapses `c`'s rows by `eq`
/// (`len == 2^arv`) to a `2^bcv` operand `g`, reduced against `f` (`len 2^bcv`).
#[allow(clippy::too_many_arguments)]
pub fn witness_chain_per_op(
    a: &[B],
    b: &[B],
    eq: &[E],
    f: &[E],
    arv: usize,
    acv: usize,
    bcv: usize,
) -> (E, TransferLedger) {
    let (rows, cols) = (1usize << arv, 1usize << bcv);
    let mut p = GpuPipeline::new();
    let a_dev = p.upload_base(a);
    let b_dev = p.upload_base(b);
    let c_dev = p.witness_gemm(&a_dev, &b_dev, arv, acv, bcv);
    // The residency-breaking round-trip: the op boundary forces the O(rows·cols)
    // witness tensor back to host …
    let c_host = p.download_base(&c_dev);
    // … then the operand-build re-uploads it as a fresh device buffer.
    let c_reup = p.upload_base(&c_host);
    let g_dev = p.restrict(&c_reup, eq, rows, cols, true);
    let f_dev = p.upload_ext(f);
    let s = p.product_sum(&f_dev, &g_dev);
    (s, p.ledger())
}

/// The Stage-1 resident chain: the witness GEMM output stays resident and the
/// operand-build restricts it in place — the O(rows·cols) tensor never leaves the
/// device. Only `f`/`eq` (small) go H→D and only the scalar sum comes D→H. The
/// claimed sum is bit-identical to [`witness_chain_per_op`].
#[allow(clippy::too_many_arguments)]
pub fn witness_chain_resident(
    a: &[B],
    b: &[B],
    eq: &[E],
    f: &[E],
    arv: usize,
    acv: usize,
    bcv: usize,
) -> (E, TransferLedger) {
    let (rows, cols) = (1usize << arv, 1usize << bcv);
    let mut p = GpuPipeline::new();
    let a_dev = p.upload_base(a);
    let b_dev = p.upload_base(b);
    let c_dev = p.witness_gemm(&a_dev, &b_dev, arv, acv, bcv); // stays resident
    let g_dev = p.restrict(&c_dev, eq, rows, cols, true);
    let f_dev = p.upload_ext(f);
    let s = p.product_sum(&f_dev, &g_dev);
    (s, p.ledger())
}

/// Independent reference: a naive triple-loop field GEMM (NOT `matmul_field`, so
/// the anchor doesn't beg the question), then the production `restrict_base_by_ext`
/// and Σ f·g. This is the ground truth the resident chain must match bit-for-bit.
pub fn witness_chain_reference(a: &[B], b: &[B], eq: &[E], f: &[E], arv: usize, acv: usize, bcv: usize) -> E {
    let (ni, nk, nj) = (1usize << arv, 1usize << acv, 1usize << bcv);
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
    let g = restrict_base_by_ext(&c, eq, ni, nj, true);
    f.iter().zip(&g).fold(E::zero(), |acc, (&x, &y)| acc + x * y)
}

// ===========================================================================
// The OZAKI resident witness (task long-pole) — CPU-oracle model.
//
// The generic `witness_gemm` above models the witness product as one op. The
// Ozaki int8-limb GEMM has TWO extra device seams the resident prover must keep
// on-device or it forfeits the residency win (arch doc §3, "Ozaki int8 GEMM"
// row + Open-risks island 2):
//   1. the int8 limb-pair GEMM emits O(l_a·l_b·m·n) INT32 planes;
//   2. the limb-recombine `Σ 2^(8(i+j))·lift·2^-(s_a+s_b)` reduces them to field.
// Today (per-op) the int32 planes memcpy to HOST (`gpu_ntt.rs:140/175`) and the
// recombine runs host CPU (`ozaki_int8.rs`/`ozaki_grad.rs`), so the O(m·n) witness
// then re-uploads for the restrict — two O(2ⁿ)-class buffers crossing the bus.
// `gpu_ntt::ozaki_gemm_recombine_gpu` keeps the planes on device and recombines
// there → the witness stays resident → `restrict_batched_resident_dev` restricts
// it in place. These two chains model exactly that, with the same
// [`TransferLedger`] so the box's `cudaMemcpy` volume maps 1:1. The device math
// is the shared `ozaki_grad::{recombine_plan_auto, limb_gemm_batched_cpu,
// recombine_planes_cpu}` (bit-exact vs `matmul_field`), so this is runnable and
// gated WITHOUT a GPU.
// ===========================================================================

/// Bytes one int32 limb-pair plane element occupies on the device.
pub const INT32_ELEM_BYTES: usize = 4;

/// The per-op Ozaki witness→restrict fragment: the int8 GEMM's int32 planes come
/// back to host (D→H), the recombine runs host-side, and the recombined witness
/// re-uploads (H→D) for the restrict. Returns `(claimed_sum, ledger)`; the sum is
/// bit-identical to [`ozaki_witness_chain_resident`] and to
/// [`witness_chain_reference`].
pub fn ozaki_witness_chain_per_op(
    a: &crate::matmul::Matrix<B>,
    b: &crate::matmul::Matrix<B>,
    eq: &[E],
    f: &[E],
) -> (E, TransferLedger) {
    let plan = crate::ozaki_grad::recombine_plan_auto(a, b);
    let (m, n) = (plan.m, plan.n);
    let mut l = TransferLedger::default();
    // Input int8 limb planes upload once (H→D) — what the tensor cores read.
    l.h2d_bytes += plan.a_planes.len() + plan.b_planes.len(); // i8 = 1 byte
    l.h2d_calls += 1;
    // int8 limb-pair GEMM → int32 planes (the exact device output).
    let planes = crate::ozaki_grad::limb_gemm_batched_cpu(
        &plan.a_planes, plan.l_a, &plan.b_planes, plan.l_b, m, plan.k, n,
    );
    // SEAM #1 (residency-breaking): the O(l_a·l_b·m·n) int32 planes → host.
    l.d2h_bytes += planes.len() * INT32_ELEM_BYTES;
    l.d2h_calls += 1;
    // Host recombine → the witness tensor.
    let c = crate::ozaki_grad::recombine_planes_cpu::<B>(&planes, plan.l_a, plan.l_b, m, n, plan.unscale_exp);
    // SEAM #2 (residency-breaking): the O(m·n) recombined witness re-uploads.
    l.h2d_bytes += c.len() * BASE_ELEM_BYTES;
    l.h2d_calls += 1;
    // eq (small) H→D, restrict on device, Σ f·g → scalar back D→H.
    l.h2d_bytes += eq.len() * EXT_ELEM_BYTES;
    l.h2d_calls += 1;
    let g = restrict_base_by_ext(&c, eq, m, n, true);
    let s = f.iter().zip(&g).fold(E::zero(), |acc, (&x, &y)| acc + x * y);
    l.d2h_bytes += EXT_ELEM_BYTES;
    l.d2h_calls += 1;
    (s, l)
}

/// The resident Ozaki witness→restrict fragment: `ozaki_gemm_recombine_gpu` keeps
/// the int32 planes on device and recombines there, so the witness tensor stays
/// resident and `restrict_batched_resident_dev` restricts it IN PLACE — neither
/// the int32 planes nor the recombined witness ever crosses the bus. Only `eq`
/// (small) goes H→D and only the scalar sum returns D→H. Bit-identical sum to
/// [`ozaki_witness_chain_per_op`].
pub fn ozaki_witness_chain_resident(
    a: &crate::matmul::Matrix<B>,
    b: &crate::matmul::Matrix<B>,
    eq: &[E],
    f: &[E],
) -> (E, TransferLedger) {
    let plan = crate::ozaki_grad::recombine_plan_auto(a, b);
    let (m, n) = (plan.m, plan.n);
    let mut l = TransferLedger::default();
    // Input int8 limb planes upload once (H→D) — identical to the per-op path.
    l.h2d_bytes += plan.a_planes.len() + plan.b_planes.len();
    l.h2d_calls += 1;
    // int8 limb-pair GEMM → int32 planes STAY resident; recombine on device →
    // the witness tensor stays resident (no D→H of planes, no H→D re-upload).
    let planes = crate::ozaki_grad::limb_gemm_batched_cpu(
        &plan.a_planes, plan.l_a, &plan.b_planes, plan.l_b, m, plan.k, n,
    );
    let c = crate::ozaki_grad::recombine_planes_cpu::<B>(&planes, plan.l_a, plan.l_b, m, n, plan.unscale_exp);
    // eq (small) H→D → restrict IN PLACE against the resident witness → Σ f·g.
    l.h2d_bytes += eq.len() * EXT_ELEM_BYTES;
    l.h2d_calls += 1;
    let g = restrict_base_by_ext(&c, eq, m, n, true);
    let s = f.iter().zip(&g).fold(E::zero(), |acc, (&x, &y)| acc + x * y);
    l.d2h_bytes += EXT_ELEM_BYTES; // only the scalar FS value returns
    l.d2h_calls += 1;
    (s, l)
}

#[cfg(test)]
mod tests;
