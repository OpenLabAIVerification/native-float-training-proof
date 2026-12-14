//! Stage 2 of the full-GPU-resident prover: the layer-boundary CAST producing a
//! DEVICE-RESIDENT re-embedded operand that feeds the next matmul/restrict with
//! no host round-trip (see `RESIDENT_PROVER_ARCH.md` §2, "Resident cast").
//!
//! The cast at every layer boundary quantizes a wide activation to a low-
//! precision `Dyadic` format and re-embeds the result into the field so the next
//! matmul can consume it. On the current prover that re-embedded O(rows·cols)
//! operand lands on the host and the operand-build/restrict re-uploads it — the
//! same upstream CPU island the residency invariant forbids: it forfeits the
//! 39–221× resident restrict win from that point on. Stage 2 keeps the cast
//! output resident so the per-token chain stays `witness → cast →
//! operand-build(restrict) → sum-check` entirely on device.
//!
//! Two things ship here, matching arch §2's two steps:
//!   1. The DROP-IN (in `cast::cast_values`/`rescale_values`): route the per-
//!      element quantize (the one non-GEMM float island) through the device
//!      kernel `cast_quantize_gpu`, still returning a host `Vec<T>`. Bit-exact
//!      by composition of the box gate (`cast_quantize_gpu_matches_cpu`) and the
//!      laptop gate (`cast_quantize_from_bits_roundtrip`).
//!   2. The RESIDENCY win (this module): the cast OUTPUT — the re-embedded field
//!      operand — stays resident (`GpuPipeline::cast_resident`) and feeds the
//!      restrict in place, so the O(rows·cols) operand never crosses the bus.
//!
//! This module is the CPU-side reference model of (2), built on the
//! [`crate::gpu_pipeline`] mirror (the bit-exact oracle) + its [`TransferLedger`]
//! so we can prove WITHOUT a GPU that (a) the resident chain is bit-identical to
//! the per-op chain and to an independent reference, and (b) it eliminates
//! precisely the cast-output round-trip. Under `cuda_kernels` the same op
//! sequence is backed by the device cast kernel + the resident restrict; the
//! device-backing flip of `cast_resident`'s output (today the mirror) is the
//! box-compile-draft follow-up (Stage 3), so the ledger here is the executable
//! spec the box validates against.

use crate::dyadic::Dyadic;
use crate::goldilocks::{Goldilocks, Goldilocks2};
use crate::gpu_pipeline::{GpuPipeline, TransferLedger, BASE_ELEM_BYTES, EXT_ELEM_BYTES};
use crate::sumcheck_ext::restrict_base_by_ext;
use ark_ff::Zero;

type B = Goldilocks; // base-field wide activation / re-embedded operand
type E = Goldilocks2; // GF(p²) operands + challenges

/// The per-token fragment `cast → operand-build(restrict) → Σ f·g`, with the
/// re-embedded cast output forced back to host at the op boundary (models
/// today's CPU-island cast: the re-embedded operand is downloaded, then the
/// operand-build re-uploads it). Returns `(claimed_sum, ledger)`.
///
/// `wide` is the `2^row_vars × 2^col_vars` wide activation (row-major); the cast
/// quantizes it to `T` and re-embeds to a base operand `x` of the same shape.
/// `restrict` collapses `x`'s rows by `eq` (`len == 2^row_vars`) to a
/// `2^col_vars` operand `g`, reduced against `f` (`len 2^col_vars`).
#[allow(clippy::too_many_arguments)]
pub fn cast_chain_per_op<T: Dyadic>(
    wide: &[B],
    frac_bits: u32,
    eq: &[E],
    f: &[E],
    row_vars: usize,
    col_vars: usize,
) -> (E, TransferLedger) {
    let (rows, cols) = (1usize << row_vars, 1usize << col_vars);
    let mut p = GpuPipeline::new();
    let wide_dev = p.upload_base(wide);
    let (x_dev, _q) = p.cast_resident::<T>(&wide_dev, frac_bits);
    // The residency-breaking round-trip: the op boundary forces the O(rows·cols)
    // re-embedded cast operand back to host …
    let x_host = p.download_base(&x_dev);
    // … then the operand-build re-uploads it as a fresh device buffer.
    let x_reup = p.upload_base(&x_host);
    let g_dev = p.restrict(&x_reup, eq, rows, cols, true);
    let f_dev = p.upload_ext(f);
    let s = p.product_sum(&f_dev, &g_dev);
    (s, p.ledger())
}

/// The Stage-2 resident chain: the re-embedded cast output stays resident and
/// the operand-build restricts it in place — the O(rows·cols) operand never
/// leaves the device. Only `f`/`eq` (small) go H→D and only the scalar sum comes
/// D→H. The claimed sum is bit-identical to [`cast_chain_per_op`].
#[allow(clippy::too_many_arguments)]
pub fn cast_chain_resident<T: Dyadic>(
    wide: &[B],
    frac_bits: u32,
    eq: &[E],
    f: &[E],
    row_vars: usize,
    col_vars: usize,
) -> (E, TransferLedger) {
    let (rows, cols) = (1usize << row_vars, 1usize << col_vars);
    let mut p = GpuPipeline::new();
    let wide_dev = p.upload_base(wide);
    let (x_dev, _q) = p.cast_resident::<T>(&wide_dev, frac_bits); // stays resident
    let g_dev = p.restrict(&x_dev, eq, rows, cols, true);
    let f_dev = p.upload_ext(f);
    let s = p.product_sum(&f_dev, &g_dev);
    (s, p.ledger())
}

/// Independent reference: the production `cast::cast_values` (the CPU oracle) +
/// the field re-embedding + the production `restrict_base_by_ext` and Σ f·g.
/// This is the ground truth the resident chain must match bit-for-bit — the
/// value the transcript absorbs cannot depend on whether the cast output was
/// kept resident or bounced through host.
pub fn cast_chain_reference<T: Dyadic>(
    wide: &[B],
    frac_bits: u32,
    eq: &[E],
    f: &[E],
    row_vars: usize,
    col_vars: usize,
) -> E {
    let (rows, cols) = (1usize << row_vars, 1usize << col_vars);
    let q: Vec<T> = crate::cast::cast_values::<B, T>(wide, frac_bits);
    let x: Vec<B> = q.iter().map(|v| v.to_field::<B>()).collect();
    let g = restrict_base_by_ext(&x, eq, rows, cols, true);
    f.iter().zip(&g).fold(E::zero(), |acc, (&a, &b)| acc + a * b)
}

#[cfg(test)]
mod tests;
