//! Stage 3 of the full-GPU-resident prover: the WHOLE per-token block as one
//! device-resident chain — `witness → operand-build(restrict) → sum-check → cast`
//! — with only Fiat–Shamir scalars crossing the bus (see `RESIDENT_PROVER_ARCH.md`).
//!
//! This is the integrative CPU-side model (on the [`crate::gpu_pipeline`] mirror +
//! ledger, the bit-exact oracle). It proves, WITHOUT a GPU, the two things Stage 3
//! must guarantee:
//!   1. **Verifies.** The resident chain feeds the REAL `prove_ext` protocol over
//!      the resident operands and the ORDINARY `verify_ext` accepts the resulting
//!      proof — the operand residency does not change the transcript, so soundness
//!      is untouched.
//!   2. **Only scalars cross.** The [`TransferLedger`] shows the D→H traffic is
//!      EXACTLY the round-polynomials (3 GF(p²)/round) and the H→D traffic is
//!      EXACTLY the one-time weight uploads + the small eq-vectors + the per-round
//!      challenges — NO O(2ⁿ) witness/operand buffer ever re-crosses the bus (the
//!      invariant). The witness activation and the restricted operands are built
//!      and consumed entirely on device.
//!
//! Under `cuda_kernels` the same op sequence is backed by the device kernels
//! (Ozaki GEMM + recombine, resident restrict, the sum-check round kernel, the
//! integer cast); the ledger counts here are the cudaMemcpy volume there.

use crate::fp8::Fp8;
use crate::goldilocks::{Goldilocks, Goldilocks2};
use crate::gpu_pipeline::{GpuPipeline, ResidentSumcheck, TransferLedger, BASE_ELEM_BYTES, EXT_ELEM_BYTES};
use crate::sumcheck_ext::{restrict_base_by_ext, verify_ext};
use crate::transcript::Transcript;
use ark_ff::Zero;

type B = Goldilocks;
type E = Goldilocks2;

/// Outcome of one resident per-token block: the sum-check result, whether the
/// ordinary verifier accepted it, and the full transfer ledger for the block.
pub struct BlockOutcome {
    pub rs: ResidentSumcheck,
    pub verified: bool,
    pub ledger: TransferLedger,
}

/// Run the whole per-token block resident: upload the weights once, matmul them
/// into a resident activation `c = a·b`, build two operands by restricting `c`
/// (device-resident) with `eq_f`/`eq_g`, run the resident product sum-check over
/// them, and verify the proof with a fresh transcript. `a` is `2^arv × 2^acv`,
/// `b` is `2^acv × 2^bcv`; both operands have `2^bcv` entries so the sum-check has
/// `bcv` rounds.
#[allow(clippy::too_many_arguments)]
pub fn resident_block(
    a: &[B],
    b: &[B],
    eq_f: &[E],
    eq_g: &[E],
    arv: usize,
    acv: usize,
    bcv: usize,
    label: &'static [u8],
) -> BlockOutcome {
    let (rows, cols) = (1usize << arv, 1usize << bcv);
    let mut p = GpuPipeline::new();
    let a_dev = p.upload_base(a); // weights pinned once …
    let b_dev = p.upload_base(b);
    let c_dev = p.witness_gemm(&a_dev, &b_dev, arv, acv, bcv); // matmul, resident
    let f_dev = p.restrict(&c_dev, eq_f, rows, cols, true); // operand-build, resident
    let g_dev = p.restrict(&c_dev, eq_g, rows, cols, true);
    let mut pt = Transcript::new(label);
    let rs = p.sumcheck_resident(&f_dev, &g_dev, &mut pt);

    // Checker side: a fresh transcript, the ordinary verifier.
    let mut vt = Transcript::new(label);
    let verified = match verify_ext(rs.claimed_sum, bcv, &rs.proof, &mut vt) {
        Some((point, expected)) => point == rs.point && expected == rs.f_final * rs.g_final,
        None => false,
    };
    BlockOutcome { rs, verified, ledger: p.ledger() }
}

/// A TWO-LAYER resident chain: `a → c1 = a·W1 → c2 = c1·W2 → operand-build →
/// sum-check`, where the intermediate activation `c1` (and `c2`) NEVER leave the
/// device — layer 2 consumes layer 1's resident output directly. Models the true
/// per-token multi-layer residency (the whole-model prove target): only the
/// weights `W1`/`W2` are uploaded once and only FS scalars come back; no
/// activation crosses the bus between layers. `a` is `2^r0 × 2^k0`, `W1` is
/// `2^k0 × 2^k1`, `W2` is `2^k1 × 2^k2`; the sum-check has `k2` rounds.
#[allow(clippy::too_many_arguments)]
pub fn resident_two_layer(
    a: &[B],
    w1: &[B],
    w2: &[B],
    eq_f: &[E],
    eq_g: &[E],
    r0: usize,
    k0: usize,
    k1: usize,
    k2: usize,
    label: &'static [u8],
) -> BlockOutcome {
    let (rows, cols) = (1usize << r0, 1usize << k2);
    let mut p = GpuPipeline::new();
    let a_dev = p.upload_base(a); // activation in …
    let w1_dev = p.upload_base(w1); // weights pinned once
    let w2_dev = p.upload_base(w2);
    let c1_dev = p.witness_gemm(&a_dev, &w1_dev, r0, k0, k1); // layer 1, resident
    let c2_dev = p.witness_gemm(&c1_dev, &w2_dev, r0, k1, k2); // layer 2 eats c1 resident
    let f_dev = p.restrict(&c2_dev, eq_f, rows, cols, true);
    let g_dev = p.restrict(&c2_dev, eq_g, rows, cols, true);
    let mut pt = Transcript::new(label);
    let rs = p.sumcheck_resident(&f_dev, &g_dev, &mut pt);
    let mut vt = Transcript::new(label);
    let verified = match verify_ext(rs.claimed_sum, k2, &rs.proof, &mut vt) {
        Some((point, expected)) => point == rs.point && expected == rs.f_final * rs.g_final,
        None => false,
    };
    BlockOutcome { rs, verified, ledger: p.ledger() }
}

/// Independent reference for the block's claimed sum: a naive field GEMM, the
/// production restrict for each operand, then Σ f·g — computed without the
/// pipeline so the gate isn't circular.
pub fn resident_block_reference(a: &[B], b: &[B], eq_f: &[E], eq_g: &[E], arv: usize, acv: usize, bcv: usize) -> E {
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
    let f = restrict_base_by_ext(&c, eq_f, ni, nj, true);
    let g = restrict_base_by_ext(&c, eq_g, ni, nj, true);
    f.iter().zip(&g).fold(E::zero(), |acc, (&x, &y)| acc + x * y)
}

/// Naive triple-loop field GEMM (a·b), row-major, for references.
fn naive_gemm(a: &[B], b: &[B], rv: usize, cv: usize, ov: usize) -> Vec<B> {
    let (ni, nk, nj) = (1usize << rv, 1usize << cv, 1usize << ov);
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

/// Independent reference for the two-layer chain's claimed sum.
#[allow(clippy::too_many_arguments)]
pub fn resident_two_layer_reference(
    a: &[B],
    w1: &[B],
    w2: &[B],
    eq_f: &[E],
    eq_g: &[E],
    r0: usize,
    k0: usize,
    k1: usize,
    k2: usize,
) -> E {
    let c1 = naive_gemm(a, w1, r0, k0, k1);
    let c2 = naive_gemm(&c1, w2, r0, k1, k2);
    let (rows, cols) = (1usize << r0, 1usize << k2);
    let f = restrict_base_by_ext(&c2, eq_f, rows, cols, true);
    let g = restrict_base_by_ext(&c2, eq_g, rows, cols, true);
    f.iter().zip(&g).fold(E::zero(), |acc, (&x, &y)| acc + x * y)
}

#[cfg(test)]
mod tests;
