//! Full-GPU-resident prover (arch §4): the MLP block's NON-SPINE faithful ops as
//! DEVICE-RESIDENT computations, so a full resident MLP prove chains device-to-
//! device with no host island between the spine GEMMs.
//!
//! The spine of an MLP block is the Ozaki int8 GEMM → restrict → sum-check → cast
//! chain (already resident: `resident::spine::witness`/`resident::spine::chain` + the
//! `ozaki_gemm_recombine_restrict_dev` seam). BETWEEN those projection GEMMs sit
//! the elementwise / lookup ops — silu, dsilu, the hadamard product, the
//! hadamard-product gradient (dmul), and rmsnorm/drmsnorm. On the current prover
//! they run host-side on downloaded `Vec`s, so the O(seq·features) witness tensor
//! crosses the bus between two resident GEMMs — precisely the CPU island the
//! residency INVARIANT forbids ("no O(2ⁿ) buffer ever re-crosses the bus
//! mid-proof", `RESIDENT_PROVER_ARCH.md`).
//!
//! This module is the CPU-side EXECUTABLE SPEC of the device kernels in
//! `cuda/resident_mlp_ops.cu`: for each op a reference over Goldilocks that mirrors
//! the kernel byte-for-byte, gated bit-exact against the existing CPU witness math
//! WITHOUT a GPU (default build). Under `cuda_kernels` the same ops are backed by
//! the FFI wrappers in `gpu_ntt.rs` (`resident_hadamard_dev` /
//! `resident_dmul_dev` / `resident_gather_dev` / `resident_rmsnorm_dev` /
//! `resident_drmsnorm_dev`), each taking/returning a resident `GpuMatrix`; the
//! `*_gpu_matches_cpu` gates below pin them to this same reference on hardware.
//!
//! Every op is pure integer/table/field over Goldilocks, so bit-exact BY
//! CONSTRUCTION. The one host escape is sanctioned by the arch: rmsnorm's per-row
//! reciprocal-sqrt scalar `r` (and drmsnorm's `coef = r³·2^-nm`) is an O(seq)
//! transcendental computed host-side and passed DOWN — no on-device rsqrt. All the
//! O(seq·features) field arithmetic is on device.

use crate::goldilocks::Goldilocks;
use ark_ff::PrimeField;

/// Elementwise hadamard product `out[i] = a[i]·b[i]` over Goldilocks — the MLP
/// forward `h = silu ⊙ up`. The executable spec of `hadamard_kernel`
/// (cuda/resident_mlp_ops.cu). Bit-identical to `crate::hadamard::hadamard`.
pub fn hadamard_ref(a: &[Goldilocks], b: &[Goldilocks]) -> Vec<Goldilocks> {
    assert_eq!(a.len(), b.len(), "hadamard shape mismatch");
    a.iter().zip(b).map(|(&x, &y)| x * y).collect()
}

/// The hadamard-product gradient (VJP of `h = silu ⊙ up`):
/// `grad_silu[i] = grad_h[i]·up[i]`, `grad_up[i] = grad_h[i]·silu[i]`. The
/// executable spec of `dmul_kernel`. Bit-identical to the CPU elementwise field
/// products in `stark/mlp/backward_ext.rs` (`grad_h[i]*up[i]` / `grad_h[i]*silu[i]`).
pub fn dmul_ref(
    grad_h: &[Goldilocks],
    up: &[Goldilocks],
    silu: &[Goldilocks],
) -> (Vec<Goldilocks>, Vec<Goldilocks>) {
    assert_eq!(grad_h.len(), up.len(), "dmul shape mismatch");
    assert_eq!(grad_h.len(), silu.len(), "dmul shape mismatch");
    let grad_silu = grad_h.iter().zip(up).map(|(&g, &u)| g * u).collect();
    let grad_up = grad_h.iter().zip(silu).map(|(&g, &s)| g * s).collect();
    (grad_silu, grad_up)
}

/// silu / dsilu as a table gather: `out[i] = table_out[perm[i]]`. The executable
/// spec of `gather_kernel`. Bit-identical to `perm.iter().map(|&p| table.outputs[p])`
/// (`crate::lookup`). The SAME function serves silu (silu table) and dsilu (the
/// derivative table); only `table_out` differs.
pub fn gather_ref(table_out: &[Goldilocks], perm: &[usize]) -> Vec<Goldilocks> {
    perm.iter().map(|&p| table_out[p]).collect()
}

/// RMSNorm forward `normed[r,c] = x[r,c]·rf[r]` over Goldilocks, `x` viewed
/// `rows × cols` row-major, `rf` the per-row (host) reciprocal-sqrt scalar. The
/// executable spec of `rmsnorm_kernel`. Bit-identical to
/// `normed[r*dm+c] = x[r*dm+c] * rf` (`stark/mlp/backward_ext.rs`).
pub fn rmsnorm_ref(x: &[Goldilocks], rf: &[Goldilocks], rows: usize, cols: usize) -> Vec<Goldilocks> {
    assert_eq!(x.len(), rows * cols, "x shape mismatch");
    assert_eq!(rf.len(), rows, "one rf per row");
    let mut out = vec![Goldilocks::from(0u64); rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            out[r * cols + c] = x[r * cols + c] * rf[r];
        }
    }
    out
}

/// RMSNorm backward VJP over Goldilocks:
///   `dot[r] = Σ_c grad_normed[r,c]·x[r,c]`
///   `cr[r]  = coef[r]·dot[r]`   (`coef[r] = rf[r]³·2^-nm`, host-computed)
///   `grad_x[r,c] = rf[r]·grad_normed[r,c] − cr[r]·x[r,c]`
/// The executable spec of `drmsnorm_cr_kernel` + `drmsnorm_gx_kernel`.
/// Bit-identical to the CPU drmsnorm loop in `stark/mlp/backward_ext.rs`.
pub fn drmsnorm_ref(
    grad_normed: &[Goldilocks],
    x: &[Goldilocks],
    rf: &[Goldilocks],
    coef: &[Goldilocks],
    rows: usize,
    cols: usize,
) -> Vec<Goldilocks> {
    assert_eq!(grad_normed.len(), rows * cols, "grad_normed shape mismatch");
    assert_eq!(x.len(), rows * cols, "x shape mismatch");
    assert_eq!(rf.len(), rows, "one rf per row");
    assert_eq!(coef.len(), rows, "one coef per row");
    let mut grad_x = vec![Goldilocks::from(0u64); rows * cols];
    for r in 0..rows {
        let base = r * cols;
        let dot: Goldilocks = (0..cols).map(|c| grad_normed[base + c] * x[base + c]).sum();
        let cr = coef[r] * dot;
        for c in 0..cols {
            grad_x[base + c] = rf[r] * grad_normed[base + c] - cr * x[base + c];
        }
    }
    grad_x
}

/// The drmsnorm per-row coefficient `coef[r] = rf[r]³·inv_n` (`inv_n = 2^-nm`) —
/// the host-side O(seq) scalar the device kernel multiplies the row-dot by. Kept
/// here so the caller and the gate build it identically to the CPU prover
/// (`cr = rf*rf*rf*inv_n*dot`, `stark/mlp/backward_ext.rs`).
pub fn drmsnorm_coef(rf: &[Goldilocks], inv_n: Goldilocks) -> Vec<Goldilocks> {
    rf.iter().map(|&r| r * r * r * inv_n).collect()
}

/// Canonical u64 of a Goldilocks element — the on-the-wire form the resident
/// `GpuMatrix` buffers hold (mirrors `gpu_ntt::to_u64`, available in the default
/// build so the box gates and the CPU spec agree on the encoding).
#[inline]
pub fn canonical(f: Goldilocks) -> u64 {
    f.into_bigint().0[0]
}

#[cfg(test)]
mod tests;
