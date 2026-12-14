//! FFI wrappers for Lane 4 head/loss/embedding CUDA kernels (`cuda/tv/ce_grad.cu`
//! and `cuda/tv/scatter_add.cu`).
//!
//! Author: Deepak Buddha
//!
//! Residency and privacy discipline (`TV_M1_SPRINT_SPEC.md` section 3.0.4):
//! - Every device entry is wrapped with [`crate::gpu_dispatch::Probe`] and
//!   [`crate::profile::scope`].
//! - Under `cuda_kernels`, there is NO host fallback: a host-only operand or a
//!   nonzero CUDA FFI return code panics immediately with the site and code.
//! - Every output device buffer holding secret activations, shifted targets, or
//!   gradients is wrapped via `GpuMatrix::from_device_secret` so it is scrubbed
//!   and zeroed on drop across every exit path, with an empty host mirror.
//! - Lead integration hook: register `SITE_CE_GRAD`, `SITE_TGT_SHIFT`, and
//!   `SITE_SCATTER_ADD` in `src/gpu_dispatch.rs::SITES` (and wire `pub mod tv_gpu_head;`
//!   in `src/lib.rs`, plus `cuda/tv/{ce_grad,scatter_add}.cu` in `build.rs`).

use crate::goldilocks::Goldilocks as B;
use crate::gpu_pipeline::{DeviceResident, GpuPipeline};
use ark_ff::PrimeField;

/// Canonical Goldilocks prime `p = 2^64 - 2^32 + 1`.
pub const GL_P: u64 = 0xFFFF_FFFF_0000_0001u64;

/// Residency census / profile keys for Lane 4 device kernels.
/// Lead registers these in `src/gpu_dispatch.rs::SITES` (leaf prefix `res.`).
pub const SITE_CE_GRAD: &str = "res.tv_ce_grad";
pub const SITE_TGT_SHIFT: &str = "res.tv_tgt_shift";
pub const SITE_SCATTER_ADD: &str = "res.tv_scatter_add";

#[cfg(feature = "cuda_kernels")]
unsafe extern "C" {
    fn tv_ce_grad_clear_error() -> i32;
    fn tv_ce_grad_dev(
        d_probs: *const u64,
        d_tgt: *const u64,
        d_mask: *const u64,
        inv_n: u64,
        one_scale: u64,
        rows: u64,
        cols: u64,
        d_out: *mut *mut u64,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    fn tv_tgt_shift_dev(
        d_ids: *const u64,
        d_mask: *const u64,
        rows: u64,
        cols: u64,
        d_tgt_out: *mut *mut u64,
        d_eff_mask_out: *mut *mut u64,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    fn tv_scatter_add_clear_error() -> i32;
    fn tv_scatter_add_dev(
        d_ids: *const u64,
        d_grad_x0: *const u64,
        rows: u64,
        vocab: u64,
        cols: u64,
        d_out: *mut *mut u64,
        stream: *mut core::ffi::c_void,
    ) -> i32;
}

/// Convert a Goldilocks field element to its canonical `u64 < GL_P` residue.
#[inline]
pub fn canon_u64(x: B) -> u64 {
    let v = x.into_bigint().0[0];
    debug_assert!(v < GL_P, "non-canonical Goldilocks residue");
    v
}

/// Clear any pending CUDA error from the CE/tgt_shift translation unit.
#[cfg(feature = "cuda_kernels")]
pub fn clear_ce_error() -> i32 {
    // SAFETY: calls cudaGetLastError() with no pointer arguments.
    unsafe { tv_ce_grad_clear_error() }
}

/// Clear any pending CUDA error from the scatter_add translation unit.
#[cfg(feature = "cuda_kernels")]
pub fn clear_scatter_error() -> i32 {
    // SAFETY: calls cudaGetLastError() with no pointer arguments.
    unsafe { tv_scatter_add_clear_error() }
}

/// Device-resident constant-flow masked CE gradient over canonical Goldilocks:
///
/// `grad_logits[r, c] = mask[r] * inv_n * (probs[r, c] - one_scale * tgt[r, c]) mod p`
///
/// No host fallback: panics if any operand is not device-resident or if the kernel
/// launch returns nonzero. Output is marked secret (zeroed on drop) with no host mirror.
#[allow(clippy::too_many_arguments)]
pub fn ce_grad_resident(
    p: &mut GpuPipeline,
    probs: &DeviceResident<B>,
    tgt: &DeviceResident<B>,
    mask: &DeviceResident<B>,
    inv_n: B,
    one_scale: B,
    rows: usize,
    cols: usize,
) -> DeviceResident<B> {
    assert!(rows > 0 && cols > 0, "ce_grad_resident: empty shape ({rows}x{cols})");
    assert_eq!(probs.len(), rows * cols, "ce_grad_resident: probs shape mismatch");
    assert_eq!(tgt.len(), rows * cols, "ce_grad_resident: tgt shape mismatch");
    assert_eq!(mask.len(), rows, "ce_grad_resident: mask length mismatch");

    let _g = crate::profile::scope(SITE_CE_GRAD);
    let mut dp = crate::gpu_dispatch::Probe::new(SITE_CE_GRAD);

    #[cfg(feature = "cuda_kernels")]
    {
        let (Some(hp), Some(ht), Some(hm)) =
            (probs.device_handle(), tgt.device_handle(), mask.device_handle())
        else {
            dp.not_resident();
            panic!("tv_gpu_head::ce_grad_resident: operands are not device-resident (no host fallback)");
        };
        let mut d_out: *mut u64 = core::ptr::null_mut();
        // SAFETY: hp, ht, hm are live device allocations of sizes rows*cols, rows*cols, rows u64.
        let rc = unsafe {
            tv_ce_grad_dev(
                hp.dev_ptr(),
                ht.dev_ptr(),
                hm.dev_ptr(),
                canon_u64(inv_n),
                canon_u64(one_scale),
                rows as u64,
                cols as u64,
                &mut d_out,
                core::ptr::null_mut(),
            )
        };
        if rc != 0 || d_out.is_null() {
            dp.launch_failed_rc(rc);
            panic!("tv_gpu_head::ce_grad_resident: tv_ce_grad_dev failed (rc={rc})");
        }
        let gm = dp
            .attempt(Some(crate::gpu_ntt::GpuMatrix::from_device_secret(
                d_out as usize,
                rows * cols,
            )))
            .expect("ce_grad_resident: probe attempt");
        p.adopt_device(gm, Vec::new(), true)
    }

    #[cfg(not(feature = "cuda_kernels"))]
    {
        let _ = (p, inv_n, one_scale, &mut dp);
        panic!("tv_gpu_head::ce_grad_resident: requires --features cuda_kernels (no host fallback)");
    }
}

/// Device-resident constant-flow shifted/masked target one-hot builder:
///
/// - For `r < rows - 1`: `eff_mask[r] = mask[r]`, `tgt[r, c] = (ids[r + 1] == c) & eff_mask[r]`.
/// - For `r == rows - 1`: `eff_mask[rows - 1] = 0`, `tgt[rows - 1, c] = 0`.
///
/// Refuses out-of-vocab token ids (`>= cols`) or non-boolean mask entries (`> 1`)
/// via kernel return code `-23`. Returns `(tgt_dev, eff_mask_dev)`, both secret-marked
/// with no host mirror. No host fallback.
pub fn tgt_shift_resident(
    p: &mut GpuPipeline,
    token_ids: &DeviceResident<B>,
    raw_mask: &DeviceResident<B>,
    rows: usize,
    cols: usize,
) -> (DeviceResident<B>, DeviceResident<B>) {
    assert!(rows > 0 && cols > 0, "tgt_shift_resident: empty shape ({rows}x{cols})");
    assert_eq!(token_ids.len(), rows, "tgt_shift_resident: token_ids length mismatch");
    assert_eq!(raw_mask.len(), rows, "tgt_shift_resident: raw_mask length mismatch");

    let _g = crate::profile::scope(SITE_TGT_SHIFT);
    let mut dp = crate::gpu_dispatch::Probe::new(SITE_TGT_SHIFT);

    #[cfg(feature = "cuda_kernels")]
    {
        let (Some(hi), Some(hm)) = (token_ids.device_handle(), raw_mask.device_handle()) else {
            dp.not_resident();
            panic!("tv_gpu_head::tgt_shift_resident: operands are not device-resident (no host fallback)");
        };
        let mut d_tgt: *mut u64 = core::ptr::null_mut();
        let mut d_em: *mut u64 = core::ptr::null_mut();
        // SAFETY: hi and hm are live device buffers of length rows u64.
        let rc = unsafe {
            tv_tgt_shift_dev(
                hi.dev_ptr(),
                hm.dev_ptr(),
                rows as u64,
                cols as u64,
                &mut d_tgt,
                &mut d_em,
                core::ptr::null_mut(),
            )
        };
        if rc != 0 || d_tgt.is_null() || d_em.is_null() {
            dp.launch_failed_rc(rc);
            panic!("tv_gpu_head::tgt_shift_resident: tv_tgt_shift_dev failed (rc={rc})");
        }
        let pair = dp
            .attempt(Some((
                crate::gpu_ntt::GpuMatrix::from_device_secret(d_tgt as usize, rows * cols),
                crate::gpu_ntt::GpuMatrix::from_device_secret(d_em as usize, rows),
            )))
            .expect("tgt_shift_resident: probe attempt");
        let tgt_dev = p.adopt_device(pair.0, Vec::new(), true);
        let eff_dev = p.adopt_device(pair.1, Vec::new(), true);
        (tgt_dev, eff_dev)
    }

    #[cfg(not(feature = "cuda_kernels"))]
    {
        let _ = (p, &mut dp);
        panic!("tv_gpu_head::tgt_shift_resident: requires --features cuda_kernels (no host fallback)");
    }
}

/// Device-resident deterministic embedding scatter-add (`grad_emb = O^T * grad_x0`):
///
/// Uses bitonic sort by `(token_id, pos)` + segmented inclusive scan + branchless
/// lookup write-out with ZERO `atomicAdd`. Byte-equal to the Lane 6 CPU reference
/// even under heavy repeated-token collisions. Refuses any `token_id >= vocab`
/// with kernel error `-23`. No host fallback.
pub fn scatter_add_resident(
    p: &mut GpuPipeline,
    token_ids: &DeviceResident<B>,
    grad_x0: &DeviceResident<B>,
    rows: usize,
    vocab: usize,
    cols: usize,
) -> DeviceResident<B> {
    assert!(
        rows > 0 && vocab > 0 && cols > 0,
        "scatter_add_resident: empty shape (S={rows}, V={vocab}, d={cols})"
    );
    assert_eq!(token_ids.len(), rows, "scatter_add_resident: token_ids length mismatch");
    assert_eq!(grad_x0.len(), rows * cols, "scatter_add_resident: grad_x0 shape mismatch");

    let _g = crate::profile::scope(SITE_SCATTER_ADD);
    let mut dp = crate::gpu_dispatch::Probe::new(SITE_SCATTER_ADD);

    #[cfg(feature = "cuda_kernels")]
    {
        let (Some(hi), Some(hg)) = (token_ids.device_handle(), grad_x0.device_handle()) else {
            dp.not_resident();
            panic!("tv_gpu_head::scatter_add_resident: operands are not device-resident (no host fallback)");
        };
        let mut d_out: *mut u64 = core::ptr::null_mut();
        // SAFETY: hi has length rows u64 and hg has length rows*cols u64.
        let rc = unsafe {
            tv_scatter_add_dev(
                hi.dev_ptr(),
                hg.dev_ptr(),
                rows as u64,
                vocab as u64,
                cols as u64,
                &mut d_out,
                core::ptr::null_mut(),
            )
        };
        if rc != 0 || d_out.is_null() {
            dp.launch_failed_rc(rc);
            panic!("tv_gpu_head::scatter_add_resident: tv_scatter_add_dev failed (rc={rc})");
        }
        let gm = dp
            .attempt(Some(crate::gpu_ntt::GpuMatrix::from_device_secret(
                d_out as usize,
                vocab * cols,
            )))
            .expect("scatter_add_resident: probe attempt");
        p.adopt_device(gm, Vec::new(), true)
    }

    #[cfg(not(feature = "cuda_kernels"))]
    {
        let _ = (p, &mut dp);
        panic!("tv_gpu_head::scatter_add_resident: requires --features cuda_kernels (no host fallback)");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ff::Zero;

    #[test]
    fn canon_u64_preserves_boundaries() {
        assert_eq!(canon_u64(B::zero()), 0);
        assert_eq!(canon_u64(B::from(1u64)), 1);
        assert_eq!(canon_u64(B::from(GL_P - 1)), GL_P - 1);
        assert_eq!(canon_u64(B::from(GL_P - 2)), GL_P - 2);
    }

    #[test]
    fn dispatch_site_keys_use_res_prefix() {
        for key in [SITE_CE_GRAD, SITE_TGT_SHIFT, SITE_SCATTER_ADD] {
            assert!(key.starts_with("res."), "site {key} must roll up under res. leaf prefix");
        }
    }
}
