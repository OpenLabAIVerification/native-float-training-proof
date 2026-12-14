//! Training verification (Lane 3): GPU FFI wrappers for constant-flow backward
//! witness kernels (`cuda/tv/bwd_dsilu.cu`, `cuda/tv/rope_vjp.cu`).
//! Author: Deepak Buddha
//!
//! Device-first rule: no host fallback on any device path. If the binary is built
//! without `cuda_kernels`, an operand lacks a device handle, or a kernel launch
//! fails, every entry panics loudly with the dispatch site and error code.
//! Every secret gradient or derivative output buffer is wrapped via
//! `GpuMatrix::from_device_secret` so it is zeroed and synced on drop (R-SC3).

use crate::goldilocks::Goldilocks as B;
use crate::gpu_pipeline::{DeviceResident, GpuPipeline};

/// Expected entry count of the FP8 SiLU derivative table (one per FP8 rank).
pub const DSILU_TABLE_LEN: usize = 256;

/// Dispatch-site keys for `src/gpu_dispatch.rs::SITES`.
pub const SITE_BWD_DSILU: &str = "res.tv_bwd_dsilu";
pub const SITE_ROPE_VJP: &str = "res.tv_rope_vjp";

#[cfg(feature = "cuda_kernels")]
unsafe extern "C" {
    fn zkml_tv_bwd_dsilu_dev(
        d_gate: *const u64,
        d_table_out: *const u64,
        d_silu_prime: *mut u64,
        table_len: usize,
        n: usize,
        pow2_frac: u64,
        pow2_cap: u64,
        frac_ok: i32,
        exp2: i32,
        format: i32,
        s: *mut std::ffi::c_void,
    ) -> i32;

    fn zkml_tv_bwd_dsilu_alloc(
        d_gate: *const u64,
        d_table_out: *const u64,
        table_len: usize,
        n: usize,
        pow2_frac: u64,
        pow2_cap: u64,
        frac_ok: i32,
        exp2: i32,
        format: i32,
        rc: *mut i32,
    ) -> *mut u64;

    fn zkml_tv_bwd_dsilu_fused_alloc(
        d_gate: *const u64,
        d_grad_silu: *const u64,
        d_table_out: *const u64,
        table_len: usize,
        n: usize,
        pow2_frac: u64,
        pow2_cap: u64,
        frac_ok: i32,
        exp2: i32,
        format: i32,
        out_silu_prime: *mut *mut u64,
        out_grad_gate: *mut *mut u64,
    ) -> i32;

    fn zkml_tv_rope_vjp_dev(
        d_c: *const u64,
        d_s: *const u64,
        d_grad_y: *const u64,
        rows: usize,
        cols: usize,
        d_grad_x: *mut u64,
        st: *mut std::ffi::c_void,
    ) -> i32;

    fn zkml_tv_rope_vjp_alloc(
        d_c: *const u64,
        d_s: *const u64,
        d_grad_y: *const u64,
        rows: usize,
        cols: usize,
        rc: *mut i32,
    ) -> *mut u64;
}

/// Public parameters derived from `(gate_frac, gate_shift, ocp448)` matching
/// `zkml_reduction::resident::mlp::sound::silu_index` bit-for-bit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DsiluKernelParams {
    pub pow2_frac: u64,
    pub pow2_cap: u64,
    pub frac_ok: i32,
    pub exp2: i32,
    pub format: i32,
}

impl DsiluKernelParams {
    pub fn from_spec(gate_frac: u32, gate_shift: i64, ocp448: bool) -> Self {
        use ark_ff::PrimeField;
        let mant_bits = zkml_reduction::scale::MANTISSA_BITS;
        let frac_ok = if gate_frac <= mant_bits { 1 } else { 0 };
        let cap = gate_frac.min(mant_bits);
        let pow2_frac = if gate_frac <= mant_bits {
            crate::wide::pow2::<B>(gate_frac as i32).into_bigint().0[0]
        } else {
            // Unused when frac_ok == 0; keep a canonical Goldilocks word.
            1u64
        };
        let pow2_cap = crate::wide::pow2::<B>(cap as i32).into_bigint().0[0];
        let exp2 = -(gate_frac as i64).saturating_add(gate_shift).clamp(-4096, 4096) as i32;
        let format = if ocp448 { 3 } else { 0 };
        Self { pow2_frac, pow2_cap, frac_ok, exp2, format }
    }
}

/// Constant-flow device d-SiLU derivative gather (`cuda/tv/bwd_dsilu.cu`):
/// `silu_prime[i] = deriv_table[silu_index(gate[i], gate_frac, gate_shift)]`.
///
/// No host fallback: panics if `cuda_kernels` is disabled, an operand is not
/// device-resident, or the CUDA kernel fails.
#[allow(clippy::too_many_arguments)]
pub fn bwd_dsilu_dev(
    p: &mut GpuPipeline,
    gate: &DeviceResident<B>,
    deriv_table_dev: &DeviceResident<B>,
    gate_frac: u32,
    gate_shift: i64,
    ocp448: bool,
) -> DeviceResident<B> {
    let _g = crate::profile::scope(SITE_BWD_DSILU);
    let mut _dp = crate::gpu_dispatch::Probe::new(SITE_BWD_DSILU);
    let n = gate.len();
    assert!(n > 0, "bwd_dsilu_dev: empty gate tensor");
    assert_eq!(deriv_table_dev.len(), DSILU_TABLE_LEN, "bwd_dsilu_dev: table must have 256 entries");
    let kp = DsiluKernelParams::from_spec(gate_frac, gate_shift, ocp448);

    #[cfg(feature = "cuda_kernels")]
    {
        let h_gate = gate.device_handle().unwrap_or_else(|| {
            _dp.not_resident();
            panic!("{SITE_BWD_DSILU}: gate operand is not device-resident (no host fallback)");
        });
        let h_tab = deriv_table_dev.device_handle().unwrap_or_else(|| {
            _dp.not_resident();
            panic!("{SITE_BWD_DSILU}: deriv_table operand is not device-resident (no host fallback)");
        });
        let mut rc: i32 = 0;
        let ptr = unsafe {
            zkml_tv_bwd_dsilu_alloc(
                h_gate.dev_ptr(),
                h_tab.dev_ptr(),
                DSILU_TABLE_LEN,
                n,
                kp.pow2_frac,
                kp.pow2_cap,
                kp.frac_ok,
                kp.exp2,
                kp.format,
                &mut rc as *mut i32,
            )
        };
        let gm = _dp
            .attempt(if ptr.is_null() {
                None
            } else {
                Some(crate::gpu_ntt::GpuMatrix::from_device_secret(ptr as usize, n))
            })
            .unwrap_or_else(|| {
                _dp.launch_failed_rc(rc);
                panic!("{SITE_BWD_DSILU}: zkml_tv_bwd_dsilu_alloc failed (rc={rc}, n={n}; no host fallback)");
            });
        p.adopt_device(gm, Vec::new(), true)
    }

    #[cfg(not(feature = "cuda_kernels"))]
    {
        let _ = (p, kp);
        panic!("{SITE_BWD_DSILU}: requires --features cuda_kernels (no host fallback)");
    }
}

/// Fused constant-flow device d-SiLU gather + elementwise multiply:
/// returns `(silu_prime, grad_gate)` where `grad_gate = grad_silu * silu_prime`.
///
/// No host fallback: panics on missing residency, non-CUDA build, or kernel error.
#[allow(clippy::too_many_arguments)]
pub fn bwd_dsilu_fused_dev(
    p: &mut GpuPipeline,
    gate: &DeviceResident<B>,
    grad_silu: &DeviceResident<B>,
    deriv_table_dev: &DeviceResident<B>,
    gate_frac: u32,
    gate_shift: i64,
    ocp448: bool,
) -> (DeviceResident<B>, DeviceResident<B>) {
    let _g = crate::profile::scope(SITE_BWD_DSILU);
    let mut _dp = crate::gpu_dispatch::Probe::new(SITE_BWD_DSILU);
    let n = gate.len();
    assert!(n > 0, "bwd_dsilu_fused_dev: empty gate tensor");
    assert_eq!(grad_silu.len(), n, "bwd_dsilu_fused_dev: grad_silu shape mismatch");
    assert_eq!(deriv_table_dev.len(), DSILU_TABLE_LEN, "bwd_dsilu_fused_dev: table must have 256 entries");
    let kp = DsiluKernelParams::from_spec(gate_frac, gate_shift, ocp448);

    #[cfg(feature = "cuda_kernels")]
    {
        let h_gate = gate.device_handle().unwrap_or_else(|| {
            _dp.not_resident();
            panic!("{SITE_BWD_DSILU}: gate operand is not device-resident (no host fallback)");
        });
        let h_gs = grad_silu.device_handle().unwrap_or_else(|| {
            _dp.not_resident();
            panic!("{SITE_BWD_DSILU}: grad_silu operand is not device-resident (no host fallback)");
        });
        let h_tab = deriv_table_dev.device_handle().unwrap_or_else(|| {
            _dp.not_resident();
            panic!("{SITE_BWD_DSILU}: deriv_table operand is not device-resident (no host fallback)");
        });
        let mut d_sp: *mut u64 = std::ptr::null_mut();
        let mut d_gg: *mut u64 = std::ptr::null_mut();
        let rc = unsafe {
            zkml_tv_bwd_dsilu_fused_alloc(
                h_gate.dev_ptr(),
                h_gs.dev_ptr(),
                h_tab.dev_ptr(),
                DSILU_TABLE_LEN,
                n,
                kp.pow2_frac,
                kp.pow2_cap,
                kp.frac_ok,
                kp.exp2,
                kp.format,
                &mut d_sp as *mut *mut u64,
                &mut d_gg as *mut *mut u64,
            )
        };
        let (gm_sp, gm_gg) = _dp
            .attempt(if rc == 0 && !d_sp.is_null() && !d_gg.is_null() {
                Some((
                    crate::gpu_ntt::GpuMatrix::from_device_secret(d_sp as usize, n),
                    crate::gpu_ntt::GpuMatrix::from_device_secret(d_gg as usize, n),
                ))
            } else {
                None
            })
            .unwrap_or_else(|| {
                _dp.launch_failed_rc(rc);
                panic!("{SITE_BWD_DSILU}: zkml_tv_bwd_dsilu_fused_alloc failed (rc={rc}, n={n}; no host fallback)");
            });
        (p.adopt_device(gm_sp, Vec::new(), true), p.adopt_device(gm_gg, Vec::new(), true))
    }

    #[cfg(not(feature = "cuda_kernels"))]
    {
        let _ = (p, kp);
        panic!("{SITE_BWD_DSILU}: requires --features cuda_kernels (no host fallback)");
    }
}

/// Enqueue-only constant-flow d-SiLU derivative gather into a caller-allocated device buffer.
///
/// # Safety
/// `d_gate`, `d_table_out`, and `d_silu_prime` must be valid device pointers for
/// `n`, `DSILU_TABLE_LEN`, and `n` `u64` words respectively on stream `stream`.
#[cfg(feature = "cuda_kernels")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn bwd_dsilu_into_dev(
    d_gate: *const u64,
    d_table_out: *const u64,
    d_silu_prime: *mut u64,
    n: usize,
    kp: DsiluKernelParams,
    stream: *mut std::ffi::c_void,
) {
    let mut _dp = crate::gpu_dispatch::Probe::new(SITE_BWD_DSILU);
    let rc = unsafe {
        zkml_tv_bwd_dsilu_dev(
            d_gate,
            d_table_out,
            d_silu_prime,
            DSILU_TABLE_LEN,
            n,
            kp.pow2_frac,
            kp.pow2_cap,
            kp.frac_ok,
            kp.exp2,
            kp.format,
            stream,
        )
    };
    if _dp.attempt((rc == 0).then_some(())).is_none() {
        _dp.launch_failed_rc(rc);
        panic!("{SITE_BWD_DSILU}: zkml_tv_bwd_dsilu_dev failed (rc={rc}, n={n}; no host fallback)");
    }
}

/// Constant-flow device RoPE VJP (`cuda/tv/rope_vjp.cu`):
/// `grad_x[r, j] = c[r, j] * grad_y[r, j] + s[r, j ^ 1] * grad_y[r, j ^ 1]`.
///
/// No host fallback: panics if `cuda_kernels` is disabled, an operand is not
/// device-resident, or the CUDA kernel fails.
pub fn rope_vjp_dev(
    p: &mut GpuPipeline,
    c_dev: &DeviceResident<B>,
    s_dev: &DeviceResident<B>,
    grad_y: &DeviceResident<B>,
    rows: usize,
    cols: usize,
) -> DeviceResident<B> {
    let _g = crate::profile::scope(SITE_ROPE_VJP);
    let mut _dp = crate::gpu_dispatch::Probe::new(SITE_ROPE_VJP);
    assert!(rows > 0 && cols >= 2 && (cols & 1) == 0, "rope_vjp_dev: shape ({rows} x {cols}) must have even cols >= 2");
    let n = rows * cols;
    assert_eq!(c_dev.len(), n, "rope_vjp_dev: C shape mismatch");
    assert_eq!(s_dev.len(), n, "rope_vjp_dev: S shape mismatch");
    assert_eq!(grad_y.len(), n, "rope_vjp_dev: grad_y shape mismatch");

    #[cfg(feature = "cuda_kernels")]
    {
        let h_c = c_dev.device_handle().unwrap_or_else(|| {
            _dp.not_resident();
            panic!("{SITE_ROPE_VJP}: C table is not device-resident (no host fallback)");
        });
        let h_s = s_dev.device_handle().unwrap_or_else(|| {
            _dp.not_resident();
            panic!("{SITE_ROPE_VJP}: S table is not device-resident (no host fallback)");
        });
        let h_gy = grad_y.device_handle().unwrap_or_else(|| {
            _dp.not_resident();
            panic!("{SITE_ROPE_VJP}: grad_y is not device-resident (no host fallback)");
        });
        let mut rc: i32 = 0;
        let ptr = unsafe {
            zkml_tv_rope_vjp_alloc(
                h_c.dev_ptr(),
                h_s.dev_ptr(),
                h_gy.dev_ptr(),
                rows,
                cols,
                &mut rc as *mut i32,
            )
        };
        let gm = _dp
            .attempt(if ptr.is_null() {
                None
            } else {
                Some(crate::gpu_ntt::GpuMatrix::from_device_secret(ptr as usize, n))
            })
            .unwrap_or_else(|| {
                _dp.launch_failed_rc(rc);
                panic!("{SITE_ROPE_VJP}: zkml_tv_rope_vjp_alloc failed (rc={rc}, shape={rows}x{cols}; no host fallback)");
            });
        p.adopt_device(gm, Vec::new(), true)
    }

    #[cfg(not(feature = "cuda_kernels"))]
    {
        let _ = p;
        panic!("{SITE_ROPE_VJP}: requires --features cuda_kernels (no host fallback)");
    }
}

/// Enqueue-only constant-flow RoPE VJP into a caller-allocated device buffer.
///
/// # Safety
/// `d_c`, `d_s`, `d_grad_y`, and `d_grad_x` must be valid device pointers for
/// `rows * cols` `u64` words on stream `stream`.
#[cfg(feature = "cuda_kernels")]
pub unsafe fn rope_vjp_into_dev(
    d_c: *const u64,
    d_s: *const u64,
    d_grad_y: *const u64,
    rows: usize,
    cols: usize,
    d_grad_x: *mut u64,
    stream: *mut std::ffi::c_void,
) {
    let mut _dp = crate::gpu_dispatch::Probe::new(SITE_ROPE_VJP);
    let rc = unsafe { zkml_tv_rope_vjp_dev(d_c, d_s, d_grad_y, rows, cols, d_grad_x, stream) };
    if _dp.attempt((rc == 0).then_some(())).is_none() {
        _dp.launch_failed_rc(rc);
        panic!("{SITE_ROPE_VJP}: zkml_tv_rope_vjp_dev failed (rc={rc}, shape={rows}x{cols}; no host fallback)");
    }
}
