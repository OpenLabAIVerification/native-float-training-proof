//! THE FORWARD MODULE: one GPU forward per layer, in new files.
//!
//! The host forward in `resident/model/faithful_inference.rs` stays as the
//! separate-author reference. This module is behind one flag (`ZKML_FWDMOD`,
//! open profile only, refused by name under private weights).
//!
//! Authors (disjoint files): H harness = `mod.rs arena.rs refusal.rs
//! capture.rs scalars.rs step.rs compare.rs`; A attention half = `attn.rs` and
//! `cuda/1to1/fwdm_attn*.cu`; M MLP half and tail = `mlp.rs tail.rs red.rs`
//! and `cuda/1to1/fwdm_mlp*.cu fwdm_red.cu`.
//!
//! Contract (what A and M code against):
//! 1. Memory: `Alloc::{alloc_secret, alloc_public}` (arena.rs). No `cudaMalloc`
//!    in A or M. `plan` runs twice (sizing pass, then device pass), so it must
//!    not depend on device values.
//! 2. Refusals: `Alloc::site(name)` returns a `Site`; `io.refusal.slot(site)`
//!    is the `u32*` kernel argument. A kernel writes `failing index + 1`. H
//!    reads all words once at `finish()`.
//! 3. Stream: every `Op::run` only enqueues on `cx.stream`. No D2H, no
//!    stream or device sync inside an op.
//! 4. Capture: put regions in `io.cap` (`Field`, idx). Skip a field when
//!    `!Field::needed_in(phase)`.
//! 5. Scalars: a half writes its device words in its own `ScalarId` range;
//!    one D2H at `finish()` gives them back in `LayerOut::scalars`.
//! 6. Public exponents (`Fracs`) are public constants from `io.declared`,
//!    not computed from device data.

pub mod arena;
pub mod capture;
pub mod refusal;
pub mod scalars;

#[cfg(feature = "cuda_kernels")]
pub mod ffi;
#[cfg(feature = "cuda_kernels")]
pub mod hostref;
#[cfg(feature = "cuda_kernels")]
pub mod silu;
#[cfg(feature = "cuda_kernels")]
pub mod step;
#[cfg(feature = "cuda_kernels")]
pub mod weights;
// Module M (FWD4): MLP half and tail.
#[cfg(feature = "cuda_kernels")]
pub mod cast;
#[cfg(feature = "cuda_kernels")]
pub mod mlp;
#[cfg(feature = "cuda_kernels")]
pub mod mlp_half;
#[cfg(feature = "cuda_kernels")]
pub mod mlp_wire;
#[cfg(feature = "cuda_kernels")]
pub mod mlp_witness;
#[cfg(feature = "cuda_kernels")]
pub mod attn_witness;
#[cfg(feature = "cuda_kernels")]
pub mod tail;
#[cfg(feature = "cuda_kernels")]
pub mod mlpk;
#[cfg(feature = "cuda_kernels")]
pub mod hedge_cf;
#[cfg(feature = "cuda_kernels")]
pub mod red;
#[cfg(feature = "cuda_kernels")]
pub mod attn;

pub use arena::{Alloc, ArenaErr, Elem, Region, Sizer};
#[cfg(feature = "cuda_kernels")]
pub use arena::Arena;
pub use capture::{DevCapture, Field, Fracs, Refused};
pub use refusal::{Fired, RefusalWords, Site};
pub use scalars::{ScalarId, ScalarWords};

/// F0 initial forward (outside PROVE, no capture), F1 the P2 recompute, F2 the
/// P4 recompute.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    F0,
    F1,
    F2,
}

/// `ZKML_FWDMOD`: the module replaces the host forward of `faithful_inference.rs`.
pub fn fwdmod_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| zkml_reduction::runtime::flag("ZKML_FWDMOD"))
}

/// `ZKML_FWDMOD_COMPARE`: gate mode, the module runs beside the host forward and
/// every op output is compared with the host capture.
pub fn compare_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| zkml_reduction::runtime::flag("ZKML_FWDMOD_COMPARE"))
}

/// The module is open-profile only: lean capture and the SiLU gather branch on
/// values, so a hiding profile refuses it by name.
pub fn fwdmod_allowed(privacy_open: bool) -> Result<(), &'static str> {
    if privacy_open {
        Ok(())
    } else {
        Err("fwdmod: refused under private weights (open profile only)")
    }
}

/// Free device bytes the guard wants above the arena: ForwardRun::new refuses
/// below `arena + GUARD_BYTES` so the caller falls back to the serial order.
pub const GUARD_BYTES: usize = 2 << 30;

/// Max refusal sites per layer call (one u32 word each).
pub const MAX_SITES: usize = 256;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn hiding_refuses_by_name() {
        assert!(fwdmod_allowed(true).is_ok());
        assert!(fwdmod_allowed(false).unwrap_err().contains("private weights"));
    }
}
