//! TV M1 prover pieces (author: Deepak Buddha). Spec: `TV_M1_SPRINT_SPEC.md`.
//!
//! `clip_prove`: A10, the global gradient norm and the branch-invariant clip
//! (spec 4.4), as a witness builder with its own relation checker.
//! `adamw_gpu`: A9, exact FP32 RNE AdamW GPU FFI and 15-op witness verifier.
//! `recast_a11_gpu`: A11, master FP32 to OCP E4M3 scaled-field re-cast GPU FFI.
//! `bwd_engine`: the backward witness, D-s mask book and 142 D-s units of the
//! composed M1 step proof (D25).
//! `opt_lean_pack_gpu`: Stage C.2 lean optimizer record GPU FFI (chunk pack,
//! chunk-16 gain tie, lookup leaves, gate check, R-SC3 scrub).
//! `rg_table_gpu`: Stage C.2 shared RG table GPU FFI (LogUp leaves, table
//! indices, multiplicities, the 2^25 table, R-SC3 scrub).
//! `b3_bzc_gpu`: Stage B.3 block zero-check, head pack and LogUp leaf GPU FFI.
//! `head_bwd_gpu`: the Stage B.3 `O_head_bwd` section of the chained step.
//! `layer_bwd_gpu`: the Stage B.3 Layer backward of 1 layer on the GPU.
//! `b3_layers_gpu`: the Stage B.3 Layer section of all 8 layers in the step.
//! `b8_inproc`: the in-process `0xB8` section with live `MR14` and `BR14`.
//! `b3_gemm_gpu`: the Stage B.3 scaled GEMM sum-check prover (degree 3/4).
//! `b3_fwd_extract`: the `0xB8` forward to `FwdWitness` exact extractor.

pub mod adamw_gpu;
pub mod b8_inproc;
#[cfg(all(feature = "field_k3", any(feature = "skel", feature = "test-support")))]
pub mod b3_fwd_extract;
#[cfg(feature = "field_k3")] pub mod b3_gemm_gpu;
#[cfg(feature = "field_k3")] pub mod b3_scatter_bridge;
#[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]
mod b3_dlogits_a17_gpu;
#[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]
pub mod b3_wgrad_run;
#[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]
pub mod b3_dgrad_run;
#[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]
pub mod b3_attention_numerator_run;
#[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]
pub mod b3_interlayer_run;
#[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]
pub(crate) mod b3_mlp_up_run;
#[cfg(feature = "field_k3")] pub mod b3_bzc_gpu;
#[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]
pub mod b3_layers_gpu;
#[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))] pub mod b3_bwd_gpu;
#[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]
pub mod bwd_engine;
#[cfg(unix)]
pub mod nano_m1_capture;
#[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]
pub mod head_bwd_gpu;
#[cfg(feature = "field_k3")] pub mod layer_bwd_gpu;
pub mod clip_prove;
#[cfg(feature = "field_k3")] pub mod deg5_zc_gpu;
#[cfg(feature = "field_k3")]
pub mod opt_lean_pack_gpu;
pub mod recast_a11_gpu;
#[cfg(feature = "field_k3")] pub mod rg_table_gpu;
pub mod scale_a17_gpu;
#[cfg(feature = "field_k3")]
pub mod b3_hn1_bridge;
