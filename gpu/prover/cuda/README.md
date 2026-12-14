# GPU Kernel Directory and File Map

This directory holds all CUDA kernels compiled by `../build.rs` for NVIDIA H100 (`sm_90`). Most folder names (`1to1`, `c2p`, `e1ft`, `fasr`, `fasr_gen`, `fasr_s2a3`, `kattn`, `wit`, `tv`) come from the FASR GPU inference base (our November trunk) and sprint shorthand; we kept the original directory paths unchanged so `build.rs`, cross-folder `#include` directives (`../fasr/gl64.cuh`, `../fasr_gen/ext3.cuh`), and the archived `PINS.sha256` checksums stay exact without uncompiled path edits. Uncompiled mutant patches and scratch test vectors were pruned so every `.cu`/`.cuh` file here is actively compiled or `#include`d.

Our training-specific kernels live in [`tv/README.md`](tv/README.md) (`24` files; `tv` stands for training verification). Every other folder here belongs to the shared Goldilocks, `GF(p^3)`, Ozaki-I GEMM, LogUp-GKR, and WHIR `C2'` prover base.

## Subdirectory map (`9` folders)

| Folder | Plain-English Meaning | Files | Origin | What It Does |
| --- | --- | ---: | --- | --- |
| [`tv/`](tv/README.md) | Training verification kernels | `24` | New (training) | All 16 constant-flow backward, scaling, recast, clip, and AdamW optimizer kernels plus standalone KAT harnesses (`0` spills across all 16 files; `64/64` 4-tool sanitizer PASS) |
| `1to1/` | 1-to-1 GPU port of inference primitives | `92` | Shared base | Device memory pool (`s2pool.cu`), `GF(p^3)` transcript/mailbox ops, cast blocks, and 1-to-1 device twins of the CPU forward prover |
| `c2p/` | `C2'` polynomial commitment scheme | `10` | Shared base | WHIR-family `C2'` prover driver (`c2p_api.cu`, `c2p_driver.cuh`), fused radix-16 NTT + BLAKE3 Merkle commit, masked sum-check, and multi-point openings |
| `e1ft/` | Streamed fraction-tree LogUp-GKR | `4` | Shared base | GPU fraction-tree (`FT`) layers (`e1_ft.cu`, `ft_gpu.cu`, `ft_ragged.cu`, `blake3.cuh`) for lookup arguments |
| `kattn/` | Kernelized integer attention | `3` | Shared base | Fused integer attention witness kernels (`kattn_s1.cu`, `kattn_av.cuh`, `kattn.h`) |
| `fasr/` | Core field and BLAKE3 headers | `5` | Shared base | Canonical Goldilocks (`gl64.cuh`), BLAKE3 (`blake3.cuh`, `b3par.cuh`), and transcript headers (`tx.cuh`, `txs.cuh`) |
| `fasr_gen/` | Generated `GF(p^3)` headers | `2` | Shared base | Cubic extension field arithmetic (`ext3.cuh`) and `gl64.cuh` included by `c2p/` |
| `fasr_s2a3/` | Stage-2 `GF(p^2)` header | `1` | Shared base | Quadratic extension arithmetic header (`ext2.cuh`) |
| `wit/` | On-device witness staging | `1` | Shared base | Wide-exponent witness staging kernel (`wx_exp.cu`) |

## Top-level files in `prover/cuda/` (`27` files)

### Shared headers, memory pool, and host/profiling shims
- `devpool.h`: force-included via `nvcc --pre-include` on every compiled library `.cu` to route `cudaMalloc`/`cudaFree`/`cudaMemset` through the scrubbed device pool (`1to1/s2pool.cu`).
- `goldilocks.cuh`: device-side Goldilocks base field `GF(p)` (`p = 2^64 - 2^32 + 1`) and `GF(p^2)` arithmetic.
- `ext_field.cuh`: selects the build's challenge extension field (`GF(p^2)` default, or `GF(p^3)` when `build.rs` sets `ZKML_FIELD_K3`).
- `quantize_core.cuh`: shared integer quantization helpers used by `cast_quantize.cu` and `fwd3_silu.cu`.
- `host_xfer.cu`: pinned host-to-device and device-to-host staging copies (no GPU kernels).
- `nvtx_shim.c`: lightweight NVTX3 marker shim for `nsys` profiling without extra Rust crates.

### Exact integer Ozaki-I GEMM
- `ozaki_operand_planes.cu`: decomposes device-resident field matrices into signed int8 operand planes without host copies.
- `ozaki_int8_gemm.cu`: inner `int8 x int8 -> int32` limb-pair GEMM on Hopper tensor cores (`K < 2^17` exact integer accumulation).
- `ozaki_recombine.cu`: recombines int32 plane products back into Goldilocks field elements on device.

### NTT, Merkle trees, and hashing
- `goldilocks_ntt.cu`: forward NTT over Goldilocks for Reed-Solomon encoding.
- `port_ntt16.cu`: radix-16 DIF NTT encoding and in-place bit reversal matching `c2p/c2p_ntt16.cuh`.
- `keccak_merkle.cu`: device-side Keccak-256 Merkle tree builder.
- `sha256_batched.cu`: single-launch multi-message SHA-256 for batched transcript absorption.

### Sum-check, restriction, and LogUp-GKR reductions
- `gl2_restrict.cu`: base-matrix times extension-vector GEMV used across sum-check reductions.
- `gl2_sumcheck.cu`: degree-2 product sum-check over device-resident extension buffers.
- `gl2_sumcheck3.cu`: degree-3 product sum-check (`Sum_x f(x)*g(x)*h(x)`) on device.
- `gl2_ftree_layer.cu`: fused LogUp-GKR fraction-tree layer sum-check kernel.
- `gl2_ext_ops.cu`: device-side extension-field linear algebra ops keeping reductions resident on GPU.

### Forward-pass resident witness ops
- `cast_quantize.cu`: on-device dyadic cast and requantization witness generator.
- `expand.cu`: small-alphabet table expansion (`out[i] = table[indices[i]]`) for quantized operands.
- `fwd3_silu.cu`: on-device SiLU table gather witness matching the CPU forward reference.
- `rope_apply.cu`: on-device RoPE application witness over Goldilocks.
- `wide_decompose.cu`: integer digit decomposition and recomposition using shifts and masks only.
- `wide_exp.cu`: wide-softmax exponent recombination witness on device.
- `resident_attn_ops.cu`: non-GEMM attention witness ops on device.
- `resident_mlp_ops.cu`: non-GEMM SwiGLU MLP witness ops on device.
- `resident_field_ops.cu`: general device-to-device field helpers for the resident spine.

## How these kernels are built and checked

`../build.rs` compiles every listed `.cu` file with `-gencode=arch=compute_90,code=sm_90 --pre-include=cuda/devpool.h -DFASR_E3_PTX=1 --device-c` when `ZKML_CUDA_ARCH=sm_90` and feature `cuda_kernels` are enabled (via `bash ../../scripts/build.sh`). To run `--strict` constant-flow SASS taint (`lib` and `prod` forms) plus `4/4` `compute-sanitizer` across all 16 training kernel files in `cuda/tv/`, run `bash ../../scripts/run_taint_sanitizer.sh`.

For file-by-file documentation of all 24 training kernel files and harnesses, see [`tv/README.md`](tv/README.md).
