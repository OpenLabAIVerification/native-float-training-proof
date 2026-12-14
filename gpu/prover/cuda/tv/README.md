# Training Verification CUDA Kernels (`cuda/tv`)

This folder holds all `16` production constant-flow CUDA kernels written for verifiable training (`tv` stands for training verification), plus `5` standalone KAT harness files and `3` helper scripts. Every production kernel here compiles for Hopper (`sm_90`) via `../../build.rs` with zero register spills, zero local or stack memory, and zero secret-dependent branches (`15/16` files report `0/0/0/0/0/0/0` across `branch/spill/index/guard/varlat/unresolved/undecoded` under `sass_taint.py --strict`; `rg_table.cu` carries the single documented `OC6` GPU atomic multiplicity index `index = 2`). All `16` standalone harnesses pass `memcheck`, `synccheck`, `racecheck`, and `initcheck` (`64/64` runs, `0` errors; logs in [`../../../experimental_results/02_proved_training_h100_sxm/`](../../../experimental_results/02_proved_training_h100_sxm/README.md)).

We kept the directory name `cuda/tv/` instead of renaming it so `../../build.rs` stays untouched and matches the archived `PINS.sha256` digests from our H100 freeze.

## Backward pass and gradient kernels (`9` production files)

- `b3_bwd_wit.cu`: integer backward witness builder (12 pure-integer constant-flow kernels including branchless `tv_b3w_i64gl_order_k` for `< 2^62` field embedding and `OP_FRAC_MAX = 16`); self-contained `#ifdef TV_B3_BWD_WIT_MAIN` KAT (`14.79M` checks).
- `bwd_cast_b3.cu`: exact integer E4M3 backward cast packer and verifier over `O1` columns; self-contained `#ifdef TV_BWD_CAST_B3_MAIN` KAT (`110.1M` checks).
- `bwd_norm_b3.cu`: per-128-token-block RNE normalizer and `62 - sh` norm-cap guard (`3`-limb `N9`/`N10`/`N11` support, R-SC3 device scrub); self-contained `#ifdef TV_BWD_NORM_B3_MAIN` KAT (`169` checks).
- `bwd_o2_cast_y.cu`: packs backward cast `O2` table columns and lookup witnesses; self-contained `#ifdef TV_BWD_O2_CAST_Y_MAIN` KAT (`78` checks).
- `b3_bzc_gpu.cu`: device-side block zero-check prover, transcript chain, and LogUp leaf packers for `B3-H` (head) and `B3-L` (layers); self-contained `#ifdef TV_B3_BZC_MAIN` KAT (`94` checks).
- `bwd_dsilu.cu`: constant-flow SiLU derivative (`dSiLU`) table lookup witness on device; tested by `bwd_dsilu_harness.cu` (`527,485` checks).
- `rope_vjp.cu`: constant-flow inverse RoPE rotation (`R^T`) VJP over canonical Goldilocks words; tested by `rope_vjp_harness.cu` (`278,636` checks).
- `ce_grad.cu`: constant-flow masked cross-entropy gradient and shifted target one-hot builder (masks final row `S - 1`); tested by `ce_grad_harness.cu` (`6` checks).
- `scatter_add.cu`: deterministic tied-embedding gradient scatter-add via bitonic sort by `(token_id, pos)`; tested by `scatter_add_harness.cu` (`8` checks).

## Optimizer, clipping, scaling, and recast kernels (`7` production files)

- `fp32_rne.cu`: bit-exact integer FP32 round-to-nearest-even gadgets (mul, add, div, sqrt, `CastIn`, global L2 clip `A10`, and AdamW update `A9` with zero float instructions); tested by `fp32_rne_harness.cu` (`6.49M` checks).
- `scale_a17.cu`: division-free power-of-2 FP8 scale computation and `12`-binade floor clamp (`[-126, 126]`) exact across all `2^31` FP32 magnitudes; self-contained `#ifdef TV_SCALE_A17_HARNESS` KAT (`134.2M` checks).
- `recast_a11.cu`: constant-flow master FP32-to-OCP-E4M3 recast witness and bracket check (`A11`); self-contained `#ifdef TV_RECAST_A11_MAIN` KAT (`7,829` checks).
- `opt_lean_pack.cu`: packs the `19`-chunk `(28, 6)` optimizer records, lookup leaves, `A17` pack checks, and `GainFrozen` rows on device; self-contained `#ifdef TV_A17_PACK_MAIN` KAT (`81,965` checks).
- `deg5_zc.cu`: streaming degree-5 masked zero-check prover for the `opt19` chunk circuit (`66` kernels, `0` spills); self-contained `#ifdef TV_DEG5_ZC_MAIN` KAT (`1,373` checks).
- `rg_table.cu`: shared 24-bit range/tuple lookup table and LogUp leaf builder for `opt19` (`79` kernels, `0` spills, documented `OC6` atomic multiplicity `index = 2`); self-contained `#ifdef TV_RG_TABLE_MAIN` KAT (`64` checks).
- `bwd_otail_lin.cu`: `opt19` `O_tail` cast-exponent bridge and linear-claim accumulator kernels; self-contained `#ifdef TV_BWD_OTAIL_LIN_MAIN` KAT (`83` checks).

## Standalone harnesses and helper scripts (`8` files)

- `bwd_dsilu_harness.cu`, `ce_grad_harness.cu`, `fp32_rne_harness.cu`, `rope_vjp_harness.cu`, `scatter_add_harness.cu`: paired standalone KAT, poison-fill, and forgery harnesses for the 5 kernels above that do not embed their own `main()`.
- `build.sh`: compiles one standalone `cuda/tv/<kernel>_harness.cu` binary on an `sm_90` host.
- `gate.sh`: runs the KAT byte gate and SHA-256 pin check on one compiled harness binary.
- `mutants.sh`: applies planted single-line mutations from a caller-supplied `TV_MUTANTS_FILE` and verifies that the harness fails on every mutant.

## Running taint and sanitizer checks

From the `gpu/` root on an H100 (`sm_90`) host, run the automated 16-file sweep:

```bash
bash scripts/run_taint_sanitizer.sh \
  --work ./artifacts/taint_san \
  --phase taint   # or --phase kat, or --phase all (with --model-dir and --data)
```

For the full `prover/cuda/` map (including inherited base folders), see [`../README.md`](../README.md).
