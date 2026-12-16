# Llama Nano 8M experimental results

[Experiment 05](05_registered_nano_m2_stpc/README.md) verifies two
registered `TVF8STPC` proofs and the checkpoint handoff. The
[M1 numerical comparison in experiment 04](04_registered_nano_m1_m2/README.md)
compares the captured words of one earlier `TVF8STPB` step with a CPU
reference.

The earlier development proofs in experiment 02 used a verifier built with test support and prover-supplied expectations. To check the saved logs for consistency, run `python3 scripts/lint_results_bundle.py --bundle-dir experimental_results/02_proved_training_h100_sxm` from `gpu/`. See [`../README.md#terms`](../README.md#terms) for term definitions.

## Navigating the experiments

Each numbered experiment folder below has its own README explaining the setup, key findings, and every file inside.

- [`01_baseline_without_proving/README.md`](01_baseline_without_proving/README.md) reports 36 K1 co-design runs and 12 K1-8 exact-backward runs across TinyStories and FineWeb-Edu. The 488-step PyTorch runs compare FP8 with BF16 and record zero integer wraps.
- [`02_proved_training_h100_sxm/README.md`](02_proved_training_h100_sxm/README.md) records historical `--release` H100 SXM measurements, a 25-step stability run with four retained archives, control outcomes, and CUDA profiling and checks.
- [`03_full_batch_8192_scaling_study/README.md`](03_full_batch_8192_scaling_study/README.md): Architecture study and 1-hour H100 kill test validating 32-micro-batch (`S = 8,192`) exact integer gradient accumulation, single joint `O_end` openings, VRAM headroom, and `8x` H100 full-epoch cost projections.
- [`04_registered_nano_m1_m2/README.md`](04_registered_nano_m1_m2/README.md) records the 11 December M1 comparison, the 12 December CPU checks of the saved `TVF8STPB` archives, and the remaining source-provenance gap.
- [`05_registered_nano_m2_stpc/README.md`](05_registered_nano_m2_stpc/README.md) records the 15 December H100 run and registered CPU verification of both `TVF8STPC` steps.

## Summary comparison

| Experiment | What It Tests | Key Measured Result | Where to Look |
| --- | --- | --- | --- |
| `01_baseline_without_proving` | Exact recipe accuracy without prover (`488` steps x `8,192` tok, 3 seeds) | Clamped E4M3 (`K1-7`) lands `-0.26%` vs BF16 on TinyStories and `-0.01%` on FineWeb-Edu (`0` wraps, `0` sat); exact integer backward (`K1-8` v2.7) lands `+1.025%` FineWeb / `+1.743%` TinyStories | [`01_baseline_without_proving/README.md`](01_baseline_without_proving/README.md) |
| `02_proved_training_h100_sxm` | Historical development `0xF9` measurements and CUDA checks | `44.4 s/step` (`~51.6 MB`), `95.4 s` 2-step prove / `5.68 s` verify, `68,951 MiB` (`67.3 GiB`) in-process peak (`59.7 GiB` 200 ms sample), 25 prover-launched step checks with 4 retained archives and `0 MiB` steady-state growth, `23.44%` `nsys` busy, `16/16` taint `0` spills, `64/64` KAT sanitizer `0` errors | [`02_proved_training_h100_sxm/README.md`](02_proved_training_h100_sxm/README.md) |
| `03_full_batch_8192_scaling_study` | Scaling from `S = 256` to full `S = 8,192` (`32 x 256`) for 488-step epoch | `0/9.70M` integer wraps (`6.08` bits margin to `2^62`), `0/8.65M` FP32 diffs vs 1-shot (vs `65.4%` naive FP32 error), `1` joint `O_end` `62 ms`/`5 ms` (`4/4` neg controls refused), `67.3 GiB` peak, `~3,750` LoC scope | [`03_full_batch_8192_scaling_study/README.md`](03_full_batch_8192_scaling_study/README.md) |
| `04_registered_nano_m1_m2` | One 256-token numerical comparison and historical `TVF8STPB` verification | `859/859` M1 boundaries, 139,942,987 words, zero differences. `1/1` M1 proof and `2/2` M2 proofs verified under the rules then in force | [`04_registered_nano_m1_m2/README.md`](04_registered_nano_m1_m2/README.md) |
| `05_registered_nano_m2_stpc` | Registered `TVF8STPC` verification of two H100 updates | `2/2` proofs and `6/6` handoff checks passed. Each step covered the masked loss row, all five operand grids and all 342 backward GEMM claims | [`05_registered_nano_m2_stpc/README.md`](05_registered_nano_m2_stpc/README.md) |
