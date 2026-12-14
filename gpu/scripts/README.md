# Build, Prove, Verify, and Profiling Scripts

This folder holds the operational entry points for building binaries, running proved training steps, checking verification diagnostics, running CPU and GPU test suites, profiling with `nsys`/`ncu`, and running CUDA taint plus `compute-sanitizer` gates.

## Navigating this directory

```text
scripts/
├── README.md                  This guide
├── run_tests.sh               Step 0 (laptop) or GPU unit/integration tests (--cpu | --gpu | --all)
├── build.sh                   Step 2: builds prover and zero-prover verifiers (sm_90) + SHA256SUMS.txt
├── run_m1_m2.sh               Registers a run, proves every step, verifies the archives, and records VRAM
├── run_forgeries.sh           Legacy verifier diagnostics with honest and negative controls
├── profile_nsys_ncu.sh        Step 7a: runs nsys kernel-union GPU busy and/or ncu roofline capture
├── run_taint_sanitizer.sh     Step 7b: runs 16-file SASS taint + 4/4 KAT & composed sanitizer + Arm P
├── lint_stdout_recipe.py      Checks prover/verifier stdout for leaked secret keys and recipe diffs
├── lint_results_bundle.py     Checks the saved digests and logs in a results bundle
└── internal/
    └── cuda_taint_sweep.sh    Internal per-file CUDA taint/KAT/sanitizer driver called by run_taint_sanitizer.sh
```

Install the toolchains and the Python environment first: [`../README.md#requirements-and-setup`](../README.md#requirements-and-setup). Activate `.venv` before you run any script.

## Exact execution order

1. **CPU checks (`run_tests.sh --cpu`).** Runs script tests, the historical log lint, data and model smoke checks, K1 PyTorch tests, the public schema crate tests, and selected standalone verifier binary and integration tests. The wrapper omits the `zkml-reduction` library tests and the opt-in saved-archive CLI regression. Some full-suite tests require fixtures that this checkout does not include.
2. **Build on H100 (`build.sh`):** compiles `zkml-verifier`, `tv_m2_verify`, `tv_opt19_verify`, `zkml_verify_file`, `tv_f8_m2_prove`, and `tv_opt19_prove` with `ZKML_CUDA_ARCH=sm_90` and records `SHA256SUMS.txt`. Pass `--profile release` for timed runs or `--profile mutants` for faster iterative rebuilds. Pass `--cpu-verifiers-only` to build only the CPU verifiers on any host.
3. **Prepare inputs:** run `setup_data.py` and `setup_model.py` from [`../experimental_setup/README.md`](../experimental_setup/README.md).
4. **Register, prove and verify (`run_m1_m2.sh`).** The local wrapper records the approved packed dataset, batch schedule and prover-proposed starting optimizer-state root before the first forward pass. The prover retains every `.tvf8` archive. The standalone CPU verifier checks them with `--f8-epoch` against that registration. The script samples GPU memory every 200 ms into `vram.csv` and lints `prove.out` and `v_chain.out` separately.
5. **Legacy control diagnostics (`run_forgeries.sh`).** The wrapper exercises the single-step and two-step verification interfaces using a finished M2 run. Its aggregate verdict can count a verifier error or an acceptance with a mismatched receipt as a refusal. Treat a negative control as confirmed only when the standalone verifier explicitly reports the expected refusal. See the [saved-archive regression](../verifier/README.md#registered-verification-and-historical-replay) for coverage of the registered path.
6. **Profile (`profile_nsys_ncu.sh`):** `--mode nsys` profiles 1 step with Nsight Systems and merges kernel intervals from `cuda_gpu_trace` to compute exact kernel-union GPU busy (`NSYS_BUSY.txt`); `--mode ncu` captures a targeted Nsight Compute roofline report (`--ncu-kernel "tv_.*"`).
7. **CUDA constant-flow and sanitizer gates (`run_taint_sanitizer.sh`):** runs `internal/cuda_taint_sweep.sh` over all `16` `prover/cuda/tv/*.cu` files (`lib` and `prod --device-c` `--strict` SASS taint plus `4/4` `compute-sanitizer` on every standalone KAT harness), then runs composed-binary `memcheck`, `synccheck`, and the `0xa5`/`0x3c` memory-poison pair across all three device pools.

## Standalone verification tools

- `target/release/tv_m2_verify --f8-epoch ./artifacts/run_m2 --registration ./verifier-registration/nano-m2.reg` verifies every step on CPU against the saved registration. The registration must come from outside the proof directory. Every step must use `TVF8STPB` with `TVOPT19v5`.
- `--f8-replay-epoch` checks supported historical archives against a separately supplied start root and, when supplied, a dataset root. Its `EPOCH RETROSPECTIVE REPLAY` result covers the historical archive rules.
- `--f8-inspect-chain` checks two `.f8stm` files and reports `METADATA ONLY`. Registered verification requires the full set of `.f8stm` statements and `.tvf8` archives, plus the separate registration.
- `python3 scripts/lint_stdout_recipe.py --self-test` tests `29` positive deny rules and `11` negative allow rules. Run it on one log per call (`prove.out` and `v_chain.out` separately) so step counters do not repeat.
- `python3 scripts/lint_results_bundle.py --bundle-dir experimental_results/02_proved_training_h100_sxm` runs eight consistency checks on the archived measurement logs. Cryptographic verification requires the original proof archives and the standalone verifier.

## Run with an independent registration

Run from `gpu/` with `APPROVED_TRAIN_SHA256` set to the lowercase SHA-256 of the approved `train.bin` from your data preparation record. The local wrapper coordinates both processes under one operator. For independent registration, the registrar controls the approved data digest, reviews the prover's proposed start before training and retains a separate copy of the registration. The verifier checks the first step against that proposed root. The origin of the starting weights, including whether they came from the public seed-42 initializer, remains outside the proof.

```sh
mkdir -p ./verifier-registration
bash scripts/run_m1_m2.sh \
  --steps 2 \
  --model-dir ./artifacts/model \
  --data ./artifacts/data/train.bin \
  --approved-train-sha256 "$APPROVED_TRAIN_SHA256" \
  --registration-out ./verifier-registration/nano-m2.reg \
  --out ./artifacts/run_m2
```

Profiling and single-archive controls still use the standalone step verifier. Their logs describe those individual checks. Use the registered epoch verdict to check consistency with the approved start root, batch schedule, and continuity for the entire registered run.

See [`../experimental_results/README.md`](../experimental_results/README.md) to compare your run against our recorded H100 numbers.
