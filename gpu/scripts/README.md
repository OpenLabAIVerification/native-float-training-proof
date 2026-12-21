# Build, Prove, Verify, and Profiling Scripts

This folder holds the operational entry points for building binaries, running proved training steps, checking verification diagnostics, running CPU and GPU test suites, profiling with `nsys`/`ncu`, and running CUDA taint plus `compute-sanitizer` gates.

## Navigating this directory

```text
scripts/
├── README.md                  This guide
├── run_tests.sh               Step 0 (laptop) or GPU unit/integration tests (--cpu | --gpu | --all)
├── build.sh                   Step 2: builds prover and zero-prover verifiers (sm_90) + SHA256SUMS.txt
├── run_m1_m2.sh               Registers a run, proves every step, verifies the archives, and records VRAM
├── run_forgeries.sh           Honest and negative controls for a registered M2 run
├── check_nano_boundaries.py   Replays the private one-step H100 control and two mismatches
├── profile_nsys_ncu.sh        Step 7a: runs nsys kernel-union GPU busy and/or ncu roofline capture
├── run_taint_sanitizer.sh     Step 7b: runs 16-file SASS taint + 4/4 KAT & composed sanitizer + Arm P
├── lint_stdout_recipe.py      Checks prover/verifier stdout for leaked secret keys and recipe diffs
├── lint_results_bundle.py     Checks the saved digests and logs in a results bundle
├── compare_nano_m1.py         Compares captured values with the independent reference
├── test_compare_nano_m1.py    Offline comparison regressions
├── test_control_receipts.py   Offline receipt checks for run_forgeries.sh
└── internal/
    └── cuda_taint_sweep.sh    Internal per-file CUDA taint/KAT/sanitizer driver called by run_taint_sanitizer.sh
```

Install the toolchains and the Python environment first: [`../README.md#requirements-and-setup`](../README.md#requirements-and-setup). Activate `.venv` before you run any script.

## Exact execution order

1. **CPU checks (`run_tests.sh --cpu`).** Run the offline Nano reference, capture comparison, control receipt and log tests, setup smoke checks, K1 unit tests and schema tests. Selected Rust library tests cover both default and training feature builds, registration, step and optimizer format pairs, and the [environment flags](../prover/FLAGS.md). The wrapper also runs standalone verifier binary and integration tests. The full checkout adds release hygiene, the tracked source scan and an FP8 fixture comparison. Private archive checks remain opt-in.
2. **Build on H100 (`build.sh`):** compiles `zkml-verifier`, `tv_m2_verify`, `tv_opt19_verify`, `zkml_verify_file`, `tv_f8_m2_prove`, and `tv_opt19_prove` with `ZKML_CUDA_ARCH=sm_90` and records `SHA256SUMS.txt`. Pass `--profile release` for timed runs or `--profile mutants` for faster iterative rebuilds. Pass `--cpu-verifiers-only` to build only the CPU verifiers on any host.
3. **Prepare inputs:** run `setup_data.py` and `setup_model.py` from [`../experimental_setup/README.md`](../experimental_setup/README.md).
4. **Register, prove and verify (`run_m1_m2.sh`).** The local wrapper records the approved packed dataset, batch schedule and prover-proposed starting optimizer-state root before the first forward pass. The prover retains every `.tvf8` archive. The standalone CPU verifier checks them with `--f8-epoch` against that registration. The script samples GPU memory every 200 ms into `vram.csv` and lints `prove.out` and `v_chain.out` separately.
5. **Registered controls (`run_forgeries.sh`).** Supply the retained registration from step 4. The wrapper first verifies the two honest steps, their handoff and the approved training data digest. It requires an explicit refusal at the intended check for each negative control. Each invocation writes a private `controls.XXXXXX/controls.log` under the run directory.
6. **Profile (`profile_nsys_ncu.sh`):** `--mode nsys` profiles 1 step with Nsight Systems and merges kernel intervals from `cuda_gpu_trace` to compute exact kernel-union GPU busy (`NSYS_BUSY.txt`); `--mode ncu` captures a targeted Nsight Compute roofline report (`--ncu-kernel "tv_.*"`).
7. **CUDA constant-flow and sanitizer gates (`run_taint_sanitizer.sh`):** runs `internal/cuda_taint_sweep.sh` over all `16` `prover/cuda/tv/*.cu` files (`lib` and `prod --device-c` `--strict` SASS taint plus `4/4` `compute-sanitizer` on every standalone KAT harness), then runs composed-binary `memcheck`, `synccheck`, and the `0xa5`/`0x3c` memory-poison pair across all three device pools.

## Standalone verification tools

- `target/release/tv_m2_verify --f8-epoch ./artifacts/run_m2 --registration ./verifier-registration/nano-m2.reg` verifies every step on CPU against the saved registration. The registration must come from outside the proof directory. Every step must use `TVF8STPC` with `TVOPT19v5`.
- `--f8-replay-epoch` checks supported historical archives (including `TVF8STPB`) against a separately supplied start root and, when supplied, a dataset root. Its `EPOCH RETROSPECTIVE REPLAY` result covers the historical archive rules.
- `--f8-inspect-chain` checks two `.f8stm` files and reports `METADATA ONLY`. Registered verification requires the full set of `.f8stm` statements and `.tvf8` archives, plus the separate registration.
- `python3 scripts/lint_stdout_recipe.py --self-test` tests the deny and allow rules. Run it on one log per call (`prove.out` and `v_chain.out` separately) so step counters do not repeat.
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

For controls, pass the same independent registration and the same approved inputs.

```sh
bash scripts/run_forgeries.sh \
  --run-dir ./artifacts/run_m2 \
  --registration ./verifier-registration/nano-m2.reg \
  --model-dir ./artifacts/model \
  --data ./artifacts/data/train.bin
```

The H100 suite checks 13 rejection cases across nine classes. The recast control
uses the same changed weight in the forward and backward passes, so the
optimizer must catch the mismatch with the original master weights. The
model-swap control reuses that proof with the same batch and scales to
isolate the model commitment check. An earlier refusal fails the control.

Use the registered epoch verdict for the complete run. Individual control
receipts describe the specific steps or handoffs they check. The optional
S6 regression also requires both `TV_M2_F8_S6_FIXTURE_DIR` and
`TV_M2_F8_S6_REGISTRATION`. Retain the registration outside the run directory.

### Registered M2 boundary regressions

The [two CPU regressions](../verifier/zkml-reduction/src/nano_boundary_tests.rs)
use the original H100 proofs and a separately retained registration. They
test the masked final row and the connection between the backward pass and
the optimizer. Run from `gpu/`, with `TV_M2_NANO_CURRENT_FIXTURE` pointing
to a private directory containing `m2.registration` and `m2/`. Each of
`step0001` and `step0002` needs its `.f8stm` and `.tvf8` file in `m2/`.
Use `--out .../m2` when preparing that layout or point `m2` at the
existing proof directory. Keep the registration outside that directory.

```bash
cargo test --release --locked -p zkml-reduction --features field_k3,stmt_dev \
  --test registered_nano_archives -- --ignored current_nano_archive_is_accepted_as_registered
cargo test --release --locked -p zkml-reduction --features field_k3,stmt_dev \
  --lib nano_boundary_tests:: -- --ignored --test-threads=1
```

The first command checks the saved run with the standalone verifier. The
second verifies the honest chain before checking each mismatch separately
in steps 1 and 2. It changes one expected value or slot in the test build.
A crash, an earlier failure or an unrelated refusal fails the regression.
These checks require no GPU and write no proof files.

### One-step H100 boundary regressions

Use [`check_nano_boundaries.py`](check_nano_boundaries.py) to replay three
independently registered one-step archives on CPU. The private fixture
directory must contain `canonical/`, `row255/` and `gate_order/`. Each
contains its own `initial.registration` and a `proof/` directory with
`step0001.f8stm` and `step0001.tvf8`. Keep these files outside the checkout.
The standard prover produces only the valid case.

```bash
python3 scripts/check_nano_boundaries.py \
  --verifier target/release/tv_m2_verify --fixtures "$NANO_BOUNDARY_FIXTURES"
```

The script uses the same standalone verifier for all three cases. It checks
the registration and then verifies each step directly with the registered
input pins. It requires the valid proof to pass and both mismatches to
fail at their [expected openings](../experimental_results/05_registered_nano_m2_stpc/README.md#one-step-h100-boundary-regressions).
It prints only the verdicts. The fixtures and test producers are private.

See [`../experimental_results/README.md`](../experimental_results/README.md) to compare your run against our recorded H100 numbers.
