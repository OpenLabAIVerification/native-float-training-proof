# Verifiable GPU Training for Llama Nano 8M

This directory holds our GPU-resident verifiable training stack for Llama Nano 8M (an 8.66M-parameter Llama 3.2 model) on NVIDIA H100 (`sm_90`). Everything needed to provision a GPU, compile the prover and standalone verifier, generate datasets and initial weights, run the PyTorch baseline without proving, prove and verify chained training steps, run verification checks, and profile kernels lives here.

The standalone CPU verifier accepted both steps of the
[15 December H100 run](#latest-h100-validation) and verified their
checkpoint handoff. Registered verification requires `TVF8STPC` and
`TVOPT19v5` for every step. The earlier `TVF8STPB` proofs remain available
for historical replay.

## Terms

| Term | Meaning |
| --- | --- |
| `0xF9` / `0xB9` | Development step design (`0xF9`) and inner forward-plus-backward design (`0xB9`) using declared weight fractions (`9 + s_T`) and one shared model commitment `MR14` |
| `M1` / `M2` | `M1` is one full proved training step (forward, loss, backward, clip, AdamW, recast); `M2` is a 2-step chain linked across two distinct batches |
| `MR14` / `BR14` / `OR14` | The three step-end WHIR `C2'` commitments holding E4M3 model weights (`MR14`), backward integer gradients (`BR14`), and FP32 master weights plus AdamW moments carried across steps (`OR14_out(t) == OR14_in(t + 1)`) |
| `O_end` | The proof-end batched opening that opens deferred claims on `MR14`, `BR14`, and `OR14` |
| `H_D` | Registered dataset Merkle root; each step opens its batch digest at a distinct slot index |
| `A17` | Deterministic power-of-2 FP8 scale rule (`ceil(log2(amax / 448))`, clamped to 12-binade spread); weight `A17` in `[-9, 126]` is proved in-proof by `opt19` |
| `B3-L` / `B3-H` | Exact integer E4M3 backward proof sections for the 8 transformer layers (`B3-L`) and the output head/loss (`B3-H`) |
| `OC6` | Open condition for the 2 GPU atomic multiplicity increments (`index = 2`) in `prover/cuda/tv/rg_table.cu` |
| `Arm P` | Memory-poison gate running the composed prover with `0xa5` and `0x3c` fills across all three device pools (`OZAKI`, `AK3`, `DEVPOOL`) to catch uninitialized reads |
| `TV-C01` / `C04` / `C11` | `C01` tracks the legacy v4 header query count `342`. `C04` tracks scale selection, including exact dlogits and `gnf` checks introduced in `TVF8STP7` and `TVF8STPA`, respectively. `C11` tracks the open two-opening privacy argument. |
| `K1-7` / `K1-8` | Clean-room PyTorch recipe baselines without proving: `K1-7` is 12-binade clamped E4M3 (`max_k - 6`); `K1-8` emulates the full integer forward and backward prover |

![End-to-end run sequence from laptop CPU checks to H100 proving and profiling](docs/figures/workflow_deploy_to_verify.svg)

Start with [Requirements and setup](#requirements-and-setup), then follow the [Exact run sequence](#exact-run-sequence).

## Navigating this directory

Every folder below has its own README explaining its files and commands.

- [`deploy/README.md`](deploy/README.md): Interactive GPU setup wizard (`deploy_wizard.sh`) for RunPod, Scaleway, an existing SSH H100 box, or a local GPU, plus bootstrap helpers and a `14.6x` deterministic `nvcc` object cache.
- [`experimental_setup/README.md`](experimental_setup/README.md): Model configuration (`model_config.json`), deterministic TinyStories/FineWeb/synthetic data and model generators (`setup_data.py`, `setup_model.py`), and the PyTorch baseline without proving (`baseline/`).
- [`scripts/README.md`](scripts/README.md): One-command wrappers to build binaries, run 1-step, 2-step, or 25-step proofs, inspect historical verification checks, run CPU or GPU test suites, profile with `nsys`/`ncu`, and run SASS taint plus `4/4` `compute-sanitizer`.
- [`experimental_results/README.md`](experimental_results/README.md) groups the registered M2 run, the earlier M1 comparison, the baseline without proving, and historical H100 performance and scaling measurements.
- [`prover/README.md`](prover/README.md): GPU prover package and workspace layout, explaining the two-crate verifier boundary (`zkml-verifier` statement/wire schemas `<--` `zkml-reduction` CPU verifier binaries `<--` `zkml-proto` GPU prover) and where the training code sits.
- [`verifier/README.md`](verifier/README.md): Standalone CPU verifier crates and public statement schemas.
- [`docs/README.md`](docs/README.md): Architecture guide, diagrams, protocol specifications, and pointer to the whole-system cross-model audit report.
- [`FUTURE_WORK.md`](FUTURE_WORK.md): Concrete roadmap to close the remaining soundness conditions, cut host-idle time `3-4x`, run full `488`-step `S = 8,192` epochs on `8x` H100, and scale to Llama Micro 150M / 1B / 8B with distributed collectives.

## How one proved step works

![One proved 0xF9 training step and cross-step handoff](docs/figures/step_proof_0xf9.svg)

Each `0xF9` step packages forward, cross-entropy, backward, global L2
clipping, FP32 AdamW, and FP32-to-E4M3 recast proof sections over Goldilocks
with `GF(p^3)` challenges and WHIR-family `C2'` commitments. The standalone
CPU verifier checks each complete archive against the registration. The
backward and optimizer proofs open the same `BR14` commitment, binding the
proved gradients, floor exponents, and tied embedding scatter to the inputs
AdamW uses. The verifier receives the batch token IDs and per-tensor weight
scales. The development transcript also includes unmasked `d_rows` and
`D_pub` denominators, 11 of 13 `C1b` parts, and, when present, the index,
sign and magnitude in `MlpHalfProof::normed_exhibit`. Keep archives private.
The privacy analysis for repeated commitment openings remains open.

In `TVF8STPC` the head opening checks the masked final loss row
(`masked_loss_row=1/1`). The verifier derives the five common backward grids
(`operand_grids=5/5`) from the forward ledger and the FP8 format. Earlier
archives supplied those grids directly. The derived settings are still
computable from public information.
[Backward-to-optimizer binding](docs/specs/b3_gradient_binding.md)

## Latest H100 validation

On 15 December 2026, an H100 generated two proofs for consecutive
256-token Nano updates. The standalone CPU verifier ran with
`stmt_dev=true` and `test_support=false`. It opened both proofs against
the registration and passed all six handoff checks. Step 1's outgoing
commitment to the FP32 master weights and both AdamW moments matched
step 2's incoming commitment.

| Check | Step 1 | Step 2 |
| --- | --- | --- |
| `TVF8STPC` archive | Accepted | Accepted |
| Registered dataset slot | 0 | 32 |
| Masked loss row | 1/1 | 1/1 |
| Derived operand grids | 5/5 | 5/5 |
| Backward GEMM claims | 342/342 | 342/342 |
| Input-gradient GEMMs | 88/88 | 88/88 |
| Forward operand joins | 112/112 | 112/112 |

The [M2 run](experimental_results/05_registered_nano_m2_stpc/README.md)
took 123.642 seconds including registration and per-step verification.
The standalone verifier reported 6.116 seconds for the separate registered
check. The [13 negative controls](experimental_results/05_registered_nano_m2_stpc/README.md#rejection-checks)
all reached their expected rejection points. The run did not include an
independent full-step numerical comparison.

The [earlier M1 comparison](experimental_results/04_registered_nano_m1_m2/README.md)
found zero differences across 139,942,987 words at 859 boundaries of a
`TVF8STPB` step. A separate Python forward pass fed the project's CPU
backward and AdamW references. The GPU backward witness also used inputs
from that CPU backward reference. [Validation and remaining work](docs/specs/b3_gradient_binding.md#validation-and-remaining-work)

## Historical measurements (quiet H100 80GB SXM, `--release`)

These timings describe the original test-support verifier and prover-supplied expectations. See the [measurement bundle](experimental_results/02_proved_training_h100_sxm/README.md) for the scope of the recorded checks.

- Single proved step (`M1`, `S = 256` tokens): `44.403 s` prove wall, `~51.65 MB` proof, `2.680 s` out-of-process verify (`experimental_results/02_proved_training_h100_sxm/prove.out`).
- Two-step chain (`M2`, 2 distinct TinyStories batches): `95.439 s` total wall (`44.403 s` + `44.176 s`), `68,951 MiB` (`67.3 GiB`) in-process peak VRAM (`12.3 GiB` headroom on the `81,559 MiB` card; `200 ms` `nvidia-smi` sample `61,113 MiB` / `59.7 GiB`), `5.680 s` standalone `--f8-chain` verify (`6/6` obligations, pinned dataset slots `0, 32`).
- Twenty-five consecutive chained steps: `1,158.8 s` with prover-launched per-step checks, 4 retained archives and `0 MiB` steady-state VRAM creep (`38,201 -> 38,199 MiB`).
- The historical harness reported two accepted honest steps and nine refusal classes. The gradient control covered optimizer consistency with the committed gradient region. That historical harness could misclassify verifier errors or mismatched acceptance receipts. [Control diagnostics](scripts/README.md#exact-execution-order)
- GPU profiling and safety gates: `23.44%` `nsys` kernel-union GPU busy (`11.393 s / 48.615 s`, `252,486` kernels); `16/16` CUDA kernel files pass `lib` and `prod --device-c` `--strict` SASS taint with `0` spills (`1` documented `OC6` atomic multiplicity index in `rg_table.cu`); `16/16` standalone KAT harnesses (`64/64` 4-tool runs) pass `compute-sanitizer` with `0` errors; composed `--release` `memcheck`, `synccheck`, and `Arm P` `0xa5`/`0x3c` poison checks pass with `0` errors.
- Training baseline without proving (`488` steps x `8,192` tokens, 3 seeds): our 12-binade clamped E4M3 recipe (`K1-7`) lands `-0.26%` vs BF16 on TinyStories and `-0.01%` on FineWeb-Edu with `0` wraps and `0` saturations.

## Requirements and setup

All commands run from `gpu/` unless a block says otherwise. You do not need a GPU for Step 0.

### What each step needs

| Step | Machine | Needs |
| --- | --- | --- |
| 0 CPU checks | Linux x86_64 or Apple Silicon macOS | bash, a C compiler, `sha256sum`, Rust, the Python environment |
| 1 Deploy wizard | Your laptop | bash, `ssh`, `tar`. RunPod: `curl`, `python3`, `RUNPOD_API_KEY`, an SSH public key. Scaleway: the `scw` CLI, `SCW_PROJECT_ID` |
| 2 Build | Linux H100 | Rust, g++, CUDA Toolkit |
| 3 Data and model | Any of the above | Python environment. TinyStories and FineWeb-Edu also need network access to Hugging Face (public datasets, no token) |
| 4 Baseline | CUDA GPU | Python environment |
| 5 Register, prove and verify | Linux H100 | Step 2 binaries, `nvidia-smi`, Python environment and approved training data digest |
| 6 Verify the saved run | CPU verifier host | Standalone verifier, both proof archives and statements, and separately retained registration |
| 7 Profile, taint, sanitizer | Linux H100 | `nsys` (`ncu` for `--mode ncu`), `compute-sanitizer`, `cuobjdump` |

The first build and `uv sync` also need network access to crates.io and PyPI.

### Versions

The table describes two historical runs. "Recorded run" refers to the [original H100 measurement bundle](experimental_results/02_proved_training_h100_sxm/README.md). "Fresh pod" refers to a check of this README on a new RunPod H100 on 4 December 2026. "Not recorded" means the logs do not hold that version. The [15 December M2 evidence](experimental_results/05_registered_nano_m2_stpc/README.md) identifies the build used for the registered result.

| Component | Recorded run | Fresh pod | What to use |
| --- | --- | --- | --- |
| GPU | 1x H100 80GB HBM3 SXM, compute capability 9.0 | Same | H100 80GB (`sm_90`). The original two-step run peaked at about `68,950 MiB` |
| NVIDIA driver | `595.112.07` | `595.112.07` | A driver that supports CUDA 12.8 |
| CUDA Toolkit (`nvcc`, `cudart`, cuBLAS, NVTX3 headers) | `12.8.93` (`cuda_12.8.r12.8/compiler.35583870_0`) | Same build | `12.8`. A newer toolkit has no recorded run: repeat Step 7 before you trust its kernels |
| `compute-sanitizer` / `cuobjdump` | `2025.1.0.0` / `12.8` | From the toolkit | The ones in the toolkit |
| `nsys` / `ncu` | `2026.5.2` / not recorded | `2026.5.2` (installed by hand) / not run | Step 7 only |
| Host OS and g++ | Not recorded | Ubuntu 24.04.3, g++ `13.3.0` | Ubuntu 24.04 x86_64 with its default g++. 22.04 is untested |
| Rust | Not recorded | `1.100.1` | `1.89` or newer (edition 2024, and the highest `rust-version` in the lock file). Step 0 also passes on `1.94.0` |
| Python | `3.12.3` | `3.12.3` | `3.12.x` (`.python-version`) |
| PyTorch, NumPy, `datasets`, SentencePiece | Not recorded | From `uv.lock` | `torch 2.8.0`, `numpy 2.5.5`, `datasets 5.2.0`, `sentencepiece 0.2.3` |
| Disk | Not recorded | 250 GB container disk | At least 100 GB free on the GPU host |

The 4 December fresh-pod run exercised deployment, build, input generation, M2 proving, historical verification controls, GPU tests, `nsys`, taint and sanitizer on the original build. Step 4 ran only 4 `k1-full` steps (1 seed) and a 2-step `k1-8` run. The 2-step proof peaked at `68,949 MiB` and `nsys` GPU busy was `23.45%`. The 25-step run and `ncu` were not repeated.

Taint and sanitizer notes: with the default 6 sanitizer jobs, 1 `synccheck` run (`b3_bzc_gpu`) printed no result for 1 hour and hit the time limit, and the same run alone passed in 2 s. With `--san-jobs 1`, as in Step 7 below, the full command printed `TAINT_SANITIZER PASS` in 39 minutes. Its log also prints `TV_TAINT_ALL FAIL`: this comes from the documented `rg_table.cu` index finding, which is the only finding the gate accepts. `SUMMARY_SAN.txt` reports `not_run=1`: `opt_lean_pack` needs `ol_kat.bin` from the Rust reference, and the recorded run skips it too.

A different toolchain or build path can give binaries whose digests differ from `experimental_results/02_proved_training_h100_sxm/SHA256SUMS.txt`.

The 4 December reproduction used regenerated inputs. The TinyStories
`train.bin` digest matched the earlier benchmark. The seeded
`nano8m.zkll` matched across macOS and Linux but differed from the earlier
benchmark checkpoint. The tokenizer stores a temporary path, so its
digest and the manifest digest can change even with identical tokens.
See [input generation](experimental_setup/README.md#generating-data-and-initial-weights).

### Install

On a rented GPU host, Step 1 (`deploy/providers/ssh_bootstrap.sh`) installs the system packages, Rust, uv, and the Python environment. It does not install the CUDA Toolkit. To set up a machine by hand:

**1. System packages.**

```bash
# Ubuntu
sudo apt-get update
sudo apt-get install -y build-essential curl git ca-certificates
# macOS (Step 0 only)
xcode-select --install
```

The bootstrap script also installs `lld`, `clang`, `pkg-config`, and `libssl-dev`. The build commands in this README do not use them.

**2. Python environment with [uv](https://docs.astral.sh/uv/).** `pyproject.toml` lists the four direct dependencies and `uv.lock` pins every package.

```bash
curl -LsSf https://astral.sh/uv/0.11.32/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv sync --locked            # creates .venv, downloads Python 3.12 if needed
source .venv/bin/activate   # run this in every new shell
```

The scripts call `python3`, so activate the environment first (or prefix a command with `uv run`). On Linux the locked `torch 2.8.0` is the CUDA 12.8 wheel and brings its own runtime libraries. It does not provide `nvcc`: the prover needs the system CUDA Toolkit too.

**3. Rust.**

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable
export PATH="$HOME/.cargo/bin:$PATH"
rustc --version             # must be 1.89 or newer; else: rustup update stable
```

There is no `rust-toolchain.toml`. The bootstrap script installs `stable` only when `cargo` is missing, so check the version on an image that already has Rust. Crate versions are pinned by `Cargo.lock` at the `gpu/` workspace root.

**4. CUDA Toolkit (GPU host only).** Pick a host image that ships the toolkit, or install 12.8 from the [NVIDIA archive](https://developer.nvidia.com/cuda-12-8-0-download-archive). The scripts expect it at `/usr/local/cuda`.

```bash
export PATH="/usr/local/cuda/bin:$PATH"
nvcc --version
nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv
```

The RunPod helper defaults to the image `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`. We have not checked that the Scaleway default image (`ubuntu_noble_gpu_os_12`) ships `nvcc`, so run the check above.

**5. Nsight Systems (Step 7 only).** The RunPod image has `nvcc`, `compute-sanitizer`, `cuobjdump`, and `ncu`, but no `nsys`. Install it from the NVIDIA apt repository, which that image already has configured:

```bash
apt-get update && apt-get install -y nsight-systems-2026.5.2   # add sudo if you are not root
nsys --version
```

### Build configuration

`bash scripts/build.sh --profile release` runs these three commands in `gpu/` and writes `SHA256SUMS.txt`:

```bash
export ZKML_CUDA_ARCH=sm_90
cargo build --release -p zkml-verifier
cargo build --release -p zkml-reduction --features field_k3,stmt_dev \
  --bin tv_m2_verify --bin tv_opt19_verify --bin zkml_verify_file
cargo build --release -p zkml-proto --features cuda_kernels,skel,field_k3,stmt_dev,test-support \
  --bin tv_f8_m2_prove --bin tv_opt19_prove
```

`--cpu-verifiers-only` stops after the first two and works without a GPU or CUDA. Build the verifier separately from the CUDA prover so the prover's test features stay out of the standalone executable. The verifier keeps the DEV statement policy for Nano and enforces the registered training geometry.

| Cargo setting | Effect |
| --- | --- |
| `--release` | Thin LTO. Use it for every timed number |
| `--profile mutants` | Faster rebuilds (no LTO, `opt-level = 2`, incremental). Not for timed numbers |
| `cuda_kernels` | Compiles `prover/cuda/` with `nvcc` and links `cudart` and cuBLAS |
| `field_k3` | `GF(p^3)` challenge field (passes `-DZKML_EXT_DEGREE=3` to `nvcc`) |
| `stmt_dev` | Development statement byte `0xf4`, never of record |
| `skel` | The prover path these binaries use; turns on `zkml-reduction/test-support` |
| `test-support` | Positive-control hooks that the forgery suite needs. `Cargo.toml` says it is never for a build of record |
| `cuda` | **Do not enable.** It pulls the ICICLE BN254 stack (git dependencies, CMake), which this path does not use |

How `prover/build.rs` compiles the CUDA C++ and PTX:

- Flags: `-O3`, `--device-c` plus a device link, `--pre-include=cuda/devpool.h`, `-DFASR_E3_PTX=1`. Several kernels use inline PTX assembly.
- Targets with `ZKML_CUDA_ARCH=sm_90`: `-gencode=arch=compute_90,code=sm_90` (SASS) and `-gencode=arch=compute_90,code=compute_90` (PTX).
- `cuda/e1ft/` also gets `-std=c++17`, `--default-stream=per-thread`, `-DFT_ACC_S`, and `--ptxas-options=-O3` on `sm_90`. The other kernels use the default C++ dialect of `nvcc`.
- Links `cudart`, `cublas`, and `dl`. NVTX ranges are compiled in when the toolkit has `nvtx3/nvToolsExt.h`.
- If `nvcc` is missing, the build only warns and compiles no kernels. `scripts/build.sh` refuses that case.

| Environment variable | Default | Use |
| --- | --- | --- |
| `ZKML_CUDA_ARCH` | `all-major` in `cargo`, `sm_90` in the scripts | Set `sm_90` when you call `cargo` yourself |
| `CUDA_PATH` | `/usr/local/cuda` | Toolkit root for `build.rs` and the `nvcc` cache |
| `CARGO_TARGET_DIR` | `target` | Where binaries go |
| `NVCC_CACHE_DIR` | `.cache/nvcc_o` after bootstrap | Object cache used by `deploy/nvcc_cache.py` |
| `RUNPOD_API_KEY`, `SSH_PUBLIC_KEY_FILE` | none, `~/.ssh/id_ed25519.pub` | RunPod only |
| `SCW_PROJECT_ID`, `SCW_ZONE` | none, `fr-par-2` | Scaleway only |

## Exact run sequence

Run these steps in order after [installing the requirements](#install). Step 0 needs only a CPU. The proving and profiling commands use an NVIDIA H100 (`sm_90`, 80 GB).

```bash
# 0. On your laptop: lint the recorded logs and test the baseline and verifier
uv sync --locked && source .venv/bin/activate
bash scripts/run_tests.sh --cpu

# 1. Provision or connect an H100 GPU (interactive wizard for RunPod, Scaleway, SSH, or Local)
bash deploy/deploy_wizard.sh

# --- Run Steps 2 to 7 on the H100 host inside your synced gpu/ directory ---
export PATH="/usr/local/cuda/bin:$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
source .venv/bin/activate

# 2. Build prover and standalone zero-prover verifier binaries (pins SHA256SUMS.txt)
bash scripts/build.sh --profile release

# 3. Generate registered TinyStories shards and deterministic Llama Nano 8M weights + manifest
python3 experimental_setup/setup_data.py --dataset tinystories --out-dir ./artifacts/data
python3 experimental_setup/setup_model.py \
  --out-dir ./artifacts/model \
  --tokenizer ./artifacts/data/tokenizer.model \
  --verify

# 4. Optional: run the PyTorch training baseline WITHOUT proving to compare accuracy and speed
bash experimental_setup/baseline/run_baseline.sh \
  --mode k1-full --data ./artifacts/data --device cuda --out ./artifacts/baseline

# 5. Run M2 with a pre-approved digest of the packed train.bin.
# APPROVED_TRAIN_SHA256 comes from the verifier or registrar.
bash scripts/run_m1_m2.sh \
  --steps 2 --model-dir ./artifacts/model --data ./artifacts/data/train.bin \
  --approved-train-sha256 "$APPROVED_TRAIN_SHA256" \
  --registration-out ./artifacts/m2.registration --out ./artifacts/run_m2

# 6. On the verifier host, verify all retained archives with the registrar's file.
target/release/tv_m2_verify --f8-epoch ./artifacts/run_m2 \
  --registration ./artifacts/m2.registration

# Optional regression checks on the H100 host after both honest steps verify
bash scripts/run_forgeries.sh --run-dir ./artifacts/run_m2 \
  --registration ./artifacts/m2.registration --model-dir ./artifacts/model \
  --data ./artifacts/data/train.bin

# 7. Optional: profile GPU busy (nsys/ncu) and run 16-file CUDA taint + 4/4 sanitizer
bash scripts/profile_nsys_ncu.sh \
  --mode nsys --model-dir ./artifacts/model --data ./artifacts/data/train.bin --out ./artifacts/profile
bash scripts/run_taint_sanitizer.sh \
  --work ./artifacts/taint_san --model-dir ./artifacts/model --data ./artifacts/data/train.bin \
  --san-jobs 1  # 1 job at a time; with 6, 1 synccheck hung once
```


The quickstart runs the registrar and prover under one operator for local
reproduction. For an independent run, the verifier or registrar must control
the approved dataset digest and registration record before the first training
update. Keep that record separately from the prover's output. The verifier
checks the first step against the prover's starting root recorded there and
checks the Nano design and ordered dataset slots. The proof does not establish
that the chosen start came from the public seed-42 initializer.

The registered `--f8-epoch` command requires `TVF8STPC` and `TVOPT19v5` for
every step. Use `--f8-replay-epoch` to check supported historical archives
under their original proof rules. Supply the step count and starting `OR14`
commitment for replay. The command reports a historical verdict.
[Standalone verifier modes and test coverage](verifier/README.md#registered-verification-and-historical-replay)
