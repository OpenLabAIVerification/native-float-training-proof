# CPU training verification CI

The [CPU workflow](../../.github/workflows/ci.yml) runs from `cpu/`.
Its CPU jobs require a self-hosted Linux x64 runner labelled `cpu`; they check
every Cargo target and run the library tests. There is no hosted-runner fallback.
Register the runner before enabling the jobs; absent matching capacity, jobs
remain queued. Same-repository pull requests are eligible; fork pull requests
are not automatically executed on a persistent self-hosted runner. Superseded
runs are cancelled per workflow and pull request/ref.

The CPU jobs use moving tags for checkout, the stable Rust toolchain action and
the Rust cache action. The [GPU workspace's CPU workflow](../../.github/workflows/fasr-gpu-cpu.yml)
has the same limitation and pins its uv setup action to a commit. A moving tag
can change what executes on a persistent runner and what writes to its cache.
Pinning those actions to reviewed commits remains open.

```sh
cargo check --workspace --all-targets --locked
cargo test --workspace --lib --locked
```

The compile job checks the integration-test and example targets. The library
test job runs the tests inside each crate and skips integration tests and ignored
tests. Run the [bounded quickstart](training/quickstart.md) for a proof and standalone
verification on the synthetic token/label fixture. The
[two-step CPU quickstart](training/full_quickstart.md) uses the pinned training
runtime and walks through registering, proving, and verifying a training run.

## Optional test jobs

- [`box_suite_open.sh`](../scripts/box_suite_open.sh) is the manual runner for a
  dedicated Linux test box. It includes integration tests and prints the test
  summary. Its default profile is `release`.
- The CPU workflow's manual `cuda_kernels` job runs on a self-hosted CUDA runner.
  It checks this workspace's optional build. The separate
  [GPU training workspace](../../gpu/README.md) has its own quickstart and
  [workflow](../../.github/workflows/fasr-gpu-cpu.yml).
- The [verification test guidelines](maintenance/GATE_DISCIPLINE.md) describe
  the source census and mutation tooling.

## Historical measurements

The older `.zkll` real-checkpoint and inference results are documented in the
[archived CI notes](https://github.com/General-Purpose-AI-Policy-Lab/full_zkp_training/blob/5a96b5bcb4db249d9801ebb3f970d5bbc7aa1ec8/cpu/docs/CI.md).
Those timings describe a different set of targets. The remaining real-width
training benches use a supplied checkpoint via `ZKML_LLAMA_ZKLL`;
the [historical checkpoint exporter](https://github.com/General-Purpose-AI-Policy-Lab/full_zkp_training/blob/5a96b5bcb4db249d9801ebb3f970d5bbc7aa1ec8/cpu/python/export_llama.py)
is kept with the earlier workspace snapshot. The current CPU quickstarts prepare
their inputs without this exporter.
