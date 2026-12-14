# GPU Provisioning and Environment Bootstrap

This folder handles GPU provisioning, remote file sync, toolchain installation, and CUDA build caching so you can go from a fresh machine to a build-ready H100 environment in one command.

## Navigating this directory

```text
deploy/
├── README.md                 This guide
├── deploy_wizard.sh          Interactive entry point: asks provider, confirms cost, syncs, bootstraps
├── nvcc_cache.py             Content-addressed CUDA .o cache (14.6x faster incremental builds)
└── providers/
    ├── runpod.sh             RunPod REST v2 helper (list, create H100 SXM with CUDA >= 12.8, get, delete)
    ├── scaleway.sh           Scaleway scw CLI helper (list, stock, create H100-1-80G, terminate)
    └── ssh_bootstrap.sh      Idempotent Ubuntu/CUDA setup (Rust, uv + .venv, nvcc_cache, nsys/ncu check)
```

## Hardware and software requirements

You need one NVIDIA H100 80GB GPU (`sm_90`, SXM or PCIe), Ubuntu 22.04 or 24.04, CUDA Toolkit 12.8, and at least 100 GB free disk. The original two-step `0xF9` run measured an in-process peak of `68,951 MiB` (`67.3 GiB`) and a peak sampled by `nvidia-smi` of `61,113 MiB` (`59.7 GiB`). The RunPod image does not ship `nsys`. See the [setup instructions](../README.md#install) to install it. `nsys` works on RunPod and Scaleway. `ncu` requires host GPU performance counters, which are usually available on bare-metal or dedicated hosts. [Historical measurements](../experimental_results/02_proved_training_h100_sxm/README.md)

The wizard does not install the CUDA Toolkit. The full version table and manual install steps are in [`../README.md#requirements-and-setup`](../README.md#requirements-and-setup).

## Running the deployment wizard

Run the wizard from the `gpu/` root:

```bash
bash deploy/deploy_wizard.sh
```

The wizard prompts for your deployment source; RunPod, Scaleway, an existing SSH GPU host, or the local Linux GPU machine. For cloud providers it asks for confirmation before creating billable compute, then prints the SSH command. Once the box accepts SSH, re-running the wizard with `--target ssh` packages tracked source from an explicit allowlist, runs `providers/ssh_bootstrap.sh`, wires `nvcc_cache.py`, and prints the next commands to run in [`../scripts/README.md`](../scripts/README.md).

### Non-interactive flags

```bash
# Sync and bootstrap an existing H100 box over SSH
bash deploy/deploy_wizard.sh \
  --target ssh --ssh-target root@<GPU_IP> --ssh-port 22 --work-dir /workspace/gpu

# Dry-run check (prints every step without running it)
bash deploy/deploy_wizard.sh --target local --dry-run
```

## Source package boundary

`python3 deploy/package_source.py --list` lists exactly what would be sent.
The archive contains tracked source/build files and the exact public measurement
fixture used by the CPU log lint. Other results, untracked files and local
credentials are excluded; tracked credential-like files, private keys and
symlinks are refused. New source files must be tracked before packaging.
The Git index selects paths. The package reads the bytes from the working
tree, so it can include local edits to those paths. Use a clean checkout
of a named revision when deployment needs reproducible source provenance.
The same package helper serves SSH and local-copy deployments.

Before proving, obtain the independently approved `train.bin` SHA-256 from the
verifier/registrar. Pass it as `--approved-train-sha256` to `run_m1_m2.sh`, and
choose a new `--registration-out` file outside the prover's output directory.
Keep that registration for standalone `--f8-epoch ... --registration ...`
verification. The wizard prints both arguments; it does not approve data itself.

## Provider credentials

No API keys, project UUIDs, or pod IDs are stored in this repo. Export the environment variables for whichever provider you pick:

- **RunPod (`providers/runpod.sh`):** export `RUNPOD_API_KEY`. Authorization is sent to curl over stdin, omitted from
  its arguments and inherited environment, and never printed by shell tracing. Defaults to `NVIDIA H100 80GB HBM3` Secure Cloud with `minCudaVersion` 12.8, through the REST v2 API (`api.runpod.io/v2`). Get the SSH address with `bash deploy/providers/runpod.sh get --id <POD_ID>`. Delete pods when done with `bash deploy/providers/runpod.sh delete --id <POD_ID>`.
- **Scaleway (`providers/scaleway.sh`):** authenticate the official `scw` binary and export `SCW_PROJECT_ID` (and optional `SCW_ZONE`, default `fr-par-2`). Terminate instances with `bash deploy/providers/scaleway.sh terminate --id <SERVER_ID>`.
- **Existing SSH or Local:** no cloud credentials needed; only SSH access and `nvidia-smi`.

## Deterministic `nvcc` cache (`nvcc_cache.py`)

`providers/ssh_bootstrap.sh` links `deploy/nvcc_cache.py` into `.cache/bin/nvcc`. The wrapper hashes `nvcc --version`, the source filename, normalized compiler flags, and preprocessed source bytes, returning byte-identical `.o` files in `~193 ms` instead of `~2,824 ms` when unchanged. `scripts/build.sh` picks up `.cache/bin/nvcc` automatically when it exists.

Next step after bootstrap: [`../scripts/README.md`](../scripts/README.md).
