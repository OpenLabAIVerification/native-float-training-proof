#!/usr/bin/env bash
set -euo pipefail

cpu_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export PYTHONPATH="$cpu_root/python${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1

# Match the pinned single-device CPU execution and the reference's thread limits.
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=false JAX_ENABLE_COMPILATION_CACHE=false
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false --xla_force_host_platform_device_count=1"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export VECLIB_MAXIMUM_THREADS=4 RAYON_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

if [ "${1:-}" = prepare-fixture ]; then
    shift
    exec "${PYTHON:-python3}" -m marin_fp8_cpu.deepseek_cpu.private_fixture_prepare prepare "$@"
fi

exec "${PYTHON:-python3}" -m marin_fp8_cpu.deepseek_cpu.full_quickstart "$@"
