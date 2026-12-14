#!/usr/bin/env bash
# Organized test suite runner for the GPU training package (CPU verifier/baseline + GPU prover).
# Author: Deepak Buddha.
#
# Usage:
#   bash scripts/run_tests.sh --cpu     # Runs on any Linux/macOS laptop (no GPU needed)
#   bash scripts/run_tests.sh --gpu     # Runs H100 sm_90 Rust GPU tests + SASS taint self-test
#   bash scripts/run_tests.sh --all     # Runs both --cpu and --gpu
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
PROVER="$ROOT/prover"
MODE="cpu"

while [ $# -gt 0 ]; do
  case "$1" in
    --cpu) MODE="cpu"; shift;;
    --gpu) MODE="gpu"; shift;;
    --all) MODE="all"; shift;;
    -h|--help) sed -n '2,8p' "$0"; exit 0;;
    *) echo "unknown option: $1" >&2; exit 2;;
  esac
done

run_cpu() {
  echo "=== [CPU 1/5] Script self-tests (lint, results lint, SASS taint) ==="
  python3 "$HERE/lint_stdout_recipe.py" --self-test | tail -3
  python3 "$HERE/lint_results_bundle.py" --self-test
  python3 "$HERE/lint_results_bundle.py" --bundle-dir "$ROOT/experimental_results/02_proved_training_h100_sxm"
  python3 "$PROVER/scripts/tv/sass_taint.py" --self-test

  echo "=== [CPU 2/5] Experimental setup deterministic smoke tests ==="
  local td
  td=$(mktemp -d)
  python3 "$ROOT/experimental_setup/setup_data.py" --dataset synthetic --smoke --out-dir "$td/data"
  python3 "$ROOT/experimental_setup/setup_model.py" --out-dir "$td/model" --verify
  rm -rf "$td"

  echo "=== [CPU 3/5] Clean-room K1 PyTorch baseline unit tests (28 tests) ==="
  bash "$ROOT/experimental_setup/baseline/run_baseline.sh" --mode unit-tests

  echo "=== [CPU 4/5] Zero-prover auditor boundary crate tests (zkml-verifier) ==="
  (cd "$ROOT" && cargo test -p zkml-verifier && cargo test -p zkml-verifier --features field_k3,stmt_dev)

  echo "=== [CPU 5/5] Standalone verifier binary & integration tests (zkml-reduction) ==="
  (cd "$ROOT" && cargo test -p zkml-reduction --features field_k3,stmt_dev \
    --bin tv_opt19_verify --bin tv_m2_verify \
    --test verifier_door --test verifier_binary --test verifier_threads \
    --test fsaudit_guard_v4 --test zkseed_scan --test t4_cc34)
  echo "CPU_TESTS PASS"
}

run_gpu() {
  [ "$(uname -s)" = "Linux" ] && command -v nvidia-smi >/dev/null 2>&1 \
    || { echo "REFUSED: --gpu tests require a Linux host with NVIDIA H100 (sm_90)." >&2; exit 2; }
  export ZKML_CUDA_ARCH="${ZKML_CUDA_ARCH:-sm_90}"
  echo "=== [GPU 1/2] Rust OOP & layout integration tests (tv_m1_oop, tv_nano_layout) ==="
  (cd "$ROOT" && cargo test --profile mutants --features cuda_kernels,skel,field_k3,stmt_dev,test-support --test tv_m1_oop --test tv_nano_layout)
  echo "=== [GPU 2/2] CUDA sanitizer positive controls ==="
  local td
  td=$(mktemp -d)
  bash "$PROVER/scripts/tv/sanitize.sh" --control sm_90 --out "$td/ctl"
  rm -rf "$td"
  echo "GPU_TESTS PASS"
}

case "$MODE" in
  cpu) run_cpu;;
  gpu) run_gpu;;
  all) run_cpu; run_gpu;;
esac
