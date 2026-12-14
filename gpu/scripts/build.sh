#!/usr/bin/env bash
# Build prover and standalone zero-prover verifiers on H100 (sm_90) and emit SHA256SUMS.txt.
# Author: Deepak Buddha.
#
# Usage:
#   bash scripts/build.sh [--profile release|mutants] [--target-dir DIR] [--cpu-verifiers-only]
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
PROFILE="release"
TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/target}"
CPU_ONLY=0

while [ $# -gt 0 ]; do
  case "$1" in
    --profile) PROFILE=$2; shift 2;;
    --target-dir) TARGET_DIR=$2; shift 2;;
    --cpu-verifiers-only) CPU_ONLY=1; shift;;
    -h|--help) sed -n '2,7p' "$0"; exit 0;;
    *) echo "unknown option: $1" >&2; exit 2;;
  esac
done

case "$PROFILE" in
  release) PROF_FLAGS=(--release); BIN_SUB="release";;
  mutants) PROF_FLAGS=(--profile mutants); BIN_SUB="mutants";;
  *) echo "bad --profile $PROFILE (expected release|mutants)" >&2; exit 2;;
esac

export CARGO_TARGET_DIR="$TARGET_DIR"
export ZKML_CUDA_ARCH="${ZKML_CUDA_ARCH:-sm_90}"
export PATH="$HOME/.cargo/bin:/usr/local/cuda/bin:/usr/local/bin:$PATH"
if [ -x "$ROOT/.cache/bin/nvcc" ]; then
  export PATH="$ROOT/.cache/bin:$PATH"
  export NVCC_CACHE_DIR="${NVCC_CACHE_DIR:-$ROOT/.cache/nvcc_o}"
fi

cd "$ROOT"
# Build separately: the CUDA prover dependency graph enables test-support.
echo "=== Building standalone verifiers without test hooks ($PROFILE) ==="
cargo build "${PROF_FLAGS[@]}" -p zkml-verifier
cargo build "${PROF_FLAGS[@]}" -p zkml-reduction \
  --features field_k3,stmt_dev \
  --bin tv_m2_verify --bin tv_opt19_verify --bin zkml_verify_file

BIN="$TARGET_DIR/$BIN_SUB"
if [ "$CPU_ONLY" -eq 1 ]; then
  sha256sum "$BIN/tv_m2_verify" "$BIN/tv_opt19_verify" "$BIN/zkml_verify_file" | tee "$BIN/SHA256SUMS_VERIFIERS.txt"
  echo "BUILD_OK cpu_verifiers_only=1 bin=$BIN"
  exit 0
fi

[ "$(uname -s)" = "Linux" ] || { echo "REFUSED: GPU prover builds require a Linux H100 (sm_90) host." >&2; exit 2; }
command -v nvcc >/dev/null 2>&1 || { echo "REFUSED: nvcc not found in PATH." >&2; exit 2; }

echo "=== Building GPU prover binaries ($PROFILE, ZKML_CUDA_ARCH=$ZKML_CUDA_ARCH) ==="
cargo build "${PROF_FLAGS[@]}" -p zkml-proto \
  --features cuda_kernels,skel,field_k3,stmt_dev,test-support \
  --bin tv_f8_m2_prove --bin tv_opt19_prove

sha256sum "$BIN/tv_f8_m2_prove" "$BIN/tv_m2_verify" "$BIN/tv_opt19_verify" "$BIN/zkml_verify_file" \
  | tee "$BIN/SHA256SUMS.txt"
echo "BUILD_OK profile=$PROFILE bin=$BIN"
