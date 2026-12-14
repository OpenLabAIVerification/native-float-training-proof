#!/usr/bin/env bash
# Idempotent Linux H100 bootstrap for GPU training (Rust, uv, nvcc_cache, nsys/ncu).
# Author: Deepak Buddha.
#
# Usage: bash deploy/providers/ssh_bootstrap.sh [--work-dir /workspace/gpu]
set -euo pipefail

WORK_DIR=""
while [ $# -gt 0 ]; do
  case "$1" in
    --work-dir) WORK_DIR=$2; shift 2;;
    -h|--help) sed -n '2,6p' "$0"; exit 0;;
    *) echo "unknown option: $1" >&2; exit 2;;
  esac
done

[ "$(uname -s)" = "Linux" ] || { echo "NOTE: ssh_bootstrap.sh is for Linux GPU hosts (detected $(uname -s))."; exit 0; }
HERE=$(cd "$(dirname "$0")" && pwd)
DEPLOY_DIR=$(cd "$HERE/.." && pwd)
WORK_DIR=${WORK_DIR:-$(cd "$DEPLOY_DIR/.." && pwd)}

echo "=== 1. GPU & CUDA Check ==="
nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv,noheader || echo "WARN: nvidia-smi unavailable"
export PATH="/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH"
nvcc --version | tail -2 || echo "WARN: nvcc not in PATH"

echo "=== 2. System Packages (lld, clang, pkg-config, libssl-dev) ==="
if command -v apt-get >/dev/null 2>&1; then
  if [ "$(id -u)" -eq 0 ]; then
    apt-get update -qq
    apt-get install -y -qq lld clang pkg-config libssl-dev build-essential curl git ca-certificates python3 >/dev/null
  elif command -v sudo >/dev/null 2>&1; then
    sudo apt-get update -qq
    sudo apt-get install -y -qq lld clang pkg-config libssl-dev build-essential curl git ca-certificates python3 >/dev/null
  else
    echo "WARN: skipping apt-get (not root and sudo unavailable); ensure lld, clang, libssl-dev, curl, git are installed."
  fi
fi

echo "=== 3. Rust Toolchain ==="
if ! command -v cargo >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable
  export PATH="$HOME/.cargo/bin:$PATH"
fi
rustc --version
cargo --version

echo "=== 4. Python Environment (uv, from uv.lock) ==="
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/0.11.32/install.sh | sh
PROJECT_DIR="$WORK_DIR"
[ -f "$PROJECT_DIR/pyproject.toml" ] || PROJECT_DIR=$(cd "$DEPLOY_DIR/.." && pwd)
uv sync --locked --project "$PROJECT_DIR"
echo "Activate with: source $PROJECT_DIR/.venv/bin/activate"

echo "=== 5. Deterministic nvcc Object Cache (14.6x incremental rebuilds) ==="
BIN_DIR="$WORK_DIR/.cache/bin"
CACHE_DIR="$WORK_DIR/.cache/nvcc_o"
mkdir -p "$BIN_DIR" "$CACHE_DIR"
ln -sf "$DEPLOY_DIR/nvcc_cache.py" "$BIN_DIR/nvcc"
chmod +x "$DEPLOY_DIR/nvcc_cache.py"
echo "Installed nvcc cache wrapper at $BIN_DIR/nvcc (cache dir: $CACHE_DIR)"
echo "Export PATH=\"$BIN_DIR:\$PATH\" NVCC_CACHE_DIR=\"$CACHE_DIR\" ZKML_CUDA_ARCH=sm_90"

echo "=== 6. Profiling Tools (nsys / ncu / compute-sanitizer) ==="
for tool in nsys ncu compute-sanitizer cuobjdump; do
  if command -v "$tool" >/dev/null 2>&1; then
    echo "  [OK] $tool: $(command -v "$tool")"
  else
    echo "  [MISSING] $tool (install Nsight Systems / Nsight Compute from NVIDIA CUDA repo if profiling)"
  fi
done
echo "BOOTSTRAP_OK work_dir=$WORK_DIR"
