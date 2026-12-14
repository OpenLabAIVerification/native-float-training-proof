#!/usr/bin/env bash
# One-command runner for the clean-room PyTorch baseline (WITHOUT proving).
# Author: Deepak Buddha.
#
# Usage:
#   ./run_baseline.sh --mode unit-tests
#   ./run_baseline.sh --mode smoke-cpu
#   ./run_baseline.sh --mode k1-full --data /path/to/data_tinystories --out ./out_k1
#   ./run_baseline.sh --mode k1-8 --data /path/to/data_tinystories --out ./out_k1_8
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
K1_DIR="$HERE/k1"
export PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}"
MODE="smoke-cpu"
DATA="synthetic"
OUT="$HERE/out_baseline"
DEVICE="cpu"
SEEDS="0"
STEPS="4"

while [ $# -gt 0 ]; do
  case "$1" in
    --mode) MODE=$2; shift 2;;
    --data) DATA=$2; shift 2;;
    --out) OUT=$2; shift 2;;
    --device) DEVICE=$2; shift 2;;
    --seeds) SEEDS=$2; shift 2;;
    --steps) STEPS=$2; shift 2;;
    -h|--help) sed -n '2,10p' "$0"; exit 0;;
    *) echo "unknown option: $1" >&2; exit 2;;
  esac
done

case "$MODE" in
  unit-tests)
    python3 -m py_compile "$K1_DIR"/*.py
    python3 "$K1_DIR/test_k1.py"
    ;;
  smoke-cpu)
    mkdir -p "$OUT"
    python3 "$K1_DIR/run_k1.py" \
      --all-arms --seeds 0 --shape t0_smoke --steps 4 \
      --data synthetic --device cpu --eval-every 2 --log-every 2 \
      --results-dir "$OUT"
    ;;
  k1-full)
    mkdir -p "$OUT"
    # shellcheck disable=SC2086
    python3 "$K1_DIR/run_k1.py" \
      --all-arms --seeds ${SEEDS:-0 1 2} --shape nano8m --steps "${STEPS:-488}" \
      --data "$DATA" --device "${DEVICE:-cuda}" \
      --eval-every 61 --val-batches 12 --log-every 50 --results-dir "$OUT"
    ;;
  k1-8)
    mkdir -p "$OUT"
    CSV_SEEDS=$(echo "${SEEDS:-0 1 2}" | tr ' ' ',')
    python3 "$K1_DIR/run_k1_8.py" train \
      --data "$DATA" --seeds "$CSV_SEEDS" --steps "${STEPS:-488}" \
      --device "${DEVICE:-cuda}" --results-dir "$OUT"
    ;;
  *)
    echo "bad --mode $MODE (expected unit-tests|smoke-cpu|k1-full|k1-8)" >&2
    exit 2
    ;;
esac
