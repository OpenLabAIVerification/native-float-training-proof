#!/usr/bin/env bash
# Profile 1-step 0xF9 with Nsight Systems (kernel-union GPU busy) and/or Nsight Compute (SOL).
# Author: Deepak Buddha.
#
# Usage:
#   bash scripts/profile_nsys_ncu.sh \
#     --mode nsys|ncu|both \
#     --model-dir ./artifacts/model \
#     --data ./artifacts/data/train.bin \
#     --out ./artifacts/profile \
#     [--profile release] [--ncu-kernel REGEX]
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
MODE="nsys"
MODEL_DIR=""
DATA=""
OUT=""
PROFILE="release"
BIN_DIR=""
NCU_KERNEL=""

while [ $# -gt 0 ]; do
  case "$1" in
    --mode) MODE=$2; shift 2;;
    --model-dir) MODEL_DIR=$2; shift 2;;
    --data) DATA=$2; shift 2;;
    --out) OUT=$2; shift 2;;
    --profile) PROFILE=$2; shift 2;;
    --bin-dir) BIN_DIR=$2; shift 2;;
    --ncu-kernel) NCU_KERNEL=$2; shift 2;;
    -h|--help) sed -n '2,10p' "$0"; exit 0;;
    *) echo "unknown option: $1" >&2; exit 2;;
  esac
done

[ -n "$MODEL_DIR" ] && [ -n "$DATA" ] && [ -n "$OUT" ] || { echo "need --model-dir, --data, --out" >&2; exit 2; }
BIN_DIR=${BIN_DIR:-"${CARGO_TARGET_DIR:-$ROOT/target}/$PROFILE"}
P="$BIN_DIR/tv_f8_m2_prove"
V="$BIN_DIR/tv_m2_verify"
[ -x "$P" ] && [ -x "$V" ] || { echo "Missing binaries in $BIN_DIR. Run scripts/build.sh first." >&2; exit 2; }
mkdir -p "$OUT"

run_nsys() {
  command -v nsys >/dev/null 2>&1 || { echo "ERROR: nsys not installed." >&2; exit 2; }
  local ns="$OUT/nsys"
  rm -rf "$ns" && mkdir -p "$ns/run"
  echo "=== Running nsys profile on 1-step 0xF9 ==="
  local t0 t1
  t0=$(date +%s.%N)
  nsys profile --trace=cuda,nvtx --output="$ns/step1" --force-overwrite=true \
    "$P" --out "$ns/run" --template "$MODEL_DIR/nano8m.zkll" --manifest "$MODEL_DIR/nano8m.manifest" \
    --data "$DATA" --steps 1 --verify-bin "$V" --keep-steps 1 > "$ns/prove.out" 2> "$ns/prove.err"
  t1=$(date +%s.%N)
  echo "NSYS_RUN wall_s=$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.3f", b-a}')"
  nsys stats --report cuda_gpu_trace --format csv --output "$ns/gpu_trace" "$ns/step1.nsys-rep" > "$ns/stats.out" 2>&1 || true
  python3 - "$ns" << 'PY' | tee "$ns/NSYS_BUSY.txt"
import csv, glob, sys
ns = sys.argv[1]
csvs = glob.glob(ns + "/gpu_trace*.csv")
if not csvs:
    print("NSYS_BUSY parse=no_csv")
    sys.exit(1)
iv = []
with open(csvs[0], encoding="utf-8", errors="replace") as f:
    for row in csv.DictReader(f):
        st = row.get("Start (ns)") or row.get("Start")
        du = row.get("Duration (ns)") or row.get("Duration")
        nm = row.get("Name") or ""
        if not st or not du or "[CUDA" in nm:
            continue
        s0, d0 = int(float(st)), int(float(du))
        if d0 > 0:
            iv.append((s0, s0 + d0))
iv.sort()
merged = []
for a, b in iv:
    if merged and a <= merged[-1][1]:
        merged[-1] = (merged[-1][0], max(merged[-1][1], b))
    else:
        merged.append((a, b))
busy_ns = sum(b - a for a, b in merged)
span_ns = (merged[-1][1] - merged[0][0]) if merged else 0
pct = (100.0 * busy_ns / span_ns) if span_ns else 0.0
print(f"NSYS_BUSY kernels={len(iv)} union_s={busy_ns/1e9:.3f} span_s={span_ns/1e9:.3f} pct={pct:.2f}%")
PY
}

run_ncu() {
  command -v ncu >/dev/null 2>&1 || { echo "ERROR: ncu not installed (requires host GPU perf counters)." >&2; exit 2; }
  local nd="$OUT/ncu"
  rm -rf "$nd" && mkdir -p "$nd/run"
  local extra=(--set roofline --launch-count 10 --export "$nd/step1_roofline")
  [ -n "$NCU_KERNEL" ] && extra+=(--kernel-name "regex:$NCU_KERNEL")
  echo "=== Running ncu roofline capture (requires CAP_SYS_ADMIN / bare-metal perf counters) ==="
  ncu "${extra[@]}" \
    "$P" --out "$nd/run" --template "$MODEL_DIR/nano8m.zkll" --manifest "$MODEL_DIR/nano8m.manifest" \
    --data "$DATA" --steps 1 --verify-bin "$V" --keep-steps 1 > "$nd/ncu.out" 2> "$nd/ncu.err"
  echo "NCU_DONE report=$nd/step1_roofline.ncu-rep"
}

case "$MODE" in
  nsys) run_nsys;;
  ncu) run_ncu;;
  both) run_nsys; run_ncu;;
  *) echo "bad --mode $MODE (expected nsys|ncu|both)" >&2; exit 2;;
esac
