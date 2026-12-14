#!/usr/bin/env bash
# End-to-end M1 (1 step), M2 (2 steps), or N-step 0xF9 prove + standalone verify + lint.
# Author: Deepak Buddha.
#
# Usage:
#   bash scripts/run_m1_m2.sh \
#     --steps 2 \
#     --model-dir ./artifacts/model \
#     --data ./artifacts/data/train.bin \
#     --approved-train-sha256 HEX \
#     --registration-out ./verifier-registration/nano-m2.reg \
#     --out ./artifacts/run_m2 \
#     [--profile release|mutants] [--bin-dir DIR]
#     [--capture-nano-m1 PRIVATE_DIR (with --steps 1)]
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
STEPS="2"
MODEL_DIR=""
DATA=""
OUT=""
PROFILE="release"
BIN_DIR=""
APPROVED_TRAIN_SHA256=""
REGISTRATION=""
CAPTURE=""

while [ $# -gt 0 ]; do
  case "$1" in
    --steps) STEPS=$2; shift 2;;
    --model-dir) MODEL_DIR=$2; shift 2;;
    --data) DATA=$2; shift 2;;
    --out) OUT=$2; shift 2;;
    --approved-train-sha256) APPROVED_TRAIN_SHA256=$2; shift 2;;
    --registration-out) REGISTRATION=$2; shift 2;;
    --capture-nano-m1) CAPTURE=$2; shift 2;;
    --profile) PROFILE=$2; shift 2;;
    --keep-steps)
      [ "$2" = all ] || { echo "REFUSED: registered verification requires every step archive." >&2; exit 2; }
      shift 2;;
    --bin-dir) BIN_DIR=$2; shift 2;;
    -h|--help) sed -n '2,13p' "$0"; exit 0;;
    *) echo "unknown option: $1" >&2; exit 2;;
  esac
done

[ -n "$MODEL_DIR" ] && [ -n "$DATA" ] && [ -n "$OUT" ] && [ -n "$REGISTRATION" ] \
  || { echo "need --model-dir, --data, --out, --registration-out" >&2; exit 2; }
[[ "$STEPS" =~ ^[1-9][0-9]{0,3}$ ]] || { echo "--steps must be in 1..9999" >&2; exit 2; }
[[ "$APPROVED_TRAIN_SHA256" =~ ^[0-9a-f]{64}$ ]] \
  || { echo "need the operator-approved lowercase SHA-256 via --approved-train-sha256" >&2; exit 2; }
DATA_SHA256=$(sha256sum -- "$DATA")
[[ "${DATA_SHA256%% *}" == "$APPROVED_TRAIN_SHA256" ]] \
  || { echo "REFUSED: train.bin does not match the operator-approved hash." >&2; exit 1; }
BIN_DIR=${BIN_DIR:-"${CARGO_TARGET_DIR:-$ROOT/target}/$PROFILE"}
P="$BIN_DIR/tv_f8_m2_prove"
V="$BIN_DIR/tv_m2_verify"
[ -x "$P" ] && [ -x "$V" ] || { echo "Missing binaries in $BIN_DIR. Run: bash scripts/build.sh --profile $PROFILE" >&2; exit 2; }

mkdir -p "$OUT"
OUT=$(cd -- "$OUT" && pwd -P)
if [ -n "$CAPTURE" ]; then
  CAPTURE_DIR=$(cd -- "$(dirname -- "$CAPTURE")" && pwd -P)
  CAPTURE="$CAPTURE_DIR/$(basename -- "$CAPTURE")"
  if [[ "$STEPS" != 1 || "$CAPTURE" == "$OUT/"* || -e "$CAPTURE" || -L "$CAPTURE" ]]; then
    echo "REFUSED: --capture-nano-m1 needs --steps 1 and a new directory outside --out." >&2
    exit 2
  fi
fi
REG_DIR=$(cd -- "$(dirname -- "$REGISTRATION")" && pwd -P)
REGISTRATION="$REG_DIR/$(basename -- "$REGISTRATION")"
if [[ "$REGISTRATION" == "$OUT/"* || -e "$REGISTRATION" || -L "$REGISTRATION" ]]; then
  echo "REFUSED: --registration-out must be new and outside the prover's output directory." >&2
  exit 2
fi
sha256sum "$P" "$V" "$MODEL_DIR/nano8m.zkll" "$MODEL_DIR/nano8m.manifest" "$DATA" > "$OUT/SHA256SUMS.txt"

echo "=== 1. Register the start, then prove $STEPS chained 0xF9 step(s) ==="
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader,nounits -lms 200 > "$OUT/vram.csv" &
SMI_PID=$!
PROVE_PID=""
REG_PIPES=""
cleanup() {
  if [ -n "$PROVE_PID" ]; then kill "$PROVE_PID" 2>/dev/null || true; fi
  kill "$SMI_PID" 2>/dev/null || true
  if [ -n "$REG_PIPES" ]; then
    rm -f -- "$REG_PIPES/approval" "$REG_PIPES/prover-stdout"
    rmdir -- "$REG_PIPES"
  fi
}
trap cleanup EXIT

t0=$(date +%s.%N)
REG_PIPES=$(mktemp -d "${TMPDIR:-/tmp}/nano-registration.XXXXXX")
mkfifo "$REG_PIPES/approval" "$REG_PIPES/prover-stdout"
PROVER_ARGS=(--out "$OUT" \
  --template "$MODEL_DIR/nano8m.zkll" \
  --manifest "$MODEL_DIR/nano8m.manifest" \
  --data "$DATA" \
  --steps "$STEPS" \
  --verify-bin "$V" \
  --keep-steps all --register-start)
if [ -n "$CAPTURE" ]; then PROVER_ARGS+=(--capture-nano-m1 "$CAPTURE"); fi
"$P" "${PROVER_ARGS[@]}" \
  < "$REG_PIPES/approval" > "$REG_PIPES/prover-stdout" 2> "$OUT/prove.err" &
PROVE_PID=$!
exec 3> "$REG_PIPES/approval" 4< "$REG_PIPES/prover-stdout"
START=""
: > "$OUT/prove.out"
while IFS= read -r -u 4 LINE; do
  if [[ "$LINE" =~ ^TV_F8_REGISTRATION_REQUEST\ start_or14=([0-9a-f]{64})$ ]]; then
    START=${BASH_REMATCH[1]}
    break
  fi
  printf '%s\n' "$LINE" >> "$OUT/prove.out"
done
[ -n "$START" ] || { echo "REFUSED: prover did not request registration. See prove.err." >&2; exit 1; }
"$V" --f8-register-run "$DATA" "$STEPS" "$APPROVED_TRAIN_SHA256" "$START" "$REGISTRATION"
printf '%s\n' "$START" >&3
exec 3>&-
cat <&4 >> "$OUT/prove.out"
exec 4<&-
wait "$PROVE_PID"
PROVE_PID=""
t1=$(date +%s.%N)
kill "$SMI_PID" 2>/dev/null || true
wait "$SMI_PID" 2>/dev/null || true
cleanup
trap - EXIT

WALL=$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.3f", b-a}')
PEAK=$(awk -F', ' 'BEGIN{m=0} {if ($2+0>m) m=$2+0} END{print m}' "$OUT/vram.csv")
echo "PROVE_DONE steps=$STEPS wall_s=$WALL peak_vram_mib=$PEAK"

echo "=== 2. Standalone verification against the pre-training registration ==="
t0=$(date +%s.%N)
"$V" --f8-epoch "$OUT" --registration "$REGISTRATION" > "$OUT/v_chain.out" 2>&1
t1=$(date +%s.%N)
VWALL=$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.3f", b-a}')
echo "VERIFY_DONE steps=$STEPS wall_s=$VWALL"
tail -n 6 "$OUT/v_chain.out"

echo "=== 3. Stdout Privacy Allow-List & Recipe-Diff Lint ==="
python3 "$HERE/lint_stdout_recipe.py" "$OUT/prove.out" > "$OUT/lint_prove.out" 2>&1
python3 "$HERE/lint_stdout_recipe.py" "$OUT/v_chain.out" > "$OUT/lint_verify.out" 2>&1
tail -n 2 "$OUT/lint_prove.out" "$OUT/lint_verify.out"
echo "RUN_M1_M2 PASS out=$OUT"
