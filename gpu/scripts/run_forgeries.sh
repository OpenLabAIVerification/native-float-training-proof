#!/usr/bin/env bash
# Run 2/2 honest controls + all 9/9 composed semantic forgery classes on pinned binaries.
# Author: Deepak Buddha.
#
# Usage:
#   bash scripts/run_forgeries.sh \
#     --run-dir ./artifacts/run_m2 \
#     --model-dir ./artifacts/model \
#     --data ./artifacts/data/train.bin \
#     [--profile release|mutants] [--bin-dir DIR]
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
RUN_DIR=""
MODEL_DIR=""
DATA=""
PROFILE="release"
BIN_DIR=""

while [ $# -gt 0 ]; do
  case "$1" in
    --run-dir) RUN_DIR=$2; shift 2;;
    --model-dir) MODEL_DIR=$2; shift 2;;
    --data) DATA=$2; shift 2;;
    --profile) PROFILE=$2; shift 2;;
    --bin-dir) BIN_DIR=$2; shift 2;;
    -h|--help) sed -n '2,9p' "$0"; exit 0;;
    *) echo "unknown option: $1" >&2; exit 2;;
  esac
done

[ -n "$RUN_DIR" ] && [ -n "$MODEL_DIR" ] && [ -n "$DATA" ] || { echo "need --run-dir, --model-dir, --data" >&2; exit 2; }
BIN_DIR=${BIN_DIR:-"${CARGO_TARGET_DIR:-$ROOT/target}/$PROFILE"}
P="$BIN_DIR/tv_f8_m2_prove"
V="$BIN_DIR/tv_m2_verify"
[ -x "$P" ] && [ -x "$V" ] || { echo "Missing binaries in $BIN_DIR." >&2; exit 2; }

S1="$RUN_DIR/step0001.tvf8"
S2="$RUN_DIR/step0002.tvf8"
START=$(cat "$RUN_DIR/start.or14.hex")
HD=$(cat "$RUN_DIR/dataset_root.hex")
B1=$(cat "$RUN_DIR/batch1.hex")
B2=$(cat "$RUN_DIR/batch2.hex")
C="$RUN_DIR/ctrl"
mkdir -p "$C"

P_SHA=$(sha256sum "$P" | awk '{print $1}')
V_SHA=$(sha256sum "$V" | awk '{print $1}')
LOG="$RUN_DIR/controls.log"
FAIL_MARK="$C/.forge_failed"
rm -f "$FAIL_MARK"

{
  echo "CONTROLS_PINS prove_bin_sha256=$P_SHA verify_bin_sha256=$V_SHA"

  run_ctrl() {
    local name=$1 want_rc=$2; shift 2
    set +e
    "$@" > "$C/$name.out" 2>&1
    local rc=$?
    set -e
    local line
    line=$(grep -m1 'REFUSED' "$C/$name.out" || true)
    echo "CTRL $name rc=$rc first_refusal=${line:-NONE}"
    if [ "$rc" -ne "$want_rc" ]; then
      echo "ERROR: $name expected rc=$want_rc got rc=$rc" >&2
      touch "$FAIL_MARK"
    elif [ "$want_rc" -eq 1 ] && [ -z "$line" ]; then
      echo "ERROR: $name exited 1 without a REFUSED line" >&2
      touch "$FAIL_MARK"
    fi
  }

  # 2 honest controls must ACCEPT (rc=0).
  run_ctrl honest-step1 0 "$V" --f8-step "$S1" --expect-or14-in "$START" --expect-batch "$B1" --expect-dataset-root "$HD"
  run_ctrl honest-step2 0 "$V" --f8-step "$S2" --expect-batch "$B2" --expect-dataset-root "$HD"

  # 3 adaptive prover-side semantic forgeries (F-grad-swap, F-clip, F-recast).
  for k in gradswap clip recast; do
    FO="$RUN_DIR/forge_$k"
    rm -rf "$FO" && mkdir -p "$FO"
    set +e
    "$P" --out "$FO" --template "$MODEL_DIR/nano8m.zkll" --manifest "$MODEL_DIR/nano8m.manifest" \
      --data "$DATA" --steps 1 --verify-bin "$V" --forge "$k" > "$FO/prove.out" 2> "$FO/prove.err"
    rf=$?
    set -e
    hit=$(grep -m1 'TV_F8_FORGE_CTRL' "$FO/prove.out" || true)
    if [ -n "$hit" ] && echo "$hit" | grep -q 'refused=true'; then
      echo "$hit"
    else
      echo "TV_F8_FORGE_CTRL name=$k class=F-$k refused=false prover_rc=$rf"
      touch "$FAIL_MARK"
    fi
  done

  # 6 wire/statement/handoff/dataset semantic tamper classes (must REFUSE, rc=1).
  "$P" --tamper swapb8 "$S1" "$C/fmodel.tvf8" "$S2"
  run_ctrl F-model-swap 1 "$V" --f8-step "$C/fmodel.tvf8" --expect-or14-in "$START" --expect-dataset-root "$HD"

  "$P" --tamper stepswap "$S1" "$C/fhyper.tvf8" "$S2"
  run_ctrl F-hyper 1 "$V" --f8-step "$C/fhyper.tvf8" --expect-dataset-root "$HD"

  "$P" --tamper opt19scale "$S1" "$C/fscale.tvf8"
  run_ctrl F-scale 1 "$V" --f8-step "$C/fscale.tvf8" --expect-or14-in "$START" --expect-dataset-root "$HD"

  "$P" --tamper mask "$S1" "$C/fmask.tvf8"
  run_ctrl F-mask 1 "$V" --f8-step "$C/fmask.tvf8" --expect-or14-in "$START" --expect-dataset-root "$HD"

  "$P" --tamper clip "$S1" "$C/fclipstmt.tvf8"
  run_ctrl F-clip-stmt 1 "$V" --f8-step "$C/fclipstmt.tvf8" --expect-or14-in "$START" --expect-dataset-root "$HD"

  "$P" --tamper recast "$S1" "$C/frecaststmt.tvf8" "$S2"
  run_ctrl F-recast-stmt 1 "$V" --f8-step "$C/frecaststmt.tvf8" --expect-or14-in "$START" --expect-dataset-root "$HD"

  "$P" --tamper dupbatch "$S2" "$C/fdup.tvf8" "$S1"
  run_ctrl F-dataset 1 "$V" --f8-chain "$S1" "$C/fdup.tvf8" --expect-start-or14 "$START" --expect-dataset-root "$HD"

  HDX=$(python3 -c "import sys; h=sys.argv[1]; print(('1' if h[0]!='1' else '2')+h[1:])" "$HD")
  run_ctrl F-dataset-root 1 "$V" --f8-step "$S1" --expect-or14-in "$START" --expect-dataset-root "$HDX"

  "$P" --tamper or14link "$S2" "$C/fhand.tvf8"
  run_ctrl F-handoff 1 "$V" --f8-chain "$S1" "$C/fhand.tvf8" --expect-start-or14 "$START" --expect-dataset-root "$HD"

  SX=$(python3 -c "import sys; h=sys.argv[1]; print(('1' if h[0]!='1' else '2')+h[1:])" "$START")
  run_ctrl F-handoff-start 1 "$V" --f8-chain "$S1" "$S2" --expect-start-or14 "$SX" --expect-dataset-root "$HD"
} | tee "$LOG"

if [ -f "$FAIL_MARK" ] || grep -q 'refused=false' "$LOG" \
   || grep -qE '^CTRL honest-.* rc=[^0]' "$LOG" \
   || grep -qE '^CTRL F-.* rc=([^1]|1[0-9])' "$LOG"; then
  echo "FORGERY_SUITE FAIL (see $LOG)" >&2
  exit 1
fi
echo "FORGERY_SUITE PASS (2/2 honest accepted, 9/9 semantic classes refused; log=$LOG)"
