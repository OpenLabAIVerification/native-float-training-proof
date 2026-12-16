#!/usr/bin/env bash
# Run 2/2 honest controls + all 9/9 composed semantic forgery classes on pinned binaries.
# Author: Deepak Buddha.
#
# Usage:
#   bash scripts/run_forgeries.sh \
#     --run-dir ./artifacts/run_m2 \
#     --registration ./verifier-registration/nano-m2.reg \
#     --model-dir ./artifacts/model \
#     --data ./artifacts/data/train.bin \
#     [--profile release|mutants] [--bin-dir DIR]
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
RUN_DIR=""
REGISTRATION=""
MODEL_DIR=""
DATA=""
PROFILE="release"
BIN_DIR=""

while [ $# -gt 0 ]; do
  case "$1" in
    --run-dir) RUN_DIR=$2; shift 2;;
    --registration) REGISTRATION=$2; shift 2;;
    --model-dir) MODEL_DIR=$2; shift 2;;
    --data) DATA=$2; shift 2;;
    --profile) PROFILE=$2; shift 2;;
    --bin-dir) BIN_DIR=$2; shift 2;;
    -h|--help) sed -n '2,11p' "$0"; exit 0;;
    *) echo "unknown option: $1" >&2; exit 2;;
  esac
done

[ -n "$RUN_DIR" ] && [ -n "$MODEL_DIR" ] && [ -n "$DATA" ] && [ -f "$REGISTRATION" ] \
  || { echo "need --run-dir, --model-dir, --data, --registration FILE" >&2; exit 2; }
BIN_DIR=${BIN_DIR:-"${CARGO_TARGET_DIR:-$ROOT/target}/$PROFILE"}
P="$BIN_DIR/tv_f8_m2_prove"
V="$BIN_DIR/tv_m2_verify"
[ -x "$P" ] && [ -x "$V" ] || { echo "Missing binaries in $BIN_DIR." >&2; exit 2; }

S1="$RUN_DIR/step0001.tvf8"
S2="$RUN_DIR/step0002.tvf8"
# First require a complete registered verification of the two honest steps.
# Only the verifier-owned registration supplies pins. Its canonical encoding
# is checked by --f8-epoch, which also refuses registrations inside RUN_DIR.
umask 077
C=$(mktemp -d "$RUN_DIR/controls.XXXXXX")
LOG="$C/controls.log"
FAIL_MARK="$C/.forge_failed"
control_digest() {
  if command -v sha256sum >/dev/null; then
    sha256sum < "$1" | awk '{print $1}'
  else
    shasum -a 256 < "$1" | awk '{print $1}'
  fi
}
REG_SHA=$(control_digest "$REGISTRATION")
if ! "$V" --f8-epoch "$RUN_DIR" --registration "$REGISTRATION" > "$C/registered.out" 2> "$C/registered.err"; then
  echo "Registered verification failed. See $C/registered.out and $C/registered.err" >&2
  exit 1
fi
# Require one current-format receipt per step and a complete handoff. Earlier
# formats remain available through retrospective replay outside these controls.
if ! awk '
  /^REFUSED/ { bad=1 }
  /^\[step [12]\] TV_F8_STEP VERIFIED / {
    step=substr($2,1,1)
    if ($5 != "step=" step || ++seen[step] != 1) bad=1
    archive=loss=grids=pins=0
    for (i=6; i<=NF; i++) {
      if ($i ~ /^archive=/ && (++archive != 1 || $i != "archive=TVF8STPC")) bad=1
      if ($i ~ /^masked_loss_row=/ && (++loss != 1 || $i != "masked_loss_row=1/1")) bad=1
      if ($i ~ /^operand_grids=/ && (++grids != 1 || $i != "operand_grids=5/5")) bad=1
      if ($i ~ /^pins=/ && (++pins != 1 || $i != "pins=3/3")) bad=1
    }
    if (archive*loss*grids*pins != 1) bad=1
  }
  /^TV_F8_EPOCH VERIFIED.* steps=2 proofs_opened=2\/2 or14_links=1\/1 / { ++handoff }
  END { exit (bad || seen[1] != 1 || seen[2] != 1 || handoff != 1) }
' "$C/registered.out"; then
  echo "Expected two registered TVF8STPC receipts and a verified handoff" >&2
  exit 1
fi
START=$(sed -n '3p' "$REGISTRATION")
HD=$(sed -n '4p' "$REGISTRATION")
[ "$(sed -n '5p' "$REGISTRATION")" = 2 ] && [ "$(sed -n '2p' "$REGISTRATION")" = "$(control_digest "$DATA")" ] \
  && [ "$REG_SHA" = "$(control_digest "$REGISTRATION")" ] \
  || { echo "Expected unchanged M2 registration and matching training data" >&2; exit 1; }

P_SHA=$(control_digest "$P")
V_SHA=$(control_digest "$V")
{
  echo "CONTROLS_PINS prove_bin_sha256=$P_SHA verify_bin_sha256=$V_SHA registration_sha256=$REG_SHA"
  echo "CTRL honest-step1 rc=0 registered=true"
  echo "CTRL honest-step2 rc=0 registered=true"

  # These diagnostics exercise one named check at a time. Do not confuse an
  # unrelated refusal, a crash, or a message on stderr with a passing result.
  run_ctrl() {
    local name=$1 site=$2 rc=0 line; shift 2
    "$@" > "$C/$name.out" 2> "$C/$name.err" || rc=$?
    line=$(grep '^REFUSED' "$C/$name.out" || true)
    echo "CTRL $name rc=$rc first_refusal=${line:-NONE}"
    if [[ "$rc" -ne 1 || "$line" != "REFUSED $site ("*")" || "$line" == *$'\n'* ]] \
       || [[ "$site" == "F8Step Optimizer" && "$line" != *"(TV_OPT19 REFUSED site="*" why="*")" ]] \
       || grep -q 'TV_F8_STEP VERIFIED' "$C/$name.out"; then
      echo "ERROR: $name expected a single '$site' refusal (exit 1)" >&2
      touch "$FAIL_MARK"
    fi
  }

  # 3 adaptive prover-side semantic forgeries (F-grad-swap, F-clip, F-recast).
  recast_fixture=""
  for k in gradswap clip recast; do
    FO="$C/forge_$k"
    mkdir "$FO"
    set +e
    "$P" --out "$FO" --template "$MODEL_DIR/nano8m.zkll" --manifest "$MODEL_DIR/nano8m.manifest" \
      --data "$DATA" --steps 1 --verify-bin "$V" --forge "$k" > "$FO/prove.out" 2> "$FO/prove.err"
    rf=$?
    set -e
    hit=$(grep '^TV_F8_FORGE_CTRL ' "$FO/prove.out" || true)
    class="F-$k"
    if [[ "$k" == gradswap ]]; then class="F-grad-swap"; fi
    archive="$FO/step0001.tvf8"
    expected="TV_F8_FORGE_CTRL name=$k class=$class refused=true archive=$archive"
    if [[ "$rf" -eq 0 && -s "$archive" && "$hit" == "$expected"' site="REFUSED F8Step Optimizer (TV_OPT19 REFUSED site=o_end/c2p why="ScReduce")"' ]] \
       && ! grep -q 'TV_F8_STEP VERIFIED' "$FO/prove.out"; then
      echo "$hit"
      if [[ "$k" == recast ]]; then recast_fixture="$archive"; fi
    else
      echo "TV_F8_FORGE_CTRL name=$k class=F-$k refused=false prover_rc=$rf"
      touch "$FAIL_MARK"
    fi
  done

  # 6 wire/statement/handoff/dataset semantic tamper classes (must REFUSE, rc=1).
  # Reuse only the independently checked forward/backward side. Step 2
  # can have different scales and would stop at DeclaredFracs57 first.
  if [[ -n "$recast_fixture" ]]; then
    "$P" --tamper swapb8 "$S1" "$C/fmodel.tvf8" "$recast_fixture"
    batch1=$(awk 'NR==6 {print $2}' "$REGISTRATION")
    run_ctrl F-model-swap "F8Step Mr14Tie0xB8" "$V" --f8-step "$C/fmodel.tvf8" \
      --expect-or14-in "$START" --expect-batch "$batch1" --expect-dataset-root "$HD"
  else
    echo "ERROR: F-model-swap requires a completed F-recast control"
    touch "$FAIL_MARK"
  fi

  "$P" --tamper stepswap "$S1" "$C/fhyper.tvf8" "$S2"
  run_ctrl F-hyper "F8Step Optimizer" "$V" --f8-step "$C/fhyper.tvf8" --expect-dataset-root "$HD"

  "$P" --tamper opt19scale "$S1" "$C/fscale.tvf8"
  run_ctrl F-scale "F8Step Optimizer" "$V" --f8-step "$C/fscale.tvf8" --expect-or14-in "$START" --expect-dataset-root "$HD"

  "$P" --tamper mask "$S1" "$C/fmask.tvf8"
  run_ctrl F-mask "F8Step ModelExpectation" "$V" --f8-step "$C/fmask.tvf8" --expect-or14-in "$START" --expect-dataset-root "$HD"

  "$P" --tamper clip "$S1" "$C/fclipstmt.tvf8"
  run_ctrl F-clip-stmt "F8Step StepStatement" "$V" --f8-step "$C/fclipstmt.tvf8" --expect-or14-in "$START" --expect-dataset-root "$HD"

  "$P" --tamper recast "$S1" "$C/frecaststmt.tvf8" "$S2"
  run_ctrl F-recast-stmt "F8Step Mr14In" "$V" --f8-step "$C/frecaststmt.tvf8" --expect-or14-in "$START" --expect-dataset-root "$HD"

  "$P" --tamper dupbatch "$S2" "$C/fdup.tvf8" "$S1"
  run_ctrl F-dataset "F8Handoff BatchDistinct" "$V" --f8-chain "$S1" "$C/fdup.tvf8" --expect-start-or14 "$START" --expect-dataset-root "$HD"

  HDX=$(python3 -c "import sys; h=sys.argv[1]; print(('1' if h[0]!='1' else '2')+h[1:])" "$HD")
  run_ctrl F-dataset-root "F8Step DatasetRoot" "$V" --f8-step "$S1" --expect-or14-in "$START" --expect-dataset-root "$HDX"

  "$P" --tamper or14link "$S2" "$C/fhand.tvf8"
  run_ctrl F-handoff "F8Handoff Or14Link" "$V" --f8-chain "$S1" "$C/fhand.tvf8" --expect-start-or14 "$START" --expect-dataset-root "$HD"

  SX=$(python3 -c "import sys; h=sys.argv[1]; print(('1' if h[0]!='1' else '2')+h[1:])" "$START")
  run_ctrl F-handoff-start "F8Handoff Or14Link" "$V" --f8-chain "$S1" "$S2" --expect-start-or14 "$SX" --expect-dataset-root "$HD"
} | tee "$LOG"

if [ -f "$FAIL_MARK" ] || grep -q 'refused=false' "$LOG" \
   || grep -qE '^CTRL honest-.* rc=[^0]' "$LOG" \
   || grep -qE '^CTRL F-.* rc=([^1]|1[0-9])' "$LOG"; then
  echo "FORGERY_SUITE FAIL (see $LOG)" >&2
  exit 1
fi
echo "FORGERY_SUITE PASS (2/2 honest accepted, 9/9 semantic classes refused; log=$LOG)"
