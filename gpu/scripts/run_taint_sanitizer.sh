#!/usr/bin/env bash
# Portable D38 --strict SASS taint + 4/4 compute-sanitizer (KATs + composed binary + Arm P).
# Author: Deepak Buddha.
#
# Usage:
#   bash scripts/run_taint_sanitizer.sh \
#     --work ./artifacts/taint_san \
#     --model-dir ./artifacts/model \
#     --data ./artifacts/data/train.bin \
#     [--profile release] [--phase all|taint|kat|composed] [--jobs 8] [--san-jobs 6]
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
PROVER="$ROOT/prover"
WORK=""
MODEL_DIR=""
DATA=""
PROFILE="release"
BIN_DIR=""
PHASE="all"
JOBS=8
SAN_JOBS=6

while [ $# -gt 0 ]; do
  case "$1" in
    --work) WORK=$2; shift 2;;
    --model-dir) MODEL_DIR=$2; shift 2;;
    --data) DATA=$2; shift 2;;
    --profile) PROFILE=$2; shift 2;;
    --bin-dir) BIN_DIR=$2; shift 2;;
    --phase) PHASE=$2; shift 2;;
    --jobs) JOBS=$2; shift 2;;
    --san-jobs) SAN_JOBS=$2; shift 2;;
    -h|--help) sed -n '2,10p' "$0"; exit 0;;
    *) echo "unknown option: $1" >&2; exit 2;;
  esac
done

[ -n "$WORK" ] || { echo "need --work DIR" >&2; exit 2; }
WORK=$(mkdir -p "$WORK" && cd "$WORK" && pwd)

GATE_FAIL=0

if [ "$PHASE" = "all" ] || [ "$PHASE" = "taint" ] || [ "$PHASE" = "kat" ]; then
  echo "=== 1. 16/16 cuda/tv/*.cu lib+prod --strict SASS taint & 4/4 KAT sanitizer ==="
  set +e
  bash "$HERE/internal/cuda_taint_sweep.sh" \
    --src "$PROVER" \
    --work "$WORK/sweep" \
    --phase "$([ "$PHASE" = "all" ] && echo all || echo "$PHASE")" \
    --forms lib,prod \
    --tools memcheck,synccheck,racecheck,initcheck \
    --jobs "$JOBS" --san-jobs "$SAN_JOBS"
  sweep_rc=$?
  set -e
  mkdir -p "$WORK/taint" "$WORK/sanitizer"
  cp -a "$WORK/sweep/taint/." "$WORK/taint/" 2>/dev/null || true
  cp -a "$WORK/sweep/sanitizer/." "$WORK/sanitizer/" 2>/dev/null || true
  if [ "$PHASE" = "kat" ] && [ "$sweep_rc" -ne 0 ]; then
    echo "FAIL: kat sweep exited non-zero ($sweep_rc)" >&2
    GATE_FAIL=1
  elif [ "$sweep_rc" -ne 0 ] && [ "$sweep_rc" -ne 1 ]; then
    echo "FAIL: cuda_taint_sweep.sh crashed with rc=$sweep_rc" >&2
    GATE_FAIL=1
  fi
  if [ "$PHASE" = "all" ] || [ "$PHASE" = "taint" ]; then
    grep -q '^TAINT_CONTROL PASS' "$WORK/taint/control/CONTROL.txt" 2>/dev/null || {
      echo "FAIL: taint positive control missing TAINT_CONTROL PASS (sweep_rc=$sweep_rc)" >&2
      GATE_FAIL=1
    }
    python3 - "$WORK/taint/SUMMARY_TAINT.txt" << 'PY' || GATE_FAIL=1
import sys
p = sys.argv[1]
txt = open(p, encoding="utf-8").read()
counts = {"lib": 0, "prod": 0}
for ln in txt.splitlines():
    parts = [x.strip() for x in ln.split("|")]
    if len(parts) < 10 or parts[1] not in counts:
        continue
    form = parts[1]
    counts[form] += 1
    fn, cnt, taint, res, verd = parts[0], parts[6], parts[7], parts[8], parts[9]
    rm = res.split()
    if len(rm) < 4 or rm[1] != "0" or rm[2] != "0" or rm[3] != "0":
        sys.exit(f"FAIL: {form}/{fn} nonzero stack/local/ldl_stl: {res}")
    if fn == "rg_table.cu":
        if cnt != "0/0/2/0/0/0/0":
            sys.exit(f"FAIL: {form}/rg_table.cu unexpected taint {cnt}")
    else:
        if cnt != "0/0/0/0/0/0/0" or taint != "TAINT_PASS" or not verd.startswith("PASS"):
            sys.exit(f"FAIL: {form}/{fn} taint={taint} cnt={cnt} verd={verd}")
if counts["lib"] < 16 or counts["prod"] < 16:
    sys.exit(f"FAIL: expected >= 16 lib and >= 16 prod rows, got {counts}")
print(f"TAINT_GATE_CHECK PASS lib={counts['lib']} prod={counts['prod']} (only documented OC6 rg_table index=2)")
PY
  fi
  if [ "$PHASE" = "all" ] || [ "$PHASE" = "kat" ]; then
    grep -q '^TV_SANITIZE_CONTROL PASS' "$WORK/sanitizer/control.log" 2>/dev/null || {
      echo "FAIL: sanitizer positive control missing TV_SANITIZE_CONTROL PASS (sweep_rc=$sweep_rc)" >&2
      GATE_FAIL=1
    }
    grep -q "TV_SAN_SWEEP PASS" "$WORK/sanitizer/SUMMARY_SAN.txt" 2>/dev/null || {
      echo "FAIL: sanitizer/SUMMARY_SAN.txt missing TV_SAN_SWEEP PASS (sweep_rc=$sweep_rc)" >&2
      GATE_FAIL=1
    }
  fi
fi

if [ "$PHASE" = "all" ] || [ "$PHASE" = "composed" ]; then
  [ -n "$MODEL_DIR" ] && [ -n "$DATA" ] || { echo "composed phase needs --model-dir and --data" >&2; exit 2; }
  BIN_DIR=${BIN_DIR:-"${CARGO_TARGET_DIR:-$ROOT/target}/$PROFILE"}
  P="$BIN_DIR/tv_f8_m2_prove"
  V="$BIN_DIR/tv_m2_verify"
  [ -x "$P" ] && [ -x "$V" ] || { echo "Missing binaries in $BIN_DIR." >&2; exit 2; }
  mkdir -p "$WORK/sanitizer" "$WORK/comp_run"
  P_SHA=$(sha256sum "$P" | awk '{print $1}')
  V_SHA=$(sha256sum "$V" | awk '{print $1}')
  CSUM="$WORK/sanitizer/COMPOSED_SAN.txt"
  echo "COMPOSED_SAN_PINS prove_bin_sha256=$P_SHA verify_bin_sha256=$V_SHA" > "$CSUM"

  for tool in memcheck synccheck; do
    echo "=== 2. Composed binary compute-sanitizer --tool $tool ==="
    cdir="$WORK/comp_run/$tool"
    rm -rf "$cdir" && mkdir -p "$cdir"
    log="$WORK/sanitizer/composed_${tool}.log"
    t0=$(date +%s.%N)
    set +e
    timeout 1800 env ZKML_DEVPOOL=0 ZKML_DEVPOOL_ARENA=0 ZKML_DEVPOOL_KEEP_SEGS=0 ZKML_AK3_POOL=0 \
      compute-sanitizer --tool "$tool" --error-exitcode 99 \
      "$P" --out "$cdir" --template "$MODEL_DIR/nano8m.zkll" --manifest "$MODEL_DIR/nano8m.manifest" \
      --data "$DATA" --steps 1 --verify-bin "$V" --keep-steps 1 > "$log" 2>&1
    rc=$?
    set -e
    t1=$(date +%s.%N)
    sum=$(grep -E "ERROR SUMMARY|RACECHECK SUMMARY" "$log" | tail -1 || true)
    echo "SAN_DONE composed $tool exit=$rc wall_s=$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.1f", b-a}') ${sum:-NO_SUMMARY}" | tee -a "$CSUM"
    if [ "$rc" -ne 0 ] || ! echo "$sum" | grep -q "ERROR SUMMARY: 0 errors"; then
      echo "FAIL: composed $tool rc=$rc sum=${sum:-NONE}" >&2
      GATE_FAIL=1
    fi
  done

  echo "=== 3. Composed Arm P poison-pair gate (0xa5 and 0x3c across all 3 pools) ==="
  for pz in a5 3c; do
    pdir="$WORK/comp_run/arm_p_$pz"
    rm -rf "$pdir" && mkdir -p "$pdir"
    t0=$(date +%s.%N)
    set +e
    env ZKML_OZAKI_POISON="$pz" ZKML_AK3_POISON="$pz" ZKML_DEVPOOL_POISON="$pz" \
      "$P" --out "$pdir" --template "$MODEL_DIR/nano8m.zkll" --manifest "$MODEL_DIR/nano8m.manifest" \
      --data "$DATA" --steps 1 --verify-bin "$V" --keep-steps 1 > "$WORK/sanitizer/arm_p_$pz.out" 2> "$WORK/sanitizer/arm_p_$pz.err"
    rc=$?
    set -e
    t1=$(date +%s.%N)
    vok=$(grep -c "verified_out_of_process=true" "$WORK/sanitizer/arm_p_$pz.out" || true)
    echo "ARM_P poison=$pz exit=$rc verified_oop=$vok wall_s=$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.1f", b-a}') prove_bin_sha256=$P_SHA verify_bin_sha256=$V_SHA" | tee -a "$CSUM"
    if [ "$rc" -ne 0 ] || [ "$vok" -lt 1 ]; then
      echo "FAIL: Arm P poison=$pz rc=$rc verified_oop=$vok" >&2
      GATE_FAIL=1
    fi
  done
fi

if [ "$GATE_FAIL" -ne 0 ]; then
  echo "TAINT_SANITIZER FAIL work=$WORK" >&2
  exit 1
fi
echo "TAINT_SANITIZER PASS work=$WORK"
