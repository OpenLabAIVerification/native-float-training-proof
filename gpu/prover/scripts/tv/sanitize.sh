#!/usr/bin/env bash
# compute-sanitizer gate for a TV harness. Author: Deepak Buddha (Lane 6).
# Fail closed: a missing tool, a missing summary line, a zero check count or a
# non-zero error count is a FAIL.
#
# Run mode:
#   sanitize.sh [--tools memcheck,racecheck,initcheck,synccheck] [--min-checks N]
#               [--out DIR] [--pass-re ERE] <binary> [binary args...]
#   Runs the binary once per tool under compute-sanitizer. Per tool it needs:
#   exit 0, 0 errors in the tool's summary line, the binary's own PASS line
#   (default ERE '(_KAT|_GATE|_SELF) PASS') and a 'checks_ok=N' line with
#   N >= --min-checks (default 1) and no 'checks_bad=' above 0.
#   Last line: TV_SANITIZE PASS tools=4 checks_ok=N | TV_SANITIZE FAIL <why>
#
# Control mode (the positive control: each tool must catch its planted bug):
#   sanitize.sh --control <sm_90|sm_120> [--out DIR]
#   Builds 4 tiny planted-bug programs (out-of-bounds write, shared-memory
#   race, uninitialized read, divergent barrier) and requires the matching
#   tool to report at least 1 error and a clean program to report 0.
#   Last line: TV_SANITIZE_CONTROL PASS | FAIL <why>
#
# Env: TV_SAN_TIMEOUT seconds per tool run (default 3600).
set -u

tools="memcheck racecheck initcheck synccheck"
min_checks=1
out=""
pass_re='(_KAT|_GATE|_SELF) PASS'
mode=run
arch=""

usage() { sed -n '2,24p' "$0"; exit 2; }

while [ $# -gt 0 ]; do
  case "$1" in
    --tools) tools=${2//,/ }; shift 2;;
    --min-checks) min_checks=$2; shift 2;;
    --out) out=$2; shift 2;;
    --pass-re) pass_re=$2; shift 2;;
    --control) mode=control; arch=${2:-}; shift 2;;
    -h|--help) usage;;
    *) break;;
  esac
done

fail() { echo "$1 FAIL $2"; exit 1; }
tag=TV_SANITIZE; [ "$mode" = control ] && tag=TV_SANITIZE_CONTROL

command -v compute-sanitizer >/dev/null 2>&1 || fail "$tag" "compute-sanitizer not found"
[ -n "$out" ] || out=$(mktemp -d "${TMPDIR:-/tmp}/tv_san.XXXXXX")
mkdir -p "$out"
tmo=${TV_SAN_TIMEOUT:-3600}
tmo_cmd=""; command -v timeout >/dev/null 2>&1 && tmo_cmd="timeout $tmo"

tool_flags() {
  case "$1" in
    memcheck) echo "--tool memcheck --leak-check full --report-api-errors all";;
    racecheck) echo "--tool racecheck --racecheck-report all";;
    initcheck) echo "--tool initcheck";;
    synccheck) echo "--tool synccheck";;
    *) return 1;;
  esac
}

# errors_of <tool> <log>: prints the error count of the tool's summary line,
# or "none" when the summary line is missing.
errors_of() {
  local line
  if [ "$1" = racecheck ]; then
    line=$(grep -E 'RACECHECK SUMMARY: [0-9]+ hazard' "$2" | tail -n 1)
    [ -n "$line" ] || { echo none; return; }
    # "N hazard(s) displayed (E errors, W warnings)": errors and warnings both count
    echo "$line" | sed -E 's/.*SUMMARY: ([0-9]+) hazard.*/\1/'
  else
    line=$(grep -E 'ERROR SUMMARY: [0-9]+ error' "$2" | tail -n 1)
    [ -n "$line" ] || { echo none; return; }
    echo "$line" | sed -E 's/.*ERROR SUMMARY: ([0-9]+) error.*/\1/'
  fi
}

run_tool() { # run_tool <tool> <log> <cmd...>; sets rc
  local t=$1 log=$2; shift 2
  # shellcheck disable=SC2046
  $tmo_cmd compute-sanitizer $(tool_flags "$t") --error-exitcode 99 --show-backtrace no "$@" > "$log" 2>&1
  rc=$?
}

if [ "$mode" = control ]; then
  [ -n "$arch" ] || usage
  command -v nvcc >/dev/null 2>&1 || fail "$tag" "nvcc not found"
  src="$out/control"; mkdir -p "$src"
  cat > "$src/common.h" <<'EOF'
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("cuda error %s\n", cudaGetErrorString(e_)); } } while (0)
EOF
  cat > "$src/oob.cu" <<'EOF'
#include "common.h"
__global__ void k(int* p, int bad) { p[threadIdx.x + (bad ? 4096 : 0)] = 1; }
int main(int argc, char** argv) {
  int bad = argc > 1; int* d; CK(cudaMalloc(&d, 64 * sizeof(int))); CK(cudaMemset(d, 0, 64 * sizeof(int)));
  k<<<1, 32>>>(d, bad); CK(cudaDeviceSynchronize()); CK(cudaFree(d)); printf("CONTROL_RAN\n"); return 0;
}
EOF
  cat > "$src/race.cu" <<'EOF'
#include "common.h"
__global__ void k(int* o, int bad) {
  volatile __shared__ int s[128];
  s[threadIdx.x] = (int)threadIdx.x + 1;
  if (!bad) __syncthreads();
  o[threadIdx.x] = s[(threadIdx.x + 32) & 127];
}
int main(int argc, char** argv) {
  int bad = argc > 1; int* d; CK(cudaMalloc(&d, 128 * sizeof(int))); CK(cudaMemset(d, 0, 128 * sizeof(int)));
  k<<<1, 128>>>(d, bad); CK(cudaDeviceSynchronize()); CK(cudaFree(d)); printf("CONTROL_RAN\n"); return 0;
}
EOF
  cat > "$src/init.cu" <<'EOF'
#include "common.h"
__global__ void k(const int* in, int* o) { o[threadIdx.x] = in[threadIdx.x]; }
int main(int argc, char** argv) {
  int bad = argc > 1; int *a, *b; CK(cudaMalloc(&a, 64 * sizeof(int))); CK(cudaMalloc(&b, 64 * sizeof(int)));
  if (!bad) CK(cudaMemset(a, 0, 64 * sizeof(int)));
  k<<<1, 32>>>(a, b); CK(cudaDeviceSynchronize()); CK(cudaFree(a)); CK(cudaFree(b)); printf("CONTROL_RAN\n"); return 0;
}
EOF
  cat > "$src/sync.cu" <<'EOF'
#include "common.h"
__global__ void k(int* o, int bad) {
  __syncwarp(bad ? 0x0000ffffu : 0xffffffffu);
  o[threadIdx.x] = 1;
}
int main(int argc, char** argv) {
  int bad = argc > 1; int* d; CK(cudaMalloc(&d, 64 * sizeof(int))); CK(cudaMemset(d, 0, 64 * sizeof(int)));
  k<<<1, 32>>>(d, bad); CK(cudaDeviceSynchronize()); CK(cudaFree(d)); printf("CONTROL_RAN\n"); return 0;
}
EOF
  rc_all=0
  for pair in "memcheck:oob" "racecheck:race" "initcheck:init" "synccheck:sync"; do
    t=${pair%%:*}; p=${pair##*:}
    nvcc -O1 -std=c++17 -arch="$arch" -I"$src" "$src/$p.cu" -o "$src/$p" > "$src/$p.build.log" 2>&1 \
      || fail "$tag" "build of $p failed (see $src/$p.build.log)"
    run_tool "$t" "$out/ctl_${t}_clean.log" "$src/$p"
    n=$(errors_of "$t" "$out/ctl_${t}_clean.log"); rc_clean=$rc
    run_tool "$t" "$out/ctl_${t}_bad.log" "$src/$p" bad
    m=$(errors_of "$t" "$out/ctl_${t}_bad.log"); rc_bad=$rc
    if [ "$n" = 0 ] && [ "$rc_clean" = 0 ] && [ "$m" != none ] && [ "$m" -ge 1 ] 2>/dev/null && [ "$rc_bad" != 0 ]; then
      echo "CONTROL $t ok clean_errors=0 planted_errors=$m planted_rc=$rc_bad"
    else
      echo "CONTROL $t WRONG clean_errors=$n clean_rc=$rc_clean planted_errors=$m planted_rc=$rc_bad"; rc_all=1
    fi
  done
  [ $rc_all = 0 ] && { echo "TV_SANITIZE_CONTROL PASS tools=4"; exit 0; }
  fail "$tag" "a tool missed its planted bug or flagged the clean program"
fi

[ $# -ge 1 ] || usage
bin=$1
[ -x "$bin" ] || fail "$tag" "binary not executable: $bin"
total_checks=0; ntools=0
for t in $tools; do
  tool_flags "$t" >/dev/null || fail "$tag" "unknown tool $t"
  log="$out/san_${t}.log"
  run_tool "$t" "$log" "$@"
  n=$(errors_of "$t" "$log")
  [ "$n" != none ] || fail "$tag" "$t: no summary line in $log"
  [ "$n" = 0 ] || fail "$tag" "$t: $n errors (see $log)"
  [ "$rc" = 0 ] || fail "$tag" "$t: exit code $rc with 0 errors (see $log)"
  grep -Eq "$pass_re" "$log" || fail "$tag" "$t: no PASS line from the binary (ERE $pass_re)"
  line=$(grep -E 'checks_ok=[0-9]+' "$log" | tail -n 1)
  [ -n "$line" ] || fail "$tag" "$t: no checks_ok=N line from the binary"
  ok=$(echo "$line" | sed -E 's/.*checks_ok=([0-9]+).*/\1/')
  [ "$ok" -ge "$min_checks" ] 2>/dev/null || fail "$tag" "$t: checks_ok=$ok below --min-checks $min_checks"
  bad=$(echo "$line" | sed -nE 's/.*checks_bad=([0-9]+).*/\1/p')
  [ -z "$bad" ] || [ "$bad" = 0 ] || fail "$tag" "$t: checks_bad=$bad"
  echo "SAN $t errors=0 checks_ok=$ok rc=$rc PASS"
  total_checks=$ok; ntools=$((ntools + 1))
done
[ "$ntools" -ge 1 ] || fail "$tag" "no tool ran"
echo "TV_SANITIZE PASS tools=$ntools checks_ok=$total_checks"
