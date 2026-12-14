#!/usr/bin/env bash
# ===========================================================================
# RESIDENCY PREFLIGHT — the first five minutes of any GPU box session.
#
# WHAT THIS IS FOR. A 2026-08-05 B300 session produced a full set of
# measurements at 0% GPU and nobody could tell from outside the process. The
# cause chain is worth stating because every link is still live in the code:
#
#   * `build.rs` emitted ONE `-arch=` and no `compute_XX`, so the binary held
#     SASS for exactly one capability and no PTX.
#   * The box was sm_103 (B300). sm_100 is B200. nvcc 12.4 has never heard of
#     sm_103 at all.
#   * Every launch therefore returned `cudaErrorNoKernelImageForDevice` --
#     while `cudaMalloc` KEPT SUCCEEDING, so buffers still reported
#     `on_device()` and the transfer ledger still filled up.
#   * Every `.cu` wrapper turns a CUDA error into a null return, and every
#     Rust caller reads null as "unavailable" and takes the CPU path.
#
# The result is a run that is VALID, VERIFIED, and entirely CPU -- and
# indistinguishable from a GPU run unless you look at the census. That is the
# whole reason this script exists: it costs five minutes and it refuses to
# let a paid session write down CPU numbers under a GPU heading.
#
# It is deliberately NOT part of `box_session_v2.sh`. That script measures;
# this one decides whether measuring is worth doing. Run it first, alone, and
# do not proceed on a FAIL.
#
# USAGE
#   scripts/residency_preflight.sh              # build + check
#   ZKML_CUDA_ARCH=sm_90 scripts/…              # pin the arch (faster build)
#   SKIP_BUILD=1 scripts/…                      # re-check an existing build
#
# EXIT CODES: 0 = go.  1 = stop, the session will produce CPU numbers.
# ===========================================================================
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO" || exit 1
SESSION="${SESSION:-$REPO/bench_logs/residency_preflight_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$SESSION"
LOG="$SESSION/preflight.log"
FAILED=0

say()  { printf '%s\n' "$*" | tee -a "$LOG"; }
pass() { printf '  \033[32mPASS\033[0m  %s\n' "$*" | tee -a "$LOG"; }
fail() { printf '  \033[31mFAIL\033[0m  %s\n' "$*" | tee -a "$LOG"; FAILED=1; }
warn() { printf '  \033[33mWARN\033[0m  %s\n' "$*" | tee -a "$LOG"; }

say "=== RESIDENCY PREFLIGHT  $(date -Iseconds)"
say "repo    $REPO"
say "HEAD    $(git rev-parse --short HEAD 2>/dev/null || echo '?')  dirty=$(git status --porcelain 2>/dev/null | wc -l)"
say "log     $LOG"
say ""

# ---------------------------------------------------------------------------
# 1. THE DEVICE. `nvidia-smi` reports compute capability directly; that is the
#    number the build has to be able to target, and reading it FIRST means the
#    arch comparison below is against fact rather than assumption.
# ---------------------------------------------------------------------------
say "--- 1. device"
if ! command -v nvidia-smi >/dev/null 2>&1; then
  fail "no nvidia-smi. There is no GPU here, or the container cannot see it."
  say ""; say "STOP. Nothing below can pass."; exit 1
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee -a "$LOG"
DEV_CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' .')"
if [ -z "$DEV_CC" ]; then
  warn "could not read compute_cap (old driver?). The arch check below is degraded."
else
  pass "device compute capability = sm_$DEV_CC"
fi

# MEMORY. The RSS model is 26.25 GiB + 3.562 GiB/layer, so L=16 needs ~83 GiB
# and should be budgeted at 90. Read the CGROUP, not the host: nproc and free
# report the HOST on these pods and have misled this project three times.
say ""
say "--- 2. container limits (cgroup, NOT nproc/free)"
if [ -f /sys/fs/cgroup/memory.max ]; then
  MM="$(cat /sys/fs/cgroup/memory.max)"
  if [ "$MM" = "max" ]; then
    say "  memory.max = max (uncapped; host total $(free -g | awk '/^Mem:/{print $2}') GiB)"
  else
    MG=$((MM / 1024 / 1024 / 1024))
    say "  memory.max = ${MG} GiB"
    [ "$MG" -lt 90 ] && warn "under 90 GiB: L=16 (~83 GiB, budget 90) may OOM. L=8 needs ~55."
  fi
fi
[ -f /sys/fs/cgroup/cpu.max ] && say "  cpu.max    = $(cat /sys/fs/cgroup/cpu.max)  (nproc says $(nproc) and is NOT the cap)"

# ---------------------------------------------------------------------------
# 3. THE TOOLCHAIN, and the one question that matters: can this nvcc even
#    NAME the device? If it cannot, a SASS-only build is silently useless and
#    PTX is the only thing that will run. That is not hypothetical -- it is
#    precisely the B300/12.4 case.
# ---------------------------------------------------------------------------
say ""
say "--- 3. toolchain"
if ! command -v nvcc >/dev/null 2>&1; then
  if [ -x /usr/local/cuda/bin/nvcc ]; then
    export PATH="/usr/local/cuda/bin:$PATH"
    warn "nvcc was not on PATH; using /usr/local/cuda/bin (the VM images do this)"
  else
    fail "nvcc not found. The build will silently produce a binary with NO KERNELS."
  fi
fi
if command -v nvcc >/dev/null 2>&1; then
  nvcc --version | tail -2 | tee -a "$LOG"
  if [ -n "$DEV_CC" ]; then
    if nvcc --list-gpu-arch 2>/dev/null | grep -qx "compute_$DEV_CC"; then
      pass "nvcc can target compute_$DEV_CC natively"
    else
      warn "nvcc CANNOT name compute_$DEV_CC. A SASS-only build produces no runnable"
      warn "kernel for this card. PTX must carry the run -- which is exactly what"
      warn "the default ZKML_CUDA_ARCH=all-major provides. Do NOT pin ZKML_CUDA_ARCH=sm_$DEV_CC."
    fi
  fi
fi

# ---------------------------------------------------------------------------
# 4. BUILD. Hard-fail here rather than forty minutes into a measurement.
# ---------------------------------------------------------------------------
say ""
say "--- 4. build (features=cuda_kernels, arch=${ZKML_CUDA_ARCH:-all-major})"
if [ "${SKIP_BUILD:-0}" = "1" ]; then
  warn "SKIP_BUILD=1 — checking whatever binary already exists"
else
  if cargo build --release --features cuda_kernels \
       --example resident_sound_train_bench >"$SESSION/build.log" 2>&1; then
    pass "built"
    grep -i "warning:.*NO PTX\|embeds NO PTX" "$SESSION/build.log" | tee -a "$LOG" && \
      fail "the build warned that it carries NO PTX — see src/nvcc_arch.rs"
  else
    fail "build FAILED — tail of $SESSION/build.log:"
    tail -25 "$SESSION/build.log" | tee -a "$LOG"
    say ""; say "STOP."; exit 1
  fi
fi

# ---------------------------------------------------------------------------
# 5. THE ACTUAL QUESTION: does a kernel fire?
#    ZKML_REQUIRE_RESIDENCY=1 makes a total CPU fall-through FATAL instead of
#    silent. L=1 so this costs a minute, not an hour.
# ---------------------------------------------------------------------------
say ""
say "--- 5. does a kernel actually fire? (L=1, REQUIRE_RESIDENCY=1)"
RUN="$SESSION/l1_residency.log"
ZKML_LAYERS=1 ZKML_REQUIRE_RESIDENCY=1 \
  ./target/release/examples/resident_sound_train_bench >"$RUN" 2>&1
RC=$?

grep -E "cuda_kernels feature|kernels compiled|built -arch|device 0" "$RUN" | tee -a "$LOG"
# THE ARCH VERDICT, made from INSIDE the process. Step 3 above compares the two
# capabilities from outside; this is the same comparison against the arch the
# BINARY was built with rather than the one the shell thinks it asked for.
grep -E "^  arch check:" "$RUN" | tee -a "$LOG"
grep -E "^  TOTAL|VERDICT|NEVER REACHED" "$RUN" | tee -a "$LOG"

if grep -q "VERDICT: NO device dispatch fired" "$RUN"; then
  fail "NOT ONE device dispatch fired. This binary would produce CPU timings"
  fail "under a GPU heading — the exact 2026-08-05 failure."
elif grep -qE "^  TOTAL +[1-9]" "$RUN"; then
  pass "device dispatches fired"
else
  warn "could not parse the census from $RUN — inspect it by hand before proceeding"
fi

# THE PARTIAL FAILURE, which a healthy TOTAL cannot show.
#
# The census reports FOUR states per site, not two, and its second column is
# `launchX`: a kernel WAS attempted and the `.cu` wrapper returned null. A run
# can have `TOTAL 9000 device` and still be executing part of the step on the
# CPU because one family of launches fails — and before the four-way split that
# was arithmetically invisible. Both checks below are new columns, so they can
# only ADD a refusal, never remove one.
if grep -qE "^  arch check:.*NO KERNEL IMAGE" "$RUN"; then
  fail "the census says this binary has NO KERNEL IMAGE for this device: every"
  fail "launch returns cudaErrorNoKernelImageForDevice while cudaMalloc keeps"
  fail "succeeding. Rebuild with a ZKML_CUDA_ARCH that carries PTX."
fi
# TOTAL row: `TOTAL <device> <launchX> <notres> <noKernel> <pct>`
LAUNCHX=$(awk '/^  TOTAL /{print $3}' "$RUN" | head -1)
if [ -n "${LAUNCHX:-}" ] && [ "$LAUNCHX" != "0" ]; then
  fail "$LAUNCHX kernel launch(es) were ATTEMPTED AND NULLED. Part of this step"
  fail "ran on the CPU under a GPU heading. Inspect the per-site rows in $RUN."
fi
[ $RC -ne 0 ] && fail "the bench exited $RC (REQUIRE_RESIDENCY assert, or a real failure)"
grep -q "VERIFIED" "$RUN" && pass "the step VERIFIED" || warn "no VERIFIED line found"

# ---------------------------------------------------------------------------
say ""
say "==========================================================================="
if [ "$FAILED" = "1" ]; then
  say "PREFLIGHT FAILED — DO NOT SPEND THE SESSION ON MEASUREMENTS."
  say ""
  say "The whole point of this script is that the failure mode is INVISIBLE"
  say "downstream: the run will proceed, verify, and produce numbers that are"
  say "CPU numbers. Fix the cause above, re-run this, and only then measure."
  say "Full log: $LOG"
  exit 1
fi
say "PREFLIGHT PASSED — the GPU is doing the work. Proceed to the measurements."
say "Full log: $LOG"
exit 0
