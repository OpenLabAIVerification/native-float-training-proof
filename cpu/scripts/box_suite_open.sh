#!/usr/bin/env bash
# The workspace suite, open profile — the gate of record.
#
# BASELINE TO BEAT: 2004 passed, 0 failed, 44 ignored, at `8a39280` on the
# 2026-09-23 CPU box. As of 2026-09-25 the shared branch is 65 commits and 31
# Rust files past that, with no automated gate in between.
#
# WHY `open` AND NOT BOTH PROFILES. The ambient `private-weights` run produces
# ~332 failures BY DESIGN: every fixture assumes `open` defaults and sets its own
# arms, while the bundle supplies defaults underneath, and at toy widths the
# bundle refuses BY NAME — which is correct product behaviour, not breakage. Do
# not "fix" those by weakening refusals. The private-weights gate is quoted
# separately as: this open run + the tests that set the profile themselves + the
# real-checkpoint private-weights out-of-process round trip.
#
# NO `--lib`. `cargo test --workspace --lib` skips `tests/` entirely — 3 targets
# instead of 18 — and that gap has hidden three separate breakages that were all
# reported green at the time, including a seven-hour-stale `zkml_verify_file`
# failing honest proofs.
#
# RUN THIS ALONE. Not beside the #64 sweep: that sweep's whole output is
# TIMINGS, and two CPU-bound jobs on 13.6 vCPU would contaminate them.
set -uo pipefail

REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
OUT="${OUT:-/root/suite-open-$(date +%Y%m%d-%H%M)}"
TARGET="${CARGO_TARGET_DIR:-/root/target-wexpsweep}"   # reuse the sweep's warm cache
JOBS="${JOBS:-13}"
# `release` (default) or `debug` — see the note above the test command.
SUITE_PROFILE="${SUITE_PROFILE:-release}"
case "$SUITE_PROFILE" in release) PROF_FLAG=--release;; debug) PROF_FLAG=;; *) echo "SUITE_PROFILE must be release|debug" >&2; exit 2;; esac                                     # 13.6 vCPU container; never the host's 128
mkdir -p "$OUT"

export PATH=/root/.cargo/bin:$PATH
export CARGO_TARGET_DIR="$TARGET"
export ZKML_PRIVACY_PROFILE=open
cd "$REPO"

echo "== building ALL targets first"
# --all-targets so every `tests/` and `examples/` target builds, AND so the
# binaries that gates SHELL OUT TO are current. A stale `zkml_verify_file` is
# the specific trap: it once reported "REFUSED (undecodable)" on an honest proof
# for seven hours purely because nothing had rebuilt it.
cargo build $PROF_FLAG --workspace --all-targets -j "$JOBS" 2>&1 | tail -5
echo "== binaries and their mtimes (a gate that shells out reads THESE)"
ls -l --time-style=+%H:%M "$TARGET"/$SUITE_PROFILE/zkml_* 2>/dev/null | awk '{print "  " $6, $7}'

# RELEASE, and the trade is named rather than hidden: release drops 384
# `debug_assert*` AND Rust's integer overflow panics (`[profile.release]` sets
# only lto, so overflow-checks defaults off). In a field-arithmetic codebase an
# overflow that PANICS in debug silently WRAPS in release, which is exactly
# where a soundness bug hides. Release is ~5.4x faster by the repo's own
# measurement (Cargo.toml:69, "debug is 108s vs release 20s").
# So: release is the per-PR gate, debug is the pre-merge-to-share-inference gate.
# A debug attempt on 2026-09-25 ran 1h25m on the FIRST of 18 targets and was
# abandoned. Set SUITE_PROFILE=debug to take that arm deliberately.
echo "== cargo test $PROF_FLAG --workspace --no-fail-fast  (privacy=open, cargo=$SUITE_PROFILE, no --lib)"
START=$(date +%s)
cargo test $PROF_FLAG --workspace --no-fail-fast -j "$JOBS" > "$OUT/suite_open.log" 2>&1
RC=$?
ELAPSED=$(( $(date +%s) - START ))

echo "== rc=$RC  elapsed=${ELAPSED}s ($((ELAPSED/60)) min)"
grep -aE "^test result:" "$OUT/suite_open.log" | awk '
  {p+=$4; f+=$6; i+=$8}
  END {printf "   TOTAL passed=%d failed=%d ignored=%d\n", p, f, i}'
echo "   baseline at 8a39280: passed=2004 failed=0 ignored=44"

if [ "$RC" -ne 0 ]; then
  echo "== FAILURES (names only; full log in $OUT/suite_open.log)"
  grep -aE "^(failures:|    [a-z_:]+)" "$OUT/suite_open.log" | head -40
fi

# The elapsed time is not a by-product — it is the number that decides whether
# tier B of docs/CI.md can live on a 4-vCPU hosted runner or needs a self-hosted
# one. Record it with the shape and the vCPU count in the run notes.
echo
echo "== FOR docs/CI.md TIER B: suite took ${ELAPSED}s on ${JOBS} vCPU."
echo "   A 4-vCPU hosted runner is ~3.4x fewer cores; the hosted job ceiling is 6 h."
echo "== rsync back now:  rsync -av <box>:$OUT/ ./suite-open/"
