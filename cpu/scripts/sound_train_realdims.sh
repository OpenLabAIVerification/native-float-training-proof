#!/usr/bin/env bash
# The REAL-DIMENSIONS run for the SOUND resident training step.
#
#   examples/resident_sound_train_bench.rs  --  prove_train_step_sound
#
# WHAT THIS IS FOR
#
# Nothing in this tree has ever driven the sound training prover at real
# dimensions. Every training cost figure the repo quotes is arithmetic over
# per-element constants. This script is the ladder that replaces one of them
# with an observation.
#
# WHY A LADDER AND NOT AN L=16 RUN
#
# A prior L=16 attempt was OOM-killed at 57 GB of host RAM. An OOM kill yields
# no timing, no scaling point and no diagnosis -- it is strictly worse than not
# starting. The proof is `head + L x layer` with NO cross-layer sharing in the
# encoding, so the per-layer marginal is exact and two rungs determine the line.
# An honest extrapolation from L=1,2,4 beats an L=16 attempt that dies.
#
# So: the ladder runs SMALLEST FIRST, records every rung, and if a rung dies the
# rungs below it are still on disk and still valid. Do not "fix" that by
# starting at 16.
#
# USAGE
#
#   bash scripts/sound_train_realdims.sh                  # ladder 1 2 4 8 16
#   LADDER="1 2" bash scripts/sound_train_realdims.sh     # just two rungs
#   OUT=/workspace/train bash scripts/sound_train_realdims.sh
#
# Run it under tmux. A dropped SSH must not kill a measurement.
#
#   tmux new -s train
#   bash scripts/sound_train_realdims.sh 2>&1 | tee /workspace/train_realdims.log

set -u -o pipefail
cd "$(dirname "$0")/.."

LADDER="${LADDER:-1 2 4 8 16}"
OUT="${OUT:-/tmp/zkml-trainbench/realdims}"
TIMEOUT="${TIMEOUT:-14400}"   # 4h per rung; a rung that hangs must not eat the night
mkdir -p "$OUT"

CSV="$OUT/ladder.csv"
ENVLOG="$OUT/environment.txt"

# ---------------------------------------------------------------------------
# THE REAL LLAMA-3.2-1B SHAPE
#
# ZKML_HEAD_VARS MUST BE EVEN: `attention.rs` requires head_dim to be a power of
# 4 for an exact 1/sqrt(d), so an odd value panics rather than mis-measuring.
# 6 -> d_head 64, which is what the checkpoint has.
# ---------------------------------------------------------------------------
export ZKML_SEQ_VARS="${ZKML_SEQ_VARS:-5}"        # seq 32
export ZKML_D_MODEL_VARS="${ZKML_D_MODEL_VARS:-11}"  # d_model 2048
export ZKML_D_FF_VARS="${ZKML_D_FF_VARS:-13}"     # d_ff 8192
export ZKML_HEAD_VARS="${ZKML_HEAD_VARS:-6}"      # d_head 64
export ZKML_Q_HEADS="${ZKML_Q_HEADS:-32}"
export ZKML_KV_HEADS="${ZKML_KV_HEADS:-8}"
export ZKML_VOCAB_VARS="${ZKML_VOCAB_VARS:-17}"   # padded vocab 131072

# The bench REFUSES this flag. Clearing it here so a leftover export in the
# box's shell produces a run rather than a panic five minutes in.
unset ZKML_TIMING_ONLY

BIN_DIR="${CARGO_TARGET_DIR:-target}/release/examples"
BENCH="$BIN_DIR/resident_sound_train_bench"

# ---------------------------------------------------------------------------
# 0. THE ENVIRONMENT RECORD
#
# cgroup `cpu.max` and `memory.max`, NOT nproc/free. On a container those read
# the HOST: a 16-vCPU / 175 GB container reports 256 cores / 1.5 TB, and
# mislabelling exactly that has already inverted one conclusion in this project.
# ---------------------------------------------------------------------------
{
  echo "date              $(date -Is)"
  echo "host              $(hostname)"
  echo "git commit        $(git rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "git dirty         $(git status --porcelain 2>/dev/null | wc -l) file(s)"
  echo "bench sha256      $(sha256sum prover/examples/resident_sound_train_bench.rs 2>/dev/null | cut -d' ' -f1)"
  echo
  echo "--- CONTAINER QUOTA (record THESE, not nproc/free) ---"
  echo "cpu.max           $(cat /sys/fs/cgroup/cpu.max 2>/dev/null || echo 'n/a (cgroup v1?)')"
  echo "memory.max        $(cat /sys/fs/cgroup/memory.max 2>/dev/null || echo 'n/a (cgroup v1?)')"
  echo "memory.high       $(cat /sys/fs/cgroup/memory.high 2>/dev/null || echo n/a)"
  echo "cpuset.cpus       $(cat /sys/fs/cgroup/cpuset.cpus.effective 2>/dev/null || echo n/a)"
  echo
  echo "--- HOST (context only; do NOT quote these as the box's resources) ---"
  echo "nproc             $(nproc)"
  echo "MemTotal          $(awk '/MemTotal/{print $2\" kB\"}' /proc/meminfo)"
  echo
  echo "--- SHAPE ---"
  for v in ZKML_SEQ_VARS ZKML_D_MODEL_VARS ZKML_D_FF_VARS ZKML_HEAD_VARS \
           ZKML_Q_HEADS ZKML_KV_HEADS ZKML_VOCAB_VARS; do
    echo "$v${v:+  }= ${!v}"
  done
  echo "LADDER            $LADDER"
} | tee "$ENVLOG"

echo
echo "== building =="
cargo build --release --example resident_sound_train_bench || {
  echo "FAIL: the bench does not build"; exit 1;
}

echo "L,verified,wall_s,witness_s,commit_s,prove_s,verify_s,tie_measured_B,tie_declared_B,tie_records,reveal_B,peak_rss_B,exit" > "$CSV"

# ---------------------------------------------------------------------------
# 1. THE LADDER
# ---------------------------------------------------------------------------
died_at=""
for L in $LADDER; do
  echo
  echo "================================================================"
  echo "==  RUNG L=$L"
  echo "================================================================"
  log="$OUT/L$L.log"
  ZKML_LAYERS=$L timeout "$TIMEOUT" "$BENCH" > "$log" 2>&1
  rc=$?
  # Peak RSS from the bench's own VmHWM read; if the process was killed the
  # line will be absent, which is itself the datum.
  g() { grep -oP "$1" "$log" | head -1; }
  ver=$(grep -c 'VERIFIED=true' "$log")
  wall=$(g '(?<=^\[WALL\] )[0-9.]+')
  b=$(grep -m1 '^BUCKETS' "$log")
  wf=$(grep -oP '(?<=witness\.fwd )[0-9.]+' <<<"$b")
  wb=$(grep -oP '(?<=witness\.bwd )[0-9.]+' <<<"$b")
  cm=$(grep -oP '(?<=setup\.commit )[0-9.]+' <<<"$b")
  pv=$(grep -oP '(?<=PROVE )[0-9.]+' <<<"$b")
  vf=$(grep -oP '(?<=verify )[0-9.]+' <<<"$b")
  tm=$(g '(?<=MEASURED  )[0-9]+(?= B)')
  td=$(g '(?<=`master_tie_bytes` = )[0-9]+')
  trc=$(g '[0-9]+(?= revealed records)')
  rv=$(g '(?<=\[REVEAL\] measured )[0-9]+')
  rss=$(grep -oP '(?<= = )[0-9]+(?= bytes)' "$log" | head -1)
  wit=$(python3 -c "print(f'{float('${wf:-0}')+float('${wb:-0}'):.6f}')" 2>/dev/null || echo "")

  echo "$L,$([ "$ver" -gt 0 ] && echo true || echo false),${wall:-},${wit:-},${cm:-},${pv:-},${vf:-},${tm:-},${td:-},${trc:-},${rv:-},${rss:-},$rc" >> "$CSV"

  if [ $rc -ne 0 ]; then
    echo
    echo "*** RUNG L=$L FAILED (exit $rc). ***"
    if [ $rc -eq 137 ] || grep -qi 'killed\|out of memory' "$log"; then
      echo "    Looks like an OOM KILL. That is the failure this ladder exists to survive:"
      echo "    every rung below L=$L is already in $CSV and is still valid."
    fi
    echo "    Last lines of $log:"
    tail -15 "$log" | sed 's/^/      /'
    died_at=$L
    echo "    STOPPING the ladder (higher rungs can only be worse)."
    break
  fi

  grep -E '^(BUCKETS|HEADLINE|\[MEM\] MEASURED|\[WALL\])' "$log" | sed 's/^/    /'
  grep -E 'MEASURED  [0-9]+ B' "$log" | sed 's/^/    /'
done

# ---------------------------------------------------------------------------
# 2. THE SCALING LAW
#
# Least-squares over the rungs that completed. The intercept is the head +
# embedding term (paid once); the slope is the per-layer marginal. Both are
# MEASURED. The L=16 figure this prints is DERIVED and must be labelled as such
# wherever it is quoted.
# ---------------------------------------------------------------------------
echo
echo "================================================================"
echo "==  SCALING LAW  (fit over the completed rungs)"
echo "================================================================"
python3 - "$CSV" "${died_at:-}" <<'PY'
import csv, sys
rows = [r for r in csv.DictReader(open(sys.argv[1])) if r['verified'] == 'true']
died = sys.argv[2] if len(sys.argv) > 2 else ''
if len(rows) < 2:
    print(f"  only {len(rows)} verified rung(s) -- need 2 to fit a line.")
    sys.exit(0)
def fit(col):
    pts = [(int(r['L']), float(r[col])) for r in rows if r[col]]
    if len(pts) < 2: return None
    n = len(pts); sx = sum(p[0] for p in pts); sy = sum(p[1] for p in pts)
    sxx = sum(p[0]**2 for p in pts); sxy = sum(p[0]*p[1] for p in pts)
    d = n*sxx - sx*sx
    if d == 0: return None
    m = (n*sxy - sx*sy)/d
    return m, (sy - m*sx)/n
print(f"  rungs fitted: {[int(r['L']) for r in rows]}"
      + (f"   (L={died} DIED -- higher rungs unmeasured)" if died else ""))
print()
for col, unit, scale in [('prove_s','s',1), ('commit_s','s',1), ('witness_s','s',1),
                         ('verify_s','s',1), ('wall_s','s',1),
                         ('tie_measured_B','GiB',1/1024**3), ('reveal_B','GiB',1/1024**3),
                         ('peak_rss_B','GiB',1/1024**3)]:
    f = fit(col)
    if not f: continue
    m, c = f
    warn = ""
    if c < 0:
        # A negative intercept is not physical: L=0 cannot cost less than
        # nothing. It means either the rungs are contaminated by contention
        # (another job on the box) or the cost is SUPERLINEAR in L, and in both
        # cases a straight-line extrapolation to L=16 UNDERSTATES the answer.
        warn = "  <-- NEGATIVE INTERCEPT: noisy or superlinear; this L=16 is a LOWER bound"
    print(f"  {col:<16} = {m*scale:>12.4f} {unit}/layer * L  +  {c*scale:>12.4f} {unit}"
          f"   -> L=16: {(m*16+c)*scale:>12.4f} {unit}  [DERIVED]{warn}")
print()
print("  MEASURED = the rungs above. DERIVED = the L=16 column, unless a verified")
print("  L=16 rung is in the table. Label it that way in RESULTS_TRAINING.md.")
PY

echo
echo "artifacts:  $CSV"
echo "            $ENVLOG"
echo "            $OUT/L*.log"
[ -n "$died_at" ] && echo "NOTE: the ladder stopped at L=$died_at. Rungs below it are valid." && exit 1
exit 0
