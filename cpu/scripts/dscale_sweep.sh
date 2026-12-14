#!/usr/bin/env bash
# M0-B: the d_model scaling sweep (CODESIGN_ARCHITECTURE §1/§6).
#
# Holds seq, batch, layer count and d_head FIXED and grows d_model by ADDING
# HEADS (the Llama convention), so the only thing that changes is model width.
# Each run emits one `DSCALE_CSV,...` line; this script tees the full logs and
# collects the CSV lines into one file for analysis.
#
#   scripts/dscale_sweep.sh [outdir]
#
# CPU only, --release, default features.
#
# ROUND-INTERLEAVED: the outer loop is the repetition and the inner loop is
# d_model, so every d is measured under the same machine conditions within a
# round. Blocking by d instead (all reps of d=2048 back to back) lets a
# background job that happens to overlap one block bias that d's number and
# hence the whole SLOPE, which is the quantity we care about. The analysis takes
# the min over rounds; interleaving is what makes that min unbiased across d.
set -euo pipefail
cd "$(dirname "$0")/.."

OUT=${1:-bench_logs/dscale}
REPS=${REPS:-5}
DMS=${DMS:-"8 9 10 11"}      # log2 d_model: 256 512 1024 2048
SEQ_VARS=${SEQ_VARS:-5}      # seq 32
LAYERS=${LAYERS:-2}
HEAD_VARS=${HEAD_VARS:-6}    # d_head 64, HELD FIXED
VOCAB_VARS=${VOCAB_VARS:-12} # vocab 4096, HELD FIXED
TAG=${TAG:-d}

# Pin the rayon pool: this is a 22-core desktop that also runs sibling agents, and
# an unpinned pool makes the small-d points (least parallel work per region) the
# noisiest, which would masquerade as a d-independent fixed cost.
export RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-16}

# The RUSAGE line below IS the measurement. Without the wrapper `env` exits 127
# and the bench never runs, which reads as the bench failing (2026-09-24
# incident, `chat_prove.sh`'s `fatal_rc`). `-x`, not `command -v time`: bash's
# builtin `time` shadows the binary and answers yes.
[ -x /usr/bin/time ] || { echo "no /usr/bin/time — the RUSAGE line is this sweep's measurement. apt-get install -y time" >&2; exit 1; }

mkdir -p "$OUT"
CSV="$OUT/${TAG}scale.csv"
[ "${APPEND:-0}" = 1 ] || : > "$CSV"

cargo build --release --example stark_train_model_bench

for r in $(seq 1 "$REPS"); do
  for nm in $DMS; do
    log="$OUT/${TAG}$((1 << nm))_rep${r}.log"
    echo "=== [round $r] d_model=$((1 << nm)) seq=$((1 << SEQ_VARS)) -> $log"
    # `%U %S %e` = user CPU, system CPU, elapsed. CPU time is far less sensitive
    # to a co-running job than wall time, so it is the cross-check on contention.
    env ZKML_DM_VARS="$nm" ZKML_HEAD_VARS="$HEAD_VARS" ZKML_VOCAB_VARS="$VOCAB_VARS" \
        ZKML_SEQ_VARS="$SEQ_VARS" ZKML_LAYERS="$LAYERS" \
        ZKML_MEASURE_COMMIT=1 ZKML_HEAD_SCALE_DEBUG=1 \
        /usr/bin/time -f 'RUSAGE user=%U sys=%S elapsed=%e maxrssKB=%M' \
        ./target/release/examples/stark_train_model_bench small > "$log" 2>&1
    grep '^DSCALE_CSV' "$log" | sed "s/\$/,rep$r/" >> "$CSV"
  done
done

echo "--- collected: $CSV"
cat "$CSV"
