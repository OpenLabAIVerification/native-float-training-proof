#!/usr/bin/env bash
# M0-B, discriminating experiment for the d-sweep verdict.
#
# The d-sweep shows the per-activation-element cost RISING at large d. Two
# explanations are observationally similar at fixed seq:
#   (a) the prover has a genuinely super-linear cost in tensor elements, or
#   (b) the prover pays per WEIGHT element (O(d^2)) and, at seq 32, the weight
#       side simply outgrows the activation side.
# They separate under a SEQ sweep at FIXED d: (b) predicts the per-activation
# cost FALLS ~1/seq toward a flat floor (the weight work is amortised over more
# tokens); (a) predicts it stays put.
#
#   scripts/dscale_seq_sweep.sh [outdir]
set -euo pipefail
cd "$(dirname "$0")/.."

OUT=${1:-bench_logs/dscale_seq}
REPS=${REPS:-3}
DM_VARS=${DM_VARS:-10}          # d_model 1024, HELD FIXED
SEQS=${SEQS:-"5 6 7"}           # seq 32 / 64 / 128
LAYERS=${LAYERS:-2}
HEAD_VARS=${HEAD_VARS:-6}
VOCAB_VARS=${VOCAB_VARS:-12}
export RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-16}

# The RUSAGE line below IS the measurement. Without the wrapper `env` exits 127
# and the bench never runs, which reads as the bench failing (2026-09-24
# incident, `chat_prove.sh`'s `fatal_rc`). `-x`, not `command -v time`: bash's
# builtin `time` shadows the binary and answers yes.
[ -x /usr/bin/time ] || { echo "no /usr/bin/time — the RUSAGE line is this sweep's measurement. apt-get install -y time" >&2; exit 1; }

mkdir -p "$OUT"
CSV="$OUT/seqscale.csv"
: > "$CSV"
cargo build --release --example stark_train_model_bench

for r in $(seq 1 "$REPS"); do
  for ns in $SEQS; do
    log="$OUT/s$((1 << ns))_rep${r}.log"
    echo "=== [round $r] seq=$((1 << ns)) d=$((1 << DM_VARS)) -> $log"
    env ZKML_DM_VARS="$DM_VARS" ZKML_HEAD_VARS="$HEAD_VARS" ZKML_VOCAB_VARS="$VOCAB_VARS" \
        ZKML_SEQ_VARS="$ns" ZKML_LAYERS="$LAYERS" \
        ZKML_MEASURE_COMMIT=1 ZKML_HEAD_SCALE_DEBUG=1 \
        /usr/bin/time -f 'RUSAGE user=%U sys=%S elapsed=%e maxrssKB=%M' \
        ./target/release/examples/stark_train_model_bench small > "$log" 2>&1
    grep '^DSCALE_CSV' "$log" | sed "s/\$/,rep$r/" >> "$CSV"
  done
done
echo "--- collected: $CSV"
cat "$CSV"
