#!/usr/bin/env bash
# M0-B: cast-size histograms at the two ends of the d sweep.
#
# The histogram buckets casts by n_vars, so weight-sized casts (n_vars ≈
# log2(d·d_ff), O(d²) elements) are directly separable from activation-sized
# ones (n_vars ≈ log2(seq·d_head) per head, O(d) elements in total). That is the
# structural evidence behind the "cast bucket is per-WEIGHT-element" verdict.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${1:-bench_logs/dscale_hist}
mkdir -p "$OUT"
export RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-16}
export ZKML_HEAD_VARS=6 ZKML_VOCAB_VARS=12 ZKML_SEQ_VARS=5 ZKML_LAYERS=2 ZKML_CAST_HIST=1
for nm in ${DMS:-8 11}; do
  echo "=== cast histogram at d=$((1 << nm))"
  ZKML_DM_VARS="$nm" ./target/release/examples/stark_train_model_bench small \
    > "$OUT/d$((1 << nm)).log" 2>&1
done
echo "wrote $OUT"
