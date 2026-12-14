#!/usr/bin/env bash
# The ADVERSARIAL GATE for `examples/resident_sound_train_bench.rs`
# (TRAIN_PORT_PLAN.md wave 1, increment I1).
#
# A bench is not a gate. This script is what makes it one: it runs the four arms
# the plan names and FAILS unless each behaves as stated. Every arm is a
# mutation — a bench whose `assert!(verified)` cannot be made to fire is not
# asserting anything, and a FINGERPRINT that does not move when the model moves
# is not a fingerprint.
#
#   1. CONTROL          — the default fixture run must print VERIFIED=true.
#   2. TAMPERED W'      — a mutated published post-update weight value must make
#                         the verifier reject and the bench's own assertion fire.
#   3. Joins::NO_CHAIN  — presented as a full proof, the verifier must refuse it
#                         (TRAIN_PORT_PLAN I3), so the bench must fail. The bench
#                         CANNOT be made to print VERIFIED=true this way.
#   4. ZKML_R_FRAC      — the row-scale significant-bit target moves every
#                         RMSNorm site's certified exponent, hence the whole
#                         forward. Three settings must give three DISTINCT
#                         fingerprints, and all three must verify.
#
# Usage:  scripts/sound_train_bench_gate.sh
# Env:    CARGO_TARGET_DIR honoured; ZKML_* dim knobs are NOT (the gate pins the
#         default fixture shape so its expectations are stable).

set -u -o pipefail

cd "$(dirname "$0")/.."

BIN_DIR="${CARGO_TARGET_DIR:-target}/release/examples"
BENCH="$BIN_DIR/resident_sound_train_bench"

echo "== building =="
cargo build --release --example resident_sound_train_bench >/dev/null 2>&1 || {
  echo "FAIL: the bench does not build"; exit 1;
}

fails=0
note() { printf '%-14s %s\n' "$1" "$2"; }
bad()  { fails=$((fails+1)); note "FAIL" "$1"; }
ok()   { note "ok" "$1"; }

# Only the dim knobs are cleared; the gate needs a pinned shape.
unset ZKML_LAYERS ZKML_SEQ_VARS ZKML_D_MODEL_VARS ZKML_D_FF_VARS \
      ZKML_HEAD_VARS ZKML_Q_HEADS ZKML_KV_HEADS ZKML_VOCAB_VARS \
      ZKML_R_FRAC ZKML_BENCH_JOINS ZKML_BENCH_TAMPER_WPRIME \
      ZKML_LLAMA_ZKLL ZKML_TIMING_ONLY 2>/dev/null || true

echo
echo "== ARM 1: CONTROL =="
out=$("$BENCH" 2>&1); rc=$?
if [ $rc -eq 0 ] && grep -q "VERIFIED=true" <<<"$out"; then
  ok "the honest sound training step verifies"
  grep -E "^(BUCKETS|HEADLINE)" <<<"$out" | sed 's/^/               /'
else
  bad "the control run must exit 0 and print VERIFIED=true (rc=$rc)"
  tail -5 <<<"$out" | sed 's/^/               /'
fi

echo
echo "== ARM 2: a TAMPERED published post-update weight value =="
out=$(ZKML_BENCH_TAMPER_WPRIME=0 "$BENCH" 2>&1); rc=$?
if [ $rc -ne 0 ] && grep -q "VERIFIED=false" <<<"$out"; then
  ok "a mutated wprime_at[0] is rejected and the bench's assertion FIRES"
else
  bad "a mutated wprime_at[0] must make the bench fail (rc=$rc)"
fi

echo
echo "== ARM 3: Joins::NO_CHAIN presented as a full proof =="
out=$(ZKML_BENCH_JOINS=no_chain "$BENCH" 2>&1); rc=$?
if [ $rc -ne 0 ] && grep -q "VERIFIED=false" <<<"$out"; then
  ok "the bench CANNOT be made to print VERIFIED=true under Joins::NO_CHAIN"
elif grep -q "VERIFIED=true" <<<"$out"; then
  bad "REGRESSION: a NO_CHAIN proof verified through the public entry point \
(TRAIN_PORT_PLAN I3 / VerifyPolicy::require_all_joins)"
else
  bad "the NO_CHAIN arm must fail with VERIFIED=false (rc=$rc)"
fi

echo
echo "== ARM 4: the FINGERPRINT responds to ZKML_R_FRAC =="
prints=()
for k in 4 6 8; do
  out=$(ZKML_R_FRAC=$k "$BENCH" 2>&1); rc=$?
  fp=$(grep -m1 '^FINGERPRINT' <<<"$out")
  ex=$(grep -m1 'EXPONENT. layer 0' <<<"$out")
  if [ $rc -ne 0 ] || ! grep -q "VERIFIED=true" <<<"$out"; then
    bad "ZKML_R_FRAC=$k must still verify (rc=$rc)"
    continue
  fi
  [ -z "$fp" ] && { bad "ZKML_R_FRAC=$k printed no FINGERPRINT"; continue; }
  prints+=("$fp")
  note "  r_frac=$k" "$(sed -E 's/.*(attn in_frac [0-9]+ r_frac [0-9]+ \| mlp in_frac [0-9]+ r_frac [0-9]+).*/\1/' <<<"$ex")"
done
uniq_count=$(printf '%s\n' "${prints[@]}" | sort -u | wc -l)
if [ "${#prints[@]}" -eq 3 ] && [ "$uniq_count" -eq 3 ]; then
  ok "three settings, three DISTINCT fingerprints, all verifying"
else
  bad "the fingerprint must move with ZKML_R_FRAC (${#prints[@]} runs, $uniq_count distinct)"
fi

echo
echo "== ARM 5: ZKML_TIMING_ONLY is refused =="
out=$(ZKML_TIMING_ONLY=1 "$BENCH" 2>&1); rc=$?
if [ $rc -ne 0 ] && grep -q "ZKML_TIMING_ONLY is REFUSED" <<<"$out"; then
  ok "the timing flag is refused at the top, with the reason"
else
  bad "ZKML_TIMING_ONLY must be refused EARLY, not asserted three frames down (rc=$rc)"
fi

echo
if [ $fails -eq 0 ]; then
  echo "GATE PASSED (5 arms)"
else
  echo "GATE FAILED ($fails arm(s))"
fi
exit $fails
