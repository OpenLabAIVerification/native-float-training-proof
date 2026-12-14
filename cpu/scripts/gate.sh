#!/usr/bin/env bash
# THE SINGLE ENTRY POINT for the pre-commit gates.
#
#   scripts/gate.sh            # both profiles + census + diff-scoped mutation
#   scripts/gate.sh fast       # both profiles only (skip mutation)
#   scripts/gate.sh nightly K N  # one shard of the full mutation sweep
#
# Run from cpu/, or invoke cpu/scripts/gate.sh from the repository root.
# Repository CI lives in ../.github/workflows. The
# gates that matter are IN THE SUITE (src/test_census.rs runs the census, the
# `field_bound!`-generated tests run the bound checks) precisely so that they
# cannot be skipped by not having a CI runner. This script adds the two things a
# test binary cannot do for itself: run BOTH profiles, and run mutation.
#
# To call it from a pre-push hook, use the outer checkout root:
#   exec "$(git rev-parse --show-toplevel)/cpu/scripts/gate.sh" "$@"
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

# Use the configured Cargo directory or keep gate builds under the workspace target.
: "${ZKML_GATE_TARGET_DIR:=${CARGO_TARGET_DIR:-$REPO/target/gate}}"

red()  { printf '\033[31m%s\033[0m\n' "$*"; }
green(){ printf '\033[32m%s\033[0m\n' "$*"; }

run_profile() {
    local label="$1"; shift
    echo "== cargo test $label =="
    # NOT `cargo test` bare: that includes doctests, and src/ozaki_field.rs:24
    # has a known-broken one (pre-existing, tracked separately). Running it here
    # would make the gate permanently red and therefore permanently ignored.
    CARGO_TARGET_DIR="$ZKML_GATE_TARGET_DIR" cargo test "$@" --lib --tests
}

case "${1:-full}" in
fast|full)
    # BOTH PROFILES, always. Eight soundness tamper gates were once release-only
    # (`#[cfg_attr(debug_assertions, ignore)]`), so "it passed in release" has a
    # documented history of meaning nothing. The census now bans the attribute,
    # but the profiles still differ in `debug_assert!`s, which several gates
    # deliberately exercise.
    run_profile "(debug)"
    run_profile "(release)" --release
    green "both profiles green"

    if [ "${1:-full}" = "full" ]; then
        echo
        echo "== mutation, scoped to this diff =="
        "$REPO/scripts/mutants.sh" diff "${2:-}" || { red "mutation gate FAILED"; exit 1; }
        "$REPO/scripts/mutants.sh" gate || { red "a guard's mutants all survived — see docs/maintenance/MUTATION_LEDGER.md"; exit 1; }
        green "mutation gate green"
    fi
    ;;

nightly)
    [ $# -ge 3 ] || { echo "usage: $0 nightly <k> <n>"; exit 2; }
    "$REPO/scripts/mutants.sh" shard "$2" "$3"
    "$REPO/scripts/mutants.sh" gate
    ;;

*)
    sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
    ;;
esac
