#!/usr/bin/env bash
# Mutation testing for zkml-proto, scoped to verifier and guard code.
#
#   scripts/mutants.sh list                 # what would run, and how many
#   scripts/mutants.sh diff [BASE]          # only mutants in code your diff touched  <-- PER COMMIT
#   scripts/mutants.sh file verifier/zkml-reduction/src/wide.rs     # one file, on demand
#   scripts/mutants.sh subset 2             # one tier of scripts/mutation_targets.txt
#   scripts/mutants.sh shard K N            # shard K of N over the whole target set <-- NIGHTLY
#   scripts/mutants.sh inplace [files...]   # serial, in the real tree, uncontended timings
#   scripts/mutants.sh all                  # the whole target set in one go
#   scripts/mutants.sh gate                 # read the last run and FAIL on a fully-surviving fn
#
# Every mode is RESUMABLE: `--iterate` skips mutants already caught in
# mutants.out/, so an interrupted run costs only what it had not yet reached.
#
# WHY: 5 of 12 load-bearing gates survived hand-applied mutation, including
# deleting Merkle path verification from both Ligero verifiers (all 934 tests
# stayed green). See GATE_DISCIPLINE.md §1.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

# CARGO_TARGET_DIR is deliberately UNSET here. cargo-mutants gives each parallel
# job its own copy of the source tree and reuses it for every mutant that job
# runs; letting each copy own its `target/` is what makes the rebuild
# INCREMENTAL (measured 11.8s instead of 192s -- see [profile.mutants]). A shared
# CARGO_TARGET_DIR would instead serialise all jobs behind cargo's target lock.
#
# Set ZKML_MUTANTS_TMPDIR to put the per-job copies on a separate volume.
unset CARGO_TARGET_DIR
: "${ZKML_MUTANTS_TMPDIR:=${TMPDIR:-/tmp}}"
mkdir -p "$ZKML_MUTANTS_TMPDIR"
export TMPDIR="$ZKML_MUTANTS_TMPDIR"
# POSIX df reports available space in KiB with -Pk on both macOS and Linux.
df -Pk "$TMPDIR" | awk 'NR == 2 { enough = ($4 >= 10 * 1024 * 1024) } END { exit !enough }' || {
    echo "refusing to start: need 10 GiB free on $TMPDIR (each job holds a full source copy + target)" >&2
    exit 1
}

# `--output DIR` makes DIR the PARENT of `mutants.out`, not the dir itself.
OUT_PARENT="${ZKML_MUTANTS_OUT_PARENT:-$REPO}"
OUT="$OUT_PARENT/mutants.out"
TARGETS_FILE="$REPO/scripts/mutation_targets.txt"

# Turn the target list into --file arguments.
#
# AND REFUSE TO START IF AN ENTRY MATCHES NOTHING. cargo-mutants accepts a
# `--file` that resolves to no file in silence, so the run reports a clean score
# for code it never touched. That is not hypothetical: the TCB split moved
# `wide.rs`, `dyadic.rs` and `transcript.rs` into `zkml-reduction/`, and the
# stale `src/...` entries left HALF OF TIER 2 -- the transcript, the terminal
# binding of every proof -- silently unmutated while the list still claimed it.
# A target-set entry that matches nothing is a vacuous bound (MUTATION_LEDGER.md).
file_args=()
stale=()
while IFS= read -r line; do
    line="${line%%#*}"
    line="$(echo "$line" | xargs)"
    [ -z "$line" ] && continue
    # shellcheck disable=SC2086  # deliberate glob expansion
    if ! compgen -G "$line" > /dev/null; then stale+=("$line"); fi
    file_args+=(--file "$line")
done < "$TARGETS_FILE"
if [ ${#stale[@]} -gt 0 ]; then
    echo "refusing to start: these scripts/mutation_targets.txt entries match NO file:" >&2
    printf '  %s\n' "${stale[@]}" >&2
    echo "a target-set entry that matches nothing scores 100% on code it never ran." >&2
    exit 1
fi

# AND REFUSE IF AN ENTRY MATCHES A FILE THAT PRODUCES NO MUTANTS.
#
# "matches no file" was only ever a PROXY for the property that matters, which is
# "contributes no mutants", and the proxy has now been escaped twice by the same
# mechanism. The TCB split moved the PRODUCTION half of `src/proof_wire.rs` into
# `zkml-reduction` and left a thirteen-line `pub use ...::proof_wire::*;` behind.
# The path still exists, so the check above passes; the file contains no
# mutatable item, so tier 3 was scoring 100% on a re-export. MEASURED: 0 mutants
# from `src/proof_wire.rs`, 486 from `zkml-reduction/src/proof_wire.rs`. The
# ledger's tier-3 total of 310 had been counting a file that was by then empty.
#
# This is the exact same failure the stale-path guard was written for, arriving
# through the one door that guard leaves open, so the guard is widened to the
# real property rather than patched again. MEASURED cost: one `--list` over the
# whole target set is ~3s, which is affordable even in the per-commit `diff`
# mode.
listed_files="$(cargo mutants --list --workspace "${file_args[@]}" 2>/dev/null | sed 's/:[0-9].*$//' | sort -u)"
barren=()
for entry in "${file_args[@]}"; do
    [ "$entry" = "--file" ] && continue
    hit=""
    for f in $listed_files; do
        # shellcheck disable=SC2254  # $entry is a glob on purpose
        case "$f" in $entry) hit=1; break ;; esac
    done
    [ -n "$hit" ] || barren+=("$entry")
done
if [ ${#barren[@]} -gt 0 ]; then
    echo "refusing to start: these scripts/mutation_targets.txt entries produce ZERO mutants:" >&2
    printf '  %s\n' "${barren[@]}" >&2
    echo "the path exists but there is nothing in it to mutate -- typically because the" >&2
    echo "production half MOVED and a re-export shim was left behind. Point the entry at" >&2
    echo "the code, or delete it with a written reason." >&2
    exit 1
fi

# `-j`: cargo-mutants runs whole cargo build+test jobs in parallel, each of which
# is itself rayon-parallel. Oversubscribing thrashes. 4 jobs on a 22-core box was
# measured fastest; override with ZKML_MUTANTS_JOBS.
: "${ZKML_MUTANTS_JOBS:=4}"

# PRE-WARM. Without this each of the J jobs starts from an empty target dir, and
# J cold builds contending for the box measured 470s EACH -- a ~10 minute fixed
# cost on every invocation, which alone makes the per-commit `diff` mode
# unusable. `--copy-target` seeds each job from an already-built in-tree
# `target/` instead: MEASURED 918 MB (a ~2s copy) against a 7m43s cold build.
#
# The in-tree `target/` is gitignored and needs space on the workspace volume.
#
# Use the workspace's test targets as the seed. Cargo refreshes cached objects
# when sources change, and each mutation job receives the same build profile.
warm_target() {
    echo "== pre-warming $REPO/target =="
    CARGO_TARGET_DIR="$REPO/target" cargo test --no-run --profile mutants --workspace --lib --tests
}

# `--workspace`: without it cargo-mutants mutates only the root package, and the
# `zkml-verifier` boundary crate -- whose `shape_ok` is the auditor's entire
# structural screen, 36 mutants -- generates NOTHING. Measured: the tier-3
# target set went 21 -> 57 mutants when this was added.
common=(--output "$OUT_PARENT" -j "$ZKML_MUTANTS_JOBS" --no-shuffle --copy-target true --workspace)

cmd="${1:-help}"
shift || true

case "$cmd" in
list)
    cargo mutants --list --workspace "${file_args[@]}" "$@"
    echo "---"
    echo -n "mutants in the target set: "
    cargo mutants --list --workspace "${file_args[@]}" "$@" | wc -l
    ;;

diff)
    # PER-COMMIT MODE. Only mutants inside lines the diff touched, and only in
    # target-set files. On a typical single-file change this is seconds to a
    # couple of minutes.
    BASE="${1:-}"
    if [ -z "$BASE" ]; then
        BASE="$(git merge-base HEAD "$(git rev-parse --abbrev-ref --symbolic-full-name '@{upstream}' 2>/dev/null || echo main)" 2>/dev/null || echo HEAD~1)"
    fi
    warm_target
    echo "== mutants in the diff against $BASE, restricted to the target set =="
    # cargo-mutants names files relative to this CPU workspace, not the outer
    # Git checkout. Strip the cpu/ prefix from the diff headers as well.
    git diff --relative "$BASE" -- prover verifier/zkml-verifier verifier/zkml-reduction > /tmp/zkml-mutants.diff
    if [ ! -s /tmp/zkml-mutants.diff ]; then
        echo "no changes under prover/ or verifier/ — nothing to mutate"
        exit 0
    fi
    cargo mutants "${common[@]}" "${file_args[@]}" --in-diff /tmp/zkml-mutants.diff --iterate "$@"
    ;;

file)
    [ $# -ge 1 ] || { echo "usage: $0 file <path> [extra cargo-mutants args]"; exit 2; }
    warm_target
    F="$1"; shift
    cargo mutants "${common[@]}" --file "$F" --iterate "$@"
    ;;

subset)
    # A NAMED TIER of the target set (the `# ---- tier N:` headings in
    # scripts/mutation_targets.txt), or an explicit file list after `--`.
    #
    # This is the mode that fits a working session: `all` is ~2300 mutants and
    # hours, a tier is tens of minutes. NOTE that `--file` is ADDITIVE in
    # cargo-mutants, so a subset must be built from scratch rather than by
    # narrowing `${file_args[@]}` -- getting that wrong silently runs everything.
    [ $# -ge 1 ] || { echo "usage: $0 subset <tier-number|file...>"; exit 2; }
    sub_args=()
    if [[ "$1" =~ ^[0-9]+$ ]]; then
        TIER="$1"; shift
        while IFS= read -r line; do
            sub_args+=(--file "$line")
        done < <(awk -v t="tier $TIER:" '
            /^# -+ tier / { inblock = (index($0, t) > 0) }
            /^[^#[:space:]]/ { if (inblock) print $0 }
        ' "$TARGETS_FILE")
        [ ${#sub_args[@]} -gt 0 ] || { echo "no files in tier $TIER"; exit 2; }
        # same vacuous-entry guard as the full list, per tier
        for f in "${sub_args[@]}"; do
            [ "$f" = "--file" ] && continue
            compgen -G "$f" > /dev/null || { echo "tier $TIER entry matches NO file: $f" >&2; exit 1; }
        done
    else
        while [ $# -gt 0 ] && [ "${1:0:1}" != "-" ]; do sub_args+=(--file "$1"); shift; done
    fi
    warm_target
    echo "== subset: ${sub_args[*]} =="
    cargo mutants "${common[@]}" "${sub_args[@]}" --iterate "$@"
    ;;

shard)
    # NIGHTLY MODE. `shard K N` runs shard K of N. Shards are disjoint and can
    # run on different machines; each writes its own output dir so they do not
    # race, and `scripts/mutants.sh gate` merges them.
    [ $# -ge 2 ] || { echo "usage: $0 shard <k> <n>"; exit 2; }
    K="$1"; N="$2"; shift 2
    warm_target
    mkdir -p "$OUT_PARENT/.mutants-shard${K}"
    cargo mutants --output "$OUT_PARENT/.mutants-shard${K}" -j "$ZKML_MUTANTS_JOBS" --no-shuffle --copy-target true --workspace \
        "${file_args[@]}" --shard "$K/$N" --sharding round-robin --iterate "$@"
    ;;

all)
    warm_target
    cargo mutants "${common[@]}" "${file_args[@]}" --iterate "$@"
    ;;

inplace)
    # SINGLE-JOB, IN THE REAL TREE. cargo-mutants forbids `-j` with `--in-place`,
    # so this is strictly serial -- but every build reuses the worktree's own
    # incremental cache instead of a copied one, and the tests run uncontended.
    #
    # MEASURED on tier 3: build 41-71s + test 6-12s per mutant, against
    # 127-451s + 11-37s for the same mutants under `-j 4` with copied trees.
    # Throughput comes out about the same (~60-70s/mutant either way), but this
    # mode is far more PREDICTABLE and its test phase is honest -- under `-j 4`
    # the suite runs 3-5x slower purely from contention, which is what forced
    # `minimum_test_timeout` up to 420.
    #
    # THE COST: it mutates your working tree. cargo-mutants restores after each
    # mutant, but a hard kill leaves a mutant applied. Commit first; recover with
    # `git checkout -- src`.
    [ -z "$(git status --porcelain -- prover verifier/zkml-verifier verifier/zkml-reduction)" ] || {
        echo "refusing --in-place with uncommitted changes under prover/ or verifier/:" >&2
        git status --short -- prover verifier/zkml-verifier verifier/zkml-reduction >&2
        echo "a hard kill mid-run would leave a MUTANT in your tree and you could not tell it" >&2
        echo "from your own edit. Commit or stash first." >&2
        exit 1
    }
    warm_target
    sub_args=()
    if [ $# -gt 0 ]; then
        while [ $# -gt 0 ] && [ "${1:0:1}" != "-" ]; do sub_args+=(--file "$1"); shift; done
    else
        sub_args=("${file_args[@]}")
    fi
    # `--in-place` builds in the worktree, so point cargo at the in-tree target
    # that `warm_target` just filled.
    CARGO_TARGET_DIR="$REPO/target" cargo mutants --output "$OUT_PARENT" --in-place --no-shuffle --workspace \
        "${sub_args[@]}" --iterate "$@"
    ;;

gate)
    exec python3 "$REPO/scripts/mutants_gate.py" "$@"
    ;;

*)
    sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
    ;;
esac
