#!/usr/bin/env python3
"""Read a cargo-mutants run and FAIL when a guard's mutants all survive.

The raw mutation score is the wrong gate. A tree-wide percentage moves for
reasons nobody cares about (a new helper, a refactor), and it can stay high
while the one function that decides ACCEPT-vs-REJECT is completely uncovered.
The finding that motivates this file is exactly that shape:

    deleting Merkle path verification from BOTH Ligero verifiers
    left all 934 tests green

so the gate is per-FUNCTION and binary:

    a function with >= 1 mutant, ALL of which survived, is a FINDING.

Such a function has no test that can distinguish it working from it deleted.
Either write that test, or record the function in docs/maintenance/MUTATION_LEDGER.md with the
reason its mutants cannot be isolated -- "GREEN, and here is why" is an
acceptable, and useful, answer. A silent one is not.

Usage:
    scripts/mutants_gate.py                  # gate the default mutants.out
    scripts/mutants_gate.py --out DIR ...    # gate specific output dirs (shards)
    scripts/mutants_gate.py --score          # print the score table, exit 0
    scripts/mutants_gate.py --update-ledger  # rewrite the measured-baseline table
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from collections import defaultdict

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEDGER_PATH = "docs/maintenance/MUTATION_LEDGER.md"
LEDGER = os.path.join(REPO, LEDGER_PATH)

# Outcome strings cargo-mutants writes.
CAUGHT = "CaughtMutant"
MISSED = "MissedMutant"
UNVIABLE = "Unviable"
TIMEOUT = "Timeout"
SUCCESS_ALIASES = {"caught", CAUGHT}
MISSED_ALIASES = {"missed", MISSED}


def workspace_path(name: str) -> str:
    """Compare current paths with retained pre-layout mutation records."""
    if name.startswith("cpu/"):
        name = name[4:]
    if name.startswith("src/"):
        return "prover/" + name
    if name.startswith(("zkml-reduction/", "zkml-verifier/")):
        return "verifier/" + name
    return name


def load_outcomes(dirs: list[str]) -> list[dict]:
    """Merge outcomes.json from one or more (possibly sharded) output dirs."""
    rows: list[dict] = []
    for d in dirs:
        path = os.path.join(d, "outcomes.json")
        if not os.path.exists(path):
            continue
        with open(path) as f:
            data = json.load(f)
        for o in data.get("outcomes", []):
            scenario = o.get("scenario")
            # Baseline runs have scenario == "Baseline" (a string); mutants have
            # {"Mutant": {...}}.
            if not isinstance(scenario, dict) or "Mutant" not in scenario:
                continue
            m = scenario["Mutant"]
            rows.append(
                {
                    "file": workspace_path(m.get("file", "?")),
                    "function": (m.get("function") or {}).get("function_name", "?"),
                    "line": m.get("function", {}).get("start_line", m.get("span", {}).get("start", {}).get("line", 0)),
                    "replacement": m.get("replacement", "?"),
                    "summary": o.get("summary", "?"),
                }
            )
    return rows


def ledger_exemptions() -> dict[tuple[str, str], str]:
    """`file::function` entries recorded in MUTATION_LEDGER.md as known-GREEN.

    Format, one per line, inside the file:
        - [ ] ... (ignored)
        - GREEN `src/foo.rs::bar` -- reason the mutants cannot be isolated
    """
    out: dict[tuple[str, str], str] = {}
    if not os.path.exists(LEDGER):
        return out
    pat = re.compile(r"^\s*[-*]\s*GREEN\s+`([^`]+?)::([^`]+?)`\s*(?:--|—)\s*(.+)$")
    with open(LEDGER) as f:
        for line in f:
            m = pat.match(line)
            if m:
                out[(workspace_path(m.group(1).strip()), m.group(2).strip())] = m.group(3).strip()
    return out


def analyse(rows: list[dict]):
    by_fn: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        by_fn[(r["file"], r["function"])].append(r)

    caught = sum(1 for r in rows if r["summary"] in SUCCESS_ALIASES)
    missed = sum(1 for r in rows if r["summary"] in MISSED_ALIASES)
    unviable = sum(1 for r in rows if r["summary"] == UNVIABLE)
    timeout = sum(1 for r in rows if r["summary"] == TIMEOUT)
    tested = caught + missed + timeout
    score = (caught + timeout) / tested if tested else 0.0

    fully_surviving = []
    for (f, fn), muts in sorted(by_fn.items()):
        viable = [m for m in muts if m["summary"] != UNVIABLE]
        if viable and all(m["summary"] in MISSED_ALIASES for m in viable):
            fully_surviving.append((f, fn, len(viable)))

    return {
        "caught": caught,
        "missed": missed,
        "unviable": unviable,
        "timeout": timeout,
        "tested": tested,
        "score": score,
        "by_fn": by_fn,
        "fully_surviving": fully_surviving,
    }


def per_file_table(rows: list[dict]) -> str:
    by_file: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_file[r["file"]].append(r)
    lines = ["| file | tested | caught | MISSED | score |", "|---|---:|---:|---:|---:|"]
    for f, muts in sorted(by_file.items()):
        c = sum(1 for m in muts if m["summary"] in SUCCESS_ALIASES)
        t_out = sum(1 for m in muts if m["summary"] == TIMEOUT)
        mi = sum(1 for m in muts if m["summary"] in MISSED_ALIASES)
        tested = c + mi + t_out
        s = f"{100.0 * (c + t_out) / tested:.0f}%" if tested else "n/a"
        lines.append(f"| `{f}` | {tested} | {c + t_out} | {mi} | {s} |")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", action="append", default=None, help="mutants output dir (repeatable)")
    ap.add_argument("--score", action="store_true", help="print the table and exit 0")
    ap.add_argument(
        "--strict",
        action="store_true",
        help="fail on ANY unregistered surviving mutant, not just fully-surviving functions. "
        "Use on a small curated tier you have actually read; the default is too noisy for 2332.",
    )
    ap.add_argument("--update-ledger", action="store_true")
    args = ap.parse_args()

    dirs = args.out or sorted(
        glob.glob(os.path.join(REPO, "mutants.out"))
        + glob.glob(os.path.join(REPO, ".mutants-shard*", "mutants.out"))
    )
    if not dirs:
        print("no mutants.out found — run `scripts/mutants.sh all` (or a shard) first", file=sys.stderr)
        return 2

    rows = load_outcomes(dirs)
    if not rows:
        print(f"no mutant outcomes in {dirs}", file=sys.stderr)
        return 2

    a = analyse(rows)
    print(f"== mutation run over {len(dirs)} output dir(s), {len(rows)} mutants ==")
    print(f"   caught {a['caught']}  timeout(=caught) {a['timeout']}  MISSED {a['missed']}  unviable {a['unviable']}")
    print(f"   score  {100 * a['score']:.1f}%  ({a['caught'] + a['timeout']}/{a['tested']} viable mutants killed)")
    print()
    print(per_file_table(rows))
    print()

    if args.update_ledger:
        print(f"(--update-ledger: paste the table above into {LEDGER_PATH} §Measured baseline)")

    exempt = ledger_exemptions()

    # PER-MUTANT survivors. The primary gate below is per-FUNCTION, which is the
    # right default -- but it is blind to a single surviving mutant inside an
    # otherwise well-covered function, and THAT is the shape of the
    # `verify_sound_inference` `|| -> &&` survivor (4 of its 5 mutants died).
    # So they are always LISTED, and `--strict` makes them fail.
    survivors = [r for r in rows if r["summary"] in MISSED_ALIASES]
    unregistered = [r for r in survivors if (r["file"], r["function"]) not in exempt]
    if survivors:
        print(f"SURVIVING MUTANTS ({len(survivors)}; {len(unregistered)} unregistered):")
        for r in survivors:
            mark = "   " if (r["file"], r["function"]) in exempt else ">> "
            print(f"{mark}{r['file']}::{r['function']} line {r['line']}: {r['replacement']}")
        print(f"   ('>>' = not in {LEDGER_PATH}. Each one is a clause no test can see.)")
        print()
    unexplained = [(f, fn, n) for (f, fn, n) in a["fully_surviving"] if (f, fn) not in exempt]
    explained = [(f, fn, n) for (f, fn, n) in a["fully_surviving"] if (f, fn) in exempt]

    if explained:
        print(f"Fully-surviving functions RECORDED AS GREEN in {LEDGER_PATH}:")
        for f, fn, n in explained:
            print(f"   {f}::{fn}  ({n} mutants)  — {exempt[(f, fn)]}")
        print()

    if args.score:
        return 0

    if args.strict and unregistered:
        print(f"FAIL (--strict): {len(unregistered)} surviving mutant(s) with no ledger entry.")
        print(f"Either write a test that kills one, or record the function in {LEDGER_PATH} as")
        print("    - GREEN `file::function` -- why its mutants cannot be isolated")
        return 1

    if unexplained:
        print("FAIL: these functions have NO test that can tell them from a mutant.")
        print("      Every viable mutant survived. This is the shape of the Ligero")
        print("      Merkle-path finding: the code is load-bearing, the suite cannot")
        print("      see it, and the run is green either way.\n")
        for f, fn, n in unexplained:
            print(f"   {f}::{fn}  — {n}/{n} mutants survived")
            for m in a["by_fn"][(f, fn)]:
                if m["summary"] in MISSED_ALIASES:
                    print(f"        line {m['line']}: {m['replacement']}")
        print()
        print("Fix by writing a test that fails under one of those mutants, or record")
        print(f"the function in {LEDGER_PATH} as")
        print("    - GREEN `file::function` -- why its mutants cannot be isolated")
        print("A clause whose test cannot isolate it must SAY SO. See docs/maintenance/GATE_DISCIPLINE.md §1.")
        return 1

    print("PASS: every mutated function has at least one mutant its tests can kill.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
