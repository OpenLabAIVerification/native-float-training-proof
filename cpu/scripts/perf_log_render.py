#!/usr/bin/env python3
"""Render archived performance log rows newest first, or check their layout."""

import argparse
import sys
from pathlib import Path

HEADER = [
    "| Date | Commit | Landing | Shape `B×S×L` | Δ generate | Δ prove | Δ verify | Δ .zkp | Conf. |",
    "|---|---|---|---|---|---|---|---|---|",
]
NCOLS = 9


def cells(row):
    """Cell count of a table row; a `|` inside a backtick span is not a separator."""
    n, tick = 0, False
    for c in row.strip()[1:]:
        if c == "`":
            tick = not tick
        elif c == "|" and not tick:
            n += 1
    return n


def rows(path):
    with path.open(encoding="utf-8") as source:
        return [line.rstrip("\n") for line in source if line.lstrip().startswith("|")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows_dir", type=Path, help="directory containing the archived Markdown rows")
    parser.add_argument("--check", action="store_true", help="validate one nine-column row per file")
    args = parser.parse_args()
    files = sorted(args.rows_dir.glob("*.md"), reverse=True)
    if not files:
        print(f"{args.rows_dir}: no Markdown row files", file=sys.stderr)
        return 1
    if args.check:
        bad = []
        for f in files:
            r = rows(f)
            if len(r) != 1:
                bad.append(f"{f}: {len(r)} table rows, want exactly 1")
            elif cells(r[0]) != NCOLS:
                bad.append(f"{f}: {cells(r[0])} columns, want {NCOLS}")
        print("\n".join(bad) or f"ok: {len(files)} rows")
        return 1 if bad else 0
    print("\n".join(HEADER + [r for f in files for r in rows(f)]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
