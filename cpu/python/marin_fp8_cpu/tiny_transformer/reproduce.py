"""Replay this local pinned CPU reference using its recorded isolated environment."""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence-root", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--fixture", choices=["ordinary", "repeated-token"], default="ordinary")
    parser.add_argument("--repetitions", type=int, default=3)
    opts = parser.parse_args()
    root = opts.evidence_root.resolve()
    code = pathlib.Path(__file__).resolve().parent
    settings = json.loads((root / "RUN_ENVIRONMENT.json").read_text())
    source = pathlib.Path(settings["PYTHONPATH"].split(os.pathsep)[0]).parents[2]
    command = [
        str(root / ".venv/bin/python"), str(code / "run.py"),
        "--source", str(source), "--dependencies", str(root / "source-dependencies"),
        "--environment", str(root / "RUN_ENVIRONMENT.json"),
        "--profile", str(code / "CPU_REFERENCE.json"), "--fixture", opts.fixture,
        "--repetitions", str(opts.repetitions), "--output", str(opts.output.resolve()),
    ]
    subprocess.run(command, env=dict(os.environ, **settings), check=True)
