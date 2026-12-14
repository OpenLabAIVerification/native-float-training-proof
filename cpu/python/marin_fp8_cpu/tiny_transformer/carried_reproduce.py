"""Replay true consecutive native steps in fresh, isolated evidence directories."""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence-root", type=pathlib.Path, required=True)
    parser.add_argument("--output-root", type=pathlib.Path, required=True)
    parser.add_argument("--fixture", choices=["ordinary", "repeated-token"], required=True)
    parser.add_argument("--repetitions", type=int, default=2)
    opts = parser.parse_args()
    root, output = opts.evidence_root.resolve(), opts.output_root.resolve()
    output.mkdir(parents=True, exist_ok=True)
    settings = json.loads((root / "RUN_ENVIRONMENT.json").read_text())
    settings["JAX_COMPILATION_CACHE_DIR"] = str(output / "jax-cache")
    settings["XLA_FLAGS"] = " ".join(
        f"--xla_dump_to={output / 'native-dumps'}" if value.startswith("--xla_dump_to=") else value
        for value in settings["XLA_FLAGS"].split()
    )
    env_path = output / "RUN_ENVIRONMENT.json"
    encoded = json.dumps(settings, indent=2, sort_keys=True) + "\n"
    if env_path.exists() and env_path.read_text() != encoded:
        raise ValueError("Existing carried environment differs")
    env_path.write_text(encoded)
    (output / "SOURCE_PYTHONPATH.txt").write_text(settings["PYTHONPATH"] + "\n")
    source = pathlib.Path(settings["PYTHONPATH"].split(os.pathsep)[0]).parents[2]
    code = pathlib.Path(__file__).resolve().parent
    command = [str(root / ".venv/bin/python"), str(code / "carried_run.py"),
               "--source", str(source), "--dependencies", str(root / "source-dependencies"),
               "--environment", str(env_path), "--profile", str(output / "CARRIED_CPU_REFERENCE.json"),
               "--fixture", opts.fixture, "--repetitions", str(opts.repetitions),
               "--output", str(output / opts.fixture)]
    subprocess.run(command, env=dict(os.environ, **settings), check=True)
