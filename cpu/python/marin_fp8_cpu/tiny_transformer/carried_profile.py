"""Add a two-step capture identity without changing the frozen fresh reference."""

from __future__ import annotations

import json
import pathlib

import reference_profile


HARNESS_FILES = ["carried_profile.py", "carried_run.py", "carried_reproduce.py"]


def collect(source: pathlib.Path, dependencies: pathlib.Path, environment: dict):
    local = pathlib.Path(__file__).resolve().parent
    baseline_bytes = (local / "CPU_REFERENCE.json").read_bytes()
    baseline = json.loads(baseline_bytes)
    observed = reference_profile.collect(source, dependencies, environment)
    environment = reference_profile.portable_environment(environment, source, dependencies)
    # Only evidence destinations may differ from the original runtime settings.
    allowed = {"JAX_COMPILATION_CACHE_DIR", "XLA_FLAGS"}
    base_environment = baseline["compilation"]["environment"]
    assert set(environment) == set(base_environment)
    assert all(environment[k] == v for k, v in base_environment.items() if k not in allowed)
    base_flags = base_environment["XLA_FLAGS"].split()
    new_flags = environment["XLA_FLAGS"].split()
    assert [v for v in new_flags if not v.startswith("--xla_dump_to=")] == [
        v for v in base_flags if not v.startswith("--xla_dump_to=")
    ]
    observed["compilation"]["environment"] = base_environment
    if observed != baseline:
        raise ValueError("Frozen canonical source/runtime/harness identity changed")
    return {
        "schema": "marin-compiled-cpu-tiny-transformer-carried-reference-v1",
        "canonical_reference_sha256": reference_profile.sha_file(local / "CPU_REFERENCE.json"),
        "canonical_harness_sha256": baseline["harness_sha256"],
        "marin_commit": baseline["marin_commit"],
        "environment": environment,
        "harness_sha256": {name: reference_profile.sha_file(local / name) for name in HARNESS_FILES},
        "steps": 2,
        "entrypoint": "reference.build_step(optimizer)",
        "outputs": baseline["compilation"]["outputs"],
        "carry": {"model": "outputs[2]", "optimizer_state": "outputs[3]", "training_key": "outputs[5]",
                  "example": "the same deterministic synthetic batch", "fp8_metadata": "all model leaves carried without conversion"},
        "compilation": "Each boundary is lowered on its actual inputs; canonical return tuple is unchanged",
        "repeatability": "Repeat complete two-step chains from the same saved fresh state",
        "claims_excluded": ["cryptographic proof", "GPU equivalence", "arbitrary resumed training states", "operation-level formal refinement"],
    }
