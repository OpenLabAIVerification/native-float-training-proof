"""Fail closed when replaying outside the frozen component's CPU profile.

These are host-side reproduction controls, not proof-system validation. The
profile identity is SHA-256 of sorted, compact JSON with no trailing newline.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import os
import subprocess


HERE = Path(__file__).resolve().parent


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_profile() -> tuple[dict, str]:
    profile = json.loads((HERE / "CPU_REFERENCE.json").read_text())
    identity = hashlib.sha256(json.dumps(profile, sort_keys=True, separators=(",", ":"),
                                        allow_nan=False).encode()).hexdigest()
    if identity != (HERE / "CPU_REFERENCE.sha256").read_text().strip():
        raise ValueError("Frozen CPU profile digest does not match")
    return profile, identity


def check_runtime(profile: dict) -> dict:
    """Check pins before compiling the canonical whole step; never repair them."""
    runtime = profile["runtime"]
    if platform.python_version() != runtime["python"]:
        raise ValueError("Python version differs from the frozen reference")
    if platform.system() != "Darwin" or platform.machine() != runtime["machine"]:
        raise ValueError("Frozen reference requires the captured macOS arm64 target")
    if platform.mac_ver()[0] != runtime["macos"]:
        raise ValueError("macOS version differs from the frozen reference")
    cpu = subprocess.check_output(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    if hashlib.sha256(cpu.encode()).hexdigest() != runtime["cpu_sha256"]:
        raise ValueError("CPU model differs from the frozen reference")
    for key, expected in runtime["environment"].items():
        if os.environ.get(key) != expected:
            raise ValueError("Reference environment differs: " + key)
    for name, expected in runtime["packages"].items():
        if importlib.metadata.version(name) != expected:
            raise ValueError("Installed package version differs: " + name)
    for name, expected in profile["local_source_sha256"].items():
        if digest(HERE / name) != expected:
            raise ValueError("Frozen numerical source differs: " + name)

    import haliax
    import jax
    import jaxlib

    source = Path(haliax.__file__).resolve().parents[4]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip()
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=source, text=True)
    if commit != profile["marin"]["commit"] or status:
        raise ValueError("Marin checkout is not the clean pinned source")
    for name, expected in profile["marin"]["source_sha256"].items():
        if digest(source / name) != expected:
            raise ValueError("Pinned Marin source differs: " + name)
    native = Path(jaxlib.__file__).resolve().parent
    for name, expected in runtime["jaxlib_native_sha256"].items():
        if digest(native / name) != expected:
            raise ValueError("Native JAXlib binary differs: " + name)
    if jax.default_backend() != "cpu" or jax.config.jax_enable_x64:
        raise ValueError("Frozen reference requires CPU with JAX x64 disabled")
    if jax.config.jax_default_matmul_precision is not None:
        raise ValueError("Default matrix precision has been overridden")
    return {"passed": True, "cpu_sha256": hashlib.sha256(cpu.encode()).hexdigest(), "source_commit": commit,
            "native_binaries_checked": len(runtime["jaxlib_native_sha256"]),
            "source_files_checked": len(profile["local_source_sha256"]) + len(profile["marin"]["source_sha256"])}


def validate_fixed_seed(words, profile: dict) -> None:
    import numpy as np

    words = np.asarray(words)
    if words.dtype != np.uint16 or words.shape != (8, 16):
        raise ValueError("Frozen BF16 incoming seed has the wrong layout")
    actual = hashlib.sha256(words.astype("<u2", copy=False).tobytes(order="C")).hexdigest()
    if actual != profile["component"]["incoming_seed"]["little_endian_raw_sha256"]:
        raise ValueError("Incoming seed differs from the frozen synthetic objective")
