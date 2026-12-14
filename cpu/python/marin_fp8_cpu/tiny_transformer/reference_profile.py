"""Freeze and enforce the source/runtime identity of the native CPU fixture."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import pathlib
import platform
import subprocess
import sys


COMMIT = "a94af9be66ea7ed6134851fb79fd12f683c21808"
NUMERICAL_VERSIONS = {"jax": "0.11.1", "jaxlib": "0.11.1", "equinox": "0.13.2", "jmp": "0.0.4",
                      "optax": "0.2.6", "numpy": "2.3.5", "ml-dtypes": "0.5.4"}


def sha_file(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()



def portable_environment(environment, source, dependencies):
    """Normalize locations only; preserve every compiler/thread/numeric option."""
    roots = [(str(pathlib.Path(source).resolve()), "${MARIN_SOURCE}"),
             (str(pathlib.Path(dependencies).resolve()), "${SOURCE_DEPENDENCIES}")]
    out = dict(environment)
    if "PYTHONPATH" in out:
        paths = []
        for entry in out["PYTHONPATH"].split(os.pathsep):
            for root, label in roots:
                if entry == root or entry.startswith(root + os.sep):
                    paths.append(label + entry[len(root):])
                    break
            else:
                raise ValueError("PYTHONPATH must use the pinned source roots")
        out["PYTHONPATH"] = os.pathsep.join(paths)
    if "JAX_COMPILATION_CACHE_DIR" in out:
        out["JAX_COMPILATION_CACHE_DIR"] = "${EVIDENCE_ROOT}/jax-cache"
    if "XLA_FLAGS" in out:
        out["XLA_FLAGS"] = " ".join(
            "--xla_dump_to=${EVIDENCE_ROOT}/native-dumps" if v.startswith("--xla_dump_to=") else v
            for v in out["XLA_FLAGS"].split())
    return out


def collect(source, dependencies, environment):
    for name, value in environment.items():
        if os.environ.get(name) != value:
            raise ValueError(f"Execution environment differs for {name}")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain=v1"], cwd=source, text=True)
    if commit != COMMIT or dirty:
        raise ValueError("The original Marin checkout must be clean at the approved commit")
    versions = {name: importlib.metadata.version(name) for name in NUMERICAL_VERSIONS}
    if versions != NUMERICAL_VERSIONS:
        raise ValueError(f"Numerical runtime differs: {versions}")
    if sys.version_info[:3] != (3, 12, 7) or sys.byteorder != "little" or platform.machine() != "arm64":
        raise ValueError("This local profile requires Python3.12.7, little-endian arm64")
    source_hashes = {}
    for label, root in [("marin", source), ("source-dependencies", dependencies)]:
        for p in sorted((root / "lib").rglob("*.py")):
            source_hashes[f"{label}/{p.relative_to(root)}"] = sha_file(p)
        for p in sorted((root / "lib").glob("*/pyproject.toml")):
            source_hashes[f"{label}/{p.relative_to(root)}"] = sha_file(p)
    for name in ["pyproject.toml", "uv.lock"]:
        source_hashes[f"marin/{name}"] = sha_file(source / name)
    package_hashes = {}
    for name in ["jax", "jaxlib", "equinox", "jmp", "optax", "numpy", "ml_dtypes"]:
        spec = importlib.util.find_spec(name)
        for location in spec.submodule_search_locations or []:
            root = pathlib.Path(location)
            for p in sorted(root.rglob("*")):
                if p.is_file() and p.suffix in {".py", ".so", ".dylib"}:
                    package_hashes[f"{name}/{p.relative_to(root)}"] = sha_file(p)
    installed = {}
    for dist in importlib.metadata.distributions():
        name = dist.metadata["Name"]
        if name and name not in installed:
            installed[name] = importlib.metadata.version(name)
    local = pathlib.Path(__file__).parent
    return {
        "schema": "marin-compiled-cpu-tiny-transformer-reference-v1",
        "metadata_export": "portable-paths-v1; host capacity omitted; recorded identities in PUBLIC_PROFILE_PROVENANCE.json",
        "scope": "Native model/loss/autodiff/optimizer update kernel; not the full distributed Trainer orchestration",
        "marin_commit": COMMIT,
        "model": {"layers": 1, "model_width": 8, "mlp_width": 16, "sequence": 4, "batch": 1,
                  "vocabulary": 8, "query_heads": 1, "kv_heads": 1, "head_width": 8,
                  "tied_embeddings": False, "trainable_scalars": 792, "parameter_tensors": 12,
                  "bias": False, "activation": "silu", "rms_epsilon": 1e-5,
                  "input_embedding_norm": False, "qk_norm": False, "hybrid_norm": False,
                  "rope": {"theta": 10000.0, "factor": 1.0}, "scan_layers": True, "gradient_checkpointing": True},
        "precision": {"policy": "p=f32,c=bfloat16", "field_dtype_overrides": {},
                      "fp8_forward": "E4M3FN", "fp8_gradient_operands": "E5M2",
                      "targets": None, "history_length": 1024, "scaling": "native delayed per-tensor",
                      "linear_compute_dtype": None, "master_and_optimizer": "FP32",
                      "normalization": "native FP32 normalization then BF16 cast and BF16 gain multiplication",
                      "attention": "native CPU JAX_FLASH -> S4 VANILLA fallback; upcast_attn=False; flash block1024",
                      "loss": "native CPU XLA -> V8 unblocked reference; FP32-preferred raw-head dot and FP32 loss",
                      "head_fp8_hook": "present with targets=None but bypassed by native training loss; retain native zero gradient-overwrite behavior"},
        "objective": {"name": "native shifted next-token cross-entropy", "weights": [1, 1, 1, 0],
                      "effective_mean_denominator": 3, "z_loss": 0.0, "logit_soft_cap": None},
        "optimizer": {"native_type": "levanter.optim.config.AdamConfig", "lr": 6e-4,
                      "schedule": "constant", "warmup": 0.0, "beta1": 0.9, "beta2": 0.95,
                      "epsilon": 1e-8, "max_grad_norm": 1.0, "weight_decay": 0.1,
                      "default_decay_mask": True, "decayed_scalars": 704, "excluded_scalars": 88,
                      "exclusions": "embedding64 and three normalization gains24",
                      "initial_moments_and_counts": "native fresh initialization",
                      "fixture_override": "Constant nonzero LR/no warmup is explicit; not the tutorial's inherited schedule"},
        "fixtures": {"ordinary": [0, 1, 2, 3], "repeated-token": [1, 1, 3, 1]},
        "initialization": {"model_seed": 20261114, "training_seed": 20261115,
                           "recipe": "native cfg.build and TrainerState.init; raw initialized words are saved, not reconstructed from initializer_range alone"},
        "compilation": {"entrypoint": "reference.build_step(optimizer)", "jit": "equinox.filter_jit",
                        "outputs": ["loss", "raw_gradients", "updated_model", "optimizer_state", "updates", "next_key"],
                        "mesh": {"axis_names": ["data"], "shape": [1], "axis_types": ["Explicit"]},
                        "axis_mapping": {}, "donation": "none",
                        "environment": portable_environment(environment, source, dependencies)},
        "host": {"python": platform.python_version(), "platform": platform.platform(), "machine": platform.machine(),
                 "byteorder": sys.byteorder},
        "numerical_package_versions": versions, "installed_package_versions": dict(sorted(installed.items())),
        "source_sha256": source_hashes, "numerical_runtime_sha256": package_hashes,
        "harness_sha256": {name: sha_file(local / name) for name in ["reference.py", "run.py", "reference_profile.py"]},
        "claims_excluded": ["cryptographic proof or final ZK guarantee", "formal refinement of the installed native binary",
                            "GPU or DeepSeek numerical equivalence", "multiple or resumed training steps", "large-model performance"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=pathlib.Path, required=True)
    parser.add_argument("--dependencies", type=pathlib.Path, required=True)
    parser.add_argument("--environment", type=pathlib.Path, required=True)
    parser.add_argument("--profile", type=pathlib.Path, required=True)
    parser.add_argument("--freeze", action="store_true")
    opts = parser.parse_args()
    observed = collect(opts.source, opts.dependencies, json.loads(opts.environment.read_text()))
    encoded = (json.dumps(observed, indent=2, sort_keys=True) + "\n").encode()
    if opts.freeze:
        if opts.profile.exists():
            raise ValueError("Refusing to replace an existing frozen profile")
        opts.profile.write_bytes(encoded)
        opts.profile.with_suffix(".sha256").write_text(hashlib.sha256(encoded).hexdigest() + "\n")
    elif opts.profile.read_bytes() != encoded:
        raise ValueError("Frozen source/runtime/profile identity changed")
    print(json.dumps({"profile_sha256": hashlib.sha256(encoded).hexdigest(), "mode": "frozen" if opts.freeze else "validated",
                      "source_files": len(observed["source_sha256"]), "runtime_files": len(observed["numerical_runtime_sha256"])}))
