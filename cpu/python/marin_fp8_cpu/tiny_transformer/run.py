"""Save exact native CPU reference words and compiler records for tiny Llama.

Run this in the separately pinned environment, with the pinned Marin workspace
source directories on PYTHONPATH. All inputs and outputs are deliberately public
development fixtures. This program generates no cryptographic proof.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.metadata
import json
import pathlib
import platform
import resource
import sys
import time

import equinox as eqx
import haliax as hax
import haliax.quantization as haxq
import jax
import jmp
import numpy as np
from jax.extend import core

from levanter.trainer_state import trainables_only

import reference
import reference_profile


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_json(path: pathlib.Path, data) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def arrays(tree):
    return [(jax.tree_util.keystr(p), x) for p, x in jax.tree_util.tree_flatten_with_path(tree)[0] if eqx.is_array(x)]


def tree_record(tree, output: pathlib.Path, stem: str):
    """Store raw little-endian words, preserving BF16/FP8 representations."""
    output.mkdir(parents=True, exist_ok=True)
    entries = []
    for index, (path, value) in enumerate(arrays(tree)):
        host = np.asarray(jax.device_get(value))
        raw = host.tobytes(order="C")
        filename = f"{stem}-{index:03d}.bin"
        (output / filename).write_bytes(raw)
        entries.append({
            "path": path, "shape": list(host.shape), "dtype": str(host.dtype),
            "bytes": len(raw), "sha256": digest(raw), "file": filename,
            "finite": bool(np.isfinite(host.astype(np.float64)).all()),
        })
    aggregate = digest(json.dumps([{k: v for k, v in e.items() if k != "file"} for e in entries], sort_keys=True).encode())
    record = {"sha256": aggregate, "leaves": entries, "byte_order": sys.byteorder}
    write_json(output / f"{stem}.json", record)
    return record


def named_layout(tree):
    leaves = jax.tree_util.tree_flatten_with_path(tree, is_leaf=hax.is_named_array)[0]
    return [{"path": jax.tree_util.keystr(p), "axes": [{"name": a.name, "size": a.size} for a in v.axes],
             "shape": list(v.array.shape), "dtype": str(v.dtype)} for p, v in leaves if hax.is_named_array(v)]


def primitive_inventory(closed):
    count = collections.Counter()
    def visit(graph):
        if isinstance(graph, core.ClosedJaxpr):
            graph = graph.jaxpr
        if isinstance(graph, core.Jaxpr):
            for eqn in graph.eqns:
                count[eqn.primitive.name] += 1
                for value in eqn.params.values():
                    visit(value)
        elif isinstance(graph, (tuple, list)):
            for value in graph:
                visit(value)
        elif isinstance(graph, dict):
            for value in graph.values():
                visit(value)
    visit(closed)
    return dict(sorted(count.items()))


def parameter_inventory(model, adam):
    _, parameters = haxq.partition_for_grad_overwrite(trainables_only(model, True))
    mask = adam.build_weight_decay_mask()(parameters)
    masks = {jax.tree_util.keystr(p): bool(v) for p, v in jax.tree_util.tree_flatten_with_path(mask)[0]}
    result = []
    leaves = jax.tree_util.tree_flatten_with_path(parameters, is_leaf=hax.is_named_array)[0]
    for key, named_value in leaves:
        value = named_value.array if hax.is_named_array(named_value) else named_value
        if not eqx.is_array(value):
            continue
        path = jax.tree_util.keystr(key)
        result.append({"path": path, "shape": list(value.shape), "dtype": str(value.dtype),
                       "scalars": int(value.size), "weight_decay": masks[path],
                       "axes": [{"name": a.name, "size": a.size} for a in named_value.axes] if hax.is_named_array(named_value) else []})
    assert sum(v["scalars"] for v in result) == 792
    assert len(result) == 12
    assert sum(v["scalars"] for v in result if v["weight_decay"]) == 704
    return result


def delta_record(before, after):
    left, right = dict(arrays(before)), dict(arrays(after))
    assert left.keys() == right.keys()
    entries = []
    for path in left:
        a, b = np.asarray(left[path]), np.asarray(right[path])
        assert a.shape == b.shape and a.dtype == b.dtype
        aa = a.reshape(-1).view(np.uint8).reshape(a.size, a.dtype.itemsize)
        bb = b.reshape(-1).view(np.uint8).reshape(b.size, b.dtype.itemsize)
        entries.append({"path": path, "scalars": int(a.size),
                        "changed_words": int(np.count_nonzero(np.any(aa != bb, axis=1)))})
    return entries


def run(output: pathlib.Path, fixture: str, repetitions: int, profile_sha256: str):
    output.mkdir(parents=True, exist_ok=False)
    assert jax.default_backend() == "cpu"
    assert not jax.config.jax_enable_x64
    assert sys.byteorder == "little"
    model, state, example, key, optimizer, adam = reference.build_fixture(fixture)
    initial_adam = state.inner_state[1]
    assert int(state.count) == int(initial_adam.count) == 0
    assert all(str(v.dtype) == "float32" and not np.count_nonzero(np.asarray(v))
               for _, v in arrays((initial_adam.mu, initial_adam.nu)))
    parameters = parameter_inventory(model, adam)
    write_json(output / "PARAMETERS.json", parameters)
    initial = tree_record((model, state, example, key), output / "initial", "tree")
    write_json(output / "INITIAL_NAMED_LAYOUT.json", named_layout((model, state, example, key)))
    compute_model = jmp.get_policy(reference.COMPUTE_POLICY).cast_to_compute(model)
    write_json(output / "COMPUTE_DTYPES.json", [{"path": p, "shape": list(v.shape), "dtype": str(v.dtype)} for p, v in arrays(compute_model)])
    step = reference.build_step(optimizer)
    args = model, state, example, key
    started = time.perf_counter()
    lowered = eqx.filter_jit(step).lower(*args)
    (output / "stablehlo.mlir").write_text(lowered.as_text())
    compiled = lowered.compile()
    compile_seconds = time.perf_counter() - started
    (output / "optimized_hlo.txt").write_text(compiled.compiled.as_text())
    cost = compiled.compiled.cost_analysis()
    write_json(output / "COMPILER_COST.json", cost)
    closed, _, _ = eqx.filter_make_jaxpr(step)(*args)
    (output / "jaxpr.txt").write_text(str(closed))
    write_json(output / "PRIMITIVES.json", primitive_inventory(closed))
    results = []
    first_result = None
    for iteration in range(repetitions):
        start = time.perf_counter()
        values = jax.block_until_ready(compiled(*args))
        elapsed = time.perf_counter() - start
        record = tree_record(values, output / f"repetition-{iteration:02d}", "outputs")
        assert all(e["finite"] for e in record["leaves"]), "Nonfinite reference output"
        if first_result is None:
            first_result = values
        else:
            assert results[0]["output_sha256"] == record["sha256"], "Native compiled repetitions differ"
        results.append({"iteration": iteration, "seconds": elapsed, "output_sha256": record["sha256"]})
    scalar_loss, gradients, next_model, next_state, updates, next_key = first_result
    next_adam = next_state.inner_state[1]
    assert int(next_state.count) == int(next_adam.count) == 1
    assert all(str(v.dtype) == "float32" for _, v in arrays((next_adam.mu, next_adam.nu)))
    write_json(output / "OUTPUT_NAMED_LAYOUT.json", named_layout(first_result))
    _, param_grads = haxq.partition_for_grad_overwrite(gradients)
    _, old_params = haxq.partition_for_grad_overwrite(model)
    _, new_params = haxq.partition_for_grad_overwrite(next_model)
    changed = delta_record(old_params, new_params)
    assert any(x["changed_words"] for x in changed), "Fixture produced no actual parameter updates"
    metadata_before, _ = haxq.partition_for_grad_overwrite(model)
    metadata_after, _ = haxq.partition_for_grad_overwrite(next_model)
    metadata_delta = delta_record(metadata_before, metadata_after)
    metadata_summary = []
    old_metadata = dict(arrays(metadata_before))
    assert len(old_metadata) == 48
    for path, value in arrays(metadata_after):
        before, after = np.asarray(old_metadata[path]), np.asarray(value)
        assert str(before.dtype) == str(after.dtype) == "float32"
        is_history = "history" in path
        assert np.all(before == (0 if is_history else 1))
        if not is_history:
            assert np.all(after == (0 if "lm_head" in path else 1))
        metadata_summary.append({"path": path, "shape": list(after.shape), "dtype": str(after.dtype),
                                 "nonzero": int(np.count_nonzero(after)),
                                 "first_value": float(after.reshape(-1)[0])})
    grad_rows = []
    for path, gradient in arrays(param_grads):
        raw = np.asarray(gradient)
        grad_rows.append({"path": path, "dtype": str(raw.dtype), "shape": list(raw.shape),
                          "nonzero": int(np.count_nonzero(raw)), "scalars": int(raw.size)})
    assert sum(v["scalars"] for v in grad_rows) == 792
    assert all(v["dtype"] == "float32" for v in grad_rows)
    report = {
        "status": "native_compiled_cpu_reference_accepted",
        "reference_profile_sha256": profile_sha256,
        "proof_generated": False, "fixture_declassification": "all deterministic benchmark inputs and outputs are public",
        "fixture": fixture, "tokens": reference.FIXTURES[fixture], "supervised_positions": 3,
        "trainable_parameters": 792, "parameter_tensors": 12,
        "decayed_parameters": 704, "excluded_from_decay": 88,
        "loss_fp32": float(scalar_loss), "loss_bits_hex": np.asarray(scalar_loss).tobytes().hex(),
        "initial_sha256": initial["sha256"], "repetitions": results,
        "compile_seconds": compile_seconds,
        "parameter_changes": changed, "parameter_gradients": grad_rows,
        "metadata_changes": metadata_delta,
        "metadata_after": metadata_summary,
        "adam_counts": {"initial": int(initial_adam.count), "next": int(next_adam.count), "moment_dtype": "float32"},
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "runtime": {"python": sys.version, "platform": platform.platform(), "backend": jax.default_backend(),
                    "devices": [str(d) for d in jax.devices()], "x64": bool(jax.config.jax_enable_x64),
                    "default_matmul_precision": jax.config.jax_default_matmul_precision},
        "numerical_packages": {n: importlib.metadata.version(n) for n in ["jax", "jaxlib", "equinox", "jmp", "optax", "numpy", "ml-dtypes"]},
        "mesh": {"axis_names": ["data"], "shape": [1], "axis_types": ["Explicit"], "axis_mapping": {}},
        "training_key_split": {"input": np.asarray(key).tolist(), "next": np.asarray(next_key).tolist()},
        "limits": ["Native execution and repeatability evidence, not a cryptographic proof", "One fresh-state update only", "No GPU or DeepSeek numerical equivalence claim", "Compiler traces are records, not a complete operation-level refinement argument"],
    }
    write_json(output / "RESULT.json", report)
    print(json.dumps({"status": report["status"], "fixture": fixture, "loss": report["loss_fp32"],
                      "parameters": 792, "repetitions_identical": True, "compile_seconds": compile_seconds}, sort_keys=True), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=pathlib.Path)
    parser.add_argument("--fixture", choices=reference.FIXTURES, default="ordinary")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--profile", type=pathlib.Path, required=True)
    parser.add_argument("--source", type=pathlib.Path, required=True)
    parser.add_argument("--dependencies", type=pathlib.Path, required=True)
    parser.add_argument("--environment", type=pathlib.Path, required=True)
    opts = parser.parse_args()
    if opts.repetitions < 2:
        parser.error("At least two identical-input executions are required")
    observed = reference_profile.collect(opts.source, opts.dependencies, json.loads(opts.environment.read_text()))
    encoded = (json.dumps(observed, indent=2, sort_keys=True) + "\n").encode()
    if opts.profile.read_bytes() != encoded:
        raise ValueError("Frozen source/runtime/profile identity changed")
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()), ("data",), axis_types=(jax.sharding.AxisType.Explicit,))
    with jax.set_mesh(mesh):
        run(opts.output, opts.fixture, opts.repetitions, digest(encoded))
