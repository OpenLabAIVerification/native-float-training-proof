"""Capture two consecutive compiled updates with the canonical output boundary.

The second invocation consumes the first invocation's actual model (including
all FP8 state), optimizer state, and key. No reconstruction or extra JIT output
is used. Repetitions replay complete chains, rather than fresh single steps.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import time

import equinox as eqx
import haliax.quantization as haxq
import jax
import jax.numpy as jnp
import numpy as np

import carried_profile
import reference
import run as fresh


def words(value):
    host = np.asarray(jax.device_get(value))
    assert host.dtype.itemsize == 4
    return [f"{int(v):08x}" for v in host.reshape(-1).view(np.uint32)]


def state_summary(model, state, key):
    metadata, _ = haxq.partition_for_grad_overwrite(model)
    scales, histories = [], []
    for path, value in fresh.arrays(metadata):
        host = np.asarray(value)
        row = {"path": path, "shape": list(host.shape), "words_hex": words(host),
               "nonzero": int(np.count_nonzero(host))}
        if "history" in path:
            row["nonzero_indices"] = np.flatnonzero(host).tolist()
            # Full history words remain in the exact binary tree capture.
            row["words_hex"] = [f"{int(v):08x}" for v in host.reshape(-1).view(np.uint32)[np.flatnonzero(host)]]
            histories.append(row)
        else:
            row["value"] = host.reshape(-1).tolist()
            scales.append(row)
    adam = state.inner_state[1]
    moment_rows = []
    for family, moment in [("mu", adam.mu), ("nu", adam.nu)]:
        for path, value in fresh.arrays(moment):
            host = np.asarray(value)
            moment_rows.append({"family": family, "path": path, "scalars": int(host.size),
                                "dtype": str(host.dtype), "nonzero": int(np.count_nonzero(host))})
    counters = [{"path": p, "value": int(np.asarray(v)), "word_hex": words(v)[0]}
                for p, v in fresh.arrays(state) if p.endswith(".count")]
    assert len(counters) == 3
    assert len(scales) == len(histories) == 24
    assert len(moment_rows) == 24
    return {"counters": counters, "moments": moment_rows,
            "nonzero_moment_words": sum(v["nonzero"] for v in moment_rows),
            "scales": scales, "histories": histories,
            "nonunit_active_scales": sum(any(v != "3f800000" for v in row["words_hex"])
                                         for row in scales if "lm_head" not in row["path"]),
            "training_key_words_hex": words(key)}


def compiler_mapping(compiled, args, values, hlo, inputs, outputs):
    """Bind optimized physical parameters/root operands to captured tree leaves."""
    entry = hlo[hlo.index("\nENTRY "):]
    first = jax.tree_util.tree_flatten_with_path(args[0])[0]
    rest = jax.tree_util.tree_flatten_with_path((args[1:] + (None,), {}))[0]
    by_path = {e["path"]: dict(index=i, **e) for i, e in enumerate(inputs["leaves"])}
    parameters = []
    for line in entry.splitlines()[1:]:
        match = re.search(r"^\s*%(dynamic_nodonate__(first|rest)___(\d+)_\.\d+) = (.*?) parameter\((\d+)\)", line)
        if not match:
            continue
        symbol, group, index, hlo_type, number = match.groups()
        path, value = (first if group == "first" else rest)[int(index)]
        assert eqx.is_array(value)
        if group == "first":
            semantic = "[0]" + jax.tree_util.keystr(path)
        else:
            semantic = re.sub(r"^\[0\]\[(\d+)\]", lambda m: f"[{int(m[1]) + 1}]", jax.tree_util.keystr(path))
        leaf = by_path[semantic]
        assert fresh.digest(np.asarray(value).tobytes()) == leaf["sha256"]
        parameters.append({"parameter_number": int(number), "hlo_symbol": symbol, "hlo_type": hlo_type,
                           "input_leaf_index": leaf["index"], "path": semantic, "sha256": leaf["sha256"]})
    assert [v["parameter_number"] for v in parameters] == list(range(len(parameters)))
    assert len(parameters) >= 84
    roots = [line for line in entry.splitlines() if line.lstrip().startswith("ROOT ")]
    assert len(roots) == 1
    operands = re.search(r" tuple\((.*)\)\s*$", roots[0]).group(1)
    operands = [v.strip() for v in re.sub(r"/\*.*?\*/", "", operands).split(",")]
    assert len(operands) == len(outputs["leaves"]) + 1
    physical = [{"root_index": 0, "hlo_symbol": operands[0], "role": "Equinox int32 marker", "word_hex": "00000000"}]
    physical += [{"root_index": i + 1, "hlo_symbol": operands[i + 1], "output_leaf_index": i,
                  "path": leaf["path"], "sha256": leaf["sha256"]} for i, leaf in enumerate(outputs["leaves"])]
    used = {v["input_leaf_index"] for v in parameters}
    return {"parameters": parameters, "root_outputs": physical,
            "eliminated_input_leaves": [dict(index=i, **v) for i, v in enumerate(inputs["leaves"]) if i not in used],
            "scheduled_entry_instruction_order": [line.strip().split(" = ", 1)[0] for line in entry.splitlines()
                                                  if " = " in line and (line.lstrip().startswith("%") or line.lstrip().startswith("ROOT "))]}


def optimizer_samples(args, values):
    old_model, old_state, _, _ = args
    _, grads, new_model, new_state, updates, _ = values
    trees = {"master_in": old_model, "gradient": grads, "mu_in": old_state.inner_state[1].mu,
             "nu_in": old_state.inner_state[1].nu, "mu_out": new_state.inner_state[1].mu,
             "nu_out": new_state.inner_state[1].nu, "update": updates, "master_out": new_model}
    leaves = {name: dict(fresh.arrays(tree)) for name, tree in trees.items()}
    result = []
    for path, value in leaves["mu_in"].items():
        size = value.size
        for index in sorted({0, size // 2, size - 1}):
            result.append({"path": path, "flat_index": int(index),
                           "words_hex": {name: words(items[path])[index] for name, items in leaves.items()}})
    return result


def compile_boundary(step, args, output):
    output.mkdir()
    start = time.perf_counter()
    lowered = eqx.filter_jit(step).lower(*args)
    (output / "stablehlo.mlir").write_text(lowered.as_text())
    compiled = lowered.compile()
    hlo = compiled.compiled.as_text()
    (output / "optimized_hlo.txt").write_text(hlo)
    fresh.write_json(output / "COMPILER_COST.json", compiled.compiled.cost_analysis())
    closed, _, _ = eqx.filter_make_jaxpr(step)(*args)
    (output / "jaxpr.txt").write_text(str(closed))
    fresh.write_json(output / "PRIMITIVES.json", fresh.primitive_inventory(closed))
    return compiled, hlo, time.perf_counter() - start


def capture(output, fixture, repetitions, profile_sha256):
    output.mkdir(parents=True, exist_ok=False)
    assert jax.default_backend() == "cpu" and not jax.config.jax_enable_x64 and sys.byteorder == "little"
    model, state, example, key, optimizer, adam = reference.build_fixture(fixture)
    args0 = model, state, example, key
    initial_summary = state_summary(model, state, key)
    assert all(v["value"] == 0 for v in initial_summary["counters"])
    assert initial_summary["nonzero_moment_words"] == initial_summary["nonunit_active_scales"] == 0
    fresh.write_json(output / "PARAMETERS.json", fresh.parameter_inventory(model, adam))
    fresh.write_json(output / "INITIAL_STATE.json", initial_summary)
    step = reference.build_step(optimizer)
    compiled, hlos, compile_seconds = [], [], []
    reports, first_hashes = [], []
    for repetition in range(repetitions):
        args = args0
        chain, previous = [], None
        for boundary in range(2):
            run_path = output / f"repetition-{repetition:02d}" / f"step-{boundary + 1}"
            inputs = fresh.tree_record(args, run_path / "inputs", "tree")
            if repetition == 0:
                executable, hlo, seconds = compile_boundary(step, args, output / f"step-{boundary + 1}-compiler")
                compiled.append(executable)
                hlos.append(hlo)
                compile_seconds.append(seconds)
            start = time.perf_counter()
            values = jax.block_until_ready(compiled[boundary](*args))
            elapsed = time.perf_counter() - start
            outputs = fresh.tree_record(values, run_path / "outputs", "tree")
            assert all(v["finite"] for v in outputs["leaves"])
            if repetition == 0:
                first_hashes.append(outputs["sha256"])
                fresh.write_json(output / f"step-{boundary + 1}-compiler" / "ARRAY_MAPPING.json",
                                 compiler_mapping(compiled[boundary], args, values, hlos[boundary], inputs, outputs))
            else:
                assert outputs["sha256"] == first_hashes[boundary], "Complete native chain repetition differs"
            summary = state_summary(values[2], values[3], values[5])
            assert all(v["value"] == boundary + 1 for v in summary["counters"])
            assert summary["nonzero_moment_words"] > 0
            if boundary == 1:
                assert summary["nonunit_active_scales"] > 0
                links = []
                previous_entries = {v["path"]: v for v in previous["leaves"]}
                for value in inputs["leaves"]:
                    src = next((source + value["path"][len(dest):] for dest, source in [("[0]", "[2]"), ("[1]", "[3]"), ("[3]", "[5]")]
                                if value["path"].startswith(dest)), None)
                    if src is not None:
                        assert value["sha256"] == previous_entries[src]["sha256"]
                        links.append({"input_path": value["path"], "previous_output_path": src, "sha256": value["sha256"]})
                fresh.write_json(run_path / "CARRY_LINKS.json", links)
                # The objects, not merely equal reconstructions, are carried.
                assert args[0] is previous_values[2] and args[1] is previous_values[3] and args[3] is previous_values[5]
            fresh.write_json(run_path / "STATE_AFTER.json", summary)
            fresh.write_json(run_path / "PARAMETER_CHANGES.json", fresh.delta_record(
                haxq.partition_for_grad_overwrite(args[0])[1], haxq.partition_for_grad_overwrite(values[2])[1]))
            fresh.write_json(run_path / "OPTIMIZER_SAMPLES.json", optimizer_samples(args, values))
            loss_words = words(values[0])
            chain.append({"step": boundary + 1, "input_sha256": inputs["sha256"], "output_sha256": outputs["sha256"],
                          "loss_fp32": float(values[0]), "loss_word_hex": loss_words[0], "seconds": elapsed,
                          "input_leaves": len(inputs["leaves"]), "output_leaves": len(outputs["leaves"]),
                          "state_after": summary})
            previous, previous_values = outputs, values
            args = values[2], values[3], example, values[5]
        reports.append({"repetition": repetition, "steps": chain})
    # Explicitly labelled auxiliary compilation; no outputs are added to step.
    def diagnostic_powers(count):
        return tuple(jnp.power(jnp.float32(beta), count.astype(jnp.float32)) for beta in (0.9, 0.95))
    powers = jax.jit(diagnostic_powers).lower(jnp.int32(2)).compile()
    pow_values = powers(jnp.int32(2))
    (output / "DIAGNOSTIC_POWERS_HLO.txt").write_text(powers.as_text())
    power_report = {"scope": "Separate diagnostic compilation, not additional canonical outputs", "count": 2,
                    "beta1_pow_word_hex": words(pow_values[0])[0], "beta2_pow_word_hex": words(pow_values[1])[0]}
    fresh.write_json(output / "DIAGNOSTIC_POWERS.json", power_report)
    report = {"status": "native_compiled_cpu_two_consecutive_steps_accepted", "fixture": fixture,
              "profile_sha256": profile_sha256, "canonical_return_tuple_unchanged": True,
              "repetitions_identical": True, "actual_object_carry_verified": True,
              "compile_seconds": compile_seconds, "optimized_hlo_sha256": [fresh.digest(v.encode()) for v in hlos],
              "optimized_hlo_identical_across_boundaries": hlos[0] == hlos[1], "repetitions": reports,
              "diagnostic_powers": power_report,
              "limits": ["Native execution evidence only; no cryptographic proof", "Exactly two steps from the pinned fresh initializer", "No GPU equivalence claim"]}
    fresh.write_json(output / "RESULT.json", report)
    print(json.dumps({k: report[k] for k in ["status", "fixture", "repetitions_identical", "optimized_hlo_identical_across_boundaries"]}, sort_keys=True), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--fixture", choices=reference.FIXTURES, required=True)
    parser.add_argument("--repetitions", type=int, default=2)
    parser.add_argument("--profile", type=pathlib.Path, required=True)
    parser.add_argument("--source", type=pathlib.Path, required=True)
    parser.add_argument("--dependencies", type=pathlib.Path, required=True)
    parser.add_argument("--environment", type=pathlib.Path, required=True)
    opts = parser.parse_args()
    if opts.repetitions < 2:
        parser.error("At least two complete identical-input chains are required")
    profile = carried_profile.collect(opts.source, opts.dependencies, json.loads(opts.environment.read_text()))
    encoded = (json.dumps(profile, indent=2, sort_keys=True) + "\n").encode()
    if opts.profile.exists():
        if opts.profile.read_bytes() != encoded:
            raise ValueError("Frozen carried source/runtime/profile identity changed")
    else:
        opts.profile.write_bytes(encoded)
        opts.profile.with_suffix(".sha256").write_text(fresh.digest(encoded) + "\n")
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()), ("data",), axis_types=(jax.sharding.AxisType.Explicit,))
    with jax.set_mesh(mesh):
        capture(opts.output, opts.fixture, opts.repetitions, fresh.digest(encoded))
