#!/usr/bin/env python3
"""Diagnose the frozen component's optimizer without changing optimization flags.

All standalone/probe graphs are diagnostic: their outputs are explicitly checked
against the saved whole-step graph, never assumed to have identical compilation.
The NumPy reconstruction is an independent finite-fixture check, not a theorem
about all inputs or a cryptographic proof.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys


def save(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def reconstruct_optimizer(gradient, master, *, flush_subnormals=False):
    """Replay the captured AArch64 optimizer schedule, fresh zero state only.

    No JAX calls occur here. NumPy binary32 ufuncs and the system's IEEE fmaf
    primitive are used. `flush_subnormals=True` explicitly applies input/output
    binary32 flush-to-signed-zero, as observed in the frozen JAX CPU executable.
    Both variants are recorded; the gradual-underflow failure is not discarded.
    Returns output arrays plus intermediate values useful for an arithmetic spec.
    """
    import ctypes
    import numpy as np

    f = np.float32
    g, w = np.asarray(gradient, dtype=np.float32), np.asarray(master, dtype=np.float32)
    if g.shape != (16, 32) or w.shape != (16, 32):
        raise ValueError("Frozen optimizer schedule requires 16x32 tensors")
    def clean(value):
        arr = np.asarray(value, dtype=np.float32)
        if not flush_subnormals:
            return arr
        bits = arr.view(np.uint32)
        return np.where((bits & np.uint32(0x7f800000)) == 0,
                        bits & np.uint32(0x80000000), bits).astype(np.uint32).view(np.float32)

    mul = lambda a, b: clean(np.multiply(clean(a), clean(b), dtype=np.float32))
    add = lambda a, b: clean(np.add(clean(a), clean(b), dtype=np.float32))
    div = lambda a, b: clean(np.divide(clean(a), clean(b), dtype=np.float32))
    fn = ctypes.CDLL(None).fmaf
    fn.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float]
    fn.restype = ctypes.c_float

    def fma(a, b, c):
        aa, bb, cc = np.broadcast_arrays(clean(a), clean(b), clean(c))
        return clean(np.asarray([fn(float(x), float(y), float(z)) for x, y, z in zip(aa.flat, bb.flat, cc.flat)],
                                dtype=np.float32).reshape(aa.shape))

    lanes = np.zeros(4, dtype=np.float32)
    for row in range(0, 16, 4):
        for col in range(32):
            vals = g[row:row + 4, col]
            lanes = fma(vals, vals, lanes)
    ss = add(add(lanes[0], lanes[1]), add(lanes[2], lanes[3]))
    norm = clean(np.sqrt(clean(ss), dtype=np.float32))
    clipped = g if norm < f(1) else div(g, norm)
    m = fma(f(.1), clipped, f(0))
    v = fma(f(.05), mul(clipped, clipped), f(0))
    inv1, inv2 = div(f(1), add(f(1), -f(.9))), div(f(1), add(f(1), -f(.95)))
    mh, vh = mul(m, inv1), mul(v, inv2)
    ratio = div(mh, add(clean(np.sqrt(clean(vh), dtype=np.float32)), f(1e-8)))
    decayed = fma(f(.1), w, ratio)
    return {"adam_m": m, "adam_v": v, "optimizer_update": mul(f(-6e-4), decayed),
            "updated_master": fma(f(-6e-4), decayed, w), "sum_square_lanes": lanes,
            "sum_square": ss, "norm": norm, "clipped": clipped, "ratio": ratio,
            "reciprocal_bias1": inv1, "reciprocal_bias2": inv2}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saved-results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-module", type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    env = json.loads((args.saved_results / "ENVIRONMENT.json").read_text())
    original_flags = env["environment"]["XLA_FLAGS"]
    for key, value in env["environment"].items():
        os.environ[key] = value
    # These two options emit evidence only; no optimization option is changed.
    os.environ["XLA_FLAGS"] = original_flags + f" --xla_dump_to={out / 'xla-dump'} --xla_dump_hlo_as_text=true"
    os.environ["JAX_COMPILATION_CACHE_DIR"] = str(out / "jax-cache")

    import ctypes
    import math

    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import numpy as np
    import optax

    if jax.default_backend() != "cpu":
        raise RuntimeError("CPU-only diagnostic")
    z = np.load(args.saved_results / "arrays.npz")
    mode = "whole_tree_jmp/"
    g = z[mode + "weight_gradient"].astype(np.float32)
    w = z["fixture/weight_master_fp32"].astype(np.float32)
    target = {k: z[mode + k] for k in ("adam_m", "adam_v", "updated_master", "optimizer_update")}
    eager_target = {k: z[mode + "eager/" + k] for k in ("adam_m", "adam_v", "updated_master")}

    def compare(a, b):
        a, b = np.asarray(a), np.asarray(b)
        if a.shape != b.shape or a.dtype != b.dtype:
            return {"same_shape_dtype": False}
        ai, bi = a.view(np.uint32), b.view(np.uint32)
        ordered = lambda u: np.where((u & 0x80000000) != 0, ~u, u | 0x80000000).astype(np.int64)
        ulp = np.abs(ordered(ai) - ordered(bi))
        return {"same_shape_dtype": True, "bit_exact": bool(np.array_equal(ai, bi)),
                "differing_words": int(np.count_nonzero(ai != bi)), "max_ulp": int(ulp.max()),
                "maximum_absolute_error": float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))}

    def compare_outputs(values):
        return {k: compare(np.asarray(jax.device_get(v)), target[k]) for k, v in values.items()}

    optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.scale_by_adam(b1=.9, b2=.95, eps=1e-8),
                            optax.add_decayed_weights(.1), optax.scale(-6e-4))

    def standalone(gradient, weight, state):
        update, next_state = optimizer.update(gradient, state, params=weight)
        return weight + update, next_state[1].mu, next_state[1].nu, update

    state = optimizer.init(jnp.asarray(w))
    lowered = jax.jit(standalone).lower(jnp.asarray(g), jnp.asarray(w), state)
    (out / "standalone.stablehlo.txt").write_text(lowered.as_text())
    executable = lowered.compile()
    (out / "standalone.optimized_hlo.txt").write_text(executable.as_text())
    values = jax.block_until_ready(executable(jnp.asarray(g), jnp.asarray(w), state))
    standalone_values = dict(zip(("updated_master", "adam_m", "adam_v", "optimizer_update"), values))
    result = {"scope": "bounded optimizer compiler diagnosis; no universal binary-refinement or cryptographic claim",
              "reference_optimization_flags": original_flags, "effective_flags_with_dump_only_options": os.environ["XLA_FLAGS"],
              "jax_version": jax.__version__, "machine": platform.machine(),
              "standalone_vs_whole_step": compare_outputs(standalone_values),
              "eager_vs_whole_step": {k: compare(v, target[k]) for k, v in eager_target.items()}}

    if args.reference_module:
        spec = importlib.util.spec_from_file_location("frozen_compiled_reference", args.reference_module)
        ref = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ref)
        model, x, initial_state, dy = ref.build_fixture()
        step = ref.build_step(dy)
        whole_lowered = eqx.filter_jit(step).lower(model, x, initial_state)
        (out / "whole_step.stablehlo.txt").write_text(whole_lowered.as_text())
        whole_compiled = whole_lowered.compile()
        # Equinox wraps the underlying JAX Compiled object as `compiled`.
        jax_compiled = whole_compiled.compiled
        (out / "whole_step.optimized_hlo.txt").write_text(jax_compiled.as_text())
        whole = jax.block_until_ready(whole_compiled(model, x, initial_state))
        result["canonical_replay_vs_saved"] = compare_outputs({"updated_master": whole[4].weight.array,
            "adam_m": whole[5][1].mu.weight.array, "adam_v": whole[5][1].nu.weight.array,
            "optimizer_update": whole[7]})
        result["canonical_weight_gradient_vs_saved"] = compare(np.asarray(whole[3]), g)
        rng = np.random.default_rng(20261112)
        base_x = np.asarray(x.array).astype(np.float32)
        cases = [(f"random_{i:02d}", rng.uniform(-4, 4, (8, 32)).astype(np.float32),
                  rng.uniform(-.5, .5, (16, 32)).astype(np.float32)) for i in range(16)]
        zero_x, zero_w = np.zeros((8, 32), np.float32), np.zeros((16, 32), np.float32)
        signed_x, signed_w = zero_x.copy(), zero_w.copy()
        signed_x.flat[::2], signed_w.flat[::2] = -np.float32(0), -np.float32(0)
        tiny_words = np.array([0x00000001, 0x007fffff, 0x00800000, 0x01000000,
                               0x80000001, 0x807fffff, 0x80800000, 0x81000000], np.uint32)
        tiny_w = np.resize(tiny_words.view(np.float32), (16, 32))
        ties_x = np.resize(np.array([-3.875, -2.125, -1.0625, -.03125, .03125, 1.0625, 2.125, 3.875], np.float32), (8, 32))
        # Halfway BF16 master values, with adjacent FP32 values on either side.
        master_mid = np.float32(.0625 + 2**-12)
        ties_w = np.resize(np.array([np.nextafter(master_mid, np.float32(-np.inf)), master_mid,
                                    np.nextafter(master_mid, np.float32(np.inf)), -master_mid], np.float32), (16, 32))
        cases.extend([("zero_all", zero_x, zero_w), ("zero_gradient_random_master", zero_x, w),
                      ("signed_zeros", signed_x, signed_w), ("fp8_rounding_ties", ties_x, w),
                      ("bf16_master_rounding_ties", base_x, ties_w), ("tiny_master_active", base_x, tiny_w),
                      ("tiny_master_zero_gradient", zero_x, tiny_w), ("clipping_inactive", base_x * np.float32(.001), w)])
        for factor in (.95, 1., 1.05):
            cases.append((f"clipping_near_one_{factor}", base_x * np.float32(factor / 22.921752783742697), w))
        transition_words = np.array([0x02000000, 0x02200000, 0x02400000, 0x02800000,
                                     0x82000000, 0x82200000, 0x82400000, 0x82800000], np.uint32)
        cases.append(("tiny_master_decay_transition_zero_gradient", zero_x,
                      np.resize(transition_words.view(np.float32), (16, 32))))
        base_ratio = reconstruct_optimizer(g, w)["ratio"]
        cancellation_w = (np.float64(6e-4) * base_ratio.astype(np.float64) / (1 - np.float64(6e-4) * .1)).astype(np.float32)
        cases.append(("near_master_update_cancellation", base_x, cancellation_w))
        case_results, case_arrays = {}, {}
        for name, host_x, host_w in cases:
            case_model = eqx.tree_at(lambda layer: layer.weight.array, model, jnp.asarray(host_w))
            case_x = eqx.tree_at(lambda inputs: inputs.array, x, jnp.asarray(host_x, dtype=jnp.bfloat16))
            actual = jax.block_until_ready(whole_compiled(case_model, case_x, initial_state))
            gradient = np.asarray(actual[3])
            expected = reconstruct_optimizer(gradient, host_w)
            expected_ftz = reconstruct_optimizer(gradient, host_w, flush_subnormals=True)
            observed = {"adam_m": np.asarray(actual[5][1].mu.weight.array),
                        "adam_v": np.asarray(actual[5][1].nu.weight.array),
                        "updated_master": np.asarray(actual[4].weight.array), "optimizer_update": np.asarray(actual[7])}
            comparisons = {k: compare(expected[k], v) for k, v in observed.items()}
            ftz_comparisons = {k: compare(expected_ftz[k], v) for k, v in observed.items()}
            case_results[name] = {"all_four_outputs_bit_exact": all(v.get("bit_exact", False) for v in comparisons.values()),
                                  "comparisons": comparisons, "norm_reconstruction": float(expected["norm"]),
                                  "clipping_active": bool(expected["norm"] >= np.float32(1)),
                                  "input_abs_max": float(np.abs(np.asarray(case_x.array).astype(np.float32)).max()),
                                  "master_abs_max": float(np.abs(host_w).max())}
            case_results[name]["explicit_ftz_model"] = {
                "all_four_outputs_bit_exact": all(v.get("bit_exact", False) for v in ftz_comparisons.values()),
                "comparisons": ftz_comparisons}
            for key, value in {"input": np.asarray(case_x.array).astype(np.float32), "master": host_w,
                               "weight_gradient": gradient, **observed}.items():
                case_arrays[name + "/" + key] = value
        np.savez_compressed(out / "additional_whole_step_cases.npz", **case_arrays)
        result["additional_bounded_whole_step_cases"] = {"count": len(case_results), "seed": 20261112,
            "one_executable_reused": True, "initial_state": "zero m/v/count; unit scales; zero histories; fixed original dy",
            "domain_tested": "x BF16 finite abs<=4, w FP32 finite abs<=.5; cases include signed zeros and subnormals",
            "all_cases_bit_exact": all(v["all_four_outputs_bit_exact"] for v in case_results.values()),
            "explicit_ftz_model_all_cases_bit_exact": all(v["explicit_ftz_model"]["all_four_outputs_bit_exact"] for v in case_results.values()),
            "cases": case_results}

    # Extra outputs alter fusion boundaries. They are observations of a separate
    # probe graph, and are not treated as canonical intermediate values.
    def probe(gradient):
        ss = jnp.sum(gradient * gradient)
        norm = jnp.sqrt(ss)
        clipped = gradient / norm
        m = jnp.float32(.1) * clipped
        v = jnp.float32(.05) * clipped * clipped
        return ss, norm, clipped, m, v

    probe_lowered = jax.jit(probe).lower(jnp.asarray(g))
    probe_executable = probe_lowered.compile()
    (out / "probe.optimized_hlo.txt").write_text(probe_executable.as_text())
    probe_values = jax.block_until_ready(probe_executable(jnp.asarray(g)))
    np.savez(out / "diagnostic_arrays.npz", gradient=g, master=w,
             **{k: np.asarray(v) for k, v in standalone_values.items()},
             **{k: np.asarray(v) for k, v in zip(("probe_sum_sq", "probe_norm", "probe_clipped", "probe_m", "probe_v"), probe_values)})
    result["probe_not_canonical"] = {"sum_sq": float(probe_values[0]), "norm": float(probe_values[1]),
                                    "adam_m_vs_whole": compare(np.asarray(probe_values[3]), target["adam_m"]),
                                    "adam_v_vs_whole": compare(np.asarray(probe_values[4]), target["adam_v"])}

    # Separate NumPy ufunc calls provide explicit binary32 operation boundaries.
    f = np.float32
    mul = lambda a, b: np.multiply(a, b, dtype=np.float32)
    add = lambda a, b: np.add(a, b, dtype=np.float32)
    div = lambda a, b: np.divide(a, b, dtype=np.float32)
    squared = mul(g, g)
    sequential = f(0)
    for value in squared.flat:
        sequential = add(sequential, value)
    sums = {"numpy_sum_f32": np.sum(squared, dtype=np.float32), "sequential_f32": sequential,
            "exact_sum_then_f32": f(math.fsum(float(v) for v in squared.flat))}
    libc = ctypes.CDLL(None)
    fmaf = libc.fmaf
    fmaf.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float]
    fmaf.restype = ctypes.c_float

    def fma(a, b, c):
        aa, bb, cc = np.broadcast_arrays(a, b, c)
        return np.asarray([fmaf(float(x), float(y), float(z)) for x, y, z in zip(aa.flat, bb.flat, cc.flat)],
                          dtype=np.float32).reshape(aa.shape)

    def finish(m, v, variant):
        # Count is exactly one. The source computes bias denominators in f32.
        bc1, bc2 = add(f(1), -f(.9)), add(f(1), -f(.95))
        mh, vh = div(m, bc1), div(v, bc2)
        denom = add(np.sqrt(vh, dtype=np.float32), f(1e-8))
        ratio = div(mh, denom)
        decay = mul(f(.1), w)
        delta = mul(f(-6e-4), add(ratio, decay))
        master = add(w, delta)
        return {"adam_m": compare(m, target["adam_m"]), "adam_v": compare(v, target["adam_v"]),
                "updated_master": compare(master, target["updated_master"]),
                "updated_master_fused_final": compare(fma(f(-6e-4), add(ratio, decay), w), target["updated_master"]),
                "variant": variant}

    candidates = {}
    for sum_name, ss in sums.items():
        norm = f(math.sqrt(float(ss)))
        inverse = div(f(1), norm)
        rsqrt = f(1 / math.sqrt(float(ss)))
        clips = {"divide": div(g, norm), "multiply_rounded_inverse": mul(g, inverse), "multiply_rsqrt": mul(g, rsqrt)}
        for clip_name, clip in clips.items():
            ms = {"m_after_clip": mul(f(.1), clip),
                  "m_coefficient_div_norm": mul(g, div(f(.1), norm)),
                  "m_coefficient_times_inverse": mul(g, mul(f(.1), inverse))}
            vs = {"square_then_v_coefficient": mul(f(.05), mul(clip, clip)),
                  "v_coefficient_then_square": mul(mul(f(.05), clip), clip)}
            for m_name, m in ms.items():
                for v_name, v in vs.items():
                    name = "/".join((sum_name, clip_name, m_name, v_name))
                    candidates[name] = finish(m, v, name)
    result["independent_numpy_candidates"] = candidates
    result["f32_sum_candidates"] = {k: {"value": float(v), "bits": int(np.asarray(v).view(np.uint32))} for k, v in sums.items()}
    # The actual AArch64 reduce_sqrt kernel keeps four FP32 lanes. Each lane
    # traverses columns 0..31 of rows lane,lane+4,lane+8,lane+12; the final
    # horizontal adds are (lane0+lane1)+(lane2+lane3), followed by FSQRT.
    machine = reconstruct_optimizer(g, w)
    reconstructed = {k: machine[k] for k in target}
    result["independent_machine_schedule_reconstruction"] = {
        "scope": "fresh zero optimizer state; this fixed graph/CPU lowering; saved finite fixture",
        "model_primitives": "separate NumPy FP32 ufuncs + host IEEE fmaf; no JAX calls",
        "sum_square_lanes": [float(v) for v in machine["sum_square_lanes"]],
        "sum_square": float(machine["sum_square"]), "norm": float(machine["norm"]),
        "reciprocal_bias1": float(machine["reciprocal_bias1"]), "reciprocal_bias2": float(machine["reciprocal_bias2"]),
        "vs_saved_whole_step": {k: compare(v, target[k]) for k, v in reconstructed.items()},
        "requires_supported_domain_justification": ["FP32/FMA/subnormal/exception policy",
            "frozen reduction mapping and machine lowering", "fresh zero states and count0",
            "native powf exponent1 returns stored beta; other optimizer counts not modeled"],
    }
    np.savez(out / "reconstructed_optimizer_arrays.npz", **reconstructed,
             clipped=machine["clipped"], ratio=machine["ratio"], norm=machine["norm"], sum_square=machine["sum_square"])
    # Independently account for the original eager discrepancy too. Its sum is
    # sequential and the scalar norm reciprocal is multiplied into the tensor;
    # decay, LR multiplication and final master addition are separate operations.
    eager_norm = np.sqrt(sequential, dtype=np.float32)
    eager_clip = mul(g, div(f(1), eager_norm))
    eager_m = mul(f(.1), eager_clip)
    eager_v = mul(f(.05), mul(eager_clip, eager_clip))
    eager_mh = mul(eager_m, div(f(1), add(f(1), -f(.9))))
    eager_vh = mul(eager_v, div(f(1), add(f(1), -f(.95))))
    eager_ratio = div(eager_mh, add(np.sqrt(eager_vh, dtype=np.float32), f(1e-8)))
    eager_update = mul(f(-6e-4), add(eager_ratio, mul(f(.1), w)))
    eager_master = add(w, eager_update)
    eager_reconstructed = {"adam_m": eager_m, "adam_v": eager_v, "updated_master": eager_master}
    result["independent_eager_schedule_reconstruction"] = {
        "sum_square": float(sequential), "norm": float(eager_norm),
        "vs_saved_eager": {k: compare(v, eager_target[k]) for k, v in eager_reconstructed.items()},
        "scope": "same original finite fixture; sequential reduction, rounded reciprocal clipping, separate scalar operation boundaries"}
    # This graph is deliberately executed without a whole-function jit. Its
    # agreement with the old eager arrays is checked rather than assumed.
    eager_replay = jax.block_until_ready(standalone(jnp.asarray(g), jnp.asarray(w), state))
    replay_eager = dict(zip(("updated_master", "adam_m", "adam_v", "optimizer_update"), eager_replay))
    result["eager_optimizer_replay_vs_saved_eager"] = {k: compare(np.asarray(replay_eager[k]), v) for k, v in eager_target.items()}
    np.savez(out / "reconstructed_eager_optimizer_arrays.npz", **eager_reconstructed, optimizer_update=eager_update)
    # Preserve disassembly of the actual canonical objects. HLO dump produced
    # objects on this backend, but no textual LLVM IR; disassembly is the lower
    # level evidence used above, without enabling alternate optimization flags.
    assembly = out / "assembly"
    assembly.mkdir()
    disassembled = []
    for obj in sorted((out / "xla-dump").glob("*.jit_step.obj-file.*.o")):
        dest = assembly / (obj.name + ".txt")
        dest.write_text(subprocess.check_output(["otool", "-tvV", str(obj)], text=True))
        disassembled.append(str(dest.relative_to(out)))
    result["canonical_object_disassembly"] = disassembled
    result["textual_llvm_ir_emitted"] = bool(list((out / "xla-dump").glob("*.ll")))
    result["analysis_source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result["canonical_source_sha256"] = hashlib.sha256(args.reference_module.read_bytes()).hexdigest() if args.reference_module else None
    save(out / "FINDINGS.json", result)
    save(out / "MANIFEST.json", {str(p.relative_to(out)): {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "bytes": p.stat().st_size}
                                 for p in sorted(out.rglob("*")) if p.is_file() and p.name != "MANIFEST.json"})
    printed = {k: v for k, v in result.items() if k not in (
        "independent_numpy_candidates", "canonical_object_disassembly", "additional_bounded_whole_step_cases")}
    if "additional_bounded_whole_step_cases" in result:
        batch = result["additional_bounded_whole_step_cases"]
        printed["additional_case_summary"] = {"count": batch["count"], "all_cases_bit_exact": batch["all_cases_bit_exact"],
            "failing_cases": [k for k, v in batch["cases"].items() if not v["all_four_outputs_bit_exact"]],
            "explicit_ftz_model_all_cases_bit_exact": batch["explicit_ftz_model_all_cases_bit_exact"],
            "explicit_ftz_model_failing_cases": [k for k, v in batch["cases"].items() if not v["explicit_ftz_model"]["all_four_outputs_bit_exact"]]}
    print(json.dumps(printed, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
