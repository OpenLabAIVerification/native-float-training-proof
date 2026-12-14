#!/usr/bin/env python3
"""Compare the joint numerical model with one unchanged whole-step executable.

Expected outputs are derived from input words, independent format/integer-dot
rules, the recovered scalar-loss reduction, and the recovered optimizer machine
schedule. Expected gradients do not come from the native step. No proof is made.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import time

import equinox as eqx
import haliax as hax
import jax
import jax.numpy as jnp
import numpy as np

from compiled_reference import build_fixture, build_step
from linear_arithmetic_analysis import bf16_array, bf16_bits_rne, bf16_value, exact_dot_oracle, fixtures, raw_words
from loss_arithmetic import scalar_loss
from optimizer_analysis import reconstruct_optimizer
from reference_domain import fresh_state_words, validate_initial_words
from reference_profile import check_runtime, load_profile, validate_fixed_seed


def save_json(path: Path, obj: object) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


def extra_cases(original_x: np.ndarray, original_w: np.ndarray):
    zero_x = np.zeros((8, 32), np.uint16)
    # Inactive / near-threshold / active clipping with the same static seed.
    x = bf16_value(original_x)
    for factor in (.001, .95 / 22.921752783742697, 1 / 22.921752783742697, 1.05 / 22.921752783742697):
        bits = bf16_bits_rne((x * np.float32(factor)).view(np.uint32))
        yield f"clipping-factor-{factor}", bits, original_w
    tiny = np.resize(np.asarray([1, 0x007FFFFF, 0x00800000, 0x01000000,
                                 0x80000001, 0x807FFFFF, 0x80800000, 0x81000000], np.uint32), (16, 32))
    yield "tiny-masters-zero-gradient", zero_x, tiny
    transition = np.resize(np.asarray([0x02000000, 0x02200000, 0x02400000, 0x02800000,
                                       0x82000000, 0x82200000, 0x82400000, 0x82800000], np.uint32), (16, 32))
    yield "tiny-decay-transition-zero-gradient", zero_x, transition
    yield "ordinary-masters-zero-gradient", zero_x, original_w
    yield "positive-zero-input-negative-zero-master", zero_x, np.full((16, 32), 0x80000000, np.uint32)
    yield "negative-zero-input-positive-zero-master", np.full((8, 32), 0x8000, np.uint16), np.zeros((16, 32), np.uint32)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    profile, profile_identity = load_profile()
    runtime_check = check_runtime(profile)
    if jax.default_backend() != "cpu":
        raise RuntimeError("Only the frozen CPU backend is admitted")
    model, inputs, state, dy = build_fixture()
    expected_fresh = fresh_state_words()
    initial_arrays = {"adam_count": state[1].count, "adam_m": state[1].mu.weight.array,
                      "adam_v": state[1].nu.weight.array,
                      **{name: getattr(model.dot_general, name) for name in expected_fresh
                         if name not in ("adam_count", "adam_m", "adam_v")}}
    for name, expected in expected_fresh.items():
        if not np.array_equal(raw_words(initial_arrays[name]), expected):
            raise ValueError("Reference initializer violates the frozen fresh state: " + name)
    original_x, original_w = raw_words(inputs.array), raw_words(model.weight.array)
    dy_words = raw_words(dy)
    validate_fixed_seed(dy_words, profile)
    dy_values = bf16_value(dy_words)
    compiled = eqx.filter_jit(build_step(dy)).lower(model, inputs, state).compile()
    (out / "WHOLE_STEP.optimized_hlo.txt").write_text(compiled.compiled.as_text())
    all_cases = list(fixtures(original_x, original_w)) + list(extra_cases(original_x, original_w))
    records, arrays = [], {}
    for name, x_words, w_words in all_cases:
        validate_initial_words(x_words, w_words)
        x = hax.named(bf16_array(x_words), inputs.axes)
        weight = jax.lax.bitcast_convert_type(jnp.asarray(w_words, jnp.uint32), jnp.float32)
        layer = dataclasses.replace(model, weight=hax.named(weight, model.weight.axes))
        actual = jax.block_until_ready(compiled(layer, x, state))
        linear = exact_dot_oracle(x_words, w_words, dy_values)
        optimizer = reconstruct_optimizer(linear["weight_gradient"].view(np.float32),
                                          w_words.view(np.float32), flush_subnormals=True)
        expected = {
            "loss": np.asarray(scalar_loss(linear["output"], dy_words)).view(np.uint32),
            "output": linear["output"],
            "input_gradient": linear["input_gradient"],
            "weight_gradient": linear["weight_gradient"],
            "updated_master": optimizer["updated_master"].view(np.uint32),
            "optimizer_update": optimizer["optimizer_update"].view(np.uint32),
            "adam_m": optimizer["adam_m"].view(np.uint32),
            "adam_v": optimizer["adam_v"].view(np.uint32),
            "adam_count": np.asarray(1, np.uint32),
        }
        observed = {
            "loss": actual[0], "output": actual[1], "input_gradient": actual[2],
            "weight_gradient": actual[3], "updated_master": actual[4].weight.array,
            "optimizer_update": actual[7], "adam_m": actual[5][1].mu.weight.array,
            "adam_v": actual[5][1].nu.weight.array, "adam_count": actual[5][1].count,
        }
        maxima = {
            "input": np.max(np.abs(bf16_value(x_words))),
            "kernel": np.max(np.abs(bf16_value(linear["weight_bf16_words"]))),
            "output_grad": np.max(np.abs(dy_values)),
        }
        for prefix, maximum in maxima.items():
            history = np.zeros(1024, np.uint32)
            word = int(np.asarray(maximum, np.float32).view(np.uint32))
            history[0] = word if word >= 0x00800000 else 0
            for source_name, dg in (("updated", actual[4].dot_general), ("overwrite", actual[6].dot_general)):
                scale_name = f"{source_name}/{prefix}_scale"
                history_name = f"{source_name}/{prefix}_history"
                expected[scale_name] = np.full(1, 0x3F800000, np.uint32)
                expected[history_name] = history
                observed[scale_name] = getattr(dg, prefix + "_scale")
                observed[history_name] = getattr(dg, prefix + "_amax_history")
        comparisons = {}
        for label, expected_words in expected.items():
            actual_words = raw_words(observed[label])
            valid_layout = actual_words.shape == expected_words.shape and actual_words.dtype == expected_words.dtype
            mismatches = int(np.count_nonzero(actual_words != expected_words)) if valid_layout else None
            comparisons[label] = {"bit_exact": valid_layout and mismatches == 0,
                                  "differing_words": mismatches, "words": int(expected_words.size)}
            arrays[name + "/" + label + "/actual"] = actual_words
            arrays[name + "/" + label + "/expected"] = expected_words
        records.append({"case": name, "all_outputs_bit_exact": all(v["bit_exact"] for v in comparisons.values()),
                        "comparisons": comparisons, "norm": float(optimizer["norm"])})
    # Check real out-of-domain cases, while explicitly admitting small finite encodings.
    rejected = []
    for label, bad_x, bad_w in (
        ("input-infinity", np.full((8, 32), 0x7F80, np.uint16), original_w),
        ("input-above-bound", np.full((8, 32), 0x4081, np.uint16), original_w),
        ("master-nan", original_x, np.full((16, 32), 0x7FC00000, np.uint32)),
        ("master-above-bound", original_x, np.full((16, 32), 0x3F000001, np.uint32)),
    ):
        try:
            validate_initial_words(bad_x, bad_w)
        except ValueError:
            rejected.append(label)
        else:
            raise AssertionError("Expected rejection: " + label)
    validate_initial_words(np.full((8, 32), 1, np.uint16), np.full((16, 32), 1, np.uint32))
    passed = all(record["all_outputs_bit_exact"] for record in records)
    report = {
        "passed": passed, "cases": records, "case_count": len(records),
        "all_groups_per_case": len(records[0]["comparisons"]),
        "total_words_compared": sum(v["words"] for record in records for v in record["comparisons"].values()),
        "domain_rejections": rejected, "smallest_positive_inputs_admitted": True,
        "scope": "empirical joint correspondence for the frozen bounded fresh-state component; not a cryptographic proof or universal native-binary refinement",
        "no_native_gradient_used_as_model_input": True,
        "profile_sha256": profile_identity, "runtime_check": runtime_check,
        "jax_version": jax.__version__, "environment": {k: os.environ.get(k) for k in ("JAX_PLATFORMS", "JAX_ENABLE_X64", "XLA_FLAGS")},
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob("*.py")},
        "elapsed_seconds": time.perf_counter() - started,
    }
    np.savez_compressed(out / "JOINT_WORDS.npz", **arrays)
    save_json(out / "RESULT.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "cases"}, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
