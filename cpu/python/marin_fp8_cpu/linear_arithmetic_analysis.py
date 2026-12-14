#!/usr/bin/env python3
"""Characterize the fresh-state compiled CPU layer's casts and three GEMMs.

This analysis does not generate a proof or establish refinement of JAXlib's
binary. It combines an explicit integer exact-sum lemma, independent format
decoding/rounding, exhaustive BF16-to-FP8 cast checks, FP32 cast boundary checks,
and bounded comparisons against the unchanged compiled reference.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

import equinox as eqx
import haliax as hax
from haliax._src.fp8 import quantize
import jax
import jax.numpy as jnp
import numpy as np

from compiled_reference import K, M, N, build_fixture, build_step


def save_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def bf16_bits_rne(raw: np.ndarray) -> np.ndarray:
    """Round finite FP32 encodings to BF16 without floating arithmetic."""
    raw = np.asarray(raw, np.uint32)
    return ((raw + np.uint32(0x7FFF) + ((raw >> 16) & 1)) >> 16).astype(np.uint16)


def bf16_value(raw: np.ndarray) -> np.ndarray:
    return (np.asarray(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)


def positive_fp8_table(kind: str) -> np.ndarray:
    exponent_bits, fraction_bits, bias = (4, 3, 7) if kind == "e4m3fn" else (5, 2, 15)
    limit = 127 if kind == "e4m3fn" else 124
    values = []
    for code in range(limit):
        exponent, fraction = code >> fraction_bits, code & ((1 << fraction_bits) - 1)
        if exponent == 0:
            value = fraction * 2.0 ** (1 - bias - fraction_bits)
        else:
            value = (1 + fraction / (1 << fraction_bits)) * 2.0 ** (exponent - bias)
        values.append(value)
    return np.asarray(values, np.float64)


def independent_fp8(value: np.ndarray, kind: str) -> tuple[np.ndarray, np.ndarray]:
    """Finite saturated nearest-even conversion using a separate codebook."""
    value = np.asarray(value, np.float32)
    if not np.all(np.isfinite(value)):
        raise ValueError("Independent FP8 conversion accepts finite values only")
    table = positive_fp8_table(kind)
    magnitude = np.minimum(np.abs(value.astype(np.float64)), table[-1])
    upper = np.searchsorted(table, magnitude, side="left").clip(0, len(table) - 1)
    lower = np.maximum(upper - 1, 0)
    low_distance, high_distance = magnitude - table[lower], table[upper] - magnitude
    select_upper = (high_distance < low_distance) | ((high_distance == low_distance) & ((upper & 1) == 0))
    code = np.where(select_upper, upper, lower).astype(np.uint8)
    negative = np.signbit(value)
    encoded = code | (negative.astype(np.uint8) << 7)
    rounded = table[code].astype(np.float32)
    rounded = np.where(negative, -rounded, rounded)
    return encoded, rounded


def bf16_array(raw: np.ndarray) -> jax.Array:
    return jax.lax.bitcast_convert_type(jnp.asarray(raw, jnp.uint16), jnp.bfloat16)


def raw_words(value: jax.Array) -> np.ndarray:
    arr = np.asarray(jax.device_get(value))
    return arr.view({1: np.uint8, 2: np.uint16, 4: np.uint32}[arr.dtype.itemsize])


def cast_checks(out: Path) -> dict:
    codes = np.arange(1 << 16, dtype=np.uint16)
    finite = ((codes >> 7) & 0xFF) != 0xFF
    values = bf16_value(codes[finite])
    source = bf16_array(codes[finite])
    result = {"bf16_finite_encodings": int(finite.sum()), "fp8": {}}
    arrays = {"bf16_input_words": codes[finite]}
    for kind, dtype in (("e4m3fn", jnp.float8_e4m3fn), ("e5m2", jnp.float8_e5m2)):
        fn = jax.jit(lambda x: quantize(x, dtype, jnp.ones(1, jnp.bfloat16), jnp.bfloat16))
        actual = raw_words(fn(source))
        expected, _ = independent_fp8(values, kind)
        mismatch = actual != expected
        result["fp8"][kind] = {
            "mismatches": int(mismatch.sum()),
            "tested": int(actual.size),
            "first_mismatch_input_words": codes[finite][mismatch][:32].astype(int).tolist(),
        }
        arrays[kind + "_actual_codes"] = actual
        arrays[kind + "_expected_codes"] = expected

    # Every positive finite BF16 rounding midpoint and its two FP32 neighbors,
    # with both signs, plus endpoints/small-finite regression values.
    lower = np.arange(0x7F80, dtype=np.uint32) << 16
    middle = lower + np.uint32(0x8000)
    positive = np.concatenate((middle - 1, middle, middle + 1,
                               np.asarray([0, 1, 2, 0x007FFFFF, 0x00800000, 0x00800001,
                                           0x33800000, 0x37000000, 0x3F000000, 0x7F7FFFFF], np.uint32)))
    inputs = np.unique(np.concatenate((positive, positive | np.uint32(0x80000000))))
    inputs = inputs[((inputs >> 23) & 0xFF) != 0xFF]
    expected = bf16_bits_rne(inputs)
    fn = jax.jit(lambda bits: jax.lax.bitcast_convert_type(bits, jnp.float32).astype(jnp.bfloat16))
    actual = raw_words(fn(jnp.asarray(inputs, jnp.uint32)))
    magnitude = inputs & np.uint32(0x7FFFFFFF)
    admitted = magnitude <= np.uint32(0x3F000000)
    subnormal = (magnitude > 0) & (magnitude < 0x00800000)
    mismatch = actual != expected
    result["fp32_to_bf16_boundary_checks"] = {
        "tested": int(inputs.size),
        "all_finite_rne_mismatches": int(mismatch.sum()),
        "admitted_master_domain_tested": int(admitted.sum()),
        "admitted_master_domain_rne_mismatches": int((mismatch & admitted).sum()),
        "subnormal_fp32_inputs_tested": int(subnormal.sum()),
        "subnormal_fp32_rne_mismatches": int((mismatch & subnormal).sum()),
        "first_mismatches": [
            {"fp32_bits": f"0x{int(inputs[i]):08x}", "actual_bf16": f"0x{int(actual[i]):04x}",
             "rne_bf16": f"0x{int(expected[i]):04x}"}
            for i in np.flatnonzero(mismatch)[:64]
        ],
        "scope": "All finite BF16 rounding boundaries and adjacent FP32 words; not exhaustive over all FP32 encodings",
    }
    arrays.update(fp32_input_words=inputs, bf16_cast_actual=actual, bf16_cast_expected_rne=expected)
    np.savez_compressed(out / "casts.npz", **arrays)
    return result


def exact_dot_oracle(x_words: np.ndarray, master_words: np.ndarray, dy: np.ndarray) -> dict:
    w_bf16_words = bf16_bits_rne(master_words)
    x_code, qx = independent_fp8(bf16_value(x_words), "e4m3fn")
    w_code, qw = independent_fp8(bf16_value(w_bf16_words), "e4m3fn")
    dy_code, qdy = independent_fp8(dy, "e5m2")
    x_integer = np.rint(qx.astype(np.float64) * 512).astype(np.int64)
    w_integer = np.rint(qw.astype(np.float64) * 512).astype(np.int64)
    dy_integer = np.rint(qdy.astype(np.float64) * 64).astype(np.int64)
    if not np.array_equal(x_integer.astype(np.float64) / 512, qx.astype(np.float64)):
        raise AssertionError("X not on the proved dyadic grid")
    if not np.array_equal(w_integer.astype(np.float64) / 512, qw.astype(np.float64)):
        raise AssertionError("W not on the proved dyadic grid")
    if not np.array_equal(dy_integer.astype(np.float64) / 64, qdy.astype(np.float64)):
        raise AssertionError("Fixed cotangent not on the proved dyadic grid")
    sums = {
        "output": (x_integer @ w_integer.T, 18),
        "input_gradient": (dy_integer @ w_integer, 15),
        "weight_gradient": (dy_integer.T @ x_integer, 15),
    }
    result = {"input_codes": x_code, "weight_codes": w_code, "dy_codes": dy_code,
              "weight_bf16_words": w_bf16_words}
    for name, (integer_sum, fractional_bits) in sums.items():
        fp32 = np.ldexp(integer_sum.astype(np.float64), -fractional_bits).astype(np.float32)
        bf16 = bf16_bits_rne(fp32.view(np.uint32))
        result[name] = bf16.astype(np.uint32) << 16 if name == "weight_gradient" else bf16
        result[name + "_integer_sums"] = integer_sum
    return result


def fixtures(original_x: np.ndarray, original_w: np.ndarray):
    yield "original", original_x, original_w
    rng = np.random.default_rng(20261112)
    for index in range(24):
        x = rng.uniform(-4, 4, (M, K)).astype(np.float32)
        w = rng.uniform(-0.5, 0.5, (N, K)).astype(np.float32)
        yield f"random-{index:02d}", bf16_bits_rne(x.view(np.uint32)), w.view(np.uint32)
    for x_value, w_value in ((4.0, 0.5), (-4.0, 0.5), (4.0, -0.5), (-4.0, -0.5)):
        x = np.full((M, K), x_value, np.float32)
        w = np.full((N, K), w_value, np.float32)
        yield f"boundary-{x_value}-{w_value}", bf16_bits_rne(x.view(np.uint32)), w.view(np.uint32)
    x_words = np.resize(np.asarray([0, 0x8000, 1, 0x8001, 0x0080, 0x8080,
                                   0x3A7F, 0x3A80, 0x3A81, 0xBA7F, 0xBA80, 0xBA81], np.uint16), (M, K))
    w_words = np.resize(np.asarray([0, 0x80000000, 1, 0x80000001, 0x007FFFFF, 0x807FFFFF,
                                   0x00800000, 0x80800000, 0x37000000, 0xB7000000,
                                   0x3EFFFFFF, 0xBEFFFFFF, 0x3F000000, 0xBF000000], np.uint32), (N, K))
    yield "small-finite-and-signed-zero", x_words, w_words
    for tiny in (1, 0x00010000, 0x00400000, 0x007FFFFF, 0x00800000, 0x2B800000, 0x37000000):
        for sign in (0, 0x80000000):
            bits = tiny | sign
            yield f"all-tiny-master-{bits:08x}", original_x, np.full((N, K), bits, np.uint32)
    for tiny in (1, 0x80, 0x3A7F, 0x3A80, 0x3A81):
        for sign in (0, 0x8000):
            bits = tiny | sign
            yield f"all-tiny-input-{bits:04x}", np.full((M, K), bits, np.uint16), original_w
    for label, sign in (("positive-zero", 0), ("negative-zero", 0x8000)):
        yield label, np.full((M, K), sign, np.uint16), np.full((N, K), sign << 16, np.uint32)
    x = np.resize(np.asarray([4.0, -4.0], np.float32), (M, K))
    w = np.full((N, K), 0.5, np.float32)
    yield "exact-cancellation", bf16_bits_rne(x.view(np.uint32)), w.view(np.uint32)


def layer_checks(out: Path) -> dict:
    model, x, state, dy = build_fixture()
    compiled = eqx.filter_jit(build_step(dy))
    original_x, original_w = raw_words(x.array), raw_words(model.weight.array)
    dy_host = np.asarray(dy).astype(np.float32)
    checks, arrays = [], {}
    for name, x_words, w_words in fixtures(original_x, original_w):
        inputs = hax.named(bf16_array(x_words), x.axes)
        weights = jax.lax.bitcast_convert_type(jnp.asarray(w_words, jnp.uint32), jnp.float32)
        layer = dataclasses.replace(model, weight=hax.named(weights, model.weight.axes))
        actual = jax.block_until_ready(compiled(layer, inputs, state))
        expected = exact_dot_oracle(x_words, w_words, dy_host)
        record = {"case": name, "mismatches": {}}
        for label, value in (("output", actual[1]), ("input_gradient", actual[2]), ("weight_gradient", actual[3])):
            words = raw_words(value)
            difference = words != expected[label]
            record["mismatches"][label] = int(difference.sum())
            arrays[name + "/" + label + "_actual"] = words
            arrays[name + "/" + label + "_expected"] = expected[label]
            arrays[name + "/" + label + "_integer_sums"] = expected[label + "_integer_sums"]
        record["state_mismatches"] = {}
        maxima = {
            "input": np.max(np.abs(bf16_value(x_words))),
            "kernel": np.max(np.abs(bf16_value(expected["weight_bf16_words"]))),
            "output_grad": np.max(np.abs(dy_host)),
        }
        for prefix, maximum in maxima.items():
            actual_scale = raw_words(getattr(actual[4].dot_general, prefix + "_scale"))
            history = raw_words(getattr(actual[4].dot_general, prefix + "_amax_history"))
            expected_history = np.zeros(1024, np.uint32)
            magnitude_word = int(np.asarray(maximum, np.float32).view(np.uint32))
            # The cast itself is RNE, but the compiled CPU amax arithmetic
            # flushes BF16-subnormal magnitudes (also FP32 subnormals) to zero.
            # The separate exhaustive subnormal-history checks below establish
            # this observed distinction for every BF16 subnormal encoding.
            expected_history[0] = magnitude_word if magnitude_word >= 0x00800000 else 0
            record["state_mismatches"][prefix + "_scale"] = int(np.count_nonzero(actual_scale != 0x3F800000))
            record["state_mismatches"][prefix + "_history"] = int(np.count_nonzero(history != expected_history))
        record["passed"] = not any(record["mismatches"].values()) and not any(record["state_mismatches"].values())
        checks.append(record)
        arrays[name + "/input_bf16_words"] = x_words
        arrays[name + "/master_fp32_words"] = w_words
    np.savez_compressed(out / "layer-cases.npz", **arrays)
    return {"cases": checks, "passed": all(case["passed"] for case in checks)}


def history_subnormal_checks(out: Path) -> dict:
    """Check every BF16 subnormal code through the unchanged full step."""
    model, original_x, state, dy = build_fixture()
    compiled = eqx.filter_jit(build_step(dy))
    records = []
    # Include both signed zeros and the first two normal BF16 values, so this
    # does not merely check that tiny magnitudes happen to disappear.
    for code in list(range(0x82)) + [v | 0x8000 for v in range(0x82)]:
        magnitude = (code & 0x7FFF) << 16
        expected = magnitude if magnitude >= 0x00800000 else 0
        for location in ("input", "kernel"):
            if location == "input":
                x = hax.named(bf16_array(np.full((M, K), code, np.uint16)), original_x.axes)
                layer = model
            else:
                words = np.full((N, K), code << 16, np.uint32)
                weights = jax.lax.bitcast_convert_type(jnp.asarray(words, jnp.uint32), jnp.float32)
                layer = dataclasses.replace(model, weight=hax.named(weights, model.weight.axes))
                x = original_x
            result = jax.block_until_ready(compiled(layer, x, state))
            history = raw_words(getattr(result[4].dot_general, location + "_amax_history"))
            records.append({"location": location, "bf16_input_bits": f"0x{code:04x}",
                            "actual_amax_fp32_bits": f"0x{int(history[0]):08x}",
                            "expected_amax_fp32_bits": f"0x{expected:08x}",
                            "passed": int(history[0]) == expected and not np.any(history[1:])})
    result = {"tested": len(records), "mismatches": [record for record in records if not record["passed"]],
              "rule": "RNE casts preserve the BF16 encoding. Compiled amax arithmetic flushes BF16-subnormal magnitudes to positive zero; magnitudes at or above BF16/FP32 minimum normal are retained.",
              "cases": records}
    save_json(out / "SUBNORMAL_HISTORY_CHECKS.json", result)
    return {"tested": result["tested"], "mismatches": result["mismatches"], "rule": result["rule"]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    report = {
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "backend": jax.default_backend(),
        "environment": {key: os.environ.get(key) for key in ("JAX_PLATFORMS", "JAX_ENABLE_X64", "XLA_FLAGS")},
        "cryptographic_proof_generated": False,
        "native_binary_refinement_established": False,
        "declared_domain": {
            "input": "all finite BF16 raw words with absolute value <=4, including signed zeros and subnormals",
            "master": "all finite FP32 raw words with absolute value <=0.5, including signed zeros and subnormals",
            "cotangent": "the existing fixed BF16 incoming-gradient tensor",
            "initial_state": "zero moments, counter0, unit scales, zero 1024-entry histories",
        },
        "exact_sum_lemma": {
            "forward": {"operand_grids": ["2^-9", "2^-9"], "product_grid": "2^-18", "terms": K,
                        "max_abs_partial_sum": 64, "max_abs_scaled_integer": 1 << 24},
            "dgrad": {"operand_grids": ["2^-6", "2^-9"], "product_grid": "2^-15", "terms": N,
                      "max_abs_partial_sum": 2, "max_abs_scaled_integer": 1 << 16},
            "wgrad": {"operand_grids": ["2^-6", "2^-9"], "product_grid": "2^-15", "terms": M,
                      "max_abs_partial_sum": 8, "max_abs_scaled_integer": 1 << 18},
            "argument": "Every integer of magnitude <=2^24 is exactly representable in FP32; multiplying by the stated powers of two remains normal and exact. Thus every product and partial sum in each admitted dot is exact under any addition order, PROVIDED the compiled CPU dot uses FP32 arithmetic. The final BF16 cast still requires its exact rounding rule. Zero-sign behavior is checked separately.",
            "not_covered": "Scalar synthetic loss reduction, clipping norm, Adam arithmetic, nonunit scaling, or any wider input domain",
        },
    }
    try:
        if jax.default_backend() != "cpu":
            raise RuntimeError("CPU execution required")
        report["casts"] = cast_checks(args.output)
        save_json(args.output / "CAST_CHECKS.json", report["casts"])
        report["linear"] = layer_checks(args.output)
        save_json(args.output / "LAYER_CHECKS.json", report["linear"])
        report["subnormal_histories"] = history_subnormal_checks(args.output)
        report["passed"] = report["linear"]["passed"] and all(
            item["mismatches"] == 0 for item in report["casts"]["fp8"].values()
        ) and not report["subnormal_histories"]["mismatches"] and (
            report["casts"]["fp32_to_bf16_boundary_checks"]["admitted_master_domain_rne_mismatches"] == 0
        )
        report["scope_note"] = "Small finite master encodings remain admitted and unchanged at the raw master boundary. RNE casts and compiled amax flush-to-zero are distinct rules; subnormal values are not silently excluded. The exact-sum lemma is conditional on FP32 dot execution; samples and IR do not establish universal native-binary refinement."
    except Exception as exc:
        report["passed"] = False
        report["error"] = f"{type(exc).__name__}: {exc}"
        (args.output / "ERROR.txt").write_text(traceback.format_exc())
        traceback.print_exc()
    report["elapsed_seconds"] = time.perf_counter() - started
    save_json(args.output / "RESULT.json", report)
    print(json.dumps({"passed": report["passed"], "output": str(args.output), "elapsed_seconds": report["elapsed_seconds"]}))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
