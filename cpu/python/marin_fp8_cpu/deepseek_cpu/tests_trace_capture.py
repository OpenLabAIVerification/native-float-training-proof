"""Synthetic/adversarial trace checks; no complete model or proof run."""
import json
import os
import subprocess
import sys
import unittest

import equinox as eqx
import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np

from . import trace_capture as trace
from . import reference
from .backend import OzakiServer


def _words(values):
    return np.asarray(values, dtype=np.float32).view(np.uint32)


class TraceCodecTests(unittest.TestCase):
    def test_raw_f32_signed_zeros_subnormals_and_nonfinite_payloads(self):
        words = np.asarray([0, 0x80000000, 1, 0x80000001, 0x00800000,
                            0x7f800000, 0xff800000, 0x7fc12345, 0xffa34567], dtype=np.uint32)
        np.testing.assert_array_equal(trace._pack(words.view(np.float32)), words)
        np.testing.assert_array_equal(trace._pack(words.view(np.int32)), words)
        np.testing.assert_array_equal(trace._pack(words), words)
        np.testing.assert_array_equal(trace._pack(np.asarray([False, True])), [0, 1])
        np.testing.assert_array_equal(trace._pack(np.asarray([0, 128, 255], dtype=np.uint8)), [0, 128, 255])

    def test_every_bf16_storage_code_is_preserved_without_numeric_conversion(self):
        physical = np.arange(65536, dtype=np.uint16)
        expected = physical.astype(np.uint32) << np.uint32(16)
        np.testing.assert_array_equal(trace._pack(physical.view(ml_dtypes.bfloat16)), expected)
        np.testing.assert_array_equal(trace._pack(expected.view(np.float32), "bf16"), expected)
        with self.assertRaises(trace.TraceError):
            trace._pack(np.asarray([1.0001], dtype=np.float32), "bf16")


class TracePlanTests(unittest.TestCase):
    def test_zero_mixed_nonzero_values_keep_the_exact_same_layout(self):
        @jax.jit
        def nested(x):
            def body(carry, value):
                total = carry + value
                return total, total.astype(jnp.bfloat16)
            return jax.lax.scan(body, jnp.zeros(4, dtype=jnp.float32), x)

        def fn(x):
            carry, ys = nested(x)
            chosen = jax.lax.cond(jnp.any(x != 0), lambda y: y * 2, lambda y: -y, carry)
            return chosen, ys

        cases = [np.zeros((2, 4), dtype=np.float32),
                 np.asarray([[-0., 1., -2., 0.25], [0., -0., .5, 2.]], dtype=np.float32),
                 np.ones((2, 4), dtype=np.float32)]
        plan = trace.TracePlan.build(fn, jnp.asarray(cases[0]))
        expected_layout = plan.layout
        for values in cases:
            x = jnp.asarray(values)
            baseline = jax.block_until_ready(eqx.filter_jit(fn)(x))
            result = plan.capture((x,), baseline)
            self.assertEqual(result.layout, expected_layout)
            self.assertEqual(len(result.words), plan.word_count)
            self.assertTrue(result.provenance["baseline_endpoint_bit_equal"])
            self.assertFalse(result.provenance["original_native_internal_trace"])
        mixed = trace.TracePlan.build(fn, jnp.asarray(cases[1]))
        self.assertEqual(mixed.layout, expected_layout)
        zero = plan.capture((jnp.asarray(cases[0]),), eqx.filter_jit(fn)(jnp.asarray(cases[0])))
        self.assertIn(0, zero.words)
        exposed = plan.layout
        exposed["entries"][0]["offset"] = 123
        self.assertEqual(plan.layout, expected_layout)
        offset = 0
        for entry in expected_layout["entries"]:
            self.assertEqual(entry["offset"], offset)
            self.assertEqual(entry["count"], int(np.prod(entry["shape"], dtype=np.int64)))
            self.assertTrue(all(entry[key] for key in ("semantic_id", "primitive", "scope", "phase", "role")))
            offset += entry["count"]
        self.assertEqual(offset, plan.word_count)

    def test_changed_static_arguments_are_refused_even_for_zero_endpoints(self):
        def fn(x, scale):
            return x * scale
        x = jnp.zeros(4, dtype=jnp.float32)
        plan = trace.TracePlan.build(fn, x, 2)
        with self.assertRaises(trace.TraceError):
            plan.capture((x, 3), fn(x, 3))

    def test_endpoint_mismatch_refuses_instead_of_replacing_outputs(self):
        def fn(x):
            return x * jnp.float32(2)
        x = jnp.asarray([1., -0.], dtype=jnp.float32)
        plan = trace.TracePlan.build(fn, x)
        with self.assertRaisesRegex(trace.TraceError, "endpoint raw bits differ"):
            plan.capture((x,), fn(x) + jnp.float32(1))
        with self.assertRaises(trace.TraceError):
            plan.capture((x.astype(jnp.bfloat16),), fn(x))

    def test_private_closed_constant_contents_are_not_public_plan_fingerprints(self):
        def factory(value):
            def fn(x):
                return x + value
            return fn
        x = jnp.ones(2, dtype=jnp.float32)
        first = factory(jnp.asarray([1., 2.], dtype=jnp.float32))
        second = factory(jnp.asarray([-9., 8.], dtype=jnp.float32))
        a, b = trace.TracePlan.build(first, x), trace.TracePlan.build(second, x)
        self.assertEqual(a.layout, b.layout)
        ca, cb = a.capture((x,), first(x)), b.capture((x,), second(x))
        self.assertNotEqual(ca.words, cb.words)
        self.assertFalse(ca.provenance["cryptographic_proof_generated"])

    def test_public_layout_is_stable_across_fresh_processes(self):
        script = '''import json,jax,jax.numpy as jnp
from marin_fp8_cpu.deepseek_cpu.trace_capture import TracePlan
def fn(x):
 return x.astype(jnp.bfloat16),x+x
p=TracePlan.build(fn,jnp.zeros(4,jnp.float32))
print(json.dumps(p.layout,sort_keys=True))
'''
        result = []
        for _ in range(2):
            completed = subprocess.run([sys.executable, "-c", script], env=dict(os.environ),
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True, timeout=60)
            result.append(json.loads(completed.stdout))
        self.assertEqual(result[0], result[1])

    def test_word_cap_and_unknown_storage_formats_refuse_before_execution(self):
        with self.assertRaisesRegex(trace.TraceError, "census"):
            trace.TracePlan.build(lambda x: x, jnp.zeros(trace.MAX_WORDS + 1, dtype=jnp.float32))
        with self.assertRaisesRegex(trace.TraceError, "unsupported trace dtype"):
            trace.TracePlan.build(lambda x: x, jnp.zeros(4, dtype=jnp.float16))

    def test_host_zero_groups_and_two_bias_slots_have_fixed_census(self):
        x, w = np.zeros((2, 3), dtype=np.float32), np.zeros((2, 3), dtype=np.float32)
        x[0, 0] = np.float32(-0.)
        _, zero = trace._host_forward((x, w), None, True)
        _, mixed = trace._host_forward((np.ones_like(x), np.ones_like(w)), None, True)
        schema = lambda capture: [(n, a.shape, d, p) for n, a, d, p in capture.values]
        self.assertEqual(schema(zero), schema(mixed))
        by_name = {n: (a, d) for n, a, d, _ in zero.values}
        np.testing.assert_array_equal(by_name["input-quant.scale"][0], np.ones_like(x))
        np.testing.assert_array_equal(by_name["weight-quant.scale"][0], np.ones_like(w))
        self.assertEqual(int(by_name["input-quant.codes"][0][0, 0]), 128)
        zeros = np.zeros(4, dtype=np.float32)
        first_values = (zeros, zeros, zeros, zeros, np.int32(0), np.float32(.0006))
        second_values = (zeros, zeros, zeros, zeros, np.int32(1), np.float32(.0006))
        _, first = trace._host_optimizer(first_values, np.zeros(4, dtype=np.bool_))
        _, second = trace._host_optimizer(second_values, np.zeros(4, dtype=np.bool_))
        self.assertEqual(schema(first), schema(second))
        names_a, names_b = dict((n, a) for n, a, _, _ in first.values), dict((n, a) for n, a, _, _ in second.values)
        np.testing.assert_array_equal(names_a["bias.active"], [True, False])
        np.testing.assert_array_equal(names_b["bias.active"], [True, True])
        self.assertEqual(names_a["bias.powers"].shape, (2, 2))


class ActualCallbackTests(unittest.TestCase):
    def test_tiny_real_projection_callback_replay_and_primary_selector_roles(self):
        binary = os.environ.get("DEEPSEEK_OZAKI_SERVER")
        if not binary:
            self.skipTest("set DEEPSEEK_OZAKI_SERVER for actual CPU callback checks")
        server = OzakiServer(binary)
        try:
            operation = reference.linear_function(server, jnp.bfloat16, jnp.float32, 2, 3, 2, tag=0)
            def fn(x, w, d):
                y, backward = jax.vjp(operation, x, w)
                dx, dw = backward(d)
                return y, dx, dw
            x = jnp.asarray([[.1, -.2, .3], [.4, -.5, .6]], dtype=jnp.bfloat16)
            w = jnp.asarray([[.7, .8, -.9], [-.1, .2, .3]], dtype=jnp.float32)
            d = jnp.asarray([[.01, -.03], [.07, .09]], dtype=jnp.bfloat16)
            plan = trace.TracePlan.build(fn, x, w, d, server=server)
            baseline = jax.block_until_ready(eqx.filter_jit(fn)(x, w, d))
            capture = plan.capture((x, w, d), baseline)
            roles = {entry["role"]: entry for entry in plan.layout["entries"]}
            expected = {"compute-weight-bf16": ("bf16", [2, 3]),
                        "lhs-e4-expanded": ("f32", [2, 3]),
                        "rhs-e4-expanded": ("f32", [2, 3]),
                        "raw-dot-rne32": ("f32", [2, 2]),
                        "exact-dot-i64-low-high": ("u32", [2, 2, 2])}
            for suffix, (dtype, shape) in expected.items():
                entry = roles["projection-0.forward." + suffix]
                self.assertEqual((entry["dtype"], entry["shape"]), (dtype, shape))
            self.assertEqual(capture.provenance["auxiliary_ozaki_calls"], 6)
            self.assertEqual(len(capture.words), plan.word_count)
        finally:
            server.close()


if __name__ == "__main__":
    unittest.main()
