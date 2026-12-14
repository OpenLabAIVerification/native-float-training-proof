"""Public exact-bit regressions through the actual compiled JAX callback route.

No training, private fixture, GPU execution or complete proof is involved.
Independent expected scalar/scale words use integer/rational arithmetic.
"""
from __future__ import annotations

import platform
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from . import backend, callback_fp as fp, reference, trace_capture as trace
from .tests_callback_oracle import CASES, QUANT_CASES, expected_case, flush, quant_expected


def words(value):
    return np.asarray(value, dtype=np.float32).view(np.uint32)


def values(value):
    return np.asarray(value, dtype=np.uint32).view(np.float32)


def callback(function, arguments, shape):
    compiled = jax.jit(lambda *args: jax.pure_callback(
        function, jax.ShapeDtypeStruct(shape, jnp.uint32), *args,
        vmap_method="sequential"))
    return np.asarray(jax.device_get(compiled(*arguments)), dtype=np.uint32)


@unittest.skipUnless(platform.system() == 'Darwin' and platform.machine() == 'arm64',
                     'current callback numerical profile requires Darwin ARM64')
class CallbackNumericsTests(unittest.TestCase):
    def test_actual_callback_scope_restores_entry_controls_and_status(self):
        def inspect_scope(unused):
            api = fp._api()
            before = api.capture()
            with fp.gradual_rne():
                inside = api.capture()
                self.assertEqual(int(fp.environment_snapshot()['fpcr'], 16), 0)
                # Use the native scalar call directly: NumPy may clear its
                # exception flags before returning from a ufunc.
                reference._fmaf(1.0, 2.0 ** -24, 1.0)
                exercised = api.capture()
                self.assertTrue(fp._Fenv.from_buffer_copy(exercised).fpsr & (1 << 4))
            after = api.capture()
            self.assertEqual(after, before)
            return np.concatenate([np.frombuffer(state, dtype=np.uint32)
                                   for state in (before, inside, exercised, after)])

        actual = callback(inspect_scope, (np.asarray([0], dtype=np.uint32),), (16,))
        np.testing.assert_array_equal(actual[:4], actual[12:])
        np.testing.assert_array_equal(actual[4:8], np.zeros(4, dtype=np.uint32))
        self.assertTrue(int(actual[8]) & (1 << 4))

    def test_scalar_rounding_and_explicit_flush_match_exact_oracle(self):
        inputs = np.asarray([case[2:] for case in CASES], dtype=np.uint32)
        expected = np.asarray([[expected_case(case), flush(expected_case(case))]
                               for case in CASES], dtype=np.uint32)

        @fp.callback_arithmetic
        def calculate(raw):
            self.assertFalse(fp.environment_snapshot()['fz_bit24'])
            result = []
            with np.errstate(all='ignore'):
                for case, operands in zip(CASES, values(raw)):
                    a, b, c = operands
                    operation = case[1]
                    if operation == 'mul':
                        rounded = np.float32(a * b)
                    elif operation == 'div':
                        rounded = np.float32(a / b)
                    elif operation == 'add':
                        rounded = np.float32(a + b)
                    elif operation == 'sqrt':
                        rounded = np.sqrt(a, dtype=np.float32)
                    else:
                        rounded = np.float32(reference._fmaf(float(a), float(b), float(c)))
                        self.assertEqual(int(words(reference.fma(a, b, c))),
                                         flush(expected_case(case)), case[0])
                    result.append([int(words(rounded)), int(words(backend.f32(rounded)))])
            return np.asarray(result, dtype=np.uint32)

        for repetition in range(3):
            actual = callback(calculate, (inputs,), expected.shape)
            np.testing.assert_array_equal(actual, expected, err_msg=f'repetition {repetition}')

    def test_production_quantization_raw_and_final_anchors(self):
        inputs = np.asarray([case[1] for case in QUANT_CASES], dtype=np.uint32)
        expected = []
        for _, raw in QUANT_CASES:
            oracle = quant_expected(raw)
            expected.append([int(oracle['amax'], 16), int(oracle['scale_rne32'], 16),
                             int(oracle['scale_floored'], 16), int(oracle['all_zero']),
                             int(oracle['scale'], 16),
                             *[int(word, 16) for word in oracle['normalized_rne32']]])
        expected = np.asarray(expected, dtype=np.uint32)

        # The production replay helper owns its scope; this outer callback is
        # deliberately not decorated, so it cannot hide a missing helper guard.
        def capture(raw):
            result = []
            for matrix in values(raw):
                captured = trace._HostValues()
                q = trace._host_quantize(captured, 'test', matrix.reshape(1, 4))
                fields = {name: value for name, value, _, _ in captured.values}
                result.append([int(words(fields['test.amax'][0])),
                               int(words(fields['test.scale-rne32'][0])),
                               int(words(fields['test.scale-floored'][0])),
                               int(fields['test.all-zero'][0]),
                               int(words(q['scales'].reshape(-1)[0])),
                               *words(fields['test.normalized-rne32']).reshape(-1).tolist()])
            return np.asarray(result, dtype=np.uint32)

        for _ in range(3):
            np.testing.assert_array_equal(callback(capture, (inputs,), expected.shape), expected)

    def test_quantizer_itself_preserves_nonzero_subnormal_source(self):
        raw = np.asarray([[0x00000001, 0x007fffff, 0x80000001, 0]], dtype=np.uint32)

        def quantize(source):
            q = backend.quantize(values(source))
            return np.concatenate((words(q['scales']).reshape(-1), q['codes'].reshape(-1)))

        # Minimum-normal scale; normalized largest subnormal rounds to E4 1.0.
        expected = np.asarray([0x00800000] * 4 + [0, 56, 128, 0], dtype=np.uint32)
        np.testing.assert_array_equal(callback(quantize, (raw,), expected.shape), expected)

    def test_production_fma_owns_scope_and_restores_callback_environment(self):
        raw = np.asarray([0x3f7fffff, 0x00800000, 0], dtype=np.uint32)

        def fma(source):
            api = fp._api()
            before = api.capture()
            a, b, c = values(source)
            answer = reference.fma(a, b, c)
            after = api.capture()
            self.assertEqual(after, before)
            return np.asarray([int(words(answer))], dtype=np.uint32)

        np.testing.assert_array_equal(callback(fma, (raw,), (1,)), [0x00800000])

    def test_optimizer_and_replay_match_in_both_clipping_branches(self):
        mask = np.asarray([False, True])
        cases = [
            (np.asarray([0.5, -1], dtype=np.float32), values([1, 0x3e800000])),
            (np.asarray([0.5, -1], dtype=np.float32), np.asarray([3, -4], dtype=np.float32)),
        ]
        for initial_count in (0, 1):
            for weights, gradients in cases:
                moments = np.zeros(2, dtype=np.float32)
                count = np.asarray(initial_count, dtype=np.int32)
                rate = np.asarray(.0006, dtype=np.float32)
                args = (weights, gradients, moments, moments, count, rate)
                expected = reference.adamw_host(*args, mask)
                expected_words = np.concatenate([words(x).reshape(-1) for x in expected])

                def production(*source):
                    actual = reference.adamw_host(*source, mask)
                    return np.concatenate([words(x).reshape(-1) for x in actual])

                def replay(*source):
                    actual, captured = trace._host_optimizer(source, mask)
                    fields = {name: value for name, value, _, _ in captured.values}
                    self.assertEqual(int(words(fields['clip.result'][0])),
                                     int(words(actual[-1][0])))
                    return np.concatenate([words(x).reshape(-1) for x in actual])

                np.testing.assert_array_equal(callback(production, args, expected_words.shape), expected_words)
                np.testing.assert_array_equal(callback(replay, args, expected_words.shape), expected_words)
                if initial_count == 0 and gradients[1] == np.float32(.25):
                    self.assertEqual(int(words(expected[-1][0])), 1)

    def test_rejection_restores_environment_before_exception_escapes(self):
        raw = np.asarray([0x7f800000], dtype=np.uint32)

        def rejection(source):
            api = fp._api()
            before = api.capture()
            with self.assertRaises(ValueError):
                backend.quantize(values(source).reshape(1, 1))
            self.assertEqual(api.capture(), before)
            return np.asarray([1], dtype=np.uint32)

        np.testing.assert_array_equal(callback(rejection, (raw,), (1,)), [1])


if __name__ == '__main__':
    unittest.main()
