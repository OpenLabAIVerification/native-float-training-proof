"""Small named-layer/VJP and optimizer-order regressions, not training proofs.

The numerical oracle uses the standard ml_dtypes E4 cast, scalar integer
contractions and separately rounded scale products. It does not call the
backend's quantizer/GEMM/backward implementation. No private captures are read.
"""

from __future__ import annotations

import os
import unittest

import equinox as eqx
import haliax as hax
from haliax.nn import Linear
import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np

from .backend import OzakiServer, bf16, f32
from .reference import (
    DeepSeekDot, DeepSeekLinear, adamw_host, build_model, compute_model,
    parameter_layout,
)


def _words(value):
    return np.asarray(value, dtype=np.float32).view(np.uint32)


def _values(words):
    return np.asarray(words, dtype=np.uint32).view(np.float32)


def _oracle_ftz(value):
    raw = _words(value).copy()
    return np.where((raw & 0x7f800000) == 0, raw & 0x80000000, raw).astype(np.uint32).view(np.float32)


def _oracle_bf16(value):
    # High/low-word tie handling is independent of the backend's add-and-mask.
    raw = _words(value)
    high, low = raw >> 16, raw & 0xffff
    increment = (low > 0x8000) | ((low == 0x8000) & ((high & 1) != 0))
    return _oracle_ftz(((high + increment.astype(np.uint32)) << 16).view(np.float32))


def _oracle_quantize(value, weights=False):
    raw = np.asarray(value, dtype=np.float32)
    decoded = np.empty_like(raw)
    scales = np.empty_like(raw)
    row_width = 128 if weights else 1
    for row in range(0, raw.shape[0], row_width):
        for column in range(0, raw.shape[1], 128):
            block = (slice(row, row + row_width), slice(column, column + 128))
            maximum = np.max(np.abs(raw[block]))
            scale = (np.float32(1) if maximum == 0 else
                     np.maximum(_oracle_ftz(np.float32(maximum / np.float32(448))), np.float32(2 ** -126)))
            normalized = np.clip(_oracle_ftz(raw[block] / scale), -448, 448)
            # Standard format conversion provides an independent codebook/RNE
            # oracle instead of reusing backend.encode_e4 or code_units.
            decoded[block] = normalized.astype(ml_dtypes.float8_e4m3fn).astype(np.float32)
            scales[block] = scale
    return decoded, scales


def _oracle_gemm(left, right):
    """Rows of right are output channels; scalar exact contraction then scales."""
    a, sa = left
    b, sb = right
    result = np.empty((a.shape[0], b.shape[0]), dtype=np.float32)
    for row in range(a.shape[0]):
        for column in range(b.shape[0]):
            accumulator = np.float32(0)
            for start in range(0, a.shape[1], 128):
                stop = min(start + 128, a.shape[1])
                exact = sum(int(a[row, index] * np.float32(512))
                            * int(b[column, index] * np.float32(512))
                            for index in range(start, stop))
                # E4 integer magnitudes <=229376 and K<=128 give |S|<2^43.
                # Thus binary64 represents S and S*2^-18 exactly; the final
                # binary32 conversion is the only rounding at this boundary.
                assert abs(exact) < (1 << 43)
                raw = np.float32(np.float64(exact) / np.float64(1 << 18))
                partial = _oracle_ftz(_oracle_ftz(raw * sa[row, start]) * sb[column, start])
                accumulator = _oracle_ftz(np.float32(accumulator + partial))
            result[row, column] = accumulator
    return result


def _oracle_three_products(x, w, dy):
    qx = _oracle_quantize(_oracle_bf16(x))
    qw = _oracle_quantize(_oracle_bf16(w), weights=True)
    y = _oracle_bf16(_oracle_gemm(qx, qw))
    incoming = _oracle_bf16(dy)
    dx = _oracle_bf16(_oracle_gemm(_oracle_quantize(incoming), (qw[0].T, qw[1].T)))
    saved_x = _oracle_ftz(qx[0] * qx[1])
    dw = _oracle_gemm(_oracle_quantize(incoming.T), _oracle_quantize(saved_x.T))
    return y, dx, dw


class ProfileBoundaryTests(unittest.TestCase):
    def test_raw_sources_round_before_bf16_output_ftz(self):
        source = _values([0x00000001, 0x80000001, 0x007fffff, 0x807fffff,
                          0x00010000, 0x80010000, 0x00800000, 0x80800000,
                          0x007f7fff, 0x007f8000, 0x3f808000, 0x3f818000])
        expected_f32 = [0, 0x80000000, 0, 0x80000000, 0, 0x80000000,
                        0x00800000, 0x80800000, 0, 0, 0x3f808000, 0x3f818000]
        expected_bf16 = [0, 0x80000000, 0x00800000, 0x80800000, 0, 0x80000000,
                         0x00800000, 0x80800000, 0, 0x00800000, 0x3f800000, 0x3f820000]
        np.testing.assert_array_equal(_words(f32(source)), expected_f32)
        np.testing.assert_array_equal(_words(bf16(source)), expected_bf16)

    def test_fp32_moments_preserve_low_bits_for_storage_and_direction(self):
        weights = _values([0x3f800000, 0xc0000000])
        gradients = _values([0x3e000000, 0xbe800000])  # 1/8 and -1/4; no clipping.
        zero = np.zeros(2, dtype=np.float32)
        updated, m, v, updates, norm, clipped = adamw_host(
            weights, gradients, zero, zero, 0, np.float32(.0006), np.asarray([False, False]))
        self.assertEqual(m.dtype, np.dtype(np.float32))
        self.assertEqual(v.dtype, np.dtype(np.float32))
        self.assertTrue(np.all(_words(m) & 0xffff))
        self.assertTrue(np.all(_words(v) & 0xffff))
        self.assertLess(float(norm), 1)
        np.testing.assert_array_equal(_words(clipped), _words(gradients))
        # Golden words derived with exact rational RNE32 operations and integer
        # square-root midpoint comparisons, independently of NumPy/fmaf:
        # beta1=3f666666, beta2=3f733333, 1-beta1=3dccccd0,
        # 1-beta2=3d4cccd0. Moments retain the complete RNE32 words;
        # there is no BF16 narrowing in this FP32-moment profile.
        np.testing.assert_array_equal(_words(m), [0x3c4cccd0, 0xbcccccd0])
        np.testing.assert_array_equal(_words(v), [0x3a4cccd0, 0x3b4cccd0])
        np.testing.assert_array_equal(_words(updates), [0xba1d4951, 0x3a1d4952])
        np.testing.assert_array_equal(_words(updated), [0x3f7fd8ae, 0xbfffec57])
        # Wrong for this profile: BF16-rounded moments before bias correction
        # produce direction words 3f800ffd/bf800ffe instead of 3f7ffffe/bf800000.
        # The following old BF16-profile results are a negative control here;
        # the original tests/evidence remain separately archived as BF16 v1.
        bf16_updates = np.asarray([0xba1d5cf7, 0x3a1d5cf9], dtype=np.uint32)
        bf16_masters = np.asarray([0x3f7fd8a9, 0xbfffec54], dtype=np.uint32)
        self.assertTrue(np.all(_words(updates) != bf16_updates))
        self.assertTrue(np.all(_words(updated) != bf16_masters))


class NamedProjectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        binary = os.environ.get("DEEPSEEK_OZAKI_SERVER")
        if not binary:
            raise unittest.SkipTest("set DEEPSEEK_OZAKI_SERVER to test actual CPU Ozaki callbacks")
        if jax.default_backend() != "cpu" or jax.config.jax_enable_x64:
            raise RuntimeError("these regressions require the registered CPU/x64-disabled profile")
        cls.server = OzakiServer(binary)

    @classmethod
    def tearDownClass(cls):
        cls.server.close()

    def test_named_linear_custom_vjp_preserves_output_and_master_gradient_types(self):
        Batch, In, Out = hax.Axis("batch", 2), hax.Axis("input", 3), hax.Axis("output", 2)
        x = np.asarray([[.15, -.22, .31], [.4, -.55, .61]], dtype=np.float32)
        w = np.asarray([[.7, .8, -.9], [-.1, .2, .3]], dtype=np.float32)
        dy = np.asarray([[.01, -.03], [.07, .09]], dtype=np.float32)

        def apply(input_value, master_weight):
            layer = DeepSeekLinear(weight=hax.named(master_weight, (Out, In)), bias=None,
                                   In=In, Out=Out, dot_general=DeepSeekDot(self.server))
            return layer(hax.named(input_value, (Batch, In))).array

        @eqx.filter_jit
        def differentiated(input_value, master_weight, cotangent):
            value, pullback = jax.vjp(apply, input_value, master_weight)
            dx, dw = pullback(cotangent)
            return value, dx, dw

        calls = self.server.calls
        y, dx, dw = jax.block_until_ready(differentiated(
            jnp.asarray(x, dtype=jnp.bfloat16), jnp.asarray(w, dtype=jnp.float32),
            jnp.asarray(dy, dtype=jnp.bfloat16)))
        self.assertEqual(y.dtype, jnp.bfloat16)
        self.assertEqual(dx.dtype, jnp.bfloat16)
        self.assertEqual(dw.dtype, jnp.float32)
        self.assertTrue(np.any(_words(dw) & 0xffff))
        # Input/cotangent are physically BF16 before they enter the custom VJP.
        expected = _oracle_three_products(_oracle_bf16(x), w, _oracle_bf16(dy))
        for name, actual, oracle in zip(("forward", "dX", "dW"), (y, dx, dw), expected):
            with self.subTest(product=name):
                np.testing.assert_array_equal(_words(actual), _words(oracle))
        self.assertEqual(self.server.calls - calls, 3)
        for row in self.server.trace[calls:]:
            self.assertEqual(row["result"]["backend"], "ozaki-i-int8-cpu")
            self.assertGreater(row["result"]["limb_gemms"], 0)

    def test_all_seven_compute_projections_keep_fp32_masters_and_bf16_output_wrapper(self):
        calls = self.server.calls
        master = build_model(self.server)
        compute = compute_model(master)
        leaves, _, layout = parameter_layout(master)
        self.assertEqual(sum(value.size for value in leaves), 792)
        self.assertEqual(len(layout), 12)
        named = lambda model: [value for value in jax.tree_util.tree_leaves(
            model, is_leaf=lambda value: isinstance(value, Linear)) if isinstance(value, Linear)]
        masters, computes = named(master), named(compute)
        self.assertEqual(len(masters), 8)
        projections = 0
        for original, view in zip(masters, computes):
            self.assertEqual(original.weight.dtype, jnp.float32)
            if isinstance(original.dot_general, DeepSeekDot):
                projections += 1
                self.assertIsInstance(original, DeepSeekLinear)
                self.assertIsInstance(view, DeepSeekLinear)
                self.assertIsInstance(view.dot_general, DeepSeekDot)
                self.assertEqual(view.weight.dtype, jnp.float32)
                np.testing.assert_array_equal(_words(view.weight.array), _words(original.weight.array))
            else:
                self.assertEqual(view.weight.dtype, jnp.bfloat16)
        self.assertEqual(projections, 7)
        self.assertEqual(self.server.calls, calls)  # Model construction does not execute dots.


if __name__ == "__main__":
    unittest.main()
