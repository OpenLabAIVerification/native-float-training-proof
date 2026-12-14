from array import array
import struct
import unittest

from reference import (
    E4M3_MAGNITUDES,
    GOLDILOCKS,
    attention_from_residual,
    bf16,
    embedding,
    field_words,
    head_projection,
    llama_rope,
    loss_rows,
    mlp_from_attention,
    quantize_e4m3,
    recast,
    round_div,
    silu_table_index,
    tensor_scale,
    token_rows,
)


def float32_bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


class NanoM1ReferenceTests(unittest.TestCase):
    def test_weight_recast_at_all_e4m3_midpoints(self):
        for code, (left, right) in enumerate(zip(E4M3_MAGNITUDES, E4M3_MAGNITUDES[1:])):
            midpoint = float32_bits((left + right) * 2**-10)
            nearest_even = code + (code & 1)
            self.assertEqual(recast(midpoint, 0), nearest_even)
            self.assertEqual(recast(midpoint - 1, 0), code)
            self.assertEqual(recast(midpoint + 1, 0), code + 1)
            self.assertEqual(quantize_e4m3(left + right, 10), nearest_even)
        self.assertEqual(recast(0x8000_0000, 0), 0)
        self.assertEqual(recast(0x8000_0001, 0), 0x80)
        self.assertEqual(recast(float32_bits(-500.0), 0), 0xFE)

    def test_weight_scale_boundaries(self):
        cutoff = float32_bits(448.0)
        self.assertEqual(tensor_scale(array("I", [cutoff, 0x8000_0000])), 0)
        self.assertEqual(tensor_scale(array("I", [cutoff + 1])), -1)
        self.assertEqual(tensor_scale(array("I", [0x8000_0001])), 126)
        self.assertEqual(tensor_scale(array("I", [0x7F7F_FFFF])), -9)
        self.assertEqual(tensor_scale(array("I", [0x8000_0000])), 0)
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            tensor_scale(array("I", [0x7F80_0000]))

    def test_tied_embedding_stored_feature_major(self):
        codes = bytearray(256 * 4096)
        codes[4096 + 3] = 0xB9  # -1.125 on feature 1 of token 3
        codes[3 * 4096 + 7] = 0x12  # 0.0390625 on feature 3 of token 7
        got, frac = embedding(array("I", [3, 7, 3]), codes, 0)
        want = [0] * (3 * 256)
        want[1] = want[513] = (-9 * pow(8, -1, GOLDILOCKS)) % GOLDILOCKS
        want[259] = 5 * pow(128, -1, GOLDILOCKS) % GOLDILOCKS
        self.assertEqual(got, want)
        self.assertEqual(frac, 12)

    def test_final_head_distinct_axes_and_zero_row(self):
        values = field_words([3, 4, 0, 0], 0)
        weight_codes = bytearray([0x38, 0xB8, 0x30, 0x40])
        rs, rs_frac, n, nf, z, zf = head_projection(
            values, 0, weight_codes, 0, width=2, vocab=2,
        )
        self.assertEqual((rs_frac, nf, zf), (8, 8, 17))
        self.assertEqual(rs, field_words([73, 257], 8))
        self.assertEqual(n, field_words([219, 292, 0, 0], 8))
        self.assertEqual(z, field_words([365, 365, 0, 0], 8))

    def test_ce_distinguishes_field_q24_and_dummy_row(self):
        logits = field_words([0, -1, 0, -1], 0)
        out, frac = loss_rows(logits, 0, [1, 0], [1, 0], vocab=2)
        e0, e1 = 65_536, 24_109
        denom = e0 + e1
        self.assertEqual(list(out["loss.b2.numerator"]), [e0, e1] * 2)
        self.assertEqual(list(out["loss.b2.denominator"]), [denom] * 2)
        self.assertEqual(list(out["loss.numerator"]), [e0, e1, 1, 0])
        self.assertEqual(list(out["loss.denominator"]), [denom, 1])
        self.assertEqual(list(out["loss.b2.probability"]), [
            e * pow(denom, -1, GOLDILOCKS) % GOLDILOCKS for e in [e0, e1] * 2
        ])
        q24 = [((e << 24) + denom // 2) // denom for e in (e0, e1)]
        self.assertEqual(list(out["loss.b3.q24"]), q24 * 2)
        self.assertEqual(frac, 47)
        self.assertEqual(
            list(out["loss.dlogits"]),
            [q24[0] << 23, (q24[1] - (1 << 24)) << 23, 0, 0],
        )

    def test_next_token_masks_last_row(self):
        targets, mask = token_rows(array("I", range(256)))
        self.assertEqual(targets, list(range(1, 256)) + [0])
        self.assertEqual(mask, [1] * 255 + [0])

    def test_bf16_and_attention_context_tie_rules(self):
        self.assertEqual(bf16(1, 15), (0, 0))
        self.assertEqual(bf16(1, 14), (128, 21))
        self.assertEqual(bf16(-257, 8), (-129, 7))
        self.assertEqual([round_div(v, 4) for v in (-7, -6, 6, 7)], [-2, -1, 1, 2])

    def test_rope_grid_and_causal_attention(self):
        c, s = llama_rope(256, 64)
        self.assertEqual(c[:64], [512] * 64)
        self.assertEqual(s[:64], [0] * 64)
        self.assertEqual(c[64:66], [288, 288])
        self.assertEqual(s[64:66], [-416, 416])
        weight = bytearray([0x38, 0, 0, 0x38]), 0
        zero = bytearray(4), 0
        x = field_words([1, 0, 0, 1], 0)
        stage, residual, _ = attention_from_residual(x, 0, zero, zero, weight, zero, width=2, heads=1, dh=2)
        self.assertEqual(list(stage["h0.numerator"][1]), [1 << 20, 0, 1 << 20, 1 << 20])
        self.assertEqual(list(stage["h0.denominator"][1]), [1 << 20, 2 << 20])
        self.assertEqual(residual, x)

    def test_mlp_staged_field_values_and_residual(self):
        x = field_words([0, 0, 0, 0], 0)
        weight = bytearray([0x38, 0, 0, 0x38]), 0
        stages, residual, _ = mlp_from_attention(x, 0, weight, weight, weight, width=2, hidden=2)
        self.assertEqual(list(stages["mlp.gate"][1]), [0] * 4)
        self.assertEqual(list(stages["mlp.gate_codes"][1]), [128] * 4)
        self.assertEqual(list(stages["mlp.silu_derivative"][1]), list(field_words([1] * 4, 1)))
        self.assertEqual(list(stages["mlp.down_codes"][1]), [0] * 4)
        self.assertEqual(residual, x)

    def test_silu_indices_follow_value_order(self):
        codes = [*range(0xFE, 0x7F, -1), *range(0x7F)]
        self.assertEqual([silu_table_index(code) for code in codes], list(range(1, 255)))

    def test_mlp_descaling_at_both_quantized_edges(self):
        x = field_words([1], 0)
        identity = bytearray([0x38]), 0
        stages, residual, _ = mlp_from_attention(x, 0, identity, identity, identity, width=1, hidden=1)
        self.assertEqual(list(stages["mlp.operand_shift"][1]), [6])
        self.assertEqual(stages["mlp.gate"][1], field_words([64], 0))
        self.assertEqual(stages["mlp.silu"][1], field_words([3], 2))
        self.assertEqual(stages["mlp.product"][1], field_words([48], 0))
        self.assertEqual(list(stages["mlp.down_shift"][1]), [9])
        self.assertEqual(stages["mlp.down"][1], field_words([384], 0))
        self.assertEqual(residual, field_words([7], 2))


if __name__ == "__main__":
    unittest.main()
