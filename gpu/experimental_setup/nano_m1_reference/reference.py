"""Independent CPU replay of the forward path for the pinned Nano 0xF9 recipe."""

from __future__ import annotations

import argparse
from array import array
from bisect import bisect_left
from decimal import Decimal, ROUND_HALF_UP, localcontext
from functools import lru_cache
import json
import math
from operator import mul
import os
from pathlib import Path
import stat
import sys
from typing import Iterable


FORMAT = "nano-f9-256-v1"
SEQUENCE = 256
WIDTH = 256
VOCAB = 4096
LAYERS = 8
HEADS = 4
HEAD_WIDTH = 64
PARAMETERS = 8_655_104
WEIGHT_WORDS = 8_650_752
TENSOR_LENGTHS = (
    (WIDTH * VOCAB,)
    + (WIDTH * 1024,) * (3 * LAYERS)
    + (WIDTH * WIDTH,) * (2 * LAYERS)
    + (WIDTH * 64,) * (2 * LAYERS)
)
GOLDILOCKS = (1 << 64) - (1 << 32) + 1
FP32_ONE = 0x3F80_0000
ATTENTION_SCORE_FRAC = 21
ATTENTION_EXP_FRAC = 20
CAUSAL_MASK = 1 << 26
WORD_FORMATS = {
    "u8": ("B", 1),
    "u32": ("I", 4),
    "i32": ("i", 4),
    "u64": ("Q", 8),
    "i64": ("q", 8),
    "gl64": ("Q", 8),
}


def e4m3_magnitude(code: int) -> int:
    """Magnitude in units of 2**-9 for one positive, non-NaN code."""
    exponent, mantissa = divmod(code, 8)
    return mantissa if exponent == 0 else (8 + mantissa) << (exponent - 1)


def silu_table_index(code: int) -> int:
    """Index the SiLU table by numerical order of its E4M3 input."""
    magnitude = code & 0x7F
    return 127 - magnitude if code & 0x80 else 128 + magnitude


E4M3_MAGNITUDES = tuple(e4m3_magnitude(code) for code in range(127))
E4M3_MIDPOINTS = tuple((a + b) * 0.5 for a, b in zip(E4M3_MAGNITUDES, E4M3_MAGNITUDES[1:]))
E4M3_TWICE_MIDPOINTS = tuple(a + b for a, b in zip(E4M3_MAGNITUDES, E4M3_MAGNITUDES[1:]))
E4M3_FORMAT_FRAC = {value: max(0, 10 - max(1, code // 8))
                    for code, value in enumerate(E4M3_MAGNITUDES) if code}
E4M3_SIGNED = tuple(
    (-1 if code & 0x80 else 1) * E4M3_MAGNITUDES[code & 0x7F]
    if (code & 0x7F) != 0x7F else None
    for code in range(256)
)


def fp32_dyadic(magnitude: int) -> tuple[int, int]:
    """Decode the nonnegative binary32 word as mantissa times 2**exponent."""
    exponent, mantissa = divmod(magnitude, 1 << 23)
    if exponent == 255:
        raise ValueError("nonfinite FP32 master word")
    return (mantissa, -149) if exponent == 0 else (mantissa + (1 << 23), exponent - 150)


def tensor_scale(words: array) -> int:
    largest = max(word & 0x7FFF_FFFF for word in words)
    if largest == 0:
        return 0
    mantissa, exponent = fp32_dyadic(largest)
    # Divide by 448 by comparing the normalized mantissa with 1.75.
    high_bit = mantissa.bit_length() - 1
    above_cutoff = 4 * mantissa > 7 << high_bit
    scale_exp = max(-126, min(126, exponent + high_bit - 8 + above_cutoff))
    return max(-9, min(126, -scale_exp))


def recast(word: int, scale: int) -> int:
    """Scale the master by 2**scale and round to E4M3FN, ties to even."""
    magnitude = word & 0x7FFF_FFFF
    if magnitude == 0:
        return 0
    mantissa, exponent = fp32_dyadic(magnitude)
    # The binary32 input stays exact under a binary64 power-of-two rescale
    # for all admitted FP32 values and A17 scales. Midpoints are exact too.
    units = math.ldexp(mantissa, exponent + scale + 9)
    code = bisect_left(E4M3_MIDPOINTS, units)
    if code < len(E4M3_MIDPOINTS) and units == E4M3_MIDPOINTS[code]:
        code += code & 1
    return ((word >> 24) & 0x80) | code


@lru_cache(maxsize=128)
def dyadic_midpoints(frac: int) -> tuple[int, tuple[int, ...]]:
    """Return integer comparisons for midpoint rounding on the input grid."""
    if frac <= 10:
        return 10 - frac, E4M3_TWICE_MIDPOINTS
    return 0, tuple(mid << (frac - 10) for mid in E4M3_TWICE_MIDPOINTS)


def quantize_e4m3(value: int, frac: int) -> int:
    shift, midpoints = dyadic_midpoints(frac)
    units = abs(value) << shift
    code = bisect_left(midpoints, units)
    if code < len(midpoints) and units == midpoints[code]:
        code += code & 1
    return (0x80 if value < 0 else 0) | code


def model_weights(masters: array) -> tuple[bytearray, list[int]]:
    if len(masters) != PARAMETERS or sum(TENSOR_LENGTHS) != WEIGHT_WORDS:
        raise ValueError("wrong Nano incoming model layout")
    if any(word != FP32_ONE for word in masters[WEIGHT_WORDS:]):
        raise ValueError("incoming frozen gain is not FP32 one")
    codes = bytearray(PARAMETERS)
    scales = []
    offset = 0
    for length in TENSOR_LENGTHS:
        end = offset + length
        tensor = masters[offset:end]
        scale = tensor_scale(tensor)
        scales.append(scale)
        codes[offset:end] = bytes(recast(word, scale) for word in tensor)
        offset = end
    return codes, scales


def embedding(tokens: array, codes: bytearray, scale: int) -> tuple[list[int], int]:
    frac = scale + 9
    inv = pow(pow(2, frac, GOLDILOCKS), -1, GOLDILOCKS)
    # A11 stores the embedding as [D,V]. The forward gather is [S,D].
    bf16_fracs = [0] * 127
    for code, mantissa in enumerate(E4M3_MAGNITUDES[1:], 1):
        exponent = mantissa.bit_length() - 1 - frac
        bf16_frac = min(133, 7 - exponent)
        if bf16_frac < frac and mantissa % (1 << (frac - bf16_frac)):
            # Only the actually used codes matter for this preflight.
            bf16_fracs[code] = -1
        else:
            bf16_fracs[code] = max(bf16_frac, 0)
    if any(bf16_fracs[code & 0x7F] < 0 for code in codes[:WIDTH * VOCAB]):
        raise ValueError("tied embedding is not BF16-exact at the declared scale")
    embedding_codes = [codes[feature * VOCAB + token] for token in tokens for feature in range(WIDTH)]
    encoded = [
        ((-1 if code & 0x80 else 1) * E4M3_MAGNITUDES[code & 0x7F] * inv) % GOLDILOCKS
        for code in embedding_codes
    ]
    return encoded, max((bf16_fracs[code & 0x7F] for code in embedding_codes), default=0)


def token_rows(tokens: array) -> tuple[list[int], list[int]]:
    if len(tokens) != SEQUENCE or any(token >= VOCAB for token in tokens):
        raise ValueError("invalid input tokens for Nano")
    return [*tokens[1:], 0], [1] * (SEQUENCE - 1) + [0]


@lru_cache(maxsize=4)
def exp_digit_tables(digit_count: int, index_frac: int, result_frac: int) -> tuple[tuple[int, ...], ...]:
    """Independent decimal evaluation of the declared per-digit exp tables."""
    tables = []
    with localcontext() as ctx:
        ctx.prec = 80
        for digit in range(digit_count):
            scale = Decimal(2) ** (8 * digit - index_frac)
            entries = []
            for value in range(256):
                x = value * scale
                scaled = Decimal(0) if x >= 64 else (-x).exp() * (1 << result_frac)
                rounded = scaled.to_integral_value(rounding=ROUND_HALF_UP)
                if abs(abs(scaled - rounded) - Decimal("0.5")) < Decimal("1e-55"):
                    raise ValueError("exp digit is too close to a rounding boundary")
                entries.append(int(rounded))
            tables.append(tuple(entries))
    return tuple(tables)


@lru_cache(maxsize=1)
def ce_exp_table() -> tuple[int, ...]:
    low, high = exp_digit_tables(2, 12, 16)
    return tuple((value * hi) >> 16 for hi in high for value in low)


def signed_field_row(row, frac: int) -> list[int]:
    scale = pow(2, frac, GOLDILOCKS)
    if any(word >= GOLDILOCKS for word in row):
        raise ValueError("noncanonical Goldilocks logit word")
    out = [(word * scale) % GOLDILOCKS for word in row]
    signed = [word if word <= GOLDILOCKS // 2 else word - GOLDILOCKS for word in out]
    if any(abs(word) > (1 << 61) for word in signed):
        raise ValueError("logit is outside the admitted mantissa range")
    return signed


def positive_round(value: float) -> int:
    frac, integer = math.modf(value)
    return int(integer) + (frac >= 0.5)


def row_scales(rows: list[list[int]], frac: int) -> tuple[list[int], int]:
    """The v8 no-epsilon, 6-target-bit RMS row scale rule."""
    unit = math.ldexp(1.0, -frac)
    row_rms = []
    for row in rows:
        # Keep the declared f64 summation order. Python's sum may use
        # compensated summation, depending on the Python version.
        squared = 0.0
        for word in row:
            value = abs(word) * unit
            squared += value * value
        row_rms.append(math.sqrt(squared / len(row)))
    live = [r for r in row_rms if r > 0]
    k = next(
        (k for k in range(63) if all(positive_round((1 << k) / r) >= 64 for r in live)),
        None,
    )
    if k is None:
        raise ValueError("no admitted Nano row scale exponent")
    unit = 1 << k
    return [(max(1, positive_round(unit / r)) | 1) if r else unit | 1 for r in row_rms], k


def field_words(values: Iterable[int], frac: int) -> array:
    inv = pow(pow(2, frac, GOLDILOCKS), -1, GOLDILOCKS)
    return words("gl64", (value * inv % GOLDILOCKS for value in values))


def project(rows: list[list[int]], weights: bytearray, width: int, outputs: int) -> list[int]:
    """Independent exact integer GEMM. Weight layout is [input, output]."""
    by_feature = [
        [E4M3_SIGNED[code] for code in weights[k * outputs:(k + 1) * outputs]]
        for k in range(width)
    ]
    columns = list(zip(*by_feature))
    if len(columns) != outputs or any(None in column for column in columns):
        raise ValueError("invalid weight matrix for reference projection")
    return matmul(rows, columns)


def matmul(rows, columns) -> list[int]:
    if not any(any(column) for column in columns):
        return [0] * (len(rows) * len(columns))
    out = []
    for row in rows:
        if any(row):
            out.extend(sum(map(mul, row, column)) for column in columns)
        else:
            out.extend([0] * len(columns))
    return out


def norm_operand(
    residual: array, frac: int, width: int, *, scale_operand: bool,
) -> tuple[array, array, int, bytearray, list[list[int]], int]:
    """RMS normalization and an unscaled or tensor-scaled E4M3 input edge."""
    rows = [signed_field_row(residual[i:i + width], frac) for i in range(0, len(residual), width)]
    mant, rf_frac = row_scales(rows, frac)
    normed = [value * m for row, m in zip(rows, mant) for value in row]
    normed_frac = frac + rf_frac
    op_frac = saturation_free_frac(max(map(abs, normed))) if scale_operand else normed_frac
    codes = bytearray(quantize_e4m3(value, op_frac) for value in normed)
    operand = [[E4M3_SIGNED[c] for c in codes[i:i + width]] for i in range(0, len(codes), width)]
    return (
        field_words(mant, rf_frac), field_words(normed, normed_frac), normed_frac,
        codes, operand, normed_frac - op_frac,
    )


def saturation_free_frac(max_magnitude: int) -> int:
    frac = max(0, max_magnitude.bit_length() - (448).bit_length())
    return frac + (max_magnitude > (448 << frac))


def bf16(value: int, frac: int) -> tuple[int, int]:
    """Round at the v8 BF16 stream boundary, with its declared FTZ floor."""
    mag = abs(value)
    top = mag.bit_length() - 1
    if not mag or top - frac < -14:
        return 0, 0
    shift = top - 7
    if shift > 0:
        rounded = (mag + (1 << (shift - 1))) >> shift
    else:
        rounded = mag << -shift
    out_frac = frac - shift
    if rounded == 256:
        rounded = 128
        out_frac -= 1
    if out_frac < -120:
        rounded, out_frac = 255, -120
    return (-rounded if value < 0 else rounded), out_frac


def rounded_bf16_field(values: Iterable[int], frac: int) -> tuple[array, int]:
    decoded = [bf16(value, frac) for value in values]
    grid = max(0, max((f for v, f in decoded if v), default=0))
    return field_words((v << (grid - f) if v else 0 for v, f in decoded), grid), grid


def committed_bf16_grid(target_frac: int) -> int:
    return min(21, max(0, target_frac) + 7)


def public_e4m3(value: Decimal) -> int:
    magnitude = abs(value * 512)
    ix = bisect_left(E4M3_MIDPOINTS, magnitude)
    if ix < len(E4M3_MIDPOINTS):
        distance = abs(magnitude - Decimal(E4M3_MIDPOINTS[ix]))
        if distance < Decimal("1e-12"):
            raise ValueError("public E4M3 table value too close to a midpoint")
    if ix and abs(magnitude - Decimal(E4M3_MIDPOINTS[ix - 1])) < Decimal("1e-12"):
        raise ValueError("public E4M3 table value too close to a midpoint")
    return (-1 if value < 0 else 1) * E4M3_MAGNITUDES[ix]


@lru_cache(maxsize=1)
def silu_tables() -> tuple[dict, dict]:
    """Generate the two public E4M3 lookups from the mathematical functions."""
    result, derivative = {}, {}
    with localcontext() as ctx:
        ctx.prec = 80
        for code, scaled in enumerate(E4M3_SIGNED):
            if scaled is None:
                continue
            x = Decimal(scaled) / 512
            sigmoid = 1 / (1 + (-x).exp())
            for dest, val in [
                (result, x * sigmoid),
                (derivative, sigmoid + x * sigmoid * (1 - sigmoid)),
            ]:
                dest[code] = public_e4m3(val)
    return result, derivative


def blocked_operand(values: list[int], width: int, block: int):
    # Re-embed each code at its interval's scale before taking a GEMM.
    blocks = [values[i:i + block] for i in range(0, len(values), block)]
    block_fracs = [saturation_free_frac(max(map(abs, tile))) for tile in blocks]
    lo, hi = min(block_fracs), max(block_fracs)
    codes = bytearray(
        quantize_e4m3(value, grid) for tile, grid in zip(blocks, block_fracs) for value in tile
    )
    merged_codes = [
        E4M3_SIGNED[code] << (block_fracs[i // block] - lo) for i, code in enumerate(codes)
    ]
    return codes, [merged_codes[i:i + width] for i in range(0, len(codes), width)], 9 + hi - lo, hi


def mlp_from_attention(
    residual: array, frac: int, gate_weight, up_weight, down_weight,
    *, width: int = WIDTH, hidden: int = 1024,
) -> tuple[dict, array, int]:
    """Replay one MLP block from its already rounded attention residual."""
    rf, normed, nf, codes, operand, shift = norm_operand(residual, frac, width, scale_operand=True)
    gate_codes, gs = gate_weight
    up_codes, us = up_weight
    down_codes, ds = down_weight
    gate = project(operand, gate_codes, width, hidden)
    up = project(operand, up_codes, width, hidden)
    gate_frac, up_frac = 18 + gs, 18 + us
    bins = bytearray(quantize_e4m3(value, gate_frac + shift) for value in gate)
    silu, dsilu = silu_tables()
    activated = [silu[code] for code in bins]
    product = [v * a for v, a in zip(up, activated)]
    h_frac = up_frac + 9
    h_codes, h_operand, h_s, h_op_frac = blocked_operand(product, hidden, min(128, len(product)))
    h_shift = h_frac - h_op_frac
    down_frac = h_s + 9 + ds
    down = project(h_operand, down_codes, hidden, width)
    down_target = down_frac + shift + h_shift
    down_field, _ = rounded_bf16_field(down, down_target)
    wide = [(a + b) % GOLDILOCKS for a, b in zip(residual, down_field)]
    wide_frac = max(frac, committed_bf16_grid(down_target))
    rounded, _ = rounded_bf16_field(signed_field_row(wide, wide_frac), wide_frac)
    return {
        "mlp.rms_scale": ("gl64", rf, None),
        "mlp.normed": ("gl64", normed, nf),
        "mlp.operand": ("gl64", field_words((v for r in operand for v in r), 9), 9),
        "mlp.codes": ("u8", codes, None),
        "mlp.operand_shift": ("i32", [shift], None),
        "mlp.gate": ("gl64", field_words(gate, gate_frac), gate_frac),
        "mlp.up": ("gl64", field_words(up, up_frac), None),
        "mlp.gate_codes": ("u8", bytearray(silu_table_index(code) for code in bins), None),
        "mlp.silu": ("gl64", field_words(activated, 9), 9),
        "mlp.silu_derivative": ("gl64", field_words((dsilu[c] for c in bins), 9), 9),
        "mlp.product": ("gl64", field_words(product, h_frac), h_frac),
        "mlp.down_operand": ("gl64", field_words((v for r in h_operand for v in r), h_s), h_s),
        "mlp.down_codes": ("u8", h_codes, None),
        "mlp.down_shift": ("i32", [shift + h_shift], None),
        "mlp.down": ("gl64", field_words(down, down_frac), down_frac),
        "mlp.residual": ("gl64", wide, None),
    }, rounded, committed_bf16_grid(wide_frac)


PI = Decimal("3.141592653589793238462643383279502884197169399375105820974944592307816406286208998628")


def sin_cos(angle: Decimal) -> tuple[Decimal, Decimal]:
    """Independent high-precision evaluation before rounding the public grid."""
    tau = 2 * PI
    angle = (angle + PI) % tau - PI
    sq = -angle * angle
    sin_val = sin_term = angle
    cos_val = cos_term = Decimal(1)
    n = 1
    while abs(sin_term) + abs(cos_term) > Decimal("1e-65"):
        sin_term *= sq / ((2 * n) * (2 * n + 1))
        cos_term *= sq / ((2 * n - 1) * (2 * n))
        sin_val += sin_term
        cos_val += cos_term
        n += 1
    return sin_val, cos_val


@lru_cache(maxsize=1)
def llama_rope(rows: int, width: int) -> tuple[list[int], list[int]]:
    cos_values, sin_values = [], []
    with localcontext() as ctx:
        ctx.prec = 80
        log_theta = Decimal(500000).ln()
        freq = [(-2 * j * log_theta / width).exp() for j in range(width // 2)]
        for j, f in enumerate(freq):
            wavelength = 2 * PI / f
            if wavelength > 8192:
                freq[j] = f / 32
            elif wavelength >= 2048:
                smooth = (8192 / wavelength - 1) / 3
                freq[j] = (1 - smooth) * f / 32 + smooth * f
        for i in range(rows):
            for f in freq:
                sine, cosine = sin_cos(i * f)
                c, s = public_e4m3(cosine), public_e4m3(sine)
                cos_values.extend((c, c))
                sin_values.extend((-s, s))
    return cos_values, sin_values


def rotate(values: list[int], cos_vals: list[int], sin_vals: list[int]) -> list[int]:
    return [x * c + values[i ^ 1] * s for i, (x, c, s) in enumerate(zip(values, cos_vals, sin_vals))]


def attention_numerators(scaled_scores: list[int], rows: int) -> list[int]:
    tables = exp_digit_tables(8, ATTENTION_SCORE_FRAC, ATTENTION_EXP_FRAC)
    one = 1 << ATTENTION_EXP_FRAC
    out = []
    for i in range(rows):
        row = scaled_scores[i * rows:(i + 1) * rows]
        maximum = max(row)
        for j, score in enumerate(row):
            delta = maximum - score
            if j > i:
                # The pinned mask exceeds the entire admissible score range.
                out.append(0)
                continue
            val = one
            for table in tables:
                if not delta or not val:
                    break
                val = (val * table[delta & 255]) >> ATTENTION_EXP_FRAC
                delta >>= 8
            out.append(val)
    return out


def round_div(value: int, denominator: int) -> int:
    """Round to nearest, with half ties toward zero, for attention context."""
    q, r = divmod(abs(value), denominator)
    rounded = q + (2 * r > denominator)
    return -rounded if value < 0 else rounded


def attention_from_residual(residual: array, frac: int, q_weight, k_weight, v_weight, o_weight,
                            *, width: int = WIDTH, heads: int = HEADS, dh: int = HEAD_WIDTH):
    """Replay declared head-domain attention from the input residual."""
    rows = len(residual) // width
    rf, norm, nf, nc, op, _ = norm_operand(residual, frac, width, scale_operand=False)
    all_out = {
        "attention.rms_scale": ("gl64", rf, None),
        "attention.normed": ("gl64", norm, nf),
        "attention.operand": ("gl64", field_words((v for r in op for v in r), 9), 9),
        "attention.codes": ("u8", nc, None),
    }
    cos_vals, sin_vals = llama_rope(rows, dh)
    pre_qk_grid = 18 + max(q_weight[1], k_weight[1])
    table_frac = max(E4M3_FORMAT_FRAC.get(abs(x), 0) for x in cos_vals + sin_vals)
    rope_grid = pre_qk_grid + table_frac

    def projection(key, matrix, s, *, rope=False, pre_frac=False):
        grid = 18 + s
        before = project(op, matrix, width, dh)
        all_out[key + "_pre"] = ("gl64", field_words(before, grid), grid if pre_frac else None)
        if rope:
            before = rotate(before, cos_vals, sin_vals)
            grid += 9
            all_out[key + "_rotated"] = ("gl64", field_words(before, grid), rope_grid)
        codes = bytearray(quantize_e4m3(value, grid) for value in before)
        signed = [E4M3_SIGNED[c] for c in codes]
        all_out[key + "_codes"] = ("u8", codes, None)
        all_out[key + "_operand"] = ("gl64", field_words(signed, 9), 9)
        return [signed[i:i + dh] for i in range(0, len(signed), dh)]

    k = projection("kv0.k", *k_weight, rope=True)
    v = projection("kv0.v", *v_weight, pre_frac=True)
    v_cols = list(zip(*v))
    context_frac = max(frac, 9)
    o_frac = context_frac + 9 + o_weight[1]
    attn_result = [0] * (rows * width)
    q_matrix, qs = q_weight
    o_matrix, _ = o_weight
    head_words = width * dh
    for h in range(heads):
        key = f"h{h}."
        q = projection(key + "q", q_matrix[h * head_words:(h + 1) * head_words], qs, rope=True)
        scores = matmul(q, k)
        masked = [
            score - ((CAUSAL_MASK << ATTENTION_SCORE_FRAC) if j % rows > j // rows else 0)
            for j, score in enumerate(scores)
        ]
        exp = attention_numerators(masked, rows)
        exp_rows = [exp[i:i + rows] for i in range(0, len(exp), rows)]
        denom = [sum(row) for row in exp_rows]
        av = matmul(exp_rows, v_cols)
        context = [round_div(val << (context_frac - 9), denom[i // dh]) for i, val in enumerate(av)]
        context_rows = [context[i:i + dh] for i in range(0, len(context), dh)]
        o = project(context_rows, o_matrix[h * head_words:(h + 1) * head_words], dh, width)
        attn_result = [a + b for a, b in zip(attn_result, o)]
        for name, tensor, grid, declared in [
            ("scores", scores, 18, None),
            ("scaled_scores", masked, ATTENTION_SCORE_FRAC, None),
            ("numerator", exp, 0, 0),
            ("denominator", denom, 0, 0),
            ("av", av, 9, None),
            ("context", context, context_frac, context_frac),
        ]:
            all_out[key + name] = ("gl64", field_words(tensor, grid), declared)

    attention = field_words(attn_result, o_frac)
    wide = [(a + b) % GOLDILOCKS for a, b in zip(residual, attention)]
    rounded, _ = rounded_bf16_field(signed_field_row(wide, o_frac), o_frac)
    attn_frac = committed_bf16_grid(o_frac)
    all_out["attention.output"] = ("gl64", attention, o_frac)
    all_out["attention.residual"] = ("gl64", rounded, attn_frac)
    return all_out, rounded, attn_frac


def head_projection(
    residual: array, frac: int, embedding_codes: bytearray, weight_scale: int,
    *, width: int = WIDTH, vocab: int = VOCAB,
) -> tuple[array, int, array, int, array, int]:
    """Final RMSNorm and exact field projection at the declared Nano grids."""
    if not 0 <= frac <= 60 or len(residual) % width or len(embedding_codes) < width * vocab:
        raise ValueError("invalid head residual shape or scale")
    rows = [signed_field_row(residual[i:i + width], frac) for i in range(0, len(residual), width)]
    mant, rf_frac = row_scales(rows, frac)
    normed = [[value * m for value in row] for row, m in zip(rows, mant)]
    norm_frac = frac + rf_frac
    weight_frac = 9 + weight_scale
    logit_frac = norm_frac + weight_frac
    if logit_frac > 60:
        raise ValueError("derived Nano head logit scale exceeds the admitted range")
    logits = project(normed, embedding_codes, width, vocab)
    return (
        field_words(mant, rf_frac), rf_frac,
        field_words((value for row in normed for value in row), norm_frac), norm_frac,
        field_words(logits, logit_frac), logit_frac,
    )


def loss_rows(logits: array, frac: int, targets: list[int], mask: list[int], *, vocab: int = VOCAB):
    """The local v8 loss relation with exact field and Q24 outputs."""
    if not 0 <= frac <= 60 or len(logits) != len(targets) * vocab or len(mask) != len(targets):
        raise ValueError("invalid loss shape or logit scale")
    count = sum(mask)
    if not count:
        raise ValueError("loss requires a supervised position")
    # Normalize the reciprocal to a 24-bit FP32 significand and round on that
    # grid. The integer ratio is exact and preserves the FP32 tie rule.
    shift = 23 + (count - 1).bit_length()
    mantissa, rem = divmod(1 << shift, count)
    if 2 * rem > count or (2 * rem == count and mantissa & 1):
        mantissa += 1
    if mantissa == 1 << 24:
        mantissa >>= 1
        shift -= 1
    table = ce_exp_table()
    out = {
        "loss.row_max": array("q"),
        "loss.centered": array("q"),
        "loss.b2.numerator": array("Q"),
        "loss.b2.denominator": array("Q"),
        "loss.b2.probability": array("Q"),
        "loss.numerator": array("Q"),
        "loss.denominator": array("Q"),
        "loss.b3.q24": array("Q"),
        "loss.dlogits": array("q"),
    }
    for i, (target, kept) in enumerate(zip(targets, mask)):
        row = signed_field_row(logits[i * vocab:(i + 1) * vocab], frac)
        maximum = max(row)
        delta = [maximum - x for x in row]
        if frac >= 12:
            indices = [d >> (frac - 12) for d in delta]
        else:
            indices = [d << (12 - frac) for d in delta]
        nums = [table[j] if j < len(table) else 0 for j in indices]
        denom = sum(nums)
        inv = pow(denom, -1, GOLDILOCKS)
        q24 = [((n << 24) + (denom >> 1)) // denom for n in nums]
        out["loss.row_max"].append(maximum)
        out["loss.centered"].extend(-d for d in delta)
        out["loss.b2.numerator"].extend(nums)
        out["loss.b2.denominator"].append(denom)
        out["loss.b2.probability"].extend(n * inv % GOLDILOCKS for n in nums)
        out["loss.numerator"].extend(nums if kept else [1] + [0] * (vocab - 1))
        out["loss.denominator"].append(denom if kept else 1)
        out["loss.b3.q24"].extend(q24)
        out["loss.dlogits"].extend(
            (mantissa * (p - ((j == target) << 24)) if kept else 0)
            for j, p in enumerate(q24)
        )
    return out, 24 + shift


def words(dtype: str, values: Iterable[int]) -> array:
    typecode, size = WORD_FORMATS[dtype]
    data = array(typecode, values)
    if data.itemsize != size:
        raise ValueError("unsupported array word size")
    return data


def private_input(path: Path, mode: str):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    meta = os.fstat(fd)
    if not stat.S_ISREG(meta.st_mode) or stat.S_IMODE(meta.st_mode) & 0o077:
        os.close(fd)
        raise ValueError("reference inputs must be private regular files")
    return os.fdopen(fd, mode)


def private_output(path: Path, mode: str):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    return os.fdopen(fd, mode)


def read_record(
    source: Path, records: dict, name: str, dtype: str, shape: tuple[int, ...]
) -> array:
    desc = records.get(name)
    if not isinstance(desc, dict) or desc.get("dtype") != dtype or desc.get("shape") != list(shape):
        raise ValueError(f"missing or invalid input record {name}")
    data = words(dtype, ())
    path = source / (name + ".bin")
    count = math.prod(shape)
    with private_input(path, "rb") as f:
        data.fromfile(f, count)
        if f.read(1):
            raise ValueError(f"extra bytes in input record {name}")
    if sys.byteorder != "little":
        data.byteswap()
    return data


class ReferenceOutput:
    def __init__(self, directory: Path):
        self.directory = directory
        self.records: list[dict] = []

    def __enter__(self):
        self.directory.mkdir(mode=0o700)
        return self

    def __exit__(self, exc_type, _exc_value, _traceback):
        if exc_type is not None:
            # This directory was created exclusively for this invocation.
            for path in self.directory.iterdir():
                path.unlink()
            self.directory.rmdir()

    def add(self, name, dtype, shape, data, frac=None):
        if math.prod(shape) != len(data):
            raise ValueError(f"wrong reference shape for {name}")
        rec = {"name": name, "dtype": dtype, "shape": list(shape)}
        if frac is not None:
            rec["frac"] = frac
        raw = data if dtype == "u8" and isinstance(data, bytearray) else words(dtype, data)
        if isinstance(raw, array) and sys.byteorder != "little":
            raw.byteswap()
        with private_output(self.directory / (name + ".bin"), "wb") as f:
            f.write(raw)
        self.records.append(rec)

    def finish(self, scope):
        document = {"format": FORMAT, "step": 1, "records": self.records, "reference_scope": scope}
        with private_output(self.directory / "manifest.json", "w") as f:
            json.dump(document, f, indent=2)
            f.write("\n")


def packed_model(scales: list[int]) -> dict[str, tuple[int, int, int]]:
    order = ["embedding"]
    for kinds in (("gate", "up", "down"), ("wq", "wo"), ("wk", "wv")):
        order.extend(f"{kind}_{l}" for l in range(LAYERS) for kind in kinds)
    slices = {}
    offset = 0
    for name, length, scale in zip(order, TENSOR_LENGTHS, scales, strict=True):
        slices[name] = offset, offset + length, scale
        offset += length
    return slices


def forward_parts(output, codes, scales, embed, embed_frac):
    """Replay all eight layers from the independently recast embedding."""
    layout = packed_model(scales)
    layer_input = words("gl64", embed)
    input_frac = embed_frac
    s = SEQUENCE
    sd, ss = (s, WIDTH), (s, s)
    sf, sh = (s, 1024), (s, HEAD_WIDTH)

    def weight(name):
        start, end, s = layout[name]
        return codes[start:end], s

    for l in range(LAYERS):
        prefix = f"forward.l{l}."
        attn, residual, attn_frac = attention_from_residual(
            layer_input, input_frac, *(weight(f"w{k}_{l}") for k in "qkvo"),
        )
        mlp, layer_input, input_frac = mlp_from_attention(
            residual, attn_frac, *(weight(f"{k}_{l}") for k in ("gate", "up", "down")),
        )
        for name, (dtype, values, frac) in (attn | mlp).items():
            if len(values) == math.prod(sd):
                # Nano has equal sequence length and model width.
                shape = ss if name.rsplit(".", 1)[-1] in ("scores", "scaled_scores", "numerator") else sd
            elif len(values) == math.prod(sh):
                shape = sh
            elif len(values) == math.prod(sf):
                shape = sf
            else:
                shape = (len(values),)
            output.add(prefix + name, dtype, shape, values, frac)
    return layer_input, input_frac


def generate(source: Path, target: Path) -> None:
    with private_input(source / "manifest.json", "r") as f:
        manifest = json.load(f)
    if manifest.get("format") != FORMAT or manifest.get("step") != 1:
        raise ValueError("expected a Nano 0xF9 M1 input manifest")
    entries = manifest.get("records")
    if not isinstance(entries, list) or any(
        not isinstance(record, dict) or not isinstance(record.get("name"), str)
        for record in entries
    ):
        raise ValueError("invalid input record inventory")
    records = {entry["name"]: entry for entry in entries}
    if len(records) != len(entries):
        raise ValueError("duplicate input record name")
    input_tokens = read_record(source, records, "inputs.tokens", "u32", (SEQUENCE,))
    masters = read_record(source, records, "inputs.masters", "u32", (PARAMETERS,))
    targets, mask = token_rows(input_tokens)
    codes, scales = model_weights(masters)
    embed, embed_frac = embedding(input_tokens, codes, scales[0])
    scope = {"inputs": ["inputs.tokens", "inputs.masters"], "full_forward_replay": True}
    with ReferenceOutput(target) as output:
        output.add("inputs.tokens", "u32", (SEQUENCE,), input_tokens)
        output.add("inputs.masters", "u32", (PARAMETERS,), masters)
        del masters
        for name in ("inputs.moment1", "inputs.moment2"):
            if name in records:
                values = read_record(source, records, name, "u32", (PARAMETERS,))
                output.add(name, "u32", (PARAMETERS,), values)
                del values
        output.add("inputs.targets", "u32", (SEQUENCE,), targets)
        output.add("inputs.mask", "u8", (SEQUENCE,), mask)
        output.add("weights.codes", "u8", (PARAMETERS,), codes)
        output.add("weights.scales", "i32", (len(TENSOR_LENGTHS),), scales)
        output.add("embedding.output", "gl64", (SEQUENCE, WIDTH), embed, embed_frac)
        mask_values = (-CAUSAL_MASK if j > i else 0 for i in range(SEQUENCE) for j in range(SEQUENCE))
        output.add("forward.causal_mask", "gl64", (SEQUENCE, SEQUENCE), field_words(mask_values, 0), 0)
        cosine, sine = llama_rope(SEQUENCE, HEAD_WIDTH)
        output.add("forward.rope_cos", "gl64", (SEQUENCE, HEAD_WIDTH), field_words(cosine, 9), 9)
        output.add("forward.rope_sin", "gl64", (SEQUENCE, HEAD_WIDTH), field_words(sine, 9), 9)
        residual, residual_frac = forward_parts(output, codes, scales, embed, embed_frac)
        rs, rs_frac, norm, norm_frac, logits, frac = head_projection(residual, residual_frac, codes, scales[0])
        output.add("head.residual", "gl64", (SEQUENCE, WIDTH), residual, residual_frac)
        output.add("head.rms_scale", "gl64", (SEQUENCE,), rs, rs_frac)
        output.add("head.operand", "gl64", (SEQUENCE, WIDTH), norm, norm_frac)
        output.add("head.logits", "gl64", (SEQUENCE, VOCAB), logits, frac)
        fields, _ = loss_rows(logits, frac, targets, mask)
        for name, data in fields.items():
            # The CPU backward exporter owns the four B.3 device boundaries.
            if name in {"loss.numerator", "loss.denominator", "loss.b3.q24", "loss.dlogits"}:
                continue
            shape = (SEQUENCE,) if len(data) == SEQUENCE else (SEQUENCE, VOCAB)
            dtype = "i64" if data.typecode == "q" else "u64"
            if name == "loss.b2.probability":
                dtype = "gl64"
            grid = frac if name in ("loss.row_max", "loss.centered") else None
            output.add(name, dtype, shape, data, grid)
        output.finish(scope)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True, help="private capture directory")
    parser.add_argument("--output", type=Path, required=True, help="new private reference directory")
    args = parser.parse_args()
    try:
        generate(args.inputs, args.output)
    except (OSError, ValueError, EOFError) as err:
        parser.exit(1, f"reference failed: {err}\n")


if __name__ == "__main__":
    main()
