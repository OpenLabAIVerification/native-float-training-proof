"""Model the frozen fresh-state component's compiled scalar-loss reduction.

The actual AArch64 multiply_reduce_fusion object uses four FP32 FMA lanes:
lane r visits rows r and r+4, columns 0..15 in increasing order, followed by
(lane0+lane1)+(lane2+lane3). Initial scales are one in this profile.

This is a numerical model, not a proof. For the declared |x|<=4, |w|<=.5
domain, BF16 output values lie on the 2^-18 grid with magnitude <=64.
The fixed seed lies on the 2^-6 grid with magnitude <=.25. Consequently all
FMA intermediate exact values lie on the 2^-24 grid with magnitude <=2048,
so binary64 evaluates each exact multiply-add before its FP32 rounding.
This shortcut is not valid for arbitrary FP32 operands or other profiles.
"""

from __future__ import annotations

import numpy as np


def widen_bf16_bits(bits: np.ndarray) -> np.ndarray:
    """Interpret unsigned BF16 encodings as exact FP32 values."""
    raw = np.asarray(bits)
    if raw.dtype != np.uint16:
        raise ValueError("BF16 values must be supplied as uint16 raw encodings")
    return (raw.astype(np.uint32) << np.uint32(16)).view(np.float32)


def scalar_loss(output_bits: np.ndarray, seed_bits: np.ndarray) -> np.float32:
    """Evaluate the frozen four-lane reduction with explicit FP32 rounding."""
    output = widen_bf16_bits(output_bits)
    seed = widen_bf16_bits(seed_bits)
    if output.shape != (8, 16) or seed.shape != (8, 16):
        raise ValueError("The frozen loss profile requires shape (8, 16)")
    if not np.all(np.isfinite(output)) or not np.all(np.abs(output) <= 64):
        raise ValueError("Output is outside the declared finite, bounded domain")
    if not np.all(np.isfinite(seed)) or not np.all(np.abs(seed) <= .25):
        raise ValueError("Seed is outside the declared finite, bounded domain")
    if not np.all(output.astype(np.float64) * 2**18 == np.trunc(output.astype(np.float64) * 2**18)):
        raise ValueError("Output is not on the declared 2^-18 grid")
    if not np.all(seed.astype(np.float64) * 64 == np.trunc(seed.astype(np.float64) * 64)):
        raise ValueError("Seed is not on the declared 2^-6 grid")
    lanes = np.zeros(4, dtype=np.float32)
    for row_group in (0, 4):
        for column in range(16):
            for lane in range(4):
                row = row_group + lane
                exact = float(lanes[lane]) + float(output[row, column]) * float(seed[row, column])
                lanes[lane] = np.float32(exact)
    left = np.add(lanes[0], lanes[1], dtype=np.float32)
    right = np.add(lanes[2], lanes[3], dtype=np.float32)
    return np.add(left, right, dtype=np.float32)
