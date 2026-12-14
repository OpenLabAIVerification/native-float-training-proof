"""Host-side domain checks for the frozen fresh-state CPU component.

These checks define which reference experiments are admitted. They are not
cryptographic constraints; a later proof must enforce the same conditions.
Small finite encodings and both signed zeros remain admitted.
"""

from __future__ import annotations

import numpy as np


def validate_initial_words(x_words: np.ndarray, master_words: np.ndarray) -> None:
    """Require the fixed shapes and finite |x|<=4, |master|<=.5 domain."""
    if x_words.dtype != np.uint16 or x_words.shape != (8, 32):
        raise ValueError("Expected BF16 input bits in a uint16 (8, 32) array")
    if master_words.dtype != np.uint32 or master_words.shape != (16, 32):
        raise ValueError("Expected FP32 master bits in a uint32 (16, 32) array")
    if np.any((x_words & np.uint16(0x7FFF)) > np.uint16(0x4080)):
        raise ValueError("BF16 inputs must be finite with magnitude at most 4")
    if np.any((master_words & np.uint32(0x7FFFFFFF)) > np.uint32(0x3F000000)):
        raise ValueError("FP32 masters must be finite with magnitude at most .5")


def fresh_state_words() -> dict[str, np.ndarray]:
    """Return the exact approved fresh-state words, without floating arithmetic."""
    return {
        "adam_count": np.asarray(0, np.uint32),
        "adam_m": np.zeros((16, 32), np.uint32),
        "adam_v": np.zeros((16, 32), np.uint32),
        "input_scale": np.full(1, 0x3F800000, np.uint32),
        "kernel_scale": np.full(1, 0x3F800000, np.uint32),
        "output_grad_scale": np.full(1, 0x3F800000, np.uint32),
        "input_amax_history": np.zeros(1024, np.uint32),
        "kernel_amax_history": np.zeros(1024, np.uint32),
        "output_grad_amax_history": np.zeros(1024, np.uint32),
    }
