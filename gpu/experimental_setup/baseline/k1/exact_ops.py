"""Exact OCP E4M3FN, Ozaki-I, R-1 int8, Hadamard, and FP32 AdamW operators.

Author: Deepak Buddha
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import math
from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn


E4M3_MAX: float = 448.0
E4M3_GRID_SHIFT: int = 9
E4M3_GRID_SCALE: int = 1 << E4M3_GRID_SHIFT  # 512
E4M3_MAX_INT: int = int(E4M3_MAX) * E4M3_GRID_SCALE  # 229,376
OZAKI_MAX_K: int = 1 << 17  # 131,072
OZAKI_UNIQUENESS_LIMIT: int = 1 << 62
R1_INT8_MAX: int = 127
SPREAD_BUDGET_BINADES: int = 13


def _build_e4m3fn_nonneg_codebook() -> Tuple[List[float], List[int]]:
    """Build all 127 non-negative finite OCP E4M3FN values and 2^9 ints."""
    vals: List[float] = []
    ints: List[int] = []
    for code in range(127):
        exp = (code >> 3) & 0xF
        man = code & 0x7
        if exp == 0:
            q_int = man
        else:
            q_int = (8 + man) << (exp - 1)
        ints.append(q_int)
        vals.append(q_int / float(E4M3_GRID_SCALE))
    return vals, ints


_E4M3_NONNEG_VALS, _E4M3_NONNEG_INTS = _build_e4m3fn_nonneg_codebook()
_E4M3_MIDPOINTS: List[float] = [
    0.5 * (_E4M3_NONNEG_VALS[i] + _E4M3_NONNEG_VALS[i + 1])
    for i in range(len(_E4M3_NONNEG_VALS) - 1)
]
_E4M3_NONNEG_FRACTIONS: List[Fraction] = [
    Fraction(q, E4M3_GRID_SCALE) for q in _E4M3_NONNEG_INTS
]

_DEVICE_TABLE_CACHE: Dict[
    torch.device, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
] = {}


def _get_e4m3_tables(
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return cached (vals_f32, ints_i64, mids_f64) on the target device."""
    cached = _DEVICE_TABLE_CACHE.get(device)
    if cached is not None:
        return cached
    vals = torch.tensor(_E4M3_NONNEG_VALS, dtype=torch.float32, device=device)
    ints = torch.tensor(_E4M3_NONNEG_INTS, dtype=torch.int64, device=device)
    mids = torch.tensor(_E4M3_MIDPOINTS, dtype=torch.float64, device=device)
    _DEVICE_TABLE_CACHE[device] = (vals, ints, mids)
    return vals, ints, mids


def quantize_e4m3fn_scalar(x: float) -> Tuple[float, int, bool]:
    """Pure-Python exact rational oracle for OCP E4M3FN RNE with saturation.

    Returns (quantized_float, exact_grid_int_at_2_pow_9, saturated).
    """
    if math.isnan(x):
        raise ValueError("NaN input to quantize_e4m3fn_scalar")
    neg = math.copysign(1.0, x) < 0.0
    if math.isinf(x):
        val = -E4M3_MAX if neg else E4M3_MAX
        q_int = -E4M3_MAX_INT if neg else E4M3_MAX_INT
        return val, q_int, True

    ax = abs(x)
    if ax == 0.0:
        return (-0.0 if neg else 0.0), 0, False
    if ax >= E4M3_MAX:
        val = -E4M3_MAX if neg else E4M3_MAX
        q_int = -E4M3_MAX_INT if neg else E4M3_MAX_INT
        return val, q_int, (ax > E4M3_MAX)

    fx = Fraction.from_float(ax)
    lo, hi = 0, len(_E4M3_NONNEG_FRACTIONS) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if _E4M3_NONNEG_FRACTIONS[mid] < fx:
            lo = mid + 1
        else:
            hi = mid
    upper = lo
    lower = max(0, upper - 1)
    d_lo = fx - _E4M3_NONNEG_FRACTIONS[lower]
    d_hi = _E4M3_NONNEG_FRACTIONS[upper] - fx
    if d_lo < d_hi:
        idx = lower
    elif d_hi < d_lo:
        idx = upper
    else:
        # Exact tie: bit 0 of codebook index is the mantissa LSB.
        idx = lower if (lower & 1) == 0 else upper

    q_int = _E4M3_NONNEG_INTS[idx]
    val = _E4M3_NONNEG_VALS[idx]
    if neg:
        q_int = -q_int
        val = -val if val != 0.0 else -0.0
    return val, q_int, False


def quantize_e4m3fn(
    x: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Exact OCP E4M3FN RNE saturating quantizer in PyTorch.

    Returns (quant_f32, grid_int64, saturation_count).
    """
    if torch.isnan(x).any():
        raise ValueError("NaN input to quantize_e4m3fn")
    vals, ints, mids = _get_e4m3_tables(x.device)
    x_f64 = x.to(torch.float64)
    ax = torch.abs(x_f64)
    sat_count = int((ax > E4M3_MAX).sum().item())

    # searchsorted(..., right=False) returns first k with mids[k] >= ax.
    idx = torch.searchsorted(mids, ax.contiguous(), right=False)
    in_bounds = idx < len(_E4M3_MIDPOINTS)
    safe_idx = torch.clamp(idx, max=len(_E4M3_MIDPOINTS) - 1)
    at_mid = in_bounds & (ax == mids[safe_idx])
    tie_to_upper = at_mid & ((idx & 1) == 1)
    idx = idx + tie_to_upper.to(idx.dtype)

    mag_val = vals[idx]
    mag_int = ints[idx]
    sign_neg = torch.signbit(x)
    q_val = torch.where(sign_neg, -mag_val, mag_val)
    q_int = torch.where(sign_neg, -mag_int, mag_int)
    return q_val, q_int, sat_count


def compute_pow2_scale_exp(
    amax: torch.Tensor,
    max_val: float,
    min_exp: int = -126,
    max_exp: int = 126,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact ceil(log2(amax / max_val)) integer exponent and non-zero mask."""
    amax_f64 = amax.to(torch.float64)
    nonzero = amax_f64 > 0.0
    safe_amax = torch.where(nonzero, amax_f64, torch.ones_like(amax_f64))
    ratio = safe_amax / float(max_val)
    exp = torch.ceil(torch.log2(ratio)).to(torch.int32)
    ones = torch.ones_like(amax_f64)
    # Exact correction guards against float64 log2 rounding near powers of 2.
    hi_lim = float(max_val) * torch.ldexp(ones, exp)
    exp = exp + (safe_amax > hi_lim).to(torch.int32)
    lo_lim = float(max_val) * torch.ldexp(ones, exp - 1)
    exp = exp - (safe_amax <= lo_lim).to(torch.int32)
    exp = torch.clamp(exp, min=min_exp, max=max_exp)
    exp = torch.where(nonzero, exp, torch.zeros_like(exp))
    return exp, nonzero


def split_ozaki_3limbs(
    x_int: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split signed integers into 3 balanced base-256 int8 limbs [-128, 127]."""
    if x_int.dtype != torch.int64:
        x_int = x_int.to(torch.int64)
    l0 = torch.remainder(x_int + 128, 256) - 128
    r1 = torch.div(x_int - l0, 256, rounding_mode="trunc")
    l1 = torch.remainder(r1 + 128, 256) - 128
    l2 = torch.div(r1 - l1, 256, rounding_mode="trunc")
    if l2.numel() > 0:
        if int(l2.min().item()) < -128 or int(l2.max().item()) > 127:
            raise ValueError("Input exceeds 3 balanced base-256 int8 limbs")
    return l0.to(torch.int8), l1.to(torch.int8), l2.to(torch.int8)


def ozaki_exact_bmm(
    a_int: torch.Tensor,
    b_int: torch.Tensor,
    mode: str = "fast_f64",
) -> torch.Tensor:
    """Batched exact integer matmul A @ B^T with K < 2^17 and 62-bit checks.

    A_int has shape [B, M, K], B_int has shape [B, N, K].
    """
    if a_int.ndim != 3 or b_int.ndim != 3:
        raise ValueError("ozaki_exact_bmm expects 3D tensors [B,M,K], [B,N,K]")
    if a_int.shape[0] != b_int.shape[0] or a_int.shape[2] != b_int.shape[2]:
        raise ValueError("Batch or contraction dimension K mismatch")
    k_dim = a_int.shape[2]
    if k_dim >= OZAKI_MAX_K:
        raise ValueError("OZAKI_K_TOO_LARGE")

    a_i64 = a_int.to(torch.int64)
    b_i64 = b_int.to(torch.int64)

    if mode == "ozaki_3limb":
        a_limbs = split_ozaki_3limbs(a_i64)
        b_limbs = split_ozaki_3limbs(b_i64)
        out = torch.zeros(
            (a_i64.shape[0], a_i64.shape[1], b_i64.shape[1]),
            dtype=torch.int64,
            device=a_i64.device,
        )
        # Each limb product <= 128^2 = 2^14; sum over K < 2^17 fits in int32.
        for i, al in enumerate(a_limbs):
            al_f64 = al.to(torch.float64)
            for j, bl in enumerate(b_limbs):
                bl_f64 = bl.to(torch.float64)
                p_f64 = torch.bmm(al_f64, bl_f64.transpose(1, 2))
                p_i32 = p_f64.to(torch.int32)
                if not torch.equal(p_i32.to(torch.int64), p_f64.to(torch.int64)):
                    raise ValueError("OZAKI_INT32_LIMB_OVERFLOW")
                weight = 1 << (8 * (i + j))
                max_p = int(p_i32.abs().max().item()) if p_i32.numel() > 0 else 0
                if max_p * weight >= (1 << 63):
                    raise ValueError("OZAKI_62BIT_BUDGET_EXCEEDED")
                term = p_i32.to(torch.int64) * weight
                if term.numel() > 0:
                    # Check before add so int64 cannot wrap past 2^63 - 1.
                    if int(out.abs().max().item()) + int(term.abs().max().item()) >= (
                        1 << 63
                    ):
                        raise ValueError("OZAKI_62BIT_BUDGET_EXCEEDED")
                out = out + term
    elif mode == "fast_f64":
        max_a = int(a_i64.abs().max().item()) if a_i64.numel() > 0 else 0
        max_b = int(b_i64.abs().max().item()) if b_i64.numel() > 0 else 0
        # Exactness guard: K * max_a * max_b < 2^53 ensures exact DGEMM.
        if k_dim * max_a * max_b >= (1 << 53):
            out = ozaki_exact_bmm(a_i64, b_i64, mode="ozaki_3limb")
        else:
            prod = torch.bmm(
                a_i64.to(torch.float64),
                b_i64.to(torch.float64).transpose(1, 2),
            )
            out = prod.to(torch.int64)
    else:
        raise ValueError(f"Unknown ozaki mode: {mode}")

    if out.numel() > 0:
        max_abs = int(out.abs().max().item())
        if max_abs >= OZAKI_UNIQUENESS_LIMIT:
            raise ValueError("OZAKI_62BIT_BUDGET_EXCEEDED")
    return out


def ozaki_exact_matmul(
    a_int: torch.Tensor,
    b_int: torch.Tensor,
    mode: str = "fast_f64",
) -> torch.Tensor:
    """Exact integer matmul A_int @ B_int^T with K < 2^17 and 62-bit checks.

    A_int has shape [M, K], B_int has shape [N, K].
    """
    if a_int.ndim != 2 or b_int.ndim != 2:
        raise ValueError("ozaki_exact_matmul expects 2D matrices [M,K] and [N,K]")
    return ozaki_exact_bmm(
        a_int.unsqueeze(0), b_int.unsqueeze(0), mode=mode
    ).squeeze(0)


def quantize_r1_int8(
    x: torch.Tensor,
    exp: torch.Tensor,
) -> Tuple[torch.Tensor, int]:
    """Quantize x with power-of-2 scale 2^exp to symmetric int8 [-127, 127]."""
    x_f64 = x.to(torch.float64)
    scaled = torch.ldexp(x_f64, -exp.to(torch.int32))
    sat_count = int((torch.abs(scaled) > float(R1_INT8_MAX)).sum().item())
    q = torch.round(scaled)
    q = torch.clamp(q, min=-R1_INT8_MAX, max=R1_INT8_MAX).to(torch.int64)
    return q, sat_count


def quantize_bf16_pow2_grid(
    x: torch.Tensor,
    window_binades: int = 10,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Place BF16 row operands on a per-row power-of-2 grid (< 2^17 integer).

    x has shape [R, C]. Returns (grid_int64, grid_step_exp_i32, nonzero_mask).
    """
    x_bf16 = x.to(torch.bfloat16).to(torch.float64)
    amax = x_bf16.abs().amax(dim=-1)
    nonzero = amax > 0.0
    safe_amax = torch.where(nonzero, amax, torch.ones_like(amax))
    # Largest unbiased exponent in row: floor(log2(amax)).
    e_max = torch.floor(torch.log2(safe_amax)).to(torch.int32)
    # 7 mantissa bits + (window_binades - 1) binades keeps |q| < 2^17.
    shift_bits = 7 + max(1, window_binades - 1)
    step_exp = torch.where(nonzero, e_max - shift_bits, torch.zeros_like(e_max))
    scaled = torch.ldexp(x_bf16, -step_exp.unsqueeze(-1))
    q_int = torch.round(scaled).to(torch.int64)
    return q_int, step_exp, nonzero


def fwht(x: torch.Tensor) -> torch.Tensor:
    """Normalized Sylvester Walsh-Hadamard transform along the last dim."""
    d = x.shape[-1]
    if d <= 0 or (d & (d - 1)) != 0:
        raise ValueError(f"fwht requires power-of-2 last dim, got {d}")
    y = x.to(torch.float32)
    orig_shape = y.shape
    y = y.reshape(-1, d)
    h = 1
    while h < d:
        y = y.reshape(-1, d // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2).reshape(-1, d)
        h *= 2
    scale = 1.0 / math.sqrt(float(d))
    return (y * scale).reshape(orig_shape)


@dataclass
class StepTelemetry:
    """Per-step diagnostics collected across all K1 arms."""

    max_swiglu: float = 0.0
    saturation_counts: Dict[str, int] = field(default_factory=dict)
    total_quantized_elements: Dict[str, int] = field(default_factory=dict)
    grad_norm: float = 0.0
    clip_fired: bool = False
    adamw_update_rms: float = 0.0
    adamw_update_ratio_rms: float = 0.0
    max_scale_spread_binades: int = 0
    spread_over_13_events: int = 0

    def add_saturation(self, site: str, sat_count: int, numel: int) -> None:
        self.saturation_counts[site] = (
            self.saturation_counts.get(site, 0) + int(sat_count)
        )
        self.total_quantized_elements[site] = (
            self.total_quantized_elements.get(site, 0) + int(numel)
        )

    def add_spread(self, max_spread: int, over_13_count: int) -> None:
        if max_spread > self.max_scale_spread_binades:
            self.max_scale_spread_binades = int(max_spread)
        self.spread_over_13_events += int(over_13_count)

    def record_swiglu(self, max_val: float) -> None:
        if max_val > self.max_swiglu:
            self.max_swiglu = float(max_val)

    def total_saturation(self) -> int:
        return sum(self.saturation_counts.values())

    def to_dict(self) -> Dict[str, object]:
        return {
            "max_swiglu": self.max_swiglu,
            "grad_norm": self.grad_norm,
            "clip_fired": self.clip_fired,
            "adamw_update_rms": self.adamw_update_rms,
            "adamw_update_ratio_rms": self.adamw_update_ratio_rms,
            "max_scale_spread_binades": self.max_scale_spread_binades,
            "spread_over_13_events": self.spread_over_13_events,
            "saturation_total": self.total_saturation(),
            "saturation_by_site": dict(self.saturation_counts),
        }


def _tile_exponents_batched(
    x: torch.Tensor,
    block_rows: int,
    max_val: float,
    scale_geometry: str,
    scale_rule: str,
    static_exp: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute per-block power-of-2 exponents [B, M, B_K] and nonzero mask.

    x has shape [B, M, B_K, block_k].
    """
    b_dim, m_dim, b_k, _ = x.shape
    device = x.device
    if scale_rule == "static":
        exp = torch.full(
            (b_dim, m_dim, b_k),
            int(static_exp),
            dtype=torch.int32,
            device=device,
        )
        nz = x.abs().amax(dim=-1) > 0.0
        return exp, nz

    if scale_geometry == "per_tensor":
        amax = x.abs().amax().expand(b_dim, m_dim, b_k)
        exp, nz = compute_pow2_scale_exp(amax, max_val)
    elif block_rows == 1:
        amax = x.abs().amax(dim=-1)
        exp, nz = compute_pow2_scale_exp(amax, max_val)
    else:
        # 2D block tiling (e.g. 128x128 weights).
        pad_m = (block_rows - (m_dim % block_rows)) % block_rows
        if pad_m > 0:
            x_pad = torch.nn.functional.pad(x, (0, 0, 0, 0, 0, pad_m))
        else:
            x_pad = x
        n_rb = x_pad.shape[1] // block_rows
        grouped = x_pad.reshape(b_dim, n_rb, block_rows, b_k, -1)
        amax_blk = grouped.abs().amax(dim=(2, 4))
        exp_blk, nz_blk = compute_pow2_scale_exp(amax_blk, max_val)
        exp = exp_blk.repeat_interleave(block_rows, dim=1)[:, :m_dim, :]
        nz = nz_blk.repeat_interleave(block_rows, dim=1)[:, :m_dim, :]

    if scale_rule == "clamped_max_abs" and b_k > 1:
        # Floor each active tile scale to max_k - 6 (<= 12-binade product).
        neg_inf = torch.full_like(exp, -1_000_000)
        max_k = torch.where(nz, exp, neg_inf).amax(dim=-1, keepdim=True)
        exp = torch.where(nz, torch.maximum(exp, max_k - 6), exp)
    return exp, nz


def exact_quant_bmm(
    a: torch.Tensor,
    b: torch.Tensor,
    fmt: str,
    scale_geometry: str = "tile",
    scale_rule: str = "online_max_abs",
    tile_size: int = 128,
    a_block_rows: int = 1,
    b_block_rows: int = 128,
    static_a_exp: int = -5,
    static_b_exp: int = -8,
    out_dtype: torch.dtype = torch.bfloat16,
    bf16_grid_window: int = 10,
    ozaki_mode: str = "fast_f64",
    strict_spread_budget: bool = False,
    telemetry: Optional[StepTelemetry] = None,
    site: str = "linear",
) -> torch.Tensor:
    """Exact emulated batched matmul A @ B^T for K1-0..K1-6.

    A has shape [B, M, K], B has shape [B, N, K]. Returns float32 tensor
    holding exact values cast to out_dtype (BF16 or FP32).
    """
    b_dim, m_dim, k_dim = a.shape
    b_dim_b, n_dim, k_dim_b = b.shape
    if b_dim != b_dim_b or k_dim != k_dim_b:
        raise ValueError(
            f"Shape mismatch: A={tuple(a.shape)} vs B={tuple(b.shape)}"
        )
    if k_dim >= OZAKI_MAX_K:
        raise ValueError("OZAKI_K_TOO_LARGE")

    if fmt == "bf16":
        a_bf = a.to(torch.bfloat16).to(torch.float32)
        b_bf = b.to(torch.bfloat16).to(torch.float32)
        acc = torch.bmm(a_bf, b_bf.transpose(1, 2))
        if out_dtype == torch.bfloat16:
            return acc.to(torch.bfloat16).to(torch.float32)
        return acc.to(torch.float32)

    if fmt == "bf16_grid":
        a_q, a_exp, a_nz = quantize_bf16_pow2_grid(a, bf16_grid_window)
        b_q, b_exp, b_nz = quantize_bf16_pow2_grid(b, bf16_grid_window)
        p_int = ozaki_exact_bmm(a_q, b_q, mode=ozaki_mode)
        total_exp = a_exp.unsqueeze(2) + b_exp.unsqueeze(1)
        real_f64 = torch.ldexp(p_int.to(torch.float64), total_exp)
        real_f64 = torch.where(
            a_nz.unsqueeze(2) & b_nz.unsqueeze(1),
            real_f64,
            torch.zeros_like(real_f64),
        )
        if out_dtype == torch.bfloat16:
            return real_f64.to(torch.bfloat16).to(torch.float32)
        return real_f64.to(torch.float32)

    if fmt not in {"e4m3", "r1_int8"}:
        raise ValueError(f"Unsupported format: {fmt}")

    max_val = E4M3_MAX if fmt == "e4m3" else float(R1_INT8_MAX)
    extra_shift = 2 * E4M3_GRID_SHIFT if fmt == "e4m3" else 0

    if scale_geometry == "per_tensor" or k_dim <= tile_size:
        block_k = k_dim
        b_k = 1
        a_blk = a.unsqueeze(2)
        b_blk = b.unsqueeze(2)
    else:
        block_k = tile_size
        pad_k = (block_k - (k_dim % block_k)) % block_k
        a_use = torch.nn.functional.pad(a, (0, pad_k)) if pad_k > 0 else a
        b_use = torch.nn.functional.pad(b, (0, pad_k)) if pad_k > 0 else b
        b_k = a_use.shape[2] // block_k
        a_blk = a_use.reshape(b_dim, m_dim, b_k, block_k)
        b_blk = b_use.reshape(b_dim, n_dim, b_k, block_k)

    a_exp, a_nz = _tile_exponents_batched(
        a_blk, a_block_rows, max_val, scale_geometry, scale_rule, static_a_exp
    )
    b_exp, b_nz = _tile_exponents_batched(
        b_blk, b_block_rows, max_val, scale_geometry, scale_rule, static_b_exp
    )

    if fmt == "e4m3":
        a_scaled = torch.ldexp(a_blk.to(torch.float64), -a_exp.unsqueeze(-1))
        b_scaled = torch.ldexp(b_blk.to(torch.float64), -b_exp.unsqueeze(-1))
        _, a_q, sat_a = quantize_e4m3fn(a_scaled)
        _, b_q, sat_b = quantize_e4m3fn(b_scaled)
    else:
        a_q, sat_a = quantize_r1_int8(a_blk, a_exp.unsqueeze(-1))
        b_q, sat_b = quantize_r1_int8(b_blk, b_exp.unsqueeze(-1))

    if telemetry is not None:
        telemetry.add_saturation(site, sat_a + sat_b, a.numel() + b.numel())

    if b_k == 1:
        p_int = ozaki_exact_bmm(
            a_q[:, :, 0, :], b_q[:, :, 0, :], mode=ozaki_mode
        )
        total_exp = a_exp[:, :, 0].unsqueeze(2) + b_exp[:, :, 0].unsqueeze(1)
        real_f64 = torch.ldexp(
            p_int.to(torch.float64), total_exp - extra_shift
        )
        if out_dtype == torch.bfloat16:
            return real_f64.to(torch.bfloat16).to(torch.float32)
        return real_f64.to(torch.float32)

    # Multi-block accumulation along K with binade spread tracking.
    device = a.device
    inf_i32 = 1_000_000
    e_min = torch.full(
        (b_dim, m_dim, n_dim), inf_i32, dtype=torch.int32, device=device
    )
    e_max = torch.full(
        (b_dim, m_dim, n_dim), -inf_i32, dtype=torch.int32, device=device
    )
    has_active = torch.zeros(
        (b_dim, m_dim, n_dim), dtype=torch.bool, device=device
    )

    for bi in range(b_k):
        active_bi = a_nz[:, :, bi].unsqueeze(2) & b_nz[:, :, bi].unsqueeze(1)
        e_bi = a_exp[:, :, bi].unsqueeze(2) + b_exp[:, :, bi].unsqueeze(1)
        e_min = torch.where(active_bi, torch.minimum(e_min, e_bi), e_min)
        e_max = torch.where(active_bi, torch.maximum(e_max, e_bi), e_max)
        has_active = has_active | active_bi

    spread = torch.where(
        has_active, e_max - e_min, torch.zeros_like(e_min)
    )
    max_spread = int(spread.max().item()) if spread.numel() > 0 else 0
    over_13 = int((spread > SPREAD_BUDGET_BINADES).sum().item())

    if telemetry is not None:
        telemetry.add_spread(max_spread, over_13)

    enforce_budget = strict_spread_budget or (scale_rule == "clamped_max_abs")
    if enforce_budget and fmt == "e4m3":
        bits_needed = 35.62 + math.log2(max(1, k_dim)) + max_spread
        if bits_needed >= 62.0:
            raise ValueError("SCALE_SPREAD_EXCEEDS_62BIT_BUDGET")

    # Safe aligned int64 sum only when total sum stays strictly under 2^62.
    k_eff = b_k * block_k
    base_bits = 35.62 if fmt == "e4m3" else 14.0
    safe_shift_limit = max(
        0, int(math.floor(61.9 - base_bits - math.log2(max(1, k_eff))))
    )
    use_int64_aligned = max_spread <= safe_shift_limit
    if enforce_budget and not use_int64_aligned:
        raise ValueError("SCALE_SPREAD_EXCEEDS_62BIT_INT64_PATH")

    if use_int64_aligned:
        e_min_safe = torch.where(has_active, e_min, torch.zeros_like(e_min))
        acc_i64 = torch.zeros(
            (b_dim, m_dim, n_dim), dtype=torch.int64, device=device
        )
        for bi in range(b_k):
            p_bi = ozaki_exact_bmm(
                a_q[:, :, bi, :], b_q[:, :, bi, :], mode=ozaki_mode
            )
            e_bi = a_exp[:, :, bi].unsqueeze(2) + b_exp[:, :, bi].unsqueeze(1)
            shift = torch.clamp(e_bi - e_min_safe, min=0, max=safe_shift_limit)
            active_bi = (
                a_nz[:, :, bi].unsqueeze(2) & b_nz[:, :, bi].unsqueeze(1)
            )
            shifted = torch.where(
                active_bi,
                torch.bitwise_left_shift(p_bi, shift.to(torch.int64)),
                torch.zeros_like(p_bi),
            )
            acc_i64 = acc_i64 + shifted
        real_f64 = torch.ldexp(
            acc_i64.to(torch.float64), e_min_safe - extra_shift
        )
    else:
        acc_f64 = torch.zeros(
            (b_dim, m_dim, n_dim), dtype=torch.float64, device=device
        )
        for bi in range(b_k):
            p_bi = ozaki_exact_bmm(
                a_q[:, :, bi, :], b_q[:, :, bi, :], mode=ozaki_mode
            )
            e_bi = a_exp[:, :, bi].unsqueeze(2) + b_exp[:, :, bi].unsqueeze(1)
            active_bi = (
                a_nz[:, :, bi].unsqueeze(2) & b_nz[:, :, bi].unsqueeze(1)
            )
            term = torch.ldexp(p_bi.to(torch.float64), e_bi - extra_shift)
            acc_f64 = acc_f64 + torch.where(
                active_bi, term, torch.zeros_like(term)
            )
        real_f64 = acc_f64

    if out_dtype == torch.bfloat16:
        return real_f64.to(torch.bfloat16).to(torch.float32)
    return real_f64.to(torch.float32)


def exact_quant_matmul(
    a: torch.Tensor,
    b: torch.Tensor,
    fmt: str,
    scale_geometry: str = "tile",
    scale_rule: str = "online_max_abs",
    tile_size: int = 128,
    a_block_rows: int = 1,
    b_block_rows: int = 128,
    static_a_exp: int = -5,
    static_b_exp: int = -8,
    out_dtype: torch.dtype = torch.bfloat16,
    bf16_grid_window: int = 10,
    ozaki_mode: str = "fast_f64",
    strict_spread_budget: bool = False,
    telemetry: Optional[StepTelemetry] = None,
    site: str = "linear",
) -> torch.Tensor:
    """Exact emulated 2D matmul A @ B^T for K1-0..K1-6."""
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("exact_quant_matmul expects 2D matrices [M,K] and [N,K]")
    return exact_quant_bmm(
        a.unsqueeze(0),
        b.unsqueeze(0),
        fmt=fmt,
        scale_geometry=scale_geometry,
        scale_rule=scale_rule,
        tile_size=tile_size,
        a_block_rows=a_block_rows,
        b_block_rows=b_block_rows,
        static_a_exp=static_a_exp,
        static_b_exp=static_b_exp,
        out_dtype=out_dtype,
        bf16_grid_window=bf16_grid_window,
        ozaki_mode=ozaki_mode,
        strict_spread_budget=strict_spread_budget,
        telemetry=telemetry,
        site=site,
    ).squeeze(0)


def public_beta_pow(beta: float, step: int) -> float:
    """Deterministic FP32 beta^t via repeated IEEE-754 RNE multiplication."""
    if step < 1:
        raise ValueError(f"step must be >= 1, got {step}")
    b = torch.tensor(beta, dtype=torch.float32)
    acc = torch.tensor(1.0, dtype=torch.float32)
    for _ in range(step):
        acc = (acc * b).to(torch.float32)
    return float(acc.item())


def build_decay_mask(model: nn.Module) -> Dict[str, bool]:
    """Explicit weight-decay mask: False for embeddings and RMSNorm gains."""
    mask: Dict[str, bool] = {}
    for name, param in model.named_parameters():
        lname = name.lower()
        is_embed = ("tok_emb" in lname) or ("embed" in lname)
        is_norm = ("norm" in lname) or (param.ndim < 2)
        mask[name] = not (is_embed or is_norm)
    return mask


@torch.no_grad()
def exact_fp32_global_clip(
    named_params: Iterable[Tuple[str, nn.Parameter]],
    clip_norm: float,
) -> Tuple[float, bool]:
    """Deterministic FP32 global L2 gradient norm clipping."""
    params_list = [(n, p) for n, p in named_params if p.grad is not None]
    total_sq = 0.0
    for _, p in params_list:
        g = p.grad.to(torch.float32)
        total_sq += float((g * g).sum(dtype=torch.float64).item())
    total_sq_f32 = torch.tensor(total_sq, dtype=torch.float32)
    norm_f32 = torch.sqrt(total_sq_f32)
    grad_norm = float(norm_f32.item())
    if clip_norm > 0.0 and grad_norm > clip_norm:
        clip_t = torch.tensor(clip_norm, dtype=torch.float32)
        scale = float((clip_t / norm_f32).item())
        for _, p in params_list:
            p.grad.copy_((p.grad.to(torch.float32) * scale).to(p.grad.dtype))
        return grad_norm, True
    return grad_norm, False


class ExactFP32AdamW:
    """Exact FP32 AdamW optimizer with explicit decay mask and public beta^t."""

    def __init__(
        self,
        model: nn.Module,
        lr: float = 6e-4,
        betas: Tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.1,
        grad_clip: float = 1.0,
        decay_mask: Optional[Dict[str, bool]] = None,
    ) -> None:
        self.named_params: List[Tuple[str, nn.Parameter]] = list(
            model.named_parameters()
        )
        self.decay_mask = (
            decay_mask if decay_mask is not None else build_decay_mask(model)
        )
        self.lr = float(lr)
        self.beta1 = float(betas[0])
        self.beta2 = float(betas[1])
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.grad_clip = float(grad_clip)
        self.step_num: int = 0
        self.m: Dict[str, torch.Tensor] = {
            name: torch.zeros_like(p, dtype=torch.float32)
            for name, p in self.named_params
        }
        self.v: Dict[str, torch.Tensor] = {
            name: torch.zeros_like(p, dtype=torch.float32)
            for name, p in self.named_params
        }

    def zero_grad(self) -> None:
        for _, p in self.named_params:
            p.grad = None

    @torch.no_grad()
    def step(
        self,
        telemetry: Optional[StepTelemetry] = None,
    ) -> Tuple[float, bool, float, float]:
        """Clip gradients and apply 1 exact FP32 AdamW update."""
        grad_norm, clip_fired = exact_fp32_global_clip(
            self.named_params, self.grad_clip
        )
        self.step_num += 1
        t = self.step_num

        b1_pow = public_beta_pow(self.beta1, t)
        b2_pow = public_beta_pow(self.beta2, t)
        bc1 = float(
            (torch.tensor(1.0, dtype=torch.float32) - b1_pow).item()
        )
        bc2 = float(
            (torch.tensor(1.0, dtype=torch.float32) - b2_pow).item()
        )
        one_minus_b1 = float(
            (torch.tensor(1.0, dtype=torch.float32) - self.beta1).item()
        )
        one_minus_b2 = float(
            (torch.tensor(1.0, dtype=torch.float32) - self.beta2).item()
        )
        lr_f32 = float(torch.tensor(self.lr, dtype=torch.float32).item())
        eps_f32 = float(torch.tensor(self.eps, dtype=torch.float32).item())
        wd_factor = float(
            (
                torch.tensor(1.0, dtype=torch.float32)
                - torch.tensor(self.lr, dtype=torch.float32)
                * torch.tensor(self.weight_decay, dtype=torch.float32)
            ).item()
        )

        delta_sq = 0.0
        weight_sq = 0.0
        total_elems = 0

        for name, p in self.named_params:
            if p.grad is None:
                continue
            w = p.data.to(torch.float32)
            g = p.grad.to(torch.float32)
            m_prev = self.m[name]
            v_prev = self.v[name]

            m_new = (self.beta1 * m_prev + one_minus_b1 * g).to(torch.float32)
            v_new = (self.beta2 * v_prev + one_minus_b2 * (g * g)).to(
                torch.float32
            )
            self.m[name] = m_new
            self.v[name] = v_new

            m_hat = (m_new / bc1).to(torch.float32)
            v_hat = (v_new / bc2).to(torch.float32)
            denom = (torch.sqrt(v_hat) + eps_f32).to(torch.float32)
            adam_delta = (lr_f32 * (m_hat / denom)).to(torch.float32)

            if self.decay_mask.get(name, False):
                w_dec = (w * wd_factor).to(torch.float32)
            else:
                w_dec = w
            w_new = (w_dec - adam_delta).to(torch.float32)

            diff = w_new - w
            delta_sq += float((diff * diff).sum(dtype=torch.float64).item())
            weight_sq += float((w * w).sum(dtype=torch.float64).item())
            total_elems += w.numel()

            p.data.copy_(w_new.to(p.dtype))

        update_rms = math.sqrt(delta_sq / max(1, total_elems))
        weight_rms = math.sqrt(weight_sq / max(1, total_elems))
        update_ratio_rms = update_rms / max(weight_rms, 1e-12)

        if telemetry is not None:
            telemetry.grad_norm = grad_norm
            telemetry.clip_fired = clip_fired
            telemetry.adamw_update_rms = update_rms
            telemetry.adamw_update_ratio_rms = update_ratio_rms
        return grad_norm, clip_fired, update_rms, update_ratio_rms
