"""Clean-room B.3-Core exact training recipe emulator for K1-8 (lane B3-1a).

Author: Deepak Buddha

Integer-exact prover-forward emulation plus the declared B.3-Core E4M3
backward of TV_STAGE_B3_E4M3_BWD_SPEC (v2.2, v2.6, and v2.7)
for dense Llama 3.2-convention shapes such as Llama Nano 8M. Every GEMM operand
is an OCP E4M3FN code times a power-of-2 tile multiplier (or per-tensor scale
for weights in v2.6/v2.7), every contraction is exact in int64, and every
requantization is one RNE step. The spec leaves some forward tables to the
prover source; the readings used here are listed in DECLARED_INTERPRETATIONS
(v2.2) and DECLARED_INTERPRETATIONS_V26 (v2.6/v2.7) so the Rust twin can confirm or
refute each one.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

I64 = torch.int64
F64 = torch.float64

RECIPES = ("v2.2", "v2.6", "v2.7")
V26_FAMILY = ("v2.6", "v2.7")
E4M3_M0_MAX = 229_376  # 448 * 2^9
TOKEN_BLOCK = 128
FRAC = 14
K_RF = 14
F_GAMMA = 14
ROPE_FRAC = 14
P_FRAC = 24
SCALE_LO, SCALE_HI = -126, 126
WEIGHT_ST_LO, WEIGHT_ST_HI = -9, 126
FLOOR_SPAN = 6
SH_D, SH_C = 22, 14
LIMIT_62 = 1 << 62
CE_EXP_CFG = (8, 2, 12, 16)
ATTN_EXP_CFG = (8, 2, 12, 24)
SILU_IN_EXP = 0
RMS_EPS = 1e-5
ZERO_SH = {"res": 25, "l1": 25, "l2": 48, "l3": 60}
ZERO_SH_V26 = {"res": 24, "l1": 24, "l2": 48, "l3": 60}
GAMMA_WQ = 23
QCAP_N8 = (1 << 23) + 64
QCAP_DRMS_A = (1 << 24) - 2
UP_INT_LO, UP_INT_HI = -(1 << 39), (1 << 39)
OP_FRAC_LO, OP_FRAC_HI = 5, 16
HEAD_F_LO, HEAD_F_HI = 5, 35
ELIGIBLE_3L_SITES = ("N2", "N3", "N6", "N9", "N10", "N11", "N12")
FP32_ONE_BITS = 0x3F800000
NEG = -(1 << 40)

# Positive-control hook: when set to a cast site name, that site's first
# active tile exponent drifts by +1 bit (codes are re-rounded to match).
FAULT_SITE: Optional[str] = None

# Declared bit width of each cast input (1 limb = 24, 2 limbs = 48).
SITE_LIMB_BITS: Dict[str, int] = {
    **{s: 24 for s in ("L1", "L2", "L7", "L8", "L9", "L10", "L11", "L13",
                       "L20", "L21", "L22", "L23", "L24", "L25", "L26",
                       "L27", "L28", "L29", "L30", "L31", "H4", "H5", "H6",
                       "H7")},
    **{s: 48 for s in ("L3", "L4", "L5", "L6", "L14", "L15", "L16", "L17",
                       "L18", "L19", "H2", "H3")},
}

SITE_LIMB_BITS_V26: Dict[str, int] = {
    **{s: 24 for s in ("L1", "L2", "L8", "L9", "L10", "L11", "L13",
                       "L20", "L21", "L23", "L24", "L25", "L26",
                       "L27", "L28", "L29", "H4", "H6")},
    **{s: 48 for s in ("L3", "L4", "L5", "L6", "L14", "L15", "L16", "L17",
                       "L18", "L19", "H2", "H3")},
}

SITE_MAX_VAL_V26: Dict[str, int] = {
    **{s: (1 << 24) - 1 for s in SITE_LIMB_BITS_V26 if SITE_LIMB_BITS_V26[s] == 24},
    **{s: (1 << 48) - 1 for s in SITE_LIMB_BITS_V26 if SITE_LIMB_BITS_V26[s] == 48},
    "L13": 1 << 24,
    "L14": (1 << 48) + (1 << 30),
    "L15": (1 << 48) + (1 << 30),
}

DECLARED_INTERPRETATIONS: List[str] = [
    "I1 forward activations (residual x, normed, q, k, v, rope outputs, "
    "attention output, gate, up, h_op) are int64 on the fixed 2^-14 grid; "
    "each GEMM output is requantized to it by one RNE shift",
    "I2 rowscale u = floor(2^14 / sqrt(fl64(sum x^2) / (d 2^28) + 1e-5) + "
    "1/2) in IEEE float64; x_pre = RNE(u x / 2^14); gamma_fp32 -> (gsm, "
    "e_c) (GainDyadicSpec) -> per-vector W_q = 23 RNE normalizer -> "
    "(gamma_int, e_gamma) (identity at gamma = 1: 2^23 on 2^-23); forward "
    "normed = RNE(x_pre gamma_int 2^e_gamma) on 2^-14",
    "I3 RoPE: cos_int, sin_int = RNE(2^14 cos/sin(pos inv_freq)) from exact "
    "decimal Llama 3 scaled inv_freq; q_rot = RNE((q cos + rot_half(q) sin) "
    "/ 2^14); VJP g cos + rot_half^T(g sin) with no rounding",
    "I4 scores: E4M3 Q rows (1x64) times E4M3 K rows (1x64), requantized to "
    "frac 8 with 1/sqrt(64) folded in; delta = rowmax - s clamped to "
    "2^14 - 1; ev = TabExp24(lo) * [hi == 0] (ATTN_EXP_CFG {8, 2, 12, 24})",
    "I5 P_h = floor((2^24 ev + floor(D/2)) / D); PV uses E4M3 P_h rows "
    "(1x128 along keys) and E4M3 V^T rows (128x1 along keys)",
    "I6 CE: logits requantized to frac 8; CE_EXP_CFG {8, 2, 12, 16}: "
    "e = TabExp16(lo) * Z0(hi), lo = low 12 bits, hi = high 2 bits of "
    "delta clamped to 2^14 - 1",
    "I7 SiLU: gate is cast to unscaled OCP E4M3 (scale 2^0, saturating); "
    "silu and silu' are 256-entry E4M3 tables on that code; h_op = "
    "RNE(silu_m0 up / 2^9)",
    "I8 embedding lookup reads the Oracle-5 E4M3 tied matrix, requantized "
    "to frac 14 (gradient is straight-through to the FP32 master)",
    "I9 loss scale: mant = RNE(2^sh / n_tgt), sh = 23 + ceil(log2 n_tgt) "
    "(n_tgt = 255 gives sh = 31); dlogits = mant em (p - 2^24 onehot) on "
    "grid 2^-(24 + sh); em zeroes row S - 1 of every sequence",
    "I10 residual legs N5 and N16 enter e_blk with floor term e_in + 1 "
    "(sh_min = 1); their rows with sh >= 25 are exact zero",
    "I11 batch extension: 128-token blocks never cross a sequence; head "
    "floors (hd fl) for Q^T, K^T, V and gavn^T are per (sequence, head)",
    "I12 forward casts use the same clamped A17 rule as backward casts "
    "(per-row floor = max - 6, per-matrix weight floor = max - 6)",
    "I13 tied embedding: FP32 grad = fl32(CASTIN(g_dU) + CASTIN(g_emb_scat))",
    "I14 the 1-limb g_pre normalizers HN1b, N3b, N14b (N_gpre = gn "
    "gamma_int, e_in = e_blk_gn + e_gamma block-constant, W_q = 23) run on "
    "every step, so step 1 is the gamma = 1 case of the same path; the "
    "RMSNorm VJP then runs on e_blk_gpre - 14",
]

DECLARED_INTERPRETATIONS_V26: List[str] = [
    "V26-I1 frozen RMSNorm gains: all 17 gain vectors are validated exact "
    "FP32 1.0 (0x3F800000) with lr_gain = 0; HN1b, N3b, N14b, L7, L22, "
    "L30, L31, H5, H7 are retired, leaving 57 trainable weight matrices "
    "(8,650,752 params) and 0 gain gradients",
    "V26-I2 per-tensor weight scales s_T: each of the 57 weight matrices "
    "has one s_T = clamp(-e_max(W), -9, 126), e_W = -s_T, w_frac = 9 + s_T "
    "(LayerLeafFracs for 56 layer matrices, w_unemb_frac for tok_emb); "
    "all linear dgrads use degree-3 Theorem 2.1b with m0(c_W) and tile_mul=1",
    "V26-I3 forward bounded operands: each layer forms per-layer E4M3 "
    "n1_op (grid 2^-n1_op_frac, |n1_op| <= 229,376) and normed_op (grid "
    "2^-normed_op_frac, |normed_op| <= 229,376) via scale_exp_int on the "
    "2^-14 RMSNorm output; q/k/v use n1_op and gate/up use normed_op; "
    "up_int = normed_op @ W_up^T stays exact on up_frac = normed_op_frac "
    "+ w_up_frac and hop = RNE(silu * up_int / 2^(9 + up_frac - 14))",
    "V26-I4 head wide normed_final and HN0: forward keeps normed_final = "
    "uf * x_L exact on grid 2^-F (F = x_final_frac + final_rf_frac = 28 "
    "in [5, 35]) and unembeds n_lg = normed_final @ W_unemb^T on "
    "-(F + w_unemb_frac); HN0 runs fixed-shift RNE with sh0 = max(F - 12, 0), "
    "op_frac_f = min(F, 12), Qcap0 = 2^(op_frac_f + 5) <= 2^17 producing "
    "x_op_final for both HN2 and 1-limb H4 (x_op_final^T)",
    "V26-I5 normalizer v2.6: active-row Option (a) exact tie-to-even "
    "minimal e_blk_a followed by Option (b) cross-block floor "
    "e_blk = max(e_blk_a, e_blk_max - 6) over active blocks (0 on inactive "
    "blocks); residual passthrough N5/N16 flush at sh >= 24; N8 uses fixed "
    "sh = 24 tie-to-even with Qcap(N8) = 2^23 + 64 and tracks r_one/s_one ties",
    "V26-I6 N1b pre-normalizer: checks up_int in [-2^39, 2^39) (UpRange), "
    "normalizes gs = q_gh * up_int on e_blk_gh - up_frac with W_q = 23, "
    "then forms ga = q_gs * dsilu on e_blk_gs - 9 for L3/L4",
    "V27-I1 norm Qcap exponent uses min(max(62 - sh, 0), W_q) so every "
    "|N| < 2^62 has a valid shift, and N9/N10/N11 use 3-limb l3 (flush at "
    "sh >= 60)",
    "V26-I7 frozen-gamma RMSNorm VJP (N4 on normed_op, N15 on n1_op, HN2 "
    "on x_op_final): validates op_frac in [5, 15] (NormVjpFrac), Step A "
    "sh_d = 8 + op_frac with |d1| <= Qcap_A = 2^24 - 2, Step B sh_c = "
    "op_frac with 2-limb |coef2| <= 2^(48 - op_frac), aligned on e_blk - 14",
    "V26-I8 L16 gqp_dgrad is token-major 256 x (4 x 64) with B_k = 4 "
    "1x64 tiles and one shared per-token a_floor_gqp[s] across all 4 heads",
    "V26-I9 L24 (normed_wgrad) and L26 (n1_wgrad) retile the 1-limb bounded "
    "forward operands normed_op^T (-normed_op_frac) and n1_op^T (-n1_op_frac) "
    "matching the exact forward GEMM operands and the 0xB8 <= 24b 1-limb bound",
    "V26-I10 ShiftPair active range delta_b in [-8, 16] (1-limb, L13 accepts "
    "25-bit unsigned [0, 2^24]) and [-8, 40] (2-limb, L14/L15 accept "
    "|w| <= 2^48 + 2^30), sentinel 63 with inactive-tile zero check, and "
    "active-tile non-zero inv_vb invariant (amax > 0 iff nz = 1)",
    "V26-I11 RoPE, attention scores/softmax (ATTN_EXP_CFG {8,2,12,24}, "
    "P_h 2^-24), CE softmax (CE_EXP_CFG {8,2,12,16}), loss scale, batch "
    "head floors, and tied-embedding fl32(CASTIN(g_dU) + CASTIN(g_emb_scat)) "
    "match I3..I6, I9, I11, I13 of v2.2",
]


# ---------------------------------------------------------------------------
# Exact integer helpers.
# ---------------------------------------------------------------------------


def _t(x, like: torch.Tensor) -> torch.Tensor:
    return torch.as_tensor(x, dtype=I64, device=like.device)


def check_lt(x: torch.Tensor, bound: int, what: str) -> None:
    if x.numel() and int(x.abs().max()) >= bound:
        raise ValueError(f"BOUND_EXCEEDED {what}: max |x| >= {bound}")


def pow2_f64(n: torch.Tensor) -> torch.Tensor:
    """Exact float64 2^n for integer n in [-1022, 1023]."""
    n = n.to(I64)
    if n.numel() and (int(n.min()) < -1022 or int(n.max()) > 1023):
        raise ValueError("POW2_RANGE")
    return torch.bitwise_left_shift(n + 1023, 52).view(F64)


def bitlen(a: torch.Tensor) -> torch.Tensor:
    """Exact bit length of non-negative int64 values (bitlen(0) = 0)."""
    _, ex = torch.frexp(a.to(F64))
    bl = ex.to(I64)
    thr = torch.bitwise_left_shift(torch.ones_like(bl), (bl - 1).clamp(min=0))
    return torch.where((bl > 0) & (a < thr), bl - 1, bl)


def rne_shr(x: torch.Tensor, sh) -> torch.Tensor:
    """RNE(x / 2^sh) for int64 |x| < 2^62 and integer sh >= 0."""
    sh = _t(sh, x)
    s = sh.clamp(0, 62)
    a = x.abs()
    q = torch.bitwise_right_shift(a, s)
    rem = a - torch.bitwise_left_shift(q, s)
    half = torch.bitwise_left_shift(torch.ones_like(s), (s - 1).clamp(min=0))
    up = (s > 0) & ((rem > half) | ((rem == half) & ((q & 1) == 1)))
    q = q + up.to(I64)
    q = torch.where(sh >= 63, torch.zeros_like(q), q)
    return torch.where(x < 0, -q, q)


def rne_shift(x: torch.Tensor, s, what: str = "shift") -> torch.Tensor:
    """x * 2^-s with one RNE step when s > 0 and an exact shift otherwise."""
    s = _t(s, x)
    left = (-s).clamp(min=0)
    if bool((left > 0).any()):
        room = bitlen(x.abs()) + left
        if bool(((s < 0) & (room > 62)).any()):
            raise ValueError(f"BOUND_EXCEEDED {what}: left shift past 2^62")
    y = rne_shr(x, s.clamp(min=0))
    return torch.where(s < 0, torch.bitwise_left_shift(x, left), y)


def round_half_up_div(num: torch.Tensor, den: torch.Tensor) -> torch.Tensor:
    """floor((num + floor(den / 2)) / den) for num >= 0, den >= 1."""
    return torch.div(num + torch.div(den, 2, rounding_mode="floor"), den,
                     rounding_mode="floor")


# ---------------------------------------------------------------------------
# OCP E4M3FN codebook and exact quantizers.
# ---------------------------------------------------------------------------


def _e4m3_nonneg_m0() -> List[int]:
    out = []
    for code in range(127):
        exp, man = (code >> 3) & 0xF, code & 0x7
        out.append(man if exp == 0 else (8 + man) << (exp - 1))
    return out


E4M3_NONNEG_M0: List[int] = _e4m3_nonneg_m0()
_M0_TABLE_CACHE: Dict[torch.device, torch.Tensor] = {}


def _m0_table(device: torch.device) -> torch.Tensor:
    t = _M0_TABLE_CACHE.get(device)
    if t is None:
        t = torch.tensor(E4M3_NONNEG_M0, dtype=I64, device=device)
        _M0_TABLE_CACHE[device] = t
    return t


def code_from_m0(m0: torch.Tensor) -> torch.Tensor:
    """OCP E4M3FN bit pattern of an exact 2^-9-grid value (single zero)."""
    tab = _m0_table(m0.device)
    a = m0.abs()
    idx = torch.searchsorted(tab, a.contiguous())
    if not torch.equal(tab[idx.clamp(max=126)], a):
        raise ValueError("NOT_E4M3_VALUE")
    return (idx + 128 * (m0 < 0).to(I64)).to(torch.uint8)


def m0_from_code(code: torch.Tensor) -> torch.Tensor:
    c = code.to(I64)
    mag = _m0_table(code.device)[(c & 0x7F).clamp(max=126)]
    return torch.where((c & 0x80) != 0, -mag, mag)


def e4m3_from_int(w: torch.Tensor, delta_b: torch.Tensor) -> Tuple[torch.Tensor, int]:
    """m0 = 2^9 * E4M3_RNE(w * 2^-delta_b), saturating at 448."""
    a = w.abs()
    bl = bitlen(a)
    huge = (a > 0) & ((bl - 1 - delta_b) >= 9)
    k = (bl + 5 - delta_b).clamp(min=0)
    r = delta_b + k - 9
    q = torch.where(r > 0, rne_shr(a, r.clamp(min=0)),
                    torch.bitwise_left_shift(a, (-r).clamp(0, 62)))
    m0 = torch.bitwise_left_shift(q, k.clamp(max=20))
    sat = huge | (m0 > E4M3_M0_MAX)
    m0 = torch.where(sat, torch.full_like(m0, E4M3_M0_MAX), m0)
    return torch.where(w < 0, -m0, m0), int(sat.sum())


def e4m3_from_f64(v: torch.Tensor) -> torch.Tensor:
    """m0 = 2^9 * E4M3_RNE(v) for exact float64 |v| <= 448."""
    _, ex = torch.frexp(v)
    sp = (ex.to(I64) - 4).clamp(min=-9)
    q = torch.round(v * pow2_f64(-sp)).to(I64)
    return torch.bitwise_left_shift(q, sp + 9)


def e4m3_from_f64_sat(v: torch.Tensor) -> Tuple[torch.Tensor, int]:
    """m0 = 2^9 * E4M3_RNE(v) with OCP saturation at +-448."""
    sat = v.abs() > 448.0
    vc = v.clamp(-448.0, 448.0)
    m0 = e4m3_from_f64(vc)
    over = m0.abs() > E4M3_M0_MAX
    sat = sat | over
    m0 = torch.where(sat, torch.where(v < 0, -E4M3_M0_MAX, E4M3_M0_MAX), m0)
    return m0, int(sat.sum())


def scale_exp_int(amax: torch.Tensor, g: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """clamp(ceil(log2(amax 2^g / 448)), -126, 126) for int amax, exactly."""
    nz = amax > 0
    t0 = bitlen(amax) - 9
    c448 = torch.full_like(amax, 448)
    ok_pos = amax <= torch.bitwise_left_shift(c448, t0.clamp(0, 53))
    ok_neg = torch.bitwise_left_shift(amax, (-t0).clamp(0, 9)) <= 448
    t = t0 + (~torch.where(t0 >= 0, ok_pos, ok_neg)).to(I64)
    e = (g + t).clamp(SCALE_LO, SCALE_HI)
    return torch.where(nz, e, torch.zeros_like(e)), nz


def scale_exp_f64(amax: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    nz = amax > 0
    _, ex = torch.frexp(amax)
    t0 = ex.to(I64) - 9
    t = t0 + (amax > 448.0 * pow2_f64(t0)).to(I64)
    t = t.clamp(SCALE_LO, SCALE_HI)
    return torch.where(nz, t, torch.zeros_like(t)), nz


def castin_fp32(n: torch.Tensor, e: torch.Tensor) -> Tuple[torch.Tensor, int]:
    """Single-rounding FP32 RNE of n * 2^e (|n| < 2^62), gradual underflow."""
    check_lt(n, LIMIT_62, "CASTIN")
    e = torch.broadcast_to(_t(e, n), n.shape)
    a = n.abs()
    bl = bitlen(a)
    lsb = torch.maximum(e + bl - 24, torch.full_like(e, -149))
    sh = (lsb - e).clamp(min=0)
    m = rne_shr(a, sh)
    top = e + sh + bitlen(m)
    if bool(((m > 0) & (top > 128)).any()):
        raise ValueError("CASTIN_FP32_OVERFLOW")
    expo = torch.where(m > 0, e + sh, torch.zeros_like(e))
    val = (m.to(F64) * pow2_f64(expo)).to(torch.float32)
    val = torch.where(n < 0, -val, val)
    subn = int(((m > 0) & (e + sh + bitlen(m) - 1 < -126)).sum())
    return val, subn


# ---------------------------------------------------------------------------
# Exact decimal tables (identical on every platform).
# ---------------------------------------------------------------------------


def _dec_pi() -> Decimal:
    with localcontext() as ctx:
        ctx.prec += 2
        three = Decimal(3)
        lasts, t, s, n, na, d, da = 0, three, three, 1, 0, 0, 24
        while s != lasts:
            lasts = s
            n, na = n + na, na + 8
            d, da = d + da, da + 32
            t = (t * n) / d
            s += t
    return +s


def _dec_cos_sin(x: Decimal, two_pi: Decimal) -> Tuple[Decimal, Decimal]:
    x = x - two_pi * (x / two_pi).to_integral_value(rounding=ROUND_HALF_EVEN)
    cos_s, sin_s = Decimal(1), x
    term_c, term_s = Decimal(1), x
    i = 0
    while True:
        i += 2
        term_c = -term_c * x * x / (i * (i - 1))
        term_s = -term_s * x * x / ((i + 1) * i)
        if term_c == 0 and term_s == 0:
            break
        nc, ns = cos_s + term_c, sin_s + term_s
        if nc == cos_s and ns == sin_s:
            break
        cos_s, sin_s = nc, ns
    return cos_s, sin_s


def _to_int_rne(v: Decimal) -> int:
    return int(v.to_integral_value(rounding=ROUND_HALF_EVEN))


@lru_cache(maxsize=None)
def exp_table(in_frac: int, lo_bits: int, out_frac: int) -> Tuple[int, ...]:
    """TabExp(lo) = RNE(2^out_frac exp(-lo / 2^in_frac)), lo < 2^lo_bits."""
    with localcontext() as ctx:
        ctx.prec = 60
        scale = Decimal(2) ** out_frac
        step = Decimal(2) ** in_frac
        return tuple(_to_int_rne((Decimal(-lo) / step).exp() * scale)
                     for lo in range(1 << lo_bits))


@lru_cache(maxsize=None)
def rope_tables(seq_len: int, head_dim: int, theta: float, factor: float,
                low_ff: float, high_ff: float, orig_ctx: int
                ) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """Exact decimal Llama 3 RoPE cos/sin tables on the 2^-14 grid."""
    with localcontext() as ctx:
        ctx.prec = 60
        pi = _dec_pi()
        two_pi = 2 * pi
        half = head_dim // 2
        ln_theta = Decimal(repr(theta)).ln()
        inv = []
        low_wl = Decimal(orig_ctx) / Decimal(repr(low_ff))
        high_wl = Decimal(orig_ctx) / Decimal(repr(high_ff))
        for i in range(half):
            f = (-(Decimal(2 * i) / Decimal(head_dim)) * ln_theta).exp()
            wl = two_pi / f
            scaled = f / Decimal(repr(factor))
            if wl < high_wl:
                out = f
            elif wl > low_wl:
                out = scaled
            else:
                smooth = (Decimal(orig_ctx) / wl - Decimal(repr(low_ff))) / (
                    Decimal(repr(high_ff)) - Decimal(repr(low_ff)))
                out = (1 - smooth) * scaled + smooth * f
            inv.append(out)
        scale = Decimal(2) ** ROPE_FRAC
        cos_t: List[int] = []
        sin_t: List[int] = []
        for pos in range(seq_len):
            row_c, row_s = [], []
            for i in range(half):
                c, s = _dec_cos_sin(Decimal(pos) * inv[i], two_pi)
                row_c.append(_to_int_rne(c * scale))
                row_s.append(_to_int_rne(s * scale))
            cos_t.extend(row_c + row_c)
            sin_t.extend(row_s + row_s)
    return tuple(cos_t), tuple(sin_t)


def _dec_e4m3_m0(v: Decimal) -> int:
    """2^9 * E4M3_RNE(v) for a decimal value, saturating, ties to even."""
    neg = v < 0
    a = abs(v) * 512
    vals = E4M3_NONNEG_M0
    if a >= vals[-1]:
        return -vals[-1] if neg else vals[-1]
    lo, hi = 0, len(vals) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if vals[mid] <= a:
            lo = mid
        else:
            hi = mid
    d_lo, d_hi = a - vals[lo], vals[hi] - a
    idx = lo if d_lo < d_hi else hi if d_hi < d_lo else (lo if lo % 2 == 0 else hi)
    return -vals[idx] if neg else vals[idx]


@lru_cache(maxsize=None)
def silu_tables() -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """256-entry E4M3 tables silu(x) and silu'(x) indexed by the E4M3 code."""
    with localcontext() as ctx:
        ctx.prec = 60
        silu_t, dsilu_t = [0] * 256, [0] * 256
        for code in range(256):
            mag = code & 0x7F
            if mag > 126:
                continue
            x = Decimal(E4M3_NONNEG_M0[mag]) / 512
            if code & 0x80:
                x = -x
            sig = 1 / (1 + (-x).exp())
            silu_t[code] = _dec_e4m3_m0(x * sig)
            dsilu_t[code] = _dec_e4m3_m0(sig * (1 + x * (1 - sig)))
    return tuple(silu_t), tuple(dsilu_t)


# ---------------------------------------------------------------------------
# Telemetry.
# ---------------------------------------------------------------------------


@dataclass
class B3Telemetry:
    cnt_q_eq_pos_qcap: int = 0
    cnt_gout_sh_gt_24: int = 0
    cnt_sum_ph_gt_2p24: int = 0
    cnt_delta_b_at_min126: int = 0
    saturations: int = 0
    peak_spread: int = 0
    over13: int = 0
    max_grad_n_bits: int = 0
    max_grad_n: int = 0
    max_grad_n_tensor: str = ""
    n_grad_tensors: int = 0
    n_grad_elems: int = 0
    grad_n_violations: int = 0
    flush_lossy_rows: int = 0
    castin_subnormal: int = 0
    max_swiglu: float = 0.0
    site_max_bits: Dict[str, int] = field(default_factory=dict)
    limb_overflow: Dict[str, int] = field(default_factory=dict)
    # v2.6 counters (Section 5.2).
    cnt_xfl_tight: int = 0
    cnt_n8_tie: int = 0
    cnt_l13_ph_eq_2p24: int = 0
    max_up_int: int = 0
    max_log2_up_int: float = 0.0
    head_F: int = 0
    head_op_frac_f: int = 0
    max_abs_x_op_final: int = 0
    op_frac_by_site: Dict[str, int] = field(default_factory=dict)
    op_frac_min: int = 0
    op_frac_max: int = 0
    cnt_2l_flush: Dict[str, int] = field(default_factory=dict)
    cnt_2l_flush_lossy: Dict[str, int] = field(default_factory=dict)

    def site_bits(self, site: str, bits: int, tiles_over: int) -> None:
        self.site_max_bits[site] = max(self.site_max_bits.get(site, 0), bits)
        if tiles_over:
            self.limb_overflow[site] = self.limb_overflow.get(site, 0) + tiles_over

    def record_op_frac(self, site: str, op_frac: int) -> None:
        self.op_frac_by_site[site] = op_frac
        if self.op_frac_min == 0 or op_frac < self.op_frac_min:
            self.op_frac_min = op_frac
        if op_frac > self.op_frac_max:
            self.op_frac_max = op_frac

    def record_up_int(self, mx: int) -> None:
        if mx > self.max_up_int:
            self.max_up_int = mx
            self.max_log2_up_int = math.log2(mx) if mx > 0 else 0.0

    def merge(self, o: "B3Telemetry") -> None:
        for k in ("cnt_q_eq_pos_qcap", "cnt_gout_sh_gt_24",
                  "cnt_sum_ph_gt_2p24", "cnt_delta_b_at_min126",
                  "saturations", "over13", "grad_n_violations",
                  "flush_lossy_rows", "castin_subnormal",
                  "cnt_xfl_tight", "cnt_n8_tie", "cnt_l13_ph_eq_2p24"):
            setattr(self, k, getattr(self, k) + getattr(o, k))
        self.peak_spread = max(self.peak_spread, o.peak_spread)
        self.max_grad_n_bits = max(self.max_grad_n_bits, o.max_grad_n_bits)
        if o.max_grad_n > self.max_grad_n:
            self.max_grad_n, self.max_grad_n_tensor = o.max_grad_n, o.max_grad_n_tensor
        self.n_grad_tensors = max(self.n_grad_tensors, o.n_grad_tensors)
        self.n_grad_elems = max(self.n_grad_elems, o.n_grad_elems)
        self.max_swiglu = max(self.max_swiglu, o.max_swiglu)
        self.record_up_int(o.max_up_int)
        if o.head_F:
            self.head_F = o.head_F
        if o.head_op_frac_f:
            self.head_op_frac_f = o.head_op_frac_f
        self.max_abs_x_op_final = max(self.max_abs_x_op_final, o.max_abs_x_op_final)
        for s, f_val in o.op_frac_by_site.items():
            self.record_op_frac(s, f_val)
        for s, b in o.site_max_bits.items():
            self.site_max_bits[s] = max(self.site_max_bits.get(s, 0), b)
        for s, c in o.limb_overflow.items():
            self.limb_overflow[s] = self.limb_overflow.get(s, 0) + c
        for s, c in o.cnt_2l_flush.items():
            self.cnt_2l_flush[s] = self.cnt_2l_flush.get(s, 0) + c
        for s, c in o.cnt_2l_flush_lossy.items():
            self.cnt_2l_flush_lossy[s] = self.cnt_2l_flush_lossy.get(s, 0) + c

    def to_dict(self) -> Dict[str, object]:
        return {k: (dict(v) if isinstance(v, dict) else v)
                for k, v in self.__dict__.items()}


# ---------------------------------------------------------------------------
# Clamped A17 casts (weights and activations).
# ---------------------------------------------------------------------------


@dataclass
class WCast:
    m0: torch.Tensor
    e: torch.Tensor
    nz: torch.Tensor
    floor: int
    tm: torch.Tensor
    tr: int
    tc: int
    spread: int
    s_t: Optional[int] = None
    w_frac: Optional[int] = None

    def tm_full(self) -> torch.Tensor:
        return self.tm.repeat_interleave(self.tr, 0).repeat_interleave(self.tc, 1)

    def sc(self) -> torch.Tensor:
        return self.m0 * self.tm_full()


def cast_weight(w: torch.Tensor, per_tensor: bool = False,
                tel: Optional[B3Telemetry] = None) -> WCast:
    """Oracle-5 E4M3 weight cast: 128x128 tiles (v2.2) or per-tensor s_T (v2.6)."""
    r, c = w.shape
    tr, tc = min(128, r), min(128, c)
    w64 = w.detach().to(F64)
    amax = w64.abs().reshape(r // tr, tr, c // tc, tc).amax(dim=(1, 3))
    e_raw, nz = scale_exp_f64(amax)
    if not bool(nz.any()):
        raise ValueError("ALL_ZERO_WEIGHT")
    e_max = int(e_raw[nz].max())
    if per_tensor:
        s_t = max(WEIGHT_ST_LO, min(WEIGHT_ST_HI, -e_max))
        e_w = -s_t
        e = torch.where(nz, torch.full_like(e_raw, e_w), torch.zeros_like(e_raw))
        tm = torch.where(nz, torch.ones_like(e_raw), torch.zeros_like(e_raw))
        m0, sat = e4m3_from_f64_sat(w64 * pow2_f64(_t(-e_w, e_raw)))
        if tel is not None:
            tel.saturations += sat
        check_lt(m0, E4M3_M0_MAX + 1, "WEIGHT_M0")
        return WCast(m0, e, nz, e_w, tm, tr, tc, 0, s_t=s_t, w_frac=9 + s_t)
    floor = e_max - FLOOR_SPAN
    e = torch.where(nz, torch.clamp(e_raw, min=floor), torch.zeros_like(e_raw))
    tm = torch.where(nz, torch.bitwise_left_shift(torch.ones_like(e), (e - floor).clamp(min=0)),
                     torch.zeros_like(e))
    e_full = e.repeat_interleave(tr, 0).repeat_interleave(tc, 1)
    m0 = e4m3_from_f64(w64 * pow2_f64(-e_full))
    check_lt(m0, E4M3_M0_MAX + 1, "WEIGHT_M0")
    spread = int(e[nz].max() - e[nz].min())
    return WCast(m0, e, nz, floor, tm, tr, tc, spread)


@dataclass
class ACast:
    m0: torch.Tensor
    e: torch.Tensor
    nz: torch.Tensor
    floor: torch.Tensor
    tm: torch.Tensor
    g: torch.Tensor
    tile: int
    site: str
    spread: int

    @property
    def row_nz(self) -> torch.Tensor:
        return self.nz.any(-1)

    def sc(self) -> torch.Tensor:
        return self.m0 * self.tm.repeat_interleave(self.tile, -1)


def cast_act(x: torch.Tensor, g, tile: int, group: str, site: str,
             tel: Optional[B3Telemetry], recipe: str = "v2.2") -> ACast:
    """Clamped A17 E4M3 cast of int64 x[..., R, K] on tile grid 2^g.

    Tiles run along the last axis. group 'row' floors each row at its active
    max - 6; group 'all' floors the last two axes together (weight-like or
    per-head operand). g broadcasts to [..., R, K / tile].
    """
    *lead, r, k = x.shape
    if k % tile:
        raise ValueError(f"TILE_MISMATCH {site}")
    bk = k // tile
    amax = x.abs().reshape(*lead, r, bk, tile).amax(-1)
    g = torch.broadcast_to(_t(g, x), amax.shape)
    e_raw, nz = scale_exp_int(amax, g)
    masked = torch.where(nz, e_raw, torch.full_like(e_raw, NEG))
    if group == "row":
        e_max = masked.amax(-1)
    elif group == "all":
        e_max = masked.amax(dim=(-2, -1), keepdim=True).squeeze(-1).expand(*lead, r)
    else:
        raise ValueError(group)
    has = e_max > NEG // 2
    floor = torch.where(has, e_max - FLOOR_SPAN, torch.zeros_like(e_max))
    e = torch.where(nz, torch.maximum(e_raw, floor.unsqueeze(-1)), torch.zeros_like(e_raw))
    if FAULT_SITE is not None and site == FAULT_SITE and bool(nz.any()):
        flat = e.reshape(-1)
        first = int(torch.nonzero(nz.reshape(-1))[0])
        fl = floor.unsqueeze(-1).expand_as(e).reshape(-1)
        flat[first] += 1 if int(flat[first] - fl[first]) < FLOOR_SPAN else -1
    rel = (e - floor.unsqueeze(-1)).clamp(min=0)
    tm = torch.where(nz, torch.bitwise_left_shift(torch.ones_like(e), rel), torch.zeros_like(e))
    delta = e - g
    if recipe in V26_FAMILY:
        if bool((nz & (amax <= 0)).any()) or bool(((~nz) & (amax != 0)).any()):
            raise ValueError(f"CastActiveNonZero {site}")
        base = site.split(".")[-1]
        lim26 = SITE_LIMB_BITS_V26.get(base)
        if lim26 is not None and bool(nz.any()):
            d_hi = 16 if lim26 == 24 else 40
            d_act = delta[nz]
            if int(d_act.min()) < -8 or int(d_act.max()) > d_hi:
                raise ValueError(
                    f"ShiftPairLookup {site}: delta_b in [{int(d_act.min())}, {int(d_act.max())}] "
                    f"outside [-8, {d_hi}]"
                )
    m0, sat = e4m3_from_int(x, delta.repeat_interleave(tile, -1))
    m0 = torch.where(nz.repeat_interleave(tile, -1), m0, torch.zeros_like(m0))
    rel_act = torch.where(nz, e - floor.unsqueeze(-1), torch.zeros_like(e))
    if bool(((rel_act < 0) | (rel_act > FLOOR_SPAN)).any()):
        raise ValueError(f"A17_FLOOR_SPREAD {site}")
    rn = nz.any(-1)
    if bool(rn.any()):
        hi = torch.where(nz, e, torch.full_like(e, NEG)).amax(-1)
        lo = torch.where(nz, e, torch.full_like(e, -NEG)).amin(-1)
        spread = int((hi - lo)[rn].max())
    else:
        spread = 0
    if tel is not None:
        tel.saturations += sat
        tel.cnt_delta_b_at_min126 += int((nz & (e == SCALE_LO) & (g > -118)).sum())
        bits = bitlen(amax)
        base = site.split(".")[-1]
        if recipe in V26_FAMILY:
            max_v = SITE_MAX_VAL_V26.get(base)
            over = int((amax > max_v).sum()) if max_v is not None else 0
            if base == "L13":
                tel.cnt_l13_ph_eq_2p24 += int((x == (1 << P_FRAC)).sum())
        else:
            lim = SITE_LIMB_BITS.get(base)
            over = int((bits > lim).sum()) if lim is not None else 0
        tel.site_bits(site, int(bits.max()) if bits.numel() else 0, over)
    return ACast(m0, e, nz, floor, tm, g, tile, site, spread)


def gemm(ca, cb, tel: Optional[B3Telemetry]) -> torch.Tensor:
    """Exact N = A_scaled @ B_scaled^T for two casts (A: [..., M, K])."""
    a = ca.sc() if not isinstance(ca, torch.Tensor) else ca
    b = cb.sc() if not isinstance(cb, torch.Tensor) else cb
    n = exact_mm(a, b)
    if tel is not None:
        sa = getattr(ca, "spread", 0)
        sb = getattr(cb, "spread", 0)
        tel.peak_spread = max(tel.peak_spread, sa + sb)
        tel.over13 += int(sa + sb > 13)
    return n


def exact_mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact int64 a @ b^T for |a|, |b| < 2^24 and K < 2^17 via 2 FP64 GEMMs."""
    check_lt(a, 1 << 24, "GEMM_A")
    check_lt(b, 1 << 24, "GEMM_B")
    if a.shape[-1] >= (1 << 17):
        raise ValueError("GEMM_K_TOO_LARGE")
    a_lo = torch.bitwise_and(a, 4095)
    a_hi = torch.bitwise_right_shift(a, 12)
    bt = b.to(F64).transpose(-1, -2)
    hi = torch.matmul(a_hi.to(F64), bt)
    lo = torch.matmul(a_lo.to(F64), bt)
    out = hi.to(I64) * 4096 + lo.to(I64)
    check_lt(out, LIMIT_62, "GEMM_OUT")
    return out


def exact_mm_wide(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact int64 a @ b^T for |a| < 2^36, |b| < 2^18, K < 2^17 via 3 limbs."""
    check_lt(a, 1 << 36, "GEMM_WIDE_A")
    check_lt(b, 1 << 18, "GEMM_WIDE_B")
    if a.shape[-1] >= (1 << 17):
        raise ValueError("GEMM_K_TOO_LARGE")
    a0 = torch.bitwise_and(a, 4095)
    a1 = torch.bitwise_and(torch.bitwise_right_shift(a, 12), 4095)
    a2 = torch.bitwise_right_shift(a, 24)
    bt = b.to(F64).transpose(-1, -2)
    m2 = torch.matmul(a2.to(F64), bt).to(I64)
    m1 = torch.matmul(a1.to(F64), bt).to(I64)
    m0 = torch.matmul(a0.to(F64), bt).to(I64)
    out = (m2 << 24) + (m1 << 12) + m0
    check_lt(out, LIMIT_62, "GEMM_WIDE_OUT")
    return out


# ---------------------------------------------------------------------------
# Per-128-token-block RNE normalizer (HN0..HN2, N1..N16, N1b).
# ---------------------------------------------------------------------------


@dataclass
class Leg:
    n: torch.Tensor      # [B, H, S, C] int64
    e_in: torch.Tensor   # [B, H, S]
    nz: torch.Tensor     # [B, H, S] bool (row_nz_in)
    mode: str            # 'l2', 'l3' or 'res'
    sh_min: int = 0
    name: str = ""


def blocks_to_rows(e_blk: torch.Tensor) -> torch.Tensor:
    """[B, NB] block values to [B, 1, S] row values."""
    return e_blk.repeat_interleave(TOKEN_BLOCK, dim=1).unsqueeze(1)


def block_norm(legs: List[Leg], w_q: int, site: str, tel: Optional[B3Telemetry],
               recipe: str = "v2.2"
               ) -> Tuple[List[torch.Tensor], torch.Tensor, torch.Tensor]:
    """Shared-e_blk active-row RNE normalization; returns (q per leg, e_blk, blk_nz)."""
    if recipe not in RECIPES:
        raise ValueError(f"UNKNOWN_RECIPE {recipe}")
    bsz, _, s, _ = legs[0].n.shape
    nb = s // TOKEN_BLOCK
    if recipe == "v2.2":
        tmax = None
        for lg in legs:
            if bool((lg.n[~lg.nz] != 0).any()):
                raise ValueError(f"INACTIVE_ROW_NONZERO {site}")
            check_lt(lg.n, LIMIT_62, f"NORM_LIMIT_62 {site}")
            rowmax = lg.n.abs().amax(-1)
            clog = bitlen((rowmax - 1).clamp(min=0))
            t1 = torch.where(lg.nz & (rowmax > 0), lg.e_in + clog - w_q, torch.full_like(rowmax, NEG))
            t2 = torch.where(lg.nz, lg.e_in + lg.sh_min, torch.full_like(rowmax, NEG))
            t = torch.maximum(t1, t2)
            h = t.shape[1]
            tb = t.reshape(bsz, h, nb, TOKEN_BLOCK).amax(dim=(1, 3))
            tmax = tb if tmax is None else torch.maximum(tmax, tb)
        blk_nz = tmax > NEG // 2
        e_blk = torch.where(blk_nz, tmax, torch.zeros_like(tmax))
        rows = blocks_to_rows(e_blk)
        outs: List[torch.Tensor] = []
        tight = torch.zeros_like(blk_nz)
        for lg in legs:
            sh = torch.where(lg.nz, rows - lg.e_in, torch.full_like(lg.e_in, 63))
            if bool((sh[lg.nz] < lg.sh_min).any()):
                raise ValueError(f"NORM_SH_BELOW_MIN {site}")
            zero_row = sh >= ZERO_SH[lg.mode]
            q_full = rne_shr(lg.n, sh.unsqueeze(-1))
            q = torch.where(zero_row.unsqueeze(-1), torch.zeros_like(q_full), q_full)
            qcap_exp = torch.clamp(torch.clamp(62 - sh, min=0), max=w_q)
            qcap = torch.where(zero_row, torch.zeros_like(sh),
                               torch.bitwise_left_shift(torch.ones_like(sh), qcap_exp))
            if bool((q.abs() > qcap.unsqueeze(-1)).any()):
                raise ValueError(f"NORM_QCAP {site}")
            big = (q.abs() >= (1 << (w_q - 1))).any(-1) | (lg.nz & (sh == lg.sh_min))
            hb = big.shape[1]
            tight |= big.reshape(bsz, hb, nb, TOKEN_BLOCK).any(dim=3).any(dim=1)
            if tel is not None:
                tel.cnt_q_eq_pos_qcap += int((q == (1 << w_q)).sum())
                if lg.mode == "res":
                    tel.cnt_gout_sh_gt_24 += int((lg.nz & (sh > 24)).sum())
                else:
                    lossy = zero_row & lg.nz & (q_full != 0).any(-1)
                    tel.flush_lossy_rows += int(lossy.sum())
            outs.append(q)
        if bool((blk_nz & ~tight).any()):
            raise ValueError(f"NORM_NOT_TIGHT {site}")
        return outs, e_blk, blk_nz

    # v2.6/v2.7: exact tie-to-even Option (a) + Option (b) cross-block floor.
    tmax = None
    has_active = torch.zeros((bsz, nb), dtype=torch.bool, device=legs[0].n.device)
    for lg in legs:
        if bool((lg.n[~lg.nz] != 0).any()):
            raise ValueError(f"INACTIVE_ROW_NONZERO {site}")
        check_lt(lg.n, LIMIT_62, f"NORM_LIMIT_62 {site}")
        rowmax = lg.n.abs().amax(-1)
        clog = bitlen((rowmax - 1).clamp(min=0))
        sh0 = torch.where(rowmax > 0, (clog - w_q).clamp(min=lg.sh_min),
                          torch.full_like(rowmax, lg.sh_min))
        sh_prev = (sh0 - 1).clamp(min=0)
        can_prev = lg.nz & (rowmax > 0) & (sh0 > lg.sh_min) & (sh0 >= 2)
        q_prev = rne_shr(rowmax, sh_prev)
        qcap_prev = torch.bitwise_left_shift(
            torch.ones_like(sh_prev),
            torch.clamp(torch.clamp(62 - sh_prev, min=0), max=w_q),
        )
        sh_a = torch.where(can_prev & (q_prev <= qcap_prev), sh_prev, sh0)
        q_cur = rne_shr(rowmax, sh_a)
        qcap_cur = torch.bitwise_left_shift(
            torch.ones_like(sh_a),
            torch.clamp(torch.clamp(62 - sh_a, min=0), max=w_q),
        )
        sh_a = torch.where(lg.nz & (rowmax > 0) & (q_cur > qcap_cur), sh_a + 1, sh_a)
        t = torch.where(lg.nz, lg.e_in + sh_a, torch.full_like(rowmax, NEG))
        h = t.shape[1]
        tb = t.reshape(bsz, h, nb, TOKEN_BLOCK).amax(dim=(1, 3))
        tmax = tb if tmax is None else torch.maximum(tmax, tb)
        has_active |= lg.nz.reshape(bsz, h, nb, TOKEN_BLOCK).any(dim=3).any(dim=1)
    blk_nz = tmax > NEG // 2
    if bool((blk_nz & ~has_active).any()):
        raise ValueError(f"BlockActiveRow {site}")
    e_blk_a = torch.where(blk_nz, tmax, torch.zeros_like(tmax))
    if bool(blk_nz.any()):
        e_blk_max = int(e_blk_a[blk_nz].max())
        e_blk = torch.where(
            blk_nz,
            torch.clamp(e_blk_a, min=e_blk_max - FLOOR_SPAN),
            torch.zeros_like(e_blk_a),
        )
    else:
        e_blk = torch.zeros_like(e_blk_a)
    lifted = blk_nz & (e_blk > e_blk_a)
    if tel is not None:
        tel.cnt_xfl_tight += int(lifted.sum())
    rows = blocks_to_rows(e_blk)
    outs = []
    tight = torch.zeros_like(blk_nz)
    half_q = 1 << (w_q - 1)
    for lg in legs:
        sh = torch.where(lg.nz, rows - lg.e_in, torch.full_like(lg.e_in, 63))
        if bool((sh[lg.nz] < lg.sh_min).any()):
            raise ValueError(f"NORM_SH_BELOW_MIN {site}")
        zero_row = sh >= ZERO_SH_V26[lg.mode]
        q_full = rne_shr(lg.n, sh.unsqueeze(-1))
        if lg.mode == "res" and bool((q_full[zero_row & lg.nz] != 0).any()):
            raise ValueError(f"RES_FLUSH_NONZERO {site}")
        q = torch.where(zero_row.unsqueeze(-1), torch.zeros_like(q_full), q_full)
        qcap_exp = torch.clamp(torch.clamp(62 - sh, min=0), max=w_q)
        qcap = torch.where(zero_row, torch.zeros_like(sh),
                           torch.bitwise_left_shift(torch.ones_like(sh), qcap_exp))
        if bool((q.abs() > qcap.unsqueeze(-1)).any()):
            raise ValueError(f"NORM_QCAP {site}")
        case1 = lg.nz & (~zero_row) & (sh == lg.sh_min)
        case2a = (~zero_row) & (q.abs() >= (half_q + 1)).any(-1)
        at_edge = (q.abs() == half_q) & ((~zero_row) & (sh >= 1) & (sh < 62)).unsqueeze(-1)
        if bool(at_edge.any()):
            sh_safe = torch.where((~zero_row) & (sh >= 1) & (sh < 62), sh, torch.zeros_like(sh))
            s_pow = torch.bitwise_left_shift(torch.ones_like(sh_safe), sh_safe).unsqueeze(-1)
            q_edge = torch.where(at_edge, q.abs(), torch.zeros_like(q))
            n_edge = torch.where(at_edge, lg.n.abs(), torch.zeros_like(lg.n))
            rem_signed = n_edge - q_edge * s_pow
            case2b = (at_edge & ((4 * rem_signed - s_pow - 1) >= 0)).any(-1)
        else:
            case2b = torch.zeros_like(case1)
        big = case1 | case2a | case2b
        hb = big.shape[1]
        tight |= big.reshape(bsz, hb, nb, TOKEN_BLOCK).any(dim=3).any(dim=1)
        if tel is not None:
            tel.cnt_q_eq_pos_qcap += int((q == (1 << w_q)).sum())
            if lg.mode == "res":
                tel.cnt_gout_sh_gt_24 += int((lg.nz & (sh >= 24)).sum())
            else:
                flush_rows = int((zero_row & lg.nz).sum())
                lossy = zero_row & lg.nz & (q_full != 0).any(-1)
                lossy_cnt = int(lossy.sum())
                tel.flush_lossy_rows += lossy_cnt
                if lg.mode == "l2":
                    tag = lg.name or site.split(".")[-1]
                    if tag in ELIGIBLE_3L_SITES:
                        tel.cnt_2l_flush[tag] = tel.cnt_2l_flush.get(tag, 0) + flush_rows
                        tel.cnt_2l_flush_lossy[tag] = tel.cnt_2l_flush_lossy.get(tag, 0) + lossy_cnt
                    elif flush_rows > 0:
                        tel.cnt_2l_flush[tag] = tel.cnt_2l_flush.get(tag, 0) + flush_rows
                        tel.cnt_2l_flush_lossy[tag] = tel.cnt_2l_flush_lossy.get(tag, 0) + lossy_cnt
        outs.append(q)
    if bool((blk_nz & ~lifted & ~tight).any()):
        raise ValueError(f"NORM_NOT_TIGHT {site}")
    return outs, e_blk, blk_nz


def drms_leg(gq: torch.Tensor, e_blk: torch.Tensor, blk_nz: torch.Tensor,
             gamma_int: torch.Tensor, e_gamma: int, x_pre: torch.Tensor, u: torch.Tensor,
             site_b: str, tel: Optional[B3Telemetry], mode: str = "l2"
             ) -> Tuple[Leg, Dict[str, torch.Tensor]]:
    """1-limb g_pre normalizer (HN1b, N3b, N14b), then the exact two-step
    RMSNorm VJP (sh_d = 22, sh_c = 14) on pre-gain x_pre."""
    n_gpre = gq * gamma_int
    check_lt(n_gpre, 1 << 47, "N_GPRE")
    leg_b = Leg(n_gpre, blocks_to_rows(e_blk) + e_gamma,
                blocks_to_rows(blk_nz.to(I64)).bool(), "l1")
    (g_pre,), e_blk, blk_nz = block_norm([leg_b], GAMMA_WQ, site_b, tel)
    prod = g_pre * x_pre
    dot_raw = prod.sum(-1)
    check_lt(dot_raw, 1 << 62, "DRMS_DOT")
    d1 = rne_shr(dot_raw, SH_D)
    ud = u * d1
    check_lt(ud, LIMIT_62, "DRMS_UD1")
    coef2 = rne_shr(ud, SH_C)
    n = u.unsqueeze(-1) * g_pre - coef2.unsqueeze(-1) * x_pre
    check_lt(n, LIMIT_62, "DRMS_N")
    rows = blocks_to_rows(e_blk)
    nzr = blocks_to_rows(blk_nz.to(I64)).bool()
    leg = Leg(n, rows - K_RF, nzr, mode)
    return leg, {"g_pre": g_pre, "e_blk_gpre": e_blk, "d1": d1, "coef2": coef2}


def drms_leg_v26(gn: torch.Tensor, e_blk: torch.Tensor, blk_nz: torch.Tensor,
                 x_op: torch.Tensor, op_frac: int, u: torch.Tensor,
                 site: str, leg_name: str, tel: Optional[B3Telemetry],
                 mode: str = "l2") -> Tuple[Leg, Dict[str, torch.Tensor]]:
    """Frozen-gamma RMSNorm VJP on bounded operand x_op (grid 2^-op_frac)."""
    if not (OP_FRAC_LO <= op_frac <= OP_FRAC_HI):
        raise ValueError(f"NormVjpFrac {site}: op_frac={op_frac}")
    check_lt(x_op, E4M3_M0_MAX + 1, f"X_OP_{site}")
    if tel is not None:
        tel.record_op_frac(site, op_frac)
    dot_raw = (gn * x_op).sum(-1)
    check_lt(dot_raw, LIMIT_62, f"DRMS_DOT_{site}")
    sh_d = 8 + op_frac
    d1 = rne_shr(dot_raw, sh_d)
    if d1.numel() and int(d1.abs().max()) > QCAP_DRMS_A:
        raise ValueError(f"DRMS_QCAP_A {site}: max={int(d1.abs().max())}")
    ud = u * d1
    check_lt(ud, LIMIT_62, f"DRMS_UD1_{site}")
    coef2 = rne_shr(ud, op_frac)
    qcap_c = 1 << (48 - op_frac)
    if coef2.numel() and int(coef2.abs().max()) > qcap_c:
        raise ValueError(f"CoefQcapRange {site}: max={int(coef2.abs().max())} > {qcap_c}")
    n = u.unsqueeze(-1) * gn - coef2.unsqueeze(-1) * x_op
    check_lt(n, LIMIT_62, f"DRMS_N_{site}")
    rows = blocks_to_rows(e_blk)
    nzr = blocks_to_rows(blk_nz.to(I64)).bool()
    leg = Leg(n, rows - K_RF, nzr, mode, 0, leg_name)
    return leg, {"d1": d1, "coef2": coef2,
                 "op_frac": torch.tensor(op_frac, dtype=I64, device=gn.device)}


def hn0_norm(normed_final_int: torch.Tensor, head_f: int,
             tel: Optional[B3Telemetry]) -> Tuple[torch.Tensor, int, int, int]:
    """HN0 fixed-shift RNE producing x_op_final for HN2 and 1-limb H4."""
    if not (HEAD_F_LO <= head_f <= HEAD_F_HI):
        raise ValueError(f"HeadOpFrac: F={head_f}")
    sh0 = max(head_f - 12, 0)
    op_frac_f = head_f - sh0
    qcap0 = 1 << (op_frac_f + 5)
    x_op_final = rne_shr(normed_final_int, sh0)
    mx = int(x_op_final.abs().max()) if x_op_final.numel() else 0
    if mx > qcap0:
        raise ValueError(f"HeadOpRange: max={mx} > Qcap0={qcap0}")
    if tel is not None:
        tel.head_F = head_f
        tel.head_op_frac_f = op_frac_f
        tel.max_abs_x_op_final = max(tel.max_abs_x_op_final, mx)
    return x_op_final, op_frac_f, sh0, qcap0


def n8_dsm_v26(q_gp: torch.Tensor, p: torch.Tensor,
               tel: Optional[B3Telemetry]) -> torch.Tensor:
    """N8 fixed sh=24 tie-to-even dot with Qcap(N8) = 2^23 + 64 and r_one/s_one."""
    dot_raw = (q_gp * p).sum(-1)
    check_lt(dot_raw, LIMIT_62, "N8_DOT")
    dsm = rne_shr(dot_raw, P_FRAC)
    if dsm.numel() and int(dsm.abs().max()) > QCAP_N8:
        raise ValueError(f"N8_QCAP: max={int(dsm.abs().max())} > {QCAP_N8}")
    q_lsb = torch.bitwise_and(dsm, 1)
    s_const = 1 << P_FRAC
    r_val = dot_raw - torch.bitwise_left_shift(dsm, P_FRAC) + (s_const >> 1) - q_lsb
    s_val = s_const - 2 * q_lsb - r_val
    if bool(((r_val < 0) | (r_val > s_const) | (s_val < 0) | (s_val > s_const)).any()):
        raise ValueError("N8_RNE_WITNESS")
    if tel is not None:
        tel.cnt_n8_tie += int(((r_val == s_const) | (s_val == s_const)).sum())
        tel.cnt_q_eq_pos_qcap += int((dsm == QCAP_N8).sum())
    return dsm


# ---------------------------------------------------------------------------
# Model pieces.
# ---------------------------------------------------------------------------


@dataclass
class Shape:
    n_layers: int
    d: int
    n_heads: int
    n_kv: int
    dh: int
    d_ff: int
    vocab: int
    seq: int
    theta: float
    rope_factor: float
    rope_low: float
    rope_high: float
    rope_orig: int

    @staticmethod
    def from_cfg(cfg) -> "Shape":
        sh = Shape(cfg.n_layers, cfg.d_model, cfg.n_heads, cfg.n_kv_heads,
                   cfg.head_dim, cfg.d_ff, cfg.vocab_size, cfg.ctx_len,
                   cfg.rope_theta, cfg.rope_factor, cfg.rope_low_freq_factor,
                   cfg.rope_high_freq_factor,
                   cfg.rope_original_max_position_embeddings)
        if sh.n_kv != 1:
            raise ValueError("B3 emulator assumes 1 KV head")
        for v in (sh.d, sh.d_ff, sh.vocab, sh.seq):
            if v % TOKEN_BLOCK:
                raise ValueError("dims must be multiples of 128")
        if not cfg.use_llama3_rope_scaling:
            raise ValueError("Llama 3 RoPE scaling required")
        return sh


def gamma_dyadic(g: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """FP32 gain -> (gsm, e_c) with value gsm * 2^e_c exactly (GainDyadicSpec)."""
    bits = g.detach().to(torch.float32).contiguous().view(torch.int32).to(I64) & 0xFFFFFFFF
    sign = torch.bitwise_right_shift(bits, 31)
    ex = torch.bitwise_and(torch.bitwise_right_shift(bits, 23), 0xFF)
    if bool((ex == 0xFF).any()):
        raise ValueError("GAMMA_NOT_FINITE")
    frac = torch.bitwise_and(bits, 0x7FFFFF)
    gsm = frac + torch.bitwise_left_shift((ex > 0).to(I64), 23)
    gsm = torch.where(sign == 1, -gsm, gsm)
    return gsm, ex.clamp(min=1) - 150


def gamma_to_int(g: torch.Tensor) -> Tuple[torch.Tensor, int]:
    """Per-vector W_q = 23 RNE normalizer of (gsm, e_c): gamma = gamma_int 2^e_gamma."""
    gsm, e_c = gamma_dyadic(g)
    nz = gsm != 0
    if not bool(nz.any()):
        return torch.zeros_like(gsm), 0
    clog = bitlen((gsm.abs() - 1).clamp(min=0))
    cand = torch.maximum(e_c + clog - GAMMA_WQ, e_c)
    e_gamma = int(cand[nz].max())
    sh = torch.where(nz, e_gamma - e_c, torch.full_like(e_c, 63))
    q = rne_shr(gsm, sh.clamp(max=63))
    check_lt(q, (1 << GAMMA_WQ) + 1, "GAMMA_INT")
    if not bool(((q.abs() >= (1 << (GAMMA_WQ - 1))) | (nz & (sh == 0))).any()):
        raise ValueError("GAMMA_NOT_TIGHT")
    return q, e_gamma


def rms_rowscale(x: torch.Tensor, d: int) -> torch.Tensor:
    ss = (x * x).sum(-1)
    check_lt(ss, 1 << 62, "RMS_SS")
    ms = ss.to(F64) / float(d * (1 << 28))
    u = torch.floor(float(1 << K_RF) / torch.sqrt(ms + RMS_EPS) + 0.5).to(I64)
    if bool((u <= 0).any()) or int(u.max()) >= (1 << 24):
        raise ValueError("ROWSCALE_RANGE")
    return u


def rms_forward(x: torch.Tensor, gamma_int: torch.Tensor, e_gamma: int, d: int):
    u = rms_rowscale(x, d)
    x_pre = rne_shr(u.unsqueeze(-1) * x, K_RF)
    check_lt(x_pre, 1 << 30, "X_PRE")
    normed = rne_shift(x_pre * gamma_int, -e_gamma, "normed")
    return u, x_pre, normed


def rot_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def rot_half_t(y: torch.Tensor) -> torch.Tensor:
    h = y.shape[-1] // 2
    return torch.cat((y[..., h:], -y[..., :h]), dim=-1)


_EXP_TAB_CACHE: Dict[Tuple[Tuple[int, int, int, int], torch.device], torch.Tensor] = {}


def exp_lookup(delta: torch.Tensor, cfg: Tuple[int, int, int, int],
               device: torch.device) -> torch.Tensor:
    in_frac, hi_bits, lo_bits, out_frac = cfg
    tab = _EXP_TAB_CACHE.get((cfg, device))
    if tab is None:
        tab = torch.tensor(exp_table(in_frac, lo_bits, out_frac), dtype=I64, device=device)
        _EXP_TAB_CACHE[(cfg, device)] = tab
    d = delta.clamp(0, (1 << (hi_bits + lo_bits)) - 1)
    hi = torch.bitwise_right_shift(d, lo_bits)
    lo = torch.bitwise_and(d, (1 << lo_bits) - 1)
    return torch.where(hi == 0, tab[lo], torch.zeros_like(lo))


def loss_scale(n_tgt: int) -> Tuple[int, int]:
    sh = 23 + (n_tgt - 1).bit_length()
    num = 1 << sh
    q, r = divmod(num, n_tgt)
    if 2 * r > n_tgt or (2 * r == n_tgt and q % 2 == 1):
        q += 1
    return q, sh


class Tables:
    def __init__(self, shape: Shape, device: torch.device) -> None:
        cos_t, sin_t = rope_tables(shape.seq, shape.dh, shape.theta,
                                   shape.rope_factor, shape.rope_low,
                                   shape.rope_high, shape.rope_orig)
        self.cos = torch.tensor(cos_t, dtype=I64, device=device).view(shape.seq, shape.dh)
        self.sin = torch.tensor(sin_t, dtype=I64, device=device).view(shape.seq, shape.dh)
        s_t, ds_t = silu_tables()
        self.silu = torch.tensor(s_t, dtype=I64, device=device)
        self.dsilu = torch.tensor(ds_t, dtype=I64, device=device)


def layer_names(l: int) -> Dict[str, str]:
    p = f"layers.{l}."
    return {"attn_norm": p + "attn_norm.weight", "wq": p + "attn.wq.weight",
            "wk": p + "attn.wk.weight", "wv": p + "attn.wv.weight",
            "wo": p + "attn.wo.weight", "mlp_norm": p + "ffn_norm.weight",
            "w_gate": p + "mlp.w_gate.weight", "w_up": p + "mlp.w_up.weight",
            "w_down": p + "mlp.w_down.weight"}


EMB = "tok_emb.weight"
FINAL_NORM = "final_norm.weight"


def frozen_gain_names(n_layers: int) -> List[str]:
    out: List[str] = []
    for l in range(n_layers):
        nm = layer_names(l)
        out.append(nm["attn_norm"])
        out.append(nm["mlp_norm"])
    out.append(FINAL_NORM)
    return out


def validate_frozen_gains(params: Dict[str, torch.Tensor], shape: Shape) -> None:
    """v2.6 frozen-gain check: every RMSNorm gain word must be exact FP32 1.0."""
    for name in frozen_gain_names(shape.n_layers):
        if name not in params:
            raise ValueError(f"GAIN_MISSING {name}")
        bits = params[name].detach().to(torch.float32).contiguous().view(torch.int32)
        if bool((bits != FP32_ONE_BITS).any()):
            raise ValueError(f"GAIN_NOT_ONE {name}")


def grad_param_names(n_layers: int, recipe: str = "v2.2") -> List[str]:
    if recipe not in RECIPES:
        raise ValueError(f"UNKNOWN_RECIPE {recipe}")
    if recipe == "v2.2":
        out = [EMB]
        for l in range(n_layers):
            out.extend(layer_names(l).values())
        out.append(FINAL_NORM)
        return out
    out = [EMB]
    for l in range(n_layers):
        nm = layer_names(l)
        for k in ("wq", "wk", "wv", "wo", "w_gate", "w_up", "w_down"):
            out.append(nm[k])
    return out


# ---------------------------------------------------------------------------
# Forward (prover-forward emulation, emul_fwd_active_only_rec).
# ---------------------------------------------------------------------------


def cast_model_weights(params: Dict[str, torch.Tensor], shape: Shape,
                       recipe: str = "v2.2",
                       tel: Optional[B3Telemetry] = None
                       ) -> Tuple[Dict[str, WCast], Dict[str, torch.Tensor], Dict[str, int]]:
    if recipe not in RECIPES:
        raise ValueError(f"UNKNOWN_RECIPE {recipe}")
    if recipe in V26_FAMILY:
        validate_frozen_gains(params, shape)
    per_tensor = recipe in V26_FAMILY
    wc: Dict[str, WCast] = {}
    gam: Dict[str, torch.Tensor] = {}
    gam_e: Dict[str, int] = {}
    for name, p in params.items():
        if p.ndim == 2:
            wc[name] = cast_weight(p, per_tensor=per_tensor, tel=tel)
        else:
            gam[name], gam_e[name] = gamma_to_int(p)
    return wc, gam, gam_e


def cast_fwd_op_per_tensor(x: torch.Tensor, g: int, site: str,
                           tel: Optional[B3Telemetry]
                           ) -> Tuple[torch.Tensor, int]:
    """Per-tensor E4M3 forward operand cast of int64 x on 2^g -> (m0, op_frac)."""
    amax = x.abs().amax() if x.numel() else torch.tensor(0, dtype=I64, device=x.device)
    e_raw, nz = scale_exp_int(amax, _t(g, amax))
    if not bool(nz):
        return torch.zeros_like(x), 15
    e_op = int(e_raw)
    delta = e_op - g
    m0, sat = e4m3_from_int(x, _t(delta, x))
    if tel is not None:
        tel.saturations += sat
    check_lt(m0, E4M3_M0_MAX + 1, f"FWD_OP_{site}")
    return m0, 9 - e_op


def linear_fwd(x: torch.Tensor, w: WCast, site: str, tel) -> Tuple[torch.Tensor, ACast]:
    """x [T, K] on 2^-14 -> exact GEMM -> RNE to 2^-14, returns (y, cast)."""
    c = cast_act(x, -FRAC, 128, "row", site, tel)
    n = gemm(c, w.sc(), tel)
    e = c.floor + w.floor - 18
    y = rne_shift(n, -(e + FRAC).unsqueeze(-1), site)
    return y, c


def linear_fwd_op(x_op: torch.Tensor, op_frac: int, w: WCast, site: str,
                  tel: Optional[B3Telemetry], to_frac14: bool = True
                  ) -> Tuple[torch.Tensor, int]:
    """Bounded per-tensor E4M3 x_op [T, K] @ per-tensor W -> exact int64 GEMM."""
    if w.w_frac is None:
        raise ValueError(f"PER_TENSOR_W_REQUIRED {site}")
    n = exact_mm(x_op, w.m0)
    if tel is not None:
        tel.peak_spread = max(tel.peak_spread, 0)
    prod_frac = op_frac + w.w_frac
    if not to_frac14:
        return n, prod_frac
    y = rne_shift(n, prod_frac - FRAC, site)
    return y, FRAC


def forward(params: Dict[str, torch.Tensor], shape: Shape, tables: Tables,
            tok: torch.Tensor, tgt: Optional[torch.Tensor],
            em: Optional[torch.Tensor], tel: Optional[B3Telemetry],
            need_backward: bool = True,
            recipe: str = "v2.2") -> Dict[str, object]:
    """Integer prover-forward emulation for tok [B, S]."""
    if recipe not in RECIPES:
        raise ValueError(f"UNKNOWN_RECIPE {recipe}")
    dev = tok.device
    bsz, s = tok.shape
    t = bsz * s
    d, nh, dh, dff = shape.d, shape.n_heads, shape.dh, shape.d_ff
    wc, gam, gam_e = cast_model_weights(params, shape, recipe=recipe, tel=tel)
    wu = wc[EMB]
    wu_sc = wu.sc()
    x = rne_shift(wu_sc[tok.reshape(-1)], -(wu.floor - 9 + FRAC), "embed")
    fw: Dict[str, object] = {"recipe": recipe, "wc": wc, "gam": gam, "gam_e": gam_e,
                             "tok": tok, "layers": []}
    causal = torch.ones(s, s, dtype=torch.bool, device=dev).tril()
    for l in range(shape.n_layers):
        nm = layer_names(l)
        rec: Dict[str, object] = {"x_in": x}
        u1, n1_pre, n1 = rms_forward(x, gam[nm["attn_norm"]], gam_e[nm["attn_norm"]], d)
        if recipe in V26_FAMILY:
            n1_op, n1_op_frac = cast_fwd_op_per_tensor(n1, -FRAC, f"F{l}.n1_op", tel)
            q, _ = linear_fwd_op(n1_op, n1_op_frac, wc[nm["wq"]], f"F{l}.q", tel)
            k, _ = linear_fwd_op(n1_op, n1_op_frac, wc[nm["wk"]], f"F{l}.k", tel)
            v, _ = linear_fwd_op(n1_op, n1_op_frac, wc[nm["wv"]], f"F{l}.v", tel)
        else:
            q, _ = linear_fwd(n1, wc[nm["wq"]], f"F{l}.q", tel)
            k, _ = linear_fwd(n1, wc[nm["wk"]], f"F{l}.k", tel)
            v, _ = linear_fwd(n1, wc[nm["wv"]], f"F{l}.v", tel)
        q = q.view(bsz, s, nh, dh).transpose(1, 2)
        k = k.view(bsz, s, 1, dh).transpose(1, 2)
        v = v.view(bsz, s, 1, dh).transpose(1, 2)
        q_rot = rne_shr(q * tables.cos + rot_half(q) * tables.sin, ROPE_FRAC)
        k_rot = rne_shr(k * tables.cos + rot_half(k) * tables.sin, ROPE_FRAC)
        cq = cast_act(q_rot, -FRAC, dh, "row", f"F{l}.qk_q", tel)
        ck = cast_act(k_rot, -FRAC, dh, "row", f"F{l}.qk_k", tel)
        n_s = gemm(cq, ck, tel)
        e_s = cq.floor.unsqueeze(-1) + ck.floor.unsqueeze(-2) - 18
        s8 = rne_shift(n_s, -(e_s - 3 + ATTN_EXP_CFG[0]), f"F{l}.scores")
        s8 = torch.where(causal, s8, torch.full_like(s8, NEG))
        delta = s8.amax(-1, keepdim=True) - s8
        ev = exp_lookup(delta, ATTN_EXP_CFG, dev)
        ev = torch.where(causal, ev, torch.zeros_like(ev))
        den = ev.sum(-1, keepdim=True)
        num = torch.bitwise_left_shift(ev, P_FRAC)
        p = round_half_up_div(num, den)
        r_val = 2 * num + den - 2 * p * den
        if bool(((r_val < 0) | (r_val >= 2 * den)).any()) or int(p.max()) > (1 << P_FRAC):
            raise ValueError(f"P_DIV_RANGE layer {l}")
        if tel is not None:
            tel.cnt_sum_ph_gt_2p24 += int((p.sum(-1) > (1 << P_FRAC)).sum())
        cp = cast_act(p, -P_FRAC, 128, "row", f"F{l}.pv_p", tel)
        cvt = cast_act(v.transpose(-1, -2).contiguous(), -FRAC, 128, "row", f"F{l}.pv_v", tel)
        n_av = gemm(cp, cvt, tel)
        e_av = cp.floor.unsqueeze(-1) + cvt.floor.unsqueeze(-2) - 18
        av = rne_shift(n_av, -(e_av + FRAC), f"F{l}.av")
        av_norm = av.transpose(1, 2).reshape(t, d)
        o, _ = linear_fwd(av_norm, wc[nm["wo"]], f"F{l}.o", tel)
        h = x + o
        u2, np_pre, nmd = rms_forward(h, gam[nm["mlp_norm"]], gam_e[nm["mlp_norm"]], d)
        if recipe in V26_FAMILY:
            normed_op, normed_op_frac = cast_fwd_op_per_tensor(
                nmd, -FRAC, f"F{l}.normed_op", tel)
            gate, _ = linear_fwd_op(normed_op, normed_op_frac, wc[nm["w_gate"]],
                                    f"F{l}.gate", tel)
            up_int, up_frac = linear_fwd_op(normed_op, normed_op_frac, wc[nm["w_up"]],
                                            f"F{l}.up", tel, to_frac14=False)
            up = rne_shift(up_int, up_frac - FRAC, f"F{l}.up_f14")
            g_m0, g_sat = e4m3_from_int(gate, _t(SILU_IN_EXP + FRAC, gate))
            gcode = code_from_m0(g_m0)
            silu = tables.silu[gcode.to(I64)]
            dsilu = tables.dsilu[gcode.to(I64)]
            hop = rne_shift(silu * up_int, 9 + up_frac - FRAC, f"F{l}.hop")
            if tel is not None:
                tel.record_up_int(int(up_int.abs().max()) if up_int.numel() else 0)
            rec.update({"n1_op": n1_op, "n1_op_frac": n1_op_frac,
                        "normed_op": normed_op, "normed_op_frac": normed_op_frac,
                        "up_int": up_int, "up_frac": up_frac})
        else:
            gate, _ = linear_fwd(nmd, wc[nm["w_gate"]], f"F{l}.gate", tel)
            up, _ = linear_fwd(nmd, wc[nm["w_up"]], f"F{l}.up", tel)
            g_m0, g_sat = e4m3_from_int(gate, _t(SILU_IN_EXP + FRAC, gate))
            gcode = code_from_m0(g_m0)
            silu = tables.silu[gcode.to(I64)]
            dsilu = tables.dsilu[gcode.to(I64)]
            hop = rne_shr(silu * up, 9)
        if tel is not None:
            tel.saturations += g_sat
            tel.max_swiglu = max(tel.max_swiglu, float(hop.abs().max()) / (1 << FRAC))
        mo, _ = linear_fwd(hop, wc[nm["w_down"]], f"F{l}.down", tel)
        x_next = h + mo
        check_lt(x_next, 1 << 40, f"RESIDUAL layer {l}")
        rec.update({"u1": u1, "n1_pre": n1_pre, "n1": n1, "q_rot": q_rot,
                    "k_rot": k_rot, "v": v, "p": p, "av_norm": av_norm,
                    "h": h, "u2": u2, "np_pre": np_pre, "nm": nmd, "up": up,
                    "gate": gate, "gcode": gcode, "silu": silu,
                    "dsilu": dsilu, "hop": hop})
        fw["layers"].append(rec)
        x = x_next
    uf, nf_pre, nf = rms_forward(x, gam[FINAL_NORM], gam_e[FINAL_NORM], d)
    if recipe in V26_FAMILY:
        x_final_frac = FRAC
        final_rf_frac = K_RF
        head_f = x_final_frac + final_rf_frac
        normed_final_int = uf.unsqueeze(-1) * x
        check_lt(normed_final_int, 1 << 36, "NORMED_FINAL_INT")
        assert wu.w_frac is not None
        n_lg = exact_mm_wide(normed_final_int, wu.m0)
        e_lg = torch.full((t,), -(head_f + wu.w_frac), dtype=I64, device=dev)
        fw.update({"x_L": x, "uf": uf, "nf_pre": nf_pre, "nf": nf,
                   "normed_final_int": normed_final_int,
                   "x_final_frac": x_final_frac, "final_rf_frac": final_rf_frac,
                   "head_F": head_f, "n_lg": n_lg, "e_lg": e_lg})
    else:
        cnf = cast_act(nf, -FRAC, 128, "row", "F.head", tel)
        n_lg = gemm(cnf, wu_sc, tel)
        e_lg = cnf.floor + wu.floor - 18
        fw.update({"x_L": x, "uf": uf, "nf_pre": nf_pre, "nf": nf,
                   "n_lg": n_lg, "e_lg": e_lg})
    logits = n_lg.to(F64) * pow2_f64(e_lg).unsqueeze(-1)
    fw["logits_f64"] = logits
    if tgt is not None:
        lse = torch.logsumexp(logits, dim=-1)
        ll = logits.gather(-1, tgt.reshape(-1, 1)).squeeze(-1)
        fw["loss_all"] = float((lse - ll).mean())
        if em is not None:
            emf = em.reshape(-1).to(F64)
            fw["loss_masked"] = float(((lse - ll) * emf).sum() / emf.sum().clamp_min(1))
    if not need_backward:
        return fw
    z8 = rne_shift(n_lg, -(e_lg + CE_EXP_CFG[0]).unsqueeze(-1), "logits_frac8")
    delta = z8.amax(-1, keepdim=True) - z8
    ev = exp_lookup(delta, CE_EXP_CFG, dev)
    den = ev.sum(-1, keepdim=True)
    if int(den.max()) > (1 << 28) or int(den.min()) < 1:
        raise ValueError("CE_DENOM_RANGE")
    num = torch.bitwise_left_shift(ev, P_FRAC)
    pr = round_half_up_div(num, den)
    r_val = 2 * num + den - 2 * pr * den
    if bool(((r_val < 0) | (r_val >= 2 * den)).any()) or int(pr.max()) > (1 << P_FRAC):
        raise ValueError("CE_DIV_RANGE")
    emv = em.reshape(-1).to(I64)
    n_tgt = int(emv.sum())
    mant, sh_loss = loss_scale(n_tgt)
    onehot = torch.zeros_like(pr)
    onehot.scatter_(1, tgt.reshape(-1, 1), 1 << P_FRAC)
    dl = (pr - onehot) * (mant * emv).unsqueeze(-1)
    check_lt(dl, 1 << 49, "DLOGITS")
    fw.update({"ce_p": pr, "ce_den": den.squeeze(-1), "dl": dl,
               "g_dl": -(P_FRAC + sh_loss), "mant": mant, "sh_loss": sh_loss,
               "n_tgt": n_tgt, "em": em, "tgt": tgt})
    return fw


# ---------------------------------------------------------------------------
# B.3-Core backward.
# ---------------------------------------------------------------------------


def _flat_rows(x4: torch.Tensor) -> torch.Tensor:
    """[B, 1, S, C] -> [B*S, C]."""
    b, h, s, c = x4.shape
    return x4.reshape(b * h * s, c)


def _wgrad(ga_t: torch.Tensor, g_a, gb_t: torch.Tensor, g_b, site_a: str,
           site_b: str, tel, cb: Optional[ACast] = None,
           recipe: str = "v2.2"):
    """Exact N = A^T-cast @ B^T-cast over tokens; returns (N, a_floor, b_floor, cB, cA)."""
    ca = cast_act(ga_t, g_a, 128, "row", site_a, tel, recipe=recipe)
    if cb is None:
        cb = cast_act(gb_t, g_b, 128, "row", site_b, tel, recipe=recipe)
    n = gemm(ca, cb, tel)
    return n, ca.floor, cb.floor, cb, ca


def _coldot(ga_t, g_a, gb_t, g_b, site_a, site_b, tel):
    ca = cast_act(ga_t, g_a, 128, "row", site_a, tel)
    cb = cast_act(gb_t, g_b, 128, "row", site_b, tel)
    n = (ca.sc() * cb.sc()).sum(-1)
    check_lt(n, LIMIT_62, site_a + "_coldot")
    return n, ca.floor, cb.floor


def _dgrad(g4: torch.Tensor, rows_g: torch.Tensor, w: WCast, tile: int,
           site: str, tel, recipe: str = "v2.2"
           ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, ACast]:
    """Linear dgrad of [B, 1, S, C] gradient on row grid -> Leg inputs."""
    b, _, s, _ = g4.shape
    c = cast_act(_flat_rows(g4), rows_g.reshape(-1, 1), tile, "row", site, tel, recipe=recipe)
    n = gemm(c, w.sc().transpose(0, 1).contiguous(), tel)
    e_in = c.floor + w.floor - 18
    return (n.view(b, 1, s, -1), e_in.view(b, 1, s), c.row_nz.view(b, 1, s), c)


def _tile_grid(e_blk: torch.Tensor) -> torch.Tensor:
    """[B, NB] block grid -> [1, B*NB] tile grid for token-major transposes."""
    return e_blk.reshape(1, -1)


@dataclass
class Grad:
    n: torch.Tensor
    a_floor: torch.Tensor
    b_floor: Optional[torch.Tensor]
    off: int
    kind: str  # 'mat', 'gain', 'scat'

    def e_g(self) -> torch.Tensor:
        if self.kind == "mat":
            return self.a_floor.unsqueeze(-1) + self.b_floor.unsqueeze(0) + self.off
        if self.kind == "gain":
            return self.a_floor + self.b_floor + self.off
        return (self.a_floor + self.off).unsqueeze(0).expand_as(self.n)


def backward(fw: Dict[str, object], shape: Shape, tables: Tables,
             tel: Optional[B3Telemetry], record: Optional[Dict[str, torch.Tensor]] = None,
             recipe: Optional[str] = None
             ) -> Tuple[Dict[str, torch.Tensor], Dict[str, List[Grad]]]:
    """B.3-Core backward; returns (fp32 grads by param name, integer grads)."""
    eff_recipe = recipe if recipe is not None else str(fw.get("recipe", "v2.2"))
    if eff_recipe not in RECIPES:
        raise ValueError(f"UNKNOWN_RECIPE {eff_recipe}")
    if "recipe" in fw and fw["recipe"] != eff_recipe:
        raise ValueError(f"RECIPE_MISMATCH fw={fw['recipe']} bwd={eff_recipe}")
    if eff_recipe in V26_FAMILY:
        return _backward_v26(fw, shape, tables, tel, record, recipe=eff_recipe)

    wc: Dict[str, WCast] = fw["wc"]  # type: ignore[assignment]
    gam: Dict[str, torch.Tensor] = fw["gam"]  # type: ignore[assignment]
    gam_e: Dict[str, int] = fw["gam_e"]  # type: ignore[assignment]
    tok: torch.Tensor = fw["tok"]  # type: ignore[assignment]
    bsz, s = tok.shape
    t = bsz * s
    d, nh, dh, dff = shape.d, shape.n_heads, shape.dh, shape.d_ff
    nb = s // TOKEN_BLOCK
    ig: Dict[str, List[Grad]] = {}

    def keep(name: str, val: torch.Tensor) -> None:
        if record is not None:
            record[name] = val

    # Head: H2 + HN1 + HN2.
    dl: torch.Tensor = fw["dl"]  # type: ignore[assignment]
    g_dl: int = fw["g_dl"]  # type: ignore[assignment]
    wu = wc[EMB]
    c_h2 = cast_act(dl, g_dl, 128, "row", "H2", tel)
    n_gnf = gemm(c_h2, wu.sc().transpose(0, 1).contiguous(), tel)
    leg = Leg(n_gnf.view(bsz, 1, s, d), (c_h2.floor + wu.floor - 18).view(bsz, 1, s),
              c_h2.row_nz.view(bsz, 1, s), "l3")
    (q_gnf,), e_gnf, nz_gnf = block_norm([leg], 23, "HN1", tel)
    leg2, dr2 = drms_leg(q_gnf, e_gnf, nz_gnf, gam[FINAL_NORM], gam_e[FINAL_NORM],
                         fw["nf_pre"].view(bsz, 1, s, d), fw["uf"].view(bsz, 1, s), "HN1b", tel)
    (g_out,), e_gout, nz_gout = block_norm([leg2], 23, "HN2", tel)
    keep("bwd.head.q_gnf", q_gnf)
    keep("bwd.head.e_blk_gnf", e_gnf)
    for k, v in dr2.items():
        keep("bwd.head." + k, v)
    keep("bwd.head.q_gxL", g_out)
    keep("bwd.head.e_blk_gxL", e_gout)
    keep("bwd.head.a_floor_dl", c_h2.floor)

    # Head wgrads: H3 + H4 (g_dU), H5 + H7 (g_final_norm).
    nf_t = fw["nf"].transpose(0, 1).contiguous()
    n_du, a_du, b_du, _, _ = _wgrad(dl.transpose(0, 1).contiguous(), g_dl, nf_t,
                                    -FRAC, "H3", "H4", tel)
    gnf_t = _flat_rows(q_gnf).transpose(0, 1).contiguous()
    nfp_t = fw["nf_pre"].transpose(0, 1).contiguous()
    n_gf, a_gf, b_gf = _coldot(gnf_t, _tile_grid(e_gnf), nfp_t, -FRAC, "H5", "H7", tel)
    ig[FINAL_NORM] = [Grad(n_gf, a_gf, b_gf, -18, "gain")]
    du = Grad(n_du, a_du, b_du, -18, "mat")

    for l in reversed(range(shape.n_layers)):
        nm = layer_names(l)
        rec = fw["layers"][l]  # type: ignore[index]
        pre = f"bwd.L{l}."
        go_rows = blocks_to_rows(e_gout)
        # MLP: L1 + N1.
        n_gh, e_gh_in, nz_gh, _ = _dgrad(g_out, go_rows, wc[nm["w_down"]], 128, f"L{l}.L1", tel)
        (q_gh,), e_gh, nz_ghb = block_norm([Leg(n_gh, e_gh_in, nz_gh, "l2")], 23, f"L{l}.N1", tel)
        up4 = rec["up"].view(bsz, 1, s, dff)
        ga = q_gh * up4 * rec["dsilu"].view(bsz, 1, s, dff)
        gb = q_gh * rec["silu"].view(bsz, 1, s, dff)
        check_lt(ga, LIMIT_62, "GA")
        gh_rows = blocks_to_rows(e_gh)
        # L3 + N2, L5 + N3 (shared e_blk_gn_mlp, W_q = 22).
        n_g, e_g, nz_g, _ = _dgrad(ga, gh_rows - 23, wc[nm["w_gate"]], 128, f"L{l}.L3", tel)
        n_u, e_u, nz_u, _ = _dgrad(gb, gh_rows - 9, wc[nm["w_up"]], 128, f"L{l}.L5", tel)
        (q_g, q_u), e_gnm, nz_gnm = block_norm(
            [Leg(n_g, e_g, nz_g, "l2"), Leg(n_u, e_u, nz_u, "l2")], 22, f"L{l}.N2N3", tel)
        gn_mlp = q_g + q_u
        # N4 (drmsnorm) + N5 (residual) -> grad_attn.
        leg4, dr4 = drms_leg(gn_mlp, e_gnm, nz_gnm, gam[nm["mlp_norm"]], gam_e[nm["mlp_norm"]],
                             rec["np_pre"].view(bsz, 1, s, d), rec["u2"].view(bsz, 1, s),
                             f"L{l}.N3b", tel)
        leg5 = Leg(g_out, go_rows, blocks_to_rows(nz_gout.to(I64)).bool(), "res", 1)
        (q_xc, q_res), e_ga, nz_ga = block_norm([leg4, leg5], 22, f"L{l}.N4N5", tel)
        g_attn = q_res + q_xc
        # MLP wgrads.
        tok_go = _tile_grid(e_gout)
        go_t = _flat_rows(g_out).transpose(0, 1).contiguous()
        hop_t = rec["hop"].transpose(0, 1).contiguous()
        n_dn, a_dn, b_dn, _, _ = _wgrad(go_t, tok_go, hop_t, -FRAC, f"L{l}.L2", f"L{l}.L23", tel)
        nm_t = rec["nm"].transpose(0, 1).contiguous()
        tok_gh = _tile_grid(e_gh)
        n_gt, a_gt, b_gt, c24, _ = _wgrad(_flat_rows(ga).transpose(0, 1).contiguous(), tok_gh - 23,
                                          nm_t, -FRAC, f"L{l}.L4", f"L{l}.L24", tel)
        n_up, a_up, b_up, _, _ = _wgrad(_flat_rows(gb).transpose(0, 1).contiguous(), tok_gh - 9,
                                        nm_t, -FRAC, f"L{l}.L6", f"L{l}.L24", tel, cb=c24)
        n_mn, a_mn, b_mn = _coldot(_flat_rows(gn_mlp).transpose(0, 1).contiguous(), _tile_grid(e_gnm),
                                   rec["np_pre"].transpose(0, 1).contiguous(), -FRAC,
                                   f"L{l}.L7", f"L{l}.L30", tel)
        ig[nm["w_down"]] = [Grad(n_dn, a_dn, b_dn, -18, "mat")]
        ig[nm["w_gate"]] = [Grad(n_gt, a_gt, b_gt, -18, "mat")]
        ig[nm["w_up"]] = [Grad(n_up, a_up, b_up, -18, "mat")]
        ig[nm["mlp_norm"]] = [Grad(n_mn, a_mn, b_mn, -18, "gain")]

        # Attention: L8 + N6 (gavn).
        ga_rows = blocks_to_rows(e_ga)
        n_av, e_av, nz_av, _ = _dgrad(g_attn, ga_rows, wc[nm["wo"]], 128, f"L{l}.L8", tel)
        (q_gavn,), e_gavn, _ = block_norm([Leg(n_av, e_av, nz_av, "l2")], 23, f"L{l}.N6", tel)
        gavn_h = q_gavn.view(bsz, s, nh, dh).transpose(1, 2).contiguous()
        gavn_rows = blocks_to_rows(e_gavn).unsqueeze(-1)
        # L10 + L29 + N7 (gp = gavn @ V^T), N8, gsc.
        c10 = cast_act(gavn_h, gavn_rows, dh, "row", f"L{l}.L10", tel)
        c29 = cast_act(rec["v"], -FRAC, dh, "all", f"L{l}.L29", tel)
        n_gp = gemm(c10, c29, tel)
        e_gp_in = c10.floor + c29.floor[..., :1] - 18
        (q_gp,), e_gp, _ = block_norm([Leg(n_gp, e_gp_in, c10.row_nz, "l2")], 23, f"L{l}.N7", tel)
        p = rec["p"]
        dsm = rne_shr((q_gp * p).sum(-1), P_FRAC)
        gsc = p * (q_gp - dsm.unsqueeze(-1))
        check_lt(gsc, 1 << 50, "GSC")
        gsc_rows = (blocks_to_rows(e_gp) - 27).unsqueeze(-1)
        # L14 + L27 + N9 (gqr = gsc @ K).
        c14 = cast_act(gsc, gsc_rows, 128, "row", f"L{l}.L14", tel)
        c27 = cast_act(rec["k_rot"].transpose(-1, -2).contiguous(), -FRAC, 128, "all", f"L{l}.L27", tel)
        n_gqr = gemm(c14, c27, tel)
        (q_gqr,), e_gqr, _ = block_norm(
            [Leg(n_gqr, c14.floor + c27.floor[..., :1] - 18, c14.row_nz, "l2")], 23, f"L{l}.N9", tel)
        # L15 + L28 + N10 (gkr = sum_h gsc_h^T @ Q_h, W_q = 21).
        gp_tiles = (e_gp - 27).view(bsz, 1, 1, nb)
        c15 = cast_act(gsc.transpose(-1, -2).contiguous(), gp_tiles, 128, "row", f"L{l}.L15", tel)
        c28 = cast_act(rec["q_rot"].transpose(-1, -2).contiguous(), -FRAC, 128, "all", f"L{l}.L28", tel)
        n_gk = gemm(c15, c28, tel)
        (q_gk,), e_dk, _ = block_norm(
            [Leg(n_gk, c15.floor + c28.floor[..., :1] - 18, c15.row_nz, "l2")], 21, f"L{l}.N10", tel)
        gkr = q_gk.sum(1, keepdim=True)
        # L13 + L11 + N11 (gv = sum_h P_h^T @ gavn_h, W_q = 21).
        c13 = cast_act(p.transpose(-1, -2).contiguous(), -P_FRAC, 128, "row", f"L{l}.L13", tel)
        c11 = cast_act(gavn_h.transpose(-1, -2).contiguous(), e_gavn.view(bsz, 1, 1, nb), 128,
                       "all", f"L{l}.L11", tel)
        n_gv = gemm(c13, c11, tel)
        (q_gv,), e_dv, _ = block_norm(
            [Leg(n_gv, c13.floor + c11.floor[..., :1] - 18, c13.row_nz, "l2")], 21, f"L{l}.N11", tel)
        gv = q_gv.sum(1, keepdim=True)
        # RoPE VJP.
        gqp = q_gqr * tables.cos + rot_half_t(q_gqr * tables.sin)
        gkp = gkr * tables.cos + rot_half_t(gkr * tables.sin)
        gqp_tok = gqp.transpose(1, 2).reshape(bsz, 1, s, d)
        # L16 + N12, L18 + N13, L20 + N14 (shared e_blk_gn1, W_q = 21).
        n_q, e_q, nz_q, _ = _dgrad(gqp_tok, blocks_to_rows(e_gqr) - 14, wc[nm["wq"]], dh,
                                   f"L{l}.L16", tel)
        n_k, e_k, nz_k, _ = _dgrad(gkp, blocks_to_rows(e_dk) - 14, wc[nm["wk"]], dh,
                                   f"L{l}.L18", tel)
        n_v, e_v, nz_v, _ = _dgrad(gv, blocks_to_rows(e_dv), wc[nm["wv"]], dh, f"L{l}.L20", tel)
        (qq, qk, qv), e_gn1, nz_gn1 = block_norm(
            [Leg(n_q, e_q, nz_q, "l2"), Leg(n_k, e_k, nz_k, "l2"), Leg(n_v, e_v, nz_v, "l2")],
            21, f"L{l}.N12N14", tel)
        gn1 = qq + qk + qv
        # N15 (drmsnorm) + N16 (residual) -> grad_x.
        leg15, dr15 = drms_leg(gn1, e_gn1, nz_gn1, gam[nm["attn_norm"]], gam_e[nm["attn_norm"]],
                               rec["n1_pre"].view(bsz, 1, s, d), rec["u1"].view(bsz, 1, s),
                               f"L{l}.N14b", tel)
        leg16 = Leg(g_attn, ga_rows, blocks_to_rows(nz_ga.to(I64)).bool(), "res", 1)
        (q_xa, q_at), e_gx, nz_gx = block_norm([leg15, leg16], 22, f"L{l}.N15N16", tel)
        g_x = q_at + q_xa
        # Attention wgrads.
        n1_t = rec["n1"].transpose(0, 1).contiguous()
        n_wo, a_wo, b_wo, _, _ = _wgrad(_flat_rows(g_attn).transpose(0, 1).contiguous(),
                                        _tile_grid(e_ga),
                                        rec["av_norm"].transpose(0, 1).contiguous(), -FRAC,
                                        f"L{l}.L9", f"L{l}.L25", tel)
        n_wq, a_wq, b_wq, c26, _ = _wgrad(_flat_rows(gqp_tok).transpose(0, 1).contiguous(),
                                          _tile_grid(e_gqr) - 14, n1_t, -FRAC,
                                          f"L{l}.L17", f"L{l}.L26", tel)
        n_wk, a_wk, b_wk, _, _ = _wgrad(_flat_rows(gkp).transpose(0, 1).contiguous(),
                                        _tile_grid(e_dk) - 14, n1_t, -FRAC,
                                        f"L{l}.L19", f"L{l}.L26", tel, cb=c26)
        n_wv, a_wv, b_wv, _, _ = _wgrad(_flat_rows(gv).transpose(0, 1).contiguous(),
                                        _tile_grid(e_dv), n1_t, -FRAC,
                                        f"L{l}.L21", f"L{l}.L26", tel, cb=c26)
        n_an, a_an, b_an = _coldot(_flat_rows(gn1).transpose(0, 1).contiguous(), _tile_grid(e_gn1),
                                   rec["n1_pre"].transpose(0, 1).contiguous(), -FRAC,
                                   f"L{l}.L22", f"L{l}.L31", tel)
        ig[nm["wo"]] = [Grad(n_wo, a_wo, b_wo, -18, "mat")]
        ig[nm["wq"]] = [Grad(n_wq, a_wq, b_wq, -18, "mat")]
        ig[nm["wk"]] = [Grad(n_wk, a_wk, b_wk, -18, "mat")]
        ig[nm["wv"]] = [Grad(n_wv, a_wv, b_wv, -18, "mat")]
        ig[nm["attn_norm"]] = [Grad(n_an, a_an, b_an, -18, "gain")]
        if record is not None:
            for name, val in (("q_gout", g_out), ("e_blk_gout", e_gout), ("q_gh", q_gh),
                              ("e_blk_gh", e_gh), ("gn_mlp", gn_mlp), ("e_blk_gn_mlp", e_gnm),
                              ("grad_attn", g_attn), ("e_blk_gattn", e_ga),
                              ("q_gavn", q_gavn), ("e_blk_gavn", e_gavn), ("q_gp", q_gp),
                              ("e_blk_gp", e_gp), ("dsm", dsm), ("q_gqr", q_gqr),
                              ("e_blk_gqr", e_gqr), ("gkr", gkr), ("e_blk_dk", e_dk),
                              ("gv", gv), ("e_blk_dv", e_dv), ("gn1", gn1),
                              ("e_blk_gn1", e_gn1), ("grad_x", g_x), ("e_blk_gx", e_gx)):
                record[pre + name] = val
            for tag, dr in (("mlp.", dr4), ("attn.", dr15)):
                for k, v in dr.items():
                    record[pre + tag + k] = v
        g_out, e_gout, nz_gout = g_x, e_gx, nz_gx

    # H6: E4M3 grad_x_0 scatter into the tied embedding (leg B).
    c_h6 = cast_act(_flat_rows(g_out).transpose(0, 1).contiguous(), _tile_grid(e_gout), 128,
                    "row", "H6", tel)
    n_sc = torch.zeros((shape.vocab, d), dtype=I64, device=tok.device)
    n_sc.index_add_(0, tok.reshape(-1), c_h6.sc().transpose(0, 1).contiguous())
    check_lt(n_sc, LIMIT_62, "EMB_SCAT")
    ig[EMB] = [du, Grad(n_sc, c_h6.floor, None, -9, "scat")]
    return _finalize_grads(ig, tel)


def _backward_v26(fw: Dict[str, object], shape: Shape, tables: Tables,
                  tel: Optional[B3Telemetry], record: Optional[Dict[str, torch.Tensor]],
                  recipe: str = "v2.7"
                  ) -> Tuple[Dict[str, torch.Tensor], Dict[str, List[Grad]]]:
    """B.3-Core v2.6/v2.7 backward (frozen gamma=1, per-tensor s_T, HN0, N1b, 3L N9-N11)."""
    wc: Dict[str, WCast] = fw["wc"]  # type: ignore[assignment]
    tok: torch.Tensor = fw["tok"]  # type: ignore[assignment]
    bsz, s = tok.shape
    d, nh, dh, dff = shape.d, shape.n_heads, shape.dh, shape.d_ff
    nb = s // TOKEN_BLOCK
    ig: Dict[str, List[Grad]] = {}

    def keep(name: str, val: torch.Tensor) -> None:
        if record is not None:
            record[name] = val

    # Head: HN0 + H2 + HN1 + HN2 (frozen gamma = 1, no HN1b / H5 / H7).
    dl: torch.Tensor = fw["dl"]  # type: ignore[assignment]
    g_dl: int = fw["g_dl"]  # type: ignore[assignment]
    wu = wc[EMB]
    x_op_final, op_frac_f, sh0, _ = hn0_norm(
        fw["normed_final_int"], int(fw["head_F"]), tel)  # type: ignore[arg-type]
    c_h2 = cast_act(dl, g_dl, 128, "row", "H2", tel, recipe="v2.6")
    n_gnf = gemm(c_h2, wu.sc().transpose(0, 1).contiguous(), tel)
    leg = Leg(n_gnf.view(bsz, 1, s, d), (c_h2.floor + wu.floor - 18).view(bsz, 1, s),
              c_h2.row_nz.view(bsz, 1, s), "l3", 0, "HN1")
    (q_gnf,), e_gnf, nz_gnf = block_norm([leg], 23, "HN1", tel, recipe="v2.6")
    leg2, dr2 = drms_leg_v26(
        q_gnf, e_gnf, nz_gnf, x_op_final.view(bsz, 1, s, d), op_frac_f,
        fw["uf"].view(bsz, 1, s), "head.HN2", "HN2", tel, mode="l2")  # type: ignore[union-attr]
    (g_out,), e_gout, nz_gout = block_norm([leg2], 23, "HN2", tel, recipe="v2.6")
    keep("bwd.head.x_op_final", x_op_final)
    keep("bwd.head.op_frac_f", torch.tensor(op_frac_f, dtype=I64, device=tok.device))
    keep("bwd.head.sh0", torch.tensor(sh0, dtype=I64, device=tok.device))
    keep("bwd.head.q_gnf", q_gnf)
    keep("bwd.head.e_blk_gnf", e_gnf)
    for k, v in dr2.items():
        keep("bwd.head." + k, v)
    keep("bwd.head.q_gxL", g_out)
    keep("bwd.head.e_blk_gxL", e_gout)
    keep("bwd.head.a_floor_dl", c_h2.floor)

    # Head wgrad: H3 + H4 (g_dU on 1-limb x_op_final^T, grid -op_frac_f).
    xof_t = x_op_final.transpose(0, 1).contiguous()
    n_du, a_du, b_du, _, _ = _wgrad(dl.transpose(0, 1).contiguous(), g_dl, xof_t,
                                    -op_frac_f, "H3", "H4", tel, recipe="v2.6")
    du = Grad(n_du, a_du, b_du, -18, "mat")

    for l in reversed(range(shape.n_layers)):
        nm = layer_names(l)
        rec = fw["layers"][l]  # type: ignore[index]
        pre = f"bwd.L{l}."
        go_rows = blocks_to_rows(e_gout)
        # MLP: L1 + N1 + N1b (gs = q_gh * up_int).
        n_gh, e_gh_in, nz_gh, _ = _dgrad(g_out, go_rows, wc[nm["w_down"]], 128,
                                         f"L{l}.L1", tel, recipe="v2.6")
        (q_gh,), e_gh, nz_ghb = block_norm(
            [Leg(n_gh, e_gh_in, nz_gh, "l2", 0, "N1")], 23, f"L{l}.N1", tel, recipe="v2.6")
        up_int: torch.Tensor = rec["up_int"]  # type: ignore[assignment]
        up_frac = int(rec["up_frac"])  # type: ignore[arg-type]
        if up_int.numel():
            if int(up_int.min()) < UP_INT_LO or int(up_int.max()) >= UP_INT_HI:
                raise ValueError(
                    f"UpRange layer {l}: min={int(up_int.min())} max={int(up_int.max())}"
                )
            if tel is not None:
                tel.record_up_int(int(up_int.abs().max()))
        up4 = up_int.view(bsz, 1, s, dff)
        gs_raw = q_gh * up4
        check_lt(gs_raw, LIMIT_62, f"L{l}.N1b_GS")
        gh_rows = blocks_to_rows(e_gh)
        gh_nz_rows = blocks_to_rows(nz_ghb.to(I64)).bool()
        (q_gs,), e_gs, _ = block_norm(
            [Leg(gs_raw, gh_rows - up_frac, gh_nz_rows, "l2", 0, "N1b")],
            23, f"L{l}.N1b", tel, recipe="v2.6")
        ga = q_gs * rec["dsilu"].view(bsz, 1, s, dff)  # type: ignore[union-attr]
        gb = q_gh * rec["silu"].view(bsz, 1, s, dff)  # type: ignore[union-attr]
        check_lt(ga, 1 << 33, f"L{l}.GA_V26")
        check_lt(gb, 1 << 42, f"L{l}.GB_V26")
        gs_rows = blocks_to_rows(e_gs)
        # L3 + N2, L5 + N3 (shared e_blk_gn_mlp, W_q = 22).
        n_g, e_g, nz_g, _ = _dgrad(ga, gs_rows - 9, wc[nm["w_gate"]], 128,
                                   f"L{l}.L3", tel, recipe="v2.6")
        n_u, e_u, nz_u, _ = _dgrad(gb, gh_rows - 9, wc[nm["w_up"]], 128,
                                   f"L{l}.L5", tel, recipe="v2.6")
        (q_g, q_u), e_gnm, nz_gnm = block_norm(
            [Leg(n_g, e_g, nz_g, "l2", 0, "N2"), Leg(n_u, e_u, nz_u, "l2", 0, "N3")],
            22, f"L{l}.N2N3", tel, recipe="v2.6")
        gn_mlp = q_g + q_u
        # N4 (frozen-gamma drmsnorm on normed_op) + N5 (residual, sh>=24 flush).
        nm_op: torch.Tensor = rec["normed_op"]  # type: ignore[assignment]
        nm_op_frac = int(rec["normed_op_frac"])  # type: ignore[arg-type]
        leg4, dr4 = drms_leg_v26(
            gn_mlp, e_gnm, nz_gnm, nm_op.view(bsz, 1, s, d), nm_op_frac,
            rec["u2"].view(bsz, 1, s), f"L{l}.N4", "N4", tel, mode="l2")  # type: ignore[union-attr]
        leg5 = Leg(g_out, go_rows, blocks_to_rows(nz_gout.to(I64)).bool(), "res", 1, "N5")
        (q_xc, q_res), e_ga, nz_ga = block_norm([leg4, leg5], 22, f"L{l}.N4N5", tel, recipe="v2.6")
        g_attn = q_res + q_xc
        # MLP wgrads (no L7 / L30 gain grad).
        tok_go = _tile_grid(e_gout)
        go_t = _flat_rows(g_out).transpose(0, 1).contiguous()
        hop_t = rec["hop"].transpose(0, 1).contiguous()  # type: ignore[union-attr]
        n_dn, a_dn, b_dn, _, _ = _wgrad(go_t, tok_go, hop_t, -FRAC,
                                        f"L{l}.L2", f"L{l}.L23", tel, recipe="v2.6")
        nm_op_t = nm_op.transpose(0, 1).contiguous()
        n_gt, a_gt, b_gt, c24, _ = _wgrad(
            _flat_rows(ga).transpose(0, 1).contiguous(), _tile_grid(e_gs) - 9,
            nm_op_t, -nm_op_frac, f"L{l}.L4", f"L{l}.L24", tel, recipe="v2.6")
        n_up, a_up, b_up, _, _ = _wgrad(
            _flat_rows(gb).transpose(0, 1).contiguous(), _tile_grid(e_gh) - 9,
            nm_op_t, -nm_op_frac, f"L{l}.L6", f"L{l}.L24", tel, cb=c24, recipe="v2.6")
        ig[nm["w_down"]] = [Grad(n_dn, a_dn, b_dn, -18, "mat")]
        ig[nm["w_gate"]] = [Grad(n_gt, a_gt, b_gt, -18, "mat")]
        ig[nm["w_up"]] = [Grad(n_up, a_up, b_up, -18, "mat")]

        # Attention: L8 + N6 (gavn).
        ga_rows = blocks_to_rows(e_ga)
        n_av, e_av, nz_av, _ = _dgrad(g_attn, ga_rows, wc[nm["wo"]], 128,
                                      f"L{l}.L8", tel, recipe="v2.6")
        (q_gavn,), e_gavn, _ = block_norm(
            [Leg(n_av, e_av, nz_av, "l2", 0, "N6")], 23, f"L{l}.N6", tel, recipe="v2.6")
        gavn_h = q_gavn.view(bsz, s, nh, dh).transpose(1, 2).contiguous()
        gavn_rows = blocks_to_rows(e_gavn).unsqueeze(-1)
        # L10 + L29 + N7 (gp = gavn @ V^T), N8 (Qcap = 2^23 + 64), gsc.
        c10 = cast_act(gavn_h, gavn_rows, dh, "row", f"L{l}.L10", tel, recipe="v2.6")
        c29 = cast_act(rec["v"], -FRAC, dh, "all", f"L{l}.L29", tel, recipe="v2.6")  # type: ignore[arg-type]
        n_gp = gemm(c10, c29, tel)
        e_gp_in = c10.floor + c29.floor[..., :1] - 18
        (q_gp,), e_gp, _ = block_norm(
            [Leg(n_gp, e_gp_in, c10.row_nz, "l2", 0, "N7")], 23, f"L{l}.N7", tel, recipe="v2.6")
        p: torch.Tensor = rec["p"]  # type: ignore[assignment]
        dsm = n8_dsm_v26(q_gp, p, tel)
        gsc = p * (q_gp - dsm.unsqueeze(-1))
        check_lt(gsc, (1 << 48) + (1 << 30) + 1, f"L{l}.GSC_V26")
        gsc_rows = (blocks_to_rows(e_gp) - 27).unsqueeze(-1)
        # L14 + L27 + N9 (gqr = gsc @ K, 3-limb flush at sh >= 60).
        c14 = cast_act(gsc, gsc_rows, 128, "row", f"L{l}.L14", tel, recipe=recipe)
        c27 = cast_act(rec["k_rot"].transpose(-1, -2).contiguous(), -FRAC, 128,  # type: ignore[union-attr]
                       "all", f"L{l}.L27", tel, recipe=recipe)
        n_gqr = gemm(c14, c27, tel)
        (q_gqr,), e_gqr, _ = block_norm(
            [Leg(n_gqr, c14.floor + c27.floor[..., :1] - 18, c14.row_nz, "l3", 0, "N9")],
            23, f"L{l}.N9", tel, recipe=recipe)
        # L15 + L28 + N10 (gkr = sum_h gsc_h^T @ Q_h, W_q = 21, 3-limb).
        gp_tiles = (e_gp - 27).view(bsz, 1, 1, nb)
        c15 = cast_act(gsc.transpose(-1, -2).contiguous(), gp_tiles, 128,
                       "row", f"L{l}.L15", tel, recipe=recipe)
        c28 = cast_act(rec["q_rot"].transpose(-1, -2).contiguous(), -FRAC, 128,  # type: ignore[union-attr]
                       "all", f"L{l}.L28", tel, recipe=recipe)
        n_gk = gemm(c15, c28, tel)
        (q_gk,), e_dk, _ = block_norm(
            [Leg(n_gk, c15.floor + c28.floor[..., :1] - 18, c15.row_nz, "l3", 0, "N10")],
            21, f"L{l}.N10", tel, recipe=recipe)
        gkr = q_gk.sum(1, keepdim=True)
        # L13 + L11 + N11 (gv = sum_h P_h^T @ gavn_h, W_q = 21, 3-limb).
        c13 = cast_act(p.transpose(-1, -2).contiguous(), -P_FRAC, 128,
                       "row", f"L{l}.L13", tel, recipe=recipe)
        c11 = cast_act(gavn_h.transpose(-1, -2).contiguous(), e_gavn.view(bsz, 1, 1, nb), 128,
                       "all", f"L{l}.L11", tel, recipe=recipe)
        n_gv = gemm(c13, c11, tel)
        (q_gv,), e_dv, _ = block_norm(
            [Leg(n_gv, c13.floor + c11.floor[..., :1] - 18, c13.row_nz, "l3", 0, "N11")],
            21, f"L{l}.N11", tel, recipe=recipe)
        gv = q_gv.sum(1, keepdim=True)
        # RoPE VJP; L16 is token-major 256 x (4 x 64) with shared per-token a_floor_gqp[s].
        gqp = q_gqr * tables.cos + rot_half_t(q_gqr * tables.sin)
        gkp = gkr * tables.cos + rot_half_t(gkr * tables.sin)
        gqp_tok = gqp.transpose(1, 2).reshape(bsz, 1, s, d)
        # L16 + N12, L18 + N13, L20 + N14 (shared e_blk_gn1, W_q = 21).
        n_q, e_q, nz_q, c16 = _dgrad(gqp_tok, blocks_to_rows(e_gqr) - 14, wc[nm["wq"]], dh,
                                     f"L{l}.L16", tel, recipe="v2.6")
        n_k, e_k, nz_k, _ = _dgrad(gkp, blocks_to_rows(e_dk) - 14, wc[nm["wk"]], dh,
                                   f"L{l}.L18", tel, recipe="v2.6")
        n_v, e_v, nz_v, _ = _dgrad(gv, blocks_to_rows(e_dv), wc[nm["wv"]], dh,
                                   f"L{l}.L20", tel, recipe="v2.6")
        (qq, qk, qv), e_gn1, nz_gn1 = block_norm(
            [Leg(n_q, e_q, nz_q, "l2", 0, "N12"),
             Leg(n_k, e_k, nz_k, "l2", 0, "N13"),
             Leg(n_v, e_v, nz_v, "l2", 0, "N14")],
            21, f"L{l}.N12N14", tel, recipe="v2.6")
        gn1 = qq + qk + qv
        # N15 (frozen-gamma drmsnorm on n1_op) + N16 (residual, sh>=24 flush).
        n1_op: torch.Tensor = rec["n1_op"]  # type: ignore[assignment]
        n1_op_frac = int(rec["n1_op_frac"])  # type: ignore[arg-type]
        leg15, dr15 = drms_leg_v26(
            gn1, e_gn1, nz_gn1, n1_op.view(bsz, 1, s, d), n1_op_frac,
            rec["u1"].view(bsz, 1, s), f"L{l}.N15", "N15", tel, mode="l2")  # type: ignore[union-attr]
        leg16 = Leg(g_attn, ga_rows, blocks_to_rows(nz_ga.to(I64)).bool(), "res", 1, "N16")
        (q_xa, q_at), e_gx, nz_gx = block_norm([leg15, leg16], 22, f"L{l}.N15N16", tel, recipe="v2.6")
        g_x = q_at + q_xa
        # Attention wgrads (no L22 / L31 gain grad).
        n1_op_t = n1_op.transpose(0, 1).contiguous()
        n_wo, a_wo, b_wo, _, _ = _wgrad(
            _flat_rows(g_attn).transpose(0, 1).contiguous(), _tile_grid(e_ga),
            rec["av_norm"].transpose(0, 1).contiguous(), -FRAC,  # type: ignore[union-attr]
            f"L{l}.L9", f"L{l}.L25", tel, recipe="v2.6")
        n_wq, a_wq, b_wq, c26, _ = _wgrad(
            _flat_rows(gqp_tok).transpose(0, 1).contiguous(), _tile_grid(e_gqr) - 14,
            n1_op_t, -n1_op_frac, f"L{l}.L17", f"L{l}.L26", tel, recipe="v2.6")
        n_wk, a_wk, b_wk, _, _ = _wgrad(
            _flat_rows(gkp).transpose(0, 1).contiguous(), _tile_grid(e_dk) - 14,
            n1_op_t, -n1_op_frac, f"L{l}.L19", f"L{l}.L26", tel, cb=c26, recipe="v2.6")
        n_wv, a_wv, b_wv, _, _ = _wgrad(
            _flat_rows(gv).transpose(0, 1).contiguous(), _tile_grid(e_dv),
            n1_op_t, -n1_op_frac, f"L{l}.L21", f"L{l}.L26", tel, cb=c26, recipe="v2.6")
        ig[nm["wo"]] = [Grad(n_wo, a_wo, b_wo, -18, "mat")]
        ig[nm["wq"]] = [Grad(n_wq, a_wq, b_wq, -18, "mat")]
        ig[nm["wk"]] = [Grad(n_wk, a_wk, b_wk, -18, "mat")]
        ig[nm["wv"]] = [Grad(n_wv, a_wv, b_wv, -18, "mat")]
        if record is not None:
            for name, val in (("q_gout", g_out), ("e_blk_gout", e_gout), ("q_gh", q_gh),
                              ("e_blk_gh", e_gh), ("q_gs", q_gs), ("e_blk_gs", e_gs),
                              ("gn_mlp", gn_mlp), ("e_blk_gn_mlp", e_gnm),
                              ("grad_attn", g_attn), ("e_blk_gattn", e_ga),
                              ("q_gavn", q_gavn), ("e_blk_gavn", e_gavn), ("q_gp", q_gp),
                              ("e_blk_gp", e_gp), ("dsm", dsm), ("q_gqr", q_gqr),
                              ("e_blk_gqr", e_gqr), ("gkr", gkr), ("e_blk_dk", e_dk),
                              ("gv", gv), ("e_blk_dv", e_dv),
                              ("a_floor_gqp", c16.floor.view(bsz, s)),
                              ("gn1", gn1), ("e_blk_gn1", e_gn1),
                              ("grad_x", g_x), ("e_blk_gx", e_gx)):
                record[pre + name] = val
            for tag, dr in (("mlp.", dr4), ("attn.", dr15)):
                for k, v in dr.items():
                    record[pre + tag + k] = v
        g_out, e_gout, nz_gout = g_x, e_gx, nz_gx

    # H6: E4M3 grad_x_0 scatter into the tied embedding (leg B).
    c_h6 = cast_act(_flat_rows(g_out).transpose(0, 1).contiguous(), _tile_grid(e_gout), 128,
                    "row", "H6", tel, recipe="v2.6")
    n_sc = torch.zeros((shape.vocab, d), dtype=I64, device=tok.device)
    n_sc.index_add_(0, tok.reshape(-1), c_h6.sc().transpose(0, 1).contiguous())
    check_lt(n_sc, LIMIT_62, "EMB_SCAT")
    ig[EMB] = [du, Grad(n_sc, c_h6.floor, None, -9, "scat")]
    return _finalize_grads(ig, tel)


def _finalize_grads(ig: Dict[str, List[Grad]], tel: Optional[B3Telemetry]
                    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, List[Grad]]]:
    grads: Dict[str, torch.Tensor] = {}
    max_bits = 0
    n_elems = 0
    for name, legs in ig.items():
        acc: Optional[torch.Tensor] = None
        for gr in legs:
            mx = int(gr.n.abs().max()) if gr.n.numel() else 0
            if mx >= LIMIT_62:
                if tel is not None:
                    tel.grad_n_violations += 1
                raise ValueError(f"GRAD_N_GE_2P62 {name}")
            max_bits = max(max_bits, mx.bit_length())
            if tel is not None and mx > tel.max_grad_n:
                tel.max_grad_n, tel.max_grad_n_tensor = mx, name
            v, subn = castin_fp32(gr.n, gr.e_g())
            if tel is not None:
                tel.castin_subnormal += subn
            acc = v if acc is None else (acc + v)
        n_elems += legs[0].n.numel()
        grads[name] = acc  # type: ignore[assignment]
    if tel is not None:
        tel.max_grad_n_bits = max(tel.max_grad_n_bits, max_bits)
        tel.n_grad_tensors = len(grads)
        tel.n_grad_elems = n_elems
    return grads, ig


# ---------------------------------------------------------------------------
# Standalone CLI: v2.2 non-regression check, v2.6 self-test, v2.6 fixture.
# ---------------------------------------------------------------------------

_K1_DIR = Path(__file__).resolve().parent
_PROMOTED_V22_FILES = {
    (_K1_DIR / "b3_twin_fixture.json").resolve(),
    (_K1_DIR / "b3_twin_fixture.npz").resolve(),
    (_K1_DIR / "b3_twin_fixture_debug.npz").resolve(),
}
_DEFAULT_TOKENS = Path("/tmp/k1b3/ts_head513.bin")
_FWD_KEYS_BASE = ("x_in", "u1", "n1_pre", "n1", "q_rot", "k_rot", "v", "p", "av_norm", "h",
                  "u2", "np_pre", "nm", "up", "gate", "gcode", "hop")
_FWD_KEYS_V26_EXTRA = ("n1_op", "normed_op", "up_int")


def _to_np(t: torch.Tensor) -> "np.ndarray":
    import numpy as np
    a = t.detach().cpu()
    if a.dtype == torch.int64:
        if a.numel() and int(a.abs().max()) < (1 << 31):
            return a.to(torch.int32).numpy()
        return a.numpy()
    if a.dtype == torch.bool:
        return a.to(torch.uint8).numpy()
    return a.numpy()


def _array_sha(name: str, a: "np.ndarray") -> str:
    import numpy as np
    h = hashlib.sha256()
    h.update(f"{name}|{a.dtype.str}|{list(a.shape)}|".encode())
    h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def _fixture_digest(arrays: Dict[str, "np.ndarray"]) -> Tuple[str, Dict[str, str]]:
    shas = {k: _array_sha(k, arrays[k]) for k in sorted(arrays)}
    h = hashlib.sha256()
    for k, v in shas.items():
        h.update(f"{k} {v}\n".encode())
    return h.hexdigest(), shas


def _compare_arrays(exp: Dict[str, "np.ndarray"], got: Dict[str, "np.ndarray"],
                    limit: int = 20) -> List[Dict[str, object]]:
    import numpy as np
    out: List[Dict[str, object]] = []
    for k in sorted(exp):
        if k not in got:
            out.append({"name": k, "why": "missing"})
        else:
            a, b = exp[k], got[k]
            if a.shape != b.shape:
                out.append({"name": k, "why": f"shape {a.shape} vs {b.shape}"})
            elif a.dtype.kind == "f" or b.dtype.kind == "f":
                if a.dtype != b.dtype:
                    out.append({"name": k, "why": f"dtype {a.dtype} vs {b.dtype}"})
                else:
                    ut = np.dtype(f"u{a.itemsize}")
                    av = np.ascontiguousarray(a).reshape(-1).view(ut)
                    bv = np.ascontiguousarray(b).reshape(-1).view(ut)
                    diff = np.flatnonzero(av != bv)
                    if diff.size:
                        out.append({"name": k, "why": f"{diff.size} elems differ (bitwise)",
                                    "first_flat_index": int(diff[0])})
            else:
                eq = np.array_equal(a.astype(np.int64), b.astype(np.int64))
                if not eq:
                    diff = np.flatnonzero(
                        a.astype(np.int64).reshape(-1) != b.astype(np.int64).reshape(-1))
                    out.append({"name": k, "why": f"{diff.size} elems differ",
                                "first_flat_index": int(diff[0])})
        if len(out) >= limit:
            break
    for k in sorted(set(got) - set(exp)):
        if len(out) >= limit:
            break
        out.append({"name": k, "why": "unexpected"})
    return out


def _export_step(pfx: str, fw: Dict[str, object], ig: Dict[str, List[Grad]],
                 grads: Dict[str, torch.Tensor], record: Dict[str, torch.Tensor],
                 arrays: Dict[str, "np.ndarray"], debug: Dict[str, "np.ndarray"],
                 recipe: str) -> None:
    import numpy as np
    arrays[pfx + "in.tok"] = _to_np(fw["tok"].to(torch.int64))  # type: ignore[union-attr]
    arrays[pfx + "in.tgt"] = _to_np(fw["tgt"].to(torch.int64))  # type: ignore[union-attr]
    arrays[pfx + "in.em"] = _to_np(fw["em"].to(torch.int64))    # type: ignore[union-attr]
    wc: Dict[str, WCast] = fw["wc"]  # type: ignore[assignment]
    for name, w in wc.items():
        arrays[f"{pfx}w.{name}.code"] = code_from_m0(w.m0).cpu().numpy()
        arrays[f"{pfx}w.{name}.e_tile"] = _to_np(w.e)
        arrays[f"{pfx}w.{name}.nz_tile"] = _to_np(w.nz)
        arrays[f"{pfx}w.{name}.floor"] = np.array(w.floor, dtype=np.int32)
        if recipe in V26_FAMILY:
            assert w.s_t is not None and w.w_frac is not None
            arrays[f"{pfx}w.{name}.s_T"] = np.array(w.s_t, dtype=np.int32)
            arrays[f"{pfx}w.{name}.w_frac"] = np.array(w.w_frac, dtype=np.int32)
    gam: Dict[str, torch.Tensor] = fw["gam"]  # type: ignore[assignment]
    gam_e: Dict[str, int] = fw["gam_e"]       # type: ignore[assignment]
    for name, g in gam.items():
        arrays[f"{pfx}gamma_int.{name}"] = _to_np(g)
        arrays[f"{pfx}e_gamma.{name}"] = np.array(int(gam_e[name]), dtype=np.int32)
    layers: List[Dict[str, object]] = fw["layers"]  # type: ignore[assignment]
    for l, rec in enumerate(layers):
        for k in _FWD_KEYS_BASE:
            arrays[f"{pfx}fwd.L{l}.{k}"] = _to_np(rec[k])  # type: ignore[arg-type]
        if recipe in V26_FAMILY:
            for k in _FWD_KEYS_V26_EXTRA:
                arrays[f"{pfx}fwd.L{l}.{k}"] = _to_np(rec[k])  # type: ignore[arg-type]
            for sk in ("n1_op_frac", "normed_op_frac", "up_frac"):
                arrays[f"{pfx}fwd.L{l}.{sk}"] = np.array(int(rec[sk]), dtype=np.int32)  # type: ignore[arg-type]
    for k in ("x_L", "uf", "nf_pre", "nf", "n_lg", "e_lg", "ce_p", "ce_den", "dl"):
        arrays[f"{pfx}fwd.head.{k}"] = _to_np(fw[k])  # type: ignore[arg-type]
    for k in ("g_dl", "mant", "sh_loss", "n_tgt"):
        arrays[f"{pfx}fwd.head.{k}"] = np.array(int(fw[k]), dtype=np.int64)  # type: ignore[arg-type]
    if recipe in V26_FAMILY:
        arrays[f"{pfx}fwd.head.normed_final_int"] = _to_np(fw["normed_final_int"])  # type: ignore[arg-type]
        arrays[f"{pfx}fwd.head.x_final_frac"] = np.array(int(fw["x_final_frac"]), dtype=np.int32)  # type: ignore[arg-type]
        arrays[f"{pfx}fwd.head.final_rf_frac"] = np.array(int(fw["final_rf_frac"]), dtype=np.int32)  # type: ignore[arg-type]
        arrays[f"{pfx}fwd.head.F"] = np.array(int(fw["head_F"]), dtype=np.int32)  # type: ignore[arg-type]
    for name, legs in ig.items():
        tags = ["dU", "scat"] if name == EMB else [""]
        for tag, gr in zip(tags, legs):
            base = f"{pfx}grad.{name}" + (f".{tag}" if tag else "")
            arrays[base + ".N"] = gr.n.detach().cpu().numpy()
            arrays[base + ".a_floor"] = _to_np(gr.a_floor)
            if gr.b_floor is not None:
                arrays[base + ".b_floor"] = _to_np(gr.b_floor)
            arrays[base + ".e_off"] = np.array(gr.off, dtype=np.int32)
        arrays[f"{pfx}grad.{name}.fp32"] = grads[name].detach().cpu().numpy()
    for k, v in record.items():
        debug[pfx + k] = _to_np(v)


def _import_k1_helpers():
    if str(_K1_DIR.parent) not in sys.path:
        sys.path.insert(0, str(_K1_DIR.parent))
    from k1.config import get_arm_config, get_model_config
    from k1.exact_ops import ExactFP32AdamW, StepTelemetry
    from k1.model import LlamaModel
    return get_model_config, get_arm_config, LlamaModel, ExactFP32AdamW, StepTelemetry


def verify_v22_fixture(fixture_base: Path) -> bool:
    """Verify recipe='v2.2' reproduces the promoted v2.2 fixture bit-for-bit."""
    import numpy as np
    json_path = fixture_base.with_suffix(".json")
    npz_path = fixture_base.with_suffix(".npz")
    dbg_path = fixture_base.parent / (fixture_base.name + "_debug.npz")
    manifest = json.loads(json_path.read_text(encoding="utf-8"))
    with np.load(npz_path) as z:
        exp_arr = {k: z[k] for k in z.files}
    with np.load(dbg_path) as z:
        exp_dbg = {k: z[k] for k in z.files}

    get_model_config, _, _, _, _ = _import_k1_helpers()
    cfg = get_model_config("nano8m")
    shape = Shape.from_cfg(cfg)
    dev = torch.device("cpu")
    tables = Tables(shape, dev)

    got_arr: Dict[str, np.ndarray] = {}
    got_dbg: Dict[str, np.ndarray] = {}
    got_arr["tab.rope_cos"] = _to_np(tables.cos)
    got_arr["tab.rope_sin"] = _to_np(tables.sin)
    got_arr["tab.silu_m0"] = _to_np(tables.silu)
    got_arr["tab.dsilu_m0"] = _to_np(tables.dsilu)
    for tag, (_in_f, _hi, lo_bits, out_f) in (("ce", CE_EXP_CFG), ("attn", ATTN_EXP_CFG)):
        got_arr[f"tab.exp_{tag}"] = np.array(exp_table(_in_f, lo_bits, out_f), dtype=np.int32)

    all_names = grad_param_names(shape.n_layers, recipe="v2.2")
    for step in (1, 2):
        pfx = f"s{step}."
        params: Dict[str, torch.Tensor] = {}
        for name in all_names:
            code_key = f"{pfx}w.{name}.code"
            if code_key in exp_arr:
                code = torch.from_numpy(exp_arr[code_key]).to(torch.uint8)
                e_tile = torch.from_numpy(exp_arr[f"{pfx}w.{name}.e_tile"]).to(I64)
                nz_tile = torch.from_numpy(exp_arr[f"{pfx}w.{name}.nz_tile"]).to(torch.bool)
                r, c = code.shape
                tr, tc = min(128, r), min(128, c)
                ef = e_tile.repeat_interleave(tr, 0).repeat_interleave(tc, 1)
                nzf = nz_tile.repeat_interleave(tr, 0).repeat_interleave(tc, 1)
                w64 = m0_from_code(code).to(F64) * pow2_f64(ef - 9)
                w64 = torch.where(nzf, w64, torch.zeros_like(w64))
                params[name] = w64.to(torch.float32)
            else:
                gi = torch.from_numpy(exp_arr[f"{pfx}gamma_int.{name}"]).to(I64)
                eg = int(exp_arr[f"{pfx}e_gamma.{name}"])
                params[name] = (gi.to(F64) * (2.0 ** eg)).to(torch.float32)
        tok = torch.from_numpy(exp_arr[pfx + "in.tok"].astype(np.int64))
        tgt = torch.from_numpy(exp_arr[pfx + "in.tgt"].astype(np.int64))
        em = torch.from_numpy(exp_arr[pfx + "in.em"].astype(np.int64))
        tel = B3Telemetry()
        rec: Dict[str, torch.Tensor] = {}
        with torch.no_grad():
            fw = forward(params, shape, tables, tok, tgt, em, tel, recipe="v2.2")
            grads, ig = backward(fw, shape, tables, tel, record=rec, recipe="v2.2")
        _export_step(pfx, fw, ig, grads, rec, got_arr, got_dbg, recipe="v2.2")

    mism_main = _compare_arrays(exp_arr, got_arr, limit=20)
    mism_dbg = _compare_arrays(exp_dbg, got_dbg, limit=20)
    dig_main, _ = _fixture_digest(got_arr)
    dig_dbg, _ = _fixture_digest(got_dbg)
    ok = (
        len(mism_main) == 0
        and len(mism_dbg) == 0
        and dig_main == manifest["digest_sha256"]
        and dig_dbg == manifest["debug_digest_sha256"]
    )
    print(f"[{'PASS' if ok else 'FAIL'}] v2.2 non-regression vs {fixture_base.name}: "
          f"main_arrays={len(got_arr)} mism={len(mism_main)} digest={dig_main} "
          f"(expected {manifest['digest_sha256']}); "
          f"dbg_arrays={len(got_dbg)} mism={len(mism_dbg)} dbg_digest={dig_dbg} "
          f"(expected {manifest['debug_digest_sha256']})")
    if not ok:
        if mism_main:
            print("  main mismatches:", mism_main[:5])
        if mism_dbg:
            print("  debug mismatches:", mism_dbg[:5])
    return ok


def _ste_reference_v26(fw: Dict[str, object], shape: Shape, tables: Tables
                       ) -> Tuple[Dict[str, torch.Tensor], float]:
    """Float64 straight-through reference on dequantized v2.6 weights (frozen gamma=1)."""
    import torch.nn.functional as F
    wc: Dict[str, WCast] = fw["wc"]  # type: ignore[assignment]
    tok: torch.Tensor = fw["tok"]    # type: ignore[assignment]
    tgt: torch.Tensor = fw["tgt"]    # type: ignore[assignment]
    em: torch.Tensor = fw["em"]      # type: ignore[assignment]
    W: Dict[str, torch.Tensor] = {}
    for n, c in wc.items():
        ef = c.e.repeat_interleave(c.tr, 0).repeat_interleave(c.tc, 1)
        W[n] = (c.m0.to(F64) * pow2_f64(ef - 9)).requires_grad_(True)
    cos = tables.cos.to(F64) / (1 << ROPE_FRAC)
    sin = tables.sin.to(F64) / (1 << ROPE_FRAC)
    bsz, s = tok.shape
    t = bsz * s
    nh, dh, d = shape.n_heads, shape.dh, shape.d
    causal = torch.ones(s, s, dtype=torch.bool, device=tok.device).tril()

    def rms(x):
        return x / torch.sqrt((x * x).mean(-1, keepdim=True) + RMS_EPS)

    def rot(x):
        h = x.shape[-1] // 2
        return torch.cat((-x[..., h:], x[..., :h]), dim=-1)

    x = W[EMB][tok.reshape(-1)]
    for l in range(shape.n_layers):
        nm = layer_names(l)
        n1 = rms(x)
        q = (n1 @ W[nm["wq"]].T).view(bsz, s, nh, dh).transpose(1, 2)
        k = (n1 @ W[nm["wk"]].T).view(bsz, s, 1, dh).transpose(1, 2)
        v = (n1 @ W[nm["wv"]].T).view(bsz, s, 1, dh).transpose(1, 2)
        q = q * cos + rot(q) * sin
        k = k * cos + rot(k) * sin
        sc = (q @ k.transpose(-1, -2)) / math.sqrt(dh)
        sc = sc.masked_fill(~causal, float("-inf"))
        av = (torch.softmax(sc, -1) @ v).transpose(1, 2).reshape(t, d)
        h = x + av @ W[nm["wo"]].T
        nmd = rms(h)
        x = h + (F.silu(nmd @ W[nm["w_gate"]].T) * (nmd @ W[nm["w_up"]].T)) @ W[nm["w_down"]].T
    nf = rms(x)
    logits = nf @ W[EMB].T
    ce = F.cross_entropy(logits, tgt.reshape(-1), reduction="none")
    emf = em.reshape(-1).to(F64)
    loss = (ce * emf).sum() / emf.sum()
    loss.backward()
    return {n: W[n].grad for n in W}, float(loss.detach())


def selftest_v26(tokens_path: Optional[Path] = None, recipe: str = "v2.7") -> bool:
    """Clean-room v2.6/v2.7 unit, boundary, STE, and negative-control checks."""
    import numpy as np
    rows: List[Tuple[str, bool, int, str]] = []

    def check(name: str, ok: bool, count: int, detail: str = "") -> None:
        passed = bool(ok) and count > 0
        rows.append((name, passed, count, detail))
        print(f"[{'PASS' if passed else 'FAIL'}] {name} n={count} {detail}")

    # V1: Option (a) exact tie-to-even boundary at |N| = 2^40, W_q = 23 + W_q = 4 exhaustive 1..10000.
    cases = [
        ((1 << 40), 17, 1 << 23),
        (-(1 << 40), 17, -(1 << 23)),
        ((1 << 40) + (1 << 16), 17, 1 << 23),
        (-((1 << 40) + (1 << 16)), 17, -(1 << 23)),
        ((1 << 40) + (1 << 16) + 1, 18, 1 << 22),
        (-((1 << 40) + (1 << 16) + 1), 18, -(1 << 22)),
        ((1 << 23) + 1, 1, 1 << 22),
        ((1 << 24) + 1, 1, 1 << 23),
    ]
    bad = 0
    for val, exp_e, exp_q in cases:
        n = torch.zeros((1, 1, 128, 4), dtype=I64)
        n[0, 0, 0, 0] = val
        e_in = torch.zeros((1, 1, 128), dtype=I64)
        nz = torch.ones((1, 1, 128), dtype=torch.bool)
        (q,), eb, _ = block_norm([Leg(n, e_in, nz, "l2", 0, "N1")], 23, "tie_test", None, recipe="v2.6")
        if int(eb[0, 0]) != exp_e or int(q[0, 0, 0, 0]) != exp_q:
            bad += 1
    check("V1a Option(a) exact tie-to-even boundary (2^40, +2^16, +2^16+1, sh=1)",
          bad == 0, len(cases), f"bad={bad}")

    # V1b: Exhaustive uniqueness over 1..10,000 at W_q = 4 (Section 2.3 item 4).
    bad_u = 0
    for v_int in range(1, 10001):
        exp_e = 0
        while True:
            if exp_e == 0:
                qv = v_int
            else:
                half = 1 << (exp_e - 1)
                q0, rem = divmod(v_int, 1 << exp_e)
                qv = q0 + (1 if (rem > half or (rem == half and (q0 & 1))) else 0)
            if qv <= 16:
                break
            exp_e += 1
        clog = (v_int - 1).bit_length()
        sh0 = max(clog - 4, 0)
        sh_a = sh0
        if sh0 >= 2:
            sp = sh0 - 1
            q0, rem = divmod(v_int, 1 << sp)
            half = 1 << (sp - 1)
            qp = q0 + (1 if (rem > half or (rem == half and (q0 & 1))) else 0)
            if qp <= 16:
                sh_a = sp
        if sh_a != exp_e:
            bad_u += 1
    check("V1b Option(a) exhaustive uniqueness (1..10,000, W_q=4)", bad_u == 0, 10000, f"bad={bad_u}")

    # V2: Option (b) cross-block floor lifts quiet block to e_max - 6 and counts cnt_xfl_tight.
    n = torch.zeros((1, 1, 256, 4), dtype=I64)
    n[0, 0, 0, 0] = 1 << 33     # block 0: e_blk_a = 10
    n[0, 0, 128, 0] = 1 << 23   # block 1: e_blk_a = 0 -> lifted to 10 - 6 = 4
    e_in = torch.zeros((1, 1, 256), dtype=I64)
    nz = torch.ones((1, 1, 256), dtype=torch.bool)
    tel_b = B3Telemetry()
    (q,), eb, _ = block_norm([Leg(n, e_in, nz, "l2", 0, "N2")], 23, "optb_test", tel_b, recipe="v2.6")
    ok_b = (int(eb[0, 0]) == 10 and int(eb[0, 1]) == 4
            and int(q[0, 0, 128, 0]) == (1 << 19) and tel_b.cnt_xfl_tight == 1)
    check("V2 Option(b) cross-block floor lift & cnt_xfl_tight", ok_b, 2,
          f"eb={eb.tolist()} xfl={tel_b.cnt_xfl_tight}")

    # V3: Residual flush cutoff at sh == 24 (exact 0) vs sh == 23 (non-zero).
    n_res = torch.zeros((1, 1, 128, 4), dtype=I64)
    n_res[0, 0, 0, 0] = 1 << 23
    n_big = torch.zeros((1, 1, 128, 4), dtype=I64)
    n_big[0, 0, 0, 0] = 1 << 46  # forces e_blk = 24 on W_q=22
    e0 = torch.zeros((1, 1, 128), dtype=I64)
    nz0 = torch.ones((1, 1, 128), dtype=torch.bool)
    tel_r = B3Telemetry()
    (q_big, q_res), eb_r, _ = block_norm(
        [Leg(n_big, e0, nz0, "l2", 0, "N4"), Leg(n_res, e0, nz0, "res", 1, "N5")],
        22, "res24_test", tel_r, recipe="v2.6")
    ok_r = int(eb_r[0, 0]) == 24 and int(q_res.abs().max()) == 0 and tel_r.cnt_gout_sh_gt_24 == 128
    check("V3 residual flush cutoff at sh == 24 (exact 0)", ok_r, 128,
          f"eb={int(eb_r[0, 0])} res_max={int(q_res.abs().max())} cnt24={tel_r.cnt_gout_sh_gt_24}")

    # V4: N8 tie-to-even + Qcap(N8) = 2^23 + 64 boundary.
    p_sat = torch.full((1, 1, 1, 256), (1 << 16) + 1, dtype=I64)  # sum = 2^24 + 256 -> halve to 2^24 + 128
    p_sat[..., 128:] = 1 << 16
    q_gp_max = torch.full((1, 1, 1, 256), 1 << 23, dtype=I64)
    tel_n8 = B3Telemetry()
    dsm_max = n8_dsm_v26(q_gp_max, p_sat, tel_n8)
    # Exact tie-to-even at r_val == 2^24: dot_raw = 2^23 (odd midpoint 0.5 -> rounds to 0, r_val = 2^24).
    p_tie = torch.zeros((1, 1, 1, 256), dtype=I64)
    p_tie[0, 0, 0, 0] = 1 << 23
    q_tie = torch.ones((1, 1, 1, 256), dtype=I64)
    dsm_tie = n8_dsm_v26(q_tie, p_tie, tel_n8)
    # Over-cap positive control must fail.
    p_over = torch.full((1, 1, 1, 256), (1 << 16) + 2, dtype=I64)
    n8_caught = False
    try:
        n8_dsm_v26(q_gp_max, p_over, None)
    except ValueError:
        n8_caught = True
    check("V4 N8 Qcap=2^23+64, exact tie count, and over-cap refusal",
          int(dsm_max.item()) == QCAP_N8 and int(dsm_tie.item()) == 0 and tel_n8.cnt_n8_tie == 1 and n8_caught,
          3, f"dsm_max={int(dsm_max.item())} tie={tel_n8.cnt_n8_tie} caught={n8_caught}")

    # V5: exact_mm_wide vs int64 matmul for |a| < 2^35, |b| < 2^18.
    gen = torch.Generator().manual_seed(20261201)
    aw = torch.randint(-(1 << 34), 1 << 34, (17, 256), generator=gen, dtype=I64)
    bw = torch.randint(-(1 << 17), 1 << 17, (31, 256), generator=gen, dtype=I64)
    ok_w = torch.equal(exact_mm_wide(aw, bw), aw @ bw.T)
    check("V5 exact_mm_wide (3-limb) vs exact int64 matmul", ok_w, aw.shape[0] * bw.shape[0])

    # V6: HN0, NormVjpFrac, UpRange, GAIN_NOT_ONE negative controls.
    hn0_f_bad = False
    try:
        hn0_norm(torch.zeros((4, 4), dtype=I64), 36, None)
    except ValueError:
        hn0_f_bad = True
    hn0_r_bad = False
    try:
        hn0_norm(torch.full((4, 4), (1 << 34), dtype=I64), 28, None)
    except ValueError:
        hn0_r_bad = True
    vjp_f_bad = False
    try:
        drms_leg_v26(torch.zeros((1, 1, 128, 256), dtype=I64), torch.zeros((1, 1), dtype=I64),
                     torch.ones((1, 1), dtype=torch.bool), torch.zeros((1, 1, 128, 256), dtype=I64),
                     17, torch.ones((1, 1, 128), dtype=I64), "pc", "N4", None)
    except ValueError:
        vjp_f_bad = True
    sp_bad = False
    try:
        # 1-limb site H4 with huge value exceeding 448 * 2^16 trips ShiftPairLookup.
        x_huge = torch.zeros((2, 128), dtype=I64)
        x_huge[0, 0] = 1 << 30
        cast_act(x_huge, 0, 128, "row", "H4", None, recipe="v2.6")
    except ValueError:
        sp_bad = True
    check("V6 negative controls (HeadOpFrac, HeadOpRange, NormVjpFrac, ShiftPairLookup)",
          hn0_f_bad and hn0_r_bad and vjp_f_bad and sp_bad, 4)

    # V7: Full Nano 8M v2.6 forward + backward + STE cosine + frozen gain check + fault positive control.
    get_model_config, get_arm_config, LlamaModel, _, _ = _import_k1_helpers()
    cfg = get_model_config("nano8m")
    shape = Shape.from_cfg(cfg)
    dev = torch.device("cpu")
    tables = Tables(shape, dev)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    model = LlamaModel(cfg, get_arm_config("K1-7")).to(dev)
    params = dict(model.named_parameters())

    # Positive control: perturbing one gain word by 1 ulp must raise GAIN_NOT_ONE.
    bad_params = dict(params)
    bad_g = params[FINAL_NORM].detach().clone()
    bad_g.view(torch.int32)[0] ^= 1
    bad_params[FINAL_NORM] = bad_g
    gain_caught = False
    try:
        validate_frozen_gains(bad_params, shape)
    except ValueError:
        gain_caught = True
    check("V7a GAIN_NOT_ONE rejects 1-ulp gain perturbation", gain_caught, 1)

    p_tok = tokens_path or _DEFAULT_TOKENS
    raw = np.fromfile(p_tok, dtype=np.uint16)[:257]
    tok = torch.tensor(raw[:256].astype(np.int64), device=dev).view(1, 256)
    tgt = torch.tensor(raw[1:257].astype(np.int64), device=dev).view(1, 256)
    em = torch.ones_like(tgt)
    em[:, -1] = 0

    tel = B3Telemetry()
    rec: Dict[str, torch.Tensor] = {}
    with torch.no_grad():
        fw = forward(params, shape, tables, tok, tgt, em, tel, recipe=recipe)
        grads, ig = backward(fw, shape, tables, tel, record=rec, recipe=recipe)

    exp_names = set(grad_param_names(shape.n_layers, recipe=recipe))
    ok_counts = (set(grads) == exp_names and len(grads) == 57 and tel.n_grad_elems == 8_650_752
                 and tel.grad_n_violations == 0 and sum(tel.limb_overflow.values()) == 0
                 and tel.over13 == 0)
    check(f"V7b Nano 8M {recipe} grad counts (57 mats, 8,650,752 params), 0 violations/overflows",
          ok_counts, len(grads),
          f"elems={tel.n_grad_elems} maxN={tel.max_grad_n_bits}b ({tel.max_grad_n_tensor}) "
          f"op_frac=[{tel.op_frac_min},{tel.op_frac_max}] F={tel.head_F} "
          f"max_up_log2={tel.max_log2_up_int:.2f} xfl={tel.cnt_xfl_tight}")

    # V7c: STE float64 cosine check across all 57 weight tensors.
    ste_g, ste_loss = _ste_reference_v26(fw, shape, tables)
    cos_vals: List[float] = []
    min_name, min_cos = "", 2.0
    for n in sorted(grads):
        a64 = grads[n].reshape(-1).to(F64)
        b64 = ste_g[n].reshape(-1).to(F64)
        den = float(a64.norm() * b64.norm())
        c = float((a64 * b64).sum()) / den if den > 0 else float("nan")
        cos_vals.append(c)
        if c < min_cos:
            min_cos, min_name = c, n
    med_cos = statistics.median(cos_vals)
    loss_diff = abs(float(fw["loss_masked"]) - ste_loss)
    check(f"V7c {recipe} STE float64 gradient cosine across all 57 matrices",
          min_cos > 0.90 and med_cos > 0.99 and loss_diff < 5e-3,
          len(cos_vals),
          f"min={min_cos:.4f} ({min_name}) med={med_cos:.5f} |dloss|={loss_diff:.2e}")

    # V7d: Bitwise determinism on repeat run.
    with torch.no_grad():
        fw2 = forward(params, shape, tables, tok, tgt, em, B3Telemetry(), recipe=recipe)
        grads2, _ = backward(fw2, shape, tables, B3Telemetry(), recipe=recipe)
    det_bad = sum(
        1 for n in grads
        if not torch.equal(grads[n].view(torch.int32), grads2[n].view(torch.int32))
    )
    check(f"V7d {recipe} bitwise determinism (repeat run)", det_bad == 0, len(grads), f"bad={det_bad}")

    # V7e: Positive control: +1 scale drift at L3.L1 changes grads.
    global FAULT_SITE
    FAULT_SITE = "L3.L1"
    try:
        with torch.no_grad():
            fwf = forward(params, shape, tables, tok, tgt, em, B3Telemetry(), recipe=recipe)
            gf, _ = backward(fwf, shape, tables, B3Telemetry(), recipe=recipe)
    finally:
        FAULT_SITE = None
    changed = [n for n in sorted(grads)
               if not torch.equal(grads[n].view(torch.int32), gf[n].view(torch.int32))]
    check("V7e positive control: +1 scale drift at L3.L1 detected",
          len(changed) > 0 and any("layers.3." in n or "layers.2." in n for n in changed),
          len(changed), f"first={changed[:3]}")

    # V7f: UpRange negative control + L16 a_floor_gqp shape + H4 x_op_final bound.
    up_saved = fw["layers"][7]["up_int"]  # type: ignore[index]
    up_bad = up_saved.clone()
    up_bad[0, 0] = UP_INT_HI
    fw["layers"][7]["up_int"] = up_bad  # type: ignore[index]
    up_caught = False
    try:
        with torch.no_grad():
            backward(fw, shape, tables, B3Telemetry(), recipe=recipe)
    except ValueError as exc:
        up_caught = "UpRange" in str(exc)
    finally:
        fw["layers"][7]["up_int"] = up_saved  # type: ignore[index]
    l16_ok = all(tuple(rec[f"bwd.L{l}.a_floor_gqp"].shape) == (1, 256) for l in range(shape.n_layers))
    h4_ok = int(rec["bwd.head.x_op_final"].abs().max()) <= (1 << (int(rec["bwd.head.op_frac_f"]) + 5))
    check("V7f UpRange refusal, L16 token-major a_floor_gqp[s], H4 x_op_final bound",
          up_caught and l16_ok and h4_ok, shape.n_layers + 2,
          f"up_caught={up_caught} l16_ok={l16_ok} h4_max={int(rec['bwd.head.x_op_final'].abs().max())}")

    # V8: v2.7 qcap 62-sh (FineWeb N1b) + >=2^62 refusal + N9-N11 3L sh=52.
    n_fw = torch.zeros((1, 1, 128, 2), dtype=I64)
    n_fw[0, 0, 0, 0] = (1 << 61) + (1 << 59)
    n_fw[0, 0, 0, 1] = -((1 << 61) + (1 << 58) - 12345)
    e0 = torch.zeros((1, 1, 128), dtype=I64)
    nz1 = torch.ones((1, 1, 128), dtype=torch.bool)
    (q_fw,), eb_fw, _ = block_norm([Leg(n_fw, e0, nz1, "l2", 0, "N1b")], 23, "v8_n1b", None, recipe=recipe)
    v8a_ok = int(eb_fw[0, 0]) == 39 and int(q_fw[0, 0, 0, 0]) == 5_242_880
    n_over = torch.zeros((1, 1, 128, 2), dtype=I64)
    n_over[0, 0, 0, 0] = (1 << 62) + 1
    v8b_caught = False
    try:
        block_norm([Leg(n_over, e0, nz1, "l2", 0, "N1b")], 23, "v8_over", None, recipe=recipe)
    except ValueError as exc:
        v8b_caught = "BOUND_EXCEEDED" in str(exc)
    n_sh52 = torch.zeros((1, 1, 128, 2), dtype=I64)
    e_sh52 = torch.zeros((1, 1, 128), dtype=I64)
    n_sh52[0, 0, 0, 0] = 1 << 23
    e_sh52[0, 0, 0] = 52
    n_sh52[0, 0, 1, 0] = 7 * (1 << 52)
    tel_52 = B3Telemetry()
    (q_52,), eb_52, _ = block_norm([Leg(n_sh52, e_sh52, nz1, "l3", 0, "N9")], 23, "v8_n9", tel_52, recipe=recipe)
    v8c_ok = int(eb_52[0, 0]) == 52 and int(q_52[0, 0, 1, 0]) == 7 and tel_52.flush_lossy_rows == 0
    check("V8 v2.7 qcap 62-sh (2^61+2^59 ok, 2^62+1 refused) + N9 3L sh=52 exact",
          v8a_ok and v8b_caught and v8c_ok, 3,
          f"eb={int(eb_fw[0, 0])} q0={int(q_fw[0, 0, 0, 0])} over_caught={v8b_caught} sh52_q={int(q_52[0, 0, 1, 0])}")

    all_ok = all(r[1] for r in rows)
    print(f"V26/V27 SELFTEST ({recipe}) {'PASS' if all_ok else 'FAIL'} ({sum(r[1] for r in rows)}/{len(rows)})")
    return all_ok


def build_v26_fixture(out_base: Path, tokens_path: Optional[Path] = None,
                      recipe: str = "v2.7") -> Dict[str, object]:
    """Generate 2-step Nano 8M v2.6/v2.7 twin fixture (frozen gamma=1)."""
    import numpy as np
    json_path = out_base.with_suffix(".json").resolve()
    npz_path = out_base.with_suffix(".npz").resolve()
    dbg_path = (out_base.parent / (out_base.name + "_debug.npz")).resolve()
    for p in (json_path, npz_path, dbg_path):
        if p in _PROMOTED_V22_FILES:
            raise RuntimeError(f"REFUSE_OVERWRITE_V22_FIXTURE {p}")

    p_tok = tokens_path or _DEFAULT_TOKENS
    tokens = np.fromfile(p_tok, dtype=np.uint16)
    if tokens.size < 513:
        raise ValueError(f"need 513 tokens in {p_tok}")
    tokens = tokens[:513]

    get_model_config, get_arm_config, LlamaModel, ExactFP32AdamW, StepTelemetry = _import_k1_helpers()
    cfg = get_model_config("nano8m")
    shape = Shape.from_cfg(cfg)
    dev = torch.device("cpu")
    tables = Tables(shape, dev)

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True, warn_only=True)
    model = LlamaModel(cfg, get_arm_config("K1-7")).to(dev)
    params = dict(model.named_parameters())
    o = get_arm_config("K1-7").optim
    opt = ExactFP32AdamW(model, lr=o.lr, betas=o.betas, eps=o.eps,
                         weight_decay=o.weight_decay, grad_clip=o.grad_clip)

    arrays: Dict[str, np.ndarray] = {}
    debug: Dict[str, np.ndarray] = {}
    arrays["tab.rope_cos"] = _to_np(tables.cos)
    arrays["tab.rope_sin"] = _to_np(tables.sin)
    arrays["tab.silu_m0"] = _to_np(tables.silu)
    arrays["tab.dsilu_m0"] = _to_np(tables.dsilu)
    for tag, (in_f, _hi, lo_bits, out_f) in (("ce", CE_EXP_CFG), ("attn", ATTN_EXP_CFG)):
        arrays[f"tab.exp_{tag}"] = np.array(exp_table(in_f, lo_bits, out_f), dtype=np.int32)

    steps_meta: List[Dict[str, object]] = []
    for step in (1, 2):
        validate_frozen_gains(params, shape)
        off = (step - 1) * 256
        x = torch.tensor(tokens[off: off + 256].astype(np.int64), device=dev).view(1, 256)
        y = torch.tensor(tokens[off + 1: off + 257].astype(np.int64), device=dev).view(1, 256)
        em = torch.ones_like(y)
        em[:, -1] = 0
        tel = B3Telemetry()
        record: Dict[str, torch.Tensor] = {}
        with torch.no_grad():
            fw = forward(params, shape, tables, x, y, em, tel, recipe=recipe)
            grads, ig = backward(fw, shape, tables, tel, record=record, recipe=recipe)

        # Ensure all 7 eligible 3L sites are present in cnt_2l_flush telemetry.
        for s_tag in ELIGIBLE_3L_SITES:
            tel.cnt_2l_flush.setdefault(s_tag, 0)
            tel.cnt_2l_flush_lossy.setdefault(s_tag, 0)

        _export_step(f"s{step}.", fw, ig, grads, record, arrays, debug, recipe=recipe)

        master_sha = hashlib.sha256()
        for n in sorted(params):
            master_sha.update(params[n].detach().cpu().numpy().tobytes())
        e_g_rng: Dict[str, List[int]] = {}
        nbits: Dict[str, int] = {}
        for name, legs in ig.items():
            eg = [gr.e_g() for gr in legs]
            e_g_rng[name] = [int(min(int(t.min()) for t in eg)), int(max(int(t.max()) for t in eg))]
            nbits[name] = max(int(gr.n.abs().max()).bit_length() for gr in legs)
        steps_meta.append({
            "step": step,
            "token_slot": [off, off + 257],
            "gamma_all_one": True,
            "gamma_entries_ne_1": 0,
            "loss_masked_f64": fw["loss_masked"],
            "loss_all_f64": fw["loss_all"],
            "n_tgt": fw["n_tgt"],
            "mant": fw["mant"],
            "sh_loss": fw["sh_loss"],
            "g_dl": fw["g_dl"],
            "master_fp32_sha256": master_sha.hexdigest(),
            "telemetry": tel.to_dict(),
            "n_bits_per_tensor": nbits,
            "e_g_range_per_tensor": e_g_rng,
        })
        print(f"[v2.6 fixture] step {step} loss={fw['loss_masked']:.6f} "
              f"max_bits={tel.max_grad_n_bits} ({tel.max_grad_n_tensor}) "
              f"max_up_log2={tel.max_log2_up_int:.3f} op_frac=[{tel.op_frac_min},{tel.op_frac_max}] "
              f"F={tel.head_F} xfl={tel.cnt_xfl_tight} n8_tie={tel.cnt_n8_tie} "
              f"flush_2l={tel.cnt_2l_flush} sat={tel.saturations}")
        if step == 1:
            opt.zero_grad()
            for name, p in params.items():
                if name in grads:
                    p.grad = grads[name].clone()
                else:
                    p.grad = None
            opt.step(telemetry=StepTelemetry())
            validate_frozen_gains(params, shape)

    digest, shas = _fixture_digest(arrays)
    dbg_digest, _ = _fixture_digest(debug)
    out_base.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz_path, **arrays)
    np.savez_compressed(dbg_path, **debug)

    code_shas: Dict[str, str] = {}
    for fname in ("b3_core_emul.py", "run_k1_8.py", "exact_ops.py", "model.py", "config.py", "data.py"):
        fp = _K1_DIR / fname
        if fp.exists():
            code_shas[fname] = hashlib.sha256(fp.read_bytes()).hexdigest()

    manifest: Dict[str, object] = {
        "author": "Deepak Buddha",
        "lane": f"B3-1a-{recipe}",
        "recipe": recipe,
        "spec": f"TV_STAGE_B3_E4M3_BWD_SPEC {recipe}",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(dev),
        "torch": torch.__version__,
        "shape": {
            "name": "nano8m", "batch": 1, "seq": 256, "n_layers": shape.n_layers, "d": shape.d,
            "n_heads": shape.n_heads, "n_kv": shape.n_kv, "head_dim": shape.dh,
            "d_ff": shape.d_ff, "vocab": shape.vocab, "tied": True,
            "params": cfg.exact_param_count(),
            "trainable_weight_matrices": 57,
            "trainable_params": 8650752,
            "frozen_gain_vectors": 17,
            "frozen_gain_params": 4352,
        },
        "init": {
            "seed": 0,
            "init_arm": "K1-7",
            "note": "LlamaModel init after deterministic seed 0 on CPU; all 17 RMSNorm gains frozen "
                    "to exact FP32 1.0 (0x3F800000, lr_gain=0); step 2 weight masters follow 1 "
                    "ExactFP32AdamW step (lr 6e-4, betas 0.9/0.95, eps 1e-8, wd 0.1 masked, clip 1.0) "
                    "on the 57 step-1 v2.6 B.3-Core FP32 weight gradients",
        },
        "tokens": {
            "source": "TinyStories 4M train.bin (uint16)",
            "slots": "[0, 257) and [256, 513)",
            "train_bin_sha256": "6202c8931613cf8219d919a213a01d32172be1d0fd91458d1e798aa5f3c43e17",
            "head513_sha256": hashlib.sha256(tokens.astype(np.uint16).tobytes()).hexdigest(),
        },
        "constants": {
            "FRAC": FRAC, "K_RF": K_RF, "ROPE_FRAC": ROPE_FRAC, "P_FRAC": P_FRAC,
            "QCAP_N8": QCAP_N8, "QCAP_DRMS_A": QCAP_DRMS_A,
            "UP_INT_RANGE": [UP_INT_LO, UP_INT_HI],
            "OP_FRAC_RANGE": [OP_FRAC_LO, OP_FRAC_HI],
            "HEAD_F_RANGE": [HEAD_F_LO, HEAD_F_HI],
            "WEIGHT_ST_RANGE": [WEIGHT_ST_LO, WEIGHT_ST_HI],
            "CE_EXP_CFG": list(CE_EXP_CFG), "ATTN_EXP_CFG": list(ATTN_EXP_CFG),
            "SILU_IN_EXP": SILU_IN_EXP, "RMS_EPS": RMS_EPS,
            "ZERO_SH": ZERO_SH_V26, "TOKEN_BLOCK": TOKEN_BLOCK,
            "SCALE_CLAMP": [SCALE_LO, SCALE_HI], "FLOOR_SPAN": FLOOR_SPAN,
            "ELIGIBLE_3L_SITES": list(ELIGIBLE_3L_SITES),
        },
        "declared_interpretations": DECLARED_INTERPRETATIONS_V26,
        "layout": {
            "weights": "s{k}.w.<param>.code (uint8 OCP E4M3FN), .e_tile, .nz_tile, .floor (= -s_T), "
                       ".s_T (per-tensor scale in [-9, 126]), .w_frac (= 9 + s_T); "
                       "value = m0(code) * 2^(-w_frac)",
            "gamma": "s{k}.gamma_int.<param> on 2^(s{k}.e_gamma.<param>): frozen exact 1.0 "
                     "(2^23 on 2^-23) on both steps; lr_gain = 0; no gain grads emitted",
            "forward": "s{k}.fwd.L{l}.<name> int on 2^-14 grid plus bounded E4M3 operands "
                       "n1_op (grid -n1_op_frac), normed_op (grid -normed_op_frac), exact up_int "
                       "(grid -up_frac); s{k}.fwd.head.* adds wide normed_final_int on 2^-F "
                       "(F = x_final_frac + final_rf_frac)",
            "grads": "s{k}.grad.<param>.N int64 with .a_floor, .b_floor, .e_off for 57 trainable "
                     "weight matrices (17 frozen gains omitted); tok_emb.weight has .dU and .scat; "
                     ".fp32 = single-rounding CASTIN (tied embedding: fl32(dU + scat))",
            "debug": "b3_twin_fixture_v26_debug.npz holds backward intermediates s{k}.bwd.* "
                     "(incl. head.x_op_final/op_frac_f/sh0, L*.q_gs/e_blk_gs/a_floor_gqp, "
                     "and frozen-gamma RMSNorm VJP d1/coef2/op_frac)",
        },
        "steps": steps_meta,
        "n_arrays": len(arrays),
        "n_debug_arrays": len(debug),
        "array_sha256": shas,
        "digest_sha256": digest,
        "debug_digest_sha256": dbg_digest,
        "code_sha256": code_shas,
        "files": {"npz": npz_path.name, "debug_npz": dbg_path.name},
    }
    json_path.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(f"[v2.6 fixture] wrote {json_path.name}, {npz_path.name} ({len(arrays)} arrays, "
          f"digest={digest}), {dbg_path.name} ({len(debug)} arrays, dbg_digest={dbg_digest})")
    return manifest


def verify_v26_fixture_roundtrip(fixture_base: Path) -> bool:
    """Reload v2.6 fixture NPZ inputs and verify recipe='v2.6' reproduces every array bit-for-bit."""
    import numpy as np
    json_path = fixture_base.with_suffix(".json")
    npz_path = fixture_base.with_suffix(".npz")
    dbg_path = fixture_base.parent / (fixture_base.name + "_debug.npz")
    manifest = json.loads(json_path.read_text(encoding="utf-8"))
    with np.load(npz_path) as z:
        exp_arr = {k: z[k] for k in z.files}
    with np.load(dbg_path) as z:
        exp_dbg = {k: z[k] for k in z.files}

    get_model_config, _, _, _, _ = _import_k1_helpers()
    cfg = get_model_config("nano8m")
    shape = Shape.from_cfg(cfg)
    dev = torch.device("cpu")
    tables = Tables(shape, dev)

    got_arr: Dict[str, np.ndarray] = {}
    got_dbg: Dict[str, np.ndarray] = {}
    got_arr["tab.rope_cos"] = _to_np(tables.cos)
    got_arr["tab.rope_sin"] = _to_np(tables.sin)
    got_arr["tab.silu_m0"] = _to_np(tables.silu)
    got_arr["tab.dsilu_m0"] = _to_np(tables.dsilu)
    for tag, (in_f, _hi, lo_bits, out_f) in (("ce", CE_EXP_CFG), ("attn", ATTN_EXP_CFG)):
        got_arr[f"tab.exp_{tag}"] = np.array(exp_table(in_f, lo_bits, out_f), dtype=np.int32)

    mat_names = grad_param_names(shape.n_layers, recipe="v2.6")
    gain_names = frozen_gain_names(shape.n_layers)
    for step in (1, 2):
        pfx = f"s{step}."
        params: Dict[str, torch.Tensor] = {}
        for name in mat_names:
            code = torch.from_numpy(exp_arr[f"{pfx}w.{name}.code"]).to(torch.uint8)
            w_frac = int(exp_arr[f"{pfx}w.{name}.w_frac"])
            w64 = m0_from_code(code).to(F64) * (2.0 ** (-w_frac))
            params[name] = w64.to(torch.float32)
        for name in gain_names:
            params[name] = torch.ones((shape.d,), dtype=torch.float32)
        tok = torch.from_numpy(exp_arr[pfx + "in.tok"].astype(np.int64))
        tgt = torch.from_numpy(exp_arr[pfx + "in.tgt"].astype(np.int64))
        em = torch.from_numpy(exp_arr[pfx + "in.em"].astype(np.int64))
        tel = B3Telemetry()
        rec: Dict[str, torch.Tensor] = {}
        with torch.no_grad():
            fw = forward(params, shape, tables, tok, tgt, em, tel, recipe="v2.6")
            grads, ig = backward(fw, shape, tables, tel, record=rec, recipe="v2.6")
        _export_step(pfx, fw, ig, grads, rec, got_arr, got_dbg, recipe="v2.6")

    mism_main = _compare_arrays(exp_arr, got_arr, limit=20)
    mism_dbg = _compare_arrays(exp_dbg, got_dbg, limit=20)
    dig_main, _ = _fixture_digest(got_arr)
    dig_dbg, _ = _fixture_digest(got_dbg)
    ok = (
        len(mism_main) == 0
        and len(mism_dbg) == 0
        and dig_main == manifest["digest_sha256"]
        and dig_dbg == manifest["debug_digest_sha256"]
    )
    print(f"[{'PASS' if ok else 'FAIL'}] v2.6 fixture reload roundtrip: "
          f"main_arrays={len(got_arr)} mism={len(mism_main)} digest={dig_main}; "
          f"dbg_arrays={len(got_dbg)} mism={len(mism_dbg)} dbg_digest={dig_dbg}")
    if not ok:
        if mism_main:
            print("  main mismatches:", mism_main[:5])
        if mism_dbg:
            print("  debug mismatches:", mism_dbg[:5])
    return ok


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Clean-room B.3-Core twin (v2.2 / v2.6 / v2.7)")
    ap.add_argument("--recipe", choices=sorted(RECIPES), default="v2.7",
                    help="B.3-Core recipe version (default: v2.7)")
    ap.add_argument("--verify-v22-fixture", action="store_true",
                    help="Verify recipe='v2.2' bit-exactness against promoted k1/b3_twin_fixture")
    ap.add_argument("--selftest", action="store_true",
                    help="Run self-test suite for the chosen recipe")
    ap.add_argument("--fixture", action="store_true",
                    help="Generate v2.6/v2.7 twin fixture (refuses to overwrite v2.2 promoted fixtures)")
    ap.add_argument("--verify-v26-fixture", action="store_true",
                    help="Reload and bit-verify generated k1/b3_twin_fixture_v26")
    ap.add_argument("--tokens", type=Path, default=_DEFAULT_TOKENS,
                    help="Path to 513-token TinyStories uint16 bin")
    ap.add_argument("--out-base", type=Path, default=_K1_DIR / "b3_twin_fixture_v26",
                    help="Output base path for --fixture / --verify-v26-fixture")
    args = ap.parse_args(argv)

    ok = True
    if args.verify_v22_fixture:
        ok &= verify_v22_fixture(_K1_DIR / "b3_twin_fixture")
    if args.selftest:
        if args.recipe in V26_FAMILY:
            ok &= selftest_v26(args.tokens, recipe=args.recipe)
        else:
            ok &= verify_v22_fixture(_K1_DIR / "b3_twin_fixture")
    if args.fixture:
        if args.recipe not in V26_FAMILY:
            raise SystemExit("--fixture in b3_core_emul.py is reserved for --recipe v2.6 or v2.7")
        build_v26_fixture(args.out_base, args.tokens, recipe=args.recipe)
    if args.verify_v26_fixture:
        ok &= verify_v26_fixture_roundtrip(args.out_base)
    if not (args.verify_v22_fixture or args.selftest or args.fixture or args.verify_v26_fixture):
        ap.print_help()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
