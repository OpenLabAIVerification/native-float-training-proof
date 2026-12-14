#!/usr/bin/env python3
"""K1-8 runner: B.3-Core exact backward arm, twin fixture and self-tests.

Author: Deepak Buddha

Subcommands:
  selftest  unit and invariant checks against independent Python references,
            a float64 straight-through cosine check, determinism and
            positive controls (scale drift and twin mismatch fail by name)
  fixture   2-step Llama Nano 8M twin fixture (step 1 gamma = 1, step 2
            gamma != 1) as k1/b3_twin_fixture.{json,npz}
  compare   0-ulp compare of two fixture npz files (names the first mismatch)
  train     K1-8 fidelity arm (same shape, data, seeds, steps and AdamW as
            K1-0 and K1-7), results in k1/results_k1_8*/

--recipe {v2.2,v2.6,v2.7} (default v2.7) on selftest, train and scoreboard.
v2.7 adds the 62 - sh NORM_QCAP bound and 3-limb N9/N10/N11 on top of v2.6
(frozen 17 RMSNorm gains at 1.0, 57 trainable matrices), writes to
k1/results_k1_8_v27/ by default, and refuses v2.2/v2.6 results directories.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import sys
import time
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

try:
    from . import b3_core_emul as b3
    from .config import KILL_THRESHOLD_REL_VAL_LOSS, get_arm_config, get_model_config
    from .data import BinTokenDataset
    from .exact_ops import ExactFP32AdamW, StepTelemetry, quantize_e4m3fn_scalar
    from .model import LlamaModel
except ImportError:  # pragma: no cover - script execution path
    import b3_core_emul as b3
    from config import KILL_THRESHOLD_REL_VAL_LOSS, get_arm_config, get_model_config
    from data import BinTokenDataset
    from exact_ops import ExactFP32AdamW, StepTelemetry, quantize_e4m3fn_scalar
    from model import LlamaModel

K1_DIR = Path(__file__).resolve().parent
ARM_ID = "K1-8"
ARM_TITLE = "B.3-Core exact E4M3 backward (clamped A17, prover forward)"
INIT_ARM = "K1-7"
SPEC_REF = "TV_STAGE_B3_E4M3_BWD_SPEC v2.1"
SPEC_REF_V26 = "TV_STAGE_B3_E4M3_BWD_SPEC v2.6"
SPEC_REF_V27 = "TV_STAGE_B3_E4M3_BWD_SPEC v2.7"
ARM_TITLE_V26 = "B.3-Core v2.6 exact E4M3 backward (frozen gains, per-tensor scales)"
ARM_TITLE_V27 = "B.3-Core v2.7 exact E4M3 backward (frozen gains, 62-sh qcap, 3L N9-N11)"
RECIPES = ("v2.2", "v2.6", "v2.7")
V26_FAMILY = ("v2.6", "v2.7")
DEFAULT_RESULTS = {
    "v2.2": K1_DIR / "results_k1_8",
    "v2.6": K1_DIR / "results_k1_8_v26",
    "v2.7": K1_DIR / "results_k1_8_v27",
}
# Newer recipe runs must never overwrite promoted earlier results directories.
PROTECTED_V22_DIRS = ("results_k1_8", "results_k1_8_fineweb")
PROTECTED_V26_DIRS = ("results_k1_8_v26", "results_k1_8_v26_fineweb")
# Declared v2.6/v2.7 telemetry limits (watch values from the spec).
UP_LOG2_LIMIT = 39.0
OP_FRAC_RANGE = (5, 16)
HEAD_F_RANGE = (5, 35)
X_OP_FINAL_LIMIT = 1 << 17
ELIGIBLE_3L = tuple(b3.ELIGIBLE_3L_SITES) if hasattr(b3, "ELIGIBLE_3L_SITES") else ()


def spec_ref(recipe: str) -> str:
    if recipe == "v2.7":
        return SPEC_REF_V27
    return SPEC_REF_V26 if recipe == "v2.6" else SPEC_REF


def arm_title(recipe: str) -> str:
    if recipe == "v2.7":
        return ARM_TITLE_V27
    return ARM_TITLE_V26 if recipe == "v2.6" else ARM_TITLE


def check_results_dir(recipe: str, path: Path) -> None:
    """Refuse to write newer recipe outputs into earlier promoted results dirs."""
    name = path.resolve().name
    if recipe in V26_FAMILY and name in PROTECTED_V22_DIRS:
        raise SystemExit(f"REFUSED: --recipe {recipe} must not write to {path} (v2.2 results)")
    if recipe == "v2.7" and name in PROTECTED_V26_DIRS:
        raise SystemExit(f"REFUSED: --recipe v2.7 must not write to {path} (v2.6 results)")


def gain_entries_ne_1(params: Dict[str, torch.Tensor], n_layers: int) -> Tuple[int, int]:
    """(entries whose FP32 bits differ from 1.0, total gain entries) over the 17 gains."""
    bad, tot = 0, 0
    for name in b3.frozen_gain_names(n_layers):
        bits = params[name].detach().to(torch.float32).contiguous().view(torch.int32)
        bad += int((bits != b3.FP32_ONE_BITS).sum())
        tot += bits.numel()
    return bad, tot


def v26_step_fields(tel: "b3.B3Telemetry", gamma_bad: int) -> Dict[str, Any]:
    """Named v2.6 telemetry of one step, plus the watch flags."""
    flush = {s: int(tel.cnt_2l_flush.get(s, 0)) for s in ELIGIBLE_3L}
    lossy = {s: int(tel.cnt_2l_flush_lossy.get(s, 0)) for s in ELIGIBLE_3L}
    fields = {
        "max_log2_up_int": float(tel.max_log2_up_int),
        "op_frac_min": int(tel.op_frac_min), "op_frac_max": int(tel.op_frac_max),
        "head_F": int(tel.head_F), "max_x_op_final": int(tel.max_abs_x_op_final),
        "cnt_xfl_tight": int(tel.cnt_xfl_tight), "cnt_n8_tie": int(tel.cnt_n8_tie),
        "cnt_gout_sh_gt_24": int(tel.cnt_gout_sh_gt_24),
        "cnt_l13_ph_eq_2p24": int(tel.cnt_l13_ph_eq_2p24),
        "cnt_2l_flush_by_site": flush, "cnt_2l_flush_lossy_by_site": lossy,
        "cnt_2l_flush_other_sites": {s: int(c) for s, c in tel.cnt_2l_flush.items()
                                     if s not in ELIGIBLE_3L},
        "gamma_entries_ne_1": int(gamma_bad),
    }
    fields["watch"] = v26_watch(fields)
    return fields


def v26_watch(f: Dict[str, Any]) -> List[str]:
    """Names of the declared v2.6 limits that this record violates or touches."""
    out: List[str] = []
    if f["max_log2_up_int"] >= UP_LOG2_LIMIT:
        out.append(f"max_log2_up_int={f['max_log2_up_int']:.3f}>={UP_LOG2_LIMIT}")
    if f["op_frac_max"] and not (OP_FRAC_RANGE[0] <= f["op_frac_min"]
                                 and f["op_frac_max"] <= OP_FRAC_RANGE[1]):
        out.append(f"op_frac=[{f['op_frac_min']},{f['op_frac_max']}] outside {list(OP_FRAC_RANGE)}")
    if f["head_F"] and not (HEAD_F_RANGE[0] <= f["head_F"] <= HEAD_F_RANGE[1]):
        out.append(f"head_F={f['head_F']} outside {list(HEAD_F_RANGE)}")
    if f["max_x_op_final"] > X_OP_FINAL_LIMIT:
        out.append(f"max_x_op_final={f['max_x_op_final']}>2^17")
    if f["gamma_entries_ne_1"] != 0:
        out.append(f"gamma_entries_ne_1={f['gamma_entries_ne_1']}")
    lossy = sum(f["cnt_2l_flush_lossy_by_site"].values())
    if lossy:
        out.append("cnt_2l_flush_lossy>0 at " + ",".join(
            f"{s}={c}" for s, c in f["cnt_2l_flush_lossy_by_site"].items() if c))
    return out


def v26_summary(step_hist: List[Dict[str, Any]], gamma_bad_final: int) -> Dict[str, Any]:
    """Run-level v2.6 telemetry: extremes, totals, per-site flush, and 3-limb verdicts."""
    if not step_hist:
        return {"steps": 0}
    flush = {s: sum(r["cnt_2l_flush_by_site"].get(s, 0) for r in step_hist) for s in ELIGIBLE_3L}
    lossy = {s: sum(r["cnt_2l_flush_lossy_by_site"].get(s, 0) for r in step_hist)
             for s in ELIGIBLE_3L}
    opf_lo = [r["op_frac_min"] for r in step_hist if r["op_frac_max"]]
    heads = [r["head_F"] for r in step_hist if r["head_F"]]
    out: Dict[str, Any] = {
        "steps": len(step_hist),
        "max_log2_up_int": max(r["max_log2_up_int"] for r in step_hist),
        "up_log2_limit": UP_LOG2_LIMIT,
        "op_frac_min": min(opf_lo) if opf_lo else 0,
        "op_frac_max": max(r["op_frac_max"] for r in step_hist),
        "op_frac_range": list(OP_FRAC_RANGE),
        "head_F_min": min(heads) if heads else 0, "head_F_max": max(heads) if heads else 0,
        "head_F_range": list(HEAD_F_RANGE),
        "max_x_op_final": max(r["max_x_op_final"] for r in step_hist),
        "x_op_final_limit": X_OP_FINAL_LIMIT,
        "total_cnt_xfl_tight": sum(r["cnt_xfl_tight"] for r in step_hist),
        "total_cnt_n8_tie": sum(r["cnt_n8_tie"] for r in step_hist),
        "total_cnt_gout_sh_gt_24": sum(r["cnt_gout_sh_gt_24"] for r in step_hist),
        "total_cnt_l13_ph_eq_2p24": sum(r["cnt_l13_ph_eq_2p24"] for r in step_hist),
        "cnt_2l_flush_by_site": flush, "cnt_2l_flush_lossy_by_site": lossy,
        "sites_needing_3limb": sorted(s for s in ELIGIBLE_3L if flush[s] > 0),
        "sites_2limb_clean": sorted(s for s in ELIGIBLE_3L if flush[s] == 0),
        "gamma_entries_ne_1_final": int(gamma_bad_final),
        "gamma_entries_ne_1_max": max(r["gamma_entries_ne_1"] for r in step_hist),
        "steps_with_watch": [r["step"] for r in step_hist if r["watch"]],
    }
    return out


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def resolve_device(arg: str) -> torch.device:
    if arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(arg)


def make_model(cfg, seed: int, device: torch.device) -> LlamaModel:
    set_deterministic_seed(seed)
    return LlamaModel(cfg, get_arm_config(INIT_ARM)).to(device)


def make_opt(model: LlamaModel) -> ExactFP32AdamW:
    o = get_arm_config(INIT_ARM).optim
    return ExactFP32AdamW(model, lr=o.lr, betas=o.betas, eps=o.eps,
                          weight_decay=o.weight_decay, grad_clip=o.grad_clip)


def last_row_mask(tgt: torch.Tensor) -> torch.Tensor:
    em = torch.ones_like(tgt)
    em[:, -1] = 0
    return em


def b3_step(params, shape, tables, x, y, tel, record=None, recipe="v2.2"):
    em = last_row_mask(y)
    with torch.no_grad():
        if recipe == "v2.2":
            fw = b3.forward(params, shape, tables, x, y, em, tel)
            grads, ig = b3.backward(fw, shape, tables, tel, record=record)
        else:
            fw = b3.forward(params, shape, tables, x, y, em, tel, recipe=recipe)
            grads, ig = b3.backward(fw, shape, tables, tel, record=record, recipe=recipe)
    return fw, grads, ig


def apply_grads(params: Dict[str, torch.nn.Parameter], grads: Dict[str, torch.Tensor],
                recipe: str = "v2.7", n_layers: int = 8) -> None:
    """Set .grad; under v2.6/v2.7 the 17 gains get no gradient, so AdamW skips them."""
    frozen = set(b3.frozen_gain_names(n_layers)) if recipe in V26_FAMILY else set()
    want = set(params) - frozen
    if set(grads) != want:
        missing = sorted(want - set(grads))
        extra = sorted(set(grads) - want)
        raise ValueError(f"GRAD_NAME_MISMATCH missing={missing[:4]} extra={extra[:4]}")
    for name in frozen:
        params[name].grad = None
    for name, p in params.items():
        if name in frozen:
            continue
        g = grads[name]
        if g.shape != p.shape or g.dtype != torch.float32:
            raise ValueError(f"GRAD_SHAPE {name}")
        p.grad = g.clone()


# ---------------------------------------------------------------------------
# Independent pure-Python references for the self-test.
# ---------------------------------------------------------------------------


def py_rne_div_pow2(x: int, sh: int) -> int:
    return round(Fraction(x, 1 << sh))


def py_e4m3_m0(v: Fraction) -> int:
    """Nearest E4M3FN value (2^9 units), ties to the even code, saturating."""
    neg = v < 0
    a = abs(v) * 512
    vals = b3.E4M3_NONNEG_M0
    if a >= vals[-1]:
        pick = vals[-1]
    else:
        j = max(i for i, m in enumerate(vals) if m <= a)
        lo, hi = vals[j], vals[j + 1]
        if a - lo != hi - a:
            pick = lo if a - lo < hi - a else hi
        else:
            pick = lo if j % 2 == 0 else hi
    return -pick if neg else pick


def py_scale_exp(amax: int, g: int) -> int:
    if amax == 0:
        return 0
    v = Fraction(amax) * (Fraction(2) ** g)
    t = -400
    while Fraction(448) * (Fraction(2) ** t) < v:
        t += 1
    return max(-126, min(126, t))


def py_castin_fp32(n: int, e: int) -> np.float32:
    if n == 0:
        return np.float32(0.0)
    a = abs(n)
    bl = a.bit_length()
    lsb = max(e + bl - 24, -149)
    sh = lsb - e
    if sh > 0:
        m = round(Fraction(a, 1 << sh))
        ex = e + sh
    else:
        m, ex = a, e
    val = math.ldexp(float(m), ex)
    out = np.float32(val)
    if float(out) != val:
        raise AssertionError("py_castin not exact")
    return -out if n < 0 else out


def py_block_norm(legs, w_q: int, s: int):
    """legs: list of (n[h][s][c], e_in[h][s], nz[h][s], mode, sh_min) for B = 1."""
    nb = s // b3.TOKEN_BLOCK
    e_blk, has = [0] * nb, [False] * nb
    best = [None] * nb
    for n, e_in, nz, _mode, sh_min in legs:
        for h in range(len(n)):
            for r in range(s):
                if not nz[h][r]:
                    continue
                rm = max(abs(v) for v in n[h][r])
                cand = e_in[h][r] + sh_min
                if rm > 0:
                    cand = max(cand, e_in[h][r] + (rm - 1).bit_length() - w_q)
                b = r // b3.TOKEN_BLOCK
                best[b] = cand if best[b] is None else max(best[b], cand)
    for b in range(nb):
        if best[b] is not None:
            e_blk[b], has[b] = best[b], True
    outs = []
    for n, e_in, nz, mode, _ in legs:
        q = []
        for h in range(len(n)):
            qh = []
            for r in range(s):
                b = r // b3.TOKEN_BLOCK
                if not nz[h][r]:
                    qh.append([0] * len(n[h][r]))
                    continue
                sh = e_blk[b] - e_in[h][r]
                if sh >= b3.ZERO_SH[mode]:
                    qh.append([0] * len(n[h][r]))
                else:
                    qh.append([py_rne_div_pow2(v, sh) for v in n[h][r]])
            q.append(qh)
        outs.append(q)
    return outs, e_blk, has


# ---------------------------------------------------------------------------
# Float64 straight-through reference on the dequantized forward.
# ---------------------------------------------------------------------------


def dequant_weight(wc: b3.WCast) -> torch.Tensor:
    ef = wc.e.repeat_interleave(wc.tr, 0).repeat_interleave(wc.tc, 1)
    return wc.m0.to(torch.float64) * b3.pow2_f64(ef - 9)


def ste_reference(fw, shape: b3.Shape, tables: b3.Tables) -> Tuple[Dict[str, torch.Tensor], float]:
    wc, gam, tok = fw["wc"], fw["gam"], fw["tok"]
    tgt, em = fw["tgt"], fw["em"]
    W = {n: dequant_weight(c).requires_grad_(True) for n, c in wc.items()}
    G = {n: (g.to(torch.float64) * (2.0 ** fw["gam_e"][n])).requires_grad_(True)
         for n, g in gam.items()}
    cos = tables.cos.to(torch.float64) / (1 << b3.ROPE_FRAC)
    sin = tables.sin.to(torch.float64) / (1 << b3.ROPE_FRAC)
    bsz, s = tok.shape
    t = bsz * s
    nh, dh, d = shape.n_heads, shape.dh, shape.d
    causal = torch.ones(s, s, dtype=torch.bool, device=tok.device).tril()

    def rms(x):
        return x / torch.sqrt((x * x).mean(-1, keepdim=True) + b3.RMS_EPS)

    def rot(x):
        h = x.shape[-1] // 2
        return torch.cat((-x[..., h:], x[..., :h]), dim=-1)

    x = W[b3.EMB][tok.reshape(-1)]
    for l in range(shape.n_layers):
        nm = b3.layer_names(l)
        n1 = rms(x) * G[nm["attn_norm"]]
        q = (n1 @ W[nm["wq"]].T).view(bsz, s, nh, dh).transpose(1, 2)
        k = (n1 @ W[nm["wk"]].T).view(bsz, s, 1, dh).transpose(1, 2)
        v = (n1 @ W[nm["wv"]].T).view(bsz, s, 1, dh).transpose(1, 2)
        q = q * cos + rot(q) * sin
        k = k * cos + rot(k) * sin
        sc = (q @ k.transpose(-1, -2)) / math.sqrt(dh)
        sc = sc.masked_fill(~causal, float("-inf"))
        av = (torch.softmax(sc, -1) @ v).transpose(1, 2).reshape(t, d)
        h = x + av @ W[nm["wo"]].T
        nmd = rms(h) * G[nm["mlp_norm"]]
        x = h + (F.silu(nmd @ W[nm["w_gate"]].T) * (nmd @ W[nm["w_up"]].T)) @ W[nm["w_down"]].T
    nf = rms(x) * G[b3.FINAL_NORM]
    logits = nf @ W[b3.EMB].T
    ce = F.cross_entropy(logits, tgt.reshape(-1), reduction="none")
    emf = em.reshape(-1).to(torch.float64)
    loss = (ce * emf).sum() / emf.sum()
    loss.backward()
    out = {n: W[n].grad for n in W}
    out.update({n: G[n].grad for n in G})
    return out, float(loss)


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a64, b64 = a.reshape(-1).to(torch.float64), b.reshape(-1).to(torch.float64)
    den = float(a64.norm() * b64.norm())
    return float((a64 * b64).sum()) / den if den > 0 else float("nan")


# ---------------------------------------------------------------------------
# Self-test.
# ---------------------------------------------------------------------------


class Gate:
    def __init__(self) -> None:
        self.rows: List[Dict[str, Any]] = []

    def check(self, name: str, ok: bool, count: int, detail: str = "") -> None:
        self.rows.append({"name": name, "ok": bool(ok) and count > 0, "count": int(count),
                          "detail": detail})
        flag = "PASS" if ok and count > 0 else "FAIL"
        print(f"[{flag}] {name} n={count} {detail}")

    @property
    def ok(self) -> bool:
        return all(r["ok"] for r in self.rows)


def selftest(device: torch.device, ste_seqs: int, recipe: str = "v2.2") -> Dict[str, Any]:
    gate = Gate()
    rng = random.Random(20261130)
    gen = torch.Generator().manual_seed(20261130)

    # T1 E4M3 cast from integers vs the rational oracle (ties included).
    ws, ds, ref = [], [], []
    for i in range(6000):
        db = rng.randint(-24, 30)
        if i % 3 == 0:
            m_lo = rng.choice(b3.E4M3_NONNEG_M0[1:-1])
            j = b3.E4M3_NONNEG_M0.index(m_lo)
            mid = Fraction(m_lo + b3.E4M3_NONNEG_M0[j + 1], 2 * 512)
            num = mid * (Fraction(2) ** db)
            if num.denominator != 1:
                db_fix = db + (num.denominator.bit_length() - 1)
                num = mid * (Fraction(2) ** db_fix)
                db = db_fix
            w = int(num)
        else:
            w = rng.randint(0, 1 << rng.randint(1, 40))
        w = -w if rng.random() < 0.5 else w
        if abs(w) >= (1 << 61):
            continue
        ws.append(w)
        ds.append(db)
        x = Fraction(w) / (Fraction(2) ** db)
        ref.append(py_e4m3_m0(x))
    m0, _ = b3.e4m3_from_int(torch.tensor(ws, dtype=torch.int64), torch.tensor(ds, dtype=torch.int64))
    got = m0.tolist()
    bad = sum(1 for a, b in zip(got, ref) if a != b)
    gate.check("T1 e4m3_from_int vs rational reference (ties)", bad == 0, len(ws), f"bad={bad}")
    orc_bad, orc_n = 0, 0
    for w, db, r in zip(ws[:3000], ds[:3000], ref[:3000]):
        x = float(Fraction(w) / (Fraction(2) ** db))
        if abs(x) > 448 or not math.isfinite(x):
            continue
        _, qi, _ = quantize_e4m3fn_scalar(x)
        orc_n += 1
        orc_bad += int(qi != r)
    gate.check("T1b rational reference vs exact_ops oracle", orc_bad == 0, orc_n, f"bad={orc_bad}")
    vals = torch.tensor([float(Fraction(w) / (Fraction(2) ** db)) for w, db in zip(ws, ds)],
                        dtype=torch.float64)
    keep = vals.abs() <= 448
    fm = b3.e4m3_from_f64(vals[keep]).tolist()
    fr = [r for r, k in zip(ref, keep.tolist()) if k]
    badf = sum(1 for a, b in zip(fm, fr) if a != b)
    gate.check("T1c e4m3_from_f64 vs rational reference", badf == 0, len(fr), f"bad={badf}")
    codes = torch.arange(256, dtype=torch.int64)
    codes = codes[(codes & 0x7F) != 0x7F]
    codes = codes[codes != 0x80]
    rt = b3.code_from_m0(b3.m0_from_code(codes.to(torch.uint8))).to(torch.int64)
    gate.check("T1d E4M3 code round trip (254 codes, single zero)", torch.equal(rt, codes), codes.numel())

    # T2 clamped A17 scale exponent vs Fraction.
    am, gg, er = [], [], []
    for _ in range(4000):
        a = rng.randint(1, 1 << rng.randint(1, 61))
        g = rng.randint(-200, 120)
        am.append(a)
        gg.append(g)
        er.append(py_scale_exp(a, g))
    for a in (448, 449, 447, 896, 897, 1, 2, 3):
        for g in (-9, 0, -140, 130):
            am.append(a)
            gg.append(g)
            er.append(py_scale_exp(a, g))
    e_got, _ = b3.scale_exp_int(torch.tensor(am, dtype=torch.int64), torch.tensor(gg, dtype=torch.int64))
    bad = sum(1 for a, b in zip(e_got.tolist(), er) if a != b)
    gate.check("T2 scale_exp_int vs Fraction (clamp [-126, 126])", bad == 0, len(am), f"bad={bad}")

    # T3 single-step RNE shift vs Fraction.
    xs, ss, rr = [], [], []
    for i in range(8000):
        sh = rng.randint(0, 64)
        if i % 4 == 0 and 0 < sh < 61:
            x = (rng.randint(0, (1 << (61 - sh)) - 1) << sh) | (1 << (sh - 1))
        else:
            x = rng.randint(0, (1 << 61) - 1)
        x = -x if rng.random() < 0.5 else x
        xs.append(x)
        ss.append(sh)
        rr.append(0 if sh >= 63 else py_rne_div_pow2(x, sh))
    got = b3.rne_shr(torch.tensor(xs, dtype=torch.int64), torch.tensor(ss, dtype=torch.int64)).tolist()
    bad = sum(1 for a, b in zip(got, rr) if a != b)
    gate.check("T3 rne_shr vs Fraction (ties, negatives, sh 0..64)", bad == 0, len(xs), f"bad={bad}")

    # T4 exact GEMM (2 FP64 limbs) vs int64 matmul.
    n_cases, bad = 0, 0
    for (m, k, n) in ((7, 128, 5), (33, 1024, 17), (64, 4096, 3)):
        a = torch.randint(-(1 << 23), 1 << 23, (m, k), generator=gen, dtype=torch.int64)
        bm = torch.randint(-(1 << 23), 1 << 23, (n, k), generator=gen, dtype=torch.int64)
        ref_mm = a @ bm.T
        got_mm = b3.exact_mm(a.to(device), bm.to(device)).cpu()
        bad += int((ref_mm != got_mm).sum())
        n_cases += ref_mm.numel()
    a = torch.randint(-(1 << 23), 1 << 23, (2, 4, 64, 256), generator=gen, dtype=torch.int64)
    bm = torch.randint(-(1 << 23), 1 << 23, (2, 1, 32, 256), generator=gen, dtype=torch.int64)
    ref_mm = torch.matmul(a, bm.transpose(-1, -2))
    got_mm = b3.exact_mm(a.to(device), bm.to(device)).cpu()
    bad += int((ref_mm != got_mm).sum())
    n_cases += ref_mm.numel()
    gate.check("T4 exact_mm vs int64 matmul (incl. GQA broadcast)", bad == 0, n_cases, f"bad={bad}")

    # T5 CASTIN single-rounding FP32 vs Python reference.
    ns, es, rf = [], [], []
    for i in range(6000):
        bl = rng.randint(1, 61)
        n = rng.randint(1 << (bl - 1), (1 << bl) - 1)
        if i % 5 == 0 and bl > 25:
            n = ((n >> (bl - 25)) << (bl - 25)) | (1 << (bl - 26))
        n = -n if rng.random() < 0.5 else n
        e = rng.randint(-149 - bl - 4, 100 - bl)
        ns.append(n)
        es.append(e)
        rf.append(py_castin_fp32(n, e))
    for n, e in ((1, -149), (1, -150), (3, -151), (1, 127), ((1 << 24) - 1, 104)):
        ns.append(n)
        es.append(e)
        rf.append(py_castin_fp32(n, e))
    v, _ = b3.castin_fp32(torch.tensor(ns, dtype=torch.int64), torch.tensor(es, dtype=torch.int64))
    got_bits = v.numpy().view(np.uint32)
    ref_bits = np.array(rf, dtype=np.float32).view(np.uint32)
    bad = int((got_bits != ref_bits).sum())
    gate.check("T5 castin_fp32 vs Python (ties, subnormals)", bad == 0, len(ns), f"bad={bad}")

    if recipe == "v2.2":
        # T6 block normalizer vs an independent Python reference.
        s = 256
        n_el, bad, cases = 0, 0, 0
        for trial in range(6):
            h = 2 if trial % 2 else 1
            mode = ("l2", "res", "l2", "l3", "res", "l2")[trial]
            legs_t, legs_p = [], []
            for leg_i in range(2):
                c = 8
                base_e = rng.randint(-40, 0)
                n = torch.zeros((1, h, s, c), dtype=torch.int64)
                e_in = torch.full((1, h, s), base_e, dtype=torch.int64)
                nz = torch.ones((1, h, s), dtype=torch.bool)
                for hh in range(h):
                    for r in range(s):
                        if trial == 2 and r >= 128:
                            nz[0, hh, r] = False
                            continue
                        if r % 37 == 5:
                            continue
                        e_in[0, hh, r] = base_e + (0 if mode == "res" else rng.randint(-3, 3))
                        mag = rng.randint(1, 1 << rng.randint(2, 44))
                        for cc in range(c):
                            n[0, hh, r, cc] = rng.randint(-mag, mag)
                sh_min = 1 if mode == "res" else 0
                if mode == "res" and leg_i == 0:
                    n //= (1 << 30)
                lm = mode if not (mode == "res" and leg_i == 1) else "l2"
                smin = sh_min if lm == "res" else 0
                legs_t.append(b3.Leg(n, e_in, nz, lm, smin))
                legs_p.append((n[0].tolist(), e_in[0].tolist(), nz[0].tolist(), lm, smin))
            try:
                outs, e_blk, has = b3.block_norm(legs_t, 22, f"T6.{trial}", None)
            except ValueError as exc:
                if "NORM_NOT_TIGHT" in str(exc) or "NORM_QCAP" in str(exc):
                    bad += 1
                    print(f"  T6 trial {trial} raised {exc}")
                    continue
                raise
            pouts, pe, ph = py_block_norm(legs_p, 22, s)
            cases += 1
            if e_blk[0].tolist() != pe or has[0].tolist() != ph:
                bad += 1
            for q, pq in zip(outs, pouts):
                n_el += q.numel()
                bad += int(q[0].tolist() != pq)
        gate.check("T6 block_norm vs Python (shift-0, zero rows, sh_min = 1, Qcap)", bad == 0,
                   n_el, f"cases={cases} bad={bad}")
        n = torch.tensor([[[[5, -7, 3]] * 128]], dtype=torch.int64)
        e_in = torch.zeros((1, 1, 128), dtype=torch.int64)
        nz = torch.ones((1, 1, 128), dtype=torch.bool)
        (q,), e_blk, _ = b3.block_norm([b3.Leg(n, e_in, nz, "l2")], 23, "T6id", None)
        gate.check("T6b shift-0 identity (q == N exactly)", torch.equal(q, n) and int(e_blk[0, 0]) == 0, q.numel())
        (q,), e_blk, _ = b3.block_norm([b3.Leg(n, e_in, nz, "res", 1)], 22, "T6res", None)
        gate.check("T6c residual sh_min = 1 (e_blk = e_in + 1, q = RNE(N / 2))",
                   int(e_blk[0, 0]) == 1 and q[0, 0, 0].tolist() == [2, -4, 2], q.numel())

    else:
        print("[SKIP] T6 v2.2 block normalizer (v2.6 normalizer: b3 V1 to V3 in T11)")

    # T7 rounded 2^-24 division and its range argument.
    evs = [rng.randint(0, 1 << 24) for _ in range(5000)]
    dens = [max(1, ev + rng.randint(0, 1 << 28)) for ev in evs]
    p = b3.round_half_up_div(torch.tensor(evs, dtype=torch.int64) << 24,
                             torch.tensor(dens, dtype=torch.int64)).tolist()
    bad = 0
    for ev, dd, pp in zip(evs, dens, p):
        r = (ev << 25) + dd - 2 * pp * dd
        bad += int(not (0 <= r < 2 * dd) or not (0 <= pp <= (1 << 24)))
        bad += int(pp != ((ev << 24) + dd // 2) // dd)
    gate.check("T7 P/ce_probs division: 0 <= 2^25 e + D - 2 p D < 2D, p in [0, 2^24]", bad == 0, len(evs))
    gate.check("T7b loss scale n_tgt = 255 -> (mant, sh) = (8421505, 31)",
               b3.loss_scale(255) == (8421505, 31), 1, f"{b3.loss_scale(255)} k1={b3.loss_scale(8160)}")

    # T7c gain dyadic normalizer vs struct/Fraction reference.
    gi, ge = b3.gamma_to_int(torch.ones(256))
    ok_id = ge == -23 and bool((gi == (1 << 23)).all())
    bad, cnt = 0, 0
    for trial in range(40):
        spread = (1e-3, 1e-2, 0.3, 2.0)[trial % 4]
        vals = np.array([1.0 + rng.uniform(-spread, spread) for _ in range(256)], dtype=np.float32)
        if trial % 5 == 4:
            vals[rng.randrange(256)] = 0.0
        gsm, ec = [], []
        for v in vals.tolist():
            bits = int(np.array([v], dtype=np.float32).view(np.uint32)[0])
            e, f = (bits >> 23) & 0xFF, bits & 0x7FFFFF
            m = f + ((1 << 23) if e > 0 else 0)
            gsm.append(-m if bits >> 31 else m)
            ec.append(max(e, 1) - 150)
        cands = [max(e + (abs(m) - 1).bit_length() - 23, e) for m, e in zip(gsm, ec) if m != 0]
        e_ref = max(cands)
        q_ref = [round(Fraction(m, 1 << (e_ref - e))) if m != 0 else 0 for m, e in zip(gsm, ec)]
        q, e_g = b3.gamma_to_int(torch.from_numpy(vals))
        cnt += 256
        bad += int(e_g != e_ref) + sum(int(a != b) for a, b in zip(q.tolist(), q_ref))
    gate.check("T7c gamma (gsm, e_c) -> W_q = 23 normalizer (identity at 1.0)", ok_id and bad == 0, cnt,
               f"bad={bad}")

    # T8 tables vs float64 (sanity, |diff| <= 1 ulp of the grid).
    ce_tab = b3.exp_table(8, 12, 16)
    at_tab = b3.exp_table(8, 12, 24)
    bad = sum(int(abs(v - math.exp(-i / 256) * 65536) > 0.5 + 1e-9) for i, v in enumerate(ce_tab))
    bad += sum(int(abs(v - math.exp(-i / 256) * (1 << 24)) > 0.5 + 1e-6) for i, v in enumerate(at_tab))
    gate.check("T8 exp tables (CE frac 16, attention frac 24) vs float64", bad == 0, len(ce_tab) + len(at_tab))
    cfg = get_model_config("nano8m")
    shape = b3.Shape.from_cfg(cfg)
    cos_t, sin_t = b3.rope_tables(shape.seq, shape.dh, shape.theta, shape.rope_factor,
                                  shape.rope_low, shape.rope_high, shape.rope_orig)
    inv = []
    for i in range(shape.dh // 2):
        f = 1.0 / (shape.theta ** (2 * i / shape.dh))
        wl = 2 * math.pi / f
        lw, hw = shape.rope_orig / shape.rope_low, shape.rope_orig / shape.rope_high
        if wl < hw:
            inv.append(f)
        elif wl > lw:
            inv.append(f / shape.rope_factor)
        else:
            sm = (shape.rope_orig / wl - shape.rope_low) / (shape.rope_high - shape.rope_low)
            inv.append((1 - sm) * f / shape.rope_factor + sm * f)
    bad, cnt = 0, 0
    for pos in range(shape.seq):
        for i in range(shape.dh // 2):
            ang = pos * inv[i]
            for tab, fn in ((cos_t, math.cos), (sin_t, math.sin)):
                cnt += 1
                bad += int(abs(tab[pos * shape.dh + i] - fn(ang) * 16384) > 0.5 + 1e-6)
    gate.check("T8b RoPE tables (Llama 3 scaled) vs float64", bad == 0, cnt)
    st, dst = b3.silu_tables()
    bad = 0
    for code in range(256):
        if (code & 0x7F) == 0x7F:
            continue
        mag = b3.E4M3_NONNEG_M0[code & 0x7F] / 512.0
        x = -mag if code & 0x80 else mag
        sig = 1.0 / (1.0 + math.exp(-x))
        rs = py_e4m3_m0(Fraction(x * sig))
        bad += int(abs(st[code] - rs) > abs(rs) // 8 + 1)
        bad += int(abs(dst[code] - py_e4m3_m0(Fraction(sig * (1 + x * (1 - sig))))) >
                   abs(dst[code]) // 8 + 1)
    gate.check("T8c SiLU / SiLU' E4M3 tables vs float64", bad == 0, 254)

    if recipe == "v2.2":
        # T9 full-Nano step (1 sequence): bounds, determinism, STE cosine.
        tokens = load_fixture_tokens(None)
        cfg = get_model_config("nano8m")
        shape = b3.Shape.from_cfg(cfg)
        tables = b3.Tables(shape, device)
        model = make_model(cfg, 0, device)
        params = dict(model.named_parameters())
        x = torch.tensor(tokens[: ste_seqs * 256].astype(np.int64), device=device).view(ste_seqs, 256)
        y = torch.tensor(tokens[1: ste_seqs * 256 + 1].astype(np.int64), device=device).view(ste_seqs, 256)
        tel = b3.B3Telemetry()
        fw, grads, ig = b3_step(params, shape, tables, x, y, tel)
        tel2 = b3.B3Telemetry()
        _, grads2, ig2 = b3_step(params, shape, tables, x, y, tel2)
        same = all(torch.equal(grads[n].view(torch.int32), grads2[n].view(torch.int32)) for n in grads)
        same &= all(torch.equal(a.n, b.n) for n in ig for a, b in zip(ig[n], ig2[n]))
        gate.check("T9 determinism (2 runs, bitwise FP32 and integer N)", same, len(grads))
        gate.check("T9b 74 gradient tensors, |N| < 2^62, 0 violations",
                   len(grads) == 74 and tel.grad_n_violations == 0 and tel.max_grad_n_bits <= 62,
                   tel.n_grad_elems, f"max_bits={tel.max_grad_n_bits} at {tel.max_grad_n_tensor}")
        ref, ref_loss = ste_reference(fw, shape, tables)
        cos_rows = {n: cosine(grads[n].cpu(), ref[n].cpu()) for n in grads}
        worst = min(cos_rows.items(), key=lambda kv: kv[1])
        mean_cos = statistics.mean(cos_rows.values())
        gate.check("T9c STE float64 cosine >= 0.95 on every tensor", worst[1] >= 0.95, len(cos_rows),
                   f"mean={mean_cos:.5f} worst={worst[0]}:{worst[1]:.5f} "
                   f"loss_int={fw['loss_masked']:.6f} loss_f64={ref_loss:.6f}")

        # T10 positive controls: 1-bit scale drift and a 1-unit gradient flip.
        names_hit: List[str] = []
        b3.FAULT_SITE = "L3.L1"
        try:
            _, gd, igd = b3_step(params, shape, tables, x, y, b3.B3Telemetry())
        finally:
            b3.FAULT_SITE = None
        exp_arr = {f"grad.{n}.fp32": grads[n].cpu().numpy() for n in grads}
        got_arr = {f"grad.{n}.fp32": gd[n].cpu().numpy() for n in gd}
        mism = compare_arrays(exp_arr, got_arr, limit=200)
        names_hit = [m["name"] for m in mism]
        gate.check("T10 positive control: +1 scale drift at L3.L1 fails by name",
                   len(mism) > 0 and any("layers.3." in n or "layers.2." in n for n in names_hit),
                   len(mism), f"first={names_hit[:3]}")
        flip = dict(exp_arr)
        key = "grad.layers.7.mlp.w_down.weight.fp32"
        arr = flip[key].copy()
        arr.view(np.uint32)[0, 0] ^= 1
        flip[key] = arr
        mism2 = compare_arrays(exp_arr, flip, limit=10)
        gate.check("T10b positive control: 1-ulp flip fails by name",
                   len(mism2) == 1 and mism2[0]["name"] == key, 1, f"{mism2[:1]}")
        try:
            b3.check_lt(torch.tensor([1 << 62], dtype=torch.int64), b3.LIMIT_62, "pc")
            caught = False
        except ValueError:
            caught = True
        gate.check("T10c positive control: |N| = 2^62 trips the hard bound", caught, 1)

    else:
        cos_rows, tel = selftest_v26_tail(gate, device, ste_seqs, recipe=recipe)

    out = {"author": "Deepak Buddha", "ok": gate.ok, "rows": gate.rows,
           "ste_cosines": cos_rows, "telemetry": tel.to_dict(), "device": str(device)}
    tag = "SELFTEST" if recipe == "v2.2" else f"SELFTEST[{recipe}]"
    if recipe != "v2.2":
        out["recipe"] = recipe
    print(f"{tag} {'PASS' if gate.ok else 'FAIL'} ({sum(r['ok'] for r in gate.rows)}/{len(gate.rows)})")
    return out


def selftest_v26_tail(gate: "Gate", device: torch.device, ste_seqs: int,
                      recipe: str = "v2.7"
                      ) -> Tuple[Dict[str, float], "b3.B3Telemetry"]:
    """v2.6/v2.7 checks: full-Nano step, telemetry limits, frozen gains, controls."""
    import contextlib
    import io

    rec_v = recipe
    tokens = load_fixture_tokens(None)
    cfg = get_model_config("nano8m")
    shape = b3.Shape.from_cfg(cfg)
    tables = b3.Tables(shape, device)
    model = make_model(cfg, 0, device)
    params = dict(model.named_parameters())
    x = torch.tensor(tokens[: ste_seqs * 256].astype(np.int64), device=device).view(ste_seqs, 256)
    y = torch.tensor(tokens[1: ste_seqs * 256 + 1].astype(np.int64), device=device).view(ste_seqs, 256)

    tel = b3.B3Telemetry()
    fw, grads, ig = b3_step(params, shape, tables, x, y, tel, recipe=rec_v)
    _, grads2, ig2 = b3_step(params, shape, tables, x, y, b3.B3Telemetry(), recipe=rec_v)
    same = all(torch.equal(grads[n].view(torch.int32), grads2[n].view(torch.int32)) for n in grads)
    same &= all(torch.equal(a.n, b.n) for n in ig for a, b in zip(ig[n], ig2[n]))
    gate.check("T9 v2.6 determinism (2 runs, bitwise FP32 and integer N)", same, len(grads))

    names_ok = set(grads) == set(b3.grad_param_names(shape.n_layers, recipe=rec_v))
    gate.check("T9b v2.6 57 gradient matrices (no gain grads), 8,650,752 params, 0 violations",
               names_ok and len(grads) == 57 and tel.n_grad_elems == 8_650_752
               and tel.grad_n_violations == 0 and tel.max_grad_n_bits <= 62,
               tel.n_grad_elems, f"max_bits={tel.max_grad_n_bits} at {tel.max_grad_n_tensor}")

    ref, ref_loss = b3._ste_reference_v26(fw, shape, tables)
    cos_rows = {n: cosine(grads[n].cpu(), ref[n].cpu()) for n in grads}
    worst = min(cos_rows.items(), key=lambda kv: kv[1])
    med = statistics.median(cos_rows.values())
    dloss = abs(float(fw["loss_masked"]) - ref_loss)
    gate.check("T9c v2.6 STE float64 cosine (min > 0.90, median > 0.99, |dloss| < 5e-3)",
               worst[1] > 0.90 and med > 0.99 and dloss < 5e-3, len(cos_rows),
               f"min={worst[0]}:{worst[1]:.5f} median={med:.5f} |dloss|={dloss:.2e}")

    g_bad, g_tot = gain_entries_ne_1(params, shape.n_layers)
    fields = v26_step_fields(tel, g_bad)
    hard = [w for w in fields["watch"] if not w.startswith("cnt_2l_flush_lossy")]
    gate.check("T9d v2.6 telemetry limits (up < 2^39, op_frac [5,16], F [5,35], x_op <= 2^17, "
               "gamma != 1 is 0)", not hard, 5,
               f"up_log2={fields['max_log2_up_int']:.3f} op_frac=[{fields['op_frac_min']},"
               f"{fields['op_frac_max']}] F={fields['head_F']} x_op={fields['max_x_op_final']} "
               f"flush={fields['cnt_2l_flush_by_site']} watch={fields['watch']}")
    gate.check("T9e v2.6 17 gains are FP32 1.0 at init (4,352 entries)",
               g_bad == 0 and g_tot == 4352, g_tot, f"gamma_entries_ne_1={g_bad}")

    # T10 positive controls (run before the optimizer step, on the init weights).
    b3.FAULT_SITE = "L3.L1"
    try:
        _, gd, _ = b3_step(params, shape, tables, x, y, b3.B3Telemetry(), recipe=rec_v)
    finally:
        b3.FAULT_SITE = None
    exp_arr = {f"grad.{n}.fp32": grads[n].cpu().numpy() for n in grads}
    got_arr = {f"grad.{n}.fp32": gd[n].cpu().numpy() for n in gd}
    mism = compare_arrays(exp_arr, got_arr, limit=200)
    names_hit = [m["name"] for m in mism]
    gate.check("T10 v2.6 positive control: +1 scale drift at L3.L1 fails by name",
               len(mism) > 0 and any("layers.3." in n or "layers.2." in n for n in names_hit),
               len(mism), f"first={names_hit[:3]}")
    flip = dict(exp_arr)
    key = "grad.layers.7.mlp.w_down.weight.fp32"
    arr = flip[key].copy()
    arr.view(np.uint32)[0, 0] ^= 1
    flip[key] = arr
    mism2 = compare_arrays(exp_arr, flip, limit=10)
    gate.check("T10b v2.6 positive control: 1-ulp flip fails by name",
               len(mism2) == 1 and mism2[0]["name"] == key, 1, f"{mism2[:1]}")
    try:
        b3.check_lt(torch.tensor([1 << 62], dtype=torch.int64), b3.LIMIT_62, "pc")
        caught = False
    except ValueError:
        caught = True
    gate.check("T10c v2.6 positive control: |N| = 2^62 trips the hard bound", caught, 1)

    bad_params = dict(params)
    g_clone = params[b3.FINAL_NORM].detach().clone()
    g_clone.view(torch.int32)[0] ^= 1
    bad_params[b3.FINAL_NORM] = g_clone
    caught_fwd = False
    try:
        with torch.no_grad():
            b3.forward(bad_params, shape, tables, x, y, last_row_mask(y), None, recipe=rec_v)
    except ValueError as exc:
        caught_fwd = "GAIN_NOT_ONE" in str(exc)
    gate.check("T10d v2.6 positive control: 1-ulp gain perturbation refused by forward "
               "(GAIN_NOT_ONE)", caught_fwd, 1)

    with_gains = dict(grads)
    for nm in b3.frozen_gain_names(shape.n_layers):
        with_gains[nm] = torch.zeros(shape.d, dtype=torch.float32, device=device)
    caught_apply = False
    try:
        apply_grads(params, with_gains, recipe=rec_v, n_layers=shape.n_layers)
    except ValueError as exc:
        caught_apply = "GRAD_NAME_MISMATCH" in str(exc)
    gate.check("T10e v2.6 positive control: 74 gradients (gain grads present) refused by "
               "apply_grads", caught_apply, 1)

    synth = {"max_log2_up_int": 39.5, "op_frac_min": 4, "op_frac_max": 16, "head_F": 36,
             "max_x_op_final": X_OP_FINAL_LIMIT + 1, "gamma_entries_ne_1": 3,
             "cnt_2l_flush_lossy_by_site": {"N2": 2}}
    gate.check(f"T10f {rec_v} positive control: watch flags fire on out-of-limit telemetry",
               len(v26_watch(synth)) == 6, 6, f"{v26_watch(synth)}")

    # T9f: one AdamW step keeps the gains at exactly 1.0 and moves the 57 matrices.
    frozen = set(b3.frozen_gain_names(shape.n_layers))
    before = {n: p.detach().clone() for n, p in params.items()}
    opt = make_opt(model)
    opt.zero_grad()
    apply_grads(params, grads, recipe=rec_v, n_layers=shape.n_layers)
    gains_no_grad = all(params[n].grad is None for n in frozen)
    opt.step(telemetry=StepTelemetry())
    g_bad2, g_tot2 = gain_entries_ne_1(params, shape.n_layers)
    moved = sum(int(not torch.equal(before[n], params[n].detach())) for n in params if n not in frozen)
    gate.check(f"T9f {rec_v} AdamW step: gains stay FP32 1.0 (gamma_entries_ne_1 == 0), 57 matrices move",
               gains_no_grad and g_bad2 == 0 and g_tot2 == 4352 and moved == 57, g_tot2,
               f"gamma_entries_ne_1={g_bad2} moved={moved}/57 gains_no_grad={gains_no_grad}")

    # T11 clean-room b3_core_emul v2.6/v2.7 suite (CPU only, twin checks).
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ok_b3 = b3.selftest_v26(FIXTURE_TOKENS, recipe=rec_v)
    text = buf.getvalue()
    n_pass = sum(1 for ln in text.splitlines() if ln.startswith("[PASS]"))
    n_fail = sum(1 for ln in text.splitlines() if ln.startswith("[FAIL]"))
    for ln in text.splitlines():
        if ln.startswith("[FAIL]"):
            print("  " + ln)
    gate.check(f"T11 b3_core_emul {rec_v} suite (V1 to V8)", ok_b3 and n_fail == 0, n_pass,
               f"pass={n_pass} fail={n_fail}")
    return cos_rows, tel


# ---------------------------------------------------------------------------
# Twin fixture.
# ---------------------------------------------------------------------------

FIXTURE_TOKENS = Path("/tmp/k1b3/ts_head513.bin")


def load_fixture_tokens(path: Optional[Path]) -> np.ndarray:
    p = path or FIXTURE_TOKENS
    arr = np.fromfile(p, dtype=np.uint16)
    if arr.size < 513:
        raise ValueError(f"need 513 tokens in {p}")
    return arr[:513]


def _np(t: torch.Tensor) -> np.ndarray:
    a = t.detach().cpu()
    if a.dtype == torch.int64:
        if a.numel() and int(a.abs().max()) < (1 << 31):
            return a.to(torch.int32).numpy()
        return a.numpy()
    if a.dtype == torch.bool:
        return a.to(torch.uint8).numpy()
    return a.numpy()


def array_sha(name: str, a: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(f"{name}|{a.dtype.str}|{list(a.shape)}|".encode())
    h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def fixture_digest(arrays: Dict[str, np.ndarray]) -> Tuple[str, Dict[str, str]]:
    shas = {k: array_sha(k, arrays[k]) for k in sorted(arrays)}
    h = hashlib.sha256()
    for k, v in shas.items():
        h.update(f"{k} {v}\n".encode())
    return h.hexdigest(), shas


def compare_arrays(exp: Dict[str, np.ndarray], got: Dict[str, np.ndarray],
                   limit: int = 20) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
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
                    diff = np.flatnonzero(a.astype(np.int64).reshape(-1) != b.astype(np.int64).reshape(-1))
                    out.append({"name": k, "why": f"{diff.size} elems differ",
                                "first_flat_index": int(diff[0])})
        if len(out) >= limit:
            break
    for k in sorted(set(got) - set(exp)):
        if len(out) >= limit:
            break
        out.append({"name": k, "why": "unexpected"})
    return out


FWD_KEYS = ("x_in", "u1", "n1_pre", "n1", "q_rot", "k_rot", "v", "p", "av_norm", "h",
            "u2", "np_pre", "nm", "up", "gate", "gcode", "hop")


def export_step(pfx: str, fw, ig, grads, record, arrays: Dict[str, np.ndarray],
                debug: Dict[str, np.ndarray]) -> None:
    arrays[pfx + "in.tok"] = _np(fw["tok"].to(torch.int64))
    arrays[pfx + "in.tgt"] = _np(fw["tgt"].to(torch.int64))
    arrays[pfx + "in.em"] = _np(fw["em"].to(torch.int64))
    for name, w in fw["wc"].items():
        arrays[f"{pfx}w.{name}.code"] = b3.code_from_m0(w.m0).cpu().numpy()
        arrays[f"{pfx}w.{name}.e_tile"] = _np(w.e)
        arrays[f"{pfx}w.{name}.nz_tile"] = _np(w.nz)
        arrays[f"{pfx}w.{name}.floor"] = np.array(w.floor, dtype=np.int32)
    for name, g in fw["gam"].items():
        arrays[f"{pfx}gamma_int.{name}"] = _np(g)
        arrays[f"{pfx}e_gamma.{name}"] = np.array(int(fw["gam_e"][name]), dtype=np.int32)
    for l, rec in enumerate(fw["layers"]):
        for k in FWD_KEYS:
            arrays[f"{pfx}fwd.L{l}.{k}"] = _np(rec[k])
    for k in ("x_L", "uf", "nf_pre", "nf", "n_lg", "e_lg", "ce_p", "ce_den", "dl"):
        arrays[f"{pfx}fwd.head.{k}"] = _np(fw[k])
    for k in ("g_dl", "mant", "sh_loss", "n_tgt"):
        arrays[f"{pfx}fwd.head.{k}"] = np.array(int(fw[k]), dtype=np.int64)
    for name, legs in ig.items():
        tags = ["dU", "scat"] if name == b3.EMB else [""]
        for tag, gr in zip(tags, legs):
            base = f"{pfx}grad.{name}" + (f".{tag}" if tag else "")
            arrays[base + ".N"] = gr.n.detach().cpu().numpy()
            arrays[base + ".a_floor"] = _np(gr.a_floor)
            if gr.b_floor is not None:
                arrays[base + ".b_floor"] = _np(gr.b_floor)
            arrays[base + ".e_off"] = np.array(gr.off, dtype=np.int32)
        arrays[f"{pfx}grad.{name}.fp32"] = grads[name].detach().cpu().numpy()
    for k, v in record.items():
        debug[pfx + k] = _np(v)


def build_fixture(device: torch.device, tokens_path: Optional[Path], out_base: Path) -> Dict[str, Any]:
    tokens = load_fixture_tokens(tokens_path)
    cfg = get_model_config("nano8m")
    shape = b3.Shape.from_cfg(cfg)
    tables = b3.Tables(shape, device)
    model = make_model(cfg, 0, device)
    params = dict(model.named_parameters())
    opt = make_opt(model)
    arrays: Dict[str, np.ndarray] = {}
    debug: Dict[str, np.ndarray] = {}
    arrays["tab.rope_cos"] = _np(tables.cos)
    arrays["tab.rope_sin"] = _np(tables.sin)
    arrays["tab.silu_m0"] = _np(tables.silu)
    arrays["tab.dsilu_m0"] = _np(tables.dsilu)
    for tag, (in_frac, _hi, lo_bits, out_frac) in (("ce", b3.CE_EXP_CFG), ("attn", b3.ATTN_EXP_CFG)):
        arrays[f"tab.exp_{tag}"] = np.array(b3.exp_table(in_frac, lo_bits, out_frac), dtype=np.int32)
    steps_meta = []
    for step in (1, 2):
        off = (step - 1) * 256
        x = torch.tensor(tokens[off: off + 256].astype(np.int64), device=device).view(1, 256)
        y = torch.tensor(tokens[off + 1: off + 257].astype(np.int64), device=device).view(1, 256)
        tel = b3.B3Telemetry()
        record: Dict[str, torch.Tensor] = {}
        fw, grads, ig = b3_step(params, shape, tables, x, y, tel, record=record)
        def _is_one(n: str) -> torch.Tensor:
            e = fw["gam_e"][n]
            return fw["gam"][n] == (1 << -e) if e < 0 else torch.zeros_like(fw["gam"][n], dtype=torch.bool)

        gam_one = all(bool(_is_one(n).all()) for n in fw["gam"])
        n_gamma_ne1 = sum(int((~_is_one(n)).sum()) for n in fw["gam"])
        export_step(f"s{step}.", fw, ig, grads, record, arrays, debug)
        master_sha = hashlib.sha256()
        for n in sorted(params):
            master_sha.update(params[n].detach().cpu().numpy().tobytes())
        e_g_rng = {}
        nbits = {}
        for name, legs in ig.items():
            eg = [gr.e_g() for gr in legs]
            e_g_rng[name] = [int(min(int(t.min()) for t in eg)), int(max(int(t.max()) for t in eg))]
            nbits[name] = max(int(gr.n.abs().max()).bit_length() for gr in legs)
        steps_meta.append({
            "step": step, "token_slot": [off, off + 257], "gamma_all_one": gam_one,
            "gamma_entries_ne_1": n_gamma_ne1, "loss_masked_f64": fw["loss_masked"],
            "loss_all_f64": fw["loss_all"], "n_tgt": fw["n_tgt"], "mant": fw["mant"],
            "sh_loss": fw["sh_loss"], "g_dl": fw["g_dl"], "master_fp32_sha256": master_sha.hexdigest(),
            "telemetry": tel.to_dict(), "n_bits_per_tensor": nbits, "e_g_range_per_tensor": e_g_rng,
        })
        print(f"[fixture] step {step} loss={fw['loss_masked']:.6f} gamma_all_one={gam_one} "
              f"max_bits={tel.max_grad_n_bits} ({tel.max_grad_n_tensor})")
        if step == 1:
            opt.zero_grad()
            apply_grads(params, grads)
            opt.step(telemetry=StepTelemetry())
    if steps_meta[0]["gamma_all_one"] is not True or steps_meta[1]["gamma_all_one"] is not False:
        raise RuntimeError("FIXTURE_GAMMA_PRECONDITION")
    digest, shas = fixture_digest(arrays)
    dbg_digest, _ = fixture_digest(debug)
    out_base.parent.mkdir(parents=True, exist_ok=True)
    npz_path = out_base.with_suffix(".npz")
    dbg_path = out_base.parent / (out_base.name + "_debug.npz")
    np.savez_compressed(npz_path, **arrays)
    np.savez_compressed(dbg_path, **debug)
    manifest = {
        "author": "Deepak Buddha",
        "lane": "B3-1a",
        "spec": SPEC_REF,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "torch": torch.__version__,
        "shape": {"name": "nano8m", "batch": 1, "seq": 256, "n_layers": shape.n_layers, "d": shape.d,
                  "n_heads": shape.n_heads, "n_kv": shape.n_kv, "head_dim": shape.dh,
                  "d_ff": shape.d_ff, "vocab": shape.vocab, "tied": True,
                  "params": cfg.exact_param_count()},
        "init": {"seed": 0, "init_arm": INIT_ARM, "note": "LlamaModel init after set_deterministic_seed(0); "
                 "step 2 masters follow 1 ExactFP32AdamW step (lr 6e-4, betas 0.9/0.95, eps 1e-8, "
                 "wd 0.1 masked, clip 1.0) on the step-1 B.3-Core FP32 gradients"},
        "tokens": {"source": "TinyStories 4M train.bin (uint16)", "slots": "[0, 257) and [256, 513)",
                   "train_bin_sha256": "6202c8931613cf8219d919a213a01d32172be1d0fd91458d1e798aa5f3c43e17",
                   "head513_sha256": hashlib.sha256(tokens.astype(np.uint16).tobytes()).hexdigest()},
        "constants": {"FRAC": b3.FRAC, "K_RF": b3.K_RF, "GAMMA_WQ": b3.GAMMA_WQ, "ROPE_FRAC": b3.ROPE_FRAC,
                      "P_FRAC": b3.P_FRAC, "SH_D": b3.SH_D, "SH_C": b3.SH_C, "CE_EXP_CFG": b3.CE_EXP_CFG,
                      "ATTN_EXP_CFG": b3.ATTN_EXP_CFG, "SILU_IN_EXP": b3.SILU_IN_EXP,
                      "RMS_EPS": b3.RMS_EPS, "ZERO_SH": b3.ZERO_SH, "TOKEN_BLOCK": b3.TOKEN_BLOCK,
                      "SCALE_CLAMP": [b3.SCALE_LO, b3.SCALE_HI], "FLOOR_SPAN": b3.FLOOR_SPAN},
        "declared_interpretations": b3.DECLARED_INTERPRETATIONS,
        "layout": {
            "weights": "s{k}.w.<param>.code (uint8 OCP E4M3FN), .e_tile (128x128 or min(128, dim) tiles), "
                       ".nz_tile, .floor (per-matrix max - 6); value = m0(code) * 2^(e_tile - 9)",
            "gamma": "s{k}.gamma_int.<param> on 2^(s{k}.e_gamma.<param>): FP32 (gsm, e_c) through the "
                     "per-vector W_q = 23 RNE normalizer (I2)",
            "forward": "s{k}.fwd.L{l}.<name> int on 2^-14 grid (p on 2^-24, u and gamma on 2^-14, "
                       "gcode E4M3 code); s{k}.fwd.head.* (n_lg exact on 2^e_lg; ce_p on 2^-24; "
                       "dl on 2^g_dl)",
            "grads": "s{k}.grad.<param>.N int64 with .a_floor, .b_floor, .e_off: e_G[i, j] = "
                     "a_floor[i] + b_floor[j] + e_off (gain: a + b + off, scalars per column); "
                     "tok_emb.weight has legs .dU (mat) and .scat (e_G[v, c] = a_floor[c] + e_off); "
                     ".fp32 = single-rounding CASTIN (tied embedding: fl32(dU + scat))",
            "debug": "b3_twin_fixture_debug.npz holds backward intermediates s{k}.bwd.*",
        },
        "steps": steps_meta,
        "n_arrays": len(arrays),
        "array_sha256": shas,
        "digest_sha256": digest,
        "debug_digest_sha256": dbg_digest,
        "code_sha256": code_hashes(),
        "files": {"npz": npz_path.name, "debug_npz": dbg_path.name},
    }
    out_base.with_suffix(".json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(f"[fixture] {len(arrays)} arrays digest={digest} debug={dbg_digest}")
    return manifest


def load_npz(path: Path) -> Dict[str, np.ndarray]:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


# ---------------------------------------------------------------------------
# K1-8 training arm.
# ---------------------------------------------------------------------------


@torch.no_grad()
def val_loss(params, shape, tables, dataset, device, n_batches: int,
             recipe: str = "v2.2") -> float:
    n = min(n_batches, max(1, int(dataset.num_val_steps)))
    out = []
    for bi in range(n):
        x, y, _ = dataset.get_val_batch(bi, device)
        if recipe == "v2.2":
            fw = b3.forward(params, shape, tables, x, y, None, None, need_backward=False)
        else:
            fw = b3.forward(params, shape, tables, x, y, None, None, need_backward=False,
                            recipe=recipe)
        out.append(fw["loss_all"])
    return float(sum(out) / len(out))


def run_seed(cfg, seed: int, steps: int, dataset, device: torch.device, eval_every: int,
             val_batches: int, log_every: int, recipe: str = "v2.7") -> Dict[str, Any]:
    shape = b3.Shape.from_cfg(cfg)
    tables = b3.Tables(shape, device)
    model = make_model(cfg, seed, device)
    params = dict(model.named_parameters())
    opt = make_opt(model)
    t0 = time.perf_counter()
    init_val = val_loss(params, shape, tables, dataset, device, val_batches, recipe)
    val_hist = [{"step": 0, "val_loss": init_val}]
    step_hist: List[Dict[str, Any]] = []
    total = b3.B3Telemetry()
    all_finite = math.isfinite(init_val)
    clip_events = 0
    v26 = recipe in V26_FAMILY
    aborted: Optional[Dict[str, Any]] = None
    gamma_bad = 0
    for step in range(1, steps + 1):
        x, y, _ = dataset.get_train_batch(step - 1, device)
        tel = b3.B3Telemetry()
        if v26:
            try:
                fw, grads, _ = b3_step(params, shape, tables, x, y, tel, recipe=recipe)
            except ValueError as exc:  # a declared v2.6 range check refused the step
                aborted = {"step": step, "error": str(exc), "partial_telemetry": tel.to_dict()}
                all_finite = False
                print(f"[{ARM_ID} s={seed} {recipe}] ABORT at step {step}: {exc}", flush=True)
                break
        else:
            fw, grads, _ = b3_step(params, shape, tables, x, y, tel)
        opt.zero_grad()
        if v26:
            apply_grads(params, grads, recipe, shape.n_layers)
        else:
            apply_grads(params, grads)
        st = StepTelemetry()
        opt.step(telemetry=st)
        total.merge(tel)
        loss = float(fw["loss_masked"])
        all_finite &= math.isfinite(loss) and math.isfinite(st.grad_norm)
        clip_events += int(st.clip_fired)
        rec = {"step": step, "train_loss": loss, "train_loss_all": float(fw["loss_all"]),
               "grad_norm": st.grad_norm, "clip_fired": st.clip_fired,
               "adamw_update_rms": st.adamw_update_rms}
        rec.update({k: v for k, v in tel.to_dict().items() if k not in ("site_max_bits", "limb_overflow")})
        rec["limb_overflow_tiles"] = sum(tel.limb_overflow.values())
        if v26:
            gamma_bad, _ = gain_entries_ne_1(params, shape.n_layers)
            rec.update(v26_step_fields(tel, gamma_bad))
            if rec["watch"]:
                print(f"[{ARM_ID} s={seed} {recipe}] WATCH step {step}: {rec['watch']}", flush=True)
        step_hist.append(rec)
        if (eval_every > 0 and step % eval_every == 0) or step == steps:
            v = val_loss(params, shape, tables, dataset, device, val_batches, recipe)
            all_finite &= math.isfinite(v)
            val_hist.append({"step": step, "val_loss": v})
        if log_every > 0 and (step == 1 or step % log_every == 0 or step == steps):
            el = time.perf_counter() - t0
            print(f"[{ARM_ID} s={seed}] step {step}/{steps} loss={loss:.4f} gnorm={st.grad_norm:.3f} "
                  f"maxN={tel.max_grad_n_bits}b qcap={tel.cnt_q_eq_pos_qcap} "
                  f"gsh24={tel.cnt_gout_sh_gt_24} ph={tel.cnt_sum_ph_gt_2p24} "
                  f"m126={tel.cnt_delta_b_at_min126} spread={tel.peak_spread} "
                  f"sat={tel.saturations} t={el:.0f}s", flush=True)
            if v26:
                print(f"[{ARM_ID} s={seed} {recipe}] step {step} "
                      f"up_log2={rec['max_log2_up_int']:.3f}/{UP_LOG2_LIMIT} "
                      f"op_frac=[{rec['op_frac_min']},{rec['op_frac_max']}] F={rec['head_F']} "
                      f"x_op={rec['max_x_op_final']} xfl={rec['cnt_xfl_tight']} "
                      f"n8_tie={rec['cnt_n8_tie']} l13_ph={rec['cnt_l13_ph_eq_2p24']} "
                      f"flush2l={rec['cnt_2l_flush_by_site']} gamma_ne1={rec['gamma_entries_ne_1']}",
                      flush=True)
    wall = time.perf_counter() - t0
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{cfg.name}_{ARM_ID}_seed{seed}_s{steps}_{ts}"
    done = len(step_hist)
    tok_total = done * cfg.tokens_per_step
    summary = {
        "run_id": run_id, "author": "Deepak Buddha", "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "shape": cfg.name, "arm_id": ARM_ID, "arm_title": arm_title(recipe), "spec": spec_ref(recipe),
        "seed": seed, "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "data_source": dataset.source_name, "data_sha256": dataset.data_sha256,
        "steps": done if aborted else steps, "tokens_per_step": cfg.tokens_per_step, "total_tokens": tok_total,
        "exact_param_count": cfg.exact_param_count(),
        "hyperparams": {k: getattr(get_arm_config(INIT_ARM).optim, k) for k in
                        ("lr", "eps", "weight_decay", "grad_clip")} | {
                            "betas": list(get_arm_config(INIT_ARM).optim.betas)},
        "train_loss_note": "train_loss is the masked (row S-1 dropped) CE of the integer forward; "
                           "val_loss is CE over all positions of the integer forward in float64",
        "all_finite": bool(all_finite), "init_val_loss": init_val,
        "final_train_loss": step_hist[-1]["train_loss"] if step_hist else None, "final_val_loss": val_hist[-1]["val_loss"],
        "min_val_loss": min(v["val_loss"] for v in val_hist), "wall_time_sec": wall,
        "tokens_per_sec": tok_total / max(wall, 1e-9), "total_clip_events": clip_events,
        "b3_totals": total.to_dict(),
        "declared_interpretations": (b3.DECLARED_INTERPRETATIONS_V26 if v26
                                     else b3.DECLARED_INTERPRETATIONS),
        "code_sha256": code_hashes(),
        "twin_parity": ("pending (B3-1b Rust twin not yet compared)" if not v26 else
                        f"pending (B3-1b {recipe} Rust twin parity; confirmation run follows it)"),
        "val_history": val_hist, "step_history": step_hist,
    }
    if v26:
        summary["recipe"] = recipe
        summary["trainable_weight_matrices"] = len(b3.grad_param_names(shape.n_layers, recipe))
        summary["trainable_params"] = int(total.n_grad_elems)
        summary["frozen_gain_vectors"] = len(b3.frozen_gain_names(shape.n_layers))
        summary["v26_summary"] = v26_summary(step_hist, gamma_bad)
        summary["completed"] = aborted is None
        if aborted:
            summary["aborted"] = aborted
    return summary


def code_hashes() -> Dict[str, str]:
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in (K1_DIR / "b3_core_emul.py", K1_DIR / "run_k1_8.py", K1_DIR / "exact_ops.py",
                      K1_DIR / "model.py", K1_DIR / "config.py", K1_DIR / "data.py")}


def update_k18_scoreboard(results_dir: Path, baseline_sb: Optional[Path], summary: Dict[str, Any],
                          kill: float = KILL_THRESHOLD_REL_VAL_LOSS, fresh: bool = False) -> Dict[str, Any]:
    sb_path = results_dir / "scoreboard_k1_8.json"
    sb = (json.loads(sb_path.read_text()) if sb_path.exists() and not fresh
          else {"author": "Deepak Buddha", "runs": {}})
    key = f"{summary['shape']}::{summary['arm_id']}::seed{summary['seed']}"
    tot = summary["b3_totals"]
    sb["runs"][key] = {k: summary[k] for k in ("run_id", "seed", "steps", "total_tokens", "all_finite",
                                               "init_val_loss", "final_train_loss", "final_val_loss",
                                               "min_val_loss", "wall_time_sec", "total_clip_events",
                                               "data_sha256", "device_name")}
    sb["runs"][key]["b3_totals"] = {k: v for k, v in tot.items() if k != "site_max_bits"}
    sb["runs"][key]["code_sha256"] = summary.get("code_sha256", {})
    sb["runs"][key]["twin_parity"] = summary.get("twin_parity", "")
    run_recipe = summary.get("recipe", "v2.2")
    if run_recipe in V26_FAMILY:
        sb["runs"][key]["recipe"] = run_recipe
        sb["runs"][key]["v26_summary"] = summary["v26_summary"]
    runs = [r for r in sb["runs"].values()]
    vals = [r["final_val_loss"] for r in runs]
    agg: Dict[str, Any] = {
        "arm_id": ARM_ID, "recipe": run_recipe, "n_seeds": len(runs),
        "seeds": sorted(r["seed"] for r in runs),
        "all_finite": all(r["all_finite"] for r in runs),
        "mean_final_val_loss": statistics.mean(vals),
        "std_final_val_loss": statistics.stdev(vals) if len(vals) > 1 else 0.0,
    }
    for k in ("cnt_q_eq_pos_qcap", "cnt_gout_sh_gt_24", "cnt_sum_ph_gt_2p24", "cnt_delta_b_at_min126",
              "saturations", "over13", "grad_n_violations", "flush_lossy_rows", "castin_subnormal"):
        agg["total_" + k] = sum(int(r["b3_totals"][k]) for r in runs)
    agg["peak_spread"] = max(int(r["b3_totals"]["peak_spread"]) for r in runs)
    agg["max_grad_n_bits"] = max(int(r["b3_totals"]["max_grad_n_bits"]) for r in runs)
    best = max(runs, key=lambda r: int(r["b3_totals"]["max_grad_n"]))
    agg["max_grad_n"] = int(best["b3_totals"]["max_grad_n"])
    agg["max_grad_n_tensor"] = best["b3_totals"]["max_grad_n_tensor"]
    lo: Dict[str, int] = {}
    for r in runs:
        for s_, c in r["b3_totals"].get("limb_overflow", {}).items():
            site = s_.split(".")[-1]
            lo[site] = lo.get(site, 0) + int(c)
    agg["limb_overflow_tiles_by_site"] = lo
    v26_runs = [r["v26_summary"] for r in runs if "v26_summary" in r]
    if v26_runs:
        recipes_seen = sorted({r.get("recipe", "v2.6") for r in runs if "v26_summary" in r})
        agg["recipe"] = recipes_seen[-1] if len(recipes_seen) == 1 else "+".join(recipes_seen)
        agg["v26"] = {
            "max_log2_up_int": max(v["max_log2_up_int"] for v in v26_runs),
            "up_log2_limit": UP_LOG2_LIMIT,
            "op_frac_min": min(v["op_frac_min"] for v in v26_runs),
            "op_frac_max": max(v["op_frac_max"] for v in v26_runs),
            "head_F_min": min(v["head_F_min"] for v in v26_runs),
            "head_F_max": max(v["head_F_max"] for v in v26_runs),
            "max_x_op_final": max(v["max_x_op_final"] for v in v26_runs),
            "gamma_entries_ne_1_max": max(v["gamma_entries_ne_1_max"] for v in v26_runs),
            "steps_with_watch": sum(len(v["steps_with_watch"]) for v in v26_runs),
        }
        for k in ("cnt_xfl_tight", "cnt_n8_tie", "cnt_gout_sh_gt_24", "cnt_l13_ph_eq_2p24"):
            agg["v26"]["total_" + k] = sum(v["total_" + k] for v in v26_runs)
        for k in ("cnt_2l_flush_by_site", "cnt_2l_flush_lossy_by_site"):
            agg["v26"][k] = {s_: sum(v[k].get(s_, 0) for v in v26_runs) for s_ in ELIGIBLE_3L}
        agg["v26"]["sites_needing_3limb"] = sorted(
            s_ for s_, c in agg["v26"]["cnt_2l_flush_by_site"].items() if c > 0)
    agg["run_code_sha256"] = sorted({json.dumps(r.get("code_sha256", {}), sort_keys=True) for r in runs})
    agg["scoreboard_tool_sha256"] = code_hashes()["run_k1_8.py"]
    if baseline_sb is not None and baseline_sb.exists():
        base = json.loads(baseline_sb.read_text())
        for bid in ("K1-0", "K1-7"):
            ent = base.get("arms", {}).get(f"{summary['shape']}::{bid}")
            if not ent:
                raise KeyError(f"BASELINE_MISSING {summary['shape']}::{bid} in {baseline_sb}")
            m = float(ent["mean_final_val_loss"])
            rel = (agg["mean_final_val_loss"] - m) / m
            per_seed = {int(r["seed"]): float(r["final_val_loss"]) for r in base["runs"].values()
                        if r["shape"] == summary["shape"] and r["arm_id"] == bid}
            agg[f"vs_{bid}"] = {"mean": m, "std": ent.get("std_final_val_loss"),
                                "n_seeds": ent.get("n_seeds"), "per_seed": per_seed,
                                "delta_pct": 100.0 * rel,
                                "kill_status": "KILL" if (rel > kill or not agg["all_finite"]) else "PASS"}
        agg["kill_status"] = agg["vs_K1-0"]["kill_status"]
        agg["data_sha256"] = sorted({r["data_sha256"] for r in runs})
        agg["baseline_scoreboard"] = str(baseline_sb)
    agg["kill_threshold_rel_val_loss"] = kill
    sb["arm"] = agg
    sb["updated_utc"] = datetime.now(timezone.utc).isoformat()
    results_dir.mkdir(parents=True, exist_ok=True)
    tmp = sb_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(sb, indent=2) + "\n", encoding="utf-8")
    tmp.replace(sb_path)
    return sb


# ---------------------------------------------------------------------------
# CLI.
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    def add_recipe(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--recipe", choices=RECIPES, default="v2.7",
                        help="B.3-Core recipe (default v2.7; v2.2/v2.6 kept for compat)")

    p = sub.add_parser("selftest")
    add_recipe(p)
    p.add_argument("--device", default="cpu")
    p.add_argument("--ste-seqs", type=int, default=1)
    p.add_argument("--tokens", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None)
    p = sub.add_parser("fixture")
    add_recipe(p)
    p.add_argument("--device", default="cpu")
    p.add_argument("--tokens", type=Path, default=None)
    p.add_argument("--out", type=Path, default=K1_DIR / "b3_twin_fixture")
    p = sub.add_parser("compare")
    p.add_argument("expected", type=Path)
    p.add_argument("actual", type=Path)
    p.add_argument("--prefix", default="")
    p = sub.add_parser("train")
    add_recipe(p)
    p.add_argument("--data", required=True)
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--steps", type=int, default=488)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--val-batches", type=int, default=12)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--device", default="auto")
    p.add_argument("--results-dir", "--out-dir", dest="results_dir", type=Path, default=None,
                   help="default results_k1_8[_v26|_v27] by recipe")
    p.add_argument("--baseline-scoreboard", type=Path, default=K1_DIR / "results" / "scoreboard.json")
    p.add_argument("--no-scoreboard", action="store_true")
    p = sub.add_parser("scoreboard")
    add_recipe(p)
    p.add_argument("--results-dir", "--out-dir", dest="results_dir", type=Path, required=True)
    p.add_argument("--baseline-scoreboard", type=Path, default=K1_DIR / "results" / "scoreboard.json")
    p.add_argument("--steps", type=int, default=488)
    a = ap.parse_args(argv)

    if a.cmd == "selftest":
        global FIXTURE_TOKENS
        if a.tokens:
            FIXTURE_TOKENS = a.tokens
        res = selftest(resolve_device(a.device), a.ste_seqs, a.recipe)
        if a.out:
            a.out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
        return 0 if res["ok"] else 1
    if a.cmd == "fixture":
        if a.recipe != "v2.2":
            raise SystemExit(f"fixture --recipe {a.recipe} is built by b3_core_emul.py --recipe "
                             f"{a.recipe} --fixture (this command writes the v2.2 fixture only)")
        build_fixture(resolve_device(a.device), a.tokens, a.out)
        return 0
    if a.cmd == "compare":
        ea = {k: v for k, v in load_npz(a.expected).items() if k.startswith(a.prefix)}
        ga = {k: v for k, v in load_npz(a.actual).items() if k.startswith(a.prefix)}
        mism = compare_arrays(ea, ga, limit=50)
        de, _ = fixture_digest(ea)
        dg, _ = fixture_digest(ga)
        print(f"expected digest {de}\nactual   digest {dg}")
        for m in mism:
            print(f"MISMATCH {m}")
        print(f"COMPARE {'PASS' if not mism else 'FAIL'} arrays={len(ea)} mismatches={len(mism)}")
        return 0 if not mism else 1
    if a.cmd == "train":
        device = resolve_device(a.device)
        cfg = get_model_config("nano8m")
        seeds = [int(s) for s in a.seeds.split(",") if s.strip()]
        ds = BinTokenDataset(data_dir=a.data, ctx_len=cfg.ctx_len, batch_size=cfg.batch_size)
        if a.results_dir is None:
            a.results_dir = DEFAULT_RESULTS[a.recipe]
        check_results_dir(a.recipe, a.results_dir)
        a.results_dir.mkdir(parents=True, exist_ok=True)
        for seed in seeds:
            summ = run_seed(cfg, seed, a.steps, ds, device, a.eval_every, a.val_batches,
                            a.log_every, a.recipe)
            out = a.results_dir / f"{summ['run_id']}.json"
            out.write_text(json.dumps(summ, indent=1) + "\n", encoding="utf-8")
            print(f"[{ARM_ID} s={seed}] final_val={summ['final_val_loss']:.6f} "
                  f"wall={summ['wall_time_sec']:.1f}s -> {out}", flush=True)
            if summ.get("aborted"):
                print(f"[{ARM_ID} s={seed}] ABORTED at step {summ['aborted']['step']}: "
                      f"{summ['aborted']['error']}; later seeds skipped", flush=True)
                return 1
            if not a.no_scoreboard:
                sb = update_k18_scoreboard(a.results_dir, a.baseline_scoreboard, summ)
                print(json.dumps(sb["arm"], indent=1), flush=True)
        return 0
    if a.cmd == "scoreboard":
        check_results_dir(a.recipe, a.results_dir)
        runs = []
        for f in sorted(a.results_dir.glob(f"*_{ARM_ID}_seed*_s{a.steps}_*.json")):
            r = json.loads(f.read_text())
            if r.get("recipe", "v2.2") == a.recipe and not r.get("aborted"):
                runs.append(r)
        runs.sort(key=lambda r: r["timestamp_utc"])
        if not runs:
            print("no runs")
            return 1
        sb = None
        for i, r in enumerate(runs):
            sb = update_k18_scoreboard(a.results_dir, a.baseline_scoreboard, r, fresh=(i == 0))
        print(json.dumps(sb["arm"], indent=1))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
