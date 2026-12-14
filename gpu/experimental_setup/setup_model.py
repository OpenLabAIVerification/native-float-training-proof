#!/usr/bin/env python3
"""Deterministic Llama Nano 8M ZKLL3C model and manifest generator.

Author: Deepak Buddha.

Exports a deterministic seeded Llama Nano 8M checkpoint in the exact ZKLL3C
binary container consumed by `tv_f8_m2_prove`, alongside a matching
`nano8m.manifest` (`fp8_grid=ocp448`, `rope_grid=fp8`). No external weights
download is required: initialization uses a fixed seed (`--seed 42`) and
standard Llama 3.2 normal init (`std = 0.02`, residual projections scaled by
`1 / sqrt(2 * L)`), quantized cleanly to OCP E4M3FN (max 448, RNE).

Usage:
  python3 experimental_setup/setup_model.py --out-dir ./artifacts/model
  python3 experimental_setup/setup_model.py --out-dir ./artifacts/model --verify
"""
import argparse
import hashlib
import json
import math
import os
import struct
import sys

import numpy as np

# Llama Nano 8M geometry (must match prover constants in tv_f8_m2_prove.rs).
N_LAYERS = 8
D_MODEL = 256
N_Q_HEADS = 4
N_KV_HEADS = 1
HEAD_DIM = 64
D_FF = 1024
VOCAB = 4096
SEQ_LEN = 256

# OCP E4M3FN constants (max finite = 448.0, no Inf, NaN = 0x7f / 0xff).
E4M3_MAX = 448.0


def build_e4m3_table():
    """Return sorted finite OCP E4M3 positive magnitudes and byte codes."""
    vals = []
    codes = []
    for code in range(0, 127):  # 0x7f is NaN
        exp = (code >> 3) & 0xF
        man = code & 0x7
        if exp == 0:
            v = (man / 8.0) * (2.0 ** -6)
        else:
            v = (1.0 + man / 8.0) * (2.0 ** (exp - 7))
        vals.append(v)
        codes.append(code)
    return np.array(vals, dtype=np.float64), np.array(codes, dtype=np.uint8)


_E4M3_VALS, _E4M3_CODES = build_e4m3_table()


def quantize_ocp_e4m3_tensor(arr_f32):
    """Compute tensor-wide power-of-2 scale s and OCP E4M3FN byte codes.

    Scale convention matches `tv_f8_m2_prove.rs`: value ~= e4m3(c) * 2^(-s),
    so `scaled = arr * 2^s` fits in `[-448, 448]`. Clamps `s` to `[-9, 126]`.
    """
    x = np.asarray(arr_f32, dtype=np.float64)
    amax = float(np.max(np.abs(x)))
    if amax == 0.0:
        s = 0
    else:
        # Largest integer s such that amax * 2^s <= 448.0.
        s = int(math.floor(math.log2(E4M3_MAX / amax)))
        s = max(-9, min(126, s))
    scaled = x * (2.0 ** s)
    sign = (scaled < 0).astype(np.uint8) << 7
    mag = np.clip(np.abs(scaled), 0.0, E4M3_MAX)
    # Nearest neighbor on sorted finite OCP E4M3 positive grid (RNE ties).
    idx = np.searchsorted(_E4M3_VALS, mag, side="left")
    idx_hi = np.clip(idx, 0, len(_E4M3_VALS) - 1)
    idx_lo = np.clip(idx - 1, 0, len(_E4M3_VALS) - 1)
    d_lo = np.abs(mag - _E4M3_VALS[idx_lo])
    d_hi = np.abs(_E4M3_VALS[idx_hi] - mag)
    # Round-to-nearest-even on exact midpoints.
    choose_hi = (d_hi < d_lo) | ((d_hi == d_lo) & ((_E4M3_CODES[idx_hi] & 1) == 0))
    chosen = np.where(choose_hi, _E4M3_CODES[idx_hi], _E4M3_CODES[idx_lo])
    out = (sign | chosen).astype(np.uint8)
    # Canonicalize -0.0 (0x80) to +0.0 (0x00).
    out[out == 0x80] = 0x00
    return s, out


def f32_to_bf16_u16(arr_f32):
    """Round FP32 array to BF16 u16 bit patterns (round-to-nearest-even)."""
    u32 = np.asarray(arr_f32, dtype=np.float32).view(np.uint32)
    lsb = (u32 >> 16) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    return ((u32 + rounding_bias) >> 16).astype(np.uint16)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_nano8m(out_dir, seed=42, date_string="2026-12-03", tokenizer_path=None):
    """Generate deterministic `nano8m.zkll` and `nano8m.manifest`."""
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    std = 0.02
    resid_std = std / math.sqrt(2.0 * N_LAYERS)

    meta = []
    blob = bytearray()

    def push_tensor(name, raw_bytes, kind=""):
        meta.append({"name": name, "kind": kind, "offset": len(blob)})
        blob.extend(raw_bytes)

    # Tied embedding `[V, D]` stored as BF16 u16-LE, and unembedding `[D, V]` E4M3.
    emb_f32 = rng.normal(0.0, std, size=(VOCAB, D_MODEL)).astype(np.float32)
    emb_bf16 = f32_to_bf16_u16(emb_f32)
    push_tensor("tok_emb", emb_bf16.astype("<u2").tobytes(), kind="bf16")
    s_unemb, unemb_codes = quantize_ocp_e4m3_tensor(emb_f32.T)
    push_tensor("w_unemb", unemb_codes.tobytes(), kind="fp8")

    layer_scales = []
    for l in range(N_LAYERS):
        wq_all = rng.normal(0.0, std, size=(N_Q_HEADS, D_MODEL, HEAD_DIM)).astype(np.float32)
        wo_all = rng.normal(0.0, resid_std, size=(N_Q_HEADS, HEAD_DIM, D_MODEL)).astype(np.float32)
        wk_all = rng.normal(0.0, std, size=(N_KV_HEADS, D_MODEL, HEAD_DIM)).astype(np.float32)
        wv_all = rng.normal(0.0, std, size=(N_KV_HEADS, D_MODEL, HEAD_DIM)).astype(np.float32)
        w_gate = rng.normal(0.0, std, size=(D_MODEL, D_FF)).astype(np.float32)
        w_up = rng.normal(0.0, std, size=(D_MODEL, D_FF)).astype(np.float32)
        w_down = rng.normal(0.0, resid_std, size=(D_FF, D_MODEL)).astype(np.float32)

        s_wq, c_wq = quantize_ocp_e4m3_tensor(wq_all)
        s_wo, c_wo = quantize_ocp_e4m3_tensor(wo_all)
        s_wk, c_wk = quantize_ocp_e4m3_tensor(wk_all)
        s_wv, c_wv = quantize_ocp_e4m3_tensor(wv_all)
        s_gate, c_gate = quantize_ocp_e4m3_tensor(w_gate)
        s_up, c_up = quantize_ocp_e4m3_tensor(w_up)
        s_down, c_down = quantize_ocp_e4m3_tensor(w_down)

        for h in range(N_Q_HEADS):
            push_tensor(f"h{l}.wq.{h}", c_wq[h].tobytes(), kind="fp8")
            push_tensor(f"h{l}.wo.{h}", c_wo[h].tobytes(), kind="fp8")
        for g in range(N_KV_HEADS):
            push_tensor(f"h{l}.wk.{g}", c_wk[g].tobytes(), kind="fp8")
            push_tensor(f"h{l}.wv.{g}", c_wv[g].tobytes(), kind="fp8")
        push_tensor(f"h{l}.w_gate", c_gate.tobytes(), kind="fp8")
        push_tensor(f"h{l}.w_up", c_up.tobytes(), kind="fp8")
        push_tensor(f"h{l}.w_down", c_down.tobytes(), kind="fp8")

        layer_scales.append({
            "wq": s_wq,
            "wk": s_wk,
            "wv": s_wv,
            "wo": s_wo,
            "gate": s_gate,
            "up": s_up,
            "down": s_down,
        })

    header = {
        "model_id": f"llama-nano-8m-seeded-{seed}",
        "config": {
            "n_q_heads": N_Q_HEADS,
            "n_kv_heads": N_KV_HEADS,
            "head_dim": HEAD_DIM,
            "n_layer": N_LAYERS,
            "vocab": VOCAB,
            "rope_theta": 500000.0,
        },
        "pad": {
            "d_model": D_MODEL,
            "d_ff": D_FF,
            "vocab": VOCAB,
            "seq": SEQ_LEN,
        },
        "tensors": meta,
        "layer_scales": layer_scales,
        "s_unemb": s_unemb,
        "tokens": list(range(SEQ_LEN)),
        "real_len": SEQ_LEN,
        "ref_argmax": 0,
        "fp8_grid": "ocp448",
    }
    hbytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    zkll_path = os.path.join(out_dir, "nano8m.zkll")
    with open(zkll_path, "wb") as f:
        f.write(b"ZKLL3C\0\0")
        f.write(struct.pack("<II", 1, len(hbytes)))
        f.write(hbytes)
        f.write(blob)

    if tokenizer_path and os.path.isfile(tokenizer_path):
        tok_sha = sha256_file(tokenizer_path)
    else:
        tok_sha = hashlib.sha256(f"nano8m-vocab-{VOCAB}-seed-{seed}".encode()).hexdigest()
    chat_sha = hashlib.sha256(b"llama-nano-8m-raw-pretrain-no-chat-template").hexdigest()

    manifest_text = "\n".join([
        "# Llama Nano 8M manifest for 0xF9/0xB9 GPU training verification",
        "fp8_grid=ocp448",
        "rope_grid=fp8",
        f"tokenizer_sha256={tok_sha}",
        f"chat_template_sha256={chat_sha}",
        f"date_string={date_string}",
        "rope_theta=500000.0",
        "rope_factor=32.0",
        "rope_low_freq_factor=1.0",
        "rope_high_freq_factor=4.0",
        "rope_original_max_position=8192",
    ]) + "\n"
    man_path = os.path.join(out_dir, "nano8m.manifest")
    with open(man_path, "w", encoding="utf-8") as f:
        f.write(manifest_text)

    return zkll_path, man_path


def verify_export(zkll_path, man_path):
    """Validate ZKLL3C header, tensor offsets, and manifest keys."""
    raw = open(zkll_path, "rb").read()
    assert raw[:8] == b"ZKLL3C\0\0", "bad ZKLL3C magic"
    ver, hlen = struct.unpack("<II", raw[8:16])
    assert ver == 1 and 16 + hlen <= len(raw), f"bad header ver={ver} hlen={hlen}"
    hdr = json.loads(raw[16 : 16 + hlen].decode("utf-8"))
    data = raw[16 + hlen :]
    offs = {t["name"]: t["offset"] for t in hdr["tensors"]}

    # Verify every tensor read by tv_f8_m2_prove.rs (plus w_unemb for ZKLL3C schema compatibility;
    # tv_f8_m2_prove rebuilds the tied unembedding master directly from tok_emb).
    assert "tok_emb" in offs and offs["tok_emb"] + 2 * VOCAB * D_MODEL <= len(data)
    assert "w_unemb" in offs and offs["w_unemb"] + D_MODEL * VOCAB <= len(data)
    assert len(hdr["layer_scales"]) == N_LAYERS
    for l in range(N_LAYERS):
        for h in range(N_Q_HEADS):
            assert offs[f"h{l}.wq.{h}"] + D_MODEL * HEAD_DIM <= len(data)
            assert offs[f"h{l}.wo.{h}"] + HEAD_DIM * D_MODEL <= len(data)
        for g in range(N_KV_HEADS):
            assert offs[f"h{l}.wk.{g}"] + D_MODEL * HEAD_DIM <= len(data)
            assert offs[f"h{l}.wv.{g}"] + D_MODEL * HEAD_DIM <= len(data)
        for k in ("w_gate", "w_up", "w_down"):
            assert offs[f"h{l}.{k}"] + D_MODEL * D_FF <= len(data)
        for k in ("wq", "wk", "wv", "wo", "gate", "up", "down"):
            s = hdr["layer_scales"][l][k]
            assert -9 <= s <= 126, f"scale out of declared range: {s}"

    # Verify manifest keys required by InProcManifest::from_manifest_str.
    kv = {}
    for ln in open(man_path, encoding="utf-8"):
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        k, v = ln.split("=", 1)
        kv[k.strip()] = v.strip()
    assert kv["fp8_grid"] == "ocp448"
    assert kv["rope_grid"] == "fp8"
    for k in (
        "tokenizer_sha256",
        "chat_template_sha256",
        "date_string",
        "rope_theta",
        "rope_factor",
        "rope_low_freq_factor",
        "rope_high_freq_factor",
        "rope_original_max_position",
    ):
        assert k in kv and kv[k], f"missing manifest key {k}"
    assert len(kv["tokenizer_sha256"]) == 64 and len(kv["chat_template_sha256"]) == 64
    return len(raw), len(hdr["tensors"])


def main():
    ap = argparse.ArgumentParser(description="Export deterministic Llama Nano 8M ZKLL3C + manifest.")
    ap.add_argument("--out-dir", required=True, help="Output directory for nano8m.zkll and nano8m.manifest")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42)")
    ap.add_argument("--date-string", default="2026-12-03", help="Manifest date_string")
    ap.add_argument("--tokenizer", default=None, help="Optional tokenizer.model path for tokenizer_sha256")
    ap.add_argument("--verify", action="store_true", help="Run round-trip schema validation after export")
    args = ap.parse_args()

    zkll_path, man_path = export_nano8m(
        args.out_dir, seed=args.seed, date_string=args.date_string, tokenizer_path=args.tokenizer
    )
    z_sha = sha256_file(zkll_path)
    m_sha = sha256_file(man_path)
    print(f"SETUP_MODEL OK zkll={zkll_path} sha256={z_sha}")
    print(f"SETUP_MODEL OK manifest={man_path} sha256={m_sha}")
    if args.verify:
        nbytes, ntensors = verify_export(zkll_path, man_path)
        print(f"SETUP_MODEL VERIFY PASS bytes={nbytes} tensors={ntensors} fp8_grid=ocp448 rope_grid=fp8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
