#!/usr/bin/env python3
"""Deterministic dataset preparation wrapper for Llama Nano 8M experiments.

Author: Deepak Buddha.

Produces packed little-endian u16 token shards (`train.bin`, `val.bin`), a
4,096-vocab SentencePiece tokenizer (for real datasets), and `registry.json`
containing SHA-256 digests of every batch slot.

Modes:
  --dataset tinystories  Download TinyStories via HuggingFace `datasets` and
                         build registered 4M train / 100K val shards.
  --dataset fineweb      Download FineWeb-Edu slice and build registered shards.
  --dataset synthetic    Offline deterministic synthetic u16 shards (for fast
                         CI/smoke checks without network downloads).

Usage:
  python3 experimental_setup/setup_data.py --dataset tinystories --out-dir ./artifacts/data
  python3 experimental_setup/setup_data.py --dataset synthetic --out-dir ./artifacts/data_smoke --smoke
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASELINE_DATA = os.path.join(HERE, "baseline", "k1", "data.py")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_synthetic(out_dir, vocab_size, train_tokens, val_tokens, tokens_per_step, seed):
    """Write deterministic offline u16 token shards + per-slot registry.json."""
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    tr = rng.integers(0, vocab_size, size=train_tokens, dtype=np.uint16)
    va = rng.integers(0, vocab_size, size=val_tokens, dtype=np.uint16)
    tr_path = os.path.join(out_dir, "train.bin")
    va_path = os.path.join(out_dir, "val.bin")
    tr.astype("<u2").tofile(tr_path)
    va.astype("<u2").tofile(va_path)
    n_slots = train_tokens // tokens_per_step
    slots = []
    chain = hashlib.sha256(b"fasr_training/synthetic_slot_root/v1").digest()
    for i in range(n_slots):
        sl = tr[i * tokens_per_step : (i + 1) * tokens_per_step].astype("<u2").tobytes()
        d = hashlib.sha256(sl).hexdigest()
        slots.append({"slot": i, "sha256": d})
        chain = hashlib.sha256(chain + bytes.fromhex(d)).digest()
    reg = {
        "dataset": "synthetic",
        "seed": seed,
        "vocab_size": vocab_size,
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "tokens_per_step": tokens_per_step,
        "n_slots": n_slots,
        "slot_root_sha256": chain.hex(),
        "train_bin_sha256": sha256_file(tr_path),
        "val_bin_sha256": sha256_file(va_path),
        "slots": slots,
    }
    reg_path = os.path.join(out_dir, "registry.json")
    with open(reg_path, "w", encoding="utf-8") as f:
        json.dump(reg, f, indent=2)
        f.write("\n")
    print(f"SETUP_DATA OK dataset=synthetic train={tr_path} sha256={reg['train_bin_sha256']}")
    return 0


def main():
    ap = argparse.ArgumentParser(description="Prepare registered training datasets for Llama Nano 8M.")
    ap.add_argument("--dataset", choices=("tinystories", "fineweb", "synthetic"), default="tinystories")
    ap.add_argument("--out-dir", required=True, help="Output directory for train.bin, val.bin, registry.json")
    ap.add_argument("--vocab-size", type=int, default=4096)
    ap.add_argument("--train-tokens", type=int, default=4000000)
    ap.add_argument("--val-tokens", type=int, default=100000)
    ap.add_argument("--tokens-per-step", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true", help="Tiny 32,768-token shard for fast offline verification")
    args = ap.parse_args()

    train_toks = 32768 if args.smoke else args.train_tokens
    val_toks = 4096 if args.smoke else args.val_tokens

    if args.dataset == "synthetic":
        return build_synthetic(args.out_dir, args.vocab_size, train_toks, val_toks, args.tokens_per_step, args.seed)

    flag = "--prepare-tinystories" if args.dataset == "tinystories" else "--prepare-fineweb"
    cmd = [
        sys.executable,
        BASELINE_DATA,
        flag,
        "--out-dir",
        args.out_dir,
        "--vocab-size",
        str(args.vocab_size),
        "--train-tokens",
        str(train_toks),
        "--val-tokens",
        str(val_toks),
        "--tokens-per-step",
        str(args.tokens_per_step),
    ]
    print("RUN:", " ".join(cmd))
    r = subprocess.run(cmd)
    if r.returncode != 0:
        return r.returncode
    tr_path = os.path.join(args.out_dir, "train.bin")
    if os.path.isfile(tr_path):
        print(f"SETUP_DATA OK dataset={args.dataset} train={tr_path} sha256={sha256_file(tr_path)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
