"""X3 data tooling: offline synthetic stream and TinyStories 4M/100K slicer.

Author: Deepak Buddha
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class SyntheticTokenDataset:
    """Offline deterministic structured token stream for Mac smoke tests."""

    def __init__(
        self,
        vocab_size: int,
        ctx_len: int,
        batch_size: int,
        num_train_steps: int = 32,
        num_val_steps: int = 4,
        seed: int = 1337,
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.ctx_len = int(ctx_len)
        self.batch_size = int(batch_size)
        self.tokens_per_step = self.batch_size * self.ctx_len
        self.num_train_steps = int(num_train_steps)
        self.num_val_steps = int(num_val_steps)
        self.seed = int(seed)

        n_train = self.num_train_steps * self.tokens_per_step + 1
        n_val = self.num_val_steps * self.tokens_per_step + 1
        self.train_tokens = self._generate_stream(n_train, seed=self.seed)
        self.val_tokens = self._generate_stream(n_val, seed=self.seed + 9973)
        self.data_sha256 = sha256_bytes(
            self.train_tokens.tobytes() + self.val_tokens.tobytes()
        )
        self.source_name = f"synthetic_seed{self.seed}"

    def _generate_stream(self, length: int, seed: int) -> np.ndarray:
        """Build a learnable motif + Markov token stream with distinct steps."""
        rng = np.random.default_rng(seed)
        v = self.vocab_size
        # Fixed transition table gives learnable structure across batches.
        next_primary = (np.arange(v) * 17 + 13) % v
        next_alt = (np.arange(v) * 31 + 7) % v
        motifs = rng.integers(0, v, size=(16, 8), dtype=np.int64)

        out = np.empty(length, dtype=np.uint16)
        cur = int(rng.integers(0, v))
        i = 0
        while i < length:
            draw = float(rng.random())
            if draw < 0.25 and i + 8 <= length:
                m_idx = int(rng.integers(0, len(motifs)))
                out[i : i + 8] = motifs[m_idx].astype(np.uint16)
                cur = int(motifs[m_idx, -1])
                i += 8
            else:
                if draw < 0.70:
                    cur = int(next_primary[cur])
                elif draw < 0.90:
                    cur = int(next_alt[cur])
                else:
                    cur = int(rng.integers(0, v))
                out[i] = np.uint16(cur)
                i += 1
        return out

    def _slice_batch(
        self, arr: np.ndarray, step_idx: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n_steps = (len(arr) - 1) // self.tokens_per_step
        slot = step_idx % max(1, n_steps)
        start = slot * self.tokens_per_step
        end = start + self.tokens_per_step
        x_np = arr[start:end].astype(np.int64).reshape(
            self.batch_size, self.ctx_len
        )
        y_np = arr[start + 1 : end + 1].astype(np.int64).reshape(
            self.batch_size, self.ctx_len
        )
        x = torch.from_numpy(x_np).to(device=device, dtype=torch.long)
        y = torch.from_numpy(y_np).to(device=device, dtype=torch.long)
        mask = torch.ones_like(y, dtype=torch.float32)
        return x, y, mask

    def get_train_batch(
        self, step_idx: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._slice_batch(self.train_tokens, step_idx, device)

    def get_val_batch(
        self, batch_idx: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._slice_batch(self.val_tokens, batch_idx, device)


class BinTokenDataset:
    """Reader for registered uint16 train.bin / val.bin TinyStories shards."""

    def __init__(
        self,
        data_dir: str,
        ctx_len: int,
        batch_size: int,
    ) -> None:
        root = Path(data_dir)
        train_path = root / "train.bin"
        val_path = root / "val.bin"
        reg_path = root / "registry.json"
        if not train_path.exists() or not val_path.exists():
            raise FileNotFoundError(
                f"Missing train.bin or val.bin in {root}. "
                "Run: python3 k1/data.py --prepare-tinystories --out-dir ..."
            )
        self.train_tokens = np.fromfile(train_path, dtype=np.uint16)
        self.val_tokens = np.fromfile(val_path, dtype=np.uint16)
        self.ctx_len = int(ctx_len)
        self.batch_size = int(batch_size)
        self.tokens_per_step = self.batch_size * self.ctx_len
        self.num_train_steps = (len(self.train_tokens) - 1) // (
            self.tokens_per_step
        )
        self.num_val_steps = (len(self.val_tokens) - 1) // self.tokens_per_step
        self.source_name = str(root)
        if reg_path.exists():
            reg = json.loads(reg_path.read_text(encoding="utf-8"))
            self.data_sha256 = str(reg.get("train_bin_sha256", ""))
        else:
            self.data_sha256 = sha256_file(train_path)

    def _slice_batch(
        self, arr: np.ndarray, step_idx: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n_steps = (len(arr) - 1) // self.tokens_per_step
        slot = step_idx % max(1, n_steps)
        start = slot * self.tokens_per_step
        end = start + self.tokens_per_step
        x_np = arr[start:end].astype(np.int64).reshape(
            self.batch_size, self.ctx_len
        )
        y_np = arr[start + 1 : end + 1].astype(np.int64).reshape(
            self.batch_size, self.ctx_len
        )
        x = torch.from_numpy(x_np).to(device=device, dtype=torch.long)
        y = torch.from_numpy(y_np).to(device=device, dtype=torch.long)
        mask = torch.ones_like(y, dtype=torch.float32)
        return x, y, mask

    def get_train_batch(
        self, step_idx: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._slice_batch(self.train_tokens, step_idx, device)

    def get_val_batch(
        self, batch_idx: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._slice_batch(self.val_tokens, batch_idx, device)


def _compute_slot_registry(
    tokens: np.ndarray, tokens_per_step: int
) -> Tuple[List[Dict[str, object]], str]:
    """Compute per-step SHA-256 slot digests and chained slot root."""
    n_steps = (len(tokens) - 1) // tokens_per_step
    slots: List[Dict[str, object]] = []
    chain = hashlib.sha256()
    for step in range(n_steps):
        start = step * tokens_per_step
        end = start + tokens_per_step
        payload = (
            tokens[start:end].tobytes() + tokens[start + 1 : end + 1].tobytes()
        )
        digest = sha256_bytes(payload)
        slots.append({"step": step, "start_tok": start, "sha256": digest})
        chain.update(bytes.fromhex(digest))
    return slots, chain.hexdigest()


def prepare_tinystories(
    out_dir: Path,
    vocab_size: int = 4096,
    train_tokens: int = 4_000_000,
    val_tokens: int = 100_000,
    tokens_per_step: int = 8192,
    tokenizer_train_stories: int = 50_000,
) -> Dict[str, object]:
    """Download TinyStories, train 4096-vocab SPM, slice shards, write hashes."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Missing 'datasets'. Install on GPU box: pip install datasets"
        ) from exc
    try:
        import sentencepiece as spm
    except ImportError as exc:
        raise RuntimeError(
            "Missing 'sentencepiece'. Install: pip install sentencepiece"
        ) from exc

    out_dir.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("roneneldan/TinyStories")
    train_split = ds["train"]
    val_split = ds["validation"]

    model_prefix = str(out_dir / "tokenizer")
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".txt", encoding="utf-8", delete=True
    ) as tmp:
        limit = min(tokenizer_train_stories, len(train_split))
        for i in range(limit):
            text = train_split[i]["text"].strip()
            if text:
                tmp.write(text.replace("\n", " ") + "\n")
        tmp.flush()
        spm.SentencePieceTrainer.train(
            input=tmp.name,
            model_prefix=model_prefix,
            vocab_size=vocab_size,
            model_type="bpe",
            byte_fallback=True,
            split_digits=True,
            normalization_rule_name="identity",
            unk_id=0,
            bos_id=1,
            eos_id=2,
            pad_id=3,
            input_sentence_size=limit,
            shuffle_input_sentence=False,
        )

    sp = spm.SentencePieceProcessor(model_file=f"{model_prefix}.model")
    eos_id = sp.eos_id()

    def encode_prefix(split, target_len: int) -> Tuple[np.ndarray, int]:
        buf: List[int] = []
        used_stories = 0
        for row in split:
            ids = sp.encode(row["text"], out_type=int)
            buf.extend(ids)
            buf.append(eos_id)
            used_stories += 1
            if len(buf) >= target_len:
                break
        if len(buf) < target_len:
            raise RuntimeError(
                f"Split exhausted at {len(buf)} < {target_len} tokens"
            )
        return np.asarray(buf[:target_len], dtype=np.uint16), used_stories

    train_arr, train_stories = encode_prefix(train_split, train_tokens + 1)
    val_arr, val_stories = encode_prefix(val_split, val_tokens + 1)

    train_bin = out_dir / "train.bin"
    val_bin = out_dir / "val.bin"
    train_arr.tofile(train_bin)
    val_arr.tofile(val_bin)

    slots, slot_chain_root = _compute_slot_registry(train_arr, tokens_per_step)
    tok_model = Path(f"{model_prefix}.model")
    tok_vocab = Path(f"{model_prefix}.vocab")

    registry: Dict[str, object] = {
        "author": "Deepak Buddha",
        "dataset": "roneneldan/TinyStories",
        "license": "CDLA-Sharing-1.0",
        "vocab_size": vocab_size,
        "tokenizer_train_stories": tokenizer_train_stories,
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "train_stories_used": train_stories,
        "val_stories_used": val_stories,
        "tokens_per_step": tokens_per_step,
        "num_train_steps": len(slots),
        "tokenizer_model_sha256": sha256_file(tok_model),
        "tokenizer_vocab_sha256": sha256_file(tok_vocab),
        "train_bin_sha256": sha256_file(train_bin),
        "val_bin_sha256": sha256_file(val_bin),
        "slot_chain_root_sha256": slot_chain_root,
        "slots": slots,
    }
    reg_path = out_dir / "registry.json"
    reg_path.write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")
    return registry


def prepare_fineweb_edu_stress(
    out_dir: Path,
    tokenizer_model: Path,
    train_tokens: int = 4_000_000,
    val_tokens: int = 100_000,
    tokens_per_step: int = 8192,
) -> Dict[str, object]:
    """D27 stress dataset: encode FineWeb-Edu slice with the 4096 SPM."""
    try:
        import sentencepiece as spm  # type: ignore
        from datasets import load_dataset  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Install 'datasets' and 'sentencepiece' for FineWeb-Edu prep."
        ) from exc

    if not tokenizer_model.exists():
        raise FileNotFoundError(
            f"Tokenizer not found: {tokenizer_model} (run TinyStories prep first)"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    sp = spm.SentencePieceProcessor()
    sp.load(str(tokenizer_model))
    eos_id = sp.eos_id()

    ds = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        name="sample-10BT",
        split="train",
        streaming=True,
    )
    need = train_tokens + val_tokens + 2
    buf: List[int] = []
    docs_used = 0
    for row in ds:
        buf.extend(sp.encode(row["text"], out_type=int))
        buf.append(eos_id)
        docs_used += 1
        if len(buf) >= need:
            break
    if len(buf) < need:
        raise RuntimeError(f"FineWeb-Edu stream ended at {len(buf)} < {need}")

    train_arr = np.asarray(buf[: train_tokens + 1], dtype=np.uint16)
    val_arr = np.asarray(
        buf[train_tokens + 1 : train_tokens + 1 + val_tokens + 1],
        dtype=np.uint16,
    )
    train_bin = out_dir / "train.bin"
    val_bin = out_dir / "val.bin"
    train_arr.tofile(train_bin)
    val_arr.tofile(val_bin)

    slots, slot_chain_root = _compute_slot_registry(train_arr, tokens_per_step)
    registry: Dict[str, object] = {
        "author": "Deepak Buddha",
        "dataset": "HuggingFaceFW/fineweb-edu (sample-10BT, D27 K1 stress arm)",
        "vocab_size": int(sp.get_piece_size()),
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "docs_used": docs_used,
        "tokens_per_step": tokens_per_step,
        "num_train_steps": len(slots),
        "tokenizer_model_sha256": sha256_file(tokenizer_model),
        "train_bin_sha256": sha256_file(train_bin),
        "val_bin_sha256": sha256_file(val_bin),
        "slot_chain_root_sha256": slot_chain_root,
        "slots": slots,
    }
    reg_path = out_dir / "registry.json"
    reg_path.write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")
    return registry


def main() -> None:
    parser = argparse.ArgumentParser(
        description="X3 data tooling for K1 TinyStories and FineWeb-Edu prep."
    )
    parser.add_argument(
        "--prepare-tinystories",
        action="store_true",
        help="Download TinyStories, train 4096 SPM, write shards and hashes.",
    )
    parser.add_argument(
        "--prepare-fineweb-edu",
        action="store_true",
        help="D27 stress arm: encode 4M FineWeb-Edu tokens with existing SPM.",
    )
    parser.add_argument(
        "--tokenizer-model",
        type=str,
        default="k1/data_tinystories/tokenizer.model",
        help="SentencePiece model path for --prepare-fineweb-edu.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="k1/data_tinystories",
        help="Output directory for tokenizer, shards, and registry.json.",
    )
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--train-tokens", type=int, default=4_000_000)
    parser.add_argument("--val-tokens", type=int, default=100_000)
    parser.add_argument("--tokens-per-step", type=int, default=8192)
    args = parser.parse_args()

    if args.prepare_tinystories:
        reg = prepare_tinystories(
            out_dir=Path(args.out_dir),
            vocab_size=args.vocab_size,
            train_tokens=args.train_tokens,
            val_tokens=args.val_tokens,
            tokens_per_step=args.tokens_per_step,
        )
        print(
            f"Prepared TinyStories in {args.out_dir}: "
            f"{reg['num_train_steps']} steps, "
            f"slot_root={str(reg['slot_chain_root_sha256'])[:16]}"
        )
        return

    if args.prepare_fineweb_edu:
        out = Path(args.out_dir)
        if args.out_dir == "k1/data_tinystories":
            out = Path("k1/data_fineweb_edu")
        reg = prepare_fineweb_edu_stress(
            out_dir=out,
            tokenizer_model=Path(args.tokenizer_model),
            train_tokens=args.train_tokens,
            val_tokens=args.val_tokens,
            tokens_per_step=args.tokens_per_step,
        )
        print(
            f"Prepared FineWeb-Edu stress slice in {out}: "
            f"{reg['num_train_steps']} steps, "
            f"slot_root={str(reg['slot_chain_root_sha256'])[:16]}"
        )
        return

    parser.print_help()


if __name__ == "__main__":
    main()
