"""Public WikiText membership and deterministic two-batch octal preprocessing.

This module does not implement a ZK tokenizer. An independent verifier hashes
the complete public compressed shard and repeats its public preprocessing.
Only eight octal symbols, not the complete published excerpt, enter training.
No JAX, training, network access, or proof construction occurs in this module.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence, Tuple, Union


PUBLIC_FIXTURE_DIR = Path(__file__).resolve().parents[3] / "prover/tests/fixtures/marin_fp8_cpu/legacy_public_deepseek"
PUBLIC_DATA_DIR = PUBLIC_FIXTURE_DIR / "data"
PROFILE_ID = "deepseek-v3-inspired-ozaki-cpu-v1"
SOURCE_REPOSITORY = "dlwh/wikitext_2_detokenized"
SOURCE_REVISION = "87a6c77d244175cbc883de2afae02f7d894e0ac5"
SOURCE_SHARD = "data/train/train.jsonl.zst"
SOURCE_URL = (
    "https://huggingface.co/datasets/" + SOURCE_REPOSITORY + "/resolve/"
    + SOURCE_REVISION + "/" + SOURCE_SHARD
)
SOURCE_SHA256 = "125822821c01eab076d83f2960ea29e08435564a84a9b73feb18129af617e609"
SOURCE_BYTES = 3382941
DECOMPRESSED_SHA256 = "e50954c8979850153c4d27d91a5f4b4de3aa030af6980e20e67988308f115fa3"
DECOMPRESSED_BYTES = 10938981
EXCERPT_SHA256 = "0c5cab47385202aeb1f816f66f64f0204d95fb4d01e97528c74e02e7dacb3eb0"
EXCERPT_BYTES = 1775
PREPROCESSING_ID = "utf8-octal3-fixed-prefix-v1"
SCHEDULE_ID = "fixed-prefix-two-batches-v1"
BATCH_LENGTH = 4
BATCH_COUNT = 2
LOSS_MASK = (1, 1, 1, 0)

# Zero-based JSONL indices, offsets, and exact raw/text hashes independently
# extracted after checking the pinned compressed shard. Text bytes include the
# original leading spaces and trailing LF; the JSONL line hashes include LF.
_FROZEN_ROWS = (
    (1, 43, 752, "280345ae918c903e78b62753517d1e3791fbf8412fc380587ab725564f80906e",
     700, "03138940863c71d3ba7bce1c51fd1ff0cedaf9365d8df10d07298aa5e321bb03"),
    (2, 795, 526, "fc76ba7a87597fc5f7d357be78261a9fd8f2e071f6b5c6ee59d727477eb74431",
     512, "02c0916cc5fd8494228125cc10593c9856f9256694d35c34c80e6e4c8a51d66d"),
    (3, 1321, 575, "974cd24358408a828c3a980abb50c7956b20c9a854ccb28cedb149933168c68d",
     561, "a146c787abd1118b0d2c2ce95bf8a5140910cfe2e152bf0048a4c9540355a87c"),
)


class DatasetError(ValueError):
    """The public source, preprocessing, or deterministic loader disagrees."""


def _canonical(value: Any) -> bytes:
    # Registration owns the one canonical JSON/Merkle implementation. Import
    # lazily so its independent verifier may import this module without a cycle.
    from .registration import canonical_bytes
    return canonical_bytes(value)


def _merkle(domain: str, leaves: Sequence[Any]) -> str:
    from .registration import merkle_root
    return merkle_root(domain, leaves)


def _sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _strict_json(value: Union[str, bytes]) -> Any:
    def pairs(items):
        result = {}
        for key, item in items:
            if key in result:
                raise DatasetError("duplicate JSON key: " + key)
            result[key] = item
        return result

    def noninteger(_value):
        raise DatasetError("noninteger JSON number")

    try:
        return json.loads(value, object_pairs_hook=pairs, parse_float=noninteger,
                          parse_constant=noninteger)
    except (UnicodeError, json.JSONDecodeError) as error:
        raise DatasetError("invalid UTF-8 JSON") from error


def octal_encode(value: bytes) -> Tuple[int, ...]:
    """Encode every byte as three canonical octal digits; no special symbols."""
    if type(value) is not bytes:
        raise DatasetError("octal input must be bytes")
    return tuple(digit for byte in value
                 for digit in (byte >> 6, (byte >> 3) & 7, byte & 7))


def octal_decode(tokens: Sequence[int]) -> bytes:
    """Inverse of octal_encode; reject noncanonical triples and partial bytes."""
    if len(tokens) % 3:
        raise DatasetError("partial octal byte")
    if any(type(token) is not int or not 0 <= token < 8 for token in tokens):
        raise DatasetError("octal token outside vocabulary")
    if any(tokens[index] > 3 for index in range(0, len(tokens), 3)):
        raise DatasetError("noncanonical octal byte")
    return bytes((tokens[index] << 6) | (tokens[index + 1] << 3) | tokens[index + 2]
                 for index in range(0, len(tokens), 3))


def _record_metadata(selected_index: int, row: Tuple[Any, ...]) -> Dict[str, Any]:
    index, offset, length, line_sha, text_length, text_sha = row
    return {
        "source_repository": SOURCE_REPOSITORY,
        "source_revision": SOURCE_REVISION,
        "source_split": "train",
        "source_shard_sha256": SOURCE_SHA256,
        "row_index": index,
        "selected_index": selected_index,
        "jsonl_byte_offset": offset,
        "jsonl_byte_length": length,
        "jsonl_sha256": line_sha,
        "text_utf8_bytes": text_length,
        "text_sha256": text_sha,
        "preprocessing_id": PREPROCESSING_ID,
    }


def _manifest_for(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    excerpt = b"\n".join(bytes.fromhex(record["utf8_hex"]) for record in records)
    tokens = octal_encode(excerpt)
    return {
        "schema": "deepseek-public-dataset-v1",
        "profile_id": PROFILE_ID,
        "source": {
            "repository": SOURCE_REPOSITORY, "revision": SOURCE_REVISION,
            "config": "default", "split": "train", "shard": SOURCE_SHARD,
            "url": SOURCE_URL, "bytes": SOURCE_BYTES, "sha256": SOURCE_SHA256,
            "decompressed_bytes": DECOMPRESSED_BYTES,
            "decompressed_sha256": DECOMPRESSED_SHA256,
        },
        "selection": {
            "id": "first-three-nonempty-nonheading-v1", "count": 3,
            "row_index_origin": 0,
            "empty_rule": "text.strip() is empty",
            "heading_rule": "re.fullmatch(r'=+[^\\n]*=+', text.strip()) is not None",
            "record_bytes": "UTF-8 of exact JSON text string; no trim or normalization",
        },
        "records": list(records),
        "excerpt": {
            "file": "excerpt.txt", "join": "literal LF between exact record UTF-8 bytes",
            "bytes": len(excerpt), "sha256": _sha(excerpt),
        },
        "tokenizer": {
            "id": "utf8-octal3-v1", "vocab_size": 8, "digits_per_byte": 3,
            "rule": "b -> [b >> 6, (b >> 3) & 7, b & 7]",
            "normalization": "none", "special_tokens": False,
            "token_count": len(tokens), "tokens_u8_sha256": _sha(bytes(tokens)),
        },
        "schedule": {
            "id": SCHEDULE_ID, "batch_size": 1, "sequence_length": BATCH_LENGTH,
            "batch_count": BATCH_COUNT, "token_offsets": [0, 4],
            "loss_mask": list(LOSS_MASK), "labels": "tokens[1:] + [0]",
            "shuffle": False, "padding": "none; require at least 8 tokens",
            "consumed_octal_symbols": 8, "supervised_positions": 6,
        },
        "dataset_root": _merkle("dataset-records-v1", records),
    }


def _validate_frozen_artifacts(manifest: Any, excerpt: bytes) -> Dict[str, Any]:
    if type(manifest) is not dict or type(excerpt) is not bytes:
        raise DatasetError("manifest must be an object and excerpt must be bytes")
    records = manifest.get("records")
    if type(records) is not list or len(records) != len(_FROZEN_ROWS):
        raise DatasetError("expected exactly three frozen source records")
    for selected, (record, row) in enumerate(zip(records, _FROZEN_ROWS)):
        if type(record) is not dict or set(record) != {"record_metadata", "utf8_hex"}:
            raise DatasetError("invalid source record schema")
        if _canonical(record["record_metadata"]) != _canonical(_record_metadata(selected, row)):
            raise DatasetError("source record metadata disagrees with frozen membership")
        encoded = record["utf8_hex"]
        if type(encoded) is not str or re.fullmatch(r"[0-9a-f]*", encoded) is None:
            raise DatasetError("record UTF-8 hex must be lowercase canonical hex")
        try:
            raw = bytes.fromhex(encoded)
            raw.decode("utf-8", errors="strict")
        except (ValueError, UnicodeError) as error:
            raise DatasetError("invalid record UTF-8") from error
        if len(raw) != row[4] or _sha(raw) != row[5]:
            raise DatasetError("source record bytes disagree with frozen membership")
    joined = b"\n".join(bytes.fromhex(record["utf8_hex"]) for record in records)
    if excerpt != joined or len(excerpt) != EXCERPT_BYTES or _sha(excerpt) != EXCERPT_SHA256:
        raise DatasetError("excerpt differs from the exact LF-joined frozen source records")
    expected = _manifest_for(records)
    if _canonical(manifest) != _canonical(expected):
        raise DatasetError("manifest/preprocessing/schedule differs from frozen profile")
    return expected


def _read_source(value: Union[bytes, str, os.PathLike]) -> bytes:
    if type(value) is bytes:
        raw = value
    else:
        path = Path(value)
        if path.stat().st_size != SOURCE_BYTES:
            raise DatasetError("source shard size differs from the pinned shard")
        raw = path.read_bytes()
    if len(raw) != SOURCE_BYTES or _sha(raw) != SOURCE_SHA256:
        raise DatasetError("source shard SHA-256 differs from the pinned shard")
    return raw


def _extract_source_records(source: bytes) -> Sequence[Dict[str, Any]]:
    # The compressed SHA is checked before invoking a decoder. The expected
    # expansion is 10.94 MB and is checked again by exact length and SHA below.
    _read_source(source)
    decoder = shutil.which("zstd")
    if decoder is None:
        raise DatasetError("source membership requires the existing zstd executable")
    process = subprocess.Popen([decoder, "-dcq"], stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        # The source fits comfortably into a pipe only when writing and reading
        # concurrently. communicate handles both streams without pipe deadlock.
        raw, error = process.communicate(source, timeout=30)
    except BaseException:
        process.kill()
        process.wait()
        raise
    if process.returncode != 0:
        raise DatasetError("zstd rejected the pinned source: " + error.decode("utf-8", "replace")[:200])
    if len(raw) != DECOMPRESSED_BYTES or _sha(raw) != DECOMPRESSED_SHA256:
        raise DatasetError("decompressed source differs from pinned bytes")
    records = []
    offset = 0
    for index, line in enumerate(raw.splitlines(keepends=True)):
        value = _strict_json(line)
        if type(value) is not dict or set(value) != {"text"} or type(value["text"]) is not str:
            raise DatasetError("unexpected source JSONL record")
        text = value["text"]
        stripped = text.strip()
        if stripped and re.fullmatch(r"=+[^\n]*=+", stripped) is None:
            encoded = text.encode("utf-8")
            row = (index, offset, len(line), _sha(line), len(encoded), _sha(encoded))
            records.append({"record_metadata": _record_metadata(len(records), row),
                            "utf8_hex": encoded.hex()})
            if len(records) == 3:
                return records
        offset += len(line)
    raise DatasetError("source has fewer than three eligible records")


@dataclass(frozen=True)
class PublicDataset:
    _manifest_json: bytes = field(repr=False)
    excerpt_bytes: bytes = field(repr=False)
    tokens: Tuple[int, ...] = field(repr=False)
    dataset_root: str
    _source_bytes: Optional[bytes] = field(default=None, repr=False, compare=False)

    @property
    def source_membership(self) -> bool:
        """Whether source bytes are retained; verifiers must call verify_dataset."""
        return self._source_bytes is not None

    @property
    def manifest(self) -> Dict[str, Any]:
        return _strict_json(self._manifest_json)

    def to_payload(self) -> Dict[str, Any]:
        payload = self.manifest
        payload["source_membership"] = self.source_membership
        return payload


def validate_public_dataset(manifest: Any, excerpt_bytes: bytes, *,
                            source_shard: Optional[Union[bytes, str, os.PathLike]] = None,
                            source_membership: bool = True) -> PublicDataset:
    """Recompute public artifacts, and by default external source membership."""
    if type(source_membership) is not bool:
        raise DatasetError("source_membership mode must be boolean")
    expected = _validate_frozen_artifacts(manifest, excerpt_bytes)
    source = None
    if source_membership:
        if source_shard is None:
            raise DatasetError("independent source membership requires the pinned source shard")
        source = _read_source(source_shard)
        if _canonical(_extract_source_records(source)) != _canonical(expected["records"]):
            raise DatasetError("source selection/membership differs from frozen records")
    elif source_shard is not None:
        raise DatasetError("offline mode must not supply an unchecked source shard")
    return PublicDataset(_canonical(expected), excerpt_bytes, octal_encode(excerpt_bytes),
                         expected["dataset_root"], source)


def load_public_dataset(data_dir: Optional[Union[str, os.PathLike]] = None, *,
                        source_shard: Optional[Union[bytes, str, os.PathLike]] = None,
                        source_membership: bool = True) -> PublicDataset:
    directory = PUBLIC_DATA_DIR if data_dir is None else Path(data_dir)
    manifest = _strict_json((directory / "manifest.json").read_bytes())
    return validate_public_dataset(manifest, (directory / "excerpt.txt").read_bytes(),
                                   source_shard=source_shard,
                                   source_membership=source_membership)


def verify_dataset(dataset: PublicDataset, *, require_source_membership: bool = True) -> PublicDataset:
    """Independent verifier entry: do not trust a caller-supplied acceptance flag."""
    if type(dataset) is not PublicDataset:
        raise DatasetError("expected a PublicDataset")
    verified = validate_public_dataset(
        dataset.manifest, dataset.excerpt_bytes,
        source_shard=dataset._source_bytes if require_source_membership else None,
        source_membership=require_source_membership,
    )
    if (type(dataset.tokens) is not tuple
            or any(type(token) is not int for token in dataset.tokens)
            or dataset.tokens != verified.tokens
            or dataset.dataset_root != verified.dataset_root):
        raise DatasetError("cached token stream or dataset root differs from preprocessing")
    return verified


def _cursor_payload(dataset_root: str, next_batch: int) -> Dict[str, Any]:
    return {
        "schema": "deepseek-loader-cursor-v1", "dataset_root": dataset_root,
        "schedule": SCHEDULE_ID, "next_batch": next_batch,
        "token_offset": next_batch * BATCH_LENGTH, "epoch": 0,
        "exhausted": next_batch == BATCH_COUNT,
    }


def initial_cursor(dataset: PublicDataset) -> Dict[str, Any]:
    verify_dataset(dataset, require_source_membership=False)
    return _cursor_payload(dataset.dataset_root, 0)


def validate_loader_payload(dataset: PublicDataset, payload: Any,
                            expected_next_batch: Optional[int] = None) -> Dict[str, Any]:
    verify_dataset(dataset, require_source_membership=False)
    if type(payload) is not dict or type(payload.get("next_batch")) is not int:
        raise DatasetError("invalid loader cursor schema")
    next_batch = payload["next_batch"]
    if not 0 <= next_batch <= BATCH_COUNT:
        raise DatasetError("loader cursor is outside the two-batch schedule")
    if expected_next_batch is not None:
        if type(expected_next_batch) is not int or next_batch != expected_next_batch:
            raise DatasetError("loader cursor is out of order")
    expected = _cursor_payload(dataset.dataset_root, next_batch)
    if _canonical(payload) != _canonical(expected):
        raise DatasetError("loader cursor fields disagree with deterministic schedule")
    return expected


@dataclass(frozen=True)
class Batch:
    dataset_root: str
    index: int
    tokens: Tuple[int, ...]
    labels: Tuple[int, ...]
    loss_mask: Tuple[int, ...]

    @property
    def cursor_before(self) -> Dict[str, Any]:
        return _cursor_payload(self.dataset_root, self.index)

    @property
    def cursor_after(self) -> Dict[str, Any]:
        return _cursor_payload(self.dataset_root, self.index + 1)

    def to_payload(self) -> Dict[str, Any]:
        return {
            "schema": "deepseek-public-batch-v1", "dataset_root": self.dataset_root,
            "index": self.index, "cursor_before": self.cursor_before,
            "cursor_after": self.cursor_after, "tokens": list(self.tokens),
            "labels": list(self.labels), "loss_mask": list(self.loss_mask),
        }


def make_batch(dataset: PublicDataset, cursor: Dict[str, Any]) -> Batch:
    current = validate_loader_payload(dataset, cursor)
    index = current["next_batch"]
    if index == BATCH_COUNT:
        raise DatasetError("two-batch schedule is exhausted")
    offset = current["token_offset"]
    tokens = dataset.tokens[offset:offset + BATCH_LENGTH]
    if len(tokens) != BATCH_LENGTH:
        raise DatasetError("incomplete batch; padding is not part of this profile")
    return Batch(dataset.dataset_root, index, tokens, tokens[1:] + (0,), LOSS_MASK)


def verify_batch(dataset: PublicDataset, payload_or_batch: Any,
                 expected_cursor: Dict[str, Any]) -> Batch:
    expected = make_batch(dataset, expected_cursor)
    payload = payload_or_batch.to_payload() if type(payload_or_batch) is Batch else payload_or_batch
    if _canonical(payload) != _canonical(expected.to_payload()):
        raise DatasetError("batch tokens/labels/mask/order/loader transition disagree")
    return expected
