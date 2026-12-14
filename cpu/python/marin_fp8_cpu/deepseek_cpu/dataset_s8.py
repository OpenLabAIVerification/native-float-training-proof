"""Sequence-eight public loader over the unchanged frozen WikiText source.

The two windows cover all eight IDs in their union of unmasked INPUT positions.
This is a public deterministic selection rule, not a claim of nonzero model
gradients. The original record Merkle root and source artifacts are unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import os
from typing import Any, Dict, Optional, Sequence, Tuple, Union

from . import dataset as original

PROFILE_ID = "deepseek-v3-inspired-ozaki-cpu-fp32-moments-s8-v2"
SCHEDULE_ID = "fixed-cover-unmasked-ids-two-batches-s8-v1"
BATCH_LENGTH = 8
BATCH_COUNT = 2
LOSS_MASK = (1, 1, 1, 1, 1, 1, 1, 0)
DatasetError = original.DatasetError


def _canonical(value: Any) -> bytes:
    from .registration import canonical_bytes
    return canonical_bytes(value)


def _merkle(domain: str, leaves: Sequence[Any]) -> str:
    from .registration import merkle_root
    return merkle_root(domain, leaves)


def select_window_offsets(tokens: Sequence[int]) -> Tuple[int, int]:
    """Earliest nonoverlapping second window covering the first's missing IDs."""
    if any(type(token) is not int or not 0 <= token < 8 for token in tokens):
        raise DatasetError("S8 tokens must be integer IDs in 0..7")
    if len(tokens) < 2 * BATCH_LENGTH:
        raise DatasetError("S8 schedule requires two complete nonoverlapping windows")
    missing = set(range(8)) - set(tokens[:BATCH_LENGTH - 1])
    for offset in range(BATCH_LENGTH, len(tokens) - BATCH_LENGTH + 1):
        if missing.issubset(tokens[offset:offset + BATCH_LENGTH - 1]):
            return (0, offset)
    raise DatasetError("no complete S8 window covers the missing unmasked input IDs")


def _schedule(tokens: Sequence[int], offsets: Tuple[int, int]) -> Dict[str, Any]:
    ids = [sorted(set(tokens[start:start + BATCH_LENGTH - 1])) for start in offsets]
    covered = sorted(set(ids[0]) | set(ids[1]))
    if covered != list(range(8)):
        raise DatasetError("S8 unmasked input-ID coverage is incomplete")
    return {
        "id": SCHEDULE_ID,
        "batch_size": 1,
        "sequence_length": BATCH_LENGTH,
        "batch_count": BATCH_COUNT,
        "token_offsets": list(offsets),
        "loss_mask": list(LOSS_MASK),
        "labels": "tokens[1:] + [0]",
        "selection": (
            "first window starts at 0; second is the earliest offset >= 8 with "
            "8 available tokens whose first 7 tokens contain every ID absent "
            "from the first window's first 7 tokens"
        ),
        "selection_inputs": "public frozen token stream only; no weights or gradients",
        "first_window_missing_unmasked_ids": sorted(set(range(8)) - set(ids[0])),
        "window_unmasked_input_ids": ids,
        "union_unmasked_input_ids": covered,
        "shuffle": False,
        "padding": "none; both windows must contain 8 tokens",
        "epoch": 0,
        "consumed_octal_symbols": 16,
        "supervised_positions": 14,
        "nonzero_gradient_guarantee": False,
    }


@dataclass(frozen=True)
class PublicDataset:
    source_dataset: original.PublicDataset = field(repr=False)
    window_offsets: Tuple[int, int]

    @property
    def dataset_root(self) -> str:
        """Unchanged raw ordered-record Merkle root; not the S8 schedule root."""
        return self.source_dataset.dataset_root

    @property
    def source_membership(self) -> bool:
        return self.source_dataset.source_membership

    @property
    def tokens(self) -> Tuple[int, ...]:
        return self.source_dataset.tokens

    @property
    def excerpt_bytes(self) -> bytes:
        return self.source_dataset.excerpt_bytes

    @property
    def schedule(self) -> Dict[str, Any]:
        return _schedule(self.tokens, self.window_offsets)

    @property
    def preprocessing_root(self) -> str:
        # Source membership is independently checked, not committed as a
        # producer acceptance flag. Use the original immutable manifest here.
        return _merkle("dataset-s8-preprocessing-v1", [{
            "schema": "deepseek-public-dataset-s8-v1", "profile_id": PROFILE_ID,
            "source_dataset": self.source_dataset.manifest, "schedule": self.schedule,
        }])

    @property
    def manifest(self) -> Dict[str, Any]:
        return {
            "schema": "deepseek-public-dataset-s8-v1", "profile_id": PROFILE_ID,
            "dataset_root": self.dataset_root,
            "source_dataset": self.source_dataset.to_payload(),
            "schedule": self.schedule, "preprocessing_root": self.preprocessing_root,
        }

    def to_payload(self) -> Dict[str, Any]:
        payload = self.manifest
        payload["source_membership"] = self.source_membership
        return payload


def _wrap(source: original.PublicDataset) -> PublicDataset:
    return PublicDataset(source, select_window_offsets(source.tokens))


def load_public_dataset(data_dir: Optional[Union[str, os.PathLike]] = None, *,
                        source_shard: Optional[Union[bytes, str, os.PathLike]] = None,
                        source_membership: bool = True) -> PublicDataset:
    return _wrap(original.load_public_dataset(
        data_dir, source_shard=source_shard, source_membership=source_membership))


def verify_dataset(dataset: PublicDataset, *, require_source_membership: bool = True) -> PublicDataset:
    if type(dataset) is not PublicDataset:
        raise DatasetError("expected the S8 PublicDataset wrapper")
    source = original.verify_dataset(dataset.source_dataset,
                                     require_source_membership=require_source_membership)
    expected = _wrap(source)
    if (type(dataset.window_offsets) is not tuple
            or any(type(offset) is not int for offset in dataset.window_offsets)
            or dataset.window_offsets != expected.window_offsets):
        raise DatasetError("S8 windows disagree with earliest public coverage selection")
    return expected


def validate_public_dataset(payload: Any, excerpt_bytes: bytes, *,
                            source_shard: Optional[Union[bytes, str, os.PathLike]] = None,
                            source_membership: bool = True) -> PublicDataset:
    if type(payload) is not dict or type(payload.get("source_dataset")) is not dict:
        raise DatasetError("invalid S8 public dataset wrapper")
    source_payload = dict(payload["source_dataset"])
    source_payload.pop("source_membership", None)
    source = original.validate_public_dataset(
        source_payload, excerpt_bytes, source_shard=source_shard,
        source_membership=source_membership)
    expected = _wrap(source)
    if _canonical(payload) != _canonical(expected.to_payload()):
        raise DatasetError("S8 wrapper/source/preprocessing/schedule differs from verified data")
    return expected


def _cursor(dataset_root: str, offsets: Tuple[int, int], next_batch: int) -> Dict[str, Any]:
    if type(next_batch) is not int or not 0 <= next_batch <= BATCH_COUNT:
        raise DatasetError("S8 cursor is outside the two-batch schedule")
    offset = offsets[next_batch] if next_batch < BATCH_COUNT else offsets[-1] + BATCH_LENGTH
    return {
        "schema": "deepseek-loader-cursor-s8-v1", "dataset_root": dataset_root,
        "schedule": SCHEDULE_ID, "next_batch": next_batch, "token_offset": offset,
        "epoch": 0, "exhausted": next_batch == BATCH_COUNT,
    }


def initial_cursor(dataset: PublicDataset) -> Dict[str, Any]:
    checked = verify_dataset(dataset, require_source_membership=False)
    return _cursor(checked.dataset_root, checked.window_offsets, 0)


def validate_loader_payload(dataset: PublicDataset, payload: Any,
                            expected_next_batch: Optional[int] = None) -> Dict[str, Any]:
    checked = verify_dataset(dataset, require_source_membership=False)
    if type(payload) is not dict or type(payload.get("next_batch")) is not int:
        raise DatasetError("invalid S8 loader cursor schema")
    next_batch = payload["next_batch"]
    if expected_next_batch is not None:
        if type(expected_next_batch) is not int or expected_next_batch != next_batch:
            raise DatasetError("S8 loader cursor is out of order")
    expected = _cursor(checked.dataset_root, checked.window_offsets, next_batch)
    if _canonical(payload) != _canonical(expected):
        raise DatasetError("S8 loader cursor disagrees with scheduled offset/epoch/exhaustion")
    return expected


@dataclass(frozen=True)
class Batch:
    dataset_root: str
    index: int
    tokens: Tuple[int, ...]
    labels: Tuple[int, ...]
    loss_mask: Tuple[int, ...]
    _window_offsets: Tuple[int, int] = field(repr=False)

    @property
    def cursor_before(self) -> Dict[str, Any]:
        return _cursor(self.dataset_root, self._window_offsets, self.index)

    @property
    def cursor_after(self) -> Dict[str, Any]:
        return _cursor(self.dataset_root, self._window_offsets, self.index + 1)

    def to_payload(self) -> Dict[str, Any]:
        return {
            "schema": "deepseek-public-batch-s8-v1", "dataset_root": self.dataset_root,
            "index": self.index, "cursor_before": self.cursor_before,
            "cursor_after": self.cursor_after, "tokens": list(self.tokens),
            "labels": list(self.labels), "loss_mask": list(self.loss_mask),
        }


def make_batch(dataset: PublicDataset, cursor: Dict[str, Any]) -> Batch:
    current = validate_loader_payload(dataset, cursor)
    index = current["next_batch"]
    if index == BATCH_COUNT:
        raise DatasetError("S8 two-batch schedule is exhausted")
    start = current["token_offset"]
    tokens = dataset.tokens[start:start + BATCH_LENGTH]
    if len(tokens) != BATCH_LENGTH:
        raise DatasetError("incomplete S8 batch; padding is not admitted")
    return Batch(dataset.dataset_root, index, tokens, tokens[1:] + (0,),
                 LOSS_MASK, dataset.window_offsets)


def verify_batch(dataset: PublicDataset, payload_or_batch: Any,
                 expected_cursor: Dict[str, Any]) -> Batch:
    expected = make_batch(dataset, expected_cursor)
    payload = payload_or_batch.to_payload() if type(payload_or_batch) is Batch else payload_or_batch
    if type(payload) is not dict:
        raise DatasetError("expected an S8 batch or public batch object")
    if _canonical(payload) != _canonical(expected.to_payload()):
        raise DatasetError("S8 batch tokens/labels/mask/order/cursor disagree")
    return expected
