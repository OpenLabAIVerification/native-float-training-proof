"""Fixed private raw-word encodings; no file I/O, fingerprints or logging.

This is an encoding boundary, not cryptographic membership verification. Callers
must validate the private fixture and independently approve the public registry.
"""
from typing import Any, Mapping, Sequence

DATASET_WORDS = 8203
BATCH_WORDS = 27
LOADER_WORDS = 6
DATASET_LENGTHS = 1
DATASET_BYTES = 9
DATASET_OCTAL = 2057
DATASET_OFFSETS = 8201
BATCH_TOKENS = 3
BATCH_LABELS = 11
BATCH_MASK = 19


def _uint(value: Any, maximum: int = 0xFFFFFFFF) -> int:
    if type(value) is not int or not 0 <= value <= maximum:
        raise ValueError("private raw-word type or range")
    return value


def _words(value: Any, count: int, maximum: int = 0xFFFFFFFF) -> list[int]:
    if type(value) is not list or len(value) != count:
        raise ValueError("private fixed word geometry")
    return [_uint(x, maximum) for x in value]


def encode_dataset_words(payload: Mapping[str, Any]) -> list[int]:
    """Accept dataset object (or fixture with a dataset field), omit provenance."""
    data = payload.get("dataset", payload)
    records = data["records"]
    if type(records) is not list or len(records) != 8:
        raise ValueError("private dataset record geometry")
    lengths, raw = [], []
    for slot, record in enumerate(records):
        if _uint(record["slot"], 7) != slot:
            raise ValueError("private dataset record ordering")
        lengths.append(_uint(record["utf8_length"], 255))
        encoded = record["padded_utf8_hex"]
        if type(encoded) is not str or len(encoded) != 512:
            raise ValueError("private padded byte geometry")
        try:
            decoded = bytes.fromhex(encoded)
        except ValueError:
            raise ValueError("private padded byte encoding") from None
        if len(decoded) != 256:
            raise ValueError("private padded byte geometry")
        raw.extend(decoded)
    result = ([_uint(data["record_count"], 8)] + lengths + raw
              + _words(data["padded_tokens"], 6144, 7)
              + _words(data["window_offsets"], 2, 6144))
    if len(result) != DATASET_WORDS:
        raise ValueError("private dataset semantic geometry")
    return result


def encode_batch_words(batch: Mapping[str, Any]) -> list[int]:
    result = ([_uint(batch["index"], 1), _uint(batch["token_offset"], 6144), 8]
              + _words(batch["tokens"], 8, 7)
              + _words(batch["labels"], 8, 7)
              + _words(batch["loss_mask"], 8, 1))
    if len(result) != BATCH_WORDS:
        raise ValueError("private batch semantic geometry")
    return result


def encode_loader_words(loader: Mapping[str, Any]) -> list[int]:
    exhausted = loader["exhausted"]
    if type(exhausted) is not bool:
        raise ValueError("private loader boolean type")
    return ([_uint(loader["next_batch"], 2), _uint(loader["token_offset"], 6144),
             _uint(loader["epoch"]), int(exhausted)]
            + _words(loader["window_offsets"], 2, 6144))
