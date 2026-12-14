"""Typed private intermediate vectors and public indexes of native hiding roots.

An aggregate digest indexes ordered PCS pages. It is not a hiding commitment
by itself. Neither metadata receipts nor this module prove training arithmetic.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import struct

try:
    from .registration import RegistrationError, canonical_bytes, digest, require_hex
except ImportError:
    from registration import RegistrationError, canonical_bytes, digest, require_hex

LAYOUT_SCHEMA = "deepseek-intermediate-trace-layout-v1"
POLICY_SCHEMA = "deepseek-intermediate-trace-policy-v1"
HEADER_SCHEMA = "deepseek-intermediate-trace-header-v1"
DESCRIPTOR_SCHEMA = "deepseek-hiding-intermediate-trace-v1"
PREFIX_WORDS = 24
PAGE_DATA_WORDS = (1 << 14) - PREFIX_WORDS
MAX_PAGES = 24
MAGIC = b"DCPU-TRACE-v1\0\0\0"
NATIVE_KERNEL_ID = "input-rms-forward-row0-v1"
NATIVE_LAYOUT_SHA256 = "8e29e2611a0d40664abb2442820fa1186140d5674c0899cd9b44e60ebd9feeb6"
NATIVE_STREAM_LIMITS = {"max_total_bytes": 512 << 20, "max_events": 64}
CAPTURE_MODE = "same-step-replay-endpoints-equal-v1"
_ENCODINGS = {"f32": "raw-u32", "bf16": "bf16-expanded-f32-u32",
              "i32": "raw-u32", "u32": "raw-u32", "bool": "raw-low-bits-u32", "u8": "raw-low-bits-u32"}


def _uint(value, cap, label):
    if type(value) is not int or not 0 <= value <= cap:
        raise RegistrationError("trace " + label)
    return value


def _text(value, label):
    if type(value) is not str or not value or len(value.encode()) > 2048:
        raise RegistrationError("trace " + label)
    return value


def validate_layout(layout):
    if type(layout) is not dict or set(layout) != {"schema", "profile_id", "plan_sha256", "entries"}:
        raise RegistrationError("trace layout fields")
    if layout["schema"] != LAYOUT_SCHEMA:
        raise RegistrationError("trace layout version")
    from_profile = "deepseek-v3-inspired-ozaki-cpu-fp32-moments-s8-v2"
    if layout["profile_id"] != from_profile:
        raise RegistrationError("trace layout numerical profile")
    require_hex(layout["plan_sha256"], "trace semantic plan SHA256")
    entries = layout["entries"]
    if type(entries) is not list or not 1 <= len(entries) <= 65536:
        raise RegistrationError("trace layout entry count")
    offset, seen = 0, set()
    keys = {"semantic_id", "primitive", "scope", "phase", "role", "dtype", "shape", "offset", "count", "encoding"}
    for entry in entries:
        if type(entry) is not dict or set(entry) != keys:
            raise RegistrationError("trace layout entry fields")
        for name in ("semantic_id", "primitive", "scope", "phase", "role"):
            _text(entry[name], name)
        if entry["semantic_id"] in seen:
            raise RegistrationError("duplicate trace semantic ID")
        seen.add(entry["semantic_id"])
        if type(entry["dtype"]) is not str or entry["dtype"] not in _ENCODINGS or entry["encoding"] != _ENCODINGS[entry["dtype"]]:
            raise RegistrationError("trace typed encoding")
        shape = entry["shape"]
        if type(shape) is not list or len(shape) > 8:
            raise RegistrationError("trace tensor shape")
        elements = 1
        for dimension in shape:
            elements *= _uint(dimension, MAX_PAGES * PAGE_DATA_WORDS, "dimension")
        count = elements
        if _uint(entry["count"], MAX_PAGES * PAGE_DATA_WORDS, "entry count") != count:
            raise RegistrationError("trace shape/count mismatch")
        if _uint(entry["offset"], MAX_PAGES * PAGE_DATA_WORDS, "entry offset") != offset:
            raise RegistrationError("trace layout gap, overlap or order")
        offset += count
    if not 1 <= offset <= MAX_PAGES * PAGE_DATA_WORDS:
        raise RegistrationError("trace vector admission cap")
    canonical_bytes(layout)
    return deepcopy(layout), offset


def layout_sha256(layout):
    checked, _ = validate_layout(layout)
    return hashlib.sha256(canonical_bytes(checked)).hexdigest()


def make_trace_policy(layout):
    checked, count = validate_layout(layout)
    return {"schema": POLICY_SCHEMA, "capture_mode": CAPTURE_MODE, "layout": checked, "layout_sha256": layout_sha256(checked),
            "page_data_words": PAGE_DATA_WORDS, "page_count": (count + PAGE_DATA_WORDS - 1) // PAGE_DATA_WORDS,
            "logical_words": count}


def trace_policy(recipe):
    if "trace_protocol" not in recipe:
        return None
    policy = recipe["trace_protocol"]
    if type(policy) is not dict or set(policy) != {"schema", "capture_mode", "layout", "layout_sha256", "page_data_words", "page_count", "logical_words"}:
        raise RegistrationError("trace policy fields")
    expected = make_trace_policy(policy["layout"])
    if canonical_bytes(policy) != canonical_bytes(expected):
        raise RegistrationError("trace approved layout/page census mismatch")
    return expected


def native_kernel_policy(recipe):
    if "native_kernel_cases" not in recipe:
        return None
    policy = trace_policy(recipe)
    if (policy is None or policy["layout_sha256"] != NATIVE_LAYOUT_SHA256
            or canonical_bytes(recipe["native_kernel_cases"]) != canonical_bytes([NATIVE_KERNEL_ID])):
        raise RegistrationError("approved native kernel case inventory requires the trace policy")
    if "native_kernel_verifier_sha256" in recipe:
        require_hex(recipe["native_kernel_verifier_sha256"], "approved native kernel verifier SHA256")
    return [NATIVE_KERNEL_ID]


def native_kernel_expected(registration, record, kernel_id=NATIVE_KERNEL_ID):
    profile = registration["objects"]["recipe"]["profile"]
    if native_kernel_policy(profile) is None or kernel_id != NATIVE_KERNEL_ID:
        raise RegistrationError("unapproved native kernel case")
    policy = trace_policy(profile)
    header = make_trace_header(registration, record["previous_digest"], record["step"], record["incoming_roots"],
                               record["outgoing_roots"], record["batch_root"], policy)
    descriptor = validate_trace_descriptor(record.get("trace_commitment"), header, policy)
    return {"schema": "deepseek-original-native-kernel-expected-v1", "kernel_id": kernel_id,
            "binding": {"profile_id": policy["layout"]["profile_id"], "run_id": registration["run_id"], "step": record["step"],
                "registration_digest": digest(registration), "record_digest": digest(record),
                "trace_header_sha256": descriptor["header_sha256"], "trace_layout_sha256": policy["layout_sha256"]},
            "layout": deepcopy(policy["layout"]), "trace_pages": [
                {"page_index": p["index"], "logical_offset": p["offset"], "count": p["count"], "descriptor": deepcopy(p["native"])}
                for p in descriptor["pages"]], "stream_limits": deepcopy(NATIVE_STREAM_LIMITS)}


def validate_words(layout, words):
    checked, count = validate_layout(layout)
    if type(words) is not list or len(words) != count:
        raise RegistrationError("trace private vector length")
    for word in words:
        _uint(word, 0xffffffff, "raw u32 word")
    for entry in checked["entries"]:
        dtype = entry["dtype"]
        for word in words[entry["offset"]:entry["offset"] + entry["count"]]:
            # A trace records bits, including mask infinities or unused NaN
            # payloads. Numeric packet admission is a separate proof predicate.
            if dtype == "bf16" and word & 0xffff:
                raise RegistrationError("trace expanded BF16 word")
            if dtype == "bool" and word > 1:
                raise RegistrationError("trace Boolean word")
            if dtype == "u8" and word > 255:
                raise RegistrationError("trace byte word")
    return list(words)


def words_sha256(words):
    h = hashlib.sha256(b"DEEPSEEK-PRIVATE-TRACE-WORDS-v1\0")
    h.update(len(words).to_bytes(8, "little"))
    for word in words:
        h.update(struct.pack("<I", _uint(word, 0xffffffff, "raw u32 word")))
    return h.hexdigest()


def make_trace_header(registration, previous_digest, step, incoming_roots, outgoing_roots, batch_root, policy):
    if type(step) is not int or step not in (1, 2):
        raise RegistrationError("trace step")
    for value in (previous_digest, batch_root):
        require_hex(value)
    header = {"schema": HEADER_SCHEMA, "run_id": registration["run_id"],
              "registration_digest": digest(registration), "recipe_root": registration["roots"]["recipe"],
              "dataset_root": registration["roots"]["dataset"], "step": step,
              "previous_digest": previous_digest, "incoming_roots": deepcopy(incoming_roots),
              "outgoing_roots": deepcopy(outgoing_roots), "batch_root": batch_root,
              "layout_sha256": policy["layout_sha256"], "logical_words": policy["logical_words"],
              "page_count": policy["page_count"], "capture_mode": policy["capture_mode"]}
    canonical_bytes(header)
    return header


def header_sha256(header):
    return hashlib.sha256(b"DEEPSEEK-TRACE-HEADER-v1\0" + canonical_bytes(header)).hexdigest()


def page_prefix(header, layout_hash, index, offset, count):
    return (list(struct.unpack("<4I", MAGIC)) + [index, offset, count, header["logical_words"]]
            + list(struct.unpack("<8I", bytes.fromhex(header_sha256(header))))
            + list(struct.unpack("<8I", bytes.fromhex(require_hex(layout_hash)))))


def aggregate_descriptor(header, policy, pages):
    result = {"schema": DESCRIPTOR_SCHEMA, "commitment_scheme": "ordered-native-hiding-pcs-pages-v1",
              "header": deepcopy(header), "header_sha256": header_sha256(header),
              "layout_sha256": policy["layout_sha256"], "logical_words": policy["logical_words"],
              "page_data_words": PAGE_DATA_WORDS, "pages": deepcopy(pages)}
    result["aggregate_sha256"] = digest(result)
    return result


def validate_trace_descriptor(value, expected_header, policy):
    if type(value) is not dict or type(value.get("pages")) is not list or len(value["pages"]) != policy["page_count"]:
        raise RegistrationError("trace descriptor page census")
    pages, seen = [], set()
    for index, page in enumerate(value["pages"]):
        offset = index * PAGE_DATA_WORDS
        count = min(PAGE_DATA_WORDS, policy["logical_words"] - offset)
        if type(page) is not dict or set(page) != {"index", "offset", "count", "native"}:
            raise RegistrationError("trace page fields")
        native = page["native"]
        if type(native) is not dict or set(native) != {"scheme", "root", "variables", "hide", "queries", "opening_cap", "dtype", "shape", "logical_words"}:
            raise RegistrationError("trace native descriptor fields")
        root = require_hex(native["root"], "trace native root")
        expected_native = {"scheme": "native-hiding-pcs-v1", "root": root, "variables": 15, "hide": True,
                           "queries": 896, "opening_cap": 5, "dtype": "u32", "shape": [PREFIX_WORDS + count],
                           "logical_words": PREFIX_WORDS + count}
        expected_page = {"index": index, "offset": offset, "count": count, "native": expected_native}
        if root == "0" * 64 or root in seen or canonical_bytes(page) != canonical_bytes(expected_page):
            raise RegistrationError("trace page order/type/geometry/root reuse")
        seen.add(root)
        pages.append(expected_page)
    expected = aggregate_descriptor(expected_header, policy, pages)
    if canonical_bytes(value) != canonical_bytes(expected):
        raise RegistrationError("trace header/layout/context/aggregate mismatch")
    return expected


def trace_slice(policy, semantic_id, *, start=0, count=None):
    """Public approved-vector selectors; these are metadata, never a proof."""
    entries = [e for e in policy["layout"]["entries"] if e["semantic_id"] == semantic_id]
    if len(entries) != 1:
        raise RegistrationError("unapproved trace slice semantic ID")
    entry = entries[0]
    start = _uint(start, entry["count"], "slice start")
    count = entry["count"] - start if count is None else _uint(count, entry["count"], "slice count")
    if count < 1 or start + count > entry["count"]:
        raise RegistrationError("trace slice bounds")
    position, remaining, spans = entry["offset"] + start, count, []
    while remaining:
        page = position // PAGE_DATA_WORDS
        in_page = position % PAGE_DATA_WORDS
        take = min(remaining, PAGE_DATA_WORDS - in_page)
        spans.append({"page": page, "native_offset": PREFIX_WORDS + in_page, "count": take})
        position += take
        remaining -= take
    return {"semantic_id": semantic_id, "start": start, "count": count, "spans": spans}
