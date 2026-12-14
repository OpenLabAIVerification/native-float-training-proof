"""Typed public Merkle objects and opaque native hiding PCS descriptors.

Private payloads remain prover-owned; registry records contain only their
actual native PCS roots, geometry and type. Complete proof binding is pending.
"""
from __future__ import annotations

import hashlib
import json
import re
from copy import deepcopy
from typing import Any, Mapping, Sequence

PROFILE_ID = "deepseek-v3-inspired-ozaki-cpu-fp32-moments-s8-v2"
STATE_NAMES = ("masters", "m", "v", "counters", "lr", "rng", "loader")
PRIVATE_NAMES = ("masters", "m", "v", "rng")
PUBLIC_STATE_NAMES = ("counters", "lr", "loader")
CHANGING_NAMES = ("masters", "m", "v", "counters", "rng", "loader")
INITIAL_NAMES = STATE_NAMES + ("dataset", "recipe")
MAX_JSON_BYTES = 16 << 20
MAX_LEAVES = 1 << 16
_HEX = re.compile(r"[0-9a-f]{64}\Z")
_WORD = re.compile(r"[0-9a-f]{8}\Z")
_LABEL = re.compile(r"[a-z0-9][a-z0-9-]{0,63}\Z")


class RegistrationError(ValueError):
    pass


def _json_value(value: Any, depth: int = 0) -> None:
    if depth > 32:
        raise RegistrationError("canonical JSON depth cap")
    if value is None or type(value) is bool:
        return
    if type(value) is int:
        if not -(1 << 63) <= value < (1 << 64):
            raise RegistrationError("canonical integer range")
        return
    if type(value) is str:
        if len(value.encode("utf-8")) > MAX_JSON_BYTES:
            raise RegistrationError("canonical string length")
        return
    if type(value) is list:
        if len(value) > MAX_LEAVES:
            raise RegistrationError("canonical list cap")
        for item in value:
            _json_value(item, depth + 1)
        return
    if type(value) is dict:
        if len(value) > MAX_LEAVES or any(type(key) is not str for key in value):
            raise RegistrationError("canonical object keys")
        for key, item in value.items():
            _json_value(key, depth + 1)
            _json_value(item, depth + 1)
        return
    # Floating point values are never accepted as state/record values. Recipe
    # JSON is normalized separately with an explicit binary64 word wrapper.
    raise RegistrationError("canonical values require integers, strings, lists or objects")


def canonical_bytes(value: Any) -> bytes:
    _json_value(value)
    result = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if len(result) > MAX_JSON_BYTES:
        raise RegistrationError("canonical JSON byte cap")
    return result


def strict_loads(data: bytes | str) -> Any:
    if len(data) > MAX_JSON_BYTES:
        raise RegistrationError("JSON byte cap")
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise RegistrationError("duplicate JSON key")
            result[key] = value
        return result
    def reject(_):
        raise RegistrationError("JSON floats/constants are forbidden in canonical records")
    value = json.loads(data, object_pairs_hook=pairs, parse_float=reject, parse_constant=reject)
    canonical_bytes(value)
    return value


def digest(value: Any) -> str:
    return hashlib.sha256(b"DEEPSEEK-CPU-CANONICAL-v1\0" + canonical_bytes(value)).hexdigest()


def require_hex(value: Any, label: str = "digest") -> str:
    if type(value) is not str or _HEX.fullmatch(value) is None:
        raise RegistrationError(f"invalid {label}")
    return value


def merkle_root(domain: str, leaves: Sequence[Any]) -> str:
    """Index/count-bound canonical leaves, padded with distinct empty leaves."""
    if type(domain) is not str or _LABEL.fullmatch(domain) is None:
        raise RegistrationError("invalid Merkle domain")
    if not 1 <= len(leaves) <= MAX_LEAVES:
        raise RegistrationError("Merkle leaf cap or empty tree")
    count = len(leaves)
    prefix = b"DEEPSEEK-CPU-MERKLE-v1\0" + bytes([len(domain)]) + domain.encode("ascii") + count.to_bytes(8, "little")
    level = [hashlib.sha256(prefix + b"L" + index.to_bytes(8, "little") + canonical_bytes(value)).digest()
             for index, value in enumerate(leaves)]
    size = 1 << (count - 1).bit_length()
    level.extend(hashlib.sha256(prefix + b"E" + index.to_bytes(8, "little")).digest() for index in range(count, size))
    height = 0
    while len(level) > 1:
        level = [hashlib.sha256(prefix + b"N" + height.to_bytes(4, "little") + level[index] + level[index + 1]).digest()
                 for index in range(0, len(level), 2)]
        height += 1
    return hashlib.sha256(prefix + b"R" + height.to_bytes(4, "little") + level[0]).hexdigest()


def normalize_recipe(value: Any) -> Any:
    """Preserve human PROFILE.json floats exactly as typed binary64 bit words.

    This normalizes metadata only. Numerical execution constants remain the
    explicitly pinned FP32 words in the implementation and proof relation.
    """
    import math
    import struct
    if type(value) is float:
        if not math.isfinite(value):
            raise RegistrationError("nonfinite recipe number")
        return {"binary64_metadata_hex": struct.pack(">d", value).hex()}
    if type(value) is dict:
        if set(value) == {"binary64_metadata_hex"}:
            raise RegistrationError("reserved recipe normalization key")
        return {key: normalize_recipe(item) for key, item in value.items()}
    if type(value) is list:
        return [normalize_recipe(item) for item in value]
    _json_value(value)
    return value


def recipe_payload(recipe: Mapping[str, Any]) -> dict:
    if recipe.get("profile_id") != PROFILE_ID:
        raise RegistrationError("unapproved numerical profile")
    if type(recipe.get("optimizer")) is not dict or recipe["optimizer"].get("moment_storage") != "FP32":
        raise RegistrationError("the FP32-moment profile requires FP32 moment storage metadata")
    architecture = recipe.get("architecture")
    if type(architecture) is not dict or type(architecture.get("sequence_length")) is not int or architecture["sequence_length"] != 8:
        raise RegistrationError("the S8 profile requires sequence length eight")
    if "trace_protocol" in recipe:
        _trace_module().trace_policy(recipe)
    if "native_kernel_cases" in recipe:
        _trace_module().native_kernel_policy(recipe)
    if "training_bundle" in recipe:
        training_stream_policy(recipe)
    normalized = normalize_recipe(deepcopy(dict(recipe)))
    return {"schema": "deepseek-public-recipe-v1", "profile": normalized}


TRAINING_STREAM_BYTES = 1 << 41
TRAINING_STREAM_EVENTS = 1 << 20


def training_stream_policy(recipe):
    value = recipe.get("training_bundle")
    if value is None:
        return None
    keys = {"schema", "factory", "verifier_sha256", "max_total_bytes", "max_events"}
    if (type(value) is not dict or set(value) != keys
            or value["schema"] != "deepseek-required-training-stream-policy-v1"
            or value["factory"] != "deepseek-fixed119-s8-two-step-v1"
            or type(value["max_total_bytes"]) is not int or value["max_total_bytes"] != TRAINING_STREAM_BYTES
            or type(value["max_events"]) is not int or value["max_events"] != TRAINING_STREAM_EVENTS
            or "trace_protocol" not in recipe):
        raise RegistrationError("approved required119 training stream policy")
    require_hex(value["verifier_sha256"], "training stream verifier SHA256")
    return deepcopy(value)


def training_stream_expected(registration, records):
    """Call only on independently accepted notary history, never proposal hashes.

    The native verifier independently rebuilds the fixed factory and refuses
    unresolved interfaces. This envelope is not a proof or acceptance flag.
    """
    policy = training_stream_policy(registration["objects"]["recipe"]["profile"])
    if policy is None or type(records) is not list or len(records) != 2:
        raise RegistrationError("whole stream requires opt-in policy and two accepted records")
    return {"schema": "deepseek-training-bundle-expected-v1", "authority": {
        "registration_digest": digest(registration), "record_digests": [digest(r) for r in records],
        "recipe_root": registration["roots"]["recipe"], "dataset_root": registration["roots"]["dataset"]},
        "registration": deepcopy(registration), "records": deepcopy(records),
        "limits": {"max_total_bytes": TRAINING_STREAM_BYTES, "max_events": TRAINING_STREAM_EVENTS}}


def validate_tensor(name: str, payload: Any) -> dict:
    if name not in STATE_NAMES or name == "loader" or type(payload) is not dict:
        raise RegistrationError("tensor object name/type")
    required = {"dtype", "shape", "words_hex"}
    if set(payload) not in (required, required | {"layout"}):
        raise RegistrationError("tensor object fields")
    dtype = {"masters": "f32", "m": "f32", "v": "f32", "counters": "i32", "lr": "f32", "rng": "u32"}[name]
    if payload["dtype"] != dtype:
        raise RegistrationError(f"{name} dtype")
    shape = payload["shape"]
    if type(shape) is not list or not 1 <= len(shape) <= 8 or any(type(n) is not int or not 1 <= n <= MAX_LEAVES for n in shape):
        raise RegistrationError("tensor shape")
    length = 1
    for n in shape:
        length *= n
    expected = {"masters": 792, "m": 792, "v": 792, "counters": 3, "lr": 1, "rng": 2}[name]
    words = payload["words_hex"]
    if length != expected or type(words) is not list or len(words) != expected:
        raise RegistrationError(f"{name} word count")
    for word in words:
        if type(word) is not str or _WORD.fullmatch(word) is None:
            raise RegistrationError("noncanonical raw word")
        bits = int(word, 16)
        if dtype == "f32" and bits & 0x7f800000 == 0x7f800000:
            raise RegistrationError("nonfinite tensor word")
        if dtype == "i32" and bits > 0x7fffffff:
            raise RegistrationError("counter range")
        if name == "lr" and (bits >> 31 or bits & 0x7fffffff == 0):
            raise RegistrationError("learning rate must be positive")
    if "layout" in payload:
        if name not in {"masters", "m", "v"} or type(payload["layout"]) is not list:
            raise RegistrationError("parameter layout")
        offset = 0
        seen = set()
        for leaf in payload["layout"]:
            if type(leaf) is not dict or set(leaf) != {"name", "shape", "offset", "words"}:
                raise RegistrationError("parameter layout fields")
            if type(leaf["name"]) is not str or not leaf["name"] or leaf["name"] in seen:
                raise RegistrationError("parameter layout names")
            seen.add(leaf["name"])
            size = 1
            if type(leaf["shape"]) is not list:
                raise RegistrationError("parameter leaf shape")
            for n in leaf["shape"]:
                if type(n) is not int or n < 1:
                    raise RegistrationError("parameter leaf dimension")
                size *= n
            if type(leaf["offset"]) is not int or type(leaf["words"]) is not int or leaf["offset"] != offset or leaf["words"] != size:
                raise RegistrationError("parameter layout coverage")
            offset += size
        if offset != expected:
            raise RegistrationError("parameter layout incomplete")
    canonical_bytes(payload)
    return deepcopy(payload)


def validate_state(state: Any) -> dict:
    if type(state) is not dict or set(state) != set(STATE_NAMES):
        raise RegistrationError("exactly seven state objects required")
    out = {name: validate_tensor(name, state[name]) for name in STATE_NAMES if name != "loader"}
    if type(state["loader"]) is not dict:
        raise RegistrationError("loader object")
    canonical_bytes(state["loader"])
    out["loader"] = deepcopy(state["loader"])
    layouts = [out[name].get("layout") for name in ("masters", "m", "v")]
    if any(layout != layouts[0] for layout in layouts):
        raise RegistrationError("master/moment layouts differ")
    return out


def object_root(name: str, payload: Any) -> str:
    if name not in INITIAL_NAMES + ("batch",):
        raise RegistrationError("unknown logical object")
    if name in STATE_NAMES and name != "loader":
        validate_tensor(name, payload)
    if name == "dataset":
        if type(payload) is not dict or payload.get("schema") != "deepseek-public-dataset-s8-v1":
            raise RegistrationError("the S8 profile requires the typed S8 dataset wrapper")
        source = payload.get("source_dataset")
        if type(source) is not dict or type(source.get("records")) is not list:
            raise RegistrationError("frozen dataset source records")
        canonical_bytes(payload)
        root = merkle_root("dataset-records-v1", source["records"])
        if payload.get("dataset_root") != root or source.get("dataset_root") != root:
            raise RegistrationError("dataset root differs from records")
        return root
    return merkle_root("logical-object-v1", [{"name": name, "payload": payload}])


def validate_private_commitments(commitments: Any) -> dict:
    if type(commitments) is not dict or set(commitments) != set(PRIVATE_NAMES):
        raise RegistrationError("four private native PCS descriptors required")
    result = {}
    for name in PRIVATE_NAMES:
        value = commitments[name]
        keys = {"scheme", "root", "variables", "hide", "queries", "opening_cap", "dtype", "shape", "logical_words"}
        if type(value) is not dict or set(value) != keys:
            raise RegistrationError("private commitment descriptor fields")
        require_hex(value["root"], "native PCS root")
        if value["root"] == "0" * 64 or value["scheme"] != "native-hiding-pcs-v1" or value["hide"] is not True:
            raise RegistrationError("private commitment must use native hiding PCS")
        dtype = {"masters": "f32", "m": "f32", "v": "f32", "rng": "u32"}[name]
        count = 2 if name == "rng" else 792
        if (value["dtype"] != dtype or value["variables"] != 15 or type(value["variables"]) is not int
                or value["queries"] != 896 or type(value["queries"]) is not int
                or value["opening_cap"] != 5 or type(value["opening_cap"]) is not int
                or value["logical_words"] != count or type(value["logical_words"]) is not int):
            raise RegistrationError("private commitment profile/shape")
        shape = value["shape"]
        if type(shape) is not list or not 1 <= len(shape) <= 8 or any(type(n) is not int or n < 1 for n in shape):
            raise RegistrationError("private commitment dimensions")
        size = 1
        for n in shape:
            size *= n
        if size != count:
            raise RegistrationError("private commitment word count")
        result[name] = deepcopy(value)
    if len({value["root"] for value in result.values()}) != len(PRIVATE_NAMES):
        raise RegistrationError("private physical roots must be distinct")
    canonical_bytes(result)
    return result


def public_state(state: Mapping[str, Any]) -> dict:
    value = validate_state(dict(state))
    return {name: value[name] for name in PUBLIC_STATE_NAMES}


def state_roots(state: Mapping[str, Any], private_commitments: Mapping[str, Any]) -> dict:
    private = validate_private_commitments(dict(private_commitments))
    return {name: private[name]["root"] if name in PRIVATE_NAMES else object_root(name, state[name]) for name in STATE_NAMES}


def build_registration(run_id: str, recipe: Mapping[str, Any], dataset_payload: Mapping[str, Any], initial_state: Mapping[str, Any], *, private_commitments: Mapping[str, Any]) -> dict:
    require_hex(run_id, "run ID")
    if run_id == "0" * 64:
        raise RegistrationError("zero run ID")
    state = validate_state(dict(initial_state))
    private = validate_private_commitments(dict(private_commitments))
    for name in PRIVATE_NAMES:
        if private[name]["dtype"] != state[name]["dtype"] or private[name]["shape"] != state[name]["shape"]:
            raise RegistrationError("private descriptor differs from retained tensor layout")
    objects = {name: state[name] for name in PUBLIC_STATE_NAMES}
    objects["dataset"] = deepcopy(dict(dataset_payload))
    objects["recipe"] = recipe_payload(recipe)
    roots = state_roots(objects, private)
    roots.update({name: object_root(name, objects[name]) for name in ("dataset", "recipe")})
    return {"schema": "deepseek-registration-v1", "run_id": run_id,
            "commitment_scheme": "native-private-pcs-and-typed-public-merkle-v1", "objects": objects,
            "private_commitments": private,
            "roots": roots, "initial_conditions": "pending-complete-proof",
            "proof_status": "pending", "object_count": 9}


def build_step_record(registration: Mapping[str, Any], previous_digest: str, step: int,
                      incoming_state: Mapping[str, Any], batch: Mapping[str, Any], outgoing_state: Mapping[str, Any], *,
                      incoming_private: Mapping[str, Any], outgoing_private: Mapping[str, Any], trace_commitment=None) -> dict:
    if type(step) is not int or step not in (1, 2):
        raise RegistrationError("step must be one or two")
    require_hex(previous_digest, "previous record digest")
    before, after = validate_state(dict(incoming_state)), validate_state(dict(outgoing_state))
    if before["lr"] != after["lr"]:
        raise RegistrationError("constant learning rate changed")
    record = {"schema": "deepseek-step-record-v1", "run_id": registration["run_id"],
              "registration_digest": digest(dict(registration)), "step": step,
              "previous_digest": previous_digest, "dataset_root": registration["roots"]["dataset"],
              "recipe_root": registration["roots"]["recipe"], "incoming_roots": state_roots(before, incoming_private),
              "outgoing_roots": state_roots(after, outgoing_private), "batch_root": object_root("batch", dict(batch)),
              "batch": deepcopy(dict(batch)), "outgoing_state": {name: after[name] for name in PUBLIC_STATE_NAMES},
              "outgoing_private": validate_private_commitments(dict(outgoing_private)),
              "new_object_names": list(CHANGING_NAMES) + ["batch"], "new_object_count": 7,
              "proof_status": "pending"}
    profile = registration["objects"]["recipe"]["profile"]
    policy = _trace_module().trace_policy(profile) if "trace_protocol" in profile else None
    if policy is not None:
        trace = _trace_module()
        header = trace.make_trace_header(registration, previous_digest, step, record["incoming_roots"],
                                        record["outgoing_roots"], record["batch_root"], policy)
        record["trace_commitment"] = trace.validate_trace_descriptor(trace_commitment, header, policy)
        record["schema"] = "deepseek-step-record-with-trace-v1"
        record["new_object_names"].append("intermediate_trace")
        record["new_object_count"] = 8
    elif trace_commitment is not None:
        raise RegistrationError("trace commitment requires an approved trace policy")
    canonical_bytes(record)
    return record


def _trace_module():
    try:
        from . import trace_commitment
    except ImportError:
        import trace_commitment
    return trace_commitment


def _owner_operation(function):
    """Any failed private operation leaves the original owner terminal."""
    from functools import wraps
    @wraps(function)
    def guarded(self, *args, **kwargs):
        try:
            if self._closed or self._poisoned or self._process.poll() is not None:
                raise RegistrationError("original native PCS owner is unavailable or poisoned")
            return function(self, *args, **kwargs)
        except BaseException:
            self._poisoned = True
            raise
    return guarded


class NativePCSClient:
    """Own one live private native PCS service; no reimport/reset/resume API.

    Only private prover IPC carries words. The notary receives descriptors.
    Closing/crashing this service loses the live allocations permanently.
    """
    def __init__(self, executable, expected_sha256):
        import subprocess
        from pathlib import Path
        path = Path(executable).resolve()
        if hashlib.sha256(path.read_bytes()).hexdigest() != require_hex(expected_sha256):
            raise RegistrationError("native PCS executable changed")
        self._process = subprocess.Popen([str(path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=subprocess.PIPE, bufsize=0)
        self._fingerprints = {}
        self._native_descriptors = {}
        self._traces = {}
        self._closed = False
        self._poisoned = False
        self._proof_started = False

    def _request(self, request):
        if self._closed or self._poisoned or self._process.poll() is not None:
            raise RegistrationError("private PCS owner lost or poisoned; cannot reconstruct live allocations")
        self._poisoned = True
        view = memoryview(canonical_bytes(request) + b"\n")
        while view:
            written = self._process.stdin.write(view)
            if not written:
                raise RegistrationError("private PCS write failed")
            view = view[written:]
        self._process.stdin.flush()
        line = self._process.stdout.readline((1 << 20) + 1)
        if not line.endswith(b"\n") or len(line) > 1 << 20:
            raise RegistrationError("native PCS reply framing")
        reply = strict_loads(line)
        if set(reply) != {"ok", "result"} or reply["ok"] is not True:
            raise RegistrationError("native PCS operation refused")
        self._poisoned = False
        return reply["result"]

    @_owner_operation
    def commit_state(self, state):
        if self._proof_started:
            raise RegistrationError("all state/trace commitments must precede deferred proof openings")
        value = validate_state(state)
        if self._closed or self._process.poll() is not None:
            raise RegistrationError("private PCS owner lost; cannot reconstruct live allocations")
        descriptors = {}
        for name in PRIVATE_NAMES:
            result = self._request({"operation": "commit", "name": name, "tensor": value[name]})
            if set(result) != {"handle", "descriptor", "openings_used"} or result["openings_used"] != 0:
                raise RegistrationError("native PCS fresh lifetime")
            descriptor = result["descriptor"]
            if descriptor["root"] in self._fingerprints:
                raise RegistrationError("native PCS allocation root reused")
            descriptors[name] = descriptor
            self._fingerprints[descriptor["root"]] = (name, digest(value[name]), result["handle"])
            self._native_descriptors[descriptor["root"]] = deepcopy(descriptor)
        validate_private_commitments(descriptors)
        self.authenticate_state(value, descriptors)
        return deepcopy(descriptors)

    @_owner_operation
    def commit_trace(self, header, policy, capture):
        if self._proof_started:
            raise RegistrationError("all state/trace commitments must precede deferred proof openings")
        trace = _trace_module()
        policy = trace.trace_policy({"trace_protocol": policy})
        if type(capture) is not dict or capture.get("schema") != "deepseek-private-intermediate-trace-v1":
            raise RegistrationError("typed private trace capture required")
        if canonical_bytes(capture.get("layout")) != canonical_bytes(policy["layout"]):
            raise RegistrationError("private trace differs from approved layout")
        provenance = capture.get("provenance")
        if type(provenance) is not dict or provenance.get("baseline_endpoint_bit_equal") is not True:
            raise RegistrationError("trace replay endpoint correspondence is required")
        words = trace.validate_words(policy["layout"], capture.get("words"))
        if header.get("layout_sha256") != policy["layout_sha256"] or header.get("logical_words") != len(words) or header.get("capture_mode") != policy["capture_mode"]:
            raise RegistrationError("trace header/policy mismatch")
        pages, handles = [], []
        for index in range(policy["page_count"]):
            offset = index * trace.PAGE_DATA_WORDS
            data = words[offset:offset + trace.PAGE_DATA_WORDS]
            result = self._request({"operation": "commit_trace_page", "page_index": index, "offset": offset,
                "count": len(data), "total_words": len(words), "header_sha256": trace.header_sha256(header),
                "layout_sha256": policy["layout_sha256"], "words": data})
            if set(result) != {"handle", "descriptor", "openings_used"} or result["openings_used"] != 0:
                self._poisoned = True
                raise RegistrationError("trace page fresh lifetime")
            native = result["descriptor"]
            if native.get("root") in self._fingerprints:
                self._poisoned = True
                raise RegistrationError("trace native allocation reused")
            pages.append({"index": index, "offset": offset, "count": len(data), "native": native})
            handles.append(result["handle"])
            self._fingerprints[native["root"]] = ("intermediate_trace", trace.words_sha256(data), result["handle"])
            self._native_descriptors[native["root"]] = deepcopy(native)
        descriptor = trace.aggregate_descriptor(header, policy, pages)
        checked = trace.validate_trace_descriptor(descriptor, header, policy)
        self._traces[checked["aggregate_sha256"]] = (trace.words_sha256(words), handles, deepcopy(checked))
        return checked

    @_owner_operation
    def authenticate_trace(self, capture, descriptor):
        trace = _trace_module()
        if self._closed or self._poisoned or self._process.poll() is not None:
            raise RegistrationError("original trace owner is unavailable")
        known = self._traces.get(descriptor.get("aggregate_sha256"))
        if (known is None or canonical_bytes(known[2]) != canonical_bytes(descriptor)
                or trace.layout_sha256(capture["layout"]) != descriptor["layout_sha256"]
                or trace.words_sha256(capture["words"]) != known[0]):
            raise RegistrationError("private trace differs from original live allocation")

    @_owner_operation
    def prove_trace_packet(self, registration, record, *, packet_kind, output_directory, projection=0, count=8):
        """Prove against original live roots; derive selectors from approved layout.

        The separate verifier must reconstruct the expected binding from the
        received registry records. This method cannot authorize a complete step.
        """
        trace = _trace_module()
        policy = trace.trace_policy(registration["objects"]["recipe"]["profile"])
        if policy is None or packet_kind not in ("master-bf16-cast-v1", "trace-exact-e4-dot-v1"):
            raise RegistrationError("unapproved bounded trace packet")
        header = trace.make_trace_header(registration, record["previous_digest"], record["step"],
            record["incoming_roots"], record["outgoing_roots"], record["batch_root"], policy)
        descriptor = trace.validate_trace_descriptor(record.get("trace_commitment"), header, policy)
        known = self._traces.get(descriptor["aggregate_sha256"])
        masters = self._fingerprints.get(record["incoming_roots"]["masters"])
        if known is None or canonical_bytes(known[2]) != canonical_bytes(descriptor) or masters is None or masters[0] != "masters":
            raise RegistrationError("bounded trace proof needs original registered live allocations")
        binding = {"profile_id": policy["layout"]["profile_id"], "run_id": registration["run_id"], "step": record["step"],
            "registration_digest": digest(registration), "record_digest": digest(record),
            "trace_header_sha256": descriptor["header_sha256"], "trace_layout_sha256": policy["layout_sha256"]}
        masters_descriptor = deepcopy(self._native_descriptors[record["incoming_roots"]["masters"]])
        request = {"operation": "prove_trace_packet", "packet_kind": packet_kind, "projection": projection, "count": count,
            "binding": binding, "layout": policy["layout"], "trace_pages": [
                {"handle": handle, "page_index": page["index"], "logical_offset": page["offset"], "count": page["count"],
                 "descriptor": deepcopy(page["native"])}
                for handle, page in zip(known[1], descriptor["pages"])], "masters_handle": masters[2],
            "masters_root": masters_descriptor, "output_directory": str(output_directory)}
        self._proof_started = True
        return self._request(request)

    def opening_status(self):
        return self._request({"operation": "opening_status"})

    @_owner_operation
    def prove_native_kernel(self, registration, record, *, output_directory, kernel_id="input-rms-forward-row0-v1"):
        trace = _trace_module()
        expected = trace.native_kernel_expected(registration, record, kernel_id)
        descriptor = record["trace_commitment"]
        known = self._traces.get(descriptor["aggregate_sha256"])
        if known is None or canonical_bytes(known[2]) != canonical_bytes(descriptor):
            raise RegistrationError("native kernel proof requires original live trace pages")
        request = deepcopy(expected)
        request.pop("schema")
        request["operation"] = "prove_native_kernel"
        request["output_directory"] = str(output_directory)
        for page, handle in zip(request["trace_pages"], known[1]):
            page["handle"] = handle
        self._proof_started = True
        return self._request(request)

    @_owner_operation
    def prove_training_stream(self, expected, *, output_directory):
        """Borrow all original allocations until the entire required stream ends.

        Obtain EXPECTED from the independent notary. The producer's artifact
        copy is convenience metadata and never verifier authority.
        """
        if type(expected) is not dict or expected.get("schema") != "deepseek-training-bundle-expected-v1":
            raise RegistrationError("approved whole-stream expected envelope")
        registration, records = expected["registration"], expected["records"]
        if canonical_bytes(expected) != canonical_bytes(training_stream_expected(registration, records)):
            raise RegistrationError("whole-stream expected history/limits")
        descriptors = list(registration["private_commitments"].values())
        for record in records:
            descriptors.extend(record["outgoing_private"].values())
            descriptor = record["trace_commitment"]
            known = self._traces.get(descriptor["aggregate_sha256"])
            if known is None or canonical_bytes(known[2]) != canonical_bytes(descriptor):
                raise RegistrationError("whole stream requires both original live traces")
            descriptors.extend(p["native"] for p in descriptor["pages"])
        originals, roots = [], set()
        for descriptor in descriptors:
            root = descriptor["root"]
            known = self._fingerprints.get(root)
            if (root in roots or known is None
                    or canonical_bytes(self._native_descriptors[root]) != canonical_bytes(descriptor)):
                raise RegistrationError("whole stream requires original registered native descriptors")
            roots.add(root)
            originals.append({"root": root, "handle": known[2]})
        self._proof_started = True
        return self._request({"operation": "prove_training_stream", "expected": expected,
                              "originals": originals, "output_directory": str(output_directory)})

    @_owner_operation
    def authenticate_state(self, state, descriptors):
        value = validate_state(state)
        private = validate_private_commitments(descriptors)
        for name in PRIVATE_NAMES:
            known = self._fingerprints.get(private[name]["root"])
            if known is None or known[:2] != (name, digest(value[name])):
                raise RegistrationError("retained prover words differ from original native allocation")

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._process.stdin.close()
        try:
            code = self._process.wait(timeout=30)
        except Exception:
            self._process.kill()
            self._process.wait()
            raise RegistrationError("native PCS owner failed to close") from None
        finally:
            for stream in (self._process.stdout, self._process.stderr):
                if stream:
                    stream.close()
        if code != 0:
            raise RegistrationError("native PCS owner failed")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
