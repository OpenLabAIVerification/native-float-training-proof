"""Private-only registration and live original-allocation lifecycle.

Records contain fixed geometry and hiding roots, never private values or raw
content fingerprints. A record is not a proof of training. The independent
recorder must acknowledge registration before step 1 and each step before the
next computation; proof production is gated until both steps are recorded.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import stat
import subprocess

try:
    from .private_contract import public_architecture, NUMERICAL_REFERENCE_PROFILE
    from .registration import canonical_bytes, strict_loads, merkle_root
    from .trace_commitment import validate_layout, layout_sha256
except ImportError:
    from private_contract import public_architecture, NUMERICAL_REFERENCE_PROFILE
    from registration import canonical_bytes, strict_loads, merkle_root
    from trace_commitment import validate_layout, layout_sha256

REGISTRATION_SCHEMA = "tiny792-private-registration-v1"
RECORD_SCHEMA = "tiny792-private-step-record-v1"
DESCRIPTOR_SCHEMA = "tiny792-private-hiding-object-v1"
CONTEXT_SCHEMA = "tiny792-private-object-context-v1"
PROTOCOL_SCHEMA = "tiny792-private-registration-protocol-v1"
TRAINING_PROTOCOL_SCHEMA = "tiny792-private-registration-protocol-v2"
REQUIRED_TRAINING_POLICY = {
    "schema": "tiny792-private-required-training-policy-v2",
    "factory": "tiny792-private126-s8-two-step-v2",
    "relation_id": "tiny792-private-s8-fp32-given-W0-two-step-custom-vjp-v2",
    "native_arithmetic_policy": "darwin-arm64-native-fp32-ftz-before-round-v1",
    "required_components": 126,
    "max_nodes": 1 << 21,
    "max_total_bytes": 1 << 41,
    "max_events": 1 << 20,
    "acceptance": "complete-required-inventory-original-root-audit-and-physical-EOF",
    "end_to_end_zero_knowledge_claim": False,
}
RECEIPT_SCHEMA = "tiny792-private-recorder-receipt-v1"
PREFIX_WORDS = 24
PAGE_DATA_WORDS = (1 << 14) - PREFIX_WORDS
PAGE_WORDS = 1 << 14
TRACE_WORDS = 152646
TRACE_PAGES = 10
TRACE_LAYOUT_SHA256 = "8e29e2611a0d40664abb2442820fa1186140d5674c0899cd9b44e60ebd9feeb6"
MAGIC = b"DCPU-PRIV-v1\0\0\0\0"
STATE_ROLES = ("masters", "m", "v", "counters", "lr", "rng", "loader")
CHANGING_ROLES = ("masters", "m", "v", "counters", "rng", "loader")
INITIAL_ROLES = ("recipe", "dataset") + STATE_ROLES
ROLE_CODES = {r: i + 1 for i, r in enumerate(("recipe", "dataset", "masters", "m", "v", "counters", "lr", "rng", "loader", "batch", "trace"))}
ROLE_WORDS = {"recipe": 64, "dataset": 8203, "masters": 792, "m": 792, "v": 792,
              "counters": 3, "lr": 1, "rng": 2, "loader": 6, "batch": 27, "trace": TRACE_WORDS}
NATIVE_FIELDS = {"scheme", "root", "variables", "hide", "queries", "opening_cap", "dtype", "shape", "logical_words"}
MAX_PUBLIC_BYTES = 4 << 20
_HEX = re.compile(r"[0-9a-f]{64}\Z")
_RUN = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,95}\Z")


class PrivateRegistrationError(ValueError):
    """Fixed diagnostics only; never include a supplied value or JSON payload."""


def _fail(label):
    raise PrivateRegistrationError(label)


def _exact_keys(value, keys, label):
    if type(value) is not dict or set(value) != set(keys):
        _fail(label)


def hex_digest(value):
    if type(value) is not str or _HEX.fullmatch(value) is None:
        _fail("private protocol digest encoding")
    return value


def public_digest(value):
    return hashlib.sha256(b"TINY792-PRIVATE-PUBLIC-v1\0" + canonical_bytes(value)).hexdigest()


def _run(value):
    if type(value) is not str or _RUN.fullmatch(value) is None:
        _fail("public run identifier")
    return value


def checked_words(role, words):
    if role not in ROLE_WORDS or type(words) is not list or len(words) != ROLE_WORDS[role]:
        _fail("private object fixed word inventory")
    if any(type(w) is not int or not 0 <= w <= 0xffffffff for w in words):
        _fail("private object raw u32 encoding")
    return list(words)


def tensor_words(tensor, role):
    """Convert an already-private tensor; callers must not publish this result."""
    if role not in ("masters", "m", "v", "counters", "lr", "rng") or type(tensor) is not dict:
        _fail("private state tensor role")
    expected_dtype = "u32" if role == "rng" else "i32" if role == "counters" else "f32"
    if tensor.get("dtype") != expected_dtype or tensor.get("shape") != [ROLE_WORDS[role]]:
        _fail("private state tensor geometry")
    words = tensor.get("words_hex")
    if type(words) is not list or any(type(w) is not str or re.fullmatch(r"[0-9a-f]{8}", w) is None for w in words):
        _fail("private state tensor words")
    raw = checked_words(role, [int(w, 16) for w in words])
    if expected_dtype == "f32" and any(w & 0x7f800000 == 0x7f800000 for w in raw):
        _fail("private state finite FP32 admission")
    return raw


def protocol_metadata(trace_layout, *, training_policy=None):
    layout, count = validate_layout(trace_layout)
    if count != TRACE_WORDS or layout_sha256(layout) != TRACE_LAYOUT_SHA256:
        _fail("unapproved public trace geometry")
    result = {"schema": PROTOCOL_SCHEMA, "profile_id": NUMERICAL_REFERENCE_PROFILE,
            "step_slots": 2, "prefix_words": PREFIX_WORDS, "page_data_words": PAGE_DATA_WORDS,
            "native_variables": 15, "native_queries": 896, "native_opening_cap": 5,
            "private_role_words": deepcopy(ROLE_WORDS), "trace_layout": layout,
            "trace_layout_sha256": TRACE_LAYOUT_SHA256, "proof_order": "after-both-step-records",
            "whole_training_acceptance": False, "end_to_end_zero_knowledge_claim": False}
    if training_policy is not None:
        if canonical_bytes(training_policy) != canonical_bytes(REQUIRED_TRAINING_POLICY):
            _fail("private required training policy")
        result["schema"] = TRAINING_PROTOCOL_SCHEMA
        result["training_policy"] = deepcopy(REQUIRED_TRAINING_POLICY)
    return result


def validate_protocol(value):
    if type(value) is not dict or "trace_layout" not in value or canonical_bytes(value) != canonical_bytes(protocol_metadata(
            value["trace_layout"], training_policy=value.get("training_policy") if value.get("schema") == TRAINING_PROTOCOL_SCHEMA else None)):
        _fail("private registration protocol policy")
    return deepcopy(value)


def architecture_root():
    return merkle_root("tiny792-public-architecture-v1", [public_architecture()])


def object_context(run_id, role, *, step=0, registration=None, previous_digest=None,
                   incoming_roots=None, outgoing_roots=None, batch_root=None):
    if role not in ROLE_CODES or type(step) is not int or step not in (0, 1, 2):
        _fail("private object role or step")
    if step == 0:
        if role not in INITIAL_ROLES or any(v is not None for v in (registration, previous_digest, incoming_roots, outgoing_roots, batch_root)):
            _fail("initial private object context")
    else:
        if role not in CHANGING_ROLES + ("batch", "trace") or registration is None:
            _fail("step private object context")
        validate_registration(registration)
        hex_digest(previous_digest)
        _validate_roots(incoming_roots, STATE_ROLES)
        if role == "trace":
            _validate_roots(outgoing_roots, STATE_ROLES)
            hex_digest(batch_root)
        elif outgoing_roots is not None or batch_root is not None:
            _fail("nontrace private context fields")
    return {"schema": CONTEXT_SCHEMA, "run_id": _run(run_id), "role": role, "step": step,
            "architecture_root": architecture_root(),
            "registration_digest": None if registration is None else public_digest(registration),
            "previous_digest": previous_digest, "incoming_roots": deepcopy(incoming_roots),
            "outgoing_roots": deepcopy(outgoing_roots), "batch_root": batch_root}


def validate_context(value, role=None):
    _exact_keys(value, ("schema", "run_id", "role", "step", "architecture_root", "registration_digest",
                        "previous_digest", "incoming_roots", "outgoing_roots", "batch_root"), "private object context fields")
    if value["schema"] != CONTEXT_SCHEMA or value["architecture_root"] != architecture_root():
        _fail("private object context version or architecture")
    _run(value["run_id"])
    if value["role"] not in ROLE_CODES or (role is not None and value["role"] != role):
        _fail("private object context role")
    step = value["step"]
    if type(step) is not int or step not in (0, 1, 2):
        _fail("private object context step")
    if step == 0:
        if value["role"] not in INITIAL_ROLES or any(value[k] is not None for k in ("registration_digest", "previous_digest", "incoming_roots", "outgoing_roots", "batch_root")):
            _fail("initial object context fields")
    else:
        if value["role"] not in CHANGING_ROLES + ("batch", "trace"):
            _fail("step object context role")
        hex_digest(value["registration_digest"])
        hex_digest(value["previous_digest"])
        _validate_roots(value["incoming_roots"], STATE_ROLES)
        if value["role"] == "trace":
            _validate_roots(value["outgoing_roots"], STATE_ROLES)
            hex_digest(value["batch_root"])
        elif value["outgoing_roots"] is not None or value["batch_root"] is not None:
            _fail("step nontrace object context")
    return deepcopy(value)


def page_prefix(context, role, index):
    validate_context(context, role)
    pages = (ROLE_WORDS[role] + PAGE_DATA_WORDS - 1) // PAGE_DATA_WORDS
    if type(index) is not int or not 0 <= index < pages:
        _fail("private page index")
    return list(struct.unpack("<4I", MAGIC)) + [ROLE_CODES[role], index, pages, ROLE_WORDS[role]] + list(struct.unpack("<8I", bytes.fromhex(public_digest(context)))) + list(struct.unpack("<8I", bytes.fromhex(TRACE_LAYOUT_SHA256)))


def native_descriptor(value):
    _exact_keys(value, NATIVE_FIELDS, "native private descriptor fields")
    hex_digest(value["root"])
    expected = {"scheme": "native-hiding-pcs-v1", "variables": 15, "hide": True,
                "queries": 896, "opening_cap": 5, "dtype": "u32", "shape": [PAGE_WORDS], "logical_words": PAGE_WORDS}
    if any(type(value[k]) is not type(v) or value[k] != v for k, v in expected.items()):
        _fail("native private descriptor fixed geometry")
    return deepcopy(value)


def object_descriptor(role, context, pages):
    value = {"schema": DESCRIPTOR_SCHEMA, "role": role, "context": deepcopy(context),
             "context_sha256": public_digest(context), "word_capacity": ROLE_WORDS[role],
             "page_data_words": PAGE_DATA_WORDS, "pages": deepcopy(pages)}
    value["aggregate_sha256"] = public_digest(value)
    return validate_object_descriptor(value, role, context)


def validate_object_descriptor(value, role=None, context=None):
    _exact_keys(value, ("schema", "role", "context", "context_sha256", "word_capacity", "page_data_words", "pages", "aggregate_sha256"), "private object descriptor fields")
    r = value["role"]
    if type(r) is not str or r not in ROLE_CODES or (role is not None and r != role):
        _fail("private object descriptor role")
    validate_context(value["context"], r)
    if context is not None and canonical_bytes(context) != canonical_bytes(value["context"]):
        _fail("private object descriptor context")
    if (value["schema"] != DESCRIPTOR_SCHEMA or value["word_capacity"] != ROLE_WORDS[r]
            or type(value["word_capacity"]) is not int or value["page_data_words"] != PAGE_DATA_WORDS
            or type(value["page_data_words"]) is not int or value["context_sha256"] != public_digest(value["context"])):
        _fail("private object descriptor policy")
    pages = value["pages"]
    count = (ROLE_WORDS[r] + PAGE_DATA_WORDS - 1) // PAGE_DATA_WORDS
    if type(pages) is not list or len(pages) != count:
        _fail("private object fixed page census")
    roots = set()
    for i, p in enumerate(pages):
        _exact_keys(p, ("index", "native"), "private object page fields")
        if type(p["index"]) is not int or p["index"] != i:
            _fail("private object page ordering")
        n = native_descriptor(p["native"])
        if n["root"] in roots:
            _fail("private object physical root alias")
        roots.add(n["root"])
    body = {k: deepcopy(v) for k, v in value.items() if k != "aggregate_sha256"}
    if value["aggregate_sha256"] != public_digest(body):
        _fail("private object aggregate index digest")
    return deepcopy(value)


def _validate_roots(value, roles):
    _exact_keys(value, roles, "private state root role inventory")
    for root in value.values():
        hex_digest(root)


def root_map(objects, roles=STATE_ROLES):
    return {r: objects[r]["aggregate_sha256"] for r in roles}


def _unique_physical(objects):
    roots = [p["native"]["root"] for o in objects.values() for p in o["pages"]]
    if len(roots) != len(set(roots)):
        _fail("private object cross-role physical alias")


def build_registration(run_id, trace_layout, objects, *, training_policy=None):
    _exact_keys(objects, INITIAL_ROLES, "private registration initial object inventory")
    run_id = _run(run_id)
    for role in INITIAL_ROLES:
        validate_object_descriptor(objects[role], role, object_context(run_id, role))
    _unique_physical(objects)
    return validate_registration({"schema": REGISTRATION_SCHEMA, "run_id": run_id,
        "architecture": public_architecture(), "architecture_root": architecture_root(),
             "protocol": protocol_metadata(trace_layout, training_policy=training_policy), "objects": deepcopy(objects),
        "roots": root_map(objects, INITIAL_ROLES)})


def validate_registration(value):
    _exact_keys(value, ("schema", "run_id", "architecture", "architecture_root", "protocol", "objects", "roots"), "private registration fields")
    if value["schema"] != REGISTRATION_SCHEMA or value["architecture_root"] != architecture_root() or canonical_bytes(value["architecture"]) != canonical_bytes(public_architecture()):
        _fail("private registration architecture or version")
    _run(value["run_id"])
    validate_protocol(value["protocol"])
    _exact_keys(value["objects"], INITIAL_ROLES, "private registration object roles")
    for role in INITIAL_ROLES:
        validate_object_descriptor(value["objects"][role], role, object_context(value["run_id"], role))
    _unique_physical(value["objects"])
    _validate_roots(value["roots"], INITIAL_ROLES)
    if value["roots"] != root_map(value["objects"], INITIAL_ROLES):
        _fail("private registration object roots")
    if len(canonical_bytes(value)) > MAX_PUBLIC_BYTES:
        _fail("private registration public metadata cap")
    return deepcopy(value)


def validate_step_record(registration, previous_records, value):
    reg = validate_registration(registration)
    if type(previous_records) is not list or len(previous_records) > 1:
        _fail("private step predecessor census")
    _exact_keys(value, ("schema", "run_id", "step", "registration_digest", "previous_digest", "incoming_roots", "outgoing_roots", "outgoing_objects", "batch", "trace"), "private step record fields")
    step = len(previous_records) + 1
    predecessor = reg if not previous_records else previous_records[-1]
    if previous_records:
        validate_step_record(reg, [], predecessor)
    incoming = root_map(reg["objects"]) if not previous_records else predecessor["outgoing_roots"]
    if (value["schema"] != RECORD_SCHEMA or value["run_id"] != reg["run_id"]
            or type(value["step"]) is not int or value["step"] != step
            or value["registration_digest"] != public_digest(reg)
            or value["previous_digest"] != public_digest(predecessor)
            or value["incoming_roots"] != incoming):
        _fail("private step record chain context")
    _exact_keys(value["outgoing_objects"], CHANGING_ROLES, "private step changing object inventory")
    _validate_roots(value["outgoing_roots"], STATE_ROLES)
    base = dict(step=step, registration=reg, previous_digest=public_digest(predecessor), incoming_roots=incoming)
    for role in CHANGING_ROLES:
        validate_object_descriptor(value["outgoing_objects"][role], role, object_context(reg["run_id"], role, **base))
    expected_outgoing = root_map(value["outgoing_objects"], CHANGING_ROLES)
    expected_outgoing["lr"] = reg["roots"]["lr"]
    if value["outgoing_roots"] != expected_outgoing:
        _fail("private step outgoing roots or constant LR reuse")
    validate_object_descriptor(value["batch"], "batch", object_context(reg["run_id"], "batch", **base))
    validate_object_descriptor(value["trace"], "trace", object_context(reg["run_id"], "trace", **base,
        outgoing_roots=expected_outgoing, batch_root=value["batch"]["aggregate_sha256"]))
    _unique_physical({**value["outgoing_objects"], "batch": value["batch"], "trace": value["trace"]})
    old_roots = {p["native"]["root"] for o in reg["objects"].values() for p in o["pages"]}
    for rec in previous_records:
        old_roots.update(p["native"]["root"] for o in [*rec["outgoing_objects"].values(), rec["batch"], rec["trace"]] for p in o["pages"])
    if old_roots.intersection(p["native"]["root"] for o in [*value["outgoing_objects"].values(), value["batch"], value["trace"]] for p in o["pages"]):
        _fail("private step fresh physical root reuse")
    if len(canonical_bytes(value)) > MAX_PUBLIC_BYTES:
        _fail("private step public metadata cap")
    return deepcopy(value)


def approved_executable(executable, expected_sha256):
    """Trusted local launch identity; no private payload is inspected."""
    try:
        executable = Path(executable)
        if not executable.is_absolute():
            _fail("private executable absolute path")
        descriptor = os.open(str(executable), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(descriptor, "rb") as stream:
            info = os.fstat(stream.fileno())
            if (not stat.S_ISREG(info.st_mode) or not info.st_mode & 0o111
                    or info.st_uid not in (0, os.getuid()) or info.st_mode & 0o022):
                _fail("private executable file policy")
            observed = hashlib.sha256(stream.read()).hexdigest()
        if observed != hex_digest(expected_sha256):
            _fail("private executable approved identity")
        return executable
    except PrivateRegistrationError:
        raise
    except Exception:
        _fail("private executable identity check")


class NativePrivateOwner:
    """One live Rust child retains all original fresh owners and opening counts."""
    def __init__(self, executable, expected_sha256, *, environment=None, training_output_fd=None):
        env = dict(os.environ if environment is None else environment)
        if "ZKML_HIDE_SEEDS" in env:
            _fail("seeded hiding allocations are forbidden")
        executable = approved_executable(executable, expected_sha256)
        if "ZKML_PRIVATE_TRAINING_OUTPUT_FD" in env:
            _fail("private training pipe must be supplied explicitly")
        child_options = {}
        if training_output_fd is not None:
            if (type(training_output_fd) is not int or training_output_fd < 3
                    or not stat.S_ISFIFO(os.fstat(training_output_fd).st_mode)):
                _fail("private training output pipe")
            env["ZKML_PRIVATE_TRAINING_OUTPUT_FD"] = str(training_output_fd)
            child_options["pass_fds"] = (training_output_fd,)
        self._has_training_pipe = training_output_fd is not None
        self._process = subprocess.Popen([str(executable)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=None, env=env, bufsize=0, **child_options)
        self._handles = {}
        self._frozen = False

    def __repr__(self):
        return "<NativePrivateOwner: live private allocations redacted>"

    def _request(self, value):
        if self._process.poll() is not None:
            _fail("private owner unavailable")
        data = canonical_bytes(value) + b"\n"
        view = memoryview(data)
        while view:
            written = self._process.stdin.write(view)
            if not written:
                _fail("private owner transport")
            view = view[written:]
        self._process.stdin.flush()
        line = self._process.stdout.readline((16 << 20) + 1)
        if not line.endswith(b"\n") or len(line) > 16 << 20:
            _fail("private owner reply framing")
        result = strict_loads(line)
        if type(result) is not dict or set(result) != {"ok", "result"} or result["ok"] is not True:
            _fail("private owner refused request")
        return result["result"]

    def commit_object(self, role, words, context):
        if self._frozen:
            _fail("private commitments after proof phase")
        raw = checked_words(role, words)
        validate_context(context, role)
        count = (len(raw) + PAGE_DATA_WORDS - 1) // PAGE_DATA_WORDS
        pages, handles = [], []
        for index in range(count):
            chunk = raw[index * PAGE_DATA_WORDS:(index + 1) * PAGE_DATA_WORDS]
            chunk += [0] * (PAGE_DATA_WORDS - len(chunk))
            response = self._request({"operation": "commit_private_page", "role": role, "context": context,
                "page_index": index, "page_count": count, "word_capacity": ROLE_WORDS[role],
                "layout_sha256": TRACE_LAYOUT_SHA256, "words": chunk})
            _exact_keys(response, ("handle", "descriptor", "openings_used"), "private owner commitment reply")
            if type(response["handle"]) is not int or response["handle"] < 0 or response["openings_used"] != 0:
                _fail("private owner fresh allocation reply")
            native = native_descriptor(response["descriptor"])
            if native["root"] in self._handles:
                _fail("private owner allocation root reuse")
            self._handles[native["root"]] = response["handle"]
            pages.append({"index": index, "native": native})
            handles.append(response["handle"])
        return object_descriptor(role, context, pages)

    def original_handles(self, descriptors):
        """Private RPC handle map. Never put handles in public records."""
        return [{"root": p["native"]["root"], "handle": self._handles[p["native"]["root"]]}
                for d in descriptors for p in d["pages"]]

    def freeze(self, registration, records, receipts):
        if self._frozen or len(records) != 2 or len(receipts) != 3:
            _fail("private owner deferred proof gate")
        response = self._request({"operation": "finish_private_recording", "registration": registration,
                                 "records": records, "receipts": receipts})
        if response != {"recorded_steps": 2, "proof_phase_ready": True, "whole_training_verified": False}:
            _fail("private owner proof phase acknowledgement")
        self._frozen = True
        return response

    def prove(self, request):
        if not self._frozen or type(request) is not dict or request.get("operation") not in ("prove_private_dataset", "prove_private_state", "prove_private_training"):
            _fail("private owner approved deferred operation")
        if request["operation"] == "prove_private_training" and not self._has_training_pipe:
            _fail("private complete proof requires its dedicated pipe")
        return self._request(request)

    def opening_status(self):
        return self._request({"operation": "opening_status"})

    def close(self):
        if self._process.stdin:
            self._process.stdin.close()
        try:
            self._process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self._process.terminate()
            self._process.wait(timeout=10)
        finally:
            if self._process.stdout:
                self._process.stdout.close()


class PrivateRun:
    """Prover-side recording lifecycle; no private array enters public records."""
    def __init__(self, owner, run_id, trace_layout, recorder, *, training_policy=None):
        self.owner, self.recorder, self.run_id = owner, recorder, _run(run_id)
        self.protocol = protocol_metadata(trace_layout, training_policy=training_policy)
        self.registration, self.records, self.receipts = None, [], []
        self._pending = None

    def __repr__(self):
        return "<PrivateRun: private computation inputs redacted>"

    def register(self, initial_words):
        if self.registration is not None:
            _fail("private run already registered")
        _exact_keys(initial_words, INITIAL_ROLES, "private initial words inventory")
        for role in INITIAL_ROLES:
            checked_words(role, initial_words[role])
        objects = {r: self.owner.commit_object(r, initial_words[r], object_context(self.run_id, r)) for r in INITIAL_ROLES}
        self.registration = build_registration(self.run_id, self.protocol["trace_layout"], objects,
                                               training_policy=self.protocol.get("training_policy"))
        receipt = self.recorder.register(self.registration)
        self.recorder.check_receipt(receipt, kind="registration", artifact=self.registration, step=0)
        self.receipts.append(deepcopy(receipt))
        return deepcopy(self.registration)

    def before_step(self, step):
        if self.registration is None or self._pending is not None or len(self.receipts) != step or len(self.records) != step - 1 or step not in (1, 2):
            _fail("private step requires independently recorded predecessor")
        return root_map(self.registration["objects"]) if step == 1 else deepcopy(self.records[-1]["outgoing_roots"])

    def commit_step(self, batch_words, outgoing_words, trace_words):
        step = len(self.records) + 1
        incoming = self.before_step(step)
        _exact_keys(outgoing_words, CHANGING_ROLES, "private outgoing words inventory")
        for role in CHANGING_ROLES:
            checked_words(role, outgoing_words[role])
        checked_words("batch", batch_words)
        checked_words("trace", trace_words)
        previous = self.registration if not self.records else self.records[-1]
        base = dict(step=step, registration=self.registration, previous_digest=public_digest(previous), incoming_roots=incoming)
        objects = {r: self.owner.commit_object(r, outgoing_words[r], object_context(self.run_id, r, **base)) for r in CHANGING_ROLES}
        roots = root_map(objects, CHANGING_ROLES)
        roots["lr"] = self.registration["roots"]["lr"]
        batch = self.owner.commit_object("batch", batch_words, object_context(self.run_id, "batch", **base))
        trace = self.owner.commit_object("trace", trace_words, object_context(self.run_id, "trace", **base,
                                    outgoing_roots=roots, batch_root=batch["aggregate_sha256"]))
        record = {"schema": RECORD_SCHEMA, "run_id": self.run_id, "step": step,
                  "registration_digest": public_digest(self.registration), "previous_digest": public_digest(previous),
                  "incoming_roots": incoming, "outgoing_roots": roots, "outgoing_objects": objects, "batch": batch, "trace": trace}
        validate_step_record(self.registration, self.records, record)
        self._pending = record
        receipt = self.recorder.append_step(record)
        self.recorder.check_receipt(receipt, kind="step", artifact=record, step=step)
        self.records.append(deepcopy(record))
        self.receipts.append(deepcopy(receipt))
        self._pending = None
        return deepcopy(record)

    def finish_recording(self):
        if self._pending is not None or len(self.records) != 2 or len(self.receipts) != 3:
            _fail("private run requires both recorded steps")
        return self.owner.freeze(self.registration, self.records, self.receipts)
